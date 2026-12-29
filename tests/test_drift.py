import numpy as np
import pytest
from conftest import draw_retina
from scipy.stats import ks_2samp

from fundusq.drift import EVERY, GRADE, SIGNALS, WINDOW, Reference, Watch, set_thresholds
from fundusq.features import FEATURES, measure
from fundusq.grades import Numbers


def rows(seed: int, photos: int, shift: float = 0) -> Numbers:
    rng = np.random.default_rng(seed)
    found = rng.normal(shift, 1, (photos, len(SIGNALS)))
    found[:, FEATURES.index("field_found")] = 1  # the same for every photo
    found[:, GRADE] = rng.choice(3, photos, p=[0.7, 0.15, 0.15])
    return found


def test_the_names_match_what_is_measured() -> None:
    assert tuple(measure(draw_retina(1, 512, 512))) == FEATURES


def test_ks_is_the_known_statistic() -> None:
    normal, window = rows(1, 900), rows(2, WINDOW, 0.3)
    window[:50, 0] = normal[:50, 0]  # equal values on both sides
    found = Reference(normal).ks(window)
    assert len(found) == len(SIGNALS) - 1
    wanted = [ks_2samp(normal[:, s], window[:, s]).statistic for s in range(len(found))]
    assert found == pytest.approx(wanted)


def test_psi_by_hand() -> None:
    normal, window = rows(1, 100), rows(2, WINDOW)
    normal[:, GRADE] = [0] * 80 + [1] * 10 + [2] * 10
    window[:, GRADE] = [0] * 100 + [2] * 100
    before = np.array([80.5, 10.5, 10.5]) / 101.5
    now = np.array([100.5, 0.5, 100.5]) / 201.5
    wanted = ((now - before) * np.log(now / before)).sum()
    assert Reference(normal).psi(window)[GRADE] == pytest.approx(wanted)


def test_a_signal_that_never_changes_gives_no_alert_and_no_error() -> None:
    reference = Reference(rows(1, 900))
    place = FEATURES.index("field_found")
    window = rows(2, WINDOW)
    assert reference.ks(window)[place] == 0
    assert reference.psi(window)[place] < 0.01  # not 0, because of the half photo in each bin
    window[:100, place] = 0
    assert reference.ks(window)[place] == pytest.approx(0.5)
    assert reference.psi(window)[place] > 0.2


def test_at_most_the_accepted_share_of_normal_windows_alert() -> None:
    normal = np.random.default_rng(3).random((2000, 6))
    normal[:, 5] = 0
    limits = set_thresholds(normal, 0.05)
    share = (normal > limits).any(axis=1).mean()
    assert 0.045 < share <= 0.05
    # The same quantile for each signal, so none gets a stricter rule.
    each = (normal[:, :5] > limits[:5]).mean(axis=0)
    assert np.ptp(each) < 1e-9


def test_the_watch_waits_for_a_full_window_and_then_judges_every_few_photos() -> None:
    reference = Reference(rows(1, 900))
    never = {"psi": np.full(len(SIGNALS), 9.0), "ks": np.full(len(SIGNALS) - 1, 0.3)}
    watch = Watch(reference, never)
    judged = {n: found for n, photo in enumerate(rows(2, 300), 1) if (found := watch.add(photo))}
    assert list(judged) == [WINDOW, WINDOW + EVERY, WINDOW + 2 * EVERY]
    assert judged[WINDOW].over("ks") == []
    moved = [found for photo in rows(3, WINDOW, 2) if (found := watch.add(photo))]
    assert "brightness" in moved[-1].over("ks")
    assert "field_found" not in moved[-1].over("ks")
    # Only the last 200 count, so the answer is the one for these photos alone.
    assert moved[-1].values["ks"] == pytest.approx(reference.ks(rows(3, WINDOW, 2)))


@pytest.mark.parametrize("wrong", ["one short", "no KS", "not a number"])
def test_limits_that_could_never_alert_are_refused(wrong: str) -> None:
    """Without its limit, a signal would stay silent and nobody would notice."""
    limits = {"psi": np.full(len(SIGNALS), 0.2), "ks": np.full(len(SIGNALS) - 1, 0.2)}
    if wrong == "one short":
        limits["psi"] = limits["psi"][:-1]
    elif wrong == "no KS":
        del limits["ks"]
    else:
        limits["ks"][0] = np.nan
    with pytest.raises(ValueError, match="drift limits"):
        Watch(Reference(rows(1, 900)), limits)
