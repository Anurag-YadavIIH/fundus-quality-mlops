from typing import Any

import numpy as np
import pytest

from fundusq.network import Photos
from fundusq.retrain import ONE_IN, passes, reveal, together


def pool(patients: int = 100) -> Photos:
    units = np.repeat(np.arange(patients), 2)
    return Photos([str(n) for n in range(len(units))], np.arange(len(units)) % 3, units)


def test_a_larger_budget_holds_the_smaller_ones_and_never_splits_a_patient() -> None:
    before: set[str] = set()
    for budget in (21, 60, 140, None):
        found = reveal(pool(), budget, seed=1)
        ids = {*found.fitting.ids, *found.choosing.ids}
        assert before <= ids
        assert len(ids) == found.budget == (200 if budget is None else budget // 2 * 2)
        assert not set(found.fitting.units) & set(found.choosing.units)
        assert len(found.choosing.ids) == pytest.approx(found.budget / ONE_IN, abs=2)
        before = ids


def test_labels_stay_with_their_photos() -> None:
    whole, found = pool(), reveal(pool(), 50, seed=1)
    truth = dict(zip(whole.ids, whole.truth, strict=True))
    for part in (found.fitting, found.choosing):
        assert [truth[name] for name in part.ids] == part.truth.tolist()


def test_a_patient_on_both_sides_is_an_error() -> None:
    with pytest.raises(ValueError, match="both sides"):
        together(pool(), pool())


def result(old: float, old_low: float, new: float, new_low: float, reject: float = 0.9) -> bool:
    scores: dict[str, Any] = {"reject_sensitivity": {"value": reject}}
    after = {"old_gate": scores, "new_gate": {"reject_sensitivity": {"value": 0.9}}}
    change = {
        "old_gate": {"macro_f1": {"value": old, "interval": [old_low, 1]}},
        "new_gate": {"macro_f1": {"value": new, "interval": [new_low, 1]}},
    }
    return all(passes(after, change).values())


def test_the_promotion_rule() -> None:
    assert result(-0.01, -0.04, 0.06, 0.01)
    assert not result(-0.03, -0.04, 0.06, 0.01)  # too much worse on the old groups
    assert not result(-0.01, -0.06, 0.06, 0.01)  # could be much worse there
    assert not result(-0.01, -0.04, 0.04, 0.01)  # too small a gain
    assert not result(-0.01, -0.04, 0.06, -0.01)  # could be no gain
    assert not result(-0.01, -0.04, 0.06, 0.01, reject=0.84)  # under the safety floor
