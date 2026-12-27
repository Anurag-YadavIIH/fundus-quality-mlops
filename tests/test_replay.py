from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fundusq import replay
from fundusq.drift import MEASURES, SIGNALS, WINDOW, Reference, set_thresholds
from fundusq.open_sets import load_replay
from fundusq.replay import (
    Scored,
    by_grade,
    by_patient,
    delays,
    false_alarms,
    measure_windows,
    report_path,
)


def scored(seed: int, shift: float = 0) -> Scored:
    rng = np.random.default_rng(seed)
    rows = rng.normal(shift, 1, (600, len(SIGNALS)))
    rows[:, -1] = rng.integers(0, 3, 600)
    return Scored(rows, rows[:, -1].astype(int), np.arange(600) // 2, refused=0)


def test_a_window_keeps_patients_together() -> None:
    units = np.array([5, 1, 5, 2, 2, 2, 7])
    draw = by_patient(units)
    places = draw(np.random.default_rng(0), 4000)
    assert len(places) == 4000
    seen = np.bincount(places, minlength=7) / 4000
    # Each patient is as likely as any other, so each photo is seen equally often.
    assert seen == pytest.approx(np.full(7, 1 / 7), abs=0.02)
    # Patient 2 has three photos, and they arrive together.
    counts = np.bincount(places, minlength=7)
    assert np.ptp(counts[3:6]) <= 1


def test_photos_can_be_drawn_with_a_given_share_of_grades() -> None:
    truth = np.array([0] * 5 + [1] * 50 + [2] * 5)
    places = by_grade(truth, np.array([0.7, 0.1, 0.2]))(np.random.default_rng(0), 5000)
    found = np.bincount(truth[places]) / 5000
    assert found == pytest.approx([0.7, 0.1, 0.2], abs=0.03)


def test_a_real_change_is_found_and_normal_traffic_mostly_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in (("WINDOWS", 300), ("PARTS", 5), ("STREAMS", 40)):
        monkeypatch.setattr(replay, name, value)
    reference, normal = Reference(scored(1).rows), scored(2)
    draw = by_patient(normal.units)
    windows = measure_windows(reference, normal.rows, draw, 300, 1)
    limits = {name: set_thresholds(windows[name], 0.05) for name in MEASURES}
    again = false_alarms(reference, normal, limits, 5)
    for name in MEASURES:
        low, high = again[name]["interval"]
        assert 0 <= low < again[name]["false_alarm_rate"] < high < 0.3
    new = scored(3, shift=1)
    usual = (normal.rows, draw)
    changed = delays(reference, limits, usual, (new.rows, by_patient(new.units)), 1.0, 7)
    calm = delays(reference, limits, usual, usual, 1.0, 7)
    assert changed["ks"]["alert_within"]["200"] == 1
    assert changed["ks"]["median_photos"] <= WINDOW
    assert calm["ks"]["alert_within"]["200"] < 0.5


def test_the_gate_and_locked_sets_stay_closed(tmp_path: object) -> None:
    for name in ("old_gate", "new_gate", "old_locked_test", "new_locked_test"):
        with pytest.raises(PermissionError):
            load_replay(tmp_path, pd.DataFrame(), name)  # type: ignore[arg-type]


def test_the_limits_are_set_once_for_each_version(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir()
    assert report_path(tmp_path, "2") == tmp_path / "reports/phase5_drift.json"
    (tmp_path / "reports/phase5_drift.json").write_text('{"model_version": "2"}')
    with pytest.raises(RuntimeError, match="set once"):
        report_path(tmp_path, "2")
    later = report_path(tmp_path, "3")
    assert later == tmp_path / "reports/drift_v3.json"
    later.write_text("{}")
    with pytest.raises(RuntimeError, match="set once"):
        report_path(tmp_path, "3")
