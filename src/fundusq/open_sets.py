"""Load photos of the sets that phase 2 may use. Every other set stays closed."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FITTING = "old_train"
CHOOSING = "old_validation"
GATE, NEW_GATE = "old_gate", "new_gate"
LOCKED = ("old_locked_test", "new_locked_test")
OPEN = {FITTING, CHOOSING}
REPLAY = {CHOOSING, "old_replay_threshold", "old_replay_check", "new_label_pool"}


def load_open(sets_file: Path, labels: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return image_id, unit and grade for one set, in a fixed order."""
    if name not in OPEN:
        raise PermissionError(f"{name} is closed in this step. Open sets: {sorted(OPEN)}")
    return _load(sets_file, labels, name)


def load_replay(sets_file: Path, labels: pd.DataFrame, name: str) -> pd.DataFrame:
    """Only for the drift replay. The gate and the locked sets stay closed."""
    if name not in REPLAY:
        raise PermissionError(f"{name} is not a replay set. Replay sets: {sorted(REPLAY)}")
    return _load(sets_file, labels, name)


def load_gate(sets_file: Path, labels: pd.DataFrame) -> pd.DataFrame:
    """Only for the gate step, which runs once, on frozen models."""
    return _load(sets_file, labels, GATE)


def load_new_gate(sets_file: Path, labels: pd.DataFrame) -> pd.DataFrame:
    """Only for the promotion step, which runs once, on frozen models."""
    return _load(sets_file, labels, NEW_GATE)


def load_locked(sets_file: Path, labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Only for the last step, which runs once, after a person's yes."""
    return {name: _load(sets_file, labels, name) for name in LOCKED}


def _load(sets_file: Path, labels: pd.DataFrame, name: str) -> pd.DataFrame:
    sets = pd.read_csv(sets_file)
    chosen = sets[sets["set"] == name]
    if chosen.empty:
        raise ValueError(f"no photos in {name}")
    joined = chosen.merge(labels[["image_id", "grade"]], on="image_id", validate="one_to_one")
    if len(joined) != len(chosen):
        raise ValueError(f"some photos of {name} have no grade")
    return joined[["image_id", "unit", "grade"]].sort_values("image_id", ignore_index=True)
