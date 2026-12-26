from pathlib import Path

import pandas as pd
import pytest

from fundusq.open_sets import load_gate, load_open

CLOSED = [
    "old_gate",
    "old_locked_test",
    "old_replay_check",
    "old_replay_threshold",
    "new_gate",
    "new_label_pool",
    "new_locked_test",
    "duplicate",
]


def test_only_the_open_sets_load(tmp_path: Path) -> None:
    names = ["old_train", "old_validation", *CLOSED]
    ids = [f"{n}_left" for n in range(len(names))]
    path = tmp_path / "sets.csv"
    pd.DataFrame({"image_id": ids, "set": names, "unit": range(len(names))}).to_csv(path)
    labels = pd.DataFrame({"image_id": ids, "grade": "Good"})
    assert load_open(path, labels, "old_train")["image_id"].tolist() == ["0_left"]
    for name in CLOSED:
        with pytest.raises(PermissionError, match="closed"):
            load_open(path, labels, name)
    assert load_gate(path, labels)["image_id"].tolist() == ["2_left"]
    with pytest.raises(ValueError, match="no grade"):
        load_open(path, labels[1:], "old_train")
