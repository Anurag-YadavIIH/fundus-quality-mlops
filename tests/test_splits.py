import pandas as pd
import pytest

from fundusq.splits import assign_sets, link_patients, split_new_and_old

SHARES = {"train": 0.45, "validation": 0.10, "gate": 0.15, "replay": 0.15, "locked_test": 0.15}


def many_photos(patients: int = 3000) -> pd.DataFrame:
    grades = ["Good"] * 13 + ["Usable"] * 3 + ["Reject"] * 4
    rows = []
    for patient in range(patients):
        for eye in ("left", "right")[: 1 + patient % 2]:
            grade = grades[(patient * 7) % 20]
            rows.append((f"{patient}_{eye}", patient, grade, "ab"[patient % 3 == 0]))
    table = pd.DataFrame(rows, columns=["image_id", "patient_id", "grade", "group"])
    table["unit"] = table["patient_id"]
    return table


def test_sets_match_shares_overall_and_for_each_grade() -> None:
    photos = many_photos()
    photos["set"] = assign_sets(photos, SHARES, seed=1)
    for part in [photos, *(rows for _, rows in photos.groupby("grade"))]:
        found = part["set"].value_counts(normalize=True)
        for name, share in SHARES.items():
            assert found[name] == pytest.approx(share, abs=0.02)


def test_units_stay_together_and_seed_decides_the_result() -> None:
    photos = many_photos()
    first = assign_sets(photos, SHARES, seed=1)
    assert first.groupby(photos["unit"]).nunique().max() == 1
    shuffled = photos.sample(frac=1, random_state=5)
    pd.testing.assert_series_equal(assign_sets(shuffled, SHARES, seed=1).sort_index(), first)
    assert (assign_sets(photos, SHARES, seed=2) != first).any()


def test_patients_are_linked_through_every_match() -> None:
    photos = pd.DataFrame(
        {
            "image_id": ["1_left", "1_right", "2_left", "3_left", "4_left"],
            "patient_id": [1, 1, 2, 3, 4],
        }
    )
    pairs = pd.DataFrame(
        [("1_left", "2_left", 0.9), ("2_left", "3_left", 0.8), ("3_left", "4_left", 0.3)],
        columns=["image_a", "image_b", "score"],
    )
    assert link_patients(photos, pairs, 0.4).tolist() == [1, 1, 1, 1, 4]


def test_unit_with_new_and_old_photos_is_mixed() -> None:
    photos = pd.DataFrame({"unit": [1, 1, 2, 2, 3], "group": ["n", "n", "n", "o", "o"]})
    assert split_new_and_old(photos, "n").tolist() == ["new", "new", "mixed", "mixed", "old"]
