"""The ID list in the repo. It holds no photo and no grade."""

import json
from pathlib import Path

import pandas as pd

from fundusq.build import LEFT_OUT
from fundusq.files import sha256

REPO = Path(__file__).parents[1]
SETS = REPO / "data/ids/sets.csv"
PHASE_1 = "c0ae193932f6de04e69a441d97e67cbcf27303b1c13eef2543f01be9cfd5c45f"


def test_no_photo_changed_set_since_phase_1() -> None:
    table = pd.read_csv(SETS, dtype=str)
    lines = "".join(f"{row.image_id},{row.set}\n" for row in table.itertuples())
    assert sha256(lines.encode()) == PHASE_1


def test_the_report_describes_this_file() -> None:
    report = json.loads((REPO / "reports/phase1_counts.json").read_text())
    assert report["sets_sha256"] == sha256(SETS.read_bytes())


def test_linked_patients_stay_in_one_set() -> None:
    table = pd.read_csv(SETS)
    used = table[~table["set"].isin(LEFT_OUT)]
    patient = used["image_id"].str.split("_").str[0]
    assert (used.groupby("unit")["set"].nunique() == 1).all()
    assert (used.groupby(patient)["unit"].nunique() == 1).all()
    assert used["unit"].nunique() < patient.nunique()
