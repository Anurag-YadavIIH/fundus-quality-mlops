"""A contact sheet of borderline pairs, for a person to check by eye.

It holds real photos, so it is written to the work folder and never committed.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from fundusq.duplicates import read_prepared
from fundusq.files import write_bytes

THUMB = 256


def pick_borderline(pairs: pd.DataFrame, duplicate_min: float, each_side: int) -> pd.DataFrame:
    """The pairs closest to the cut-off: some just below it, some just above it."""
    ordered = pairs.sort_values(["score", "image_a", "image_b"])
    below = ordered[ordered["score"] < duplicate_min].tail(each_side)
    above = ordered[ordered["score"] >= duplicate_min].head(each_side)
    return pd.concat([below, above], ignore_index=True)


def write_sheet(chosen: pd.DataFrame, prepared: Path, path: Path) -> None:
    rows = []
    for number, pair in enumerate(chosen.itertuples(), start=1):
        halves = [
            cv2.resize(read_prepared(prepared, str(name)), (THUMB, THUMB))
            for name in (pair.image_a, pair.image_b)
        ]
        row = np.hstack(halves)
        text = f"{number}: {pair.score:.2f}"
        cv2.putText(row, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        rows.append(row)
    if not rows:
        return
    done, encoded = cv2.imencode(".jpg", np.vstack(rows))
    if not done:
        raise RuntimeError("could not encode the review sheet")
    write_bytes(path, encoded.tobytes())
