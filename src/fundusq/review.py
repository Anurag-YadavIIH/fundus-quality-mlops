"""A page of unclear pairs, for a person to judge by eye.

It points at real photos, so it is written to the work folder and never committed.
It shows no scores, so they cannot sway the person.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from fundusq.files import write_bytes

HEAD = """<!doctype html><meta charset="utf-8"><title>Unclear pairs</title>
<style>
body { background: #111; color: #eee; font: 16px sans-serif; margin: 0 auto; max-width: 1060px }
img { width: 49.5%; aspect-ratio: 1 }
</style>
<p>Is it the same photo? Follow two or three vessels and see if they branch in the same places.
One copy may be shifted, turned, brighter or a different colour.</p>
"""


def write_page(pairs: pd.DataFrame, prepared: Path, path: Path) -> None:
    folder = Path(os.path.relpath(prepared, path.parent)).as_posix()
    rows = [
        f'<h3>Row {number}</h3><img src="{folder}/{a}.jpg"> <img src="{folder}/{b}.jpg">\n'
        for number, (a, b) in enumerate(zip(pairs["image_a"], pairs["image_b"], strict=True), 1)
    ]
    write_bytes(path, (HEAD + "".join(rows)).encode("utf-8"))
