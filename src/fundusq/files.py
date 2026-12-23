"""Small file helpers. Writes are atomic, so a stopped run leaves no half file."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    partial.write_bytes(data)
    partial.replace(path)


def write_csv(path: Path, table: pd.DataFrame) -> None:
    """Write the same bytes on Windows and Linux."""
    write_bytes(path, table.to_csv(index=False, lineterminator="\n").encode("utf-8"))
