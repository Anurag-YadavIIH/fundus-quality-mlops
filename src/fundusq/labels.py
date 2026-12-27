"""EyeQ labels: fetch the pinned file, check it, and read patient and eye."""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd

from fundusq.config import LabelSource
from fundusq.files import sha256, write_bytes
from fundusq.grades import GRADES

NAME_PATTERN = r"^(?P<image_id>(?P<patient_id>\d+)_(?P<eye>left|right))\.jpeg$"


def fetch_labels(source: LabelSource, folder: Path) -> Path:
    """Download the label file once. A file with the wrong hash is never kept."""
    path = folder / source.file
    if not path.exists():
        with urllib.request.urlopen(source.base_url + source.file, timeout=60) as reply:
            data = reply.read()
        _check_hash(data, source)
        write_bytes(path, data)
    return path


def read_labels(path: Path, source: LabelSource) -> pd.DataFrame:
    """Return image_id, patient_id, eye and grade. Any surprise stops the run."""
    data = path.read_bytes()
    _check_hash(data, source)
    table = parse_labels(data)
    if len(table) != source.rows:
        raise ValueError(f"expected {source.rows} labels, found {len(table)}")
    return table


def parse_labels(data: bytes) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(data))
    names = raw["image"].astype(str)
    parts = names.str.extract(NAME_PATTERN)
    bad = names[parts["image_id"].isna()].tolist()
    if bad:
        raise ValueError(f"{len(bad)} file names have an unknown form: {bad[:5]}")
    if parts["image_id"].duplicated().any():
        raise ValueError("the same image is labelled twice")
    unknown = sorted(set(raw["quality"]) - set(range(len(GRADES))))
    if unknown:
        raise ValueError(f"unknown grades: {unknown}")
    parts["grade"] = raw["quality"].map(dict(enumerate(GRADES)))
    parts["patient_id"] = parts["patient_id"].astype(int)
    return parts.sort_values(["patient_id", "eye"], ignore_index=True)


def _check_hash(data: bytes, source: LabelSource) -> None:
    found = sha256(data)
    if found != source.sha256:
        raise ValueError(f"{source.file} has changed: expected {source.sha256}, found {found}")
