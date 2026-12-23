"""Read every original once: record its size and hash, then save the prepared copy.

One pass, because reading about 12 GB twice from a laptop disk is slow. The
original width and height are recorded before anything is resized. Work is saved
in parts, so a stopped run continues where it left off. Originals are read only.
"""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from fundusq.files import sha256, write_bytes
from fundusq.prepare import prepare

PART_SIZE = 250
JPEG_END = b"\xff\xd9"
# Raise this when prepare.py changes its output, so old copies are not reused.
PREPARE_VERSION = 1


@dataclass(frozen=True)
class PhotoRecord:
    image_id: str
    status: str  # ok, missing, truncated or unreadable
    width: int = 0
    height: int = 0
    sha256: str = ""
    field_found: bool = False
    upsampled: bool = False


def process_photo(
    image_id: str, originals: Path, prepared: Path, size: int, quality: int
) -> PhotoRecord:
    """Prepare one photo. A bad file gives a status, not an exception."""
    source = originals / f"{image_id}.jpeg"
    if not source.exists():
        return PhotoRecord(image_id, "missing")
    data = source.read_bytes()
    digest = sha256(data)
    # OpenCV fills the missing part of a cut-off JPEG with grey and does not fail.
    if JPEG_END not in data[-4096:]:
        return PhotoRecord(image_id, "truncated", sha256=digest)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return PhotoRecord(image_id, "unreadable", sha256=digest)
    pixels = image.astype(np.uint8)
    height, width = pixels.shape[:2]
    result = prepare(pixels, size)
    done, encoded = cv2.imencode(".jpg", result.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not done:
        raise RuntimeError(f"could not encode {image_id}")
    write_bytes(prepared / f"{image_id}.jpg", encoded.tobytes())
    return PhotoRecord(image_id, "ok", width, height, digest, result.field_found, result.upsampled)


def prepared_folder(work: Path, size: int, quality: int) -> Path:
    return work / f"prepared_v{PREPARE_VERSION}_{size}px_q{quality}"


def process_all(
    image_ids: list[str],
    originals: Path,
    work: Path,
    size: int,
    quality: int,
    workers: int,
    part_size: int = PART_SIZE,
) -> pd.DataFrame:
    """Process every photo, one part at a time. Finished parts are not repeated.

    A part with a missing or damaged photo is not saved, so the next run tries it again.
    """
    if not originals.is_dir():
        raise FileNotFoundError(f"photo folder not found: {originals}")
    settings = json.dumps([PREPARE_VERSION, image_ids, str(originals), size, quality, part_size])
    parts = work / "parts" / sha256(settings.encode())[:16]
    task = partial(
        process_photo,
        originals=originals,
        prepared=prepared_folder(work, size, quality),
        size=size,
        quality=quality,
    )
    # "spawn" is the only method on Windows. Using it everywhere means the
    # tests on Linux exercise the same path.
    context = multiprocessing.get_context("spawn")
    records: list[dict[str, object]] = []
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        for number, ids in enumerate(_chunks(image_ids, part_size)):
            path = parts / f"{number:04d}.json"
            if path.exists():
                rows = json.loads(path.read_bytes())
            else:
                rows = [asdict(record) for record in pool.map(task, ids, chunksize=8)]
                if all(row["status"] == "ok" for row in rows):
                    write_bytes(path, json.dumps(rows).encode())
                print(f"photos: {min((number + 1) * part_size, len(image_ids))}/{len(image_ids)}")
            records.extend(rows)
    return pd.DataFrame(records)


def _chunks(items: list[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
