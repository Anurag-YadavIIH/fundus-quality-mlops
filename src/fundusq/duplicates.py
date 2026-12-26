"""Find the same photo filed under different patient IDs.

`merge_matching` replaces the union-find clusters in retinaprep.dedupe, which
joined thousands of unrelated photos through long chains at full scale. The
block-wise all-pairs product follows the idea of `_hamming_pairs_chunked` there.
The code is new.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryFile
from typing import IO

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from fundusq.fingerprint import SCREEN_SIDE, Details, Floats, details, lined_up, screen_map
from fundusq.prepare import Image

# Raise this when the screen or the detail count changes, so old pairs are not reused.
CHECK_VERSION = 2
BLOCK = 1024
MAX_SHIFT = 5  # squares of the screen map, about 15% of its width
WORKERS = 4
RowPair = tuple[int, int]


def read_prepared(folder: Path, image_id: str) -> Image:
    image = cv2.imread(str(folder / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"prepared photo missing: {image_id}")
    return image.astype(np.uint8)


def find_pairs(
    photos: pd.DataFrame, prepared: Path, partners: int, unclear_from: int
) -> pd.DataFrame:
    """Pick the pairs worth checking and count the details that line up in each.

    Returns image_a, image_b, rank and points. Rank is the place among the best
    partners, or 0 for a pair checked only because its patients share another pair.

    Pairs from one patient are left out: they are two eyes, and the split keeps
    a patient together anyway.
    """
    ids = photos["image_id"].tolist()
    patients = photos["patient_id"].to_numpy()
    # In the work folder, because the file is large and the system folder may be small.
    with TemporaryFile(dir=prepared.parent) as file:
        store = _DetailStore(file)
        maps = _read_photos(ids, prepared, store)
        ranks = best_partners(maps, patients, partners)
        points = store.count_points(list(ranks))
        matched = [pair for pair, count in points.items() if count >= unclear_from]
        others = _pairs_of_same_patients(matched, patients) - ranks.keys()
        points |= store.count_points(list(others))
    rows = [(ids[a], ids[b], ranks.get((a, b), 0), points[a, b]) for a, b in sorted(points)]
    return pd.DataFrame(rows, columns=["image_a", "image_b", "rank", "points"])


class _DetailStore:
    """Details of every photo, in one temporary file. They do not fit in memory."""

    def __init__(self, file: IO[bytes]) -> None:
        self.file = file
        self.places: list[tuple[int, int]] = []  # start in the file, number of details

    def add(self, found: Details | None) -> None:
        self.places.append((self.file.tell(), 0 if found is None else len(found[0])))
        if found is not None:
            self.file.write(found[0].tobytes() + found[1].tobytes())

    def read(self, row: int) -> Details | None:
        start, count = self.places[row]
        if count == 0:
            return None
        self.file.seek(start)
        spots = np.frombuffer(self.file.read(count * 8), np.float32).reshape(count, 2)
        return spots, np.frombuffer(self.file.read(count * 128), np.uint8).reshape(count, 128)

    def count_points(self, pairs: list[RowPair]) -> dict[RowPair, int]:
        """Hold one block of first photos in memory and read the second ones in file order.

        Reading in order matters, because jumping around a hard disk is slow.
        """
        points: dict[RowPair, int] = {}
        ordered = sorted((a // BLOCK, b, a) for a, b in pairs)
        for _, in_block in groupby(ordered, key=lambda item: item[0]):
            block = list(in_block)
            first = {a: self.read(a) for a in sorted({a for _, _, a in block})}
            for b, group in groupby(block, key=lambda item: item[1]):
                second = self.read(b)
                for _, _, a in group:
                    points[a, b] = lined_up(first[a], second)
            del first  # before the next block is read, or two are in memory at once
            print(f"checked: {len(points)}/{len(pairs)}", flush=True)
        return points


def _read_photos(ids: list[str], prepared: Path, store: _DetailStore) -> Floats:
    """Read each photo once. Keep its details in the store and return the screen maps."""

    def look(image_id: str) -> tuple[Floats, Details | None]:
        image = read_prepared(prepared, image_id)
        return screen_map(image), details(image)

    maps = np.zeros((len(ids), SCREEN_SIDE, SCREEN_SIDE), np.float32)
    with ThreadPoolExecutor(WORKERS) as pool:
        for start in range(0, len(ids), BLOCK):
            for row, (small, found) in enumerate(pool.map(look, ids[start : start + BLOCK]), start):
                maps[row] = small
                store.add(found)
            print(f"read: {min(start + BLOCK, len(ids))}/{len(ids)}", flush=True)
    return maps


def best_partners(maps: Floats, patients: NDArray[np.int64], partners: int) -> dict[RowPair, int]:
    """The best partners of each photo from other patients, at the best shift.

    Gives each pair its place, 1 for the best. If both photos picked the pair, the
    better place counts.
    """
    ranks: dict[RowPair, int] = {}
    everyone = maps.reshape(len(maps), -1).T
    shifts = range(-MAX_SHIFT, MAX_SHIFT + 1)
    for start in range(0, len(maps), BLOCK):
        block = maps[start : start + BLOCK]
        scores = np.zeros((len(block), len(maps)), np.float32)
        for down in shifts:
            for right in shifts:
                moved = np.roll(block, (down, right), axis=(1, 2)).reshape(len(block), -1)
                np.maximum(scores, moved @ everyone, out=scores)
        scores[patients[start : start + BLOCK, None] == patients[None, :]] = 0
        for row, order in enumerate(np.argsort(-scores, axis=1)[:, :partners], start):
            for place, partner in enumerate(order.tolist(), 1):
                if scores[row - start, partner] > 0:
                    pair = (min(row, partner), max(row, partner))
                    ranks[pair] = min(place, ranks.get(pair, place))
        print(f"screened: {start + len(block)}/{len(maps)}", flush=True)
    return ranks


def _pairs_of_same_patients(pairs: list[RowPair], patients: NDArray[np.int64]) -> set[RowPair]:
    """Every pair between the photos of two patients who share one of `pairs`."""
    rows_of: dict[int, list[int]] = {}
    for row, patient in enumerate(patients.tolist()):
        rows_of.setdefault(patient, []).append(row)
    return {
        (min(x, y), max(x, y))
        for a, b in pairs
        for x in rows_of[int(patients[a])]
        for y in rows_of[int(patients[b])]
    }


def is_unclear(pairs: pd.DataFrame, unclear_from: int, same_from: int) -> pd.Series[bool]:
    return (pairs["points"] >= unclear_from) & (pairs["points"] < same_from)


def decide(
    pairs: pd.DataFrame, judged: pd.DataFrame, unclear_from: int, same_from: int
) -> pd.Series[bool]:
    """Say for each pair if it is the same photo. A person judges the unclear ones."""
    if not judged["same"].isin(["yes", "no"]).all():
        raise ValueError("judged pairs must say yes or no")
    names = zip(judged["image_a"], judged["image_b"], strict=True)
    answers = dict(zip(names, judged["same"] == "yes", strict=True))
    same = pairs["points"] >= same_from
    unclear = pairs[is_unclear(pairs, unclear_from, same_from)]
    waiting = 0
    for row, a, b in zip(unclear.index, unclear["image_a"], unclear["image_b"], strict=True):
        if (a, b) in answers:
            same[row] = answers[a, b]
        else:
            waiting += 1
    if waiting:
        raise ValueError(f"{waiting} unclear pairs are not judged yet. Look at the review page.")
    return same


def merge_matching(pairs: pd.DataFrame) -> list[list[str]]:
    """Clusters in which every photo matches every other photo."""
    strong = pairs[pairs["same"]].sort_values(
        ["points", "image_a", "image_b"], ascending=[False, True, True]
    )
    ordered: list[tuple[str, str]] = list(zip(strong["image_a"], strong["image_b"], strict=True))
    matched = {frozenset(pair) for pair in ordered}
    cluster_of: dict[str, set[str]] = {}
    for a, b in ordered:
        left, right = cluster_of.get(a, {a}), cluster_of.get(b, {b})
        if left is right:
            continue
        if all(frozenset((x, y)) in matched for x in left for y in right):
            merged = left | right
            for member in merged:
                cluster_of[member] = merged
    unique = {id(cluster): cluster for cluster in cluster_of.values()}
    return sorted(sorted(cluster) for cluster in unique.values())


def choose_removed(clusters: list[list[str]], photos: pd.DataFrame) -> set[str]:
    """Keep one photo per cluster: the lowest patient ID, then left before right.

    The choice ignores size and grade, so it does not favour any group or label.
    """
    order = {row.image_id: (row.patient_id, row.eye) for row in photos.itertuples()}
    return {
        member
        for cluster in clusters
        for member in sorted(cluster, key=lambda image_id: order[image_id])[1:]
    }
