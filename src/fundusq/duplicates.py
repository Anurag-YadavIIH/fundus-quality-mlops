"""Find the same photo filed under different patient IDs.

`merge_matching` replaces the union-find clusters in retinaprep.dedupe, which
joined thousands of unrelated photos through long chains at full scale. The
block-wise all-pairs product follows the idea of `_hamming_pairs_chunked` there.
The code is new.
"""

from __future__ import annotations

from itertools import groupby
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from fundusq.fingerprint import COARSE_SIDE, FINE_SIDE, Floats, similarity, structure
from fundusq.prepare import Image

BLOCK = 1024
Pair = tuple[str, str]
Candidate = tuple[int, int, float]


def read_prepared(folder: Path, image_id: str) -> Image:
    image = cv2.imread(str(folder / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"prepared photo missing: {image_id}")
    return image.astype(np.uint8)


def find_pairs(photos: pd.DataFrame, prepared: Path, candidate_min: float) -> pd.DataFrame:
    """Score every candidate pair. Returns image_a, image_b, coarse and score.

    Pairs from one patient are left out: they are two eyes, and the split keeps
    a patient together anyway.

    The fine maps do not fit in memory, and making one takes about 20 times as long
    as comparing two. So each is made once and kept in a file until the scoring ends.
    """
    ids = photos["image_id"].tolist()
    patients = photos["patient_id"].to_numpy()
    maps_path = prepared.parent / "fine_maps.f32"
    try:
        candidates = _candidates(_make_maps(ids, prepared, maps_path), patients, candidate_min)
        scores = _fine_scores(candidates, maps_path)
    finally:
        maps_path.unlink(missing_ok=True)
    rows = [(ids[a], ids[b], score, scores[a, b]) for a, b, score in candidates]
    return pd.DataFrame(rows, columns=["image_a", "image_b", "coarse", "score"])


def _make_maps(ids: list[str], prepared: Path, maps_path: Path) -> Floats:
    """Write every fine map to one file, in order, and return the coarse maps."""
    coarse = np.zeros((len(ids), COARSE_SIDE * COARSE_SIDE), np.float32)
    with maps_path.open("wb") as file:
        for row, image_id in enumerate(ids):
            image = read_prepared(prepared, image_id)
            flat = structure(image, COARSE_SIDE).ravel()
            length = float(np.linalg.norm(flat))
            coarse[row] = flat / length if length > 0 else 0.0
            file.write(structure(image, FINE_SIDE).tobytes())
            if (row + 1) % BLOCK == 0 or row + 1 == len(ids):
                print(f"maps: {row + 1}/{len(ids)}")
    return coarse


def _read_maps(file: BinaryIO, start: int, count: int) -> Floats:
    size = FINE_SIDE * FINE_SIDE * np.dtype(np.float32).itemsize
    file.seek(start * size)
    data = np.frombuffer(file.read(count * size), np.float32)
    return data.reshape(-1, FINE_SIDE, FINE_SIDE)


def _fine_scores(candidates: list[Candidate], maps_path: Path) -> dict[tuple[int, int], float]:
    """Hold one block of first photos in memory and read the second photos in file order.

    Reading in order matters, because jumping around a hard disk is slow.
    """
    scores: dict[tuple[int, int], float] = {}
    ordered = sorted((a // BLOCK, b, a) for a, b, _ in candidates)
    with maps_path.open("rb") as file:
        for block, in_block in groupby(ordered, key=lambda item: item[0]):
            first = _read_maps(file, block * BLOCK, BLOCK)
            for b, group in groupby(in_block, key=lambda item: item[1]):
                second = _read_maps(file, b, 1)[0]
                for _, _, a in group:
                    scores[a, b] = similarity(first[a - block * BLOCK], second)
            print(f"pairs: {len(scores)}/{len(candidates)}")
    return scores


def _candidates(coarse: Floats, patients: NDArray[np.int64], minimum: float) -> list[Candidate]:
    found = []
    for start in range(0, len(coarse), BLOCK):
        scores = coarse[start : start + BLOCK] @ coarse.T
        for a, b in np.argwhere(scores >= minimum):
            first, second = int(a) + start, int(b)
            if first < second and patients[first] != patients[second]:
                found.append((first, second, float(scores[a, b])))
    return found


def merge_matching(pairs: pd.DataFrame, duplicate_min: float) -> list[list[str]]:
    """Clusters in which every photo matches every other photo."""
    strong = pairs[pairs["score"] >= duplicate_min].sort_values(
        ["score", "image_a", "image_b"], ascending=[False, True, True]
    )
    ordered: list[Pair] = list(zip(strong["image_a"], strong["image_b"], strict=True))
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
