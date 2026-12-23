"""Find the same photo filed under different patient IDs.

`merge_matching` replaces the union-find clusters in retinaprep.dedupe, which
joined thousands of unrelated photos through long chains at full scale. The
block-wise all-pairs product follows the idea of `_hamming_pairs_chunked` there.
The code is new.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from fundusq.fingerprint import COARSE_SIDE, FINE_SIDE, Floats, similarity, structure
from fundusq.prepare import Image

BLOCK = 1024
Pair = tuple[str, str]


def read_prepared(folder: Path, image_id: str) -> Image:
    image = cv2.imread(str(folder / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"prepared photo missing: {image_id}")
    return image.astype(np.uint8)


def find_pairs(photos: pd.DataFrame, prepared: Path, candidate_min: float) -> pd.DataFrame:
    """Score every candidate pair. Returns image_a, image_b, coarse and score.

    Pairs from one patient are left out: they are two eyes, and the split keeps
    a patient together anyway.
    """
    ids = photos["image_id"].tolist()
    patients = photos["patient_id"].to_numpy()
    coarse = np.zeros((len(ids), COARSE_SIDE * COARSE_SIDE), np.float32)
    for row, image_id in enumerate(ids):
        flat = structure(read_prepared(prepared, image_id), COARSE_SIDE).ravel()
        length = float(np.linalg.norm(flat))
        coarse[row] = flat / length if length > 0 else 0.0

    @lru_cache(maxsize=512)
    def fine(index: int) -> Floats:
        return structure(read_prepared(prepared, ids[index]), FINE_SIDE)

    rows = [
        (ids[a], ids[b], score, similarity(fine(a), fine(b)))
        for a, b, score in _candidates(coarse, patients, candidate_min)
    ]
    return pd.DataFrame(rows, columns=["image_a", "image_b", "coarse", "score"])


def _candidates(
    coarse: Floats, patients: NDArray[np.int64], minimum: float
) -> list[tuple[int, int, float]]:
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
