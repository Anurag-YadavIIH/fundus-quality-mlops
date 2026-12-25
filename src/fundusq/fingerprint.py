"""Compare two prepared photos by their fine structure, not their colour.

`retinaprep.dedupe` compared raw pixel values. Its notes record that true and
false pairs were not clearly separated, because colour and brightness changes
count as difference. Here slow changes in brightness are removed first, so what
is left is mostly vessels, the disc edge and lesions. The code is new.

`similarity` only picks candidates. On real photos it gave 0.79 to two different eyes
and 0.40 to a real copy. `lined_up` decides: it counts small details, such as vessel
branches, that sit in the same arrangement in both photos.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from fundusq.prepare import Image, field_mask

Floats = NDArray[np.float32]
# Where each detail is, and what it looks like.
Details = tuple[Floats, NDArray[np.uint8]]

FINE_SIDE = 256
COARSE_SIDE = 64
MAX_SHIFT = 0.10

MAX_DETAILS = 1500
EDGE_MARGIN = 41  # the field edge looks alike in every photo, so leave it out
CLEAR_WINNER = 0.75  # the best partner must be this much closer than the second best
MAX_OFF = 4.0  # pixels a detail may miss its place by, in a 512 px photo


def structure(image: Image, side: int) -> Floats:
    """Local contrast of the green channel. Zero outside the retina."""
    mask = field_mask(image)
    if mask is None:
        return np.zeros((side, side), np.float32)
    small = cv2.resize(image[:, :, 1], (side, side), interpolation=cv2.INTER_AREA)
    green = small.astype(np.float32)
    inside = cv2.resize(mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
    # The field edge looks the same in every photo, so leave it out.
    margin = max(3, side // 16) | 1
    bordered = cv2.copyMakeBorder(inside, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    core = cv2.erode(bordered, np.ones((margin, margin), np.uint8))[1:-1, 1:-1]
    weight = inside.astype(np.float32)
    sigma = side / 24

    def local_mean(values: Floats) -> Floats:
        total = cv2.GaussianBlur(values * weight, (0, 0), sigma)
        share = cv2.GaussianBlur(weight, (0, 0), sigma)
        return np.asarray(total / np.maximum(share, 1e-3), np.float32)

    detail = green - local_mean(green)
    spread = np.sqrt(local_mean(detail**2))
    result = np.where(core > 0, detail / (spread + 1.0), 0.0)
    return np.asarray(result, np.float32)


def similarity(a: Floats, b: Floats) -> float:
    """Correlation of two structure maps after undoing a small shift. 1 is identical."""
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    best = _correlation(a, b)
    limit = MAX_SHIFT * a.shape[0]
    if abs(dx) <= limit and abs(dy) <= limit:
        move = np.array([[1, 0, -dx], [0, 1, -dy]], np.float32)
        moved = cv2.warpAffine(b, move, (b.shape[1], b.shape[0]))
        best = max(best, _correlation(a, np.asarray(moved, np.float32)))
    return best


def details(image: Image) -> Details | None:
    """Small distinctive spots inside the retina, or None if there are too few."""
    mask = field_mask(image)
    if mask is None:
        return None
    bordered = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    core = cv2.erode(bordered, np.ones((EDGE_MARGIN, EDGE_MARGIN), np.uint8))[1:-1, 1:-1]
    green = cv2.createCLAHE(3.0, (8, 8)).apply(image[:, :, 1])
    spots, looks = cv2.SIFT.create(MAX_DETAILS, contrastThreshold=0.02).detectAndCompute(
        green, core
    )
    if len(spots) < 8:
        return None
    return np.array([spot.pt for spot in spots], np.float32), np.asarray(looks, np.uint8)


def lined_up(a: Details | None, b: Details | None) -> int:
    """How many details of one photo land on their partner after one shift, turn and zoom."""
    if a is None or b is None:
        return 0
    partners = [
        best
        for best, second in cv2.BFMatcher().knnMatch(a[1], b[1], k=2)
        if best.distance < CLEAR_WINNER * second.distance
    ]
    if len(partners) < 6:
        return 0
    move, inside = cv2.estimateAffinePartial2D(
        a[0][[match.queryIdx for match in partners]],
        b[0][[match.trainIdx for match in partners]],
        method=cv2.RANSAC,
        ransacReprojThreshold=MAX_OFF,
    )
    return 0 if move is None else int(inside.sum())


def _correlation(a: Floats, b: Floats) -> float:
    both = (a != 0) & (b != 0)
    if both.sum() < 0.1 * a.size:
        return 0.0
    x, y = a[both] - a[both].mean(), b[both] - b[both].mean()
    scale = float(np.sqrt((x**2).sum() * (y**2).sum()))
    return float((x * y).sum()) / scale if scale > 0 else 0.0
