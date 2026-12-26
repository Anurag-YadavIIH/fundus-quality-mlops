"""Compare two prepared photos by their fine structure, not their colour.

`retinaprep.dedupe` compared raw pixel values. Its notes record that true and
false pairs were not clearly separated, because colour and brightness changes
count as difference. Here slow changes in brightness are removed first, so what
is left is mostly vessels, the disc edge and lesions. The code is new.

`screen_map` only helps to pick pairs. `lined_up` decides: it counts small details, such
as vessel branches, that sit in the same arrangement in both photos.

Raise CHECK_VERSION in duplicates.py after any change here that can change the pairs or
their counts. Without that, the sets step accepts pairs made by the old code.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from fundusq.prepare import Image, field_mask

Floats = NDArray[np.float32]
Looks = NDArray[np.uint8]
# Where each detail is, and what it looks like.
Details = tuple[Floats, Looks]

STRUCTURE_SIDE = 64
STRUCTURE_MARGIN = 5  # squares of the structure map
SCREEN_SIDE = 32

MAX_DETAILS = 1500
EDGE_MARGIN = 41  # pixels of a 512 px photo
CLEAR_WINNER = 0.75  # the best partner must be this much closer than the second best
MAX_OFF = 4.0  # pixels a detail may miss its place by, in a 512 px photo
MAX_ZOOM = 2.0  # prepared photos show the retina at one size, so a copy is near 1


def screen_map(image: Image) -> Floats:
    """A small map of the structure, scaled so that a map times itself gives 1."""
    blocks = _structure(image).reshape(SCREEN_SIDE, 2, SCREEN_SIDE, 2)
    small = np.asarray(blocks.mean(axis=(1, 3)), np.float32)
    length = float(np.linalg.norm(small))
    return small / length if length > 0 else small


def _away_from_edge(mask: NDArray[np.uint8], margin: int) -> NDArray[np.uint8]:
    """The mask without its rim, because the field edge looks alike in every photo.

    Outside the photo counts as black, so a field cut off by the frame loses its rim too.
    """
    kernel = np.ones((margin, margin), np.uint8)
    inner = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return inner.astype(np.uint8)


def _structure(image: Image) -> Floats:
    """Local contrast of the green channel. Zero outside the retina."""
    side = STRUCTURE_SIDE
    mask = field_mask(image)
    if mask is None:
        return np.zeros((side, side), np.float32)
    small = cv2.resize(image[:, :, 1], (side, side), interpolation=cv2.INTER_AREA)
    green = small.astype(np.float32)
    inside = cv2.resize(mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
    core = _away_from_edge(inside.astype(np.uint8), STRUCTURE_MARGIN)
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


def details(image: Image) -> Details | None:
    """Small distinctive spots inside the retina, or None if there are too few."""
    mask = field_mask(image)
    if mask is None:
        return None
    core = _away_from_edge(mask.astype(np.uint8), EDGE_MARGIN)
    green = cv2.createCLAHE(3.0, (8, 8)).apply(image[:, :, 1])
    spots, looks = cv2.SIFT.create(MAX_DETAILS, contrastThreshold=0.02).detectAndCompute(
        green, core
    )
    if len(spots) < 8:
        return None
    return np.array([spot.pt for spot in spots], np.float32), np.asarray(looks, np.uint8)


def clear_partners(a: Looks, b: Looks) -> tuple[NDArray[np.intp], NDArray[np.intp], Floats]:
    """Details of `a` whose best partner in `b` is much closer than the second best.

    Returns the rows in `a`, their partners in `b`, and the squared distances.

    The same matches as OpenCV's brute force matcher, several times faster. The values
    are whole numbers, and every step stays below 2**24, so float32 is exact.
    """
    x, y = a.astype(np.float32), b.astype(np.float32)
    # Worked out in place. New arrays for each step took longer than the matrix product.
    distance = x @ y.T
    distance *= -2
    distance += (x**2).sum(1)[:, None]
    distance += (y**2).sum(1)[None, :]
    rows = np.arange(len(x))
    best = distance.argmin(axis=1)
    nearest = distance[rows, best]
    distance[rows, best] = np.inf
    clear = nearest < CLEAR_WINNER**2 * distance.min(axis=1)
    return rows[clear], best[clear], nearest[clear]


def lined_up(a: Details | None, b: Details | None) -> int:
    """How many details of one photo land on their partner after one shift, turn and zoom.

    Without the two guards, a fit that shrinks one photo to a dot counts every detail
    whose partner is at that dot. On real photos that gave up to 235 false points.
    """
    if a is None or b is None:
        return 0
    left, right, distance = clear_partners(a[1], b[1])
    # Each detail of `b` keeps only its closest partner.
    closest_first = np.argsort(distance, kind="stable")
    keep = np.sort(closest_first[np.unique(right[closest_first], return_index=True)[1]])
    left, right = left[keep], right[keep]
    if len(left) < 6:
        return 0
    move, inside = cv2.estimateAffinePartial2D(
        a[0][left],
        b[0][right],
        method=cv2.RANSAC,
        ransacReprojThreshold=MAX_OFF,
    )
    if move is None or not 1 / MAX_ZOOM <= np.hypot(move[0, 0], move[1, 0]) <= MAX_ZOOM:
        return 0
    return int(inside.sum())
