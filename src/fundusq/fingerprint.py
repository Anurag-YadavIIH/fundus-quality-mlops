"""Compare two prepared photos by their fine structure, not their colour.

`retinaprep.dedupe` compared raw pixel values. Its notes record that true and
false pairs were not clearly separated, because colour and brightness changes
count as difference. Here slow changes in brightness are removed first, so what
is left is mostly vessels, the disc edge and lesions. The code is new.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from fundusq.prepare import Image, field_mask

Floats = NDArray[np.float32]

FINE_SIDE = 256
COARSE_SIDE = 64
MAX_SHIFT = 0.10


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


def _correlation(a: Floats, b: Floats) -> float:
    both = (a != 0) & (b != 0)
    if both.sum() < 0.1 * a.size:
        return 0.0
    x, y = a[both] - a[both].mean(), b[both] - b[both].mean()
    scale = float(np.sqrt((x**2).sum() * (y**2).sum()))
    return float((x * y).sum()) / scale if scale > 0 else 0.0
