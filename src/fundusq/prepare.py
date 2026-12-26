"""Turn one original photo into one standard 512 px square.

Every resolution group goes through this same code, so a difference between
groups cannot come from different preparation.

The idea of finding the field by threshold and largest region comes from
`detect_fov` in retinaprep.quality
(https://github.com/Anurag-YadavIIH/retinal-dataset-audit). The code here is new:
it works on a small copy, so the result does not depend on the photo's size.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]

DETECT_SIDE = 1024
FIELD_THRESHOLD = 15
MIN_FIELD_FRACTION = 0.10


@dataclass(frozen=True)
class Prepared:
    image: Image
    field_found: bool
    upsampled: bool


def field_mask(image: Image) -> NDArray[np.bool_] | None:
    """Mask of the visible retina, or None if there is no clear field.

    Uses the brightest channel, because a dark retina is still partly red.
    """
    brightest = image.max(axis=2)
    binary = (brightest > FIELD_THRESHOLD).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < MIN_FIELD_FRACTION * binary.size:
        return None
    return np.asarray(labels == largest)


def away_from_edge(mask: NDArray[np.uint8], margin: int) -> NDArray[np.uint8]:
    """The mask without its rim, because the field edge looks alike in every photo.

    Outside the photo counts as black, so a field cut off by the frame loses its rim too.
    """
    kernel = np.ones((margin, margin), np.uint8)
    inner = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return inner.astype(np.uint8)


def _field_box(image: Image) -> tuple[int, int, int, int] | None:
    """Left, top, right, bottom of the field in original pixels."""
    height, width = image.shape[:2]
    scale = min(1.0, DETECT_SIDE / max(height, width))
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(image, small_size, interpolation=cv2.INTER_AREA).astype(np.uint8)
    mask = field_mask(small)
    if mask is None:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    to_x, to_y = width / small_size[0], height / small_size[1]
    return (
        int(cols[0] * to_x),
        int(rows[0] * to_y),
        min(width, int(np.ceil((cols[-1] + 1) * to_x))),
        min(height, int(np.ceil((rows[-1] + 1) * to_y))),
    )


def prepare(image: Image, size: int) -> Prepared:
    """Crop to the field, pad to a square with black, then resize.

    The aspect ratio is kept. A photo with no clear field keeps its full frame
    and is flagged, because a very dark photo is a valid Reject example.
    """
    box = _field_box(image)
    if box is not None:
        left, top, right, bottom = box
        image = image[top:bottom, left:right]
    height, width = image.shape[:2]
    side = max(height, width)
    square = np.zeros((side, side, 3), np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top : top + height, left : left + width] = image
    upsampled = side < size
    method = cv2.INTER_CUBIC if upsampled else cv2.INTER_AREA
    resized = cv2.resize(square, (size, size), interpolation=method).astype(np.uint8)
    return Prepared(resized, field_found=box is not None, upsampled=upsampled)
