"""A simple filter: does a prepared photo look like a retina? It is not a trained model.

A retina is a disc on black, so the corners of its frame are dark, even when the top and
bottom are cut off. An ordinary picture fills its corners. The limits were set on
old_train only, where they refuse 5 of 4,368 photos. docs/PHASE_3_PLAN.md allows 21.
"""

from __future__ import annotations

import numpy as np

from fundusq.prepare import Image, field_mask

MAX_CORNERS = 0.30  # share of the corners that is lit
MIN_AREA = 0.40  # share of the square that is lit
MIN_RED = -0.05  # from -1, all blue, to 1, all red. Some real photos are nearly grey.
CORNER = 12  # a corner is this part of the shorter side


def looks_like_a_retina(prepared: Image) -> bool:
    field = field_mask(prepared)
    if field is None or field.mean() < MIN_AREA:
        return False
    rows, cols = np.flatnonzero(field.any(axis=1)), np.flatnonzero(field.any(axis=0))
    frame = field[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    side = max(1, min(frame.shape) // CORNER)
    ends = (slice(None, side), slice(-side, None))
    corners = np.mean([frame[row, col].mean() for row in ends for col in ends])
    blue, red = prepared[..., 0][field].mean(), prepared[..., 2][field].mean()
    return bool(corners <= MAX_CORNERS and (red - blue) / (red + blue + 1) >= MIN_RED)
