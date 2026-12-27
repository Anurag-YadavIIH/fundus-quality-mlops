"""The three grades, and how probabilities become one of them. Training and service share this."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

GRADES = ["Good", "Usable", "Reject"]
REJECT = GRADES.index("Reject")
REJECT_FLOOR = 0.85  # the safety floor in docs/PROTOCOL.md
Numbers = NDArray[np.float64]
Codes = NDArray[np.int64]


def called(probabilities: Numbers, cutoff: float | None) -> Codes:
    """The grade a model gives. Reject comes first, then the larger of Good and Usable."""
    if cutoff is None:
        return probabilities.argmax(axis=1)
    rest = probabilities[:, :REJECT].argmax(axis=1)
    return np.where(probabilities[:, REJECT] >= cutoff, REJECT, rest)
