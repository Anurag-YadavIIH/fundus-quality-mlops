"""Compare the last photos with the reference. The rules are in docs/PHASE_5_PLAN.md.

A photo is one row of numbers: each signal in SIGNALS. No photo is kept.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from fundusq.features import FEATURES
from fundusq.grades import GRADES, Numbers

SIGNALS = [*FEATURES, "confidence", "grade"]
GRADE = SIGNALS.index("grade")
# The signals that each measure looks at. KS needs an order, so it skips the grade.
JUDGED = {"psi": SIGNALS, "ks": SIGNALS[:GRADE]}
MEASURES = tuple(JUDGED)
WINDOW, EVERY = 200, 50
BINS = 10
HALF_A_PHOTO = 0.5  # added to each bin, so that an empty one gives no infinite value


def row(features: Mapping[str, float], probabilities: Numbers, grade: int) -> Numbers:
    return np.array([*(features[name] for name in FEATURES), probabilities.max(), grade], float)


class Reference:
    """The normal photos, ready to be compared with many windows."""

    def __init__(self, rows: Numbers) -> None:
        if rows.ndim != 2 or rows.shape[1] != len(SIGNALS):
            raise ValueError(f"need one column for each of {len(SIGNALS)} signals")
        self.rows = rows
        self._sorted = np.sort(rows, axis=0)
        tenths = np.arange(1, BINS) / BINS
        self._edges: list[Numbers] = [
            np.unique(np.quantile(rows[:, s], tenths)) for s in range(len(SIGNALS))
        ]
        self._edges[GRADE] = np.arange(1, len(GRADES), dtype=np.float64) - 0.5
        self._shares = [self._share(rows[:, s], s) for s in range(len(SIGNALS))]

    def _share(self, values: Numbers, signal: int) -> Numbers:
        edges = self._edges[signal]
        places = np.searchsorted(edges, values, side="right")
        counts = np.bincount(places, minlength=len(edges) + 1) + HALF_A_PHOTO
        shares: Numbers = counts / counts.sum()
        return shares

    def psi(self, window: Numbers) -> Numbers:
        found = []
        for s, normal in enumerate(self._shares):
            now = self._share(window[:, s], s)
            found.append(((now - normal) * np.log(now / normal)).sum())
        return np.array(found)

    def ks(self, window: Numbers) -> Numbers:
        """The largest gap between the two cumulative curves. The grade is skipped."""
        found = []
        for s in range(GRADE):  # the grade is the last signal
            normal, now = self._sorted[:, s], np.sort(window[:, s])
            # The gap is largest at a value of the window or just before one.
            before, at = (
                np.searchsorted(normal, now, side) / len(normal)
                - np.searchsorted(now, now, side) / len(now)
                for side in ("left", "right")
            )
            found.append(max(np.abs(before).max(), np.abs(at).max()))
        return np.array(found)

    def measure(self, window: Numbers) -> dict[str, Numbers]:
        return {"psi": self.psi(window), "ks": self.ks(window)}


def set_thresholds(normal: Numbers, accepted: float) -> Numbers:
    """One threshold for each signal, all at the same quantile of the normal windows.

    `normal` has one row for each window. The quantile is the lowest one at which no more
    than `accepted` of the windows are over any threshold.
    """
    windows = len(normal)
    in_order = np.sort(normal, axis=0)
    low, high = 0, windows - 1  # at the highest value of each signal, nothing is over
    while low < high:
        middle = (low + high) // 2
        if (normal > in_order[middle]).any(axis=1).mean() <= accepted:
            high = middle
        else:
            low = middle + 1
    thresholds: Numbers = in_order[low]
    return thresholds


@dataclass(frozen=True)
class Judgement:
    """`values` and `thresholds` have one entry for each signal of a measure."""

    values: dict[str, Numbers]
    thresholds: dict[str, Numbers]

    def over(self, measure: str) -> list[str]:
        """The signals that raise the alert."""
        pairs = zip(JUDGED[measure], self.values[measure], self.thresholds[measure], strict=True)
        return [name for name, value, limit in pairs if value > limit]


class Watch:
    """Keeps the numbers of the last photos and judges them after every few."""

    def __init__(self, reference: Reference, thresholds: dict[str, Numbers]) -> None:
        for measure, signals in JUDGED.items():
            # Without its limit, a signal would stay silent and nobody would notice.
            limits = thresholds.get(measure, np.array([]))
            if len(limits) != len(signals) or not np.isfinite(limits).all():
                raise ValueError(f"the drift limits for {measure} are not complete")
        self._reference, self._thresholds = reference, thresholds
        self._last: deque[Numbers] = deque(maxlen=WINDOW)
        self._seen = 0

    def add(self, photo: Numbers) -> Judgement | None:
        """A judgement, or None when it is not time for one."""
        self._last.append(photo)
        self._seen += 1
        if len(self._last) < WINDOW or self._seen % EVERY:
            return None
        return Judgement(self._reference.measure(np.array(self._last)), self._thresholds)
