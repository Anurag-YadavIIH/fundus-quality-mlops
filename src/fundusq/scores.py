"""The scores in docs/PROTOCOL.md, with intervals from resampling linked patients.

Every score here is made from sums over photos. So the sums are worked out once for
each patient unit, and a bootstrap sample only adds up units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fundusq.labels import GRADES as GRADE_NAMES

GRADES = list(GRADE_NAMES.values())
REJECT = GRADES.index("Reject")
BINS = 10
Numbers = NDArray[np.float64]
Codes = NDArray[np.int64]
Scores = dict[str, float]


@dataclass(frozen=True)
class Answers:
    """True grades and one model's probabilities, for the same photos in the same order."""

    truth: Codes
    units: Codes
    probabilities: Numbers  # one row per photo: Good, Usable, Reject
    cutoff: float | None = None  # None means the most likely grade


def codes(grades: list[str]) -> Codes:
    return np.array([GRADES.index(grade) for grade in grades], np.int64)


def called(probabilities: Numbers, cutoff: float | None) -> Codes:
    """The grade a model gives. Reject comes first, then the larger of Good and Usable."""
    if cutoff is None:
        return probabilities.argmax(axis=1)
    rest = probabilities[:, :REJECT].argmax(axis=1)
    return np.where(probabilities[:, REJECT] >= cutoff, REJECT, rest)


def score(answers: Answers) -> Scores:
    return {name: float(value) for name, value in _from_sums(_sums(answers).sum(axis=0)).items()}


def intervals(answers: Answers, samples: int, seed: int) -> dict[str, tuple[float, float]]:
    """95% interval of each score."""
    return _limits(_from_sums(_draws(answers, samples, seed)))


def paired_difference(
    first: Answers, second: Answers, samples: int, seed: int
) -> dict[str, tuple[float, float]]:
    """95% interval of the first model minus the second, on the same bootstrap samples."""
    if not (
        np.array_equal(first.truth, second.truth) and np.array_equal(first.units, second.units)
    ):
        raise ValueError("the two models must be scored on the same photos in the same order")
    one = _from_sums(_draws(first, samples, seed))
    two = _from_sums(_draws(second, samples, seed))
    return _limits({name: one[name] - two[name] for name in one})


def choose_cutoff(truth: Codes, probabilities: Numbers, reject_target: float) -> float:
    """The best macro F1 among cut-offs that find enough Reject photos.

    Every Reject probability in the data is tried. If two are equally good, the lower
    one is taken, because it misses fewer Reject photos.
    """
    units = np.arange(len(truth))
    best, best_f1 = 0.0, -1.0
    for cutoff in np.unique(probabilities[:, REJECT]).tolist():
        found = score(Answers(truth, units, probabilities, cutoff))
        if found["reject_sensitivity"] >= reject_target and found["macro_f1"] > best_f1:
            best, best_f1 = cutoff, found["macro_f1"]
    if best_f1 < 0:
        raise ValueError("no cut-off finds enough Reject photos")
    return best


def _sums(answers: Answers) -> Numbers:
    """One row per photo. Columns: truth by answer (9), Brier (1), bins (10), count (1)."""
    truth, probabilities = answers.truth, answers.probabilities
    rows = np.arange(len(truth))
    grades = len(GRADES)
    pairs = np.zeros((len(truth), grades * grades))
    pairs[rows, truth * grades + called(probabilities, answers.cutoff)] = 1
    brier = ((probabilities - np.eye(grades)[truth]) ** 2).sum(axis=1)
    # Calibration looks at the most likely grade, not at the grade after the cut-off.
    top = probabilities.max(axis=1)
    right = probabilities.argmax(axis=1) == truth
    gap = np.zeros((len(truth), BINS))
    gap[rows, np.minimum((top * BINS).astype(int), BINS - 1)] = top - right
    return np.column_stack([pairs, brier, gap, np.ones(len(truth))])


def _from_sums(sums: Numbers) -> dict[str, Numbers]:
    """Scores from summed columns. Works for one row of sums or for many."""
    grades = len(GRADES)
    pairs = sums[..., : grades * grades].reshape(*sums.shape[:-1], grades, grades)
    count = sums[..., -1]
    correct = np.diagonal(pairs, axis1=-2, axis2=-1)
    true, given = pairs.sum(axis=-1), pairs.sum(axis=-2)
    f1 = 2 * correct / np.maximum(true + given, 1)
    return {
        "macro_f1": f1.mean(axis=-1),
        "reject_sensitivity": correct[..., REJECT] / np.maximum(true[..., REJECT], 1),
        "accuracy": correct.sum(axis=-1) / count,
        "brier": sums[..., grades * grades] / count,
        "calibration_error": np.abs(sums[..., grades * grades + 1 : -1]).sum(axis=-1) / count,
    }


def _draws(answers: Answers, samples: int, seed: int) -> Numbers:
    """Summed columns for each bootstrap sample. Whole units are drawn, not single photos."""
    names, unit_of = np.unique(answers.units, return_inverse=True)
    photo_sums = _sums(answers)
    unit_sums = np.zeros((len(names), photo_sums.shape[1]))
    np.add.at(unit_sums, unit_of, photo_sums)
    rng = np.random.default_rng(seed)
    times = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=samples)
    return np.asarray(times @ unit_sums, np.float64)


def _limits(values: dict[str, Numbers]) -> dict[str, tuple[float, float]]:
    limits = {name: np.quantile(value, [0.025, 0.975]).tolist() for name, value in values.items()}
    return {name: (low, high) for name, (low, high) in limits.items()}
