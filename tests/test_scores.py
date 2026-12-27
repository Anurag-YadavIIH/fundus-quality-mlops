import numpy as np
import pytest
from sklearn.metrics import f1_score, recall_score

from fundusq.grades import called
from fundusq.scores import (
    Answers,
    choose_cutoff,
    codes,
    intervals,
    paired_difference,
    score,
)


def random_answers(seed: int, photos: int = 400, cutoff: float | None = 0.3) -> Answers:
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 3, photos)
    raw = rng.random((photos, 3)) + 0.8 * np.eye(3)[truth]
    return Answers(truth, np.arange(photos) // 2, raw / raw.sum(1, keepdims=True), cutoff)


def test_scores_worked_out_by_hand() -> None:
    truth = codes(["Good", "Good", "Usable", "Reject"])
    given = np.array([[0.8, 0.1, 0.1], [0.4, 0.6, 0.0], [0.2, 0.8, 0.0], [0.1, 0.0, 0.9]])
    found = score(Answers(truth, np.arange(4), given))
    # Good: 1 of 2 found, F1 2/3. Usable: 1 right and 1 wrong, F1 2/3. Reject: F1 1.
    assert found["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert found["reject_sensitivity"] == 1
    assert found["accuracy"] == 0.75
    assert found["brier"] == pytest.approx((0.06 + 0.72 + 0.08 + 0.02) / 4)
    # Bins: 0.8 twice, both right. 0.6 once, wrong. 0.9 once, right.
    assert found["calibration_error"] == pytest.approx((0.4 + 0.6 + 0.1) / 4)


def test_scores_agree_with_scikit_learn() -> None:
    answers = random_answers(0)
    given = called(answers.probabilities, answers.cutoff)
    found = score(answers)
    assert found["macro_f1"] == pytest.approx(f1_score(answers.truth, given, average="macro"))
    recall = recall_score(answers.truth, given, average=None)
    assert found["reject_sensitivity"] == pytest.approx(recall[2])


def test_reject_needs_the_cutoff_and_the_rest_take_the_larger() -> None:
    given = np.array([[0.5, 0.2, 0.3], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5], [0.45, 0.35, 0.2]])
    assert called(given, 0.3).tolist() == [2, 2, 2, 0]
    assert called(given, 0.6).tolist() == [0, 1, 0, 0]
    assert called(given, None).tolist() == [0, 1, 2, 0]


def test_the_cutoff_is_the_best_that_finds_enough_reject_photos() -> None:
    truth = codes(["Reject"] * 4 + ["Good"] * 3 + ["Usable"])
    reject = np.array([0.9, 0.8, 0.5, 0.2, 0.4, 0.3, 0.1, 0.05])
    usable = np.where(truth == 1, 0.9, 0.0)
    given = np.column_stack([1 - reject - usable, usable, reject])
    # 0.5 finds 3 of 4 with no false call. 0.2 finds all 4, with 2 false calls.
    assert choose_cutoff(truth, given, 0.75) == 0.5
    assert choose_cutoff(truth, given, 0.90) == 0.2


def test_equal_models_differ_by_nothing_and_a_better_one_by_more() -> None:
    good = random_answers(1)
    low, high = paired_difference(good, good, 200, seed=0)["macro_f1"]
    assert low == high == 0
    poor = Answers(good.truth, good.units, good.probabilities[::-1], good.cutoff)
    assert paired_difference(good, poor, 200, seed=0)["macro_f1"][0] > 0
    other = random_answers(2)
    with pytest.raises(ValueError, match="same photos"):
        paired_difference(good, other, 200, seed=0)


def test_whole_units_are_drawn() -> None:
    # Eight photos of one patient carry the news of one, so the interval must be wider.
    one = random_answers(3, photos=60)
    truth, given = np.repeat(one.truth, 8), np.repeat(one.probabilities, 8, axis=0)
    by_unit = Answers(truth, np.repeat(np.arange(60), 8), given, one.cutoff)
    by_photo = Answers(truth, np.arange(480), given, one.cutoff)

    def width(answers: Answers) -> float:
        low, high = intervals(answers, 1000, seed=0)["macro_f1"]
        return high - low

    assert width(by_unit) > 2 * width(by_photo)
    low, high = intervals(by_unit, 1000, seed=0)["macro_f1"]
    assert low < score(by_unit)["macro_f1"] < high
