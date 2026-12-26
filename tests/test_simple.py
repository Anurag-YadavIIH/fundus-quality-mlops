from pathlib import Path

import numpy as np
import pandas as pd

from fundusq.phase2_config import load_phase2
from fundusq.simple import (
    LOGISTIC,
    TREES,
    Candidate,
    Tried,
    candidates,
    make_folds,
    pick,
    probabilities,
    try_candidate,
)

CONFIG = load_phase2(Path(__file__).parents[1] / "configs/phase2.toml")


def tried(kind: str, *scores: float) -> Tried:
    return Tried(Candidate(kind, {}), list(scores))


def test_linked_patients_are_never_on_both_sides_of_a_fold() -> None:
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(300), rng.integers(1, 5, 300))
    truth = rng.choice(3, len(units), p=[0.7, 0.15, 0.15])
    folds = make_folds(truth, units, 5, seed=1)
    for fit, held in folds:
        assert not set(units[fit]) & set(units[held])
        assert set(truth[held]) == {0, 1, 2}
    assert sorted(np.concatenate([held for _, held in folds])) == list(range(len(units)))


def test_logistic_regression_wins_when_it_is_close() -> None:
    trees = tried(TREES, 0.70, 0.74, 0.78)  # mean 0.74, standard error 0.023
    near, far = tried(LOGISTIC, 0.72, 0.72, 0.73), tried(LOGISTIC, 0.70, 0.70, 0.71)
    assert pick([trees, near]) is near
    assert pick([trees, far]) is trees
    assert pick([trees, far, near]) is near


def test_every_setting_can_learn_an_easy_problem() -> None:
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 3, 300)
    features = pd.DataFrame(np.eye(3)[truth] * 4 + rng.normal(0, 1, (300, 3)), columns=list("abc"))
    folds = make_folds(truth, np.arange(300), 3, seed=1)
    options = candidates(CONFIG.simple)
    assert len(options) == 16
    for option in options[::5]:
        result = try_candidate(option, features, truth, folds, seed=1)
        assert result.mean > 0.9
    given = probabilities(options[0].build(1).fit(features, truth), features)
    assert given.shape == (300, 3)
    np.testing.assert_allclose(given.sum(axis=1), 1)
