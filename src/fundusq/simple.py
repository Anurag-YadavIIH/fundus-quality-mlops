"""The simple model: logistic regression or boosted trees on the ten features."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fundusq.phase2_config import SimpleSettings
from fundusq.scores import Answers, Codes, Numbers, score

LOGISTIC, TREES = "logistic regression", "boosted trees"


@dataclass(frozen=True)
class Candidate:
    kind: str
    settings: dict[str, Any]

    def build(self, seed: int) -> Any:
        if self.kind == LOGISTIC:
            return make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=5000, **self.settings)
            )
        # Early stopping would hold out random photos, and split patients.
        return HistGradientBoostingClassifier(
            early_stopping=False, random_state=seed, **self.settings
        )


@dataclass(frozen=True)
class Tried:
    candidate: Candidate
    fold_scores: list[float]

    @property
    def mean(self) -> float:
        return float(np.mean(self.fold_scores))

    @property
    def standard_error(self) -> float:
        return float(np.std(self.fold_scores, ddof=1) / np.sqrt(len(self.fold_scores)))


def candidates(settings: SimpleSettings) -> list[Candidate]:
    weights = [None if name == "none" else name for name in settings.class_weights]
    logistic = [
        Candidate(LOGISTIC, {"alpha": penalty, "class_weight": weight})
        for penalty, weight in product(settings.logistic_penalties, weights)
    ]
    trees = [
        Candidate(
            TREES,
            {
                "max_leaf_nodes": leaves,
                "learning_rate": rate,
                "max_iter": settings.tree_rounds,
                "class_weight": weight,
            },
        )
        for leaves, rate, weight in product(settings.tree_leaves, settings.tree_rates, weights)
    ]
    return logistic + trees


def make_folds(truth: Codes, units: Codes, folds: int, seed: int) -> list[tuple[Codes, Codes]]:
    """Folds with a similar grade mix, and never one linked patient on both sides."""
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(truth)), truth, units))


def try_candidate(
    candidate: Candidate,
    features: pd.DataFrame,
    truth: Codes,
    folds: list[tuple[Codes, Codes]],
    seed: int,
) -> Tried:
    scores = []
    for fit, held in folds:
        model = candidate.build(seed).fit(features.iloc[fit], truth[fit])
        given = probabilities(model, features.iloc[held])
        scores.append(score(Answers(truth[held], held, given))["macro_f1"])
    return Tried(candidate, scores)


def pick(tried: list[Tried]) -> Tried:
    """The best mean wins, but logistic regression wins if it is within one standard error."""
    best = max(tried, key=lambda one: one.mean)
    logistic = max((one for one in tried if one.candidate.kind == LOGISTIC), key=lambda o: o.mean)
    return logistic if logistic.mean >= best.mean - best.standard_error else best


def probabilities(model: Any, features: pd.DataFrame) -> Numbers:
    if list(model.classes_) != [0, 1, 2]:
        raise ValueError("the model has not seen all three grades")
    return np.asarray(model.predict_proba(features), np.float64)
