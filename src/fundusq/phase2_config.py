"""Settings for phase 2, read from one TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimpleSettings:
    folds: int
    class_weights: list[str]
    logistic_penalties: list[float]
    tree_leaves: list[int]
    tree_rates: list[float]
    tree_rounds: int


@dataclass(frozen=True)
class NetworkSettings:
    start_from: str  # imagenet or random
    sizes: list[int]
    rates: list[float]
    seeds: list[int]
    batch: int
    epochs: int
    patience: int
    weight_decay: float
    turn_degrees: float

    def __post_init__(self) -> None:
        if self.start_from not in ("imagenet", "random"):
            raise ValueError("start_from must be imagenet or random")


@dataclass(frozen=True)
class Phase2Config:
    seed: int
    bootstrap_samples: int
    reject_target: float
    simple: SimpleSettings
    network: NetworkSettings


def load_phase2(path: Path) -> Phase2Config:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return Phase2Config(
        seed=raw["seed"],
        bootstrap_samples=raw["scores"]["bootstrap_samples"],
        reject_target=raw["scores"]["reject_target"],
        simple=SimpleSettings(**raw["simple"]),
        network=NetworkSettings(**raw["network"]),
    )
