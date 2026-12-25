"""Read and check the phase 1 settings."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LabelSource:
    base_url: str
    file: str
    sha256: str
    rows: int


@dataclass(frozen=True)
class Config:
    seed: int
    max_unusable_share: float
    max_unit_share: float
    labels: LabelSource
    image_size: int
    jpeg_quality: int
    group_tolerance_px: int
    candidate_min: float
    check_min: float
    unclear_from: int
    same_from: int
    new_group_min_images: int
    new_group_min_reject: int
    old_shares: dict[str, float]
    new_shares: dict[str, float]

    def __post_init__(self) -> None:
        for shares in (self.old_shares, self.new_shares):
            if not math.isclose(sum(shares.values()), 1.0):
                raise ValueError(f"split shares must add up to 1: {shares}")
        if not 0 < self.candidate_min <= self.check_min < 1:
            raise ValueError("need 0 < candidate_min <= check_min < 1")
        if not 0 < self.unclear_from <= self.same_from:
            raise ValueError("need 0 < unclear_from <= same_from")


def load_config(path: Path) -> Config:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return Config(
        seed=raw["seed"],
        max_unusable_share=raw["stop"]["unusable_share"],
        max_unit_share=raw["stop"]["largest_unit_share"],
        labels=LabelSource(**raw["labels"]),
        image_size=raw["prepare"]["size"],
        jpeg_quality=raw["prepare"]["jpeg_quality"],
        group_tolerance_px=raw["groups"]["tolerance_px"],
        candidate_min=raw["duplicates"]["candidate_min"],
        check_min=raw["duplicates"]["check_min"],
        unclear_from=raw["duplicates"]["unclear_from"],
        same_from=raw["duplicates"]["same_from"],
        new_group_min_images=raw["new_group"]["min_images"],
        new_group_min_reject=raw["new_group"]["min_reject"],
        old_shares=raw["splits"]["old"],
        new_shares=raw["splits"]["new"],
    )
