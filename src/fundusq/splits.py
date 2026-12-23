"""Split by patient, with patients who share a photo kept together."""

from __future__ import annotations

import random
from collections import defaultdict

import pandas as pd

WORST_FIRST = ["Reject", "Usable", "Good"]


def link_patients(
    photos: pd.DataFrame, pairs: pd.DataFrame, duplicate_min: float
) -> pd.Series[int]:
    """Give each photo a unit: its patient, joined with any patient sharing a photo.

    This uses every matching pair, also when A matches B and B matches C but A
    does not match C. Only one photo per cluster is removed, so linking the rest
    here is what stops a leftover match from crossing two sets.
    """
    patient_of = dict(zip(photos["image_id"], photos["patient_id"], strict=True))
    parent = {patient: patient for patient in photos["patient_id"]}

    def root(patient: int) -> int:
        while parent[patient] != patient:
            parent[patient] = parent[parent[patient]]
            patient = parent[patient]
        return patient

    strong = pairs[pairs["score"] >= duplicate_min]
    for a, b in zip(strong["image_a"], strong["image_b"], strict=True):
        first, second = sorted((root(patient_of[a]), root(patient_of[b])))
        parent[second] = first
    return photos["patient_id"].map(root)


def split_new_and_old(photos: pd.DataFrame, new_group: str) -> pd.Series[str]:
    """Label each photo new, old or mixed.

    A unit with photos in both the new group and an old group is mixed. It is
    left out, because it would put one patient on both sides.
    """
    is_new = photos["group"] == new_group
    any_new = is_new.groupby(photos["unit"]).transform("any")
    all_new = is_new.groupby(photos["unit"]).transform("all")
    side = pd.Series("old", index=photos.index, dtype="str")
    side[any_new] = "mixed"
    side[all_new] = "new"
    return side


def assign_sets(photos: pd.DataFrame, shares: dict[str, float], seed: int) -> pd.Series[str]:
    """Give each unit to one set, close to the wanted shares for each stratum.

    A stratum is the unit's worst grade and its first photo's resolution group.
    Within a stratum, units are shuffled with the seed, and each goes to the set
    that is furthest below its share.
    """
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    sizes: dict[int, int] = {}
    for unit, rows in photos.sort_values("image_id").groupby("unit"):
        key = int(str(unit))
        worst = min(rows["grade"], key=WORST_FIRST.index)
        strata[(worst, str(rows["group"].iloc[0]))].append(key)
        sizes[key] = len(rows)

    rng = random.Random(seed)
    overall = dict.fromkeys(shares, 0.0)
    set_of: dict[int, str] = {}
    for stratum in sorted(strata):
        units = sorted(strata[stratum])
        rng.shuffle(units)
        # Large units first, so a big one cannot upset a set that is nearly full.
        units.sort(key=lambda unit: -sizes[unit])
        local = dict.fromkeys(shares, 0.0)
        for unit in units:
            for name, share in shares.items():
                local[name] += share * sizes[unit]
                overall[name] += share * sizes[unit]
            chosen = max(shares, key=lambda name: local[name] + overall[name])
            local[chosen] -= sizes[unit]
            overall[chosen] -= sizes[unit]
            set_of[unit] = chosen
    return photos["unit"].map(set_of)
