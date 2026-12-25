"""Turn photo records and matching pairs into final sets and a count report."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import pandas as pd

from fundusq.config import Config
from fundusq.duplicates import choose_removed, is_unclear, merge_matching
from fundusq.groups import assign_groups, choose_new_group
from fundusq.splits import assign_sets, link_patients, split_new_and_old

LEFT_OUT = {"unusable", "duplicate", "mixed"}
Report = dict[str, object]


@dataclass(frozen=True)
class Phase1Sets:
    table: pd.DataFrame
    report: Report


def build_sets(
    labels: pd.DataFrame, records: pd.DataFrame, pairs: pd.DataFrame, config: Config
) -> Phase1Sets:
    """Group, remove duplicates, hold out the new group, and split.

    `pairs` needs the column `same`, from `decide`.
    """
    table = labels.merge(records, on="image_id", how="left", validate="one_to_one")
    table["group"], table["set"], table["side"] = "", "unusable", ""
    usable = table[table["status"] == "ok"].copy()
    unusable = len(table) - len(usable)
    if unusable > config.max_unusable_share * len(table):
        raise ValueError(
            f"{unusable} of {len(table)} photos are missing or damaged. Stop and look."
        )

    usable["group"] = assign_groups(usable, config.group_tolerance_px)
    usable["unit"] = link_patients(usable, pairs)
    largest_unit = int(usable["unit"].value_counts().iloc[0])
    if largest_unit > max(2, config.max_unit_share * len(usable)):
        raise ValueError(f"{largest_unit} photos are chained by duplicate pairs. Stop and look.")

    clusters = merge_matching(pairs)
    removed = choose_removed(clusters, usable)
    is_removed = usable["image_id"].isin(removed)
    kept = usable[~is_removed].copy()

    new_group = choose_new_group(kept, config.new_group_min_images, config.new_group_min_reject)
    kept["side"] = split_new_and_old(kept, new_group)
    kept["set"] = "mixed"
    for side, shares in (("old", config.old_shares), ("new", config.new_shares)):
        rows = kept["side"] == side
        kept.loc[rows, "set"] = side + "_" + assign_sets(kept[rows], shares, config.seed)

    table.loc[usable.index, "group"] = usable["group"]
    table.loc[usable.index[is_removed], "set"] = "duplicate"
    table.loc[kept.index, ["set", "side"]] = kept[["set", "side"]]

    grade_of = dict(zip(table["image_id"], table["grade"], strict=True))
    report: Report = {
        "images": len(table),
        "patients": int(table["patient_id"].nunique()),
        "photo_status": _counts(table["status"]),
        "no_clear_field": int((~usable["field_found"].astype(bool)).sum()),
        "enlarged_to_fit": int(usable["upsampled"].astype(bool).sum()),
        "original_sizes": len(usable[["width", "height"]].drop_duplicates()),
        "candidate_pairs": len(pairs),
        "pairs_checked_in_detail": int((pairs["score"] >= config.check_min).sum()),
        "pairs_judged_by_a_person": int(
            is_unclear(pairs, config.unclear_from, config.same_from).sum()
        ),
        "matching_pairs": int(pairs["same"].sum()),
        "duplicate_clusters": len(clusters),
        "largest_cluster": max((len(c) for c in clusters), default=0),
        "clusters_with_different_grades": sum(
            len({grade_of[image_id] for image_id in cluster}) > 1 for cluster in clusters
        ),
        "duplicates_removed": len(removed),
        "largest_linked_unit": largest_unit,
        "new_group": new_group,
        "groups_before_removal": _grade_table(usable, "group"),
        "sets": _grade_table(table, "set"),
    }
    check_sets(table, usable["unit"], new_group)
    return Phase1Sets(table, report)


def check_sets(table: pd.DataFrame, units: pd.Series[int], new_group: str) -> None:
    """Fail loudly if any promise in docs/PROTOCOL.md is broken."""
    used = table[~table["set"].isin(LEFT_OUT)]
    if (used.groupby("patient_id")["set"].nunique() > 1).any():
        raise AssertionError("a patient is in two sets")
    if (used["set"].groupby(units.loc[used.index]).nunique() > 1).any():
        raise AssertionError("linked duplicates are in two sets")
    if ((used["side"] == "new") != (used["group"] == new_group)).any():
        raise AssertionError("the new group and the old groups are not separate")


def _counts(values: pd.Series[str]) -> dict[Hashable, int]:
    return {name: int(count) for name, count in values.value_counts().sort_index().items()}


def _grade_table(photos: pd.DataFrame, by: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, part in photos.groupby(by):
        grades = part["grade"].value_counts()
        rows.append(
            {
                by: str(name),
                "images": len(part),
                "patients": int(part["patient_id"].nunique()),
                **{grade: int(grades.get(grade, 0)) for grade in ("Good", "Usable", "Reject")},
            }
        )
    return sorted(rows, key=lambda row: (-int(str(row["images"])), str(row[by])))
