"""Resolution groups, made from the original width and height only.

A resolution group is a stand-in for camera or site. It is not the camera.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

Size = tuple[int, int]


def assign_groups(photos: pd.DataFrame, tolerance_px: int) -> pd.Series[str]:
    """Name each photo's group after the most common size near it.

    Sizes are taken from most to least common. Each one joins the nearest group
    centre within the tolerance, or starts a new group. Members are compared to
    the centre and not to each other, so groups cannot grow into long chains.
    """
    sizes: list[Size] = list(zip(photos["width"], photos["height"], strict=True))
    counts = Counter(sizes)
    centres: list[Size] = []
    group_of: dict[Size, str] = {}
    for size in sorted(counts, key=lambda s: (-counts[s], s)):
        near = [c for c in centres if _distance(size, c) <= tolerance_px]
        if near:
            centre = min(near, key=lambda c: (_distance(size, c), c))
        else:
            centre = size
            centres.append(size)
        group_of[size] = f"{centre[0]}x{centre[1]}"
    return pd.Series([group_of[size] for size in sizes], index=photos.index, dtype="str")


def choose_new_group(photos: pd.DataFrame, min_images: int, min_reject: int) -> str:
    """The rule from docs/PROTOCOL.md, written before any model existed.

    The largest group stays in training. The next largest group with enough
    images and enough Reject images becomes the new group.
    """
    counts = photos.groupby("group").agg(
        images=("grade", "size"), reject=("grade", lambda g: int((g == "Reject").sum()))
    )
    ordered = counts.reset_index().sort_values(["images", "group"], ascending=[False, True])
    rest = ordered.iloc[1:]
    allowed = rest[(rest["images"] >= min_images) & (rest["reject"] >= min_reject)]
    if allowed.empty:
        raise ValueError("no resolution group meets the rule. Stop and ask Anurag.")
    return str(allowed.iloc[0]["group"])


def _distance(a: Size, b: Size) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))
