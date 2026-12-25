from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import draw_retina, jpeg

from fundusq import duplicates
from fundusq.duplicates import (
    choose_removed,
    count_points,
    decide,
    find_pairs,
    merge_matching,
    read_prepared,
)
from fundusq.fingerprint import FINE_SIDE, details, lined_up, similarity, structure
from fundusq.photos import process_photo
from fundusq.prepare import Image, prepare


def score(a: Image, b: Image) -> float:
    return similarity(
        structure(prepare(a, 512).image, FINE_SIDE), structure(prepare(b, 512).image, FINE_SIDE)
    )


def saved_again(image: Image) -> Image:
    decoded = cv2.imdecode(np.frombuffer(jpeg(image, 60), np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded.astype(np.uint8)


def recoloured(image: Image) -> Image:
    changed = image * np.array([0.7, 1.15, 0.9]) + 8 * (image > 0)
    return np.asarray(np.clip(changed, 0, 255), np.uint8)


def half_size(image: Image) -> Image:
    return cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.uint8)


def shifted(image: Image) -> Image:
    return np.roll(image, (18, 24), axis=(0, 1))


@pytest.mark.parametrize("change", [saved_again, recoloured, half_size, shifted])
def test_altered_copy_still_matches(change: Callable[[Image], Image]) -> None:
    original = draw_retina(1)
    assert score(original, change(original)) > 0.6


def test_other_eyes_and_mirrored_eyes_do_not_match() -> None:
    eyes = [draw_retina(seed) for seed in range(5)]
    scores = [score(a, b) for n, a in enumerate(eyes) for b in eyes[n + 1 :]]
    scores += [score(eye, eye[:, ::-1].copy()) for eye in eyes]
    assert max(scores) < 0.25


def test_black_photos_do_not_match_each_other() -> None:
    black = np.zeros((600, 800, 3), np.uint8)
    assert score(black, black) == 0.0
    assert points(black, black) == 0


def points(a: Image, b: Image) -> int:
    return lined_up(details(prepare(a, 512).image), details(prepare(b, 512).image))


def turned(image: Image) -> Image:
    height, width = image.shape[:2]
    move = cv2.getRotationMatrix2D((width / 2, height / 2), 7, 1.0)
    return cv2.warpAffine(image, move, (width, height)).astype(np.uint8)


@pytest.mark.parametrize("change", [saved_again, recoloured, half_size, shifted, turned])
def test_details_line_up_in_a_copy_and_not_in_another_eye(
    change: Callable[[Image], Image],
) -> None:
    original = draw_retina(1)
    copy = points(original, change(original))
    others = [points(original, draw_retina(seed)) for seed in range(2, 6)]
    assert copy > 3 * max(others)


def test_only_pairs_above_the_check_score_are_counted(tmp_path: Path) -> None:
    for name, seed in {"1_left": 1, "2_left": 1, "3_left": 3}.items():
        (tmp_path / f"{name}.jpeg").write_bytes(jpeg(draw_retina(seed)))
        process_photo(name, tmp_path, tmp_path / "prepared", 512, 95)
    rows = [("1_left", "2_left", 0.9), ("1_left", "3_left", 0.5), ("2_left", "3_left", 0.2)]
    pairs = pd.DataFrame(rows, columns=["image_a", "image_b", "score"])
    copy, other, unchecked = count_points(pairs, tmp_path / "prepared", 0.3)
    assert copy > 3 * other
    assert unchecked == 0


NOT_JUDGED = pd.DataFrame(columns=["image_a", "image_b", "same"])


def counted_pairs(*rows: tuple[str, str, float, int]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["image_a", "image_b", "score", "points"])


def test_lined_up_details_decide_and_the_first_score_does_not() -> None:
    # Both cases happened on real photos.
    pairs = counted_pairs(("a", "b", 0.79, 0), ("c", "d", 0.40, 301))
    assert decide(pairs, NOT_JUDGED, 58, 133).tolist() == [False, True]


def test_unclear_pairs_need_a_person() -> None:
    pairs = counted_pairs(("a", "b", 0.5, 57), ("c", "d", 0.5, 58), ("e", "f", 0.5, 132))
    with pytest.raises(ValueError, match="2 unclear pairs are not judged"):
        decide(pairs, NOT_JUDGED, 58, 133)
    judged = pd.DataFrame(
        [("c", "d", "yes"), ("e", "f", "no")], columns=["image_a", "image_b", "same"]
    )
    assert decide(pairs, judged, 58, 133).tolist() == [False, True, False]
    judged["same"] = ["yes", "maybe"]
    with pytest.raises(ValueError, match="yes or no"):
        decide(pairs, judged, 58, 133)


def test_finds_a_copy_across_patients_but_skips_one_patients_eyes(tmp_path: Path) -> None:
    eye = draw_retina(1)
    content = {"1_left": eye, "1_right": eye, "2_left": saved_again(eye), "3_left": draw_retina(9)}
    for name, image in content.items():
        (tmp_path / f"{name}.jpeg").write_bytes(jpeg(image))
        process_photo(name, tmp_path, tmp_path / "prepared", 512, 95)
    photos = pd.DataFrame({"image_id": list(content), "patient_id": [1, 1, 2, 3]})
    pairs = find_pairs(photos, tmp_path / "prepared", 0.25)
    found = list(zip(pairs["image_a"], pairs["image_b"], strict=True))
    assert found == [("1_left", "2_left"), ("1_right", "2_left")]


def test_maps_kept_on_disk_give_the_same_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = tmp_path / "prepared"
    names = [f"{number}_left" for number in range(1, 8)]
    for number, name in enumerate(names):
        (tmp_path / f"{name}.jpeg").write_bytes(jpeg(draw_retina(number % 4, 600, 450)))
        process_photo(name, tmp_path, prepared, 512, 95)
    reads: list[str] = []

    def counted(folder: Path, image_id: str) -> Image:
        reads.append(image_id)
        return read_prepared(folder, image_id)

    monkeypatch.setattr(duplicates, "read_prepared", counted)
    monkeypatch.setattr(duplicates, "BLOCK", 3)  # more than one block, the last one short
    photos = pd.DataFrame({"image_id": names, "patient_id": range(1, 8)})
    pairs = find_pairs(photos, prepared, -1.0)

    maps = {name: structure(read_prepared(prepared, name), FINE_SIDE) for name in names}
    order = [(a, b) for n, a in enumerate(names) for b in names[n + 1 :]]
    assert list(zip(pairs["image_a"], pairs["image_b"], strict=True)) == order
    assert pairs["score"].tolist() == [similarity(maps[a], maps[b]) for a, b in order]
    assert reads == names  # each photo is read once
    assert [path.name for path in tmp_path.iterdir() if path.suffix != ".jpeg"] == ["prepared"]


def pair_table(*rows: tuple[str, str, int, bool]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["image_a", "image_b", "points", "same"])


def test_a_chain_is_not_merged_unless_all_match() -> None:
    chain = pair_table(("a", "b", 300, True), ("b", "c", 200, True))
    assert merge_matching(chain) == [["a", "b"]]
    closed = pair_table(("a", "b", 300, True), ("b", "c", 200, True), ("a", "c", 150, True))
    assert merge_matching(closed) == [["a", "b", "c"]]
    assert merge_matching(pair_table(("a", "b", 40, False))) == []


def test_keeps_the_lowest_patient_by_number() -> None:
    photos = pd.DataFrame(
        {"image_id": ["10_left", "9_right"], "patient_id": [10, 9], "eye": ["left", "right"]}
    )
    assert choose_removed([["10_left", "9_right"]], photos) == {"10_left"}
