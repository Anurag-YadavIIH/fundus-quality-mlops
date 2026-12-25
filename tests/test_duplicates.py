from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import draw_retina, jpeg

from fundusq import duplicates
from fundusq.duplicates import (
    best_partners,
    choose_removed,
    decide,
    find_pairs,
    merge_matching,
    read_prepared,
)
from fundusq.fingerprint import clear_partners, details, lined_up, screen_map
from fundusq.photos import process_photo
from fundusq.prepare import Image, prepare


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


def test_black_photos_do_not_match_each_other() -> None:
    black = np.zeros((600, 800, 3), np.uint8)
    assert not screen_map(black).any()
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


NOT_JUDGED = pd.DataFrame(columns=["image_a", "image_b", "same"])


def counted_pairs(*rows: tuple[str, str, int]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["image_a", "image_b", "points"])


def test_lined_up_details_decide() -> None:
    pairs = counted_pairs(("a", "b", 0), ("c", "d", 301))
    assert decide(pairs, NOT_JUDGED, 58, 133).tolist() == [False, True]


def test_unclear_pairs_need_a_person() -> None:
    pairs = counted_pairs(("a", "b", 57), ("c", "d", 58), ("e", "f", 132))
    with pytest.raises(ValueError, match="2 unclear pairs are not judged"):
        decide(pairs, NOT_JUDGED, 58, 133)
    judged = pd.DataFrame(
        [("c", "d", "yes"), ("e", "f", "no")], columns=["image_a", "image_b", "same"]
    )
    assert decide(pairs, judged, 58, 133).tolist() == [False, True, False]
    judged["same"] = ["yes", "maybe"]
    with pytest.raises(ValueError, match="yes or no"):
        decide(pairs, judged, 58, 133)


def save_photos(folder: Path, content: dict[str, Image]) -> pd.DataFrame:
    for name, image in content.items():
        (folder / f"{name}.jpeg").write_bytes(jpeg(image))
        process_photo(name, folder, folder / "prepared", 512, 95)
    patients = [int(name.split("_")[0]) for name in content]
    return pd.DataFrame({"image_id": list(content), "patient_id": patients})


def moved(image: Image, right: int, down: int) -> Image:
    move = np.array([[1, 0, right], [0, 1, down]], np.float32)
    return cv2.warpAffine(image, move, image.shape[1::-1]).astype(np.uint8)


def test_the_screen_finds_a_copy_that_a_fixed_position_misses() -> None:
    eyes = [prepare(draw_retina(seed), 512).image for seed in range(12)]
    maps = np.stack([screen_map(image) for image in [*eyes, moved(eyes[0], 60, -45)]])
    flat = maps.reshape(len(maps), -1)
    fixed = flat[1:] @ flat[0]
    assert fixed.argmax() != 11  # the moved copy is not the best partner without a shift
    best = best_partners(maps, np.arange(13), 1)
    assert best[0, 12] == 1


def test_partners_are_ranked_and_never_from_the_same_patient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    maps = np.stack([screen_map(prepare(draw_retina(s), 512).image) for s in (1, 1, 1, 2, 3)])
    patients = np.array([1, 1, 2, 3, 4])
    ranks = best_partners(maps, patients, 2)
    assert (0, 1) not in ranks
    assert ranks[0, 2] == ranks[1, 2] == 1  # the better place of the two directions
    assert all(a < b for a, b in ranks)
    monkeypatch.setattr(duplicates, "BLOCK", 2)
    assert best_partners(maps, patients, 2) == ranks


def test_a_photo_with_no_structure_gets_no_partners() -> None:
    eye = screen_map(prepare(draw_retina(1), 512).image)
    blank = np.zeros_like(eye)
    assert best_partners(np.stack([eye, blank, blank]), np.arange(3), 2) == {}


def test_many_details_on_one_spot_do_not_count() -> None:
    # On real photos, one photo with few details "matched" over 20 unrelated ones this way:
    # the fit shrank the other photo to a single dot.
    rng = np.random.default_rng(0)
    looks = rng.integers(0, 200, (20, 128))
    places = np.asarray(rng.uniform(0, 512, (20, 2)), np.float32)
    many = np.asarray(rng.uniform(0, 512, (200, 2)), np.float32)
    like_the_first = np.asarray(looks[0] + rng.integers(0, 5, (200, 128)), np.uint8)
    assert lined_up((many, like_the_first), (places, np.asarray(looks, np.uint8))) == 0


def test_a_fit_with_an_impossible_zoom_does_not_count() -> None:
    rng = np.random.default_rng(0)
    looks = np.asarray(rng.integers(0, 255, (60, 128)), np.uint8)
    places = np.asarray(rng.uniform(0, 512, (60, 2)), np.float32)
    assert lined_up((places, looks), (places, looks)) == 60
    assert lined_up((places, looks), (places * 0.1 + 200, looks)) == 0


def test_other_eyes_of_matched_patients_are_checked(tmp_path: Path) -> None:
    one, two, three = (draw_retina(seed) for seed in (1, 2, 3))
    # The right eyes of patients 1 and 2 each have a better partner elsewhere.
    content = {
        "1_left": one,
        "1_right": two,
        "2_left": saved_again(one),
        "2_right": three,
        "3_left": saved_again(two),
        "4_left": saved_again(three),
    }
    photos = save_photos(tmp_path, content)
    pairs = find_pairs(photos, tmp_path / "prepared", 1, 100)
    rank = dict(
        zip(zip(pairs["image_a"], pairs["image_b"], strict=True), pairs["rank"], strict=True)
    )
    assert {pair for pair, place in rank.items() if place == 1} == {
        ("1_left", "2_left"),
        ("1_right", "3_left"),
        ("2_right", "4_left"),
    }
    assert {pair for pair, place in rank.items() if place == 0} == {
        ("1_left", "2_right"),
        ("1_right", "2_left"),
        ("1_right", "2_right"),
        ("1_left", "3_left"),
        ("2_left", "4_left"),
    }
    assert (pairs.loc[pairs["rank"] == 1, "points"] >= 100).all()


def test_each_photo_is_read_once_and_blocks_do_not_change_the_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = {f"{n}_left": draw_retina(n % 4, 600, 450) for n in range(1, 8)}
    content["9_left"] = np.zeros((450, 600, 3), np.uint8)
    photos = save_photos(tmp_path, content)
    prepared = tmp_path / "prepared"
    reads: list[str] = []

    def counted(folder: Path, image_id: str) -> Image:
        reads.append(image_id)
        return read_prepared(folder, image_id)

    monkeypatch.setattr(duplicates, "read_prepared", counted)
    monkeypatch.setattr(duplicates, "BLOCK", 3)  # more than one block, the last one short
    pairs = find_pairs(photos, prepared, 3, 100)
    kept = {name: details(read_prepared(prepared, name)) for name in content}
    names = zip(pairs["image_a"], pairs["image_b"], strict=True)
    assert pairs["points"].tolist() == [lined_up(kept[a], kept[b]) for a, b in names]
    assert sorted(reads) == sorted(content)
    assert [path.name for path in tmp_path.iterdir() if path.suffix != ".jpeg"] == ["prepared"]


def test_matching_agrees_with_opencv() -> None:
    first = details(prepare(draw_retina(1), 512).image)
    second = details(prepare(turned(draw_retina(1)), 512).image)
    assert first is not None
    assert second is not None
    looks = (first[1].astype(np.float32), second[1].astype(np.float32))
    expected = [
        (best.queryIdx, best.trainIdx)
        for best, other in cv2.BFMatcher().knnMatch(*looks, k=2)
        if best.distance < 0.75 * other.distance
    ]
    left, right, _ = clear_partners(first[1], second[1])
    assert list(zip(left.tolist(), right.tolist(), strict=True)) == expected
    assert len(expected) > 50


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
