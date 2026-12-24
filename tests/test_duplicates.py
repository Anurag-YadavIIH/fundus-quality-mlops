from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import draw_retina, jpeg

from fundusq import duplicates
from fundusq.duplicates import choose_removed, find_pairs, merge_matching, read_prepared
from fundusq.fingerprint import FINE_SIDE, similarity, structure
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


def pair_table(*rows: tuple[str, str, float]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["image_a", "image_b", "score"])


def test_a_chain_is_not_merged_unless_all_match() -> None:
    chain = pair_table(("a", "b", 0.9), ("b", "c", 0.8))
    assert merge_matching(chain, 0.4) == [["a", "b"]]
    closed = pair_table(("a", "b", 0.9), ("b", "c", 0.8), ("a", "c", 0.5))
    assert merge_matching(closed, 0.4) == [["a", "b", "c"]]
    assert merge_matching(pair_table(("a", "b", 0.39)), 0.4) == []


def test_keeps_the_lowest_patient_by_number() -> None:
    photos = pd.DataFrame(
        {"image_id": ["10_left", "9_right"], "patient_id": [10, 9], "eye": ["left", "right"]}
    )
    assert choose_removed([["10_left", "9_right"]], photos) == {"10_left"}
