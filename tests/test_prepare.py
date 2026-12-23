import numpy as np
from conftest import draw_retina

from fundusq.prepare import prepare


def test_wide_and_square_frames_give_the_same_result() -> None:
    square = draw_retina(1, 900, 900)
    wide = np.zeros((900, 1500, 3), np.uint8)
    wide[:, 300:1200] = square
    difference = np.abs(prepare(square, 512).image.astype(int) - prepare(wide, 512).image)
    assert difference.mean() < 1.0


def test_original_size_hardly_matters() -> None:
    large = draw_retina(1, 2400, 1800)
    small = large[::2, ::2]
    difference = np.abs(prepare(large, 512).image.astype(int) - prepare(small, 512).image)
    assert difference.mean() < 3.0


def test_aspect_ratio_is_kept_when_the_field_is_cut_off() -> None:
    cut = draw_retina(1, 900, 900)[200:700]
    image = prepare(cut, 512).image
    filled = image.max(axis=2) > 15
    height = int(filled.any(axis=1).sum())
    width = int(filled.any(axis=0).sum())
    assert abs(height / width - 500 / 810) < 0.02


def test_black_photo_is_flagged_and_kept() -> None:
    result = prepare(np.zeros((600, 800, 3), np.uint8), 512)
    assert not result.field_found
    assert result.image.shape == (512, 512, 3)


def test_small_photo_is_flagged_as_enlarged() -> None:
    assert prepare(draw_retina(1, 400, 300), 512).upsampled
    assert not prepare(draw_retina(1), 512).upsampled
