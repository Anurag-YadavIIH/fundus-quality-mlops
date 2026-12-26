from pathlib import Path

import cv2
import numpy as np
from conftest import draw_retina, jpeg

from fundusq.features import measure, measure_all
from fundusq.photos import process_photo
from fundusq.prepare import Image, prepare


def ready(brightness: float = 1.0) -> Image:
    return prepare(draw_retina(1, brightness=brightness), 512).image


def blurred(image: Image, sigma: float) -> Image:
    return cv2.GaussianBlur(image, (0, 0), sigma).astype(np.uint8)


def test_more_blur_lowers_every_sharpness_number() -> None:
    steps = [measure(image) for image in (ready(), blurred(ready(), 2), blurred(ready(), 5))]
    for name in ("log_laplacian", "log_tenengrad", "vessel_contrast"):
        sharp, soft, softer = (step[name] for step in steps)
        assert sharp > soft > softer, name


def test_a_darker_photo_is_darker_and_a_brighter_one_brighter() -> None:
    dark, normal, bright = (measure(ready(level)) for level in (0.2, 1.0, 3.0))
    assert dark["brightness"] < normal["brightness"] < bright["brightness"]
    assert dark["dark_share"] > 0.5 > normal["dark_share"]
    assert bright["bright_share"] > 0.5 > normal["bright_share"]


def test_light_from_one_side_is_uneven() -> None:
    image = ready()
    fade = np.linspace(0.3, 1.0, image.shape[1])[None, :, None]
    one_side = np.asarray(image * fade, np.uint8)
    assert measure(one_side)["uneven_light"] > 1.5 * measure(image)["uneven_light"]


def test_a_cut_off_field_shows_less_area() -> None:
    image = ready()
    cut = image.copy()
    cut[:120] = 0
    assert measure(cut)["visible_area"] < measure(image)["visible_area"]


def test_a_black_photo_gives_numbers() -> None:
    found = measure(np.zeros((512, 512, 3), np.uint8))
    assert np.isfinite(list(found.values())).all()
    assert found["field_found"] == found["visible_area"] == 0
    assert found["dark_share"] == 1


def test_rows_keep_the_order_asked_for(tmp_path: Path) -> None:
    for name, level in (("1_left", 0.4), ("2_left", 1.0)):
        (tmp_path / f"{name}.jpeg").write_bytes(jpeg(draw_retina(1, brightness=level)))
        process_photo(name, tmp_path, tmp_path / "prepared", 512, 95)
    table = measure_all(["2_left", "1_left"], tmp_path / "prepared")
    assert table.index.tolist() == ["2_left", "1_left"]
    assert table["brightness"].is_monotonic_decreasing
    assert len(table.columns) == 10
