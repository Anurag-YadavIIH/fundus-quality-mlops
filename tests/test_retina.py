import cv2
import numpy as np
import pytest
from conftest import draw_retina
from sklearn.datasets import load_sample_images

from fundusq.prepare import Image, prepare
from fundusq.retina import looks_like_a_retina


def asked(image: Image) -> bool:
    ready = prepare(np.ascontiguousarray(image), 512)
    return ready.field_found and looks_like_a_retina(ready.image)


@pytest.mark.parametrize("brightness", [0.5, 1.0, 1.5])
def test_a_retina_passes(brightness: float) -> None:
    image = draw_retina(1, brightness=brightness)
    assert asked(image)
    assert asked(image[150:750])  # the top and bottom of the disc are cut off


def page() -> Image:
    image = np.full((1000, 800, 3), 255, np.uint8)
    for line in range(14):
        cv2.putText(image, "some words", (60, 80 + 60 * line), 0, 1.4, (0, 0, 0), 2)
    return image


def chart() -> Image:
    image = np.full((900, 1200, 3), 255, np.uint8)
    for bar in range(6):
        cv2.rectangle(image, (100 + 150 * bar, 700 - 90 * bar), (200 + 150 * bar, 800), 60, -1)
    return image


def other_pictures() -> dict[str, Image]:
    """The fixed list in docs/PHASE_3_PLAN.md."""
    building, flower = (image[..., ::-1] for image in load_sample_images().images)
    noise = np.random.default_rng(1).integers(0, 256, (800, 1000, 3), np.uint8)
    plain = {
        name: np.full((700, 900, 3), colour, np.uint8)
        for name, colour in (("black", 0), ("white", 255), ("red", (20, 30, 200)))
    }
    return {
        "building": building,
        "flower": flower,
        "page": page(),
        "chart": chart(),
        "noise": noise,
        **plain,
    }


@pytest.mark.parametrize("name", other_pictures())
@pytest.mark.parametrize("shape", [None, (1280, 720), (720, 1280), (800, 800)])
def test_other_pictures_are_refused(name: str, shape: tuple[int, int] | None) -> None:
    image = np.ascontiguousarray(other_pictures()[name])
    assert not asked(image if shape is None else cv2.resize(image, shape).astype(np.uint8))


def test_a_blue_disc_is_refused() -> None:
    assert not asked(draw_retina(1)[..., ::-1])
