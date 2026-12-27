import cv2
import numpy as np
import pytest
from conftest import draw_retina, jpeg

from fundusq import photo_file


def png() -> bytes:
    done, data = cv2.imencode(".png", draw_retina(1, 640, 480))
    assert done
    return data.tobytes()


@pytest.mark.parametrize("data", [jpeg(draw_retina(1, 640, 480)), png()])
def test_the_header_gives_the_size(data: bytes) -> None:
    assert photo_file.stated_size(data) == (640, 480)
    assert not photo_file.is_cut_off(data)
    assert photo_file.is_cut_off(data[: len(data) // 2])


def test_other_jpeg_parts_come_before_the_size() -> None:
    data = jpeg(draw_retina(1, 640, 480))
    note = b"\xff\xfe" + (2 + 500).to_bytes(2, "big") + b"\xff\xc0" * 250
    assert photo_file.stated_size(data[:2] + note + b"\xff" + data[2:]) == (640, 480)
    turned = cv2.rotate(draw_retina(1, 640, 480), cv2.ROTATE_90_CLOCKWISE)
    done, late = cv2.imencode(".jpg", turned, [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    assert done
    assert photo_file.stated_size(late.tobytes()) == (480, 640)


@pytest.mark.parametrize(
    "data", [b"", b"\xff\xd8\xff", b"\xff\xd8\xff\xe0\x00", b"\x89PNG\r\n\x1a\n"]
)
def test_a_header_with_no_size(data: bytes) -> None:
    assert photo_file.stated_size(data) is None


def test_random_bytes_never_crash_the_header_reader() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        photo_file.stated_size(b"\xff\xd8\xff" + rng.bytes(200))
