"""Read a photo file. Its kind and size are checked before it is opened."""

from __future__ import annotations

import struct

import cv2
import numpy as np

from fundusq.prepare import Image

JPEG_START, JPEG_END = b"\xff\xd8\xff", b"\xff\xd9"
PNG_START, PNG_END = b"\x89PNG\r\n\x1a\n", b"IEND"
# A JPEG says its size in one of these. C4, C8 and CC in this range mean other things.
JPEG_SIZE_MARKERS = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
JPEG_NO_LENGTH = {0x01, *range(0xD0, 0xD8)}


def kind(data: bytes) -> str | None:
    if data.startswith(JPEG_START):
        return "jpeg"
    return "png" if data.startswith(PNG_START) else None


def is_cut_off(data: bytes) -> bool:
    """OpenCV fills the missing part of a cut-off file with grey and does not fail."""
    return (PNG_END if kind(data) == "png" else JPEG_END) not in data[-4096:]


def stated_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from the header, so that a huge photo is never unpacked."""
    if kind(data) == "png":
        if data[12:16] != b"IHDR" or len(data) < 24:
            return None
        width, height = struct.unpack(">II", data[16:24])
        return width, height
    place = 2
    while place + 9 <= len(data):
        if data[place] != 0xFF:
            return None
        marker = data[place + 1]
        if marker == 0xFF:  # filler
            place += 1
        elif marker in JPEG_NO_LENGTH:
            place += 2
        elif marker in JPEG_SIZE_MARKERS:
            height, width = struct.unpack(">HH", data[place + 5 : place + 9])
            return width, height
        else:
            place += 2 + int.from_bytes(data[place + 2 : place + 4], "big")
    return None


def decode(data: bytes) -> Image | None:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if image is None else image.astype(np.uint8, copy=False)


def encode(image: Image, quality: int) -> bytes:
    done, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not done:
        raise RuntimeError("could not encode the photo")
    return encoded.tobytes()
