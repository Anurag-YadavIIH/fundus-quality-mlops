"""Synthetic retinas. No real photo is used in any test."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from fundusq.photos import process_photo
from fundusq.prepare import Image


def draw_retina(seed: int, width: int = 1200, height: int = 900, brightness: float = 1.0) -> Image:
    """An orange disc with a bright spot and random dark vessels on black."""
    rng = np.random.default_rng(seed)
    radius = int(min(width, height) * 0.45)
    centre = np.array([width // 2, height // 2])
    image = np.zeros((height, width, 3), np.float32)
    cv2.circle(image, centre.tolist(), radius, (40, 90, 170), -1)
    spot = centre + rng.integers(-radius // 2, radius // 2, 2)
    cv2.circle(image, spot.tolist(), radius // 7, (120, 200, 240), -1)
    for _ in range(14):
        steps = rng.normal(0, radius / 6, (12, 2)) + rng.normal(0, radius / 9, 2)
        points = (spot + np.cumsum(steps, axis=0)).astype(np.int32)
        cv2.polylines(image, [points], False, (25, 45, 110), max(2, radius // 45))
    inside = np.zeros((height, width), np.uint8)
    cv2.circle(inside, centre.tolist(), radius, 1, -1)
    image *= inside[:, :, None] * brightness
    return np.clip(image, 0, 255).astype(np.uint8)


def jpeg(image: Image, quality: int = 92) -> bytes:
    done, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert done
    return data.tobytes()


def save_photo(name: str, image: Image, originals: Path, prepared: Path) -> None:
    """Save a drawn photo as an original, and make its prepared copy."""
    (originals / f"{name}.jpeg").write_bytes(jpeg(image))
    process_photo(name, originals, prepared, 512, 95)


def git(folder: Path, *args: str) -> str:
    who = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    done = subprocess.run(["git", *who, *args], cwd=folder, capture_output=True, check=True)
    return done.stdout.decode().strip()
