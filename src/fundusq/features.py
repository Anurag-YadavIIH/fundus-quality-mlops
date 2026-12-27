"""Ten numbers that describe the quality of a prepared photo.

The ideas for sharpness, light and evenness come from `retinaprep.quality`
(https://github.com/Anurag-YadavIIH/retinal-dataset-audit). The code here is new.
Everything is measured on the green channel, where the vessels show best, and only
inside the visible field.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from fundusq.prepare import Image, away_from_edge, field_mask

if TYPE_CHECKING:
    import pandas as pd  # the service uses `measure` and has no pandas

EDGE = 21  # pixels of a 512 px photo. The field edge is sharp in blurred photos too.
DARK, BRIGHT = 20, 235
TILES = 8
WORKERS = 4
FEATURES = (
    "log_laplacian",
    "log_tenengrad",
    "vessel_contrast",
    "brightness",
    "dark_share",
    "bright_share",
    "uneven_light",
    "contrast",
    "visible_area",
    "field_found",
)


def measure(image: Image) -> dict[str, float]:
    """Measure one prepared photo. With no clear field, the whole frame is used."""
    mask = field_mask(image)
    found = mask is not None
    field = np.ones(image.shape[:2], bool) if mask is None else mask
    inner = away_from_edge(field.astype(np.uint8), EDGE) > 0
    green = image[:, :, 1].astype(np.float32)
    light = green[field]

    laplacian = cv2.Laplacian(green, cv2.CV_32F)[inner]
    across = cv2.Sobel(green, cv2.CV_32F, 1, 0)[inner]
    down = cv2.Sobel(green, cv2.CV_32F, 0, 1)[inner]
    # What a small blur keeps and a larger blur removes is about as wide as a vessel.
    vessels = (cv2.GaussianBlur(green, (0, 0), 2) - cv2.GaussianBlur(green, (0, 0), 8))[inner]
    return {
        # Logs, because sharpness spreads over several powers of ten.
        "log_laplacian": float(np.log1p(laplacian.var())),
        "log_tenengrad": float(np.log1p((across**2 + down**2).mean())),
        "vessel_contrast": float(vessels.std()),
        "brightness": float(light.mean()),
        "dark_share": float((light < DARK).mean()),
        "bright_share": float((light > BRIGHT).mean()),
        "uneven_light": _uneven_light(green, field),
        "contrast": float(light.std()),
        "visible_area": float(field.mean()) if found else 0.0,
        "field_found": float(found),
    }


def _uneven_light(green: np.ndarray, field: np.ndarray) -> float:
    """How much the mean light differs between tiles, as a share of the mean."""
    size = (TILES, TILES)
    share = cv2.resize(field.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    total = cv2.resize(green * field, size, interpolation=cv2.INTER_AREA)
    used = share > 0.5
    tiles = total[used] / share[used]
    return float(tiles.std() / (tiles.mean() + 1))


def measure_all(image_ids: list[str], prepared: Path) -> pd.DataFrame:
    """One row per photo, in the order given."""
    import pandas as pd

    from fundusq.duplicates import read_prepared

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(lambda name: measure(read_prepared(prepared, name)), image_ids))
    return pd.DataFrame(rows, index=pd.Index(image_ids, name="image_id"))
