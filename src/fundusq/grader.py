"""Grade one photo file with the packaged ONNX model. No PyTorch, MLflow or pandas here."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from fundusq import photo_file
from fundusq.drift import Reference, Watch, row
from fundusq.features import measure
from fundusq.files import sha256, write_bytes
from fundusq.grades import GRADES, Numbers, called
from fundusq.prepare import Image, prepare
from fundusq.retina import looks_like_a_retina

MODEL, ABOUT, DRIFT = "model.onnx", "model.json", "drift.json"
MAX_BYTES = 20_000_000
MAX_PIXELS = 40_000_000
MAX_SIDE = 8_000  # the photo is padded to a square, so a long, thin one needs far more memory


@dataclass(frozen=True)
class About:
    """What the service must know about a model. Saved next to it as model.json."""

    version: str
    kind: str
    sha256: str
    reject_cutoff: float
    size: int  # side of the photo that the network sees
    prepared_size: int
    jpeg_quality: int
    commit: str


@dataclass(frozen=True)
class Graded:
    grade: str
    probabilities: dict[str, float]
    signals: Numbers  # what the drift watch needs, in the order of drift.SIGNALS


class RefusedError(Exception):
    """The photo gets no grade. `status` is the HTTP code."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason


class OnnxModel:
    """Prepared photos in, probabilities out."""

    def __init__(self, data: bytes, threads: int) -> None:
        onnxruntime.disable_telemetry_events()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(
            data, options, providers=["CPUExecutionProvider"]
        )
        self._size = int(self._session.get_inputs()[0].shape[1])

    def ask(self, prepared: Image) -> Numbers:
        size = (self._size, self._size)
        small = cv2.resize(prepared, size, interpolation=cv2.INTER_AREA).astype(np.uint8)
        found = self._session.run(None, {"photo": small[None]})[0]
        return np.asarray(found, np.float64)


class Grader:
    def __init__(self, folder: Path, threads: int = 2) -> None:
        self.about = About(**json.loads((folder / ABOUT).read_text(encoding="utf-8")))
        data = (folder / MODEL).read_bytes()
        if sha256(data) != self.about.sha256:
            raise ValueError(f"{MODEL} is not the file that {ABOUT} describes")
        self._model = OnnxModel(data, threads)

    def grade(self, data: bytes) -> Graded:
        prepared = self._prepared(data)
        given = self._model.ask(prepared)
        code = int(called(given, self.about.reject_cutoff)[0])
        signals = row(measure(prepared), given[0], code)
        return Graded(GRADES[code], dict(zip(GRADES, given[0].tolist(), strict=True)), signals)

    def _prepared(self, data: bytes) -> Image:
        if len(data) > MAX_BYTES:
            raise RefusedError(413, f"the file is over {MAX_BYTES // 1_000_000} MB")
        if photo_file.kind(data) is None:
            raise RefusedError(415, "the file is not a JPEG or PNG photo")
        size = photo_file.stated_size(data)
        if size is None or photo_file.is_cut_off(data):
            raise RefusedError(422, "the photo is damaged or cut off")
        if size[0] * size[1] > MAX_PIXELS:
            raise RefusedError(413, f"the photo is over {MAX_PIXELS // 1_000_000} megapixels")
        if max(size) > MAX_SIDE:
            raise RefusedError(413, f"a side of the photo is over {MAX_SIDE:,} pixels")
        image = photo_file.decode(data)
        if image is None:
            raise RefusedError(422, "the photo is damaged or cut off")
        ready = prepare(image, self.about.prepared_size)
        if not ready.field_found or not looks_like_a_retina(ready.image):
            raise RefusedError(422, "no clear retina was found. Take a new photo")
        # The model learned from photos that were saved as JPEG once more.
        again = photo_file.decode(photo_file.encode(ready.image, self.about.jpeg_quality))
        assert again is not None
        return again


def load_watch(folder: Path) -> Watch | None:
    """None before the thresholds have been set for this model."""
    path = folder / DRIFT
    if not path.exists():
        return None
    kept = json.loads(path.read_bytes())
    thresholds = {name: np.array(values) for name, values in kept["thresholds"].items()}
    return Watch(Reference(np.array(kept["reference"])), thresholds)


def package(folder: Path, model: bytes, about: About) -> None:
    """Write the folder that the service reads."""
    write_bytes(folder / MODEL, model)
    write_bytes(folder / ABOUT, (json.dumps(asdict(about), indent=2) + "\n").encode())
