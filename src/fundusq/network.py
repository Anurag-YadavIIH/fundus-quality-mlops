"""A small network, ResNet-18, trained on one old GPU.

Batches are made by threads in this process. PyTorch's own loader starts extra
processes, and each one takes memory that the laptop does not have.

The photos in a batch, and how each is changed, depend only on the seed, the epoch and
the place in the epoch. So a run that was stopped continues as if it never stopped.
"""

from __future__ import annotations

import io
import json
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

from fundusq.duplicates import read_prepared
from fundusq.files import sha256, write_bytes
from fundusq.phase2_config import NetworkSettings
from fundusq.prepare import Image
from fundusq.scores import GRADES, Answers, Codes, Numbers, Scores, score

# The colour mean and spread that the ImageNet weights were trained with.
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WORKERS = 4
AHEAD = 3  # batches made ready while the GPU works


@dataclass(frozen=True)
class Plan:
    """One training run."""

    size: int
    rate: float
    seed: int
    batch: int
    epochs: int
    patience: int
    weight_decay: float
    turn_degrees: float

    @property
    def name(self) -> str:
        return f"resnet18_{self.size}px_rate{self.rate:g}_seed{self.seed}"


@dataclass(frozen=True)
class Photos:
    ids: list[str]
    truth: Codes
    units: Codes


@dataclass(frozen=True)
class Trained:
    folder: Path
    best_epoch: int
    history: list[Scores]

    @property
    def weights(self) -> Path:
        return self.folder / "best.pt"

    @property
    def best(self) -> Scores:
        return self.history[self.best_epoch]


def make_plan(settings: NetworkSettings, size: int, rate: float, seed: int) -> Plan:
    return Plan(
        size=size,
        rate=rate,
        seed=seed,
        batch=settings.batch,
        epochs=settings.epochs,
        patience=settings.patience,
        weight_decay=settings.weight_decay,
        turn_degrees=settings.turn_degrees,
    )


def make_model(weights_folder: Path | None) -> nn.Module:
    """ResNet-18 with three outputs. Without a folder it starts from random weights."""
    model: nn.Module = resnet18(weights=None)
    if weights_folder is not None:
        url = ResNet18_Weights.IMAGENET1K_V1.url
        state = torch.hub.load_state_dict_from_url(url, str(weights_folder), check_hash=True)
        model.load_state_dict(state)
    model.fc = nn.Linear(512, len(GRADES))
    return model


def changed(image: Image, turn_degrees: float, rng: np.random.Generator) -> Image:
    """Flip and turn a little. Blur, light and cropping stay, because they decide the grade."""
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if rng.random() < 0.5:
        image = image[::-1]
    side = image.shape[0]
    angle = rng.uniform(-turn_degrees, turn_degrees)
    move = cv2.getRotationMatrix2D(((side - 1) / 2, (side - 1) / 2), angle, 1.0)
    turned = cv2.warpAffine(np.ascontiguousarray(image), move, (side, side))
    return turned.astype(np.uint8)


def load(prepared: Path, image_id: str, size: int) -> Image:
    image = read_prepared(prepared, image_id)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.uint8)


def batches(
    photos: Photos, prepared: Path, plan: Plan, epoch: int | None
) -> Iterator[tuple[Tensor, Tensor]]:
    """Batches for one training epoch, or every photo once and unchanged if `epoch` is None."""
    order = np.arange(len(photos.ids))
    if epoch is not None:
        np.random.default_rng([plan.seed, epoch]).shuffle(order)

    def one(place: int) -> Image:
        image = load(prepared, photos.ids[order[place]], plan.size)
        if epoch is None:
            return image
        rng = np.random.default_rng([plan.seed, epoch, place])
        return changed(image, plan.turn_degrees, rng)

    starts = range(0, len(order), plan.batch)
    if epoch is not None and len(order) % plan.batch == 1:
        starts = starts[:-1]  # batch normalisation cannot train on a single photo
    with ThreadPoolExecutor(WORKERS) as pool:
        waiting: deque[tuple[int, list[Future[Image]]]] = deque()
        for start in starts:
            stop = min(start + plan.batch, len(order))
            waiting.append((start, [pool.submit(one, place) for place in range(start, stop)]))
            if len(waiting) > AHEAD:
                yield _collect(waiting.popleft(), photos.truth, order)
        while waiting:
            yield _collect(waiting.popleft(), photos.truth, order)


def _collect(
    waiting: tuple[int, list[Future[Image]]], truth: Codes, order: NDArray[np.int64]
) -> tuple[Tensor, Tensor]:
    start, futures = waiting
    images = np.stack([future.result() for future in futures])
    # OpenCV keeps blue first. The network expects red first.
    pixels = torch.from_numpy(images[..., ::-1].transpose(0, 3, 1, 2).copy())
    return pixels, torch.from_numpy(truth[order[start : start + len(futures)]])


def ready(pixels: Tensor, device: torch.device) -> Tensor:
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    spread = torch.tensor(SPREAD, device=device).view(1, 3, 1, 1)
    return (pixels.to(device).float() / 255 - mean) / spread


def class_weights(truth: Codes) -> Tensor:
    """Rare grades count for more, so that each grade has the same total weight."""
    counts = np.bincount(truth, minlength=len(GRADES))
    return torch.tensor(len(truth) / (len(GRADES) * counts), dtype=torch.float32)


def predict(
    model: nn.Module, photos: Photos, prepared: Path, plan: Plan, device: torch.device
) -> Numbers:
    model.eval()
    found = []
    with torch.inference_mode():
        for pixels, _ in batches(photos, prepared, plan, epoch=None):
            found.append(model(ready(pixels, device)).double().softmax(dim=1).cpu().numpy())
    return np.concatenate(found)


def train(
    plan: Plan,
    fitting: Photos,
    choosing: Photos,
    prepared: Path,
    models: Path,
    weights_folder: Path | None,
    device: torch.device,
    source: str,
    stop_after: int | None = None,
) -> Trained:
    """Train one network and keep the epoch with the best macro F1 on `choosing`.

    A checkpoint is saved after each epoch. `stop_after` ends the run early, for tests.
    """
    folder = models / f"{plan.name}_{_key(plan, source)}"
    torch.manual_seed(plan.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = make_model(weights_folder).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=plan.rate, weight_decay=plan.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, plan.epochs)
    history: list[Scores] = []
    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        schedule.load_state_dict(saved["schedule"])
        history = saved["history"]

    weigh = nn.CrossEntropyLoss(weight=class_weights(fitting.truth).to(device))
    while not finished(history, plan) and len(history) != stop_after:
        start = time.perf_counter()
        loss = _one_epoch(model, optimiser, weigh, fitting, prepared, plan, len(history), device)
        schedule.step()
        given = predict(model, choosing, prepared, plan, device)
        scores = score(Answers(choosing.truth, choosing.units, given))
        history.append({**scores, "loss": loss, "seconds": time.perf_counter() - start})
        # The best weights go first. If the run stops between the two, the epoch is repeated.
        if best_epoch(history) == len(history) - 1:
            _save(folder / "best.pt", model.state_dict())
        state: dict[str, Any] = {
            "model": model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "schedule": schedule.state_dict(),
            "history": history,
        }
        _save(folder / "last.pt", state)
        print(f"{plan.name} epoch {len(history)}: {_line(history[-1])}", flush=True)
    return Trained(folder, best_epoch(history), history)


def _one_epoch(
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    weigh: nn.Module,
    photos: Photos,
    prepared: Path,
    plan: Plan,
    epoch: int,
    device: torch.device,
) -> float:
    model.train()
    total, seen = torch.zeros((), device=device), 0
    for pixels, truth in batches(photos, prepared, plan, epoch):
        loss = weigh(model(ready(pixels, device)), truth.to(device))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        total += loss.detach() * len(truth)
        seen += len(truth)
    mean = float(total) / seen
    if not np.isfinite(mean):
        raise RuntimeError(f"{plan.name}: the loss is not a number")
    return mean


def best_epoch(history: list[Scores]) -> int:
    """The first epoch with the highest macro F1."""
    return max(range(len(history)), key=lambda epoch: history[epoch]["macro_f1"])


def finished(history: list[Scores], plan: Plan) -> bool:
    if not history:
        return False
    waited = len(history) - 1 - best_epoch(history)
    return len(history) >= plan.epochs or waited >= plan.patience


def load_trained(weights: Path, device: torch.device) -> nn.Module:
    model = make_model(None)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.to(device)


def _key(plan: Plan, source: str) -> str:
    """Changes when the settings, the data or this file change, so old runs are not resumed."""
    code = sha256(Path(__file__).read_bytes())
    return sha256(json.dumps([asdict(plan), source, code]).encode())[:12]


def _save(path: Path, state: dict[str, Any]) -> None:
    buffer = io.BytesIO()
    torch.save(state, buffer)
    write_bytes(path, buffer.getvalue())


def _line(scores: Scores) -> str:
    return ", ".join(f"{name} {value:.3f}" for name, value in scores.items())
