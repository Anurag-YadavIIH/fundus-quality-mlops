"""The phase 2 steps: choose the simple model, time the network, train the network."""

from __future__ import annotations

import io
import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import islice, product
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import torch

from fundusq.config import Config
from fundusq.features import measure_all
from fundusq.files import sha256, sha256_text, write_bytes, write_csv
from fundusq.labels import read_labels
from fundusq.network import (
    Photos,
    Plan,
    Trained,
    batches,
    class_weights,
    make_model,
    make_plan,
    ready,
    train,
)
from fundusq.open_sets import CHOOSING, FITTING, load_open
from fundusq.phase2_config import Phase2Config, load_phase2
from fundusq.photos import prepared_folder
from fundusq.scores import Answers, codes, score
from fundusq.simple import candidates, make_folds, pick, probabilities, try_candidate
from fundusq.tracking import Source, clean_commit, recorded

TIMED, WARM_UP = 40, 8  # batches
# Inside the work folder.
SIMPLE_MODEL = "models/simple.joblib"
CHOSEN_NETWORK = "models/chosen_network.json"


@dataclass(frozen=True)
class Project:
    settings: Phase2Config
    fitting: Photos
    choosing: Photos
    prepared: Path
    work: Path
    repo: Path
    sets_file: Path
    labels: pd.DataFrame
    hashes: dict[str, str]

    @property
    def weights_folder(self) -> Path | None:
        return self.work / "weights" if self.settings.network.start_from == "imagenet" else None

    def source(self) -> Source:
        """Refuses uncommitted changes. Call this first in every run that counts."""
        return Source(clean_commit(self.repo), self.hashes)


def to_photos(table: pd.DataFrame) -> Photos:
    grades = codes(table["grade"].tolist())
    return Photos(table["image_id"].tolist(), grades, table["unit"].to_numpy())


def open_project(config: Config, settings_path: Path, work: Path, repo: Path) -> Project:
    sets_file = repo / "data" / "ids" / "sets.csv"
    labels = read_labels(work / "labels" / config.labels.file, config.labels)
    prepared = prepared_folder(work, config.image_size, config.jpeg_quality)

    return Project(
        settings=load_phase2(settings_path),
        fitting=to_photos(load_open(sets_file, labels, FITTING)),
        choosing=to_photos(load_open(sets_file, labels, CHOOSING)),
        prepared=prepared,
        work=work,
        repo=repo,
        sets_file=sets_file,
        labels=labels,
        hashes={
            "sets_sha256": sha256(sets_file.read_bytes()),
            "labels_sha256": config.labels.sha256,
            "settings_sha256": sha256_text(settings_path),
            "prepared": prepared.name,
        },
    )


def run_simple(project: Project) -> None:
    """Try every setting on patient-grouped folds, then fit the winner on all of old_train."""
    source = project.source()
    settings, fitting, choosing = project.settings, project.fitting, project.choosing
    features = measure_all(fitting.ids, project.prepared)
    folds = make_folds(fitting.truth, fitting.units, settings.simple.folds, settings.seed)
    tried = []
    for candidate in candidates(settings.simple):
        result = try_candidate(candidate, features, fitting.truth, folds, settings.seed)
        name = f"simple cv: {candidate.kind}"
        with recorded(project.work, name, source, {"kind": candidate.kind, **candidate.settings}):
            mlflow.log_metrics({"cv_macro_f1": result.mean, "cv_error": result.standard_error})
        print(f"{result.mean:.4f} +- {result.standard_error:.4f} {candidate}", flush=True)
        tried.append(result)

    winner = pick(tried)
    model = winner.candidate.build(settings.seed).fit(features, fitting.truth)
    path = project.work / SIMPLE_MODEL
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    write_bytes(path, buffer.getvalue())
    seen = measure_all(choosing.ids, project.prepared)
    given = Answers(choosing.truth, choosing.units, probabilities(model, seen))
    scores = {f"validation_{name}": value for name, value in score(given).items()}
    chosen = {"kind": winner.candidate.kind, **winner.candidate.settings}
    with recorded(project.work, "simple: chosen", source, chosen):
        mlflow.log_metrics({"cv_macro_f1": winner.mean, **scores})
        mlflow.log_artifact(str(path))
    write_csv(project.work / "features_old_train.csv", features.reset_index())
    print(f"chosen: {winner.candidate}\n{scores}")


def chosen_network(project: Project) -> tuple[Plan, str]:
    """What `run_network` chose: its settings, and its file inside the work folder."""
    chosen = json.loads((project.work / CHOSEN_NETWORK).read_text())
    return Plan(**chosen["plan"]), chosen["file"]


def run_network(project: Project) -> None:
    """Train every setting with the first seed, then the best setting with the other seeds."""
    source = project.source()
    settings = project.settings.network
    first, *others = settings.seeds
    done: dict[Plan, Trained] = {}
    for size, rate in product(settings.sizes, settings.rates):
        plan = make_plan(settings, size, rate, first)
        done[plan] = _train_and_record(project, plan, source)
    # If two are equal, the smaller photo and the lower rate win, because they come first.
    best = max(done, key=lambda plan: done[plan].best["macro_f1"])
    for seed in others:
        _train_and_record(project, make_plan(settings, best.size, best.rate, seed), source)
    file = done[best].weights.relative_to(project.work).as_posix()
    chosen = json.dumps({"plan": asdict(best), "file": file}, indent=2)
    write_bytes(project.work / CHOSEN_NETWORK, chosen.encode())
    print(f"chosen: {chosen}")


def _train_and_record(project: Project, plan: Plan, source: Source) -> Trained:
    place = device()
    trained = train(
        plan,
        project.fitting,
        project.choosing,
        project.prepared,
        project.work / "models",
        project.weights_folder,
        place,
        "|".join([*project.hashes.values(), project.settings.network.start_from]),
    )
    noted = trained.folder / "recorded"
    if not noted.exists():  # a second start of this step must not record it twice
        extra = {"device": place.type, "start_from": project.settings.network.start_from}
        with recorded(project.work, plan.name, source, {**asdict(plan), **extra}):
            for epoch, scores in enumerate(trained.history, 1):
                named = {
                    name if name in ("loss", "seconds") else f"validation_{name}": value
                    for name, value in scores.items()
                }
                mlflow.log_metrics(named, step=epoch)
            best = {f"best_{name}": value for name, value in trained.best.items()}
            mlflow.log_metrics({"best_epoch": trained.best_epoch + 1, **best})
            mlflow.log_artifact(str(trained.weights))
        noted.touch()
    return trained


def run_time(project: Project) -> None:
    """Time real training steps at each photo size. Nothing is saved or recorded."""
    settings, place = project.settings.network, device()
    seconds = {}
    for size in settings.sizes:
        plan = make_plan(settings, size, settings.rates[0], settings.seeds[0])
        per_photo, memory = _time_steps(project, plan, place)
        # Scoring old_validation is faster than training, so this is a little too high.
        epoch = per_photo * (len(project.fitting.ids) + len(project.choosing.ids))
        seconds[size] = epoch * settings.epochs
        print(
            f"{size} px: {per_photo * 1000:.1f} ms a photo, {epoch / 60:.1f} minutes an epoch, "
            f"at most {seconds[size] / 3600:.1f} hours a run, {memory:.2f} GB of GPU memory"
        )
    first = len(settings.rates) * sum(seconds.values())
    more = (len(settings.seeds) - 1) * max(seconds.values())
    print(f"all runs on {place.type}: at most {(first + more) / 3600:.1f} hours")


def _time_steps(project: Project, plan: Plan, place: torch.device) -> tuple[float, float]:
    torch.manual_seed(plan.seed)
    model = make_model(project.weights_folder).to(place).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=plan.rate)
    weigh = torch.nn.CrossEntropyLoss(weight=class_weights(project.fitting.truth).to(place))
    steps: Iterator[tuple[torch.Tensor, torch.Tensor]] = islice(
        batches(project.fitting, project.prepared, plan, epoch=0), WARM_UP + TIMED
    )
    photos, start = 0, 0.0
    for number, (pixels, truth) in enumerate(steps):
        loss = weigh(model(ready(pixels, place)), truth.to(place))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        loss.item()  # waits for the GPU
        if number < WARM_UP:
            start = time.perf_counter()
        else:
            photos += len(truth)
    memory = torch.cuda.max_memory_allocated() / 1e9 if place.type == "cuda" else 0.0
    return (time.perf_counter() - start) / photos, memory


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
