"""Freeze both models, then score each once on old_gate and apply the written rule."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np

from fundusq.features import measure_all
from fundusq.files import sha256, write_report
from fundusq.grades import REJECT_FLOOR, called
from fundusq.network import Photos, load_trained, predict
from fundusq.open_sets import load_gate
from fundusq.phase2 import SIMPLE_MODEL, Project, chosen_network, device, to_photos
from fundusq.scores import (
    GRADES,
    Answers,
    Numbers,
    choose_cutoff,
    intervals,
    paired_difference,
    score,
)
from fundusq.simple import probabilities
from fundusq.tracking import recorded

# From docs/PROTOCOL.md, approved before any model was trained.
MIN_GAIN = 0.02

FROZEN = Path("reports/phase2_frozen.json")
RESULTS = Path("reports/phase2_results.json")


@dataclass(frozen=True)
class Model:
    """One fitted model: its file, the hash of that file, its kind, and how to ask it."""

    file: str  # inside the work folder
    sha256: str
    kind: str
    ask: Callable[[Photos], Numbers]


def load_models(project: Project) -> dict[str, Model]:
    tree = joblib.load(project.work / SIMPLE_MODEL)
    plan, chosen = chosen_network(project)
    place = device()
    network = load_trained(project.work / chosen, place)

    def hash_of(file: str) -> str:
        return sha256((project.work / file).read_bytes())

    return {
        "simple": Model(
            SIMPLE_MODEL,
            hash_of(SIMPLE_MODEL),
            type(tree).__name__,
            lambda photos: probabilities(tree, measure_all(photos.ids, project.prepared)),
        ),
        "network": Model(
            chosen,
            hash_of(chosen),
            plan.name,
            lambda photos: predict(network, photos, project.prepared, plan, place),
        ),
    }


def run_freeze(project: Project) -> None:
    """Choose each Reject cut-off on old_validation, and write down exactly what is frozen."""
    source = project.source()
    if (project.repo / RESULTS).exists():
        raise RuntimeError("the gate has been opened. The frozen models may not change now.")
    settings, photos = project.settings, project.choosing
    frozen: dict[str, Any] = {"commit": source.commit, **project.hashes, "models": {}}
    for name, model in load_models(project).items():
        given = model.ask(photos)
        cutoff = choose_cutoff(photos.truth, given, settings.reject_target)
        answers = Answers(photos.truth, photos.units, given, cutoff)
        frozen["models"][name] = {
            "kind": model.kind,
            "file": model.file,
            "sha256": model.sha256,
            "reject_cutoff": cutoff,
            "old_validation": described(answers, project),
        }
    write_report(project.repo / FROZEN, frozen)


def run_gate(project: Project) -> None:
    """Score the frozen models on old_gate. This can be done once."""
    source = project.source()
    if (project.repo / RESULTS).exists():
        raise RuntimeError(f"the gate was already opened. See {RESULTS}.")
    frozen = json.loads((project.repo / FROZEN).read_text())
    models = load_models(project)
    check_frozen(frozen, models, project)

    photos = to_photos(load_gate(project.sets_file, project.labels))
    answers = {
        name: Answers(
            photos.truth,
            photos.units,
            model.ask(photos),
            frozen["models"][name]["reject_cutoff"],
        )
        for name, model in models.items()
    }
    always_good = np.tile(np.eye(len(GRADES))[0], (len(photos.ids), 1))
    baseline = replace(answers["simple"], probabilities=always_good, cutoff=None)
    simple, network = score(answers["simple"]), score(answers["network"])
    gap = paired_difference(answers["network"], answers["simple"], *_sampling(project))
    results = {
        "set": "old_gate",
        "photos": len(photos.ids),
        "patient_units": len(np.unique(photos.units)),
        "frozen_sha256": sha256((project.repo / FROZEN).read_bytes()),
        "commit": source.commit,
        "ships": choose_model(simple, network, gap["macro_f1"][0]),
        "network_minus_simple": {
            name: {"value": network[name] - simple[name], "interval": gap[name]} for name in gap
        },
        **{name: described(found, project) for name, found in answers.items()},
        "always_good": described(baseline, project),
    }
    write_report(project.repo / RESULTS, results)
    for name, scores in (("simple", simple), ("network", network)):
        about = {key: frozen["models"][name][key] for key in ("kind", "sha256", "reject_cutoff")}
        with recorded(project.work, f"gate: {name}", source, about):
            mlflow.log_metrics({f"gate_{key}": value for key, value in scores.items()})


def choose_model(simple: dict[str, float], network: dict[str, float], low: float) -> str:
    """The rule in docs/PROTOCOL.md. `low` is the lower end of the paired macro F1 interval."""
    simple_passes = simple["reject_sensitivity"] >= REJECT_FLOOR
    network_passes = network["reject_sensitivity"] >= REJECT_FLOOR
    if not simple_passes:
        return "network" if network_passes else "none"
    clearly_better = network["macro_f1"] - simple["macro_f1"] >= MIN_GAIN and low > 0
    return "network" if network_passes and clearly_better else "simple"


def frozen_file(kept: dict[str, Any], project: Project) -> Path:
    """The weights of one frozen model. Refuses a file that has changed."""
    path: Path = project.work / kept["file"]
    if sha256(path.read_bytes()) != kept["sha256"]:
        raise RuntimeError(f"changed since the freeze: {kept['file']}")
    return path


def check_frozen(frozen: dict[str, Any], models: dict[str, Model], project: Project) -> None:
    changed = [name for name, value in project.hashes.items() if frozen[name] != value]
    for name, model in models.items():
        kept = frozen["models"][name]
        if (kept["file"], kept["sha256"]) != (model.file, model.sha256):
            changed.append(name)
    if changed:
        raise RuntimeError(f"changed since the freeze: {changed}")


def _sampling(project: Project) -> tuple[int, int]:
    return project.settings.bootstrap_samples, project.settings.seed


def described(answers: Answers, project: Project) -> dict[str, Any]:
    """Scores with intervals, and how many photos of each grade got each answer."""
    limits = intervals(answers, *_sampling(project))
    given = called(answers.probabilities, answers.cutoff)
    return {
        **{
            name: {"value": value, "interval": limits[name]}
            for name, value in score(answers).items()
        },
        "true_grade_then_answer": {
            true: {
                answer: int(((answers.truth == t) & (given == a)).sum())
                for a, answer in enumerate(GRADES)
            }
            for t, true in enumerate(GRADES)
        },
    }
