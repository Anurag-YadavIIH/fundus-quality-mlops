"""Record runs in MLflow, on this computer only."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

# MLflow sends usage data unless this is set before it is loaded.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

import mlflow

EXPERIMENT = "phase2"
PACKAGES = ["numpy", "opencv-python-headless", "scikit-learn", "torch"]


@dataclass(frozen=True)
class Source:
    """What a run was made from. It is the same for every run of one command."""

    commit: str
    hashes: Mapping[str, str]


def clean_commit(repo: Path) -> str:
    """The current commit. Refuses uncommitted changes, because the run could not be repeated."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    changed = git("status", "--porcelain")
    if changed:
        raise RuntimeError(f"commit these changes before a run that counts:\n{changed}")
    return git("rev-parse", "HEAD")


@contextmanager
def recorded(work: Path, name: str, source: Source, settings: Mapping[str, Any]) -> Iterator[None]:
    """One MLflow run. Inside it, use the usual mlflow.log_metric and mlflow.log_artifact."""
    mlflow.set_tracking_uri(f"sqlite:///{(work / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        # Without this, MLflow puts files in the current folder, which is the repo.
        mlflow.create_experiment(EXPERIMENT, (work / "mlartifacts").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"commit": source.commit, **{p: version(p) for p in PACKAGES}})
        mlflow.log_params({**source.hashes, **settings})
        yield
