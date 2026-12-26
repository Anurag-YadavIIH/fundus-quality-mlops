"""The phase 2 steps on drawn photos, on the CPU."""

import json
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from conftest import draw_retina, jpeg

from fundusq import cli, phase2
from fundusq.files import sha256
from fundusq.photos import process_photo
from fundusq.tracking import EXPERIMENT

CONFIG = Path(__file__).parents[1] / "configs/phase1.toml"
SETTINGS = """
seed = 1
[scores]
bootstrap_samples = 50
reject_target = 0.9
[simple]
folds = 2
class_weights = ["balanced"]
logistic_penalties = [1.0]
tree_leaves = [3]
tree_rates = [0.1]
tree_rounds = 5
[network]
start_from = "random"
sizes = [64]
rates = [1e-3, 1e-4]
seeds = [1, 2]
batch = 8
epochs = 2
patience = 2
weight_decay = 1e-4
turn_degrees = 15
"""


def commit(repo: Path) -> None:
    who = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    for command in (["add", "."], [*who, "commit", "-q", "-m", "all"]):
        subprocess.run(["git", *command], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo, work = tmp_path / "repo", tmp_path / "work"
    (repo / "data/ids").mkdir(parents=True)
    (work / "labels").mkdir(parents=True)
    ids = [f"{n}_left" for n in range(1, 37)]
    grades = np.arange(36) % 3
    for name, grade in zip(ids, grades, strict=True):
        image = draw_retina(int(name.split("_")[0]), 300, 300, (1.4, 0.7, 0.25)[grade])
        (tmp_path / f"{name}.jpeg").write_bytes(jpeg(image))
        process_photo(name, tmp_path, work / "prepared_v1_512px_q95", 512, 95)
    labels = pd.DataFrame({"image": [f"{name}.jpeg" for name in ids], "quality": grades})
    labels.to_csv(work / "labels/labels.csv")
    sets = ["old_train"] * 24 + ["old_validation"] * 9 + ["old_gate"] * 3
    pd.DataFrame({"image_id": ids, "set": sets, "unit": range(36)}).to_csv(
        repo / "data/ids/sets.csv", index=False
    )
    text = CONFIG.read_text(encoding="utf-8")
    old = {"Label_EyeQ_train.csv": "labels.csv", "12543": "36"}
    old["34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480"] = sha256(
        (work / "labels/labels.csv").read_bytes()
    )
    for before, after in old.items():
        assert before in text
        text = text.replace(before, after)
    (repo / "phase1.toml").write_text(text, encoding="utf-8")
    (repo / "phase2.toml").write_text(SETTINGS, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    commit(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return tmp_path


def step(project: Path, name: str) -> None:
    base = ["--config", "phase1.toml", "--phase2", "phase2.toml", "--work", str(project / "work")]
    cli.main([*base, name])


def run_names() -> list[str]:
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], output_format="list")
    return sorted(str(run.info.run_name) for run in runs)


def test_the_simple_step(project: Path) -> None:
    step(project, "simple")
    assert (project / "work/models/simple.joblib").exists()
    assert run_names() == [
        "simple cv: boosted trees",
        "simple cv: logistic regression",
        "simple: chosen",
    ]
    # Nothing is written to the repo, so the next step can run.
    step(project, "simple")


def test_the_network_step_can_be_started_again(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    step(project, "network")
    names = run_names()
    assert len(names) == 3  # two settings, then the better one with the second seed
    assert sum(name.endswith("seed2") for name in names) == 1
    capsys.readouterr()
    step(project, "network")
    assert run_names() == names
    assert " epoch 1:" not in capsys.readouterr().out


def test_timing_saves_nothing(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(phase2, "WARM_UP", 1)
    step(project, "time")
    assert "all runs on cpu: at most" in capsys.readouterr().out
    assert not (project / "work/models").exists()
    assert not (project / "work/mlflow.db").exists()


@pytest.mark.parametrize("name", ["simple", "network"])
def test_uncommitted_code_stops_a_run_that_counts(project: Path, name: str) -> None:
    (project / "repo/phase2.toml").write_text(SETTINGS + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"phase2\.toml"):
        step(project, name)


def test_the_gate_opens_once_and_only_for_frozen_models(project: Path) -> None:
    repo, work = project / "repo", project / "work"
    step(project, "simple")
    step(project, "network")
    step(project, "freeze")
    with pytest.raises(RuntimeError, match="reports/"):
        step(project, "gate")  # the freeze must be committed first
    commit(repo)

    model = work / "models/simple.joblib"
    kept = model.read_bytes()
    model.write_bytes(kept + b" ")
    with pytest.raises(RuntimeError, match=r"changed since the freeze: \['simple'\]"):
        step(project, "gate")
    model.write_bytes(kept)

    step(project, "gate")
    results = json.loads((repo / "reports/phase2_results.json").read_text())
    assert results["photos"] == 3
    assert results["ships"] in {"simple", "network", "none"}
    assert results["always_good"]["reject_sensitivity"]["value"] == 0
    assert "_left" not in json.dumps(results)
    assert {"gate: simple", "gate: network"} <= set(run_names())
    commit(repo)
    for name, reason in (("gate", "already opened"), ("freeze", "has been opened")):
        with pytest.raises(RuntimeError, match=reason):
            step(project, name)
