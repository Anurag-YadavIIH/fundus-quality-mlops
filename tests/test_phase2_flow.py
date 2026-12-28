"""The phase 2 steps on drawn photos, on the CPU."""

import json
import shutil
import threading
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
import uvicorn
from conftest import draw_retina, git, save_photo

from fundusq import cli, deploy, phase2, retrain
from fundusq.files import sha256
from fundusq.photos import prepared_folder
from fundusq.service import create_app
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
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "all")


@pytest.fixture(scope="module")
def drawn(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The drawn photos, their grades and a repository. Each test gets a copy."""
    base = tmp_path_factory.mktemp("drawn")
    repo, work = base / "repo", base / "work"
    (repo / "data/ids").mkdir(parents=True)
    (work / "labels").mkdir(parents=True)
    ids = [f"{n}_left" for n in range(1, 73)]
    grades = np.arange(72) % 3
    for name, grade in zip(ids, grades, strict=True):
        image = draw_retina(int(name.split("_")[0]), 300, 300, (1.4, 0.7, 0.25)[grade])
        save_photo(name, image, base, prepared_folder(work, 512, 95))
    labels = pd.DataFrame({"image": [f"{name}.jpeg" for name in ids], "quality": grades})
    labels.to_csv(work / "labels/labels.csv")
    sets = ["old_train"] * 24 + ["old_validation"] * 9 + ["old_gate"] * 3
    replay = ("old_replay_threshold", "old_replay_check", "new_label_pool")
    for name in (*replay, "new_gate", "old_locked_test", "new_locked_test"):
        sets += [name] * 6
    pd.DataFrame({"image_id": ids, "set": sets, "unit": range(72)}).to_csv(
        repo / "data/ids/sets.csv", index=False
    )
    text = CONFIG.read_text(encoding="utf-8")
    old = {"Label_EyeQ_train.csv": "labels.csv", "12543": "72"}
    old["34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480"] = sha256(
        (work / "labels/labels.csv").read_bytes()
    )
    for before, after in old.items():
        assert before in text
        text = text.replace(before, after)
    (repo / "phase1.toml").write_text(text, encoding="utf-8")
    (repo / "phase2.toml").write_text(SETTINGS, encoding="utf-8")
    git(repo, "init", "-q")
    commit(repo)
    return base


def enter(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(project / "repo")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(scope="module")
def trained(drawn: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Both models, trained and frozen once for all tests. The freeze is not committed."""
    base = tmp_path_factory.mktemp("trained")
    shutil.copytree(drawn, base, dirs_exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        enter(base, patch)
        for name in ("simple", "network", "freeze"):
            step(base, name)
    return base


@pytest.fixture
def project(drawn: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(drawn, tmp_path, dirs_exist_ok=True)
    enter(tmp_path, monkeypatch)
    return tmp_path


@pytest.fixture
def frozen(trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # The run records hold the full path of the first copy, so each test starts new ones.
    left_out = shutil.ignore_patterns("last.pt", "mlflow.db", "mlartifacts")
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True, ignore=left_out)
    enter(tmp_path, monkeypatch)
    return tmp_path


def step(project: Path, *name: str) -> None:
    base = ["--config", "phase1.toml", "--phase2", "phase2.toml", "--work", str(project / "work")]
    cli.main([*base, *name])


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


def test_the_gate_opens_once_and_only_for_frozen_models(frozen: Path) -> None:
    project, repo, work = frozen, frozen / "repo", frozen / "work"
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


def test_a_model_goes_live_only_after_the_running_service_agrees(
    frozen: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, repo, work = frozen, frozen / "repo", frozen / "work"
    commit(repo)
    step(project, "gate")
    results = repo / "reports/phase2_results.json"
    ships = json.loads(results.read_text())
    results.write_text(json.dumps({**ships, "ships": "simple"}))
    commit(repo)
    with pytest.raises(NotImplementedError, match="simple"):
        step(project, "register")
    results.write_text(json.dumps({**ships, "ships": "network"}))
    commit(repo)
    step(project, "register")

    registry = mlflow.MlflowClient()
    tags = registry.get_model_version(deploy.REGISTERED, "1").tags
    kept = json.loads((repo / "reports/phase2_frozen.json").read_text())["models"]["network"]
    assert tags["weights_sha256"] == kept["sha256"]
    assert float(tags["reject_cutoff"]) == kept["reject_cutoff"]
    assert registry.get_registered_model(deploy.REGISTERED).aliases == {}

    server = uvicorn.Server(
        uvicorn.Config(create_app(work / "served/1"), port=0, log_level="critical")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    monkeypatch.setattr(deploy, "container_facts", lambda name: {"peak_memory_mb": 1})
    monkeypatch.setattr(deploy, "WARM_UP", 2)
    check = ["check", "--originals", str(project), "--url", f"http://127.0.0.1:{port}"]
    try:
        with monkeypatch.context() as strict:
            strict.setattr(deploy, "TOLERANCE", -1.0)
            with pytest.raises(RuntimeError, match="does not go live"):
                step(project, *check)
        assert registry.get_registered_model(deploy.REGISTERED).aliases == {}
        commit(repo)
        step(project, *check)
    finally:
        server.should_exit = True
        thread.join()
    live = registry.get_model_version_by_alias(deploy.REGISTERED, deploy.LIVE)
    assert str(live.version) == "1"
    report = json.loads((repo / "reports/service_v1.json").read_text())
    assert report["service_against_pytorch"]["photos"] + report["photos_refused"] == 9
    assert report["requests_timed"] == 7
    assert "_left" not in json.dumps(report)


def test_retraining_waits_for_a_yes_and_the_gates_open_once(
    frozen: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, repo = frozen, frozen / "repo"
    commit(repo)
    step(project, "gate")
    alert = {name: {"median_photos": photos} for name, photos in (("psi", 250), ("ks", None))}
    drift = {
        "model_version": "1",
        "after_the_change": {"all_photos_from_the_new_group": alert},
        "how_the_model_does": {},
    }
    (repo / "reports/phase5_drift.json").write_text(json.dumps(drift))
    step(project, "request")
    commit(repo)
    for name in ("retrain", "promote"):
        with pytest.raises(PermissionError, match="not been approved"):
            step(project, name)

    path = repo / "reports/phase6_request.json"
    approved = {"approved_by": "a person", "approved_on": "2026-01-01"}
    path.write_text(json.dumps({**json.loads(path.read_text()), **approved}))
    with pytest.raises(RuntimeError, match="already"):
        step(project, "request")
    commit(repo)
    monkeypatch.setattr(retrain, "BUDGETS", (4, None))
    monkeypatch.setattr(retrain, "ONE_IN", 2)
    step(project, "retrain")
    assert not (repo / "reports/phase6_results.json").exists()
    with pytest.raises(RuntimeError, match="reports/"):
        step(project, "promote")  # the candidates must be committed first
    commit(repo)

    step(project, "promote")
    results = json.loads((repo / "reports/phase6_results.json").read_text())
    assert [row["labels"] for row in results["candidates"]] == [4, 6]
    assert results["photos"] == {"old_gate": 3, "new_gate": 6}
    assert results["promoted_labels"] in {4, 6, None}
    assert "_left" not in json.dumps(results)
    commit(repo)
    for name in ("retrain", "promote"):
        with pytest.raises(RuntimeError, match="opened"):
            step(project, name)

    # Nothing goes to the registry unless a candidate was promoted, and then only that one.
    path = repo / "reports/phase6_results.json"
    path.write_text(json.dumps({**results, "promoted_labels": None}))
    commit(repo)
    with pytest.raises(RuntimeError, match="nothing was promoted"):
        step(project, "register")
    with pytest.raises(RuntimeError, match="nothing was promoted"):
        step(project, "locked", "--approved-by", "a person")
    path.write_text(json.dumps({**results, "promoted_labels": 4}))
    commit(repo)
    step(project, "register")
    tags = mlflow.MlflowClient().get_model_version(deploy.REGISTERED, "1").tags
    assert tags["weights_sha256"] == results["candidates"][0]["sha256"]
    assert float(tags["reject_cutoff"]) == results["candidates"][0]["reject_cutoff"]

    # The locked test: a name, frozen models, and only once.
    with pytest.raises(PermissionError, match="name of the person"):
        step(project, "locked", "--approved-by", " ")
    weights = project / "work" / results["candidates"][0]["file"]
    right = weights.read_bytes()
    weights.write_bytes(right + b"x")
    with pytest.raises(RuntimeError, match="changed since the freeze"):
        step(project, "locked", "--approved-by", "a person")
    weights.write_bytes(right)
    assert not (repo / "reports/phase7_locked_test.json").exists()
    step(project, "locked", "--approved-by", "a person")
    locked = json.loads((repo / "reports/phase7_locked_test.json").read_text())
    assert locked["photos"] == {"old_locked_test": 6, "new_locked_test": 6}
    assert locked["approved_by"] == "a person"
    before, after = (
        locked[one]["scores"]["new_locked_test"]["macro_f1"]["value"] for one in ("before", "after")
    )
    assert locked["change"]["new_locked_test"]["macro_f1"]["value"] == after - before
    assert "_left" not in json.dumps(locked)
    commit(repo)
    with pytest.raises(RuntimeError, match="already opened"):
        step(project, "locked", "--approved-by", "a person")
