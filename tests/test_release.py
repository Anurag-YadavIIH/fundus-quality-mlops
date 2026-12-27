import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from fundusq.files import sha256
from fundusq.release import why_blocked, wrong_files

sys.path.append(str(Path(__file__).parents[1] / "scripts"))
import release as release_job

RELEASE = {"model_version": "4", "model_sha256": "onnx", "weights_sha256": "weights"}


def write(repo: Path, name: str, content: dict[str, Any]) -> None:
    (repo / "reports").mkdir(exist_ok=True)
    (repo / "reports" / name).write_text(json.dumps(content))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository where this release may go."""
    write(
        tmp_path,
        "phase2_frozen.json",
        {"models": {"network": {"sha256": "weights", "reject_cutoff": 0.3}}},
    )
    frozen = sha256((tmp_path / "reports/phase2_frozen.json").read_bytes())
    gate = {"reject_sensitivity": {"value": 0.88}}
    write(
        tmp_path,
        "phase2_results.json",
        {"ships": "network", "frozen_sha256": frozen, "network": gate},
    )
    service = {"model": {"sha256": "onnx", "reject_cutoff": 0.3}, "weights_sha256": "weights"}
    write(tmp_path, "service_v4.json", {**service, "service_against_pytorch": {"passes": True}})
    return tmp_path


def change(repo: Path, name: str, **new: Any) -> None:
    path = repo / "reports" / name
    path.write_text(json.dumps({**json.loads(path.read_text()), **new}))


def test_the_model_that_won_the_gate_may_go(repo: Path) -> None:
    assert why_blocked(RELEASE, repo) == []


def test_a_model_without_reports_is_blocked(repo: Path) -> None:
    other = {"model_version": "9", "model_sha256": "x", "weights_sha256": "y"}
    reasons = " ".join(why_blocked(other, repo))
    assert "no service check" in reasons
    assert "no gate result" in reasons


@pytest.mark.parametrize("part", ["model_sha256", "weights_sha256"])
def test_a_swapped_file_is_blocked(repo: Path, part: str) -> None:
    assert why_blocked({**RELEASE, part: "other"}, repo)


def test_a_service_that_disagrees_is_blocked(repo: Path) -> None:
    change(repo, "service_v4.json", service_against_pytorch={"passes": False})
    assert why_blocked(RELEASE, repo) == ["the service does not agree with the original model"]


def test_the_safety_floor_is_checked_again(repo: Path) -> None:
    change(repo, "phase2_results.json", network={"reject_sensitivity": {"value": 0.84}})
    assert "0.840" in why_blocked(RELEASE, repo)[0]


def test_a_changed_freeze_or_no_winner_is_blocked(repo: Path) -> None:
    change(repo, "phase2_results.json", frozen_sha256="other")
    assert why_blocked(RELEASE, repo) == ["no gate result approves these weights"]
    change(repo, "phase2_results.json", ships="none")
    assert why_blocked(RELEASE, repo) == ["no gate result approves these weights"]


@pytest.mark.parametrize(("rule", "blocked"), [(True, False), (False, True)])
def test_a_retrained_model_needs_every_promotion_rule(
    repo: Path, rule: bool, blocked: bool
) -> None:
    gate = {"reject_sensitivity": {"value": 0.9}}
    row = {
        "sha256": "new",
        "labels": 800,
        "rule": {"a": True, "b": rule},
        "reject_cutoff": 0.3,
        "scores": {"old_gate": gate, "new_gate": gate},
    }
    write(repo, "phase6_results.json", {"candidates": [row], "promoted_labels": 800})
    change(repo, "service_v4.json", weights_sha256="new")
    assert bool(why_blocked({**RELEASE, "weights_sha256": "new"}, repo)) == blocked


def test_a_retrained_model_that_did_not_win_is_blocked(repo: Path) -> None:
    gates = {"old_gate": {"reject_sensitivity": {"value": 0.9}}}
    row = {"sha256": "new", "labels": 800, "rule": {"a": True}, "scores": gates}
    results = {"candidates": [{**row, "reject_cutoff": 0.3}], "promoted_labels": 400}
    write(repo, "phase6_results.json", results)
    change(repo, "service_v4.json", weights_sha256="new")
    blocked = why_blocked({**RELEASE, "weights_sha256": "new"}, repo)
    assert blocked == ["no gate result approves these weights"]


def test_the_slow_alert_follows_the_version_that_is_live() -> None:
    root = Path(__file__).parents[1]
    live = json.loads((root / "releases/live.json").read_text())["model_version"]
    check = json.loads((root / f"reports/service_v{live}.json").read_text())
    rules = (root / "monitoring/rules.yml").read_text(encoding="utf-8")
    found = re.search(r"fundusq_seconds_bucket\[5m\]\)\)\) > ([\d.]+)", rules)
    assert found
    assert float(found[1]) == pytest.approx(2 * check["latency_ms"]["p95"] / 1000, abs=0.001)


def test_a_signed_photo_is_sent_as_plain_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """curl signs a wrong hash for a form (-F), and AWS would then refuse the photo."""
    seen: dict[str, Any] = {}

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        seen["command"] = command
        body = next(part[1:] for part in command if part.startswith("@"))
        seen["body"] = Path(body).read_bytes()
        return subprocess.CompletedProcess(command, 0, '{"grade": "Good"}\n200', "")

    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(name, "not-a-real-key")
    monkeypatch.setattr(subprocess, "run", run)
    assert release_job.ask("https://x.test/", "/grade", b"PHOTO") == (200, {"grade": "Good"})
    assert "-F" not in seen["command"]
    assert "--data-binary" in seen["command"]
    assert b"PHOTO" in seen["body"]
    edge = next(p for p in seen["command"] if "boundary=" in p).split("boundary=")[1]
    assert seen["body"].endswith(f"--{edge}--\r\n".encode())
    assert "not-a-real-key" not in " ".join(seen["command"])


def test_a_changed_cutoff_is_blocked(repo: Path) -> None:
    """The cut-off decides how many Reject photos are caught, so it needs the gate too."""
    service = json.loads((repo / "reports/service_v4.json").read_text())
    change(repo, "service_v4.json", model={**service["model"], "reject_cutoff": 0.9})
    assert why_blocked(RELEASE, repo) == ["the cut-off is not the approved one"]


@pytest.mark.parametrize("changed", [None, "model.onnx", "model.json", "drift.json"])
def test_the_downloaded_files_must_be_the_approved_ones(repo: Path, changed: str | None) -> None:
    folder = repo / "model"
    folder.mkdir()
    about = json.loads((repo / "reports/service_v4.json").read_text())["model"]
    about["sha256"] = sha256(b"onnx")
    change(repo, "service_v4.json", model=about)
    for name, data in {
        "model.onnx": b"onnx",
        "model.json": json.dumps(about).encode(),
        "drift.json": b"limits",
    }.items():
        (folder / name).write_bytes(data)
    if changed == "model.json":
        (folder / changed).write_text(json.dumps({**about, "reject_cutoff": 0.9}))
    elif changed:
        (folder / changed).write_bytes(b"other")
    release = {**RELEASE, "model_sha256": about["sha256"], "drift_sha256": sha256(b"limits")}
    expected = [f"{changed} is not the approved file"] if changed else []
    assert wrong_files(release, folder, repo) == expected


def test_a_live_check_that_crashes_still_rolls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    moves: list[tuple[str, str]] = []

    def aws(*args: str) -> dict[str, str]:
        return {"FunctionVersion": "1", "Version": "2"}

    def problem(alias: str, _: str) -> None:
        if alias == "live":
            raise RuntimeError("AWS did not answer")

    monkeypatch.setattr(release_job, "aws", aws)
    monkeypatch.setattr(release_job, "problem", problem)
    monkeypatch.setattr(release_job, "point", lambda alias, version: moves.append((alias, version)))
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: None)
    monkeypatch.setattr(sys, "argv", ["release.py", "image", "4"])
    with pytest.raises(SystemExit):
        release_job.main()
    assert moves == [("next", "2"), ("live", "2"), ("live", "1")]
