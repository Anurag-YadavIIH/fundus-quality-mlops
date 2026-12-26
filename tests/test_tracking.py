import os
import subprocess
from pathlib import Path

import mlflow
import pytest

from fundusq.tracking import EXPERIMENT, Source, clean_commit, recorded


def git(folder: Path, *args: str) -> str:
    who = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    done = subprocess.run(["git", *who, *args], cwd=folder, capture_output=True, check=True)
    return done.stdout.decode().strip()


def test_uncommitted_changes_are_refused(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / "code.py").write_text("one")
    with pytest.raises(RuntimeError, match=r"code\.py"):
        clean_commit(tmp_path)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "first")
    assert clean_commit(tmp_path) == git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "code.py").write_text("two")
    with pytest.raises(RuntimeError, match=r"code\.py"):
        clean_commit(tmp_path)


def test_a_run_holds_its_source_and_stays_in_the_work_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, work = tmp_path / "repo", tmp_path / "work"
    repo.mkdir()
    work.mkdir()
    monkeypatch.chdir(repo)
    source = Source("abc123", {"sets_sha256": "f00d"})
    note = work / "note.txt"
    note.write_text("kept")
    with recorded(work, "first", source, {"rate": 0.1}):
        mlflow.log_metric("macro_f1", 0.5)
        mlflow.log_artifact(str(note))
    found = mlflow.search_runs(experiment_names=[EXPERIMENT], output_format="list")[0]
    assert found.data.tags["commit"] == "abc123"
    assert "torch" in found.data.tags
    assert found.data.params == {"sets_sha256": "f00d", "rate": "0.1"}
    assert found.data.metrics == {"macro_f1": 0.5}
    assert (work / "mlflow.db").exists()
    assert len(list((work / "mlartifacts").rglob("note.txt"))) == 1
    assert list(repo.iterdir()) == []


def test_usage_data_is_off() -> None:
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
