from pathlib import Path

import pytest

from fundusq import cli
from fundusq.files import only_run


def test_a_second_run_in_the_same_folder_stops(tmp_path: Path) -> None:
    refused = pytest.raises(RuntimeError, match="another run is using")
    with only_run(tmp_path), refused, only_run(tmp_path):
        pass


def test_runs_in_different_folders_do_not_block_each_other(tmp_path: Path) -> None:
    with only_run(tmp_path / "a"), only_run(tmp_path / "b"):
        pass


def test_the_folder_is_free_again_after_a_crash(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="crash"), only_run(tmp_path):
        raise ValueError("crash")
    with only_run(tmp_path):
        pass


@pytest.mark.parametrize("step", [["photos", "--originals", "nowhere"], ["pairs"], ["sets"]])
def test_every_step_checks_for_another_run_first(tmp_path: Path, step: list[str]) -> None:
    config = Path(__file__).parents[1] / "configs/phase1.toml"
    with only_run(tmp_path), pytest.raises(RuntimeError, match="another run is using"):
        cli.main(["--config", str(config), "--work", str(tmp_path), *step])
