"""The three commands, run in order on synthetic photos."""

import json
from pathlib import Path

import pandas as pd
import pytest
from conftest import draw_retina, jpeg

from fundusq import cli, photos
from fundusq.config import load_config
from fundusq.files import sha256

GRADE_CYCLE = [0, 0, 1, 2]
COPIES = {"33_left": "1_left"}  # patient 33 repeats patient 1's photo

CONFIG = """
seed = 7
[stop]
unusable_share = 0.05
largest_unit_share = 0.2
[labels]
base_url = "http://unused.invalid/"
file = "labels.csv"
sha256 = "{digest}"
rows = {rows}
[prepare]
size = 256
jpeg_quality = 95
[groups]
tolerance_px = 40
[duplicates]
candidate_min = 0.25
duplicate_min = 0.40
[new_group]
min_images = 8
min_reject = 2
[splits.old]
train = 0.5
locked_test = 0.5
[splits.new]
label_pool = 0.5
locked_test = 0.5
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    originals, work = tmp_path / "originals", tmp_path / "work"
    originals.mkdir()
    (work / "labels").mkdir(parents=True)
    lines = [",image,quality,DR_grade"]
    for patient in range(1, 35):
        name = f"{patient}_left"
        width, height = (640, 480) if patient <= 20 or patient > 32 else (500, 500)
        source = COPIES.get(name, name)
        image = draw_retina(int(source.split("_")[0]), width, height)
        (originals / f"{name}.jpeg").write_bytes(jpeg(image, 80 if name in COPIES else 92))
        lines.append(f"{patient},{name}.jpeg,{GRADE_CYCLE[patient % 4]},0")
    (originals / "34_left.jpeg").unlink()
    labels = ("\n".join(lines) + "\n").encode()
    (work / "labels" / "labels.csv").write_bytes(labels)
    config = CONFIG.format(digest=sha256(labels), rows=34)
    (tmp_path / "config.toml").write_text(config, encoding="utf-8")
    return tmp_path


def run(project: Path, work: str = "work") -> None:
    base = ["--config", str(project / "config.toml"), "--work", str(project / work)]
    originals = str(project / "originals")
    cli.main([*base, "photos", "--originals", originals, "--workers", "2"])
    cli.main([*base, "pairs"])
    cli.main([*base, "sets"])


def test_flow_is_correct_and_repeatable(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = project / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    run(project)
    sets_file, report_file = repo / "data/ids/sets.csv", repo / "reports/phase1_counts.json"
    first = (sets_file.read_bytes(), report_file.read_bytes())

    table = pd.read_csv(sets_file).set_index("image_id")
    assert table.loc["34_left", "set"] == "unusable"
    assert table.loc["33_left", "set"] == "duplicate"
    assert (table["set"] == "duplicate").sum() == 1
    new = table[table["set"].str.startswith("new_")]
    assert set(new["group"]) == {"500x500"}
    assert len(new) == 12

    report = json.loads(report_file.read_text())
    assert report["new_group"] == "500x500"
    assert report["photo_status"] == {"missing": 1, "ok": 33}
    assert report["sets_sha256"] == sha256(first[0])
    assert (project / "work/review/borderline.jpg").exists()
    # EyeQ labels are not ours to pass on, so no grade may reach the ID list.
    assert "grade" not in table.columns

    (project / "second/labels").mkdir(parents=True)
    labels = (project / "work/labels/labels.csv").read_bytes()
    (project / "second/labels/labels.csv").write_bytes(labels)
    run(project, "second")
    assert (sets_file.read_bytes(), report_file.read_bytes()) == first


def test_real_settings_load() -> None:
    config = load_config(Path(__file__).parents[1] / "configs/phase1.toml")
    assert config.labels.rows == 12543
    assert set(config.new_shares) == {"label_pool", "gate", "locked_test"}


def test_out_of_date_pairs_stop_the_run(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(project)
    run(project)
    records = project / "work/photos.csv"
    records.write_bytes(records.read_bytes().replace(b"34_left,missing", b"34_left,unreadable"))
    base = ["--config", str(project / "config.toml"), "--work", str(project / "work")]
    with pytest.raises(ValueError, match="run the pairs step again"):
        cli.main([*base, "sets"])


def test_pairs_from_another_preparation_version_stop_the_run(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project)
    run(project)
    monkeypatch.setattr(photos, "PREPARE_VERSION", photos.PREPARE_VERSION + 1)
    base = ["--config", str(project / "config.toml"), "--work", str(project / "work")]
    with pytest.raises(ValueError, match="run the pairs step again"):
        cli.main([*base, "sets"])
