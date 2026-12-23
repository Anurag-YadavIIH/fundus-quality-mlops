"""Command line for phase 1: photos, then pairs, then sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fundusq.build import build_sets
from fundusq.config import Config, load_config
from fundusq.duplicates import find_pairs
from fundusq.files import only_run, sha256, write_bytes, write_csv
from fundusq.labels import fetch_labels, read_labels
from fundusq.photos import prepared_folder, process_all
from fundusq.review import pick_borderline, write_sheet

SET_COLUMNS = ["image_id", "set", "group", "width", "height", "sha256"]


def run_photos(config: Config, originals: Path, work: Path, workers: int) -> None:
    labels = read_labels(fetch_labels(config.labels, work / "labels"), config.labels)
    ids = labels["image_id"].tolist()
    records = process_all(ids, originals, work, config.image_size, config.jpeg_quality, workers)
    write_csv(work / "photos.csv", records)
    print(records["status"].value_counts().to_string())


def run_pairs(config: Config, work: Path) -> None:
    photos = _labels(config, work).merge(_read_records(work), on="image_id")
    photos = photos[photos["status"] == "ok"].reset_index(drop=True)
    prepared = prepared_folder(work, config.image_size, config.jpeg_quality)
    pairs = find_pairs(photos, prepared, config.candidate_min)
    write_csv(work / "pairs.csv", pairs)
    write_bytes(work / "pairs.source", _pairs_source(config, work).encode())
    borderline = pick_borderline(pairs, config.duplicate_min, each_side=20)
    write_csv(work / "review" / "borderline.csv", borderline)
    write_sheet(borderline, prepared, work / "review" / "borderline.jpg")
    matching = int((pairs["score"] >= config.duplicate_min).sum())
    print(f"{len(pairs)} candidate pairs, {matching} at or above {config.duplicate_min}")
    print(f"look at {work / 'review' / 'borderline.jpg'} before the next step")


def run_sets(config: Config, config_path: Path, work: Path, repo: Path) -> None:
    if (work / "pairs.source").read_text() != _pairs_source(config, work):
        raise ValueError("pairs.csv is out of date: run the pairs step again")
    pairs = pd.read_csv(work / "pairs.csv")
    result = build_sets(_labels(config, work), _read_records(work), pairs, config)
    ids_path = repo / "data" / "ids" / "sets.csv"
    write_csv(ids_path, result.table[SET_COLUMNS])
    settings = config_path.read_text(encoding="utf-8").encode("utf-8")
    report = {
        "labels_sha256": config.labels.sha256,
        "config_sha256": sha256(settings),
        "sets_sha256": sha256(ids_path.read_bytes()),
        **result.report,
    }
    text = json.dumps(report, indent=2) + "\n"
    write_bytes(repo / "reports" / "phase1_counts.json", text.encode("utf-8"))
    print(text)


def _pairs_source(config: Config, work: Path) -> str:
    """What pairs.csv was made from."""
    records = sha256((work / "photos.csv").read_bytes())
    prepared = prepared_folder(work, config.image_size, config.jpeg_quality).name
    return f"{records} {prepared} {config.candidate_min}"


def _labels(config: Config, work: Path) -> pd.DataFrame:
    return read_labels(work / "labels" / config.labels.file, config.labels)


def _read_records(work: Path) -> pd.DataFrame:
    return pd.read_csv(work / "photos.csv", keep_default_na=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fundusq", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.toml"))
    parser.add_argument("--work", type=Path, required=True, help="folder outside the repo")
    steps = parser.add_subparsers(dest="step", required=True)
    photos = steps.add_parser("photos", help="record sizes and hashes, save prepared copies")
    photos.add_argument("--originals", type=Path, required=True, help="EyePACS photos, read only")
    photos.add_argument("--workers", type=int, default=4)
    steps.add_parser("pairs", help="find photos filed under two patient IDs")
    steps.add_parser("sets", help="make the sets and the count report")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    with only_run(args.work):
        if args.step == "photos":
            run_photos(config, args.originals, args.work, args.workers)
        elif args.step == "pairs":
            run_pairs(config, args.work)
        else:
            run_sets(config, args.config, args.work, Path.cwd())
