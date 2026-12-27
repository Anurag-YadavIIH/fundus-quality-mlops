"""Command line. Phase 1: photos, pairs, sets. Phase 2: simple, time, network, freeze, gate.

Phase 3: register, check.

Phase 5: replay.

Phase 6: request, retrain, promote.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fundusq import duplicates
from fundusq.build import build_sets
from fundusq.config import Config, load_config
from fundusq.duplicates import decide, find_pairs, is_unclear
from fundusq.files import only_run, sha256, sha256_text, write_bytes, write_csv, write_report
from fundusq.labels import fetch_labels, read_labels
from fundusq.photos import prepared_folder, process_all
from fundusq.review import write_page

SET_COLUMNS = ["image_id", "set", "group", "width", "height", "sha256", "unit"]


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
    pairs = find_pairs(photos, prepared, config.partners, config.unclear_from)
    write_csv(work / "pairs.csv", pairs)
    write_bytes(work / "pairs.source", _pairs_source(config, work).encode())
    unclear = pairs[is_unclear(pairs, config.unclear_from, config.same_from)]
    write_csv(work / "review" / "unclear.csv", unclear)
    write_page(unclear, prepared, work / "review" / "unclear.html")
    matching = int((pairs["points"] >= config.same_from).sum())
    print(f"{len(pairs)} pairs checked, {matching} the same photo, {len(unclear)} unclear")
    print(f"judge the pairs in {work / 'review' / 'unclear.html'} before the next step")


def run_sets(config: Config, config_path: Path, work: Path, repo: Path) -> None:
    if (work / "pairs.source").read_text() != _pairs_source(config, work):
        raise ValueError("pairs.csv is out of date: run the pairs step again")
    pairs = pd.read_csv(work / "pairs.csv")
    judged_path = repo / "data" / "ids" / "judged_pairs.csv"
    judged = pd.DataFrame(columns=["image_a", "image_b", "same"])
    if judged_path.exists():
        judged = pd.read_csv(judged_path)
    pairs["same"] = decide(pairs, judged, config.unclear_from, config.same_from)
    result = build_sets(_labels(config, work), _read_records(work), pairs, config)
    ids_path = repo / "data" / "ids" / "sets.csv"
    write_csv(ids_path, result.table[SET_COLUMNS])
    report = {
        "labels_sha256": config.labels.sha256,
        "config_sha256": sha256_text(config_path),
        "sets_sha256": sha256(ids_path.read_bytes()),
        **result.report,
    }
    write_report(repo / "reports" / "phase1_counts.json", report)


def _pairs_source(config: Config, work: Path) -> str:
    """What pairs.csv was made from."""
    records = sha256((work / "photos.csv").read_bytes())
    prepared = prepared_folder(work, config.image_size, config.jpeg_quality).name
    check = f"check_v{duplicates.CHECK_VERSION}"
    return f"{records} {prepared} {check} {config.partners} {config.unclear_from}"


def _labels(config: Config, work: Path) -> pd.DataFrame:
    return read_labels(work / "labels" / config.labels.file, config.labels)


def _read_records(work: Path) -> pd.DataFrame:
    return pd.read_csv(work / "photos.csv", keep_default_na=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fundusq", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.toml"))
    parser.add_argument("--phase2", type=Path, default=Path("configs/phase2.toml"))
    parser.add_argument("--work", type=Path, required=True, help="folder outside the repo")
    steps = parser.add_subparsers(dest="step", required=True)
    photos = steps.add_parser("photos", help="record sizes and hashes, save prepared copies")
    photos.add_argument("--originals", type=Path, required=True, help="EyePACS photos, read only")
    photos.add_argument("--workers", type=int, default=4)
    steps.add_parser("pairs", help="find photos filed under two patient IDs")
    steps.add_parser("sets", help="make the sets and the count report")
    steps.add_parser("simple", help="choose and fit the simple model")
    steps.add_parser("time", help="time a few training steps of the network")
    steps.add_parser("network", help="train the network with every setting")
    steps.add_parser("freeze", help="choose the Reject cut-offs and lock both models")
    steps.add_parser("gate", help="score the locked models on old_gate, once")
    steps.add_parser("register", help="export the model that ships, check it and register it")
    check = steps.add_parser("check", help="check and time the running service, then mark it live")
    check.add_argument("--originals", type=Path, required=True, help="EyePACS photos, read only")
    check.add_argument("--url", default="http://127.0.0.1:8000")
    check.add_argument("--container", default="fundusq", help="its name in Docker")
    replay = steps.add_parser("replay", help="set the drift limits, once, and test them")
    replay.add_argument("--originals", type=Path, required=True, help="EyePACS photos, read only")
    replay.add_argument("--version", required=True, help="the registered model version")
    steps.add_parser("request", help="write a retraining request from the drift report")
    steps.add_parser("retrain", help="after approval: train one model for each label budget")
    steps.add_parser("promote", help="score the live and the new models on both gates, once")
    locked = steps.add_parser(
        "locked", help="score the last two live models on the locked test, once"
    )
    locked.add_argument("--approved-by", required=True, help="the person who said yes")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    with only_run(args.work):
        if args.step == "photos":
            run_photos(config, args.originals, args.work, args.workers)
        elif args.step == "pairs":
            run_pairs(config, args.work)
        elif args.step == "sets":
            run_sets(config, args.config, args.work, Path.cwd())
        else:
            # Loaded here, because PyTorch and MLflow are slow to load and phase 1 needs neither.
            from fundusq import gate, phase2

            project = phase2.open_project(config, args.phase2, args.work, Path.cwd())
            if args.step in ("request", "retrain", "promote"):
                from fundusq import retrain

                {
                    "request": retrain.run_request,
                    "retrain": retrain.run_retrain,
                    "promote": retrain.run_promotion,
                }[args.step](project)
                return
            if args.step == "locked":
                from fundusq.locked import run_locked

                run_locked(project, args.approved_by)
                return
            if args.step == "replay":
                from fundusq.replay import run_replay

                run_replay(project, args.originals, args.version)
                return
            if args.step in ("register", "check"):
                from fundusq import deploy

                if args.step == "register":
                    deploy.run_register(project, config)
                else:
                    deploy.run_check(project, args.originals, args.url, args.container)
                return
            {
                "simple": phase2.run_simple,
                "time": phase2.run_time,
                "network": phase2.run_network,
                "freeze": gate.run_freeze,
                "gate": gate.run_gate,
            }[args.step](project)
