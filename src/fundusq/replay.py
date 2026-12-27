"""Phase 5: score the replay sets as the service does, set the alert thresholds, then
measure false alarms and how fast the new group is noticed. Rules: docs/PHASE_5_PLAN.md."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from fundusq.drift import (
    EVERY,
    GRADE,
    MEASURES,
    SIGNALS,
    WINDOW,
    Reference,
    set_thresholds,
)
from fundusq.files import sha256, write_bytes, write_csv, write_report
from fundusq.grader import DRIFT, Grader, RefusedError
from fundusq.grades import GRADES, Codes, Numbers
from fundusq.open_sets import CHOOSING, load_replay
from fundusq.phase2 import Project
from fundusq.scores import codes

THRESHOLD, CHECK, NEW = "old_replay_threshold", "old_replay_check", "new_label_pool"
SETS = (CHOOSING, THRESHOLD, CHECK, NEW)
REPORT = Path("reports/phase5_drift.json")
ACCEPTED = 0.05
WINDOWS, PARTS = 5000, 20
STREAMS, LONGEST = 2000, 1000
MIX = 0.25
WORKERS = 4

Draw = Callable[[np.random.Generator, int], Codes]  # places of photos in a table


@dataclass(frozen=True)
class Scored:
    """The photos of one set that got a grade."""

    rows: Numbers  # one column for each signal
    truth: Codes
    units: Codes
    refused: int


def score_set(project: Project, grader: Grader, originals: Path, name: str) -> Scored:
    """Grade each original once, with the service's own code. The numbers are kept on disk."""
    photos = load_replay(project.sets_file, project.labels, name)
    path = project.work / "replay" / grader.about.version / f"{name}.csv"
    if not path.exists():
        with ThreadPoolExecutor(WORKERS) as pool:
            rows = list(pool.map(lambda i: _numbers(grader, originals, i), photos["image_id"]))
        table = pd.DataFrame(rows, columns=SIGNALS)
        table.insert(0, "image_id", photos["image_id"])
        write_csv(path, table)
        print(f"{name}: {len(table)} photos, {int(table['grade'].isna().sum())} refused")
    table = pd.read_csv(path)
    if table["image_id"].tolist() != photos["image_id"].tolist():
        raise RuntimeError(f"{path} is for other photos")
    graded = table["grade"].notna().to_numpy()
    return Scored(
        rows=table.loc[graded, SIGNALS].to_numpy(float),
        truth=codes(photos["grade"].tolist())[graded],
        units=photos["unit"].to_numpy()[graded],
        refused=int((~graded).sum()),
    )


def _numbers(grader: Grader, originals: Path, image_id: str) -> Numbers:
    try:
        return grader.grade((originals / f"{image_id}.jpeg").read_bytes()).signals
    except RefusedError:
        return np.full(len(SIGNALS), np.nan)


def by_patient(units: Codes) -> Draw:
    """Patients with replacement, each with all their photos, until there are enough."""
    order = np.argsort(units, kind="stable")
    _, starts, sizes = np.unique(units[order], return_index=True, return_counts=True)

    def draw(rng: np.random.Generator, photos: int) -> Codes:
        chosen = rng.integers(0, len(starts), photos)
        chosen = chosen[: np.searchsorted(np.cumsum(sizes[chosen]), photos) + 1]
        places = np.concatenate([order[starts[c] : starts[c] + sizes[c]] for c in chosen])
        found: Codes = rng.permutation(places[:photos])
        return found

    return draw


def by_grade(truth: Codes, shares: Numbers) -> Draw:
    """Photos with replacement, with the given share of each grade."""
    groups = [np.flatnonzero(truth == g) for g in range(len(GRADES))]

    def draw(rng: np.random.Generator, photos: int) -> Codes:
        grades = rng.choice(len(GRADES), photos, p=shares)
        return np.array([rng.choice(groups[g]) for g in grades])

    return draw


def measure_windows(
    reference: Reference, rows: Numbers, draw: Draw, windows: int, seed: int
) -> dict[str, Numbers]:
    rng = np.random.default_rng(seed)
    found = [reference.measure(rows[draw(rng, WINDOW)]) for _ in range(windows)]
    return {name: np.array([one[name] for one in found]) for name in MEASURES}


def false_alarms(
    reference: Reference, normal: Scored, thresholds: Mapping[str, Numbers], seed: int
) -> dict[str, Any]:
    """The share of normal windows that alert, and how far it could be off (jackknife)."""

    def over(kept: NDArray[np.bool_], seed: int) -> dict[str, NDArray[np.bool_]]:
        draw = by_patient(normal.units[kept])
        found = measure_windows(reference, normal.rows[kept], draw, WINDOWS, seed)
        return {name: found[name] > thresholds[name] for name in MEASURES}

    everyone = over(np.ones(len(normal.units), bool), seed)
    patients = np.random.default_rng(seed).permutation(np.unique(normal.units))
    without = [
        over(~np.isin(normal.units, part), seed + 1 + n)
        for n, part in enumerate(np.array_split(patients, PARTS))
    ]
    result = {}
    for name in MEASURES:
        rate = float(everyone[name].any(axis=1).mean())
        rates = np.array([one[name].any(axis=1).mean() for one in without])
        error = float(np.sqrt((PARTS - 1) * rates.var()))
        result[name] = {
            "false_alarm_rate": rate,
            "interval": [max(0.0, rate - 1.96 * error), min(1.0, rate + 1.96 * error)],
            "passes": rate <= ACCEPTED,
            "each_signal": _by_signal(everyone[name]),
        }
    return result


def delays(
    reference: Reference,
    thresholds: Mapping[str, Numbers],
    normal: tuple[Numbers, Draw],
    new: tuple[Numbers, Draw],
    share_new: float,
    seed: int,
) -> dict[str, Any]:
    """How many photos after the change until the first alert, over many streams."""
    rng = np.random.default_rng(seed)
    first = {name: np.full(STREAMS, np.inf) for name in MEASURES}
    raised = {name: np.zeros(len(SIGNALS)) for name in MEASURES}
    for stream in range(STREAMS):
        late = int(rng.integers(0, EVERY))  # normal photos since the last judgement
        length = LONGEST + EVERY
        before = normal[0][normal[1](rng, WINDOW + late)]
        after = new[0][new[1](rng, length)]
        stay = rng.random(length) >= share_new
        after[stay] = normal[0][normal[1](rng, length)][stay]
        photos = np.concatenate([before, after])
        waiting = set(MEASURES)
        for end in range(WINDOW + EVERY, len(photos) + 1, EVERY):
            seen = end - WINDOW - late
            if seen > LONGEST or not waiting:
                break
            window = photos[end - WINDOW : end]
            for name in sorted(waiting):
                over = getattr(reference, name)(window) > thresholds[name]
                if over.any():
                    first[name][stream] = seen
                    raised[name][: len(over)] += over
                    waiting.remove(name)
    return {
        name: {
            "median_photos": _number(np.quantile(first[name], 0.5, method="lower")),
            "p95_photos": _number(np.quantile(first[name], 0.95, method="lower")),
            "alert_within": {
                str(n): float((first[name] <= n).mean()) for n in (50, 100, 200, 500, LONGEST)
            },
            "signals_over_at_the_first_alert": {
                signal: round(float(count / max(1, np.isfinite(first[name]).sum())), 3)
                for signal, count in zip(SIGNALS, raised[name], strict=True)
                if count
            },
        }
        for name in MEASURES
    }


def _number(value: Any) -> int | None:
    """None means that fewer than this share of the streams raised an alert."""
    return int(value) if np.isfinite(value) else None


def _by_signal(over: NDArray[np.bool_]) -> dict[str, float]:
    return dict(zip(SIGNALS, over.mean(axis=0).tolist(), strict=False))


def _harm(photos: Scored) -> dict[str, Any]:
    given = photos.rows[:, GRADE].astype(int)
    f1 = []
    for g in range(len(GRADES)):
        right = ((given == g) & (photos.truth == g)).sum()
        f1.append(2 * right / max(1, (given == g).sum() + (photos.truth == g).sum()))
    rejects = photos.truth == GRADES.index("Reject")
    return {
        "photos": len(given),
        "patient_units": len(np.unique(photos.units)),
        "refused": photos.refused,
        "macro_f1": float(np.mean(f1)),
        "reject_sensitivity": float((given[rejects] == GRADES.index("Reject")).mean()),
        "accuracy": float((given == photos.truth).mean()),
        "share_of_each_grade": np.bincount(photos.truth, minlength=len(GRADES)).tolist(),
    }


def report_path(repo: Path, version: str) -> Path:
    """Phase 5 used the first live model. A later one gets its own report."""
    path = repo / REPORT
    if path.exists() and json.loads(path.read_text())["model_version"] != version:
        path = repo / f"reports/drift_v{version}.json"
    if path.exists():
        raise RuntimeError(f"the thresholds are set once. See {path.name}.")
    return path


def run_replay(project: Project, originals: Path, version: str) -> None:
    source = project.source()
    path = report_path(project.repo, version)
    cv2.setNumThreads(1)
    folder = project.work / "served" / version
    grader = Grader(folder, threads=1)
    scored = {name: score_set(project, grader, originals, name) for name in SETS}
    reference = Reference(scored[CHOOSING].rows)
    seed = project.settings.seed

    normal = scored[THRESHOLD]
    windows = measure_windows(reference, normal.rows, by_patient(normal.units), WINDOWS, seed)
    thresholds = {name: set_thresholds(windows[name], ACCEPTED) for name in MEASURES}

    old, new = scored[CHECK], scored[NEW]
    usual = (old.rows, by_patient(old.units))
    same_grades = by_grade(
        new.truth, np.bincount(old.truth, minlength=len(GRADES)) / len(old.truth)
    )
    cases = {
        "only_normal_photos": (usual, 1.0),
        "all_photos_from_the_new_group": ((new.rows, by_patient(new.units)), 1.0),
        "a_quarter_from_the_new_group": ((new.rows, by_patient(new.units)), MIX),
        "new_group_with_the_old_share_of_grades": ((new.rows, same_grades), 1.0),
    }
    report = {
        "commit": source.commit,
        **project.hashes,
        "model_version": version,
        "model_sha256": grader.about.sha256,
        "window": WINDOW,
        "judged_every": EVERY,
        "thresholds": {
            name: dict(zip(SIGNALS, thresholds[name].tolist(), strict=False)) for name in MEASURES
        },
        "normal_windows": false_alarms(reference, old, thresholds, seed + 10),
        "after_the_change": {
            name: delays(reference, thresholds, usual, case, share, seed + 100 + n)
            for n, (name, (case, share)) in enumerate(cases.items())
        },
        "how_the_model_does": {name: _harm(scored[name]) for name in SETS},
    }
    write_report(path, report)
    drift = {
        "reference": reference.rows.tolist(),
        "thresholds": {name: thresholds[name].tolist() for name in MEASURES},
        "report_sha256": sha256(path.read_bytes()),
    }
    write_bytes(folder / DRIFT, json.dumps(drift).encode())
    print(f"wrote {path.name} and the thresholds that the service reads")
