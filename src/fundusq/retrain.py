"""Phase 6: reveal labels of the new group budget by budget, train again, and apply the
promotion rule. The rules are in docs/PHASE_6_PLAN.md."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from numpy.typing import NDArray

from fundusq.files import sha256, write_report
from fundusq.gate import FROZEN, described, frozen_file
from fundusq.grades import REJECT_FLOOR
from fundusq.network import Photos, load_trained, predict, train
from fundusq.open_sets import GATE, NEW_GATE, load_gate, load_new_gate, load_replay
from fundusq.phase2 import Project, chosen_network, device, to_photos
from fundusq.replay import NEW
from fundusq.replay import REPORT as DRIFT_REPORT
from fundusq.scores import Answers, choose_cutoff, paired_difference, score
from fundusq.tracking import recorded

REQUEST = Path("reports/phase6_request.json")
CANDIDATES = Path("reports/phase6_frozen.json")
RESULTS = Path("reports/phase6_results.json")
BUDGETS = (100, 200, 400, 800, None)  # None is every photo
ONE_IN = 5  # patients kept for choosing the epoch and the cut-off
MIN_GAIN_NEW, MAX_DROP_OLD, MAX_DROP_OLD_LOW = 0.05, 0.02, -0.05


@dataclass(frozen=True)
class Revealed:
    budget: int
    fitting: Photos
    choosing: Photos


def reveal(pool: Photos, budget: int | None, seed: int) -> Revealed:
    """Whole patients in one fixed order, so that a larger budget holds the smaller ones."""
    patients = np.random.default_rng(seed).permutation(np.unique(pool.units))
    sizes = np.array([(pool.units == patient).sum() for patient in patients])
    # A patient who would pass the budget is left out, with everyone after.
    many = len(patients) if budget is None else int((np.cumsum(sizes) <= budget).sum())
    chosen = patients[:many]
    kept = chosen[::ONE_IN]
    return Revealed(
        budget=int(sizes[:many].sum()),
        fitting=_only(pool, np.isin(pool.units, np.setdiff1d(chosen, kept))),
        choosing=_only(pool, np.isin(pool.units, kept)),
    )


def _only(photos: Photos, keep: NDArray[np.bool_]) -> Photos:
    ids = [name for name, one in zip(photos.ids, keep, strict=True) if one]
    return Photos(ids, photos.truth[keep], photos.units[keep])


def together(first: Photos, second: Photos) -> Photos:
    if set(first.units) & set(second.units):
        raise ValueError("a patient is on both sides")
    return Photos(
        [*first.ids, *second.ids],
        np.concatenate([first.truth, second.truth]),
        np.concatenate([first.units, second.units]),
    )


def run_request(project: Project) -> None:
    """Turn a drift alert into a request that a person must approve."""
    if (project.repo / REQUEST).exists():
        raise RuntimeError(f"there is already a request. See {REQUEST}.")
    drift = json.loads((project.repo / DRIFT_REPORT).read_text())
    changed = drift["after_the_change"]["all_photos_from_the_new_group"]
    noticed = {name: found["median_photos"] for name, found in changed.items()}
    if all(median is None for median in noticed.values()):
        raise RuntimeError("there was no drift alert, so there is nothing to ask for")
    write_report(
        project.repo / REQUEST,
        {
            "drift_report_sha256": sha256((project.repo / DRIFT_REPORT).read_bytes()),
            "live_model_version": drift["model_version"],
            "median_photos_until_the_alert": noticed,
            "how_the_live_model_does": drift["how_the_model_does"],
            "asks_for": "labels from new_label_pool, training, and opening new_gate and old_gate",
            "approved_by": None,
            "approved_on": None,
        },
    )


def _check_approved(project: Project) -> None:
    request = json.loads((project.repo / REQUEST).read_text())
    if not request["approved_by"] or not request["approved_on"]:
        raise PermissionError(f"{REQUEST} has not been approved")


def run_retrain(project: Project) -> None:
    """Train one candidate for each budget and freeze them all. The gates stay closed."""
    source = project.source()
    _check_approved(project)
    if (project.repo / RESULTS).exists():
        raise RuntimeError("the gates have been opened. The candidates may not change now.")
    (plan, chosen), place = chosen_network(project), device()
    pool = to_photos(load_replay(project.sets_file, project.labels, NEW))
    frozen: dict[str, Any] = {"commit": source.commit, **project.hashes, "candidates": []}
    revealed = [reveal(pool, budget, project.settings.seed) for budget in BUDGETS]
    for labels in revealed:
        fitting = together(project.fitting, labels.fitting)
        choosing = together(project.choosing, labels.choosing)
        data = sha256(json.dumps([fitting.ids, choosing.ids]).encode())
        trained = train(
            plan,
            fitting,
            choosing,
            project.prepared,
            project.work / "models",
            project.weights_folder,
            place,
            "|".join([*project.hashes.values(), data]),
        )
        network = load_trained(trained.weights, place)
        given = predict(network, choosing, project.prepared, plan, place)
        cutoff = choose_cutoff(choosing.truth, given, project.settings.reject_target)
        about = {
            "labels": labels.budget,
            "labels_for_choosing": len(labels.choosing.ids),
            "file": trained.weights.relative_to(project.work).as_posix(),
            "sha256": sha256(trained.weights.read_bytes()),
            "best_epoch": trained.best_epoch + 1,
            "reject_cutoff": cutoff,
        }
        frozen["candidates"].append(about)
        with recorded(project.work, f"retrain: {labels.budget} labels", source, about):
            mlflow.log_metrics(score(Answers(choosing.truth, choosing.units, given, cutoff)))
    everything = together(project.choosing, pool)
    live = load_trained(project.work / chosen, place)
    given = predict(live, everything, project.prepared, plan, place)
    frozen["live_with_a_new_cutoff"] = {
        "file": chosen,
        "sha256": sha256((project.work / chosen).read_bytes()),
        "reject_cutoff": choose_cutoff(everything.truth, given, project.settings.reject_target),
    }
    write_report(project.repo / CANDIDATES, frozen)


def passes(after: dict[str, Any], change: dict[str, Any]) -> dict[str, bool]:
    """The promotion rule in docs/PROTOCOL.md. Each argument has one entry for each gate."""
    old, new = change[GATE]["macro_f1"], change[NEW_GATE]["macro_f1"]
    return {
        "reject_sensitivity_on_both_gates": all(
            after[gate]["reject_sensitivity"]["value"] >= REJECT_FLOOR for gate in after
        ),
        "better_on_the_new_group": new["value"] >= MIN_GAIN_NEW and new["interval"][0] > 0,
        "not_worse_on_the_old_groups": old["value"] >= -MAX_DROP_OLD
        and old["interval"][0] > MAX_DROP_OLD_LOW,
    }


def ask(one: dict[str, Any], sets: Mapping[str, Photos], project: Project) -> dict[str, Answers]:
    """The answers of one frozen model on each set."""
    path = frozen_file(one, project)
    plan, _ = chosen_network(project)
    place = device()
    network = load_trained(path, place)
    return {
        name: Answers(
            photos.truth,
            photos.units,
            predict(network, photos, project.prepared, plan, place),
            one["reject_cutoff"],
        )
        for name, photos in sets.items()
    }


def about(found: dict[str, Answers], project: Project) -> dict[str, Any]:
    return {name: described(one, project) for name, one in found.items()}


def change(
    after: dict[str, Answers], before: dict[str, Answers], project: Project
) -> dict[str, Any]:
    """How far the scores moved on each set, with paired intervals."""
    samples, seed, result = project.settings.bootstrap_samples, project.settings.seed, {}
    for name, one in after.items():
        limits = paired_difference(one, before[name], samples, seed)
        now, then = score(one), score(before[name])
        result[name] = {
            key: {"value": now[key] - then[key], "interval": limits[key]} for key in limits
        }
    return result


def run_promotion(project: Project) -> None:
    """Score the live model and every frozen candidate on both gates. Once."""
    source = project.source()
    _check_approved(project)
    if (project.repo / RESULTS).exists():
        raise RuntimeError(f"the gates were already opened. See {RESULTS}.")
    frozen = json.loads((project.repo / CANDIDATES).read_text())
    kept = json.loads((project.repo / FROZEN).read_text())["models"]["network"]
    everyone = [kept, *frozen["candidates"], frozen["live_with_a_new_cutoff"]]
    for one in everyone:
        frozen_file(one, project)

    gates = {
        GATE: to_photos(load_gate(project.sets_file, project.labels)),
        NEW_GATE: to_photos(load_new_gate(project.sets_file, project.labels)),
    }

    live = ask(kept, gates, project)
    rows = []
    for one in frozen["candidates"]:
        found = ask(one, gates, project)
        after, moved = about(found, project), change(found, live, project)
        rule = passes(after, moved)
        rows.append({**one, "scores": after, "change": moved, "rule": rule})
        with recorded(project.work, f"promotion: {one['labels']} labels", source, one):
            for gate, scores in after.items():
                named = {f"{gate}_{key}": v["value"] for key, v in scores.items() if "value" in v}
                mlflow.log_metrics(named)
    winner = next((row for row in rows if all(row["rule"].values())), None)
    cheapest = ask(frozen["live_with_a_new_cutoff"], gates, project)
    write_report(
        project.repo / RESULTS,
        {
            "commit": source.commit,
            "frozen_sha256": sha256((project.repo / CANDIDATES).read_bytes()),
            "photos": {name: len(photos.ids) for name, photos in gates.items()},
            "patient_units": {name: len(np.unique(p.units)) for name, p in gates.items()},
            "promoted_labels": winner["labels"] if winner else None,
            "live": about(live, project),
            "candidates": rows,
            "live_with_a_new_cutoff": {
                **frozen["live_with_a_new_cutoff"],
                "scores": about(cheapest, project),
                "change": change(cheapest, live, project),
            },
        },
    )
    print(f"promoted: {winner['labels'] if winner else 'none'}")


def promoted(project: Project) -> dict[str, Any]:
    """The candidate that won in `run_promotion`."""
    results = json.loads((project.repo / RESULTS).read_text())
    labels = results["promoted_labels"]
    if labels is None:
        raise RuntimeError(f"nothing was promoted. See {RESULTS}.")
    row: dict[str, Any] = next(one for one in results["candidates"] if one["labels"] == labels)
    return row
