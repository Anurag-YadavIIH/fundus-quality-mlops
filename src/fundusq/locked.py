"""Phase 7: score the last two live models on the locked test, once.
The rules are in docs/PHASE_7_PLAN.md."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fundusq import retrain
from fundusq.files import sha256, write_report
from fundusq.gate import FROZEN, frozen_file
from fundusq.open_sets import load_locked
from fundusq.phase2 import Project, to_photos

RESULTS = Path("reports/phase7_locked_test.json")


def run_locked(project: Project, approved_by: str) -> None:
    """Version 2 and the promoted model, both as they were frozen."""
    source = project.source()
    if not approved_by.strip():
        raise PermissionError("the locked test needs the name of the person who said yes")
    if (project.repo / RESULTS).exists():
        raise RuntimeError(f"the locked test was already opened. See {RESULTS}.")
    before = json.loads((project.repo / FROZEN).read_text())["models"]["network"]
    after = retrain.promoted(project)

    # A changed model must stop the step before the sets are opened.
    for one in (before, after):
        frozen_file(one, project)
    sets = {
        name: to_photos(rows)
        for name, rows in load_locked(project.sets_file, project.labels).items()
    }
    old, new = (retrain.ask(one, sets, project) for one in (before, after))
    write_report(
        project.repo / RESULTS,
        {
            "commit": source.commit,
            "approved_by": approved_by,
            "promotion_sha256": sha256((project.repo / retrain.RESULTS).read_bytes()),
            "photos": {name: len(photos.ids) for name, photos in sets.items()},
            "patient_units": {name: len(np.unique(p.units)) for name, p in sets.items()},
            "before": {"sha256": before["sha256"], "scores": retrain.about(old, project)},
            "after": {"sha256": after["sha256"], "scores": retrain.about(new, project)},
            "change": retrain.change(new, old, project),
        },
    )
    print(f"wrote {RESULTS}")
