"""Decide whether a model may be released. No photo, model or AWS account is needed.

    python -m fundusq.release releases/live.json [DOWNLOADED_MODEL_FOLDER]

The file names one registered model. The reports in this repository must show that this
exact model passed the rules in docs/PROTOCOL.md. Anything else is blocked. With a folder,
its files must also be the approved ones.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fundusq.files import sha256
from fundusq.grades import REJECT_FLOOR

PHASE2, FROZEN = "reports/phase2_results.json", "reports/phase2_frozen.json"
PHASE6 = "reports/phase6_results.json"


def _read(path: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return found


def _service_check(release: dict[str, Any], repo: Path) -> dict[str, Any]:
    return _read(repo / f"reports/service_v{release['model_version']}.json")


def why_blocked(release: dict[str, Any], repo: Path) -> list[str]:
    """Every reason not to release. An empty list means that it may go."""
    reasons = []
    service = _service_check(release, repo)
    if service.get("model", {}).get("sha256") != release["model_sha256"]:
        reasons.append("no service check for this model file")
    elif not service["service_against_pytorch"]["passes"]:
        reasons.append("the service does not agree with the original model")
    if service.get("weights_sha256") != release["weights_sha256"]:
        reasons.append("the service check was made with other weights")
    approved = _approved(release["weights_sha256"], repo)
    if approved is None:
        reasons.append("no gate result approves these weights")
        return reasons
    sensitivity, cutoff = approved
    if sensitivity < REJECT_FLOOR:
        reasons.append(f"Reject sensitivity is {sensitivity:.3f}, under {REJECT_FLOOR}")
    if service and service["model"]["reject_cutoff"] != cutoff:
        reasons.append("the cut-off is not the approved one")
    return reasons


def wrong_files(release: dict[str, Any], folder: Path, repo: Path) -> list[str]:
    """Compare the files that will be released with the ones that were checked."""
    right = {
        "model.onnx": sha256((folder / "model.onnx").read_bytes()) == release["model_sha256"],
        "model.json": _read(folder / "model.json") == _service_check(release, repo).get("model"),
        "drift.json": sha256((folder / "drift.json").read_bytes()) == release["drift_sha256"],
    }
    return [f"{name} is not the approved file" for name, same in right.items() if not same]


def _approved(weights: str, repo: Path) -> tuple[float, float] | None:
    """The lowest Reject sensitivity on any gate and the cut-off, if these weights won one."""
    promotion = _read(repo / PHASE6)
    for row in promotion.get("candidates", []):
        won = row["labels"] == promotion["promoted_labels"] and all(row["rule"].values())
        if won and row["sha256"] == weights:
            gates = row["scores"].values()
            lowest = min(float(gate["reject_sensitivity"]["value"]) for gate in gates)
            return lowest, row["reject_cutoff"]
    results = _read(repo / PHASE2)
    name = results.get("ships")
    if name in (None, "none") or results["frozen_sha256"] != sha256((repo / FROZEN).read_bytes()):
        return None
    model = _read(repo / FROZEN)["models"][name]
    if model["sha256"] != weights:
        return None
    return float(results[name]["reject_sensitivity"]["value"]), model["reject_cutoff"]


def main() -> None:
    release, repo = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path.cwd()
    reasons = why_blocked(release, repo)
    if len(sys.argv) > 2:
        reasons += wrong_files(release, Path(sys.argv[2]), repo)
    for reason in reasons:
        print(f"BLOCKED: {reason}")
    if reasons:
        sys.exit(1)
    print(f"model version {release['model_version']} may be released")


if __name__ == "__main__":
    main()
