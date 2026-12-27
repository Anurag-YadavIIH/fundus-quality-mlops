"""Decide whether a model may be released. No photo, model or AWS account is needed.

    python -m fundusq.release releases/live.json

The file names one registered model. The reports in this repository must show that this
exact model passed the rules in docs/PROTOCOL.md. Anything else is blocked.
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


def why_blocked(release: dict[str, Any], repo: Path) -> list[str]:
    """Every reason not to release. An empty list means that it may go."""

    def read(name: str) -> dict[str, Any]:
        path = repo / name
        found: dict[str, Any] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )
        return found

    reasons = []
    service = read(f"reports/service_v{release['model_version']}.json")
    if service.get("model", {}).get("sha256") != release["model_sha256"]:
        reasons.append("no service check for this model file")
    elif not service["service_against_pytorch"]["passes"]:
        reasons.append("the service does not agree with the original model")
    if service.get("weights_sha256") != release["weights_sha256"]:
        reasons.append("the service check was made with other weights")
    sensitivity = _approved_sensitivity(release["weights_sha256"], read, repo)
    if sensitivity is None:
        reasons.append("no gate result approves these weights")
    elif sensitivity < REJECT_FLOOR:
        reasons.append(f"Reject sensitivity is {sensitivity:.3f}, under {REJECT_FLOOR}")
    return reasons


def _approved_sensitivity(weights: str, read: Any, repo: Path) -> float | None:
    """The lowest Reject sensitivity on any gate, if these weights won one."""
    for row in read(PHASE6).get("candidates", []):
        if row["sha256"] == weights and all(row["rule"].values()):
            gates = row["scores"].values()
            return min(float(gate["reject_sensitivity"]["value"]) for gate in gates)
    results = read(PHASE2)
    name = results.get("ships")
    if name in (None, "none") or results["frozen_sha256"] != sha256((repo / FROZEN).read_bytes()):
        return None
    if read(FROZEN)["models"][name]["sha256"] != weights:
        return None
    return float(results[name]["reject_sensitivity"]["value"])


def main() -> None:
    release = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    reasons = why_blocked(release, Path.cwd())
    for reason in reasons:
        print(f"BLOCKED: {reason}")
    if reasons:
        sys.exit(1)
    print(f"model version {release['model_version']} may be released")


if __name__ == "__main__":
    main()
