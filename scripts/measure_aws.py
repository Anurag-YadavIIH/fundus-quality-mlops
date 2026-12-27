"""Time the live service on AWS with drawn photos, and work out the cost of 1,000 photos.

    python scripts/measure_aws.py

It needs the keys of a short AWS sign-in in the environment. No real photo is sent.
The times inside AWS and the memory come from the log that Lambda writes for each call.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.append("tests")
from conftest import draw_retina, jpeg
from release import NAME, REGION, ask, aws

from fundusq.files import write_report

PHOTOS, DAY_MS = 60, 24 * 3600 * 1000
# Mumbai, x86, without tax. Read on 2026-12-27, see docs/PHASE_4_PLAN.md.
USD_FOR_A_GB_SECOND, USD_FOR_A_REQUEST = 0.0000166667, 0.20 / 1_000_000
LINE = re.compile(
    r"Billed Duration: (?P<billed>\d+) ms\s+Memory Size: (?P<size>\d+) MB\s+"
    r"Max Memory Used: (?P<used>\d+) MB(\s+Init Duration: (?P<start>[\d.]+) ms)?"
)


def read_line(message: str) -> dict[str, float | None]:
    """The numbers in one REPORT line of Lambda."""
    found = LINE.search(message)
    if not found:
        raise ValueError(f"not a REPORT line: {message[:80]}")
    return {name: float(v) if v else None for name, v in found.groupdict().items()}


def usd_for_1000(billed_ms: float, memory_mb: float) -> float:
    gb_seconds = billed_ms / 1000 * memory_mb / 1024
    return 1000 * (gb_seconds * USD_FOR_A_GB_SECOND + USD_FOR_A_REQUEST)


def _log_lines(since_ms: int) -> list[str]:
    command = ["aws", "logs", "filter-log-events", "--region", REGION, "--output", "json"]
    command += ["--log-group-name", f"/aws/lambda/{NAME}", "--start-time", str(since_ms)]
    command += ["--filter-pattern", '"REPORT RequestId"', "--query", "events[].message"]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    lines: list[str] = json.loads(done.stdout)
    return lines


def main() -> None:
    url = aws("get-function-url-config", "--function-name", NAME, "--qualifier", "live")
    url = url["FunctionUrl"]
    version = ask(url, "/health")[1]["model_version"]
    began, seconds = int(time.time() * 1000), []
    for seed in range(PHOTOS):
        photo = jpeg(draw_retina(seed, 2400, 1600))
        start = time.perf_counter()
        code, answer = ask(url, "/grade", photo)
        seconds.append(time.perf_counter() - start)
        if code != 200:
            raise RuntimeError(f"photo {seed}: {code} {answer}")
    lines: list[str] = []
    for _ in range(12):  # the log arrives a little later
        lines = _log_lines(began)
        if len(lines) >= PHOTOS:
            break
        time.sleep(5)
    calls = [read_line(line) for line in lines]
    billed = np.array([call["billed"] for call in calls], float)
    size = float(calls[0]["size"] or 0)
    past = [read_line(line) for line in _log_lines(began - DAY_MS)]
    starts = [call["start"] for call in past if call["start"]]
    report: dict[str, Any] = {
        "model_version": version,
        "photos": f"{PHOTOS} drawn retinas of 2400 by 1600, one at a time",
        "log_lines": len(calls),
        "billed_ms": {"p50": float(np.median(billed)), "p95": float(np.quantile(billed, 0.95))},
        "seen_from_the_laptop_ms": {
            "p50": round(float(np.median(seconds)) * 1000),
            "p95": round(float(np.quantile(seconds, 0.95)) * 1000),
        },
        "cold_starts_of_the_last_day_ms": starts,
        "memory_mb": {"given": size, "most_used": max(call["used"] or 0 for call in calls)},
        "usd_for_1000_photos_without_free_use": round(usd_for_1000(float(billed.mean()), size), 4),
    }
    write_report(Path("reports/phase7_aws.json"), report)


if __name__ == "__main__":
    main()
