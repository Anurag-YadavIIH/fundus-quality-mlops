"""One live stream through the running service: normal photos, then the new group.

    docker compose --profile monitoring up --wait --detach
    python scripts/live_drift.py EYEPACS_FOLDER

It shows that the parts work together. How often the alert is right was measured over
thousands of streams (reports/phase5_drift.json). One stream cannot show that.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from fundusq.client import send
from fundusq.files import write_report

SERVICE, PROMETHEUS = "http://127.0.0.1:8000", "http://127.0.0.1:9090"
STREAM = (("old_replay_check", 400), ("new_label_pool", 200))
STEP, SEED = 50, 1


def ask(query: str) -> list[dict[str, Any]]:
    url = f"{PROMETHEUS}/api/v1/query?" + urllib.parse.urlencode({"query": query})
    with urllib.request.urlopen(url) as reply:
        found: list[dict[str, Any]] = json.loads(reply.read())["data"]["result"]
    return found


def main() -> None:
    originals = Path(sys.argv[1])
    with Path("data/ids/sets.csv").open(encoding="utf-8") as file:
        rows = [(row["image_id"], row["set"]) for row in csv.DictReader(file)]
    pick, sent, refused, seen = random.Random(SEED), 0, 0, []
    for name, many in STREAM:
        for image_id in pick.sample([one for one, group in rows if group == name], many):
            answer = send(SERVICE, (originals / f"{image_id}.jpeg").read_bytes())
            sent, refused = sent + 1, refused + ("grade" not in answer)
            if sent % STEP == 0:
                time.sleep(11)  # two looks by Prometheus
                measures = ask("fundusq_drift_alert")
                over = ask("fundusq_drift > on(measure, signal) fundusq_drift_limit")
                seen.append(
                    {
                        "photos_sent": sent,
                        "from": name,
                        "alert": {r["metric"]["measure"]: r["value"][1] == "1" for r in measures},
                        "over_the_limit": sorted(
                            f"{r['metric']['measure']}: {r['metric']['signal']}" for r in over
                        ),
                    }
                )
                print(json.dumps(seen[-1]), flush=True)
    firing = ask('ALERTS{alertstate="firing"}')
    slow = ask("histogram_quantile(0.95, sum by (le) (rate(fundusq_seconds_bucket[5m])))")
    write_report(
        Path("reports/phase5_live.json"),
        {
            "stream": dict(STREAM),
            "seed": SEED,
            "photos_refused": refused,
            "every_50_photos": seen,
            "prometheus_alerts_at_the_end": sorted(r["metric"]["alertname"] for r in firing),
            "p95_seconds_at_the_end": round(float(slow[0]["value"][1]), 3),
        },
    )


if __name__ == "__main__":
    main()
