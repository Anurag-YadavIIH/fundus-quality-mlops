"""Build the image, start it with a random model, and send it drawn photos.

    python scripts/try_container.py                      the test that CI runs
    python scripts/try_container.py --measure out.json   also time it, as docs/PHASE_3_PLAN.md says

It needs Docker, and port 8000 free. No real photo or model is used. The random network is
the same size as the real one, so it needs the same time and memory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from fundusq.deploy import (
    TARGET_MEMORY_MB,
    TARGET_P95_MS,
    TIMED,
    WARM_UP,
    container_facts,
    latency,
    send,
    to_onnx,
)
from fundusq.drift import SIGNALS
from fundusq.files import sha256
from fundusq.grader import DRIFT, About, package
from fundusq.network import make_model

sys.path.append("tests")
from conftest import draw_retina, jpeg

URL, NAME = "http://127.0.0.1:8000", "fundusq"
# The median and the largest photo in the open old sets are 10.1 and 17.9 megapixels.
# Every fourth photo is a largest one.
SIZES = [(3888, 2592)] * 3 + [(5184, 3456)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", type=Path)
    out = parser.parse_args().measure
    torch.manual_seed(1)
    data = to_onnx(make_model(None), 384)
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        about = About("test", "random", sha256(data), 0.5, 384, 512, 95, "none")
        package(folder, data, about)
        # As many reference photos as the real service has, for the same work.
        normal = np.random.default_rng(1).random((971, len(SIGNALS))).tolist()
        limits = {"psi": [1.0] * len(SIGNALS), "ks": [1.0] * (len(SIGNALS) - 1)}
        (folder / DRIFT).write_text(json.dumps({"reference": normal, "thresholds": limits}))
        folder.chmod(0o755)  # the service does not run as this user
        env = {**os.environ, "FUNDUSQ_SERVED": folder.as_posix()}
        compose = ["docker", "compose"]
        try:
            subprocess.run([*compose, "up", "--build", "--wait", "--detach"], env=env, check=True)
            check()
            if out:
                measure(out)
        finally:
            subprocess.run([*compose, "logs", "--tail", "20"], env=env, check=False)
            subprocess.run([*compose, "down"], env=env, check=True)


def measure(out: Path) -> None:
    photos = [jpeg(draw_retina(n, *size)) for n, size in enumerate(SIZES)]
    milliseconds = []
    for number in range(WARM_UP + TIMED):
        start = time.perf_counter()
        answer = send(URL, photos[number % len(photos)])
        milliseconds.append((time.perf_counter() - start) * 1000)
        assert "grade" in answer, answer
    speed, facts = latency(milliseconds), container_facts(NAME)
    result = {
        "photos": "drawn",
        "photo_sizes": SIZES,
        "photo_megabytes": [round(len(photo) / 1e6, 2) for photo in photos],
        "model": "random, same size as the real one",
        "commit": os.environ.get("GITHUB_SHA"),
        "computer": os.environ.get("RUNNER_NAME", "unknown"),
        **speed,
        "meets_time_target": speed["p95_ms"] <= TARGET_P95_MS,
        **facts,
        "meets_memory_target": facts["peak_memory_mb"] <= TARGET_MEMORY_MB,
    }
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def check() -> None:
    answer = send(URL, jpeg(draw_retina(1, 3000, 2000)))
    assert answer["model_version"] == "test", answer
    assert abs(sum(answer["probabilities"].values()) - 1) < 1e-5, answer
    refused = send(URL, jpeg(np.full((600, 800, 3), 200, np.uint8)))
    assert "retina" in refused["detail"], refused

    def inside(*command: str) -> str:
        done = subprocess.run(
            ["docker", "exec", NAME, *command], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    assert inside("id", "-u") != "0", "the service runs as root"
    names = "('torch', 'mlflow', 'pandas', 'sklearn', 'onnx')"
    code = f"import importlib.util as u; print([n for n in {names} if u.find_spec(n)])"
    assert inside("python", "-c", code) == "[]", "a training package is in the image"
    # A model in the image would be shared with everyone who gets the image.
    assert inside("find", "/app", "-name", "*.onnx", "-size", "+1M") == ""
    print("the container works:", container_facts(NAME))


if __name__ == "__main__":
    main()
