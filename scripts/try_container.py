"""Build the image, start it with a tiny random model, and send it drawn photos.

CI runs this. It needs Docker, and port 8000 free. No real photo or model is used.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from fundusq.client import send
from fundusq.deploy import container_facts, to_onnx
from fundusq.files import sha256
from fundusq.grader import About, package
from fundusq.network import make_model

sys.path.append("tests")
from conftest import draw_retina, jpeg

URL, NAME = "http://127.0.0.1:8000", "fundusq"


def main() -> None:
    torch.manual_seed(1)
    data = to_onnx(make_model(None), 64)
    with tempfile.TemporaryDirectory() as folder:
        package(Path(folder), data, About("test", "tiny", sha256(data), 0.5, 64, 512, 95, "none"))
        Path(folder).chmod(0o755)  # the service does not run as this user
        env = {**os.environ, "FUNDUSQ_SERVED": Path(folder).as_posix()}
        compose = ["docker", "compose"]
        try:
            subprocess.run([*compose, "up", "--build", "--wait", "--detach"], env=env, check=True)
            check()
        finally:
            subprocess.run([*compose, "logs", "--tail", "20"], env=env, check=False)
            subprocess.run([*compose, "down"], env=env, check=True)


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
