"""The phase 3 steps: turn the network into one ONNX file and register it, then check the
running service against the original network, on old_validation only."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import onnx
import pandas as pd
import torch
from torch import Tensor, nn

from fundusq.config import Config
from fundusq.duplicates import read_prepared
from fundusq.files import sha256, write_csv, write_report
from fundusq.gate import FROZEN, RESULTS, check_frozen, load_models
from fundusq.grader import MODEL, About, OnnxModel, package
from fundusq.grades import GRADES, REJECT, Numbers, called
from fundusq.network import Plan, load_trained, predict, ready
from fundusq.phase2 import CHOSEN_NETWORK, Project
from fundusq.tracking import recorded

REGISTERED, LIVE = "fundus-quality", "production"
# From docs/PHASE_3_PLAN.md, approved before any of this was run.
TOLERANCE = 1e-4
WARM_UP, TIMED = 20, 500
TARGET_P95_MS, TARGET_MEMORY_MB = 1000, 1000


class Served(nn.Module):
    """The network with its colour scaling and softmax, so the service needs neither."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, photo: Tensor) -> Tensor:
        """`photo` is what OpenCV gives: whole numbers, blue first, colour last."""
        pixels = photo.flip(-1).permute(0, 3, 1, 2)
        found: Tensor = self.network(ready(pixels, photo.device))
        return found.softmax(dim=1)


def to_onnx(network: nn.Module, size: int) -> bytes:
    example = torch.zeros((1, size, size, 3), dtype=torch.uint8)
    program = torch.onnx.export(
        Served(network).eval(),
        (example,),
        input_names=["photo"],
        output_names=["probabilities"],
        dynamo=True,
        verbose=False,
    )
    assert program is not None
    data: bytes = program.model_proto.SerializeToString()
    onnx.checker.check_model(data)
    return data


@dataclass(frozen=True)
class Agreement:
    photos: int
    largest_difference: float
    grades_that_differ: int
    grades_that_differ_on_the_line: int  # allowed, see docs/PHASE_3_PLAN.md

    @property
    def passes(self) -> bool:
        return self.largest_difference <= TOLERANCE and self.grades_that_differ == 0


def compare(reference: Numbers, given: Numbers, cutoff: float) -> Agreement:
    """The cut-off is one photo's own Reject probability, so rounding can move that photo."""
    differs = called(reference, cutoff) != called(given, cutoff)
    on_the_line = np.abs(reference[:, REJECT] - cutoff) <= TOLERANCE
    return Agreement(
        photos=len(reference),
        largest_difference=float(np.abs(reference - given).max()),
        grades_that_differ=int((differs & ~on_the_line).sum()),
        grades_that_differ_on_the_line=int((differs & on_the_line).sum()),
    )


def run_register(project: Project, config: Config) -> None:
    """Export the model that ships, check it, and add it to the registry without an alias."""
    source = project.source()
    results = json.loads((project.repo / RESULTS).read_text())
    frozen_file = (project.repo / FROZEN).read_bytes()
    if results["frozen_sha256"] != sha256(frozen_file):
        raise RuntimeError(f"{FROZEN} is not the file that the gate used")
    if results["ships"] != "network":
        raise NotImplementedError(f"only the network can be served, not: {results['ships']}")
    frozen = json.loads(frozen_file)
    check_frozen(frozen, load_models(project), project)
    kept = frozen["models"]["network"]

    plan = Plan(**json.loads((project.work / CHOSEN_NETWORK).read_text())["plan"])
    cpu = torch.device("cpu")
    network = load_trained(project.work / kept["file"], cpu)
    data = to_onnx(network, plan.size)
    reference = predict(network, project.choosing, project.prepared, plan, cpu)
    model = OnnxModel(data, threads=4)
    given = np.concatenate(
        [model.ask(read_prepared(project.prepared, name)) for name in project.choosing.ids]
    )
    found = compare(reference, given, kept["reject_cutoff"])
    print(f"ONNX against PyTorch: {found}")
    if not found.passes:
        raise RuntimeError("the ONNX model does not agree with the original. Not registered.")

    about = {
        "kind": kept["kind"],
        "sha256": sha256(data),
        "reject_cutoff": kept["reject_cutoff"],
        "size": plan.size,
        "prepared_size": config.image_size,
        "jpeg_quality": config.jpeg_quality,
        "commit": source.commit,
    }
    with recorded(project.work, "register: network", source, about):
        saved = mlflow.onnx.log_model(
            onnx.load_from_string(data),
            name="model",
            registered_model_name=REGISTERED,
            # Named here, or MLflow copies uv.lock, which may have changed since the commit.
            pip_requirements=[
                f"{name}=={metadata.version(name)}" for name in ("numpy", "onnxruntime")
            ],
        )
        version = str(saved.registered_model_version)
        folder = project.work / "served" / version
        package(folder, data, About(version=version, **about))
        mlflow.log_artifacts(str(folder), "served")
        mlflow.log_metric("largest_difference", found.largest_difference)
    client = mlflow.MlflowClient()
    tags = {**about, "weights_sha256": kept["sha256"], "onnx_check": json.dumps(asdict(found))}
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED, version, key, str(value))
    table = pd.DataFrame(reference, columns=GRADES)
    table.insert(0, "image_id", project.choosing.ids)
    write_csv(_reference_file(project, version), table)
    print(f"registered version {version}, not live yet. The service reads {folder}")


def run_check(project: Project, originals: Path, url: str, container: str) -> None:
    """Send every old_validation original to the running service, one at a time."""
    source = project.source()
    version = json.loads(urllib.request.urlopen(f"{url}/health").read())["model_version"]
    folder = project.work / "served" / version
    about = About(**json.loads((folder / "model.json").read_text(encoding="utf-8")))
    reference = pd.read_csv(_reference_file(project, version))
    if reference["image_id"].tolist() != project.choosing.ids:
        raise RuntimeError("the reference was made from other photos. Register again.")

    answers, milliseconds = [], []
    for name in reference["image_id"]:
        photo = (originals / f"{name}.jpeg").read_bytes()
        start = time.perf_counter()
        answers.append(send(url, photo))
        milliseconds.append((time.perf_counter() - start) * 1000)
    graded = np.array(["grade" in answer for answer in answers])
    given = np.array([[a["probabilities"][g] for g in GRADES] for a in answers if "grade" in a])
    found = compare(reference[GRADES].to_numpy()[graded], given, about.reject_cutoff)
    own_grades = [GRADES[code] for code in called(given, about.reject_cutoff)]
    if own_grades != [a["grade"] for a in answers if "grade" in a]:
        raise RuntimeError("the service gives grades that do not follow from its probabilities")
    timed = milliseconds[WARM_UP : WARM_UP + TIMED]
    p95, memory = float(np.quantile(timed, 0.95)), container_facts(container)
    mlflow.set_tracking_uri(f"sqlite:///{(project.work / 'mlflow.db').as_posix()}")
    registry = mlflow.MlflowClient()
    tags = registry.get_model_version(REGISTERED, version).tags
    write_report(
        project.repo / f"reports/service_v{version}.json",
        {
            "set": "old_validation",
            "model_version": version,
            "model": asdict(about),
            "weights_sha256": tags["weights_sha256"],
            "check_commit": source.commit,
            "onnx_file_sha256": sha256((folder / MODEL).read_bytes()),
            "service_against_pytorch": {**asdict(found), "passes": found.passes},
            "photos_refused": int((~graded).sum()),
            "requests_timed": len(timed),
            "latency_ms": {
                "p50": round(float(np.median(timed)), 1),
                "p95": round(p95, 1),
                "slowest": round(max(timed), 1),
                "meets_target": p95 <= TARGET_P95_MS,
            },
            "container": {
                **memory,
                "meets_target": memory["peak_memory_mb"] <= TARGET_MEMORY_MB,
            },
        },
    )
    if not found.passes:
        raise RuntimeError(f"the service does not agree. Version {version} does not go live.")
    registry.set_registered_model_alias(REGISTERED, LIVE, version)
    print(f"version {version} now has the alias {LIVE}")


def send(url: str, photo: bytes) -> dict[str, Any]:
    """One photo as a web form would send it. The name of the original is never sent."""
    edge = uuid.uuid4().hex
    head = (
        f"--{edge}\r\n"
        'Content-Disposition: form-data; name="photo"; filename="photo.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    )
    body = head.encode() + photo + f"\r\n--{edge}--\r\n".encode()
    kind = {"Content-Type": f"multipart/form-data; boundary={edge}"}
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{url}/grade", body, kind)) as reply:
            answer: dict[str, Any] = json.loads(reply.read())
    except urllib.error.HTTPError as error:
        if error.code != 422:  # refused photos are counted. Anything else is a fault.
            raise
        answer = json.loads(error.read())
    return answer


def container_facts(name: str) -> dict[str, Any]:
    """The image, the limits and the highest memory use since the container started."""

    def docker(*args: str) -> str:
        done = subprocess.run(["docker", *args], capture_output=True, text=True, check=True)
        return done.stdout.strip()

    image, cpus, limit = docker(
        "inspect", "-f", "{{.Image}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}", name
    ).split()
    peak = int(docker("exec", name, "cat", "/sys/fs/cgroup/memory.peak"))
    return {
        "image": image,
        "cpus": int(cpus) / 1e9,
        "memory_limit_mb": round(int(limit) / 1e6),
        "peak_memory_mb": round(peak / 1e6),
    }


def _reference_file(project: Project, version: str) -> Path:
    return project.work / "served_reference" / f"{version}.csv"
