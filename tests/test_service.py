"""The service with a tiny random network, exported as the real one is."""

import functools
import json
import logging
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from conftest import draw_retina, jpeg, save_photo
from fastapi.testclient import TestClient

from fundusq import grader, photo_file
from fundusq.deploy import to_onnx
from fundusq.drift import SIGNALS, WINDOW
from fundusq.duplicates import read_prepared
from fundusq.files import sha256
from fundusq.grader import About, Grader, package
from fundusq.network import make_model
from fundusq.service import create_app


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(1)
    data = to_onnx(make_model(None), 64)
    path = tmp_path_factory.mktemp("model")
    package(path, data, About("7", "tiny", sha256(data), 0.5, 64, 512, 95, "abc123"))
    return path


@pytest.fixture(scope="module")
def client(folder: Path) -> Iterator[TestClient]:
    with TestClient(create_app(folder), raise_server_exceptions=False) as found:
        yield found


RETINA = jpeg(draw_retina(1))


def test_a_retina_gets_a_full_answer(client: TestClient) -> None:
    reply = client.post("/grade", files={"photo": ("a.jpg", RETINA)})
    assert reply.status_code == 200
    answer = reply.json()
    assert answer["grade"] in ("Good", "Usable", "Reject")
    assert sum(answer["probabilities"].values()) == pytest.approx(1)
    assert answer["model_version"] == "7"
    assert answer["request_id"] == reply.headers["X-Request-ID"]
    again = client.post("/grade", files={"photo": ("a.jpg", RETINA)}).json()
    assert again["probabilities"] == answer["probabilities"]
    assert again["request_id"] != answer["request_id"]


def test_health_names_the_version(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "model_version": "7"}


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"some text", 415),
        (b"", 415),
        (b"GIF89a" + b"0" * 100, 415),
        (RETINA[: len(RETINA) // 2], 422),
        (jpeg(np.full((600, 800, 3), 200, np.uint8)), 422),
        (jpeg(np.zeros((600, 800, 3), np.uint8)), 422),
        (b"\xff\xd8\xff" + b"0" * 20_100_000, 413),
    ],
)
def test_a_bad_file_gets_its_own_code(client: TestClient, data: bytes, status: int) -> None:
    reply = client.post("/grade", files={"photo": ("a.jpg", data)})
    assert reply.status_code == status
    assert reply.json()["request_id"] == reply.headers["X-Request-ID"]
    assert reply.json()["detail"]


def test_a_huge_photo_is_refused_before_it_is_opened(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grader, "MAX_PIXELS", 1000)
    monkeypatch.setattr(photo_file, "decode", lambda data: pytest.fail("opened"))
    assert client.post("/grade", files={"photo": ("a.jpg", RETINA)}).status_code == 413


def test_a_long_thin_picture_is_refused_before_it_is_padded(client: TestClient) -> None:
    """It is padded to a square, so its area alone does not limit the memory."""
    done, thin = cv2.imencode(".png", np.zeros((40, 1_000_000, 3), np.uint8))
    assert done
    files = {"photo": ("a.png", thin.tobytes())}
    assert client.post("/grade", files=files).status_code == 413


def test_a_request_must_state_its_length(client: TestClient) -> None:
    assert client.post("/grade", content=iter([b"part"])).status_code == 411


def test_a_fault_says_nothing_about_the_photo(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(self: Grader, data: bytes) -> None:
        raise ValueError("secret-name")

    monkeypatch.setattr(Grader, "grade", broken)
    with caplog.at_level(logging.INFO, "fundusq"):
        reply = client.post("/grade", files={"photo": ("a.jpg", RETINA)})
    assert reply.status_code == 500
    assert "secret-name" not in reply.text + caplog.text
    assert "ValueError" in caplog.text


def test_the_log_never_holds_the_file_name(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        reply = client.post("/grade?name=1234_left", files={"photo": ("1234_left.jpg", RETINA)})
        client.get("/1234_left")
    ours = [json.loads(line.message) for line in caplog.records if line.name == "fundusq"]
    assert ours[0]["request_id"] == reply.json()["request_id"]
    assert ours[0]["grade"] == reply.json()["grade"]
    assert set(ours[0]) == {
        "request_id",
        "path",
        "status",
        "grade",
        "milliseconds",
        "model_version",
        "signals",
    }
    assert "1234_left" not in json.dumps(ours)


def test_the_service_prepares_a_photo_as_training_does(folder: Path, tmp_path: Path) -> None:
    image = draw_retina(3, 1500, 1000)
    save_photo("1_left", image, tmp_path, tmp_path / "prepared")
    pixels = Grader(folder)._prepared(jpeg(image))
    assert np.array_equal(pixels, read_prepared(tmp_path / "prepared", "1_left"))


def test_a_changed_model_stops_the_start(folder: Path, tmp_path: Path) -> None:
    for name in ("model.json", "model.onnx"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    with (tmp_path / "model.onnx").open("ab") as file:
        file.write(b" ")
    with pytest.raises(ValueError, match="is not the file"):
        create_app(tmp_path)


def test_the_service_loads_no_training_package() -> None:
    """The Docker image does not have them."""
    code = "import sys, fundusq.service; print([m for m in "
    code += "('torch', 'mlflow', 'pandas', 'sklearn', 'onnx') if m in sys.modules])"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_the_metrics_show_drift_and_no_names(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The same photo is sent every time, so it is graded once.
    monkeypatch.setattr(Grader, "grade", functools.cache(Grader.grade))
    for name in ("model.json", "model.onnx"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    # Any change is over a limit of 0, and nothing is over a limit of 9.
    limits = {"psi": [0.0] * len(SIGNALS), "ks": [9.0] * (len(SIGNALS) - 1)}
    normal = np.random.default_rng(1).random((50, len(SIGNALS))).tolist()
    (tmp_path / "drift.json").write_text(json.dumps({"reference": normal, "thresholds": limits}))
    with TestClient(create_app(tmp_path)) as client:
        for number in range(WINDOW):
            if number == WINDOW - 1:
                assert 'fundusq_drift_alert{measure="psi"} 0.0' in client.get("/metrics").text
            client.post("/grade", files={"photo": ("1234_left.jpg", RETINA)})
        client.post("/grade", files={"photo": ("1234_left.jpg", b"text")})
        text = client.get("/metrics").text
    assert 'fundusq_drift_alert{measure="psi"} 1.0' in text
    assert 'fundusq_drift_alert{measure="ks"} 0.0' in text
    assert "fundusq_windows_judged_total 1.0" in text
    assert 'fundusq_requests_total{status="200"} 200.0' in text
    assert 'fundusq_requests_total{status="415"} 1.0' in text
    assert "1234_left" not in text


def test_the_service_starts_without_drift_limits(client: TestClient) -> None:
    assert "fundusq_watching 0.0" in client.get("/metrics").text
