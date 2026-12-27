import io
import sys

import numpy as np
import pytest
import torch

from fundusq.deploy import compare, to_onnx
from fundusq.grader import OnnxModel
from fundusq.network import make_model, ready


def test_onnx_gives_the_same_answers() -> None:
    torch.manual_seed(2)
    network = make_model(None).eval()
    model = OnnxModel(to_onnx(network, 64), threads=1)
    photos = np.random.default_rng(1).integers(0, 256, (5, 64, 64, 3), np.uint8)
    given = np.concatenate([model.ask(photo) for photo in photos])
    red_first = torch.from_numpy(photos[..., ::-1].transpose(0, 3, 1, 2).copy())
    with torch.inference_mode():
        wanted = network(ready(red_first, torch.device("cpu"))).double().softmax(dim=1).numpy()
    assert np.abs(given - wanted).max() < 1e-5
    assert np.ptp(wanted, axis=0).max() > 1e-4  # the photos do not all look alike


def test_only_a_photo_on_the_line_may_change_its_grade() -> None:
    reference = np.array([[0.6, 0.1, 0.3], [0.2, 0.7, 0.1]])
    moved = reference + np.array([[0.00001, 0, -0.00001], [0, 0, 0]])
    found = compare(reference, moved, cutoff=0.3)
    assert (found.grades_that_differ, found.grades_that_differ_on_the_line) == (0, 1)
    assert found.passes
    far = np.array([[0.6, 0.1, 0.3], [0.2, 0.5, 0.3]])
    found = compare(reference, far, cutoff=0.3)
    assert found.grades_that_differ == 1
    assert not found.passes
    small = reference + np.array([[0, 0, 0], [0.0002, -0.0002, 0]])
    assert not compare(reference, small, cutoff=0.3).passes


def test_the_export_works_when_windows_output_goes_to_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exporter prints emoji, which stopped the first real run."""
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    assert to_onnx(make_model(None), 64)
