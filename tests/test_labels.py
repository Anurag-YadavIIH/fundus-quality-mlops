from pathlib import Path

import pytest

from fundusq.config import LabelSource
from fundusq.files import sha256
from fundusq.labels import fetch_labels, parse_labels, read_labels

HEADER = ",image,quality,DR_grade\n"


def test_reads_patient_eye_and_grade() -> None:
    table = parse_labels((HEADER + "0,10_right.jpeg,2,0\n1,9_left.jpeg,0,0\n").encode())
    assert table["image_id"].tolist() == ["9_left", "10_right"]
    assert table["patient_id"].tolist() == [9, 10]
    assert table["eye"].tolist() == ["left", "right"]
    assert table["grade"].tolist() == ["Good", "Reject"]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("0,ten_left.jpeg,0,0\n", "unknown form"),
        ("0,10_left.png,0,0\n", "unknown form"),
        ("0,10_left.jpeg,3,0\n", "unknown grades"),
        ("0,10_left.jpeg,0,0\n1,10_left.jpeg,1,0\n", "labelled twice"),
    ],
)
def test_bad_labels_stop_the_run(rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_labels((HEADER + rows).encode())


def test_changed_file_or_wrong_count_stops_the_run(tmp_path: Path) -> None:
    data = (HEADER + "0,10_left.jpeg,0,0\n").encode()
    path = tmp_path / "labels.csv"
    path.write_bytes(data)
    good = LabelSource("", "labels.csv", sha256(data), 1)
    assert len(read_labels(path, good)) == 1
    with pytest.raises(ValueError, match="has changed"):
        read_labels(path, LabelSource("", "labels.csv", "0" * 64, 1))
    with pytest.raises(ValueError, match="expected 2 labels"):
        read_labels(path, LabelSource("", "labels.csv", sha256(data), 2))


def test_download_is_kept_only_when_the_hash_is_right(tmp_path: Path) -> None:
    remote, local = tmp_path / "remote", tmp_path / "local"
    remote.mkdir()
    (remote / "labels.csv").write_bytes(b"data")
    url = remote.as_uri() + "/"
    with pytest.raises(ValueError, match="has changed"):
        fetch_labels(LabelSource(url, "labels.csv", "0" * 64, 1), local)
    assert not (local / "labels.csv").exists()
    path = fetch_labels(LabelSource(url, "labels.csv", sha256(b"data"), 1), local)
    assert path.read_bytes() == b"data"
