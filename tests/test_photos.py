from pathlib import Path

import pandas as pd
import pytest
from conftest import draw_retina, jpeg

from fundusq import photos
from fundusq.files import sha256
from fundusq.photo_file import JPEG_END
from fundusq.photos import process_all, process_photo


def test_records_original_size_and_hash(tmp_path: Path) -> None:
    data = jpeg(draw_retina(1, 1200, 900))
    (tmp_path / "1_left.jpeg").write_bytes(data)
    record = process_photo("1_left", tmp_path, tmp_path / "out", 512, 95)
    assert (record.status, record.width, record.height) == ("ok", 1200, 900)
    assert record.sha256 == sha256(data)
    assert (tmp_path / "1_left.jpeg").read_bytes() == data
    assert (tmp_path / "out" / "1_left.jpg").exists()


def test_bad_files_get_a_status(tmp_path: Path) -> None:
    whole = jpeg(draw_retina(1))
    (tmp_path / "2_left.jpeg").write_bytes(whole[: len(whole) // 2])
    (tmp_path / "3_left.jpeg").write_bytes(b"not a photo" + JPEG_END)
    found = [
        process_photo(name, tmp_path, tmp_path / "out", 512, 95).status
        for name in ("1_left", "2_left", "3_left")
    ]
    assert found == ["missing", "truncated", "unreadable"]


def test_stopped_run_continues_from_saved_parts(tmp_path: Path) -> None:
    originals = tmp_path / "originals"
    originals.mkdir()
    ids = [f"{number}_left" for number in range(1, 5)]
    for number, name in enumerate(ids):
        (originals / f"{name}.jpeg").write_bytes(jpeg(draw_retina(number, 600, 450)))
    first = process_all(ids, originals, tmp_path, 128, 95, workers=1, part_size=2)
    parts = sorted((tmp_path / "parts").rglob("*.json"))
    assert len(parts) == 2
    # Lose the second part, and remove a photo that only the first part needs.
    parts[1].unlink()
    (originals / "1_left.jpeg").unlink()
    second = process_all(ids, originals, tmp_path, 128, 95, workers=1, part_size=2)
    pd.testing.assert_frame_equal(first, second)


def test_wrong_folder_stops_at_once(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="photo folder not found"):
        process_all(["1_left"], tmp_path / "nowhere", tmp_path, 128, 95, workers=1)


def test_a_repaired_photo_is_read_on_the_next_run(tmp_path: Path) -> None:
    first = process_all(["1_left"], tmp_path, tmp_path / "work", 128, 95, workers=1)
    assert first["status"].tolist() == ["missing"]
    (tmp_path / "1_left.jpeg").write_bytes(jpeg(draw_retina(1, 600, 450)))
    second = process_all(["1_left"], tmp_path, tmp_path / "work", 128, 95, workers=1)
    assert second["status"].tolist() == ["ok"]


def test_each_setting_has_its_own_prepared_folder(tmp_path: Path) -> None:
    folders = {photos.prepared_folder(tmp_path, size, 95) for size in (128, 256)}
    assert len(folders) == 2
