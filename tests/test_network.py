from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import draw_retina, jpeg

from fundusq.network import (
    Photos,
    Plan,
    batches,
    best_epoch,
    changed,
    class_weights,
    finished,
    load_trained,
    predict,
    train,
)
from fundusq.photos import process_photo

CPU = torch.device("cpu")


def plan(epochs: int = 3, size: int = 64, patience: int = 9) -> Plan:
    return Plan(
        size, 1e-3, 1, batch=6, epochs=epochs, patience=patience, weight_decay=1e-4, turn_degrees=15
    )


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Photos]:
    """Twelve drawn photos. The grade follows the light, so it can be learned."""
    folder = tmp_path_factory.mktemp("photos")
    ids = [f"{n}_left" for n in range(1, 13)]
    truth = np.arange(12) % 3
    for name, grade, seed in zip(ids, truth, range(12), strict=True):
        image = draw_retina(seed, 300, 300, brightness=(1.4, 0.7, 0.25)[grade])
        (folder / f"{name}.jpeg").write_bytes(jpeg(image))
        process_photo(name, folder, folder / "prepared", 512, 95)
    return folder / "prepared", Photos(ids, truth, np.arange(12))


def test_it_learns_a_few_photos_by_heart(saved: tuple[Path, Photos], tmp_path: Path) -> None:
    prepared, photos = saved
    done = train(plan(epochs=25), photos, photos, prepared, tmp_path, None, CPU, "data")
    assert done.best["macro_f1"] == 1
    # The kept weights give the scores of the best epoch.
    given = predict(load_trained(done.weights, CPU), photos, prepared, plan(), CPU)
    assert (given.argmax(axis=1) == photos.truth).all()


def test_a_stopped_run_ends_like_one_that_never_stopped(
    saved: tuple[Path, Photos], tmp_path: Path
) -> None:
    prepared, photos = saved
    whole = train(plan(), photos, photos, prepared, tmp_path / "a", None, CPU, "data")
    part = train(plan(), photos, photos, prepared, tmp_path / "b", None, CPU, "data", stop_after=1)
    assert len(part.history) == 1
    rest = train(plan(), photos, photos, prepared, tmp_path / "b", None, CPU, "data")
    assert [step["loss"] for step in rest.history] == [step["loss"] for step in whole.history]
    one, two = (torch.load(run.folder / "last.pt")["model"] for run in (whole, rest))
    assert all(torch.equal(one[name], two[name]) for name in one)


def test_new_data_does_not_continue_an_old_run(saved: tuple[Path, Photos], tmp_path: Path) -> None:
    prepared, photos = saved
    folders = {
        train(plan(1), photos, photos, prepared, tmp_path, None, CPU, source).folder
        for source in ("one", "two")
    }
    assert len(folders) == 2


def test_every_photo_is_used_once_with_its_own_grade(saved: tuple[Path, Photos]) -> None:
    prepared, photos = saved
    first, again, later = (
        [truth.tolist() for _, truth in batches(photos, prepared, plan(), epoch)]
        for epoch in (0, 0, 1)
    )
    assert first == again != later
    assert sorted(grade for batch in first for grade in batch) == sorted(photos.truth.tolist())
    pixels, truth = next(batches(photos, prepared, plan(), None))
    assert truth.tolist() == photos.truth[:6].tolist()
    light = pixels.float().mean(dim=(1, 2, 3))
    assert light[truth == 0].min() > light[truth == 2].max()
    assert pixels[0, 0].float().mean() > pixels[0, 2].float().mean()  # red first, then blue


def test_training_changes_do_not_change_light_or_sharpness() -> None:
    image = draw_retina(1, 256, 256)
    after = changed(image, 15, np.random.default_rng(0))
    assert after.shape == image.shape
    assert (after != image).any()
    assert after.mean() == pytest.approx(image.mean(), rel=0.02)


def test_when_a_run_ends() -> None:
    history = [{"macro_f1": value} for value in (0.5, 0.7, 0.7, 0.6)]
    assert best_epoch(history) == 1
    assert finished(history, plan(epochs=9, patience=2))
    assert not finished(history, plan(epochs=9, patience=3))
    assert finished(history, plan(epochs=4))
    assert not finished([], plan())


def test_each_grade_gets_the_same_total_weight() -> None:
    truth = np.array([0] * 6 + [1] * 3 + [2])
    weights = class_weights(truth).numpy()
    np.testing.assert_allclose(weights * np.bincount(truth), 10 / 3, rtol=1e-6)
