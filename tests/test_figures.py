"""The charts in the README must match the reports and the rules in the code."""

import sys
from pathlib import Path

import pytest

from fundusq import replay, retrain

sys.path.append(str(Path(__file__).parents[1] / "scripts"))
import draw_figures


@pytest.mark.parametrize("name", draw_figures.charts())
def test_each_chart_is_the_one_drawn_from_the_reports(name: str) -> None:
    drawn = draw_figures.charts()[name]
    kept = (draw_figures.FIGURES / name).read_text(encoding="utf-8")
    assert drawn == kept, "run python scripts/draw_figures.py"


def test_the_limits_in_the_charts_are_the_real_ones() -> None:
    assert draw_figures.ACCEPTED == replay.ACCEPTED
    assert draw_figures.MIN_GAIN_NEW == retrain.MIN_GAIN_NEW
