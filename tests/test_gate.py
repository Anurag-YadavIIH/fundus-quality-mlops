import pytest

from fundusq.gate import choose_model


def scores(macro_f1: float, sensitivity: float) -> dict[str, float]:
    return {"macro_f1": macro_f1, "reject_sensitivity": sensitivity}


@pytest.mark.parametrize(
    ("simple", "network", "low", "ships"),
    [
        (scores(0.80, 0.90), scores(0.85, 0.90), 0.01, "network"),
        (scores(0.80, 0.90), scores(0.85, 0.90), -0.01, "simple"),  # may be chance
        (scores(0.80, 0.90), scores(0.81, 0.90), 0.005, "simple"),  # too small a gain
        (scores(0.80, 0.90), scores(0.90, 0.84), 0.05, "simple"),  # misses Reject photos
        (scores(0.80, 0.84), scores(0.79, 0.86), -0.05, "network"),  # the only one that passes
        (scores(0.80, 0.84), scores(0.90, 0.84), 0.05, "none"),
    ],
)
def test_the_written_rule(
    simple: dict[str, float], network: dict[str, float], low: float, ships: str
) -> None:
    assert choose_model(simple, network, low) == ships
