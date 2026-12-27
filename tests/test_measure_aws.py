import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parents[1] / "scripts"))
from measure_aws import read_line, usd_for_1000

WARM = (
    "REPORT RequestId: 1\tDuration: 640.51 ms\tBilled Duration: 641 ms\t"
    "Memory Size: 2048 MB\tMax Memory Used: 512 MB\t\n"
)


def test_a_log_line_is_read_with_and_without_a_cold_start() -> None:
    assert read_line(WARM) == {"billed": 641, "size": 2048, "used": 512, "start": None}
    cold = WARM.rstrip() + "\tInit Duration: 5012.3 ms\t\n"
    assert read_line(cold)["start"] == 5012.3
    with pytest.raises(ValueError, match="not a REPORT line"):
        read_line("START RequestId: 1")


def test_the_cost_of_1000_photos() -> None:
    # One second at 2 GB: 2,000 GB-seconds, plus 1,000 requests.
    assert usd_for_1000(1000, 2048) == pytest.approx(0.0333334 + 0.0002)
