import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parents[1] / "scripts"))
from teardown import LEFT, leftovers


def test_nothing_left() -> None:
    assert leftovers(lambda *question: "[]") == {}
    assert leftovers(lambda *question: "null") == {}


@pytest.mark.parametrize("kind", LEFT)
def test_each_kind_is_noticed_and_the_account_number_is_hidden(kind: str) -> None:
    def ask(*question: str) -> str:
        return json.dumps(["bucket-123456789012"] if question == LEFT[kind] else [])

    assert leftovers(ask) == {kind: ["bucket-<account>"]}


def test_a_failed_question_does_not_read_as_clean() -> None:
    def ask(*question: str) -> str:
        raise subprocess.CalledProcessError(255, "aws")

    with pytest.raises(subprocess.CalledProcessError):
        leftovers(ask)
