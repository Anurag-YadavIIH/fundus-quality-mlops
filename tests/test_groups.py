import pandas as pd
import pytest

from fundusq.groups import assign_groups, choose_new_group


def sizes(*items: tuple[int, int, int]) -> pd.DataFrame:
    rows = [(w, h) for w, h, count in items for _ in range(count)]
    return pd.DataFrame(rows, columns=["width", "height"])


def test_near_sizes_join_the_most_common_one() -> None:
    table = sizes((2592, 1944, 5), (2588, 1940, 2), (3888, 2592, 3))
    assert set(assign_groups(table, 100)[:7]) == {"2592x1944"}
    assert set(assign_groups(table, 100)[7:]) == {"3888x2592"}


def test_groups_do_not_chain() -> None:
    table = sizes((1000, 1000, 5), (1090, 1000, 4), (1180, 1000, 3))
    assert assign_groups(table, 100).unique().tolist() == ["1000x1000", "1180x1000"]


def test_row_order_does_not_change_groups() -> None:
    table = sizes((1000, 1000, 3), (1100, 1000, 3), (1050, 1000, 1))
    shuffled = table.sample(frac=1, random_state=3)
    assert assign_groups(shuffled, 60).sort_index().tolist() == assign_groups(table, 60).tolist()


def graded(*items: tuple[str, int, int]) -> pd.DataFrame:
    rows = [
        (group, "Reject" if number < reject else "Good")
        for group, images, reject in items
        for number in range(images)
    ]
    return pd.DataFrame(rows, columns=["group", "grade"])


def test_new_group_is_the_next_largest_that_qualifies() -> None:
    table = graded(("a", 50, 20), ("b", 40, 1), ("c", 30, 10), ("d", 20, 10))
    assert choose_new_group(table, min_images=20, min_reject=10) == "c"


def test_largest_group_is_never_the_new_group() -> None:
    with pytest.raises(ValueError, match="Stop and ask"):
        choose_new_group(graded(("a", 50, 20), ("b", 5, 5)), min_images=20, min_reject=10)
