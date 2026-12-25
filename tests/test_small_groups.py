"""Small cluster x GMFCS groups must not appear in published tables, or be recoverable from the totals."""
from __future__ import annotations

import pandas as pd
import pytest

LEVELS = ["I", "II", "III", "IV", "V"]


@pytest.fixture
def small_groups(load_script):
    return load_script("scripts/paper/small_groups.py")


def table(**rows) -> pd.DataFrame:
    return pd.DataFrame.from_dict({"A": [100] * 5, "B": [100] * 5, "C": [90] * 5, "D": [100] * 5} | rows,
                                  orient="index", columns=LEVELS)


def test_nothing_changes_without_small_groups(small_groups):
    assert small_groups.levels_to_combine(table()) == ([], [])


def test_one_small_group_is_combined_in_two_clusters(small_groups):
    assert small_groups.levels_to_combine(table(B=[100, 100, 100, 100, 5])) == (["B", "C"], ["IV", "V"])


def test_levels_are_combined_until_the_group_is_large_enough(small_groups):
    counts = table(B=[100, 100, 30, 20, 5])
    assert small_groups.levels_to_combine(counts) == (["B", "C"], ["III", "IV", "V"])
    shown = small_groups.combine(counts)
    assert shown.loc["B", "III–V"] == 55
    assert shown.min(axis=None) >= 40


def test_no_hidden_group_is_alone_in_its_row_or_column(small_groups):
    shown = small_groups.combine(table(B=[100, 100, 30, 20, 5]))[LEVELS].isna()
    assert (shown.sum(axis=1).loc[lambda s: s > 0] >= 2).all()
    assert (shown.sum(axis=0).loc[lambda s: s > 0] >= 2).all()


def test_small_counts_become_an_upper_limit_in_percentages(small_groups):
    labels = small_groups.row_percent_labels(table(B=[300, 95, 100, 0, 5]))
    assert list(labels.loc["B"]) == ["60", "19", "20", "<2", "<2"]


def test_totals_do_not_give_away_the_combined_clusters(small_groups):
    counts = table(B=[100, 100, 30, 20, 5], C=[90, 90, 90, 90, 10])
    assert small_groups.combine_totals(counts, min_group=40).to_dict() == {"I": 390, "II": 390, "III": 320, "IV–V": 525}
    assert list(small_groups.combine_totals(table()).index) == LEVELS


def test_a_share_is_hidden_when_it_describes_a_small_group(small_groups):
    n, share = pd.Series([100, 100, 1000]), pd.Series([50.0, 39.0, 4.0])
    assert small_groups.hide_small(share, n, 40).isna().tolist() == [False, True, False]
    assert small_groups.upper_limit(pd.Series([12.0, 0.0, 0.5]), n, 10).tolist() == ["12", "<10", "<1"]
