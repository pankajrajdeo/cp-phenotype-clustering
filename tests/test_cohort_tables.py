"""Tests for Table 1 and Supplementary Tables S1 and S2. Synthetic data only."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PAPER = Path(__file__).resolve().parents[1] / "scripts/paper"
sys.path.insert(0, str(PAPER))
spec = importlib.util.spec_from_file_location("build_cohort_tables", PAPER / "build_cohort_tables.py")
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def test_share_label_hides_counts_under_ten():
    assert [tables.share_label(n, 200) for n in (0, 1, 9, 10, 57)] == ["0", "<5", "<5", "5", "28"]
    assert tables.share_label(12, 3618) == "<1"  # not "0": some children have it


def test_a_small_group_stops_the_table():
    clusters = pd.Series(np.repeat(tables.CLUSTERS, 100))
    values = pd.Series(np.where(np.arange(500) % 100 < 50, "x", "y"))
    assert len(tables.count_rows(values, clusters, ["x", "y"])) == 2
    values[:20] = "y"  # leaves 30 in one cell
    with pytest.raises(ValueError, match="under 40"):
        tables.count_rows(values, clusters, ["x", "y"])


def test_benjamini_hochberg_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.04, 0.001, 0.03, 0.5])
    assert tables.benjamini_hochberg(p) == pytest.approx(multipletests(p, method="fdr_bh")[1])
