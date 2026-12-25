"""Tests for the early-record analysis. Synthetic data only."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/paper/landmark_prognosis.py"
spec = importlib.util.spec_from_file_location("landmark_prognosis", PATH)
lm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lm)


def test_early_matrix_never_uses_a_visit_that_ended_after_the_cutoff():
    events = pd.DataFrame({"person_id": ["a", "a", "b"], "phecode": ["345", "480", "480"],
                           "visit_end": pd.to_datetime(["2020-01-01", "2022-01-01", "2021-01-01"])})
    cutoff = pd.Series(pd.to_datetime(["2020-01-01", "2020-06-01", "2020-06-01"]), index=["a", "b", "c"])
    x = lm.early_matrix(events, cutoff, ["345", "480"])
    assert x.loc["a"].tolist() == [1, 0]  # same day counts, later doesn't
    assert x.loc["b"].tolist() == [0, 0]
    assert x.loc["c"].tolist() == [0, 0]  # no record at all is kept as a row of zeros


def test_concordance():
    time, event = np.array([1.0, 2, 3, 4]), np.array([True, True, False, False])
    assert lm.concordance(time, event, np.array([4, 3, 2, 1])) == 1
    assert lm.concordance(time, event, np.array([1, 2, 3, 4])) == 0
    assert lm.concordance(time, event, np.ones(4)) == 0.5


def test_cumulative_incidence_accounts_for_children_who_leave():
    time, event = np.array([1.0, 2, 3, 4]), np.array([True, False, True, False])
    assert lm.cumulative_incidence(time, event, 2.5) == pytest.approx(0.25)
    assert lm.cumulative_incidence(time, event, 10) == pytest.approx(1 - 0.75 * 0.5)


def test_is_under_respects_phecode_levels():
    codes = pd.Series(["345", "345.1", "3450", "327.3", "327.31", "327.4", "34"])
    assert lm.is_under(codes, "345").tolist() == [True, True, False, False, False, False, False]
    assert lm.is_under(codes, "327.3").tolist() == [False, False, False, True, True, False, False]


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.04, 0.001, 0.03, 0.2])
    assert lm.holm(p) == pytest.approx(multipletests(p, method="holm")[1])


def test_cox_survives_a_group_without_events():
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame({"age": rng.uniform(0, 18, n), "male": rng.integers(0, 2, n), "gmfcs": rng.choice(lm.GMFCS, n),
                          "n_dx": rng.integers(1, 50, n), "early": rng.choice(lm.CLUSTERS, n), "time": rng.exponential(5, n)})
    frame["event"] = (rng.random(n) < 0.2) & frame["early"].ne("B")
    result = lm.compare(frame, ["gmfcs", "count"])
    assert np.isfinite(result["lr_chi2"]) and result["lr_chi2"] > 0
