"""Tests for the early-record analysis in new children. Synthetic data only."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("landmark_new_children", ROOT / "scripts/pedsnet/landmark_new_children.py")
nc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nc)


def test_classify_matches_the_released_apply_script():
    spec = importlib.util.spec_from_file_location("apply_model", ROOT / "scripts/model/apply_model.py")
    apply = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(apply)
    folder = ROOT / "models/ae_classifier_v1"
    weights, intercept = nc.read_model(folder)
    rng = np.random.default_rng(0)
    x = pd.DataFrame((rng.random((40, len(weights))) < 0.05).astype(int), columns=weights.index, index=[f"p{i:02d}" for i in range(40)])
    long = x.stack().loc[lambda s: s > 0].reset_index().iloc[:, :2].set_axis(["person_id", "phecode"], axis=1)
    expected = apply.predict(folder, long, 0.5)[0].set_index("person_id")["predicted"]
    assert nc.classify(x, weights, intercept).loc[expected.index].tolist() == expected.tolist()


def test_followup_ignores_deaths_after_the_data_end():
    cut = pd.Series(pd.to_datetime(["2020-01-01"] * 3), index=list("abc"))
    death = pd.Series(pd.to_datetime(["2021-01-01", None, "2025-01-01"]), index=list("abc"))
    out = nc.followup(cut, death, pd.Timestamp("2022-01-01"))
    assert out["event"].tolist() == [True, False, False]
    assert out["time"].tolist() == pytest.approx([1.0, 2.0, 2.0], abs=0.01)


def test_pooling_two_equal_studies_keeps_the_ratio_and_narrows_the_interval():
    one = {"hr_E_vs_A": 2.0, "hr_low": 1.0, "hr_high": 4.0}
    out = nc.pool_ratios([one, one])
    assert out["hr"] == pytest.approx(2)
    assert np.log(out["high"] / out["low"]) == pytest.approx(np.log(4) / np.sqrt(2))
    assert out["heterogeneity_p"] == pytest.approx(1)


def test_pooling_coefficients_agrees_with_pooling_ratios():
    part = {"beta": np.array([0.5, -0.2]), "cov": np.array([[0.04, 0.01], [0.01, 0.09]])}
    out = nc.pool_effects([part, part])
    assert out["beta"] == pytest.approx(part["beta"])
    assert out["cov"] == pytest.approx(part["cov"] / 2)


def test_cluster_effects_gives_the_same_test_as_the_first_analysis():
    rng = np.random.default_rng(1)
    n = 600
    frame = pd.DataFrame({"age": rng.uniform(0, 18, n), "male": rng.integers(0, 2, n), "gmfcs": rng.choice(nc.lm.GMFCS, n),
                          "n_dx": rng.integers(1, 50, n), "early": rng.choice(nc.lm.CLUSTERS, n), "time": rng.exponential(5, n)})
    frame["event"] = rng.random(n) < 0.3
    out, first = nc.cluster_effects(frame, ["gmfcs", "count"]), nc.lm.compare(frame, ["gmfcs", "count"])
    assert out["p"] == pytest.approx(first["p"])
    assert np.exp(out["beta"][3]) == pytest.approx(first["hr_E_vs_A"])
