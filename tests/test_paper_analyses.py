"""Unit tests for the statistics used by the paper-analysis scripts in scripts/paper/.

The scripts are loaded by path (they are standalone CLIs, not package modules).
All inputs are small synthetic arrays; no controlled data is needed.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PAPER_DIR = Path(__file__).resolve().parents[1] / "scripts" / "paper"
sys.path.insert(0, str(PAPER_DIR))  # the scripts import small_groups.py from their own folder


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, PAPER_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


variance = _load("ae_explained_variance_by_prevalence")
association = _load("ae_gmfcs_association")


def test_eta2_is_one_when_groups_are_constant_and_zero_when_means_match():
    labels = pd.Series(["A", "A", "B", "B"])
    separated = np.array([[0.0, 1.0], [0.0, 1.0], [5.0, 3.0], [5.0, 3.0]])
    overall, per_axis = variance.ae_eta2(separated, labels)
    assert overall == pytest.approx(1.0)
    assert per_axis == pytest.approx([1.0, 1.0])

    same_means = np.array([[0.0], [2.0], [0.0], [2.0]])
    overall, _ = variance.ae_eta2(same_means, labels)
    assert overall == pytest.approx(0.0)


def test_eta2_matches_one_way_anova_r_squared():
    rng = np.random.default_rng(0)
    labels = pd.Series(np.repeat(["A", "B", "C"], 20))
    values = rng.normal(size=(60, 1)) + np.repeat([0.0, 1.0, 2.0], 20)[:, None]
    overall, _ = variance.ae_eta2(values, labels)
    import statsmodels.formula.api as smf

    fit = smf.ols("v ~ C(g)", data=pd.DataFrame({"v": values[:, 0], "g": labels})).fit()
    assert overall == pytest.approx(fit.rsquared)


def test_normalize_total_log1p_rows_sum_to_target_before_log():
    matrix = pd.DataFrame([[1, 0, 1], [0, 0, 0], [1, 1, 1]], dtype=float)
    out = variance.normalize_total_log1p(matrix, target_sum=10.0)
    assert np.expm1(out.iloc[0]).sum() == pytest.approx(10.0)
    assert np.expm1(out.iloc[2]).sum() == pytest.approx(10.0)
    assert (out.iloc[1] == 0).all()  # empty rows stay zero


def test_cramers_v_bounds():
    independent = pd.DataFrame([[50, 50], [50, 50]])
    perfect = pd.DataFrame([[100, 0], [0, 100]])
    assert association.cramers_v(independent)[2] == pytest.approx(0.0)
    assert association.cramers_v(perfect)[2] == pytest.approx(1.0, abs=0.02)


def test_lookup_prediction_lambda():
    predictor = pd.Series(["x"] * 10 + ["y"] * 10)
    target = pd.Series(["a"] * 8 + ["b"] * 2 + ["b"] * 9 + ["a"] * 1)
    result = association.lookup_prediction(predictor, target)
    assert result["accuracy"] == pytest.approx(17 / 20)
    assert result["no_information_baseline"] == pytest.approx(11 / 20)
    assert result["goodman_kruskal_lambda"] == pytest.approx((17 - 11) / (20 - 11))
    assert result["rule"] == {"x": "a", "y": "b"}


def test_firth_matches_maximum_likelihood_closely_without_separation():
    prognostic = _load("prognostic_value")
    import statsmodels.api as sm

    rng = np.random.default_rng(1)
    x = sm.add_constant(rng.normal(size=(2000, 2)))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(x @ np.array([-0.5, 1.0, -0.7]))))).astype(float)
    beta, cov, _ = prognostic.firth_logit(x, y)
    ml = sm.Logit(y, x).fit(disp=0)
    assert beta == pytest.approx(ml.params, abs=0.02)
    assert np.sqrt(np.diag(cov)) == pytest.approx(ml.bse, rel=0.05)


def test_firth_is_finite_under_complete_separation():
    prognostic = _load("prognostic_value")
    x = np.column_stack([np.ones(40), np.repeat([0.0, 1.0], 20)])
    y = np.concatenate([np.zeros(20), (np.arange(20) < 10).astype(float)])  # group 0 has no events
    beta, _, _ = prognostic.firth_logit(x, y)
    assert np.all(np.isfinite(beta))
    assert beta[1] > 2  # strongly positive but finite


def test_best_jaccard():
    stability = _load("cluster_stability")
    reference = np.array(["A"] * 4 + ["B"] * 4 + ["C"] * 2 + ["D"] * 2 + ["E"] * 2)
    candidate = np.array([0] * 4 + [1] * 3 + [2] * 1 + [2] * 2 + [3] * 2 + [4] * 2)
    scores = stability.best_jaccard(reference, candidate)
    assert scores["A"] == pytest.approx(1.0)
    assert scores["B"] == pytest.approx(3 / 4)
    assert scores["C"] == pytest.approx(2 / 3)


def test_k_anonymity_counts_small_classes():
    release = _load("data_release_audit")
    frame = pd.DataFrame({"sex": ["F", "F", "M", "M", "M"], "gmfcs": ["I", "I", "I", "I", "V"]})
    result = release.k_anonymity(frame, ["sex", "gmfcs"], [2, 3])
    assert result["min_class_size"] == 1
    assert result["unique_records"] == 1
    assert result["records_in_classes_below_2"] == 1
    assert result["records_in_classes_below_3"] == 5


def test_apply_model_matches_softmax_and_normalizes_codes(tmp_path):
    spec = importlib.util.spec_from_file_location("apply_model", PAPER_DIR.parent / "model" / "apply_model.py")
    apply = importlib.util.module_from_spec(spec); spec.loader.exec_module(apply)
    assert apply.canonical_phecode("010") == "10"
    assert apply.canonical_phecode("250.20") == "250.2"
    model_dir = tmp_path / "m"; model_dir.mkdir()
    pd.DataFrame({"phecode": ["10", "480", "(intercept)"], "A": [2.0, 0.0, 0.0], "B": [0.0, 2.0, 0.0]}).to_csv(
        model_dir / "coefficients.csv", index=False)
    long = pd.DataFrame({"person_id": ["p1", "p2", "p3"], "phecode": ["010", "480", "999"]})
    long["phecode"] = long["phecode"].map(apply.canonical_phecode)
    result, coverage = apply.predict(model_dir, long, 0.5)
    result = result.set_index("person_id")
    assert result.loc["p1", "predicted"] == "A" and result.loc["p2", "predicted"] == "B"
    assert result.loc["p1", "p_A"] == pytest.approx(np.exp(2) / (np.exp(2) + 1))
    assert result.loc["p3", "n_model_phecodes"] == 0
    assert coverage["model_phecodes_seen_in_input"] == 2
