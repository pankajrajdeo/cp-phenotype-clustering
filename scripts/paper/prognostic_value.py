#!/usr/bin/env python3
"""Do the A-E clusters carry prognostic information beyond GMFCS?

Paper-facing experiment. Outcomes recorded in the reference cohort:
- Mortality (any recorded death date).
- Care use: total filtered encounters (log scale).

Models (all adjusted for sex, age at CP diagnosis and log years of follow-up):
  GMFCS only, A-E only, and GMFCS + A-E.

Mortality uses Firth penalized logistic regression (Heinze & Schemper 2002), because
a cluster may have no deaths, in which case ordinary maximum likelihood does not converge. Nested
models are compared with the penalized likelihood-ratio test, and discrimination is
estimated by repeated stratified 5-fold cross-validation (AUC). Care use uses OLS on
log(1 + encounters) with a partial F-test and R^2.

Important limitation (stated in the output): cluster labels were derived from each
child's diagnoses across the whole record, including diagnoses recorded close to the
outcome, so these associations are concurrent rather than prospective prediction.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from small_groups import combined_name, levels_to_combine

CLUSTERS = ["A", "B", "C", "D", "E"]
GMFCS = ["I", "II", "III", "IV", "V"]


def _load_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Firth logistic regression
# ---------------------------------------------------------------------------
def firth_logit(x: np.ndarray, y: np.ndarray, max_iter: int = 200, tol: float = 1e-8):
    """Firth bias-reduced logistic regression. Returns (beta, covariance, penalized log-likelihood)."""
    n, p = x.shape
    beta = np.zeros(p)

    def penalized_loglik(b):
        eta = x @ b
        prob = 1 / (1 + np.exp(-eta))
        w = prob * (1 - prob)
        info = x.T @ (x * w[:, None])
        sign, logdet = np.linalg.slogdet(info)
        ll = np.sum(y * eta - np.logaddexp(0, eta))
        return ll + 0.5 * logdet, prob, w, info

    pl, prob, w, info = penalized_loglik(beta)
    for _ in range(max_iter):
        info_inv = np.linalg.inv(info)
        xw = x * np.sqrt(w)[:, None]
        hat = np.einsum("ij,jk,ik->i", xw, info_inv, xw)
        score = x.T @ (y - prob + hat * (0.5 - prob))
        step = info_inv @ score
        new_beta, new_pl = beta + step, None
        for _ in range(30):  # step halving
            new_pl, new_prob, new_w, new_info = penalized_loglik(new_beta)
            if new_pl >= pl - 1e-12:
                break
            step /= 2
            new_beta = beta + step
        converged = np.max(np.abs(new_beta - beta)) < tol
        beta, pl, prob, w, info = new_beta, new_pl, new_prob, new_w, new_info
        if converged:
            break
    return beta, np.linalg.inv(info), float(pl)


def design(frame: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    cols = [frame[["age_at_cp_dx", "log_followup_years"]], pd.get_dummies(frame["sex"], prefix="sex", drop_first=True)]
    if "gmfcs" in terms:
        cols.append(pd.get_dummies(pd.Series(pd.Categorical(frame["gmfcs"], categories=GMFCS), index=frame.index), prefix="GMFCS", drop_first=True))
    if "cluster" in terms:
        cols.append(pd.get_dummies(pd.Series(pd.Categorical(frame["cluster"], categories=CLUSTERS), index=frame.index), prefix="cluster", drop_first=True))
    out = pd.concat(cols, axis=1).astype(float)
    out.insert(0, "intercept", 1.0)
    return out


def cv_auc(frame: pd.DataFrame, terms: list[str], y: np.ndarray, splits) -> np.ndarray:
    return cv_auc_matrix(design(frame, terms), y, splits)


def cv_auc_matrix(design_matrix: pd.DataFrame, y: np.ndarray, splits) -> np.ndarray:
    x = design_matrix.drop(columns="intercept").to_numpy()
    aucs = []
    for train, test in splits:
        scaler = StandardScaler().fit(x[train])
        model = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(x[train]), y[train])
        aucs.append(roc_auc_score(y[test], model.predict_proba(scaler.transform(x[test]))[:, 1]))
    return np.asarray(aucs)


def run(args: argparse.Namespace) -> None:
    import anndata as ad

    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    association = _load_module("ae_gmfcs_association")
    labels = association.load_supplement(root / "data/original_reference/cluster/cp_cluster_sup_v4.csv")
    obs = ad.read_h5ad(root / "data/original_reference/data/cpdiag_adata_t_all.h5ad", backed="r").obs.copy()
    obs.index = [str(i).removesuffix("-ALL") for i in obs.index]
    frame = pd.DataFrame(
        {
            "cluster": labels["Cluster"],
            "gmfcs": labels["GMFCS"],
            "death": obs["DEATH_DATE"].notna().astype(int),
            "encounters": obs["NUM_VISITS_TOTAL_FILTERED"].astype(float),
            "followup_years": obs["VISIT_LENGTH"].astype(float) / 365.25,
            "age_at_cp_dx": obs["CP_DX_AGE_INT"].astype(float),
            "sex": obs["GENDER_SOURCE_VALUE"].astype(str),
            "n_phecodes": obs["phecode_num"].astype(float),
        }
    ).dropna()
    frame["log_followup_years"] = np.log(frame["followup_years"])
    frame["log_encounters"] = np.log1p(frame["encounters"])
    y = frame["death"].to_numpy()

    # Mortality: Firth models and penalized LR tests ------------------------------------
    fits = {}
    for name, terms in {"GMFCS only": ["gmfcs"], "A-E only": ["cluster"], "GMFCS + A-E": ["gmfcs", "cluster"]}.items():
        x = design(frame, terms)
        beta, cov, pl = firth_logit(x.to_numpy(), y)
        fits[name] = {"x": x, "beta": beta, "cov": cov, "pl": pl, "k": x.shape[1]}
    tests = []
    for reduced, added in [("GMFCS only", "A-E"), ("A-E only", "GMFCS")]:
        full, red = fits["GMFCS + A-E"], fits[reduced]
        lr = 2 * (full["pl"] - red["pl"])
        df = full["k"] - red["k"]
        tests.append({"outcome": "mortality", "base_model": reduced, "added": added, "statistic": "penalized LR chi2",
                      "value": lr, "df": df, "p_value": float(stats.chi2.sf(lr, df))})

    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed).split(frame, y))
    auc = {name: cv_auc(frame, terms, y, splits) for name, terms in
           {"Covariates only": [], "GMFCS only": ["gmfcs"], "A-E only": ["cluster"], "GMFCS + A-E": ["gmfcs", "cluster"]}.items()}
    delta = auc["GMFCS + A-E"] - auc["GMFCS only"]
    auc_rows = [{"model": k, "auc_mean": float(v.mean()), "auc_p2.5": float(np.percentile(v, 2.5)),
                 "auc_p97.5": float(np.percentile(v, 97.5))} for k, v in auc.items()]
    auc_rows.append({"model": "Gain from adding A-E to GMFCS", "auc_mean": float(delta.mean()),
                     "auc_p2.5": float(np.percentile(delta, 2.5)), "auc_p97.5": float(np.percentile(delta, 97.5))})

    full = fits["GMFCS + A-E"]
    se = np.sqrt(np.diag(full["cov"]))
    coef = pd.DataFrame({"term": full["x"].columns, "beta": full["beta"], "se": se})
    coef["odds_ratio"] = np.exp(coef["beta"])
    coef["or_ci_low"] = np.exp(coef["beta"] - 1.96 * coef["se"])
    coef["or_ci_high"] = np.exp(coef["beta"] + 1.96 * coef["se"])
    coef["p_value"] = 2 * stats.norm.sf(np.abs(coef["beta"] / coef["se"]))
    coef = coef[coef["term"] != "intercept"]

    # Do the clusters say more than how many diagnoses a child has? ----------------------
    count_rows = []
    for adjust in (False, True):
        def with_count(terms):
            x = design(frame, terms)
            return x.assign(log_phecodes=np.log1p(frame["n_phecodes"])) if adjust else x
        small, big = with_count(["gmfcs"]), with_count(["gmfcs", "cluster"])
        beta, cov, pl = firth_logit(big.to_numpy(), y)
        lr = 2 * (pl - firth_logit(small.to_numpy(), y)[2])
        i = list(big.columns).index("cluster_E")
        half = 1.96 * np.sqrt(cov[i, i])
        count_rows.append({"adjusted_for_diagnosis_count": adjust, "lr_chi2_adding_AE": lr, "p_value": stats.chi2.sf(lr, 4),
                           "or_E_vs_A": np.exp(beta[i]), "or_ci_low": np.exp(beta[i] - half), "or_ci_high": np.exp(beta[i] + half),
                           "auc_without_AE": cv_auc_matrix(small, y, splits).mean(), "auc_with_AE": cv_auc_matrix(big, y, splits).mean()})
    pd.DataFrame(count_rows).to_csv(out_dir / "mortality_adjusted_for_diagnosis_count.csv", index=False)

    # Care use: OLS ---------------------------------------------------------------------
    ols = {}
    for name, terms in {"GMFCS only": ["gmfcs"], "A-E only": ["cluster"], "GMFCS + A-E": ["gmfcs", "cluster"]}.items():
        ols[name] = sm.OLS(frame["log_encounters"].to_numpy(), design(frame, terms)).fit()
    for reduced, added in [("GMFCS only", "A-E"), ("A-E only", "GMFCS")]:
        f, p, df = ols["GMFCS + A-E"].compare_f_test(ols[reduced])
        tests.append({"outcome": "log encounters", "base_model": reduced, "added": added, "statistic": "partial F",
                      "value": float(f), "df": int(df), "p_value": float(p)})
    r2 = pd.DataFrame([{"model": k, "r2": float(m.rsquared), "adj_r2": float(m.rsquared_adj)} for k, m in ols.items()])

    # Mortality by cluster within GMFCS ------------------------------------------------
    strat = frame.groupby(["gmfcs", "cluster"])["death"].agg(["sum", "count"]).rename(columns={"sum": "deaths", "count": "n"})
    strat = strat.reset_index()
    # Groups below the minimum size are reported only as part of a combined group (see small_groups.py).
    clusters, levels = levels_to_combine(frame.groupby(["cluster", "gmfcs"]).size().unstack(fill_value=0), args.min_cell)
    if clusters:
        hidden = strat["cluster"].isin(clusters) & strat["gmfcs"].isin(levels)
        combined = strat[hidden].groupby("cluster", as_index=False)[["deaths", "n"]].sum().assign(gmfcs=combined_name(levels))
        strat = pd.concat([strat[~hidden], combined], ignore_index=True)
    strat["mortality"] = strat["deaths"] / strat["n"]

    tests_df = pd.DataFrame(tests)
    auc_df = pd.DataFrame(auc_rows)
    tests_df.to_csv(out_dir / "nested_model_tests.csv", index=False)
    auc_df.to_csv(out_dir / "mortality_cv_auc.csv", index=False)
    coef.to_csv(out_dir / "mortality_firth_coefficients.csv", index=False)
    r2.to_csv(out_dir / "encounters_r2.csv", index=False)
    strat.to_csv(out_dir / "mortality_by_gmfcs_and_cluster.csv", index=False)
    (out_dir / "prognostic_value.json").write_text(
        json.dumps({"n_patients": int(len(frame)), "deaths": int(y.sum()), "cv": f"5-fold x {args.repeats} repeats",
                    "tests": tests, "auc": auc_rows}, indent=2), encoding="utf-8")

    md = [
        "# Prognostic Information Beyond GMFCS",
        "",
        f"{len(frame):,} children, {int(y.sum())} deaths. Covariates in every model: sex, age at CP diagnosis, log years of follow-up.",
        "",
        "## Nested model tests",
        "",
        "| Outcome | Base model | Added | Statistic | Value | df | p |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in tests_df.iterrows():
        md.append(f"| {r['outcome']} | {r['base_model']} | {r['added']} | {r['statistic']} | {r['value']:.1f} | {r['df']} | {r['p_value']:.2e} |")
    md += ["", f"## Mortality discrimination (cross-validated AUC, 5-fold x {args.repeats})", "",
           "| Model | Mean AUC | 2.5th pct | 97.5th pct |", "| --- | --- | --- | --- |"]
    for _, r in auc_df.iterrows():
        md.append(f"| {r['model']} | {r['auc_mean']:.3f} | {r['auc_p2.5']:.3f} | {r['auc_p97.5']:.3f} |")
    md += ["", "## Mortality odds ratios (Firth, GMFCS + A-E model; references GMFCS I and cluster A)", "",
           "| Term | OR | 95% CI | p |", "| --- | --- | --- | --- |"]
    for _, r in coef.iterrows():
        md.append(f"| {r['term']} | {r['odds_ratio']:.2f} | {r['or_ci_low']:.2f}-{r['or_ci_high']:.2f} | {r['p_value']:.2e} |")
    md += ["", "## Care use (log encounters), R^2", "", "| Model | R^2 | Adjusted R^2 |", "| --- | --- | --- |"]
    for _, r in r2.iterrows():
        md.append(f"| {r['model']} | {r['r2']:.3f} | {r['adj_r2']:.3f} |")
    md += ["", "Limitation: clusters were derived from diagnoses across each child's whole record, so these are",
           "concurrent associations, not prospective predictions.", ""]
    (out_dir / "prognostic_value.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=root)
    parser.add_argument("--out", default=root / "outputs/reports/prognostic_value")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-cell", type=int, default=40,
                        help="Combine cluster x GMFCS groups with fewer children than this")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
