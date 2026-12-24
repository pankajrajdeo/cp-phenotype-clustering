#!/usr/bin/env python3
"""Quantify how the published A-E clusters relate to GMFCS levels I-V.

Paper-facing audit. Uses the final A-E labels and GMFCS levels from the paper
supplement and reports:

1. The A-E x GMFCS contingency table (counts and within-cluster percentages).
2. Association: chi-square, Cramer's V, adjusted Rand index, normalized mutual information.
3. Cross-prediction: how well A-E can be predicted from GMFCS alone and GMFCS from
   A-E alone, using the best lookup rule (each level -> its most common class), with
   the no-information baseline and Goodman-Kruskal lambda (proportional reduction in error).
   The lookup rule is the Bayes-optimal classifier for a single categorical predictor,
   so no model can beat it from that predictor alone.
4. Between-group eta-squared in Phecode PCA space for three groupings: A-E (5 groups),
   GMFCS (5 groups), and A-E x GMFCS (25 subclusters), at a chosen prevalence threshold.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

GMFCS_ORDER = ["I", "II", "III", "IV", "V"]


def _load_variance_module():
    path = Path(__file__).resolve().parent / "ae_explained_variance_by_prevalence.py"
    spec = importlib.util.spec_from_file_location("ae_variance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_supplement(path: Path) -> pd.DataFrame:
    sup = pd.read_csv(path, usecols=["PERSON_ID", "Cluster", "GMFCS"], dtype=str)
    sup = sup[sup["PERSON_ID"].str.strip() != "phe_chapter"].copy()
    sup["PERSON_ID"] = sup["PERSON_ID"].str.strip().str.removesuffix("-ALL")
    sup["Cluster"] = sup["Cluster"].str.strip()
    sup["GMFCS"] = sup["GMFCS"].str.strip()
    sup = sup.dropna().drop_duplicates("PERSON_ID").set_index("PERSON_ID")
    unknown = set(sup["GMFCS"]) - set(GMFCS_ORDER)
    if unknown:
        raise ValueError(f"Unexpected GMFCS values: {sorted(unknown)}")
    return sup


def cramers_v(table: pd.DataFrame) -> tuple[float, float, float, int]:
    chi2, p, dof, _ = chi2_contingency(table.to_numpy())
    n = table.to_numpy().sum()
    r, k = table.shape
    v = float(np.sqrt(chi2 / (n * (min(r, k) - 1))))
    return float(chi2), float(p), v, int(dof)


def lookup_prediction(predictor: pd.Series, target: pd.Series) -> dict[str, float | dict]:
    """Best single-predictor rule: map each predictor level to its modal target class."""
    table = pd.crosstab(predictor, target)
    rule = table.idxmax(axis=1).to_dict()
    n = int(table.to_numpy().sum())
    correct = int(table.max(axis=1).sum())
    baseline_correct = int(table.sum(axis=0).max())
    accuracy = correct / n
    baseline = baseline_correct / n
    # Goodman-Kruskal lambda: proportional reduction in prediction error.
    lam = (correct - baseline_correct) / (n - baseline_correct) if n > baseline_correct else 0.0
    return {
        "accuracy": accuracy,
        "no_information_baseline": baseline,
        "goodman_kruskal_lambda": float(lam),
        "rule": {str(k): str(v) for k, v in rule.items()},
    }


def pca_eta2_by_grouping(
    matrix_path: Path,
    labels: pd.DataFrame,
    threshold: int,
    normalize_total_target: float,
    random_seed: int,
) -> tuple[pd.DataFrame, dict]:
    variance = _load_variance_module()
    from cp_phenotype.cluster import load_feature_matrix

    matrix = load_feature_matrix(matrix_path)
    matrix.index = matrix.index.map(variance.clean_person_id)
    matrix = (matrix > 0).astype(float)
    common = matrix.index.intersection(labels.index)
    matrix = matrix.loc[common]
    groups = labels.loc[common]
    prevalence = matrix.sum(axis=0)
    subset = matrix.loc[:, prevalence[prevalence >= threshold].index]

    groupings = {
        "A-E (5 clusters)": groups["Cluster"],
        "GMFCS (5 levels)": groups["GMFCS"],
        "A-E x GMFCS (25 subclusters)": groups["Cluster"] + "_" + groups["GMFCS"],
    }
    rows = []
    for transform_name, transformed in [
        ("raw_binary", subset),
        ("lognorm_1e4_log1p", variance.normalize_total_log1p(subset, normalize_total_target)),
    ]:
        values = transformed.to_numpy(dtype=float)
        max_rank = min(values.shape[0] - 1, values.shape[1])
        scores = PCA(n_components=max_rank, svd_solver="full", random_state=random_seed).fit_transform(values)
        for name, series in groupings.items():
            feature_eta2, _ = variance.ae_eta2(values, series)
            pc15_eta2, _ = variance.ae_eta2(scores[:, :15], series)
            pc50_eta2, _ = variance.ae_eta2(scores[:, :50], series)
            rows.append(
                {
                    "transform": transform_name,
                    "grouping": name,
                    "n_groups": int(series.nunique()),
                    "eta2_feature_space": feature_eta2,
                    "eta2_pc15": pc15_eta2,
                    "eta2_pc50": pc50_eta2,
                }
            )
    meta = {
        "matrix": str(matrix_path),
        "prevalence_threshold_patients": threshold,
        "n_patients": int(subset.shape[0]),
        "n_features": int(subset.shape[1]),
    }
    return pd.DataFrame(rows), meta


def _md_table(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sup = load_supplement(Path(args.supplement))
    cluster, gmfcs = sup["Cluster"], sup["GMFCS"]

    counts = pd.crosstab(cluster, gmfcs).reindex(columns=GMFCS_ORDER, fill_value=0)
    row_pct = counts.div(counts.sum(axis=1), axis=0) * 100
    overall_pct = counts.sum(axis=0) / counts.to_numpy().sum() * 100
    chi2, p, v, dof = cramers_v(counts)
    association = {
        "n_patients": int(len(sup)),
        "chi2": chi2,
        "dof": dof,
        "p_value": p,
        "cramers_v": v,
        "adjusted_rand_index": float(adjusted_rand_score(cluster, gmfcs)),
        "normalized_mutual_information": float(normalized_mutual_info_score(cluster, gmfcs)),
        "smallest_subcluster_n": int(counts.to_numpy().min()),
        "largest_subcluster_n": int(counts.to_numpy().max()),
    }
    predict_ae = lookup_prediction(gmfcs, cluster)
    predict_gmfcs = lookup_prediction(cluster, gmfcs)

    eta_table, eta_meta = pca_eta2_by_grouping(
        Path(args.matrix), sup, args.threshold, args.normalize_total_target, args.random_seed
    )

    counts.to_csv(out_dir / "ae_by_gmfcs_counts.csv")
    row_pct.round(2).to_csv(out_dir / "ae_by_gmfcs_row_percent.csv")
    eta_table.to_csv(out_dir / "eta2_by_grouping.csv", index=False)
    with (out_dir / "ae_gmfcs_association.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "supplement": str(args.supplement),
                "association": association,
                "predict_ae_from_gmfcs": predict_ae,
                "predict_gmfcs_from_ae": predict_gmfcs,
                "eta2_pca": eta_meta,
            },
            handle,
            indent=2,
        )

    pct_display = row_pct.round(1).astype(str) + "%"
    pct_display.loc["All patients"] = overall_pct.round(1).astype(str) + "%"
    eta_display = eta_table.copy()
    for col in ["eta2_feature_space", "eta2_pc15", "eta2_pc50"]:
        eta_display[col] = eta_display[col].map(lambda x: f"{x:.4f}")

    md = [
        "# A-E Clusters vs GMFCS Levels",
        "",
        f"Published A-E labels and GMFCS levels from the paper supplement (n = {association['n_patients']:,}).",
        "",
        "## Counts (A-E x GMFCS = 25 subclusters)",
        "",
        _md_table(counts.reset_index().rename(columns={"Cluster": "Cluster"})),
        "",
        "## GMFCS distribution within each cluster (row %)",
        "",
        _md_table(pct_display.reset_index().rename(columns={"index": "Cluster"})),
        "",
        "## Association",
        "",
        f"- Chi-square = {chi2:.1f} (df = {dof}), p = {p:.2e}",
        f"- Cramer's V = {v:.3f} (0 = independent, 1 = one determines the other)",
        f"- Adjusted Rand index = {association['adjusted_rand_index']:.3f}",
        f"- Normalized mutual information = {association['normalized_mutual_information']:.3f}",
        f"- Subcluster sizes range from {association['smallest_subcluster_n']} to {association['largest_subcluster_n']} patients",
        "",
        "## Cross-prediction (best single-variable lookup rule)",
        "",
        "| Prediction | Accuracy | No-information baseline | Goodman-Kruskal lambda |",
        "| --- | --- | --- | --- |",
        f"| A-E from GMFCS | {predict_ae['accuracy']:.1%} | {predict_ae['no_information_baseline']:.1%} | {predict_ae['goodman_kruskal_lambda']:.3f} |",
        f"| GMFCS from A-E | {predict_gmfcs['accuracy']:.1%} | {predict_gmfcs['no_information_baseline']:.1%} | {predict_gmfcs['goodman_kruskal_lambda']:.3f} |",
        "",
        "Lambda is the proportional reduction in prediction error over always guessing the most common class.",
        f"Lookup rule A-E from GMFCS: {predict_ae['rule']}. GMFCS from A-E: {predict_gmfcs['rule']}.",
        "",
        "## Between-group eta-squared in Phecode PCA space",
        "",
        f"Matrix `{eta_meta['matrix']}`, Phecodes present in >= {eta_meta['prevalence_threshold_patients']} patients "
        f"({eta_meta['n_features']} features, {eta_meta['n_patients']} patients). PCA refit per transform.",
        "A-E labels were derived from the leading PCs, so A-E eta-squared there is descriptive, not independent.",
        "The 25-group eta-squared is mechanically at least as large as either 5-group value.",
        "",
        _md_table(eta_display),
        "",
    ]
    (out_dir / "ae_gmfcs_association.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", default=root / "data/original_reference/cluster/cp_cluster_sup_v4.csv")
    parser.add_argument("--matrix", default=root / "data/processed/reference_rebuild/feature_matrix.parquet")
    parser.add_argument("--threshold", type=int, default=50)
    parser.add_argument("--normalize-total-target", type=float, default=10_000.0)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--out", default=root / "outputs/reports/ae_gmfcs_association")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
