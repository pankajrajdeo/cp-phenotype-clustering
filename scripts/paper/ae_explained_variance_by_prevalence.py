#!/usr/bin/env python3
"""Evaluate A-E explained variance across Phecode prevalence cutoffs.

This is a paper-facing audit script. It keeps the final A-E labels fixed and
asks how much PCA variance and A-E between-cluster variance are retained when
rare Phecodes are removed at prevalence thresholds such as >=50, >=100, >=150
patients.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from cp_phenotype.cluster import load_feature_matrix


def clean_person_id(value: object) -> str:
    text = str(value).strip()
    return text.removesuffix("-ALL")


def clean_phecode(value: object) -> str:
    text = str(value).strip()
    if text.startswith("phe_"):
        text = text.removeprefix("phe_").replace("_", ".")
    if text.lower() in {"", "nan", "none"}:
        return text
    try:
        return f"{float(text):g}"
    except ValueError:
        return text.removesuffix(".0")


def load_paper_labels(path: Path) -> pd.Series:
    labels = pd.read_csv(path)
    if {"PERSON_ID", "subcluster"}.issubset(labels.columns):
        person = labels["PERSON_ID"].map(clean_person_id)
        cluster = labels["subcluster"].astype(str).str.split("_").str[0]
    elif {"numeric_person_id", "stored_graph_published"}.issubset(labels.columns):
        person = labels["numeric_person_id"].map(clean_person_id)
        cluster = labels["stored_graph_published"].astype(str)
    else:
        raise ValueError(
            "Label file must contain PERSON_ID/subcluster or numeric_person_id/stored_graph_published"
        )
    result = pd.Series(cluster.to_numpy(), index=person, name="cluster")
    result = result[~result.index.duplicated(keep="first")]
    return result


def load_phecode_definitions(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame(columns=["phecode_clean", "phecode_str", "phecode_category"])
    defs = pd.read_csv(path)
    defs.columns = [str(col).strip().lower() for col in defs.columns]
    phecode_col = "phecode"
    phenotype_col = "phenotype" if "phenotype" in defs.columns else "phecode_str"
    category_col = "category" if "category" in defs.columns else "phecode_category"
    out = pd.DataFrame(
        {
            "phecode_clean": defs[phecode_col].map(clean_phecode),
            "phecode_str": defs.get(phenotype_col, pd.Series([""] * len(defs))).astype(str),
            "phecode_category": defs.get(category_col, pd.Series([""] * len(defs))).astype(str),
        }
    )
    return out.drop_duplicates("phecode_clean")


def normalize_total_log1p(matrix: pd.DataFrame, target_sum: float = 10_000.0) -> pd.DataFrame:
    row_sums = matrix.sum(axis=1).replace(0, np.nan)
    normalized = matrix.div(row_sums, axis=0).fillna(0.0) * float(target_sum)
    return np.log1p(normalized)


def ae_eta2(values: np.ndarray, labels: pd.Series) -> tuple[float, np.ndarray]:
    """Return overall and per-feature/axis eta-squared for fixed A-E labels."""
    label_values = labels.to_numpy()
    grand = values.mean(axis=0)
    total_ss = ((values - grand) ** 2).sum(axis=0)
    between_ss = np.zeros(values.shape[1], dtype=float)
    for cluster in sorted(pd.unique(label_values)):
        mask = label_values == cluster
        if not mask.any():
            continue
        cluster_mean = values[mask].mean(axis=0)
        between_ss += int(mask.sum()) * ((cluster_mean - grand) ** 2)
    per_axis = np.divide(between_ss, total_ss, out=np.zeros_like(between_ss), where=total_ss > 0)
    overall = float(between_ss.sum() / total_ss.sum()) if float(total_ss.sum()) > 0 else 0.0
    return overall, per_axis


def pca_summary(values: np.ndarray, labels: pd.Series, random_seed: int) -> dict[str, float | int | None]:
    max_rank = min(values.shape[0] - 1, values.shape[1])
    pca = PCA(n_components=max_rank, svd_solver="full", random_state=random_seed)
    scores = pca.fit_transform(values)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    pcs_to_80 = int(np.searchsorted(cumulative, 0.80) + 1) if np.any(cumulative >= 0.80) else None
    pc15 = scores[:, : min(15, scores.shape[1])]
    pc50 = scores[:, : min(50, scores.shape[1])]
    ae_pc15, _ = ae_eta2(pc15, labels)
    ae_pc50, _ = ae_eta2(pc50, labels)

    def cum(n: int) -> float:
        idx = min(n, len(cumulative)) - 1
        return float(cumulative[idx])

    return {
        "pca_components_fit": int(max_rank),
        "pc1_cumulative_variance": cum(1),
        "pc5_cumulative_variance": cum(5),
        "pc10_cumulative_variance": cum(10),
        "pc15_cumulative_variance": cum(15),
        "pc25_cumulative_variance": cum(25),
        "pc50_cumulative_variance": cum(50),
        "pcs_to_80_variance": pcs_to_80,
        "ae_eta2_pc15": ae_pc15,
        "ae_eta2_pc50": ae_pc50,
    }


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
    return "\n".join(lines)


def cluster_feature_table(matrix: pd.DataFrame, labels: pd.Series, per_feature_eta2: np.ndarray) -> pd.DataFrame:
    prevalence = matrix.sum(axis=0)
    rows = pd.DataFrame(
        {
            "feature_id": matrix.columns.astype(str),
            "phecode": [clean_phecode(col) for col in matrix.columns],
            "patient_count": prevalence.to_numpy(dtype=int),
            "patient_prevalence": (prevalence / len(matrix)).to_numpy(dtype=float),
            "ae_eta2_raw_binary": per_feature_eta2,
        }
    )
    for cluster in sorted(labels.unique()):
        mask = labels == cluster
        counts = matrix.loc[mask].sum(axis=0)
        rows[f"cluster_{cluster}_count"] = counts.to_numpy(dtype=int)
        rows[f"cluster_{cluster}_prevalence"] = (counts / int(mask.sum())).to_numpy(dtype=float)
    return rows.sort_values(["patient_count", "ae_eta2_raw_binary"], ascending=[False, False])


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    lists_dir = out_dir / "reduced_phecode_lists"
    out_dir.mkdir(parents=True, exist_ok=True)
    lists_dir.mkdir(parents=True, exist_ok=True)

    matrix = load_feature_matrix(args.matrix)
    matrix.index = matrix.index.map(clean_person_id)
    matrix = (matrix > 0).astype(float)

    labels = load_paper_labels(Path(args.labels))
    labels = labels.reindex(matrix.index)
    keep = labels.notna()
    matrix = matrix.loc[keep]
    labels = labels.loc[keep].astype(str)
    if labels.nunique() != 5:
        raise ValueError(f"Expected 5 A-E labels, found {labels.nunique()}: {sorted(labels.unique())}")

    definitions = load_phecode_definitions(Path(args.phecode_definitions) if args.phecode_definitions else None)
    thresholds = [int(value) for value in args.thresholds]
    prevalence = matrix.sum(axis=0)
    manifest_rows = []
    summary_rows = []
    feature_tables: dict[int, pd.DataFrame] = {}

    for threshold in thresholds:
        cols = prevalence[prevalence >= threshold].index
        subset = matrix.loc[:, cols]
        raw_values = subset.to_numpy(dtype=float)
        raw_ae_eta2, raw_per_feature_eta2 = ae_eta2(raw_values, labels)

        feature_table = cluster_feature_table(subset, labels, raw_per_feature_eta2)
        feature_table["prevalence_threshold_patients"] = threshold
        feature_table = feature_table.merge(definitions, left_on="phecode", right_on="phecode_clean", how="left")
        if "phecode_clean" in feature_table.columns:
            feature_table = feature_table.drop(columns=["phecode_clean"])
        feature_tables[threshold] = feature_table
        list_path = lists_dir / f"phecodes_present_ge_{threshold:03d}_patients.csv"
        feature_table.to_csv(list_path, index=False)
        manifest_rows.append(
            {
                "prevalence_threshold_patients": threshold,
                "n_features": int(len(cols)),
                "feature_list_path": str(list_path),
            }
        )

        for transform_name, transformed in [
            ("raw_binary", subset),
            ("lognorm_1e4_log1p", normalize_total_log1p(subset, args.normalize_total_target)),
        ]:
            values = transformed.to_numpy(dtype=float)
            transformed_ae_eta2, _ = ae_eta2(values, labels)
            row = {
                "prevalence_threshold_patients": threshold,
                "transform": transform_name,
                "n_patients": int(matrix.shape[0]),
                "n_features": int(subset.shape[1]),
                "total_positive_entries": int(subset.sum(axis=0).sum()),
                "median_features_per_patient": float(subset.sum(axis=1).median()),
                "mean_features_per_patient": float(subset.sum(axis=1).mean()),
                "ae_eta2_feature_space": transformed_ae_eta2,
                "ae_eta2_raw_binary_feature_space": raw_ae_eta2,
            }
            row.update(pca_summary(values, labels, args.random_seed))
            summary_rows.append(row)
        print(f"done threshold >= {threshold}: {len(cols)} Phecodes", flush=True)

    summary = pd.DataFrame(summary_rows)
    manifest = pd.DataFrame(manifest_rows)
    summary.to_csv(out_dir / "ae_explained_variance_by_prevalence.csv", index=False)
    manifest.to_csv(out_dir / "reduced_phecode_lists_manifest.csv", index=False)
    workbook_path = out_dir / "ae_explained_variance_by_prevalence.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        manifest.to_excel(writer, sheet_name="feature_list_manifest", index=False)
        for threshold, feature_table in feature_tables.items():
            feature_table.to_excel(writer, sheet_name=f"ge_{threshold}_patients", index=False)
    with (out_dir / "ae_explained_variance_by_prevalence.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "matrix": str(args.matrix),
                "labels": str(args.labels),
                "n_patients": int(matrix.shape[0]),
                "cluster_counts": {str(k): int(v) for k, v in labels.value_counts().sort_index().items()},
                "thresholds": thresholds,
                "transforms": ["raw_binary", "lognorm_1e4_log1p"],
                "summary_table": str(out_dir / "ae_explained_variance_by_prevalence.csv"),
                "summary_workbook": str(workbook_path),
                "feature_list_manifest": str(out_dir / "reduced_phecode_lists_manifest.csv"),
            },
            handle,
            indent=2,
        )

    md_lines = [
        "# A-E Explained Variance By Phecode Prevalence Threshold",
        "",
        "Fixed published A-E labels were retained. Phecodes were filtered by the number of patients with the Phecode present.",
        "For each threshold, PCA variance and A-E between-cluster eta-squared were computed in raw binary feature space and after per-patient total-count normalization followed by log1p.",
        "",
        "## Summary Table",
        "",
    ]
    display = summary[
        [
            "prevalence_threshold_patients",
            "transform",
            "n_features",
            "pc15_cumulative_variance",
            "pc50_cumulative_variance",
            "pcs_to_80_variance",
            "ae_eta2_feature_space",
            "ae_eta2_pc15",
            "ae_eta2_pc50",
        ]
    ].copy()
    for col in [
        "pc15_cumulative_variance",
        "pc50_cumulative_variance",
        "ae_eta2_feature_space",
        "ae_eta2_pc15",
        "ae_eta2_pc50",
    ]:
        display[col] = display[col].map(lambda value: f"{value:.4f}")
    display["pcs_to_80_variance"] = display["pcs_to_80_variance"].fillna("").astype(str).str.replace(".0", "", regex=False)
    md_lines.append(markdown_table(display))
    md_lines.extend(
        [
            "",
            "## Reduced Phecode Lists",
            "",
            "One CSV per threshold is written under `reduced_phecode_lists/`. Each file contains retained Phecodes, patient counts, A-E cluster prevalences, and per-feature raw-binary A-E eta-squared.",
        ]
    )
    (out_dir / "ae_explained_variance_by_prevalence.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--matrix", default=root / "data/processed/reference_rebuild/feature_matrix.parquet")
    parser.add_argument("--labels", default=root / "data/original_reference/cluster/subcluster.csv")
    parser.add_argument("--phecode-definitions", default=root / "data/external/phecode/phecode_definitions1.2.csv")
    parser.add_argument("--out", default=root / "outputs/reports/ae_explained_variance_by_prevalence")
    parser.add_argument("--thresholds", nargs="+", type=int, default=list(range(50, 601, 50)))
    parser.add_argument("--normalize-total-target", type=float, default=10_000.0)
    parser.add_argument("--random-seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
