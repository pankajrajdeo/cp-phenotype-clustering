"""Post hoc SHAP-style feature attribution for fixed cluster labels."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .cluster import load_feature_matrix
from .matrix import load_feature_metadata
from .utils import ensure_dir, safe_to_csv, write_json


def _clean_id(value: object) -> str:
    text = str(value).strip()
    if text.endswith("-ALL"):
        text = text.removesuffix("-ALL")
    return text


def _clean_feature_id(value: object) -> str:
    text = str(value).strip()
    if text.startswith("phe_"):
        text = text.removeprefix("phe_").replace("_", ".")
    if text.endswith(".0"):
        text = text[:-2]
    return text


def load_fixed_labels(
    assignments_path: str | Path,
    person_col: str = "person_id",
    label_col: str = "cluster",
) -> pd.DataFrame:
    assignments = pd.read_csv(assignments_path)
    if person_col not in assignments.columns:
        raise ValueError(f"Assignments are missing person column: {person_col}")
    if label_col not in assignments.columns:
        raise ValueError(f"Assignments are missing label column: {label_col}")
    labels = assignments[[person_col, label_col]].copy()
    labels.columns = ["person_id", "cluster"]
    labels["person_id"] = labels["person_id"].map(_clean_id)
    labels["cluster"] = labels["cluster"].astype(str)
    labels = labels.dropna(subset=["person_id", "cluster"]).drop_duplicates("person_id")
    return labels


def _merge_feature_metadata(attributions: pd.DataFrame, metadata: pd.DataFrame | None) -> pd.DataFrame:
    if metadata is None or metadata.empty:
        return attributions
    metadata = metadata.copy()
    if "feature_id" not in metadata.columns:
        return attributions
    metadata["feature_id_clean"] = metadata["feature_id"].map(_clean_feature_id)
    result = attributions.copy()
    result["feature_id_clean"] = result["feature_id"].map(_clean_feature_id)
    result = result.merge(metadata.drop(columns=["feature_id"]), on="feature_id_clean", how="left")
    return result.drop(columns=["feature_id_clean"])


def _align_matrix_and_labels(matrix: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    matrix = matrix.copy()
    matrix.index = matrix.index.map(_clean_id)
    labels = labels.set_index("person_id").reindex(matrix.index)["cluster"]
    keep = labels.notna()
    if not keep.any():
        raise ValueError("No overlapping patients between feature matrix and cluster assignments")
    matrix = matrix.loc[keep]
    labels = labels.loc[keep].astype(str)
    if labels.nunique() < 2:
        raise ValueError("Need at least two cluster labels for supervised attribution")
    return matrix.astype(float), labels


def fit_logistic_model(
    matrix: pd.DataFrame,
    labels: pd.Series,
    random_seed: int = 42,
    c_value: float = 1.0,
) -> LogisticRegression:
    model = LogisticRegression(
        C=float(c_value),
        class_weight="balanced",
        max_iter=5000,
        solver="lbfgs",
        random_state=random_seed,
    )
    model.fit(matrix, labels)
    return model


def cross_validated_metrics(
    matrix: pd.DataFrame,
    labels: pd.Series,
    random_seed: int = 42,
    n_splits: int = 5,
    c_value: float = 1.0,
) -> dict[str, Any]:
    min_class = int(labels.value_counts().min())
    folds = max(2, min(int(n_splits), min_class))
    model = LogisticRegression(
        C=float(c_value),
        class_weight="balanced",
        max_iter=5000,
        solver="lbfgs",
        random_state=random_seed,
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_seed)
    predicted = cross_val_predict(model, matrix, labels, cv=cv, n_jobs=None)
    return {
        "cv_folds": folds,
        "cv_accuracy": float(accuracy_score(labels, predicted)),
        "cv_balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "cv_macro_f1": float(f1_score(labels, predicted, average="macro")),
    }


def linear_shap_attributions(
    matrix: pd.DataFrame,
    labels: pd.Series,
    model: LogisticRegression,
) -> pd.DataFrame:
    """Compute class-specific linear SHAP attributions.

    For a linear model, SHAP values relative to the observed cohort mean are
    coef[class, feature] * (feature_value - mean_feature_value). This avoids a
    runtime dependency on the optional `shap` package while preserving the
    post hoc linear attribution used for manuscript reporting.
    """
    values = matrix.to_numpy(dtype=float)
    background_mean = values.mean(axis=0)
    mean_abs_deviation = np.abs(values - background_mean).mean(axis=0)
    feature_ids = matrix.columns.astype(str).to_numpy()

    rows: list[dict[str, Any]] = []
    classes = model.classes_.astype(str)
    coefficients = model.coef_
    if len(classes) == 2 and coefficients.shape[0] == 1:
        coefficients = np.vstack([-coefficients[0], coefficients[0]])
    for class_index, cluster in enumerate(classes):
        in_class = (labels.to_numpy(dtype=str) == cluster)
        rest = ~in_class
        coef = coefficients[class_index]
        class_mean = values[in_class].mean(axis=0)
        rest_mean = values[rest].mean(axis=0) if rest.any() else np.zeros_like(class_mean)
        class_abs_deviation = np.abs(values[in_class] - background_mean).mean(axis=0)
        mean_shap_in_class = coef * (class_mean - background_mean)
        mean_shap_rest = coef * (rest_mean - background_mean)
        mean_abs_shap_all = np.abs(coef) * mean_abs_deviation
        mean_abs_shap_in_class = np.abs(coef) * class_abs_deviation
        for idx, feature_id in enumerate(feature_ids):
            mean_shap = float(mean_shap_in_class[idx])
            prevalence_difference = float(class_mean[idx] - rest_mean[idx])
            if mean_shap >= 0 and prevalence_difference >= 0:
                support_pattern = "presence_supports_cluster"
            elif mean_shap >= 0 and prevalence_difference < 0:
                support_pattern = "relative_absence_supports_cluster"
            elif mean_shap < 0 and prevalence_difference >= 0:
                support_pattern = "presence_opposes_cluster"
            else:
                support_pattern = "relative_absence_opposes_cluster"
            rows.append(
                {
                    "cluster": cluster,
                    "feature_id": feature_id,
                    "coefficient": float(coef[idx]),
                    "background_mean": float(background_mean[idx]),
                    "cluster_prevalence": float(class_mean[idx]),
                    "rest_prevalence": float(rest_mean[idx]),
                    "prevalence_difference": prevalence_difference,
                    "mean_shap_in_cluster": mean_shap,
                    "mean_shap_rest": float(mean_shap_rest[idx]),
                    "mean_abs_shap_all": float(mean_abs_shap_all[idx]),
                    "mean_abs_shap_in_cluster": float(mean_abs_shap_in_class[idx]),
                    "direction": "positive" if mean_shap >= 0 else "negative",
                    "support_pattern": support_pattern,
                    "cluster_patients": int(in_class.sum()),
                }
            )
    result = pd.DataFrame(rows)
    return result.sort_values(["cluster", "mean_abs_shap_in_cluster"], ascending=[True, False])


def methods_text(model_name: str, n_patients: int, n_features: int, n_clusters: int) -> str:
    return (
        "# Post Hoc SHAP Methods Text\n\n"
        "To identify Phecodes contributing to the interpretation of the final multimorbidity clusters, "
        "we performed a post hoc supervised feature-attribution analysis. "
        f"A {model_name} model was trained using the patient-by-Phecode feature matrix "
        f"({n_patients:,} patients and {n_features:,} Phecodes) as input and the fixed "
        f"Leiden-derived A-E cluster labels ({n_clusters} classes) as the target. "
        "Class-specific linear SHAP values were computed relative to the cohort background mean "
        "to estimate the contribution of each Phecode to each cluster signature. "
        "Positive SHAP values increased support for a given cluster label, whereas negative "
        "SHAP values reduced support for that label. Relative absence was identified when a "
        "positive SHAP contribution coincided with lower Phecode prevalence in the target cluster "
        "than in the remaining cohort.\n\n"
        "This supervised attribution analysis was performed after unsupervised cluster discovery. "
        "SHAP values were used only to support clinical interpretation of cluster-specific, shared, "
        "and relatively absent multimorbidity features; they were not used to construct PCA embeddings, "
        "the k-nearest-neighbor graph, Leiden communities, or patient cluster assignments.\n"
    )


def run_posthoc_shap(
    matrix_path: str | Path,
    assignments_path: str | Path,
    out_dir: str | Path,
    person_col: str = "person_id",
    label_col: str = "cluster",
    feature_metadata_path: str | Path | None = None,
    random_seed: int = 42,
    top_n: int = 25,
    c_value: float = 1.0,
) -> dict[str, Any]:
    out_dir = ensure_dir(out_dir)
    matrix = load_feature_matrix(matrix_path)
    labels = load_fixed_labels(assignments_path, person_col=person_col, label_col=label_col)
    matrix, label_series = _align_matrix_and_labels(matrix, labels)
    model = fit_logistic_model(matrix, label_series, random_seed=random_seed, c_value=c_value)
    metrics = cross_validated_metrics(matrix, label_series, random_seed=random_seed, c_value=c_value)

    attributions = linear_shap_attributions(matrix, label_series, model)
    metadata = load_feature_metadata(feature_metadata_path) if feature_metadata_path else pd.DataFrame()
    attributions = _merge_feature_metadata(attributions, metadata)

    positive = (
        attributions[attributions["mean_shap_in_cluster"] > 0]
        .sort_values(["cluster", "mean_shap_in_cluster"], ascending=[True, False])
        .groupby("cluster", group_keys=False)
        .head(top_n)
    )
    absent = (
        attributions[attributions["mean_shap_in_cluster"] < 0]
        .sort_values(["cluster", "mean_shap_in_cluster"], ascending=[True, True])
        .groupby("cluster", group_keys=False)
        .head(top_n)
    )
    presence_support = (
        attributions[attributions["support_pattern"] == "presence_supports_cluster"]
        .sort_values(["cluster", "mean_shap_in_cluster"], ascending=[True, False])
        .groupby("cluster", group_keys=False)
        .head(top_n)
    )
    absence_support = (
        attributions[attributions["support_pattern"] == "relative_absence_supports_cluster"]
        .sort_values(["cluster", "mean_shap_in_cluster"], ascending=[True, False])
        .groupby("cluster", group_keys=False)
        .head(top_n)
    )
    safe_to_csv(attributions, out_dir / "linear_shap_feature_attributions.csv")
    safe_to_csv(positive, out_dir / "top_positive_shap_features.csv")
    safe_to_csv(absent, out_dir / "top_absent_shap_features.csv")
    safe_to_csv(presence_support, out_dir / "top_presence_supporting_shap_features.csv")
    safe_to_csv(absence_support, out_dir / "top_relative_absence_supporting_shap_features.csv")

    metrics.update(
        {
            "model": "multiclass_l2_logistic_regression",
            "attribution": "linear_shap_closed_form",
            "n_patients": int(matrix.shape[0]),
            "n_features": int(matrix.shape[1]),
            "n_clusters": int(label_series.nunique()),
            "classes": list(model.classes_.astype(str)),
            "top_n": int(top_n),
            "c_value": float(c_value),
            "random_seed": int(random_seed),
            "matrix_path": str(matrix_path),
            "assignments_path": str(assignments_path),
            "label_col": label_col,
            "person_col": person_col,
        }
    )
    write_json(metrics, out_dir / "posthoc_shap_metrics.json")
    text = methods_text(
        "multiclass L2-regularized logistic regression",
        int(matrix.shape[0]),
        int(matrix.shape[1]),
        int(label_series.nunique()),
    )
    (out_dir / "posthoc_shap_methods_text.md").write_text(text, encoding="utf-8")
    return {
        "attributions": str(out_dir / "linear_shap_feature_attributions.csv"),
        "top_positive": str(out_dir / "top_positive_shap_features.csv"),
        "top_absent": str(out_dir / "top_absent_shap_features.csv"),
        "top_presence_supporting": str(out_dir / "top_presence_supporting_shap_features.csv"),
        "top_relative_absence_supporting": str(out_dir / "top_relative_absence_supporting_shap_features.csv"),
        "metrics": str(out_dir / "posthoc_shap_metrics.json"),
        "methods_text": str(out_dir / "posthoc_shap_methods_text.md"),
        **metrics,
    }
