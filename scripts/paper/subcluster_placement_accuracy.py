#!/usr/bin/env python3
"""How accurately can a patient's diagnosis signature place them in A-E, GMFCS, or the 25 subclusters?

Paper-facing experiment. For each target (A-E cluster, GMFCS level I-V, and the 25
A-E x GMFCS subclusters), fit an L2-regularized multinomial logistic regression on the
binary Phecode matrix and score out-of-fold predictions from stratified 5-fold
cross-validation. The regularization strength is chosen inside each training fold.

Notes for interpretation:
- A-E labels were derived from these same diagnosis features, so A-E accuracy measures
  how reproducibly a patient can be re-assigned to their cluster from codes, not an
  independent validation of the clusters.
- GMFCS is never used as a feature, so GMFCS accuracy is a genuine out-of-sample
  prediction of motor function level from diagnosis codes.
- For the 25-bin target, errors are decomposed into whether the A-E part and the GMFCS
  part of the predicted bin were right.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

GMFCS_ORDER = ["I", "II", "III", "IV", "V"]


def _load_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def out_of_fold_probabilities(x: np.ndarray, y: np.ndarray, n_splits: int, seed: int, cs: list[float]):
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes)))
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    chosen_c = []
    for train, test in folds.split(x, y):
        model = LogisticRegressionCV(
            Cs=cs,
            cv=3,
            l1_ratios=[0.0],
            solver="lbfgs",
            max_iter=5000,
            scoring="neg_log_loss",
            n_jobs=-1,
            use_legacy_attributes=False,
        )
        model.fit(x[train], y[train])
        column_index = [list(classes).index(c) for c in model.classes_]
        proba[np.ix_(test, column_index)] = model.predict_proba(x[test])
        chosen_c.append(float(np.ravel(model.C_)[0]))
    return classes, proba, chosen_c


def score(y: np.ndarray, classes: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    order = np.argsort(-proba, axis=1)
    pred = classes[order[:, 0]]
    top2 = np.array([y[i] in classes[order[i, :2]] for i in range(len(y))])
    top3 = np.array([y[i] in classes[order[i, :3]] for i in range(len(y))])
    shares = pd.Series(y).value_counts(normalize=True)
    return {
        "n_classes": int(len(classes)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "top2_accuracy": float(top2.mean()),
        "top3_accuracy": float(top3.mean()),
        "majority_class_baseline": float(shares.max()),
        "random_guess_baseline": float((shares**2).sum()),
    }, pred


def run(args: argparse.Namespace) -> None:
    variance = _load_module("ae_explained_variance_by_prevalence")
    association = _load_module("ae_gmfcs_association")
    from cp_phenotype.cluster import load_feature_matrix

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = association.load_supplement(Path(args.supplement))
    matrix = load_feature_matrix(args.matrix)
    matrix.index = matrix.index.map(variance.clean_person_id)
    matrix = (matrix > 0).astype(float)
    common = matrix.index.intersection(labels.index)
    matrix, labels = matrix.loc[common], labels.loc[common]
    prevalence = matrix.sum(axis=0)
    matrix = matrix.loc[:, prevalence[prevalence >= args.threshold].index]
    x = matrix.to_numpy()

    targets = {
        "A-E cluster": labels["Cluster"].to_numpy(),
        "GMFCS level": labels["GMFCS"].to_numpy(),
        "A-E x GMFCS subcluster": (labels["Cluster"] + "_" + labels["GMFCS"]).to_numpy(),
    }
    rows, predictions = [], pd.DataFrame(index=common)
    for name, y in targets.items():
        classes, proba, chosen_c = out_of_fold_probabilities(x, y, args.folds, args.random_seed, args.cs)
        metrics, pred = score(y, classes, proba)
        metrics.update({"target": name, "chosen_C_per_fold": chosen_c})
        rows.append(metrics)
        predictions[f"{name} | true"] = y
        predictions[f"{name} | predicted"] = pred
        print(f"{name}: accuracy {metrics['accuracy']:.3f} (majority baseline {metrics['majority_class_baseline']:.3f})", flush=True)

    # Decompose 25-bin predictions into their A-E and GMFCS parts.
    true25 = pd.Series(targets["A-E x GMFCS subcluster"]).str.split("_", expand=True)
    pred25 = pd.Series(predictions["A-E x GMFCS subcluster | predicted"].to_numpy()).str.split("_", expand=True)
    ae_right = (true25[0] == pred25[0]).to_numpy()
    gm_right = (true25[1] == pred25[1]).to_numpy()
    gm_distance = np.abs(
        true25[1].map(GMFCS_ORDER.index).to_numpy() - pred25[1].map(GMFCS_ORDER.index).to_numpy()
    )
    decomposition = {
        "both_correct": float((ae_right & gm_right).mean()),
        "ae_correct_gmfcs_wrong": float((ae_right & ~gm_right).mean()),
        "ae_wrong_gmfcs_correct": float((~ae_right & gm_right).mean()),
        "both_wrong": float((~ae_right & ~gm_right).mean()),
        "gmfcs_within_one_level": float((gm_distance <= 1).mean()),
    }
    gm_pred = pd.Series(predictions["GMFCS level | predicted"].to_numpy())
    gm_true = pd.Series(targets["GMFCS level"])
    gm_within_one = float(
        (np.abs(gm_true.map(GMFCS_ORDER.index) - gm_pred.map(GMFCS_ORDER.index)) <= 1).mean()
    )
    for row in rows:
        if row["target"] == "GMFCS level":
            row["within_one_level_accuracy"] = gm_within_one

    summary = pd.DataFrame(rows)[
        [
            "target",
            "n_classes",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "top2_accuracy",
            "top3_accuracy",
            "majority_class_baseline",
            "random_guess_baseline",
            "chosen_C_per_fold",
        ]
        + (["within_one_level_accuracy"] if any("within_one_level_accuracy" in r for r in rows) else [])
    ]
    summary.to_csv(out_dir / "placement_accuracy.csv", index=False)
    predictions.to_csv(out_dir / "out_of_fold_predictions.csv")
    pd.crosstab(
        pd.Series(targets["GMFCS level"], name="true GMFCS"), gm_pred.rename("predicted GMFCS")
    ).to_csv(out_dir / "gmfcs_confusion.csv")
    meta = {
        "matrix": str(args.matrix),
        "prevalence_threshold_patients": args.threshold,
        "n_patients": int(x.shape[0]),
        "n_features": int(x.shape[1]),
        "folds": args.folds,
        "random_seed": args.random_seed,
        "C_grid": args.cs,
        "subcluster_error_decomposition": decomposition,
        "gmfcs_within_one_level_accuracy": gm_within_one,
    }
    (out_dir / "placement_accuracy.json").write_text(
        json.dumps({"meta": meta, "results": rows}, indent=2), encoding="utf-8"
    )

    pct = lambda v: f"{v:.1%}"  # noqa: E731
    md = [
        "# Placement Accuracy From Diagnosis Signatures",
        "",
        f"Multinomial L2 logistic regression on {x.shape[1]} binary Phecodes (present in >= {args.threshold} patients), "
        f"{x.shape[0]:,} patients, stratified {args.folds}-fold cross-validation (out-of-fold predictions; C tuned inside each training fold).",
        "",
        "| Target | Classes | Accuracy | Balanced accuracy | Macro-F1 | Top-2 | Top-3 | Majority baseline | Random-guess baseline |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        md.append(
            f"| {r['target']} | {r['n_classes']} | {pct(r['accuracy'])} | {pct(r['balanced_accuracy'])} | {r['macro_f1']:.3f} | "
            f"{pct(r['top2_accuracy'])} | {pct(r['top3_accuracy'])} | {pct(r['majority_class_baseline'])} | {pct(r['random_guess_baseline'])} |"
        )
    md += [
        "",
        f"GMFCS predicted within one level: {pct(gm_within_one)}.",
        "",
        "## 25-subcluster errors, by component",
        "",
        f"- Both A-E and GMFCS correct: {pct(decomposition['both_correct'])}",
        f"- A-E correct, GMFCS wrong: {pct(decomposition['ae_correct_gmfcs_wrong'])}",
        f"- A-E wrong, GMFCS correct: {pct(decomposition['ae_wrong_gmfcs_correct'])}",
        f"- Both wrong: {pct(decomposition['both_wrong'])}",
        f"- GMFCS part within one level: {pct(decomposition['gmfcs_within_one_level'])}",
        "",
        "A-E labels were derived from these diagnosis features, so A-E accuracy reflects how reproducibly a patient is",
        "re-assigned from codes, not independent validation. GMFCS is never a feature, so its accuracy is out-of-sample.",
        "",
    ]
    (out_dir / "placement_accuracy.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", default=root / "data/original_reference/cluster/cp_cluster_sup_v4.csv")
    parser.add_argument("--matrix", default=root / "data/processed/reference_rebuild/feature_matrix.parquet")
    parser.add_argument("--threshold", type=int, default=50)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cs", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--out", default=root / "outputs/reports/subcluster_placement_accuracy")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
