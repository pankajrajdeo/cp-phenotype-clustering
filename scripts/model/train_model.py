#!/usr/bin/env python3
"""Train and save the portable CP multimorbidity classifiers.

Two supervised models are trained on the reference cohort:

- ae:    Phecodes -> published A-E multimorbidity cluster
- gmfcs: Phecodes -> GMFCS level I-V (GMFCS was never used to build the clusters)

Model: multinomial logistic regression with an L2 penalty on binary Phecode presence
(1 = recorded at any encounter). Only Phecodes recorded in at least --min-patients
children are used, so every weight is estimated from a reasonable number of children
and no weight describes a very small group.

Performance is estimated honestly before the final fit: stratified 5-fold
cross-validation with the regularization strength tuned inside each training fold.
The final model is then refit on all children with the same tuning procedure.

Each model is written to models/<target>_classifier_v<version>/ as:
  model.joblib       scikit-learn object (Python convenience copy; not committed)
  coefficients.csv   one row per Phecode plus an intercept row, one column per class
                     (all that is needed to apply the model in any language)
  features.csv       Phecode list with names, categories and training prevalence
  model_card.json    version, training data, preprocessing, performance, intended use, limits

The weights are aggregate model parameters: every feature is a Phecode recorded in at
least --min-patients training children, and no patient-level information is stored.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegressionCV

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {"ae": "Cluster", "gmfcs": "GMFCS"}


def _load(name: str):
    path = ROOT / "scripts" / "paper" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_phecode(value: object) -> str:
    """Canonical Phecode string: '010' -> '10', '250.20' -> '250.2'. Non-numeric codes are kept as text."""
    text = str(value).strip().removeprefix("phe_").replace("_", ".")
    try:
        return f"{float(text):g}"
    except ValueError:
        return text


def make_model(cs: list[float]) -> LogisticRegressionCV:
    return LogisticRegressionCV(
        Cs=cs, cv=3, l1_ratios=[0.0], solver="lbfgs", max_iter=5000,
        scoring="neg_log_loss", n_jobs=-1, use_legacy_attributes=False,
    )


def output_folder(parent: Path, target: str, version: str, overwrite: bool) -> Path:
    """The model's folder. Released models are protected: results depend on their exact weights."""
    folder = Path(parent) / f"{target}_classifier_v{version}"
    if folder.exists() and not overwrite:
        raise SystemExit(f"{folder} already exists. Use a new --version, or --overwrite to replace it.")
    return folder


def run(args: argparse.Namespace) -> None:
    folders = {t: output_folder(args.out, t, args.version, args.overwrite) for t in args.targets}
    placement = _load("subcluster_placement_accuracy")
    association = _load("ae_gmfcs_association")
    variance = _load("ae_explained_variance_by_prevalence")
    from cp_phenotype.cluster import load_feature_matrix

    labels = association.load_supplement(ROOT / "data/original_reference/cluster/cp_cluster_sup_v4.csv")
    matrix = load_feature_matrix(ROOT / "data/processed/reference_rebuild/feature_matrix.parquet")
    matrix.index = matrix.index.map(variance.clean_person_id)
    matrix = (matrix > 0).astype(np.uint8)
    ids = matrix.index.intersection(labels.index)
    matrix, labels = matrix.loc[ids], labels.loc[ids]
    # Keep real Phecodes only. The reference matrix also has a "NaN" column marking diagnoses that did not
    # map to any Phecode; its meaning depends on each site's coding, so it is not a portable feature.
    phecode_cols = [c for c in matrix.columns if str(c).replace(".", "", 1).isdigit()]
    prevalence = matrix[phecode_cols].sum(axis=0)
    keep = prevalence[prevalence >= args.min_patients].index
    x = matrix[keep].to_numpy(dtype=float)
    codes = [canonical_phecode(c) for c in keep]

    defs = pd.read_csv(ROOT / "data/external/phecode/phecode_definitions1.2.csv", dtype=str)
    names = {canonical_phecode(p): (n, c) for p, n, c in zip(defs["phecode"], defs["phenotype"], defs["category"])}

    for target in args.targets:
        y = labels[TARGETS[target]].to_numpy()
        classes, proba, chosen = placement.out_of_fold_probabilities(x, y, args.folds, args.seed, args.cs)
        cv_metrics, _ = placement.score(y, classes, proba)

        model = make_model(args.cs).fit(x, y)
        out = folders[target]
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out / "model.joblib")

        coef = pd.DataFrame(model.coef_.T, index=codes, columns=list(model.classes_))
        coef.loc["(intercept)"] = model.intercept_
        coef.index.name = "phecode"
        coef.to_csv(out / "coefficients.csv", float_format="%.8g")

        features = pd.DataFrame({
            "phecode": codes,
            "phenotype": [names.get(c, ("", ""))[0] for c in codes],
            "category": [names.get(c, ("", ""))[1] for c in codes],
            "training_prevalence": (prevalence[keep] / len(matrix)).round(4).to_numpy(),
        })
        features.to_csv(out / "features.csv", index=False)

        card = {
            "name": f"CP multimorbidity {target.upper()} classifier",
            "version": args.version,
            "created": date.today().isoformat(),
            "task": "Assign the published A-E multimorbidity cluster" if target == "ae"
                    else "Predict GMFCS level I-V from diagnoses",
            "classes": [str(c) for c in model.classes_],
            "model": "Multinomial logistic regression, L2 penalty (scikit-learn LogisticRegressionCV)",
            "chosen_C": float(np.ravel(model.C_)[0]),
            "training_data": {
                "cohort": "Children with cerebral palsy, recorded GMFCS, >= 3 encounters; single tertiary pediatric center",
                "n_children": int(len(matrix)),
                "class_counts": {str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
            },
            "input": {
                "vocabulary": "Phecode Map v1.2 (ICD-9-CM and ICD-10-CM)",
                "encoding": "binary: 1 if the Phecode was recorded at any encounter, else 0",
                "n_features": len(codes),
                "feature_rule": f"Phecodes recorded in at least {args.min_patients} training children; "
                                "the clustering matrix's 'unmapped diagnosis' indicator (NaN) is excluded",
                "missing_phecodes": "treated as 0 (not recorded)",
            },
            "cross_validated_performance": {
                "procedure": f"stratified {args.folds}-fold, regularization tuned inside each training fold",
                **{k: round(float(v), 4) for k, v in cv_metrics.items()},
            },
            "intended_use": "Research: apply the A-E (or GMFCS) model to other CP cohorts, e.g. PEDSnet sites, "
                            "and compare cluster signatures, GMFCS mix and outcomes. Not for clinical decisions.",
            "limitations": [
                "Trained at one center; coding practices elsewhere may shift predictions.",
                "A-E labels were derived from the same diagnoses, so A-E accuracy reflects re-assignment consistency.",
                "Cluster boundaries are soft: about one-third of training children sit between clusters.",
                "Inputs must be Phecodes from the same map version; other vocabularies need mapping first.",
            ],
            "governance": "Weights are aggregate model parameters derived from controlled data; "
                          "share outside the institution only with research-administration approval.",
            "software": {"python": "3.11", "scikit-learn": sklearn.__version__},
        }
        (out / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        print(f"{target}: {len(codes)} features, CV accuracy {cv_metrics['accuracy']:.3f} "
              f"(balanced {cv_metrics['balanced_accuracy']:.3f}), C={card['chosen_C']} -> {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    parser.add_argument("--min-patients", type=int, default=50)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cs", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--version", required=True, help="Version number of the new models, e.g. 2")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing version")
    parser.add_argument("--out", default=ROOT / "models", help="Parent folder for the model folders")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
