#!/usr/bin/env python3
"""Apply a saved CP multimorbidity classifier to new patients.

Input: one row per patient-diagnosis, in long format, with columns for the patient
identifier and the Phecode (CSV or parquet):

    person_id,phecode
    P001,345
    P001,480
    P002,714.1

Phecodes the model doesn't use are ignored; model Phecodes that never appear for a patient
count as "not recorded". A patient with no model Phecode at all gets an empty prediction,
because the model would otherwise return its baseline class with high confidence.

Output (CSV): person_id, predicted class, one probability column per class, the top
probability, a low-confidence flag, and how many model Phecodes the patient has.
A coverage report is printed: Phecodes the model expects but that never appear in the
input usually mean a vocabulary-mapping problem at the site.

Only coefficients.csv is used, so this matches the R version (apply_model.R) exactly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def canonical_phecode(value: object) -> str:
    text = str(value).strip().removeprefix("phe_").replace("_", ".")
    try:
        return f"{float(text):g}"
    except ValueError:
        return text


def load_long(path: Path, person_col: str, phecode_col: str) -> pd.DataFrame:
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype=str)
    frame = frame[[person_col, phecode_col]].dropna()
    frame.columns = ["person_id", "phecode"]
    frame["person_id"] = frame["person_id"].astype(str)
    frame["phecode"] = frame["phecode"].map(canonical_phecode)
    frame = frame[~frame["phecode"].isin(["", "nan", "NaN"])]
    return frame.drop_duplicates()


def predict(model_dir: Path, long: pd.DataFrame, low_confidence: float) -> tuple[pd.DataFrame, dict]:
    coef = pd.read_csv(model_dir / "coefficients.csv", dtype={"phecode": str}).set_index("phecode")
    intercept = coef.loc["(intercept)"].to_numpy(dtype=float)
    weights = coef.drop(index="(intercept)")
    weights.index = weights.index.map(canonical_phecode)
    classes = list(weights.columns)

    long = long.reset_index(drop=True)
    persons = pd.Index(sorted(long["person_id"].unique()), name="person_id")
    hits = long[long["phecode"].isin(weights.index)]
    x = pd.crosstab(hits["person_id"], hits["phecode"]).reindex(index=persons, columns=weights.index, fill_value=0)
    x = (x > 0).astype(float)

    scores = x.to_numpy() @ weights.to_numpy(dtype=float) + intercept
    scores -= scores.max(axis=1, keepdims=True)
    proba = np.exp(scores)
    proba /= proba.sum(axis=1, keepdims=True)

    result = pd.DataFrame(proba, index=persons, columns=[f"p_{c}" for c in classes])
    result.insert(0, "predicted", [classes[i] for i in proba.argmax(axis=1)])
    result["top_probability"] = proba.max(axis=1)
    result["low_confidence"] = result["top_probability"] < low_confidence
    result["n_model_phecodes"] = x.sum(axis=1).astype(int).to_numpy()
    empty = result["n_model_phecodes"] == 0
    result.loc[empty, ["predicted", "top_probability", *(f"p_{c}" for c in classes)]] = np.nan
    result.loc[empty, "low_confidence"] = True

    seen = set(long["phecode"])
    coverage = {
        "patients": int(len(persons)),
        "model_phecodes": int(len(weights)),
        "model_phecodes_seen_in_input": int(sum(p in seen for p in weights.index)),
        "patients_with_no_model_phecodes": int(empty.sum()),
        "share_low_confidence": float(result.loc[~empty, "low_confidence"].mean()),
        "predicted_distribution": result["predicted"].value_counts(normalize=True).round(4).sort_index().to_dict(),
    }
    return result.reset_index(), coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path, help="Folder with coefficients.csv (e.g. models/ae_classifier_v1)")
    parser.add_argument("--input", required=True, type=Path, help="Long-format CSV/parquet of person_id, phecode")
    parser.add_argument("--out", required=True, type=Path, help="Output CSV of predictions")
    parser.add_argument("--person-col", default="person_id")
    parser.add_argument("--phecode-col", default="phecode")
    parser.add_argument("--low-confidence", type=float, default=0.5, help="Flag predictions with top probability below this")
    args = parser.parse_args()

    long = load_long(args.input, args.person_col, args.phecode_col)
    result, coverage = predict(args.model, long, args.low_confidence)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"wrote {len(result)} predictions to {args.out}")
    for key, value in coverage.items():
        print(f"  {key}: {value}")
    if coverage["patients_with_no_model_phecodes"]:
        print("  NOTE: patients with no model Phecode have an empty prediction; leave them out of cluster counts.")
    if coverage["model_phecodes_seen_in_input"] < 0.5 * coverage["model_phecodes"]:
        print("  WARNING: fewer than half of the model's Phecodes appear in the input; check the vocabulary mapping.")


if __name__ == "__main__":
    main()
