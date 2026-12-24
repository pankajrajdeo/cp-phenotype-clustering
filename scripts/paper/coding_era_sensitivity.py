"""Coding-era sensitivity: do the A-E clusters depend on the ICD-9 to ICD-10 change?

Epic stores clinician-selected IMO terms and converts them to ICD through vendor
lookup tables that change over time. This script checks, on the dated diagnosis
extract of the reference cohort:

1. Whether historical entries were re-mapped: the share of ICD-10-CM rows dated
   before the 1 October 2015 transition (and ICD-9-CM rows after it).
2. Whether the same diagnosis term reaches the same Phecode under both
   vocabularies (terms recorded under ICD-9-CM and ICD-10-CM for the same child).
3. Whether cluster membership follows coding era (share of each child's codes
   that are ICD-9-CM), by cluster.
4. Whether the frozen A-E classifier gives the same cluster from ICD-9-era codes
   alone and from ICD-10-era codes alone, for children with records in both eras.

Groups smaller than --min-cell are suppressed in the by-cluster table.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
TRANSITION = pd.Timestamp("2015-10-01")


def load_apply_module():
    spec = importlib.util.spec_from_file_location("apply_model", ROOT / "scripts/model/apply_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cramers_v(table: pd.DataFrame) -> float:
    chi2 = chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--events", type=Path,
                        default=ROOT / "data/processed/rehab_cp_condition_dx_system_paper_ids/phecode_events.parquet")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/processed/paper_supplement/paper_labels.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models/ae_classifier_v1")
    parser.add_argument("--min-era-codes", type=int, default=5,
                        help="Distinct Phecodes a child needs in each era for the era-split comparison")
    parser.add_argument("--min-cell", type=int, default=40)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reports/coding_era_sensitivity")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    events = pd.read_parquet(args.events)
    events["person_id"] = events["person_id"].astype(str)
    labels = pd.read_csv(args.labels, dtype={"person_id": str}).set_index("person_id")["paper_cluster"]
    events = events[events["person_id"].isin(labels.index)]
    # The extract labels a code's vocabulary by its first character, so ICD-9 V and E codes arrive as ICD-10-CM.
    from cp_phenotype.phecodes import is_icd9_letter_code
    icd9 = events["source_code"].map(is_icd9_letter_code) | events["source_code"].astype(str).str.fullmatch(r"E\d{3}")
    events.loc[icd9, "vocabulary_id"] = "ICD9CM"
    is9 = events["vocabulary_id"].eq("ICD9CM")

    # 1. Re-mapping of historical entries
    remap = pd.DataFrame([
        {"check": "ICD-10-CM rows dated before 2015-10-01",
         "rows": int((~is9 & (events["diagnosis_date"] < TRANSITION)).sum()), "of": int((~is9).sum())},
        {"check": "ICD-9-CM rows dated on or after 2015-10-01",
         "rows": int((is9 & (events["diagnosis_date"] >= TRANSITION)).sum()), "of": int(is9.sum())},
    ])
    remap["share"] = remap["rows"] / remap["of"]

    # 2. Same term, both vocabularies: same Phecode?
    mapped = events.dropna(subset=["phecode"])
    sets = (mapped.groupby(["person_id", "source_name", "vocabulary_id"])["phecode"]
            .agg(lambda s: frozenset(s)).unstack())
    both = sets.dropna(subset=["ICD9CM", "ICD10CM"]) if {"ICD9CM", "ICD10CM"} <= set(sets.columns) else sets.iloc[:0]
    identical = both.apply(lambda r: r["ICD9CM"] == r["ICD10CM"], axis=1)
    overlap = both.apply(lambda r: bool(r["ICD9CM"] & r["ICD10CM"]), axis=1)
    term_summary = {
        "child_term_pairs_with_both_vocabularies": int(len(both)),
        "same_phecode_set": float(identical.mean()) if len(both) else float("nan"),
        "at_least_one_shared_phecode": float(overlap.mean()) if len(both) else float("nan"),
        "distinct_terms": int(both.index.get_level_values("source_name").nunique()),
    }
    changed = both[~identical].reset_index()
    if len(changed):
        changed["ICD9CM"] = changed["ICD9CM"].map(lambda s: ";".join(sorted(s)))
        changed["ICD10CM"] = changed["ICD10CM"].map(lambda s: ";".join(sorted(s)))
        top_changed = (changed.groupby(["source_name", "ICD9CM", "ICD10CM"]).size()
                       .rename("children").sort_values(ascending=False).reset_index())
        top_changed = top_changed[top_changed["children"] >= args.min_cell]
    else:
        top_changed = pd.DataFrame(columns=["source_name", "ICD9CM", "ICD10CM", "children"])

    # 3. Coding era by cluster
    per_child = events.assign(is9=is9).groupby("person_id").agg(
        codes=("source_code", "nunique"),
        icd9_share=("is9", "mean"),
        first_year=("diagnosis_date", lambda d: d.min().year),
    )
    per_child["era"] = np.select(
        [per_child["icd9_share"].eq(1), per_child["icd9_share"].eq(0)], ["ICD-9 only", "ICD-10 only"], "Both")
    per_child["cluster"] = labels.reindex(per_child.index)
    era_table = pd.crosstab(per_child["cluster"], per_child["era"])
    by_cluster = per_child.groupby("cluster").agg(
        children=("era", "size"),
        median_icd9_share=("icd9_share", "median"),
        pct_icd9_only=("era", lambda e: (e == "ICD-9 only").mean()),
        pct_icd10_only=("era", lambda e: (e == "ICD-10 only").mean()),
        pct_both=("era", lambda e: (e == "Both").mean()),
    )
    by_cluster.loc[by_cluster["children"] < args.min_cell, by_cluster.columns[1:]] = np.nan
    kw = kruskal(*[g["icd9_share"].to_numpy() for _, g in per_child.groupby("cluster")])
    ranks = per_child["icd9_share"].rank()
    eta2 = ranks.groupby(per_child["cluster"]).apply(lambda r: len(r) * (r.mean() - ranks.mean()) ** 2).sum() / (
        ((ranks - ranks.mean()) ** 2).sum())

    # 4. Frozen classifier on each era separately
    apply = load_apply_module()
    long = mapped[["person_id", "phecode", "vocabulary_id"]].copy()
    long["phecode"] = long["phecode"].map(apply.canonical_phecode)
    all_pred, _ = apply.predict(args.model, long[["person_id", "phecode"]].drop_duplicates(), 0.5)
    era_preds = {}
    for vocab, name in [("ICD9CM", "icd9"), ("ICD10CM", "icd10")]:
        part = long[long["vocabulary_id"].eq(vocab)][["person_id", "phecode"]].drop_duplicates()
        n = part.groupby("person_id")["phecode"].nunique()
        part = part[part["person_id"].isin(n[n >= args.min_era_codes].index)]
        pred, _ = apply.predict(args.model, part, 0.5)
        era_preds[name] = pred.set_index("person_id")["predicted"].dropna()
    common = era_preds["icd9"].index.intersection(era_preds["icd10"].index)
    p9, p10, ref = era_preds["icd9"][common], era_preds["icd10"][common], labels[common]
    full = all_pred.set_index("person_id")["predicted"].dropna()
    split = pd.DataFrame([
        {"comparison": "All codes vs published label", "children": len(full),
         "agreement": float((full == labels[full.index]).mean()), "ari": adjusted_rand_score(labels[full.index], full),
         "kappa": cohen_kappa_score(labels[full.index], full)},
        {"comparison": "ICD-9-era codes vs published label", "children": len(common),
         "agreement": float((p9 == ref).mean()), "ari": adjusted_rand_score(ref, p9), "kappa": cohen_kappa_score(ref, p9)},
        {"comparison": "ICD-10-era codes vs published label", "children": len(common),
         "agreement": float((p10 == ref).mean()), "ari": adjusted_rand_score(ref, p10), "kappa": cohen_kappa_score(ref, p10)},
        {"comparison": "ICD-9-era vs ICD-10-era prediction", "children": len(common),
         "agreement": float((p9 == p10).mean()), "ari": adjusted_rand_score(p9, p10), "kappa": cohen_kappa_score(p9, p10)},
    ])
    # Control: split the ICD-10 era in two at each child's median diagnosis date.
    # Same vocabulary, so any disagreement comes from partial records and age, not coding.
    ten = mapped[mapped["vocabulary_id"].eq("ICD10CM")][["person_id", "phecode", "diagnosis_date"]].copy()
    ten["phecode"] = ten["phecode"].map(apply.canonical_phecode)
    ten["late"] = ten["diagnosis_date"] > ten.groupby("person_id")["diagnosis_date"].transform("median")
    half_preds = {}
    for flag, name in [(False, "early"), (True, "late")]:
        part = ten[ten["late"].eq(flag)][["person_id", "phecode"]].drop_duplicates()
        n = part.groupby("person_id")["phecode"].nunique()
        part = part[part["person_id"].isin(n[n >= args.min_era_codes].index)]
        pred, _ = apply.predict(args.model, part, 0.5)
        half_preds[name] = pred.set_index("person_id")["predicted"].dropna()
    hc = half_preds["early"].index.intersection(half_preds["late"].index)
    he, hl = half_preds["early"][hc], half_preds["late"][hc]
    split = pd.concat([split, pd.DataFrame([{
        "comparison": "Control: early vs late ICD-10 half", "children": len(hc),
        "agreement": float((he == hl).mean()), "ari": adjusted_rand_score(he, hl), "kappa": cohen_kappa_score(he, hl)}])],
        ignore_index=True)
    per_cluster_split = pd.DataFrame({"cluster": ref, "same_both_eras": p9 == p10, "icd10_matches_label": p10 == ref})
    per_cluster_split = per_cluster_split.groupby("cluster").agg(
        children=("same_both_eras", "size"), same_cluster_both_eras=("same_both_eras", "mean"),
        icd10_era_matches_label=("icd10_matches_label", "mean"))
    per_cluster_split.loc[per_cluster_split["children"] < args.min_cell, per_cluster_split.columns[1:]] = np.nan

    remap.to_csv(args.out / "remapping_check.csv", index=False)
    top_changed.to_csv(args.out / "terms_with_changed_phecode.csv", index=False)
    by_cluster.to_csv(args.out / "coding_era_by_cluster.csv")
    split.to_csv(args.out / "era_split_classifier.csv", index=False)
    per_cluster_split.to_csv(args.out / "era_split_by_cluster.csv")
    summary = {
        "remapping": remap.to_dict("records"),
        "terms": term_summary,
        "era_vs_cluster": {"cramers_v": cramers_v(era_table), "kruskal_p_icd9_share": float(kw.pvalue),
                           "eta2_rank_icd9_share": float(eta2)},
        "era_split": split.to_dict("records"),
        "min_era_codes": args.min_era_codes,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print(by_cluster.round(3).to_string())
    print(per_cluster_split.round(3).to_string())


if __name__ == "__main__":
    main()
