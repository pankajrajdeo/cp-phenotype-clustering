#!/usr/bin/env python3
"""Apply the frozen models to CP children in the CCHMC PEDSnet copy who are NOT in the paper cohort.

These children were never seen by either model in any form. Many have no recorded GMFCS
level (the paper required one), so the GMFCS model predicts it, and the A-E model assigns
a cluster. For new children who do have a recorded GMFCS, the GMFCS prediction is checked
against it: a genuine out-of-sample test.

Steps: map every PEDSnet diagnosis to Phecode v1.2 -> drop children linked to the paper
cohort (official crosswalk, see build_id_pairs.py) -> keep children with >= 3 visits and
at least one model Phecode -> predict GMFCS and A-E -> profile each cluster (size, GMFCS
mix, mortality) separately for children with and without a recorded GMFCS.

Aggregates only are written (outputs/reports/pedsnet_new_children/); groups under
--min-cell children are suppressed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLUSTERS = ["A", "B", "C", "D", "E"]
GMFCS = ["I", "II", "III", "IV", "V"]
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V"}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile(frame: pd.DataFrame, gm_col: str, min_cell: int) -> pd.DataFrame:
    out = pd.DataFrame({
        "n": frame["cluster"].value_counts().reindex(CLUSTERS).fillna(0).astype(int),
        "share_pct": (frame["cluster"].value_counts(normalize=True).reindex(CLUSTERS) * 100).round(1),
        "gmfcs_iv_v_pct": (frame.groupby("cluster")[gm_col].apply(lambda g: g.isin(["IV", "V"]).mean()) * 100)
        .reindex(CLUSTERS).round(1),
        "mortality_pct": (frame.groupby("cluster")["death"].mean() * 100).reindex(CLUSTERS).round(1),
        "median_phecodes": frame.groupby("cluster")["n_model_phecodes"].median().reindex(CLUSTERS),
    })
    small = out["n"] < min_cell
    out = out.astype(object)
    out.loc[small] = np.nan
    out.loc[small, "n"] = f"<{min_cell}"
    return out


def run(args: argparse.Namespace) -> None:
    from cp_phenotype.phecodes import load_phecode_map, map_diagnoses_to_phecodes

    apply = _load(ROOT / "scripts/model/apply_model.py", "apply_model")
    linkmod = _load(ROOT / "scripts/pedsnet/link_and_compare.py", "link_and_compare")
    out_dir = ROOT / "outputs/reports/pedsnet_new_children"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. all PEDSnet diagnoses -> Phecodes
    dx = pd.read_parquet(ROOT / "data/raw/cchmc_pedsnet/diagnoses.parquet", columns=["person_id", "source_code", "vocabulary_id"])
    pmap = load_phecode_map(ROOT / "data/external/phecode/Phecode_map_v1_2_icd9_icd10cm.csv",
                            ROOT / "data/external/phecode/phecode_definitions1.2.csv")
    events, audit, _ = map_diagnoses_to_phecodes(dx, pmap)
    long = events[["person_id", "phecode"]].astype(str).drop_duplicates()
    long["phecode"] = long["phecode"].map(apply.canonical_phecode)

    # 2. cohort, linkage to the paper, exclusions
    coh = pd.read_parquet(ROOT / "data/raw/cchmc_pedsnet/cohort.parquet")
    coh["person_id"] = coh["person_id"].astype(str)
    linked = set(linkmod.load_pairs(args.id_pairs, linkmod.load_labels().index, pd.Index(coh["person_id"]))["ped_id"])

    deaths = set(pd.read_parquet(ROOT / "data/raw/cchmc_pedsnet/deaths.parquet")["person_id"].astype(str))
    info = coh.set_index("person_id")
    info["gmfcs"] = info["gmfcs_level"].map(lambda v: ROMAN.get(int(float(v))) if pd.notna(v) else None)
    counts = {"pedsnet_cp_children": int(len(info)), "linked_to_paper": int(len(linked))}
    new_ids = info.index[~info.index.isin(linked) & (pd.to_numeric(info["num_visits"], errors="coerce") >= 3)]
    counts["not_in_paper_with_3_visits"] = int(len(new_ids))
    long_new = long[long["person_id"].isin(new_ids)]

    # 3. predictions (children with no model Phecode get no prediction)
    ae, _ = apply.predict(ROOT / "models/ae_classifier_v1", long_new, 0.5)
    gm, _ = apply.predict(ROOT / "models/gmfcs_classifier_v1", long_new, 0.5)
    ae, gm = ae.set_index("person_id"), gm.set_index("person_id")
    keep = ae.index[ae["n_model_phecodes"] >= args.min_phecodes]
    frame = pd.DataFrame({
        "cluster": ae.loc[keep, "predicted"],
        "ae_confidence": ae.loc[keep, "top_probability"],
        "n_model_phecodes": ae.loc[keep, "n_model_phecodes"],
        "pred_gmfcs": gm.loc[keep, "predicted"],
        "gmfcs": info["gmfcs"].reindex(keep),
    })
    frame["death"] = frame.index.isin(deaths)
    frame["has_gmfcs"] = frame["gmfcs"].notna()
    counts["analysed"] = int(len(frame))
    counts["with_recorded_gmfcs"] = int(frame["has_gmfcs"].sum())
    counts["without_recorded_gmfcs"] = int((~frame["has_gmfcs"]).sum())

    # 4. out-of-sample GMFCS check
    g = frame[frame["has_gmfcs"]]
    idx = {k: i for i, k in enumerate(GMFCS)}
    gm_check = {
        "n": int(len(g)),
        "exact_accuracy": float((g["pred_gmfcs"] == g["gmfcs"]).mean()),
        "within_one_level": float((abs(g["pred_gmfcs"].map(idx) - g["gmfcs"].map(idx)) <= 1).mean()),
        "most_common_class_baseline": float(g["gmfcs"].value_counts(normalize=True).max()),
    }

    with_g = profile(g, "gmfcs", args.min_cell)
    without_g = profile(frame[~frame["has_gmfcs"]], "pred_gmfcs", args.min_cell)
    with_g.to_csv(out_dir / "profile_new_with_recorded_gmfcs.csv")
    without_g.to_csv(out_dir / "profile_new_without_gmfcs_predicted.csv")
    cross = pd.crosstab(frame["cluster"], frame["pred_gmfcs"]).reindex(index=CLUSTERS, columns=GMFCS, fill_value=0)
    cross.astype(object).where(cross >= args.min_cell, f"<{args.min_cell}").to_csv(out_dir / "cluster_by_predicted_gmfcs.csv")
    summary = {"counts": counts, "gmfcs_model_out_of_sample": gm_check,
               "share_low_confidence_ae": float((frame["ae_confidence"] < 0.5).mean()),
               "median_model_phecodes_with_gmfcs": float(g["n_model_phecodes"].median()),
               "median_model_phecodes_without_gmfcs": float(frame.loc[~frame["has_gmfcs"], "n_model_phecodes"].median()),
               "mapping_audit": audit.to_dict(orient="records")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "mapping_audit"}, indent=2))
    print("\nNew children WITH recorded GMFCS:\n", with_g)
    print("\nNew children WITHOUT GMFCS (GMFCS predicted):\n", without_g)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id-pairs", type=Path, default=ROOT / "data/reference/pedsnet_id_pairs.csv",
                        help="CSV of paper_id,ped_id from build_id_pairs.py")
    parser.add_argument("--min-phecodes", type=int, default=1, help="Children need at least this many model Phecodes")
    parser.add_argument("--min-cell", type=int, default=10)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
