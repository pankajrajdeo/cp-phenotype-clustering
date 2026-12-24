#!/usr/bin/env python3
"""Compare A-E assignments child by child between the paper cohort and the CCHMC PEDSnet copy.

Both cohorts come from the same hospital but use different person identifiers. Children are
linked with the official crosswalk (build_id_pairs.py). Link quality is checked on fields NOT
used for linking: first-visit dates, GMFCS agreement, and the overlap (Jaccard) of the two
records' Phecode sets, compared with random pairs.

For linked children, the paper A-E label is compared with:
  1. the frozen A-E classifier (scripts/model) applied to the child's PEDSnet Phecodes
  2. clustering the PEDSnet cohort again from scratch, repeated with several random seeds
     because a single run is not representative

Only aggregate results are written (outputs/reports/pedsnet_linkage/). Dates and
identifiers are used in memory only and never written out.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
CLUSTERS = ["A", "B", "C", "D", "E"]
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V"}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ID_PAIRS = ROOT / "data/reference/pedsnet_id_pairs.csv"


def load_labels() -> pd.DataFrame:
    """Published cluster and GMFCS level of every paper child, indexed by paper ID."""
    return _load(ROOT / "scripts/paper/ae_gmfcs_association.py", "assoc").load_supplement(
        ROOT / "data/original_reference/cluster/cp_cluster_sup_v4.csv")


def load_pairs(path: Path, paper_ids: pd.Index, ped_ids: pd.Index) -> pd.DataFrame:
    """One PEDSnet ID per paper child, limited to children present in both sources."""
    if not Path(path).exists():
        raise SystemExit(f"{path} not found. Create it with: python scripts/pedsnet/build_id_pairs.py")
    pairs = pd.read_csv(path, dtype=str)[["paper_id", "ped_id"]]
    pairs = pairs[pairs["paper_id"].isin(paper_ids) & pairs["ped_id"].isin(ped_ids)]
    return pairs.drop_duplicates("paper_id").drop_duplicates("ped_id").reset_index(drop=True)


def recluster(seed: int) -> pd.Series:
    """Cluster the PEDSnet cohort from scratch with the paper's settings and the given seed."""
    from dataclasses import replace

    from cp_phenotype.cli import load_config, settings_from_config
    from cp_phenotype.cluster import run_clustering

    config, _ = load_config(ROOT / "configs/cchmc.yaml")
    with tempfile.TemporaryDirectory() as folder:
        run_clustering(ROOT / "data/processed/cchmc_pedsnet/feature_matrix.parquet", folder,
                       replace(settings_from_config(config), random_seed=seed))
        result = pd.read_csv(Path(folder) / "cluster_assignments_target5.csv", dtype={"person_id": str})
    return result.set_index("person_id")["cluster"]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else np.nan


def run(args: argparse.Namespace) -> None:
    apply = _load(ROOT / "scripts/model/apply_model.py", "apply_model")
    out_dir = ROOT / "outputs/reports/pedsnet_linkage"
    out_dir.mkdir(parents=True, exist_ok=True)

    sup = load_labels()
    demo = pd.read_csv(ROOT / "data/original_reference/cluster/cp_demo_subtype.csv", dtype=str,
                       usecols=["PERSON_ID", "FIRST_VISIT_DATETIME"])
    paper_first = pd.Series(pd.to_datetime(demo["FIRST_VISIT_DATETIME"], errors="coerce").dt.normalize().to_numpy(),
                            index=demo["PERSON_ID"].str.strip())
    coh = pd.read_parquet(ROOT / "data/raw/cchmc_pedsnet/cohort.parquet")
    ped = pd.DataFrame({
        "ped_id": coh["person_id"].astype(str),
        "first_visit": pd.to_datetime(coh["first_visit_date"], errors="coerce").dt.normalize(),
        "gmfcs": coh["gmfcs_level"].map(lambda v: ROMAN.get(int(float(v))) if pd.notna(v) else None),
    }).set_index("ped_id")

    links = load_pairs(args.id_pairs, sup.index, ped.index)
    gap = paper_first.reindex(links["paper_id"]).to_numpy() - ped["first_visit"].reindex(links["ped_id"]).to_numpy()
    links["gap"] = pd.Series(pd.to_timedelta(gap)).abs().dt.days
    links["paper_cluster"] = sup.loc[links["paper_id"], "Cluster"].to_numpy()
    links["paper_gmfcs"] = sup.loc[links["paper_id"], "GMFCS"].to_numpy()
    links["ped_gmfcs"] = ped.loc[links["ped_id"], "gmfcs"].to_numpy()

    # Link quality: Phecode-set overlap for linked pairs vs random pairs (fields not used for linking)
    from cp_phenotype.cluster import load_feature_matrix
    variance = _load(ROOT / "scripts/paper/ae_explained_variance_by_prevalence.py", "variance")
    pm = load_feature_matrix(ROOT / "data/processed/reference_rebuild/feature_matrix.parquet")
    pm.index = pm.index.map(variance.clean_person_id)
    pm.columns = [apply.canonical_phecode(c) for c in pm.columns]
    qm = pd.read_parquet(ROOT / "data/processed/cchmc_pedsnet/feature_matrix.parquet")
    if "person_id" in qm.columns:
        qm = qm.set_index("person_id")
    qm.index = qm.index.astype(str)
    qm.columns = [apply.canonical_phecode(c) for c in qm.columns]
    shared = sorted(set(pm.columns) & set(qm.columns) - {"nan"})
    pset = {i: set(np.array(shared)[pm.loc[i, shared].to_numpy() > 0]) for i in links["paper_id"] if i in pm.index}
    in_q = links["ped_id"].isin(qm.index)
    qset = {i: set(np.array(shared)[qm.loc[i, shared].to_numpy() > 0]) for i in links.loc[in_q, "ped_id"]}
    links["jaccard"] = [jaccard(pset.get(a, set()), qset[b]) if b in qset else np.nan
                        for a, b in zip(links["paper_id"], links["ped_id"])]
    rng = np.random.default_rng(0)
    valid = links.dropna(subset=["jaccard"])
    shuffled = rng.permutation(valid["ped_id"].to_numpy())
    random_j = np.array([jaccard(pset.get(a, set()), qset[b]) for a, b in zip(valid["paper_id"], shuffled)])
    gm_known = links.dropna(subset=["ped_gmfcs"])

    # Child-level comparison for linked children present in the PEDSnet model input
    long = qm.stack()
    long = long[long > 0].reset_index()
    long.columns = ["person_id", "phecode", "v"]
    pred, _ = apply.predict(ROOT / "models/ae_classifier_v1", long[["person_id", "phecode"]], 0.5)
    pred = pred.set_index("person_id")["predicted"].dropna()
    comp = valid[valid["ped_id"].isin(pred.index)].copy()
    comp["model"] = pred.loc[comp["ped_id"]].to_numpy()
    confusion = pd.crosstab(comp["paper_cluster"], comp["model"]).reindex(index=CLUSTERS, columns=CLUSTERS, fill_value=0)
    per_cluster = (comp["paper_cluster"] == comp["model"]).groupby(comp["paper_cluster"]).mean().reindex(CLUSTERS)
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(recluster, range(args.seeds)))
    denovo_ari = []
    for labels in runs:
        new = labels.reindex(comp["ped_id"]).to_numpy()
        known = pd.notna(new)
        denovo_ari.append(float(adjusted_rand_score(comp.loc[known, "paper_cluster"], new[known])))

    # Children in the PEDSnet copy who are NOT in the paper cohort: never seen by the model in any form.
    deaths = set(pd.read_parquet(ROOT / "data/raw/cchmc_pedsnet/deaths.parquet")["person_id"].astype(str))
    new_ids = pred.index.difference(links["ped_id"])
    new = pd.DataFrame({"cluster": pred.loc[new_ids], "gmfcs": ped["gmfcs"].reindex(new_ids)})
    new["death"] = new.index.isin(deaths)
    new_profile = pd.DataFrame({
        "n": new["cluster"].value_counts().reindex(CLUSTERS).fillna(0).astype(int),
        "share_pct": (new["cluster"].value_counts(normalize=True).reindex(CLUSTERS) * 100).round(1),
        "gmfcs_iv_v_pct": (new.groupby("cluster")["gmfcs"].apply(lambda g: g.isin(["IV", "V"]).mean()) * 100).reindex(CLUSTERS).round(1),
        "mortality_pct": (new.groupby("cluster")["death"].mean() * 100).reindex(CLUSTERS).round(1),
    })
    # Small-cell rule: hide mortality for groups under 10 children
    new_profile.loc[new_profile["n"] < 10, "mortality_pct"] = np.nan
    new_profile.to_csv(out_dir / "new_children_profile.csv")

    summary = {
        "new_children_not_in_paper": int(len(new)),
        "paper_children": int(len(sup)),
        "pedsnet_children": int(len(ped)),
        "linked": int(len(links)),
        "linked_share_of_paper": float(len(links) / len(sup)),
        "median_first_visit_gap_days": float(links["gap"].median()),
        "gmfcs_agreement_linked": float((gm_known["paper_gmfcs"] == gm_known["ped_gmfcs"]).mean()),
        "gmfcs_within_one_level_linked": float((abs(gm_known["paper_gmfcs"].map(list(ROMAN.values()).index)
                                                    - gm_known["ped_gmfcs"].map(list(ROMAN.values()).index)) <= 1).mean()),
        "phecode_jaccard_linked_median": float(valid["jaccard"].median()),
        "phecode_jaccard_random_median": float(np.median(random_j)),
        "compared_children": int(len(comp)),
        "model_agreement_with_paper": float((comp["paper_cluster"] == comp["model"]).mean()),
        "model_balanced_agreement": float(balanced_accuracy_score(comp["paper_cluster"], comp["model"])),
        "model_ari_with_paper": float(adjusted_rand_score(comp["paper_cluster"], comp["model"])),
        "denovo_seeds": args.seeds,
        "denovo_ari_median": float(np.median(denovo_ari)),
        "denovo_ari_min": min(denovo_ari),
        "denovo_ari_max": max(denovo_ari),
        "denovo_clusters_min": int(min(r.nunique() for r in runs)),
        "denovo_clusters_max": int(max(r.nunique() for r in runs)),
        "per_cluster_agreement": {k: round(float(v), 4) for k, v in per_cluster.items()},
    }
    (out_dir / "pedsnet_linkage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    confusion.to_csv(out_dir / "paper_vs_model_confusion.csv")
    print(json.dumps(summary, indent=2))
    print(confusion)
    print("\nPEDSnet children not in the paper cohort (model-assigned):")
    print(new_profile)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id-pairs", type=Path, default=ID_PAIRS, help="CSV of paper_id,ped_id from build_id_pairs.py")
    parser.add_argument("--seeds", type=int, default=20, help="Random seeds for clustering again from scratch")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
