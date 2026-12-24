#!/usr/bin/env python3
"""Which children belong firmly to their cluster, and which sit on cluster boundaries?

Paper-facing experiment, complementing cluster_stability.py. The published graph
(normalize_total + log1p, 50-component PCA, first 15 PCs, UMAP-weighted kNN graph with
k = 30) is fixed, and Leiden (resolution 0.5) is rerun with many random seeds. In each
run, run clusters are matched to the published clusters by maximum overlap (Hungarian
assignment); a child is "consistent" in that run if their run cluster matches their
published cluster. A child's core score is the share of runs in which they are
consistent. Children with a score >= 0.8 are called core members; the rest are boundary
members.

The script also reports how the A-E profile holds up when only core members are kept:
placement accuracy is not re-run here, but cluster sizes and GMFCS mix are reported for
core members so that the main findings can be checked on the stable cores.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from cp_phenotype.reproduce import run_leiden

CLUSTERS = ["A", "B", "C", "D", "E"]


def _load_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def match_to_published(published: np.ndarray, run_labels: np.ndarray) -> np.ndarray:
    """Return, for each child, the published cluster that their run cluster is matched to ('' if unmatched)."""
    run_ids = np.unique(run_labels)
    table = np.array([[np.sum((run_labels == r) & (published == c)) for c in CLUSTERS] for r in run_ids])
    rows, cols = linear_sum_assignment(-table)
    mapping = {run_ids[r]: CLUSTERS[c] for r, c in zip(rows, cols)}
    return np.array([mapping.get(r, "") for r in run_labels])


def run(args: argparse.Namespace) -> None:
    stability = _load_module("cluster_stability")
    association = _load_module("ae_gmfcs_association")
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    x, published = stability.load_reference(root)
    pub = published.to_numpy()
    graph = stability.embed(x, args.n_pcs, args.n_neighbors, 0)
    consistent = np.zeros(len(pub))
    aris, n_clusters = [], []
    for seed in range(args.n_seeds):
        lab = run_leiden(graph, args.resolution, seed)
        aris.append(adjusted_rand_score(pub, lab))
        n_clusters.append(len(np.unique(lab)))
        consistent += match_to_published(pub, lab) == pub
    score = consistent / args.n_seeds
    core = score >= args.core_threshold

    # Silhouette (first 15 PCs) for the first resolution giving each cluster count 3-10, and for published A-E.
    pcs = PCA(n_components=50, svd_solver="arpack", random_state=0).fit_transform(x)[:, : args.n_pcs]
    sil_rows = {}
    for r in np.round(np.arange(0.2, 1.6, 0.05), 2):
        lab = run_leiden(graph, float(r), 0)
        k = len(np.unique(lab))
        if 3 <= k <= 10 and k not in sil_rows:
            sil_rows[k] = {"n_clusters": k, "resolution": float(r), "silhouette": float(silhouette_score(pcs, lab))}
    silhouette = pd.DataFrame([sil_rows[k] for k in sorted(sil_rows)])
    silhouette.to_csv(out_dir / "silhouette_by_cluster_count.csv", index=False)
    published_silhouette = float(silhouette_score(pcs, pub))

    gmfcs = association.load_supplement(root / "data/original_reference/cluster/cp_cluster_sup_v4.csv")["GMFCS"]
    gmfcs = gmfcs.reindex(published.index).to_numpy()
    rows = []
    for cl in CLUSTERS:
        mask = pub == cl
        rows.append({
            "cluster": cl,
            "n": int(mask.sum()),
            "median_core_score": float(np.median(score[mask])),
            "share_core": float(core[mask].mean()),
            "n_core": int(core[mask].sum()),
            "share_gmfcs_IV_V_all": float(np.isin(gmfcs[mask], ["IV", "V"]).mean()),
            "share_gmfcs_IV_V_core": float(np.isin(gmfcs[mask & core], ["IV", "V"]).mean()) if (mask & core).any() else np.nan,
        })
    by_cluster = pd.DataFrame(rows)
    by_cluster.to_csv(out_dir / "core_membership_by_cluster.csv", index=False)
    seeds = pd.DataFrame({"seed": range(args.n_seeds), "ari_vs_published": aris, "n_clusters": n_clusters})
    seeds.to_csv(out_dir / "leiden_seed_runs.csv", index=False)
    summary = {
        "n_seeds": args.n_seeds,
        "resolution": args.resolution,
        "core_threshold": args.core_threshold,
        "share_core_overall": float(core.mean()),
        "n_core_overall": int(core.sum()),
        "seed_ari_mean": float(np.mean(aris)),
        "seed_ari_p05": float(np.percentile(aris, 5)),
        "seed_ari_p95": float(np.percentile(aris, 95)),
        "share_runs_5_clusters": float(np.mean(np.array(n_clusters) == 5)),
        "published_silhouette": published_silhouette,
        "silhouette_by_cluster_count": sil_rows,
    }
    (out_dir / "core_membership.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Core and Boundary Membership",
        "",
        f"Leiden (resolution {args.resolution}) rerun with {args.n_seeds} seeds on the published graph. "
        f"Agreement with published A-E: mean ARI {summary['seed_ari_mean']:.3f} "
        f"(5th-95th percentile {summary['seed_ari_p05']:.3f}-{summary['seed_ari_p95']:.3f}); "
        f"{summary['share_runs_5_clusters']:.0%} of runs gave 5 clusters.",
        "",
        f"Core members (consistent in >= {args.core_threshold:.0%} of runs): {summary['n_core_overall']:,} of {len(pub):,} "
        f"({summary['share_core_overall']:.1%}).",
        "",
        "| Cluster | n | Median core score | Core members | Share core | GMFCS IV-V (all) | GMFCS IV-V (core) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in by_cluster.iterrows():
        md.append(f"| {r['cluster']} | {r['n']} | {r['median_core_score']:.2f} | {r['n_core']} | {r['share_core']:.1%} | "
                  f"{r['share_gmfcs_IV_V_all']:.1%} | {r['share_gmfcs_IV_V_core']:.1%} |")
    md += ["", f"## Silhouette (first {args.n_pcs} PCs); published A-E: {published_silhouette:.3f}", "",
           "| Clusters | Resolution | Silhouette |", "| --- | --- | --- |"]
    md += [f"| {int(r.n_clusters)} | {r.resolution:.2f} | {r.silhouette:.3f} |" for r in silhouette.itertuples()]
    (out_dir / "core_membership.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=root)
    parser.add_argument("--out", default=root / "outputs/reports/cluster_core_membership")
    parser.add_argument("--n-seeds", type=int, default=100)
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument("--n-pcs", type=int, default=15)
    parser.add_argument("--n-neighbors", type=int, default=30)
    parser.add_argument("--core-threshold", type=float, default=0.8)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
