#!/usr/bin/env python3
"""Stability of the published A-E clusters and the choice of Leiden resolution.

Paper-facing experiment. Uses the published workflow exactly (normalize_total 1e4 +
log1p as stored in the reference AnnData, PCA with 50 components (arpack), a UMAP
fuzzy k-nearest-neighbour graph on the first 15 PCs with k = 30, Leiden with the
RBConfiguration objective) and asks three questions:

1. Resolution sweep (full cohort): how many clusters, what modularity, and how close
   to the published A-E partition is each resolution?
2. Subsampling stability: on repeated random 80% subsamples, the whole pipeline is
   refit (PCA, graph, Leiden). For each resolution the subsample partition is compared
   with the full-cohort partition at the same resolution (ARI on shared patients). At
   resolution 0.5 it is also compared with the published A-E labels, and each published
   cluster gets a cluster-wise Jaccard stability (Hennig 2007): the best Jaccard overlap
   with any subsample cluster, averaged over subsamples. Rule of thumb: >= 0.75 stable,
   0.6-0.75 a real pattern with uncertain membership, < 0.5 dissolved.
3. Parameter sensitivity (full cohort, resolution 0.5): number of PCs used for the
   graph, number of neighbours, and the random seed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from cp_phenotype.reproduce import build_knn_graph_umap, run_leiden

CLUSTERS = ["A", "B", "C", "D", "E"]


def _load_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference(root: Path) -> tuple[np.ndarray, pd.Series]:
    """Return the transformed reference matrix (AnnData.X) and published A-E labels, aligned."""
    import anndata as ad

    association = _load_module("ae_gmfcs_association")
    labels = association.load_supplement(root / "data/original_reference/cluster/cp_cluster_sup_v4.csv")["Cluster"]
    adata = ad.read_h5ad(root / "data/original_reference/data/cpdiag_adata_t_all.h5ad")
    x = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    ids = pd.Index([str(i).removesuffix("-ALL") for i in adata.obs_names])
    published = labels.reindex(ids)
    if published.isna().any():
        raise ValueError(f"{int(published.isna().sum())} AnnData patients lack published labels")
    return x.astype(float), published


def embed(x: np.ndarray, n_pcs: int, n_neighbors: int, seed: int):
    pcs = PCA(n_components=50, svd_solver="arpack", random_state=seed).fit_transform(x)
    return build_knn_graph_umap(pcs[:, :n_pcs], n_neighbors=n_neighbors, random_state=seed)


def modularity(graph, labels: np.ndarray) -> float:
    return float(graph.modularity(labels.tolist(), weights="weight"))


def best_jaccard(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    out = {}
    for cl in CLUSTERS:
        ref = reference == cl
        best = 0.0
        for c in np.unique(candidate):
            cand = candidate == c
            union = np.logical_or(ref, cand).sum()
            if union:
                best = max(best, np.logical_and(ref, cand).sum() / union)
        out[cl] = float(best)
    return out


def run(args: argparse.Namespace) -> None:
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    x, published = load_reference(root)
    published_arr = published.to_numpy()
    n = x.shape[0]
    resolutions = [round(r, 2) for r in args.resolutions]
    t0 = time.time()

    # 1. Resolution sweep on the full cohort -------------------------------------------
    full_graph = embed(x, args.n_pcs, args.n_neighbors, args.seed)
    full_labels: dict[float, np.ndarray] = {}
    sweep_rows = []
    for r in resolutions:
        lab = run_leiden(full_graph, r, args.seed)
        full_labels[r] = lab
        sizes = np.bincount(lab)
        sweep_rows.append(
            {
                "resolution": r,
                "n_clusters": int(len(sizes)),
                "smallest_cluster": int(sizes.min()),
                "modularity": modularity(full_graph, lab),
                "ari_vs_published": float(adjusted_rand_score(published_arr, lab)),
            }
        )
    print(f"sweep done ({time.time() - t0:.0f}s)", flush=True)

    # 2. Subsampling stability ----------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    sub_rows, jac_rows = [], []
    m = int(round(args.fraction * n))
    for b in range(args.n_subsamples):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        graph = embed(x[idx], args.n_pcs, args.n_neighbors, args.seed + b + 1)
        for r in resolutions:
            lab = run_leiden(graph, r, args.seed)
            row = {
                "subsample": b,
                "resolution": r,
                "n_clusters": int(len(np.unique(lab))),
                "ari_vs_full_same_resolution": float(adjusted_rand_score(full_labels[r][idx], lab)),
            }
            if abs(r - args.reference_resolution) < 1e-9:
                row["ari_vs_published"] = float(adjusted_rand_score(published_arr[idx], lab))
                jac = best_jaccard(published_arr[idx], lab)
                jac_rows.append({"subsample": b, **jac})
            sub_rows.append(row)
        if (b + 1) % 10 == 0:
            print(f"subsample {b + 1}/{args.n_subsamples} ({time.time() - t0:.0f}s)", flush=True)
    sub = pd.DataFrame(sub_rows)
    jac = pd.DataFrame(jac_rows)

    stability = (
        sub.groupby("resolution")
        .agg(
            mean_ari_vs_full=("ari_vs_full_same_resolution", "mean"),
            sd_ari_vs_full=("ari_vs_full_same_resolution", "std"),
            median_n_clusters=("n_clusters", "median"),
            share_runs_with_full_cluster_count=("n_clusters", lambda s: np.nan),
        )
        .reset_index()
    )
    full_counts = {r: len(np.unique(full_labels[r])) for r in resolutions}
    stability["share_runs_with_full_cluster_count"] = [
        float((sub.loc[sub["resolution"] == r, "n_clusters"] == full_counts[r]).mean()) for r in stability["resolution"]
    ]
    sweep = pd.DataFrame(sweep_rows).merge(stability, on="resolution")

    ref_rows = sub[np.isclose(sub["resolution"], args.reference_resolution)]
    jac_summary = pd.DataFrame(
        {
            "cluster": CLUSTERS,
            "mean_jaccard": [float(jac[c].mean()) for c in CLUSTERS],
            "sd_jaccard": [float(jac[c].std()) for c in CLUSTERS],
            "share_runs_jaccard_ge_0.75": [float((jac[c] >= 0.75).mean()) for c in CLUSTERS],
            "share_runs_jaccard_lt_0.5": [float((jac[c] < 0.5).mean()) for c in CLUSTERS],
        }
    )

    # 3. Parameter sensitivity on the full cohort --------------------------------------
    sens_rows = []
    for n_pcs in args.sens_pcs:
        for k in args.sens_neighbors:
            graph = full_graph if (n_pcs == args.n_pcs and k == args.n_neighbors) else embed(x, n_pcs, k, args.seed)
            lab = run_leiden(graph, args.reference_resolution, args.seed)
            sens_rows.append(
                {
                    "parameter_set": "graph",
                    "n_pcs": n_pcs,
                    "n_neighbors": k,
                    "seed": args.seed,
                    "n_clusters": int(len(np.unique(lab))),
                    "ari_vs_published": float(adjusted_rand_score(published_arr, lab)),
                }
            )
    for seed in range(args.n_seeds):
        graph = embed(x, args.n_pcs, args.n_neighbors, seed)
        lab = run_leiden(graph, args.reference_resolution, seed)
        sens_rows.append(
            {
                "parameter_set": "seed",
                "n_pcs": args.n_pcs,
                "n_neighbors": args.n_neighbors,
                "seed": seed,
                "n_clusters": int(len(np.unique(lab))),
                "ari_vs_published": float(adjusted_rand_score(published_arr, lab)),
            }
        )
    sens = pd.DataFrame(sens_rows)
    print(f"sensitivity done ({time.time() - t0:.0f}s)", flush=True)

    sweep.to_csv(out_dir / "resolution_sweep.csv", index=False)
    sub.to_csv(out_dir / "subsample_runs.csv", index=False)
    jac.to_csv(out_dir / "subsample_jaccard_by_cluster.csv", index=False)
    jac_summary.to_csv(out_dir / "cluster_jaccard_stability.csv", index=False)
    sens.to_csv(out_dir / "parameter_sensitivity.csv", index=False)
    summary = {
        "n_patients": n,
        "n_subsamples": args.n_subsamples,
        "subsample_fraction": args.fraction,
        "pipeline": {"pca_components": 50, "graph_pcs": args.n_pcs, "n_neighbors": args.n_neighbors,
                     "reference_resolution": args.reference_resolution},
        "full_cohort_ari_vs_published": float(
            sweep.loc[np.isclose(sweep["resolution"], args.reference_resolution), "ari_vs_published"].iloc[0]
        ),
        "subsample_ari_vs_published_mean": float(ref_rows["ari_vs_published"].mean()),
        "subsample_ari_vs_published_sd": float(ref_rows["ari_vs_published"].std()),
        "subsample_ari_vs_published_p05": float(ref_rows["ari_vs_published"].quantile(0.05)),
        "subsample_ari_vs_published_p95": float(ref_rows["ari_vs_published"].quantile(0.95)),
        "subsample_share_5_clusters": float((ref_rows["n_clusters"] == 5).mean()),
        "seed_ari_vs_published_mean": float(sens.loc[sens["parameter_set"] == "seed", "ari_vs_published"].mean()),
        "seed_ari_vs_published_min": float(sens.loc[sens["parameter_set"] == "seed", "ari_vs_published"].min()),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "cluster_stability.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    md = [
        "# Cluster Stability and Resolution Choice",
        "",
        f"Published workflow refit on {args.n_subsamples} random {args.fraction:.0%} subsamples of {n:,} patients.",
        "",
        "## Resolution sweep",
        "",
        "| Resolution | Clusters (full) | Smallest | Modularity | ARI vs published | Subsample ARI vs full (mean ± SD) | Runs with same cluster count |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in sweep.iterrows():
        md.append(
            f"| {r['resolution']:.2f} | {int(r['n_clusters'])} | {int(r['smallest_cluster'])} | {f3(r['modularity'])} | "
            f"{f3(r['ari_vs_published'])} | {f3(r['mean_ari_vs_full'])} ± {f3(r['sd_ari_vs_full'])} | "
            f"{r['share_runs_with_full_cluster_count']:.0%} |"
        )
    md += [
        "",
        f"## Published A-E at resolution {args.reference_resolution}",
        "",
        f"- Full-cohort refit vs published labels: ARI {f3(summary['full_cohort_ari_vs_published'])}",
        f"- Subsample refits vs published labels: ARI {f3(summary['subsample_ari_vs_published_mean'])} "
        f"± {f3(summary['subsample_ari_vs_published_sd'])} (5th-95th percentile "
        f"{f3(summary['subsample_ari_vs_published_p05'])}-{f3(summary['subsample_ari_vs_published_p95'])}); "
        f"{summary['subsample_share_5_clusters']:.0%} of subsamples gave 5 clusters",
        "",
        "| Cluster | Mean Jaccard | SD | Runs >= 0.75 | Runs < 0.5 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, r in jac_summary.iterrows():
        md.append(
            f"| {r['cluster']} | {f3(r['mean_jaccard'])} | {f3(r['sd_jaccard'])} | "
            f"{r['share_runs_jaccard_ge_0.75']:.0%} | {r['share_runs_jaccard_lt_0.5']:.0%} |"
        )
    md += ["", "## Parameter sensitivity (resolution 0.5)", "", "| Set | PCs | Neighbours | Seed | Clusters | ARI vs published |",
           "| --- | --- | --- | --- | --- | --- |"]
    for _, r in sens.iterrows():
        md.append(f"| {r['parameter_set']} | {r['n_pcs']} | {r['n_neighbors']} | {r['seed']} | {r['n_clusters']} | {f3(r['ari_vs_published'])} |")
    (out_dir / "cluster_stability.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=root)
    parser.add_argument("--out", default=root / "outputs/reports/cluster_stability")
    parser.add_argument("--resolutions", type=float, nargs="+",
                        default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5])
    parser.add_argument("--reference-resolution", type=float, default=0.5)
    parser.add_argument("--n-subsamples", type=int, default=100)
    parser.add_argument("--fraction", type=float, default=0.8)
    parser.add_argument("--n-pcs", type=int, default=15)
    parser.add_argument("--n-neighbors", type=int, default=30)
    parser.add_argument("--sens-pcs", type=int, nargs="+", default=[10, 15, 20, 30, 50])
    parser.add_argument("--sens-neighbors", type=int, nargs="+", default=[15, 30, 50])
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
