#!/usr/bin/env python3
"""How many Phecodes does each cluster distinction need?

Instead of one prevalence threshold for all clusters, each clinically meaningful contrast
is examined on its own:
  A vs B, C vs D, E vs C+D (and each cluster vs all others, for reference).

For each contrast, Phecodes are ranked inside every training fold by how differently
they occur in the two groups (absolute prevalence difference), and an L2 logistic
regression using only the top-k Phecodes is scored on the held-out fold (stratified
5-fold, AUC). The curve of AUC against k shows how many features the distinction needs;
the script also reports the smallest k reaching 95% of the all-feature AUC, and the
top Phecodes with their prevalence in each group.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
CONTRASTS = {
    "A vs B": (["A"], ["B"]),
    "C vs D": (["C"], ["D"]),
    "E vs C+D": (["E"], ["C", "D"]),
    "A vs rest": (["A"], ["B", "C", "D", "E"]),
    "B vs rest": (["B"], ["A", "C", "D", "E"]),
    "C vs rest": (["C"], ["A", "B", "D", "E"]),
    "D vs rest": (["D"], ["A", "B", "C", "E"]),
    "E vs rest": (["E"], ["A", "B", "C", "D"]),
}
KS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 400]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args: argparse.Namespace) -> None:
    variance = _load(ROOT / "scripts/paper/ae_explained_variance_by_prevalence.py", "variance")
    assoc = _load(ROOT / "scripts/paper/ae_gmfcs_association.py", "assoc")
    from cp_phenotype.cluster import load_feature_matrix

    labels = assoc.load_supplement(ROOT / "data/original_reference/cluster/cp_cluster_sup_v4.csv")["Cluster"]
    m = load_feature_matrix(args.matrix)
    m.index = m.index.map(variance.clean_person_id)
    m = (m > 0).astype(float)
    if not args.any_codes:
        m = m[[c for c in m.columns if str(c).replace(".", "", 1).isdigit()]]  # drop the unmapped-code indicator
    m = m.loc[:, m.sum(axis=0) >= args.min_patients]
    m = m.loc[m.index.intersection(labels.index)]
    labels = labels.loc[m.index]
    if args.definitions:
        d = pd.read_csv(args.definitions, dtype=str)
        names = dict(zip(d["phecode"], d["phenotype"]))
    else:
        defs = pd.read_csv(ROOT / "data/external/phecode/phecode_definitions1.2.csv", dtype=str)
        names = {f"{float(p):g}": n for p, n in zip(defs["phecode"], defs["phenotype"])}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves, tops, summary = [], [], {}
    for name, (pos, neg) in CONTRASTS.items():
        mask = labels.isin(pos + neg).to_numpy()
        x = m.to_numpy()[mask]
        y = labels.isin(pos).to_numpy()[mask].astype(int)
        folds = StratifiedKFold(5, shuffle=True, random_state=args.seed)
        auc = {k: [] for k in KS + ["all"]}
        for train, test in folds.split(x, y):
            diff = np.abs(x[train][y[train] == 1].mean(0) - x[train][y[train] == 0].mean(0))
            order = np.argsort(-diff)
            for k in KS + ["all"]:
                cols = order if k == "all" else order[: min(k, x.shape[1])]
                model = LogisticRegression(C=args.c, max_iter=5000).fit(x[train][:, cols], y[train])
                auc[k].append(roc_auc_score(y[test], model.predict_proba(x[test][:, cols])[:, 1]))
        mean = {k: float(np.mean(v)) for k, v in auc.items()}
        target = 0.95 * mean["all"]
        k95 = next((k for k in KS if mean[k] >= target), "all")
        summary[name] = {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "auc_all_features": mean["all"],
                         "k_for_95pct_of_max_auc": k95, "auc_top1": mean[1], "auc_top5": mean[5], "auc_top20": mean[20]}
        curves += [{"contrast": name, "k": k, "auc": mean[k]} for k in KS + ["all"]]
        diff_all = x[y == 1].mean(0) - x[y == 0].mean(0)
        for j in np.argsort(-np.abs(diff_all))[:10]:
            raw = str(m.columns[j])
            code = f"{float(raw):g}" if raw.replace(".", "", 1).isdigit() else raw
            tops.append({"contrast": name, "phecode": code, "phenotype": names.get(code, ""),
                         "prevalence_first_pct": round(float(x[y == 1, j].mean() * 100), 1),
                         "prevalence_second_pct": round(float(x[y == 0, j].mean() * 100), 1)})
        print(f"{name:10s} AUC all={mean['all']:.3f}  top1={mean[1]:.3f}  top5={mean[5]:.3f}  top20={mean[20]:.3f}  k95={k95}")
    pd.DataFrame(curves).to_csv(out_dir / "auc_by_number_of_features.csv", index=False)
    pd.DataFrame(tops).to_csv(out_dir / "top_features_by_contrast.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-patients", type=int, default=10)
    parser.add_argument("--c", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--matrix", type=Path, default=ROOT / "data/processed/reference_rebuild/feature_matrix.parquet")
    parser.add_argument("--definitions", type=Path, default=None, help="CSV with phecode,phenotype columns (other vocabularies)")
    parser.add_argument("--any-codes", action="store_true", help="Keep non-Phecode columns (ICD-10-CM, SNOMED CT)")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reports/contrast_feature_curves")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
