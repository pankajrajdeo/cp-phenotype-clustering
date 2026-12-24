#!/usr/bin/env python3
"""How much label noise can the A-E and GMFCS findings tolerate? And is mortality all about E?

1. A-E label noise. A fraction q of training labels is reassigned at random; the classifier
   is trained on the noisy labels and scored against the clean labels of held-out children
   (stratified 5-fold). q = 1 is a full permutation (chance level).
2. GMFCS label noise, two kinds: a fraction p of GMFCS levels moved one level up or down
   (realistic rater disagreement) or reassigned at random. For each p: Cramer's V between
   A-E and the noisy GMFCS, and the penalized likelihood-ratio statistic for adding A-E to a
   mortality model that already contains the noisy GMFCS.
3. GMFCS missingness. A fraction m of GMFCS levels is deleted and filled with the GMFCS
   classifier's out-of-fold prediction from diagnoses; the same two statistics are recomputed.
4. Mortality by contrast. Firth logistic regression with GMFCS, sex, age at diagnosis and log
   follow-up: E versus all other clusters, and whether A-D add information beyond GMFCS once
   cluster E is excluded.

Each noisy setting is repeated --reps times with different random seeds.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
CLUSTERS = ["A", "B", "C", "D", "E"]
GMFCS = ["I", "II", "III", "IV", "V"]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def noisy_labels(y: np.ndarray, frac: float, classes: list[str], rng, mode: str = "random") -> np.ndarray:
    y = y.copy()
    idx = rng.choice(len(y), size=int(round(frac * len(y))), replace=False)
    for i in idx:
        if mode == "adjacent":
            k = classes.index(y[i])
            options = [classes[j] for j in (k - 1, k + 1) if 0 <= j < len(classes)]
        else:
            options = [c for c in classes if c != y[i]]
        y[i] = rng.choice(options)
    return y


def run(args: argparse.Namespace) -> None:
    prog = _load(ROOT / "scripts/paper/prognostic_value.py", "prog")
    variance = _load(ROOT / "scripts/paper/ae_explained_variance_by_prevalence.py", "variance")
    assoc = _load(ROOT / "scripts/paper/ae_gmfcs_association.py", "assoc")
    from cp_phenotype.cluster import load_feature_matrix
    import anndata as ad

    sup = assoc.load_supplement(ROOT / "data/original_reference/cluster/cp_cluster_sup_v4.csv")
    m = load_feature_matrix(ROOT / "data/processed/reference_rebuild/feature_matrix.parquet")
    m.index = m.index.map(variance.clean_person_id)
    m = (m > 0).astype(float)
    m = m[[c for c in m.columns if str(c).replace(".", "", 1).isdigit()]]
    m = m.loc[:, m.sum(axis=0) >= 50]
    obs = ad.read_h5ad(ROOT / "data/original_reference/data/cpdiag_adata_t_all.h5ad", backed="r").obs.copy()
    obs.index = [str(i).removesuffix("-ALL") for i in obs.index]
    ids = m.index.intersection(sup.index).intersection(obs.index)
    x = m.loc[ids].to_numpy()
    ae = sup.loc[ids, "Cluster"].to_numpy()
    gm = sup.loc[ids, "GMFCS"].to_numpy()
    frame = pd.DataFrame({
        "cluster": ae, "gmfcs": gm,
        "death": obs.loc[ids, "DEATH_DATE"].notna().astype(int).to_numpy(),
        "age_at_cp_dx": obs.loc[ids, "CP_DX_AGE_INT"].astype(float).to_numpy(),
        "sex": obs.loc[ids, "GENDER_SOURCE_VALUE"].astype(str).to_numpy(),
        "log_followup_years": np.log(obs.loc[ids, "VISIT_LENGTH"].astype(float).to_numpy() / 365.25),
    }, index=ids)
    y_death = frame["death"].to_numpy()

    def nonempty(d: pd.DataFrame) -> np.ndarray:
        return d.loc[:, (d != 0).any(axis=0)].to_numpy()

    def lr_added_ae(fr: pd.DataFrame) -> float:
        full = prog.firth_logit(nonempty(prog.design(fr, ["gmfcs", "cluster"])), fr["death"].to_numpy())[2]
        red = prog.firth_logit(nonempty(prog.design(fr, ["gmfcs"])), fr["death"].to_numpy())[2]
        return 2 * (full - red)

    def cramers(a, b) -> float:
        return float(assoc.cramers_v(pd.crosstab(a, b))[2])

    out_dir = ROOT / "outputs/reports/label_noise_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.mortality_only and (out_dir / "noise_runs.csv").exists():
        rows = pd.read_csv(out_dir / "noise_runs.csv").to_dict("records")

    # 1. A-E label noise -> held-out accuracy against clean labels
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(x, ae))
    for q in ([] if args.mortality_only else [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]):
        for rep in range(args.reps if q > 0 else 1):
            rng = np.random.default_rng(rep)
            correct = 0
            for train, test in folds:
                y_train = rng.permutation(ae[train]) if q == 1.0 else noisy_labels(ae[train], q, CLUSTERS, rng)
                model = LogisticRegression(C=0.3, max_iter=5000).fit(x[train], y_train)
                correct += int((model.predict(x[test]) == ae[test]).sum())
            rows.append({"experiment": "A-E label noise", "fraction": q, "rep": rep, "metric": "held-out accuracy",
                         "value": correct / len(ae)})
        print(f"A-E noise {q:.1f}: accuracy {np.mean([r['value'] for r in rows if r['experiment']=='A-E label noise' and r['fraction']==q]):.3f}", flush=True)

    # 2. GMFCS label noise
    for mode in ([] if args.mortality_only else ["adjacent", "random"]):
        for p in [0, 0.1, 0.2, 0.3, 0.4, 0.5]:
            for rep in range(args.reps if p > 0 else 1):
                rng = np.random.default_rng(100 + rep)
                noisy = noisy_labels(gm, p, GMFCS, rng, mode)
                fr = frame.assign(gmfcs=noisy)
                rows.append({"experiment": f"GMFCS noise ({mode})", "fraction": p, "rep": rep, "metric": "Cramer's V", "value": cramers(ae, noisy)})
                rows.append({"experiment": f"GMFCS noise ({mode})", "fraction": p, "rep": rep, "metric": "LR chi2 A-E beyond GMFCS", "value": lr_added_ae(fr)})
        print(f"GMFCS noise ({mode}) done", flush=True)

    # 3. GMFCS missingness filled by the diagnosis-based GMFCS model (out-of-fold)
    gm_pred = np.empty(len(gm), dtype=object)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(x, gm):
        gm_pred[test] = LogisticRegression(C=0.03, max_iter=5000).fit(x[train], gm[train]).predict(x[test])
    for mfrac in ([] if args.mortality_only else [0, 0.2, 0.4, 0.6, 0.8, 1.0]):
        for rep in range(args.reps if 0 < mfrac < 1 else 1):
            rng = np.random.default_rng(200 + rep)
            filled = gm.copy()
            idx = rng.choice(len(gm), size=int(round(mfrac * len(gm))), replace=False)
            filled[idx] = gm_pred[idx]
            fr = frame.assign(gmfcs=filled)
            rows.append({"experiment": "GMFCS missing, predicted from codes", "fraction": mfrac, "rep": rep, "metric": "Cramer's V", "value": cramers(ae, filled)})
            rows.append({"experiment": "GMFCS missing, predicted from codes", "fraction": mfrac, "rep": rep, "metric": "LR chi2 A-E beyond GMFCS", "value": lr_added_ae(fr)})
    print("missingness done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "noise_runs.csv", index=False)
    agg = res.groupby(["experiment", "metric", "fraction"])["value"].agg(["mean", "std"]).reset_index()
    agg.to_csv(out_dir / "noise_summary.csv", index=False)

    # 4. Mortality by contrast
    is_e = (frame["cluster"] == "E").astype(int)
    fr_e = frame.assign(cluster=np.where(is_e == 1, "E", "A"))  # reuse design: E vs reference (all others)
    xe = prog.design(fr_e, ["gmfcs", "cluster"])
    xe = xe.loc[:, (xe != 0).any(axis=0)]  # E vs all others: drop the empty B-D columns
    beta, cov, _ = prog.firth_logit(xe.to_numpy(), y_death)
    j = list(xe.columns).index("cluster_E")
    or_e = float(np.exp(beta[j]))
    ci_e = [float(np.exp(beta[j] - 1.96 * np.sqrt(cov[j, j]))), float(np.exp(beta[j] + 1.96 * np.sqrt(cov[j, j])))]
    no_e = frame[frame["cluster"] != "E"]
    lr_no_e = lr_added_ae(no_e)
    mort = {
        "E_vs_all_others_OR_adjusted_for_GMFCS": or_e, "E_vs_all_others_95CI": ci_e,
        "excluding_E_LR_chi2_A_to_D_beyond_GMFCS": float(lr_no_e), "excluding_E_df": 3,
        "excluding_E_p_value": float(stats.chi2.sf(lr_no_e, 3)),
        "deaths_in_E": int(frame.loc[frame.cluster == "E", "death"].sum()), "deaths_total": int(y_death.sum()),
        "mortality_by_cluster_pct": (frame.groupby("cluster")["death"].mean() * 100).round(1).to_dict(),
    }
    (out_dir / "mortality_contrasts.json").write_text(json.dumps(mort, indent=2), encoding="utf-8")
    print(json.dumps(mort, indent=2))
    print(agg.pivot_table(index=["experiment", "metric"], columns="fraction", values="mean").round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--mortality-only", action="store_true", help="Reuse saved noise runs; recompute only part 4")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
