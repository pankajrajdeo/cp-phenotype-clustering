#!/usr/bin/env python3
"""Repeat the early-record analysis in PEDSnet children who are NOT in the paper cohort.

Same question and models as scripts/paper/landmark_prognosis.py: does the A-E cluster implied by a
child's first years of records say anything about what happens later, beyond age, sex, GMFCS and the
number of diagnoses? The released A-E model never saw these children, so nothing is cross-fitted.

Most of them have no recorded GMFCS, so the main model uses the level the released GMFCS model predicts
from the same early Phecodes. Other versions leave it out, or use only children with a recorded level.

Also reported: the hazard ratio pooled with the first analysis, and the first analysis repeated in the
paper's children with PEDSnet's longer follow-up.

Post hoc, and labelled so in the output (added after the primary result): the hazard ratio of every
cluster, a quadratic term for diagnosis count, and a joint test over both groups of children.

Needs extract_dated_records.py and scripts/paper/landmark_prognosis.py to have run. Output: aggregates
only, in outputs/reports/landmark_new_children/. Groups under --min-cell are hidden.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/cchmc_pedsnet"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(ROOT / "scripts/paper"))  # a normal import, so that worker processes can load it too
import landmark_prognosis as lm  # noqa: E402


# --------------------------------------------------------------------------- pure functions
def read_model(folder: Path) -> tuple[pd.DataFrame, pd.Series]:
    coef = pd.read_csv(folder / "coefficients.csv", dtype={"phecode": str}).set_index("phecode")
    weights = coef.drop(index="(intercept)")
    weights.index = [f"{float(p):g}" for p in weights.index]
    return weights, coef.loc["(intercept)"]


def classify(x: pd.DataFrame, weights: pd.DataFrame, intercept: pd.Series) -> pd.Series:
    """Most likely class. A child without any model Phecode gets the baseline class, as in the first analysis."""
    scores = x[weights.index].to_numpy() @ weights.to_numpy(dtype=float) + intercept.to_numpy(dtype=float)
    return pd.Series(weights.columns.to_numpy()[scores.argmax(axis=1)], index=x.index)


def followup(cut: pd.Series, death: pd.Series, end: pd.Timestamp) -> pd.DataFrame:
    """Years from the landmark to death or the end of the data, and whether the child died by then."""
    event = death.notna() & (death <= end)
    time = (death.where(event, end) - cut).dt.days.clip(lower=1) / lm.YEAR
    return pd.DataFrame({"time": time, "event": event})


def pool_ratios(rows: list[dict]) -> dict:
    """Inverse-variance pooling of hazard ratios given with 95% limits."""
    beta = np.log([r["hr_E_vs_A"] for r in rows])
    se = np.array([np.log(r["hr_high"] / r["hr_low"]) / (2 * 1.96) for r in rows])
    w = 1 / se**2
    b, s = (w * beta).sum() / w.sum(), w.sum() ** -0.5
    q = (w * (beta - b) ** 2).sum()
    return {"hr": np.exp(b), "low": np.exp(b - 1.96 * s), "high": np.exp(b + 1.96 * s), "p": 2 * stats.norm.sf(abs(b / s)),
            "heterogeneity_p": stats.chi2.sf(q, len(rows) - 1)}


def cluster_effects(frame: pd.DataFrame, base: list[str], quadratic: bool = False) -> dict:
    """Log hazard ratios of B-E vs A with their covariance, and the likelihood-ratio test for all four."""
    def fit(terms: list[str]):
        x = lm.design(frame, terms)
        if quadratic:
            x["n_dx_squared"] = x["n_dx"] ** 2
        return lm.sm.PHReg(frame["time"].to_numpy(), x, status=frame["event"].astype(int).to_numpy(), ties="efron").fit(disp=0), x.columns
    small, _ = fit(base)
    big, names = fit(base + ["cluster"])
    at = [list(names).index(f"cluster_{c}") for c in "BCDE"]
    return {"beta": big.params[at], "cov": big.cov_params()[np.ix_(at, at)], "p": stats.chi2.sf(2 * (big.llf - small.llf), 4)}


def pool_effects(parts: list[dict]) -> dict:
    """Fixed-effect pooling of several coefficients at once, with a Wald test that all are zero."""
    info = [np.linalg.inv(p["cov"]) for p in parts]
    cov = np.linalg.inv(sum(info))
    beta = cov @ sum(i @ p["beta"] for i, p in zip(info, parts))
    return {"beta": beta, "cov": cov, "p": stats.chi2.sf(beta @ np.linalg.inv(cov) @ beta, len(beta))}


def ratio(beta: float, se: float) -> str:
    """A cluster without events has no finite estimate."""
    return "not estimable" if se > 5 else f"{np.exp(beta):.2f} ({np.exp(beta - 1.96 * se):.2f}-{np.exp(beta + 1.96 * se):.2f})"


# --------------------------------------------------------------------------- data
def load_dated() -> pd.DataFrame:
    """One row per child and Phecode, with the first date it was on record."""
    from cp_phenotype.phecodes import load_phecode_map, map_diagnoses_to_phecodes

    dx = pd.read_parquet(RAW / "dated_diagnoses.parquet")
    codes = dx[["source_code"]].dropna().drop_duplicates().assign(person_id=lambda d: d["source_code"])
    pmap = load_phecode_map(ROOT / "data/external/phecode/Phecode_map_v1_2_icd9_icd10cm.csv",
                            ROOT / "data/external/phecode/phecode_definitions1.2.csv")
    mapped, _, _ = map_diagnoses_to_phecodes(codes, pmap)
    lookup = mapped[["source_code", "phecode"]].astype(str).drop_duplicates()
    lookup["phecode"] = lookup["phecode"].map(lambda v: f"{float(v):g}")
    dated = dx.merge(lookup, on="source_code").groupby(["person_id", "phecode"], as_index=False)["known_date"].min()
    return dated.rename(columns={"known_date": "visit_end"})


def new_children() -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.DataFrame]:
    linkmod = _load(ROOT / "scripts/pedsnet/link_and_compare.py", "link_and_compare")
    kids = pd.read_parquet(RAW / "cohort.parquet")
    kids["person_id"] = kids["person_id"].astype(str)
    pairs = linkmod.load_pairs(linkmod.ID_PAIRS, linkmod.load_labels().index, pd.Index(kids["person_id"]))
    kids = kids.set_index("person_id")
    deaths = pd.read_parquet(RAW / "deaths.parquet")
    kids["death"] = pd.Series(pd.to_datetime(deaths["death_date"]).to_numpy(), index=deaths["person_id"].astype(str))
    visits = pd.read_parquet(RAW / "diagnosis_visits.parquet").set_index("person_id")
    kids = kids.join(visits)
    kids["male"] = kids["gender_source_value"].astype(str).str.upper().str.startswith("M").astype(int)
    kids["recorded"] = kids["gmfcs_level"].map(lm.ROMAN)
    end = visits["last_visit"].max()
    new = kids[~kids.index.isin(pairs["ped_id"]) & (kids["num_visits"] >= 3) & kids["first_visit"].notna()]
    return new, kids, end, pairs


def paper_children_longer_followup(kids: pd.DataFrame, pairs: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """The first analysis' 2-year landmark, with deaths and end of follow-up from PEDSnet."""
    events = lm.load_events()
    labels = pd.read_csv(ROOT / "data/processed/paper_supplement/paper_labels.csv", dtype=str).set_index("person_id")["paper_cluster"]
    demo = pd.read_csv(lm.REF / "cp_demo_subtype.csv", dtype={"PERSON_ID": str}).set_index("PERSON_ID").reindex(labels.index)
    weights, _ = read_model(ROOT / "models/ae_classifier_v1")
    penalty = json.loads((ROOT / "models/ae_classifier_v1/model_card.json").read_text())["chosen_C"]
    dated = events.dropna(subset=["phecode"])[["person_id", "phecode", "visit_end"]].drop_duplicates()
    visits = events.drop_duplicates("visit")
    cut = visits.groupby("person_id")["visit_start"].min().reindex(labels.index) + pd.Timedelta(days=2 * lm.YEAR)
    death = pairs.set_index("paper_id")["ped_id"].reindex(labels.index).map(kids["death"])
    ok = (cut < visits["visit_start"].max()) & ~(death <= cut) & labels.index.isin(pairs["paper_id"])
    full = lm.early_matrix(dated, pd.Series(pd.Timestamp.max, index=labels.index), list(weights.index))
    early_x = lm.early_matrix(dated, cut, list(weights.index))
    early = pd.Series(index=labels.index, dtype=object)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(full, labels):
        early.iloc[test] = LogisticRegression(C=penalty, max_iter=3000).fit(full.iloc[train], labels.iloc[train]).predict(early_x.iloc[test])
    seen = dated[dated["visit_end"] <= dated["person_id"].map(cut)]
    birth = pd.to_datetime(demo["BIRTH_DATETIME"], format="mixed")
    frame = pd.DataFrame({"early": early, "gmfcs": demo["GMFCS_M"], "age": (cut - birth).dt.days / lm.YEAR,
                          "male": demo["GENDER_SOURCE_VALUE"].astype(str).str.upper().str.startswith("M").astype(int),
                          "n_dx": seen.groupby("person_id")["phecode"].nunique().reindex(labels.index).fillna(0)})
    return pd.concat([frame, followup(cut, death, end)], axis=1)[ok]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-cell", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reports/landmark_new_children")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dated = load_dated()
    new, kids, end, pairs = new_children()
    dated = dated[dated["person_id"].isin(new.index)]
    ae, gm = (read_model(ROOT / f"models/{m}_classifier_v1") for m in ("ae", "gmfcs"))
    features = sorted(set(ae[0].index) | set(gm[0].index))

    def frame_at(years: float) -> pd.DataFrame:
        cut = new["first_visit"] + pd.Timedelta(days=years * lm.YEAR)
        cut = cut[(cut < end) & ~(new["death"] <= cut)]
        x = lm.early_matrix(dated, cut, features)
        seen = dated[dated["visit_end"] <= dated["person_id"].map(cut)]
        kid = new.loc[cut.index]
        f = pd.DataFrame({"cut": cut, "early": classify(x, *ae), "gmfcs": classify(x, *gm), "recorded": kid["recorded"],
                          "n_dx": seen.groupby("person_id")["phecode"].nunique().reindex(cut.index).fillna(0),
                          "age": (cut - pd.to_datetime(kid["birth_date"])).dt.days / lm.YEAR, "male": kid["male"], "last": kid["last_visit"]})
        return f.join(followup(cut, kid["death"], end))

    frames = {y: frame_at(y) for y in (1, 2, 3)}
    main_f, base = frames[2], ["gmfcs", "count"]
    primary = lm.compare(main_f, base)
    rows = [{"analysis": "Primary: 2-year landmark", **primary}]
    rows += [{"analysis": f"{y}-year landmark", **lm.compare(frames[y], base)} for y in (1, 3)]
    lv = main_f[main_f["event"] | (main_f["last"] > main_f["cut"])].copy()
    lv.loc[~lv["event"], "time"] = (lv["last"] - lv["cut"]).dt.days.clip(lower=1) / lm.YEAR
    rows.append({"analysis": "Survivors censored at last visit", **lm.compare(lv, base)})
    rows.append({"analysis": "No GMFCS in the model", **lm.compare(main_f, ["count"])})
    rows.append({"analysis": "Not adjusted for diagnosis count", **lm.compare(main_f, ["gmfcs"])})
    rec = main_f.dropna(subset=["recorded"]).assign(gmfcs=lambda d: d["recorded"])
    rows.append({"analysis": "Children with a recorded GMFCS", **lm.compare(rec, base)})
    longer = paper_children_longer_followup(kids, pairs, end)
    rows.append({"analysis": "Paper's children, follow-up from PEDSnet", **lm.compare(longer, base)})
    tests = pd.DataFrame(rows)

    first = pd.read_csv(ROOT / "outputs/reports/landmark_prognosis/tests.csv").iloc[0]
    pooled = {"with_first_analysis": pool_ratios([first, primary]), "with_longer_followup": pool_ratios([rows[-1], primary])}

    effects = {"New children": cluster_effects(main_f, base), "New children, quadratic diagnosis count": cluster_effects(main_f, base, True),
               "Paper's children, follow-up from PEDSnet": cluster_effects(longer, base),
               "Paper's children, quadratic diagnosis count": cluster_effects(longer, base, True)}
    effects["Both pooled"] = pool_effects([effects["New children"], effects["Paper's children, follow-up from PEDSnet"]])
    effects["Both pooled, quadratic diagnosis count"] = pool_effects([v for k, v in effects.items() if "quadratic" in k])
    posthoc = pd.DataFrame([{"analysis": k, "p_4df": v["p"], **{f"hr_{c}_vs_A": ratio(b, se) for c, b, se in zip("BCDE", v["beta"], np.sqrt(np.diag(v["cov"])))}}
                            for k, v in effects.items()])

    def discrimination(name: str, terms: list[str]) -> dict:
        c = lm.cv_concordance(main_f, terms, args.repeats)
        return {"model": name, "c_index": np.nanmean(c), "low": np.nanpercentile(c, 2.5), "high": np.nanpercentile(c, 97.5)}

    def onset(name: str, code: str) -> dict:
        when = dated[lm.is_under(dated["phecode"], code)].groupby("person_id")["visit_end"].min().reindex(main_f.index)
        g = main_f[(main_f["last"] > main_f["cut"]) & ~(when <= main_f["cut"])].copy()
        when = when[g.index]
        g["event"] = when.notna()
        g["time"] = (when.fillna(g["last"]) - g["cut"]).dt.days.clip(lower=1) / lm.YEAR
        res = lm.compare(g, base)
        small, big = (lm.cv_concordance(g, t, 2).mean() for t in (base, base + ["cluster"]))
        fit, names = lm.cox(g, base + ["cluster"])
        at = {c: list(names).index(f"cluster_{c}") for c in "BCDE"}
        return {"diagnosis": name, "children": len(g), "new_cases": int(g["event"].sum()), "lr_chi2": res["lr_chi2"], "p": res["p"],
                "c_index_base": small, "c_index_with_AE": big, **{f"hr_{c}_vs_A": ratio(fit.params[i], fit.bse[i]) for c, i in at.items()}}

    models = {"Age and sex": [], "+ diagnosis count": ["count"], "+ predicted GMFCS + count": base, "+ predicted GMFCS + count + A-E": base + ["cluster"]}
    done = Parallel(n_jobs=4)([delayed(discrimination)(*m) for m in models.items()] + [delayed(onset)(*d) for d in lm.NEW_DIAGNOSES.items()])
    disc, new_dx = pd.DataFrame(done[:len(models)]), pd.DataFrame(done[len(models):])
    new_dx.insert(5, "p_holm", lm.holm(new_dx["p"].to_numpy()))

    # C and D are shown together so that no small group can be worked out; death counts under 10 stay hidden.
    by = []
    for c, g in main_f.groupby(main_f["early"].replace({"C": "C or D", "D": "C or D"})):
        t, e = g["time"].to_numpy(), g["event"].to_numpy()
        row = {"early_cluster": c, "children": len(g) if len(g) >= args.min_cell else f"<{args.min_cell}", "deaths": "<10"}
        if len(g) >= args.min_cell and e.sum() >= 10:
            row |= {"deaths": int(e.sum()), "median_dx": g["n_dx"].median(), "mortality_5y_pct": 100 * lm.cumulative_incidence(t, e, 5),
                    "mortality_10y_pct": 100 * lm.cumulative_incidence(t, e, 10)}
        by.append(row)
    by = pd.DataFrame(by)

    for name, table in {"tests": tests, "discrimination": disc, "mortality_by_early_cluster": by, "new_diagnoses": new_dx, "posthoc_cluster_effects": posthoc}.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    summary = {"new_children": len(new), "data_end_year": int(end.year), "median_followup_after_landmark": float(main_f["time"].median()),
               "median_age_at_landmark": float(main_f["age"].median()), "median_dx_before_landmark": float(main_f["n_dx"].median()),
               "no_diagnosis_before_landmark": int((main_f["n_dx"] == 0).sum()), "pooled_E_vs_A": pooled}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for t in (tests, posthoc, disc, by, new_dx):
        print(t.to_string(index=False, float_format=lambda v: f"{v:.4g}"), "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
