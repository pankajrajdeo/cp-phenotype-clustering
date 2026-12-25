#!/usr/bin/env python3
"""Does the cluster assigned from a child's EARLY record predict what happens LATER?

The other outcome analyses are concurrent: clusters come from the whole record, up to the outcome. Here time is split at a landmark (a fixed number of years
after the first recorded visit):

- before it: Phecodes from completed visits only, and the A-E cluster they imply;
- after it: death, and overnight hospital stays in the following two years.

The A-E classifier is cross-fitted, so no child is scored by a model that saw their own label.
Diagnoses are dated by the visit that recorded them, because onset dates can be back-dated.

Analysis plan (fixed before the first run)
  Primary: 2-year landmark. Cox model for death with age, sex, GMFCS and log(1 + number of
  distinct Phecodes so far); likelihood-ratio test for adding A-E (4 df).
  Sensitivity: 1- and 3-year landmarks; survivors censored at their last visit instead of the
  end of the data; only children whose GMFCS was recorded before the landmark.
  Secondary: any overnight stay in the next two years, also adjusted for earlier stays;
  how often the early cluster matches the published one.
  Post hoc (added after the primary result, and labelled so in the output): a classifier trained on early records.

Second plan (fixed after the mortality analysis, before its own first run)
  Do the clusters say which KIND of problem comes next? Six first-time diagnoses after the 2-year
  landmark (NEW_DIAGNOSES), each among children without it so far, followed to their last visit.
  Same base model, same test, same cross-fitted classifier; Holm correction over the six.

Output: aggregates only, in outputs/reports/landmark_prognosis/. Groups under --min-cell are hidden.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data/original_reference/cluster"
CLUSTERS = ["A", "B", "C", "D", "E"]
GMFCS = ["I", "II", "III", "IV", "V"]
ROMAN = dict(zip(range(1, 6), GMFCS))
YEAR = 365.25
NEW_DIAGNOSES = {"Epilepsy or seizures": "345", "Scoliosis": "737.3", "Respiratory failure": "509",
                 "Pneumonia": "480", "Dysphagia": "532", "Sleep apnea": "327.3"}


# --------------------------------------------------------------------------- pure functions
def early_matrix(events: pd.DataFrame, cutoff: pd.Series, features: list[str]) -> pd.DataFrame:
    """Binary child x Phecode matrix from visits that ended on or before each child's cutoff."""
    seen = events[events["visit_end"] <= events["person_id"].map(cutoff)]
    x = pd.crosstab(seen["person_id"], seen["phecode"]).reindex(index=cutoff.index, columns=features, fill_value=0)
    return (x > 0).astype(np.int8)


def is_under(phecode: pd.Series, parent: str) -> pd.Series:
    """True for a Phecode and everything below it: 345 covers 345.1; 327.3 covers 327.31."""
    return phecode.eq(parent) | phecode.str.startswith(parent if "." in parent else parent + ".")


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1)).clip(max=1)
    out = np.empty(len(p))
    out[order] = adjusted
    return out


def concordance(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's C: among comparable pairs, how often the child who died sooner had the higher risk."""
    good = total = 0.0
    for i in np.flatnonzero(event):
        later = time > time[i]
        total += later.sum()
        good += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    return good / total if total else float("nan")


def cumulative_incidence(time: np.ndarray, event: np.ndarray, at: float) -> float:
    """1 - Kaplan-Meier survival at a given time."""
    surv = 1.0
    for t in np.unique(time[event & (time <= at)]):
        surv *= 1 - (event & (time == t)).sum() / (time >= t).sum()
    return 1 - surv


def design(frame: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    cols = [frame[["age"]] / 10, frame[["male"]]]
    if "gmfcs" in terms:
        cols.append(pd.get_dummies(pd.Categorical(frame["gmfcs"], GMFCS), prefix="gmfcs", drop_first=True).set_index(frame.index))
    if "count" in terms:
        cols.append(np.log1p(frame[["n_dx"]]))
    if "stays" in terms:
        cols.append(np.log1p(frame[["prior_nights"]]))
    if "cluster" in terms:
        cols.append(pd.get_dummies(pd.Categorical(frame["early"], CLUSTERS), prefix="cluster", drop_first=True).set_index(frame.index))
    return pd.concat(cols, axis=1).astype(float)


# --------------------------------------------------------------------------- models
def cox(frame: pd.DataFrame, terms: list[str], drop: list[str] = ()):
    x = design(frame, terms).drop(columns=list(drop))
    model = sm.PHReg(frame["time"].to_numpy(), x, status=frame["event"].astype(int).to_numpy(), ties="efron")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(disp=0)
        if not np.isfinite(fit.llf):  # a group without deaths: its coefficient has no finite maximum
            fit = model.fit(method="bfgs", maxiter=500, disp=0)
    return fit, x.columns


def cv_concordance(frame: pd.DataFrame, terms: list[str], repeats: int) -> np.ndarray:
    out = []
    for train, test in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=0).split(frame, frame["event"]):
        fit, _ = cox(frame.iloc[train], terms)
        risk = design(frame, terms).to_numpy()[test] @ np.clip(fit.params, -10, 10)
        part = frame.iloc[test]
        out.append(concordance(part["time"].to_numpy(), part["event"].to_numpy(), risk))
    return np.asarray(out)


def compare(frame: pd.DataFrame, base: list[str]) -> dict:
    small, _ = cox(frame, base)
    big, names = cox(frame, base + ["cluster"])
    chi2 = 2 * (big.llf - small.llf)
    i = list(names).index("cluster_E")
    beta, se = big.params[i], big.bse[i]
    return {"children": len(frame), "deaths": int(frame["event"].sum()), "lr_chi2": chi2, "p": stats.chi2.sf(chi2, 4),
            "hr_E_vs_A": np.exp(beta), "hr_low": np.exp(beta - 1.96 * se), "hr_high": np.exp(beta + 1.96 * se)}


def load_events() -> pd.DataFrame:
    """One row per child, visit and Phecode, dated by the visit."""
    from cp_phenotype.phecodes import load_phecode_map, map_diagnoses_to_phecodes

    raw = pd.read_parquet(REF / "cp_demodx_subtype.parquet",
                          columns=["PERSON_ID", "VISIT_OCCURRENCE_ID", "DX_CODE_CHAR", "VISIT_START_DATE", "VISIT_END_DATE", "VISIT_SOURCE_VALUE"])
    raw.columns = ["person_id", "visit", "source_code", "visit_start", "visit_end", "visit_type"]
    raw["person_id"] = raw["person_id"].astype(str)
    raw["visit_start"] = pd.to_datetime(raw["visit_start"])
    raw["visit_end"] = pd.to_datetime(raw["visit_end"], errors="coerce").fillna(raw["visit_start"])
    raw["visit_end"] = raw[["visit_start", "visit_end"]].max(axis=1)
    codes = raw[["source_code"]].dropna().drop_duplicates().assign(person_id=lambda d: d["source_code"])
    pmap = load_phecode_map(ROOT / "data/external/phecode/Phecode_map_v1_2_icd9_icd10cm.csv",
                            ROOT / "data/external/phecode/phecode_definitions1.2.csv")
    mapped, _, _ = map_diagnoses_to_phecodes(codes, pmap)
    lookup = mapped[["source_code", "phecode"]].astype(str).drop_duplicates()
    lookup["phecode"] = lookup["phecode"].map(lambda v: f"{float(v):g}")
    return raw.merge(lookup, on="source_code", how="left")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-cell", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reports/landmark_prognosis")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    events = load_events()
    labels = pd.read_csv(ROOT / "data/processed/paper_supplement/paper_labels.csv", dtype=str).set_index("person_id")["paper_cluster"]
    demo = pd.read_csv(REF / "cp_demo_subtype.csv", dtype={"PERSON_ID": str}).set_index("PERSON_ID").reindex(labels.index)
    birth = pd.to_datetime(demo["BIRTH_DATETIME"], format="mixed")
    death = pd.to_datetime(demo["DEATH_DATE"], format="mixed")
    visits = events.drop_duplicates("visit")
    first, last = (visits.groupby("person_id")["visit_start"].agg(f).reindex(labels.index) for f in ("min", "max"))
    data_end = visits["visit_start"].max()
    stays = visits.assign(nights=(visits["visit_end"] - visits["visit_start"]).dt.days)
    stays = stays[(stays["nights"] >= 1) & stays["visit_type"].eq("Hospital Encounter")]
    gm = pd.read_parquet(ROOT / "data/raw/rehab_reference_live/gmfcs_observations.parquet", columns=["person_id", "observation_date", "gmfcs_level"]).dropna()
    gm = gm.assign(person_id=gm["person_id"].astype(str), when=pd.to_datetime(gm["observation_date"]),
                   level=pd.to_numeric(gm["gmfcs_level"], errors="coerce").map(ROMAN)).dropna(subset=["level"]).sort_values("when")

    # Cross-fitted classifier: same features and penalty as the released model.
    coef = pd.read_csv(ROOT / "models/ae_classifier_v1/coefficients.csv", dtype={"phecode": str})
    features = [f"{float(p):g}" for p in coef["phecode"] if p != "(intercept)"]
    penalty = json.loads((ROOT / "models/ae_classifier_v1/model_card.json").read_text())["chosen_C"]
    dated = events.dropna(subset=["phecode"])[["person_id", "phecode", "visit_end"]].drop_duplicates()
    full = early_matrix(dated, pd.Series(pd.Timestamp.max, index=labels.index), features)
    folds = []
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(full, labels):
        folds.append((labels.index[test], LogisticRegression(C=penalty, max_iter=3000).fit(full.iloc[train], labels.iloc[train])))

    def assign(x: pd.DataFrame) -> pd.Series:
        return pd.concat([pd.Series(m.predict(x.loc[ids]), index=ids) for ids, m in folds]).reindex(x.index)

    def frame_at(years: float) -> pd.DataFrame:
        cut = first + pd.Timedelta(days=years * YEAR)
        ok = (cut < data_end) & ~(death <= cut)
        cut = cut[ok]
        x = early_matrix(dated, cut, features)
        mine = dated[dated["visit_end"] <= dated["person_id"].map(cut)]
        f = pd.DataFrame({"cut": cut, "early": assign_subset(x), "published": labels[cut.index],
                          "n_dx": mine.groupby("person_id")["phecode"].nunique().reindex(cut.index).fillna(0),
                          "age": (cut - birth[cut.index]).dt.days / YEAR,
                          "male": demo.loc[cut.index, "GENDER_SOURCE_VALUE"].astype(str).str.upper().str.startswith("M").astype(int),
                          "gmfcs": demo.loc[cut.index, "GMFCS_M"],
                          "last": last[cut.index], "death": death[cut.index]})
        f["event"] = f["death"].notna()
        f["time"] = (f["death"].fillna(data_end) - f["cut"]).dt.days.clip(lower=1) / YEAR
        early_gm = gm[gm["when"] <= gm["person_id"].map(cut)].groupby("person_id")["level"].last()
        f["gmfcs_early"] = early_gm.reindex(f.index)
        s = stays.assign(cut=stays["person_id"].map(cut)).dropna(subset=["cut"])
        f["prior_nights"] = s[s["visit_end"] <= s["cut"]].groupby("person_id")["nights"].sum().reindex(f.index).fillna(0)
        nxt = s[(s["visit_start"] > s["cut"]) & (s["visit_start"] <= s["cut"] + pd.Timedelta(days=2 * YEAR))]
        f["stay_next2"] = f.index.isin(nxt["person_id"])
        return f

    def assign_subset(x: pd.DataFrame) -> pd.Series:
        return pd.concat([pd.Series(m.predict(x.loc[keep]), index=keep) for ids, m in folds
                          if len(keep := x.index.intersection(ids))]).reindex(x.index)

    # Does this date-aware matrix still give the published clusters?
    check = {"full_record_agreement": float((assign(full) == labels).mean())}
    frames = {y: frame_at(y) for y in (1, 2, 3)}
    main_f = frames[2]
    assert main_f["gmfcs"].notna().all()
    base = ["gmfcs", "count"]

    rows = [{"analysis": "Primary: 2-year landmark", **compare(main_f, base)}]
    rows.append({"analysis": "2-year landmark, not adjusted for diagnosis count", **compare(main_f, ["gmfcs"])})
    rows += [{"analysis": f"{y}-year landmark", **compare(frames[y], base)} for y in (1, 3)]
    lv = main_f[main_f["event"] | (main_f["last"] > main_f["cut"])].copy()
    lv.loc[~lv["event"], "time"] = (lv["last"] - lv["cut"]).dt.days.clip(lower=1) / YEAR
    rows.append({"analysis": "Survivors censored at last visit", **compare(lv, base)})
    eg = main_f.dropna(subset=["gmfcs_early"]).assign(gmfcs=lambda d: d["gmfcs_early"])
    rows.append({"analysis": "GMFCS recorded before the landmark", **compare(eg, base)})
    # Post hoc: the main classifier learned from full records. This one learns to recognise the eventual
    # cluster from other children's first two years.
    early_x = early_matrix(dated, main_f["cut"], features)
    trained = pd.Series(index=main_f.index, dtype=object)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(early_x, main_f["published"]):
        fit = LogisticRegression(C=0.03, max_iter=3000).fit(early_x.iloc[train], main_f["published"].iloc[train])
        trained.iloc[test] = fit.predict(early_x.iloc[test])
    post = main_f.assign(early=trained)
    check["early_trained_agreement"] = float((trained == main_f["published"]).mean())
    rows.append({"analysis": "Post hoc: classifier trained on early records", **compare(post, base)})
    rows.append({"analysis": "Post hoc: same, not adjusted for diagnosis count", **compare(post, ["gmfcs"])})
    no_e = main_f[main_f["early"].ne("E")]
    tests = pd.DataFrame(rows)

    models = {"Age and sex": [], "+ GMFCS": ["gmfcs"], "+ GMFCS + diagnosis count": base,
              "+ GMFCS + A-E": ["gmfcs", "cluster"], "+ GMFCS + count + A-E": base + ["cluster"]}
    disc = []
    for name, terms in models.items():
        c = cv_concordance(main_f, terms, args.repeats)
        disc.append({"model": name, "c_index": np.nanmean(c), "low": np.nanpercentile(c, 2.5), "high": np.nanpercentile(c, 97.5)})
    disc = pd.DataFrame(disc)

    by = []
    for c in CLUSTERS:
        g = main_f[main_f["early"].eq(c)]
        t, e = g["time"].to_numpy(), g["event"].to_numpy()
        row = {"early_cluster": c, "children": len(g), "deaths": int(e.sum()), "mortality_5y_pct": 100 * cumulative_incidence(t, e, 5),
               "mortality_10y_pct": 100 * cumulative_incidence(t, e, 10)}
        by.append(row if len(g) >= args.min_cell else {"early_cluster": c, "children": f"<{args.min_cell}"})
    by = pd.DataFrame(by)

    # Overnight stays in the next two years, for children observed for all of them
    h = main_f[(main_f["cut"] + pd.Timedelta(days=2 * YEAR) <= data_end) & ~(main_f["death"] <= main_f["cut"] + pd.Timedelta(days=2 * YEAR))]
    y = h["stay_next2"].astype(int).to_numpy()
    hosp = []
    for name, terms in {"Age, sex, GMFCS, count": base, "+ earlier nights": base + ["stays"], "+ earlier nights + A-E": base + ["stays", "cluster"]}.items():
        x = design(h, terms)
        fit = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
        aucs = [roc_auc_score(y[te], LogisticRegression(C=1e3, max_iter=5000).fit(x.iloc[tr], y[tr]).predict_proba(x.iloc[te])[:, 1])
                for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=0).split(x, y)]
        hosp.append({"model": name, "children": len(h), "with_stay": int(y.sum()), "auc": np.mean(aucs), "loglik": fit.llf})
    hosp = pd.DataFrame(hosp)
    hosp_chi2 = 2 * (hosp["loglik"].iloc[2] - hosp["loglik"].iloc[1])

    # Which kind of diagnosis comes next?
    new = []
    for name, code in NEW_DIAGNOSES.items():
        when = dated[is_under(dated["phecode"], code)].groupby("person_id")["visit_end"].min().reindex(main_f.index)
        g = main_f[(main_f["last"] > main_f["cut"]) & ~(when <= main_f["cut"])].copy()
        when = when[g.index]
        g["event"] = when.notna()
        g["time"] = (when.fillna(g["last"]) - g["cut"]).dt.days.clip(lower=1) / YEAR
        res = compare(g, base)
        small, big = (cv_concordance(g, t, 2).mean() for t in (base, base + ["cluster"]))
        fit, names = cox(g, base + ["cluster"])
        hr = {f"hr_{c}_vs_A": np.exp(fit.params[list(names).index(f"cluster_{c}")]) for c in "BCDE"}
        new.append({"diagnosis": name, "children": len(g), "new_cases": int(g["event"].sum()), "lr_chi2": res["lr_chi2"], "p": res["p"],
                    "c_index_base": small, "c_index_with_AE": big, **hr})
    new = pd.DataFrame(new)
    new.insert(5, "p_holm", holm(new["p"].to_numpy()))

    # How early does the final cluster show?
    emerge = []
    for yrs in (0.5, 1, 2, 3, 5, 8):
        cut = (first + pd.Timedelta(days=yrs * YEAR))[lambda s: s <= last]
        pred = assign_subset(early_matrix(dated, cut, features))
        ref = labels[cut.index]
        emerge.append({"years": yrs, "children": len(cut), "agreement": (pred == ref).mean(), "guess_commonest": ref.value_counts(normalize=True).max(),
                       **{f"recall_{c}": (pred[ref == c] == c).mean() if (ref == c).sum() >= args.min_cell else np.nan for c in CLUSTERS}})
    emerge = pd.DataFrame(emerge)

    curve = pd.DataFrame([{"early_cluster": c, "years": t, "mortality_pct": 100 * cumulative_incidence(g["time"].to_numpy(), g["event"].to_numpy(), t)}
                          for c, g in main_f.groupby("early") if len(g) >= args.min_cell for t in np.arange(0, 10.5, 0.5)])
    for name, table in {"tests": tests, "discrimination": disc, "mortality_by_early_cluster": by, "hospital_stays": hosp.drop(columns="loglik"),
                        "new_diagnoses": new, "emergence": emerge, "mortality_curves": curve}.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    summary = {**check, "data_end_year": int(data_end.year), "median_followup_after_landmark": float(main_f["time"].median()),
               "median_dx_before_landmark": float(main_f["n_dx"].median()),
               "without_E": {k: v for k, v in _abcd(no_e, base).items()},
               "hospital_lr_chi2": hosp_chi2, "hospital_p": stats.chi2.sf(hosp_chi2, 4)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for t in (tests, disc, by, hosp, new, emerge):
        print(t.to_string(index=False, float_format=lambda v: f"{v:.4g}"), "\n")
    print(json.dumps(summary, indent=2, default=float))


def _abcd(frame: pd.DataFrame, base: list[str]) -> dict:
    """Do A-D still add information once early cluster E is left out?"""
    small, _ = cox(frame, base)
    big, _ = cox(frame, base + ["cluster"], drop=["cluster_E"])
    chi2 = 2 * (big.llf - small.llf)
    return {"children": len(frame), "deaths": int(frame["event"].sum()), "lr_chi2": chi2, "p": stats.chi2.sf(chi2, 3)}


if __name__ == "__main__":
    main()
