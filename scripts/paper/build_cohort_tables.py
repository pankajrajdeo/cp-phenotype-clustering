#!/usr/bin/env python3
"""Table 1 and Supplementary Tables S1 and S2, safe to publish.

- Table 1: cohort and clusters. GMFCS III-V and the smaller race groups are combined, so that no
  group under 40 children is shown or can be worked out. Visit rows use one measure throughout.
- S1: the Phecodes used for clustering, with chapter and multimorbidity group. No patient data.
- S2: how common each Phecode is in each cluster and cluster x GMFCS group, as whole percentages.

Output: outputs/reports/cohort_tables/. Read by build_supplementary_tables.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from display_names import display_name
from small_groups import MIN_COUNT, MIN_GROUP, combined_name, levels_to_combine

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data/original_reference"
CLUSTERS = ["A", "B", "C", "D", "E"]
GMFCS = ["I", "II", "III", "IV", "V"]


def share_label(count: int, total: int) -> str:
    """Whole percentage; an upper limit when it would rest on fewer than MIN_COUNT children."""
    if count == 0:
        return "0"
    if count < MIN_COUNT:
        return f"<{int(np.ceil(100 * MIN_COUNT / total))}"
    share = f"{100 * count / total:.0f}"
    return "<1" if share == "0" else share


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum.accumulate(p[order] * len(p) / np.arange(len(p), 0, -1)).clip(max=1)
    return out


def count_rows(values: pd.Series, clusters: pd.Series, levels: list[str], check: bool = True) -> list[dict]:
    """One row per level: n (%) overall and per cluster, percentages within the column."""
    table = pd.crosstab(values, clusters).reindex(index=levels, columns=CLUSTERS, fill_value=0)
    if check and (table.to_numpy() < MIN_GROUP).any():
        raise ValueError(f"A group under {MIN_GROUP} children would be shown")
    p = stats.chi2_contingency(pd.crosstab(values, clusters))[1]
    size = clusters.value_counts()
    return [{"Characteristic": level, "All children": f"{table.loc[level].sum():,} ({100 * table.loc[level].sum() / len(values):.1f}%)",
             **{c: f"{table.loc[level, c]:,} ({100 * table.loc[level, c] / size[c]:.1f}%)" for c in CLUSTERS}, "p": p} for level in levels]


def median_row(name: str, values: pd.Series, clusters: pd.Series, d: int = 1) -> dict:
    def fmt(v: pd.Series) -> str:
        q = v.quantile([0.25, 0.5, 0.75])
        return f"{q.iloc[1]:.{d}f} ({q.iloc[0]:.{d}f}–{q.iloc[2]:.{d}f})"
    groups = [values[clusters == c] for c in CLUSTERS]
    return {"Characteristic": name, "All children": fmt(values), **dict(zip(CLUSTERS, map(fmt, groups))), "p": stats.kruskal(*groups).pvalue}


def table1(demo: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    years = demo["VISIT_LENGTH"] / 365.25
    born, cp = (pd.to_datetime(demo[c], format="mixed") for c in ("BIRTH_DATETIME", "CP_DX_DATE"))
    race = demo["RACE_SOURCE_VALUE"].map({"White": "White", "Black or African American": "Black"}).fillna("Asian, multiracial, or other")
    female = demo["GENDER_SOURCE_VALUE"].map({"Female": "Female", "Male": "Male"})
    gmfcs = demo["GMFCS_M"].replace({"III": "GMFCS III–V", "IV": "GMFCS III–V", "V": "GMFCS III–V", "I": "GMFCS I", "II": "GMFCS II"})
    died = demo["DEATH_DATE"].notna().map({True: "Died", False: "Alive"})
    rows = [r for r in count_rows(female, clusters, ["Female", "Male"]) if r["Characteristic"] == "Female"]
    rows += count_rows(race, clusters, ["White", "Black", "Asian, multiracial, or other"])
    rows += count_rows(gmfcs, clusters, ["GMFCS I", "GMFCS II", "GMFCS III–V"])
    rows += count_rows(died, clusters, ["Died"], check=False)  # an outcome, not a group; see the package README
    rows += [median_row("Visits", demo["NUM_VISITS_TOTAL_FILTERED"], clusters, d=0), median_row("Years of care", years, clusters),
             median_row("Visits per year", demo["NUM_VISITS_TOTAL_FILTERED"] / years, clusters),
             median_row("Age at CP diagnosis, years", (cp - born).dt.days / 365.25, clusters)]
    out = pd.DataFrame(rows)
    size = clusters.value_counts()
    # one test per variable, then Benjamini-Hochberg over the variables
    tests = out.drop_duplicates("p")["p"]
    adjusted = dict(zip(tests, benjamini_hochberg(tests.to_numpy())))
    out["p"] = out["p"].map(lambda v: "<0.001" if adjusted[v] < 0.001 else f"{adjusted[v]:.3f}")
    head = {"Characteristic": "Children", "All children": f"{len(demo):,}", **{c: f"{size[c]:,}" for c in CLUSTERS}, "p": ""}
    return pd.concat([pd.DataFrame([head]), out], ignore_index=True).rename(columns={"p": "Adjusted p"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reports/cohort_tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    demo = pd.read_csv(REF / "cluster/cp_demo_subtype.csv", dtype={"PERSON_ID": str}).set_index("PERSON_ID")
    clusters = pd.read_csv(ROOT / "data/processed/paper_supplement/paper_labels.csv", dtype=str).set_index("person_id")["paper_cluster"].reindex(demo.index)
    t1 = table1(demo, clusters)
    t1.to_csv(args.out / "table1.csv", index=False)

    # The matrix used for clustering: 1,312 Phecodes (the unmapped-diagnosis indicator is dropped here)
    x = pd.read_parquet(ROOT / "data/processed/reference_rebuild/feature_matrix.parquet")
    x.index = [str(i).removesuffix("-ALL") for i in x.index]
    x = x.loc[demo.index, [c for c in x.columns if str(c) not in ("nan", "NaN")]]
    names = pd.read_csv(ROOT / "data/external/phecode/phecode_definitions1.2.csv", dtype=str)
    names.index = names["phecode"].map(lambda v: f"{float(v):g}")
    codes = [f"{float(c):g}" for c in x.columns]
    title = names["phenotype"].reindex(codes).to_numpy()

    fig5 = pd.read_csv(ROOT / "data/reference/figure5_phecode_rows.csv").drop_duplicates("phecode").set_index("phecode")
    broad = pd.read_excel(REF / "dict/phe_group.xlsx", dtype={"phecode": str}).dropna(subset=["phecode"]).drop_duplicates("phecode_str").set_index("phecode_str")
    s1 = pd.DataFrame({"Phecode": codes, "Name": title, "Phecode chapter (Level 0)": names["category"].reindex(codes).to_numpy(),
                       "Multimorbidity group (Level 1)": broad["Comorbidity"].reindex(title).to_numpy(),
                       "Figure 5 pattern (Level 2)": fig5["pattern"].reindex(title).map(lambda v: f"P{int(v)}" if pd.notna(v) else None).to_numpy(),
                       "Figure 5 group (Level 2)": fig5["phecode_group"].reindex(title).to_numpy()})
    s1["Name"] = s1["Name"].map(display_name, na_action="ignore")
    s1.to_csv(args.out / "S1_phecode_groups.csv", index=False)

    sizes = pd.crosstab(clusters, demo["GMFCS_M"]).reindex(index=CLUSTERS, columns=GMFCS)
    combine_in, levels = levels_to_combine(sizes, MIN_GROUP)
    s2 = {"Phecode": codes, "Name": title, "All children (%)": [share_label(int(n), len(x)) for n in x.sum()]}
    for c in CLUSTERS:
        inside = clusters.eq(c)
        parts = {c: inside}
        for g in GMFCS:
            if not (c in combine_in and g in levels):
                parts[f"{c}, GMFCS {g}"] = inside & demo["GMFCS_M"].eq(g)
        if c in combine_in:
            parts[f"{c}, GMFCS {combined_name(levels)}"] = inside & demo["GMFCS_M"].isin(levels)
        for name, mask in parts.items():
            if mask.sum() < MIN_GROUP:
                raise ValueError(f"{name} has fewer than {MIN_GROUP} children")
            s2[f"{name} (%)"] = [share_label(int(n), int(mask.sum())) for n in x[mask.to_numpy()].sum()]
    s2 = pd.DataFrame(s2)
    s2["Name"] = s2["Name"].map(display_name, na_action="ignore")
    s2.to_csv(args.out / "S2_phecode_prevalence.csv", index=False)
    print(t1.to_string(index=False))
    print(f"S1: {s1.shape}, named {s1['Name'].notna().sum()}, Level 1 {s1.iloc[:, 3].notna().sum()}, Level 2 {s1.iloc[:, 5].notna().sum()}; S2: {s2.shape}")


if __name__ == "__main__":
    main()
