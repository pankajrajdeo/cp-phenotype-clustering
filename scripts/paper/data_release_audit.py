#!/usr/bin/env python3
"""Disclosure-risk audit and de-identified release file for the patient-level matrix.

Shared patient-level data must contain no direct identifiers, no dates and no identifiable small groups, and
access is controlled by a data use agreement (DUA). This script:

1. Audits a candidate file (--candidate) for direct identifiers, dates, exact quasi-identifiers, small A-E x GMFCS
   subgroups and k-anonymity on combinations of quasi-identifiers.
2. Writes a de-identified release file for controlled access: the binary Phecode
   matrix used for clustering (Phecode Map v1.2), with random study IDs (no key is kept
   in the release), cluster, GMFCS (full and collapsed), sex, age at CP diagnosis, age
   at first record and years of follow-up as whole years, and no dates, race, exact
   visit counts or death. These defaults follow the study's stated sharing commitments;
   the flags below change them only with governance approval.
3. Re-audits the release file and reports whether it meets the minimum group size.

The release file is written under outputs/ (git-ignored) and must never be committed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import secrets
from pathlib import Path

import numpy as np
import pandas as pd

GMFCS = ["I", "II", "III", "IV", "V"]
COLLAPSED = {"I": "I", "II": "II", "III": "III-V", "IV": "III-V", "V": "III-V"}
DIRECT_IDENTIFIER_HINTS = ["person_id", "mrn", "name", "address", "zip", "phone", "email", "ssn"]
DATE_HINTS = ["date", "birth", "dob", "year_of_birth", "datetime"]

QUASI_IDENTIFIERS = ["NUM_VISITS", "VISIT_Duration", "RACE", "DEATH", "CP_DX_AGE_INT"]


def _load_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def subgroup_sizes(cluster: pd.Series, gmfcs: pd.Series) -> pd.DataFrame:
    return pd.crosstab(cluster, gmfcs)


def k_anonymity(frame: pd.DataFrame, columns: list[str], thresholds: list[int]) -> dict:
    sizes = frame.groupby(columns, dropna=False)[columns[0]].transform("size")
    out = {"quasi_identifiers": columns, "min_class_size": int(sizes.min()), "unique_records": int((sizes == 1).sum())}
    for t in thresholds:
        out[f"records_in_classes_below_{t}"] = int((sizes < t).sum())
    return out


def audit_frame(frame: pd.DataFrame, cluster_col: str, gmfcs_col: str, qi_sets: list[list[str]],
                thresholds: list[int], phecode_cols: list[str]) -> dict:
    cols_lower = {c: str(c).lower() for c in frame.columns if c not in phecode_cols}
    identifiers = [c for c, low in cols_lower.items() if any(h in low for h in DIRECT_IDENTIFIER_HINTS)]
    dates = [c for c, low in cols_lower.items() if any(h in low for h in DATE_HINTS)]
    sizes = subgroup_sizes(frame[cluster_col], frame[gmfcs_col])
    flat = sizes.stack()
    prevalence = frame[phecode_cols].astype(float).gt(0).sum(axis=0) if phecode_cols else pd.Series(dtype=float)
    return {
        "n_records": int(len(frame)),
        "n_phecodes": len(phecode_cols),
        "identifier_like_columns": identifiers,
        "date_like_columns": dates,
        "subgroups": {f"{a} x {b}": int(v) for (a, b), v in flat.items()},
        "min_subgroup": int(flat.min()),
        **{f"subgroups_below_{t}": {f"{a} x {b}": int(v) for (a, b), v in flat[flat < t].items()} for t in thresholds},
        **{f"phecodes_in_fewer_than_{t}_patients": int((prevalence < t).sum()) for t in thresholds},
        "k_anonymity": [k_anonymity(frame, qi, thresholds) for qi in qi_sets if all(c in frame.columns for c in qi)],
    }


def run(args: argparse.Namespace) -> None:
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    thresholds = sorted(set(args.thresholds + [args.min_group]))

    # 1. Audit the candidate file -----------------------------------------------------
    raw = pd.read_excel(args.candidate, header=0)
    raw = raw[raw.iloc[:, 0].astype(str).str.strip() != "phe_category"].copy()
    meta_cols = [c for c in raw.columns[:9]]
    phe_cols_candidate = [c for c in raw.columns[9:]]
    raw["DEATH"] = pd.to_numeric(raw["DEATH"], errors="coerce")
    qi_candidate = [
        ["GENDER_SOURCE_VALUE", "RACE", "GMFCS", "Cluster"],
        ["GENDER_SOURCE_VALUE", "RACE", "GMFCS", "Cluster", "CP_DX_AGE_INT"],
        ["GENDER_SOURCE_VALUE", "RACE", "GMFCS", "Cluster", "CP_DX_AGE_INT", "DEATH"],
        ["GENDER_SOURCE_VALUE", "RACE", "GMFCS", "Cluster", "CP_DX_AGE_INT", "NUM_VISITS"],
        ["VISIT_Duration"],
        ["NUM_VISITS", "VISIT_Duration"],
    ]
    candidate_audit = audit_frame(raw, "Cluster", "GMFCS", qi_candidate, thresholds, phe_cols_candidate)
    candidate_audit["note_on_ids"] = (
        "database person identifiers can be linked inside the institution and must be replaced"
    )
    candidate_audit["metadata_columns"] = [str(c) for c in meta_cols]

    # 2. Build the release file -------------------------------------------------------
    association = _load_module("ae_gmfcs_association")
    variance = _load_module("ae_explained_variance_by_prevalence")
    from cp_phenotype.cluster import load_feature_matrix

    labels = association.load_supplement(root / "data/original_reference/cluster/cp_cluster_sup_v4.csv")
    matrix = load_feature_matrix(root / "data/processed/reference_rebuild/feature_matrix.parquet")
    matrix.index = matrix.index.map(variance.clean_person_id)
    matrix = (matrix > 0).astype(np.uint8)
    demo = pd.read_csv(root / "data/original_reference/cluster/cp_demo_subtype.csv", low_memory=False)
    demo.index = demo["PERSON_ID"].astype(str).str.strip()
    birth = pd.to_datetime(demo["BIRTH_DATETIME"], errors="coerce")
    first = pd.to_datetime(demo["FIRST_VISIT_DATETIME"], errors="coerce")
    demo_out = pd.DataFrame(
        {
            "sex": demo["GENDER_SOURCE_VALUE"].astype(str),
            "age_at_cp_diagnosis_years": pd.to_numeric(demo["CP_DX_AGE_INT"], errors="coerce").round(),
            "age_at_first_record_years": np.floor((first - birth).dt.days / 365.25).clip(lower=0),  # prenatal/neonatal records -> 0
            "years_of_follow_up": np.round(pd.to_numeric(demo["VISIT_LENGTH"], errors="coerce") / 365.25),
        },
        index=demo.index,
    )
    ids = matrix.index.intersection(labels.index).intersection(demo_out.index)
    release = pd.concat(
        [
            labels.loc[ids, ["Cluster", "GMFCS"]].rename(columns={"Cluster": "cluster", "GMFCS": "gmfcs"}),
            demo_out.loc[ids],
        ],
        axis=1,
    )
    release["gmfcs_collapsed"] = release["gmfcs"].map(COLLAPSED)
    if args.gmfcs == "collapsed":
        release = release.drop(columns=["gmfcs"])
    release = pd.concat([release, matrix.loc[ids]], axis=1)
    # Random study IDs; rows shuffled so order does not encode the original IDs. No key is written.
    rng = np.random.default_rng(secrets.randbits(64))
    release = release.iloc[rng.permutation(len(release))]
    release.index = [f"CP{n:05d}" for n in range(1, len(release) + 1)]
    release.index.name = "study_id"

    gm_col = "gmfcs" if "gmfcs" in release.columns else "gmfcs_collapsed"
    phe_release = [c for c in matrix.columns]
    qi_release = [
        ["sex", gm_col, "cluster"],
        ["sex", gm_col, "cluster", "age_at_cp_diagnosis_years"],
        ["sex", gm_col, "cluster", "age_at_cp_diagnosis_years", "years_of_follow_up"],
    ]
    release_audit = audit_frame(release, "cluster", gm_col, qi_release, thresholds, phe_release)
    collapsed = subgroup_sizes(release["cluster"], release["gmfcs_collapsed"]).stack()
    release_audit["collapsed_gmfcs_min_subgroup"] = int(collapsed.min())
    full_sizes = subgroup_sizes(labels.loc[ids, "Cluster"], labels.loc[ids, "GMFCS"]).stack()
    release_audit["full_gmfcs_min_subgroup"] = int(full_sizes.min())
    release_audit["meets_min_group_full_gmfcs"] = bool(full_sizes.min() >= args.min_group)
    profiles = release[phe_release].astype(np.uint8).astype(str).agg("".join, axis=1)
    release_audit["records_unique_on_phecode_profile"] = int((profiles.map(profiles.value_counts()) == 1).sum())
    release_audit["meets_min_group_collapsed_gmfcs"] = bool(collapsed.min() >= args.min_group)

    release_dir = out_dir / "release_controlled_access"
    release_dir.mkdir(parents=True, exist_ok=True)
    release.reset_index().to_csv(release_dir / "cp_multimorbidity_matrix_v1.csv.gz", index=False, compression="gzip")
    dictionary = pd.DataFrame(
        [
            ("study_id", "Random study identifier (CP00001, CP00002, ...). No link to any institutional identifier is distributed."),
            ("cluster", "Published multimorbidity cluster, A-E."),
            ("gmfcs", "Gross Motor Function Classification System level, I-V (most recent recorded)."),
            ("gmfcs_collapsed", "GMFCS collapsed to I, II, III-V so that every cluster x level group has at least "
                                f"{int(collapsed.min())} children."),
            ("sex", "Sex as recorded (Female, Male)."),
            ("age_at_cp_diagnosis_years", "Age at first CP diagnosis, whole years."),
            ("age_at_first_record_years", "Age at first recorded encounter, whole years."),
            ("years_of_follow_up", "Years between first and last recorded encounter, rounded to whole years."),
            ("<Phecode columns>", f"{len(phe_release)} Phecodes (Phecode Map v1.2), 1 = recorded at any encounter, 0 = not "
                                  "recorded. This is the feature matrix used for clustering (Phecodes present in at least "
                                  "4 patients after excluding CP-defining codes)."),
        ],
        columns=["column", "description"],
    )
    if args.gmfcs == "collapsed":
        dictionary = dictionary[dictionary["column"] != "gmfcs"]
    dictionary.to_csv(release_dir / "data_dictionary.csv", index=False)

    summary = {"candidate_supplementary_table_1": candidate_audit, "release_file": release_audit,
               "min_group_size_commitment": args.min_group, "gmfcs_in_release": args.gmfcs}
    (out_dir / "data_release_audit.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    def ktable(rows):
        lines = ["| Quasi-identifiers | Smallest class | Unique records | " + " | ".join(f"Records in classes < {t}" for t in thresholds) + " |",
                 "| --- | --- | --- | " + " | ".join("---" for _ in thresholds) + " |"]
        for r in rows:
            lines.append(f"| {', '.join(r['quasi_identifiers'])} | {r['min_class_size']} | {r['unique_records']} | "
                         + " | ".join(str(r[f'records_in_classes_below_{t}']) for t in thresholds) + " |")
        return lines

    md = [
        "# Data Release Audit",
        "",
        f"Commitment checked: no cluster x GMFCS group smaller than {args.min_group} children; no direct identifiers or dates; "
        "access only under a data use agreement.",
        "",
        "## 1. Candidate file",
        "",
        f"- Records: {candidate_audit['n_records']:,}; Phecode columns: {candidate_audit['n_phecodes']}",
        f"- Identifier-like columns: {candidate_audit['identifier_like_columns']} ({candidate_audit['note_on_ids']})",
        f"- Smallest cluster x GMFCS group: {candidate_audit['min_subgroup']}",
        f"- Groups below {args.min_group}: {candidate_audit[f'subgroups_below_{args.min_group}']}",
        "- Quasi-identifiers present: " + ", ".join(c for c in QUASI_IDENTIFIERS if c in raw.columns),
        "",
        *ktable(candidate_audit["k_anonymity"]),
        "",
        "## 2. Controlled-access release file",
        "",
        f"- File: `release_controlled_access/cp_multimorbidity_matrix_v1.csv.gz` ({release_audit['n_records']:,} children x "
        f"{release_audit['n_phecodes'] - 1} Phecodes and an unmapped-diagnosis indicator) with `data_dictionary.csv`",
        "- Removed: institutional IDs, all dates, race, exact visit counts, exact care duration, death",
        f"- Smallest cluster x GMFCS group: full GMFCS {release_audit['full_gmfcs_min_subgroup']}; "
        f"collapsed GMFCS (I, II, III-V) {release_audit['collapsed_gmfcs_min_subgroup']}",
        f"- Meets the {args.min_group}-child commitment: full GMFCS {release_audit['meets_min_group_full_gmfcs']}; "
        f"collapsed GMFCS {release_audit['meets_min_group_collapsed_gmfcs']}",
        f"- Phecodes recorded in fewer than {args.min_group} children: {release_audit[f'phecodes_in_fewer_than_{args.min_group}_patients']} "
        "(rare diagnoses can single out a child in combination)",
        f"- Children whose Phecode profile is unique in the cohort: {release_audit['records_unique_on_phecode_profile']:,} of "
        f"{release_audit['n_records']:,}. A patient-level diagnosis matrix cannot be made k-anonymous; protection rests on "
        "removing identifiers and dates, keeping cluster x GMFCS groups at or above the minimum size, and access under a DUA.",
        "",
        *ktable(release_audit["k_anonymity"]),
        "",
    ]
    (out_dir / "data_release_audit.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=root)
    parser.add_argument("--candidate", default=root / "misc/CP_subcluster_onedrive/supplementary/supplementary_table1.xlsx")
    parser.add_argument("--out", default=root / "outputs/data_release")
    parser.add_argument("--min-group", type=int, default=40)
    parser.add_argument("--thresholds", type=int, nargs="+", default=[11, 25, 40])
    parser.add_argument("--gmfcs", choices=["collapsed", "both"], default="collapsed",
                        help="collapsed: release only GMFCS I, II, III-V; both: also include full GMFCS (needs approval)")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
