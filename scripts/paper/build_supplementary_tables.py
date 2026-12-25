#!/usr/bin/env python3
"""Assemble Table 1 and the supplementary tables (S1, S2, S5-S17) into one Excel workbook plus CSVs.

Reads the outputs of the other scripts in scripts/paper/ and writes aggregate tables only
(no patient-level rows). Cluster x GMFCS groups under 40 children appear only as part of a
combined group (small_groups.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from display_names import display_name
from small_groups import MIN_COUNT, MIN_GROUP, combine, hide_small, row_percent_labels, upper_limit

TRANSFORMS = {"raw_binary": "Binary", "lognorm_1e4_log1p": "Normalized (10^4, log1p)"}
VARIANCE_COLUMNS = {
    "prevalence_threshold_patients": "Min. patients per code",
    "transform": "Representation",
    "n_patients": "Patients",
    "n_features": "Codes retained",
    "pc15_cumulative_variance": "Variance, first 15 PCs",
    "pc50_cumulative_variance": "Variance, first 50 PCs",
    "pcs_to_80_variance": "PCs for 80% variance",
    "ae_eta2_feature_space": "A–E η², all codes",
    "ae_eta2_pc15": "A–E η², first 15 PCs",
    "ae_eta2_pc50": "A–E η², first 50 PCs",
}


def variance_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)[list(VARIANCE_COLUMNS)].copy()
    frame["transform"] = frame["transform"].map(TRANSFORMS)
    return frame.round(4).rename(columns=VARIANCE_COLUMNS)


def run(args: argparse.Namespace) -> None:
    reports = Path(args.reports)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sheets: dict[str, pd.DataFrame] = {}
    index_rows = []

    def add(name: str, frame: pd.DataFrame, content: str, script: str) -> None:
        sheets[name] = frame
        index_rows.append({"Sheet": name, "Content": content, "Script (scripts/paper/)": script})

    add("S5_variance_phecode",
        variance_table(reports / "ae_explained_variance_by_prevalence/ae_explained_variance_by_prevalence.csv"),
        "Explained variance by Phecode prevalence threshold; clustering matrix, A–E fixed. Figure 6",
        "ae_explained_variance_by_prevalence.py")

    vocab = []
    for folder, name in [("phecode_supplement", "Phecode (supplement matrix)"), ("icd10cm", "ICD-10-CM"), ("snomed", "SNOMED CT")]:
        path = reports / f"ae_explained_variance_by_vocabulary/{folder}/ae_explained_variance_by_prevalence.csv"
        if path.exists():
            table = variance_table(path)
            table.insert(0, "Vocabulary", name)
            vocab.append(table)
    if vocab:
        add("S6_variance_vocabularies", pd.concat(vocab), "Same analysis for Phecode, ICD-10-CM and SNOMED CT. Figure S1",
            "export_vocabulary_matrices.py + ae_explained_variance_by_prevalence.py")

    place = reports / "subcluster_placement_accuracy"
    accuracy = pd.read_csv(place / "placement_accuracy.csv").drop(columns=["chosen_C_per_fold"]).round(4)
    meta = json.loads((place / "placement_accuracy.json").read_text())["meta"]
    add("S7a_placement_accuracy", accuracy,
        f"Cross-validated placement from {meta['n_features'] - 1} Phecodes and the unmapped-diagnosis indicator (stratified {meta['folds']}-fold). Figure 7a",
        "subcluster_placement_accuracy.py")
    add("S7b_25_subcluster_errors",
        pd.DataFrame(list(meta["subcluster_error_decomposition"].items()), columns=["Outcome", "Share of children"]).round(4),
        "25-subcluster predictions split into A–E and GMFCS parts", "subcluster_placement_accuracy.py")
    add("S7c_GMFCS_confusion", row_percent_labels(pd.read_csv(place / "gmfcs_confusion.csv", index_col=0)).reset_index(),
        "Recorded (rows) vs predicted GMFCS level, % of row; < marks fewer than 10 children. Figure 7b", "subcluster_placement_accuracy.py")

    assoc_dir = reports / "ae_gmfcs_association"
    assoc = json.loads((assoc_dir / "ae_gmfcs_association.json").read_text())
    a = assoc["association"]
    stats_rows = [
        ("Children", a["n_patients"]), ("Chi-square", round(a["chi2"], 1)), ("Degrees of freedom", a["dof"]),
        ("p-value", f"{a['p_value']:.2e}"), ("Cramér's V", round(a["cramers_v"], 3)),
        ("Adjusted Rand index", round(a["adjusted_rand_index"], 3)),
        ("Normalized mutual information", round(a["normalized_mutual_information"], 3)),
    ]
    for key, label in [("predict_ae_from_gmfcs", "A–E from GMFCS"), ("predict_gmfcs_from_ae", "GMFCS from A–E")]:
        stats_rows += [(f"{label}: accuracy", round(assoc[key]["accuracy"], 3)),
                       (f"{label}: most-frequent-class baseline", round(assoc[key]["no_information_baseline"], 3)),
                       (f"{label}: Goodman–Kruskal λ", round(assoc[key]["goodman_kruskal_lambda"], 3))]
    counts = pd.read_csv(assoc_dir / "ae_by_gmfcs_counts.csv", index_col=0)
    shown = combine(counts)
    merged = [c for c in shown.columns if c not in counts.columns]

    def label_hidden(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.astype(object)
        frame[merged] = frame[merged].fillna("")
        return frame.fillna(f"in {merged[0]}" if merged else "").reset_index()

    note = "clusters with a group under 40 children show the higher levels combined"
    add("S8a_AE_by_GMFCS_counts", label_hidden(shown), f"Children in each A–E x GMFCS subcluster; {note}. Figure 3a",
        "ae_gmfcs_association.py")
    add("S8b_AE_by_GMFCS_percent", label_hidden((shown.div(counts.sum(axis=1), axis=0) * 100).round(1)),
        f"GMFCS composition of each cluster (%); {note}", "ae_gmfcs_association.py")
    add("S8c_association", pd.DataFrame(stats_rows, columns=["Statistic", "Value"]),
        "Association and cross-prediction between A–E and GMFCS", "ae_gmfcs_association.py")
    eta = pd.read_csv(assoc_dir / "eta2_by_grouping.csv")
    eta["transform"] = eta["transform"].map(TRANSFORMS)
    add("S8d_eta2_by_grouping", eta.round(4),
        "Variance explained (η²) by GMFCS, A–E and the 25 subclusters; Phecodes in at least 50 children plus the unmapped-diagnosis indicator. Figure 3b", "ae_gmfcs_association.py")

    stab = reports / "cluster_stability"
    if (stab / "resolution_sweep.csv").exists():
        add("S9a_resolution_sweep", pd.read_csv(stab / "resolution_sweep.csv").round(4),
            "Clusters, modularity and agreement by Leiden resolution; subsample stability. Figure 8a-b", "cluster_stability.py")
        add("S9b_cluster_jaccard", pd.read_csv(stab / "cluster_jaccard_stability.csv").round(4),
            "Cluster-wise Jaccard stability over 80% subsamples. Figure 8c", "cluster_stability.py")
        add("S9c_parameter_sensitivity", pd.read_csv(stab / "parameter_sensitivity.csv").round(4),
            "Sensitivity to graph PCs, neighbours and random seed at resolution 0.5", "cluster_stability.py")

    core = reports / "cluster_core_membership"
    if (core / "core_membership_by_cluster.csv").exists():
        add("S9d_core_membership", pd.read_csv(core / "core_membership_by_cluster.csv").drop(columns=["share_gmfcs_IV_V_all", "share_gmfcs_IV_V_core"]).round(4),
            "Core members (assigned to their cluster in >= 80% of 100 Leiden seeds) by cluster. Figure 8d",
            "cluster_core_membership.py")
    if (core / "silhouette_by_cluster_count.csv").exists():
        add("S9e_silhouette", pd.read_csv(core / "silhouette_by_cluster_count.csv").round(4),
            "Silhouette coefficient (first 15 PCs) for Leiden solutions with 3-10 clusters", "cluster_core_membership.py")

    prog = reports / "prognostic_value"
    if (prog / "nested_model_tests.csv").exists():
        add("S10a_nested_tests", pd.read_csv(prog / "nested_model_tests.csv").round(4),
            "Does A–E add to GMFCS (and vice versa)? Mortality (Firth) and care use (OLS)", "prognostic_value.py")
        add("S10b_mortality_auc", pd.read_csv(prog / "mortality_cv_auc.csv").round(4),
            "Cross-validated mortality AUC by model. Figure 9a", "prognostic_value.py")
        add("S10c_mortality_odds_ratios", pd.read_csv(prog / "mortality_firth_coefficients.csv").round(4),
            "Firth odds ratios, GMFCS + A–E model (references: GMFCS I, cluster A)", "prognostic_value.py")
        add("S10f_mortality_diagnosis_count", pd.read_csv(prog / "mortality_adjusted_for_diagnosis_count.csv").round(4),
            "Mortality added by A-E beyond GMFCS, before and after adjusting for the number of distinct Phecodes. Figure S5a", "prognostic_value.py")
        add("S10d_encounters_r2", pd.read_csv(prog / "encounters_r2.csv").round(4),
            "Care use (log encounters): R² by model", "prognostic_value.py")
        strat = pd.read_csv(prog / "mortality_by_gmfcs_and_cluster.csv")
        strat["mortality"] = upper_limit((100 * strat["mortality"]).round(1), strat["n"])
        strat["deaths"] = strat["deaths"].astype(object).where(strat["deaths"] >= MIN_COUNT, f"<{MIN_COUNT}")
        strat = strat.rename(columns={"mortality": "mortality_pct"})
        add("S10e_mortality_by_subcluster", strat,
            "Mortality by cluster within GMFCS level; groups under 40 children are shown only in a combined group; < marks fewer than 10 deaths. Figure 9b", "prognostic_value.py")

    contrast = reports / "contrast_feature_curves"
    if (contrast / "summary.json").exists():
        rows = [{"contrast": k, **v} for k, v in json.loads((contrast / "summary.json").read_text()).items()]
        add("S12a_contrast_features", pd.DataFrame(rows).round(4),
            "Phecodes needed per cluster contrast: AUC with top-1/5/20 and all Phecodes; k reaching 95% of max AUC. Figure 10a",
            "contrast_feature_curves.py")
        add("S12b_contrast_top_features", pd.read_csv(contrast / "top_features_by_contrast.csv").assign(phenotype=lambda d: d["phenotype"].map(display_name, na_action="ignore")),
            "Ten most different Phecodes per contrast, with prevalence in each group", "contrast_feature_curves.py")
    vocab_rows = []
    for folder, name in [("phecode", "Phecode"), ("icd10cm", "ICD-10-CM"), ("snomed", "SNOMED CT")]:
        f = reports / "contrast_feature_curves_by_vocabulary" / folder / "summary.json"
        if f.exists():
            vocab_rows += [{"vocabulary": name, "contrast": k, **v} for k, v in json.loads(f.read_text()).items()]
    if vocab_rows:
        add("S12c_contrast_by_vocabulary", pd.DataFrame(vocab_rows).round(4),
            "Contrast feature curves repeated for Phecode, ICD-10-CM and SNOMED CT. Figure S4", "contrast_feature_curves.py")

    noise = reports / "label_noise_robustness"
    if (noise / "noise_summary.csv").exists():
        add("S13a_label_noise", pd.read_csv(noise / "noise_summary.csv").round(4),
            "A-E label noise; GMFCS noise (adjacent, random); GMFCS missing and predicted from codes. Figure 10b-c",
            "label_noise_robustness.py")
        mort = json.loads((noise / "mortality_contrasts.json").read_text())
        add("S13b_mortality_E", pd.DataFrame([
            ("Cluster E vs all others, odds ratio (adjusted for GMFCS, sex, age at diagnosis, follow-up)", round(mort["E_vs_all_others_OR_adjusted_for_GMFCS"], 2)),
            ("95% CI", f"{mort['E_vs_all_others_95CI'][0]:.2f}-{mort['E_vs_all_others_95CI'][1]:.2f}"),
            ("Deaths in cluster E / all deaths", f"{mort['deaths_in_E']} / {mort['deaths_total']}"),
            ("Excluding E: penalized LR chi2 for A-D beyond GMFCS (df 3)", round(mort["excluding_E_LR_chi2_A_to_D_beyond_GMFCS"], 2)),
            ("Excluding E: p-value", f"{mort['excluding_E_p_value']:.3f}"),
        ], columns=["Measure", "Value"]), "Mortality: cluster E versus all others, and A-D without E", "label_noise_robustness.py")

    official = reports / "pedsnet_linkage"
    if (official / "pedsnet_linkage_summary.json").exists():
        s = json.loads((official / "pedsnet_linkage_summary.json").read_text())
        add("S14a_pedsnet_same_child", pd.DataFrame(
            [(k, v) for k, v in s.items() if not isinstance(v, dict)] + [(f"agreement {k}", v) for k, v in s["per_cluster_agreement"].items()],
            columns=["Measure", "Value"]),
            "Paper cohort linked to the CCHMC PEDSnet copy by the official crosswalk; frozen A-E model vs published cluster. Figure S3",
            "pedsnet/link_and_compare.py")
        add("S14b_pedsnet_confusion", row_percent_labels(pd.read_csv(official / "paper_vs_model_confusion.csv", index_col=0)).reset_index(),
            "Published cluster (rows) vs frozen model on the PEDSnet record (columns), % of row; < marks fewer than 10 children", "pedsnet/link_and_compare.py")
    newk = reports / "pedsnet_new_children"
    if (newk / "summary.json").exists():
        ns = json.loads((newk / "summary.json").read_text())
        new = pd.concat({
            "recorded GMFCS": pd.read_csv(newk / "profile_new_with_recorded_gmfcs.csv", index_col=0),
            "no GMFCS (predicted)": pd.read_csv(newk / "profile_new_without_gmfcs_predicted.csv", index_col=0)}).reset_index().rename(columns={"level_0": "group", "level_1": "cluster"})
        new["gmfcs_iv_v_pct"] = hide_small(new["gmfcs_iv_v_pct"], new["n"], MIN_GROUP).astype(object).where(lambda v: v.notna(), "not shown")
        new["mortality_pct"] = upper_limit(new["mortality_pct"], new["n"])
        add("S14c_new_children", new,
            "PEDSnet CP children not in the paper cohort: cluster size, GMFCS IV-V, mortality. "
            "GMFCS IV-V is not shown where it describes fewer than 40 children; < marks fewer than 10 deaths. Figure S2",
            "pedsnet/new_children_profile.py")
        add("S14d_gmfcs_out_of_sample", pd.DataFrame(list(ns["gmfcs_model_out_of_sample"].items()), columns=["Measure", "Value"]).round(4),
            "GMFCS model on new PEDSnet children with a recorded level (never seen by the model)", "pedsnet/new_children_profile.py")

    era = reports / "coding_era_sensitivity"
    if (era / "summary.json").exists():
        es = json.loads((era / "summary.json").read_text())
        add("S15a_coding_era_agreement", pd.DataFrame(es["era_split"]).round(4),
            "Same child classified from ICD-9-era and ICD-10-era codes separately, with a same-vocabulary control",
            "coding_era_sensitivity.py")
        by_era = pd.read_csv(era / "coding_era_by_cluster.csv")
        for col in ("pct_icd9_only", "pct_icd10_only", "pct_both"):  # fractions in the report
            by_era[col] = upper_limit((100 * by_era[col]).round(1), by_era["children"], MIN_GROUP)
        add("S15b_coding_era_by_cluster", by_era.round(4),
            "Share of each cluster's codes and children by coding era; < marks fewer than 40 children", "coding_era_sensitivity.py")
        add("S15c_same_term_same_phecode", pd.DataFrame(
            list(es["terms"].items()) + [("cramers_v_era_vs_cluster", es["era_vs_cluster"]["cramers_v"])],
            columns=["Measure", "Value"]).round(4),
            "Terms recorded under both vocabularies for the same child: do they reach the same Phecode?",
            "coding_era_sensitivity.py")

    early = reports / "landmark_prognosis"
    if early.exists():
        for name, file, content in [
            ("S16a_early_record_tests", "tests", "Later death: does the cluster from the early record add to age, sex, GMFCS and diagnosis count? Rows marked post hoc were added after the primary result"),
            ("S16b_early_discrimination", "discrimination", "Cross-validated C-index for death after the first two years. Figure S5b"),
            ("S16c_mortality_early_cluster", "mortality_by_early_cluster", "Mortality 5 and 10 years after the first two years of records, by cluster at that time"),
            ("S16d_later_hospital_stays", "hospital_stays", "Any overnight hospital stay in the following two years"),
            ("S16e_later_new_diagnoses", "new_diagnoses", "First-time diagnoses after the first two years (Holm-corrected over six)"),
            ("S16f_when_cluster_shows", "emergence", "Share of children already in their published cluster, by years of records. Figure S5c")]:
            frame = pd.read_csv(early / f"{file}.csv").round(4)
            if file == "mortality_by_early_cluster":
                few = frame["deaths"] < MIN_COUNT
                frame = frame.astype(object)
                frame.loc[few, "deaths"] = f"<{MIN_COUNT}"
                frame.loc[few, [c for c in frame if c.startswith("mortality_")]] = "not shown"
            add(name, frame, content, "landmark_prognosis.py")

    # S17: the same analysis in PEDSnet children who are not in the paper
    again = reports / "landmark_new_children"
    if (again / "tests.csv").exists():
        for name, file, content in [
            ("S17a_new_children_tests", "tests", "PEDSnet children not in the study cohort: does the cluster from the early record add to age, sex, predicted GMFCS and diagnosis count? Last row: the study cohort with PEDSnet's longer follow-up"),
            ("S17b_effect_by_cluster", "posthoc_cluster_effects", "Post hoc: hazard ratio for later death, each cluster vs A, in both groups and pooled"),
            ("S17c_discrimination", "discrimination", "Cross-validated C-index for later death, PEDSnet children not in the study cohort"),
            ("S17d_mortality", "mortality_by_early_cluster", "Mortality after the first two years of records, by cluster at that time. Fewer than 10 deaths: hidden"),
            ("S17e_later_new_diagnoses", "new_diagnoses", "First-time diagnoses after the first two years (Holm-corrected over six)")]:
            add(name, pd.read_csv(again / f"{file}.csv").round(4), content, "../pedsnet/landmark_new_children.py")

    cohort = reports / "cohort_tables"
    if cohort.exists():
        for name, file, content in [
            ("Table1", "table1", "Table 1. Count (percent of column) or median (interquartile range)"),
            ("S1_phecode_groups", "S1_phecode_groups", "Phecodes used for clustering, with chapter and multimorbidity groups. No patient data"),
            ("S2_phecode_prevalence", "S2_phecode_prevalence", "Percentage of children with each Phecode; '<' marks fewer than 10 children")]:
            add(name, pd.read_csv(cohort / f"{file}.csv", dtype=str), content, "build_cohort_tables.py")

    release = Path(args.release_audit)
    if release.exists():
        audit = json.loads(release.read_text())
        r = audit["release_file"]
        rows = [
            ("Children", r["n_records"]), ("Phecodes (plus an unmapped-diagnosis indicator)", r["n_phecodes"] - 1),
            ("Cluster x GMFCS groups under 40 children (5 levels)", int((counts < MIN_GROUP).to_numpy().sum())),
            ("Smallest cluster x GMFCS group (I, II, III–V)", r["collapsed_gmfcs_min_subgroup"]),
            ("Children with a unique Phecode profile", r["records_unique_on_phecode_profile"]),
            (f"Phecodes recorded in fewer than {audit['min_group_size_commitment']} children",
             r[f"phecodes_in_fewer_than_{audit['min_group_size_commitment']}_patients"]),
        ]
        add("S11_data_release_audit", pd.DataFrame(rows, columns=["Measure", "Value"]),
            "Disclosure-risk summary for the controlled-access matrix cp_multimorbidity_matrix_v1", "data_release_audit.py")

    workbook = out / "supplementary_tables.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame(index_rows).to_excel(writer, sheet_name="Index", index=False)
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
        for ws in writer.sheets.values():
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col) + 2
                ws.column_dimensions[col[0].column_letter].width = min(70, max(10, width))
    for name, frame in sheets.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    print(f"wrote {workbook} ({len(sheets)} tables)")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", default=root / "outputs/reports")
    parser.add_argument("--release-audit", default=root / "outputs/data_release/data_release_audit.json")
    parser.add_argument("--out", default=root / "outputs/supplementary_tables")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
