#!/usr/bin/env bash
# Reproduce every manuscript analysis, table and figure from the controlled reference files.
# Run from the repository root with the project environment active:
#   bash scripts/paper/run_all.sh
# Outputs: outputs/reports/<analysis>/ (tables) and outputs/figures/ (PDF, SVG, PNG).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python}

echo "[1/9] Explained variance by Phecode prevalence"
$PY scripts/paper/ae_explained_variance_by_prevalence.py

echo "[2/9] Vocabulary matrices and explained variance"
$PY scripts/paper/export_vocabulary_matrices.py
for vocab in phecode icd10cm snomed; do
  out=$vocab; [ "$vocab" = phecode ] && out=phecode_supplement
  $PY scripts/paper/ae_explained_variance_by_prevalence.py \
    --matrix "data/processed/vocabulary_matrices/$vocab/feature_matrix.parquet" \
    --phecode-definitions "data/processed/vocabulary_matrices/$vocab/definitions.csv" \
    --out "outputs/reports/ae_explained_variance_by_vocabulary/$out"
done

echo "[3/9] A-E vs GMFCS association"
$PY scripts/paper/ae_gmfcs_association.py

echo "[4/9] Placement accuracy"
$PY scripts/paper/subcluster_placement_accuracy.py

echo "[5/9] Cluster stability and resolution choice"
$PY scripts/paper/cluster_stability.py
$PY scripts/paper/cluster_core_membership.py

echo "[6/9] Prognostic value beyond GMFCS"
$PY scripts/paper/prognostic_value.py
$PY scripts/paper/landmark_prognosis.py

echo "[6b] Features per distinction, label noise, mortality by contrast"
$PY scripts/paper/contrast_feature_curves.py
for vocab in phecode icd10cm snomed; do
  $PY scripts/paper/contrast_feature_curves.py --any-codes \
    --matrix "data/processed/vocabulary_matrices/$vocab/feature_matrix.parquet" \
    --definitions "data/processed/vocabulary_matrices/$vocab/definitions.csv" \
    --out "outputs/reports/contrast_feature_curves_by_vocabulary/$vocab"
done
$PY scripts/paper/label_noise_robustness.py
if [ -f data/processed/rehab_cp_condition_dx_system_paper_ids/phecode_events.parquet ]; then
  $PY scripts/paper/coding_era_sensitivity.py
fi

echo "[6c] PEDSnet transfer with the released models"
# The released models (models/*_v1) are used as they are. To train new ones: scripts/model/train_model.py --version 2
if [ -f data/raw/cchmc_pedsnet/cohort.parquet ] && [ -f data/reference/pedsnet_id_pairs.csv ]; then
  $PY scripts/pedsnet/link_and_compare.py
  $PY scripts/pedsnet/new_children_profile.py
  if [ -f data/raw/cchmc_pedsnet/dated_diagnoses.parquet ]; then
    $PY scripts/pedsnet/landmark_new_children.py
  else
    echo "Skipped the early-record analysis in new children: run scripts/pedsnet/extract_dated_records.py first (database access)"
  fi
else
  echo "Skipped: needs the PEDSnet extract and data/reference/pedsnet_id_pairs.csv (scripts/pedsnet/build_id_pairs.py)"
fi

echo "[7/9] Data release audit and controlled-access matrix"
$PY scripts/paper/data_release_audit.py

echo "[8/9] Supplementary tables workbook"
$PY scripts/paper/build_cohort_tables.py
$PY scripts/paper/build_supplementary_tables.py

echo "[9/9] Figures"
$PY scripts/paper/make_paper_figures.py

echo "Done."
