#!/usr/bin/env bash
# Run the whole site kit: extract -> map to Phecodes -> apply both models -> summarize.
#
#   bash site_kit/run_site.sh                 # all steps, pulling diagnoses from Trino
#   bash site_kit/run_site.sh --skip-extract  # use an existing site_kit/output/site_dx.csv
#
# Set PYTHON to choose the interpreter, e.g. PYTHON=~/cp_venv/bin/python bash site_kit/run_site.sh
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$KIT")"
OUT="$KIT/output"
PY="${PYTHON:-python3}"
mkdir -p "$OUT"

echo "[0/4] Checking setup"
if [ "${1:-}" = "--skip-extract" ]; then
  "$PY" "$KIT/check_setup.py" --no-database
else
  "$PY" "$KIT/check_setup.py"
fi

if [ "${1:-}" = "--skip-extract" ]; then
  echo "[1/4] Skipping extraction; using $OUT/site_dx.csv"
  [ -f "$OUT/site_dx.csv" ] || { echo "Not found: $OUT/site_dx.csv"; exit 1; }
else
  echo "[1/4] Pulling CP diagnoses from Trino"
  "$PY" "$KIT/extract_trino.py" --out "$OUT/site_dx.csv"
fi

echo "[2/4] Mapping ICD codes to Phecodes"
"$PY" "$ROOT/scripts/model/prepare_input.py" --diagnoses "$OUT/site_dx.csv" --out "$OUT/site_phecodes.csv"

echo "[3/4] Applying the A-E and GMFCS models"
"$PY" "$ROOT/scripts/model/apply_model.py" --model "$ROOT/models/ae_classifier_v1" \
  --input "$OUT/site_phecodes.csv" --out "$OUT/ae_predictions.csv"
"$PY" "$ROOT/scripts/model/apply_model.py" --model "$ROOT/models/gmfcs_classifier_v1" \
  --input "$OUT/site_phecodes.csv" --out "$OUT/gmfcs_predictions.csv"

echo "[4/4] Summarizing (small groups hidden, counts rounded)"
"$PY" "$KIT/summarize.py"

echo "Done. Patient-level files stay in $OUT; share only the two summary_*.csv files."
