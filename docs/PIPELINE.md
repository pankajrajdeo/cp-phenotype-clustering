# Running the clustering pipeline

How to configure the environment, stage controlled data, and run extraction, matrix construction, clustering and reproduction with the `cp-phenotype` command-line tool. For the manuscript analyses see [scripts/paper/README.md](../scripts/paper/README.md); for applying the trained models see [MODEL.md](MODEL.md).

## Environment configuration

Create a local `.env` file from the template:

```bash
cp .env.example .env
```

Required for Oracle-backed extraction:

```text
ORACLE_USER=
ORACLE_PASSWORD=
ORACLE_HOST=
ORACLE_PORT=1521
ORACLE_SERVICE=
```

## Data inputs

The pipeline expects controlled data to be stored locally under ignored directories.

### Data access model

This repository is intended to be reproducible from code plus an approved data
bundle, not from GitHub alone. The code, tests, and public Phecode download
logic can be shared in source control. Patient-level tables, reference AnnData
objects, extracted EHR rows, feature matrices, cluster assignments, and generated
reports must be provided separately through the project-approved data-use or
institutional transfer process.

For collaborators reproducing the reference result, the required controlled
bundle should be staged at:

```text
data/original_reference/
```

The exact stored-graph replay uses the controlled AnnData artifact listed below.
Published supplementary tables are useful for review and sanity checks, but by
themselves they are not sufficient to replay the stored neighbor graph exactly
unless the controlled graph/PCA artifact is also provided.

Reference artifact replay expects:

```text
data/original_reference/
|-- data/
|   |-- cpdiag_adata_t_all.h5ad
|   |-- cpdiag_adata_t_all_obs.csv
|   |-- cpphe_pivot_s.csv
|   |-- cp_demodx_filterd.parquet
|   |-- query_517_2024.sql              (needed by audit-artifacts)
|   `-- cp_demodx_subtype.parquet
|-- cluster/
|   |-- cp_demo_subtype.csv
|   |-- cp_cluster_sup_v4.csv
|   |-- feature_matrix_with_chapter.csv
|   `-- subcluster.csv
`-- dict/
    `-- Phecode_map_v1_2_icd10cm.csv
```

The `.h5ad` file is the original Scanpy AnnData object containing the stored transformed matrix, PCA embeddings, neighbor graph, and cluster labels. It is read as a controlled reference artifact for stored-graph replay and verification; the pipeline does not write `.h5ad` as an output format. New institutional validation runs produce `parquet`, `csv`, and `json`.

Recommended reproducibility tiers:

1. **Code-only clone:** install the package, run tests, inspect configs, and
   download public Phecode maps. No patient-level reproduction is possible.
2. **Reference artifact bundle:** place the approved `data/original_reference/`
   files locally and run `audit-artifacts`, `build-reference-matrix`, and
   `reproduce`. The generated `cohort_reference.csv` strips direct date/year
   fields and keeps derived fields such as age at CP diagnosis, visit counts,
   duration of care, GMFCS, and a binary death indicator.
3. **Institutional validation:** run extraction and clustering against an
   approved local OMOP/PEDSnet/REHAB-style data source using a site config.

Site validation expects extracted raw files such as:

```text
data/raw/<site>/
|-- cohort.parquet
|-- diagnoses.parquet
|-- visits.parquet
|-- deaths.parquet
`-- gmfcs_observations.parquet
```

## Command-line workflows

`cp-phenotype` is available after `pip install -e .`. Without installing, use `scripts/cp-phenotype` from the repository root. Run every command from the root, because config paths are relative to it.

Download Phecode resources:

```bash
cp-phenotype download-maps --out data/external/phecode
```

Audit the controlled reference artifacts:

```bash
cp-phenotype audit-artifacts \
  --root data/original_reference \
  --out outputs/reports/artifact_audit
```

Rebuild the reference matrix, which the analysis scripts and `posthoc-shap` read:

```bash
cp-phenotype build-reference-matrix \
  --root data/original_reference \
  --out data/processed/reference_rebuild
```

Replay the reference clustering workflow:

```bash
cp-phenotype reproduce \
  --root data/original_reference \
  --out outputs/reports/reproduce
```

Run the live REHAB/Clarity-style reference validation profile:

```bash
cp-phenotype run-all --config configs/rehab_reference_live.yaml
```

`configs/rehab_reference_live.yaml` is intentionally separate from PEDSnet
validation. It should not be used as an automatic fallback for PEDSnet.

Run strict CCHMC PEDSnet validation:

```bash
cp-phenotype run-all --config configs/cchmc.yaml
```

In the CCHMC PEDSnet copy, `condition_source_value` holds `Diagnosis Name|Diagnosis ID|ICD code`, and the last field is used as the ICD code.

Person IDs in PEDSnet and in REHAB/Clarity are unrelated, even when the numbers match. To follow the same children across both, build the official ID pairs once (needs the database):

```bash
python scripts/pedsnet/build_id_pairs.py     # writes data/reference/pedsnet_id_pairs.csv
```

The join on MRN happens inside the database, so no MRN is downloaded. `link_and_compare.py` and `new_children_profile.py` read the file.

If a table named in the config can't be read, `extract` stops with an error. It never falls back to another source.

Run the validation workflow step by step:

```bash
cp-phenotype db-smoke --config configs/cchmc.yaml

cp-phenotype extract \
  --config configs/cchmc.yaml \
  --out data/raw/cchmc_pedsnet

cp-phenotype build-matrix \
  --input data/raw/cchmc_pedsnet \
  --maps data/external/phecode \
  --out data/processed/cchmc_pedsnet \
  --cohort data/raw/cchmc_pedsnet/cohort.parquet \
  --require-gmfcs \
  --min-visits 3 \
  --min-patients 4 \
  --exclude-phecode 343.0 \
  --exclude-phecode 333.4

cp-phenotype cluster \
  --matrix data/processed/cchmc_pedsnet/feature_matrix.parquet \
  --out outputs/runs/cchmc_pedsnet \
  --config configs/cchmc.yaml \
  --raw-dir data/raw/cchmc_pedsnet
```

Compare a finished run with the reference cluster signatures (`run-all` does this as its last step):

```bash
cp-phenotype compare \
  --run outputs/runs/cchmc_pedsnet \
  --baseline <folder with the reference signature workbooks> \
  --out outputs/reports/cchmc_pedsnet
```

Audit Cluster x GMFCS subgroup sizes for controlled data sharing:

```bash
cp-phenotype privacy-check \
  --assignments outputs/reports/reproduce/reproduction_assignments.csv \
  --cohort data/original_reference/data/cpdiag_adata_t_all_obs.csv \
  --out outputs/reports/privacy_check \
  --threshold 10
```

The command stops with an error if no child has both a cluster and a GMFCS level.

## Clustering method

The recovered reference-style workflow is:

1. Build a binary patient x Phecode matrix.
2. Keep features present in at least 4 patients.
3. Exclude CP-defining or otherwise non-informative high-prevalence features configured for the run.
4. Apply `normalize_total(1e4)` and `log1p`.
5. Run PCA with 50 components using the `arpack` solver.
6. Build a UMAP fuzzy graph from the first 15 PCs with 30 neighbors.
7. Run Leiden clustering at resolution `0.5` with fixed random seed `0`.

The stored reference graph exactly replays the reference labels. That is an
artifact-integrity check, not an end-to-end graph reconstruction. The primary
fresh reproduction check rebuilds preprocessing, PCA, the UMAP fuzzy graph, and
Leiden from the binary matrix. Fresh graph construction is close but can vary by
package versions and graph implementation.

This preprocessing was recovered from the reference implementation. It is a
single-cell-inspired transform applied to a binary clinical feature matrix, and
it normalizes total comorbidity burden. Alternative encodings such as raw
binary features, TF-IDF weighting, or categorical-data methods may emphasize
different clinical structure and should be evaluated as future validation work,
not substituted into the paper reproduction workflow.

## Outputs

Typical outputs are written under ignored `outputs/` directories:

```text
outputs/reports/artifact_audit/
outputs/reports/reproduce/
outputs/runs/<site>/
```

Common files include:

- `artifact_audit.md`
- `reproduction_report.md`
- `reproduction_manifest.json`
- `cluster_assignments_*.csv`
- `clustering_manifest.json`
- `feature_enrichment.csv`
- `linear_shap_feature_attributions.csv`
- `top_positive_shap_features.csv`
- `top_absent_shap_features.csv`
- `top_presence_supporting_shap_features.csv`
- `top_relative_absence_supporting_shap_features.csv`
- `validation_summary.md`

Treat generated outputs as controlled artifacts. Some files may include patient-level assignments or derived patient-level features.

Run post hoc SHAP-style attribution for fixed published A-E labels:

```bash
cp-phenotype posthoc-shap \
  --matrix data/processed/reference_rebuild/feature_matrix.parquet \
  --assignments outputs/reports/reproduce/reproduction_assignments.csv \
  --person-col numeric_person_id \
  --label-col stored_graph_published \
  --feature-metadata data/processed/reference_rebuild/feature_metadata.csv \
  --out outputs/reports/posthoc_shap_reference
```

This step is interpretive only. It trains a supervised model after cluster
discovery to explain the fixed cluster labels; SHAP values are not used for PCA,
graph construction, Leiden clustering, or patient assignment.

## Testing

```bash
python -m pytest
python -m compileall -q src tests
python -m pip check
```

If the package has not been installed in editable mode, run tests with:

```bash
PYTHONPATH=src python -m pytest
```

## Data safety

Do not commit or upload:

- `.env`
- `data/`
- `outputs/`
- `misc/`
- virtual environments
- patient-level extracts, matrices, assignments, or reports

Before pushing, verify ignore behavior:

```bash
git status --ignored
git check-ignore -v .env data outputs misc .venv-cp-phenotype
```
