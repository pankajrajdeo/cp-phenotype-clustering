# Architecture

How the code is organised and how data moves through it. For commands, see [PIPELINE.md](PIPELINE.md) and [MODEL.md](MODEL.md).

## The three workflows

```text
1. Site pipeline     database -> extract -> matrix -> cluster -> interpret -> compare
2. Reference         stored reference files -> audit -> reproduce -> manuscript analyses
3. Trained models    train -> models/ -> prepare_input -> apply -> (site_kit) summary
```

Use workflow 3 to label children at another site. Workflow 1 finds clusters from scratch there, and they won't necessarily match A–E.

## Package: `src/cp_phenotype/`

| Module | Job | Main functions |
| --- | --- | --- |
| `cli.py` | Command-line entry point; turns a config into settings | `main`, `settings_from_config` |
| `db.py` | Oracle connection from environment variables | `get_connection`, `read_sql_batched` |
| `extract.py` | Pull cohort, diagnoses, visits, deaths and GMFCS; stops if a table can't be read | `extract_all`, `latest_gmfcs` |
| `phecodes.py` | Download the Phecode map and map ICD codes | `load_phecode_map`, `map_diagnoses_to_phecodes` |
| `matrix.py` | Binary child × Phecode matrix with cohort filters | `build_feature_matrix` |
| `cluster.py` | Configurable PCA, neighbour graph and Leiden for new data | `run_clustering`, `load_feature_matrix` |
| `interpret.py` | Enrichment tests, random-forest importance, cluster summaries | `run_interpretation` |
| `compare.py` | Match a run's clusters to the reference signatures | `run_comparison` |
| `artifacts.py` | Check that the stored reference files agree with each other | `audit_artifacts` |
| `reference_pipeline.py` | Rebuild the paper matrix from the stored files | `build_reference_matrix` |
| `reproduce.py` | Replay and re-derive the published clusters | `reproduce`, `run_leiden` |
| `privacy.py` | Smallest cluster × GMFCS group size | `run_privacy_check` |
| `shap_analysis.py` | Explain fixed labels with a linear model | `run_posthoc_shap` |
| `utils.py` | File and config helpers | |

### Which code produces the published labels?

The labels come from the original analysis and are stored in the reference AnnData file. `reproduce.py` re-derives them in three ways:

- **Stored graph:** Leiden on the saved graph. Matches the published labels exactly, which shows the files are intact.
- **Fresh UMAP graph:** rebuilds PCA and the graph from the matrix. This is the real reproduction test, and it is close but not identical.
- **Exact neighbour graph:** a different graph method, for comparison only.

`cluster.py` is a separate, configurable implementation for new sites. Its labels are numbers, not letters.

Letters follow cluster size, and B and E were then swapped for publication. Two clusters are almost the same size, so letters on a fresh run can swap. Match them to the reference by overlap, not by letter.

## Files written by the site pipeline

| Stage | Folder | Files |
| --- | --- | --- |
| `extract` | `data/raw/<site>/` | `cohort`, `diagnoses`, `visits`, `deaths`, `gmfcs_observations` (parquet), `extract_summary.json` |
| `build-matrix` | `data/processed/<site>/` | `feature_matrix.parquet`, `phecode_events.parquet`, `feature_metadata.csv`, `mapping_audit.csv`, `unmapped_codes.csv` |
| `cluster` | `outputs/runs/<site>/` | `cluster_assignments_{target5,discovery}.csv`, `pca_embeddings.parquet`, `clustering_manifest.json`, `interpretation_*/` |
| `compare` | the config's `report_dir` | `cluster_mapping.csv`, `validation_summary.md` |

## Scripts

| Folder | Job |
| --- | --- |
| `scripts/paper/` | Manuscript analyses, run in order by `run_all.sh`. Each writes to `outputs/reports/<name>/`; `build_supplementary_tables.py` and `make_paper_figures.py` then read those reports. |
| `scripts/model/` | Train and apply the classifiers. `prepare_input.py` and `apply_model.*` don't need the package. |
| `scripts/pedsnet/` | `build_id_pairs.py` gets the official ID pairs, `link_and_compare.py` compares the same children in both sources, `new_children_profile.py` describes children who weren't in the reference cohort, and `landmark_new_children.py` repeats the early-record analysis in them (it needs `extract_dated_records.py` first). |
| `site_kit/` | Workflow 3 packaged for a PEDSnet site on Trino. |

Shared code between scripts: `ae_explained_variance_by_prevalence.py` and `ae_gmfcs_association.py` hold helpers that most paper, model and PEDSnet scripts import. Changing them affects all of those.

`run_all.sh` needs files it doesn't create: the reference files and rebuilt matrix (from the pipeline command line), the vocabulary workbooks and supplement under `misc/`, and the curated annotations under `data/reference/`.

`run_all.sh` skips the PEDSnet steps, with a message, if the extract or `data/reference/pedsnet_id_pairs.csv` is missing. `make_paper_figures.py` then draws the other figures, lists the ones it skipped and exits with an error.

`phecodes.py` and `prepare_input.py` each work out a missing ICD vocabulary, because the second must run without the package. A test checks that they agree.

## Configs

| File | Use |
| --- | --- |
| `cchmc.yaml` | Local PEDSnet copy (the default) |
| `rehab_reference_live.yaml` | Live rebuild from the clinical source database |

For another Oracle site, copy `cchmc.yaml` and change the table names and paths. For a PEDSnet site on Trino, use `site_kit/` instead.

## Tests

`tests/` uses made-up data only, and GitHub runs it on Python 3.11 for every push to `main` and every pull request.

- **Covered:** Phecode mapping, matrix building, extraction, GMFCS parsing, a small clustering run, enrichment, group-size checks, the reference matrix rebuild and label matching, helpers in the paper scripts, the model scripts (Python and R give the same answer), and the site kit from its SQL to its summary tables.
- **Not covered:** `artifacts.py`, `db.py`, most of the command line, the full comparison report, and most of `scripts/pedsnet/`.
- The site kit's SQL is tested by translating it to DuckDB. The R test is skipped if R isn't installed.
