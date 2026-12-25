# Manuscript analyses

Scripts for the analyses in the accompanying manuscript. `run_all.sh` runs them in order:

```bash
bash scripts/paper/run_all.sh
```

They need the controlled reference files under `data/`, which are not in this repository (see [docs/DATA.md](../../docs/DATA.md)). All outputs are written to the git-ignored `outputs/` folder.

| Script | What it computes |
| --- | --- |
| `ae_explained_variance_by_prevalence.py` | PCA variance and between-cluster η² after removing rare Phecodes at a range of thresholds |
| `export_vocabulary_matrices.py` | Converts Phecode, ICD-10-CM and SNOMED CT feature-matrix workbooks to parquet |
| `ae_gmfcs_association.py` | Cluster × GMFCS table, χ², Cramér's V, ARI, NMI, Goodman–Kruskal λ, η² by grouping |
| `subcluster_placement_accuracy.py` | Cross-validated classification of cluster, GMFCS and cluster × GMFCS from Phecodes |
| `cluster_stability.py` | Resolution sweep, subsampling stability (ARI, cluster-wise Jaccard), parameter sensitivity |
| `cluster_core_membership.py` | Core vs boundary members over many Leiden seeds; silhouette by cluster count |
| `contrast_feature_curves.py` | Phecodes needed for each pairwise cluster distinction; any vocabulary with `--any-codes` |
| `label_noise_robustness.py` | Tolerance to label noise and to missing GMFCS; mortality by cluster contrast |
| `coding_era_sensitivity.py` | Whether old entries were re-coded at the ICD-10 change, Phecode agreement across vocabularies, and cluster calls from each coding era |
| `prognostic_value.py` | Mortality (Firth logistic regression) and care use with GMFCS, clusters and both, and with the number of diagnoses added |
| `landmark_prognosis.py` | Clusters assigned from each child's early record, tested against later deaths, hospital stays and new diagnoses; how early the final cluster shows |
| `data_release_audit.py` | Disclosure-risk audit and the de-identified controlled-access matrix (never commit its output) |
| `build_cohort_tables.py` | Table 1, the Phecode group table (S1) and prevalence by cluster and GMFCS (S2), with small groups combined |
| `build_supplementary_tables.py` | Collects the aggregate tables into one workbook |
| `display_names.py` | Helper: corrects the spelling of diagnosis names in figures and tables |
| `small_groups.py` | Helper: combines cluster × GMFCS groups under 40 children in tables and figures, so they can't be worked out from the totals |
| `make_paper_figures.py` | All figures; curated figure annotations are read from `data/reference/` |

`run_all.sh` also runs the PEDSnet transfer analyses in [`../pedsnet/`](../pedsnet), if their inputs exist. It applies the released models in [`models/`](../../models) and never retrains them.

## Conventions

- Cluster labels and GMFCS levels are read from the reference supplement, not from the AnnData `subtype` column.
- Normalization matches the reference analysis: per-patient total-count scaling to 10⁴, then log(1 + x).
- Random steps use seed 0, or seed 0 plus the run index for repeated runs.
- Cluster × GMFCS groups under 40 children are never shown alone, and overall totals are combined where they would give one away. Counts under 10 become an upper limit such as "<3". The limits are `MIN_GROUP` and `MIN_COUNT` in `small_groups.py`.
