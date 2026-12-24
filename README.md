# CP Phenotype Clustering

Code for multimorbidity clustering of children with cerebral palsy from electronic health record diagnoses. It turns diagnosis codes into patient-level Phecode profiles, finds multimorbidity clusters (A–E) with graph-based clustering, runs the analyses for the accompanying manuscript (in preparation), and provides portable classifiers that assign a cluster and GMFCS level to children at other sites.

No patient-level data are in this repository. See [docs/DATA.md](docs/DATA.md) for the data used and how to request access.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # runs without any controlled data
```

Label children from their diagnosis codes:

```bash
python scripts/model/prepare_input.py --diagnoses site_dx.csv --out site_phecodes.csv
python scripts/model/apply_model.py --model models/ae_classifier_v1 --input site_phecodes.csv --out predictions.csv
```

The same model runs in base R (`scripts/model/apply_model.R`). See [docs/MODEL.md](docs/MODEL.md). At a PEDSnet site on Trino, the [site kit](site_kit/README.md) runs everything from the database to a shareable summary:

```bash
bash site_kit/run_site.sh
```

Reproduce the manuscript (needs the controlled reference files):

```bash
bash scripts/paper/run_all.sh
```

## Repository layout

```text
models/                 Trained A–E and GMFCS classifiers (weights, feature lists, model cards)
src/cp_phenotype/       Pipeline package: extraction, Phecode mapping, matrix, clustering, interpretation
scripts/
  cp-phenotype          Command-line entry point (see docs/PIPELINE.md)
  model/                Prepare input, apply (Python and R) and retrain the classifiers
  paper/                Every manuscript analysis, table and figure; run_all.sh runs them in order
  pedsnet/              Transfer of the classifiers to the CCHMC PEDSnet copy
site_kit/               One-command run at a PEDSnet (Trino) site: extract, map, apply, summarize
configs/                Pipeline settings for each data source
docs/                   Documentation; start at docs/README.md
tests/                  Unit tests (synthetic data only)
```

## Documentation

Full index: [docs/README.md](docs/README.md). Working on the code, or using a coding agent? Read [AGENTS.md](AGENTS.md) first.

| Document | Covers |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Modules, data flow, which script does what, test coverage |
| [docs/MODEL.md](docs/MODEL.md) | Using the classifiers in Python, R or an OMOP database; checks; troubleshooting |
| [site_kit/README.md](site_kit/README.md) | Step-by-step run at a PEDSnet site on Trino, with setup checks |
| [docs/DATA.md](docs/DATA.md) | The matrix used for the paper, what is shared, and access |
| [docs/PIPELINE.md](docs/PIPELINE.md) | Configuration, data staging and the `cp-phenotype` command-line workflows |
| [scripts/paper/README.md](scripts/paper/README.md) | What each manuscript analysis script computes |

## Method in brief

Each child's ICD-9/10-CM diagnoses are mapped to Phecode v1.2 and recorded as present or absent across all visits. Phecodes recorded in more than three children are scaled to 10,000 per child and log-transformed. PCA computes 50 components; the first 15 build a UMAP-weighted 30-nearest-neighbour graph, and Leiden community detection gives the clusters. GMFCS level is not used to form the clusters.

## Citation

Cite the manuscript and this repository; see [CITATION.cff](CITATION.cff).

## License

Non-commercial research use only; commercial use requires written permission. See [LICENSE](LICENSE). The license covers the code and documentation only, not any clinical data.
