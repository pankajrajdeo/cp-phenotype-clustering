# Instructions for coding agents

Code that clusters children with cerebral palsy by multimorbidity (clusters A–E) from diagnosis codes, runs the analyses for a manuscript, and ships classifiers that other hospitals can apply.

## Read in this order

1. This file.
2. `docs/internal/STATUS.md`: what is happening now and what to do next. It is private and git-ignored, so it exists only on the maintainers' machines. Skip it if it's missing. Claude Code loads it from this line: @docs/internal/STATUS.md
3. [docs/README.md](docs/README.md): an index that says which document answers which question. Open only the ones your task needs.

## Rules that must not be broken

**This repository is public.** Never put any of these in a tracked file, commit message, branch name, issue or PR:

- patient-level data, person IDs, MRNs or dates, or counts for small patient groups
- manuscript text, results, title, or figure and table content
- credentials, or names of people and what they said

Private material belongs in `docs/internal/`, `data/`, `outputs/`, `misc/` or `archive/` (old versions), which are all git-ignored. The trained models in `models/` are approved for release, including the performance figures in their model cards.

Also:

- Never open or print `.env` or `site_kit/site.env`.
- MRNs never leave the database.
- Don't change files in `models/*_v1/`; results depend on them. Train new versions with `--version 2`.
- Don't rewrite git history, force-push, delete branches or change tags without the owner's explicit approval.
- Commit or push only when asked. Read `git diff --cached` for the items above first.

## Commands

Run everything from the repository root; paths are relative to it.

```bash
.venv-cp-phenotype/bin/python -m pytest -q     # tests; need no patient data
scripts/cp-phenotype --help                    # pipeline command line
bash scripts/paper/run_all.sh                  # all manuscript analyses; needs controlled data
.venv-cp-phenotype/bin/python scripts/paper/make_paper_figures.py --only fig1
bash site_kit/run_site.sh --skip-extract       # apply the models to site_kit/output/site_dx.csv
```

On a fresh clone: `python3.11 -m venv .venv-cp-phenotype`, activate it, then `pip install -e ".[dev]"`.

## Facts that are easy to get wrong

- **Published labels** are the `Cluster` column of the reference supplement. The AnnData `subtype` and `reference_subtype` columns use older letters with B and E swapped.
- **`cluster.py` doesn't produce the published labels.** They come from the original analysis; `reproduce.py` replays them.
- **The clustering matrix has one column that isn't a Phecode:** `NaN`, meaning "had an unmapped diagnosis". The classifiers leave it out.
- **ICD-9 V and E codes start with a letter.** The rules for telling them from ICD-10-CM are in both `src/cp_phenotype/phecodes.py` and `scripts/model/prepare_input.py`. Change both together.
- **Clustering depends on the random seed.** Report a range over seeds, never one run.
- **Person IDs differ between data sources.** Never join two sources on `person_id` without a crosswalk.

## When you finish a task

Update `docs/internal/STATUS.md` and `docs/internal/TRACKER.md` if they exist. If behaviour, files or commands changed, update the matching public document too. Keep each fact in one place and link to it.
