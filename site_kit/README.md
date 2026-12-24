# Site kit: run the CP models on a PEDSnet (Trino) database

This folder takes a site from database to results in four steps. It uses the two trained models in `../models/` and needs only **pandas, numpy** and, for step 1, **trino**. It doesn't need the clustering pipeline, its full `requirements.txt`, Oracle, or `pip install -e .`.

```
Trino (OMOP)  ──1──▶  site_dx.csv  ──2──▶  site_phecodes.csv  ──3──▶  ae_predictions.csv  ──4──▶  summary_*.csv
               SQL      person_id,code,vocabulary    person_id,phecode     gmfcs_predictions.csv     (safe to share)
```

All files go to `site_kit/output/`, which git ignores. Only the two `summary_*.csv` files are meant to leave the secure environment.

## Before you start (once)

**1. Get the code onto the server.** Copy or clone the whole repository, not just this folder; the kit uses `models/` and `scripts/model/`.

```bash
git clone https://github.com/pankajrajdeo/cp-phenotype-clustering.git
cd cp-phenotype-clustering          # run every command below from this folder
```

No internet on the server? Download the repository as a ZIP from GitHub on another computer, copy it over by your approved file-transfer route, and unzip it.

**2. Use any Python 3.9+ environment.** The existing one works; the name and the exact version don't matter.

```bash
# No environment yet? First run: python3.11 -m venv ~/cp_venv
source ~/cp_venv/bin/activate
pip install -r site_kit/requirements.txt
```

If you can't install packages, ask the environment administrator to install `pandas`, `numpy` and `trino` into it.

**3. Get the Phecode map.** The setup check downloads it for you if the server has internet. If not, download `Phecode_map_v1_2_icd9_icd10cm.csv` from <https://phewascatalog.org/phecodes> and put it in `data/external/phecode/`:

```bash
mkdir -p data/external/phecode
# copy Phecode_map_v1_2_icd9_icd10cm.csv into data/external/phecode/
```

If the download is a `.zip`, unzip it first.

**4. Fill in the database settings.**

```bash
cp site_kit/site.env.example site_kit/site.env
nano site_kit/site.env              # or any editor
```

| Setting | What to put |
| --- | --- |
| `TRINO_HOST`, `TRINO_PORT` | Trino server and port, from the PEDSnet DCC |
| `TRINO_HTTP_SCHEME` | `https` (default) |
| `TRINO_USER`, `TRINO_PASSWORD` | Your login; leave the password empty if the platform signs you in another way |
| `TRINO_CATALOG`, `TRINO_SCHEMA` | Where the OMOP tables (`condition_occurrence`, `concept`, `visit_occurrence`) live |
| `COHORT_TABLE` | Optional: an existing CP cohort table with a `person_id` column |
| `MIN_VISITS` | Minimum visits per child; 3 matches the training cohort |

`site.env` holds your credentials. Git ignores it; don't email or commit it.

**5. Check the setup.**

```bash
python site_kit/check_setup.py --connect
```

It lists anything missing and how to fix it, then tests the connection.

**6. Check that the database has usable ICD codes.**

```bash
python site_kit/extract_trino.py --check-data
```

It counts the diagnosis rows whose ICD code can be read from the source concept, from the source value, or from neither. Rows with neither are missed. If that share is large, tell the project team before going on.

## Run

```bash
bash site_kit/run_site.sh
```

To use a specific Python: `PYTHON=~/cp_venv/bin/python bash site_kit/run_site.sh`.

How children are chosen: an ICD-9-CM 343 or ICD-10-CM G80 code at any visit, and at least `MIN_VISITS` visits. A code read from the source value counts only if it is written like `343.9` or `G80.9`, because other numbers there can be local identifiers. Set `COHORT_TABLE` to use your own cohort instead; children in it with no ICD code at all don't appear in the results. The query is in [sql/cp_diagnoses.sql](sql/cp_diagnoses.sql).

Or run the steps one at a time:

```bash
python site_kit/extract_trino.py                                   # 1. diagnoses from Trino
python scripts/model/prepare_input.py --diagnoses site_kit/output/site_dx.csv \
       --out site_kit/output/site_phecodes.csv                       # 2. ICD -> Phecode
python scripts/model/apply_model.py --model models/ae_classifier_v1 \
       --input site_kit/output/site_phecodes.csv --out site_kit/output/ae_predictions.csv
python scripts/model/apply_model.py --model models/gmfcs_classifier_v1 \
       --input site_kit/output/site_phecodes.csv --out site_kit/output/gmfcs_predictions.csv   # 3. models
python site_kit/summarize.py                                       # 4. shareable summary
```

### If Python can't reach Trino

Run step 1 in the tool you already use, such as RStudio or a SQL client, then continue from step 2:

```bash
python site_kit/extract_trino.py --sql-only      # needs TRINO_CATALOG and TRINO_SCHEMA only
```

It prints the SQL and saves it to `site_kit/output/cp_diagnoses.sql`. Run that SQL, save the result as `site_kit/output/site_dx.csv` with columns `person_id,code,vocabulary`, then:

```bash
bash site_kit/run_site.sh --skip-extract
```

In R, with an existing DBI connection `con`, save the result like this:

```r
dx <- DBI::dbGetQuery(con, paste(readLines("site_kit/output/cp_diagnoses.sql"), collapse = "\n"))
write.csv(dx, "site_kit/output/site_dx.csv", row.names = FALSE)
```

The query returns `person_id` as text, so long identifiers aren't rounded. Keep it as text if you edit the SQL.

Steps 2 and 3 can also be done in base R; see [docs/MODEL.md](../docs/MODEL.md).

## What to check in the output

Each step prints a short report.

- **Step 1: rows from the source value.** These are diagnoses whose source concept wasn't an ICD code. A high share is fine as long as step 2 maps most codes.
- **Step 2: share mapped.** Should be above 0.9 for ICD10CM. If it's much lower, the codes aren't ICD; check `site_phecodes.unmapped.csv`.
- **Step 3: model Phecodes seen.** Should be close to 560. Below 280 prints a warning, and usually means a mapping problem.
- **Step 3: low-confidence share.**
  - For the A–E model, a few percent is normal.
  - The GMFCS model is less certain by design (around 40% low confidence).
- **Step 4: "not classified".** Children with no code the models use. They get no cluster.
- **Step 4: very large A share.** If most children land in cluster A, their records are probably sparse (few codes per child). Look at `median_model_phecodes`.

## What to share

Share only `summary_clusters.csv` and `summary_cluster_by_gmfcs.csv`. They are built to be safe to share:

- Counts are rounded to the nearest 10, and percentages to whole numbers.
- Groups under 10 children are shown as `hidden`. If one GMFCS group in a cluster is that small, the cluster's whole GMFCS row is hidden, so nothing can be worked out by subtraction. For a stricter limit, run `python site_kit/summarize.py --min-cell 40`.
- Children with no usable codes are listed as `not classified`. Percentages leave them out.

Follow your own site's release rules as well. If the kit is run more than once on slightly different cohorts, share only one version, because small groups could be worked out from the difference.

Keep `site_dx.csv`, `site_phecodes.csv` and the prediction files inside the secure environment.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `No module named pandas` (or `trino`) | Activate the environment first (`source ~/cp_venv/bin/activate`) or install with `pip install -r site_kit/requirements.txt` |
| `Missing in .../site.env` | Copy `site.env.example` to `site.env` and fill in the listed settings |
| `Phecode map not found` | Copy `Phecode_map_v1_2_icd9_icd10cm.csv` into `data/external/phecode/` |
| `Input file not found` or `No such file` | Run commands from the repository folder (`cd cp-phenotype-clustering`), not from inside `site_kit/` |
| Trino `Access Denied` or `Schema not found` | Check `TRINO_CATALOG`, `TRINO_SCHEMA` and your permissions with the DCC |
| Trino SSL or 401 errors | Check `TRINO_HTTP_SCHEME`, `TRINO_PORT` and whether a password is required |
| `No children found` | No G80 or 343 codes were found. Run `python site_kit/extract_trino.py --check-data`, or set `COHORT_TABLE` |
