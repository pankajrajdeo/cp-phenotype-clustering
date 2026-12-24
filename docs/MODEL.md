# Using the CP multimorbidity models

Two classifiers label new children with cerebral palsy from their diagnosis codes:

| Model | Predicts | Accuracy (5-fold cross-validation in the training cohort) | Most-common-class baseline |
| --- | --- | --- | --- |
| `models/ae_classifier_v1` | Multimorbidity cluster A–E | 88.1% (balanced 87.8%) | 28.1% |
| `models/gmfcs_classifier_v1` | GMFCS level I–V | 57.7% exact; about 87% within one level | 32.2% |

Running at a PEDSnet site on Trino? The [site kit](../site_kit/README.md) does every step below with one command.

Both are multinomial logistic regression on the presence or absence of 560 Phecodes (Phecode Map v1.2). Training data, performance and limitations are in each model's `model_card.json`.

## What's in a model folder

| File | Purpose |
| --- | --- |
| `coefficients.csv` | The model: one row per Phecode plus an `(intercept)` row, one column per class. Enough to apply the model in any language. |
| `features.csv` | The 560 Phecodes, their names and categories, and how common each was in training. |
| `model_card.json` | Training data, performance, intended use and limitations. |
| `model.joblib` | scikit-learn object; created by `train_model.py`, not committed. |

## 1. Prepare the input

The models need one row per child-diagnosis, with a Phecode:

```csv
person_id,phecode
P001,345.12
P001,480
P002,741.2
```

Each child is coded 1 for every model Phecode recorded at any visit and 0 otherwise. Codes such as `010` and `10`, or `250.20` and `250.2`, are treated as the same. A child with no model Phecode gets an empty prediction; leave those children out of cluster counts.

### From ICD codes (any site)

```bash
python scripts/model/prepare_input.py --diagnoses site_dx.csv --out site_phecodes.csv
```

`site_dx.csv` has `person_id,code[,vocabulary]`, with ICD-9-CM or ICD-10-CM codes. The script needs only pandas. It reads the Phecode map from `data/external/phecode/` and downloads it on first use; on a machine without internet, copy `Phecode_map_v1_2_icd9_icd10cm.csv` there yourself. 

It also writes `site_phecodes.unmapped.csv` (codes that didn't map) and `site_phecodes.report.json` (how many children had no code that maps; they are missing from the output).

Give the vocabulary if you have it. Without it, the script works it out from the code:

- Codes starting with a digit are ICD-9-CM, and codes starting with a letter are ICD-10-CM, except ICD-9 V and E codes such as `V10.01` and `E849.0`.
- If the file writes codes with decimal points, `E860` is read as ICD-9-CM, and long numbers without a point, such as `78039`, are treated as local identifiers and left unmapped.

### From an OMOP database (PEDSnet and other OMOP sites)

Prefer the source concept over the free-text `condition_source_value`, whose format differs between sites:

```sql
-- PostgreSQL, Oracle or Trino; replace cp_cohort with your CP cohort table
-- (on Trino, prefix tables with catalog.schema; site_kit/sql/cp_diagnoses.sql is a complete version)
SELECT co.person_id,
       c.concept_code  AS code,
       c.vocabulary_id AS vocabulary
FROM   condition_occurrence co
JOIN   concept c ON c.concept_id = co.condition_source_concept_id
WHERE  c.vocabulary_id IN ('ICD10CM', 'ICD9CM')
  AND  co.person_id IN (SELECT person_id FROM cp_cohort);
```

Export the result as `site_dx.csv` and run `prepare_input.py`. If `condition_source_concept_id` isn't populated, look for the ICD code in `condition_source_value`; in PEDSnet it is the last field after a `|`, and the site kit's query reads both. Otherwise, map the standard SNOMED CT concepts back to ICD-10-CM through `concept_relationship` (`'Mapped from'`). That mapping is one-to-many, so check the coverage report afterwards.

### In R only

If Python isn't available, map codes to Phecodes in R with the Phecode map (`Phecode_map_v1_2_icd9_icd10cm.csv` from phewascatalog.org):

```r
map <- read.csv("Phecode_map_v1_2_icd9_icd10cm.csv", colClasses = "character")   # columns ICD, Flag (9/10), Phecode
dx  <- read.csv("site_dx.csv", colClasses = "character")                         # person_id, code, vocabulary
norm <- function(x) gsub(".", "", toupper(trimws(x)), fixed = TRUE)
map$key <- paste(ifelse(map$Flag == "9", "ICD9CM", "ICD10CM"), norm(map$ICD))
dx$key  <- paste(toupper(dx$vocabulary), norm(dx$code))
out <- unique(merge(dx, map, by = "key")[, c("person_id", "Phecode")])
names(out) <- c("person_id", "phecode")
write.csv(out, "site_phecodes.csv", row.names = FALSE)
```

The R route needs the `vocabulary` column for every row, spelled exactly `ICD9CM` or `ICD10CM`. Other spellings, such as `ICD-10-CM`, match nothing.

## 2. Apply a model

### Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy pyarrow          # all apply_model.py needs
python scripts/model/apply_model.py --model models/ae_classifier_v1 \
       --input site_phecodes.csv --out ae_predictions.csv
python scripts/model/apply_model.py --model models/gmfcs_classifier_v1 \
       --input site_phecodes.csv --out gmfcs_predictions.csv
```

`--person-col` and `--phecode-col` set other column names; parquet input also works.

### R (including the CHOP-hosted PEDSnet RStudio)

`apply_model.R` uses base R only; no packages need installing. Copy `scripts/model/apply_model.R` and the model folder to the environment, then:

```bash
Rscript apply_model.R models/ae_classifier_v1 site_phecodes.csv ae_predictions.csv
```

Inside RStudio, set the arguments and source the script:

```r
commandArgs <- function(trailingOnly = TRUE) c("models/ae_classifier_v1", "site_phecodes.csv", "ae_predictions.csv")
source("apply_model.R")
```

Python and R give identical probabilities (they differ by less than 1e-14).

### Any other language

Each class gets a score of `intercept + sum of the weights of the Phecodes the child has`. Probabilities are the softmax of the scores, and the prediction is the class with the highest probability. Everything needed is in `coefficients.csv`.

## 3. Read the output

| Column | Meaning |
| --- | --- |
| `predicted` | Class with the highest probability; empty if the child has no model Phecode |
| `p_A` … `p_E` (or `p_I` … `p_V`) | Probability of each class |
| `top_probability` | Probability of the predicted class |
| `low_confidence` | `True` when the top probability is below 0.5, or when there is no prediction |
| `n_model_phecodes` | How many of the 560 model Phecodes the child has |

## 4. Check before trusting the results

Both versions print a coverage report and warn when few model Phecodes appear. Look at:

- **Model Phecodes seen in the input.** A complete extraction sees nearly all 560. Fewer than half means the vocabulary mapping is probably wrong, and the script warns about it.
- **Share of low-confidence predictions.** About 1% in the training cohort. A large share means the population or coding differs.
- **Predicted distribution.** Compare it with the class counts in `model_card.json`. Children with sparse records tend to land in A, so a large A share often means thin documentation rather than a milder population.
- **If recorded GMFCS exists for some children,** compare it with the GMFCS model's predictions before relying on predictions for the others.

## 5. Report results responsibly

- Report aggregates only: counts, percentages and rates by cluster or GMFCS level.
- Don't report results for any group smaller than the minimum size agreed with your institution (this project uses 10, and 40 for patient-level sharing).
- The models are for research. They are not validated for clinical decisions about individual children.

## 6. Retrain or update

```bash
python scripts/model/train_model.py --version 2  # writes models/{ae,gmfcs}_classifier_v2/
```

Training needs the controlled reference files (see [DATA.md](DATA.md)). It refits with the regularization strength tuned by cross-validation and records honest 5-fold performance in the model card. It refuses to replace an existing version unless you add `--overwrite`. Keep a version's folder unchanged once results based on it have been shared.

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| "fewer than half of the model's Phecodes appear" | Codes weren't mapped to Phecode v1.2, or the wrong column was read. Run `prepare_input.py` and check `--phecode-col`. |
| Nearly every child predicted A | Sparse records (few diagnoses per child), or only a subset of visits was extracted. Check `n_model_phecodes`. |
| `Phecode map not found` | Copy `Phecode_map_v1_2_icd9_icd10cm.csv` from phewascatalog.org into `data/external/phecode/` |
| R: `cannot open file` | Paths are relative to R's working directory; use `setwd()` or full paths. |
| Different results in Python and R | Both should match exactly. Check both read the same `coefficients.csv` and the same input file. |
