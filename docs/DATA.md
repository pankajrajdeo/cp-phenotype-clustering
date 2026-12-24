# Data used in the manuscript

This repository contains code and trained model weights. No patient-level data, extracts or cluster assignments are stored here.

## The matrix used for the paper

| Item | Value |
| --- | --- |
| Cohort | Children with cerebral palsy, a recorded GMFCS level and at least three encounters (single tertiary pediatric center) |
| Diagnosis source | Clinician-entered IMO terms in Epic, mapped to ICD-9-CM (before 1 October 2015) or ICD-10-CM, extracted from Epic Clarity |
| Feature vocabulary | Phecode Map v1.2 (ICD-9-CM and ICD-10-CM), Wu et al. 2019 |
| Encoding | Binary: 1 if the Phecode was recorded at any encounter, else 0 |
| Features used for clustering | Phecodes present in at least 4 children (after removing CP-defining codes), plus an indicator for diagnoses that did not map to a Phecode |
| Transform before PCA | Per-child total-count scaling to 10,000, then log(1 + x) |
| Version | `cp_multimorbidity_matrix_v1` |

`scripts/paper/data_release_audit.py` builds the shareable version of this matrix from the controlled reference files (see below).


## What is shared, and how

**Public (manuscript and supplement):** aggregate results only. These are counts, percentages and model statistics by cluster and GMFCS level.

**Controlled access:** the de-identified patient-level matrix `cp_multimorbidity_matrix_v1.csv.gz` with its data dictionary. It is released only after a data use agreement is signed, and only with approval from the institution's research administration. The agreement requires that the recipient:

- makes no attempt to re-identify any child or to link the data with other sources,
- does not redistribute the data,
- uses the data only for the stated research purpose,
- destroys or returns the data at the end of the project.

**De-identification in the release file:**

- **Removed:** institutional and database identifiers, replaced by random study IDs (no key is distributed); all dates (birth, visits, diagnosis, death); race; exact visit counts; exact duration of care; death.
- **Kept as whole years:** age at CP diagnosis, age at first recorded encounter, years of follow-up.
- **GMFCS:** released in collapsed levels so that every cluster × GMFCS group meets the agreed minimum size.

A patient-level diagnosis matrix cannot be made anonymous by grouping alone, so protection relies on the measures above and on the data use agreement.

**Requests:** contact the lead contact named in the manuscript.
