"""Shared paths and settings for the site kit. Needs only the Python standard library."""
from __future__ import annotations

import os
from pathlib import Path

KIT = Path(__file__).resolve().parent
ROOT = KIT.parent
OUTPUT = KIT / "output"
ENV_FILE = KIT / "site.env"
SQL_FILE = KIT / "sql" / "cp_diagnoses.sql"
MODELS = {"ae": ROOT / "models" / "ae_classifier_v1", "gmfcs": ROOT / "models" / "gmfcs_classifier_v1"}
PHECODE_DIR = ROOT / "data" / "external" / "phecode"

# One row per diagnosis. The code is the source concept when that is an ICD code; otherwise it is the
# last '|' field of the source value, with no vocabulary (prepare_input.py works it out from the code).
CODES_SQL = """SELECT co.person_id,
           CASE WHEN c.vocabulary_id IN ('ICD10CM', 'ICD9CM') THEN c.concept_code
                ELSE upper(trim(element_at(split(co.condition_source_value, '|'), -1))) END AS code,
           CASE WHEN c.vocabulary_id IN ('ICD10CM', 'ICD9CM') THEN c.vocabulary_id END AS vocabulary
    FROM   {schema}.condition_occurrence co
    LEFT   JOIN {schema}.concept c ON c.concept_id = co.condition_source_concept_id"""

# Any ICD-10-CM G80 or ICD-9-CM 343 diagnosis. Codes without a vocabulary must match exactly, because
# a source value can also be a local number that happens to start with 343.
DEFAULT_COHORT_SQL = """SELECT DISTINCT person_id
    FROM   codes
    WHERE  (vocabulary = 'ICD10CM' AND code LIKE 'G80%')
       OR  (vocabulary = 'ICD9CM' AND code LIKE '343%')
       OR  (vocabulary IS NULL AND regexp_like(code, '^(G80[.]?[0-9]?|343([.][0-9])?)$'))"""

# Counts only: where diagnosis codes can be read from in this database.
CHECK_SQL = """WITH codes AS (
    {codes_sql}
)
SELECT COUNT(*) AS diagnosis_rows,
       COUNT(vocabulary) AS from_concept,
       COUNT(CASE WHEN vocabulary IS NULL AND regexp_like(code, '{icd}') THEN 1 END) AS from_source_value,
       COUNT(CASE WHEN vocabulary IS NULL AND NOT coalesce(regexp_like(code, '{icd}'), false) THEN 1 END) AS no_icd_code
FROM   codes"""
ICD_PATTERN = "^([A-Z][0-9][0-9A-Z]([.][0-9A-Z]+)?|E?[0-9][0-9][0-9]([.][0-9][0-9]?)?)$"


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Read KEY=VALUE lines; real environment variables take precedence."""
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    for key in list(values) + [k for k in os.environ if k.startswith(("TRINO_", "COHORT_", "MIN_VISITS"))]:
        if os.environ.get(key):
            values[key] = os.environ[key]
    return values


def schema_name(env: dict[str, str]) -> str:
    return f"{env['TRINO_CATALOG']}.{env['TRINO_SCHEMA']}"


def render_sql(env: dict[str, str]) -> str:
    """The extraction query, ready to run."""
    schema = schema_name(env)
    cohort_table = env.get("COHORT_TABLE", "").strip()
    cohort_sql = f"SELECT DISTINCT person_id FROM {cohort_table}" if cohort_table else DEFAULT_COHORT_SQL
    template = "\n".join(line for line in SQL_FILE.read_text().splitlines() if not line.lstrip().startswith("--"))
    return template.format(schema=schema, codes_sql=CODES_SQL.format(schema=schema), cohort_sql=cohort_sql,
                           min_visits=int(env.get("MIN_VISITS") or 3)).strip()


def render_check_sql(env: dict[str, str]) -> str:
    """A query that counts how many diagnosis rows carry a usable ICD code, and where it comes from."""
    return CHECK_SQL.format(codes_sql=CODES_SQL.format(schema=schema_name(env)), icd=ICD_PATTERN)
