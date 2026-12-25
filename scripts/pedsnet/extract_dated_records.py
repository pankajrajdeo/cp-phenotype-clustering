#!/usr/bin/env python3
"""Extract what the early-record analysis needs from PEDSnet: when each diagnosis was first known.

The main extract (configs/cchmc.yaml) has no diagnosis dates. This one adds, per child:

- dated_diagnoses.parquet  each ICD code and the first date it was on record: the end of the visit that
                           recorded it, or the diagnosis start date if that is later
- diagnosis_visits.parquet first and last visit with a diagnosis
- overnight_stays.parquet  hospital stays of at least one night

The database does the grouping. Needs database access (.env). Output is controlled and holds dates: it
goes to data/raw/cchmc_pedsnet/, which is git-ignored.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/cchmc_pedsnet"
CODE = "TRIM(SUBSTR(c.condition_source_value, INSTR(c.condition_source_value, '|', -1) + 1))"
HOSPITAL = "9201, 9203, 2000000048, 2000000088"  # inpatient, emergency, emergency to inpatient, observation
QUERIES = {
    "dated_diagnoses": f"""
        SELECT c.person_id, {CODE} AS source_code,
               MIN(GREATEST(NVL(v.visit_end_date, v.visit_start_date), v.visit_start_date, c.condition_start_date)) AS known_date
        FROM   CP_PEDSNET.OMOP_CONDITION_OCCURRENCE c
        JOIN   CP_PEDSNET.OMOP_VISIT_OCCURRENCE v ON v.visit_occurrence_id = c.visit_occurrence_id
        WHERE  c.condition_source_value IS NOT NULL
        GROUP  BY c.person_id, {CODE}""",
    "diagnosis_visits": """
        SELECT c.person_id, MIN(v.visit_start_date) AS first_visit, MAX(v.visit_start_date) AS last_visit
        FROM   CP_PEDSNET.OMOP_CONDITION_OCCURRENCE c
        JOIN   CP_PEDSNET.OMOP_VISIT_OCCURRENCE v ON v.visit_occurrence_id = c.visit_occurrence_id
        GROUP  BY c.person_id""",
    "overnight_stays": f"""
        SELECT person_id, visit_start_date AS visit_start, visit_end_date AS visit_end
        FROM   CP_PEDSNET.OMOP_VISIT_OCCURRENCE
        WHERE  visit_concept_id IN ({HOSPITAL}) AND visit_end_date > visit_start_date""",
}


def main() -> None:
    from cp_phenotype.db import load_settings, read_sql_batched

    load_settings(ROOT / ".env")
    with ThreadPoolExecutor(len(QUERIES)) as pool:
        tables = dict(zip(QUERIES, pool.map(lambda q: read_sql_batched(q, ROOT / ".env"), QUERIES.values())))
    for name, table in tables.items():
        table["person_id"] = table["person_id"].astype("int64").astype(str)
        table.to_parquet(OUT / f"{name}.parquet", index=False)
        print(f"{name}: {len(table):,} rows, {table['person_id'].nunique():,} children")


if __name__ == "__main__":
    main()
