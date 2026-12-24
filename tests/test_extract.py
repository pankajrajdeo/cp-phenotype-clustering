from __future__ import annotations

import pandas as pd
import pytest

import cp_phenotype.extract as extract
from cp_phenotype.extract import extract_diagnoses, latest_gmfcs, parse_gmfcs, summarize_visits


def test_parse_gmfcs_values() -> None:
    assert parse_gmfcs("I") == 1
    assert parse_gmfcs("Level II - Walks with limitations") == 2
    assert parse_gmfcs("GMFCS III") == 3
    assert parse_gmfcs("4") == 4
    assert parse_gmfcs("Level V - Transported") == 5
    assert parse_gmfcs("gross motor delay") is None


def test_latest_gmfcs_selects_most_recent_valid() -> None:
    observations = pd.DataFrame(
        {
            "person_id": [1, 1, 2],
            "observation_id": [10, 11, 12],
            "observation_datetime": pd.to_datetime(["2020-01-01", "2021-01-01", "2020-02-01"]),
            "observation_date": pd.to_datetime(["2020-01-01", "2021-01-01", "2020-02-01"]),
            "observation_source_value": ["GMFCS Level", "GMFCS Status", "GMFCS Level"],
            "gmfcs_level": [2, 3, None],
        }
    )
    latest = latest_gmfcs(observations)
    assert latest.shape[0] == 1
    assert latest.iloc[0]["person_id"] == 1
    assert latest.iloc[0]["gmfcs_level"] == 3


def test_summarize_visits_accepts_database_summary() -> None:
    summary = pd.DataFrame(
        {
            "person_id": [1],
            "num_visits": [4],
            "first_visit_date": pd.to_datetime(["2020-01-01"]),
            "last_visit_date": pd.to_datetime(["2022-01-01"]),
            "visit_duration_days": [731],
        }
    )
    result = summarize_visits(summary)
    assert result.equals(summary)


def test_condition_occurrence_prefers_pipe_delimited_source_value(monkeypatch) -> None:
    sql_calls: list[str] = []

    def fake_read_sql(sql: str, env_path=None):
        sql_calls.append(sql)
        if "all_tab_columns" in sql:
            return pd.DataFrame(
                {
                    "COLUMN_NAME": [
                        "PERSON_ID",
                        "CONDITION_SOURCE_VALUE",
                        "CONDITION_SOURCE_CONCEPT_ID",
                        "CONDITION_START_DATETIME",
                        "CONDITION_START_DATE",
                    ]
                }
            )
        return pd.DataFrame(
            columns=[
                "PERSON_ID",
                "SOURCE_CODE",
                "SOURCE_NAME",
                "VOCABULARY_ID",
                "EVENT_COUNT",
            ]
        )

    monkeypatch.setattr("cp_phenotype.extract.read_sql", fake_read_sql)

    extract_diagnoses(
        "CP_PEDSNET.OMOP_CONDITION_OCCURRENCE",
        "CP_PEDSNET.OMOP_PERSON",
        mode="condition_occurrence",
        distinct_patient_code=True,
        concept_table="REHAB.CONCEPT",
    )

    diagnosis_sql = sql_calls[-1]
    assert "SUBSTR(d.condition_source_value, INSTR(d.condition_source_value, '|', -1) + 1)" in diagnosis_sql
    assert "WHEN INSTR(d.condition_source_value, '|') > 0" in diagnosis_sql
    assert "sc.concept_id = d.condition_source_concept_id" in diagnosis_sql
    assert "ELSE COALESCE(sc.concept_code, d.condition_source_value)" in diagnosis_sql


def test_condition_occurrence_parses_pipe_delimited_source_value_without_concept_join(monkeypatch) -> None:
    sql_calls: list[str] = []

    def fake_read_sql(sql: str, env_path=None):
        sql_calls.append(sql)
        if "all_tab_columns" in sql:
            return pd.DataFrame({"COLUMN_NAME": ["PERSON_ID", "CONDITION_SOURCE_VALUE"]})
        return pd.DataFrame(columns=["PERSON_ID", "SOURCE_CODE", "SOURCE_NAME", "EVENT_COUNT"])

    monkeypatch.setattr("cp_phenotype.extract.read_sql", fake_read_sql)

    extract_diagnoses(
        "CP_PEDSNET.OMOP_CONDITION_OCCURRENCE",
        "CP_PEDSNET.OMOP_PERSON",
        mode="condition_occurrence",
        distinct_patient_code=True,
        limit_rows=10,
    )

    diagnosis_sql = sql_calls[-1]
    assert "SUBSTR(d.condition_source_value, INSTR(d.condition_source_value, '|', -1) + 1)" in diagnosis_sql
    assert "WHEN INSTR(d.condition_source_value, '|') > 0" in diagnosis_sql
    assert "ELSE d.condition_source_value" in diagnosis_sql
    assert "REHAB.CONCEPT" not in diagnosis_sql


def test_failed_death_query_is_an_error_not_zero_deaths(monkeypatch) -> None:
    def fail(sql, env_path=None):
        raise RuntimeError("table not found")

    monkeypatch.setattr(extract, "read_sql", fail)
    with pytest.raises(RuntimeError, match="table not found"):
        extract.extract_deaths("S.DEATH", "S.PERSON")
