from __future__ import annotations

import pandas as pd
import pytest

from cp_phenotype.matrix import build_feature_matrix


def test_build_feature_matrix(tmp_path) -> None:
    diagnoses = pd.DataFrame(
        {
            "person_id": [1, 1, 2, 3],
            "source_code": ["G80.9", "G40.9", "G80.9", "343.9"],
        }
    )
    diagnosis_path = tmp_path / "diagnoses.parquet"
    diagnoses.to_parquet(diagnosis_path)
    map_path = tmp_path / "map.csv"
    pd.DataFrame(
        {
            "icd": ["G80.9", "G40.9", "343.9"],
            "flag": ["10", "10", "9"],
            "phecode": ["343", "345", "343"],
            "phecode_str": ["Cerebral palsy", "Epilepsy", "Cerebral palsy"],
        }
    ).to_csv(map_path, index=False)

    summary = build_feature_matrix(diagnosis_path, map_path, tmp_path / "out", min_patients=1)
    matrix = pd.read_parquet(tmp_path / "out" / "feature_matrix.parquet")

    assert summary["n_patients"] == 3
    assert set(matrix.columns) == {"phe_343", "phe_345"}
    assert matrix.loc["1", "phe_343"] == 1
    assert matrix.loc["1", "phe_345"] == 1


def test_build_feature_matrix_filters_to_paper_comparable_cohort(tmp_path) -> None:
    diagnoses = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "source_code": ["G80.9", "G80.9", "G80.9"],
        }
    )
    diagnosis_path = tmp_path / "diagnoses.parquet"
    diagnoses.to_parquet(diagnosis_path)
    cohort_path = tmp_path / "cohort.parquet"
    pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "num_visits": [3, 2, 4],
            "gmfcs_level": [2, 3, None],
        }
    ).to_parquet(cohort_path)
    map_path = tmp_path / "map.csv"
    pd.DataFrame(
        {
            "icd": ["G80.9"],
            "flag": ["10"],
            "phecode": ["343"],
            "phecode_str": ["Cerebral palsy"],
        }
    ).to_csv(map_path, index=False)

    summary = build_feature_matrix(
        diagnosis_path,
        map_path,
        tmp_path / "out",
        cohort_path=cohort_path,
        min_visits=3,
        require_gmfcs=True,
        min_patients=1,
    )
    matrix = pd.read_parquet(tmp_path / "out" / "feature_matrix.parquet")

    assert summary["cohort_patients_after_filter"] == 1
    assert summary["n_patients"] == 1
    assert list(matrix.index) == ["1"]


def test_build_feature_matrix_excludes_phecodes(tmp_path) -> None:
    diagnoses = pd.DataFrame(
        {
            "person_id": [1, 1, 2, 2],
            "source_code": ["G80.9", "G40.9", "G80.9", "G40.9"],
        }
    )
    diagnosis_path = tmp_path / "diagnoses.parquet"
    diagnoses.to_parquet(diagnosis_path)
    map_path = tmp_path / "map.csv"
    pd.DataFrame(
        {
            "icd": ["G80.9", "G40.9"],
            "flag": ["10", "10"],
            "phecode": ["343.0", "345"],
            "phecode_str": ["Infantile cerebral palsy", "Epilepsy"],
        }
    ).to_csv(map_path, index=False)

    summary = build_feature_matrix(
        diagnosis_path,
        map_path,
        tmp_path / "out_excluded",
        min_patients=1,
        exclude_phecodes=["343.0"],
    )
    matrix = pd.read_parquet(tmp_path / "out_excluded" / "feature_matrix.parquet")

    assert summary["excluded_phecodes"] == ["343.0"]
    assert set(matrix.columns) == {"phe_345"}


def test_build_feature_matrix_uses_premapped_phecode_column(tmp_path) -> None:
    diagnoses = pd.DataFrame(
        {
            "person_id": [1, 1, 2, 3],
            "source_code": ["UNMAPPED", "ALSO_UNMAPPED", "UNMAPPED", "UNMAPPED"],
            "phecode": ["100.0", "200", "100.0", None],
            "phecode_str": ["A", "B", "A", None],
        }
    )
    diagnosis_path = tmp_path / "diagnoses.parquet"
    diagnoses.to_parquet(diagnosis_path)
    map_path = tmp_path / "map.csv"
    pd.DataFrame(
        {
            "icd": ["SHOULD_NOT_BE_USED"],
            "flag": ["10"],
            "phecode": ["999"],
            "phecode_str": ["Wrong"],
        }
    ).to_csv(map_path, index=False)

    summary = build_feature_matrix(diagnosis_path, map_path, tmp_path / "out_premapped", min_patients=1)
    matrix = pd.read_parquet(tmp_path / "out_premapped" / "feature_matrix.parquet")
    audit = pd.read_csv(tmp_path / "out_premapped" / "mapping_audit.csv")

    assert summary["mapping_source"] == "premapped_phecode+icd_phecode_map"
    assert audit.loc[0, "vocabulary_id"] == "premapped"
    assert set(matrix.columns) == {"phe_100", "phe_200"}
    assert list(matrix.index) == ["1", "2"]


def test_rows_without_a_premapped_phecode_are_mapped_from_icd(tmp_path) -> None:
    pd.DataFrame(
        {"person_id": [1, 2], "source_code": ["LOCAL", "G40.9"], "phecode": ["100", None], "phecode_str": ["A", None]}
    ).to_parquet(tmp_path / "dx.parquet")
    pd.DataFrame({"icd": ["G40.9"], "flag": ["10"], "phecode": ["345"], "phecode_str": ["Epilepsy"]}).to_csv(
        tmp_path / "map.csv", index=False)
    build_feature_matrix(tmp_path / "dx.parquet", tmp_path / "map.csv", tmp_path / "out", min_patients=1)
    matrix = pd.read_parquet(tmp_path / "out" / "feature_matrix.parquet")
    assert matrix.loc["1", "phe_100"] == 1 and matrix.loc["2", "phe_345"] == 1


def test_premapped_audit_has_the_columns_the_comparison_report_reads(tmp_path) -> None:
    pd.DataFrame({"person_id": [1], "source_code": ["X"], "phecode": ["100"]}).to_parquet(tmp_path / "dx.parquet")
    pd.DataFrame({"icd": ["G40.9"], "flag": ["10"], "phecode": ["345"]}).to_csv(tmp_path / "map.csv", index=False)
    build_feature_matrix(tmp_path / "dx.parquet", tmp_path / "map.csv", tmp_path / "out", min_patients=1)
    audit = pd.read_csv(tmp_path / "out" / "mapping_audit.csv")
    assert {"vocabulary_id", "mapped_rows", "rows", "mapping_rate"} <= set(audit.columns)


def test_no_child_left_after_the_cohort_filter_is_a_clear_error(tmp_path) -> None:
    pd.DataFrame({"person_id": [1], "source_code": ["G40.9"]}).to_parquet(tmp_path / "dx.parquet")
    pd.DataFrame({"person_id": [1], "num_visits": [1], "gmfcs_level": [2]}).to_parquet(tmp_path / "cohort.parquet")
    pd.DataFrame({"icd": ["G40.9"], "flag": ["10"], "phecode": ["345"]}).to_csv(tmp_path / "map.csv", index=False)
    with pytest.raises(ValueError, match="No diagnoses left"):
        build_feature_matrix(tmp_path / "dx.parquet", tmp_path / "map.csv", tmp_path / "out",
                             cohort_path=tmp_path / "cohort.parquet", min_visits=3)
