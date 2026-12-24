"""Tests for site_kit: small-count protection, the extraction SQL and safe file writing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

HIDDEN = "hidden"


def predictions(cells: dict[tuple[str, str], int], unclassified: int = 0) -> pd.DataFrame:
    rows = [(c, g, False, 5) for (c, g), n in cells.items() for _ in range(n)]
    rows += [(np.nan, np.nan, True, 0)] * unclassified
    return pd.DataFrame(rows, columns=["cluster", "gmfcs", "low_confidence", "n_model_phecodes"])


FULL = {(c, g): 50 for c in "ABCDE" for g in ["I", "II", "III", "IV", "V"]}


@pytest.fixture
def summarize(load_script):
    return load_script("site_kit/summarize.py")


def test_counts_are_rounded_so_nothing_exact_is_released(summarize):
    clusters, cross = summarize.build_tables(predictions({**FULL, ("A", "I"): 53}), min_cell=10)
    assert cross.loc["A", "I"] == 50
    assert clusters.loc["A", "children"] == 250


def test_a_small_cell_hides_its_whole_row_but_not_the_cluster(summarize):
    clusters, cross = summarize.build_tables(predictions({**FULL, ("B", "V"): 3}), min_cell=10)
    assert cross.loc["B"].eq(HIDDEN).all()
    assert not cross.drop(index="B").eq(HIDDEN).any().any()
    assert clusters.loc["B", "children"] == 200


def test_a_missing_combination_counts_as_a_small_cell(summarize):
    _, cross = summarize.build_tables(predictions({k: v for k, v in FULL.items() if k != ("B", "V")}), min_cell=10)
    assert cross.loc["B"].eq(HIDDEN).all()


def test_an_empty_cluster_is_listed_as_hidden_not_left_out(summarize):
    clusters, cross = summarize.build_tables(predictions({k: v for k, v in FULL.items() if k[0] != "B"}), min_cell=10)
    assert (clusters.loc["B"] == HIDDEN).all()
    assert cross.loc["B"].eq(HIDDEN).all()
    assert clusters.loc["A", "pct_of_classified"] == HIDDEN


def test_a_small_cluster_hides_every_share_of_the_total(summarize):
    cells = {k: v for k, v in FULL.items() if k[0] != "B"} | {("B", "I"): 4}
    clusters, cross = summarize.build_tables(predictions(cells), min_cell=10)
    assert (clusters.loc["B"] == HIDDEN).all()
    assert cross.loc["B"].eq(HIDDEN).all()
    assert clusters.loc[list("ACDE"), "pct_of_classified"].eq(HIDDEN).all()
    assert clusters.loc["A", "children"] == 250


def test_percentages_built_on_small_counts_are_hidden(summarize):
    data = predictions(FULL)
    data.loc[data.index[data["cluster"] == "C"][:3], "low_confidence"] = True
    clusters, _ = summarize.build_tables(data, min_cell=10)
    assert clusters.loc["C", "pct_low_confidence"] == HIDDEN


def test_gmfcs_percentage_built_on_a_small_count_is_hidden(summarize):
    clusters, _ = summarize.build_tables(predictions({**FULL, ("B", "IV"): 4, ("B", "V"): 3}), min_cell=10)
    assert clusters.loc["B", "pct_predicted_gmfcs_iv_v"] == HIDDEN


def test_unclassified_children_are_reported_and_not_counted_in_a_cluster(summarize):
    clusters, _ = summarize.build_tables(predictions(FULL, unclassified=30), min_cell=10)
    assert clusters.loc["A", "children"] == 250
    assert clusters.loc["not classified", "children"] == 30


def test_a_few_unclassified_children_do_not_hide_a_cluster(summarize):
    clusters, cross = summarize.build_tables(predictions(FULL, unclassified=4), min_cell=10)
    assert clusters.loc["not classified", "children"] == HIDDEN
    assert not clusters.drop(index="not classified").eq(HIDDEN)[["children", "pct_of_classified"]].any().any()
    assert not cross.eq(HIDDEN).any().any()


def test_changing_a_small_count_changes_nothing_that_is_published(summarize):
    """Move children between a small cell and a large one: every small value must give the same tables."""
    base = {**FULL, ("A", "I"): 60, ("A", "II"): 60}
    tables = [summarize.build_tables(predictions({**base, ("A", "I"): n, ("A", "II"): 120 - n}), min_cell=10) for n in range(10)]
    for clusters, cross in tables[1:]:
        pd.testing.assert_frame_equal(clusters, tables[0][0])
        pd.testing.assert_frame_equal(cross, tables[0][1])


def test_children_dropped_during_mapping_are_added_to_not_classified(summarize):
    clusters, _ = summarize.build_tables(predictions(FULL, unclassified=30), min_cell=10, dropped=20)
    assert clusters.loc["not classified", "children"] == 50


ENV = {"TRINO_CATALOG": "cat", "TRINO_SCHEMA": "sch"}


@pytest.fixture
def run_sql(load_script):
    """Render the kit's Trino SQL and run it on DuckDB (translated by sqlglot) over a tiny OMOP database."""
    duckdb = pytest.importorskip("duckdb")
    sqlglot = pytest.importorskip("sqlglot")
    common = load_script("site_kit/common.py")

    def run(conditions, visits_per_child=3, name="render_sql", **settings):
        con = duckdb.connect()
        con.execute("ATTACH ':memory:' AS cat; CREATE SCHEMA cat.sch")
        con.execute("CREATE TABLE cat.sch.concept (concept_id BIGINT, concept_code VARCHAR, vocabulary_id VARCHAR)")
        con.execute("INSERT INTO cat.sch.concept VALUES (0,'No matching concept','None'),(1,'G80.9','ICD10CM'),"
                    "(2,'343.9','ICD9CM'),(3,'G40.909','ICD10CM'),(4,'128188000','SNOMED')")
        con.execute("CREATE TABLE cat.sch.condition_occurrence (person_id BIGINT, condition_source_concept_id BIGINT, condition_source_value VARCHAR)")
        con.executemany("INSERT INTO cat.sch.condition_occurrence VALUES (?,?,?)", conditions)
        con.execute("CREATE TABLE cat.sch.visit_occurrence (person_id BIGINT, visit_occurrence_id BIGINT)")
        people = sorted({c[0] for c in conditions})
        con.executemany("INSERT INTO cat.sch.visit_occurrence VALUES (?,?)",
                        [(p, p * 100 + i) for p in people for i in range(visits_per_child)])
        sql = getattr(common, name)({**ENV, **settings})
        cursor = con.execute(sqlglot.transpile(sql, read="trino", write="duckdb")[0])
        return [d[0] for d in cursor.description], cursor.fetchall()

    return run


def test_cohort_is_found_from_the_concept_or_from_the_source_value(run_sql):
    _, rows = run_sql([
        (1, 1, "x"),                       # ICD-10 concept
        (2, 0, "Cerebral palsy|77|G80.9"),  # concept not filled in
        (3, None, "Cerebral palsy|77|343.9"),
        (4, 4, "Cerebral palsy|77|G80.1"),  # concept filled in, but not an ICD code
        (5, 3, "Epilepsy|1|G40.909"),       # no CP
        (6, 0, "343210"),                   # a local number, not ICD-9 343
    ])
    assert {r[0] for r in rows} == {"1", "2", "3", "4"}


def test_codes_come_from_the_concept_first_and_ids_are_text(run_sql):
    columns, rows = run_sql([(100000, 1, "x|1|G80.9"), (100000, 0, "Epilepsy|1| G40.909 ")])
    assert columns == ["person_id", "code", "vocabulary"]
    assert set(rows) == {("100000", "G80.9", "ICD10CM"), ("100000", "G40.909", None)}


def test_children_with_too_few_visits_are_left_out(run_sql):
    assert run_sql([(1, 1, "x")], visits_per_child=2)[1] == []


def test_completeness_check_counts_where_codes_come_from(run_sql):
    columns, rows = run_sql([(1, 1, "x"), (1, 0, "CP|7|G80.9"), (1, 4, "55512")], name="render_check_sql")
    assert dict(zip(columns, rows[0])) == {"diagnosis_rows": 3, "from_concept": 1, "from_source_value": 1, "no_icd_code": 1}


def test_a_dropped_connection_leaves_no_partial_file(load_script, tmp_path):
    extract = load_script("site_kit/extract_trino.py")

    class Dropped:
        calls = 0

        def fetchmany(self, size):
            self.calls += 1
            if self.calls > 1:
                raise ConnectionError("lost")
            return [("1", "G80.9", "ICD10CM")]

    target = tmp_path / "site_dx.csv"
    with pytest.raises(ConnectionError):
        extract.write_rows(Dropped(), target)
    assert list(tmp_path.iterdir()) == []
