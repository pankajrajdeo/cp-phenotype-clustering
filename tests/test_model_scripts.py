"""Tests for scripts/model: ICD mapping, applying the models, and protecting released models."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from cp_phenotype.phecodes import load_phecode_map, map_diagnoses_to_phecodes

MAP = pd.DataFrame(
    [
        ("343.9", "9", "343"), ("780.39", "9", "345.3"), ("V10.01", "9", "V10-phecode"), ("E849.0", "9", "E849-phecode"),
        ("E860", "9", "E860-phecode"), ("V49.2", "10", "1011"),
        ("G80.9", "10", "343"), ("E84.9", "10", "499"), ("E66.01", "10", "278.11"),
        ("E86.0", "10", "276.5"),
    ],
    columns=["ICD", "Flag", "Phecode"],
)


@pytest.fixture
def prepare(tmp_path):
    """Run prepare_input.py on rows of (person, code[, vocabulary]) and return its three outputs."""
    maps = tmp_path / "maps"
    maps.mkdir()
    MAP.to_csv(maps / "Phecode_map_v1_2_icd9_icd10cm.csv", index=False)

    def run(rows, columns=("person_id", "code")):
        source = tmp_path / "dx.csv"
        pd.DataFrame(rows, columns=list(columns)).to_csv(source, index=False)
        subprocess.run([sys.executable, ROOT / "scripts/model/prepare_input.py", "--diagnoses", source,
                        "--out", tmp_path / "out.csv", "--maps", maps], check=True, capture_output=True, text=True)
        out = pd.read_csv(tmp_path / "out.csv", dtype=str)
        unmapped = pd.read_csv(tmp_path / "out.unmapped.csv", dtype=str)
        return dict(out.groupby("person_id")["phecode"].agg(set)), unmapped, json.loads((tmp_path / "out.report.json").read_text())

    return run


def test_icd9_v_and_e_codes_are_mapped_as_icd9(prepare):
    got, _, _ = prepare([("a", "V10.01"), ("b", "E849.0"), ("c", "E84.9"), ("d", "E66.01"), ("e", "E860")])
    assert got == {"a": {"V10-phecode"}, "b": {"E849-phecode"}, "c": {"499"}, "d": {"278.11"}, "e": {"E860-phecode"}}


def test_undotted_e_code_is_icd10_only_when_the_whole_file_is_undotted(prepare):
    assert prepare([("a", "E860"), ("b", "343.9")])[0]["a"] == {"E860-phecode"}
    assert prepare([("a", "E860"), ("b", "3439")])[0]["a"] == {"276.5"}


def test_undotted_numbers_are_not_guessed_as_icd9_when_the_file_uses_dotted_codes(prepare):
    got, unmapped, _ = prepare([("a", "343.9"), ("b", "78039"), ("c", "7803912")])
    assert got == {"a": {"343"}}
    assert set(unmapped["code"]) == {"78039", "7803912"}


def test_undotted_codes_are_accepted_when_the_whole_file_is_undotted(prepare):
    got, _, _ = prepare([("a", "3439"), ("b", "78039"), ("c", "G809")])
    assert got == {"a": {"343"}, "b": {"345.3"}, "c": {"343"}}


def test_undotted_number_is_accepted_when_the_vocabulary_is_given(prepare):
    got, _, _ = prepare([("a", "343.9", "ICD9CM"), ("b", "78039", "ICD9CM")], ("person_id", "code", "vocabulary"))
    assert got["b"] == {"345.3"}


def test_short_vocabulary_names_are_accepted(prepare):
    rows = [("a", "343.9", "ICD9CM"), ("b", "78039", "ICD9"), ("c", "78039", "9"), ("d", "G809", "icd-10"), ("e", "G80.9", "")]
    got, _, _ = prepare(rows, ("person_id", "code", "vocabulary"))
    assert got == {"a": {"343"}, "b": {"345.3"}, "c": {"345.3"}, "d": {"343"}, "e": {"343"}}


def test_a_file_with_nothing_to_map_is_an_error(prepare):
    with pytest.raises(subprocess.CalledProcessError):
        prepare([])


def test_children_with_no_mapped_code_are_counted(prepare):
    _, _, report = prepare([("a", "343.9"), ("b", "ZZZ")])
    assert report["children_in_input"] == 2
    assert report["children_without_phecodes"] == 1


def test_package_and_script_map_the_same_way(prepare, tmp_path):
    rows = [("a", "V10.01"), ("b", "E849.0"), ("c", "E84.9"), ("d", "E860"), ("e", "343.9"), ("f", "78039"), ("g", "G80.9"),
            ("h", "V49.2")]
    got, _, _ = prepare(rows)
    phecode_map = load_phecode_map(tmp_path / "maps/Phecode_map_v1_2_icd9_icd10cm.csv")
    events, _, _ = map_diagnoses_to_phecodes(pd.DataFrame(rows, columns=["person_id", "source_code"]), phecode_map)
    assert dict(events.groupby("person_id")["phecode"].agg(set)) == got


@pytest.fixture
def small_model(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    pd.DataFrame({"phecode": ["10", "480", "(intercept)"], "A": [2.0, 0.0, 3.0], "B": [0.0, 2.0, 0.0]}).to_csv(
        folder / "coefficients.csv", index=False)
    return folder


def test_child_without_model_phecodes_gets_no_prediction(load_script, small_model):
    apply = load_script("scripts/model/apply_model.py")
    long = pd.DataFrame({"person_id": ["p1", "p2"], "phecode": ["10", "999"]})
    result, coverage = apply.predict(small_model, long, 0.5)
    result = result.set_index("person_id")
    assert result.loc["p1", "predicted"] == "A"
    assert pd.isna(result.loc["p2", "predicted"]) and np.isnan(result.loc["p2", "p_A"])
    assert bool(result.loc["p2", "low_confidence"])
    assert coverage["patients_with_no_model_phecodes"] == 1
    assert coverage["predicted_distribution"] == {"A": 1.0}


def test_predict_accepts_a_repeated_index(load_script, small_model):
    apply = load_script("scripts/model/apply_model.py")
    long = pd.DataFrame({"person_id": ["p1", "p2"], "phecode": ["10", "480"]}, index=[0, 0])
    result, _ = apply.predict(small_model, long, 0.5)
    assert len(result) == 2


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")
def test_r_and_python_give_the_same_predictions(small_model, tmp_path):
    long = tmp_path / "long.csv"
    pd.DataFrame({"person_id": ["100000", "p2", "p3", "p4", "p5", "p6"],
                  "phecode": ["010", "480", "999", "", "NaN", " "]}).to_csv(long, index=False)
    subprocess.run(["Rscript", ROOT / "scripts/model/apply_model.R", small_model, long, tmp_path / "r.csv"],
                   check=True, capture_output=True)
    subprocess.run([sys.executable, ROOT / "scripts/model/apply_model.py", "--model", small_model, "--input", long,
                    "--out", tmp_path / "py.csv"], check=True, capture_output=True)
    r, py = (pd.read_csv(tmp_path / f, dtype={"person_id": str}).set_index("person_id").sort_index() for f in ("r.csv", "py.csv"))
    r["low_confidence"] = r["low_confidence"].astype(bool)
    pd.testing.assert_frame_equal(r, py, check_dtype=False)


def test_training_refuses_to_overwrite_an_existing_model(load_script, tmp_path):
    train = load_script("scripts/model/train_model.py")
    (tmp_path / "ae_classifier_v1").mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        train.output_folder(tmp_path, "ae", "1", overwrite=False)
    assert train.output_folder(tmp_path, "ae", "1", overwrite=True).name == "ae_classifier_v1"
    assert train.output_folder(tmp_path, "ae", "2", overwrite=False).name == "ae_classifier_v2"
