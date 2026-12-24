#!/usr/bin/env python3
"""Export the paper's Phecode, ICD-10-CM, and SNOMED feature-matrix workbooks to parquet.

The three workbooks under misc/CP_clusters_data/ share one de-identified PERSON_ID
scheme with the paper supplement (cp_cluster_sup_v4.csv) and subcluster.csv. Each
export writes a binary patient x code matrix plus a definitions CSV whose columns
(phecode, phenotype, category) match what ae_explained_variance_by_prevalence.py reads.

Workbook layouts:
- phecodes: row 0 = id header + Phecode chapter, row 1 = Phecode names, rows 2+ = patients.
- icd:      row 0 = id header + ICD-10-CM codes, row 1 = code descriptions, rows 2+ = patients.
- snomed:   col 0 = row labels; row 0 = person_id/demographic header, row 1 = SNOMED names,
            row 2 = SNOMED codes, rows 3+ = patients; codes start at col 9.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEMOGRAPHIC_COLS = 11  # id + 10 demographic/care columns in the phecode and icd sheets


def _finish(ids: pd.Series, codes: list[str], names: list[str], categories: list[str], body: pd.DataFrame, prefix: str):
    keep = [i for i, code in enumerate(codes) if code not in {"", "nan", "None"}]
    columns = [f"{prefix}{codes[i]}" if prefix else codes[i] for i in keep]
    values = body.iloc[:, keep].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    matrix = pd.DataFrame((values > 0).astype(np.uint8), index=ids.to_numpy(), columns=columns)
    matrix.index.name = "person_id"
    # Collapse any duplicate code columns (presence in either copy counts).
    matrix = matrix.T.groupby(level=0).max().T
    definitions = (
        pd.DataFrame(
            {
                "phecode": columns,
                "phenotype": [names[i] for i in keep],
                "category": [categories[i] for i in keep],
            }
        )
        .drop_duplicates("phecode")
        .reset_index(drop=True)
    )
    return matrix, definitions


def _clean_ids(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def export_phecodes(path: Path):
    raw = pd.read_excel(path, header=None, engine="openpyxl")
    chapters = raw.iloc[0, DEMOGRAPHIC_COLS:].astype(str).tolist()
    names = raw.iloc[1, DEMOGRAPHIC_COLS:].astype(str).str.strip().tolist()
    body = raw.iloc[2:, DEMOGRAPHIC_COLS:]
    ids = _clean_ids(raw.iloc[2:, 0])
    return _finish(ids, names, names, chapters, body, prefix="")


def export_icd(path: Path):
    raw = pd.read_excel(path, header=None, engine="openpyxl")
    codes = raw.iloc[0, DEMOGRAPHIC_COLS:].astype(str).str.strip().tolist()
    names = raw.iloc[1, DEMOGRAPHIC_COLS:].astype(str).tolist()
    body = raw.iloc[2:, DEMOGRAPHIC_COLS:]
    ids = _clean_ids(raw.iloc[2:, 0])
    return _finish(ids, codes, names, [""] * len(codes), body, prefix="ICD10CM:")


def export_snomed(path: Path):
    raw = pd.read_excel(path, header=None, engine="openpyxl")
    first_code_col = 9
    names = raw.iloc[1, first_code_col:].astype(str).tolist()
    codes = _clean_ids(raw.iloc[2, first_code_col:]).tolist()
    body = raw.iloc[3:, first_code_col:]
    ids = _clean_ids(raw.iloc[3:, 1])
    return _finish(ids, codes, names, [""] * len(codes), body, prefix="SNOMED:")


EXPORTERS = {
    "phecode": ("cp_cluster_feature_matrix_phecodes.xlsx", export_phecodes),
    "icd10cm": ("cp_cluster_feature_matrix_icd.xlsx", export_icd),
    "snomed": ("cp_cluster_feature_matrix_snomed.xlsx", export_snomed),
}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=root / "misc/CP_clusters_data", type=Path)
    parser.add_argument("--out", default=root / "data/processed/vocabulary_matrices", type=Path)
    parser.add_argument("--vocabularies", nargs="+", default=list(EXPORTERS), choices=list(EXPORTERS))
    args = parser.parse_args()

    for vocab in args.vocabularies:
        filename, exporter = EXPORTERS[vocab]
        matrix, definitions = exporter(args.source_dir / filename)
        out_dir = args.out / vocab
        out_dir.mkdir(parents=True, exist_ok=True)
        matrix.reset_index().to_parquet(out_dir / "feature_matrix.parquet", index=False)
        definitions.to_csv(out_dir / "definitions.csv", index=False)
        print(
            f"{vocab}: {matrix.shape[0]} patients x {matrix.shape[1]} codes, "
            f"{int(matrix.to_numpy().sum())} positive entries -> {out_dir}",
            flush=True,
        )


if __name__ == "__main__":
    main()
