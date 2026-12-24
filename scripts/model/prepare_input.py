#!/usr/bin/env python3
"""Turn a site's ICD diagnosis codes into the person_id,phecode file the models expect.

Input: one row per patient-diagnosis (CSV or parquet) with a patient identifier, an ICD
code, and optionally the vocabulary (ICD9CM or ICD10CM; inferred from the code if absent):

    person_id,code,vocabulary
    P001,G40.219,ICD10CM
    P001,J18.9,ICD10CM
    P002,343.9,ICD9CM

Codes are mapped with Phecode Map v1.2 (ICD-9-CM and ICD-10-CM), file
Phecode_map_v1_2_icd9_icd10cm.csv. Put it in --maps yourself, or the script downloads it
from phewascatalog.org on first use (machines without internet need the manual copy).

When the vocabulary is absent it is worked out from the code. Numbers without a decimal point,
such as 78039, are read as ICD-9 only if no code in the file has a decimal point; otherwise they
are more likely local identifiers and are left unmapped.

Needs only pandas (and pyarrow for parquet input). Output: deduplicated person_id,phecode
rows, unmapped codes in <out stem>.unmapped.csv, and counts in <out stem>.report.json,
including children none of whose codes could be mapped (they are absent from the output).
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MAP_NAME = "Phecode_map_v1_2_icd9_icd10cm.csv"
MAP_URLS = [
    "https://phewascatalog.org/phewas/data/Phecode_map_v1_2_icd9_icd10cm.csv.zip",
    "https://phewascatalog.org/files/Phecode_map_v1_2_icd9_icd10cm.csv",
    "https://phewascatalog.org/files/Phecode_map_v1_2_icd9_icd10cm.csv.zip",
]


VOCABULARIES = {"9": "ICD9CM", "ICD9": "ICD9CM", "ICD9CM": "ICD9CM", "ICD9DX": "ICD9CM",
                "10": "ICD10CM", "ICD10": "ICD10CM", "ICD10CM": "ICD10CM", "ICD10DX": "ICD10CM"}


def norm(code: pd.Series) -> pd.Series:
    return code.astype(str).str.upper().str.strip().str.replace(".", "", regex=False).str.replace(" ", "", regex=False)


def find_or_download_map(folder: Path) -> Path:
    found = sorted(folder.glob("*icd9*icd10cm*.csv")) if folder.exists() else []
    if found:
        return found[0]
    folder.mkdir(parents=True, exist_ok=True)
    for url in MAP_URLS:
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
        except Exception:  # noqa: BLE001 - try the next mirror
            continue
        target = folder / MAP_NAME
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                name = next(n for n in zf.namelist() if n.endswith(".csv"))
                target.write_bytes(zf.read(name))
        else:
            target.write_bytes(data)
        return target
    raise SystemExit(
        f"Phecode map not found in {folder} and it could not be downloaded.\n"
        f"Download {MAP_NAME} from https://phewascatalog.org/phecodes on a machine with internet, "
        f"copy it into {folder}, and run again (or pass --maps <folder>)."
    )


def load_map(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str)
    cols = {c.lower(): c for c in raw.columns}
    out = pd.DataFrame({
        "vocabulary": raw[cols["flag"]].str.strip().map({"9": "ICD9CM", "10": "ICD10CM"}),
        "key": norm(raw[cols["icd"]]),
        "phecode": raw[cols["phecode"]].str.strip(),
    }).dropna()
    return out.drop_duplicates()


def assign_vocabulary(code: pd.Series, given: pd.Series | None = None) -> pd.Series:
    """ICD9CM, ICD10CM or "unknown" for each code. cp_phenotype.phecodes follows the same rules.

    ICD-9 V and E codes also start with a letter, but their shape differs from ICD-10-CM:
    V plus 2 digits with at most 2 decimals (V10.01), or E plus 3 digits before the point (E849.0).
    If the codes without a vocabulary are written with decimal points, then E860 is also ICD-9
    (ICD-10-CM would be E86.0), and 78039 is not a diagnosis code at all.
    """
    text = code.astype(str).str.upper().str.strip()
    vocabulary = pd.Series("ICD10CM", index=code.index)
    vocabulary[text.str.match(r"\d")] = "ICD9CM"
    guessed = pd.Series(True, index=code.index)
    if given is not None:
        given = given.astype(str).str.upper().str.replace(r"[-_\s]", "", regex=True).map(VOCABULARIES)
        guessed = given.isna()
        vocabulary = vocabulary.where(guessed, given)
    dotted = text[guessed].str.contains(".", regex=False).any()
    number = r"\d{3}(\.\d{0,2})?" if dotted else r"\d{3,5}"
    vocabulary[guessed & text.str.match(r"\d") & ~text.str.fullmatch(number)] = "unknown"
    vocabulary[text.str.fullmatch(r"V\d{2}(\.?\d{1,2})?|E\d{3}\.\d")] = "ICD9CM"
    if dotted:
        vocabulary[guessed & text.str.fullmatch(r"E\d{3}")] = "ICD9CM"
    return vocabulary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--diagnoses", required=True, type=Path, help="CSV/parquet with patient id, ICD code[, vocabulary]")
    parser.add_argument("--out", required=True, type=Path, help="Output CSV of person_id,phecode")
    parser.add_argument("--person-col", default="person_id")
    parser.add_argument("--code-col", default="code")
    parser.add_argument("--vocabulary-col", default="vocabulary", help="Optional; inferred from the code when missing")
    parser.add_argument("--maps", type=Path, default=ROOT / "data/external/phecode", help="Folder holding the Phecode map")
    args = parser.parse_args()

    if not args.diagnoses.exists():
        raise SystemExit(f"Input file not found: {args.diagnoses.resolve()}")
    phecode_map = load_map(find_or_download_map(args.maps))

    raw = pd.read_parquet(args.diagnoses) if args.diagnoses.suffix == ".parquet" else pd.read_csv(args.diagnoses, dtype=str)
    raw.columns = [c.lower() for c in raw.columns]
    person_col, code_col, vocab_col = args.person_col.lower(), args.code_col.lower(), args.vocabulary_col.lower()
    for col in (person_col, code_col):
        if col not in raw.columns:
            raise SystemExit(f"Column '{col}' not in {args.diagnoses.name}; columns are {list(raw.columns)}")
    raw = raw[raw[person_col].notna() & raw[code_col].notna()].reset_index(drop=True)
    dx = pd.DataFrame({"person_id": raw[person_col].astype(str), "code": raw[code_col].astype(str)})
    dx["key"] = norm(dx["code"])
    dx = dx[dx["key"].str.len() > 0]
    dx["vocabulary"] = assign_vocabulary(dx["code"], raw.loc[dx.index, vocab_col] if vocab_col in raw.columns else None)

    merged = dx.merge(phecode_map, on=["vocabulary", "key"], how="left")
    # In a file without decimal points, E860 can be either vocabulary: use ICD-9-CM if ICD-10-CM has no match.
    retry_mask = merged["phecode"].isna() & merged["key"].str.fullmatch(r"E\d{3,4}")
    if retry_mask.any():
        retry = merged.loc[retry_mask, ["person_id", "code", "key"]].assign(vocabulary="ICD9CM")
        retry = retry.merge(phecode_map, on=["vocabulary", "key"], how="left")
        merged = pd.concat([merged[~retry_mask], retry], ignore_index=True)

    out = merged.dropna(subset=["phecode"])[["person_id", "phecode"]].drop_duplicates()
    unmapped = (merged[merged["phecode"].isna()].groupby(["vocabulary", "code"]).size()
                .rename("rows").sort_values(ascending=False).reset_index())
    children = raw[person_col].astype(str).nunique()
    report_json = {"children_in_input": children, "children_without_phecodes": children - out["person_id"].nunique()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    unmapped.to_csv(args.out.with_name(args.out.stem + ".unmapped.csv"), index=False)

    args.out.with_name(args.out.stem + ".report.json").write_text(json.dumps(report_json, indent=2))

    codes = merged.drop_duplicates(["person_id", "vocabulary", "key"])
    report = codes.groupby("vocabulary").agg(codes=("key", "size"), share_mapped=("phecode", lambda p: p.notna().mean()))
    print(f"wrote {len(out):,} person-phecode rows for {out['person_id'].nunique():,} patients to {args.out}")
    print(report.round(3).to_string())
    print(f"children with no code that maps to a Phecode (left out): {report_json['children_without_phecodes']:,} of {children:,}")
    if out.empty:
        raise SystemExit("Nothing could be mapped. Check that the input has rows and that the code column holds ICD codes.")


if __name__ == "__main__":
    main()
