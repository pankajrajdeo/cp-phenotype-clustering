#!/usr/bin/env python3
"""Save which paper child is which PEDSnet child, using the institution's official ID crosswalk.

The two sources number the same children differently, and the only shared key is the medical
record number. The join runs inside the database and returns research IDs only: MRNs never
leave it. Needs database access (.env).

Output: data/reference/pedsnet_id_pairs.csv (paper_id, ped_id). Controlled; never commit it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQL = """
    SELECT DISTINCT TO_CHAR(x.PERSON_ID_REHAB) AS paper_id, TO_CHAR(m.PERSON_ID) AS ped_id
    FROM   REHAB.PERSON_ID_CROSSWALK x
    JOIN   CP_PEDSNET.OMOP_PATIENT_MAPPING m
      ON   LTRIM(TRIM(TO_CHAR(x.EPIC_MRN)), '0') = LTRIM(TRIM(TO_CHAR(m.MRN)), '0')"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "data/reference/pedsnet_id_pairs.csv")
    args = parser.parse_args()

    from cp_phenotype.db import read_sql
    from link_and_compare import load_labels

    paper_ids = load_labels().index
    pairs = read_sql(SQL, ROOT / ".env").rename(columns=str.lower)
    pairs = pairs[pairs["paper_id"].isin(paper_ids)].sort_values("paper_id")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.out, index=False)
    print(f"{pairs['paper_id'].nunique():,} of {len(paper_ids):,} paper children have a PEDSnet record -> {args.out}")


if __name__ == "__main__":
    main()
