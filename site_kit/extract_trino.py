#!/usr/bin/env python3
"""Step 1: pull CP children's ICD codes from a Trino (OMOP/PEDSnet) database.

Reads connection settings from site_kit/site.env and writes output/site_dx.csv with columns
person_id, code, vocabulary. Only codes leave the database: no names, dates or MRNs.

    python site_kit/extract_trino.py              # run the query and save the CSV
    python site_kit/extract_trino.py --test       # check the connection with SELECT 1
    python site_kit/extract_trino.py --check-data # count how many diagnoses have a usable ICD code
    python site_kit/extract_trino.py --sql-only   # print the SQL, and save it to output/cp_diagnoses.sql
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from common import ENV_FILE, OUTPUT, read_env, render_check_sql, render_sql

REQUIRED = ["TRINO_HOST", "TRINO_PORT", "TRINO_USER", "TRINO_CATALOG", "TRINO_SCHEMA"]


def connect(env: dict[str, str]):
    try:
        import trino
    except ImportError:
        sys.exit("The 'trino' package is missing. Install it with: pip install trino\n"
                 "Or run with --sql-only and export the query from your usual tool.")
    auth = None
    if env.get("TRINO_PASSWORD"):
        auth = trino.auth.BasicAuthentication(env["TRINO_USER"], env["TRINO_PASSWORD"])
    return trino.dbapi.connect(
        host=env["TRINO_HOST"], port=int(env["TRINO_PORT"]), user=env["TRINO_USER"],
        catalog=env["TRINO_CATALOG"], schema=env["TRINO_SCHEMA"],
        http_scheme=env.get("TRINO_HTTP_SCHEME") or "https", auth=auth,
    )


def write_rows(cursor, target: Path) -> tuple[int, int, int]:
    """Save the query result. Returns the number of rows, children, and rows without a vocabulary.

    Rows go to a temporary file that is renamed at the end, so a dropped connection can't leave a
    partial file that looks complete.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    rows, no_vocabulary, people = 0, 0, set()
    try:
        with partial.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["person_id", "code", "vocabulary"])
            while batch := cursor.fetchmany(50_000):
                writer.writerows(batch)
                rows += len(batch)
                no_vocabulary += sum(r[2] is None for r in batch)
                people.update(r[0] for r in batch)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return rows, len(people), no_vocabulary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sql-only", action="store_true", help="Print and save the SQL, then stop")
    parser.add_argument("--check-data", action="store_true", help="Only count how many diagnoses have a usable ICD code")
    parser.add_argument("--test", action="store_true", help="Only test the connection")
    parser.add_argument("--out", default=str(OUTPUT / "site_dx.csv"))
    args = parser.parse_args()

    env = read_env()
    needed = ["TRINO_CATALOG", "TRINO_SCHEMA"] if args.sql_only else REQUIRED
    missing = [k for k in needed if not env.get(k)]
    if missing:
        sys.exit(f"Missing in {ENV_FILE}: {', '.join(missing)}. Copy site.env.example to site.env and fill it in.")

    if args.sql_only:
        sql = render_sql(env)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "cp_diagnoses.sql").write_text(sql + "\n")
        print(sql)
        return

    cursor = connect(env).cursor()
    if args.test:
        cursor.execute("SELECT 1")
        print("Connection OK:", cursor.fetchall())
        return

    if args.check_data:
        cursor.execute(render_check_sql(env))
        total, concept, source_value, neither = cursor.fetchone()
        print(f"{total:,} diagnosis rows")
        for label, n in [("ICD code from the source concept", concept), ("ICD code from the source value", source_value),
                         ("no ICD code (will be missed)", neither)]:
            print(f"  {label}: {n:,} ({n / max(total, 1):.1%})")
        return

    cursor.execute(render_sql(env))
    rows, people, no_vocabulary = write_rows(cursor, args.out)
    print(f"wrote {rows:,} person-code rows for {people:,} children to {args.out}")
    print(f"  {no_vocabulary / max(rows, 1):.1%} of rows came from the source value because the source concept wasn't an ICD code")
    if not rows:
        sys.exit("No children found. Run with --check-data to see whether this database has usable ICD codes.")


if __name__ == "__main__":
    main()
