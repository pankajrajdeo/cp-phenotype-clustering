#!/usr/bin/env python3
"""Step 0: check that everything the kit needs is in place, and say how to fix what isn't.

    python site_kit/check_setup.py            # files, Python, packages, site.env
    python site_kit/check_setup.py --connect  # also try a SELECT 1 on Trino
    python site_kit/check_setup.py --no-database  # skip the Trino checks (diagnoses already exported)
"""
from __future__ import annotations

import argparse
import importlib.util
import sys

from common import ENV_FILE, KIT, MODELS, PHECODE_DIR, ROOT, SQL_FILE, read_env

problems: list[str] = []


def check(ok: bool, label: str, fix: str = "") -> None:
    print(f"  [{'ok' if ok else 'MISSING'}] {label}")
    if not ok:
        problems.append(f"{label}: {fix}")


def phecode_map_available() -> bool:
    """True if the map is in place; if it isn't, try the download that step 2 would do."""
    if any(PHECODE_DIR.glob("*icd9*icd10cm*.csv")):
        return True
    try:
        sys.path.insert(0, str(ROOT / "scripts/model"))
        from prepare_input import find_or_download_map
        find_or_download_map(PHECODE_DIR)
    except (ImportError, SystemExit):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--connect", action="store_true", help="Also test the Trino connection")
    parser.add_argument("--no-database", action="store_true", help="Skip the Trino package and settings")
    args = parser.parse_args()

    print(f"Repository folder: {ROOT}")
    print("Python")
    check(sys.version_info >= (3, 9), f"Python {sys.version.split()[0]} (3.9 or newer)",
          "activate a Python 3.9+ environment")
    packages = [("pandas", "all steps"), ("numpy", "all steps")] + ([] if args.no_database else [("trino", "step 1 only")])
    for package, needed_for in packages:
        check(importlib.util.find_spec(package) is not None, f"package {package} ({needed_for})",
              f"pip install {package}" + ("  (not needed if you export the SQL another way)" if package == "trino" else ""))

    print("Files")
    for name, folder in MODELS.items():
        check((folder / "coefficients.csv").exists(), f"{name} model: {folder.relative_to(ROOT)}/coefficients.csv",
              "copy the whole repository, including the models/ folder")
    check((ROOT / "scripts/model/prepare_input.py").exists(), "scripts/model/prepare_input.py", "copy the whole repository")
    check((ROOT / "scripts/model/apply_model.py").exists(), "scripts/model/apply_model.py", "copy the whole repository")
    check(SQL_FILE.exists(), f"{SQL_FILE.relative_to(ROOT)}", "copy the whole repository")
    check(phecode_map_available(), f"Phecode map in {PHECODE_DIR.relative_to(ROOT)}/",
          "it couldn't be downloaded from here; get Phecode_map_v1_2_icd9_icd10cm.csv from phewascatalog.org and copy it there")

    if not args.no_database:
        print("Database settings")
        check(ENV_FILE.exists(), f"{ENV_FILE.relative_to(ROOT)}", f"cp {KIT.name}/site.env.example {KIT.name}/site.env and fill it in")
        env = read_env()
        for key in ["TRINO_HOST", "TRINO_PORT", "TRINO_USER", "TRINO_CATALOG", "TRINO_SCHEMA"]:
            check(bool(env.get(key)), key, f"set {key} in site.env")

    if args.connect and not args.no_database and not problems:
        from extract_trino import connect
        try:
            cursor = connect(env).cursor()
            cursor.execute("SELECT 1")
            cursor.fetchall()
            check(True, "Trino connection")
        except Exception as error:  # noqa: BLE001 - report any connection error plainly
            check(False, "Trino connection", f"{type(error).__name__}: {error}")

    print()
    if problems:
        print("To fix:")
        for item in problems:
            print(f"  - {item}")
        sys.exit(1)
    print("All set. Run: bash site_kit/run_site.sh")


if __name__ == "__main__":
    main()
