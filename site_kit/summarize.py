#!/usr/bin/env python3
"""Step 4: turn the two prediction files into aggregate tables that are safe to share.

Writes output/summary_clusters.csv (children per predicted cluster, predicted GMFCS mix,
low-confidence share) and output/summary_cluster_by_gmfcs.csv (counts).

How small groups are protected:
  - every count is rounded to the nearest 10, so no exact number is released
  - a cluster smaller than --min-cell is "hidden", and then no cluster's share of the total is
    given, so there is no total to subtract from
  - if any GMFCS count in a cluster is smaller than --min-cell, that cluster's whole GMFCS row is
    hidden, because one hidden cell could be worked out from the others and the cluster size
  - percentages are whole numbers, and are hidden when they rest on a small count

Children with no usable codes get no cluster. They are listed as "not classified", and no other
number in the tables depends on them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common import OUTPUT

HIDDEN = "hidden"
ROUND_TO = 10
CLUSTERS = pd.Index(list("ABCDE"), name="cluster")
GMFCS = pd.Index(["I", "II", "III", "IV", "V"], name="gmfcs")


def rounded(n: float) -> int:
    return int(ROUND_TO * ((n + ROUND_TO / 2) // ROUND_TO))


def percent(part: int, whole: int, min_cell: int) -> object:
    """Whole percentage, or "hidden" if the children counted, or those left out, are too few."""
    return round(100 * part / whole) if min(part, whole - part) >= min_cell else HIDDEN


def build_tables(children: pd.DataFrame, min_cell: int, dropped: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """children has one row per child: cluster (missing if not classified), gmfcs, low_confidence, n_model_phecodes."""
    classified = children[children["cluster"].notna()]
    # List every class, so that an empty one is hidden like any other small group.
    cross = pd.crosstab(classified["cluster"], classified["gmfcs"]).reindex(index=CLUSTERS, columns=GMFCS, fill_value=0)
    sizes = cross.sum(axis=1)

    small_cluster = sizes < min_cell
    hidden_row = (cross < min_cell).any(axis=1)

    rows = {}
    for name, n in sizes.items():
        if small_cluster[name]:
            rows[name] = [HIDDEN] * 5
            continue
        group = classified[classified["cluster"] == name]
        rows[name] = [
            rounded(n),
            HIDDEN if small_cluster.any() else percent(n, sizes.sum(), min_cell),
            percent(int(cross.loc[name, ["IV", "V"]].sum()), n, min_cell),
            percent(int(group["low_confidence"].sum()), n, min_cell),
            int(group["n_model_phecodes"].median()),
        ]
    unclassified = int(children["cluster"].isna().sum()) + dropped
    rows["not classified"] = [rounded(unclassified) if unclassified >= min_cell else HIDDEN, "", "", "", ""]
    columns = ["children", "pct_of_classified", "pct_predicted_gmfcs_iv_v", "pct_low_confidence", "median_model_phecodes"]
    clusters = pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("cluster")
    released = cross.apply(lambda column: column.map(rounded)).astype(object)
    released.loc[hidden_row] = HIDDEN
    return clusters, released


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ae", type=Path, default=OUTPUT / "ae_predictions.csv")
    parser.add_argument("--gmfcs", type=Path, default=OUTPUT / "gmfcs_predictions.csv")
    parser.add_argument("--mapping-report", type=Path, default=OUTPUT / "site_phecodes.report.json",
                        help="Written by step 2; adds the children whose codes all failed to map")
    parser.add_argument("--min-cell", type=int, default=10, help="Hide groups smaller than this")
    args = parser.parse_args()

    children = pd.read_csv(args.ae, dtype={"person_id": str}).set_index("person_id")
    children = children[["predicted", "low_confidence", "n_model_phecodes"]].rename(columns={"predicted": "cluster"})
    children["gmfcs"] = pd.read_csv(args.gmfcs, dtype={"person_id": str}).set_index("person_id")["predicted"]
    dropped = json.loads(args.mapping_report.read_text())["children_without_phecodes"] if args.mapping_report.exists() else 0

    clusters, cross = build_tables(children, args.min_cell, dropped)
    clusters.to_csv(OUTPUT / "summary_clusters.csv")
    cross.to_csv(OUTPUT / "summary_cluster_by_gmfcs.csv")
    print(clusters.to_string())
    print("\nPredicted cluster x predicted GMFCS:")
    print(cross.to_string())
    print(f"\nShare only these two files: {OUTPUT / 'summary_clusters.csv'} and {OUTPUT / 'summary_cluster_by_gmfcs.csv'}")


if __name__ == "__main__":
    main()
