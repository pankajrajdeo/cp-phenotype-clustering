"""Hide small cluster x GMFCS groups in the published tables and figures.

Cluster sizes and GMFCS totals are published, so hiding one small group is not enough: it could be
worked out by subtraction. The higher GMFCS levels are therefore combined, over the same levels, in
at least two clusters.
"""
from __future__ import annotations

import math

import pandas as pd

MIN_GROUP = 40
MIN_COUNT = 10


def levels_to_combine(counts: pd.DataFrame, min_group: int = MIN_GROUP) -> tuple[list[str], list[str]]:
    """Clusters (rows) and GMFCS levels (columns, the last ones) to show as one combined group."""
    small = counts < min_group
    if not small.any(axis=None):
        return [], []
    clusters = list(counts.index[small.any(axis=1)])
    for start in range(len(counts.columns) - 2, -1, -1):
        levels = list(counts.columns[start:])
        left = counts.loc[clusters].drop(columns=levels)
        if (counts.loc[clusters, levels].sum(axis=1) >= min_group).all() and not (left < min_group).any(axis=None):
            break
    else:
        raise ValueError(f"A cluster has fewer than {min_group} children")
    if len(clusters) == 1:
        others = counts.drop(index=clusters)[levels].min(axis=1)
        clusters.append(others.idxmin())
    return sorted(clusters), levels


def combined_name(levels: list[str]) -> str:
    return f"{levels[0]}–{levels[-1]}"


def combine(counts: pd.DataFrame, min_group: int = MIN_GROUP) -> pd.DataFrame:
    """The counts with the combined groups in an extra column and the hidden cells missing."""
    clusters, levels = levels_to_combine(counts, min_group)
    out = counts.astype("Float64")
    if clusters:
        out[combined_name(levels)] = out.loc[clusters, levels].sum(axis=1).reindex(out.index)
        out.loc[clusters, levels] = pd.NA
    return out


def row_percent_labels(counts: pd.DataFrame, min_count: int = MIN_COUNT) -> pd.DataFrame:
    """Whole row percentages; counts under min_count become an upper limit such as "<3"."""
    totals = counts.sum(axis=1)
    return pd.DataFrame(
        [[f"{100 * n / totals[row]:.0f}" if n >= min_count else f"<{math.ceil(100 * min_count / totals[row])}"
          for n in counts.loc[row]] for row in counts.index],
        index=counts.index, columns=counts.columns)
