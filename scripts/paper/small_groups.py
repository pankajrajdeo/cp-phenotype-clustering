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


def combine_totals(counts: pd.DataFrame, min_group: int = MIN_GROUP) -> pd.Series:
    """Column totals. The last columns are combined when a total, less the clusters shown in full, would leave a small group."""
    clusters, _ = levels_to_combine(counts, min_group)
    total, left = counts.sum(), counts.loc[clusters].sum()
    small = [i for i, n in enumerate(left) if n < min_group] if clusters else []
    if not small:
        return total
    start = min(small[0], len(counts.columns) - 2)
    while left.iloc[start:].sum() < min_group:
        start -= 1
    levels = list(counts.columns[start:])
    return pd.concat([total.iloc[:start], pd.Series({combined_name(levels): total[levels].sum()})])


def hide_small(percent: pd.Series, n: pd.Series, minimum: int) -> pd.Series:
    """Percentages of groups of size n, missing where they describe fewer than `minimum` children."""
    return percent.where((percent / 100 * n).round() >= minimum)


def upper_limit(percent: pd.Series, n: pd.Series, minimum: int = MIN_COUNT) -> pd.Series:
    """Percentages as text; an upper limit such as "<3" where they describe fewer than `minimum` children."""
    shown = hide_small(percent, n, minimum)
    return pd.Series([f"{v:g}" if pd.notna(v) else f"<{math.ceil(100 * minimum / size)}" for v, size in zip(shown, n)], index=percent.index)
