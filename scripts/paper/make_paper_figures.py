#!/usr/bin/env python3
"""Generate the manuscript figures from controlled local artifacts and audit outputs.

Every figure is rebuilt from data files (no hand-edited values), and each is written
as PDF (vector, for the journal), SVG, and 300-dpi PNG under outputs/figures/.

Figures: fig1 workflow; fig2 UMAP; fig3 A-E by GMFCS; fig4 SHAP; fig5 Phecode heatmap; fig6 explained
variance; fig7 placement; fig8 stability; fig9 outcomes; fig10 robustness; figS1 vocabularies;
figS2 new PEDSnet children; figS3 same child in PEDSnet; figS4 vocabulary contrasts; figS5 later outcomes from early records.

Inputs are the reports written by the other scripts (see run_all.sh) and the controlled reference
files under data/. A figure whose input is missing is skipped with a message, and the script then
exits with an error so a missing figure can't go unnoticed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from display_names import display_name  # noqa: E402
from small_groups import MIN_COUNT, MIN_GROUP, combine, combine_totals, combined_name, hide_small, levels_to_combine, row_percent_labels  # noqa: E402

# ---------------------------------------------------------------------------
# Style. Palette slots validated with the dataviz validator (light surface):
# categorical A-E passes lightness, chroma, adjacent CVD (worst dE 11.8) and
# normal-vision (worst dE 20.5); contrast relief is provided by direct labels.
# GMFCS I-V is an ordinal single-hue ramp (passes monotone/step/contrast checks).
# ---------------------------------------------------------------------------
CLUSTERS = ["A", "B", "C", "D", "E"]
CLUSTER_COLORS = dict(zip(CLUSTERS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
GMFCS = ["I", "II", "III", "IV", "V"]
GMFCS_COLORS = dict(zip(GMFCS, ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]))
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"
SURFACE = "#ffffff"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MM = 1 / 25.4
FULL_WIDTH = 180 * MM
HALF_WIDTH = 88 * MM

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7,
        "axes.edgecolor": "#8c8c8c",
        "axes.linewidth": 0.6,
        "axes.labelcolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 6.5,
        "text.color": TEXT,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "figure.dpi": 150,
    }
)


def _load_module(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {name}", flush=True)


# Names as they appear in the Phecode map, and how the figures print them.
def panel_label(ax, letter: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def y_grid(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Shared data loading
# ---------------------------------------------------------------------------
class Data:
    def __init__(self, root: Path):
        self.root = root
        self.variance = _load_module("ae_explained_variance_by_prevalence")
        self.association = _load_module("ae_gmfcs_association")
        self.labels = self.association.load_supplement(root / "data/original_reference/cluster/cp_cluster_sup_v4.csv")
        self.reports = root / "outputs/reports"

    def reference_matrix(self) -> pd.DataFrame:
        from cp_phenotype.cluster import load_feature_matrix

        matrix = load_feature_matrix(self.root / "data/processed/reference_rebuild/feature_matrix.parquet")
        matrix.index = matrix.index.map(self.variance.clean_person_id)
        matrix = (matrix > 0).astype(float)
        return matrix.loc[matrix.index.intersection(self.labels.index)]

    def umap(self) -> pd.DataFrame:
        import anndata as ad

        adata = ad.read_h5ad(self.root / "data/original_reference/data/cpdiag_adata_t_all.h5ad", backed="r")
        coords = pd.DataFrame(np.asarray(adata.obsm["X_umap"]), index=adata.obs_names, columns=["u1", "u2"])
        coords.index = coords.index.map(self.variance.clean_person_id)
        return coords.join(self.labels, how="inner")


# ---------------------------------------------------------------------------
# Figure 1: workflow schematic
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, title, body="", face="#f5f8fc", edge="#c9d6e6", title_color=TEXT, fs=6.0):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", linewidth=0.7, edgecolor=edge, facecolor=face
        )
    )
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=fs + 0.4, fontweight="bold", color=title_color)
    if body:
        ax.text(x + w / 2, y + h - 0.058, body, ha="center", va="top", fontsize=fs - 0.6, color=TEXT_2, linespacing=1.3)


def _arrow(ax, x0, y0, x1, y1, color="#8c8c8c"):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, linewidth=0.9, color=color, shrinkA=0, shrinkB=0
        )
    )


def _stage_band(ax, y, h, label, color):
    ax.add_patch(Rectangle((0.0, y), 0.006, h, color=color, linewidth=0))
    ax.text(0.016, y + h - 0.012, label, ha="left", va="top", fontsize=7.6, fontweight="bold", color=color)


def figure1(data: Data, out: Path) -> None:
    coords = data.umap()
    counts = data.labels["Cluster"].value_counts()
    n_patients = len(data.labels)
    n_features = data.reference_matrix().shape[1]
    import anndata as ad
    variance_ratio = np.asarray(ad.read_h5ad(data.root / "data/original_reference/data/cpdiag_adata_t_all.h5ad",
                                             backed="r").uns["pca"]["variance_ratio"], dtype=float)
    pc15_variance = float(variance_ratio[:15].sum())
    fig = plt.figure(figsize=(FULL_WIDTH, FULL_WIDTH * 0.66))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    stage_colors = ["#1757ac", "#b85a1f", "#007a62", "#5a5a5a"]

    # Step 1 -----------------------------------------------------------------
    y1, h1 = 0.735, 0.250
    _stage_band(ax, y1, h1, "1  Data extraction, harmonization, and matrix construction", stage_colors[0])
    bw, bh, by = 0.163, 0.160, y1 + 0.025
    xs = [0.016, 0.211, 0.406, 0.601]
    _box(ax, xs[0], by, bw, bh, "Epic EHR", "Clinician-entered IMO terms\n(Epic Clarity); mapped to\nICD-9/10-CM by versioned\nIMO→ICD lookup tables")
    _box(ax, xs[1], by, bw, bh, "CP cohort", f"Children with a CP diagnosis\nand a GMFCS level\nn = {n_patients:,}")
    _box(ax, xs[2], by, bw, bh, "Phecode mapping", "ICD-9/10-CM → Phecode v1.2;\npresence per child,\naggregated across visits")
    _box(ax, xs[3], by, bw, bh, "Feature matrix", f"{n_patients:,} patients ×\n{n_features - 1:,} Phecodes + 1 flag\nfor unmapped diagnoses")
    for i in range(3):
        _arrow(ax, xs[i] + bw + 0.004, by + bh / 2, xs[i + 1] - 0.004, by + bh / 2)
    # matrix glyph (illustrative, not patient data)
    gx, gy, cell = 0.800, by + 0.020, 0.0105
    rng = np.random.default_rng(7)
    glyph = rng.random((12, 16)) < 0.22
    for r in range(glyph.shape[0]):
        for c in range(glyph.shape[1]):
            ax.add_patch(
                Rectangle(
                    (gx + c * cell, gy + r * cell), cell * 0.86, cell * 0.86,
                    color="#1757ac" if glyph[r, c] else "#e3ebf5", linewidth=0,
                )
            )
    ax.text(gx + 8 * cell, gy - 0.012, "Phecodes →", ha="center", va="top", fontsize=5.6, color=TEXT_2)
    ax.text(gx - 0.008, gy + 6 * cell, "Patients", ha="right", va="center", rotation=90, fontsize=5.6, color=TEXT_2)
    _arrow(ax, xs[3] + bw + 0.004, by + bh / 2, gx - 0.018, by + bh / 2)

    # Step 2 -----------------------------------------------------------------
    y2, h2 = 0.420, 0.290
    _stage_band(ax, y2, h2, "2  Cluster discovery", stage_colors[1])
    face2, edge2 = "#fdf5ef", "#ecd2bf"
    by2, bh2, bw2 = y2 + 0.025, 0.170, 0.137
    xs2 = [0.016, 0.170, 0.324, 0.478]
    _box(ax, xs2[0], by2, bw2, bh2, "Normalization", "Counts scaled to $10^4$\nper patient,\nthen log(1 + x)", face2, edge2)
    _box(ax, xs2[1], by2, bw2, bh2, "PCA", f"50 components;\nfirst 15 build the graph\n({pc15_variance:.1%} of variance)", face2, edge2)
    _box(ax, xs2[2], by2, bw2, bh2, "Patient graph", "k-nearest neighbors\n(k = 30, Euclidean),\nUMAP edge weights", face2, edge2)
    _box(ax, xs2[3], by2, bw2, bh2, "Leiden", "Community detection\n(resolution 0.5)\n5 clusters, A–E", face2, edge2)
    for i in range(3):
        _arrow(ax, xs2[i] + bw2 + 0.004, by2 + bh2 / 2, xs2[i + 1] - 0.004, by2 + bh2 / 2)
    # UMAP thumbnail from the real embedding
    tx, ty, tw, th = 0.660, y2 + 0.020, 0.165, 0.215
    _arrow(ax, xs2[3] + bw2 + 0.004, by2 + bh2 / 2, tx - 0.006, by2 + bh2 / 2)
    inset = fig.add_axes([tx, ty, tw, th])
    for cl in CLUSTERS:
        pts = coords[coords["Cluster"] == cl]
        inset.scatter(pts.u1, pts.u2, s=0.25, color=CLUSTER_COLORS[cl], linewidths=0, rasterized=True)
    for cl in CLUSTERS:
        pts = coords[coords["Cluster"] == cl]
        inset.text(pts.u1.median(), pts.u2.median(), cl, ha="center", va="center", fontsize=6.5, fontweight="bold",
                   color=TEXT, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    inset.set_xticks([])
    inset.set_yticks([])
    for s in inset.spines.values():
        s.set_visible(False)
    inset.set_title("UMAP of patient graph", fontsize=6, fontweight="normal", color=TEXT_2, pad=1)
    # cluster legend with n
    lx, ly = 0.845, y2 + 0.205
    for i, cl in enumerate(CLUSTERS):
        yy = ly - i * 0.036
        ax.add_patch(Rectangle((lx, yy - 0.010), 0.014, 0.020, color=CLUSTER_COLORS[cl], linewidth=0))
        ax.text(lx + 0.022, yy, f"Cluster {cl}  n = {counts[cl]:,}", va="center", fontsize=6.2)

    # Step 3 and 4 ------------------------------------------------------------
    y3, h3 = 0.015, 0.380
    _stage_band(ax, y3, h3, "3  Cluster interpretation", stage_colors[2])
    ax.add_patch(Rectangle((0.505, y3), 0.006, h3, color=stage_colors[3], linewidth=0))
    ax.text(0.521, y3 + h3 - 0.012, "4  Quantifying explained variability", ha="left", va="top", fontsize=7.6,
            fontweight="bold", color=stage_colors[3])
    face3, edge3 = "#eff8f5", "#bfe0d6"
    bh3, bw3 = 0.120, 0.150
    row_a, row_b = y3 + 0.200, y3 + 0.040
    _box(ax, 0.016, row_a, bw3, bh3, "Cluster exploration", "Demographics, care use,\nand mortality", face3, edge3)
    _box(ax, 0.178, row_a, bw3, bh3, "Signature Phecodes", "Prevalence, enrichment,\nand SHAP attribution", face3, edge3)
    _box(ax, 0.340, row_a, bw3, bh3, "Phecode groups", "Level 1 groups and\nlevel 2 subgroups", face3, edge3)
    _box(ax, 0.016, row_b, 0.474, bh3, "GMFCS stratification (post hoc)",
         "Each A–E cluster split by GMFCS level I–V\n→ 25 cluster-by-severity subclusters", face3, edge3)
    _arrow(ax, 0.253, row_a - 0.004, 0.253, row_b + bh3 + 0.004)

    face4, edge4 = "#f4f4f4", "#d6d6d6"
    bw4 = 0.152
    xs4 = [0.521, 0.681, 0.841]
    _box(ax, xs4[0], row_a, bw4, bh3, "PCA variance", "Variance retained by\nthe first 15 and 50 PCs", face4, edge4)
    _box(ax, xs4[1], row_a, bw4, bh3, "Between-group η²", "Variance explained by\nA–E, GMFCS, and\nthe 25 subclusters", face4, edge4)
    _box(ax, xs4[2], row_a, bw4, bh3, "Prevalence filter", "Repeated with rare\nPhecodes removed\n(≥50 to ≥600 patients)", face4, edge4)
    _box(ax, xs4[0], row_b, 0.232, bh3, "A–E vs GMFCS association", "Cramér's V, ARI, NMI;\ncross-prediction (λ)", face4, edge4)
    _box(ax, xs4[0] + 0.240, row_b, 0.232, bh3, "Placement accuracy", "Cross-validated classifier:\nA–E, GMFCS, 25 subclusters", face4, edge4)

    save(fig, out, "fig1_workflow")


# ---------------------------------------------------------------------------
# Figure 2: UMAP by cluster and by GMFCS
# ---------------------------------------------------------------------------
def figure2(data: Data, out: Path) -> None:
    coords = data.umap()
    # Both panels show the same points, so panel b uses the combined levels: otherwise small groups could be counted.
    combined, levels = levels_to_combine(pd.crosstab(coords["Cluster"], coords["GMFCS"])[GMFCS])
    shown = [g for g in GMFCS if g not in levels] + ([combined_name(levels)] if combined else [])
    gmfcs_colors = {g: GMFCS_COLORS.get(g, GMFCS_COLORS["V"]) for g in shown}
    coords = coords.assign(GMFCS=coords["GMFCS"].where(~coords["GMFCS"].isin(levels), shown[-1]))
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, FULL_WIDTH * 0.43))
    order = coords.sample(frac=1.0, random_state=0)  # random draw order so no group is hidden underneath
    for ax, key, colors, title in [
        (axes[0], "Cluster", CLUSTER_COLORS, "Multimorbidity cluster"),
        (axes[1], "GMFCS", gmfcs_colors, "GMFCS level"),
    ]:
        ax.scatter(order.u1, order.u2, s=2.2, c=order[key].map(colors), linewidths=0, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title(title, loc="left")
        ax.set_aspect("equal", adjustable="datalim")
    counts = coords["Cluster"].value_counts()
    for cl in CLUSTERS:
        pts = coords[coords["Cluster"] == cl]
        axes[0].text(pts.u1.median(), pts.u2.median(), f"{cl}\nn = {counts[cl]:,}", ha="center", va="center",
                     fontsize=6.5, fontweight="bold", linespacing=1.1,
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CLUSTER_COLORS[cl], lw=0.8, alpha=0.92))
    handles = [plt.Line2D([], [], marker="o", ls="", ms=4.5, color=gmfcs_colors[g]) for g in shown]
    axes[1].legend(handles, shown, title="GMFCS", loc="center left",
                   bbox_to_anchor=(1.0, 0.5), title_fontsize=6.5, handletextpad=0.3)
    panel_label(axes[0], "a", -0.06)
    panel_label(axes[1], "b", -0.06)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig2_umap")


# ---------------------------------------------------------------------------
# Figure 3: GMFCS composition of clusters + eta-squared by grouping
# ---------------------------------------------------------------------------
def figure3(data: Data, out: Path) -> None:
    counts = pd.read_csv(data.reports / "ae_gmfcs_association/ae_by_gmfcs_counts.csv", index_col=0)[GMFCS]
    table = pd.concat([counts.sum(axis=0).rename("All").to_frame().T, counts])
    # small groups only as part of a combined group, in the clusters and in the total
    shown = pd.concat([combine_totals(counts).rename("All").to_frame().T, combine(counts)]).astype(float)
    pct = shown.div(table.sum(axis=1), axis=0).fillna(0) * 100
    merged = sorted((c for c in shown.columns if c not in GMFCS), key=lambda c: GMFCS.index(c.split("–")[0]))
    merged_colors = dict(zip(merged, ["#7d8894", "#5a6470"]))
    eta = pd.read_csv(data.reports / "ae_gmfcs_association/eta2_by_grouping.csv")
    assoc = json.loads((data.reports / "ae_gmfcs_association/ae_gmfcs_association.json").read_text())

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL_WIDTH, FULL_WIDTH * 0.40), gridspec_kw={"width_ratios": [1.55, 1]})
    x = np.arange(len(pct))
    bottom = np.zeros(len(pct))
    for g in GMFCS + merged:
        vals = pct[g].to_numpy()
        ax.bar(x, vals, bottom=bottom, width=0.72, color=GMFCS_COLORS.get(g) or merged_colors[g], edgecolor=SURFACE, linewidth=1.0, label=g)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 6:
                ax.text(x[i], b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=5.8,
                        color=TEXT if g == "I" else "white")
        bottom += vals
    ax.set_xticks(x, [f"All\nn = {int(table.loc['All'].sum()):,}"] + [f"{c}\nn = {int(table.loc[c].sum()):,}" for c in CLUSTERS])
    for tick, cl in zip(ax.get_xticklabels()[1:], CLUSTERS):
        tick.set_fontweight("bold")
    ax.set_ylabel("Patients in cluster (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    y_grid(ax)
    ax.legend(title="GMFCS", loc="center left", bbox_to_anchor=(1.0, 0.5), reverse=True, title_fontsize=6.5,
              handlelength=1.0, handleheight=1.0)
    ax.set_title(f"GMFCS composition of each cluster   (Cramér's V = {assoc['association']['cramers_v']:.2f})", loc="left")
    panel_label(ax, "a", -0.10)

    sub = eta[eta["transform"] == "lognorm_1e4_log1p"].set_index("grouping")
    order = ["GMFCS (5 levels)", "A-E (5 clusters)", "A-E x GMFCS (25 subclusters)"]
    names = ["GMFCS\n(5 levels)", "A–E\n(5 clusters)", "A–E × GMFCS\n(25 subclusters)"]
    vals = sub.loc[order, "eta2_pc15"].to_numpy() * 100
    bars = bx.bar(np.arange(3), vals, width=0.6, color="#257de0", edgecolor=SURFACE)
    for b, v in zip(bars, vals):
        bx.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5)
    bx.set_xticks(np.arange(3), names)
    bx.set_ylabel("Variance in first 15 PCs explained (η², %)")
    bx.set_ylim(0, 50)
    y_grid(bx)
    bx.set_title("Variance explained by each grouping", loc="left")
    panel_label(bx, "b", -0.18)
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig3_ae_gmfcs")


# ---------------------------------------------------------------------------
# Figure 4: SHAP attribution (Supplementary Table 2, sheet Figure4_shap_value)
# ---------------------------------------------------------------------------
def figure4(data: Data, out: Path) -> None:
    path = data.root / "misc/CP_subcluster_onedrive/supplementary/supplementary_table2.xlsx"
    shap = pd.read_excel(path, sheet_name="Figure4_shap_value")
    shap.columns = [str(c).strip() for c in shap.columns]
    shap = shap[["Phecode", "Phecode Group", "Cluster", "Phecode Category", "Shap"]].dropna(subset=["Phecode", "Cluster"])
    shap["Phecode"] = shap["Phecode"].astype(str).str.strip()
    shap["Phecode Group"] = shap["Phecode Group"].astype(str).str.strip()
    cat_colors = {"Specific": "#00b894", "Shared": "#f47230", "Absent": "#257de0"}
    # Group order follows the published figure (clinical systems, most discriminative first).
    group_order = [
        "Musculoskeletal", "Epilepsy", "Lower Respiratory", "Developmental", "Upper Respiratory", "Language",
        "Digestive", "Visual", "Hearing", "Movement", "Infectious Diseases", "Neurological", "Cardiac", "Circulatory",
    ]
    present = list(dict.fromkeys(shap["Phecode Group"]))
    group_order = [g for g in group_order if g in present] + [g for g in present if g not in group_order]
    peak = shap.groupby("Phecode")["Shap"].max()

    # Build rows: a bold header row per group, then its Phecodes by peak SHAP (descending).
    entries: list[tuple[str, bool]] = []
    for g in group_order:
        entries.append((g, True))
        members = shap.loc[shap["Phecode Group"] == g, "Phecode"].drop_duplicates()
        for ph in sorted(members, key=lambda p: -peak[p]):
            entries.append((ph, False))
    n = len(entries)
    y = np.arange(n)[::-1].astype(float)
    data_rows = [(yy, name) for yy, (name, header) in zip(y, entries) if not header]

    fig, axes = plt.subplots(1, 5, figsize=(FULL_WIDTH, 0.098 * n + 0.75), sharey=True)
    lim = float(shap["Shap"].max()) * 1.08
    low = float(shap["Shap"].min()) * 1.12
    for ax, cl in zip(axes, CLUSTERS):
        part = shap[shap["Cluster"] == cl].set_index("Phecode")
        ys = [yy for yy, _ in data_rows]
        vals = [float(part.at[name, "Shap"]) if name in part.index else 0.0 for _, name in data_rows]
        cols = [cat_colors.get(str(part.at[name, "Phecode Category"]).strip(), NEUTRAL) if name in part.index else NEUTRAL
                for _, name in data_rows]
        ax.barh(ys, vals, height=0.72, color=cols)
        ax.axvline(0, color="#8c8c8c", linewidth=0.6)
        ax.set_xlim(low, lim)
        ax.set_ylim(-0.8, n - 0.2)
        ax.set_title(f"Cluster {cl}", color=TEXT)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.0, 0.02]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax.tick_params(axis="x", labelsize=5.6)
        for yy, (name, header) in zip(y, entries):
            if header and yy < n - 1:
                ax.axhline(yy + 0.5, color="#cfcfcf", linewidth=0.5)
    axes[0].set_yticks(y, [display_name(name) for name, _ in entries], fontsize=5.8)
    for label, (_, header) in zip(axes[0].get_yticklabels(), entries):
        if header:
            label.set_fontweight("bold")
            label.set_color(TEXT)
        else:
            label.set_color(TEXT_2)
    fig.supxlabel("Mean SHAP value (contribution to cluster assignment)", fontsize=6.5, y=0.005)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in cat_colors.values()]
    fig.legend(handles, list(cat_colors), title="Phecode category", loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.02),
               title_fontsize=6.5)
    fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.975), w_pad=0.6)
    save(fig, out, "fig4_shap")


# ---------------------------------------------------------------------------
# Figure 5: Phecode prevalence across the 25 A-E x GMFCS subclusters
# ---------------------------------------------------------------------------
def figure5(data: Data, out: Path, min_cell: int = MIN_GROUP) -> None:
    rows = pd.read_csv(data.root / "data/reference/figure5_phecode_rows.csv").sort_values("order")
    sup = pd.read_csv(data.root / "data/original_reference/cluster/cp_cluster_sup_v4.csv", low_memory=False)
    sup = sup[sup["PERSON_ID"].astype(str).str.strip() != "phe_chapter"]
    norm = lambda s: " ".join(str(s).lower().replace("*", "").split())  # noqa: E731
    lookup = {norm(c): c for c in sup.columns}
    cols = [lookup[norm(p)] for p in rows["phecode"]]
    presence = sup[cols].apply(pd.to_numeric, errors="coerce").fillna(0).gt(0)
    groups = sup["Cluster"].astype(str).str.strip() + "_" + sup["GMFCS"].astype(str).str.strip()
    order = [f"{c}_{g}" for c in CLUSTERS for g in GMFCS]
    sizes = groups.value_counts().reindex(order).fillna(0).astype(int)
    prev = presence.groupby(groups.to_numpy()).mean().reindex(order).T.to_numpy() * 100  # rows x 25
    suppressed = (sizes < min_cell).to_numpy()
    prev[:, suppressed] = np.nan
    size_table = pd.DataFrame(sizes.to_numpy().reshape(5, 5), index=CLUSTERS, columns=GMFCS)
    small_clusters, small_levels = levels_to_combine(size_table, min_cell)

    n_rows = len(rows)
    fig = plt.figure(figsize=(FULL_WIDTH, 0.092 * n_rows + 1.55))
    gs = fig.add_gridspec(4, 2, height_ratios=[0.55, 0.16, 0.16, 0.092 * n_rows], width_ratios=[1, 0.62],
                          hspace=0.06, wspace=0.02, left=0.33, right=0.995, top=0.985, bottom=0.075)
    ax_n = fig.add_subplot(gs[0, 0])
    ax_cl = fig.add_subplot(gs[1, 0], sharex=ax_n)
    ax_gm = fig.add_subplot(gs[2, 0], sharex=ax_n)
    ax = fig.add_subplot(gs[3, 0], sharex=ax_n)
    ax_lab = fig.add_subplot(gs[3, 1], sharey=ax)
    x = np.arange(25)

    # Where a group is too small to show, the size of the combined group is drawn across its columns.
    for i, cl in enumerate(CLUSTERS):
        for j, g in enumerate(GMFCS):
            if not (cl in small_clusters and g in small_levels):
                ax_n.bar(5 * i + j, size_table.loc[cl, g], width=0.8, color="#4d4d4d")
        if cl in small_clusters:
            n, k = size_table.loc[cl, small_levels].sum(), len(small_levels)
            middle = 5 * i + 5 - (k + 1) / 2
            ax_n.bar(middle, n, width=k - 0.2, color=NEUTRAL)
            ax_n.text(middle, n + 12, combined_name(small_levels), ha="center", va="bottom", fontsize=5, color=TEXT_2)
    ax_n.set_ylabel("Children", fontsize=6)
    ax_n.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_n.tick_params(axis="y", labelsize=5.5)
    y_grid(ax_n)

    for xi, label in zip(x, order):
        cl, gm = label.split("_")
        ax_cl.add_patch(Rectangle((xi - 0.5, 0), 1, 1, color=CLUSTER_COLORS[cl], linewidth=0))
        ax_gm.add_patch(Rectangle((xi - 0.5, 0), 1, 1, color=GMFCS_COLORS[gm], linewidth=0))
        ax_gm.text(xi, 0.5, gm, ha="center", va="center", fontsize=4.6, color=TEXT if gm == "I" else "white")
    for c_i, cl in enumerate(CLUSTERS):
        ax_cl.text(c_i * 5 + 2, 0.5, cl, ha="center", va="center", fontsize=6.5, fontweight="bold", color=TEXT)
    for a, label in [(ax_cl, "Cluster"), (ax_gm, "GMFCS")]:
        a.set_ylim(0, 1)
        a.set_yticks([0.5], [label], fontsize=6)
        a.tick_params(axis="both", length=0, labelbottom=False)
        for sp in a.spines.values():
            sp.set_visible(False)

    # Prevalence scale from the original manuscript figure: blue (0%) -> yellow (33%) -> red (66% and above).
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue_yellow_red",
        [(0.0, "#1f3fd6"), (0.20, "#8f93a8"), (0.33 / 0.70, "#f5e11b"), (0.50 / 0.70, "#f6921e"), (0.66 / 0.70, "#e3170a"),
         (1.0, "#e3170a")],
    )
    cmap.set_bad("white")
    img = ax.imshow(np.ma.masked_invalid(prev), aspect="auto", cmap=cmap, vmin=0, vmax=70, interpolation="nearest",
                    extent=(-0.5, 24.5, n_rows - 0.5, -0.5))
    for xi in np.flatnonzero(suppressed):
        ax.add_patch(Rectangle((xi - 0.5, -0.5), 1, n_rows, facecolor="white", edgecolor="#bdbdbd", hatch="////",
                               linewidth=0))
    for b in range(1, 5):
        ax.axvline(b * 5 - 0.5, color="white", linewidth=1.6)
    patterns = rows["pattern"].to_numpy()
    for i in range(1, n_rows):
        if patterns[i] != patterns[i - 1]:
            ax.axhline(i - 0.5, color="white", linewidth=1.6)
    ax.set_yticks(np.arange(n_rows), rows["phecode"].map(display_name), fontsize=5.2)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax_lab.axis("off")
    ax_lab.set_xlim(0, 1)
    starts = [0] + [i for i in range(1, n_rows) if patterns[i] != patterns[i - 1]]
    ends = starts[1:] + [n_rows]
    for s, e in zip(starts, ends):
        ax_lab.plot([0.03, 0.03], [s - 0.35, e - 0.65], color=TEXT_2, linewidth=0.8)
        ax_lab.text(0.07, (s + e - 1) / 2, f"P{patterns[s]}", va="center", ha="left", fontsize=5.6, fontweight="bold")
    for i, g in enumerate(rows["phecode_group"]):
        ax_lab.text(0.24, i, display_name(g), va="center", ha="left", fontsize=5.0, color=TEXT_2)

    cax = fig.add_axes([0.33, 0.035, 0.28, 0.012])
    cb = fig.colorbar(img, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("Children in subcluster with the Phecode (%)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.outline.set_visible(False)
    fig.text(0.63, 0.041, f"Hatched columns: subclusters with fewer than {min_cell} children, not shown.",
             fontsize=5.6, color=TEXT_2, va="center")
    save(fig, out, "fig5_subcluster_heatmap")


# ---------------------------------------------------------------------------
# Figure 6: explained variance across prevalence thresholds
# ---------------------------------------------------------------------------
def figure6(data: Data, out: Path) -> None:
    summary = pd.read_csv(data.reports / "ae_explained_variance_by_prevalence/ae_explained_variance_by_prevalence.csv")
    s = summary[summary["transform"] == "lognorm_1e4_log1p"].sort_values("prevalence_threshold_patients")
    matrix = data.reference_matrix()
    prevalence = matrix.sum(axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, FULL_WIDTH * 0.33))
    ax = axes[0]
    curve_thresholds = [(50, SERIES[0]), (200, SERIES[1]), (600, SERIES[2])]
    for thr, color in curve_thresholds:
        sub = matrix.loc[:, prevalence[prevalence >= thr].index]
        values = data.variance.normalize_total_log1p(sub).to_numpy()
        pca = PCA(n_components=min(values.shape[0] - 1, values.shape[1]), svd_solver="full", random_state=0).fit(values)
        cum = np.cumsum(pca.explained_variance_ratio_) * 100
        k = np.arange(1, len(cum) + 1)
        n80 = int(np.searchsorted(cum, 80) + 1)
        ax.plot(k, cum, color=color, linewidth=1.6,
                label=f"≥{thr} pts, {sub.shape[1]} features: {n80} PCs")
        ax.plot([n80], [cum[n80 - 1]], marker="o", ms=3.5, color=color, mec=SURFACE, mew=0.8)
    ax.axhline(80, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.text(298, 81.5, "80%", color=TEXT_2, fontsize=6, ha="right")
    ax.axvline(15, color=NEUTRAL, linestyle=(0, (1, 1.5)), linewidth=0.8)
    ax.text(18, 2, "15 PCs", color=TEXT_2, fontsize=5.6, va="bottom")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.09), fontsize=5.6, handlelength=1.2, borderaxespad=0.2, title="PCs needed for 80%", title_fontsize=5.8)
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative variance explained (%)")
    ax.set_title("Cumulative PCA variance", loc="left")
    y_grid(ax)
    panel_label(ax, "a", -0.2)

    thresholds = s["prevalence_threshold_patients"].to_numpy()
    xt = [f"{t}\n{n}" for t, n in zip(thresholds, s["n_features"])]
    bx = axes[1]
    for col, color, name in [
        ("pc50_cumulative_variance", SERIES[1], "First 50 PCs"),
        ("pc15_cumulative_variance", SERIES[0], "First 15 PCs"),
    ]:
        vals = s[col].to_numpy() * 100
        bx.plot(thresholds, vals, color=color, linewidth=1.6, marker="o", ms=3, mec=SURFACE, mew=0.6)
        bx.text(thresholds[-1] + 12, vals[-1], name, color=TEXT, fontsize=6, va="center")
    bx.axhline(80, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=0.8)
    bx.set_ylim(0, 100)
    bx.set_xlim(30, 740)
    bx.set_xticks(thresholds[::2], xt[::2], fontsize=5.8)
    bx.set_xlabel("Minimum patients per Phecode  /  features retained")
    bx.set_ylabel("Variance explained (%)")
    bx.set_title("Variance retained vs. prevalence filter", loc="left")
    y_grid(bx)
    panel_label(bx, "b", -0.2)

    cx = axes[2]
    for col, color, name in [
        ("ae_eta2_pc15", SERIES[0], "In first 15 PCs"),
        ("ae_eta2_pc50", SERIES[1], "In first 50 PCs"),
        ("ae_eta2_feature_space", SERIES[2], "In all Phecodes"),
    ]:
        vals = s[col].to_numpy() * 100
        cx.plot(thresholds, vals, color=color, linewidth=1.6, marker="o", ms=3, mec=SURFACE, mew=0.6)
        cx.text(thresholds[-1] + 12, vals[-1], name, color=TEXT, fontsize=6, va="center")
    cx.set_ylim(0, 50)
    cx.set_xlim(30, 760)
    cx.set_xticks(thresholds[::2], xt[::2], fontsize=5.8)
    cx.set_xlabel("Minimum patients per Phecode  /  features retained")
    cx.set_ylabel("Variance explained by A–E (η², %)")
    cx.set_title("A–E separation vs. prevalence filter", loc="left")
    y_grid(cx)
    panel_label(cx, "c", -0.2)
    fig.tight_layout(w_pad=1.6)
    save(fig, out, "fig6_explained_variance")


# ---------------------------------------------------------------------------
# Figure 7: placement accuracy
# ---------------------------------------------------------------------------
def figure7(data: Data, out: Path) -> None:
    res = pd.read_csv(data.reports / "subcluster_placement_accuracy/placement_accuracy.csv")
    conf = pd.read_csv(data.reports / "subcluster_placement_accuracy/gmfcs_confusion.csv", index_col=0)[GMFCS].loc[GMFCS]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL_WIDTH, FULL_WIDTH * 0.36), gridspec_kw={"width_ratios": [1.45, 1]})
    names = {"A-E cluster": "A–E cluster\n(5 classes)", "GMFCS level": "GMFCS level\n(5 classes)",
             "A-E x GMFCS subcluster": "A–E × GMFCS\n(25 subclusters)"}
    y = np.arange(len(res))[::-1]
    h = 0.34
    ax.barh(y + h / 2, res["accuracy"] * 100, height=h, color=SERIES[0], edgecolor=SURFACE, label="Exact (top-1)")
    ax.barh(y - h / 2, res["top2_accuracy"] * 100, height=h, color=SERIES[1], edgecolor=SURFACE, label="Within top 2")
    for yi, (a, t2, base) in zip(y, res[["accuracy", "top2_accuracy", "majority_class_baseline"]].to_numpy() * 100):
        ax.text(a + 1, yi + h / 2, f"{a:.1f}%", va="center", fontsize=6)
        ax.text(t2 + 1, yi - h / 2, f"{t2:.1f}%", va="center", fontsize=6)
        ax.plot([base, base], [yi - h - 0.06, yi + h + 0.06], color=TEXT, linewidth=1.1)
    ax.plot([], [], color=TEXT, linewidth=1.1, label="Most-common-class baseline")
    ax.set_yticks(y, [names[t] for t in res["target"]])
    ax.set_xlim(0, 108)
    ax.set_xlabel("Patients placed correctly (%, 5-fold cross-validation)")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handlelength=1.2)
    ax.set_title("Placement from diagnosis codes alone", loc="left")
    panel_label(ax, "a", -0.24)

    row, labels = (conf.where(conf >= MIN_COUNT, 0).div(conf.sum(axis=1), axis=0) * 100).round(), row_percent_labels(conf)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    bx.imshow(row.to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="equal")
    for i in range(5):
        for j in range(5):
            v = row.iat[i, j]
            bx.text(j, i, labels.iat[i, j], ha="center", va="center", fontsize=6, color="white" if v >= 50 else TEXT)
    bx.set_xticks(range(5), GMFCS)
    bx.set_yticks(range(5), GMFCS)
    bx.set_xlabel("Predicted GMFCS level")
    bx.set_ylabel("Recorded GMFCS level")
    bx.tick_params(length=0)
    for sp in bx.spines.values():
        sp.set_visible(False)
    bx.set_title("GMFCS predictions (row %)", loc="left")
    panel_label(bx, "b", -0.3)
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "fig7_placement")


# ---------------------------------------------------------------------------
# Supplementary Figure S1: vocabularies
# ---------------------------------------------------------------------------
def figure_s1(data: Data, out: Path) -> None:
    base = data.reports / "ae_explained_variance_by_vocabulary"
    vocabs = [("phecode_supplement", "Phecode"), ("icd10cm", "ICD-10-CM"), ("snomed", "SNOMED CT")]
    frames = []
    for folder, name in vocabs:
        path = base / folder / "ae_explained_variance_by_prevalence.csv"
        if path.exists():
            f = pd.read_csv(path)
            f = f[f["transform"] == "lognorm_1e4_log1p"].copy()
            f["vocabulary"] = name
            frames.append(f)
    if not frames:
        print("skip figS1 (no vocabulary outputs)")
        return
    df = pd.concat(frames)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, FULL_WIDTH * 0.31))
    metrics = [
        ("pc15_cumulative_variance", "Variance in first 15 PCs (%)", 100, (0, 60)),
        ("pcs_to_80_variance", "PCs needed for 80% variance", 1, None),
        ("ae_eta2_pc15", "A–E η² in first 15 PCs (%)", 100, (0, 50)),
    ]
    for ax, (col, label, scale, ylim), letter in zip(axes, metrics, "abc"):
        for (folder, name), color in zip(vocabs, SERIES):
            sub = df[df["vocabulary"] == name].sort_values("prevalence_threshold_patients")
            if sub.empty:
                continue
            ax.plot(sub["prevalence_threshold_patients"], sub[col] * scale, color=color, linewidth=1.6, marker="o", ms=3,
                    mec=SURFACE, mew=0.6, label=name)
        ax.set_xlabel("Minimum patients per code")
        ax.set_ylabel(label)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0)
        y_grid(ax)
        panel_label(ax, letter, -0.22)
    axes[0].legend(loc="lower right")
    fig.tight_layout(w_pad=1.6)
    save(fig, out, "figS1_vocabularies")


# ---------------------------------------------------------------------------
# Figure 8: cluster stability and resolution choice
# ---------------------------------------------------------------------------
def figure8(data: Data, out: Path) -> None:
    base = data.reports / "cluster_stability"
    sweep = pd.read_csv(base / "resolution_sweep.csv")
    jac = pd.read_csv(base / "subsample_jaccard_by_cluster.csv")
    summary = json.loads((base / "cluster_stability.json").read_text())
    ref_res = summary["pipeline"]["reference_resolution"]

    core = pd.read_csv(data.reports / "cluster_core_membership/core_membership_by_cluster.csv")
    core_meta = json.loads((data.reports / "cluster_core_membership/core_membership.json").read_text())
    fig, grid = plt.subplots(2, 2, figsize=(FULL_WIDTH, FULL_WIDTH * 0.62))
    axes = grid.ravel()
    ax = axes[0]
    colors = [SERIES[0] if np.isclose(r, ref_res) else "#b6d5f8" for r in sweep["resolution"]]
    ax.bar(np.arange(len(sweep)), sweep["n_clusters"], color=colors, width=0.7)
    for i, v in enumerate(sweep["n_clusters"]):
        ax.text(i, v + 0.3, str(int(v)), ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(np.arange(len(sweep)), [f"{r:g}" for r in sweep["resolution"]], fontsize=5.8)
    ax.set_xlabel("Leiden resolution")
    ax.set_ylabel("Clusters (full cohort)")
    ax.set_ylim(0, sweep["n_clusters"].max() + 3)
    y_grid(ax)
    ax.set_title("Clusters by resolution", loc="left")
    panel_label(ax, "a", -0.22)

    bx = axes[1]
    r = sweep["resolution"].to_numpy()
    m, sd = sweep["mean_ari_vs_full"].to_numpy(), sweep["sd_ari_vs_full"].to_numpy()
    bx.fill_between(r, m - sd, m + sd, color=SERIES[0], alpha=0.15, linewidth=0)
    bx.plot(r, m, color=SERIES[0], linewidth=1.6, marker="o", ms=3, mec=SURFACE, mew=0.6)
    bx.plot(r, sweep["ari_vs_published"], color=SERIES[1], linewidth=1.6, marker="o", ms=3, mec=SURFACE, mew=0.6)
    bx.text(r[-1] + 0.03, m[-1], "80% subsamples\nvs full cohort", fontsize=5.8, va="center", linespacing=1.05)
    bx.text(r[-1] + 0.03, sweep["ari_vs_published"].iloc[-1], "Full cohort\nvs published A–E", fontsize=5.8,
            va="center", linespacing=1.05)
    bx.axvline(ref_res, color=NEUTRAL, linestyle=(0, (1, 1.5)), linewidth=0.8)
    bx.set_xlim(0.05, r[-1] + 0.55)
    bx.set_xticks([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    bx.set_ylim(0, 1.0)
    bx.set_xlabel("Leiden resolution")
    bx.set_ylabel("Agreement (ARI)")
    y_grid(bx)
    bx.set_title("Agreement by resolution", loc="left")
    panel_label(bx, "b", -0.2)

    cx = axes[2]
    rng = np.random.default_rng(0)
    for i, cl in enumerate(CLUSTERS):
        vals = jac[cl].to_numpy()
        cx.scatter(i + rng.uniform(-0.18, 0.18, len(vals)), vals, s=4, color=CLUSTER_COLORS[cl], alpha=0.55, linewidths=0)
        cx.plot([i - 0.28, i + 0.28], [vals.mean()] * 2, color=TEXT, linewidth=1.4)
        cx.text(i, 1.02, f"{vals.mean():.2f}", ha="center", va="bottom", fontsize=5.8)
    cx.axhline(0.75, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=0.8)
    cx.axhline(0.5, color=NEUTRAL, linestyle=(0, (1, 1.5)), linewidth=0.8)
    cx.text(5.35, 0.76, "stable", fontsize=5.6, color=TEXT_2, va="bottom", ha="right")
    cx.text(5.35, 0.51, "dissolved\nbelow", fontsize=5.6, color=TEXT_2, va="bottom", ha="right", linespacing=1.0)
    cx.set_xticks(range(5), CLUSTERS)
    for tick in cx.get_xticklabels():
        tick.set_fontweight("bold")
    cx.set_xlim(-0.6, 5.4)
    cx.set_ylim(0, 1.1)
    cx.set_ylabel("Best Jaccard match in subsample")
    y_grid(cx)
    cx.set_title(f"Cluster-wise stability ({summary['n_subsamples']} subsamples)", loc="left")
    panel_label(cx, "c", -0.2)

    dx = axes[3]
    shares = core.set_index("cluster").loc[CLUSTERS, "share_core"].to_numpy() * 100
    dx.barh(np.arange(5)[::-1], shares, color=[CLUSTER_COLORS[c] for c in CLUSTERS], height=0.6)
    dx.barh(np.arange(5)[::-1], 100 - shares, left=shares, color="#e6e6e6", height=0.6)
    for yy, v, (_, row) in zip(np.arange(5)[::-1], shares, core.set_index("cluster").loc[CLUSTERS].iterrows()):
        dx.text(v - 2, yy, f"{v:.0f}%", ha="right", va="center", fontsize=6, color=TEXT)
        dx.text(101, yy, f"{int(row['n_core'])} of {int(row['n'])}", ha="left", va="center", fontsize=5.8, color=TEXT_2)
    dx.set_yticks(np.arange(5)[::-1], CLUSTERS)
    for tick in dx.get_yticklabels():
        tick.set_fontweight("bold")
    dx.set_xlim(0, 125)
    dx.set_xticks([0, 25, 50, 75, 100])
    dx.set_xlabel("Children assigned to their cluster in \u226580% of runs (%)")
    dx.grid(axis="x", color=GRID, linewidth=0.5)
    dx.set_axisbelow(True)
    dx.set_title(f"Core members ({core_meta['n_seeds']} Leiden seeds; overall {core_meta['share_core_overall']:.0%})", loc="left")
    panel_label(dx, "d", -0.2)
    fig.tight_layout(w_pad=1.6, h_pad=1.6)
    save(fig, out, "fig8_stability")


# ---------------------------------------------------------------------------
# Figure 9: prognostic information beyond GMFCS
# ---------------------------------------------------------------------------
def figure9(data: Data, out: Path) -> None:
    base = data.reports / "prognostic_value"
    auc = pd.read_csv(base / "mortality_cv_auc.csv")
    strat = pd.read_csv(base / "mortality_by_gmfcs_and_cluster.csv")
    tests = pd.read_csv(base / "nested_model_tests.csv")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL_WIDTH, FULL_WIDTH * 0.36), gridspec_kw={"width_ratios": [1, 1.5]})
    models = ["Covariates only", "GMFCS only", "A-E only", "GMFCS + A-E"]
    labels = ["Covariates\nonly", "GMFCS", "A–E", "GMFCS\n+ A–E"]
    sub = auc.set_index("model").loc[models]
    xs = np.arange(len(models))
    ax.bar(xs, sub["auc_mean"], width=0.6, color=[NEUTRAL, "#6aabf1", "#6aabf1", "#1757ac"])
    ax.errorbar(xs, sub["auc_mean"], yerr=[sub["auc_mean"] - sub["auc_p2.5"], sub["auc_p97.5"] - sub["auc_mean"]],
                fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2)
    for x, v in zip(xs, sub["auc_mean"]):
        ax.text(x, 0.415, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color="white", fontweight="bold")
    ax.axhline(0.5, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.set_xticks(xs, labels)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Mortality AUC (cross-validated)")
    y_grid(ax)
    ax.set_title("Mortality discrimination", loc="left")
    panel_label(ax, "a", -0.22)

    width = 0.15
    combined = [g for g in strat["gmfcs"].unique() if g not in GMFCS]  # small groups, shown only together
    levels = GMFCS + combined
    for j, cl in enumerate(CLUSTERS):
        part = strat[strat["cluster"] == cl].set_index("gmfcs").reindex(levels)
        bx.bar(np.arange(len(levels)) + (j - 2) * width, hide_small(part["mortality"] * 100, part["n"], MIN_COUNT), width=width, color=CLUSTER_COLORS[cl],
               edgecolor=SURFACE, linewidth=0.4, label=f"Cluster {cl}")
    bx.set_xticks(np.arange(len(levels)), GMFCS + [f"{g}\n({' and '.join(strat.loc[strat['gmfcs'] == g, 'cluster'])})" for g in combined])
    bx.set_xlim(-0.55, len(levels) - 0.45)
    bx.set_xlabel("GMFCS level")
    bx.set_ylabel("Mortality (%)")
    y_grid(bx)
    bx.legend(loc="upper left", ncol=1, handlelength=1.0, handleheight=0.9)
    reported = set(zip(strat["cluster"], strat["gmfcs"]))
    for j, cl in enumerate(CLUSTERS):
        for i, g in enumerate(GMFCS):
            if (cl, g) not in reported:
                bx.text(i + (j - 2) * width, 0.3, "\u2013", ha="center", va="bottom", fontsize=6, color=TEXT_2)
    for _, few in strat[strat["deaths"] < MIN_COUNT].iterrows():  # too few deaths to give the exact share
        x = levels.index(few["gmfcs"]) + (CLUSTERS.index(few["cluster"]) - 2) * width
        bx.text(x, 0.1, "*", ha="center", va="bottom", fontsize=7, color=CLUSTER_COLORS[few["cluster"]], fontweight="bold")
    bx.set_title("Mortality by cluster within each GMFCS level", loc="left")
    panel_label(bx, "b", -0.1)
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig9_prognostic")


# ---------------------------------------------------------------------------
# Figure 10: features per contrast, label noise, GMFCS missingness
# ---------------------------------------------------------------------------
def figure10(data: Data, out: Path) -> None:
    curves = pd.read_csv(data.reports / "contrast_feature_curves/auc_by_number_of_features.csv")
    noise = pd.read_csv(data.reports / "label_noise_robustness/noise_summary.csv")
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(FULL_WIDTH, FULL_WIDTH * 0.34))

    for name, color in [("A vs B", SERIES[0]), ("C vs D", SERIES[1]), ("E vs C+D", SERIES[2])]:
        c = curves[(curves["contrast"] == name) & (curves["k"] != "all")].copy()
        c["k"] = c["k"].astype(int)
        ax.plot(c["k"], c["auc"], color=color, linewidth=1.6, marker="o", ms=3, mec=SURFACE, mew=0.6, label=name)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 400], ["1", "2", "5", "10", "20", "50", "100", "400"])
    ax.set_xlim(0.8, 500)
    ax.legend(loc="lower right", fontsize=6, handlelength=1.2)
    ax.set_ylim(0.75, 1.0)
    ax.set_xlabel("Number of Phecodes used (most different first)")
    ax.set_ylabel("Cross-validated AUC")
    ax.set_title("Features each distinction needs", loc="left")
    y_grid(ax)
    panel_label(ax, "a", -0.24)

    ae = noise[(noise["experiment"] == "A-E label noise")]
    bx.errorbar(ae["fraction"] * 100, ae["mean"] * 100, yerr=ae["std"].fillna(0) * 100, color=SERIES[0], linewidth=1.6,
                marker="o", ms=3, capsize=2, mec=SURFACE, mew=0.6)
    place = pd.read_csv(data.reports / "subcluster_placement_accuracy/placement_accuracy.csv", index_col="target")
    baseline = place.loc["A-E cluster", "majority_class_baseline"] * 100
    bx.axhline(baseline, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=0.8)
    bx.text(98, baseline + 1.4, "most-common-class baseline", ha="right", fontsize=5.6, color=TEXT_2)
    bx.set_xlabel("Training A–E labels scrambled (%)")
    bx.set_ylabel("Accuracy on clean held-out labels (%)")
    bx.set_ylim(0, 100)
    bx.set_title("Tolerance to A–E label noise", loc="left")
    y_grid(bx)
    panel_label(bx, "b", -0.22)

    for exp, color, label in [("GMFCS noise (adjacent)", SERIES[0], "GMFCS off by one level"),
                              ("GMFCS noise (random)", SERIES[1], "GMFCS reassigned at random"),
                              ("GMFCS missing, predicted from codes", SERIES[2], "GMFCS missing, predicted from codes")]:
        d = noise[(noise["experiment"] == exp) & (noise["metric"] == "LR chi2 A-E beyond GMFCS")]
        cx.errorbar(d["fraction"] * 100, d["mean"], yerr=d["std"].fillna(0), color=color, linewidth=1.6, marker="o",
                    ms=3, capsize=2, mec=SURFACE, mew=0.6, label=label)
    cx.axhline(9.49, color=NEUTRAL, linestyle=(0, (3, 2)), linewidth=0.8)
    cx.text(2, 12, "p = 0.05", fontsize=5.6, color=TEXT_2)
    cx.set_xlabel("GMFCS levels affected (%)")
    cx.set_ylabel("Mortality information added by A–E (χ²)")
    cx.set_ylim(0, 290)  # room for the legend above the lines
    cx.legend(loc="upper left", fontsize=5.6, handlelength=1.2)
    cx.set_title("A–E value with noisy or missing GMFCS", loc="left")
    y_grid(cx)
    panel_label(cx, "c", -0.22)
    fig.tight_layout(w_pad=1.6)
    save(fig, out, "fig10_robustness")


# ---------------------------------------------------------------------------
# Figure S2: PEDSnet children not in the paper cohort
# ---------------------------------------------------------------------------
def figure_s2(data: Data, out: Path) -> None:
    base = data.reports / "pedsnet_new_children"
    with_g = pd.read_csv(base / "profile_new_with_recorded_gmfcs.csv", index_col=0).reindex(CLUSTERS)
    without_g = pd.read_csv(base / "profile_new_without_gmfcs_predicted.csv", index_col=0).reindex(CLUSTERS)
    summ = json.loads((base / "summary.json").read_text())
    for profile in (with_g, without_g):
        profile["gmfcs_iv_v_pct"] = hide_small(profile["gmfcs_iv_v_pct"], profile["n"].astype(float), MIN_GROUP)
        profile["mortality_pct"] = hide_small(profile["mortality_pct"], profile["n"].astype(float), MIN_COUNT)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, FULL_WIDTH * 0.32))
    x = np.arange(5)
    w = 0.38
    for ax, col, title, ylab in [(axes[0], "share_pct", "Cluster size", "Children (%)"),
                                 (axes[1], "gmfcs_iv_v_pct", "GMFCS IV–V", "Children in cluster (%)"),
                                 (axes[2], "mortality_pct", "Recorded mortality", "Children in cluster (%)")]:
        ax.bar(x - w / 2, with_g[col], width=w, color=[CLUSTER_COLORS[c] for c in CLUSTERS], edgecolor=SURFACE)
        ax.bar(x + w / 2, without_g[col], width=w, color=SURFACE, edgecolor=[CLUSTER_COLORS[c] for c in CLUSTERS],
               linewidth=1.3, hatch="////")
        for xi, (a, b) in enumerate(zip(with_g[col], without_g[col])):
            for xx, v in [(xi - w / 2, a), (xi + w / 2, b)]:
                if pd.notna(v):
                    ax.text(xx, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5)
                else:
                    ax.text(xx, 0.3, "*", ha="center", va="bottom", fontsize=7, color=CLUSTER_COLORS[CLUSTERS[xi]], fontweight="bold")
        ax.set_xticks(x, CLUSTERS)
        for t in ax.get_xticklabels():
            t.set_fontweight("bold")
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylab)
        y_grid(ax)
    c = summ["counts"]
    handles = [Rectangle((0, 0), 1, 1, color="#8c8c8c"), Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor="#8c8c8c", hatch="////")]
    fig.legend(handles, [f"Recorded GMFCS (n = {c['with_recorded_gmfcs']:,})",
                         f"No GMFCS recorded; GMFCS predicted from codes (n = {c['without_recorded_gmfcs']:,})"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05), fontsize=6.3)
    g = summ["gmfcs_model_out_of_sample"]
    fig.text(0.5, -0.1, f"CP children in the CCHMC PEDSnet copy who are not in the study cohort; A–E and GMFCS assigned by the released models.\n"
             f"GMFCS model on new children with a recorded level: {g['exact_accuracy']:.0%} exact, {g['within_one_level']:.0%} within one level "
             f"(baseline {g['most_common_class_baseline']:.0%}).\n* Not shown: fewer than 40 children, or fewer than 10 deaths.", ha="center", fontsize=5.6, color=TEXT_2)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "figS2_pedsnet_new_children")


# ---------------------------------------------------------------------------
# Figure S3: same child, same cluster (official crosswalk to the CCHMC PEDSnet copy)
# ---------------------------------------------------------------------------
def figure_s3(data: Data, out: Path) -> None:
    base = data.reports / "pedsnet_linkage"
    s = json.loads((base / "pedsnet_linkage_summary.json").read_text())
    conf = pd.read_csv(base / "paper_vs_model_confusion.csv", index_col=0).reindex(index=CLUSTERS, columns=CLUSTERS)
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(FULL_WIDTH, FULL_WIDTH * 0.36), gridspec_kw={"width_ratios": [0.9, 1.1, 1]})

    vals = [s["phecode_jaccard_random_median"], s["phecode_jaccard_linked_median"]]
    ax.bar([0, 1], vals, color=[NEUTRAL, SERIES[0]], width=0.6)
    for x, v in zip([0, 1], vals):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks([0, 1], ["Random\npairs", "Linked\npairs"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Diagnosis overlap (Jaccard, median)")
    ax.set_title(f"Linked {s['linked']:,} of {s['paper_children']:,} children", loc="left")
    ax.text(0.5, 0.93, f"GMFCS same: {s['gmfcs_agreement_linked']:.0%}\nwithin one level: {s['gmfcs_within_one_level_linked']:.0%}",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.8, color=TEXT_2)
    y_grid(ax)
    panel_label(ax, "a", -0.3)

    row, labels = (conf.where(conf >= MIN_COUNT, 0).div(conf.sum(axis=1), axis=0) * 100).round(), row_percent_labels(conf)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    bx.imshow(row.to_numpy(), cmap=cmap, vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            v = row.iat[i, j]
            bx.text(j, i, labels.iat[i, j], ha="center", va="center", fontsize=6.2, color="white" if v >= 50 else TEXT)
    bx.set_xticks(range(5), CLUSTERS)
    bx.set_yticks(range(5), CLUSTERS)
    bx.tick_params(length=0)
    for sp in bx.spines.values():
        sp.set_visible(False)
    bx.set_xlabel("Released model on the PEDSnet record")
    bx.set_ylabel("Published cluster")
    bx.set_title("Same child, same cluster? (row %)", loc="left")
    panel_label(bx, "b", -0.25)

    bars = [(f"Clustering PEDSnet\nagain ({s['denovo_seeds']} seeds)", s["denovo_ari_median"]), ("Released A–E model\non PEDSnet", s["model_ari_with_paper"])]
    cx.barh([1, 0], [b[1] for b in bars], color=[NEUTRAL, SERIES[0]], height=0.55)
    lo, hi = s["denovo_ari_min"], s["denovo_ari_max"]
    cx.errorbar([bars[0][1]], [1], xerr=[[bars[0][1] - lo], [hi - bars[0][1]]], color=TEXT_2, capsize=2, linewidth=0.8)
    for y, (_, v), right in zip([1, 0], bars, [hi, bars[1][1]]):
        cx.text(right + 0.02, y, f"{v:.2f}", va="center", fontsize=6.5)
    cx.set_yticks([1, 0], [b[0] for b in bars])
    cx.set_xlim(0, 1)
    cx.set_xlabel("Agreement with published clusters (ARI)")
    cx.grid(axis="x", color=GRID, linewidth=0.5)
    cx.set_axisbelow(True)
    cx.set_title(f"Exact agreement: {s['model_agreement_with_paper']:.0%}", loc="left")
    panel_label(cx, "c", -0.45)
    fig.tight_layout(w_pad=2.2)
    save(fig, out, "figS3_pedsnet_same_child")


# ---------------------------------------------------------------------------
# Figure S4: features each distinction needs, by vocabulary
# ---------------------------------------------------------------------------
def figure_s4(data: Data, out: Path) -> None:
    base = data.reports / "contrast_feature_curves_by_vocabulary"
    vocabs = [("phecode", "Phecode"), ("icd10cm", "ICD-10-CM"), ("snomed", "SNOMED CT")]
    contrasts = ["A vs B", "C vs D", "E vs C+D"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, FULL_WIDTH * 0.32), sharey=True)
    for ax, name, letter in zip(axes, contrasts, "abc"):
        for (folder, label), color in zip(vocabs, SERIES):
            path = base / folder / "auc_by_number_of_features.csv"
            if not path.exists():
                continue
            c = pd.read_csv(path)
            c = c[(c["contrast"] == name) & (c["k"] != "all")].copy()
            c["k"] = c["k"].astype(int)
            ax.plot(c["k"], c["auc"], color=color, linewidth=1.6, marker="o", ms=3, mec=SURFACE, mew=0.6, label=label)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 400], ["1", "2", "5", "10", "20", "50", "100", "400"])
        ax.set_ylim(0.7, 1.0)
        ax.set_xlabel("Codes used (most different first)")
        ax.set_title(name, loc="left")
        y_grid(ax)
        panel_label(ax, letter, -0.18 if letter == "a" else -0.08)
    axes[0].set_ylabel("Cross-validated AUC")
    axes[0].legend(loc="lower right", fontsize=6)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "figS4_vocabulary_contrasts")


def figure_s5(data: Data, out: Path) -> None:
    """Later outcomes from the early record: diagnosis count, discrimination, when clusters show."""
    rep = data.root / "outputs/reports"
    adj = pd.read_csv(rep / "prognostic_value/mortality_adjusted_for_diagnosis_count.csv")
    disc = pd.read_csv(rep / "landmark_prognosis/discrimination.csv")
    emerge = pd.read_csv(rep / "landmark_prognosis/emergence.csv")
    tests = pd.read_csv(rep / "landmark_prognosis/tests.csv").set_index("analysis")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.15, 1.15]})

    ax = axes[0]
    early = tests.loc["Primary: 2-year landmark"]
    points = [("Whole record", adj["or_E_vs_A"][0], adj["or_ci_low"][0], adj["or_ci_high"][0]),
              ("+ diagnosis\ncount", adj["or_E_vs_A"][1], adj["or_ci_low"][1], adj["or_ci_high"][1]),
              ("First 2 years\n+ count", early["hr_E_vs_A"], early["hr_low"], early["hr_high"])]
    for i, (_, mid, low, high) in enumerate(points):
        ax.plot([i, i], [low, high], color=TEXT, linewidth=1.2)
        ax.plot(i, mid, "o", color=CLUSTER_COLORS["E"], ms=7, mec=TEXT, mew=0.6)
    ax.axhline(1, color="#8c8c8c", linewidth=0.9, linestyle=(0, (4, 3)))
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.minorticks_off()
    ax.set_ylim(0.4, 11)
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(3), [p[0] for p in points], fontsize=6)
    ax.set_ylabel("Death, cluster E vs A\n(odds or hazard ratio)")
    ax.set_title("Effect of diagnosis count", loc="left")

    ax = axes[1]
    names = ["Age and sex", "+ GMFCS", "+ GMFCS\n+ count", "+ GMFCS\n+ A\u2013E", "+ GMFCS\n+ count + A\u2013E"]
    spots = np.arange(len(disc))[::-1]
    ax.hlines(spots, disc["low"], disc["high"], color=TEXT, linewidth=1.2)
    ax.plot(disc["c_index"], spots, "o", color=SERIES[0], ms=6, mec=TEXT, mew=0.6)
    for spot, value, high in zip(spots, disc["c_index"], disc["high"]):
        ax.text(high + 0.012, spot, f"{value:.2f}", va="center", fontsize=6)
    ax.axvline(0.5, color="#8c8c8c", linewidth=0.9, linestyle=(0, (4, 3)))
    ax.set_yticks(spots, names, fontsize=6)
    ax.set_xlim(0.42, 0.98)
    ax.set_xlabel("C-index for later death")
    ax.set_title("From the first 2 years", loc="left")

    ax = axes[2]
    ax.plot(emerge["years"], 100 * emerge["agreement"], color=TEXT, linewidth=1.8, marker="o", ms=4, label="All children")
    for c in "ABCDE":
        ax.plot(emerge["years"], 100 * emerge[f"recall_{c}"], color=CLUSTER_COLORS[c], linewidth=1.1, label=c)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Years of records used")
    ax.set_ylabel("In final cluster (%)")
    ax.set_title("When the cluster shows", loc="left")
    ax.legend(fontsize=5.5, ncol=2, loc="lower right")
    y_grid(ax)
    for ax, letter in zip(axes, "abc"):
        panel_label(ax, letter, -0.3)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "figS5_early_record")


FIGURES = {
    "fig1": figure1,
    "fig2": figure2,
    "fig3": figure3,
    "fig4": figure4,
    "fig5": figure5,
    "fig6": figure6,
    "fig7": figure7,
    "fig8": figure8,
    "fig9": figure9,
    "fig10": figure10,
    "figS1": figure_s1,
    "figS2": figure_s2,
    "figS3": figure_s3,
    "figS4": figure_s4,
    "figS5": figure_s5,
}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=root / "outputs/figures", type=Path)
    parser.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    data = Data(root)
    skipped = []
    for key in args.only:
        try:
            FIGURES[key](data, args.out)
        except FileNotFoundError as error:
            skipped.append(key)
            print(f"SKIPPED {key}: missing {error.filename}")
    if skipped:
        raise SystemExit(f"Not drawn: {', '.join(skipped)}. Files already in {args.out} for these may be out of date.")


if __name__ == "__main__":
    main()
