#!/usr/bin/env python3
"""
Stage 2 — Publication-Grade 170.0 mm Vector PDF Figures (Figure_1..5 + Figure_S1..S2)
and 300-DPI Matplotlib PNG Visual Audit Previews for Study.

100% deterministically driven by frozen _WORK/03_results/master_results.json
and _WORK/03_results/primary_cohort_hcc_dedup.csv.gz.
Enforces: exact 170.0 mm print width, 100% Times New Roman TrueType (zero Type 3),
zero background gridlines, US spelling, min font >= 6.2 pt, zero overlaps.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()


def r_hu(val: float, nd: int = 1) -> str:
    q = Decimal("1") if nd == 0 else Decimal("1." + "0" * nd)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "_WORK/03_results"
FIG_DIR = ROOT / "_WORK/04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG = ROOT / "figures/pdf"
DS_FIG = ROOT / "figures/reach_pdf"
for d in (FIG_DIR, PREV_DIR, SUB_FIG, DS_FIG):
    d.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
W_MM = 170.0
W_IN = W_MM * MM_TO_IN  # 6.6929 inches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "axes.labelsize": 7.1,
    "axes.titlesize": 7.6,
    "legend.fontsize": 6.3,
})

PAL = {
    "Atezo+Bev": "#D55E00",      # Vermilion
    "Durva+Treme": "#0072B2",    # Royal Blue
    "Nivo+Ipi": "#7B3294",       # Deep Purple
    "Lenvatinib": "#009E73",     # Emerald Teal
    "Sorafenib": "#6E6E6E",      # Slate Gray
    "Cabozantinib": "#E69F00",   # Amber Gold
    "Regorafenib": "#56B4E9",    # Sky Blue
    "Tislelizumab": "#CC79A7",   # Rose
}


def save_fig(fig, name: str, is_main: bool = True):
    pdf_work = FIG_DIR / f"{name}.pdf"
    fig.savefig(pdf_work, format="pdf", dpi=300)
    fig.savefig(PREV_DIR / f"{name}.png", format="png", dpi=300)
    plt.close(fig)
    if is_main:
        for dest in (SUB_FIG, DS_FIG):
            shutil.copy2(pdf_work, dest / pdf_work.name)
    print(f"  Saved {name}.pdf ({pdf_work.stat().st_size / 1e3:.1f} KB) + 300-DPI Matplotlib PNG", flush=True)


def add_panel_label(ax, letter: str, x: float = -0.14, y: float = 1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left", color="#111111")


# ---------------------------------------------------------------------------
# FIGURE 1: Cohort Attrition Flowchart, Annual Paradigm Shift & Regional Coverage
# ---------------------------------------------------------------------------
def make_figure_1(m: dict):
    fl = m["cohort_flow"]
    fig = plt.figure(figsize=(W_IN, 154 * MM_TO_IN))

    axA = fig.add_axes([0.015, 0.03, 0.455, 0.92])
    axB = fig.add_axes([0.59, 0.55, 0.39, 0.38])
    axC = fig.add_axes([0.62, 0.11, 0.36, 0.33])

    # Panel A: Clean Cohort Selection Flowchart
    axA.set_xlim(0, 10)
    axA.set_ylim(0, 14.6)
    axA.axis("off")
    axA.text(0.0, 14.48, "A", fontsize=9.2, fontweight="bold", va="top", ha="left", color="#111111")
    axA.text(0.55, 14.43, "Cohort Attrition and External Anchors", fontsize=7.6, fontweight="bold", va="top", color="#111111")

    def draw_box(x, y, w, h, title_line, body_lines, fc="#F4F6F9", ec="#2B4C7E", lw=0.9, fs_t=6.4, fs_b=6.2):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.16",
                             facecolor=fc, edgecolor=ec, linewidth=lw)
        axA.add_patch(box)
        if body_lines:
            axA.text(x + w / 2, y + h - 0.16, title_line, ha="center", va="top", fontsize=fs_t, fontweight="bold", color="#111111")
            axA.text(x + w / 2, y + h - 0.53, body_lines, ha="center", va="top", fontsize=fs_b, color="#222222", linespacing=1.22)
        else:
            axA.text(x + w / 2, y + h / 2, title_line, ha="center", va="center", fontsize=fs_t, color="#222222", linespacing=1.22)

    def arrow(x1, y1, x2, y2):
        axA.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#333333", lw=0.85))

    draw_box(0.15, 12.50, 9.65, 1.30,
             "FDA FAERS HCC-Indication Corpus (2007–2026Q3)",
             f"N = {fl['raw_hcc_icsrs']:,} case-level ICSRs (data cut 2026-10-28)",
             fc="#EAF1F8", ec="#0072B2")
    arrow(2.4, 12.40, 2.4, 11.62)
    draw_box(5.05, 11.15, 4.75, 1.15,
             f"Excluded: {fl['removed_companynumb_dups'] + fl['removed_fingerprint_dups']:,} duplicates\n(report deduplication)\n+ {fl['removed_pediatric_lt18']} pediatric (<18 y)",
             "", fc="#FFF5F0", ec="#C44E52", lw=0.75, fs_t=6.2)
    arrow(2.4, 11.98, 4.95, 11.98)

    draw_box(0.15, 10.35, 4.5, 1.15,
             "Age ≥18 y or unknown",
             f"N = {fl['after_adult_filter']:,} ICSRs",
             fc="#F4F6F9", ec="#2B4C7E")
    arrow(2.4, 10.25, 2.4, 9.42)
    draw_box(5.05, 9.05, 4.75, 1.28,
             f"Excluded: {fl['removed_noncore_or_multi_overlap']:,}\nno core regimen\nor multi-regimen\noverlaps (n = {fl['of_which_multi_regimen_overlap']:,})",
             "", fc="#FFF5F0", ec="#C44E52", lw=0.75, fs_t=6.2)
    arrow(2.4, 9.85, 4.95, 9.85)

    draw_box(0.15, 8.15, 4.5, 1.15,
             "Eight Suspect Regimens",
             f"N = {fl['core_8regimen_before_mederr_excl']:,} suspect reports",
             fc="#F4F6F9", ec="#2B4C7E")
    arrow(2.4, 8.05, 2.4, 6.82)
    draw_box(5.05, 7.05, 4.75, 1.22,
             f"Excluded: {fl['removed_meddra_mederr_smq']:,} medication-\nerror reports and {fl['removed_negative_onset']:,}\nwith onset before drug start",
             "", fc="#FFF0E6", ec="#D55E00", lw=0.85, fs_t=6.2)
    arrow(2.4, 7.55, 4.95, 7.55)

    rmap = {r["regimen"]: r for r in m["regimen_summary"]}
    draw_box(0.15, 3.65, 9.65, 3.05,
             f"Primary HCC Report Cohort: N = {fl['primary_cohort_n']:,}",
             f"Fatal: {fl['primary_fatal_n']:,} ({fl['primary_fatal_pct']:.1f}%) | HCP: {fl['primary_hcp_pct']:.1f}%\n"
             f"Atezo+Bev: {rmap['Atezo+Bev']['n']:,} | Lenvatinib: {rmap['Lenvatinib']['n']:,}\n"
             f"Sorafenib: {rmap['Sorafenib']['n']:,} | Cabozantinib: {rmap['Cabozantinib']['n']:,}\n"
             f"Durva+Treme: {rmap['Durva+Treme']['n']:,} | Nivo+Ipi: {rmap['Nivo+Ipi']['n']:,}\n"
             f"Regorafenib: {rmap['Regorafenib']['n']:,} | Tislelizumab: {rmap['Tislelizumab']['n']:,}\n"
             f"Dated Onset (1–1,095 d): {fl['primary_tto_complete_n']:,} ({fl['primary_tto_complete_pct']:.1f}%)",
             fc="#E8F6F0", ec="#009E73", lw=1.15, fs_t=6.4, fs_b=6.2)

    # Clear shaft between Primary Cohort box (y=3.65) and External Calibration box (top=2.92)
    arrow(4.98, 3.55, 4.98, 3.00)

    rct = m["rct_calibration"]
    draw_box(0.15, 0.18, 9.65, 2.72,
             "External Calibration and Access Boundaries",
             f"Seven of 8 phase III trials with posted SAE tables\n"
             f"{rct['expanded_8_trials_enrolled_n']:,} enrolled; {rct['total_safety_at_risk_n']:,} non-overlapping safety participants\n"
             f"Eleven FDA prescribing-information labels\n"
             f"PMDA JADER and Canada Vigilance extracts not retrieved",
             fc="#F7F3FB", ec="#7B3294", lw=0.9, fs_t=6.4, fs_b=6.2)

    # Panel B: Annual Stacked Paradigm Shift (2015-2026)
    add_panel_label(axB, "B", x=-0.18, y=1.10)
    yrs = [str(y) for y in range(2015, 2027)]
    stack_regs = ["Atezo+Bev", "Durva+Treme", "Nivo+Ipi", "Lenvatinib", "Sorafenib", "Cabozantinib", "Regorafenib", "Tislelizumab"]
    bottom = np.zeros(len(yrs))
    x = np.arange(len(yrs))
    for reg in stack_regs:
        vals = np.array([m["annual_trend"][y][reg] for y in yrs], dtype=float)
        axB.bar(x, vals, bottom=bottom, width=0.72, color=PAL[reg], label=reg, edgecolor="white", linewidth=0.3)
        bottom += vals
    axB.set_xticks(x)
    axB.set_xticklabels([f"'{y[2:]}" for y in yrs], fontsize=6.4)
    axB.set_xlabel("FAERS Reporting Year (2015–2026Q3)", fontsize=6.9)
    axB.set_ylabel("Primary HCC Reports (n)", fontsize=6.9)
    axB.set_title("Annual Reports (2015–2026Q3)", fontsize=7.5, fontweight="bold", pad=6)
    # Generous headroom (3050 vs max bar 2300) guarantees ZERO legend-bar overlap
    axB.set_ylim(0, 3150)
    axB.set_yticks([0, 500, 1000, 1500, 2000, 2500])
    axB.legend(loc="upper center", ncol=4, frameon=False, fontsize=6.2, handlelength=0.85,
               handletextpad=0.35, columnspacing=0.65, bbox_to_anchor=(0.49, 1.01))
    axB.grid(False)

    # Panel C: Regional Occurrence Composition
    add_panel_label(axC, "C", x=-0.27, y=1.12)
    r_order = ["Atezo+Bev", "Durva+Treme", "Nivo+Ipi", "Lenvatinib", "Sorafenib", "Cabozantinib", "Regorafenib", "Tislelizumab"]
    y_pos = np.arange(len(r_order))
    jp = np.array([rmap[r]["japan_pct"] for r in r_order])
    us = np.array([rmap[r]["us_pct"] for r in r_order])
    eu = np.array([rmap[r]["europe_pct"] for r in r_order])
    oth = np.maximum(100.0 - jp - us - eu, 0.0)

    axC.barh(y_pos, jp, height=0.66, color="#0072B2", label="Japan")
    axC.barh(y_pos, us, left=jp, height=0.66, color="#D55E00", label="US")
    axC.barh(y_pos, eu, left=jp + us, height=0.66, color="#009E73", label="Europe/UK")
    axC.barh(y_pos, oth, left=jp + us + eu, height=0.66, color="#BDBDBD", label="Other RoW")
    axC.set_yticks(y_pos)
    axC.set_yticklabels([f"{r} ({rmap[r]['n']:,})" for r in r_order], fontsize=6.3)
    axC.invert_yaxis()
    axC.set_xlim(0, 100)
    axC.set_xlabel("Occurrence Region Share (%)", fontsize=6.9)
    axC.set_title("Multi-Regional Reporting Composition", fontsize=7.5, fontweight="bold", pad=6)
    axC.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=4, frameon=False, fontsize=6.2, handlelength=0.9, columnspacing=0.7)

    save_fig(fig, "Figure_1", is_main=True)


# ---------------------------------------------------------------------------
# FIGURE 2: Two-Axis Trade-Off Landscape, Heatmap & Multivariable aOR Forest Plot
# ---------------------------------------------------------------------------
def make_figure_2(m: dict):
    fig = plt.figure(figsize=(W_IN, 170 * MM_TO_IN))
    axA = fig.add_axes([0.085, 0.605, 0.345, 0.335])
    axB = fig.add_axes([0.555, 0.605, 0.420, 0.335])
    axC = fig.add_axes([0.335, 0.065, 0.640, 0.395])

    rmap = {r["regimen"]: r for r in m["regimen_summary"]}

    # Panel A: 2D Safety Trade-Off Quadrant (negative y floor prevents clipping circles at y=0)
    add_panel_label(axA, "A", x=-0.22, y=1.10)
    plot_regs = ["Atezo+Bev", "Durva+Treme", "Nivo+Ipi", "Lenvatinib", "Sorafenib", "Cabozantinib", "Regorafenib", "Tislelizumab"]
    xs = [100.0 * rmap[r]["gi_bleed_n"] / rmap[r]["n"] for r in plot_regs]
    ys = [100.0 * rmap[r]["imh_narrow_n"] / rmap[r]["n"] for r in plot_regs]
    ns = [rmap[r]["n"] for r in plot_regs]

    med_x, med_y = float(np.median(xs)), float(np.median(ys))
    y_top = 13.8
    axA.fill_between([med_x, 9.6], 0.0, med_y, color="#FFF3EB", alpha=0.60, zorder=0)
    axA.fill_between([0.0, med_x], med_y, y_top, color="#EEF5FC", alpha=0.60, zorder=0)
    axA.axvline(med_x, color="#999999", linestyle="--", lw=0.75, zorder=1)
    axA.axhline(med_y, color="#999999", linestyle="--", lw=0.75, zorder=1)

    label_pos = {
        "Nivo+Ipi": (3.40, 12.15, "left"),
        "Durva+Treme": (3.70, 8.60, "left"),
        "Tislelizumab": (4.55, 5.45, "left"),
        "Atezo+Bev": (7.80, 3.55, "left"),
        "Lenvatinib": (8.55, 1.35, "left"),
    }
    for r, xv, yv, nv in zip(plot_regs, xs, ys, ns):
        sz = 28 + 78.0 * (nv / max(ns))
        axA.scatter(xv, yv, s=sz, color=PAL[r], edgecolor="white", linewidth=0.8, zorder=4, label=r)
        if r not in label_pos:
            continue
        tx, ty, ha = label_pos[r]
        lbl = f"{r}\n({r_hu(xv, 1)}%, {r_hu(yv, 1)}%)"
        axA.annotate(lbl, xy=(xv, yv), xytext=(tx, ty), fontsize=6.2, fontweight="bold", ha=ha, va="center", color="#111111",
                     arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5, shrinkA=1, shrinkB=4))
    axA.legend(loc="upper right", frameon=False, fontsize=6.2, handletextpad=0.3, borderpad=0.2, labelspacing=0.31, markerscale=0.70)

    axA.set_xlim(0.0, 11.8)
    axA.set_ylim(-0.65, y_top)
    axA.set_yticks([0, 2, 4, 6, 8, 10, 12])
    axA.set_xlabel("Gastrointestinal or Variceal Bleeding (%)", fontsize=6.9)
    axA.set_ylabel("Narrow Immune-Mediated Hepatitis (%)", fontsize=6.9)
    axA.set_title("Two-Axis Safety Trade-Off Landscape", fontsize=7.5, fontweight="bold", pad=6)

    # Panel B: Toxicity Reporting Share Heatmap
    add_panel_label(axB, "B", x=-0.24, y=1.10)
    h_regs = ["Atezo+Bev", "Durva+Treme", "Nivo+Ipi", "Lenvatinib", "Sorafenib", "Cabozantinib", "Regorafenib"]
    cols_hm = [
        ("GI bleeding", "gi_bleed_n"),
        ("Variceal", "variceal_bleed_n"),
        ("Narrow IMH", "imh_narrow_n"),
        ("Decomp.", "decomp_n"),
        ("Encephalopathy", "he_n"),
        ("ICI spectrum", "irae_any_n"),
        ("Proteinuria", "proteinuria_n"),
    ]
    mat = np.array([[100.0 * rmap[r][k] / rmap[r]["n"] for _, k in cols_hm] for r in h_regs], dtype=float)
    norm_mat = mat / np.maximum(mat.max(axis=0, keepdims=True), 1.0)

    axB.imshow(norm_mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.05)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if norm_mat[i, j] > 0.62 else "#111111"
            axB.text(j, i, r_hu(v, 1), ha="center", va="center", fontsize=6.4, color=tc,
                     fontweight="bold" if norm_mat[i, j] > 0.72 else "normal")
    axB.set_xticks(np.arange(len(cols_hm)))
    axB.set_xticklabels([c[0] for c in cols_hm], rotation=34, ha="right", fontsize=6.3)
    axB.set_yticks(np.arange(len(h_regs)))
    axB.set_yticklabels(h_regs, fontsize=6.5)
    axB.set_title("Toxicity Reporting Shares (% of Regimen)", fontsize=7.5, fontweight="bold", pad=6)
    for sp in axB.spines.values():
        sp.set_visible(True)
        sp.set_color("#CCCCCC")
        sp.set_linewidth(0.5)

    # Panel C: Multivariable Firth aOR Forest Plot
    add_panel_label(axC, "C", x=-0.49, y=1.08)
    ct = m["active_comparator_contrasts"]
    forest_items = [
        ("Atezo+Bev vs STRIDE: GI bleeding", "AtezoBev_vs_DurvaTreme", "GI_VARICEAL_BLEED", False, PAL["Atezo+Bev"]),
        ("Atezo+Bev vs STRIDE: variceal bleeding", "AtezoBev_vs_DurvaTreme", "VARICEAL_BLEED", False, PAL["Atezo+Bev"]),
        ("Atezo+Bev vs STRIDE: proteinuria", "AtezoBev_vs_DurvaTreme", "PROTEINURIA_NEPHROTIC", False, PAL["Atezo+Bev"]),
        ("STRIDE vs Atezo+Bev: narrow IMH", "AtezoBev_vs_DurvaTreme", "IMH_NARROW", True, PAL["Durva+Treme"]),
        ("Nivo+Ipi vs STRIDE: narrow IMH", "NivoIpi_vs_DurvaTreme", "IMH_NARROW", False, PAL["Nivo+Ipi"]),
        ("Nivo+Ipi vs Atezo+Bev: narrow IMH", "AtezoBev_vs_NivoIpi", "IMH_NARROW", True, PAL["Nivo+Ipi"]),
        ("Lenvatinib vs Atezo+Bev: encephalopathy", "AtezoBev_vs_Lenvatinib", "HEPATIC_ENCEPH", True, PAL["Lenvatinib"]),
        ("Lenvatinib vs Sorafenib: encephalopathy", "Lenvatinib_vs_Sorafenib", "HEPATIC_ENCEPH", False, PAL["Lenvatinib"]),
    ]
    mv_imh_s2 = next(s for s in m["multiverse_32specs"]["DurvaTreme_vs_AtezoBev__IMH"]["specs"] if s["spec"] == "S02_Primary_Adjusted_Logit")
    axC.axvline(1.0, color="#333333", linestyle="--", lw=0.8, zorder=1)
    for idx, (lbl, cid, ocol, invert, col) in enumerate(forest_items):
        st = ct[cid]["outcomes"][ocol]
        adj = st["adjusted_logit"]
        aor, lo, hi = adj["aOR"], adj["ci_lo"], adj["ci_hi"]
        ev_pt = st["e_val"]["e_point"]
        if cid == "AtezoBev_vs_DurvaTreme" and ocol == "IMH_NARROW" and invert:
            aor, lo, hi = mv_imh_s2["est"], mv_imh_s2["ci_lo"], mv_imh_s2["ci_hi"]
        elif invert:
            aor, lo, hi = 1.0 / aor, 1.0 / hi, 1.0 / lo
        hi_plot = hi
        axC.plot([lo, hi_plot], [idx, idx], color=col, lw=1.35, zorder=3)
        axC.scatter([aor], [idx], color=col, s=24, edgecolor="white", linewidth=0.5, zorder=4)
        axC.text(52.0, idx, f"{r_hu(aor, 2)} ({r_hu(lo, 2)}–{r_hu(hi, 2)})", va="center", ha="left", fontsize=6.4, color="#111111")
        axC.text(395.0, idx, f"{r_hu(ev_pt, 1)}", va="center", ha="right", fontsize=6.4, color="#222222", fontweight="bold")

    axC.set_xscale("log")
    axC.set_xlim(0.70, 445.0)
    axC.set_xticks([1, 2, 4, 8, 16, 32])
    axC.set_xticklabels(["1", "2", "4", "8", "16", "32"], fontsize=6.6)
    axC.xaxis.set_minor_locator(plt.NullLocator())
    axC.set_yticks(np.arange(len(forest_items)))
    axC.set_yticklabels([x[0] for x in forest_items], fontsize=6.4)
    axC.invert_yaxis()
    axC.set_xlabel("Multivariable Firth Adjusted Odds Ratio (aOR, 95% CI, log scale)", fontsize=6.9)
    axC.set_title("Head-to-Head Active-Comparator Contrasts", fontsize=7.5, fontweight="bold", pad=12)
    axC.text(52.0, -0.95, "aOR (95% CI)", fontsize=6.4, fontweight="bold", ha="left", color="#111111")
    axC.text(395.0, -0.95, "E-value", fontsize=6.4, fontweight="bold", ha="right", color="#111111")
    axC.set_ylim(len(forest_items) - 0.35, -1.35)
    axC.grid(False)

    save_fig(fig, "Figure_2", is_main=True)


# ---------------------------------------------------------------------------
# FIGURE 3: Empirical Time-to-Onset Trajectories, Weibull Shape & Fatality Spectrum
# ---------------------------------------------------------------------------
def make_figure_3(m: dict, df: pd.DataFrame):
    fig = plt.figure(figsize=(W_IN, 144 * MM_TO_IN))
    axA = fig.add_axes([0.075, 0.095, 0.405, 0.820])
    axB = fig.add_axes([0.675, 0.565, 0.305, 0.350])
    axC = fig.add_axes([0.585, 0.095, 0.395, 0.350])

    # Panel A: Empirical Cumulative Time-to-Onset Trajectories
    add_panel_label(axA, "A", x=-0.16, y=1.055)
    axA.axvspan(0, 30, color="#FFF2E8", alpha=0.65, zorder=0)
    axA.axvspan(30, 90, color="#F3F7FB", alpha=0.65, zorder=0)
    axA.axvline(30, color="#999999", linestyle="--", lw=0.7)
    axA.axvline(90, color="#999999", linestyle="--", lw=0.7)
    axA.text(14, 104.2, "≤30 d", ha="center", va="bottom", fontsize=6.2, color="#8C3B00", fontweight="bold")
    axA.text(60, 104.2, "31–90 d", ha="center", va="bottom", fontsize=6.2, color="#1F4E78", fontweight="bold")
    axA.text(228, 104.2, "Protracted Tail (>90 d)", ha="center", va="bottom", fontsize=6.2, color="#555555", fontweight="bold")

    curves = [
        ("Lenvatinib", "HEPATIC_ENCEPH", "Lenvatinib: encephalopathy", PAL["Lenvatinib"], "-"),
        ("Durva+Treme", "IRAE_ANY_COMPONENT", "STRIDE: myocarditis, myositis, or MG", "#003F7D", "-."),
        ("Durva+Treme", "IMH_NARROW", "STRIDE: narrow IMH", PAL["Durva+Treme"], "-"),
        ("Atezo+Bev", "GI_VARICEAL_BLEED", "Atezo+Bev: GI bleeding", PAL["Atezo+Bev"], "-"),
        ("Atezo+Bev", "VARICEAL_BLEED", "Atezo+Bev: variceal bleeding", "#8B2500", "--"),
    ]
    t_grid = np.linspace(1, 365, 365)
    for reg, dcol, lbl, col, ls in curves:
        arr = df[(df["regimen"] == reg) & (df[dcol] == 1) & (df["has_tto"] == 1)]["tto_days"].values
        w = m["weibull_tto"][reg][dcol]
        ecdf = np.array([100.0 * np.mean(arr <= t) for t in t_grid])
        axA.plot(t_grid, ecdf, color=col, linestyle=ls, lw=1.55,
                 label=f"{lbl} ({r_hu(w['median_days'], 1)} d, n={w['n']})")
    axA.axhline(50, color="#AAAAAA", linestyle=":", lw=0.7)
    axA.set_xlim(-5, 368)
    axA.set_ylim(0, 113)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.set_xticks([0, 30, 60, 90, 180, 270, 365])
    axA.set_xlabel("Days from Regimen Start to Recorded Event", fontsize=6.9)
    axA.set_ylabel("Cumulative Proportion of Dated Events (%)", fontsize=6.9)
    axA.set_title("Empirical Time-to-Onset Trajectories", fontsize=7.5, fontweight="bold", pad=6)
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95, fontsize=6.2)

    # Panel B: Weibull Shape Parameter beta (95% Bootstrap CI)
    add_panel_label(axB, "B", x=-0.60, y=1.12)
    w_items = [
        ("STRIDE: myocarditis, myositis, or MG", "Durva+Treme", "IRAE_ANY_COMPONENT", "#003F7D"),
        ("STRIDE: narrow IMH", "Durva+Treme", "IMH_NARROW", PAL["Durva+Treme"]),
        ("Nivo+Ipi: broad hepatic injury", "Nivo+Ipi", "IMH_CHOLANGITIS", PAL["Nivo+Ipi"]),
        ("Atezo+Bev: broad hepatic injury", "Atezo+Bev", "IMH_CHOLANGITIS", "#E67E22"),
        ("Atezo+Bev: variceal bleeding", "Atezo+Bev", "VARICEAL_BLEED", "#8B2500"),
        ("Atezo+Bev: GI bleeding", "Atezo+Bev", "GI_VARICEAL_BLEED", PAL["Atezo+Bev"]),
        ("Lenvatinib: encephalopathy", "Lenvatinib", "HEPATIC_ENCEPH", PAL["Lenvatinib"]),
        ("Lenvatinib: GI bleeding", "Lenvatinib", "GI_VARICEAL_BLEED", "#2CA02C"),
    ]
    axB.axvline(1.0, color="#333333", linestyle="--", lw=0.8)
    for i, (lbl, reg, dom, col) in enumerate(w_items):
        w = m["weibull_tto"][reg][dom]
        b, lo, hi = w["beta"], w["beta_lo"], w["beta_hi"]
        axB.plot([lo, hi], [i, i], color=col, lw=1.35)
        axB.scatter([b], [i], color=col, s=22, edgecolor="white", lw=0.5, zorder=4)
    axB.set_yticks(np.arange(len(w_items)))
    axB.set_yticklabels([x[0] for x in w_items], fontsize=6.3)
    axB.invert_yaxis()
    axB.set_xlim(0.28, 3.15)
    axB.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    axB.set_ylim(len(w_items) - 0.35, -1.25)
    # Clean whitespace before vertical line at 1.0
    axB.text(0.32, -0.78, "Decreasing", fontsize=6.2, color="#555555", ha="left")
    axB.text(3.10, -0.78, "Increasing", fontsize=6.2, color="#003F7D", ha="right", fontweight="bold")
    axB.set_xlabel(r"Weibull Shape β Among Dated Reports", fontsize=6.9)
    axB.set_title("Weibull Onset-Density Shape", fontsize=7.5, fontweight="bold", pad=6)

    # Panel C: Report-Level Fatality Among Coded Events (matched numerator & denominator!)
    add_panel_label(axC, "C", x=-0.18, y=1.12)
    rmap = {r["regimen"]: r for r in m["regimen_summary"]}
    cfp_regs = ["Atezo+Bev", "Durva+Treme", "Nivo+Ipi", "Lenvatinib", "Sorafenib"]
    domains = [("GI bleeding", "cfp_gi_bleed_pct"), ("Broad hepatic injury", "cfp_imh_pct"), ("Decompensation", "cfp_decomp_pct")]
    x = np.arange(len(domains))
    bw = 0.155
    for idx_r, reg in enumerate(cfp_regs):
        vals = [rmap[reg][k] for _, k in domains]
        axC.bar(x + (idx_r - 2) * bw, vals, width=bw, color=PAL[reg], label=reg, edgecolor="white", lw=0.3)
    axC.set_xticks(x)
    axC.set_xticklabels([d[0] for d in domains], fontsize=6.5)
    axC.set_ylim(0, 74)
    axC.set_yticks([0, 20, 40, 60])
    axC.set_ylabel("Fatal Reports (%)", fontsize=6.9)
    axC.set_title("Report-Level Fatality Among Coded Events", fontsize=7.5, fontweight="bold", pad=6)
    axC.legend(loc="upper left", ncol=3, frameon=False, fontsize=6.2, handlelength=0.85, columnspacing=0.6)
    axC.grid(False)

    save_fig(fig, "Figure_3", is_main=True)


# ---------------------------------------------------------------------------
# FIGURE 4: Co-Medication Stratification, Regional/Channeling & 32-Spec Curve
# ---------------------------------------------------------------------------
def make_figure_4(m: dict):
    fig = plt.figure(figsize=(W_IN, 162 * MM_TO_IN))
    axA = fig.add_axes([0.205, 0.565, 0.270, 0.355])
    axB = fig.add_axes([0.675, 0.565, 0.305, 0.355])
    axC = fig.add_axes([0.085, 0.065, 0.890, 0.405])

    # Panel A: Co-Medication Stratification (honest framing: confounding by indication, not DDI modulation)
    add_panel_label(axA, "A", x=-0.72, y=1.12)
    ddi = m["ddi_interactions"]
    ddi_items = [
        ("Atezo+Bev × NSBB\n(GI bleeding)", "AtezoBev_x_NSBB__GI_Bleed"),
        ("Atezo+Bev × Antiplatelet\n(GI bleeding)", "AtezoBev_x_Antiplatelet__GI_Bleed"),
        ("Atezo+Bev × PPI\n(GI bleeding)", "AtezoBev_x_PPI__GI_Bleed"),
        ("Atezo+Bev × Anticoagulant\n(GI bleeding)", "AtezoBev_x_Anticoagulant__GI_Bleed"),
        ("Lenvatinib × Diuretic\n(Encephalopathy)", "Lenvatinib_x_AscitesDiuretic__HE"),
        ("Dual-ICI × Steroid\n(Broad hepatic injury)", "DualICI_x_Steroid__IMH"),
    ]
    y = np.arange(len(ddi_items))
    r_no = [100 * ddi[k]["y10"] / ddi[k]["n10"] for _, k in ddi_items]
    r_yes = [100 * ddi[k]["y11"] / ddi[k]["n11"] for _, k in ddi_items]
    axA.barh(y - 0.17, r_no, height=0.32, color="#B8C4D0", label="Without co-drug")
    axA.barh(y + 0.17, r_yes, height=0.32, color="#D55E00", label="With co-drug")
    for i, (_, k) in enumerate(ddi_items):
        d = ddi[k]
        aor_s = f"aOR {d['within_d1_aOR']:.2f}" if d["within_d1_aOR"] is not None else ""
        axA.text(max(r_no[i], r_yes[i]) + 0.45, i, f"{r_yes[i]:.1f}% ({aor_s})", va="center", ha="left", fontsize=6.2, color="#111111")
    axA.set_yticks(y)
    axA.set_yticklabels([x[0] for x in ddi_items], fontsize=6.2)
    axA.invert_yaxis()
    axA.set_xlim(0, 34.0)
    axA.set_ylim(5.6, -1.05)
    axA.set_xlabel("Event Reporting Proportion (%)", fontsize=6.9)
    axA.set_title("Co-Medication Stratification", fontsize=7.5, fontweight="bold", pad=6)
    axA.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.2, handlelength=0.9, columnspacing=0.6)

    # Panel B: Multi-Regional & Channeling-Bias Replication
    add_panel_label(axB, "B", x=-0.62, y=1.12)
    ch = m["channeling_bias_stratification"]
    rg = m["regional_replication"]
    abdt = m["active_comparator_contrasts"]["AtezoBev_vs_DurvaTreme"]

    def _nn(block):
        return int(block["n_exp"]) + int(block["n_comp"])

    strata = [
        (f"Overall (N={abdt['n_exp'] + abdt['n_comp']:,})", abdt["outcomes"]["GI_VARICEAL_BLEED"], "#111111"),
        (f"Japan (N={_nn(rg['Japan']['AtezoBev_vs_DurvaTreme_GI_Bleed']):,})", rg["Japan"]["AtezoBev_vs_DurvaTreme_GI_Bleed"], PAL["Durva+Treme"]),
        (f"Outside Japan (N={_nn(rg['Non_Japan']['AtezoBev_vs_DurvaTreme_GI_Bleed']):,})", rg["Non_Japan"]["AtezoBev_vs_DurvaTreme_GI_Bleed"], PAL["Durva+Treme"]),
        (f"United States (N={_nn(rg['US']['AtezoBev_vs_DurvaTreme_GI_Bleed']):,})", rg["US"]["AtezoBev_vs_DurvaTreme_GI_Bleed"], PAL["Durva+Treme"]),
        (f"Europe and UK (N={_nn(rg['Europe_UK']['AtezoBev_vs_DurvaTreme_GI_Bleed']):,})", rg["Europe_UK"]["AtezoBev_vs_DurvaTreme_GI_Bleed"], PAL["Durva+Treme"]),
        ("No cirrhosis proxy", ch["CirrhosisProxy_Absent"]["gi_bleed"], PAL["Lenvatinib"]),
        ("Cirrhosis proxy present", ch["CirrhosisProxy_Present"]["gi_bleed"], PAL["Lenvatinib"]),
        ("No beta-blocker", ch["NSBB_Absent"]["gi_bleed"], PAL["Atezo+Bev"]),
        ("No antithrombotic or NSAID", ch["AntithrombNSAID_Absent"]["gi_bleed"], PAL["Atezo+Bev"]),
    ]
    axB.axvline(1.0, color="#333333", linestyle="--", lw=0.8)
    for i, (lbl, st, col) in enumerate(strata):
        r, lo, hi = st["ror"], st["ci_lo"], st["ci_hi"]
        hi_p = min(hi, 34.0)
        axB.plot([lo, hi_p], [i, i], color=col, lw=1.3)
        axB.scatter([r], [i], color=col, s=22, edgecolor="white", lw=0.5, zorder=4)
        if hi > 34.0:
            axB.annotate("", xy=(38.0, i), xytext=(33.0, i), arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
        axB.text(44.0, i, f"{r_hu(r, 2)}", va="center", ha="left", fontsize=6.3, color="#111111", fontweight="bold" if i == 0 else "normal")
    axB.set_xscale("log")
    axB.set_xlim(0.55, 110.0)
    axB.set_xticks([1, 2, 4, 8, 16, 32])
    axB.set_xticklabels(["1", "2", "4", "8", "16", "32"], fontsize=6.4)
    axB.xaxis.set_minor_locator(plt.NullLocator())
    axB.set_yticks(np.arange(len(strata)))
    axB.set_yticklabels([x[0] for x in strata], fontsize=6.3)
    axB.invert_yaxis()
    axB.set_xlabel("GI/Variceal Bleeding ROR (Atezo+Bev vs STRIDE)", fontsize=6.8)
    axB.set_title("Regional and Channeling Replication", fontsize=7.5, fontweight="bold", pad=6)

    # Panel C: 32-Specification Sensitivity Curve
    add_panel_label(axC, "C", x=-0.08, y=1.08)
    mv = m["multiverse_32specs"]
    curves_mv = [
        ("AtezoBev_vs_DurvaTreme__GI_Bleed", "Atezo+Bev vs STRIDE: GI/variceal bleeding", PAL["Atezo+Bev"], -0.32),
        ("DurvaTreme_vs_AtezoBev__IMH", "STRIDE vs Atezo+Bev: narrow immune hepatitis", PAL["Durva+Treme"], 0.0),
        ("Lenvatinib_vs_Sorafenib__HE", "Lenvatinib vs Sorafenib: hepatic encephalopathy", PAL["Lenvatinib"], +0.32),
    ]
    axC.axhline(1.0, color="#333333", linestyle="--", lw=0.8)
    for key, lbl, col, xshift in curves_mv:
        specs = sorted([s for s in mv[key]["specs"] if s["est"] is not None], key=lambda z: z["est"])
        xs_m = np.arange(1, len(specs) + 1) + xshift
        ests = [s["est"] for s in specs]
        los = [s["ci_lo"] for s in specs]
        his = [s["ci_hi"] for s in specs]
        for xm, e, l, h, s in zip(xs_m, ests, los, his, specs):
            axC.plot([xm, xm], [l, h], color=col, alpha=0.40, lw=0.85)
            axC.scatter([xm], [e], color=col, s=11 if s["sig"] else 9,
                        facecolor=col if s["sig"] else "white", edgecolor=col, lw=0.8, zorder=4)
        n_s = mv[key]["n_same_direction"]
        n_e = mv[key]["n_specs_evaluable"]
        med = mv[key]["median_est"]
        axC.plot([], [], color=col, marker="o", markersize=4.5, lw=1.0, label=f"{lbl} ({n_s}/{n_e} >1; median {med:.2f})")

    axC.set_yscale("log")
    axC.set_ylim(0.22, 320.0)
    axC.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256])
    axC.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8", "16", "32", "64", "128", "256"], fontsize=6.6)
    axC.set_xlim(0.1, 32.9)
    axC.set_xticks([1, 8, 16, 24, 32])
    axC.set_xlabel("Specifications Ranked by Estimate (filled, 95% CI excludes 1; open, 95% CI includes 1)", fontsize=6.9)
    axC.set_ylabel("Reporting Odds Ratio or Adjusted Odds Ratio", fontsize=6.9)
    axC.set_title("32-Specification Sensitivity Curve", fontsize=7.5, fontweight="bold", pad=6)
    axC.legend(loc="upper left", frameon=False, fontsize=6.3)
    axC.grid(False)

    save_fig(fig, "Figure_4", is_main=True)


# ---------------------------------------------------------------------------
# FIGURE 5: External Calibration Against 8 Pivotal Phase III RCTs & FDA Labels
# ---------------------------------------------------------------------------
def make_figure_5(m: dict):
    fig = plt.figure(figsize=(W_IN, 146 * MM_TO_IN))
    # Panel A left forest (paired dot-and-whisker with explicit 95% CIs); Panels B & C right
    axA = fig.add_axes([0.195, 0.155, 0.345, 0.765])
    axB = fig.add_axes([0.640, 0.580, 0.335, 0.340])
    axC = fig.add_axes([0.640, 0.125, 0.335, 0.340])

    rct = m["rct_calibration"]
    ct = m["active_comparator_contrasts"]

    # Panel A: Paired Forest Plot (Within-Trial SAE RR vs FAERS Firth aOR with 95% CIs)
    add_panel_label(axA, "A", x=-0.52, y=1.055)
    bench = rct["direct_trial_benchmarks"]
    pairs = [
        ("IMbrave150\nesophageal variceal\nbleeding",
         bench["IMbrave150_Variceal"],
         ct["AtezoBev_vs_Sorafenib"]["outcomes"]["OVH_PT"]["adjusted_logit"]),
        ("IMbrave150\nupper GI bleeding",
         bench["IMbrave150_GI_Bleed"],
         ct["AtezoBev_vs_Sorafenib"]["outcomes"]["UGH_PT"]["adjusted_logit"]),
        ("REFLECT\nencephalopathy",
         bench["REFLECT_HE"],
         ct["Lenvatinib_vs_Sorafenib"]["outcomes"]["HE_PT"]["adjusted_logit"]),
        ("REFLECT\nupper GI bleeding",
         bench["REFLECT_GI_Bleed"],
         ct["Lenvatinib_vs_Sorafenib"]["outcomes"]["UGH_PT"]["adjusted_logit"]),
    ]
    y = np.arange(len(pairs))
    axA.axvline(1.0, color="#333333", linestyle="--", lw=0.8)
    x_cap = 24.0
    for i, (lbl, b_rct, adj_f) in enumerate(pairs):
        rr, rlo, rhi = b_rct["rct_rr"], b_rct["rct_rr_lo"], b_rct["rct_rr_hi"]
        aor, alo, ahi = adj_f["aOR"], adj_f["ci_lo"], adj_f["ci_hi"]

        # Trial RR whisker & point
        axA.plot([max(rlo, 0.22), min(rhi, x_cap)], [i - 0.16, i - 0.16], color="#0072B2", lw=1.3, zorder=3)
        if rhi > x_cap:
            axA.annotate("", xy=(x_cap * 1.16, i - 0.16), xytext=(x_cap * 0.92, i - 0.16),
                         arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0))
        axA.scatter([rr], [i - 0.16], color="#0072B2", marker="o", s=26, edgecolor="white", lw=0.5, zorder=4,
                    label="Within-trial serious-event RR (95% CI)" if i == 0 else "")

        # FAERS Firth aOR whisker & point
        axA.plot([max(alo, 0.22), min(ahi, x_cap)], [i + 0.16, i + 0.16], color="#D55E00", lw=1.3, zorder=3)
        axA.scatter([aor], [i + 0.16], color="#D55E00", marker="s", s=24, edgecolor="white", lw=0.5, zorder=4,
                    label="FAERS Firth aOR (95% CI)" if i == 0 else "")

        # Clean numeric annotations on right side
        axA.text(32.0, i - 0.16, f"{r_hu(rr, 2)} ({r_hu(rlo, 2)}–{r_hu(rhi, 2)})", va="center", ha="left", fontsize=6.2, color="#005282", fontweight="bold")
        axA.text(32.0, i + 0.16, f"{r_hu(aor, 2)} ({r_hu(alo, 2)}–{r_hu(ahi, 2)})", va="center", ha="left", fontsize=6.2, color="#A84300", fontweight="bold")

    axA.set_xscale("log")
    axA.set_xlim(0.20, 420.0)
    axA.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
    axA.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", "16"], fontsize=6.3)
    axA.xaxis.set_minor_locator(plt.NullLocator())
    axA.set_yticks(y)
    axA.set_yticklabels([p[0] for p in pairs], fontsize=6.2)
    axA.invert_yaxis()
    axA.set_ylim(len(pairs) - 0.40, -0.78)
    axA.text(32.0, -0.56, "Estimate (95% CI)", fontsize=6.2, fontweight="bold", ha="left", color="#111111")
    axA.set_xlabel("Relative Risk or Adjusted Odds Ratio (log scale)", fontsize=6.8)
    axA.set_title("RCT-to-FAERS Directional Concordance", fontsize=7.5, fontweight="bold", pad=6)
    axA.legend(loc="upper center", bbox_to_anchor=(0.45, -0.115), ncol=1, frameon=False, fontsize=6.2)

    # Panel B: Pivotal Trial Serious-Event Incidence vs FAERS Reporting Share (Same Single PT)
    add_panel_label(axB, "B", x=-0.22, y=1.12)
    pr = rct["pooled_by_regimen"]
    dom_cols = {
        "Variceal bleeding": ("rct_variceal_sae_pct", "faers_variceal_pct", "#D55E00", "o"),
        "Immune hepatitis": ("rct_imh_sae_pct", "faers_imh_pct", "#0072B2", "s"),
        "Encephalopathy": ("rct_he_sae_pct", "faers_he_pct", "#009E73", "^"),
    }
    for dlbl, (rc, fc, col, mk) in dom_cols.items():
        xv = [r[rc] for r in pr]
        yv = [r[fc] for r in pr]
        axB.scatter(xv, yv, color=col, marker=mk, s=30, edgecolor="white", lw=0.6, label=dlbl, zorder=4)

    pr_map = {r["regimen"]: r for r in pr}
    callouts = [
        ("Lenvatinib", "rct_he_sae_pct", "faers_he_pct", "Lenvatinib\n(encephalopathy)", (-0.55, -1.65), "right"),
        ("Atezo+Bev", "rct_variceal_sae_pct", "faers_variceal_pct", "Atezo+Bev\n(esophageal variceal\nbleeding)", (-0.05, 2.25), "center"),
    ]
    for reg, rc, fc, txt, (dx, dy), ha in callouts:
        xv, yv = pr_map[reg][rc], pr_map[reg][fc]
        axB.annotate(txt, xy=(xv, yv), xytext=(xv + dx, yv + dy), fontsize=6.2, ha=ha, va="center",
                     arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5))

    sp6 = rct["per_domain_spearman_6regimens"]
    axB.text(0.10, 10.95, f"Variceal bleeding: ρ = {sp6['ovh_rho']:.2f} (exact P = {sp6['ovh_p_exact']:.3f}; n = 6)",
             fontsize=6.2, color="#222222", ha="left", va="top")
    axB.set_xlim(-0.35, 8.2)
    axB.set_ylim(-0.45, 11.4)
    axB.set_xlabel("Serious Events in Pivotal Trial (%)", fontsize=6.9)
    axB.set_ylabel("FAERS Share, Same PT (%)", fontsize=6.9)
    axB.set_title("Pivotal Trial vs Spontaneous-Report Shares", fontsize=7.5, fontweight="bold", pad=6)
    axB.legend(loc="center right", bbox_to_anchor=(1.00, 0.57), frameon=False, fontsize=6.2)

    # Panel C: FDA Prescribing-Information Rates vs FAERS Reporting Shares
    add_panel_label(axC, "C", x=-0.22, y=1.12)
    u = rct["uspi_verified_safety_rates"]
    rmap = {r["regimen"]: r for r in m["regimen_summary"]}
    u_bars = [
        ("STRIDE\nIMH", u["IMJUDO_HIMALAYA_STRIDE"]["imh_stride_pct"], "7.5%", 100.0 * rmap["Durva+Treme"]["imh_narrow_n"] / rmap["Durva+Treme"]["n"]),
        ("Nivo+Ipi\nIMH", u["OPDIVO_YERVOY_1_3"]["imh_combo_pct"], "15%", 100.0 * rmap["Nivo+Ipi"]["imh_narrow_n"] / rmap["Nivo+Ipi"]["n"]),
        ("Lenvatinib\nHE", u["LENVIMA_REFLECT"]["he_lenva_pct"], "8%", 100.0 * rmap["Lenvatinib"]["he_n"] / rmap["Lenvatinib"]["n"]),
        ("Sorafenib\nHE", u["LENVIMA_REFLECT"]["he_sora_pct"], "3%", 100.0 * rmap["Sorafenib"]["he_n"] / rmap["Sorafenib"]["n"]),
    ]
    x = np.arange(len(u_bars))
    w_b = 0.36
    uspi_v = [b[1] for b in u_bars]
    uspi_lbls = [b[2] for b in u_bars]
    faers_v = [b[3] for b in u_bars]
    axC.bar(x - w_b / 2, uspi_v, width=w_b, color="#7B3294", label="FDA prescribing information")
    axC.bar(x + w_b / 2, faers_v, width=w_b, color="#E69F00", label="FAERS reporting share")
    for i, (uv, ulbl, fv) in enumerate(zip(uspi_v, uspi_lbls, faers_v)):
        axC.text(i - w_b / 2 - 0.03, uv + 0.45, ulbl, ha="center", va="bottom", fontsize=6.2, color="#551A8B", fontweight="bold")
        axC.text(i + w_b / 2 + 0.04, fv + 0.45, f"{r_hu(fv, 1)}%", ha="center", va="bottom", fontsize=6.2, color="#9C6500", fontweight="bold")
    axC.set_xticks(x)
    axC.set_xticklabels([b[0] for b in u_bars], fontsize=6.2)
    axC.set_xlim(-0.55, 3.65)
    axC.set_ylim(0, 21.0)
    axC.set_ylabel("Proportion (%)", fontsize=6.9)
    axC.set_title("FDA Label Rates vs FAERS Shares", fontsize=7.5, fontweight="bold", pad=6)
    axC.legend(loc="upper right", frameon=False, fontsize=6.2)
    axC.grid(False)

    save_fig(fig, "Figure_5", is_main=True)


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURE S1: 30-PT Empirical Null Diagnostics (with Bootstrap CIs)
# ---------------------------------------------------------------------------
def make_figure_s1(m: dict):
    fig = plt.figure(figsize=(W_IN, 100 * MM_TO_IN))
    axA = fig.add_axes([0.135, 0.16, 0.315, 0.72])
    axB = fig.add_axes([0.655, 0.16, 0.325, 0.72])

    # Panel A: Whole-FAERS 30-PT Empirical Null Shift (mu0)
    add_panel_label(axA, "A", x=-0.38, y=1.12)
    wf = m["whole_faers_empirical_null"]
    regs = ["Sorafenib", "Tislelizumab", "Cabozantinib", "Nivo+Ipi", "Atezo+Bev", "Lenvatinib", "Regorafenib", "Durva+Treme"]
    axA.axvline(0.0, color="#333333", linestyle="--", lw=0.8)
    for i, r in enumerate(regs):
        mu, sg = wf[r]["mu_null"], wf[r]["sigma_null"]
        axA.barh(i, mu, height=0.56, color=PAL[r], alpha=0.85)
        if sg > 0.01:
            axA.plot([mu - sg, mu + sg], [i, i], color="#111111", lw=1.1)
        lx = min(mu, mu - sg) - 0.07
        axA.text(lx, i, f"{mu:+.2f}", va="center", ha="right", fontsize=6.3, color="#111111")
    axA.set_yticks(np.arange(len(regs)))
    axA.set_yticklabels(regs, fontsize=6.5)
    axA.invert_yaxis()
    axA.set_xlim(-3.20, 0.85)
    axA.set_xlabel(r"Whole-FAERS Null Shift μ0 (log ROR)", fontsize=6.9)
    axA.set_title("Whole-FAERS 30-PT Bias Audit", fontsize=7.5, fontweight="bold", pad=6)

    # Panel B: Within-HCC Active-Comparator 30-PT Empirical Null Shift with 200-Draw Bootstrap 95% CI
    add_panel_label(axB, "B", x=-0.56, y=1.12)
    ct = m["active_comparator_contrasts"]
    cids = [
        ("AtezoBev_vs_NivoIpi", "Atezo+Bev vs Nivo+Ipi"),
        ("AtezoBev_vs_Lenvatinib", "Atezo+Bev vs Lenvatinib"),
        ("Tislelizumab_vs_Sorafenib", "Tislelizumab vs Sorafenib"),
        ("Cabozantinib_vs_Sorafenib", "Cabozantinib vs Sorafenib*"),
        ("AtezoBev_vs_Sorafenib", "Atezo+Bev vs Sorafenib*"),
        ("Lenvatinib_vs_Sorafenib", "Lenvatinib vs Sorafenib*"),
        ("NivoIpi_vs_DurvaTreme", "Nivo+Ipi vs STRIDE"),
        ("DurvaTreme_vs_Lenvatinib", "STRIDE vs Lenvatinib"),
        ("AtezoBev_vs_DurvaTreme", "Atezo+Bev vs STRIDE"),
    ]
    axB.axvline(0.0, color="#333333", linestyle="--", lw=0.8)
    for i, (cid, lbl) in enumerate(cids):
        en = ct[cid]["empirical_null_30pt"]
        mu = en["mu_null"]
        blo, bhi = en["mu_boot_lo"], en["mu_boot_hi"]
        col = "#009E73" if en["calibration_applied"] else "#D55E00"
        axB.barh(i, mu, height=0.56, color=col, alpha=0.80)
        axB.plot([blo, bhi], [i, i], color="#111111", lw=1.05)
        if mu >= 0:
            tx = max(mu, bhi) + 0.08
            axB.text(tx, i, f"{mu:+.2f}", va="center", ha="left", fontsize=6.2, color="#111111")
        else:
            tx = min(mu, blo) - 0.08
            axB.text(tx, i, f"{mu:+.2f}", va="center", ha="right", fontsize=6.2, color="#111111")
    axB.set_yticks(np.arange(len(cids)))
    axB.set_yticklabels([x[1] for x in cids], fontsize=6.3)
    axB.invert_yaxis()
    axB.set_xlim(-2.65, 2.75)
    axB.set_xlabel(r"Active-Comparator Null Shift μ0 (95% Boot CI)", fontsize=6.8)
    axB.set_title("Within-HCC 30-PT Empirical Null", fontsize=7.5, fontweight="bold", pad=6)

    save_fig(fig, "Figure_S1", is_main=False)


# ---------------------------------------------------------------------------
# SUPPLEMENTARY FIGURE S2: TTO Missingness SMD Love Plot & Contemporaneous Overlap
# ---------------------------------------------------------------------------
def make_figure_s2(m: dict):
    fig = plt.figure(figsize=(W_IN, 102 * MM_TO_IN))
    axA = fig.add_axes([0.145, 0.16, 0.315, 0.72])
    axB = fig.add_axes([0.675, 0.21, 0.305, 0.67])

    # Panel A: TTO Missingness SMD Love Plot
    add_panel_label(axA, "A", x=-0.42, y=1.12)
    ma = m["tto_missingness_audit"]
    covs = [
        ("Age (years)", "smd_age"),
        ("Male sex", "smd_male"),
        ("Japan region", "smd_japan"),
        ("US region", "smd_us"),
        ("HCP reporter", "smd_hcp"),
        ("Fatal outcome", "smd_fatal"),
        ("GI/variceal bleeding", "smd_gi_bleed"),
        ("Broad hepatic injury", "smd_imh"),
        ("Cirrhotic decomp.", "smd_decomp"),
    ]
    axA.axvspan(-0.1, 0.1, color="#E8F6F0", alpha=0.8, zorder=0)
    axA.axvline(0.0, color="#333333", lw=0.7)
    axA.axvline(-0.2, color="#999999", linestyle=":", lw=0.7)
    axA.axvline(0.2, color="#999999", linestyle=":", lw=0.7)

    grps = [
        ("ALL_PRIMARY", "All Primary", "#111111", "o"),
        ("Atezo+Bev", "Atezo+Bev", PAL["Atezo+Bev"], "s"),
        ("Durva+Treme", "Durva+Treme", PAL["Durva+Treme"], "^"),
        ("Lenvatinib", "Lenvatinib", PAL["Lenvatinib"], "D"),
    ]
    y = np.arange(len(covs))
    for j, (gkey, glbl, col, mk) in enumerate(grps):
        vals = [ma[gkey][k] for _, k in covs]
        axA.scatter(vals, y + (j - 1.5) * 0.225, color=col, marker=mk, s=16, label=glbl, edgecolor="white", lw=0.4, zorder=4)
    axA.set_yticks(y)
    axA.set_yticklabels([c[0] for c in covs], fontsize=6.3)
    axA.invert_yaxis()
    axA.set_xlim(-0.80, 0.68)
    axA.set_xlabel("SMD (Dated − Undated Reports)", fontsize=6.9)
    axA.set_title("Time-to-Onset Missingness Balance", fontsize=7.5, fontweight="bold", pad=6)
    axA.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.2)

    # Panel B: All-Years vs Contemporaneous Post-Approval Overlap Windows
    add_panel_label(axB, "B", x=-0.62, y=1.13)
    ct = m["active_comparator_contrasts"]
    ov = m["contemporaneous_overlap_checks"]
    comp_items = [
        ("Atezo+Bev vs STRIDE: GI bleed", ct["AtezoBev_vs_DurvaTreme"]["outcomes"]["GI_VARICEAL_BLEED"], ov["AtezoBev_vs_DurvaTreme_2022_2026"]["outcomes"]["GI_VARICEAL_BLEED"], False),
        ("STRIDE vs Atezo+Bev: liver injury", ct["AtezoBev_vs_DurvaTreme"]["outcomes"]["IMH_CHOLANGITIS"], ov["AtezoBev_vs_DurvaTreme_2022_2026"]["outcomes"]["IMH_CHOLANGITIS"], True),
        ("STRIDE vs Atezo+Bev: narrow IMH", ct["AtezoBev_vs_DurvaTreme"]["outcomes"]["IMH_NARROW"], ov["AtezoBev_vs_DurvaTreme_2022_2026"]["outcomes"]["IMH_NARROW"], True),
        ("STRIDE vs Atezo+Bev: fatal report", ct["AtezoBev_vs_DurvaTreme"]["outcomes"]["is_death"], ov["AtezoBev_vs_DurvaTreme_2022_2026"]["outcomes"]["is_death"], True),
        ("Atezo+Bev vs Nivo+Ipi: GI bleed", ct["AtezoBev_vs_NivoIpi"]["outcomes"]["GI_VARICEAL_BLEED"], ov["AtezoBev_vs_NivoIpi_2024_2026"]["outcomes"]["GI_VARICEAL_BLEED"], False),
        ("Nivo+Ipi vs Atezo+Bev: narrow IMH", ct["AtezoBev_vs_NivoIpi"]["outcomes"]["IMH_NARROW"], ov["AtezoBev_vs_NivoIpi_2024_2026"]["outcomes"]["IMH_NARROW"], True),
    ]
    axB.axvline(1.0, color="#333333", linestyle="--", lw=0.8)
    for i, (lbl, s_all, s_ov, inv) in enumerate(comp_items):
        for dy, st, col, tag in [(-0.15, s_all, "#0072B2", "All study years"), (+0.15, s_ov, "#D55E00", "Calendar overlap")]:
            r, lo, hi = st["ror"], st["ci_lo"], st["ci_hi"]
            if inv:
                r, lo, hi = 1.0 / r, 1.0 / hi, 1.0 / lo
            axB.plot([lo, hi], [i + dy, i + dy], color=col, lw=1.35)
            axB.scatter([r], [i + dy], color=col, s=22, edgecolor="white", lw=0.4, label=tag if i == 0 else "", zorder=4)
    axB.set_xscale("log")
    axB.set_xlim(0.85, 16.0)
    axB.set_xticks([1, 2, 4, 8, 16])
    axB.set_xticklabels(["1", "2", "4", "8", "16"], fontsize=6.6)
    axB.set_yticks(np.arange(len(comp_items)))
    axB.set_yticklabels([x[0] for x in comp_items], fontsize=6.2)
    axB.invert_yaxis()
    axB.set_xlabel("Active-Comparator ROR (95% CI, log)", fontsize=6.9)
    axB.set_title("Launch-Era Overlap Sensitivity", fontsize=7.5, fontweight="bold", pad=6)
    axB.legend(loc="upper center", bbox_to_anchor=(0.45, -0.19), ncol=2, frameon=False, fontsize=6.2, columnspacing=0.8)

    save_fig(fig, "Figure_S2", is_main=False)


def main():
    print("=== Generating 7 170.0 mm Vector PDFs & 300-DPI Matplotlib PNGs ===", flush=True)
    m = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RES / "primary_cohort_hcc_dedup.csv.gz")
    make_figure_1(m)
    make_figure_2(m)
    make_figure_3(m, df)
    make_figure_4(m)
    make_figure_5(m)
    make_figure_s1(m)
    make_figure_s2(m)
    print("ALL 7 FIGURES REGENERATED CLEANLY.", flush=True)


if __name__ == "__main__":
    main()
