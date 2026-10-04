#!/usr/bin/env python3
"""Render the cyclic Figure 1: CT and AA against the three benchmarks.

Inputs (all under data/, all produced by the solvers in this package)
    ct_supported_points.csv    9 deterministic CT points, b = 4..12
    aa_supported_points.csv   13 distinct supported AA points (L = 10^4 sweep)
    normalized_linear_decoder_cyclic_points.csv                    AGC-LD, j = 1..12
    normalization_constrained_optimal_decoder_cyclic_points.csv    AGC-OD, j = 1..12
    normalized_prgc_cyclic_points.csv                              PR-GC,  j = 1,5,9

Outputs (all under figure/)
    fig1.pdf, fig1.png                the canonical figure
data/
    agc_od_plot_selection.csv         which AGC-OD points are displayed and why
    single_AA_inset_selection.csv     the inset-candidate search

Displayed series and legend order: AA, CT, PR-GC, AGC-OD, AGC-LD.
"AA" and "CT" are the displayed legend labels of the paper's two proposed
policies; the method identifiers used inside the CSVs are Ours-AA / Ours-CT.

Presentation rules implemented here
----------------------------------
* Post-zero rule: each method is displayed only up to and including its first
  zero-error point (tolerance 1e-12, the same tolerance used for validation).
  Only AGC-OD is affected -- its first zero is at j = 9, so j = 10, 11, 12 are
  dominated, not displayed, and the dashed frontier ends at j = 9.  The
  exclusion is recorded in agc_od_plot_selection.csv; the raw table is untouched.
* Inset: the `single_AA` rule, and only this rule, is implemented.  A candidate
  is an adjacent pair of CT points whose open delay interval contains EXACTLY ONE
  AA point lying strictly below the CT randomization chord; the candidate with
  the largest vertical separation is selected.  The inset window is padded by 5%
  of the interval width in x and 10% of the span in y.  There is deliberately no
  second, legacy inset mode: the previously accepted figure's inset is this one.
* The inset shows the two CT endpoints, the complete CT chord, the single extra
  AA point below it, and the two local AA frontier segments.  No benchmark curve
  enters the inset window.
* Axis limits, marker shapes, colours, linewidths, legend order, figure size and
  subplot margins are fixed presentation constants and are not read from data.
"""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

from gradient_coding.config import (
    DATA, DPI, FIG, INSET_RECT, INSET_XPAD, INSET_YPAD,
)

# ---- presentation constants (unchanged from the accepted figure) --------------
COV_COLOR = "#D55E00"
AWARE_COLOR = "#1b77b4"
LD_COLOR = "#2ca02c"
OD_COLOR = "#6A3D9A"
PRGC_COLOR = "#B2182B"

LD_MARKER = dict(marker="^", ms=5.8, mfc="none", mec=LD_COLOR, mew=1.1)
OD_MARKER = dict(marker="D", ms=4.3, mfc=OD_COLOR, mec=OD_COLOR, mew=0.0)
PRGC_MARKER = dict(marker="p", ms=8.0, mfc="none", mec=PRGC_COLOR, mew=1.2)
LINE_LW = 1.2                    # same linewidth for all five methods
DASH = (0, (5, 3))               # clearly visible dashed pattern for benchmarks
ZERO_TOL = 1e-12                 # same numerical zero tolerance as validation

LABELS = {
    "coverage": "CT",      # displayed legend label; method identifier: Ours-CT
    "aware": "AA",         # displayed legend label; method identifier: Ours-AA
    "ld": "AGC-LD",
    "od": "AGC-OD",
    "prgc": "PR-GC",
}


def read_ours():
    """CT and AA supported operating points, both sorted by delay."""
    ct = sorted((float(r["expected_delay"]), float(r["expected_error"]))
                for r in csv.DictReader(open(DATA / "ct_supported_points.csv")))
    aa = sorted((float(r["expected_delay"]), float(r["expected_error"]))
                for r in csv.DictReader(open(DATA / "aa_supported_points.csv")))
    return np.array(ct), np.array(aa)


def read_points(name):
    rows = list(csv.DictReader(open(DATA / name)))
    return [(int(r["j"]), float(r["expected_delay"]),
             float(r["expected_coefficient_error"]), r) for r in rows]


def lower_hull(points):
    pts = sorted(points)
    env = []
    for p in pts:
        while len(env) >= 2:
            a, b = env[-2], env[-1]
            cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
            if cross <= 0.0:
                env.pop()
            else:
                break
        env.append(p)
    return env


def plot_benchmark_frontier(ax, pts, color, zorder):
    hull = lower_hull([(d, e) for _, d, e, _ in pts])
    if len(hull) >= 2:
        ax.plot([p[0] for p in hull], [p[1] for p in hull], ls=DASH, color=color,
                lw=LINE_LW, zorder=zorder)
    return hull


def truncate_after_first_zero(pts):
    """General post-zero rule: once a method has reached zero error
    (expected_error <= ZERO_TOL), later points with the same zero error at a
    larger delay are dominated and are not displayed.  Returns
    (displayed, excluded), both sorted by delay."""
    displayed, excluded = [], []
    reached_zero = False
    for p in sorted(pts, key=lambda t: t[1]):
        if reached_zero and p[2] <= ZERO_TOL:
            excluded.append(p)
        else:
            displayed.append(p)
            if p[2] <= ZERO_TOL:
                reached_zero = True
    return displayed, excluded


def first_zero_j(pts):
    zs = [p[0] for p in pts if p[2] <= ZERO_TOL]
    return min(zs) if zs else None


def find_single_aa_intervals(ct, aa, tol=1e-12):
    """Adjacent CT intervals with exactly one strictly-interior AA point
    strictly below the orange randomization chord; with separation."""
    intervals = []
    for i in range(len(ct) - 1):
        (dl, el), (dr, er) = ct[i], ct[i + 1]
        inside = [p for p in aa if dl < p[0] < dr]
        if len(inside) != 1:
            continue
        d, e = inside[0]
        chord = el + (d - dl) * (er - el) / (dr - dl)
        sep = chord - e
        if sep <= tol:
            continue
        j = aa.index(inside[0])
        intervals.append({
            "b_left": i + 4, "b_right": i + 5,
            "left": (dl, el), "aa": (d, e), "right": (dr, er),
            "prev_aa": aa[j - 1], "next_aa": aa[j + 1],
            "chord_at_aa": chord, "separation": sep,
        })
    return intervals


def draw_inset(ax, single_aa):
    """The single-AA inset: two CT endpoints, the CT chord, the one extra AA point
    below it, and the two local AA frontier segments."""
    (dl, el), (dr, er), (da, ea) = (single_aa["left"], single_aa["right"],
                                    single_aa["aa"])
    x_pad = INSET_XPAD * (dr - dl)
    y_lo = min(el, er, ea)
    y_hi = max(el, er, ea)
    y_pad = INSET_YPAD * (y_hi - y_lo)
    xlo, xhi = dl - x_pad, dr + x_pad
    ylo, yhi = y_lo - y_pad, y_hi + y_pad

    ins = ax.inset_axes(INSET_RECT)
    # complete orange randomization chord between the two CT endpoints
    ins.plot([dl, dr], [el, er], "-", color=COV_COLOR, lw=LINE_LW, zorder=3)
    # local blue AA frontier: previous -> AA point -> next supported point
    pl, pr = single_aa["prev_aa"], single_aa["next_aa"]
    ins.plot([pl[0], da, pr[0]], [pl[1], ea, pr[1]], "-", color=AWARE_COLOR,
             lw=LINE_LW, zorder=4)
    ins.plot([da], [ea], "o", ms=5.64, mfc=AWARE_COLOR, mec=AWARE_COLOR,
             mew=0.0, zorder=5)
    ins.plot([dl, dr], [el, er], "s", ms=5.0, mfc="none", mec=COV_COLOR,
             mew=1.1, zorder=6)
    ins.set_xlim(xlo, xhi)
    ins.set_ylim(ylo, yhi)
    ins.grid(alpha=0.18)
    ins.tick_params(labelsize=8.0)
    # source rectangle + connectors: thin, light gray, behind every marker and curve
    rect_patch, conn1, conn2 = mark_inset(ax, ins, loc1=2, loc2=4, fc="none",
                                          ec="0.6", lw=0.6)
    rect_patch.set_zorder(1)
    conn1.set_zorder(1)
    conn2.set_zorder(1)


def draw_base_panel(ax, cov, aware, single_aa):
    ax.plot(cov[:, 0], cov[:, 1], "-", color=COV_COLOR, lw=LINE_LW, zorder=3)
    ax.plot(aware[:, 0], aware[:, 1], "-", color=AWARE_COLOR, lw=LINE_LW, zorder=4)
    ax.plot(aware[:, 0], aware[:, 1], "o", ms=5.4, mfc=AWARE_COLOR,
            mec=AWARE_COLOR, mew=0.0, zorder=5)
    draw_inset(ax, single_aa)


def build_combined(cov, aware, single_aa):
    fig, ax = plt.subplots(figsize=(7.6, 5.9))
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.12, top=0.925)
    draw_base_panel(ax, cov, aware, single_aa)
    ld = single_aa["ld"]
    od = single_aa["od"]
    prgc = single_aa["prgc"]
    all_x = [p[1] for p in ld] + [p[1] for p in od] + [p[1] for p in prgc]
    xlim = (float(cov[0, 0]) - 0.02, max(all_x) + 0.05)
    yhi = max(float(cov[:, 1].max()), max(p[2] for p in ld))
    ylim = (-0.02 * yhi, yhi * 1.08)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Expected round delay", fontsize=10.5)
    ax.set_ylabel("Expected error", fontsize=10.5)
    ax.grid(alpha=0.22)
    plot_benchmark_frontier(ax, ld, LD_COLOR, zorder=5.5)
    plot_benchmark_frontier(ax, od, OD_COLOR, zorder=5.5)
    plot_benchmark_frontier(ax, prgc, PRGC_COLOR, zorder=5.5)
    ax.plot([p[1] for p in ld], [p[2] for p in ld], ls="none", zorder=5.7, **LD_MARKER)
    ax.plot([p[1] for p in od], [p[2] for p in od], ls="none", zorder=5.8, **OD_MARKER)
    ax.plot([p[1] for p in prgc], [p[2] for p in prgc], ls="none", zorder=5.6,
            **PRGC_MARKER)
    ax.plot(cov[:, 0], cov[:, 1], "s", ms=4.8, mfc="none", mec=COV_COLOR,
            mew=1.0, zorder=6)
    handles = [
        Line2D([], [], ls="-", lw=LINE_LW, color=AWARE_COLOR, marker="o", ms=5.4,
               mfc=AWARE_COLOR, mec=AWARE_COLOR, label=LABELS["aware"]),
        Line2D([], [], ls="-", lw=LINE_LW, color=COV_COLOR, marker="s", ms=4.8,
               mfc="none", mec=COV_COLOR, mew=1.0, label=LABELS["coverage"]),
        Line2D([], [], ls=DASH, lw=LINE_LW, color=PRGC_COLOR, label=LABELS["prgc"],
               **PRGC_MARKER),
        Line2D([], [], ls=DASH, lw=LINE_LW, color=OD_COLOR, label=LABELS["od"],
               **OD_MARKER),
        Line2D([], [], ls=DASH, lw=LINE_LW, color=LD_COLOR, label=LABELS["ld"],
               **LD_MARKER),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=5, fontsize=9.6, frameon=False, columnspacing=1.6,
               handletextpad=0.55)
    return fig


def main() -> None:
    FIG.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    cov, aware = read_ours()
    ld_all = read_points("normalized_linear_decoder_cyclic_points.csv")
    od_all = read_points("normalization_constrained_optimal_decoder_cyclic_points.csv")
    prgc_all = read_points("normalized_prgc_cyclic_points.csv")

    # general post-zero rule (same zero tolerance as validation): display each
    # method only up to and including its first zero-error point
    ld, ld_excl = truncate_after_first_zero(ld_all)
    od, od_excl = truncate_after_first_zero(od_all)
    prgc, prgc_excl = truncate_after_first_zero(prgc_all)
    print("general post-zero check (zero tolerance 1e-12, same as validation):")
    for name, pts, excl in (("AGC-LD", ld_all, ld_excl), ("AGC-OD", od_all, od_excl),
                            ("PR-GC", prgc_all, prgc_excl)):
        fz = first_zero_j(pts)
        print(f"  {name}: first zero-error j={fz}; excluded post-zero points: "
              f"{[p[0] for p in excl] if excl else 'none'}")
    for name, arr in (("Ours-CT", cov), ("Ours-AA", aware)):
        errs = [float(e) for _, e in arr]
        fz_idx = next((i for i, e in enumerate(errs) if e <= ZERO_TOL), None)
        extra = 0 if fz_idx is None else sum(1 for e in errs[fz_idx + 1:] if e <= ZERO_TOL)
        print(f"  {name}: first zero-error at point index {fz_idx}; later zero-error "
              f"points: {extra}")

    # presentation selection table for the excluded AGC-OD points (raw CSV is
    # left byte-identical; the exclusion is recorded here)
    od_excluded = {(p[0], p[1]) for p in od_excl}
    sel_od_rows = []
    for j, d, e, r in sorted(od_all, key=lambda t: t[1]):
        is_excl = (j, d) in od_excluded
        sel_od_rows.append({
            "method": "normalization_constrained_optimal_decoder", "j": j,
            "stragglers": r["stragglers"],
            "expected_delay": f"{d:.17g}",
            "expected_coefficient_error": f"{e:.17g}",
            "plot_in_main_figure": "false" if is_excl else "true",
            "exclusion_reason": ("dominated_after_first_zero_error" if is_excl else ""),
        })
    with open(DATA / "agc_od_plot_selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel_od_rows[0].keys()))
        w.writeheader()
        for r in sel_od_rows:
            w.writerow(r)
    print("wrote data/agc_od_plot_selection.csv")

    data = {"ld": ld, "od": od, "prgc": prgc, "aware": [tuple(p) for p in aware]}

    intervals = find_single_aa_intervals([tuple(p) for p in cov], data["aware"])
    intervals.sort(key=lambda c: -c["separation"])
    if not intervals:
        raise SystemExit("no single-AA candidate interval found")
    selected = intervals[0]
    single_aa = {**data, **selected}

    # selection CSV (required columns first, audit columns after)
    sel_rows = []
    for c in intervals:
        is_sel = c is selected or (c["b_left"] == selected["b_left"]
                                   and c["separation"] == selected["separation"])
        sel_rows.append({
            "left_CT_delay": f"{c['left'][0]:.17g}",
            "left_CT_error": f"{c['left'][1]:.17g}",
            "AA_delay": f"{c['aa'][0]:.17g}",
            "AA_error": f"{c['aa'][1]:.17g}",
            "right_CT_delay": f"{c['right'][0]:.17g}",
            "right_CT_error": f"{c['right'][1]:.17g}",
            "CT_chord_error_at_AA_delay": f"{c['chord_at_aa']:.17g}",
            "vertical_separation": f"{c['separation']:.17g}",
            "b_left": c["b_left"], "b_right": c["b_right"], "selected": int(is_sel),
        })
    with open(DATA / "single_AA_inset_selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel_rows[0].keys()))
        w.writeheader()
        for r in sel_rows:
            w.writerow(r)
    print("single-AA candidates (largest separation selected):")
    for r in sel_rows:
        print(f"  b={r['b_left']}->{r['b_right']}: AA=({r['AA_delay']},{r['AA_error']}) "
              f"separation={r['vertical_separation']} selected={r['selected']}")

    # ------------------------------------------------------------ canonical figure
    fig = build_combined(cov, aware, single_aa)
    fig.savefig(FIG / "fig1.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / "fig1.png", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote figure/fig1.{{pdf,png}}  (inset: b={selected['b_left']}->"
          f"{selected['b_right']}, separation={selected['separation']:.17g})")



if __name__ == "__main__":
    main()
