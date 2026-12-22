#!/usr/bin/env python3
"""
Figure 6 (Scheme A — 2x3 Split Yield / Hold Four-Quadrant Closed-Loop Scatter Diagnostic).
Exact 1:1 ICML double-column width (6.75 in), strictly following visualization-guide.md:
  - Pure white canvas (#FFFFFF), crisp black ink (#000000), #111111 spines, hairline gridlines
  - Arial Rounded MT Bold + STIX Sans (pdf.fonttype=42, ZERO missing glyph warnings)
  - Academic Blue-Pink + Amber-Gold house palette matching Figures 1-5
  - 3 columns: (a) MiniCPM-o 4.5, (b) Freeze-Omni, (c) Moshi
  - Top strip per column: shared X-marginal 1D KDE (Hold pink vs. Yield blue along S_max - tau)
  - Row 1 (Yield Cues): Left = Q2 Gate Miss/Bypass | Top-Right = Q1b Yield Rescue | Bottom-Right = Q1a Overlap
  - Row 2 (Hold Cues):  Top-Left = Q4a Hold Kept | Bottom-Left = Q4b Hold Rescue | Right = Q3 Hold FP (Harm vs. Harmless)
  - Seamless right-edge Y-marginal KDE per row & backbone
"""
import json
import os
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("always", category=UserWarning)

INK_BLACK  = "#000000"
INK_SPINE  = "#111111"
GRID_COL   = "#DFE6EE"
SLATE      = "#68768A"
MUTED_TXT  = "#5C6878"

HERO_BLUE  = "#2B5EA8"
SOFT_BLUE  = "#7EA9DA"
ICE_WASH   = "#F1F6FD"

ROSE_PINK  = "#D65A83"
SOFT_PINK  = "#E49AB4"
BLUSH_WSH  = "#FDF3F7"

HARM_GOLD  = "#F29F18"
HARM_DARK  = "#A85B04"
AMBER_WASH = "#FEF9ED"
FP_EDGE    = "#B5784A"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial Rounded MT Bold", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": False,
    "font.size": 8.0,
    "text.color": INK_BLACK,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.titlepad": 4.0,
    "axes.labelsize": 7.7,
    "axes.labelweight": "normal",
    "axes.labelpad": 2.8,
    "axes.labelcolor": INK_BLACK,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.78,
    "ytick.major.width": 0.78,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.color": INK_SPINE,
    "ytick.color": INK_SPINE,
    "xtick.labelcolor": INK_BLACK,
    "ytick.labelcolor": INK_BLACK,
    "legend.fontsize": 6.6,
    "legend.frameon": False,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "round",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.82,
    "axes.edgecolor": INK_SPINE,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

Y_SCALE = 1.65


def y_fwd(v):
    return np.arcsinh(np.asarray(v, dtype=np.float64) / Y_SCALE)


def kde_1d(samples, grid, bw):
    arr = np.asarray(samples, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros_like(grid)
    diffs = (grid[:, None] - arr[None, :]) / bw
    z = np.exp(-0.5 * diffs ** 2).mean(axis=1)
    mx = float(z.max())
    return z / mx if mx > 0 else z


def style_scatter_axes(ax, ci, is_bottom_row, XLO, XHI, YLO, YHI, ytick_pos, ytick_lbls):
    ax.set_xlim(XLO, XHI)
    ax.set_ylim(YLO, YHI)
    ax.set_xticks([-4, 0, 4])
    if is_bottom_row:
        ax.set_xticklabels(["-4", "0", "+4"], fontsize=6.2)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", labelbottom=False)
    ax.set_yticks(ytick_pos)
    if ci == 0:
        ax.set_yticklabels(ytick_lbls, fontsize=6.3)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", labelleft=False)
    ax.grid(True, color=GRID_COL, lw=0.42, alpha=0.82, zorder=1)
    ax.set_axisbelow(True)
    ax.axvline(0.0, color=INK_SPINE, lw=0.85, ls="--", zorder=3)
    ax.axhline(0.0, color=SLATE, lw=0.72, ls=":", zorder=3)


def draw_right_kde(ax_r, vals_main, vals_ref, y_grid, color_main, color_ref):
    ax_r.grid(False)
    d_ref  = kde_1d(vals_ref,  y_grid, bw=0.23)
    d_main = kde_1d(vals_main, y_grid, bw=0.23)
    # Ghost reference curve of opposite class (shows vertical overlap immediately while keeping row identity)
    ax_r.fill_betweenx(y_grid, 0.0, d_ref, color=color_ref, alpha=0.13, lw=0, zorder=2)
    ax_r.plot(d_ref, y_grid, color=color_ref, lw=0.88, ls="--", alpha=0.85, zorder=3)
    # Primary active-row class curve
    ax_r.fill_betweenx(y_grid, 0.0, d_main, color=color_main, alpha=0.35, lw=0, zorder=4)
    ax_r.plot(d_main, y_grid, color=color_main, lw=1.08, zorder=5)
    ax_r.axhline(0.0, color=SLATE, lw=0.72, ls=":", zorder=6)
    ax_r.set_xlim(0.0, 1.15)
    ax_r.set_xticks([])
    ax_r.spines["bottom"].set_visible(False)
    ax_r.spines["left"].set_color(GRID_COL)
    ax_r.spines["left"].set_linewidth(0.68)
    ax_r.tick_params(axis="y", left=False, labelleft=False)
    ax_r.tick_params(axis="x", bottom=False, labelbottom=False)


def main():
    data_path = (Path(os.environ.get("BRIDGE_DATA_DIR", "artifacts/data")) / "quadrant_scatter_data.json")
    data = json.loads(data_path.read_text())

    cols = [
        ("minicpm",     "(a) MiniCPM-o 4.5",  "2.1%", "12"),
        ("freeze_omni", "(b) Freeze-Omni",    "1.0%", "8"),
        ("moshi",       "(c) Moshi",          "0.6%", "2"),
        ("lychee",      "(d) Lychee-FD (13B)", "0.1%", "1"),
    ]

    # Exact 1:1 Hunyuan arXiv textwidth = 6.54 in (flush left/right margin ink alignment!)
    fig = plt.figure(figsize=(6.54, 3.85), dpi=450)
    outer = gridspec.GridSpec(
        1, 4, wspace=0.140,
        left=0.088, right=0.996, top=0.864, bottom=0.098,
    )

    XLO, XHI = -5.55, 5.05
    YLO, YHI = -2.98, 4.02

    x_grid = np.linspace(XLO, XHI, 240)
    y_grid = np.linspace(YLO, YHI, 240)

    ytick_secs = [-6, -2, 0, 2, 6, 15]
    ytick_pos  = [float(y_fwd(s)) for s in ytick_secs]
    ytick_lbls = ["-6", "-2", "0", "+2", "+6", "+15"]

    rng = np.random.default_rng(42)

    row1_box = None
    row2_box = None

    for ci, (key, title, harm_pct, harm_n) in enumerate(cols):
        is_pending = (key not in data)

        sub = gridspec.GridSpecFromSubplotSpec(
            3, 2, subplot_spec=outer[0, ci],
            width_ratios=[4.3, 0.88], height_ratios=[0.74, 3.65, 3.65],
            wspace=0.04, hspace=0.08,
        )
        ax_top   = fig.add_subplot(sub[0, 0])
        ax_y     = fig.add_subplot(sub[1, 0], sharex=ax_top)
        ax_y_kde = fig.add_subplot(sub[1, 1], sharey=ax_y)
        ax_h     = fig.add_subplot(sub[2, 0], sharex=ax_top)
        ax_h_kde = fig.add_subplot(sub[2, 1], sharey=ax_h)

        ax_top.grid(False)
        ax_top.axvline(0.0, color=INK_SPINE, lw=0.82, ls="--", zorder=6)
        ax_top.set_ylim(0.0, 1.15)
        ax_top.set_yticks([])
        ax_top.spines["left"].set_visible(False)
        ax_top.spines["bottom"].set_color(GRID_COL)
        ax_top.spines["bottom"].set_linewidth(0.68)
        ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_top.tick_params(axis="y", left=False, labelleft=False)

        ax_y.fill_between([0.0, XHI], 0.0, YHI, color=ICE_WASH, alpha=0.92, lw=0, zorder=0)
        style_scatter_axes(ax_y, ci, False, XLO, XHI, YLO, YHI, ytick_pos, ytick_lbls)
        ax_h.fill_between([XLO, 0.0], YLO, 0.0, color=BLUSH_WSH, alpha=0.92, lw=0, zorder=0)
        ax_h.fill_between([0.0, XHI], 0.0, YHI, color=AMBER_WASH, alpha=0.95, lw=0, zorder=0)
        style_scatter_axes(ax_h, ci, True, XLO, XHI, YLO, YHI, ytick_pos, ytick_lbls)

        if not is_pending:
            pts = data[key]["points"]
            mx   = np.clip(np.array([p["margin"] for p in pts], dtype=np.float64), XLO + 0.15, XHI - 0.15)
            oy_s = np.clip(np.array([p["overrun"] for p in pts], dtype=np.float64), -9.0, 17.5)
            my   = y_fwd(oy_s)

            is_y = np.array([p["gt"] == "yield" for p in pts])
            is_h = ~is_y
            bi   = np.array([p["base_I"] for p in pts])
            ri   = np.array([p["rose_I"] for p in pts])
            trig = np.array([bool(p["triggered"]) for p in pts])

            is_dense = (len(pts) > 1200)
            bg_alpha = 0.28 if is_dense else 0.36
            bg_size  = 5.2  if is_dense else 6.6
            fg_alpha = 0.80 if is_dense else 0.87
            fg_size  = 9.2  if is_dense else 11.4

            dy_x = kde_1d(mx[is_y], x_grid, bw=0.40)
            dh_x = kde_1d(mx[is_h], x_grid, bw=0.40)
            ax_top.fill_between(x_grid, 0.0, dh_x, color=ROSE_PINK, alpha=0.32, lw=0, zorder=2)
            ax_top.plot(x_grid, dh_x, color=ROSE_PINK, lw=0.95, zorder=3)
            ax_top.fill_between(x_grid, 0.0, dy_x, color=HERO_BLUE, alpha=0.32, lw=0, zorder=4)
            ax_top.plot(x_grid, dy_x, color=HERO_BLUE, lw=1.00, zorder=5)

            y_resc = is_y & trig & (bi == 0) & (ri == 1)
            y_bg   = is_y & (~y_resc)
            if y_bg.any():
                ax_y.scatter(mx[y_bg], my[y_bg], s=bg_size, c=SOFT_BLUE, alpha=bg_alpha, edgecolors="none", lw=0, zorder=2)
            if y_resc.any():
                ax_y.scatter(mx[y_resc], my[y_resc], s=fg_size, c=HERO_BLUE, alpha=fg_alpha, edgecolors="white", lw=0.25, zorder=5)
            draw_right_kde(ax_y_kde, my[is_y], my[is_h], y_grid, HERO_BLUE, ROSE_PINK)

            h_resc   = is_h & (~trig) & (bi == 0) & (ri == 1)
            h_harm   = is_h & trig & (bi == 1) & (ri == 0)
            h_fp_ok  = is_h & trig & (~h_harm)
            h_q4_bg  = is_h & (~trig) & (~h_resc)
            if h_q4_bg.any():
                ax_h.scatter(mx[h_q4_bg], my[h_q4_bg], s=bg_size, c=SOFT_PINK, alpha=bg_alpha, edgecolors="none", lw=0, zorder=2)
            if h_fp_ok.any():
                ax_h.scatter(mx[h_fp_ok], my[h_fp_ok], s=fg_size * 0.90, marker="o",
                             facecolors="#FBE6CC", edgecolors=FP_EDGE, linewidths=0.60, alpha=0.82, zorder=4)
            if h_resc.any():
                ax_h.scatter(mx[h_resc], my[h_resc], s=fg_size, c=ROSE_PINK, alpha=fg_alpha, edgecolors="white", lw=0.25, zorder=5)
            if h_harm.any():
                ax_h.scatter(mx[h_harm], my[h_harm], s=18.0, marker="D",
                             c=HARM_GOLD, edgecolors=INK_SPINE, linewidths=0.58, alpha=0.96, zorder=7)
            draw_right_kde(ax_h_kde, my[is_h], my[is_y], y_grid, ROSE_PINK, HERO_BLUE)
        else:
            ax_top.text(0.5, 0.45, "X-KDE", transform=ax_top.transAxes, ha="center", va="center", fontsize=4.8, color=SLATE)
            ax_y.text(0.5, 0.50, "[Pending OOF\nYield Scatter]", transform=ax_y.transAxes, ha="center", va="center",
                      fontsize=4.9, fontweight="bold", color=HERO_BLUE,
                      bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=GRID_COL, lw=0.8, ls="--"), zorder=10)
            ax_h.text(0.5, 0.50, "[Pending OOF\nHold Scatter]", transform=ax_h.transAxes, ha="center", va="center",
                      fontsize=4.9, fontweight="bold", color=ROSE_PINK,
                      bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=GRID_COL, lw=0.8, ls="--"), zorder=10)
            for ak in (ax_y_kde, ax_h_kde):
                ak.grid(False); ak.set_xticks([]); ak.spines["bottom"].set_visible(False)
                ak.spines["left"].set_color(GRID_COL); ak.tick_params(axis="y", left=False, labelleft=False)
                ak.text(0.5, 0.5, "KDE", transform=ak.transAxes, ha="center", va="center", fontsize=4.7, color=SLATE)

        # Clean bare corner labels in empty headroom
        ax_y.text(XLO + 0.22, YHI - 0.14, "Q2 Miss", ha="left", va="top", fontsize=4.8, color=MUTED_TXT, zorder=8)
        ax_y.text(XHI - 0.16, YHI - 0.14, "Q1b Rescue", ha="right", va="top", fontsize=4.8, fontweight="bold", color=HERO_BLUE, zorder=8)
        ax_y.text(XLO + 0.22, YLO + 0.12, "Q2 Kept", ha="left", va="bottom", fontsize=4.7, color=MUTED_TXT, zorder=8)
        ax_y.text(XHI - 0.16, YLO + 0.12, "Q1a Overlap", ha="right", va="bottom", fontsize=4.8, color=MUTED_TXT, zorder=8)

        ax_h.text(XLO + 0.22, YHI - 0.14, "Q4a Kept", ha="left", va="top", fontsize=4.8, color=MUTED_TXT, zorder=8)
        harm_lbl = f"Q3: {harm_pct}" if not is_pending else "Q3 Harm"
        ax_h.text(XHI - 0.16, YHI - 0.14, harm_lbl, ha="right", va="top", fontsize=4.8, fontweight="bold", color=HARM_DARK, zorder=8)
        ax_h.text(XLO + 0.22, YLO + 0.12, "Q4b Rescue", ha="left", va="bottom", fontsize=4.8, fontweight="bold", color=ROSE_PINK, zorder=8)
        ax_h.text(XHI - 0.16, YLO + 0.12, "Q3 Safe FP", ha="right", va="bottom", fontsize=4.7, color=FP_EDGE, zorder=8)

        # Clean unified column title centered over [main + right KDE]
        col_x_center = 0.5 * (ax_y.get_position().x0 + ax_y_kde.get_position().x1)
        fig.text(
            col_x_center, 0.880, title,
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK_BLACK,
        )

        if ci == 0:
            row1_box = ax_y.get_position()
            row2_box = ax_h.get_position()

    # Crisp Row Labels + Shared Vertical Y-Axis Label on Left
    y1_mid = 0.5 * (row1_box.y0 + row1_box.y1)
    y2_mid = 0.5 * (row2_box.y0 + row2_box.y1)
    y_all_mid = 0.5 * (row2_box.y0 + row1_box.y1)

    fig.text(0.008, y1_mid, "Yield Cues", rotation=90, ha="center", va="center",
             fontsize=7.6, fontweight="bold", color=HERO_BLUE)
    fig.text(0.008, y2_mid, "Hold Cues", rotation=90, ha="center", va="center",
             fontsize=7.6, fontweight="bold", color=ROSE_PINK)
    fig.text(0.037, y_all_mid, "Native Post-Cue Overrun  $t_{\\mathrm{stop}} - t_{\\mathrm{cue}}$ (s)",
             rotation=90, ha="center", va="center", fontsize=7.6, color=INK_BLACK)

    # Single shared X-axis label cleanly centered under the 3 columns
    x_mid = 0.5 * (0.088 + 0.996)
    fig.text(
        x_mid, 0.016,
        "Calibrated Latent Gate Margin  $S_{\\max}(x) - \\tau$",
        ha="center", va="bottom", fontsize=7.65, color=INK_BLACK,
    )

    # Clean single-row bare frameless 6-item legend at top (every symbol explicitly mapped!)
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.8,
               markerfacecolor=HERO_BLUE, markeredgecolor="white", markeredgewidth=0.45,
               label="Yield Rescued (0$\\to$1)"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.2,
               markerfacecolor=SOFT_BLUE, markeredgecolor="none", alpha=0.58,
               label="Yield Unchanged"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.8,
               markerfacecolor=ROSE_PINK, markeredgecolor="white", markeredgewidth=0.45,
               label="Hold Rescued (0$\\to$1)"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.2,
               markerfacecolor=SOFT_PINK, markeredgecolor="none", alpha=0.58,
               label="Hold Unchanged"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.5,
               markerfacecolor="#FBE6CC", markeredgecolor=FP_EDGE, markeredgewidth=0.72,
               label="Q3 Harmless FP"),
        Line2D([0], [0], marker="D", linestyle="none", markersize=4.4,
               markerfacecolor=HARM_GOLD, markeredgecolor=INK_SPINE, markeredgewidth=0.62,
               label="Q3 Harm (1$\\to$0)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.986),
        ncol=6, frameon=False, fontsize=6.15, handletextpad=0.18, columnspacing=0.68,
    )

    out_pdf = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_quadrant_closed_loop.pdf")
    out_png = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_quadrant_closed_loop.png")
    out_png_2x3 = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_quadrant_closed_loop_2x3.png")
    art_png = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_quadrant_closed_loop_2x3.png")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=450)
    fig.savefig(out_png_2x3, dpi=450)
    fig.savefig(art_png, dpi=450)
    plt.close(fig)
    print("SAVED_FINAL_2X3_FIG6:", out_pdf, out_png)


if __name__ == "__main__":
    main()
