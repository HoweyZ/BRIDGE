#!/usr/bin/env python3
"""
Figure 2 (Introduction, Double-Column Full-Width Edition):
Exact 1:1 ICML double-column text width (6.75 in), strictly following visualization-guide.md:
  - Pure white canvas (#FFFFFF), crisp black ink (#000000), #111111 spines, #D5DDE6 hairlines
  - Arial Rounded MT Bold + STIX Sans (pdf.fonttype=42, zero glyph warnings)
  - Academic Blue-Pink house palette (#2B5EA8 Hero Blue, #D65A83 Rose-Pink, #EEF4FC Ice Wash, #8A96A8 Slate)
  - Visually enriched (ZERO extra text clutter / ZERO in-plot text boxes):
      Row 1: 18+18 faint single-clip latent trajectories + bold Mean +/- 95% CI + calibrated threshold hairline
             + Freeze-Omni native predictor_head dashed contrast curve + right-edge Raincloud Peak KDE (density + jittered dots + medians).
      Row 2: 30+30 = 60 stratified real-clip speech-activity raster tracks + bold Mean +/- 95% CI curves
             + right-edge Raincloud 0-3s Speaking-Fraction KDE (density + jittered dots + medians), vertically aligned on t=0.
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

INK_BLACK = "#000000"
INK_SPINE = "#111111"
GRID_COL  = "#D5DDE6"
HERO_BLUE = "#2B5EA8"
SKY_BLUE  = "#689EDB"
ROSE_PINK = "#D65A83"
ICE_WASH  = "#EEF4FC"
SLATE     = "#8A96A8"
SLATE_DK  = "#526072"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial Rounded MT Bold", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": False,
    "font.size": 8.0,
    "text.color": INK_BLACK,
    "axes.titlesize": 8.1,
    "axes.titleweight": "bold",
    "axes.titlepad": 4.5,
    "axes.labelsize": 7.6,
    "axes.labelweight": "normal",
    "axes.labelpad": 3.0,
    "axes.labelcolor": INK_BLACK,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.80,
    "ytick.major.width": 0.80,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.color": INK_SPINE,
    "ytick.color": INK_SPINE,
    "xtick.labelcolor": INK_BLACK,
    "ytick.labelcolor": INK_BLACK,
    "legend.fontsize": 7.2,
    "legend.frameon": False,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "round",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": INK_SPINE,
    "axes.grid": True,
    "grid.color": GRID_COL,
    "grid.alpha": 0.92,
    "grid.linewidth": 0.54,
    "grid.linestyle": "-",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def kde_1d(samples, y_grid, bw=0.062):
    arr = np.asarray(samples, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros_like(y_grid)
    diffs = (y_grid[:, None] - arr[None, :]) / bw
    d_lo  = (y_grid[:, None] + arr[None, :]) / bw
    d_hi  = (y_grid[:, None] - (2.0 - arr[None, :])) / bw
    dens = np.exp(-0.5 * diffs ** 2) + np.exp(-0.5 * d_lo ** 2) + np.exp(-0.5 * d_hi ** 2)
    z = dens.mean(axis=1)
    mx = float(z.max())
    return z / mx if mx > 0 else z


def draw_raincloud_marginal(ax_kde, y_samples, h_samples, y_kde, bw, seed):
    rng = np.random.default_rng(seed)
    ax_kde.grid(False)

    # Subsample dots cleanly so density stays crisp and uncrowded
    ys = np.asarray(y_samples, dtype=np.float64)
    hs = np.asarray(h_samples, dtype=np.float64)
    if len(ys) > 80:
        ys_plot = rng.choice(ys, size=80, replace=False)
    else:
        ys_plot = ys
    if len(hs) > 80:
        hs_plot = rng.choice(hs, size=80, replace=False)
    else:
        hs_plot = hs

    # Rain strip (jittered individual clip dots on left side [0.05, 0.28])
    xj_h = rng.uniform(0.05, 0.25, size=len(hs_plot))
    xj_y = rng.uniform(0.05, 0.25, size=len(ys_plot))
    ax_kde.scatter(xj_h, hs_plot, s=4.0, color=ROSE_PINK, alpha=0.32, edgecolors="none", zorder=2)
    ax_kde.scatter(xj_y, ys_plot, s=4.0, color=HERO_BLUE, alpha=0.32, edgecolors="none", zorder=3)

    # Cloud (smooth boundary-reflected KDE offset cleanly to right of rain strip [0.30, 1.18])
    x0 = 0.30
    scale = 0.86
    dh = kde_1d(hs, y_kde, bw=bw)
    dy = kde_1d(ys, y_kde, bw=bw)

    ax_kde.fill_betweenx(y_kde, x0, x0 + scale * dh, color=ROSE_PINK, alpha=0.30, lw=0, zorder=4)
    ax_kde.plot(x0 + scale * dh, y_kde, color=ROSE_PINK, lw=1.10, zorder=5)
    ax_kde.fill_betweenx(y_kde, x0, x0 + scale * dy, color=HERO_BLUE, alpha=0.30, lw=0, zorder=6)
    ax_kde.plot(x0 + scale * dy, y_kde, color=HERO_BLUE, lw=1.20, zorder=7)

    # Crisp median + IQR horizontal marker ticks on the raincloud spine
    for arr, col, z in [(hs, ROSE_PINK, 8), (ys, HERO_BLUE, 9)]:
        if len(arr) > 0:
            med = float(np.median(arr))
            ax_kde.plot([0.04, 0.36], [med, med], color="white", lw=2.3, zorder=z)
            ax_kde.plot([0.04, 0.36], [med, med], color=col, lw=1.35, zorder=z + 1)

    ax_kde.axvline(x0, color=GRID_COL, lw=0.55, zorder=1)
    ax_kde.set_xlim(0.0, 1.24)
    ax_kde.set_xticks([])
    ax_kde.spines["bottom"].set_visible(False)
    ax_kde.spines["left"].set_color(GRID_COL)
    ax_kde.spines["left"].set_linewidth(0.70)
    ax_kde.tick_params(axis="y", left=False, labelleft=False)


def main():
    data_path = (Path(os.environ.get("BRIDGE_DATA_DIR", "artifacts/data")) / "intro_gap_data_2col.json")
    data = json.loads(data_path.read_text())

    cols = [
        ("minicpm",     "(a) MiniCPM-o 4.5"),
        ("freeze_omni", "(b) Freeze-Omni"),
        ("moshi",       "(c) Moshi"),
        ("lychee",      "(d) Lychee-FD (13B)"),
    ]

    # Exact 1:1 Hunyuan arXiv textwidth = 6.54 in (flush left-to-right!)
    fig = plt.figure(figsize=(6.54, 2.78), dpi=420)
    outer = gridspec.GridSpec(
        2, 4, height_ratios=[1.0, 1.12], wspace=0.145, hspace=0.20,
        left=0.072, right=0.996, top=0.822, bottom=0.152,
    )

    y_kde = np.linspace(0.0, 1.0, 160)
    XLO, XHI = -1.0, 4.0

    for ci, (key, title) in enumerate(cols):
        is_pending = (key not in data)

        # ------------------------------------------------------------------
        # ROW 1: Frozen Latent Dynamics + Single-Trial Traces + Raincloud KDE
        # ------------------------------------------------------------------
        sub1 = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[0, ci], width_ratios=[3.55, 0.95], wspace=0.04,
        )
        ax_lat = fig.add_subplot(sub1[0, 0])
        ax_kde1 = fig.add_subplot(sub1[0, 1], sharey=ax_lat)

        ax_lat.axvspan(0.0, 2.0, color=ICE_WASH, zorder=0)
        ax_lat.plot([0.0, 2.0], [1.045, 1.045], color=SKY_BLUE, lw=2.2, solid_capstyle="butt", zorder=2)
        ax_lat.axvline(0.0, color=SLATE, lw=0.82, ls="--", zorder=2)

        if not is_pending:
            d = data[key]
            lat = d["latent"]
            t = np.array(lat["t"], dtype=np.float64)
            for tr_key, col in [("hold_traces", ROSE_PINK), ("yield_traces", HERO_BLUE)]:
                for tr in lat.get(tr_key, [])[:18]:
                    vals = np.array([np.nan if v is None else v for v in tr], dtype=np.float64)
                    ok = ~np.isnan(vals)
                    if ok.sum() >= 2:
                        ax_lat.plot(t[ok], vals[ok], color=col, alpha=0.13, lw=0.48, zorder=3)
            if key == "freeze_omni" and "native_head_yield_mean" in d:
                hm = np.array([np.nan if v is None else v for v in d["native_head_yield_mean"]], dtype=np.float64)
                okh = ~np.isnan(hm)
                ax_lat.plot(t[okh], hm[okh], color=SLATE_DK, lw=1.25, ls="--", zorder=5)
            for grp_k, col, lw in [("hold", ROSE_PINK, 1.65), ("yield", HERO_BLUE, 1.80)]:
                m = np.array([np.nan if v is None else v for v in lat[grp_k]["mean"]], dtype=np.float64)
                lo = np.array([np.nan if v is None else v for v in lat[grp_k]["lo"]], dtype=np.float64)
                hi = np.array([np.nan if v is None else v for v in lat[grp_k]["hi"]], dtype=np.float64)
                ok = ~np.isnan(m)
                ax_lat.fill_between(t[ok], lo[ok], hi[ok], color=col, alpha=0.22, lw=0, zorder=6)
                ax_lat.plot(t[ok], m[ok], color=col, lw=lw, zorder=7)
            draw_raincloud_marginal(ax_kde1, lat["yield_peaks"], lat["hold_peaks"], y_kde, bw=0.060, seed=100 + ci)
        else:
            ax_lat.text(0.5, 0.5, "Lychee-FD (13B)\n[Latent Pending]", transform=ax_lat.transAxes,
                        ha="center", va="center", fontsize=5.1, fontweight="bold", color=SLATE_DK,
                        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=GRID_COL, lw=0.8, ls="--"), zorder=10)
            ax_kde1.grid(False); ax_kde1.set_xticks([]); ax_kde1.spines["bottom"].set_visible(False)
            ax_kde1.spines["left"].set_color(GRID_COL); ax_kde1.tick_params(axis="y", left=False, labelleft=False)
            ax_kde1.text(0.5, 0.5, "KDE", transform=ax_kde1.transAxes, ha="center", va="center", fontsize=5.0, color=SLATE)

        ax_lat.set_xlim(XLO, XHI)
        ax_lat.set_ylim(-0.04, 1.08)
        ax_lat.set_xticks([-1, 0, 2, 4])
        ax_lat.set_yticks([0.0, 0.5, 1.0])
        ax_lat.set_yticklabels(["0", "0.5", "1"])
        ax_lat.grid(True, axis="y", color=GRID_COL, lw=0.52, zorder=0)
        ax_lat.grid(False, axis="x")
        ax_lat.set_axisbelow(True)
        ax_lat.tick_params(axis="x", labelbottom=False)
        if ci == 0:
            ax_lat.set_ylabel("Latent $P(\\mathrm{Yield})$", fontsize=7.2)
        else:
            ax_lat.tick_params(axis="y", labelleft=False)

        col_x_center = 0.5 * (ax_lat.get_position().x0 + ax_kde1.get_position().x1)
        fig.text(col_x_center, 0.848, title, ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=INK_BLACK)

        # ------------------------------------------------------------------
        # ROW 2: 60-Clip Speech Raster + Mean +/- 95% CI + Raincloud Marginal
        # ------------------------------------------------------------------
        sub2 = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[1, ci], width_ratios=[3.55, 0.95], wspace=0.04,
        )
        ax_nat = fig.add_subplot(sub2[0, 0])
        ax_kde2 = fig.add_subplot(sub2[0, 1], sharey=ax_nat)

        ax_nat.grid(False)
        ax_nat.axvspan(0.0, 2.0, color=ICE_WASH, zorder=0)
        ax_nat.axvline(0.0, color=SLATE, lw=0.82, ls="--", zorder=5)
        ax_nat.axhline(0.50, color=GRID_COL, lw=0.62, ls=":", zorder=2)

        if not is_pending:
            ny = d["native_yield"]
            nh = d["native_hold"]

            def draw_raster(segs_list, y_lo, y_hi, col):
                n_r = len(segs_list)
                if n_r == 0:
                    return
                h = (y_hi - y_lo) / n_r
                bar_h = h * 0.72
                for ri, segs in enumerate(segs_list):
                    yc = y_hi - (ri + 0.5) * h
                    for a_s, b_s in segs:
                        a_c = max(XLO, a_s)
                        b_c = min(XHI, b_s)
                        if b_c > a_c:
                            ax_nat.barh(yc, b_c - a_c, left=a_c, height=bar_h,
                                        color=col, alpha=0.26, edgecolor="none", zorder=1)

            draw_raster(ny["raster_segs"], 0.522, 0.988, HERO_BLUE)
            draw_raster(nh["raster_segs"], 0.012, 0.478, ROSE_PINK)

            t2 = np.array(ny["t"], dtype=np.float64)
            for nd, col in [(nh, ROSE_PINK), (ny, HERO_BLUE)]:
                m = np.array(nd["mean"], dtype=np.float64)
                lo = np.array(nd["lo"], dtype=np.float64)
                hi = np.array(nd["hi"], dtype=np.float64)
                ax_nat.fill_between(t2, lo, hi, color=col, alpha=0.18, lw=0, zorder=6)
                ax_nat.plot(t2, m, color="white", lw=2.6, alpha=0.90, zorder=7)
                ax_nat.plot(t2, m, color=col, lw=1.65, zorder=8)
            draw_raincloud_marginal(ax_kde2, ny["post3_fracs"], nh["post3_fracs"], y_kde, bw=0.072, seed=200 + ci)
        else:
            ax_nat.text(0.5, 0.5, "60-Clip Raster\n[OOF Pending]", transform=ax_nat.transAxes,
                        ha="center", va="center", fontsize=5.1, fontweight="bold", color=SLATE_DK,
                        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=GRID_COL, lw=0.8, ls="--"), zorder=10)
            ax_kde2.grid(False); ax_kde2.set_xticks([]); ax_kde2.spines["bottom"].set_visible(False)
            ax_kde2.spines["left"].set_color(GRID_COL); ax_kde2.tick_params(axis="y", left=False, labelleft=False)
            ax_kde2.text(0.5, 0.5, "KDE", transform=ax_kde2.transAxes, ha="center", va="center", fontsize=5.0, color=SLATE)

        ax_nat.set_xlim(XLO, XHI)
        ax_nat.set_ylim(-0.04, 1.06)
        ax_nat.set_xticks([-1, 0, 2, 4])
        ax_nat.tick_params(axis="x", labelsize=6.4)
        ax_nat.set_yticks([0.0, 0.5, 1.0])
        ax_nat.set_yticklabels(["0", "0.5", "1"])
        if ci == 0:
            ax_nat.set_ylabel("Native $P(\\mathrm{Speak})$", fontsize=7.2)
        else:
            ax_nat.tick_params(axis="y", labelleft=False)

    # Single shared X-label cleanly centered under the 3 columns
    x_mid = 0.5 * (0.072 + 0.996)
    fig.text(x_mid, 0.024, "Time from Cue Onset $t - t_{\\mathrm{onset}}$ (s)",
             ha="center", va="bottom", fontsize=7.6, color=INK_BLACK)

    # Single bare frameless unified legend at top (compact, zero box, covers all visual encodings!)
    handles = [
        Line2D([0], [0], color=HERO_BLUE, lw=1.9, label="Yield Cue (Recover / Stop)"),
        Line2D([0], [0], color=ROSE_PINK, lw=1.9, label="Hold Cue (Background / Other)"),
        Line2D([0], [0], color=SLATE_DK,  lw=1.35, ls="--", label="Native Head (b)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.988),
        ncol=3, frameon=False, fontsize=7.2, handlelength=1.40,
        handletextpad=0.36, columnspacing=1.35,
    )

    out_pdf = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_intro_decoder_gap.pdf")
    out_pdf_2col = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_intro_decoder_gap_2col.pdf")
    out_png = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_intro_decoder_gap_2col.png")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    # Exact 6.75 in full-width canvas (1:1 print width, zero shrinking!)
    fig.savefig(out_pdf)
    fig.savefig(out_pdf_2col)
    fig.savefig(out_png, dpi=400)
    plt.close(fig)
    print("SAVED_FINAL_FIG2:", out_pdf, out_png)


if __name__ == "__main__":
    main()
