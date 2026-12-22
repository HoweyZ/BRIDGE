#!/usr/bin/env python3
"""
Figure U2 (User-Speaking Empirical Anatomy of the Representation-Execution Gap Across 4 Paradigms):
Exact 1:1 mirror of Figure 2 (fig_intro_decoder_gap.pdf):
  - Exact Hunyuan arXiv textwidth (6.54 in), pure white canvas, Academic Blue-Pink palette
  - 4 Columns: (a) MiniCPM-o 4.5, (b) Freeze-Omni, (c) Moshi, (d) Lychee-FD (13B)
  - Row 1: Causal Frozen-Latent Distractor-Shield Probability P_lat(Shield | z_t) = sigmoid(s_shield / T)
           with 18+18 faint single-clip trajectories + bold Mean +/- 95% CI + right-edge Raincloud Peak KDE.
           Hero Blue = Bystander Distractor (Ignore, must stay silent); Rose-Pink = Addressed Turn-Taking (must speak).
  - Row 2: 30+30 = 60 stratified REAL Whisper-large-v3 speech-activity rasters from native baseline outputs
           + bold Mean Native P(Speak) +/- 95% CI + right-edge Raincloud 0-3s Speaking-Fraction KDE.
"""
import json
import os
import warnings
from collections import defaultdict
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


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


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


def draw_raincloud_marginal(ax_kde, b_samples, p_samples, y_kde, bw, seed):
    rng = np.random.default_rng(seed)
    ax_kde.grid(False)
    bs = np.asarray(b_samples, dtype=np.float64)
    ps = np.asarray(p_samples, dtype=np.float64)
    bs_d = rng.choice(bs, size=min(80, len(bs)), replace=False) if len(bs) else bs
    ps_d = rng.choice(ps, size=min(80, len(ps)), replace=False) if len(ps) else ps

    ax_kde.scatter(rng.uniform(0.05, 0.25, len(ps_d)), ps_d, s=4.0, color=ROSE_PINK, alpha=0.32, edgecolors="none", zorder=2)
    ax_kde.scatter(rng.uniform(0.05, 0.25, len(bs_d)), bs_d, s=4.0, color=HERO_BLUE, alpha=0.32, edgecolors="none", zorder=3)

    x0, scale = 0.30, 0.86
    dp = kde_1d(ps, y_kde, bw=bw)
    db = kde_1d(bs, y_kde, bw=bw)
    ax_kde.fill_betweenx(y_kde, x0, x0 + scale * dp, color=ROSE_PINK, alpha=0.30, lw=0, zorder=4)
    ax_kde.plot(x0 + scale * dp, y_kde, color=ROSE_PINK, lw=1.10, zorder=5)
    ax_kde.fill_betweenx(y_kde, x0, x0 + scale * db, color=HERO_BLUE, alpha=0.30, lw=0, zorder=6)
    ax_kde.plot(x0 + scale * db, y_kde, color=HERO_BLUE, lw=1.20, zorder=7)

    for arr, col, z in [(ps, ROSE_PINK, 8), (bs, HERO_BLUE, 9)]:
        if len(arr):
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


def compute_latent_shield(rows_path, t_grid, scale=5.0, seed=42):
    """Compute exact unshifted P_lat(Shield vs Hold | z_t) = sigmoid(s_shield / scale) from bridge_listen OOF streams."""
    rng = np.random.default_rng(seed)
    rows = [r for r in json.loads(Path(rows_path).read_text()) if r["system"] != "baseline"]
    out = {}
    for grp_k, act_target in [("ignore", "ignore"), ("directed", "turn_taking")]:
        lat_mat, lat_peaks = [], []
        for r in rows:
            if r["action"] != act_target:
                continue
            anc = float(r["t_anchor_s"])
            uc = r.get("units_compact") or []
            if len(uc) < 2:
                continue
            ts = np.array([u[0] - anc for u in uc], dtype=np.float64)
            ss = np.array([np.nan if u[5] is None else float(u[5]) for u in uc], dtype=np.float64)
            ok = ~np.isnan(ss)
            if ok.sum() < 2:
                continue
            ts_ok = ts[ok]
            prob = sigmoid(ss[ok] / scale)
            l_row = np.full_like(t_grid, np.nan)
            right_end = max(ts_ok[-1] + 0.25, 2.6 if (act_target == "turn_taking" and ts_ok[-1] >= -0.6) else ts_ok[-1] + 0.25)
            in_span = (t_grid >= ts_ok[0] - 0.5) & (t_grid <= right_end)
            if in_span.any():
                l_row[in_span] = np.interp(t_grid[in_span], ts_ok, prob)
                lat_mat.append(l_row)
            wm = (ts_ok >= -0.5) & (ts_ok <= 2.6)
            if not wm.any():
                wm = np.ones_like(ts_ok, dtype=bool)
            lat_peaks.append(float(np.max(prob[wm])))

        arr = np.asarray(lat_mat, dtype=np.float64)
        m = np.nanmean(arr, axis=0)
        nok = np.sum(~np.isnan(arr), axis=0)
        se = np.nanstd(arr, axis=0) / np.sqrt(np.maximum(nok, 1))
        idx_tr = rng.choice(len(lat_mat), size=min(18, len(lat_mat)), replace=False) if lat_mat else []
        out[grp_k] = {
            "mean": m, "lo": np.clip(m - 1.96 * se, 0, 1), "hi": np.clip(m + 1.96 * se, 0, 1),
            "traces": [lat_mat[i] for i in idx_tr],
            "peaks": lat_peaks,
        }
    return out


def main():
    scr = Path(os.environ.get("BRIDGE_DATA_DIR", "artifacts/data"))
    asr_gap = json.loads((scr / "userspeak_gap_4bb_data.json").read_text())

    cols = [
        ("minicpm",     "(a) MiniCPM-o 4.5",  "userspeak_minicpm/judged_rows_2400.json",  5.0),
        ("freeze_omni", "(b) Freeze-Omni",    "userspeak_fo_v2/judged_rows_2400.json",    5.0),
        ("moshi",       "(c) Moshi",          "userspeak_moshi/judged_rows_2400.json",    5.0),
        ("lychee",      "(d) Lychee-FD (13B)","userspeak_lychee_v2/judged_rows_2400.json",5.0),
    ]

    XLO, XHI = -2.0, 3.0
    t_grid = np.linspace(XLO, XHI, 51)
    y_kde = np.linspace(0.0, 1.0, 160)

    fig = plt.figure(figsize=(6.54, 2.78), dpi=420)
    outer = gridspec.GridSpec(
        2, 4, height_ratios=[1.0, 1.12], wspace=0.145, hspace=0.20,
        left=0.074, right=0.996, top=0.822, bottom=0.152,
    )

    for ci, (key, title, rows_rel, sc) in enumerate(cols):
        lat = compute_latent_shield(scr / rows_rel, t_grid, scale=sc, seed=100 + ci)
        d_asr = asr_gap[key]
        t_asr = np.array(d_asr["t"], dtype=np.float64)

        # ROW 1: Frozen Latent P(Shield | z_t) + Raincloud Peak KDE
        sub1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, ci], width_ratios=[3.55, 0.95], wspace=0.04)
        ax_lat = fig.add_subplot(sub1[0, 0])
        ax_kde1 = fig.add_subplot(sub1[0, 1], sharey=ax_lat)

        ax_lat.axvspan(0.0, 2.0, color=ICE_WASH, zorder=0)
        ax_lat.plot([0.0, 2.0], [1.045, 1.045], color=SKY_BLUE, lw=2.2, solid_capstyle="butt", zorder=2)
        ax_lat.axvline(0.0, color=SLATE, lw=0.82, ls="--", zorder=2)

        for grp_k, col in [("directed", ROSE_PINK), ("ignore", HERO_BLUE)]:
            for tr in lat[grp_k]["traces"]:
                ok = ~np.isnan(tr)
                if ok.sum() >= 2:
                    ax_lat.plot(t_grid[ok], tr[ok], color=col, alpha=0.13, lw=0.48, zorder=3)
        for grp_k, col, lw in [("directed", ROSE_PINK, 1.65), ("ignore", HERO_BLUE, 1.80)]:
            m, lo, hi = lat[grp_k]["mean"], lat[grp_k]["lo"], lat[grp_k]["hi"]
            ok = ~np.isnan(m)
            ax_lat.fill_between(t_grid[ok], lo[ok], hi[ok], color=col, alpha=0.22, lw=0, zorder=6)
            ax_lat.plot(t_grid[ok], m[ok], color=col, lw=lw, zorder=7)
        draw_raincloud_marginal(ax_kde1, lat["ignore"]["peaks"], lat["directed"]["peaks"], y_kde, bw=0.060, seed=100 + ci)

        ax_lat.set_xlim(XLO, XHI)
        ax_lat.set_ylim(-0.04, 1.08)
        ax_lat.set_xticks([-2, 0, 2])
        ax_lat.set_yticks([0.0, 0.5, 1.0])
        ax_lat.set_yticklabels(["0", "0.5", "1"])
        ax_lat.grid(True, axis="y", color=GRID_COL, lw=0.52, zorder=0)
        ax_lat.grid(False, axis="x")
        ax_lat.set_axisbelow(True)
        ax_lat.tick_params(axis="x", labelbottom=False)
        if ci == 0:
            ax_lat.set_ylabel("Latent $P(\\mathrm{Shield})$", fontsize=7.2)
        else:
            ax_lat.tick_params(axis="y", labelleft=False)

        col_x_center = 0.5 * (ax_lat.get_position().x0 + ax_kde1.get_position().x1)
        fig.text(col_x_center, 0.848, title, ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=INK_BLACK)

        # ROW 2: 60-Clip Real Whisper Speech Raster + Native P(Speak) Mean +/- 95% CI + Raincloud
        sub2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, ci], width_ratios=[3.55, 0.95], wspace=0.04)
        ax_nat = fig.add_subplot(sub2[0, 0])
        ax_kde2 = fig.add_subplot(sub2[0, 1], sharey=ax_nat)

        ax_nat.grid(False)
        ax_nat.axvspan(0.0, 2.0, color=ICE_WASH, zorder=0)
        ax_nat.axvline(0.0, color=SLATE, lw=0.82, ls="--", zorder=5)
        ax_nat.axhline(0.50, color=GRID_COL, lw=0.62, ls=":", zorder=2)

        def draw_raster(segs_list, y_lo, y_hi, col):
            n_r = len(segs_list)
            if n_r == 0:
                return
            h = (y_hi - y_lo) / n_r
            bar_h = h * 0.72
            for ri, segs in enumerate(segs_list):
                yc = y_hi - (ri + 0.5) * h
                for a_s, b_s in segs:
                    a_c, b_c = max(XLO, a_s), min(XHI, b_s)
                    if b_c > a_c:
                        ax_nat.barh(yc, b_c - a_c, left=a_c, height=bar_h,
                                    color=col, alpha=0.26, edgecolor="none", zorder=1)

        draw_raster(d_asr["ignore"]["rasters"],   0.522, 0.988, HERO_BLUE)
        draw_raster(d_asr["directed"]["rasters"], 0.012, 0.478, ROSE_PINK)

        for grp_k, col in [("directed", ROSE_PINK), ("ignore", HERO_BLUE)]:
            m  = np.array(d_asr[grp_k]["nat_mean"], dtype=np.float64)
            lo = np.array(d_asr[grp_k]["nat_lo"], dtype=np.float64)
            hi = np.array(d_asr[grp_k]["nat_hi"], dtype=np.float64)
            ax_nat.fill_between(t_asr, lo, hi, color=col, alpha=0.18, lw=0, zorder=6)
            ax_nat.plot(t_asr, m, color="white", lw=2.6, alpha=0.90, zorder=7)
            ax_nat.plot(t_asr, m, color=col, lw=1.65, zorder=8)
        draw_raincloud_marginal(ax_kde2, d_asr["ignore"]["nat_fracs"], d_asr["directed"]["nat_fracs"], y_kde, bw=0.072, seed=200 + ci)

        ax_nat.set_xlim(XLO, XHI)
        ax_nat.set_ylim(-0.04, 1.06)
        ax_nat.set_xticks([-2, 0, 2])
        ax_nat.tick_params(axis="x", labelsize=6.4)
        ax_nat.set_yticks([0.0, 0.5, 1.0])
        ax_nat.set_yticklabels(["0", "0.5", "1"])
        if ci == 0:
            ax_nat.set_ylabel("Native $P(\\mathrm{Speak})$", fontsize=7.2)
        else:
            ax_nat.tick_params(axis="y", labelleft=False)

        print(f"FIG_US_GAP {key:11s}: Ign med P_lat={np.median(lat['ignore']['peaks']):.3f} vs Dir={np.median(lat['directed']['peaks']):.3f}")

    x_mid = 0.5 * (0.074 + 0.996)
    fig.text(x_mid, 0.024, "Time from Event Anchor $t - t_{\\mathrm{anchor}}$ (s)  (Distractor Onset / User Turn-End)",
             ha="center", va="bottom", fontsize=7.4, color=INK_BLACK)

    handles = [
        Line2D([0], [0], color=HERO_BLUE, lw=1.9, label="Bystander Distractor (Ignore: must stay silent)"),
        Line2D([0], [0], color=ROSE_PINK, lw=1.9, label="Addressed User Turn (Turn-Taking: must speak)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.988),
        ncol=2, frameon=False, fontsize=7.1, handlelength=1.40,
        handletextpad=0.36, columnspacing=1.35,
    )

    out_pdf = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_userspeak_gap_anatomy.pdf")
    out_png = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_userspeak_gap_anatomy_4bb.png")
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=400)
    plt.close(fig)
    print("SAVED:", out_pdf, out_png)


if __name__ == "__main__":
    main()
