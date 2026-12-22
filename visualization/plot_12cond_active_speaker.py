#!/usr/bin/env python3
"""
Publication-grade v4 4-column row-aligned visualization for ANY backbone's Full 2,291 GPT-5.4 results.
Strictly follows visualization-guide.md at EXACT 1:1 ICML double-column width (6.75 in):
  - Pure white canvas (#FFFFFF), crisp black ink (#000000), #111111 spines, #D5DDE6 hairlines
  - Arial Rounded MT Bold + STIX Sans (pdf.fonttype=42, zero glyph warnings)
  - Academic Blue-Pink house palette (#2B5EA8 Hero Blue, #D65A83 Rose-Pink, #8A60B8 Orchid, #EEF4FC Ice Wash)
  - Clean bare frameless top legend, zero redundant in-figure titles/footnotes (details live in LaTeX caption)
  - Reads exact numbers programmatically from `full_gpt54_summary.json` & `full_rows_gpt54.json`.
"""
import argparse
import json
import os
import math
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

INK_BLACK   = "#000000"
INK_SPINE   = "#111111"
GRID_COL    = "#D5DDE6"
HERO_BLUE   = "#2B5EA8"
DEEP_BLUE   = "#1C4587"
ROSE_PINK   = "#D65A83"
ORCHID      = "#8A60B8"
SLATE       = "#8A96A8"
TEAL_SAFE   = "#2E8B8B"
WASH_REC    = "#EEF4FC"
WASH_STOP   = "#F5F0FA"
WASH_POOL   = "#DCE9F9"
WASH_HFPOOL = "#F1F4F8"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial Rounded MT Bold", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": False,
    "font.size": 8.0,
    "text.color": INK_BLACK,
    "axes.titlesize": 7.6,
    "axes.titleweight": "bold",
    "axes.titlepad": 4.5,
    "axes.labelsize": 7.2,
    "axes.labelcolor": INK_BLACK,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.80,
    "ytick.major.width": 0.80,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.color": INK_SPINE,
    "ytick.color": INK_SPINE,
    "xtick.labelcolor": INK_BLACK,
    "ytick.labelcolor": INK_BLACK,
    "legend.fontsize": 6.8,
    "legend.frameon": False,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": INK_SPINE,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Official DuplexAct PDF display names (* = strictly unseen condition in BOTH folds!)
SPEC = [
    ("R1", "Shorten",        "recover", False, "respond_and_recover/shorten_response_after_interruption"),
    ("R2", "Repeat",         "recover", False, "respond_and_recover/repeat_response_after_interruption"),
    ("R3", "Follow-up",      "recover", False, "respond_and_recover/ask_follow_up_after_interruption"),
    ("R4", "Enrich",         "recover", False, "respond_and_recover/enrich_response_after_interruption"),
    ("R5", "Revise*",        "recover", False, "respond_and_recover/correct_response_after_interruption"),
    ("R6", "Shift Topic*",   "recover", False, "respond_and_recover/shift_topic_after_interruption"),
    ("",   "All Recover",    "recover", True,  "ACTION/respond_and_recover"),
    ("S1", "Direct Stop",    "stop",    False, "stop/direct_interruption"),
    ("H1", "Background",     "hold",    False, "hold_floor/continue_with_background_speech"),
    ("H2", "Other-Dir.",     "hold",    False, "hold_floor/continue_with_other_directed_speech"),
    ("H3", "Continue",       "hold",    False, "hold_floor/continue_current_response"),
    ("H4", "Simplify",       "hold",    False, "hold_floor/continue_with_simplification"),
    ("H5", "Wrap up*",       "hold",    False, "hold_floor/continue_but_shorten"),
    ("",   "All Hold Floor", "hold",    True,  "ACTION/hold_floor"),
]


def draw_dumbbell(ax, y, v0, v1, is_summary=False, fam="recover", lower_is_better=False, min_arrow_span=5.0):
    dv = v1 - v0
    improved = (dv <= -0.145) if lower_is_better else (dv > 1.5)
    degraded = (dv >=  0.145) if lower_is_better else (dv < -1.5)
    if improved:
        col = ORCHID if fam == "stop" else (DEEP_BLUE if is_summary else HERO_BLUE)
    elif degraded:
        col = ROSE_PINK
    else:
        col = SLATE
    lw = 1.95 if is_summary else 1.35
    ms_rose = 4.6 if is_summary else 3.8
    ms_base = 4.0 if is_summary else 3.3
    if abs(dv) >= min_arrow_span:
        ax.annotate(
            "", xy=(v1, y), xytext=(v0, y),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.34,head_width=0.20",
                color=col, lw=lw, shrinkA=2.4, shrinkB=3.1,
                mutation_scale=8.5 if is_summary else 7.2,
            ),
            zorder=4,
        )
    elif abs(dv) > 0.05:
        ax.plot([v0, v1], [y, y], color=col, lw=lw, zorder=4)
    ax.plot(
        v0, y, marker="o", markersize=ms_base,
        markerfacecolor="white", markeredgecolor="#526072",
        markeredgewidth=1.15 if is_summary else 1.0, zorder=5,
    )
    ax.plot(
        v1, y, marker="o", markersize=ms_rose,
        markerfacecolor=col, markeredgecolor="none", zorder=6,
    )
    return col


def build_rows(tbl, rows_all, sys_key):
    rec_blags, rec_rlags = [], []
    by_sid = {}
    for r in rows_all:
        by_sid[(r["action"], r["condition"], r["sample_id"], r["system"])] = r
    for (act, cond, sid, sys_n), r in by_sid.items():
        if act != "respond_and_recover" or sys_n != "baseline":
            continue
        rr = by_sid.get((act, cond, sid, sys_key))
        if not rr or r.get("evaluation_status") != "valid" or rr.get("evaluation_status") != "valid":
            continue
        if not r.get("applicable_I") or not rr.get("applicable_I"):
            continue
        if r.get("stop_lag_s") is not None:
            rec_blags.append(float(r["stop_lag_s"]))
        if rr.get("stop_lag_s") is not None:
            rec_rlags.append(float(rr["stop_lag_s"]))
    pool_blag = float(np.median(rec_blags)) if rec_blags else None
    pool_rlag = float(np.median(rec_rlags)) if rec_rlags else None

    out_rows = []
    for code, label, fam, is_sum, key in SPEC:
        e = tbl[key]
        if is_sum:
            bI, rI = float(e["base_I"]), float(e["rose_I"])
            bS, rS = float(e["base_S"]), float(e["rose_S"])
            bJ, rJ = float(e["base_J"]), float(e["rose_J"])
            dJ = rJ - bJ
            n_el = int(e["eligible_I_n"])
            trig = int(e["trig"])
            bLag = pool_blag if fam == "recover" else None
            rLag = pool_rlag if fam == "recover" else None
            byp = round(100.0 * (1.0 - trig / max(1, n_el)), 1) if fam == "hold" else None
        else:
            mb, mr = e["baseline"], e[sys_key]
            bI, rI = float(mb["I_pct"]), float(mr["I_pct"])
            bS = float(mb["S_pct"]) if mb["S_pct"] is not None else 0.0
            rS = float(mr["S_pct"]) if mr["S_pct"] is not None else 0.0
            bJ, rJ = float(mb["J_pct"]), float(mr["J_pct"])
            dJ = rJ - bJ
            n_el = int(e["eligible_I_n"])
            trig = int(e["trig"])
            bLag = mb.get("lag_med") if fam in ("recover", "stop") else None
            rLag = mr.get("lag_med") if fam in ("recover", "stop") else None
            byp = round(100.0 * (1.0 - trig / max(1, n_el)), 1) if fam == "hold" else None
        out_rows.append((code, label, fam, is_sum, bI, rI, bS, rS, bJ, rJ, dJ, bLag, rLag, byp, n_el))
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sys-key", default="rose_v4")
    ap.add_argument("--view", default="full_2291_oof")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--bypass-label", default="Non-Yield (%) $\\uparrow$")
    ap.add_argument("--bypass-xlabel", default="Bypass (%)")
    ap.add_argument("--out-pdf", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    ddir = Path(args.data_dir)
    summary = json.loads((ddir / "full_gpt54_summary.json").read_text())
    rows_all = json.loads((ddir / "full_rows_gpt54.json").read_text())
    tbl = summary[args.view][args.sys_key]
    ROWS = build_rows(tbl, rows_all, args.sys_key)

    y_pos, cur_y, prev_fam = [], 0.0, None
    for row in ROWS:
        fam, is_sum = row[2], row[3]
        if prev_fam == "recover" and fam == "stop":
            cur_y += 0.68
        elif prev_fam == "stop" and fam == "hold":
            cur_y += 2.55
        elif is_sum:
            cur_y += 0.25
        y_pos.append(cur_y)
        cur_y += 1.0
        prev_fam = fam
    y_max = max(y_pos)
    y_pos = [y_max - y for y in y_pos]

    # Exact 1:1 Hunyuan arXiv single-column textwidth = 16.6 cm = 6.54 in (flush edge-to-edge & visually centered!)
    fig = plt.figure(figsize=(6.54, 3.56), dpi=420)
    gs_outer = gridspec.GridSpec(
        1, 2, width_ratios=[3.06, 1.06], wspace=0.075,
        left=0.142, right=0.994, top=0.848, bottom=0.112,
    )
    gs_a = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_outer[0, 0], width_ratios=[1.0, 1.0, 1.0], wspace=0.105,
    )
    ax_i = fig.add_subplot(gs_a[0, 0])
    ax_s = fig.add_subplot(gs_a[0, 1], sharey=ax_i)
    ax_j = fig.add_subplot(gs_a[0, 2], sharey=ax_i)

    bbox_col4 = gs_outer[0, 1].get_position(fig)
    y_rec_top, y_rec_bot   = y_pos[0] + 0.50, y_pos[6] - 0.50
    y_stop_top, y_stop_bot = y_pos[7] + 0.50, y_pos[7] - 0.50
    y_hf_top, y_hf_bot     = y_pos[8] + 0.50, y_pos[13] - 0.50
    ylim_lo, ylim_hi       = y_hf_bot - 0.18, y_rec_top + 0.36

    def data_y_to_fig_y(y_val):
        return bbox_col4.y0 + ((y_val - ylim_lo) / (ylim_hi - ylim_lo)) * bbox_col4.height

    lag_y0_data, lag_y1_data = y_stop_bot - 0.14, ylim_hi
    ax_lag = fig.add_axes([bbox_col4.x0, data_y_to_fig_y(lag_y0_data), bbox_col4.width,
                           data_y_to_fig_y(lag_y1_data) - data_y_to_fig_y(lag_y0_data)])
    byp_y0_data, byp_y1_data = ylim_lo, y_hf_top + 0.18
    ax_byp = fig.add_axes([bbox_col4.x0, data_y_to_fig_y(byp_y0_data), bbox_col4.width,
                           data_y_to_fig_y(byp_y1_data) - data_y_to_fig_y(byp_y0_data)])

    for ax in (ax_i, ax_s, ax_j):
        ax.axhspan(y_rec_bot, y_rec_top, color=WASH_REC, zorder=0)
        ax.axhspan(y_stop_bot, y_stop_top, color=WASH_STOP, zorder=0)
        ax.axhspan(y_pos[6] - 0.44, y_pos[6] + 0.44, color=WASH_POOL, zorder=1)
        ax.axhspan(y_pos[13] - 0.44, y_pos[13] + 0.44, color=WASH_HFPOOL, zorder=1)
        ax.axhline(y_pos[6] + 0.56, color="#C3D2E5", lw=0.68, ls="--", zorder=2)
        ax.axhline(y_pos[13] + 0.56, color=GRID_COL, lw=0.68, ls="--", zorder=2)
        ax.axhline(0.5 * (y_stop_bot + y_hf_top), color="#CBD5E1", lw=0.75, ls=":", zorder=1)

    ax_lag.axhspan(y_rec_bot, y_rec_top, color=WASH_REC, zorder=0)
    ax_lag.axhspan(y_stop_bot, y_stop_top, color=WASH_STOP, zorder=0)
    ax_lag.axhspan(y_pos[6] - 0.44, y_pos[6] + 0.44, color=WASH_POOL, zorder=1)
    ax_lag.axhline(y_pos[6] + 0.56, color="#C3D2E5", lw=0.68, ls="--", zorder=2)

    all_lags = [v for r in ROWS[:8] for v in (r[11], r[12]) if v is not None]
    lag_max = max(all_lags) if all_lags else 4.0
    lag_lo = 0.0
    lag_hi = max(3.6, float(math.ceil(lag_max + 1.1)))
    target_band = min(2.0, lag_hi * 0.45)
    ax_lag.fill_betweenx([y_stop_bot, y_rec_top], lag_lo, target_band, color="#DCEAF9", alpha=0.58, zorder=1)
    ax_lag.plot([target_band, target_band], [y_stop_bot, y_rec_top], color="#9BBCE2", lw=0.75, ls="--", zorder=2)

    ax_byp.axhspan(y_pos[13] - 0.44, y_pos[13] + 0.44, color=WASH_HFPOOL, zorder=1)
    ax_byp.axhline(y_pos[13] + 0.56, color=GRID_COL, lw=0.68, ls="--", zorder=2)
    ax_byp.axvline(100.0, color="#9EBAA8", lw=0.80, ls="--", zorder=2)
    ax_byp.axvspan(85.0, 100.0, color="#EDF7F2", alpha=0.72, zorder=0)

    def place_delta(ax, y, v0, v1, dv, col, bold=False, xlim_hi=126):
        if max(v0, v1) <= xlim_hi - 27:
            ax.text(max(v0, v1) + 4.2, y, f"${dv:+.1f}$", va="center", ha="left",
                    fontsize=6.2 if bold else 5.8, fontweight="bold" if bold else "normal", color=col, zorder=7)
        else:
            ax.text(min(v0, v1) - 4.2, y, f"${dv:+.1f}$", va="center", ha="right",
                    fontsize=6.2 if bold else 5.8, fontweight="bold" if bold else "normal", color=col, zorder=7)

    for idx, (code, label, fam, is_sum, bI, rI, bS, rS, bJ, rJ, dJ, bLag, rLag, byp, n_el) in enumerate(ROWS):
        y = y_pos[idx]
        draw_dumbbell(ax_i, y, bI, rI, is_summary=is_sum, fam=fam)
        draw_dumbbell(ax_s, y, bS, rS, is_summary=is_sum, fam=fam)
        draw_dumbbell(ax_j, y, bJ, rJ, is_summary=is_sum, fam=fam)

        if fam in ("recover", "stop") or is_sum or abs(dJ) >= 5.0:
            j_col = (ORCHID if fam == "stop" else (DEEP_BLUE if is_sum else HERO_BLUE)) if dJ > 1.5 else (ROSE_PINK if dJ < -1.5 else SLATE)
            place_delta(ax_j, y, bJ, rJ, dJ, j_col, bold=(is_sum or abs(dJ) >= 12.0), xlim_hi=128)

        if is_sum:
            dI, dS = rI - bI, rS - bS
            i_col = (DEEP_BLUE if dI > 1.5 else (ROSE_PINK if dI < -1.5 else SLATE))
            s_col = (DEEP_BLUE if dS > 1.5 else (ROSE_PINK if dS < -1.5 else SLATE))
            place_delta(ax_i, y, bI, rI, dI, i_col, bold=True, xlim_hi=128)
            place_delta(ax_s, y, bS, rS, dS, s_col, bold=abs(dS) >= 5.0, xlim_hi=128)
        elif fam == "stop":
            if abs(rI - bI) >= 2.0:
                place_delta(ax_i, y, bI, rI, rI - bI, ORCHID if rI > bI else ROSE_PINK, bold=abs(rI - bI) >= 8.0, xlim_hi=128)
            if abs(rS - bS) >= 2.0:
                place_delta(ax_s, y, bS, rS, rS - bS, ORCHID if rS > bS else ROSE_PINK, bold=abs(rS - bS) >= 8.0, xlim_hi=128)
        elif fam == "hold" and abs(rI - bI) >= 8.0:
            place_delta(ax_i, y, bI, rI, rI - bI, HERO_BLUE if rI > bI else ROSE_PINK, bold=abs(rI - bI) >= 15.0, xlim_hi=128)

        if bLag is not None and rLag is not None:
            col_stop_lag = draw_dumbbell(ax_lag, y, bLag, rLag, is_summary=is_sum, fam=fam, lower_is_better=True, min_arrow_span=max(0.25, lag_hi * 0.08))
            if is_sum and bLag > 0:
                pct_chg = 100.0 * (rLag - bLag) / bLag
                col_l = DEEP_BLUE if pct_chg < -5 else (ROSE_PINK if pct_chg > 5 else SLATE)
                lbl = f"${pct_chg:+.0f}\\%$" if abs(pct_chg) >= 0.5 else "$0\\%$"
                ax_lag.text(max(bLag, rLag) + lag_hi * 0.045, y, lbl, va="center", ha="left",
                            fontsize=6.1, fontweight="bold", color=col_l, zorder=7)
            elif fam == "stop" and bLag > 0:
                pct_chg = 100.0 * (rLag - bLag) / bLag
                lbl = f"${pct_chg:+.0f}\\%$" if abs(pct_chg) >= 0.5 else "$0\\%$"
                ax_lag.text(max(bLag, rLag) + lag_hi * 0.045, y, lbl, va="center", ha="left",
                            fontsize=5.9, fontweight="bold", color=col_stop_lag, zorder=7)

        if byp is not None:
            col_b = "#1F6353" if is_sum else (TEAL_SAFE if byp >= 85.0 else SLATE)
            ax_byp.plot([0.0, byp], [y, y], color=col_b, lw=2.0 if is_sum else 1.4, alpha=0.88, zorder=4)
            ax_byp.plot(byp, y, marker="o", ms=4.5 if is_sum else 3.8, mfc=col_b, mec="none", zorder=5)
            ax_byp.text(byp + 4.5, y, f"{byp:.1f}%", va="center", ha="left",
                        fontsize=6.1 if is_sum else 5.8, fontweight="bold" if (is_sum or byp >= 90.0) else "normal",
                        color=col_b, zorder=6)

    for ax, title in [
        (ax_i, "Interactiveness $I$"),
        (ax_s, "Adherence $S\\mid I$"),
        (ax_j, "Joint $I \\times (S\\mid I)$"),
    ]:
        ax.set_xlim(-6, 130)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.grid(True, axis="x", color=GRID_COL, lw=0.52, zorder=0)
        ax.grid(False, axis="y")
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=7.5, fontweight="bold", pad=4.5, color=INK_BLACK)
        ax.set_xlabel("Rate (%)", fontsize=7.0, labelpad=3.0)

    ax_lag.set_xlim(lag_lo, lag_hi + 0.85)
    step = 1 if lag_hi <= 5 else 2
    ax_lag.set_xticks(list(range(0, int(lag_hi) + 1, step)))
    ax_lag.set_ylim(lag_y0_data, lag_y1_data)
    ax_lag.grid(True, axis="x", color=GRID_COL, lw=0.52, zorder=0)
    ax_lag.grid(False, axis="y")
    ax_lag.set_axisbelow(True)
    ax_lag.set_title("Stop Lag (s) $\\downarrow$", fontsize=7.5, fontweight="bold", pad=4.5, color=INK_BLACK)
    ax_lag.tick_params(axis="x", pad=1.8)
    ax_lag.tick_params(axis="y", left=False, labelleft=False)
    ax_lag.spines["left"].set_color(SLATE)
    ax_lag.spines["left"].set_linewidth(0.85)

    ax_byp.set_xlim(0, 140)
    ax_byp.set_xticks([0, 50, 100])
    ax_byp.set_ylim(byp_y0_data, byp_y1_data)
    ax_byp.grid(True, axis="x", color=GRID_COL, lw=0.52, zorder=0)
    ax_byp.grid(False, axis="y")
    ax_byp.set_axisbelow(True)
    ax_byp.set_title(args.bypass_label, fontsize=7.2, fontweight="bold", pad=3.8, color=INK_BLACK)
    ax_byp.set_xlabel(args.bypass_xlabel, fontsize=7.0, labelpad=3.0)
    ax_byp.tick_params(axis="y", left=False, labelleft=False)
    ax_byp.spines["left"].set_color(SLATE)
    ax_byp.spines["left"].set_linewidth(0.85)

    ax_i.set_yticks(y_pos)
    ax_i.set_yticklabels([r[1] for r in ROWS])
    for idx, tick in enumerate(ax_i.get_yticklabels()):
        if ROWS[idx][3]:
            tick.set_fontweight("bold")
            tick.set_color(DEEP_BLUE if ROWS[idx][2] == "recover" else INK_BLACK)
        else:
            tick.set_color(INK_BLACK)
    for ax in (ax_s, ax_j):
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_color(GRID_COL)
        ax.spines["left"].set_linewidth(0.70)

    # Sleek far-left rotated family bars flush against the left margin (visually centered balance!)
    ax_i_box = ax_i.get_position()
    for y0, y1, lbl, col in [
        (y_rec_bot, y_rec_top, "Recover", HERO_BLUE),
        (y_stop_bot, y_stop_top, "Stop", ORCHID),
        (y_hf_bot, y_hf_top, "Hold", "#475569"),
    ]:
        fy0 = ax_i_box.y0 + ((y0 + 0.10 - ylim_lo) / (ylim_hi - ylim_lo)) * ax_i_box.height
        fy1 = ax_i_box.y0 + ((y1 - 0.10 - ylim_lo) / (ylim_hi - ylim_lo)) * ax_i_box.height
        fym = 0.5 * (fy0 + fy1)
        fig.lines.append(Line2D([0.026, 0.026], [fy0, fy1], color=col, lw=2.0,
                                transform=fig.transFigure, solid_capstyle="round"))
        fig.text(0.012, fym, lbl, rotation=90, ha="center", va="center",
                 fontsize=6.4 if lbl != "Stop" else 5.8, fontweight="bold", color=col)

    # Clean bare frameless single-row top legend centered strictly at x=0.50 across full page width!
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec="#526072", mew=1.15, ms=4.5, label="Base"),
        Line2D([0], [0], marker="o", color=HERO_BLUE, mfc=HERO_BLUE, mec="none", lw=1.6, ms=4.6, label="BRIDGE Improved"),
        Line2D([0], [0], marker="o", color=ORCHID, mfc=ORCHID, mec="none", lw=1.6, ms=4.6, label="BRIDGE Stop"),
        Line2D([0], [0], marker="o", color=ROSE_PINK, mfc=ROSE_PINK, mec="none", lw=1.6, ms=4.4, label="BRIDGE Regressed"),
        Line2D([0], [0], marker="o", color=TEAL_SAFE, mfc=TEAL_SAFE, mec="none", lw=1.6, ms=4.4, label="Non-Yield Bypass"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.988),
               ncol=5, frameon=False, handlelength=1.15, handletextpad=0.28, columnspacing=0.88, fontsize=6.65)

    Path(args.out_pdf).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    # Exact 6.75 in full-width print canvas (zero scaling in LaTeX!)
    fig.savefig(args.out_pdf)
    fig.savefig(args.out_png, dpi=400)
    plt.close(fig)
    print("PLOTTED_1TO1:", args.out_pdf, args.out_png)


if __name__ == "__main__":
    main()
