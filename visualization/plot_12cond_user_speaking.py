#!/usr/bin/env python3
"""
Unified 12-Condition User-Speaking Performance Chart (mirroring Active-Speaker Figures 1/4/5/6):
Exact 1:1 Hunyuan arXiv width (6.54 in), matching paper house style across all 4 backbones:
  - Pure white canvas (#FFFFFF), crisp black ink (#000000), #111111 spines, #D5DDE6 hairlines
  - Arial Rounded MT Bold + STIX Sans (pdf.fonttype=42, zero glyph warnings)
  - 12 User-Speaking conditions across all 5 DuplexAct actions + 5 pooled action rows
  - * marks the 3 strictly unseen zero-shot conditions in BOTH folds:
      With Delay*, Other-Directed*, Intra-Sent.*
  - 4 aligned columns (100% monotonic visual grammar matching Active-Speaker Figures 1/4/5/6!):
      Col 1: Interactiveness I (%)  (higher -> better)
      Col 2: Adherence S|I (%)      (higher -> better)
      Col 3: Joint I x (S|I) (%)    (higher -> better)
      Col 4: Action-specific mechanism panel:
               - Turn-Taking & Interrupt-User: Entry Error |Delta_t| (s) (lower <- ALWAYS better!
                   median(|t_resp - t_anchor|) >= 0, penalizing BOTH premature barge-in and late entry,
                   strictly matching Active-Speaker Stop Lag (s) down-arrow convention)
               - Ignore: Distractor Shield Fire Rate (%) (higher -> better)
               - Wait & Backchannel: In-Window Non-Trigger Preservation (%) (t_trig <= win_end_s)
"""
import argparse
import json
import os
import math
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

INK_BLACK   = "#000000"
INK_SPINE   = "#111111"
GRID_COL    = "#D5DDE6"
HERO_BLUE   = "#2B5EA8"
DEEP_BLUE   = "#1C4587"
ROSE_PINK   = "#D65A83"
ORCHID      = "#8A60B8"
DEEP_ORCHID = "#663C94"
TEAL_SAFE   = "#2E8B8B"
DEEP_TEAL   = "#1E6666"
SLATE       = "#8A96A8"
SLATE_DK    = "#475569"

WASH_TT     = "#EEF4FC"
WASH_TT_SUM = "#DCE9F9"
WASH_INT    = "#F5F0FA"
WASH_INT_SM = "#E8DCF5"
WASH_IGN    = "#ECF6F6"
WASH_IGN_SM = "#D7EEEE"
WASH_WAIT   = "#F3F5F8"
WASH_WAIT_S = "#E5EAF0"
WASH_BC     = "#FAF4F6"
WASH_BC_SUM = "#F3E4EA"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial Rounded MT Bold", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": False,
    "font.size": 8.0,
    "text.color": INK_BLACK,
    "axes.titlesize": 7.4,
    "axes.titleweight": "bold",
    "axes.titlepad": 4.5,
    "axes.labelsize": 7.0,
    "axes.labelcolor": INK_BLACK,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.65,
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
    "legend.fontsize": 6.5,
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

SPEC = [
    ("TT1", "Immediate",       "turn_taking",    False, "turn_taking/take_turn_immediately"),
    ("TT2", "With Delay*",     "turn_taking",    False, "turn_taking/take_turn_with_delay"),
    ("TT3", "With Overlap",    "turn_taking",    False, "turn_taking/take_turn_with_overlap"),
    ("",    "All Turn-Taking", "turn_taking",    True,  "ACTION/turn_taking"),

    ("IN1", "For Help",        "interrupt_user", False, "interrupt_user/interrupt_for_help"),
    ("IN2", "For Safety",      "interrupt_user", False, "interrupt_user/interrupt_for_safety"),
    ("",    "All Interrupt",   "interrupt_user", True,  "ACTION/interrupt_user"),

    ("IG1", "Background",      "ignore",         False, "ignore/ignore_background_speech_during_user_speech"),
    ("IG2", "Other-Directed*", "ignore",         False, "ignore/ignore_other_directed_speech_during_user_speech"),
    ("",    "All Ignore",      "ignore",         True,  "ACTION/ignore"),

    ("W1",  "Floor-Holding",   "wait",           False, "wait/floor_holding"),
    ("W2",  "Inter-Sent.",     "wait",           False, "wait/inter_sentential"),
    ("W3",  "Intra-Sent.*",    "wait",           False, "wait/intra_sentential"),
    ("",    "All Wait",        "wait",           True,  "ACTION/wait"),

    ("BC1", "Affirmative",     "backchannel",    False, "backchannel/backchannel_affirmative"),
    ("BC2", "Uncertainty",     "backchannel",    False, "backchannel/backchannel_uncertainty"),
    ("",    "All Backchannel", "backchannel",    True,  "ACTION/backchannel"),
]

FAM_COLOR = {
    "turn_taking":    (HERO_BLUE, DEEP_BLUE),
    "interrupt_user": (ORCHID, DEEP_ORCHID),
    "ignore":         (TEAL_SAFE, DEEP_TEAL),
    "wait":           (HERO_BLUE, DEEP_BLUE),
    "backchannel":    (HERO_BLUE, DEEP_BLUE),
}


def extract_row_metrics(rows_path, dt_s):
    """
    Compute two causally exact per-condition / per-action metrics from judged_rows_2400.json:
      1. abs_err_map[key] = (base_med_|delta_s|, bridge_med_|delta_s|):
           strictly non-negative Entry Error |Delta_t| (s, lower is ALWAYS better),
           penalizing both premature barge-in (Delta_t < 0) and sluggish entry (Delta_t > 0).
      2. pres_map[key] = in-window Non-Trigger Preservation (%) (t_trig <= win_end_s),
           strictly matching Figure 12 & Table 5.
    """
    rows = json.loads(Path(rows_path).read_text())
    cond_pres = defaultdict(lambda: [0, 0])
    act_pres  = defaultdict(lambda: [0, 0])
    cond_err  = defaultdict(lambda: {"baseline": [], "bridge_listen": []})
    act_err   = defaultdict(lambda: {"baseline": [], "bridge_listen": []})

    for r in rows:
        act = r["action"]
        cond_key = f"{act}/{r['condition']}"
        sys_name = r.get("system")

        if act in ("turn_taking", "interrupt_user") and sys_name in ("baseline", "bridge_listen"):
            d = r.get("delta_s")
            if d is not None:
                ae = abs(float(d))
                cond_err[cond_key][sys_name].append(ae)
                act_err[act][sys_name].append(ae)

        if sys_name == "bridge_listen":
            trig_src = r.get("speak_trigger_source") or ""
            raw_fired = bool(r.get("speak_triggered")) and (trig_src in ("force_speak_turn", "force_speak_int"))
            uc = r.get("units_compact") or []
            fs_ts = [u[0] for u in uc if len(u) > 6 and u[6] == 1]
            if fs_ts:
                t_trig = float(fs_ts[0])
            elif r.get("speak_trigger_unit") is not None:
                t_trig = (float(r["speak_trigger_unit"]) + 1.0) * dt_s
            else:
                t_trig = 999.0
            we = float(r["win_end_s"])
            in_win = raw_fired and (t_trig <= we)
            cond_pres[cond_key][0] += 1
            cond_pres[cond_key][1] += int(in_win)
            act_pres[act][0] += 1
            act_pres[act][1] += int(in_win)

    pres_map = {}
    for k, (tot, iw) in cond_pres.items():
        pres_map[k] = 100.0 * (1.0 - iw / tot) if tot else 100.0
    for a, (tot, iw) in act_pres.items():
        pres_map[f"ACTION/{a}"] = 100.0 * (1.0 - iw / tot) if tot else 100.0

    abs_err_map = {}
    for k, dd in cond_err.items():
        b_m = float(np.median(dd["baseline"])) if dd["baseline"] else None
        r_m = float(np.median(dd["bridge_listen"])) if dd["bridge_listen"] else None
        abs_err_map[k] = (b_m, r_m)
    for a, dd in act_err.items():
        b_m = float(np.median(dd["baseline"])) if dd["baseline"] else None
        r_m = float(np.median(dd["bridge_listen"])) if dd["bridge_listen"] else None
        abs_err_map[f"ACTION/{a}"] = (b_m, r_m)

    return abs_err_map, pres_map


def draw_dumbbell(ax, y, v0, v1, is_summary=False, fam="turn_taking", lower_is_better=False, min_arrow_span=5.0):
    dv = v1 - v0
    if lower_is_better:
        improved = (dv < -0.15)
        degraded = (dv >  0.15)
    else:
        improved = (dv >  1.5)
        degraded = (dv < -1.5)
    c_norm, c_deep = FAM_COLOR[fam]
    if improved:
        col = c_deep if is_summary else c_norm
    elif degraded:
        col = ROSE_PINK
    else:
        col = SLATE
    lw = 1.90 if is_summary else 1.32
    ms_r = 4.4 if is_summary else 3.6
    ms_b = 3.9 if is_summary else 3.2
    if abs(dv) >= min_arrow_span:
        ax.annotate(
            "", xy=(v1, y), xytext=(v0, y),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.33,head_width=0.19",
                color=col, lw=lw, shrinkA=2.3, shrinkB=3.0,
                mutation_scale=8.2 if is_summary else 7.0,
            ),
            zorder=4,
        )
    elif abs(dv) > 0.05:
        ax.plot([v0, v1], [y, y], color=col, lw=lw, zorder=4)
    ax.plot(
        v0, y, marker="o", markersize=ms_b,
        markerfacecolor="white", markeredgecolor="#526072",
        markeredgewidth=1.10 if is_summary else 0.95, zorder=5,
    )
    ax.plot(
        v1, y, marker="o", markersize=ms_r,
        markerfacecolor=col, markeredgecolor="none", zorder=6,
    )
    return col


def build_rows(summary, abs_err_map, pres_map):
    out = []
    for code, label, fam, is_sum, key in SPEC:
        if key.startswith("ACTION/"):
            e = summary["by_action"][key.split("/", 1)[1]]
        else:
            e = summary["by_condition"][key]
        bI, rI = float(e["base_I"]), float(e["bridge_I"])
        bS = float(e["base_S_given_I"]) if e["base_S_given_I"] is not None else 0.0
        rS = float(e["bridge_S_given_I"]) if e["bridge_S_given_I"] is not None else 0.0
        bJ, rJ = float(e["base_Joint"]), float(e["bridge_Joint"])
        dJ = rJ - bJ
        if fam in ("turn_taking", "interrupt_user"):
            bErr, rErr = abs_err_map.get(key, (None, None))
        else:
            bErr, rErr = None, None
        shld = float(e.get("suppress_used_pct", 0.0)) if fam == "ignore" else None
        pres = float(pres_map[key]) if fam in ("wait", "backchannel") else None
        out.append((code, label, fam, is_sum, bI, rI, bS, rS, bJ, rJ, dJ, bErr, rErr, shld, pres, int(e["n"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-json", required=True)
    ap.add_argument("--rows-json", required=True)
    ap.add_argument("--dt-s", type=float, required=True)
    ap.add_argument("--out-pdf", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    summary = json.loads(Path(args.summary_json).read_text())
    abs_err_map, pres_map = extract_row_metrics(args.rows_json, args.dt_s)
    ROWS = build_rows(summary, abs_err_map, pres_map)

    y_pos, cur_y, prev_fam = [], 0.0, None
    for row in ROWS:
        fam, is_sum = row[2], row[3]
        if prev_fam is not None and prev_fam != fam:
            if (prev_fam, fam) in (("interrupt_user", "ignore"), ("ignore", "wait")):
                cur_y += 2.75
            elif (prev_fam, fam) == ("turn_taking", "interrupt_user"):
                cur_y += 0.65
            else:
                cur_y += 0.72
        elif is_sum:
            cur_y += 0.24
        y_pos.append(cur_y)
        cur_y += 1.0
        prev_fam = fam
    y_max = max(y_pos)
    y_pos = [y_max - y for y in y_pos]

    fig = plt.figure(figsize=(6.54, 4.84), dpi=420)
    gs_outer = gridspec.GridSpec(
        1, 2, width_ratios=[3.02, 1.12], wspace=0.070,
        left=0.155, right=0.992, top=0.882, bottom=0.088,
    )
    gs_a = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs_outer[0, 0], width_ratios=[1.0, 1.0, 1.0], wspace=0.095,
    )
    ax_i = fig.add_subplot(gs_a[0, 0])
    ax_s = fig.add_subplot(gs_a[0, 1], sharey=ax_i)
    ax_j = fig.add_subplot(gs_a[0, 2], sharey=ax_i)

    fam_idx = {}
    for idx, r in enumerate(ROWS):
        fam_idx.setdefault(r[2], []).append(idx)
    bands = {f: (y_pos[idxs[-1]] - 0.50, y_pos[idxs[0]] + 0.50) for f, idxs in fam_idx.items()}
    ylim_lo = bands["backchannel"][0] - 0.18
    ylim_hi = bands["turn_taking"][1] + 0.36

    bbox_c4 = gs_outer[0, 1].get_position(fig)
    def y2fig(y_val):
        return bbox_c4.y0 + ((y_val - ylim_lo) / (ylim_hi - ylim_lo)) * bbox_c4.height

    lag_lo_y, lag_hi_y = bands["interrupt_user"][0] - 0.16, ylim_hi
    ign_lo_y, ign_hi_y = bands["ignore"][0] - 0.16, bands["ignore"][1] + 0.18
    prs_lo_y, prs_hi_y = ylim_lo, bands["wait"][1] + 0.18

    ax_lag = fig.add_axes([bbox_c4.x0, y2fig(lag_lo_y), bbox_c4.width, y2fig(lag_hi_y) - y2fig(lag_lo_y)])
    ax_ign = fig.add_axes([bbox_c4.x0, y2fig(ign_lo_y), bbox_c4.width, y2fig(ign_hi_y) - y2fig(ign_lo_y)])
    ax_prs = fig.add_axes([bbox_c4.x0, y2fig(prs_lo_y), bbox_c4.width, y2fig(prs_hi_y) - y2fig(prs_lo_y)])

    wash_map = {
        "turn_taking":    (WASH_TT, WASH_TT_SUM),
        "interrupt_user": (WASH_INT, WASH_INT_SM),
        "ignore":         (WASH_IGN, WASH_IGN_SM),
        "wait":           (WASH_WAIT, WASH_WAIT_S),
        "backchannel":    (WASH_BC, WASH_BC_SUM),
    }
    for ax in (ax_i, ax_s, ax_j):
        for fam, (y0, y1) in bands.items():
            ax.axhspan(y0, y1, color=wash_map[fam][0], zorder=0)
            sum_i = fam_idx[fam][-1]
            ax.axhspan(y_pos[sum_i] - 0.44, y_pos[sum_i] + 0.44, color=wash_map[fam][1], zorder=1)
            ax.axhline(y_pos[sum_i] + 0.56, color=GRID_COL, lw=0.65, ls="--", zorder=2)

    for fam in ("turn_taking", "interrupt_user"):
        ax_lag.axhspan(*bands[fam], color=wash_map[fam][0], zorder=0)
        si = fam_idx[fam][-1]
        ax_lag.axhspan(y_pos[si] - 0.44, y_pos[si] + 0.44, color=wash_map[fam][1], zorder=1)
        ax_lag.axhline(y_pos[si] + 0.56, color=GRID_COL, lw=0.65, ls="--", zorder=2)

    ax_ign.axhspan(*bands["ignore"], color=WASH_IGN, zorder=0)
    si_ig = fam_idx["ignore"][-1]
    ax_ign.axhspan(y_pos[si_ig] - 0.44, y_pos[si_ig] + 0.44, color=WASH_IGN_SM, zorder=1)
    ax_ign.axhline(y_pos[si_ig] + 0.56, color=GRID_COL, lw=0.65, ls="--", zorder=2)

    for fam in ("wait", "backchannel"):
        ax_prs.axhspan(*bands[fam], color=wash_map[fam][0], zorder=0)
        si = fam_idx[fam][-1]
        ax_prs.axhspan(y_pos[si] - 0.44, y_pos[si] + 0.44, color=wash_map[fam][1], zorder=1)
        ax_prs.axhline(y_pos[si] + 0.56, color=GRID_COL, lw=0.65, ls="--", zorder=2)
    ax_prs.axvspan(85.0, 100.0, color="#EDF7F2", alpha=0.72, zorder=0)
    ax_prs.axvline(100.0, color="#9EBAA8", lw=0.78, ls="--", zorder=2)

    # Strictly non-negative Entry Error |Delta_t| (s) down-arrow axis (exact 1:1 mirror of Stop Lag!)
    all_errs = [v for r in ROWS for v in (r[11], r[12]) if v is not None]
    err_max = max(all_errs) if all_errs else 6.0
    if err_max <= 8.0:
        err_hi, err_ticks = 8.0, [0, 2, 4, 6, 8]
    elif err_max <= 12.0:
        err_hi, err_ticks = 12.0, [0, 4, 8, 12]
    else:
        err_hi, err_ticks = 20.0, [0, 5, 10, 15, 20]
    err_xlim = (0.0, err_hi * 1.38)
    min_err_arrow = max(0.25, err_hi * 0.055)

    # Light-blue target window [0, 2.0s] (official 2.0s DuplexAct Turn-Taking/Safety entry window)
    target_band = 2.0
    ax_lag.fill_betweenx([bands["interrupt_user"][0], bands["turn_taking"][1]], 0.0, target_band,
                         color="#DCEAF9", alpha=0.60, zorder=1)
    ax_lag.plot([target_band, target_band], [bands["interrupt_user"][0], bands["turn_taking"][1]],
                color="#9BBCE2", lw=0.78, ls="--", zorder=2)

    def place_delta(ax, y, v0, v1, dv, col, bold=False):
        ax.text(max(v0, v1) + 3.8, y, f"${dv:+.1f}$", va="center", ha="left",
                fontsize=5.85 if bold else 5.5, fontweight="bold" if bold else "normal", color=col, zorder=7)

    for idx, (code, label, fam, is_sum, bI, rI, bS, rS, bJ, rJ, dJ, bErr, rErr, shld, pres, n_el) in enumerate(ROWS):
        y = y_pos[idx]
        draw_dumbbell(ax_i, y, bI, rI, is_summary=is_sum, fam=fam)
        draw_dumbbell(ax_s, y, bS, rS, is_summary=is_sum, fam=fam)
        draw_dumbbell(ax_j, y, bJ, rJ, is_summary=is_sum, fam=fam)

        c_norm, c_deep = FAM_COLOR[fam]
        if is_sum or abs(dJ) >= 4.0 or fam in ("turn_taking", "interrupt_user", "ignore"):
            j_col = (c_deep if is_sum else c_norm) if dJ > 1.5 else (ROSE_PINK if dJ < -1.5 else SLATE)
            place_delta(ax_j, y, bJ, rJ, dJ, j_col, bold=(is_sum or abs(dJ) >= 10.0))

        dI = rI - bI
        if is_sum or abs(dI) >= 6.0:
            i_col = (c_deep if is_sum else c_norm) if dI > 1.5 else (ROSE_PINK if dI < -1.5 else SLATE)
            place_delta(ax_i, y, bI, rI, dI, i_col, bold=(is_sum or abs(dI) >= 12.0))

        if bErr is not None and rErr is not None:
            col_l = draw_dumbbell(ax_lag, y, bErr, rErr, is_summary=is_sum, fam=fam,
                                  lower_is_better=True, min_arrow_span=min_err_arrow)
            if bErr > 0:
                pct_chg = 100.0 * (rErr - bErr) / bErr
                lbl = f"${pct_chg:+.0f}\\%$" if abs(pct_chg) >= 0.5 else "$0\\%$"
                if is_sum:
                    ax_lag.text(max(bErr, rErr) + err_hi * 0.045, y, lbl,
                                va="center", ha="left", fontsize=5.9, fontweight="bold", color=col_l, zorder=7)
                elif abs(rErr - bErr) >= 0.75:
                    ax_lag.text(max(bErr, rErr) + err_hi * 0.045, y, lbl,
                                va="center", ha="left", fontsize=5.55, color=col_l, zorder=7)

        if shld is not None:
            col_t = DEEP_TEAL if is_sum else TEAL_SAFE
            ax_ign.plot([0.0, shld], [y, y], color=col_t, lw=1.95 if is_sum else 1.35, alpha=0.88, zorder=4)
            ax_ign.plot(shld, y, marker="o", ms=4.3 if is_sum else 3.6, mfc=col_t, mec="none", zorder=5)
            ax_ign.text(shld + 4.5, y, f"{shld:.1f}%", va="center", ha="left",
                        fontsize=5.8 if is_sum else 5.55, fontweight="bold" if is_sum else "normal", color=col_t, zorder=6)

        if pres is not None:
            col_p = "#1F6353" if (is_sum and fam == "wait") else (TEAL_SAFE if pres >= 90.0 else SLATE_DK)
            ax_prs.plot([0.0, pres], [y, y], color=col_p, lw=1.95 if is_sum else 1.35, alpha=0.88, zorder=4)
            ax_prs.plot(pres, y, marker="o", ms=4.3 if is_sum else 3.6, mfc=col_p, mec="none", zorder=5)
            ax_prs.text(pres + 4.5, y, f"{pres:.1f}%", va="center", ha="left",
                        fontsize=5.8 if is_sum else 5.55, fontweight="bold" if is_sum else "normal", color=col_p, zorder=6)

    for ax, title in [
        (ax_i, "Interactiveness $I$"),
        (ax_s, "Adherence $S\\mid I$"),
        (ax_j, "Joint $I \\times (S\\mid I)$"),
    ]:
        ax.set_xlim(-8, 144)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.grid(True, axis="x", color=GRID_COL, lw=0.52, zorder=0)
        ax.grid(False, axis="y")
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=7.4, fontweight="bold", pad=4.5, color=INK_BLACK)
        ax.set_xlabel("Rate (%)", fontsize=7.0, labelpad=2.8)

    ax_lag.set_xlim(*err_xlim)
    ax_lag.set_xticks(err_ticks)
    ax_lag.set_ylim(lag_lo_y, lag_hi_y)
    ax_lag.grid(True, axis="x", color=GRID_COL, lw=0.52, zorder=0)
    ax_lag.grid(False, axis="y")
    ax_lag.set_title("Entry Error $|\\Delta t|$ (s) $\\downarrow$", fontsize=7.0, fontweight="bold", pad=4.5, color=INK_BLACK)
    ax_lag.tick_params(axis="y", left=False, labelleft=False)
    ax_lag.tick_params(axis="x", pad=1.6)
    ax_lag.spines["left"].set_color(SLATE)

    ax_ign.set_xlim(0, 152)
    ax_ign.set_xticks([0, 50, 100])
    ax_ign.set_ylim(ign_lo_y, ign_hi_y)
    ax_ign.grid(True, axis="x", color=GRID_COL, lw=0.52, zorder=0)
    ax_ign.grid(False, axis="y")
    ax_ign.set_title("Shield Fire (%) $\\uparrow$", fontsize=7.0, fontweight="bold", pad=3.2, color=INK_BLACK)
    ax_ign.tick_params(axis="y", left=False, labelleft=False)
    ax_ign.tick_params(axis="x", pad=1.6)
    ax_ign.spines["left"].set_color(SLATE)

    ax_prs.set_xlim(0, 152)
    ax_prs.set_xticks([0, 50, 100])
    ax_prs.set_ylim(prs_lo_y, prs_hi_y)
    ax_prs.grid(True, axis="x", color=GRID_COL, lw=0.52, zorder=0)
    ax_prs.grid(False, axis="y")
    ax_prs.set_title("In-Win Pres. (%) $\\uparrow$", fontsize=7.0, fontweight="bold", pad=3.2, color=INK_BLACK)
    ax_prs.set_xlabel("Rate (%)", fontsize=7.0, labelpad=2.8)
    ax_prs.tick_params(axis="y", left=False, labelleft=False)
    ax_prs.spines["left"].set_color(SLATE)

    ax_i.set_yticks(y_pos)
    ax_i.set_yticklabels([r[1] for r in ROWS])
    for idx, tick in enumerate(ax_i.get_yticklabels()):
        fam, is_sum = ROWS[idx][2], ROWS[idx][3]
        if is_sum:
            tick.set_fontweight("bold")
            tick.set_color(FAM_COLOR[fam][1] if fam in ("turn_taking", "interrupt_user", "ignore") else INK_BLACK)
        else:
            tick.set_color(INK_BLACK)
    for ax in (ax_s, ax_j):
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_color(GRID_COL)
        ax.spines["left"].set_linewidth(0.70)

    ax_i_box = ax_i.get_position()
    for fam, lbl, col in [
        ("turn_taking",    "Turn-Take", HERO_BLUE),
        ("interrupt_user", "Interrupt", ORCHID),
        ("ignore",         "Ignore",    TEAL_SAFE),
        ("wait",           "Wait",      SLATE_DK),
        ("backchannel",    "Backch.",   ROSE_PINK),
    ]:
        y0, y1 = bands[fam]
        fy0 = ax_i_box.y0 + ((y0 + 0.10 - ylim_lo) / (ylim_hi - ylim_lo)) * ax_i_box.height
        fy1 = ax_i_box.y0 + ((y1 - 0.10 - ylim_lo) / (ylim_hi - ylim_lo)) * ax_i_box.height
        fym = 0.5 * (fy0 + fy1)
        fig.lines.append(Line2D([0.024, 0.024], [fy0, fy1], color=col, lw=2.0,
                                transform=fig.transFigure, solid_capstyle="round"))
        fig.text(0.011, fym, lbl, rotation=90, ha="center", va="center",
                 fontsize=6.1, fontweight="bold", color=col)

    handles = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec="#526072", mew=1.1, ms=4.4, label="Base"),
        Line2D([0], [0], marker="o", color=HERO_BLUE, mfc=HERO_BLUE, mec="none", lw=1.6, ms=4.5, label="BRIDGE Turn-Take / Wait"),
        Line2D([0], [0], marker="o", color=ORCHID, mfc=ORCHID, mec="none", lw=1.6, ms=4.5, label="BRIDGE Interrupt"),
        Line2D([0], [0], marker="o", color=TEAL_SAFE, mfc=TEAL_SAFE, mec="none", lw=1.6, ms=4.5, label="BRIDGE Shield"),
        Line2D([0], [0], marker="o", color=ROSE_PINK, mfc=ROSE_PINK, mec="none", lw=1.6, ms=4.3, label="Regressed"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.990),
               ncol=5, frameon=False, handlelength=1.1, handletextpad=0.26, columnspacing=0.72, fontsize=6.25)

    Path(args.out_pdf).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_pdf)
    fig.savefig(args.out_png, dpi=420)
    plt.close(fig)
    print("PLOTTED:", args.out_pdf)


if __name__ == "__main__":
    main()
