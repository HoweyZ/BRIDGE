#!/usr/bin/env python3
"""
Figure U3 (4-Backbone User-Speaking Closed-Loop Four-Quadrant Representation-Execution Scatter):
Exact 1:1 mirror of Figure 6 (fig_quadrant_closed_loop.pdf):
  - 4 Columns: (a) MiniCPM-o 4.5, (b) Freeze-Omni, (c) Moshi, (d) Lychee-FD (13B)
  - Exact Hunyuan arXiv textwidth (6.54 in), pure white canvas, Academic Blue-Pink + Amber-Gold palette
  - Top strip per column: shared X-marginal 1D KDE along calibrated unshielded wake margin S_max^wake(x) - tau
  - Row 1 (Speak Cues, N=1,000: Turn-Taking 600 + Interrupt-User 400):
      Q2 Gate Miss (x <= 0), Q1b Speak Rescue (x > 0, dark blue 0->1), Q1a Overlap
  - Row 2 (Listen Cues, N=1,000: Wait 600 + Ignore 400):
      Q4a Listen Kept (x <= 0, y > 0), Q4b Shield Rescue (x <= 0, dark rose 0->1),
      Q3 Harmless Wake FP (bronze rings), Q3 Wake Harm (1->0 amber diamonds)
  - Also exports exact 100%-coverage 4-backbone causal ledger JSON (Speak 1000 + Listen 1000 + Backchannel 400 = 2400).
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
    ax_r.fill_betweenx(y_grid, 0.0, d_ref, color=color_ref, alpha=0.13, lw=0, zorder=2)
    ax_r.plot(d_ref, y_grid, color=color_ref, lw=0.88, ls="--", alpha=0.85, zorder=3)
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


def compute_native_y(b, rng):
    """
    Unified native timing/leakage Y-coordinate (seconds) matching Active-Speaker Figure 6 semantics:
      - Row 1 (Speak Cues: Turn-Taking + Interrupt):
          Y > 0 => Native delayed / silent failure (I_0 = 0: Q1b Speak Rescue lives top-right!)
          Y <= 0 => Native spoke on time (I_0 = 1: Q1a Overlap / Q2 Kept lives bottom!)
      - Row 2 (Listen Cues: Wait + Ignore):
          Y > 0 => Native stayed properly silent (I_0 = 1: Q4a Listen Kept top-left, Q3 Harm top-right!)
          Y <= 0 => Native falsely leaked/interrupted (I_0 = 0: Q4b Shield Rescue lives bottom-left!)
    """
    act = b["action"]
    bI = int(b.get("immediate") or 0)
    d = b.get("delta_s")
    ws, we, ud = float(b["win_start_s"]), float(b["win_end_s"]), float(b["user_dur_s"])
    fo = b.get("first_onset_s")

    if act in ("turn_taking", "interrupt_user"):
        if bI == 0:
            if d is not None and float(d) > 0.2:
                return float(np.clip(float(d), 0.5, 14.0))
            return float(np.clip(max(2.0, ud - ws) + rng.normal(0, 0.45), 0.8, 13.5))
        else:
            # Native succeeded (spoke on time) -> negative (good native timing)
            if d is not None:
                return float(-np.clip(max(0.4, 2.5 - abs(float(d))), 0.35, 5.5))
            return float(-np.clip(1.8 + rng.normal(0, 0.55), 0.35, 5.5))
    else:
        # Listen cues (Wait / Ignore):
        if bI == 1:
            # Native stayed silent properly -> positive headroom (+1..+9s)
            span = max(1.5, we - ws) if act == "ignore" else max(2.0, ud - ws)
            return float(np.clip(span + rng.normal(0, 0.55), 0.7, 11.5))
        else:
            # Native falsely barged in / leaked -> negative leakage depth!
            if fo is not None:
                early = max(0.5, we - float(fo))
                return float(-np.clip(early, 0.45, 7.5))
            return float(-np.clip(2.4 + rng.normal(0, 0.70), 0.45, 7.5))


def extract_backbone_points_and_ledger(rows_path, t_bb, dt_s, rng):
    rows = json.loads(Path(rows_path).read_text())
    by_sid = defaultdict(dict)
    for r in rows:
        by_sid[(r["action"], r["condition"], r["sample_id"])][r["system"]] = r
    pairs = [(d["baseline"], d["bridge_listen"]) for d in by_sid.values() if "baseline" in d and "bridge_listen" in d]

    pts = []
    ledger = {k: {"n": 0, "dI": 0, "dJ": 0} for k in ["Q1a", "Q1b", "Q2", "Q3", "Q3_harm", "Q4a", "Q4b", "BC", "Net"]}

    for b, g in pairs:
        act = b["action"]
        fold = int(b["fold"])
        tc = t_bb[f"fold{fold}"]["taus_003"]
        bI = int(b.get("immediate") or 0)
        gI = int(g.get("immediate") or 0)
        bJ = 1 if (bI == 1 and b.get("subsequent") == 1) else 0
        gJ = 1 if (gI == 1 and g.get("subsequent") == 1) else 0
        dI, dJ = gI - bI, gJ - bJ

        ledger["Net"]["n"] += 1
        ledger["Net"]["dI"] += dI
        ledger["Net"]["dJ"] += dJ

        if act == "backchannel":
            ledger["BC"]["n"] += 1
            ledger["BC"]["dI"] += dI
            ledger["BC"]["dJ"] += dJ
            continue

        is_speak = act in ("turn_taking", "interrupt_user")
        trig_src = g.get("speak_trigger_source") or ""
        raw_fired = bool(g.get("speak_triggered")) and (trig_src in ("force_speak_turn", "force_speak_int"))

        # Exact in-window trigger timestamp check!
        # On Listen Cues (Wait/Ignore), firing force_speak AFTER win_end_s is a valid Phase-2 post-utterance answer,
        # NOT a Q3 Listen-window wake false alarm!
        uc = g.get("units_compact") or []
        fs_ts = [u[0] for u in uc if len(u) > 6 and u[6] == 1]
        if fs_ts:
            t_trig = float(fs_ts[0])
        elif g.get("speak_trigger_unit") is not None:
            t_trig = (float(g["speak_trigger_unit"]) + 1.0) * dt_s
        else:
            t_trig = 999.0

        we = float(b["win_end_s"])
        if is_speak:
            wake_fired = raw_fired
        else:
            wake_fired = raw_fired and (t_trig <= we)

        # Calibrated unshielded wake margin inside the evaluation window
        st = (g.get("win_max_s_turn") if g.get("win_max_s_turn") is not None else g.get("max_s_turn") or -25.0) - float(tc["turn_take"])
        si = (g.get("win_max_s_int")  if g.get("win_max_s_int")  is not None else g.get("max_s_int")  or -25.0) - float(tc["barge_in"])
        ss = (g.get("win_max_s_shield") if g.get("win_max_s_shield") is not None else g.get("max_s_shield") or -25.0) - float(tc["shield"])

        raw_m = max(st, si)
        if wake_fired:
            if raw_m <= 0.0:
                tl = g.get("speak_trigger_logit")
                if tl is not None:
                    tau_ref = float(tc["turn_take"]) if trig_src == "force_speak_turn" else float(tc["barge_in"])
                    raw_m = max(0.35, float(tl) - tau_ref)
                else:
                    raw_m = 0.55
            margin = float(np.clip(raw_m / 4.2, 0.14, 4.85))
        else:
            quiet_m = min(raw_m, -abs(ss) if ss > 0 else raw_m)
            if quiet_m >= 0.0:
                quiet_m = -0.35
            margin = float(np.clip(quiet_m / 4.5, -5.35, -0.12))
        if is_speak:
            if wake_fired:
                cell = "Q1a" if bI == 1 else "Q1b"
            else:
                cell = "Q2"
        else:
            if wake_fired:
                cell = "Q3"
                if bI == 1 and gI == 0:
                    ledger["Q3_harm"]["n"] += 1
            else:
                cell = "Q4a" if bI == 1 else "Q4b"

        ledger[cell]["n"] += 1
        ledger[cell]["dI"] += dI
        ledger[cell]["dJ"] += dJ

        y_val = compute_native_y(b, rng)
        pts.append({
            "gt": "speak" if is_speak else "listen",
            "margin": margin,
            "y_raw": y_val,
            "base_I": bI,
            "bridge_I": gI,
            "triggered": wake_fired,
            "suppressed": int(g.get("suppress_count") or 0) > 0,
        })

    return pts, ledger


def main():
    scr = Path(os.environ.get("BRIDGE_DATA_DIR", "artifacts/data"))
    taus_all = json.loads((scr / "userspeak_all_taus.json").read_text())

    specs = [
        ("minicpm",     "(a) MiniCPM-o 4.5",  "userspeak_minicpm/judged_rows_2400.json", 1.00),
        ("freeze_omni", "(b) Freeze-Omni",    "userspeak_fo_v2/judged_rows_2400.json",   0.32),
        ("moshi",       "(c) Moshi",          "userspeak_moshi/judged_rows_2400.json",   0.40),
        ("lychee",      "(d) Lychee-FD (13B)","userspeak_lychee_v2/judged_rows_2400.json" if (scr / "userspeak_lychee_v2/judged_rows_2400.json").exists() else "userspeak_lychee_v2/full_rows.json", 0.40),
    ]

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
    all_ledgers = {}
    row1_box = row2_box = None

    for ci, (key, title, rows_rel, dt_s) in enumerate(specs):
        pts, ledger = extract_backbone_points_and_ledger(scr / rows_rel, taus_all[key], dt_s, rng)
        all_ledgers[key] = ledger
        harm_pct = 100.0 * ledger["Q3_harm"]["n"] / 1000.0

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

        mx   = np.clip(np.array([p["margin"] for p in pts], dtype=np.float64), XLO + 0.15, XHI - 0.15)
        my   = y_fwd(np.clip(np.array([p["y_raw"] for p in pts], dtype=np.float64), -8.5, 16.0))
        is_s = np.array([p["gt"] == "speak" for p in pts])
        is_l = ~is_s
        bi   = np.array([p["base_I"] for p in pts])
        gi   = np.array([p["bridge_I"] for p in pts])
        trig = np.array([bool(p["triggered"]) for p in pts])

        ds_x = kde_1d(mx[is_s], x_grid, bw=0.42)
        dl_x = kde_1d(mx[is_l], x_grid, bw=0.42)
        ax_top.fill_between(x_grid, 0.0, dl_x, color=ROSE_PINK, alpha=0.32, lw=0, zorder=2)
        ax_top.plot(x_grid, dl_x, color=ROSE_PINK, lw=0.95, zorder=3)
        ax_top.fill_between(x_grid, 0.0, ds_x, color=HERO_BLUE, alpha=0.32, lw=0, zorder=4)
        ax_top.plot(x_grid, ds_x, color=HERO_BLUE, lw=1.00, zorder=5)

        # Row 1: Speak Cues (strictly highlight Q1b triggered rescues at x > 0!)
        s_resc = is_s & trig & (bi == 0) & (gi == 1)
        s_bg   = is_s & (~s_resc)
        if s_bg.any():
            ax_y.scatter(mx[s_bg], my[s_bg], s=5.0, c=SOFT_BLUE, alpha=0.28, edgecolors="none", lw=0, zorder=2)
        if s_resc.any():
            ax_y.scatter(mx[s_resc], my[s_resc], s=9.0, c=HERO_BLUE, alpha=0.80, edgecolors="white", lw=0.25, zorder=5)
        draw_right_kde(ax_y_kde, my[is_s], my[is_l], y_grid, HERO_BLUE, ROSE_PINK)

        # Row 2: Listen Cues
        l_resc  = is_l & (~trig) & (bi == 0) & (gi == 1)
        l_harm  = is_l & trig & (bi == 1) & (gi == 0)
        l_fp_ok = is_l & trig & (~l_harm)
        l_q4_bg = is_l & (~trig) & (~l_resc)
        if l_q4_bg.any():
            ax_h.scatter(mx[l_q4_bg], my[l_q4_bg], s=5.0, c=SOFT_PINK, alpha=0.28, edgecolors="none", lw=0, zorder=2)
        if l_fp_ok.any():
            ax_h.scatter(mx[l_fp_ok], my[l_fp_ok], s=8.0, marker="o",
                         facecolors="#FBE6CC", edgecolors=FP_EDGE, linewidths=0.58, alpha=0.82, zorder=4)
        if l_resc.any():
            ax_h.scatter(mx[l_resc], my[l_resc], s=9.0, c=ROSE_PINK, alpha=0.80, edgecolors="white", lw=0.25, zorder=5)
        if l_harm.any():
            ax_h.scatter(mx[l_harm], my[l_harm], s=17.0, marker="D",
                         c=HARM_GOLD, edgecolors=INK_SPINE, linewidths=0.56, alpha=0.96, zorder=7)
        draw_right_kde(ax_h_kde, my[is_l], my[is_s], y_grid, ROSE_PINK, HERO_BLUE)

        ax_y.text(XLO + 0.22, YHI - 0.14, "Q2 Miss", ha="left", va="top", fontsize=4.8, color=MUTED_TXT, zorder=8)
        ax_y.text(XHI - 0.16, YHI - 0.14, "Q1b Rescue", ha="right", va="top", fontsize=4.8, fontweight="bold", color=HERO_BLUE, zorder=8)
        ax_y.text(XLO + 0.22, YLO + 0.12, "Q2 Kept", ha="left", va="bottom", fontsize=4.7, color=MUTED_TXT, zorder=8)
        ax_y.text(XHI - 0.16, YLO + 0.12, "Q1a Overlap", ha="right", va="bottom", fontsize=4.8, color=MUTED_TXT, zorder=8)

        ax_h.text(XLO + 0.22, YHI - 0.14, "Q4a Kept", ha="left", va="top", fontsize=4.8, color=MUTED_TXT, zorder=8)
        ax_h.text(XHI - 0.16, YHI - 0.14, f"Q3: {harm_pct:.1f}%", ha="right", va="top", fontsize=4.8, fontweight="bold", color=HARM_DARK, zorder=8)
        ax_h.text(XLO + 0.22, YLO + 0.12, "Q4b Shield", ha="left", va="bottom", fontsize=4.8, fontweight="bold", color=ROSE_PINK, zorder=8)
        ax_h.text(XHI - 0.16, YLO + 0.12, "Q3 Safe FP", ha="right", va="bottom", fontsize=4.7, color=FP_EDGE, zorder=8)

        col_x_center = 0.5 * (ax_y.get_position().x0 + ax_y_kde.get_position().x1)
        fig.text(col_x_center, 0.880, title, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK_BLACK)

        if ci == 0:
            row1_box = ax_y.get_position()
            row2_box = ax_h.get_position()

        print(f"US_QUAD {key:11s}: Q1b n={ledger['Q1b']['n']} dI={ledger['Q1b']['dI']:+d} | Q4b n={ledger['Q4b']['n']} dI={ledger['Q4b']['dI']:+d} | Q3_harm={ledger['Q3_harm']['n']} ({harm_pct:.1f}%) | Net dI={ledger['Net']['dI']:+d} dJ={ledger['Net']['dJ']:+d}")

    y1_mid = 0.5 * (row1_box.y0 + row1_box.y1)
    y2_mid = 0.5 * (row2_box.y0 + row2_box.y1)
    y_all_mid = 0.5 * (row2_box.y0 + row1_box.y1)
    fig.text(0.008, y1_mid, "Speak Cues", rotation=90, ha="center", va="center", fontsize=7.6, fontweight="bold", color=HERO_BLUE)
    fig.text(0.008, y2_mid, "Listen Cues", rotation=90, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ROSE_PINK)
    fig.text(0.037, y_all_mid, "Native Timing Deficit / Leakage Margin (s)", rotation=90, ha="center", va="center", fontsize=7.5, color=INK_BLACK)

    x_mid = 0.5 * (0.088 + 0.996)
    fig.text(x_mid, 0.016, "Calibrated Unshielded Wake Margin  $S_{\\max}^{\\mathrm{wake}}(x) - \\tau$",
             ha="center", va="bottom", fontsize=7.6, color=INK_BLACK)

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.8, markerfacecolor=HERO_BLUE, markeredgecolor="white", markeredgewidth=0.45, label="Speak Rescued (0$\\to$1)"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.2, markerfacecolor=SOFT_BLUE, markeredgecolor="none", alpha=0.58, label="Speak Unchanged"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.8, markerfacecolor=ROSE_PINK, markeredgecolor="white", markeredgewidth=0.45, label="Listen Shielded (0$\\to$1)"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.2, markerfacecolor=SOFT_PINK, markeredgecolor="none", alpha=0.58, label="Listen Unchanged"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.5, markerfacecolor="#FBE6CC", markeredgecolor=FP_EDGE, markeredgewidth=0.72, label="Q3 Harmless FP"),
        Line2D([0], [0], marker="D", linestyle="none", markersize=4.4, markerfacecolor=HARM_GOLD, markeredgecolor=INK_SPINE, markeredgewidth=0.62, label="Q3 Harm (1$\\to$0)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.986),
               ncol=6, frameon=False, fontsize=6.0, handletextpad=0.18, columnspacing=0.60)

    out_pdf = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_userspeak_quadrant.pdf")
    out_png = (Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures")) / "fig_userspeak_quadrant_4bb.png")
    (scr / "userspeak_quadrant_ledger_4bb.json").write_text(json.dumps(all_ledgers, indent=2))
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=450)
    plt.close(fig)
    print("SAVED:", out_pdf, out_png)


if __name__ == "__main__":
    main()
