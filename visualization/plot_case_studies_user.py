#!/usr/bin/env python3
"""
Appendix D (Part II): User-Speaking Qualitative Dual-Track Acoustic & Transcript Timeline Plates
(4 Backbones x 10 Representative Cases = 40 Real Paired User-Speaking Dialogues across 8 Full-Page Plates).

Exact 1:1 Hunyuan arXiv textwidth (6.54 in), matching plot_appendix_timelines.py pixel-for-pixel:
  - 100% REAL 50ms RMS audio waveform envelopes from user.wav + baseline/output.wav + bridge_listen/output.wav
  - 100% REAL Whisper-large-v3 ASR speech_segments + verbatim transcripts + online BRIDGE trigger/shield markers
  - Outputs 8 full-page plates (5 cases per plate):
      paper_rose/figures/fig_app_us_cases_{minicpm,freeze_omni,moshi,lychee}_p{1,2}.pdf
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

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("always", category=UserWarning)

INK_BLACK  = "#000000"
INK_SPINE  = "#111111"
GRID_COL   = "#E2E8F0"
SLATE_USR  = "#5B6778"
HERO_BLUE  = "#2B5EA8"
DEEP_BLUE  = "#1C4587"
ROSE_PINK  = "#D65A83"
ROSE_DARK  = "#A8325B"
TEAL_SAFE  = "#2E8B8B"
FAIL_RED   = "#C2415C"
PASS_GRN   = "#1E6B5A"
ICE_WASH   = "#EDF4FC"
BLUSH_WSH  = "#FCEFF4"
AMBER_MARK = "#D97706"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial Rounded MT Bold", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": False,
    "font.size": 7.2,
    "text.color": INK_BLACK,
    "axes.linewidth": 0.68,
    "axes.edgecolor": INK_SPINE,
    "xtick.labelsize": 6.2,
    "xtick.color": INK_SPINE,
    "xtick.labelcolor": INK_BLACK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def trunc(s, n=68):
    s = " ".join((s or "").split())
    if not s:
        return "[silence / no speech output]"
    return s if len(s) <= n else s[:n - 3].rstrip(" .") + "..."


def draw_track(ax, t_axis, env, segs, win_rel, fill_col, line_col, wash_col,
               row_lbl, lbl_col, quote_txt, verdict_txt, verdict_col,
               trig_rel=None, sup_rels=None, show_xlabel=False, xlo=-3.0, xhi=6.0):
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-1.46, 1.50)
    w0, w1 = max(xlo, win_rel[0]), min(xhi, win_rel[1])
    if w1 > w0:
        ax.axvspan(w0, w1, color=wash_col, alpha=0.88, lw=0, zorder=0)
    ax.axvline(0.0, color=SLATE_USR, lw=0.72, ls="--", zorder=2)
    ax.axhline(0.0, color="#E5EBF2", lw=0.50, zorder=1)
    ax.grid(True, axis="x", color=GRID_COL, lw=0.38, zorder=0)

    if env is not None:
        e = np.asarray(env, dtype=np.float64) * 0.72
        ax.fill_between(t_axis, -e, e, color=fill_col, alpha=0.52, lw=0, zorder=3)
        ax.plot(t_axis, e, color=line_col, lw=0.56, alpha=0.90, zorder=4)
        ax.plot(t_axis, -e, color=line_col, lw=0.56, alpha=0.90, zorder=4)

    if segs:
        for a, b in segs:
            ac, bc = max(xlo, a), min(xhi, b)
            if bc > ac:
                ax.barh(-0.94, bc - ac, left=ac, height=0.14, color=line_col, alpha=0.84, edgecolor="none", zorder=5)

    # Shield suppression span bar (soft rose bar along lower strip, zero overlap with wake marker!)
    has_sup = False
    if sup_rels:
        in_sup = [t for t in sup_rels if xlo <= t <= xhi]
        if in_sup:
            has_sup = True
            s_lo, s_hi = min(in_sup), max(in_sup)
            ax.barh(-1.24, max(0.28, s_hi - s_lo), left=s_lo, height=0.13, color=ROSE_PINK, alpha=0.78, edgecolor="none", zorder=6)
            step_w = "step" if len(sup_rels) == 1 else "steps"
            # Place SHIELD label on left if wake marker sits immediately to the right
            if trig_rel is not None and abs(trig_rel - s_hi) < 1.8 and s_lo > xlo + 1.8:
                ax.text(s_lo - 0.12, -1.25, f"SHIELD ({len(sup_rels)} {step_w})", ha="right", va="center",
                        fontsize=5.0, fontweight="bold", color=ROSE_DARK, zorder=8)
            else:
                lbl_x = min(s_hi + 0.14, xhi - 2.2)
                ax.text(lbl_x, -1.25, f"SHIELD ({len(sup_rels)} {step_w})", ha="left", va="center",
                        fontsize=5.0, fontweight="bold", color=ROSE_DARK, zorder=8)

    # Online BRIDGE wake trigger marker
    if trig_rel is not None and xlo <= trig_rel <= xhi:
        ax.axvline(trig_rel, color=AMBER_MARK, lw=1.12, ls="-", zorder=6)
        ax.plot(trig_rel, -1.24, marker="^", ms=3.8, mfc=AMBER_MARK, mec=INK_SPINE, mew=0.40, zorder=7)
        if (not has_sup) or (trig_rel > max(in_sup) + 0.25):
            lbl_x = min(trig_rel + 0.14, xhi - 2.0)
            ax.text(lbl_x, -1.25, f"BRIDGE wake ({trig_rel:+.2f}s)", ha="left", va="center",
                    fontsize=5.0, fontweight="bold", color="#A85B04", zorder=8)

    if quote_txt:
        ax.text(xlo + 0.11, 1.38, quote_txt, ha="left", va="top",
                fontsize=5.2, color="#1F2937", zorder=8)
    if verdict_txt:
        ax.text(xhi - 0.10, 1.38, verdict_txt, ha="right", va="top",
                fontsize=5.3, fontweight="bold", color=verdict_col, zorder=8)

    ax.set_yticks([])
    ax.set_ylabel(row_lbl, rotation=0, ha="right", va="center", labelpad=4.5,
                  fontsize=5.9, fontweight="bold", color=lbl_col)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COL)
    ax.spines["left"].set_linewidth(0.70)
    xticks = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
    ax.set_xticks(xticks)
    if show_xlabel:
        ax.set_xticklabels(["-3", "-2", "-1", "0", "+1", "+2", "+3", "+4", "+5", "+6"])
        ax.spines["bottom"].set_color(INK_SPINE)
        ax.spines["bottom"].set_linewidth(0.72)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.spines["bottom"].set_color(GRID_COL)
        ax.spines["bottom"].set_linewidth(0.50)


def render_plate(bb_key, bb_title, case_keys, letter_offset, cases_data, out_pdf, out_png):
    n_cases = len(case_keys)
    fig = plt.figure(figsize=(6.54, 8.20), dpi=420)
    outer = gridspec.GridSpec(
        n_cases, 1, hspace=0.35,
        left=0.094, right=0.988, top=0.966, bottom=0.044,
    )

    for ci, ck in enumerate(case_keys):
        cd = cases_data[ck]
        act = cd["action"]
        is_speak = act in ("turn_taking", "interrupt_user")
        wash = ICE_WASH if is_speak else BLUSH_WSH
        t_axis = np.arange(len(cd["base_env"])) * float(cd["bin_s"]) + float(cd["rel_lo"])
        win_rel = cd["win_rel"]

        sub = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[ci, 0], hspace=0.07)
        ax_u = fig.add_subplot(sub[0, 0])
        ax_b = fig.add_subplot(sub[1, 0])
        ax_r = fig.add_subplot(sub[2, 0])

        # User stream track
        u_tag = f"Eval window: {win_rel[0]:+.1f}s to {win_rel[1]:+.1f}s"
        u_desc = "User audio + bystander distractor" if act == "ignore" else (
                 "User urgent speech (mid-utterance target)" if act == "interrupt_user" else
                 "User speech + turn-end / pause anchor (t=0)")
        draw_track(
            ax_u, t_axis, cd["user_env"], [], win_rel,
            "#94A3B8", SLATE_USR, wash,
            "User\nAudio", SLATE_USR,
            u_desc, u_tag, SLATE_USR, show_xlabel=False,
        )

        # Native Baseline track
        bI, bJ = int(cd["base_I"]), int(cd["base_J"])
        rI, rJ = int(cd["bridge_I"]), int(cd["bridge_J"])
        b_txt = trunc(cd.get("base_text", ""), 64)
        r_txt = trunc(cd.get("bridge_text", ""), 64)

        if bJ == 0:
            if bI == 0:
                b_verdict = "FAIL (I=0, leaked speech)" if not is_speak else "FAIL (I=0, missed window)"
            else:
                b_verdict = "PARTIAL (I=1, S=0)"
            b_vcol = FAIL_RED
            b_fcol, b_lcol = "#DF97A8", FAIL_RED
        else:
            b_verdict = "PASS (I=1, S=1)"
            b_vcol = PASS_GRN
            b_fcol, b_lcol = "#9FB2C8", SLATE_USR

        draw_track(
            ax_b, t_axis, cd["base_env"], cd["base_segs"], win_rel,
            b_fcol, b_lcol, wash,
            "Native\nBase", SLATE_USR,
            f'Output: "{b_txt}"', b_verdict, b_vcol, show_xlabel=False,
        )

        # +BRIDGE track
        if rJ == 1 and bJ == 0:
            r_verdict = "RESCUED (I=1, S=1)"
            r_fcol, r_lcol = ("#79A8DF", HERO_BLUE) if is_speak else ("#E38CAA", ROSE_PINK)
            r_vcol = DEEP_BLUE if is_speak else ROSE_DARK
        elif rI == 1 and bI == 0:
            r_verdict = "TIMING RESCUED (I=1, S=0)"
            r_fcol, r_lcol = ("#79A8DF", HERO_BLUE) if is_speak else ("#E38CAA", ROSE_PINK)
            r_vcol = "#A85B04"
        elif rJ == 1:
            r_verdict = "KEPT (I=1, S=1)"
            r_fcol, r_lcol = "#7BBFB4", TEAL_SAFE
            r_vcol = PASS_GRN
        else:
            r_verdict = f"BOUNDARY (I={rI}, S={0 if cd.get('bridge_S') != 1 else 1})"
            r_fcol, r_lcol = "#C5CFD9", SLATE_USR
            r_vcol = "#A85B04"

        draw_track(
            ax_r, t_axis, cd["bridge_env"], cd["bridge_segs"], win_rel,
            r_fcol, r_lcol, wash,
            "+BRIDGE\n(Ours)", DEEP_BLUE if is_speak else ROSE_DARK,
            f'Output: "{r_txt}"', r_verdict, r_vcol,
            trig_rel=cd.get("trig_rel"), sup_rels=cd.get("sup_rels"),
            show_xlabel=(ci == n_cases - 1),
        )

        top_box = ax_u.get_position()
        panel_letter = chr(ord("a") + letter_offset + ci)
        fig.text(
            top_box.x0, top_box.y1 + 0.006,
            f"({panel_letter}) {bb_title} - {cd['label']}  [Fold {cd['fold']}, {cd['sid']}]",
            ha="left", va="bottom", fontsize=6.45, fontweight="bold", color=INK_BLACK,
        )

    x_mid = 0.5 * (0.094 + 0.988)
    fig.text(
        x_mid, 0.009,
        "Time Relative to Event Anchor  $t - t_{\\mathrm{anchor}}$ (s)   (Shaded band: eval window; bottom bars: Whisper ASR speech spans)",
        ha="center", va="bottom", fontsize=6.6, color=INK_BLACK,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print("SAVED_US_PLATE:", out_pdf.name, "->", out_png.name)


def main():
    scr = Path(os.environ.get("BRIDGE_DATA_DIR", "artifacts/data"))
    cases_data = json.loads((scr / "appendix_40_us_cases_data.json").read_text())

    fig_dir = Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures"))
    plates = [
        ("minicpm",     "MiniCPM-o 4.5", [f"minicpm_{i:02d}" for i in range(0, 5)], 0, "fig_app_us_cases_minicpm_p1"),
        ("minicpm",     "MiniCPM-o 4.5", [f"minicpm_{i:02d}" for i in range(5, 10)], 5, "fig_app_us_cases_minicpm_p2"),
        ("freeze_omni", "Freeze-Omni",   [f"freeze_omni_{i:02d}" for i in range(0, 5)], 0, "fig_app_us_cases_freeze_omni_p1"),
        ("freeze_omni", "Freeze-Omni",   [f"freeze_omni_{i:02d}" for i in range(5, 10)], 5, "fig_app_us_cases_freeze_omni_p2"),
        ("moshi",       "Moshi",         [f"moshi_{i:02d}" for i in range(0, 5)], 0, "fig_app_us_cases_moshi_p1"),
        ("moshi",       "Moshi",         [f"moshi_{i:02d}" for i in range(5, 10)], 5, "fig_app_us_cases_moshi_p2"),
    ]
    if "lychee_00" in cases_data:
        plates += [
            ("lychee", "Lychee-FD 13B", [f"lychee_{i:02d}" for i in range(0, 5)], 0, "fig_app_us_cases_lychee_p1"),
            ("lychee", "Lychee-FD 13B", [f"lychee_{i:02d}" for i in range(5, 10)], 5, "fig_app_us_cases_lychee_p2"),
        ]
    for bb_key, bb_title, ckeys, loff, stem in plates:
        render_plate(bb_key, bb_title, ckeys, loff, cases_data, fig_dir / f"{stem}.pdf", scr / f"{stem}.png")


if __name__ == "__main__":
    main()
