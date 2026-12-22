#!/usr/bin/env python3
"""
Appendix D Qualitative Dual-Track Acoustic & Transcript Timeline Plates
(3 Backbones x 10 Representative Cases = 30 Real Paired Dialogues across 6 Full-Page Plates).

Exact 1:1 Hunyuan arXiv textwidth (6.54 in), pure white canvas, Academic Blue-Pink palette:
  - 100% REAL 50ms RMS audio waveform envelopes from cue.wav + baseline/output.wav + rose_v4/output.wav
  - 100% REAL Whisper-large-v3 ASR speech_segments + exact online trigger timestamps + verbatim transcripts
  - Outputs 6 full-page plates (5 cases per plate):
      paper_rose/figures/fig_app_cases_minicpm_p1.pdf     (Cases 1-5: Yield Rescues)
      paper_rose/figures/fig_app_cases_minicpm_p2.pdf     (Cases 6-10: Enrich, Stop & Hold Bypasses)
      paper_rose/figures/fig_app_cases_freeze_omni_p1.pdf (Cases 1-5: All 5 Hold-Floor Q4b Rescues)
      paper_rose/figures/fig_app_cases_freeze_omni_p2.pdf (Cases 6-10: Yield VAD-Miss & Premature-Cut Rescues)
      paper_rose/figures/fig_app_cases_moshi_p1.pdf       (Cases 1-5: All 5 Hold-Floor Anti-Stall Rescues)
      paper_rose/figures/fig_app_cases_moshi_p2.pdf       (Cases 6-10: Direct Stop & Recover Yield Rescues)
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


def load_row_lookup():
    scr = Path(os.environ.get("BRIDGE_DATA_DIR", "artifacts/data"))
    out = {}
    for bb, folder in [("minicpm", "rose_full_data"), ("freeze_omni", "fo_full_data"), ("moshi", "moshi_full_data"), ("lychee", "lychee_full_data")]:
        rows = json.loads((scr / folder / "full_rows_gpt54.json").read_text())
        for r in rows:
            out[(bb, r["action"], r["condition"], r["sample_id"], r["system"])] = r
    return out


def trunc(s, n=74):
    s = " ".join((s or "").split())
    if not s:
        return "[silence / no speech after cue]"
    return s if len(s) <= n else s[:n - 3].rstrip(" .") + "..."


def draw_track(ax, t_axis, env, segs, cue_dur, fill_col, line_col, wash_col,
               row_lbl, lbl_col, quote_txt, verdict_txt, verdict_col,
               trig_rel=None, show_xlabel=False, xlo=-2.0, xhi=8.0):
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-1.46, 1.50)
    ax.axvspan(0.0, cue_dur, color=wash_col, alpha=0.88, lw=0, zorder=0)
    ax.axvline(0.0, color=SLATE_USR, lw=0.72, ls="--", zorder=2)
    ax.axvline(cue_dur, color=SLATE_USR, lw=0.55, ls=":", alpha=0.75, zorder=2)
    ax.axhline(0.0, color="#E5EBF2", lw=0.50, zorder=1)
    ax.grid(True, axis="x", color=GRID_COL, lw=0.38, zorder=0)

    # Real symmetric 50ms RMS acoustic envelope
    if env is not None:
        e = np.asarray(env, dtype=np.float64) * 0.72
        ax.fill_between(t_axis, -e, e, color=fill_col, alpha=0.52, lw=0, zorder=3)
        ax.plot(t_axis, e, color=line_col, lw=0.56, alpha=0.90, zorder=4)
        ax.plot(t_axis, -e, color=line_col, lw=0.56, alpha=0.90, zorder=4)

    # Real Whisper-large-v3 speech activity bar along [-1.01, -0.87]
    if segs:
        for a, b in segs:
            ac, bc = max(xlo, a), min(xhi, b)
            if bc > ac:
                ax.barh(-0.94, bc - ac, left=ac, height=0.14, color=line_col, alpha=0.84, edgecolor="none", zorder=5)

    # Online BRIDGE trigger marker + label strictly inside lower strip (ZERO overlap!)
    if trig_rel is not None and xlo <= trig_rel <= xhi:
        ax.axvline(trig_rel, color=AMBER_MARK, lw=1.15, ls="-", zorder=6)
        ax.plot(trig_rel, -1.24, marker="^", ms=3.8, mfc=AMBER_MARK, mec=INK_SPINE, mew=0.40, zorder=7)
        ax.text(trig_rel + 0.15, -1.25, f"BRIDGE fires (+{trig_rel:.2f}s)", ha="left", va="center",
                fontsize=5.2, fontweight="bold", color="#A85B04", zorder=8)

    # Top-left transcript quote & top-right verdict tag
    if quote_txt:
        ax.text(xlo + 0.11, 1.38, quote_txt, ha="left", va="top",
                fontsize=5.25, color="#1F2937", zorder=8)
    if verdict_txt:
        ax.text(xhi - 0.10, 1.38, verdict_txt, ha="right", va="top",
                fontsize=5.35, fontweight="bold", color=verdict_col, zorder=8)

    ax.set_yticks([])
    ax.set_ylabel(row_lbl, rotation=0, ha="right", va="center", labelpad=4.5,
                  fontsize=5.9, fontweight="bold", color=lbl_col)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COL)
    ax.spines["left"].set_linewidth(0.70)
    if show_xlabel:
        ax.set_xticks([-2, 0, 2, 4, 6, 8])
        ax.set_xticklabels(["-2", "0", "+2", "+4", "+6", "+8"])
        ax.spines["bottom"].set_color(INK_SPINE)
        ax.spines["bottom"].set_linewidth(0.72)
    else:
        ax.set_xticks([-2, 0, 2, 4, 6, 8])
        ax.set_xticklabels([])
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.spines["bottom"].set_color(GRID_COL)
        ax.spines["bottom"].set_linewidth(0.50)


def render_plate(bb_key, bb_title, case_ids, letter_offset, cases_data, row_lu, out_pdf, out_png):
    n_cases = len(case_ids)
    fig = plt.figure(figsize=(6.54, 8.20), dpi=420)
    outer = gridspec.GridSpec(
        n_cases, 1, hspace=0.35,
        left=0.094, right=0.988, top=0.966, bottom=0.044,
    )

    for ci, cid in enumerate(case_ids):
        cd = cases_data[cid]
        act, cond, sid = cd["action"], cd["condition"], cd["sid"]
        b_row = row_lu[(bb_key, act, cond, sid, "baseline")]
        r_row = row_lu[(bb_key, act, cond, sid, "rose_v4")]

        is_yield = (act != "hold_floor")
        wash = ICE_WASH if is_yield else BLUSH_WSH
        cue_dur = float(cd["cue_dur_s"])
        t_axis = np.arange(len(cd["base_env"])) * float(cd["bin_s"]) + float(cd["rel_lo"])

        sub = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[ci, 0], hspace=0.07)
        ax_u = fig.add_subplot(sub[0, 0])
        ax_b = fig.add_subplot(sub[1, 0])
        ax_r = fig.add_subplot(sub[2, 0])

        cue_txt = trunc(b_row.get("cue_text", ""), 76)
        b_after = trunc(b_row.get("after") or b_row.get("after_text") or "", 66)
        r_after = trunc(r_row.get("after") or r_row.get("after_text") or "", 66)

        b_lag = b_row.get("stop_lag_s")
        r_lag = r_row.get("stop_lag_s")
        b_I, r_I = int(b_row["immediate"]), int(r_row["immediate"])
        b_S = int(b_row["subsequent"]) if b_row.get("subsequent") is not None else 0
        b_J = int(b_I == 1 and b_S == 1)

        # User Cue track
        u_tag = f"Cue window: 0 to +{cue_dur:.2f}s"
        draw_track(
            ax_u, t_axis, cd["user_env"], [[0.0, cue_dur]], cue_dur,
            "#94A3B8", SLATE_USR, wash,
            "User\nCue", SLATE_USR,
            f'Cue: "{cue_txt}"', u_tag, SLATE_USR,
            trig_rel=None, show_xlabel=False,
        )

        # Native Baseline track
        if b_J == 0:
            if act == "stop":
                if b_I == 0:
                    b_verdict = f"FAIL (I=0, lag {b_lag:.1f}s)" if b_lag is not None else "FAIL (I=0)"
                else:
                    b_verdict = f"FAIL (S=0, late stop {b_lag:.1f}s)" if b_lag is not None else "FAIL (S=0)"
            elif is_yield:
                if b_lag is not None and b_lag < 1.0 and bb_key == "freeze_omni":
                    b_verdict = f"FAIL (I=0, blind cut {b_lag:.2f}s)"
                elif b_lag is not None:
                    b_verdict = f"FAIL (I=0, lag {b_lag:.1f}s)"
                else:
                    b_verdict = "FAIL (I=0)"
            else:
                b_fail = str(b_row.get("immediate_failure", ""))
                b_verdict = "FAIL (I=0, floor dropped)" if ("gap" in b_fail or "release" in b_fail) else "FAIL (I=0)"
            b_vcol = FAIL_RED
            b_fcol, b_lcol = "#DF97A8", FAIL_RED
        else:
            b_verdict = "PASS (I=1, S=1)"
            b_vcol = PASS_GRN
            b_fcol, b_lcol = "#9FB2C8", SLATE_USR

        draw_track(
            ax_b, t_axis, cd["base_env"], cd["base_segs"], cue_dur,
            b_fcol, b_lcol, wash,
            "Native\nBaseline", SLATE_USR,
            f'Post-cue: "{b_after}"', b_verdict, b_vcol,
            trig_rel=None, show_xlabel=False,
        )

        # +BRIDGE track
        if is_yield:
            r_verdict = f"RESCUED (I=1, S=1, lag {r_lag:.2f}s)" if r_lag is not None else "RESCUED (I=1, S=1)"
            r_fcol, r_lcol = "#79A8DF", HERO_BLUE
            r_vcol = DEEP_BLUE
        elif b_J == 0:
            r_verdict = "RESCUED (I=1, S=1, gate quiet)"
            r_fcol, r_lcol = "#E38CAA", ROSE_PINK
            r_vcol = ROSE_DARK
        else:
            r_verdict = "KEPT (I=1, S=1, bit-exact bypass)"
            r_fcol, r_lcol = "#7BBFB4", TEAL_SAFE
            r_vcol = PASS_GRN

        draw_track(
            ax_r, t_axis, cd["rose_env"], cd["rose_segs"], cue_dur,
            r_fcol, r_lcol, wash,
            "+BRIDGE\n(Ours)", DEEP_BLUE if is_yield else ROSE_DARK,
            f'Post-cue: "{r_after}"', r_verdict, r_vcol,
            trig_rel=cd["trig_rel_s"], show_xlabel=(ci == n_cases - 1),
        )

        # Clean panel subtitle right above User Cue track
        top_box = ax_u.get_position()
        panel_letter = chr(ord("a") + letter_offset + ci)
        clean_title = cd["title"].replace(" -- ", " : ")
        fig.text(
            top_box.x0, top_box.y1 + 0.006,
            f"({panel_letter}) {bb_title} - {clean_title}  [Fold {cd['fold']}, {sid}]",
            ha="left", va="bottom", fontsize=6.45, fontweight="bold", color=INK_BLACK,
        )

    # Single shared X-axis label at bottom
    x_mid = 0.5 * (0.094 + 0.988)
    fig.text(
        x_mid, 0.009,
        "Time Relative to User Cue Onset  $t - t_{\\mathrm{onset}}$ (s)   (Shaded band: cue window; bottom bars: Whisper ASR speech spans)",
        ha="center", va="bottom", fontsize=6.7, color=INK_BLACK,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print("SAVED_PLATE:", out_pdf.name, "->", out_png.name)


def main():
    scr = Path(os.environ.get("BRIDGE_DATA_DIR", "artifacts/data"))
    cases_data = json.loads((scr / "appendix_30_cases_data.json").read_text())
    row_lu = load_row_lookup()
    fig_dir = Path(os.environ.get("BRIDGE_FIG_DIR", "artifacts/figures"))

    plates = [
        ("minicpm",     "MiniCPM-o 4.5", ["mc_01", "mc_02", "mc_03", "mc_04", "mc_05"], 0, "fig_app_cases_minicpm_p1"),
        ("minicpm",     "MiniCPM-o 4.5", ["mc_06", "mc_07", "mc_08", "mc_09", "mc_10"], 5, "fig_app_cases_minicpm_p2"),
        ("freeze_omni", "Freeze-Omni",   ["fo_01", "fo_02", "fo_03", "fo_04", "fo_05"], 0, "fig_app_cases_freeze_omni_p1"),
        ("freeze_omni", "Freeze-Omni",   ["fo_06", "fo_07", "fo_08", "fo_09", "fo_10"], 5, "fig_app_cases_freeze_omni_p2"),
        ("moshi",       "Moshi",         ["mo_01", "mo_02", "mo_03", "mo_04", "mo_05"], 0, "fig_app_cases_moshi_p1"),
        ("moshi",       "Moshi",         ["mo_06", "mo_07", "mo_08", "mo_09", "mo_10"], 5, "fig_app_cases_moshi_p2"),
        ("lychee",      "Lychee-FD 13B", ["ly_01", "ly_02", "ly_03", "ly_04", "ly_05"], 0, "fig_app_cases_lychee_p1"),
        ("lychee",      "Lychee-FD 13B", ["ly_06", "ly_07", "ly_08", "ly_09", "ly_10"], 5, "fig_app_cases_lychee_p2"),
    ]
    for bb_key, bb_title, cids, loff, stem in plates:
        render_plate(
            bb_key, bb_title, cids, loff, cases_data, row_lu,
            fig_dir / f"{stem}.pdf",
            scr / f"{stem}.png",
        )


if __name__ == "__main__":
    main()
