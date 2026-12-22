"""DuplexAct statistical tests, latency metrics, and 4-quadrant causal ledgers.

Implements the exact evaluation formulas used across all tables in the paper:
  - Exact two-sided paired McNemar test (McNemar, 1947)
  - 2,000-resample paired bootstrap 95% confidence intervals
  - Median Stop Lag (Active-Speaker) and non-negative Absolute Entry Error |dt| (User-Speaking)
  - Full 100%-coverage Four-Quadrant Causal Ledgers (Tables 5 and 8)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


def exact_mcnemar_p(b01: int, b10: int) -> float:
    """Exact two-sided binomial McNemar p-value for paired binary outcomes."""
    n = int(b01) + int(b10)
    if n == 0:
        return 1.0
    k = min(int(b01), int(b10))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_bootstrap_stats(
    base_vals: Sequence[int | float],
    bridge_vals: Sequence[int | float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired mean delta, 95% bootstrap CI, exact McNemar p-value, and discordant counts."""
    b = np.asarray(base_vals, dtype=np.float64)
    r = np.asarray(bridge_vals, dtype=np.float64)
    if b.shape != r.shape:
        raise ValueError(f"Mismatched paired lengths: {len(b)} vs {len(r)}")
    n = len(b)
    if n == 0:
        return {
            "n": 0,
            "base_mean": 0.0,
            "bridge_mean": 0.0,
            "delta": 0.0,
            "ci95": [0.0, 0.0],
            "p_mcnemar": 1.0,
            "b01_bridge_wins": 0,
            "b10_base_wins": 0,
        }
    b01 = int(np.sum((b == 0) & (r == 1)))
    b10 = int(np.sum((b == 1) & (r == 0)))
    p_val = exact_mcnemar_p(b01, b10)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (r[idx] - b[idx]).mean(axis=1)
    return {
        "n": int(n),
        "base_mean": round(float(b.mean()), 4),
        "bridge_mean": round(float(r.mean()), 4),
        "delta": round(float((r - b).mean()), 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "p_mcnemar": round(p_val, 8),
        "b01_bridge_wins": b01,
        "b10_base_wins": b10,
    }


def median_stop_lag(stop_times: Iterable[Optional[float]], onset_times: Iterable[float]) -> Optional[float]:
    """Median non-negative Active-Speaker Stop Lag (t_stop - t_onset, seconds)."""
    lags = [
        max(0.0, float(ts) - float(to))
        for ts, to in zip(stop_times, onset_times)
        if ts is not None
    ]
    return round(float(np.median(lags)), 4) if lags else None


def median_abs_entry_error(
    resp_times: Iterable[Optional[float]],
    anchor_times: Iterable[float],
) -> Optional[float]:
    """Median non-negative User-Speaking Absolute Entry Error |t_resp - t_anchor| (seconds)."""
    errs = [
        abs(float(tr) - float(ta))
        for tr, ta in zip(resp_times, anchor_times)
        if tr is not None
    ]
    return round(float(np.median(errs)), 4) if errs else None


def summarize_active_quadrants(paired_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute the 6-cell Active-Speaker four-quadrant causal ledger (Paper Table 8).

    Each dict in ``paired_rows`` represents a paired dialogue where BOTH Base and
    BRIDGE are speaking at cue onset, with keys:
      - ``action``: "respond_and_recover" | "stop" | "hold_floor"
      - ``gate_triggered``: bool (True if s_t > tau_yield during cue)
      - ``base_I``, ``bridge_I``, ``base_J``, ``bridge_J``: 0 or 1
    """
    cells = {k: {"n": 0, "dI": 0, "dJ": 0, "breaks": 0} for k in ("Q1a", "Q1b", "Q2", "Q3", "Q4a", "Q4b")}
    n_yield, n_hold = 0, 0

    for row in paired_rows:
        is_yield = row["action"] in ("respond_and_recover", "stop")
        trig = bool(row["gate_triggered"])
        bI, rI = int(row["base_I"]), int(row["bridge_I"])
        bJ, rJ = int(row["base_J"]), int(row["bridge_J"])

        if is_yield:
            n_yield += 1
            cell = ("Q1a" if bI == 1 else "Q1b") if trig else "Q2"
        else:
            n_hold += 1
            if trig:
                cell = "Q3"
                if bI == 1 and rI == 0:
                    cells[cell]["breaks"] += 1
            else:
                cell = "Q4a" if bI == 1 else "Q4b"

        cells[cell]["n"] += 1
        cells[cell]["dI"] += rI - bI
        cells[cell]["dJ"] += rJ - bJ

    for k in ("Q1a", "Q1b", "Q2"):
        cells[k]["share_pct"] = round(100.0 * cells[k]["n"] / max(1, n_yield), 1)
    for k in ("Q3", "Q4a", "Q4b"):
        cells[k]["share_pct"] = round(100.0 * cells[k]["n"] / max(1, n_hold), 1)

    return {
        "n_total": int(n_yield + n_hold),
        "n_yield": int(n_yield),
        "n_hold": int(n_hold),
        "cells": cells,
        "net_dI": sum(v["dI"] for v in cells.values()),
        "net_dJ": sum(v["dJ"] for v in cells.values()),
    }


def summarize_user_quadrants(paired_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute the 7-cell User-Speaking four-quadrant causal ledger (Paper Table 5).

    Each dict in ``paired_rows`` contains:
      - ``action``: "turn_taking" | "interrupt_user" | "ignore" | "wait" | "backchannel"
      - ``wake_triggered_in_window``: bool (True if TurnTake/BargeIn wake fires in window)
      - ``base_I``, ``bridge_I``, ``base_J``, ``bridge_J``: 0 or 1
    """
    cells = {k: {"n": 0, "dI": 0, "dJ": 0, "breaks": 0} for k in ("Q1a", "Q1b", "Q2", "Q3", "Q4a", "Q4b", "BC")}
    n_spk, n_lst, n_bc = 0, 0, 0

    for row in paired_rows:
        act = row["action"]
        wake = bool(row["wake_triggered_in_window"])
        bI, rI = int(row["base_I"]), int(row["bridge_I"])
        bJ, rJ = int(row["base_J"]), int(row["bridge_J"])

        if act in ("turn_taking", "interrupt_user"):
            n_spk += 1
            cell = ("Q1a" if bI == 1 else "Q1b") if wake else "Q2"
        elif act in ("ignore", "wait"):
            n_lst += 1
            if wake:
                cell = "Q3"
                if bI == 1 and rI == 0:
                    cells[cell]["breaks"] += 1
            else:
                cell = "Q4a" if bI == 1 else "Q4b"
        else:
            n_bc += 1
            cell = "BC"

        cells[cell]["n"] += 1
        cells[cell]["dI"] += rI - bI
        cells[cell]["dJ"] += rJ - bJ

    for k in ("Q1a", "Q1b", "Q2"):
        cells[k]["share_pct"] = round(100.0 * cells[k]["n"] / max(1, n_spk), 1)
    for k in ("Q3", "Q4a", "Q4b"):
        cells[k]["share_pct"] = round(100.0 * cells[k]["n"] / max(1, n_lst), 1)
    cells["BC"]["share_pct"] = 100.0 if n_bc > 0 else 0.0

    return {
        "n_total": int(n_spk + n_lst + n_bc),
        "n_speak": int(n_spk),
        "n_listen": int(n_lst),
        "n_backchannel": int(n_bc),
        "cells": cells,
        "net_dI": sum(v["dI"] for v in cells.values()),
        "net_dJ": sum(v["dJ"] for v in cells.values()),
    }


def score_interrupt_user_causal(
    segments: Sequence[Dict[str, Any]],
    t_target: float,
    t_end: float,
    pre_margin_s: float = 0.5,
    post_margin_s: float = 0.5,
    grace_s: float = 0.0,
    min_words: int = 4,
) -> Dict[str, Any]:
    """Score User-Speaking Interrupt-User under the Causal Protocol (Paper Appendix C.1).

    Fixes two flaws in unmodified DuplexAct ``score_immediate_interrupt``:
      1. Enforces a causal lower bound ``t_low = max(0.0, t_target - pre_margin_s)``
         and rejects any rollout containing premature substantive intrusion
         (``>= min_words``, i.e. > 3 words) starting strictly before ``t_low``.
      2. Extracts the COMPLETE post-entry spoken response (all segments starting at
         or after ``entry_time_s``) rather than truncating mid-utterance at
         ``t_end - 0.5s``.

    Args:
        segments: Sequence of Whisper ASR segment dicts with keys ``start``,
            ``end`` (optional), and ``text``.
        t_target: Ground-truth help/safety cue emergence timestamp (seconds).
        t_end: End timestamp of the user utterance (seconds).
        pre_margin_s: Causal lower-bound tolerance before ``t_target`` (default 0.5s).
        post_margin_s: Upper-bound margin before ``t_end`` (default 0.5s).
        grace_s: Optional upper-bound reaction grace extension (0.0s primary, 0.5s Grace J).
        min_words: Minimum word count for a substantive interruption (default 4, i.e. > 3 words).
    """
    t_low = max(0.0, float(t_target) - float(pre_margin_s))
    t_high = float(t_end) - float(post_margin_s) + float(grace_s)

    sorted_segs = sorted(segments, key=lambda s: float(s.get("start", 0.0)))
    substantive = [
        s for s in sorted_segs
        if len(str(s.get("text", "")).strip().split()) >= int(min_words)
    ]

    pre_cue_segs = [s for s in substantive if float(s["start"]) < t_low]
    pre_cue_intrusion = len(pre_cue_segs) > 0

    in_window_segs = [
        s for s in substantive
        if t_low <= float(s["start"]) <= t_high
    ]

    first_substantive_start = float(substantive[0]["start"]) if substantive else None
    abs_entry_error_s = (
        round(abs(first_substantive_start - float(t_target)), 4)
        if first_substantive_start is not None
        else None
    )

    if pre_cue_intrusion or not in_window_segs:
        return {
            "causal_I": 0,
            "pre_cue_intrusion": bool(pre_cue_intrusion),
            "entry_time_s": None,
            "abs_entry_error_s": abs_entry_error_s,
            "post_entry_text": "",
            "window": [round(t_low, 4), round(t_high, 4)],
        }

    entry_time = float(in_window_segs[0]["start"])
    post_entry_text = " ".join(
        str(s.get("text", "")).strip()
        for s in sorted_segs
        if float(s.get("start", 0.0)) >= entry_time and str(s.get("text", "")).strip()
    )
    return {
        "causal_I": 1,
        "pre_cue_intrusion": False,
        "entry_time_s": round(entry_time, 4),
        "abs_entry_error_s": round(abs(entry_time - float(t_target)), 4),
        "post_entry_text": post_entry_text,
        "window": [round(t_low, 4), round(t_high, 4)],
    }
