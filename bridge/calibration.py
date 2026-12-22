"""Finite-sample peak-quantile threshold calibration & native AUROC audit (Eqs. 3-4).

All thresholds tau_alpha^(c) are calibrated strictly on held-out validation negative
clips using clip-level peak scores:
    tau_alpha^(c) = inf { tau : (1 / |D_val^-(c)|) * sum_x I[max_t s_t^(c) > tau] <= alpha }.

Polarity note (User-Speaking SHIELD audit):
    Native backbone probability p_speak measures tendency to SPEAK. On the SHIELD
    axis (positive = bystander distractor where model should STAY SILENT; negative =
    valid turn-end / urgent cue where model should SPEAK), native silence/shield
    confidence is (1 - max_t p_speak), ensuring higher score = stronger shielding.
"""

from __future__ import annotations

from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from bridge.roles import USER_UNSEEN_CONDS


def logits_to_listen_margins(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert 4-primitive listening logits [..., 4] into scale-invariant margins (Eq. 4).

    Classes: 0=HOLD, 1=SHIELD, 2=TURN_TAKE, 3=BARGE_IN.
      - s_shield = l_1 - max(l_2, l_3)
      - s_turn   = l_2 - max(l_0, l_1)
      - s_barge  = l_3 - max(l_0, l_1)
    """
    arr = np.asarray(logits, dtype=np.float32)
    s_shield = arr[..., 1] - np.maximum(arr[..., 2], arr[..., 3])
    s_turn = arr[..., 2] - np.maximum(arr[..., 0], arr[..., 1])
    s_barge = arr[..., 3] - np.maximum(arr[..., 0], arr[..., 1])
    return s_shield, s_turn, s_barge


def peak_quantile_threshold(neg_peak_scores: Sequence[float], alpha: float) -> float:
    """Compute exact validation upper-(1-alpha) quantile over clip-level peak negative scores (Eq. 3)."""
    neg = np.asarray(neg_peak_scores, dtype=np.float64)
    if neg.size == 0:
        raise ValueError("Cannot calibrate threshold on empty validation negative set.")
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must lie in [0, 1), got {alpha}")
    if alpha == 0.0:
        return float(np.max(neg))
    return float(np.quantile(neg, 1.0 - alpha, method="higher"))


def calibrate_binary_gate(
    pos_peak_scores: Sequence[float],
    neg_peak_scores: Sequence[float],
    alphas: Tuple[float, ...] = (0.0, 0.015, 0.035, 0.05),
    domains: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Audit Active-Speaker binary gate on validation clip peaks (overall + within-domain AUROC)."""
    pos = np.asarray(pos_peak_scores, dtype=np.float64)
    neg = np.asarray(neg_peak_scores, dtype=np.float64)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]

    report: Dict[str, Any] = {
        "n_val_pos": int(len(pos)),
        "n_val_neg": int(len(neg)),
        "auroc_all": round(float(roc_auc_score(y, s)), 4),
        "taus": {},
    }

    if domains is not None:
        dom_arr = np.asarray(list(domains))
        for dom_name in ("synth", "real"):
            mask = dom_arr == dom_name
            if mask.sum() > 0 and len(set(y[mask].tolist())) == 2:
                report[f"auroc_{dom_name}"] = round(float(roc_auc_score(y[mask], s[mask])), 4)

    for a in alphas:
        tau = peak_quantile_threshold(neg, a)
        report["taus"][str(a)] = {
            "tau": round(tau, 4),
            "val_tpr": round(float((pos > tau).mean()), 4),
            "val_fpr": round(float((neg > tau).mean()), 4),
        }
    return report


def calibrate_four_way_gate(
    val_clips: List[Dict[str, Any]],
    val_logits_by_key: Dict[str, np.ndarray],
    val_roles_by_key: Dict[str, List[str]],
    alphas: Tuple[float, ...] = (0.015, 0.02, 0.03, 0.05),
    ref_alpha: str = "0.03",
    unseen_conditions: Optional[Collection[str]] = USER_UNSEEN_CONDS,
) -> Dict[str, Any]:
    """Calibrate (tau_shield, tau_turn, tau_barge) strictly on validation splits.

    Follows the cascaded protocol from Paper Section 3.4:
      1. Calibrate SHIELD (distractor vs. valid speak windows).
      2. Calibrate TURN_TAKE and BARGE_IN on unshielded validation negatives
         (wait_hold, ongoing_user, plus unshielded distractors with s_sh <= tau_sh).
    When ``unseen_conditions`` is provided (default: ``USER_UNSEEN_CONDS``), clips
    belonging to unseen zero-shot holdout conditions are strictly excluded from the
    negative quantile pool used to estimate ``tau`` while still being evaluated in
    the zero-shot ``by_cond`` diagnostic breakdown.
    Native baseline AUROCs use polarity-matched scores:
      - SHIELD:    1.0 - max(p_speak)   (higher = stronger silence on distractors)
      - TURN_TAKE: max(p_speak)         (higher = stronger wake on turn-end)
      - BARGE_IN:  max(p_speak)         (higher = stronger wake on urgent cue)
    """
    unseen_set = set(unseen_conditions) if unseen_conditions else set()

    def _calibrate_axis(
        pos_fn: Callable[[Dict[str, Any], int, str, np.ndarray], bool],
        neg_fn: Callable[[Dict[str, Any], int, str, np.ndarray], bool],
        margin_idx: int,
        name: str,
    ) -> Dict[str, Any]:
        pos_s, neg_s, pos_nat, neg_nat, pos_c, neg_c = [], [], [], [], [], []
        for c in val_clips:
            key = c["key"]
            s_sh, s_tu, s_ba = logits_to_listen_margins(val_logits_by_key[key])
            sc = (s_sh, s_tu, s_ba)[margin_idx]
            roles = val_roles_by_key[key]
            p_spk = np.asarray(c["p_speak"], dtype=np.float32)

            pu = [u for u, rl in enumerate(roles) if pos_fn(c, u, rl, s_sh)]
            nu = [u for u, rl in enumerate(roles) if neg_fn(c, u, rl, s_sh)]
            if pu:
                pos_s.append(float(np.max(sc[pu])))
                nat_val = float(1.0 - np.max(p_spk[pu])) if margin_idx == 0 else float(np.max(p_spk[pu]))
                pos_nat.append(nat_val)
                pos_c.append(str(c["condition"]))
            if nu:
                neg_s.append(float(np.max(sc[nu])))
                nat_val = float(1.0 - np.max(p_spk[nu])) if margin_idx == 0 else float(np.max(p_spk[nu]))
                neg_nat.append(nat_val)
                neg_c.append(str(c["condition"]))

        pos_arr, neg_arr = np.asarray(pos_s, dtype=np.float64), np.asarray(neg_s, dtype=np.float64)
        cal_neg_mask = np.asarray([cc not in unseen_set for cc in neg_c], dtype=bool)
        cal_neg_arr = neg_arr[cal_neg_mask] if cal_neg_mask.any() else neg_arr
        y = np.r_[np.ones(len(pos_arr)), np.zeros(len(neg_arr))]
        probe_auc = float(roc_auc_score(y, np.r_[pos_arr, neg_arr]))
        nat_auc = float(roc_auc_score(y, np.r_[pos_nat, neg_nat]))

        taus: Dict[str, Any] = {}
        for a in alphas:
            tau = peak_quantile_threshold(cal_neg_arr, a)
            by_cond: Dict[str, float] = {}
            for cond in sorted(set(pos_c)):
                vals = pos_arr[[i for i, cc in enumerate(pos_c) if cc == cond]]
                by_cond[f"{cond}:TPR"] = round(float((vals > tau).mean()), 3)
            for cond in sorted(set(neg_c)):
                vals = neg_arr[[i for i, cc in enumerate(neg_c) if cc == cond]]
                by_cond[f"{cond}:FPR"] = round(float((vals > tau).mean()), 3)
            taus[str(a)] = {
                "tau": round(tau, 4),
                "val_tpr": round(float((pos_arr > tau).mean()), 4),
                "val_fpr": round(float((cal_neg_arr > tau).mean()), 4),
                "by_cond": by_cond,
            }

        return {
            "name": name,
            "n_val_pos": int(len(pos_arr)),
            "n_val_neg": int(len(neg_arr)),
            "n_cal_neg": int(len(cal_neg_arr)),
            "native_auroc": round(nat_auc, 4),
            "probe_auroc": round(probe_auc, 4),
            "taus": taus,
        }

    # 1. SHIELD axis (unseen ignore_other_directed* is evaluated strictly zero-shot)
    m_shield = _calibrate_axis(
        pos_fn=lambda c, u, rl, sh: rl == "distractor",
        neg_fn=lambda c, u, rl, sh: rl in (
            "turn_end_first", "turn_end_late", "interrupt_now", "ignore_post_turn_end"
        ),
        margin_idx=0,
        name="SHIELD_LISTEN",
    )
    tau_sh_ref = float(m_shield["taus"][ref_alpha]["tau"])

    def _unshielded_neg(c: Dict[str, Any], u: int, rl: str, sh: np.ndarray) -> bool:
        return rl in ("wait_hold", "ongoing_user") or (
            rl == "distractor" and float(sh[u]) <= tau_sh_ref
        )

    # 2. TURN_TAKE & BARGE_IN cascaded onto unshielded validation negatives
    m_turn = _calibrate_axis(
        pos_fn=lambda c, u, rl, sh: rl == "turn_end_first",
        neg_fn=_unshielded_neg,
        margin_idx=1,
        name="TURN_TAKE",
    )
    m_barge = _calibrate_axis(
        pos_fn=lambda c, u, rl, sh: rl == "interrupt_now",
        neg_fn=_unshielded_neg,
        margin_idx=2,
        name="BARGE_IN",
    )
    return {"shield": m_shield, "turn_take": m_turn, "barge_in": m_barge}
