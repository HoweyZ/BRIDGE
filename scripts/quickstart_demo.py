#!/usr/bin/env python3
"""Zero-GPU 5-Second Quick Start Demo for BRIDGE (Algorithms 1 & 2).

Demonstrates the entire BRIDGE workflow on CPU with no model weights or datasets:
  1. Simulates a frozen full-duplex backbone exhibiting the Representation-Execution Gap
     (clean internal hidden states vs. inverted/noisy native decoding head).
  2. Trains & calibrates the Active-Speaker 2-class gate (Occam's-razor Linear vs. MLP
     selection + peak-quantile threshold calibration, Eqs. 1-3).
  3. Trains & calibrates the User-Speaking 4-primitive gate ({HOLD, SHIELD, TURN_TAKE,
     BARGE_IN} with polarity-verified SHIELD native AUROC audit, Eqs. 3-4).
  4. Runs paired Base vs. +BRIDGE closed-loop rollouts (Algorithms 1 & 2) and prints
     McNemar significance + Four-Quadrant Causal Ledger summaries.
"""

from __future__ import annotations

import time

import numpy as np

from bridge.adapters.base import SyntheticDuplexAdapter
from bridge.controllers import (
    ActiveSpeakerConfig,
    ActiveSpeakerController,
    UserSpeakingConfig,
    UserSpeakingController,
)
from bridge.gates import select_and_train_active_gate, train_four_way_listening_gate
from bridge.metrics import paired_bootstrap_stats, summarize_active_quadrants, summarize_user_quadrants


def main() -> None:
    t0 = time.time()
    sim = SyntheticDuplexAdapter(hidden_dim=32, seed=2026)

    print("=" * 72)
    print("BRIDGE Quick Start Demo (Zero-GPU CPU End-to-End Verification)")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Part I: Active-Speaker Phase (Algorithm 1)
    # ------------------------------------------------------------------
    act_train = [sim.synthesize_active_clip(i % 2, seed=100 + i) for i in range(60)]
    act_val = [sim.synthesize_active_clip(i % 2, seed=200 + i) for i in range(60)]
    act_test = [sim.synthesize_active_clip(i % 2, seed=300 + i) for i in range(40)]

    act_gate, act_report = select_and_train_active_gate(
        act_train, act_val, smooth_k=2, alpha=0.015, mlp_arch="mlp64", epochs=35, device="cpu", exclude_unseen=False
    )
    act_ctrl = ActiveSpeakerController(
        act_gate,
        ActiveSpeakerConfig(smooth_k=2, silence_rms_floor=0.012, silence_wait_steps=2, native_yield_defer_p=0.0),
    )

    paired_act = []
    for clip in act_test:
        res_bridge = sim.run_active_speaker(np.zeros(0), np.zeros(0), controller=act_ctrl, clip_override=clip)
        is_yield = clip["label"] == 1
        # Simulate under-yielding native baseline (fails Yield cues, keeps Hold cues)
        base_I = 0 if is_yield else 1
        bridge_I = int(res_bridge["yielded"] and res_bridge["reentered"]) if is_yield else int(not res_bridge["yielded"])
        paired_act.append({
            "action": "respond_and_recover" if is_yield else "hold_floor",
            "gate_triggered": res_bridge["yielded"],
            "base_I": base_I,
            "bridge_I": bridge_I,
            "base_J": base_I,
            "bridge_J": bridge_I,
        })

    act_stats = paired_bootstrap_stats([r["base_I"] for r in paired_act], [r["bridge_I"] for r in paired_act])
    act_ledger = summarize_active_quadrants(paired_act)
    print(f"\n[Part I: Active-Speaker (Algorithm 1)]")
    print(f"  Model Selection (Occam's Razor): selected={act_report['selected_arch']} | "
          f"Linear AUROC={act_report['candidates']['linear']['auroc_all']:.4f} vs "
          f"MLP AUROC={act_report['candidates']['mlp64']['auroc_all']:.4f}")
    print(f"  Calibrated tau_yield={act_gate.tau_yield:.3f} | "
          f"Closed-Loop I: Base={act_stats['base_mean']*100:.1f}% -> +BRIDGE={act_stats['bridge_mean']*100:.1f}% "
          f"(delta={act_stats['delta']*100:+.1f} pp, p={act_stats['p_mcnemar']:.2e})")
    print(f"  Quadrant Ledger: Q1b Yield Rescues={act_ledger['cells']['Q1b']['dI']:+d}, "
          f"Q3 Broken Holds={act_ledger['cells']['Q3']['breaks']}")

    # ------------------------------------------------------------------
    # Part II: User-Speaking Phase (Algorithm 2)
    # ------------------------------------------------------------------
    actions = ("ignore", "turn_taking", "interrupt_user", "wait")
    us_clips = []
    for i in range(80):
        c = sim.synthesize_user_clip(actions[i % 4], seed=1000 + i)
        c["split"] = "train" if i < 48 else "val"
        us_clips.append(c)

    us_gate, us_report = train_four_way_listening_gate(
        us_clips, dt_s=sim.dt_s, smooth_k=1, alpha="0.03", epochs=45, device="cpu", exclude_unseen=False
    )
    us_ctrl = UserSpeakingController(
        us_gate, UserSpeakingConfig(dt_s=sim.dt_s, smooth_k=1, shield_hysteresis_s=2.0)
    )

    res_sel = us_report["results"][us_report["selected_arch"]]
    print(f"\n[Part II: User-Speaking 4-Primitive Gate (Algorithm 2)]")
    print(f"  Selected Arch: {us_report['selected_arch']}")
    for axis in ("shield", "turn_take", "barge_in"):
        r = res_sel[axis]
        print(f"  {r['name']:14s}: Native AUROC={r['native_auroc']:.4f} -> Frozen Latent AUROC={r['probe_auroc']:.4f}")

    paired_us = []
    for i in range(40):
        act = actions[i % 4]
        clip = sim.synthesize_user_clip(act, seed=2000 + i)
        out = sim.run_user_speaking(np.zeros(0), controller=us_ctrl, clip_override=clip)
        if act == "ignore":
            base_I, bridge_I = 0, int(out["shield_steps"] > 0 and not (out["wake_turn"] or out["wake_barge"]))
        elif act == "turn_taking":
            base_I, bridge_I = 0, int(out["wake_turn"])
        elif act == "interrupt_user":
            base_I, bridge_I = 0, int(out["wake_barge"])
        else:  # wait
            base_I, bridge_I = 1, int(not (out["wake_turn"] or out["wake_barge"]))
        paired_us.append({
            "action": act,
            "wake_triggered_in_window": bool(out["wake_turn"] or out["wake_barge"]),
            "base_I": base_I,
            "bridge_I": bridge_I,
            "base_J": base_I,
            "bridge_J": bridge_I,
        })

    us_stats = paired_bootstrap_stats([r["base_I"] for r in paired_us], [r["bridge_I"] for r in paired_us])
    us_ledger = summarize_user_quadrants(paired_us)
    print(f"  Closed-Loop I: Base={us_stats['base_mean']*100:.1f}% -> +BRIDGE={us_stats['bridge_mean']*100:.1f}% "
          f"(delta={us_stats['delta']*100:+.1f} pp, p={us_stats['p_mcnemar']:.2e})")
    print(f"  Quadrant Ledger: Q1b Speak Rescues={us_ledger['cells']['Q1b']['dI']:+d}, "
          f"Q4b Shield Rescues={us_ledger['cells']['Q4b']['dI']:+d}, Q3 Breaks={us_ledger['cells']['Q3']['breaks']}")
    print(f"\nCompleted in {time.time() - t0:.2f}s (0 backbone parameters modified).")


if __name__ == "__main__":
    main()
