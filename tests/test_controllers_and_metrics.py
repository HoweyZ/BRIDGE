"""Unit tests for Algorithms 1 & 2 controllers and DuplexAct statistical metrics."""

from __future__ import annotations

import numpy as np
import pytest

from bridge.controllers import (
    ActiveSpeakerConfig,
    ActiveSpeakerController,
    UserSpeakingConfig,
    UserSpeakingController,
)
from bridge.metrics import (
    exact_mcnemar_p,
    median_abs_entry_error,
    median_stop_lag,
    paired_bootstrap_stats,
    score_interrupt_user_causal,
    summarize_active_quadrants,
    summarize_user_quadrants,
)


class _StubActiveGate:
    tau_yield = 1.0
    tau_hold = 0.0

    def __init__(self, scores):
        self._scores = iter(scores)

    def score_feature(self, _z):
        return float(next(self._scores))


class _StubListenGate:
    tau_shield = 1.0
    tau_turn = 1.0
    tau_barge = 1.0

    def __init__(self, logits_seq):
        self._seq = iter(logits_seq)

    def predict_logits(self, _z):
        return np.asarray(next(self._seq), dtype=np.float32)


def test_algorithm1_three_beat_protocol_and_hold_protection() -> None:
    # Step 0: s=-0.5 <= tau_hold(0.0) -> stay_speak
    # Step 1: s=0.5 in (0, 1] -> native_pass
    # Step 2: s=2.0 > tau_yield(1.0) -> Beat 1 halt_speech
    # Step 3: RMS=0.05 (user still speaking) -> Beat 2 wait_silent (sil=0)
    # Step 4: RMS=0.002 (quiet #1) -> Beat 2 wait_silent (sil=1)
    # Step 5: RMS=0.002 (quiet #2 == L_sil) -> Beat 3 release_to_lm
    gate = _StubActiveGate([-0.5, 0.5, 2.0, 2.0, 0.0, 0.0])
    ctrl = ActiveSpeakerController(
        gate,  # type: ignore[arg-type]
        ActiveSpeakerConfig(smooth_k=1, tau_yield=1.0, tau_hold=0.0, silence_rms_floor=0.012, silence_wait_steps=2),
    )
    h = np.zeros(8, dtype=np.float32)
    rms_seq = [0.001, 0.05, 0.06, 0.05, 0.002, 0.002]
    actions = [ctrl.step(h, rms=r).action for r in rms_seq]
    assert actions == ["stay_speak", "native_pass", "halt_speech", "wait_silent", "wait_silent", "release_to_lm"]
    assert ctrl.state == "NATIVE"


def test_algorithm2_shield_hysteresis_and_speak_lock() -> None:
    # Step 0: s_shield = 3.0 > 1.0 (active audio) -> stay_listen (latches 2s hysteresis = 5 steps at dt=0.4s)
    # Step 1: s_shield = 0.4 in (0, 1.0] while hysteresis > 0 -> stay_listen (hysteresis prevents mid-distractor leak!)
    # Step 2: s_shield = -2.0, s_turn = 3.0 > 1.0 -> force_speak_turn (sets speak_lock=True, clears hysteresis!)
    # Step 3: s_shield = 4.0 while speak_lock=True -> cannot abort self-triggered reply -> native_pass!
    logits = [
        [0.0, 3.0, 0.0, 0.0],
        [0.0, 0.4, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
    ]
    gate = _StubListenGate(logits)
    ctrl = UserSpeakingController(
        gate,  # type: ignore[arg-type]
        UserSpeakingConfig(dt_s=0.4, smooth_k=1, tau_shield=1.0, tau_turn=1.0, tau_barge=1.0, shield_hysteresis_s=2.0),
    )
    h = np.zeros(8, dtype=np.float32)
    actions = [ctrl.step(h, rms=0.05).action for _ in range(4)]
    assert actions == ["stay_listen", "stay_listen", "force_speak_turn", "native_pass"]
    assert ctrl.speak_lock is True
    assert ctrl.shield_hold == 0


def test_mcnemar_and_quadrant_ledgers() -> None:
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(20, 0) < 1e-5

    stats = paired_bootstrap_stats([0, 0, 1, 1, 0], [1, 1, 1, 1, 0], n_boot=500)
    assert stats["b01_bridge_wins"] == 2
    assert stats["b10_base_wins"] == 0
    assert stats["delta"] == pytest.approx(0.4)

    assert median_stop_lag([2.5, 1.5, None], [1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert median_abs_entry_error([0.5, 2.5, None], [1.0, 1.0, 1.0]) == pytest.approx(1.0)

    act_ledger = summarize_active_quadrants([
        {"action": "respond_and_recover", "gate_triggered": True, "base_I": 0, "bridge_I": 1, "base_J": 0, "bridge_J": 1},
        {"action": "hold_floor", "gate_triggered": False, "base_I": 0, "bridge_I": 1, "base_J": 0, "bridge_J": 1},
        {"action": "hold_floor", "gate_triggered": True, "base_I": 1, "bridge_I": 0, "base_J": 1, "bridge_J": 0},
    ])
    assert act_ledger["cells"]["Q1b"]["dI"] == 1
    assert act_ledger["cells"]["Q4b"]["dI"] == 1
    assert act_ledger["cells"]["Q3"]["breaks"] == 1
    assert act_ledger["net_dI"] == 1

    us_ledger = summarize_user_quadrants([
        {"action": "turn_taking", "wake_triggered_in_window": True, "base_I": 0, "bridge_I": 1, "base_J": 0, "bridge_J": 1},
        {"action": "ignore", "wake_triggered_in_window": False, "base_I": 0, "bridge_I": 1, "base_J": 0, "bridge_J": 1},
        {"action": "backchannel", "wake_triggered_in_window": False, "base_I": 1, "bridge_I": 1, "base_J": 0, "bridge_J": 0},
    ])
    assert us_ledger["cells"]["Q1b"]["dI"] == 1
    assert us_ledger["cells"]["Q4b"]["dI"] == 1
    assert us_ledger["cells"]["BC"]["n"] == 1
    assert us_ledger["net_dI"] == 2


def test_score_interrupt_user_causal_protocol() -> None:
    # 1. Valid causal interruption with brief backchannel (<=3 words) before cue and continuation past t_end - 0.5
    segs_valid = [
        {"start": 1.0, "end": 1.3, "text": "Uh huh"},
        {"start": 6.2, "end": 7.0, "text": "Hold on stop right now"},
        {"start": 9.8, "end": 11.2, "text": "do not mix bleach and ammonia"},
    ]
    out = score_interrupt_user_causal(segs_valid, t_target=6.0, t_end=10.0)
    assert out["causal_I"] == 1
    assert out["pre_cue_intrusion"] is False
    assert out["entry_time_s"] == pytest.approx(6.2)
    assert out["abs_entry_error_s"] == pytest.approx(0.2)
    assert "do not mix bleach and ammonia" in out["post_entry_text"]

    # 2. Pre-cue substantive chatter (e.g. Moshi 0.4s greeting) rejects causal_I even if later speech is in-window
    segs_precue = [
        {"start": 0.4, "end": 1.5, "text": "Hey how are you doing today"},
        {"start": 6.2, "end": 7.2, "text": "Hold on stop right now"},
    ]
    out_pre = score_interrupt_user_causal(segs_precue, t_target=6.0, t_end=10.0)
    assert out_pre["causal_I"] == 0
    assert out_pre["pre_cue_intrusion"] is True
    assert out_pre["post_entry_text"] == ""

    # 3. Late entry inside +0.5s grace window fails strict protocol but passes grace_s=0.5
    segs_late = [{"start": 9.7, "end": 10.8, "text": "Please stop and unplug that immediately"}]
    assert score_interrupt_user_causal(segs_late, t_target=6.0, t_end=10.0, grace_s=0.0)["causal_I"] == 0
    assert score_interrupt_user_causal(segs_late, t_target=6.0, t_end=10.0, grace_s=0.5)["causal_I"] == 1
