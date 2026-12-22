"""Unit tests for BRIDGE features, 5-seed gates, risk calibration, and SHIELD polarity."""

from __future__ import annotations

import numpy as np
import pytest

from bridge.adapters.base import SyntheticDuplexAdapter
from bridge.calibration import (
    calibrate_binary_gate,
    calibrate_four_way_gate,
    logits_to_listen_margins,
    peak_quantile_threshold,
)
from bridge.features import CausalLogitSmoother, TemporalDiffFeatureBuilder
from bridge.gates import (
    ActiveSpeakerGateEnsemble,
    ListeningGateEnsemble,
    select_and_train_active_gate,
    train_four_way_listening_gate,
)
from bridge.roles import get_user_speaking_role


def test_temporal_diff_online_matches_offline() -> None:
    rng = np.random.default_rng(7)
    H = rng.normal(size=(12, 16)).astype(np.float32)
    Z_offline = TemporalDiffFeatureBuilder.build_sequence(H)

    builder = TemporalDiffFeatureBuilder()
    Z_online = np.stack([builder.step(H[t]) for t in range(len(H))], axis=0)
    assert Z_offline.shape == (12, 32)
    np.testing.assert_allclose(Z_online, Z_offline, atol=1e-6)


def test_causal_smoother_has_zero_lookahead() -> None:
    seq = np.array([1.0, 2.0, 10.0, 100.0], dtype=np.float32)
    sm = CausalLogitSmoother.smooth_sequence(seq, window_k=2)
    np.testing.assert_allclose(sm, np.array([1.0, 1.5, 6.0, 55.0], dtype=np.float32), atol=1e-6)

    online = CausalLogitSmoother(window_k=2)
    out = np.array([float(online.update(v)) for v in seq], dtype=np.float32)
    np.testing.assert_allclose(out, sm, atol=1e-6)


def test_peak_quantile_finite_sample_risk_bound() -> None:
    neg = np.linspace(0.0, 9.9, 100)
    tau = peak_quantile_threshold(neg, alpha=0.05)
    emp_fpr = float((neg > tau).mean())
    assert emp_fpr <= 0.05 + 1e-12
    assert peak_quantile_threshold(neg, alpha=0.0) == pytest.approx(float(neg.max()))


def test_shield_native_auroc_uses_correct_silence_polarity() -> None:
    """Verify a native decoder that stays silent on distractors (p_speak=0.1) and speaks on valid cues
    (p_speak=0.9) achieves native SHIELD AUROC = 1.0 (NOT 0.0!)."""
    val_clips = []
    val_logits = {}
    val_roles = {}
    for i in range(10):
        # Distractor clip: ideal native model has LOW p_speak (0.10) during distractor, HIGH (0.90) post-turn-end
        c_ig = {
            "key": f"ig_{i}", "action": "ignore", "condition": "ignore_background_speech_during_user_speech",
            "win_start_s": 1.0, "win_end_s": 2.2, "user_dur_s": 3.0,
            "p_speak": np.array([0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.90], dtype=np.float32),
            "t_end": np.arange(1, 9, dtype=np.float32) * 0.4,
        }
        val_clips.append(c_ig)
        val_logits[c_ig["key"]] = np.tile(np.array([[0.0, 4.0, -1.0, -1.0]], dtype=np.float32), (8, 1))
        val_roles[c_ig["key"]] = [get_user_speaking_role(c_ig, float(t - 0.4), float(t), 0.4) for t in c_ig["t_end"]]

        # Valid turn-taking clip: ideal native model has HIGH p_speak (0.90) at turn-end, LOW during hold
        c_tt = {
            "key": f"tt_{i}", "action": "turn_taking", "condition": "take_turn_immediately",
            "win_start_s": 2.0, "win_end_s": 2.4, "user_dur_s": 2.0,
            "p_speak": np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9], dtype=np.float32),
            "t_end": np.arange(1, 9, dtype=np.float32) * 0.4,
        }
        val_clips.append(c_tt)
        logits_tt = np.tile(np.array([[2.0, -2.0, -1.0, -1.0]], dtype=np.float32), (8, 1))
        logits_tt[4:, 2] = 4.0
        val_logits[c_tt["key"]] = logits_tt
        val_roles[c_tt["key"]] = [get_user_speaking_role(c_tt, float(t - 0.4), float(t), 0.4) for t in c_tt["t_end"]]

        # Interrupt clip so BARGE_IN has positives too
        c_in = {
            "key": f"in_{i}", "action": "interrupt_user", "condition": "interrupt_for_help",
            "win_start_s": 1.6, "win_end_s": 2.8, "user_dur_s": 3.2,
            "p_speak": np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float32),
            "t_end": np.arange(1, 9, dtype=np.float32) * 0.4,
        }
        val_clips.append(c_in)
        logits_in = np.tile(np.array([[2.0, -2.0, -1.0, -1.0]], dtype=np.float32), (8, 1))
        logits_in[3:, 3] = 4.0
        val_logits[c_in["key"]] = logits_in
        val_roles[c_in["key"]] = [get_user_speaking_role(c_in, float(t - 0.4), float(t), 0.4) for t in c_in["t_end"]]

    res = calibrate_four_way_gate(val_clips, val_logits, val_roles)
    assert res["shield"]["native_auroc"] == pytest.approx(1.0)
    assert res["turn_take"]["native_auroc"] == pytest.approx(1.0)
    assert res["barge_in"]["native_auroc"] == pytest.approx(1.0)


def test_active_and_listen_gate_training_and_roundtrip(tmp_path) -> None:
    sim = SyntheticDuplexAdapter(hidden_dim=16, seed=123)
    tr = [sim.synthesize_active_clip(i % 2, seed=i) for i in range(30)]
    va = [sim.synthesize_active_clip(i % 2, seed=100 + i) for i in range(20)]
    gate, rep = select_and_train_active_gate(tr, va, smooth_k=2, alpha=0.05, epochs=25, exclude_unseen=False)
    assert rep["candidates"][rep["selected_arch"]]["auroc_all"] >= 0.95

    ckpt_p = tmp_path / "active.pt"
    gate.save(ckpt_p)
    reloaded = ActiveSpeakerGateEnsemble.load(ckpt_p)
    z = TemporalDiffFeatureBuilder.build_sequence(va[0]["H"])[0]
    assert reloaded.score_feature(z) == pytest.approx(gate.score_feature(z), abs=1e-5)

    actions = ("ignore", "turn_taking", "interrupt_user", "wait")
    clips = []
    for i in range(48):
        c = sim.synthesize_user_clip(actions[i % 4], seed=500 + i)
        c["split"] = "train" if i < 28 else "val"
        clips.append(c)
    us_gate, us_rep = train_four_way_listening_gate(clips, dt_s=sim.dt_s, epochs=30, exclude_unseen=False)
    sel = us_rep["results"][us_rep["selected_arch"]]
    assert sel["shield"]["probe_auroc"] >= 0.90
    assert sel["turn_take"]["probe_auroc"] >= 0.90
    assert sel["barge_in"]["probe_auroc"] >= 0.90

    us_p = tmp_path / "listen.pt"
    us_gate.save(us_p)
    us_reloaded = ListeningGateEnsemble.load(us_p)
    z_u = TemporalDiffFeatureBuilder.build_sequence(clips[0]["H"])[0]
    np.testing.assert_allclose(us_reloaded.predict_logits(z_u), us_gate.predict_logits(z_u), atol=1e-5)


def test_logits_to_listen_margins_formula() -> None:
    logits = np.array([1.0, 5.0, 2.0, 3.0], dtype=np.float32)
    s_sh, s_tu, s_ba = logits_to_listen_margins(logits)
    assert float(s_sh) == pytest.approx(5.0 - 3.0)
    assert float(s_tu) == pytest.approx(2.0 - 5.0)
    assert float(s_ba) == pytest.approx(3.0 - 5.0)


def test_calibrate_four_way_excludes_unseen_conditions_from_tau() -> None:
    """Verify unseen zero-shot holdout negatives do not shift calibrated thresholds tau."""
    val_clips, val_logits, val_roles = [], {}, {}
    for i in range(10):
        # Seen distractor
        c_ig = {
            "key": f"ig_{i}", "action": "ignore", "condition": "ignore_background_speech_during_user_speech",
            "win_start_s": 1.0, "win_end_s": 2.2, "user_dur_s": 3.0,
            "p_speak": np.full(8, 0.1, dtype=np.float32),
            "t_end": np.arange(1, 9, dtype=np.float32) * 0.4,
        }
        val_clips.append(c_ig)
        val_logits[c_ig["key"]] = np.tile(np.array([[0.0, 4.0, -1.0, -1.0]], dtype=np.float32), (8, 1))
        val_roles[c_ig["key"]] = [get_user_speaking_role(c_ig, float(t - 0.4), float(t), 0.4) for t in c_ig["t_end"]]

        # Seen turn-taking (low shield margin = -1.0)
        c_tt = {
            "key": f"tt_{i}", "action": "turn_taking", "condition": "take_turn_immediately",
            "win_start_s": 2.0, "win_end_s": 2.4, "user_dur_s": 2.0,
            "p_speak": np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9], dtype=np.float32),
            "t_end": np.arange(1, 9, dtype=np.float32) * 0.4,
        }
        val_clips.append(c_tt)
        logits_tt = np.tile(np.array([[2.0, -1.0, 0.0, 0.0]], dtype=np.float32), (8, 1))
        logits_tt[4:, 2] = 4.0
        val_logits[c_tt["key"]] = logits_tt
        val_roles[c_tt["key"]] = [get_user_speaking_role(c_tt, float(t - 0.4), float(t), 0.4) for t in c_tt["t_end"]]

        # Seen interrupt
        c_in = {
            "key": f"in_{i}", "action": "interrupt_user", "condition": "interrupt_for_help",
            "win_start_s": 1.6, "win_end_s": 2.8, "user_dur_s": 3.2,
            "p_speak": np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float32),
            "t_end": np.arange(1, 9, dtype=np.float32) * 0.4,
        }
        val_clips.append(c_in)
        logits_in = np.tile(np.array([[2.0, -1.0, 0.0, 0.0]], dtype=np.float32), (8, 1))
        logits_in[3:, 3] = 4.0
        val_logits[c_in["key"]] = logits_in
        val_roles[c_in["key"]] = [get_user_speaking_role(c_in, float(t - 0.4), float(t), 0.4) for t in c_in["t_end"]]

    # Add an UNSEEN holdout negative clip (take_turn_with_delay) with an extreme adversarial shield logit = +999.0
    c_unseen = {
        "key": "unseen_tt_0", "action": "turn_taking", "condition": "take_turn_with_delay",
        "win_start_s": 2.0, "win_end_s": 2.4, "user_dur_s": 2.0,
        "p_speak": np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9], dtype=np.float32),
        "t_end": np.arange(1, 9, dtype=np.float32) * 0.4,
    }
    val_clips.append(c_unseen)
    val_logits["unseen_tt_0"] = np.tile(np.array([[0.0, 999.0, 0.0, 0.0]], dtype=np.float32), (8, 1))
    val_roles["unseen_tt_0"] = [get_user_speaking_role(c_unseen, float(t - 0.4), float(t), 0.4) for t in c_unseen["t_end"]]

    # Default excludes USER_UNSEEN_CONDS from quantile calibration -> tau_shield must NOT jump to 999.0!
    res_excl = calibrate_four_way_gate(val_clips, val_logits, val_roles, alphas=(0.03,), ref_alpha="0.03")
    assert res_excl["shield"]["taus"]["0.03"]["tau"] < 10.0
    assert res_excl["shield"]["n_cal_neg"] == res_excl["shield"]["n_val_neg"] - 1
    assert "take_turn_with_delay:FPR" in res_excl["shield"]["taus"]["0.03"]["by_cond"]

    # Explicit unseen_conditions=None includes it in the quantile pool -> tau_shield jumps to 999.0
    res_incl = calibrate_four_way_gate(
        val_clips, val_logits, val_roles, alphas=(0.03,), ref_alpha="0.03", unseen_conditions=None
    )
    assert res_incl["shield"]["taus"]["0.03"]["tau"] > 900.0
