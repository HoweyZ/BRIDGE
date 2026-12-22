"""Exact stateful closed-loop controllers implementing Algorithms 1 and 2 of the BRIDGE paper.

- Algorithm 1 (``ActiveSpeakerController``):
    High-confidence Yield (s_t > tau_yield) -> Three-Beat Yield Protocol:
      Beat 1: Immediate Yield (Speak -> Listen)
      Beat 2: Causal Silence Wait (RMS(u_t) < eps_rms for L_sil consecutive steps, capped at max_wait_steps)
      Beat 3: Native LM Re-entry (ReleaseToLM)
    High-confidence Hold (s_t <= tau_hold)  -> Stay-Speak Protection (VAD shield / anti-stall)
    Neutral Zone                            -> Native Pass

- Algorithm 2 (``UserSpeakingController``):
    Distractor Shield + 2s Hysteresis       -> Stay Listen (Speak -> Listen suppression)
    TurnTake / BargeIn Wake + Speak Lock    -> Force Speak (Listen -> Speak handoff)
    Neutral Zone                            -> Native Pass (Backchannel left untouched)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from bridge.calibration import logits_to_listen_margins
from bridge.features import CausalLogitSmoother, TemporalDiffFeatureBuilder, compute_rms
from bridge.gates import ActiveSpeakerGateEnsemble, ListeningGateEnsemble

ActiveAction = Literal["halt_speech", "stay_speak", "wait_silent", "release_to_lm", "native_pass"]
ListenAction = Literal["stay_listen", "force_speak_turn", "force_speak_barge", "native_pass"]


@dataclass
class ActiveSpeakerConfig:
    """Hyperparameters for Algorithm 1 (Active-Speaker Phase)."""

    smooth_k: int = 1
    tau_yield: Optional[float] = None
    tau_hold: Optional[float] = None
    silence_rms_floor: float = 0.012       # Unified -38.4 dBFS causal silence floor (Appendix C)
    silence_wait_steps: int = 2            # Consecutive quiet steps before Beat 3 re-entry
    max_wait_steps: int = 15               # Safety cap so Beat 2 never hangs indefinitely
    native_yield_defer_p: float = 0.20     # Defer when native head is already yielding (MiniCPM)


@dataclass
class ActiveSpeakerStepResult:
    action: ActiveAction
    score: float
    raw_score: float
    rms: float
    state: str
    silence_count: int


class ActiveSpeakerController:
    """Stateful closed-loop implementation of Algorithm 1 (m_t = SPEAKING)."""

    def __init__(self, gate: ActiveSpeakerGateEnsemble, cfg: ActiveSpeakerConfig) -> None:
        self.gate = gate
        self.cfg = cfg
        self.tau_yield = float(cfg.tau_yield if cfg.tau_yield is not None else gate.tau_yield)
        self.tau_hold = cfg.tau_hold if cfg.tau_hold is not None else gate.tau_hold
        self._feat = TemporalDiffFeatureBuilder()
        self._smoother = CausalLogitSmoother(window_k=cfg.smooth_k)
        self.reset()

    def reset(self) -> None:
        self._feat.reset()
        self._smoother.reset()
        self.state: str = "NATIVE"
        self.silence_count: int = 0
        self.wait_steps: int = 0
        self.yield_triggered: bool = False
        self.hold_shield_count: int = 0

    def step(
        self,
        h_t: np.ndarray,
        audio_frame: Optional[np.ndarray] = None,
        rms: Optional[float] = None,
        p_native_yield: float = 0.0,
    ) -> ActiveSpeakerStepResult:
        """Execute one causal Active-Speaker step following Algorithm 1."""
        frame_rms = float(rms) if rms is not None else compute_rms(audio_frame if audio_frame is not None else np.zeros(0))
        z_t = self._feat.step(h_t)
        raw_s = self.gate.score_feature(z_t)
        s_t = float(self._smoother.update(raw_s))

        if self.state == "NATIVE":
            if s_t > self.tau_yield:
                # Optional native deference (e.g., MiniCPM p_nat >= 0.20 already yielding naturally)
                if p_native_yield >= self.cfg.native_yield_defer_p > 0.0:
                    return ActiveSpeakerStepResult("native_pass", s_t, raw_s, frame_rms, self.state, 0)
                # Beat 1: Immediate Yield (Speak -> Listen)
                self.state = "WAIT"
                self.silence_count = 0
                self.wait_steps = 0
                self.yield_triggered = True
                return ActiveSpeakerStepResult("halt_speech", s_t, raw_s, frame_rms, self.state, 0)

            if self.tau_hold is not None and s_t <= self.tau_hold:
                self.hold_shield_count += 1
                return ActiveSpeakerStepResult("stay_speak", s_t, raw_s, frame_rms, self.state, 0)

            return ActiveSpeakerStepResult("native_pass", s_t, raw_s, frame_rms, self.state, 0)

        # Beat 2: Causal Silence Wait
        self.wait_steps += 1
        if frame_rms < self.cfg.silence_rms_floor:
            self.silence_count += 1
        else:
            self.silence_count = 0

        # Beat 3: Native LM Re-entry once user finishes speaking (or safety cap reached)
        if self.silence_count >= self.cfg.silence_wait_steps or self.wait_steps >= self.cfg.max_wait_steps:
            self.state = "NATIVE"
            cnt = self.silence_count
            self.silence_count = 0
            self.wait_steps = 0
            return ActiveSpeakerStepResult("release_to_lm", s_t, raw_s, frame_rms, self.state, cnt)

        return ActiveSpeakerStepResult("wait_silent", s_t, raw_s, frame_rms, self.state, self.silence_count)


@dataclass
class UserSpeakingConfig:
    """Hyperparameters for Algorithm 2 (User-Speaking Phase)."""

    dt_s: float = 0.40
    smooth_k: int = 1
    tau_shield: Optional[float] = None
    tau_turn: Optional[float] = None
    tau_barge: Optional[float] = None
    active_audio_rms_floor: float = 0.005  # Active-audio floor eps_act (Appendix C)
    shield_hysteresis_s: float = 2.0       # 2.0s shield hysteresis duration (Algorithm 2)

    @property
    def shield_hysteresis_steps(self) -> int:
        return max(1, int(np.ceil(self.shield_hysteresis_s / max(self.dt_s, 1e-6))))


@dataclass
class UserSpeakingStepResult:
    action: ListenAction
    s_shield: float
    s_turn: float
    s_barge: float
    rms: float
    shield_hold: int
    speak_locked: bool


class UserSpeakingController:
    """Stateful closed-loop implementation of Algorithm 2 (m_t = LISTENING)."""

    def __init__(self, gate: ListeningGateEnsemble, cfg: UserSpeakingConfig) -> None:
        self.gate = gate
        self.cfg = cfg
        self.tau_shield = float(cfg.tau_shield if cfg.tau_shield is not None else gate.tau_shield)
        self.tau_turn = float(cfg.tau_turn if cfg.tau_turn is not None else gate.tau_turn)
        self.tau_barge = float(cfg.tau_barge if cfg.tau_barge is not None else gate.tau_barge)
        self._feat = TemporalDiffFeatureBuilder()
        self._smoother = CausalLogitSmoother(window_k=cfg.smooth_k)
        self.reset()

    def reset(self) -> None:
        self._feat.reset()
        self._smoother.reset()
        self.shield_hold: int = 0
        self.speak_lock: bool = False
        self.shield_count: int = 0
        self.wake_source: Optional[str] = None

    def step(
        self,
        h_t: np.ndarray,
        audio_frame: Optional[np.ndarray] = None,
        rms: Optional[float] = None,
    ) -> UserSpeakingStepResult:
        """Execute one causal User-Speaking step following Algorithm 2."""
        frame_rms = float(rms) if rms is not None else compute_rms(audio_frame if audio_frame is not None else np.zeros(0))
        z_t = self._feat.step(h_t)
        raw_logits = self.gate.predict_logits(z_t)
        smoothed_logits = self._smoother.update(raw_logits)
        s_sh, s_tu, s_ba = logits_to_listen_margins(smoothed_logits)
        s_sh, s_tu, s_ba = float(s_sh), float(s_tu), float(s_ba)

        has_audio = frame_rms > self.cfg.active_audio_rms_floor

        # 1. Distractor Shield + 2s Hysteresis (Stay Listen)
        if (not self.speak_lock) and has_audio and (
            (s_sh > self.tau_shield) or (self.shield_hold > 0 and s_sh > 0.0)
        ):
            if s_sh > self.tau_shield:
                self.shield_hold = self.cfg.shield_hysteresis_steps
            else:
                self.shield_hold = max(0, self.shield_hold - 1)
            self.shield_count += 1
            return UserSpeakingStepResult(
                "stay_listen", s_sh, s_tu, s_ba, frame_rms, self.shield_hold, self.speak_lock
            )

        # 2. TurnTake / BargeIn Wake-Up + Speak Lock (Listen -> Speak)
        if s_tu > self.tau_turn:
            self.speak_lock = True
            self.shield_hold = 0
            if self.wake_source is None:
                self.wake_source = "turn_take"
            return UserSpeakingStepResult(
                "force_speak_turn", s_sh, s_tu, s_ba, frame_rms, self.shield_hold, self.speak_lock
            )

        if s_ba > self.tau_barge:
            self.speak_lock = True
            self.shield_hold = 0
            if self.wake_source is None:
                self.wake_source = "barge_in"
            return UserSpeakingStepResult(
                "force_speak_barge", s_sh, s_tu, s_ba, frame_rms, self.shield_hold, self.speak_lock
            )

        # 3. Neutral Zone (Native Pass — Backchannel left unmodified)
        self.shield_hold = max(0, self.shield_hold - 1)
        return UserSpeakingStepResult(
            "native_pass", s_sh, s_tu, s_ba, frame_rms, self.shield_hold, self.speak_lock
        )
