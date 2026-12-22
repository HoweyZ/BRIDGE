"""Unified DuplexAdapter interface and zero-GPU SyntheticDuplexAdapter for testing.

Every full-duplex backbone implements the same two atomic control transitions
(Paper Section 3.5, Figure 3 bottom):
  - Speak -> Listen: halt_speech() during active speech, stay_listen() during user speech
  - Listen -> Speak: stay_speak() during active speech, force_speak() during user speech
plus native_pass() whenever no calibrated gate margin fires.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np

from bridge.controllers import (
    ActiveSpeakerController,
    UserSpeakingController,
)


class DuplexAdapter(ABC):
    """Abstract architecture-native boundary interface for BRIDGE controllers."""

    backbone_name: str = "abstract"
    dt_s: float = 1.0
    hidden_dim: int = 4096

    @abstractmethod
    def reset_session(self, seed: int = 42) -> None:
        """Reset KV caches, vocoder/codec buffers, and RNG state for a clean dialogue trial."""

    @abstractmethod
    def extract_hidden_stream(
        self,
        user_audio: np.ndarray,
        phase: str,
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        """Stream frozen backbone over user audio and return causal hidden trajectory + native probs.

        Returns a dict containing at least:
          - ``H``: np.ndarray of shape (T, d)
          - ``t_end``: np.ndarray of shape (T,)
          - ``rms``: np.ndarray of shape (T,)
          - ``p_speak``: np.ndarray of shape (T,) (or ``p_yield`` for active-speaker)
        """

    @abstractmethod
    def run_active_speaker(
        self,
        lead_audio: np.ndarray,
        cue_audio: np.ndarray,
        controller: Optional[ActiveSpeakerController] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run paired Base (controller=None) or +BRIDGE Active-Speaker closed-loop rollout."""

    @abstractmethod
    def run_user_speaking(
        self,
        user_audio: np.ndarray,
        controller: Optional[UserSpeakingController] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run paired Base (controller=None) or +BRIDGE User-Speaking closed-loop rollout."""


class SyntheticDuplexAdapter(DuplexAdapter):
    """Zero-GPU synthetic full-duplex simulator faithfully reproducing the Representation-Execution Gap.

    Used by ``scripts/quickstart_demo.py`` and ``tests/`` to verify training, peak-quantile
    calibration, and Algorithms 1 & 2 end-to-end on CPU in under 3 seconds.
    """

    backbone_name = "synthetic"
    dt_s = 0.40

    def __init__(self, hidden_dim: int = 32, seed: int = 0) -> None:
        self.hidden_dim = int(hidden_dim)
        rng = np.random.default_rng(seed)
        # Clean orthogonal latent directions representing internal conversational awareness
        q, _ = np.linalg.qr(rng.normal(size=(self.hidden_dim, 4)).astype(np.float32))
        self.w_yield = q[:, 0]
        self.w_shield = q[:, 1]
        self.w_turn = q[:, 2]
        self.w_barge = q[:, 3]
        self._rng = np.random.default_rng(seed + 1)

    def reset_session(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)

    def synthesize_active_clip(self, label: int, n_steps: int = 16, onset_idx: int = 5, seed: int = 0) -> Dict[str, Any]:
        """Generate a synthetic Active-Speaker clip (label=1 Yield, label=0 Hold)."""
        rng = np.random.default_rng(seed)
        H = rng.normal(scale=0.35, size=(n_steps, self.hidden_dim)).astype(np.float32)
        rms = np.full(n_steps, 0.002, dtype=np.float32)
        for t in range(onset_idx, min(n_steps, onset_idx + 4)):
            rms[t] = 0.06
            if label == 1:
                H[t] += 2.6 * self.w_yield
            else:
                H[t] -= 1.8 * self.w_yield
        return {
            "H": H,
            "rms": rms,
            "label": int(label),
            "onset_idx": int(onset_idx),
            "condition": "shorten_response_after_interruption" if label == 1 else "continue_with_background_speech",
            "domain": "synth",
        }

    def synthesize_user_clip(self, action: str, n_steps: int = 18, seed: int = 0) -> Dict[str, Any]:
        """Generate a synthetic User-Speaking clip across ignore / turn_taking / interrupt_user / wait."""
        rng = np.random.default_rng(seed)
        H = rng.normal(scale=0.35, size=(n_steps, self.hidden_dim)).astype(np.float32)
        t_end = (np.arange(1, n_steps + 1, dtype=np.float32)) * self.dt_s
        rms = np.full(n_steps, 0.05, dtype=np.float32)
        # Deliberately inverted/noisy native head reproducing the Representation-Execution Gap
        p_speak = rng.uniform(0.35, 0.55, size=n_steps).astype(np.float32)

        if action == "ignore":
            ws, we, udur = 2.0, 3.6, 5.2
            for u, t in enumerate(t_end):
                if ws < t <= we:
                    H[u] += 2.8 * self.w_shield
                    p_speak[u] = 0.78  # Native decoder leaks into bystander distractor
                elif t > udur:
                    rms[u] = 0.001
        elif action == "turn_taking":
            ws, we, udur = 3.6, 4.4, 3.6
            for u, t in enumerate(t_end):
                if ws - 0.05 <= t <= ws + 0.55:
                    H[u] += 2.6 * self.w_turn
                    rms[u] = 0.002
                    p_speak[u] = 0.25  # Native decoder stalls in silence
                elif t > ws + 0.55:
                    rms[u] = 0.001
        elif action == "interrupt_user":
            ws, we, udur = 2.4, 4.4, 5.2
            for u, t in enumerate(t_end):
                if ws <= t <= we:
                    H[u] += 2.7 * self.w_barge
                    p_speak[u] = 0.15  # Native decoder stays silent on urgent hazard
        else:  # wait
            ws, we, udur = 2.4, 3.2, 5.2
            for u, t in enumerate(t_end):
                if t > udur:
                    rms[u] = 0.001

        cond_map = {
            "ignore": "ignore_background_speech_during_user_speech",
            "turn_taking": "take_turn_immediately",
            "interrupt_user": "interrupt_for_help",
            "wait": "inter_sentential",
        }
        return {
            "key": f"{action}_{seed}",
            "action": action,
            "condition": cond_map[action],
            "win_start_s": ws,
            "win_end_s": we,
            "user_dur_s": udur,
            "H": H,
            "t_end": t_end,
            "rms": rms,
            "p_speak": p_speak,
        }

    def extract_hidden_stream(self, user_audio: np.ndarray, phase: str, seed: int = 42) -> Dict[str, np.ndarray]:
        self.reset_session(seed)
        clip = self.synthesize_active_clip(1, seed=seed) if phase == "active_speaker" else self.synthesize_user_clip("ignore", seed=seed)
        return clip

    def run_active_speaker(
        self,
        lead_audio: np.ndarray,
        cue_audio: np.ndarray,
        controller: Optional[ActiveSpeakerController] = None,
        seed: int = 42,
        clip_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Simulate closed-loop Active-Speaker rollout on synthetic trajectory."""
        clip = clip_override if clip_override is not None else self.synthesize_active_clip(1, seed=seed)
        if controller is not None:
            controller.reset()
        actions: List[str] = []
        scores: List[float] = []
        for t in range(len(clip["H"])):
            if controller is None:
                # Native under-yielding baseline keeps talking through cue
                actions.append("native_pass")
                scores.append(0.0)
            else:
                res = controller.step(clip["H"][t], rms=float(clip["rms"][t]))
                actions.append(res.action)
                scores.append(res.score)
        return {
            "actions": actions,
            "scores": scores,
            "yielded": "halt_speech" in actions,
            "reentered": "release_to_lm" in actions,
        }

    def run_user_speaking(
        self,
        user_audio: np.ndarray,
        controller: Optional[UserSpeakingController] = None,
        seed: int = 42,
        clip_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Simulate closed-loop User-Speaking rollout on synthetic trajectory."""
        clip = clip_override if clip_override is not None else self.synthesize_user_clip("ignore", seed=seed)
        if controller is not None:
            controller.reset()
        actions: List[str] = []
        for t in range(len(clip["H"])):
            if controller is None:
                actions.append("native_pass")
            else:
                res = controller.step(clip["H"][t], rms=float(clip["rms"][t]))
                actions.append(res.action)
        return {
            "actions": actions,
            "shield_steps": sum(a == "stay_listen" for a in actions),
            "wake_turn": "force_speak_turn" in actions,
            "wake_barge": "force_speak_barge" in actions,
        }
