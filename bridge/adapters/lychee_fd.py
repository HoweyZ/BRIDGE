"""Lychee-FD (13B, 400ms hybrid multi-stream control-head model) BRIDGE adapter (§3.5).

Architectural notes (Converse Architectural Validation):
  - Lychee-FD pairs a 28-layer Qwen2 semantic backbone (``h_sem``) branching at Layer 20
    (``h_branch``) into dedicated 4-layer Transformer sub-decoders structurally decoupling
    semantic, speech-token, and discrete duplex control channels (``h_ctrl``).
  - BRIDGE reads the concatenated frozen representation ``h_all = [h_sem; h_branch; h_ctrl]``
    at every 400ms boundary detection step and mounts directly onto Lychee-FD's native
    discrete control tokens:
      * Active-Speaker: ``<|sl|>`` (start-listen) vs. ``<|ks|>`` (keep-speak)
      * User-Speaking:  ``<|ss|>`` (start-speak)  vs. ``<|kl|>`` (keep-listen)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from bridge.adapters.base import DuplexAdapter
from bridge.controllers import ActiveSpeakerController, UserSpeakingController
from bridge.features import compute_rms

SR = 16000
CHUNK_S = 0.40


class LycheeFDAdapter(DuplexAdapter):
    """Architecture-native BRIDGE adapter for 13B Lychee-FD (400ms multi-stream chunks)."""

    backbone_name = "lychee_fd"
    dt_s = CHUNK_S
    hidden_dim = 15360  # h_all = concat([h_sem(5120), h_branch(5120), h_ctrl(5120)])

    def __init__(
        self,
        lychee_repo: str | Path,
        model_dir: str | Path,
        token2wav_dir: Optional[str | Path] = None,
        prompt_wav: Optional[str | Path] = None,
        stream: str = "h_all",
        device: str = "cuda:0",
        load_vocoder: bool = True,
    ) -> None:
        repo_path = str(Path(lychee_repo).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from models.lychee_fd import LycheeFD, LycheeFDConfig
        from transformers import AutoTokenizer

        self.device = torch.device(device)
        self.model_dir = Path(model_dir)
        self.token2wav_dir = Path(token2wav_dir) if token2wav_dir else None
        self.prompt_wav = str(prompt_wav) if prompt_wav else None
        self.stream = stream
        self.load_vocoder = bool(load_vocoder)

        cfg = LycheeFDConfig.from_pretrained(str(self.model_dir))
        self.model = LycheeFD.from_pretrained(
            str(self.model_dir),
            config=cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device).eval()
        self.model.stream_generation_flag = True
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), padding_side="right", use_fast=False, trust_remote_code=True
        )

        # Native discrete duplex control tokens
        self.kl_token_id = int(cfg.keep_listening_token_id)
        self.ss_token_id = int(cfg.start_speaking_token_id)
        self.sl_token_id = int(cfg.start_listening_token_id)
        self.ks_token_id = int(cfg.keep_speaking_token_id)
        self.detect_token_id = int(cfg.detect_token_id)
        self.sleep_token_id = int(cfg.sleep_token_id)

    def _select_stream(self, binfo: Dict[str, Any]) -> np.ndarray:
        if self.stream == "h_sem":
            return np.asarray(binfo["h_sem"], dtype=np.float32)
        if self.stream == "h_branch":
            return np.asarray(binfo["h_branch"], dtype=np.float32)
        if self.stream == "h_ctrl":
            return np.asarray(binfo["h_ctrl"], dtype=np.float32)
        if self.stream == "h_all":
            return np.concatenate([
                np.asarray(binfo["h_sem"], dtype=np.float32),
                np.asarray(binfo["h_branch"], dtype=np.float32),
                np.asarray(binfo["h_ctrl"], dtype=np.float32),
            ], axis=0)
        raise ValueError(f"Unsupported Lychee-FD hidden stream: {self.stream!r}")

    def map_active_action_to_token(self, action: str) -> Optional[int]:
        """Map Algorithm 1 action onto Lychee-FD's discrete <|sl|>/<|ks|> control boundary."""
        if action in ("halt_speech", "wait_silent"):
            return self.sl_token_id
        if action == "stay_speak":
            return self.ks_token_id
        return None  # Native Pass / ReleaseToLM leaves native control head unmodified

    def map_listen_action_to_token(self, action: str) -> Optional[int]:
        """Map Algorithm 2 action onto Lychee-FD's discrete <|ss|>/<|kl|> control boundary."""
        if action == "stay_listen":
            return self.kl_token_id
        if action in ("force_speak_turn", "force_speak_barge"):
            return self.ss_token_id
        return None  # Native Pass leaves native control head unmodified

    def reset_session(self, seed: int = 42) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    @torch.no_grad()
    def extract_hidden_stream(
        self,
        user_audio: np.ndarray,
        phase: str = "user_speaking",
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        """Extract causal 400ms hidden stream (h_sem, h_branch, h_ctrl) and native logits.

        Note: Full multi-stream KV-cache stepping requires Lychee-FD's official audio
        tokenizer and streaming runner (see ``README.md`` setup notes).
        """
        raise NotImplementedError(
            "Bind Lychee-FD's official streaming audio encoder + _step_generate loop here; "
            "each boundary step yields binfo={h_sem, h_branch, h_ctrl, ss_logit, kl_logit, sl_logit, ks_logit} "
            "which feeds directly into self._select_stream(binfo) and map_*_action_to_token()."
        )

    def run_active_speaker(
        self,
        lead_audio: np.ndarray,
        cue_audio: np.ndarray,
        controller: Optional[ActiveSpeakerController] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Apply Algorithm 1 decisions at each 400ms <|sl|>/<|ks|> boundary via map_active_action_to_token()."""
        self.reset_session(seed)
        if controller is not None:
            controller.reset()
        raise NotImplementedError(
            "Wire into Lychee-FD's 400ms streaming generator passing override_final_control_fn = "
            "lambda binfo: self.map_active_action_to_token(controller.step(self._select_stream(binfo), rms=...).action)."
        )

    def run_user_speaking(
        self,
        user_audio: np.ndarray,
        controller: Optional[UserSpeakingController] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Apply Algorithm 2 decisions at each 400ms <|ss|>/<|kl|> boundary via map_listen_action_to_token()."""
        self.reset_session(seed)
        if controller is not None:
            controller.reset()
        raise NotImplementedError(
            "Wire into Lychee-FD's 400ms streaming generator passing override_final_control_fn = "
            "lambda binfo: self.map_listen_action_to_token(controller.step(self._select_stream(binfo), rms=...).action)."
        )
