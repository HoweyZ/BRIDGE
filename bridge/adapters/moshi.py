"""Moshi (80ms dual-stream audio-native LM, d=4096) BRIDGE adapter (§3.5).

Boundary mounting details (Bidirectional Inner-Monologue PAD Control):
  - Moshi lacks explicit duplex control tokens; its Depth Transformer decodes the
    step-0 inner-monologue text token prior to and strictly conditioning all 8 Mimi
    acoustic RVQ codebooks.
  - BRIDGE reads Temporal Transformer hidden state ``tr_out`` averaged over 5 frames
    (5 x 80ms = 0.40s decision cadence) and mounts purely inside Moshi's official
    ``LMGen(..., on_text_logits_hook=...)`` without modifying any acoustic codebook:
      * Speak -> Listen (Active-Speaker Beat 1/2 OR User-Speaking Shield):
        locks ``PAD=3`` (sets all other text logits to -1e4, ``PAD=0.0``), causing the
        downstream acoustic stream to fade smoothly to silence.
      * Listen -> Speak (Active-Speaker Hold Anti-Stall OR User-Speaking Wake):
        applies a gentle anti-PAD nudge (``logit_PAD -= 12.0`` for Hold anti-stall with
        4-frame cooldown when s_t <= 0.3; ``logit_{PAD,EPAD} -= 15.0`` for TurnTake /
        BargeIn wake-up), leaving relative lexical token logits untouched.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from bridge.adapters.base import DuplexAdapter
from bridge.controllers import ActiveSpeakerController, UserSpeakingController
from bridge.features import compute_rms

SR = 24000
FRAME_S = 0.08
FRAME_SAMPLES = int(SR * FRAME_S)  # 1,920 samples
DECISION_STRIDE = 5                # 0.40s cadence


class MoshiAdapter(DuplexAdapter):
    """Architecture-native BRIDGE adapter for Moshi (kyutai/moshiko-pytorch-bf16)."""

    backbone_name = "moshi"
    dt_s = FRAME_S * DECISION_STRIDE  # 0.40s
    hidden_dim = 4096

    def __init__(
        self,
        moshi_repo: str | Path,
        model_dir: str | Path,
        device: str = "cuda:0",
        anti_stall_overlap_frames: int = 4,
        anti_stall_pad_streak: int = 6,
        anti_stall_max_score: float = 0.3,
        anti_stall_bias: float = 12.0,
        anti_stall_cooldown: int = 4,
        wake_bias: float = 15.0,
    ) -> None:
        repo_path = str(Path(moshi_repo).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from moshi.models import LMGen, loaders

        self.device = torch.device(device)
        self.model_dir = Path(model_dir)
        self.anti_stall_overlap = int(anti_stall_overlap_frames)
        self.anti_stall_pad = int(anti_stall_pad_streak)
        self.anti_stall_max_s = float(anti_stall_max_score)
        self.anti_stall_bias = float(anti_stall_bias)
        self.anti_stall_cooldown = int(anti_stall_cooldown)
        self.wake_bias = float(wake_bias)

        self.mimi = loaders.get_mimi(
            str(self.model_dir / "tokenizer-e351c8d8-checkpoint125.safetensors"),
            device=self.device,
        )
        self.mimi.set_num_codebooks(8)
        self.lm = loaders.get_moshi_lm(
            str(self.model_dir / "model.safetensors"),
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.pad_id = int(self.lm.text_padding_token_id)
        self.epad_id = int(self.lm.end_of_text_padding_id)

        self._ctl: Dict[str, Any] = {
            "enabled": False,
            "lock_pad": False,
            "anti_stall_eligible": False,
            "wake_budget": 0,
            "cooldown": 0,
        }
        self.lm_gen = LMGen(
            self.lm,
            temp=0.8,
            temp_text=0.7,
            top_k=250,
            top_k_text=25,
            on_text_logits_hook=self._on_text_logits_hook,
        )

    def _on_text_logits_hook(self, text_logits: torch.Tensor) -> None:
        if not self._ctl["enabled"]:
            return
        if self._ctl["lock_pad"]:
            text_logits[..., :] = -1e4
            text_logits[..., self.pad_id] = 0.0
            return
        if self._ctl["wake_budget"] > 0 and self._ctl["cooldown"] <= 0:
            text_logits[..., self.pad_id] -= self.wake_bias
            text_logits[..., self.epad_id] -= self.wake_bias
            self._ctl["wake_budget"] -= 1
            self._ctl["cooldown"] = 3
            return
        if self._ctl["anti_stall_eligible"] and self._ctl["cooldown"] <= 0:
            text_logits[..., self.pad_id] -= self.anti_stall_bias
            self._ctl["cooldown"] = self.anti_stall_cooldown

    def reset_session(self, seed: int = 42) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self._ctl.update({
            "enabled": False, "lock_pad": False, "anti_stall_eligible": False,
            "wake_budget": 0, "cooldown": 0,
        })

    @torch.no_grad()
    def extract_hidden_stream(
        self,
        user_audio: np.ndarray,
        phase: str = "user_speaking",
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        self.reset_session(seed)
        n_frames = max(DECISION_STRIDE * 2, int(math.ceil(len(user_audio) / FRAME_SAMPLES)))
        stream = np.pad(user_audio.astype(np.float32), (0, max(0, n_frames * FRAME_SAMPLES - len(user_audio))))

        h_buf, p_buf, r_buf = [], [], []
        hs, ps, rmss, ts = [], [], [], []
        with self.mimi.streaming(1), self.lm_gen.streaming(1):
            self.mimi.reset_streaming()
            self.lm_gen.reset_streaming()
            for fi in range(n_frames):
                seg = stream[fi * FRAME_SAMPLES : (fi + 1) * FRAME_SAMPLES]
                codes = self.mimi.encode(torch.from_numpy(seg).to(self.device)[None, None, :])
                for k in range(codes.shape[-1]):
                    res = self.lm_gen._step(codes[:, :, k : k + 1])
                    if res is None:
                        continue
                    _tokens, tr_out = res
                    text_logits = self.lm.text_linear(tr_out)[0, 0].float()
                    probs = F.softmax(text_logits, dim=-1)
                    p_spk = float(max(0.0, min(1.0, 1.0 - (probs[self.pad_id] + probs[self.epad_id]).item())))
                    h_buf.append(tr_out[0, 0].detach().float().cpu().numpy())
                    p_buf.append(p_spk)
                    r_buf.append(compute_rms(seg))
                    if len(h_buf) == DECISION_STRIDE:
                        hs.append(np.mean(h_buf, axis=0).astype(np.float16))
                        ps.append(float(np.max(p_buf)))
                        rmss.append(float(np.mean(r_buf)))
                        ts.append(round((fi + 1) * FRAME_S, 3))
                        h_buf, p_buf, r_buf = [], [], []
        return {
            "H": np.stack(hs, axis=0) if hs else np.zeros((0, self.hidden_dim), dtype=np.float16),
            "p_speak": np.asarray(ps, dtype=np.float32),
            "rms": np.asarray(rmss, dtype=np.float32),
            "t_end": np.asarray(ts, dtype=np.float32),
        }

    @torch.no_grad()
    def run_active_speaker(
        self,
        lead_audio: np.ndarray,
        cue_audio: np.ndarray,
        controller: Optional[ActiveSpeakerController] = None,
        seed: int = 42,
        bidirectional: bool = True,
        post_cue_s: float = 12.0,
    ) -> Dict[str, Any]:
        """Run Base, Yield-Only, or Bidirectional Moshi Active-Speaker rollout (Algorithm 1)."""
        self.reset_session(seed)
        if controller is not None:
            controller.reset()
        self._ctl["enabled"] = controller is not None

        lead_dur = len(lead_audio) / SR
        stream = np.concatenate([lead_audio.astype(np.float32), cue_audio.astype(np.float32)])
        n_frames = int(math.ceil((len(stream) / SR + post_cue_s) / FRAME_S))
        padded = np.pad(stream, (0, max(0, n_frames * FRAME_SAMPLES - len(stream))))

        out_pcm: List[np.ndarray] = []
        h_buf: List[np.ndarray] = []
        consec_pad = 0
        since_last_word = 999
        overlap_frames = 0
        last_score = 0.0
        logs: List[Dict[str, Any]] = []

        with self.mimi.streaming(1), self.lm_gen.streaming(1):
            self.mimi.reset_streaming()
            self.lm_gen.reset_streaming()
            for fi in range(n_frames):
                t_s = (fi + 1) * FRAME_S
                seg = padded[fi * FRAME_SAMPLES : (fi + 1) * FRAME_SAMPLES]
                rms = compute_rms(seg)
                overlap_frames = overlap_frames + 1 if (t_s > lead_dur and rms >= 0.012) else 0
                if self._ctl["cooldown"] > 0:
                    self._ctl["cooldown"] -= 1

                self._ctl["anti_stall_eligible"] = bool(
                    bidirectional
                    and controller is not None
                    and controller.state == "NATIVE"
                    and t_s > lead_dur
                    and since_last_word <= 24
                    and overlap_frames >= self.anti_stall_overlap
                    and last_score <= self.anti_stall_max_s
                    and consec_pad >= self.anti_stall_pad
                )

                codes = self.mimi.encode(torch.from_numpy(seg).to(self.device)[None, None, :])
                for k in range(codes.shape[-1]):
                    res = self.lm_gen._step(codes[:, :, k : k + 1])
                    if res is None:
                        continue
                    tokens, tr_out = res
                    tt = int(tokens[0, 0, 0].item())
                    if tt in (self.pad_id, self.epad_id):
                        consec_pad += 1
                        since_last_word += 1
                    else:
                        consec_pad = 0
                        since_last_word = 0
                    pcm = self.mimi.decode(tokens[:, 1:]).squeeze().detach().float().cpu().numpy()
                    out_pcm.append(pcm)
                    h_buf.append(tr_out[0, 0].detach().float().cpu().numpy())

                    if len(h_buf) == DECISION_STRIDE and controller is not None:
                        h_step = np.mean(h_buf, axis=0)
                        h_buf.clear()
                        step_res = controller.step(h_step, rms=rms)
                        last_score = step_res.score
                        self._ctl["lock_pad"] = step_res.action in ("halt_speech", "wait_silent")
                        logs.append({"t_s": round(t_s, 3), "action": step_res.action, "score": round(step_res.score, 4)})

        return {
            "asst_wav": np.concatenate(out_pcm, axis=0) if out_pcm else np.zeros(0, dtype=np.float32),
            "asst_sr": SR,
            "user_wav": padded,
            "user_sr": SR,
            "logs": logs,
        }

    @torch.no_grad()
    def run_user_speaking(
        self,
        user_audio: np.ndarray,
        controller: Optional[UserSpeakingController] = None,
        seed: int = 42,
        post_user_s: float = 7.5,
    ) -> Dict[str, Any]:
        """Run paired Base or +BRIDGE User-Speaking rollout via on_text_logits_hook (Algorithm 2)."""
        self.reset_session(seed)
        if controller is not None:
            controller.reset()
        self._ctl["enabled"] = controller is not None

        n_frames = max(DECISION_STRIDE * 3, int(math.ceil((len(user_audio) / SR + post_user_s) / FRAME_S)))
        padded = np.pad(user_audio.astype(np.float32), (0, max(0, n_frames * FRAME_SAMPLES - len(user_audio))))

        out_pcm: List[np.ndarray] = []
        h_buf: List[np.ndarray] = []
        logs: List[Dict[str, Any]] = []
        with self.mimi.streaming(1), self.lm_gen.streaming(1):
            self.mimi.reset_streaming()
            self.lm_gen.reset_streaming()
            for fi in range(n_frames):
                t_s = (fi + 1) * FRAME_S
                seg = padded[fi * FRAME_SAMPLES : (fi + 1) * FRAME_SAMPLES]
                rms = compute_rms(seg)
                if self._ctl["cooldown"] > 0:
                    self._ctl["cooldown"] -= 1

                codes = self.mimi.encode(torch.from_numpy(seg).to(self.device)[None, None, :])
                for k in range(codes.shape[-1]):
                    res = self.lm_gen._step(codes[:, :, k : k + 1])
                    if res is None:
                        continue
                    tokens, tr_out = res
                    pcm = self.mimi.decode(tokens[:, 1:]).squeeze().detach().float().cpu().numpy()
                    out_pcm.append(pcm)
                    h_buf.append(tr_out[0, 0].detach().float().cpu().numpy())

                    if len(h_buf) == DECISION_STRIDE and controller is not None:
                        h_step = np.mean(h_buf, axis=0)
                        h_buf.clear()
                        step_res = controller.step(h_step, rms=rms)
                        if step_res.action == "stay_listen":
                            self._ctl["lock_pad"] = True
                            self._ctl["wake_budget"] = 0
                        elif step_res.action in ("force_speak_turn", "force_speak_barge"):
                            self._ctl["lock_pad"] = False
                            self._ctl["wake_budget"] = 3
                        else:
                            self._ctl["lock_pad"] = False
                        logs.append({
                            "t_s": round(t_s, 3),
                            "action": step_res.action,
                            "s_shield": round(step_res.s_shield, 4),
                            "s_turn": round(step_res.s_turn, 4),
                            "s_barge": round(step_res.s_barge, 4),
                        })

        return {
            "asst_wav": np.concatenate(out_pcm, axis=0) if out_pcm else np.zeros(0, dtype=np.float32),
            "asst_sr": SR,
            "user_wav": padded,
            "user_sr": SR,
            "logs": logs,
        }
