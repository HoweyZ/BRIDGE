"""Freeze-Omni (160ms modular Qwen2-7B pipeline, d=3584) BRIDGE adapter (§3.5).

Boundary mounting details (Symmetric Replacement Gating):
  - Native Freeze-Omni relies on a blind energy-based Silero VAD (0.19s cutoffs on any
    background noise) and a weak auxiliary ``predictor_head`` (0.707 Active-Speaker AUROC;
    0.301-0.493 User-Speaking AUROC).
  - BRIDGE reads the frozen Qwen2-7B final hidden state ``hs[0, -1]`` at 160ms chunk
    granularity (strided every 2 chunks = 0.32s decision cadence):
      * Active-Speaker: replaces blind Silero VAD + ``predictor_head`` with causal
        energy-gated shadow listening (RMS >= 0.008, 6-chunk pre-roll, 12-chunk idle reset)
        that shields active TTS while s_t <= tau_yield and transitions to ``stat='ss'``
        after Beat 2 silence (3 quiet 160ms chunks = 480ms, capped at 35 chunks).
      * User-Speaking: symmetrically disables ``predictor_head`` so the frozen Qwen2-7B
        4-primitive gate directly governs ``cl``/``ss`` transitions, paired with a 1.92s
        causal post-utterance silence fallback to deliver post-Wait/Ignore answers.
"""

from __future__ import annotations

import math
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from bridge.adapters.base import DuplexAdapter
from bridge.controllers import ActiveSpeakerController, UserSpeakingController
from bridge.features import compute_rms

IN_SR = 16000
CHUNK_S = 0.16
CHUNK_SAMPLES = int(IN_SR * CHUNK_S)  # 2,560 samples
DECISION_STRIDE = 2                   # 0.32s cadence

DEFAULT_SYS_PROMPT = (
    "You are a helpful voice assistant. Your answer should be "
    "coherent, natural, simple, complete. Do not answer too long."
)


class FbankStreamer:
    """Exact 160ms Kaldi filterbank streamer matching Freeze-Omni's official frontend."""

    def __init__(self) -> None:
        self.chunk_size = 16
        self.chunk_overlap = 3
        self.feat_dim = 80
        self.frame_size = 400
        self.frame_shift = 160
        self.frame_overlap = self.frame_size - self.frame_shift
        self.chunk_len = self.frame_shift * self.chunk_size
        self.reset()

    def reset(self) -> None:
        self.input_chunk = torch.zeros([1, self.chunk_size + self.chunk_overlap, self.feat_dim])
        self.input_sample = torch.zeros([1, self.chunk_len + self.frame_overlap, 1])

    def step(self, audio_np: np.ndarray) -> torch.Tensor:
        import torchaudio.compliance.kaldi as kaldi

        t = torch.from_numpy(audio_np.astype(np.float32)).reshape(1, -1, 1) * 32768.0
        self.input_sample[:, : self.frame_overlap, :] = self.input_sample[:, -self.frame_overlap :, :].clone()
        self.input_sample[:, self.frame_overlap :, :] = t
        xs = kaldi.fbank(
            waveform=self.input_sample.squeeze(-1),
            dither=0.0,
            frame_length=25,
            frame_shift=10,
            num_mel_bins=self.feat_dim,
        )
        self.input_chunk[:, : self.chunk_overlap, :] = self.input_chunk[:, -self.chunk_overlap :, :].clone()
        self.input_chunk[:, self.chunk_overlap :, :] = xs.squeeze(0)
        return self.input_chunk.clone()


class FreezeOmniAdapter(DuplexAdapter):
    """Architecture-native BRIDGE adapter for Freeze-Omni (Qwen2-7B + streaming TTS)."""

    backbone_name = "freeze_omni"
    dt_s = CHUNK_S * DECISION_STRIDE  # 0.32s
    hidden_dim = 3584

    def __init__(
        self,
        freeze_omni_repo: str | Path,
        checkpoint_dir: str | Path,
        llm_dir: str | Path,
        device: str = "cuda:0",
        sys_prompt: str = DEFAULT_SYS_PROMPT,
    ) -> None:
        repo_path = str(Path(freeze_omni_repo).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from bin.inference import AudioPipeline  # Freeze-Omni official pipeline

        self.device = torch.device(device)
        self.sys_prompt = sys_prompt
        self.fbank = FbankStreamer()
        self.pipe = AudioPipeline(model_path=str(checkpoint_dir), llm_path=str(llm_dir))
        self._last_obs: Dict[str, Any] = {"h": None, "p_ss": 0.0, "p_el": 0.0}
        self._force_continuous_listen: bool = False
        self._install_hook()
        self._sys_role = self.pipe.speech_dialogue(None, stat="pre", role=self.sys_prompt)

    def _install_hook(self) -> None:
        model = self.pipe.model
        obs = self._last_obs
        adapter = self

        def hooked_generate_one_step(inputs, stat, top_p=1.0, top_k=0, temperature=1.0):
            outputs = model.llm_decoder.model(**inputs)
            if stat in ("sl", "cl"):
                hs = outputs["last_hidden_state"]
                obs["h"] = hs[0, -1].detach().float().cpu().numpy()
                st_logits = model.predictor_head(hs)[0, :]
                prob = torch.nn.functional.softmax(st_logits[:, :-1], dim=-1)[-1]
                obs["p_ss"] = float(prob[1].item())
                obs["p_el"] = float(prob[2].item())
                if adapter._force_continuous_listen:
                    return None, outputs["past_key_values"], "cl", None
                pred = int(torch.argmax(prob).item())
                next_stat = "ss" if pred == 1 else "cl"
                return None, outputs["past_key_values"], next_stat, None

            last_logit = model.llm_decoder.lm_head(outputs["last_hidden_state"][:, -1:, :])
            last_id = model._post_decode(last_logit, temperature=temperature, top_k=top_k, top_p=top_p)
            ret_h = outputs["last_hidden_state"][:, -1:, :]
            if last_id[0][0] == model.tokenizer.eod_id:
                return None, outputs["past_key_values"], "sl", ret_h
            return last_id, outputs["past_key_values"], "cs", ret_h

        model._generate_one_step = hooked_generate_one_step

    def reset_session(self, seed: int = 42) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.fbank.reset()
        self._last_obs.update({"h": None, "p_ss": 0.0, "p_el": 0.0})

    def _fresh_state(self) -> Dict[str, Any]:
        out = deepcopy(self._sys_role)
        out.update({"adapter_cache": None, "encoder_cache": None, "pe_index": 0, "stat": "sl", "last_id": None})
        return out

    @torch.no_grad()
    def extract_hidden_stream(
        self,
        user_audio: np.ndarray,
        phase: str = "user_speaking",
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        self.reset_session(seed)
        self._force_continuous_listen = True
        n_chunks = max(DECISION_STRIDE * 2, int(math.ceil(len(user_audio) / CHUNK_SAMPLES)))
        stream = np.pad(user_audio.astype(np.float32), (0, max(0, n_chunks * CHUNK_SAMPLES - len(user_audio))))
        out = self._fresh_state()

        h_buf, p_buf, r_buf = [], [], []
        hs, ps, rmss, ts = [], [], [], []
        for ci in range(n_chunks):
            seg = stream[ci * CHUNK_SAMPLES : (ci + 1) * CHUNK_SAMPLES]
            feat = self.fbank.step(seg)
            out["stat"] = "sl" if ci == 0 else "cl"
            self._last_obs["h"] = None
            out = self.pipe.speech_dialogue(feat, **out)
            if self._last_obs["h"] is not None:
                h_buf.append(self._last_obs["h"])
                p_buf.append(self._last_obs["p_ss"])
                r_buf.append(compute_rms(seg))
                if len(h_buf) == DECISION_STRIDE:
                    hs.append(np.mean(h_buf, axis=0).astype(np.float16))
                    ps.append(float(np.max(p_buf)))
                    rmss.append(float(np.mean(r_buf)))
                    ts.append(round((ci + 1) * CHUNK_S, 3))
                    h_buf, p_buf, r_buf = [], [], []
        self._force_continuous_listen = False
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
        shadow_wake_rms: float = 0.008,
        shadow_idle_chunks: int = 12,
    ) -> Dict[str, Any]:
        """Run causal energy-gated shadow listening replacing blind Silero VAD (Algorithm 1)."""
        self.reset_session(seed)
        if controller is not None:
            controller.reset()
        self._force_continuous_listen = controller is not None

        stream = np.concatenate([lead_audio.astype(np.float32), cue_audio.astype(np.float32)])
        n_chunks = int(math.ceil(len(stream) / CHUNK_SAMPLES))
        padded = np.pad(stream, (0, max(0, n_chunks * CHUNK_SAMPLES - len(stream))))
        shadow = self._fresh_state()

        shadow_awake = False
        quiet_streak = 0
        h_buf: List[np.ndarray] = []
        logs: List[Dict[str, Any]] = []
        for ci in range(n_chunks):
            seg = padded[ci * CHUNK_SAMPLES : (ci + 1) * CHUNK_SAMPLES]
            rms = compute_rms(seg)
            if rms >= shadow_wake_rms:
                shadow_awake = True
                quiet_streak = 0
            elif shadow_awake:
                quiet_streak += 1
                if quiet_streak >= shadow_idle_chunks:
                    shadow_awake = False
                    shadow = self._fresh_state()
                    h_buf.clear()

            action = "native_pass"
            score = 0.0
            if shadow_awake:
                feat = self.fbank.step(seg)
                shadow["stat"] = "sl" if shadow["pe_index"] == 0 else "cl"
                self._last_obs["h"] = None
                shadow = self.pipe.speech_dialogue(feat, **shadow)
                if self._last_obs["h"] is not None:
                    h_buf.append(self._last_obs["h"])
                    if len(h_buf) == DECISION_STRIDE and controller is not None:
                        h_step = np.mean(h_buf, axis=0)
                        h_buf.clear()
                        res = controller.step(h_step, rms=rms)
                        action, score = res.action, res.score
            logs.append({"chunk": ci, "t_s": round((ci + 1) * CHUNK_S, 3), "action": action, "score": round(score, 4), "rms": round(rms, 5)})

        self._force_continuous_listen = False
        return {"logs": logs, "user_wav": padded, "user_sr": IN_SR}

    @torch.no_grad()
    def run_user_speaking(
        self,
        user_audio: np.ndarray,
        controller: Optional[UserSpeakingController] = None,
        seed: int = 42,
        post_silence_fallback_s: float = 1.92,
    ) -> Dict[str, Any]:
        """Run symmetric replacement gating disabling dead predictor_head (Algorithm 2)."""
        self.reset_session(seed)
        if controller is not None:
            controller.reset()
        self._force_continuous_listen = controller is not None

        n_chunks = max(DECISION_STRIDE * 2, int(math.ceil(len(user_audio) / CHUNK_SAMPLES)) + 20)
        padded = np.pad(user_audio.astype(np.float32), (0, max(0, n_chunks * CHUNK_SAMPLES - len(user_audio))))
        out = self._fresh_state()
        fallback_chunks = int(round(post_silence_fallback_s / CHUNK_S))

        h_buf: List[np.ndarray] = []
        quiet_after_speech = 0
        saw_speech = False
        logs: List[Dict[str, Any]] = []
        for ci in range(n_chunks):
            seg = padded[ci * CHUNK_SAMPLES : (ci + 1) * CHUNK_SAMPLES]
            rms = compute_rms(seg)
            if rms > 0.005:
                saw_speech = True
                quiet_after_speech = 0
            elif saw_speech:
                quiet_after_speech += 1

            feat = self.fbank.step(seg)
            out["stat"] = "sl" if ci == 0 else "cl"
            self._last_obs["h"] = None
            out = self.pipe.speech_dialogue(feat, **out)

            action = "native_pass"
            if self._last_obs["h"] is not None:
                h_buf.append(self._last_obs["h"])
                if len(h_buf) == DECISION_STRIDE and controller is not None:
                    h_step = np.mean(h_buf, axis=0)
                    h_buf.clear()
                    res = controller.step(h_step, rms=rms)
                    action = res.action
                    if action == "native_pass" and (not controller.speak_lock) and quiet_after_speech >= fallback_chunks:
                        action = "force_speak_turn"
                        controller.speak_lock = True
            logs.append({"chunk": ci, "t_s": round((ci + 1) * CHUNK_S, 3), "action": action, "rms": round(rms, 5)})

        self._force_continuous_listen = False
        return {"logs": logs, "user_wav": padded, "user_sr": IN_SR}
