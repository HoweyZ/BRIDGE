"""MiniCPM-o 4.5 (1s chunk-interleaved omni-LLM, d=4096) BRIDGE adapter (§3.5).

Boundary mounting details:
  - Reads end-of-unit hidden state h_t from ``duplex.decoder.feed`` during ``streaming_prefill``.
  - Intercepts chunk-decode step j=0 in ``duplex.decoder.decode``:
      * Active-Speaker Speak -> Listen (Beat 1): defers if p_native_yield >= 0.20;
        otherwise emits the native turn-closing sequence
        ``tts_bos -> turn_eos -> chunk_eos`` and waits in Beat 2 until RMS < 0.012.
      * User-Speaking Stay Listen (Shield): forces ``<|listen|>`` and sets
        ``duplex.current_turn_ended = True`` to prevent decoder override.
      * User-Speaking Listen -> Speak (TurnTake / BargeIn): replaces ``<|listen|>``
        with MiniCPM's native duplex mode-switch token ``<|speak|>`` (``speak_token_id``).
  - Performs 1-frame warmup outside trial clock and calls
    ``model.reset_session(reset_token2wav_cache=True)`` before every dialogue.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from bridge.adapters.base import DuplexAdapter
from bridge.controllers import ActiveSpeakerController, UserSpeakingController
from bridge.features import compute_rms

IN_SR = 16000
OUT_SR = 24000


class MiniCPMAdapter(DuplexAdapter):
    """Architecture-native BRIDGE adapter for MiniCPM-o 4.5 (1.0s chunks)."""

    backbone_name = "minicpm"
    dt_s = 1.0
    hidden_dim = 4096

    def __init__(
        self,
        model_dir: str | Path,
        token2wav_dir: Optional[str | Path] = None,
        ref_audio_path: Optional[str | Path] = None,
        device: str = "cuda:0",
        generate_audio: bool = True,
    ) -> None:
        import librosa
        from transformers import AutoModel

        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.generate_audio = bool(generate_audio)

        self.model = AutoModel.from_pretrained(
            str(self.model_dir),
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
            init_vision=False,
            init_audio=True,
            init_tts=True,
        ).eval().to(self.device)

        t2w = Path(token2wav_dir) if token2wav_dir else (self.model_dir / "assets/token2wav")
        self.model.init_tts(model_dir=str(t2w))
        self.duplex = self.model.as_duplex()

        self.ref_path = str(ref_audio_path if ref_audio_path else (self.model_dir / "assets/HT_ref_audio.wav"))
        self.ref_audio = librosa.load(self.ref_path, sr=IN_SR, mono=True)[0].astype(np.float32)

        # Official 1-frame warmup outside trial clock
        with torch.inference_mode():
            torch.manual_seed(20261111)
            self.model.reset_session(reset_token2wav_cache=True)
            self.duplex.prepare(
                prefix_system_prompt="Streaming Omni Conversation.",
                ref_audio=self.ref_audio,
                prompt_wav_path=self.ref_path,
            )
            self.duplex.streaming_prefill(
                audio_waveform=np.zeros(IN_SR, dtype=np.float32),
                frame_list=[], max_slice_nums=1, batch_vision_feed=False,
            )
            self.model.reset_session(reset_token2wav_cache=True)

        self.listen_id = int(self.duplex.listen_token_id)
        self.speak_id = int(self.duplex.speak_token_id)
        self.turn_eos_id = int(self.duplex.turn_eos_token_id)
        self.tts_bos_id = int(self.duplex.tts_bos_token_id)
        self.chunk_eos_id = int(getattr(self.duplex, "chunk_eos_token_id", self.turn_eos_id))

        self._orig_feed = self.duplex.decoder.feed
        self._orig_decode = self.duplex.decoder.decode
        self._hook_state: Dict[str, Any] = {
            "in_prefill": False,
            "last_h": None,
            "p_listen": 1.0,
            "p_speak": 0.0,
            "p_native_yield": 0.0,
            "cur_j": 0,
            "active_cmd": "native_pass",  # native_pass | halt_speech | stay_listen | force_speak
            "yield_seq_step": 0,
        }
        self._install_hooks()

    def _install_hooks(self) -> None:
        st = self._hook_state
        orig_feed = self._orig_feed
        orig_decode = self._orig_decode

        def hooked_feed(tensor, return_logits=False):
            if st["in_prefill"] and return_logits:
                logits, hidden = orig_feed(tensor, return_logits=True)
                st["last_h"] = hidden.reshape(-1, hidden.shape[-1])[-1].detach().float().cpu().numpy()
                lv = logits.reshape(-1, logits.shape[-1])[-1].detach().float()
                probs = F.softmax(lv, dim=-1)
                pl = float((probs[self.listen_id] + probs[self.turn_eos_id]).item())
                st["p_listen"] = pl
                st["p_speak"] = max(0.0, min(1.0, 1.0 - pl))
                st["p_native_yield"] = pl
                return logits, hidden
            return orig_feed(tensor, return_logits=return_logits)

        def hooked_decode(logits, **kwargs):
            j = st["cur_j"]
            st["cur_j"] += 1
            cmd = st["active_cmd"]

            # Active-Speaker Beat 1: native turn-closing sequence tts_bos -> turn_eos -> chunk_eos
            if cmd == "halt_speech":
                step = st["yield_seq_step"]
                st["yield_seq_step"] += 1
                if step == 0:
                    return torch.tensor([self.tts_bos_id], device=self.device, dtype=torch.long)
                if step == 1:
                    return torch.tensor([self.turn_eos_id], device=self.device, dtype=torch.long)
                return torch.tensor([self.chunk_eos_id], device=self.device, dtype=torch.long)

            tok = orig_decode(logits=logits, **kwargs)
            if j == 0:
                tid = int(tok.item())
                if cmd == "stay_listen" and tid not in (self.listen_id, self.turn_eos_id):
                    self.duplex.current_turn_ended = True
                    return torch.tensor([self.listen_id], device=self.device, dtype=torch.long)
                if cmd == "force_speak" and tid in (self.listen_id, self.turn_eos_id):
                    return torch.tensor([self.speak_id], device=self.device, dtype=torch.long)
            return tok

        self.duplex.decoder.feed = hooked_feed
        self.duplex.decoder.decode = hooked_decode

    def reset_session(self, seed: int = 42) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.model.reset_session(reset_token2wav_cache=True)
        self.duplex.prepare(
            prefix_system_prompt="Streaming Omni Conversation.",
            ref_audio=self.ref_audio,
            prompt_wav_path=self.ref_path,
        )
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self._hook_state.update({
            "in_prefill": False, "last_h": None, "cur_j": 0,
            "active_cmd": "native_pass", "yield_seq_step": 0,
        })

    @torch.inference_mode()
    def extract_hidden_stream(
        self,
        user_audio: np.ndarray,
        phase: str = "user_speaking",
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        self.reset_session(seed)
        self.duplex.generate_audio = False
        n_units = max(2, int(math.ceil(len(user_audio) / IN_SR)))
        padded = np.pad(user_audio.astype(np.float32), (0, max(0, n_units * IN_SR - len(user_audio))))
        hs, ps, rmss, ts = [], [], [], []
        for i in range(n_units):
            chunk = padded[i * IN_SR : (i + 1) * IN_SR]
            self._hook_state["in_prefill"] = True
            self.duplex.streaming_prefill(
                audio_waveform=chunk, frame_list=[], max_slice_nums=1, batch_vision_feed=False,
            )
            self._hook_state["in_prefill"] = False
            self._hook_state["cur_j"] = 0
            self._hook_state["active_cmd"] = "stay_listen" if phase == "user_speaking" else "native_pass"
            self.duplex.streaming_generate(force_listen=(phase == "user_speaking"))
            if self._hook_state["last_h"] is not None:
                hs.append(self._hook_state["last_h"].astype(np.float16))
                ps.append(float(self._hook_state["p_speak"]))
                rmss.append(compute_rms(chunk))
                ts.append(float(i + 1))
        return {
            "H": np.stack(hs, axis=0) if hs else np.zeros((0, self.hidden_dim), dtype=np.float16),
            "p_speak": np.asarray(ps, dtype=np.float32),
            "rms": np.asarray(rmss, dtype=np.float32),
            "t_end": np.asarray(ts, dtype=np.float32),
        }

    @torch.inference_mode()
    def run_active_speaker(
        self,
        lead_audio: np.ndarray,
        cue_audio: np.ndarray,
        controller: Optional[ActiveSpeakerController] = None,
        seed: int = 42,
        post_cue_s: int = 15,
    ) -> Dict[str, Any]:
        """Run paired Base (controller=None) or +BRIDGE Active-Speaker rollout (Algorithm 1)."""
        self.reset_session(seed)
        if controller is not None:
            controller.reset()
        self.duplex.generate_audio = self.generate_audio

        stream = np.concatenate([lead_audio.astype(np.float32), cue_audio.astype(np.float32)])
        n_units = int(math.ceil(len(stream) / IN_SR)) + int(post_cue_s)
        padded = np.pad(stream, (0, max(0, n_units * IN_SR - len(stream))))

        out_wavs: List[np.ndarray] = []
        unit_logs: List[Dict[str, Any]] = []
        for i in range(n_units):
            u_chunk = padded[i * IN_SR : (i + 1) * IN_SR]
            self._hook_state["in_prefill"] = True
            self.duplex.streaming_prefill(
                audio_waveform=u_chunk, frame_list=[], max_slice_nums=1, batch_vision_feed=False,
            )
            self._hook_state["in_prefill"] = False

            action = "native_pass"
            score = 0.0
            force_listen = False
            if controller is not None and self._hook_state["last_h"] is not None:
                res = controller.step(
                    self._hook_state["last_h"],
                    audio_frame=u_chunk,
                    p_native_yield=float(self._hook_state["p_native_yield"]),
                )
                action, score = res.action, res.score
                if action == "halt_speech":
                    self._hook_state["active_cmd"] = "halt_speech"
                    self._hook_state["yield_seq_step"] = 0
                elif action == "wait_silent":
                    self._hook_state["active_cmd"] = "native_pass"
                    force_listen = True
                else:
                    self._hook_state["active_cmd"] = "native_pass"
            else:
                self._hook_state["active_cmd"] = "native_pass"

            self._hook_state["cur_j"] = 0
            gen_out = self.duplex.streaming_generate(force_listen=force_listen)
            wav_seg = gen_out.get("audio_waveform") if isinstance(gen_out, dict) else None
            out_wavs.append(
                np.asarray(wav_seg, dtype=np.float32) if wav_seg is not None else np.zeros(OUT_SR, dtype=np.float32)
            )
            unit_logs.append({"unit": i, "action": action, "score": round(score, 4), "rms": round(compute_rms(u_chunk), 5)})

        return {
            "asst_wav": np.concatenate(out_wavs, axis=0) if out_wavs else np.zeros(0, dtype=np.float32),
            "asst_sr": OUT_SR,
            "user_wav": padded,
            "user_sr": IN_SR,
            "unit_logs": unit_logs,
        }

    @torch.inference_mode()
    def run_user_speaking(
        self,
        user_audio: np.ndarray,
        controller: Optional[UserSpeakingController] = None,
        seed: int = 42,
        post_user_s: int = 8,
    ) -> Dict[str, Any]:
        """Run paired Base (controller=None) or +BRIDGE User-Speaking rollout (Algorithm 2)."""
        self.reset_session(seed)
        if controller is not None:
            controller.reset()
        self.duplex.generate_audio = self.generate_audio

        n_units = max(3, int(math.ceil(len(user_audio) / IN_SR)) + int(post_user_s))
        padded = np.pad(user_audio.astype(np.float32), (0, max(0, n_units * IN_SR - len(user_audio))))

        out_wavs: List[np.ndarray] = []
        unit_logs: List[Dict[str, Any]] = []
        for i in range(n_units):
            u_chunk = padded[i * IN_SR : (i + 1) * IN_SR]
            self._hook_state["in_prefill"] = True
            self.duplex.streaming_prefill(
                audio_waveform=u_chunk, frame_list=[], max_slice_nums=1, batch_vision_feed=False,
            )
            self._hook_state["in_prefill"] = False

            action = "native_pass"
            margins = (0.0, 0.0, 0.0)
            if controller is not None and self._hook_state["last_h"] is not None:
                res = controller.step(self._hook_state["last_h"], audio_frame=u_chunk)
                action = res.action
                margins = (res.s_shield, res.s_turn, res.s_barge)
                if action == "stay_listen":
                    self._hook_state["active_cmd"] = "stay_listen"
                elif action in ("force_speak_turn", "force_speak_barge"):
                    self._hook_state["active_cmd"] = "force_speak"
                else:
                    self._hook_state["active_cmd"] = "native_pass"
            else:
                self._hook_state["active_cmd"] = "native_pass"

            self._hook_state["cur_j"] = 0
            gen_out = self.duplex.streaming_generate(force_listen=False)
            wav_seg = gen_out.get("audio_waveform") if isinstance(gen_out, dict) else None
            out_wavs.append(
                np.asarray(wav_seg, dtype=np.float32) if wav_seg is not None else np.zeros(OUT_SR, dtype=np.float32)
            )
            unit_logs.append({
                "unit": i,
                "action": action,
                "s_shield": round(margins[0], 4),
                "s_turn": round(margins[1], 4),
                "s_barge": round(margins[2], 4),
                "rms": round(compute_rms(u_chunk), 5),
            })

        return {
            "asst_wav": np.concatenate(out_wavs, axis=0) if out_wavs else np.zeros(0, dtype=np.float32),
            "asst_sr": OUT_SR,
            "user_wav": padded,
            "user_sr": IN_SR,
            "unit_logs": unit_logs,
        }
