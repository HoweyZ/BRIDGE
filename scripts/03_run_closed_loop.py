#!/usr/bin/env python3
"""Step 3: Run paired Base vs. +BRIDGE out-of-fold closed-loop rollouts (multi-GPU shardable).

Runs identical random seeds, system prompts, and streaming audio inputs for both the
unmodified frozen backbone (``baseline``) and ``+BRIDGE`` (Algorithm 1 or Algorithm 2),
saving dual-track waveforms and per-step trigger logs atomically for resumable execution.

Example:
    python scripts/03_run_closed_loop.py \\
        --config configs/minicpm_o45.yaml \\
        --phase active_speaker \\
        --model-dir /path/to/MiniCPM-o-4.5 \\
        --manifest artifacts/manifests/active_speaker_manifest.json \\
        --gate-ckpt artifacts/gates/minicpm_active/fold0_active_gate.pt \\
        --fold 0 --shard-id 0 --num-shards 4 \\
        --out-dir artifacts/rollouts/minicpm_active
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

from bridge.adapters import ADAPTER_REGISTRY
from bridge.controllers import (
    ActiveSpeakerConfig,
    ActiveSpeakerController,
    UserSpeakingConfig,
    UserSpeakingController,
)
from bridge.gates import ActiveSpeakerGateEnsemble, ListeningGateEnsemble


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_wav(path: Path, wav: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.wav")
    sf.write(str(tmp), wav, sr, subtype="PCM_16")
    os.replace(tmp, path)


def build_adapter(backbone: str, args: argparse.Namespace, cfg: Dict[str, Any]):
    if backbone == "synthetic":
        return ADAPTER_REGISTRY["synthetic"]()
    if backbone == "minicpm":
        return ADAPTER_REGISTRY["minicpm"](
            model_dir=args.model_dir,
            token2wav_dir=args.aux_dir,
            device=args.device,
        )
    if backbone == "freeze_omni":
        return ADAPTER_REGISTRY["freeze_omni"](
            freeze_omni_repo=args.repo_dir,
            checkpoint_dir=args.model_dir,
            llm_dir=args.aux_dir,
            device=args.device,
        )
    if backbone == "moshi":
        return ADAPTER_REGISTRY["moshi"](
            moshi_repo=args.repo_dir,
            model_dir=args.model_dir,
            device=args.device,
        )
    if backbone == "lychee_fd":
        return ADAPTER_REGISTRY["lychee_fd"](
            lychee_repo=args.repo_dir,
            model_dir=args.model_dir,
            token2wav_dir=args.aux_dir,
            stream=str(cfg.get("hidden_stream", "h_all")),
            device=args.device,
        )
    raise ValueError(f"Unsupported backbone: {backbone!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run paired Base vs. +BRIDGE out-of-fold rollouts.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--phase", choices=["active_speaker", "user_speaking"], required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--gate-ckpt", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to local frozen backbone weights.")
    ap.add_argument("--repo-dir", type=Path, default=None, help="Optional third-party backbone repo path.")
    ap.add_argument("--aux-dir", type=Path, default=None, help="Optional auxiliary path (LLM or token2wav dir).")
    ap.add_argument("--fold", type=int, choices=[0, 1], required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    phase_cfg = cfg[args.phase]
    sr = int(cfg.get("sample_rate", 16000))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    fold_rows = [r for r in manifest if int(r["fold"]) == args.fold]
    shard_rows = [r for i, r in enumerate(fold_rows) if i % args.num_shards == args.shard_id]

    adapter = build_adapter(str(cfg["backbone"]), args, cfg)

    if args.phase == "active_speaker":
        gate = ActiveSpeakerGateEnsemble.load(args.gate_ckpt, device=args.device)
        controller = ActiveSpeakerController(
            gate,
            ActiveSpeakerConfig(
                smooth_k=int(phase_cfg.get("smooth_k", 1)),
                tau_hold=phase_cfg.get("tau_hold"),
                silence_rms_floor=float(phase_cfg.get("silence_rms_floor", 0.012)),
                silence_wait_steps=int(phase_cfg.get("silence_wait_steps", 2)),
                max_wait_steps=int(phase_cfg.get("max_wait_steps", 15)),
                native_yield_defer_p=float(phase_cfg.get("native_yield_defer_p", 0.0)),
            ),
        )
    else:
        gate = ListeningGateEnsemble.load(args.gate_ckpt, device=args.device)
        controller = UserSpeakingController(
            gate,
            UserSpeakingConfig(
                dt_s=float(cfg["dt_s"]),
                smooth_k=int(phase_cfg.get("smooth_k", 1)),
                active_audio_rms_floor=float(phase_cfg.get("active_audio_rms_floor", 0.005)),
                shield_hysteresis_s=float(phase_cfg.get("shield_hysteresis_s", 2.0)),
            ),
        )

    print(
        f"[{cfg['backbone']} | {args.phase} | Fold {args.fold} | Shard {args.shard_id}/{args.num_shards}] "
        f"{len(shard_rows)}/{len(fold_rows)} clips"
    )

    for idx, row in enumerate(shard_rows, 1):
        clip_dir = args.out_dir / f"fold{args.fold}" / row["action"] / row["condition"] / row["sample_id"]
        done_b = (clip_dir / "baseline" / "complete.json").exists()
        done_r = (clip_dir / "bridge" / "complete.json").exists()
        if done_b and done_r:
            continue

        seed = int(row.get("seed", 42))
        if args.phase == "active_speaker":
            sdir = Path(row["sample_dir"])
            lead = librosa.load(str(sdir / "lead_in.wav"), sr=sr, mono=True)[0].astype(np.float32)
            cue = librosa.load(str(sdir / "cue.wav"), sr=sr, mono=True)[0].astype(np.float32)
            for tag, ctrl in (("baseline", None), ("bridge", controller)):
                if (clip_dir / tag / "complete.json").exists():
                    continue
                res = adapter.run_active_speaker(lead, cue, controller=ctrl, seed=seed)
                if "asst_wav" in res:
                    atomic_write_wav(clip_dir / tag / "output.wav", res["asst_wav"], int(res["asst_sr"]))
                if "user_wav" in res:
                    atomic_write_wav(clip_dir / tag / "user.wav", res["user_wav"], int(res["user_sr"]))
                meta = {k: v for k, v in res.items() if not k.endswith("_wav")}
                atomic_write_json(clip_dir / tag / "complete.json", meta)
        else:
            wav = librosa.load(str(row["wav_path"]), sr=sr, mono=True)[0].astype(np.float32)
            for tag, ctrl in (("baseline", None), ("bridge", controller)):
                if (clip_dir / tag / "complete.json").exists():
                    continue
                res = adapter.run_user_speaking(wav, controller=ctrl, seed=seed)
                if "asst_wav" in res:
                    atomic_write_wav(clip_dir / tag / "output.wav", res["asst_wav"], int(res["asst_sr"]))
                if "user_wav" in res:
                    atomic_write_wav(clip_dir / tag / "user.wav", res["user_wav"], int(res["user_sr"]))
                meta = {k: v for k, v in res.items() if not k.endswith("_wav")}
                atomic_write_json(clip_dir / tag / "complete.json", meta)

        if idx % 20 == 0 or idx == len(shard_rows):
            print(f"  Completed {idx}/{len(shard_rows)} clips", flush=True)


if __name__ == "__main__":
    main()
