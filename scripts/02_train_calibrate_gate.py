#!/usr/bin/env python3
"""Step 2: Train & calibrate frozen-latent BRIDGE gates with Linear-vs-MLP validation audit.

Reads extracted causal hidden trajectories (``.npz`` per clip) plus a fold manifest,
strictly excludes the 3 zero-shot holdout conditions for the target phase, evaluates
both ``linear`` and ``mlp`` candidates under Occam's razor, and calibrates finite-sample
peak-quantile thresholds on held-out validation negatives (Paper Eqs. 1-4).

Example:
    python scripts/02_train_calibrate_gate.py \\
        --config configs/minicpm_o45.yaml \\
        --phase user_speaking \\
        --manifest artifacts/manifests/user_speaking_manifest.json \\
        --hidden-dir artifacts/hidden/minicpm_user_speaking \\
        --fold 0 \\
        --out-dir artifacts/gates/minicpm_user_speaking
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml

from bridge.gates import select_and_train_active_gate, train_four_way_listening_gate
from bridge.roles import get_active_speaker_label


def _load_hidden_stream(npz_path: Path, stream: str) -> np.ndarray:
    d = np.load(npz_path, allow_pickle=True)
    if stream == "h_all" and all(k in d for k in ("h_sem", "h_branch", "h_ctrl")):
        return np.concatenate([
            d["h_sem"].astype(np.float32),
            d["h_branch"].astype(np.float32),
            d["h_ctrl"].astype(np.float32),
        ], axis=1)
    if stream in d:
        return d[stream].astype(np.float32)
    return d["h"].astype(np.float32) if "h" in d else d["H"].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & calibrate a BRIDGE frozen-latent gate.")
    ap.add_argument("--config", type=Path, required=True, help="Backbone YAML config under configs/.")
    ap.add_argument("--phase", choices=["active_speaker", "user_speaking"], required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="Manifest JSON produced by Step 1.")
    ap.add_argument("--hidden-dir", type=Path, required=True, help="Directory of extracted per-clip .npz files.")
    ap.add_argument("--fold", type=int, choices=[0, 1], default=0, help="Target OOF fold (0 trains on PartA, 1 on PartB).")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_key = "parta_split" if args.fold == 0 else "partb_split"
    stream = str(cfg.get("hidden_stream", "h"))
    phase_cfg = cfg[args.phase]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "active_speaker":
        train_clips: List[Dict[str, Any]] = []
        val_clips: List[Dict[str, Any]] = []
        for row in manifest:
            sp = row.get(split_key)
            if sp not in ("train", "val"):
                continue
            npz = args.hidden_dir / f"{row['sample_id']}.npz"
            if not npz.exists():
                npz = args.hidden_dir / f"{row['key']}.npz"
            if not npz.exists():
                continue
            d = np.load(npz, allow_pickle=True)
            H = _load_hidden_stream(npz, stream)
            if len(H) < 2:
                continue
            clip = {
                "H": H,
                "label": get_active_speaker_label(row["action"]),
                "onset_idx": int(d["cue_start_chunk"]) if "cue_start_chunk" in d else 0,
                "condition": row["condition"],
                "domain": str(row.get("domain", "unknown")),
            }
            (train_clips if sp == "train" else val_clips).append(clip)

        gate, report = select_and_train_active_gate(
            train_clips=train_clips,
            val_clips=val_clips,
            smooth_k=int(phase_cfg.get("smooth_k", 1)),
            alpha=float(phase_cfg.get("alpha", 0.015)),
            mlp_arch=str(phase_cfg.get("mlp_arch", "mlp64")),
            epochs=int(phase_cfg.get("epochs", 80)),
            device=args.device,
        )
        ckpt_path = args.out_dir / f"fold{args.fold}_active_gate.pt"
        gate.save(ckpt_path, extra_meta={"backbone": cfg["backbone"], "fold": args.fold, "stream": stream})
    else:
        clips: List[Dict[str, Any]] = []
        for row in manifest:
            sp = row.get(split_key)
            if sp not in ("train", "val"):
                continue
            npz = args.hidden_dir / f"{row['key']}.npz"
            if not npz.exists():
                npz = args.hidden_dir / f"{row['sample_id']}.npz"
            if not npz.exists():
                continue
            d = np.load(npz, allow_pickle=True)
            H = _load_hidden_stream(npz, stream)
            if len(H) < 2:
                continue
            p_spk = (
                (1.0 - d["p_listen"].astype(np.float32))
                if ("p_listen" in d and "p_speak" not in d)
                else d["p_speak"].astype(np.float32)
            )
            t_end = (
                d["t_end"].astype(np.float32)
                if "t_end" in d
                else np.arange(1, len(H) + 1, dtype=np.float32) * float(cfg["dt_s"])
            )
            clips.append({**row, "split": sp, "H": H, "p_speak": p_spk, "t_end": t_end})

        gate, report = train_four_way_listening_gate(
            clips=clips,
            dt_s=float(cfg["dt_s"]),
            smooth_k=int(phase_cfg.get("smooth_k", 1)),
            alpha=str(phase_cfg.get("alpha", "0.03")),
            epochs=int(phase_cfg.get("epochs", 90)),
            device=args.device,
        )
        ckpt_path = args.out_dir / f"fold{args.fold}_listen_gate.pt"
        gate.save(ckpt_path, extra_meta={"backbone": cfg["backbone"], "fold": args.fold, "stream": stream})

    report_path = args.out_dir / f"fold{args.fold}_{args.phase}_audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved gate -> {ckpt_path}")
    print(f"Saved audit report -> {report_path} (selected_arch={report['selected_arch']})")


if __name__ == "__main__":
    main()
