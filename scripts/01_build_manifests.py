#!/usr/bin/env python3
"""Step 1: Build strict 2-fold out-of-fold DuplexAct manifests (Paper Section 4.1).

Generates deterministic, zero-leakage manifests for:
  - Active-Speaker Half (N = 2,291; 3 actions, 12 conditions):
      * Fold 0 evaluated by gate trained on Partition A (75/25 train/val)
      * Fold 1 evaluated by mirror gate trained on Partition B
      * Strictly unseen holdouts in BOTH folds: Revise* (R5), Shift Topic* (R6), Wrap up* (H5)
  - User-Speaking Half (N = 2,400; 5 actions, 12 conditions):
      * Fold 0 (1,680) vs. Fold 1 (720) with 42/18 train/val per seen condition
      * Strictly unseen holdouts in BOTH folds: With Delay* (T2), Other-Directed* (G2), Intra-Sentential* (W3)
      * Backchannel remains unsupervised as a boundary diagnostic.

Example:
    python scripts/01_build_manifests.py \\
        --duplexact-root /path/to/DuplexAct \\
        --phase both \\
        --out-dir artifacts/manifests
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from bridge.roles import ACTIVE_UNSEEN_CONDS, USER_UNSEEN_CONDS

ACTIVE_SPEAKER_ACTIONS = ("respond_and_recover", "stop", "hold_floor")
USER_SPEAKING_ACTIONS = ("turn_taking", "interrupt_user", "ignore", "wait", "backchannel")


def deterministic_seed(key: str) -> int:
    """Stable cross-platform integer seed derived from dialogue identifier."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) % (2 ** 31 - 1)


def assign_two_fold_splits(
    rows: List[Dict[str, Any]],
    unseen_conds: frozenset[str],
    parta_frac: float = 0.30,
    val_frac: float = 0.25,
) -> List[Dict[str, Any]]:
    """Assign deterministic stratified 2-fold partitions with zero unseen-condition leakage."""
    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cond[str(row["condition"])].append(row)

    out: List[Dict[str, Any]] = []
    for cond, items in sorted(by_cond.items()):
        items_sorted = sorted(items, key=lambda x: str(x["sample_id"]))
        n = len(items_sorted)
        n_parta = max(2, int(round(n * parta_frac)))
        n_val_a = max(1, int(round(n_parta * val_frac)))
        is_unseen = cond in unseen_conds

        for idx, item in enumerate(items_sorted):
            rec = dict(item)
            rec["is_unseen_holdout"] = is_unseen
            rec["seed"] = int(rec.get("seed", deterministic_seed(f"{rec['action']}:{cond}:{rec['sample_id']}")))
            if idx < n_parta:
                # Partition A (Fold 1 OOF test; Fold 0 gate train/val)
                rec["fold"] = 1
                rec["parta_split"] = "val" if (is_unseen or idx < n_val_a) else "train"
                rec["partb_split"] = "test"
            else:
                # Partition B (Fold 0 OOF test; Fold 1 gate train/val)
                rec["fold"] = 0
                b_idx = idx - n_parta
                n_val_b = max(1, int(round((n - n_parta) * val_frac)))
                rec["parta_split"] = "test"
                rec["partb_split"] = "val" if (is_unseen or b_idx < n_val_b) else "train"
            out.append(rec)
    return out


def discover_duplexact_entries(duplexact_root: Path, actions: tuple[str, ...]) -> List[Dict[str, Any]]:
    """Discover DuplexAct dialogue metadata files under ``<duplexact_root>/<action>/<condition>/<sample_id>``."""
    rows: List[Dict[str, Any]] = []
    for act in actions:
        act_dir = duplexact_root / act
        if not act_dir.exists():
            continue
        for cond_dir in sorted(p for p in act_dir.iterdir() if p.is_dir()):
            for meta_path in sorted(cond_dir.glob("*/metadata.json")):
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                sample_dir = meta_path.parent
                rows.append({
                    "key": f"{act}__{cond_dir.name}__{sample_dir.name}",
                    "action": act,
                    "condition": cond_dir.name,
                    "sample_id": sample_dir.name,
                    "sample_dir": str(sample_dir),
                    **{k: v for k, v in meta.items() if k not in ("action", "condition", "sample_id")},
                })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 2-fold out-of-fold DuplexAct manifests.")
    ap.add_argument("--duplexact-root", type=Path, required=True, help="Root directory of DuplexAct dataset.")
    ap.add_argument("--phase", choices=["active_speaker", "user_speaking", "both"], default="both")
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/manifests"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase in ("active_speaker", "both"):
        raw_act = discover_duplexact_entries(args.duplexact_root, ACTIVE_SPEAKER_ACTIONS)
        manifest_act = assign_two_fold_splits(raw_act, ACTIVE_UNSEEN_CONDS, parta_frac=0.285, val_frac=0.25)
        out_path = args.out_dir / "active_speaker_manifest.json"
        out_path.write_text(json.dumps(manifest_act, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Active-Speaker] Wrote {len(manifest_act)} entries -> {out_path}")

    if args.phase in ("user_speaking", "both"):
        raw_usr = discover_duplexact_entries(args.duplexact_root, USER_SPEAKING_ACTIONS)
        manifest_usr = assign_two_fold_splits(raw_usr, USER_UNSEEN_CONDS, parta_frac=0.30, val_frac=0.30)
        out_path = args.out_dir / "user_speaking_manifest.json"
        out_path.write_text(json.dumps(manifest_usr, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[User-Speaking] Wrote {len(manifest_usr)} entries -> {out_path}")


if __name__ == "__main__":
    main()
