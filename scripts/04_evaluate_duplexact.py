#!/usr/bin/env python3
"""Step 4: DuplexAct GPT-5.4 judging (12-control calibration gate) & paired statistical summary.

Reads ASR-aligned rollout records (with Whisper-large-v3 word timestamps and deterministic
Interactiveness I), runs OpenAI-compatible GPT-5.4 judging (temperature=0, JSON object
output, disk-cached by SHA-256 prompt hash), and outputs:
  - Per-action and per-condition Interactiveness (I), Conditional Adherence (S|I),
    Joint Full-Success Rate (J = I x (S|I)), Stop Lag / Absolute Entry Error |dt|,
  - Exact two-sided paired McNemar p-values & 2,000-resample paired bootstrap 95% CIs,
  - Full 100%-coverage Four-Quadrant Causal Ledger (Paper Tables 5 & 8).

Environment variables (no hardcoded credentials):
    export OPENAI_API_KEY="your-api-key"
    export OPENAI_BASE_URL="https://api.openai.com/v1/chat/completions"   # optional override
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bridge.metrics import (
    paired_bootstrap_stats,
    summarize_active_quadrants,
    summarize_user_quadrants,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL_ID = "gpt-5.4"


def parse_yes_no_json(raw: str) -> Tuple[Optional[str], str]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = "\n".join(txt.splitlines()[1:-1]).strip()
    try:
        obj = json.loads(txt)
        ans = str(obj.get("answer", "")).upper()
        if ans in ("YES", "NO"):
            return ans, str(obj.get("reason", ""))
    except Exception:
        pass
    m = re.search(r'"answer"\s*:\s*"(YES|NO)"', txt, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper(), txt[:200]
    m2 = re.search(r"\b(YES|NO)\b", txt, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).upper(), txt[:200]
    return None, txt[:200]


def call_judge_api(
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    cache_dir: Path,
    base_url: str = DEFAULT_BASE_URL,
    model_id: str = DEFAULT_MODEL_ID,
) -> Dict[str, Any]:
    """Cached OpenAI-compatible JSON judge call (temperature=0, deterministic retries)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_hash = hashlib.sha256(
        json.dumps([model_id, system_prompt, user_prompt], ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    cpath = cache_dir / f"{key_hash}.json"
    if cpath.exists():
        cached = json.loads(cpath.read_text(encoding="utf-8"))
        if cached.get("answer") in ("YES", "NO"):
            return cached

    payload = {
        "model": model_id,
        "temperature": 0,
        "reasoning_effort": "none",
        "max_completion_tokens": 1024,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "bridge-duplex-eval/1.0",
    }
    last_err = ""
    for attempt in range(5):
        req = urllib.request.Request(
            base_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                raw = body["choices"][0]["message"]["content"]
                ans, reason = parse_yes_no_json(raw)
                if ans in ("YES", "NO"):
                    out = {"answer": ans, "reason": reason, "model": body.get("model")}
                    tmp = cpath.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp, cpath)
                    return out
                last_err = f"unparsed:{raw[:120]}"
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:200]
            last_err = f"HTTP_{exc.code}:{err_body}"
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            break
        except Exception as exc:
            last_err = f"EXC:{exc}"
            time.sleep(min(20, 2 ** (attempt + 1)))
    return {"answer": None, "reason": last_err}


def run_calibration_controls(
    controls_path: Optional[Path],
    api_key: str,
    cache_dir: Path,
    base_url: str,
    model_id: str,
) -> bool:
    """Verify the judge passes 100% of pre-registered calibration controls before bulk scoring."""
    if controls_path is None or not controls_path.exists():
        print("[Calibration] No control JSON provided; skipping pre-run calibration gate.")
        return True
    controls = json.loads(controls_path.read_text(encoding="utf-8"))
    passed = 0
    for c in controls:
        res = call_judge_api(api_key, c["system"], c["prompt"], cache_dir, base_url=base_url, model_id=model_id)
        if res.get("answer") == c["expected"]:
            passed += 1
        else:
            print(f"  [CTRL FAIL] {c.get('id')}: expected={c['expected']} got={res.get('answer')}")
    print(f"[Calibration] {passed}/{len(controls)} controls passed.")
    return passed == len(controls)


def summarize_paired_rows(rows: List[Dict[str, Any]], phase: str, bridge_tag: str = "bridge") -> Dict[str, Any]:
    """Compute paired I, S|I, J, exact McNemar p-values, bootstrap 95% CIs, and 4-quadrant ledger."""
    by_key = {(r["action"], r["condition"], r["sample_id"], r["system"]): r for r in rows}
    pairs_by_action: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    quad_rows: List[Dict[str, Any]] = []

    sample_keys = sorted({(r["action"], r["condition"], r["sample_id"]) for r in rows})
    for act, cond, sid in sample_keys:
        b = by_key.get((act, cond, sid, "baseline"))
        r = by_key.get((act, cond, sid, bridge_tag)) or by_key.get((act, cond, sid, "rose_v4")) or by_key.get((act, cond, sid, "bridge_listen"))
        if not (b and r):
            continue
        if b.get("evaluation_status", "valid") != "valid" or r.get("evaluation_status", "valid") != "valid":
            continue
        if phase == "active_speaker" and not b.get("applicable_I", True):
            continue
        pairs_by_action[act].append((b, r))
        if phase == "active_speaker":
            if r.get("applicable_I", True):
                quad_rows.append({
                    "action": act,
                    "gate_triggered": bool(r.get("gate_triggered", r.get("trigger_unit") is not None)),
                    "base_I": int(b["I"]),
                    "bridge_I": int(r["I"]),
                    "base_J": int(b["J"]),
                    "bridge_J": int(r["J"]),
                })
        else:
            quad_rows.append({
                "action": act,
                "wake_triggered_in_window": bool(r.get("wake_triggered_in_window", False)),
                "base_I": int(b["I"]),
                "bridge_I": int(r["I"]),
                "base_J": int(b["J"]),
                "bridge_J": int(r["J"]),
            })

    summary: Dict[str, Any] = {"phase": phase, "by_action": {}}
    all_bI, all_rI, all_bJ, all_rJ = [], [], [], []
    for act, pairs in sorted(pairs_by_action.items()):
        bI = [int(b["I"]) for b, _ in pairs]
        rI = [int(r["I"]) for _, r in pairs]
        bJ = [int(b["J"]) for b, _ in pairs]
        rJ = [int(r["J"]) for _, r in pairs]
        all_bI.extend(bI); all_rI.extend(rI); all_bJ.extend(bJ); all_rJ.extend(rJ)
        summary["by_action"][act] = {
            "n": len(pairs),
            "I": paired_bootstrap_stats(bI, rI),
            "J": paired_bootstrap_stats(bJ, rJ),
        }

    summary["overall"] = {
        "n": len(all_bI),
        "I": paired_bootstrap_stats(all_bI, all_rI),
        "J": paired_bootstrap_stats(all_bJ, all_rJ),
    }
    summary["quadrant_ledger"] = (
        summarize_active_quadrants(quad_rows)
        if phase == "active_speaker"
        else summarize_user_quadrants(quad_rows)
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Score DuplexAct rollouts with GPT-5.4 and paired statistics.")
    ap.add_argument("--rows-json", type=Path, required=True, help="Input ASR-aligned rollout rows JSON.")
    ap.add_argument("--phase", choices=["active_speaker", "user_speaking"], required=True)
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--run-judge", action="store_true", help="Invoke GPT-5.4 API for rows with pending judge prompts.")
    ap.add_argument("--controls-json", type=Path, default=None, help="Optional 12-control calibration JSON.")
    ap.add_argument("--cache-dir", type=Path, default=Path("artifacts/judge_cache"))
    ap.add_argument("--model-id", default=os.environ.get("BRIDGE_JUDGE_MODEL", DEFAULT_MODEL_ID))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = json.loads(args.rows_json.read_text(encoding="utf-8"))

    if args.run_judge:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is required when --run-judge is set.")
        base_url = os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL).strip()
        if not run_calibration_controls(args.controls_json, api_key, args.cache_dir, base_url, args.model_id):
            raise RuntimeError("Judge failed pre-registered calibration controls; aborting evaluation.")

        pending = [r for r in rows if r.get("judge_prompt") and r.get("S") is None and int(r.get("I", 0)) == 1]
        print(f"[Judge] Scoring {len(pending)} conditional S|I requests with {args.model_id}...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    call_judge_api, api_key, r["judge_system"], r["judge_prompt"],
                    args.cache_dir, base_url, args.model_id,
                ): r
                for r in pending
            }
            for fut in concurrent.futures.as_completed(futs):
                row = futs[fut]
                ans = fut.result().get("answer")
                if ans in ("YES", "NO"):
                    row["S"] = 1 if ans == "YES" else 0
                    row["J"] = int(row["I"]) * int(row["S"])

    summary = summarize_paired_rows(rows, phase=args.phase)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Summary] Saved -> {args.out_summary}")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
