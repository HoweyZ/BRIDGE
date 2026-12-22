# BRIDGE: Known in Latent, Lost in Decoding

Official research codebase for:

> **Known in Latent, Lost in Decoding: The Representation–Execution Gap in Full-Duplex Speech**  
> Haoyu Zhang$^{1,2,3}$, Jiajun Deng$^{1}$, Zongxian Yang$^{2}$, Zinco J$^{5}$, Yifan Zhang$^{4*}$  
> $^1$Tencent · $^2$CityU, Hong Kong · $^3$SLAI · $^4$CityU, Dongguan · $^5$PKU  
> **Project Page & Interactive Audio Demos:** https://howeyz.github.io/bridge/

---

## Overview

Full-duplex spoken dialogue models already encode clean turn-taking boundaries inside their **frozen hidden states** (`0.911–0.995` Active-Speaker AUROC; `0.850–0.999` User-Speaking AUROC), yet native surface decoders project this awareness into opposite, phase-inverting execution failures across architectures (**Representation–Execution Gap**).

**BRIDGE** (**B**idirectional **R**eadout **I**nterface for **D**uplex **G**ated **E**xecution) closes this gap with **0% backbone weight updates** by mounting one lightweight causal readout per dialogue phase ($\le 0.03\%$ per member / $\le 0.13\%$ for the 5-seed ensemble; `0.026–0.393 ms` per step on CPU, `<0.1 ms` on GPU) onto each backbone's native $\textsc{Speak} \leftrightarrow \textsc{Listen}$ decoding boundary:

- **Active-Speaker Phase (`Algorithm 1`, `bridge/controllers.py`)**: 2-class speaking gate $f_{\mathrm{spk}}$ over $z_t = [h_t;\, h_t - h_{t-1}]$ paired with the deterministic **Three-Beat Yield Protocol** (Immediate Yield $\to$ Causal Silence Wait $\to$ Native LM Re-entry), **Stay-Speak Protection**, and **Native Pass**.
- **User-Speaking Phase (`Algorithm 2`, `bridge/controllers.py`)**: single 4-primitive listening gate $f_{\mathrm{lst}}$ over $\{\textsc{Hold}, \textsc{Shield}, \textsc{TurnTake}, \textsc{BargeIn}\}$ paired with **2s Shield Hysteresis**, **Speak-Lock Wake-Up**, and **Native Pass**.
- **Unified Validation Selection & Risk Calibration (`bridge/gates.py`, `bridge/calibration.py`)**: Occam's-razor selection over $\{\text{Linear}, \text{MLP}\}$ plus finite-sample clip-level peak-quantile threshold calibration $\tau_\alpha^{(c)} = Q_{1-\alpha}(\max_{t \in x} s_t^{(c)})$ on held-out validation negatives (with explicit `unseen_conditions` exclusion support).

### Headline Results Across Complete DuplexAct ($N = 4{,}691$, Strict 2-Fold Out-of-Fold, GPT-5.4 Judge)

| Backbone | Paradigm (Cadence) | Active-Speaker Highlights (`N=2,291`) | User-Speaking Highlights (`N=2,400`, Causal Protocol) |
| :--- | :--- | :--- | :--- |
| **MiniCPM-o 4.5** (8B) | Chunk-interleaved (`1.0s`) | Recover $J$: `35.8% -> 49.9%` (`+14.1 pp`), Stop Lag `-33%` | All $J$: `29.0% -> 34.0%`, Ignore $J$ `+21.5 pp`, Int. $\|\Delta t\|$ `-35%` |
| **Freeze-Omni** (7B) | Modular pipeline (`160ms`) | Hold Floor $J$: `33.3% -> 57.3%` (`+24.0 pp`), Recover $J$ `+6.3 pp` | All $J$: `9.2% -> 21.7%` (`2.36×`), Ignore $J$ `+45.8 pp`, TT $\|\Delta t\|$ `-82%` |
| **Moshi** (7B) | Dual-stream native (`80ms`) | Hold Floor $J$: `32.9% -> 58.5%` (`+25.6 pp`), Stop $J$ `+18.5 pp`, Lag `-27%` | All $J$: `10.4% -> 15.8%`, Ignore $J$ `+32.8 pp`, TT $\|\Delta t\|$ `-35%` |
| **Lychee-FD** (13B) | Hybrid decoupled ctrl (`400ms`) | Hold Floor $I$: `86.5% -> 92.2%` (`+5.7 pp`, Other-Dir. $J$ `+12.5 pp`) | **12/12 non-negative $I$ gains**, Interrupt $I$ `+13.2 pp`, Ignore $J$ `+10.5 pp` |

---

## Repository Structure

```text
BRIDGE/
├── README.md                              # Project documentation & Quick Start
├── LICENSE                                # MIT License
├── pyproject.toml                         # Editable package metadata (pip install -e .)
├── requirements.txt                       # Core Python dependencies
├── .gitignore                             # Excludes raw data, weights, audio, checkpoints, secrets
│
├── manifests/                             # Audio-free exact 2-fold DuplexAct partitions & cue onsets
│   ├── active_speaker_2291.json           # Partition A (654) / B (1,637), train/val splits & official_onset_s
│   └── user_speaking_2400.json            # Partition A (720) / B (1,680), train/val splits & event windows
│
├── configs/                               # Exact paper hyperparameters per paradigm
│   ├── protocol.yaml                      # 2-fold splits, 6 zero-shot holdouts, Whisper/GPT-5.4 settings
│   ├── minicpm_o45.yaml                   # MiniCPM-o 4.5 (1.0s chunks, d=4096, K=1)
│   ├── freeze_omni.yaml                   # Freeze-Omni (160ms modular Qwen2-7B, d=3584, K=3)
│   ├── moshi.yaml                         # Moshi (80ms dual-stream, Linear/MLP, K=2, PAD=3 nudge)
│   └── lychee_fd_13b.yaml                 # Lychee-FD 13B (400ms hybrid, h_all, K=2)
│
├── bridge/                                # Core architecture-agnostic library
│   ├── features.py                        # Eq. (1)-(2): TemporalDiffFeatureBuilder & CausalLogitSmoother
│   ├── roles.py                           # DuplexAct time-role labeling & 6 unseen holdout registries
│   ├── gates.py                           # 5-seed Linear/MLP ensembles + Occam's-razor model selection
│   ├── calibration.py                     # Eq. (3)-(4): Peak-quantile risk calibration & polarity-verified AUROC
│   ├── controllers.py                     # Algorithm 1 (ActiveSpeakerController) & Algorithm 2 (UserSpeakingController)
│   ├── metrics.py                         # Exact paired McNemar, bootstrap CIs, causal Interrupt-User scorer, 4-quadrant ledgers
│   └── adapters/                          # Architecture-native Speak <-> Listen mounting (§3.5)
│       ├── base.py                        # DuplexAdapter interface + SyntheticDuplexAdapter (CPU demo/tests)
│       ├── minicpm.py                     # MiniCPM-o 4.5 decoder hook (<|speak|>/<|listen|>, tts_bos->turn_eos)
│       ├── freeze_omni.py                 # Freeze-Omni causal shadow listening & symmetric replacement gating
│       ├── moshi.py                       # Moshi on_text_logits_hook bidirectional PAD=3 control
│       └── lychee_fd.py                   # Lychee-FD 13B abstract control-boundary hook (<|sl|>/<|ks|>, <|ss|>/<|kl|>) for proprietary runtime
│
├── scripts/                               # End-to-end reproducible CLI pipeline
│   ├── quickstart_demo.py                 # Zero-GPU 5-second CPU end-to-end simulation & verification
│   ├── 01_build_manifests.py              # Build strict 2-fold DuplexAct manifests (2,291 + 2,400)
│   ├── 02_train_calibrate_gate.py         # Train & calibrate Active-Speaker / User-Speaking gates
│   ├── 03_run_closed_loop.py              # Paired Base vs. +BRIDGE out-of-fold rollout runner (multi-GPU shardable)
│   └── 04_evaluate_duplexact.py           # GPT-5.4 calibration gate + S|I judging, McNemar & 4-quadrant ledger
│
├── visualization/                         # Audited publication figure scripts (Figs 1-14 & 80 Appendix cases)
│   ├── README.md                          # Figure-to-script index & usage
│   ├── plot_gap_active_speaker.py         # Figure 2
│   ├── plot_gap_user_speaking.py          # Figure 8
│   ├── plot_12cond_active_speaker.py      # Figures 4, 5, 6, 7
│   ├── plot_12cond_user_speaking.py       # Figures 9-12
│   ├── plot_quadrant_active_speaker.py    # Figure 14
│   ├── plot_quadrant_user_speaking.py     # Figure 13
│   ├── plot_case_studies_active.py        # Appendix Active-Speaker 40 case studies
│   └── plot_case_studies_user.py          # Appendix User-Speaking 40 case studies
│
└── tests/                                 # Fast CPU unit tests (pytest)
    ├── test_core_gates_and_calibration.py
    └── test_controllers_and_metrics.py
```

---

## Quick Start (Zero-GPU CPU Verification in <5 Seconds)

```bash
# 1. Create environment and install BRIDGE in editable mode
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the automated unit test suite (Algorithms 1 & 2, Eqs. 1-4, SHIELD polarity, McNemar)
pytest -v

# 3. Run the end-to-end synthetic closed-loop demo (no GPU, weights, or dataset required)
python scripts/quickstart_demo.py
```

---

## Full DuplexAct Reproduction Pipeline

> **External prerequisites (not included in this repository):**
> 1. **Dataset**: Download the official **DuplexAct** benchmark (`4,691` dialogues) to `/path/to/DuplexAct`.
> 2. **Frozen Backbones**: Download official weights for the open-weight models (`MiniCPM-o-4.5`, `Freeze-Omni` + `Qwen2-7B-Instruct`, `kyutai/moshiko-pytorch-bf16`) and install each backbone's official runtime repository (`minicpm.py`, `freeze_omni.py`, and `moshi.py` ship full runnable adapters; `lychee_fd.py` provides an abstract control-boundary adapter interface for the proprietary `Lychee-FD-13B` runtime).
> 3. **Evaluation**: Install `openai-whisper` (`whisper-large-v3`) and export `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) for GPT-5.4 judging.

### Step 1 — Exact 2-Fold Out-of-Fold Manifests

Exact audio-free item ID lists, train/validation splits, and per-item cue onsets / event windows used in the paper are provided directly in `manifests/active_speaker_2291.json` and `manifests/user_speaking_2400.json`. To rebuild manifests from a local DuplexAct checkout:

```bash
python scripts/01_build_manifests.py \
  --duplexact-root /path/to/DuplexAct \
  --phase both \
  --out-dir artifacts/manifests
```

### Step 2 — Extract Frozen Hidden Trajectories & Train/Calibrate Gates

After extracting causal hidden states (`.npz` per dialogue via `adapter.extract_hidden_stream()`), run unified `{Linear, MLP}` validation selection and finite-sample risk calibration:

```bash
# Example: MiniCPM-o 4.5 User-Speaking Fold 0 (trains on Partition A, strictly excluding 3 unseen holdouts)
python scripts/02_train_calibrate_gate.py \
  --config configs/minicpm_o45.yaml \
  --phase user_speaking \
  --manifest artifacts/manifests/user_speaking_manifest.json \
  --hidden-dir artifacts/hidden/minicpm_user_speaking \
  --fold 0 \
  --out-dir artifacts/gates/minicpm_user_speaking
```

### Step 3 — Run Paired `Base` vs. `+BRIDGE` Closed-Loop Rollouts (Multi-GPU Shardable)

```bash
# Shard across 4 GPUs (launch --shard-id 0..3 with CUDA_VISIBLE_DEVICES=0..3)
CUDA_VISIBLE_DEVICES=0 python scripts/03_run_closed_loop.py \
  --config configs/minicpm_o45.yaml \
  --phase active_speaker \
  --model-dir /path/to/MiniCPM-o-4.5 \
  --manifest artifacts/manifests/active_speaker_manifest.json \
  --gate-ckpt artifacts/gates/minicpm_active/fold0_active_gate.pt \
  --fold 0 --shard-id 0 --num-shards 4 \
  --out-dir artifacts/rollouts/minicpm_active
```

### Step 4 — Score with GPT-5.4 (12-Control Calibration Gate) & Compute Statistics

```bash
export OPENAI_API_KEY="your-openai-api-key"

python scripts/04_evaluate_duplexact.py \
  --rows-json artifacts/asr/minicpm_active_rows.json \
  --phase active_speaker \
  --run-judge \
  --out-summary artifacts/results/minicpm_active_summary.json
```

### Step 5 — Reproduce Publication Figures

See [`visualization/README.md`](visualization/README.md) for the complete figure-to-script table:

```bash
export BRIDGE_DATA_DIR=artifacts/results
export BRIDGE_FIG_DIR=artifacts/figures
python visualization/plot_gap_active_speaker.py
python visualization/plot_gap_user_speaking.py
python visualization/plot_quadrant_active_speaker.py
python visualization/plot_quadrant_user_speaking.py
```

---

## Exact Paper Hyperparameters Summary

| Backbone | Step $\Delta t$ | Hidden Stream ($d$) | Active Gate ($f_{\mathrm{spk}}$) | $K_{\mathrm{spk}}$ | $\alpha_{\mathrm{spk}}$ | Listen Gate ($f_{\mathrm{lst}}$) | $\alpha_{\mathrm{lst}}$ | Beat-2 Silence Floor | Shield Hysteresis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiniCPM-o 4.5** | `1.0s` | `h` (`4096`) | 5-seed MLP-256 | `1` | `1.5%` | 5-seed MLP-64 (4-way) | `3.0%` | `RMS < 0.012` ($\ge 1$–$2$ chunks) | `2.0s` |
| **Freeze-Omni** | `0.32s` (`2×160ms`) | `h` (`3584`) | 5-seed MLP-64 | `3` | `3.5%` | 5-seed MLP-64 (4-way) | `3.0%` | `RMS < 0.012` (`3` chunks = `480ms`) | `2.0s` |
| **Moshi** | `0.40s` (`5×80ms`) | `h` (`4096`) | **5-seed Linear** | `2` | `1.5%` | 5-seed MLP-64 (4-way) | `3.0%` | `RMS < 0.012` (`6` frames = `480ms`) | `2.0s` |
| **Lychee-FD (13B)** | `0.40s` | `h_all` (`15360`) | 5-seed MLP-64 | `2` | `3.5%` | 5-seed MLP-64 (4-way) | `3.0%` | `RMS < 0.012` (`2` chunks = `800ms`) | `2.0s` |

---

## Citation

```bibtex
@article{zhang2026bridge,
  title   = {Known in Latent, Lost in Decoding: The Representation--Execution Gap in Full-Duplex Speech},
  author  = {Zhang, Haoyu and Deng, Jiajun and Yang, Zongxian and J, Zinco and Zhang, Yifan},
  year    = {2026}
}
```
