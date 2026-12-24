<div align="center">

# BRIDGE: Known in Latent, Lost in Decoding

### The Representation–Execution Gap in Full-Duplex Speech

<p>
  <strong>Haoyu Zhang</strong><sup>1,2,3</sup> &nbsp;&middot;&nbsp;
  <strong>Jiajun Deng</strong><sup>1</sup> &nbsp;&middot;&nbsp;
  <strong>Zongxian Yang</strong><sup>2</sup> &nbsp;&middot;&nbsp;
  <strong>Yulong Chen</strong><sup>2</sup> &nbsp;&middot;&nbsp;
  <strong>Zinco J</strong><sup>5</sup> &nbsp;&middot;&nbsp;
  <strong>Yifan Zhang</strong><sup>4*</sup>
</p>

<p>
  <sup>1</sup>Tencent &nbsp;&middot;&nbsp;
  <sup>2</sup>City University of Hong Kong &nbsp;&middot;&nbsp;
  <sup>3</sup>SLAI &nbsp;&middot;&nbsp;
  <sup>4</sup>City University of Hong Kong (Dongguan) &nbsp;&middot;&nbsp;
  <sup>5</sup>Peking University
  <br />
  <sub><sup>*</sup>Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.07578">
    <img src="https://img.shields.io/badge/arXiv-2612.07578-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv 2612.07578" />
  </a>
  <a href="https://howeyz.github.io/bridge/">
    <img src="https://img.shields.io/badge/Project%20Page-Audio%20Demos-2563EB?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page" />
  </a>
  <a href="https://github.com/HoweyZ/BRIDGE/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.1+" />
</p>

<p>
  <a href="#key-findings">Key Findings</a> &nbsp;&bull;&nbsp;
  <a href="#method">Method</a> &nbsp;&bull;&nbsp;
  <a href="#results">Results</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#structure">Structure</a> &nbsp;&bull;&nbsp;
  <a href="#reproduction">Reproduction</a> &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

<br />

<img src="assets/teaser_results.png" width="96%" alt="BRIDGE cross-architecture headline results on DuplexAct (N = 4,691)" />

<p>
  <em>
    <strong>BRIDGE closes the Representation–Execution Gap across all four full-duplex paradigms with 0% backbone weight updates</strong> — evaluated on the complete DuplexAct suite (<strong>4,691 dialogues</strong>, strict 2-fold out-of-fold, GPT-5.4 judge).
    Listen to interactive dual-track audio comparisons on our <a href="https://howeyz.github.io/bridge/">Project Page</a>.
  </em>
</p>

</div>

---

## 🔥 Highlights

> [!IMPORTANT]
> **Core Finding — The Representation–Execution Gap:** Across four distinct full-duplex speech paradigms (**MiniCPM-o 4.5**, **Freeze-Omni**, **Moshi**, and **13B Lychee-FD**), frozen hidden states *already* linearly/low-dimensionally separate genuine turn transitions from distractions (**0.911–0.995** Active-Speaker AUROC; **0.850–0.999** User-Speaking AUROC), yet native surface decoders project this awareness into opposite, phase-inverting execution failures.

- **Zero Backbone Fine-Tuning (`0%` weight updates):** Preserves the pretrained speech LLM completely intact while adding **≤ 0.03%** parameters per gate member (**≤ 0.13%** for a 5-seed ensemble).
- **Sub-Millisecond Streaming Overhead:** Causal readouts execute in **0.026–0.393 ms/step on CPU** (**< 0.1 ms on GPU**), running comfortably inside 80 ms–1 s streaming budgets.
- **Bidirectional Closed-Loop Control:** One lightweight causal gate per conversational phase (**Speaking Gate** + **Listening Gate**), mapped strictly onto each backbone's native **Speak ↔ Listen** boundary — neutral frames pass through **bit-exact untouched**.
- **Strong Zero-Shot Generalization:** Transfers zero-shot across **6 strictly unseen pragmatic conditions** excluded from gate weight training and channel normalization.
- **Full Reproducibility Included:** Ships the modular `bridge` library, exact audio-free **2-fold partition & cue-onset manifests** (`2,291` Active-Speaker + `2,400` User-Speaking items), unit tests, and publication plotting scripts.

---

<a id="key-findings"></a>

## 🔍 The Representation–Execution Gap

Probing frozen hidden states reveals that turn-taking failure in full-duplex speech models is primarily a **decoding-boundary bottleneck**, not a representation deficit:

<div align="center">
  <img src="assets/gap_active_speaker.png" width="96%" alt="Active-Speaker Representation-Execution Gap across four paradigms" />
  <p><em><strong>Active-Speaker Phase (Model Speaking):</strong> Frozen latent readouts cleanly separate genuine interruptions (blue) from hold-floor distractors (pink) across all four paradigms, whereas native surface speech probabilities either under-yield (MiniCPM-o 4.5) or collapse on distractors (Freeze-Omni, Moshi).</em></p>
</div>

<details>
<summary><strong>View User-Speaking Phase Gap Anatomy (Click to expand)</strong></summary>
<br />
<div align="center">
  <img src="assets/gap_user_speaking.png" width="96%" alt="User-Speaking Representation-Execution Gap across four paradigms" />
  <p><em><strong>User-Speaking Phase (Model Listening):</strong> Frozen hidden trajectories cleanly distinguish bystander distractors from addressed user turn-ends, while native decoding heads trigger false takeovers on background/other-directed speech.</em></p>
</div>
</details>

---

<a id="method"></a>

## 🧩 BRIDGE Framework

**BRIDGE** (**B**idirectional **R**eadout **I**nterface for **D**uplex **G**ated **E**xecution) mounts two calibrated causal readouts directly onto each frozen backbone's native **Speak ↔ Listen** interface:

<div align="center">
  <img src="assets/bridge_framework.png" width="96%" alt="BRIDGE unified bidirectional architecture and native decoder actions" />
</div>

| Component | Module | Input & Objective | Closed-Loop Execution Policy |
| :--- | :--- | :--- | :--- |
| **Shared Feature & Calibration** | `bridge/features.py`<br>`bridge/calibration.py` | Causal temporal-difference state `z_t = [h_t; h_t − h_{t−1}]`, train-split z-scoring, Occam's-razor `{Linear, MLP}` selection & peak-quantile risk cutoff `τ_c = Q_{1−α}(max_t s_t^(c))` | Calibrated strictly on held-out validation negatives (`unseen_conditions` explicitly supported for exclusion) |
| **Speaking Gate (`f_spk`)** | `bridge/controllers.py`<br>`ActiveSpeakerController` | 2-class yield margin `s_t` during assistant speech (Algorithm 1) | **Three-Beat Yield Protocol** (Immediate Yield → Causal Silence Wait at `RMS < 0.012` → Native LM Re-entry), **Stay-Speak Protection**, and **Native Pass** |
| **Listening Gate (`f_lst`)** | `bridge/controllers.py`<br>`UserSpeakingController` | Single 4-primitive readout over `{Hold, Shield, TurnTake, BargeIn}` during user speech (Algorithm 2) | **2.0 s Shield Hysteresis** against distractors/pauses, **Speak-Lock Wake-Up** on turn-ends & urgent cues, and **Native Pass** |
| **Native Boundary Adapters** | `bridge/adapters/` | Architecture-native hooks (`minicpm.py`, `freeze_omni.py`, `moshi.py`, `lychee_fd.py`) | Maps gate actions to each model's native control tokens/states (<code>&lt;&#124;speak&#124;&gt;</code> / <code>&lt;&#124;listen&#124;&gt;</code>, `cl` / `ss`, text `PAD`, <code>&lt;&#124;sl&#124;&gt;</code> / <code>&lt;&#124;ss&#124;&gt;</code>) |

---

<a id="results"></a>

## 📊 Headline Results

Evaluated across the complete **DuplexAct** benchmark (**N = 4,691** paired dialogues: `2,291` Active-Speaker + `2,400` User-Speaking, strict 2-fold out-of-fold evaluation, GPT-5.4 calibrated judge):

| Backbone | Paradigm (Step `Δt`) | Active-Speaker Highlights (`N = 2,291`) | User-Speaking Highlights (`N = 2,400`, Causal Protocol) |
| :--- | :--- | :--- | :--- |
| **MiniCPM-o 4.5** (8B) | Chunk-interleaved (`1.0 s`) | Recover `J`: `35.8% →` **49.9%** (`+14.1 pp`) · Stop Lag **−33%** | All `J`: `29.0% →` **34.0%** · Ignore `J` **+21.5 pp** · Int. <code>&#124;Δt&#124;</code> **−35%** |
| **Freeze-Omni** (7B) | Modular pipeline (`160 ms`) | Hold Floor `J`: `33.3% →` **57.3%** (`+24.0 pp`) · Recover `J` **+6.3 pp** | All `J`: `9.2% →` **21.7%** (**2.36×**) · Ignore `J` **+45.8 pp** · TT <code>&#124;Δt&#124;</code> **−82%** |
| **Moshi** (7B) | Dual-stream native (`80 ms`) | Hold Floor `J`: `32.9% →` **58.5%** (`+25.6 pp`) · Stop `J` **+18.5 pp** · Lag **−27%** | All `J`: `10.4% →` **15.8%** · Ignore `J` **+32.8 pp** · TT <code>&#124;Δt&#124;</code> **−35%** |
| **Lychee-FD** (13B) | Hybrid decoupled (`400 ms`) | Hold Floor `I`: `86.5% →` **92.2%** (`+5.7 pp`) · Other-Dir. `J` **+12.5 pp** | **12/12 non-negative `I` gains** · Interrupt `I` **+13.2 pp** · Ignore `J` **+10.5 pp** |

<details>
<summary><strong>Exact Paper Hyperparameters Across All Four Paradigms (Click to expand)</strong></summary>
<br />

| Backbone | Step `Δt` | Hidden Stream (`d`) | Active Gate (`f_spk`) | `K_spk` | `α_spk` | Listen Gate (`f_lst`) | `α_lst` | Beat-2 Silence Floor | Shield Hysteresis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiniCPM-o 4.5** | `1.0 s` | `h` (`4096`) | 5-seed MLP-256 | `1` | `1.5%` | 5-seed MLP-64 (4-way) | `3.0%` | `RMS < 0.012` (≥ 1–2 chunks) | `2.0 s` |
| **Freeze-Omni** | `0.32 s` (`2×160 ms`) | `h` (`3584`) | 5-seed MLP-64 | `3` | `3.5%` | 5-seed MLP-64 (4-way) | `3.0%` | `RMS < 0.012` (`3` chunks = `480 ms`) | `2.0 s` |
| **Moshi** | `0.40 s` (`5×80 ms`) | `h` (`4096`) | **5-seed Linear** | `2` | `1.5%` | 5-seed MLP-64 (4-way) | `3.0%` | `RMS < 0.012` (`6` frames = `480 ms`) | `2.0 s` |
| **Lychee-FD (13B)** | `0.40 s` | `h_all` (`15360`) | 5-seed MLP-64 | `2` | `3.5%` | 5-seed MLP-64 (4-way) | `3.0%` | `RMS < 0.012` (`2` chunks = `800 ms`) | `2.0 s` |

</details>

---

<a id="quick-start"></a>

## ⚡ Quick Start (Zero-GPU)

Verify the entire BRIDGE pipeline (feature builder, 5-seed gate training, peak-quantile calibration, Algorithms 1 & 2, four-quadrant ledger, and exact McNemar testing) on CPU in **under 5 seconds** — no GPU, model weights, or external dataset required:

```bash
# 1. Clone and install BRIDGE in editable mode
git clone https://github.com/HoweyZ/BRIDGE.git
cd BRIDGE
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the automated unit test suite (11/11 tests)
pytest -v

# 3. Run the end-to-end synthetic closed-loop simulation
python scripts/quickstart_demo.py
```

---

<a id="structure"></a>

## 📁 Repository Structure

```text
BRIDGE/
├── README.md                              # Overview, visual gallery, quick start & reproduction guide
├── LICENSE                                # MIT License
├── pyproject.toml                         # Editable package metadata (pip install -e .)
├── requirements.txt                       # Core Python dependencies
├── assets/                                # High-resolution paper figures embedded in this README
│   ├── teaser_results.png                 # 6-panel cross-architecture headline results (N = 4,691)
│   ├── bridge_framework.png               # Unified BRIDGE bidirectional control loop
│   ├── gap_active_speaker.png             # Model-speaking Representation–Execution Gap anatomy
│   └── gap_user_speaking.png              # User-speaking Representation–Execution Gap anatomy
│
├── manifests/                             # Exact audio-free 2-fold DuplexAct partitions & cue onsets
│   ├── README.md                          # Field-by-field manifest schema & onset conventions
│   ├── active_speaker_2291.json           # Partition A (654) / B (1,637), train/val splits & official_onset_s
│   └── user_speaking_2400.json            # Partition A (720) / B (1,680), train/val splits & event windows
│
├── configs/                               # Exact paper hyperparameters per paradigm
│   ├── protocol.yaml                      # 2-fold splits, 6 zero-shot holdouts, Whisper & GPT-5.4 settings
│   ├── minicpm_o45.yaml                   # MiniCPM-o 4.5 (1.0 s chunks, d = 4096, K = 1)
│   ├── freeze_omni.yaml                   # Freeze-Omni (160 ms modular Qwen2-7B, d = 3584, K = 3)
│   ├── moshi.yaml                         # Moshi (80 ms dual-stream, Linear/MLP, K = 2, PAD = 3)
│   └── lychee_fd_13b.yaml                 # Lychee-FD 13B (400 ms hybrid, h_all, K = 2)
│
├── bridge/                                # Core architecture-agnostic Python library
│   ├── features.py                        # TemporalDiffFeatureBuilder & CausalLogitSmoother
│   ├── roles.py                           # DuplexAct time-role labeling & 6 unseen holdout registries
│   ├── gates.py                           # 5-seed Linear/MLP ensembles + Occam's-razor model selection
│   ├── calibration.py                     # Peak-quantile risk calibration & polarity-verified AUROC
│   ├── controllers.py                     # ActiveSpeakerController (Alg. 1) & UserSpeakingController (Alg. 2)
│   ├── metrics.py                         # Exact paired McNemar, bootstrap CIs, causal Interrupt-User & ledgers
│   └── adapters/                          # Architecture-native Speak <-> Listen boundary mounting
│       ├── base.py                        # DuplexAdapter interface + SyntheticDuplexAdapter
│       ├── minicpm.py                     # MiniCPM-o 4.5 decoder hook (<|speak|>/<|listen|>, tts_bos -> turn_eos)
│       ├── freeze_omni.py                 # Freeze-Omni causal shadow listening & symmetric replacement gating
│       ├── moshi.py                       # Moshi on_text_logits_hook bidirectional PAD=3 control
│       └── lychee_fd.py                   # Lychee-FD 13B abstract control-boundary interface (<|sl|>/<|ss|>)
│
├── scripts/                               # Reproducible end-to-end CLI pipeline
│   ├── quickstart_demo.py                 # Zero-GPU 5-second CPU end-to-end simulation
│   ├── 01_build_manifests.py              # Rebuild strict 2-fold DuplexAct manifests
│   ├── 02_train_calibrate_gate.py         # Train & calibrate Active-Speaker / User-Speaking gates
│   ├── 03_run_closed_loop.py              # Paired Base vs. +BRIDGE out-of-fold rollout runner
│   └── 04_evaluate_duplexact.py           # GPT-5.4 calibration gate + S|I judging, McNemar & 4-quadrant ledger
│
├── visualization/                         # Publication figure scripts (Figs 1–13 & 80 Appendix cases)
│   ├── README.md                          # Figure-to-script index & usage
│   └── plot_*.py                          # Gap, 12-condition dumbbell, quadrant & dual-track case studies
│
└── tests/                                 # Fast CPU unit tests (pytest)
    ├── test_core_gates_and_calibration.py
    └── test_controllers_and_metrics.py
```

---

<a id="reproduction"></a>

## 🧪 Full DuplexAct Reproduction

> [!TIP]
> **External prerequisites (not redistributed in this repository):**
> 1. **Dataset:** Obtain the official **DuplexAct** benchmark (`4,691` dialogues) and restore gated CANDOR items using the official DuplexAct script.
> 2. **Frozen Backbones:** Download official open-weight checkpoints (`MiniCPM-o-4.5`, `Freeze-Omni` + `Qwen2-7B-Instruct`, `kyutai/moshiko-pytorch-bf16`) and their official runtimes. (`minicpm.py`, `freeze_omni.py`, and `moshi.py` provide full runnable adapters; `lychee_fd.py` provides an abstract control-boundary interface for the proprietary `Lychee-FD-13B` runtime.)
> 3. **Evaluation:** Install `openai-whisper` (`whisper-large-v3`) and export `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) for GPT-5.4 judging.

### Step 1 — Use Exact Paper Manifests (or Rebuild Locally)

Exact audio-free item ID lists, train/validation splits, and per-item simulator cue onsets / event windows used in the paper are shipped directly in [`manifests/active_speaker_2291.json`](manifests/active_speaker_2291.json) and [`manifests/user_speaking_2400.json`](manifests/user_speaking_2400.json) (see [`manifests/README.md`](manifests/README.md) for field definitions). To rebuild from a local DuplexAct checkout:

```bash
python scripts/01_build_manifests.py \
  --duplexact-root /path/to/DuplexAct \
  --phase both \
  --out-dir artifacts/manifests
```

### Step 2 — Extract Frozen Hidden Trajectories & Train/Calibrate Gates

After extracting causal hidden streams (`.npz` per dialogue via `adapter.extract_hidden_stream()`), run unified `{Linear, MLP}` validation selection and finite-sample risk calibration:

```bash
python scripts/02_train_calibrate_gate.py \
  --config configs/minicpm_o45.yaml \
  --phase user_speaking \
  --manifest manifests/user_speaking_2400.json \
  --hidden-dir artifacts/hidden/minicpm_user_speaking \
  --fold 0 \
  --out-dir artifacts/gates/minicpm_user_speaking
```

### Step 3 — Run Paired `Base` vs. `+BRIDGE` Closed-Loop Rollouts

```bash
# Multi-GPU shardable (launch --shard-id 0..3 with CUDA_VISIBLE_DEVICES=0..3)
CUDA_VISIBLE_DEVICES=0 python scripts/03_run_closed_loop.py \
  --config configs/minicpm_o45.yaml \
  --phase active_speaker \
  --model-dir /path/to/MiniCPM-o-4.5 \
  --manifest manifests/active_speaker_2291.json \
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

See [`visualization/README.md`](visualization/README.md) for the complete figure-to-script index:

```bash
export BRIDGE_DATA_DIR=artifacts/results
export BRIDGE_FIG_DIR=artifacts/figures
python visualization/plot_gap_active_speaker.py
python visualization/plot_gap_user_speaking.py
python visualization/plot_quadrant_active_speaker.py
python visualization/plot_quadrant_user_speaking.py
```

---


## Star History

<a href="https://www.star-history.com/?repos=howeyz%2Fbridge&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=howeyz/bridge&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=howeyz/bridge&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=howeyz/bridge&type=date&legend=top-left" />
 </picture>
</a>



<a id="citation"></a>

## 📝 Citation

If you find **BRIDGE** or our Representation–Execution Gap analysis useful in your research, please cite our paper:

```bibtex
@misc{zhang2026knownlatentlostdecoding,
  title         = {Known in Latent, Lost in Decoding: The Representation--Execution Gap in Full-Duplex Speech},
  author        = {Haoyu Zhang and Jiajun Deng and Zongxian Yang and Yulong Chen and Zinco J and Yifan Zhang},
  year          = {2026},
  eprint        = {2612.07578},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.07578}
}
```

## 📄 License

This project is released under the [MIT License](LICENSE).
