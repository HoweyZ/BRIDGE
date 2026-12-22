# Publication Figure Reproduction Guide

All plotting scripts in this directory read evaluated JSON payloads from
`BRIDGE_DATA_DIR` (default: `artifacts/data`) and write vector PDFs / PNGs to
`BRIDGE_FIG_DIR` (default: `artifacts/figures`).

| Paper Figure(s) | Script | Description |
| :--- | :--- | :--- |
| **Figure 2** | `plot_gap_active_speaker.py` | 2×4 Active-Speaker Representation–Execution Gap anatomy (unified `sigmoid(0.5 * s_t)` across all 4 paradigms) |
| **Figures 1, 4, 5, 6** | `plot_12cond_active_speaker.py` | 12-condition Active-Speaker dumbbell & Stop Lag plots for MiniCPM-o 4.5, Freeze-Omni, Moshi, and Lychee-FD (13B) |
| **Figure 7** | `plot_gap_user_speaking.py` | 2×4 User-Speaking Representation–Execution Gap anatomy (unified `T = 5.0` temperature across all 4 paradigms) |
| **Figures 8–11** | `plot_12cond_user_speaking.py` | 12-condition User-Speaking dumbbell & Absolute Entry Error <code>&#124;Δt&#124;</code> plots across all 4 paradigms |
| **Figure 12** | `plot_quadrant_user_speaking.py` | 2×4 User-Speaking closed-loop four-quadrant scatter (100% coverage of all 2,400 dialogues) |
| **Figure 13** | `plot_quadrant_active_speaker.py` | 2×4 Active-Speaker closed-loop four-quadrant scatter (100% paired coverage: 1,490 / 1,931 / 869 / 1,310) |
| **Appendix Figs (40 Active Cases)** | `plot_case_studies_active.py` | Dual-track 50ms RMS waveform + Whisper transcript timelines for 40 Active-Speaker paired dialogues |
| **Appendix Figs (40 User Cases)** | `plot_case_studies_user.py` | Dual-track 50ms RMS waveform + Whisper transcript timelines for 40 User-Speaking paired dialogues |

## Usage

```bash
export BRIDGE_DATA_DIR=/path/to/evaluated_json_dir
export BRIDGE_FIG_DIR=artifacts/figures
python visualization/plot_gap_active_speaker.py
python visualization/plot_gap_user_speaking.py
python visualization/plot_quadrant_active_speaker.py
python visualization/plot_quadrant_user_speaking.py
```
