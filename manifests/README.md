# Exact DuplexAct 2-Fold Partition & Cue-Onset Manifests

This directory ships the exact, **audio-free** item ID lists, 2-fold out-of-fold splits, train/validation assignments, and per-item event timestamps used in our paper ([arXiv:2612.07578](https://arxiv.org/abs/2612.07578)). No audio files from DuplexAct or CANDOR are redistributed.

## 1. `active_speaker_2291.json` (`N = 2,291`)

| Field | Meaning |
| :--- | :--- |
| `key` / `action` / `condition` / `group` / `sample_id` | Canonical DuplexAct item identifiers |
| `partition` | `"A"` (`654` items, drawn strictly from 9 seen conditions) or `"B"` (`1,637` items, containing 100% of the 3 zero-shot unseen conditions: `correct_response_after_interruption`, `shift_topic_after_interruption`, `continue_but_shorten`) |
| `eval_fold` | Out-of-fold evaluation assignment: `0` = Partition B (`1,637`, evaluated by Fold-0 gate trained on Partition A); `1` = Partition A (`654`, evaluated by Fold-1 mirror gate trained on Partition B) |
| `parta_split` | `"train"` (`469`) / `"val"` (`185`) / `null` — strict Partition A split used to train and calibrate the Fold-0 gate |
| `parta_extract_status` | `"complete"` (`568`) / `"no_active_speech"` (`86`) / `null` — whether MiniCPM-o 4.5 produced active speech during dynamic Partition A extraction |
| `parta_dynamic_onset_s` | Dynamic cue onset second used during Partition A feature extraction (placed once MiniCPM-o 4.5 had spoken `≥ 2` one-second units and `≥ 8` words without ending its turn) |
| `fold1_gate_split` | `"train"` (`473`) / `"val"` (`182`) / `null` — matched subset sampled strictly from the 9 seen conditions inside Partition B to train and calibrate the Fold-1 mirror gate (0% overlap with Partition A and 0% overlap with the 3 unseen conditions) |
| `official_onset_s` | Exact per-item simulator cue onset (`t_user_int_start`) used in all closed-loop rollouts and Fold-1 feature extraction (non-null for all `2,291` items) |
| `lead_in_duration_s` / `seed` | Lead-in prompt audio duration and deterministic per-item RNG seed |

## 2. `user_speaking_2400.json` (`N = 2,400`)

| Field | Meaning |
| :--- | :--- |
| `partition` | `"A"` (`720` items, 60/condition) or `"B"` (`1,680` items, 140/condition) |
| `eval_fold` | `0` = Partition B (`1,680`, evaluated by Fold-0 gate); `1` = Partition A (`720`, evaluated by Fold-1 mirror gate) |
| `parta_split` / `fold1_gate_split` | Matched `504` train / `216` val splits per fold (the 3 unseen conditions `take_turn_with_delay`, `ignore_other_directed_speech_during_user_speech`, `intra_sentential` and the 2 `backchannel` conditions are excluded from gate weight training and channel normalization in both folds) |
| `user_dur_s`, `t_anchor_s`, `win_start_s`, `win_end_s`, `stream_end_s` | Event anchor and causal evaluation window boundaries (seconds) |
| `seed` | Deterministic per-item RNG seed |
