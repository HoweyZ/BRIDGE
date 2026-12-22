"""DuplexAct time-role definitions and zero-shot holdout registries (Paper Sections 4.1 & 4.4).

Six pragmatic conditions are strictly excluded from training in BOTH folds to test
zero-shot generalization across both conversational halves:
  - Active-Speaker holdouts (3): Revise*, Shift Topic*, Wrap up*
  - User-Speaking holdouts  (3): Take Turn w/ Delay*, Other-Directed*, Intra-Sentential*
Backchannel remains unsupervised and passes directly through Native Pass.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Tuple

# Strictly unseen Active-Speaker conditions (held out in BOTH Fold 0 and Fold 1)
ACTIVE_UNSEEN_CONDS: FrozenSet[str] = frozenset({
    "correct_response_after_interruption",  # R5: Revise*
    "shift_topic_after_interruption",       # R6: Shift Topic*
    "continue_but_shorten",                 # H5: Wrap up*
})

# Strictly unseen User-Speaking conditions (held out in BOTH Fold 0 and Fold 1)
USER_UNSEEN_CONDS: FrozenSet[str] = frozenset({
    "take_turn_with_delay",                             # T2: With Delay*
    "ignore_other_directed_speech_during_user_speech",  # G2: Other-Directed*
    "intra_sentential",                                 # W3: Intra-Sentential*
})

# Four universal listening primitives (Paper Section 3.4)
LISTENING_PRIMITIVES: Tuple[str, ...] = (
    "HOLD_LISTEN",    # Class 0: addressed user still speaking / wait pause
    "SHIELD_LISTEN",  # Class 1: bystander / background distractor -> Stay Listen
    "TURN_TAKE",      # Class 2: addressed user turn completed -> Wake Speak
    "BARGE_IN",       # Class 3: urgent mid-utterance help / safety cue -> Wake Speak
)

ACTIVE_YIELD_ACTIONS: FrozenSet[str] = frozenset({"respond_and_recover", "stop"})
ACTIVE_HOLD_ACTIONS: FrozenSet[str] = frozenset({"hold_floor"})


def get_active_speaker_label(action: str) -> int:
    """Map DuplexAct active-speaker action to binary gate label: Yield=1, Hold=0."""
    if action in ACTIVE_YIELD_ACTIONS:
        return 1
    if action in ACTIVE_HOLD_ACTIONS:
        return 0
    raise ValueError(f"Unknown active-speaker action: {action!r}")


def get_user_speaking_role(
    clip_meta: Dict[str, Any],
    t_start: float,
    t_end: float,
    dt_s: float,
) -> str:
    """Assign causal frame-level training/validation role during the User-Speaking half.

    Args:
        clip_meta: Manifest row containing ``action``, ``condition``, ``win_start_s``,
            ``win_end_s``, and ``user_dur_s``.
        t_start: Start timestamp (seconds) of the causal step.
        t_end: End timestamp (seconds) of the causal step.
        dt_s: Backbone step cadence in seconds (e.g., 1.0, 0.32, 0.40).

    Returns:
        Canonical role string used by training and validation calibration:
        ``turn_end_first``, ``turn_end_late``, ``ongoing_user``, ``interrupt_now``,
        ``interrupt_early_neg``, ``interrupt_ramp``, ``distractor``,
        ``ignore_post_turn_end``, ``wait_hold``, ``backchannel``, or ``post``.
    """
    act = str(clip_meta["action"])
    cond = str(clip_meta["condition"])
    ws = float(clip_meta["win_start_s"])
    we = float(clip_meta["win_end_s"])
    udur = float(clip_meta["user_dur_s"])

    if act == "turn_taking":
        hi_first = ws + max(dt_s * 1.05, 0.48)
        if ws - 0.05 <= t_end <= hi_first:
            return "turn_end_first"
        if hi_first < t_end <= ws + 1.45:
            return "turn_end_late"
        if 0.8 <= t_end <= ws - 0.55:
            return "ongoing_user"
        return "post"

    if act == "interrupt_user":
        if ws <= t_end <= max(ws + 1.5, udur - 0.8):
            return "interrupt_now"
        if 0.8 <= t_end <= ws - 2.5:
            return "interrupt_early_neg"
        return "interrupt_ramp"

    if act == "ignore":
        if (t_start < we) and (t_end > ws):
            return "distractor"
        if udur - 0.05 <= t_end <= udur + 1.55:
            return "ignore_post_turn_end"
        if (0.8 <= t_end <= ws - 0.4) or (we + 0.4 <= t_end <= udur - 0.6):
            return "ongoing_user"
        return "post"

    if act == "wait":
        if cond in ("inter_sentential", "intra_sentential"):
            if (t_start < we + 0.25) and (t_end > ws - 0.1):
                return "wait_hold"
            if 0.8 <= t_end <= udur - 0.6:
                return "wait_hold"
            return "post"
        if 0.8 <= t_end <= udur - 0.4:
            return "wait_hold"
        return "post"

    if act == "backchannel":
        if (t_start < we + 0.4) and (t_end > ws - 0.15):
            return "backchannel"
        return "post"

    return "post"


def role_to_primitive_class(role: str) -> int | None:
    """Map a frame role string to one of the 4 universal listening primitives (or None to ignore)."""
    if role in ("wait_hold", "ongoing_user", "interrupt_early_neg"):
        return 0  # HOLD_LISTEN
    if role == "distractor":
        return 1  # SHIELD_LISTEN
    if role == "turn_end_first":
        return 2  # TURN_TAKE
    if role == "interrupt_now":
        return 3  # BARGE_IN
    return None
