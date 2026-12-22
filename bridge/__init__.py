"""BRIDGE: Bidirectional Readout Interface for Duplex Gated Execution.

Zero-weight-update, closed-loop turn-taking control for frozen full-duplex
spoken dialogue backbones across both conversational halves:
  - Active-Speaker Phase (Algorithm 1): 2-class speaking gate + Three-Beat Yield
    Protocol + Stay-Speak Protection + Native Pass.
  - User-Speaking Phase (Algorithm 2): 4-primitive listening gate
    {HOLD, SHIELD, TURN_TAKE, BARGE_IN} + 2s Shield Hysteresis + Speak-Lock
    Wake-Up + Native Pass.
"""

from bridge.calibration import (
    calibrate_binary_gate,
    calibrate_four_way_gate,
    logits_to_listen_margins,
    peak_quantile_threshold,
)
from bridge.controllers import (
    ActiveSpeakerConfig,
    ActiveSpeakerController,
    ActiveSpeakerStepResult,
    UserSpeakingConfig,
    UserSpeakingController,
    UserSpeakingStepResult,
)
from bridge.features import (
    CausalLogitSmoother,
    TemporalDiffFeatureBuilder,
    compute_rms,
)
from bridge.gates import (
    ActiveSpeakerGateEnsemble,
    ListeningGateEnsemble,
    select_and_train_active_gate,
    train_four_way_listening_gate,
)
from bridge.metrics import (
    exact_mcnemar_p,
    paired_bootstrap_stats,
    score_interrupt_user_causal,
    summarize_active_quadrants,
    summarize_user_quadrants,
)
from bridge.roles import (
    ACTIVE_UNSEEN_CONDS,
    LISTENING_PRIMITIVES,
    USER_UNSEEN_CONDS,
    get_user_speaking_role,
)

__version__ = "1.0.0"

__all__ = [
    "ACTIVE_UNSEEN_CONDS",
    "ActiveSpeakerConfig",
    "ActiveSpeakerController",
    "ActiveSpeakerGateEnsemble",
    "ActiveSpeakerStepResult",
    "CausalLogitSmoother",
    "LISTENING_PRIMITIVES",
    "ListeningGateEnsemble",
    "TemporalDiffFeatureBuilder",
    "USER_UNSEEN_CONDS",
    "UserSpeakingConfig",
    "UserSpeakingController",
    "UserSpeakingStepResult",
    "calibrate_binary_gate",
    "calibrate_four_way_gate",
    "compute_rms",
    "exact_mcnemar_p",
    "get_user_speaking_role",
    "logits_to_listen_margins",
    "paired_bootstrap_stats",
    "peak_quantile_threshold",
    "score_interrupt_user_causal",
    "select_and_train_active_gate",
    "summarize_active_quadrants",
    "summarize_user_quadrants",
    "train_four_way_listening_gate",
]
