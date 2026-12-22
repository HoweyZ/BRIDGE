"""Architecture-native boundary adapters across all four full-duplex paradigms (§3.5)."""

from bridge.adapters.base import DuplexAdapter, SyntheticDuplexAdapter
from bridge.adapters.freeze_omni import FreezeOmniAdapter
from bridge.adapters.lychee_fd import LycheeFDAdapter
from bridge.adapters.minicpm import MiniCPMAdapter
from bridge.adapters.moshi import MoshiAdapter

ADAPTER_REGISTRY = {
    "minicpm": MiniCPMAdapter,
    "freeze_omni": FreezeOmniAdapter,
    "moshi": MoshiAdapter,
    "lychee_fd": LycheeFDAdapter,
    "synthetic": SyntheticDuplexAdapter,
}

__all__ = [
    "ADAPTER_REGISTRY",
    "DuplexAdapter",
    "FreezeOmniAdapter",
    "LycheeFDAdapter",
    "MiniCPMAdapter",
    "MoshiAdapter",
    "SyntheticDuplexAdapter",
]
