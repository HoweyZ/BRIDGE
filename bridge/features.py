"""Causal temporal-difference features and logit smoothing (Paper Section 3.2, Eqs. 1-2).

At each causal streaming step t:
    z_t = [h_t ; h_t - h_{t-1}] in R^{2d}
    z_tilde_t = (z_t - mu) / (sigma + eps)
and causal K-step moving-average smoothing suppresses single-frame jitter
without lookahead:
    l_t = (1 / K) * sum_{j=0}^{K-1} l_raw_{t-j}.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np


def compute_rms(audio_frame: np.ndarray) -> float:
    """Return root-mean-square amplitude of a float32 PCM audio frame."""
    if audio_frame is None or audio_frame.size == 0:
        return 0.0
    arr = np.asarray(audio_frame, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


class TemporalDiffFeatureBuilder:
    """Stateful causal builder for z_t = [h_t ; h_t - h_{t-1}] (Eq. 1).

    Works both offline over a full clip hidden-state array H of shape (T, d)
    and online one streaming step at a time with strictly causal state.
    """

    def __init__(self, eps: float = 1e-5) -> None:
        self.eps = float(eps)
        self._h_prev: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear previous hidden state at dialogue session boundaries."""
        self._h_prev = None

    def step(self, h_t: np.ndarray) -> np.ndarray:
        """Build a single-step temporal-difference vector z_t in R^{2d}."""
        h_cur = np.asarray(h_t, dtype=np.float32).reshape(-1)
        if self._h_prev is None:
            dh = np.zeros_like(h_cur, dtype=np.float32)
        else:
            dh = h_cur - self._h_prev
        self._h_prev = h_cur.copy()
        return np.concatenate([h_cur, dh], axis=0)

    @staticmethod
    def build_sequence(hidden_seq: np.ndarray) -> np.ndarray:
        """Vectorized causal construction over a trajectory H of shape (T, d) -> (T, 2d)."""
        h = np.asarray(hidden_seq, dtype=np.float32)
        if h.ndim != 2:
            raise ValueError(f"Expected 2D array (T, d), got shape {h.shape}")
        dh = np.zeros_like(h, dtype=np.float32)
        if len(h) > 1:
            dh[1:] = h[1:] - h[:-1]
        return np.concatenate([h, dh], axis=1)

    @staticmethod
    def fit_standardizer(X_train: np.ndarray, eps: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
        """Compute training-partition channel-wise (mu, sigma) with zero validation/test leakage."""
        x = np.asarray(X_train, dtype=np.float32)
        mu = x.mean(axis=0).astype(np.float32)
        sigma = (x.std(axis=0) + float(eps)).astype(np.float32)
        return mu, sigma

    @staticmethod
    def standardize(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Apply pre-fitted training-split standardization (X - mu) / sigma."""
        return (np.asarray(X, dtype=np.float32) - mu) / sigma


class CausalLogitSmoother:
    """Causal K-step moving average over scalar scores or K-dim logit vectors (Eq. 2).

    Paper settings (Appendix C):
      - MiniCPM-o 4.5 (1000ms chunks): K = 1
      - Freeze-Omni   (160ms chunks):  K = 3
      - Moshi         (80ms frames):   K = 2 (evaluated at 5-frame = 400ms cadence)
      - Lychee-FD 13B (400ms chunks):  K = 2
    """

    def __init__(self, window_k: int = 1) -> None:
        if window_k < 1:
            raise ValueError(f"window_k must be >= 1, got {window_k}")
        self.window_k = int(window_k)
        self._buf: Deque[np.ndarray] = deque(maxlen=self.window_k)

    def reset(self) -> None:
        self._buf.clear()

    def update(self, raw_logits: np.ndarray | float) -> np.ndarray:
        """Push step-t raw logits (scalar or 1D vector) and return causal mean over last <=K steps."""
        arr = np.asarray(raw_logits, dtype=np.float32)
        self._buf.append(arr)
        return np.mean(np.stack(list(self._buf), axis=0), axis=0)

    @staticmethod
    def smooth_sequence(seq: np.ndarray, window_k: int) -> np.ndarray:
        """Apply strictly causal K-step moving average along axis 0 of (T,) or (T, C)."""
        arr = np.asarray(seq, dtype=np.float32)
        if window_k <= 1 or len(arr) <= 1:
            return arr.copy()
        out = np.empty_like(arr, dtype=np.float32)
        for t in range(len(arr)):
            lo = max(0, t - window_k + 1)
            out[t] = arr[lo : t + 1].mean(axis=0)
        return out
