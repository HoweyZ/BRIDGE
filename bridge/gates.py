"""Lightweight 5-seed causal readout gates & validation model selection (Paper Section 3.2).

Every backbone and conversational phase evaluates the identical two-candidate
capacity pool on its held-out validation split:
  - Pure Linear readout: LayerNorm -> Dropout -> Linear(2d, C)   (0.0004%/seed, 0.002% 5-seed on 7B Moshi)
  - Lightweight MLP:     LayerNorm -> Linear(2d, h) -> GELU -> Dropout -> Linear(h, C) (<=0.03%/seed, <=0.13% 5-seed)
Selecting Linear under Occam's razor whenever it matches or beats MLP in
validation AUROC (Table 16 in the paper).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from bridge.calibration import calibrate_binary_gate, calibrate_four_way_gate
from bridge.features import CausalLogitSmoother, TemporalDiffFeatureBuilder
from bridge.roles import (
    ACTIVE_UNSEEN_CONDS,
    LISTENING_PRIMITIVES,
    USER_UNSEEN_CONDS,
    get_user_speaking_role,
    role_to_primitive_class,
)

DEFAULT_SEEDS: Tuple[int, ...] = (11, 22, 33, 44, 55)


def build_readout_head(
    in_dim: int,
    out_dim: int,
    arch: str = "mlp64",
    dropout: float = 0.40,
    use_layernorm: bool = True,
) -> nn.Module:
    """Construct a lightweight Linear or single-hidden-layer GELU MLP gate head."""
    layers: List[nn.Module] = []
    if use_layernorm:
        layers.append(nn.LayerNorm(in_dim))

    if arch == "linear":
        layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(in_dim, out_dim))
    elif arch.startswith("mlp"):
        hidden_dim = int(arch.replace("mlp", "").lstrip("_") or "64")
        layers.extend([
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        ])
    else:
        raise ValueError(f"Unsupported gate architecture: {arch!r} (expected 'linear' or 'mlp<H>')")
    return nn.Sequential(*layers)


class ActiveSpeakerGateEnsemble:
    """Inference-ready 5-seed Active-Speaker speaking gate f_spk (Algorithm 1)."""

    def __init__(
        self,
        in_dim: int,
        arch: str,
        mu: np.ndarray,
        sd: np.ndarray,
        state_dicts: Sequence[Dict[str, Any]],
        tau_yield: float,
        tau_hold: Optional[float] = None,
        smooth_k: int = 1,
        use_layernorm: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        self.in_dim = int(in_dim)
        self.arch = arch
        self.smooth_k = int(smooth_k)
        self.tau_yield = float(tau_yield)
        self.tau_hold = float(tau_hold) if tau_hold is not None else None
        self.use_layernorm = bool(use_layernorm)
        self.device = torch.device(device)
        self.mu = torch.as_tensor(mu, dtype=torch.float32, device=self.device)
        self.sd = torch.as_tensor(sd, dtype=torch.float32, device=self.device)
        self.models: List[nn.Module] = []
        for sd_dict in state_dicts:
            net = build_readout_head(
                self.in_dim, out_dim=1, arch=self.arch, dropout=0.0, use_layernorm=self.use_layernorm
            )
            net.load_state_dict({
                k: torch.as_tensor(v, dtype=torch.float32) for k, v in sd_dict.items()
            })
            net.to(self.device).eval()
            self.models.append(net)

    @torch.no_grad()
    def score_feature(self, z_t: np.ndarray) -> float:
        """Score a single temporal-difference feature vector z_t in R^{2d} -> scalar yield logit."""
        xt = (torch.as_tensor(z_t, dtype=torch.float32, device=self.device) - self.mu) / self.sd
        xt = xt.unsqueeze(0)
        return float(sum(float(m(xt).squeeze().item()) for m in self.models) / len(self.models))

    @torch.no_grad()
    def score_sequence(self, Z: np.ndarray, apply_smoothing: bool = True) -> np.ndarray:
        """Score a full clip feature matrix Z of shape (T, 2d) -> causal smoothed scores (T,)."""
        xt = (torch.as_tensor(Z, dtype=torch.float32, device=self.device) - self.mu) / self.sd
        raw = np.mean([m(xt).squeeze(-1).detach().cpu().numpy() for m in self.models], axis=0)
        if apply_smoothing and self.smooth_k > 1:
            return CausalLogitSmoother.smooth_sequence(raw, self.smooth_k)
        return raw.astype(np.float32)

    def save(self, path: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            "phase": "active_speaker",
            "in_dim": self.in_dim,
            "arch": self.arch,
            "smooth_k": self.smooth_k,
            "use_layernorm": self.use_layernorm,
            "mu": self.mu.detach().cpu().numpy(),
            "sd": self.sd.detach().cpu().numpy(),
            "tau_yield": self.tau_yield,
            "tau_hold": self.tau_hold,
            "state_dicts": [
                {k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}
                for m in self.models
            ],
        }
        if extra_meta:
            payload.update(extra_meta)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        tau_yield: Optional[float] = None,
        tau_hold: Optional[float] = None,
    ) -> "ActiveSpeakerGateEnsemble":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        return cls(
            in_dim=int(ckpt["in_dim"]),
            arch=str(ckpt["arch"]),
            mu=ckpt["mu"],
            sd=ckpt["sd"],
            state_dicts=ckpt["state_dicts"],
            tau_yield=float(tau_yield if tau_yield is not None else ckpt["tau_yield"]),
            tau_hold=tau_hold if tau_hold is not None else ckpt.get("tau_hold"),
            smooth_k=int(ckpt.get("smooth_k", 1)),
            use_layernorm=bool(ckpt.get("use_layernorm", True)),
            device=device,
        )


class ListeningGateEnsemble:
    """Inference-ready 5-seed 4-primitive User-Speaking gate f_lst (Algorithm 2)."""

    def __init__(
        self,
        in_dim: int,
        arch: str,
        mu: np.ndarray,
        sd: np.ndarray,
        state_dicts: Sequence[Dict[str, Any]],
        tau_shield: float,
        tau_turn: float,
        tau_barge: float,
        smooth_k: int = 1,
        use_layernorm: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        self.in_dim = int(in_dim)
        self.arch = arch
        self.smooth_k = int(smooth_k)
        self.tau_shield = float(tau_shield)
        self.tau_turn = float(tau_turn)
        self.tau_barge = float(tau_barge)
        self.use_layernorm = bool(use_layernorm)
        self.device = torch.device(device)
        self.mu = torch.as_tensor(mu, dtype=torch.float32, device=self.device)
        self.sd = torch.as_tensor(sd, dtype=torch.float32, device=self.device)
        self.models: List[nn.Module] = []
        for sd_dict in state_dicts:
            net = build_readout_head(
                self.in_dim, out_dim=4, arch=self.arch, dropout=0.0, use_layernorm=self.use_layernorm
            )
            net.load_state_dict({
                k: torch.as_tensor(v, dtype=torch.float32) for k, v in sd_dict.items()
            })
            net.to(self.device).eval()
            self.models.append(net)

    @torch.no_grad()
    def predict_logits(self, z_t: np.ndarray) -> np.ndarray:
        """Predict raw 4-primitive logits [HOLD, SHIELD, TURN_TAKE, BARGE_IN] for a single step."""
        xt = (torch.as_tensor(z_t, dtype=torch.float32, device=self.device) - self.mu) / self.sd
        xt = xt.unsqueeze(0)
        return np.mean([m(xt).squeeze(0).detach().cpu().numpy() for m in self.models], axis=0).astype(np.float32)

    @torch.no_grad()
    def predict_sequence(self, Z: np.ndarray, apply_smoothing: bool = True) -> np.ndarray:
        """Predict causal 4-primitive logits (T, 4) for an entire listening clip."""
        xt = (torch.as_tensor(Z, dtype=torch.float32, device=self.device) - self.mu) / self.sd
        raw = np.mean([m(xt).detach().cpu().numpy() for m in self.models], axis=0).astype(np.float32)
        if apply_smoothing and self.smooth_k > 1:
            return CausalLogitSmoother.smooth_sequence(raw, self.smooth_k)
        return raw

    def save(self, path: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            "phase": "user_speaking",
            "in_dim": self.in_dim,
            "arch": self.arch,
            "smooth_k": self.smooth_k,
            "use_layernorm": self.use_layernorm,
            "primitives": list(LISTENING_PRIMITIVES),
            "mu": self.mu.detach().cpu().numpy(),
            "sd": self.sd.detach().cpu().numpy(),
            "tau_shield": self.tau_shield,
            "tau_turn": self.tau_turn,
            "tau_barge": self.tau_barge,
            "state_dicts": [
                {k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}
                for m in self.models
            ],
        }
        if extra_meta:
            payload.update(extra_meta)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        tau_shield: Optional[float] = None,
        tau_turn: Optional[float] = None,
        tau_barge: Optional[float] = None,
    ) -> "ListeningGateEnsemble":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        return cls(
            in_dim=int(ckpt["in_dim"]),
            arch=str(ckpt["arch"]),
            mu=ckpt["mu"],
            sd=ckpt["sd"],
            state_dicts=ckpt["state_dicts"],
            tau_shield=float(tau_shield if tau_shield is not None else ckpt["tau_shield"]),
            tau_turn=float(tau_turn if tau_turn is not None else ckpt["tau_turn"]),
            tau_barge=float(tau_barge if tau_barge is not None else ckpt["tau_barge"]),
            smooth_k=int(ckpt.get("smooth_k", 1)),
            use_layernorm=bool(ckpt.get("use_layernorm", False)),
            device=device,
        )


def _train_binary_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    arch: str = "mlp64",
    epochs: int = 80,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    dropout: float = 0.40,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, np.ndarray]]]:
    """Train a 5-seed class-balanced binary BCE ensemble on standardized temporal-diff features."""
    mu, sd = TemporalDiffFeatureBuilder.fit_standardizer(X_train)
    Xn = torch.as_tensor(TemporalDiffFeatureBuilder.standardize(X_train, mu, sd), dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_train, dtype=torch.float32, device=device)

    n_pos = max(1.0, float((y_train == 1).sum()))
    n_neg = max(1.0, float((y_train == 0).sum()))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    in_dim = int(X_train.shape[1])
    bs = min(512, max(64, len(Xn) // 10))
    state_dicts: List[Dict[str, np.ndarray]] = []
    for seed in seeds:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        net = build_readout_head(in_dim, out_dim=1, arch=arch, dropout=dropout, use_layernorm=True).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(len(Xn), device=device)
            for j in range(0, len(Xn), bs):
                idx = perm[j : j + bs]
                opt.zero_grad()
                loss = bce(net(Xn[idx]).squeeze(-1), yt[idx])
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        state_dicts.append({k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
    return mu, sd, state_dicts


def select_and_train_active_gate(
    train_clips: List[Dict[str, Any]],
    val_clips: List[Dict[str, Any]],
    smooth_k: int = 1,
    alpha: float = 0.015,
    mlp_arch: str = "mlp64",
    epochs: int = 80,
    device: str = "cpu",
    exclude_unseen: bool = True,
) -> Tuple[ActiveSpeakerGateEnsemble, Dict[str, Any]]:
    """Train {Linear, MLP} candidates and pick Linear under Occam's razor unless MLP wins on val AUROC.

    Each clip dict must contain:
      - ``H``: hidden-state array (T, d)
      - ``label``: int (1=Yield, 0=Hold)
      - ``onset_idx``: int index of cue onset (Yield post-onset frames -> y=1; pre-onset & Hold -> y=0)
      - ``condition``: str (unseen holdouts excluded from train when ``exclude_unseen=True``)
      - optional ``domain``: "synth" or "real"
    """
    X_list, y_list = [], []
    for c in train_clips:
        if exclude_unseen and c.get("condition") in ACTIVE_UNSEEN_CONDS:
            continue
        Z = TemporalDiffFeatureBuilder.build_sequence(c["H"])
        onset = int(c.get("onset_idx", 0))
        lbl = int(c["label"])
        for t in range(len(Z)):
            X_list.append(Z[t])
            y_list.append(1 if (lbl == 1 and t >= onset) else 0)

    X_tr = np.stack(X_list, axis=0)
    y_tr = np.asarray(y_list, dtype=np.int64)

    candidates: Dict[str, Tuple[ActiveSpeakerGateEnsemble, Dict[str, Any]]] = {}
    for cand_arch in ("linear", mlp_arch):
        lr = 3e-3 if cand_arch == "linear" else 1e-3
        mu, sd, sds = _train_binary_ensemble(
            X_tr, y_tr, arch=cand_arch, epochs=epochs, lr=lr, device=device
        )
        # Temporary ensemble with dummy tau to score validation clip peaks
        probe = ActiveSpeakerGateEnsemble(
            in_dim=X_tr.shape[1], arch=cand_arch, mu=mu, sd=sd, state_dicts=sds,
            tau_yield=0.0, smooth_k=smooth_k, device=device,
        )
        pos_peaks, neg_peaks, doms_pos, doms_neg = [], [], [], []
        for c in val_clips:
            Z = TemporalDiffFeatureBuilder.build_sequence(c["H"])
            scores = probe.score_sequence(Z, apply_smoothing=True)
            onset = int(c.get("onset_idx", 0))
            # Paper Eq. (3): Hold negatives use full-clip peak max_{t in x} s_t; Yield positives use post-onset peak.
            peak = (
                float(np.max(scores[onset:]))
                if (int(c["label"]) == 1 and onset < len(scores))
                else float(np.max(scores))
            )
            dom = str(c.get("domain", "unknown"))
            if int(c["label"]) == 1:
                pos_peaks.append(peak)
                doms_pos.append(dom)
            else:
                neg_peaks.append(peak)
                doms_neg.append(dom)

        audit = calibrate_binary_gate(
            pos_peaks, neg_peaks,
            alphas=(0.0, 0.015, 0.035, 0.05),
            domains=doms_pos + doms_neg if any(d != "unknown" for d in doms_pos + doms_neg) else None,
        )
        alpha_key = str(alpha)
        tau = float(audit["taus"][alpha_key]["tau"]) if alpha_key in audit["taus"] else float(
            np.quantile(neg_peaks, 1.0 - alpha, method="higher")
        )
        probe.tau_yield = tau
        candidates[cand_arch] = (probe, audit)

    # Occam's razor: select Linear whenever Linear >= MLP on validation AUROC
    lin_auc = candidates["linear"][1]["auroc_all"]
    mlp_auc = candidates[mlp_arch][1]["auroc_all"]
    selected_arch = "linear" if lin_auc >= mlp_auc else mlp_arch
    best_gate, best_audit = candidates[selected_arch]
    report = {
        "selected_arch": selected_arch,
        "candidates": {k: v[1] for k, v in candidates.items()},
        "selected_tau_yield": best_gate.tau_yield,
        "alpha": alpha,
        "smooth_k": smooth_k,
        "n_train_frames": int(len(y_tr)),
    }
    return best_gate, report


def train_four_way_listening_gate(
    clips: List[Dict[str, Any]],
    dt_s: float,
    smooth_k: int = 1,
    alpha: str = "0.03",
    epochs: int = 90,
    device: str = "cpu",
    run_linear: bool = True,
    exclude_unseen: bool = True,
) -> Tuple[ListeningGateEnsemble, Dict[str, Any]]:
    """Train & calibrate the unified single-network 4-primitive User-Speaking gate (Algorithm 2).

    Each clip dict must contain:
      - ``key``, ``split`` ("train" or "val"), ``action``, ``condition``,
        ``win_start_s``, ``win_end_s``, ``user_dur_s``, ``H`` (T, d), ``t_end`` (T,), ``p_speak`` (T,).
    Strictly excludes ``USER_UNSEEN_CONDS`` from training.
    """
    X_tr_l, y_tr_l, c_tr_l = [], [], []
    val_clips: List[Dict[str, Any]] = []
    val_Z: Dict[str, np.ndarray] = {}
    val_roles: Dict[str, List[str]] = {}

    for c in clips:
        Z = TemporalDiffFeatureBuilder.build_sequence(c["H"])
        roles = [get_user_speaking_role(c, float(t - dt_s), float(t), dt_s) for t in c["t_end"]]
        if c["split"] == "val":
            val_clips.append(c)
            val_Z[c["key"]] = Z
            val_roles[c["key"]] = roles
            continue
        if c["split"] != "train":
            continue
        if exclude_unseen and c["condition"] in USER_UNSEEN_CONDS:
            continue
        for u, rl in enumerate(roles):
            cls = role_to_primitive_class(rl)
            if cls is None:
                continue
            X_tr_l.append(Z[u])
            y_tr_l.append(cls)
            c_tr_l.append((cls, c["condition"]))

    X_tr = np.stack(X_tr_l, axis=0)
    y_tr = np.asarray(y_tr_l, dtype=np.int64)

    # Equal total weight across all 4 primitives and balanced across conditions within each primitive
    cnt = Counter(c_tr_l)
    w_tr = np.ones(len(y_tr), dtype=np.float32)
    for cls in range(4):
        keys = [k for k in cnt if k[0] == cls]
        if not keys:
            continue
        for i, ck in enumerate(c_tr_l):
            if ck[0] == cls:
                w_tr[i] = float(1.0 / (len(keys) * cnt[ck]))
    w_tr *= len(w_tr) / w_tr.sum()

    mu, sd = TemporalDiffFeatureBuilder.fit_standardizer(X_tr)
    Xn = torch.as_tensor(TemporalDiffFeatureBuilder.standardize(X_tr, mu, sd), dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    wt = torch.as_tensor(w_tr, dtype=torch.float32, device=device)

    in_dim = int(X_tr.shape[1])
    bs = min(512, max(64, len(Xn) // 10))
    archs = ("linear", "mlp64") if run_linear else ("mlp64",)
    results: Dict[str, Any] = {}
    ensembles: Dict[str, ListeningGateEnsemble] = {}

    for arch in archs:
        sds: List[Dict[str, np.ndarray]] = []
        for seed in DEFAULT_SEEDS:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
            net = build_readout_head(
                in_dim, out_dim=4, arch=arch, dropout=0.35 if arch != "linear" else 0.0, use_layernorm=False
            ).to(device)
            opt = torch.optim.AdamW(
                net.parameters(),
                lr=3e-3 if arch == "linear" else 1e-3,
                weight_decay=2e-2 if arch == "linear" else 3e-2,
            )
            ce = nn.CrossEntropyLoss(reduction="none")
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(len(Xn), device=device)
                for j in range(0, len(Xn), bs):
                    ii = perm[j : j + bs]
                    opt.zero_grad()
                    (ce(net(Xn[ii]), yt[ii]) * wt[ii]).mean().backward()
                    opt.step()
            net.eval()
            sds.append({k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})

        ens = ListeningGateEnsemble(
            in_dim=in_dim, arch=arch, mu=mu, sd=sd, state_dicts=sds,
            tau_shield=0.0, tau_turn=0.0, tau_barge=0.0,
            smooth_k=smooth_k, use_layernorm=False, device=device,
        )
        val_logits = {c["key"]: ens.predict_sequence(val_Z[c["key"]], apply_smoothing=True) for c in val_clips}
        cal = calibrate_four_way_gate(
            val_clips,
            val_logits,
            val_roles,
            ref_alpha=alpha,
            unseen_conditions=USER_UNSEEN_CONDS if exclude_unseen else None,
        )
        ens.tau_shield = float(cal["shield"]["taus"][alpha]["tau"])
        ens.tau_turn = float(cal["turn_take"]["taus"][alpha]["tau"])
        ens.tau_barge = float(cal["barge_in"]["taus"][alpha]["tau"])
        results[arch] = cal
        ensembles[arch] = ens

    def _mean_auc(res: Dict[str, Any]) -> float:
        return float(np.mean([res[k]["probe_auroc"] for k in ("shield", "turn_take", "barge_in")]))

    selected_arch = (
        "linear"
        if ("linear" in results and _mean_auc(results["linear"]) >= _mean_auc(results["mlp64"]))
        else "mlp64"
    )
    report = {
        "selected_arch": selected_arch,
        "dt_s": dt_s,
        "smooth_k": smooth_k,
        "alpha": alpha,
        "n_train_frames": int(len(y_tr)),
        "class_counts": {LISTENING_PRIMITIVES[k]: int((y_tr == k).sum()) for k in range(4)},
        "unseen_conds": sorted(USER_UNSEEN_CONDS),
        "results": results,
    }
    return ensembles[selected_arch], report
