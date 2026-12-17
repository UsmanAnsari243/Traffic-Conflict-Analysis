# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Causal Temporal GRU/Attention risk model over [B, T, F] pair feature sequences."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..compute.colab_gpu import (
    ARTIFACT_SUBDIRS,
    configure_torch_precision,
    detect_gpu_profile,
    detect_runtime_accelerator,
    load_checkpoint,
    resolve_artifact_dir,
    save_checkpoint,
)
from .features import EXTENDED_FEATURES
from .gpu_trainer import (
    _dataset_sha256,
    _extract_features,
    _extract_labels,
    apply_isotonic_payload,
    serialize_isotonic,
)

TEMPORAL_RISK_FORMAT = "temporal_gru"


class TemporalRiskModel(nn.Module):
    """Causal GRU + temporal attention scorer over [B, T, F] pair feature sequences."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        seq_len: int = 10,
        dropout: float = 0.15,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = max(1, int(num_layers))
        self.seq_len = max(1, int(seq_len))
        self.dropout = float(dropout)
        self.use_attention = bool(use_attention)

        self.register_buffer("feature_mean", torch.zeros(self.in_features, dtype=torch.float32))
        self.register_buffer("feature_std", torch.ones(self.in_features, dtype=torch.float32))

        self.input_proj = nn.Sequential(
            nn.Linear(self.in_features, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        gru_dropout = self.dropout if self.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            self.hidden_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=gru_dropout,
        )
        self.attn_proj = nn.Linear(self.hidden_dim, 1)
        self.drop = nn.Dropout(self.dropout)
        self.head = nn.Linear(self.hidden_dim, 1)

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        """Store dataset feature mean and standard deviation inside model buffers."""
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.feature_mean.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.feature_std.device).clamp_min(1e-6)
        self.feature_mean.copy_(mean_t)
        self.feature_std.copy_(std_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize [B, T, F] (or [B, F]) inputs and return causal raw logits (B,)."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        normed = (x - self.feature_mean) / self.feature_std.clamp_min(1e-6)
        h_in = self.input_proj(normed)
        h_seq, _ = self.gru(h_in)
        last_hidden = h_seq[:, -1, :]
        if self.use_attention and h_seq.size(1) > 1:
            attn_weights = torch.softmax(self.attn_proj(h_seq), dim=1)
            attn_ctx = (h_seq * attn_weights).sum(dim=1)
            context = 0.5 * last_hidden + 0.5 * attn_ctx
        else:
            context = last_hidden
        return self.head(self.drop(context)).squeeze(-1)


def build_temporal_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    seq_len: int = 10,
    label_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build causal [N, seq_len, F] lookback windows aligned 1-to-1 with `df` row order.

    For each row in a (scene_id, pair) track sorted by `t`/`frame`, collects the past `seq_len`
    observations ending at that row (left-padded by repeating the earliest frame of the pair).
    When pair grouping columns are absent (e.g., isolated 2-row smoke tests), each row is
    repeated independently to `[1, seq_len, F]` so distinct test samples never bleed together.
    """
    t_steps = max(1, int(seq_len))
    n = len(df)
    f_dim = len(feature_cols)
    if n == 0:
        empty_x = np.zeros((0, t_steps, f_dim), dtype=np.float32)
        empty_y = np.zeros(0, dtype=np.float32) if label_col is not None else None
        return empty_x, empty_y

    x_flat = _extract_features(df, feature_cols)
    y_flat = _extract_labels(df, label_col) if label_col is not None else None

    cols = set(df.columns)
    has_pair_key = ("scene_id" in cols) and ("pair_id" in cols or {"track_id_a", "track_id_b"} <= cols)
    if not has_pair_key:
        windows = np.repeat(x_flat[:, None, :], t_steps, axis=1).astype(np.float32, copy=False)
        return windows, y_flat

    work = pd.DataFrame({"_pos": np.arange(n, dtype=np.intp)})
    work["scene_id"] = df["scene_id"].astype(str).to_numpy()
    if "pair_id" in cols:
        work["pair_id"] = df["pair_id"].astype(str).to_numpy()
    else:
        work["pair_id"] = (
            df["track_id_a"].astype(str) + "_" + df["track_id_b"].astype(str)
        ).to_numpy()

    if "t" in cols:
        work["_order"] = pd.to_numeric(df["t"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    elif "frame" in cols:
        work["_order"] = pd.to_numeric(df["frame"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        work["_order"] = np.arange(n, dtype=np.float64)

    work = work.sort_values(["scene_id", "pair_id", "_order", "_pos"], kind="mergesort")
    sorted_pos = work["_pos"].to_numpy(dtype=np.intp)
    sc = work["scene_id"].to_numpy()
    pid = work["pair_id"].to_numpy()

    windows = np.empty((n, t_steps, f_dim), dtype=np.float32)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sc[end] == sc[start] and pid[end] == pid[start]:
            end += 1
        grp_pos = sorted_pos[start:end]
        grp_x = x_flat[grp_pos]
        grp_len = len(grp_pos)
        for i in range(grp_len):
            lo = i - t_steps + 1
            if lo >= 0:
                win = grp_x[lo : i + 1]
            else:
                pad_n = -lo
                prefix = np.repeat(grp_x[0:1], pad_n, axis=0)
                win = np.concatenate([prefix, grp_x[0 : i + 1]], axis=0)
            windows[grp_pos[i]] = win
        start = end

    return windows, y_flat


def build_temporal_risk_payload(
    model: TemporalRiskModel,
    feature_cols: list[str],
    *,
    iso: Any = None,
    neg_keep_rate: float = 1.0,
    backend: str = TEMPORAL_RISK_FORMAT,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a torch.load(..., weights_only=True)-safe state dict + primitive metadata payload."""
    payload: dict[str, Any] = {
        "model_format": TEMPORAL_RISK_FORMAT,
        "format": TEMPORAL_RISK_FORMAT,
        "backend": str(backend or TEMPORAL_RISK_FORMAT),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "in_features": int(model.in_features),
        "feature_cols": [str(c) for c in feature_cols],
        "hidden_dim": int(model.hidden_dim),
        "num_layers": int(model.num_layers),
        "seq_len": int(model.seq_len),
        "dropout": float(model.dropout),
        "use_attention": bool(model.use_attention),
        "neg_keep_rate": float(neg_keep_rate),
        "iso": serialize_isotonic(iso),
    }
    if extra_meta:
        safe_extra = {}
        for k, v in extra_meta.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                safe_extra[str(k)] = v
            elif isinstance(v, (list, tuple)) and all(isinstance(x, (str, int, float, bool)) for x in v):
                safe_extra[str(k)] = list(v)
        if safe_extra:
            payload["extra"] = safe_extra
    return payload


def save_temporal_risk_model(
    path: str | Path,
    model: TemporalRiskModel,
    feature_cols: list[str],
    *,
    iso: Any = None,
    neg_keep_rate: float = 1.0,
    backend: str = TEMPORAL_RISK_FORMAT,
    metrics: dict[str, Any] | None = None,
    write_metadata: bool = False,
    label_col: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a TemporalRiskModel .pt artifact safe for weights_only=True loading."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_temporal_risk_payload(
        model,
        feature_cols,
        iso=iso,
        neg_keep_rate=neg_keep_rate,
        backend=backend,
        extra_meta=extra_meta,
    )
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    if write_metadata:
        artifact_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        meta: dict[str, Any] = {
            "model_format": TEMPORAL_RISK_FORMAT,
            "format": TEMPORAL_RISK_FORMAT,
            "license": "AGPL-3.0",
            "artifact_sha256": artifact_sha,
            "backend": str(backend or TEMPORAL_RISK_FORMAT),
            "feature_cols": [str(c) for c in feature_cols],
            "in_features": int(model.in_features),
            "hidden_dim": int(model.hidden_dim),
            "num_layers": int(model.num_layers),
            "seq_len": int(model.seq_len),
            "dropout": float(model.dropout),
            "use_attention": bool(model.use_attention),
            "neg_keep_rate": float(neg_keep_rate),
            "iso": payload["iso"],
            "metrics": dict(metrics) if metrics else {},
        }
        if label_col is not None:
            meta["label"] = str(label_col)
        if extra_meta:
            meta.update(extra_meta)
        meta_path = target.with_suffix(".json")
        tmp_meta = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.tmp")
        try:
            tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            os.replace(tmp_meta, meta_path)
        finally:
            if tmp_meta.exists():
                tmp_meta.unlink(missing_ok=True)
    return target


def load_temporal_risk_model_bytes(
    data: bytes,
    *,
    device: str | torch.device | None = None,
) -> tuple[TemporalRiskModel, dict[str, Any]]:
    """Deserialize a temporal_gru .pt artifact strictly with weights_only=True."""
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "model_state_dict" not in obj:
        raise ValueError("Invalid temporal risk model artifact: missing 'model_state_dict'")

    fmt = str(obj.get("model_format") or obj.get("format") or obj.get("backend") or "")
    if fmt != TEMPORAL_RISK_FORMAT:
        raise ValueError(f"Expected model_format={TEMPORAL_RISK_FORMAT!r}, got {fmt!r}")

    extra = obj.get("extra") if isinstance(obj.get("extra"), dict) else {}
    raw_cols = obj.get("feature_cols") or extra.get("feature_cols") or EXTENDED_FEATURES
    feature_cols = [str(c) for c in raw_cols]
    hidden_dim = int(obj.get("hidden_dim", extra.get("hidden_dim", 64)))
    num_layers = int(obj.get("num_layers", extra.get("num_layers", 2)))
    seq_len = int(obj.get("seq_len", extra.get("seq_len", 10)))
    dropout = float(obj.get("dropout", extra.get("dropout", 0.15)))
    use_attention = bool(obj.get("use_attention", extra.get("use_attention", True)))
    neg_keep_rate = float(obj.get("neg_keep_rate", 1.0))
    backend = str(obj.get("backend") or TEMPORAL_RISK_FORMAT)
    iso = serialize_isotonic(obj.get("iso")) if obj.get("iso") is not None else None

    state_dict = obj["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise TypeError("Invalid temporal risk model artifact: 'model_state_dict' must be a dict")

    model = TemporalRiskModel(
        len(feature_cols),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        seq_len=seq_len,
        dropout=dropout,
        use_attention=use_attention,
    )
    model.load_state_dict(state_dict)
    model.eval()

    target_device = str(device) if device is not None else str(detect_runtime_accelerator()["device"])
    if target_device != "cpu":
        try:
            model = model.to(target_device)
        except (RuntimeError, ValueError, TypeError):
            model = model.to("cpu")
            target_device = "cpu"
    actual_device = str(next(model.parameters()).device)
    model._tc_feature_cols = list(feature_cols)  # type: ignore[attr-defined]
    return model, {
        "model_format": TEMPORAL_RISK_FORMAT,
        "feature_cols": feature_cols,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "seq_len": seq_len,
        "dropout": dropout,
        "use_attention": use_attention,
        "neg_keep_rate": neg_keep_rate,
        "iso": iso,
        "backend": backend,
        "device": actual_device,
    }


def load_temporal_risk_model(
    path: str | Path,
    *,
    device: str | torch.device | None = None,
) -> tuple[TemporalRiskModel, dict[str, Any]]:
    """Load a saved temporal_gru .pt risk model from disk with weights_only=True."""
    return load_temporal_risk_model_bytes(Path(path).read_bytes(), device=device)


@torch.no_grad()
def predict_temporal_proba(
    model_or_path: TemporalRiskModel | str | Path,
    df: pd.DataFrame,
    *,
    feature_cols: list[str] | None = None,
    seq_len: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 2048,
) -> np.ndarray:
    """Predict raw sigmoid probabilities in [0, 1] for every row of `df`."""
    if isinstance(model_or_path, (str, Path)):
        model, meta = load_temporal_risk_model(model_or_path, device=device)
        cols = list(feature_cols or meta["feature_cols"])
        t_steps = int(seq_len or meta["seq_len"])
    else:
        model = model_or_path
        cols = list(feature_cols or getattr(model, "_tc_feature_cols", EXTENDED_FEATURES))
        t_steps = int(seq_len or getattr(model, "seq_len", 10))

    if df.empty:
        return np.zeros(0, dtype=np.float32)

    windows, _ = build_temporal_sequences(df, cols, seq_len=t_steps, label_col=None)
    model_device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    probs: list[np.ndarray] = []
    try:
        try:
            for start in range(0, len(windows), max(1, int(batch_size))):
                xb = torch.from_numpy(windows[start : start + batch_size]).to(model_device)
                logits = model(xb)
                probs.append(torch.sigmoid(logits).detach().cpu().numpy())
        except Exception:
            if model_device.type == "cpu":
                raise
            model = model.to("cpu")
            probs.clear()
            for start in range(0, len(windows), max(1, int(batch_size))):
                xb = torch.from_numpy(windows[start : start + batch_size])
                logits = model(xb)
                probs.append(torch.sigmoid(logits).detach().cpu().numpy())
    finally:
        model.train(was_training)
    return np.concatenate(probs, axis=0)


def score_temporal_df(
    model: TemporalRiskModel,
    df: pd.DataFrame,
    *,
    feature_cols: list[str] | None = None,
    iso: Any = None,
    neg_keep_rate: float = 1.0,
    seq_len: int | None = None,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Return calibrated 0-100 risk scores for `df`."""
    if df.empty:
        return np.array([], dtype=float)
    raw = predict_temporal_proba(
        model, df, feature_cols=feature_cols, seq_len=seq_len, device=device
    ).astype(float)
    if 0.0 < float(neg_keep_rate) < 1.0:
        p = np.clip(raw, 0.0, 1.0)
        raw = (p * float(neg_keep_rate)) / np.maximum(p * float(neg_keep_rate) + (1.0 - p), 1e-12)
    if iso is not None:
        prob = 0.88 * apply_isotonic_payload(iso, raw) + 0.12 * raw
    else:
        prob = raw
    return np.clip(100.0 * prob, 0.0, 100.0)


def _ensure_artifact_subdirs(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for sub in ARTIFACT_SUBDIRS:
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def _load_temporal_from_checkpoint(
    ckpt_path: str | Path,
    *,
    feature_cols: list[str] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[TemporalRiskModel, list[str], dict[str, Any]]:
    ckpt = load_checkpoint(ckpt_path, map_location="cpu", restore_rng=False)
    extra = ckpt.get("extra") or {}
    cols = list(feature_cols or extra.get("feature_cols") or EXTENDED_FEATURES)
    model = TemporalRiskModel(
        len(cols),
        hidden_dim=int(extra.get("hidden_dim", 64)),
        num_layers=int(extra.get("num_layers", 2)),
        seq_len=int(extra.get("seq_len", 10)),
        dropout=float(extra.get("dropout", 0.15)),
        use_attention=bool(extra.get("use_attention", True)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    try:
        model = model.to(device)
    except (RuntimeError, ValueError, TypeError):
        model = model.to("cpu")
    model.eval()
    return model, cols, ckpt


def train_temporal_risk_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    feature_cols: list[str] | None = None,
    label_col: str = "label",
    seq_len: int = 10,
    artifact_dir: str | Path | None = None,
    epochs: int = 12,
    checkpoint_every: int = 2,
    resume: bool = True,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    target_effective_batch: int = 64,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.15,
    use_attention: bool = True,
    stop_after_epoch: int | None = None,
    model_filename: str = "temporal_risk.pt",
    deploy_path: str | Path | None = None,
    usage_scope: str = "agpl_commercial_clean",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train TemporalRiskModel with auto-detected GPU precision, resumable checkpoints, and isotonic calibration."""
    if train_df.empty or val_df.empty:
        raise ValueError("Both train_df and val_df must be non-empty.")

    cols = list(feature_cols or EXTENDED_FEATURES)
    out_root = _ensure_artifact_subdirs(Path(artifact_dir)) if artifact_dir is not None else resolve_artifact_dir()
    ckpt_dir = out_root / "checkpoints" / "temporal"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_root / "evaluation"
    latest_ckpt = ckpt_dir / "latest.pt"
    best_ckpt = ckpt_dir / "best.pt"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    profile = detect_gpu_profile(target_effective_batch=target_effective_batch)
    torch_cfg = configure_torch_precision(profile)
    device = torch.device(torch_cfg["device"])
    scaler = torch_cfg["scaler"]

    x_seq_train, y_train = build_temporal_sequences(train_df, cols, seq_len=seq_len, label_col=label_col)
    x_seq_val, y_val = build_temporal_sequences(val_df, cols, seq_len=seq_len, label_col=label_col)
    assert y_train is not None and y_val is not None

    x_flat_train = _extract_features(train_df, cols)
    feat_mean = x_flat_train.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(x_flat_train.std(axis=0).astype(np.float32), 1e-6)

    model = TemporalRiskModel(
        len(cols),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        seq_len=seq_len,
        dropout=dropout,
        use_attention=use_attention,
    ).to(device)
    model.set_normalization(feat_mean, feat_std)

    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - pos_count)
    if pos_count > 0.0 and neg_count > 0.0:
        pos_w = min(20.0, max(1.0, neg_count / pos_count))
        criterion: nn.Module = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_w], dtype=torch.float32, device=device)
        )
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))

    batch_size = max(1, min(len(x_seq_train), int(profile["recommended_batch_size"])))
    grad_accum_steps = max(1, int(profile["grad_accum_steps"]))

    dataset = TensorDataset(torch.from_numpy(x_seq_train), torch.from_numpy(y_train))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    data_sha256 = _dataset_sha256(x_flat_train, y_train, cols, label_col)
    ckpt_extra_meta: dict[str, Any] = {
        "model_format": TEMPORAL_RISK_FORMAT,
        "feature_cols": cols,
        "label_col": label_col,
        "data_sha256": data_sha256,
        "hidden_dim": int(hidden_dim),
        "num_layers": int(num_layers),
        "seq_len": int(seq_len),
        "dropout": float(dropout),
        "use_attention": bool(use_attention),
    }

    start_epoch = 0
    global_step = 0
    best_metric = float("-inf")
    if resume and latest_ckpt.is_file():
        ckpt_meta = load_checkpoint(latest_ckpt, map_location=device, restore_rng=False)
        ckpt_extra = ckpt_meta.get("extra") or {}
        if (
            ckpt_extra.get("data_sha256") != data_sha256
            or list(ckpt_extra.get("feature_cols") or []) != cols
            or ckpt_extra.get("label_col") != label_col
        ):
            raise ValueError(
                "Cannot resume from temporal checkpoint: training inputs or schema do not match checkpoint."
            )
        ckpt = load_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=device,
            restore_rng=True,
        )
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("step", 0))
        loaded_best = float(ckpt.get("best_metric", float("-inf")))
        best_metric = loaded_best if math.isfinite(loaded_best) else float("-inf")

    def _eval_val() -> tuple[dict[str, float], np.ndarray]:
        model.eval()
        probs: list[np.ndarray] = []
        losses: list[float] = []
        with torch.no_grad():
            for s in range(0, len(x_seq_val), 2048):
                xb = torch.from_numpy(x_seq_val[s : s + 2048]).to(device)
                yb = torch.from_numpy(y_val[s : s + 2048]).to(device)
                logits = model(xb)
                losses.append(float(nn.functional.binary_cross_entropy_with_logits(logits, yb).item()) * len(xb))
                probs.append(torch.sigmoid(logits).detach().cpu().numpy())
        y_prob = np.concatenate(probs, axis=0)
        val_loss = float(sum(losses) / max(len(x_seq_val), 1))
        has_both = len(np.unique(y_val)) > 1
        pr_auc = float(average_precision_score(y_val, y_prob)) if has_both else 0.0
        roc_auc = float(roc_auc_score(y_val, y_prob)) if has_both else 0.5
        return {
            "val_loss": round(val_loss, 6),
            "pr_auc": round(pr_auc, 6),
            "roc_auc": round(roc_auc, 6),
            "positive_rate": round(float(y_val.mean()), 6),
            "n_samples": len(y_val),
        }, y_prob

    last_val_metrics: dict[str, float] | None = None
    ckpt_interval = max(1, int(checkpoint_every))
    end_epoch = int(epochs) if stop_after_epoch is None else min(int(epochs), int(stop_after_epoch))
    epochs_completed = start_epoch

    for epoch in range(start_epoch + 1, end_epoch + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(loader)
        for batch_idx, (xb, yb) in enumerate(loader):
            xb = xb.to(device)
            yb = yb.to(device)
            with torch.amp.autocast(
                device_type=torch_cfg["device_type"],
                dtype=torch_cfg["autocast_dtype"],
                enabled=torch_cfg["autocast_enabled"],
            ):
                logits = model(xb)
                loss = criterion(logits, yb) / float(grad_accum_steps)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == n_batches:
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        scheduler.step()
        last_val_metrics, _ = _eval_val()
        has_both_classes = len(np.unique(y_val)) > 1
        current_metric = (
            float(last_val_metrics["pr_auc"])
            if has_both_classes
            else -float(last_val_metrics["val_loss"])
        )
        if current_metric > best_metric:
            best_metric = current_metric
            save_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                step=global_step,
                best_metric=best_metric,
                gpu_profile=profile,
                extra=ckpt_extra_meta,
            )
        if epoch % ckpt_interval == 0 or epoch == end_epoch:
            save_checkpoint(
                latest_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                step=global_step,
                best_metric=best_metric,
                gpu_profile=profile,
                extra=ckpt_extra_meta,
            )
        epochs_completed = epoch

    if last_val_metrics is None:
        last_val_metrics, _ = _eval_val()
        if not math.isfinite(best_metric):
            best_metric = float(last_val_metrics["pr_auc"])

    for ck in (latest_ckpt, best_ckpt):
        if not ck.is_file():
            save_checkpoint(
                ck,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epochs_completed,
                step=global_step,
                best_metric=best_metric,
                gpu_profile=profile,
                extra=ckpt_extra_meta,
            )

    best_model, _, _ = _load_temporal_from_checkpoint(best_ckpt, feature_cols=cols, device="cpu")
    raw_val_probs = predict_temporal_proba(best_model, val_df, feature_cols=cols, seq_len=seq_len, device="cpu")
    iso_obj: IsotonicRegression | None = None
    if len(np.unique(y_val)) > 1 and len(raw_val_probs) >= 4:
        iso_obj = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_val_probs, y_val)

    safe_name = Path(model_filename).name or "temporal_risk.pt"
    if not safe_name.endswith(".pt"):
        safe_name = f"{Path(safe_name).stem}.pt"
    model_pt_path = out_root / "models" / safe_name

    combined_extra = {
        "data_sha256": data_sha256,
        "epochs_completed": int(epochs_completed),
        "usage_scope": str(usage_scope),
        "commercial_use_allowed": bool(usage_scope == "agpl_commercial_clean"),
        **(extra_meta or {}),
    }

    save_temporal_risk_model(
        model_pt_path,
        best_model,
        cols,
        iso=iso_obj,
        metrics=last_val_metrics,
        write_metadata=True,
        label_col=label_col,
        extra_meta=combined_extra,
    )
    if deploy_path is not None:
        save_temporal_risk_model(
            Path(deploy_path),
            best_model,
            cols,
            iso=iso_obj,
            metrics=last_val_metrics,
            write_metadata=True,
            label_col=label_col,
            extra_meta=combined_extra,
        )

    metrics_payload: dict[str, Any] = {
        **last_val_metrics,
        "model_format": TEMPORAL_RISK_FORMAT,
        "best_metric": round(float(best_metric), 6),
        "epochs_completed": int(epochs_completed),
        "global_step": int(global_step),
        "label_col": label_col,
        "feature_cols": cols,
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "grad_accum_steps": int(grad_accum_steps),
        "gpu_profile": profile,
        "latest_checkpoint": str(latest_ckpt),
        "best_checkpoint": str(best_ckpt),
        "model_path": str(model_pt_path),
        "usage_scope": str(usage_scope),
    }
    metrics_path = eval_dir / "temporal_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return {
        "model": best_model,
        "iso": serialize_isotonic(iso_obj),
        "metrics": metrics_payload,
        "gpu_profile": profile,
        "artifact_dir": str(out_root),
        "latest_checkpoint": latest_ckpt,
        "best_checkpoint": best_ckpt,
        "model_path": model_pt_path,
        "metadata_path": model_pt_path.with_suffix(".json"),
        "metrics_path": metrics_path,
    }
