"""GPU-aware PyTorch tabular risk trainer with precision adaptation and resumable checkpointing."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..compute.colab_gpu import (
    ARTIFACT_SUBDIRS,
    configure_torch_precision,
    detect_gpu_profile,
    load_checkpoint,
    resolve_artifact_dir,
    save_checkpoint,
)
from .features import EXTENDED_FEATURES, ensure_feature_columns


class TabularRiskMLP(nn.Module):
    """Normalized MLP classifier over tabular traffic conflict features."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.dropout = float(dropout)

        self.register_buffer("feature_mean", torch.zeros(self.in_features, dtype=torch.float32))
        self.register_buffer("feature_std", torch.ones(self.in_features, dtype=torch.float32))

        layers: list[nn.Module] = []
        prev_dim = self.in_features
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.SiLU())
            if self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        """Store dataset feature mean and standard deviation inside model buffers."""
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.feature_mean.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.feature_std.device).clamp_min(1e-6)
        self.feature_mean.copy_(mean_t)
        self.feature_std.copy_(std_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize raw feature tensor and return raw logits of shape (N,)."""
        normed = (x - self.feature_mean) / self.feature_std.clamp_min(1e-6)
        return self.net(normed).squeeze(-1)


def _extract_features(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    prepared = ensure_feature_columns(df, feature_cols, copy=True)
    arr = prepared[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_labels(df: pd.DataFrame, label_col: str) -> np.ndarray:
    if label_col not in df.columns:
        raise ValueError(f"Missing label column {label_col!r} in dataframe.")
    arr = pd.to_numeric(df[label_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return (arr > 0.5).astype(np.float32)


def _dataset_sha256(
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_cols: list[str],
    label_col: str,
) -> str:
    h = hashlib.sha256()
    header = json.dumps(
        {
            "x_shape": list(x_train.shape),
            "y_shape": list(y_train.shape),
            "feature_cols": list(feature_cols),
            "label_col": str(label_col),
        },
        sort_keys=True,
    ).encode("utf-8")
    h.update(header)
    h.update(b"\x00")
    h.update(np.ascontiguousarray(x_train, dtype=np.float32).tobytes())
    h.update(b"\x00")
    h.update(np.ascontiguousarray(y_train, dtype=np.float32).tobytes())
    return h.hexdigest()


def _ensure_artifact_subdirs(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for sub in ARTIFACT_SUBDIRS:
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def _load_model_from_checkpoint(
    ckpt_path: str | Path,
    *,
    feature_cols: list[str] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[TabularRiskMLP, list[str], dict[str, Any]]:
    ckpt = load_checkpoint(ckpt_path, map_location=device, restore_rng=False)
    extra = ckpt.get("extra") or {}
    cols = list(feature_cols or extra.get("feature_cols") or EXTENDED_FEATURES)
    hidden_dims = tuple(int(d) for d in (extra.get("hidden_dims") or (128, 64)))
    dropout = float(extra.get("dropout", 0.15))
    model = TabularRiskMLP(len(cols), hidden_dims=hidden_dims, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cols, ckpt


@torch.no_grad()
def predict_proba(
    model_or_ckpt: TabularRiskMLP | str | Path,
    df: pd.DataFrame,
    *,
    feature_cols: list[str] | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 2048,
) -> np.ndarray:
    """Predict calibrated sigmoid probabilities in [0, 1] from a TabularRiskMLP or checkpoint."""
    if isinstance(model_or_ckpt, (str, Path)):
        model, cols, _ = _load_model_from_checkpoint(model_or_ckpt, feature_cols=feature_cols, device=device)
    else:
        model = model_or_ckpt
        cols = list(feature_cols or EXTENDED_FEATURES)

    if df.empty:
        return np.zeros(0, dtype=np.float32)

    x_np = _extract_features(df, cols)
    model_device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    probs: list[np.ndarray] = []
    try:
        for start in range(0, len(x_np), max(1, int(batch_size))):
            xb = torch.from_numpy(x_np[start : start + batch_size]).to(model_device)
            logits = model(xb)
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
    finally:
        model.train(was_training)
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def evaluate_gpu_risk_model(
    model_or_ckpt: TabularRiskMLP | str | Path,
    val_df: pd.DataFrame,
    *,
    feature_cols: list[str] | None = None,
    label_col: str = "label",
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate a TabularRiskMLP or checkpoint on validation data."""
    if val_df.empty:
        raise ValueError("Validation dataframe is empty.")

    if isinstance(model_or_ckpt, (str, Path)):
        model, cols, _ = _load_model_from_checkpoint(model_or_ckpt, feature_cols=feature_cols, device=device)
    else:
        model = model_or_ckpt
        cols = list(feature_cols or EXTENDED_FEATURES)

    y_true = _extract_labels(val_df, label_col)
    x_np = _extract_features(val_df, cols)
    model_device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        xb = torch.from_numpy(x_np).to(model_device)
        yb = torch.from_numpy(y_true).to(model_device)
        logits = model(xb)
        val_loss = float(nn.functional.binary_cross_entropy_with_logits(logits, yb).item())
        y_prob = torch.sigmoid(logits).detach().cpu().numpy()
    finally:
        model.train(was_training)

    unique_classes = np.unique(y_true)
    if len(unique_classes) > 1:
        pr_auc = float(average_precision_score(y_true, y_prob))
        roc_auc = float(roc_auc_score(y_true, y_prob))
    else:
        pr_auc = 0.0
        roc_auc = 0.5

    return {
        "val_loss": round(val_loss, 6),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "positive_rate": round(float(y_true.mean()), 6),
        "n_samples": len(y_true),
    }


def train_gpu_risk_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    feature_cols: list[str] | None = None,
    label_col: str = "label",
    artifact_dir: str | Path | None = None,
    epochs: int = 10,
    checkpoint_every: int = 2,
    resume: bool = True,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    target_effective_batch: int = 64,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.15,
    stop_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Train TabularRiskMLP using auto-detected GPU precision and full resumable checkpoints."""
    if train_df.empty or val_df.empty:
        raise ValueError("Both train_df and val_df must be non-empty.")

    cols = list(feature_cols or EXTENDED_FEATURES)
    out_root = _ensure_artifact_subdirs(Path(artifact_dir)) if artifact_dir is not None else resolve_artifact_dir()
    ckpt_dir = out_root / "checkpoints"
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

    x_train = _extract_features(train_df, cols)
    y_train = _extract_labels(train_df, label_col)

    feat_mean = x_train.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(x_train.std(axis=0).astype(np.float32), 1e-6)

    model = TabularRiskMLP(len(cols), hidden_dims=hidden_dims, dropout=dropout).to(device)
    model.set_normalization(feat_mean, feat_std)

    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - pos_count)
    if pos_count > 0.0 and neg_count > 0.0:
        pos_w = min(20.0, max(1.0, neg_count / pos_count))
        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32, device=device))
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))

    batch_size = max(1, min(len(x_train), int(profile["recommended_batch_size"])))
    grad_accum_steps = max(1, int(profile["grad_accum_steps"]))

    dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    data_sha256 = _dataset_sha256(x_train, y_train, cols, label_col)
    extra_meta: dict[str, Any] = {
        "feature_cols": cols,
        "label_col": label_col,
        "data_sha256": data_sha256,
        "hidden_dims": list(hidden_dims),
        "dropout": float(dropout),
        "feature_mean": feat_mean.tolist(),
        "feature_std": feat_std.tolist(),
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
                "Cannot resume from checkpoint: training inputs or schema do not match checkpoint."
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
        last_val_metrics = evaluate_gpu_risk_model(
            model,
            val_df,
            feature_cols=cols,
            label_col=label_col,
            device=device,
        )

        # Prefer PR-AUC when validation has both classes, else negative val_loss
        has_both_classes = val_df[label_col].nunique(dropna=True) > 1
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
                extra=extra_meta,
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
                extra=extra_meta,
            )
        epochs_completed = epoch

    if last_val_metrics is None:
        last_val_metrics = evaluate_gpu_risk_model(
            model,
            val_df,
            feature_cols=cols,
            label_col=label_col,
            device=device,
        )
        if not math.isfinite(best_metric):
            best_metric = float(last_val_metrics["pr_auc"])

    if not latest_ckpt.is_file():
        save_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epochs_completed,
            step=global_step,
            best_metric=best_metric,
            gpu_profile=profile,
            extra=extra_meta,
        )
    if not best_ckpt.is_file():
        save_checkpoint(
            best_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epochs_completed,
            step=global_step,
            best_metric=best_metric,
            gpu_profile=profile,
            extra=extra_meta,
        )

    metrics_payload: dict[str, Any] = {
        **last_val_metrics,
        "best_metric": round(float(best_metric), 6),
        "epochs_completed": int(epochs_completed),
        "global_step": int(global_step),
        "label_col": label_col,
        "feature_cols": cols,
        "batch_size": int(batch_size),
        "grad_accum_steps": int(grad_accum_steps),
        "gpu_profile": profile,
        "latest_checkpoint": str(latest_ckpt),
        "best_checkpoint": str(best_ckpt),
    }
    metrics_path = eval_dir / "gpu_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return {
        "model": model,
        "metrics": metrics_payload,
        "gpu_profile": profile,
        "artifact_dir": str(out_root),
        "latest_checkpoint": latest_ckpt,
        "best_checkpoint": best_ckpt,
        "metrics_path": metrics_path,
    }
