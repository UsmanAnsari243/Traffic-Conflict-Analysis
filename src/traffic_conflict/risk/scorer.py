"""Combines features into a 0-100 risk score (rule-based first, then LightGBM / HistGBM / GBM / PyTorch MLP)."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from ..utils.config import get
from .features import EXTENDED_FEATURES, FEATURES, ensure_feature_columns
from .gpu_trainer import (
    apply_isotonic_payload,
    load_pt_risk_model_bytes,
    save_pt_risk_model,
)

RULE_WEIGHTS = {"ttc": 0.45, "closing": 0.20, "distance": 0.15, "braking": 0.10, "lateral": 0.10}
_PYTORCH_BACKENDS = frozenset({"pytorch", "pytorch_mlp", "torch", "torch_mlp", "mlp"})


def rule_components(f: pd.DataFrame) -> pd.DataFrame:
    """Each factor scaled to 0..1 (1 = most dangerous), times its weight."""
    s = pd.DataFrame(index=f.index)
    s["ttc"] = ((5.0 - f.ttc_capped) / 4.5).clip(0, 1)          # 0.5 s -> 1, 5 s -> 0
    s["closing"] = (f.closing_speed / 10.0).clip(0, 1)          # 10 m/s closing -> 1
    s["distance"] = ((20.0 - f.distance) / 20.0).clip(0, 1)     # 0 m -> 1, 20 m -> 0
    s["braking"] = (f.max_decel / 6.0).clip(0, 1)               # 6 m/s^2 = emergency braking
    s["lateral"] = (f.lateral_closing / 2.0).clip(0, 1)         # 2 m/s sideways = cutting in
    if "ttc_2d" in f and "miss_distance" in f:
        wide_pass = np.isinf(f["ttc_2d"].to_numpy()) & (f["miss_distance"].to_numpy() > 3.5)
        s.loc[wide_pass, ["closing", "distance"]] *= 0.2
    return s * pd.Series(RULE_WEIGHTS)


def rule_score(f: pd.DataFrame) -> pd.Series:
    return 100 * rule_components(f).sum(axis=1)


def _resolve_backend(backend: str) -> str:
    b = str(backend or get("risk", "model", "backend", default="auto")).lower()
    if b == "auto":
        return "lightgbm" if importlib.util.find_spec("lightgbm") is not None else "hist_gbm"
    if b in _PYTORCH_BACKENDS:
        return "pytorch_mlp"
    return b


def _build_estimator(backend: str):
    if backend == "pytorch_mlp":
        return None
    m = lambda k, d: get("risk", "model", k, default=d)
    if backend == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=m("n_estimators", 250),
            max_depth=m("max_depth", 6),
            learning_rate=m("learning_rate", 0.05),
            num_leaves=m("num_leaves", 31),
            min_child_samples=m("min_samples_leaf", 20),
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=0,
            verbose=-1,
        )
    if backend == "hist_gbm":
        return HistGradientBoostingClassifier(
            max_iter=m("n_estimators", 200),
            max_depth=m("max_depth", 6),
            learning_rate=m("learning_rate", 0.05),
            min_samples_leaf=m("min_samples_leaf", 20),
            l2_regularization=m("l2_regularization", 0.1),
            random_state=0,
        )
    if backend == "gbm":
        return GradientBoostingClassifier(
            n_estimators=m("n_estimators", 200),
            max_depth=m("max_depth", 6),
            learning_rate=m("learning_rate", 0.05),
            random_state=0,
        )
    raise ValueError(f"Unsupported MLScorer backend: {backend!r}")


def _prior_shift(prob: np.ndarray, keep_rate: float) -> np.ndarray:
    """Correct predicted probabilities back to true prior when negative rows were downsampled in fit()."""
    if not (0.0 < keep_rate < 1.0):
        return prob
    p = np.clip(prob, 0.0, 1.0)
    return (p * keep_rate) / np.maximum(p * keep_rate + (1.0 - p), 1e-12)


def _build_causal_sequences_fallback(
    df: pd.DataFrame,
    feature_cols: list[str],
    seq_len: int = 10,
) -> np.ndarray:
    """Build causal [N, T, F] windows aligned to df row order without leaking across pairs or future frames."""
    prepared = ensure_feature_columns(df, feature_cols)[feature_cols]
    arr = prepared.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    n_rows, n_feat = arr.shape
    t_len = max(1, int(seq_len))
    if n_rows == 0:
        return np.zeros((0, t_len, n_feat), dtype=np.float32)

    if {"scene_id", "track_id_a", "track_id_b"} <= set(df.columns):
        group_cols = ["scene_id", "track_id_a", "track_id_b"]
    elif {"scene_id", "pair_id"} <= set(df.columns):
        group_cols = ["scene_id", "pair_id"]
    elif "pair_id" in df.columns:
        group_cols = ["pair_id"]
    else:
        return np.repeat(arr[:, None, :], t_len, axis=1)

    order_col = "frame" if "frame" in df.columns else ("t" if "t" in df.columns else None)
    windows = np.zeros((n_rows, t_len, n_feat), dtype=np.float32)
    work = df[group_cols].copy()
    work["_pos"] = np.arange(n_rows, dtype=np.int64)
    if order_col is not None:
        work["_ord"] = pd.to_numeric(df[order_col], errors="coerce").fillna(0.0).to_numpy()
    for _, grp in work.groupby(group_cols, sort=False):
        if order_col is not None:
            grp = grp.sort_values(["_ord", "_pos"], kind="mergesort")
        pos_idx = grp["_pos"].to_numpy(dtype=np.int64)
        for k, orig_i in enumerate(pos_idx):
            start = max(0, k - t_len + 1)
            seq_idx = pos_idx[start : k + 1]
            seq = arr[seq_idx]
            if len(seq) < t_len:
                pad = np.repeat(seq[:1], t_len - len(seq), axis=0)
                seq = np.concatenate([pad, seq], axis=0)
            windows[orig_i] = seq
    return windows


def _load_temporal_gru_fallback(obj: dict[str, Any]):
    """Reconstruct a compatible GRU scorer when temporal_model.py is not yet present."""
    import torch
    from torch import nn

    extra = obj.get("extra") if isinstance(obj.get("extra"), dict) else {}
    raw_cols = obj.get("feature_cols") or extra.get("feature_cols") or EXTENDED_FEATURES
    feature_cols = [str(c) for c in raw_cols]
    in_features = int(obj.get("in_features") or len(feature_cols))
    hidden_dim = int(obj.get("hidden_dim", extra.get("hidden_dim", 64)))
    num_layers = max(1, int(obj.get("num_layers", extra.get("num_layers", 2))))
    seq_len = max(1, int(obj.get("seq_len", extra.get("seq_len", 10))))
    dropout = float(obj.get("dropout", extra.get("dropout", 0.15)))
    use_attention = bool(obj.get("use_attention", extra.get("use_attention", True)))

    class _FallbackTemporalGRU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_features = in_features
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.seq_len = seq_len
            self.dropout = dropout
            self.use_attention = use_attention
            self.register_buffer("feature_mean", torch.zeros(in_features, dtype=torch.float32))
            self.register_buffer("feature_std", torch.ones(in_features, dtype=torch.float32))
            self.input_proj = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.gru = nn.GRU(
                hidden_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=False,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.attn_proj = nn.Linear(hidden_dim, 1)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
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

    model = _FallbackTemporalGRU()
    model.load_state_dict(obj["model_state_dict"], strict=True)
    model.eval()
    model._tc_feature_cols = list(feature_cols)
    return model, {
        "feature_cols": feature_cols,
        "seq_len": seq_len,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "use_attention": use_attention,
        "neg_keep_rate": float(obj.get("neg_keep_rate", 1.0)),
        "iso": obj.get("iso"),
        "backend": "temporal_gru",
        "device": "cpu",
    }


class MLScorer:
    """Gradient-boosting conflict scorer.

    ``score()`` returns a 0–100 scale. ``calibrate()`` calibrates that score
    against the labels supplied during training (currently synthetic SUMO SSM
    labels in the default workflow); it does not make the score a real-world
    crash probability.
    """

    def __init__(self, backend: str = "auto", feature_cols: list[str] | None = None):
        self.backend = _resolve_backend(backend)
        self.feature_cols: list[str] | None = list(feature_cols) if feature_cols is not None else None
        self.neg_keep_rate: float = 1.0
        self.iso = None
        self.device: str = "cpu"
        self.model_format: str | None = None
        self.seq_len: int = 1
        if self.backend == "pytorch_mlp":
            if self.feature_cols is not None:
                from .gpu_trainer import TabularRiskMLP

                self.model = TabularRiskMLP(len(self.feature_cols))
            else:
                self.model = None
        else:
            self.model = _build_estimator(self.backend)

    def _resolve_feature_cols(self) -> list[str]:
        cols = getattr(self, "feature_cols", None)
        if cols is not None:
            return [str(c) for c in cols]
        cols = getattr(self.model, "_tc_feature_cols", None)
        if cols is not None:
            return [str(c) for c in cols]
        cols = getattr(self.model, "feature_names_in_", None)
        if cols is not None:
            return [str(c) for c in cols]
        cols = getattr(self.model, "feature_name_", None)
        if cols is not None:
            return [str(c) for c in cols]
        return list(FEATURES)

    def _fit_pytorch_mlp(self, X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray | None) -> None:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        from ..compute.colab_gpu import configure_torch_precision, detect_gpu_profile
        from .gpu_trainer import TabularRiskMLP

        cols = self._resolve_feature_cols()
        x_np = X[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
        x_np = np.nan_to_num(x_np, nan=0.0, posinf=0.0, neginf=0.0)
        y_np = (pd.to_numeric(y, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) > 0.5).astype(np.float32)
        w_np = (
            np.asarray(sample_weight, dtype=np.float32)
            if sample_weight is not None
            else np.ones(len(y_np), dtype=np.float32)
        )

        feat_mean = x_np.mean(axis=0).astype(np.float32)
        feat_std = np.maximum(x_np.std(axis=0).astype(np.float32), 1e-6)

        torch.manual_seed(0)
        model = TabularRiskMLP(len(cols))
        model.set_normalization(feat_mean, feat_std)

        profile = detect_gpu_profile(target_effective_batch=64)
        torch_cfg = configure_torch_precision(profile)
        target_device = str(torch_cfg["device"])

        def _train_on_device(dev_str: str, use_amp: bool) -> TabularRiskMLP:
            dev = torch.device(dev_str)
            m = model.to(dev)
            pos_count = float(y_np.sum())
            neg_count = float(len(y_np) - pos_count)
            pos_w = min(10.0, max(1.0, neg_count / pos_count)) if (pos_count > 0.0 and neg_count > 0.0) else 1.0
            pos_weight_t = torch.tensor([pos_w], dtype=torch.float32, device=dev)
            criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight_t)

            batch_size = max(16, min(len(x_np), max(int(profile["recommended_batch_size"]), 64)))
            epochs = 35 if len(x_np) <= 4000 else 15
            lr = 3e-3 if len(x_np) <= 4000 else 1e-3
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            ds = TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np), torch.from_numpy(w_np))
            loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

            scaler = torch_cfg["scaler"]
            amp_ok = bool(use_amp and dev.type == "cuda" and torch_cfg["autocast_enabled"])
            m.train()
            for _ in range(epochs):
                for xb, yb, wb in loader:
                    xb, yb, wb = xb.to(dev), yb.to(dev), wb.to(dev)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=dev.type,
                        dtype=torch_cfg["autocast_dtype"],
                        enabled=amp_ok,
                    ):
                        logits = m(xb)
                        per_row = criterion(logits, yb) * wb
                        loss = per_row.mean()
                    if amp_ok and scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        opt.step()
            m.eval()
            return m

        try:
            trained = _train_on_device(target_device, use_amp=True)
        except (RuntimeError, ValueError, TypeError):
            if target_device == "cpu":
                raise
            trained = _train_on_device("cpu", use_amp=False)

        trained._tc_feature_cols = list(cols)
        self.model = trained
        self.device = str(next(trained.parameters()).device)

    def fit(self, f: pd.DataFrame, neg_frac: float | None = None, max_full_rows: int = 200_000,
            sample_weight: np.ndarray | None = None):
        """Fit on f[feature_cols] -> f['label'].

        Tables with millions of near-identical 10 Hz rows (~99% safe) keep only `neg_frac` of the safe rows.
        Records `neg_keep_rate` for prior-shift adjustment and uses calibrate() for true empirical calibration.
        """
        neg_frac = get("risk", "model", "neg_frac", default=0.05) if neg_frac is None else neg_frac
        if self.feature_cols is None:
            self.feature_cols = list(EXTENDED_FEATURES) if set(EXTENDED_FEATURES) <= set(f.columns) else list(FEATURES)

        w = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None
        if len(f) > max_full_rows:
            is_pos = f["label"].to_numpy() == 1
            n_neg_tot = int((~is_pos).sum())
            keep = is_pos | (np.random.default_rng(0).random(len(f)) < neg_frac)
            n_neg_kept = int((keep & ~is_pos).sum())
            self.neg_keep_rate = float(n_neg_kept / max(n_neg_tot, 1)) if n_neg_tot > 0 else 1.0
            f = f[keep]
            if w is not None:
                w = w[keep]
        else:
            self.neg_keep_rate = 1.0

        X = ensure_feature_columns(f, self.feature_cols)[self.feature_cols]
        y = f["label"]
        if self.backend == "pytorch_mlp":
            self._fit_pytorch_mlp(X, y, w)
            self.iso = None
            return self

        # Ensure small synthetic / unit-test tables still split cleanly
        if len(f) < 2000:
            leaf = min(20, max(2, len(f) // 40))
            if self.backend == "hist_gbm":
                self.model.set_params(min_samples_leaf=leaf)
            elif self.backend == "lightgbm":
                self.model.set_params(min_child_samples=leaf)

        if w is not None:
            self.model.fit(X, y, sample_weight=w)
        else:
            self.model.fit(X, y)
        self.model._tc_feature_cols = list(self.feature_cols)
        self.iso = None
        return self

    def _raw_proba(self, f: pd.DataFrame) -> np.ndarray:
        cols = self._resolve_feature_cols()
        if getattr(self, "model_format", None) == "onnx":
            return self.model.predict_proba(f)

        if getattr(self, "model_format", None) == "temporal_gru" or self.backend == "temporal_gru":
            if not len(f):
                return np.zeros(0, dtype=float)
            seq_len = int(getattr(self, "seq_len", 10) or 10)
            try:
                from .temporal_model import build_temporal_sequences

                x_seq, _ = build_temporal_sequences(f, cols, seq_len=seq_len)
            except ImportError:
                x_seq = _build_causal_sequences_fallback(f, cols, seq_len=seq_len)

            import torch

            if not len(x_seq):
                return np.zeros(0, dtype=float)
            batch_size = 2048
            was_training = bool(getattr(self.model, "training", False))
            self.model.eval()
            probs_seq: list[np.ndarray] = []
            try:
                with torch.no_grad():
                    model_device = next(self.model.parameters()).device
                    try:
                        for start in range(0, len(x_seq), batch_size):
                            xb = torch.from_numpy(x_seq[start : start + batch_size]).to(model_device)
                            logits = self.model(xb)
                            probs_seq.append(torch.sigmoid(logits).detach().cpu().numpy())
                    except (RuntimeError, ValueError, TypeError):
                        if model_device.type == "cpu":
                            raise
                        self.model = self.model.to("cpu")
                        self.device = "cpu"
                        probs_seq.clear()
                        for start in range(0, len(x_seq), batch_size):
                            xb = torch.from_numpy(x_seq[start : start + batch_size])
                            logits = self.model(xb)
                            probs_seq.append(torch.sigmoid(logits).detach().cpu().numpy())
            finally:
                self.model.train(was_training)
            raw = np.concatenate(probs_seq, axis=0).astype(float).reshape(-1)
            return _prior_shift(raw, float(getattr(self, "neg_keep_rate", 1.0)))

        X = ensure_feature_columns(f, cols)[cols]
        if self.model is not None and not hasattr(self.model, "predict_proba"):
            import torch

            arr = X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            if not len(arr):
                return np.zeros(0, dtype=float)
            batch_size = 4096
            was_training = bool(getattr(self.model, "training", False))
            self.model.eval()
            probs: list[np.ndarray] = []
            try:
                with torch.no_grad():
                    model_device = next(self.model.parameters()).device
                    try:
                        for start in range(0, len(arr), batch_size):
                            xb = torch.from_numpy(arr[start : start + batch_size]).to(model_device)
                            logits = self.model(xb)
                            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
                    except (RuntimeError, ValueError, TypeError):
                        if model_device.type == "cpu":
                            raise
                        self.model = self.model.to("cpu")
                        self.device = "cpu"
                        probs.clear()
                        for start in range(0, len(arr), batch_size):
                            xb = torch.from_numpy(arr[start : start + batch_size])
                            logits = self.model(xb)
                            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            finally:
                self.model.train(was_training)
            raw = np.concatenate(probs, axis=0).astype(float)
            return _prior_shift(raw, float(getattr(self, "neg_keep_rate", 1.0)))

        raw = self.model.predict_proba(X)[:, 1]
        return _prior_shift(raw, float(getattr(self, "neg_keep_rate", 1.0)))

    def calibrate(self, f: pd.DataFrame, sample_weight: np.ndarray | None = None):
        """Map raw scores to probabilities with isotonic regression on held-out scenes (optionally weighted)."""
        raw = self._raw_proba(f)
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            raw, f["label"], sample_weight=sample_weight
        )
        return self

    def score(self, f: pd.DataFrame) -> np.ndarray:
        if not len(f):
            return np.array([], dtype=float)
        raw = self._raw_proba(f)
        # Blend isotonic calibration with smooth prior-shifted probabilities to avoid staircase score plateaus
        if self.iso is not None:
            prob = 0.88 * apply_isotonic_payload(self.iso, raw) + 0.12 * raw
        else:
            prob = raw
        risk = 100.0 * prob
        if "ttc_2d" in f and "miss_distance" in f:
            t2d = f["ttc_2d"].to_numpy()
            miss = f["miss_distance"].to_numpy()
            closing = f["closing_speed"].to_numpy() if "closing_speed" in f else np.zeros(len(f))
            wide_pass = np.isinf(t2d) & (miss > 3.8) & (closing < 15.0)
            risk = np.where(wide_pass, np.minimum(risk, 25.0), risk)
        return np.clip(risk, 0.0, 100.0)

    def save(self, path, *, write_metadata: bool = False):
        out_path = Path(path)
        cols = self._resolve_feature_cols()
        if out_path.suffix.lower() in (".pt", ".pth"):
            if self.model is None or not hasattr(self.model, "state_dict"):
                raise ValueError("Only PyTorch risk models can be saved as .pt artifacts")
            save_pt_risk_model(
                out_path,
                self.model,
                cols,
                iso=self.iso,
                neg_keep_rate=self.neg_keep_rate,
                backend=self.backend,
                write_metadata=write_metadata,
            )
            return
        if self.backend == "pytorch_mlp":
            raise ValueError("PyTorch risk models must be saved with a .pt extension")
        joblib.dump({
            "model": self.model,
            "iso": self.iso,
            "feature_cols": cols,
            "backend": self.backend,
            "neg_keep_rate": self.neg_keep_rate,
        }, out_path)

    @classmethod
    def load(cls, path="active", *, expected_sha256: str | None = None):
        """Load a model file, or the registry's active model, after checking its SHA-256."""
        from ..models.trust import read_verified

        path, expected_sha256 = resolve_risk_model(path, expected_sha256)
        data = read_verified(path, expected_sha256)
        s = cls.__new__(cls)
        s.path, s.sha256 = Path(path), hashlib.sha256(data).hexdigest()
        s.model_format = None
        s.seq_len = 1

        suffix = s.path.suffix.lower()
        if suffix == ".onnx":
            from ..compute.ort_runtime import OrtRiskRunner

            sidecar: dict[str, Any] = {}
            for cand in (Path(f"{s.path}.json"), s.path.with_suffix(".json")):
                if cand.is_file():
                    try:
                        parsed = json.loads(cand.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict) and (
                            str(parsed.get("format", "")).startswith("onnx")
                            or "onnx" in str(parsed.get("backend", ""))
                        ):
                            sidecar = parsed
                            break
                    except (OSError, ValueError):
                        continue
            runner = OrtRiskRunner(
                data,
                feature_cols=sidecar.get("feature_cols"),
                iso=sidecar.get("iso"),
                neg_keep_rate=float(sidecar.get("neg_keep_rate", 1.0)),
                output_kind=str(sidecar.get("output_kind", "logits")),
            )
            s.model = runner
            s.iso = runner.iso
            s.feature_cols = list(runner.feature_cols)
            s.backend = str(sidecar.get("backend") or "onnx_mlp")
            s.neg_keep_rate = float(runner.neg_keep_rate)
            s.device = "gpu" if any(p in runner.active_providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")) else "cpu"
            s.model_format = "onnx"
            return s

        if suffix in (".pt", ".pth"):
            import torch

            header = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            is_temporal = isinstance(header, dict) and (
                header.get("model_format") == "temporal_gru"
                or header.get("format") in ("temporal_gru", "tca_temporal_gru_v1")
                or header.get("backend") == "temporal_gru"
            )
            if is_temporal:
                try:
                    from .temporal_model import load_temporal_risk_model_bytes

                    model, meta = load_temporal_risk_model_bytes(data)
                except ImportError:
                    model, meta = _load_temporal_gru_fallback(header)
                s.model = model
                s.iso = meta.get("iso")
                s.feature_cols = list(meta["feature_cols"])
                s.backend = str(meta.get("backend") or "temporal_gru")
                s.neg_keep_rate = float(meta.get("neg_keep_rate", 1.0))
                s.device = str(meta.get("device") or "cpu")
                s.model_format = "temporal_gru"
                s.seq_len = int(meta.get("seq_len", 10))
                return s

            model, meta = load_pt_risk_model_bytes(data)
            s.model = model
            s.iso = meta.get("iso")
            s.feature_cols = list(meta["feature_cols"])
            s.backend = str(meta.get("backend") or "pytorch_mlp")
            s.neg_keep_rate = float(meta.get("neg_keep_rate", 1.0))
            s.device = str(meta.get("device") or "cpu")
            s.model_format = "pytorch_mlp"
            return s

        obj = joblib.load(io.BytesIO(data))          # the bytes that were hashed, not a second read
        s.device = "cpu"
        if isinstance(obj, dict):
            s.model = obj["model"]
            s.iso = obj.get("iso")
            s.feature_cols = obj.get("feature_cols")
            s.backend = obj.get("backend", "gbm")
            s.neg_keep_rate = float(obj.get("neg_keep_rate", 1.0))
        else:
            s.model = obj
            s.iso = None
            s.feature_cols = None
            s.backend = "gbm"
            s.neg_keep_rate = 1.0
        if s.feature_cols is None:
            s.feature_cols = s._resolve_feature_cols()
        if hasattr(s.model, "__dict__"):
            s.model._tc_feature_cols = list(s.feature_cols)
        return s


def resolve_risk_model(path="active", expected_sha256: str | None = None,
                       default: Path | None = None) -> tuple[Path, str | None]:
    """The file to load and the hash it must have. "active" means the registry's active risk model."""
    if str(path) != "active":
        return Path(path), expected_sha256
    from ..models.registry import ROOT, active_model

    entry = active_model("risk")
    if entry is None:
        return default or ROOT / "models" / "risk" / "gbm.joblib", expected_sha256
    return ROOT / str(entry["path"]).replace("\\", "/"), str(entry["sha256"])


def model_metadata_mismatch(path) -> str | None:
    """Warning text when a model file is not the one described by its sibling .json, else None."""
    path = Path(path)
    try:
        expected = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["artifact_sha256"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError):
        return f"Risk model {path.name} could not be checked against its recorded metadata."
    if actual == expected:
        return None
    return (f"Risk model {path.name} (SHA-256 {actual[:8]}) is not the model described by its metadata "
            f"({str(expected)[:8]}). Published evaluation figures do not describe these scores.")


DEFAULT_LEVELS = {"low": 0.10, "medium": 0.30, "high": 0.60}   # same as configs/risk.yaml


def tier_thresholds(levels=None) -> dict:
    """Risk tiers on the 0-100 scale. The ONE source for every surface (events, report, HUD, live stream)."""
    levels = levels or get("risk", "risk_levels", default=DEFAULT_LEVELS)
    return {k: 100 * float(levels[k]) for k in ("low", "medium", "high")}


def risk_level(score, levels=None):
    th = tier_thresholds(levels)
    bins = [-1, th["low"], th["medium"], th["high"], 101]
    return pd.cut(score, bins=bins, labels=["safe", "low", "medium", "high"], right=False)


def risk_tier(score: float, levels=None) -> str:
    """Scalar version of risk_level: 'safe' | 'low' | 'medium' | 'high'."""
    th = tier_thresholds(levels)
    s = float(score)
    return "high" if s >= th["high"] else "medium" if s >= th["medium"] else "low" if s >= th["low"] else "safe"


def kinematic_adjust(f: pd.DataFrame, risk) -> np.ndarray:
    """Physical plausibility gate for VIDEO pairs (the model was trained on simulation only).

    - two stationary vehicles cannot collide -> 0
    - a pair that is not closing, or that will pass with clearance, is capped below 'medium'
      (the model otherwise reacts to small distances alone, e.g. parked cars or adjacent lanes)
    - a pair on an actual collision course with little time left is floored to 'high' / 'medium'
      (the model learnt from smooth SUMO motion and can miss abrupt real manoeuvres such as a car
      pulling out of a driveway; TTC < 1.5 s is the project's own conflict definition)
    """
    g = lambda k, d: get("risk", "video_gate", k, default=d)
    th = tier_thresholds()
    r = np.asarray(risk, dtype=float).copy()
    if not len(r):
        return r
    dist = f["distance"].to_numpy()
    closing = f["closing_speed"].to_numpy()
    t2d = f["ttc_2d"].to_numpy() if "ttc_2d" in f else f["ttc"].to_numpy()
    t_obb = f["ttc_obb"].to_numpy() if "ttc_obb" in f else t2d
    mttc_v = f["mttc"].to_numpy() if "mttc" in f else t2d
    miss = f["miss_distance"].to_numpy() if "miss_distance" in f else np.zeros(len(f))
    vru = (f["vru_involved"].to_numpy() > 0.5) if "vru_involved" in f else np.zeros(len(f), dtype=bool)
    drac_v = f["drac"].to_numpy() if "drac" in f else np.zeros(len(f))
    psd_v = f["psd"].to_numpy() if "psd" in f else np.full(len(f), 99.0)

    t2d_clean = np.where(np.isnan(t2d), np.inf, t2d)
    mttc_clean = np.where(np.isnan(mttc_v), np.inf, mttc_v)
    t_obb_clean = np.where(np.isnan(t_obb), np.inf, t_obb)
    # Prevent loose OBB ellipse inflation from forcing false HIGH/MEDIUM overrides on safe adjacent lanes
    weak_obb_only = (
        np.isinf(t2d_clean)
        & np.isinf(mttc_clean)
        & (
            (miss >= np.where(vru, 3.2, 2.55))
            | ((~vru) & (miss >= 2.2) & (closing < 2.5) & (drac_v < 1.2) & (psd_v > 1.8))
        )
    )
    t_obb_gated = np.where(weak_obb_only, np.inf, t_obb_clean)
    t_eff = np.minimum(np.minimum(t2d_clean, t_obb_gated), mttc_clean)
    still = g("stationary_mps", 0.3)
    cap = th["medium"] - 5

    # Respect pair_validity, carriageway_separated, pair_confidence, and ttc_sigma_s
    sep = f["carriageway_separated"].astype(bool).to_numpy() if "carriageway_separated" in f else np.zeros(len(f), dtype=bool)
    if "pair_validity" in f:
        pv = f["pair_validity"].astype(str).to_numpy()
        invalid_pair = sep | np.isin(
            pv,
            [
                "opposing_carriageway_separated",
                "horizon_compressed",
                "parked_non_collision",
                "geometrically_inconsistent",
                "out_of_range",
            ],
        )
    else:
        invalid_pair = sep

    pair_conf = f["pair_confidence"].to_numpy(dtype=float) if "pair_confidence" in f else np.ones(len(f), dtype=float)
    pair_conf = np.clip(np.nan_to_num(pair_conf, nan=1.0), 0.0, 1.0)
    low_conf = pair_conf < 0.45
    conf_scale = np.where(low_conf, np.clip(pair_conf / 0.45, 0.15, 1.0), 1.0)

    both_static = (f["speed_a"].to_numpy() < still) & (f["speed_b"].to_numpy() < still)
    contact_thr = np.minimum(g("contact_m", 2.5), f["collision_radius"].to_numpy()) if "collision_radius" in f else g("contact_m", 2.5)
    contact = (dist < contact_thr) & (~invalid_pair)
    not_closing = (closing <= g("min_closing_mps", 0.2)) & ~contact
    clears = np.isinf(t2d_clean) & np.isinf(t_obb_gated) & (miss > g("clearance_m", 4.0)) & (dist > g("near_m", 5.0))
    r = np.where(not_closing | clears, np.minimum(r, cap), r)

    floor_high = (~invalid_pair) & ((t_eff < g("ttc_high_s", 1.5)) | (vru & (t_eff < 2.0))) & (closing > 0.5)
    floor_med = (~invalid_pair) & ((t_eff < g("ttc_medium_s", 2.5)) | (vru & (t_eff < 3.0))) & (closing > 0.5)
    squeeze = (~invalid_pair) & (psd_v < 1.05) & (drac_v >= 4.0) & (closing > 2.5) & (np.isfinite(t_eff) | (miss < 3.2))

    # Topology-aware floors for highway lateral cut-in merges and high-speed rural opposing closure
    lat_c = f["lateral_closing"].to_numpy(dtype=float) if "lateral_closing" in f else np.zeros(len(f))
    hd_v = f["heading_diff"].to_numpy(dtype=float) if "heading_diff" in f else np.zeros(len(f))
    cutin_med = (
        (~invalid_pair)
        & (lat_c >= 0.45)
        & (dist < 14.0)
        & (closing > 0.25)
        & ((t_eff < 3.0) | ((t_obb_clean < 2.4) & (miss < 2.2)))
    )
    cutin_high = (~invalid_pair) & (lat_c >= 0.70) & (dist < 9.5) & (closing > 0.5) & ((t_eff < 1.8) | ((t_obb_clean < 1.45) & (miss < 1.8)))
    opposing_med = (~invalid_pair) & (hd_v >= 150.0) & (closing >= 8.0) & (t_eff < 3.5) & (miss < 2.8)
    opposing_high = (~invalid_pair) & (hd_v >= 150.0) & (closing >= 11.0) & (t_eff < 2.2) & (miss < 2.2)

    # Close pass at speed: tight pass (<3.1 m, or <3.6 m for VRU) or extreme high-speed pass (<4.0 m at >16 m/s closing)
    t_close = f["t_closest"].to_numpy() if "t_closest" in f else np.full(len(f), np.inf)
    base_close_m = float(g("close_pass_m", 4.0))
    close_m_thr = np.where(
        vru,
        min(base_close_m, 3.6),
        np.where(closing > 16.0, base_close_m, min(base_close_m, 3.1)),
    )
    close_pass = ((~invalid_pair) & (miss < close_m_thr) & (t_close < g("close_pass_s", 1.5))
                  & (closing > g("close_pass_closing_mps", 8.0)))
    r = np.where(floor_med | close_pass | squeeze | cutin_med | opposing_med, np.maximum(r, th["medium"] * conf_scale), r)
    r = np.where(floor_high | cutin_high | opposing_high, np.maximum(r, th["high"] * conf_scale), r)
    # A pair that cannot be measured (or is on a separate carriageway) stays below the lowest tier
    r = np.where(invalid_pair, np.minimum(r, th["low"] - 1.0), r)
    return np.where(both_static, 0.0, r)
