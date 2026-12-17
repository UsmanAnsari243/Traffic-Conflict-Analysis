"""Produces contributing factors (TreeSHAP or PyTorch Integrated Gradients + physical override parity) and summary."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from ..risk.features import FEATURES, ensure_feature_columns
from ..risk.scorer import risk_tier
from ..utils.config import get

PHRASES = {
    "ttc_capped": "short time-to-collision ({:.1f} s)",
    "closing_speed": "high closing speed ({:.1f} m/s)",
    "distance": "small gap ({:.1f} m)",
    "max_decel": "hard braking ({:.1f} m/s²)",
    "lateral_closing": "sideways cut-in ({:.1f} m/s)",
    "rel_speed": "large speed difference ({:.1f} m/s)",
    "heading_diff": "conflicting directions ({:.0f}°)",
    "speed_max": "high speed ({:.1f} m/s)",
    "abs_lat": "lateral offset ({:.1f} m)",
    "density": "traffic density ({:.0f} road-user pairs in the frame)",
    "in_zone": "in a conflict zone (drawn, or inferred from crossing paths)",
    "ttc_obb_capped": "short bounding-box TTC ({:.1f} s)",
    "drac": "high required deceleration ({:.1f} m/s²)",
    "psd": "insufficient stopping distance (PSD {:.2f})",
    "vru_involved": "vulnerable road user involved",
    "dttc_dt": "rapidly shrinking TTC ({:.1f} s/s)",
    "accel_min": "harsh deceleration ({:.1f} m/s²)",
    "closing_trend": "accelerating closure ({:+.1f} m/s²)",
}


def _model_feature_cols(model: Any, feature_cols: list[str] | None = None) -> list[str]:
    if feature_cols is not None:
        return [str(c) for c in feature_cols]
    for attr in ("_tc_feature_cols", "feature_names_in_", "feature_name_"):
        cols = getattr(model, attr, None)
        if cols is not None:
            return [str(c) for c in cols]
    return list(FEATURES)


def _is_torch_module(model: Any) -> bool:
    try:
        import torch
    except ImportError:
        return False
    return isinstance(model, torch.nn.Module)


def _module_device(model: Any):
    import torch

    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return torch.device("cpu")


def _extract_logits(out: Any, batch_size: int):
    if out.ndim == 0:
        return out.reshape(1)
    if out.ndim == 1:
        return out
    if out.shape[-1] == 1:
        return out.squeeze(-1)
    if out.shape[-1] == 2:
        return out[:, 1] - out[:, 0]
    return out.reshape(batch_size, -1)[:, -1]


class _TorchIntegratedGradientsExplainer:
    """Deterministic 16-step Integrated Gradients explainer in log-odds space for torch.nn.Module."""

    def __init__(self, model: Any, feature_cols: list[str], *, steps: int = 16) -> None:
        self.model = model
        self.feature_cols = list(feature_cols)
        self.steps = max(1, int(steps))
        self.expected_value = self._compute_base_value()

    def _baseline_tensor(self, device):
        import torch

        n_feat = len(self.feature_cols)
        feat_mean = getattr(self.model, "feature_mean", None)
        if isinstance(feat_mean, torch.Tensor) and feat_mean.numel() == n_feat:
            return feat_mean.detach().to(device=device, dtype=torch.float32).reshape(1, n_feat)
        return torch.zeros((1, n_feat), device=device, dtype=torch.float32)

    def _compute_base_value(self) -> float:
        import torch

        dev = _module_device(self.model)
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            with torch.no_grad():
                base = self._baseline_tensor(dev)
                base_logit = _extract_logits(self.model(base), 1)
                return float(base_logit[0].detach().cpu().item())
        finally:
            self.model.train(was_training)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        import torch

        if X.empty:
            return np.zeros((0, len(self.feature_cols)), dtype=float)

        x_np = X[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=True)
        x_np = np.nan_to_num(x_np, nan=0.0, posinf=0.0, neginf=0.0)

        dev = _module_device(self.model)
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            x_t = torch.from_numpy(x_np).to(device=dev, dtype=torch.float32)
            base = self._baseline_tensor(dev).expand_as(x_t)
            diff = x_t - base
            alphas = (torch.arange(self.steps, device=dev, dtype=torch.float32) + 0.5) / float(self.steps)
            grad_sum = torch.zeros_like(x_t)

            with torch.enable_grad():
                for alpha in alphas:
                    x_step = (base + alpha * diff).detach().requires_grad_(True)
                    logits = _extract_logits(self.model(x_step), x_step.shape[0])
                    (grads,) = torch.autograd.grad(
                        logits.sum(),
                        x_step,
                        retain_graph=False,
                        create_graph=False,
                    )
                    grad_sum = grad_sum + grads.detach()

            mean_grad_logit = grad_sum / float(self.steps)
            attributions = (diff * mean_grad_logit).detach().cpu().numpy().astype(float)
            return np.nan_to_num(attributions, nan=0.0, posinf=0.0, neginf=0.0)
        finally:
            self.model.train(was_training)


def _build_explainer(model: Any, feature_cols: list[str]):
    if _is_torch_module(model):
        return _TorchIntegratedGradientsExplainer(model, feature_cols, steps=16)
    return shap.TreeExplainer(model)


def _normalize_shap_values(sv: Any) -> np.ndarray:
    if isinstance(sv, list):
        sv = sv[-1]
    arr = np.asarray(sv, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def _kinematic_override_reason(ev: pd.Series, boost: float, risk_model: float) -> str:
    ttc_high = float(get("risk", "video_gate", "ttc_high_s", default=1.5))
    ttc_med = float(get("risk", "video_gate", "ttc_medium_s", default=2.5))
    cp_m = float(get("risk", "video_gate", "close_pass_m", default=4.0))
    cp_s = float(get("risk", "video_gate", "close_pass_s", default=1.5))
    cp_v = float(get("risk", "video_gate", "close_pass_closing_mps", default=8.0))

    t2d = float(ev["ttc_2d"]) if "ttc_2d" in ev and pd.notna(ev["ttc_2d"]) else float("inf")
    t_obb = float(ev["ttc_obb"]) if "ttc_obb" in ev and pd.notna(ev["ttc_obb"]) else float("inf")
    t_ttc = float(ev["ttc"]) if "ttc" in ev and pd.notna(ev["ttc"]) else float("inf")
    t_min = float(ev["min_ttc"]) if "min_ttc" in ev and pd.notna(ev["min_ttc"]) else float("inf")
    fin_ttcs = [v for v in (t2d, t_obb, t_ttc, t_min) if np.isfinite(v)]
    t_eff = min(fin_ttcs) if fin_ttcs else float("inf")

    closing = float(ev["closing_speed"]) if "closing_speed" in ev and pd.notna(ev["closing_speed"]) else 0.0
    miss = float(ev["miss_distance"]) if "miss_distance" in ev and pd.notna(ev["miss_distance"]) else float("inf")
    t_close = float(ev["t_closest"]) if "t_closest" in ev and pd.notna(ev["t_closest"]) else float("inf")

    if t_eff < ttc_high and closing > 0.5:
        return f"Kinematic safety override (TTC {t_eff:.1f}s < {ttc_high:.1f}s)"
    if t_eff < ttc_med and closing > 0.5:
        return f"Kinematic safety override (TTC {t_eff:.1f}s < {ttc_med:.1f}s)"
    if miss < cp_m and t_close < cp_s and closing > cp_v:
        return f"Kinematic safety override (close pass {miss:.1f}m at {closing:.1f}m/s)"
    return f"Kinematic safety override (+{boost:.0f} pts over ML model {risk_model:.0f}%)"


class RiskExplainer:
    def __init__(self, model: Any, feature_cols: list[str] | None = None):
        self.model = model
        self.feature_cols = _model_feature_cols(model, feature_cols)
        self.is_torch = _is_torch_module(model)
        self.explainer = _build_explainer(model, self.feature_cols)

    def explain(self, events: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
        if events.empty:
            return pd.DataFrame(columns=["event_id", "primary_factor", "factors", "summary", "kinematic_override"])
        X = ensure_feature_columns(events, self.feature_cols)[self.feature_cols]
        sv = _normalize_shap_values(self.explainer.shap_values(X))     # (n_events, n_features), log-odds
        has_rm = "risk_model" in events.columns
        out = []
        for i, (_, ev) in enumerate(events.iterrows()):
            contrib = pd.Series(sv[i], index=self.feature_cols).sort_values(ascending=False)
            top = contrib[contrib > 0].head(top_k)
            reasons = [PHRASES.get(k, f"{k} ({{:.1f}})").format(X.iloc[i][k]) for k in top.index]

            risk_val = float(ev.get("risk_peak", ev.get("risk", 0.0)))
            rm_val = float(ev["risk_model"]) if has_rm and pd.notna(ev["risk_model"]) else None
            boost = (risk_val - rm_val) if rm_val is not None else 0.0
            override = bool(rm_val is not None and boost >= 5.0)
            if override:
                reasons.append(_kinematic_override_reason(ev, boost, rm_val))
            elif rm_val is not None and boost <= -5.0:
                reasons.append(f"score capped by kinematic rules ({-boost:.0f} pts below ML model {rm_val:.0f}%)")

            primary = top.index[0] if len(top) else ("kinematic_override" if override else "")
            if override and (not len(top) or boost >= 25.0):
                primary = "kinematic_override"

            level = ev.get("risk_level")
            level = level if isinstance(level, str) and level else risk_tier(risk_val)
            ctype = str(ev.get("conflict_type") or "conflict").replace("_", " ")
            summary = f"{level.capitalize()} risk {risk_val:.0f}% ({ctype}): " + ", ".join(reasons)
            out.append({
                "event_id": ev.get("event_id", i),
                "primary_factor": primary,
                "factors": dict(top.round(3)),
                "summary": summary,
                "kinematic_override": override,
            })
        return pd.DataFrame(out)

    def explain_event(self, event: pd.Series | dict[str, Any], top_k: int = 3) -> dict[str, Any]:
        """Explain a single conflict event row and return the attribution dictionary."""
        df = pd.DataFrame([event])
        return self.explain(df, top_k=top_k).iloc[0].to_dict()


def full_contributions(
    model: Any,
    rows: pd.DataFrame,
    explainer: RiskExplainer | None = None,
) -> tuple[pd.DataFrame, float]:
    """Every feature's log-odds contribution (positive AND negative) for each row, plus the model's base value.

    Returns (contributions DataFrame with one column per feature, base_value). Contributions are in log-odds;
    base + sum(contributions) is the classifier's raw log-odds. The displayed score is calibrated and may be
    capped or raised by kinematic rules, so a waterfall chart does not end at it.
    """
    cols = explainer.feature_cols if explainer is not None else _model_feature_cols(model)
    ex = explainer.explainer if explainer is not None else _build_explainer(model, cols)
    if rows.empty:
        ev = np.ravel(ex.expected_value)
        base = float(ev[-1] if len(ev) > 1 else ev[0])
        return pd.DataFrame(columns=cols, index=rows.index, dtype=float), base
    X = ensure_feature_columns(rows, cols)[cols]
    sv = _normalize_shap_values(ex.shap_values(X))
    ev = np.ravel(ex.expected_value)
    base = float(ev[-1] if len(ev) > 1 else ev[0])
    return pd.DataFrame(sv, columns=cols, index=rows.index), base


def global_importance(model: Any, rows: pd.DataFrame) -> pd.Series:
    """Mean |attribution| per feature over `rows`: which inputs drive the risk score overall."""
    contrib, _ = full_contributions(model, rows)
    return contrib.abs().mean().sort_values(ascending=False)
