# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Frame-level and event-level dashcam anomaly evaluation (DoTA / DAD / CCD)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from ..risk.manifest import compute_ece


def load_dashcam_events(path: str | Path) -> pd.DataFrame:
    """Load canonical dashcam_events.parquet (or CSV) ground-truth anomaly metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dashcam events file not found: {p}")
    df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_parquet(p)
    required = {"clip_id", "fps", "num_frames", "anomaly_start_frame", "anomaly_end_frame", "anomaly_start_s"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dashcam events table missing required columns: {missing}")
    return df


def _count_refractory_crossings(times_s: np.ndarray, alerts: np.ndarray, refractory_s: float) -> int:
    """Count distinct alert episodes using a refractory merge window (`refractory_s`)."""
    if len(times_s) == 0 or not np.any(alerts):
        return 0
    order = np.argsort(times_s, kind="mergesort")
    t_sorted = times_s[order]
    a_sorted = alerts[order]
    count = 0
    last_fire_t = -float("inf")
    in_active = False
    for t_val, is_hot in zip(t_sorted, a_sorted, strict=True):
        if is_hot:
            if (not in_active) and (t_val - last_fire_t > float(refractory_s)):
                count += 1
                last_fire_t = float(t_val)
                in_active = True
        else:
            if t_val - last_fire_t > float(refractory_s):
                in_active = False
    return count


def _safe_finite_float(val: Any, default: float) -> float:
    if val is None or pd.isna(val):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _safe_finite_int(val: Any, default: int) -> int:
    if val is None or pd.isna(val):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return int(num) if math.isfinite(num) else default


def _normalize_predictions(
    events_df: pd.DataFrame,
    preds_df: pd.DataFrame,
) -> pd.DataFrame:
    if preds_df is None or preds_df.empty:
        return pd.DataFrame(columns=["clip_id", "t_s", "risk_score"])

    p = preds_df.copy()
    if "clip_id" not in p.columns:
        raise ValueError("Predictions dataframe must contain 'clip_id'")
    if "risk_score" not in p.columns:
        for alt in ("score", "prob", "y_prob", "risk"):
            if alt in p.columns:
                p["risk_score"] = p[alt]
                break
        else:
            raise ValueError("Predictions dataframe must contain 'risk_score'")

    p["clip_id"] = p["clip_id"].astype(str)
    if "t_s" not in p.columns:
        if "t" in p.columns:
            p["t_s"] = pd.to_numeric(p["t"], errors="coerce")
        elif "frame" in p.columns:
            fps_map = {}
            for _, r in events_df.iterrows():
                fps_val = _safe_finite_float(r.get("fps"), 0.0)
                if fps_val > 0.0:
                    fps_map[str(r["clip_id"])] = max(fps_val, 1e-3)
            fps_series = p["clip_id"].map(fps_map).fillna(10.0)
            p["t_s"] = pd.to_numeric(p["frame"], errors="coerce") / fps_series
        else:
            raise ValueError("Predictions dataframe must contain 't_s' (or 't' / 'frame')")
    else:
        p["t_s"] = pd.to_numeric(p["t_s"], errors="coerce")

    p["risk_score"] = pd.to_numeric(p["risk_score"], errors="coerce").fillna(0.0)
    p = p.dropna(subset=["t_s"]).sort_values(["clip_id", "t_s"], kind="mergesort").reset_index(drop=True)
    return p


def evaluate_dashcam_events(
    events_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    *,
    threshold: float = 30.0,
    lead_window_s: float = 2.0,
    refractory_s: float = 3.0,
    pre_onset_buffer_s: float = 5.0,
) -> dict[str, Any]:
    """Evaluate frame-level predictions `(clip_id, t_s, risk_score)` against `dashcam_events.parquet`.

    - Positive episode window: `[max(0.0, anomaly_start_s - lead_window_s), anomaly_end_s]`.
    - `event_recall`: fraction of positive clips crossing `threshold` inside the positive episode window.
    - `median_lead_s` (`lead_time_s`): median `anomaly_start_s - first_alert_t_s` on detected positive clips.
    - `false_alarms_per_min`: distinct crossings (`refractory_s` merge) on normal clips + pre-onset frames
      `< anomaly_start_s - pre_onset_buffer_s`, normalized by total normal/pre-onset minutes.
    - Frame-level `pr_auc`, `roc_auc`, `f1`, `ece`, `brier_score` across `[anomaly_start_s, anomaly_end_s]`
      vs normal/pre-onset frames.
    """
    if events_df is None or events_df.empty:
        return {
            "clips_total": 0,
            "positive_clips": 0,
            "normal_clips": 0,
            "caught_clips": 0,
            "event_recall": 0.0,
            "event_precision": 0.0,
            "false_alarm_episodes": 0,
            "false_alarms_per_min": 0.0,
            "median_lead_s": None,
            "lead_time_s": None,
            "caught_1s_early": 0.0,
            "pr_auc": 0.0,
            "roc_auc": 0.5,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "ece": 0.0,
            "brier_score": 0.0,
            "threshold": float(threshold),
            "per_dataset": {},
            "per_scenario_type": {},
        }

    ev = events_df.copy()
    ev["clip_id"] = ev["clip_id"].astype(str)
    preds = _normalize_predictions(ev, predictions_df)

    # Determine score scale (0..100 vs 0..1)
    max_score = float(preds["risk_score"].max()) if not preds.empty else 0.0
    is_pct_scale = max_score > 1.0001 or float(threshold) > 1.0001

    preds_by_clip: dict[str, pd.DataFrame] = {
        str(cid): grp for cid, grp in preds.groupby("clip_id", sort=False)
    }

    pos_clips_total = 0
    normal_clips_total = 0
    caught_clips = 0
    lead_times: list[float] = []
    false_alarm_episodes = 0
    normal_preonset_seconds = 0.0

    frame_y_true: list[np.ndarray] = []
    frame_scores: list[np.ndarray] = []

    per_clip_records: list[dict[str, Any]] = []

    for _, row in ev.iterrows():
        cid = str(row["clip_id"])
        fps_val = _safe_finite_float(row.get("fps"), 10.0)
        fps = max(fps_val if fps_val > 0.0 else 10.0, 1e-3)
        num_frames = max(_safe_finite_int(row.get("num_frames"), 0), 0)
        clip_dur_s = float(num_frames) / fps if num_frames > 0 else 0.0

        start_f = _safe_finite_int(row.get("anomaly_start_frame"), -1)
        end_f = _safe_finite_int(row.get("anomaly_end_frame"), -1)
        start_s = _safe_finite_float(row.get("anomaly_start_s"), -1.0)
        is_positive = start_f >= 0 and start_s >= 0.0
        end_s = (
            float(end_f) / fps
            if end_f >= start_f and end_f >= 0
            else max(start_s, clip_dur_s)
        )

        clip_preds = preds_by_clip.get(cid)
        if clip_preds is None or clip_preds.empty:
            t_arr = np.zeros(0, dtype=float)
            s_arr = np.zeros(0, dtype=float)
        else:
            t_arr = clip_preds["t_s"].to_numpy(dtype=float)
            s_arr = clip_preds["risk_score"].to_numpy(dtype=float)
            if clip_dur_s <= 0.0 and len(t_arr):
                clip_dur_s = float(np.max(t_arr) + (1.0 / fps))

        alert_arr = s_arr >= float(threshold)
        caught = False
        lead_s: float | None = None
        clip_fa = 0

        if is_positive:
            pos_clips_total += 1
            win_lo = max(0.0, start_s - float(lead_window_s))
            win_hi = max(win_lo, end_s)
            in_win = (t_arr >= win_lo) & (t_arr <= win_hi)
            if np.any(in_win & alert_arr):
                caught = True
                caught_clips += 1
                first_t = float(np.min(t_arr[in_win & alert_arr]))
                lead_s = start_s - first_t
                lead_times.append(lead_s)

            # Pre-onset normal evaluation region: t_s < anomaly_start_s - pre_onset_buffer_s
            pre_cutoff = start_s - float(pre_onset_buffer_s)
            if pre_cutoff > 0.0:
                normal_preonset_seconds += min(pre_cutoff, clip_dur_s)
                pre_mask = t_arr < pre_cutoff
                if np.any(pre_mask):
                    clip_fa = _count_refractory_crossings(t_arr[pre_mask], alert_arr[pre_mask], refractory_s)
                    false_alarm_episodes += clip_fa
                    frame_y_true.append(np.zeros(int(pre_mask.sum()), dtype=int))
                    frame_scores.append(s_arr[pre_mask])
            else:
                # Short clip fallback for frame-level negative sampling outside lead window
                short_neg_mask = t_arr < win_lo
                if np.any(short_neg_mask):
                    frame_y_true.append(np.zeros(int(short_neg_mask.sum()), dtype=int))
                    frame_scores.append(s_arr[short_neg_mask])

            # Positive frames strictly inside [anomaly_start_s, anomaly_end_s]
            anom_mask = (t_arr >= start_s) & (t_arr <= win_hi)
            if np.any(anom_mask):
                frame_y_true.append(np.ones(int(anom_mask.sum()), dtype=int))
                frame_scores.append(s_arr[anom_mask])
        else:
            normal_clips_total += 1
            normal_preonset_seconds += clip_dur_s
            if len(t_arr):
                clip_fa = _count_refractory_crossings(t_arr, alert_arr, refractory_s)
                false_alarm_episodes += clip_fa
                frame_y_true.append(np.zeros(len(t_arr), dtype=int))
                frame_scores.append(s_arr)

        per_clip_records.append({
            "clip_id": cid,
            "dataset": str(row.get("dataset") or "unknown"),
            "scenario_type": str(row.get("scenario_type") or "unknown"),
            "is_positive": is_positive,
            "caught": caught,
            "lead_time_s": lead_s,
            "false_alarms": clip_fa,
        })

    normal_minutes = max(normal_preonset_seconds / 60.0, 1e-6)
    fa_per_min = float(false_alarm_episodes / normal_minutes) if normal_preonset_seconds > 0.0 else 0.0
    event_recall = float(caught_clips / max(pos_clips_total, 1)) if pos_clips_total > 0 else 0.0
    event_precision = (
        float(caught_clips / max(caught_clips + false_alarm_episodes, 1))
        if (caught_clips + false_alarm_episodes) > 0
        else 0.0
    )
    median_lead = float(np.median(lead_times)) if lead_times else None
    caught_1s_early = (
        float(sum(1 for x in lead_times if x >= 1.0) / max(pos_clips_total, 1))
        if pos_clips_total > 0
        else 0.0
    )

    if frame_y_true:
        y_all = np.concatenate(frame_y_true)
        s_all = np.concatenate(frame_scores)
        prob_01 = np.clip(s_all / 100.0 if is_pct_scale else s_all, 0.0, 1.0)
        pred_all = (s_all >= float(threshold)).astype(int)
        _tn, fp, fn, tp = confusion_matrix(y_all, pred_all, labels=[0, 1]).ravel()
        prec = float(tp / max(tp + fp, 1))
        rec = float(tp / max(tp + fn, 1))
        f1 = float(2.0 * prec * rec / max(prec + rec, 1e-9))
        has_both = len(np.unique(y_all)) >= 2
        pr_auc = float(average_precision_score(y_all, prob_01)) if has_both else (1.0 if y_all.mean() == 1 else 0.0)
        roc_auc = float(roc_auc_score(y_all, prob_01)) if has_both else 0.5
        brier = float(brier_score_loss(y_all, prob_01))
        ece = float(compute_ece(y_all, prob_01, n_bins=10))
    else:
        prec = rec = f1 = pr_auc = brier = ece = 0.0
        roc_auc = 0.5

    clip_df = pd.DataFrame(per_clip_records)
    per_dataset: dict[str, dict[str, Any]] = {}
    if not clip_df.empty:
        for ds_name, grp in clip_df.groupby("dataset", sort=True):
            pos_g = grp[grp["is_positive"]]
            leads_g = [float(v) for v in pos_g["lead_time_s"].dropna().tolist()]
            per_dataset[str(ds_name)] = {
                "clips": len(grp),
                "positive_clips": len(pos_g),
                "caught_clips": int(pos_g["caught"].sum()) if len(pos_g) else 0,
                "event_recall": round(float(pos_g["caught"].mean()), 4) if len(pos_g) else 0.0,
                "median_lead_s": round(float(np.median(leads_g)), 4) if leads_g else None,
                "false_alarm_episodes": int(grp["false_alarms"].sum()),
            }

    per_scenario: dict[str, dict[str, Any]] = {}
    if not clip_df.empty:
        for sc_name, grp in clip_df.groupby("scenario_type", sort=True):
            pos_g = grp[grp["is_positive"]]
            leads_g = [float(v) for v in pos_g["lead_time_s"].dropna().tolist()]
            per_scenario[str(sc_name)] = {
                "clips": len(grp),
                "positive_clips": len(pos_g),
                "caught_clips": int(pos_g["caught"].sum()) if len(pos_g) else 0,
                "event_recall": round(float(pos_g["caught"].mean()), 4) if len(pos_g) else 0.0,
                "median_lead_s": round(float(np.median(leads_g)), 4) if leads_g else None,
            }

    return {
        "clips_total": len(ev),
        "positive_clips": int(pos_clips_total),
        "normal_clips": int(normal_clips_total),
        "caught_clips": int(caught_clips),
        "event_recall": round(event_recall, 4),
        "event_precision": round(event_precision, 4),
        "false_alarm_episodes": int(false_alarm_episodes),
        "false_alarms_per_min": round(fa_per_min, 4),
        "median_lead_s": round(median_lead, 4) if median_lead is not None else None,
        "lead_time_s": round(median_lead, 4) if median_lead is not None else None,
        "caught_1s_early": round(caught_1s_early, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "threshold": round(float(threshold), 4),
        "normal_preonset_minutes": round(normal_minutes, 4),
        "per_dataset": per_dataset,
        "per_scenario_type": per_scenario,
    }
