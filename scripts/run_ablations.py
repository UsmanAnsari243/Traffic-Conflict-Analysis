# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproducible multi-axis ablation runner (dataset scale, model family, detector, 18-feature groups).

Writes `ablation_report.csv`, `ablation_report.json`, and `ablation_report.md` into
`ARTIFACT_DIR/evaluation/` (or `--out-dir`) without mutating canonical `evaluation/results/`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import best_threshold, event_eval, scores
from traffic_conflict.compute.colab_gpu import detect_gpu_profile, resolve_artifact_dir
from traffic_conflict.compute.experiment_tracker import ExperimentTracker
from traffic_conflict.risk.dataset import FEATURE_DIR, load_features
from traffic_conflict.risk.features import (
    EXTENDED_FEATURES,
    FEATURES,
    ensure_feature_columns,
)
from traffic_conflict.risk.gpu_trainer import (
    predict_proba,
    train_gpu_risk_model,
)
from traffic_conflict.risk.ground_truth import load_ground_truth
from traffic_conflict.risk.manifest import (
    classify_scene_provenance,
    compute_comprehensive_metrics,
)
from traffic_conflict.risk.scorer import MLScorer, _prior_shift, rule_score
from traffic_conflict.risk.temporal_model import (
    score_temporal_df,
    train_temporal_risk_model,
)
from traffic_conflict.simulation.sumo_runner import parse_ground_truth
from traffic_conflict.utils.config import (
    cfg,
    default_path,
    extra_train_scenes,
    get,
    scenes_for,
)

FEATURE_GROUPS: dict[str, list[str]] = {
    "ttc_1d_and_obb": ["ttc_capped", "ttc_obb_capped"],
    "distance": ["distance"],
    "speeds_and_braking": ["rel_speed", "closing_speed", "speed_max", "drac", "psd", "max_decel", "accel_min"],
    "direction_and_lateral": ["heading_diff", "lateral_closing", "abs_lat"],
    "temporal_derivatives": ["dttc_dt", "closing_trend"],
    "road_context_and_vru": ["density", "in_zone", "vru_involved"],
}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extra_scenes_for(seed_key: str, fdir: Path) -> list[str]:
    s = cfg("splits")
    extra_sc = s.get("extra_train_scenarios") or []
    seeds = s.get(seed_key) or []
    return [f"{sc}_s{sd}" for sc in extra_sc for sd in seeds if (fdir / f"{sc}_s{sd}.parquet").exists()]


def _load_gt_any(sc: str) -> pd.DataFrame:
    gt = load_ground_truth(sc)
    if gt is not None:
        return gt
    sim_dir = default_path("raw_simulation", "data/raw/simulation") or (ROOT / "data/raw/simulation")
    ssm = sim_dir / f"{sc}.ssm.xml"
    coll = sim_dir / f"{sc}.collisions.xml"
    return parse_ground_truth(str(ssm), str(coll), sc) if ssm.exists() else pd.DataFrame()


def _load_dir_parquets(dirs: list[Path]) -> tuple[list[pd.DataFrame], list[pd.DataFrame], list[pd.DataFrame]]:
    """Load real-world parquet scenes from directories using deterministic 70/15/15 scene split."""
    all_dfs: list[pd.DataFrame] = []
    for d in dirs:
        if not d.is_dir():
            continue
        for pq in sorted(d.glob("*.parquet")):
            df = pd.read_parquet(pq)
            if not df.empty and "label" in df.columns:
                df = ensure_feature_columns(df, EXTENDED_FEATURES, copy=False)
                if "label_ssm" not in df.columns:
                    df["label_ssm"] = df["label"]
                all_dfs.append(df)
    if not all_dfs:
        return [], [], []
    if len(all_dfs) == 1:
        return all_dfs, [], []
    if len(all_dfs) == 2:
        return [all_dfs[0]], [all_dfs[1]], []
    n_va = max(1, len(all_dfs) // 5)
    n_te = max(1, len(all_dfs) // 5)
    return all_dfs[: len(all_dfs) - n_va - n_te], all_dfs[len(all_dfs) - n_va - n_te : len(all_dfs) - n_te], all_dfs[len(all_dfs) - n_te :]


def _downsample_negatives(df: pd.DataFrame, label_col: str, neg_frac: float = 0.05, max_rows: int = 200_000) -> tuple[pd.DataFrame, float]:
    if len(df) <= max_rows:
        return df, 1.0
    is_pos = df[label_col].to_numpy() == 1
    n_neg_tot = int((~is_pos).sum())
    keep = is_pos | (np.random.default_rng(0).random(len(df)) < float(neg_frac))
    n_neg_kept = int((keep & ~is_pos).sum())
    keep_rate = float(n_neg_kept / max(n_neg_tot, 1)) if n_neg_tot > 0 else 1.0
    return df.loc[keep].reset_index(drop=True), keep_rate


def _evaluate_predictions(
    name: str,
    axis: str,
    va: pd.DataFrame,
    te: pd.DataFrame,
    s_va: np.ndarray,
    s_te: np.ndarray,
    gt: pd.DataFrame,
    minutes: float,
    label_col: str,
    latency_ms: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    y_va = va[label_col].to_numpy(dtype=int)
    y_te = te[label_col].to_numpy(dtype=int)
    thr = best_threshold(y_va, s_va) if len(np.unique(y_va)) > 1 else 30.0
    comp = compute_comprehensive_metrics(y_te, s_te, threshold=thr)
    m_sc = scores(y_te, s_te >= thr, s_te) if len(np.unique(y_te)) > 1 else {"pr_auc": comp["pr_auc"]}
    if not gt.empty and {"scene_id", "pair_id"} <= set(te.columns):
        ev = event_eval(te, s_te >= thr, gt, max(minutes, 1e-3), get("risk", "ground_truth", "lookback_s", default=5.0))
    else:
        ev = {
            "event_recall": None,
            "event_precision": None,
            "false_alarms_per_min": None,
            "median_lead_s": None,
            "caught_1s_early": None,
        }
    row: dict[str, Any] = {
        "variant": name,
        "axis": axis,
        "threshold": round(float(thr), 2),
        "pr_auc": round(float(m_sc.get("pr_auc", comp["pr_auc"])), 4),
        "roc_auc": round(float(comp["roc_auc"]), 4),
        "f1": round(float(comp["f1"]), 4),
        "precision": round(float(comp["precision"]), 4),
        "recall": round(float(comp["recall"]), 4),
        "ece": round(float(comp["ece"]), 4),
        "brier_score": round(float(comp["brier_score"]), 4),
        "event_recall": round(float(ev["event_recall"]), 4) if ev["event_recall"] is not None else None,
        "event_precision": (
            round(float(ev["event_precision"]), 4)
            if ev["event_precision"] is not None and not np.isnan(ev["event_precision"])
            else None
        ),
        "false_alarms_per_min": (
            round(float(ev["false_alarms_per_min"]), 4)
            if ev["false_alarms_per_min"] is not None and not np.isnan(ev["false_alarms_per_min"])
            else None
        ),
        "median_lead_s": (
            round(float(ev["median_lead_s"]), 4)
            if ev["median_lead_s"] is not None and not np.isnan(ev["median_lead_s"])
            else None
        ),
        "latency_ms": round(float(latency_ms), 4),
        "train_rows": extra.get("train_rows") if extra else None,
        "test_rows": len(te),
        "notes": extra.get("notes", "") if extra else "",
    }
    return row


def _eval_tabular_estimator(
    name: str,
    axis: str,
    estimator,
    cols: list[str],
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    gt: pd.DataFrame,
    minutes: float,
    label_col: str,
    *,
    max_rows: int = 200_000,
) -> dict[str, Any]:
    sample, keep_rate = _downsample_negatives(tr, label_col, max_rows=max_rows)
    estimator.fit(sample[cols], sample[label_col].to_numpy(dtype=int))
    raw_va = _prior_shift(estimator.predict_proba(va[cols])[:, 1], keep_rate)
    t0 = time.perf_counter()
    raw_te = _prior_shift(estimator.predict_proba(te[cols])[:, 1], keep_rate)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if len(np.unique(va[label_col])) > 1:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_va, va[label_col])
        p_va = 0.88 * iso.predict(raw_va) + 0.12 * raw_va
        p_te = 0.88 * iso.predict(raw_te) + 0.12 * raw_te
    else:
        p_va, p_te = raw_va, raw_te
    return _evaluate_predictions(
        name, axis, va, te, 100.0 * p_va, 100.0 * p_te, gt, minutes, label_col, latency_ms,
        extra={"train_rows": len(tr)},
    )


def _eval_detector_ablation(
    corpus_manifest: dict[str, Any] | None,
    *,
    models_det_dir: Path,
    imgsz: int = 640,
) -> list[dict[str, Any]]:
    """Evaluate yolo26s.pt vs traffic_sota.pt when weights and a validation data.yaml exist."""
    yamls = (corpus_manifest or {}).get("detector_data_yamls") or {}
    val_yaml = next((Path(v) for v in yamls.values() if Path(v).is_file()), None)
    if val_yaml is None:
        cand = ROOT / "data" / "datasets" / "traffic_kitti" / "data.yaml"
        if cand.is_file():
            val_yaml = cand

    rows: list[dict[str, Any]] = []
    for det_name in ("yolo26s.pt", "traffic_sota.pt"):
        w_path = models_det_dir / det_name
        if not w_path.is_file() or val_yaml is None:
            rows.append({
                "variant": f"detector: {det_name}",
                "axis": "detector",
                "map50": None,
                "map50_95": None,
                "latency_ms": None,
                "notes": "skipped_missing_weights_or_data_yaml",
            })
            continue
        try:
            from ultralytics import YOLO

            model = YOLO(str(w_path))
            t0 = time.perf_counter()
            res = model.val(data=str(val_yaml), imgsz=int(imgsz), verbose=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            box = getattr(res, "box", None)
            rows.append({
                "variant": f"detector: {det_name}",
                "axis": "detector",
                "map50": round(float(getattr(box, "map50", 0.0) or 0.0), 4),
                "map50_95": round(float(getattr(box, "map", 0.0) or 0.0), 4),
                "latency_ms": round(dt_ms, 2),
                "notes": f"validated on {val_yaml.name}",
            })
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            rows.append({
                "variant": f"detector: {det_name}",
                "axis": "detector",
                "map50": None,
                "map50_95": None,
                "latency_ms": None,
                "notes": f"eval_error:{exc}",
            })
    return rows


def _render_markdown_report(
    rows: list[dict[str, Any]],
    det_rows: list[dict[str, Any]],
    meta: dict[str, Any],
) -> str:
    lines = [
        "# Multi-Source Traffic Conflict Ablation Report",
        "",
        f"- **Generated (UTC):** {meta['generated_at_utc']}",
        f"- **Usage Scope:** `{meta['usage_scope']}` (`commercial_use_allowed={meta['commercial_use_allowed']}`)",
        f"- **Corpus Manifest SHA-256:** `{meta.get('dataset_manifest_sha256') or 'none'}`",
        f"- **GPU Profile:** `{meta['gpu_profile'].get('tier', 'cpu')}` ({meta['gpu_profile'].get('precision', 'float32')})",
        "",
        "## Risk Model, Dataset Scale & Feature Group Ablations",
        "",
        "| Variant | Axis | PR-AUC | ROC-AUC | F1 | ECE | Brier | Event Recall | FA/min | Lead (s) | Latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(v: Any, digits: int = 4) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.{digits}f}"
        return str(v)

    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['axis']} | {_fmt(r.get('pr_auc'))} | {_fmt(r.get('roc_auc'))} | "
            f"{_fmt(r.get('f1'))} | {_fmt(r.get('ece'))} | {_fmt(r.get('brier_score'))} | "
            f"{_fmt(r.get('event_recall'))} | {_fmt(r.get('false_alarms_per_min'))} | "
            f"{_fmt(r.get('median_lead_s'), 2)} | {_fmt(r.get('latency_ms'), 2)} |"
        )

    lines.extend([
        "",
        "## Detector Ablation (`yolo26s.pt` vs `traffic_sota.pt`)",
        "",
        "| Variant | mAP@50 | mAP@50:95 | Latency (ms) | Notes |",
        "|---|---:|---:|---:|---|",
    ])
    for dr in det_rows:
        lines.append(
            f"| {dr['variant']} | {_fmt(dr.get('map50'))} | {_fmt(dr.get('map50_95'))} | "
            f"{_fmt(dr.get('latency_ms'), 2)} | {dr.get('notes', '')} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run reproducible dataset scale, model architecture, detector, and feature ablations.")
    ap.add_argument("--corpus-manifest", type=str, default=None, help="Optional corpus_manifest.json for multi-source scale ablation")
    ap.add_argument("--feature-dir", type=str, default=None, help="Override SUMO/feature parquet directory")
    ap.add_argument("--real-dir", type=Path, action="append", default=None, help="Optional real trajectory parquet directories (e.g. data/real/ngsim)")
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory (defaults to ARTIFACT_DIR/evaluation)")
    ap.add_argument("--include-extra", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--include-detector", action="store_true", help="Run detector validation comparison if weights & data.yaml exist")
    ap.add_argument("--epochs", type=int, default=6, help="Epochs for MLP and TemporalRiskModel ablations")
    ap.add_argument("--seq-len", type=int, default=10, help="Causal window length for TemporalRiskModel")
    ap.add_argument("--fast", action="store_true", help="Fast verification mode (fewer epochs / small sample caps)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    art_dir = resolve_artifact_dir()
    out_dir = Path(args.out_dir) if args.out_dir else (art_dir / "evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    fdir = Path(args.feature_dir) if args.feature_dir else (default_path("features", "data/processed/features/scenes") or FEATURE_DIR)
    models_risk_dir = default_path("models_risk", "models/risk") or (ROOT / "models/risk")
    models_det_dir = default_path("models_detector", "models/detector") or (ROOT / "models/detector")

    tr_scenes = list(scenes_for("train"))
    va_scenes = list(scenes_for("val"))
    te_scenes = list(scenes_for("test"))
    if args.include_extra:
        tr_scenes += [s for s in extra_train_scenes() if (fdir / f"{s}.parquet").exists()]
        va_scenes += _extra_scenes_for("extra_val_seeds", fdir)
        te_scenes += _extra_scenes_for("extra_test_seeds", fdir)

    tr_sumo = ensure_feature_columns(load_features(tr_scenes, feature_dir=fdir), EXTENDED_FEATURES, copy=False)
    va_sumo = ensure_feature_columns(load_features(va_scenes, feature_dir=fdir), EXTENDED_FEATURES, copy=False)
    te_sumo = ensure_feature_columns(load_features(te_scenes, feature_dir=fdir), EXTENDED_FEATURES, copy=False)
    label_col = "label_ssm" if "label_ssm" in te_sumo.columns else "label"
    for df in (tr_sumo, va_sumo, te_sumo):
        if "label_ssm" not in df.columns:
            df["label_ssm"] = df["label"]

    gt = pd.concat([_load_gt_any(s) for s in te_scenes], ignore_index=True)
    if gt.empty or "scene_id" not in gt.columns:
        gt = pd.DataFrame(columns=["scene_id", "pair_id", "t_crit", "measure"])
    minutes = len(te_scenes) * get("simulation", "end_s", default=300) / 60.0

    # Real benchmark dirs (NGSIM + Songdo) — only auto-discover when --feature-dir is not overridden
    real_dirs = [Path(p) for p in (args.real_dir or [])]
    if not real_dirs and not args.feature_dir:
        for cand in (ROOT / "data/real/ngsim", ROOT / "data/real/zenodo"):
            if cand.is_dir():
                real_dirs.append(cand)
    r_tr, r_va, r_te = _load_dir_parquets(real_dirs)

    corpus_manifest: dict[str, Any] | None = None
    corpus_manifest_sha: str | None = None
    usage_scope = "agpl_commercial_clean"
    commercial_ok = True
    c_tr, c_va, c_te = [], [], []
    if args.corpus_manifest:
        cm_path = Path(args.corpus_manifest)
        if not cm_path.is_file():
            raise FileNotFoundError(f"Corpus manifest not found: {cm_path}")
        corpus_manifest_sha = _sha256(cm_path)
        corpus_manifest = json.loads(cm_path.read_text(encoding="utf-8"))
        usage_scope = str(corpus_manifest.get("usage_scope") or "non_commercial_research")
        commercial_ok = bool(corpus_manifest.get("commercial_use_allowed", False))
        cm_dirs = [Path(d) for d in (corpus_manifest.get("trajectory_feature_dirs") or []) if Path(d).is_dir()]
        cm_splits = corpus_manifest.get("splits") or {}

        def _load_cm(scene_ids: list[str]) -> list[pd.DataFrame]:
            parts: list[pd.DataFrame] = []
            for sid in scene_ids:
                for d in cm_dirs:
                    pq = d / f"{sid}.parquet"
                    if pq.is_file():
                        df_c = ensure_feature_columns(pd.read_parquet(pq), EXTENDED_FEATURES, copy=False)
                        if not df_c.empty and "label" in df_c.columns:
                            if "label_ssm" not in df_c.columns:
                                df_c["label_ssm"] = df_c["label"]
                            parts.append(df_c)
                        break
            return parts

        c_tr = _load_cm(list(cm_splits.get("train") or []))
        c_va = _load_cm(list(cm_splits.get("val") or []))
        c_te = _load_cm(list(cm_splits.get("test") or []))

    # Full evaluation split (SUMO + any staged corpus)
    tr_full = pd.concat([tr_sumo, *r_tr, *c_tr], ignore_index=True)
    va_full = pd.concat([va_sumo, *r_va, *c_va], ignore_index=True)
    te_full = pd.concat([te_sumo, *r_te, *c_te], ignore_index=True)

    epochs = 2 if args.fast else max(2, int(args.epochs))
    max_fit_rows = 4000 if args.fast else 200_000
    report_rows: list[dict[str, Any]] = []

    # 1. Existing Baselines (Rule-based + archived/deployed artifacts)
    rs_va = rule_score(va_full).to_numpy(dtype=float)
    t1 = time.perf_counter()
    rs_te = rule_score(te_full).to_numpy(dtype=float)
    rule_lat = (time.perf_counter() - t1) * 1000.0
    report_rows.append(_evaluate_predictions(
        "Baseline: Rule-based", "baseline", va_full, te_full, rs_va, rs_te, gt, minutes, label_col, rule_lat
    ))

    baseline_candidates = [
        ("Baseline: Legacy synthetic", models_risk_dir / "legacy_synthetic_2026_gbm.joblib"),
        ("Baseline: gbm.joblib (678-test)", models_risk_dir / "gbm.joblib"),
        ("Baseline: mlp_gpu.pt (678-test)", models_risk_dir / "mlp_gpu.pt"),
    ]
    for b_name, b_path in baseline_candidates:
        if not b_path.is_file():
            continue
        try:
            sc = MLScorer.load(b_path)
            if len(sc.feature_cols) != len(EXTENDED_FEATURES) and "Legacy" in b_name:
                pass  # MLScorer handles 11-feature legacy artifact via feature_cols
            s_va = sc.score(va_full)
            tb = time.perf_counter()
            s_te = sc.score(te_full)
            lat = (time.perf_counter() - tb) * 1000.0
            report_rows.append(_evaluate_predictions(
                b_name, "baseline", va_full, te_full, s_va, s_te, gt, minutes, label_col, lat
            ))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as exc:
            report_rows.append({
                "variant": b_name,
                "axis": "baseline",
                "notes": f"skipped:{exc}",
            })

    # 2. Axis (a): Dataset Scale Ablation
    def _make_hist_gbm(max_iter: int = 150) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=max_iter, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=0.1, random_state=0
        )

    report_rows.append(_eval_tabular_estimator(
        "Scale: SUMO-only", "dataset_scale", _make_hist_gbm(120 if args.fast else 200),
        EXTENDED_FEATURES, tr_sumo, va_full, te_full, gt, minutes, label_col, max_rows=max_fit_rows
    ))
    if r_tr:
        tr_ng_zn = pd.concat([tr_sumo, *r_tr], ignore_index=True)
        report_rows.append(_eval_tabular_estimator(
            "Scale: SUMO+NGSIM+Songdo", "dataset_scale", _make_hist_gbm(120 if args.fast else 200),
            EXTENDED_FEATURES, tr_ng_zn, va_full, te_full, gt, minutes, label_col, max_rows=max_fit_rows
        ))
    if c_tr:
        report_rows.append(_eval_tabular_estimator(
            "Scale: Full Multi-Source", "dataset_scale", _make_hist_gbm(120 if args.fast else 200),
            EXTENDED_FEATURES, tr_full, va_full, te_full, gt, minutes, label_col, max_rows=max_fit_rows
        ))

    # 3. Axis (b): Model Architecture Ablation (HistGBM, LightGBM if installed, TabularRiskMLP, TemporalRiskModel)
    report_rows.append(_eval_tabular_estimator(
        "Arch: HistGBM (18 features)", "model_architecture", _make_hist_gbm(120 if args.fast else 200),
        EXTENDED_FEATURES, tr_full, va_full, te_full, gt, minutes, label_col, max_rows=max_fit_rows
    ))
    if importlib.util.find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier

        lgbm = LGBMClassifier(
            n_estimators=120 if args.fast else 250, max_depth=6, learning_rate=0.05,
            num_leaves=31, n_jobs=min(4, os.cpu_count() or 2), random_state=0, verbose=-1
        )
        report_rows.append(_eval_tabular_estimator(
            "Arch: LightGBM (18 features)", "model_architecture", lgbm,
            EXTENDED_FEATURES, tr_full, va_full, te_full, gt, minutes, label_col, max_rows=max_fit_rows
        ))

    # Train TabularRiskMLP on full split
    mlp_res = train_gpu_risk_model(
        tr_full, va_full,
        feature_cols=EXTENDED_FEATURES,
        label_col=label_col,
        artifact_dir=art_dir / "_ablation_mlp",
        epochs=epochs,
        resume=False,
        model_filename="ablation_mlp.pt",
    )
    mlp_va = 100.0 * predict_proba(mlp_res["model"], va_full, feature_cols=EXTENDED_FEATURES, device="cpu")
    t_mlp = time.perf_counter()
    mlp_te = 100.0 * predict_proba(mlp_res["model"], te_full, feature_cols=EXTENDED_FEATURES, device="cpu")
    mlp_lat = (time.perf_counter() - t_mlp) * 1000.0
    report_rows.append(_evaluate_predictions(
        "Arch: TabularRiskMLP", "model_architecture", va_full, te_full, mlp_va, mlp_te, gt, minutes, label_col, mlp_lat,
        extra={"train_rows": len(tr_full)},
    ))

    # Train TemporalRiskModel (causal GRU + attention)
    tmp_res = train_temporal_risk_model(
        tr_full, va_full,
        feature_cols=EXTENDED_FEATURES,
        label_col=label_col,
        seq_len=int(args.seq_len),
        artifact_dir=art_dir / "_ablation_temporal",
        epochs=epochs,
        resume=False,
        model_filename="ablation_temporal.pt",
        usage_scope=usage_scope,
    )
    tmp_va = score_temporal_df(tmp_res["model"], va_full, feature_cols=EXTENDED_FEATURES, iso=tmp_res.get("iso"), seq_len=int(args.seq_len))
    t_tmp = time.perf_counter()
    tmp_te = score_temporal_df(tmp_res["model"], te_full, feature_cols=EXTENDED_FEATURES, iso=tmp_res.get("iso"), seq_len=int(args.seq_len))
    tmp_lat = (time.perf_counter() - t_tmp) * 1000.0
    report_rows.append(_evaluate_predictions(
        "Arch: TemporalRiskModel (GRU)", "model_architecture", va_full, te_full, tmp_va, tmp_te, gt, minutes, label_col, tmp_lat,
        extra={"train_rows": len(tr_full)},
    ))

    # 4. Axis (d): 18-Feature Group Ablations
    report_rows.append(_eval_tabular_estimator(
        "Feature: all 18 (reference)", "feature_group", _make_hist_gbm(100 if args.fast else 150),
        EXTENDED_FEATURES, tr_full, va_full, te_full, gt, minutes, label_col, max_rows=max_fit_rows
    ))
    for grp_name, drop_cols in FEATURE_GROUPS.items():
        kept = [c for c in EXTENDED_FEATURES if c not in drop_cols]
        report_rows.append(_eval_tabular_estimator(
            f"Feature: without {grp_name}", "feature_group", _make_hist_gbm(100 if args.fast else 150),
            kept, tr_full, va_full, te_full, gt, minutes, label_col, max_rows=max_fit_rows
        ))
    report_rows.append(_eval_tabular_estimator(
        "Feature: base 11 only", "feature_group", _make_hist_gbm(100 if args.fast else 150),
        FEATURES, tr_full, va_full, te_full, gt, minutes, label_col, max_rows=max_fit_rows
    ))

    # 5. Axis (c): Detector Ablation (yolo26s.pt vs traffic_sota.pt)
    det_rows = (
        _eval_detector_ablation(corpus_manifest, models_det_dir=models_det_dir)
        if args.include_detector
        else [
            {
                "variant": f"detector: {name}",
                "axis": "detector",
                "map50": None,
                "map50_95": None,
                "latency_ms": None,
                "notes": "skipped (pass --include-detector with staged weights & data.yaml)",
            }
            for name in ("yolo26s.pt", "traffic_sota.pt")
        ]
    )

    gpu_profile = detect_gpu_profile()
    report_meta = {
        "schema_version": "1.0.0",
        "license": "AGPL-3.0",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "usage_scope": usage_scope,
        "commercial_use_allowed": commercial_ok,
        "dataset_manifest_sha256": corpus_manifest_sha,
        "gpu_profile": gpu_profile,
        "train_provenance_counts": {
            "synthetic_sumo_scenes": sum(1 for s in tr_scenes if classify_scene_provenance(s) == "synthetic_sumo"),
            "real_trajectory_scenes": len(r_tr) + len(c_tr),
        },
    }

    csv_path = out_dir / "ablation_report.csv"
    json_path = out_dir / "ablation_report.json"
    md_path = out_dir / "ablation_report.md"

    pd.DataFrame(report_rows).to_csv(csv_path, index=False)
    json_payload = {
        **report_meta,
        "rows": report_rows,
        "detector_rows": det_rows,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown_report(report_rows, det_rows, report_meta), encoding="utf-8")

    # Log best architecture run to ExperimentTracker
    arch_rows = [r for r in report_rows if r.get("axis") == "model_architecture" and r.get("pr_auc") is not None]
    if arch_rows and (os.environ.get("ARTIFACT_DIR", "").strip() or os.environ.get("TCA_DB_PATH", "").strip()):
        best_arch = max(arch_rows, key=lambda r: float(r["pr_auc"]))
        try:
            ExperimentTracker(artifact_dir=art_dir).log_run(
                model_type="ablation_suite",
                metrics={
                    "pr_auc": best_arch.get("pr_auc"),
                    "roc_auc": best_arch.get("roc_auc"),
                    "f1": best_arch.get("f1"),
                    "ece": best_arch.get("ece"),
                    "brier_score": best_arch.get("brier_score"),
                    "event_recall": best_arch.get("event_recall"),
                    "event_precision": best_arch.get("event_precision"),
                    "false_alarms_per_min": best_arch.get("false_alarms_per_min"),
                    "median_lead_s": best_arch.get("median_lead_s"),
                    "latency_ms": best_arch.get("latency_ms"),
                },
                dataset_manifest_sha256=corpus_manifest_sha,
                config={"epochs": epochs, "seq_len": int(args.seq_len), "fast": bool(args.fast)},
                gpu_profile=gpu_profile,
                usage_scope=usage_scope,
                artifact_path=json_path,
            )
        except (OSError, sqlite3.Error, ValueError, TypeError, RuntimeError) as exc:
            print(f"[warn] experiment tracking skipped: {exc}")

    print(f"[ablations] wrote {csv_path}, {json_path}, {md_path} ({len(report_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
