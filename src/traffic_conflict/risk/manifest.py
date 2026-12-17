"""Dataset Provenance & Manifest Manager, Scene-Leakage Validator, and Comprehensive Evaluation Metrics.

Explicitly distinguishes between:
  - ``"synthetic_sumo"``: SUMO microsimulation scenes in ``data/raw/simulation``
  - ``"real_world_trajectory"``: Real-world trajectory datasets (inD, highD, rounD, exiD, INTERACTION, ROCO, NGSIM, Songdo/Zenodo)
  - ``"real_world_video_eval"``: Real video clips in ``data/raw/videos``
  - ``"canonical_kinematic_benchmark"``: Deterministic analytical benchmark trajectories
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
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

from ..utils.config import ROOT, cfg, extra_train_scenes, scenes_for
from .dataset import FEATURE_DIR
from .features import EXTENDED_FEATURES, FEATURES

MANIFEST_DIR = ROOT / "data" / "manifests"
DEFAULT_MANIFEST_PATH = MANIFEST_DIR / "dataset_manifest.json"

REAL_TRAJECTORY_PREFIXES = (
    "ind_",
    "highd_",
    "round_",
    "exid_",
    "interaction_",
    "roco_",
    "ngsim_",
    "songdo_",
    "zenodo_",
    "av2_",
    "waymo_",
    "nuscenes_",
)


def classify_scene_provenance(scene_id: str) -> str:
    """Categorize a scene identifier by its true empirical or synthetic provenance."""
    s = str(scene_id).strip().lower()
    if s.startswith(REAL_TRAJECTORY_PREFIXES):
        return "real_world_trajectory"
    if s.startswith("benchmark_"):
        return "canonical_kinematic_benchmark"
    if s.startswith(("video_", "dashcam_", "cctv_")) or (ROOT / "data" / "raw" / "videos" / f"{scene_id}.mp4").exists():
        return "real_world_video_eval"
    return "synthetic_sumo"


def topology_of(scene: str) -> str:
    """The road network a scene was simulated on; the four base scenarios share urban_grid."""
    base = str(scene).rsplit("_s", 1)[0]
    return "urban_grid" if base in set(cfg("splits").get("scenarios") or []) else base


def topology_holdout_split(train, val, test, holdout: str) -> tuple[list[str], list[str], list[str]]:
    """Train and validate without one road network, and test only on it (every seed of it)."""
    kept_train = [s for s in train if topology_of(s) != holdout]
    kept_val = [s for s in val if topology_of(s) != holdout]
    held = [s for s in dict.fromkeys([*train, *val, *test]) if topology_of(s) == holdout]
    if not (kept_train and kept_val and held):
        raise ValueError(f"holding out {holdout!r} leaves train={len(kept_train)}, validation={len(kept_val)}, "
                         f"test={len(held)} scenes; each needs at least one")
    return kept_train, kept_val, held


def validate_scene_splits(
    train_scenes: list[str],
    val_scenes: list[str],
    test_scenes: list[str],
    demo_scenes: list[str] | None = None,
) -> dict[str, Any]:
    """Perform strict scene-level leakage checks across train, validation, test, and demo splits."""
    tr = set(map(str, train_scenes))
    va = set(map(str, val_scenes))
    te = set(map(str, test_scenes))
    de = set(map(str, demo_scenes or []))

    tr_va = sorted(tr & va)
    tr_te = sorted(tr & te)
    va_te = sorted(va & te)
    tr_de = sorted(tr & de)

    assert len(tr_va) == 0, f"Scene leakage detected between train and val splits: {tr_va}"
    assert len(tr_te) == 0, f"Scene leakage detected between train and test splits: {tr_te}"
    assert len(va_te) == 0, f"Scene leakage detected between val and test splits: {va_te}"
    assert len(tr_de) == 0, f"Scene leakage detected between train and demo splits: {tr_de}"

    return {
        "leakage_check_passed": True,
        "train_val_overlap": tr_va,
        "train_test_overlap": tr_te,
        "val_test_overlap": va_te,
        "train_demo_overlap": tr_de,
        "train_scene_count": len(tr),
        "val_scene_count": len(va),
        "test_scene_count": len(te),
        "demo_scene_count": len(de),
    }


def validate_feature_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Validate schema completeness and check for duplicate (scene_id, pair_id, frame) rows."""
    if df is None or df.empty:
        return {
            "total_rows": 0,
            "duplicate_rows": 0,
            "schema_valid": False,
            "missing_core_features": list(FEATURES),
        }

    missing_core = [c for c in FEATURES if c not in df.columns]
    missing_ext = [c for c in EXTENDED_FEATURES if c not in df.columns]

    key_cols = [c for c in ("scene_id", "pair_id", "frame") if c in df.columns]
    dup_count = int(df.duplicated(subset=key_cols).sum()) if len(key_cols) == 3 else 0

    return {
        "total_rows": len(df),
        "duplicate_rows": dup_count,
        "schema_valid": len(missing_core) == 0 and dup_count == 0,
        "missing_core_features": missing_core,
        "missing_extended_features": missing_ext,
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over ``n_bins`` equal-width probability bins in [0, 1]."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins[1:-1], right=True)
    ece = 0.0
    n = float(len(y))
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y[mask].mean())
            conf = float(p[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_comprehensive_metrics(
    y_true,
    y_prob,
    threshold: float = 30.0,
    scenes=None,
) -> dict[str, Any]:
    """Compute comprehensive classification, ranking, and calibration metrics.

    Parameters
    ----------
    y_true : array_like
        Ground-truth binary conflict labels (0 or 1).
    y_prob : array_like
        Predicted risk scores on [0, 100] or probabilities on [0, 1].
    threshold : float, default=30.0
        Decision threshold in the same scale as ``y_prob`` (e.g., 30.0 on 0-100 scale or 0.30 on 0-1 scale).
    scenes : array_like, optional
        Scene identifiers for per-scenario / per-topology breakdown.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``precision``, ``recall``, ``f1``, ``pr_auc``, ``roc_auc``,
        ``ece``, ``brier_score``, ``confusion_matrix`` (``tp``, ``fp``, ``tn``, ``fn``),
        and ``per_scenario`` breakdown.
    """
    y = np.asarray(y_true, dtype=int)
    scores_raw = np.asarray(y_prob, dtype=float)
    if len(y) == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "pr_auc": 0.0,
            "roc_auc": 0.0,
            "ece": 0.0,
            "brier_score": 0.0,
            "threshold": float(threshold),
            "confusion_matrix": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
            "per_scenario": {},
        }

    # Normalize probabilities to [0, 1] for Brier score and ECE while preserving threshold comparison
    is_pct_scale = (float(np.nanmax(scores_raw)) > 1.0001) or (float(threshold) > 1.0001)
    prob_01 = np.clip(scores_raw / 100.0 if is_pct_scale else scores_raw, 0.0, 1.0)
    pred = (scores_raw >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = float(tp / max(tp + fp, 1))
    rec = float(tp / max(tp + fn, 1))
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-9))

    has_both_classes = len(np.unique(y)) >= 2
    pr_auc = float(average_precision_score(y, prob_01)) if has_both_classes else (1.0 if y.mean() == 1 else 0.0)
    roc_auc = float(roc_auc_score(y, prob_01)) if has_both_classes else 0.5
    brier = float(brier_score_loss(y, prob_01))
    ece = compute_ece(y, prob_01, n_bins=10)

    per_scenario: dict[str, dict[str, Any]] = {}
    if scenes is not None:
        sc_series = pd.Series(scenes).astype(str).str.rsplit("_s", n=1).str[0]
        df_tmp = pd.DataFrame({"sc": sc_series.to_numpy(), "y": y, "p": prob_01, "pred": pred})
        for sc_name, grp in df_tmp.groupby("sc", sort=True):
            gy = grp["y"].to_numpy()
            gp = grp["p"].to_numpy()
            gpred = grp["pred"].to_numpy()
            g_tn, g_fp, g_fn, g_tp = confusion_matrix(gy, gpred, labels=[0, 1]).ravel()
            g_prec = float(g_tp / max(g_tp + g_fp, 1))
            g_rec = float(g_tp / max(g_tp + g_fn, 1))
            g_f1 = float(2.0 * g_prec * g_rec / max(g_prec + g_rec, 1e-9))
            g_both = len(np.unique(gy)) >= 2
            per_scenario[str(sc_name)] = {
                "rows": len(grp),
                "conflict_rate": round(float(gy.mean()), 4),
                "precision": round(g_prec, 4),
                "recall": round(g_rec, 4),
                "f1": round(g_f1, 4),
                "pr_auc": round(float(average_precision_score(gy, gp)) if g_both else 0.0, 4),
                "roc_auc": round(float(roc_auc_score(gy, gp)) if g_both else 0.5, 4),
                "brier_score": round(float(brier_score_loss(gy, gp)), 4),
                "ece": round(compute_ece(gy, gp, n_bins=10), 4),
                "tp": int(g_tp),
                "fp": int(g_fp),
                "tn": int(g_tn),
                "fn": int(g_fn),
                "provenance": classify_scene_provenance(str(sc_name)),
            }

    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "threshold": round(float(threshold), 3),
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        },
        "per_scenario": per_scenario,
    }


def build_dataset_manifest(
    train_scenes: list[str] | None = None,
    val_scenes: list[str] | None = None,
    test_scenes: list[str] | None = None,
    feature_dir: Path | None = None,
    out_path: Path | None = None,
    persist: bool = True,
    feature_semantics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scan cached feature parquets and real evaluation videos to build a Dataset Provenance Manifest.

    By default, write the result to the canonical manifest (or ``out_path``).
    Consumers that only need an in-memory report can set ``persist=False`` to
    avoid changing the training data snapshot as a side effect.
    """
    fdir = Path(feature_dir) if feature_dir is not None else FEATURE_DIR
    s_cfg = cfg("splits")
    ex_sc = s_cfg.get("extra_train_scenarios") or []

    if train_scenes is None:
        extra_tr = [s for s in extra_train_scenes() if (fdir / f"{s}.parquet").exists()]
        train_scenes = list(scenes_for("train")) + extra_tr
    if val_scenes is None:
        extra_va = [
            f"{sc}_s{sd}"
            for sc in ex_sc
            for sd in (s_cfg.get("extra_val_seeds") or [])
            if (fdir / f"{sc}_s{sd}.parquet").exists()
        ]
        val_scenes = list(scenes_for("val")) + extra_va
    if test_scenes is None:
        extra_te = [
            f"{sc}_s{sd}"
            for sc in ex_sc
            for sd in (s_cfg.get("extra_test_seeds") or [])
            if (fdir / f"{sc}_s{sd}.parquet").exists()
        ]
        test_scenes = list(scenes_for("test")) + extra_te

    demo_scenes: list[str] = []

    # Discover any ingested real-world trajectory parquet files in FEATURE_DIR
    all_parquets = sorted(p.stem for p in fdir.glob("*.parquet")) if fdir.exists() else []
    real_ingested = [s for s in all_parquets if classify_scene_provenance(s) == "real_world_trajectory"]
    for idx, rs in enumerate(real_ingested):
        if rs not in train_scenes and rs not in val_scenes and rs not in test_scenes:
            if len(real_ingested) >= 2 and idx % 5 == 4:
                val_scenes.append(rs)
            else:
                train_scenes.append(rs)

    split_validation = validate_scene_splits(train_scenes, val_scenes, test_scenes, demo_scenes)

    split_map: dict[str, str] = {}
    for s in train_scenes:
        split_map[s] = "train"
    for s in val_scenes:
        split_map[s] = "val"
    for s in test_scenes:
        split_map[s] = "test"
    for s in demo_scenes:
        split_map.setdefault(s, "demo")

    scene_records: list[dict[str, Any]] = []
    provenance_counts = {
        "synthetic_sumo": 0,
        "real_world_trajectory": 0,
        "real_world_video_eval": 0,
        "canonical_kinematic_benchmark": 0,
    }
    total_rows = 0
    total_duplicates = 0

    ordered_scenes = list(dict.fromkeys(train_scenes + val_scenes + test_scenes + demo_scenes + all_parquets))
    for sc in ordered_scenes:
        pq = fdir / f"{sc}.parquet"
        prov = classify_scene_provenance(sc)
        provenance_counts[prov] = provenance_counts.get(prov, 0) + 1
        rec: dict[str, Any] = {
            "scene_id": sc,
            "split": split_map.get(sc, "auxiliary"),
            "provenance": prov,
            "cached_parquet": pq.exists(),
        }
        if pq.exists():
            try:
                cols_to_read = ["scene_id", "pair_id", "frame", "label", "label_ssm"]
                df_sc = pd.read_parquet(pq, columns=cols_to_read)
                n_rows = len(df_sc)
                dups = int(df_sc.duplicated(subset=["scene_id", "pair_id", "frame"]).sum())
                rec["rows"] = n_rows
                rec["duplicate_rows"] = dups
                rec["conflict_rate_ttc"] = round(float(df_sc["label"].mean()), 5) if n_rows else 0.0
                rec["conflict_rate_ssm"] = round(float(df_sc["label_ssm"].mean()), 5) if n_rows else 0.0
                total_rows += n_rows
                total_duplicates += dups
            except (OSError, ValueError, KeyError):
                rec["rows"] = 0
                rec["duplicate_rows"] = 0
        else:
            rec["rows"] = 0
            rec["duplicate_rows"] = 0
        scene_records.append(rec)

    # Local clips are listed only in an in-memory report. A saved manifest is tracked and hashed, and
    # must not change with whatever (possibly private) files are in data/raw/videos on this machine.
    video_dir = ROOT / "data" / "raw" / "videos"
    real_videos: list[str] = []
    if not persist and video_dir.exists():
        for vp in sorted(video_dir.glob("*.mp4")):
            real_videos.append(vp.name)
            provenance_counts["real_world_video_eval"] += 1

    train_prov = [classify_scene_provenance(s) for s in train_scenes]
    n_syn_train = sum(1 for p in train_prov if p == "synthetic_sumo")
    n_real_train = sum(1 for p in train_prov if p == "real_world_trajectory")

    manifest = {
        "schema_version": "2.0.0",
        "license": "AGPL-3.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "data_provenance": (
            "hybrid_synthetic_and_real_trajectory"
            if n_real_train > 0
            else "synthetic_sumo_microsimulation_with_real_video_eval"
        ),
        "is_synthetic_only_training": bool(n_real_train == 0),
        "provenance_disclosure": (
            "All SUMO scenes (urban_grid, highway_cutin, rural_opposing, arterial_cross) are synthetic "
            "microsimulation trajectories generated by Eclipse SUMO. Real-world dashcam/traffic videos in "
            "data/raw/videos are evaluated strictly out-of-domain via YOLO+BoT-SORT+Kalman tracking and "
            "uncertainty-aware kinematic gating."
            if n_real_train == 0
            else f"Hybrid training set combining {n_syn_train} synthetic SUMO scenes and {n_real_train} real-world trajectory scenes."
        ),
        "synthetic_scene_count": int(provenance_counts["synthetic_sumo"]),
        "real_world_trajectory_scene_count": int(provenance_counts["real_world_trajectory"]),
        "real_world_video_eval_count": len(real_videos),
        "real_world_videos": real_videos,
        "train_synthetic_scene_count": int(n_syn_train),
        "train_real_world_scene_count": int(n_real_train),
        "total_cached_pair_rows": int(total_rows),
        "total_duplicate_rows": int(total_duplicates),
        "split_validation": split_validation,
        "splits": {
            "train": list(train_scenes),
            "val": list(val_scenes),
            "test": list(test_scenes),
        },
        "scenes": scene_records,
    }
    if feature_semantics is not None:
        manifest["feature_semantics"] = dict(feature_semantics)

    if persist:
        target_path = Path(out_path) if out_path is not None else DEFAULT_MANIFEST_PATH
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_evaluation_tables(out_dir: Path | str, *, exclude: tuple[str, ...] = ()) -> dict[str, str]:
    """Compute deterministic SHA-256 hashes for all evaluation CSV tables in ``out_dir``."""
    root = Path(out_dir)
    if not root.is_dir():
        return {}
    excluded = set(exclude)
    hashes: dict[str, str] = {}
    for csv_path in sorted(root.glob("*.csv"), key=lambda p: p.name):
        if csv_path.is_file() and csv_path.name not in excluded:
            hashes[csv_path.name] = _sha256_file(csv_path)
    return hashes


def verify_auxiliary_results(out_dir: Path | str, comp_metrics: dict[str, Any] | None = None) -> str:
    """Verify present evaluation CSVs against ``auxiliary_results_sha256`` in ``comprehensive_metrics.json``.

    Returns one of ``"verified_matched"``, ``"mismatch"``, or ``"unverified_historical_artifacts"``.
    """
    if not isinstance(comp_metrics, dict) or not comp_metrics:
        return "unverified_historical_artifacts"
    expected = comp_metrics.get("auxiliary_results_sha256")
    if not expected:
        expected = (comp_metrics.get("evaluation_run") or {}).get("auxiliary_results_sha256")
    if not isinstance(expected, dict) or not expected:
        return "unverified_historical_artifacts"

    actual = hash_evaluation_tables(out_dir)
    for name, exp_hash in expected.items():
        if actual.get(name) != exp_hash:
            return "mismatch"
    if any(name not in expected for name in actual):
        return "unverified_historical_artifacts"
    return "verified_matched"
