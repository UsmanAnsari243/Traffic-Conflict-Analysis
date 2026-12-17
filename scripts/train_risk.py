"""CLI: train the risk model on multi-topology + real-benchmark scenes, calibrate on disjoint val scenes, save model & metadata.

Scenes come from configs/splits.yaml plus optional real-world open benchmarks (NGSIM, Zenodo Songdo, inD, ROCO).
--label picks what 'conflict' means:
  label      TTC drops below 1.5 s within the next 2 s (computed by our code)
  label_ssm  SUMO's own surrogate-safety log flags the pair within the next 2 s (or TTC label on real benchmarks)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.compute.experiment_tracker import ExperimentTracker
from traffic_conflict.models.trust import record_created
from traffic_conflict.risk.annotations import audit_trajectory_quality
from traffic_conflict.risk.dataset import (
    FEATURE_DIR,
    build_scene_features,
    load_features,
)
from traffic_conflict.risk.features import (
    EXTENDED_FEATURES,
    FEATURES,
    ensure_feature_columns,
)
from traffic_conflict.risk.manifest import (
    build_dataset_manifest,
    classify_scene_provenance,
    compute_comprehensive_metrics,
    topology_holdout_split,
    validate_feature_dataframe,
    validate_scene_splits,
)
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.risk.temporal_model import (
    score_temporal_df,
    train_temporal_risk_model,
)
from traffic_conflict.trajectory.benchmark_adapter import (
    adapt_ind_highd,
    adapt_ngsim,
    adapt_roco,
    adapt_songdo,
)
from traffic_conflict.utils.config import (
    cfg,
    default_path,
    extra_train_scenes,
    scenes_for,
)
from traffic_conflict.utils.hashing import sha256_code_file

_SONGDO_SCENE_RE = re.compile(r"^(?:songdo|zenodo)_(\d{4}-\d{2}-\d{2})_([A-Za-z0-9]+)")
_NGSIM_SCENE_RE = re.compile(r"^ngsim_([a-z0-9\-]+?)(?:_seg\d+|_\d+)?$")


def _extra_scenes_for(seed_key: str) -> list[str]:
    s = cfg("splits")
    extra_sc = s.get("extra_train_scenarios") or []
    seeds = s.get(seed_key) or []
    return [f"{sc}_s{seed}" for sc in extra_sc for seed in seeds]


def _topology_group(scene_series: pd.Series) -> pd.Series:
    base = scene_series.astype(str).str.rsplit("_s", n=1).str[0]
    grid_set = set(cfg("splits").get("scenarios") or [])
    return base.where(~base.isin(grid_set), "urban_grid")


def _runtime_versions() -> dict[str, str | None]:
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "joblib", "lightgbm", "torch"):
        try:
            versions[package] = package_version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _stratified_weights(df: pd.DataFrame, max_boost: float = 6.0, vru_boost: float = 2.0) -> np.ndarray:
    """Balance supervision & calibration across road topologies and vulnerable road users (VRUs)."""
    if df.empty or "scene_id" not in df.columns:
        return np.ones(len(df), dtype=float)
    topo = _topology_group(df["scene_id"])
    counts = topo.value_counts()
    if len(counts) <= 1:
        w = np.ones(len(df), dtype=float)
    else:
        ref = float(counts.max())
        w_map = {k: min(max_boost, float(np.sqrt(ref / max(float(v), 1.0)))) for k, v in counts.items()}
        w = topo.map(w_map).to_numpy(dtype=float)
    if "vru_involved" in df.columns and vru_boost > 1.0:
        vru_m = pd.to_numeric(df["vru_involved"], errors="coerce").fillna(0).to_numpy() > 0.5
        w = np.where(vru_m, w * float(vru_boost), w)
    return w


def location_of_scene(scene_id: str, *, location_map: dict[str, str] | None = None) -> str:
    """Return canonical physical location/site key so segments from one highway/intersection never split."""
    sid = str(scene_id).strip()
    low = sid.lower()
    if location_map and sid in location_map and location_map[sid]:
        prefix = low.split("_", 1)[0]
        return f"{prefix}:{str(location_map[sid]).strip().lower()}"

    m_ng = _NGSIM_SCENE_RE.match(low)
    if m_ng:
        return f"ngsim:{m_ng.group(1)}"

    m_sg = _SONGDO_SCENE_RE.match(low)
    if m_sg:
        return f"songdo:{m_sg.group(2).lower()}"

    # Generic fallback: group by first two underscore tokens (e.g., ind_01, roco_siteA)
    parts = [p for p in low.split("_") if p]
    if len(parts) >= 2:
        return f"{parts[0]}:{parts[1]}"
    return low


def assign_location_disjoint_splits(
    scene_ids: list[str],
    *,
    location_map: dict[str, str] | None = None,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
) -> tuple[list[str], list[str], list[str]]:
    """Split scenes strictly at the physical-location level (zero cross-split location leakage)."""
    ordered = list(dict.fromkeys(str(s) for s in scene_ids))
    if not ordered:
        return [], [], []

    by_loc: dict[str, list[str]] = {}
    for sid in ordered:
        loc = location_of_scene(sid, location_map=location_map)
        by_loc.setdefault(loc, []).append(sid)

    locs = sorted(by_loc)
    n_locs = len(locs)
    if n_locs == 1:
        tr_locs, va_locs, te_locs = locs, [], []
    elif n_locs == 2:
        tr_locs, va_locs, te_locs = [locs[0]], [locs[1]], []
    else:
        n_val = max(1, round(n_locs * float(val_frac)))
        n_test = max(1, round(n_locs * float(test_frac)))
        while n_val + n_test >= n_locs:
            if n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break
        n_train = n_locs - n_val - n_test
        tr_locs = locs[:n_train]
        va_locs = locs[n_train : n_train + n_val]
        te_locs = locs[n_train + n_val :]

    tr = [s for loc in tr_locs for s in by_loc[loc]]
    va = [s for loc in va_locs for s in by_loc[loc]]
    te = [s for loc in te_locs for s in by_loc[loc]]

    validate_scene_splits(tr, va, te)
    tr_set = {location_of_scene(s, location_map=location_map) for s in tr}
    va_set = {location_of_scene(s, location_map=location_map) for s in va}
    te_set = {location_of_scene(s, location_map=location_map) for s in te}
    assert not (tr_set & va_set), f"Location leakage train/val: {tr_set & va_set}"
    assert not (tr_set & te_set), f"Location leakage train/test: {tr_set & te_set}"
    assert not (va_set & te_set), f"Location leakage val/test: {va_set & te_set}"
    return tr, va, te


def _load_real_directory(
    dir_path: Path,
    adapter_fn,
    prefix: str,
    default_fps: float = 25.0,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame], list[str]]:
    """Ingest real-world parquets or CSVs via location-disjoint splits; returns (train_parts, val_parts, test_scenes)."""
    if not dir_path.exists():
        print(f"[warn] directory {dir_path} does not exist; skipping {prefix} ingestion.")
        return [], [], []

    location_map: dict[str, str] = {}
    prov_path = dir_path / "provenance.json"
    if prov_path.is_file():
        try:
            prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
            if isinstance(prov_data.get("location_map"), dict):
                location_map = {str(k): str(v) for k, v in prov_data["location_map"].items()}
        except ValueError:
            pass

    # Prefer pre-staged feature parquets (skipping raw trajectories/ subdir)
    parquets = sorted(
        p for p in dir_path.glob("*.parquet")
        if p.is_file()
    )
    scene_frames: dict[str, pd.DataFrame] = {}
    if parquets:
        for pq in parquets:
            df = pd.read_parquet(pq)
            if df.empty or "label" not in df.columns:
                continue
            df = ensure_feature_columns(df, EXTENDED_FEATURES, copy=False)
            if "label_ssm" not in df.columns:
                df["label_ssm"] = df["label"]
            sid = str(df["scene_id"].iloc[0]) if "scene_id" in df.columns else pq.stem
            scene_frames[sid] = df
    else:
        csvs = sorted(dir_path.glob("*tracks*.csv")) or sorted(dir_path.rglob("*.csv"))
        if not csvs:
            print(f"[warn] no Parquet or CSV files found in {dir_path}; skipping {prefix} ingestion.")
            return [], [], []
        for csv_p in csvs:
            stem = csv_p.stem
            scene = stem if stem.lower().startswith(f"{prefix}_") else f"{prefix}_{stem}"
            raw = pd.read_csv(csv_p)
            traj = adapter_fn(raw, scene_id=scene, source_fps=default_fps, target_fps=10.0)
            if traj.empty:
                continue
            qa = audit_trajectory_quality(traj)
            if qa.get("valid") is False:
                print(f"[warn] skipping {csv_p.name} due to trajectory QA issues: {qa.get('issues')}")
                continue
            feats = build_scene_features(traj)
            if feats.empty:
                continue
            feats["label_ssm"] = feats["label"]
            scene_frames[scene] = feats

    if not scene_frames:
        return [], [], []

    tr_ids, va_ids, te_ids = assign_location_disjoint_splits(
        list(scene_frames.keys()),
        location_map=location_map,
    )
    tr_parts = [scene_frames[sid] for sid in tr_ids]
    va_parts = [scene_frames[sid] for sid in va_ids]
    for split_lbl, ids in (("train", tr_ids), ("val", va_ids), ("test", te_ids)):
        for sid in ids:
            df_s = scene_frames[sid]
            loc = location_of_scene(sid, location_map=location_map)
            print(f"  ingested real-world {sid} [{split_lbl}, loc={loc}]: {len(df_s):,} pair rows (pos={int(df_s['label'].sum())})")
    return tr_parts, va_parts, te_ids


def archive_previous_model(out_path: Path) -> Path | None:
    """Archive an existing risk model + .json metadata before overwriting."""
    if not out_path.is_file():
        return None
    meta_path = out_path.with_suffix(".json")
    is_legacy_synthetic = False
    if meta_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            is_legacy_synthetic = bool(old_meta.get("is_synthetic_only", False))
        except ValueError:
            pass

    legacy_candidate = out_path.with_name(f"legacy_synthetic_2026_{out_path.stem}{out_path.suffix}")
    if is_legacy_synthetic and not legacy_candidate.exists():
        backup_model = legacy_candidate
    else:
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup_model = out_path.with_name(f"{out_path.stem}_previous_{ts}{out_path.suffix}")

    shutil.copy2(out_path, backup_model)
    if meta_path.is_file():
        shutil.copy2(meta_path, backup_model.with_suffix(".json"))
    print(f"[archive] preserved previous model -> {backup_model}")
    return backup_model


def manifest_target(out_path: Path) -> Path | None:
    """None (the canonical manifest) only when training the canonical model."""
    canonical_gbm = (default_path("models_risk", "models/risk") / "gbm.joblib").resolve()
    if (ROOT / out_path).resolve() == canonical_gbm:
        return None
    return Path(out_path).with_suffix(".manifest.json")


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    models_risk_dir = default_path("models_risk", "models/risk")
    default_out = str((models_risk_dir / "gbm.joblib").relative_to(ROOT).as_posix()) if models_risk_dir.is_relative_to(ROOT) else str(models_risk_dir / "gbm.joblib")

    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="label", choices=["label", "label_ssm"])
    ap.add_argument("--out", default=default_out)
    ap.add_argument("--backend", default="auto", choices=["auto", "hist_gbm", "gbm", "lightgbm", "pytorch_mlp"])
    ap.add_argument("--model-type", default=None, choices=["gbm", "mlp_gpu", "temporal_gru"],
                    help="High-level model family selector: gbm, mlp_gpu, or temporal_gru (optional; preserves --backend defaults when omitted)")
    ap.add_argument("--corpus-manifest", type=str, default=None,
                    help="Optional corpus_manifest.json for multi-source corpus splits, feature directories, and usage_scope provenance")
    ap.add_argument("--epochs", type=int, default=12, help="Training epochs for temporal_gru / neural risk models")
    ap.add_argument("--seq-len", type=int, default=10, help="Causal sequence window length for temporal_gru")
    ap.add_argument("--resume", action="store_true", default=False,
                    help="Resume temporal_gru training from the latest checkpoint when available")
    ap.add_argument("--features", default="extended", choices=["extended", "core"])
    ap.add_argument("--include-extra", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ind-dir", type=str, default=None, help="optional directory of inD/highD track CSVs")
    ap.add_argument("--roco-dir", type=str, default=None, help="optional directory of ROCO/INTERACTION roundabout CSVs")
    ap.add_argument("--ngsim-dir", type=str, default=None, help="optional directory of staged NGSIM parquets/CSVs")
    ap.add_argument("--zenodo-dir", type=str, default=None, help="optional directory of staged Zenodo/Songdo parquets/CSVs")
    ap.add_argument("--real-benchmark", action="store_true", help="ingest real-world data from --ngsim-dir/--zenodo-dir/--ind-dir/--roco-dir or data/real/ & data/raw/")
    ap.add_argument("--archive-previous", action=argparse.BooleanOptionalAction, default=True,
                    help="archive existing model & .json metadata before overwriting (default: True)")
    ap.add_argument("--holdout-topology", default=None,
                    help="train without one road network and test only on it, e.g. highway_cutin (needs --out)")
    args = ap.parse_args(argv)

    if args.model_type == "mlp_gpu":
        args.backend = "pytorch_mlp"
        if args.out == default_out:
            args.out = str(Path(default_out).with_name("mlp_gpu.pt").as_posix())
    elif args.model_type == "temporal_gru":
        if args.out == default_out:
            args.out = str(Path(default_out).with_name("temporal_risk.pt").as_posix())
        elif Path(args.out).suffix.lower() not in (".pt", ".pth"):
            raise SystemExit("--model-type temporal_gru requires a .pt output path via --out")

    if args.backend == "pytorch_mlp" and args.out == default_out:
        args.out = str(Path(default_out).with_name("mlp_gpu.pt").as_posix())
    elif args.backend == "pytorch_mlp" and Path(args.out).suffix.lower() not in (".pt", ".pth"):
        raise SystemExit("--backend pytorch_mlp requires a .pt output path via --out")

    if args.holdout_topology and manifest_target(Path(args.out)) is None:
        raise SystemExit("--holdout-topology changes what the model is; give a new --out path")
    if args.corpus_manifest and manifest_target(Path(args.out)) is None:
        raise SystemExit("--corpus-manifest changes what the model is; give a new --out path")

    fdir = default_path("features", "data/processed/features/scenes") or FEATURE_DIR
    train_scenes = list(scenes_for("train"))
    val_scenes = list(scenes_for("val"))
    test_scenes = list(scenes_for("test"))

    extra_tr = [s for s in extra_train_scenes() if (fdir / f"{s}.parquet").exists()] if args.include_extra else []
    extra_va = [s for s in _extra_scenes_for("extra_val_seeds") if (fdir / f"{s}.parquet").exists()] if args.include_extra else []
    extra_te = [s for s in _extra_scenes_for("extra_test_seeds") if (fdir / f"{s}.parquet").exists()] if args.include_extra else []
    if args.holdout_topology:
        train_scenes, val_scenes, test_scenes = topology_holdout_split(
            train_scenes + extra_tr, val_scenes + extra_va, test_scenes + extra_te, args.holdout_topology)
        extra_tr, extra_va, extra_te = [], [], []

    train_parts = [load_features(train_scenes, feature_dir=fdir)]
    if extra_tr:
        train_parts.append(load_features(extra_tr, feature_dir=fdir))
    val_parts = [load_features(val_scenes, feature_dir=fdir)]
    if extra_va:
        val_parts.append(load_features(extra_va, feature_dir=fdir))

    real_dirs: list[Path] = []
    real_test_scenes: list[str] = []

    ind_path = Path(args.ind_dir) if args.ind_dir else (ROOT / "data/raw/ind" if args.real_benchmark and (ROOT / "data/raw/ind").exists() else None)
    if ind_path is not None:
        real_dirs.append(ind_path)
        ind_tr, ind_va, ind_te = _load_real_directory(ind_path, adapt_ind_highd, "ind", default_fps=25.0)
        train_parts.extend(ind_tr)
        val_parts.extend(ind_va)
        real_test_scenes.extend(ind_te)

    roco_path = Path(args.roco_dir) if args.roco_dir else (ROOT / "data/raw/roco" if args.real_benchmark and (ROOT / "data/raw/roco").exists() else None)
    if roco_path is not None:
        real_dirs.append(roco_path)
        roco_tr, roco_va, roco_te = _load_real_directory(roco_path, adapt_roco, "roco", default_fps=10.0)
        train_parts.extend(roco_tr)
        val_parts.extend(roco_va)
        real_test_scenes.extend(roco_te)

    ngsim_path = Path(args.ngsim_dir) if args.ngsim_dir else (ROOT / "data/real/ngsim" if args.real_benchmark and (ROOT / "data/real/ngsim").exists() else None)
    if ngsim_path is not None:
        real_dirs.append(ngsim_path)
        ng_tr, ng_va, ng_te = _load_real_directory(ngsim_path, adapt_ngsim, "ngsim", default_fps=10.0)
        train_parts.extend(ng_tr)
        val_parts.extend(ng_va)
        real_test_scenes.extend(ng_te)

    zenodo_path = Path(args.zenodo_dir) if args.zenodo_dir else (ROOT / "data/real/zenodo" if args.real_benchmark and (ROOT / "data/real/zenodo").exists() else None)
    if zenodo_path is not None:
        real_dirs.append(zenodo_path)
        zn_tr, zn_va, zn_te = _load_real_directory(zenodo_path, adapt_songdo, "songdo", default_fps=29.97)
        train_parts.extend(zn_tr)
        val_parts.extend(zn_va)
        real_test_scenes.extend(zn_te)

    corpus_usage_scope = "agpl_commercial_clean"
    corpus_commercial_ok = True
    corpus_manifest_sha256: str | None = None
    if args.corpus_manifest:
        cm_path = Path(args.corpus_manifest)
        if not cm_path.is_file():
            raise FileNotFoundError(f"Corpus manifest not found: {cm_path}")
        corpus_manifest_sha256 = _sha256(cm_path)
        cm_data = json.loads(cm_path.read_text(encoding="utf-8"))
        corpus_usage_scope = str(cm_data.get("usage_scope") or "non_commercial_research")
        corpus_commercial_ok = bool(cm_data.get("commercial_use_allowed", False))
        cm_dirs = [Path(d) for d in (cm_data.get("trajectory_feature_dirs") or []) if Path(d).is_dir()]
        real_dirs.extend(cm_dirs)
        cm_splits = cm_data.get("splits") or {}

        def _load_corpus_split(scene_list: list[str]) -> list[pd.DataFrame]:
            parts: list[pd.DataFrame] = []
            for sid in scene_list:
                for cand_d in cm_dirs:
                    pq = cand_d / f"{sid}.parquet"
                    if pq.is_file():
                        df_c = ensure_feature_columns(pd.read_parquet(pq), EXTENDED_FEATURES, copy=False)
                        if not df_c.empty and "label" in df_c.columns:
                            if "label_ssm" not in df_c.columns:
                                df_c["label_ssm"] = df_c["label"]
                            parts.append(df_c)
                        break
            return parts

        train_parts.extend(_load_corpus_split(list(cm_splits.get("train") or [])))
        val_parts.extend(_load_corpus_split(list(cm_splits.get("val") or [])))
        real_test_scenes.extend(list(cm_splits.get("test") or []))

    all_train_scenes = train_scenes + extra_tr
    all_val_scenes = val_scenes + extra_va
    all_test_scenes = list(dict.fromkeys(test_scenes + extra_te + real_test_scenes))
    validate_scene_splits(all_train_scenes, all_val_scenes, all_test_scenes)

    train = pd.concat(train_parts, ignore_index=True)
    val = pd.concat(val_parts, ignore_index=True)
    train["label"], val["label"] = train[args.label], val[args.label]

    if "scene_id" in train.columns:
        all_train_scenes = list(dict.fromkeys(all_train_scenes + train["scene_id"].astype(str).unique().tolist()))
    if "scene_id" in val.columns:
        all_val_scenes = list(dict.fromkeys(all_val_scenes + val["scene_id"].astype(str).unique().tolist()))
    validate_scene_splits(all_train_scenes, all_val_scenes, all_test_scenes)

    feature_cols = EXTENDED_FEATURES if args.features == "extended" else FEATURES
    train_weights = _stratified_weights(train, max_boost=4.0, vru_boost=2.2)
    val_weights = _stratified_weights(val, max_boost=5.0, vru_boost=1.8)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.archive_previous:
        archive_previous_model(out_path)

    if args.model_type == "temporal_gru":
        art_root = (
            Path(os.environ["ARTIFACT_DIR"]).expanduser()
            if os.environ.get("ARTIFACT_DIR", "").strip()
            else out_path.parent / "_temporal_artifacts"
        )
        t_res = train_temporal_risk_model(
            train,
            val,
            feature_cols=feature_cols,
            label_col="label",
            seq_len=int(args.seq_len),
            artifact_dir=art_root,
            epochs=int(args.epochs),
            resume=bool(args.resume),
            model_filename=out_path.name,
            deploy_path=out_path,
            usage_scope=corpus_usage_scope,
        )
        scorer_backend = "temporal_gru"
        scorer_cols = list(feature_cols)
        val_scores = score_temporal_df(
            t_res["model"],
            val,
            feature_cols=scorer_cols,
            iso=t_res.get("iso"),
            seq_len=int(args.seq_len),
            device="cpu",
        )
    else:
        scorer = MLScorer(backend=args.backend, feature_cols=feature_cols).fit(train, sample_weight=train_weights)
        scorer.calibrate(val, sample_weight=val_weights)
        scorer_backend = scorer.backend
        scorer_cols = list(scorer.feature_cols)
        val_scores = scorer.score(val)

    p, r, thr = precision_recall_curve(val.label, val_scores, sample_weight=val_weights)
    f1 = 2 * p * r / (p + r + 1e-9)
    best = float(thr[np.argmax(f1[:-1])]) if len(thr) else 30.0

    val_metrics = compute_comprehensive_metrics(
        val.label.to_numpy(),
        val_scores,
        threshold=best,
        scenes=val["scene_id"] if "scene_id" in val.columns else None,
    )
    manifest = build_dataset_manifest(
        train_scenes=all_train_scenes,
        val_scenes=all_val_scenes,
        test_scenes=all_test_scenes,
        feature_dir=fdir,
        out_path=manifest_target(Path(args.out)),
    )
    train_prov = [classify_scene_provenance(s) for s in all_train_scenes]
    n_syn = sum(1 for pr in train_prov if pr == "synthetic_sumo")
    n_real = sum(1 for pr in train_prov if pr == "real_world_trajectory")

    if args.model_type != "temporal_gru":
        # Preserve extension (.pt / .joblib) on atomic temp path so MLScorer.save() dispatches cleanly
        temp_model_path = out_path.with_name(f".{out_path.stem}.tmp{out_path.suffix}")
        try:
            scorer.save(temp_model_path)
            os.replace(temp_model_path, out_path)
        finally:
            if temp_model_path.exists():
                temp_model_path.unlink(missing_ok=True)

    model_sha256 = _sha256(out_path)
    dataset_manifest_path = ROOT / (manifest_target(Path(args.out)) or "data/manifests/dataset_manifest.json")
    dataset_manifest_sha256 = _sha256(dataset_manifest_path)
    feature_scene_hashes: dict[str, str | None] = {}
    search_dirs = [fdir, *real_dirs]
    for scene in sorted(set(all_train_scenes + all_val_scenes + all_test_scenes)):
        for cand_dir in search_dirs:
            scene_path = cand_dir / f"{scene}.parquet"
            if scene_path.is_file():
                feature_scene_hashes[scene] = _sha256(scene_path)
                break

    training_code_paths = [ROOT / "scripts" / "train_risk.py"]
    training_code_paths.extend(sorted((ROOT / "src" / "traffic_conflict" / "risk").glob("*.py")))
    training_code_paths.extend(
        ROOT / "configs" / name
        for name in ("default.yaml", "risk.yaml", "simulation.yaml", "splits.yaml")
        if (ROOT / "configs" / name).is_file()
    )
    training_code_hashes = {      # line endings normalised: the same on Windows and Linux checkouts
        path.relative_to(ROOT).as_posix(): sha256_code_file(path)
        for path in training_code_paths
        if path.is_file()
    }
    try:
        git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        git_revision = None
    training_identity = {
        "artifact_sha256": model_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "feature_scene_hashes": feature_scene_hashes,
        "training_code_hashes": training_code_hashes,
        "git_revision": git_revision,
        "runtime_versions": _runtime_versions(),
        "threshold": best,
        "label": args.label,
        "backend": scorer_backend,
        "feature_cols": scorer_cols,
        "train_scenes": all_train_scenes,
        "val_scenes": all_val_scenes,
        "test_scenes": all_test_scenes,
    }
    training_run_id = hashlib.sha256(
        json.dumps(training_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    meta = {
        "license": "AGPL-3.0",
        "training_run_id": training_run_id,
        "artifact_sha256": model_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "corpus_manifest_sha256": corpus_manifest_sha256,
        "usage_scope": corpus_usage_scope,
        "commercial_use_allowed": bool(corpus_commercial_ok),
        "feature_scene_hashes": feature_scene_hashes,
        "training_code_hashes": training_code_hashes,
        "git_revision": git_revision,
        "runtime_versions": _runtime_versions(),
        "threshold": best,
        "val_f1": float(f1[:-1].max()) if len(f1) > 1 else 0.0,
        "label": args.label,
        "backend": scorer_backend,
        "model_format": "temporal_gru" if args.model_type == "temporal_gru" else scorer_backend,
        "feature_cols": scorer_cols,
        "train_scenes": all_train_scenes,
        "val_scenes": all_val_scenes,
        "test_scenes": all_test_scenes,
        "train_rows": len(train),
        "val_rows": len(val),
        "conflict_rate": float(train.label.mean()),
        "data_provenance": manifest["data_provenance"],
        "provenance_disclosure": manifest["provenance_disclosure"],
        "synthetic_scene_count": int(n_syn),
        "real_world_scene_count": int(n_real),
        "is_synthetic_only": bool(n_real == 0),
        "train_schema_check": validate_feature_dataframe(train),
        "metrics": val_metrics,
    }
    meta_path = out_path.with_suffix(".json")
    temp_meta_path = meta_path.with_name(f".{meta_path.stem}.tmp{meta_path.suffix}")
    temp_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    record_created(out_path)          # loading checks the registry for this hash
    os.replace(temp_meta_path, meta_path)

    if os.environ.get("ARTIFACT_DIR", "").strip() or os.environ.get("TCA_DB_PATH", "").strip() or args.corpus_manifest or args.model_type:
        try:
            track_art_dir = (
                Path(os.environ["ARTIFACT_DIR"]).expanduser()
                if os.environ.get("ARTIFACT_DIR", "").strip()
                else out_path.parent
            )
            ExperimentTracker(artifact_dir=track_art_dir).log_run(
                model_type=args.model_type or scorer_backend,
                metrics={
                    "pr_auc": val_metrics.get("pr_auc"),
                    "roc_auc": val_metrics.get("roc_auc"),
                    "f1": val_metrics.get("f1"),
                    "ece": val_metrics.get("ece"),
                    "brier_score": val_metrics.get("brier_score"),
                },
                run_id=training_run_id,
                dataset_manifest_sha256=corpus_manifest_sha256 or dataset_manifest_sha256,
                config={
                    "label": args.label,
                    "backend": scorer_backend,
                    "model_type": args.model_type,
                    "features": args.features,
                    "epochs": int(args.epochs),
                    "seq_len": int(args.seq_len),
                },
                usage_scope=corpus_usage_scope,
                artifact_path=out_path,
            )
        except (OSError, sqlite3.Error, ValueError, TypeError, RuntimeError) as exc:
            print(f"[warn] experiment tracking skipped: {exc}")

    print(
        f"saved {args.out} (backend={scorer_backend}, features={len(scorer_cols)}); "
        f"label={args.label}; best threshold {best:.1f} (val F1 {meta['val_f1']:.2f}, "
        f"PR-AUC {val_metrics['pr_auc']:.3f}, ROC-AUC {val_metrics['roc_auc']:.3f}, ECE {val_metrics['ece']:.4f}); "
        f"train rows {len(train):,} across {len(meta['train_scenes'])} scenes "
        f"(synthetic={n_syn}, real={n_real}), "
        f"val rows {len(val):,} across {len(meta['val_scenes'])} scenes, "
        f"conflict rate {train.label.mean():.4f}"
    )


if __name__ == "__main__":
    main()
