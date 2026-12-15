"""CLI: train the risk model on multi-topology scenes, calibrate on stratified validation scenes, save model & metadata.

Scenes come from configs/splits.yaml. --label picks what 'conflict' means:
  label      TTC drops below 1.5 s within the next 2 s (computed by our code)
  label_ssm  SUMO's own surrogate-safety log flags the pair within the next 2 s (independent of our code)
"""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_conflict.risk.dataset import FEATURE_DIR, build_scene_features, load_features
from traffic_conflict.utils.hashing import sha256_code_file
from traffic_conflict.risk.features import EXTENDED_FEATURES, FEATURES
from traffic_conflict.risk.manifest import (
    build_dataset_manifest,
    classify_scene_provenance,
    compute_comprehensive_metrics,
    validate_feature_dataframe,
    topology_holdout_split,
    validate_scene_splits,
)
from traffic_conflict.models.trust import record_created
from traffic_conflict.risk.scorer import MLScorer
from traffic_conflict.trajectory.benchmark_adapter import adapt_ind_highd, adapt_roco
from traffic_conflict.utils.config import cfg, extra_train_scenes, scenes_for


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
    for package in ("numpy", "pandas", "scikit-learn", "joblib", "lightgbm"):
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


def _load_real_directory(dir_path: Path, adapter_fn, prefix: str, default_fps: float = 25.0) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Ingest real-world trajectory CSVs via adapter_fn and split 80/20 into train/val."""
    if not dir_path.exists():
        print(f"[warn] directory {dir_path} does not exist; skipping {prefix} ingestion.")
        return [], []
    csvs = sorted(dir_path.glob("*tracks*.csv")) or sorted(dir_path.rglob("*.csv"))
    if not csvs:
        print(f"[warn] no CSV files found in {dir_path}; skipping {prefix} ingestion.")
        return [], []
    tr_parts, va_parts = [], []
    for idx, csv_p in enumerate(csvs):
        scene = f"{prefix}_{csv_p.stem}"
        raw = pd.read_csv(csv_p)
        traj = adapter_fn(raw, scene_id=scene, source_fps=default_fps, target_fps=10.0)
        if traj.empty:
            continue
        feats = build_scene_features(traj)
        if feats.empty:
            continue
        feats["label_ssm"] = feats["label"]
        if len(csvs) >= 2 and idx % 5 == 4:
            va_parts.append(feats)
        else:
            tr_parts.append(feats)
        print(f"  ingested real-world {csv_p.name}: {len(feats):,} pair rows (pos={int(feats.label.sum())})")
    return tr_parts, va_parts


def manifest_target(out_path: Path) -> Path | None:
    """None (the canonical manifest) only when training the canonical model."""
    if (ROOT / out_path).resolve() == (ROOT / "models/risk/gbm.joblib").resolve():
        return None
    return Path(out_path).with_suffix(".manifest.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="label", choices=["label", "label_ssm"])
    ap.add_argument("--out", default="models/risk/gbm.joblib")
    ap.add_argument("--backend", default="auto", choices=["auto", "hist_gbm", "gbm", "lightgbm"])
    ap.add_argument("--features", default="extended", choices=["extended", "core"])
    ap.add_argument("--include-extra", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ind-dir", type=str, default=None, help="optional directory of inD/highD track CSVs")
    ap.add_argument("--roco-dir", type=str, default=None, help="optional directory of ROCO/INTERACTION roundabout CSVs")
    ap.add_argument("--real-benchmark", action="store_true", help="ingest real-world CSVs from --ind-dir / --roco-dir or data/raw/")
    ap.add_argument("--holdout-topology", default=None,
                    help="train without one road network and test only on it, e.g. highway_cutin (needs --out)")
    args = ap.parse_args()
    if args.holdout_topology and manifest_target(Path(args.out)) is None:
        raise SystemExit("--holdout-topology changes what the model is; give a new --out path")

    train_scenes = list(scenes_for("train"))
    val_scenes = list(scenes_for("val"))
    test_scenes = list(scenes_for("test"))

    extra_tr = [s for s in extra_train_scenes() if (FEATURE_DIR / f"{s}.parquet").exists()] if args.include_extra else []
    extra_va = [s for s in _extra_scenes_for("extra_val_seeds") if (FEATURE_DIR / f"{s}.parquet").exists()] if args.include_extra else []
    extra_te = [s for s in _extra_scenes_for("extra_test_seeds") if (FEATURE_DIR / f"{s}.parquet").exists()] if args.include_extra else []
    if args.holdout_topology:
        train_scenes, val_scenes, test_scenes = topology_holdout_split(
            train_scenes + extra_tr, val_scenes + extra_va, test_scenes + extra_te, args.holdout_topology)
        extra_tr, extra_va, extra_te = [], [], []

    train_parts = [load_features(train_scenes)]
    if extra_tr:
        train_parts.append(load_features(extra_tr))
    val_parts = [load_features(val_scenes)]
    if extra_va:
        val_parts.append(load_features(extra_va))

    ind_path = Path(args.ind_dir) if args.ind_dir else (ROOT / "data/raw/ind" if args.real_benchmark else None)
    if ind_path is not None:
        ind_tr, ind_va = _load_real_directory(ind_path, adapt_ind_highd, "ind", default_fps=25.0)
        train_parts.extend(ind_tr)
        val_parts.extend(ind_va)

    roco_path = Path(args.roco_dir) if args.roco_dir else (ROOT / "data/raw/roco" if args.real_benchmark else None)
    if roco_path is not None:
        roco_tr, roco_va = _load_real_directory(roco_path, adapt_roco, "roco", default_fps=10.0)
        train_parts.extend(roco_tr)
        val_parts.extend(roco_va)

    all_train_scenes = train_scenes + extra_tr
    all_val_scenes = val_scenes + extra_va
    all_test_scenes = test_scenes + extra_te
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
    scorer = MLScorer(backend=args.backend, feature_cols=feature_cols).fit(train, sample_weight=train_weights)
    scorer.calibrate(val, sample_weight=val_weights)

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
        out_path=manifest_target(Path(args.out)),
    )
    train_prov = [classify_scene_provenance(s) for s in all_train_scenes]
    n_syn = sum(1 for pr in train_prov if pr == "synthetic_sumo")
    n_real = sum(1 for pr in train_prov if pr == "real_world_trajectory")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_model_path = out_path.with_name(f".{out_path.name}.tmp")
    scorer.save(temp_model_path)
    os.replace(temp_model_path, out_path)
    def _sha256(path: Path) -> str | None:
        if not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    model_sha256 = _sha256(out_path)
    dataset_manifest_path = ROOT / (manifest_target(Path(args.out)) or "data/manifests/dataset_manifest.json")
    dataset_manifest_sha256 = _sha256(dataset_manifest_path)
    feature_scene_hashes = {}
    for scene in sorted(set(all_train_scenes + all_val_scenes + all_test_scenes)):
        scene_path = FEATURE_DIR / f"{scene}.parquet"
        if scene_path.is_file():
            feature_scene_hashes[scene] = _sha256(scene_path)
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
        "backend": scorer.backend,
        "feature_cols": scorer.feature_cols,
        "train_scenes": all_train_scenes,
        "val_scenes": all_val_scenes,
        "test_scenes": all_test_scenes,
    }
    training_run_id = hashlib.sha256(
        json.dumps(training_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    meta = {
        "training_run_id": training_run_id,
        "artifact_sha256": model_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "feature_scene_hashes": feature_scene_hashes,
        "training_code_hashes": training_code_hashes,
        "git_revision": git_revision,
        "runtime_versions": _runtime_versions(),
        "threshold": best,
        "val_f1": float(f1[:-1].max()) if len(f1) > 1 else 0.0,
        "label": args.label,
        "backend": scorer.backend,
        "feature_cols": scorer.feature_cols,
        "train_scenes": all_train_scenes,
        "val_scenes": all_val_scenes,
        "test_scenes": all_test_scenes,
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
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
    temp_meta_path = meta_path.with_name(f".{meta_path.name}.tmp")
    temp_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    record_created(out_path)          # loading checks the registry for this hash
    os.replace(temp_meta_path, meta_path)
    print(
        f"saved {args.out} (backend={scorer.backend}, features={len(scorer.feature_cols)}); "
        f"label={args.label}; best threshold {best:.1f} (val F1 {meta['val_f1']:.2f}, "
        f"PR-AUC {val_metrics['pr_auc']:.3f}, ROC-AUC {val_metrics['roc_auc']:.3f}, ECE {val_metrics['ece']:.4f}); "
        f"train rows {len(train):,} across {len(meta['train_scenes'])} scenes "
        f"(synthetic={n_syn}, real={n_real}), "
        f"val rows {len(val):,} across {len(meta['val_scenes'])} scenes, "
        f"conflict rate {train.label.mean():.4f}"
    )


if __name__ == "__main__":
    main()
