"""Evaluate the risk score against TTC baselines on held-out scenes (never used for training or tuning).

Writes evaluation/results/:
  risk_vs_baseline.csv              per moment, label = our TTC drops below 1.5 s within 2 s
  risk_vs_baseline_sumo_labels.csv  per moment, label = SUMO's own conflict log flags the pair within 2 s
  event_level_vs_sumo.csv           per conflict: caught?, how early, false alarms per minute (SUMO ground truth)
  calibration.csv / calibration_sumo_labels.csv   real conflict rate inside each risk band
  classification_check.csv          do 'unsafe lane merge' events really involve lane changes?
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from evaluation.baselines.ttc_pet_baseline import ttc_baseline
from evaluation.metrics import best_threshold, event_eval, scores
from traffic_conflict.evaluation.dashcam_eval import (
    evaluate_dashcam_events,
    load_dashcam_events,
)
from traffic_conflict.risk.dataset import FEATURE_DIR, load_features
from traffic_conflict.risk.events import extract_events
from traffic_conflict.risk.features import EXTENDED_FEATURES, ensure_feature_columns
from traffic_conflict.risk.ground_truth import load_ground_truth
from traffic_conflict.risk.manifest import (
    build_dataset_manifest,
    classify_scene_provenance,
    compute_comprehensive_metrics,
)
from traffic_conflict.risk.scorer import MLScorer, rule_score
from traffic_conflict.simulation.sumo_runner import parse_ground_truth
from traffic_conflict.utils.config import cfg, default_path, get, scenes_for
from traffic_conflict.utils.hashing import sha256_code_file

TTC = get("risk", "baseline", "ttc_threshold_s", default=1.5)
LOOKBACK = get("risk", "ground_truth", "lookback_s", default=5.0)
PRIMARY_MODEL_NAME = "ML risk score (trained on SUMO label)"
TTC_MODEL_NAME = "ML risk score (trained on TTC label)"
PT_MODEL_NAME = "PyTorch MLP risk score (.pt)"
LEGACY_BASELINE_NAME = "Legacy synthetic baseline (archived)"
MODELS = {TTC_MODEL_NAME: "models/risk/gbm_ttc", PRIMARY_MODEL_NAME: "models/risk/gbm"}


def _load_gt_any(sc: str) -> pd.DataFrame:
    gt = load_ground_truth(sc)
    if gt is not None:
        return gt
    sim_dir = default_path("raw_simulation", "data/raw/simulation") or (ROOT / "data/raw/simulation")
    ssm = sim_dir / f"{sc}.ssm.xml"
    coll = sim_dir / f"{sc}.collisions.xml"
    return parse_ground_truth(str(ssm), str(coll), sc) if ssm.exists() else pd.DataFrame()


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _discover_archived_baseline(models_dir: Path) -> Path | None:
    legacy = models_dir / "legacy_synthetic_2026_gbm.joblib"
    if legacy.is_file():
        return legacy
    prevs = sorted(models_dir.glob("gbm_previous_*.joblib"))
    return prevs[-1] if prevs else None


def _load_features_with_extras(
    scenes: list[str],
    *,
    fdir: Path,
    extra_dirs: list[Path],
    use_default_loader: bool,
) -> pd.DataFrame:
    if not extra_dirs:
        return load_features(scenes) if use_default_loader else load_features(scenes, feature_dir=fdir)
    parts: list[pd.DataFrame] = []
    search_dirs = [fdir, *extra_dirs]
    for s in scenes:
        for d in search_dirs:
            pq = d / f"{s}.parquet"
            if pq.is_file():
                df = ensure_feature_columns(pd.read_parquet(pq), EXTENDED_FEATURES, copy=False)
                if "label_ssm" not in df.columns and "label" in df.columns:
                    df["label_ssm"] = df["label"]
                parts.append(df)
                break
    if not parts:
        return load_features(scenes) if use_default_loader else load_features(scenes, feature_dir=fdir)
    return pd.concat(parts, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    models_risk_dir = default_path("models_risk", "models/risk") or (ROOT / "models/risk")
    default_out_dir = default_path("evaluation_results", "evaluation/results") or (ROOT / "evaluation" / "results")

    ap = argparse.ArgumentParser()
    ap.add_argument("--include-extra", action=argparse.BooleanOptionalAction, default=True,
                    help="Evaluate across all 7 topologies including extra_val/extra_test scenes (default: True)")
    ap.add_argument("--base-only", action="store_true", help="Evaluate only the 4 base urban grid scenes")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="Directory to write evaluation CSVs and comprehensive_metrics.json (default: evaluation/results)")
    ap.add_argument("--feature-dir", type=str, default=None,
                    help="Optional override for feature parquet directory")
    ap.add_argument("--model", type=Path, help="Experiment model with a sibling .manifest.json split")
    ap.add_argument("--model-sha256", help="Expected SHA-256 from the training process")
    ap.add_argument("--ttc-model", type=Path)
    ap.add_argument("--ttc-model-sha256")
    ap.add_argument("--pt-model", type=Path, default=None, help="Optional PyTorch .pt risk model to evaluate alongside .joblib")
    ap.add_argument("--pt-model-sha256", default=None, help="Expected SHA-256 of --pt-model")
    ap.add_argument("--baseline-model", type=Path, default=None, help="Optional archived legacy baseline .joblib/.pt to benchmark against")
    ap.add_argument("--real-dir", type=Path, action="append", default=None, help="Optional real-data parquet directory (e.g., data/real/ngsim)")
    ap.add_argument("--dashcam-events", type=Path, default=None, help="Optional dashcam_events.parquet for frame-level DoTA/DAD/CCD event evaluation")
    ap.add_argument("--dashcam-preds", type=Path, default=None, help="Optional frame predictions (.parquet or .csv) with (clip_id, t_s, risk_score)")
    ap.add_argument("--dashcam-threshold", type=float, default=30.0, help="Alert threshold for --dashcam-events evaluation")
    ap.add_argument("--dashcam-only", action="store_true", help="Run only --dashcam-events evaluation and write dashcam_eval.{json,csv}")
    args, _ = ap.parse_known_args(argv)
    if args.model and not args.out_dir:
        ap.error("--model requires an experiment --out-dir")
    if args.base_only:
        args.include_extra = False

    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    def _run_dashcam_eval() -> dict | None:
        if not args.dashcam_events:
            return None
        ev_df = load_dashcam_events(args.dashcam_events)
        if args.dashcam_preds is not None:
            p_path = Path(args.dashcam_preds)
            preds_df = pd.read_csv(p_path) if p_path.suffix.lower() == ".csv" else pd.read_parquet(p_path)
        else:
            preds_df = pd.DataFrame(columns=["clip_id", "t_s", "risk_score"])
        res = evaluate_dashcam_events(
            ev_df,
            preds_df,
            threshold=float(args.dashcam_threshold),
        )
        (out_dir / "dashcam_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        flat_row = {k: v for k, v in res.items() if not isinstance(v, dict)}
        pd.DataFrame([flat_row]).to_csv(out_dir / "dashcam_eval.csv", index=False)
        print(
            f"\n== Dashcam Event Eval ({res['clips_total']} clips): "
            f"event_recall={res['event_recall']:.3f}, median_lead_s={res['median_lead_s']}, "
            f"FA/min={res['false_alarms_per_min']:.3f}, PR-AUC={res['pr_auc']:.3f}"
        )
        return res

    if args.dashcam_only:
        if not args.dashcam_events:
            ap.error("--dashcam-only requires --dashcam-events")
        _run_dashcam_eval()
        return
    fdir = Path(args.feature_dir) if args.feature_dir else (default_path("features", "data/processed/features/scenes") or FEATURE_DIR)
    model_path = args.model or (models_risk_dir / "gbm.joblib")
    model_meta_path = model_path.with_suffix(".json")
    manifest_path = model_path.with_suffix(".manifest.json") if args.model else ROOT / "data/manifests/dataset_manifest.json"
    experiment = None

    real_dirs = [Path(p) for p in (args.real_dir or [])]
    if not args.feature_dir and not args.model:
        for cand in (ROOT / "data/real/ngsim", ROOT / "data/real/zenodo"):
            if cand.is_dir() and cand not in real_dirs:
                real_dirs.append(cand)

    use_persisted_manifest = (not args.model) and manifest_path.is_file() and ((not args.feature_dir) or bool(real_dirs))
    persisted_manifest = None
    if use_persisted_manifest:
        try:
            persisted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            persisted_manifest = None

    val_scenes = list(scenes_for("val"))
    test_scenes = list(scenes_for("test"))
    if args.include_extra:
        s_cfg = cfg("splits")
        ex_sc = s_cfg.get("extra_train_scenarios") or []
        val_scenes += [f"{sc}_s{sd}" for sc in ex_sc for sd in (s_cfg.get("extra_val_seeds") or [])
                       if (fdir / f"{sc}_s{sd}.parquet").exists()]
        test_scenes += [f"{sc}_s{sd}" for sc in ex_sc for sd in (s_cfg.get("extra_test_seeds") or [])
                        if (fdir / f"{sc}_s{sd}.parquet").exists()]
        val_scenes = list(dict.fromkeys(val_scenes))
        test_scenes = list(dict.fromkeys(test_scenes))

    if persisted_manifest is not None:
        search_dirs = [fdir, *real_dirs]
        splits_m = persisted_manifest.get("splits") or {}
        for scene in splits_m.get("val") or []:
            if (not args.base_only or classify_scene_provenance(scene) == "real_world_trajectory") and any(
                (d / f"{scene}.parquet").is_file() for d in search_dirs
            ):
                val_scenes.append(scene)
        for scene in splits_m.get("test") or []:
            if (not args.base_only or classify_scene_provenance(scene) == "real_world_trajectory") and any(
                (d / f"{scene}.parquet").is_file() for d in search_dirs
            ):
                test_scenes.append(scene)
        val_scenes = list(dict.fromkeys(val_scenes))
        test_scenes = list(dict.fromkeys(test_scenes))

    if args.model:
        experiment = json.loads(manifest_path.read_text(encoding="utf-8"))
        val_scenes = experiment["splits"]["val"]
        test_scenes = experiment["splits"]["test"]
        search_dirs = [fdir, *real_dirs]
        for scene in val_scenes + test_scenes:
            if not any((d / f"{scene}.parquet").is_file() for d in search_dirs):
                raise FileNotFoundError(f"Missing evaluation data for {scene}")
    va = _load_features_with_extras(val_scenes, fdir=fdir, extra_dirs=real_dirs, use_default_loader=not bool(args.feature_dir))
    te = _load_features_with_extras(test_scenes, fdir=fdir, extra_dirs=real_dirs, use_default_loader=not bool(args.feature_dir))
    sumo_test_scenes = [s for s in test_scenes if classify_scene_provenance(s) == "synthetic_sumo"]
    sumo_eval_scenes = sumo_test_scenes if sumo_test_scenes else test_scenes
    gt = pd.concat([_load_gt_any(s) for s in sumo_eval_scenes], ignore_index=True)
    if gt.empty or "scene_id" not in gt.columns:
        gt = pd.DataFrame(columns=["scene_id", "pair_id", "t_crit", "measure"])
    minutes = len(sumo_eval_scenes) * get("simulation", "end_s", default=300) / 60

    expected_n_features = len(EXTENDED_FEATURES)
    models: dict[str, Path] = {name: ROOT / f"{stem}.joblib" for name, stem in MODELS.items()}
    digests: dict[str, str | None] = {}
    if args.model:
        models = {PRIMARY_MODEL_NAME: args.model}
        digests[PRIMARY_MODEL_NAME] = args.model_sha256
        if args.ttc_model:
            models[TTC_MODEL_NAME] = args.ttc_model
            digests[TTC_MODEL_NAME] = args.ttc_model_sha256

    pt_path = args.pt_model
    if pt_path is None and not args.model and bool(MODELS):
        cand_pt = models_risk_dir / "mlp_gpu.pt"
        if cand_pt.is_file():
            pt_path = cand_pt
    if pt_path is not None and pt_path.is_file():
        models[PT_MODEL_NAME] = pt_path
        digests[PT_MODEL_NAME] = args.pt_model_sha256

    baseline_path = args.baseline_model
    if baseline_path is None and not args.model and bool(MODELS):
        baseline_path = _discover_archived_baseline(models_risk_dir)
    if baseline_path is not None and baseline_path.is_file():
        models[LEGACY_BASELINE_NAME] = baseline_path

    # continuous scores for every scored method; higher = more dangerous
    score_cols = {"Rule-based score": rule_score}
    for name in sorted(models, key=lambda key: key != PRIMARY_MODEL_NAME):
        m_path = models[name]
        if (args.model and name in (PRIMARY_MODEL_NAME, TTC_MODEL_NAME)) or m_path.exists():
            m = MLScorer.load(m_path, expected_sha256=digests.get(name))
            if name == PRIMARY_MODEL_NAME:
                expected_n_features = len(m.feature_cols)
            if name in (TTC_MODEL_NAME, LEGACY_BASELINE_NAME) and len(m.feature_cols) != expected_n_features:
                print(f"[skip] {m_path.name} has stale feature schema ({len(m.feature_cols)} features vs {expected_n_features}); skipping comparison model.")
                continue
            score_cols[name] = m.score
    for df in (va, te):
        for name, fn in score_cols.items():
            df[name] = fn(df)
        df["-TTC"] = -df["ttc_capped"]

    def moment_table(label):
        """Per-moment table. Scored methods use the threshold that maximises F1 on VALIDATION scenes for this label."""
        rows = {f"Baseline: TTC now < {t} s": scores(te[label], ttc_baseline(te, t), -te["ttc_capped"])
                for t in (TTC, 2.5, 3.5)}
        for name in [*score_cols]:
            thr = best_threshold(va[label], va[name])
            rows[f"{name} (thr {thr:.0f})"] = scores(te[label], te[name] >= thr, te[name])
        return pd.DataFrame(rows).T.round(3)

    tab_a, tab_b = moment_table("label"), moment_table("label_ssm")
    tab_a.to_csv(out_dir / "risk_vs_baseline.csv")
    tab_b.to_csv(out_dir / "risk_vs_baseline_sumo_labels.csv")
    print("== Per moment, label = our TTC drops < 1.5 s within 2 s\n", tab_a.to_string())
    print("\n== Per moment, label = SUMO flags the pair within 2 s\n", tab_b.to_string())

    # event level against SUMO's conflicts, each method at its validation-optimal threshold for the SUMO label
    sumo_mask = te["scene_id"].isin(sumo_eval_scenes)
    te_sumo = te.loc[sumo_mask] if bool(sumo_mask.any()) else te
    alerts = {f"Baseline: TTC now < {t} s": te_sumo.ttc < t for t in (TTC, 2.5, 3.5)}
    for name in score_cols:
        thr = best_threshold(va["label_ssm"], va[name])
        alerts[f"{name} (thr {thr:.0f})"] = te_sumo[name] >= thr
    ev_rows = {k: event_eval(te_sumo, a, gt, minutes, LOOKBACK) for k, a in alerts.items()}
    tab_c = pd.DataFrame(ev_rows).T
    tab_c = tab_c.astype({"sumo_conflicts": int, "caught": int, "alert_episodes": int}).round(3)
    tab_c.to_csv(out_dir / "event_level_vs_sumo.csv")
    print(f"\n== Per SUMO conflict ({len(gt)} in {len(sumo_eval_scenes)} test scenes, {minutes:.0f} min)\n", tab_c.to_string())
    if len(gt) and "measure" in gt.columns:
        print("   SUMO conflicts by measure:", gt.measure.value_counts().to_dict())

    # calibration: does 'risk 80%' mean ~80% of such moments become conflicts?
    written_calibrations: list[str] = []          # only files from this run may be hashed as its results
    for name, label, fname in [
        (TTC_MODEL_NAME, "label", "calibration.csv"),
        (PRIMARY_MODEL_NAME, "label_ssm", "calibration_sumo_labels.csv"),
        (PT_MODEL_NAME, "label_ssm", "calibration_pt_mlp.csv"),
    ]:
        if name in score_cols:
            bands = pd.cut(te[name], [0, 10, 30, 60, 80, 100.01], include_lowest=True)
            cal = te.groupby(bands, observed=True)[label].agg(moments="size", conflict_rate="mean").round(3)
            cal.to_csv(out_dir / fname)
            written_calibrations.append(fname)
            print(f"\nCalibration of '{name}' vs {label}:\n", cal.to_string())

    # early warning: conflicts the TTC baseline cannot see yet (TTC still >= threshold now)
    primary_col = PRIMARY_MODEL_NAME if PRIMARY_MODEL_NAME in score_cols else list(score_cols)[-1]
    thr_primary = best_threshold(va["label_ssm"], va[primary_col])
    early = te[(te.label_ssm == 1) & (te.ttc >= TTC)]
    ew = (early[primary_col] >= thr_primary).mean() if len(early) else np.nan
    primary_rows = [idx for idx in tab_b.index if idx.startswith(primary_col)]
    if primary_rows:
        p_row = tab_b.loc[primary_rows[0]]
        print(f"\nPrimary model summary [{primary_rows[0]}]: PR-AUC={p_row['pr_auc']:.3f}, F1={p_row['f1']:.3f}, "
              f"Precision={p_row['precision']:.3f}, Recall={p_row['recall']:.3f}")
    print(f"Early warnings ({primary_col}): ML flags {ew:.0%} of {len(early)} future conflicts whose TTC is still >= {TTC} s (baseline: 0%).")

    # does the 'unsafe lane merge' class match real lane changes? (SUMO knows the lanes, the classifier does not)
    cls_model = primary_col
    cls_thr = thr_primary          # this model's own alert threshold
    ev = extract_events(te.assign(risk=te[cls_model]), threshold=cls_thr,
                        min_steps=get("risk", "events", "min_steps", default=3))
    if not ev.empty and "conflict_type" in ev.columns and "lane_change" in ev.columns:
        chk = ev.groupby("conflict_type").agg(events=("event_id", "size"), with_lane_change=("lane_change", "mean")).round(3)
    else:
        chk = pd.DataFrame(columns=["events", "with_lane_change"])
        chk.index.name = "conflict_type"
    chk.to_csv(out_dir / "classification_check.csv")
    print("\nShare of events where a vehicle changed lane in the last 2 s, by predicted type:\n", chk.to_string())

    # Comprehensive metrics report (PR-AUC, ROC-AUC, ECE, Brier Score, Confusion Matrix, per-scenario breakdown) & provenance manifest
    manifest = experiment or persisted_manifest or build_dataset_manifest(
        val_scenes=val_scenes, test_scenes=test_scenes, feature_dir=fdir, persist=False
    )
    comp_report = {
        "data_provenance": manifest["data_provenance"],
        "is_synthetic_only_training": manifest["is_synthetic_only_training"],
        "provenance_disclosure": manifest["provenance_disclosure"],
        "test_scenes": test_scenes,
        "test_rows": len(te),
        "models": {},
    }
    for name in score_cols:
        thr_ttc = best_threshold(va["label"], va[name])
        thr_ssm = best_threshold(va["label_ssm"], va[name])
        comp_report["models"][name] = {
            "ttc_label_eval": compute_comprehensive_metrics(
                te["label"].to_numpy(), te[name].to_numpy(), threshold=thr_ttc, scenes=te["scene_id"]
            ),
            "sumo_ssm_label_eval": compute_comprehensive_metrics(
                te["label_ssm"].to_numpy(), te[name].to_numpy(), threshold=thr_ssm, scenes=te["scene_id"]
            ),
        }
        if "vru_involved" in te.columns:
            vru_mask = te["vru_involved"].to_numpy() > 0.5
            if int(vru_mask.sum()) > 0 and int(te.loc[vru_mask, "label_ssm"].sum()) > 0:
                comp_report["models"][name]["vru_subset_ssm_eval"] = compute_comprehensive_metrics(
                    te.loc[vru_mask, "label_ssm"].to_numpy(),
                    te.loc[vru_mask, name].to_numpy(),
                    threshold=thr_ssm,
                    scenes=te.loc[vru_mask, "scene_id"],
                )

    try:
        git_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        git_revision = None
    model_sha = _sha256(model_path)
    meta = json.loads(model_meta_path.read_text(encoding="utf-8")) if model_meta_path.is_file() else {}
    trained_sha = meta.get("artifact_sha256")
    evaluation_scenes = sorted(set(val_scenes + test_scenes))
    feature_scene_hashes = {}
    search_dirs = [fdir, *real_dirs]
    for scene in evaluation_scenes:
        for cand_d in search_dirs:
            sp = cand_d / f"{scene}.parquet"
            if sp.is_file():
                feature_scene_hashes[scene] = _sha256(sp)
                break
        else:
            feature_scene_hashes[scene] = None
    result_files = [
        "risk_vs_baseline.csv", "risk_vs_baseline_sumo_labels.csv", "event_level_vs_sumo.csv",
        *written_calibrations, "classification_check.csv",
    ]
    dashcam_res = _run_dashcam_eval()
    if dashcam_res is not None:
        comp_report["dashcam_eval"] = dashcam_res
        result_files.append("dashcam_eval.csv")
    result_hashes = {name: _sha256(out_dir / name) for name in result_files if (out_dir / name).is_file()}
    auxiliary_hashes = dict(result_hashes)
    evaluation_code_paths = [
        ROOT / "scripts" / "evaluate.py",
        ROOT / "evaluation" / "metrics.py",
        ROOT / "evaluation" / "baselines" / "ttc_pet_baseline.py",
    ]
    evaluation_code_paths.extend(sorted((ROOT / "src" / "traffic_conflict" / "risk").glob("*.py")))
    evaluation_code_paths.extend(
        ROOT / "configs" / name
        for name in ("default.yaml", "risk.yaml", "simulation.yaml", "splits.yaml")
        if (ROOT / "configs" / name).is_file()
    )
    evaluation_code_hashes = {      # line endings normalised: the same on Windows and Linux checkouts
        path.relative_to(ROOT).as_posix(): sha256_code_file(path)
        for path in evaluation_code_paths
        if path.is_file()
    }
    runtime_versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "joblib", "lightgbm", "torch"):
        try:
            runtime_versions[package] = package_version(package)
        except PackageNotFoundError:
            runtime_versions[package] = None
    run_key = json.dumps({
        "model_sha256": model_sha,
        "dataset_manifest_sha256": _sha256(manifest_path),
        "feature_scene_hashes": feature_scene_hashes,
        "git_revision": git_revision,
        "test_scenes": test_scenes,
        "label": "label_ssm",
        "training_run_id": meta.get("training_run_id"),
        "result_hashes": result_hashes,
        "evaluation_code_hashes": evaluation_code_hashes,
        "runtime_versions": runtime_versions,
    }, sort_keys=True, separators=(",", ":"))
    dataset_sha = _sha256(manifest_path)
    trained_feature_hashes = meta.get("feature_scene_hashes") or {}
    feature_hashes_match = bool(feature_scene_hashes) and all(
        feature_scene_hashes.get(scene) and feature_scene_hashes.get(scene) == trained_feature_hashes.get(scene)
        for scene in evaluation_scenes
    )
    primary_eval = (comp_report.get("models") or {}).get(PRIMARY_MODEL_NAME, {}).get("sumo_ssm_label_eval", {})
    comp_report["evaluation_run"] = {
        "schema_version": 1,
        "run_id": hashlib.sha256(run_key.encode("utf-8")).hexdigest(),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_revision": git_revision,
        "evaluation_code_hashes": evaluation_code_hashes,
        "runtime_versions": runtime_versions,
        "model_path": (model_path.as_posix() if args.model else "models/risk/gbm.joblib") if model_sha else None,
        "model_sha256": model_sha,
        "pt_model_path": pt_path.as_posix() if (pt_path and pt_path.is_file()) else None,
        "pt_model_sha256": _sha256(pt_path) if (pt_path and pt_path.is_file()) else None,
        "baseline_model_path": baseline_path.as_posix() if (baseline_path and baseline_path.is_file()) else None,
        "baseline_model_sha256": _sha256(baseline_path) if (baseline_path and baseline_path.is_file()) else None,
        "training_metadata_sha256": _sha256(model_meta_path),
        "training_run_id": meta.get("training_run_id"),
        "training_model_sha256": trained_sha,
        "model_artifact_match": "matched" if model_sha and trained_sha and model_sha == trained_sha else "unverified",
        "training_dataset_manifest_sha256": meta.get("dataset_manifest_sha256"),
        "dataset_manifest_sha256": dataset_sha,
        "dataset_manifest_match": "matched" if dataset_sha and meta.get("dataset_manifest_sha256") == dataset_sha and feature_hashes_match else "unverified",
        "evaluation_feature_scene_hashes": feature_scene_hashes,
        "feature_columns": meta.get("feature_cols"),
        "training_label": meta.get("label"),
        "evaluation_label": "SUMO SSM conflict label",
        "threshold_selection_split": "validation",
        "thresholds": {name: values.get("sumo_ssm_label_eval", {}).get("threshold") for name, values in comp_report.get("models", {}).items()},
        "primary_model_test_threshold": primary_eval.get("threshold"),
        "evaluation_split": "held_out_test",
        "test_scenes": test_scenes,
        "test_rows": len(te),
        "results_sha256": result_hashes,
        "auxiliary_results_sha256": auxiliary_hashes,
    }
    comp_path = out_dir / "comprehensive_metrics.json"
    temp_comp_path = comp_path.with_name(f".{comp_path.stem}.tmp{comp_path.suffix}")
    temp_comp_path.write_text(json.dumps(comp_report, indent=2), encoding="utf-8")
    os.replace(temp_comp_path, comp_path)
    try:
        disp_path = comp_path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        disp_path = comp_path
    print(f"\nSaved comprehensive evaluation report and provenance summary to {disp_path}")


if __name__ == "__main__":
    main()
