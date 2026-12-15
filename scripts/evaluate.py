"""Evaluate the risk score against TTC baselines on held-out scenes (never used for training or tuning).

Writes evaluation/results/:
  risk_vs_baseline.csv              per moment, label = our TTC drops below 1.5 s within 2 s
  risk_vs_baseline_sumo_labels.csv  per moment, label = SUMO's own conflict log flags the pair within 2 s
  event_level_vs_sumo.csv           per conflict: caught?, how early, false alarms per minute (SUMO ground truth)
  calibration.csv / calibration_sumo_labels.csv   real conflict rate inside each risk band
  classification_check.csv          do 'unsafe lane merge' events really involve lane changes?
"""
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
from traffic_conflict.risk.dataset import FEATURE_DIR, load_features
from traffic_conflict.risk.events import extract_events
from traffic_conflict.risk.features import EXTENDED_FEATURES
from traffic_conflict.risk.ground_truth import load_ground_truth
from traffic_conflict.risk.manifest import (
    build_dataset_manifest,
    compute_comprehensive_metrics,
)
from traffic_conflict.risk.scorer import MLScorer, rule_score
from traffic_conflict.simulation.sumo_runner import parse_ground_truth
from traffic_conflict.utils.config import cfg, get, scenes_for
from traffic_conflict.utils.hashing import sha256_code_file

TTC = get("risk", "baseline", "ttc_threshold_s", default=1.5)
LOOKBACK = get("risk", "ground_truth", "lookback_s", default=5.0)
PRIMARY_MODEL_NAME = "ML risk score (trained on SUMO label)"
TTC_MODEL_NAME = "ML risk score (trained on TTC label)"
MODELS = {TTC_MODEL_NAME: "models/risk/gbm_ttc", PRIMARY_MODEL_NAME: "models/risk/gbm"}


def _load_gt_any(sc: str) -> pd.DataFrame:
    gt = load_ground_truth(sc)
    if gt is not None:
        return gt
    ssm = ROOT / f"data/raw/simulation/{sc}.ssm.xml"
    coll = ROOT / f"data/raw/simulation/{sc}.collisions.xml"
    return parse_ground_truth(str(ssm), str(coll), sc) if ssm.exists() else pd.DataFrame()


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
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
    args, _ = ap.parse_known_args(argv)
    if args.model and not args.out_dir:
        ap.error("--model requires an experiment --out-dir")
    if args.base_only:
        args.include_extra = False

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "evaluation" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fdir = Path(args.feature_dir) if args.feature_dir else FEATURE_DIR
    model_path = args.model or ROOT / "models/risk/gbm.joblib"
    model_meta_path = model_path.with_suffix(".json")
    manifest_path = model_path.with_suffix(".manifest.json") if args.model else ROOT / "data/manifests/dataset_manifest.json"
    experiment = None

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

    if args.model:
        experiment = json.loads(manifest_path.read_text(encoding="utf-8"))
        val_scenes = experiment["splits"]["val"]
        test_scenes = experiment["splits"]["test"]
        for scene in val_scenes + test_scenes:
            if not (fdir / f"{scene}.parquet").is_file():
                raise FileNotFoundError(f"Missing evaluation data for {scene}")
    if args.feature_dir:
        va, te = load_features(val_scenes, feature_dir=fdir), load_features(test_scenes, feature_dir=fdir)
    else:
        va, te = load_features(val_scenes), load_features(test_scenes)
    gt = pd.concat([_load_gt_any(s) for s in test_scenes], ignore_index=True)
    minutes = len(test_scenes) * get("simulation", "end_s", default=300) / 60

    expected_n_features = len(EXTENDED_FEATURES)
    models = {name: ROOT / f"{stem}.joblib" for name, stem in MODELS.items()}
    digests = {}
    if args.model:
        models = {PRIMARY_MODEL_NAME: args.model}
        digests[PRIMARY_MODEL_NAME] = args.model_sha256
        if args.ttc_model:
            models[TTC_MODEL_NAME] = args.ttc_model
            digests[TTC_MODEL_NAME] = args.ttc_model_sha256

    # continuous scores for every scored method; higher = more dangerous
    score_cols = {"Rule-based score": rule_score}
    for name in sorted(models, key=lambda key: key != PRIMARY_MODEL_NAME):
        m_path = models[name]
        if args.model or m_path.exists():
            m = MLScorer.load(m_path, expected_sha256=digests.get(name))
            if name == PRIMARY_MODEL_NAME:
                expected_n_features = len(m.feature_cols)
            if name == TTC_MODEL_NAME and len(m.feature_cols) != expected_n_features:
                print(f"[skip] {m_path.name} has stale feature schema ({len(m.feature_cols)} features vs {expected_n_features}); skipping TTC-label comparison model.")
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
    alerts = {f"Baseline: TTC now < {t} s": te.ttc < t for t in (TTC, 2.5, 3.5)}
    for name in score_cols:
        thr = best_threshold(va["label_ssm"], va[name])
        alerts[f"{name} (thr {thr:.0f})"] = te[name] >= thr
    ev_rows = {k: event_eval(te, a, gt, minutes, LOOKBACK) for k, a in alerts.items()}
    tab_c = pd.DataFrame(ev_rows).T
    tab_c = tab_c.astype({"sumo_conflicts": int, "caught": int, "alert_episodes": int}).round(3)
    tab_c.to_csv(out_dir / "event_level_vs_sumo.csv")
    print(f"\n== Per SUMO conflict ({len(gt)} in {len(test_scenes)} test scenes, {minutes:.0f} min)\n", tab_c.to_string())
    if len(gt) and "measure" in gt.columns:
        print("   SUMO conflicts by measure:", gt.measure.value_counts().to_dict())

    # calibration: does 'risk 80%' mean ~80% of such moments become conflicts?
    written_calibrations: list[str] = []          # only files from this run may be hashed as its results
    for name, label, fname in [(TTC_MODEL_NAME, "label", "calibration.csv"), (PRIMARY_MODEL_NAME, "label_ssm", "calibration_sumo_labels.csv")]:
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
    manifest = experiment or build_dataset_manifest(val_scenes=val_scenes, test_scenes=test_scenes, feature_dir=fdir, persist=False)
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
    feature_scene_hashes = {
        scene: _sha256(fdir / f"{scene}.parquet")
        for scene in evaluation_scenes
    }
    result_files = (
        "risk_vs_baseline.csv", "risk_vs_baseline_sumo_labels.csv", "event_level_vs_sumo.csv",
        *written_calibrations, "classification_check.csv",
    )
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
    for package in ("numpy", "pandas", "scikit-learn", "joblib", "lightgbm"):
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
    temp_comp_path = comp_path.with_name(f".{comp_path.name}.tmp")
    temp_comp_path.write_text(json.dumps(comp_report, indent=2), encoding="utf-8")
    os.replace(temp_comp_path, comp_path)
    try:
        disp_path = comp_path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        disp_path = comp_path
    print(f"\nSaved comprehensive evaluation report and provenance summary to {disp_path}")


if __name__ == "__main__":
    main()
