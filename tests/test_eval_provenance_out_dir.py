"""Tests for SCI-1/SCI-5 feature semantics & build_dataset flags and DATA-1/DATA-2 evaluation provenance."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from traffic_conflict.risk.features import add_features, feature_semantics_report
from traffic_conflict.risk.manifest import (
    build_dataset_manifest,
    hash_evaluation_tables,
    verify_auxiliary_results,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_feature_semantics_report_and_zone_mode():
    pairs = pd.DataFrame([
        {
            "scene_id": "s1", "pair_id": "1_2", "frame": 0, "t": 0.0,
            "x_a": 0.0, "y_a": 0.0, "x_b": 5.0, "y_b": 0.0,
            "speed_a": 10.0, "speed_b": 8.0, "ttc": 1.5, "ttc_2d": 1.5,
            "lat": 0.5, "distance": 5.0, "rel_speed": 2.0, "closing_speed": 6.0,
            "heading_diff": 90.0, "lateral_closing": 0.5, "max_decel": 1.0,
            "density": 4.0, "miss_distance": 0.5,
        },
        {
            "scene_id": "s1", "pair_id": "1_2", "frame": 1, "t": 0.1,
            "x_a": 1.0, "y_a": 0.0, "x_b": 5.0, "y_b": 0.0,
            "speed_a": 10.0, "speed_b": 8.0, "ttc": 1.2, "ttc_2d": 1.2,
            "lat": 0.5, "distance": 4.0, "rel_speed": 2.0, "closing_speed": 6.0,
            "heading_diff": 90.0, "lateral_closing": 0.5, "max_decel": 1.0,
            "density": 9.0, "miss_distance": 0.5,
        },
    ])
    zone_poly = [(0.0, -5.0), (10.0, -5.0), (10.0, 5.0), (0.0, 5.0)]

    df_poly = add_features(pairs, zone_polygon=zone_poly, zone_mode="polygon")
    assert df_poly["in_zone"].tolist() == [1, 1]
    rep_poly = feature_semantics_report(df_poly, has_zone_polygon=True)
    assert rep_poly == {
        "in_zone_source": "polygon",
        "density_semantics": "raw_frame_pair_count",
        "density_min": 4.0,
        "density_max": 9.0,
        "row_count": 2,
    }

    # zone_mode="kinematic_proxy" ignores even a valid polygon (outside [35,145] deg -> 0)
    pairs_parallel = pairs.copy()
    pairs_parallel["heading_diff"] = 5.0
    df_proxy = add_features(pairs_parallel, zone_polygon=zone_poly, zone_mode="kinematic_proxy")
    assert df_proxy["in_zone"].tolist() == [0, 0]
    rep_proxy = feature_semantics_report(df_proxy, has_zone_polygon=False)
    assert rep_proxy["in_zone_source"] == "kinematic_proxy"
    assert rep_proxy["density_min"] == 4.0 and rep_proxy["density_max"] == 9.0

    with pytest.raises(ValueError, match="Unsupported zone_mode"):
        add_features(pairs, zone_mode="invalid_mode")


def test_build_dataset_manifest_includes_feature_semantics(tmp_path):
    fdir = tmp_path / "features"
    fdir.mkdir()
    out_manifest = tmp_path / "dataset_manifest.json"
    sem = {"in_zone_source": "polygon", "density_semantics": "raw_frame_pair_count", "density_min": 1.0, "density_max": 12.0, "row_count": 50}
    manifest = build_dataset_manifest(
        train_scenes=[], val_scenes=[], test_scenes=[],
        feature_dir=fdir, out_path=out_manifest, persist=True, feature_semantics=sem,
    )
    assert manifest["feature_semantics"] == sem
    saved = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert saved["feature_semantics"] == sem


def test_build_dataset_cli_respects_feature_dir_and_no_manifest(tmp_path):
    from scripts import build_dataset

    canon_manifest = ROOT / "data/manifests/dataset_manifest.json"
    before_sha = _sha256(canon_manifest) if canon_manifest.exists() else None

    fdir = tmp_path / "scenes"
    build_dataset.main([
        "--scenes", "nonexistent_scene_for_test",
        "--zone-mode", "kinematic_proxy",
        "--feature-dir", str(fdir),
        "--no-manifest",
    ])
    assert not (tmp_path / "dataset_manifest.json").exists()
    if before_sha is not None:
        assert _sha256(canon_manifest) == before_sha

    custom_manifest = tmp_path / "custom_manifest.json"
    build_dataset.main([
        "--scenes", "nonexistent_scene_for_test",
        "--zone-mode", "kinematic_proxy",
        "--feature-dir", str(fdir),
        "--manifest-out", str(custom_manifest),
    ])
    assert custom_manifest.is_file()
    data = json.loads(custom_manifest.read_text(encoding="utf-8"))
    assert data["feature_semantics"]["in_zone_source"] == "kinematic_proxy"
    if before_sha is not None:
        assert _sha256(canon_manifest) == before_sha


def test_scripts_have_zero_import_side_effects():
    cm_path = ROOT / "evaluation/results/comprehensive_metrics.json"
    before_sha = _sha256(cm_path) if cm_path.exists() else None

    from scripts import compare_models, evaluate, export_dashboard_data

    importlib.reload(evaluate)
    importlib.reload(compare_models)
    importlib.reload(export_dashboard_data)
    assert callable(evaluate.main)
    assert callable(compare_models.main)
    assert callable(export_dashboard_data.main)
    if before_sha is not None:
        assert _sha256(cm_path) == before_sha


def test_hash_evaluation_tables_and_verify_auxiliary_results(tmp_path):
    names = [
        "ablation.csv",
        "model_comparison.csv",
        "shap_global.csv",
        "benchmark_comparison.csv",
        "calibration.csv",
        "calibration_sumo_labels.csv",
        "event_level_vs_sumo.csv",
        "risk_vs_baseline_sumo_labels.csv",
    ]
    for name in names:
        (tmp_path / name).write_text(f"col\n{name}\n", encoding="utf-8")

    hashes = hash_evaluation_tables(tmp_path)
    assert sorted(hashes) == sorted(names)
    comp = {"evaluation_run": {"auxiliary_results_sha256": hashes}}
    assert verify_auxiliary_results(tmp_path, comp) == "verified_matched"
    assert verify_auxiliary_results(tmp_path, {}) == "unverified_historical_artifacts"

    # Tamper one CSV -> mismatch
    (tmp_path / "shap_global.csv").write_text("col\ntampered\n", encoding="utf-8")
    assert verify_auxiliary_results(tmp_path, comp) == "mismatch"

    # Restore and add an unhashed CSV -> unverified_historical_artifacts
    (tmp_path / "shap_global.csv").write_text("col\nshap_global.csv\n", encoding="utf-8")
    (tmp_path / "extra_unhashed.csv").write_text("x\n1\n", encoding="utf-8")
    assert verify_auxiliary_results(tmp_path, comp) == "unverified_historical_artifacts"


def _synthetic_feature_df(scene_id: str, n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(7 if "2" in scene_id else 11)
    ttc = np.linspace(0.6, 5.0, n)
    closing = np.linspace(12.0, 0.5, n)
    dist = np.linspace(4.0, 35.0, n)
    label_ttc = (ttc < 1.8).astype(int)
    label_ssm = (ttc < 1.5).astype(int)
    return pd.DataFrame({
        "scene_id": scene_id,
        "pair_id": ["1_2"] * n,
        "track_id_a": [1] * n,
        "track_id_b": [2] * n,
        "frame": np.arange(n),
        "t": np.arange(n) * 0.1,
        "ttc": ttc,
        "ttc_2d": ttc,
        "ttc_capped": np.minimum(ttc, 10.0),
        "ttc_obb": ttc,
        "ttc_obb_capped": np.minimum(ttc, 10.0),
        "distance": dist,
        "rel_speed": closing,
        "closing_speed": closing,
        "heading_diff": rng.uniform(0.0, 45.0, n),
        "lateral_closing": rng.uniform(0.0, 1.0, n),
        "lat": rng.uniform(-1.0, 1.0, n),
        "abs_lat": rng.uniform(0.0, 1.0, n),
        "max_decel": rng.uniform(0.0, 4.0, n),
        "accel_min": -rng.uniform(0.0, 4.0, n),
        "speed_a": np.full(n, 15.0),
        "speed_b": np.full(n, 5.0),
        "speed_max": np.full(n, 15.0),
        "density": np.full(n, 3.0),
        "in_zone": np.ones(n, dtype=int),
        "drac": np.maximum(0.0, closing**2 / np.maximum(2.0 * dist, 1.0)),
        "psd": np.full(n, 1.5),
        "vru_involved": np.zeros(n, dtype=int),
        "dttc_dt": np.full(n, -0.5),
        "closing_trend": np.full(n, 0.2),
        "lane_change": np.zeros(n, dtype=float),
        "label": label_ttc,
        "label_ssm": label_ssm,
    })


def test_evaluate_compare_and_export_out_dir_provenance_e2e(tmp_path, monkeypatch):
    from scripts import compare_models, evaluate, export_dashboard_data

    canon_cm = ROOT / "evaluation/results/comprehensive_metrics.json"
    canon_manifest = ROOT / "data/manifests/dataset_manifest.json"
    cm_before = _sha256(canon_cm) if canon_cm.exists() else None
    manifest_before = _sha256(canon_manifest) if canon_manifest.exists() else None

    fdir = tmp_path / "features"
    fdir.mkdir()
    out_dir = tmp_path / "eval_out"

    va_df = _synthetic_feature_df("near_miss_s2", n=30)
    te_df = _synthetic_feature_df("near_miss_s3", n=30)
    tr_df = _synthetic_feature_df("near_miss_s1", n=60)
    gt_df = pd.DataFrame([{"scene_id": "near_miss_s3", "pair_id": "1_2", "t_crit": 0.4, "measure": "TTC"}])

    monkeypatch.setattr(evaluate, "scenes_for", lambda split: ["near_miss_s2"] if split == "val" else ["near_miss_s3"])
    monkeypatch.setattr(evaluate, "load_features", lambda scenes, **kwargs: va_df.copy() if "near_miss_s2" in scenes else te_df.copy())
    monkeypatch.setattr(evaluate, "_load_gt_any", lambda sc: gt_df.copy())
    monkeypatch.setattr(evaluate, "MODELS", {})  # exercise rule-based path quickly without touching repo models

    evaluate.main(["--base-only", "--out-dir", str(out_dir), "--feature-dir", str(fdir)])

    assert (out_dir / "comprehensive_metrics.json").is_file()
    assert (out_dir / "event_level_vs_sumo.csv").is_file()
    assert (out_dir / "risk_vs_baseline_sumo_labels.csv").is_file()
    comp_after_eval = json.loads((out_dir / "comprehensive_metrics.json").read_text(encoding="utf-8"))
    assert "auxiliary_results_sha256" in comp_after_eval["evaluation_run"]
    assert "results_sha256" in comp_after_eval["evaluation_run"]

    # Now run compare_models.main into the same out_dir (mocking load_features & _load_gt_any & SPECS-friendly data)
    monkeypatch.setattr(compare_models, "scenes_for", lambda split: ["near_miss_s1"] if split == "train" else (["near_miss_s2"] if split == "val" else ["near_miss_s3"]))
    monkeypatch.setattr(compare_models, "load_features", lambda scenes: tr_df.copy() if "near_miss_s1" in scenes else (va_df.copy() if "near_miss_s2" in scenes else te_df.copy()))
    monkeypatch.setattr(compare_models, "_load_gt_any", lambda sc: gt_df.copy())
    # Use small NEG_FRAC=1.0 so tiny synthetic training set keeps enough rows
    monkeypatch.setattr(compare_models, "NEG_FRAC", 1.0)
    # Write a dummy model_comparison/ablation via real compare_models run (skipping external joblib if absent)
    compare_models.main(["--no-include-extra", "--fresh", "--out-dir", str(out_dir)])

    assert (out_dir / "model_comparison.csv").is_file()
    assert (out_dir / "ablation.csv").is_file()
    comp_after_cmp = json.loads((out_dir / "comprehensive_metrics.json").read_text(encoding="utf-8"))
    aux_hashes = comp_after_cmp["evaluation_run"]["auxiliary_results_sha256"]
    assert "model_comparison.csv" in aux_hashes and "ablation.csv" in aux_hashes

    # Export dashboard data against tmp out_dir -> verified_matched
    dash_out = tmp_path / "dashboard.json"
    export_dashboard_data.main(["--eval-dir", str(out_dir), "--out", str(dash_out)])
    dash = json.loads(dash_out.read_text(encoding="utf-8"))
    assert dash["evidence"]["auxiliary_results_provenance"] == "verified_matched"

    # Mutate ablation.csv -> mismatch
    (out_dir / "ablation.csv").write_text("variant,pr_auc\ntampered,0.1\n", encoding="utf-8")
    export_dashboard_data.main(["--eval-dir", str(out_dir), "--out", str(dash_out)])
    dash_bad = json.loads(dash_out.read_text(encoding="utf-8"))
    assert dash_bad["evidence"]["auxiliary_results_provenance"] == "mismatch"

    # Real protected repo evaluation/results stays untouched & historical provenance resolves to unverified_historical_artifacts
    if cm_before is not None:
        assert _sha256(canon_cm) == cm_before
        real_ev = export_dashboard_data.build_evidence(ROOT / "evaluation/results")
        assert real_ev is not None
        assert real_ev["auxiliary_results_provenance"] == "unverified_historical_artifacts"
    if manifest_before is not None:
        assert _sha256(canon_manifest) == manifest_before
