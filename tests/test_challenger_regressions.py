"""Regression tests for boundary, floating-point, and evaluation-provenance defects."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from scripts import evaluate
from traffic_conflict.analytics.signals import analyze_signal_safety
from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.risk.manifest import build_dataset_manifest
from traffic_conflict.trajectory.calibration import pinhole_homography


def test_live_odometry_rejects_mismatched_prev_frame_dtype_and_non_numeric_dt() -> None:
    """P6-5/PERF-3: mismatched prev_frame dtype (e.g. float32) or bad prev_dt must fall back cleanly, not crash."""
    h, w = 180, 320
    H = pinhole_homography(w, h, w * 0.5, h * 0.32, focal_px=0.78 * w, cam_height_m=1.45)

    det = LiveConflictDetector.__new__(LiveConflictDetector)
    det.homography = H
    det.camera_mode = "static"
    det.ego_speed_kmh = None
    det._ego_masks = []

    frame0 = np.full((h, w, 3), 110, dtype=np.uint8)
    for x in range(20, w - 20, 28):
        for y in range(int(0.45 * h), h - 16, 20):
            frame0[y : y + 5, x : x + 5] = (230, 230, 230)
    frame1 = frame0.copy()
    assert det._update_live_odometry(frame0, 0.0, []) is None

    bad_dtype_prev = frame0.astype(np.float32) / 255.0
    res_dtype = det._update_live_odometry(frame1, 0.05, [], prev_frame=bad_dtype_prev, prev_dt=0.033)
    assert res_dtype is None or (isinstance(res_dtype, tuple) and len(res_dtype) == 3)

    res_bad_dt = det._update_live_odometry(frame1, 0.10, [], prev_frame=frame0, prev_dt="bad")  # type: ignore[arg-type]
    assert res_bad_dt is None or (isinstance(res_bad_dt, tuple) and len(res_bad_dt) == 3)


def test_stop_line_orthogonal_heading_does_not_false_positive_from_cos_90_epsilon() -> None:
    """N-E-6: trajectory parallel to stop line (orthogonal to 90 deg approach) has dot=0 and must not trigger."""
    traj = pd.DataFrame({
        "track_id": [1, 1],
        "t": [1.0, 2.0],
        "x": [-2.0, 2.0],
        "y": [0.0, 0.0],
        "speed": [5.0, 5.0],
        "cls": ["car", "car"],
    })
    sig_tl = [{"signal_group": "SG1", "timestamp_s": 0.0, "duration_s": 5.0, "state": "red", "confidence": 0.99}]
    sl_90 = [{"name": "Northbound", "signal_group": "SG1", "p1": [0.0, -5.0], "p2": [0.0, 5.0], "approach_heading_deg": 90.0}]
    sl_270 = [{"name": "Southbound", "signal_group": "SG1", "p1": [0.0, -5.0], "p2": [0.0, 5.0], "approach_heading_deg": 270.0}]

    res_90 = analyze_signal_safety(traj, sig_tl, sl_90)
    res_270 = analyze_signal_safety(traj, sig_tl, sl_270)

    assert res_270["potential_red_light_entries"] == 0
    assert res_90["potential_red_light_entries"] == 0


def test_train_detector_main_defaults_to_offline_unless_allow_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4: train_detector.main defaults to offline and refuses auto-download unless --allow-download is passed."""
    import train_detector as td

    real_cfg = td.load_detector_dataset_cfg()
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    monkeypatch.setattr(td, "ROOT", fake_root)
    monkeypatch.setattr(td, "load_detector_dataset_cfg", lambda: real_cfg)

    download_calls: list[str] = []

    def fake_check_det_dataset(source_yaml: str) -> dict[str, str]:
        download_calls.append(source_yaml)
        ds_dir = tmp_path / "downloaded_kitti"
        for sp in ("train", "val"):
            img_d = ds_dir / "images" / sp
            lbl_d = ds_dir / "labels" / sp
            img_d.mkdir(parents=True, exist_ok=True)
            lbl_d.mkdir(parents=True, exist_ok=True)
            (img_d / "0001.jpg").write_bytes(b"stub")
            (lbl_d / "0001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        return {"path": str(ds_dir), "train": "images/train", "val": "images/val"}

    fake_utils = SimpleNamespace(check_det_dataset=fake_check_det_dataset)
    fake_data = SimpleNamespace(utils=fake_utils)
    fake_ultra = SimpleNamespace(YOLO=object, data=fake_data)

    with patch.dict(
        sys.modules,
        {
            "ultralytics": fake_ultra,
            "ultralytics.data": fake_data,
            "ultralytics.data.utils": fake_utils,
        },
    ):
        with pytest.raises(FileNotFoundError, match="Offline mode enabled"):
            td.main(["--dataset", "kitti", "--prepare-only"])
        assert download_calls == []

        with pytest.raises(FileNotFoundError, match="Offline mode enabled"):
            td.main(["--dataset", "kitti", "--prepare-only", "--offline", "--allow-download"])
        assert download_calls == []

        rc = td.main(["--dataset", "kitti", "--prepare-only", "--allow-download"])
        assert rc == 0
        assert len(download_calls) == 1
        assert (fake_root / "data" / "datasets" / "traffic_kitti" / "data.yaml").is_file()


def _feature_df(scene_id: str, n: int = 30) -> pd.DataFrame:
    ttc = np.linspace(0.6, 5.0, n)
    closing = np.linspace(12.0, 0.5, n)
    dist = np.linspace(4.0, 35.0, n)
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
        "heading_diff": np.full(n, 20.0),
        "lateral_closing": np.full(n, 0.3),
        "lat": np.full(n, 0.2),
        "abs_lat": np.full(n, 0.2),
        "max_decel": np.full(n, 2.0),
        "accel_min": np.full(n, -2.0),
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
        "label": (ttc < 1.8).astype(int),
        "label_ssm": (ttc < 1.5).astype(int),
    })


def test_comprehensive_metrics_provenance_matches_hybrid_dataset_manifest() -> None:
    """Published comprehensive_metrics.json must agree with dataset_manifest.json on hybrid provenance and real test scenes."""
    manifest = json.loads((ROOT / "data/manifests/dataset_manifest.json").read_text(encoding="utf-8"))
    comp = json.loads((ROOT / "evaluation/results/comprehensive_metrics.json").read_text(encoding="utf-8"))

    assert comp["is_synthetic_only_training"] is manifest["is_synthetic_only_training"]
    assert comp["data_provenance"] == manifest["data_provenance"]
    for real_test_scene in ("ngsim_us-101_seg0", "ngsim_us-101_seg1", "songdo_2022-10-05_P_AM1", "songdo_2022-10-05_P_AM2"):
        if real_test_scene in manifest["splits"]["test"]:
            assert real_test_scene in comp["test_scenes"]


def test_evaluate_default_mode_preserves_manifest_provenance_and_real_test_scenes(tmp_path: Path, monkeypatch) -> None:
    """Default evaluate.main() run must preserve hybrid manifest provenance and evaluate real held-out test scenes."""
    fdir = tmp_path / "data/processed/features/scenes"
    real_dir = tmp_path / "data/real/ngsim"
    manifest_path = tmp_path / "data/manifests/dataset_manifest.json"
    out_dir = tmp_path / "evaluation/results"
    fdir.mkdir(parents=True)
    real_dir.mkdir(parents=True)

    _feature_df("near_miss_s1").to_parquet(fdir / "near_miss_s1.parquet", index=False)
    _feature_df("near_miss_s2").to_parquet(fdir / "near_miss_s2.parquet", index=False)
    _feature_df("near_miss_s3").to_parquet(fdir / "near_miss_s3.parquet", index=False)
    _feature_df("ngsim_i-80_seg0").to_parquet(real_dir / "ngsim_i-80_seg0.parquet", index=False)
    _feature_df("ngsim_peachtree_seg0").to_parquet(real_dir / "ngsim_peachtree_seg0.parquet", index=False)
    _feature_df("ngsim_us-101_seg0").to_parquet(real_dir / "ngsim_us-101_seg0.parquet", index=False)

    build_dataset_manifest(
        train_scenes=["near_miss_s1", "ngsim_i-80_seg0"],
        val_scenes=["near_miss_s2", "ngsim_peachtree_seg0"],
        test_scenes=["near_miss_s3", "ngsim_us-101_seg0"],
        feature_dir=fdir,
        out_path=manifest_path,
        persist=True,
    )

    gt_df = pd.DataFrame([{"scene_id": "near_miss_s3", "pair_id": "1_2", "t_crit": 0.4, "measure": "TTC"}])
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "scenes_for", lambda split: ["near_miss_s2"] if split == "val" else ["near_miss_s3"])
    monkeypatch.setattr(evaluate, "_load_gt_any", lambda sc: gt_df.copy() if sc == "near_miss_s3" else pd.DataFrame())
    monkeypatch.setattr(evaluate, "MODELS", {})

    evaluate.main([
        "--base-only",
        "--out-dir",
        str(out_dir),
        "--feature-dir",
        str(fdir),
        "--real-dir",
        str(real_dir),
    ])

    comp = json.loads((out_dir / "comprehensive_metrics.json").read_text(encoding="utf-8"))
    assert comp["is_synthetic_only_training"] is False
    assert comp["data_provenance"] == "hybrid_synthetic_and_real_trajectory"
    assert "ngsim_us-101_seg0" in comp["test_scenes"]
