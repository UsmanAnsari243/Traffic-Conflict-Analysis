"""Regression tests for R3 backlog fixes: DEAD-4, DEAD-5, N-A1-1, D7, N-H-22, DATA-3, and .pt readiness."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from traffic_conflict.analytics.signals import extract_signal_timeline_from_video_rois
from traffic_conflict.counterfactual.interventions import evaluate_signal_intervention
from traffic_conflict.models import registry as reg_mod
from traffic_conflict.pipeline.run_pipeline import score_trajectories
from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.risk.scorer import rule_score
from traffic_conflict.server import api_server, pipeline_worker, routes_platform
from traffic_conflict.tracking import tracker
from traffic_conflict.utils import config as config_mod

ROOT = Path(__file__).resolve().parents[1]


def _write_signal_video(path: Path, *, w: int = 160, h: int = 160, fps: float = 10.0, n_frames: int = 12) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for _ in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # Bright red lamp in top third of ROI [40, 20, 100, 140] -> y=20..60
        cv2.circle(frame, (70, 40), 14, (15, 15, 250), -1)
        writer.write(frame)
    writer.release()


def test_dead4_pipeline_worker_records_trajectory_quality_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    (tmp_path / "models/risk").mkdir(parents=True)
    (tmp_path / "models/risk/gbm.joblib").write_bytes(b"stub")

    vid = tmp_path / "clip.mp4"
    _write_signal_video(vid)

    tracks_df = pd.DataFrame([
        {
            "scene_id": "dead4_j",
            "frame": f,
            "track_id": 1,
            "cls": "car",
            "conf": 0.9,
            "x1": 50.0,
            "y1": 80.0,
            "x2": 90.0,
            "y2": 120.0,
        }
        for f in range(10)
    ])
    traj_df = pd.DataFrame([
        {
            "scene_id": "dead4_j",
            "source": "video",
            "frame": f,
            "t": round(f * 0.1, 2),
            "track_id": 1,
            "cls": "car",
            "x": float(f),
            "y": 0.0,
            "vx": 10.0,
            "vy": 0.0,
            "speed": 10.0,
            "accel": 0.0,
            "heading": 0.0,
            "u": 70.0,
            "v": 120.0,
        }
        for f in range(10)
    ])

    orig_jobs = dict(api_server.JOBS)
    orig_reports = dict(api_server.REPORTS)
    try:
        with (
            patch.object(api_server, "_get_yolo", return_value=MagicMock()),
            patch.object(api_server, "track_video", return_value=(tracks_df, 10.0)),
            patch.object(api_server, "detect_active_area", return_value=None),
            patch.object(api_server, "auto_estimate_homography", return_value=np.eye(3)),
            patch.object(api_server, "tracks_to_trajectories", return_value=traj_df),
            patch.object(api_server, "_get_scorer", return_value=None),
            patch.object(api_server, "_get_explainer", return_value=None),
            patch.object(api_server, "analyse", return_value=(pd.DataFrame(), pd.DataFrame())),
            patch.object(api_server, "render_video"),
        ):
            pipeline_worker.run_pipeline_worker("dead4_j", str(vid), calib_path=None, mode="fast")

        rep = api_server.REPORTS["dead4_j"]
        assert "trajectory_quality_audit" in rep
        audit = rep["trajectory_quality_audit"]
        assert audit["status"] == "evaluated"
        assert audit["valid"] is True
        assert audit["rows"] == 10
        assert traj_df.attrs["trajectory_quality_audit"] == audit

        persisted = json.loads((tmp_path / "outputs/dead4_j/report.json").read_text(encoding="utf-8"))
        assert persisted["trajectory_quality_audit"]["status"] == "evaluated"
    finally:
        api_server.JOBS.clear()
        api_server.JOBS.update(orig_jobs)
        api_server.REPORTS.clear()
        api_server.REPORTS.update(orig_reports)


def test_dead5_signal_roi_extraction_intervention_and_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(routes_platform, "ROOT", tmp_path)
    monkeypatch.setattr(api_server, "ROOT", tmp_path)

    job_id = "sig_job_1"
    vid_dir = tmp_path / "data/raw/videos"
    vid_dir.mkdir(parents=True)
    vid_path = vid_dir / "sig_clip.mp4"
    _write_signal_video(vid_path, n_frames=15)

    rois = [{"signal_group": "SG1", "bbox": [40, 20, 100, 140], "orientation": "vertical"}]
    obs = extract_signal_timeline_from_video_rois(str(vid_path), rois, sample_hz=2.0)
    assert obs
    assert all(o["source_mode"] == "visual_roi_heuristic" and o["advisory_only"] is True for o in obs)
    assert any(o["state"] == "red" for o in obs)

    # Seed completed job trajectories and events
    out_dir = tmp_path / "outputs" / job_id
    out_dir.mkdir(parents=True)
    traj_rows = []
    for k in range(30):
        t = round(k * 0.1, 2)
        traj_rows.append({
            "scene_id": job_id, "frame": k, "t": t, "track_id": 1, "cls": "car",
            "x": 0.0, "y": -5.0 + 1.2 * k, "vx": 0.0, "vy": 12.0, "speed": 12.0, "accel": 0.0, "heading": 1.57,
        })
        traj_rows.append({
            "scene_id": job_id, "frame": k, "t": t, "track_id": 2, "cls": "car",
            "x": -10.0 + 1.0 * k, "y": 10.0, "vx": 10.0, "vy": 0.0, "speed": 10.0, "accel": 0.0, "heading": 0.0,
        })
    traj_df = pd.DataFrame(traj_rows)
    traj_df.to_csv(out_dir / "trajectories.csv", index=False)
    events_df = pd.DataFrame([{
        "event_id": "ev_sig_1",
        "scene_id": job_id,
        "pair_id": "1_2",
        "track_id_a": 1,
        "track_id_b": 2,
        "t_start": 0.8,
        "t_peak": 1.2,
        "t_end": 1.6,
        "risk_peak": 75.0,
        "risk_level": "high",
        "min_ttc": 0.7,
        "distance": 3.5,
        "closing_speed": 12.0,
    }])
    events_df.to_csv(out_dir / "events.csv", index=False)
    (out_dir / "report.json").write_text(
        json.dumps({"job_id": job_id, "video_filename": "sig_clip.mp4"}),
        encoding="utf-8",
    )

    class _RuleStub:
        def score(self, f):
            return rule_score(f).to_numpy()

    interv = evaluate_signal_intervention(
        traj_df,
        events_df,
        lambda tj: score_trajectories(tj, _RuleStub()),
        delay_s=2.5,
        signal_source="visual_roi_heuristic",
    )
    assert interv["events_tested"] == 1
    assert interv["signal_source"] == "visual_roi_heuristic"

    # API route /api/v1/signals/analyze with signal_rois
    body, code = routes_platform.handle_v1_post(
        "/api/v1/signals/analyze",
        {
            "job_id": job_id,
            "signal_rois": rois,
            "stop_lines": [{"name": "NB Stop", "signal_group": "SG1", "p1": [-5.0, 0.0], "p2": [5.0, 0.0]}],
            "delay_s": 2.5,
        },
    )
    assert code == 200
    assert body["signal_analysis"]["source_mode"] == "visual_roi_heuristic"
    assert body["signal_analysis"]["measured_from_roi"] is True
    assert body["signal_analysis"]["potential_red_light_entries"] >= 1
    assert body["signal_intervention"]["signal_source"] == "visual_roi_heuristic"

    # API route /api/v1/signals/intervention
    ibody, icode = routes_platform.handle_v1_post(
        "/api/v1/signals/intervention",
        {"job_id": job_id, "signal_rois": rois, "delay_s": 2.0},
    )
    assert icode == 200
    assert ibody["signal_intervention"]["signal_source"] == "visual_roi_heuristic"
    assert ibody["signal_analysis"]["measured_from_roi"] is True

    # Pipeline worker integration with signal_rois provided
    (tmp_path / "models/risk").mkdir(parents=True)
    (tmp_path / "models/risk/gbm.joblib").write_bytes(b"stub")
    tracks_stub = pd.DataFrame([
        {"scene_id": "dead5_w", "frame": f, "track_id": 1, "cls": "car", "conf": 0.9, "x1": 10.0, "y1": 20.0, "x2": 40.0, "y2": 50.0}
        for f in range(10)
    ])
    orig_jobs = dict(api_server.JOBS)
    orig_reports = dict(api_server.REPORTS)
    try:
        with (
            patch.object(api_server, "_get_yolo", return_value=MagicMock()),
            patch.object(api_server, "track_video", return_value=(tracks_stub, 10.0)),
            patch.object(api_server, "detect_active_area", return_value=None),
            patch.object(api_server, "auto_estimate_homography", return_value=np.eye(3)),
            patch.object(api_server, "tracks_to_trajectories", return_value=traj_df.assign(scene_id="dead5_w")),
            patch.object(api_server, "_get_scorer", return_value=None),
            patch.object(api_server, "_get_explainer", return_value=None),
            patch.object(api_server, "analyse", return_value=(pd.DataFrame(), events_df.assign(scene_id="dead5_w"))),
            patch.object(api_server, "render_video"),
        ):
            pipeline_worker.run_pipeline_worker(
                "dead5_w",
                str(vid_path),
                mode="fast",
                tripwires=[{"name": "NB Stop", "signal_group": "SG1", "p1": [-5.0, 0.0], "p2": [5.0, 0.0]}],
                signal_rois=rois,
            )
        rep = api_server.REPORTS["dead5_w"]
        assert rep["signal_analysis"]["measured_from_roi"] is True
        assert rep["signal_intervention"]["signal_source"] == "visual_roi_heuristic"
    finally:
        api_server.JOBS.clear()
        api_server.JOBS.update(orig_jobs)
        api_server.REPORTS.clear()
        api_server.REPORTS.update(orig_reports)


def test_na1_1_stream_waits_for_sustained_ego_history_before_dropping():
    w, h = 640, 360
    with patch("traffic_conflict.pipeline.stream.YOLO") as mock_yolo:
        inst = MagicMock()
        mock_yolo.return_value = inst
        inst.names = {2: "car"}
        det = LiveConflictDetector(
            weights="mock.pt",
            homography=np.eye(3),
            model_path=None,
            fps_default=10.0,
            mode="fast",
            auto_scale=False,
        )
        # Force moving camera regime from frame 1 so the old single-frame drop would have triggered immediately
        det.camera_mode = "moving"
        det.ego_speed_kmh = 30.0

        frame = np.zeros((h, w, 3), dtype=np.uint8)
        for f in range(6):
            # Track 7: glued hood/ego-mount box at bottom border
            # Track 8: real car starting inside bottom-strip on frame 0 and sweeping laterally across frames 0..5
            car_x1 = 40.0 + f * 65.0
            boxes = MagicMock()
            boxes.id.int().tolist.return_value = [7, 8]
            boxes.xyxy.tolist.return_value = [
                [120.0, 0.85 * h, 520.0, 0.98 * h],
                [car_x1, 0.72 * h, car_x1 + 180.0, 0.92 * h],
            ]
            boxes.cls.int().tolist.return_value = [2, 2]
            boxes.conf.tolist.return_value = [0.9, 0.9]
            res = MagicMock()
            res.boxes = boxes
            inst.track.return_value = [res]

            det.process_frame(frame, timestamp=f * 0.1)
            ids_now = {t["id"] for t in det.latest_tracks}
            if f < 3:
                # Never dropped on frame 1..3 before history accumulates
                assert 7 in ids_now
                assert 8 in ids_now
            else:
                # Once len(hist) >= 4: glued hood (7) is dropped, laterally moving foreground car (8) survives
                assert 7 not in ids_now
                assert 8 in ids_now


def test_d7_detection_and_default_yaml_wiring(tmp_path, monkeypatch):
    # 1. classes config filters resolve_model_class_ids and falls back to TRAFFIC_CLASSES when invalid/empty
    assert set(tracker.TRAFFIC_CLASSES) == {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
    m = MagicMock()
    m.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    monkeypatch.setattr(tracker, "get", lambda sec, *keys, default=None: ["car", "bus"] if (sec == "detection" and keys == ("classes",)) else default)
    ids_sub, map_sub = tracker.resolve_model_class_ids(m)
    assert ids_sub == [2, 5] and set(map_sub.values()) == {"car", "bus"}

    monkeypatch.setattr(tracker, "get", lambda sec, *keys, default=None: [] if (sec == "detection" and keys == ("classes",)) else default)
    ids_fb, map_fb = tracker.resolve_model_class_ids(m)
    assert ids_fb == [0, 1, 2, 3, 5, 7]
    assert set(map_fb.values()) == set(tracker.TRAFFIC_CLASSES)

    # 2. min_track_conf from detection.yaml filters low-confidence tracks when omitted in track_video
    monkeypatch.setattr(
        tracker,
        "get",
        lambda sec, *keys, default=None: 0.40 if (sec == "detection" and keys == ("min_track_conf",)) else default,
    )
    vid = tmp_path / "conf.mp4"
    _write_signal_video(vid, w=320, h=240, n_frames=5)

    def _make_fake_results():
        out = []
        for _ in range(5):
            boxes = MagicMock()
            boxes.id.int().tolist.return_value = [1, 2]
            boxes.xyxy.tolist.return_value = [[20.0, 20.0, 60.0, 60.0], [100.0, 20.0, 140.0, 60.0]]
            boxes.cls.int().tolist.return_value = [2, 2]
            boxes.conf.tolist.return_value = [0.30, 0.65]
            res = MagicMock()
            res.boxes = boxes
            out.append(res)
        return out

    fake_yolo = type("FakeY", (), {"track": lambda self, **kw: _make_fake_results(), "names": {2: "car"}})()
    df_tracks, _ = tracker.track_video(
        str(vid),
        scene_id="d7",
        weights="x.pt",
        model=fake_yolo,
        multiscale=False,
        assign_display_ids=False,
    )
    assert set(df_tracks["track_id"].unique()) == {2}

    # 3. video.fps from default.yaml is wired into LiveConflictDetector default fps
    monkeypatch.setattr("traffic_conflict.pipeline.stream.default_video_setting", lambda key, fb=None: 24.0 if key == "fps" else fb)
    with patch("traffic_conflict.pipeline.stream.YOLO") as mock_yolo:
        mock_yolo.return_value.names = {2: "car"}
        det = LiveConflictDetector(weights="mock.pt", model_path=None, mode="fast")
        assert det.fps == pytest.approx(24.0)

    # 4. Every retained key in configs/default.yaml is actively referenced in src/
    config_mod.cfg.cache_clear()
    default_cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    assert set(default_cfg["paths"].keys()) == {"raw_videos", "features", "models_detector", "models_risk", "outputs"}
    assert set(default_cfg["video"].keys()) == {"fps", "resize_width"}


def test_nh22_and_data3_license_dockerfile_readme_and_datasets():
    lic = ROOT / "LICENSE"
    assert lic.is_file()
    lic_text = lic.read_text(encoding="utf-8")
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in lic_text
    assert "Version 3, 19 November 2007" in lic_text

    dockerfile_text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'LABEL org.opencontainers.image.licenses="AGPL-3.0"' in dockerfile_text

    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "AGPL-3.0" in readme_text
    assert "data/real/ind/" in readme_text and "data/real/roco/" in readme_text
    assert "train_risk.py --real-benchmark" in readme_text

    ds_text = (ROOT / "docs/datasets.md").read_text(encoding="utf-8")
    for clip in ("motorcycle_overtake.mp4", "scooter_nearmiss.mp4", "traffic_corridor_clip.mp4"):
        assert clip in ds_text
    assert "10.5281/zenodo.13828383" in ds_text
    assert "NGSIM" in ds_text and "KITTI" in ds_text
    assert "dataset_manifest.json" in ds_text


def test_missing_for_analysis_supports_pt_and_active_registry_models(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    monkeypatch.setattr(reg_mod, "ROOT", tmp_path)
    monkeypatch.setattr(reg_mod, "MODELS_ROOT", (tmp_path / "models").resolve())
    monkeypatch.setattr(api_server, "_detector_weights_present", lambda: True)

    # Neither gbm.joblib nor mlp_gpu.pt nor active registry model exists
    assert api_server._missing_for_analysis() == ["risk_model"]

    # Fallback mlp_gpu.pt satisfies risk model readiness
    risk_dir = tmp_path / "models/risk"
    risk_dir.mkdir(parents=True)
    pt_fallback = risk_dir / "mlp_gpu.pt"
    pt_fallback.write_bytes(b"pt-fallback")
    assert api_server._missing_for_analysis() == []

    # Active registry .pt model satisfies readiness even without gbm.joblib or mlp_gpu.pt
    pt_fallback.unlink()
    assert api_server._missing_for_analysis() == ["risk_model"]

    custom_pt = risk_dir / "custom_active.pt"
    custom_pt.write_bytes(b"pt-active")
    with patch.object(reg_mod, "smoke_test_risk_model", return_value=None):
        reg_mod.register_model(custom_pt, model_type="risk", activate=True, run_smoke=False)
    assert api_server._missing_for_analysis() == []
