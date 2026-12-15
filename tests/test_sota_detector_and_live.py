"""Tests for SOTA traffic detector dataset training, multi-scale fusion, class voting & live streaming."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def test_detector_dataset_remapping_and_hybrid_prepare(tmp_path):
    import train_detector as td

    cfg_data = td.load_detector_dataset_cfg()

    # Create synthetic tiny KITTI + VisDrone sources
    for ds_name, split_lbl in (
        ("kitti", "0 0.5 0.5 0.2 0.2\n5 0.3 0.6 0.08 0.14\n7 0.1 0.1 0.05 0.05\n"),
        ("visdrone", "8 0.4 0.5 0.25 0.18\n9 0.7 0.7 0.06 0.12\n"),
    ):
        for sp in ("train", "val"):
            img_dir = tmp_path / ds_name / "images" / sp
            lbl_dir = tmp_path / ds_name / "labels" / sp
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(img_dir / "0001.jpg"), img)
            (lbl_dir / "0001.txt").write_text(split_lbl, encoding="utf-8")

    def fake_resolver(src_yaml: str):
        key = "kitti" if "kitti" in src_yaml.lower() else "visdrone"
        return {"path": str(tmp_path / key), "train": "images/train", "val": "images/val"}

    out_yaml = td.prepare_traffic_dataset(
        "hybrid",
        cfg_data,
        out_root=tmp_path / "merged",
        dataset_resolver=fake_resolver,
    )
    assert out_yaml.is_file()
    parsed = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert parsed["names"] == {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}

    train_imgs = list((tmp_path / "merged" / "images" / "train").glob("*"))
    assert len(train_imgs) == 2

    kitti_lbl = (tmp_path / "merged" / "labels" / "train" / "kitti_0001.txt").read_text(encoding="utf-8").splitlines()
    # car(0)->car(2), cyclist(5)->bicycle(1), misc(7)->dropped
    assert [int(ln.split()[0]) for ln in kitti_lbl] == [2, 1]

    vd_lbl = (tmp_path / "merged" / "labels" / "train" / "visdrone_0001.txt").read_text(encoding="utf-8").splitlines()
    # bus(8)->bus(4), motor(9)->motorcycle(3)
    assert [int(ln.split()[0]) for ln in vd_lbl] == [4, 3]


def test_dynamic_class_resolution_multiscale_fusion_and_category_voting():
    from traffic_conflict.tracking.tracker import (
        MultiScaleTrafficDetector,
        fuse_multiscale_detections,
        resolve_model_class_ids,
        stabilize_track_categories,
    )

    # 1. Dynamic class ID resolution works for 6-class fine-tuned and 80-class COCO models
    m6 = MagicMock()
    m6.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}
    ids6, map6 = resolve_model_class_ids(m6)
    assert ids6 == [0, 1, 2, 3, 4, 5] and map6[4] == "bus" and map6[5] == "truck"

    # 2. Multi-scale horizon fusion retains distant crop cars, boosts matched pairs & drops bottom-clipped artifacts
    rect = (30, 20, 740, 270)  # crop_h = 250
    full_boxes = np.array([[420.0, 70.0, 446.0, 92.0]], dtype=np.float32)
    full_confs = np.array([0.45], dtype=np.float32)
    full_cls = ["car"]

    # Local coords inside crop (x0=30, y0=20):
    # - Matching distant car at [392, 51, 418, 73] -> maps to [422, 71, 448, 93]
    # - New far car missed in full frame [200, 110, 224, 130] -> maps to [230, 130, 254, 150]
    # - Clipped foreground artifact touching crop bottom [300, 160, 500, 250] -> dropped!
    crop_boxes = np.array([
        [392.0, 51.0, 418.0, 73.0],
        [200.0, 110.0, 224.0, 130.0],
        [300.0, 160.0, 500.0, 250.0],
    ], dtype=np.float32)
    crop_confs = np.array([0.52, 0.36, 0.70], dtype=np.float32)
    crop_cls = ["car", "car", "motorcycle"]

    fb, fc, fn = fuse_multiscale_detections(
        full_boxes, full_confs, full_cls,
        crop_boxes, crop_confs, crop_cls,
        rect, 768,
    )
    assert len(fb) == 2
    assert fn == ["car", "car"]
    assert float(fc[0]) > 0.52  # multi-scale boost for dual-scale detection

    # 3. Category voting locks flickering bus/car/truck onto dominant weighted class
    df = pd.DataFrame([
        {"scene_id": "s", "frame": 0, "track_id": 48, "cls": "bus", "conf": 0.85, "x1": 100.0, "y1": 100.0, "x2": 220.0, "y2": 180.0},
        {"scene_id": "s", "frame": 1, "track_id": 48, "cls": "bus", "conf": 0.87, "x1": 102.0, "y1": 100.0, "x2": 222.0, "y2": 180.0},
        {"scene_id": "s", "frame": 2, "track_id": 48, "cls": "car", "conf": 0.42, "x1": 104.0, "y1": 102.0, "x2": 180.0, "y2": 170.0},
    ])
    stable = stabilize_track_categories(df)
    assert set(stable["cls"]) == {"bus"}

    # 4. MultiScaleTrafficDetector end-to-end with real BoT-SORT tracker
    class _FakeBoxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = np.asarray(xyxy, dtype=np.float32)
            self.conf = np.asarray(conf, dtype=np.float32)
            self.cls = np.asarray(cls, dtype=np.float32)
        def __len__(self):
            return len(self.conf)

    class _FakeRes:
        def __init__(self, xyxy, conf, cls):
            self.boxes = _FakeBoxes(xyxy, conf, cls)

    mock_model = MagicMock()
    mock_model.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}
    mock_model.predict.side_effect = lambda source, **kw: [
        _FakeRes([[100, 180, 180, 240]], [0.80], [2]),
        _FakeRes([[220, 60, 246, 82]], [0.65], [2]),
    ]
    ms = MultiScaleTrafficDetector(mock_model, tracker_cfg="configs/traffic_botsort.yaml", multiscale=True, device_spec={"device": "cpu", "half": False})
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    for _ in range(3):
        out = ms.detect_and_track(frame)
    assert len(out) >= 1
    assert all(d["cls"] == "car" for d in out)


def test_dynamic_horizon_retains_tilted_highway_vehicles():
    from traffic_conflict.trajectory.calibration import (
        _trapezoid_homography_from_vp,
        homography_horizon_y,
    )
    from traffic_conflict.trajectory.motion import tracks_to_trajectories

    w, h = 768, 432
    # Low/tilted vanishing point near 0.12*h (~52px), common on wide-angle highway action cams
    H = _trapezoid_homography_from_vp(w * 0.55, 0.10 * h, w, h)
    v_h = homography_horizon_y(H, w)
    assert v_h is not None and v_h < 0.25 * h

    # Track driving straight ahead between y2=95..140 px (above old rigid 0.36*h=155.5 px cutoff)
    fps = 25.0
    rows = [
        {"scene_id": "tilt", "frame": f, "track_id": 12, "cls": "car", "conf": 0.72,
         "x1": 400.0, "y1": 75.0 + f * 1.2, "x2": 430.0, "y2": 95.0 + f * 1.5}
        for f in range(25)
    ]
    traj = tracks_to_trajectories(pd.DataFrame(rows), H, fps, frame_dims=(w, h))
    assert not traj.empty
    assert 12 in set(traj["track_id"])


def test_live_detector_populates_tracks_distances_and_ego_speed(tmp_path):
    from traffic_conflict.pipeline.stream import LiveConflictDetector
    from traffic_conflict.trajectory.calibration import default_homography

    rng = np.random.default_rng(7)
    w, h = 640, 360
    H = default_homography(w, h)
    g2p = np.linalg.inv(H)
    tex_w, tex_h = 800, 1600
    tex = cv2.GaussianBlur(rng.integers(0, 255, (tex_h, tex_w), dtype=np.uint8), (0, 0), 1.3)
    tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    tex2world = np.array([[1 / 16.0, 0, -25.0], [0, 1 / 16.0, -5.0], [0, 0, 1.0]])

    with patch("traffic_conflict.pipeline.stream.YOLO") as mock_yolo_cls:
        inst = MagicMock()
        mock_yolo_cls.return_value = inst
        inst.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}

        det = LiveConflictDetector(
            weights="mock.pt",
            homography=H,
            model_path=None,
            fps_default=20.0,
            mode="fast",
            auto_scale=False,
        )
        # Render 8 moving-camera frames with a lead car ahead
        for f in range(8):
            ey = f * (10.0 / 20.0)
            w2c = np.array([[1, 0, 0], [0, 1, -ey], [0, 0, 1.0]])
            frame = cv2.warpPerspective(tex, g2p @ w2c @ tex2world, (w, h))

            boxes = MagicMock()
            boxes.id.int().tolist.return_value = [11]
            # Car ahead on road around y2=220
            boxes.xyxy.tolist.return_value = [[290.0, 180.0, 350.0, 220.0]]
            # Flip raw prediction on frame 3 to verify rolling category stabilization
            boxes.cls.int().tolist.return_value = [5 if f == 3 else 4]
            boxes.conf.tolist.return_value = [0.25 if f == 3 else 0.90]
            res = MagicMock()
            res.boxes = boxes
            inst.track.return_value = [res]

            ann, _ = det.process_frame(frame, timestamp=f / 20.0)
            assert ann.shape == (h, w, 3)

        assert det.camera_mode == "moving"
        assert det.ego_speed_kmh is not None and det.ego_speed_kmh > 10.0
        assert len(det.latest_tracks) == 1
        t_info = det.latest_tracks[0]
        assert t_info["id"] == 11
        assert t_info["cls"] == "bus"  # locked onto high-conf bus rather than brief truck flicker
        assert t_info["distance_m"] > 5.0


def test_colab_notebook_valid_json_and_cells():
    nb_path = ROOT / "notebooks" / "colab_gpu_runner.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_ids = [c.get("id") for c in data.get("cells", [])]
    assert "cell-04-retrain" in cell_ids
    assert "cell-04b-detector" in cell_ids
    assert "cell-05-export" in cell_ids
    assert "cell-06-serve" in cell_ids
    assert "cell-07-batch" in cell_ids


def test_stitch_fragmented_tracks_lateral_cutin_vru_gate_and_no_demo_api(tmp_path, monkeypatch):
    import io

    from traffic_conflict.risk.scorer import kinematic_adjust
    from traffic_conflict.server import api_server
    from traffic_conflict.tracking.tracker import stitch_fragmented_tracks
    from traffic_conflict.trajectory.motion import filter_ego_tracks

    # 1. Occlusion split track stitching across a 4-frame gap
    rows = []
    for f in range(6):
        rows.append({"scene_id": "s", "frame": f, "track_id": 10, "cls": "car", "conf": 0.8,
                     "x1": 100.0 + f * 8.0, "y1": 200.0, "x2": 160.0 + f * 8.0, "y2": 250.0})
    for f in range(10, 15):
        rows.append({"scene_id": "s", "frame": f, "track_id": 25, "cls": "car", "conf": 0.85,
                     "x1": 100.0 + f * 8.0, "y1": 200.0, "x2": 160.0 + f * 8.0, "y2": 250.0})
    stitched = stitch_fragmented_tracks(pd.DataFrame(rows), max_gap_frames=8)
    assert stitched["track_id"].nunique() == 1
    assert set(stitched["track_id"]) == {10}

    # 2. Lateral cut-in right in front of the bottom border must NOT be dropped as ego hood
    w, h = 800, 450
    cut_rows = [
        {"scene_id": "cut", "frame": f, "track_id": 9, "cls": "car", "conf": 0.9,
         "x1": 40.0 + f * 35.0, "y1": 270.0, "x2": 320.0 + f * 35.0, "y2": 420.0}
        for f in range(10)
    ]
    clean, ego = filter_ego_tracks(pd.DataFrame(cut_rows), w, h)
    assert 9 not in ego and len(clean) == 10

    # 3. Kinematic gate honors MTTC, VRU margins & high-DRAC braking squeeze
    f_df = pd.DataFrame([
        {"distance": 11.0, "closing_speed": 6.0, "ttc_2d": 1.85, "ttc_obb": 1.85, "mttc": 1.4,
         "miss_distance": 0.5, "t_closest": 1.8, "speed_a": 10.0, "speed_b": 4.0,
         "collision_radius": 2.0, "vru_involved": 1, "drac": 4.2, "psd": 0.95},
    ])
    adj = kinematic_adjust(f_df, np.array([15.0]))
    assert float(adj[0]) >= 60.0

    # 4. No demo clip artifacts or /api/demo-analyze endpoint remain
    assert not (ROOT / "data/samples/demo_traffic.mp4").exists()
    assert not (ROOT / "scripts/create_sample_video.py").exists()

    monkeypatch.setattr(api_server, "ROOT", tmp_path)
    h_jobs = api_server.TrafficApiHandler.__new__(api_server.TrafficApiHandler)
    h_jobs.path = "/api/jobs"
    h_jobs.headers = {}
    h_jobs.wfile = io.BytesIO()
    h_jobs.send_response = MagicMock()
    h_jobs.send_header = MagicMock()
    h_jobs.end_headers = MagicMock()
    h_jobs.do_GET()
    jobs_payload = json.loads(h_jobs.wfile.getvalue().decode("utf-8"))
    assert "demo_available" not in jobs_payload

    h_demo = api_server.TrafficApiHandler.__new__(api_server.TrafficApiHandler)
    h_demo.path = "/api/demo-analyze"
    h_demo.headers = {"Content-Length": "0"}
    h_demo.rfile = io.BytesIO(b"")
    h_demo.wfile = io.BytesIO()
    h_demo.send_response = MagicMock()
    h_demo.send_error = MagicMock()
    h_demo.send_header = MagicMock()
    h_demo.end_headers = MagicMock()
    h_demo.do_POST()
    h_demo.send_error.assert_called_with(404, "Unknown endpoint")
