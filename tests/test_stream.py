"""Tests for the live streaming conflict detection module."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from traffic_conflict.pipeline.stream import LiveConflictDetector


@pytest.fixture
def mock_yolo():
    with patch("traffic_conflict.pipeline.stream.YOLO") as mock:
        instance = MagicMock()
        mock.return_value = instance

        # Mock track result with two converging vehicles
        def make_boxes():
            boxes = MagicMock()
            boxes.id = MagicMock()
            boxes.id.int().tolist.return_value = [1, 2]
            boxes.xyxy.tolist.return_value = [
                [100, 200, 150, 260],
                [180, 205, 230, 265],
            ]
            boxes.cls.int().tolist.return_value = [2, 2]  # car
            return boxes

        res = MagicMock()
        res.boxes = make_boxes()
        instance.track.return_value = [res]
        yield mock


def test_pixel_to_world():
    detector = LiveConflictDetector.__new__(LiveConflictDetector)
    detector.homography = None
    detector._frame_size = (640, 480)
    # no calibration: the same generic road perspective as uploaded videos (not a flat 5 cm/pixel)
    from traffic_conflict.trajectory.calibration import (
        default_homography,
        pixels_to_metres,
    )
    gx, gy = detector.pixel_to_world(100.0, 400.0)
    ex, ey = pixels_to_metres(default_homography(640, 480), [[100.0, 400.0]])[0]
    assert (gx, gy) == (pytest.approx(ex, abs=1e-4), pytest.approx(ey, abs=1e-4))
    far = detector.pixel_to_world(320.0, 200.0)[1]
    near = detector.pixel_to_world(320.0, 450.0)[1]
    assert far > near            # higher in the picture = farther away


def test_stream_detector_process_frame(mock_yolo):
    detector = LiveConflictDetector(
        weights="mock_weights.pt",
        homography=None,
        model_path=None,  # Rule-based fallback
        conf=0.3,
        fps_default=25.0,
    )

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Process multiple frames to build kinematic velocity
    for i in range(5):
        annotated, conflicts = detector.process_frame(frame, timestamp=i * 0.04)

    assert annotated is not None
    assert annotated.shape == (480, 640, 3)
    assert isinstance(conflicts, list)
    assert detector.frame_count == 5
    assert detector.tracker == "botsort.yaml"
    call_kwargs = mock_yolo.return_value.track.call_args.kwargs
    assert call_kwargs["tracker"] == "botsort.yaml"
    assert "device" in call_kwargs and "half" in call_kwargs


def test_stream_detector_fuses_rider_enriches_indicators_and_tags_vru():
    with patch("traffic_conflict.pipeline.stream.YOLO") as mock_yolo:
        instance = MagicMock()
        mock_yolo.return_value = instance

        # Frame sequence: car (id=1) driving rapidly toward cyclist (bike id=2 + rider person id=3)
        def side_effect(*args, **kwargs):
            idx = instance.track.call_count
            boxes = MagicMock()
            boxes.id.int().tolist.return_value = [1, 2, 3]
            x_car = 110.0 + idx * 14.0
            boxes.xyxy.tolist.return_value = [
                [x_car, 280.0, x_car + 55.0, 340.0],   # oncoming/closing car
                [290.0, 290.0, 330.0, 345.0],          # bicycle
                [296.0, 255.0, 324.0, 320.0],          # rider overlapping above bicycle
            ]
            boxes.cls.int().tolist.return_value = [2, 1, 0]  # car, bicycle, person
            boxes.conf.tolist.return_value = [0.9, 0.85, 0.88]
            res = MagicMock()
            res.boxes = boxes
            return [res]

        instance.track.side_effect = side_effect
        detector = LiveConflictDetector(
            weights="mock_weights.pt",
            homography=None,
            model_path=None,
            conf=0.25,
            fps_default=25.0,
            tracker="bytetrack",
        )
        assert detector.tracker == "bytetrack.yaml"

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        conflicts = []
        for i in range(6):
            annotated, conflicts = detector.process_frame(frame, timestamp=i * 0.04)

        assert annotated.shape == (480, 640, 3)
        # Rider track 3 should be fused into bicycle track 2 after >= 3 shared frames
        assert 3 not in detector.tracks_history
        assert 2 in detector.tracks_history
        assert len(conflicts) >= 1
        c0 = conflicts[0]
        assert {c0["id_a"], c0["id_b"]} == {1, 2}
        assert c0["vru_involved"] is True
        assert "psd" in c0 and np.isfinite(c0["psd"])
        assert "delta_v_kmh" in c0 and c0["delta_v_kmh"] > 0.0


def test_export_detector_cli_and_mocked_export(tmp_path):
    import hashlib

    from scripts.export_detector import main as export_main
    from scripts.export_detector import parse_args

    args = parse_args(["--weights", "models/detector/yolo26n.pt", "--format", "openvino", "--half", "--dynamic"])
    assert args.format == "openvino" and args.half is True and args.dynamic is True

    pt = tmp_path / "yolo26n.pt"
    pt.write_bytes(b"pt")
    with patch("ultralytics.YOLO") as mock_yolo:
        mock_yolo.return_value.export.return_value = str(tmp_path / "yolo26n.onnx")
        assert export_main(["--weights", str(pt), "--format", "onnx"]) == 1       # unregistered: not loaded
        rc = export_main(["--weights", str(pt), "--format", "onnx", "--dynamic", "--simplify",
                          "--sha256", hashlib.sha256(b"pt").hexdigest()])
    assert rc == 0
    mock_yolo.return_value.export.assert_called_once()

