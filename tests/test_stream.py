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
    from traffic_conflict.trajectory.calibration import default_homography, pixels_to_metres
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
