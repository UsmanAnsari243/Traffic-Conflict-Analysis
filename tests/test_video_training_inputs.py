"""SCI-1: live and uploaded video build pairs alike, and the explanations do not claim more than is known."""

from unittest.mock import MagicMock, patch

import numpy as np

from traffic_conflict.explainability.explainer import PHRASES
from traffic_conflict.pipeline import stream


def test_live_video_builds_pairs_with_the_same_distance_as_uploaded_video():
    seen, real = [], stream.build_pairs
    boxes = MagicMock()
    boxes.id.int().tolist.return_value = [1, 2]
    boxes.xyxy.tolist.return_value = [[100, 200, 150, 260], [180, 205, 230, 265]]
    boxes.cls.int().tolist.return_value = [2, 2]
    with patch.object(stream, "YOLO") as yolo, \
         patch.object(stream, "build_pairs", lambda traj, **kw: seen.append(kw) or real(traj, **kw)):
        yolo.return_value.track.return_value = [MagicMock(boxes=boxes)]
        detector = stream.LiveConflictDetector(weights="mock.pt", homography=None, model_path=None, fps_default=25.0)
        for i in range(5):
            detector.process_frame(np.zeros((480, 640, 3), dtype=np.uint8), timestamp=i * 0.04)
    assert seen and all(kw.get("max_dist", 30.0) == 30.0 for kw in seen)


def test_density_and_zone_are_described_as_what_they_are():
    assert "nearby" not in PHRASES["density"] and "frame" in PHRASES["density"]
    assert "junction" not in PHRASES["in_zone"]
