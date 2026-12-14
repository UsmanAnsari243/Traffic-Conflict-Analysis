"""N-H-19 and N-J-7: paths with apostrophes and non-ASCII letters, and the field names of the CSV fallback."""

import cv2
import numpy as np
import pandas as pd

from traffic_conflict.detection.preprocess import extract_frames
from traffic_conflict.server import studio_bridge

AWKWARD = "O'Brien Straße 測試"


def _video(path, frames=3):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i * 60, np.uint8))
    writer.release()


def test_frames_are_really_written_into_an_awkward_folder(tmp_path):
    video = tmp_path / "plain.mp4"
    _video(video)
    written = extract_frames(str(video), str(tmp_path / AWKWARD))
    assert len(written) == 3
    for name in written:
        data = np.fromfile(name, np.uint8)              # raises if the file is not there
        assert cv2.imdecode(data, cv2.IMREAD_COLOR).shape == (48, 64, 3)


def test_dashboard_reads_the_column_names_the_pipeline_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_bridge, "OUT_ROOT", tmp_path)
    (tmp_path / "j1").mkdir()
    pd.DataFrame([{"event_id": "e1", "distance_sigma_m": 0.42, "pair_confidence": 0.77,
                   "pair_validity": "low_confidence"}]).to_csv(tmp_path / "j1" / "events.csv", index=False)
    report = {"job_id": "j1", "video_filename": "a.mp4", "video_duration_s": 5.0, "vehicles_analyzed": 2,
              "total_conflicts": 1, "events": [{"event_id": "e1", "track_a": 1, "track_b": 2, "risk_score": 70,
                                                "time_s": 1.0}]}
    event = studio_bridge.convert_video_report_to_studio_dashboard(report)["events"]["j1"]["events"][0]
    assert (event["uncertainty_m"], event["confidence"], event["validity"]) == (0.42, 0.77, "low_confidence")
