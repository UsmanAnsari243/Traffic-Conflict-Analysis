"""N-J-6: the command-line video run writes the same report the server does, under outputs/ only."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_video  # noqa: E402


def test_video_run_writes_report_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TCA_DB_PATH", str(tmp_path / "t.db"))
    video = tmp_path / "road.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(10):
        out.write(np.zeros((240, 320, 3), np.uint8))
    out.release()
    empty = pd.DataFrame(columns=["frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "scene_id"])
    monkeypatch.setattr(run_video, "track_video", lambda *a, **k: (empty, 10.0))     # no detector weights needed
    monkeypatch.setattr(run_video, "analyse", lambda *a, **k: (pd.DataFrame(), pd.DataFrame()))   # nor a model
    assert run_video.main(["--video", str(video), "--model", "unused.joblib"]) == 0

    report = json.loads((tmp_path / "outputs" / "road" / "report.json").read_text(encoding="utf-8"))
    assert report["job_id"] == "road" and report["video_filename"] == "road.mp4"
    assert report["assessment"]["status"] == "not_evaluated" and report["surrogate_conflict_score"] is None
    assert not (tmp_path / "evaluation").exists() and not (tmp_path / "t.db").exists()     # no history row
