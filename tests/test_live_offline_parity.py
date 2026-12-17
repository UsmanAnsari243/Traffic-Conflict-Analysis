"""ARCH-2: LiveConflictDetector vs offline track_video + analyse parity on ego-mount suppression and conflict tier."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd

from traffic_conflict.pipeline.run_pipeline import analyse
from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.risk.scorer import rule_score
from traffic_conflict.tracking import tracker
from traffic_conflict.trajectory.calibration import default_homography
from traffic_conflict.trajectory.motion import tracks_to_trajectories


def _build_synthetic_moving_clip(path, *, w: int = 640, h: int = 360, fps: float = 20.0, n_frames: int = 16):
    """Render textured moving-camera clip and deterministic world-consistent car boxes + 1 ego-mount box."""
    rng = np.random.default_rng(42)
    H = default_homography(w, h)
    g2p = np.linalg.inv(H)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (1400, 800), dtype=np.uint8), (0, 0), 1.3)
    tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    tex2world = np.array([[1 / 16.0, 0.0, -25.0], [0.0, 1 / 16.0, -5.0], [0.0, 0.0, 1.0]])

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()

    # Ego drives at +10 m/s along +y (road center in default_homography is around x=12 m).
    # Track 1 (id=1): car ahead in lane at x=12.0, y=22.0 + 1.0*t (never overlaps Track 2 in pixel space).
    # Track 2 (id=2): vehicle converging laterally from x=16.5 - 5.0*t at y=22.0 + 1.0*t,
    # reaching 2.75 m gap at t=0.75 s with closing speed 5.0 m/s (TTC ~ 0.55 s -> high risk).
    # Track 9 (id=9): static lower-frame ego-mount/handlebar box glued to bottom of screen.
    per_frame_dets: list[list[dict]] = []
    for f in range(n_frames):
        t = f / fps
        ey = 10.0 * t
        w2c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -ey], [0.0, 0.0, 1.0]])
        frame = cv2.warpPerspective(tex, g2p @ w2c @ tex2world, (w, h))

        dets_f: list[dict] = []
        for tid, wx, wy in ((1, 12.0, 22.0 + 1.0 * t), (2, 16.5 - 5.0 * t, 22.0 + 1.0 * t)):
            cy_cam = max(wy - ey, 4.0)
            foot = cv2.perspectiveTransform(np.array([[[wx, cy_cam]]], dtype=np.float32), g2p)[0][0]
            edge = cv2.perspectiveTransform(np.array([[[wx + 0.7, cy_cam]]], dtype=np.float32), g2p)[0][0]
            half_w = max(12.0, min(22.0, abs(float(edge[0] - foot[0]))))
            bh = 0.85 * (2.0 * half_w)
            x1, y2 = float(foot[0] - half_w), float(np.clip(foot[1], 0.42 * h, h - 4))
            x2, y1 = float(foot[0] + half_w), float(max(10.0, y2 - bh))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (40, 120, 220), -1)
            dets_f.append({"id": tid, "cls": 2, "conf": 0.90, "box": [x1, y1, x2, y2]})

        # Ego-mount hood/handlebar strip glued to bottom border
        hood = [120.0, 0.85 * h, 520.0, 0.98 * h]
        cv2.rectangle(frame, (int(hood[0]), int(hood[1])), (int(hood[2]), int(hood[3])), (25, 25, 25), -1)
        dets_f.append({"id": 9, "cls": 2, "conf": 0.85, "box": hood})

        per_frame_dets.append(dets_f)
        writer.write(frame)
    writer.release()
    return H, per_frame_dets


def test_live_and_offline_parity_on_ego_mount_suppression_and_conflict_tier(tmp_path, monkeypatch):
    w, h, fps = 640, 360, 20.0
    video_path = tmp_path / "parity.mp4"
    H, per_frame_dets = _build_synthetic_moving_clip(video_path, w=w, h=h, fps=fps, n_frames=16)

    # 1. Run LiveConflictDetector on the clip with mocked YOLO tracker output
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    cap.release()
    assert len(frames) == 16

    live_conflicts: list[dict] = []
    with patch("traffic_conflict.pipeline.stream.YOLO") as mock_yolo_cls:
        inst = MagicMock()
        mock_yolo_cls.return_value = inst
        inst.names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}

        det = LiveConflictDetector(
            weights="mock.pt",
            homography=H.copy(),
            model_path=None,
            fps_default=fps,
            mode="fast",
            auto_scale=False,
        )
        for f, frame in enumerate(frames):
            dets_f = per_frame_dets[f]
            boxes = MagicMock()
            boxes.id.int().tolist.return_value = [d["id"] for d in dets_f]
            boxes.xyxy.tolist.return_value = [d["box"] for d in dets_f]
            boxes.cls.int().tolist.return_value = [d["cls"] for d in dets_f]
            boxes.conf.tolist.return_value = [d["conf"] for d in dets_f]
            res = MagicMock()
            res.boxes = boxes
            inst.track.return_value = [res]

            _, conflicts = det.process_frame(
                frame,
                timestamp=f / fps,
                prev_frame=(frames[f - 1] if f > 0 else None),
                prev_dt=(1.0 / fps if f > 0 else None),
            )
            live_conflicts.extend(conflicts)

    assert det.camera_mode == "moving"
    live_ids = {t["id"] for t in det.latest_tracks}
    assert 9 not in live_ids
    assert {1, 2}.issubset(live_ids)
    live_pair_12 = [c for c in live_conflicts if {int(c["id_a"]), int(c["id_b"])} == {1, 2}]
    assert live_pair_12, f"Expected live conflict between track 1 and 2, got {live_conflicts}"
    assert any(c["level"] == "high" for c in live_pair_12)

    # 2. Run offline track_video + tracks_to_trajectories + analyse on the exact same clip & boxes
    def _make_results():
        out = []
        for dets_f in per_frame_dets:
            boxes = MagicMock()
            boxes.id.int().tolist.return_value = [d["id"] for d in dets_f]
            boxes.xyxy.tolist.return_value = [d["box"] for d in dets_f]
            boxes.cls.int().tolist.return_value = [d["cls"] for d in dets_f]
            boxes.conf.tolist.return_value = [d["conf"] for d in dets_f]
            res = MagicMock()
            res.boxes = boxes
            out.append(res)
        return out

    fake_model = type(
        "FakeYolo",
        (),
        {
            "track": lambda self, **kw: _make_results(),
            "names": {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"},
        },
    )()

    tracks_df, _ = tracker.track_video(
        str(video_path),
        scene_id="parity",
        weights="x.pt",
        model=fake_model,
        multiscale=False,
        assign_display_ids=False,
    )
    offline_ids = {int(t) for t in tracks_df["track_id"].unique()}
    assert 9 not in offline_ids
    assert offline_ids == live_ids

    traj = tracks_to_trajectories(tracks_df, H.copy(), fps, video_path=str(video_path), frame_dims=(w, h))

    class _RuleStubScorer:
        model = None
        feature_cols = None

        def score(self, pairs_df: pd.DataFrame) -> np.ndarray:
            return rule_score(pairs_df).to_numpy()

    class _NoopExplainer:
        def explain(self, ev_df: pd.DataFrame) -> pd.DataFrame:
            return pd.DataFrame({
                "event_id": ev_df["event_id"],
                "top_features": ["ttc_2d"] * len(ev_df),
                "explanation": ["parity"] * len(ev_df),
            })

    _, events = analyse(
        traj,
        model_path="",
        out_dir=str(tmp_path / "offline_out"),
        scorer=_RuleStubScorer(),
        explainer=_NoopExplainer(),
        n_counterfactuals=0,
        compute_min_cut=False,
    )
    offline_pair_12 = events[
        events.apply(lambda r: {int(r["track_id_a"]), int(r["track_id_b"])} == {1, 2}, axis=1)
    ]
    assert not offline_pair_12.empty
    assert "high" in set(offline_pair_12["risk_level"].astype(str))
