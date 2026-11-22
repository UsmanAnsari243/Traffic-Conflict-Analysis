"""CLI: python scripts/run_video.py --video data/raw/videos/x.mp4 [--calib configs/calib_x.json] runs the full pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2

from traffic_conflict.analytics.traffic_stats import compute_traffic_analytics
from traffic_conflict.pipeline.run_pipeline import analyse
from traffic_conflict.tracking.tracker import resolve_profile_spec, track_video
from traffic_conflict.trajectory.calibration import auto_estimate_homography, default_homography, load_homography
from traffic_conflict.trajectory.motion import detect_active_area, filter_ego_tracks, tracks_to_trajectories
from traffic_conflict.utils.visualization import render_video


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run full offline video conflict & traffic analytics pipeline")
    ap.add_argument("--video", required=True, help="Input video file path")
    ap.add_argument("--calib", default=None, help="Optional camera calibration JSON (auto-estimated if omitted)")
    ap.add_argument("--model", default="models/risk/gbm.joblib", help="Trained risk model path")
    ap.add_argument("--mode", default="balanced", choices=["fast", "balanced", "accurate", "sota"],
                    help="Detection/tracking profile (default: balanced)")
    ap.add_argument("--weights", default=None, help="Optional detector weights override")
    ap.add_argument("--tracker", default=None, help="Optional tracker YAML override")
    ap.add_argument("--speed-limit", type=float, default=50.0, help="Posted speed limit in km/h for compliance analytics")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scene = Path(args.video).stem

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    cap.release()

    spec = resolve_profile_spec(args.mode)
    tracks, proc_fps = track_video(
        args.video,
        scene,
        weights=args.weights or spec["weights"],
        conf=spec["conf"],
        tracker=args.tracker or spec["tracker"],
        imgsz=spec["imgsz"],
        multiscale=spec["multiscale"],
    )
    Path("data/interim/tracks").mkdir(parents=True, exist_ok=True)
    tracks.to_csv(f"data/interim/tracks/{scene}.csv", index=False)
    print(f"tracked {tracks.track_id.nunique()} vehicles at {proc_fps:.1f} FPS")

    zone = None
    tripwires = None
    active_area = None
    auto_cal = False
    has_calib = bool(args.calib and Path(args.calib).exists())
    if has_calib:
        calib = json.loads(Path(args.calib).read_text(encoding="utf-8"))
        zone = calib.get("zone_world")
        tripwires = calib.get("tripwires")
        H = load_homography(args.calib)
    else:
        active_area = detect_active_area(args.video)
        aw, ah = (active_area[2] - active_area[0], active_area[3] - active_area[1]) if active_area else (w, h)
        calib_tracks = tracks.copy()
        if active_area is not None and not calib_tracks.empty:
            calib_tracks[["x1", "x2"]] = (calib_tracks[["x1", "x2"]] - active_area[0]).clip(0, aw)
            calib_tracks[["y1", "y2"]] = (calib_tracks[["y1", "y2"]] - active_area[1]).clip(0, ah)
        calib_clean, _ = filter_ego_tracks(calib_tracks, aw, ah) if not calib_tracks.empty else (calib_tracks, set())
        H = auto_estimate_homography(args.video, calib_clean, aw, ah, active_area=active_area)
        H_def = default_homography(aw, ah)
        auto_cal = bool(H is not None and H_def is not None and not np.allclose(H, H_def, atol=1e-4))

    traj = tracks_to_trajectories(
        tracks, H, fps, video_path=args.video, frame_dims=(w, h),
        active_area=active_area, auto_scale=(not has_calib and not auto_cal),
    )
    traj["scene_id"] = scene
    Path("data/processed/trajectories").mkdir(parents=True, exist_ok=True)
    traj.to_csv(f"data/processed/trajectories/{scene}.csv", index=False)

    out_dir = Path("outputs") / scene
    pairs, events = analyse(traj, args.model, str(out_dir), zone=zone)
    print("events:", len(events))

    analytics = compute_traffic_analytics(
        traj, events=events, tripwires=tripwires, zone_world=zone, speed_limit_kmh=args.speed_limit,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "traffic_analytics.json").write_text(json.dumps(analytics, indent=2), encoding="utf-8")

    # Numbers the report needs for the detection/tracking section
    n_frames = int(tracks.frame.max()) + 1 if len(tracks) else 0
    stats = {
        "scene": scene,
        "video_fps": fps,
        "processing_fps": proc_fps,
        "frames": n_frames,
        "vehicles_tracked": int(tracks.track_id.nunique()),
        "detections": int(len(tracks)),
        "mean_confidence": float(tracks.conf.mean()) if len(tracks) else None,
        "mean_track_length_frames": float(tracks.groupby("track_id").size().mean()) if len(tracks) else None,
        "events": int(len(events)),
        "pairs_scored": int(len(pairs)),
    }
    Path("evaluation/results").mkdir(parents=True, exist_ok=True)
    Path(f"evaluation/results/video_stats_{scene}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if len(events) or len(tracks):
        render_video(args.video, tracks, events, f"outputs/{scene}/annotated.mp4", traj=traj, pairs=pairs, H=H)
    return 0


if __name__ == "__main__":
    sys.exit(main())
