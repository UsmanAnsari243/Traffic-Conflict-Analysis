"""CLI: python scripts/run_video.py --video data/raw/videos/x.mp4 [--calib configs/calib_x.json] runs the full pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
import pandas as pd

from traffic_conflict.analytics.traffic_stats import compute_traffic_analytics
from traffic_conflict.pipeline.run_pipeline import analyse
from traffic_conflict.server.api_server import _build_report_dict
from traffic_conflict.tracking.tracker import resolve_profile_spec, track_video
from traffic_conflict.trajectory.calibration import (
    auto_estimate_homography,
    default_homography,
    fit_homography,
)
from traffic_conflict.trajectory.motion import (
    detect_active_area,
    filter_ego_tracks,
    tracks_to_trajectories,
)
from traffic_conflict.utils.visualization import render_video


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run full offline video conflict & traffic analytics pipeline")
    ap.add_argument("--video", required=True, help="Input video file path")
    ap.add_argument("--calib", default=None, help="Optional camera calibration JSON (auto-estimated if omitted)")
    ap.add_argument("--model", default="active", help="Registered risk model file (default: the active one)")
    ap.add_argument("--mode", default="balanced", choices=["fast", "balanced", "accurate", "sota"],
                    help="Detection/tracking profile (default: balanced)")
    ap.add_argument("--weights", default=None, help="Optional detector weights override")
    ap.add_argument("--tracker", default=None, help="Optional tracker YAML override")
    ap.add_argument("--speed-limit", type=float, default=50.0, help="Posted speed limit in km/h for compliance analytics")
    return ap.parse_args(argv)


def validate_video_path(video_arg: str) -> tuple[Path, float, int, int, int]:
    """Validate that --video exists, is a readable video file, and has valid dimensions & frames."""
    vpath = Path(video_arg)
    if not vpath.exists():
        print(f"Error: Video file not found: '{vpath}'. Provide a valid path to an existing video file.", file=sys.stderr)
        raise SystemExit(2)
    if not vpath.is_file():
        print(f"Error: Video path is not a file: '{vpath}'.", file=sys.stderr)
        raise SystemExit(2)

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        cap.release()
        print(f"Error: Could not open video file with OpenCV: '{vpath}'. Ensure the file is a valid video container.", file=sys.stderr)
        raise SystemExit(2)

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, first_frame = cap.read()
    cap.release()

    if not ok or first_frame is None or first_frame.size == 0:
        print(f"Error: Could not decode frames from video: '{vpath}' (frame_count={frame_count}).", file=sys.stderr)
        raise SystemExit(2)
    if w <= 0 or h <= 0:
        h, w = first_frame.shape[:2]
    if frame_count <= 0:
        frame_count = 1
    if w <= 0 or h <= 0:
        print(f"Error: Invalid video dimensions ({w}x{h}) for '{vpath}'.", file=sys.stderr)
        raise SystemExit(2)
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 25.0
    return vpath, fps, w, h, frame_count


def validate_and_load_calibration(calib_arg: str) -> tuple[dict, np.ndarray]:
    """Validate that --calib exists and contains either a 3x3 H/homography matrix or >=4 pixel_pts & world_pts."""
    cpath = Path(calib_arg)
    if not cpath.exists():
        print(f"Error: Calibration file not found: '{cpath}'. Check the --calib path or omit --calib for auto-calibration.", file=sys.stderr)
        raise SystemExit(2)
    if not cpath.is_file():
        print(f"Error: Calibration path is not a file: '{cpath}'.", file=sys.stderr)
        raise SystemExit(2)
    try:
        calib = json.loads(cpath.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        print(f"Error: Malformed JSON in calibration file '{cpath}': {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    if not isinstance(calib, dict):
        print(f"Error: Calibration file '{cpath}' must contain a JSON object.", file=sys.stderr)
        raise SystemExit(2)

    H_raw = calib.get("H") if "H" in calib else calib.get("homography")
    if H_raw is not None:
        try:
            H = np.asarray(H_raw, dtype=float)
        except Exception as exc:
            print(f"Error: Invalid homography matrix in '{cpath}': {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        if H.shape != (3, 3) or not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
            print(f"Error: Homography matrix in '{cpath}' must be a finite, non-singular 3x3 matrix.", file=sys.stderr)
            raise SystemExit(2)
        return calib, H

    px = calib.get("pixel_pts")
    wd = calib.get("world_pts")
    if (
        isinstance(px, list)
        and isinstance(wd, list)
        and len(px) >= 4
        and len(px) == len(wd)
    ):
        try:
            px_arr = np.asarray(px, dtype=np.float32)
            wd_arr = np.asarray(wd, dtype=np.float32)
            if px_arr.ndim != 2 or px_arr.shape[1] != 2 or wd_arr.ndim != 2 or wd_arr.shape[1] != 2:
                raise ValueError("each point must be a [x, y] pair")
            H = fit_homography(px_arr, wd_arr)
        except Exception as exc:
            print(f"Error: Invalid pixel_pts/world_pts in '{cpath}': {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        if H is None or getattr(H, "shape", None) != (3, 3) or not np.isfinite(H).all():
            print(f"Error: Could not fit valid 3x3 homography from points in '{cpath}'.", file=sys.stderr)
            raise SystemExit(2)
        return calib, H

    print(
        f"Error: Calibration file '{cpath}' must specify either a 3x3 'H'/'homography' matrix "
        "or at least 4 matching 'pixel_pts' and 'world_pts' pairs.",
        file=sys.stderr,
    )
    raise SystemExit(2)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    vpath, fps, w, h, _ = validate_video_path(args.video)
    video_str = str(vpath)
    scene = vpath.stem

    calib = None
    H = None
    has_calib = args.calib is not None and str(args.calib).strip() != ""
    if has_calib:
        calib, H = validate_and_load_calibration(args.calib)

    spec = resolve_profile_spec(args.mode)
    tracks, proc_fps = track_video(
        video_str,
        scene,
        weights=args.weights or spec["weights"],
        conf=spec["conf"],
        tracker=args.tracker or spec["tracker"],
        imgsz=spec["imgsz"],
        multiscale=spec["multiscale"],
    )
    tracks_dir = Path("data/interim/tracks")
    tracks_dir.mkdir(parents=True, exist_ok=True)
    tracks.to_csv(tracks_dir / f"{scene}.csv", index=False)
    print(f"tracked {tracks.track_id.nunique()} vehicles at {proc_fps:.1f} FPS")

    zone = None
    tripwires = None
    active_area = None
    auto_cal = False
    if has_calib and calib is not None:
        zone = calib.get("zone_world")
        tripwires = calib.get("tripwires")
    else:
        active_area = detect_active_area(video_str)
        aw, ah = (active_area[2] - active_area[0], active_area[3] - active_area[1]) if active_area else (w, h)
        calib_tracks = tracks.copy()
        if active_area is not None and not calib_tracks.empty:
            calib_tracks[["x1", "x2"]] = (calib_tracks[["x1", "x2"]] - active_area[0]).clip(0, aw)
            calib_tracks[["y1", "y2"]] = (calib_tracks[["y1", "y2"]] - active_area[1]).clip(0, ah)
        calib_clean, _ = filter_ego_tracks(calib_tracks, aw, ah) if not calib_tracks.empty else (calib_tracks, set())
        H = auto_estimate_homography(video_str, calib_clean, aw, ah, active_area=active_area)
        H_def = default_homography(aw, ah)
        auto_cal = bool(H is not None and H_def is not None and not np.allclose(H, H_def, atol=1e-4))

    motion_info: dict = {"calibration_mode": "manual_4pt_homography" if has_calib and calib is not None
                         else "auto_vp_pinhole" if auto_cal else "default_perspective"}
    traj = tracks_to_trajectories(
        tracks, H, fps, video_path=video_str, frame_dims=(w, h), info=motion_info,
        active_area=active_area, auto_scale=(not has_calib and not auto_cal),
    )
    motion_info["auto_calibrated"] = auto_cal
    traj["scene_id"] = scene
    traj_dir = Path("data/processed/trajectories")
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj.to_csv(traj_dir / f"{scene}.csv", index=False)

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
        "detections": len(tracks),
        "mean_confidence": float(tracks.conf.mean()) if len(tracks) else None,
        "mean_track_length_frames": float(tracks.groupby("track_id").size().mean()) if len(tracks) else None,
        "events": len(events),
        "pairs_scored": len(pairs),
    }
    (out_dir / f"video_stats_{scene}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    # the same report.json the server writes; a command-line run is not added to the trend history
    cf_path = out_dir / "counterfactuals.csv"
    weights = Path(args.weights or spec["weights"]).stem
    report = _build_report_dict(
        scene, video_str, events, pairs, traj, fps,
        counterfactuals=pd.read_csv(cf_path) if cf_path.exists() else pd.DataFrame(),
        warnings=list(motion_info.get("warnings", [])), motion_info=motion_info,
        detector=f"{weights}+{Path(args.tracker or spec['tracker']).stem} ({args.mode})",
        zone=zone, tripwires=tripwires, speed_limit_kmh=args.speed_limit, record_history=False,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if len(events) or len(tracks):
        render_video(video_str, tracks, events, str(out_dir / "annotated.mp4"), traj=traj, pairs=pairs, H=H)
    return 0


if __name__ == "__main__":
    sys.exit(main())
