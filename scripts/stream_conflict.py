"""Run real-time predictive conflict analysis on live webcam, RTSP stream, or video file.

Usage:
  # Live Webcam
  python scripts/stream_conflict.py --source 0 --display

  # Video file with output recording
  python scripts/stream_conflict.py --source data/raw/videos/junction1.mp4 --out outputs/live_junction1.mp4

  # Headless benchmark (100 frames)
  python scripts/stream_conflict.py --source data/raw/videos/junction1.mp4 --max-frames 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.trajectory.calibration import (
    auto_estimate_homography,
    fit_homography,
)
from traffic_conflict.trajectory.motion import detect_active_area


def parse_args(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Live Traffic Conflict Stream Processor")
    ap.add_argument("--source", default="0", help="Video file path, RTSP stream, or camera index (default: 0)")
    ap.add_argument("--calib", default=None, help="Optional camera calibration JSON for perspective transformation")
    ap.add_argument("--auto-calib", action=argparse.BooleanOptionalAction, default=True,
                    help="Auto-estimate vanishing-point homography on file sources when --calib is omitted (default: True)")
    ap.add_argument("--mode", default="balanced", choices=["fast", "balanced", "accurate", "sota"],
                    help="Detection/tracking speed-accuracy profile (default: balanced)")
    ap.add_argument("--weights", default=None, help="Optional YOLO26 / traffic_sota.pt weight override")
    ap.add_argument("--model", default="active", help="Registered risk model file (default: the active one)")
    ap.add_argument("--conf", type=float, default=None, help="Optional detection confidence threshold override")
    ap.add_argument("--tracker", default=None, help="Optional Ultralytics tracker config override")
    ap.add_argument("--out", default=None, help="Optional output MP4 file to save annotated stream")
    ap.add_argument("--display", action="store_true", help="Display live OpenCV window (press 'q' to quit)")
    ap.add_argument("--max-frames", type=int, default=None, help="Maximum frames to process before stopping")
    return ap.parse_args(argv)


def _validate_and_load_calib(calib_arg: str) -> np.ndarray:
    cpath = Path(calib_arg)
    if not cpath.exists() or not cpath.is_file():
        print(f"Error: Calibration file not found: '{cpath}'.", file=sys.stderr)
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
        H = np.asarray(H_raw, dtype=float)
        if H.shape != (3, 3) or not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
            print(f"Error: Homography matrix in '{cpath}' must be a finite, non-singular 3x3 matrix.", file=sys.stderr)
            raise SystemExit(2)
        return H
    px = calib.get("pixel_pts")
    wd = calib.get("world_pts")
    if isinstance(px, list) and isinstance(wd, list) and len(px) >= 4 and len(px) == len(wd):
        H = fit_homography(px, wd)
        if H is None or getattr(H, "shape", None) != (3, 3) or not np.isfinite(H).all():
            print(f"Error: Could not fit valid 3x3 homography from points in '{cpath}'.", file=sys.stderr)
            raise SystemExit(2)
        return H
    print(
        f"Error: Calibration file '{cpath}' must contain either 'H'/'homography' or >=4 'pixel_pts' & 'world_pts'.",
        file=sys.stderr,
    )
    raise SystemExit(2)


def main(argv: list[str] | None = None):
    args = parse_args(argv)

    # Validate explicit --calib before opening stream
    homography = None
    if args.calib is not None and str(args.calib).strip() != "":
        homography = _validate_and_load_calib(args.calib)
        print(f"Loaded camera calibration from: {args.calib}")

    # Determine input source (webcam index vs video file/url)
    source = args.source
    is_file_source = False
    if source.isdigit():
        source = int(source)
    elif not str(source).lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        spath = Path(source)
        if not spath.exists() or not spath.is_file():
            print(f"Error: Video file not found: '{spath}'", file=sys.stderr)
            return 2
        source = str(spath)
        is_file_source = True

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source: {args.source}", file=sys.stderr)
        return 2 if is_file_source else 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    if homography is None and is_file_source and args.auto_calib:
        active_area = detect_active_area(str(source))
        aw, ah = (active_area[2] - active_area[0], active_area[3] - active_area[1]) if active_area else (w, h)
        homography = auto_estimate_homography(str(source), None, aw, ah, active_area=active_area)
        print(f"Auto-calibrated road perspective homography from video geometry ({aw}x{ah}).")

    detector = LiveConflictDetector(
        weights=args.weights,
        homography=homography,
        model_path=args.model,
        conf=args.conf,
        fps_default=fps,
        tracker=args.tracker,
        mode=args.mode,
    )

    writer = None
    av_container = None
    av_stream = None
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        try:
            import av
            av_container = av.open(str(out_p), mode="w", options={"movflags": "+faststart"})
            av_stream = av_container.add_stream("h264", rate=Fraction(float(fps)).limit_denominator(1000))
            av_stream.width = w
            av_stream.height = h
            av_stream.pix_fmt = "yuv420p"
            av_stream.options = {"crf": "22", "preset": "fast"}
        except Exception:  # noqa: BLE001
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_p), fourcc, fps, (w, h))
        print(f"Recording output to: {args.out}")

    print(f"\n[LiveConflictDetector] Streaming started ({w}x{h} @ {fps:.1f} FPS)...")
    if args.display:
        print("Live display enabled. Press 'q' or 'ESC' in the window to stop.")

    frames_processed = 0
    t0 = time.time()
    total_conflicts = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames_processed += 1
            timestamp = frames_processed / fps

            annotated, conflicts = detector.process_frame(frame, timestamp=timestamp)
            total_conflicts += len(conflicts)

            if av_stream is not None and av_container is not None:
                import av
                av_frame = av.VideoFrame.from_ndarray(annotated, format="bgr24")
                for pkt in av_stream.encode(av_frame):
                    av_container.mux(pkt)
            elif writer:
                writer.write(annotated)

            if args.display:
                cv2.imshow("Live Traffic Conflict Analysis", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or ESC
                    print("\nUser requested stop.")
                    break

            if args.max_frames and frames_processed >= args.max_frames:
                break

            if frames_processed % 50 == 0:
                elapsed = time.time() - t0
                actual_fps = frames_processed / max(elapsed, 1e-6)
                print(f"  Frame {frames_processed} | {actual_fps:.1f} FPS | Active alerts: {len(conflicts)}")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        cap.release()
        if av_stream is not None and av_container is not None:
            for pkt in av_stream.encode():
                av_container.mux(pkt)
            av_container.close()
        if writer:
            writer.release()
        if args.display:
            cv2.destroyAllWindows()

    elapsed = time.time() - t0
    avg_fps = frames_processed / max(elapsed, 1e-6)
    print(f"\n[Completed] Processed {frames_processed} frames in {elapsed:.2f}s ({avg_fps:.1f} FPS).")
    print(f"Total conflict alerts raised: {total_conflicts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
