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
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.pipeline.stream import LiveConflictDetector
from traffic_conflict.trajectory.calibration import load_homography


def parse_args():
    ap = argparse.ArgumentParser(description="Live Traffic Conflict Stream Processor")
    ap.add_argument("--source", default="0", help="Video file path, RTSP stream, or camera index (default: 0)")
    ap.add_argument("--calib", default=None, help="Optional camera calibration JSON for perspective transformation")
    ap.add_argument("--weights", default="models/detector/yolov8n.pt", help="YOLO detection weights")
    ap.add_argument("--model", default="models/risk/gbm.joblib", help="Path to trained risk model")
    ap.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    ap.add_argument("--out", default=None, help="Optional output MP4 file to save annotated stream")
    ap.add_argument("--display", action="store_true", help="Display live OpenCV window (press 'q' to quit)")
    ap.add_argument("--max-frames", type=int, default=None, help="Maximum frames to process before stopping")
    return ap.parse_args()


def main():
    args = parse_args()

    # Determine input source (webcam index vs video file/url)
    source = args.source
    if source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source: {args.source}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    homography = None
    if args.calib and Path(args.calib).exists():
        homography = load_homography(args.calib)
        print(f"Loaded camera calibration from: {args.calib}")

    detector = LiveConflictDetector(
        weights=args.weights,
        homography=homography,
        model_path=args.model,
        conf=args.conf,
        fps_default=fps,
    )

    writer = None
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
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

            if writer:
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
