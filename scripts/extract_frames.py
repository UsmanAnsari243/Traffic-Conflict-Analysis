"""CLI: extract frames from a video into an output directory for CVAT / inspection."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traffic_conflict.detection.preprocess import extract_frames


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract video frames for labelling or inspection.")
    ap.add_argument("--video", required=True, help="Path to input video file")
    ap.add_argument("--out", required=True, help="Output directory for extracted PNG frames")
    ap.add_argument("--stride", type=int, default=1, help="Save every Nth frame (default: 1)")
    ap.add_argument("--max-frames", type=int, default=None, help="Maximum frames to save")
    ap.add_argument("--width", type=int, default=None, help="Optional max width to resize down to")
    args = ap.parse_args()

    paths = extract_frames(args.video, args.out, stride=args.stride,
                           max_frames=args.max_frames, target_width=args.width)
    print(f"Extracted {len(paths)} frames to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
