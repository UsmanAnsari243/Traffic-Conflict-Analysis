"""CLI: Thin Remote GPU Inference Client with circuit-breaker local CPU fallback."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Thin client for Remote GPU Inference Server with local fallback")
    ap.add_argument("--url", required=True, help="Remote server base URL (e.g. http://192.168.1.50:8100)")
    ap.add_argument("--token", default=None, help="Bearer token (defaults to TCA_API_TOKEN env var)")
    ap.add_argument("--transport", choices=["http", "ws"], default="http", help="Transport protocol (default: http)")
    ap.add_argument("--video", default=None, help="Path to local video/image to stream")
    ap.add_argument("--synthetic-frames", type=int, default=5, help="Synthetic frames to send if --video omitted")
    ap.add_argument("--camera-id", default="dashcam_0", help="Logical camera ID (default: dashcam_0)")
    ap.add_argument("--mode", default="balanced", help="Detection mode (fast|balanced|accurate)")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    ap.add_argument("--timeout-s", type=float, default=1.5, help="Per-frame timeout before circuit-breaker fault (default: 1.5s)")
    ap.add_argument("--allow-private", action="store_true", help="Allow private LAN/VPN remote hosts")
    ap.add_argument("--capabilities-only", action="store_true", help="Query capabilities and exit")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from traffic_conflict.compute.remote_client import (
        RemoteInferenceClient,
        RemoteInferenceError,
    )

    token = args.token if args.token is not None else os.environ.get("TCA_API_TOKEN", "")
    client = RemoteInferenceClient(
        args.url,
        api_token=token,
        timeout_s=float(args.timeout_s),
        transport=args.transport,
        allow_private=bool(args.allow_private) or None,
    )
    try:
        if args.capabilities_only:
            caps = client.capabilities()
            print(json.dumps(caps, indent=2))
            return 0

        frames: list[np.ndarray] = []
        if args.video:
            vpath = Path(args.video)
            if not vpath.is_file():
                print(f"[Error] Video/image not found: {vpath}", file=sys.stderr)
                return 2
            if vpath.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                im = cv2.imread(str(vpath))
                if im is not None:
                    frames.append(im)
            else:
                cap = cv2.VideoCapture(str(vpath))
                try:
                    while len(frames) < max(1, int(args.synthetic_frames)):
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        frames.append(frame)
                finally:
                    cap.release()
        else:
            for i in range(max(1, int(args.synthetic_frames))):
                img = np.full((360, 640, 3), 90, dtype=np.uint8)
                cv2.rectangle(img, (100 + i * 10, 180), (190 + i * 10, 260), (40, 150, 220), -1)
                frames.append(img)

        results: list[dict[str, Any]] = []
        local_detector = None
        for idx, frame in enumerate(frames):
            ts = idx / 30.0
            try:
                resp = client.infer_frame(
                    frame,
                    camera_id=args.camera_id,
                    frame_idx=idx + 1,
                    timestamp_s=ts,
                    mode=args.mode,
                    imgsz=int(args.imgsz),
                )
                results.append({
                    "frame_idx": resp["frame_idx"],
                    "backend": "remote",
                    "device": resp["device"],
                    "inference_ms": resp["inference_ms"],
                    "rtt_ms": client.last_rtt_ms,
                    "tracks": len(resp["tracks"]),
                    "conflicts": len(resp["conflicts"]),
                })
            except RemoteInferenceError as exc:
                if local_detector is None:
                    from traffic_conflict.pipeline.stream import LiveConflictDetector

                    local_detector = LiveConflictDetector(mode="fast", imgsz=int(args.imgsz))
                t0 = time.perf_counter()
                _, conflicts = local_detector.process_frame(frame, timestamp=ts)
                loc_ms = (time.perf_counter() - t0) * 1000.0
                results.append({
                    "frame_idx": idx + 1,
                    "backend": "fallback_local",
                    "device": "cpu",
                    "inference_ms": round(loc_ms, 2),
                    "circuit_state": client.circuit_state,
                    "fallback_reason": str(exc),
                    "tracks": len(local_detector.latest_tracks),
                    "conflicts": len(conflicts),
                })

        summary = {
            "url": args.url,
            "transport": args.transport,
            "circuit_state": client.circuit_state,
            "frames_processed": len(results),
            "results": results,
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"[Remote Client] frames={len(results)} circuit={client.circuit_state}")
            for row in results:
                print(
                    f"  frame={row['frame_idx']} backend={row['backend']} "
                    f"ms={row['inference_ms']} tracks={row['tracks']} conflicts={row['conflicts']}"
                )
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
