"""CLI: Start the Remote GPU Inference Server (HTTP + RFC 6455 WebSocket `/ws/v1/infer`).

Usage:
  TCA_API_TOKEN=<32+_byte_secret> python scripts/remote_gpu_server.py --host 0.0.0.0 --port 8100
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Traffic Conflict Analysis Remote GPU Inference Server")
    ap.add_argument("--host", default=os.environ.get("TCA_REMOTE_HOST", "127.0.0.1"), help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("TCA_REMOTE_PORT", "8100")), help="Listen port (default: 8100)")
    ap.add_argument("--weights", default=None, help="Detector weights (.pt / .onnx / .engine)")
    ap.add_argument("--risk-model", default="active", help="Risk model path or 'active'")
    ap.add_argument("--mode", default="balanced", help="Default detection profile (fast|balanced|accurate)")
    ap.add_argument("--max-streams", type=int, default=8, help="Maximum concurrent stateful camera sessions")
    ap.add_argument("--token", default=None, help="API token (>=32 bytes); defaults to TCA_API_TOKEN env var")
    ap.add_argument("--no-annotated-jpeg", action="store_true", help="Omit annotated JPEG bytes from response")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from traffic_conflict.server.remote_infer import (
        RemoteInferenceEngine,
        create_remote_inference_server,
        validate_api_token,
    )

    try:
        token = validate_api_token(args.token)
    except ValueError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2

    engine = RemoteInferenceEngine(
        weights=args.weights,
        risk_model_path=args.risk_model,
        default_mode=args.mode,
        max_concurrent_streams=int(args.max_streams),
        include_annotated_jpeg=not bool(args.no_annotated_jpeg),
    )
    server, _ = create_remote_inference_server(
        host=args.host,
        port=int(args.port),
        api_token=token,
        engine=engine,
    )
    caps = engine.capabilities()
    print(
        f"[Remote GPU Server] Listening on http://{args.host}:{server.server_address[1]} "
        f"| device={caps['gpu_name']} ({caps['precision']}) | detector={caps['active_detector']}"
    )

    def _shutdown(_signum=None, _frame=None) -> None:
        server.shutdown()

    try:
        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)
    except (ValueError, OSError):
        pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
