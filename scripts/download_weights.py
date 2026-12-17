"""Downloads pretrained YOLO26 detector weights cleanly into models/detector/."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST_DIR = ROOT / "models" / "detector"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_weight_metadata(dest: Path, *, source: str = "ultralytics/assets") -> Path:
    """Write sidecar JSON metadata alongside a staged detector checkpoint."""
    size_bytes = int(dest.stat().st_size)
    sha256 = _sha256_file(dest)
    try:
        rel_path = dest.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        rel_path = str(dest)
    payload = {
        "weights": rel_path,
        "version": dest.stem,
        "backend": dest.suffix.lstrip(".") or "pt",
        "data_provenance": "coco_pretrained",
        "source": source,
        "artifact_sha256": sha256,
        "size_bytes": size_bytes,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "metrics": {
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
        },
    }
    meta_path = dest.with_suffix(".json")
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return meta_path


def _is_offline() -> bool:
    return os.environ.get("YOLO_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Download YOLO26 detector weights into models/detector/")
    ap.add_argument(
        "--all",
        action="store_true",
        help="Download both yolo26n.pt (fast) and yolo26s.pt (balanced/SOTA CPU)",
    )
    ap.add_argument(
        "--sota",
        action="store_true",
        help="Also download high-capacity GPU backbones (yolo26m.pt, yolo26l.pt)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    sys.path.insert(0, str(ROOT / "src"))
    from traffic_conflict.models.trust import record_created

    args = parse_args(argv)
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    names = ["yolo26n.pt", "yolo26s.pt"] if (args.all or args.sota) else ["yolo26n.pt"]
    if args.sota:
        names.extend(["yolo26m.pt", "yolo26l.pt"])

    weights_dir = Path(str(SETTINGS.get("weights_dir") or "weights"))
    for name in names:
        dest = DEST_DIR / name
        if dest.exists():
            print("already present:", dest)
            continue
        if _is_offline():
            print(f"FAILED: {name} is not cached and YOLO_OFFLINE is set ({dest})", file=sys.stderr)
            return 1
        try:
            YOLO(str(dest))
        except Exception:  # noqa: BLE001
            YOLO(name)
        for cand in (Path(name), weights_dir / name):
            if not dest.exists() and cand.is_file():
                shutil.move(str(cand), str(dest))
            elif cand.is_file() and cand.resolve() != dest.resolve():
                cand.unlink(missing_ok=True)
        if not dest.is_file():
            print(f"FAILED: {name} was not saved to {dest}", file=sys.stderr)
            return 1
        meta_path = _write_weight_metadata(dest)
        record_created(dest)
        print("saved", dest, f"(metadata: {meta_path.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
