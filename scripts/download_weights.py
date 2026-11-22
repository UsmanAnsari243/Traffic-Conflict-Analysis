"""Downloads pretrained YOLO26 (and optional legacy YOLO11) detector weights cleanly into models/detector/."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST_DIR = ROOT / "models" / "detector"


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
    ap.add_argument(
        "--legacy-yolo11",
        action="store_true",
        help="Also download legacy YOLO11 compatibility weights (yolo11n.pt, yolo11s.pt)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from ultralytics import YOLO

    args = parse_args(argv)
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    names = ["yolo26n.pt", "yolo26s.pt"] if (args.all or args.sota) else ["yolo26n.pt"]
    if args.sota:
        names.extend(["yolo26m.pt", "yolo26l.pt"])
    if args.legacy_yolo11:
        names.extend(["yolo11n.pt", "yolo11s.pt"])
    for name in names:
        dest = DEST_DIR / name
        if dest.exists():
            print("already present:", dest)
            continue
        try:
            YOLO(str(dest))
        except Exception:
            YOLO(name)
        cwd_file = Path(name)
        if not dest.exists() and cwd_file.exists():
            shutil.move(str(cwd_file), str(dest))
        elif cwd_file.exists() and cwd_file.resolve() != dest.resolve():
            cwd_file.unlink(missing_ok=True)
        print("saved", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
