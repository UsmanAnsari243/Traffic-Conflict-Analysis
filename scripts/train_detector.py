"""Fine-tune a SOTA YOLO detector (YOLO26 / RT-DETR) on real road datasets (KITTI, VisDrone, or merged Hybrid).

Unifies annotations into the canonical 6-class road-user schema:
  0: person | 1: bicycle | 2: car | 3: motorcycle | 4: bus | 5: truck

Examples:
  python scripts/train_detector.py --dataset kitti --arch auto --epochs 35 --imgsz 960
  python scripts/train_detector.py --dataset hybrid --arch yolo26m.pt --epochs 40 --imgsz 960
  python scripts/train_detector.py --dataset custom --custom-yaml path/to/data.yaml --arch yolo26l.pt
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_detector_dataset_cfg() -> dict[str, Any]:
    """Load configs/detector_datasets.yaml."""
    cfg_path = ROOT / "configs" / "detector_datasets.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing dataset config: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


def resolve_backbone(arch: str, train_cfg: dict[str, Any]) -> str:
    """Resolve detector backbone ('auto' picks L/M on GPU, S on CPU)."""
    if arch and arch.lower() != "auto":
        local_p = ROOT / "models" / "detector" / arch
        return str(local_p) if local_p.is_file() else str(arch)
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        name = (
            str(train_cfg.get("default_arch_gpu_large", "yolo26l.pt"))
            if vram_gb >= 20.0
            else str(train_cfg.get("default_arch_gpu", "yolo26m.pt"))
        )
    else:
        name = str(train_cfg.get("default_arch_cpu", "yolo26s.pt"))
    local_p = ROOT / "models" / "detector" / name
    return str(local_p) if local_p.is_file() else name


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    try:
        os.symlink(src.resolve(), dst)
        return
    except OSError:
        pass
    shutil.copy2(src, dst)


def remap_yolo_label_lines(text: str, class_map: dict[int, int | None]) -> list[str]:
    """Remap raw YOLO bbox lines into the canonical 6-class schema, dropping unmapped/degenerate boxes."""
    out: list[str] = []
    for raw_line in text.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            raw_cls = int(float(parts[0]))
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        mapped = class_map.get(raw_cls)
        if mapped is None:
            continue
        xc = min(1.0, max(0.0, xc))
        yc = min(1.0, max(0.0, yc))
        bw = min(1.0, max(0.0, bw))
        bh = min(1.0, max(0.0, bh))
        if bw <= 1e-4 or bh <= 1e-4:
            continue
        out.append(f"{int(mapped)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return out


def _resolve_split_dirs(ds_info: dict[str, Any], split: str) -> list[Path]:
    root_p = Path(ds_info.get("path", ""))
    entry = ds_info.get(split)
    if entry is None:
        return []
    entries = entry if isinstance(entry, list) else [entry]
    dirs: list[Path] = []
    for item in entries:
        p = Path(item)
        if not p.is_absolute():
            p = root_p / p
        if p.exists():
            dirs.append(p)
    return dirs


def _label_file_for_image(img_path: Path) -> Path:
    parts = list(img_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt")
    return img_path.with_suffix(".txt")


def prepare_traffic_dataset(
    preset: str,
    cfg_data: dict[str, Any],
    out_root: Path | None = None,
    *,
    dataset_resolver=None,
    max_per_split: int | None = None,
) -> Path:
    """Download (via Ultralytics), remap labels, and write unified 6-class data.yaml."""
    canonical = {int(k): str(v) for k, v in (cfg_data.get("canonical_classes") or {}).items()}
    if not canonical:
        canonical = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}

    ds_specs = cfg_data.get("datasets") or {}
    if preset == "hybrid":
        selected = ["kitti", "visdrone"]
    elif preset == "all":
        selected = [k for k in ("kitti", "visdrone", "coco_traffic") if k in ds_specs]
    elif preset in ds_specs:
        selected = [preset]
    else:
        raise ValueError(
            f"Unsupported dataset preset {preset!r}; expected one of: kitti, visdrone, coco_traffic, hybrid, all, custom"
        )

    if dataset_resolver is None:
        from ultralytics.data.utils import check_det_dataset
        dataset_resolver = check_det_dataset

    out_dir = Path(out_root) if out_root is not None else (ROOT / "data" / "datasets" / f"traffic_{preset}")
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {"train": 0, "val": 0}
    box_counts: dict[int, int] = {cid: 0 for cid in canonical}

    for ds_name in selected:
        spec = ds_specs[ds_name]
        class_map = {int(k): (int(v) if v is not None else None) for k, v in (spec.get("class_map") or {}).items()}
        ds_info = dataset_resolver(str(spec["source_yaml"]))
        # Keep coco_traffic balanced with KITTI+VisDrone when merging under --dataset all
        ds_cap = max_per_split
        if ds_cap is None and preset == "all" and ds_name == "coco_traffic":
            ds_cap = 12000
        for split in ("train", "val"):
            img_dirs = _resolve_split_dirs(ds_info, split)
            added_here = 0
            split_cap = (max(1000, ds_cap // 4) if (ds_cap is not None and split == "val") else ds_cap)
            for img_dir in img_dirs:
                img_files = sorted(
                    p for p in img_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )
                for img_p in img_files:
                    if split_cap is not None and added_here >= split_cap:
                        break
                    lbl_p = _label_file_for_image(img_p)
                    if not lbl_p.is_file():
                        continue
                    remapped = remap_yolo_label_lines(lbl_p.read_text(encoding="utf-8", errors="ignore"), class_map)
                    if not remapped:
                        continue
                    stem = f"{ds_name}_{img_p.stem}"
                    dst_img = out_dir / "images" / split / f"{stem}{img_p.suffix.lower()}"
                    dst_lbl = out_dir / "labels" / split / f"{stem}.txt"
                    _link_or_copy(img_p, dst_img)
                    dst_lbl.write_text("\n".join(remapped) + "\n", encoding="utf-8")
                    counts[split] += 1
                    added_here += 1
                    for line in remapped:
                        cid = int(line.split()[0])
                        box_counts[cid] = box_counts.get(cid, 0) + 1

    if counts["train"] == 0 or counts["val"] == 0:
        raise RuntimeError(f"Prepared dataset at {out_dir} is empty (train={counts['train']}, val={counts['val']}).")

    data_yaml = out_dir / "data.yaml"
    yaml_payload = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": canonical,
    }
    data_yaml.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")
    summary = ", ".join(f"{canonical[k]}={v:,}" for k, v in sorted(box_counts.items()) if k in canonical)
    print(f"Prepared unified 6-class dataset at {data_yaml} (train={counts['train']:,}, val={counts['val']:,}; {summary})")
    return data_yaml


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fine-tune a SOTA YOLO traffic detector on real road datasets.")
    ap.add_argument("--dataset", default="all", choices=["kitti", "visdrone", "coco_traffic", "hybrid", "all", "custom"])
    ap.add_argument("--custom-yaml", type=str, default=None, help="Path to custom YOLO data.yaml when --dataset custom")
    ap.add_argument("--arch", default="auto", help="Model backbone: auto, yolo26s.pt, yolo26m.pt, yolo26l.pt, rtdetr-l.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=-1, help="Batch size (-1 uses Ultralytics GPU AutoBatch)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction to train on (0.0..1.0)")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--max-per-split", type=int, default=None, help="Optional image cap per dataset split")
    ap.add_argument("--out", default="models/detector/traffic_sota.pt")
    ap.add_argument("--prepare-only", action="store_true", help="Only prepare/verify unified dataset YAML and exit")
    ap.add_argument("--export-onnx", action="store_true", help="Also export trained best.pt to FP16 ONNX")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from ultralytics import YOLO

    args = parse_args(argv)
    cfg_data = load_detector_dataset_cfg()
    train_cfg = cfg_data.get("training") or {}

    if args.dataset == "custom":
        if not args.custom_yaml or not Path(args.custom_yaml).is_file():
            raise FileNotFoundError("--dataset custom requires a valid --custom-yaml file.")
        data_yaml = Path(args.custom_yaml).resolve()
    else:
        data_yaml = prepare_traffic_dataset(
            args.dataset,
            cfg_data,
            max_per_split=args.max_per_split,
        )

    if args.prepare_only:
        return 0

    backbone = resolve_backbone(args.arch, train_cfg)
    device = 0 if torch.cuda.is_available() else "cpu"
    out_pt = Path(args.out)
    if not out_pt.is_absolute():
        out_pt = ROOT / out_pt
    out_pt.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Training {backbone} on {data_yaml} (epochs={args.epochs}, imgsz={args.imgsz}, device={device})...")
    model = YOLO(backbone)
    results = model.train(
        data=str(data_yaml),
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        workers=int(args.workers),
        fraction=float(args.fraction),
        patience=int(args.patience),
        device=device,
        project=str(ROOT / "outputs" / "detector_training"),
        name=f"traffic_{args.dataset}_{Path(backbone).stem}",
        exist_ok=True,
        cos_lr=bool(train_cfg.get("cos_lr", True)),
        mosaic=float(train_cfg.get("mosaic", 1.0)),
        mixup=float(train_cfg.get("mixup", 0.10)),
        copy_paste=float(train_cfg.get("copy_paste", 0.10)),
        scale=float(train_cfg.get("scale", 0.50)),
        degrees=float(train_cfg.get("degrees", 12.0)),
        erasing=float(train_cfg.get("erasing", 0.25)),
        perspective=float(train_cfg.get("perspective", 0.0004)),
        close_mosaic=int(train_cfg.get("close_mosaic", 10)),
        hsv_s=0.65,
        hsv_v=0.45,
        amp=True,
    )

    save_dir = Path(getattr(results, "save_dir", ROOT / "outputs" / "detector_training"))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = save_dir / "weights" / "last.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Training finished without best/last weights under {save_dir}")

    shutil.copy2(best_pt, out_pt)
    from traffic_conflict.models.trust import record_created
    record_created(out_pt)

    # Validate final exported checkpoint cleanly
    best_model = YOLO(str(out_pt))
    val_res = best_model.val(data=str(data_yaml), imgsz=int(args.imgsz), device=device, verbose=False)
    box_metrics = getattr(val_res, "box", None)
    metrics_payload = {
        "mAP50": round(float(getattr(box_metrics, "map50", 0.0) or 0.0), 4),
        "mAP50_95": round(float(getattr(box_metrics, "map", 0.0) or 0.0), 4),
        "precision": round(float(getattr(box_metrics, "mp", 0.0) or 0.0), 4),
        "recall": round(float(getattr(box_metrics, "mr", 0.0) or 0.0), 4),
    }

    meta = {
        "weights": str(out_pt.relative_to(ROOT)) if out_pt.is_relative_to(ROOT) else str(out_pt),
        "backbone": Path(backbone).name,
        "dataset": args.dataset,
        "data_yaml": str(data_yaml),
        "epochs": int(args.epochs),
        "imgsz": int(args.imgsz),
        "classes": best_model.names,
        "metrics": metrics_payload,
        "train_seconds": round(time.time() - t0, 1),
    }
    meta_path = out_pt.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved fine-tuned SOTA traffic detector -> {out_pt} ({metrics_payload})")

    if args.export_onnx:
        export_kwargs: dict[str, Any] = {
            "format": "onnx",
            "imgsz": int(args.imgsz),
            "dynamic": True,
            "simplify": True,
        }
        if torch.cuda.is_available():
            export_kwargs["half"] = True
        best_model.export(**export_kwargs)
        print("Exported ONNX sibling for:", out_pt)

    return 0


if __name__ == "__main__":
    sys.exit(main())
