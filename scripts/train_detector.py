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
import hashlib
import json
import os
import shutil
import sqlite3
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

from traffic_conflict.compute.colab_gpu import (
    configure_torch_precision,
    detect_runtime_accelerator,
    resolve_artifact_dir,
)
from traffic_conflict.compute.experiment_tracker import ExperimentTracker

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_detector_dataset_cfg() -> dict[str, Any]:
    """Load configs/detector_datasets.yaml."""
    cfg_path = ROOT / "configs" / "detector_datasets.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing dataset config: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


def resolve_backbone(arch: str, train_cfg: dict[str, Any], *, offline: bool = False) -> str:
    """Resolve detector backbone ('auto' picks L/M on GPU, S on CPU)."""
    if arch and arch.lower() != "auto":
        direct_p = Path(arch)
        local_p = ROOT / "models" / "detector" / arch
        if direct_p.is_file():
            return str(direct_p)
        if local_p.is_file():
            return str(local_p)
        if offline:
            raise FileNotFoundError(
                f"Offline mode enabled and local detector backbone was not found: {arch} "
                f"(checked {direct_p} and {local_p})."
            )
        return str(arch)
    acc = detect_runtime_accelerator()
    if acc["cuda_available"]:
        vram_gb = float(acc.get("vram_gb", 0.0) or 0.0)
        name = (
            str(train_cfg.get("default_arch_gpu_large", "yolo26l.pt"))
            if vram_gb >= 20.0
            else str(train_cfg.get("default_arch_gpu", "yolo26m.pt"))
        )
    else:
        name = str(train_cfg.get("default_arch_cpu", "yolo26s.pt"))
    local_p = ROOT / "models" / "detector" / name
    if local_p.is_file():
        return str(local_p)
    if offline:
        raise FileNotFoundError(
            f"Offline mode enabled and local detector backbone was not found: {local_p}."
        )
    return name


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
    offline: bool = False,
) -> Path:
    """Download (via Ultralytics unless offline), remap labels, and write unified 6-class data.yaml."""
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

    out_dir = Path(out_root) if out_root is not None else (ROOT / "data" / "datasets" / f"traffic_{preset}")
    if offline and dataset_resolver is None:
        cached_yaml = out_dir / "data.yaml"
        if cached_yaml.is_file():
            return cached_yaml
        raise FileNotFoundError(
            f"Offline mode enabled and prepared dataset not found at {cached_yaml}. "
            "Provide --dataset custom --custom-yaml <path> or pre-build the dataset before running offline."
        )

    if dataset_resolver is None:
        from ultralytics.data.utils import check_det_dataset
        dataset_resolver = check_det_dataset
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
    ap.add_argument("--corpus-manifest", type=str, default=None, help="Optional corpus_manifest.json to resolve detector data.yaml, usage_scope, and provenance SHA-256")
    ap.add_argument("--arch", default="auto", help="Model backbone: auto, yolo26s.pt, yolo26m.pt, yolo26l.pt, rtdetr-l.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=-1, help="Batch size (-1 uses Ultralytics GPU AutoBatch)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction to train on (0.0..1.0)")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--max-per-split", type=int, default=None, help="Optional image cap per dataset split")
    ap.add_argument("--out", default=None, help="Output .pt path (defaults to ARTIFACT_DIR/models/traffic_sota.pt when ARTIFACT_DIR is set, else models/detector/traffic_sota.pt)")
    ap.add_argument("--resume", action="store_true", help="Resume detector training from the last saved checkpoint")
    ap.add_argument("--allow-download", action="store_true", default=False, help="Allow implicit weight or dataset downloads")
    ap.add_argument("--offline", action="store_true", default=False, help="Disallow implicit weight or dataset downloads")
    ap.add_argument("--prepare-only", action="store_true", help="Only prepare/verify unified dataset YAML and exit")
    ap.add_argument("--export-onnx", action="store_true", help="Also export trained best.pt to FP16 ONNX")
    return ap.parse_args(argv)


def _resolve_corpus_detector_yaml(
    corpus_manifest_path: Path,
    *,
    dataset_arg: str,
    custom_yaml: str | None,
) -> tuple[Path | None, dict[str, Any]]:
    """Resolve detector data.yaml and provenance metadata from a corpus_manifest.json."""
    if not corpus_manifest_path.is_file():
        raise FileNotFoundError(f"Corpus manifest not found: {corpus_manifest_path}")
    manifest_bytes = corpus_manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    meta_info: dict[str, Any] = {
        "corpus_manifest_path": str(corpus_manifest_path.resolve()),
        "dataset_manifest_sha256": manifest_sha,
        "usage_scope": str(manifest.get("usage_scope") or "non_commercial_research"),
        "commercial_use_allowed": bool(manifest.get("commercial_use_allowed", False)),
    }
    if custom_yaml:
        return Path(custom_yaml).resolve(), meta_info

    yamls = manifest.get("detector_data_yamls") or {}
    if not yamls:
        return None, meta_info
    if dataset_arg in yamls:
        return Path(yamls[dataset_arg]).resolve(), meta_info
    if len(yamls) == 1:
        only_yaml = next(iter(yamls.values()))
        return Path(only_yaml).resolve(), meta_info

    # Merge multiple dataset data.yaml entries into one unified YOLO YAML
    train_dirs: list[str] = []
    val_dirs: list[str] = []
    for y_path_str in yamls.values():
        yp = Path(y_path_str)
        if not yp.is_file():
            continue
        yc = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
        base = Path(yc.get("path") or yp.parent)
        for key, bucket in (("train", train_dirs), ("val", val_dirs)):
            entry = yc.get(key)
            if not entry:
                continue
            items = entry if isinstance(entry, list) else [entry]
            for it in items:
                p = Path(it)
                bucket.append(str((p if p.is_absolute() else (base / p)).resolve()))
    merged_yaml = resolve_artifact_dir() / "datasets" / "corpus_detector_data.yaml"
    merged_yaml.parent.mkdir(parents=True, exist_ok=True)
    merged_yaml.write_text(
        yaml.safe_dump(
            {
                "train": train_dirs,
                "val": val_dirs,
                "names": {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return merged_yaml, meta_info


def main(argv: list[str] | None = None) -> int:
    from ultralytics import YOLO

    args = parse_args(argv)
    offline = bool(args.offline) or (not bool(args.allow_download))
    cfg_data = load_detector_dataset_cfg()
    train_cfg = cfg_data.get("training") or {}

    corpus_meta: dict[str, Any] = {
        "dataset_manifest_sha256": None,
        "usage_scope": "non_commercial_research" if args.dataset in ("kitti", "visdrone", "hybrid", "all") else "agpl_commercial_clean",
        "commercial_use_allowed": args.dataset == "coco_traffic",
    }
    corpus_yaml: Path | None = None
    if args.corpus_manifest:
        corpus_yaml, corpus_meta = _resolve_corpus_detector_yaml(
            Path(args.corpus_manifest),
            dataset_arg=args.dataset,
            custom_yaml=args.custom_yaml,
        )

    if corpus_yaml is not None:
        data_yaml = corpus_yaml
    elif args.dataset == "custom":
        if not args.custom_yaml or not Path(args.custom_yaml).is_file():
            raise FileNotFoundError("--dataset custom requires a valid --custom-yaml file.")
        data_yaml = Path(args.custom_yaml).resolve()
    else:
        data_yaml = prepare_traffic_dataset(
            args.dataset,
            cfg_data,
            max_per_split=args.max_per_split,
            offline=offline,
        )

    if args.prepare_only:
        return 0

    art_dir = resolve_artifact_dir()
    acc = detect_runtime_accelerator()
    gpu_profile = acc["gpu_profile"]
    configure_torch_precision(gpu_profile)

    backbone = resolve_backbone(args.arch, train_cfg, offline=offline)
    device = acc["ultralytics"]["device"]
    if args.out is not None:
        out_pt = Path(args.out)
        if not out_pt.is_absolute():
            out_pt = ROOT / out_pt
    elif os.environ.get("ARTIFACT_DIR", "").strip():
        out_pt = art_dir / "models" / "traffic_sota.pt"
    else:
        out_pt = ROOT / "models" / "detector" / "traffic_sota.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)

    project_dir = art_dir / "checkpoints" / "detector_training"
    run_name = f"traffic_{args.dataset}_{Path(backbone).stem}"
    last_ckpt = project_dir / run_name / "weights" / "last.pt"
    can_resume = bool(args.resume and last_ckpt.is_file())
    model_source = str(last_ckpt) if can_resume else backbone

    t0 = time.time()
    print(
        f"Training {model_source} on {data_yaml} (epochs={args.epochs}, imgsz={args.imgsz}, "
        f"device={device}, precision={gpu_profile['precision']}, resume={can_resume})..."
    )
    model = YOLO(model_source)
    results = model.train(
        data=str(data_yaml),
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        workers=int(args.workers),
        fraction=float(args.fraction),
        patience=int(args.patience),
        device=device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        resume=can_resume,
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

    save_dir = Path(getattr(results, "save_dir", project_dir))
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
        "license": "AGPL-3.0",
        "weights": str(out_pt.relative_to(ROOT)) if out_pt.is_relative_to(ROOT) else str(out_pt),
        "backbone": Path(backbone).name,
        "dataset": args.dataset,
        "data_yaml": str(data_yaml),
        "dataset_manifest_sha256": corpus_meta.get("dataset_manifest_sha256"),
        "usage_scope": corpus_meta.get("usage_scope", "non_commercial_research"),
        "commercial_use_allowed": bool(corpus_meta.get("commercial_use_allowed", False)),
        "gpu_profile": gpu_profile,
        "epochs": int(args.epochs),
        "imgsz": int(args.imgsz),
        "classes": best_model.names,
        "metrics": metrics_payload,
        "train_seconds": round(time.time() - t0, 1),
    }
    meta_path = out_pt.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved fine-tuned SOTA traffic detector -> {out_pt} ({metrics_payload})")

    if os.environ.get("ARTIFACT_DIR", "").strip() or os.environ.get("TCA_DB_PATH", "").strip() or args.corpus_manifest:
        try:
            ExperimentTracker(artifact_dir=art_dir).log_run(
                model_type="detector",
                metrics={
                    "map50": metrics_payload["mAP50"],
                    "map50_95": metrics_payload["mAP50_95"],
                },
                dataset_manifest_sha256=corpus_meta.get("dataset_manifest_sha256"),
                config={
                    "dataset": args.dataset,
                    "backbone": Path(backbone).name,
                    "epochs": int(args.epochs),
                    "imgsz": int(args.imgsz),
                },
                gpu_profile=gpu_profile,
                usage_scope=str(corpus_meta.get("usage_scope") or "non_commercial_research"),
                artifact_path=out_pt,
            )
        except (OSError, sqlite3.Error, ValueError, TypeError, RuntimeError) as exc:
            print(f"[warn] experiment tracking skipped: {exc}")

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
