# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI: Ingest multi-source datasets into curated 10 Hz / YOLO / dashcam_events corpus with QA & provenance.

Examples:
  python scripts/ingest_corpus.py --dataset bdd100k --source-dir /content/drive/MyDrive/traffic_conflict_ai/raw/bdd100k --out-dir /content/drive/MyDrive/traffic_conflict_ai/corpus --verify-checksums
  python scripts/ingest_corpus.py --dataset all --profile tier_200gb --source-dir data/raw_corpus --out-dir data/corpus
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from traffic_conflict.risk.manifest import build_dataset_manifest
from traffic_conflict.trajectory.corpus_adapters import (
    SUPPORTED_DATASETS,
    build_corpus_manifest,
    ingest_dataset,
    load_corpus_profiles,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Ingest multi-source traffic datasets with QA gating, SHA-256 checksums, and leakage-free splits."
    )
    ap.add_argument(
        "--dataset",
        default="all",
        choices=[*SUPPORTED_DATASETS, "all"],
        help="Dataset to ingest, or 'all' to ingest every staged dataset in the selected --profile.",
    )
    ap.add_argument(
        "--source-dir",
        type=str,
        required=True,
        help="Path to raw dataset directory (or parent directory containing <dataset>/ subfolders when --dataset all).",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default="data/corpus",
        help="Curated corpus output root (e.g. /content/drive/MyDrive/traffic_conflict_ai/corpus).",
    )
    ap.add_argument(
        "--profile",
        default="tier_200gb",
        choices=["tier_200gb", "tier_1tb", "commercial_clean"],
        help="Corpus profile from configs/corpus_profiles.yaml.",
    )
    ap.add_argument("--verify-checksums", action="store_true", help="Compute/verify SHA-256 checksums on source files.")
    ap.add_argument("--checksums-file", type=str, default=None, help="Optional JSON file mapping relative paths to expected SHA-256.")
    ap.add_argument("--max-workers", type=int, default=4, help="Worker threads for trajectory QA and feature building.")
    ap.add_argument("--max-items", type=int, default=None, help="Optional cap on items/files per dataset (useful for smoke tests).")
    ap.add_argument("--no-features", action="store_true", help="Skip 18-feature pair parquet generation during trajectory ingestion.")
    ap.add_argument(
        "--update-canonical",
        action="store_true",
        default=False,
        help="Also refresh canonical data/manifests/dataset_manifest.json (off by default to protect baseline hashes).",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    src_root = Path(args.source_dir)
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    expected_checksums: dict[str, str] | None = None
    if args.checksums_file:
        expected_checksums = json.loads(Path(args.checksums_file).read_text(encoding="utf-8"))

    profiles_cfg = load_corpus_profiles()
    profile_spec = (profiles_cfg.get("profiles") or {}).get(args.profile) or {}

    ingested: list[dict[str, Any]] = []
    if args.dataset == "all":
        ds_list = list(profile_spec.get("datasets") or SUPPORTED_DATASETS)
        for ds in ds_list:
            cand_dir = src_root / ds
            if not cand_dir.is_dir():
                continue
            prov = ingest_dataset(
                ds,
                source_dir=cand_dir,
                out_dir=out_root,
                verify_checksums=bool(args.verify_checksums),
                checksums=expected_checksums,
                max_workers=max(1, int(args.max_workers)),
                max_items=args.max_items,
                build_features=not bool(args.no_features),
            )
            ingested.append(prov)
            print(f"[ingest] {ds}: scope={prov.get('usage_scope')} modality={prov.get('modality')}")
        if not ingested:
            raise FileNotFoundError(
                f"No dataset subdirectories matching profile {args.profile!r} found under {src_root}"
            )
    else:
        prov = ingest_dataset(
            args.dataset,
            source_dir=src_root,
            out_dir=out_root,
            verify_checksums=bool(args.verify_checksums),
            checksums=expected_checksums,
            max_workers=max(1, int(args.max_workers)),
            max_items=args.max_items,
            build_features=not bool(args.no_features),
        )
        ingested.append(prov)
        print(f"[ingest] {args.dataset}: scope={prov.get('usage_scope')} modality={prov.get('modality')}")

    manifest = build_corpus_manifest(out_root, profile=args.profile, persist=True)
    print(
        f"[corpus] manifest -> {out_root / 'corpus_manifest.json'} "
        f"(datasets={len(manifest['datasets'])}, usage_scope={manifest['usage_scope']}, "
        f"dashcam_clips={manifest['dashcam_clip_count']})"
    )

    if args.update_canonical:
        build_dataset_manifest(persist=True)
        print("[corpus] updated canonical data/manifests/dataset_manifest.json (--update-canonical)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
