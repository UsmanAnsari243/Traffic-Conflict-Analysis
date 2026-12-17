# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Large-scale multi-source corpus adapters, QA gates, checksum verification, and leakage-free splitters.

Supports:
  - Dashcam detection / MOT: BDD100K, KITTI, COCO-Traffic
  - Dashcam anomaly events: DoTA, DAD, CCD -> dashcam_events.parquet
  - Metric trajectories (10 Hz TRAJ_COLUMNS): Argoverse 2, Waymo Open, nuScenes,
    LevelXData (highD, inD, rounD, exiD), INTERACTION, full USDOT NGSIM, Zenodo Songdo

Never automates or bypasses gated login portals.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ..risk.annotations import audit_trajectory_quality
from ..risk.dataset import build_scene_features
from ..risk.manifest import validate_scene_splits
from ..risk.real_datasets import _qa_and_persist_scene, _split_ngsim_segments
from ..utils.config import ROOT
from ..utils.io import TRAJ_COLUMNS, validate_trajectories
from .benchmark_adapter import (
    _resample_tracks_10hz,
    adapt_ind_highd,
    adapt_ngsim,
    adapt_roco,
    adapt_songdo,
)

try:
    import polars as pl
except ImportError:  # pragma: no cover - polars is in core requirements
    pl = None  # type: ignore[assignment]

CANONICAL_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "bus",
    5: "truck",
}

BDD100K_CLASS_MAP: dict[str, int | None] = {
    "pedestrian": 0,
    "rider": 0,
    "person": 0,
    "other person": None,
    "bicycle": 1,
    "bike": 1,
    "car": 2,
    "motorcycle": 3,
    "motor": 3,
    "bus": 4,
    "truck": 5,
    "trailer": None,
    "train": None,
    "traffic light": None,
    "traffic sign": None,
    "other vehicle": None,
}

GENERIC_DET_CLASS_MAP: dict[str, int | None] = {
    **BDD100K_CLASS_MAP,
    "van": 2,
    "suv": 2,
    "pickup": 2,
    "taxi": 2,
    "cyclist": 1,
    "person_sitting": 0,
    "tram": 4,
    "construction_vehicle": 5,
    "emergency_vehicle": 2,
}

_TRAJ_CLASS_CODE_MAP: dict[str, str] = {
    "0": "car",
    "1": "person",
    "2": "bicycle",
    "3": "motorcycle",
    "4": "bus",
    "5": "truck",
    "vehicle": "car",
    "passenger_car": "car",
    "car": "car",
    "pedestrian": "person",
    "person": "person",
    "cyclist": "bicycle",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "motorcycle": "motorcycle",
    "motorcyclist": "motorcycle",
    "motorbike": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "heavy_vehicle": "truck",
    "unknown": "car",
}

DASHCAM_EVENT_COLUMNS: list[str] = [
    "clip_id",
    "dataset",
    "split",
    "fps",
    "num_frames",
    "anomaly_start_frame",
    "anomaly_end_frame",
    "anomaly_start_s",
    "ego_involved",
    "scenario_type",
    "sha256",
]

SUPPORTED_DATASETS: tuple[str, ...] = (
    "bdd100k",
    "waymo",
    "nuscenes",
    "av2",
    "dota",
    "dad",
    "ccd",
    "ngsim_full",
    "zenodo_full",
    "ind",
    "highd",
    "round",
    "exid",
    "interaction",
    "kitti",
    "coco_traffic",
)

DATASET_POLICY_DEFAULTS: dict[str, dict[str, Any]] = {
    "bdd100k": {
        "source_url": "https://bdd-data.berkeley.edu/",
        "license": "UC Berkeley / BAIR Non-Commercial Research License",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "waymo": {
        "source_url": "https://waymo.com/open/",
        "license": "Waymo Non-Commercial License",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "nuscenes": {
        "source_url": "https://www.nuscenes.org/",
        "license": "CC BY-NC-SA 4.0",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "av2": {
        "source_url": "https://www.argoverse.org/",
        "license": "CC BY-NC-SA 4.0",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "dota": {
        "source_url": "https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly",
        "license": "Academic / Non-Commercial Research",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "dad": {
        "source_url": "https://aliensunmin.github.io/project/dashcam/",
        "license": "Academic / Non-Commercial Research",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "ccd": {
        "source_url": "https://github.com/Cogito2012/CarCrashDataset",
        "license": "Academic / Non-Commercial Research",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "highd": {
        "source_url": "https://levelxdata.com/highd-dataset/",
        "license": "Academic DUA (Non-Commercial)",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "ind": {
        "source_url": "https://levelxdata.com/ind-dataset/",
        "license": "Academic DUA (Non-Commercial)",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "round": {
        "source_url": "https://levelxdata.com/round-dataset/",
        "license": "Academic DUA (Non-Commercial)",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "exid": {
        "source_url": "https://levelxdata.com/exid-dataset/",
        "license": "Academic DUA (Non-Commercial)",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "interaction": {
        "source_url": "https://interaction-dataset.com/",
        "license": "Academic DUA (Non-Commercial)",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "ngsim_full": {
        "source_url": "https://data.transportation.gov/resource/8ect-6jqj.json",
        "license": "Public Domain (US DOT / FHWA)",
        "usage_scope": "agpl_commercial_clean",
        "commercial_use_allowed": True,
    },
    "zenodo_full": {
        "source_url": "https://zenodo.org/records/13828383",
        "license": "CC-BY-4.0",
        "usage_scope": "agpl_commercial_clean",
        "commercial_use_allowed": True,
    },
    "kitti": {
        "source_url": "https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d",
        "license": "CC BY-NC-SA 3.0",
        "usage_scope": "non_commercial_research",
        "commercial_use_allowed": False,
    },
    "coco_traffic": {
        "source_url": "https://cocodataset.org/",
        "license": "CC-BY-4.0",
        "usage_scope": "agpl_commercial_clean",
        "commercial_use_allowed": True,
    },
}

_SONGDO_SCENE_RE = re.compile(r"^(?:songdo|zenodo)_(\d{4}-\d{2}-\d{2})_([A-Za-z0-9]+)")
_NGSIM_SCENE_RE = re.compile(r"^ngsim_([a-z0-9\-]+?)(?:_seg\d+|_\d+)?$")
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_corpus_profiles(path: Path | None = None) -> dict[str, Any]:
    """Load configs/corpus_profiles.yaml safely."""
    cfg_path = Path(path) if path is not None else (ROOT / "configs" / "corpus_profiles.yaml")
    if not cfg_path.is_file():
        return {}
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


def get_dataset_policy(dataset: str, profiles_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return license, source URL, usage_scope, and commercial_use_allowed for a dataset."""
    key = str(dataset).strip().lower()
    cfg_data = profiles_cfg if profiles_cfg is not None else load_corpus_profiles()
    ds_entry = ((cfg_data.get("datasets") or {}).get(key)) or {}
    base = dict(DATASET_POLICY_DEFAULTS.get(key, {}))
    for k in ("source_url", "license", "usage_scope", "commercial_use_allowed", "name"):
        if k in ds_entry and ds_entry[k] is not None:
            base[k] = ds_entry[k]
    base.setdefault("source_url", "")
    base.setdefault("license", "Unknown")
    base.setdefault("usage_scope", "non_commercial_research")
    base.setdefault("commercial_use_allowed", False)
    return base


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_file_checksums(
    root_dir: Path | str,
    expected_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 digests for staged files under `root_dir` against an optional map."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Source directory not found for checksum verification: {root}")
    expected = {
        str(k).replace("\\", "/"): str(v).strip().lower()
        for k, v in (expected_sha256 or {}).items()
    }
    verified: dict[str, str] = {}
    mismatches: list[dict[str, str]] = []
    missing: list[str] = []

    if expected:
        for rel, exp_hash in sorted(expected.items()):
            cand = root / rel
            if not cand.is_file():
                missing.append(rel)
                continue
            actual = _sha256_file(cand)
            if actual != exp_hash:
                mismatches.append({"file": rel, "expected": exp_hash, "actual": actual})
            else:
                verified[rel] = actual
    else:
        for fpath in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = fpath.relative_to(root).as_posix()
            verified[rel] = _sha256_file(fpath)

    return {
        "ok": len(mismatches) == 0 and len(missing) == 0,
        "verified_count": len(verified),
        "mismatches": mismatches,
        "missing": missing,
        "sha256": verified,
    }


def _read_tabular_streaming(path: Path, *, columns: list[str] | None = None, limit_rows: int | None = None) -> pd.DataFrame:
    """Read Parquet or CSV with Polars streaming scan (when available) and pandas fallback."""
    suffix = path.suffix.lower()
    if pl is not None:
        try:
            if suffix == ".parquet":
                lf = pl.scan_parquet(str(path))
            elif suffix in (".csv", ".txt"):
                lf = pl.scan_csv(str(path), ignore_errors=True)
            else:
                lf = None
            if lf is not None:
                if columns:
                    avail = set(lf.collect_schema().names())
                    sel = [c for c in columns if c in avail]
                    if sel:
                        lf = lf.select(sel)
                if limit_rows is not None and limit_rows > 0:
                    lf = lf.limit(int(limit_rows))
                return lf.collect().to_pandas()
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            logging.getLogger(__name__).debug("Polars streaming read fallback for %s: %s", path, exc)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, nrows=limit_rows)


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


# ---------------------------------------------------------------------------
# Leakage-Free Location & Session Splitters (SPEC §2.3)
# ---------------------------------------------------------------------------

def location_of_corpus_scene(
    scene_id: str,
    *,
    location_map: dict[str, str] | None = None,
) -> str:
    """Return canonical physical location/session key so scenes from one site/log never cross splits."""
    sid = str(scene_id).strip()
    low = sid.lower()
    if location_map and sid in location_map and location_map[sid]:
        prefix = low.split("_", 1)[0]
        val = str(location_map[sid]).strip().lower()
        return val if ":" in val else f"{prefix}:{val}"

    m_ng = _NGSIM_SCENE_RE.match(low)
    if m_ng:
        return f"ngsim:{m_ng.group(1)}"

    m_sg = _SONGDO_SCENE_RE.match(low)
    if m_sg:
        return f"songdo:{m_sg.group(2).lower()}"

    parts = [p for p in low.split("_") if p]
    if not parts:
        return low

    prefix = parts[0]
    if prefix in ("ind", "highd", "round", "exid") and len(parts) >= 2:
        return f"{prefix}:{parts[1]}"
    if prefix == "interaction" and len(parts) >= 2:
        return f"interaction:{parts[1]}"
    if prefix == "av2":
        if len(parts) >= 3:
            return f"av2:{parts[1]}_{parts[2]}"
        if len(parts) == 2:
            return f"av2:{parts[1]}"
    if prefix == "waymo" and len(parts) >= 2:
        return f"waymo:{parts[1]}"
    if prefix == "nuscenes" and len(parts) >= 3:
        return f"nuscenes:{parts[1]}_{parts[2]}"
    if prefix in ("bdd100k", "dota", "dad", "ccd") and len(parts) >= 2:
        return f"{prefix}:{parts[1]}"
    if len(parts) >= 2:
        return f"{parts[0]}:{parts[1]}"
    return low


def assign_corpus_disjoint_splits(
    scene_ids: list[str],
    *,
    location_map: dict[str, str] | None = None,
    explicit_splits: dict[str, str] | None = None,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[list[str], list[str], list[str]]:
    """Assign leakage-free train/val/test splits grouped by physical location/session key."""
    ordered = list(dict.fromkeys(str(s) for s in scene_ids if str(s).strip()))
    if not ordered:
        return [], [], []

    tr: list[str] = []
    va: list[str] = []
    te: list[str] = []
    remaining: list[str] = []

    if explicit_splits:
        used_locs: dict[str, str] = {}
        for sid in ordered:
            sp = str(explicit_splits.get(sid, "")).strip().lower()
            loc = location_of_corpus_scene(sid, location_map=location_map)
            if sp in ("train", "val", "test"):
                if loc in used_locs and used_locs[loc] != sp:
                    raise ValueError(
                        f"Explicit split causes location leakage for {loc!r}: "
                        f"{used_locs[loc]} vs {sp} ({sid})"
                    )
                used_locs[loc] = sp
                if sp == "train":
                    tr.append(sid)
                elif sp == "val":
                    va.append(sid)
                else:
                    te.append(sid)
            else:
                remaining.append(sid)
    else:
        remaining = ordered

    if remaining:
        by_loc: dict[str, list[str]] = {}
        for sid in remaining:
            loc = location_of_corpus_scene(sid, location_map=location_map)
            by_loc.setdefault(loc, []).append(sid)
        locs = sorted(by_loc)
        n_locs = len(locs)
        if n_locs == 1:
            tr_locs, va_locs, te_locs = locs, [], []
        elif n_locs == 2:
            tr_locs, va_locs, te_locs = [locs[0]], [locs[1]], []
        else:
            n_val = max(1, round(n_locs * float(val_frac)))
            n_test = max(1, round(n_locs * float(test_frac)))
            while n_val + n_test >= n_locs:
                if n_test > 1:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break
            n_train = n_locs - n_val - n_test
            tr_locs = locs[:n_train]
            va_locs = locs[n_train : n_train + n_val]
            te_locs = locs[n_train + n_val :]

        tr.extend(s for loc in tr_locs for s in by_loc[loc])
        va.extend(s for loc in va_locs for s in by_loc[loc])
        te.extend(s for loc in te_locs for s in by_loc[loc])

    validate_scene_splits(tr, va, te)
    tr_locs_set = {location_of_corpus_scene(s, location_map=location_map) for s in tr}
    va_locs_set = {location_of_corpus_scene(s, location_map=location_map) for s in va}
    te_locs_set = {location_of_corpus_scene(s, location_map=location_map) for s in te}
    assert not (tr_locs_set & va_locs_set), f"Location leakage train/val: {tr_locs_set & va_locs_set}"
    assert not (tr_locs_set & te_locs_set), f"Location leakage train/test: {tr_locs_set & te_locs_set}"
    assert not (va_locs_set & te_locs_set), f"Location leakage val/test: {va_locs_set & te_locs_set}"
    return tr, va, te


def assign_dashcam_disjoint_splits(
    events_df: pd.DataFrame,
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> pd.DataFrame:
    """Assign clip/session-disjoint splits on a dashcam events table and assert zero leakage."""
    if events_df is None or events_df.empty:
        return pd.DataFrame(columns=DASHCAM_EVENT_COLUMNS)
    df = events_df.copy()
    df["clip_id"] = df["clip_id"].astype(str)
    loc_map: dict[str, str] = {}
    explicit: dict[str, str] = {}
    for _, row in df.iterrows():
        cid = str(row["clip_id"])
        ds = str(row.get("dataset") or "dashcam").strip().lower()
        low_cid = cid.strip().lower()
        rest = low_cid
        for pfx in (f"{ds}_", "dota_", "dad_", "ccd_"):
            if pfx and rest.startswith(pfx):
                rest = rest[len(pfx):]
                break
        loc_key = re.sub(r"_(?:seg|part|chunk)\d+$", "", rest) or rest or low_cid[:6]
        loc_map[cid] = f"{ds}:{loc_key}"
        sp = str(row.get("split") or "").strip().lower()
        if sp in ("train", "val", "test"):
            explicit[cid] = sp

    try:
        tr, va, te = assign_corpus_disjoint_splits(
            df["clip_id"].tolist(),
            location_map=loc_map,
            explicit_splits=explicit if explicit else None,
            val_frac=val_frac,
            test_frac=test_frac,
        )
    except ValueError:
        tr, va, te = assign_corpus_disjoint_splits(
            df["clip_id"].tolist(),
            location_map=loc_map,
            explicit_splits=None,
            val_frac=val_frac,
            test_frac=test_frac,
        )

    sp_map = {**{c: "train" for c in tr}, **{c: "val" for c in va}, **{c: "test" for c in te}}
    df["split"] = df["clip_id"].map(sp_map).fillna("train")
    return df


# ---------------------------------------------------------------------------
# Trajectory Dataset Adapters (10 Hz TRAJ_COLUMNS)
# ---------------------------------------------------------------------------

def adapt_av2_scenario(
    df_or_path: pd.DataFrame | str | Path,
    *,
    scene_id: str | None = None,
    target_fps: float = 10.0,
) -> tuple[pd.DataFrame, str]:
    """Adapt an Argoverse 2 motion-forecasting Parquet/CSV scenario into 10 Hz TRAJ_COLUMNS."""
    if isinstance(df_or_path, (str, Path)):
        p = Path(df_or_path)
        raw = _read_tabular_streaming(p)
        default_sid = f"av2_{p.stem}"
    else:
        raw = df_or_path.copy()
        default_sid = "av2_scenario"

    if raw is None or raw.empty:
        return pd.DataFrame(columns=TRAJ_COLUMNS), scene_id or default_sid

    city = str(raw["city"].iloc[0]).strip().lower() if "city" in raw.columns else "city"
    log_id = str(raw["scenario_id"].iloc[0]).strip().lower() if "scenario_id" in raw.columns else (
        str(raw["log_id"].iloc[0]).strip().lower() if "log_id" in raw.columns else Path(default_sid).stem
    )
    resolved_sid = scene_id or f"av2_{city}_{log_id}"

    col_map = {
        "track_id": "track_id",
        "object_id": "track_id",
        "position_x": "x",
        "x": "x",
        "position_y": "y",
        "y": "y",
        "timestep": "timestep",
        "timestamp_ns": "timestamp_ns",
        "t": "t_raw",
    }
    renamed = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns}).copy()
    if not {"track_id", "x", "y"}.issubset(renamed.columns):
        return pd.DataFrame(columns=TRAJ_COLUMNS), resolved_sid

    # Argoverse track_ids can be string UUIDs; deterministically factorize to positive ints
    if pd.api.types.is_numeric_dtype(renamed["track_id"]):
        renamed["track_id"] = pd.to_numeric(renamed["track_id"], errors="coerce")
    else:
        codes, _ = pd.factorize(renamed["track_id"].astype(str), sort=True)
        renamed["track_id"] = codes + 1

    if "t_raw" in renamed.columns:
        t_num = pd.to_numeric(renamed["t_raw"], errors="coerce")
        renamed["t_raw"] = t_num - float(t_num.min())
    elif "timestamp_ns" in renamed.columns:
        ns_num = pd.to_numeric(renamed["timestamp_ns"], errors="coerce")
        renamed["t_raw"] = (ns_num - float(ns_num.min())) / 1e9
    elif "timestep" in renamed.columns:
        ts_num = pd.to_numeric(renamed["timestep"], errors="coerce")
        renamed["t_raw"] = (ts_num - float(ts_num.min())) * 0.1
    else:
        return pd.DataFrame(columns=TRAJ_COLUMNS), resolved_sid

    cls_col = next((c for c in ("object_type", "cls", "class", "category") if c in renamed.columns), None)
    traj = _resample_tracks_10hz(
        renamed,
        scene_id=resolved_sid,
        target_fps=target_fps,
        cls_col=cls_col,
        code_map=_TRAJ_CLASS_CODE_MAP,
    )
    return traj, resolved_sid


def adapt_waymo_motion(
    df_or_path: pd.DataFrame | str | Path,
    *,
    scene_id: str | None = None,
    target_fps: float = 10.0,
) -> tuple[pd.DataFrame, str]:
    """Adapt exported Waymo Open Motion/Perception trajectory tables into 10 Hz TRAJ_COLUMNS."""
    if isinstance(df_or_path, (str, Path)):
        p = Path(df_or_path)
        raw = _read_tabular_streaming(p)
        default_sid = f"waymo_{p.stem}"
    else:
        raw = df_or_path.copy()
        default_sid = "waymo_segment"

    if raw is None or raw.empty:
        return pd.DataFrame(columns=TRAJ_COLUMNS), scene_id or default_sid

    seg_val = str(raw["run_segment"].iloc[0]).strip().lower() if "run_segment" in raw.columns else (
        str(raw["segment_id"].iloc[0]).strip().lower() if "segment_id" in raw.columns else Path(default_sid).stem
    )
    resolved_sid = scene_id or (seg_val if seg_val.startswith("waymo_") else f"waymo_{seg_val}")

    col_map = {
        "object_id": "track_id",
        "track_id": "track_id",
        "center_x": "x",
        "x": "x",
        "center_y": "y",
        "y": "y",
        "timestamp_micros": "t_micros",
        "timestamp_s": "t_raw",
        "t": "t_raw",
        "frame": "frame",
    }
    renamed = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns}).copy()
    if not {"track_id", "x", "y"}.issubset(renamed.columns):
        return pd.DataFrame(columns=TRAJ_COLUMNS), resolved_sid

    if not pd.api.types.is_numeric_dtype(renamed["track_id"]):
        codes, _ = pd.factorize(renamed["track_id"].astype(str), sort=True)
        renamed["track_id"] = codes + 1

    if "t_raw" in renamed.columns:
        t_num = pd.to_numeric(renamed["t_raw"], errors="coerce")
        renamed["t_raw"] = t_num - float(t_num.min())
    elif "t_micros" in renamed.columns:
        us_num = pd.to_numeric(renamed["t_micros"], errors="coerce")
        renamed["t_raw"] = (us_num - float(us_num.min())) / 1e6
    elif "frame" in renamed.columns:
        fr_num = pd.to_numeric(renamed["frame"], errors="coerce")
        renamed["t_raw"] = (fr_num - float(fr_num.min())) / 10.0
    else:
        return pd.DataFrame(columns=TRAJ_COLUMNS), resolved_sid

    cls_col = next((c for c in ("object_type", "type", "cls", "class") if c in renamed.columns), None)
    traj = _resample_tracks_10hz(
        renamed,
        scene_id=resolved_sid,
        target_fps=target_fps,
        cls_col=cls_col,
        code_map=_TRAJ_CLASS_CODE_MAP,
    )
    return traj, resolved_sid


def adapt_nuscenes_trajectories(
    df_or_path: pd.DataFrame | str | Path,
    *,
    scene_id: str | None = None,
    location: str | None = None,
    target_fps: float = 10.0,
) -> tuple[pd.DataFrame, str]:
    """Adapt nuScenes trajectory CSV/Parquet tables (keyframes 2 Hz or sweeps 10–20 Hz) to 10 Hz TRAJ_COLUMNS."""
    if isinstance(df_or_path, (str, Path)):
        p = Path(df_or_path)
        raw = _read_tabular_streaming(p)
        default_sid = f"nuscenes_{location or 'urban'}_{p.stem}"
    else:
        raw = df_or_path.copy()
        default_sid = f"nuscenes_{location or 'urban'}_scene"

    if raw is None or raw.empty:
        return pd.DataFrame(columns=TRAJ_COLUMNS), scene_id or default_sid

    loc = str(raw["location"].iloc[0]).strip().lower().replace("-", "") if "location" in raw.columns else (location or "urban")
    log_tok = str(raw["scene_token"].iloc[0]).strip().lower()[:12] if "scene_token" in raw.columns else Path(default_sid).stem
    resolved_sid = scene_id or f"nuscenes_{loc}_{log_tok}"

    col_map = {
        "instance_token": "track_id",
        "track_id": "track_id",
        "translation_x": "x",
        "x": "x",
        "translation_y": "y",
        "y": "y",
        "timestamp": "t_micros",
        "t": "t_raw",
        "frame": "frame",
    }
    renamed = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns}).copy()
    if not {"track_id", "x", "y"}.issubset(renamed.columns):
        return pd.DataFrame(columns=TRAJ_COLUMNS), resolved_sid

    if not pd.api.types.is_numeric_dtype(renamed["track_id"]):
        codes, _ = pd.factorize(renamed["track_id"].astype(str), sort=True)
        renamed["track_id"] = codes + 1

    if "t_raw" in renamed.columns:
        t_num = pd.to_numeric(renamed["t_raw"], errors="coerce")
        renamed["t_raw"] = t_num - float(t_num.min())
    elif "t_micros" in renamed.columns:
        us_num = pd.to_numeric(renamed["t_micros"], errors="coerce")
        # nuScenes timestamps are in microseconds (~1.5e15)
        scale = 1e6 if float(us_num.max()) > 1e11 else 1.0
        renamed["t_raw"] = (us_num - float(us_num.min())) / scale
    elif "frame" in renamed.columns:
        fr_num = pd.to_numeric(renamed["frame"], errors="coerce")
        renamed["t_raw"] = (fr_num - float(fr_num.min())) / 2.0
    else:
        return pd.DataFrame(columns=TRAJ_COLUMNS), resolved_sid

    cls_col = next((c for c in ("category_name", "cls", "class", "type") if c in renamed.columns), None)
    if cls_col:
        # Map nuScenes hierarchical categories like 'vehicle.car' -> 'car', 'human.pedestrian.adult' -> 'person'
        renamed[cls_col] = (
            renamed[cls_col]
            .astype(str)
            .str.lower()
            .map(
                lambda s: (
                    "person" if "pedestrian" in s else
                    "bicycle" if "bicycle" in s else
                    "motorcycle" if "motorcycle" in s else
                    "bus" if "bus" in s else
                    "truck" if ("truck" in s or "trailer" in s) else
                    "car"
                )
            )
        )
    traj = _resample_tracks_10hz(
        renamed,
        scene_id=resolved_sid,
        target_fps=target_fps,
        cls_col=cls_col,
        code_map=_TRAJ_CLASS_CODE_MAP,
        min_raw_samples=3,
    )
    return traj, resolved_sid


def adapt_levelxdata_file(
    csv_path: Path | str,
    *,
    dataset_name: str = "ind",
    source_fps: float = 25.0,
) -> tuple[pd.DataFrame, str, str]:
    """Adapt a LevelXData CSV (`highD`, `inD`, `rounD`, `exiD`) into 10 Hz TRAJ_COLUMNS and location ID."""
    p = Path(csv_path)
    ds = str(dataset_name).strip().lower()
    raw = _read_tabular_streaming(p)
    stem = p.stem.replace("_tracks", "")
    loc_id = stem

    meta_cand = p.with_name(f"{stem}_recordingMeta.csv")
    if meta_cand.is_file():
        try:
            meta_df = pd.read_csv(meta_cand, nrows=1)
            if "locationId" in meta_df.columns:
                loc_id = f"loc{int(meta_df['locationId'].iloc[0])}"
            if "frameRate" in meta_df.columns:
                source_fps = float(meta_df["frameRate"].iloc[0])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger(__name__).debug("Failed reading LevelXData meta %s: %s", meta_cand, exc)

    scene_id = f"{ds}_{loc_id}_{stem}" if not stem.lower().startswith(f"{ds}_") else stem
    if raw.empty:
        return pd.DataFrame(columns=TRAJ_COLUMNS), scene_id, loc_id
    traj = adapt_ind_highd(raw, scene_id=scene_id, source_fps=source_fps, target_fps=10.0)
    return traj, scene_id, loc_id


# ---------------------------------------------------------------------------
# BDD100K & Detection/MOT Adapters (Canonical 6-Class YOLO + Optional MOT)
# ---------------------------------------------------------------------------

def _image_dimensions(img_path: Path, default: tuple[int, int] = (1280, 720)) -> tuple[int, int]:
    """Read (width, height) from image header without heavy decoding when possible."""
    if not img_path.is_file():
        return default
    try:
        from PIL import Image

        with Image.open(img_path) as im:
            w, h = im.size
            if w > 0 and h > 0:
                return int(w), int(h)
    except (ImportError, OSError, ValueError) as exc:
        logging.getLogger(__name__).debug("PIL image header read failed for %s: %s", img_path, exc)
    try:
        import cv2

        arr = cv2.imread(str(img_path))
        if arr is not None and arr.ndim >= 2:
            return int(arr.shape[1]), int(arr.shape[0])
    except (ImportError, OSError, ValueError, TypeError) as exc:
        logging.getLogger(__name__).debug("OpenCV image read failed for %s: %s", img_path, exc)
    return default


def _parse_bdd100k_json_records(json_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        if "frames" in raw and isinstance(raw["frames"], list):
            return raw["frames"]
        if "labels" in raw:
            return [raw]
    return []


def adapt_bdd100k_detection(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    max_images_per_split: int | None = None,
    write_mot_parquet: bool = True,
) -> dict[str, Any]:
    """Convert BDD100K 100K Detection / MOT JSON annotations into 6-class YOLO labels + data.yaml + optional MOT parquet.

    Preserves BDD100K's official `train`/`val`/`test` video-session splits strictly.
    """
    src = Path(source_dir)
    dst = Path(out_dir)
    if not src.exists():
        raise FileNotFoundError(f"BDD100K source directory not found: {src}")

    for sp in ("train", "val"):
        (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    dropped_boxes = 0
    kept_boxes = 0
    mot_rows: list[dict[str, Any]] = []
    explicit_splits: dict[str, str] = {}

    split_json_candidates: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for sp in ("train", "val", "test"):
        for cand in (
            src / "labels" / "det_20" / f"det_{sp}.json",
            src / "labels" / "det_20" / f"{sp}.json",
            src / "labels" / f"bdd100k_labels_images_{sp}.json",
            src / f"{sp}.json",
        ):
            if cand.is_file():
                split_json_candidates[sp].append(cand)
        per_frame_dir = src / "labels" / "box_track_20" / sp
        if per_frame_dir.is_dir():
            split_json_candidates[sp].extend(sorted(per_frame_dir.glob("*.json")))
        det_dir = src / "labels" / "det_20" / sp
        if det_dir.is_dir():
            split_json_candidates[sp].extend(sorted(det_dir.glob("*.json")))

    def _find_image(name: str, split: str) -> Path | None:
        base_name = Path(name).name
        for cand in (
            src / "images" / "100k" / split / base_name,
            src / "images" / split / base_name,
            src / "images" / "track" / split / base_name,
            src / split / base_name,
            src / base_name,
        ):
            if cand.is_file():
                return cand
        return None

    for sp in ("train", "val", "test"):
        records: list[dict[str, Any]] = []
        for jp in split_json_candidates[sp]:
            records.extend(_parse_bdd100k_json_records(jp))
        if max_images_per_split is not None and max_images_per_split > 0:
            records = records[: int(max_images_per_split)]
        if sp == "test" and records:
            (dst / "images" / "test").mkdir(parents=True, exist_ok=True)
            (dst / "labels" / "test").mkdir(parents=True, exist_ok=True)

        for frame_idx, rec in enumerate(records):
            name = str(rec.get("name") or rec.get("videoName") or f"frame_{frame_idx:06d}.jpg")
            stem = Path(name).stem
            video_name = str(rec.get("videoName") or stem.split("-")[0])
            scene_key = f"bdd100k_{video_name}_{stem}"
            explicit_splits[scene_key] = sp

            img_src = _find_image(name, sp)
            img_w, img_h = _image_dimensions(img_src) if img_src is not None else (1280, 720)
            labels = rec.get("labels") or []
            yolo_lines: list[str] = []
            for lbl in labels:
                cat = str(lbl.get("category") or "").strip().lower()
                cid = BDD100K_CLASS_MAP.get(cat)
                if cid is None:
                    dropped_boxes += 1
                    continue
                box = lbl.get("box2d")
                if not isinstance(box, dict):
                    continue
                x1 = float(box.get("x1", 0.0))
                y1 = float(box.get("y1", 0.0))
                x2 = float(box.get("x2", 0.0))
                y2 = float(box.get("y2", 0.0))
                bw_px = max(0.0, x2 - x1)
                bh_px = max(0.0, y2 - y1)
                if bw_px <= 1.0 or bh_px <= 1.0:
                    dropped_boxes += 1
                    continue
                xc = min(1.0, max(0.0, ((x1 + x2) * 0.5) / img_w))
                yc = min(1.0, max(0.0, ((y1 + y2) * 0.5) / img_h))
                bw = min(1.0, max(0.0, bw_px / img_w))
                bh = min(1.0, max(0.0, bh_px / img_h))
                if bw <= 1e-4 or bh <= 1e-4:
                    dropped_boxes += 1
                    continue
                yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                kept_boxes += 1
                if write_mot_parquet and ("id" in lbl or "trackId" in lbl):
                    mot_rows.append({
                        "video_id": video_name,
                        "split": sp,
                        "frame_idx": int(rec.get("frameIndex", frame_idx)),
                        "track_id": str(lbl.get("id", lbl.get("trackId"))),
                        "cls": CANONICAL_CLASSES[cid],
                        "cls_id": cid,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    })

            if not yolo_lines:
                continue
            lbl_out = dst / "labels" / sp / f"{stem}.txt"
            lbl_out.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
            if img_src is not None:
                _link_or_copy(img_src, dst / "images" / sp / img_src.name)
            counts[sp] += 1

    data_yaml = dst / "data.yaml"
    yaml_payload: dict[str, Any] = {
        "path": str(dst.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": CANONICAL_CLASSES,
    }
    if counts["test"] > 0:
        yaml_payload["test"] = "images/test"
    data_yaml.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    mot_path: Path | None = None
    if write_mot_parquet and mot_rows:
        mot_path = dst / "mot.parquet"
        pd.DataFrame(mot_rows).to_parquet(mot_path, index=False)

    return {
        "dataset": "bdd100k",
        "data_yaml": str(data_yaml),
        "mot_parquet": str(mot_path) if mot_path is not None else None,
        "counts": counts,
        "kept_boxes": kept_boxes,
        "dropped_boxes": dropped_boxes,
        "explicit_splits": explicit_splits,
    }


def adapt_generic_yolo_or_coco_detection(
    dataset_name: str,
    source_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Stage or normalize local KITTI / COCO-Traffic / Waymo / nuScenes YOLO or COCO-JSON exports into 6-class data.yaml."""
    src = Path(source_dir)
    dst = Path(out_dir)
    if not src.exists():
        raise FileNotFoundError(f"Detection source directory not found: {src}")

    # If a valid data.yaml already exists inside source_dir, normalize/reference it cleanly
    existing_yaml = src / "data.yaml"
    if existing_yaml.is_file():
        raw_cfg = yaml.safe_load(existing_yaml.read_text(encoding="utf-8")) or {}
        dst.mkdir(parents=True, exist_ok=True)
        out_yaml = dst / "data.yaml"
        norm_cfg = {
            "path": str(Path(raw_cfg.get("path") or src).resolve()),
            "train": raw_cfg.get("train", "images/train"),
            "val": raw_cfg.get("val", "images/val"),
            "names": CANONICAL_CLASSES,
        }
        if raw_cfg.get("test"):
            norm_cfg["test"] = raw_cfg["test"]
        out_yaml.write_text(yaml.safe_dump(norm_cfg, sort_keys=False), encoding="utf-8")
        return {
            "dataset": dataset_name,
            "data_yaml": str(out_yaml),
            "counts": {},
        }

    # Support COCO instances JSONs (instances_train*.json / instances_val*.json)
    for sp in ("train", "val"):
        (dst / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    for sp in ("train", "val"):
        json_cands = sorted(src.glob(f"*{sp}*.json")) + sorted((src / "annotations").glob(f"*{sp}*.json") if (src / "annotations").is_dir() else [])
        for jp in json_cands:
            payload = json.loads(jp.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or "images" not in payload or "annotations" not in payload:
                continue
            cat_lookup = {
                int(c["id"]): GENERIC_DET_CLASS_MAP.get(str(c.get("name", "")).strip().lower())
                for c in (payload.get("categories") or [])
            }
            img_lookup = {int(im["id"]): im for im in (payload.get("images") or [])}
            per_img_lines: dict[int, list[str]] = {}
            for ann in payload.get("annotations") or []:
                cid = cat_lookup.get(int(ann.get("category_id", -1)))
                if cid is None:
                    continue
                im = img_lookup.get(int(ann.get("image_id", -1)))
                if not im:
                    continue
                iw = max(float(im.get("width", 1280)), 1.0)
                ih = max(float(im.get("height", 720)), 1.0)
                bx, by, bw, bh = [float(v) for v in (ann.get("bbox") or [0, 0, 0, 0])]
                if bw <= 1.0 or bh <= 1.0:
                    continue
                xc = min(1.0, max(0.0, (bx + 0.5 * bw) / iw))
                yc = min(1.0, max(0.0, (by + 0.5 * bh) / ih))
                nw = min(1.0, max(0.0, bw / iw))
                nh = min(1.0, max(0.0, bh / ih))
                per_img_lines.setdefault(int(im["id"]), []).append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            for im_id, lines in per_img_lines.items():
                im = img_lookup[im_id]
                fname = Path(str(im.get("file_name", f"{im_id}.jpg"))).name
                stem = Path(fname).stem
                (dst / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                for cand in (src / "images" / sp / fname, src / f"{sp}2017" / fname, src / sp / fname, src / fname):
                    if cand.is_file():
                        _link_or_copy(cand, dst / "images" / sp / fname)
                        break
                counts[sp] += 1

    out_yaml = dst / "data.yaml"
    out_yaml.write_text(
        yaml.safe_dump(
            {"path": str(dst.resolve()), "train": "images/train", "val": "images/val", "names": CANONICAL_CLASSES},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return {
        "dataset": dataset_name,
        "data_yaml": str(out_yaml),
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Dashcam Anomaly Event Adapters (DoTA / DAD / CCD -> dashcam_events.parquet)
# ---------------------------------------------------------------------------

def adapt_dota_events(source_dir: str | Path) -> pd.DataFrame:
    """Parse DoTA annotation JSONs (or CSV) into canonical DASHCAM_EVENT_COLUMNS."""
    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(f"DoTA directory not found: {src}")

    rows: list[dict[str, Any]] = []
    json_files = sorted(
        p for p in src.rglob("*.json")
        if p.name.lower() not in ("provenance.json", "corpus_manifest.json")
    )
    for jp in json_files:
        raw = json.loads(jp.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        rel_parts = {p.lower() for p in jp.relative_to(src).parts[:-1]}
        dir_split = "val" if "val" in rel_parts else ("test" if "test" in rel_parts else ("train" if "train" in rel_parts else ""))
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("clip_id") or item.get("video_name") or item.get("id") or f"{jp.stem}_{idx}")
            fps = float(item.get("fps", 10.0) or 10.0)
            num_frames = int(item.get("num_frames") or item.get("video_end", 0) or 0)
            a_start = int(item.get("anomaly_start", item.get("anomaly_start_frame", -1)))
            a_end = int(item.get("anomaly_end", item.get("anomaly_end_frame", max(a_start, num_frames - 1))))
            if num_frames <= 0 and a_end > 0:
                num_frames = a_end + 1
            raw_split = str(item.get("split") or "").strip().lower()
            split = raw_split if raw_split in ("train", "val", "test") else dir_split
            rows.append({
                "clip_id": cid if cid.startswith("dota_") else f"dota_{cid}",
                "dataset": "dota",
                "split": split,
                "fps": fps,
                "num_frames": num_frames,
                "anomaly_start_frame": a_start,
                "anomaly_end_frame": a_end,
                "anomaly_start_s": round(float(a_start) / max(fps, 1e-3), 4) if a_start >= 0 else -1.0,
                "ego_involved": bool(item.get("ego_involve", item.get("ego_involved", True))),
                "scenario_type": str(item.get("accident_name") or item.get("scenario_type") or "anomaly"),
                "sha256": _sha256_file(jp),
            })

    if not rows:
        for csv_p in sorted(src.rglob("*.csv")):
            df = pd.read_csv(csv_p)
            if {"clip_id", "anomaly_start_frame"}.issubset(df.columns):
                rel_parts = {p.lower() for p in csv_p.relative_to(src).parts[:-1]}
                dir_split = "val" if "val" in rel_parts else ("test" if "test" in rel_parts else ("train" if "train" in rel_parts else ""))
                for _, r in df.iterrows():
                    fps = float(r.get("fps", 10.0) or 10.0)
                    a_start = int(r["anomaly_start_frame"])
                    a_end = int(r.get("anomaly_end_frame", max(a_start, int(r.get("num_frames", a_start + 1)) - 1)))
                    cid = str(r["clip_id"])
                    raw_sp_val = r.get("split")
                    raw_split = str(raw_sp_val).strip().lower() if pd.notna(raw_sp_val) else ""
                    split = raw_split if raw_split in ("train", "val", "test") else dir_split
                    rows.append({
                        "clip_id": cid if cid.startswith("dota_") else f"dota_{cid}",
                        "dataset": "dota",
                        "split": split,
                        "fps": fps,
                        "num_frames": int(r.get("num_frames", a_end + 1)),
                        "anomaly_start_frame": a_start,
                        "anomaly_end_frame": a_end,
                        "anomaly_start_s": round(float(a_start) / max(fps, 1e-3), 4) if a_start >= 0 else -1.0,
                        "ego_involved": bool(r.get("ego_involved", True)),
                        "scenario_type": str(r.get("scenario_type", "anomaly")),
                        "sha256": _sha256_file(csv_p),
                    })
    if not rows:
        return pd.DataFrame(columns=DASHCAM_EVENT_COLUMNS)
    return assign_dashcam_disjoint_splits(pd.DataFrame(rows)[DASHCAM_EVENT_COLUMNS])


def adapt_dad_events(source_dir: str | Path) -> pd.DataFrame:
    """Parse DAD (Dashcam Accident Dataset) JSON/CSV/TXT annotations into DASHCAM_EVENT_COLUMNS."""
    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(f"DAD directory not found: {src}")

    rows: list[dict[str, Any]] = []
    for cand in sorted(src.rglob("*")):
        if not cand.is_file():
            continue
        low = cand.suffix.lower()
        if low == ".csv":
            df = pd.read_csv(cand)
            if "clip_id" in df.columns:
                fhash = _sha256_file(cand)
                rel_parts = {p.lower() for p in cand.relative_to(src).parts[:-1]}
                dir_split = "val" if "val" in rel_parts else ("test" if "test" in rel_parts else ("train" if "train" in rel_parts else ""))
                for _, r in df.iterrows():
                    fps = float(r.get("fps", 20.0) or 20.0)
                    a_start = int(r.get("anomaly_start_frame", -1))
                    n_fr = int(r.get("num_frames", 100))
                    a_end = int(r.get("anomaly_end_frame", n_fr - 1 if a_start >= 0 else -1))
                    cid = str(r["clip_id"])
                    raw_sp_val = r.get("split")
                    raw_split = str(raw_sp_val).strip().lower() if pd.notna(raw_sp_val) else ""
                    split = raw_split if raw_split in ("train", "val", "test") else dir_split
                    rows.append({
                        "clip_id": cid if cid.startswith("dad_") else f"dad_{cid}",
                        "dataset": "dad",
                        "split": split,
                        "fps": fps,
                        "num_frames": n_fr,
                        "anomaly_start_frame": a_start,
                        "anomaly_end_frame": a_end,
                        "anomaly_start_s": round(float(a_start) / max(fps, 1e-3), 4) if a_start >= 0 else -1.0,
                        "ego_involved": bool(r.get("ego_involved", False)),
                        "scenario_type": str(r.get("scenario_type", "crash" if a_start >= 0 else "normal")),
                        "sha256": fhash,
                    })
        elif low == ".json" and cand.name.lower() not in ("provenance.json", "corpus_manifest.json"):
            raw = json.loads(cand.read_text(encoding="utf-8"))
            entries = raw if isinstance(raw, list) else [raw]
            fhash = _sha256_file(cand)
            rel_parts = {p.lower() for p in cand.relative_to(src).parts[:-1]}
            dir_split = "val" if "val" in rel_parts else ("test" if "test" in rel_parts else ("train" if "train" in rel_parts else ""))
            for idx, item in enumerate(entries):
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("clip_id") or item.get("video_id") or f"{cand.stem}_{idx}")
                fps = float(item.get("fps", 20.0) or 20.0)
                n_fr = int(item.get("num_frames", 100))
                a_start = int(item.get("anomaly_start_frame", item.get("start_frame", -1)))
                a_end = int(item.get("anomaly_end_frame", n_fr - 1 if a_start >= 0 else -1))
                raw_split = str(item.get("split") or "").strip().lower()
                split = raw_split if raw_split in ("train", "val", "test") else dir_split
                rows.append({
                    "clip_id": cid if cid.startswith("dad_") else f"dad_{cid}",
                    "dataset": "dad",
                    "split": split,
                    "fps": fps,
                    "num_frames": n_fr,
                    "anomaly_start_frame": a_start,
                    "anomaly_end_frame": a_end,
                    "anomaly_start_s": round(float(a_start) / max(fps, 1e-3), 4) if a_start >= 0 else -1.0,
                    "ego_involved": bool(item.get("ego_involved", False)),
                    "scenario_type": str(item.get("scenario_type", "crash" if a_start >= 0 else "normal")),
                    "sha256": fhash,
                })
    if not rows:
        return pd.DataFrame(columns=DASHCAM_EVENT_COLUMNS)
    return assign_dashcam_disjoint_splits(pd.DataFrame(rows)[DASHCAM_EVENT_COLUMNS])


def adapt_ccd_events(source_dir: str | Path) -> pd.DataFrame:
    """Parse CCD (CarCrashDataset: Crash-1500.txt / JSON / CSV) into DASHCAM_EVENT_COLUMNS."""
    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(f"CCD directory not found: {src}")

    rows: list[dict[str, Any]] = []
    for txt_p in sorted(src.rglob("*.txt")):
        if "crash" not in txt_p.name.lower() and "normal" not in txt_p.name.lower():
            continue
        fhash = _sha256_file(txt_p)
        rel_parts = {p.lower() for p in txt_p.relative_to(src).parts[:-1]}
        dir_split = "val" if "val" in rel_parts else ("test" if "test" in rel_parts else ("train" if "train" in rel_parts else ""))
        for line in txt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = [p.strip() for p in s.split(",")]
            if len(parts) < 2:
                continue
            vid = parts[0]
            # Crash-1500.txt format: vidname, [binlabels...], startframe, youtubeID, timing, weather, egoinvolve
            a_start = -1
            ego_inv = False
            n_fr = 50
            fps = 10.0
            if "[" in s and "]" in s:
                inner = s[s.index("[") + 1 : s.index("]")]
                bins = [int(float(x)) for x in inner.replace(" ", ",").split(",") if x.strip()]
                if bins:
                    n_fr = len(bins)
                    pos_idx = [i for i, b in enumerate(bins) if b > 0]
                    if pos_idx:
                        a_start = pos_idx[0]
                tail = [p.strip() for p in s[s.index("]") + 1 :].split(",") if p.strip()]
                if tail and tail[0].lstrip("-").isdigit():
                    a_start = int(tail[0])
                if tail:
                    ego_inv = tail[-1].lower() in ("yes", "true", "1", "ego")
            elif len(parts) >= 3 and parts[1].lstrip("-").isdigit():
                a_start = int(parts[1])
                n_fr = int(parts[2]) if parts[2].isdigit() else 50
            a_end = n_fr - 1 if a_start >= 0 else -1
            rows.append({
                "clip_id": vid if vid.startswith("ccd_") else f"ccd_{vid}",
                "dataset": "ccd",
                "split": dir_split,
                "fps": fps,
                "num_frames": n_fr,
                "anomaly_start_frame": a_start,
                "anomaly_end_frame": a_end,
                "anomaly_start_s": round(float(a_start) / fps, 4) if a_start >= 0 else -1.0,
                "ego_involved": bool(ego_inv),
                "scenario_type": "ego_crash" if (a_start >= 0 and ego_inv) else ("crash" if a_start >= 0 else "normal"),
                "sha256": fhash,
            })

    if not rows:
        for csv_p in sorted(src.rglob("*.csv")):
            df = pd.read_csv(csv_p)
            if "clip_id" in df.columns:
                fhash = _sha256_file(csv_p)
                rel_parts = {p.lower() for p in csv_p.relative_to(src).parts[:-1]}
                dir_split = "val" if "val" in rel_parts else ("test" if "test" in rel_parts else ("train" if "train" in rel_parts else ""))
                for _, r in df.iterrows():
                    fps = float(r.get("fps", 10.0) or 10.0)
                    a_start = int(r.get("anomaly_start_frame", -1))
                    n_fr = int(r.get("num_frames", 50))
                    a_end = int(r.get("anomaly_end_frame", n_fr - 1 if a_start >= 0 else -1))
                    cid = str(r["clip_id"])
                    raw_sp_val = r.get("split")
                    raw_split = str(raw_sp_val).strip().lower() if pd.notna(raw_sp_val) else ""
                    split = raw_split if raw_split in ("train", "val", "test") else dir_split
                    rows.append({
                        "clip_id": cid if cid.startswith("ccd_") else f"ccd_{cid}",
                        "dataset": "ccd",
                        "split": split,
                        "fps": fps,
                        "num_frames": n_fr,
                        "anomaly_start_frame": a_start,
                        "anomaly_end_frame": a_end,
                        "anomaly_start_s": round(float(a_start) / max(fps, 1e-3), 4) if a_start >= 0 else -1.0,
                        "ego_involved": bool(r.get("ego_involved", False)),
                        "scenario_type": str(r.get("scenario_type", "crash" if a_start >= 0 else "normal")),
                        "sha256": fhash,
                    })

    if not rows:
        return pd.DataFrame(columns=DASHCAM_EVENT_COLUMNS)
    return assign_dashcam_disjoint_splits(pd.DataFrame(rows)[DASHCAM_EVENT_COLUMNS])


# ---------------------------------------------------------------------------
# Unified Corpus Ingestion & Manifest Builder
# ---------------------------------------------------------------------------

def _ingest_trajectory_scenes(
    items: list[tuple[str, str, pd.DataFrame]],
    *,
    out_dir: Path,
    min_tracks_per_scene: int = 2,
    build_features: bool = True,
    max_workers: int = 1,
) -> dict[str, Any]:
    accepted_scenes: list[str] = []
    rejected_scenes: list[dict[str, Any]] = []
    location_map: dict[str, str] = {}
    sha_map: dict[str, str] = {}
    per_scene_audit: dict[str, dict[str, Any]] = {}
    total_traj_rows = 0
    total_feat_rows = 0

    def _run_one(scene_id: str, loc: str, traj: pd.DataFrame) -> tuple[str, str, dict[str, Any]]:
        outcome, _ = _qa_and_persist_scene(
            traj,
            scene_id=scene_id,
            out_dir=out_dir,
            min_tracks_per_scene=min_tracks_per_scene,
            build_features=build_features,
        )
        return scene_id, loc, outcome

    if max_workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            futures = [pool.submit(_run_one, sid, loc, tr) for sid, loc, tr in items]
            results = [f.result() for f in as_completed(futures)]
        results.sort(key=lambda r: r[0])
    else:
        results = [_run_one(sid, loc, tr) for sid, loc, tr in items]

    for scene_id, loc, outcome in results:
        per_scene_audit[scene_id] = outcome["audit"]
        if outcome["accepted"]:
            accepted_scenes.append(scene_id)
            location_map[scene_id] = loc
            sha_map.update(outcome["files"])
            total_traj_rows += int(outcome["audit"]["rows"])
            total_feat_rows += int(outcome["feature_rows"])
        else:
            rejected_scenes.append({
                "scene_id": scene_id,
                "reason": outcome["reason"],
                "audit": outcome["audit"],
            })

    tr_s, va_s, te_s = assign_corpus_disjoint_splits(accepted_scenes, location_map=location_map)
    return {
        "accepted_scenes": accepted_scenes,
        "rejected_scenes": rejected_scenes,
        "location_map": location_map,
        "sha256": sha_map,
        "splits": {"train": tr_s, "val": va_s, "test": te_s},
        "qa": {
            "status": "evaluated" if accepted_scenes else "not_evaluated",
            "accepted_scene_count": len(accepted_scenes),
            "rejected_scene_count": len(rejected_scenes),
            "total_trajectory_rows": total_traj_rows,
            "total_feature_rows": total_feat_rows,
            "per_scene": per_scene_audit,
        },
    }


def ingest_dataset(
    dataset: str,
    *,
    source_dir: str | Path,
    out_dir: str | Path,
    verify_checksums: bool = False,
    checksums: dict[str, str] | None = None,
    max_workers: int = 1,
    max_items: int | None = None,
    build_features: bool = True,
) -> dict[str, Any]:
    """Ingest a single dataset from `source_dir` into `out_dir/<dataset>/` with QA gating & provenance.json."""
    ds = str(dataset).strip().lower()
    if ds not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset {dataset!r}; expected one of {SUPPORTED_DATASETS}")

    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(f"Source directory for {ds!r} does not exist: {src}")

    ds_out = Path(out_dir) / ds
    ds_out.mkdir(parents=True, exist_ok=True)
    policy = get_dataset_policy(ds)

    checksum_report: dict[str, Any] | None = None
    if verify_checksums:
        checksum_report = verify_file_checksums(src, checksums)
        if not checksum_report["ok"]:
            raise ValueError(
                f"Checksum verification failed for {ds}: "
                f"mismatches={checksum_report['mismatches']}, missing={checksum_report['missing']}"
            )

    provenance: dict[str, Any] = {
        "dataset": ds,
        "dataset_name": policy.get("name", ds),
        "source_url": policy.get("source_url", ""),
        "license": policy.get("license", "Unknown"),
        "usage_scope": policy.get("usage_scope", "non_commercial_research"),
        "commercial_use_allowed": bool(policy.get("commercial_use_allowed", False)),
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "source_dir": str(src.resolve()),
        "checksum_verification": checksum_report,
    }

    if ds == "bdd100k":
        res = adapt_bdd100k_detection(src, ds_out, max_images_per_split=max_items)
        tr_s, va_s, te_s = assign_corpus_disjoint_splits(
            list(res["explicit_splits"].keys()),
            explicit_splits=res["explicit_splits"],
        )
        provenance.update({
            "modality": "detection_mot_dashcam",
            "data_yaml": res["data_yaml"],
            "mot_parquet": res["mot_parquet"],
            "counts": res["counts"],
            "kept_boxes": res["kept_boxes"],
            "dropped_boxes": res["dropped_boxes"],
            "splits": {"train": tr_s, "val": va_s, "test": te_s},
            "sha256": {"data.yaml": _sha256_file(Path(res["data_yaml"]))},
        })
    elif ds in ("kitti", "coco_traffic"):
        res = adapt_generic_yolo_or_coco_detection(ds, src, ds_out)
        provenance.update({
            "modality": "detection",
            "data_yaml": res["data_yaml"],
            "counts": res["counts"],
            "sha256": {"data.yaml": _sha256_file(Path(res["data_yaml"]))},
        })
    elif ds in ("dota", "dad", "ccd"):
        if ds == "dota":
            ev_df = adapt_dota_events(src)
        elif ds == "dad":
            ev_df = adapt_dad_events(src)
        else:
            ev_df = adapt_ccd_events(src)
        if max_items is not None and max_items > 0:
            ev_df = ev_df.head(int(max_items)).copy()
        ev_path = ds_out / "dashcam_events.parquet"
        ev_df.to_parquet(ev_path, index=False)
        provenance.update({
            "modality": "dashcam_anomaly_events",
            "dashcam_events_parquet": str(ev_path),
            "clip_count": len(ev_df),
            "positive_clip_count": int((ev_df["anomaly_start_frame"] >= 0).sum()) if not ev_df.empty else 0,
            "splits": {
                sp: ev_df.loc[ev_df["split"] == sp, "clip_id"].astype(str).tolist()
                for sp in ("train", "val", "test")
            },
            "sha256": {"dashcam_events.parquet": _sha256_file(ev_path)},
        })
    else:
        # Trajectory datasets (10 Hz TRAJ_COLUMNS + feature parquets)
        items: list[tuple[str, str, pd.DataFrame]] = []
        if ds == "av2":
            files = sorted(list(src.rglob("*.parquet")) + list(src.rglob("*.csv")))
            if max_items:
                files = files[: int(max_items)]
            for fp in files:
                if fp.name.lower() in ("provenance.json",):
                    continue
                traj, sid = adapt_av2_scenario(fp)
                items.append((sid, location_of_corpus_scene(sid), traj))
        elif ds == "waymo":
            files = sorted(list(src.rglob("*.parquet")) + list(src.rglob("*.csv")))
            if max_items:
                files = files[: int(max_items)]
            for fp in files:
                traj, sid = adapt_waymo_motion(fp)
                items.append((sid, location_of_corpus_scene(sid), traj))
        elif ds == "nuscenes":
            files = sorted(list(src.rglob("*.parquet")) + list(src.rglob("*.csv")))
            if max_items:
                files = files[: int(max_items)]
            for fp in files:
                traj, sid = adapt_nuscenes_trajectories(fp)
                items.append((sid, location_of_corpus_scene(sid), traj))
        elif ds in ("ind", "highd", "round", "exid"):
            files = sorted(src.rglob("*tracks*.csv")) or sorted(src.rglob("*.csv"))
            files = [f for f in files if "meta" not in f.name.lower()]
            if max_items:
                files = files[: int(max_items)]
            for fp in files:
                traj, sid, loc_id = adapt_levelxdata_file(fp, dataset_name=ds)
                items.append((sid, f"{ds}:{loc_id}", traj))
        elif ds == "interaction":
            files = sorted(src.rglob("*.csv"))
            if max_items:
                files = files[: int(max_items)]
            for fp in files:
                raw = _read_tabular_streaming(fp)
                stem = fp.stem
                sid = stem if stem.lower().startswith("interaction_") else f"interaction_{stem}"
                traj = adapt_roco(raw, scene_id=sid, source_fps=10.0, target_fps=10.0)
                items.append((sid, location_of_corpus_scene(sid), traj))
        elif ds == "ngsim_full":
            files = sorted(list(src.rglob("*.parquet")) + list(src.rglob("*.csv")))
            if max_items:
                files = files[: int(max_items)]
            for fp in files:
                raw = _read_tabular_streaming(fp)
                if "scene_id" in raw.columns and set(TRAJ_COLUMNS) <= set(raw.columns):
                    for sid, grp in raw.groupby("scene_id"):
                        items.append((str(sid), location_of_corpus_scene(str(sid)), validate_trajectories(grp[TRAJ_COLUMNS])))
                else:
                    loc = str(raw["location"].iloc[0]).lower() if "location" in raw.columns else fp.stem.lower()
                    for sid, seg_df in _split_ngsim_segments(raw, location=loc, max_rows_per_segment=50_000):
                        traj = adapt_ngsim(seg_df, scene_id=sid)
                        items.append((sid, f"ngsim:{loc}", traj))
        elif ds == "zenodo_full":
            files = sorted(list(src.rglob("*.csv")) + list(src.rglob("*.zip")))
            if max_items:
                files = files[: int(max_items)]
            for fp in files:
                if fp.suffix.lower() == ".zip":
                    with zipfile.ZipFile(fp, "r") as zf:
                        for member in sorted(m for m in zf.namelist() if m.lower().endswith(".csv") and not m.startswith("__MACOSX")):
                            raw = pd.read_csv(zf.open(member))
                            stem = Path(member).stem
                            sid = stem if stem.lower().startswith("songdo_") else f"songdo_{stem}"
                            traj = adapt_songdo(raw, scene_id=sid)
                            items.append((sid, location_of_corpus_scene(sid), traj))
                else:
                    raw = _read_tabular_streaming(fp)
                    stem = fp.stem
                    sid = stem if stem.lower().startswith("songdo_") else f"songdo_{stem}"
                    traj = adapt_songdo(raw, scene_id=sid)
                    items.append((sid, location_of_corpus_scene(sid), traj))

        traj_summary = _ingest_trajectory_scenes(
            items,
            out_dir=ds_out,
            build_features=build_features,
            max_workers=max_workers,
        )
        provenance.update({
            "modality": "trajectory_10hz",
            "scenes": traj_summary["accepted_scenes"],
            "rejected_scenes": traj_summary["rejected_scenes"],
            "location_map": traj_summary["location_map"],
            "splits": traj_summary["splits"],
            "sha256": traj_summary["sha256"],
            "trajectory_quality_audit": traj_summary["qa"],
        })

    prov_path = ds_out / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def build_corpus_manifest(
    corpus_root: str | Path,
    *,
    profile: str = "tier_200gb",
    out_path: str | Path | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Scan curated datasets under `corpus_root` and assemble a leakage-free `corpus_manifest.json`."""
    root = Path(corpus_root)
    root.mkdir(parents=True, exist_ok=True)

    dataset_records: dict[str, dict[str, Any]] = {}
    all_traj_train: list[str] = []
    all_traj_val: list[str] = []
    all_traj_test: list[str] = []
    traj_feature_dirs: list[str] = []
    detector_yamls: dict[str, str] = {}
    dashcam_event_frames: list[pd.DataFrame] = []

    any_non_commercial = False

    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        prov_file = sub / "provenance.json"
        if not prov_file.is_file():
            continue
        try:
            prov = json.loads(prov_file.read_text(encoding="utf-8"))
        except ValueError:
            continue
        ds_name = str(prov.get("dataset") or sub.name)
        scope = str(prov.get("usage_scope") or "non_commercial_research")
        if scope != "agpl_commercial_clean" or not bool(prov.get("commercial_use_allowed", False)):
            any_non_commercial = True
        dataset_records[ds_name] = prov

        if prov.get("data_yaml"):
            detector_yamls[ds_name] = str(prov["data_yaml"])

        ev_pq = prov.get("dashcam_events_parquet")
        if ev_pq and Path(ev_pq).is_file():
            df_ev = pd.read_parquet(ev_pq)
            if not df_ev.empty:
                dashcam_event_frames.append(df_ev)

        if prov.get("modality") == "trajectory_10hz":
            traj_feature_dirs.append(str(sub.resolve()))
            sp = prov.get("splits") or {}
            all_traj_train.extend(sp.get("train") or [])
            all_traj_val.extend(sp.get("val") or [])
            all_traj_test.extend(sp.get("test") or [])

    all_traj_train = list(dict.fromkeys(all_traj_train))
    all_traj_val = list(dict.fromkeys(all_traj_val))
    all_traj_test = list(dict.fromkeys(all_traj_test))
    split_validation = validate_scene_splits(all_traj_train, all_traj_val, all_traj_test)

    unified_events_path: str | None = None
    dashcam_clip_count = 0
    if dashcam_event_frames:
        merged_events = pd.concat(dashcam_event_frames, ignore_index=True)
        merged_events = assign_dashcam_disjoint_splits(merged_events)
        unified_pq = root / "dashcam_events.parquet"
        merged_events.to_parquet(unified_pq, index=False)
        unified_events_path = str(unified_pq.resolve())
        dashcam_clip_count = len(merged_events)

    usage_scope = "non_commercial_research" if any_non_commercial else "agpl_commercial_clean"
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "license": "AGPL-3.0",
        "profile": str(profile),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "corpus_root": str(root.resolve()),
        "usage_scope": usage_scope,
        "commercial_use_allowed": not any_non_commercial,
        "datasets": dataset_records,
        "detector_data_yamls": detector_yamls,
        "trajectory_feature_dirs": traj_feature_dirs,
        "dashcam_events_parquet": unified_events_path,
        "dashcam_clip_count": dashcam_clip_count,
        "splits": {
            "train": all_traj_train,
            "val": all_traj_val,
            "test": all_traj_test,
        },
        "split_validation": split_validation,
    }

    if persist:
        target = Path(out_path) if out_path is not None else (root / "corpus_manifest.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


__all__ = [
    "BDD100K_CLASS_MAP",
    "CANONICAL_CLASSES",
    "DASHCAM_EVENT_COLUMNS",
    "SUPPORTED_DATASETS",
    "adapt_av2_scenario",
    "adapt_bdd100k_detection",
    "adapt_ccd_events",
    "adapt_dad_events",
    "adapt_dota_events",
    "adapt_generic_yolo_or_coco_detection",
    "adapt_levelxdata_file",
    "adapt_nuscenes_trajectories",
    "adapt_waymo_motion",
    "assign_corpus_disjoint_splits",
    "assign_dashcam_disjoint_splits",
    "audit_trajectory_quality",
    "build_corpus_manifest",
    "build_scene_features",
    "get_dataset_policy",
    "ingest_dataset",
    "load_corpus_profiles",
    "location_of_corpus_scene",
    "verify_file_checksums",
]
