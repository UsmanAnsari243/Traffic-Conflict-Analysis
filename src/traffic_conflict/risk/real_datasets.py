"""Open-access real-world traffic trajectory ingestion & QA gating (NGSIM, Zenodo Songdo).

Strictly targets public, non-gated open endpoints:
  - US DOT / FHWA NGSIM Socrata API (``8ect-6jqj``)
  - Zenodo open-access record ``10.5281/zenodo.13828383`` (Songdo Traffic CC-BY-4.0)

Never automates or bypasses gated portals (inD, highD, rounD, exiD, INTERACTION).
Every ingested trajectory scene passes through :func:`audit_trajectory_quality` (DEAD-4)
before being written to ``data/real/<source>/`` with SHA-256 provenance metadata.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import ssl
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..trajectory.benchmark_adapter import adapt_ngsim, adapt_roco, adapt_songdo
from ..utils.config import ROOT
from .annotations import audit_trajectory_quality
from .dataset import build_scene_features

NGSIM_SOCRATA_URL = "https://data.transportation.gov/resource/8ect-6jqj.json"
NGSIM_LOCATIONS: tuple[str, ...] = ("us-101", "i-80", "lankershim", "peachtree")

ZENODO_RECORD_ID = "13828383"
ZENODO_RECORD_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

_USER_AGENT = "TrafficConflictAnalysis/1.0 (+https://zenodo.org)"
_NON_TRAJ_ZENODO_FILES = frozenset({
    "sample_videos.zip",
    "orthophotos.zip",
    "master_frames.zip",
    "segmentations.zip",
    "v2_to_v3.zip",
    "cuts.csv",
    "readme.md",
    "usage_notes.md",
    "license.txt",
})
_SONGDO_NAME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_([A-Za-z0-9]+)(?:_([A-Za-z0-9]+))?")


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except (ImportError, OSError, ssl.SSLError):
        return ssl.create_default_context()


def _default_http_get(url: str, *, timeout: int = 45) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/json, */*;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        return resp.read()


def _default_download_file(url: str, dest: Path, *, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    tmp = dest.with_name(f".{dest.name}.tmp")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp, tmp.open("wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_ngsim_segments(
    df: pd.DataFrame,
    *,
    location: str,
    max_rows_per_segment: int = 12_000,
    gap_threshold_s: float = 5.0,
) -> list[tuple[str, pd.DataFrame]]:
    """Split a location's NGSIM dataframe into contiguous time-bounded segments."""
    if df.empty:
        return []
    work = df.copy()
    if "global_time" in work.columns:
        gt = pd.to_numeric(work["global_time"], errors="coerce")
        work["_t_sort"] = gt / 1000.0
    elif "Global_Time" in work.columns:
        gt = pd.to_numeric(work["Global_Time"], errors="coerce")
        work["_t_sort"] = gt / 1000.0
    elif "frame_id" in work.columns:
        work["_t_sort"] = pd.to_numeric(work["frame_id"], errors="coerce") / 10.0
    else:
        work["_t_sort"] = np.arange(len(work), dtype=float) * 0.1

    work = work.dropna(subset=["_t_sort"]).sort_values("_t_sort", kind="mergesort").reset_index(drop=True)
    if work.empty:
        return []

    dt = work["_t_sort"].diff().fillna(0.0)
    gap_groups = (dt > gap_threshold_s).cumsum()

    segments: list[tuple[str, pd.DataFrame]] = []
    seg_idx = 0
    for _, grp in work.groupby(gap_groups, sort=True):
        if len(grp) <= max_rows_per_segment:
            seg_df = grp.drop(columns=["_t_sort"]).reset_index(drop=True)
            segments.append((f"ngsim_{location}_seg{seg_idx}", seg_df))
            seg_idx += 1
        else:
            # Split along unique timestamps so all concurrent vehicles stay in the same segment
            t_vals = grp["_t_sort"].to_numpy()
            start = 0
            n = len(grp)
            while start < n:
                end = min(n, start + max_rows_per_segment)
                if end < n:
                    boundary_t = t_vals[end - 1]
                    while end < n and t_vals[end] == boundary_t:
                        end += 1
                seg_df = grp.iloc[start:end].drop(columns=["_t_sort"]).reset_index(drop=True)
                segments.append((f"ngsim_{location}_seg{seg_idx}", seg_df))
                seg_idx += 1
                start = end
    return segments


def _clean_real_world_kinematics(traj: pd.DataFrame) -> pd.DataFrame:
    """Suppress 10 Hz quantization/edge jitter via quadratic Savitzky-Golay and drop glitched camera-handoff tracks."""
    if traj is None or traj.empty:
        return traj
    if "track_id" not in traj.columns:
        return traj.iloc[0:0].copy()
    cleaned_parts: list[pd.DataFrame] = []
    step_s = 0.1
    kin_cols = [c for c in ("x", "y", "t", "vx", "vy", "speed", "accel") if c in traj.columns]
    for _, grp in traj.groupby("track_id", sort=True):
        g = grp.sort_values("frame").copy() if "frame" in grp.columns else grp.copy()
        if any(
            not np.all(np.isfinite(pd.to_numeric(g[c], errors="coerce").to_numpy(dtype=float)))
            for c in kin_cols
        ):
            continue
        n = len(g)
        if n >= 5 and {"x", "y"} <= set(g.columns):
            win = min(11, n if n % 2 == 1 else n - 1)
            if win >= 5:
                x_raw = pd.to_numeric(g["x"], errors="coerce").to_numpy(dtype=float)
                y_raw = pd.to_numeric(g["y"], errors="coerce").to_numpy(dtype=float)
                if not (np.all(np.isfinite(x_raw)) and np.all(np.isfinite(y_raw))):
                    continue
                x = savgol_filter(x_raw, win, 2)
                y = savgol_filter(y_raw, win, 2)
                vx = np.gradient(x, step_s)
                vy = np.gradient(y, step_s)
                speed = np.hypot(vx, vy)
                accel = np.gradient(speed, step_s)
                heading = np.arctan2(vy, vx)
                g["x"] = np.round(x, 3)
                g["y"] = np.round(y, 3)
                g["vx"] = np.round(vx, 3)
                g["vy"] = np.round(vy, 3)
                g["speed"] = np.round(speed, 3)
                g["accel"] = np.round(accel, 3)
                g["heading"] = np.round(heading, 4)
        spd_arr = pd.to_numeric(g["speed"], errors="coerce").to_numpy(dtype=float)
        acc_arr = pd.to_numeric(g["accel"], errors="coerce").to_numpy(dtype=float)
        if (
            not np.all(np.isfinite(spd_arr))
            or not np.all(np.isfinite(acc_arr))
            or np.any(spd_arr > 55.0)
            or np.any(spd_arr < -0.1)
            or np.any(np.abs(acc_arr) > 18.0)
        ):
            continue
        cleaned_parts.append(g)
    if not cleaned_parts:
        return traj.iloc[0:0].copy()
    return pd.concat(cleaned_parts, ignore_index=True)


def _qa_and_persist_scene(
    traj: pd.DataFrame,
    *,
    scene_id: str,
    out_dir: Path,
    min_tracks_per_scene: int,
    build_features: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run DEAD-4 trajectory QA gate and persist trajectory + feature parquets when valid."""
    traj = _clean_real_world_kinematics(traj)
    audit = audit_trajectory_quality(traj)
    n_tracks = int(traj["track_id"].nunique()) if (not traj.empty and "track_id" in traj.columns) else 0
    if traj.empty or audit["valid"] is not True or n_tracks < min_tracks_per_scene:
        reason = (
            "empty_adapted_trajectory"
            if traj.empty
            else (
                f"insufficient_tracks:{n_tracks}<{min_tracks_per_scene}"
                if n_tracks < min_tracks_per_scene
                else f"audit_failed:{','.join(audit.get('issues') or [])}"
            )
        )
        return {
            "accepted": False,
            "scene_id": scene_id,
            "reason": reason,
            "audit": audit,
            "files": {},
        }, []

    traj_dir = out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_path = traj_dir / f"{scene_id}.parquet"
    traj.to_parquet(traj_path, index=False)

    files_written: dict[str, str] = {
        traj_path.relative_to(out_dir).as_posix(): _sha256_file(traj_path),
    }
    feature_rows = 0
    positive_rows = 0

    if build_features:
        feats = build_scene_features(traj)
        if not feats.empty:
            feats["label_ssm"] = feats["label"]
            feat_path = out_dir / f"{scene_id}.parquet"
            feats.to_parquet(feat_path, index=False)
            files_written[feat_path.relative_to(out_dir).as_posix()] = _sha256_file(feat_path)
            feature_rows = len(feats)
            positive_rows = int(feats["label"].sum())

    return {
        "accepted": True,
        "scene_id": scene_id,
        "audit": audit,
        "feature_rows": feature_rows,
        "positive_rows": positive_rows,
        "files": files_written,
    }, [audit]


def fetch_ngsim_trajectories(
    out_dir: Path | str | None = None,
    *,
    locations: tuple[str, ...] | list[str] = NGSIM_LOCATIONS,
    max_rows_per_location: int = 24_000,
    page_size: int = 10_000,
    min_tracks_per_scene: int = 2,
    build_features: bool = True,
    http_get: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Fetch open USDOT NGSIM trajectories across locations, QA-audit via DEAD-4, and persist parquets."""
    target_dir = Path(out_dir) if out_dir is not None else (ROOT / "data" / "real" / "ngsim")
    target_dir.mkdir(parents=True, exist_ok=True)
    getter = http_get or _default_http_get

    accepted_scenes: list[str] = []
    rejected_scenes: list[dict[str, Any]] = []
    location_map: dict[str, str] = {}
    sha_map: dict[str, str] = {}
    per_scene_audit: dict[str, dict[str, Any]] = {}
    total_traj_rows = 0
    total_feat_rows = 0

    for loc in locations:
        loc_norm = str(loc).strip().lower()
        rows: list[dict[str, Any]] = []
        offset = 0
        while len(rows) < max_rows_per_location:
            batch_limit = min(int(page_size), int(max_rows_per_location) - len(rows))
            params = urllib.parse.urlencode({
                "$where": f"location='{loc_norm}'",
                "$order": "global_time ASC,vehicle_id ASC",
                "$limit": batch_limit,
                "$offset": offset,
            })
            url = f"{NGSIM_SOCRATA_URL}?{params}"
            payload = json.loads(getter(url).decode("utf-8"))
            if not isinstance(payload, list) or not payload:
                break
            rows.extend(payload)
            if len(payload) < batch_limit:
                break
            offset += len(payload)

        if not rows:
            rejected_scenes.append({
                "scene_id": f"ngsim_{loc_norm}",
                "reason": "empty_api_response",
                "audit": audit_trajectory_quality(pd.DataFrame()),
            })
            continue

        raw_df = pd.DataFrame(rows)
        for scene_id, seg_df in _split_ngsim_segments(raw_df, location=loc_norm):
            traj = adapt_ngsim(seg_df, scene_id=scene_id, source_fps=10.0, target_fps=10.0)
            outcome, _ = _qa_and_persist_scene(
                traj,
                scene_id=scene_id,
                out_dir=target_dir,
                min_tracks_per_scene=min_tracks_per_scene,
                build_features=build_features,
            )
            per_scene_audit[scene_id] = outcome["audit"]
            if outcome["accepted"]:
                accepted_scenes.append(scene_id)
                location_map[scene_id] = loc_norm
                sha_map.update(outcome["files"])
                total_traj_rows += int(outcome["audit"]["rows"])
                total_feat_rows += int(outcome["feature_rows"])
            else:
                rejected_scenes.append({
                    "scene_id": scene_id,
                    "reason": outcome["reason"],
                    "audit": outcome["audit"],
                })

    audit_status = "evaluated" if accepted_scenes else "not_evaluated"
    provenance = {
        "source": "ngsim",
        "dataset_name": "US DOT FHWA Next Generation Simulation (NGSIM)",
        "url": NGSIM_SOCRATA_URL,
        "license": "Public Domain (US DOT / FHWA)",
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "locations": [str(loc).strip().lower() for loc in locations],
        "scenes": accepted_scenes,
        "rejected_scenes": rejected_scenes,
        "location_map": location_map,
        "sha256": sha_map,
        "trajectory_quality_audit": {
            "status": audit_status,
            "accepted_scene_count": len(accepted_scenes),
            "rejected_scene_count": len(rejected_scenes),
            "total_trajectory_rows": total_traj_rows,
            "total_feature_rows": total_feat_rows,
            "per_scene": per_scene_audit,
        },
    }
    prov_path = target_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def _extract_intersection_site(name: str) -> str:
    m = _SONGDO_NAME_RE.search(Path(name).stem)
    if m:
        return m.group(2).upper()
    stem = Path(name).stem.lower()
    parts = [p for p in stem.split("_") if p]
    return parts[1] if len(parts) >= 2 else (parts[0] if parts else "unknown")


def _select_zenodo_files(files: list[dict[str, Any]], max_files: int) -> list[dict[str, Any]]:
    """Pick compact trajectory archives spanning distinct intersection sites."""
    candidates: list[dict[str, Any]] = []
    for entry in files:
        key = str(entry.get("key") or "")
        low = key.lower()
        if not key or low in _NON_TRAJ_ZENODO_FILES:
            continue
        if not low.endswith((".zip", ".csv")):
            continue
        candidates.append(entry)

    # Sort smallest first so we sample diverse intersections without huge downloads
    candidates.sort(key=lambda e: (int(e.get("size") or 10**12), str(e.get("key") or "")))

    selected: list[dict[str, Any]] = []
    seen_sites: set[str] = set()
    for entry in candidates:
        site = _extract_intersection_site(str(entry.get("key") or ""))
        if site not in seen_sites:
            selected.append(entry)
            seen_sites.add(site)
            if len(selected) >= max_files:
                return selected

    for entry in candidates:
        if entry not in selected:
            selected.append(entry)
            if len(selected) >= max_files:
                break
    return selected


def _adapt_zenodo_frame(raw_df: pd.DataFrame, scene_id: str, is_songdo: bool) -> pd.DataFrame:
    df_in = raw_df
    if "Visibility" in df_in.columns:
        vis = pd.to_numeric(df_in["Visibility"], errors="coerce")
        if int((vis == 1).sum()) >= 10:
            df_in = df_in[vis == 1].copy()
    cols = set(df_in.columns)
    if is_songdo or {"Vehicle_ID", "Local_Time"} <= cols or {"Local_X", "Local_Y", "Vehicle_Class"} <= cols:
        return adapt_songdo(df_in, scene_id=scene_id, source_fps=29.97, target_fps=10.0)
    return adapt_roco(df_in, scene_id=scene_id, source_fps=10.0, target_fps=10.0)


def fetch_zenodo_traffic_sample(
    out_dir: Path | str | None = None,
    *,
    record_id: str = ZENODO_RECORD_ID,
    max_files: int = 4,
    max_csvs_per_zip: int = 2,
    max_rows_per_scene: int = 45_000,
    min_tracks_per_scene: int = 2,
    build_features: bool = True,
    http_get: Callable[[str], bytes] | None = None,
    download_file: Callable[[str, Path], Path] | None = None,
) -> dict[str, Any]:
    """Fetch open-access Zenodo trajectory sample (Songdo 10.5281/zenodo.13828383), QA-audit, and persist."""
    target_dir = Path(out_dir) if out_dir is not None else (ROOT / "data" / "real" / "zenodo")
    target_dir.mkdir(parents=True, exist_ok=True)
    getter = http_get or _default_http_get
    downloader = download_file or _default_download_file

    record_url = f"https://zenodo.org/api/records/{record_id}"
    record = json.loads(getter(record_url).decode("utf-8"))
    meta = record.get("metadata") or {}
    title = str(meta.get("title") or f"Zenodo Record {record_id}")
    lic_raw = meta.get("license")
    license_id = str(lic_raw.get("id") if isinstance(lic_raw, dict) else (lic_raw or "CC-BY-4.0"))
    doi = str(record.get("doi") or f"10.5281/zenodo.{record_id}")
    is_songdo = "songdo" in title.lower()

    selected_files = _select_zenodo_files(list(record.get("files") or []), max_files=max(1, int(max_files)))

    accepted_scenes: list[str] = []
    rejected_scenes: list[dict[str, Any]] = []
    location_map: dict[str, str] = {}
    sha_map: dict[str, str] = {}
    remote_checksums: dict[str, str] = {}
    per_scene_audit: dict[str, dict[str, Any]] = {}
    total_traj_rows = 0
    total_feat_rows = 0

    raw_dir = target_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for entry in selected_files:
        key = str(entry.get("key") or "")
        file_url = str((entry.get("links") or {}).get("self") or f"{record_url}/files/{key}/content")
        if entry.get("checksum"):
            remote_checksums[key] = str(entry["checksum"])

        local_archive = raw_dir / key
        expected_size = int(entry.get("size") or 0)
        if not (local_archive.is_file() and (expected_size == 0 or local_archive.stat().st_size == expected_size)):
            downloader(file_url, local_archive)

        prefix = "songdo" if is_songdo else "zenodo"
        if key.lower().endswith(".zip"):
            with zipfile.ZipFile(local_archive, "r") as zf:
                csv_members = sorted(
                    m for m in zf.namelist() if m.lower().endswith(".csv") and not m.startswith("__MACOSX")
                )
                for member in csv_members[: max(1, int(max_csvs_per_zip))]:
                    stem = Path(member).stem
                    scene_id = f"{prefix}_{stem}" if not stem.lower().startswith(f"{prefix}_") else stem
                    site = _extract_intersection_site(stem)
                    with zf.open(member) as f_csv:
                        raw_df = pd.read_csv(io.BytesIO(f_csv.read()), nrows=max_rows_per_scene)
                    traj = _adapt_zenodo_frame(raw_df, scene_id=scene_id, is_songdo=is_songdo)
                    outcome, _ = _qa_and_persist_scene(
                        traj,
                        scene_id=scene_id,
                        out_dir=target_dir,
                        min_tracks_per_scene=min_tracks_per_scene,
                        build_features=build_features,
                    )
                    per_scene_audit[scene_id] = outcome["audit"]
                    if outcome["accepted"]:
                        accepted_scenes.append(scene_id)
                        location_map[scene_id] = site
                        sha_map.update(outcome["files"])
                        total_traj_rows += int(outcome["audit"]["rows"])
                        total_feat_rows += int(outcome["feature_rows"])
                    else:
                        rejected_scenes.append({
                            "scene_id": scene_id,
                            "reason": outcome["reason"],
                            "audit": outcome["audit"],
                        })
        else:
            stem = local_archive.stem
            scene_id = f"{prefix}_{stem}" if not stem.lower().startswith(f"{prefix}_") else stem
            site = _extract_intersection_site(stem)
            raw_df = pd.read_csv(local_archive, nrows=max_rows_per_scene)
            traj = _adapt_zenodo_frame(raw_df, scene_id=scene_id, is_songdo=is_songdo)
            outcome, _ = _qa_and_persist_scene(
                traj,
                scene_id=scene_id,
                out_dir=target_dir,
                min_tracks_per_scene=min_tracks_per_scene,
                build_features=build_features,
            )
            per_scene_audit[scene_id] = outcome["audit"]
            if outcome["accepted"]:
                accepted_scenes.append(scene_id)
                location_map[scene_id] = site
                sha_map.update(outcome["files"])
                total_traj_rows += int(outcome["audit"]["rows"])
                total_feat_rows += int(outcome["feature_rows"])
            else:
                rejected_scenes.append({
                    "scene_id": scene_id,
                    "reason": outcome["reason"],
                    "audit": outcome["audit"],
                })

    audit_status = "evaluated" if accepted_scenes else "not_evaluated"
    provenance = {
        "source": "zenodo",
        "record_id": str(record_id),
        "doi": doi,
        "dataset_name": title,
        "url": record_url,
        "license": license_id,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "selected_archives": [str(e.get("key") or "") for e in selected_files],
        "remote_checksums": remote_checksums,
        "scenes": accepted_scenes,
        "rejected_scenes": rejected_scenes,
        "location_map": location_map,
        "sha256": sha_map,
        "trajectory_quality_audit": {
            "status": audit_status,
            "accepted_scene_count": len(accepted_scenes),
            "rejected_scene_count": len(rejected_scenes),
            "total_trajectory_rows": total_traj_rows,
            "total_feature_rows": total_feat_rows,
            "per_scene": per_scene_audit,
        },
    }
    prov_path = target_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance
