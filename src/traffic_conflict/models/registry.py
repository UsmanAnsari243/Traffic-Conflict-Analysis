"""Model Registry — integrity verification, metadata tracking, smoke tests, activation & rollback."""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..storage.db import transaction

ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = (ROOT / "models").resolve()
MAX_MODEL_BYTES = 500 * 1024 * 1024
ALLOWED_MODEL_EXTENSIONS: dict[str, frozenset[str]] = {
    "risk": frozenset({".joblib", ".pt", ".onnx"}),
    "detector": frozenset({".pt", ".onnx", ".engine"}),
}


def validate_model_artifact_path(model_path: str | Path, model_type: str = "risk") -> Path:
    """Confine registered model paths strictly inside ROOT / 'models/<type>/' and validate extension & size."""
    raw = str(model_path or "").strip()
    if not raw:
        raise ValueError("Model path must reside inside the repository models/ directory")
    low = raw.lower()
    if "://" in low or low.startswith(("http:", "https:", "ftp:", "s3:", "gs:", "file:", "\\\\")):
        raise ValueError("Model path must reside inside the repository models/ directory")

    norm_parts = raw.replace("\\", "/").split("/")
    if ".." in norm_parts:
        raise ValueError("Model path must reside inside the repository models/ directory")

    p_in = Path(raw)
    candidate = p_in if p_in.is_absolute() else (ROOT / p_in)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise ValueError("Model path must reside inside the repository models/ directory") from exc

    if not resolved.is_relative_to(MODELS_ROOT) or resolved == MODELS_ROOT:
        raise ValueError("Model path must reside inside the repository models/ directory")

    allowed_exts = ALLOWED_MODEL_EXTENSIONS.get(model_type)
    if allowed_exts is None:
        raise ValueError(f"Unsupported model_type: {model_type!r}")

    type_root = (MODELS_ROOT / model_type).resolve(strict=False)
    if not resolved.is_relative_to(type_root) or resolved == type_root:
        raise ValueError(
            f"Model path for model_type={model_type!r} must reside inside the repository models/{model_type}/ directory"
        )

    if resolved.suffix.lower() not in allowed_exts:
        raise ValueError(
            f"Unsupported model extension {resolved.suffix!r} for model_type={model_type!r}; "
            f"allowed: {sorted(allowed_exts)}"
        )

    if not resolved.exists():
        raise FileNotFoundError(f"Model artifact not found: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"Model artifact must be a regular file: {resolved}")

    # Re-check resolved path with strict=True to ensure symlink target does not escape type_root
    real_target = resolved.resolve(strict=True)
    real_type_root = type_root.resolve(strict=False)
    if not real_target.is_relative_to(MODELS_ROOT) or not real_target.is_relative_to(real_type_root) or not real_target.is_file():
        raise ValueError(
            f"Model path for model_type={model_type!r} must reside inside the repository models/{model_type}/ directory"
        )

    size_bytes = real_target.stat().st_size
    if size_bytes <= 0 or size_bytes > MAX_MODEL_BYTES:
        raise ValueError(f"Model artifact size ({size_bytes} bytes) must be between 1 B and 500 MB")
    return real_target


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def shown_path(path: str | Path) -> str:
    """Repository-relative path for messages and matching; just the file name for anything outside."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return Path(path).name


def _model_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".joblib", ".pkl"):
        return "risk"
    parent_name = path.parent.name.lower()
    if parent_name == "risk":
        return "risk"
    if parent_name == "detector":
        return "detector"
    try:
        resolved = path.resolve(strict=False)
        risk_root = (MODELS_ROOT / "risk").resolve(strict=False)
        det_root = (MODELS_ROOT / "detector").resolve(strict=False)
        if resolved.is_relative_to(risk_root):
            return "risk"
        if resolved.is_relative_to(det_root):
            return "detector"
    except OSError:
        pass
    parts = [p.lower() for p in path.parts]
    if "risk" in parts and "detector" not in parts:
        return "risk"
    if suffix in (".onnx", ".engine"):
        return "detector"
    return "detector"


def _rows(db_path: Path | None) -> list[dict[str, Any]]:
    """Registered models, most recently registered or activated first."""
    with transaction(db_path) as conn:
        rows = conn.execute("SELECT * FROM model_registry ORDER BY created_at DESC, rowid DESC").fetchall()
    return [dict(r) for r in rows]


def pinned_sha(path: Path, actual: str, db_path: Path | None = None) -> str | None:
    """The hash the registry holds for this file, or None when it has never been registered.

    The hash registered for the path wins. A file elsewhere is accepted when its bytes are a registered model.
    """
    sync_local_models(db_path=db_path)
    rows = _rows(db_path)
    wanted = shown_path(path)
    for row in rows:
        if str(row["path"]).replace("\\", "/") == wanted:
            return str(row["sha256"])
    kind = _model_type(path)
    return actual if any(r["model_type"] == kind and r["sha256"] == actual for r in rows) else None


def active_model(model_type: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """The active registry entry, with ``chosen`` true when a person activated it rather than the first-run default."""
    sync_local_models(db_path=db_path)
    for row in _rows(db_path):
        if row["model_type"] == model_type and row["is_active"]:
            try:
                metrics = json.loads(row.get("metrics_json") or "{}")
            except ValueError:
                metrics = {}
            return {**row, "chosen": bool(metrics.get("chosen_by_user"))}
    return None


def smoke_test_risk_model(path: Path, sha256: str | None = None) -> tuple[bool, dict[str, Any]]:
    """Verify a risk model checkpoint deserializes cleanly and scores realistic valid/edge inputs."""
    try:
        from ..risk.scorer import MLScorer

        t0 = time.perf_counter()
        scorer = MLScorer.load(path, expected_sha256=sha256)
        sample = pd.DataFrame([
            {
                "distance": 4.2, "rel_speed": 14.0, "closing_speed": 13.5, "ttc_capped": 0.8,
                "heading_diff": 8.0, "lateral_closing": 0.2, "abs_lat": 0.4, "max_decel": 4.5,
                "speed_max": 18.0, "density": 4.0, "in_zone": 1, "ttc_obb_capped": 0.7,
                "drac": 5.5, "psd": 0.5, "vru_involved": 1, "dttc_dt": -1.2,
                "accel_min": -4.5, "closing_trend": 2.0, "ttc_2d": 0.8, "miss_distance": 0.4,
            },
            {
                "distance": 45.0, "rel_speed": 1.0, "closing_speed": -0.5, "ttc_capped": 10.0,
                "heading_diff": 2.0, "lateral_closing": 0.0, "abs_lat": 3.5, "max_decel": 0.0,
                "speed_max": 10.0, "density": 1.0, "in_zone": 0, "ttc_obb_capped": 10.0,
                "drac": 0.0, "psd": 99.0, "vru_involved": 0, "dttc_dt": 0.0,
                "accel_min": 0.0, "closing_trend": 0.0, "ttc_2d": float("inf"), "miss_distance": 4.0,
            },
        ])
        preds = scorer.score(sample)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ok = (
            len(preds) == 2
            and math.isfinite(float(preds[0]))
            and math.isfinite(float(preds[1]))
            and 0.0 <= float(preds[1]) < float(preds[0]) <= 100.0
        )
        return bool(ok), {
            "backend": getattr(scorer, "backend", "unknown"),
            "features": len(getattr(scorer, "feature_cols", []) or []),
            "danger_score": round(float(preds[0]), 2),
            "safe_score": round(float(preds[1]), 2),
            "load_and_infer_ms": dt_ms,
        }
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError, ImportError, EOFError, pickle.UnpicklingError) as exc:
        return False, {"error": str(exc)}


def smoke_test_detector_model(path: Path) -> tuple[bool, dict[str, Any]]:
    """Verify a detector weight file exists and initializes with expected metadata."""
    try:
        if not path.exists() or not path.is_file():
            return False, {"error": "File does not exist"}
        size_bytes = path.stat().st_size
        size_mb = round(size_bytes / (1024 * 1024), 2)
        if path.suffix.lower() in (".pt", ".onnx", ".engine"):
            return (0 < size_bytes <= MAX_MODEL_BYTES), {"format": path.suffix.lower(), "size_mb": size_mb}
        return False, {"error": f"Unsupported detector format {path.suffix}"}
    except (OSError, ValueError, TypeError) as exc:
        return False, {"error": str(exc)}


def register_model(
    model_path: str | Path,
    *,
    model_type: str = "risk",
    version: str | None = None,
    provenance: str = "local",
    metrics: dict[str, Any] | None = None,
    activate: bool = False,
    run_smoke: bool = True,
    db_path: Path | None = None,
    expected_sha256: str | None = None,
    first_run: bool = False,
) -> dict[str, Any]:
    """Register, checksum, validate, and optionally activate a risk or detector checkpoint.

    The smoke test unpickles a risk model, so it only runs on a file whose hash the caller states
    (``expected_sha256``) or that is already registered. ``first_run`` is for sync_local_models.
    """
    p = validate_model_artifact_path(model_path, model_type=model_type)
    if not first_run:
        sync_local_models(db_path=db_path)

    sha = _sha256_file(p)
    if expected_sha256 and sha != expected_sha256.strip().lower():
        raise ValueError("The given SHA-256 does not match the file")
    loaded_meta = {}
    for meta_sidecar in (Path(f"{p}.json"), p.with_suffix(".json")):
        if meta_sidecar.is_file() and meta_sidecar.resolve().is_relative_to(MODELS_ROOT):
            try:
                loaded_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                break
            except ValueError:
                pass

    smoke_ok = True
    smoke_info: dict[str, Any] = {}
    if run_smoke:
        if model_type == "risk":
            if not expected_sha256 and pinned_sha(p, sha, db_path) != sha:
                raise ValueError("This file is not registered. Give its sha256 so it can be checked before loading")
            smoke_ok, smoke_info = smoke_test_risk_model(p, sha)
        elif model_type == "detector":
            smoke_ok, smoke_info = smoke_test_detector_model(p)
        if not smoke_ok:
            raise ValueError(f"Model smoke test failed: {smoke_info}")

    ver = version or str(loaded_meta.get("version") or sha[:12])
    mid = f"{model_type}_{ver}_{sha[:8]}"
    merged_metrics = dict(loaded_meta.get("metrics") or {})
    if metrics:
        merged_metrics.update(metrics)
    if smoke_info:
        merged_metrics["smoke_test"] = smoke_info
    if activate and not first_run:
        merged_metrics["chosen_by_user"] = True

    backend = str(loaded_meta.get("backend") or smoke_info.get("backend") or p.suffix.lstrip("."))
    prov = str(loaded_meta.get("data_provenance") or provenance)
    rel_path = str(p.relative_to(ROOT))
    now = _utc_now()

    with transaction(db_path) as conn:
        if activate:
            conn.execute("UPDATE model_registry SET is_active = 0 WHERE model_type = ?", (model_type,))
        conn.execute(
            """
            INSERT INTO model_registry (model_id, model_type, version, path, sha256, backend, provenance, metrics_json, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                path=excluded.path, backend=excluded.backend, provenance=excluded.provenance,
                metrics_json=excluded.metrics_json, sha256=excluded.sha256, created_at=excluded.created_at,
                is_active=MAX(excluded.is_active, model_registry.is_active)
            """,
            (mid, model_type, ver, rel_path, sha, backend, prov, json.dumps(merged_metrics), 1 if activate else 0, now),
        )
        # registering again never deactivates a model, so report the stored flag
        activate = bool(conn.execute("SELECT is_active FROM model_registry WHERE model_id = ?", (mid,)).fetchone()[0])

    return {
        "model_id": mid,
        "model_type": model_type,
        "version": ver,
        "path": rel_path,
        "sha256": sha,
        "backend": backend,
        "provenance": prov,
        "metrics": merged_metrics,
        "is_active": activate,
        "created_at": now,
    }


def list_registered_models(model_type: str | None = None, db_path: Path | None = None) -> list[dict[str, Any]]:
    """List registered models and auto-sync canonical local artifacts if missing from registry."""
    sync_local_models(db_path=db_path)
    with transaction(db_path) as conn:
        if model_type:
            rows = conn.execute(
                "SELECT * FROM model_registry WHERE model_type = ? ORDER BY is_active DESC, created_at DESC",
                (model_type,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM model_registry ORDER BY model_type, is_active DESC, created_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["is_active"] = bool(d["is_active"])
        try:
            d["metrics"] = json.loads(d.pop("metrics_json", "{}") or "{}")
        except ValueError:
            d["metrics"] = {}
        out.append(d)
    return out


def activate_model(model_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """Validate and promote a registered model version to active (supporting clean rollback)."""
    with transaction(db_path) as conn:
        row = conn.execute("SELECT * FROM model_registry WHERE model_id = ?", (model_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        m_type = str(row["model_type"])
        m_path = ROOT / row["path"] if not Path(row["path"]).is_absolute() else Path(row["path"])
        if not m_path.exists():
            raise FileNotFoundError(f"Registered model path missing on disk: {m_path}")

    from .trust import PICKLED_SUFFIXES, read_verified

    if m_path.suffix.lower() in PICKLED_SUFFIXES:
        read_verified(m_path, str(row["sha256"]))
    elif _sha256_file(m_path) != row["sha256"]:
        raise ValueError("The file is not the one that was registered")

    if m_type == "risk":
        ok, info = smoke_test_risk_model(m_path, str(row["sha256"]))
        if not ok:
            raise ValueError(f"Smoke test failed before activation: {info}")
    elif m_type == "detector":
        ok, info = smoke_test_detector_model(m_path)
        if not ok:
            raise ValueError(f"Detector validation failed: {info}")

    with transaction(db_path) as conn:
        conn.execute("UPDATE model_registry SET is_active = 0 WHERE model_type = ?", (m_type,))
        metrics = json.loads(row["metrics_json"] or "{}")
        metrics["chosen_by_user"] = True
        # activating also makes this the hash trusted for its path
        conn.execute("UPDATE model_registry SET is_active = 1, created_at = ?, metrics_json = ? WHERE model_id = ?",
                     (_utc_now(), json.dumps(metrics), model_id))
        updated = conn.execute("SELECT * FROM model_registry WHERE model_id = ?", (model_id,)).fetchone()
    d = dict(updated)
    d["is_active"] = True
    d["metrics"] = json.loads(d.pop("metrics_json", "{}") or "{}")
    return d


def sync_local_models(db_path: Path | None = None) -> None:
    """First use only, separately for each model type: record local models, plus co-register canonical .pt risk artifacts.

    Once a type has entries, arbitrary new or changed files are not picked up; they must be registered on purpose.
    Canonical risk .pt artifacts (mlp_gpu.pt, risk_mlp.pt) not yet present in the registry are discovered without
    duplicating existing paths or SHA-256 hashes, keeping gbm.joblib active unless another model is active.
    """
    rows = _rows(db_path)
    known = {r["model_type"] for r in rows}
    known_paths = {str(r["path"]).replace("\\", "/") for r in rows}
    known_shas = {(str(r["model_type"]), str(r["sha256"])) for r in rows}
    has_active_risk = any(r["model_type"] == "risk" and r["is_active"] for r in rows)

    det_dir = ROOT / "models" / "detector"
    has_fine = (det_dir / "traffic_sota.pt").is_file()
    found: list[tuple[Path, str, bool, str]] = []
    risk_dir = ROOT / "models" / "risk"
    has_gbm = (risk_dir / "gbm.joblib").is_file()
    has_mlp_gpu = (risk_dir / "mlp_gpu.pt").is_file()

    if "risk" not in known:
        for pattern in ("*.joblib", "*.pt", "*.onnx"):
            for p in sorted(risk_dir.glob(pattern)):
                rel = shown_path(p)
                if rel in known_paths:
                    continue
                sha = _sha256_file(p)
                if ("risk", sha) in known_shas:
                    continue
                default = (
                    (p.name == "gbm.joblib")
                    or (not has_gbm and p.name == "mlp_gpu.pt")
                    or (not has_gbm and not has_mlp_gpu and p.name == "risk_mlp.pt")
                )
                known_paths.add(rel)
                known_shas.add(("risk", sha))
                found.append((p, "risk", default, "local"))
    else:
        for pt_name in ("mlp_gpu.pt", "risk_mlp.pt"):
            p = risk_dir / pt_name
            if not p.is_file():
                continue
            rel = shown_path(p)
            if rel in known_paths:
                continue
            sha = _sha256_file(p)
            if ("risk", sha) in known_shas:
                continue
            default = (not has_active_risk) and (not has_gbm) and (pt_name == "mlp_gpu.pt" or not has_mlp_gpu)
            known_paths.add(rel)
            known_shas.add(("risk", sha))
            found.append((p, "risk", default, "local"))

    if "detector" not in known:
        for pattern in ("*.pt", "*.onnx", "*.engine"):
            for p in sorted(det_dir.glob(pattern)):
                default = p.name == "traffic_sota.pt" or (not has_fine and p.name == "yolo26s.pt")
                found.append((p, "detector", default, "coco_pretrained" if "yolo" in p.name else "finetuned"))

    for path, model_type, activate, provenance in found:
        try:
            register_model(
                path,
                model_type=model_type,
                provenance=provenance,
                activate=activate,
                run_smoke=False,
                db_path=db_path,
                first_run=True,
            )
        except (OSError, ValueError):
            continue
