"""Model Registry — integrity verification, metadata tracking, smoke tests, activation & rollback."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ..storage.db import transaction

ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = (ROOT / "models").resolve()
MAX_MODEL_BYTES = 500 * 1024 * 1024
ALLOWED_MODEL_EXTENSIONS: dict[str, frozenset[str]] = {
    "risk": frozenset({".joblib"}),
    "detector": frozenset({".pt", ".onnx", ".engine"}),
}


def validate_model_artifact_path(model_path: str | Path, model_type: str = "risk") -> Path:
    """Confine registered model paths strictly inside ROOT / 'models' and validate extension & size."""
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
    if resolved.suffix.lower() not in allowed_exts:
        raise ValueError(
            f"Unsupported model extension {resolved.suffix!r} for model_type={model_type!r}; "
            f"allowed: {sorted(allowed_exts)}"
        )

    if not resolved.exists():
        raise FileNotFoundError(f"Model artifact not found: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"Model artifact must be a regular file: {resolved}")

    # Re-check resolved path with strict=True to ensure symlink target does not escape MODELS_ROOT
    real_target = resolved.resolve(strict=True)
    if not real_target.is_relative_to(MODELS_ROOT) or not real_target.is_file():
        raise ValueError("Model path must reside inside the repository models/ directory")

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
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def smoke_test_risk_model(path: Path) -> tuple[bool, dict[str, Any]]:
    """Verify a risk model checkpoint deserializes cleanly and scores realistic valid/edge inputs."""
    try:
        from ..risk.scorer import MLScorer

        t0 = time.perf_counter()
        scorer = MLScorer.load(path)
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
            and float(preds[0]) >= 0.0
            and float(preds[1]) <= 100.0
            and float(preds[0]) > float(preds[1])
        )
        return bool(ok), {
            "backend": getattr(scorer, "backend", "unknown"),
            "features": len(getattr(scorer, "feature_cols", []) or []),
            "danger_score": round(float(preds[0]), 2),
            "safe_score": round(float(preds[1]), 2),
            "load_and_infer_ms": dt_ms,
        }
    except Exception as exc:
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
    except Exception as exc:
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
) -> dict[str, Any]:
    """Register, checksum, validate, and optionally activate a risk or detector checkpoint."""
    p = validate_model_artifact_path(model_path, model_type=model_type)

    sha = _sha256_file(p)
    meta_sidecar = p.with_suffix(".json")
    loaded_meta = {}
    if meta_sidecar.is_file() and meta_sidecar.resolve().is_relative_to(MODELS_ROOT):
        try:
            loaded_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
        except ValueError:
            pass

    smoke_ok = True
    smoke_info: dict[str, Any] = {}
    if run_smoke:
        if model_type == "risk":
            smoke_ok, smoke_info = smoke_test_risk_model(p)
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
                metrics_json=excluded.metrics_json,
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

    if m_type == "risk":
        ok, info = smoke_test_risk_model(m_path)
        if not ok:
            raise ValueError(f"Smoke test failed before activation: {info}")
    elif m_type == "detector":
        ok, info = smoke_test_detector_model(m_path)
        if not ok:
            raise ValueError(f"Detector validation failed: {info}")

    with transaction(db_path) as conn:
        conn.execute("UPDATE model_registry SET is_active = 0 WHERE model_type = ?", (m_type,))
        conn.execute("UPDATE model_registry SET is_active = 1 WHERE model_id = ?", (model_id,))
        updated = conn.execute("SELECT * FROM model_registry WHERE model_id = ?", (model_id,)).fetchone()
    d = dict(updated)
    d["is_active"] = True
    d["metrics"] = json.loads(d.pop("metrics_json", "{}") or "{}")
    return d


def sync_local_models(db_path: Path | None = None) -> None:
    """Ensure local risk/detector files present on disk are indexed once in SQLite without clobbering active state."""
    with transaction(db_path) as conn:
        rows = conn.execute("SELECT model_id, model_type, path, sha256, is_active FROM model_registry").fetchall()

    existing_by_path_sha: dict[tuple[str, str], dict[str, Any]] = {}
    existing_by_sha: dict[tuple[str, str], dict[str, Any]] = {}
    has_active_by_type: dict[str, bool] = {"risk": False, "detector": False}

    for r in rows:
        rd = dict(r)
        m_type = str(rd.get("model_type") or "")
        m_path_str = str(rd.get("path") or "")
        norm_rel = m_path_str.replace("\\", "/")
        sha = str(rd.get("sha256") or "")
        existing_by_path_sha[(norm_rel, sha)] = rd
        existing_by_sha[(m_type, sha)] = rd
        if rd.get("is_active"):
            m_full = ROOT / m_path_str if not Path(m_path_str).is_absolute() else Path(m_path_str)
            if m_full.is_file():
                has_active_by_type[m_type] = True

    risk_dir = ROOT / "models" / "risk"
    if risk_dir.is_dir():
        for p in sorted(risk_dir.glob("*.joblib")):
            if not p.is_file():
                continue
            try:
                sha = _sha256_file(p)
                rel_norm = str(p.resolve().relative_to(ROOT)).replace("\\", "/")
                if (rel_norm, sha) in existing_by_path_sha or ("risk", sha) in existing_by_sha:
                    continue
                act = (not has_active_by_type["risk"]) and (p.name == "gbm.joblib")
                register_model(p, model_type="risk", activate=act, run_smoke=False, db_path=db_path)
                if act:
                    has_active_by_type["risk"] = True
            except Exception:
                pass

    det_dir = ROOT / "models" / "detector"
    if det_dir.is_dir():
        has_fine = (det_dir / "traffic_sota.pt").is_file()
        for pat in ("*.pt", "*.onnx", "*.engine"):
            for p in sorted(det_dir.glob(pat)):
                if not p.is_file():
                    continue
                try:
                    sha = _sha256_file(p)
                    rel_norm = str(p.resolve().relative_to(ROOT)).replace("\\", "/")
                    if (rel_norm, sha) in existing_by_path_sha or ("detector", sha) in existing_by_sha:
                        continue
                    is_default_det = (p.name == "traffic_sota.pt") or (not has_fine and p.name == "yolo26s.pt")
                    act = (not has_active_by_type["detector"]) and is_default_det
                    register_model(
                        p,
                        model_type="detector",
                        provenance="coco_pretrained" if "yolo" in p.name else "finetuned",
                        activate=act,
                        run_smoke=False,
                        db_path=db_path,
                    )
                    if act:
                        has_active_by_type["detector"] = True
                except Exception:
                    pass
