"""Model files are pickles, so loading one runs code. None is deserialised unless its SHA-256 matches the registry."""

from __future__ import annotations

import hashlib
from pathlib import Path

from . import registry

PICKLED_SUFFIXES = (".joblib", ".pkl", ".pt", ".pth")


class UntrustedModel(ValueError):
    """A model file that is unregistered, or no longer the file that was registered."""


def read_verified(path: str | Path, expected_sha256: str | None = None, db_path: Path | None = None) -> bytes:
    """The file's bytes, once they match ``expected_sha256`` or, without it, the registry."""
    path = Path(path)
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    expected = expected_sha256 or registry.pinned_sha(path, actual, db_path)
    how = f"If you trust this file, register it: python scripts/register_model.py {registry.shown_path(path)}"
    if expected is None:
        raise UntrustedModel(f"Model {path.name} is not registered, so it was not loaded. {how}")
    if actual != expected:
        raise UntrustedModel(f"Model {path.name} has SHA-256 {actual[:12]} but {expected[:12]} is registered, "
                             f"so it was not loaded. {how}")
    return data


def verify_weights(path: str | Path) -> None:
    """Check a detector checkpoint before Ultralytics unpickles it. ONNX and engine exports are not pickles."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() in PICKLED_SUFFIXES:
        read_verified(p)


def record_created(path: str | Path) -> None:
    """Register a model file this project has just written, so it can be loaded. Files outside models/ are skipped.

    If it replaces the file behind the active entry, the new one stays active.
    """
    p = Path(path).resolve()
    if not p.is_relative_to(registry.MODELS_ROOT):
        return
    kind = registry._model_type(p)
    active = registry.active_model(kind)
    replaces = bool(active) and str(active["path"]).replace("\\", "/") == registry.shown_path(p)
    registry.register_model(p, model_type=kind, activate=replaces, run_smoke=False, first_run=True,
                            metrics={"chosen_by_user": bool(replaces and active["chosen"])})
