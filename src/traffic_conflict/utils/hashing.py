"""Hashes that do not change with the machine a file was checked out on."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_code_file(path: Path) -> str:
    """SHA-256 of a text file with CRLF read as LF, so Windows and Linux checkouts give the same value."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
