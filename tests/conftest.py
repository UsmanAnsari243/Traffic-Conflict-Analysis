import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def _isolate_tca_sqlite_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Ensure every test uses an isolated temporary SQLite database unless it explicitly overrides TCA_DB_PATH."""
    test_db = tmp_path / "test_app_state.sqlite"
    monkeypatch.setenv("TCA_DB_PATH", str(test_db))
    yield test_db

