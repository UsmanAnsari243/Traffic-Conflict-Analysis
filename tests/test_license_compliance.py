"""Tests for AGPL-3.0 license compliance auditor and /api/v1/system/license notice."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts import check_licenses
from traffic_conflict.server.routes_platform import handle_v1_get

ROOT = Path(__file__).resolve().parents[1]


def test_real_repo_license_audit_passes():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_licenses.py"), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["failures"] == []
    exempt_names = {ex["name"].lower() for ex in report["packages"]["exempted"]}
    assert "eclipse-sumo" in exempt_names


def test_spdx_normalization_and_incompatible_package_detection():
    assert check_licenses.is_agpl_compatible("MIT")[0] is True
    assert check_licenses.is_agpl_compatible("MIT License")[0] is True
    assert check_licenses.is_agpl_compatible("Apache-2.0 OR BSD-3-Clause")[0] is True
    assert check_licenses.is_agpl_compatible("AGPL-3.0")[0] is True
    assert check_licenses.is_agpl_compatible("MIT-CMU")[0] is True
    assert check_licenses.is_agpl_compatible("GPL-2.0-only")[0] is False
    assert check_licenses.is_agpl_compatible("Proprietary")[0] is False
    assert check_licenses.is_agpl_compatible("UNKNOWN")[0] is False

    pkg_ok = check_licenses.audit_python_packages([
        ("polars", "MIT"),
        ("ultralytics", "AGPL-3.0"),
        ("eclipse-sumo", "EPL-2.0 OR GPL-2.0-or-later"),
        ("ffmpeg", "GPL-2.0-only"),
    ])
    assert pkg_ok["failures"] == []
    assert len(pkg_ok["exempted"]) == 2

    pkg_bad = check_licenses.audit_python_packages([
        ("bad-gpl2", "GPL-2.0-only"),
        ("bad-prop", "Proprietary"),
        ("bad-unk", "UNKNOWN"),
    ])
    assert len(pkg_bad["failures"]) == 3


def test_non_commercial_research_warns_by_default_and_fails_strict_commercial(tmp_path):
    # Minimal valid synthetic repo tree
    (tmp_path / "LICENSE").write_text("GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3", encoding="utf-8")
    (tmp_path / "frontend" / "assets" / "fonts").mkdir(parents=True)
    (tmp_path / "frontend" / "assets" / "vendor").mkdir(parents=True)
    (tmp_path / "frontend" / "assets" / "css").mkdir(parents=True)
    (tmp_path / "frontend" / "index.html").write_text("<html></html>", encoding="utf-8")
    (tmp_path / "frontend" / "assets" / "fonts" / "OFL.txt").write_text("SIL Open Font License", encoding="utf-8")
    (tmp_path / "frontend" / "assets" / "vendor" / "echarts.min.js").write_text("// apache-2.0", encoding="utf-8")
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    (tmp_path / "models" / "detector").mkdir(parents=True)
    (tmp_path / "models" / "detector" / "traffic_sota.json").write_text(
        json.dumps({"license": "AGPL-3.0", "usage_scope": "non_commercial_research", "commercial_use_allowed": False}),
        encoding="utf-8",
    )

    rep_default = check_licenses.run_license_audit(
        root=tmp_path,
        strict_commercial=False,
        packages=[("polars", "MIT")],
    )
    assert rep_default["ok"] is True
    assert len(rep_default["warnings"]) == 1

    rep_strict = check_licenses.run_license_audit(
        root=tmp_path,
        strict_commercial=True,
        packages=[("polars", "MIT")],
    )
    assert rep_strict["ok"] is False
    assert any("non_commercial_research" in f for f in rep_strict["failures"])


def test_api_v1_system_license_serves_section_13_notice():
    body, st, _ = handle_v1_get("/api/v1/system/license", {})
    assert st == 200
    assert "AGPL-3.0" in body["license"]
    assert "Section 13" in body["section_13_notice"]
    assert "NO WARRANTY" in body["warranty_disclaimer"]
    assert body["usage_scope"] in ("agpl_commercial_clean", "non_commercial_research")
    serialized = json.dumps(body)
    assert "http://" not in serialized and "https://" not in serialized


def test_detect_dist_license_reads_pep639_licenses_subdir():
    class _FakeDist:
        def __init__(self):
            from email.message import Message

            self.metadata = Message()
            self.metadata["Name"] = "setuptools"
            self.metadata["License"] = "UNKNOWN"
            self.metadata["License-File"] = "LICENSE"
            self.files = ["setuptools-84.0.dist-info/licenses/LICENSE"]

        def read_text(self, filename: str) -> str | None:
            if filename == "licenses/LICENSE":
                return "MIT License\nPermission is hereby granted, free of charge, to any person obtaining a copy of this software..."
            return None

    assert check_licenses._detect_dist_license(_FakeDist()) == "MIT"
