# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Packaging, Docker/Compose, setup scripts, lockfiles, and CI/CD workflow validation tests."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _find_bash() -> str | None:
    if sys.platform != "win32":
        return shutil.which("bash")
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if git_bash.is_file():
        return str(git_bash)
    cand = shutil.which("bash")
    if cand and "WindowsApps" not in cand:
        return cand
    return None


def test_cpu_and_gpu_dockerfiles_hardening_and_agpl_labels() -> None:
    cpu_txt = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in cpu_txt
    assert 'org.opencontainers.image.licenses="AGPL-3.0"' in cpu_txt
    assert "USER app" in cpu_txt
    assert "/livez" in cpu_txt
    assert "requirements.txt" in cpu_txt
    assert "use_headless_opencv.py" in cpu_txt
    assert "api_server.py" in cpu_txt
    assert not re.search(r"COPY\s+[^\n]*(bdd100k|waymo|nuscenes|models/[^\n]*\.pt|models/[^\n]*\.joblib)", cpu_txt, re.IGNORECASE)

    gpu_txt = (ROOT / "Dockerfile.gpu").read_text(encoding="utf-8")
    assert re.search(r"FROM\s+nvidia/cuda:12\.", gpu_txt)
    assert "python3.11" in gpu_txt
    assert 'org.opencontainers.image.licenses="AGPL-3.0"' in gpu_txt
    assert "requirements-gpu.txt" in gpu_txt
    assert "onnxruntime-gpu" in gpu_txt
    assert "use_headless_opencv.py" in gpu_txt
    assert "USER app" in gpu_txt
    assert "scripts/remote_gpu_server.py" in gpu_txt
    assert "/health" in gpu_txt
    assert not re.search(r"COPY\s+[^\n]*(bdd100k|waymo|nuscenes|models/[^\n]*\.pt|models/[^\n]*\.joblib)", gpu_txt, re.IGNORECASE)


def test_docker_compose_schema_profiles_volumes_and_healthchecks() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert isinstance(compose, dict)
    services = compose.get("services") or {}
    assert {"traffic-analysis", "gpu-worker"} <= set(services.keys())

    cpu_svc = services["traffic-analysis"]
    assert cpu_svc["build"]["dockerfile"] == "Dockerfile"
    assert "./models:/app/models" in cpu_svc["volumes"]
    assert any(str(p).startswith("127.0.0.1:") for p in cpu_svc["ports"])
    assert "TCA_API_TOKEN" in cpu_svc["environment"]
    assert "/livez" in " ".join(cpu_svc["healthcheck"]["test"])

    gpu_svc = services["gpu-worker"]
    assert "gpu-worker" in (gpu_svc.get("profiles") or [])
    assert gpu_svc["build"]["dockerfile"] == "Dockerfile.gpu"
    assert "./models:/app/models" in gpu_svc["volumes"]
    assert any(str(p).startswith("127.0.0.1:") for p in gpu_svc["ports"])
    assert "TCA_API_TOKEN" in gpu_svc["environment"]
    assert "/health" in " ".join(gpu_svc["healthcheck"]["test"])
    assert "remote_gpu_server.py" in str(gpu_svc["command"])
    devices = gpu_svc["deploy"]["resources"]["reservations"]["devices"]
    assert any(d.get("driver") == "nvidia" and "gpu" in (d.get("capabilities") or []) for d in devices)


def test_setup_windows_ps1_ast_and_dry_run() -> None:
    ps1 = ROOT / "scripts" / "setup_windows.ps1"
    txt = ps1.read_text(encoding="utf-8")
    for token in ("cpu", "gpu", "dev", "use_headless_opencv.py", "check_licenses.py", "DryRun", "3.11", "--seed"):
        assert token in txt

    if sys.platform != "win32":
        pytest.skip("PowerShell AST/DryRun execution tested on Windows host")

    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    assert ps_exe is not None

    ast_cmd = (
        "$err = $null; $tok = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1}', [ref]$tok, [ref]$err); "
        "if ($err.Count -gt 0) { $err | ForEach-Object { Write-Error $_.Message }; exit 1 }"
    )
    ast_proc = subprocess.run([ps_exe, "-NoProfile", "-Command", ast_cmd], capture_output=True, text=True, check=False)
    assert ast_proc.returncode == 0, ast_proc.stderr

    for profile, expected_req in (("cpu", "requirements.txt"), ("gpu", "requirements-gpu.txt"), ("dev", "requirements-dev.txt")):
        proc = subprocess.run(
            [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1), "-Profile", profile, "-DryRun"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert expected_req in proc.stdout
        assert "use_headless_opencv.py" in proc.stdout
        assert "check_licenses.py" in proc.stdout


def test_setup_linux_sh_syntax_lf_and_dry_run() -> None:
    sh_path = ROOT / "scripts" / "setup_linux.sh"
    raw = sh_path.read_bytes()
    assert b"\r\n" not in raw, "scripts/setup_linux.sh must use LF line endings"
    txt = raw.decode("utf-8")
    for token in ("#!/usr/bin/env bash", "--profile", "--dry-run", "cpu|gpu|dev", "use_headless_opencv.py", "check_licenses.py", "3.11", "--seed"):
        assert token in txt

    bash_exe = _find_bash()
    if bash_exe is None:
        pytest.skip("No bash executable available on host")

    syn = subprocess.run([bash_exe, "-n", str(sh_path)], cwd=ROOT, capture_output=True, text=True, check=False)
    assert syn.returncode == 0, syn.stderr

    for profile, expected_req in (("cpu", "requirements.txt"), ("gpu", "requirements-gpu.txt"), ("dev", "requirements-dev.txt")):
        proc = subprocess.run(
            [bash_exe, str(sh_path), "--profile", profile, "--dry-run"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert expected_req in proc.stdout
        assert "use_headless_opencv.py" in proc.stdout
        assert "check_licenses.py" in proc.stdout


def test_github_workflow_yaml_sha_pinning_and_checks() -> None:
    wf_path = ROOT / ".github" / "workflows" / "tests.yml"
    wf_raw = wf_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_raw)
    assert wf["permissions"]["contents"] == "read"

    jobs = wf.get("jobs") or {}
    assert {"test", "packaging"} <= set(jobs.keys())
    for job_name, job in jobs.items():
        assert isinstance(job.get("timeout-minutes"), int) and job["timeout-minutes"] > 0, job_name

    uses = re.findall(r"uses:\s*(\S+)", wf_raw)
    assert uses and all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", u) for u in uses), uses

    assert "node --check" in wf_raw
    assert "ruff check src tests scripts" in wf_raw
    assert "scripts/check_licenses.py" in wf_raw
    assert "docker compose" in wf_raw
    assert "pytest" in wf_raw


def test_lockfiles_contain_m2_m4_dependencies_and_hashes() -> None:
    win_lock = (ROOT / "requirements-lock-win-py311.txt").read_text(encoding="utf-8")
    linux_lock = (ROOT / "requirements-lock-linux-py311-cpu.txt").read_text(encoding="utf-8")

    for pkg in ("onnxruntime==", "polars==", "psutil=="):
        assert pkg in win_lock, f"Missing {pkg} in requirements-lock-win-py311.txt"
        assert pkg in linux_lock, f"Missing {pkg} in requirements-lock-linux-py311-cpu.txt"

    assert "onnx==" in win_lock
    assert "--hash=sha256:" in win_lock
    assert "--hash=sha256:" in linux_lock
    assert "opencv-python-headless==" in linux_lock
    assert not re.search(r"^opencv-python==", linux_lock, flags=re.MULTILINE)
    assert os.linesep in ("\r\n", "\n")
