"""N-F-6: CI actions are pinned to commits, permissions and time are bounded, and both platforms run on 3.11."""

import re
from pathlib import Path

WORKFLOW = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")


def test_every_action_is_pinned_to_a_full_commit():
    uses = re.findall(r"uses:\s*(\S+)", WORKFLOW)
    assert uses and all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", u) for u in uses), uses


def test_runs_on_linux_and_windows_with_limits():
    assert "ubuntu-latest" in WORKFLOW and "windows-latest" in WORKFLOW and 'python-version: "3.11"' in WORKFLOW
    assert "contents: read" in WORKFLOW and "timeout-minutes:" in WORKFLOW
