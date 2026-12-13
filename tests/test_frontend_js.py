"""Run small checks against the browser modules with Node (skipped when Node is absent)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "frontend/assets/js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def run_module(tmp_path, module, body):
    """Import a copy of a dependency-free frontend module as ESM and print `body`'s result as JSON."""
    (tmp_path / "mod.mjs").write_text((JS / module).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "run.mjs").write_text(
        'import * as M from "./mod.mjs";\n' + body + "\nprocess.stdout.write(JSON.stringify(result));\n",
        encoding="utf-8")
    done = subprocess.run([NODE, str(tmp_path / "run.mjs")], capture_output=True, text=True,
                          encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_fallback_transformer_handles_a_report_with_events(tmp_path):
    report = {"job_id": "j", "video_duration_s": 5.0, "vehicles_analyzed": 2,
              "events": [{"event_id": "j_1", "track_a": 1, "track_b": 2, "time_s": 1.0,
                          "risk_score": 70, "confidence": 0.8}]}
    result = run_module(tmp_path, "data.js",
                        f"const result = M.convertVideoReportToStudioDashboard({json.dumps(report)}, {{}})"
                        ".events_list.length;")
    assert result == 1


def test_headings_escape_report_strings(tmp_path):
    payload = "<img src=x onerror=alert(1)>'"
    html = run_module(tmp_path, "views/ui.js",
                      f"const p = {json.dumps(payload)};"
                      'const result = M.sectionHead(p, p) + M.pageHead(p, "plain");')
    assert "<img" not in html and "&#39;" in html


def test_fallback_transformer_does_not_rate_a_report_without_a_score(tmp_path):
    result = run_module(tmp_path, "data.js",
                        'const o = M.convertVideoReportToStudioDashboard({"job_id": "s"}, {});'
                        "const result = o.compare.runs[0];")
    assert result["rating"] == "NOT RATED" and result["peak_risk"] is None


def test_signal_windows_stay_separate_across_gaps(tmp_path):
    result = run_module(tmp_path, "data.js",
                        'const t = [0, 1, 2, 40, 41].map((s) => ({signal_group: "SG1", state: "red", timestamp_s: s}));'
                        "const result = M.signalWindows(t).map((w) => [w.t0, w.t1, w.items.length]);")
    assert result == [[0, 2, 3], [40, 41, 2]]
