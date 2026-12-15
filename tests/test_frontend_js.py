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


def test_the_browser_has_no_second_report_transformer(tmp_path):
    """The server builds the Studio payload; when it cannot, loading fails loudly instead of guessing."""
    result = run_module(tmp_path, "data.js", """
globalThis.fetch = async () => ({ ok: false, status: 503, json: async () => ({ error: "server down" }) });
let message = null;
try { await M.loadVideoIntoStudio("job_1"); } catch (e) { message = String(e.message); }
const result = { has_converter: "convertVideoReportToStudioDashboard" in M, message };
""")
    assert result["has_converter"] is False
    assert "server down" in result["message"]


def test_a_report_without_a_job_id_cannot_be_loaded(tmp_path):
    result = run_module(tmp_path, "data.js", """
let message = null;
try { await M.loadVideoIntoStudio({ events: [] }); } catch (e) { message = String(e.message); }
const result = message;
""")
    assert "job" in result.lower()


def test_headings_escape_report_strings(tmp_path):
    payload = "<img src=x onerror=alert(1)>'"
    html = run_module(tmp_path, "views/ui.js",
                      f"const p = {json.dumps(payload)};"
                      'const result = M.sectionHead(p, p) + M.pageHead(p, "plain");')
    assert "<img" not in html and "&#39;" in html


def test_signal_windows_stay_separate_across_gaps(tmp_path):
    result = run_module(tmp_path, "data.js",
                        'const t = [0, 1, 2, 40, 41].map((s) => ({signal_group: "SG1", state: "red", timestamp_s: s}));'
                        "const result = M.signalWindows(t).map((w) => [w.t0, w.t1, w.items.length]);")
    assert result == [[0, 2, 3], [40, 41, 2]]


def test_a_dashboard_load_error_is_shown_as_text_not_markup():
    source = (JS / "app.js").read_text(encoding="utf-8")
    assert "<p>${err.message}</p>" not in source and "${esc(err.message)}" in source


def test_a_failed_job_shows_why_it_failed(tmp_path):
    result = run_module(tmp_path, "job_labels.js", """
const result = {
  with_reason: M.failedJobLabel({ status: "failed", step: "Error during analysis: Risk model gbm.joblib is missing" }),
  no_reason: M.failedJobLabel({ status: "failed", step: "" }),
  long: M.failedJobLabel({ status: "failed", step: "Error during analysis: " + "x".repeat(400) }).length,
};
""")
    assert result["with_reason"] == "Analysis failed: Risk model gbm.joblib is missing"
    assert result["no_reason"] == "Analysis failed"
    assert result["long"] <= 140
