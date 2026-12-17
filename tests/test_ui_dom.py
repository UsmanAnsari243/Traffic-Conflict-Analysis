"""TEST-3: the Studio driven in a real browser against a real server.

The server runs from a throwaway copy of the application, so nothing is written into the checkout.
Skipped unless Playwright and its headless Chromium are installed.
"""

import contextlib
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

playwright = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ["overview", "live", "intersection", "operations", "events", "hotspots", "compare", "whatif",
         "playground", "evidence", "upload"]
JOB, VIDEO = "video_1790000000_abcdef", "video_1790000000_abcdef_crossing.mp4"


class _RuleScorer:
    feature_cols, model = None, None

    def score(self, feats):
        from traffic_conflict.risk.scorer import rule_score

        return np.asarray(rule_score(feats))


class _NoExplainer:
    def explain(self, events):
        return pd.DataFrame({"event_id": events.event_id, "summary": "closing on a crossing path"})


def _crossing():
    rows = []
    for i in range(60):
        t = round(i * 0.1, 1)
        for track, x, y, vx, vy, heading in ((1, -36 + 12 * t, 0.0, 12.0, 0.0, 0.0),
                                             (2, 0.0, -36 + 12 * t, 0.0, 12.0, 1.5708)):
            rows.append({"scene_id": JOB, "source": "test", "frame": i, "t": t, "track_id": track, "cls": "car",
                         "x": x, "y": y, "vx": vx, "vy": vy, "speed": 12.0, "accel": 0.0, "heading": heading,
                         "u": 0.0, "v": 0.0})
    return pd.DataFrame(rows)


def _seed_analysis(app):
    """One finished analysis made by the real pipeline from a scripted crossing."""
    import json

    from traffic_conflict.pipeline.run_pipeline import analyse
    from traffic_conflict.server.api_server import _build_report_dict
    from traffic_conflict.storage import db

    out = app / "outputs" / JOB
    traj = _crossing()
    pairs, events = analyse(traj, "unused", str(out), scorer=_RuleScorer(), explainer=_NoExplainer(),
                            n_counterfactuals=0)
    assert len(events), "the scripted crossing must produce a conflict"
    video = app / "data" / "raw" / "videos" / VIDEO
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"\0" * 64)
    report = _build_report_dict(JOB, str(video), events, pairs, traj, 10.0, record_history=False)
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    dbp = app / "state.sqlite"
    db.upsert_job(JOB, {"status": "completed", "progress": 100, "video_filename": VIDEO}, db_path=dbp)
    db.save_report(report, db_path=dbp)


@contextlib.contextmanager
def _running_server(app, token=None):
    for name in ("src", "frontend", "configs"):
        shutil.copytree(ROOT / name, app / name, ignore=shutil.ignore_patterns("__pycache__"))
    _seed_analysis(app)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=str(app / "src"), TCA_DB_PATH=str(app / "state.sqlite"),
               PYTHONDONTWRITEBYTECODE="1", YOLO_OFFLINE="true")
    env.pop("TCA_API_TOKEN", None)
    if token:
        env["TCA_API_TOKEN"] = token
    with open(app / "server.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, str(app / "src/traffic_conflict/server/api_server.py"), str(port)],
                                cwd=app, env=env, stdout=log, stderr=log)
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            for _ in range(120):
                try:
                    opener.open(f"{base}/health", timeout=2)
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                pytest.fail("server did not start:\n" + (app / "server.log").read_text(encoding="utf-8")[-2000:])
            yield base, app
        finally:
            proc.terminate()
            proc.wait(timeout=30)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with _running_server(tmp_path_factory.mktemp("app")) as running:
        yield running


TOKEN = "dom-test-token-0123456789abcdefghijklmnop"


@pytest.fixture(scope="module")
def locked_server(tmp_path_factory):
    with _running_server(tmp_path_factory.mktemp("locked"), TOKEN) as running:
        yield running


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            chromium = p.chromium.launch(executable_path=os.environ.get("TCA_TEST_CHROMIUM"))
        except playwright.Error as exc:
            pytest.skip(f"no headless Chromium: {str(exc).splitlines()[0]}")
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser):
    context = browser.new_context()
    tab = context.new_page()
    tab.set_default_timeout(30_000)
    errors, outside, failed = [], [], []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.on("console", lambda m: m.type == "error" and errors.append(m.text))
    tab.on("request", lambda r: r.url.startswith("http") and "127.0.0.1" not in r.url and outside.append(r.url))
    tab.on("requestfailed", lambda r: failed.append(f"{r.url}: {r.failure}"))
    tab.script_errors, tab.outside, tab.failed_requests = errors, outside, failed
    yield tab
    context.close()


def _open(page, base, view):
    page.goto(f"{base}/#/{view}")
    try:
        page.wait_for_selector("#view h1")
    except playwright.Error as exc:
        body = page.locator("#view").inner_text() if page.locator("#view").count() else ""
        pytest.fail(
            f"#view h1 did not render for {view}: {exc}\n"
            f"script_errors={page.script_errors!r}\n"
            f"failed_requests={page.failed_requests!r}\n"
            f"view_text={body[:500]!r}"
        )
    page.wait_for_timeout(1500)      # the Studio polls, so the network never goes idle; give the view its requests


@pytest.mark.parametrize("view", VIEWS)
def test_every_view_renders_with_a_loaded_analysis(server, page, view):
    base, _ = server
    page.set_viewport_size({"width": 1440, "height": 900})
    _open(page, base, view)
    assert page.inner_text("#view h1").strip()
    for width in (1440, 375):
        page.set_viewport_size({"width": width, "height": 812})
        page.wait_for_timeout(250)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        summaries = page.locator("#view details:not([open]) > summary:visible")
        if summaries.count():
            item = summaries.first.element_handle()
            item.focus()
            page.keyboard.press("Enter")
            assert item.evaluate("el => el.parentElement.open")
            page.keyboard.press("Enter")
            assert not item.evaluate("el => el.parentElement.open")
    assert page.script_errors == [] and page.outside == []


def test_the_loaded_analysis_is_the_one_on_screen(server, page):
    base, _ = server
    _open(page, base, "overview")
    text = page.inner_text("body")
    assert "closing on a crossing path" in text and "NOT EVALUATED" not in text     # the seeded conflict


def test_a_camera_can_be_added_and_deleted(server, page):
    base, app = server
    (app / "data/raw/videos/cam_source.mp4").write_bytes(b"\0" * 64)
    _open(page, base, "live")
    page.fill("#cam-reg-name", "DOM test camera")
    page.fill("#cam-reg-uri", "data/raw/videos/cam_source.mp4")
    page.click("#cam-reg-btn")
    page.wait_for_selector("#cam-registry-list >> text=DOM test camera")
    page.click("#cam-registry-list .cam-del-btn")
    page.click("#cam-registry-list >> text=Confirm Delete")
    page.wait_for_selector("#cam-registry-list >> text=No registered persistent cameras yet")


def test_an_unreadable_upload_is_reported_as_failed(server, page):
    base, _ = server
    _open(page, base, "upload")
    page.set_input_files("#video-input", files=[{"name": "broken.mp4", "mimeType": "video/mp4",
                                                 "buffer": b"this is not a video" * 100}])
    page.wait_for_selector("[role=alert] >> text=Pipeline Error", timeout=90_000)


def test_the_delete_button_removes_an_analysis(server, page):
    base, app = server
    _open(page, base, "upload")
    button = page.locator(f'.job-delete-btn[data-delete-job="{JOB}"]')
    button.click()
    assert (app / "outputs" / JOB).is_dir()          # one click only arms it
    page.click("text=Confirm Delete")
    button.wait_for(state="detached")
    assert not (app / "outputs" / JOB).exists() and not (app / "data/raw/videos" / VIDEO).exists()


def _sign_in(page, base, view):
    page.goto(f"{base}/#/{view}")
    page.fill("#token-input", TOKEN)
    page.click("#token-form button")
    page.wait_for_selector("#token-dialog", state="detached")
    page.wait_for_selector("#view h1")
    page.wait_for_timeout(1500)


def test_with_a_token_the_studio_asks_for_it_and_rejects_a_wrong_one(locked_server, page):
    base, app = locked_server
    urls = []
    page.on("request", lambda r: urls.append(r.url))
    page.goto(f"{base}/#/overview")
    page.wait_for_selector("#token-dialog")
    page.fill("#token-input", "not-the-token")
    page.click("#token-form button")
    page.wait_for_selector("#token-error >> text=was not accepted")
    page.fill("#token-input", TOKEN)
    page.click("#token-form button")
    page.wait_for_selector("#token-dialog", state="detached")
    page.wait_for_selector("text=closing on a crossing path")
    assert page.evaluate("sessionStorage.getItem('tca_token')") == TOKEN
    assert page.evaluate("localStorage.length === 0 || !JSON.stringify(localStorage).includes(sessionStorage.tca_token)")
    assert not any(TOKEN in u for u in urls)
    assert TOKEN not in (app / "server.log").read_text(encoding="utf-8")


def test_video_and_export_work_with_a_token(locked_server, page):
    base, app = locked_server
    (app / "outputs" / JOB / "annotated.mp4").write_bytes(b"\0" * 256)
    _sign_in(page, base, "upload")
    page.click(f'.job-item[data-job="{JOB}"]')
    page.wait_for_selector('#annotated-player[src^="blob:"]', state="attached")
    page.wait_for_selector('#annotated-download[href^="blob:"]', state="attached")
    with page.expect_download() as download:
        page.click("#export-json-btn")
    assert JOB in Path(download.value.path()).read_text(encoding="utf-8")


def test_an_mjpeg_stream_is_read_with_the_token(locked_server, page):
    base, _ = locked_server
    frame = cv2.imencode(".jpg", np.full((24, 32, 3), 200, np.uint8))[1].tobytes()
    body = b"".join(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n" for _ in range(3))
    sent = []

    def stream(route):
        sent.append(route.request.headers.get("authorization"))
        route.fulfill(status=200, content_type="multipart/x-mixed-replace; boundary=frame", body=body)

    page.route("**/api/test-stream", stream)
    _sign_in(page, base, "overview")
    width = page.evaluate("""async () => {
        const { showStream } = await import("/assets/js/auth.js");
        const img = document.body.appendChild(document.createElement("img"));
        const loaded = new Promise((resolve) => { img.onload = () => resolve(img.naturalWidth); });
        showStream(img, "/api/test-stream");
        return loaded;
    }""")
    assert width == 32 and sent == [f"Bearer {TOKEN}"]
