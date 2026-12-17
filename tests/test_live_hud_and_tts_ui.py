"""Headless browser UI/UX tests for Live Driver HUD, 3-sector radar, TTS guard, calibration & remote GPU proxy."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def _running_studio_server(app: Path):
    for name in ("src", "frontend", "configs"):
        shutil.copytree(ROOT / name, app / name, ignore=shutil.ignore_patterns("__pycache__"))
    (app / "outputs").mkdir(exist_ok=True)
    (app / "data" / "raw" / "videos").mkdir(parents=True, exist_ok=True)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    env = dict(
        os.environ,
        PYTHONPATH=str(app / "src"),
        TCA_DB_PATH=str(app / "state.sqlite"),
        PYTHONDONTWRITEBYTECODE="1",
        YOLO_OFFLINE="true",
    )
    env.pop("TCA_API_TOKEN", None)

    with open(app / "server.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, str(app / "src/traffic_conflict/server/api_server.py"), str(port)],
            cwd=app,
            env=env,
            stdout=log,
            stderr=log,
        )
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            for _ in range(120):
                try:
                    opener.open(f"{base}/health", timeout=2)
                    break
                except OSError:
                    time.sleep(0.35)
            else:
                pytest.fail("server did not start:\n" + (app / "server.log").read_text(encoding="utf-8")[-2000:])
            yield base, app
        finally:
            proc.terminate()
            proc.wait(timeout=30)


@pytest.fixture(scope="module")
def live_server(tmp_path_factory):
    with _running_studio_server(tmp_path_factory.mktemp("live_hud_app")) as running:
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
    errors, outside = [], []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.on("console", lambda m: m.type == "error" and errors.append(m.text))
    tab.on("request", lambda r: r.url.startswith("http") and "127.0.0.1" not in r.url and outside.append(r.url))
    tab.script_errors, tab.outside = errors, outside
    yield tab
    context.close()


def test_live_hud_radar_tts_calibration_remote_and_agpl_notice(live_server, page):
    base, _ = live_server
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(f"{base}/#/live")
    page.wait_for_selector("#live-driver-hud")
    page.wait_for_timeout(1200)

    # 1. Verify 3-sector radar & speed banner render cleanly
    assert page.inner_text("#live-action-label").strip() == "CLEAR"
    for sector in ("#radar-left-front", "#radar-front", "#radar-right-front"):
        assert page.locator(sector).is_visible()

    # 2. Verify all advanced disclosures start collapsed
    assert not page.locator("#live-remote-disclosure").evaluate("el => el.open")
    assert not page.locator("#live-dashcam-calib-disclosure").evaluate("el => el.open")

    # 3. Verify TTS gesture priming & empty speechSynthesis.getVoices() headless guard
    page.evaluate("""() => {
        if (window.speechSynthesis) {
            window.speechSynthesis.getVoices = () => [];
        }
    }""")
    page.click("#tts-test-btn")
    assert "queued" in page.inner_text("#tts-voice-status").lower()
    page.select_option("#tts-preset-sel", "Alert-Only")
    page.wait_for_timeout(300)

    # 4. Verify 3-click Dashcam Calibration flow
    page.locator("#live-dashcam-calib-disclosure > summary").click()
    box = page.locator("#dcalib-canvas").bounding_box()
    assert box is not None
    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.4)
    page.mouse.click(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.85)
    page.mouse.click(box["x"] + box["width"] * 0.75, box["y"] + box["height"] * 0.85)
    page.click("#dcalib-apply-btn")
    page.wait_for_function(
        "() => (document.querySelector('#dcalib-badge')?.textContent || '').trim().startsWith('Calibrated')"
    )
    page.wait_for_selector("#dcalib-result >> text=Homography fitted")
    assert "Homography fitted" in page.inner_text("#dcalib-result")

    # 5. Verify Remote GPU config write-only secret handling (using loopback target)
    page.locator("#live-remote-disclosure > summary").click()
    page.click("#remote-enable-lbl")
    assert page.is_checked("#remote-enable-chk")
    page.fill("#remote-url-input", f"{base}")
    page.fill("#remote-token-input", "secret-remote-gpu-token-0123456789abcdef")
    page.click("#remote-save-btn")
    page.wait_for_selector("#remote-token-status >> text=Token stored")
    assert page.input_value("#remote-token-input") == ""
    remote_get = page.evaluate("async () => (await fetch('/api/v1/remote/config')).json()")
    assert remote_get["token_configured"] is True
    assert "secret-remote-gpu-token" not in json.dumps(remote_get)

    # 6. Verify AGPL-3.0 Section 13 notice popover works locally with zero external requests
    page.click("#agpl-notice-btn")
    page.wait_for_selector("#agpl-notice-popover:popover-open")
    assert "Section 13" in page.inner_text("#agpl-notice-popover")
    page.keyboard.press("Escape")

    # 7. Verify zero horizontal overflow on desktop (1440px) and mobile (375px)
    for width in (1440, 375):
        page.set_viewport_size({"width": width, "height": 812})
        page.wait_for_timeout(200)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    assert page.script_errors == []
    assert page.outside == []
