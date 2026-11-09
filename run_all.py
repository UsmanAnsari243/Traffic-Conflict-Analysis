"""One command: run all tests, then launch the dashboard and open it in the browser.

Usage:  python run_all.py [--port 8501] [--skip-tests]
"""
import argparse
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(msg):
    print(f"\n=== {msg} ===", flush=True)


def wait_until_up(url, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()

    if not args.skip_tests:
        step("Running tests (pytest)")
        if subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT).returncode != 0:
            print("\nTests failed. Not deploying.", file=sys.stderr)
            return 1
        print("All tests passed.")

    step("Launching dashboard")
    url = f"http://localhost:{args.port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
         "--server.port", str(args.port), "--server.headless", "true"],
        cwd=ROOT,
    )

    def open_when_ready():
        if wait_until_up(url):
            print(f"\nDashboard is live at {url}", flush=True)
            webbrowser.open(url)
        else:
            print("Dashboard did not start in time.", file=sys.stderr)

    threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


if __name__ == "__main__":
    sys.exit(main())
