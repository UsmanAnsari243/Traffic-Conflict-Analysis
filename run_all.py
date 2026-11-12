"""One command: run all tests, then open both dashboards in the browser.

  - Main dashboard (Simulation, Compare, Hotspots, What-if, Model evidence): http://localhost:8000
  - Streamlit dashboard (event explorer, extra pages):                       http://localhost:8501

The dashboards open first; the tests then run in this window and print their result.
Usage:  python run_all.py [--skip-tests] [--no-streamlit]      Press Ctrl+C to stop.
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


def wait_until_up(url, timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


def open_when_ready(url, name):
    if wait_until_up(url):
        print(f"{name} is live at {url}", flush=True)
        webbrowser.open(url)
    else:
        print(f"{name} did not start in time.", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--no-streamlit", action="store_true")
    args = ap.parse_args()

    if not (ROOT / "frontend" / "data" / "dashboard.json").exists():
        print("frontend/data/dashboard.json is missing. Run: python scripts/export_dashboard_data.py", file=sys.stderr)
        return 1

    step("Launching dashboards")
    procs = [subprocess.Popen([sys.executable, "-m", "http.server", "8000", "-d", "frontend"], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    threading.Thread(target=open_when_ready, args=("http://localhost:8000", "Main dashboard"), daemon=True).start()
    if not args.no_streamlit:
        procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                                       "--server.port", "8501", "--server.headless", "true"], cwd=ROOT))
        threading.Thread(target=open_when_ready, args=("http://localhost:8501", "Streamlit dashboard"), daemon=True).start()
    print("\nPress Ctrl+C in this window to stop everything.")
    try:
        if not args.skip_tests:
            step("Running tests (pytest) - dashboards are already open")
            code = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT).returncode
            print("\nALL TESTS PASSED" if code == 0 else "\nSOME TESTS FAILED - scroll up for details. Dashboards stay open.", flush=True)
        procs[0].wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
