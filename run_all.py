"""One command: run all tests, then open the dashboard in the browser.

  - Main dashboard (Simulation, Compare, Event explorer, Hotspots, What-if, Evidence): http://localhost:8000
  - Streamlit dashboard (optional legacy):                                              http://localhost:8501

The dashboard opens first; the tests then run in this window and print their result.
Usage:  python run_all.py [--skip-tests] [--streamlit]      Press Ctrl+C to stop.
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
_venv_py = ROOT / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / ("python.exe" if sys.platform == "win32" else "python")
PY = str(_venv_py) if _venv_py.exists() else sys.executable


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
    ap.add_argument("--skip-tests", action="store_true", help="Skip running pytest")
    ap.add_argument("--streamlit", action="store_true", help="Also launch the secondary Streamlit dashboard")
    ap.add_argument("--no-streamlit", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if not (ROOT / "frontend" / "data" / "dashboard.json").exists():
        print("frontend/data/dashboard.json is missing. Run: python scripts/export_dashboard_data.py", file=sys.stderr)
        return 1

    step("Launching dashboard")
    procs = [subprocess.Popen([PY, "src/traffic_conflict/server/api_server.py", "8000"], cwd=ROOT)]
    threading.Thread(target=open_when_ready, args=("http://localhost:8000", "Main dashboard"), daemon=True).start()
    if args.streamlit and not args.no_streamlit:
        procs.append(subprocess.Popen([PY, "-m", "streamlit", "run", "dashboard/app.py",
                                       "--server.port", "8501", "--server.headless", "true"], cwd=ROOT))
        threading.Thread(target=open_when_ready, args=("http://localhost:8501", "Streamlit dashboard"), daemon=True).start()
    print("\nPress Ctrl+C in this window to stop everything.")
    try:
        if not args.skip_tests:
            step("Running tests (pytest) - dashboard is already open")
            code = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT).returncode
            print("\nALL TESTS PASSED" if code == 0 else "\nSOME TESTS FAILED - scroll up for details. Dashboard stays open.", flush=True)
        while procs[0].poll() is None:
            time.sleep(1)
        if procs[0].returncode != 0:
            print(f"\nWeb server exited (code {procs[0].returncode}). Make sure port 8000 is not in use.", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
