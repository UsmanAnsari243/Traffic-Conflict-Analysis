"""ONE command for everything:  python run_all.py

Works from a fresh clone with any Python 3.10+ on PATH. By default it rebuilds the WHOLE project, then serves it:

  setup     1. creates .venv (if missing) and re-launches itself inside it
            2. installs requirements.txt (first run, and again whenever requirements.txt changes)
            3. downloads the YOLO weights                  -> models/detector/yolov8n.pt
  pipeline  4. SUMO scenarios -> simulations (all splits)  -> data/processed/{trajectories,ground_truth}
            5. training dataset                            -> data/processed/features
            6. risk models: primary (SUMO label) + TTC     -> models/risk/gbm*.joblib
            7. demo scenes analysed with the new model     -> outputs/<scene>/
            8. evaluation, model comparison, benchmark, figures -> evaluation/results, report figures
            9. dashboard + simulation-viewer data          -> frontend/data/
  serve        the web/API server + browser start FIRST (port 8000 or the next free one) on the previous
               results; the rebuild runs underneath, then refresh the browser. The test suite runs last.

  Main dashboard + video upload: http://localhost:8000      (optional legacy Streamlit: --streamlit, :8501)

Usage:  python run_all.py              full rebuild + serve (slow: simulation and training)
        python run_all.py --quick      only build what is missing, then serve (seconds when up to date)
Other:  --skip-tests --streamlit --port N --no-browser --setup-only --retrain
Press Ctrl+C to stop.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
REQS = ROOT / "requirements.txt"
STAMP = VENV / ".requirements.sha256"
WEIGHTS = ROOT / "models/detector/yolov8n.pt"
MODEL = ROOT / "models/risk/gbm.joblib"
FEATURES = ROOT / "data/processed/features/scenes"
TRAJ = ROOT / "data/processed/trajectories"
DASHBOARD = ROOT / "frontend/data/dashboard.json"
OUTPUTS = ROOT / "outputs"

# import names checked before trusting the install stamp
REQUIRED_MODULES = ["numpy", "pandas", "scipy", "pyarrow", "cv2", "yaml", "ultralytics", "lap", "sklearn",
                    "shap", "av", "joblib", "matplotlib", "pytest"]


def step(msg: str) -> None:
    print(f"\n=== {msg} ===", flush=True)


def run(cmd: list, what: str, check: bool = True) -> bool:
    print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
    code = subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode
    if code != 0 and check:
        raise SystemExit(f"\n[FAILED] {what} (exit code {code}). Fix the error above and run `python run_all.py` again.")
    return code == 0


# --------------------------------------------------------------------------- 1. virtual environment
def in_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


def ensure_venv_and_relaunch() -> None:
    if in_venv():
        return
    if not VENV_PY.exists():
        step("Creating virtual environment (.venv)")
        if sys.version_info < (3, 10):
            raise SystemExit(f"Python 3.10+ is required (this is {sys.version.split()[0]}).")
        run([sys.executable, "-m", "venv", str(VENV)], "creating .venv")
    # re-launch this script with the venv's interpreter and the same arguments
    try:
        sys.exit(subprocess.call([str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))
    except KeyboardInterrupt:
        sys.exit(0)


def acquire_single_run_lock():
    """Refuse to start while another run_all.py is running: two runs write the same simulation and model files
    (one would read a half-written model). The OS drops the lock when the process ends, even on a crash."""
    f = open(ROOT / ".run_all.lock", "a+")
    try:
        f.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("Another run_all.py is already running in this project. Wait for it to finish "
                         "(or stop it with Ctrl+C in its window), then run this again.")
    return f


# --------------------------------------------------------------------------- 2. packages
def ensure_requirements() -> None:
    digest = hashlib.sha256(REQS.read_bytes()).hexdigest()
    missing = [m for m in REQUIRED_MODULES if importlib.util.find_spec(m) is None]
    stamp_ok = STAMP.exists() and STAMP.read_text().strip() == digest
    if not missing and stamp_ok:
        print("packages: up to date")
        return
    step("Installing packages" + (f" (missing: {', '.join(missing)})" if missing else " (requirements.txt changed)"))
    print("The first install takes a few minutes.")
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], "upgrading pip", check=False)
    run([sys.executable, "-m", "pip", "install", "-r", str(REQS)], "installing requirements.txt")
    importlib.invalidate_caches()
    still = [m for m in REQUIRED_MODULES if importlib.util.find_spec(m) is None]
    if still:
        raise SystemExit(f"[FAILED] still missing after install: {', '.join(still)}")
    STAMP.write_text(digest)


# --------------------------------------------------------------------------- 3. detector weights
def ensure_weights() -> None:
    if WEIGHTS.exists():
        print("YOLO weights: present")
        return
    step("Downloading YOLO weights (internet needed, ~6 MB)")
    if not run([sys.executable, "scripts/download_weights.py"], "downloading YOLO weights", check=False):
        print("[WARNING] Could not download the weights. Video analysis will fall back to motion-based boxes.")


# --------------------------------------------------------------------------- 4. risk model (+ simulation data)
def model_loads() -> bool:
    if not MODEL.exists():
        return False
    res = subprocess.run([sys.executable, "-c",
                          "import sys; sys.path.insert(0, 'src');"
                          "from traffic_conflict.risk.scorer import MLScorer;"
                          f"MLScorer.load(r'{MODEL}')"],
                         cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        last = (res.stderr.strip().splitlines() or ["unknown error"])[-1]
        print(f"risk model: present but cannot be loaded ({last})")
    return res.returncode == 0


def ensure_model(retrain: bool) -> None:
    if not retrain and model_loads():
        print("risk model: OK")
        return
    if not any(FEATURES.glob("*.parquet")):
        if not any(TRAJ.glob("*.csv")):
            step("Running the SUMO simulation scenarios (first time only, this takes a while)")
            run([sys.executable, "scripts/build_scenarios.py"], "building SUMO scenarios")
            run([sys.executable, "scripts/run_all_scenarios.py", "--split", "train", "val", "test", "demo"],
                "running SUMO scenarios")
        step("Building the training dataset")
        run([sys.executable, "scripts/build_dataset.py"], "building the dataset")
    step("Training the risk model (about 3 minutes)")
    if MODEL.exists():
        backup = MODEL.with_name("gbm_previous.joblib")
        MODEL.replace(backup)
        print(f"previous model kept as {backup.relative_to(ROOT)}")
    run([sys.executable, "scripts/train_risk.py", "--label", "label_ssm"], "training the risk model")


# --------------------------------------------------------------------------- 5. dashboard data
def ensure_dashboard() -> None:
    if DASHBOARD.exists():
        print("dashboard data: present")
        return
    if not any((p / "events.csv").exists() for p in OUTPUTS.glob("*_s7")):
        step("Analysing the demo simulation scenes")
        run([sys.executable, "scripts/run_all_scenarios.py", "--split", "demo", "--analyse"], "analysing demo scenes")
    step("Exporting dashboard data")
    run([sys.executable, "scripts/export_dashboard_data.py"], "exporting dashboard data")
    run([sys.executable, "scripts/export_simulation_data.py"], "exporting simulation data", check=False)


# --------------------------------------------------------------------------- full pipeline
def full_pipeline() -> list[tuple[str, float, bool]]:
    """Rebuild everything from the simulation up. Returns (step, seconds, ok) for the summary."""
    py = sys.executable
    steps = [  # (title, command, fatal)
        ("Build SUMO scenarios", [py, "scripts/build_scenarios.py"], True),
        ("Run all simulations (train/val/test/demo)",
         [py, "scripts/run_all_scenarios.py", "--split", "train", "val", "test", "demo", "--force"], True),
        ("Build training dataset", [py, "scripts/build_dataset.py"], True),
        ("Train primary risk model (SUMO label)", [py, "scripts/train_risk.py", "--label", "label_ssm"], True),
        ("Train TTC comparison model",
         [py, "scripts/train_risk.py", "--label", "label", "--out", "models/risk/gbm_ttc.joblib"], False),
        ("Analyse demo scenes", [py, "scripts/run_all_scenarios.py", "--split", "demo", "--analyse", "--force"], True),
        ("Evaluate", [py, "scripts/evaluate.py"], False),
        ("Compare models", [py, "scripts/compare_models.py"], False),
        ("Evaluate benchmark", [py, "scripts/evaluate_benchmark.py"], False),
        ("Make figures", [py, "scripts/make_figures.py"], False),
        ("Export dashboard data", [py, "scripts/export_dashboard_data.py"], True),
        ("Export simulation-viewer data", [py, "scripts/export_simulation_data.py"], False),
    ]
    done = []
    for i, (title, cmd, fatal) in enumerate(steps, 1):
        step(f"[{i}/{len(steps)}] {title}")
        t0 = time.time()
        ok = run(cmd, title, check=fatal)
        done.append((title, time.time() - t0, ok))
        if not ok:
            print(f"[WARNING] '{title}' failed; continuing (it does not block the dashboard).")
    return done


def print_summary(done: list[tuple[str, float, bool]]) -> None:
    step("Pipeline summary")
    for title, sec, ok in done:
        print(f"  {'OK    ' if ok else 'FAILED'} {sec:7.1f}s  {title}")
    print(f"  total {sum(s for _, s, _ in done) / 60:.1f} min")


# --------------------------------------------------------------------------- 6. server
def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def pick_port(preferred: int) -> int:
    for p in range(preferred, preferred + 20):
        if port_free(p):
            if p != preferred:
                print(f"port {preferred} is in use (an old server still running?) - using {p} instead")
            return p
    raise SystemExit(f"No free port between {preferred} and {preferred + 19}.")


def wait_until_up(url: str, timeout: float = 90) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                return r.status == 200
        except Exception:
            time.sleep(1)
    return False


def open_when_ready(url: str, health: str, name: str, browser: bool) -> None:
    if wait_until_up(health):
        print(f"\n>>> {name} is live at {url}\n", flush=True)
        if browser:
            webbrowser.open(url)
    else:
        print(f"[WARNING] {name} did not answer at {health} within 90 s.", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-tests", action="store_true", help="do not run pytest")
    ap.add_argument("--streamlit", action="store_true", help="also launch the legacy Streamlit dashboard (:8501)")
    ap.add_argument("--port", type=int, default=8000, help="preferred web port (default 8000)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--setup-only", action="store_true", help="do the setup steps and exit")
    ap.add_argument("--retrain", action="store_true", help="(with --quick) retrain the risk model even if it loads")
    ap.add_argument("--quick", action="store_true", help="skip the full rebuild: only build what is missing")
    ap.add_argument("--no-streamlit", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    ensure_venv_and_relaunch()          # from here on we run inside .venv
    os.chdir(ROOT)                      # every script uses repo-relative paths
    _lock = acquire_single_run_lock()   # noqa: F841 - held (file kept open) until this process exits
    # child processes need the venv's tools (e.g. sumo.exe from eclipse-sumo) without an activated venv
    os.environ["PATH"] = str(VENV_PY.parent) + os.pathsep + os.environ.get("PATH", "")
    step("Checking setup")
    ensure_requirements()
    ensure_weights()
    if args.setup_only:
        if args.quick:
            ensure_model(args.retrain)
            ensure_dashboard()
        else:
            print_summary(full_pipeline())
        print("\nSetup complete.")
        return 0

    procs: list[subprocess.Popen] = []
    url = ""

    def start_servers() -> None:
        nonlocal url
        port = pick_port(args.port)
        url = f"http://localhost:{port}"
        step(f"Starting the web server on {url} (the browser opens by itself)")
        procs.append(subprocess.Popen([sys.executable, "src/traffic_conflict/server/api_server.py", str(port)],
                                      cwd=ROOT))
        threading.Thread(target=open_when_ready, args=(url, f"{url}/health", "Dashboard", not args.no_browser),
                         daemon=True).start()
        if args.streamlit and not args.no_streamlit:
            procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                                           "--server.port", "8501", "--server.headless", "true"], cwd=ROOT))
            threading.Thread(target=open_when_ready, args=("http://localhost:8501", "http://localhost:8501",
                                                           "Streamlit dashboard", not args.no_browser),
                             daemon=True).start()
        wait_until_up(f"{url}/health", timeout=30)

    try:
        if args.quick:
            ensure_model(args.retrain)
            ensure_dashboard()
            start_servers()
        else:
            # Open the dashboard straight away on the existing data, then rebuild everything underneath it.
            # (A fresh clone has no dashboard data yet: then it opens once the first build has produced it.)
            had_data = DASHBOARD.exists()
            if had_data:
                start_servers()
                print("The dashboard shows the PREVIOUS results while everything is rebuilt below.", flush=True)
            print_summary(full_pipeline())
            if had_data:
                print(f"\n>>> Rebuild finished: refresh the browser ({url}) to see the new results.\n", flush=True)
            else:
                start_servers()
        print("Press Ctrl+C in this window to stop everything.")
        if not args.skip_tests:
            wait_until_up(f"{url}/health", timeout=30)
            step("Running tests (the dashboard is already open)")
            code = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT).returncode
            print("\nALL TESTS PASSED" if code == 0 else "\nSOME TESTS FAILED - scroll up for details. "
                  "The dashboard stays open.", flush=True)
            print(f"Dashboard: {url}   (Ctrl+C to stop)", flush=True)
        while procs[0].poll() is None:
            time.sleep(1)
        print(f"\nWeb server exited (code {procs[0].returncode}).", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
