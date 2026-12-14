"""ONE command for everything:  python run_all.py

Works from a fresh clone. CPython 3.11 is the supported version; 3.10 or newer is allowed to run but not release-verified. By default it rebuilds the WHOLE project, then serves it:

  setup     1. creates .venv (if missing) and re-launches itself inside it
            2. installs requirements.txt (first run, and again whenever requirements.txt changes)
            3. downloads the YOLO26 detector weights       -> models/detector/yolo26{n,s}.pt
  pipeline  4. SUMO scenarios (urban grid + multi-topology highway/rural/arterial with VRUs)
               -> data/processed/{trajectories,ground_truth}
            5. 18-feature training dataset                 -> data/processed/features/scenes/*.parquet
            6. risk models: primary (SUMO SSM label) + TTC -> models/risk/gbm.joblib (+ optional gbm_ttc.joblib)
            7. evaluation, model comparison, benchmark, SHAP figures -> evaluation/results, report/figures
            8. Studio evidence & real-video workspace JSON -> frontend/data/dashboard.json
  serve        the unified Web Studio + REST API server (src/traffic_conflict/server/api_server.py) starts on
               port 8000 (or the next free port); in full mode it opens immediately on previous data while the
               rebuild runs underneath, then runs the pytest suite last.

  Main Web Studio + video upload: http://localhost:8000

Usage:  python run_all.py              full rebuild + serve (slow: simulation and training)
        python run_all.py --quick      only build what is missing (requires only gbm.joblib), then serve
Other:  --skip-tests --port N --no-browser --setup-only --retrain
Press Ctrl+C to stop.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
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
WEIGHTS = ROOT / "models/detector/yolo26s.pt"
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
    if WEIGHTS.exists() and (ROOT / "models/detector/yolo26n.pt").exists():
        print("YOLO26 weights: present")
        return
    step("Downloading YOLO26 weights (internet needed)")
    if not run([sys.executable, "scripts/download_weights.py", "--all"], "downloading YOLO26 weights", check=False):
        print("[WARNING] Could not download YOLO26 weights; live/offline video inference requires cached weights.")


# --------------------------------------------------------------------------- 4. risk model (+ simulation data)
def model_loads() -> bool:
    if not MODEL.exists():
        return False
    res = subprocess.run([sys.executable, "-c",
                          "import sys; sys.path.insert(0, 'src');"
                          "from traffic_conflict.risk.scorer import MLScorer;"
                          "MLScorer.load(sys.argv[1])", str(MODEL)],      # path as data: quotes are safe
                         cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        last = (res.stderr.strip().splitlines() or ["unknown error"])[-1]
        if "UntrustedModel" in last:      # deliberately refused, not broken: retraining would replace it
            sys.exit(last.split("UntrustedModel: ", 1)[-1])
        print(f"risk model: present but cannot be loaded ({last})")
    return res.returncode == 0


def ensure_model(retrain: bool) -> None:
    if not retrain and model_loads():
        print("risk model: OK (models/risk/gbm.joblib)")
        return
    if not any(FEATURES.glob("*.parquet")):
        if not any(TRAJ.glob("*.csv")):
            step("Running the SUMO simulation scenarios (first time only, this takes a while)")
            run([sys.executable, "scripts/build_scenarios.py"], "building SUMO scenarios")
            run([sys.executable, "scripts/run_all_scenarios.py", "--split", "train", "val", "test"],
                "running SUMO scenarios")
        if not any(TRAJ.glob("highway_cutin_*.csv")) or not any(TRAJ.glob("arterial_cross_*.csv")):
            step("Building multi-topology extra scenarios (highway, rural, mixed-VRU arterial)")
            run([sys.executable, "scripts/build_extra_scenarios.py", "--simulate", "--with-vru", "--end", "300"],
                "building multi-topology extra scenarios", check=False)
        step("Building the training dataset")
        run([sys.executable, "scripts/build_dataset.py", "--include-extra"], "building the dataset")
    step("Training the primary risk model (models/risk/gbm.joblib)")
    if MODEL.exists():
        # timestamped copies: a later retrain never overwrites an earlier backup, and the model stays in
        # place if training fails
        keep_previous_model(MODEL)
    run([sys.executable, "scripts/train_risk.py", "--label", "label_ssm", "--include-extra", "--out", str(MODEL)],
        "training the risk model")


# --------------------------------------------------------------------------- 5. dashboard data
def ensure_dashboard() -> None:
    if DASHBOARD.exists():
        print("dashboard data: present")
        return
    step("Exporting Studio configuration and evaluation evidence")
    run([sys.executable, "scripts/export_dashboard_data.py"], "exporting dashboard data")


# --------------------------------------------------------------------------- full pipeline
def keep_previous_model(model: Path) -> None:
    """Copy a model and its metadata aside before a training run overwrites them."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for source in (model, model.with_suffix(".json")):
        if source.exists():
            backup = source.with_name(f"{source.stem}_previous_{stamp}{source.suffix}")
            shutil.copy2(source, backup)
            print(f"previous {source.name} kept as {backup.name}")


def full_pipeline() -> list[tuple[str, float, bool]]:
    """Rebuild everything from the simulation up. Returns (step, seconds, ok) for the summary."""
    py = sys.executable
    keep_previous_model(MODEL)
    keep_previous_model(MODEL.with_name("gbm_ttc.joblib"))
    steps = [  # (title, command, fatal)
        ("Build SUMO scenarios", [py, "scripts/build_scenarios.py"], True),
        ("Run all simulations (train/val/test)",
         [py, "scripts/run_all_scenarios.py", "--split", "train", "val", "test", "--force"], True),
        ("Build multi-topology extra scenarios", [py, "scripts/build_extra_scenarios.py", "--simulate", "--with-vru"], False),
        ("Build training dataset", [py, "scripts/build_dataset.py", "--include-extra"], True),
        ("Train primary risk model (SUMO label)", [py, "scripts/train_risk.py", "--label", "label_ssm", "--include-extra"], True),
        ("Train TTC comparison model",
         [py, "scripts/train_risk.py", "--label", "label", "--include-extra", "--out", "models/risk/gbm_ttc.joblib"], False),
        ("Evaluate", [py, "scripts/evaluate.py", "--include-extra"], False),
        ("Compare models", [py, "scripts/compare_models.py"], False),
        ("Evaluate benchmark", [py, "scripts/evaluate_benchmark.py"], False),
        ("Make figures", [py, "scripts/make_figures.py"], False),
        ("Export dashboard data", [py, "scripts/export_dashboard_data.py"], True),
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
    ap.add_argument("--port", type=int, default=8000, help="preferred web port (default 8000)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--setup-only", action="store_true", help="do the setup steps and exit")
    ap.add_argument("--retrain", action="store_true", help="(with --quick) retrain the risk model even if it loads")
    ap.add_argument("--quick", action="store_true", help="skip the full rebuild: only build what is missing")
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
