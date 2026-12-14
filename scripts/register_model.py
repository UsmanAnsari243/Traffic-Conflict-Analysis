"""Trust a model file: record its SHA-256 in the registry, optionally making it the active model.

Model files run code when they are loaded, so only register files you created or got from a source you trust.

    python scripts/register_model.py models/risk/gbm.joblib --activate
"""

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic_conflict.models.registry import register_model  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="model file inside models/")
    ap.add_argument("--activate", action="store_true", help="use it for analysis from now on")
    ap.add_argument("--sha256", help="refuse unless the file has this SHA-256")
    args = ap.parse_args(argv)
    path = Path(args.path).resolve()
    sha = args.sha256 or hashlib.sha256(path.read_bytes()).hexdigest()
    entry = register_model(path, model_type="risk" if path.suffix == ".joblib" else "detector",
                           activate=args.activate, expected_sha256=sha)
    print(f"registered {entry['path']}  sha256 {entry['sha256']}  active={entry['is_active']}")


if __name__ == "__main__":
    main()
