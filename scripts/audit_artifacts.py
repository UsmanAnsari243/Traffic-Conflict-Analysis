"""Inventory local media, models, databases, caches, and generated outputs.

This command is intentionally read-only. It never deletes, moves, hashes, or opens
the contents of artifacts; local video/model provenance must be reviewed by a
human before deciding whether an ignored file is disposable.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AREAS = {
    "raw video / input media": ("data/raw/videos",),
    "generated SUMO simulation data": ("data/raw/simulation",),
    "intermediate cache": ("data/interim",),
    "processed data / feature cache": ("data/processed",),
    "model artifact": ("models",),
    "application database / backup": ("data/backups", "data/app_state.sqlite", "data/app_state.sqlite-wal", "data/app_state.sqlite-shm"),
    "generated output": ("outputs",),
}


def git_paths(*args: str) -> set[str]:
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True
        )
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {p.decode("utf-8", errors="replace").replace("\\", "/") for p in result.stdout.split(b"\0") if p}


def artifact_category(relative_path: str) -> str:
    for category, prefixes in AREAS.items():
        if any(relative_path == prefix or relative_path.startswith(prefix + "/") for prefix in prefixes):
            return category
    return "other"


def summarize(rows: list[dict]) -> dict:
    summary = {"by_category": {}, "by_git_state": {}}
    for row in rows:
        for key, group in (("category", "by_category"), ("git_state", "by_git_state")):
            bucket = summary[group].setdefault(row[key], {"files": 0, "size_bytes": 0})
            bucket["files"] += 1
            bucket["size_bytes"] += row["size_bytes"]
    summary["total"] = {
        "files": len(rows),
        "size_bytes": sum(row["size_bytes"] for row in rows),
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--summary", action="store_true", help="print totals by category and Git state without individual paths")
    args = parser.parse_args()

    tracked = git_paths("ls-files", "-z")
    ignored = git_paths("ls-files", "--others", "--ignored", "--exclude-standard", "-z")
    candidates: set[str] = set()
    for _, prefixes in AREAS.items():
        for prefix in prefixes:
            target = ROOT / prefix
            if target.is_file():
                candidates.add(prefix)
            elif target.is_dir():
                candidates.update(p.relative_to(ROOT).as_posix() for p in target.rglob("*") if p.is_file())

    rows = []
    for relative in sorted(candidates):
        path = ROOT / relative
        state = "tracked" if relative in tracked else "ignored" if relative in ignored else "untracked"
        rows.append({
            "path": relative,
            "category": artifact_category(relative),
            "git_state": state,
            "size_bytes": path.stat().st_size,
            "provenance": "not assessed by this inventory",
        })

    totals = summarize(rows)
    if args.json:
        print(json.dumps({"read_only": True, "summary": totals, "artifacts": rows}, indent=2))
        return 0

    print("Artifact inventory (read-only; no contents opened and nothing deleted)\n")
    if args.summary:
        print(f"Total: {totals['total']['files']} files, {totals['total']['size_bytes']:,} bytes\n")
        for title, key in (("By category", "by_category"), ("By Git state", "by_git_state")):
            print(f"{title}:")
            if totals[key]:
                for name, values in sorted(totals[key].items()):
                    print(f"  {name}: {values['files']} files, {values['size_bytes']:,} bytes")
            else:
                print("  No files")
    elif not rows:
        print("No files found in the configured local artifact areas.")
    else:
        print(f"{'GIT':10} {'SIZE (bytes)':>14}  {'CATEGORY':36} PATH")
        for row in rows:
            print(f"{row['git_state']:10} {row['size_bytes']:14,d}  {row['category']:36} {row['path']}")
    print("\nIgnored does not mean dummy or safe to delete. Confirm provenance, license, purpose, and retention first.")
    print("Tracked synthetic SUMO scenarios and evaluation assets are reproducibility data; this tool does not classify them as disposable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
