"""AGPL-3.0 License & Provenance Compliance Auditor for Traffic Conflict Analysis.

Audits:
1. Installed Python packages via importlib.metadata (PEP 639 License-Expression,
   Trove Classifiers, License headers, and dist-info LICENSE files) with SPDX normalization.
2. Bundled frontend assets (ECharts Apache-2.0, Montserrat SIL OFL-1.1, zero third-party URLs).
3. Optional Rust crate manifest (`rust/tca_native/Cargo.toml`) if present.
4. Dataset manifests (`data/manifests/*.json`) and model sidecars (`models/**/*.json`) for
   license and `usage_scope` (`non_commercial_research` warns by default; fails on `--strict-commercial`).

External subprocess-only CLI tools (`eclipse-sumo`, `sumo-data`, `ffmpeg`, etc.) are
explicitly exempted from in-process linking rules.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# External CLI tools invoked only via subprocess (never linked in-process)
EXTERNAL_CLI_EXEMPT = frozenset({
    "eclipse-sumo",
    "sumo-data",
    "sumolib",
    "traci",
    "ffmpeg",
    "ffprobe",
})

# SPDX licenses compatible with linking/combining into an AGPL-3.0-or-later Python application
AGPL3_COMPATIBLE_SPDX = frozenset({
    "AGPL-3.0",
    "AGPL-3.0-ONLY",
    "AGPL-3.0-OR-LATER",
    "GPL-3.0",
    "GPL-3.0-ONLY",
    "GPL-3.0-OR-LATER",
    "GPL-2.0-OR-LATER",
    "LGPL-3.0",
    "LGPL-3.0-ONLY",
    "LGPL-3.0-OR-LATER",
    "LGPL-2.1",
    "LGPL-2.1-ONLY",
    "LGPL-2.1-OR-LATER",
    "LGPL-2.0-OR-LATER",
    "MIT",
    "MIT-0",
    "MIT-CMU",
    "MIT-OPEN-GROUP",
    "BSD",
    "BSD-1-CLAUSE",
    "BSD-2-CLAUSE",
    "BSD-3-CLAUSE",
    "BSD-3-CLAUSE-MODIFICATION",
    "APACHE-2.0",
    "ISC",
    "PSF-2.0",
    "PYTHON-2.0",
    "ZLIB",
    "BSL-1.0",
    "MPL-2.0",
    "CC0-1.0",
    "CC-BY-4.0",
    "UNLICENSE",
    "0BSD",
    "OFL-1.1",
    "HPND",
    "ARTISTIC-2.0",
    "PUBLIC-DOMAIN",
    "WTFPL",
    "LIBPNG",
    "UNICODE-3.0",
    "UNICODE-DFS-2016",
    "NCSA",
})

# Explicitly incompatible in-process runtime licenses
INCOMPATIBLE_SPDX = frozenset({
    "GPL-2.0",
    "GPL-2.0-ONLY",
    "EPL-1.0",
    "EPL-2.0",
    "PROPRIETARY",
    "COMMERCIAL",
    "SSPL-1.0",
    "UNLICENSED",
    "UNKNOWN",
})

SPDX_ALIASES: dict[str, str] = {
    "MIT": "MIT",
    "MIT LICENSE": "MIT",
    "THE MIT LICENSE": "MIT",
    "THE MIT LICENSE (MIT)": "MIT",
    "EXPAT": "MIT",
    "MIT-0": "MIT-0",
    "BSD": "BSD-3-CLAUSE",
    "BSD LICENSE": "BSD-3-CLAUSE",
    "NEW BSD LICENSE": "BSD-3-CLAUSE",
    "REVISED BSD LICENSE": "BSD-3-CLAUSE",
    "3-CLAUSE BSD LICENSE": "BSD-3-CLAUSE",
    "BSD 3-CLAUSE": "BSD-3-CLAUSE",
    "BSD 3-CLAUSE LICENSE": "BSD-3-CLAUSE",
    "BSD-3-CLAUSE": "BSD-3-CLAUSE",
    "BSD-3-CLAUSE LICENSE": "BSD-3-CLAUSE",
    "MODIFIED BSD LICENSE": "BSD-3-CLAUSE",
    "2-CLAUSE BSD LICENSE": "BSD-2-CLAUSE",
    "BSD 2-CLAUSE": "BSD-2-CLAUSE",
    "BSD 2-CLAUSE LICENSE": "BSD-2-CLAUSE",
    "BSD-2-CLAUSE": "BSD-2-CLAUSE",
    "SIMPLIFIED BSD LICENSE": "BSD-2-CLAUSE",
    "APACHE": "APACHE-2.0",
    "APACHE 2": "APACHE-2.0",
    "APACHE 2.0": "APACHE-2.0",
    "APACHE-2.0": "APACHE-2.0",
    "APACHE2": "APACHE-2.0",
    "APACHE LICENSE 2.0": "APACHE-2.0",
    "APACHE LICENSE, VERSION 2.0": "APACHE-2.0",
    "APACHE SOFTWARE LICENSE": "APACHE-2.0",
    "APACHE SOFTWARE LICENSE 2.0": "APACHE-2.0",
    "ASF 2.0": "APACHE-2.0",
    "ISC": "ISC",
    "ISC LICENSE": "ISC",
    "ISC LICENSE (ISCL)": "ISC",
    "PSF": "PSF-2.0",
    "PSFL": "PSF-2.0",
    "PSF-2.0": "PSF-2.0",
    "PYTHON SOFTWARE FOUNDATION LICENSE": "PSF-2.0",
    "PYTHON-2.0": "PSF-2.0",
    "MPL 2.0": "MPL-2.0",
    "MPL-2.0": "MPL-2.0",
    "MOZILLA PUBLIC LICENSE 2.0": "MPL-2.0",
    "MOZILLA PUBLIC LICENSE 2.0 (MPL 2.0)": "MPL-2.0",
    "AGPL-3.0": "AGPL-3.0",
    "AGPL-3.0-ONLY": "AGPL-3.0-ONLY",
    "AGPL-3.0-OR-LATER": "AGPL-3.0-OR-LATER",
    "AGPLV3": "AGPL-3.0",
    "AGPLV3+": "AGPL-3.0-OR-LATER",
    "GNU AFFERO GENERAL PUBLIC LICENSE V3": "AGPL-3.0",
    "GNU AFFERO GENERAL PUBLIC LICENSE V3 OR LATER (AGPLV3+)": "AGPL-3.0-OR-LATER",
    "GPL-3.0": "GPL-3.0",
    "GPL-3.0-ONLY": "GPL-3.0-ONLY",
    "GPL-3.0-OR-LATER": "GPL-3.0-OR-LATER",
    "GPLV3": "GPL-3.0",
    "GPLV3+": "GPL-3.0-OR-LATER",
    "GNU GENERAL PUBLIC LICENSE V3 (GPLV3)": "GPL-3.0",
    "GNU GENERAL PUBLIC LICENSE V3 OR LATER (GPLV3+)": "GPL-3.0-OR-LATER",
    "GPL-2.0": "GPL-2.0-ONLY",
    "GPL-2.0-ONLY": "GPL-2.0-ONLY",
    "GPL-2.0-OR-LATER": "GPL-2.0-OR-LATER",
    "GPLV2": "GPL-2.0-ONLY",
    "GNU GENERAL PUBLIC LICENSE V2 (GPLV2)": "GPL-2.0-ONLY",
    "GNU GENERAL PUBLIC LICENSE V2 OR LATER (GPLV2+)": "GPL-2.0-OR-LATER",
    "LGPL-3.0": "LGPL-3.0",
    "LGPL-3.0-ONLY": "LGPL-3.0-ONLY",
    "LGPL-3.0-OR-LATER": "LGPL-3.0-OR-LATER",
    "LGPL-2.1": "LGPL-2.1",
    "LGPL-2.1-ONLY": "LGPL-2.1-ONLY",
    "LGPL-2.1-OR-LATER": "LGPL-2.1-OR-LATER",
    "GNU LESSER GENERAL PUBLIC LICENSE V3 (LGPLV3)": "LGPL-3.0",
    "GNU LESSER GENERAL PUBLIC LICENSE V2 OR LATER (LGPLV2+)": "LGPL-2.1-OR-LATER",
    "CC0 1.0 UNIVERSAL (CC0 1.0) PUBLIC DOMAIN DEDICATION": "CC0-1.0",
    "CC0-1.0": "CC0-1.0",
    "CC-BY-4.0": "CC-BY-4.0",
    "UNLICENSE": "UNLICENSE",
    "THE UNLICENSE": "UNLICENSE",
    "THE UNLICENSE (UNLICENSE)": "UNLICENSE",
    "0BSD": "0BSD",
    "BSD ZERO CLAUSE LICENSE": "0BSD",
    "ZLIB": "ZLIB",
    "ZLIB/LIBPNG LICENSE": "ZLIB",
    "BSL-1.0": "BSL-1.0",
    "BOOST SOFTWARE LICENSE 1.0 (BSL-1.0)": "BSL-1.0",
    "EPL-2.0": "EPL-2.0",
    "ECLIPSE PUBLIC LICENSE 2.0 (EPL-2.0)": "EPL-2.0",
    "EPL-1.0": "EPL-1.0",
    "PROPRIETARY": "PROPRIETARY",
    "COMMERCIAL": "PROPRIETARY",
    "UNKNOWN": "UNKNOWN",
    "NONE": "UNKNOWN",
}


def normalize_spdx(raw: str | None) -> str:
    """Normalize a single license string or classifier suffix into a canonical SPDX token."""
    text = (raw or "").strip()
    if not text:
        return "UNKNOWN"
    if "::" in text:
        text = text.rsplit("::", 1)[-1].strip()
    text = re.sub(r"\s+WITH\s+[A-Za-z0-9._-]+", "", text, flags=re.IGNORECASE).strip()
    upper = re.sub(r"\s+", " ", text).upper()
    if upper in SPDX_ALIASES:
        return SPDX_ALIASES[upper]
    # Handle multi-line or descriptive license text blobs from License metadata / LICENSE files
    if len(text) > 50 or "\n" in text:
        low = text.lower()
        if "apache license" in low and "version 2.0" in low:
            return "APACHE-2.0"
        if "permission is hereby granted, free of charge" in low or "mit license" in low:
            return "MIT"
        if "redistribution and use in source and binary forms" in low:
            return "BSD-3-CLAUSE"
        if "mozilla public license" in low and "2.0" in low:
            return "MPL-2.0"
        if "gnu affero general public license" in low:
            return "AGPL-3.0"
        if "license agreement for matplotlib" in low:
            return "PSF-2.0"
        if "python software foundation" in low:
            return "PSF-2.0"
    if upper in AGPL3_COMPATIBLE_SPDX or upper in INCOMPATIBLE_SPDX:
        return upper
    return upper


def _split_top_level(expr: str, op: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    tokens = re.split(r"(\(|\)|\s+)", expr)
    for tok in tokens:
        if tok == "(":
            depth += 1
            buf.append(tok)
        elif tok == ")":
            depth = max(0, depth - 1)
            buf.append(tok)
        elif depth == 0 and tok.upper() == op:
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
        else:
            buf.append(tok)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def is_agpl_compatible(raw_expr: str | None) -> tuple[bool, str]:
    """Evaluate whether a license string or SPDX expression is compatible with AGPL-3.0."""
    expr = (raw_expr or "").strip()
    if not expr:
        return False, "UNKNOWN"

    # Strip surrounding parens
    while expr.startswith("(") and expr.endswith(")"):
        inner = expr[1:-1].strip()
        if inner.count("(") == inner.count(")"):
            expr = inner
        else:
            break

    # Composite SPDX OR (compatible if ANY branch is compatible)
    or_parts = _split_top_level(expr, "OR")
    if len(or_parts) > 1:
        norms: list[str] = []
        for p in or_parts:
            ok, norm = is_agpl_compatible(p)
            norms.append(norm)
            if ok:
                return True, " OR ".join(norms)
        return False, " OR ".join(norms)

    # Composite SPDX AND (compatible only if ALL branches are compatible)
    and_parts = _split_top_level(expr, "AND")
    if len(and_parts) > 1:
        norms = []
        all_ok = True
        for p in and_parts:
            ok, norm = is_agpl_compatible(p)
            norms.append(norm)
            if not ok:
                all_ok = False
        return all_ok, " AND ".join(norms)

    norm = normalize_spdx(expr)
    if norm in AGPL3_COMPATIBLE_SPDX:
        return True, norm
    if norm in INCOMPATIBLE_SPDX:
        return False, norm
    return False, norm


def _detect_dist_license(dist: importlib.metadata.Distribution) -> str:
    """Extract normalized license expression from a Python distribution's metadata."""
    meta = dist.metadata
    expr = (meta.get("License-Expression") or "").strip()
    if expr and expr.upper() != "UNKNOWN":
        return expr

    classifiers = [
        c for c in (meta.get_all("Classifier") or [])
        if c.startswith("License ::")
    ]
    if classifiers:
        normed = [normalize_spdx(c) for c in classifiers]
        valid = [n for n in normed if n != "UNKNOWN" and "OSI APPROVED" not in n]
        if valid:
            return " OR ".join(dict.fromkeys(valid))

    lic = (meta.get("License") or "").strip()
    if lic and lic.upper() not in ("UNKNOWN", "NONE", "LICENSE", "LICENSE.TXT", "COPYING"):
        # Handle comma/slash-separated informal multi-licenses like "MIT/Apache-2.0"
        if "\n" not in lic and len(lic) <= 120:
            return lic
        return normalize_spdx(lic)

    # Fallback: read PEP 639 License-File headers and license files inside .dist-info
    candidates = [
        "LICENSE",
        "LICENSE.txt",
        "LICENSE.md",
        "LICENSE.rst",
        "COPYING",
        "licenses/LICENSE",
        "licenses/LICENSE.txt",
        "licenses/LICENSE.md",
        "licenses/COPYING",
    ]
    for lf in meta.get_all("License-File") or []:
        lf_norm = str(lf or "").strip().replace("\\", "/")
        if lf_norm:
            candidates.extend([lf_norm, f"licenses/{Path(lf_norm).name}"])
    for dist_file in dist.files or []:
        rel_str = str(dist_file).replace("\\", "/")
        low = rel_str.lower()
        if ".dist-info/" in low and ("licen" in low or "copying" in low):
            _, _, tail = rel_str.partition(".dist-info/")
            if tail:
                candidates.append(tail)

    seen_candidates: set[str] = set()
    for fname in candidates:
        if fname in seen_candidates:
            continue
        seen_candidates.add(fname)
        try:
            txt = dist.read_text(fname)
        except Exception:  # noqa: BLE001
            txt = None
        if txt:
            norm = normalize_spdx(txt)
            if norm != "UNKNOWN":
                return norm
    return "UNKNOWN"


def audit_python_packages(
    packages: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Audit installed Python packages (or an injected [(name, license_str)] list for tests)."""
    failures: list[dict[str, str]] = []
    exempted: list[dict[str, str]] = []
    passed: list[dict[str, str]] = []

    if packages is None:
        items: list[tuple[str, str]] = []
        for dist in importlib.metadata.distributions():
            name = str(dist.metadata.get("Name") or "unknown").strip()
            items.append((name, _detect_dist_license(dist)))
    else:
        items = list(packages)

    for name, raw_lic in sorted(items, key=lambda kv: kv[0].lower()):
        norm_name = name.lower().replace("_", "-")
        if norm_name in EXTERNAL_CLI_EXEMPT:
            exempted.append({
                "name": name,
                "license": raw_lic,
                "reason": "External subprocess-only CLI tool (not linked in-process)",
            })
            continue
        ok, norm_lic = is_agpl_compatible(raw_lic)
        if ok:
            passed.append({"name": name, "license": norm_lic})
        else:
            failures.append({
                "name": name,
                "raw_license": raw_lic,
                "normalized": norm_lic,
                "reason": f"Incompatible or unknown in-process license under AGPL-3.0: {norm_lic}",
            })

    return {
        "checked_count": len(items),
        "passed_count": len(passed),
        "exempted": exempted,
        "failures": failures,
    }


def audit_frontend_assets(root: Path) -> dict[str, Any]:
    """Verify bundled frontend assets carry local licenses and zero third-party HTTP/HTTPS URLs."""
    failures: list[str] = []
    checked: list[str] = []
    frontend = root / "frontend"
    if not frontend.is_dir():
        return {"checked": [], "failures": ["Missing frontend/ directory"]}

    ofl = frontend / "assets" / "fonts" / "OFL.txt"
    if ofl.is_file() and "SIL Open Font License" in ofl.read_text(encoding="utf-8", errors="replace"):
        checked.append("frontend/assets/fonts/OFL.txt (OFL-1.1)")
    else:
        failures.append("Missing or invalid SIL Open Font License at frontend/assets/fonts/OFL.txt")

    echarts = frontend / "assets" / "vendor" / "echarts.min.js"
    if echarts.is_file():
        checked.append("frontend/assets/vendor/echarts.min.js (Apache-2.0)")
    else:
        failures.append("Missing bundled frontend/assets/vendor/echarts.min.js")

    url_re = re.compile(r"""(?:href|src)=["']https?://|url\(\s*["']?https?://|@import\s+["']https?://""", re.IGNORECASE)
    scan_files = [frontend / "index.html", *(frontend / "assets" / "css").glob("*.css")]
    for p in scan_files:
        if not p.is_file():
            continue
        checked.append(str(p.relative_to(root)))
        txt = p.read_text(encoding="utf-8", errors="replace")
        if url_re.search(txt):
            failures.append(f"Third-party external URL found in {p.relative_to(root)}")

    return {"checked": checked, "failures": failures}


def audit_rust_crate(root: Path) -> dict[str, Any]:
    """Audit optional rust/tca_native/Cargo.toml if present."""
    cargo = root / "rust" / "tca_native" / "Cargo.toml"
    if not cargo.is_file():
        return {"present": False, "failures": []}
    txt = cargo.read_text(encoding="utf-8", errors="replace")
    failures: list[str] = []
    m = re.search(r'(?m)^\s*license\s*=\s*"([^"]+)"', txt)
    if not m:
        failures.append("rust/tca_native/Cargo.toml missing explicit license field")
        lic = "UNKNOWN"
    else:
        lic = m.group(1).strip()
        ok, norm = is_agpl_compatible(lic)
        if not ok:
            failures.append(f"rust/tca_native/Cargo.toml incompatible license: {norm}")
    return {"present": True, "license": lic, "failures": failures}


def audit_manifests_and_models(root: Path, *, strict_commercial: bool = False) -> dict[str, Any]:
    """Audit data/manifests/*.json and models/**/*.json for license & usage_scope compliance."""
    warnings: list[str] = []
    failures: list[str] = []
    checked: list[dict[str, Any]] = []

    candidates: list[Path] = []
    man_dir = root / "data" / "manifests"
    if man_dir.is_dir():
        candidates.extend(sorted(man_dir.glob("*.json")))
    mod_dir = root / "models"
    if mod_dir.is_dir():
        candidates.extend(sorted(mod_dir.rglob("*.json")))

    for p in candidates:
        rel = str(p.relative_to(root))
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            failures.append(f"Malformed JSON metadata {rel}: {exc}")
            continue
        if not isinstance(data, dict):
            continue

        lic = str(data.get("license") or "").strip()
        scope = str(data.get("usage_scope") or "").strip()
        comm_allowed = data.get("commercial_use_allowed")
        checked.append({"path": rel, "license": lic or "unspecified", "usage_scope": scope or "unspecified"})

        if lic:
            ok, norm = is_agpl_compatible(lic)
            if not ok:
                failures.append(f"{rel} declares incompatible license {norm!r}")

        is_nc = scope == "non_commercial_research" or comm_allowed is False
        if is_nc:
            msg = f"{rel} carries usage_scope='non_commercial_research' (restricted to non-commercial research)"
            if strict_commercial:
                failures.append(msg)
            else:
                warnings.append(msg)

    return {"checked": checked, "warnings": warnings, "failures": failures}


def run_license_audit(
    root: Path = ROOT,
    *,
    strict_commercial: bool = False,
    packages: list[tuple[str, str]] | None = None,
    check_packages: bool = True,
) -> dict[str, Any]:
    """Execute full AGPL-3.0 compliance audit across packages, assets, Rust, and manifests/models."""
    failures: list[str] = []
    warnings: list[str] = []

    lic_file = root / "LICENSE"
    if not lic_file.is_file():
        failures.append("Missing root LICENSE file (AGPL-3.0)")
    elif "GNU AFFERO GENERAL PUBLIC LICENSE" not in lic_file.read_text(encoding="utf-8", errors="replace"):
        failures.append("Root LICENSE file does not contain GNU Affero General Public License")

    pkg_report = audit_python_packages(packages) if check_packages else {"checked_count": 0, "passed_count": 0, "exempted": [], "failures": []}
    for f in pkg_report["failures"]:
        failures.append(f"Package {f['name']}: {f['reason']}")

    fe_report = audit_frontend_assets(root)
    failures.extend(fe_report["failures"])

    rust_report = audit_rust_crate(root)
    failures.extend(rust_report["failures"])

    mm_report = audit_manifests_and_models(root, strict_commercial=strict_commercial)
    warnings.extend(mm_report["warnings"])
    failures.extend(mm_report["failures"])

    return {
        "ok": len(failures) == 0,
        "strict_commercial": bool(strict_commercial),
        "packages": pkg_report,
        "frontend": fe_report,
        "rust": rust_report,
        "manifests_and_models": mm_report,
        "warnings": warnings,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit AGPL-3.0 license & usage_scope compliance.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to audit")
    parser.add_argument(
        "--strict-commercial",
        action="store_true",
        help="Fail if any manifest or model sidecar specifies non_commercial_research",
    )
    parser.add_argument("--no-check-packages", action="store_true", help="Skip installed Python package audit")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    args = parser.parse_args(argv)

    report = run_license_audit(
        root=args.root.resolve(),
        strict_commercial=args.strict_commercial,
        check_packages=not args.no_check_packages,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[check_licenses] ok={report['ok']} "
            f"packages={report['packages']['passed_count']}/{report['packages']['checked_count']} "
            f"exempted={len(report['packages']['exempted'])} "
            f"warnings={len(report['warnings'])} failures={len(report['failures'])}"
        )
        for ex in report["packages"]["exempted"]:
            print(f"  EXEMPT {ex['name']} ({ex['license']}): {ex['reason']}")
        for w in report["warnings"]:
            print(f"  WARN   {w}")
        for f in report["failures"]:
            print(f"  FAIL   {f}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
