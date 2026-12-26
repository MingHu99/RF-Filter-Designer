"""Synchronize or verify all project manifests against the root VERSION file.

Usage:
    python scripts/sync_version.py --check
    python scripts/sync_version.py --write
    python scripts/sync_version.py --check --expect-tag v0.3.0
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = REPO_ROOT / "VERSION"
FRONTEND_PKG = REPO_ROOT / "frontend" / "package.json"
TAURI_CONF = REPO_ROOT / "frontend" / "src-tauri" / "tauri.conf.json"
CARGO_TOML = REPO_ROOT / "frontend" / "src-tauri" / "Cargo.toml"
PYPROJECT_TOML = REPO_ROOT / "backend" / "pyproject.toml"
BACKEND_VERSION_PY = REPO_ROOT / "backend" / "app" / "version.py"

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")


def read_root_version() -> str:
    if not VERSION_FILE.is_file():
        raise FileNotFoundError(f"Root VERSION file missing: {VERSION_FILE}")
    ver = VERSION_FILE.read_text(encoding="utf-8").strip()
    if not _SEMVER_RE.match(ver):
        raise ValueError(f"Invalid SemVer in VERSION file: {ver!r}")
    return ver


def _read_json_version(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    return str(data.get("version") or "").strip()


def _write_json_version(path: Path, version: str) -> bool:
    raw = path.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'("version"\s*:\s*)"[^"]*"',
        rf'\g<1>"{version}"',
        raw,
        count=1,
    )
    if count != 1:
        raise ValueError(f"Could not locate top-level version field in {path}")
    if updated != raw:
        path.write_text(updated, encoding="utf-8")
        return True
    return False


def _read_toml_package_version(path: Path, section_header: str) -> str:
    text = path.read_text(encoding="utf-8")
    m_sec = re.search(rf"(?ms)^\[{re.escape(section_header)}\]\s*(.*?)(?:^\[|\Z)", text)
    if not m_sec:
        raise ValueError(f"Section [{section_header}] not found in {path}")
    m_ver = re.search(r'(?m)^version\s*=\s*"([^"]+)"', m_sec.group(1))
    if not m_ver:
        raise ValueError(f"version field not found under [{section_header}] in {path}")
    return m_ver.group(1).strip()


def _write_toml_package_version(path: Path, section_header: str, version: str) -> bool:
    text = path.read_text(encoding="utf-8")
    m_sec = re.search(rf"(?ms)^\[{re.escape(section_header)}\]\s*(.*?)(?:^\[|\Z)", text)
    if not m_sec:
        raise ValueError(f"Section [{section_header}] not found in {path}")
    body = m_sec.group(1)
    new_body, count = re.subn(
        r'(?m)^(version\s*=\s*)"[^"]*"',
        rf'\g<1>"{version}"',
        body,
        count=1,
    )
    if count != 1:
        raise ValueError(f"version field not found under [{section_header}] in {path}")
    updated = text[: m_sec.start(1)] + new_body + text[m_sec.end(1) :]
    if updated != text:
        path.write_text(updated, encoding="utf-8")
        return True
    return False


def _read_py_fallback_version(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(r'(?m)^_FALLBACK_VERSION\s*=\s*"([^"]+)"', text)
    if not m:
        raise ValueError(f"_FALLBACK_VERSION not found in {path}")
    return m.group(1).strip()


def _write_py_fallback_version(path: Path, version: str) -> bool:
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(?m)^(_FALLBACK_VERSION\s*=\s*)"[^"]*"',
        rf'\g<1>"{version}"',
        text,
        count=1,
    )
    if count != 1:
        raise ValueError(f"_FALLBACK_VERSION not found in {path}")
    if updated != text:
        path.write_text(updated, encoding="utf-8")
        return True
    return False


def collect_versions() -> dict[str, str]:
    return {
        "VERSION": read_root_version(),
        "frontend/package.json": _read_json_version(FRONTEND_PKG),
        "frontend/src-tauri/tauri.conf.json": _read_json_version(TAURI_CONF),
        "frontend/src-tauri/Cargo.toml": _read_toml_package_version(CARGO_TOML, "package"),
        "backend/pyproject.toml": _read_toml_package_version(PYPROJECT_TOML, "project"),
        "backend/app/version.py": _read_py_fallback_version(BACKEND_VERSION_PY),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or synchronize version strings across manifests.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify all manifests match VERSION (default).")
    mode.add_argument("--write", action="store_true", help="Write VERSION into all manifests.")
    parser.add_argument(
        "--expect-tag",
        default="",
        help="Optional git tag (e.g. v0.3.0) that must match VERSION after stripping leading 'v'.",
    )
    args = parser.parse_args()

    target = read_root_version()
    if args.write:
        changed: list[str] = []
        if _write_json_version(FRONTEND_PKG, target):
            changed.append("frontend/package.json")
        if _write_json_version(TAURI_CONF, target):
            changed.append("frontend/src-tauri/tauri.conf.json")
        if _write_toml_package_version(CARGO_TOML, "package", target):
            changed.append("frontend/src-tauri/Cargo.toml")
        if _write_toml_package_version(PYPROJECT_TOML, "project", target):
            changed.append("backend/pyproject.toml")
        if _write_py_fallback_version(BACKEND_VERSION_PY, target):
            changed.append("backend/app/version.py")
        print(f"[sync_version] Synced version {target} (updated {len(changed)} files: {changed})")
        return 0

    versions = collect_versions()
    drifted = {k: v for k, v in versions.items() if v != target}
    if args.expect_tag:
        clean_tag = args.expect_tag.strip().lstrip("vV")
        if clean_tag != target:
            drifted["git_tag"] = clean_tag

    if drifted:
        print(f"[sync_version] FAIL: expected version {target}, found mismatches:", file=sys.stderr)
        for k, v in drifted.items():
            print(f"  - {k}: {v!r}", file=sys.stderr)
        return 1

    print(f"[sync_version] PASS: all {len(versions)} manifests aligned at v{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
