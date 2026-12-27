"""Single source of truth for RF Filter Designer's application version.

Resolution order:
1. ``RF_APP_VERSION`` environment variable (set by Tauri desktop host or CI overrides).
2. Root ``VERSION`` file bundled alongside the repo or frozen PyInstaller runtime.
3. Compiled fallback constant (verified against ``VERSION`` by ``scripts/sync_version.py``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from app.runtime_paths import get_bundle_root, is_frozen_bundle

_FALLBACK_VERSION = "0.4.0"


def _read_version_file() -> str | None:
    candidates: list[Path] = [get_bundle_root() / "VERSION"]
    if is_frozen_bundle():
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir / "VERSION", exe_dir / "_internal" / "VERSION"])
    else:
        candidates.append(Path(__file__).resolve().parents[2] / "VERSION")
    for cand in candidates:
        try:
            if cand.is_file():
                raw = cand.read_text(encoding="utf-8").strip()
                if raw:
                    return raw
        except OSError:
            continue
    return None


def get_app_version() -> str:
    """Return the canonical application SemVer string (without leading 'v')."""
    env_ver = (os.environ.get("RF_APP_VERSION") or "").strip()
    if env_ver:
        return env_ver.lstrip("vV")
    file_ver = _read_version_file()
    if file_ver:
        return file_ver.lstrip("vV")
    return _FALLBACK_VERSION


APP_VERSION: str = get_app_version()
