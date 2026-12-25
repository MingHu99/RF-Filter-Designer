"""Unified runtime path resolver for dev, PyInstaller portable, and Tauri v2 desktop builds.

Rules:
- Read-only bundled resources (frontend dist, bridge_em/aedt_worker.py, source tree) live under
  ``get_bundle_root()`` (``sys._MEIPASS`` when frozen, repo root in dev).
- Writable user/runtime state (projects, exports/hfss_jobs, SQLite tasks.db, topology library)
  lives under ``get_data_root()``:
    1. Explicit ``RF_DATA_DIR`` env var (set by Tauri host or user/tests).
    2. Frozen PyInstaller portable mode (``RF_PORTABLE_MODE=1`` or sibling ``.portable`` marker):
       ``<exe_dir>/workspace_data`` when writable.
    3. Frozen / ``RF_OFFLINE_DESKTOP=1`` desktop mode:
       ``%LOCALAPPDATA%\\RF Filter Designer`` (Windows) or ``~/.local/share/rf-filter-designer``.
    4. Normal development workspace: repository root (100% backward compatible with existing dev & tests).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from pathlib import Path

_SETTINGS_LOCK = threading.Lock()


def is_frozen_bundle() -> bool:
    """Return True when running inside a PyInstaller/frozen executable."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Return the read-only bundle root containing packaged backend/bridge_em/frontend assets."""
    env_bundle = os.environ.get("RF_BUNDLE_ROOT")
    if env_bundle:
        return Path(env_bundle).resolve()
    meipass = getattr(sys, "_MEIPASS", None)
    if is_frozen_bundle() and meipass:
        return Path(meipass).resolve()
    # Dev layout: <repo_root>/backend/app/runtime_paths.py -> parents[2] == <repo_root>
    return Path(__file__).resolve().parents[2]


def _default_os_user_data_dir() -> Path:
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return (Path(local_app_data) / "RF Filter Designer").resolve()
        return (Path.home() / "AppData" / "Local" / "RF Filter Designer").resolve()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return (Path(xdg) / "rf-filter-designer").resolve()
    return (Path.home() / ".local" / "share" / "rf-filter-designer").resolve()


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write_probe_{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def get_data_root() -> Path:
    """Return the writable data root for projects, exports, and local SQLite/library caches."""
    env_data = os.environ.get("RF_DATA_DIR")
    if env_data:
        return Path(env_data).resolve()

    if is_frozen_bundle():
        exe_dir = Path(sys.executable).resolve().parent
        portable_requested = (
            os.environ.get("RF_PORTABLE_MODE") == "1"
            or (exe_dir / ".portable").exists()
        )
        if portable_requested:
            candidate = exe_dir / "workspace_data"
            if _is_writable_dir(candidate):
                return candidate.resolve()
        return _default_os_user_data_dir()

    if os.environ.get("RF_OFFLINE_DESKTOP") == "1":
        return _default_os_user_data_dir()

    return get_bundle_root()


def is_packaged_data_layout() -> bool:
    """Return True when writable state is redirected outside the dev repo tree."""
    return bool(
        os.environ.get("RF_DATA_DIR")
        or is_frozen_bundle()
        or os.environ.get("RF_OFFLINE_DESKTOP") == "1"
    )


def _read_workspace_settings_projects_dir() -> Path | None:
    """Read persisted custom projects_dir from <data_root>/workspace_settings.json if configured."""
    settings_path = get_data_root() / "workspace_settings.json"
    if not settings_path.is_file():
        return None
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        raw = str(data.get("projects_dir") or "").strip() if isinstance(data, dict) else ""
        if raw:
            return Path(raw).resolve()
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return None


def get_projects_dir() -> Path:
    """Return writable projects workspace directory (overridable via RF_PROJECTS_DIR or workspace_settings.json)."""
    env_dir = os.environ.get("RF_PROJECTS_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip()).resolve()
    saved = _read_workspace_settings_projects_dir()
    if saved is not None:
        return saved
    return (get_data_root() / "projects").resolve()


def set_projects_dir(new_dir: str | Path) -> Path:
    """Hot-switch and persist the active managed projects directory."""
    raw = str(new_dir or "").strip()
    if not raw:
        raise ValueError("工程目录路径不能为空。")
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise ValueError("工程目录路径包含非法控制字符。")
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise ValueError("不允许将工程工作区切换到远程 UNC 网络路径。")
    raw_path = Path(raw).expanduser()
    if raw_path.drive.startswith("\\\\") or raw_path.drive.startswith("//"):
        raise ValueError("不允许将工程工作区切换到远程 UNC 网络路径。")
    target = raw_path.resolve()
    if target == target.parent:
        raise ValueError(f"不允许将文件系统根目录作为工程工作区: {target}")
    if not _is_writable_dir(target):
        raise ValueError(f"目录不可写或无法创建: {target}")
    with _SETTINGS_LOCK:
        os.environ["RF_PROJECTS_DIR"] = str(target)
        try:
            data_root = get_data_root()
            data_root.mkdir(parents=True, exist_ok=True)
            settings_path = data_root / "workspace_settings.json"
            existing: dict[str, object] = {}
            if settings_path.is_file():
                try:
                    loaded = json.loads(settings_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except (OSError, json.JSONDecodeError):
                    existing = {}
            existing["projects_dir"] = str(target)
            tmp_path = settings_path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
            try:
                tmp_path.write_text(
                    json.dumps(existing, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                os.replace(tmp_path, settings_path)
            except OSError:
                tmp_path.unlink(missing_ok=True)
                raise
        except OSError:
            # In-memory RF_PROJECTS_DIR still takes effect even if settings persistence is skipped
            pass
    return target


def get_exports_dir() -> Path:
    """Return writable exports directory (overridable via RF_EXPORTS_DIR)."""
    env_dir = os.environ.get("RF_EXPORTS_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return (get_data_root() / "exports").resolve()


def get_hfss_jobs_dir() -> Path:
    """Return writable HFSS jobs directory under exports/hfss_jobs."""
    return (get_exports_dir() / "hfss_jobs").resolve()


def get_tasks_db_path() -> Path:
    """Return writable SQLite tasks.db path."""
    if is_packaged_data_layout():
        return (get_data_root() / "data" / "tasks.db").resolve()
    return (get_bundle_root() / "backend" / "data" / "tasks.db").resolve()


def get_topology_library_dir() -> Path:
    """Return writable coupling topology library directory."""
    if is_packaged_data_layout():
        return (get_data_root() / "data" / "topology_library").resolve()
    return (get_bundle_root() / "backend" / "data" / "topology_library").resolve()


def get_frontend_dist_dir() -> Path:
    """Locate prebuilt static frontend/dist directory across dev, PyInstaller, and Tauri layouts."""
    env_dist = os.environ.get("RF_FRONTEND_DIST_DIR")
    if env_dist:
        return Path(env_dist).resolve()

    bundle_root = get_bundle_root()
    candidates: list[Path] = [
        bundle_root / "frontend" / "dist",
        bundle_root / "frontend_dist",
    ]
    if is_frozen_bundle():
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend(
            [
                exe_dir / "frontend_dist",
                exe_dir / "frontend" / "dist",
            ]
        )
    for cand in candidates:
        if (cand / "index.html").is_file():
            return cand.resolve()
    return candidates[0].resolve()


def get_aedt_worker_script() -> Path:
    """Locate plain-text bridge_em/aedt_worker.py executed by Ansys AEDT's external CPython."""
    bundle_root = get_bundle_root()
    candidates: list[Path] = [
        bundle_root / "bridge_em" / "aedt_worker.py",
    ]
    if is_frozen_bundle():
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend(
            [
                exe_dir / "bridge_em" / "aedt_worker.py",
                exe_dir / "_internal" / "bridge_em" / "aedt_worker.py",
            ]
        )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return candidates[0].resolve()


def ensure_bundle_root_on_sys_path() -> Path:
    """Ensure bundle root (containing bridge_em) is importable on sys.path."""
    root = get_bundle_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root
