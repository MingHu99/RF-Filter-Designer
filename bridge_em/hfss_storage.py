"""Lease-safe tiered storage inspection & garbage collection for exports/hfss_jobs."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def get_hfss_jobs_root() -> Path:
    """Return writable HFSS jobs directory (supports RF_EXPORTS_DIR, RF_DATA_DIR, and frozen builds)."""
    env_exports = os.environ.get("RF_EXPORTS_DIR")
    if env_exports:
        return (Path(env_exports).resolve() / "hfss_jobs").resolve()
    env_data = os.environ.get("RF_DATA_DIR")
    if env_data:
        return (Path(env_data).resolve() / "exports" / "hfss_jobs").resolve()
    if getattr(sys, "frozen", False) or os.environ.get("RF_OFFLINE_DESKTOP") == "1":
        if os.name == "nt":
            base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "RF Filter Designer"
        else:
            base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "rf-filter-designer"
        return (base / "exports" / "hfss_jobs").resolve()
    return (Path(__file__).resolve().parents[1] / "exports" / "hfss_jobs").resolve()


HFSS_JOBS_ROOT = get_hfss_jobs_root()
LEASE_FILENAME = ".job_lease.json"
GC_LOCK_FILENAME = ".gc.lock"
DEFAULT_LEASE_STALE_SEC = 7200.0  # 2h safety cap if a process crashed without releasing


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
            )
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == STILL_ACTIVE
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via unique sibling temp file + retry replace on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        last_err: OSError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def acquire_job_lease(job_dir: Path, job_id: str, kind: str = "hfss", pid: int | None = None) -> Path:
    """Create or refresh a lease marker protecting job_dir from concurrent GC."""
    job_dir.mkdir(parents=True, exist_ok=True)
    lease_path = job_dir / LEASE_FILENAME
    now = time.time()
    payload = {
        "job_id": job_id,
        "kind": kind,
        "pid": int(pid) if pid is not None else os.getpid(),
        "started_at": now,
        "updated_at": now,
    }
    write_json_atomic(lease_path, payload)
    return lease_path


def touch_job_lease(job_dir: Path) -> None:
    lease_path = job_dir / LEASE_FILENAME
    if not lease_path.exists():
        return
    try:
        data = json.loads(lease_path.read_text(encoding="utf-8"))
        data["updated_at"] = time.time()
        data["pid"] = os.getpid()
        write_json_atomic(lease_path, data)
    except Exception:
        pass


def release_job_lease(job_dir: Path) -> None:
    lease_path = job_dir / LEASE_FILENAME
    try:
        if lease_path.exists():
            lease_path.unlink()
    except OSError:
        pass


def is_job_dir_locked(job_dir: Path, *, stale_sec: float = DEFAULT_LEASE_STALE_SEC) -> bool:
    """Return True if job_dir has an active job lease or an active AEDT .lock file."""
    if not job_dir.exists():
        return False
    # 1. Explicit AEDT lock files (e.g., Project.aedt.lock)
    try:
        for p in job_dir.iterdir():
            name_low = p.name.lower()
            if name_low.endswith(".aedt.lock") or name_low.endswith(".lock"):
                return True
    except OSError:
        return True

    # 2. Lease file check
    lease_path = job_dir / LEASE_FILENAME
    if lease_path.exists():
        try:
            data = json.loads(lease_path.read_text(encoding="utf-8"))
            pid = int(data.get("pid", 0))
            updated_at = float(data.get("updated_at", data.get("started_at", 0.0)))
            age = max(0.0, time.time() - updated_at)
            if pid > 0 and _is_pid_alive(pid):
                return True
            if age < min(120.0, stale_sec):
                # Grace window for freshly spawned subprocesses that have not updated PID yet
                return True
            # Stale crashed lease: clean up marker
            if age >= stale_sec:
                lease_path.unlink(missing_ok=True)
        except Exception:
            return True

    # 3. Check hfss_status.json / auto_asm_state.json for actively running stage/state/status
    active_states = {
        "starting",
        "launched",
        "launching",
        "initializing",
        "queued",
        "updating",
        "importing",
        "materials",
        "ports",
        "setup",
        "building",
        "analyzing",
        "solving",
        "running",
        "verifying_full",
    }
    for fname in ("hfss_status.json", "auto_asm_state.json", "planar_asm_state.json"):
        status_path = job_dir / fname
        if not status_path.exists():
            continue
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
            tokens = {
                str(st.get(k) or "").strip().lower()
                for k in ("stage", "state", "status")
            }
            if tokens & active_states:
                pid_st = int(st.get("pid") or 0)
                if pid_st > 0 and _is_pid_alive(pid_st):
                    return True
                mtime_age = max(0.0, time.time() - status_path.stat().st_mtime)
                if pid_st <= 0 and mtime_age < 900.0:
                    return True
        except Exception:
            pass
    return False


@contextmanager
def _gc_lock(base_dir: Path, timeout_s: float = 5.0) -> Iterator[bool]:
    base_dir.mkdir(parents=True, exist_ok=True)
    lock_path = base_dir / GC_LOCK_FILENAME
    deadline = time.time() + timeout_s
    acquired = False
    while time.time() < deadline:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, json.dumps({"pid": os.getpid(), "ts": time.time()}).encode("utf-8"))
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            try:
                raw = lock_path.read_text(encoding="utf-8", errors="ignore").strip()
                owner_pid = 0
                if raw.startswith("{"):
                    owner_pid = int(json.loads(raw).get("pid", 0))
                elif raw:
                    owner_pid = int(raw.split()[0])
                if owner_pid > 0 and not _is_pid_alive(owner_pid):
                    lock_path.unlink(missing_ok=True)
                    continue
            except Exception:
                pass
            time.sleep(0.05)
        except OSError:
            break
    try:
        yield acquired
    finally:
        if acquired:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def _find_aedtresults_dirs(job_dir: Path) -> list[Path]:
    out: list[Path] = []
    try:
        for p in job_dir.iterdir():
            if p.is_dir() and p.name.lower().endswith(".aedtresults"):
                out.append(p)
    except OSError:
        pass
    return out


def _classify_job_dir(job_dir: Path) -> str:
    name = job_dir.name.lower()
    if name.startswith("hfss_asm_") or name.startswith("pasm_"):
        return "asm_session"
    if name.startswith("hfss_vars_") or name.startswith("hfss_pull_"):
        return "var_pull"
    has_aedt = any(
        p.is_file() and p.name.lower().endswith(".aedt") for p in job_dir.iterdir()
    )
    if has_aedt:
        has_mesh = bool(_find_aedtresults_dirs(job_dir))
        return "full_project" if has_mesh else "geom_only_project"
    return "other"


def inspect_hfss_storage(base_dir: Path | None = None) -> dict[str, Any]:
    """Summarize disk consumption and reclaimable .aedtresults cache under exports/hfss_jobs."""
    root = Path(base_dir) if base_dir is not None else get_hfss_jobs_root()
    if not root.exists():
        return {
            "root": str(root),
            "total_size_mb": 0.0,
            "job_count": 0,
            "full_project_count": 0,
            "geom_only_count": 0,
            "var_pull_count": 0,
            "asm_session_count": 0,
            "reclaimable_mesh_mb": 0.0,
            "locked_jobs": [],
        }

    total_bytes = 0
    reclaimable_mesh_bytes = 0
    counts = {
        "full_project": 0,
        "geom_only_project": 0,
        "var_pull": 0,
        "asm_session": 0,
        "other": 0,
    }
    locked_jobs: list[str] = []

    dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    for d in dirs:
        size_b = _dir_size_bytes(d)
        total_bytes += size_b
        kind = _classify_job_dir(d)
        counts[kind] = counts.get(kind, 0) + 1
        locked = is_job_dir_locked(d)
        if locked:
            locked_jobs.append(d.name)
        else:
            for rdir in _find_aedtresults_dirs(d):
                reclaimable_mesh_bytes += _dir_size_bytes(rdir)

    return {
        "root": str(root),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "job_count": len(dirs),
        "full_project_count": counts["full_project"],
        "geom_only_count": counts["geom_only_project"],
        "var_pull_count": counts["var_pull"],
        "asm_session_count": counts["asm_session"],
        "reclaimable_mesh_mb": round(reclaimable_mesh_bytes / (1024 * 1024), 2),
        "locked_jobs": sorted(locked_jobs),
    }


def prune_hfss_jobs(
    *,
    mode: str = "policy",
    keep_full_projects: int = 3,
    keep_geom_only_projects: int = 2,
    keep_var_jobs: int = 5,
    keep_asm_sessions: int = 5,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Tiered, lease-safe garbage collector for exports/hfss_jobs.

    - Never deletes directories with an active lease, active .aedt.lock, or Windows PermissionError.
    - mode="mesh_only": strips heavy *.aedtresults caches from unlocked projects beyond keep_full_projects,
      preserving all .aedt geometry files, .s2p files, and history JSONs.
    - mode="policy": retains keep_full_projects full projects + keep_geom_only_projects mesh-stripped
      projects, keep_var_jobs recent vars/pull folders, and keep_asm_sessions ASM sessions.
    """
    root = Path(base_dir) if base_dir is not None else get_hfss_jobs_root()
    result: dict[str, Any] = {
        "mode": mode,
        "freed_mb": 0.0,
        "stripped_mesh_dirs": [],
        "deleted_dirs": [],
        "skipped_locked": [],
        "errors": [],
    }
    if not root.exists():
        return result

    with _gc_lock(root) as got_lock:
        if not got_lock:
            result["errors"].append("GC lock busy; skipped concurrent prune.")
            return result

        dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        # Sort newest first by directory mtime
        dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        freed_bytes = 0

        def _strip_mesh(d: Path) -> None:
            nonlocal freed_bytes
            if is_job_dir_locked(d):
                result["skipped_locked"].append(d.name)
                return
            for rdir in _find_aedtresults_dirs(d):
                sz = _dir_size_bytes(rdir)
                try:
                    shutil.rmtree(rdir)
                    freed_bytes += sz
                    result["stripped_mesh_dirs"].append(f"{d.name}/{rdir.name}")
                except PermissionError as exc:
                    result["skipped_locked"].append(d.name)
                    result["errors"].append(f"PermissionError stripping {rdir.name}: {exc}")
                except OSError as exc:
                    result["errors"].append(f"OSError stripping {rdir.name}: {exc}")

        def _delete_dir(d: Path) -> None:
            nonlocal freed_bytes
            if is_job_dir_locked(d):
                result["skipped_locked"].append(d.name)
                return
            sz = _dir_size_bytes(d)
            try:
                shutil.rmtree(d)
                freed_bytes += sz
                result["deleted_dirs"].append(d.name)
            except PermissionError as exc:
                result["skipped_locked"].append(d.name)
                result["errors"].append(f"PermissionError deleting {d.name}: {exc}")
            except OSError as exc:
                result["errors"].append(f"OSError deleting {d.name}: {exc}")

        project_dirs: list[Path] = []
        var_pull_dirs: list[Path] = []
        asm_dirs: list[Path] = []

        for d in dirs:
            if is_job_dir_locked(d):
                result["skipped_locked"].append(d.name)
                continue
            kind = _classify_job_dir(d)
            if kind in ("full_project", "geom_only_project"):
                project_dirs.append(d)
            elif kind == "var_pull":
                var_pull_dirs.append(d)
            elif kind == "asm_session":
                asm_dirs.append(d)

        if mode == "mesh_only":
            # Strip heavy mesh caches from all projects & ASM sessions beyond keep_full_projects
            mesh_bearers = [d for d in project_dirs + asm_dirs if _find_aedtresults_dirs(d)]
            mesh_bearers.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for idx, d in enumerate(mesh_bearers):
                if idx >= keep_full_projects:
                    _strip_mesh(d)
        else:
            # 1. Regular projects: keep_full_projects with mesh, next keep_geom_only_projects stripped, delete rest
            total_keep_proj = keep_full_projects + keep_geom_only_projects
            for idx, d in enumerate(project_dirs):
                if idx < keep_full_projects:
                    continue
                if idx < total_keep_proj:
                    _strip_mesh(d)
                else:
                    _delete_dir(d)

            # 2. Var / Pull scratch dirs: keep newest keep_var_jobs
            for idx, d in enumerate(var_pull_dirs):
                if idx >= keep_var_jobs:
                    _delete_dir(d)

            # 3. ASM sessions: keep newest keep_asm_sessions (strip mesh on older kept ones beyond keep_full_projects)
            for idx, d in enumerate(asm_dirs):
                if idx < keep_asm_sessions:
                    if idx >= keep_full_projects:
                        _strip_mesh(d)
                else:
                    _delete_dir(d)

        result["freed_mb"] = round(freed_bytes / (1024 * 1024), 2)
        result["skipped_locked"] = sorted(set(result["skipped_locked"]))
        return result
