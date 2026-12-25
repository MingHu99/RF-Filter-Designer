"""Shared Single-Slot AEDT COM Gate & Local AEDT Python Resolver.

Prevents concurrent COM workers across coaxial ``auto_asm_manager`` and planar/SIW
``planar_asm_manager``, and provides a single source of truth for resolving Ansys AEDT's
embedded CPython interpreter (``win32com``) from installed AEDT versions or an explicit path.
"""

from __future__ import annotations

import threading
from pathlib import Path

_COM_SLOT_LOCK = threading.Lock()
_ACTIVE_COM_JOB_ID: str | None = None


def try_acquire_com_slot(job_id: str) -> str | None:
    """Atomically claim the single local AEDT COM worker slot.

    Returns ``None`` on success, or the currently holding ``job_id`` if busy.
    """
    global _ACTIVE_COM_JOB_ID
    with _COM_SLOT_LOCK:
        if _ACTIVE_COM_JOB_ID is not None and _ACTIVE_COM_JOB_ID != job_id:
            return _ACTIVE_COM_JOB_ID
        _ACTIVE_COM_JOB_ID = job_id
        return None


def release_com_slot(job_id: str) -> None:
    """Release the shared AEDT COM slot if held by ``job_id``."""
    global _ACTIVE_COM_JOB_ID
    with _COM_SLOT_LOCK:
        if _ACTIVE_COM_JOB_ID == job_id:
            _ACTIVE_COM_JOB_ID = None


def resolve_aedt_python(
    *,
    aedt_version: str | None = None,
    aedt_exe_path: str | None = None,
) -> Path:
    """Resolve Ansys AEDT's embedded CPython interpreter using decoupled ``bridge_em.aedt_discovery``."""
    from bridge_em.aedt_discovery import (
        discover_aedt_installations,
        find_aedt_python,
        validate_aedt_exe_path,
    )

    installs = discover_aedt_installations()
    chosen_exe: Path | None = None
    if aedt_exe_path and aedt_exe_path.strip():
        chosen_exe = validate_aedt_exe_path(aedt_exe_path)
    elif aedt_version:
        for inst in installs:
            if str(inst.get("version")) == str(aedt_version):
                chosen_exe = Path(inst["exe_path"])
                break
    if chosen_exe is None and installs:
        chosen_exe = Path(installs[0]["exe_path"])
    if chosen_exe is None or not chosen_exe.is_file():
        raise ValueError("未检测到本机 Ansys HFSS (ansysedt.exe)，无法启动 Auto-ASM。")
    aedt_py = find_aedt_python(chosen_exe)
    if aedt_py is None:
        raise ValueError("未检测到 Ansys 内置 CPython (win32com)，无法启动持久 COM Worker。")
    return aedt_py
