"""Local EM Solver & Ansys AEDT/HFSS Installation Discovery Utilities (P2-2).

Decoupled from script generation and job execution inside ``bridge_em/solvers.py`` so
lightweight callers (``com_slot.py``, health checks, UI solver probes) can query local
AEDT / open-source EM tooling without pulling in the full script-generation monolith.
Re-exported cleanly from ``bridge_em/solvers.py`` for 100% backwards compatibility.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

_DISCOVERY_CACHE_LOCK = threading.Lock()
_DISCOVERY_CACHE_TTL_SEC = 15.0
_DISCOVERY_CACHE: tuple[float, tuple[tuple[str, str], ...], list[dict[str, Any]]] | None = None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


ALLOWED_HFSS_EXES = frozenset({"ansysedt.exe", "ansysedtng.exe", "hfss.exe"})


def is_legacy_hfss_exe(exe_path: Path) -> bool:
    """Return True when executable is standalone legacy Ansoft/ANSYS HFSS (v11–v15 hfss.exe)."""
    return exe_path.name.lower() == "hfss.exe"


def infer_legacy_hfss_major(exe_path: Path, version: str | None = None) -> int | None:
    """Infer legacy HFSS major version (e.g. 11, 12, 13, 14, 15) from version label or closest install dir."""
    candidates = [str(version or ""), *reversed(exe_path.parts)]
    for text in candidates:
        m = re.search(r"hfss[\s_.-]*(\d{2})(?:\.\d+)?", text, flags=re.IGNORECASE)
        if m:
            maj = int(m.group(1))
            if 9 <= maj <= 15:
                return maj
    return None


def validate_aedt_exe_path(raw_path: str) -> Path:
    """Validate a user-supplied Ansys AEDT / legacy HFSS executable path.

    Permits modern AEDT (``ansysedt.exe`` / ``ansysedtng.exe``) AND legacy standalone
    Ansoft/ANSYS HFSS 11–15 (``hfss.exe``), while rejecting arbitrary executables.
    """
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        raise ValueError("HFSS / AEDT 可执行文件路径不能为空。")
    if any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        raise ValueError("HFSS / AEDT 可执行文件路径包含非法控制字符。")
    if cleaned.startswith("\\\\") or cleaned.startswith("//"):
        raise ValueError("出于安全限制，不允许使用远程 UNC 网络路径作为 HFSS/AEDT 可执行文件。")
    cand = Path(cleaned)
    if cand.drive.startswith("\\\\") or cand.drive.startswith("//"):
        raise ValueError("出于安全限制，不允许使用远程 UNC 网络路径作为 HFSS/AEDT 可执行文件。")
    if cand.name.lower() not in ALLOWED_HFSS_EXES:
        raise ValueError(
            f"非法可执行文件路径：仅允许指定 ansysedt.exe 或旧版 hfss.exe（收到 '{cand.name or cleaned}'）。"
        )
    if cand.is_symlink():
        raise ValueError("出于安全限制，不允许使用符号链接作为 HFSS/AEDT 可执行文件。")
    if not cand.is_file():
        raise ValueError(f"指定的 HFSS/AEDT 路径不存在: {cand}")
    return cand.resolve()


def _is_aedt_running_win32_toolhelp() -> bool | None:
    """Fast, zero-subprocess Win32 process check via CreateToolhelp32Snapshot (never flashes CMD windows)."""
    try:
        import ctypes
        from ctypes import wintypes

        TH32CS_SNAPPROCESS = 0x00000002

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        kernel32.Process32FirstW.restype = wintypes.BOOL
        kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        kernel32.Process32NextW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        invalid_handle = ctypes.c_void_p(-1).value
        if not snap or snap == invalid_handle:
            return None
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                exe_low = entry.szExeFile.lower()
                if exe_low in ("ansysedt.exe", "hfss.exe"):
                    return True
                ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
            return False
        finally:
            kernel32.CloseHandle(snap)
    except Exception:
        return None


def is_aedt_running() -> bool:
    """Check whether modern Ansys AEDT (ansysedt.exe) or legacy HFSS 11–15 (hfss.exe) is running."""
    if os.name != "nt":
        return False
    # Fast native Win32 snapshot: <1 ms, spawns zero child processes and never flashes console windows.
    native = _is_aedt_running_win32_toolhelp()
    if native is not None:
        return native
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    for img in ("ansysedt.exe", "hfss.exe"):
        try:
            out = subprocess.check_output(
                ["tasklist", "/FI", f"IMAGENAME eq {img}", "/NH"],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                text=True,
                creationflags=creation_flags,
            )
            if img in out.lower():
                return True
        except (OSError, subprocess.SubprocessError):
            continue
    return False


def _aedt_env_signature() -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            (k.upper(), v)
            for k, v in os.environ.items()
            if v and (k.upper().startswith("ANSYSEM_ROOT") or "HFSS" in k.upper())
        )
    )


def discover_aedt_installations() -> list[dict[str, Any]]:
    """Discover all installed Ansys AEDT (2015–2026+) AND legacy standalone Ansoft/ANSYS HFSS (11–15)."""
    global _DISCOVERY_CACHE
    env_sig = _aedt_env_signature()
    now = time.monotonic()
    cached_ordered: list[dict[str, Any]] | None = None
    with _DISCOVERY_CACHE_LOCK:
        if (
            _DISCOVERY_CACHE is not None
            and (now - _DISCOVERY_CACHE[0]) < _DISCOVERY_CACHE_TTL_SEC
            and _DISCOVERY_CACHE[1] == env_sig
        ):
            cached_ordered = [dict(item) for item in _DISCOVERY_CACHE[2]]

    if cached_ordered is not None:
        solvers_mod = sys.modules.get("bridge_em.solvers")
        running_fn = (
            getattr(solvers_mod, "is_aedt_running", is_aedt_running)
            if solvers_mod is not None
            else is_aedt_running
        )
        running = bool(running_fn())
        for item in cached_ordered:
            item["running"] = running
        return cached_ordered

    found: dict[str, dict[str, Any]] = {}

    def _register(root_dir: Path, ver_label: str, source: str, *, legacy_hfss: bool = False) -> None:
        if legacy_hfss:
            candidates = [
                root_dir / "hfss.exe",
                root_dir / "Win64" / "hfss.exe",
                root_dir / "Win32" / "hfss.exe",
            ]
        else:
            # Modern layout: <root>/ansysedt.exe ; Legacy AEDT (2018-2021) layout: <root>/Win64/ansysedt.exe
            candidates = [root_dir / "ansysedt.exe", root_dir / "Win64" / "ansysedt.exe"]
        exe_path = next((c for c in candidates if c.is_file()), None)
        if exe_path is None:
            return
        ng_cand = None if legacy_hfss else exe_path.with_name("ansysedtng.exe")
        key = str(exe_path.resolve()).lower()
        maj = infer_legacy_hfss_major(exe_path, ver_label) if legacy_hfss else None
        if key not in found:
            found[key] = {
                "version": ver_label,
                "exe_path": str(exe_path),
                "ng_exe_path": str(ng_cand) if (ng_cand is not None and ng_cand.is_file()) else None,
                "root_dir": str(root_dir),
                "source": source,
                "is_legacy_hfss": legacy_hfss,
                "legacy_major": maj,
                "project_ext": ".hfss" if legacy_hfss else ".aedt",
                "com_prog_id": (
                    "AnsoftHfss.HfssScriptInterface"
                    if legacy_hfss
                    else (
                        f"Ansoft.ElectronicsDesktop.{ver_label}"
                        if re.match(r"^\d{4}\.\d+$", str(ver_label))
                        else "Ansoft.ElectronicsDesktop"
                    )
                ),
                "supports_ironpython": True if (not legacy_hfss or (maj is None or maj >= 13)) else False,
            }

    # 1. Authoritative ANSYSEM_ROOT* and legacy HFSS*_ROOT / ANSOFT_HFSS* environment variables
    for k, v in os.environ.items():
        if not v:
            continue
        ku = k.upper()
        if ku.startswith("ANSYSEM_ROOT"):
            code = k[len("ANSYSEM_ROOT"):].strip()
            if len(code) == 3 and code.isdigit():
                ver = f"20{code[:2]}.{code[2]}"
            else:
                ver = code or "unknown"
            _register(Path(v), ver, f"env:{k}", legacy_hfss=False)
            _register(Path(v), f"HFSS {ver}", f"env:{k}", legacy_hfss=True)
        elif re.match(r"^(ANSOFT_)?HFSS(\d{2})?(_ROOT|_DIR)?$", ku):
            m_env = re.search(r"(\d{2})", ku)
            ver = f"HFSS {m_env.group(1)}.0" if m_env else "HFSS Legacy"
            _register(Path(v), ver, f"env:{k}", legacy_hfss=True)

    # 2. Fallback scan of common Windows installation roots for modern AEDT & legacy HFSS 11–15
    aedt_scan_roots = [
        Path(r"C:\Program Files\AnsysEM"),
        Path(r"D:\Program Files\AnsysEM"),
        Path(r"E:\Program Files\AnsysEM"),
        Path(r"C:\ANSYS Inc"),
        Path(r"D:\ANSYS Inc"),
        Path(r"E:\ANSYS Inc"),
        Path(r"F:\ANSYS Inc"),
    ]
    for base in aedt_scan_roots:
        if not base.is_dir():
            continue
        try:
            for child in base.iterdir():
                if not child.is_dir():
                    continue
                name = child.name
                m_v = re.match(r"^v(\d{2})(\d)$", name, flags=re.IGNORECASE)
                if m_v:
                    ver = f"20{m_v.group(1)}.{m_v.group(2)}"
                    _register(child / "AnsysEM", ver, f"scan:{base}", legacy_hfss=False)
                    continue
                m_legacy_aedt = re.match(r"^AnsysEM(\d{2})\.(\d)$", name, flags=re.IGNORECASE)
                if m_legacy_aedt:
                    ver = f"20{m_legacy_aedt.group(1)}.{m_legacy_aedt.group(2)}"
                    _register(child, ver, f"scan:{base}", legacy_hfss=False)
                    continue
                m_hfss = re.match(r"^HFSS[\s_.-]*(\d{2})(?:\.(\d+))?$", name, flags=re.IGNORECASE)
                if m_hfss:
                    ver = f"HFSS {m_hfss.group(1)}.{m_hfss.group(2) or '0'}"
                    _register(child, ver, f"scan:{base}", legacy_hfss=True)
        except OSError:
            continue

    legacy_scan_roots = [
        Path(r"C:\Program Files\Ansoft"),
        Path(r"C:\Program Files (x86)\Ansoft"),
        Path(r"D:\Program Files\Ansoft"),
        Path(r"D:\Program Files (x86)\Ansoft"),
        Path(r"C:\Ansoft"),
        Path(r"D:\Ansoft"),
        Path(r"E:\Ansoft"),
        Path(r"F:\Ansoft"),
    ]
    for base in legacy_scan_roots:
        if not base.is_dir():
            continue
        try:
            for child in base.iterdir():
                if not child.is_dir():
                    continue
                m_hfss = re.match(r"^HFSS[\s_.-]*(\d{2})(?:\.(\d+))?$", child.name, flags=re.IGNORECASE)
                if m_hfss:
                    ver = f"HFSS {m_hfss.group(1)}.{m_hfss.group(2) or '0'}"
                    _register(child, ver, f"scan:{base}", legacy_hfss=True)
        except OSError:
            continue

    # 3. Windows Registry discovery for legacy Ansoft HFSS 11–15 (safe no-op on non-Windows)
    if os.name == "nt":
        try:
            import winreg  # type: ignore[import-not-found]

            for reg_sub in (r"SOFTWARE\Ansoft\HFSS", r"SOFTWARE\WOW6432Node\Ansoft\HFSS"):
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, reg_sub) as root_key:
                        idx = 0
                        while True:
                            try:
                                sub_name = winreg.EnumKey(root_key, idx)
                                idx += 1
                            except OSError:
                                break
                            try:
                                with winreg.OpenKey(root_key, f"{sub_name}\\Desktop") as dkey:
                                    inst_dir, _ = winreg.QueryValueEx(dkey, "InstallationDirectory")
                                    if inst_dir:
                                        m_r = re.search(r"(\d{2})(?:\.(\d+))?", sub_name)
                                        ver = (
                                            f"HFSS {m_r.group(1)}.{m_r.group(2) or '0'}"
                                            if m_r
                                            else f"HFSS {sub_name}"
                                        )
                                        _register(Path(str(inst_dir)), ver, f"reg:{reg_sub}", legacy_hfss=True)
                            except OSError:
                                continue
                except OSError:
                    continue
        except Exception:
            pass

    def _sort_key(item: dict[str, Any]) -> tuple[int, int, int, str]:
        ver_str = str(item.get("version", ""))
        m = re.match(r"^(\d{4})\.(\d+)$", ver_str)
        if m:
            return (2, int(m.group(1)), int(m.group(2)), item["exe_path"])
        m_leg = re.match(r"^HFSS\s+(\d{2})(?:\.(\d+))?", ver_str, flags=re.IGNORECASE)
        if m_leg:
            return (1, int(m_leg.group(1)), int(m_leg.group(2) or 0), item["exe_path"])
        return (0, 0, 0, item["exe_path"])

    # Respect tests that monkeypatch bridge_em.solvers.is_aedt_running
    solvers_mod = sys.modules.get("bridge_em.solvers")
    running_fn = getattr(solvers_mod, "is_aedt_running", is_aedt_running) if solvers_mod is not None else is_aedt_running
    running = bool(running_fn())
    ordered = sorted(found.values(), key=_sort_key, reverse=True)
    with _DISCOVERY_CACHE_LOCK:
        _DISCOVERY_CACHE = (now, env_sig, [dict(item) for item in ordered])
    for item in ordered:
        item["running"] = running
    return ordered


_SOLVER_PROBES_CACHE: dict[str, bool] | None = None


def detect_local_solvers() -> dict[str, Any]:
    """Probe installed commercial and open-source 3D EM / CAD tools without raising errors."""
    global _SOLVER_PROBES_CACHE
    installs = discover_aedt_installations()
    aedt_versions = [item["version"] for item in installs]
    if _SOLVER_PROBES_CACHE is None:
        _SOLVER_PROBES_CACHE = {
            "pyaedt": _has_module("ansys.aedt.core") or _has_module("pyaedt"),
            "cadquery": _has_module("cadquery"),
            "gmsh": _has_module("gmsh") or shutil.which("gmsh") is not None,
            "openems": _has_module("openEMS") or shutil.which("openEMS") is not None,
            "palace": shutil.which("palace") is not None,
        }
    probes = _SOLVER_PROBES_CACHE
    return {
        "surrogate_em": {"available": True, "kind": "builtin", "note": "Dispersive 3D-physics surrogate"},
        "hfss_native": {
            "available": len(installs) > 0,
            "aedt_versions": aedt_versions,
            "installations": installs,
            "kind": "commercial",
        },
        "pyaedt": {
            "available": probes["pyaedt"],
            "aedt_versions": aedt_versions,
            "kind": "commercial",
        },
        "cadquery": {
            "available": probes["cadquery"],
            "kind": "cad",
        },
        "gmsh": {
            "available": probes["gmsh"],
            "kind": "mesher",
        },
        "openems": {
            "available": probes["openems"],
            "kind": "opensource_fdtd",
        },
        "palace": {
            "available": probes["palace"],
            "kind": "opensource_fem",
        },
    }


def find_aedt_python(aedt_exe: Path) -> Path | None:
    """Locate bundled AEDT CPython (with win32com), or fall back to host pywin32 Python for legacy HFSS 11–15."""
    cpython_root = aedt_exe.parent / "commonfiles" / "CPython"
    if cpython_root.is_dir():
        candidates: list[tuple[str, Path]] = []
        try:
            for ver_dir in cpython_root.iterdir():
                py_exe = ver_dir / "winx64" / "Release" / "python" / "python.exe"
                if py_exe.is_file():
                    candidates.append((ver_dir.name, py_exe))
        except OSError:
            candidates = []
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]
    # Legacy standalone HFSS 11–15 (hfss.exe) ships no bundled CPython; allow host Python if pywin32 is installed
    if is_legacy_hfss_exe(aedt_exe) and _has_module("win32com.client"):
        host_py = Path(sys.executable)
        if host_py.is_file():
            return host_py
    return None


def _detect_default_aedt_version() -> str:
    """Resolve installed AEDT release (e.g. ANSYSEM_ROOT261 -> '2026.1'), fallback '2026.1'."""
    installs = discover_aedt_installations()
    if installs:
        return str(installs[0]["version"])
    return "2026.1"
