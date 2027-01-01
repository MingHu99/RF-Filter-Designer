# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for RF Filter Designer (supports both Tauri sidecar and Portable EXE).

Build via:
    RF_BUILD_FLAVOR=portable pyinstaller --noconfirm packaging/rf_filter_backend.spec
    RF_BUILD_FLAVOR=sidecar  pyinstaller --noconfirm packaging/rf_filter_backend.spec

When ``RF_CYTHON_STAGE`` is set to a directory produced by ``packaging/build_cython_core.py``,
PyInstaller resolves ``app`` and ``bridge_em`` EXCLUSIVELY from that staged directory so
all protected RF/EM algorithms are bundled solely as native ``.pyd`` binaries with zero
``.pyc`` bytecode in ``PYZ-00.pyz``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

# ruff: noqa: F821  # PyInstaller injects SPECPATH/Analysis/PYZ/EXE/COLLECT into spec globals

REPO_ROOT = Path(SPECPATH).resolve().parent
BACKEND_DIR = REPO_ROOT / "backend"
BRIDGE_EM_DIR = REPO_ROOT / "bridge_em"
SOLVERS_DIR = REPO_ROOT / "solvers"
FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"
ICON_PATH = REPO_ROOT / "frontend" / "src-tauri" / "icons" / "icon.ico"

FLAVOR = os.environ.get("RF_BUILD_FLAVOR", "portable").strip().lower()
IS_PORTABLE = FLAVOR != "sidecar"
APP_NAME = "RF_Filter_Designer" if IS_PORTABLE else "rf-filter-backend"

CYTHON_STAGE_RAW = os.environ.get("RF_CYTHON_STAGE", "").strip()
CYTHON_STAGE = Path(CYTHON_STAGE_RAW).resolve() if CYTHON_STAGE_RAW else None

if CYTHON_STAGE is not None:
    if not (CYTHON_STAGE / "cython_manifest.json").is_file():
        raise FileNotFoundError(
            f"RF_CYTHON_STAGE is set to {CYTHON_STAGE}, but cython_manifest.json is missing."
        )
    _manifest = json.loads((CYTHON_STAGE / "cython_manifest.json").read_text(encoding="utf-8"))
    ENTRY_SCRIPT = CYTHON_STAGE / "run_server.py"
    PATHEX = [str(CYTHON_STAGE)]
    _stage_modules: set[str] = set(_manifest.get("compiled_modules", []))
    _stage_modules.update(_manifest.get("extracted_imports", []))
    for _pkg in ("app", "bridge_em"):
        _pkg_root = CYTHON_STAGE / _pkg
        for _f in _pkg_root.rglob("*"):
            if not _f.is_file():
                continue
            if _f.suffix == ".py":
                if _f.name == "aedt_worker.py":
                    continue
                # Keep excluded plain bridge modules (e.g. standalone bridge_em/server.py)
                # consistent with the non-Cython `_excluded_mods` set below.
                if _f.relative_to(CYTHON_STAGE).as_posix() == "bridge_em/server.py":
                    continue
                _rel = _f.relative_to(CYTHON_STAGE).with_suffix("")
                _parts = list(_rel.parts)
                if _parts[-1] == "__init__":
                    _parts = _parts[:-1]
                if _parts:
                    _stage_modules.add(".".join(_parts))
            elif _f.suffix.lower() in {".pyd", ".so"}:
                _stem = _f.name.split(".")[0]
                _rel_parts = list(_f.relative_to(CYTHON_STAGE).parent.parts) + [_stem]
                _stage_modules.add(".".join(_rel_parts))
    PACKAGE_HIDDENIMPORTS = sorted(_stage_modules)
else:
    ENTRY_SCRIPT = BACKEND_DIR / "run_server.py"
    PATHEX = [str(BACKEND_DIR), str(REPO_ROOT)]
    for _p in PATHEX:
        if _p not in sys.path:
            sys.path.insert(0, _p)
    _excluded_mods = {"bridge_em.aedt_worker", "bridge_em.server"}
    PACKAGE_HIDDENIMPORTS = sorted(
        m
        for m in set(collect_submodules("app") + collect_submodules("bridge_em"))
        if m not in _excluded_mods
    )

datas: list[tuple[str, str]] = [
    # Ansys AEDT's external CPython executes bridge_em/aedt_worker.py directly as a plain .py file
    (str(BRIDGE_EM_DIR / "aedt_worker.py"), "bridge_em"),
]
_version_file = REPO_ROOT / "VERSION"
if _version_file.is_file():
    datas.append((str(_version_file), "."))
binaries: list[tuple[str, str]] = []

# Bundle integrated native openEMS / Gmsh / Palace solvers when staged under repo solvers/
_OPENEMS_SKIP_DIRS = frozenset({"include", "ctb"})
_OPENEMS_SKIP_SUFFIXES = frozenset({".lib"})
for _solver_sub in ("openems", "gmsh", "palace"):
    _solver_path = SOLVERS_DIR / _solver_sub
    if _solver_path.is_dir():
        if _solver_sub == "openems":
            # Ship only runtime binaries/resources: skip C++ headers, CTB test binaries, and .lib import libs.
            for _f in sorted(_solver_path.rglob("*")):
                if not _f.is_file():
                    continue
                _rel = _f.relative_to(_solver_path)
                if any(_part.lower() in _OPENEMS_SKIP_DIRS for _part in _rel.parts[:-1]):
                    continue
                if _f.suffix.lower() in _OPENEMS_SKIP_SUFFIXES or _f.suffix.lower() == ".pyc":
                    continue
                _dest = (
                    f"solvers/{_solver_sub}"
                    if len(_rel.parts) == 1
                    else f"solvers/{_solver_sub}/{_rel.parent.as_posix()}"
                )
                datas.append((str(_f), _dest))
        else:
            datas.append((str(_solver_path), f"solvers/{_solver_sub}"))

# Bundle Python `gmsh` package DLLs when installed in backend/.venv
try:
    import gmsh as _gmsh_pkg  # noqa: F401

    binaries.extend(collect_dynamic_libs("gmsh"))
    _gmsh_dir = Path(_gmsh_pkg.__file__).resolve().parent
    for _dll in _gmsh_dir.glob("gmsh*.dll"):
        binaries.append((str(_dll), "."))
except Exception:
    pass

if IS_PORTABLE and (FRONTEND_DIST_DIR / "index.html").is_file():
    datas.append((str(FRONTEND_DIST_DIR), "frontend_dist"))

hiddenimports = sorted(
    set(
        [
            "uvicorn.logging",
            "socket",
            "logging.handlers",
            "html",
            "uvicorn.loops",
            "uvicorn.loops.auto",
            "uvicorn.loops.asyncio",
            "uvicorn.protocols",
            "uvicorn.protocols.http",
            "uvicorn.protocols.http.auto",
            "uvicorn.protocols.http.h11_impl",
            "uvicorn.protocols.http.httptools_impl",
            "uvicorn.protocols.websockets",
            "uvicorn.protocols.websockets.auto",
            "uvicorn.protocols.websockets.websockets_impl",
            "uvicorn.protocols.websockets.wsproto_impl",
            "uvicorn.lifespan",
            "uvicorn.lifespan.on",
            "uvicorn.lifespan.off",
            "websockets",
            "websockets.legacy",
            "websockets.legacy.server",
            "scipy.linalg.cython_blas",
            "scipy.linalg.cython_lapack",
            "scipy.sparse.csgraph._validation",
            "skrf",
            "mpmath",
            "gmsh",
        ]
        + PACKAGE_HIDDENIMPORTS
    )
)

excludes = [
    "tkinter",
    "_tkinter",
    "matplotlib",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "Cython",
    "setuptools",
    "pkg_resources",
    "pandas.tests",
    "scipy.tests",
    "numpy.tests",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=PATHEX,
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1 if CYTHON_STAGE is not None else 0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=IS_PORTABLE,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
