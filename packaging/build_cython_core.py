"""Compile core RF/EM algorithm modules to native Windows x64 .pyd binaries via Cython.

This script builds an isolated staging tree (default: ``build_pkg/cython_stage``)
without touching any source files in the git working tree:

1. Copies ``backend/run_server.py``, ``backend/app/``, and ``bridge_em/`` into ``stage_dir``.
2. Compiles every protected algorithm module in:
   - ``app/core/*.py`` (excluding ``__init__.py``)
   - ``app/services/*.py`` (excluding ``__init__.py``)
   - ``bridge_em/*.py`` (excluding ``__init__.py``, ``aedt_worker.py``, ``server.py``)
   into optimized native x64 ``.cp312-win_amd64.pyd`` extensions (with docstrings and
   embedded signatures stripped).
3. Removes the original ``.py`` and generated ``.c`` files for every compiled module from
   ``stage_dir`` so PyInstaller can ONLY bundle native machine code.
4. Writes ``cython_manifest.json`` and runs a clean subprocess smoke verification.
5. Also provides ``--audit-bundle <exe_path>`` to inspect a finished PyInstaller executable's
   ``PYZ-00.pyz`` archive and ``_internal/`` directory and assert ZERO ``.pyc`` or ``.py``
   leaks of protected modules.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
BRIDGE_EM_DIR = REPO_ROOT / "bridge_em"

PROTECTED_PACKAGE_RULES: list[tuple[str, set[str]]] = [
    ("app/core", {"__init__.py"}),
    ("app/services", {"__init__.py"}),
    ("bridge_em", {"__init__.py", "aedt_worker.py", "server.py"}),
]


def _copy_tree_clean(src: Path, dst: Path) -> None:
    def _ignore(_directory: str, names: list[str]) -> set[str]:
        return {
            n
            for n in names
            if n == "__pycache__" or n.endswith((".pyc", ".pyo", ".pyd", ".c"))
        }

    shutil.copytree(src, dst, ignore=_ignore, dirs_exist_ok=True)


def _discover_targets(stage_dir: Path) -> list[tuple[str, Path]]:
    """Return sorted list of ``(dotted_module_name, relative_py_path)`` to compile."""
    targets: list[tuple[str, Path]] = []
    for rel_pkg, excluded in PROTECTED_PACKAGE_RULES:
        pkg_dir = stage_dir / rel_pkg
        if not pkg_dir.is_dir():
            raise FileNotFoundError(f"Expected package directory missing in stage: {pkg_dir}")
        pkg_dotted = rel_pkg.replace("/", ".")
        for py_file in sorted(pkg_dir.glob("*.py")):
            if py_file.name in excluded:
                continue
            mod_name = f"{pkg_dotted}.{py_file.stem}"
            rel_path = py_file.relative_to(stage_dir)
            targets.append((mod_name, rel_path))
    return targets


def _extract_third_party_imports(source_files: list[Path], excluded_prefixes: tuple[str, ...] = ("app", "bridge_em")) -> list[str]:
    """AST-scan Python sources before Cythonization so PyInstaller bundles every dependency
    that compiled .pyd extensions import at runtime (e.g. scipy.signal, scipy.optimize)."""
    candidates: set[str] = set()
    for src in source_files:
        try:
            tree = ast.parse(src.read_text(encoding="utf-8-sig"), filename=str(src))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    candidates.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                candidates.add(node.module)
                for alias in node.names:
                    if alias.name != "*":
                        candidates.add(f"{node.module}.{alias.name}")

    resolved: set[str] = set()
    for mod in sorted(candidates):
        top = mod.split(".", 1)[0]
        if top in excluded_prefixes:
            continue
        # Only add modules/submodules that actually exist in the current Python environment
        # (filters out attribute names like `scipy.optimize.least_squares` and optional pkgs like `win32com`)
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is not None:
            resolved.add(mod)
    return sorted(resolved)


def _discover_repo_source_files() -> list[Path]:
    """Return all repo-tree .py files matching PROTECTED_PACKAGE_RULES."""
    files: list[Path] = []
    for rel_pkg, excluded in PROTECTED_PACKAGE_RULES:
        src_dir = (BACKEND_DIR / rel_pkg) if rel_pkg.startswith("app/") else (REPO_ROOT / rel_pkg)
        for py_file in sorted(src_dir.glob("*.py")):
            if py_file.name not in excluded:
                files.append(py_file)
    return files


def build_cython_stage(stage_dir: Path, jobs: int, clean: bool, run_smoke: bool) -> Path:
    from Cython.Build import cythonize
    from Cython.Compiler import Options as CythonOptions
    from setuptools import Extension, setup

    # Strip Python docstrings from compiled native .pyd extensions (anti-RE)
    CythonOptions.docstrings = False

    t0 = time.perf_counter()
    stage_dir = stage_dir.resolve()
    if clean and stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage clean copies of VERSION, backend/run_server.py, backend/app, bridge_em
    version_src = REPO_ROOT / "VERSION"
    if version_src.is_file():
        shutil.copy2(version_src, stage_dir / "VERSION")
    shutil.copy2(BACKEND_DIR / "run_server.py", stage_dir / "run_server.py")
    _copy_tree_clean(BACKEND_DIR / "app", stage_dir / "app")
    _copy_tree_clean(BRIDGE_EM_DIR, stage_dir / "bridge_em")

    targets = _discover_targets(stage_dir)
    if not targets:
        raise RuntimeError("No target Python modules discovered for Cython compilation.")

    # Harvest all runtime imports from the plain .py sources BEFORE replacing them with .pyd
    extracted_imports = _extract_third_party_imports([stage_dir / rel for _, rel in targets])

    print(
        f"[cython] Compiling {len(targets)} core RF/EM modules in {stage_dir} (jobs={jobs})...",
        flush=True,
    )

    # When vcvars64.bat is already imported on Windows (e.g. VS 2022/2026),
    # tell setuptools/distutils to use the active SDK environment directly.
    if os.name == "nt" and shutil.which("cl.exe"):
        os.environ.setdefault("DISTUTILS_USE_SDK", "1")
        os.environ.setdefault("MSSdk", "1")

    # On Windows MSVC, disable whole-program /GL + /LTCG (which balloons compile time on large
    # generated Cython C files) and use /O1 for compact, fast-compiling native x64 machine code.
    extra_compile_args = ["/O1", "/GL-", "/DNDEBUG"] if os.name == "nt" else ["-O2", "-DNDEBUG"]
    extra_link_args = ["/LTCG:OFF"] if os.name == "nt" else []
    extensions = [
        Extension(
            name=mod_name,
            sources=[rel_path.as_posix()],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
        for mod_name, rel_path in targets
    ]

    build_temp = stage_dir.parent / "cython_build_tmp"
    if clean and build_temp.exists():
        shutil.rmtree(build_temp, ignore_errors=True)
    build_temp.mkdir(parents=True, exist_ok=True)

    prev_cwd = Path.cwd()
    os.chdir(stage_dir)
    try:
        ext_modules = cythonize(
            extensions,
            nthreads=0,
            quiet=True,
            compiler_directives={
                "language_level": "3",
                "annotation_typing": False,
                "infer_types": False,
                "cpow": True,
                "embedsignature": False,
                "binding": True,
                "always_allow_keywords": True,
            },
        )
        core_ver = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip() if (REPO_ROOT / "VERSION").is_file() else "0.3.0"
        setup(
            name="rf_filter_designer_core",
            version=core_ver,
            ext_modules=ext_modules,
            script_args=[
                "build_ext",
                "--inplace",
                f"--parallel={max(1, jobs)}",
                f"--build-temp={build_temp}",
            ],
        )
    finally:
        os.chdir(prev_cwd)

    # 2. Verify every compiled .pyd exists and remove original .py + generated .c files
    pyd_rel_paths: list[str] = []
    compiled_modules: list[str] = []
    for mod_name, rel_path in targets:
        py_abs = stage_dir / rel_path
        c_abs = py_abs.with_suffix(".c")
        matches = sorted(py_abs.parent.glob(f"{py_abs.stem}.*.pyd")) + sorted(
            py_abs.parent.glob(f"{py_abs.stem}.*.so")
        )
        if not matches:
            raise RuntimeError(f"Expected compiled extension missing for {mod_name} in {py_abs.parent}")
        pyd_file = matches[0]
        pyd_rel_paths.append(pyd_file.relative_to(stage_dir).as_posix())
        compiled_modules.append(mod_name)

        py_abs.unlink(missing_ok=True)
        c_abs.unlink(missing_ok=True)

    # Clean leftover build temp, setuptools build/ dir, and any stray MSVC import libs inside stage
    shutil.rmtree(build_temp, ignore_errors=True)
    shutil.rmtree(stage_dir / "build", ignore_errors=True)
    for stray in stage_dir.rglob("*"):
        if stray.is_file() and stray.suffix.lower() in {".c", ".obj", ".exp", ".lib", ".pdb"}:
            stray.unlink(missing_ok=True)

    manifest_path = stage_dir / "cython_manifest.json"
    manifest = {
        "compiled_count": len(compiled_modules),
        "compiled_modules": sorted(compiled_modules),
        "extracted_imports": extracted_imports,
        "pyd_files": sorted(pyd_rel_paths),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[cython] Compiled {len(compiled_modules)} native modules in {manifest['elapsed_s']}s "
        f"-> {manifest_path}",
        flush=True,
    )

    if run_smoke:
        _smoke_test_stage(stage_dir, manifest["compiled_modules"])

    return manifest_path


def _smoke_test_stage(stage_dir: Path, compiled_modules: list[str]) -> None:
    """Import compiled modules in a clean subprocess and verify synthesis + 3D preview."""
    probe_code = r"""
import importlib
import json
import os
import sys
from pathlib import Path

stage = Path(os.environ["RF_CYTHON_SMOKE_STAGE"]).resolve()
# Ensure ONLY stage_dir (plus stdlib/site-packages) is searched, never backend/ or repo root
sys.path = [str(stage)] + [p for p in sys.path if Path(p).resolve() not in {stage.parent, stage.parent.parent}]

key_modules = [
    "app.core.synth",
    "app.core.cme",
    "app.core.opt",
    "app.core.dimension",
    "app.core.dimension_planar",
    "app.core.dimension_waveguide",
    "app.services.aedt_worker_client",
    "app.services.design_report",
    "app.services.hfss_auto_asm",
    "app.services.logging_config",
    "app.services.planar_asm",
    "app.services.scpi_vna",
    "bridge_em.geometry_3d",
    "bridge_em.aedt_discovery",
]
for mod_name in key_modules:
    mod = importlib.import_module(mod_name)
    fpath = str(getattr(mod, "__file__", ""))
    if not fpath.lower().endswith((".pyd", ".so")):
        raise AssertionError(f"{mod_name} did not load from compiled binary: {fpath}")
    if getattr(mod, "__doc__", None):
        raise AssertionError(f"{mod_name} still carries module docstring!")

# Verify FastAPI app & core computations run identically on compiled .pyd
from fastapi.testclient import TestClient
from app.main import app as fastapi_app

client = TestClient(fastapi_app)
synth_resp = client.post(
    "/api/v1/synth/matrix",
    json={
        "spec": {
            "order": 4,
            "return_loss_db": 20.0,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "topology": "box",
            "transmission_zeros": [{"real": 0.0, "imag": 1.5}],
        }
    },
)
assert synth_resp.status_code == 200 and synth_resp.json()["ok"], synth_resp.text
matrix = synth_resp.json()["data"]["matrix"]["matrix"]

geom_resp = client.post(
    "/api/v1/em/geometry/preview",
    json={
        "filter_kind": "coaxial_cavity",
        "center_freq_mhz": 2400.0,
        "bandwidth_mhz": 100.0,
        "order": 4,
        "matrix": matrix,
    },
)
assert geom_resp.status_code == 200 and geom_resp.json()["ok"], geom_resp.text
parts = geom_resp.json()["data"]["parts"]
assert len(parts) >= 20, f"Unexpected 3D parts count: {len(parts)}"

diag_resp = client.get("/api/v1/diagnostics/bundle")
assert diag_resp.status_code == 200 and diag_resp.json()["ok"], diag_resp.text

rep_resp = client.post(
    "/api/v1/report/design-review",
    json={
        "project_name": "CythonSmoke",
        "filter_kind": "coaxial_cavity",
        "spec": {"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "return_loss_db": 20.0},
        "matrix": matrix,
    },
)
assert rep_resp.status_code == 200 and "<svg " in rep_resp.json()["data"]["html"], rep_resp.text
print(json.dumps({"ok": True, "checked_pyds": len(key_modules), "parts": len(parts)}))
"""
    env = os.environ.copy()
    env["RF_CYTHON_SMOKE_STAGE"] = str(stage_dir)
    env["RF_BUNDLE_ROOT"] = str(stage_dir)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(stage_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Cython stage smoke test failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    print(f"[cython] Stage smoke test PASS ({len(compiled_modules)} compiled): {proc.stdout.strip()}")


def audit_pyinstaller_bundle(exe_path: Path, manifest_path: Path) -> None:
    """Verify frozen PyInstaller bundle has ZERO .pyc/.py leaks for compiled modules."""
    from PyInstaller.archive.readers import CArchiveReader

    exe_path = exe_path.resolve()
    bundle_dir = exe_path.parent
    internal_dir = bundle_dir / "_internal"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    compiled_modules: list[str] = manifest["compiled_modules"]

    # 1. Inspect embedded PYZ-00.pyz inside the PyInstaller bootloader EXE
    carch = CArchiveReader(str(exe_path))
    pyz_entries = [name for name in carch.toc if name.endswith(".pyz")]
    if not pyz_entries:
        raise RuntimeError(f"No embedded PYZ archive found inside {exe_path}")

    leaked_pyc: list[str] = []
    for pyz_name in pyz_entries:
        pyz = carch.open_embedded_archive(pyz_name)
        toc_keys = set(pyz.toc.keys())
        for mod in compiled_modules:
            if mod in toc_keys:
                leaked_pyc.append(f"{pyz_name}:{mod}")
    if leaked_pyc:
        raise AssertionError(
            f"ANTI-RE AUDIT FAILED: {len(leaked_pyc)} protected modules leaked as .pyc "
            f"into PYZ archive: {leaked_pyc[:10]}"
        )

    # 2. Verify every protected module exists as a native .pyd under _internal/
    missing_pyd: list[str] = []
    for mod in compiled_modules:
        parts = mod.split(".")
        mod_dir = internal_dir.joinpath(*parts[:-1])
        stem = parts[-1]
        found = list(mod_dir.glob(f"{stem}*.pyd")) + list(mod_dir.glob(f"{stem}*.so"))
        if not found:
            missing_pyd.append(mod)
    if missing_pyd:
        raise AssertionError(
            f"ANTI-RE AUDIT FAILED: {len(missing_pyd)} compiled .pyd binaries missing "
            f"under {internal_dir}: {missing_pyd[:10]}"
        )

    # 3. Verify ZERO stray .py files exist under _internal/app/core, _internal/app/services,
    #    or _internal/bridge_em (except Ansys external bridge_em/aedt_worker.py)
    leaked_py: list[str] = []
    for rel_pkg, excluded in PROTECTED_PACKAGE_RULES:
        pkg_dir = internal_dir / rel_pkg
        if not pkg_dir.is_dir():
            continue
        for py_file in pkg_dir.glob("*.py"):
            if py_file.name not in excluded:
                leaked_py.append(str(py_file.relative_to(bundle_dir)))
    if leaked_py:
        raise AssertionError(
            f"ANTI-RE AUDIT FAILED: {len(leaked_py)} plain .py sources found in bundle: {leaked_py[:10]}"
        )

    print(
        f"[PASS] Anti-RE PYZ audit OK for {exe_path.name}: "
        f"{len(compiled_modules)}/{len(compiled_modules)} native .pyd binaries verified, "
        f"0 .pyc leaks in PYZ, 0 protected .py sources exposed."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & audit Cython native core extensions.")
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=REPO_ROOT / "build_pkg" / "cython_stage",
        help="Isolated staging directory for Cython compilation.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 4, 8),
        help="Parallel compiler jobs.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not wipe stage-dir before copying/compiling.",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip subprocess import & synthesis smoke test.",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Only run smoke verification against an existing stage-dir.",
    )
    parser.add_argument(
        "--refresh-manifest-imports",
        action="store_true",
        help="Refresh extracted_imports in an existing cython_manifest.json from repo sources.",
    )
    parser.add_argument(
        "--verify-stage",
        action="store_true",
        help="Verify that an existing Cython stage matches current repo modules and is up to date.",
    )
    parser.add_argument(
        "--audit-bundle",
        type=Path,
        default=None,
        help="Audit an existing PyInstaller executable instead of compiling.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to cython_manifest.json (used with --audit-bundle).",
    )
    args = parser.parse_args()

    if args.audit_bundle is not None:
        manifest_path = args.manifest or (args.stage_dir / "cython_manifest.json")
        audit_pyinstaller_bundle(args.audit_bundle, manifest_path)
        return 0

    if args.verify_stage:
        stage_dir = args.stage_dir.resolve()
        manifest_path = args.manifest or (stage_dir / "cython_manifest.json")
        if not manifest_path.is_file():
            print(f"[cython] Stage manifest missing: {manifest_path}", file=sys.stderr)
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_mods = set(manifest.get("compiled_modules") or [])
        repo_sources = _discover_repo_source_files()
        expected_mods: dict[str, Path] = {}
        for src_p in repo_sources:
            try:
                rel = src_p.resolve().relative_to(BACKEND_DIR.resolve())
                if rel.parts[0] == "app" and rel.parts[1] in ("core", "services"):
                    mod = ".".join(rel.with_suffix("").parts)
                    if not mod.endswith(".__init__"):
                        expected_mods[mod] = src_p
            except ValueError:
                try:
                    rel = src_p.resolve().relative_to(REPO_ROOT.resolve())
                    if rel.parts[0] == "bridge_em" and rel.name != "aedt_worker.py":
                        mod = ".".join(rel.with_suffix("").parts)
                        if not mod.endswith(".__init__"):
                            expected_mods[mod] = src_p
                except ValueError:
                    pass
        missing = sorted(set(expected_mods) - manifest_mods)
        if missing:
            print(f"[cython] Stage drift: {len(missing)} new modules not compiled: {missing[:10]}", file=sys.stderr)
            return 1
        for mod, src_p in expected_mods.items():
            parts = mod.split(".")
            parent = stage_dir.joinpath(*parts[:-1])
            bins = list(parent.glob(f"{parts[-1]}.*.pyd")) + list(parent.glob(f"{parts[-1]}.*.so"))
            if not bins:
                print(f"[cython] Missing compiled binary for {mod} in {parent}", file=sys.stderr)
                return 1
            if max(b.stat().st_mtime for b in bins) < src_p.stat().st_mtime:
                print(f"[cython] Stale binary for {mod} (source modified after build)", file=sys.stderr)
                return 1
        print(f"[cython] Stage verified fresh ({len(manifest_mods)} compiled modules).")
        return 0

    if args.refresh_manifest_imports:
        manifest_path = args.manifest or (args.stage_dir / "cython_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        extracted = _extract_third_party_imports(_discover_repo_source_files())
        manifest["extracted_imports"] = extracted
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[cython] Refreshed {len(extracted)} extracted runtime imports in {manifest_path}")
        return 0

    if args.smoke_only:
        manifest_path = args.manifest or (args.stage_dir / "cython_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _smoke_test_stage(args.stage_dir.resolve(), manifest["compiled_modules"])
        return 0

    build_cython_stage(
        stage_dir=args.stage_dir,
        jobs=args.jobs,
        clean=not args.no_clean,
        run_smoke=not args.skip_smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
