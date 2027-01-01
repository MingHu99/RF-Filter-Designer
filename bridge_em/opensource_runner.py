"""Local Open-Source 3D EM Solver Runner (openEMS FDTD + AWS Palace FEM / Gmsh) — Wave B2.

Provides:
  * Executable capability probing (`shutil.which` + Python `CSXCAD`/`openEMS` binding check)
  * Strict filter_kind allowlist & isolated, path-traversal/symlink-proof job workspaces
  * Thread-safe asynchronous execution of openEMS or Gmsh(MSH2)+Palace with persistent `status.json`
  * Mandatory `.s2p` output verification upon completion (never falsely marks silent no-ops completed)
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from bridge_em.geometry_3d import Filter3DModel, export_step_string
from bridge_em.hfss_scripts import build_openems_palace_bundle
from bridge_em.model_factory import build_model_from_payload
from bridge_em.primitives_3d import AnnularCylinderPrimitive3D, BoxPrimitive3D, CylinderPrimitive3D, PartMesh3D, _make_part
from bridge_em.solvers import extract_coaxial_port_planes

_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")
_VALID_FILTER_KINDS = frozenset(
    {
        "coaxial_cavity",
        "siw_cavity",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
        "waveguide_iris",
        "waveguide_circular",
        "bandstop_notch",
        "dielectric_resonator",
        "diplexer_manifold",
    }
)


def get_opensource_jobs_root() -> Path:
    """Return canonical directory storing isolated openEMS/Palace job runs (overridable via RF_OPENSOURCE_JOBS_DIR)."""
    env_dir = os.environ.get("RF_OPENSOURCE_JOBS_DIR")
    if env_dir:
        root = Path(env_dir).resolve()
    elif os.environ.get("RF_PROJECTS_DIR"):
        root = (Path(os.environ["RF_PROJECTS_DIR"]).resolve() / "_opensource_jobs").resolve()
    elif os.environ.get("RF_DATA_DIR"):
        root = (Path(os.environ["RF_DATA_DIR"]).resolve() / "projects" / "_opensource_jobs").resolve()
    elif getattr(sys, "frozen", False) or os.environ.get("RF_OFFLINE_DESKTOP") == "1":
        if os.name == "nt":
            base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "RF Filter Designer"
        else:
            base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "rf-filter-designer"
        root = (base / "projects" / "_opensource_jobs").resolve()
    else:
        repo_root = Path(__file__).resolve().parents[1]
        root = (repo_root / "projects" / "_opensource_jobs").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


_WSL_PALACE_CACHE: bool | None = None
_WSL_PALACE_CACHE_TS: float = 0.0
_WSL_PALACE_NEG_TTL_S: float = 60.0
_ACTIVE_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}
_JOB_TLS = threading.local()
_GMSH_PYTHON_LOCK = threading.Lock()


class _JobCancelledError(RuntimeError):
    """Raised internally when a user requests cancellation of a running openEMS/Palace job."""


def _terminate_wsl_palace_if_present(job_dir: Path | None) -> None:
    """Best-effort kill of an orphaned Linux palace process inside WSL2 using its recorded PID file."""
    if os.name != "nt" or job_dir is None:
        return
    pid_file = job_dir / ".palace_wsl.pid"
    if not pid_file.is_file():
        return
    try:
        raw = pid_file.read_text(encoding="utf-8", errors="ignore").strip()
        if raw.isdigit() and int(raw) > 1:
            subprocess.run(
                ["wsl", "-e", "sh", "-lc", f"kill -TERM {raw} 2>/dev/null || true; sleep 0.2; kill -KILL {raw} 2>/dev/null || true"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4.0,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except Exception:  # noqa: BLE001
        pass
    finally:
        try:
            pid_file.unlink(missing_ok=True)
        except OSError:
            pass


def _terminate_proc_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a running solver subprocess and any Windows child process tree cleanly."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4.0,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:  # noqa: BLE001
            pass
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _candidate_solver_roots() -> list[Path]:
    """Return ordered directories where bundled or user-installed solver binaries may reside."""
    roots: list[Path] = []
    env_dir = os.environ.get("RF_SOLVERS_DIR")
    if env_dir and env_dir.strip():
        roots.append(Path(env_dir.strip()).resolve())
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        roots.append((Path(meipass) / "solvers").resolve())
        exe_parent = Path(sys.executable).resolve().parent
        roots.append((exe_parent / "solvers").resolve())
        roots.append((exe_parent.parent / "solvers").resolve())
    repo_root = Path(__file__).resolve().parents[1]
    roots.append((repo_root / "solvers").resolve())
    if os.environ.get("RF_DATA_DIR"):
        roots.append((Path(os.environ["RF_DATA_DIR"]) / "solvers").resolve())
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            roots.append((Path(local_app) / "RF Filter Designer" / "solvers").resolve())
            roots.append((Path(local_app) / "com.rffilterdesigner.desktop" / "solvers").resolve())
    seen: set[Path] = set()
    unique: list[Path] = []
    for r in roots:
        if r not in seen:
            seen.add(r)
            unique.append(r)
    return unique


def _locate_solver_binary(which_name: str, rel_candidates: tuple[str, ...]) -> str | None:
    """Locate a solver executable from bundled solver directories first, then system PATH."""
    for root in _candidate_solver_roots():
        for rel in rel_candidates:
            cand = root / rel
            if cand.is_file():
                return str(cand)
    return shutil.which(which_name)


def _probe_wsl_palace(*, force: bool = False) -> bool:
    """Return True if Windows WSL2 has `palace` installed on Linux PATH (negative results expire after 60s)."""
    global _WSL_PALACE_CACHE, _WSL_PALACE_CACHE_TS
    now = time.monotonic()
    if not force and _WSL_PALACE_CACHE is not None:
        if _WSL_PALACE_CACHE or (now - _WSL_PALACE_CACHE_TS) < _WSL_PALACE_NEG_TTL_S:
            return _WSL_PALACE_CACHE
    if os.name != "nt" or shutil.which("wsl") is None:
        _WSL_PALACE_CACHE = False
        _WSL_PALACE_CACHE_TS = now
        return False
    try:
        proc = subprocess.run(
            ["wsl", "-e", "sh", "-lc", "command -v palace >/dev/null 2>&1"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.5,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _WSL_PALACE_CACHE = proc.returncode == 0
        _WSL_PALACE_CACHE_TS = now
    except Exception:  # noqa: BLE001
        _WSL_PALACE_CACHE = False
        _WSL_PALACE_CACHE_TS = now
    return _WSL_PALACE_CACHE


def _win_to_wsl_path(p: Path) -> str:
    """Convert Windows absolute path ``C:\\foo\\bar`` to WSL ``/mnt/c/foo/bar``."""
    resolved = str(p.resolve())
    if len(resolved) >= 2 and resolved[1] == ":":
        drive = resolved[0].lower()
        rest = resolved[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return resolved.replace("\\", "/")


def _load_openems_probe_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an openEMS ASCII time-domain probe file (t, val) ignoring '#' comment lines."""
    ts: list[float] = []
    vals: list[float] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("%"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            ts.append(float(parts[0]))
            vals.append(float(parts[1]))
        except ValueError:
            continue
    return np.asarray(ts, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def _dft_openems_port_pair(
    ut_path: Path,
    it_path: Path,
    f_sweep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """DFT a voltage/current probe pair using each probe's own exact Yee timestamps."""
    if not ut_path.is_file():
        return None
    tu, u_vals = _load_openems_probe_series(ut_path)
    if tu.size < 4:
        return None
    dt_u = float(np.median(np.diff(tu)))
    if not (np.isfinite(dt_u) and dt_u > 0.0):
        return None
    uf = (np.exp(-2j * np.pi * np.outer(f_sweep, tu)) * dt_u) @ u_vals
    if not it_path.is_file():
        return uf, None
    ti, i_vals = _load_openems_probe_series(it_path)
    if ti.size < 4:
        return uf, None
    dt_i = float(np.median(np.diff(ti)))
    if not (np.isfinite(dt_i) and dt_i > 0.0):
        return uf, None
    if_vec = (np.exp(-2j * np.pi * np.outer(f_sweep, ti)) * dt_i) @ i_vals
    return uf, if_vec


def _te10_impedance(f_hz: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Air-filled rectangular guide impedance for propagating TE10 power waves."""
    if not np.isfinite(cutoff_hz) or cutoff_hz <= 0 or np.any(f_hz <= cutoff_hz):
        raise ValueError("TE10 power-wave frequencies must exceed the positive waveguide cutoff.")
    return 376.730313668 / np.sqrt(1.0 - (cutoff_hz / f_hz) ** 2)


def convert_openems_probes_to_s2p(
    job_dir: Path,
    *,
    f_start_hz: float,
    f_stop_hz: float,
    num_points: int = 201,
    z0_ohm: float = 50.0,
    te10_cutoff_hz: float | None = None,
    quality_out: dict[str, Any] | None = None,
) -> Path | None:
    """Compute full multi-port Touchstone .s2p/.s3p from native openEMS.exe port probes via DFT."""
    from bridge_em.em_quality import audit_touchstone_text

    z0_val = max(1.0, float(z0_ohm))
    f_sweep = np.linspace(float(f_start_hz), float(f_stop_hz), max(11, int(num_points)))
    # Both TE10 probes are area-normalized by openEMS; the XML current weight
    # accounts for the dual grid. Equal apertures share the same power normalization.
    z_ref: float | np.ndarray = z0_val
    reference_header = f"# MHz S RI R {z0_val:g}"
    if te10_cutoff_hz is not None:
        z_ref = _te10_impedance(f_sweep, te10_cutoff_hz)
        # Touchstone 1.x has just one scalar R for the entire sweep.
        reference_header = (
            f"! TE10 modal S, cutoff {te10_cutoff_hz:.12g} Hz, R is nominal only.\n{reference_header}"
        )
    missing_probes: list[str] = []
    inferred_entries: list[str] = []
    clipped_count = 0
    raw_max_abs = 0.0

    # 1. Preferred full multi-port excitation path: port_p{exc}_ut{r} / port_p{exc}_it{r}
    exc_ports: list[int] = []
    for k in range(1, 5):
        if (job_dir / f"port_p{k}_ut{k}").is_file() and (job_dir / f"port_p{k}_it{k}").is_file():
            exc_ports.append(k)
        else:
            break
    if len(exc_ports) >= 2:
        n_ports = len(exc_ports)
        s_mat = np.zeros((f_sweep.size, n_ports, n_ports), dtype=np.complex128)
        for c_idx in exc_ports:
            exc_pair = _dft_openems_port_pair(
                job_dir / f"port_p{c_idx}_ut{c_idx}",
                job_dir / f"port_p{c_idx}_it{c_idx}",
                f_sweep,
            )
            if exc_pair is None or exc_pair[1] is None:
                return None
            uf_c, if_c = exc_pair
            u_inc_c = 0.5 * (uf_c + z_ref * if_c)
            denom_c = np.where(np.abs(u_inc_c) > 1e-18, u_inc_c, 1e-18 + 0j)
            for r_idx in exc_ports:
                resp_pair = _dft_openems_port_pair(
                    job_dir / f"port_p{c_idx}_ut{r_idx}",
                    job_dir / f"port_p{c_idx}_it{r_idx}",
                    f_sweep,
                )
                if resp_pair is None:
                    missing_probes.append(f"port_p{c_idx}_ut{r_idx}")
                    s_rc = np.zeros(f_sweep.size, dtype=np.complex128)
                else:
                    uf_r, if_r = resp_pair
                    if if_r is not None:
                        s_rc = (0.5 * (uf_r - z_ref * if_r)) / denom_c
                    else:
                        s_rc = uf_r / denom_c
                s_abs = np.abs(s_rc)
                cur_max = float(np.max(s_abs)) if s_abs.size else 0.0
                if cur_max > raw_max_abs:
                    raw_max_abs = cur_max
                over_mask = s_abs > 1.0
                clipped_count += int(np.sum(over_mask))
                s_rc = np.where(over_mask, s_rc / np.maximum(s_abs, 1e-18), s_rc)
                s_mat[:, r_idx - 1, c_idx - 1] = s_rc

        if n_ports == 3:
            lines = [
                "! openEMS native full 3-port FDTD output (multi-excitation XML solver)",
                reference_header,
            ]
            for k_f, f_hz in enumerate(f_sweep):
                s11, s12, s13 = s_mat[k_f, 0, 0], s_mat[k_f, 0, 1], s_mat[k_f, 0, 2]
                s21, s22, s23 = s_mat[k_f, 1, 0], s_mat[k_f, 1, 1], s_mat[k_f, 1, 2]
                s31, s32, s33 = s_mat[k_f, 2, 0], s_mat[k_f, 2, 1], s_mat[k_f, 2, 2]
                lines.append(
                    f"{f_hz / 1e6:.6f} {s11.real:.6e} {s11.imag:.6e} "
                    f"{s12.real:.6e} {s12.imag:.6e} {s13.real:.6e} {s13.imag:.6e}"
                )
                lines.append(
                    f"           {s21.real:.6e} {s21.imag:.6e} "
                    f"{s22.real:.6e} {s22.imag:.6e} {s23.real:.6e} {s23.imag:.6e}"
                )
                lines.append(
                    f"           {s31.real:.6e} {s31.imag:.6e} "
                    f"{s32.real:.6e} {s32.imag:.6e} {s33.real:.6e} {s33.imag:.6e}"
                )
            s3p_txt = "\n".join(lines) + "\n"
            s3p_out = job_dir / "openems_result.s3p"
            s3p_out.write_text(s3p_txt, encoding="utf-8")
            if quality_out is not None:
                quality_out.clear()
                quality_out.update(
                    audit_touchstone_text(
                        s3p_txt,
                        expected_ports=3,
                        solver="openems",
                        missing_probes=missing_probes,
                        inferred_entries=inferred_entries,
                        clipped_count=clipped_count,
                        raw_max_abs_s=raw_max_abs,
                    )
                )
            return s3p_out

        lines = [
            "! openEMS native full 2-port FDTD output (multi-excitation XML solver)",
            reference_header,
        ]
        for k_f, f_hz in enumerate(f_sweep):
            s11, s21 = s_mat[k_f, 0, 0], s_mat[k_f, 1, 0]
            s12, s22 = s_mat[k_f, 0, 1], s_mat[k_f, 1, 1]
            lines.append(
                f"{f_hz / 1e6:.6f} {s11.real:.6e} {s11.imag:.6e} {s21.real:.6e} {s21.imag:.6e} "
                f"{s12.real:.6e} {s12.imag:.6e} {s22.real:.6e} {s22.imag:.6e}"
            )
        s2p_txt = "\n".join(lines) + "\n"
        s2p_out = job_dir / "openems_result.s2p"
        s2p_out.write_text(s2p_txt, encoding="utf-8")
        if quality_out is not None:
            quality_out.clear()
            quality_out.update(
                audit_touchstone_text(
                    s2p_txt,
                    expected_ports=2,
                    solver="openems",
                    missing_probes=missing_probes,
                    inferred_entries=inferred_entries,
                    clipped_count=clipped_count,
                    raw_max_abs_s=raw_max_abs,
                )
            )
        return s2p_out

    # 2. Legacy single-port excitation fallback (port_ut1/it1 .. port_ut3/it3)
    ut1_p = job_dir / "port_ut1"
    it1_p = job_dir / "port_it1"
    ut2_p = job_dir / "port_ut2"
    it2_p = job_dir / "port_it2"
    pair1 = _dft_openems_port_pair(ut1_p, it1_p, f_sweep)
    if pair1 is None or pair1[1] is None:
        return None
    uf1, if1 = pair1

    u1_inc = 0.5 * (uf1 + z_ref * if1)
    u1_ref = 0.5 * (uf1 - z_ref * if1)
    denom = np.where(np.abs(u1_inc) > 1e-18, u1_inc, 1e-18 + 0j)
    s11 = u1_ref / denom

    pair2 = _dft_openems_port_pair(ut2_p, it2_p, f_sweep)
    if pair2 is None:
        missing_probes.append("port_ut2")
        s21 = np.zeros_like(s11)
    elif pair2[1] is not None:
        s21 = (0.5 * (pair2[0] - z_ref * pair2[1])) / denom
    else:
        s21 = pair2[0] / denom

    # Record pre-clamp peaks so quality audit surfaces any passivity excursion transparently
    s11_abs = np.abs(s11)
    s21_abs = np.abs(s21)
    raw_max_abs = float(max(np.max(s11_abs), np.max(s21_abs)))
    clipped_count += int(np.sum(s11_abs > 1.0)) + int(np.sum(s21_abs > 1.0))
    s11 = np.where(s11_abs > 1.0, s11 / np.maximum(s11_abs, 1e-18), s11)
    s21 = np.where(s21_abs > 1.0, s21 / np.maximum(s21_abs, 1e-18), s21)

    ut3_p = job_dir / "port_ut3"
    it3_p = job_dir / "port_it3"
    if ut3_p.is_file():
        pair3 = _dft_openems_port_pair(ut3_p, it3_p, f_sweep)
        if pair3 is None:
            missing_probes.append("port_ut3")
            s31 = np.zeros_like(s11)
        elif pair3[1] is not None:
            s31 = (0.5 * (pair3[0] - z_ref * pair3[1])) / denom
        else:
            s31 = pair3[0] / denom
        s31_abs = np.abs(s31)
        raw_max_abs = max(raw_max_abs, float(np.max(s31_abs)))
        clipped_count += int(np.sum(s31_abs > 1.0))
        s31 = np.where(s31_abs > 1.0, s31 / np.maximum(s31_abs, 1e-18), s31)
        inferred_entries.append("仅单端口激励：S22/S23/S32/S33 未实际求解（已置零，需全三端口激励）")
        lines = [
            "! openEMS native 3-port FDTD output (legacy Port-1-only excitation fallback)",
            reference_header,
        ]
        for f_hz, a, b, c in zip(f_sweep, s11, s21, s31, strict=True):
            lines.append(
                f"{f_hz / 1e6:.6f} {a.real:.6e} {a.imag:.6e} {b.real:.6e} {b.imag:.6e} {c.real:.6e} {c.imag:.6e}"
            )
            lines.append(f"           {b.real:.6e} {b.imag:.6e} 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00")
            lines.append(f"           {c.real:.6e} {c.imag:.6e} 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00")
        s3p_txt = "\n".join(lines) + "\n"
        s3p_out = job_dir / "openems_result.s3p"
        s3p_out.write_text(s3p_txt, encoding="utf-8")
        if quality_out is not None:
            quality_out.clear()
            quality_out.update(
                audit_touchstone_text(
                    s3p_txt,
                    expected_ports=3,
                    solver="openems",
                    missing_probes=missing_probes,
                    inferred_entries=inferred_entries,
                    clipped_count=clipped_count,
                    raw_max_abs_s=raw_max_abs,
                )
            )
        return s3p_out

    inferred_entries.append("仅单端口激励：假设 S12=S21 且 S22=S11（非对称结构输出端口匹配可能失真）")
    lines = [
        "! openEMS native FDTD output (legacy Port-1-only excitation fallback; assumes symmetric S22=S11)",
        reference_header,
    ]
    for f_hz, a, b in zip(f_sweep, s11, s21, strict=True):
        lines.append(
            f"{f_hz / 1e6:.6f} {a.real:.6e} {a.imag:.6e} {b.real:.6e} {b.imag:.6e} "
            f"{b.real:.6e} {b.imag:.6e} {a.real:.6e} {a.imag:.6e}"
        )
    s2p_txt = "\n".join(lines) + "\n"
    s2p_out = job_dir / "openems_result.s2p"
    s2p_out.write_text(s2p_txt, encoding="utf-8")
    if quality_out is not None:
        quality_out.clear()
        quality_out.update(
            audit_touchstone_text(
                s2p_txt,
                expected_ports=2,
                solver="openems",
                missing_probes=missing_probes,
                inferred_entries=inferred_entries,
                clipped_count=clipped_count,
                raw_max_abs_s=raw_max_abs,
            )
        )
    return s2p_out


def _run_gmsh_python(geo_path: Path, msh_path: Path) -> str:
    """Generate MSH2 tetrahedral mesh via bundled Python `gmsh` package when CLI binary is absent."""
    import gmsh

    with _GMSH_PYTHON_LOCK:
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.open(str(geo_path))
            gmsh.model.mesh.generate(3)
            gmsh.write(str(msh_path))
        finally:
            gmsh.finalize()
    return f"gmsh-python generated {msh_path.name} ({msh_path.stat().st_size} bytes)"


def probe_opensource_capabilities() -> dict[str, Any]:
    """Check bundled/local openEMS (native CLI or Python), Gmsh (CLI or Python), and AWS Palace (native or WSL2)."""
    has_csxcad = importlib.util.find_spec("CSXCAD") is not None
    has_openems_py = importlib.util.find_spec("openEMS") is not None
    openems_bin = _locate_solver_binary(
        "openEMS",
        ("openems/openEMS.exe", "openEMS/openEMS.exe", "openems/bin/openEMS", "openEMS.exe"),
    )
    palace_bin = _locate_solver_binary(
        "palace",
        ("palace/palace.exe", "palace/bin/palace", "palace.exe"),
    )
    gmsh_bin = _locate_solver_binary(
        "gmsh",
        ("gmsh/gmsh.exe", "gmsh/bin/gmsh", "gmsh.exe"),
    )
    has_gmsh_py = importlib.util.find_spec("gmsh") is not None
    wsl_palace = False if palace_bin else _probe_wsl_palace()
    octave_bin = shutil.which("octave-cli") or shutil.which("octave")

    openems_avail = bool((has_csxcad and has_openems_py) or openems_bin)
    gmsh_avail = bool(gmsh_bin or has_gmsh_py)
    palace_avail = bool((palace_bin or wsl_palace) and gmsh_avail)

    return {
        "openems": {
            "available": openems_avail,
            "python_bindings": bool(has_csxcad and has_openems_py),
            "binary": openems_bin,
            "mode": (
                "python"
                if (has_csxcad and has_openems_py and not getattr(sys, "frozen", False))
                else ("native_cli" if openems_bin else "unavailable")
            ),
            "octave_binary": octave_bin,
        },
        "palace": {
            "available": palace_avail,
            "palace_binary": palace_bin or ("wsl:palace" if wsl_palace else None),
            "palace_via_wsl": wsl_palace,
            "gmsh_available": gmsh_avail,
            "gmsh_python": has_gmsh_py,
            "gmsh_binary": gmsh_bin,
        },
    }


def _resolve_job_dir(job_id: str) -> Path:
    clean = (job_id or "").strip()
    if not clean or not _JOB_ID_RE.match(clean):
        raise ValueError(f"Invalid job_id: {job_id!r}")
    with _ACTIVE_JOBS_LOCK:
        rec = _ACTIVE_JOBS.get(clean)
        active_dir = rec.get("job_dir") if isinstance(rec, dict) else None
    if isinstance(active_dir, Path) and active_dir.is_dir() and not active_dir.is_symlink():
        return active_dir
    root = get_opensource_jobs_root().resolve()
    raw_target = root / clean
    if raw_target.is_symlink():
        raise ValueError(f"Symlinked job directory is not allowed: {job_id!r}")
    target = raw_target.resolve()
    if target.parent != root:
        raise ValueError(f"Unsafe job path for id {job_id!r}")
    return target


def _write_status_atomic(job_dir: Path, status_obj: dict[str, Any]) -> None:
    tmp = job_dir / f"status.{uuid.uuid4().hex[:6]}.tmp"
    payload = json.dumps(status_obj, ensure_ascii=False, indent=2)
    tmp.write_text(payload, encoding="utf-8")
    last_err: OSError | None = None
    for attempt in range(5):
        try:
            os.replace(tmp, job_dir / "status.json")
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.02 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    if last_err is not None:
        raise last_err


_DIELECTRIC_SUBSTRINGS = (
    "ptfe",
    "teflon",
    "glass",
    "bead",
    "ceramic",
    "alumina",
    "quartz",
    "rogers",
    "substrate",
    "diel",
    "insulator",
    "support",
)


def _is_air_or_void_part(part: Any) -> bool:
    """Return True for air/void slot markers (e.g. SIW etched slots) that must NEVER become PEC metal."""
    mat = str(getattr(part, "material", "") or "").strip().lower()
    pid = str(getattr(part, "id", "") or "").strip().lower()
    if mat in ("air", "vacuum", "void"):
        return True
    return "siw_cross_slot" in pid or "air_slot" in pid


def _is_dielectric_part(part: Any) -> bool:
    """Return True when a Filter3DModel part is dielectric (never PEC conductor)."""
    if getattr(part, "category", "") == "substrate":
        return True
    mat = str(getattr(part, "material", "") or "").lower()
    pid = str(getattr(part, "id", "") or "").lower()
    if "top_load_ceramic" in pid or "top_load_ceramic" in mat or "topload_diel" in pid:
        return True
    return any(tok in mat for tok in _DIELECTRIC_SUBSTRINGS) or (
        ("diel" in pid or "ptfe" in pid or "insulator" in pid or "support" in pid or "puck" in pid)
        and "pin" not in pid
        and "barrel" not in pid
        and "shell" not in pid
    )


def _classify_dielectric_bucket(
    part: Any,
    meta: dict[str, Any],
    geometry_payload: dict[str, Any] | None,
) -> tuple[str, float, float]:
    """Map a dielectric part to (bucket_key, er, tan_d) so distinct dielectrics never merge."""
    mat = str(getattr(part, "material", "") or "").lower()
    pid = str(getattr(part, "id", "") or "").lower()
    pl = geometry_payload or {}

    if "top_load_ceramic" in pid or "top_load_ceramic" in mat or "topload_diel" in pid:
        er = float(meta.get("top_diel_er", pl.get("top_diel_er", 9.8)))
        tan_d = float(meta.get("top_diel_tan_d", pl.get("top_diel_tan_d", 2.0e-4)))
        return "top_load_ceramic", er, tan_d
    if "ceramic" in mat or "puck" in pid:
        er = float(meta.get("ceramic_er", pl.get("ceramic_er", 36.0)))
        tan_d = float(meta.get("ceramic_tan_d", pl.get("ceramic_tan_d", 1.0e-4)))
        return "ceramic", er, tan_d
    if "quartz" in mat or "support" in pid:
        er = float(meta.get("support_er", pl.get("support_er", 3.78)))
        return "quartz_support", er, 2.0e-4
    # Coaxial feedthrough glass bead or PTFE insulator (check BEFORE generic category=="substrate"
    # because DR/diplexer port PTFE insulators use category="substrate" for 3D viewer grouping!)
    if "glass" in mat or "bead" in mat:
        er = float(meta.get("feedthrough_er", 4.1))
        return "feedthrough_glass", er, 1.0e-3
    if (
        "ptfe" in mat
        or "teflon" in mat
        or "insulator" in pid
        or ("port" in pid and "diel" in pid)
    ):
        er = float(meta.get("feedthrough_er", 2.1)) if ("port" in pid and "diel" in pid) else 2.1
        return "feedthrough_ptfe", er, 2.0e-4
    if getattr(part, "category", "") == "substrate" or "substrate" in pid or "rogers" in mat:
        er = float(meta.get("substrate_er", pl.get("substrate_er", 3.55)))
        tan_d = float(meta.get("substrate_tan_d", pl.get("substrate_tan_d", 0.002)))
        return "substrate", er, tan_d
    return "feedthrough_ptfe", 2.1, 2.0e-4


def _is_external_decorative_hardware(part: Any, filter_kind: str) -> bool:
    """Return True for external decorative hardware outside the RF cavity walls.

    Omits un-bored/overhanging external SMA shells (`*_flange`, `*_hex_nut`, `*_barrel`) on
    coaxial/DR/diplexer filters and decorative fasteners/dowels (`category == 'fastener'`) so
    open-source EM ports sit flush on the grounded housing bore with zero parasitic exterior cavities.
    """
    if filter_kind in ("waveguide_iris", "waveguide_circular"):
        return getattr(part, "category", "") == "fastener"
    if filter_kind not in ("coaxial_cavity", "dielectric_resonator", "diplexer_manifold", "bandstop_notch"):
        return False
    if getattr(part, "category", "") == "fastener":
        return True
    pid = str(getattr(part, "id", "") or "").lower()
    return ("port" in pid) and pid.endswith(("_flange", "_hex_nut", "_barrel"))


def _trim_coax_part_to_housing(
    part: Any,
    h_min: tuple[float, float, float],
    h_max: tuple[float, float, float],
    *,
    port_x_limits: dict[str, tuple[float | None, float | None]] | None = None,
) -> Any:
    """Trim protruding external coax port dielectric/pin and tuning-screw shafts flush to housing."""
    pid = str(getattr(part, "id", "") or "").lower()
    cat = getattr(part, "category", "")
    is_port_trim = ("port" in pid) and (
        pid.endswith("_diel")
        or pid.endswith("_pin")
        or pid.endswith("_ptfe")
        or pid.endswith("_ptfe_insulator")
        or pid.endswith("_feed_pin")
    )
    is_screw_trim = cat == "tuning_screw"
    if not (is_port_trim or is_screw_trim):
        return part
    eff_min = list(h_min)
    eff_max = list(h_max)
    if is_port_trim and port_x_limits:
        for p_tag, (px_lo, px_hi) in port_x_limits.items():
            if p_tag in pid:
                if px_lo is not None:
                    eff_min[0] = max(eff_min[0], float(px_lo))
                if px_hi is not None:
                    eff_max[0] = min(eff_max[0], float(px_hi))
                break
    prims = getattr(part, "primitives", ())
    if not prims:
        return part
    new_prims: list[Any] = []
    changed = False
    for pr in prims:
        if isinstance(pr, (AnnularCylinderPrimitive3D, CylinderPrimitive3D)):
            ax_idx = {"x": 0, "y": 1, "z": 2}[pr.axis]
            start = list(pr.center_start)
            p0 = float(start[ax_idx])
            p1 = p0 + float(pr.length)
            c0 = max(float(eff_min[ax_idx]), p0)
            c1 = min(float(eff_max[ax_idx]), p1)
            if c1 - c0 <= 0.05:
                changed = True
                continue
            if abs(c0 - p0) > 1e-5 or abs(c1 - p1) > 1e-5:
                start[ax_idx] = c0
                changed = True
                if isinstance(pr, AnnularCylinderPrimitive3D):
                    new_prims.append(
                        AnnularCylinderPrimitive3D(
                            center_start=(start[0], start[1], start[2]),
                            axis=pr.axis,
                            length=c1 - c0,
                            r_inner=pr.r_inner,
                            r_outer=pr.r_outer,
                            segments=pr.segments,
                            dxf_layer=pr.dxf_layer,
                            dxf_emit=pr.dxf_emit,
                        )
                    )
                else:
                    new_prims.append(
                        CylinderPrimitive3D(
                            center_start=(start[0], start[1], start[2]),
                            axis=pr.axis,
                            length=c1 - c0,
                            radius=pr.radius,
                            segments=pr.segments,
                            dxf_layer=pr.dxf_layer,
                            dxf_emit=pr.dxf_emit,
                        )
                    )
                continue
        elif is_screw_trim:
            # Drop external hex locknuts sitting strictly outside the housing lid envelope
            b_pr = getattr(pr, "bounds_mm", None)
            if isinstance(b_pr, tuple) and len(b_pr) == 2:
                if (
                    float(b_pr[0][2]) >= float(eff_max[2]) - 1e-3
                    or float(b_pr[1][2]) <= float(eff_min[2]) + 1e-3
                ):
                    changed = True
                    continue
        new_prims.append(pr)
    if not changed:
        return part
    if not new_prims:
        return None
    return _make_part(
        part_id=part.id,
        name=part.name,
        category=part.category,
        material=part.material,
        color=part.color,
        opacity=part.opacity,
        cutaway_hide=part.cutaway_hide,
        primitives=new_prims,
    )


def _partition_model_materials(
    model: Filter3DModel,
    geometry_payload: dict[str, Any] | None,
    *,
    filter_kind: str = "",
) -> tuple[list[Any], list[dict[str, Any]], tuple[float, float, float] | None, tuple[float, float, float] | None]:
    """Split Filter3DModel parts strictly into conductor parts and per-material dielectric groups."""
    metal_parts: list[Any] = []
    buckets: dict[str, dict[str, Any]] = {}
    meta = getattr(model, "metadata", {}) or {}

    housing_min: tuple[float, float, float] | None = None
    housing_max: tuple[float, float, float] | None = None
    port_x_limits: dict[str, tuple[float | None, float | None]] | None = None
    if filter_kind in ("coaxial_cavity", "dielectric_resonator", "diplexer_manifold") or (
        filter_kind == "bandstop_notch" and str(meta.get("style", "coax_notch")) == "coax_notch"
    ):
        h_parts = [p for p in model.parts if getattr(p, "category", "") in ("housing", "lid")]
        if h_parts:
            housing_min = (
                min(float(p.bounds_mm[0][0]) for p in h_parts),
                min(float(p.bounds_mm[0][1]) for p in h_parts),
                min(float(p.bounds_mm[0][2]) for p in h_parts),
            )
            housing_max = (
                max(float(p.bounds_mm[1][0]) for p in h_parts),
                max(float(p.bounds_mm[1][1]) for p in h_parts),
                max(float(p.bounds_mm[1][2]) for p in h_parts),
            )
        if filter_kind == "diplexer_manifold" and isinstance(meta.get("port_faces_x_mm"), dict):
            pfx = meta["port_faces_x_mm"]
            port_x_limits = {
                "port1": (float(pfx["port1"]), None) if "port1" in pfx else (None, None),
                "port2": (None, float(pfx["port2"])) if "port2" in pfx else (None, None),
                "port3": (None, float(pfx["port3"])) if "port3" in pfx else (None, None),
            }
    elif filter_kind == "waveguide_iris" and meta.get("port_x_min_mm") is not None and meta.get("port_x_max_mm") is not None:
        wg_a = float(meta.get("a_mm", 22.86))
        wg_b = float(meta.get("b_mm", 10.16))
        wg_tw = max(0.4, float(meta.get("wall_thickness_mm", 1.6)))
        if str(meta.get("layout", "inline")) == "u_folded":
            wg_ti = max(0.2, float(meta.get("iris_thickness_mm", 2.0)))
            y_half_env = wg_a + 0.5 * wg_ti + 0.5 * wg_tw
            # Folded waveguide has both ports on -X (port_x_min_mm) and solid turnaround end wall at port_x_max_mm
            housing_min = (float(meta["port_x_min_mm"]), -y_half_env, -0.5 * wg_tw)
            housing_max = (float(meta["port_x_max_mm"]) - 0.5 * wg_tw, +y_half_env, wg_b + 0.5 * wg_tw)
        else:
            # Keep Gmsh air_box strictly inside metal sidewalls vertically/laterally and flush on X port planes
            housing_min = (float(meta["port_x_min_mm"]), -0.5 * wg_a - 0.5 * wg_tw, -0.5 * wg_tw)
            housing_max = (float(meta["port_x_max_mm"]), +0.5 * wg_a + 0.5 * wg_tw, wg_b + 0.5 * wg_tw)

    elif filter_kind == "waveguide_circular" and meta.get("port_x_min_mm") is not None and meta.get("port_x_max_mm") is not None:
        wg_r = float(meta.get("radius_mm", 11.5))
        wg_tw = max(0.4, float(meta.get("wall_thickness_mm", 2.0)))
        housing_min = (float(meta["port_x_min_mm"]), -(wg_r + 0.5 * wg_tw), -(wg_r + 0.5 * wg_tw))
        housing_max = (float(meta["port_x_max_mm"]), +(wg_r + 0.5 * wg_tw), +(wg_r + 0.5 * wg_tw))

    for raw_part in model.parts:
        if _is_external_decorative_hardware(raw_part, filter_kind):
            continue
        if _is_air_or_void_part(raw_part):
            continue
        part = (
            _trim_coax_part_to_housing(raw_part, housing_min, housing_max, port_x_limits=port_x_limits)
            if (housing_min is not None and housing_max is not None and filter_kind not in ("waveguide_iris", "waveguide_circular"))
            else raw_part
        )
        if part is None:
            continue
        if _is_dielectric_part(part):
            key, er, tan_d = _classify_dielectric_bucket(part, meta, geometry_payload)
            if key not in buckets:
                buckets[key] = {
                    "key": key,
                    "er": er,
                    "tan_d": tan_d,
                    "stl_file": f"dielectric_{key}.stl",
                    "step_file": f"dielectric_{key}.step",
                    "parts": [],
                    "part_bboxes": [],
                }
            buckets[key]["parts"].append(part)
            b_mm = getattr(part, "bounds_mm", None)
            if isinstance(b_mm, tuple) and len(b_mm) == 2:
                buckets[key]["part_bboxes"].append(
                    [
                        round(float(b_mm[0][0]), 5),
                        round(float(b_mm[0][1]), 5),
                        round(float(b_mm[0][2]), 5),
                        round(float(b_mm[1][0]), 5),
                        round(float(b_mm[1][1]), 5),
                        round(float(b_mm[1][2]), 5),
                    ]
                )
        else:
            metal_parts.append(part)
    # Deterministic priority order: higher er / inner dielectrics get higher openEMS priority (< metal=100)
    groups = sorted(buckets.values(), key=lambda g: (g["er"], g["key"]))
    for idx, grp in enumerate(groups, start=1):
        grp["priority"] = 50 + idx
    return metal_parts, groups, housing_min, housing_max


def _openems_geometry(parts: list[PartMesh3D], prefix: str, job_dir: Path | None = None) -> dict[str, Any]:
    """Use the same deterministic primitive list for script generation and job staging."""
    boxes = []
    files: list[str] = []
    for part in parts:
        if part.primitives and all(isinstance(p, BoxPrimitive3D) for p in part.primitives):
            boxes.extend(p.bounds_mm for p in part.primitives)
            continue
        name = f"{prefix}_part_{len(files) + 1:02d}"
        files.append(f"{name}.stl")
        if job_dir is not None:
            if not part.is_watertight:
                raise ValueError(f"openEMS requires a closed STL for part {part.id}")
            _write_ascii_stl([part], job_dir / files[-1], name)
    return {"boxes": boxes, "stl_files": files}


def _write_ascii_stl(parts: list[Any], out_path: Path, solid_name: str) -> int:
    """Export triangulated closed 2-manifold Filter3DModel parts into a standard ASCII STL file."""
    buf = io.StringIO()
    buf.write(f"solid {solid_name}\n")
    tri_count = 0
    for part in parts:
        verts = getattr(part, "vertices", None)
        indices = getattr(part, "indices", None)
        if verts is None or indices is None or len(indices) < 3:
            continue
        v_arr = np.asarray(verts, dtype=np.float64)
        f_arr = np.asarray(indices, dtype=np.int64).reshape((-1, 3))
        if v_arr.ndim != 2 or v_arr.shape[1] != 3 or f_arr.size == 0:
            continue
        p0_all = v_arr[f_arr[:, 0]]
        p1_all = v_arr[f_arr[:, 1]]
        p2_all = v_arr[f_arr[:, 2]]
        n_all = np.cross(p1_all - p0_all, p2_all - p0_all)
        norms = np.linalg.norm(n_all, axis=1)
        valid = norms > 1e-12
        n_unit = np.empty_like(n_all)
        n_unit[valid] = n_all[valid] / norms[valid, None]
        n_unit[~valid] = (0.0, 0.0, 1.0)
        lines = [
            f"  facet normal {nv[0]:.6e} {nv[1]:.6e} {nv[2]:.6e}\n"
            "    outer loop\n"
            f"      vertex {a[0]:.6f} {a[1]:.6f} {a[2]:.6f}\n"
            f"      vertex {b[0]:.6f} {b[1]:.6f} {b[2]:.6f}\n"
            f"      vertex {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n"
            "    endloop\n"
            "  endfacet\n"
            for nv, a, b, c in zip(n_unit, p0_all, p1_all, p2_all, strict=True)
        ]
        buf.write("".join(lines))
        tri_count += len(lines)
    buf.write(f"endsolid {solid_name}\n")
    if tri_count > 0:
        out_path.write_text(buf.getvalue(), encoding="utf-8")
    return tri_count


_PALACE_S_COL_RE = re.compile(r"(?:\|s\[(\d+)\]\[(\d+)\]\||arg\(s\[(\d+)\]\[(\d+)\]\))", re.IGNORECASE)
_TOUCHSTONE_EXT_RE = re.compile(r"\.s(\d+)p$", re.IGNORECASE)


def _default_dual_mode_4port_map() -> dict[str, Any]:
    """Return canonical 4-port modal Touchstone port-mode mapping for dual-mode circular waveguides."""
    return {
        "port_count": 4,
        "dual_mode": True,
        "touchstone_ext": ".s4p",
        "ports": [
            {
                "touchstone_port": 1,
                "physical_port": 1,
                "direction": "input",
                "mode": 1,
                "label": "Port1_TE11_Mode1",
            },
            {
                "touchstone_port": 2,
                "physical_port": 1,
                "direction": "input",
                "mode": 2,
                "label": "Port1_TE11_Mode2",
            },
            {
                "touchstone_port": 3,
                "physical_port": 2,
                "direction": "output",
                "mode": 1,
                "label": "Port2_TE11_Mode1",
            },
            {
                "touchstone_port": 4,
                "physical_port": 2,
                "direction": "output",
                "mode": 2,
                "label": "Port2_TE11_Mode2",
            },
        ],
        "co_polar_transmission": ["S31", "S42"],
        "cross_polar_transmission": ["S41", "S32"],
        "cross_polar_leakage": ["S21", "S43"],
        "modal_reflection": ["S11", "S22", "S33", "S44"],
    }


def _audit_nport_touchstone_text(
    text: str,
    *,
    n_ports: int,
    solver: str = "palace",
    inferred_entries: list[str] | tuple[str, ...] | None = None,
    port_mode_map: dict[str, Any] | None = None,
    passivity_tol: float = 0.015,
    severe_passivity_tol: float = 0.15,
    reciprocity_tol: float = 0.03,
) -> dict[str, Any]:
    """Audit general N-port (N >= 4) Touchstone v1.0 text with full N x N SVD passivity & reciprocity checks."""
    inferred = [str(x) for x in (inferred_entries or ()) if str(x).strip()]
    warnings: list[str] = []
    errors: list[str] = []
    freq_scale = 1e3
    fmt = "ma"
    z0 = 50.0
    tokens: list[float] = []
    has_non_finite = False

    for raw_line in (text or "").splitlines():
        line = raw_line.split("!", 1)[0].strip()
        if not line or line.startswith("["):
            continue
        if line.startswith("#"):
            parts = line[1:].strip().lower().split()
            idx = 0
            while idx < len(parts):
                tok = parts[idx]
                if tok in ("hz", "khz", "mhz", "ghz"):
                    freq_scale = {"hz": 1e-6, "khz": 1e-3, "mhz": 1.0, "ghz": 1e3}[tok]
                elif tok in ("ri", "ma", "db"):
                    fmt = tok
                elif tok == "r" and idx + 1 < len(parts):
                    try:
                        z0 = float(parts[idx + 1])
                    except ValueError:
                        pass
                    idx += 1
                idx += 1
            continue
        for tok in line.split():
            try:
                val = float(tok)
            except ValueError:
                val = float("nan")
                has_non_finite = True
            if not math.isfinite(val):
                has_non_finite = True
            tokens.append(val)

    stride = 1 + 2 * n_ports * n_ports
    n_rows = len(tokens) // stride if stride > 1 else 0
    if len(tokens) % stride != 0:
        warnings.append(f"Touchstone 数值总数 ({len(tokens)}) 不是 {n_ports} 端口单频点步长 ({stride}) 的整数倍。")

    freqs = np.zeros(n_rows, dtype=np.float64)
    s_mat = np.zeros((n_rows, n_ports, n_ports), dtype=np.complex128)
    if n_rows > 0:
        arr = np.asarray(tokens[: n_rows * stride], dtype=np.float64).reshape(n_rows, stride)
        if not np.all(np.isfinite(arr)):
            has_non_finite = True
        freqs = arr[:, 0] * freq_scale
        for k in range(n_rows):
            col = 1
            for r in range(n_ports):
                for c in range(n_ports):
                    a_v, b_v = float(arr[k, col]), float(arr[k, col + 1])
                    if not (math.isfinite(a_v) and math.isfinite(b_v)):
                        s_mat[k, r, c] = complex(float("nan"), float("nan"))
                    elif fmt == "ri":
                        s_mat[k, r, c] = complex(a_v, b_v)
                    elif fmt == "ma":
                        rad = math.radians(b_v)
                        s_mat[k, r, c] = complex(a_v * math.cos(rad), a_v * math.sin(rad))
                    else:
                        mag = 10.0 ** (a_v / 20.0)
                        rad = math.radians(b_v)
                        s_mat[k, r, c] = complex(mag * math.cos(rad), mag * math.sin(rad))
                    col += 2

    monotonic_freq = bool(n_rows >= 2 and np.all(np.diff(freqs) > 0.0))
    if n_rows < 2:
        errors.append(f"有效频点不足（仅 {n_rows} 点，至少需要 2 点）。")
    if has_non_finite:
        errors.append("Touchstone 数据包含 NaN 或 Inf 非有限数值。")
    if n_rows >= 2 and not monotonic_freq:
        errors.append("频率轴未严格单调递增（存在重复或乱序频点）。")

    max_recip_err = 0.0
    max_sv = 0.0
    passivity_viol = 0.0
    if n_rows > 0 and not has_non_finite:
        for r in range(n_ports):
            for c in range(r + 1, n_ports):
                err_rc = float(np.max(np.abs(s_mat[:, r, c] - s_mat[:, c, r])))
                if err_rc > max_recip_err:
                    max_recip_err = err_rc
        svs = np.linalg.svd(s_mat, compute_uv=False)
        max_sv = float(np.max(svs)) if svs.size else 0.0
        passivity_viol = max(0.0, max_sv - 1.0)

    if passivity_viol > severe_passivity_tol:
        errors.append(
            f"严重违背无源性：最大奇异值 σ_max(S) = {max_sv:.4f}（超出 1.0 达 {passivity_viol:.4f}）。"
        )
    elif passivity_viol > passivity_tol:
        warnings.append(f"轻微无源性越界：σ_max(S) = {max_sv:.4f}。")
    if max_recip_err > reciprocity_tol:
        warnings.append(f"互易性残差偏大（max|S_ij - S_ji| = {max_recip_err:.4f} > {reciprocity_tol:g}）。")
    if inferred:
        warnings.append(f"包含非直接求解的推断/回退分量：{'; '.join(inferred)}。")

    if errors:
        status = "anomalous"
    elif inferred:
        status = "incomplete"
    elif warnings:
        status = "warning"
    else:
        status = "complete"

    out: dict[str, Any] = {
        "solver": solver,
        "status": status,
        "usable_for_optimization": status in ("complete", "warning"),
        "port_count": n_ports,
        "expected_ports": n_ports,
        "num_points": n_rows,
        "freq_min_mhz": round(float(np.min(freqs)), 6) if n_rows > 0 and not has_non_finite else None,
        "freq_max_mhz": round(float(np.max(freqs)), 6) if n_rows > 0 and not has_non_finite else None,
        "reference_z0_ohm": round(float(z0), 4) if math.isfinite(z0) else None,
        "monotonic_freq": monotonic_freq,
        "has_non_finite": has_non_finite,
        "max_reciprocity_error": round(max_recip_err, 6),
        "max_singular_value": round(max_sv, 6),
        "passivity_violation": round(passivity_viol, 6),
        "missing_probes": [],
        "inferred_entries": inferred,
        "clipped_count": 0,
        "raw_max_abs_s": None,
        "warnings": warnings,
        "errors": errors,
    }
    if port_mode_map is not None:
        out["port_mode_map"] = port_mode_map
    return out


def convert_palace_csv_to_s2p(
    csv_path: Path,
    out_s2p_path: Path,
    *,
    z0_ohm: float = 50.0,
    quality_out: dict[str, Any] | None = None,
    port_mode_map: dict[str, Any] | None = None,
) -> str:
    """Convert AWS Palace `postpro/port-S.csv` into a standard Touchstone v1.0 `.s2p`/`.s3p`/`.s4p`/`.sNp` file."""
    from bridge_em.em_quality import audit_touchstone_text

    z0_val = max(1.0, float(z0_ohm))
    inferred_entries: list[str] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fp:
        reader = csv.reader(fp)
        header = [h.strip().lower() for h in next(reader, [])]
        if not header:
            raise ValueError(f"Palace CSV {csv_path.name} is empty.")

        def _find_col(tokens: tuple[str, ...]) -> int | None:
            for idx, col in enumerate(header):
                if all(tok in col for tok in tokens):
                    return idx
            return None

        max_port = 0
        for col in header:
            for m in _PALACE_S_COL_RE.finditer(col):
                p_nums = [int(g) for g in m.groups() if g is not None]
                if p_nums:
                    max_port = max(max_port, *p_nums)

        c_f = _find_col(("f",)) if _find_col(("f",)) is not None else 0
        c_s11_db = _find_col(("|s[1][1]|",))
        c_s11_deg = _find_col(("arg(s[1][1])",))
        c_s21_db = _find_col(("|s[2][1]|",))
        c_s21_deg = _find_col(("arg(s[2][1])",))
        if c_s11_db is None or c_s11_deg is None or c_s21_db is None or c_s21_deg is None or max_port < 2:
            raise ValueError(f"Palace CSV {csv_path.name} missing required S[1][1]/S[2][1] columns: {header}")
        f_hdr = header[c_f]
        if "ghz" in f_hdr:
            f_scale_mhz = 1000.0
        elif "mhz" in f_hdr:
            f_scale_mhz = 1.0
        elif "khz" in f_hdr:
            f_scale_mhz = 1e-3
        elif "hz" in f_hdr:
            f_scale_mhz = 1e-6
        else:
            f_scale_mhz = 1000.0  # AWS Palace default frequency unit is GHz

        n_ports = max_port
        if n_ports >= 3:
            col_map = {
                (r, c): (_find_col((f"|s[{r}][{c}]|",)), _find_col((f"arg(s[{r}][{c}])",)))
                for r in range(1, n_ports + 1)
                for c in range(1, n_ports + 1)
            }
            req_max_col = max(c_f, c_s11_db, c_s11_deg, c_s21_db, c_s21_deg)
            rows_n: list[tuple[float, dict[tuple[int, int], tuple[float, float]]]] = []
            for row in reader:
                if not row or len(row) <= req_max_col:
                    continue
                try:
                    f_mhz = float(row[c_f]) * f_scale_mhz
                    mat_vals: dict[tuple[int, int], tuple[float, float]] = {}
                    for r in range(1, n_ports + 1):
                        for c in range(1, n_ports + 1):
                            cd, ca = col_map[(r, c)]
                            if cd is not None and ca is not None and len(row) > max(cd, ca):
                                mat_vals[(r, c)] = (float(row[cd]), float(row[ca]))
                    # Track any missing reciprocal or substituted entries transparently
                    for r in range(1, n_ports + 1):
                        for c in range(1, n_ports + 1):
                            if (r, c) not in mat_vals:
                                if (c, r) in mat_vals:
                                    tag = f"S[{r}][{c}] 缺失（按互易项 S[{c}][{r}] 补全）"
                                    if tag not in inferred_entries:
                                        inferred_entries.append(tag)
                                    mat_vals[(r, c)] = mat_vals[(c, r)]
                                else:
                                    tag = f"S[{r}][{c}] 缺失（已按 -80 dB 占位，未实际求解）"
                                    if tag not in inferred_entries:
                                        inferred_entries.append(tag)
                                    mat_vals[(r, c)] = (-80.0, 0.0)
                except ValueError:
                    continue
                rows_n.append((f_mhz, mat_vals))
            if len(rows_n) < 2:
                raise ValueError(f"Palace CSV {csv_path.name} contained fewer than 2 valid frequency rows.")

            eff_mode_map = port_mode_map
            if eff_mode_map is None and n_ports == 4:
                eff_mode_map = _default_dual_mode_4port_map()

            lines = [f"! Converted from AWS Palace {n_ports}-port postpro/port-S.csv"]
            if eff_mode_map is not None and n_ports == 4:
                lines.append(
                    "! Dual-mode port-mode map: Port 1 = Input Mode 1 (TE11 Pol-1), Port 2 = Input Mode 2 (TE11 Pol-2), "
                    "Port 3 = Output Mode 1 (TE11 Pol-1), Port 4 = Output Mode 2 (TE11 Pol-2)"
                )
                lines.append(
                    "! Co-polar transmission: S31, S42; Cross-polar transmission: S41, S32; "
                    "Cross-polar reflection/leakage: S21, S43"
                )
            lines.append(f"# MHz S DB R {z0_val:g}")
            for f_mhz, mv in rows_n:
                for r in range(1, n_ports + 1):
                    row_pairs = [mv[(r, c)] for c in range(1, n_ports + 1)]
                    # Touchstone v1.0 rule for N >= 3: row-major, at most 4 S-parameter pairs per line
                    for chunk_start in range(0, n_ports, 4):
                        chunk = row_pairs[chunk_start : chunk_start + 4]
                        pair_txt = " ".join(f"{p[0]:.6f} {p[1]:.4f}" for p in chunk)
                        if r == 1 and chunk_start == 0:
                            lines.append(f"{f_mhz:.6f} {pair_txt}")
                        else:
                            lines.append(f"           {pair_txt}")
            snp_text = "\n".join(lines) + "\n"
            target_snp_path = out_s2p_path.with_suffix(f".s{n_ports}p")
            target_snp_path.write_text(snp_text, encoding="utf-8")
            if eff_mode_map is not None:
                (target_snp_path.parent / "palace_port_map.json").write_text(
                    json.dumps(eff_mode_map, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            if quality_out is not None:
                quality_out.clear()
                if n_ports == 3:
                    quality_out.update(
                        audit_touchstone_text(
                            snp_text,
                            expected_ports=3,
                            solver="palace",
                            inferred_entries=inferred_entries,
                        )
                    )
                    if eff_mode_map is not None:
                        quality_out["port_mode_map"] = eff_mode_map
                else:
                    quality_out.update(
                        _audit_nport_touchstone_text(
                            snp_text,
                            n_ports=n_ports,
                            solver="palace",
                            inferred_entries=inferred_entries,
                            port_mode_map=eff_mode_map,
                        )
                    )
            return snp_text

        c_s12_db = _find_col(("|s[1][2]|",))
        c_s12_deg = _find_col(("arg(s[1][2])",))
        c_s22_db = _find_col(("|s[2][2]|",))
        c_s22_deg = _find_col(("arg(s[2][2])",))
        if c_s12_db is None or c_s12_deg is None:
            inferred_entries.append("S[1][2] 列缺失（按互易项 S[2][1] 补全）")
        if c_s22_db is None or c_s22_deg is None:
            inferred_entries.append("S[2][2] 列缺失（按对称项 S[1][1] 补全）")
        rows: list[tuple[float, float, float, float, float, float, float, float, float]] = []
        for row in reader:
            if not row or len(row) <= max(c_f, c_s11_db, c_s11_deg, c_s21_db, c_s21_deg):
                continue
            try:
                f_mhz = float(row[c_f]) * f_scale_mhz
                s11_db = float(row[c_s11_db])
                s11_deg = float(row[c_s11_deg])
                s21_db = float(row[c_s21_db])
                s21_deg = float(row[c_s21_deg])
                s12_db = float(row[c_s12_db]) if (c_s12_db is not None and len(row) > c_s12_db) else s21_db
                s12_deg = float(row[c_s12_deg]) if (c_s12_deg is not None and len(row) > c_s12_deg) else s21_deg
                s22_db = float(row[c_s22_db]) if (c_s22_db is not None and len(row) > c_s22_db) else s11_db
                s22_deg = float(row[c_s22_deg]) if (c_s22_deg is not None and len(row) > c_s22_deg) else s11_deg
            except ValueError:
                continue
            rows.append((f_mhz, s11_db, s11_deg, s21_db, s21_deg, s12_db, s12_deg, s22_db, s22_deg))

    if len(rows) < 2:
        raise ValueError(f"Palace CSV {csv_path.name} contained fewer than 2 valid frequency rows.")

    lines = ["! Converted from AWS Palace postpro/port-S.csv", f"# MHz S DB R {z0_val:g}"]
    for f_mhz, s11_db, s11_deg, s21_db, s21_deg, s12_db, s12_deg, s22_db, s22_deg in rows:
        lines.append(
            f"{f_mhz:.6f} {s11_db:.6f} {s11_deg:.4f} {s21_db:.6f} {s21_deg:.4f} "
            f"{s12_db:.6f} {s12_deg:.4f} {s22_db:.6f} {s22_deg:.4f}"
        )
    s2p_text = "\n".join(lines) + "\n"
    out_s2p_path.write_text(s2p_text, encoding="utf-8")
    if quality_out is not None:
        quality_out.clear()
        quality_out.update(
            audit_touchstone_text(
                s2p_text,
                expected_ports=2,
                solver="palace",
                inferred_entries=inferred_entries,
            )
        )
    return s2p_text


def _discover_s2p_text(job_dir: Path) -> tuple[str | None, str | None]:
    """Locate the first Touchstone `.s2p`/`.s3p`/`.s4p`/`.sNp` output strictly inside `job_dir` (no symlink escape)."""
    root_res = job_dir.resolve()
    scored: list[tuple[int, str, Path]] = []
    for p in job_dir.rglob("*.s*p"):
        m = _TOUCHSTONE_EXT_RE.search(p.name)
        if m is None:
            continue
        p_num = int(m.group(1))
        if p_num < 2:
            continue
        scored.append((-p_num, p.as_posix(), p))
    scored.sort(key=lambda item: (item[0], item[1]))
    for _, _, p in scored:
        if p.is_symlink() or not p.is_file():
            continue
        p_res = p.resolve()
        if not p_res.is_relative_to(root_res):
            continue
        return p.name, p_res.read_text(encoding="utf-8", errors="replace")
    return None, None


def _run_subprocess_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    timeout_s: int,
) -> subprocess.CompletedProcess[str]:
    """Isolated cancellable subprocess invocation wrapper (cleanly mockable in unit tests)."""
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    job_id: str | None = getattr(_JOB_TLS, "job_id", None)
    stop_ev: threading.Event | None = None
    live_hook = getattr(_JOB_TLS, "live_log_hook", None)
    if job_id:
        with _ACTIVE_JOBS_LOCK:
            rec = _ACTIVE_JOBS.get(job_id)
            if rec is not None:
                stop_ev = rec.get("stop_event")
    if stop_ev is not None and stop_ev.is_set():
        raise _JobCancelledError("任务已被用户中止。")

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **kwargs,
    )
    if job_id:
        with _ACTIVE_JOBS_LOCK:
            rec = _ACTIVE_JOBS.get(job_id)
            if rec is not None:
                rec["proc"] = proc

    out_buf: list[str] = []
    err_buf: list[str] = []
    buf_lock = threading.Lock()

    def _drain(stream: Any, target: list[str]) -> None:
        if stream is None:
            return
        try:
            for line in iter(stream.readline, ""):
                with buf_lock:
                    target.append(line)
                    if len(target) > 400:
                        del target[:200]
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_buf), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_buf), daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + max(1.0, float(timeout_s))
    last_flush = time.monotonic()
    try:
        while proc.poll() is None:
            if stop_ev is not None and stop_ev.is_set():
                _terminate_wsl_palace_if_present(cwd)
                _terminate_proc_tree(proc)
                raise _JobCancelledError("任务已被用户中止。")
            now = time.monotonic()
            if now >= deadline:
                _terminate_wsl_palace_if_present(cwd)
                _terminate_proc_tree(proc)
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_s)
            if live_hook is not None and (now - last_flush) >= 1.5:
                with buf_lock:
                    o_tail = "".join(out_buf)[-2000:]
                    e_tail = "".join(err_buf)[-2000:]
                try:
                    live_hook(o_tail, e_tail)
                except Exception:  # noqa: BLE001
                    pass
                last_flush = now
            time.sleep(0.15)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        with buf_lock:
            stdout_str = "".join(out_buf)
            stderr_str = "".join(err_buf)
        return subprocess.CompletedProcess(cmd, int(proc.returncode or 0), stdout_str, stderr_str)
    finally:
        if job_id:
            with _ACTIVE_JOBS_LOCK:
                rec = _ACTIVE_JOBS.get(job_id)
                if rec is not None and rec.get("proc") is proc:
                    rec["proc"] = None


def prepare_openems_palace_bundle(
    *,
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    geometry_payload: dict[str, Any] | None = None,
    step_content: str | None = None,
) -> tuple[dict[str, Any], Filter3DModel | None, str | None, list[Any], list[dict[str, Any]], float]:
    """Resolve real 3D CAD geometry, material groups, port planes, shield & domain boxes for openEMS/Palace."""
    resolved_step = step_content
    built_model: Filter3DModel | None = None
    if geometry_payload is not None:
        pl = dict(geometry_payload)
        pl["filter_kind"] = filter_kind
        built_model = build_model_from_payload(pl)
        if resolved_step is None:
            resolved_step = export_step_string(built_model, use_cadquery=False)

    if built_model is not None:
        bbox_min_mm, bbox_max_mm = built_model.bounding_box_mm
    else:
        bbox_min_mm, bbox_max_mm = None, None
    port_specs: list[dict[str, Any]] | None = None
    metal_parts: list[Any] = []
    diel_groups: list[dict[str, Any]] = []
    sub_h_mm: float | None = None
    cu_t_mm: float | None = None
    shield_enabled = False
    shield_air_h_mm: float | None = None
    board_x_bounds_mm: list[float] | None = None
    air_domain_boxes_mm: list[list[float]] | None = None
    if built_model is not None:
        metal_parts, diel_groups, housing_min, housing_max = _partition_model_materials(
            built_model, geometry_payload, filter_kind=filter_kind
        )
        exported_parts = [*metal_parts, *(p for g in diel_groups for p in g["parts"])]
        if housing_min is not None and housing_max is not None:
            bbox_min_mm = housing_min
            bbox_max_mm = housing_max
        elif exported_parts:
            xs0 = [float(p.bounds_mm[0][0]) for p in exported_parts]
            ys0 = [float(p.bounds_mm[0][1]) for p in exported_parts]
            zs0 = [float(p.bounds_mm[0][2]) for p in exported_parts]
            xs1 = [float(p.bounds_mm[1][0]) for p in exported_parts]
            ys1 = [float(p.bounds_mm[1][1]) for p in exported_parts]
            zs1 = [float(p.bounds_mm[1][2]) for p in exported_parts]
            bbox_min_mm = (min(xs0), min(ys0), min(zs0))
            bbox_max_mm = (max(xs1), max(ys1), max(zs1))
        meta = built_model.metadata or {}
        if meta.get("substrate_height_mm") is not None:
            sub_h_mm = float(meta["substrate_height_mm"])
        if meta.get("copper_thickness_mm") is not None:
            cu_t_mm = float(meta["copper_thickness_mm"])
        shield_enabled = bool(meta.get("shield_enabled", False))
        if shield_enabled and meta.get("shield_air_height_mm") is not None:
            shield_air_h_mm = float(meta["shield_air_height_mm"])
        raw_bxb = meta.get("board_x_bounds_mm")
        if isinstance(raw_bxb, (list, tuple)) and len(raw_bxb) == 2:
            board_x_bounds_mm = [float(raw_bxb[0]), float(raw_bxb[1])]
        elif isinstance(meta.get("board_bounds_xy_mm"), (list, tuple)) and len(meta["board_bounds_xy_mm"]) == 2:
            board_x_bounds_mm = [
                float(meta["board_bounds_xy_mm"][0][0]),
                float(meta["board_bounds_xy_mm"][1][0]),
            ]
        if (
            shield_enabled
            and board_x_bounds_mm is not None
            and bbox_min_mm is not None
            and bbox_max_mm is not None
            and (filter_kind == "siw_cavity" or filter_kind.startswith("microstrip_"))
        ):
            # Clamp ported X faces strictly to board_x_bounds_mm (matching hfss_planar_siw.py)
            # so p1_rect / p2_rect lie on the exterior boundary instead of sealed inside shield overhang!
            p_sides_ms = {str(ps.get("side", "")).lower() for ps in (meta.get("port_specs") or [])}
            bx0_c = board_x_bounds_mm[0] if ("-x" in p_sides_ms or not p_sides_ms) else float(bbox_min_mm[0])
            bx1_c = board_x_bounds_mm[1] if ("+x" in p_sides_ms or not p_sides_ms) else float(bbox_max_mm[0])
            bbox_min_mm = (bx0_c, bbox_min_mm[1], bbox_min_mm[2])
            bbox_max_mm = (bx1_c, bbox_max_mm[1], bbox_max_mm[2])
        if isinstance(meta.get("domain_boxes_mm"), list) and len(meta["domain_boxes_mm"]) >= 2:
            air_domain_boxes_mm = [list(bb) for bb in meta["domain_boxes_mm"]]

        if filter_kind in ("coaxial_cavity", "dielectric_resonator", "diplexer_manifold") or (
        filter_kind == "bandstop_notch" and str(meta.get("style", "coax_notch")) == "coax_notch"
    ):
            raw_ports = extract_coaxial_port_planes(built_model)
            pfx = meta.get("port_faces_x_mm") if isinstance(meta.get("port_faces_x_mm"), dict) else {}
            port_specs = []
            for p_i, ps in enumerate(raw_ports, start=1):
                ps_adj = dict(ps)
                ax_i = {"X": 0, "Y": 1, "Z": 2}.get(str(ps.get("axis", "X")).upper(), 0)
                sgn = float(ps.get("sign", 1.0))
                if filter_kind == "diplexer_manifold" and f"port{p_i}" in pfx and isinstance(ps.get("center_mm"), list):
                    c_adj = list(ps["center_mm"])
                    c_adj[0] = round(float(pfx[f"port{p_i}"]), 4)
                    ps_adj["center_mm"] = c_adj
                elif housing_min is not None and housing_max is not None and isinstance(ps.get("center_mm"), list):
                    c_adj = list(ps["center_mm"])
                    c_adj[ax_i] = round(float(housing_max[ax_i] if sgn > 0 else housing_min[ax_i]), 4)
                    ps_adj["center_mm"] = c_adj
                elif (
                    float(ps.get("coax_ext_len_mm", 0.0)) > 0.05
                    and isinstance(ps.get("coax_ext_start_mm"), list)
                    and len(ps["coax_ext_start_mm"]) == 3
                ):
                    ps_adj["center_mm"] = list(ps["coax_ext_start_mm"])
                port_specs.append(ps_adj)
        elif isinstance(meta.get("port_specs"), list) and len(meta["port_specs"]) >= 2:
            port_specs = list(meta["port_specs"])

    diel_group_meta = [
        {
            "key": g["key"],
            "er": g["er"],
            "tan_d": g["tan_d"],
            "stl_file": g["stl_file"],
            "geometry": _openems_geometry(g["parts"], f"dielectric_{g['key']}"),
            "step_file": g["step_file"],
            "priority": g["priority"],
            "part_bboxes": g["part_bboxes"],
        }
        for g in diel_groups
    ]

    eff_z0 = 50.0
    if built_model is not None and isinstance(built_model.metadata, dict):
        if built_model.metadata.get("z0_ohm") is not None:
            eff_z0 = float(built_model.metadata["z0_ohm"])
    if isinstance(geometry_payload, dict) and geometry_payload.get("z0_ohm") is not None:
        eff_z0 = float(geometry_payload["z0_ohm"])
    eff_z0 = max(1.0, eff_z0)

    eff_dual_mode = bool(
        (built_model is not None and isinstance(built_model.metadata, dict) and built_model.metadata.get("dual_mode"))
        or (isinstance(geometry_payload, dict) and geometry_payload.get("dual_mode"))
    )

    bundle = build_openems_palace_bundle(
        filter_kind=filter_kind,
        center_freq_mhz=float(center_freq_mhz),
        bandwidth_mhz=float(bandwidth_mhz),
        step_filename="filter_model.step",
        metal_step_filename="metal_parts.step" if metal_parts else "filter_model.step",
        bbox_min_mm=bbox_min_mm,
        bbox_max_mm=bbox_max_mm,
        port_specs=port_specs,
        has_metal_stl=len(metal_parts) > 0,
        metal_geometry=_openems_geometry(metal_parts, "metal"),
        has_dielectric_stl=len(diel_groups) > 0,
        dielectric_groups=diel_group_meta,
        substrate_height_mm=sub_h_mm,
        copper_thickness_mm=cu_t_mm,
        z0_ohm=eff_z0,
        shield_enabled=shield_enabled,
        shield_air_height_mm=shield_air_h_mm,
        board_x_bounds_mm=board_x_bounds_mm,
        air_domain_boxes_mm=air_domain_boxes_mm,
        dual_mode=eff_dual_mode,
    )
    return bundle, built_model, resolved_step, metal_parts, diel_groups, eff_z0


def launch_opensource_em_job(
    *,
    solver: Literal["openems", "palace"],
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    geometry_payload: dict[str, Any] | None = None,
    step_content: str | None = None,
    timeout_s: int = 600,
    dry_run_export_only: bool = False,
) -> dict[str, Any]:
    """Prepare solver bundle (`STEP`, `gmsh`, `palace.json`, `run_openems.py`) and launch locally."""
    if solver not in ("openems", "palace"):
        raise ValueError(f"Unsupported solver: {solver!r}. Expected 'openems' or 'palace'.")
    if filter_kind not in _VALID_FILTER_KINDS:
        raise ValueError(f"Unsupported filter_kind: {filter_kind!r}.")

    caps = probe_opensource_capabilities()
    if not dry_run_export_only and not caps[solver]["available"]:
        hint = (
            "Install Python CSXCAD + openEMS bindings in the backend Python environment"
            if solver == "openems"
            else "Install both `gmsh` and `palace` binaries on PATH"
        )
        raise RuntimeError(
            f"Local {solver} solver is not installed in this environment. {hint}, "
            f"or pass dry_run_export_only=True to generate the ready-to-run simulation bundle."
        )

    # Validate & build CAD STEP + 3D model BEFORE creating the job directory so invalid payloads never leak folders!
    bundle, built_model, resolved_step, metal_parts, diel_groups, eff_z0 = prepare_openems_palace_bundle(
        filter_kind=filter_kind,
        center_freq_mhz=float(center_freq_mhz),
        bandwidth_mhz=float(bandwidth_mhz),
        geometry_payload=geometry_payload,
        step_content=step_content,
    )

    job_id = f"{solver}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = _resolve_job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=False)

    try:
        if resolved_step:
            (job_dir / "filter_model.step").write_text(resolved_step, encoding="utf-8")
        if built_model is not None:
            if metal_parts:
                _openems_geometry(metal_parts, "metal", job_dir)
                _write_ascii_stl(metal_parts, job_dir / "metal_parts.stl", "FilterMetal")
                metal_sub = Filter3DModel(
                    filter_kind=built_model.filter_kind,
                    order=built_model.order,
                    parts=tuple(metal_parts),
                    bounding_box_mm=built_model.bounding_box_mm,
                    metadata=built_model.metadata,
                )
                (job_dir / "metal_parts.step").write_text(
                    export_step_string(metal_sub, use_cadquery=False),
                    encoding="utf-8",
                )
            for grp in diel_groups:
                _openems_geometry(grp["parts"], f"dielectric_{grp['key']}", job_dir)
                _write_ascii_stl(grp["parts"], job_dir / grp["stl_file"], f"Diel_{grp['key']}")
                diel_sub = Filter3DModel(
                    filter_kind=built_model.filter_kind,
                    order=built_model.order,
                    parts=tuple(grp["parts"]),
                    bounding_box_mm=built_model.bounding_box_mm,
                    metadata=built_model.metadata,
                )
                (job_dir / grp["step_file"]).write_text(
                    export_step_string(diel_sub, use_cadquery=False),
                    encoding="utf-8",
                )
        (job_dir / "gmsh_mesh.geo").write_text(bundle["gmsh_geo"], encoding="utf-8")
        (job_dir / "palace_config.json").write_text(bundle["palace_json"], encoding="utf-8")
        (job_dir / "run_openems.py").write_text(bundle["openems_py"], encoding="utf-8")
        if bundle.get("openems_xml"):
            (job_dir / "openems_sim.xml").write_text(str(bundle["openems_xml"]), encoding="utf-8")
        xml_ports = bundle.get("openems_xml_ports")
        if isinstance(xml_ports, dict):
            for xml_name, xml_body in xml_ports.items():
                (job_dir / str(xml_name)).write_text(str(xml_body), encoding="utf-8")
        palace_meta = bundle.get("palace_meta") if isinstance(bundle.get("palace_meta"), dict) else {}
        bundle_port_mode_map = palace_meta.get("port_mode_map") if isinstance(palace_meta, dict) else None
        if solver == "palace" and isinstance(bundle_port_mode_map, dict):
            (job_dir / "palace_port_map.json").write_text(
                json.dumps(bundle_port_mode_map, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        # When exporting a Palace bundle and local Gmsh is installed, pre-generate filter_mesh.msh too
        if dry_run_export_only and solver == "palace" and caps["palace"].get("gmsh_available"):
            try:
                gmsh_bin = caps["palace"].get("gmsh_binary")
                if gmsh_bin:
                    _run_subprocess_cmd(
                        [gmsh_bin, "-3", "-format", "msh2", "-o", "filter_mesh.msh", "gmsh_mesh.geo"],
                        cwd=job_dir,
                        timeout_s=120,
                    )
                elif caps["palace"].get("gmsh_python"):
                    _run_gmsh_python(job_dir / "gmsh_mesh.geo", job_dir / "filter_mesh.msh")
            except Exception:  # noqa: BLE001
                # Non-fatal during dry-run export: .geo + palace_config.json remain intact
                pass

        created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        status: dict[str, Any] = {
            "job_id": job_id,
            "solver": solver,
            "filter_kind": filter_kind,
            "status": "completed" if dry_run_export_only else "queued",
            "created_at": created_at,
            "finished_at": created_at if dry_run_export_only else None,
            "workdir": str(job_dir),
            "files": sorted(p.name for p in job_dir.iterdir() if p.is_file()),
            "s2p_filename": None,
            "s2p_text": None,
            "stdout_tail": "",
            "stderr_tail": "",
            "error": None,
            "dry_run_export_only": dry_run_export_only,
            "port_mode_map": bundle_port_mode_map if solver == "palace" else None,
        }
        _write_status_atomic(job_dir, status)
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    # Return an immutable snapshot copy BEFORE starting background thread (prevents dict-mutation race)
    initial_snapshot = dict(status)
    if dry_run_export_only:
        prune_opensource_jobs()
        return initial_snapshot

    lock = threading.Lock()
    stop_event = threading.Event()
    with _ACTIVE_JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = {
            "stop_event": stop_event,
            "proc": None,
            "lock": lock,
            "status": status,
            "job_dir": job_dir,
        }

    def _worker() -> None:
        t0 = time.perf_counter()
        _JOB_TLS.job_id = job_id

        def _flush_live_logs(o_tail: str, e_tail: str) -> None:
            with lock:
                if status["status"] == "running":
                    status["stdout_tail"] = o_tail
                    status["stderr_tail"] = e_tail
                    status["elapsed_s"] = round(time.perf_counter() - t0, 3)
                    _write_status_atomic(job_dir, dict(status))

        _JOB_TLS.live_log_hook = _flush_live_logs
        with lock:
            if stop_event.is_set():
                status["status"] = "stopped"
                status["error"] = "任务在启动前已被用户取消。"
                status["elapsed_s"] = 0.0
                status["finished_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                _write_status_atomic(job_dir, dict(status))
                with _ACTIVE_JOBS_LOCK:
                    _ACTIVE_JOBS.pop(job_id, None)
                return
            status["status"] = "running"
            _write_status_atomic(job_dir, dict(status))
        try:
            out_chunks: list[str] = []
            err_chunks: list[str] = []
            use_native_openems_cli = False
            if solver == "openems":
                has_py = bool(caps["openems"].get("python_bindings")) and (not getattr(sys, "frozen", False))
                openems_bin = caps["openems"].get("binary")
                if has_py:
                    cmds: list[list[str]] = [[sys.executable, "run_openems.py"]]
                elif openems_bin:
                    use_native_openems_cli = True
                    xml_ports_map = bundle.get("openems_xml_ports")
                    if isinstance(xml_ports_map, dict) and xml_ports_map:
                        cmds = [[str(openems_bin), str(xname)] for xname in sorted(xml_ports_map.keys())]
                    else:
                        cmds = [[str(openems_bin), "openems_sim.xml"]]
                else:
                    raise RuntimeError("未找到可用的 openEMS 可执行程序或 Python 绑定。")
            else:
                gmsh_bin = caps["palace"].get("gmsh_binary")
                palace_bin = caps["palace"].get("palace_binary")
                via_wsl = bool(caps["palace"].get("palace_via_wsl")) or palace_bin == "wsl:palace"
                cmds = []
                if gmsh_bin:
                    cmds.append([str(gmsh_bin), "-3", "-format", "msh2", "-o", "filter_mesh.msh", "gmsh_mesh.geo"])
                elif caps["palace"].get("gmsh_python"):
                    out_chunks.append(_run_gmsh_python(job_dir / "gmsh_mesh.geo", job_dir / "filter_mesh.msh"))
                else:
                    raise RuntimeError("未找到可用的 Gmsh 网格剖分器。")
                if via_wsl:
                    wsl_dir = _win_to_wsl_path(job_dir)
                    cmds.append([
                        "wsl",
                        "-e",
                        "sh",
                        "-lc",
                        f"cd {shlex.quote(wsl_dir)} && echo $$ > .palace_wsl.pid && exec palace palace_config.json",
                    ])
                else:
                    cmds.append([str(palace_bin or "palace"), "palace_config.json"])

            for cmd in cmds:
                if stop_event.is_set():
                    raise _JobCancelledError("任务已被用户中止。")
                proc = _run_subprocess_cmd(cmd, cwd=job_dir, timeout_s=int(timeout_s))
                out_chunks.append(proc.stdout or "")
                err_chunks.append(proc.stderr or "")
                if stop_event.is_set():
                    raise _JobCancelledError("任务已被用户中止。")
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Command {' '.join(cmd)} exited with code {proc.returncode}: {(proc.stderr or '')[-400:]}"
                    )

            em_quality: dict[str, Any] = {}
            # For native openEMS.exe CLI runs, compute Touchstone .s2p from port_ut*/port_it* probes
            if solver == "openems" and use_native_openems_cli:
                meta_oems = bundle.get("openems_meta") or {}
                convert_openems_probes_to_s2p(
                    job_dir,
                    f_start_hz=float(meta_oems.get("f_start_hz", max(1e6, (center_freq_mhz - 1.5 * bandwidth_mhz) * 1e6))),
                    f_stop_hz=float(meta_oems.get("f_stop_hz", (center_freq_mhz + 1.5 * bandwidth_mhz) * 1e6)),
                    num_points=int(meta_oems.get("num_points", 201)),
                    z0_ohm=float(meta_oems.get("z0_ohm", 50.0)),
                    te10_cutoff_hz=meta_oems.get("te10_cutoff_hz"),
                    quality_out=em_quality,
                )

            # For AWS Palace, automatically convert postpro/port-S.csv into standard Touchstone .s2p/.s3p/.s4p
            if solver == "palace":
                palace_csv = job_dir / "postpro" / "port-S.csv"
                if palace_csv.is_file() and not palace_csv.is_symlink():
                    convert_palace_csv_to_s2p(
                        palace_csv,
                        job_dir / "palace_result.s2p",
                        z0_ohm=eff_z0,
                        quality_out=em_quality,
                        port_mode_map=bundle_port_mode_map if isinstance(bundle_port_mode_map, dict) else None,
                    )

            s2p_name, s2p_txt = _discover_s2p_text(job_dir)
            if not s2p_name or not s2p_txt:
                raise RuntimeError(
                    f"Solver {solver} exited 0 without producing a Touchstone .s2p/.s3p/.s4p output file in {job_dir.name}."
                )
            if not em_quality:
                m_ext = _TOUCHSTONE_EXT_RE.search(s2p_name)
                ext_ports = int(m_ext.group(1)) if m_ext is not None else 2
                if ext_ports >= 4:
                    em_quality = _audit_nport_touchstone_text(
                        s2p_txt,
                        n_ports=ext_ports,
                        solver=solver,
                        port_mode_map=(
                            bundle_port_mode_map
                            if isinstance(bundle_port_mode_map, dict)
                            else (_default_dual_mode_4port_map() if ext_ports == 4 else None)
                        ),
                    )
                else:
                    from bridge_em.em_quality import audit_touchstone_text

                    exp_ports = 3 if (filter_kind == "diplexer_manifold" or ext_ports == 3) else 2
                    em_quality = audit_touchstone_text(s2p_txt, expected_ports=exp_ports, solver=solver)
            with lock:
                if status["status"] in ("queued", "running"):
                    status["status"] = "completed"
                    status["s2p_filename"] = s2p_name
                    status["s2p_text"] = s2p_txt
                    status["em_quality"] = em_quality
                    if isinstance(em_quality.get("port_mode_map"), dict):
                        status["port_mode_map"] = em_quality["port_mode_map"]
                    status["stdout_tail"] = "\n".join(out_chunks)[-2000:]
                    status["stderr_tail"] = "\n".join(err_chunks)[-2000:]
        except _JobCancelledError as exc:
            with lock:
                if status["status"] in ("queued", "running", "stopped"):
                    status["status"] = "stopped"
                    status["error"] = str(exc)
                    if out_chunks:
                        status["stdout_tail"] = "\n".join(out_chunks)[-2000:]
                    if err_chunks:
                        status["stderr_tail"] = "\n".join(err_chunks)[-2000:]
        except Exception as exc:  # noqa: BLE001
            with lock:
                if status["status"] in ("queued", "running"):
                    status["status"] = "failed"
                    status["error"] = str(exc)
                    if out_chunks:
                        status["stdout_tail"] = "\n".join(out_chunks)[-2000:]
                    if err_chunks:
                        status["stderr_tail"] = "\n".join(err_chunks)[-2000:]
        finally:
            _JOB_TLS.job_id = None
            _JOB_TLS.live_log_hook = None
            with lock:
                status["elapsed_s"] = round(time.perf_counter() - t0, 3)
                if status.get("finished_at") is None:
                    status["finished_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                status["files"] = sorted(p.name for p in job_dir.iterdir() if p.is_file())
                _write_status_atomic(job_dir, dict(status))
            with _ACTIVE_JOBS_LOCK:
                _ACTIVE_JOBS.pop(job_id, None)

    threading.Thread(target=_worker, name=f"opensource-em-{job_id}", daemon=True).start()
    prune_opensource_jobs()
    return initial_snapshot


def prune_opensource_jobs(
    *,
    max_terminal: int = 50,
    ttl_s: float = 86400.0,
    now: float | None = None,
) -> list[str]:
    """Prune expired (TTL) and oldest excess (LRU) terminal openEMS/Palace job directories."""
    root = get_opensource_jobs_root()
    if not root.is_dir():
        return []
    t_now = time.time() if now is None else float(now)
    max_keep = max(0, int(max_terminal))
    ttl = max(0.0, float(ttl_s))

    with _ACTIVE_JOBS_LOCK:
        active_names = set(_ACTIVE_JOBS.keys())

    terminal: list[tuple[Path, float]] = []
    for child in root.iterdir():
        if not child.is_dir() or child.is_symlink():
            continue
        if child.name in active_names:
            continue
        try:
            mtime = float(child.stat().st_mtime)
        except OSError:
            continue
        sf = child / "status.json"
        if not sf.is_file():
            # Grace window for newly created job directories before first status.json flush
            if (t_now - mtime) < 60.0:
                continue
        else:
            try:
                st = json.loads(sf.read_text(encoding="utf-8"))
                if not isinstance(st, dict) or st.get("status") in ("queued", "running"):
                    # Non-active crashed/orphaned jobs older than ttl (or >=10min if ttl==0) are safe to reap
                    stale_limit = max(600.0, ttl) if ttl > 0.0 else 600.0
                    if (t_now - mtime) < stale_limit:
                        continue
            except Exception:  # noqa: BLE001
                # Short grace window for mid-flush writes; reap permanently corrupt files once stale
                if (t_now - mtime) < max(600.0, ttl if ttl > 0.0 else 600.0):
                    continue
        terminal.append((child, mtime))

    to_remove: list[Path] = []
    survivors: list[tuple[Path, float]] = []
    for path, mtime in terminal:
        if ttl > 0.0 and (t_now - mtime) > ttl:
            to_remove.append(path)
        else:
            survivors.append((path, mtime))

    if len(survivors) > max_keep:
        survivors.sort(key=lambda pair: pair[1])
        to_remove.extend(p for p, _ in survivors[: len(survivors) - max_keep])

    removed: list[str] = []
    for path in to_remove:
        try:
            shutil.rmtree(path, ignore_errors=False)
            removed.append(path.name)
        except OSError:
            pass
    return removed


def get_opensource_em_job(job_id: str) -> dict[str, Any]:
    """Read persistent status & discovered `.s2p` output for an openEMS/Palace job."""
    job_dir = _resolve_job_dir(job_id)
    status_path = job_dir / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"Open-source EM job '{job_id}' not found.")
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            return json.loads(status_path.read_text(encoding="utf-8"))
        except (PermissionError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(0.015 * (attempt + 1))
    assert last_err is not None
    raise last_err


def stop_opensource_em_job(job_id: str) -> dict[str, Any]:
    """Request immediate cancellation of a running openEMS/Palace job without overwriting terminal results."""
    job_dir = _resolve_job_dir(job_id)
    proc_to_kill: subprocess.Popen[str] | None = None
    job_lock: threading.Lock | None = None
    job_status: dict[str, Any] | None = None
    with _ACTIVE_JOBS_LOCK:
        rec = _ACTIVE_JOBS.get(job_id)
        if rec is not None:
            ev = rec.get("stop_event")
            if isinstance(ev, threading.Event):
                ev.set()
            proc_to_kill = rec.get("proc")
            job_lock = rec.get("lock")
            job_status = rec.get("status")
    _terminate_wsl_palace_if_present(job_dir)
    if proc_to_kill is not None:
        _terminate_proc_tree(proc_to_kill)
    if job_lock is not None and job_status is not None:
        with job_lock:
            if job_status.get("status") in ("queued", "running"):
                job_status["status"] = "stopped"
                job_status["error"] = "任务已被用户中止。"
                job_status["finished_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                _write_status_atomic(job_dir, dict(job_status))
            return dict(job_status)
    # Job is not active in memory (already finished and persisted before popping _ACTIVE_JOBS,
    # or orphaned from a previous process): preserve any terminal status & .s2p/.s3p output.
    cur = get_opensource_em_job(job_id)
    if cur.get("status") in ("queued", "running"):
        cur["status"] = "stopped"
        cur["error"] = "任务已被用户中止。"
        cur["finished_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        _write_status_atomic(job_dir, cur)
    return cur


def shutdown_all_opensource_em_jobs() -> int:
    """Gracefully terminate all active openEMS/Gmsh/Palace subprocess trees on app shutdown."""
    with _ACTIVE_JOBS_LOCK:
        active_ids = list(_ACTIVE_JOBS.keys())
    stopped = 0
    for jid in active_ids:
        try:
            stop_opensource_em_job(jid)
            stopped += 1
        except Exception:
            continue
    return stopped


def build_opensource_bundle_zip(job_id: str) -> tuple[str, bytes]:
    """Package all non-symlink files inside an openEMS/Palace job directory into a downloadable ZIP."""
    job_dir = _resolve_job_dir(job_id)
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Open-source EM job '{job_id}' not found.")
    root_res = job_dir.resolve()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(root_res.rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            p_res = p.resolve()
            if not p_res.is_relative_to(root_res):
                continue
            arcname = p_res.relative_to(root_res).as_posix()
            zf.write(p_res, arcname=arcname)
    return f"{job_dir.name}_bundle.zip", buf.getvalue()
