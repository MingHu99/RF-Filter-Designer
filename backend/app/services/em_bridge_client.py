"""Graceful HTTP client for the independent bridge_em service with local CAD fallback.

Kept strictly outside app.core so backend/app/core/ remains zero-IO and
Phase 1-4 operate with zero errors even when bridge_em or HFSS is not installed.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import Any

from app.runtime_paths import ensure_bundle_root_on_sys_path, get_bundle_root

BRIDGE_EM_URL = os.environ.get("BRIDGE_EM_URL", "http://127.0.0.1:8010")
_PROJECT_ROOT = get_bundle_root()
_BRIDGE_RETRY_COOLDOWN_SEC = 30.0
_bridge_unreachable_until: float = 0.0
_MESH_CACHE_MAX = 32
_mesh_cache_lock = threading.Lock()
_mesh_cache: OrderedDict[str, str] = OrderedDict()


def clear_3d_mesh_cache() -> None:
    """Clear the bounded in-memory Three.js 3D mesh cache."""
    with _mesh_cache_lock:
        _mesh_cache.clear()


def _mesh_cache_key(payload: dict[str, Any]) -> str | None:
    try:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _ensure_project_root_on_path() -> None:
    ensure_bundle_root_on_sys_path()


def _should_skip_remote_bridge(*, force_probe: bool = False) -> bool:
    """Avoid Windows 2-second localhost TCP connect-refused stalls when standalone bridge_em (:8010) is absent."""
    explicit_bridge = bool(os.environ.get("BRIDGE_EM_URL", "").strip())
    if not explicit_bridge and (
        os.environ.get("RF_OFFLINE_DESKTOP") == "1" or getattr(sys, "frozen", False)
    ):
        return True
    if not force_probe and time.monotonic() < _bridge_unreachable_until:
        return True
    return False


def probe_em_bridge(timeout_sec: float = 0.25) -> dict[str, Any]:
    """Non-blocking probe of the independent bridge_em process; never raises."""
    global _bridge_unreachable_until
    if not _should_skip_remote_bridge(force_probe=False):
        try:
            with urllib.request.urlopen(f"{BRIDGE_EM_URL}/health", timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                _bridge_unreachable_until = 0.0
                return {
                    "bridge_reachable": True,
                    "bridge_url": BRIDGE_EM_URL,
                    "bridge_health": data,
                    "fallback_available": True,
                }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            _bridge_unreachable_until = time.monotonic() + _BRIDGE_RETRY_COOLDOWN_SEC
    # Local detection fallback without crashing main backend
    _ensure_project_root_on_path()
    try:
        solvers_mod = importlib.import_module("bridge_em.solvers")
        local_solvers = solvers_mod.detect_local_solvers()
    except (ImportError, OSError, AttributeError):
        local_solvers = {"surrogate_em": {"available": True, "kind": "builtin"}}
    return {
        "bridge_reachable": False,
        "bridge_url": BRIDGE_EM_URL,
        "bridge_health": None,
        "local_solvers": local_solvers,
        "fallback_available": True,
    }


def _post_bridge(path: str, payload: dict[str, Any], timeout_sec: float = 1.5) -> dict[str, Any] | None:
    global _bridge_unreachable_until
    if _should_skip_remote_bridge(force_probe=False):
        return None
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BRIDGE_EM_URL}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            _bridge_unreachable_until = 0.0
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        _bridge_unreachable_until = time.monotonic() + _BRIDGE_RETRY_COOLDOWN_SEC
        return None


def build_3d_geometry_mesh(payload: dict[str, Any]) -> dict[str, Any]:
    """Build parametric 3D Three.js mesh JSON via bridge_em or local bridge_em.model_factory.

    Uses a bounded thread-safe LRU cache keyed by canonicalized payload hash so repeated
    preview/BOM refreshes with unchanged geometry return immediately.
    """
    cache_key = _mesh_cache_key(payload)
    if cache_key is not None:
        with _mesh_cache_lock:
            cached_json = _mesh_cache.get(cache_key)
            if cached_json is not None:
                _mesh_cache.move_to_end(cache_key)
                return json.loads(cached_json)

    remote = _post_bridge("/geometry/build", payload)
    if remote is not None:
        result = remote
    else:
        _ensure_project_root_on_path()
        mf = importlib.import_module("bridge_em.model_factory")
        geom = importlib.import_module("bridge_em.geometry_3d")
        model = mf.build_model_from_payload(payload)
        verify_wt = bool(payload.get("verify_watertight", True))
        binary_bufs = payload.get("mesh_encoding") == "f32_b64"
        result = geom.model_to_three_mesh_dict(
            model,
            verify_watertight=verify_wt,
            binary_buffers=binary_bufs,
        )

    if cache_key is not None:
        encoded = json.dumps(result, separators=(",", ":"))
        with _mesh_cache_lock:
            _mesh_cache[cache_key] = encoded
            _mesh_cache.move_to_end(cache_key)
            while len(_mesh_cache) > _MESH_CACHE_MAX:
                _mesh_cache.popitem(last=False)

    return result


def export_3d_geometry_file(payload: dict[str, Any]) -> dict[str, Any]:
    """Export parametric 3D .step, .dxf, 2D blueprint .svg, or Gerber RS-274X + Excellon (.json / .zip)."""
    fmt = str(payload.get("fmt") or "step")
    if fmt not in ("gerber_zip", "svg"):
        remote = _post_bridge("/geometry/export", payload)
        if remote is not None:
            return remote

    _ensure_project_root_on_path()
    mf = importlib.import_module("bridge_em.model_factory")
    geom = importlib.import_module("bridge_em.geometry_3d")
    filter_kind = str(payload.get("filter_kind") or "coaxial_cavity")
    order = int(payload.get("order") or 4)
    model = mf.build_model_from_payload(payload)
    if fmt == "gerber":
        gerb = importlib.import_module("bridge_em.gerber_export")
        bundle = gerb.export_pcb_gerber_bundle(model)
        content = json.dumps(bundle["files"], ensure_ascii=False, indent=2)
        return {
            "format": "gerber",
            "filename": f"{filter_kind}_order{order}_gerber.json",
            "files": bundle["files"],
            "summary": bundle["summary"],
            "content": content,
            "bytes": len(content.encode("utf-8")),
        }
    if fmt == "gerber_zip":
        import base64
        import io
        import zipfile

        gerb = importlib.import_module("bridge_em.gerber_export")
        pcb_bom_mod = importlib.import_module("bridge_em.pcb_bom")
        bundle = gerb.export_pcb_gerber_bundle(model)
        bom = pcb_bom_mod.build_pcb_fabrication_bom(model)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for gname, gcontent in sorted((bundle.get("files") or {}).items()):
                zf.writestr(gname, str(gcontent).encode("utf-8"))
            zf.writestr("README_PCB_FAB_BOM.md", str(bom.get("markdown", "")).encode("utf-8"))
            if bom.get("csv"):
                zf.writestr("pcb_drill_dimensions.csv", str(bom["csv"]).encode("utf-8"))
        zip_bytes = buf.getvalue()
        return {
            "format": "gerber_zip",
            "filename": f"{filter_kind}_order{order}_gerber_pack.zip",
            "content_b64": base64.b64encode(zip_bytes).decode("ascii"),
            "file_count": len(bundle.get("files") or {}) + 2,
            "summary": bundle.get("summary") or {},
            "bytes": len(zip_bytes),
        }
    if fmt == "svg":
        svg_mod = importlib.import_module("bridge_em.pcb_svg_drawing")
        svg_txt = svg_mod.export_planar_siw_svg_string(
            model,
            dark_mode=bool(payload.get("svg_dark_mode", False)),
        )
        return {
            "format": "svg",
            "filename": f"{filter_kind}_order{order}_blueprint_2d.svg",
            "content": svg_txt,
            "bytes": len(svg_txt.encode("utf-8")),
        }
    content = geom.export_step_string(model) if fmt == "step" else geom.export_dxf_string(model)
    ext = "step" if fmt == "step" else "dxf"
    return {
        "format": fmt,
        "filename": f"{filter_kind}_order{order}.{ext}",
        "content": content,
        "bytes": len(content.encode("utf-8")),
    }


def generate_solver_scripts(
    solver: str,
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    design_dict: dict[str, Any],
    study_type: str = "driven_modal",
    aedt_version: str | None = None,
) -> dict[str, Any]:
    """Generate pyAEDT (HFSS) or Gmsh/openEMS/AWS Palace script bundle."""
    _ensure_project_root_on_path()
    solvers = importlib.import_module("bridge_em.solvers")
    if solver == "pyaedt":
        return {
            "solver": "pyaedt",
            "script": solvers.build_pyaedt_hfss_script(
                filter_kind=filter_kind,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                design_dict=design_dict,
                study_type=study_type,
                aedt_version=aedt_version,
            ),
        }
    os_runner = importlib.import_module("bridge_em.opensource_runner")
    if isinstance(design_dict, dict) and design_dict:
        try:
            pl = dict(design_dict)
            pl.setdefault("filter_kind", filter_kind)
            pl.setdefault("center_freq_mhz", center_freq_mhz)
            pl.setdefault("bandwidth_mhz", bandwidth_mhz)
            bundle_real, *_ = os_runner.prepare_openems_palace_bundle(
                filter_kind=filter_kind,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                geometry_payload=pl,
            )
            return {
                "solver": solver,
                "artifacts": bundle_real,
            }
        except Exception:  # noqa: BLE001
            pass
    return {
        "solver": solver,
        "artifacts": solvers.build_openems_palace_bundle(
            filter_kind=filter_kind,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=float((design_dict or {}).get("z0_ohm") or 50.0),
        ),
    }


def list_local_hfss_installations() -> list[dict[str, Any]]:
    """Return all auto-detected local Ansys AEDT / HFSS versions (2018-2026.1+)."""
    _ensure_project_root_on_path()
    solvers = importlib.import_module("bridge_em.solvers")
    return list(solvers.discover_aedt_installations())


def launch_local_hfss_automation(
    payload: dict[str, Any],
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    study_type: str = "driven_modal",
    run_simulation: bool = False,
    non_graphical: bool = False,
    half_symmetry: bool = False,
    symmetry_mode: str = "auto",
    aedt_version: str | None = None,
    aedt_exe_path: str | None = None,
) -> dict[str, Any]:
    """Build 1:1 STEP, generate universal native AEDT script, and launch local Ansys HFSS."""
    _ensure_project_root_on_path()
    mf = importlib.import_module("bridge_em.model_factory")
    geom = importlib.import_module("bridge_em.geometry_3d")
    solvers = importlib.import_module("bridge_em.solvers")
    filter_kind = str(payload.get("filter_kind") or "coaxial_cavity")
    order = int(payload.get("order") or 4)
    native_coax_spec = None
    model = None
    step_content = ""
    if filter_kind == "coaxial_cavity":
        coax_params = mf.build_coax_params_from_payload(payload)
        native_coax_spec = solvers.extract_native_coax_hfss_spec(
            coax_params,
            half_symmetry=half_symmetry,
            symmetry_mode=symmetry_mode,
        )
    else:
        if half_symmetry:
            raise ValueError("半模型对称加速目前仅支持同轴腔体滤波器（coaxial_cavity）。")
        model = mf.build_model_from_payload(payload)
        step_content = geom.export_step_string(model)
    return solvers.launch_local_hfss_job(
        model=model,
        step_content=step_content,
        filter_kind=filter_kind,
        order=order,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        housing_material=str(payload.get("housing_material") or "silver"),
        resonator_material=payload.get("resonator_material"),
        screw_material=str(payload.get("screw_material") or "silver"),
        waveport_deembed=bool(payload.get("waveport_deembed", True)),
        study_type=study_type,
        run_simulation=run_simulation,
        non_graphical=non_graphical,
        aedt_version=aedt_version,
        aedt_exe_path=aedt_exe_path,
        native_coax_spec=native_coax_spec,
    )


def get_local_hfss_job_status(job_id: str) -> dict[str, Any]:
    """Read live milestone status for a launched local HFSS automation job."""
    _ensure_project_root_on_path()
    solvers = importlib.import_module("bridge_em.solvers")
    return dict(solvers.read_hfss_job_status(job_id))


def cancel_local_hfss_job(job_id: str) -> dict[str, Any]:
    """Cancel a running local HFSS automation job and release its lease."""
    _ensure_project_root_on_path()
    solvers = importlib.import_module("bridge_em.solvers")
    return dict(solvers.cancel_local_hfss_job(job_id))


def update_local_hfss_design_variables(
    *,
    variables: dict[str, str],
    design_name: str | None = None,
    odd_design_name: str | None = None,
    run_simulation: bool = False,
    aedt_version: str | None = None,
    aedt_exe_path: str | None = None,
) -> dict[str, Any]:
    """Update local design variables directly inside an open HFSS window via COM (no relaunch)."""
    _ensure_project_root_on_path()
    solvers = importlib.import_module("bridge_em.solvers")
    return dict(
        solvers.update_local_hfss_variables(
            variables=variables,
            design_name=design_name,
            odd_design_name=odd_design_name,
            run_simulation=run_simulation,
            aedt_version=aedt_version,
            aedt_exe_path=aedt_exe_path,
        )
    )


def pull_local_hfss_s2p_result(
    *,
    design_name: str | None = None,
    odd_design_name: str | None = None,
    aedt_version: str | None = None,
    aedt_exe_path: str | None = None,
) -> dict[str, Any]:
    """Pull solved Touchstone S2P directly from an active local HFSS window via COM."""
    _ensure_project_root_on_path()
    solvers = importlib.import_module("bridge_em.solvers")
    return dict(
        solvers.pull_local_hfss_s2p(
            design_name=design_name,
            odd_design_name=odd_design_name,
            aedt_version=aedt_version,
            aedt_exe_path=aedt_exe_path,
        )
    )


def get_latest_local_hfss_s2p() -> dict[str, Any]:
    """Return the most recently exported local HFSS .s2p result from exports/hfss_jobs."""
    _ensure_project_root_on_path()
    solvers = importlib.import_module("bridge_em.solvers")
    return dict(solvers.get_latest_hfss_s2p())
