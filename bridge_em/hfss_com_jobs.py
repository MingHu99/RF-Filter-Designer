"""Local Ansys HFSS / AEDT job launcher, COM variable hot-update, and S2P pull routines."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from bridge_em.aedt_discovery import (
    discover_aedt_installations as _discover_aedt_installations,
    find_aedt_python as _find_aedt_python,
    is_aedt_running as _is_aedt_running,
)
from bridge_em.aedt_universal_template import build_universal_aedt_script
from bridge_em.coax_native_hfss_spec import extract_coaxial_port_planes
from bridge_em.hfss_scripts import (
    build_hfss_pull_s2p_script,
    build_hfss_update_variables_script,
)

_HFSS_COM_LOCK = threading.Lock()
_ACTIVE_HFSS_PROCS_LOCK = threading.Lock()
_ACTIVE_HFSS_PROCS: dict[str, subprocess.Popen[Any]] = {}


def _solvers_attr(name: str, default: Any) -> Any:
    """Allow legacy monkeypatching on ``bridge_em.solvers.<name>`` to transparently apply here."""
    mod = sys.modules.get("bridge_em.solvers")
    return getattr(mod, name, default) if mod is not None else default


def discover_aedt_installations(*args: Any, **kwargs: Any) -> Any:
    fn = _solvers_attr("discover_aedt_installations", _discover_aedt_installations)
    if fn is discover_aedt_installations:
        fn = _discover_aedt_installations
    return fn(*args, **kwargs)


def find_aedt_python(*args: Any, **kwargs: Any) -> Any:
    fn = _solvers_attr("find_aedt_python", _find_aedt_python)
    if fn is find_aedt_python:
        fn = _find_aedt_python
    return fn(*args, **kwargs)


def is_aedt_running(*args: Any, **kwargs: Any) -> Any:
    fn = _solvers_attr("is_aedt_running", _is_aedt_running)
    if fn is is_aedt_running:
        fn = _is_aedt_running
    return fn(*args, **kwargs)


def launch_local_hfss_job(
    *,
    model: Any,
    step_content: str,
    filter_kind: str,
    order: int,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    housing_material: str = "silver",
    resonator_material: str | None = None,
    screw_material: str | None = None,
    waveport_deembed: bool | None = None,
    study_type: str = "driven_modal",
    run_simulation: bool = False,
    non_graphical: bool = False,
    aedt_exe_path: str | None = None,
    aedt_version: str | None = None,
    exports_root: Path | None = None,
    native_coax_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export native AEDT script (fast analytic ACIS primitives for coaxial, STEP fallback otherwise) and launch HFSS."""
    installs = discover_aedt_installations()
    chosen_exe: Path | None = None
    chosen_ver = aedt_version or "custom"

    if aedt_exe_path and aedt_exe_path.strip():
        from bridge_em.aedt_discovery import validate_aedt_exe_path

        chosen_exe = validate_aedt_exe_path(aedt_exe_path)
    else:
        if aedt_version:
            matched = next((i for i in installs if i["version"] == aedt_version), None)
            if matched:
                chosen_exe = Path(matched["exe_path"])
                chosen_ver = matched["version"]
        if chosen_exe is None and installs:
            chosen_exe = Path(installs[0]["exe_path"])
            chosen_ver = installs[0]["version"]

    if chosen_exe is None:
        raise ValueError(
            "未在本机自动检测到 Ansys AEDT (ansysedt.exe) 或旧版 HFSS 11–15 (hfss.exe)。请在界面中手动指定可执行文件路径。"
        )

    from bridge_em.aedt_discovery import infer_legacy_hfss_major, is_legacy_hfss_exe
    from bridge_em.hfss_storage import (
        acquire_job_lease,
        get_hfss_jobs_root,
        prune_hfss_jobs,
        release_job_lease,
        write_json_atomic,
    )

    is_legacy_hfss = is_legacy_hfss_exe(chosen_exe)
    legacy_major = infer_legacy_hfss_major(chosen_exe, chosen_ver) if is_legacy_hfss else None
    if is_legacy_hfss and chosen_ver == "custom" and legacy_major is not None:
        chosen_ver = f"HFSS {legacy_major}.0"

    aedt_py = find_aedt_python(chosen_exe)
    legacy_needs_com = is_legacy_hfss and (legacy_major is not None and legacy_major < 13)
    if legacy_needs_com and aedt_py is None:
        raise ValueError(
            f"检测到旧版 {chosen_ver} (HFSS {legacy_major})，该版本内置脚本引擎仅支持 VBScript 而非 IronPython。"
            "请在后端 Python 环境中安装 pywin32 (`pip install pywin32`)，即可通过 COM (AnsoftHfss.HfssScriptInterface) 外部驱动 HFSS 11/12 建模与仿真。"
        )

    base_dir = exports_root or get_hfss_jobs_root()
    job_id = f"hfss_{filter_kind}_n{order}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = base_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    acquire_job_lease(job_dir, job_id, kind="launch")
    try:
        prune_hfss_jobs(mode="policy", base_dir=base_dir)
    except Exception:
        pass

    step_file = job_dir / f"{filter_kind}_order{order}.step"
    project_ext = ".hfss" if is_legacy_hfss else ".aedt"
    project_file = job_dir / f"RF_Filter_{filter_kind}_order{order}{project_ext}"
    touchstone_ext = "s3p" if filter_kind == "diplexer_manifold" else "s2p"
    s2p_file = job_dir / f"{filter_kind}_order{order}_hfss.{touchstone_ext}"
    status_file = job_dir / "hfss_status.json"
    script_file = job_dir / "auto_hfss_run.py"

    if step_content:
        step_file.write_text(step_content, encoding="utf-8")
    is_microstrip_bandstop = (
        filter_kind == "bandstop_notch"
        and model is not None
        and (
            str(model.metadata.get("style") or model.metadata.get("implementation_style") or "") == "microstrip_stub"
            or any("bs_ms_through_line" in p.id.lower() for p in model.parts)
        )
    )
    if (
        filter_kind in ("coaxial_cavity", "dielectric_resonator", "diplexer_manifold")
        or (filter_kind == "bandstop_notch" and not is_microstrip_bandstop)
    ) and native_coax_spec is None and model is not None:
        port_planes = extract_coaxial_port_planes(model)
    elif filter_kind == "waveguide_circular" and model is not None:
        cwg_body = [
            p for p in model.parts
            if not any(tok in p.id.lower() for tok in ("dowel", "bolt", "fastener"))
        ] or list(model.parts)
        cx0 = min(p.bounds_mm[0][0] for p in cwg_body)
        cx1 = max(p.bounds_mm[1][0] for p in cwg_body)
        wg_r = max(0.25, float(model.metadata.get("radius_mm") or 0.5 * float(model.metadata.get("diameter_mm") or 22.0)))
        wg_tw_c = max(0.4, float(model.metadata.get("wall_thickness_mm") or 2.0))
        flange_t_c = max(1.0, min(4.5, 1.5 * wg_tw_c))
        port_stub_c = float(model.metadata.get("port_stub_length_mm") or 7.0)
        deemb_c = port_stub_c + flange_t_c
        n_modes_c = 2 if bool(model.metadata.get("dual_mode", False)) else 1
        port_planes = [
            {
                "name": "Port1",
                "port_kind": "waveguide_circular",
                "axis": "X",
                "sign": -1.0,
                "center_mm": [round(float(cx0), 4), 0.0, 0.0],
                "radius_mm": round(float(wg_r), 4),
                "barrel_radius_mm": round(float(wg_r + wg_tw_c + 1.5), 4),
                "deembed_mm": round(float(deemb_c), 4),
                "num_modes": n_modes_c,
            },
            {
                "name": "Port2",
                "port_kind": "waveguide_circular",
                "axis": "X",
                "sign": 1.0,
                "center_mm": [round(float(cx1), 4), 0.0, 0.0],
                "radius_mm": round(float(wg_r), 4),
                "barrel_radius_mm": round(float(wg_r + wg_tw_c + 1.5), 4),
                "deembed_mm": round(float(deemb_c), 4),
                "num_modes": n_modes_c,
            },
        ]
    else:
        port_planes = []
    planned_ports = (
        [p["name"] for p in native_coax_spec["ports"]]
        if native_coax_spec is not None
        else [p["name"] for p in port_planes]
    )
    bbox_min = tuple(float(x) for x in model.bounding_box_min) if model is not None else (0.0, 0.0, 0.0)
    bbox_max = tuple(float(x) for x in model.bounding_box_max) if model is not None else (10.0, 10.0, 10.0)
    attach_existing = (
        (legacy_needs_com and aedt_py is not None)
        or ((not non_graphical) and is_aedt_running() and (aedt_py is not None))
    )
    com_prog_id = (
        "AnsoftHfss.HfssScriptInterface"
        if is_legacy_hfss
        else (
            f"Ansoft.ElectronicsDesktop.{chosen_ver}"
            if re.match(r"^\d{4}\.\d+$", str(chosen_ver))
            else "Ansoft.ElectronicsDesktop"
        )
    )
    com_lock_file = base_dir / ".hfss_com.lock"
    design_suffix = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:4]}"
    is_half_sym = bool(native_coax_spec and native_coax_spec.get("half_symmetry"))
    sym_mode_kind = str(
        (native_coax_spec or {}).get("symmetry_mode")
        or ("even_odd" if is_half_sym else "none")
    )
    if is_half_sym and sym_mode_kind == "longitudinal_h":
        planned_design_name = f"RF_Filter_{filter_kind}_N{order}_{design_suffix}_Half_H"
        planned_odd_design_name = None
        half_tag = "Y=0 纵向磁壁半模型（单次双端口求解）"
    elif is_half_sym:
        planned_design_name = f"RF_Filter_{filter_kind}_N{order}_{design_suffix}_Even_H"
        planned_odd_design_name = f"RF_Filter_{filter_kind}_N{order}_{design_suffix}_Odd_E"
        half_tag = "半模型奇偶模（仅建一半）"
    else:
        planned_design_name = f"RF_Filter_{filter_kind}_N{order}_{design_suffix}"
        planned_odd_design_name = None
        half_tag = "极速原生解析几何"
    is_native_planar_siw = (
        model is not None
        and (
            filter_kind == "siw_cavity"
            or filter_kind.startswith("microstrip_")
            or is_microstrip_bandstop
        )
    )
    if is_native_planar_siw:
        from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script

        planned_design_name = f"RF_Filter_{filter_kind}_N{order}_{design_suffix}"
        planned_odd_design_name = None
        half_tag = "原生 SIW 参数化建模" if filter_kind == "siw_cavity" else "原生微带平面参数化建模"
        planned_ports = [f"Port{i + 1}" for i in range(max(2, len(model.metadata.get("port_specs") or ())))]
        script_text = build_native_planar_or_siw_hfss_script(
            model,
            project_path=str(project_file),
            s2p_out_path=str(s2p_file),
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            design_suffix=design_suffix,
            waveport_deembed=True if waveport_deembed is None else bool(waveport_deembed),
            run_simulation=run_simulation,
            status_path=str(status_file),
            attach_existing=attach_existing,
            com_prog_id=com_prog_id,
            com_lock_path=str(com_lock_file),
        )
    elif filter_kind == "waveguide_iris" and model is not None and isinstance(model.metadata, dict) and model.metadata.get("cavity_lengths_mm"):
        from bridge_em.waveguide_3d import WaveguideIris3DParams, build_native_waveguide_hfss_script

        wg_meta = model.metadata
        raw_ci = wg_meta.get("cross_iris") or []
        ci_tuple = tuple(
            (int(item[0]), int(item[1]), float(item[2]))
            for item in raw_ci
            if isinstance(item, (list, tuple)) and len(item) >= 3
        )
        raw_neg = wg_meta.get("negative_cross_pairs") or []
        neg_tuple = tuple(
            (int(pair[0]), int(pair[1]))
            for pair in raw_neg
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        )
        wg_params = WaveguideIris3DParams(
            order=int(model.order),
            a_mm=float(wg_meta["a_mm"]),
            b_mm=float(wg_meta["b_mm"]),
            cavity_lengths_mm=tuple(float(v) for v in wg_meta["cavity_lengths_mm"]),
            iris_widths_mm=tuple(float(v) for v in wg_meta["iris_widths_mm"]),
            iris_thickness_mm=float(wg_meta.get("iris_thickness_mm", 1.0)),
            wall_thickness_mm=float(wg_meta.get("wall_thickness_mm", 1.6)),
            port_stub_length_mm=float(wg_meta.get("port_stub_length_mm", 6.0)),
            band_name=str(wg_meta.get("band_name", "WR-90")),
            flange_style=str(wg_meta.get("flange_style", "UG-39/U")),
            housing_material=str(housing_material or wg_meta.get("housing_material", "silver")),
            cross_iris=ci_tuple,
            negative_cross_pairs=neg_tuple,
        )
        planned_design_name = f"RF_Filter_waveguide_iris_N{order}_{design_suffix}"
        planned_odd_design_name = None
        half_tag = "原生波导膜片参数化建模"
        planned_ports = ["Port1", "Port2"]
        script_text = build_native_waveguide_hfss_script(
            wg_params,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            project_path=str(project_file),
            s2p_path=str(s2p_file),
            design_name=planned_design_name,
            run_simulation=run_simulation,
            waveport_deembed=True if waveport_deembed is None else bool(waveport_deembed),
            status_path=str(status_file),
            attach_existing=attach_existing,
            com_prog_id=com_prog_id,
            com_lock_path=str(com_lock_file),
        )
    else:
        script_text = build_universal_aedt_script(
            filter_kind=filter_kind,
            order=order,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            step_path=str(step_file),
            project_path=str(project_file),
            s2p_path=str(s2p_file),
            status_path=str(status_file),
            bbox_min_mm=bbox_min,
            bbox_max_mm=bbox_max,
            port_planes=port_planes,
            housing_material=housing_material,
            resonator_material=resonator_material,
            screw_material=screw_material,
            waveport_deembed=waveport_deembed,
            study_type=study_type,
            run_simulation=run_simulation,
            native_coax_spec=native_coax_spec,
            com_prog_id=com_prog_id,
            attach_existing=attach_existing,
            com_lock_path=str(com_lock_file),
            design_suffix=design_suffix,
            ceramic_er=float(model.metadata["ceramic_er"]) if (model is not None and "ceramic_er" in model.metadata) else None,
            ceramic_tan_d=float(model.metadata["ceramic_tan_d"]) if (model is not None and "ceramic_tan_d" in model.metadata) else None,
            substrate_er=float(model.metadata["substrate_er"]) if (model is not None and "substrate_er" in model.metadata) else None,
            substrate_tan_d=float(model.metadata["substrate_tan_d"]) if (model is not None and "substrate_tan_d" in model.metadata) else None,
            top_diel_er=(
                float(model.metadata["top_diel_er"])
                if (model is not None and model.metadata.get("top_diel_enabled"))
                else (
                    float(native_coax_spec["top_dielectric"]["er"])
                    if (isinstance(native_coax_spec, dict) and (native_coax_spec.get("top_dielectric") or {}).get("enabled"))
                    else None
                )
            ),
            top_diel_tan_d=(
                float(model.metadata["top_diel_tan_d"])
                if (model is not None and model.metadata.get("top_diel_enabled"))
                else (
                    float(native_coax_spec["top_dielectric"]["tan_d"])
                    if (isinstance(native_coax_spec, dict) and (native_coax_spec.get("top_dielectric") or {}).get("enabled"))
                    else None
                )
            ),
        )
    script_file.write_text(script_text, encoding="utf-8")

    initial_status = {
        "job_id": job_id,
        "stage": "launched",
        "message": (
            f"检测到 Ansys AEDT {chosen_ver} 已打开，直接接入当前 HFSS 窗口执行{half_tag}建模（不重开软件）..."
            if attach_existing
            else f"已启动 Ansys AEDT {chosen_ver}，正在执行{half_tag}建模与端口设置..."
        ),
        "attach_mode": "existing_session" if attach_existing else "new_process",
        "half_symmetry": is_half_sym,
        "symmetry_mode": sym_mode_kind,
        "design_name": planned_design_name,
        "odd_design_name": planned_odd_design_name,
        "aedt_version": chosen_ver,
        "exe_path": str(chosen_exe),
        "job_dir": str(job_dir),
        "step_path": str(step_file) if step_content else None,
        "script_path": str(script_file),
        "project_path": str(project_file),
        "s2p_path": str(s2p_file),
        "ports_planned": planned_ports,
    }
    write_json_atomic(status_file, initial_status)

    if attach_existing and aedt_py is not None:
        cmd = [str(aedt_py), str(script_file)]
    else:
        cmd = [str(chosen_exe)]
        if non_graphical:
            cmd.extend(["-ng", "-RunScriptAndExit", str(script_file)])
        else:
            cmd.extend(["-RunScript", str(script_file)])

    if attach_existing and aedt_py is not None:
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        creation_flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    try:
        with _HFSS_COM_LOCK:
            proc = subprocess.Popen(
                cmd,
                cwd=str(job_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
    except Exception:
        release_job_lease(job_dir)
        raise
    with _ACTIVE_HFSS_PROCS_LOCK:
        _ACTIVE_HFSS_PROCS[job_id] = proc
    initial_status["pid"] = proc.pid
    acquire_job_lease(job_dir, job_id, kind="launch", pid=proc.pid)
    write_json_atomic(status_file, initial_status)
    return initial_status



def update_local_hfss_variables(
    *,
    variables: dict[str, str],
    design_name: str | None = None,
    odd_design_name: str | None = None,
    run_simulation: bool = False,
    aedt_version: str | None = None,
    aedt_exe_path: str | None = None,
    exports_root: Path | None = None,
) -> dict[str, Any]:
    """Push updated local design variables directly into an open HFSS window via COM (no relaunch)."""
    if not variables:
        raise ValueError("variables must be a non-empty dictionary.")
    installs = discover_aedt_installations()
    chosen_exe: Path | None = None
    chosen_ver = aedt_version or "custom"
    if aedt_exe_path and aedt_exe_path.strip():
        from bridge_em.aedt_discovery import validate_aedt_exe_path

        chosen_exe = validate_aedt_exe_path(aedt_exe_path)
    else:
        if aedt_version:
            matched = next((i for i in installs if i["version"] == aedt_version), None)
            if matched:
                chosen_exe = Path(matched["exe_path"])
                chosen_ver = matched["version"]
        if chosen_exe is None and installs:
            chosen_exe = Path(installs[0]["exe_path"])
            chosen_ver = installs[0]["version"]
    if chosen_exe is None:
        raise ValueError("未检测到本机 Ansys HFSS 安装路径。")
    aedt_py = find_aedt_python(chosen_exe)
    if aedt_py is None:
        raise ValueError("未在 Ansys 安装目录中找到内置 CPython (win32com)，请先使用一键建模启动 HFSS。")
    if not is_aedt_running():
        raise ValueError("当前未检测到运行中的 HFSS 窗口，请先点击「一键接入 HFSS 极速建模+设端口」创建模型。")

    from bridge_em.hfss_storage import (
        acquire_job_lease,
        get_hfss_jobs_root,
        prune_hfss_jobs,
        release_job_lease,
        write_json_atomic,
    )

    base_dir = exports_root or get_hfss_jobs_root()
    job_id = f"hfss_vars_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = base_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    acquire_job_lease(job_dir, job_id, kind="vars")
    try:
        prune_hfss_jobs(mode="policy", base_dir=base_dir)
    except Exception:
        pass
    status_file = job_dir / "hfss_status.json"
    s2p_file = job_dir / "updated_hfss.s2p"
    script_file = job_dir / "update_hfss_vars.py"

    from bridge_em.aedt_discovery import is_legacy_hfss_exe

    com_prog_id = (
        "AnsoftHfss.HfssScriptInterface"
        if is_legacy_hfss_exe(chosen_exe)
        else (
            f"Ansoft.ElectronicsDesktop.{chosen_ver}"
            if re.match(r"^\d{4}\.\d+$", str(chosen_ver))
            else "Ansoft.ElectronicsDesktop"
        )
    )
    com_lock_file = base_dir / ".hfss_com.lock"
    script_text = build_hfss_update_variables_script(
        variables=variables,
        status_path=str(status_file),
        s2p_path=str(s2p_file),
        design_name=design_name,
        odd_design_name=odd_design_name,
        run_simulation=run_simulation,
        com_prog_id=com_prog_id,
        com_lock_path=str(com_lock_file),
    )
    script_file.write_text(script_text, encoding="utf-8")

    initial_status = {
        "job_id": job_id,
        "stage": "updating",
        "message": (
            f"正在通过 COM 向当前 Ansys AEDT {chosen_ver} 的奇/偶模半模型同步 {len(variables)} 个变量..."
            if odd_design_name
            else f"正在通过 COM 向当前 Ansys AEDT {chosen_ver} 同步 {len(variables)} 个设计变量..."
        ),
        "attach_mode": "existing_session",
        "half_symmetry": bool(odd_design_name),
        "design_name": design_name,
        "odd_design_name": odd_design_name,
        "aedt_version": chosen_ver,
        "job_dir": str(job_dir),
        "s2p_path": str(s2p_file),
    }
    write_json_atomic(status_file, initial_status)
    try:
        with _HFSS_COM_LOCK:
            proc = subprocess.Popen(
                [str(aedt_py), str(script_file)],
                cwd=str(job_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except Exception:
        release_job_lease(job_dir)
        raise
    with _ACTIVE_HFSS_PROCS_LOCK:
        _ACTIVE_HFSS_PROCS[job_id] = proc
    initial_status["pid"] = proc.pid
    acquire_job_lease(job_dir, job_id, kind="vars", pid=proc.pid)
    write_json_atomic(status_file, initial_status)
    return initial_status


def pull_local_hfss_s2p(
    *,
    design_name: str | None = None,
    odd_design_name: str | None = None,
    aedt_version: str | None = None,
    aedt_exe_path: str | None = None,
    exports_root: Path | None = None,
) -> dict[str, Any]:
    """Export and return the solved Touchstone S2P directly from an open local HFSS window via COM."""
    installs = discover_aedt_installations()
    chosen_exe: Path | None = None
    chosen_ver = aedt_version or "custom"
    if aedt_exe_path and aedt_exe_path.strip():
        from bridge_em.aedt_discovery import validate_aedt_exe_path

        chosen_exe = validate_aedt_exe_path(aedt_exe_path)
    else:
        if aedt_version:
            matched = next((i for i in installs if i["version"] == aedt_version), None)
            if matched:
                chosen_exe = Path(matched["exe_path"])
                chosen_ver = matched["version"]
        if chosen_exe is None and installs:
            chosen_exe = Path(installs[0]["exe_path"])
            chosen_ver = installs[0]["version"]
    if chosen_exe is None:
        raise ValueError("未检测到本机 Ansys HFSS 安装路径。")
    aedt_py = find_aedt_python(chosen_exe)
    if aedt_py is None:
        raise ValueError("未在 Ansys 安装目录中找到内置 CPython (win32com)。")
    if not is_aedt_running():
        raise ValueError("当前未检测到运行中的 HFSS 窗口，请先打开 HFSS 或点击「最近 HFSS 作业」读取本地结果。")

    from bridge_em.hfss_storage import (
        acquire_job_lease,
        get_hfss_jobs_root,
        prune_hfss_jobs,
        release_job_lease,
    )

    base_dir = exports_root or get_hfss_jobs_root()
    job_id = f"hfss_pull_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = base_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    acquire_job_lease(job_dir, job_id, kind="pull")
    try:
        prune_hfss_jobs(mode="policy", base_dir=base_dir)
    except Exception:
        pass
    status_file = job_dir / "hfss_status.json"
    s2p_file = job_dir / "pulled_hfss.s2p"
    script_file = job_dir / "pull_hfss_s2p.py"

    from bridge_em.aedt_discovery import is_legacy_hfss_exe

    com_prog_id = (
        "AnsoftHfss.HfssScriptInterface"
        if is_legacy_hfss_exe(chosen_exe)
        else (
            f"Ansoft.ElectronicsDesktop.{chosen_ver}"
            if re.match(r"^\d{4}\.\d+$", str(chosen_ver))
            else "Ansoft.ElectronicsDesktop"
        )
    )
    com_lock_file = base_dir / ".hfss_com.lock"
    script_text = build_hfss_pull_s2p_script(
        status_path=str(status_file),
        s2p_path=str(s2p_file),
        design_name=design_name,
        odd_design_name=odd_design_name,
        com_prog_id=com_prog_id,
        com_lock_path=str(com_lock_file),
    )
    script_file.write_text(script_text, encoding="utf-8")

    try:
        with _HFSS_COM_LOCK:
            proc = subprocess.run(
                [str(aedt_py), str(script_file)],
                check=False,
                cwd=str(job_dir),
                capture_output=True,
                text=True,
                timeout=45,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            "从 HFSS 拉取 S2P 超时（>45s），请确认 HFSS 窗口未卡死、无阻塞弹窗，且仿真求解已完成。"
        ) from exc
    finally:
        release_job_lease(job_dir)
    meta: dict[str, Any] = {}
    if status_file.is_file():
        try:
            meta = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    if proc.returncode != 0 or meta.get("stage") == "failed" or not (s2p_file.is_file() and s2p_file.stat().st_size > 0):
        err_msg = meta.get("message") or proc.stderr.strip() or "从 HFSS 拉取 S2P 失败，请确认仿真已完成。"
        raise ValueError(str(err_msg))
    from bridge_em.em_quality import audit_touchstone_text

    s2p_text = s2p_file.read_text(encoding="utf-8", errors="ignore")
    em_quality = audit_touchstone_text(
        s2p_text,
        expected_ports=3 if s2p_file.suffix.lower() == ".s3p" else 2,
        solver="hfss_com",
    )
    return {
        "source": "active_com",
        "job_id": job_id,
        "filename": s2p_file.name,
        "s2p_path": str(s2p_file),
        "s2p_text": s2p_text,
        "em_quality": em_quality,
        "design_name": meta.get("design_name") or design_name or "HFSSDesign",
        "odd_design_name": meta.get("odd_design_name"),
        "half_symmetry": bool(meta.get("half_symmetry", False)),
        "setup_sweep": meta.get("setup_sweep") or "Setup1 : Sweep1",
        "aedt_version": chosen_ver,
    }


def get_latest_hfss_s2p(exports_root: Path | None = None) -> dict[str, Any]:
    """Return the most recently generated .s2p or .s3p Touchstone file under exports/hfss_jobs."""
    from bridge_em.em_quality import audit_touchstone_text
    from bridge_em.hfss_storage import get_hfss_jobs_root

    base_dir = exports_root or get_hfss_jobs_root()
    if not base_dir.is_dir():
        raise ValueError("尚未找到本地 HFSS 作业目录（exports/hfss_jobs）。")
    candidates = [
        p
        for pat in ("*.s2p", "*.s3p")
        for p in base_dir.rglob(pat)
        if p.is_file() and not p.is_symlink() and p.stat().st_size > 32
    ]
    if not candidates:
        raise ValueError("本地 HFSS 作业目录中暂无已导出的 .s2p / .s3p 结果，请先运行 HFSS 求解或点击「拉取当前 HFSS 结果」。")
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    s2p_text = newest.read_text(encoding="utf-8", errors="ignore")
    exp_ports = 3 if newest.suffix.lower() == ".s3p" else 2
    em_quality = audit_touchstone_text(s2p_text, expected_ports=exp_ports, solver="hfss_job")
    return {
        "source": "latest_job",
        "job_id": newest.parent.name,
        "filename": newest.name,
        "s2p_path": str(newest),
        "s2p_text": s2p_text,
        "em_quality": em_quality,
        "modified_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(newest.stat().st_mtime)),
    }



def read_hfss_job_status(job_id: str, exports_root: Path | None = None) -> dict[str, Any]:
    """Read live milestone status and optional exported S2P path for a launched HFSS job."""
    from bridge_em.hfss_storage import get_hfss_jobs_root

    if not re.match(r"^[a-zA-Z0-9_-]+$", job_id):
        raise ValueError("Invalid job_id format.")
    base_dir = exports_root or get_hfss_jobs_root()
    job_dir = base_dir / job_id
    status_file = job_dir / "hfss_status.json"
    if not status_file.is_file():
        raise ValueError(f"未找到 HFSS 任务记录: {job_id}")
    data = json.loads(status_file.read_text(encoding="utf-8"))
    data["job_id"] = job_id
    data["job_dir"] = str(job_dir)
    s2p_path = data.get("s2p_path")
    data["s2p_ready"] = bool(s2p_path and Path(s2p_path).is_file())
    # Reap finished subprocess handles to prevent unbounded dict growth
    with _ACTIVE_HFSS_PROCS_LOCK:
        stale_ids = [jid for jid, p in _ACTIVE_HFSS_PROCS.items() if p.poll() is not None]
        for jid in stale_ids:
            _ACTIVE_HFSS_PROCS.pop(jid, None)
    return data


def cancel_local_hfss_job(job_id: str, exports_root: Path | None = None) -> dict[str, Any]:
    """Cancel a running single HFSS job, terminate its active subprocess if alive, and release its lease."""
    from bridge_em.hfss_storage import (
        _is_pid_alive,
        get_hfss_jobs_root,
        release_job_lease,
        write_json_atomic,
    )

    if not re.match(r"^[a-zA-Z0-9_-]+$", job_id):
        raise ValueError("Invalid job_id format.")
    base_dir = exports_root or get_hfss_jobs_root()
    job_dir = base_dir / job_id
    status_file = job_dir / "hfss_status.json"

    with _ACTIVE_HFSS_PROCS_LOCK:
        proc = _ACTIVE_HFSS_PROCS.pop(job_id, None)

    if not status_file.is_file() and proc is None:
        raise ValueError(f"未找到 HFSS 任务记录: {job_id}")

    data: dict[str, Any] = {}
    if status_file.is_file():
        try:
            data = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}

    prev_stage = str(data.get("stage") or data.get("status") or "").strip().lower()
    terminated_pid: int | None = None

    def _is_expected_hfss_image(pid: int) -> bool:
        if os.name != "nt":
            return True
        try:
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            out_l = (res.stdout or "").lower()
            return any(img in out_l for img in ("ansysedt.exe", "hfss.exe", "python.exe", "ipy64.exe", "ipy.exe"))
        except Exception:
            return False

    def _kill_pid_tree_windows(pid: int) -> None:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=4.0,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                pass

    if proc is not None:
        try:
            if proc.poll() is None:
                terminated_pid = int(proc.pid)
                _kill_pid_tree_windows(terminated_pid)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=1.5)
                        except subprocess.TimeoutExpired:
                            pass
        except OSError:
            pass
    else:
        pid_raw = int(data.get("pid") or 0)
        if (
            prev_stage not in ("completed", "failed", "cancelled", "done")
            and pid_raw > 0
            and pid_raw != os.getpid()
            and _is_pid_alive(pid_raw)
            and _is_expected_hfss_image(pid_raw)
        ):
            try:
                if os.name == "nt":
                    _kill_pid_tree_windows(pid_raw)
                else:
                    os.kill(pid_raw, signal.SIGTERM)
                terminated_pid = pid_raw
            except OSError:
                pass

    # Release the job directory lease (and stale COM lock only if owned by the cancelled PID)
    release_job_lease(job_dir)
    if terminated_pid is not None:
        com_lock_file = base_dir / ".hfss_com.lock"
        if com_lock_file.is_file():
            try:
                raw_lock = com_lock_file.read_text(encoding="utf-8", errors="ignore").strip()
                owner_pid = (
                    int(json.loads(raw_lock).get("pid", 0))
                    if raw_lock.startswith("{")
                    else int(raw_lock.split()[0])
                    if raw_lock
                    else 0
                )
                if owner_pid == terminated_pid:
                    com_lock_file.unlink(missing_ok=True)
            except Exception:
                pass

    data["job_id"] = job_id
    data["job_dir"] = str(job_dir)
    if prev_stage in ("completed", "failed", "done"):
        data["cancelled"] = False
        data.setdefault("status", prev_stage)
    else:
        data["stage"] = "cancelled"
        data["status"] = "cancelled"
        data["cancelled"] = True
        if terminated_pid is not None:
            data["terminated_pid"] = terminated_pid
        data["message"] = "用户已取消 HFSS 作业，已终止后台任务并释放 AEDT 租约。"
        if job_dir.is_dir():
            write_json_atomic(status_file, data)

    s2p_path = data.get("s2p_path")
    data["s2p_ready"] = bool(s2p_path and Path(s2p_path).is_file())
    return data


