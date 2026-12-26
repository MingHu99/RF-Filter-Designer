"""3D EM bridge, CAD preview/export/BOM, Space Mapping, and HFSS/Auto-ASM lifecycle routes."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import Field, FiniteFloat

from app.core.coax_loading import TopDielectricRingSpec
from app.core.matrix import CouplingMatrix
from app.core.opt import run_em_calibration_wizard, run_space_mapping
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.siw_synth import synthesize_siw_filter
from app.routers.projects_cat import serialize_coupling_matrix as _serialize_matrix
from app.schemas import (
    ApiEnvelope,
    Diagnostics,
    EmCalibrationRequest,
    EmScriptRequest,
    Geometry3DRequest,
    HfssAutoAsmResumeRequest,
    HfssAutoAsmStartRequest,
    HfssAutoAsmWritebackRequest,
    HfssLaunchRequest,
    HfssPullS2pRequest,
    HfssStoragePruneRequest,
    HfssUpdateVariablesRequest,
    SpaceMappingRequest,
    StrictBaseModel,
)
from app.services.em_bridge_client import (
    build_3d_geometry_mesh,
    cancel_local_hfss_job,
    export_3d_geometry_file,
    generate_solver_scripts,
    get_latest_local_hfss_s2p,
    get_local_hfss_job_status,
    launch_local_hfss_automation,
    list_local_hfss_installations,
    probe_em_bridge,
    pull_local_hfss_s2p_result,
    update_local_hfss_design_variables,
)
from app.services.geometry_resolver import resolve_geometry_payload as _resolve_geometry_payload
from app.services.hfss_auto_asm import auto_asm_manager
from app.services.planar_asm import PLANAR_SIW_KINDS, planar_asm_manager
from app.services.task_store import task_store

router = APIRouter()


@router.get("/api/v1/em/health", response_model=ApiEnvelope[dict])
def api_em_health() -> ApiEnvelope[dict]:
    """Non-blocking probe of the independent bridge_em process and local EM/CAD solvers."""
    t0 = time.perf_counter()
    info = probe_em_bridge()
    return ApiEnvelope(
        ok=True,
        data=info,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/calibration", response_model=ApiEnvelope[dict])
def api_em_calibration(req: EmCalibrationRequest) -> ApiEnvelope[dict]:
    """Run automated single-cavity, port-Qe, and dual-cavity coupling calibration sweeps."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        cal = run_em_calibration_wizard(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            filter_kind=req.filter_kind,
            cavity_width_mm=req.cavity_width_mm,
            iris_thickness_mm=req.iris_thickness_mm,
            iris_coupling_screw_depth_mm=req.iris_coupling_screw_depth_mm,
            cross_coupling_style=req.cross_coupling_style,
            post_style=req.post_style,
            post_cross_section=req.post_cross_section,
            cross_section=req.cross_section,
            cavity_corner_radius_mm=req.cavity_corner_radius_mm,
            cavity_height_mm=req.cavity_height_mm,
            rod_diameter_mm=req.rod_diameter_mm,
            top_hat_diameter_mm=req.top_hat_diameter_mm,
            top_hat_thickness_mm=req.top_hat_thickness_mm,
            hollow_bore_diameter_mm=req.hollow_bore_diameter_mm,
            hollow_bore_depth_mm=req.hollow_bore_depth_mm,
            housing_material=req.housing_material,
            resonator_material=req.resonator_material,
            port_face=req.port_face,
            substrate_er=req.substrate_er,
            substrate_height_mm=req.substrate_height_mm,
            channel_mode=req.channel_mode,
            end_wall_clearances_mm=req.end_wall_clearances_mm,
            top_diel=(
                TopDielectricRingSpec(
                    enabled=True,
                    preset=req.top_diel_preset,
                    er=req.top_diel_er,
                    tan_d=req.top_diel_tan_d,
                    outer_diameter_mm=req.top_diel_od_mm,
                    inner_diameter_mm=req.top_diel_id_mm,
                    thickness_mm=req.top_diel_thickness_mm,
                )
                if req.top_diel_enabled
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _ser_curve(c: Any) -> dict[str, Any]:
        return {
            "name": c.name,
            "dim_unit": c.dim_unit,
            "param_unit": c.param_unit,
            "dims": list(c.dims),
            "params": list(c.params),
            "increasing": c.increasing,
        }

    return ApiEnvelope(
        ok=True,
        data={
            "filter_kind": cal.filter_kind,
            "center_freq_mhz": cal.center_freq_mhz,
            "bandwidth_mhz": cal.bandwidth_mhz,
            "single_cavity_curve": _ser_curve(cal.single_cavity_curve),
            "port_qe_curve": _ser_curve(cal.port_qe_curve),
            "coupling_k_curve": _ser_curve(cal.coupling_k_curve),
            "cross_coupling_k_curve": (
                _ser_curve(cal.cross_coupling_k_curve) if cal.cross_coupling_k_curve is not None else None
            ),
            "initial_dimensions": cal.initial_dimensions,
            "estimated_qu": cal.estimated_qu,
            "iris_thickness_mm": cal.iris_thickness_mm,
            "iris_coupling_screw_depth_mm": cal.iris_coupling_screw_depth_mm,
            "cross_coupling_style": cal.cross_coupling_style,
            "channel_mode": cal.channel_mode,
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/space-mapping", response_model=ApiEnvelope[dict])
def api_em_space_mapping(req: SpaceMappingRequest) -> ApiEnvelope[dict]:
    """Run Aggressive Space Mapping (ASM/OSM) with live Phase 4 CME extraction."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), req.topology)
        sm = run_space_mapping(
            target_cm=cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            filter_kind=req.filter_kind,
            target_rl_db=req.target_rl_db,
            max_iterations=req.max_iterations,
            cavity_width_mm=req.cavity_width_mm,
            substrate_er=req.substrate_er,
            substrate_height_mm=req.substrate_height_mm,
            cavity_height_mm=req.cavity_height_mm,
            rod_diameter_mm=req.rod_diameter_mm,
            rod_lengths_mm=tuple(req.rod_lengths_mm) if req.rod_lengths_mm is not None else None,
            iris_widths_mm=tuple(req.iris_widths_mm) if req.iris_widths_mm is not None else None,
            tap_heights_mm=req.tap_heights_mm,
            cross_dims_mm=tuple(req.cross_dims_mm) if req.cross_dims_mm is not None else None,
            channel_mode=req.channel_mode or ("open_channel" if req.post_spacings_mm is not None else "iris_septum"),
            post_spacings_mm=tuple(req.post_spacings_mm) if req.post_spacings_mm is not None else None,
            cross_section=req.cross_section,
            cavity_corner_radius_mm=req.cavity_corner_radius_mm,
            post_cross_section=req.post_cross_section,
            post_style=req.post_style,
            top_hat_diameter_mm=req.top_hat_diameter_mm,
            top_hat_thickness_mm=float(req.top_hat_thickness_mm) if req.top_hat_thickness_mm is not None else 0.0,
            hollow_bore_diameter_mm=req.hollow_bore_diameter_mm,
            hollow_bore_depth_mm=req.hollow_bore_depth_mm,
            housing_material=req.housing_material,
            resonator_material=req.resonator_material,
            end_wall_clearances_mm=req.end_wall_clearances_mm,
            enable_margin_barrier=req.enable_margin_barrier,
            enable_design_centering=req.enable_design_centering,
            cnc_tolerance_mm=req.cnc_tolerance_mm,
            top_diel=(
                TopDielectricRingSpec(
                    enabled=True,
                    preset=req.top_diel_preset,
                    er=req.top_diel_er,
                    tan_d=req.top_diel_tan_d,
                    outer_diameter_mm=req.top_diel_od_mm,
                    inner_diameter_mm=req.top_diel_id_mm,
                    thickness_mm=req.top_diel_thickness_mm,
                )
                if req.top_diel_enabled
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _ser_design(d: Any) -> dict[str, Any]:
        return {
            "filter_kind": d.filter_kind,
            "order": d.order,
            "resonator_lengths_mm": list(d.resonator_lengths_mm),
            "coupling_dims_mm": list(d.coupling_dims_mm),
            "port_dims_mm": list(d.port_dims_mm),
            "cross_pairs": [list(p) for p in d.cross_pairs],
            "cross_dims_mm": list(d.cross_dims_mm),
            "cavity_width_mm": d.cavity_width_mm,
            "cavity_height_mm": d.cavity_height_mm,
            "rod_diameter_mm": d.rod_diameter_mm,
            "substrate_er": d.substrate_er,
            "substrate_height_mm": d.substrate_height_mm,
            "strip_width_mm": d.strip_width_mm,
            "channel_mode": d.channel_mode,
            "post_spacings_mm": list(d.coupling_dims_mm) if d.channel_mode == "open_channel" else None,
        }

    payload_dict: dict[str, Any] = {
        "filter_kind": sm.filter_kind,
        "converged": sm.converged,
        "iterations_used": sm.iterations_used,
        "target_rl_db": sm.target_rl_db,
        "initial_rl_db": sm.initial_rl_db,
        "final_rl_db": sm.final_rl_db,
        "initial_f0_error_pct": sm.initial_f0_error_pct,
        "initial_bw_error_pct": sm.initial_bw_error_pct,
        "final_design": _ser_design(sm.final_design),
        "final_extracted_matrix": _serialize_matrix(sm.final_extracted_matrix).model_dump(),
        "tolerance_margin_report": sm.tolerance_margin_report,
        "freq_mhz": sm.freq_mhz.tolist(),
        "history": [
            {
                "iteration": h.iteration,
                "design": _ser_design(h.design),
                "parameter_error_norm": h.parameter_error_norm,
                "passband_rl_db": h.passband_rl_db,
                "measured_f0_mhz": h.measured_f0_mhz,
                "measured_bw_mhz": h.measured_bw_mhz,
                "s11_db": list(h.s11_db),
                "s21_db": list(h.s21_db),
            }
            for h in sm.history
        ],
    }
    task_id = task_store.save_result("space_mapping", payload_dict)
    return ApiEnvelope(
        ok=True,
        data={"task_id": task_id, **payload_dict},
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/geometry/preview", response_model=ApiEnvelope[dict])
def api_em_geometry_preview(req: Geometry3DRequest) -> ApiEnvelope[dict]:
    """Generate watertight parametric 3D Three.js scene mesh JSON."""
    t0 = time.perf_counter()
    try:
        payload = _resolve_geometry_payload(req)
        mesh = build_3d_geometry_mesh(payload)
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=mesh,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/geometry/export", response_model=ApiEnvelope[dict])
def api_em_geometry_export(req: Geometry3DRequest) -> ApiEnvelope[dict]:
    """Export parametric 3D filter geometry to ISO 10303-21 .step or AutoCAD .dxf."""
    t0 = time.perf_counter()
    try:
        payload = _resolve_geometry_payload(req)
        exported = export_3d_geometry_file(payload)
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=exported,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/geometry/bom", response_model=ApiEnvelope[dict])
def api_em_geometry_bom(req: Geometry3DRequest) -> ApiEnvelope[dict]:
    """Generate CNC machining BOM (coaxial cavity) or PCB fabrication BOM & drill table (microstrip / SIW)."""
    t0 = time.perf_counter()
    try:
        from bridge_em.model_factory import build_coax_params_from_payload, build_model_from_payload

        payload = _resolve_geometry_payload(req)
        if req.filter_kind == "coaxial_cavity":
            from bridge_em.bom_export import build_coaxial_machining_bom

            coax_params = build_coax_params_from_payload(payload)
            bom = build_coaxial_machining_bom(
                coax_params,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                topology=getattr(req, "topology", None),
            )
        elif req.filter_kind in {"waveguide_iris", "waveguide_circular"}:
            from bridge_em.waveguide_bom import build_waveguide_bom

            bom = build_waveguide_bom(build_model_from_payload(payload), payload)
        elif req.filter_kind in {"dielectric_resonator", "diplexer_manifold"} or (
            req.filter_kind == "bandstop_notch"
            and str(payload.get("implementation_style") or payload.get("style") or "") != "microstrip_stub"
        ):
            from app.services.release_pack import build_extended_family_bom

            mdl_ext = build_model_from_payload(payload)
            bom = build_extended_family_bom(mdl_ext, payload)
        else:
            from app.core.planar_synth import PLANAR_LPF_KINDS
            from bridge_em import gerber_export
            from bridge_em.pcb_bom import build_pcb_fabrication_bom

            mdl = build_model_from_payload(payload)
            is_pcb_fn = getattr(gerber_export, "is_planar_pcb_model", None)
            is_pcb = (
                bool(is_pcb_fn(mdl))
                if callable(is_pcb_fn)
                else (
                    req.filter_kind == "siw_cavity"
                    or req.filter_kind.startswith("microstrip_")
                    or (
                        req.filter_kind == "bandstop_notch"
                        and any(getattr(p, "role", "") == "substrate" for p in mdl.parts)
                    )
                )
            )
            if not is_pcb:
                raise ValueError(
                    f"工艺族 {req.filter_kind} ({req.implementation_style if req.filter_kind == 'bandstop_notch' else '机械结构'}) "
                    "不适用 PCB/SIW 制板清单，请直接导出 3D STEP/DXF 或整包发布归档。"
                )
            dfm_rep: dict[str, Any] | None = None
            if req.filter_kind == "siw_cavity" and req.matrix is not None:
                cm_bom = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
                dfm_rep = synthesize_siw_filter(
                    cm_bom,
                    center_freq_mhz=req.center_freq_mhz,
                    bandwidth_mhz=req.bandwidth_mhz,
                    cavity_shape=req.siw_cavity_shape,
                    substrate_preset=req.substrate_preset,
                    er=req.substrate_er,
                    tan_d=req.substrate_tan_d,
                    height_mm=req.substrate_height_mm,
                    copper_thickness_mm=req.copper_thickness_mm,
                    roughness_rq_um=req.roughness_rq_um,
                    z0_ohm=req.z0_ohm,
                    via_diameter_mm=req.via_diameter_mm,
                    via_pitch_mm=req.via_pitch_mm,
                    feed_type=req.siw_feed_type,
                    process_tier=req.process_tier,
                ).dfm
            elif req.filter_kind.startswith("microstrip_") and (
                req.matrix is not None or req.filter_kind in PLANAR_LPF_KINDS
            ):
                if req.filter_kind in PLANAR_LPF_KINDS:
                    n_lpf = max(2, min(16, int(req.order or 5)))
                    cm_bom = CouplingMatrix.from_array(np.zeros((n_lpf + 2, n_lpf + 2), dtype=np.float64), "inline")
                else:
                    cm_bom = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
                dfm_rep = synthesize_microstrip_filter(
                    cm_bom,
                    filter_kind=req.filter_kind,  # type: ignore[arg-type]
                    center_freq_mhz=req.center_freq_mhz,
                    bandwidth_mhz=req.bandwidth_mhz,
                    substrate_preset=req.substrate_preset,
                    er=req.substrate_er,
                    tan_d=req.substrate_tan_d,
                    height_mm=req.substrate_height_mm,
                    copper_thickness_mm=req.copper_thickness_mm,
                    roughness_rq_um=req.roughness_rq_um,
                    z0_ohm=req.z0_ohm,
                    shield_enabled=req.shield_enabled,
                    shield_air_height_mm=req.shield_air_height_mm,
                    process_tier=req.process_tier,
                    feed_mode=req.feed_mode,
                    min_gap_mm=req.min_gap_mm,
                    lpf_z_high_ohm=req.lpf_z_high_ohm,
                    lpf_z_low_ohm=req.lpf_z_low_ohm,
                    return_loss_db=req.return_loss_db,
                    radial_angle_deg=req.radial_angle_deg,
                    radial_butterfly=req.radial_butterfly,
                    spiral_shape=req.spiral_shape,
                    stub_ind_z_ohm=req.stub_ind_z_ohm,
                    stub_cap_z_ohm=req.stub_cap_z_ohm,
                    rejection_goals=(
                        [g.model_dump() for g in req.rejection_goals] if req.rejection_goals else None
                    ),
                ).dfm
            extra_cpwg_drills: list[tuple[float, float, float]] = []
            try:
                gerb_preview = gerber_export.export_pcb_gerber_bundle(mdl)
                extra_cpwg_drills = list((gerb_preview.get("summary") or {}).get("cpwg_vias_xy_d_mm") or ())
            except Exception:
                extra_cpwg_drills = []
            bom = build_pcb_fabrication_bom(mdl, dfm=dfm_rep, extra_drills=extra_cpwg_drills)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=bom,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/scripts", response_model=ApiEnvelope[dict])
def api_em_scripts(req: EmScriptRequest) -> ApiEnvelope[dict]:
    """Generate reproducible pyAEDT (HFSS) or Gmsh/openEMS/AWS Palace solver scripts."""
    t0 = time.perf_counter()
    try:
        bundle = generate_solver_scripts(
            solver=req.solver,
            filter_kind=req.filter_kind,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            design_dict=req.design,
            study_type=req.study_type,
            aedt_version=req.aedt_version,
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=bundle,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/hfss/installations", response_model=ApiEnvelope[list[dict]])
def api_em_hfss_installations() -> ApiEnvelope[list[dict]]:
    """Auto-discover installed local Ansys HFSS / AEDT versions (2018-2026.1+)."""
    return ApiEnvelope(ok=True, data=list_local_hfss_installations())


@router.post("/api/v1/em/hfss/launch", response_model=ApiEnvelope[dict])
def api_em_hfss_launch(req: HfssLaunchRequest) -> ApiEnvelope[dict]:
    """One-click export 1:1 STEP + universal native AEDT script and launch local Ansys HFSS."""
    t0 = time.perf_counter()
    try:
        payload = _resolve_geometry_payload(req)
        job = launch_local_hfss_automation(
            payload,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            study_type=req.study_type,
            run_simulation=req.run_simulation,
            non_graphical=req.non_graphical,
            half_symmetry=req.half_symmetry,
            symmetry_mode=req.symmetry_mode,
            aedt_version=req.aedt_version,
            aedt_exe_path=req.aedt_exe_path,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=job,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/hfss/jobs/{job_id}", response_model=ApiEnvelope[dict])
def api_em_hfss_job_status(job_id: str) -> ApiEnvelope[dict]:
    """Poll live milestone progress (importing / materials / ports / analyzing / completed) for an HFSS job."""
    try:
        status = get_local_hfss_job_status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiEnvelope(ok=True, data=status)


@router.post("/api/v1/em/hfss/jobs/{job_id}/cancel", response_model=ApiEnvelope[dict])
def api_em_hfss_job_cancel(job_id: str) -> ApiEnvelope[dict]:
    """Cancel a running single HFSS job, terminate its worker subprocess if active, and release its AEDT lease."""
    try:
        status = cancel_local_hfss_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiEnvelope(ok=True, data=status)


@router.post("/api/v1/em/hfss/update-variables", response_model=ApiEnvelope[dict])
def api_em_hfss_update_variables(req: HfssUpdateVariablesRequest) -> ApiEnvelope[dict]:
    """Push updated local design variables directly into an open HFSS design via COM (no relaunch)."""
    t0 = time.perf_counter()
    try:
        job = update_local_hfss_design_variables(
            variables=req.variables,
            design_name=req.design_name,
            odd_design_name=req.odd_design_name,
            run_simulation=req.run_simulation,
            aedt_version=req.aedt_version,
            aedt_exe_path=req.aedt_exe_path,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=job,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/hfss/pull-s2p", response_model=ApiEnvelope[dict])
def api_em_hfss_pull_s2p(req: HfssPullS2pRequest) -> ApiEnvelope[dict]:
    """One-click pull of the solved Touchstone .s2p directly from the active open HFSS window via COM."""
    t0 = time.perf_counter()
    try:
        res = pull_local_hfss_s2p_result(
            design_name=req.design_name,
            odd_design_name=req.odd_design_name,
            aedt_version=req.aedt_version,
            aedt_exe_path=req.aedt_exe_path,
        )
    except (ValueError, OSError, TimeoutError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/hfss/latest-s2p", response_model=ApiEnvelope[dict])
def api_em_hfss_latest_s2p() -> ApiEnvelope[dict]:
    """Return the most recently exported local HFSS .s2p result under exports/hfss_jobs."""
    t0 = time.perf_counter()
    try:
        res = get_latest_local_hfss_s2p()
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/hfss/storage", response_model=ApiEnvelope[dict])
def api_em_hfss_storage() -> ApiEnvelope[dict]:
    """Inspect exports/hfss_jobs disk usage, lock status, and reclaimable .aedtresults cache."""
    from app.runtime_paths import ensure_bundle_root_on_sys_path

    ensure_bundle_root_on_sys_path()
    from bridge_em.hfss_storage import inspect_hfss_storage

    t0 = time.perf_counter()
    return ApiEnvelope(
        ok=True,
        data=inspect_hfss_storage(),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/hfss/storage/prune", response_model=ApiEnvelope[dict])
def api_em_hfss_storage_prune(req: HfssStoragePruneRequest) -> ApiEnvelope[dict]:
    """Run lease-safe tiered garbage collection on exports/hfss_jobs."""
    from app.runtime_paths import ensure_bundle_root_on_sys_path

    ensure_bundle_root_on_sys_path()
    from bridge_em.hfss_storage import prune_hfss_jobs

    t0 = time.perf_counter()
    res = prune_hfss_jobs(
        mode=req.mode,
        keep_full_projects=req.keep_full_projects,
        keep_geom_only_projects=req.keep_geom_only_projects,
        keep_var_jobs=req.keep_var_jobs,
        keep_asm_sessions=req.keep_asm_sessions,
    )
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/hfss/auto-asm/start", response_model=ApiEnvelope[dict])
def api_em_hfss_auto_asm_start(req: HfssAutoAsmStartRequest) -> ApiEnvelope[dict]:
    """Launch isolated persistent-COM full-wave HFSS Auto-ASM optimization (Coaxial / SIW / Microstrip)."""
    t0 = time.perf_counter()
    from app.core.planar_synth import PLANAR_LPF_KINDS

    if req.matrix is None and req.filter_kind not in PLANAR_LPF_KINDS:
        raise HTTPException(status_code=422, detail="Auto-ASM 必须提供目标耦合矩阵 (matrix)。")
    try:
        payload = _resolve_geometry_payload(req)
        eff_mat = (
            np.asarray(req.matrix, dtype=np.float64)
            if req.matrix is not None
            else np.zeros((max(2, min(16, int(req.order or 5))) + 2, max(2, min(16, int(req.order or 5))) + 2), dtype=np.float64)
        )
        if req.filter_kind in PLANAR_SIW_KINDS:
            res = planar_asm_manager.start_job(
                payload=payload,
                target_matrix=eff_mat,
                topology=req.topology,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                target_rl_db=req.target_rl_db,
                max_iterations=req.max_iterations,
                two_stage_siw=req.two_stage_siw,
                snap_grid_mm=req.snap_grid_mm,
                aedt_version=req.aedt_version,
                aedt_exe_path=req.aedt_exe_path,
                auto_writeback_project_id=req.auto_writeback_project_id,
                show_gui=req.show_hfss_gui,
                use_adjoint_derivatives=req.use_adjoint_derivatives,
                enable_margin_barrier=req.enable_margin_barrier,
                enable_design_centering=req.enable_design_centering,
                cnc_tolerance_mm=req.cnc_tolerance_mm,
            )
        elif req.filter_kind == "coaxial_cavity":
            res = auto_asm_manager.start_job(
                payload=payload,
                target_matrix=np.asarray(req.matrix, dtype=np.float64),
                topology=req.topology,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                mode=req.mode,
                target_rl_db=req.target_rl_db,
                max_iterations=req.max_iterations,
                half_symmetry=req.half_symmetry,
                symmetry_mode=req.symmetry_mode,
                coarse_to_fine=req.coarse_to_fine,
                verify_full_model=req.verify_full_model,
                fixed_screw_depth_mm=req.fixed_screw_depth_mm,
                nominal_iris_screw_depth_mm=req.nominal_iris_screw_depth_mm,
                aedt_version=req.aedt_version,
                aedt_exe_path=req.aedt_exe_path,
                auto_writeback_project_id=req.auto_writeback_project_id,
                show_gui=req.show_hfss_gui,
                use_adjoint_derivatives=req.use_adjoint_derivatives,
                enable_margin_barrier=req.enable_margin_barrier,
                enable_design_centering=req.enable_design_centering,
                cnc_tolerance_mm=req.cnc_tolerance_mm,
            )
        else:
            raise HTTPException(status_code=422, detail=f"不支持的 Auto-ASM 滤波器类型: {req.filter_kind}")
    except HTTPException:
        raise
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/hfss/auto-asm/{job_id}", response_model=ApiEnvelope[dict])
def api_em_hfss_auto_asm_status(job_id: str) -> ApiEnvelope[dict]:
    """Poll live iteration status, S-parameters, and best design of an Auto-ASM job."""
    try:
        if planar_asm_manager.has_job(job_id):
            res = planar_asm_manager.get_job(job_id)
        else:
            res = auto_asm_manager.get_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiEnvelope(ok=True, data=res)


@router.post("/api/v1/em/hfss/auto-asm/{job_id}/stop", response_model=ApiEnvelope[dict])
def api_em_hfss_auto_asm_stop(job_id: str) -> ApiEnvelope[dict]:
    """Request graceful stop of a running Auto-ASM job (rolls back HFSS project to x_best)."""
    try:
        if planar_asm_manager.has_job(job_id):
            res = planar_asm_manager.stop_job(job_id)
        else:
            res = auto_asm_manager.stop_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiEnvelope(ok=True, data=res)


@router.post("/api/v1/em/hfss/auto-asm/{job_id}/resume", response_model=ApiEnvelope[dict])
def api_em_hfss_auto_asm_resume(
    job_id: str, req: HfssAutoAsmResumeRequest | None = None
) -> ApiEnvelope[dict]:
    """Warm-start a new Auto-ASM job from a prior stopped/completed job's best converged design."""
    t0 = time.perf_counter()
    try:
        if planar_asm_manager.has_job(job_id):
            res = planar_asm_manager.resume_job(
                job_id,
                max_iterations=req.max_iterations if req else None,
                target_rl_db=req.target_rl_db if req else None,
            )
        else:
            res = auto_asm_manager.resume_job(
                job_id,
                max_iterations=req.max_iterations if req else None,
                mode=req.mode if req else None,
                target_rl_db=req.target_rl_db if req else None,
            )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/hfss/auto-asm/{job_id}/s2p", response_model=ApiEnvelope[dict])
def api_em_hfss_auto_asm_s2p(job_id: str) -> ApiEnvelope[dict]:
    """Return the best Touchstone .s2p text (with full phase) produced by an Auto-ASM job."""
    from pathlib import Path

    try:
        if planar_asm_manager.has_job(job_id):
            st = planar_asm_manager.get_job(job_id)
        else:
            st = auto_asm_manager.get_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    raw_path = st.get("best_s2p_path") or ""
    p = Path(str(raw_path)) if raw_path else None
    job_dir = Path(str(st.get("job_dir") or "")) if st.get("job_dir") else None
    if (p is None or not p.is_file()) and job_dir is not None and (job_dir / "final_hfss.s2p").is_file():
        p = job_dir / "final_hfss.s2p"
    if p is None or not p.is_file() or p.is_symlink():
        raise HTTPException(status_code=404, detail="该 Auto-ASM 任务尚未产出可读取的 .s2p 文件。")
    if job_dir is not None and job_dir.is_dir():
        try:
            if not p.resolve().is_relative_to(job_dir.resolve()):
                raise HTTPException(status_code=422, detail="非法的 .s2p 路径。")
        except HTTPException:
            raise
        except OSError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={
            "job_id": job_id,
            "filename": p.name,
            "s2p_text": p.read_text(encoding="utf-8", errors="replace"),
        },
    )


@router.get("/api/v1/em/hfss/auto-asm/{job_id}/report", response_model=ApiEnvelope[dict])
def api_em_hfss_auto_asm_report(job_id: str) -> ApiEnvelope[dict]:
    """Export standalone offline HTML + Markdown verification report for an Auto-ASM job."""
    t0 = time.perf_counter()
    try:
        if planar_asm_manager.has_job(job_id):
            res = planar_asm_manager.build_report(job_id)
        else:
            res = auto_asm_manager.build_report(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/hfss/auto-asm/{job_id}/writeback", response_model=ApiEnvelope[dict])
def api_em_hfss_auto_asm_writeback(job_id: str, req: HfssAutoAsmWritebackRequest) -> ApiEnvelope[dict]:
    """Write converged HFSS Auto-ASM dimensions, S2P, CAD/Gerber/DXF/BOM back into projects/<project_id>/."""
    from app.services.workspace_sync import writeback_hfss_job_to_project

    t0 = time.perf_counter()
    try:
        if planar_asm_manager.has_job(job_id):
            job_state = planar_asm_manager.get_job(job_id)
            rep = planar_asm_manager.build_report(job_id)
        else:
            job_state = auto_asm_manager.get_job(job_id)
            rep = auto_asm_manager.build_report(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        wb = writeback_hfss_job_to_project(
            project_id=req.project_id,
            job_state=job_state,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            target_matrix=req.matrix,
            topology=req.topology,
            revision_tag=req.revision_tag,
            report_md=rep.get("markdown") if isinstance(rep, dict) else None,
            report_html=rep.get("html") if isinstance(rep, dict) else None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=wb,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


# --- Solver-Agnostic External-S2P / openEMS / Palace Interactive ASM Session ---


class ExternalAsmStartRequest(StrictBaseModel):
    filter_kind: str
    matrix: list[list[FiniteFloat]]
    topology: str = "folded"
    center_freq_mhz: FiniteFloat = Field(gt=0.0, le=300_000.0)
    bandwidth_mhz: FiniteFloat = Field(gt=0.0, le=100_000.0)
    base_payload: dict[str, Any] = Field(default_factory=dict)
    target_rl_db: FiniteFloat = Field(default=20.0, gt=5.0, lt=50.0)
    snap_grid_mm: FiniteFloat = Field(default=0.01, ge=0.0, le=0.5)
    symmetric: bool = True
    mode: Literal["design_screwless", "screw_tune"] = "design_screwless"


class ExternalAsmStepRequest(StrictBaseModel):
    s2p_text: str | None = None
    opensource_job_id: str | None = None
    damping_factor: FiniteFloat = Field(default=1.0, gt=0.1, le=1.5)
    expected_iteration: int | None = Field(default=None, ge=0, le=1000)
    expected_geometry_hash: str | None = Field(default=None, max_length=64)


class ExternalAsmRollbackRequest(StrictBaseModel):
    target_iteration: int | None = None


@router.post("/api/v1/em/asm/session/start", response_model=ApiEnvelope[dict])
def api_em_external_asm_start(req: ExternalAsmStartRequest) -> ApiEnvelope[dict]:
    """Start a solver-agnostic interactive Space Mapping session (openEMS / Palace / CST / HFSS / VNA)."""
    from app.services.external_asm_session import external_asm_session_manager

    t0 = time.perf_counter()
    try:
        data = external_asm_session_manager.start_session(
            filter_kind=req.filter_kind,
            target_matrix=req.matrix,
            topology=req.topology,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            base_payload=req.base_payload,
            target_rl_db=req.target_rl_db,
            snap_grid_mm=req.snap_grid_mm,
            symmetric=req.symmetric,
            mode=req.mode,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/asm/session/{session_id}/step", response_model=ApiEnvelope[dict])
def api_em_external_asm_step(session_id: str, req: ExternalAsmStepRequest) -> ApiEnvelope[dict]:
    """Feed an external .s2p or completed openEMS/Palace job into ASM and get the next geometry payload."""
    from app.services.external_asm_session import external_asm_session_manager

    t0 = time.perf_counter()
    try:
        data = external_asm_session_manager.step_session(
            session_id,
            s2p_text=req.s2p_text,
            opensource_job_id=req.opensource_job_id,
            damping_factor=req.damping_factor,
            expected_iteration=req.expected_iteration,
            expected_geometry_hash=req.expected_geometry_hash,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/asm/session/{session_id}/rollback", response_model=ApiEnvelope[dict])
def api_em_external_asm_rollback(session_id: str, req: ExternalAsmRollbackRequest) -> ApiEnvelope[dict]:
    """Roll back an interactive ASM session to a prior iteration (default: best_iter)."""
    from app.services.external_asm_session import external_asm_session_manager

    t0 = time.perf_counter()
    try:
        data = external_asm_session_manager.rollback_session(
            session_id, target_iteration=req.target_iteration
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/asm/sessions", response_model=ApiEnvelope[list[dict]])
def api_em_external_asm_list(
    filter_kind: str | None = None,
    limit: int = 20,
) -> ApiEnvelope[list[dict]]:
    """List recent persisted and active interactive External-ASM sessions for restart recovery."""
    from app.services.external_asm_session import external_asm_session_manager

    t0 = time.perf_counter()
    data = external_asm_session_manager.list_sessions(filter_kind=filter_kind, limit=limit)
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/asm/session/{session_id}", response_model=ApiEnvelope[dict])
def api_em_external_asm_get(session_id: str) -> ApiEnvelope[dict]:
    """Inspect current state, variables, and history of an interactive external-S2P ASM session."""
    from app.services.external_asm_session import external_asm_session_manager

    t0 = time.perf_counter()
    try:
        data = external_asm_session_manager.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )
