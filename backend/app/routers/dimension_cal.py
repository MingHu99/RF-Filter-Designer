"""Physical dimensioning, substrate catalog, and single-resonator/tap calibration routes."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException

from app.core.coax_loading import TopDielectricRingSpec
from app.core.dimension import (
    calibrate_coaxial_tap_qe,
    dimension_coaxial_cavity,
    dimension_microstrip_coupled_line,
    dimension_siw,
    dimension_stepped_impedance_lpf,
    dimension_waveguide_circular,
    dimension_waveguide_rect,
    simulate_single_resonator_unit,
    solve_coaxial_miniaturized_unit,
)
from app.core.dimension_waveguide import synthesize_circular_waveguide_filter
from app.core.matrix import CouplingMatrix
from app.core.planar_goal_opt import optimize_planar_rejection_goals
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.siw_synth import synthesize_siw_filter
from app.core.substrate_catalog import list_substrate_presets
from app.schemas import (
    ApiEnvelope,
    CoaxialDimensionRequest,
    CoaxialRodSolveRequest,
    Diagnostics,
    MicrostripDimensionRequest,
    PlanarDimensionRequest,
    PlanarGoalOptimizeRequest,
    SingleResonatorSimRequest,
    SiwDimensionRequest,
    SteppedLpfRequest,
    TapQeSweepRequest,
    WaveguideDimensionRequest,
)

router = APIRouter()


@router.get("/api/v1/substrates", response_model=ApiEnvelope[dict])
def api_list_substrates() -> ApiEnvelope[dict]:
    """Return commercial RF/mmWave substrate presets, copper weights, and Groisse roughness catalog."""
    return ApiEnvelope(ok=True, data=list_substrate_presets())


@router.post("/api/v1/dimension/planar", response_model=ApiEnvelope[dict])
def api_dimension_planar(req: PlanarDimensionRequest) -> ApiEnvelope[dict]:
    """Synthesize any of the 8 microstrip topologies with commercial substrate catalog, arbitrary Z0 & PCB DFM."""
    t0 = time.perf_counter()
    try:
        from app.core.planar_synth import PLANAR_LPF_KINDS

        if req.filter_kind in PLANAR_LPF_KINDS:
            n_lpf = max(
                2,
                min(
                    16,
                    int(
                        req.order
                        if req.order is not None
                        else (len(req.matrix) - 2 if req.matrix is not None else 5)
                    ),
                ),
            )
            cm = CouplingMatrix.from_array(np.zeros((n_lpf + 2, n_lpf + 2), dtype=np.float64), "inline")
        elif req.matrix is not None:
            cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        else:
            raise ValueError(f"{req.filter_kind} 综合必须提供目标耦合矩阵 (matrix)。")
        res = synthesize_microstrip_filter(
            cm,
            filter_kind=req.filter_kind,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            substrate_preset=req.substrate_preset,
            er=req.er,
            tan_d=req.tan_d,
            height_mm=req.height_mm,
            copper_thickness_mm=req.copper_thickness_mm,
            roughness_id=req.roughness_id,
            roughness_rq_um=req.roughness_rq_um,
            z0_ohm=req.z0_ohm,
            resonator_z_ohm=req.resonator_z_ohm,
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
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res.to_dict(),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/planar/optimize", response_model=ApiEnvelope[dict])
def api_dimension_planar_optimize(req: PlanarGoalOptimizeRequest) -> ApiEnvelope[dict]:
    """Optimize planar LPF physical dimensions or BPF/SIW TZs & order to hit stopband rejection targets."""
    t0 = time.perf_counter()
    try:
        data = optimize_planar_rejection_goals(
            filter_kind=req.filter_kind,
            order=req.order,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            return_loss_db=req.return_loss_db,
            rejection_goals=[g.model_dump() for g in req.rejection_goals],
            matrix=req.matrix,
            substrate_preset=req.substrate_preset,
            er=req.er,
            tan_d=req.tan_d,
            height_mm=req.height_mm,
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
            radial_angle_deg=req.radial_angle_deg,
            radial_butterfly=req.radial_butterfly,
            spiral_shape=req.spiral_shape,
            unloaded_q=req.unloaded_q,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/siw", response_model=ApiEnvelope[dict])
def api_dimension_siw(req: SiwDimensionRequest) -> ApiEnvelope[dict]:
    """Synthesize Rectangular (TE101), Circular (TM010), or Hexagonal SIW bandpass filter with via-fence DFM."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        res = synthesize_siw_filter(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            cavity_shape=req.cavity_shape,
            substrate_preset=req.substrate_preset,
            er=req.er,
            tan_d=req.tan_d,
            height_mm=req.height_mm,
            copper_thickness_mm=req.copper_thickness_mm,
            roughness_id=req.roughness_id,
            roughness_rq_um=req.roughness_rq_um,
            z0_ohm=req.z0_ohm,
            via_diameter_mm=req.via_diameter_mm,
            via_pitch_mm=req.via_pitch_mm,
            feed_type=req.feed_type,
            process_tier=req.process_tier,
            min_gap_mm=req.min_gap_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res.to_dict(),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/microstrip", response_model=ApiEnvelope[dict])
def api_dimension_microstrip(req: MicrostripDimensionRequest) -> ApiEnvelope[dict]:
    """Compute parallel edge-coupled (or Wong tapped-line when gap < PCB limit) microstrip bandpass dimensions."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "inline")
        if req.feed_mode == "coupled":
            res = dimension_microstrip_coupled_line(
                cm,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                er=req.er,
                height_mm=req.height_mm,
                z0_ohm=req.z0_ohm,
                thickness_mm=req.thickness_mm,
                tapped_io=False,
            )
            data = {
                "order": res.order,
                "center_freq_mhz": res.center_freq_mhz,
                "bandwidth_mhz": res.bandwidth_mhz,
                "z0_ohm": res.z0_ohm,
                "er": res.er,
                "height_mm": res.height_mm,
                "feed_width_mm": res.feed_width_mm,
                "feed_mode": "coupled",
                "sections": [
                    {
                        "section_index": s.section_index,
                        "j_inverter": s.j_inverter,
                        "z0e_ohm": s.z0e_ohm,
                        "z0o_ohm": s.z0o_ohm,
                        "width_mm": s.width_mm,
                        "gap_mm": s.gap_mm,
                        "length_mm": s.length_mm,
                        "er_eff_even": s.er_eff_even,
                        "er_eff_odd": s.er_eff_odd,
                    }
                    for s in res.sections
                ],
            }
        else:
            pl = synthesize_microstrip_filter(
                cm,
                filter_kind="microstrip_coupled_line",
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                substrate_preset="custom",
                er=req.er,
                height_mm=req.height_mm,
                copper_thickness_mm=req.thickness_mm,
                z0_ohm=req.z0_ohm,
                feed_mode=req.feed_mode,
                min_gap_mm=req.min_gap_mm,
            )
            data = {
                "order": pl.order,
                "center_freq_mhz": pl.center_freq_mhz,
                "bandwidth_mhz": pl.bandwidth_mhz,
                "z0_ohm": pl.z0_ohm,
                "er": req.er,
                "height_mm": req.height_mm,
                "feed_width_mm": pl.feed_width_mm,
                "feed_mode": pl.feed_mode,
                "feed_auto_switched": pl.feed_auto_switched,
                "feed_switch_reason": pl.feed_switch_reason,
                "tap_offset_in_mm": pl.tap_offset_in_mm,
                "tap_offset_out_mm": pl.tap_offset_out_mm,
                "sections": list(pl.stages),
                "dfm": pl.dfm,
            }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/lpf", response_model=ApiEnvelope[dict])
def api_dimension_lpf(req: SteppedLpfRequest) -> ApiEnvelope[dict]:
    """Synthesize stepped-impedance microstrip LPF and return exact ABCD cascade response."""
    t0 = time.perf_counter()
    try:
        res = dimension_stepped_impedance_lpf(
            order=req.order,
            cutoff_freq_mhz=req.cutoff_freq_mhz,
            return_loss_db=req.return_loss_db,
            z0_ohm=req.z0_ohm,
            z_high_ohm=req.z_high_ohm,
            z_low_ohm=req.z_low_ohm,
            er=req.er,
            height_mm=req.height_mm,
            thickness_mm=req.thickness_mm,
            min_trace_mm=req.min_gap_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    data = {
        "order": res.order,
        "cutoff_freq_mhz": res.cutoff_freq_mhz,
        "z0_ohm": res.z0_ohm,
        "z_high_ohm": res.z_high_ohm,
        "z_low_ohm": res.z_low_ohm,
        "sections": [
            {
                "index": s.index,
                "role": s.role,
                "g_value": s.g_value,
                "z_ohm": s.z_ohm,
                "width_mm": s.width_mm,
                "length_mm": s.length_mm,
                "er_eff": s.er_eff,
            }
            for s in res.sections
        ],
        "freq_mhz": res.freq_mhz.tolist(),
        "s11_db": res.s11_db.tolist(),
        "s21_db": res.s21_db.tolist(),
    }
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/coaxial", response_model=ApiEnvelope[dict])
def api_dimension_coaxial(req: CoaxialDimensionRequest) -> ApiEnvelope[dict]:
    """Compute coaxial combline cavity dimensions, unloaded Q_u, and coupling targets."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        res = dimension_coaxial_cavity(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            outer_diameter_mm=req.outer_diameter_mm,
            inner_diameter_mm=req.inner_diameter_mm,
            electrical_length_deg=req.electrical_length_deg,
            material=req.material,
            er=req.er,
            resonator_material=req.resonator_material,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    data = {
        "center_freq_mhz": res.center_freq_mhz,
        "bandwidth_mhz": res.bandwidth_mhz,
        "outer_diameter_mm": res.outer_diameter_mm,
        "inner_diameter_mm": res.inner_diameter_mm,
        "diameter_ratio_b_a": res.diameter_ratio_b_a,
        "z0_tem_ohm": res.z0_tem_ohm,
        "rod_length_mm": res.rod_length_mm,
        "cavity_height_mm": res.cavity_height_mm,
        "tuning_gap_mm": res.tuning_gap_mm,
        "unloaded_q": res.unloaded_q,
        "surface_resistance_ohm": res.surface_resistance_ohm,
        "material": res.material,
        "resonator_material": res.resonator_material or res.material,
        "external_qe_input": res.external_qe_input,
        "external_qe_output": res.external_qe_output,
        "couplings": [
            {"pair": p, "k": k, "bandwidth_mhz": bw} for p, k, bw in res.coupling_bandwidths_mhz
        ],
    }
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/waveguide", response_model=ApiEnvelope[dict])
def api_dimension_waveguide(req: WaveguideDimensionRequest) -> ApiEnvelope[dict]:
    """Compute rectangular waveguide iris filter, circular waveguide modes, or SIW dimensions."""
    t0 = time.perf_counter()
    try:
        if req.mode == "rect":
            if req.matrix is None:
                raise ValueError("Rectangular waveguide iris synthesis requires `matrix`.")
            cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "inline")
            r = dimension_waveguide_rect(
                cm,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                a_mm=req.a_mm,
                b_mm=req.b_mm,
                material=req.material,
            )
            data: dict[str, Any] = {
                "mode": "rect",
                "a_mm": r.a_mm,
                "b_mm": r.b_mm,
                "cutoff_te10_mhz": r.cutoff_te10_mhz,
                "cutoff_next_mode_mhz": r.cutoff_next_mode_mhz,
                "lambda_g_mm": r.lambda_g_mm,
                "unloaded_q_te101": r.unloaded_q_te101,
                "irises": [
                    {
                        "index": ir.index,
                        "k_over_z0": ir.k_over_z0,
                        "aperture_width_mm": ir.aperture_width_mm,
                        "cavity_length_mm": ir.cavity_length_mm,
                    }
                    for ir in r.irises
                ],
            }
        elif req.mode == "circular":
            cm_circ = (
                CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
                if req.matrix is not None
                else None
            )
            if req.radius_mm is not None:
                # Preserve strict TE11 cutoff validation when explicit radius_mm is provided
                dimension_waveguide_circular(
                    radius_mm=req.radius_mm,
                    center_freq_mhz=req.center_freq_mhz,
                    material=req.material,
                )
            data = synthesize_circular_waveguide_filter(
                cm_circ,
                order=req.order,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                radius_mm=req.radius_mm,
                material=req.material,
                dual_mode=req.dual_mode,
            )
            if req.include_3d_mesh or req.export_fmt != "none":
                from app.runtime_paths import ensure_bundle_root_on_sys_path

                ensure_bundle_root_on_sys_path()
                from bridge_em.geometry_3d import (
                    export_dxf_string,
                    export_step_string,
                    model_to_three_mesh_dict,
                )
                from bridge_em.waveguide_3d import (
                    CircularWaveguide3DParams,
                    build_circular_waveguide_model,
                )

                cw_params = CircularWaveguide3DParams(
                    order=int(data["order"]),
                    radius_mm=float(data["radius_mm"]),
                    cavity_lengths_mm=tuple(float(v) for v in data["cavity_lengths_mm"]),
                    iris_diameters_mm=tuple(float(v) for v in data["iris_diameters_mm"]),
                    iris_thickness_mm=float(data["iris_thickness_mm"]),
                    wall_thickness_mm=float(data["wall_thickness_mm"]),
                    port_stub_length_mm=float(data["port_stub_length_mm"]),
                    dual_mode=bool(data["dual_mode"]),
                    housing_material=str(data["housing_material"]),
                )
                mdl_cw = build_circular_waveguide_model(cw_params)
                if req.include_3d_mesh:
                    data["mesh_3d"] = model_to_three_mesh_dict(mdl_cw)
                if req.export_fmt == "step":
                    data["export_content"] = export_step_string(mdl_cw, use_cadquery=False)
                elif req.export_fmt == "dxf":
                    data["export_content"] = export_dxf_string(mdl_cw, three_view=True)
        else:
            s = dimension_siw(
                center_freq_mhz=req.center_freq_mhz,
                er=req.er,
                height_mm=req.height_mm,
                via_diameter_mm=req.via_diameter_mm,
                via_pitch_mm=req.via_pitch_mm,
                cutoff_ratio=req.cutoff_ratio,
            )
            data = {
                "mode": "siw",
                "a_eff_mm": s.a_eff_mm,
                "a_siw_mm": s.a_siw_mm,
                "cutoff_te10_mhz": s.cutoff_te10_mhz,
                "lambda_g_mm": s.lambda_g_mm,
                "drc_ok": s.drc_ok,
                "drc_warnings": list(s.drc_warnings),
            }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/unit-sim", response_model=ApiEnvelope[dict])
def api_dimension_unit_sim(req: SingleResonatorSimRequest) -> ApiEnvelope[dict]:
    """Run fast analytical eigenmode & 2-port S21/S11 simulation for a single resonator unit."""
    t0 = time.perf_counter()
    try:
        top_diel = (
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
        )
        res = simulate_single_resonator_unit(
            req.kind,
            material=req.material,
            resonator_material=req.resonator_material,
            screw_material=req.screw_material,
            er=req.er,
            tan_delta=req.tan_delta,
            external_qe=req.external_qe,
            num_points=req.num_points,
            outer_diameter_mm=req.outer_diameter_mm,
            inner_diameter_mm=req.inner_diameter_mm,
            rod_length_mm=req.rod_length_mm,
            cavity_height_mm=req.cavity_height_mm,
            tuning_screw_depth_mm=req.tuning_screw_depth_mm,
            cross_section=req.cross_section,
            cavity_corner_radius_mm=req.cavity_corner_radius_mm,
            post_cross_section=req.post_cross_section,
            post_style=req.post_style,
            top_hat_diameter_mm=req.top_hat_diameter_mm,
            top_hat_thickness_mm=req.top_hat_thickness_mm,
            hollow_bore_diameter_mm=req.hollow_bore_diameter_mm,
            hollow_bore_depth_mm=req.hollow_bore_depth_mm,
            tuning_screw_diameter_mm=req.tuning_screw_diameter_mm,
            top_diel=top_diel,
            width_mm=req.width_mm,
            length_mm=req.length_mm,
            height_mm=req.height_mm,
            thickness_mm=req.thickness_mm,
            cutoff_freq_mhz=req.cutoff_freq_mhz,
            z0_ohm=req.z0_ohm,
            z_high_ohm=req.z_high_ohm,
            w_high_mm=req.w_high_mm,
            l_high_mm=req.l_high_mm,
            z_low_ohm=req.z_low_ohm,
            w_low_mm=req.w_low_mm,
            l_low_mm=req.l_low_mm,
            a_mm=req.a_mm,
            b_mm=req.b_mm,
            cavity_length_mm=req.cavity_length_mm,
            radius_mm=req.radius_mm,
            a_siw_mm=req.a_siw_mm,
            via_diameter_mm=req.via_diameter_mm,
            via_pitch_mm=req.via_pitch_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    data = {
        "kind": res.kind,
        "mode_label": res.mode_label,
        "f_res_mhz": res.f_res_mhz,
        "f_spurious_mhz": res.f_spurious_mhz,
        "spurious_ratio": res.spurious_ratio,
        "unloaded_q": res.unloaded_q,
        "q_conductor": res.q_conductor,
        "q_dielectric": res.q_dielectric,
        "dielectric_pe": res.dielectric_pe,
        "loaded_q": res.loaded_q,
        "bw_3db_mhz": res.bw_3db_mhz,
        "insertion_loss_db": res.insertion_loss_db,
        "tuning_sensitivity_mhz_per_mm": res.tuning_sensitivity_mhz_per_mm,
        "effective_gap_mm": res.effective_gap_mm,
        "residual_air_gap_mm": res.residual_air_gap_mm,
        "air_gap_sensitivity_mhz_per_0p02mm": res.air_gap_sensitivity_mhz_per_0p02mm,
        "top_diel_od_mm": res.top_diel_od_mm,
        "top_diel_id_mm": res.top_diel_id_mm,
        "top_diel_thickness_mm": res.top_diel_thickness_mm,
        "top_diel_warnings": list(res.top_diel_warnings),
        "freq_mhz": res.freq_mhz.tolist(),
        "s11_db": res.s11_db.tolist(),
        "s21_db": res.s21_db.tolist(),
    }
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/solve-rod", response_model=ApiEnvelope[dict])
def api_dimension_solve_rod(req: CoaxialRodSolveRequest) -> ApiEnvelope[dict]:
    """Solve exact coaxial resonator rod length (and optional miniaturized height) for target_f0_mhz."""
    t0 = time.perf_counter()
    try:
        top_diel = (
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
        )
        solved = solve_coaxial_miniaturized_unit(
            req.target_f0_mhz,
            outer_diameter_mm=req.outer_diameter_mm,
            inner_diameter_mm=req.inner_diameter_mm,
            cavity_height_mm=req.cavity_height_mm,
            er=req.er,
            cross_section=req.cross_section,
            cavity_corner_radius_mm=req.cavity_corner_radius_mm,
            post_cross_section=req.post_cross_section,
            post_style=req.post_style,
            top_hat_diameter_mm=req.top_hat_diameter_mm,
            top_hat_thickness_mm=req.top_hat_thickness_mm,
            hollow_bore_diameter_mm=req.hollow_bore_diameter_mm,
            hollow_bore_depth_mm=req.hollow_bore_depth_mm,
            tuning_screw_diameter_mm=req.tuning_screw_diameter_mm,
            tuning_screw_depth_mm=req.tuning_screw_depth_mm,
            top_diel=top_diel,
            solve_mode=req.solve_mode,
            target_top_gap_mm=req.target_top_gap_mm,
            target_residual_air_gap_mm=req.target_residual_air_gap_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ApiEnvelope(
        ok=True,
        data={
            "rod_length_mm": solved.rod_length_mm,
            "cavity_height_mm": solved.cavity_height_mm,
            "top_gap_mm": solved.top_gap_mm,
            "residual_air_gap_mm": solved.residual_air_gap_mm,
            "achieved_f0_mhz": solved.achieved_f0_mhz,
            "solve_mode": solved.solve_mode,
            "baseline_air_rod_length_mm": solved.baseline_air_rod_length_mm,
            "baseline_air_cavity_height_mm": solved.baseline_air_cavity_height_mm,
            "rod_reduction_mm": solved.rod_reduction_mm,
            "rod_reduction_pct": solved.rod_reduction_pct,
            "height_reduction_mm": solved.height_reduction_mm,
            "height_reduction_pct": solved.height_reduction_pct,
            "volume_reduction_pct": solved.volume_reduction_pct,
            "top_diel_od_mm": solved.top_diel_od_mm,
            "top_diel_id_mm": solved.top_diel_id_mm,
            "top_diel_thickness_mm": solved.top_diel_thickness_mm,
            "warnings": list(solved.warnings),
            "post_style": req.post_style,
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/tap-qe-sweep", response_model=ApiEnvelope[dict])
def api_dimension_tap_qe_sweep(req: TapQeSweepRequest) -> ApiEnvelope[dict]:
    """Compute I/O tap external Qe sweep curve and inverse lookup for coaxial calibration Step 2."""
    t0 = time.perf_counter()
    try:
        sw = calibrate_coaxial_tap_qe(
            tap_style=req.tap_style,
            port_face=req.port_face,
            center_freq_mhz=req.center_freq_mhz,
            outer_diameter_mm=req.outer_diameter_mm,
            inner_diameter_mm=req.inner_diameter_mm,
            cross_section=req.cross_section,
            cavity_corner_radius_mm=req.cavity_corner_radius_mm,
            post_cross_section=req.post_cross_section,
            post_style=req.post_style,
            top_hat_diameter_mm=req.top_hat_diameter_mm,
            top_hat_thickness_mm=req.top_hat_thickness_mm,
            rod_length_mm=req.rod_length_mm,
            cavity_height_mm=req.cavity_height_mm,
            port_height_in_mm=req.port_height_in_mm,
            port_height_out_mm=req.port_height_out_mm,
            flange_half_height_mm=req.flange_half_height_mm,
            insulator_radius_mm=req.insulator_radius_mm,
            tap_connection_style=req.tap_connection_style,
            tap_arm_width_mm=req.tap_arm_width_mm,
            tap_arm_thickness_mm=req.tap_arm_thickness_mm,
            tap_wall_clearance_mm=req.tap_wall_clearance_mm,
            target_qe_in=req.target_qe_in,
            target_qe_out=req.target_qe_out,
            z0_port_ohm=req.z0_port_ohm,
            er=req.er,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ApiEnvelope(
        ok=True,
        data={
            "tap_style": sw.tap_style,
            "port_face": sw.port_face,
            "param_name": sw.param_name,
            "param_unit": sw.param_unit,
            "sweep_values": list(sw.sweep_values),
            "qe_values": list(sw.qe_values),
            "target_qe_in": sw.target_qe_in,
            "target_qe_out": sw.target_qe_out,
            "recommended_in": sw.recommended_in,
            "recommended_out": sw.recommended_out,
            "port_height_in_mm": sw.port_height_in_mm,
            "port_height_out_mm": sw.port_height_out_mm,
            "recommended_port_height_mm": sw.recommended_port_height_mm,
            "min_safe_port_height_mm": sw.min_safe_port_height_mm,
            "max_safe_port_height_mm": sw.max_safe_port_height_mm,
            "jog_inductance_nh_in": sw.jog_inductance_nh_in,
            "jog_inductance_nh_out": sw.jog_inductance_nh_out,
            "clearance_warnings": list(sw.clearance_warnings),
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )
