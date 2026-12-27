"""Reliability analysis (TDR, Monte Carlo, power, thermal, CNC tolerance) and SQLite task history routes."""

from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, HTTPException

from app.core.analysis import (
    CAVITY_THERMAL_MATERIALS,
    SpecMaskRule,
    compute_power_handling,
    compute_thermal_drift,
    compute_time_domain,
    get_cavity_thermal_material,
    run_cnc_tolerance_analysis,
    run_monte_carlo,
)
from app.core.coax_loading import TopDielectricRingSpec
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix
from app.core.sensitivity import (
    compute_local_frequency_sensitivity,
    compute_parametric_sweep,
    compute_sensitivity_tornado,
)
from app.core.spurious import analyze_wideband_spurious
from app.routers.synth_response import _serialize_response
from app.schemas import (
    ApiEnvelope,
    CavityThermalMaterialSchema,
    CncToleranceRequest,
    Diagnostics,
    LocalSensitivityRequest,
    MonteCarloRequest,
    MonteCarloResponseData,
    ParametricSweepRequest,
    PowerHandlingRequest,
    PowerHandlingResponseData,
    SensitivityTornadoRequest,
    SpuriousAnalysisRequest,
    TaskRecord,
    TaskSummary,
    ThermalDriftRequest,
    ThermalDriftResponseData,
    TimeDomainRequest,
    TimeDomainResponseData,
)
from app.services.task_store import task_store

router = APIRouter()


@router.post("/api/v1/analyze/time-domain", response_model=ApiEnvelope[TimeDomainResponseData])
def api_analyze_time_domain(req: TimeDomainRequest) -> ApiEnvelope[TimeDomainResponseData]:
    """Compute time-domain TDR / impulse response from a coupling matrix."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        sim = simulate_coupling_matrix(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            num_points=req.num_points,
            span_factor=req.span_factor,
            unloaded_q=req.unloaded_q,
            filter_type=req.filter_type,
        )
        td = compute_time_domain(sim, window=req.window, zero_pad_factor=req.zero_pad_factor)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    payload_dict = {
        "time_ns": td.time_ns.tolist(),
        "h11_db": td.h11_db.tolist(),
        "h21_db": td.h21_db.tolist(),
        "peak_delay_ns": td.peak_delay_ns,
        "time_resolution_ns": td.time_resolution_ns,
        "max_unambiguous_ns": td.max_unambiguous_ns,
    }
    task_id = task_store.save_result("time_domain", payload_dict)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=TimeDomainResponseData(task_id=task_id, **payload_dict),
        diagnostics=Diagnostics(elapsed_ms=round(elapsed_ms, 3)),
    )


@router.post("/api/v1/analyze/monte-carlo", response_model=ApiEnvelope[MonteCarloResponseData])
def api_analyze_monte_carlo(req: MonteCarloRequest) -> ApiEnvelope[MonteCarloResponseData]:
    """Run vectorized Monte Carlo tolerance and yield analysis (persisted in SQLite)."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        rules = [
            SpecMaskRule(
                parameter=m.parameter,
                f_start_mhz=m.f_start_mhz,
                f_stop_mhz=m.f_stop_mhz,
                limit_db=m.limit_db,
                comparator=m.comparator,
            )
            for m in req.masks
        ]
        mc = run_monte_carlo(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            num_samples=req.num_samples,
            freq_tol_mhz=req.freq_tol_mhz,
            coupling_tol_pct=req.coupling_tol_pct,
            unloaded_q=req.unloaded_q,
            num_points=req.num_points,
            span_factor=req.span_factor,
            masks=rules,
            seed=req.seed,
            filter_type=req.filter_type,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    payload_dict = {
        "num_samples": mc.num_samples,
        "passed_count": mc.passed_count,
        "yield_pct": mc.yield_pct,
        "seed": mc.seed,
        "freq_mhz": mc.freq_mhz.tolist(),
        "s11_p05_db": mc.s11_p05_db.tolist(),
        "s11_p50_db": mc.s11_p50_db.tolist(),
        "s11_p95_db": mc.s11_p95_db.tolist(),
        "s11_worst_db": mc.s11_worst_db.tolist(),
        "s21_p05_db": mc.s21_p05_db.tolist(),
        "s21_p50_db": mc.s21_p50_db.tolist(),
        "s21_p95_db": mc.s21_p95_db.tolist(),
        "s21_worst_db": mc.s21_worst_db.tolist(),
    }
    task_id = task_store.save_result("monte_carlo", payload_dict)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=MonteCarloResponseData(task_id=task_id, **payload_dict),
        diagnostics=Diagnostics(iterations=mc.num_samples, elapsed_ms=round(elapsed_ms, 3)),
    )


@router.post("/api/v1/analyze/power", response_model=ApiEnvelope[PowerHandlingResponseData])
def api_analyze_power(req: PowerHandlingRequest) -> ApiEnvelope[PowerHandlingResponseData]:
    """Compute per-resonator stored energy and peak voltage distribution."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        pwr = compute_power_handling(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            unloaded_q=req.unloaded_q,
            num_points=req.num_points,
            span_factor=min(req.span_factor, 2.5),
            filter_type=req.filter_type,
            resonator_gap_mm=req.resonator_gap_mm,
            cavity_impedance_ohm=req.cavity_impedance_ohm,
            ambient_pressure_torr=req.ambient_pressure_torr,
            edge_enhancement_beta=req.edge_enhancement_beta,
            filter_kind=req.filter_kind,
            waveguide_a_mm=req.waveguide_a_mm,
            waveguide_b_mm=req.waveguide_b_mm,
            cavity_length_mm=req.cavity_length_mm,
            radius_mm=req.radius_mm,
            top_diel_thickness_mm=req.top_diel_thickness_mm,
            top_diel_er=req.top_diel_er,
            substrate_er=req.substrate_er,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    payload_dict = {
        "freq_mhz": pwr.freq_mhz.tolist(),
        "resonator_labels": list(pwr.resonator_labels),
        "voltage_norm_curves": pwr.voltage_norm_curves.tolist(),
        "peak_voltage_norm": list(pwr.peak_voltage_norm),
        "peak_energy_nj_per_w": list(pwr.peak_energy_nj_per_w),
        "peak_freq_mhz": list(pwr.peak_freq_mhz),
        "bottleneck_resonator": pwr.bottleneck_resonator,
        "max_voltage_norm": pwr.max_voltage_norm,
        "estimated_peak_power_factor": pwr.estimated_peak_power_factor,
        "resonator_gap_mm": pwr.resonator_gap_mm,
        "ambient_pressure_torr": pwr.ambient_pressure_torr,
        "peak_voltage_v_at_1w": pwr.peak_voltage_v_at_1w,
        "peak_efield_v_per_m_at_1w": pwr.peak_efield_v_per_m_at_1w,
        "air_breakdown_efield_v_per_m": pwr.air_breakdown_efield_v_per_m,
        "estimated_air_breakdown_power_w": pwr.estimated_air_breakdown_power_w,
        "multipactor_fd_ghz_mm": pwr.multipactor_fd_ghz_mm,
        "multipactor_susceptible": pwr.multipactor_susceptible,
        "estimated_multipactor_power_w": pwr.estimated_multipactor_power_w,
    }
    task_id = task_store.save_result("power_handling", payload_dict)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=PowerHandlingResponseData(task_id=task_id, **payload_dict),
        diagnostics=Diagnostics(elapsed_ms=round(elapsed_ms, 3)),
    )


@router.get(
    "/api/v1/analyze/thermal/materials",
    response_model=ApiEnvelope[list[CavityThermalMaterialSchema]],
)
def api_list_thermal_materials() -> ApiEnvelope[list[CavityThermalMaterialSchema]]:
    """Return handbook thermal and RF electrical presets for common cavity filter materials."""
    return ApiEnvelope(
        ok=True,
        data=[
            CavityThermalMaterialSchema(
                id=m.id,
                name=m.name,
                grade=m.grade,
                cte_ppm_per_c=m.cte_ppm_per_c,
                thermal_conductivity_w_mk=m.thermal_conductivity_w_mk,
                bulk_conductivity_s_m=m.bulk_conductivity_s_m,
                surface_conductivity_s_m=m.surface_conductivity_s_m,
                tcr_per_c=m.tcr_per_c,
                density_g_cm3=m.density_g_cm3,
                silver_plated=m.silver_plated,
                notes=m.notes,
                is_composite_estimate=m.is_composite_estimate,
            )
            for m in CAVITY_THERMAL_MATERIALS
        ],
    )


@router.post("/api/v1/analyze/thermal", response_model=ApiEnvelope[ThermalDriftResponseData])
def api_analyze_thermal(req: ThermalDriftRequest) -> ApiEnvelope[ThermalDriftResponseData]:
    """Compute uniform thermal expansion (CTE) frequency shift and Q_u(T) RL/IL degradation."""
    t0 = time.perf_counter()
    try:
        mat = get_cavity_thermal_material(req.material_id) if req.material_id else None
        cte_val = (
            float(req.cte_ppm_per_c)
            if req.cte_ppm_per_c is not None
            else (mat.cte_ppm_per_c if mat is not None else 23.1)
        )
        tcr_val = (
            float(req.tcr_per_c)
            if req.tcr_per_c is not None
            else (mat.tcr_per_c if mat is not None else 0.0)
        )
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        th = compute_thermal_drift(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            cte_ppm_per_c=cte_val,
            delta_temp_c=req.delta_temp_c,
            unloaded_q=req.unloaded_q,
            num_points=req.num_points,
            span_factor=req.span_factor,
            filter_type=req.filter_type,
            tcr_per_c=tcr_val,
            material_id=mat.id if mat is not None else None,
            filter_kind=req.filter_kind,
            ceramic_tau_f_ppm_per_c=req.ceramic_tau_f_ppm_per_c,
            top_diel_enabled=req.top_diel_enabled,
            top_diel_tce_ppm_per_c=req.top_diel_tce_ppm_per_c,
            top_diel_loading_fraction=req.top_diel_loading_fraction,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    nom_ser = _serialize_response(th.nominal).model_dump()
    sh_ser = _serialize_response(th.shifted).model_dump()
    payload_dict = {
        "material_id": th.material_id,
        "cte_ppm_per_c": th.cte_ppm_per_c,
        "tcr_per_c": th.tcr_per_c,
        "q_scale_factor": th.q_scale_factor,
        "delta_temp_c": th.delta_temp_c,
        "freq_shift_mhz": th.freq_shift_mhz,
        "delta_omega": th.delta_omega,
        "nominal_passband_rl_db": th.nominal_passband_rl_db,
        "shifted_passband_rl_db": th.shifted_passband_rl_db,
        "nominal_passband_il_db": th.nominal_passband_il_db,
        "shifted_passband_il_db": th.shifted_passband_il_db,
        "nominal": nom_ser,
        "shifted": sh_ser,
    }
    task_id = task_store.save_result("thermal_drift", payload_dict)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=ThermalDriftResponseData(task_id=task_id, **payload_dict),
        diagnostics=Diagnostics(elapsed_ms=round(elapsed_ms, 3)),
    )


@router.post("/api/v1/analyze/cnc-tolerance", response_model=ApiEnvelope[dict])
def api_analyze_cnc_tolerance(req: CncToleranceRequest) -> ApiEnvelope[dict]:
    """Evaluate physical CNC machining tolerance (±mm) Monte Carlo yield & screw-tuning margin."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), req.topology)
        res = run_cnc_tolerance_analysis(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            rod_lengths_mm=req.rod_lengths_mm,
            cavity_height_mm=req.cavity_height_mm,
            tuning_screw_diameters_mm=req.tuning_screw_diameters_mm,
            tuning_screw_depths_mm=req.tuning_screw_depths_mm,
            iris_widths_mm=req.iris_widths_mm,
            rod_tol_mm=req.rod_tol_mm,
            iris_tol_mm=req.iris_tol_mm,
            target_rl_db=req.target_rl_db,
            num_samples=req.num_samples,
            unloaded_q=req.unloaded_q,
            seed=req.seed,
            channel_mode=req.channel_mode,
            cavity_width_mm=req.cavity_width_mm,
            rod_diameter_mm=req.rod_diameter_mm,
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
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={
            "rod_tol_mm": res.rod_tol_mm,
            "iris_tol_mm": res.iris_tol_mm,
            "derived_freq_tol_mhz": res.derived_freq_tol_mhz,
            "derived_coupling_tol_pct": res.derived_coupling_tol_pct,
            "as_machined_yield_pct": res.as_machined_yield_pct,
            "worst_3sigma_df_mhz": res.worst_3sigma_df_mhz,
            "per_cavity_margin": list(res.per_cavity_margin),
            "tunable_margin_ok": res.tunable_margin_ok,
            "summary": res.summary,
            "mc_passed": res.mc_result.passed_count,
            "mc_samples": res.mc_result.num_samples,
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/analyze/spurious", response_model=ApiEnvelope[dict])
def api_analyze_spurious(req: SpuriousAnalysisRequest) -> ApiEnvelope[dict]:
    """Predict wideband spurious passbands and higher-order modes (0.1f0 ~ 5f0)."""
    t0 = time.perf_counter()
    try:
        from app.core.planar_synth import PLANAR_LPF_KINDS

        is_lpf = req.filter_kind in PLANAR_LPF_KINDS or req.filter_type == "lowpass"
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom") if req.matrix is not None else None
        if cm is None and not is_lpf:
            raise ValueError(f"Coupling matrix is required for bandpass wideband spurious analysis ({req.filter_kind}).")
        res = analyze_wideband_spurious(
            cm,
            order=req.order if req.order is not None else (cm.order if cm is not None else 5),
            filter_kind=req.filter_kind,
            filter_type=req.filter_type,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            return_loss_db=req.return_loss_db,
            unloaded_q=req.unloaded_q,
            cavity_width_mm=req.cavity_width_mm,
            cavity_height_mm=req.cavity_height_mm,
            rod_length_mm=req.rod_length_mm,
            radius_mm=req.radius_mm,
            puck_diameter_mm=req.puck_diameter_mm,
            puck_height_mm=req.puck_height_mm,
            ch2_center_freq_mhz=req.ch2_center_freq_mhz,
            ch2_bandwidth_mhz=req.ch2_bandwidth_mhz,
            substrate_er=req.substrate_er,
            substrate_h_mm=req.substrate_h_mm,
            z0_ohm=req.z0_ohm,
            lpf_z_high_ohm=req.lpf_z_high_ohm,
            lpf_z_low_ohm=req.lpf_z_low_ohm,
            radial_angle_deg=req.radial_angle_deg,
            radial_butterfly=req.radial_butterfly,
            spiral_shape=req.spiral_shape,
            stub_ind_z_ohm=req.stub_ind_z_ohm,
            stub_cap_z_ohm=req.stub_cap_z_ohm,
            rejection_goals=(
                [g.model_dump() for g in req.rejection_goals] if req.rejection_goals else None
            ),
            max_freq_mult=req.max_freq_mult,
            num_points=req.num_points,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={
            "filter_kind": res.filter_kind,
            "fundamental_mhz": res.fundamental_mhz,
            "max_freq_mhz": res.max_freq_mhz,
            "freq_mhz": res.freq_mhz.tolist(),
            "s21_db": res.s21_db.tolist(),
            "s11_db": res.s11_db.tolist(),
            "spurious_modes": [
                {
                    "mode_name": m.mode_name,
                    "freq_mhz": m.freq_mhz,
                    "ratio_to_f0": m.ratio_to_f0,
                    "peak_s21_db": m.peak_s21_db,
                    "severity": m.severity,
                    "mitigation_tip": m.mitigation_tip,
                }
                for m in res.spurious_modes
            ],
            "first_spurious_mhz": res.first_spurious_mhz,
            "spurious_free_window_mhz": res.spurious_free_window_mhz,
            "spurious_free_ratio": res.spurious_free_ratio,
            "electrical_length_deg": res.electrical_length_deg,
            "summary": res.summary,
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/analyze/sensitivity", response_model=ApiEnvelope[dict])
def api_analyze_sensitivity(req: SensitivityTornadoRequest) -> ApiEnvelope[dict]:
    """Compute +/- tolerance sensitivity Tornado ranking across all active couplings & resonators."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        res = compute_sensitivity_tornado(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            freq_tol_mhz=req.freq_tol_mhz,
            coupling_tol_pct=req.coupling_tol_pct,
            unloaded_q=req.unloaded_q,
            filter_type=req.filter_type,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={
            "nominal_rl_db": res.nominal_rl_db,
            "nominal_il_db": res.nominal_il_db,
            "freq_tol_mhz": res.freq_tol_mhz,
            "coupling_tol_pct": res.coupling_tol_pct,
            "most_sensitive_label": res.most_sensitive_label,
            "summary": res.summary,
            "items": [
                {
                    "param_key": it.param_key,
                    "label": it.label,
                    "kind": it.kind,
                    "row": it.row,
                    "col": it.col,
                    "nominal_value": it.nominal_value,
                    "perturbation_desc": it.perturbation_desc,
                    "rl_plus_db": it.rl_plus_db,
                    "rl_minus_db": it.rl_minus_db,
                    "rl_delta_plus_db": it.rl_delta_plus_db,
                    "rl_delta_minus_db": it.rl_delta_minus_db,
                    "worst_rl_drop_db": it.worst_rl_drop_db,
                    "il_delta_max_db": it.il_delta_max_db,
                    "tier": it.tier,
                    "tolerance_advice": it.tolerance_advice,
                }
                for it in res.items
            ],
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/analyze/local-sensitivity", response_model=ApiEnvelope[dict])
def api_analyze_local_sensitivity(req: LocalSensitivityRequest) -> ApiEnvelope[dict]:
    """Compute exact single-frequency analytical Jacobian ∂S/∂M_ij for Response -> Topology -> 3D linkage."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        res = compute_local_frequency_sensitivity(
            cm,
            freq_mhz=req.freq_mhz,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            unloaded_q=req.unloaded_q,
            filter_type=req.filter_type,
            target_param=req.target_param,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={
            "freq_mhz": res.freq_mhz,
            "omega_norm": res.omega_norm,
            "target_param": res.target_param,
            "s11_db": res.s11_db,
            "s21_db": res.s21_db,
            "s11_mag": res.s11_mag,
            "s21_mag": res.s21_mag,
            "top_label": res.top_label,
            "summary": res.summary,
            "items": [
                {
                    "param_key": it.param_key,
                    "label": it.label,
                    "kind": it.kind,
                    "row": it.row,
                    "col": it.col,
                    "nominal_value": it.nominal_value,
                    "ds11_db_per_m": it.ds11_db_per_m,
                    "ds21_db_per_m": it.ds21_db_per_m,
                    "ds11_mag_per_m": it.ds11_mag_per_m,
                    "ds21_mag_per_m": it.ds21_mag_per_m,
                    "step_desc": it.step_desc,
                    "step_ds11_db": it.step_ds11_db,
                    "step_ds21_db": it.step_ds21_db,
                    "step_ds11_mag": it.step_ds11_mag,
                    "step_ds21_mag": it.step_ds21_mag,
                    "score": it.score,
                    "share_pct": it.share_pct,
                    "tuning_hint": it.tuning_hint,
                    "target_3d": it.target_3d,
                }
                for it in res.items
            ],
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/analyze/sweep", response_model=ApiEnvelope[dict])
def api_analyze_sweep(req: ParametricSweepRequest) -> ApiEnvelope[dict]:
    """Sweep one coupling matrix entry or unloaded Q across 3..9 steps."""
    t0 = time.perf_counter()
    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        res = compute_parametric_sweep(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            sweep_mode=req.sweep_mode,
            row=req.row,
            col=req.col,
            span_pct=req.span_pct,
            freq_span_mhz=req.freq_span_mhz,
            q_min=req.q_min,
            q_max=req.q_max,
            num_steps=req.num_steps,
            unloaded_q=req.unloaded_q,
            num_points=req.num_points,
            span_factor=req.span_factor,
            filter_type=req.filter_type,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={
            "sweep_target": res.sweep_target,
            "param_label": res.param_label,
            "unit": res.unit,
            "freq_mhz": res.freq_mhz.tolist(),
            "traces": [
                {
                    "step_index": tr.step_index,
                    "label": tr.label,
                    "param_value": tr.param_value,
                    "is_nominal": tr.is_nominal,
                    "s11_db": tr.s11_db.tolist(),
                    "s21_db": tr.s21_db.tolist(),
                    "passband_rl_db": tr.passband_rl_db,
                    "il_at_f0_db": tr.il_at_f0_db,
                }
                for tr in res.traces
            ],
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/tasks", response_model=ApiEnvelope[list[TaskSummary]])
def api_list_tasks(limit: int = 20) -> ApiEnvelope[list[TaskSummary]]:
    """List recent cached analysis task records from SQLite."""
    rows = task_store.list_recent(limit=max(1, min(limit, 100)))
    return ApiEnvelope(
        ok=True,
        data=[TaskSummary.model_validate(r) for r in rows],
    )


@router.get("/api/v1/tasks/{task_id}", response_model=ApiEnvelope[TaskRecord])
def api_get_task(task_id: str) -> ApiEnvelope[TaskRecord]:
    """Retrieve a persisted analysis result by task_id."""
    record = task_store.get_result(task_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
    return ApiEnvelope(ok=True, data=TaskRecord.model_validate(record))
