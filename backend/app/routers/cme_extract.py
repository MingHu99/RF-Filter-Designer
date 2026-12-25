"""Coupling Matrix Extraction (CME) and synthetic Touchstone S2P generation routes."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException

from app.core.coax_loading import TopDielectricRingSpec
from app.core.matrix import CouplingMatrix
from app.routers.projects_cat import serialize_coupling_matrix as _serialize_matrix
from app.schemas import (
    ApiEnvelope,
    CmeCouplingErrorSchema,
    CmeExtractRequest,
    CmePortPhaseSchema,
    CmeResonatorDetuningSchema,
    CmeResponseData,
    CmeSyntheticS2PData,
    CmeSyntheticS2PRequest,
    Diagnostics,
    TimeDomainGatePreviewRequest,
)
from app.services.task_store import task_store
from app.services.touchstone import export_raw_s2p_string, parse_touchstone_s2p_string

router = APIRouter()


@router.post("/api/v1/extract/synthetic-s2p", response_model=ApiEnvelope[CmeSyntheticS2PData])
def api_generate_synthetic_s2p(req: CmeSyntheticS2PRequest) -> ApiEnvelope[CmeSyntheticS2PData]:
    """Generate a physically realistic detuned, lossy, phase-loaded, noisy .s2p dataset."""
    t0 = time.perf_counter()
    from app.core.cme import generate_synthetic_measured_s2p_data

    try:
        cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        cm_true, f_mhz, s11, s21, s22 = generate_synthetic_measured_s2p_data(
            ideal_cm=cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            detune_pct=req.detune_pct,
            unloaded_q=req.unloaded_q,
            port1_phase_deg=req.port1_phase_deg,
            port2_phase_deg=req.port2_phase_deg,
            port1_slope_rad=req.port1_slope_rad,
            port2_slope_rad=req.port2_slope_rad,
            noise_db=req.noise_db,
            num_points=req.num_points,
            span_factor=req.span_factor,
            seed=req.seed,
        )
        s2p_text = export_raw_s2p_string(f_mhz, s11, s21, s22, name="synthetic_measured")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ApiEnvelope(
        ok=True,
        data=CmeSyntheticS2PData(
            s2p_text=s2p_text,
            perturbed_matrix=cm_true.matrix.tolist(),
            detune_pct=req.detune_pct,
            unloaded_q=req.unloaded_q,
            noise_db=req.noise_db,
            port1_phase_deg=req.port1_phase_deg,
            port2_phase_deg=req.port2_phase_deg,
        ),
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/extract/matrix", response_model=ApiEnvelope[CmeResponseData])
def api_extract_coupling_matrix(req: CmeExtractRequest) -> ApiEnvelope[CmeResponseData]:
    """Extract coupling matrix, port phase loading, Q_u, and Delta-M diagnostics from .s2p or S-arrays."""
    t0 = time.perf_counter()
    from app.core.cme import apply_time_domain_gating, extract_coupling_matrix
    from app.core.dimension import recommend_coaxial_screw_adjustment

    try:
        if req.s2p_text is not None:
            parsed = parse_touchstone_s2p_string(req.s2p_text)
            f_arr, s11_arr, s21_arr, s22_arr = (
                parsed.freq_mhz,
                parsed.s11,
                parsed.s21,
                parsed.s22,
            )
        else:
            required = (
                req.freq_mhz,
                req.s11_re,
                req.s11_im,
                req.s21_re,
                req.s21_im,
                req.s22_re,
                req.s22_im,
            )
            if any(x is None for x in required):
                raise ValueError(
                    "Provide either 's2p_text' or all of 'freq_mhz', 's11_re/im', 's21_re/im', 's22_re/im'."
                )
            f_arr = np.asarray(req.freq_mhz, dtype=np.float64)
            s11_arr = np.asarray(req.s11_re, dtype=np.float64) + 1j * np.asarray(
                req.s11_im, dtype=np.float64
            )
            s21_arr = np.asarray(req.s21_re, dtype=np.float64) + 1j * np.asarray(
                req.s21_im, dtype=np.float64
            )
            s22_arr = np.asarray(req.s22_re, dtype=np.float64) + 1j * np.asarray(
                req.s22_im, dtype=np.float64
            )

        target_cm = (
            CouplingMatrix.from_array(
                np.asarray(req.target_matrix, dtype=np.float64), req.target_topology
            )
            if req.target_matrix is not None
            else None
        )
        mask_arr = (
            np.asarray(req.sparsity_mask, dtype=bool) if req.sparsity_mask is not None else None
        )

        if req.td_gate_enabled:
            gated = apply_time_domain_gating(
                f_arr,
                s11_arr,
                s21_arr,
                s22_arr,
                gate_start_ns=req.td_gate_start_ns,
                gate_stop_ns=req.td_gate_stop_ns,
            )
            f_arr = gated.freq_mhz
            s11_arr = gated.s11_gated
            s21_arr = gated.s21_gated
            s22_arr = gated.s22_gated

        res = extract_coupling_matrix(
            freq_mhz=f_arr,
            s11=s11_arr,
            s21=s21_arr,
            s22=s22_arr,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            order=req.order,
            target_topology=req.target_topology,
            target_matrix=target_cm,
            sparsity_mask=mask_arr,
            remove_port_phase=req.remove_port_phase,
            fit_loss=req.fit_loss,
            crop_span_factor=req.crop_span_factor,
            smooth_window=req.smooth_window,
            allow_corner_parasitics=req.allow_corner_parasitics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    floor = 1e-12

    def _to_db(arr: np.ndarray) -> list[float]:
        return (20.0 * np.log10(np.maximum(np.abs(arr), floor))).tolist()

    detuning_items: list[dict[str, Any]] = []
    for d in res.resonator_detunings:
        screw_rec = None
        if req.cavity_geometry is not None:
            cg = req.cavity_geometry
            cav_idx = max(0, d.index - 1)
            rod_len_i = (
                float(cg.rod_lengths_mm[cav_idx])
                if (cg.rod_lengths_mm is not None and cav_idx < len(cg.rod_lengths_mm))
                else float(cg.rod_length_mm)
            )
            cur_screw_i = (
                float(cg.tuning_screw_depths_mm[cav_idx])
                if (
                    cg.tuning_screw_depths_mm is not None
                    and cav_idx < len(cg.tuning_screw_depths_mm)
                )
                else float(cg.tuning_screw_depth_mm)
            )
            cur_screw_d_i = (
                float(cg.tuning_screw_diameters_mm[cav_idx])
                if (
                    cg.tuning_screw_diameters_mm is not None
                    and cav_idx < len(cg.tuning_screw_diameters_mm)
                )
                else float(cg.tuning_screw_diameter_mm)
            )
            try:
                screw_rec = recommend_coaxial_screw_adjustment(
                    delta_freq_mhz=d.delta_freq_mhz,
                    outer_diameter_mm=cg.cavity_width_mm,
                    inner_diameter_mm=cg.rod_diameter_mm,
                    rod_length_mm=rod_len_i,
                    cavity_height_mm=cg.cavity_height_mm,
                    current_screw_depth_mm=cur_screw_i,
                    tuning_screw_diameter_mm=cur_screw_d_i,
                    cross_section=cg.cross_section,
                    cavity_corner_radius_mm=cg.cavity_corner_radius_mm,
                    post_cross_section=cg.post_cross_section,
                    post_style=cg.post_style,
                    top_hat_diameter_mm=cg.top_hat_diameter_mm,
                    top_hat_thickness_mm=cg.top_hat_thickness_mm,
                    hollow_bore_diameter_mm=cg.hollow_bore_diameter_mm,
                    hollow_bore_depth_mm=cg.hollow_bore_depth_mm,
                    material=cg.material,
                    top_diel=(
                        TopDielectricRingSpec(
                            enabled=True,
                            preset=cg.top_diel_preset,
                            er=cg.top_diel_er,
                            tan_d=cg.top_diel_tan_d,
                            outer_diameter_mm=cg.top_diel_od_mm,
                            inner_diameter_mm=cg.top_diel_id_mm,
                            thickness_mm=cg.top_diel_thickness_mm,
                        )
                        if cg.top_diel_enabled
                        else None
                    ),
                )
            except ValueError:
                screw_rec = None
        detuning_items.append(
            CmeResonatorDetuningSchema(
                index=d.index,
                label=d.label,
                ideal_mii=d.ideal_mii,
                extracted_mii=d.extracted_mii,
                delta_mii=d.delta_mii,
                delta_freq_mhz=d.delta_freq_mhz,
                estimated_qu=d.estimated_qu,
                current_screw_depth_mm=screw_rec.current_depth_mm if screw_rec else None,
                recommended_screw_delta_mm=screw_rec.recommended_delta_mm if screw_rec else None,
                recommended_screw_depth_mm=screw_rec.recommended_depth_mm if screw_rec else None,
                screw_sensitivity_mhz_per_mm=screw_rec.sensitivity_mhz_per_mm if screw_rec else None,
                screw_limit_hit=screw_rec.limit_hit if screw_rec else None,
                remaining_freq_mhz=screw_rec.remaining_freq_mhz if screw_rec else None,
            ).model_dump()
        )

    payload_dict: dict[str, Any] = {
        "extracted_matrix": _serialize_matrix(res.extracted_matrix).model_dump(),
        "delta_matrix": res.delta_matrix.tolist() if res.delta_matrix is not None else None,
        "port_phase": CmePortPhaseSchema(
            port1_phase_deg=res.port_phase.port1_phase_deg,
            port2_phase_deg=res.port_phase.port2_phase_deg,
            port1_delay_ns=res.port_phase.port1_delay_ns,
            port2_delay_ns=res.port_phase.port2_delay_ns,
            port1_slope_rad_per_omega=res.port_phase.port1_slope_rad_per_omega,
            port2_slope_rad_per_omega=res.port_phase.port2_slope_rad_per_omega,
        ).model_dump(),
        "estimated_unloaded_q": list(res.estimated_unloaded_q),
        "mean_unloaded_q": res.mean_unloaded_q,
        "freq_mhz": res.freq_mhz.tolist(),
        "measured_s11_db": _to_db(res.measured_s11),
        "measured_s21_db": _to_db(res.measured_s21),
        "measured_s22_db": _to_db(res.measured_s22),
        "reconstructed_s11_db": _to_db(res.reconstructed_s11),
        "reconstructed_s21_db": _to_db(res.reconstructed_s21),
        "reconstructed_s22_db": _to_db(res.reconstructed_s22),
        "deembedded_s11_phase_deg": np.degrees(np.angle(res.deembedded_s11)).tolist(),
        "reconstructed_s11_phase_deg": np.degrees(np.angle(res.reconstructed_response.s11)).tolist(),
        "complex_rmse": res.complex_rmse,
        "passband_s11_rmse_db": res.passband_s11_rmse_db,
        "passband_s21_rmse_db": res.passband_s21_rmse_db,
        "passband_rmse_db": res.passband_rmse_db,
        "resonator_detunings": detuning_items,
        "coupling_errors": [
            CmeCouplingErrorSchema(
                row=c.row,
                col=c.col,
                label=c.label,
                ideal_value=c.ideal_value,
                extracted_value=c.extracted_value,
                delta_value=c.delta_value,
                error_pct=c.error_pct,
            ).model_dump()
            for c in res.coupling_errors
        ],
        "method_used": res.method_used,
        "converged": res.converged,
        "blind_port_sign_ambiguity": res.blind_port_sign_ambiguity,
    }
    task_id = task_store.save_result("cme_extract", payload_dict)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=CmeResponseData(task_id=task_id, **payload_dict),
        diagnostics=Diagnostics(elapsed_ms=round(elapsed_ms, 3), warnings=list(res.warnings)),
    )


@router.post("/api/v1/extract/td-gate-preview", response_model=ApiEnvelope[dict])
def api_td_gate_preview(req: TimeDomainGatePreviewRequest) -> ApiEnvelope[dict]:
    """Preview VNA-style IFFT time-domain gating (raw vs gated impulse & S-parameter overlay)."""
    t0 = time.perf_counter()
    from app.core.cme import apply_time_domain_gating

    try:
        parsed = parse_touchstone_s2p_string(req.s2p_text)
        res = apply_time_domain_gating(
            parsed.freq_mhz,
            parsed.s11,
            parsed.s21,
            parsed.s22,
            gate_start_ns=req.gate_start_ns,
            gate_stop_ns=req.gate_stop_ns,
            taper_fraction=req.taper_fraction,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    to_db = lambda arr: np.clip(20.0 * np.log10(np.maximum(np.abs(arr), 1e-7)), -100.0, 2.0).tolist()
    gated_s2p = export_raw_s2p_string(
        res.freq_mhz,
        res.s11_gated,
        res.s21_gated,
        res.s22_gated,
        name="td_gated",
    )
    return ApiEnvelope(
        ok=True,
        data={
            "freq_mhz": res.freq_mhz.tolist(),
            "raw_s11_db": to_db(parsed.s11),
            "raw_s21_db": to_db(parsed.s21),
            "gated_s11_db": to_db(res.s11_gated),
            "gated_s21_db": to_db(res.s21_gated),
            "time_ns": res.time_ns.tolist(),
            "h11_raw_db": res.h11_raw_db.tolist(),
            "h21_raw_db": res.h21_raw_db.tolist(),
            "h11_gated_db": res.h11_gated_db.tolist(),
            "h21_gated_db": res.h21_gated_db.tolist(),
            "gate_start_ns": res.gate_start_ns,
            "gate_stop_ns": res.gate_stop_ns,
            "suggested_start_ns": res.suggested_start_ns,
            "suggested_stop_ns": res.suggested_stop_ns,
            "time_resolution_ns": res.time_resolution_ns,
            "max_unambiguous_ns": res.max_unambiguous_ns,
            "gated_s2p_text": gated_s2p,
        },
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )
