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

    ts_warnings: list[str] = []
    try:
        if req.s2p_text is not None:
            parsed = parse_touchstone_s2p_string(req.s2p_text)
            ts_warnings.extend(list(getattr(parsed, "warnings", ())))
            f_arr, s11_arr, s21_arr, s22_arr = (
                parsed.freq_mhz,
                parsed.s11,
                parsed.s21,
                parsed.s22,
            )
            if parsed.s12 is not None and len(parsed.s12) == len(parsed.s21):
                recip_err = float(np.max(np.abs(parsed.s21 - parsed.s12)))
                if recip_err > 0.08:
                    ts_warnings.append(
                        f"S2P 互易性偏差较大 max|S21-S12|={recip_err:.3f}，建议检查矢网校准或连接器接触。"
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
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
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

    coupling_error_items: list[dict[str, Any]] = []
    for c in res.coupling_errors:
        phys_param: str | None = None
        rec_delta_mm: float | None = None
        hint: str | None = None
        if req.cavity_geometry is not None and abs(c.ideal_value) > 1e-6:
            cg = req.cavity_geometry
            # Relative correction needed: (|M_ideal| - |M_ext|) / |M_ideal|
            rel_need = (abs(c.ideal_value) - abs(c.extracted_value)) / abs(c.ideal_value)
            n_ord = int(req.order)
            is_port_in = c.row == 0 and c.col == 1
            is_port_out = c.row == n_ord and c.col == n_ord + 1
            is_adj = (1 <= c.row <= n_ord - 1) and (c.col == c.row + 1)
            if (is_port_in or is_port_out) and cg.tap_heights_mm and len(cg.tap_heights_mm) >= 2:
                h_cur = float(cg.tap_heights_mm[0 if is_port_in else 1])
                # Coaxial tap Qe ~ 1 / sin^2(k*h) => M_S1 ~ sin(k*h) ~ h => dh/h ≈ dM/M
                delta_h = float(np.clip(h_cur * rel_need, -0.35 * h_cur, 0.35 * h_cur))
                phys_param = "tap_h_in" if is_port_in else "tap_h_out"
                rec_delta_mm = round(delta_h, 3)
                hint = (
                    f"{'抬高' if delta_h > 0 else '降低'}抽头高度 {delta_h:+.2f} mm"
                    if abs(delta_h) >= 0.02
                    else "端口抽头耦合在公差内"
                )
            elif is_adj:
                k_idx = c.row - 1
                if (
                    cg.channel_mode == "open_channel"
                    and cg.post_spacings_mm
                    and k_idx < len(cg.post_spacings_mm)
                ):
                    s_cur = float(cg.post_spacings_mm[k_idx])
                    # Evanescent interdigital coupling k ~ exp(-alpha * s) => ds ≈ -(1/alpha) * dM/M
                    alpha_est = max(0.05, 3.14159265 / max(1.0, float(cg.cavity_width_mm)))
                    delta_s = float(np.clip(-rel_need / alpha_est, -0.25 * s_cur, 0.25 * s_cur))
                    phys_param = f"post_spacing_{c.row}_{c.col}"
                    rec_delta_mm = round(delta_s, 3)
                    hint = (
                        f"{'拉大' if delta_s > 0 else '缩小'}杆间距 {delta_s:+.2f} mm"
                        if abs(delta_s) >= 0.02
                        else "杆间距耦合在公差内"
                    )
                elif cg.iris_widths_mm and k_idx < len(cg.iris_widths_mm):
                    w_cur = float(cg.iris_widths_mm[k_idx])
                    if w_cur > 0.1:
                        # Bethe thick-iris scaling M ~ W^2.2 => dW/W ≈ (dM/M) / 2.2
                        delta_w = float(np.clip(w_cur * rel_need / 2.2, -0.30 * w_cur, 0.30 * w_cur))
                        phys_param = f"iris_w_{c.row}_{c.col}"
                        rec_delta_mm = round(delta_w, 3)
                        hint = (
                            f"{'加宽' if delta_w > 0 else '收窄'}耦合窗 {delta_w:+.2f} mm（或微调耦合螺钉）"
                            if abs(delta_w) >= 0.02
                            else "窗宽耦合在公差内"
                        )
        coupling_error_items.append(
            CmeCouplingErrorSchema(
                row=c.row,
                col=c.col,
                label=c.label,
                ideal_value=c.ideal_value,
                extracted_value=c.extracted_value,
                delta_value=c.delta_value,
                error_pct=c.error_pct,
                physical_param=phys_param,
                recommended_delta_mm=rec_delta_mm,
                tuning_hint=hint,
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
        "coupling_errors": coupling_error_items,
        "method_used": res.method_used,
        "converged": res.converged,
        "blind_port_sign_ambiguity": res.blind_port_sign_ambiguity,
    }
    task_id = task_store.save_result("cme_extract", payload_dict)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ApiEnvelope(
        ok=True,
        data=CmeResponseData(task_id=task_id, **payload_dict),
        diagnostics=Diagnostics(
            elapsed_ms=round(elapsed_ms, 3),
            warnings=[*ts_warnings, *list(res.warnings)],
        ),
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
