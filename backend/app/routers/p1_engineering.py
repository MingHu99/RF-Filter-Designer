"""Decoupled FastAPI Router for Wave 2 (P1-2 PCB/SIW Reliability & P1-3 Dispersive CME / Trim / Batch Overlay)."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import Field, field_validator

from app.core.dispersive_cme import extract_dispersive_coupling_matrix
from app.core.matrix import CouplingMatrix
from app.core.pcb_reliability import (
    analyze_pcb_power_handling,
    analyze_pcb_process_yield,
    analyze_pcb_thermal_drift,
)
from app.schemas import ApiEnvelope, Diagnostics, FiniteFloat, RejectionGoalItem, StrictBaseModel, _validate_unloaded_q_field
from app.services.planar_trim_tuner import (
    analyze_batch_s2p_units,
    generate_planar_revision_guidance,
)
from app.services.touchstone import parse_touchstone_s2p_string

router = APIRouter(tags=["p1-engineering"])


class PcbReliabilityRequest(StrictBaseModel):
    filter_kind: Literal[
        "siw_cavity",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
    ] = "siw_cavity"
    matrix: list[list[FiniteFloat]] | None = None
    order: int | None = Field(default=None, ge=2, le=16)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=5.0, le=45.0)
    lpf_z_high_ohm: FiniteFloat = Field(default=105.0, ge=20.0, le=240.0)
    lpf_z_low_ohm: FiniteFloat = Field(default=22.0, ge=5.0, le=100.0)
    radial_angle_deg: FiniteFloat = Field(default=60.0, ge=25.0, le=135.0)
    radial_butterfly: bool = True
    spiral_shape: Literal["t_stub", "square", "octagonal"] = "t_stub"
    rejection_goals: list[RejectionGoalItem] | None = Field(default=None, max_length=8)
    center_freq_mhz: FiniteFloat = Field(gt=1.0, le=1e6)
    bandwidth_mhz: FiniteFloat = Field(gt=0.1, le=5e5)
    substrate_preset: str = "rogers_5880"
    er: FiniteFloat | None = Field(default=None, ge=1.0, le=200.0)
    tan_d: FiniteFloat | None = Field(default=None, ge=0.0, le=0.5)
    height_mm: FiniteFloat | None = Field(default=None, gt=0.01, le=25.0)
    copper_thickness_mm: FiniteFloat | None = Field(default=None, gt=0.001, le=1.0)
    roughness_rq_um: FiniteFloat = Field(default=0.4, ge=0.0, le=20.0)
    tcdk_ppm_per_c: FiniteFloat | None = None
    cte_xy_ppm_per_c: FiniteFloat | None = None
    temp_min_c: FiniteFloat = -40.0
    temp_max_c: FiniteFloat = 85.0
    temp_ref_c: FiniteFloat = 25.0
    etch_tol_um: FiniteFloat = Field(default=15.0, ge=0.0, le=200.0)
    er_tol: FiniteFloat | None = Field(default=None, ge=0.0, le=5.0)
    h_tol_pct: FiniteFloat = Field(default=5.0, ge=0.0, le=30.0)
    drill_tol_um: FiniteFloat = Field(default=25.0, ge=0.0, le=200.0)
    min_gap_mm: FiniteFloat | None = Field(default=None, gt=0.01, le=10.0)
    target_rl_db: FiniteFloat = Field(default=16.0, gt=5.0, le=45.0)
    unloaded_q: float | list[float] | None = Field(default=None)
    z0_ohm: FiniteFloat = Field(default=50.0, gt=5.0, le=500.0)
    input_power_w: FiniteFloat = Field(default=10.0, gt=0.001, le=1e5)
    altitude_km: FiniteFloat = Field(default=0.0, ge=0.0, le=50.0)
    num_samples: int = Field(default=250, ge=30, le=2000)
    seed: int = 42

    @field_validator("unloaded_q")
    @classmethod
    def _check_unloaded_q(cls, v: float | list[float] | None) -> float | list[float] | None:
        return _validate_unloaded_q_field(v)


class DispersiveCmeRequest(StrictBaseModel):
    s2p_text: str = Field(min_length=10)
    center_freq_mhz: FiniteFloat = Field(gt=1.0, le=1e6)
    bandwidth_mhz: FiniteFloat = Field(gt=0.1, le=5e5)
    order: int = Field(ge=2, le=16)
    target_topology: str = "folded"
    target_matrix: list[list[FiniteFloat]] | None = None
    max_slope_ratio: FiniteFloat = Field(default=0.25, gt=0.0, le=0.8)
    max_nfev: int = Field(default=80, ge=20, le=400)
    allow_io_dispersion: bool = False


class PlanarTrimGuidanceRequest(StrictBaseModel):
    target_matrix: list[list[FiniteFloat]]
    extracted_matrix: list[list[FiniteFloat]]
    base_payload: dict[str, Any]
    center_freq_mhz: FiniteFloat = Field(gt=1.0, le=1e6)
    bandwidth_mhz: FiniteFloat = Field(gt=0.1, le=5e5)
    snap_grid_mm: FiniteFloat = Field(default=0.01, ge=0.0, le=0.2)
    damping_factor: FiniteFloat = Field(default=0.85, gt=0.1, le=1.2)


class BatchS2pUnit(StrictBaseModel):
    name: str = Field(min_length=1, max_length=120)
    s2p_text: str = Field(min_length=10)


class BatchS2pOverlayRequest(StrictBaseModel):
    units: list[BatchS2pUnit] = Field(min_length=1, max_length=64)
    center_freq_mhz: FiniteFloat = Field(gt=1.0, le=1e6)
    bandwidth_mhz: FiniteFloat = Field(gt=0.1, le=5e5)
    target_rl_db: FiniteFloat = Field(default=18.0, gt=5.0, le=45.0)
    max_il_db: FiniteFloat | None = Field(default=None, gt=0.0, le=30.0)


@router.post("/api/v1/analyze/pcb-reliability", response_model=ApiEnvelope[dict])
def api_analyze_pcb_reliability(req: PcbReliabilityRequest) -> ApiEnvelope[dict]:
    """Run full Stage ⑤ PCB/SIW reliability suite (TCDk thermal drift + etch/Δεr/drill yield + breakdown power)."""
    t0 = time.perf_counter()
    try:
        from app.core.planar_synth import PLANAR_LPF_KINDS

        is_lpf = req.filter_kind in PLANAR_LPF_KINDS
        if req.matrix is not None:
            mat: np.ndarray | None = np.asarray(req.matrix, dtype=np.float64)
            cm = CouplingMatrix.from_array(mat, "custom")
            eff_order = req.order if (is_lpf and req.order is not None) else cm.order
        elif is_lpf:
            mat = None
            eff_order = req.order if req.order is not None else 5
        else:
            raise ValueError(f"Coupling matrix is required for bandpass PCB reliability analysis ({req.filter_kind}).")
        thermal = analyze_pcb_thermal_drift(
            filter_kind=req.filter_kind,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            substrate_preset=req.substrate_preset,
            er=req.er,
            tcdk_ppm_per_c=req.tcdk_ppm_per_c,
            cte_xy_ppm_per_c=req.cte_xy_ppm_per_c,
            temp_min_c=req.temp_min_c,
            temp_max_c=req.temp_max_c,
            temp_ref_c=req.temp_ref_c,
        )
        eff_qu_pcb: float | None
        if isinstance(req.unloaded_q, list) and req.unloaded_q:
            eff_qu_pcb = float(len(req.unloaded_q) / sum(1.0 / max(1.0, float(q)) for q in req.unloaded_q))
        elif isinstance(req.unloaded_q, (int, float)):
            eff_qu_pcb = float(req.unloaded_q)
        else:
            eff_qu_pcb = None
        mc_yield = analyze_pcb_process_yield(
            matrix=mat,
            filter_kind=req.filter_kind,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            order=eff_order,
            return_loss_db=req.return_loss_db,
            z0_ohm=req.z0_ohm,
            lpf_z_high_ohm=req.lpf_z_high_ohm,
            lpf_z_low_ohm=req.lpf_z_low_ohm,
            radial_angle_deg=req.radial_angle_deg,
            radial_butterfly=req.radial_butterfly,
            spiral_shape=req.spiral_shape,
            rejection_goals=(
                [g.model_dump() for g in req.rejection_goals] if req.rejection_goals else None
            ),
            substrate_preset=req.substrate_preset,
            er=req.er,
            tan_d=req.tan_d,
            height_mm=req.height_mm,
            copper_thickness_mm=req.copper_thickness_mm,
            roughness_rq_um=req.roughness_rq_um,
            etch_tol_um=req.etch_tol_um,
            er_tol=req.er_tol,
            h_tol_pct=req.h_tol_pct,
            drill_tol_um=req.drill_tol_um,
            min_gap_mm=req.min_gap_mm,
            target_rl_db=req.target_rl_db,
            unloaded_q=eff_qu_pcb,
            num_samples=req.num_samples,
            seed=req.seed,
        )
        power = analyze_pcb_power_handling(
            filter_kind=req.filter_kind,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            order=eff_order,
            substrate_preset=req.substrate_preset,
            er=req.er,
            tan_d=req.tan_d,
            height_mm=req.height_mm,
            copper_thickness_mm=req.copper_thickness_mm,
            roughness_rq_um=req.roughness_rq_um,
            min_gap_mm=req.min_gap_mm,
            z0_ohm=req.z0_ohm,
            unloaded_q=eff_qu_pcb,
            input_power_w=req.input_power_w,
            altitude_km=req.altitude_km,
        )
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data={"thermal_drift": thermal, "process_yield": mc_yield, "power_handling": power},
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/cme/extract-dispersive", response_model=ApiEnvelope[dict])
def api_cme_extract_dispersive(req: DispersiveCmeRequest) -> ApiEnvelope[dict]:
    """Run wideband linear-dispersive coupling matrix extraction M(w) = M0 + w * M_slope."""
    t0 = time.perf_counter()
    try:
        ts = parse_touchstone_s2p_string(req.s2p_text)
        t_mat = (
            CouplingMatrix.from_array(np.asarray(req.target_matrix, dtype=np.float64), "custom")
            if req.target_matrix is not None
            else None
        )
        res = extract_dispersive_coupling_matrix(
            freq_mhz=np.asarray(ts.freq_mhz, dtype=np.float64),
            s11=np.asarray(ts.s11, dtype=np.complex128),
            s21=np.asarray(ts.s21, dtype=np.complex128),
            s22=np.asarray(ts.s22, dtype=np.complex128),
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            order=req.order,
            target_topology=req.target_topology,
            target_matrix=t_mat,
            max_slope_ratio=req.max_slope_ratio,
            max_nfev=req.max_nfev,
            allow_io_dispersion=req.allow_io_dispersion,
        )
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            warnings=list(getattr(ts, "warnings", ())),
        ),
    )


@router.post("/api/v1/cme/planar-trim-guidance", response_model=ApiEnvelope[dict])
def api_cme_planar_trim_guidance(req: PlanarTrimGuidanceRequest) -> ApiEnvelope[dict]:
    """Generate screwless PCB/SIW physical Rev2 trim deltas & ready-to-export rev2_payload from CME."""
    t0 = time.perf_counter()
    try:
        res = generate_planar_revision_guidance(
            target_matrix=np.asarray(req.target_matrix, dtype=np.float64),
            extracted_matrix=np.asarray(req.extracted_matrix, dtype=np.float64),
            base_payload=req.base_payload,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            snap_grid_mm=req.snap_grid_mm,
            damping_factor=req.damping_factor,
        )
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/cme/batch-overlay", response_model=ApiEnvelope[dict])
def api_cme_batch_overlay(req: BatchS2pOverlayRequest) -> ApiEnvelope[dict]:
    """Overlay N production-unit Touchstone .s2p measurements and compute statistical envelope & batch yield."""
    t0 = time.perf_counter()
    try:
        res = analyze_batch_s2p_units(
            units=[u.model_dump() for u in req.units],
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            target_rl_db=req.target_rl_db,
            max_il_db=req.max_il_db,
        )
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )
