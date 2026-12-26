"""Decoupled FastAPI Router for Wave B1 & B2 Engineering Workflows:
  * POST /api/v1/synth/recommend-spec         (Stage ① Spec-to-Order & Group-Delay Equalization Wizard)
  * GET  /api/v1/em/opensource/capabilities   (Probe local openEMS / Palace / Gmsh availability)
  * POST /api/v1/em/opensource/launch         (Launch or export openEMS / Palace 3D EM local job)
  * GET  /api/v1/em/opensource/jobs/{job_id}  (Poll job status & auto-discovered .s2p output)
"""

from __future__ import annotations

import time
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import Field

from app.core.matrix import CouplingMatrix
from app.core.spec_wizard import StopbandConstraint, recommend_filter_spec
from app.schemas import ApiEnvelope, Diagnostics, FiniteFloat, StrictBaseModel
from app.services.planar_asm import PLANAR_SIW_KINDS
from app.services.planar_trim_tuner import _synthesize_canonical_planar_payload

from app.runtime_paths import ensure_bundle_root_on_sys_path

_PROJECT_ROOT = ensure_bundle_root_on_sys_path()

router = APIRouter(tags=["wave-b-tools"])


class StopbandSpecItem(StrictBaseModel):
    freq_mhz: FiniteFloat = Field(gt=0.0, le=5e5)
    freq_end_mhz: FiniteFloat | None = Field(default=None, gt=0.0, le=5e5)
    min_atten_db: FiniteFloat = Field(gt=0.0, le=140.0)


class SpecWizardRequest(StrictBaseModel):
    center_freq_mhz: FiniteFloat = Field(gt=1.0, le=3e5)
    bandwidth_mhz: FiniteFloat = Field(gt=0.1, le=1e5)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=6.0, le=40.0)
    stopband_specs: list[StopbandSpecItem] = Field(min_length=1, max_length=12)
    max_gd_variation_ns: FiniteFloat | None = Field(default=None, gt=0.0, le=1e5)
    unloaded_q: FiniteFloat | None = Field(default=None, gt=10.0, le=1e6)
    max_order: int = Field(default=10, ge=2, le=16)
    allow_transmission_zeros: bool = True


AllowedFilterKind = Literal[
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
]


class OpensourceEmLaunchRequest(StrictBaseModel):
    solver: Literal["openems", "palace"] = "openems"
    filter_kind: AllowedFilterKind = "coaxial_cavity"
    center_freq_mhz: FiniteFloat = Field(gt=1.0, le=3e5)
    bandwidth_mhz: FiniteFloat = Field(gt=0.1, le=1e5)
    geometry_payload: dict[str, Any] | None = None
    step_content: str | None = None
    timeout_s: int = Field(default=600, ge=10, le=7200)
    dry_run_export_only: bool = False


@router.post("/api/v1/synth/recommend-spec", response_model=ApiEnvelope[dict])
def api_recommend_spec(req: SpecWizardRequest) -> ApiEnvelope[dict]:
    """Recommend minimal filter order, topology, TZs, and optional GD equalization from RF specs."""
    t0 = time.perf_counter()
    try:
        constraints = [
            StopbandConstraint(
                freq_mhz=item.freq_mhz,
                min_atten_db=item.min_atten_db,
                freq_end_mhz=item.freq_end_mhz,
            )
            for item in req.stopband_specs
        ]
        res = recommend_filter_spec(
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            return_loss_db=req.return_loss_db,
            stopband_specs=constraints,
            max_gd_variation_ns=req.max_gd_variation_ns,
            unloaded_q=req.unloaded_q,
            max_order=req.max_order,
            allow_transmission_zeros=req.allow_transmission_zeros,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/opensource/capabilities", response_model=ApiEnvelope[dict])
def api_opensource_em_capabilities() -> ApiEnvelope[dict]:
    """Probe local openEMS / Palace / Gmsh solver availability."""
    from bridge_em.opensource_runner import probe_opensource_capabilities

    return ApiEnvelope(ok=True, data=probe_opensource_capabilities())


@router.post("/api/v1/em/opensource/launch", response_model=ApiEnvelope[dict])
def api_opensource_em_launch(req: OpensourceEmLaunchRequest) -> ApiEnvelope[dict]:
    """Generate openEMS/Palace simulation bundle and optionally launch local solver asynchronously."""
    t0 = time.perf_counter()
    try:
        resolved_geom = dict(req.geometry_payload) if req.geometry_payload is not None else None
        if resolved_geom is not None and req.filter_kind == "diplexer_manifold" and not resolved_geom.get("low_rod_lengths_mm"):
            lo_f = float(resolved_geom.get("low_freq_mhz") or max(100.0, req.center_freq_mhz - 0.5 * req.bandwidth_mhz))
            hi_f = float(resolved_geom.get("high_freq_mhz") or (req.center_freq_mhz + 0.5 * req.bandwidth_mhz))
            if hi_f <= lo_f:
                hi_f = lo_f + max(50.0, 0.1 * lo_f)
            lo_bw = float(resolved_geom.get("low_bw_mhz") or max(10.0, 0.03 * lo_f))
            hi_bw = float(resolved_geom.get("high_bw_mhz") or max(10.0, 0.03 * hi_f))
            n_lo = max(2, min(12, int(resolved_geom.get("low_order") or 4)))
            n_hi = max(2, min(12, int(resolved_geom.get("high_order") or 4)))
            c0_mm = 299792.458
            lam_lo = c0_mm / lo_f
            lam_hi = c0_mm / hi_f
            fbw_lo = lo_bw / lo_f
            fbw_hi = hi_bw / hi_f
            ch = round(max(1.8, 0.21 * lam_lo), 2)
            w_lo = round(max(1.6, 0.14 * lam_lo), 2)
            w_hi = round(max(1.4, 0.14 * lam_hi), 2)
            d_lo = round(0.28 * w_lo, 2)
            d_hi = round(0.28 * w_hi, 2)
            l_lo = round(min(ch - min(1.5, 0.20 * ch), 0.175 * lam_lo), 2)
            l_hi = round(min(ch - min(1.5, 0.20 * ch), 0.175 * lam_hi), 2)
            ir_lo_ratio = min(0.78, max(0.20, 0.42 * ((fbw_lo / 0.04) ** 0.35)))
            ir_hi_ratio = min(0.78, max(0.20, 0.42 * ((fbw_hi / 0.04) ** 0.35)))
            tw_auto = round(max(0.8, min(3.5, 0.14 * min(w_lo, w_hi))), 2)
            ti_auto = round(max(0.4, min(2.5, 0.10 * min(w_lo, w_hi))), 2)
            man_len = round(max(3.5, min(20.0, 0.70 * w_lo)), 2)
            resolved_geom = {
                **resolved_geom,
                "low_order": n_lo,
                "high_order": n_hi,
                "low_freq_mhz": lo_f,
                "high_freq_mhz": hi_f,
                "low_cavity_width_mm": w_lo,
                "high_cavity_width_mm": w_hi,
                "cavity_height_mm": ch,
                "low_rod_diameter_mm": d_lo,
                "high_rod_diameter_mm": d_hi,
                "low_rod_lengths_mm": [l_lo] * n_lo,
                "high_rod_lengths_mm": [l_hi] * n_hi,
                "low_iris_widths_mm": [round(ir_lo_ratio * w_lo, 3)] * (n_lo - 1),
                "high_iris_widths_mm": [round(ir_hi_ratio * w_hi, 3)] * (n_hi - 1),
                "wall_thickness_mm": tw_auto,
                "iris_thickness_mm": ti_auto,
                "manifold_length_mm": man_len,
            }
        elif (
            resolved_geom is not None
            and req.filter_kind == "waveguide_circular"
            and resolved_geom.get("matrix") is not None
        ):
            from app.schemas import Geometry3DRequest
            from app.services.geometry_resolver import resolve_geometry_payload

            params = {k: v for k, v in resolved_geom.items() if k in Geometry3DRequest.model_fields}
            params.update(
                filter_kind=req.filter_kind,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
            )
            params.setdefault("housing_material", resolved_geom.get("material", "silver"))
            resolved_geom.update(resolve_geometry_payload(Geometry3DRequest.model_validate(params)))
        elif resolved_geom is not None and req.filter_kind == "waveguide_iris" and not resolved_geom.get("cavity_lengths_mm") and resolved_geom.get("matrix") is not None:
            import numpy as np
            from app.core.waveguide_synth import synthesize_waveguide_iris_filter

            cm_wg = CouplingMatrix.from_array(np.asarray(resolved_geom["matrix"], dtype=np.float64), "custom")
            wg_res = synthesize_waveguide_iris_filter(
                cm_wg,
                center_freq_mhz=float(req.center_freq_mhz),
                bandwidth_mhz=float(req.bandwidth_mhz),
                band_name=resolved_geom.get("band_name"),
                iris_thickness_mm=(
                    float(resolved_geom["iris_thickness_mm"])
                    if resolved_geom.get("iris_thickness_mm") is not None
                    else None
                ),
            )
            resolved_geom = {
                **resolved_geom,
                "order": cm_wg.order,
                "band_name": resolved_geom.get("band_name") or wg_res["band"],
                "flange_style": wg_res["flange_style"],
                "a_mm": float(resolved_geom.get("a_mm") or wg_res["a_mm"]),
                "b_mm": float(resolved_geom.get("b_mm") or wg_res["b_mm"]),
                "iris_thickness_mm": float(
                    resolved_geom["iris_thickness_mm"]
                    if resolved_geom.get("iris_thickness_mm") is not None
                    else wg_res["iris_thickness_mm"]
                ),
                "cavity_lengths_mm": [float(v) for v in wg_res["cavity_lengths_mm"]],
                "iris_widths_mm": [float(v) for v in wg_res["iris_widths_mm"]],
                "wall_thickness_mm": float(resolved_geom.get("wall_thickness_mm") or wg_res["wall_thickness_mm"]),
                "port_stub_length_mm": float(
                    resolved_geom["port_stub_length_mm"]
                    if resolved_geom.get("port_stub_length_mm") is not None
                    else wg_res["port_stub_length_mm"]
                ),
                "layout": str(resolved_geom.get("layout") or wg_res.get("layout") or "inline"),
                "cross_iris": (
                    resolved_geom.get("cross_iris")
                    if resolved_geom.get("cross_iris") is not None
                    else wg_res.get("cross_iris")
                ),
                "negative_cross_pairs": (
                    resolved_geom.get("negative_cross_pairs")
                    if resolved_geom.get("negative_cross_pairs") is not None
                    else wg_res.get("negative_cross_pairs")
                ),
            }
        elif (
            resolved_geom is not None
            and req.filter_kind in ("coaxial_cavity", "dielectric_resonator", "bandstop_notch")
            and (
                (req.filter_kind == "coaxial_cavity" and not resolved_geom.get("rod_lengths_mm") and resolved_geom.get("matrix") is not None)
                or (req.filter_kind == "dielectric_resonator" and not resolved_geom.get("puck_diameter_mm") and resolved_geom.get("matrix") is not None)
                or (req.filter_kind == "bandstop_notch" and not resolved_geom.get("prototype_g_values"))
            )
        ):
            from app.schemas import Geometry3DRequest
            from app.services.geometry_resolver import resolve_geometry_payload

            params = {k: v for k, v in resolved_geom.items() if k in Geometry3DRequest.model_fields}
            params.update(
                filter_kind=req.filter_kind,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
            )
            params.setdefault("housing_material", resolved_geom.get("material", "silver"))
            resolved_geom.update(resolve_geometry_payload(Geometry3DRequest.model_validate(params)))
        elif (
            resolved_geom is not None
            and req.filter_kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc")
            and not resolved_geom.get("strip_lengths_mm")
        ):
            import numpy as np
            from app.core.planar_synth import synthesize_microstrip_filter

            n_lpf = max(2, min(16, int(resolved_geom.get("order") or 5)))
            cm_lpf = CouplingMatrix.from_array(np.zeros((n_lpf + 2, n_lpf + 2), dtype=np.float64), "inline")
            pl_res = synthesize_microstrip_filter(
                cm_lpf,
                filter_kind=req.filter_kind,  # type: ignore[arg-type]
                center_freq_mhz=float(req.center_freq_mhz),
                bandwidth_mhz=float(req.bandwidth_mhz),
                substrate_preset=str(resolved_geom.get("substrate_preset") or "rogers_4350b"),
                er=resolved_geom.get("substrate_er"),
                tan_d=resolved_geom.get("substrate_tan_d"),
                height_mm=resolved_geom.get("substrate_height_mm"),
                copper_thickness_mm=resolved_geom.get("copper_thickness_mm"),
                roughness_rq_um=resolved_geom.get("roughness_rq_um"),
                z0_ohm=float(resolved_geom.get("z0_ohm") or 50.0),
                shield_enabled=bool(resolved_geom.get("shield_enabled", False)),
                shield_air_height_mm=resolved_geom.get("shield_air_height_mm"),
                process_tier=str(resolved_geom.get("process_tier") or "rf_precision_pcb"),  # type: ignore[arg-type]
                feed_mode=str(resolved_geom.get("feed_mode") or "auto"),  # type: ignore[arg-type]
                min_gap_mm=resolved_geom.get("min_gap_mm"),
                lpf_z_high_ohm=float(resolved_geom.get("lpf_z_high_ohm") or 110.0),
                lpf_z_low_ohm=float(resolved_geom.get("lpf_z_low_ohm") or 20.0),
                return_loss_db=float(resolved_geom.get("return_loss_db") or 20.0),
                radial_angle_deg=float(resolved_geom.get("radial_angle_deg") or 60.0),
                radial_butterfly=bool(resolved_geom.get("radial_butterfly", True)),
                spiral_shape=str(resolved_geom.get("spiral_shape") or "t_stub"),  # type: ignore[arg-type]
                rejection_goals=(
                    resolved_geom.get("rejection_goals")
                    if isinstance(resolved_geom.get("rejection_goals"), list)
                    else None
                ),
            )
            stages = list(pl_res.stages or ())
            sub_info = pl_res.substrate if isinstance(pl_res.substrate, dict) else {}
            resolved_geom = {
                **resolved_geom,
                "order": n_lpf,
                "substrate_er": float(resolved_geom.get("substrate_er") or sub_info.get("er") or 3.66),
                "substrate_tan_d": float(
                    resolved_geom.get("substrate_tan_d")
                    if resolved_geom.get("substrate_tan_d") is not None
                    else sub_info.get("tan_d", 0.0037)
                ),
                "substrate_height_mm": float(
                    resolved_geom.get("substrate_height_mm") or sub_info.get("height_mm") or 0.508
                ),
                "copper_thickness_mm": float(
                    resolved_geom.get("copper_thickness_mm") or sub_info.get("copper_thickness_mm") or 0.0175
                ),
                "feed_width_mm": pl_res.feed_width_mm,
                "feed_length_mm": pl_res.feed_length_mm,
                "strip_widths_mm": [float(st["width_mm"]) for st in stages],
                "strip_lengths_mm": [float(st["length_mm"]) for st in stages],
                "gaps_mm": [],
                "stages": stages,
            }
        elif (
            resolved_geom is not None
            and req.filter_kind in PLANAR_SIW_KINDS
            and req.filter_kind not in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc", "waveguide_iris")
            and resolved_geom.get("matrix") is not None
            and (
                (req.filter_kind == "siw_cavity" and not resolved_geom.get("siw_cavities"))
                or (req.filter_kind != "siw_cavity" and not resolved_geom.get("strip_lengths_mm"))
            )
        ):
            import numpy as np

            cm_obj = CouplingMatrix.from_array(np.asarray(resolved_geom["matrix"], dtype=np.float64), "custom")
            resolved_geom = _synthesize_canonical_planar_payload(
                req.filter_kind,
                cm_obj,
                resolved_geom,
                float(req.center_freq_mhz),
                float(req.bandwidth_mhz),
            )
        from bridge_em.opensource_runner import launch_opensource_em_job

        data = launch_opensource_em_job(
            solver=req.solver,
            filter_kind=req.filter_kind,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            geometry_payload=resolved_geom,
            step_content=req.step_content,
            timeout_s=req.timeout_s,
            dry_run_export_only=req.dry_run_export_only,
        )
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=data,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.get("/api/v1/em/opensource/jobs/{job_id}", response_model=ApiEnvelope[dict])
def api_opensource_em_job_status(job_id: str) -> ApiEnvelope[dict]:
    """Poll status, logs, and auto-discovered .s2p output for an openEMS/Palace job."""
    try:
        from bridge_em.opensource_runner import get_opensource_em_job

        data = get_opensource_em_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(ok=True, data=data)


@router.post("/api/v1/em/opensource/jobs/{job_id}/stop", response_model=ApiEnvelope[dict])
def api_opensource_em_job_stop(job_id: str) -> ApiEnvelope[dict]:
    """Cancel a running local openEMS/Palace job and terminate its subprocess."""
    try:
        from bridge_em.opensource_runner import stop_opensource_em_job

        data = stop_opensource_em_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(ok=True, data=data)


@router.get("/api/v1/em/opensource/jobs/{job_id}/bundle.zip")
def api_opensource_em_job_bundle_zip(job_id: str) -> Response:
    """Download the generated openEMS/Palace solver workspace bundle as a ZIP archive."""
    try:
        from bridge_em.opensource_runner import build_opensource_bundle_zip

        filename, zip_bytes = build_opensource_bundle_zip(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
