"""Decoupled FastAPI Router for Wave 3 P2-1 Next-Gen Filter Families:
  * POST /api/v1/dimension/waveguide-iris        (Rectangular Waveguide Inductive-Iris + 3D + HFSS script)
  * POST /api/v1/dimension/dielectric-resonator  (TE01δ Ceramic Puck-in-Cavity + 3D)
  * POST /api/v1/synthesize/bandstop             (Chebyshev N-pole Bandstop / Notch Filter)
  * POST /api/v1/em/diplexer/3d-preview          (3-Port Coaxial T-Junction Diplexer 3D Mesh / STEP / DXF)
"""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import Field

from app.core.dr_bandstop_synth import synthesize_bandstop_notch_filter, synthesize_dr_filter
from app.core.matrix import CouplingMatrix
from app.core.synth import synthesize_coupling_matrix
from app.core.waveguide_synth import synthesize_waveguide_iris_filter
from app.schemas import ApiEnvelope, Diagnostics, FiniteFloat, StrictBaseModel

from app.runtime_paths import ensure_bundle_root_on_sys_path

_PROJECT_ROOT = ensure_bundle_root_on_sys_path()

router = APIRouter(tags=["p2-families"])


class WaveguideDimensionRequest(StrictBaseModel):
    matrix: list[list[FiniteFloat]] | None = None
    order: int = Field(default=4, ge=2, le=16)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=5.0, le=45.0)
    center_freq_mhz: FiniteFloat = Field(gt=1000.0, le=3e5)
    bandwidth_mhz: FiniteFloat = Field(gt=1.0, le=1e5)
    band_name: str | None = None
    iris_thickness_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=20.0)
    material: str = "silver"
    include_3d_mesh: bool = False
    include_hfss_script: bool = False
    export_fmt: Literal["none", "step", "dxf"] = "none"


class DielectricResonatorRequest(StrictBaseModel):
    matrix: list[list[FiniteFloat]] | None = None
    order: int = Field(default=4, ge=2, le=16)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=5.0, le=45.0)
    center_freq_mhz: FiniteFloat = Field(gt=200.0, le=1e5)
    bandwidth_mhz: FiniteFloat = Field(gt=0.5, le=2e4)
    ceramic_preset: str = "zst_36"
    er: FiniteFloat | None = Field(default=None, ge=4.0, le=150.0)
    aspect_ratio_h_over_d: FiniteFloat = Field(default=0.42, ge=0.30, le=0.65)
    shield_ratio: FiniteFloat = Field(default=1.65, ge=1.35, le=2.40)
    include_3d_mesh: bool = False
    export_fmt: Literal["none", "step", "dxf"] = "none"


class BandstopSynthRequest(StrictBaseModel):
    order: int = Field(default=4, ge=2, le=16)
    center_freq_mhz: FiniteFloat = Field(gt=1.0, le=2e5)
    stopband_bw_mhz: FiniteFloat = Field(gt=0.1, le=5e4)
    passband_rl_db: FiniteFloat = Field(default=20.0, gt=6.0, le=40.0)
    unloaded_q: FiniteFloat = Field(default=1500.0, ge=20.0, le=5e5)
    num_points: int = Field(default=401, ge=101, le=2001)
    implementation_style: Literal["coax_notch", "microstrip_stub"] = "coax_notch"
    substrate_er: FiniteFloat = Field(default=3.55, ge=1.05, le=50.0)
    substrate_height_mm: FiniteFloat = Field(default=0.508, gt=0.05, le=20.0)
    housing_material: str = "silver"
    include_3d_mesh: bool = False
    export_fmt: Literal["none", "step", "dxf"] = "none"


class Diplexer3DPreviewRequest(StrictBaseModel):
    low_order: int = Field(default=4, ge=2, le=16)
    high_order: int = Field(default=4, ge=2, le=16)
    low_freq_mhz: FiniteFloat = Field(default=1840.0, ge=1.0, le=3e5)
    high_freq_mhz: FiniteFloat = Field(default=2140.0, ge=1.0, le=3e5)
    low_bw_mhz: FiniteFloat = Field(default=75.0, ge=0.1, le=1e5)
    high_bw_mhz: FiniteFloat = Field(default=75.0, ge=0.1, le=1e5)
    cavity_height_mm: FiniteFloat | None = Field(default=None, ge=1.0, le=500.0)
    export_fmt: Literal["mesh", "step", "dxf"] = "mesh"


@router.post("/api/v1/dimension/waveguide-iris", response_model=ApiEnvelope[dict])
def api_dimension_waveguide(req: WaveguideDimensionRequest) -> ApiEnvelope[dict]:
    """Synthesize rectangular waveguide inductive-iris bandpass filter + optional 3D CAD / HFSS script."""
    t0 = time.perf_counter()
    try:
        if req.matrix is not None:
            cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        else:
            cm = synthesize_coupling_matrix(
                order=req.order,
                return_loss_db=req.return_loss_db,
                transmission_zeros=[],
                topology="inline",
            ).matrix
        res = synthesize_waveguide_iris_filter(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            band_name=req.band_name,
            iris_thickness_mm=req.iris_thickness_mm,
            material=req.material,
        )
        from bridge_em.geometry_3d import (
            export_dxf_string,
            export_step_string,
            model_to_three_mesh_dict,
        )
        from bridge_em.waveguide_3d import (
            WaveguideIris3DParams,
            build_native_waveguide_hfss_script,
            build_waveguide_iris_model,
        )

        wg_params = WaveguideIris3DParams(
            order=res["order"],
            a_mm=res["a_mm"],
            b_mm=res["b_mm"],
            cavity_lengths_mm=tuple(res["cavity_lengths_mm"]),
            iris_widths_mm=tuple(res["iris_widths_mm"]),
            iris_thickness_mm=res["iris_thickness_mm"],
            wall_thickness_mm=res["wall_thickness_mm"],
            port_stub_length_mm=res["port_stub_length_mm"],
            band_name=res["band"],
            flange_style=res["flange_style"],
            housing_material=req.material,
            cross_iris=tuple((int(a), int(b), float(w)) for a, b, w in res.get("cross_iris", ())),
            negative_cross_pairs=tuple((int(a), int(b)) for a, b in res.get("negative_cross_pairs", ())),
        )
        if req.include_3d_mesh or req.export_fmt != "none":
            mdl = build_waveguide_iris_model(wg_params)
            if req.include_3d_mesh:
                res["mesh_3d"] = model_to_three_mesh_dict(mdl)
            if req.export_fmt == "step":
                res["export_content"] = export_step_string(mdl, use_cadquery=False)
            elif req.export_fmt == "dxf":
                res["export_content"] = export_dxf_string(mdl, three_view=True)
        if req.include_hfss_script:
            res["hfss_script"] = build_native_waveguide_hfss_script(
                wg_params, center_freq_mhz=req.center_freq_mhz, bandwidth_mhz=req.bandwidth_mhz
            )
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/dimension/dielectric-resonator", response_model=ApiEnvelope[dict])
def api_dimension_dielectric_resonator(req: DielectricResonatorRequest) -> ApiEnvelope[dict]:
    """Synthesize TE01δ dielectric resonator puck-in-cavity filter + optional 3D CAD / STEP / DXF."""
    t0 = time.perf_counter()
    try:
        if req.matrix is not None:
            cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        else:
            cm = synthesize_coupling_matrix(
                order=req.order,
                return_loss_db=req.return_loss_db,
                transmission_zeros=[],
                topology="inline",
            ).matrix
        res = synthesize_dr_filter(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            ceramic_preset=req.ceramic_preset,
            er=req.er,
            aspect_ratio_h_over_d=req.aspect_ratio_h_over_d,
            shield_ratio=req.shield_ratio,
        )
        if req.include_3d_mesh or req.export_fmt != "none":
            from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model
            from bridge_em.geometry_3d import (
                export_dxf_string,
                export_step_string,
                model_to_three_mesh_dict,
            )

            dr_params = DielectricResonator3DParams(
                order=res["order"],
                puck_diameter_mm=res["puck_diameter_mm"],
                puck_height_mm=res["puck_height_mm"],
                support_diameter_mm=res["support_diameter_mm"],
                support_height_mm=res["support_height_mm"],
                cavity_width_mm=res["cavity_width_mm"],
                cavity_height_mm=res["cavity_height_mm"],
                iris_widths_mm=tuple(res["iris_widths_mm"]),
                ceramic_er=res["er"],
                ceramic_tan_d=res["ceramic_tan_d"],
                ceramic_name=res["ceramic_name"],
                cross_iris=tuple((int(a), int(b), float(w)) for a, b, w in res.get("cross_iris", ())),
                negative_cross_pairs=tuple((int(a), int(b)) for a, b in res.get("negative_cross_pairs", ())),
            )
            mdl = build_dr_cavity_model(dr_params)
            if req.include_3d_mesh:
                res["mesh_3d"] = model_to_three_mesh_dict(mdl)
            if req.export_fmt == "step":
                res["export_content"] = export_step_string(mdl, use_cadquery=False)
            elif req.export_fmt == "dxf":
                res["export_content"] = export_dxf_string(mdl, three_view=True)
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/synthesize/bandstop", response_model=ApiEnvelope[dict])
def api_synthesize_bandstop(req: BandstopSynthRequest) -> ApiEnvelope[dict]:
    """Synthesize N-pole Chebyshev bandstop / notch filter + optional 3D CAD / STEP / DXF."""
    t0 = time.perf_counter()
    try:
        res = synthesize_bandstop_notch_filter(
            order=req.order,
            center_freq_mhz=req.center_freq_mhz,
            stopband_bw_mhz=req.stopband_bw_mhz,
            passband_rl_db=req.passband_rl_db,
            unloaded_q=req.unloaded_q,
            num_points=req.num_points,
        )
        res["implementation_style"] = req.implementation_style
        if req.include_3d_mesh or req.export_fmt != "none":
            from bridge_em.bandstop_3d import Bandstop3DParams, build_bandstop_model
            from bridge_em.geometry_3d import (
                export_dxf_string,
                export_step_string,
                model_to_three_mesh_dict,
            )

            bs_params = Bandstop3DParams(
                order=int(res["order"]),
                style=req.implementation_style,
                center_freq_mhz=float(res["center_freq_mhz"]),
                stopband_bw_mhz=float(res["stopband_bw_mhz"]),
                prototype_g_values=tuple(float(v) for v in res.get("prototype_g_values", ())),
                housing_material=req.housing_material,
                substrate_er=float(req.substrate_er),
                substrate_height_mm=float(req.substrate_height_mm),
            )
            mdl = build_bandstop_model(bs_params)
            res["cad_metadata"] = dict(mdl.metadata)
            if req.include_3d_mesh:
                res["mesh_3d"] = model_to_three_mesh_dict(mdl)
            if req.export_fmt == "step":
                res["export_content"] = export_step_string(mdl, use_cadquery=False)
            elif req.export_fmt == "dxf":
                res["export_content"] = export_dxf_string(mdl, three_view=True)
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=res,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )


@router.post("/api/v1/em/diplexer/3d-preview", response_model=ApiEnvelope[dict])
def api_diplexer_3d_preview(req: Diplexer3DPreviewRequest) -> ApiEnvelope[dict]:
    """Build 3-port coaxial T-junction manifold diplexer 3D CAD mesh / STEP / DXF."""
    t0 = time.perf_counter()
    try:
        if req.high_freq_mhz <= req.low_freq_mhz:
            raise ValueError("high_freq_mhz must be strictly greater than low_freq_mhz.")
        if req.low_freq_mhz + 0.5 * req.low_bw_mhz >= req.high_freq_mhz - 0.5 * req.high_bw_mhz:
            raise ValueError(
                "Low-band and high-band passbands overlap (require low_freq + 0.5*low_bw < high_freq - 0.5*high_bw)."
            )
        c0_mm = 299792.458
        lam_lo = c0_mm / float(req.low_freq_mhz)
        lam_hi = c0_mm / float(req.high_freq_mhz)
        fbw_lo = float(req.low_bw_mhz) / float(req.low_freq_mhz)
        fbw_hi = float(req.high_bw_mhz) / float(req.high_freq_mhz)
        # Physically scaled combline dimensions (scales smoothly down to mmWave without giant 6 mm floor!)
        ch = float(req.cavity_height_mm) if req.cavity_height_mm is not None else round(max(1.8, 0.21 * lam_lo), 2)
        w_lo = round(max(1.6, 0.14 * lam_lo), 2)
        w_hi = round(max(1.4, 0.14 * lam_hi), 2)
        d_lo = round(0.28 * w_lo, 2)
        d_hi = round(0.28 * w_hi, 2)
        l_lo = round(min(ch - min(1.5, 0.20 * ch), 0.175 * lam_lo), 2)
        l_hi = round(min(ch - min(1.5, 0.20 * ch), 0.175 * lam_hi), 2)
        # Scale inter-cavity iris widths monotonically with channel fractional bandwidth
        ir_lo_ratio = min(0.78, max(0.20, 0.42 * ((fbw_lo / 0.04) ** 0.35)))
        ir_hi_ratio = min(0.78, max(0.20, 0.42 * ((fbw_hi / 0.04) ** 0.35)))
        tw_auto = round(max(0.8, min(3.5, 0.14 * min(w_lo, w_hi))), 2)
        ti_auto = round(max(0.4, min(2.5, 0.10 * min(w_lo, w_hi))), 2)
        man_len = round(max(3.5, min(20.0, 0.70 * w_lo)), 2)

        from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model
        from bridge_em.geometry_3d import (
            export_dxf_string,
            export_step_string,
            model_to_three_mesh_dict,
        )

        dip_params = Diplexer3DParams(
            low_order=req.low_order,
            high_order=req.high_order,
            low_cavity_width_mm=w_lo,
            high_cavity_width_mm=w_hi,
            cavity_height_mm=ch,
            low_rod_diameter_mm=d_lo,
            high_rod_diameter_mm=d_hi,
            low_rod_lengths_mm=(l_lo,) * req.low_order,
            high_rod_lengths_mm=(l_hi,) * req.high_order,
            low_iris_widths_mm=(round(ir_lo_ratio * w_lo, 3),) * (req.low_order - 1),
            high_iris_widths_mm=(round(ir_hi_ratio * w_hi, 3),) * (req.high_order - 1),
            wall_thickness_mm=tw_auto,
            iris_thickness_mm=ti_auto,
            manifold_length_mm=man_len,
            low_freq_mhz=req.low_freq_mhz,
            high_freq_mhz=req.high_freq_mhz,
        )
        mdl = build_diplexer_manifold_model(dip_params)
        out: dict[str, object] = {
            "metadata": dict(mdl.metadata),
            "low_iris_widths_mm": list(dip_params.low_iris_widths_mm),
            "high_iris_widths_mm": list(dip_params.high_iris_widths_mm),
            "watertight": mdl.is_watertight,
            "part_count": len(mdl.parts),
        }
        if req.export_fmt == "mesh":
            out["mesh_3d"] = model_to_three_mesh_dict(mdl)
        elif req.export_fmt == "step":
            out["content"] = export_step_string(mdl, use_cadquery=False)
        else:
            out["content"] = export_dxf_string(mdl, three_view=True)
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ApiEnvelope(
        ok=True,
        data=out,
        diagnostics=Diagnostics(elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3)),
    )
