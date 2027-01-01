"""Canonical 3D Geometry Payload Resolver across all RF Filter Families.

Normalizes ``Geometry3DRequest`` into a canonical plain payload dict suitable for
``bridge_em.model_factory``, ``em_bridge_client``, ``release_pack``, and HFSS Auto-ASM
without requiring services to import ``app.main``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.core.coax_loading import TopDielectricRingSpec, recommend_top_dielectric_ring_dims
from app.core.dimension_coax_solver import effective_square_cavity_bore_mm, solve_coaxial_rod_length_mm
from app.core.dimension_waveguide import synthesize_circular_waveguide_filter
from app.core.dr_bandstop_synth import (
    compute_microstrip_bandstop_stub_diagnostics,
    synthesize_bandstop_notch_filter,
    synthesize_dr_filter,
)
from app.core.matrix import CouplingMatrix
from app.core.opt import build_initial_physical_design
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.siw_synth import synthesize_siw_filter
from app.core.substrate_catalog import resolve_substrate
from app.core.synth import synthesize_coupling_matrix
from app.core.waveguide_synth import synthesize_waveguide_iris_filter
from app.schemas import Geometry3DRequest

def clamp_screw_depths_for_top_diel(
    depths_mm: list[float],
    *,
    top_diel_enabled: bool,
    post_style: str = "straight_rod",
    post_cross_section: str = "circular",
    cavity_width_mm: float,
    cavity_height_mm: float,
    rod_diameter_mm: float,
    rod_lengths_mm: list[float],
    top_diel_thickness_mm: float,
    top_diel_id_mm: float | None,
    tuning_screw_diameter_mm: float = 3.0,
    tuning_screw_diameters_mm: list[float] | None = None,
) -> list[float]:
    """Clamp initial tuning screw depths above solid/narrow-bore top ceramic rings."""
    if not top_diel_enabled or post_style != "straight_rod" or post_cross_section != "circular":
        return list(depths_mm)
    n = len(depths_mm)
    if n == 0 or len(rod_lengths_mm) != n:
        return list(depths_mm)
    cav_w = float(cavity_width_mm)
    cav_h = float(cavity_height_mm)
    rod_d = float(rod_diameter_mm)
    td_t = max(0.0, float(top_diel_thickness_mm))
    is_mmw = cav_w < 5.0 or cav_h < 5.0
    min_clr = 0.08 if is_mmw else 0.15
    min_air_gap = 0.08 if is_mmw else 0.12
    if tuning_screw_diameters_mm is not None and len(tuning_screw_diameters_mm) == n:
        screw_diams = [float(v) for v in tuning_screw_diameters_mm]
    else:
        screw_diams = [float(tuning_screw_diameter_mm)] * n
    if top_diel_id_mm is not None:
        eff_id = float(top_diel_id_mm)
    else:
        min_top_gap = min(cav_h - float(rl) for rl in rod_lengths_mm)
        _, eff_id, _ = recommend_top_dielectric_ring_dims(
            cavity_width_mm=cav_w,
            rod_diameter_mm=rod_d,
            top_gap_mm=max(min_top_gap, min_air_gap + 0.1),
            tuning_screw_diameter_mm=max(screw_diams) if screw_diams else float(tuning_screw_diameter_mm),
            tuning_screw_depth_mm=max((float(d) for d in depths_mm), default=0.0),
            cavity_height_mm=cav_h,
        )
    clamped: list[float] = []
    for i in range(n):
        d_i = max(0.0, float(depths_mm[i]))
        s_d = screw_diams[i]
        narrow_bore = (eff_id <= 0.05) or (0.5 * (eff_id - s_d) < min_clr - 1e-6)
        if narrow_bore:
            res_air_i = cav_h - float(rod_lengths_mm[i]) - td_t
            max_safe = max(0.0, res_air_i - min_clr) if res_air_i > min_clr else 0.0
            d_i = min(d_i, max_safe)
        clamped.append(round(d_i, 4))
    return clamped


_DIRECT_PASSTHROUGH_KEYS: tuple[str, ...] = (
    # Coaxial cavity parameters
    "cavity_height_mm",
    "rod_diameter_mm",
    "rod_lengths_mm",
    "iris_widths_mm",
    "iris_heights_mm",
    "iris_thicknesses_mm",
    "iris_screw_depths_mm",
    "iris_thickness_mm",
    "channel_mode",
    "post_spacings_mm",
    "end_wall_clearances_mm",
    "wall_thickness_mm",
    "cover_thickness_mm",
    "side_wall_thickness_mm",
    "port_wall_thickness_mm",
    "iris_coupling_screw_depth_mm",
    "tuning_screw_diameter_mm",
    "tuning_screw_diameters_mm",
    "iris_screw_diameter_mm",
    "iris_screw_diameters_mm",
    "tuning_screw_depths_mm",
    "tap_heights_mm",
    "port_heights_mm",
    "feedthrough_preset",
    "feedthrough_dielectric",
    "feedthrough_er",
    "feedthrough_tand",
    "feedthrough_pin_diameter_mm",
    "feedthrough_diel_diameter_mm",
    "feedthrough_sleeve_diameter_mm",
    "feedthrough_pin_protrusion_mm",
    "tap_connection_style",
    "tap_arm_width_mm",
    "tap_arm_thickness_mm",
    "tap_wall_clearance_mm",
    "cross_section",
    "cavity_corner_radius_mm",
    "post_cross_section",
    "post_style",
    "top_hat_diameter_mm",
    "top_hat_thickness_mm",
    "hollow_bore_diameter_mm",
    "hollow_bore_depth_mm",
    "top_diel_enabled",
    "top_diel_preset",
    "top_diel_er",
    "top_diel_tan_d",
    "top_diel_od_mm",
    "top_diel_id_mm",
    "top_diel_thickness_mm",
    "tap_style",
    "port_face",
    "probe_gap_mm",
    "loop_area_mm2",
    "cross_coupling_style",
    "housing_material",
    "resonator_material",
    "screw_material",
    "waveport_deembed",
    # Microstrip & planar parameters
    "strip_widths_mm",
    "strip_lengths_mm",
    "gaps_mm",
    "feed_width_mm",
    "feed_length_mm",
    "miter_cut_mm",
    "tap_offset_mm",
    "tap_offset_in_mm",
    "tap_offset_out_mm",
    "feed_mode",
    "io_coupled_gap_mm",
    "ground_via_diameter_mm",
    "open_loop_side_mm",
    "open_loop_gap_mm",
    "cross_coupling_gap_mm",
    "cross_coupling_electric",
    "cross_coupling_gaps",
    "shield_air_height_mm",
    "lpf_z_high_ohm",
    "lpf_z_low_ohm",
    "radial_angle_deg",
    "radial_butterfly",
    "spiral_shape",
    "stub_ind_z_ohm",
    "stub_cap_z_ohm",
    "stages",
    "svg_dark_mode",
    # SIW parameters
    "via_diameter_mm",
    "via_pitch_mm",
    "siw_cavities",
    "siw_iris_apertures",
    "siw_cross_slots",
    "taper_width_mm",
    "taper_length_mm",
    "cpw_gap_mm",
    "probe_diameter_mm",
    "antipad_diameter_mm",
    "probe_inset_mm",
    # Rectangular waveguide inductive-iris parameters
    "band_name",
    "a_mm",
    "b_mm",
    "cavity_lengths_mm",
    "port_stub_length_mm",
    # Circular waveguide & bandstop / notch parameters
    "radius_mm",
    "iris_diameters_mm",
    "dual_mode",
    "stopband_bw_mhz",
    "implementation_style",
    "prototype_g_values",
    # Dielectric resonator & diplexer manifold parameters
    "puck_diameter_mm",
    "puck_height_mm",
    "support_diameter_mm",
    "support_height_mm",
    "ceramic_preset",
    "ceramic_er",
    "ceramic_tan_d",
    "ceramic_name",
    "low_order",
    "high_order",
    "low_freq_mhz",
    "high_freq_mhz",
    "low_bw_mhz",
    "high_bw_mhz",
    "low_cavity_width_mm",
    "high_cavity_width_mm",
    "low_rod_diameter_mm",
    "high_rod_diameter_mm",
    "low_rod_lengths_mm",
    "high_rod_lengths_mm",
    "low_iris_widths_mm",
    "high_iris_widths_mm",
    "manifold_length_mm",
)


def _normalize_cross_iris(
    entries: list[tuple[int, int, float]],
    order: int,
    cavity_width_mm: float,
) -> list[list[float | int]]:
    norm: list[list[float | int]] = []
    for idx, (ci, cj, cw_val) in enumerate(entries):
        if not (0 <= ci < order and 0 <= cj < order) or ci == cj:
            raise ValueError(
                f"cross_iris[{idx}] must use 0-based distinct resonator indices in [0, {order - 1}], got ({ci}, {cj})."
            )
        if not (0.0 < cw_val < cavity_width_mm):
            raise ValueError(
                f"cross_iris[{idx}] width ({cw_val}) must be in (0, {cavity_width_mm})."
            )
        norm.append([int(ci), int(cj), float(cw_val)])
    return norm


def _normalize_negative_cross_pairs(
    entries: list[tuple[int, int]],
    order: int,
) -> list[list[int]]:
    norm: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for idx, (ci, cj) in enumerate(entries):
        if not (0 <= ci < order and 0 <= cj < order) or ci == cj:
            raise ValueError(
                f"negative_cross_pairs[{idx}] must use 0-based distinct resonator indices in [0, {order - 1}], got ({ci}, {cj})."
            )
        pair = (int(ci), int(cj)) if ci < cj else (int(cj), int(ci))
        if pair not in seen:
            seen.add(pair)
            norm.append([pair[0], pair[1]])
    return norm


def _normalize_cross_probe_pens(
    entries: list[tuple[int, int, float]],
    order: int,
    cavity_width_mm: float,
) -> list[list[float | int]]:
    norm: list[list[float | int]] = []
    for idx, (ci, cj, pen_val) in enumerate(entries):
        if not (0 <= ci < order and 0 <= cj < order) or ci == cj:
            raise ValueError(
                f"cross_probe_pens_mm[{idx}] must use 0-based distinct resonator indices in [0, {order - 1}], got ({ci}, {cj})."
            )
        if not (0.0 < pen_val < 0.5 * cavity_width_mm):
            raise ValueError(
                f"cross_probe_pens_mm[{idx}] penetration ({pen_val}) must be in (0, {0.5 * cavity_width_mm})."
            )
        norm.append([int(ci), int(cj), float(pen_val)])
    return norm


def resolve_geometry_payload(req: Geometry3DRequest) -> dict[str, Any]:
    """Resolve explicit 3D parameters or auto-derive them from the supplied coupling matrix."""
    sub_resolved = resolve_substrate(
        req.substrate_preset,
        er=req.substrate_er,
        tan_d=req.substrate_tan_d,
        height_mm=req.substrate_height_mm,
        copper_thickness_mm=req.copper_thickness_mm,
        roughness_rq_um=req.roughness_rq_um,
    )
    payload: dict[str, Any] = {
        "filter_kind": req.filter_kind,
        "order": req.order,
        "cavity_width_mm": req.cavity_width_mm,
        "substrate_preset": str(sub_resolved["preset_id"]),
        "substrate_er": float(sub_resolved["er"]),
        "substrate_tan_d": float(sub_resolved["tan_d"]),
        "substrate_height_mm": float(sub_resolved["height_mm"]),
        "copper_thickness_mm": float(sub_resolved["copper_thickness_mm"]),
        "roughness_rq_um": float(sub_resolved["roughness_rq_um"]),
        "z0_ohm": req.z0_ohm,
        "shield_enabled": req.shield_enabled,
        "siw_cavity_shape": req.siw_cavity_shape,
        "siw_layout": req.siw_layout,
        "siw_feed_type": req.siw_feed_type,
        "equivalent_wall_mode": req.equivalent_wall_mode,
        "fmt": req.fmt,
        "svg_dark_mode": req.svg_dark_mode,
    }
    if getattr(req, "mesh_encoding", "json") == "f32_b64":
        payload["mesh_encoding"] = "f32_b64"
    from app.core.planar_synth import PLANAR_LPF_KINDS

    if req.filter_kind == "waveguide_circular":
        cm_cwg = (
            CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
            if req.matrix is not None
            else None
        )
        cwg_res = synthesize_circular_waveguide_filter(
            cm_cwg,
            order=req.order,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            radius_mm=req.radius_mm,
            iris_thickness_mm=float(req.iris_thickness_mm) if req.iris_thickness_mm is not None else None,
            dual_mode=bool(req.dual_mode),
            material=req.housing_material,
        )
        payload["order"] = int(cwg_res["order"])
        payload["radius_mm"] = float(cwg_res["radius_mm"])
        payload["cutoff_te11_mhz"] = float(cwg_res["cutoff_te11_mhz"])
        if req.radius_mm is not None:
            payload["requested_radius_mm"] = float(req.radius_mm)
        cwg_auto_corr = bool(cwg_res.get("radius_auto_corrected", False))
        cwg_warnings = [str(w) for w in (cwg_res.get("warnings") or []) if str(w).strip()]
        payload["radius_auto_corrected"] = cwg_auto_corr
        payload["warnings"] = cwg_warnings
        if cwg_res.get("radius_correction_warning"):
            payload["radius_correction_warning"] = str(cwg_res["radius_correction_warning"])
        payload["metadata"] = {
            "requested_radius_mm": float(req.radius_mm) if req.radius_mm is not None else None,
            "effective_radius_mm": float(cwg_res["radius_mm"]),
            "radius_auto_corrected": cwg_auto_corr,
            "cutoff_te11_mhz": float(cwg_res["cutoff_te11_mhz"]),
            "warnings": list(cwg_warnings),
        }
        payload["cavity_lengths_mm"] = (
            [float(v) for v in req.cavity_lengths_mm]
            if req.cavity_lengths_mm
            else [float(v) for v in cwg_res["cavity_lengths_mm"]]
        )
        payload["iris_diameters_mm"] = (
            [float(v) for v in req.iris_diameters_mm]
            if req.iris_diameters_mm
            else [float(v) for v in cwg_res["iris_diameters_mm"]]
        )
        payload["iris_thickness_mm"] = float(
            req.iris_thickness_mm if req.iris_thickness_mm is not None else cwg_res["iris_thickness_mm"]
        )
        payload["wall_thickness_mm"] = float(
            req.wall_thickness_mm if "wall_thickness_mm" in req.model_fields_set else cwg_res["wall_thickness_mm"]
        )
        payload["port_stub_length_mm"] = float(
            req.port_stub_length_mm
            if req.port_stub_length_mm is not None
            else cwg_res["port_stub_length_mm"]
        )
        payload["dual_mode"] = bool(req.dual_mode)
        payload["housing_material"] = req.housing_material
        return payload

    if req.filter_kind == "bandstop_notch":
        sb_bw = float(req.stopband_bw_mhz if req.stopband_bw_mhz is not None else req.bandwidth_mhz)
        bs_res = synthesize_bandstop_notch_filter(
            order=req.order,
            center_freq_mhz=req.center_freq_mhz,
            stopband_bw_mhz=sb_bw,
            passband_rl_db=req.return_loss_db,
            z0_ohm=req.z0_ohm,
        )
        g_vals_eff = (
            [float(v) for v in req.prototype_g_values]
            if req.prototype_g_values
            else [float(v) for v in bs_res["prototype_g_values"]]
        )
        stub_diag = (
            compute_microstrip_bandstop_stub_diagnostics(
                center_freq_mhz=req.center_freq_mhz,
                stopband_bw_mhz=sb_bw,
                prototype_g_values=g_vals_eff,
                z0_ohm=req.z0_ohm,
            )
            if req.prototype_g_values
            else bs_res
        )
        payload["order"] = int(bs_res["order"])
        payload["style"] = req.implementation_style
        payload["implementation_style"] = req.implementation_style
        payload["center_freq_mhz"] = float(req.center_freq_mhz)
        payload["stopband_bw_mhz"] = sb_bw
        payload["prototype_g_values"] = g_vals_eff
        payload["housing_material"] = req.housing_material
        payload["target_stub_impedances_ohm"] = list(stub_diag["target_stub_impedances_ohm"])
        payload["clamped_stub_impedances_ohm"] = list(stub_diag["clamped_stub_impedances_ohm"])
        payload["microstrip_stub_saturated"] = bool(stub_diag["microstrip_stub_saturated"])
        payload["impedance_saturated"] = bool(stub_diag["impedance_saturated"])
        payload["saturated_stub_indices"] = list(stub_diag["saturated_stub_indices"])
        payload["min_realizable_direct_stub_bw_mhz"] = float(stub_diag["min_realizable_direct_stub_bw_mhz"])
        payload["warnings"] = (
            list(stub_diag["warnings"]) if req.implementation_style == "microstrip_stub" else []
        )
        return payload

    if req.filter_kind == "dielectric_resonator":
        if req.matrix is not None:
            cm_dr = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        else:
            cm_dr = synthesize_coupling_matrix(
                order=req.order,
                return_loss_db=req.return_loss_db,
                topology="inline",
            ).matrix
        dr_res = synthesize_dr_filter(
            cm_dr,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            ceramic_preset=req.ceramic_preset,
            er=req.ceramic_er,
            aspect_ratio_h_over_d=req.aspect_ratio_h_over_d,
            shield_ratio=req.shield_ratio,
        )
        payload["order"] = int(dr_res["order"])
        payload["puck_diameter_mm"] = float(
            req.puck_diameter_mm if req.puck_diameter_mm is not None else dr_res["puck_diameter_mm"]
        )
        payload["puck_height_mm"] = float(
            req.puck_height_mm if req.puck_height_mm is not None else dr_res["puck_height_mm"]
        )
        payload["support_diameter_mm"] = float(
            req.support_diameter_mm if req.support_diameter_mm is not None else dr_res["support_diameter_mm"]
        )
        payload["support_height_mm"] = float(
            req.support_height_mm if req.support_height_mm is not None else dr_res["support_height_mm"]
        )
        payload["cavity_width_mm"] = float(
            req.cavity_width_mm if "cavity_width_mm" in req.model_fields_set else dr_res["cavity_width_mm"]
        )
        payload["cavity_height_mm"] = float(
            req.cavity_height_mm if req.cavity_height_mm is not None else dr_res["cavity_height_mm"]
        )
        payload["iris_widths_mm"] = (
            [float(v) for v in req.iris_widths_mm]
            if req.iris_widths_mm
            else [float(v) for v in dr_res["iris_widths_mm"]]
        )
        payload["iris_thickness_mm"] = float(req.iris_thickness_mm if req.iris_thickness_mm is not None else 2.0)
        payload["wall_thickness_mm"] = float(req.wall_thickness_mm)
        payload["ceramic_preset"] = str(dr_res["ceramic_preset"])
        payload["ceramic_er"] = float(req.ceramic_er if req.ceramic_er is not None else dr_res["er"])
        payload["ceramic_tan_d"] = float(
            req.ceramic_tan_d if req.ceramic_tan_d is not None else dr_res["ceramic_tan_d"]
        )
        payload["ceramic_name"] = str(req.ceramic_name or dr_res["ceramic_name"])
        payload["housing_material"] = req.housing_material
        payload["screw_material"] = req.screw_material
        if req.cross_iris:
            payload["cross_iris"] = [[int(a), int(b), float(w)] for a, b, w in req.cross_iris]
        elif dr_res.get("cross_iris"):
            payload["cross_iris"] = [[int(a), int(b), float(w)] for a, b, w in dr_res["cross_iris"]]
        if req.negative_cross_pairs:
            payload["negative_cross_pairs"] = [[int(a), int(b)] for a, b in req.negative_cross_pairs]
        elif dr_res.get("negative_cross_pairs"):
            payload["negative_cross_pairs"] = [[int(a), int(b)] for a, b in dr_res["negative_cross_pairs"]]
        return payload

    if req.filter_kind == "diplexer_manifold":
        lo_f = float(
            req.low_freq_mhz if req.low_freq_mhz is not None else max(100.0, req.center_freq_mhz - 0.5 * req.bandwidth_mhz)
        )
        hi_f = float(
            req.high_freq_mhz if req.high_freq_mhz is not None else (req.center_freq_mhz + 0.5 * req.bandwidth_mhz)
        )
        if hi_f <= lo_f:
            hi_f = lo_f + max(50.0, 0.1 * lo_f)
        lo_bw = float(req.low_bw_mhz if req.low_bw_mhz is not None else max(10.0, 0.03 * lo_f))
        hi_bw = float(req.high_bw_mhz if req.high_bw_mhz is not None else max(10.0, 0.03 * hi_f))
        n_lo = max(2, min(12, int(req.low_order if req.low_order is not None else req.order)))
        n_hi = max(2, min(12, int(req.high_order if req.high_order is not None else req.order)))
        c0_mm = 299792.458
        lam_lo = c0_mm / lo_f
        lam_hi = c0_mm / hi_f
        fbw_lo = lo_bw / lo_f
        fbw_hi = hi_bw / hi_f
        ch_auto = round(max(1.8, 0.21 * lam_lo), 2)
        w_lo_auto = round(max(1.6, 0.14 * lam_lo), 2)
        w_hi_auto = round(max(1.4, 0.14 * lam_hi), 2)
        d_lo_auto = round(0.28 * w_lo_auto, 2)
        d_hi_auto = round(0.28 * w_hi_auto, 2)
        l_lo_auto = round(min(ch_auto - min(1.5, 0.20 * ch_auto), 0.175 * lam_lo), 2)
        l_hi_auto = round(min(ch_auto - min(1.5, 0.20 * ch_auto), 0.175 * lam_hi), 2)
        ir_lo_ratio = min(0.78, max(0.20, 0.42 * ((fbw_lo / 0.04) ** 0.35)))
        ir_hi_ratio = min(0.78, max(0.20, 0.42 * ((fbw_hi / 0.04) ** 0.35)))
        tw_auto = round(max(0.8, min(3.5, 0.14 * min(w_lo_auto, w_hi_auto))), 2)
        ti_auto = round(max(0.4, min(2.5, 0.10 * min(w_lo_auto, w_hi_auto))), 2)
        man_auto = round(max(3.5, min(20.0, 0.70 * w_lo_auto)), 2)

        w_lo = float(req.low_cavity_width_mm if req.low_cavity_width_mm is not None else w_lo_auto)
        w_hi = float(req.high_cavity_width_mm if req.high_cavity_width_mm is not None else w_hi_auto)
        payload["order"] = n_lo + n_hi
        payload["low_order"] = n_lo
        payload["high_order"] = n_hi
        payload["low_freq_mhz"] = lo_f
        payload["high_freq_mhz"] = hi_f
        payload["low_bw_mhz"] = lo_bw
        payload["high_bw_mhz"] = hi_bw
        payload["low_cavity_width_mm"] = w_lo
        payload["high_cavity_width_mm"] = w_hi
        payload["cavity_height_mm"] = float(req.cavity_height_mm if req.cavity_height_mm is not None else ch_auto)
        payload["low_rod_diameter_mm"] = float(req.low_rod_diameter_mm if req.low_rod_diameter_mm is not None else d_lo_auto)
        payload["high_rod_diameter_mm"] = float(req.high_rod_diameter_mm if req.high_rod_diameter_mm is not None else d_hi_auto)
        payload["low_rod_lengths_mm"] = (
            [float(v) for v in req.low_rod_lengths_mm] if req.low_rod_lengths_mm else [l_lo_auto] * n_lo
        )
        payload["high_rod_lengths_mm"] = (
            [float(v) for v in req.high_rod_lengths_mm] if req.high_rod_lengths_mm else [l_hi_auto] * n_hi
        )
        payload["low_iris_widths_mm"] = (
            [float(v) for v in req.low_iris_widths_mm]
            if req.low_iris_widths_mm
            else [round(ir_lo_ratio * w_lo, 3)] * (n_lo - 1)
        )
        payload["high_iris_widths_mm"] = (
            [float(v) for v in req.high_iris_widths_mm]
            if req.high_iris_widths_mm
            else [round(ir_hi_ratio * w_hi, 3)] * (n_hi - 1)
        )
        payload["wall_thickness_mm"] = float(
            req.wall_thickness_mm if "wall_thickness_mm" in req.model_fields_set else tw_auto
        )
        payload["iris_thickness_mm"] = float(
            req.iris_thickness_mm if req.iris_thickness_mm is not None else ti_auto
        )
        payload["manifold_length_mm"] = float(
            req.manifold_length_mm if req.manifold_length_mm is not None else man_auto
        )
        payload["housing_material"] = req.housing_material
        return payload

    if req.matrix is not None or req.filter_kind in PLANAR_LPF_KINDS:
        if req.filter_kind in PLANAR_LPF_KINDS:
            # Planar LPFs depend strictly on prototype order, never on a stale BPF coupling matrix
            n_lpf = max(2, min(16, int(req.order)))
            cm = CouplingMatrix.from_array(np.zeros((n_lpf + 2, n_lpf + 2), dtype=np.float64), "inline")
        else:
            cm = CouplingMatrix.from_array(np.asarray(req.matrix, dtype=np.float64), "custom")
        payload["order"] = cm.order
        if req.filter_kind == "waveguide_iris":
            wg_res = synthesize_waveguide_iris_filter(
                cm,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                band_name=req.band_name,
                material=req.housing_material,
                iris_thickness_mm=float(req.iris_thickness_mm) if req.iris_thickness_mm is not None else None,
            )
            payload["band_name"] = req.band_name or wg_res["band"]
            payload["flange_style"] = wg_res["flange_style"]
            payload["a_mm"] = float(req.a_mm if req.a_mm is not None else wg_res["a_mm"])
            payload["b_mm"] = float(req.b_mm if req.b_mm is not None else wg_res["b_mm"])
            payload["iris_thickness_mm"] = float(
                req.iris_thickness_mm if req.iris_thickness_mm is not None else wg_res["iris_thickness_mm"]
            )
            payload["cavity_lengths_mm"] = (
                [float(v) for v in req.cavity_lengths_mm]
                if req.cavity_lengths_mm
                else [float(v) for v in wg_res["cavity_lengths_mm"]]
            )
            payload["iris_widths_mm"] = (
                [float(v) for v in req.iris_widths_mm]
                if req.iris_widths_mm
                else [float(v) for v in wg_res["iris_widths_mm"]]
            )
            payload["wall_thickness_mm"] = float(
                req.wall_thickness_mm if "wall_thickness_mm" in req.model_fields_set else wg_res["wall_thickness_mm"]
            )
            payload["port_stub_length_mm"] = float(
                req.port_stub_length_mm
                if req.port_stub_length_mm is not None
                else wg_res["port_stub_length_mm"]
            )
            payload["layout"] = str(wg_res.get("layout", "inline"))
            if req.cross_iris:
                payload["cross_iris"] = [[int(a), int(b), float(w)] for a, b, w in req.cross_iris]
            elif wg_res.get("cross_iris"):
                payload["cross_iris"] = [[int(a), int(b), float(w)] for a, b, w in wg_res["cross_iris"]]
            if req.negative_cross_pairs:
                payload["negative_cross_pairs"] = [[int(a), int(b)] for a, b in req.negative_cross_pairs]
            elif wg_res.get("negative_cross_pairs"):
                payload["negative_cross_pairs"] = [[int(a), int(b)] for a, b in wg_res["negative_cross_pairs"]]
            payload["housing_material"] = req.housing_material
            return payload

        if req.filter_kind == "siw_cavity":
            siw_res = synthesize_siw_filter(
                cm,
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
                min_gap_mm=req.min_gap_mm,
            )
            payload["siw_layout"] = siw_res.layout
            payload["via_diameter_mm"] = req.via_diameter_mm or siw_res.via_diameter_mm
            payload["via_pitch_mm"] = req.via_pitch_mm or siw_res.via_pitch_mm
            payload["siw_cavities"] = req.siw_cavities or [
                [c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_res.cavities
            ]
            payload["siw_iris_apertures"] = req.siw_iris_apertures or [
                [a.i, a.j, a.aperture_width_mm] for a in siw_res.apertures if a.aperture_width_mm > 0.0
            ]
            slots_auto: list[list[float]] = []
            for a in siw_res.apertures:
                if a.kind == "cross_slot" and a.slot_length_mm > 0.0 and a.slot_width_mm > 0.0:
                    c1, c2 = siw_res.cavities[a.i - 1], siw_res.cavities[a.j - 1]
                    if req.siw_cavity_shape == "rectangular":
                        # Match bridge_em/siw_3d.py:_rect_shared_wall_geometry so staggered CT/Cul-de-Sac slots sit cleanly on the shared wall
                        x1a, x1b = c1.center_x_mm - 0.5 * c1.length_siw_mm, c1.center_x_mm + 0.5 * c1.length_siw_mm
                        y1a, y1b = c1.center_y_mm - 0.5 * c1.width_siw_mm, c1.center_y_mm + 0.5 * c1.width_siw_mm
                        x2a, x2b = c2.center_x_mm - 0.5 * c2.length_siw_mm, c2.center_x_mm + 0.5 * c2.length_siw_mm
                        y2a, y2b = c2.center_y_mm - 0.5 * c2.width_siw_mm, c2.center_y_mm + 0.5 * c2.width_siw_mm
                        ov_x0, ov_x1 = max(x1a, x2a), min(x1b, x2b)
                        ov_y0, ov_y1 = max(y1a, y2a), min(y1b, y2b)
                        if (ov_x1 - ov_x0) >= (ov_y1 - ov_y0):
                            mx = 0.5 * (ov_x0 + ov_x1)
                            my = 0.5 * (y1b + y2a) if c1.center_y_mm < c2.center_y_mm else 0.5 * (y1a + y2b)
                            ang = 90.0
                        else:
                            mx = 0.5 * (x1b + x2a) if c1.center_x_mm < c2.center_x_mm else 0.5 * (x1a + x2b)
                            my = 0.5 * (ov_y0 + ov_y1)
                            ang = 0.0
                    else:
                        mx = 0.5 * (c1.center_x_mm + c2.center_x_mm)
                        my = 0.5 * (c1.center_y_mm + c2.center_y_mm)
                        ang = math.degrees(math.atan2(c2.center_y_mm - c1.center_y_mm, c2.center_x_mm - c1.center_x_mm))
                    slots_auto.append(
                        [
                            mx,
                            my,
                            a.slot_length_mm,
                            a.slot_width_mm,
                            ang,
                        ]
                    )
            payload["siw_cross_slots"] = req.siw_cross_slots if req.siw_cross_slots is not None else slots_auto
            if siw_res.feed.feed_width_mm > 0.0 or req.feed_width_mm is not None:
                payload["feed_width_mm"] = (
                    req.feed_width_mm if req.feed_width_mm is not None else siw_res.feed.feed_width_mm
                )
            if siw_res.feed.feed_length_mm > 0.0 or req.feed_length_mm is not None:
                payload["feed_length_mm"] = (
                    req.feed_length_mm if req.feed_length_mm is not None else siw_res.feed.feed_length_mm
                )
            if siw_res.feed.taper_width_mm > 0.0 or req.taper_width_mm is not None:
                payload["taper_width_mm"] = (
                    req.taper_width_mm if req.taper_width_mm is not None else siw_res.feed.taper_width_mm
                )
            if siw_res.feed.taper_length_mm > 0.0 or req.taper_length_mm is not None:
                payload["taper_length_mm"] = (
                    req.taper_length_mm if req.taper_length_mm is not None else siw_res.feed.taper_length_mm
                )
            if siw_res.feed.cpw_gap_mm > 0.0 or req.cpw_gap_mm is not None:
                payload["cpw_gap_mm"] = req.cpw_gap_mm if req.cpw_gap_mm is not None else siw_res.feed.cpw_gap_mm
            if siw_res.feed.probe_diameter_mm > 0.0 or req.probe_diameter_mm is not None:
                payload["probe_diameter_mm"] = (
                    req.probe_diameter_mm if req.probe_diameter_mm is not None else siw_res.feed.probe_diameter_mm
                )
            if siw_res.feed.antipad_diameter_mm > 0.0 or req.antipad_diameter_mm is not None:
                payload["antipad_diameter_mm"] = (
                    req.antipad_diameter_mm
                    if req.antipad_diameter_mm is not None
                    else siw_res.feed.antipad_diameter_mm
                )
            if siw_res.feed.probe_inset_mm > 0.0 or req.probe_inset_mm is not None:
                payload["probe_inset_mm"] = (
                    req.probe_inset_mm if req.probe_inset_mm is not None else siw_res.feed.probe_inset_mm
                )
            return payload

        if req.filter_kind != "coaxial_cavity":
            pl_res = synthesize_microstrip_filter(
                cm,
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
            )
            stages = list(pl_res.stages or ())
            if (
                req.filter_kind
                in (
                    "microstrip_coupled_line",
                    "microstrip_stepped_lpf",
                    "microstrip_radial_stub",
                    "microstrip_spiral_lc",
                )
                and stages
            ):
                auto_w = [float(st["width_mm"]) for st in stages]
                auto_l = [float(st["length_mm"]) for st in stages]
                auto_g = (
                    [float(st.get("gap_mm", 0.25)) for st in stages]
                    if req.filter_kind == "microstrip_coupled_line"
                    else []
                )
            else:
                auto_w = [float(pl_res.resonator_width_mm)] * len(pl_res.resonator_lengths_mm)
                auto_l = [float(v) for v in pl_res.resonator_lengths_mm]
                auto_g = [float(g) for g in pl_res.coupling_gaps_mm]
            if req.stages is not None:
                payload["stages"] = req.stages
            elif stages:
                payload["stages"] = stages
            payload["radial_angle_deg"] = req.radial_angle_deg
            payload["radial_butterfly"] = req.radial_butterfly
            payload["spiral_shape"] = req.spiral_shape
            payload["feed_mode"] = pl_res.feed_mode
            if pl_res.feed_mode == "coupled" and (
                req.io_coupled_gap_mm is not None or pl_res.io_coupled_gap_in_mm is not None
            ):
                payload["io_coupled_gap_mm"] = (
                    req.io_coupled_gap_mm if req.io_coupled_gap_mm is not None else pl_res.io_coupled_gap_in_mm
                )
            elif pl_res.feed_mode != "coupled":
                payload.pop("io_coupled_gap_mm", None)
            payload["feed_width_mm"] = req.feed_width_mm or pl_res.feed_width_mm
            payload["feed_length_mm"] = req.feed_length_mm or pl_res.feed_length_mm
            payload["strip_widths_mm"] = req.strip_widths_mm or auto_w
            payload["strip_lengths_mm"] = req.strip_lengths_mm or auto_l
            payload["gaps_mm"] = req.gaps_mm if req.gaps_mm is not None else auto_g
            payload["miter_cut_mm"] = req.miter_cut_mm if req.miter_cut_mm is not None else pl_res.miter_cut_mm
            if req.tap_offset_mm is not None or pl_res.tap_offset_mm is not None:
                payload["tap_offset_mm"] = (
                    req.tap_offset_mm if req.tap_offset_mm is not None else pl_res.tap_offset_mm
                )
            if req.tap_offset_in_mm is not None or pl_res.tap_offset_in_mm is not None:
                payload["tap_offset_in_mm"] = (
                    req.tap_offset_in_mm if req.tap_offset_in_mm is not None else pl_res.tap_offset_in_mm
                )
            if req.tap_offset_out_mm is not None or pl_res.tap_offset_out_mm is not None:
                payload["tap_offset_out_mm"] = (
                    req.tap_offset_out_mm if req.tap_offset_out_mm is not None else pl_res.tap_offset_out_mm
                )
            if req.ground_via_diameter_mm is not None or pl_res.ground_via_diameter_mm is not None:
                payload["ground_via_diameter_mm"] = (
                    req.ground_via_diameter_mm
                    if req.ground_via_diameter_mm is not None
                    else pl_res.ground_via_diameter_mm
                )
            if req.open_loop_side_mm is not None or pl_res.open_loop_side_mm is not None:
                payload["open_loop_side_mm"] = (
                    req.open_loop_side_mm if req.open_loop_side_mm is not None else pl_res.open_loop_side_mm
                )
            if req.open_loop_gap_mm is not None or pl_res.open_loop_gap_mm is not None:
                payload["open_loop_gap_mm"] = (
                    req.open_loop_gap_mm if req.open_loop_gap_mm is not None else pl_res.open_loop_gap_mm
                )
            if req.cross_coupling_gaps is not None:
                payload["cross_coupling_gaps"] = [
                    [int(ci), int(cj), float(g), bool(el)] for ci, cj, g, el in req.cross_coupling_gaps
                ]
                if req.cross_coupling_gaps:
                    payload["cross_coupling_gap_mm"] = float(req.cross_coupling_gaps[0][2])
                    payload["cross_coupling_electric"] = bool(req.cross_coupling_gaps[0][3])
            elif req.cross_coupling_gap_mm is not None:
                payload["cross_coupling_gap_mm"] = req.cross_coupling_gap_mm
                payload["cross_coupling_electric"] = req.cross_coupling_electric
            elif pl_res.cross_coupling_pairs:
                cp0 = pl_res.cross_coupling_pairs[0]
                payload["cross_coupling_gap_mm"] = float(cp0.get("gap_mm", 0.40))
                cmode0 = str(cp0.get("coupling_mode", cp0.get("coupling_type", "electric"))).lower()
                payload["cross_coupling_electric"] = "magnetic" not in cmode0
                payload["cross_coupling_gaps"] = [
                    [
                        int(cp["i"]),
                        int(cp["j"]),
                        float(cp.get("gap_mm", 0.40)),
                        "magnetic"
                        not in str(cp.get("coupling_mode", cp.get("coupling_type", "electric"))).lower(),
                    ]
                    for cp in pl_res.cross_coupling_pairs
                ]
            if req.shield_air_height_mm is not None:
                payload["shield_air_height_mm"] = req.shield_air_height_mm
            elif pl_res.shield_enclosure_mm:
                payload["shield_air_height_mm"] = float(pl_res.shield_enclosure_mm["air_height_mm"])
            return payload

        base_kind = "coaxial_cavity"
        eff_ch_mode = (
            req.channel_mode
            if req.channel_mode is not None
            else (
                "open_channel"
                if (
                    req.post_spacings_mm is not None
                    or (
                        req.cross_coupling_style == "interdigital_inline"
                        and req.iris_thickness_mm is not None
                        and float(req.iris_thickness_mm) <= 1e-6
                    )
                )
                else "iris_septum"
            )
        )
        top_diel_spec = (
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
        init = build_initial_physical_design(
            cm,
            center_freq_mhz=req.center_freq_mhz,
            bandwidth_mhz=req.bandwidth_mhz,
            filter_kind=base_kind,
            cavity_width_mm=req.cavity_width_mm,
            substrate_er=float(sub_resolved["er"]),
            substrate_height_mm=float(sub_resolved["height_mm"]),
            cavity_height_mm=req.cavity_height_mm,
            rod_diameter_mm=req.rod_diameter_mm,
            rod_lengths_mm=tuple(req.rod_lengths_mm) if req.rod_lengths_mm is not None else None,
            iris_widths_mm=tuple(req.iris_widths_mm) if req.iris_widths_mm is not None else None,
            tap_heights_mm=tuple(req.tap_heights_mm) if req.tap_heights_mm is not None else None,
            channel_mode=eff_ch_mode,
            post_spacings_mm=tuple(req.post_spacings_mm) if req.post_spacings_mm is not None else None,
            cross_section=req.cross_section,
            cavity_corner_radius_mm=float(req.cavity_corner_radius_mm),
            post_cross_section=req.post_cross_section,
            post_style=req.post_style,
            top_hat_diameter_mm=req.top_hat_diameter_mm,
            top_hat_thickness_mm=float(req.top_hat_thickness_mm),
            hollow_bore_diameter_mm=req.hollow_bore_diameter_mm,
            hollow_bore_depth_mm=req.hollow_bore_depth_mm,
            housing_material=req.housing_material,
            resonator_material=req.resonator_material,
            end_wall_clearances_mm=(
                (float(req.end_wall_clearances_mm[0]), float(req.end_wall_clearances_mm[1]))
                if req.end_wall_clearances_mm is not None and len(req.end_wall_clearances_mm) == 2
                else None
            ),
            top_diel=top_diel_spec,
            tuning_screw_diameter_mm=(
                float(req.tuning_screw_diameter_mm) if req.tuning_screw_diameter_mm is not None else 3.0
            ),
            tuning_screw_diameters_mm=(
                tuple(float(v) for v in req.tuning_screw_diameters_mm)
                if req.tuning_screw_diameters_mm is not None
                else None
            ),
            tuning_screw_depths_mm=(
                tuple(float(v) for v in req.tuning_screw_depths_mm)
                if req.tuning_screw_depths_mm is not None
                else None
            ),
        )
        if req.filter_kind == "coaxial_cavity":
            payload["cavity_height_mm"] = req.cavity_height_mm or init.cavity_height_mm
            payload["rod_diameter_mm"] = req.rod_diameter_mm or init.rod_diameter_mm
            payload["rod_lengths_mm"] = req.rod_lengths_mm or list(init.resonator_lengths_mm)
            if eff_ch_mode == "open_channel":
                payload["channel_mode"] = "open_channel"
                payload["post_spacings_mm"] = req.post_spacings_mm or list(init.coupling_dims_mm)
                payload["iris_thickness_mm"] = 0.0
                if req.end_wall_clearances_mm is not None:
                    payload["end_wall_clearances_mm"] = list(req.end_wall_clearances_mm)
            else:
                payload["iris_widths_mm"] = req.iris_widths_mm or list(init.coupling_dims_mm)
            if req.iris_heights_mm is not None:
                payload["iris_heights_mm"] = list(req.iris_heights_mm)
            if req.iris_thicknesses_mm is not None:
                payload["iris_thicknesses_mm"] = list(req.iris_thicknesses_mm)
            if req.iris_screw_depths_mm is not None:
                payload["iris_screw_depths_mm"] = list(req.iris_screw_depths_mm)
            payload["tap_heights_mm"] = list(req.tap_heights_mm or init.port_dims_mm)
            if req.port_heights_mm is not None:
                payload["port_heights_mm"] = list(req.port_heights_mm)
            if req.tuning_screw_diameter_mm is not None:
                payload["tuning_screw_diameter_mm"] = req.tuning_screw_diameter_mm
            if req.tuning_screw_diameters_mm is not None:
                payload["tuning_screw_diameters_mm"] = list(req.tuning_screw_diameters_mm)
            if req.iris_screw_diameter_mm is not None:
                payload["iris_screw_diameter_mm"] = req.iris_screw_diameter_mm
            if req.iris_screw_diameters_mm is not None:
                payload["iris_screw_diameters_mm"] = list(req.iris_screw_diameters_mm)
            if req.iris_thickness_mm is not None:
                payload["iris_thickness_mm"] = req.iris_thickness_mm
            if req.channel_mode is not None:
                payload["channel_mode"] = req.channel_mode
            if req.post_spacings_mm is not None:
                payload["post_spacings_mm"] = req.post_spacings_mm
            if req.end_wall_clearances_mm is not None:
                payload["end_wall_clearances_mm"] = list(req.end_wall_clearances_mm)
            payload["wall_thickness_mm"] = req.wall_thickness_mm
            if req.cover_thickness_mm is not None:
                payload["cover_thickness_mm"] = req.cover_thickness_mm
            if req.side_wall_thickness_mm is not None:
                payload["side_wall_thickness_mm"] = req.side_wall_thickness_mm
            if req.port_wall_thickness_mm is not None:
                payload["port_wall_thickness_mm"] = req.port_wall_thickness_mm
            payload["iris_coupling_screw_depth_mm"] = req.iris_coupling_screw_depth_mm
            payload["feedthrough_preset"] = req.feedthrough_preset
            payload["feedthrough_dielectric"] = req.feedthrough_dielectric
            payload["feedthrough_er"] = req.feedthrough_er
            payload["feedthrough_tand"] = req.feedthrough_tand
            payload["feedthrough_pin_diameter_mm"] = req.feedthrough_pin_diameter_mm
            payload["feedthrough_diel_diameter_mm"] = req.feedthrough_diel_diameter_mm
            payload["feedthrough_sleeve_diameter_mm"] = req.feedthrough_sleeve_diameter_mm
            payload["feedthrough_pin_protrusion_mm"] = req.feedthrough_pin_protrusion_mm
            payload["tap_connection_style"] = req.tap_connection_style
            payload["tap_arm_width_mm"] = req.tap_arm_width_mm
            payload["tap_arm_thickness_mm"] = req.tap_arm_thickness_mm
            payload["tap_wall_clearance_mm"] = req.tap_wall_clearance_mm
            payload["cross_section"] = req.cross_section
            payload["cavity_corner_radius_mm"] = req.cavity_corner_radius_mm
            payload["post_cross_section"] = req.post_cross_section
            payload["post_style"] = req.post_style
            if req.top_hat_diameter_mm is not None:
                payload["top_hat_diameter_mm"] = req.top_hat_diameter_mm
            payload["top_hat_thickness_mm"] = req.top_hat_thickness_mm
            if req.hollow_bore_diameter_mm is not None:
                payload["hollow_bore_diameter_mm"] = req.hollow_bore_diameter_mm
            if req.hollow_bore_depth_mm is not None:
                payload["hollow_bore_depth_mm"] = req.hollow_bore_depth_mm
            payload["top_diel_enabled"] = req.top_diel_enabled
            payload["top_diel_preset"] = req.top_diel_preset
            payload["top_diel_er"] = req.top_diel_er
            payload["top_diel_tan_d"] = req.top_diel_tan_d
            if req.top_diel_od_mm is not None:
                payload["top_diel_od_mm"] = req.top_diel_od_mm
            if req.top_diel_id_mm is not None:
                payload["top_diel_id_mm"] = req.top_diel_id_mm
            payload["top_diel_thickness_mm"] = req.top_diel_thickness_mm
            payload["tap_style"] = req.tap_style
            payload["port_face"] = req.port_face
            payload["probe_gap_mm"] = req.probe_gap_mm
            payload["loop_area_mm2"] = req.loop_area_mm2
            payload["cross_coupling_style"] = req.cross_coupling_style
            payload["housing_material"] = req.housing_material
            if req.resonator_material is not None:
                payload["resonator_material"] = req.resonator_material
            payload["screw_material"] = req.screw_material
            payload["waveport_deembed"] = req.waveport_deembed
            if req.cross_iris is not None:
                norm_cross = _normalize_cross_iris(req.cross_iris, cm.order, payload["cavity_width_mm"])
                if norm_cross:
                    payload["cross_iris"] = norm_cross
            elif init.cross_pairs:
                # Convert 1-based opt.py resonator pairs to unambiguous 0-based geometry_3d indices
                payload["cross_iris"] = [
                    [int(ci) - 1, int(cj) - 1, float(cw_val)]
                    for (ci, cj), cw_val in zip(init.cross_pairs, init.cross_dims_mm, strict=True)
                ]
            if req.negative_cross_pairs is not None:
                norm_neg = _normalize_negative_cross_pairs(req.negative_cross_pairs, cm.order)
                if norm_neg:
                    payload["negative_cross_pairs"] = norm_neg
            else:
                mat_neg = [
                    [int(ci) - 1, int(cj) - 1]
                    for ci in range(1, cm.order + 1)
                    for cj in range(ci + 1, cm.order + 1)
                    if float(cm.matrix[ci, cj]) < -1e-6
                ]
                if mat_neg:
                    payload["negative_cross_pairs"] = mat_neg
            if req.cross_probe_pens_mm is not None:
                norm_pens = _normalize_cross_probe_pens(
                    req.cross_probe_pens_mm, cm.order, payload["cavity_width_mm"]
                )
                if norm_pens:
                    payload["cross_probe_pens_mm"] = norm_pens
            if req.tuning_screw_depths_mm is not None:
                payload["tuning_screw_depths_mm"] = [float(v) for v in req.tuning_screw_depths_mm]
            else:
                min_sc = 0.0 if payload["cavity_height_mm"] < 4.0 else 0.5
                max_screw = [
                    max(min_sc, min(2.5, 0.35 * (payload["cavity_height_mm"] - rl)))
                    for rl in payload["rod_lengths_mm"]
                ]
                payload["tuning_screw_depths_mm"] = clamp_screw_depths_for_top_diel(
                    max_screw,
                    top_diel_enabled=bool(payload.get("top_diel_enabled", False)),
                    post_style=str(payload.get("post_style", "straight_rod")),
                    post_cross_section=str(payload.get("post_cross_section", "circular")),
                    cavity_width_mm=float(payload["cavity_width_mm"]),
                    cavity_height_mm=float(payload["cavity_height_mm"]),
                    rod_diameter_mm=float(payload["rod_diameter_mm"]),
                    rod_lengths_mm=[float(v) for v in payload["rod_lengths_mm"]],
                    top_diel_thickness_mm=float(payload.get("top_diel_thickness_mm", 1.5)),
                    top_diel_id_mm=payload.get("top_diel_id_mm"),
                    tuning_screw_diameter_mm=float(payload.get("tuning_screw_diameter_mm", 3.0)),
                    tuning_screw_diameters_mm=payload.get("tuning_screw_diameters_mm"),
                )
                # Re-invert rod_lengths_mm against the final cavity_height_mm, outer cross-section,
                # rod_diameter_mm, and actual synthesized tuning_screw_depths_mm for exact resonance self-consistency.
                if req.rod_lengths_mm is None and any(float(sd) > 1e-6 for sd in payload["tuning_screw_depths_mm"]):
                    eff_outer_res = effective_square_cavity_bore_mm(
                        float(payload["cavity_width_mm"]),
                        req.cross_section,
                        float(req.cavity_corner_radius_mm),
                    )
                    eff_post_xs_res = "square" if req.post_style == "t_shaped_sir" else req.post_cross_section
                    td_eff_res = (
                        top_diel_spec
                        if (
                            top_diel_spec is not None
                            and req.post_style == "straight_rod"
                            and eff_post_xs_res == "circular"
                        )
                        else None
                    )
                    fbw_res = float(req.bandwidth_mhz) / max(1.0, float(req.center_freq_mhz))
                    s_diams_res = (
                        [float(v) for v in payload["tuning_screw_diameters_mm"]]
                        if payload.get("tuning_screw_diameters_mm") and len(payload["tuning_screw_diameters_mm"]) == cm.order
                        else [float(payload.get("tuning_screw_diameter_mm", 3.0))] * cm.order
                    )
                    hat_t_res = float(req.top_hat_thickness_mm) if float(req.top_hat_thickness_mm) > 0.0 else 3.0
                    recalibrated_rods: list[float] = []
                    recal_cache: dict[tuple[float, float, float], float] = {}
                    try:
                        for idx_r in range(cm.order):
                            f_t_r = max(
                                50.0,
                                float(req.center_freq_mhz) * (1.0 - 0.5 * fbw_res * float(cm.matrix[idx_r + 1, idx_r + 1])),
                            )
                            sd_r = float(payload["tuning_screw_depths_mm"][idx_r])
                            s_diam_r = s_diams_res[idx_r]
                            r_key = (round(f_t_r, 6), round(s_diam_r, 6), round(sd_r, 6))
                            if r_key not in recal_cache:
                                recal_cache[r_key] = solve_coaxial_rod_length_mm(
                                    f_t_r,
                                    outer_diameter_mm=eff_outer_res,
                                    inner_diameter_mm=float(payload["rod_diameter_mm"]),
                                    cavity_height_mm=float(payload["cavity_height_mm"]),
                                    post_cross_section=eff_post_xs_res,
                                    post_style=req.post_style,
                                    top_hat_diameter_mm=req.top_hat_diameter_mm,
                                    top_hat_thickness_mm=hat_t_res,
                                    hollow_bore_diameter_mm=(
                                        req.hollow_bore_diameter_mm if req.post_style == "hollow_post" else None
                                    ),
                                    hollow_bore_depth_mm=(
                                        req.hollow_bore_depth_mm if req.post_style == "hollow_post" else None
                                    ),
                                    tuning_screw_diameter_mm=s_diam_r,
                                    tuning_screw_depth_mm=sd_r,
                                    top_diel=td_eff_res,
                                    cavity_width_mm=float(payload["cavity_width_mm"]),
                                )
                            recalibrated_rods.append(float(recal_cache[r_key]))
                        payload["rod_lengths_mm"] = recalibrated_rods
                    except ValueError:
                        pass
        else:
            payload["feed_width_mm"] = req.feed_width_mm or init.strip_width_mm
            payload["strip_widths_mm"] = req.strip_widths_mm or [init.strip_width_mm] * cm.order
            payload["strip_lengths_mm"] = req.strip_lengths_mm or list(init.resonator_lengths_mm)
            payload["gaps_mm"] = req.gaps_mm or list(init.coupling_dims_mm)
    else:
        for key in _DIRECT_PASSTHROUGH_KEYS:
            val = getattr(req, key)
            if val is not None or key in ("feedthrough_diel_diameter_mm", "feedthrough_sleeve_diameter_mm"):
                payload[key] = list(val) if isinstance(val, tuple) else val
        if req.cross_iris is not None:
            norm_cross_no_mat = _normalize_cross_iris(req.cross_iris, req.order, payload["cavity_width_mm"])
            if norm_cross_no_mat:
                payload["cross_iris"] = norm_cross_no_mat
        if req.negative_cross_pairs is not None:
            norm_neg_no_mat = _normalize_negative_cross_pairs(req.negative_cross_pairs, req.order)
            if norm_neg_no_mat:
                payload["negative_cross_pairs"] = norm_neg_no_mat
        if req.cross_probe_pens_mm is not None:
            norm_pens_no_mat = _normalize_cross_probe_pens(
                req.cross_probe_pens_mm, req.order, payload["cavity_width_mm"]
            )
            if norm_pens_no_mat:
                payload["cross_probe_pens_mm"] = norm_pens_no_mat
    return payload


_resolve_geometry_payload = resolve_geometry_payload
