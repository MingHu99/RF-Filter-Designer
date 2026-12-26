"""Stage ④ Screwless Planar / SIW Revision Trim Guidance & Multi-Unit Batch S2P Overlay (P1-3b).

Lives in ``app.services`` (never ``app.core``) so ``app.core`` stays 100% zero-IO pure math.

Provides two production-engineering capabilities absent from coaxial-only CAT tuning:
  1. ``generate_planar_revision_guidance``: Translates CME extracted coupling-matrix errors
     (``delta_m = M_extracted - M_target``) into physical Rev2 PCB/SIW trim deltas
     (``Δcav_dim``, ``Δiris_w``, ``Δcross_slot_l``, ``Δres_len``, ``Δgap``, ``Δtap_offset`` in
     mm & um, snapped to manufacturing grid) AND builds a ready-to-export ``rev2_payload`` for
     one-click Gerber/DXF regeneration.
  2. ``analyze_batch_s2p_units``: Parses N production-unit Touchstone ``.s2p`` measurements,
     filters DC (f <= 0) points, validates non-empty overlapping passband spans, and computes
     per-unit Pass/Fail, passband RL/IL statistical envelope (min/median/max curves),
     center-frequency distribution (mean ± std), and batch yield.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.core.asm_math import solve_trust_region_lm_step
from app.core.matrix import CouplingMatrix
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.response import bandpass_to_lowpass_omega
from app.core.siw_synth import synthesize_siw_filter
from app.core.substrate_catalog import resolve_substrate
from app.core.waveguide_synth import synthesize_waveguide_iris_filter
from app.services.planar_asm import (
    PLANAR_SIW_KINDS,
    apply_planar_asm_vector,
    build_initial_jacobian,
    build_planar_asm_var_plan,
    extract_coarse_target_vector,
)
from app.services.touchstone import parse_touchstone_s2p_string


def _synthesize_canonical_planar_payload(
    kind: str,
    cm_tgt: CouplingMatrix,
    cfg_payload: dict[str, Any],
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> dict[str, Any]:
    """Build a 100% lossless canonical planar/SIW geometry payload directly from synthesis config."""
    if kind == "waveguide_iris":
        wg_res = synthesize_waveguide_iris_filter(
            cm_tgt,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            band_name=cfg_payload.get("band_name"),
            iris_thickness_mm=cfg_payload.get("iris_thickness_mm"),
            material=str(cfg_payload.get("housing_material") or cfg_payload.get("material") or "silver"),
        )
        wg_payload: dict[str, Any] = {
            "filter_kind": "waveguide_iris",
            "order": cm_tgt.order,
            "band_name": str(wg_res["band"]),
            "a_mm": float(wg_res["a_mm"]),
            "b_mm": float(wg_res["b_mm"]),
            "cavity_lengths_mm": [float(v) for v in wg_res["cavity_lengths_mm"]],
            "iris_widths_mm": [float(v) for v in wg_res["iris_widths_mm"]],
            "iris_thickness_mm": float(wg_res["iris_thickness_mm"]),
            "wall_thickness_mm": float(cfg_payload.get("wall_thickness_mm") or wg_res["wall_thickness_mm"]),
            "port_stub_length_mm": float(cfg_payload.get("port_stub_length_mm") or wg_res["port_stub_length_mm"]),
            "housing_material": str(cfg_payload.get("housing_material") or cfg_payload.get("material") or "silver"),
        }
        if wg_res.get("cross_iris"):
            wg_payload["cross_iris"] = [
                [int(ci), int(cj), float(cw)] for ci, cj, cw in wg_res["cross_iris"]
            ]
        if wg_res.get("negative_cross_pairs"):
            wg_payload["negative_cross_pairs"] = [
                [int(ci), int(cj)] for ci, cj in wg_res["negative_cross_pairs"]
            ]
        return wg_payload

    sub = resolve_substrate(
        str(cfg_payload.get("substrate_preset") or "rogers_5880"),
        er=cfg_payload.get("substrate_er"),
        tan_d=cfg_payload.get("substrate_tan_d"),
        height_mm=cfg_payload.get("substrate_height_mm"),
        copper_thickness_mm=cfg_payload.get("copper_thickness_mm"),
        roughness_rq_um=cfg_payload.get("roughness_rq_um"),
    )
    payload: dict[str, Any] = {
        "filter_kind": kind,
        "order": cm_tgt.order,
        "substrate_preset": sub["preset_id"],
        "substrate_er": float(sub["er"]),
        "substrate_tan_d": float(sub["tan_d"]),
        "substrate_height_mm": float(sub["height_mm"]),
        "copper_thickness_mm": float(sub["copper_thickness_mm"]),
        "roughness_rq_um": float(sub["roughness_rq_um"]),
        "z0_ohm": float(cfg_payload.get("z0_ohm") or 50.0),
        "shield_enabled": bool(cfg_payload.get("shield_enabled", True)),
    }
    if cfg_payload.get("shield_air_height_mm") is not None:
        payload["shield_air_height_mm"] = float(cfg_payload["shield_air_height_mm"])

    if kind == "siw_cavity":
        siw_res = synthesize_siw_filter(
            cm_tgt,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            cavity_shape=str(cfg_payload.get("siw_cavity_shape") or "rectangular"),  # type: ignore[arg-type]
            substrate_preset=sub["preset_id"],
            er=float(sub["er"]),
            tan_d=float(sub["tan_d"]),
            height_mm=float(sub["height_mm"]),
            copper_thickness_mm=float(sub["copper_thickness_mm"]),
            roughness_rq_um=float(sub["roughness_rq_um"]),
            z0_ohm=float(payload["z0_ohm"]),
            via_diameter_mm=cfg_payload.get("via_diameter_mm"),
            via_pitch_mm=cfg_payload.get("via_pitch_mm"),
            feed_type=str(cfg_payload.get("siw_feed_type") or "microstrip_taper"),  # type: ignore[arg-type]
            process_tier=str(cfg_payload.get("process_tier") or "rf_precision_pcb"),  # type: ignore[arg-type]
            min_gap_mm=cfg_payload.get("min_gap_mm"),
        )
        payload["siw_cavity_shape"] = siw_res.cavity_shape
        payload["siw_layout"] = siw_res.layout
        payload["siw_feed_type"] = siw_res.feed.feed_type
        payload["via_diameter_mm"] = float(cfg_payload.get("via_diameter_mm") or siw_res.via_diameter_mm)
        payload["via_pitch_mm"] = float(cfg_payload.get("via_pitch_mm") or siw_res.via_pitch_mm)
        payload["siw_cavities"] = [
            [c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_res.cavities
        ]
        payload["siw_iris_apertures"] = [
            [a.i, a.j, a.aperture_width_mm] for a in siw_res.apertures if a.aperture_width_mm > 0.0
        ]
        slots_auto: list[list[float]] = []
        for a in siw_res.apertures:
            if a.kind == "cross_slot" and a.slot_length_mm > 0.0 and a.slot_width_mm > 0.0:
                c1, c2 = siw_res.cavities[a.i - 1], siw_res.cavities[a.j - 1]
                ang = math.degrees(math.atan2(c2.center_y_mm - c1.center_y_mm, c2.center_x_mm - c1.center_x_mm))
                slots_auto.append(
                    [0.5 * (c1.center_x_mm + c2.center_x_mm), 0.5 * (c1.center_y_mm + c2.center_y_mm), a.slot_length_mm, a.slot_width_mm, ang]
                )
        payload["siw_cross_slots"] = slots_auto
        if siw_res.feed.feed_width_mm > 0.0:
            payload["feed_width_mm"] = siw_res.feed.feed_width_mm
        if siw_res.feed.feed_length_mm > 0.0:
            payload["feed_length_mm"] = siw_res.feed.feed_length_mm
        if siw_res.feed.taper_width_mm > 0.0:
            payload["taper_width_mm"] = siw_res.feed.taper_width_mm
        if siw_res.feed.taper_length_mm > 0.0:
            payload["taper_length_mm"] = siw_res.feed.taper_length_mm
        if siw_res.feed.cpw_gap_mm > 0.0:
            payload["cpw_gap_mm"] = siw_res.feed.cpw_gap_mm
        if siw_res.feed.probe_diameter_mm > 0.0:
            payload["probe_diameter_mm"] = siw_res.feed.probe_diameter_mm
        if siw_res.feed.antipad_diameter_mm > 0.0:
            payload["antipad_diameter_mm"] = siw_res.feed.antipad_diameter_mm
        if siw_res.feed.probe_inset_mm > 0.0:
            payload["probe_inset_mm"] = siw_res.feed.probe_inset_mm
        return payload

    pl_res = synthesize_microstrip_filter(
        cm_tgt,
        filter_kind=kind,  # type: ignore[arg-type]
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        substrate_preset=sub["preset_id"],
        er=float(sub["er"]),
        tan_d=float(sub["tan_d"]),
        height_mm=float(sub["height_mm"]),
        copper_thickness_mm=float(sub["copper_thickness_mm"]),
        roughness_rq_um=float(sub["roughness_rq_um"]),
        z0_ohm=float(payload["z0_ohm"]),
        shield_enabled=bool(payload["shield_enabled"]),
        shield_air_height_mm=payload.get("shield_air_height_mm"),
        process_tier=str(cfg_payload.get("process_tier") or "rf_precision_pcb"),  # type: ignore[arg-type]
        feed_mode=str(cfg_payload.get("feed_mode") or "auto"),  # type: ignore[arg-type]
        min_gap_mm=cfg_payload.get("min_gap_mm"),
        lpf_z_high_ohm=float(cfg_payload.get("lpf_z_high_ohm") or 105.0),
        lpf_z_low_ohm=float(cfg_payload.get("lpf_z_low_ohm") or 22.0),
        radial_angle_deg=float(cfg_payload.get("radial_angle_deg") or 60.0),
        radial_butterfly=bool(cfg_payload.get("radial_butterfly", True)),
        spiral_shape=str(cfg_payload.get("spiral_shape") or "t_stub"),  # type: ignore[arg-type]
        stub_ind_z_ohm=float(cfg_payload.get("stub_ind_z_ohm") or 75.0),
        stub_cap_z_ohm=float(cfg_payload.get("stub_cap_z_ohm") or 28.0),
    )
    stages = list(pl_res.stages or ())
    if kind in ("microstrip_coupled_line", "microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc") and stages:
        auto_w = [float(st["width_mm"]) for st in stages]
        auto_l = [float(st["length_mm"]) for st in stages]
        auto_g = [float(st.get("gap_mm", 0.25)) for st in stages] if kind == "microstrip_coupled_line" else []
    else:
        auto_w = [float(pl_res.resonator_width_mm)] * len(pl_res.resonator_lengths_mm)
        auto_l = [float(v) for v in pl_res.resonator_lengths_mm]
        auto_g = [float(g) for g in pl_res.coupling_gaps_mm]
    if stages:
        payload["stages"] = stages
    payload["feed_mode"] = pl_res.feed_mode
    if pl_res.io_coupled_gap_in_mm is not None:
        payload["io_coupled_gap_mm"] = pl_res.io_coupled_gap_in_mm
    payload["feed_width_mm"] = pl_res.feed_width_mm
    payload["feed_length_mm"] = pl_res.feed_length_mm
    payload["strip_widths_mm"] = auto_w
    payload["strip_lengths_mm"] = auto_l
    payload["gaps_mm"] = auto_g
    payload["miter_cut_mm"] = pl_res.miter_cut_mm
    if pl_res.tap_offset_mm is not None:
        payload["tap_offset_mm"] = pl_res.tap_offset_mm
    if pl_res.tap_offset_in_mm is not None:
        payload["tap_offset_in_mm"] = pl_res.tap_offset_in_mm
    if pl_res.tap_offset_out_mm is not None:
        payload["tap_offset_out_mm"] = pl_res.tap_offset_out_mm
    if pl_res.ground_via_diameter_mm is not None:
        payload["ground_via_diameter_mm"] = pl_res.ground_via_diameter_mm
    if pl_res.open_loop_side_mm is not None:
        payload["open_loop_side_mm"] = pl_res.open_loop_side_mm
    if pl_res.open_loop_gap_mm is not None:
        payload["open_loop_gap_mm"] = pl_res.open_loop_gap_mm
    if pl_res.cross_coupling_pairs:
        cp0 = pl_res.cross_coupling_pairs[0]
        payload["cross_coupling_gap_mm"] = float(cp0.get("gap_mm", 0.40))
        cmode = str(cp0.get("coupling_mode", cp0.get("coupling_type", "electric"))).lower()
        payload["cross_coupling_electric"] = "magnetic" not in cmode
    if payload.get("shield_air_height_mm") is None and pl_res.shield_enclosure_mm:
        payload["shield_air_height_mm"] = float(pl_res.shield_enclosure_mm["air_height_mm"])
    return payload


def _validate_base_payload(kind: str, order: int, base_payload: dict[str, Any]) -> None:
    """Validate structural integrity of planar/SIW geometry base_payload before indexing."""
    if not isinstance(base_payload, dict):
        raise ValueError("base_payload must be a JSON object.")
    if kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc"):
        raise ValueError(
            f"微带低通拓扑 ({kind}) 属于非谐振低通结构，不适用带通耦合矩阵 CME 改版修寸；请使用 Stage ③ 宽带 ASM 自动优化。"
        )
    if kind == "waveguide_iris":
        cavs_wg = base_payload.get("cavity_lengths_mm")
        irises_wg = base_payload.get("iris_widths_mm")
        if not isinstance(cavs_wg, list) or len(cavs_wg) < order:
            raise ValueError(f"cavity_lengths_mm must contain at least {order} numeric cavity lengths.")
        if not isinstance(irises_wg, list) or len(irises_wg) < order + 1:
            raise ValueError(f"iris_widths_mm must contain at least {order + 1} numeric iris widths.")
        return
    if kind == "siw_cavity":
        cavs = base_payload.get("siw_cavities")
        if not isinstance(cavs, list) or len(cavs) < order:
            raise ValueError(f"siw_cavities must contain at least {order} [cx, cy, w, l] rows.")
        for idx, row in enumerate(cavs):
            if not isinstance(row, (list, tuple)) or len(row) < 4:
                raise ValueError(f"siw_cavities[{idx}] must have 4 numeric entries [cx, cy, w, l].")
    else:
        lens = base_payload.get("strip_lengths_mm")
        min_len = (
            max(1, order - 1)
            if (kind == "microstrip_coupled_line" and str(base_payload.get("feed_mode") or "").lower() == "tapped")
            else order
        )
        if not isinstance(lens, list) or len(lens) < min_len:
            raise ValueError(f"strip_lengths_mm must contain at least {min_len} numeric lengths.")


def generate_planar_revision_guidance(
    *,
    target_matrix: np.ndarray,
    extracted_matrix: np.ndarray,
    base_payload: dict[str, Any],
    center_freq_mhz: float,
    bandwidth_mhz: float,
    snap_grid_mm: float = 0.01,
    damping_factor: float = 0.85,
) -> dict[str, Any]:
    """Translate CME ΔM = M_extracted - M_target into Rev2 PCB/SIW physical trim deltas & payload."""
    kind = str(base_payload.get("filter_kind", "")).strip().lower()
    if kind not in PLANAR_SIW_KINDS:
        raise ValueError(f"Planar trim guidance requires a planar/SIW filter_kind, got '{kind}'.")

    m_tgt_arr = np.asarray(target_matrix, dtype=np.float64)
    m_ext_arr = np.asarray(extracted_matrix, dtype=np.float64)
    cm_tgt = CouplingMatrix.from_array(m_tgt_arr, "custom")
    cm_ext = CouplingMatrix.from_array(m_ext_arr, "custom")
    if cm_tgt.order != cm_ext.order or cm_tgt.order < 2:
        raise ValueError(
            f"target_matrix (order={cm_tgt.order}) and extracted_matrix (order={cm_ext.order}) "
            "must be matching coupling matrices of order >= 2."
        )
    if kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc"):
        raise ValueError(
            f"微带低通拓扑 ({kind}) 属于非谐振低通结构，不适用带通耦合矩阵 CME 改版修寸；请使用 Stage ③ 宽带 ASM 自动优化。"
        )
    # If caller supplies high-level config without explicit geometry arrays, synthesize canonical lossless payload
    needs_auto = (
        (kind == "siw_cavity" and "siw_cavities" not in base_payload)
        or (
            kind == "waveguide_iris"
            and ("cavity_lengths_mm" not in base_payload or "iris_widths_mm" not in base_payload)
        )
        or (kind not in ("siw_cavity", "waveguide_iris") and "strip_lengths_mm" not in base_payload)
    )
    resolved_payload = (
        _synthesize_canonical_planar_payload(kind, cm_tgt, base_payload, center_freq_mhz, bandwidth_mhz)
        if needs_auto
        else dict(base_payload)
    )
    _validate_base_payload(kind, cm_tgt.order, resolved_payload)

    var_specs = build_planar_asm_var_plan(resolved_payload, cm_tgt.matrix, symmetric=False)
    if not var_specs:
        raise ValueError("No tunable planar/SIW/waveguide geometric variables found in base_payload.")

    t_tgt = extract_coarse_target_vector(cm_tgt.matrix, var_specs, ref_mat=cm_tgt.matrix)
    t_ext = extract_coarse_target_vector(cm_ext.matrix, var_specs, ref_mat=cm_tgt.matrix)
    delta_t = t_ext - t_tgt  # Measured error = extracted - target; correction solves J * dx = -delta_t

    fbw = max(0.005, float(bandwidth_mhz) / max(1.0, float(center_freq_mhz)))
    jac = build_initial_jacobian(var_specs, t_tgt, fbw=fbw, filter_kind=kind)
    damp = max(0.1, min(1.2, float(damping_factor)))

    x0 = np.array([v.init_val for v in var_specs], dtype=np.float64)
    lo_arr = np.array([v.lo for v in var_specs], dtype=np.float64)
    hi_arr = np.array([v.hi for v in var_specs], dtype=np.float64)
    max_step_arr = np.array(
        [max(0.02, 0.25 * max(abs(v.init_val), 0.5)) for v in var_specs],
        dtype=np.float64,
    )
    # Full coupled Tikhonov-damped linear solve pre-compensates iris/gap frequency loading!
    dx_coupled = damp * solve_trust_region_lm_step(
        jac,
        delta_t,
        max_step_arr,
        lam=0.06,
        trust_radius=1.0,
    )
    dx_raw = np.zeros_like(x0)
    for k, spec in enumerate(var_specs):
        if not spec.cm_pairs:
            continue
        lo_step = max(-float(max_step_arr[k]), spec.lo - spec.init_val)
        hi_step = min(+float(max_step_arr[k]), spec.hi - spec.init_val)
        step = max(lo_step, min(hi_step, float(dx_coupled[k])))
        if snap_grid_mm > 0.0:
            step = round(step / float(snap_grid_mm)) * float(snap_grid_mm)
        dx_raw[k] = step

    x_rev2 = np.clip(x0 + dx_raw, lo_arr, hi_arr)
    rev2_payload, _ = apply_planar_asm_vector(resolved_payload, var_specs, x_rev2)

    actions: list[dict[str, Any]] = []
    rev2_vars: dict[str, float] = {}
    for k, spec in enumerate(var_specs):
        dv = float(x_rev2[k] - x0[k])
        rev2_vars[spec.name] = round(float(x_rev2[k]), 4)
        direction = "增大/加长" if dv > 1e-4 else ("减小/缩短" if dv < -1e-4 else "保持不变")
        if kind == "waveguide_iris" and spec.kind == "cav_dim":
            zh_desc = f"波导腔长 {spec.name} {'加长(降频)' if dv > 0 else '缩短(升频)'} {abs(dv)*1000:.0f} µm"
        elif kind == "waveguide_iris" and spec.kind in ("iris_w", "io_iris_w", "cross_iris_w"):
            zh_desc = f"波导膜片窗口 {spec.name} {'加宽(增耦)' if dv > 0 else '收窄(减耦)'} {abs(dv)*1000:.0f} µm"
        elif spec.kind == "cav_dim":
            zh_desc = f"SIW 腔体 {spec.name} 尺寸{'加大' if dv > 0 else '缩小'} {abs(dv)*1000:.0f} µm (调谐 f0)"
        elif spec.kind == "iris_w":
            zh_desc = f"SIW 耦合窗 {spec.name} 窗口{'加宽' if dv > 0 else '收窄'} {abs(dv)*1000:.0f} µm (调耦合)"
        elif spec.kind == "cross_slot":
            zh_desc = f"SIW 跨耦合缝隙 {spec.name} 长度{'加长' if dv > 0 else '缩短'} {abs(dv)*1000:.0f} µm (调传输零点)"
        elif spec.kind == "res_len":
            zh_desc = f"微带谐振线 {spec.name} 长度{'加长' if dv > 0 else '缩短'} {abs(dv)*1000:.0f} µm (调谐 f0)"
        elif spec.kind in ("gap", "cross_gap"):
            zh_desc = f"耦合缝隙 {spec.name} 间距{'加宽(减弱耦合)' if dv > 0 else '收窄(增强耦合)'} {abs(dv)*1000:.0f} µm"
        elif spec.kind == "probe_inset":
            zh_desc = (
                f"同轴探针内缩量 {spec.name} "
                f"{'内移靠近腔心(增强Qe)' if dv > 0 else '外移靠近过孔壁(减弱Qe)'} {abs(dv)*1000:.0f} µm"
            )
        else:
            zh_desc = f"馈电抽头/过渡 {spec.name} {'加大' if dv > 0 else '减小'} {abs(dv)*1000:.0f} µm (调外部 Qe)"

        actions.append(
            {
                "variable": spec.name,
                "kind": spec.kind,
                "baseline_mm": round(float(x0[k]), 4),
                "rev2_mm": round(float(x_rev2[k]), 4),
                "delta_mm": round(dv, 4),
                "delta_um": round(dv * 1000.0, 1),
                "delta_m": round(float(delta_t[k]), 5),
                "direction": direction,
                "action_zh": zh_desc if abs(dv) >= 0.005 else f"{spec.name} 偏差可忽略，维持原尺寸",
                "significant": abs(dv) >= 0.005,
            }
        )

    actions.sort(key=lambda a: abs(float(a["delta_m"])), reverse=True)
    return {
        "filter_kind": kind,
        "snap_grid_mm": float(snap_grid_mm),
        "significant_change_count": sum(1 for a in actions if a["significant"]),
        "actions": actions,
        "rev2_vars_mm": rev2_vars,
        "rev2_payload": rev2_payload,
    }


def analyze_batch_s2p_units(
    *,
    units: list[dict[str, str]],
    center_freq_mhz: float,
    bandwidth_mhz: float,
    target_rl_db: float = 18.0,
    max_il_db: float | None = None,
) -> dict[str, Any]:
    """Parse and statistically overlay N production-unit Touchstone .s2p files."""
    if not units:
        raise ValueError("units must be a non-empty list of {name, s2p_text} objects.")

    parsed_units: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, u in enumerate(units, start=1):
        uname = str(u.get("name") or f"Unit_{idx:02d}")
        s2p_txt = str(u.get("s2p_text") or "")
        ts = parse_touchstone_s2p_string(s2p_txt, filename=f"{uname}.s2p")
        f_raw = np.asarray(ts.freq_mhz, dtype=np.float64)
        s11_raw = np.asarray(ts.s11, dtype=np.complex128)
        s21_raw = np.asarray(ts.s21, dtype=np.complex128)
        # Filter out DC / non-positive frequency bins cleanly before bandpass mapping
        pos_mask = np.isfinite(f_raw) & (f_raw > 0.0)
        if int(np.sum(pos_mask)) < 2:
            raise ValueError(f"Unit '{uname}' has fewer than 2 positive frequency points.")
        f_mhz = f_raw[pos_mask]
        s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_raw[pos_mask]), 1e-12))
        s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_raw[pos_mask]), 1e-12))
        parsed_units.append((uname, f_mhz, s11_db, s21_db))

    # Build strict common overlapping frequency grid across all units (reject disjoint spans!)
    f_min = max(float(u[1][0]) for u in parsed_units)
    f_max = min(float(u[1][-1]) for u in parsed_units)
    if f_max <= f_min:
        raise ValueError(
            f"Uploaded S2P files have disjoint frequency ranges (overlap [{f_min:.2f}, {f_max:.2f}] MHz is empty)."
        )
    base_freq = parsed_units[0][1]
    overlap_mask = (base_freq >= f_min - 1e-9) & (base_freq <= f_max + 1e-9)
    if int(np.sum(overlap_mask)) < 2:
        ref_freq = np.linspace(f_min, f_max, 51, dtype=np.float64)
    else:
        ref_freq = base_freq[overlap_mask]

    # Exact geometric bandpass passband mask: |Omega(f)| <= 1.0 (handles wideband FBW accurately)
    omega_ref = bandpass_to_lowpass_omega(ref_freq, center_freq_mhz, bandwidth_mhz)
    pb_mask = np.abs(omega_ref) <= 1.0
    if not np.any(pb_mask):
        raise ValueError(
            f"Common S2P sweep [{ref_freq[0]:.2f}, {ref_freq[-1]:.2f}] MHz does not cover the "
            f"passband around f0={center_freq_mhz:.2f} MHz, BW={bandwidth_mhz:.2f} MHz."
        )

    s11_stack = np.empty((len(parsed_units), ref_freq.size), dtype=np.float64)
    s21_stack = np.empty((len(parsed_units), ref_freq.size), dtype=np.float64)

    unit_rows: list[dict[str, Any]] = []
    f0_ests: list[float] = []
    pass_count = 0

    for i, (uname, f_mhz, s11_db, s21_db) in enumerate(parsed_units):
        s11_i = np.interp(ref_freq, f_mhz, s11_db)
        s21_i = np.interp(ref_freq, f_mhz, s21_db)
        s11_stack[i] = s11_i
        s21_stack[i] = s21_i

        worst_rl = float(-np.max(s11_i[pb_mask]))
        worst_il = float(-np.min(s21_i[pb_mask]))
        peak_s21 = float(np.max(s21_i))
        above = np.where(s21_i >= peak_s21 - 3.0)[0]
        f0_meas = float(0.5 * (ref_freq[above[0]] + ref_freq[above[-1]])) if above.size >= 2 else float(center_freq_mhz)
        f0_ests.append(f0_meas)

        ok_rl = worst_rl >= float(target_rl_db)
        ok_il = True if max_il_db is None else (worst_il <= float(max_il_db))
        passed = bool(ok_rl and ok_il)
        if passed:
            pass_count += 1
        unit_rows.append(
            {
                "name": uname,
                "inband_rl_db": round(worst_rl, 2),
                "inband_il_db": round(worst_il, 2),
                "measured_f0_mhz": round(f0_meas, 2),
                "f0_offset_mhz": round(f0_meas - float(center_freq_mhz), 2),
                "passed": passed,
                "s11_db": [round(float(v), 2) for v in s11_i],
                "s21_db": [round(float(v), 2) for v in s21_i],
            }
        )

    f0_arr = np.asarray(f0_ests, dtype=np.float64)
    return {
        "unit_count": len(parsed_units),
        "pass_count": pass_count,
        "batch_yield_pct": round(100.0 * pass_count / len(parsed_units), 2),
        "target_rl_db": float(target_rl_db),
        "max_il_db": float(max_il_db) if max_il_db is not None else None,
        "f0_mean_mhz": round(float(np.mean(f0_arr)), 2),
        "f0_std_mhz": round(float(np.std(f0_arr)), 3),
        "freq_mhz": [round(float(f), 3) for f in ref_freq],
        "envelope": {
            "s11_best_db": [round(float(v), 2) for v in np.min(s11_stack, axis=0)],
            "s11_median_db": [round(float(v), 2) for v in np.median(s11_stack, axis=0)],
            "s11_worst_db": [round(float(v), 2) for v in np.max(s11_stack, axis=0)],
            "s21_best_db": [round(float(v), 2) for v in np.max(s21_stack, axis=0)],
            "s21_median_db": [round(float(v), 2) for v in np.median(s21_stack, axis=0)],
            "s21_worst_db": [round(float(v), 2) for v in np.min(s21_stack, axis=0)],
        },
        "units": unit_rows,
    }
