"""Single-resonator eigenmode / 2-port simulation and coaxial tap-Qe calibration.

Extracted from ``app.core.dimension``. Zero-IO pure-function module with lazy SciPy
import. Re-exported by ``app.core.dimension`` for 100% backward compatibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.core.coax_loading import (
    TopDielectricRingSpec,
    compute_dielectric_loss_qu,
    resolve_top_dielectric_loading,
)
from app.core.dimension_coax_solver import (
    C0,
    CONDUCTIVITY_S_PER_M,
    ETA0,
    MU0,
    SCREW_CONDUCTIVITY_S_PER_M,
    _P01_BESSEL,
    _P01_PRIME_BESSEL,
    _P11_PRIME_BESSEL,
    _P21_PRIME_BESSEL,
    _effective_coaxial_inner_mm,
    _resolve_hollow_bore_depth_mm,
    _solve_combline_resonance_mhz,
    _validate_coaxial_cross_section_clearance,
    brentq,
    effective_square_cavity_bore_mm,
)
from app.core.dimension_planar import microstrip_analyze


# ---------------------------------------------------------------------------
# 6. Single Resonator Unit Eigenmode & Weakly-Coupled S21/S11 Simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleResonatorSimResult:
    """Single-unit resonator eigenmode, Q_u, spurious distance, and 2-port S-parameter sweep."""

    kind: Literal[
        "coaxial",
        "microstrip",
        "lpf",
        "waveguide_rect",
        "waveguide_circular",
        "waveguide_siw",
    ]
    mode_label: str
    f_res_mhz: float
    f_spurious_mhz: float
    spurious_ratio: float
    unloaded_q: float
    loaded_q: float
    bw_3db_mhz: float
    insertion_loss_db: float
    tuning_sensitivity_mhz_per_mm: float | None
    effective_gap_mm: float | None
    freq_mhz: np.ndarray
    s11_db: np.ndarray
    s21_db: np.ndarray
    q_conductor: float | None = None
    q_dielectric: float | None = None
    dielectric_pe: float = 0.0
    residual_air_gap_mm: float | None = None
    air_gap_sensitivity_mhz_per_0p02mm: float | None = None
    top_diel_od_mm: float | None = None
    top_diel_id_mm: float | None = None
    top_diel_thickness_mm: float | None = None
    top_diel_warnings: tuple[str, ...] = ()



def _lorentzian_two_port_sweep(
    f_res_mhz: float,
    unloaded_q: float,
    external_qe: float,
    num_points: int = 241,
    span_bw_mult: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact 2-port symmetrically coupled resonator Lorentzian S11/S21 response."""
    q_u = max(unloaded_q, 1.0)
    q_e = max(external_qe, 1.0)
    inv_ql = (1.0 / q_u) + (2.0 / q_e)
    q_l = 1.0 / inv_ql
    bw_3db_mhz = f_res_mhz / q_l
    s21_peak = (2.0 / q_e) / inv_ql
    il_db = max(0.0, -20.0 * math.log10(max(s21_peak, 1e-15)))

    half_span = max(0.5 * span_bw_mult * bw_3db_mhz, 0.04 * f_res_mhz)
    f_start = max(1e-3, f_res_mhz - half_span)
    f_stop = f_res_mhz + half_span
    freq = np.linspace(f_start, f_stop, num_points, dtype=np.float64)
    u = (freq / f_res_mhz) - (f_res_mhz / freq)

    denom = inv_ql + 1j * u
    s21 = (2.0 / q_e) / denom
    s11 = ((1.0 / q_u) + 1j * u) / denom
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))
    return freq, s11_db, s21_db, q_l, bw_3db_mhz, il_db


@dataclass(frozen=True)
class TapQeSweepResult:
    """External Qe sweep curve, inverse lookup, and port mechanical clearance for Step 2."""

    tap_style: Literal["direct_tap", "capacitive_probe", "inductive_loop"]
    port_face: Literal["side_wall", "end_wall", "bottom_floor"]
    param_name: str
    param_unit: str
    sweep_values: tuple[float, ...]
    qe_values: tuple[float, ...]
    target_qe_in: float
    target_qe_out: float
    recommended_in: float
    recommended_out: float
    port_height_in_mm: float | None = None
    port_height_out_mm: float | None = None
    recommended_port_height_mm: float = 0.0
    min_safe_port_height_mm: float = 0.0
    max_safe_port_height_mm: float = 0.0
    jog_inductance_nh_in: float = 0.0
    jog_inductance_nh_out: float = 0.0
    clearance_warnings: tuple[str, ...] = ()


def _evaluate_port_clearance(
    *,
    port_face: Literal["side_wall", "end_wall", "bottom_floor"],
    cavity_height_mm: float,
    port_height_in_mm: float | None,
    port_height_out_mm: float | None,
    flange_half_height_mm: float,
    insulator_radius_mm: float,
) -> tuple[float, float, float, tuple[str, ...]]:
    """Compute safe external SMA flange/insulator mounting window and mechanical warnings."""
    mid_h = 0.5 * cavity_height_mm
    web_margin = 0.15 if cavity_height_mm < 5.0 else 1.5
    safe_margin = max(flange_half_height_mm, insulator_radius_mm + web_margin)
    min_safe = min(mid_h, safe_margin)
    max_safe = max(mid_h, cavity_height_mm - safe_margin)
    rec_port_h = round(mid_h, 2)

    if port_face == "bottom_floor":
        return rec_port_h, min_safe, max_safe, ()

    is_bead = flange_half_height_mm < 3.0
    mount_lbl = "穿墙微玻珠套筒" if is_bead else "SMA 法兰"
    warnings: list[str] = []
    if cavity_height_mm < 2.0 * flange_half_height_mm:
        warnings.append(
            f"腔体总高 {cavity_height_mm:.1f} mm 小于{mount_lbl}高度 ({2.0 * flange_half_height_mm:.1f} mm)，"
            "建议改用毫米波穿墙微玻珠或底面馈电。"
        )
    ins_min_wall = insulator_radius_mm + web_margin
    ports = [("输入外端口", port_height_in_mm), ("输出外端口", port_height_out_mm)]
    for label, hp in ports:
        if hp is None:
            continue
        top_clear = cavity_height_mm - hp
        if hp < ins_min_wall:
            warnings.append(
                f"{label}高度 {hp:.2f} mm 距腔底过近（< {ins_min_wall:.2f} mm），穿墙绝缘子针过于贴近底壁。"
            )
        elif hp < flange_half_height_mm:
            warnings.append(
                f"{label}高度 {hp:.2f} mm 低于{mount_lbl}半高 ({flange_half_height_mm:.2f} mm)，外部接口可能与底板干涉。"
            )
        if top_clear < ins_min_wall:
            warnings.append(
                f"{label}高度 {hp:.2f} mm 距腔顶仅 {top_clear:.2f} mm（< {ins_min_wall:.2f} mm），绝缘子针过于贴近上盖。"
            )
        elif top_clear < flange_half_height_mm:
            warnings.append(
                f"{label}高度 {hp:.2f} mm 距腔顶仅 {top_clear:.2f} mm（< {mount_lbl}半高 {flange_half_height_mm:.2f} mm），外部接口可能与盖板干涉。"
            )
    return rec_port_h, min_safe, max_safe, tuple(warnings)


def calibrate_coaxial_tap_qe(
    *,
    tap_style: Literal["direct_tap", "capacitive_probe", "inductive_loop"] = "direct_tap",
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall",
    center_freq_mhz: float = 2400.0,
    outer_diameter_mm: float = 24.0,
    inner_diameter_mm: float = 6.68,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float = 3.0,
    rod_length_mm: float = 25.0,
    cavity_height_mm: float | None = None,
    port_height_in_mm: float | None = None,
    port_height_out_mm: float | None = None,
    flange_half_height_mm: float = 6.35,
    insulator_radius_mm: float = 1.025,
    tap_connection_style: Literal["integral_arm", "bent_pin"] = "integral_arm",
    tap_arm_width_mm: float = 2.0,
    tap_arm_thickness_mm: float = 1.8,
    tap_wall_clearance_mm: float = 1.2,
    target_qe_in: float = 24.0,
    target_qe_out: float = 24.0,
    z0_port_ohm: float = 50.0,
    er: float = 1.0,
) -> TapQeSweepResult:
    """Analytical external Qe sweep & target inversion with optional stepped external/internal tap heights."""
    if center_freq_mhz <= 0.0 or rod_length_mm <= 0.25 or outer_diameter_mm <= inner_diameter_mm:
        raise ValueError("Invalid cavity dimensions for tap Qe calibration.")
    if target_qe_in <= 0.0 or target_qe_out <= 0.0:
        raise ValueError("target_qe_in and target_qe_out must be positive.")

    eff_cav_h = float(cavity_height_mm) if cavity_height_mm is not None else max(rod_length_mm + 0.5, rod_length_mm * 1.15)
    if eff_cav_h <= 0.6:
        raise ValueError("cavity_height_mm must be > 0.6 mm.")
    if flange_half_height_mm <= 0.2 or insulator_radius_mm <= 0.15:
        raise ValueError("flange_half_height_mm and insulator_radius_mm must be positive.")

    eff_port_in = float(port_height_in_mm) if port_height_in_mm is not None else None
    eff_port_out = (
        float(port_height_out_mm)
        if port_height_out_mm is not None
        else eff_port_in
    )
    for pname, hp in (("port_height_in_mm", eff_port_in), ("port_height_out_mm", eff_port_out)):
        if hp is not None and not (0.2 < hp < eff_cav_h - 0.2):
            raise ValueError(f"{pname} ({hp}) must be within (0.2, {eff_cav_h - 0.2:.2f}) mm.")

    eff_outer_mm = effective_square_cavity_bore_mm(
        outer_diameter_mm, cross_section, cavity_corner_radius_mm
    )
    eff_post_xs: Literal["circular", "square"] = (
        "square" if post_style == "t_shaped_sir" else post_cross_section
    )
    eff_inner_mm = _effective_coaxial_inner_mm(inner_diameter_mm, eff_outer_mm, eff_post_xs)
    ratio = eff_outer_mm / eff_inner_mm
    z0_tem = (ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(ratio)
    f_hz = center_freq_mhz * 1e6
    beta = (2.0 * math.pi * f_hz * math.sqrt(er)) / C0
    theta0 = min(1.48, max(0.35, beta * (rod_length_mm * 1e-3)))
    # Face mounting geometry factor (end_wall/bottom_floor slightly alter local field coupling)
    face_scale = 1.0 if port_face == "side_wall" else (1.06 if port_face == "end_wall" else 0.94)

    if tap_style == "direct_tap":
        # Classic combline direct-tap Qe formula (Dishal / Wong):
        # Qe_straight(h) = (Z0_port / (2 * Z0_tem)) * (theta0 + 0.5*sin(2*theta0)) / sin^2(beta * h)
        # When external port height h_port != internal tap height h_tap (stepped/bent L-Z tap bar),
        # the vertical jog segment adds series inductance L_jog -> X_jog = omega*L_jog,
        # transforming shunt port conductance by 1 / (1 + (X_jog / Z0_port)^2).
        f_theta = theta0 + 0.5 * math.sin(2.0 * theta0)
        qtr_wave_mm = (C0 / (4.0 * f_hz * math.sqrt(er))) * 1e3
        h_max = min(0.85 * rod_length_mm, 0.92 * qtr_wave_mm)
        if h_max <= 0.15:
            raise ValueError("Quarter-wave direct-tap sweep envelope is too small at this frequency.")
        h_min = min(0.2 * h_max, max(0.10, 0.04 * h_max))
        grid = np.linspace(h_min, h_max, 25, dtype=np.float64)

        # Inductance per mm of vertical Z-shaped suspended rigid tap bracket vs thin bent wire:
        # The Z-bracket is suspended above the cavity floor (open magnetic loop underneath -> scale = 1.0),
        # and its vertical riser sits midway between the post and (wall - tap_wall_clearance_mm).
        radial_gap_mm = 0.5 * (outer_diameter_mm - inner_diameter_mm)
        pedestal_height_scale = 1.0
        if tap_connection_style == "integral_arm":
            a_eq_mm = max(0.18, 0.25 * (tap_arm_width_mm + tap_arm_thickness_mm))
            eff_g_wall = max(0.15, min(max(0.18, radial_gap_mm - 0.18), float(tap_wall_clearance_mm)))
            d_wall_mm = max(0.25, 0.5 * (eff_g_wall + radial_gap_mm))
            l_per_mm_h = (MU0 / (2.0 * math.pi)) * math.log(max(1.35, (2.0 * d_wall_mm) / a_eq_mm)) * 1e-3
        else:
            d_wall_mm = max(0.25, 0.42 * radial_gap_mm)
            l_per_mm_h = (MU0 / (2.0 * math.pi)) * math.log(max(1.5, (2.0 * d_wall_mm) / 0.35)) * 1e-3

        def _jog_l_nh(h_tap_mm: float, h_port_mm: float | None) -> float:
            if h_port_mm is None or port_face == "bottom_floor":
                return 0.0
            return l_per_mm_h * abs(h_port_mm - h_tap_mm) * 1e9

        def _qe_tap(h_mm: float, h_port_mm: float | None) -> float:
            sin_bh = max(math.sin(beta * (h_mm * pedestal_height_scale * 1e-3)), 1e-4)
            qe_base = face_scale * (z0_port_ohm / (2.0 * z0_tem)) * f_theta / (sin_bh * sin_bh)
            if h_port_mm is None or port_face == "bottom_floor":
                return qe_base
            dh_mm = abs(h_port_mm - h_mm)
            x_jog = (2.0 * math.pi * f_hz) * (l_per_mm_h * dh_mm)
            return qe_base * (1.0 + (x_jog / z0_port_ohm) ** 2)

        qes = tuple(float(_qe_tap(float(x), eff_port_in)) for x in grid)

        def _inv_tap(tgt: float, h_port_mm: float | None) -> float:
            # Find the lowest-Qe point on [h_min, h_max] and invert on the physical decreasing branch
            dense_h = np.linspace(h_min, h_max, 97, dtype=np.float64)
            dense_q = np.array([_qe_tap(float(x), h_port_mm) for x in dense_h], dtype=np.float64)
            idx_min = int(np.argmin(dense_q))
            if tgt >= float(dense_q[0]):
                return float(h_min)
            if tgt <= float(dense_q[idx_min]):
                return float(dense_h[idx_min])
            for k in range(idx_min):
                if float(dense_q[k]) >= tgt >= float(dense_q[k + 1]):
                    return float(
                        brentq(
                            lambda h: _qe_tap(h, h_port_mm) - tgt,
                            float(dense_h[k]),
                            float(dense_h[k + 1]),
                            xtol=1e-4,
                        )
                    )
            return float(dense_h[idx_min])

        rec_in = _inv_tap(target_qe_in, eff_port_in)
        rec_out = _inv_tap(target_qe_out, eff_port_out)
        rec_port_h, min_safe, max_safe, warnings = _evaluate_port_clearance(
            port_face=port_face,
            cavity_height_mm=eff_cav_h,
            port_height_in_mm=eff_port_in if eff_port_in is not None else rec_in,
            port_height_out_mm=eff_port_out if eff_port_out is not None else rec_out,
            flange_half_height_mm=flange_half_height_mm,
            insulator_radius_mm=insulator_radius_mm,
        )

        return TapQeSweepResult(
            tap_style=tap_style,
            port_face=port_face,
            param_name="内部抽头高度 h_tap",
            param_unit="mm",
            sweep_values=tuple(float(x) for x in grid),
            qe_values=qes,
            target_qe_in=target_qe_in,
            target_qe_out=target_qe_out,
            recommended_in=rec_in,
            recommended_out=rec_out,
            port_height_in_mm=eff_port_in,
            port_height_out_mm=eff_port_out,
            recommended_port_height_mm=rec_port_h,
            min_safe_port_height_mm=min_safe,
            max_safe_port_height_mm=max_safe,
            jog_inductance_nh_in=_jog_l_nh(rec_in, eff_port_in),
            jog_inductance_nh_out=_jog_l_nh(rec_out, eff_port_out),
            clearance_warnings=warnings,
        )

    rec_port_h, min_safe, max_safe, warnings = _evaluate_port_clearance(
        port_face=port_face,
        cavity_height_mm=eff_cav_h,
        port_height_in_mm=eff_port_in,
        port_height_out_mm=eff_port_out,
        flange_half_height_mm=flange_half_height_mm,
        insulator_radius_mm=insulator_radius_mm,
    )

    if tap_style == "capacitive_probe":
        # Capacitive disk probe facing resonator open end: Qe(g) ~ Q_ref * (g / g_ref)^2
        is_mmw_tap = outer_diameter_mm < 5.0
        has_facing_hat = top_hat_diameter_mm is not None and (
            post_style in ("top_hat_disk", "stepped_sir")
            or (post_style == "t_shaped_sir" and port_face == "side_wall")
        )
        eff_probe_span_mm = (
            min(outer_diameter_mm * 0.85, max(inner_diameter_mm, float(top_hat_diameter_mm)))
            if has_facing_hat and top_hat_diameter_mm is not None
            else inner_diameter_mm
        )
        g_min = 0.06 if is_mmw_tap else 0.25
        g_max = (
            max(0.20, 0.42 * max(0.35, outer_diameter_mm - eff_probe_span_mm))
            if is_mmw_tap
            else max(1.2, 0.38 * max(1.5, outer_diameter_mm - eff_probe_span_mm))
        )
        if g_max <= g_min + 0.05:
            g_max = g_min + (0.25 if is_mmw_tap else 1.0)
        grid = np.linspace(g_min, g_max, 25, dtype=np.float64)
        # Physical capacitive coupling coefficient via series C_p = eps0*Area/g into Z0_port
        eps0 = 8.854187817e-12
        eff_disk_ref_mm = 0.5 * (inner_diameter_mm + eff_probe_span_mm)
        disk_area = math.pi * (0.38 * eff_disk_ref_mm * 1e-3) ** 2
        omega0 = 2.0 * math.pi * f_hz
        f_theta = theta0 + 0.5 * math.sin(2.0 * theta0)

        def _qe_probe(g_mm: float) -> float:
            cp = 1.25 * eps0 * er * disk_area / max(g_mm * 1e-3, 1e-5)
            b_ext = omega0 * cp
            return face_scale * (f_theta / (2.0 * z0_tem * z0_port_ohm * max(b_ext * b_ext, 1e-20)))

        qes = tuple(float(_qe_probe(float(x))) for x in grid)

        def _inv_probe(tgt: float) -> float:
            q_lo, q_hi = _qe_probe(g_min), _qe_probe(g_max)
            if tgt <= q_lo:
                return float(g_min)
            if tgt >= q_hi:
                return float(g_max)
            return float(brentq(lambda g: _qe_probe(g) - tgt, g_min, g_max, xtol=1e-4))

        return TapQeSweepResult(
            tap_style=tap_style,
            port_face=port_face,
            param_name="探针间隙 g_probe",
            param_unit="mm",
            sweep_values=tuple(float(x) for x in grid),
            qe_values=qes,
            target_qe_in=target_qe_in,
            target_qe_out=target_qe_out,
            recommended_in=_inv_probe(target_qe_in),
            recommended_out=_inv_probe(target_qe_out),
            port_height_in_mm=eff_port_in,
            port_height_out_mm=eff_port_out,
            recommended_port_height_mm=rec_port_h,
            min_safe_port_height_mm=min_safe,
            max_safe_port_height_mm=max_safe,
            clearance_warnings=warnings,
        )

    # tap_style == "inductive_loop"
    # Grounded magnetic coupling loop near cavity base: Qe(A_loop) ~ C_mag / A_loop^2
    is_mmw_loop = outer_diameter_mm < 5.0
    a_min = 0.25 if is_mmw_loop else 4.0
    a_max = (
        max(1.5, 0.45 * (outer_diameter_mm - inner_diameter_mm) * rod_length_mm)
        if is_mmw_loop
        else max(25.0, 0.35 * (outer_diameter_mm - inner_diameter_mm) * rod_length_mm * 0.45)
    )
    grid = np.linspace(a_min, a_max, 25, dtype=np.float64)
    r_mid_m = 0.25 * (outer_diameter_mm + inner_diameter_mm) * 1e-3
    omega0 = 2.0 * math.pi * f_hz
    f_theta = theta0 + 0.5 * math.sin(2.0 * theta0)

    def _qe_loop(area_mm2: float) -> float:
        m_ind = (MU0 * (area_mm2 * 1e-6)) / (2.0 * math.pi * max(r_mid_m, 1e-4))
        xm = omega0 * m_ind
        return face_scale * (z0_port_ohm * z0_tem * f_theta) / max(2.0 * xm * xm, 1e-18)

    qes = tuple(float(_qe_loop(float(x))) for x in grid)

    def _inv_loop(tgt: float) -> float:
        q_lo, q_hi = _qe_loop(a_min), _qe_loop(a_max)
        if tgt >= q_lo:
            return float(a_min)
        if tgt <= q_hi:
            return float(a_max)
        return float(brentq(lambda a: _qe_loop(a) - tgt, a_min, a_max, xtol=1e-4))

    return TapQeSweepResult(
        tap_style=tap_style,
        port_face=port_face,
        param_name="耦合环面积 A_loop",
        param_unit="mm²",
        sweep_values=tuple(float(x) for x in grid),
        qe_values=qes,
        target_qe_in=target_qe_in,
        target_qe_out=target_qe_out,
        recommended_in=_inv_loop(target_qe_in),
        recommended_out=_inv_loop(target_qe_out),
        port_height_in_mm=eff_port_in,
        port_height_out_mm=eff_port_out,
        recommended_port_height_mm=rec_port_h,
        min_safe_port_height_mm=min_safe,
        max_safe_port_height_mm=max_safe,
        clearance_warnings=warnings,
    )


def simulate_single_resonator_unit(
    kind: Literal[
        "coaxial",
        "microstrip",
        "lpf",
        "waveguide_rect",
        "waveguide_circular",
        "waveguide_siw",
    ],
    *,
    material: str = "silver",
    resonator_material: str | None = None,
    screw_material: str = "silver",
    er: float = 1.0,
    tan_delta: float = 0.0015,
    external_qe: float = 180.0,
    num_points: int = 241,
    # Coaxial
    outer_diameter_mm: float = 24.0,
    inner_diameter_mm: float = 6.68,
    rod_length_mm: float = 25.0,
    cavity_height_mm: float = 27.5,
    tuning_screw_depth_mm: float = 0.0,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float = 3.0,
    hollow_bore_diameter_mm: float | None = None,
    hollow_bore_depth_mm: float | None = None,
    tuning_screw_diameter_mm: float = 3.0,
    top_diel: TopDielectricRingSpec | None = None,
    # Microstrip
    width_mm: float = 1.2,
    length_mm: float = 20.0,
    height_mm: float = 1.27,
    thickness_mm: float = 0.035,
    # LPF unit cell
    cutoff_freq_mhz: float = 2000.0,
    z0_ohm: float = 50.0,
    z_high_ohm: float = 120.0,
    w_high_mm: float = 0.4,
    l_high_mm: float = 8.0,
    z_low_ohm: float = 20.0,
    w_low_mm: float = 9.0,
    l_low_mm: float = 6.0,
    # Waveguide / SIW
    a_mm: float = 22.86,
    b_mm: float = 10.16,
    cavity_length_mm: float = 19.8,
    radius_mm: float = 11.5,
    a_siw_mm: float = 6.5,
    via_diameter_mm: float = 0.4,
    via_pitch_mm: float = 0.75,
) -> SingleResonatorSimResult:
    """Analytical eigenmode & 2-port single-resonator simulation for DimensionPanel 3D preview."""
    sigma = CONDUCTIVITY_S_PER_M.get(material.lower())
    if sigma is None:
        raise ValueError(f"Unsupported material '{material}'.")
    res_mat_key = (resonator_material or material).lower()
    sigma_post = CONDUCTIVITY_S_PER_M.get(res_mat_key)
    if sigma_post is None:
        raise ValueError(f"Unsupported resonator_material '{resonator_material}'.")
    sigma_screw = SCREW_CONDUCTIVITY_S_PER_M.get((screw_material or "silver").lower())
    if sigma_screw is None:
        raise ValueError(f"Unsupported screw_material '{screw_material}'.")
    if num_points < 41 or num_points > 1001:
        raise ValueError("num_points must be in [41, 1001].")

    if kind == "coaxial":
        eff_post_xs_unit: Literal["circular", "square"] = (
            "square" if post_style == "t_shaped_sir" else post_cross_section
        )
        _validate_coaxial_cross_section_clearance(
            outer_diameter_mm,
            inner_diameter_mm,
            cross_section,
            eff_post_xs_unit,
            cavity_corner_radius_mm,
            post_style=post_style,
            top_hat_diameter_mm=top_hat_diameter_mm,
        )
        if rod_length_mm <= 0.0 or cavity_height_mm <= rod_length_mm + 0.1:
            raise ValueError("Require cavity_height_mm > rod_length_mm + 0.1 mm.")
        # Equivalent circular bore for square/filleted cavity (~1.079 -> 1.000 * b) and square inner post (~1.18034 * a)
        eff_outer_mm = effective_square_cavity_bore_mm(
            outer_diameter_mm, cross_section, cavity_corner_radius_mm
        )
        eff_inner_mm = _effective_coaxial_inner_mm(inner_diameter_mm, eff_outer_mm, eff_post_xs_unit)
        eff_ratio = eff_outer_mm / eff_inner_mm
        z0_tem = (ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(eff_ratio)
        base_gap = cavity_height_mm - rod_length_mm
        eff_bore_depth = (
            _resolve_hollow_bore_depth_mm(rod_length_mm, hollow_bore_depth_mm, strict=True)
            if post_style == "hollow_post"
            else 0.0
        )
        max_screw_depth = (
            base_gap + max(0.0, eff_bore_depth - 0.25)
            if post_style == "hollow_post"
            else base_gap - 0.1
        )
        if tuning_screw_depth_mm > max_screw_depth + 1e-9:
            raise ValueError(
                f"tuning_screw_depth_mm ({tuning_screw_depth_mm:.2f} mm) exceeds physical "
                f"clearance limit ({max_screw_depth:.2f} mm) for post_style='{post_style}'."
            )
        lid_gap = max(0.12, base_gap)
        eff_gap = (
            lid_gap
            if post_style == "hollow_post"
            else max(0.1, base_gap - tuning_screw_depth_mm)
        )
        has_top_diel = top_diel is not None and top_diel.enabled
        resolved_diel = (
            resolve_top_dielectric_loading(
                top_diel,
                cavity_width_mm=outer_diameter_mm,
                rod_diameter_mm=inner_diameter_mm,
                top_gap_mm=lid_gap,
                cavity_height_mm=cavity_height_mm,
                er_bg=er,
                post_style=post_style,
                post_cross_section=eff_post_xs_unit,
                tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                tuning_screw_depth_mm=tuning_screw_depth_mm,
                strict_gap=True,
            )
            if has_top_diel
            else None
        )

        f_res_mhz, f_spur_mhz = _solve_combline_resonance_mhz(
            rod_length_mm,
            inner_diameter_mm,
            z0_tem,
            lid_gap,
            er,
            post_cross_section=eff_post_xs_unit,
            post_style=post_style,
            outer_diameter_mm=eff_outer_mm,
            top_hat_diameter_mm=top_hat_diameter_mm,
            top_hat_thickness_mm=top_hat_thickness_mm,
            hollow_bore_diameter_mm=hollow_bore_diameter_mm,
            hollow_bore_depth_mm=eff_bore_depth if post_style == "hollow_post" else None,
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            tuning_screw_depth_mm=tuning_screw_depth_mm,
            top_diel=top_diel if has_top_diel else None,
            cavity_width_mm=outer_diameter_mm,
        )
        # Sensitivity df / d(screw_depth) in MHz/mm via physical bounded difference at fixed lid_gap
        max_screw_diel = max_screw_depth
        if resolved_diel is not None and resolved_diel.screw_clearance_mm < (0.08 if outer_diameter_mm < 5.0 else 0.15) - 1e-6:
            max_screw_diel = min(max_screw_diel, max(0.0, resolved_diel.residual_air_gap_mm - 0.06))
        dg = min(0.05, 0.25 * max(eff_gap, 0.12))
        d_plus = min(max_screw_diel, tuning_screw_depth_mm + dg)
        d_minus = max(0.0, tuning_screw_depth_mm - dg)
        if d_plus - d_minus < 1e-4:
            d_plus = min(max_screw_diel, d_minus + 0.02)
        f_plus, _ = _solve_combline_resonance_mhz(
            rod_length_mm,
            inner_diameter_mm,
            z0_tem,
            lid_gap,
            er,
            post_cross_section=eff_post_xs_unit,
            post_style=post_style,
            outer_diameter_mm=eff_outer_mm,
            top_hat_diameter_mm=top_hat_diameter_mm,
            top_hat_thickness_mm=top_hat_thickness_mm,
            hollow_bore_diameter_mm=hollow_bore_diameter_mm,
            hollow_bore_depth_mm=eff_bore_depth if post_style == "hollow_post" else None,
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            tuning_screw_depth_mm=d_plus,
            top_diel=top_diel if has_top_diel else None,
            cavity_width_mm=outer_diameter_mm,
        )
        f_minus, _ = _solve_combline_resonance_mhz(
            rod_length_mm,
            inner_diameter_mm,
            z0_tem,
            lid_gap,
            er,
            post_cross_section=eff_post_xs_unit,
            post_style=post_style,
            outer_diameter_mm=eff_outer_mm,
            top_hat_diameter_mm=top_hat_diameter_mm,
            top_hat_thickness_mm=top_hat_thickness_mm,
            hollow_bore_diameter_mm=hollow_bore_diameter_mm,
            hollow_bore_depth_mm=eff_bore_depth if post_style == "hollow_post" else None,
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            tuning_screw_depth_mm=d_minus,
            top_diel=top_diel if has_top_diel else None,
            cavity_width_mm=outer_diameter_mm,
        )
        sens = (f_plus - f_minus) / max(d_plus - d_minus, 1e-4)

        f_hz = f_res_mhz * 1e6
        rs_housing = math.sqrt(math.pi * f_hz * MU0 / sigma)
        rs_post = math.sqrt(math.pi * f_hz * MU0 / sigma_post)
        rs_screw = math.sqrt(math.pi * f_hz * MU0 / sigma_screw)
        beta_0 = 2.0 * math.pi * f_hz * math.sqrt(er) / C0
        theta_rad = beta_0 * (rod_length_mm * 1e-3)
        f_theta = theta_rad + 0.5 * math.sin(2.0 * theta_rad)
        a_m = 0.5 * eff_inner_mm * 1e-3
        b_m = 0.5 * eff_outer_mm * 1e-3
        screw_loss_term = (
            2.0
            * rs_screw
            * 0.35
            * (tuning_screw_diameter_mm / max(eff_outer_mm, 0.5))
            * (max(0.0, tuning_screw_depth_mm) / max(cavity_height_mm, 0.5))
            * math.log(eff_ratio)
            if tuning_screw_depth_mm > 0.005
            else 0.0
        )
        # Slight surface-area Q_u adjustment by post style and square-corner current crowding
        style_q_factor = {
            "straight_rod": 1.0,
            "top_hat_disk": 0.94,
            "hollow_post": 0.97,
            "stepped_sir": 0.96,
            "t_shaped_sir": 0.97,
        }[post_style] * (0.96 if eff_post_xs_unit == "square" else 1.0)
        q_c = (
            style_q_factor
            * (ETA0 / math.sqrt(er))
            * (f_theta * math.log(eff_ratio))
            / (
                2.0 * rs_housing * math.log(eff_ratio)
                + screw_loss_term
                + (f_theta / beta_0) * (rs_post / a_m + rs_housing / b_m)
            )
        )

        pe_diel = 0.0
        q_diel: float | None = None
        q_u = q_c
        air_gap_sens_0p02: float | None = None
        if resolved_diel is not None and top_diel is not None:
            # Variational dielectric participation factor: p_e = -2 * d(ln f0) / d(ln er_d)
            er_d = resolved_diel.er
            delta_rel = 1e-3
            er_lo = max(1.0, er_d * (1.0 - delta_rel))
            er_hi = min(200.0, er_d * (1.0 + delta_rel))
            if er_hi > er_lo + 1e-7:
                spec_lo = TopDielectricRingSpec(
                    enabled=True,
                    preset=top_diel.preset,
                    er=er_lo,
                    tan_d=top_diel.tan_d,
                    outer_diameter_mm=resolved_diel.outer_diameter_mm,
                    inner_diameter_mm=resolved_diel.inner_diameter_mm,
                    thickness_mm=resolved_diel.thickness_mm,
                )
                spec_hi = TopDielectricRingSpec(
                    enabled=True,
                    preset=top_diel.preset,
                    er=er_hi,
                    tan_d=top_diel.tan_d,
                    outer_diameter_mm=resolved_diel.outer_diameter_mm,
                    inner_diameter_mm=resolved_diel.inner_diameter_mm,
                    thickness_mm=resolved_diel.thickness_mm,
                )
                f_er_lo, _ = _solve_combline_resonance_mhz(
                    rod_length_mm,
                    inner_diameter_mm,
                    z0_tem,
                    lid_gap,
                    er,
                    post_cross_section=eff_post_xs_unit,
                    post_style=post_style,
                    outer_diameter_mm=eff_outer_mm,
                    tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                    tuning_screw_depth_mm=tuning_screw_depth_mm,
                    top_diel=spec_lo,
                    cavity_width_mm=outer_diameter_mm,
                )
                f_er_hi, _ = _solve_combline_resonance_mhz(
                    rod_length_mm,
                    inner_diameter_mm,
                    z0_tem,
                    lid_gap,
                    er,
                    post_cross_section=eff_post_xs_unit,
                    post_style=post_style,
                    outer_diameter_mm=eff_outer_mm,
                    tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                    tuning_screw_depth_mm=tuning_screw_depth_mm,
                    top_diel=spec_hi,
                    cavity_width_mm=outer_diameter_mm,
                )
                if f_er_lo > 0.0 and f_er_hi > 0.0:
                    pe_diel = max(
                        0.0,
                        min(
                            1.0,
                            -2.0
                            * (math.log(f_er_hi) - math.log(f_er_lo))
                            / (math.log(er_hi) - math.log(er_lo)),
                        ),
                    )
            q_u, q_diel = compute_dielectric_loss_qu(
                q_conductor=q_c,
                pe=pe_diel,
                tan_d=resolved_diel.tan_d,
            )
            # Mechanical ±0.02 mm residual air-gap sensitivity (MHz per 0.02 mm)
            min_gap_bound = resolved_diel.thickness_mm + (0.08 if outer_diameter_mm < 5.0 else 0.12)
            dg_tol = 0.02
            g_lo = max(min_gap_bound, lid_gap - dg_tol)
            g_hi = lid_gap + dg_tol
            if g_hi > g_lo + 1e-5:
                f_g_lo, _ = _solve_combline_resonance_mhz(
                    rod_length_mm,
                    inner_diameter_mm,
                    z0_tem,
                    g_lo,
                    er,
                    post_cross_section=eff_post_xs_unit,
                    post_style=post_style,
                    outer_diameter_mm=eff_outer_mm,
                    tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                    tuning_screw_depth_mm=tuning_screw_depth_mm,
                    top_diel=top_diel,
                    cavity_width_mm=outer_diameter_mm,
                )
                f_g_hi, _ = _solve_combline_resonance_mhz(
                    rod_length_mm,
                    inner_diameter_mm,
                    z0_tem,
                    g_hi,
                    er,
                    post_cross_section=eff_post_xs_unit,
                    post_style=post_style,
                    outer_diameter_mm=eff_outer_mm,
                    tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                    tuning_screw_depth_mm=tuning_screw_depth_mm,
                    top_diel=top_diel,
                    cavity_width_mm=outer_diameter_mm,
                )
                air_gap_sens_0p02 = abs(f_g_hi - f_g_lo) * (0.02 / (g_hi - g_lo))

        shape_prefix = "方柱 " if eff_post_xs_unit == "square" else ""
        mode_names = {
            "straight_rod": f"TEM Combline ({shape_prefix}直柱)",
            "top_hat_disk": f"TEM Top-Hat ({shape_prefix}电容加载台)",
            "hollow_post": f"TEM Hollow ({shape_prefix}底实上空柱)",
            "stepped_sir": f"TEM Stepped SIR ({shape_prefix}阶梯台)",
            "t_shaped_sir": f"TEM T-Shaped SIR ({shape_prefix}T字型阶梯柱)",
        }
        mode_lbl = (
            f"{mode_names[post_style]} + 陶瓷环 (εr={resolved_diel.er:.2f})"
            if resolved_diel is not None
            else mode_names[post_style]
        )
        freq, s11_db, s21_db, q_l, bw_3db, il_db = _lorentzian_two_port_sweep(
            f_res_mhz, q_u, external_qe, num_points=num_points
        )
        return SingleResonatorSimResult(
            kind=kind,
            mode_label=mode_lbl,
            f_res_mhz=f_res_mhz,
            f_spurious_mhz=f_spur_mhz,
            spurious_ratio=f_spur_mhz / max(f_res_mhz, 1e-6),
            unloaded_q=q_u,
            loaded_q=q_l,
            bw_3db_mhz=bw_3db,
            insertion_loss_db=il_db,
            tuning_sensitivity_mhz_per_mm=sens,
            effective_gap_mm=resolved_diel.effective_gap_mm if resolved_diel is not None else eff_gap,
            freq_mhz=freq,
            s11_db=s11_db,
            s21_db=s21_db,
            q_conductor=q_c,
            q_dielectric=q_diel,
            dielectric_pe=pe_diel,
            residual_air_gap_mm=resolved_diel.residual_air_gap_mm if resolved_diel is not None else lid_gap,
            air_gap_sensitivity_mhz_per_0p02mm=air_gap_sens_0p02,
            top_diel_od_mm=resolved_diel.outer_diameter_mm if resolved_diel is not None else None,
            top_diel_id_mm=resolved_diel.inner_diameter_mm if resolved_diel is not None else None,
            top_diel_thickness_mm=resolved_diel.thickness_mm if resolved_diel is not None else None,
            top_diel_warnings=resolved_diel.warnings if resolved_diel is not None else (),
        )

    if kind == "microstrip":
        if width_mm <= 0.0 or length_mm <= 0.0 or height_mm <= 0.0:
            raise ValueError("Microstrip width, length, and height must be positive.")
        # Iterate twice so lambda_g & delta_l are evaluated right at f_res
        f_est = 2400.0
        line = microstrip_analyze(width_mm, height_mm, er, f_est, thickness_mm)
        for _ in range(3):
            l_eff_m = (length_mm + 2.0 * line.delta_l_open_mm) * 1e-3
            f_est = (C0 / (2.0 * math.sqrt(line.er_eff) * l_eff_m)) / 1e6
            line = microstrip_analyze(width_mm, height_mm, er, f_est, thickness_mm)

        f_res_mhz = f_est
        f_spur_mhz = 2.0 * f_res_mhz
        f_hz = f_res_mhz * 1e6
        rs = math.sqrt(math.pi * f_hz * MU0 / sigma)
        # Approximate conductor & dielectric Q for open-ended half-wave microstrip resonator
        alpha_c = rs / max(line.z0_ohm * width_mm * 1e-3, 1e-12)
        q_c = math.pi / max(alpha_c * (line.lambda_g_mm * 1e-3), 1e-12)
        q_d = (
            1.0 / (tan_delta * (er * (line.er_eff - 1.0)) / max(line.er_eff * (er - 1.0), 1e-9))
            if er > 1.001 and tan_delta > 0.0
            else 1e9
        )
        q_u = 1.0 / (1.0 / max(q_c, 1.0) + 1.0 / max(q_d, 1.0))

        # Length sensitivity df/dL in MHz/mm
        l_eff_mm = length_mm + 2.0 * line.delta_l_open_mm
        sens = -f_res_mhz / max(l_eff_mm, 1e-6)
        freq, s11_db, s21_db, q_l, bw_3db, il_db = _lorentzian_two_port_sweep(
            f_res_mhz, q_u, min(external_qe, 120.0), num_points=num_points
        )
        return SingleResonatorSimResult(
            kind=kind,
            mode_label="Quasi-TEM λ/2",
            f_res_mhz=f_res_mhz,
            f_spurious_mhz=f_spur_mhz,
            spurious_ratio=f_spur_mhz / max(f_res_mhz, 1e-6),
            unloaded_q=q_u,
            loaded_q=q_l,
            bw_3db_mhz=bw_3db,
            insertion_loss_db=il_db,
            tuning_sensitivity_mhz_per_mm=sens,
            effective_gap_mm=None,
            freq_mhz=freq,
            s11_db=s11_db,
            s21_db=s21_db,
        )

    if kind == "lpf":
        if l_high_mm <= 0.0 or l_low_mm <= 0.0 or w_high_mm <= 0.0 or w_low_mm <= 0.0:
            raise ValueError("LPF unit cell section dimensions must be positive.")
        hi_line = microstrip_analyze(w_high_mm, height_mm, er, cutoff_freq_mhz, thickness_mm)
        lo_line = microstrip_analyze(w_low_mm, height_mm, er, cutoff_freq_mhz, thickness_mm)
        freq = np.linspace(1e-2, 2.5 * cutoff_freq_mhz, num_points, dtype=np.float64)

        b1 = (2.0 * math.pi * freq * 1e6 * math.sqrt(hi_line.er_eff) / C0) * (l_high_mm * 1e-3)
        b2 = (2.0 * math.pi * freq * 1e6 * math.sqrt(lo_line.er_eff) / C0) * (l_low_mm * 1e-3)
        c1, s1 = np.cos(b1), np.sin(b1)
        c2, s2 = np.cos(b2), np.sin(b2)

        a_tot = c1 * c2 - (hi_line.z0_ohm / lo_line.z0_ohm) * s1 * s2
        b_tot = 1j * (hi_line.z0_ohm * s1 * c2 + lo_line.z0_ohm * c1 * s2)
        c_tot = 1j * ((1.0 / hi_line.z0_ohm) * s1 * c2 + (1.0 / lo_line.z0_ohm) * c1 * s2)
        d_tot = c1 * c2 - (lo_line.z0_ohm / hi_line.z0_ohm) * s1 * s2

        denom = a_tot + b_tot / z0_ohm + c_tot * z0_ohm + d_tot
        s11 = (a_tot + b_tot / z0_ohm - c_tot * z0_ohm - d_tot) / denom
        s21 = 2.0 / denom
        s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
        s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))

        # Estimate -3 dB cutoff (linearly interpolated) and first spurious passband of the single L-C cell
        below_3db = np.where(s21_db <= -3.0)[0]
        if below_3db.size > 0:
            i_cut = int(below_3db[0])
            if i_cut > 0 and s21_db[i_cut - 1] > -3.0:
                frac = (-3.0 - float(s21_db[i_cut - 1])) / (float(s21_db[i_cut]) - float(s21_db[i_cut - 1]))
                f_3db = float(freq[i_cut - 1] + frac * (freq[i_cut] - freq[i_cut - 1]))
            else:
                f_3db = float(freq[i_cut])
            lpf_mode_label = "L-C Stepped Cell (LPF -3 dB Cutoff)"
            lpf_bw_3db = f_3db
        else:
            f_3db = float(cutoff_freq_mhz)
            lpf_mode_label = "L-C Stepped Cell (扫频内未达 -3 dB，显示标称 fc)"
            lpf_bw_3db = 0.0
        f_spur = (C0 / (2.0 * math.sqrt(max(hi_line.er_eff, lo_line.er_eff)) * ((l_high_mm + l_low_mm) * 1e-3))) / 1e6
        # Estimate physical cell unloaded Q from dielectric + conductor loss at f_3db (avoid arbitrary 150 constant)
        f_hz_lpf = max(f_3db, 1.0) * 1e6
        rs_lpf = math.sqrt(math.pi * f_hz_lpf * MU0 / sigma)
        avg_w_m = max(0.5 * (w_high_mm + w_low_mm) * 1e-3, 1e-5)
        avg_z0 = 0.5 * (hi_line.z0_ohm + lo_line.z0_ohm)
        alpha_c_lpf = rs_lpf / max(avg_z0 * avg_w_m, 1e-9)
        beta_lpf = 2.0 * math.pi * f_hz_lpf * math.sqrt(0.5 * (hi_line.er_eff + lo_line.er_eff)) / C0
        q_c_lpf = beta_lpf / max(2.0 * alpha_c_lpf, 1e-9)
        q_u_lpf = 1.0 / ((1.0 / max(q_c_lpf, 1.0)) + max(0.0, tan_delta))
        return SingleResonatorSimResult(
            kind=kind,
            mode_label=lpf_mode_label,
            f_res_mhz=f_3db,
            f_spurious_mhz=f_spur,
            spurious_ratio=f_spur / max(f_3db, 1e-6),
            unloaded_q=q_u_lpf,
            loaded_q=0.0,
            bw_3db_mhz=lpf_bw_3db,
            insertion_loss_db=float(max(0.0, -s21_db[0])),
            tuning_sensitivity_mhz_per_mm=None,
            effective_gap_mm=None,
            freq_mhz=freq,
            s11_db=s11_db,
            s21_db=s21_db,
        )

    if kind == "waveguide_rect":
        if a_mm <= 0.0 or b_mm <= 0.0 or cavity_length_mm <= 0.0:
            raise ValueError("Rectangular waveguide a_mm, b_mm, and cavity_length_mm must be positive.")
        a_m = a_mm * 1e-3
        b_m = b_mm * 1e-3
        d_m = cavity_length_mm * 1e-3

        def _f_mnp(m_i: int, n_i: int, p_i: int) -> float:
            return (0.5 * C0 * math.sqrt((m_i / a_m) ** 2 + (n_i / b_m) ** 2 + (p_i / d_m) ** 2)) / 1e6

        f_res_mhz = _f_mnp(1, 0, 1)
        rect_mode_table = [
            ("TE102", _f_mnp(1, 0, 2)),
            ("TE201", _f_mnp(2, 0, 1)),
            ("TE011", _f_mnp(0, 1, 1)),
            ("TM110", _f_mnp(1, 1, 0)),
            ("TE111/TM111", _f_mnp(1, 1, 1)),
            ("TE012", _f_mnp(0, 1, 2)),
        ]
        higher_rect = [f for _, f in rect_mode_table if f > f_res_mhz + 1e-6]
        lower_rect = [lbl for lbl, f in rect_mode_table if f < f_res_mhz - 1e-6]
        f_spur_mhz = min(higher_rect) if higher_rect else _f_mnp(1, 0, 2)
        rect_mode_label = (
            f"TE101 Cavity (⚠ 低频竞争模 {lower_rect[0]})" if lower_rect else "TE101 Cavity"
        )
        f_hz = f_res_mhz * 1e6
        rs = math.sqrt(math.pi * f_hz * MU0 / sigma)
        k_res = math.pi * math.sqrt((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2)
        q_u = (
            ((k_res * a_m * d_m) ** 3 * b_m * ETA0)
            / (2.0 * (math.pi**2) * rs * (2.0 * b_m * (a_m**3 + d_m**3) + a_m * d_m * (a_m**2 + d_m**2)))
        )
        # df / d(cavity_length_mm)
        sens = -(f_res_mhz / cavity_length_mm) * ((1.0 / d_m) ** 2 / ((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2))
        freq, s11_db, s21_db, q_l, bw_3db, il_db = _lorentzian_two_port_sweep(
            f_res_mhz, q_u, external_qe, num_points=num_points
        )
        return SingleResonatorSimResult(
            kind=kind,
            mode_label=rect_mode_label,
            f_res_mhz=f_res_mhz,
            f_spurious_mhz=f_spur_mhz,
            spurious_ratio=f_spur_mhz / max(f_res_mhz, 1e-6),
            unloaded_q=q_u,
            loaded_q=q_l,
            bw_3db_mhz=bw_3db,
            insertion_loss_db=il_db,
            tuning_sensitivity_mhz_per_mm=sens,
            effective_gap_mm=None,
            freq_mhz=freq,
            s11_db=s11_db,
            s21_db=s21_db,
        )

    if kind == "waveguide_circular":
        if radius_mm <= 0.0 or cavity_length_mm <= 0.0:
            raise ValueError("Circular waveguide radius_mm and cavity_length_mm must be positive.")
        a_m = radius_mm * 1e-3
        d_m = cavity_length_mm * 1e-3
        p11_p = _P11_PRIME_BESSEL
        p01 = _P01_BESSEL
        p01_p = _P01_PRIME_BESSEL
        p21_p = _P21_PRIME_BESSEL

        f_res_mhz = (C0 / (2.0 * math.pi)) * math.sqrt((p11_p / a_m) ** 2 + (math.pi / d_m) ** 2) / 1e6
        f_tm010 = (C0 / (2.0 * math.pi)) * (p01 / a_m) / 1e6
        f_tm011 = (C0 / (2.0 * math.pi)) * math.sqrt((p01 / a_m) ** 2 + (math.pi / d_m) ** 2) / 1e6
        f_te112 = (C0 / (2.0 * math.pi)) * math.sqrt((p11_p / a_m) ** 2 + (2.0 * math.pi / d_m) ** 2) / 1e6
        f_te211 = (C0 / (2.0 * math.pi)) * math.sqrt((p21_p / a_m) ** 2 + (math.pi / d_m) ** 2) / 1e6
        f_te011 = (C0 / (2.0 * math.pi)) * math.sqrt((p01_p / a_m) ** 2 + (math.pi / d_m) ** 2) / 1e6
        # Filter strictly by distinct mode index above TE111 (no arbitrary 1% guard skipping adjacent modes)
        candidates = [f for f in (f_tm010, f_tm011, f_te112, f_te211, f_te011) if f > f_res_mhz + 1e-6]
        f_spur_mhz = min(candidates) if candidates else f_te112

        f_hz = f_res_mhz * 1e6
        rs = math.sqrt(math.pi * f_hz * MU0 / sigma)
        # Exact Pozar Eq. (6.53) cylindrical TE111 unloaded Q_u:
        # Q_u = (eta / (2*Rs)) * (1 - 1/p11'^2) * (k*a)^3 / [p11'^2 + (2*a/d)*(pi*a/d)^2 + (1 - 2*a/d)*(pi*a/(p11'*d))^2]
        k_a = math.sqrt(p11_p**2 + (math.pi * a_m / d_m) ** 2)
        q_u = (
            (ETA0 / (2.0 * rs))
            * (1.0 - 1.0 / (p11_p**2))
            * (k_a**3)
            / (
                (p11_p**2)
                + (2.0 * a_m / d_m) * ((math.pi * a_m / d_m) ** 2)
                + (1.0 - 2.0 * a_m / d_m) * ((math.pi * a_m / (p11_p * d_m)) ** 2)
            )
        )
        sens = -(f_res_mhz / cavity_length_mm) * ((math.pi / d_m) ** 2 / ((p11_p / a_m) ** 2 + (math.pi / d_m) ** 2))
        freq, s11_db, s21_db, q_l, bw_3db, il_db = _lorentzian_two_port_sweep(
            f_res_mhz, q_u, external_qe, num_points=num_points
        )
        return SingleResonatorSimResult(
            kind=kind,
            mode_label="TE111 Cylindrical",
            f_res_mhz=f_res_mhz,
            f_spurious_mhz=f_spur_mhz,
            spurious_ratio=f_spur_mhz / max(f_res_mhz, 1e-6),
            unloaded_q=q_u,
            loaded_q=q_l,
            bw_3db_mhz=bw_3db,
            insertion_loss_db=il_db,
            tuning_sensitivity_mhz_per_mm=sens,
            effective_gap_mm=None,
            freq_mhz=freq,
            s11_db=s11_db,
            s21_db=s21_db,
        )

    # kind == "waveguide_siw"
    if a_siw_mm <= 0.0 or cavity_length_mm <= 0.0 or height_mm <= 0.0:
        raise ValueError("SIW a_siw_mm, cavity_length_mm, and height_mm must be positive.")
    a_eff_mm = max(0.2, a_siw_mm - (via_diameter_mm**2) / (0.95 * max(via_pitch_mm, 1e-3)))
    a_m = a_eff_mm * 1e-3
    b_m = height_mm * 1e-3
    d_m = cavity_length_mm * 1e-3
    v_p = C0 / math.sqrt(max(er, 1.0))

    f_res_mhz = (0.5 * v_p * math.sqrt((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2)) / 1e6
    f_102 = (0.5 * v_p * math.sqrt((1.0 / a_m) ** 2 + (2.0 / d_m) ** 2)) / 1e6
    f_201 = (0.5 * v_p * math.sqrt((2.0 / a_m) ** 2 + (1.0 / d_m) ** 2)) / 1e6
    f_spur_mhz = min(f_102, f_201)

    f_hz = f_res_mhz * 1e6
    rs = math.sqrt(math.pi * f_hz * MU0 / sigma)
    k_res = math.pi * math.sqrt((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2)
    q_c = (
        ((k_res * a_m * d_m) ** 3 * b_m * (ETA0 / math.sqrt(max(er, 1.0))))
        / (2.0 * (math.pi**2) * rs * (2.0 * b_m * (a_m**3 + d_m**3) + a_m * d_m * (a_m**2 + d_m**2)))
    )
    q_d = 1.0 / max(tan_delta, 1e-6)
    q_u = 1.0 / (1.0 / max(q_c, 1.0) + 1.0 / q_d)
    sens = -(f_res_mhz / cavity_length_mm) * ((1.0 / d_m) ** 2 / ((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2))

    freq, s11_db, s21_db, q_l, bw_3db, il_db = _lorentzian_two_port_sweep(
        f_res_mhz, q_u, min(external_qe, 140.0), num_points=num_points
    )
    return SingleResonatorSimResult(
        kind=kind,
        mode_label="SIW TE101 Cavity",
        f_res_mhz=f_res_mhz,
        f_spurious_mhz=f_spur_mhz,
        spurious_ratio=f_spur_mhz / max(f_res_mhz, 1e-6),
        unloaded_q=q_u,
        loaded_q=q_l,
        bw_3db_mhz=bw_3db,
        insertion_loss_db=il_db,
        tuning_sensitivity_mhz_per_mm=sens,
        effective_gap_mm=None,
        freq_mhz=freq,
        s11_db=s11_db,
        s21_db=s21_db,
    )


@dataclass(frozen=True)
class CoaxialScrewRecommendation:
    """Exact non-linear tuning screw depth adjustment recommendation for a measured Δf."""

    current_depth_mm: float
    recommended_delta_mm: float
    recommended_depth_mm: float
    sensitivity_mhz_per_mm: float
    min_depth_mm: float
    max_depth_mm: float
    limit_hit: Literal["max_depth", "min_depth"] | None
    remaining_freq_mhz: float


def recommend_coaxial_screw_adjustment(
    *,
    delta_freq_mhz: float,
    outer_diameter_mm: float,
    inner_diameter_mm: float,
    rod_length_mm: float,
    cavity_height_mm: float,
    current_screw_depth_mm: float,
    tuning_screw_diameter_mm: float = 3.0,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float = 3.0,
    hollow_bore_diameter_mm: float | None = None,
    hollow_bore_depth_mm: float | None = None,
    material: str = "silver",
    er: float = 1.0,
    top_diel: TopDielectricRingSpec | None = None,
) -> CoaxialScrewRecommendation:
    """Solve exact non-linear coaxial screw insertion Δd (mm) to cancel CME detuning Δf (MHz).

    Convention: ``delta_freq_mhz > 0`` means resonator frequency is TOO HIGH -> screw IN
    (``recommended_delta_mm > 0``). ``delta_freq_mhz < 0`` means TOO LOW -> screw OUT
    (``recommended_delta_mm < 0``).
    """
    base_gap = max(0.12, cavity_height_mm - rod_length_mm)
    eff_post_xs_rec: Literal["circular", "square"] = "square" if post_style == "t_shaped_sir" else post_cross_section
    has_td_rec = bool(
        top_diel is not None
        and top_diel.enabled
        and post_style == "straight_rod"
        and eff_post_xs_rec == "circular"
    )
    if post_style == "hollow_post":
        eff_bore = _resolve_hollow_bore_depth_mm(rod_length_mm, hollow_bore_depth_mm, strict=False)
        d_max = max(0.20, base_gap + max(0.0, eff_bore - 0.35))
    elif has_td_rec and top_diel is not None:
        td_res_rec = resolve_top_dielectric_loading(
            top_diel,
            cavity_width_mm=outer_diameter_mm,
            rod_diameter_mm=inner_diameter_mm,
            top_gap_mm=base_gap,
            cavity_height_mm=cavity_height_mm,
            er_bg=er,
            post_style=post_style,
            post_cross_section=eff_post_xs_rec,
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            tuning_screw_depth_mm=0.0,
        )
        min_td_clr = 0.08 if (outer_diameter_mm < 5.0 or cavity_height_mm < 5.0) else 0.15
        if td_res_rec.inner_diameter_mm < tuning_screw_diameter_mm + 2.0 * min_td_clr:
            d_max = max(0.0, base_gap - td_res_rec.thickness_mm - min_td_clr)
        else:
            d_max = max(0.12, base_gap - (0.12 if cavity_height_mm < 3.0 else 0.25))
    else:
        d_max = max(0.12, base_gap - (0.12 if cavity_height_mm < 3.0 else 0.25))
    d_min = 0.0
    d0 = max(d_min, min(d_max, float(current_screw_depth_mm)))

    def _f_at(depth_mm: float) -> float:
        return simulate_single_resonator_unit(
            "coaxial",
            material=material,
            er=er,
            num_points=41,
            outer_diameter_mm=outer_diameter_mm,
            inner_diameter_mm=inner_diameter_mm,
            rod_length_mm=rod_length_mm,
            cavity_height_mm=cavity_height_mm,
            tuning_screw_depth_mm=depth_mm,
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            cross_section=cross_section,
            cavity_corner_radius_mm=cavity_corner_radius_mm,
            post_cross_section=post_cross_section,
            post_style=post_style,
            top_hat_diameter_mm=top_hat_diameter_mm,
            top_hat_thickness_mm=top_hat_thickness_mm,
            hollow_bore_diameter_mm=hollow_bore_diameter_mm,
            hollow_bore_depth_mm=hollow_bore_depth_mm,
            top_diel=top_diel if has_td_rec else None,
        ).f_res_mhz

    f0 = _f_at(d0)
    h_fd = min(0.05, 0.25 * max(d_max - d_min, 0.02))
    d_lo_fd = max(d_min, d0 - h_fd)
    d_hi_fd = min(d_max, d0 + h_fd)
    span_fd = max(d_hi_fd - d_lo_fd, 1e-4)
    sens = abs(_f_at(d_hi_fd) - _f_at(d_lo_fd)) / span_fd

    if abs(delta_freq_mhz) <= 0.5:
        return CoaxialScrewRecommendation(
            current_depth_mm=round(d0, 3),
            recommended_delta_mm=0.0,
            recommended_depth_mm=round(d0, 3),
            sensitivity_mhz_per_mm=round(sens, 2),
            min_depth_mm=round(d_min, 3),
            max_depth_mm=round(d_max, 3),
            limit_hit=None,
            remaining_freq_mhz=0.0,
        )

    f_target = f0 - float(delta_freq_mhz)
    f_hi = _f_at(d_min)  # highest achievable frequency (screw backed out)
    f_lo = _f_at(d_max)  # lowest achievable frequency (screw fully inserted)

    if f_target <= f_lo:
        return CoaxialScrewRecommendation(
            current_depth_mm=round(d0, 3),
            recommended_delta_mm=round(d_max - d0, 3),
            recommended_depth_mm=round(d_max, 3),
            sensitivity_mhz_per_mm=round(sens, 2),
            min_depth_mm=round(d_min, 3),
            max_depth_mm=round(d_max, 3),
            limit_hit="max_depth",
            remaining_freq_mhz=round(f_lo - f_target, 2),
        )
    if f_target >= f_hi:
        return CoaxialScrewRecommendation(
            current_depth_mm=round(d0, 3),
            recommended_delta_mm=round(d_min - d0, 3),
            recommended_depth_mm=round(d_min, 3),
            sensitivity_mhz_per_mm=round(sens, 2),
            min_depth_mm=round(d_min, 3),
            max_depth_mm=round(d_max, 3),
            limit_hit="min_depth",
            remaining_freq_mhz=round(f_hi - f_target, 2),
        )

    # Monotonically decreasing f(d): bisect for exact f(d_rec) == f_target
    lo, hi = d_min, d_max
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if _f_at(mid) > f_target:
            lo = mid
        else:
            hi = mid
    d_rec = 0.5 * (lo + hi)
    return CoaxialScrewRecommendation(
        current_depth_mm=round(d0, 3),
        recommended_delta_mm=round(d_rec - d0, 3),
        recommended_depth_mm=round(d_rec, 3),
        sensitivity_mhz_per_mm=round(sens, 2),
        min_depth_mm=round(d_min, 3),
        max_depth_mm=round(d_max, 3),
        limit_hit=None,
        remaining_freq_mhz=0.0,
    )
