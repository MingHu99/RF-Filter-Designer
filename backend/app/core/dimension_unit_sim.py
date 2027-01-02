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


def _compute_coaxial_direct_tap_terms(
    h_tap_mm: float,
    *,
    center_freq_mhz: float = 2400.0,
    outer_diameter_mm: float = 24.0,
    inner_diameter_mm: float = 6.68,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal[
        "straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"
    ] = "straight_rod",
    rod_length_mm: float = 25.0,
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall",
    port_height_mm: float | None = None,
    tap_connection_style: Literal["integral_arm", "bent_pin"] = "integral_arm",
    tap_arm_width_mm: float | None = None,
    tap_arm_thickness_mm: float | None = None,
    tap_wall_clearance_mm: float | None = None,
    feedthrough_pin_radius_mm: float | None = None,
    z0_port_ohm: float = 50.0,
    er: float = 1.0,
) -> tuple[float, float, float]:
    """Compute ``(qe_total, l_arm_nh, l_jog_nh)`` for a coaxial combline direct tap.

    Accounts for:
    1. Dishal/Wong TEM voltage-tap baseline ``(Z0_port / (2*Z0_tem)) * F(theta0) / sin^2(beta*h_flux)``
       with suspended landing-shelf / bottom-edge skin-current attachment factor.
    2. Horizontal radial conductor inductance ``L_arm`` bridging ``l_arm = (W - D)/2`` from the
       inner cavity wall to the resonator post above the ``z = 0`` ground floor (split into the
       glass-bead feedthrough pin across ``g_wall`` and rigid ``w_arm x t_arm`` tap bar for
       ``integral_arm``, or thin wire across ``l_arm`` for ``bent_pin``).
    3. Optional vertical Z-jog riser inductance ``L_jog`` when ``port_height_mm != h_tap_mm``.
    4. Exact distributed ABCD shunt-admittance transformation of ``Z0_port`` along ``l_arm``:
       ``Q_e / Q_{e,ideal} = cos^2(phi_arm) + ((X_jog*cos(phi_arm) + Z_arm*sin(phi_arm)) / Z0_port)^2``,
       which reduces to ``1 + ((X_arm + X_jog) / Z0_port)^2`` for electrically short arms while
       remaining smoothly bounded at mmWave quarter-wave cavity spans (1 GHz – 50+ GHz).
    """
    if center_freq_mhz <= 0.0 or rod_length_mm <= 0.15 or outer_diameter_mm <= inner_diameter_mm:
        raise ValueError("Invalid cavity dimensions for direct-tap Qe calculation.")
    if h_tap_mm <= 0.0:
        raise ValueError("h_tap_mm must be positive.")

    eff_outer_mm = effective_square_cavity_bore_mm(
        outer_diameter_mm, cross_section, cavity_corner_radius_mm
    )
    eff_post_xs: Literal["circular", "square"] = (
        "square" if post_style == "t_shaped_sir" else post_cross_section
    )
    eff_inner_mm = _effective_coaxial_inner_mm(inner_diameter_mm, eff_outer_mm, eff_post_xs)
    z0_tem = (ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(
        max(1.15, eff_outer_mm / max(eff_inner_mm, 1e-3))
    )

    f_hz = center_freq_mhz * 1e6
    v_phase = C0 / math.sqrt(er)
    beta = (2.0 * math.pi * f_hz) / v_phase
    theta0 = min(1.52, max(0.35, beta * (rod_length_mm * 1e-3)))
    f_theta = theta0 + 0.5 * math.sin(2.0 * theta0)
    face_scale = 1.0 if port_face == "side_wall" else (1.06 if port_face == "end_wall" else 0.94)

    w_scale = outer_diameter_mm / 24.0
    radial_gap_mm = max(0.05 * outer_diameter_mm, 0.5 * (outer_diameter_mm - inner_diameter_mm))
    w_arm = float(tap_arm_width_mm) if tap_arm_width_mm is not None else (2.0 * w_scale)
    t_arm = float(tap_arm_thickness_mm) if tap_arm_thickness_mm is not None else (1.8 * w_scale)
    g_wall = float(tap_wall_clearance_mm) if tap_wall_clearance_mm is not None else (1.2 * w_scale)
    r_pin = (
        float(feedthrough_pin_radius_mm)
        if feedthrough_pin_radius_mm is not None
        else (0.19 * w_scale)
    )
    # Guard against macroscopic defaults passed verbatim onto sub-6 mm mmWave cavities
    w_arm = max(0.02, min(w_arm, 0.45 * outer_diameter_mm))
    t_arm = max(0.02, min(t_arm, 0.40 * outer_diameter_mm))
    if outer_diameter_mm < 6.0 and g_wall >= 0.75 * radial_gap_mm:
        g_wall = 0.25 * radial_gap_mm

    hp_eff = (
        float(h_tap_mm)
        if (port_height_mm is None or port_face == "bottom_floor")
        else float(port_height_mm)
    )
    shelf_scale = (
        0.898
        if (tap_connection_style == "integral_arm" and port_face != "bottom_floor")
        else 0.97
    )
    h_flux_mm = float(h_tap_mm) * shelf_scale
    if port_height_mm is not None and port_face != "bottom_floor" and hp_eff < h_tap_mm:
        h_flux_mm = (0.90 * float(h_tap_mm) + 0.10 * hp_eff) * shelf_scale

    sin_bh = max(math.sin(beta * (h_flux_mm * 1e-3)), 1e-4)
    qe_ideal = face_scale * (z0_port_ohm / (2.0 * z0_tem)) * f_theta / (sin_bh * sin_bh)

    h_mean_mm = max(0.02 * outer_diameter_mm, 0.5 * (float(h_tap_mm) + hp_eff))
    h_enc_mm = 0.75 * outer_diameter_mm
    h_img_mm = (h_mean_mm * h_enc_mm) / (h_mean_mm + h_enc_mm)

    if port_face == "bottom_floor":
        a_eq_mm = max(
            0.01 * outer_diameter_mm,
            0.2235 * (w_arm + t_arm) if tap_connection_style == "integral_arm" else r_pin,
        )
        l_len_m = 0.50 * radial_gap_mm * 1e-3
        l_arm_h = (
            (MU0 / (2.0 * math.pi))
            * l_len_m
            * (math.log(max(1.35, (2.0 * h_img_mm) / a_eq_mm)) + 0.30)
        )
        l_jog_h = 0.0
    else:
        l_len_m = radial_gap_mm * 1e-3
        if tap_connection_style == "integral_arm":
            a_bar_mm = max(0.008 * outer_diameter_mm, 0.2235 * (w_arm + t_arm))
            min_g = 0.006 * outer_diameter_mm
            eff_g_wall = max(
                min_g,
                min(max(min_g, radial_gap_mm - 0.008 * outer_diameter_mm), g_wall),
            )
            l_bar_mm = max(0.0, radial_gap_mm - eff_g_wall)
            a_pin_mm = max(0.003 * outer_diameter_mm, min(a_bar_mm, r_pin))
            l_bar_h = (
                (MU0 / (2.0 * math.pi))
                * (l_bar_mm * 1e-3)
                * (math.log(max(1.35, (2.0 * h_img_mm) / a_bar_mm)) + 0.25)
            )
            l_pin_h = (
                (MU0 / (2.0 * math.pi))
                * (eff_g_wall * 1e-3)
                * (math.log(max(1.50, (2.0 * h_img_mm) / a_pin_mm)) + 0.25)
            )
            l_arm_h = l_bar_h + l_pin_h
            d_wall_mm = max(0.01 * outer_diameter_mm, 0.5 * (eff_g_wall + radial_gap_mm))
            l_per_mm_jog = (
                (MU0 / (2.0 * math.pi))
                * math.log(max(1.35, (2.0 * d_wall_mm) / a_bar_mm))
                * 1e-3
            )
        else:
            a_wire_mm = max(
                0.005 * outer_diameter_mm,
                0.175 * min(1.0, w_scale) if feedthrough_pin_radius_mm is None else r_pin,
            )
            l_arm_h = (
                (MU0 / (2.0 * math.pi))
                * l_len_m
                * (math.log(max(1.50, (2.0 * h_img_mm) / a_wire_mm)) + 0.25)
            )
            d_wall_mm = max(0.01 * outer_diameter_mm, 0.42 * radial_gap_mm)
            l_per_mm_jog = (
                (MU0 / (2.0 * math.pi))
                * math.log(
                    max(1.50, (2.0 * d_wall_mm) / max(0.008 * outer_diameter_mm, 2.0 * a_wire_mm))
                )
                * 1e-3
            )
        dh_mm = 0.0 if port_height_mm is None else abs(float(port_height_mm) - float(h_tap_mm))
        l_jog_h = l_per_mm_jog * dh_mm

    z_arm = v_phase * (l_arm_h / max(l_len_m, 1e-7))
    phi_arm = min(1.42, beta * l_len_m)
    x_jog = (2.0 * math.pi * f_hz) * l_jog_h
    cos_p = math.cos(phi_arm)
    sin_p = math.sin(phi_arm)
    tf_factor = (cos_p * cos_p) + (((x_jog * cos_p + z_arm * sin_p) / z0_port_ohm) ** 2)
    qe_total = qe_ideal * tf_factor
    return float(qe_total), float(l_arm_h * 1e9), float(l_jog_h * 1e9)


def compute_coaxial_direct_tap_qe(
    h_tap_mm: float,
    *,
    center_freq_mhz: float = 2400.0,
    outer_diameter_mm: float = 24.0,
    inner_diameter_mm: float = 6.68,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal[
        "straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"
    ] = "straight_rod",
    rod_length_mm: float = 25.0,
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall",
    port_height_mm: float | None = None,
    tap_connection_style: Literal["integral_arm", "bent_pin"] = "integral_arm",
    tap_arm_width_mm: float | None = None,
    tap_arm_thickness_mm: float | None = None,
    tap_wall_clearance_mm: float | None = None,
    feedthrough_pin_radius_mm: float | None = None,
    z0_port_ohm: float = 50.0,
    er: float = 1.0,
) -> float:
    """Unified coaxial direct-tap external ``Q_e(h_tap)`` including radial arm & vertical jog inductance."""
    qe_val, _, _ = _compute_coaxial_direct_tap_terms(
        h_tap_mm,
        center_freq_mhz=center_freq_mhz,
        outer_diameter_mm=outer_diameter_mm,
        inner_diameter_mm=inner_diameter_mm,
        cross_section=cross_section,
        cavity_corner_radius_mm=cavity_corner_radius_mm,
        post_cross_section=post_cross_section,
        post_style=post_style,
        rod_length_mm=rod_length_mm,
        port_face=port_face,
        port_height_mm=port_height_mm,
        tap_connection_style=tap_connection_style,
        tap_arm_width_mm=tap_arm_width_mm,
        tap_arm_thickness_mm=tap_arm_thickness_mm,
        tap_wall_clearance_mm=tap_wall_clearance_mm,
        feedthrough_pin_radius_mm=feedthrough_pin_radius_mm,
        z0_port_ohm=z0_port_ohm,
        er=er,
    )
    return qe_val


def solve_coaxial_direct_tap_height_mm(
    target_qe: float,
    *,
    center_freq_mhz: float = 2400.0,
    outer_diameter_mm: float = 24.0,
    inner_diameter_mm: float = 6.68,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal[
        "straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"
    ] = "straight_rod",
    rod_length_mm: float = 25.0,
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall",
    port_height_mm: float | None = None,
    tap_connection_style: Literal["integral_arm", "bent_pin"] = "integral_arm",
    tap_arm_width_mm: float | None = None,
    tap_arm_thickness_mm: float | None = None,
    tap_wall_clearance_mm: float | None = None,
    feedthrough_pin_radius_mm: float | None = None,
    z0_port_ohm: float = 50.0,
    er: float = 1.0,
    min_tap_mm: float | None = None,
    max_tap_mm: float | None = None,
) -> float:
    """Invert ``compute_coaxial_direct_tap_qe(h_tap) == target_qe`` on the physical decreasing branch."""
    if target_qe <= 0.0:
        raise ValueError("target_qe must be positive.")

    f_hz = center_freq_mhz * 1e6
    qtr_wave_mm = (C0 / (4.0 * f_hz * math.sqrt(er))) * 1e3
    default_hi = min(0.85 * rod_length_mm, 0.92 * qtr_wave_mm)
    h_hi = float(max_tap_mm) if max_tap_mm is not None else default_hi
    h_hi = min(h_hi, 0.94 * qtr_wave_mm)
    default_lo = min(0.2 * max(h_hi, 0.12), max(0.08, 0.04 * max(h_hi, 0.12)))
    h_lo = float(min_tap_mm) if min_tap_mm is not None else default_lo
    if h_hi <= h_lo + 1e-6:
        return float(max(0.05, h_lo))

    def _eval_q(h_try: float) -> float:
        return compute_coaxial_direct_tap_qe(
            h_try,
            center_freq_mhz=center_freq_mhz,
            outer_diameter_mm=outer_diameter_mm,
            inner_diameter_mm=inner_diameter_mm,
            cross_section=cross_section,
            cavity_corner_radius_mm=cavity_corner_radius_mm,
            post_cross_section=post_cross_section,
            post_style=post_style,
            rod_length_mm=rod_length_mm,
            port_face=port_face,
            port_height_mm=port_height_mm,
            tap_connection_style=tap_connection_style,
            tap_arm_width_mm=tap_arm_width_mm,
            tap_arm_thickness_mm=tap_arm_thickness_mm,
            tap_wall_clearance_mm=tap_wall_clearance_mm,
            feedthrough_pin_radius_mm=feedthrough_pin_radius_mm,
            z0_port_ohm=z0_port_ohm,
            er=er,
        )

    dense_h = np.linspace(h_lo, h_hi, 97, dtype=np.float64)
    dense_q = np.array([_eval_q(float(x)) for x in dense_h], dtype=np.float64)
    idx_min = int(np.argmin(dense_q))
    if target_qe >= float(dense_q[0]):
        return float(h_lo)
    if target_qe <= float(dense_q[idx_min]):
        return float(dense_h[idx_min])
    for k in range(idx_min):
        if float(dense_q[k]) >= target_qe >= float(dense_q[k + 1]):
            return float(
                brentq(
                    lambda h: _eval_q(float(h)) - target_qe,
                    float(dense_h[k]),
                    float(dense_h[k + 1]),
                    xtol=1e-4,
                )
            )
    return float(dense_h[idx_min])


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
        qtr_wave_mm = (C0 / (4.0 * f_hz * math.sqrt(er))) * 1e3
        h_max = min(0.85 * rod_length_mm, 0.92 * qtr_wave_mm)
        if h_max <= 0.15:
            raise ValueError("Quarter-wave direct-tap sweep envelope is too small at this frequency.")
        h_min = min(0.2 * h_max, max(0.10, 0.04 * h_max))
        grid = np.linspace(h_min, h_max, 25, dtype=np.float64)

        def _terms_tap(h_mm: float, h_port_mm: float | None) -> tuple[float, float, float]:
            return _compute_coaxial_direct_tap_terms(
                h_mm,
                center_freq_mhz=center_freq_mhz,
                outer_diameter_mm=outer_diameter_mm,
                inner_diameter_mm=inner_diameter_mm,
                cross_section=cross_section,
                cavity_corner_radius_mm=cavity_corner_radius_mm,
                post_cross_section=post_cross_section,
                post_style=post_style,
                rod_length_mm=rod_length_mm,
                port_face=port_face,
                port_height_mm=h_port_mm,
                tap_connection_style=tap_connection_style,
                tap_arm_width_mm=tap_arm_width_mm,
                tap_arm_thickness_mm=tap_arm_thickness_mm,
                tap_wall_clearance_mm=tap_wall_clearance_mm,
                z0_port_ohm=z0_port_ohm,
                er=er,
            )

        qes = tuple(float(_terms_tap(float(x), eff_port_in)[0]) for x in grid)
        rec_in = solve_coaxial_direct_tap_height_mm(
            target_qe_in,
            center_freq_mhz=center_freq_mhz,
            outer_diameter_mm=outer_diameter_mm,
            inner_diameter_mm=inner_diameter_mm,
            cross_section=cross_section,
            cavity_corner_radius_mm=cavity_corner_radius_mm,
            post_cross_section=post_cross_section,
            post_style=post_style,
            rod_length_mm=rod_length_mm,
            port_face=port_face,
            port_height_mm=eff_port_in,
            tap_connection_style=tap_connection_style,
            tap_arm_width_mm=tap_arm_width_mm,
            tap_arm_thickness_mm=tap_arm_thickness_mm,
            tap_wall_clearance_mm=tap_wall_clearance_mm,
            z0_port_ohm=z0_port_ohm,
            er=er,
            min_tap_mm=h_min,
            max_tap_mm=h_max,
        )
        rec_out = solve_coaxial_direct_tap_height_mm(
            target_qe_out,
            center_freq_mhz=center_freq_mhz,
            outer_diameter_mm=outer_diameter_mm,
            inner_diameter_mm=inner_diameter_mm,
            cross_section=cross_section,
            cavity_corner_radius_mm=cavity_corner_radius_mm,
            post_cross_section=post_cross_section,
            post_style=post_style,
            rod_length_mm=rod_length_mm,
            port_face=port_face,
            port_height_mm=eff_port_out,
            tap_connection_style=tap_connection_style,
            tap_arm_width_mm=tap_arm_width_mm,
            tap_arm_thickness_mm=tap_arm_thickness_mm,
            tap_wall_clearance_mm=tap_wall_clearance_mm,
            z0_port_ohm=z0_port_ohm,
            er=er,
            min_tap_mm=h_min,
            max_tap_mm=h_max,
        )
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
            jog_inductance_nh_in=_terms_tap(rec_in, eff_port_in)[2],
            jog_inductance_nh_out=_terms_tap(rec_out, eff_port_out)[2],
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


def compute_coaxial_inductive_iris_k(
    iris_width_mm: float,
    *,
    cavity_width_mm: float = 24.0,
    cavity_height_mm: float = 32.0,
    rod_diameter_mm: float = 6.68,
    rod_length_mm: float = 26.0,
    iris_thickness_mm: float = 2.0,
    center_freq_mhz: float = 2400.0,
    er: float = 1.0,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float | None = None,
    iris_coupling_screw_depth_mm: float = 0.0,
    cross_coupling_style: str = "capacitive_probe",
) -> float:
    """Physics-based coaxial inductive coupling window model ``k_ij(w_iris)``.

    Accounts for:
    1. Bethe cubic magnetic aperture polarizability with coaxial azimuthal H-field corner
       roll-off ``(w/W)^3 / (1 + 0.12 * (w/W)^2)`` (strictly increasing in ``w_iris``).
    2. Thick-wall evanescent TE10 attenuation ``exp(-alpha_c * t_wall)`` through septum
       wall thickness ``t_wall``, where ``alpha_c = sqrt(max(0, (pi / w_iris)^2 - k0^2))``.
    3. Coaxial resonator magnetic stored-energy concentration ``ln(3.59112) / ln(b_eff / d_stem)``
       and combline E-H axial distribution ``0.76 + 0.24 * cos(theta0)`` (Maxwell scale-invariant).
    4. Cavity cross-section / corner fillet outer H-field factor, iris coupling screw E-shielding,
       and SIR / interdigital orientation modifiers.
    """
    w_cav = max(0.4, float(cavity_width_mm))
    h_cav = max(0.4, float(cavity_height_mm))
    d_rod = max(0.10, float(rod_diameter_mm))
    l_rod = max(0.15, float(rod_length_mm))
    w_iris = max(0.05, float(iris_width_mm))
    t_wall = max(0.0, float(iris_thickness_mm))
    f0_mhz = max(1.0, float(center_freq_mhz))
    er_eff = max(1.0, float(er))

    b_eff = effective_square_cavity_bore_mm(w_cav, cross_section, cavity_corner_radius_mm)
    eff_post_xs: Literal["circular", "square"] = (
        "square" if post_style == "t_shaped_sir" else post_cross_section
    )
    d_stem_eff = min(b_eff * 0.94, 1.08 * d_rod) if eff_post_xs == "square" else d_rod

    u = min(0.985, max(1e-4, w_iris / w_cav))
    c0_mm_per_mhz = C0 * 1e-3  # 299_792.458 mm * MHz
    k0_mm = (2.0 * math.pi * f0_mhz * math.sqrt(er_eff)) / c0_mm_per_mhz
    alpha_c = math.sqrt(max(0.0, (math.pi / w_iris) ** 2 - k0_mm * k0_mm))
    wall_atten = math.exp(-alpha_c * t_wall)

    p_mag = (u * u * u) / (1.0 + 0.12 * (u * u))
    f_rad = math.log(3.59112) / math.log(max(1.18, b_eff / max(0.10, d_stem_eff)))
    theta0 = min(1.53, max(0.30, k0_mm * l_rod))
    f_comb = 0.76 + 0.24 * math.cos(theta0)

    if cross_section == "circular":
        circ_factor = 0.94
    elif cavity_corner_radius_mm > 1e-4:
        rc_clamped = min(0.5 * w_cav, max(0.0, float(cavity_corner_radius_mm)))
        rc_frac = (2.0 * rc_clamped / w_cav) ** 2
        circ_factor = 1.0 - 0.06 * rc_frac
    else:
        circ_factor = 1.0

    screw_d = max(0.0, float(iris_coupling_screw_depth_mm))
    screw_ref_h = min(30.0, max(0.5, h_cav))
    screw_factor = 1.0 + 1.35 * (screw_d / screw_ref_h)

    interdigital_gain = 1.28 if cross_coupling_style == "interdigital_inline" else 1.0
    sir_factor = 1.0
    if cross_coupling_style != "interdigital_inline" and post_style in (
        "stepped_sir",
        "t_shaped_sir",
        "top_hat_disk",
    ):
        eff_hat_d = (
            float(top_hat_diameter_mm)
            if top_hat_diameter_mm is not None
            else d_rod * (1.48 if post_style in ("stepped_sir", "t_shaped_sir") else 1.65)
        )
        hat_excess = max(0.0, (eff_hat_d - d_rod) / w_cav)
        if post_style == "t_shaped_sir":
            hat_excess *= 0.72
        sq_mult = 1.12 if eff_post_xs == "square" else 1.0
        eta_e = min(0.45, 1.15 * hat_excess * sq_mult)
        if top_hat_thickness_mm is not None and float(top_hat_thickness_mm) > 0.0 and l_rod > 0.25:
            eta_e = min(0.48, eta_e * (0.90 + 0.35 * min(1.0, float(top_hat_thickness_mm) / l_rod)))
        shield = min(0.55, 3.3 * (screw_d / screw_ref_h))
        sir_factor = max(0.52, 1.0 - eta_e * (1.0 - shield))

    return (
        0.105
        * p_mag
        * wall_atten
        * f_rad
        * f_comb
        * circ_factor
        * screw_factor
        * interdigital_gain
        * sir_factor
    )


def solve_coaxial_iris_width_mm(
    target_k: float,
    *,
    cavity_width_mm: float = 24.0,
    cavity_height_mm: float = 32.0,
    rod_diameter_mm: float = 6.68,
    rod_length_mm: float = 26.0,
    iris_thickness_mm: float = 2.0,
    center_freq_mhz: float = 2400.0,
    er: float = 1.0,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float | None = None,
    iris_coupling_screw_depth_mm: float = 0.0,
    cross_coupling_style: str = "capacitive_probe",
    min_iris_mm: float | None = None,
    max_iris_mm: float | None = None,
) -> float:
    """Monotonically invert ``compute_coaxial_inductive_iris_k`` for iris aperture width (mm)."""
    w_cav = max(0.4, float(cavity_width_mm))
    w_lo = (
        float(min_iris_mm)
        if min_iris_mm is not None
        else min(1.5, max(0.30, w_cav * 0.12))
    )
    min_fin_mm = 0.20 if w_cav < 6.0 else 1.20
    default_hi = min(w_cav * 0.90, max(w_lo + 0.15, w_cav - min_fin_mm))
    w_hi = max(w_lo + 1e-4, float(max_iris_mm) if max_iris_mm is not None else default_hi)

    def _k_of_w(w_try: float) -> float:
        return compute_coaxial_inductive_iris_k(
            w_try,
            cavity_width_mm=w_cav,
            cavity_height_mm=cavity_height_mm,
            rod_diameter_mm=rod_diameter_mm,
            rod_length_mm=rod_length_mm,
            iris_thickness_mm=iris_thickness_mm,
            center_freq_mhz=center_freq_mhz,
            er=er,
            cross_section=cross_section,
            cavity_corner_radius_mm=cavity_corner_radius_mm,
            post_cross_section=post_cross_section,
            post_style=post_style,
            top_hat_diameter_mm=top_hat_diameter_mm,
            top_hat_thickness_mm=top_hat_thickness_mm,
            iris_coupling_screw_depth_mm=iris_coupling_screw_depth_mm,
            cross_coupling_style=cross_coupling_style,
        )

    k_tgt = max(1e-6, abs(float(target_k)))
    k_lo = _k_of_w(w_lo)
    if k_tgt <= k_lo:
        return float(w_lo)
    k_hi = _k_of_w(w_hi)
    if k_tgt >= k_hi:
        return float(w_hi)
    return float(brentq(lambda w_try: _k_of_w(w_try) - k_tgt, w_lo, w_hi, xtol=1e-4))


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
