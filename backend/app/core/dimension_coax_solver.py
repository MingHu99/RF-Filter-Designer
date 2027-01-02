"""Coaxial combline cavity dimensioning, cross-section geometry, and resonance solves.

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
    compute_coaxial_open_end_capacitance_f,
    compute_coaxial_open_end_fringe_capacitance_f,
    compute_straight_rod_top_capacitance_f,
    resolve_top_dielectric_loading,
)
from app.core.matrix import CouplingMatrix

C0 = 299_792_458.0  # Speed of light (m/s)
MU0 = 4.0e-7 * math.pi  # Vacuum permeability (H/m)
ETA0 = MU0 * C0  # Free-space wave impedance (~376.7303 ohm)

CONDUCTIVITY_S_PER_M: dict[str, float] = {
    "silver": 6.30e7,
    "copper": 5.80e7,
    "gold": 4.10e7,
    "aluminum": 3.54e7,
    "brass": 1.59e7,
}

SCREW_CONDUCTIVITY_S_PER_M: dict[str, float] = {
    **CONDUCTIVITY_S_PER_M,
    "invar_silver": 6.30e7,
    "stainless_steel": 1.10e6,
}

# Exact IEEE-754 first zeros of Bessel functions J_n and J'_n (avoids eager scipy.special import)
_P01_BESSEL = 2.4048255576957728  # J_0(x) = 0  (TM01)
_P01_PRIME_BESSEL = 3.8317059702075125  # J'_0(x) = 0 (TE01 / J_1 = 0)
_P11_PRIME_BESSEL = 1.8411837813406593  # J'_1(x) = 0 (TE11)
_P21_PRIME_BESSEL = 3.0542369282271404  # J'_2(x) = 0 (TE21)


def brentq(*args, **kwargs):  # type: ignore[no-untyped-def]
    from scipy.optimize import brentq as _brentq

    return _brentq(*args, **kwargs)


# ---------------------------------------------------------------------------
# 4. Coaxial Combline Cavity Resonator & Unloaded Q_u
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoaxialCavityResult:
    """Coaxial quarter-wave combline cavity dimensions, unloaded Q_u, and coupling targets."""

    center_freq_mhz: float
    bandwidth_mhz: float
    outer_diameter_mm: float
    inner_diameter_mm: float
    diameter_ratio_b_a: float
    z0_tem_ohm: float
    rod_length_mm: float
    cavity_height_mm: float
    tuning_gap_mm: float
    unloaded_q: float
    surface_resistance_ohm: float
    material: str
    external_qe_input: float
    external_qe_output: float
    coupling_bandwidths_mhz: tuple[tuple[str, float, float], ...]  # (pair, k_ij, BW_ij MHz)
    resonator_material: str = ""


_METRIC_SCREW_SERIES: tuple[tuple[float, str], ...] = (
    (4.0, "M4"),
    (3.0, "M3"),
    (2.5, "M2.5"),
    (2.0, "M2"),
    (1.6, "M1.6"),
    (1.2, "M1.2"),
    (1.0, "M1.0"),
    (0.8, "M0.8"),
)


def select_metric_screw_diameter_mm(
    center_freq_mhz: float,
    cavity_width_mm: float | None = None,
    rod_diameter_mm: float | None = None,
    hollow_bore_diameter_mm: float | None = None,
) -> tuple[float, str]:
    """Select standard RF engineering metric tuning/coupling screw (M4..M0.8) by frequency & envelope.

    Frequency bands (engineering reference):
      - f0 <  1800 MHz -> M4   (4.0 mm)
      - f0 <  4000 MHz -> M3   (3.0 mm)
      - f0 <  6000 MHz -> M2.5 (2.5 mm)
      - f0 <  9500 MHz -> M2   (2.0 mm)
      - f0 < 15000 MHz -> M1.6 (1.6 mm)
      - f0 < 28000 MHz -> M1.2 (1.2 mm)
      - f0 < 40000 MHz -> M1.0 (1.0 mm)
      - f0 >=40000 MHz -> M0.8 (0.8 mm)

    Automatically steps down along the metric series when cavity width, rod diameter, or hollow bore constrains envelope.
    """
    f0 = float(center_freq_mhz) if math.isfinite(center_freq_mhz) and center_freq_mhz > 0.0 else 2400.0
    if f0 < 1800.0:
        target_d = 4.0
    elif f0 < 4000.0:
        target_d = 3.0
    elif f0 < 6000.0:
        target_d = 2.5
    elif f0 < 9500.0:
        target_d = 2.0
    elif f0 < 15000.0:
        target_d = 1.6
    elif f0 < 28000.0:
        target_d = 1.2
    elif f0 < 40000.0:
        target_d = 1.0
    else:
        target_d = 0.8

    max_d = target_d
    if rod_diameter_mm is not None and math.isfinite(rod_diameter_mm) and rod_diameter_mm > 0.0:
        max_d = min(max_d, 0.78 * float(rod_diameter_mm))
    if cavity_width_mm is not None and math.isfinite(cavity_width_mm) and cavity_width_mm > 0.0:
        max_d = min(max_d, 0.42 * float(cavity_width_mm))
    if (
        hollow_bore_diameter_mm is not None
        and math.isfinite(hollow_bore_diameter_mm)
        and hollow_bore_diameter_mm > 1.2
    ):
        max_d = min(max_d, float(hollow_bore_diameter_mm) - 0.6)

    # Keep practical M1.2 workshop floor below 28 GHz; unlock M1.0 / M0.8 micro-screws for Ka/V-band mmWave
    series = _METRIC_SCREW_SERIES if f0 >= 28000.0 else _METRIC_SCREW_SERIES[:-2]
    for d_mm, label in series:
        if d_mm <= max_d + 1e-6:
            return (d_mm, label)
    return series[-1]


def select_iris_screw_diameter_mm(
    center_freq_mhz: float,
    iris_width_mm: float,
    cavity_width_mm: float | None = None,
    iris_thickness_mm: float | None = None,
    tuning_screw_diameter_mm: float | None = None,
    min_ligament_mm: float = 0.85,
) -> tuple[float, str]:
    """Recommend a standard metric coupling screw honoring aperture clearance and lid anti-breakthrough ligament.

    Engineering reference helper (used for UI DFM / 1-click recommendation; never forcibly overrides user setup).
    """
    f0 = float(center_freq_mhz) if math.isfinite(center_freq_mhz) and center_freq_mhz > 0.0 else 2400.0
    base_d, _ = select_metric_screw_diameter_mm(center_freq_mhz, cavity_width_mm=cavity_width_mm)
    max_d = base_d
    if math.isfinite(iris_width_mm) and iris_width_mm > 0.0:
        max_d = min(max_d, 0.68 * float(iris_width_mm))
    if (
        cavity_width_mm is not None
        and math.isfinite(cavity_width_mm)
        and cavity_width_mm > 0.0
        and tuning_screw_diameter_mm is not None
        and math.isfinite(tuning_screw_diameter_mm)
        and tuning_screw_diameter_mm > 0.0
    ):
        t_iris = float(iris_thickness_mm) if (iris_thickness_mm is not None and math.isfinite(iris_thickness_mm) and iris_thickness_mm > 0.0) else 2.0
        pitch_mm = 0.5 * (float(cavity_width_mm) + t_iris)
        # Match CAD lid through-bore radius: r_bore(d) = (0.5 * d) / cos(pi/16) + 0.02
        inv_cos16 = 1.0 / math.cos(math.pi / 16.0)
        r_bore_tune = 0.5 * float(tuning_screw_diameter_mm) * inv_cos16 + 0.02
        max_r_bore_iris = pitch_mm - float(min_ligament_mm) - r_bore_tune
        max_d_lig = 2.0 * max(0.0, max_r_bore_iris - 0.02) * math.cos(math.pi / 16.0)
        max_d = min(max_d, max_d_lig)
    # Keep practical M1.2 workshop floor below 28 GHz; unlock M1.0 / M0.8 micro-screws for Ka/V-band mmWave
    series = _METRIC_SCREW_SERIES if f0 >= 28000.0 else _METRIC_SCREW_SERIES[:-2]
    for d_mm, label in series:
        if d_mm <= max_d + 1e-6:
            return (d_mm, label)
    return series[-1]


# Standard ISO metric coarse thread pitch table (diameter_mm -> (label, pitch_mm))
_METRIC_THREAD_PITCHES: tuple[tuple[float, str, float], ...] = (
    (0.8, "M0.8", 0.20),
    (1.0, "M1.0", 0.25),
    (1.2, "M1.2", 0.25),
    (1.4, "M1.4", 0.30),
    (1.6, "M1.6", 0.35),
    (2.0, "M2", 0.40),
    (2.5, "M2.5", 0.45),
    (3.0, "M3", 0.50),
    (4.0, "M4", 0.70),
    (5.0, "M5", 0.80),
    (6.0, "M6", 1.00),
)


def metric_screw_pitch_mm(diameter_mm: float) -> tuple[str, float]:
    """Return ISO metric screw designation and coarse thread pitch (mm/turn) for a given diameter."""
    d = float(diameter_mm)
    if not math.isfinite(d) or d <= 0.0:
        return ("M3", 0.50)
    nearest = min(_METRIC_THREAD_PITCHES, key=lambda row: abs(row[0] - d))
    if abs(nearest[0] - d) <= 0.12:
        return (nearest[1], nearest[2])
    # Fallback smooth approximation for custom non-standard screw diameters
    est_pitch = round(max(0.20, min(1.25, 0.155 * d + 0.06)), 2)
    return (f"M{d:g}", est_pitch)


def dimension_coaxial_cavity(
    cm: CouplingMatrix,
    center_freq_mhz: float = 2400.0,
    bandwidth_mhz: float = 100.0,
    outer_diameter_mm: float = 24.0,
    inner_diameter_mm: float | None = None,
    electrical_length_deg: float = 72.0,
    material: str = "silver",
    er: float = 1.0,
    resonator_material: str | None = None,
) -> CoaxialCavityResult:
    """Analytical coaxial combline cavity dimensioning and unloaded Q_u calculation.

    Optimal unloaded Q_u for a TEM coaxial resonator occurs at b/a ≈ 3.5911 (Z0 ≈ 76.7 ohm).
    For a combline resonator with rod electrical length theta0 (< 90 deg, typically 65-80 deg),
    the required loading capacitance is C_L = cot(theta0) / (2*pi*f0*Z0).
    """
    if not (math.isfinite(center_freq_mhz) and center_freq_mhz > 0.0):
        raise ValueError("center_freq_mhz must be finite and positive.")
    if not (math.isfinite(bandwidth_mhz) and bandwidth_mhz > 0.0):
        raise ValueError("bandwidth_mhz must be finite and positive.")
    if not (math.isfinite(outer_diameter_mm) and outer_diameter_mm > 0.0):
        raise ValueError("outer_diameter_mm must be finite and positive.")
    if not (math.isfinite(er) and er >= 1.0):
        raise ValueError("er must be finite and >= 1.0.")
    if not (math.isfinite(electrical_length_deg) and 30.0 <= electrical_length_deg <= 89.5):
        raise ValueError("electrical_length_deg must be finite and in [30, 89.5] degrees.")
    sigma = CONDUCTIVITY_S_PER_M.get(material.lower())
    if sigma is None:
        raise ValueError(f"Unsupported material '{material}'. Choose from {list(CONDUCTIVITY_S_PER_M)}.")
    res_mat_key = (resonator_material or material).lower()
    sigma_post = CONDUCTIVITY_S_PER_M.get(res_mat_key)
    if sigma_post is None:
        raise ValueError(
            f"Unsupported resonator_material '{resonator_material}'. Choose from {list(CONDUCTIVITY_S_PER_M)}."
        )

    b_mm = outer_diameter_mm
    a_mm = (b_mm / 3.59112) if inner_diameter_mm is None else inner_diameter_mm
    if not (math.isfinite(a_mm) and 0.0 < a_mm < b_mm):
        raise ValueError("inner_diameter_mm must be finite and satisfy 0 < inner_diameter_mm < outer_diameter_mm.")

    ratio = b_mm / a_mm
    z0_tem = (ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(ratio)

    f_hz = center_freq_mhz * 1e6
    lambda_mm = (C0 / (f_hz * math.sqrt(er))) * 1e3
    rod_length_mm = lambda_mm * (electrical_length_deg / 360.0)

    # Exact inversion of unified open-end capacitance C_open(b, a, g) = cot(theta0)/(w0*Z0)
    theta_rad = math.radians(electrical_length_deg)
    c_load_f = (1.0 / math.tan(theta_rad)) / (2.0 * math.pi * f_hz * z0_tem)
    rod_area_m2 = math.pi * ((0.5 * a_mm * 1e-3) ** 2)
    rod_perim_m = math.pi * (a_mm * 1e-3)
    g_min_mm = 0.25
    g_max_mm = max(2.0 * b_mm, 0.5 * lambda_mm)
    c_at_gmin = compute_coaxial_open_end_capacitance_f(
        top_area_m2=rod_area_m2,
        perimeter_m=rod_perim_m,
        outer_diameter_mm=b_mm,
        eff_inner_span_mm=a_mm,
        gap_mm=g_min_mm,
        er_bg=er,
    )
    c_at_gmax = compute_coaxial_open_end_capacitance_f(
        top_area_m2=rod_area_m2,
        perimeter_m=rod_perim_m,
        outer_diameter_mm=b_mm,
        eff_inner_span_mm=a_mm,
        gap_mm=g_max_mm,
        er_bg=er,
    )
    if c_at_gmax < c_load_f < c_at_gmin:
        gap_mm = float(
            brentq(
                lambda g_try: compute_coaxial_open_end_capacitance_f(
                    top_area_m2=rod_area_m2,
                    perimeter_m=rod_perim_m,
                    outer_diameter_mm=b_mm,
                    eff_inner_span_mm=a_mm,
                    gap_mm=g_try,
                    er_bg=er,
                )
                - c_load_f,
                g_min_mm,
                g_max_mm,
                xtol=1e-5,
            )
        )
    else:
        # When physical min gap (0.25 mm) or infinite-lid open-end Somlo capacitance bounds C_L,
        # clamp gap_mm and re-solve rod_length_mm via the exact combline eigenmode equation so
        # the returned cavity genuinely resonates at f0.
        gap_mm = g_min_mm if c_load_f >= c_at_gmin else min(0.5 * b_mm, g_max_mm)
        l_lo = max(0.25, 0.05 * lambda_mm)
        l_hi = max(l_lo + 1.0, 0.25 * lambda_mm * 1.02)

        def _err_clamped(l_try: float) -> float:
            f1_try, _ = _solve_combline_resonance_mhz(
                l_try,
                a_mm,
                z0_tem,
                gap_mm,
                er,
                outer_diameter_mm=b_mm,
            )
            return f1_try - center_freq_mhz

        e_lo = _err_clamped(l_lo)
        e_hi = _err_clamped(l_hi)
        if e_lo * e_hi > 0.0:
            raise ValueError(
                f"Target f0={center_freq_mhz:.1f} MHz is unachievable at minimum tuning gap 0.25 mm "
                f"for outer_diameter_mm={b_mm:.2f} mm, inner_diameter_mm={a_mm:.2f} mm."
            )
        rod_length_mm = float(brentq(_err_clamped, l_lo, l_hi, xtol=1e-4))
        theta_rad = (2.0 * math.pi * f_hz * math.sqrt(er) / C0) * (rod_length_mm * 1e-3)
    cavity_height_mm = rod_length_mm + gap_mm

    # Exact shortened-TEM combline coaxial cavity unloaded Q_u (Hunter / Pozar),
    # supporting separate housing (outer/end walls) and resonator post surface resistances:
    rs_housing = math.sqrt(math.pi * f_hz * MU0 / sigma)
    rs_post = math.sqrt(math.pi * f_hz * MU0 / sigma_post)
    rs = rs_housing
    b_m = 0.5 * b_mm * 1e-3
    a_m = 0.5 * a_mm * 1e-3
    beta_0 = 2.0 * math.pi * f_hz * math.sqrt(er) / C0
    f_theta = theta_rad + 0.5 * math.sin(2.0 * theta_rad)
    q_u = (
        (ETA0 / math.sqrt(er))
        * (f_theta * math.log(ratio))
        / (2.0 * rs_housing * math.log(ratio) + (f_theta / beta_0) * (rs_post / a_m + rs_housing / b_m))
    )
    # Practical machining/plating derating factor (0.85) is NOT hidden; report ideal theoretical Q_u

    fbw = bandwidth_mhz / center_freq_mhz
    if not (math.isfinite(fbw) and fbw > 0.0):
        raise ValueError("Fractional bandwidth must be finite and positive.")
    m = cm.matrix
    n = cm.order
    with np.errstate(over="ignore", invalid="ignore"):
        ms_norm_sq = float(np.dot(m[0, 1 : n + 1], m[0, 1 : n + 1]))
        ml_norm_sq = float(np.dot(m[n + 1, 1 : n + 1], m[n + 1, 1 : n + 1]))
    if not (
        math.isfinite(ms_norm_sq)
        and math.isfinite(ml_norm_sq)
        and ms_norm_sq > 1e-12
        and ml_norm_sq > 1e-12
    ):
        raise ValueError(
            "Coaxial cavity dimensioning requires finite, non-zero input (S) and output (L) port couplings."
        )
    denom_in = fbw * ms_norm_sq
    denom_out = fbw * ml_norm_sq
    if not (math.isfinite(denom_in) and math.isfinite(denom_out) and denom_in > 0.0 and denom_out > 0.0):
        raise ValueError("Coaxial external Qe overflow/underflow: port coupling or bandwidth is out of range.")
    qe_in = 1.0 / denom_in
    qe_out = 1.0 / denom_out
    if not (math.isfinite(qe_in) and math.isfinite(qe_out) and qe_in > 0.0 and qe_out > 0.0):
        raise ValueError("Coaxial external Qe must be finite and positive.")

    couplings: list[tuple[str, float, float]] = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            mij = float(m[i, j])
            if abs(mij) > 1e-6:
                couplings.append((f"M{i},{j}", mij * fbw, mij * bandwidth_mhz))

    return CoaxialCavityResult(
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        outer_diameter_mm=b_mm,
        inner_diameter_mm=a_mm,
        diameter_ratio_b_a=ratio,
        z0_tem_ohm=z0_tem,
        rod_length_mm=rod_length_mm,
        cavity_height_mm=cavity_height_mm,
        tuning_gap_mm=gap_mm,
        unloaded_q=q_u,
        surface_resistance_ohm=rs,
        material=material.lower(),
        external_qe_input=qe_in,
        external_qe_output=qe_out,
        coupling_bandwidths_mhz=tuple(couplings),
        resonator_material=res_mat_key,
    )


@dataclass(frozen=True)
class CoaxialMiniaturizeSolveResult:
    """Coaxial rod-length & optional cavity-height miniaturization solve result."""

    rod_length_mm: float
    cavity_height_mm: float
    top_gap_mm: float
    residual_air_gap_mm: float
    achieved_f0_mhz: float
    solve_mode: Literal["fixed_height", "fixed_gap_miniaturize"]
    baseline_air_rod_length_mm: float
    baseline_air_cavity_height_mm: float
    rod_reduction_mm: float
    rod_reduction_pct: float
    height_reduction_mm: float
    height_reduction_pct: float
    volume_reduction_pct: float
    top_diel_od_mm: float | None = None
    top_diel_id_mm: float | None = None
    top_diel_thickness_mm: float | None = None
    warnings: tuple[str, ...] = ()


def _validate_coaxial_cross_section_clearance(
    outer_diameter_mm: float,
    inner_diameter_mm: float,
    cross_section: Literal["square", "circular"],
    post_cross_section: Literal["circular", "square"],
    cavity_corner_radius_mm: float = 0.0,
    post_style: str = "straight_rod",
    top_hat_diameter_mm: float | None = None,
) -> None:
    """Validate radial clearance, including square/T-SIR post corners inside circular or filleted-square cavities."""
    if not (0.0 < inner_diameter_mm < outer_diameter_mm):
        raise ValueError("Require 0 < inner_diameter_mm < outer_diameter_mm.")
    rad_clr = 0.20 if outer_diameter_mm < 5.0 else 0.5
    eff_post_xs: Literal["circular", "square"] = (
        "square" if post_style == "t_shaped_sir" else post_cross_section
    )
    y_span = (
        max(inner_diameter_mm, float(top_hat_diameter_mm))
        if (post_style == "t_shaped_sir" and top_hat_diameter_mm is not None)
        else inner_diameter_mm
    )
    if cross_section == "circular" and eff_post_xs == "square":
        diag_mm = math.hypot(inner_diameter_mm, y_span)
        if diag_mm >= outer_diameter_mm - rad_clr:
            raise ValueError(
                f"Square/rectangular post diagonal ({diag_mm:.2f} mm for {inner_diameter_mm:.2f}x{y_span:.2f} mm) "
                f"exceeds circular cavity bore clearance ({outer_diameter_mm - rad_clr:.2f} mm)."
            )
    elif cross_section == "square" and eff_post_xs == "square" and cavity_corner_radius_mm > 1e-4:
        max_sq_w = outer_diameter_mm - (2.0 - math.sqrt(2.0)) * float(cavity_corner_radius_mm) - rad_clr
        if inner_diameter_mm >= max_sq_w:
            raise ValueError(
                f"Square post width ({inner_diameter_mm:.2f} mm) interferes with square cavity corner fillet "
                f"R={cavity_corner_radius_mm:.2f} mm (max allowed {max_sq_w:.2f} mm)."
            )
        if post_style == "t_shaped_sir" and y_span > inner_diameter_mm + 1e-6:
            if y_span >= outer_diameter_mm - rad_clr:
                raise ValueError(
                    f"T-SIR head span ({y_span:.2f} mm) exceeds cavity bore clearance "
                    f"({outer_diameter_mm - rad_clr:.2f} mm)."
                )
            rc = min(0.5 * outer_diameter_mm, float(cavity_corner_radius_mm))
            flat_half = 0.5 * outer_diameter_mm - rc
            dx = max(0.0, 0.5 * inner_diameter_mm - flat_half)
            dy = max(0.0, 0.5 * y_span - flat_half)
            if dx > 0.0 and dy > 0.0 and math.hypot(dx, dy) >= max(0.05, rc - 0.5 * rad_clr):
                raise ValueError(
                    f"T-SIR head ({inner_diameter_mm:.2f}x{y_span:.2f} mm) interferes with "
                    f"square cavity corner fillet R={cavity_corner_radius_mm:.2f} mm."
                )


def effective_square_cavity_bore_mm(
    outer_diameter_mm: float,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
) -> float:
    """Conformal-mapping equivalent circular bore diameter accounting for square CNC corner fillets."""
    if cross_section != "square":
        return float(outer_diameter_mm)
    w = float(outer_diameter_mm)
    rc = max(0.0, min(0.5 * w, float(cavity_corner_radius_mm)))
    frac = (2.0 * rc / w) ** 2 if w > 0.0 else 0.0
    return w * (1.079 - 0.079 * frac)


def _effective_coaxial_inner_mm(
    inner_diameter_mm: float,
    eff_outer_mm: float,
    post_cross_section: Literal["circular", "square"],
) -> float:
    """Conformal-mapping equivalent circular diameter for square inner conductor (1.18034 * a)."""
    if post_cross_section == "square":
        return min(eff_outer_mm * 0.94, 1.18034 * inner_diameter_mm)
    return inner_diameter_mm


def _resolve_hollow_bore_depth_mm(
    rod_length_mm: float,
    hollow_bore_depth_mm: float | None,
    *,
    strict: bool = True,
) -> float:
    """Resolve open-top hollow bore depth leaving a machined solid bottom base."""
    is_mmw = rod_length_mm < 2.5
    min_b = 0.15 if is_mmw else 0.5
    base_clr = 0.20 if is_mmw else 0.8
    if hollow_bore_depth_mm is None:
        return max(min_b, min(rod_length_mm - (0.25 if is_mmw else 1.5), 0.6 * rod_length_mm))
    val = float(hollow_bore_depth_mm)
    if strict and not (min_b <= val <= rod_length_mm - base_clr + 1e-9):
        raise ValueError(
            f"hollow_bore_depth_mm ({val:.2f} mm) must be within [{min_b:.2f}, {rod_length_mm - base_clr:.2f}] mm "
            f"to preserve a solid bottom base (>= {base_clr:.2f} mm)."
        )
    return max(min_b, min(rod_length_mm - base_clr, val))


def _solve_combline_resonance_mhz(
    rod_length_mm: float,
    inner_diameter_mm: float,
    z0_tem_ohm: float,
    gap_mm: float,
    er: float,
    *,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    outer_diameter_mm: float = 24.0,
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float = 3.0,
    hollow_bore_diameter_mm: float | None = None,
    hollow_bore_depth_mm: float | None = None,
    tuning_screw_diameter_mm: float = 3.0,
    tuning_screw_depth_mm: float = 0.0,
    top_diel: TopDielectricRingSpec | None = None,
    cavity_width_mm: float | None = None,
) -> tuple[float, float]:
    """Solve exact combline / loaded coaxial transcendental equation for f_res and 1st spurious."""
    eps0 = 8.854187817e-12
    l_m = rod_length_mm * 1e-3
    a_m = 0.5 * inner_diameter_mm * 1e-3
    side_m = inner_diameter_mm * 1e-3
    g_m = max(gap_mm, 0.08) * 1e-3
    v_p = C0 / math.sqrt(er)
    is_sq = (post_cross_section == "square") or (post_style == "t_shaped_sir")
    resolved_diel = (
        resolve_top_dielectric_loading(
            top_diel,
            cavity_width_mm=cavity_width_mm if cavity_width_mm is not None else outer_diameter_mm,
            rod_diameter_mm=inner_diameter_mm,
            top_gap_mm=gap_mm,
            cavity_height_mm=rod_length_mm + gap_mm,
            er_bg=er,
            post_style=post_style,
            post_cross_section="square" if is_sq else "circular",
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            tuning_screw_depth_mm=tuning_screw_depth_mm,
            strict_gap=True,
        )
        if (top_diel is not None and top_diel.enabled)
        else None
    )

    # Compute effective loading capacitance C_load and electrical-length scaling per post style.
    # `gap_mm` is the true post-top-to-lid gap (H - L); for solid-top posts, tuning screw
    # protrusion `tuning_screw_depth_mm` adds localized capacitance over only the screw tip area
    # A_screw = pi * r_screw^2 with 3D finite-tip gap regularization (g_s + 0.25*r_s) and modest
    # lid-shielded sidewall fringing (never scaled by post 1/rz).
    def _screw_tip_delta_cap(top_area_m2: float) -> float:
        d_m = max(0.0, float(tuning_screw_depth_mm)) * 1e-3
        if d_m <= 0.0:
            return 0.0
        r_s = max(0.1e-3, 0.5 * float(tuning_screw_diameter_mm) * 1e-3)
        a_screw = math.pi * r_s * r_s
        # When screw face exceeds resonator top (e.g. mmWave M1.0 over 0.52x0.80 mm T-SIR),
        # capture the fringing halo via geometric mean capped at 1.35 * top_area.
        a_s = (
            min(max(top_area_m2, math.sqrt(top_area_m2 * a_screw)), 1.35 * top_area_m2)
            if a_screw > top_area_m2
            else a_screw
        )
        g_s = max(0.08e-3, g_m - d_m)
        g_eff = g_s + 0.20 * r_s
        g_m_eff = g_m + 0.20 * r_s
        return (
            eps0
            * er
            * (
                a_s * max(0.0, (1.0 / g_eff) - (1.0 / g_m_eff))
                + 0.85 * r_s * math.log(1.0 + 2.0 * d_m / (g_eff + 0.5 * r_s))
            )
        )

    if post_style == "top_hat_disk":
        d_hat = max(
            inner_diameter_mm * 1.1,
            min(outer_diameter_mm * 0.85, top_hat_diameter_mm or inner_diameter_mm * 1.65),
        )
        r_hat = 0.5 * d_hat * 1e-3
        hat_area = (d_hat * 1e-3) ** 2 if is_sq else (math.pi * r_hat * r_hat)
        hat_perim = (4.0 * d_hat * 1e-3) if is_sq else (2.0 * math.pi * r_hat)
        d_hat_eq = min(outer_diameter_mm * 0.94, 1.18034 * d_hat) if is_sq else d_hat
        # Unified top-end disk capacitance + finite-thickness rim-to-sidewall shunt loading
        c_load = (
            compute_coaxial_open_end_capacitance_f(
                top_area_m2=hat_area,
                perimeter_m=hat_perim,
                outer_diameter_mm=outer_diameter_mm,
                eff_inner_span_mm=d_hat_eq,
                gap_mm=gap_mm,
                er_bg=er,
            )
            + _screw_tip_delta_cap(hat_area)
        )
        r_hat_eff = (0.59017 * d_hat * 1e-3) if is_sq else r_hat
        rim_gap_m = max(0.3e-3, 0.5 * outer_diameter_mm * 1e-3 - r_hat_eff)
        min_hat_t = 0.12 if rod_length_mm < 2.5 else 0.5
        c_load += 1.25 * math.pi * eps0 * er * (max(top_hat_thickness_mm, min_hat_t) * 1e-3) / math.log(
            (r_hat_eff + rim_gap_m) / max(r_hat_eff, 1e-6)
        )
        spur_shift = 1.08
    elif post_style == "hollow_post":
        min_wall = 0.20 if inner_diameter_mm < 1.5 else 0.50
        min_bore = 0.12 if inner_diameter_mm < 1.5 else 0.50
        max_bore = max(min_bore, min(inner_diameter_mm * 0.85, inner_diameter_mm - min_wall))
        raw_bore = (
            float(hollow_bore_diameter_mm)
            if hollow_bore_diameter_mm is not None
            else inner_diameter_mm * 0.62
        )
        d_bore = max(min_bore, min(max_bore, raw_bore))
        r_outer = a_m
        r_bore = 0.5 * d_bore * 1e-3
        screw_clr = 0.12 if inner_diameter_mm < 1.5 else 0.30
        r_screw = 0.5 * min(tuning_screw_diameter_mm, max(0.08, d_bore - screw_clr)) * 1e-3
        eff_bore_depth = _resolve_hollow_bore_depth_mm(rod_length_mm, hollow_bore_depth_mm, strict=False)
        outer_area = (side_m * side_m) if is_sq else (math.pi * r_outer * r_outer)
        outer_perim = (4.0 * side_m) if is_sq else (2.0 * math.pi * r_outer)
        eff_in_span = _effective_coaxial_inner_mm(
            inner_diameter_mm, outer_diameter_mm, "square" if is_sq else "circular"
        )
        s_wall_m = max(1e-6, 0.5 * max(0.02 * outer_diameter_mm, outer_diameter_mm - eff_in_span) * 1e-3)
        bore_area = math.pi * r_bore * r_bore
        # Annular (or square-minus-circle) top rim parallel-plate + unified outer radial fringing + recessed floor
        annulus_area = max(outer_area - bore_area, 0.15 * outer_area)
        g_recess_m = g_m + (eff_bore_depth * 1e-3) * (1.0 + 0.45 * eff_bore_depth / max(d_bore, 0.15))
        c_outer_fringe = compute_coaxial_open_end_fringe_capacitance_f(
            perimeter_m=outer_perim,
            radial_wall_clearance_m=s_wall_m,
            gap_m=g_m,
            er_bg=er,
        )
        c_load = eps0 * er * annulus_area / g_m + c_outer_fringe + 1.15 * eps0 * er * bore_area / g_recess_m
        # Overlap depth inside open top bore when tuning screw plunges toward/into bore
        if tuning_screw_depth_mm > 0.0:
            overlap_mm = min(
                eff_bore_depth,
                max(0.0, tuning_screw_depth_mm - 0.35 * gap_mm) + min(0.8, tuning_screw_depth_mm),
            )
            c_bore = (
                2.0
                * math.pi
                * eps0
                * er
                * (overlap_mm * 1e-3)
                / max(math.log(r_bore / max(r_screw, 1e-6)), 0.12)
            )
            c_load += c_bore
        spur_shift = 1.04
    elif post_style == "stepped_sir":
        d_hat = max(
            inner_diameter_mm * 1.15,
            min(outer_diameter_mm * 0.82, top_hat_diameter_mm or inner_diameter_mm * 1.48),
        )
        r_hat = 0.5 * d_hat * 1e-3
        hat_area = (d_hat * 1e-3) ** 2 if is_sq else (math.pi * r_hat * r_hat)
        d_hat_eq = min(outer_diameter_mm * 0.94, 1.18034 * d_hat) if is_sq else d_hat
        # Stepped-impedance ratio R_Z = Z2 / Z1 < 1 & upper section ratio alpha = h_upper / L
        z1 = max(z0_tem_ohm, 5.0)
        z2 = (ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(
            max(outer_diameter_mm / d_hat_eq, 1.12)
        )
        rz = min(0.95, max(0.25, z2 / z1))
        h_upper_mm = min(
            max(0.12, top_hat_thickness_mm if top_hat_thickness_mm > 0.0 else 0.42 * rod_length_mm),
            max(0.12, rod_length_mm - 0.15),
        )
        alpha = min(0.85, max(0.05, h_upper_mm / max(rod_length_mm, 0.25)))
        # Excess sidewall capacitance (C2' - C1')*h_upper = (1 - rz)*c_step_wall over uniform Z1 stem
        rim_gap_m = max(0.5 * (outer_diameter_mm - d_hat_eq) * 1e-3, 0.25e-3)
        c_step_wall = (
            2.0 * math.pi * eps0 * er * (h_upper_mm * 1e-3)
            / max(math.log((r_hat + rim_gap_m) / max(r_hat, 1e-6)), 0.12)
        )
        step_load_scale = 0.82 + 0.45 * alpha  # ~1.01 at alpha=0.42 (HFSS-calibrated 20mm & 49.64 GHz SIR)
        c_load = (
            (1.35 * step_load_scale / rz) * eps0 * er * hat_area / g_m
            + 0.35 * c_step_wall
            + _screw_tip_delta_cap(hat_area)
        )
        # Spurious push peaks around alpha ~ 0.45-0.55 (classic SIR optimum)
        spur_alpha_eff = max(0.35, 1.0 - 1.4 * abs(alpha - 0.48))
        spur_shift = 1.0 + 0.45 * (1.0 - rz) * spur_alpha_eff
    elif post_style == "t_shaped_sir":
        # 2.5D T-Shaped SIR (perpendicular-to-channel T-bar + 2-pass Wire-EDM / ZX split side cover):
        # Stem is rod_d × rod_d; upper T-bar flares perpendicular to channel along Y (rod_d × d_hat, zero X-overhang).
        d_hat = max(
            inner_diameter_mm * 1.15,
            min(outer_diameter_mm * 0.85, top_hat_diameter_mm or inner_diameter_mm * 1.48),
        )
        w_y = inner_diameter_mm
        hat_area = (d_hat * 1e-3) * (w_y * 1e-3)
        hat_perim = 2.0 * (d_hat + w_y) * 1e-3
        d_rect_avg = 0.5 * (d_hat + w_y)
        d_hat_eq = min(outer_diameter_mm * 0.94, 1.18034 * d_rect_avg)
        z1 = max(z0_tem_ohm, 5.0)
        z2 = (ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(
            max(outer_diameter_mm / d_hat_eq, 1.12)
        )
        rz = min(0.97, max(0.30, z2 / z1))
        h_upper_mm = min(
            max(0.12, top_hat_thickness_mm if top_hat_thickness_mm > 0.0 else 0.42 * rod_length_mm),
            max(0.12, rod_length_mm - 0.15),
        )
        alpha = min(0.85, max(0.05, h_upper_mm / max(rod_length_mm, 0.25)))
        r_t_eff = 0.5 * d_rect_avg * 1e-3
        rim_gap_m = max(0.5 * (outer_diameter_mm - d_hat_eq) * 1e-3, 0.25e-3)
        c_step_wall = (
            math.pi * eps0 * er * (h_upper_mm * 1e-3)
            / max(math.log((r_t_eff + rim_gap_m) / max(r_t_eff, 1e-6)), 0.12)
        )
        # Two vertical Y-wing faces (rod_d × h_upper) facing the close cavity sidewalls at gap_y = 0.5*(cav_w - d_hat)
        gap_y_m = max(0.5 * (outer_diameter_mm - d_hat) * 1e-3, 0.12e-3)
        c_y_wings = 2.0 * eps0 * er * (w_y * 1e-3 * h_upper_mm * 1e-3) / gap_y_m
        c_hat_open = compute_coaxial_open_end_capacitance_f(
            top_area_m2=hat_area,
            perimeter_m=hat_perim,
            outer_diameter_mm=outer_diameter_mm,
            eff_inner_span_mm=d_hat_eq,
            gap_mm=gap_mm,
            er_bg=er,
        )
        sir_open_ref = rz + 0.65 * (1.0 - rz)
        c_load = (
            sir_open_ref * c_hat_open
            + (1.0 - rz) * (0.50 * c_step_wall + 0.90 * c_y_wings)
            + _screw_tip_delta_cap(hat_area)
        )
        spur_alpha_eff = max(0.35, 1.0 - 1.4 * abs(alpha - 0.48))
        spur_shift = 1.0 + 0.42 * (1.0 - rz) * spur_alpha_eff
    else:
        top_area = (side_m * side_m) if is_sq else (math.pi * a_m * a_m)
        if not is_sq:
            c_top_f, _, _ = compute_straight_rod_top_capacitance_f(
                rod_diameter_mm=inner_diameter_mm,
                gap_mm=gap_mm,
                er_bg=er,
                resolved_diel=resolved_diel,
                outer_diameter_mm=outer_diameter_mm,
            )
            c_load = c_top_f + _screw_tip_delta_cap(top_area)
        else:
            sq_perim_m = 4.0 * side_m
            eff_sq_span_mm = _effective_coaxial_inner_mm(inner_diameter_mm, outer_diameter_mm, "square")
            c_top_sq = compute_coaxial_open_end_capacitance_f(
                top_area_m2=top_area,
                perimeter_m=sq_perim_m,
                outer_diameter_mm=outer_diameter_mm,
                eff_inner_span_mm=eff_sq_span_mm,
                gap_mm=gap_mm,
                er_bg=er,
            )
            c_load = c_top_sq + _screw_tip_delta_cap(top_area)
        spur_shift = 1.0

    # Quarter-wave unloaded reference frequency (theta = pi/2)
    f_qtr_hz = v_p / (4.0 * l_m)

    def _residual(f_hz: float) -> float:
        theta = (2.0 * math.pi * f_hz * l_m) / v_p
        return math.cos(theta) - (2.0 * math.pi * f_hz * z0_tem_ohm * c_load) * math.sin(theta)

    if c_load <= 0.0:
        return f_qtr_hz / 1e6, (3.0 * f_qtr_hz * spur_shift) / 1e6

    # Guaranteed sign-change brackets for any finite positive c_load:
    #   f=0 -> res=+1, f=f_qtr (theta=pi/2) -> res=-2*pi*f*Z0*C < 0
    #   f=2*f_qtr (theta=pi) -> res=-1, f=3*f_qtr (theta=3*pi/2) -> res=+2*pi*f*Z0*C > 0
    f1_hz = brentq(_residual, 1e-6 * f_qtr_hz, 1.0 * f_qtr_hz, xtol=1.0)
    f2_hz = brentq(_residual, 2.0 * f_qtr_hz, 3.0 * f_qtr_hz, xtol=1.0) * spur_shift
    return f1_hz / 1e6, f2_hz / 1e6


def solve_coaxial_rod_length_mm(
    target_f0_mhz: float,
    *,
    outer_diameter_mm: float = 24.0,
    inner_diameter_mm: float = 6.68,
    cavity_height_mm: float = 28.0,
    er: float = 1.0,
    cross_section: Literal["square", "circular"] | None = None,
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float = 3.0,
    hollow_bore_diameter_mm: float | None = None,
    hollow_bore_depth_mm: float | None = None,
    tuning_screw_diameter_mm: float = 3.0,
    tuning_screw_depth_mm: float = 0.0,
    top_diel: TopDielectricRingSpec | None = None,
    cavity_width_mm: float | None = None,
) -> float:
    """Invert combline/loaded coaxial eigenmode equation to find exact rod length for target f0."""
    if target_f0_mhz <= 0.0 or cavity_height_mm <= 0.6:
        raise ValueError("target_f0_mhz and cavity_height_mm must be positive.")
    eff_outer_mm = (
        effective_square_cavity_bore_mm(outer_diameter_mm, cross_section, cavity_corner_radius_mm)
        if cross_section is not None
        else float(outer_diameter_mm)
    )
    if not (0.0 < inner_diameter_mm < eff_outer_mm):
        raise ValueError("Require 0 < inner_diameter_mm < outer_diameter_mm.")
    eff_post_xs: Literal["circular", "square"] = (
        "square" if post_style == "t_shaped_sir" else post_cross_section
    )
    eff_cav_w = cavity_width_mm if cavity_width_mm is not None else outer_diameter_mm
    has_top_diel = top_diel is not None and top_diel.enabled
    if has_top_diel:
        # Validate dielectric spec early against maximum available gap
        resolve_top_dielectric_loading(
            top_diel,
            cavity_width_mm=eff_cav_w,
            rod_diameter_mm=inner_diameter_mm,
            top_gap_mm=max(0.25, cavity_height_mm - max(0.25, 0.08 * cavity_height_mm)),
            cavity_height_mm=cavity_height_mm,
            er_bg=er,
            post_style=post_style,
            post_cross_section=eff_post_xs,
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            tuning_screw_depth_mm=tuning_screw_depth_mm,
            strict_gap=True,
        )
    eff_inner_mm = _effective_coaxial_inner_mm(inner_diameter_mm, eff_outer_mm, eff_post_xs)
    ratio = eff_outer_mm / eff_inner_mm
    z0_tem = (ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(ratio)

    l_min = max(0.25, 0.08 * cavity_height_mm)
    if post_style == "hollow_post":
        is_mmw_h = cavity_height_mm < 5.0
        min_bore_h = 0.15 if is_mmw_h else 0.5
        base_h_clr = 0.25 if is_mmw_h else 0.85
        top_h_clr = 0.15 if is_mmw_h else 0.35
        screw_h_clr = 0.12 if is_mmw_h else 0.25
        if hollow_bore_depth_mm is not None:
            if hollow_bore_depth_mm < min_bore_h - 1e-9:
                raise ValueError(f"hollow_bore_depth_mm must be >= {min_bore_h} mm.")
            l_min = max(l_min, hollow_bore_depth_mm + base_h_clr)
            max_l_screw = cavity_height_mm + hollow_bore_depth_mm - tuning_screw_depth_mm - screw_h_clr
            l_max = min(cavity_height_mm - top_h_clr, max_l_screw)
        else:
            min_total_clr = 0.40 if is_mmw_h else 1.75
            if tuning_screw_depth_mm > cavity_height_mm - min_total_clr:
                raise ValueError(
                    f"tuning_screw_depth_mm={tuning_screw_depth_mm:.2f} mm exceeds hollow-post clearance "
                    f"({cavity_height_mm - min_total_clr:.2f} mm) for cavity_height_mm={cavity_height_mm:.2f} mm."
                )
            max_l_screw = (cavity_height_mm - tuning_screw_depth_mm - screw_h_clr) / 0.4
            l_max = min(cavity_height_mm - top_h_clr, max_l_screw)
        if l_max <= l_min + 0.1:
            raise ValueError(
                f"tuning_screw_depth_mm={tuning_screw_depth_mm:.2f} mm leaves no feasible hollow-post "
                f"rod length without penetrating the solid bottom base in cavity_height_mm={cavity_height_mm:.2f} mm."
            )
    else:
        min_gap_mm = 0.12 if cavity_height_mm < 3.0 else 0.35
        min_screw_clr = 0.12 if cavity_height_mm < 3.0 else 0.25
        if has_top_diel and top_diel is not None:
            diel_air_clr = 0.08 if cavity_height_mm < 5.0 else 0.12
            min_gap_mm = max(min_gap_mm, float(top_diel.thickness_mm) + diel_air_clr)
        max_l_with_screw = cavity_height_mm - max(min_gap_mm, tuning_screw_depth_mm + min_screw_clr)
        if max_l_with_screw <= l_min + 0.08:
            raise ValueError(
                f"tuning_screw_depth_mm={tuning_screw_depth_mm:.2f} mm leaves insufficient rod clearance "
                f"in cavity_height_mm={cavity_height_mm:.2f} mm."
            )
        l_max = max_l_with_screw

    def _err(l_mm: float) -> float:
        gap = max(0.12, cavity_height_mm - l_mm)
        f1, _ = _solve_combline_resonance_mhz(
            l_mm,
            inner_diameter_mm,
            z0_tem,
            gap,
            er,
            post_cross_section=eff_post_xs,
            post_style=post_style,
            outer_diameter_mm=eff_outer_mm,
            top_hat_diameter_mm=top_hat_diameter_mm,
            top_hat_thickness_mm=top_hat_thickness_mm,
            hollow_bore_diameter_mm=hollow_bore_diameter_mm,
            hollow_bore_depth_mm=hollow_bore_depth_mm,
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            tuning_screw_depth_mm=tuning_screw_depth_mm,
            top_diel=top_diel,
            cavity_width_mm=eff_cav_w,
        )
        return f1 - target_f0_mhz

    e_lo = _err(l_min)
    e_hi = _err(l_max)
    if e_lo * e_hi > 0.0:
        f_at_lmin = e_lo + target_f0_mhz
        f_at_lmax = e_hi + target_f0_mhz
        f_low = min(f_at_lmin, f_at_lmax)
        f_high = max(f_at_lmin, f_at_lmax)
        raise ValueError(
            f"Target f0={target_f0_mhz:.1f} MHz is outside achievable range "
            f"[{f_low:.1f}, {f_high:.1f}] MHz for cavity_height_mm={cavity_height_mm:.2f} mm; "
            "adjust cavity height or resonator post dimensions."
        )
    return float(brentq(_err, l_min, l_max, xtol=1e-4))


def solve_coaxial_miniaturized_unit(
    target_f0_mhz: float,
    *,
    outer_diameter_mm: float = 24.0,
    inner_diameter_mm: float = 6.68,
    cavity_height_mm: float = 28.0,
    er: float = 1.0,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float = 3.0,
    hollow_bore_diameter_mm: float | None = None,
    hollow_bore_depth_mm: float | None = None,
    tuning_screw_diameter_mm: float = 3.0,
    tuning_screw_depth_mm: float = 0.0,
    top_diel: TopDielectricRingSpec | None = None,
    solve_mode: Literal["fixed_height", "fixed_gap_miniaturize"] = "fixed_height",
    target_top_gap_mm: float | None = None,
    target_residual_air_gap_mm: float | None = None,
) -> CoaxialMiniaturizeSolveResult:
    """Solve coaxial rod length (and optionally joint cavity height) with air-baseline comparison.

    - ``fixed_height``: keeps ``cavity_height_mm`` fixed and solves ``rod_length_mm``.
    - ``fixed_gap_miniaturize``: keeps the mechanical top gap ``g = H - L`` fixed (either
      explicitly via ``target_top_gap_mm`` / ``target_residual_air_gap_mm`` or from the
      minimum safe dielectric + air clearance), solves ``rod_length_mm``, and reduces
      ``cavity_height_mm = rod_length_mm + g`` so the cavity housing genuinely shrinks.
    """
    eff_post_xs: Literal["circular", "square"] = (
        "square" if post_style == "t_shaped_sir" else post_cross_section
    )
    _validate_coaxial_cross_section_clearance(
        outer_diameter_mm,
        inner_diameter_mm,
        cross_section,
        eff_post_xs,
        cavity_corner_radius_mm,
        post_style=post_style,
        top_hat_diameter_mm=top_hat_diameter_mm,
    )
    eff_outer_mm = effective_square_cavity_bore_mm(
        outer_diameter_mm, cross_section, cavity_corner_radius_mm
    )
    eff_inner_mm = _effective_coaxial_inner_mm(inner_diameter_mm, eff_outer_mm, eff_post_xs)
    z0_tem = (ETA0 / (2.0 * math.pi * math.sqrt(er))) * math.log(eff_outer_mm / eff_inner_mm)

    has_diel = top_diel is not None and top_diel.enabled
    is_mmw = outer_diameter_mm < 5.0 or cavity_height_mm < 5.0
    min_air_gap = 0.08 if is_mmw else 0.12
    min_screw_clr = 0.12 if is_mmw else 0.25

    def _solve_fixed_gap(gap_mm: float, diel_spec: TopDielectricRingSpec | None) -> float:
        qtr_mm = 0.25 * (C0 / math.sqrt(er)) / (target_f0_mhz * 1e6) * 1e3
        l_lo = 0.15 if is_mmw else 0.35
        l_hi = max(l_lo + 1.0, qtr_mm * 1.05)

        def _err_g(l_mm: float) -> float:
            f1, _ = _solve_combline_resonance_mhz(
                l_mm,
                inner_diameter_mm,
                z0_tem,
                gap_mm,
                er,
                post_cross_section=eff_post_xs,
                post_style=post_style,
                outer_diameter_mm=eff_outer_mm,
                top_hat_diameter_mm=top_hat_diameter_mm,
                top_hat_thickness_mm=top_hat_thickness_mm,
                hollow_bore_diameter_mm=hollow_bore_diameter_mm,
                hollow_bore_depth_mm=hollow_bore_depth_mm,
                tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                tuning_screw_depth_mm=tuning_screw_depth_mm,
                top_diel=diel_spec,
                cavity_width_mm=outer_diameter_mm,
            )
            return f1 - target_f0_mhz

        e_lo = _err_g(l_lo)
        e_hi = _err_g(l_hi)
        if e_lo * e_hi > 0.0:
            raise ValueError(
                f"Target f0={target_f0_mhz:.1f} MHz cannot be bracketed at fixed top gap {gap_mm:.2f} mm."
            )
        return float(brentq(_err_g, l_lo, l_hi, xtol=1e-4))

    if solve_mode == "fixed_gap_miniaturize":
        diel_t = float(top_diel.thickness_mm) if (has_diel and top_diel is not None) else 0.0
        min_safe_gap = max(
            diel_t + min_air_gap,
            tuning_screw_depth_mm + min_screw_clr,
            0.15 if is_mmw else 0.35,
        )
        if target_residual_air_gap_mm is not None:
            if target_residual_air_gap_mm < min_air_gap - 1e-6:
                raise ValueError(
                    f"target_residual_air_gap_mm ({target_residual_air_gap_mm:.2f} mm) must be >= {min_air_gap:.2f} mm."
                )
            g_target = max(min_safe_gap, diel_t + float(target_residual_air_gap_mm))
        elif target_top_gap_mm is not None:
            if target_top_gap_mm < min_safe_gap - 1e-6:
                raise ValueError(
                    f"target_top_gap_mm ({target_top_gap_mm:.2f} mm) must be >= {min_safe_gap:.2f} mm."
                )
            g_target = float(target_top_gap_mm)
        else:
            default_air = 0.25 if is_mmw else 0.50
            g_target = max(min_safe_gap, diel_t + default_air)

        resolved_diel = (
            resolve_top_dielectric_loading(
                top_diel,
                cavity_width_mm=outer_diameter_mm,
                rod_diameter_mm=inner_diameter_mm,
                top_gap_mm=g_target,
                cavity_height_mm=cavity_height_mm,
                er_bg=er,
                post_style=post_style,
                post_cross_section=eff_post_xs,
                tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                tuning_screw_depth_mm=tuning_screw_depth_mm,
                strict_gap=True,
            )
            if has_diel
            else None
        )
        rod_len = _solve_fixed_gap(g_target, top_diel if has_diel else None)
        solved_h = rod_len + g_target
        base_rod = _solve_fixed_gap(g_target, None)
        base_h = base_rod + g_target
        solved_gap = g_target
    else:
        rod_len = solve_coaxial_rod_length_mm(
            target_f0_mhz,
            outer_diameter_mm=eff_outer_mm,
            inner_diameter_mm=inner_diameter_mm,
            cavity_height_mm=cavity_height_mm,
            er=er,
            post_cross_section=eff_post_xs,
            post_style=post_style,
            top_hat_diameter_mm=top_hat_diameter_mm,
            top_hat_thickness_mm=top_hat_thickness_mm,
            hollow_bore_diameter_mm=hollow_bore_diameter_mm,
            hollow_bore_depth_mm=hollow_bore_depth_mm,
            tuning_screw_diameter_mm=tuning_screw_diameter_mm,
            tuning_screw_depth_mm=tuning_screw_depth_mm,
            top_diel=top_diel if has_diel else None,
            cavity_width_mm=outer_diameter_mm,
        )
        solved_h = float(cavity_height_mm)
        solved_gap = max(0.12, solved_h - rod_len)
        resolved_diel = (
            resolve_top_dielectric_loading(
                top_diel,
                cavity_width_mm=outer_diameter_mm,
                rod_diameter_mm=inner_diameter_mm,
                top_gap_mm=solved_gap,
                cavity_height_mm=solved_h,
                er_bg=er,
                post_style=post_style,
                post_cross_section=eff_post_xs,
                tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                tuning_screw_depth_mm=tuning_screw_depth_mm,
                strict_gap=True,
            )
            if has_diel
            else None
        )
        try:
            base_rod = solve_coaxial_rod_length_mm(
                target_f0_mhz,
                outer_diameter_mm=eff_outer_mm,
                inner_diameter_mm=inner_diameter_mm,
                cavity_height_mm=solved_h,
                er=er,
                post_cross_section=eff_post_xs,
                post_style=post_style,
                top_hat_diameter_mm=top_hat_diameter_mm,
                top_hat_thickness_mm=top_hat_thickness_mm,
                hollow_bore_diameter_mm=hollow_bore_diameter_mm,
                hollow_bore_depth_mm=hollow_bore_depth_mm,
                tuning_screw_diameter_mm=tuning_screw_diameter_mm,
                tuning_screw_depth_mm=tuning_screw_depth_mm,
                top_diel=None,
                cavity_width_mm=outer_diameter_mm,
            )
            base_h = solved_h
        except ValueError:
            base_rod = _solve_fixed_gap(solved_gap, None)
            base_h = base_rod + solved_gap

    achieved_f0, _ = _solve_combline_resonance_mhz(
        rod_len,
        inner_diameter_mm,
        z0_tem,
        solved_gap,
        er,
        post_cross_section=eff_post_xs,
        post_style=post_style,
        outer_diameter_mm=eff_outer_mm,
        top_hat_diameter_mm=top_hat_diameter_mm,
        top_hat_thickness_mm=top_hat_thickness_mm,
        hollow_bore_diameter_mm=hollow_bore_diameter_mm,
        hollow_bore_depth_mm=hollow_bore_depth_mm,
        tuning_screw_diameter_mm=tuning_screw_diameter_mm,
        tuning_screw_depth_mm=tuning_screw_depth_mm,
        top_diel=top_diel if has_diel else None,
        cavity_width_mm=outer_diameter_mm,
    )
    rod_red_mm = base_rod - rod_len
    rod_red_pct = (100.0 * rod_red_mm / base_rod) if base_rod > 1e-6 else 0.0
    h_red_mm = base_h - solved_h
    h_red_pct = (100.0 * h_red_mm / base_h) if base_h > 1e-6 else 0.0
    # Cross-section is fixed; single-cavity internal volume scales linearly with height H
    vol_red_pct = h_red_pct
    res_air_gap = resolved_diel.residual_air_gap_mm if resolved_diel is not None else solved_gap
    return CoaxialMiniaturizeSolveResult(
        rod_length_mm=rod_len,
        cavity_height_mm=solved_h,
        top_gap_mm=solved_gap,
        residual_air_gap_mm=res_air_gap,
        achieved_f0_mhz=achieved_f0,
        solve_mode=solve_mode,
        baseline_air_rod_length_mm=base_rod,
        baseline_air_cavity_height_mm=base_h,
        rod_reduction_mm=rod_red_mm,
        rod_reduction_pct=rod_red_pct,
        height_reduction_mm=h_red_mm,
        height_reduction_pct=h_red_pct,
        volume_reduction_pct=vol_red_pct,
        top_diel_od_mm=resolved_diel.outer_diameter_mm if resolved_diel is not None else None,
        top_diel_id_mm=resolved_diel.inner_diameter_mm if resolved_diel is not None else None,
        top_diel_thickness_mm=resolved_diel.thickness_mm if resolved_diel is not None else None,
        warnings=resolved_diel.warnings if resolved_diel is not None else (),
    )
