"""Phase 3 analytical physical dimensioning engine (Zero-IO, public literature formulas).

Covers 4 classical microwave realization technologies:
1. Microstrip lines (Hammerstad-Jensen + Wheeler thickness correction + open-end ΔL)
   and Parallel Edge-Coupled Bandpass Filters (Hong & Lancaster Ch. 5).
2. Distributed Stepped-Impedance Lowpass Filters with exact 2x2 ABCD cascade verification.
3. Coaxial Combline Cavity Resonators (optimal b/a Q_u, skin depth, rod length, Qe/k table).
4. Rectangular/Circular Waveguides (inductive iris width synthesis via Marcuvitz K-inverter)
   and Substrate Integrated Waveguide (SIW) synthesis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

# Exact IEEE-754 first zeros of Bessel functions J_n and J'_n (avoids eager scipy.special import)
_P01_BESSEL = 2.4048255576957728  # J_0(x) = 0  (TM01)
_P01_PRIME_BESSEL = 3.8317059702075125  # J'_0(x) = 0 (TE01 / J_1 = 0)
_P11_PRIME_BESSEL = 1.8411837813406593  # J'_1(x) = 0 (TE11)
_P21_PRIME_BESSEL = 3.0542369282271404  # J'_2(x) = 0 (TE21)


def brentq(*args, **kwargs):  # type: ignore[no-untyped-def]
    from scipy.optimize import brentq as _brentq

    return _brentq(*args, **kwargs)

from app.core.coax_loading import (
    TopDielectricRingSpec,
    compute_dielectric_loss_qu,
    compute_straight_rod_top_capacitance_f,
    resolve_top_dielectric_loading,
)
from app.core.dimension_planar import (  # noqa: F401
    CoupledMicrostripFilterResult,
    CoupledSectionDimension,
    MicrostripLineResult,
    SteppedImpedanceLpfResult,
    SteppedImpedanceSection,
    _chebyshev_g_values,
    _coupled_microstrip_z_even_odd,
    _synthesize_coupled_microstrip_wh_sh,
    dimension_microstrip_coupled_line,
    dimension_stepped_impedance_lpf,
    microstrip_analyze,
    microstrip_synthesize_width,
)
from app.core.dimension_waveguide import (  # noqa: F401
    SiwResult,
    WaveguideCircularResult,
    WaveguideIrisDimension,
    WaveguideRectResult,
    dimension_siw,
    dimension_waveguide_circular,
    dimension_waveguide_rect,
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


# ---------------------------------------------------------------------------
# 1-3. Planar Microstrip, Coupled-Line BPF & Stepped-Impedance LPF
#      (extracted to app.core.dimension_planar; re-exported above)
# ---------------------------------------------------------------------------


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

    # Parallel-plate estimate of tuning gap needed to achieve C_L = cot(theta0)/(w0*Z0)
    theta_rad = math.radians(electrical_length_deg)
    c_load_f = (1.0 / math.tan(theta_rad)) / (2.0 * math.pi * f_hz * z0_tem)
    rod_area_m2 = math.pi * ((0.5 * a_mm * 1e-3) ** 2)
    eps0 = 8.854187817e-12
    # Include ~1.35x fringing capacitance factor for cylindrical post facing lid
    raw_gap_mm = (1.35 * eps0 * er * rod_area_m2 / c_load_f) * 1e3
    if raw_gap_mm >= 0.25:
        gap_mm = raw_gap_mm
    else:
        # When physical min gap (0.25 mm) clamps C_L below target, re-solve rod_length_mm
        # via the exact combline eigenmode equation so the returned cavity genuinely resonates at f0.
        gap_mm = 0.25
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


# ---------------------------------------------------------------------------
# 5. Rectangular / Circular Waveguide & SIW Dimensioning + Iris Synthesis
#    (extracted to app.core.dimension_waveguide; re-exported above)
# ---------------------------------------------------------------------------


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
        # Larger top capacitive flange adds parallel-plate + perimeter fringing capacitance
        c_load = 1.28 * eps0 * er * hat_area / g_m + _screw_tip_delta_cap(hat_area)
        # Slight shunt wall capacitance from top-hat rim to cavity wall
        r_hat_eff = (0.59017 * d_hat * 1e-3) if is_sq else r_hat
        rim_gap_m = max(0.3e-3, 0.5 * outer_diameter_mm * 1e-3 - r_hat_eff)
        min_hat_t = 0.12 if rod_length_mm < 2.5 else 0.5
        c_load += 2.0 * math.pi * eps0 * er * (max(top_hat_thickness_mm, min_hat_t) * 1e-3) / math.log(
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
        bore_area = math.pi * r_bore * r_bore
        # Annular (or square-minus-circle) top rim capacitance + recessed blind-bore floor fringing
        annulus_area = max(outer_area - bore_area, 0.15 * outer_area)
        g_recess_m = g_m + (eff_bore_depth * 1e-3) * (1.0 + 0.45 * eff_bore_depth / max(d_bore, 0.15))
        c_load = 1.35 * eps0 * er * annulus_area / g_m + 1.15 * eps0 * er * bore_area / g_recess_m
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
        # Sidewall capacitive loading of the wider upper SIR section scales with alpha = h_upper / L
        rim_gap_m = max(0.5 * (outer_diameter_mm - d_hat_eq) * 1e-3, 0.25e-3)
        c_step_wall = (
            2.0 * math.pi * eps0 * er * (h_upper_mm * 1e-3)
            / max(math.log((r_hat + rim_gap_m) / max(r_hat, 1e-6)), 0.12)
        )
        step_load_scale = 0.82 + 0.45 * alpha  # ~1.01 at alpha=0.42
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
        # 3D open-end perimeter fringing capacitance (calibrated vs 50 GHz HFSS 2026.1)
        c_fringe_top = 0.28 * eps0 * er * hat_perim
        step_load_scale = max(rz, 0.85 + 0.40 * alpha)
        c_load = (
            (1.35 * step_load_scale / rz) * eps0 * er * hat_area / g_m
            + c_fringe_top
            + 0.30 * c_step_wall
            + 0.75 * c_y_wings
            + _screw_tip_delta_cap(hat_area)
        )
        spur_alpha_eff = max(0.35, 1.0 - 1.4 * abs(alpha - 0.48))
        spur_shift = 1.0 + 0.42 * (1.0 - rz) * spur_alpha_eff
    else:
        top_area = (side_m * side_m) if is_sq else (math.pi * a_m * a_m)
        if resolved_diel is not None and resolved_diel.enabled:
            c_top_f, _, _ = compute_straight_rod_top_capacitance_f(
                rod_diameter_mm=inner_diameter_mm,
                gap_mm=gap_mm,
                er_bg=er,
                resolved_diel=resolved_diel,
            )
            c_load = c_top_f + _screw_tip_delta_cap(top_area)
        else:
            c_load = 1.35 * eps0 * er * top_area / g_m + _screw_tip_delta_cap(top_area)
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
    if not (0.0 < inner_diameter_mm < outer_diameter_mm):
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
    eff_inner_mm = _effective_coaxial_inner_mm(inner_diameter_mm, outer_diameter_mm, eff_post_xs)
    ratio = outer_diameter_mm / eff_inner_mm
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
            outer_diameter_mm=outer_diameter_mm,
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
