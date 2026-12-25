"""Planar microstrip transmission-line, edge-coupled BPF, and stepped-impedance LPF dimensioning.

Zero-IO pure-function module (lazy scipy imports only). Re-exported from ``app.core.dimension``
for 100% backward compatibility.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from app.core.matrix import CouplingMatrix
from app.core.synth import is_inline_topology

C0 = 299_792_458.0  # Speed of light (m/s)
MU0 = 4.0e-7 * math.pi  # Vacuum permeability (H/m)
ETA0 = MU0 * C0  # Free-space wave impedance (~376.7303 ohm)


def _lazy_brentq(*args, **kwargs):  # type: ignore[no-untyped-def]
    from scipy.optimize import brentq as _brentq

    return _brentq(*args, **kwargs)


def _expand_lpf_rejection_goals(
    rejection_goals: Sequence[dict[str, Any] | tuple[float, float | None, float]] | None,
    cutoff_freq_mhz: float,
) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    """Parse stopband rejection goals into dense frequency & target-dB arrays for LPF optimization.

    Returns ``(goal_freqs_mhz, goal_attns_db, goal_centers_mhz, max_goal_freq_mhz)``.
    Goals strictly inside the passband (<= 1.03 * fc) are skipped.
    """
    if not rejection_goals:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), [], 0.0
    f_pts: list[float] = []
    a_pts: list[float] = []
    centers: list[float] = []
    max_f = 0.0
    f_floor = 1.03 * float(cutoff_freq_mhz)
    for item in rejection_goals:
        if isinstance(item, dict):
            f1 = float(item.get("freq_mhz", 0.0))
            f2_raw = item.get("freq_end_mhz")
            f2 = float(f2_raw) if f2_raw is not None else None
            attn = float(item.get("min_rejection_db", item.get("min_atten_db", 0.0)))
        else:
            f1 = float(item[0])
            f2 = float(item[1]) if item[1] is not None else None
            attn = float(item[2])
        if not (math.isfinite(f1) and math.isfinite(attn)) or attn <= 0.0:
            continue
        attn_c = min(100.0, max(5.0, attn))
        if f2 is not None and math.isfinite(f2) and f2 > f1 + 1e-3:
            lo_f = max(f_floor, f1)
            hi_f = max(lo_f, f2)
            if hi_f < f_floor:
                continue
            grid = np.linspace(lo_f, hi_f, 9, dtype=np.float64)
            f_pts.extend(grid.tolist())
            a_pts.extend([attn_c] * grid.size)
            centers.append(0.5 * (lo_f + hi_f))
            max_f = max(max_f, hi_f)
        else:
            if f1 < f_floor:
                continue
            # Sample spot notch + ±0.8% skirt shoulder so notch stays robust rather than razor-thin
            f_pts.extend([max(f_floor, f1 * 0.992), f1, f1 * 1.008])
            a_pts.extend([max(5.0, attn_c - 3.0), attn_c, max(5.0, attn_c - 3.0)])
            centers.append(f1)
            max_f = max(max_f, f1)
    if not f_pts:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), [], 0.0
    centers.sort()
    return (
        np.asarray(f_pts, dtype=np.float64),
        np.asarray(a_pts, dtype=np.float64),
        centers,
        max_f,
    )


# ---------------------------------------------------------------------------
# 1. Microstrip Transmission Line (Hammerstad-Jensen + Thickness Correction)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MicrostripLineResult:
    """Microstrip characteristic impedance, effective permittivity, and guided wavelength."""

    width_mm: float
    height_mm: float
    er: float
    thickness_mm: float
    z0_ohm: float
    er_eff: float
    lambda_g_mm: float
    delta_l_open_mm: float


def microstrip_analyze(
    width_mm: float,
    height_mm: float,
    er: float,
    freq_mhz: float = 2400.0,
    thickness_mm: float = 0.035,
) -> MicrostripLineResult:
    """Hammerstad-Jensen (1980) closed-form microstrip analysis with copper thickness correction."""
    if not (math.isfinite(width_mm) and width_mm > 0.0):
        raise ValueError("width_mm must be finite and positive.")
    if not (math.isfinite(height_mm) and height_mm > 0.0):
        raise ValueError("height_mm must be finite and positive.")
    if not (math.isfinite(er) and er >= 1.0):
        raise ValueError("er must be finite and >= 1.0.")
    if not (math.isfinite(freq_mhz) and freq_mhz > 0.0):
        raise ValueError("freq_mhz must be finite and positive.")
    if not (math.isfinite(thickness_mm) and thickness_mm >= 0.0):
        raise ValueError("thickness_mm must be finite and non-negative.")

    u = width_mm / height_mm
    t_h = thickness_mm / height_mm

    # Hammerstad-Jensen effective strip width correction for finite metallization thickness t
    if t_h > 0.0:
        u1 = u + (t_h / math.pi) * math.log(
            1.0 + (4.0 * math.e) / (t_h * (1.0 / math.tanh(math.sqrt(6.517 * u))) ** 2)
        )
        # Keep effective width >= physical width
        u_eff = max(u, 0.5 * (u + u1) + 0.5 * (u1 - u) / math.cosh(math.sqrt(er - 1.0)))
    else:
        u_eff = u

    # Hammerstad-Jensen a(u) and b(er)
    a_u = (
        1.0
        + (1.0 / 49.0) * math.log((u_eff**4 + (u_eff / 52.0) ** 2) / (u_eff**4 + 0.432))
        + (1.0 / 18.7) * math.log(1.0 + (u_eff / 18.1) ** 3)
    )
    b_er = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    er_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u_eff) ** (-a_u * b_er)

    # Air-filled impedance Z01(u_eff)
    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u_eff) ** 0.7528))
    z01 = (ETA0 / (2.0 * math.pi)) * math.log(f_u / u_eff + math.sqrt(1.0 + (2.0 / u_eff) ** 2))
    z0 = z01 / math.sqrt(er_eff)

    lambda_0_mm = (C0 / (freq_mhz * 1e6)) * 1e3
    lambda_g_mm = lambda_0_mm / math.sqrt(er_eff)

    # Hammerstad-Bekkadal / Kirschning open-end length extension ΔL
    xi1 = 0.434907 * (
        (er_eff**0.81 + 0.26)
        / (er_eff**0.81 - 0.189)
        * ((u_eff**0.8544 + 0.236) / (u_eff**0.8544 + 0.87))
    )
    xi2 = 1.0 + (u_eff**0.371) / (2.358 * er + 1.0)
    xi3 = 1.0 + (0.5274 * math.atan(0.084 * (u_eff ** (1.9413 / xi2)))) / (er_eff**0.9236)
    xi4 = 1.0 + 0.0377 * math.atan(0.067 * (u_eff**1.456)) * (
        6.0 - 5.0 * math.exp(0.036 * (1.0 - er))
    )
    xi5 = 1.0 - 0.218 * math.exp(-7.5 * u_eff)
    delta_l_mm = height_mm * xi1 * xi3 * xi5 / xi4

    return MicrostripLineResult(
        width_mm=width_mm,
        height_mm=height_mm,
        er=er,
        thickness_mm=thickness_mm,
        z0_ohm=z0,
        er_eff=er_eff,
        lambda_g_mm=lambda_g_mm,
        delta_l_open_mm=delta_l_mm,
    )


def microstrip_synthesize_width(
    target_z0_ohm: float,
    height_mm: float,
    er: float,
    freq_mhz: float = 2400.0,
    thickness_mm: float = 0.035,
) -> MicrostripLineResult:
    """Invert Hammerstad-Jensen formula via Brent's method to find exact microstrip width."""
    if not (math.isfinite(target_z0_ohm) and 5.0 <= target_z0_ohm <= 250.0):
        raise ValueError(f"target_z0_ohm must be in [5, 250] ohm, got {target_z0_ohm}.")

    def _err(log_w: float) -> float:
        w = math.exp(log_w)
        return microstrip_analyze(w, height_mm, er, freq_mhz, thickness_mm).z0_ohm - target_z0_ohm

    w_min = height_mm * 1e-3
    w_max = height_mm * 50.0
    err_min = _err(math.log(w_min))
    err_max = _err(math.log(w_max))
    while err_min < 0.0 and w_min > height_mm * 1e-6:
        w_min *= 0.1
        err_min = _err(math.log(w_min))
    while err_max > 0.0 and w_max < height_mm * 500.0:
        w_max *= 2.0
        err_max = _err(math.log(w_max))
    if err_min * err_max > 0.0:
        raise ValueError(
            f"Cannot synthesize microstrip Z0={target_z0_ohm:.2f} ohm on er={er}, h={height_mm} mm "
            f"(bracket Z0 range [{target_z0_ohm + err_max:.2f}, {target_z0_ohm + err_min:.2f}] ohm)."
        )
    log_w_sol = _lazy_brentq(_err, math.log(w_min), math.log(w_max), xtol=1e-11)
    return microstrip_analyze(math.exp(log_w_sol), height_mm, er, freq_mhz, thickness_mm)


# ---------------------------------------------------------------------------
# 2. Edge-Coupled Microstrip Bandpass Filter (Hong & Lancaster Ch. 5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoupledSectionDimension:
    """Physical dimensions for one quarter-wave parallel-coupled microstrip section."""

    section_index: int
    j_inverter: float
    z0e_ohm: float
    z0o_ohm: float
    width_mm: float
    gap_mm: float
    length_mm: float
    er_eff_even: float
    er_eff_odd: float


@dataclass(frozen=True)
class CoupledMicrostripFilterResult:
    """Complete parallel-coupled microstrip bandpass filter dimension table."""

    order: int
    center_freq_mhz: float
    bandwidth_mhz: float
    z0_ohm: float
    er: float
    height_mm: float
    feed_width_mm: float
    sections: tuple[CoupledSectionDimension, ...]


def _coupled_microstrip_z_even_odd(
    w_h: float, s_h: float, er: float
) -> tuple[float, float, float, float]:
    """Kirschning & Jansen (1984) closed-form coupled microstrip even/odd Z0 and er_eff."""
    u = w_h
    g = s_h
    base = microstrip_analyze(u, 1.0, er, 1000.0, 0.0)
    er_eff_0 = base.er_eff
    z0_0 = base.z0_ohm

    # Even-mode effective permittivity
    v = u * (20.0 + g * g) / (10.0 + g * g) + g * math.exp(-g)
    ae = (
        1.0
        + math.log((v**4 + (v / 52.0) ** 2) / (v**4 + 0.432)) / 49.0
        + math.log(1.0 + (v / 18.1) ** 3) / 18.7
    )
    be = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    er_e = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / v) ** (-ae * be)

    # Odd-mode effective permittivity
    ao = 0.7287 * (er_eff_0 - 0.5 * (er + 1.0)) * (1.0 - math.exp(-0.179 * u))
    bo = 0.747 * er / (0.15 + er)
    co = bo - (bo - 0.207) * math.exp(-0.414 * u)
    do = 0.593 + 0.694 * math.exp(-0.562 * u)
    er_o = (0.5 * (er + 1.0) + ao - er_eff_0) * math.exp(-co * (g**do)) + er_eff_0

    # Even-mode impedance Z0e
    q1 = 0.8695 * (u**0.194)
    q2 = 1.0 + 0.7519 * g + 0.189 * (g**2.31)
    q3 = (
        0.1975
        + (16.6 + (8.4 / g) ** 6) ** (-0.387)
        + math.log((g**10) / (1.0 + (g / 3.4) ** 10)) / 241.0
    )
    q4 = (2.0 * q1 / q2) / (
        math.exp(-g) * (u**q3) + (2.0 - math.exp(-g)) * (u ** (-q3))
    )
    z0e = z0_0 * math.sqrt(er_eff_0 / er_e) / (1.0 - (z0_0 / ETA0) * math.sqrt(er_eff_0) * q4)

    # Odd-mode impedance Z0o
    q5 = 1.794 + 1.14 * math.log(1.0 + 0.638 / (g + 0.517 * (g**2.43)))
    q6 = (
        0.2305
        + math.log((g**10) / (1.0 + (g / 5.8) ** 10)) / 281.3
        + math.log(1.0 + 0.598 * (g**1.154)) / 5.1
    )
    q7 = (10.0 + 190.0 * g * g) / (1.0 + 82.3 * (g**3))
    q8 = math.exp(-6.5 - 0.95 * math.log(g) - (g / 0.15) ** 5)
    q9 = math.log(q7) * (q8 + 1.0 / 16.5)
    q10 = (q2 * q4 - q5 * math.exp(math.log(u) * q6 * (u ** (-q9)))) / q2
    z0o = z0_0 * math.sqrt(er_eff_0 / er_o) / (1.0 - (z0_0 / ETA0) * math.sqrt(er_eff_0) * q10)

    return z0e, z0o, er_e, er_o


def _synthesize_coupled_microstrip_wh_sh(
    target_z0e: float,
    target_z0o: float,
    er: float,
) -> tuple[float, float, float, float]:
    """Invert Kirschning-Jansen coupled microstrip equations via nested Brent."""
    if target_z0e <= target_z0o or target_z0o <= 5.0:
        raise ValueError(f"Require Z0e > Z0o > 5 ohm, got Z0e={target_z0e}, Z0o={target_z0o}.")

    target_geom = math.sqrt(target_z0e * target_z0o)
    target_ratio = target_z0e / target_z0o

    def _solve_u_for_g(g: float) -> tuple[float, float, float, float, float]:
        def _geom_err(log_u: float) -> float:
            ze, zo, _, _ = _coupled_microstrip_z_even_odd(math.exp(log_u), g, er)
            return math.sqrt(ze * zo) - target_geom

        lo_u, hi_u = math.log(0.02), math.log(20.0)
        f_lo_u = _geom_err(lo_u)
        f_hi_u = _geom_err(hi_u)
        if f_lo_u * f_hi_u > 0.0:
            raise ValueError(
                f"Microstrip trace width w/h out of realizable range [0.02, 20.0] for "
                f"sqrt(Z0e*Z0o)={target_geom:.2f} ohm on er={er:g}."
            )
        log_u = _lazy_brentq(_geom_err, lo_u, hi_u, xtol=1e-8)
        u = math.exp(log_u)
        ze, zo, ere, ero = _coupled_microstrip_z_even_odd(u, g, er)
        return u, ze, zo, ere, ero

    def _ratio_err(log_g: float) -> float:
        _, ze, zo, _, _ = _solve_u_for_g(math.exp(log_g))
        return (ze / zo) - target_ratio

    lo_g = math.log(0.02)
    hi_g_val = 25.0
    f_lo = _ratio_err(lo_g)
    if f_lo < 0.0:
        raise ValueError(
            f"Coupling too tight for edge-coupled microstrip (Z0e/Z0o={target_ratio:.4f} exceeds s/h=0.02 limit)."
        )
    f_hi = _ratio_err(math.log(hi_g_val))
    while f_hi > 0.0 and hi_g_val < 64.0:
        hi_g_val = min(64.0, hi_g_val * 2.0)
        f_hi = _ratio_err(math.log(hi_g_val))
    if f_hi > 0.0:
        raise ValueError(
            f"Coupling too loose for edge-coupled microstrip (Z0e/Z0o={target_ratio:.4f} requires s/h > {hi_g_val:g})."
        )
    log_g = _lazy_brentq(_ratio_err, lo_g, math.log(hi_g_val), xtol=1e-7)
    g_sol = math.exp(log_g)
    u_sol, _ze, _zo, ere, ero = _solve_u_for_g(g_sol)
    return u_sol, g_sol, ere, ero


def dimension_microstrip_coupled_line(
    cm: CouplingMatrix,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    er: float = 10.2,
    height_mm: float = 1.27,
    z0_ohm: float = 50.0,
    thickness_mm: float = 0.017,
    tapped_io: bool = False,
) -> CoupledMicrostripFilterResult:
    """Dimension an N-th order parallel-coupled microstrip bandpass filter from inline M."""
    if not is_inline_topology(cm):
        raise ValueError(
            "Parallel edge-coupled microstrip dimensioning requires an inline coupling matrix "
            "(active S-1-2-...-N-L chain with no cross-couplings)."
        )
    n = cm.order
    m = cm.matrix
    fbw = bandwidth_mhz / center_freq_mhz
    if fbw <= 0.0 or fbw >= 0.45:
        raise ValueError(f"Coupled-line narrow/moderate-band model requires 0 < FBW < 0.45, got {fbw:.3f}.")

    feed = microstrip_synthesize_width(z0_ohm, height_mm, er, center_freq_mhz, thickness_mm)
    lambda_0_mm = (C0 / (center_freq_mhz * 1e6)) * 1e3

    k_range = range(1, n) if tapped_io else range(n + 1)
    sections: list[CoupledSectionDimension] = []
    for k in k_range:
        if k == 0:
            j_norm = math.sqrt(0.5 * math.pi * fbw) * abs(float(m[0, 1]))
        elif k == n:
            j_norm = math.sqrt(0.5 * math.pi * fbw) * abs(float(m[n, n + 1]))
        else:
            j_norm = (0.5 * math.pi * fbw) * abs(float(m[k, k + 1]))

        if j_norm <= 0.0 or j_norm >= 0.85:
            raise ValueError(
                f"Section {k} inverter J*Z0={j_norm:.4f} out of realizable edge-coupled range (0, 0.85)."
            )

        z0e = z0_ohm * (1.0 + j_norm + j_norm * j_norm)
        z0o = z0_ohm * (1.0 - j_norm + j_norm * j_norm)
        u, g, ere, ero = _synthesize_coupled_microstrip_wh_sh(z0e, z0o, er)
        w_mm = u * height_mm
        s_mm = g * height_mm

        er_avg = 0.5 * (ere + ero)
        single_info = microstrip_analyze(w_mm, height_mm, er, center_freq_mhz, thickness_mm)
        length_mm = (lambda_0_mm / (4.0 * math.sqrt(er_avg))) - single_info.delta_l_open_mm

        sections.append(
            CoupledSectionDimension(
                section_index=k if tapped_io else k + 1,
                j_inverter=j_norm,
                z0e_ohm=z0e,
                z0o_ohm=z0o,
                width_mm=w_mm,
                gap_mm=s_mm,
                length_mm=max(0.1, length_mm),
                er_eff_even=ere,
                er_eff_odd=ero,
            )
        )

    return CoupledMicrostripFilterResult(
        order=n,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        z0_ohm=z0_ohm,
        er=er,
        height_mm=height_mm,
        feed_width_mm=feed.width_mm,
        sections=tuple(sections),
    )


# ---------------------------------------------------------------------------
# 3. Stepped-Impedance Distributed Lowpass Filter + Exact ABCD Cascade
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SteppedImpedanceSection:
    """Single high-Z (inductive) or low-Z (capacitive) microstrip section."""

    index: int
    role: Literal["inductor", "capacitor"]
    g_value: float
    z_ohm: float
    width_mm: float
    length_mm: float
    er_eff: float


@dataclass(frozen=True)
class SteppedImpedanceLpfResult:
    """Stepped-impedance LPF physical sections + exact distributed ABCD response."""

    order: int
    cutoff_freq_mhz: float
    z0_ohm: float
    z_high_ohm: float
    z_low_ohm: float
    sections: tuple[SteppedImpedanceSection, ...]
    freq_mhz: np.ndarray
    s11_db: np.ndarray
    s21_db: np.ndarray
    s11: np.ndarray | None = None
    s21: np.ndarray | None = None
    s22: np.ndarray | None = None


def _chebyshev_g_values(order: int, return_loss_db: float) -> list[float]:
    """Standard Matthaei-Young-Jones Chebyshev lowpass ladder g_1..g_N values."""
    lar_db = -10.0 * math.log10(1.0 - 10.0 ** (-return_loss_db / 10.0))
    beta = math.log(1.0 / math.tanh(lar_db / 17.371779276))
    gamma = math.sinh(beta / (2.0 * order))
    a = [math.sin((2 * k - 1) * math.pi / (2.0 * order)) for k in range(1, order + 1)]
    b = [gamma * gamma + math.sin(k * math.pi / order) ** 2 for k in range(1, order + 1)]
    g = [2.0 * a[0] / gamma]
    for k in range(1, order):
        g.append((4.0 * a[k - 1] * a[k]) / (b[k - 1] * g[k - 1]))
    return g


def dimension_stepped_impedance_lpf(
    order: int,
    cutoff_freq_mhz: float = 2000.0,
    return_loss_db: float = 20.0,
    z0_ohm: float = 50.0,
    z_high_ohm: float = 110.0,
    z_low_ohm: float = 20.0,
    er: float = 4.4,
    height_mm: float = 1.6,
    thickness_mm: float = 0.035,
    num_points: int = 201,
    min_trace_mm: float | None = None,
    max_freq_mult: float = 2.5,
    rejection_goals: Sequence[dict[str, Any] | tuple[float, float | None, float]] | None = None,
) -> SteppedImpedanceLpfResult:
    """Synthesize a stepped-impedance microstrip LPF and simulate via exact 2x2 ABCD cascading."""
    if order < 2 or order > 16:
        raise ValueError(f"Stepped-impedance LPF order must be in [2, 16], got {order}.")
    if not (z_low_ohm < z0_ohm < z_high_ohm):
        raise ValueError("Require z_low_ohm < z0_ohm < z_high_ohm.")

    g_vals = _chebyshev_g_values(order, return_loss_db)
    hi_line = microstrip_synthesize_width(z_high_ohm, height_mm, er, cutoff_freq_mhz, thickness_mm)
    if min_trace_mm is not None and min_trace_mm > 0.0 and hi_line.width_mm < min_trace_mm:
        max_g_ind = max(gk for idx, gk in enumerate(g_vals) if idx % 2 == 0)
        z_floor = max(z0_ohm + 8.0, (max_g_ind * z0_ohm) / 0.96)
        if z_floor < z_high_ohm:
            z_lo_b, z_hi_b = z_floor, z_high_ohm
            for _ in range(18):
                z_mid = 0.5 * (z_lo_b + z_hi_b)
                w_mid = microstrip_synthesize_width(z_mid, height_mm, er, cutoff_freq_mhz, thickness_mm).width_mm
                if w_mid >= min_trace_mm:
                    z_lo_b = z_mid
                else:
                    z_hi_b = z_mid
            z_high_ohm = math.floor(z_lo_b * 100.0) / 100.0
            hi_line = microstrip_synthesize_width(z_high_ohm, height_mm, er, cutoff_freq_mhz, thickness_mm)
    lo_line = microstrip_synthesize_width(z_low_ohm, height_mm, er, cutoff_freq_mhz, thickness_mm)

    roles: list[Literal["inductor", "capacitor"]] = [
        "inductor" if idx % 2 == 0 else "capacitor" for idx in range(order)
    ]
    for idx, gk in enumerate(g_vals):
        if roles[idx] == "inductor":
            arg = gk * z0_ohm / z_high_ohm
            if arg >= 0.99:
                raise ValueError(
                    f"Stepped-impedance LPF section {idx + 1} (inductor, g={gk:.4f}) is "
                    f"unrealizable with z_high_ohm={z_high_ohm} (sin(beta*l)={arg:.4f} >= 0.99); "
                    f"increase z_high_ohm or tighten return_loss_db."
                )
        else:
            arg = gk * z_low_ohm / z0_ohm
            if arg >= 0.99:
                raise ValueError(
                    f"Stepped-impedance LPF section {idx + 1} (capacitor, g={gk:.4f}) is "
                    f"unrealizable with z_low_ohm={z_low_ohm} (sin(beta*l)={arg:.4f} >= 0.99); "
                    f"decrease z_low_ohm or tighten return_loss_db."
                )

    g_eff_proto = (
        [math.sqrt(g_vals[k] * g_vals[order - 1 - k]) for k in range(order)]
        if order % 2 == 0
        else list(g_vals)
    )

    thetas = [
        math.asin(min(0.95, max(0.02, gk * z0_ohm / z_high_ohm)))
        if roles[idx] == "inductor"
        else math.asin(min(0.95, max(0.02, gk * z_low_ohm / z0_ohm)))
        for idx, gk in enumerate(g_eff_proto)
    ]
    for _ in range(12):
        next_thetas: list[float] = []
        for idx, gk in enumerate(g_eff_proto):
            if roles[idx] == "inductor":
                l_par = 0.0
                if idx - 1 >= 0:
                    l_par += (z_low_ohm / z0_ohm) * math.tan(0.5 * thetas[idx - 1])
                if idx + 1 < order:
                    l_par += (z_low_ohm / z0_ohm) * math.tan(0.5 * thetas[idx + 1])
                arg = min(0.95, max(0.01, max(0.08 * gk, gk - l_par) * z0_ohm / z_high_ohm))
            else:
                c_par = 0.0
                if idx - 1 >= 0:
                    c_par += (z0_ohm / z_high_ohm) * math.tan(0.5 * thetas[idx - 1])
                if idx + 1 < order:
                    c_par += (z0_ohm / z_high_ohm) * math.tan(0.5 * thetas[idx + 1])
                arg = min(0.95, max(0.01, max(0.08 * gk, gk - c_par) * z_low_ohm / z0_ohm))
            next_thetas.append(0.5 * thetas[idx] + 0.5 * math.asin(arg))
        thetas = next_thetas

    z_sec = np.array([z_high_ohm if r == "inductor" else z_low_ohm for r in roles], dtype=np.float64)

    def _abcd_eval(th_vec: np.ndarray, f_ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a_t = np.ones(f_ratio.size, dtype=np.complex128)
        b_t = np.zeros(f_ratio.size, dtype=np.complex128)
        c_t = np.zeros(f_ratio.size, dtype=np.complex128)
        d_t = np.ones(f_ratio.size, dtype=np.complex128)
        for k_s in range(order):
            bl = th_vec[k_s] * f_ratio
            cb = np.cos(bl)
            sb = np.sin(bl)
            bs = 1j * z_sec[k_s] * sb
            cs = (1j / z_sec[k_s]) * sb
            a_t, b_t, c_t, d_t = (
                a_t * cb + b_t * cs,
                a_t * bs + b_t * cb,
                c_t * cb + d_t * cs,
                c_t * bs + d_t * cb,
            )
        den = a_t + b_t / z0_ohm + c_t * z0_ohm + d_t
        return (a_t + b_t / z0_ohm - c_t * z0_ohm - d_t) / den, 2.0 / den

    goal_freqs, goal_attns, _, max_goal_f = _expand_lpf_rejection_goals(rejection_goals, cutoff_freq_mhz)
    has_goals = goal_freqs.size > 0
    goal_w = goal_freqs / max(cutoff_freq_mhz, 1e-6) if has_goals else np.empty(0, dtype=np.float64)

    try:
        from scipy.optimize import least_squares as _scipy_lsq

        eps_sq = 1.0 / max(1e-6, 10.0 ** (float(return_loss_db) / 10.0) - 1.0)
        s11_max_target = math.sqrt(eps_sq / (1.0 + eps_sq))
        w_opt = np.concatenate([np.linspace(0.05, 1.0, 41), np.linspace(1.15, 2.2, 18)])
        pb_mask = w_opt <= 1.0
        sb_mask = ~pb_mask
        tn_opt = np.where(
            pb_mask,
            np.cos(order * np.arccos(np.clip(w_opt, -1.0, 1.0))),
            np.cosh(order * np.arccosh(np.maximum(w_opt, 1.0))),
        )
        s21_target_sb = 1.0 / np.sqrt(1.0 + eps_sq * tn_opt[sb_mask] ** 2)
        is_odd = (order % 2) == 1 and not has_goals
        n_half = (order + 1) // 2

        def _expand_th(x_p: np.ndarray) -> np.ndarray:
            if not is_odd:
                return x_p
            return np.concatenate([x_p, x_p[order - n_half - 1 :: -1]])

        ub_val = 1.38 if has_goals else 1.35
        x0_p = np.clip(
            np.asarray(thetas[:n_half] if is_odd else thetas, dtype=np.float64),
            0.04 + 1e-4,
            ub_val - 1e-4,
        )

        def _lpf_resid(x_p: np.ndarray) -> np.ndarray:
            th_full = _expand_th(x_p)
            s11_p, s21_p = _abcd_eval(th_full, w_opt)
            pb_excess = np.maximum(0.0, np.abs(s11_p[pb_mask]) - s11_max_target)
            edge_err = np.array([abs(s11_p[pb_mask][-1]) - s11_max_target]) * 0.5
            sb_err = (np.abs(s21_p[sb_mask]) - s21_target_sb) * (0.9 if has_goals else 1.5)
            parts_r = [pb_excess * 4.0, edge_err, sb_err]
            if has_goals:
                _, s21_g = _abcd_eval(th_full, goal_w)
                s21_g_db = 20.0 * np.log10(np.maximum(np.abs(s21_g), 1e-12))
                goal_excess = np.maximum(0.0, s21_g_db + goal_attns) / 8.0 * 5.0
                parts_r.append(goal_excess)
            return np.concatenate(parts_r)

        opt_res = _scipy_lsq(_lpf_resid, x0_p, bounds=(0.04, ub_val), max_nfev=120 if has_goals else 90)
        if np.all(np.isfinite(opt_res.x)):
            thetas = _expand_th(opt_res.x).tolist()
    except Exception:
        pass

    sections: list[SteppedImpedanceSection] = []
    for idx, gk in enumerate(g_vals):
        theta_rad = float(thetas[idx])
        if roles[idx] == "inductor":
            l_mm = (theta_rad / (2.0 * math.pi)) * hi_line.lambda_g_mm
            sections.append(
                SteppedImpedanceSection(
                    index=idx + 1,
                    role="inductor",
                    g_value=gk,
                    z_ohm=z_high_ohm,
                    width_mm=hi_line.width_mm,
                    length_mm=l_mm,
                    er_eff=hi_line.er_eff,
                )
            )
        else:
            l_mm = (theta_rad / (2.0 * math.pi)) * lo_line.lambda_g_mm
            sections.append(
                SteppedImpedanceSection(
                    index=idx + 1,
                    role="capacitor",
                    g_value=gk,
                    z_ohm=z_low_ohm,
                    width_mm=lo_line.width_mm,
                    length_mm=l_mm,
                    er_eff=lo_line.er_eff,
                )
            )

    eff_f_max = max(max_freq_mult * cutoff_freq_mhz, 1.15 * max_goal_f) if has_goals else (max_freq_mult * cutoff_freq_mhz)
    f_start = min(1e-3, 0.02 * cutoff_freq_mhz)
    f_arr = np.linspace(f_start, eff_f_max, num_points, dtype=np.float64)
    a_tot = np.ones(num_points, dtype=np.complex128)
    b_tot = np.zeros(num_points, dtype=np.complex128)
    c_tot = np.zeros(num_points, dtype=np.complex128)
    d_tot = np.ones(num_points, dtype=np.complex128)

    for sec in sections:
        beta = (2.0 * math.pi * f_arr * 1e6 * math.sqrt(sec.er_eff)) / C0
        bl = beta * (sec.length_mm * 1e-3)
        cos_bl = np.cos(bl)
        sin_bl = np.sin(bl)
        a_s = cos_bl
        b_s = 1j * sec.z_ohm * sin_bl
        c_s = (1j / sec.z_ohm) * sin_bl
        d_s = cos_bl

        a_n = a_tot * a_s + b_tot * c_s
        b_n = a_tot * b_s + b_tot * d_s
        c_n = c_tot * a_s + d_tot * c_s
        d_n = c_tot * b_s + d_tot * d_s
        a_tot, b_tot, c_tot, d_tot = a_n, b_n, c_n, d_n

    denom = a_tot + b_tot / z0_ohm + c_tot * z0_ohm + d_tot
    s11 = (a_tot + b_tot / z0_ohm - c_tot * z0_ohm - d_tot) / denom
    s21 = 2.0 / denom
    s22 = (-a_tot + b_tot / z0_ohm - c_tot * z0_ohm + d_tot) / denom
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))

    return SteppedImpedanceLpfResult(
        order=order,
        cutoff_freq_mhz=cutoff_freq_mhz,
        z0_ohm=z0_ohm,
        z_high_ohm=z_high_ohm,
        z_low_ohm=z_low_ohm,
        sections=tuple(sections),
        freq_mhz=f_arr,
        s11_db=s11_db,
        s21_db=s21_db,
        s11=s11,
        s21=s21,
        s22=s22,
    )


# ---------------------------------------------------------------------------
# 4. Butterfly / Single Radial-Stub Capacitive LPF (Giannini 1984 / Atwater 1985)
# ---------------------------------------------------------------------------


def _lazy_bessel_jy():  # type: ignore[no-untyped-def]
    from scipy.special import j0, j1, y0, y1

    return j0, j1, y0, y1


def radial_stub_susceptance_siemens(
    *,
    r_inner_mm: float,
    r_outer_mm: float,
    angle_deg: float,
    height_mm: float,
    er: float,
    freq_mhz: float,
    thickness_mm: float = 0.0175,
    butterfly: bool = True,
) -> tuple[float, float, float]:
    """Exact cylindrical TM0 radial-line shunt susceptance B(f) (S) for an open microstrip radial stub.

    Follows Giannini, Sorrentino & Vrba (IEEE MTT, Dec. 1984) and Atwater (IEEE MTT, June 1985)
    with Kirschning open-end fringing extension dr_open at the outer arc.
    Returns ``(susceptance_s, er_eff, dr_open_mm)``.
    """
    j0, j1, y0, y1 = _lazy_bessel_jy()
    alpha_rad = math.radians(max(25.0, min(140.0, float(angle_deg))))
    r_i = max(0.05, float(r_inner_mm))
    r_o = max(r_i + 0.05, float(r_outer_mm))
    w_avg = max(0.08, 0.5 * alpha_rad * (r_i + r_o))
    ms = microstrip_analyze(w_avg, height_mm, er, freq_mhz, thickness_mm)
    dr_open = max(0.02, ms.delta_l_open_mm)
    r_oe = r_o + dr_open

    kd = (2.0 * math.pi * max(1.0, float(freq_mhz)) * 1e6 * math.sqrt(ms.er_eff)) / C0
    xi = max(1e-5, kd * (r_i * 1e-3))
    xo = max(xi + 1e-5, kd * (r_oe * 1e-3))

    z0_r = (ETA0 * (height_mm * 1e-3)) / (alpha_rad * (r_i * 1e-3) * math.sqrt(ms.er_eff))
    num = float(j0(xi) * y1(xo) - y0(xi) * j1(xo))
    den = float(j1(xi) * y1(xo) - y1(xi) * j1(xo))
    if abs(den) < 1e-12:
        den = 1e-12 if den >= 0.0 else -1e-12
    x_in = z0_r * (num / den)
    if abs(x_in) < 1e-4:
        b_single = 1e4 if x_in <= 0.0 else -1e4
    else:
        b_single = -1.0 / x_in
    b_tot = (2.0 if butterfly else 1.0) * b_single
    return b_tot, float(ms.er_eff), float(dr_open)


def _radial_stub_first_tz_mhz(
    r_inner_mm: float,
    r_outer_mm: float,
    dr_open_mm: float,
    er_eff: float,
    f_start_mhz: float,
) -> float:
    """Solve lowest frequency f_tz > f_start where radial stub input reactance X_in = 0 (transmission zero)."""
    j0, j1, y0, y1 = _lazy_bessel_jy()
    r_i_m = max(1e-5, r_inner_mm * 1e-3)
    r_oe_m = max(r_i_m + 1e-5, (r_outer_mm + dr_open_mm) * 1e-3)

    def _num_at_f(f_mhz: float) -> float:
        kd = (2.0 * math.pi * f_mhz * 1e6 * math.sqrt(er_eff)) / C0
        xi = max(1e-5, kd * r_i_m)
        xo = max(xi + 1e-5, kd * r_oe_m)
        return float(j0(xi) * y1(xo) - y0(xi) * j1(xo))

    # First root of J0(k*r_i)*Y1(k*r_oe) - Y0(k*r_i)*J1(k*r_oe) = 0 sits near k*(r_oe - r_i) ~ pi/2
    f_est = C0 / (4.0 * max(1e-4, r_oe_m - r_i_m) * math.sqrt(er_eff)) / 1e6
    f_lo = max(10.0, min(f_start_mhz, 0.35 * f_est))
    v_lo = _num_at_f(f_lo)
    f_step = max(25.0, 0.08 * f_est)
    f_cur = f_lo
    for _ in range(80):
        f_nxt = f_cur + f_step
        v_nxt = _num_at_f(f_nxt)
        if v_lo * v_nxt <= 0.0:
            try:
                return float(_lazy_brentq(_num_at_f, f_cur, f_nxt, xtol=1e-2))
            except Exception:
                return 0.5 * (f_cur + f_nxt)
        f_cur, v_lo = f_nxt, v_nxt
    return max(f_start_mhz * 1.5, f_est)


def synthesize_radial_stub_outer_radius_mm(
    *,
    target_c_pf: float,
    r_inner_mm: float,
    angle_deg: float,
    height_mm: float,
    er: float,
    freq_mhz: float,
    thickness_mm: float = 0.0175,
    butterfly: bool = True,
) -> tuple[float, float, float, float]:
    """Invert Giannini/Atwater radial-line susceptance to find outer radius r_o (mm) for target C (pF).

    Returns ``(r_outer_mm, f_tz_mhz, er_eff, dr_open_mm)``.
    """
    omega = 2.0 * math.pi * max(1.0, float(freq_mhz)) * 1e6
    b_target = omega * max(1e-3, float(target_c_pf)) * 1e-12
    r_i = max(0.08, float(r_inner_mm))

    # Quarter-wave upper ceiling in dielectric (stub self-resonance boundary)
    lambda_d_mm = (C0 / (max(1.0, float(freq_mhz)) * 1e6 * math.sqrt(max(1.0, er)))) * 1e3
    r_max_phys = r_i + 0.24 * lambda_d_mm

    # March outward monotonically from r_i + 0.08 mm to find first bracket where B >= b_target before resonance
    r_lo = r_i + 0.08
    b_lo, er_eff, dr_open = radial_stub_susceptance_siemens(
        r_inner_mm=r_i,
        r_outer_mm=r_lo,
        angle_deg=angle_deg,
        height_mm=height_mm,
        er=er,
        freq_mhz=freq_mhz,
        thickness_mm=thickness_mm,
        butterfly=butterfly,
    )
    if b_lo >= b_target:
        f_tz = _radial_stub_first_tz_mhz(r_i, r_lo, dr_open, er_eff, freq_mhz)
        return r_lo, f_tz, er_eff, dr_open

    r_prev = r_lo
    n_steps = 48
    step = max(0.05, (r_max_phys - r_lo) / n_steps)
    r_hi = r_max_phys
    found = False
    for k in range(1, n_steps + 1):
        r_cur = r_lo + k * step
        b_cur, er_eff, dr_open = radial_stub_susceptance_siemens(
            r_inner_mm=r_i,
            r_outer_mm=r_cur,
            angle_deg=angle_deg,
            height_mm=height_mm,
            er=er,
            freq_mhz=freq_mhz,
            thickness_mm=thickness_mm,
            butterfly=butterfly,
        )
        if b_cur <= 0.0:
            # Crossed radial self-resonance pole; back off slightly inside capacitive branch
            r_hi = max(r_prev + 0.02, r_cur - 0.5 * step)
            found = True
            break
        if b_cur >= b_target:
            r_hi = r_cur
            found = True
            break
        r_prev = r_cur

    if found:
        def _obj(r_mm: float) -> float:
            b_v, _, _ = radial_stub_susceptance_siemens(
                r_inner_mm=r_i,
                r_outer_mm=r_mm,
                angle_deg=angle_deg,
                height_mm=height_mm,
                er=er,
                freq_mhz=freq_mhz,
                thickness_mm=thickness_mm,
                butterfly=butterfly,
            )
            if b_v <= 0.0:
                return 1e3
            return b_v - b_target

        try:
            r_sol = float(_lazy_brentq(_obj, r_prev, r_hi, xtol=1e-4))
        except Exception:
            r_sol = 0.5 * (r_prev + r_hi)
    else:
        r_sol = r_max_phys

    _, er_eff_f, dr_open_f = radial_stub_susceptance_siemens(
        r_inner_mm=r_i,
        r_outer_mm=r_sol,
        angle_deg=angle_deg,
        height_mm=height_mm,
        er=er,
        freq_mhz=freq_mhz,
        thickness_mm=thickness_mm,
        butterfly=butterfly,
    )
    f_tz = _radial_stub_first_tz_mhz(r_i, r_sol, dr_open_f, er_eff_f, freq_mhz)
    return r_sol, f_tz, er_eff_f, dr_open_f


@dataclass(frozen=True)
class RadialStubLpfResult:
    """Butterfly / single radial-stub semi-lumped lowpass filter blueprint and ABCD S-parameters."""

    order: int
    cutoff_freq_mhz: float
    z0_ohm: float
    z_high_ohm: float
    angle_deg: float
    butterfly: bool
    stages: tuple[dict[str, float | int | str | bool], ...]
    freq_mhz: np.ndarray
    s11_db: np.ndarray
    s21_db: np.ndarray
    s11: np.ndarray | None = None
    s21: np.ndarray | None = None
    s22: np.ndarray | None = None


def dimension_radial_stub_lpf(
    *,
    order: int,
    cutoff_freq_mhz: float = 3000.0,
    return_loss_db: float = 20.0,
    z0_ohm: float = 50.0,
    z_high_ohm: float = 105.0,
    angle_deg: float = 60.0,
    butterfly: bool = True,
    er: float = 3.66,
    height_mm: float = 0.508,
    thickness_mm: float = 0.0175,
    min_trace_mm: float | None = None,
    num_points: int = 241,
    max_freq_mult: float = 3.2,
    rejection_goals: Sequence[dict[str, Any] | tuple[float, float | None, float]] | None = None,
) -> RadialStubLpfResult:
    """Synthesize a high-Z inductive line + shunt butterfly/single radial-stub capacitive LPF."""
    if order < 2 or order > 16:
        raise ValueError(f"Radial-stub LPF order must be in [2, 16], got {order}.")
    eff_angle = max(35.0, min(115.0, float(angle_deg)))
    g_vals = _chebyshev_g_values(order, return_loss_db)
    # Odd sections (idx=0,2,4...): series inductive high-Z line; Even (idx=1,3...): shunt radial stub C
    roles: list[Literal["inductor", "capacitor"]] = [
        "inductor" if idx % 2 == 0 else "capacitor" for idx in range(order)
    ]

    eff_z_hi = max(z0_ohm + 12.0, float(z_high_ohm))
    hi_line = microstrip_synthesize_width(eff_z_hi, height_mm, er, cutoff_freq_mhz, thickness_mm)
    if min_trace_mm is not None and min_trace_mm > 0.0 and hi_line.width_mm < min_trace_mm:
        z_lo_b, z_hi_b = z0_ohm + 10.0, eff_z_hi
        for _ in range(20):
            z_mid = 0.5 * (z_lo_b + z_hi_b)
            if microstrip_synthesize_width(z_mid, height_mm, er, cutoff_freq_mhz, thickness_mm).width_mm >= min_trace_mm:
                z_lo_b = z_mid
            else:
                z_hi_b = z_mid
        eff_z_hi = math.floor(z_lo_b * 10.0) / 10.0
        hi_line = microstrip_synthesize_width(eff_z_hi, height_mm, er, cutoff_freq_mhz, thickness_mm)

    feed_line = microstrip_synthesize_width(z0_ohm, height_mm, er, cutoff_freq_mhz, thickness_mm)
    omega_c = 2.0 * math.pi * cutoff_freq_mhz * 1e6
    beta_hi = (2.0 * math.pi) / (hi_line.lambda_g_mm * 1e-3)
    w_neck = max(hi_line.width_mm, min(feed_line.width_mm, 1.35 * hi_line.width_mm))
    hub_line = microstrip_analyze(w_neck, height_mm, er, cutoff_freq_mhz, thickness_mm)
    beta_hub = (2.0 * math.pi) / (hub_line.lambda_g_mm * 1e-3)
    r_inner = max(0.18, w_neck / (2.0 * math.sin(math.radians(0.5 * eff_angle))))

    # Even-order Chebyshev prototypes require unequal termination unless symmetrized for 50-Ohm equal ports
    g_sym = (
        [math.sqrt(g_vals[k] * g_vals[order - 1 - k]) for k in range(order)]
        if order % 2 == 0
        else list(g_vals)
    )

    # Parasitic-compensated initial sizing (accounts for high-Z line shunt susceptance and hub delay)
    l_ind_init = [
        max(0.35, (math.asin(min(0.95, max(0.04, (gk * z0_ohm) / eff_z_hi))) / beta_hi) * 1e3)
        if roles[idx] == "inductor"
        else 0.0
        for idx, gk in enumerate(g_sym)
    ]
    b_hub_c = (1.0 / max(hub_line.z0_ohm, 5.0)) * math.tan(min(1.2, beta_hub * w_neck * 1e-3))
    x_hub_half = hub_line.z0_ohm * math.tan(min(1.2, 0.5 * beta_hub * w_neck * 1e-3))
    c_eff_pf = [0.0] * order
    for _ in range(6):
        for idx, gk in enumerate(g_sym):
            if roles[idx] == "inductor":
                x_par = 0.0
                if idx - 1 >= 0:
                    x_par += x_hub_half
                if idx + 1 < order:
                    x_par += x_hub_half
                x_tar = max(0.15 * gk * z0_ohm, gk * z0_ohm - x_par)
                sin_arg = min(0.95, max(0.03, x_tar / eff_z_hi))
                l_new = max(0.25, (math.asin(sin_arg) / beta_hi) * 1e3)
                l_ind_init[idx] = 0.5 * l_ind_init[idx] + 0.5 * l_new
            else:
                b_par = b_hub_c
                if idx - 1 >= 0:
                    b_par += (1.0 / eff_z_hi) * math.tan(min(1.2, 0.5 * beta_hi * l_ind_init[idx - 1] * 1e-3))
                if idx + 1 < order:
                    b_par += (1.0 / eff_z_hi) * math.tan(min(1.2, 0.5 * beta_hi * l_ind_init[idx + 1] * 1e-3))
                b_tar = max(0.12 * (gk / z0_ohm), (gk / z0_ohm) - b_par)
                c_eff_pf[idx] = (b_tar / omega_c) * 1e12

    stages_raw: list[dict[str, float | int | str | bool]] = []
    for idx, gk in enumerate(g_sym):
        if roles[idx] == "inductor":
            l_mm = max(0.25, l_ind_init[idx])
            l_nh = (eff_z_hi * math.sin(min(1.45, beta_hi * l_mm * 1e-3)) / omega_c) * 1e9
            stages_raw.append(
                {
                    "index": idx + 1,
                    "role": "inductor",
                    "z_ohm": round(eff_z_hi, 2),
                    "width_mm": round(hi_line.width_mm, 4),
                    "length_mm": round(l_mm, 4),
                    "l_eq_nh": round(l_nh, 4),
                    "er_eff": round(hi_line.er_eff, 4),
                }
            )
        else:
            c_pf = max(0.05, c_eff_pf[idx])
            r_o, f_tz, er_eff_r, dr_open_r = synthesize_radial_stub_outer_radius_mm(
                target_c_pf=c_pf,
                r_inner_mm=r_inner,
                angle_deg=eff_angle,
                height_mm=height_mm,
                er=er,
                freq_mhz=cutoff_freq_mhz,
                thickness_mm=thickness_mm,
                butterfly=butterfly,
            )
            stages_raw.append(
                {
                    "index": idx + 1,
                    "role": "radial_capacitor",
                    "z_ohm": round(hub_line.z0_ohm, 2),
                    "width_mm": round(w_neck, 4),
                    "length_mm": round(r_o, 4),
                    "r_inner_mm": round(r_inner, 4),
                    "r_outer_mm": round(r_o, 4),
                    "angle_deg": round(eff_angle, 2),
                    "butterfly": bool(butterfly),
                    "c_eq_pf": round(c_pf, 4),
                    "f_tz_mhz": round(f_tz, 1),
                    "er_eff": round(er_eff_r, 4),
                    "dr_open_mm": round(dr_open_r, 4),
                }
            )

    def _enforce_radial_non_collision() -> None:
        nonlocal eff_angle, r_inner
        min_clr = max(0.25, float(min_trace_mm or 0.12) + 0.15)
        for _ in range(4):
            half_sin = math.sin(math.radians(0.5 * eff_angle))
            changed = False
            for k in range(1, order - 1, 2):
                if k + 2 < order and stages_raw[k]["role"] == "radial_capacitor" and stages_raw[k + 2]["role"] == "radial_capacitor":
                    ro_a = float(stages_raw[k]["r_outer_mm"])
                    ro_b = float(stages_raw[k + 2]["r_outer_mm"])
                    l_between = float(stages_raw[k + 1]["length_mm"])
                    w_n = float(stages_raw[k]["width_mm"])
                    need_center_dist = ro_a * half_sin + ro_b * half_sin + min_clr
                    cur_center_dist = w_n + l_between
                    if cur_center_dist < need_center_dist - 1e-4:
                        max_sin = max(0.28, (cur_center_dist - min_clr) / max(ro_a + ro_b, 0.2))
                        new_angle = max(35.0, round(math.degrees(2.0 * math.asin(min(0.95, max_sin))), 1))
                        if new_angle < eff_angle - 0.05:
                            eff_angle = new_angle
                            r_inner = max(0.18, w_neck / (2.0 * math.sin(math.radians(0.5 * eff_angle))))
                            for st in stages_raw:
                                if st["role"] == "radial_capacitor":
                                    r_o_new, f_tz_new, er_new, dr_new = synthesize_radial_stub_outer_radius_mm(
                                        target_c_pf=float(st["c_eq_pf"]),
                                        r_inner_mm=r_inner,
                                        angle_deg=eff_angle,
                                        height_mm=height_mm,
                                        er=er,
                                        freq_mhz=cutoff_freq_mhz,
                                        thickness_mm=thickness_mm,
                                        butterfly=butterfly,
                                    )
                                    st["angle_deg"] = eff_angle
                                    st["r_inner_mm"] = round(r_inner, 4)
                                    st["r_outer_mm"] = round(r_o_new, 4)
                                    st["length_mm"] = round(r_o_new, 4)
                                    st["f_tz_mhz"] = round(f_tz_new, 1)
                                    st["er_eff"] = round(er_new, 4)
                                    st["dr_open_mm"] = round(dr_new, 4)
                            changed = True
                            break
                        else:
                            # Angle already at 35 deg floor: enforce minimum spacing on intervening inductive line
                            req_l = round(max(l_between, need_center_dist - w_n + 0.02), 4)
                            if req_l > l_between + 1e-4:
                                stages_raw[k + 1]["length_mm"] = req_l
                                changed = True
            if not changed:
                break

    _enforce_radial_non_collision()

    # Exact wideband 2x2 ABCD response with through-line hub + cylindrical Bessel/Neumann radial-stub admittances
    j0, j1, y0, y1 = _lazy_bessel_jy()
    z_hub = float(hub_line.z0_ohm)
    er_hub = float(hub_line.er_eff)
    half_hub_m = 0.5 * w_neck * 1e-3

    def _eval_radial_abcd_full(
        dim_vec: np.ndarray, freq_vec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_f = freq_vec.size
        a_t = np.ones(n_f, dtype=np.complex128)
        b_t = np.zeros(n_f, dtype=np.complex128)
        c_t = np.zeros(n_f, dtype=np.complex128)
        d_t = np.ones(n_f, dtype=np.complex128)

        bl_hub = (2.0 * math.pi * freq_vec * 1e6 * math.sqrt(er_hub) / C0) * half_hub_m
        ch_hub = np.cos(bl_hub)
        sh_hub = np.sin(bl_hub)
        bh_hub = 1j * z_hub * sh_hub
        yh_hub = (1j / z_hub) * sh_hub

        for k_s, st in enumerate(stages_raw):
            val_mm = float(dim_vec[k_s])
            if st["role"] == "inductor":
                bl = (2.0 * math.pi * freq_vec * 1e6 * math.sqrt(hi_line.er_eff) / C0) * (val_mm * 1e-3)
                cb = np.cos(bl)
                sb = np.sin(bl)
                bs = 1j * eff_z_hi * sb
                cs = (1j / eff_z_hi) * sb
                a_t, b_t, c_t, d_t = (
                    a_t * cb + b_t * cs,
                    a_t * bs + b_t * cb,
                    c_t * cb + d_t * cs,
                    c_t * bs + d_t * cb,
                )
            else:
                er_s = float(st["er_eff"])
                r_i_m = float(st["r_inner_mm"]) * 1e-3
                r_oe_m = (val_mm + float(st["dr_open_mm"])) * 1e-3
                ang_r = math.radians(float(st["angle_deg"]))
                kd = (2.0 * math.pi * freq_vec * 1e6 * math.sqrt(er_s)) / C0
                xi = np.maximum(1e-5, kd * r_i_m)
                xo = np.maximum(xi + 1e-5, kd * r_oe_m)
                z0_r = (ETA0 * (height_mm * 1e-3)) / (ang_r * r_i_m * math.sqrt(er_s))
                num_arr = j0(xi) * y1(xo) - y0(xi) * j1(xo)
                den_arr = j1(xi) * y1(xo) - y1(xi) * j1(xo)
                den_safe = np.where(np.abs(den_arr) < 1e-12, 1e-12, den_arr)
                x_in = z0_r * (num_arr / den_safe)
                x_safe = np.where(np.abs(x_in) < 1e-3, np.where(x_in <= 0.0, -1e-3, 1e-3), x_in)
                b_shunt = (-1.0 / x_safe) * (2.0 if bool(st["butterfly"]) else 1.0)
                y_sh = 1j * b_shunt
                # Cascade: half_hub -> shunt radial stub -> half_hub
                a_t, b_t, c_t, d_t = (
                    a_t * ch_hub + b_t * yh_hub,
                    a_t * bh_hub + b_t * ch_hub,
                    c_t * ch_hub + d_t * yh_hub,
                    c_t * bh_hub + d_t * ch_hub,
                )
                a_t, c_t = a_t + b_t * y_sh, c_t + d_t * y_sh
                a_t, b_t, c_t, d_t = (
                    a_t * ch_hub + b_t * yh_hub,
                    a_t * bh_hub + b_t * ch_hub,
                    c_t * ch_hub + d_t * yh_hub,
                    c_t * bh_hub + d_t * ch_hub,
                )

        den = a_t + b_t / z0_ohm + c_t * z0_ohm + d_t
        return (
            (a_t + b_t / z0_ohm - c_t * z0_ohm - d_t) / den,
            2.0 / den,
            (-a_t + b_t / z0_ohm - c_t * z0_ohm + d_t) / den,
        )

    def _eval_radial_abcd(dim_vec: np.ndarray, freq_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s11_o, s21_o, _ = _eval_radial_abcd_full(dim_vec, freq_vec)
        return s11_o, s21_o

    goal_freqs, goal_attns, goal_centers, max_goal_f = _expand_lpf_rejection_goals(
        rejection_goals, cutoff_freq_mhz
    )
    has_goals = goal_freqs.size > 0

    # Bounded least-squares polish to achieve exact Chebyshev RL & cutoff (+ user stopband rejection goals)
    try:
        from scipy.optimize import least_squares as _scipy_lsq

        eps_sq = 1.0 / max(1e-6, 10.0 ** (float(return_loss_db) / 10.0) - 1.0)
        s11_max_target = math.sqrt(eps_sq / (1.0 + eps_sq))
        w_opt = np.concatenate([np.linspace(0.05, 1.0, 35), np.linspace(1.15, 2.0, 14)])
        f_opt = w_opt * cutoff_freq_mhz
        pb_mask = w_opt <= 1.0
        sb_mask = ~pb_mask
        tn_opt = np.where(
            pb_mask,
            np.cos(order * np.arccos(np.clip(w_opt, -1.0, 1.0))),
            np.cosh(order * np.arccosh(np.maximum(w_opt, 1.0))),
        )
        s21_target_sb = 1.0 / np.sqrt(1.0 + eps_sq * tn_opt[sb_mask] ** 2)
        # Unlock asymmetric stagger-tuned stub radii when optimizing explicit stopband rejection goals
        is_odd = (order % 2) == 1 and not has_goals
        n_half = (order + 1) // 2

        lambda_d_fc_mm = (C0 / (max(1.0, float(cutoff_freq_mhz)) * 1e6 * math.sqrt(max(1.0, er)))) * 1e3
        dim_init = np.array(
            [
                float(st["length_mm"]) if st["role"] == "inductor" else float(st["r_outer_mm"])
                for st in stages_raw
            ],
            dtype=np.float64,
        )
        lb_full = np.array(
            [
                0.22 if st["role"] == "inductor" else max(float(st["r_inner_mm"]) + 0.14, 0.35)
                for st in stages_raw
            ],
            dtype=np.float64,
        )
        ub_full = np.array(
            [
                max(float(dim_init[k_s]) * 2.2, 0.24 * hi_line.lambda_g_mm)
                if st["role"] == "inductor"
                else min(
                    float(st["r_inner_mm"]) + 0.235 * lambda_d_fc_mm,
                    max(float(dim_init[k_s]) * (1.85 if has_goals else 1.45), float(st["r_inner_mm"]) + 0.40),
                )
                for k_s, st in enumerate(stages_raw)
            ],
            dtype=np.float64,
        )
        ub_full = np.maximum(ub_full, lb_full + 0.08)
        dim_init = np.clip(dim_init, lb_full + 1e-4, ub_full - 1e-4)

        def _expand_dim(x_p: np.ndarray) -> np.ndarray:
            if not is_odd:
                return x_p
            return np.concatenate([x_p, x_p[order - n_half - 1 :: -1]])

        x0_p = dim_init[:n_half] if is_odd else dim_init
        lb_p = lb_full[:n_half] if is_odd else lb_full
        ub_p = ub_full[:n_half] if is_odd else ub_full

        def _rad_resid(x_p: np.ndarray) -> np.ndarray:
            d_full = _expand_dim(x_p)
            s11_p, s21_p = _eval_radial_abcd(d_full, f_opt)
            pb_excess = np.maximum(0.0, np.abs(s11_p[pb_mask]) - s11_max_target)
            edge_err = np.array([abs(s11_p[pb_mask][-1]) - s11_max_target]) * 0.6
            sb_err = (
                np.maximum(0.0, np.abs(s21_p[sb_mask]) - s21_target_sb) * 0.9
                if has_goals
                else (np.abs(s21_p[sb_mask]) - s21_target_sb) * 1.2
            )
            parts_r = [pb_excess * 4.5, edge_err, sb_err]
            if has_goals:
                _, s21_g = _eval_radial_abcd(d_full, goal_freqs)
                s21_g_db = 20.0 * np.log10(np.maximum(np.abs(s21_g), 1e-12))
                goal_excess = np.maximum(0.0, s21_g_db + goal_attns) / 8.0 * 6.5
                parts_r.append(goal_excess)
            return np.concatenate(parts_r)

        opt_res = _scipy_lsq(_rad_resid, x0_p, bounds=(lb_p, ub_p), max_nfev=130 if has_goals else 80)
        if has_goals and goal_centers:
            # Second start: quarter-wave TZ-guided stub outer radii aimed directly at user suppression frequencies
            x_tz = dim_init.copy()
            cap_idxs = [k_s for k_s, st in enumerate(stages_raw) if st["role"] != "inductor"]
            for ci_pos, k_cap in enumerate(cap_idxs):
                f_tar = goal_centers[ci_pos % len(goal_centers)]
                st_c = stages_raw[k_cap]
                er_c = max(1.0, float(st_c["er_eff"]))
                r_i_c = float(st_c["r_inner_mm"])
                dr_c = float(st_c["dr_open_mm"])
                r_tz = r_i_c + (C0 / (4.0 * max(1.0, f_tar) * 1e6 * math.sqrt(er_c))) * 1e3 - dr_c
                x_tz[k_cap] = min(float(ub_full[k_cap]) - 1e-4, max(float(lb_full[k_cap]) + 1e-4, r_tz))
            opt_res2 = _scipy_lsq(_rad_resid, x_tz, bounds=(lb_p, ub_p), max_nfev=130)
            if np.all(np.isfinite(opt_res2.x)) and float(opt_res2.cost) < float(opt_res.cost):
                opt_res = opt_res2

        if np.all(np.isfinite(opt_res.x)):
            dim_sol = _expand_dim(opt_res.x)
            for k_s, st in enumerate(stages_raw):
                v_s = float(dim_sol[k_s])
                if st["role"] == "inductor":
                    st["length_mm"] = round(v_s, 4)
                    st["l_eq_nh"] = round((eff_z_hi * math.sin(min(1.45, beta_hi * v_s * 1e-3)) / omega_c) * 1e9, 4)
                else:
                    r_i_s = float(st["r_inner_mm"])
                    ang_s = float(st["angle_deg"])
                    b_s, er_s, dr_s = radial_stub_susceptance_siemens(
                        r_inner_mm=r_i_s,
                        r_outer_mm=v_s,
                        angle_deg=ang_s,
                        height_mm=height_mm,
                        er=er,
                        freq_mhz=cutoff_freq_mhz,
                        thickness_mm=thickness_mm,
                        butterfly=butterfly,
                    )
                    f_tz_s = _radial_stub_first_tz_mhz(r_i_s, v_s, dr_s, er_s, cutoff_freq_mhz)
                    st["r_outer_mm"] = round(v_s, 4)
                    st["length_mm"] = round(v_s, 4)
                    st["c_eq_pf"] = round((max(0.0, b_s) / omega_c) * 1e12, 4)
                    st["f_tz_mhz"] = round(f_tz_s, 1)
                    st["er_eff"] = round(er_s, 4)
                    st["dr_open_mm"] = round(dr_s, 4)
            _enforce_radial_non_collision()
    except Exception:
        pass

    eff_f_max = max(max_freq_mult * cutoff_freq_mhz, 1.15 * max_goal_f) if has_goals else (max_freq_mult * cutoff_freq_mhz)
    f_start = min(max(1e-3, 0.02 * cutoff_freq_mhz), 0.5 * cutoff_freq_mhz)
    f_arr = np.linspace(f_start, eff_f_max, num_points, dtype=np.float64)
    final_dims = np.array(
        [
            float(st["length_mm"]) if st["role"] == "inductor" else float(st["r_outer_mm"])
            for st in stages_raw
        ],
        dtype=np.float64,
    )
    s11, s21, s22 = _eval_radial_abcd_full(final_dims, f_arr)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))

    return RadialStubLpfResult(
        order=order,
        cutoff_freq_mhz=cutoff_freq_mhz,
        z0_ohm=z0_ohm,
        z_high_ohm=eff_z_hi,
        angle_deg=eff_angle,
        butterfly=butterfly,
        stages=tuple(stages_raw),
        freq_mhz=f_arr,
        s11_db=s11_db,
        s21_db=s21_db,
        s11=s11,
        s21=s21,
        s22=s22,
    )


# ---------------------------------------------------------------------------
# 5. Planar Ring / Loop Inductor Semi-Lumped LPF (Mohan 1999 + Grover Image)
# ---------------------------------------------------------------------------


def planar_loop_inductance_nh(
    *,
    d_out_mm: float,
    width_mm: float,
    height_mm: float,
    shape: Literal["square", "octagonal"] = "octagonal",
) -> float:
    """Single-layer open-bottom planar Ω-arch loop inductance (nH) over ground plane at distance h.

    Combines Mohan et al. (IEEE JSSC Oct. 1999, Table II) Current-Sheet free-space formula
    with Grover (1946) coaxial-square ground-plane image mutual inductance subtraction, scaled
    by the 3-sided open-arch geometric factor (0.75) matching the hole-free PCB ribbon layout.
    """
    c1, c2, c3, c4 = (1.07, 2.29, 0.0, 0.19) if shape == "octagonal" else (1.27, 2.07, 0.18, 0.13)
    arch_factor = 0.75
    w = max(0.05, float(width_mm))
    d_o = max(2.25 * w, float(d_out_mm))
    d_in = max(0.25 * w, d_o - 2.0 * w)
    d_avg = 0.5 * (d_o + d_in)
    rho = min(0.92, max(1e-3, (d_o - d_in) / max(d_o + d_in, 1e-6)))
    l_free_h = arch_factor * 0.5 * MU0 * (d_avg * 1e-3) * c1 * (math.log(c2 / rho) + c3 * rho + c4 * rho * rho)

    # Exact coaxial square loop image mutual inductance at vertical distance z = 2*h
    a_m = (0.9102 if shape == "octagonal" else 1.0) * d_avg * 1e-3
    z_m = max(1e-5, 2.0 * float(height_mm) * 1e-3)
    r1 = math.hypot(a_m, z_m)
    r2 = math.sqrt(2.0 * a_m * a_m + z_m * z_m)
    arg_ln = max(1.0, ((a_m + r1) / max(a_m + r2, 1e-12)) * (r1 / z_m))
    m_img_h = arch_factor * (2.0 * MU0 * a_m / math.pi) * (math.log(arg_ln) + (r2 - 2.0 * r1 + z_m) / max(a_m, 1e-12))
    return max(0.02, (l_free_h - max(0.0, m_img_h)) * 1e9)


def synthesize_planar_loop_outer_mm(
    *,
    target_l_nh: float,
    width_mm: float,
    height_mm: float,
    shape: Literal["square", "octagonal"] = "octagonal",
) -> float:
    """Invert ``planar_loop_inductance_nh`` via monotonic Brent search to obtain loop outer side d_out (mm)."""
    w = max(0.06, float(width_mm))
    d_lo = max(2.6 * w, 0.45)
    if planar_loop_inductance_nh(d_out_mm=d_lo, width_mm=w, height_mm=height_mm, shape=shape) >= target_l_nh:
        return d_lo
    d_hi = d_lo * 2.0
    while (
        planar_loop_inductance_nh(d_out_mm=d_hi, width_mm=w, height_mm=height_mm, shape=shape) < target_l_nh
        and d_hi < 80.0
    ):
        d_hi *= 1.6
    try:
        return float(
            _lazy_brentq(
                lambda d: planar_loop_inductance_nh(d_out_mm=d, width_mm=w, height_mm=height_mm, shape=shape)
                - target_l_nh,
                d_lo,
                d_hi,
                xtol=1e-4,
            )
        )
    except Exception:
        return 0.5 * (d_lo + d_hi)


@dataclass(frozen=True)
class SpiralLcLpfResult:
    """Semi-lumped planar LC LPF (T-stub shunt open-stub OR ring/loop inductor) blueprint & ABCD response."""

    order: int
    cutoff_freq_mhz: float
    z0_ohm: float
    z_high_ohm: float
    z_low_ohm: float
    shape: Literal["t_stub", "square", "octagonal"]
    stages: tuple[dict[str, float | int | str], ...]
    freq_mhz: np.ndarray
    s11_db: np.ndarray
    s21_db: np.ndarray
    s11: np.ndarray | None = None
    s21: np.ndarray | None = None
    s22: np.ndarray | None = None


def t_stub_shunt_susceptance_siemens(
    *,
    z_neck_ohm: float,
    er_eff_neck: float,
    l_neck_mm: float,
    z_patch_ohm: float,
    er_eff_patch: float,
    l_patch_mm: float,
    dr_open_mm: float,
    freq_mhz: float,
) -> float:
    """Exact distributed shunt susceptance B_stub(f) (S) of a T-shaped open stepped-impedance stub."""
    omega = 2.0 * math.pi * max(1.0, float(freq_mhz)) * 1e6
    th_n = (omega * math.sqrt(max(1.0, er_eff_neck)) / C0) * (max(0.0, l_neck_mm) * 1e-3)
    th_p = (omega * math.sqrt(max(1.0, er_eff_patch)) / C0) * (max(0.01, l_patch_mm + dr_open_mm) * 1e-3)
    sn, cn = math.sin(th_n), math.cos(th_n)
    sp, cp = math.sin(th_p), math.cos(th_p)
    num = z_neck_ohm * sp * cn + z_patch_ohm * cp * sn
    den = z_patch_ohm * cp * cn - z_neck_ohm * sp * sn
    if abs(den) < 1e-9:
        den = 1e-9 if den >= 0.0 else -1e-9
    return float(num / (z_neck_ohm * den))


def _t_stub_first_tz_mhz(
    *,
    z_neck_ohm: float,
    er_eff_neck: float,
    l_neck_mm: float,
    z_patch_ohm: float,
    er_eff_patch: float,
    l_patch_mm: float,
    dr_open_mm: float,
    ref_freq_mhz: float,
) -> float:
    """First finite stopband transmission zero f_tz (MHz) where Z_patch*cos(th_p)*cos(th_n) = Z_neck*sin(th_p)*sin(th_n)."""
    kn = (2.0 * math.pi * 1e6 * math.sqrt(max(1.0, er_eff_neck)) / C0) * (max(0.0, l_neck_mm) * 1e-3)
    kp = (2.0 * math.pi * 1e6 * math.sqrt(max(1.0, er_eff_patch)) / C0) * (max(0.01, l_patch_mm + dr_open_mm) * 1e-3)

    def _den(f_mhz: float) -> float:
        th_n = kn * f_mhz
        th_p = kp * f_mhz
        return z_patch_ohm * math.cos(th_p) * math.cos(th_n) - z_neck_ohm * math.sin(th_p) * math.sin(th_n)

    f_lo = max(10.0, 0.2 * ref_freq_mhz)
    f_step = max(20.0, 0.05 * ref_freq_mhz)
    f_max = max(f_lo + 100.0, 8.0 * ref_freq_mhz)
    f_prev = f_lo
    d_prev = _den(f_prev)
    f_cur = f_prev + f_step
    while f_cur <= f_max:
        d_cur = _den(f_cur)
        if d_prev * d_cur <= 0.0:
            lo, hi, dlo = f_prev, f_cur, d_prev
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                dmid = _den(mid)
                if dlo * dmid <= 0.0:
                    hi = mid
                else:
                    lo, dlo = mid, dmid
            return round(0.5 * (lo + hi), 1)
        f_prev, d_prev = f_cur, d_cur
        f_cur += f_step
    return round(3.0 * ref_freq_mhz, 1)


def _dimension_t_stub_semi_lumped_lpf(
    *,
    order: int,
    cutoff_freq_mhz: float,
    return_loss_db: float,
    z0_ohm: float,
    z_high_ohm: float,
    z_low_ohm: float,
    er: float,
    height_mm: float,
    thickness_mm: float,
    min_trace_mm: float | None,
    num_points: int,
    max_freq_mult: float,
    rejection_goals: Sequence[dict[str, Any] | tuple[float, float | None, float]] | None = None,
) -> SpiralLcLpfResult:
    """Synthesize a Semi-Lumped T-Stub (Stepped-Impedance Shunt Open-Stub) LPF.

    Physical layout: horizontal high-Z narrow inductive main line with alternating +Y / -Y
    T-shaped shunt open-circuited capacitive stubs (narrow vertical neck + wide horizontal
    rectangular low-Z capacitive patch), producing sharp elliptic-like stopband notches.
    """
    g_vals = _chebyshev_g_values(order, return_loss_db)
    g_sym = (
        [math.sqrt(g_vals[k] * g_vals[order - 1 - k]) for k in range(order)]
        if order % 2 == 0
        else list(g_vals)
    )
    roles: list[Literal["inductor", "capacitor"]] = [
        "inductor" if idx % 2 == 0 else "capacitor" for idx in range(order)
    ]

    feed_line = microstrip_synthesize_width(z0_ohm, height_mm, er, cutoff_freq_mhz, thickness_mm)
    eff_z_hi = max(z0_ohm + 15.0, float(z_high_ohm))
    hi_line = microstrip_synthesize_width(eff_z_hi, height_mm, er, cutoff_freq_mhz, thickness_mm)
    if min_trace_mm is not None and min_trace_mm > 0.0 and hi_line.width_mm < min_trace_mm:
        z_lo_b, z_hi_b = z0_ohm + 10.0, eff_z_hi
        for _ in range(20):
            z_mid = 0.5 * (z_lo_b + z_hi_b)
            if microstrip_synthesize_width(z_mid, height_mm, er, cutoff_freq_mhz, thickness_mm).width_mm >= min_trace_mm:
                z_lo_b = z_mid
            else:
                z_hi_b = z_mid
        eff_z_hi = math.floor(z_lo_b * 10.0) / 10.0
        hi_line = microstrip_synthesize_width(eff_z_hi, height_mm, er, cutoff_freq_mhz, thickness_mm)

    omega_c = 2.0 * math.pi * cutoff_freq_mhz * 1e6
    beta_hi = (2.0 * math.pi) / (hi_line.lambda_g_mm * 1e-3)
    w_neck = hi_line.width_mm
    min_clr = max(0.25, float(min_trace_mm or 0.12) + 0.18)
    # Exact CAD port-feed clearance floor for any outer stub overhanging Port 1 / Port 2
    min_ln_port = max(0.30, 0.5 * feed_line.width_mm - 0.5 * w_neck + min_clr)
    # Vertical narrow neck clears Port 1/2 feed edge while remaining well below quarter-wave at fc
    l_neck_nom = max(
        min_ln_port,
        min(
            0.068 * hi_line.lambda_g_mm,
            max(min_ln_port, min(2.20, 0.045 * hi_line.lambda_g_mm)),
        ),
    )

    # Estimate minimum main-line inductive segment length to keep same-side T-patches collision-free along X
    min_g_ind = min(g_sym[k] for k in range(order) if roles[k] == "inductor")
    l_ind_est = max(0.35, (math.asin(min(0.95, max(0.04, (min_g_ind * z0_ohm) / eff_z_hi))) / beta_hi) * 1e3)
    max_patch_w = max(
        1.6 * w_neck,
        min(0.26 * feed_line.lambda_g_mm, 0.80 * (2.0 * l_ind_est + 2.0 * w_neck) - min_clr),
    )
    eff_z_lo = min(z0_ohm - 6.0, max(12.0, float(z_low_ohm)))
    lo_line = microstrip_synthesize_width(eff_z_lo, height_mm, er, cutoff_freq_mhz, thickness_mm)
    if lo_line.width_mm > max_patch_w and eff_z_lo < min(z0_ohm - 4.0, 44.0):
        z_a, z_b = eff_z_lo, min(z0_ohm - 4.0, 44.0)
        for _ in range(20):
            z_m = 0.5 * (z_a + z_b)
            if microstrip_synthesize_width(z_m, height_mm, er, cutoff_freq_mhz, thickness_mm).width_mm > max_patch_w:
                z_a = z_m
            else:
                z_b = z_m
        eff_z_lo = math.ceil(z_b * 10.0) / 10.0
        lo_line = microstrip_synthesize_width(eff_z_lo, height_mm, er, cutoff_freq_mhz, thickness_mm)

    beta_lo = (2.0 * math.pi) / (lo_line.lambda_g_mm * 1e-3)
    dr_open_lo = lo_line.delta_l_open_mm
    w_patch = max(1.45 * w_neck, lo_line.width_mm)
    th_n_c = beta_hi * (l_neck_nom * 1e-3)
    tan_n_c = math.tan(min(1.2, th_n_c))
    b_hub_c = (1.0 / eff_z_hi) * math.tan(min(1.2, beta_hi * w_neck * 1e-3))
    x_hub_half = eff_z_hi * math.tan(min(1.2, 0.5 * beta_hi * w_neck * 1e-3))

    # Parasitic-compensated initial sizing
    l_ind_init = [
        max(0.30, (math.asin(min(0.95, max(0.04, (gk * z0_ohm) / eff_z_hi))) / beta_hi) * 1e3)
        if roles[idx] == "inductor"
        else 0.0
        for idx, gk in enumerate(g_sym)
    ]
    l_patch_init = [0.0] * order
    for _ in range(6):
        for idx, gk in enumerate(g_sym):
            if roles[idx] == "inductor":
                x_par = (x_hub_half if idx - 1 >= 0 else 0.0) + (x_hub_half if idx + 1 < order else 0.0)
                x_tar = max(0.15 * gk * z0_ohm, gk * z0_ohm - x_par)
                l_new = max(0.25, (math.asin(min(0.95, max(0.03, x_tar / eff_z_hi))) / beta_hi) * 1e3)
                l_ind_init[idx] = 0.5 * l_ind_init[idx] + 0.5 * l_new
            else:
                b_par = b_hub_c
                if idx - 1 >= 0:
                    b_par += (1.0 / eff_z_hi) * math.tan(min(1.2, 0.5 * beta_hi * l_ind_init[idx - 1] * 1e-3))
                if idx + 1 < order:
                    b_par += (1.0 / eff_z_hi) * math.tan(min(1.2, 0.5 * beta_hi * l_ind_init[idx + 1] * 1e-3))
                b_tar = max(0.12 * (gk / z0_ohm), (gk / z0_ohm) - b_par)
                # Closed-form inversion of T-stub susceptance at fc for patch electrical length theta_p
                tan_p = (eff_z_lo / eff_z_hi) * max(0.02, (eff_z_hi * b_tar - tan_n_c) / max(0.15, 1.0 + eff_z_hi * b_tar * tan_n_c))
                th_p = math.atan(min(6.0, tan_p))
                l_patch_init[idx] = max(0.25, (th_p / beta_lo) * 1e3 - dr_open_lo)

    stages_raw: list[dict[str, float | int | str]] = []
    for idx, gk in enumerate(g_sym):
        if roles[idx] == "inductor":
            l_mm = max(0.25, l_ind_init[idx])
            l_nh = (eff_z_hi * math.sin(min(1.45, beta_hi * l_mm * 1e-3)) / omega_c) * 1e9
            stages_raw.append(
                {
                    "index": idx + 1,
                    "role": "inductor",
                    "shape": "t_stub",
                    "z_ohm": round(eff_z_hi, 2),
                    "width_mm": round(hi_line.width_mm, 4),
                    "length_mm": round(l_mm, 4),
                    "l_eq_nh": round(l_nh, 4),
                    "er_eff": round(hi_line.er_eff, 4),
                }
            )
        else:
            lp_mm = max(0.25, l_patch_init[idx])
            b_fc = t_stub_shunt_susceptance_siemens(
                z_neck_ohm=eff_z_hi,
                er_eff_neck=hi_line.er_eff,
                l_neck_mm=l_neck_nom,
                z_patch_ohm=eff_z_lo,
                er_eff_patch=lo_line.er_eff,
                l_patch_mm=lp_mm,
                dr_open_mm=dr_open_lo,
                freq_mhz=cutoff_freq_mhz,
            )
            f_tz = _t_stub_first_tz_mhz(
                z_neck_ohm=eff_z_hi,
                er_eff_neck=hi_line.er_eff,
                l_neck_mm=l_neck_nom,
                z_patch_ohm=eff_z_lo,
                er_eff_patch=lo_line.er_eff,
                l_patch_mm=lp_mm,
                dr_open_mm=dr_open_lo,
                ref_freq_mhz=cutoff_freq_mhz,
            )
            stages_raw.append(
                {
                    "index": idx + 1,
                    "role": "t_stub_capacitor",
                    "shape": "t_stub",
                    "z_ohm": round(eff_z_lo, 2),
                    "z_neck_ohm": round(eff_z_hi, 2),
                    "width_mm": round(w_patch, 4),
                    "length_mm": round(lp_mm, 4),
                    "w_neck_mm": round(w_neck, 4),
                    "l_neck_mm": round(l_neck_nom, 4),
                    "w_patch_mm": round(w_patch, 4),
                    "l_patch_mm": round(lp_mm, 4),
                    "c_eq_pf": round((max(0.0, b_fc) / omega_c) * 1e12, 4),
                    "f_tz_mhz": round(f_tz, 1),
                    "er_eff": round(lo_line.er_eff, 4),
                    "er_eff_neck": round(hi_line.er_eff, 4),
                    "dr_open_mm": round(dr_open_lo, 4),
                }
            )

    half_hub_m = 0.5 * w_neck * 1e-3
    goal_freqs, goal_attns, goal_centers, max_goal_f = _expand_lpf_rejection_goals(
        rejection_goals, cutoff_freq_mhz
    )
    has_goals = goal_freqs.size > 0
    cap_indices = [k_s for k_s, st in enumerate(stages_raw) if st["role"] != "inductor"]

    def _eval_t_stub_abcd_full(
        dim_vec: np.ndarray,
        freq_vec: np.ndarray,
        neck_vec: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_f = freq_vec.size
        a_t = np.ones(n_f, dtype=np.complex128)
        b_t = np.zeros(n_f, dtype=np.complex128)
        c_t = np.zeros(n_f, dtype=np.complex128)
        d_t = np.ones(n_f, dtype=np.complex128)
        omega_arr = 2.0 * math.pi * freq_vec * 1e6

        bl_hub = (omega_arr * math.sqrt(hi_line.er_eff) / C0) * half_hub_m
        ch_h = np.cos(bl_hub)
        sh_h = np.sin(bl_hub)
        bh_h = 1j * eff_z_hi * sh_h
        yh_h = (1j / eff_z_hi) * sh_h

        th_n_nom_arr = (omega_arr * math.sqrt(hi_line.er_eff) / C0) * (l_neck_nom * 1e-3)
        sn_nom = np.sin(th_n_nom_arr)
        cn_nom = np.cos(th_n_nom_arr)
        cap_cursor = 0

        for k_s, st in enumerate(stages_raw):
            val_mm = float(dim_vec[k_s])
            if st["role"] == "inductor":
                bl = (omega_arr * math.sqrt(hi_line.er_eff) / C0) * (val_mm * 1e-3)
                cb = np.cos(bl)
                sb = np.sin(bl)
                bs = 1j * eff_z_hi * sb
                cs = (1j / eff_z_hi) * sb
                a_t, b_t, c_t, d_t = (
                    a_t * cb + b_t * cs,
                    a_t * bs + b_t * cb,
                    c_t * cb + d_t * cs,
                    c_t * bs + d_t * cb,
                )
            else:
                if neck_vec is not None:
                    ln_cur = float(neck_vec[cap_cursor])
                    th_n_arr = (omega_arr * math.sqrt(hi_line.er_eff) / C0) * (ln_cur * 1e-3)
                    sn_arr = np.sin(th_n_arr)
                    cn_arr = np.cos(th_n_arr)
                else:
                    sn_arr, cn_arr = sn_nom, cn_nom
                cap_cursor += 1
                th_p_arr = (omega_arr * math.sqrt(lo_line.er_eff) / C0) * ((val_mm + dr_open_lo) * 1e-3)
                sp_arr = np.sin(th_p_arr)
                cp_arr = np.cos(th_p_arr)
                num_b = eff_z_hi * sp_arr * cn_arr + eff_z_lo * cp_arr * sn_arr
                den_b = eff_z_lo * cp_arr * cn_arr - eff_z_hi * sp_arr * sn_arr
                den_safe = np.where(np.abs(den_b) < 1e-6, np.where(den_b >= 0.0, 1e-6, -1e-6), den_b)
                y_sh = 1j * (num_b / (eff_z_hi * den_safe))
                a_t, b_t, c_t, d_t = (
                    a_t * ch_h + b_t * yh_h,
                    a_t * bh_h + b_t * ch_h,
                    c_t * ch_h + d_t * yh_h,
                    c_t * bh_h + d_t * ch_h,
                )
                a_t, c_t = a_t + b_t * y_sh, c_t + d_t * y_sh
                a_t, b_t, c_t, d_t = (
                    a_t * ch_h + b_t * yh_h,
                    a_t * bh_h + b_t * ch_h,
                    c_t * ch_h + d_t * yh_h,
                    c_t * bh_h + d_t * ch_h,
                )

        den = a_t + b_t / z0_ohm + c_t * z0_ohm + d_t
        return (
            (a_t + b_t / z0_ohm - c_t * z0_ohm - d_t) / den,
            2.0 / den,
            (-a_t + b_t / z0_ohm - c_t * z0_ohm + d_t) / den,
        )

    def _eval_t_stub_abcd(
        dim_vec: np.ndarray,
        freq_vec: np.ndarray,
        neck_vec: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        s11_o, s21_o, _ = _eval_t_stub_abcd_full(dim_vec, freq_vec, neck_vec)
        return s11_o, s21_o

    # Bounded least-squares polish on the exact hub + T-stub ABCD cascade (+ per-stub neck/patch goal tuning!)
    try:
        from scipy.optimize import least_squares as _scipy_lsq

        eps_sq = 1.0 / max(1e-6, 10.0 ** (float(return_loss_db) / 10.0) - 1.0)
        s11_max_target = math.sqrt(eps_sq / (1.0 + eps_sq))
        w_opt = np.concatenate([np.linspace(0.05, 1.0, 35), np.linspace(1.15, 2.0, 14)])
        f_opt = w_opt * cutoff_freq_mhz
        pb_mask = w_opt <= 1.0
        sb_mask = ~pb_mask
        tn_opt = np.where(
            pb_mask,
            np.cos(order * np.arccos(np.clip(w_opt, -1.0, 1.0))),
            np.cosh(order * np.arccosh(np.maximum(w_opt, 1.0))),
        )
        s21_target_sb = 1.0 / np.sqrt(1.0 + eps_sq * tn_opt[sb_mask] ** 2)
        is_odd = (order % 2) == 1 and not has_goals
        n_half = (order + 1) // 2

        # Enforce exact CAD non-collision bounds inside the optimizer:
        # 1) When order >= 6, consecutive same-side T-stubs (i and i+4) have center spacing L_{i+1}+L_{i+3}+2*w_neck,
        #    so every interior inductive segment between two stubs needs >= 0.5*(w_patch + min_clr - 2*w_neck).
        l_ind_inter_lb = (
            max(0.25, 0.5 * (w_patch + min_clr - 2.0 * w_neck))
            if order >= 6
            else 0.22
        )
        dim_init = np.array([float(st["length_mm"]) for st in stages_raw], dtype=np.float64)
        lb_full = np.array(
            [
                (l_ind_inter_lb if (0 < k_s < order - 1) else 0.25)
                if st["role"] == "inductor"
                else 0.22
                for k_s, st in enumerate(stages_raw)
            ],
            dtype=np.float64,
        )
        ub_full = np.array(
            [
                max(float(lb_full[k_s]) + 0.5, max(float(dim_init[k_s]) * 2.2, 0.24 * hi_line.lambda_g_mm))
                if st["role"] == "inductor"
                else max(float(dim_init[k_s]) * 2.0, 0.22 * lo_line.lambda_g_mm)
                for k_s, st in enumerate(stages_raw)
            ],
            dtype=np.float64,
        )
        dim_init = np.clip(dim_init, lb_full + 1e-4, ub_full - 1e-4)

        if has_goals and cap_indices:
            # Jointly optimize [L_ind & L_patch (len=order), L_neck_k (len=n_cap)] so T-stub TZ moves onto user goals!
            # Outer capacitive stubs (idx <= 1 or idx >= order - 2) enforce exact CAD min_ln_port floor so CAD
            # never clamps them post-optimization and reported f_tz_mhz / ABCD always match exported geometry.
            n_cap = len(cap_indices)
            ln_lb = np.array(
                [
                    min_ln_port if (k_c <= 1 or k_c >= order - 2) else max(0.28, 1.2 * w_neck)
                    for k_c in cap_indices
                ],
                dtype=np.float64,
            )
            ln_ub = np.maximum(
                ln_lb + 0.4,
                min(0.22 * hi_line.lambda_g_mm, max(4.2 * l_neck_nom, 0.18 * hi_line.lambda_g_mm)),
            )
            ln_init = np.clip(np.full(n_cap, l_neck_nom, dtype=np.float64), ln_lb + 1e-4, ln_ub - 1e-4)
            x0_joint = np.concatenate([dim_init, ln_init])
            lb_joint = np.concatenate([lb_full, ln_lb])
            ub_joint = np.concatenate([ub_full, ln_ub])

            def _ts_goal_resid(x_j: np.ndarray) -> np.ndarray:
                d_v = x_j[:order]
                n_v = x_j[order:]
                s11_p, s21_p = _eval_t_stub_abcd(d_v, f_opt, n_v)
                pb_excess = np.maximum(0.0, np.abs(s11_p[pb_mask]) - s11_max_target)
                edge_err = np.array([abs(s11_p[pb_mask][-1]) - s11_max_target]) * 0.6
                sb_err = np.maximum(0.0, np.abs(s21_p[sb_mask]) - s21_target_sb) * 0.85
                _, s21_g = _eval_t_stub_abcd(d_v, goal_freqs, n_v)
                s21_g_db = 20.0 * np.log10(np.maximum(np.abs(s21_g), 1e-12))
                goal_excess = np.maximum(0.0, s21_g_db + goal_attns) / 8.0 * 6.5
                return np.concatenate([pb_excess * 4.5, edge_err, sb_err, goal_excess])

            opt_res = _scipy_lsq(_ts_goal_resid, x0_joint, bounds=(lb_joint, ub_joint), max_nfev=150)
            if goal_centers:
                # 2nd start: analytical T-stub TZ-guided neck lengths aimed directly at user target frequencies
                x_tz = x0_joint.copy()
                for ci_pos, k_cap in enumerate(cap_indices):
                    f_tar = goal_centers[ci_pos % len(goal_centers)]
                    om_tar = 2.0 * math.pi * max(1.0, f_tar) * 1e6
                    lp_cur = float(dim_init[k_cap])
                    th_p_tar = (om_tar * math.sqrt(lo_line.er_eff) / C0) * ((lp_cur + dr_open_lo) * 1e-3)
                    tan_p_tar = math.tan(min(1.48, max(0.08, th_p_tar)))
                    th_n_tar = math.atan(eff_z_lo / max(1e-3, eff_z_hi * tan_p_tar))
                    ln_tz = (th_n_tar * C0 / (om_tar * math.sqrt(hi_line.er_eff))) * 1e3
                    x_tz[order + ci_pos] = min(float(ln_ub[ci_pos]) - 1e-4, max(float(ln_lb[ci_pos]) + 1e-4, ln_tz))
                opt_res2 = _scipy_lsq(_ts_goal_resid, x_tz, bounds=(lb_joint, ub_joint), max_nfev=150)
                if np.all(np.isfinite(opt_res2.x)) and float(opt_res2.cost) < float(opt_res.cost):
                    opt_res = opt_res2

            if np.all(np.isfinite(opt_res.x)):
                dim_sol = opt_res.x[:order]
                neck_sol = opt_res.x[order:]
                cap_cur = 0
                for k_s, st in enumerate(stages_raw):
                    v_s = float(dim_sol[k_s])
                    if st["role"] == "inductor":
                        st["length_mm"] = round(v_s, 4)
                        st["l_eq_nh"] = round(
                            (eff_z_hi * math.sin(min(1.45, beta_hi * v_s * 1e-3)) / omega_c) * 1e9, 4
                        )
                    else:
                        ln_s = float(neck_sol[cap_cur])
                        cap_cur += 1
                        b_fc = t_stub_shunt_susceptance_siemens(
                            z_neck_ohm=eff_z_hi,
                            er_eff_neck=hi_line.er_eff,
                            l_neck_mm=ln_s,
                            z_patch_ohm=eff_z_lo,
                            er_eff_patch=lo_line.er_eff,
                            l_patch_mm=v_s,
                            dr_open_mm=dr_open_lo,
                            freq_mhz=cutoff_freq_mhz,
                        )
                        f_tz = _t_stub_first_tz_mhz(
                            z_neck_ohm=eff_z_hi,
                            er_eff_neck=hi_line.er_eff,
                            l_neck_mm=ln_s,
                            z_patch_ohm=eff_z_lo,
                            er_eff_patch=lo_line.er_eff,
                            l_patch_mm=v_s,
                            dr_open_mm=dr_open_lo,
                            ref_freq_mhz=cutoff_freq_mhz,
                        )
                        st["length_mm"] = round(v_s, 4)
                        st["l_patch_mm"] = round(v_s, 4)
                        st["l_neck_mm"] = round(ln_s, 4)
                        st["c_eq_pf"] = round((max(0.0, b_fc) / omega_c) * 1e12, 4)
                        st["f_tz_mhz"] = round(f_tz, 1)
        else:
            def _expand_ts(x_p: np.ndarray) -> np.ndarray:
                if not is_odd:
                    return x_p
                return np.concatenate([x_p, x_p[order - n_half - 1 :: -1]])

            x0_p = dim_init[:n_half] if is_odd else dim_init
            lb_p = lb_full[:n_half] if is_odd else lb_full
            ub_p = ub_full[:n_half] if is_odd else ub_full

            def _ts_resid(x_p: np.ndarray) -> np.ndarray:
                s11_p, s21_p = _eval_t_stub_abcd(_expand_ts(x_p), f_opt)
                pb_excess = np.maximum(0.0, np.abs(s11_p[pb_mask]) - s11_max_target)
                edge_err = np.array([abs(s11_p[pb_mask][-1]) - s11_max_target]) * 0.6
                sb_err = (np.abs(s21_p[sb_mask]) - s21_target_sb) * 1.2
                return np.concatenate([pb_excess * 4.5, edge_err, sb_err])

            opt_res = _scipy_lsq(_ts_resid, x0_p, bounds=(lb_p, ub_p), max_nfev=80)
            if np.all(np.isfinite(opt_res.x)):
                dim_sol = _expand_ts(opt_res.x)
                for k_s, st in enumerate(stages_raw):
                    v_s = float(dim_sol[k_s])
                    if st["role"] == "inductor":
                        st["length_mm"] = round(v_s, 4)
                        st["l_eq_nh"] = round(
                            (eff_z_hi * math.sin(min(1.45, beta_hi * v_s * 1e-3)) / omega_c) * 1e9, 4
                        )
                    else:
                        b_fc = t_stub_shunt_susceptance_siemens(
                            z_neck_ohm=eff_z_hi,
                            er_eff_neck=hi_line.er_eff,
                            l_neck_mm=l_neck_nom,
                            z_patch_ohm=eff_z_lo,
                            er_eff_patch=lo_line.er_eff,
                            l_patch_mm=v_s,
                            dr_open_mm=dr_open_lo,
                            freq_mhz=cutoff_freq_mhz,
                        )
                        f_tz = _t_stub_first_tz_mhz(
                            z_neck_ohm=eff_z_hi,
                            er_eff_neck=hi_line.er_eff,
                            l_neck_mm=l_neck_nom,
                            z_patch_ohm=eff_z_lo,
                            er_eff_patch=lo_line.er_eff,
                            l_patch_mm=v_s,
                            dr_open_mm=dr_open_lo,
                            ref_freq_mhz=cutoff_freq_mhz,
                        )
                        st["length_mm"] = round(v_s, 4)
                        st["l_patch_mm"] = round(v_s, 4)
                        st["c_eq_pf"] = round((max(0.0, b_fc) / omega_c) * 1e12, 4)
                        st["f_tz_mhz"] = round(f_tz, 1)
    except Exception:
        pass

    eff_f_max = max(max_freq_mult * cutoff_freq_mhz, 1.15 * max_goal_f) if has_goals else (max_freq_mult * cutoff_freq_mhz)
    f_start = min(max(1e-3, 0.02 * cutoff_freq_mhz), 0.5 * cutoff_freq_mhz)
    f_arr = np.linspace(f_start, eff_f_max, num_points, dtype=np.float64)
    final_dims = np.array([float(st["length_mm"]) for st in stages_raw], dtype=np.float64)
    final_necks = (
        np.array([float(stages_raw[k_c].get("l_neck_mm", l_neck_nom)) for k_c in cap_indices], dtype=np.float64)
        if cap_indices
        else None
    )
    s11, s21, s22 = _eval_t_stub_abcd_full(final_dims, f_arr, final_necks)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))

    return SpiralLcLpfResult(
        order=order,
        cutoff_freq_mhz=cutoff_freq_mhz,
        z0_ohm=z0_ohm,
        z_high_ohm=eff_z_hi,
        z_low_ohm=eff_z_lo,
        shape="t_stub",
        stages=tuple(stages_raw),
        freq_mhz=f_arr,
        s11_db=s11_db,
        s21_db=s21_db,
        s11=s11,
        s21=s21,
        s22=s22,
    )


def dimension_spiral_lc_lpf(
    *,
    order: int,
    cutoff_freq_mhz: float = 2000.0,
    return_loss_db: float = 20.0,
    z0_ohm: float = 50.0,
    z_high_ohm: float = 105.0,
    z_low_ohm: float = 22.0,
    shape: Literal["t_stub", "square", "octagonal"] = "t_stub",
    er: float = 3.66,
    height_mm: float = 0.508,
    thickness_mm: float = 0.0175,
    min_trace_mm: float | None = None,
    num_points: int = 241,
    max_freq_mult: float = 3.2,
    rejection_goals: Sequence[dict[str, Any] | tuple[float, float | None, float]] | None = None,
) -> SpiralLcLpfResult:
    """Synthesize a Semi-Lumped LC LPF (default: alternating T-stub shunt open-stubs; or planar ring loop)."""
    if order < 2 or order > 16:
        raise ValueError(f"Semi-lumped LC LPF order must be in [2, 16], got {order}.")
    if shape == "t_stub":
        return _dimension_t_stub_semi_lumped_lpf(
            order=order,
            cutoff_freq_mhz=cutoff_freq_mhz,
            return_loss_db=return_loss_db,
            z0_ohm=z0_ohm,
            z_high_ohm=z_high_ohm,
            z_low_ohm=z_low_ohm,
            er=er,
            height_mm=height_mm,
            thickness_mm=thickness_mm,
            min_trace_mm=min_trace_mm,
            num_points=num_points,
            max_freq_mult=max_freq_mult,
            rejection_goals=rejection_goals,
        )
    g_vals = _chebyshev_g_values(order, return_loss_db)
    g_sym = (
        [math.sqrt(g_vals[k] * g_vals[order - 1 - k]) for k in range(order)]
        if order % 2 == 0
        else list(g_vals)
    )
    roles: list[Literal["inductor", "capacitor"]] = [
        "inductor" if idx % 2 == 0 else "capacitor" for idx in range(order)
    ]

    eff_z_hi = max(z0_ohm + 15.0, float(z_high_ohm))
    hi_line = microstrip_synthesize_width(eff_z_hi, height_mm, er, cutoff_freq_mhz, thickness_mm)
    if min_trace_mm is not None and min_trace_mm > 0.0 and hi_line.width_mm < min_trace_mm:
        z_lo_b, z_hi_b = z0_ohm + 10.0, eff_z_hi
        for _ in range(20):
            z_mid = 0.5 * (z_lo_b + z_hi_b)
            if microstrip_synthesize_width(z_mid, height_mm, er, cutoff_freq_mhz, thickness_mm).width_mm >= min_trace_mm:
                z_lo_b = z_mid
            else:
                z_hi_b = z_mid
        eff_z_hi = math.floor(z_lo_b * 10.0) / 10.0
        hi_line = microstrip_synthesize_width(eff_z_hi, height_mm, er, cutoff_freq_mhz, thickness_mm)

    eff_z_lo = min(z0_ohm - 10.0, max(12.0, float(z_low_ohm)))
    lo_line = microstrip_synthesize_width(eff_z_lo, height_mm, er, cutoff_freq_mhz, thickness_mm)
    omega_c = 2.0 * math.pi * cutoff_freq_mhz * 1e6
    beta_lo = (2.0 * math.pi) / (lo_line.lambda_g_mm * 1e-3)
    perim_coeff = 2.72 if shape == "octagonal" else 3.0

    def _loop_srf_mhz(d_out_v: float, l_nh_v: float) -> float:
        perim_m = perim_coeff * max(0.25 * hi_line.width_mm, d_out_v - hi_line.width_mm) * 1e-3
        c_stray_f = max(1e-15, (perim_m * math.sqrt(hi_line.er_eff)) / (C0 * eff_z_hi))
        return (1.0 / (2.0 * math.pi * math.sqrt(max(1e-12, l_nh_v * 1e-9) * (0.25 * c_stray_f)))) / 1e6

    # Parasitic-compensated initial sizing: subtract adjacent capacitive patch series reactance from loop L
    l_c_init = [
        max(0.25, (math.asin(min(0.95, max(0.03, (gk * eff_z_lo) / z0_ohm))) / beta_lo) * 1e3)
        if roles[idx] == "capacitor"
        else 0.0
        for idx, gk in enumerate(g_sym)
    ]
    l_eff_nh = [(gk * z0_ohm / omega_c) * 1e9 if roles[idx] == "inductor" else 0.0 for idx, gk in enumerate(g_sym)]
    for _ in range(6):
        for idx, gk in enumerate(g_sym):
            if roles[idx] == "inductor":
                x_par = 0.0
                if idx - 1 >= 0:
                    x_par += eff_z_lo * math.tan(min(1.2, 0.5 * beta_lo * l_c_init[idx - 1] * 1e-3))
                if idx + 1 < order:
                    x_par += eff_z_lo * math.tan(min(1.2, 0.5 * beta_lo * l_c_init[idx + 1] * 1e-3))
                x_tar = max(0.15 * gk * z0_ohm, gk * z0_ohm - x_par)
                l_eff_nh[idx] = 0.5 * l_eff_nh[idx] + 0.5 * (x_tar / omega_c) * 1e9
            else:
                sin_arg = min(0.95, max(0.03, (gk * eff_z_lo) / z0_ohm))
                l_c_init[idx] = max(0.25, (math.asin(sin_arg) / beta_lo) * 1e3)

    stages_raw: list[dict[str, float | int | str]] = []
    for idx, gk in enumerate(g_sym):
        if roles[idx] == "inductor":
            l_nh = max(0.05, l_eff_nh[idx])
            d_out = synthesize_planar_loop_outer_mm(
                target_l_nh=l_nh,
                width_mm=hi_line.width_mm,
                height_mm=height_mm,
                shape=shape,
            )
            l_real = planar_loop_inductance_nh(
                d_out_mm=d_out,
                width_mm=hi_line.width_mm,
                height_mm=height_mm,
                shape=shape,
            )
            d_in = max(0.25 * hi_line.width_mm, d_out - 2.0 * hi_line.width_mm)
            f_srf_mhz = _loop_srf_mhz(d_out, l_real)
            stages_raw.append(
                {
                    "index": idx + 1,
                    "role": "loop_inductor",
                    "shape": shape,
                    "z_ohm": round(eff_z_hi, 2),
                    "width_mm": round(hi_line.width_mm, 4),
                    "length_mm": round(d_out, 4),
                    "d_out_mm": round(d_out, 4),
                    "d_in_mm": round(d_in, 4),
                    "l_eq_nh": round(l_real, 4),
                    "f_srf_mhz": round(f_srf_mhz, 1),
                    "er_eff": round(hi_line.er_eff, 4),
                }
            )
        else:
            l_c_mm = max(0.25, l_c_init[idx])
            c_pf = (math.sin(min(1.45, beta_lo * l_c_mm * 1e-3)) / (eff_z_lo * omega_c)) * 1e12
            stages_raw.append(
                {
                    "index": idx + 1,
                    "role": "capacitor",
                    "z_ohm": round(eff_z_lo, 2),
                    "width_mm": round(lo_line.width_mm, 4),
                    "length_mm": round(l_c_mm, 4),
                    "c_eq_pf": round(c_pf, 4),
                    "er_eff": round(lo_line.er_eff, 4),
                }
            )

    goal_freqs, goal_attns, _, max_goal_f = _expand_lpf_rejection_goals(
        rejection_goals, cutoff_freq_mhz
    )
    has_goals = goal_freqs.size > 0

    def _eval_spiral_abcd_full(
        dim_vec: np.ndarray, freq_vec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_f = freq_vec.size
        a_t = np.ones(n_f, dtype=np.complex128)
        b_t = np.zeros(n_f, dtype=np.complex128)
        c_t = np.zeros(n_f, dtype=np.complex128)
        d_t = np.ones(n_f, dtype=np.complex128)
        omega_arr = 2.0 * math.pi * freq_vec * 1e6

        for k_s, st in enumerate(stages_raw):
            val_mm = float(dim_vec[k_s])
            if st["role"] == "loop_inductor":
                l_nh_k = planar_loop_inductance_nh(
                    d_out_mm=val_mm,
                    width_mm=hi_line.width_mm,
                    height_mm=height_mm,
                    shape=shape,
                )
                l_h = l_nh_k * 1e-9
                f_srf = max(cutoff_freq_mhz * 1.35, _loop_srf_mhz(val_mm, l_nh_k))
                srf_den = 1.0 - (freq_vec / f_srf) ** 2
                srf_safe = np.where(np.abs(srf_den) < 0.05, np.where(srf_den >= 0.0, 0.05, -0.05), srf_den)
                z_ser = 1j * omega_arr * l_h / srf_safe
                b_t = a_t * z_ser + b_t
                d_t = c_t * z_ser + d_t
            else:
                bl = (2.0 * math.pi * freq_vec * 1e6 * math.sqrt(lo_line.er_eff) / C0) * (val_mm * 1e-3)
                cb = np.cos(bl)
                sb = np.sin(bl)
                bs = 1j * eff_z_lo * sb
                cs = (1j / eff_z_lo) * sb
                a_t, b_t, c_t, d_t = (
                    a_t * cb + b_t * cs,
                    a_t * bs + b_t * cb,
                    c_t * cb + d_t * cs,
                    c_t * bs + d_t * cb,
                )

        den = a_t + b_t / z0_ohm + c_t * z0_ohm + d_t
        return (
            (a_t + b_t / z0_ohm - c_t * z0_ohm - d_t) / den,
            2.0 / den,
            (-a_t + b_t / z0_ohm - c_t * z0_ohm + d_t) / den,
        )

    def _eval_spiral_abcd(dim_vec: np.ndarray, freq_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s11_o, s21_o, _ = _eval_spiral_abcd_full(dim_vec, freq_vec)
        return s11_o, s21_o

    try:
        from scipy.optimize import least_squares as _scipy_lsq

        eps_sq = 1.0 / max(1e-6, 10.0 ** (float(return_loss_db) / 10.0) - 1.0)
        s11_max_target = math.sqrt(eps_sq / (1.0 + eps_sq))
        w_opt = np.concatenate([np.linspace(0.05, 1.0, 35), np.linspace(1.15, 2.0, 14)])
        f_opt = w_opt * cutoff_freq_mhz
        pb_mask = w_opt <= 1.0
        sb_mask = ~pb_mask
        tn_opt = np.where(
            pb_mask,
            np.cos(order * np.arccos(np.clip(w_opt, -1.0, 1.0))),
            np.cosh(order * np.arccosh(np.maximum(w_opt, 1.0))),
        )
        s21_target_sb = 1.0 / np.sqrt(1.0 + eps_sq * tn_opt[sb_mask] ** 2)
        is_odd = (order % 2) == 1 and not has_goals
        n_half = (order + 1) // 2

        dim_init = np.array([float(st["length_mm"]) for st in stages_raw], dtype=np.float64)
        lb_full = np.array(
            [
                max(2.55 * hi_line.width_mm, 0.42) if st["role"] == "loop_inductor" else 0.22
                for st in stages_raw
            ],
            dtype=np.float64,
        )
        ub_full = np.array(
            [
                max(float(dim_init[k_s]) * 2.2, 12.0)
                if st["role"] == "loop_inductor"
                else max(float(dim_init[k_s]) * 2.2, 0.24 * lo_line.lambda_g_mm)
                for k_s, st in enumerate(stages_raw)
            ],
            dtype=np.float64,
        )
        dim_init = np.clip(dim_init, lb_full + 1e-4, ub_full - 1e-4)

        def _expand_sp(x_p: np.ndarray) -> np.ndarray:
            if not is_odd:
                return x_p
            return np.concatenate([x_p, x_p[order - n_half - 1 :: -1]])

        x0_p = dim_init[:n_half] if is_odd else dim_init
        lb_p = lb_full[:n_half] if is_odd else lb_full
        ub_p = ub_full[:n_half] if is_odd else ub_full

        def _sp_resid(x_p: np.ndarray) -> np.ndarray:
            d_full = _expand_sp(x_p)
            s11_p, s21_p = _eval_spiral_abcd(d_full, f_opt)
            pb_excess = np.maximum(0.0, np.abs(s11_p[pb_mask]) - s11_max_target)
            edge_err = np.array([abs(s11_p[pb_mask][-1]) - s11_max_target]) * 0.6
            sb_err = (
                np.maximum(0.0, np.abs(s21_p[sb_mask]) - s21_target_sb) * 0.9
                if has_goals
                else (np.abs(s21_p[sb_mask]) - s21_target_sb) * 1.2
            )
            parts_r = [pb_excess * 4.5, edge_err, sb_err]
            if has_goals:
                _, s21_g = _eval_spiral_abcd(d_full, goal_freqs)
                s21_g_db = 20.0 * np.log10(np.maximum(np.abs(s21_g), 1e-12))
                goal_excess = np.maximum(0.0, s21_g_db + goal_attns) / 8.0 * 5.5
                parts_r.append(goal_excess)
            return np.concatenate(parts_r)

        opt_res = _scipy_lsq(_sp_resid, x0_p, bounds=(lb_p, ub_p), max_nfev=120 if has_goals else 80)
        if np.all(np.isfinite(opt_res.x)):
            dim_sol = _expand_sp(opt_res.x)
            for k_s, st in enumerate(stages_raw):
                v_s = float(dim_sol[k_s])
                if st["role"] == "loop_inductor":
                    l_real = planar_loop_inductance_nh(
                        d_out_mm=v_s,
                        width_mm=hi_line.width_mm,
                        height_mm=height_mm,
                        shape=shape,
                    )
                    d_in_s = max(0.25 * hi_line.width_mm, v_s - 2.0 * hi_line.width_mm)
                    st["length_mm"] = round(v_s, 4)
                    st["d_out_mm"] = round(v_s, 4)
                    st["d_in_mm"] = round(d_in_s, 4)
                    st["l_eq_nh"] = round(l_real, 4)
                    st["f_srf_mhz"] = round(_loop_srf_mhz(v_s, l_real), 1)
                else:
                    st["length_mm"] = round(v_s, 4)
                    st["c_eq_pf"] = round((math.sin(min(1.45, beta_lo * v_s * 1e-3)) / (eff_z_lo * omega_c)) * 1e12, 4)
    except Exception:
        pass

    eff_f_max = max(max_freq_mult * cutoff_freq_mhz, 1.15 * max_goal_f) if has_goals else (max_freq_mult * cutoff_freq_mhz)
    f_start = min(max(1e-3, 0.02 * cutoff_freq_mhz), 0.5 * cutoff_freq_mhz)
    f_arr = np.linspace(f_start, eff_f_max, num_points, dtype=np.float64)
    final_dims = np.array([float(st["length_mm"]) for st in stages_raw], dtype=np.float64)
    s11, s21, s22 = _eval_spiral_abcd_full(final_dims, f_arr)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))

    return SpiralLcLpfResult(
        order=order,
        cutoff_freq_mhz=cutoff_freq_mhz,
        z0_ohm=z0_ohm,
        z_high_ohm=eff_z_hi,
        z_low_ohm=eff_z_lo,
        shape=shape,
        stages=tuple(stages_raw),
        freq_mhz=f_arr,
        s11_db=s11_db,
        s21_db=s21_db,
        s11=s11,
        s21=s21,
        s22=s22,
    )

