"""Rectangular waveguide, circular waveguide, and SIW analytical dimensioning.

Zero-IO pure-function module (lazy scipy imports only). Re-exported from ``app.core.dimension``
for 100% backward compatibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from app.core.matrix import CouplingMatrix
from app.core.synth import is_inline_topology

C0 = 299_792_458.0  # Speed of light (m/s)
MU0 = 4.0e-7 * math.pi  # Vacuum permeability (H/m)
ETA0 = MU0 * C0  # Free-space wave impedance (~376.7303 ohm)

# Exact IEEE-754 first zeros of Bessel functions J_n and J'_n (avoids eager scipy.special import)
_P01_BESSEL = 2.4048255576957728  # J_0(x) = 0  (TM01)
_P01_PRIME_BESSEL = 3.8317059702075125  # J'_0(x) = 0 (TE01 / J_1 = 0)
_P11_PRIME_BESSEL = 1.8411837813406593  # J'_1(x) = 0 (TE11)
_P21_PRIME_BESSEL = 3.0542369282271404  # J'_2(x) = 0 (TE21)

_CONDUCTIVITY_S_PER_M: dict[str, float] = {
    "silver": 6.30e7,
    "copper": 5.80e7,
    "gold": 4.10e7,
    "aluminum": 3.54e7,
    "brass": 1.59e7,
}


def _lazy_brentq(*args, **kwargs):  # type: ignore[no-untyped-def]
    from scipy.optimize import brentq as _brentq

    return _brentq(*args, **kwargs)


@dataclass(frozen=True)
class WaveguideIrisDimension:
    """Single inductive iris aperture width and K-inverter parameter."""

    index: int
    k_over_z0: float
    aperture_width_mm: float
    cavity_length_mm: float | None = None


@dataclass(frozen=True)
class WaveguideRectResult:
    """Rectangular waveguide TE10 propagation, Q_u, and inductive-iris filter dimensions."""

    a_mm: float
    b_mm: float
    center_freq_mhz: float
    cutoff_te10_mhz: float
    cutoff_next_mode_mhz: float
    lambda_g_mm: float
    unloaded_q_te101: float
    irises: tuple[WaveguideIrisDimension, ...]


@dataclass(frozen=True)
class WaveguideCircularResult:
    """Circular waveguide dominant and higher-order mode cutoffs + TE111 cavity Q_u."""

    radius_mm: float
    center_freq_mhz: float
    cutoff_te11_mhz: float
    cutoff_tm01_mhz: float
    cutoff_te21_mhz: float
    cutoff_te01_mhz: float
    lambda_g_te11_mm: float
    unloaded_q_te111: float


@dataclass(frozen=True)
class SiwResult:
    """Substrate Integrated Waveguide (SIW) synthesis and via-fence DRC verification."""

    center_freq_mhz: float
    er: float
    height_mm: float
    via_diameter_mm: float
    via_pitch_mm: float
    a_eff_mm: float
    a_siw_mm: float
    cutoff_te10_mhz: float
    lambda_g_mm: float
    drc_ok: bool
    drc_warnings: tuple[str, ...]


def dimension_waveguide_rect(
    cm: CouplingMatrix,
    center_freq_mhz: float = 10000.0,
    bandwidth_mhz: float = 300.0,
    a_mm: float = 22.86,
    b_mm: float = 10.16,
    material: str = "silver",
) -> WaveguideRectResult:
    """Dimension rectangular waveguide TE10 cavity & symmetric inductive iris widths."""
    if a_mm <= 0.0 or b_mm <= 0.0:
        raise ValueError("Waveguide dimensions a_mm and b_mm must be positive.")
    sigma = _CONDUCTIVITY_S_PER_M.get(material.lower())
    if sigma is None:
        raise ValueError(f"Unsupported material '{material}'.")

    a_m = a_mm * 1e-3
    b_m = b_mm * 1e-3
    f_hz = center_freq_mhz * 1e6
    fc_10_hz = C0 / (2.0 * a_m)
    if f_hz <= fc_10_hz * 1.02:
        raise ValueError(
            f"Operating frequency ({center_freq_mhz} MHz) must be above TE10 cutoff "
            f"({fc_10_hz / 1e6:.2f} MHz)."
        )
    fc_20_hz = C0 / a_m
    fc_01_hz = C0 / (2.0 * b_m)
    fc_next_mhz = min(fc_20_hz, fc_01_hz) / 1e6

    lambda_0_m = C0 / f_hz
    lambda_g_m = lambda_0_m / math.sqrt(1.0 - (fc_10_hz / f_hz) ** 2)
    lambda_g_mm = lambda_g_m * 1e3

    # Theoretical TE101 rectangular cavity unloaded Q_u (Pozar Eq. 6.45, length d = lambda_g/2)
    d_m = 0.5 * lambda_g_m
    rs = math.sqrt(math.pi * f_hz * MU0 / sigma)
    k_res = math.pi * math.sqrt((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2)
    q_te101 = (
        ((k_res * a_m * d_m) ** 3 * b_m * ETA0)
        / (2.0 * (math.pi**2) * rs * (2.0 * b_m * (a_m**3 + d_m**3) + a_m * d_m * (a_m**2 + d_m**2)))
    )

    if not is_inline_topology(cm):
        raise ValueError(
            "Inline inductive-iris rectangular waveguide dimensioning requires an inline "
            "coupling matrix (active S-1-2-...-N-L chain with no cross-couplings)."
        )
    n = cm.order
    m = cm.matrix
    fbw = bandwidth_mhz / center_freq_mhz
    w_scale = (lambda_g_m / lambda_0_m) ** 2 * fbw

    k_list: list[float] = []
    for idx in range(n + 1):
        if idx == 0:
            k_z0 = math.sqrt(0.5 * math.pi * w_scale) * abs(float(m[0, 1]))
        elif idx == n:
            k_z0 = math.sqrt(0.5 * math.pi * w_scale) * abs(float(m[n, n + 1]))
        else:
            k_z0 = (0.5 * math.pi * w_scale) * abs(float(m[idx, idx + 1]))
        if not (1e-4 <= k_z0 <= 0.95):
            raise ValueError(
                f"Iris {idx + 1} inverter K/Z0={k_z0:.4f} is outside realizable inductive-iris "
                f"range [1e-4, 0.95]; adjust bandwidth_mhz or waveguide width a_mm."
            )
        k_list.append(k_z0)

    widths: list[float] = []
    phis: list[float] = []
    for k_z0 in k_list:
        x_z0 = k_z0 / (1.0 - k_z0 * k_z0)
        phi_rad = -math.atan(2.0 * x_z0)
        phis.append(phi_rad)

        def _iris_err(w_m: float, target_x: float = x_z0) -> float:
            tan_term = math.tan(math.pi * w_m / (2.0 * a_m))
            x_est = (a_m / lambda_g_m) * (tan_term**2) * (1.0 + ((math.pi * w_m / lambda_0_m) ** 2) / 6.0)
            return x_est - target_x

        w_sol = _lazy_brentq(_iris_err, 0.01 * a_m, 0.96 * a_m, xtol=1e-9)
        widths.append(w_sol * 1e3)

    irises: list[WaveguideIrisDimension] = []
    for idx in range(n + 1):
        cav_len_mm: float | None = None
        if idx < n:
            theta_cav = math.pi + 0.5 * (phis[idx] + phis[idx + 1])
            cav_len_mm = (theta_cav / (2.0 * math.pi)) * lambda_g_mm
        irises.append(
            WaveguideIrisDimension(
                index=idx + 1,
                k_over_z0=k_list[idx],
                aperture_width_mm=widths[idx],
                cavity_length_mm=cav_len_mm,
            )
        )

    return WaveguideRectResult(
        a_mm=a_mm,
        b_mm=b_mm,
        center_freq_mhz=center_freq_mhz,
        cutoff_te10_mhz=fc_10_hz / 1e6,
        cutoff_next_mode_mhz=fc_next_mhz,
        lambda_g_mm=lambda_g_mm,
        unloaded_q_te101=q_te101,
        irises=tuple(irises),
    )


def dimension_waveguide_circular(
    radius_mm: float = 11.5,
    center_freq_mhz: float = 10000.0,
    material: str = "silver",
) -> WaveguideCircularResult:
    """Compute circular waveguide mode cutoffs (TE11, TM01, TE21, TE01) and TE111 cavity Q_u."""
    if radius_mm <= 0.0 or center_freq_mhz <= 0.0:
        raise ValueError("radius_mm and center_freq_mhz must be positive.")
    sigma = _CONDUCTIVITY_S_PER_M.get(material.lower())
    if sigma is None:
        raise ValueError(f"Unsupported material '{material}'.")

    a_m = radius_mm * 1e-3
    p11_p = _P11_PRIME_BESSEL
    p01 = _P01_BESSEL
    p21_p = _P21_PRIME_BESSEL
    p01_p = _P01_PRIME_BESSEL

    factor = C0 / (2.0 * math.pi * a_m)
    fc_te11 = factor * p11_p
    f_hz = center_freq_mhz * 1e6
    if f_hz <= fc_te11 * 1.02:
        raise ValueError(
            f"center_freq_mhz ({center_freq_mhz} MHz) must exceed TE11 cutoff ({fc_te11 / 1e6:.2f} MHz)."
        )

    lambda_0 = C0 / f_hz
    lambda_g = lambda_0 / math.sqrt(1.0 - (fc_te11 / f_hz) ** 2)
    d_m = 0.5 * lambda_g
    rs = math.sqrt(math.pi * f_hz * MU0 / sigma)
    k_a = math.sqrt(p11_p**2 + (math.pi * a_m / d_m) ** 2)
    q_te111 = (
        (ETA0 / (2.0 * rs))
        * (1.0 - 1.0 / (p11_p**2))
        * (k_a**3)
        / (
            (p11_p**2)
            + (2.0 * a_m / d_m) * ((math.pi * a_m / d_m) ** 2)
            + (1.0 - 2.0 * a_m / d_m) * ((math.pi * a_m / (p11_p * d_m)) ** 2)
        )
    )

    return WaveguideCircularResult(
        radius_mm=radius_mm,
        center_freq_mhz=center_freq_mhz,
        cutoff_te11_mhz=fc_te11 / 1e6,
        cutoff_tm01_mhz=(factor * p01) / 1e6,
        cutoff_te21_mhz=(factor * p21_p) / 1e6,
        cutoff_te01_mhz=(factor * p01_p) / 1e6,
        lambda_g_te11_mm=lambda_g * 1e3,
        unloaded_q_te111=q_te111,
    )


def synthesize_circular_waveguide_filter(
    cm: CouplingMatrix | None = None,
    *,
    order: int = 4,
    center_freq_mhz: float = 10000.0,
    bandwidth_mhz: float = 300.0,
    radius_mm: float | None = None,
    iris_thickness_mm: float | None = None,
    material: str = "silver",
    dual_mode: bool = False,
) -> dict[str, Any]:
    """Synthesize a TE111 direct-coupled circular waveguide iris bandpass filter with full 3D dimensions.

    When ``radius_mm`` is omitted or below TE11 cutoff, auto-sizes ``radius_mm`` to place ``f0``
    at the midpoint of the dominant TE11 single-mode band (``f0 / fc_TE11 = 1.15``, safely below
    ``fc_TM01 = 1.306 * fc_TE11``). Computes Bethe/Marcuvitz circular inductive iris bore diameters
    and phase-loaded TE111 half-wave cavity lengths.
    """
    f0 = float(center_freq_mhz)
    bw = float(bandwidth_mhz)
    if f0 <= 100.0 or bw <= 0.0 or bw >= 0.35 * f0:
        raise ValueError(f"Invalid circular waveguide frequency/bandwidth: f0={f0} MHz, BW={bw} MHz.")

    if cm is not None:
        n = cm.order
        mat = cm.matrix
    else:
        n = max(2, min(16, int(order)))
        # Analytic all-pole Chebyshev coupling fallback if caller did not supply a matrix
        from app.core.synth import synthesize_coupling_matrix

        mat = synthesize_coupling_matrix(
            order=n, return_loss_db=20.0, transmission_zeros=[], topology="inline"
        ).matrix.matrix

    # Optimal TE11 single-mode radius: fc_TE11 = f0 / 1.15 -> TM01 sits at 1.136 * f0
    auto_r_mm = (_P11_PRIME_BESSEL * C0 / (2.0 * math.pi * (f0 * 1e6 / 1.15))) * 1e3
    min_cutoff_r_mm = (_P11_PRIME_BESSEL * C0 / (2.0 * math.pi * (f0 * 1e6 / 1.03))) * 1e3
    requested_r_mm = float(radius_mm) if radius_mm is not None else None
    radius_auto_corrected = False
    warnings: list[str] = []
    if requested_r_mm is not None and requested_r_mm > 0.0:
        eff_r_mm = requested_r_mm
        # Guard if provided radius puts f0 below/near TE11 cutoff
        fc_check_mhz = (_P11_PRIME_BESSEL * C0 / (2.0 * math.pi * eff_r_mm * 1e-3)) / 1e6
        if f0 <= fc_check_mhz * 1.03:
            eff_r_mm = round(auto_r_mm, 3)
            radius_auto_corrected = True
            warnings.append(
                f"输入圆波导半径 {requested_r_mm:.3f} mm 的 TE11 主模截止频率 "
                f"(fc={fc_check_mhz:.2f} MHz, 1.03·fc={1.03 * fc_check_mhz:.2f} MHz) 高于中心频率 {f0:.1f} MHz "
                f"(最小传播半径 ≥ {min_cutoff_r_mm:.3f} mm)，已自动修正为单模优选半径 {eff_r_mm:.3f} mm。"
            )
    else:
        eff_r_mm = round(auto_r_mm, 3)
        if requested_r_mm is not None and requested_r_mm <= 0.0:
            radius_auto_corrected = True
            warnings.append(
                f"输入圆波导半径 {requested_r_mm:.3f} mm 非正，已自动修正为单模优选半径 {eff_r_mm:.3f} mm。"
            )

    base = dimension_waveguide_circular(radius_mm=eff_r_mm, center_freq_mhz=f0, material=material)
    lam0_mm = (C0 / (f0 * 1e6)) * 1e3
    lam_g_mm = base.lambda_g_te11_mm
    fbw = bw / f0
    w_scale = (lam_g_mm / lam0_mm) ** 2 * fbw
    ti = float(iris_thickness_mm) if iris_thickness_mm is not None else round(max(0.5, min(2.5, 0.12 * eff_r_mm)), 3)

    # Bethe / Marcuvitz circular centered inductive aperture:
    # M_m = d^3 / 6 -> normalized K/Z0 ~ (d / (2*a))^3 * (lam_g / (2*pi*a)) * exp(-alpha_iris * t)
    iris_diameters_mm: list[float] = []
    phis: list[float] = []
    for idx in range(n + 1):
        m_val = (
            abs(float(mat[0, 1]))
            if idx == 0
            else (abs(float(mat[n, n + 1])) if idx == n else abs(float(mat[idx, idx + 1])))
        )
        k_z0 = (
            math.sqrt(0.5 * math.pi * w_scale) * m_val
            if idx in (0, n)
            else (0.5 * math.pi * w_scale) * m_val
        )
        k_clamped = max(0.015, min(0.88, k_z0))
        x_z0 = k_clamped / max(1e-4, 1.0 - k_clamped * k_clamped)
        # Invert circular aperture reactance (monotonic cube law + finite thickness correction)
        d_ratio = min(0.84, max(0.16, (x_z0 * (2.0 * math.pi * eff_r_mm / max(lam_g_mm, 1e-3)) * 1.15) ** (1.0 / 3.0)))
        # Slight widening to offset evanescent TE11 attenuation through thickness ti
        d_raw = d_ratio * 2.0 * eff_r_mm
        kc_ap = _P11_PRIME_BESSEL / max(0.5 * d_raw, 1e-3)
        k0 = 2.0 * math.pi / max(lam0_mm, 1e-3)
        if kc_ap > k0:
            gamma_ap = math.sqrt(kc_ap * kc_ap - k0 * k0)
            atten_comp = min(1.22, math.exp((1.0 / 3.0) * gamma_ap * ti))
            d_raw = min(1.76 * eff_r_mm, d_raw * atten_comp)
        iris_diameters_mm.append(round(d_raw, 3))
        phis.append(-math.atan(2.0 * x_z0))

    # Phase-loaded TE111 half-wave cavity lengths
    cavity_lengths_mm: list[float] = []
    for k in range(n):
        l_cav = (lam_g_mm / (2.0 * math.pi)) * (math.pi + 0.5 * (phis[k] + phis[k + 1]))
        cavity_lengths_mm.append(round(max(0.28 * lam_g_mm, l_cav), 3))

    tw = round(max(1.0, min(3.2, 0.16 * eff_r_mm)), 3)
    port_stub = round(max(3.0, min(14.0, 0.55 * eff_r_mm)), 3)
    est_il_db = round(4.3429448 * (1.15 * n) / max(1e-3, base.unloaded_q_te111 * fbw), 3)

    return {
        "mode": "circular",
        "order": n,
        "radius_mm": round(base.radius_mm, 3),
        "diameter_mm": round(2.0 * base.radius_mm, 3),
        "center_freq_mhz": f0,
        "bandwidth_mhz": bw,
        "cutoff_te11_mhz": round(base.cutoff_te11_mhz, 2),
        "cutoff_tm01_mhz": round(base.cutoff_tm01_mhz, 2),
        "cutoff_te21_mhz": round(base.cutoff_te21_mhz, 2),
        "cutoff_te01_mhz": round(base.cutoff_te01_mhz, 2),
        "lambda_g_te11_mm": round(base.lambda_g_te11_mm, 3),
        "unloaded_q_te111": round(base.unloaded_q_te111, 1),
        "estimated_il_db": est_il_db,
        "iris_diameters_mm": iris_diameters_mm,
        "cavity_lengths_mm": cavity_lengths_mm,
        "iris_thickness_mm": ti,
        "wall_thickness_mm": tw,
        "port_stub_length_mm": port_stub,
        "dual_mode": bool(dual_mode),
        "housing_material": material,
        "requested_radius_mm": round(requested_r_mm, 3) if requested_r_mm is not None else None,
        "radius_auto_corrected": radius_auto_corrected,
        "radius_correction_warning": warnings[0] if (radius_auto_corrected and warnings) else None,
        "warnings": warnings,
    }


def dimension_siw(
    center_freq_mhz: float = 28000.0,
    er: float = 3.55,
    height_mm: float = 0.508,
    via_diameter_mm: float = 0.4,
    via_pitch_mm: float = 0.75,
    cutoff_ratio: float = 0.72,
) -> SiwResult:
    """Synthesize Substrate Integrated Waveguide (SIW) width using Xu & Wu empirical formula."""
    if not (0.5 < cutoff_ratio < 0.92):
        raise ValueError("cutoff_ratio (fc / f0) must be in (0.5, 0.92).")
    if via_diameter_mm <= 0 or via_pitch_mm <= via_diameter_mm:
        raise ValueError("Require via_pitch_mm > via_diameter_mm > 0.")

    fc_hz = center_freq_mhz * 1e6 * cutoff_ratio
    a_eff_mm = (C0 / (2.0 * fc_hz * math.sqrt(er))) * 1e3
    a_siw_mm = a_eff_mm + (via_diameter_mm**2) / (0.95 * via_pitch_mm)

    lambda_d_mm = (C0 / (center_freq_mhz * 1e6 * math.sqrt(er))) * 1e3
    lambda_g_mm = lambda_d_mm / math.sqrt(1.0 - cutoff_ratio**2)

    warnings: list[str] = []
    if via_diameter_mm / lambda_g_mm >= 0.1:
        warnings.append(
            f"DRC: d / lambda_g = {via_diameter_mm / lambda_g_mm:.3f} >= 0.1 (risk of radiation leakage)."
        )
    if via_pitch_mm > 2.0 * via_diameter_mm:
        warnings.append(
            f"DRC: via pitch ({via_pitch_mm} mm) > 2 * d ({2 * via_diameter_mm} mm); reduce pitch."
        )
    if via_diameter_mm / a_siw_mm >= 0.2:
        warnings.append(f"DRC: d / a_siw = {via_diameter_mm / a_siw_mm:.3f} >= 0.2.")

    return SiwResult(
        center_freq_mhz=center_freq_mhz,
        er=er,
        height_mm=height_mm,
        via_diameter_mm=via_diameter_mm,
        via_pitch_mm=via_pitch_mm,
        a_eff_mm=a_eff_mm,
        a_siw_mm=a_siw_mm,
        cutoff_te10_mhz=fc_hz / 1e6,
        lambda_g_mm=lambda_g_mm,
        drc_ok=len(warnings) == 0,
        drc_warnings=tuple(warnings),
    )
