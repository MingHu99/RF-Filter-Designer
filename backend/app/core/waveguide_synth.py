"""Rectangular Waveguide Inductive-Iris Bandpass Filter Synthesis (P2-1a).

Zero-IO pure-math synthesis module implementing the Levy / Matthaei-Young-Jones / Marcuvitz
direct-coupled inductive-iris waveguide cavity filter equations:
  1. Auto-selects standard EIA/IEC rectangular waveguide band (WR-112 .. WR-15) keeping
     f0 comfortably inside the dominant TE10 single-mode band [1.25 * fc10, 1.90 * fc10].
  2. Converts inline coupling matrix M (or direct Chebyshev specs) into normalized waveguide
     K-inverters ``K_{i,i+1}/Z0`` using exact guided-wavelength scaling ``(lambda_g / lambda_0)^2``.
  3. Solves finite-thickness symmetric inductive iris aperture widths ``w_i`` via Marcuvitz
     shunt reactance + evanescent-mode thickness attenuation (bounded Brent root finding).
  4. Computes phase-loading compensated half-wave cavity lengths ``L_k = (lambda_g / 2pi)*(pi + 0.5*(phi_k + phi_{k+1}))``.
  5. Evaluates TE10 conductor unloaded Q_u and estimated passband insertion loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
def brentq(*args: Any, **kwargs: Any) -> Any:
    from scipy.optimize import brentq as _brentq

    return _brentq(*args, **kwargs)

from app.core.matrix import CouplingMatrix
from app.core.synth import is_inline_topology

C0_MM_MHZ = 299792.458
ETA0 = 376.730313668
MU0 = 4.0 * math.pi * 1e-7


@dataclass(frozen=True)
class WaveguideBandSpec:
    """Standard EIA rectangular waveguide internal aperture and flange specification."""

    name: str
    a_mm: float
    b_mm: float
    f_min_ghz: float
    f_max_ghz: float
    flange_style: str
    wall_thickness_mm: float


WAVEGUIDE_BANDS: tuple[WaveguideBandSpec, ...] = (
    WaveguideBandSpec("WR-112", 28.499, 12.624, 7.05, 10.0, "UG-51/U", 2.0),
    WaveguideBandSpec("WR-90", 22.860, 10.160, 8.20, 12.4, "UG-39/U", 1.6),
    WaveguideBandSpec("WR-75", 19.050, 9.525, 10.0, 15.0, "UG-419/U", 1.6),
    WaveguideBandSpec("WR-62", 15.799, 7.899, 12.4, 18.0, "UG-419/U", 1.6),
    WaveguideBandSpec("WR-51", 12.954, 6.477, 15.0, 22.0, "UG-595/U", 1.5),
    WaveguideBandSpec("WR-42", 10.668, 4.318, 18.0, 26.5, "UG-595/U", 1.4),
    WaveguideBandSpec("WR-34", 8.636, 4.318, 22.0, 33.0, "UG-1530/U", 1.4),
    WaveguideBandSpec("WR-28", 7.112, 3.556, 26.5, 40.0, "UG-599/U", 1.2),
    WaveguideBandSpec("WR-22", 5.690, 2.845, 33.0, 50.0, "UG-383/U", 1.2),
    WaveguideBandSpec("WR-19", 4.775, 2.388, 40.0, 60.0, "UG-383/U", 1.0),
    WaveguideBandSpec("WR-15", 3.759, 1.880, 50.0, 75.0, "UG-385/U", 1.0),
    WaveguideBandSpec("WR-12", 3.099, 1.549, 60.0, 90.0, "UG-387/U", 1.0),
)

_BAND_MAP: dict[str, WaveguideBandSpec] = {b.name.upper(): b for b in WAVEGUIDE_BANDS}

_CONDUCTIVITY_S_M: dict[str, float] = {
    "silver": 6.1e7,
    "copper": 5.8e7,
    "gold": 4.1e7,
    "aluminum": 3.5e7,
    "brass": 1.5e7,
}


def select_waveguide_band(center_freq_mhz: float, band_name: str | None = None) -> WaveguideBandSpec:
    """Resolve explicit EIA waveguide band or auto-select optimal TE10 band for ``center_freq_mhz``."""
    if band_name:
        key = str(band_name).strip().upper().replace("_", "-")
        if key in _BAND_MAP:
            return _BAND_MAP[key]
        raise ValueError(f"Unknown waveguide band '{band_name}'. Supported: {sorted(_BAND_MAP.keys())}.")

    f_ghz = float(center_freq_mhz) / 1000.0
    # Prefer bands whose recommended range contains f_ghz, centered closest to mid-band
    in_band = [b for b in WAVEGUIDE_BANDS if b.f_min_ghz <= f_ghz <= b.f_max_ghz]
    if in_band:
        return min(in_band, key=lambda b: abs(f_ghz - 0.5 * (b.f_min_ghz + b.f_max_ghz)))

    # Fallback: pick nearest standard band or synthesize custom scaled WR aperture if out of WR-112..WR-12
    if 1.0 <= f_ghz < 7.05:
        a_custom = round((C0_MM_MHZ / (2.0 * center_freq_mhz)) * 1.48, 3)
        return WaveguideBandSpec(
            name=f"CUSTOM-WR({a_custom:.1f}mm)",
            a_mm=a_custom,
            b_mm=round(0.45 * a_custom, 3),
            f_min_ghz=round(0.85 * f_ghz, 2),
            f_max_ghz=round(1.25 * f_ghz, 2),
            flange_style="CUSTOM_FLANGE",
            wall_thickness_mm=max(2.0, round(0.08 * a_custom, 2)),
        )
    if f_ghz > 90.0:
        a_custom = round((C0_MM_MHZ / (2.0 * center_freq_mhz)) * 1.48, 3)
        return WaveguideBandSpec(
            name=f"CUSTOM-WR({a_custom:.2f}mm)",
            a_mm=a_custom,
            b_mm=round(0.50 * a_custom, 3),
            f_min_ghz=round(0.85 * f_ghz, 2),
            f_max_ghz=round(1.25 * f_ghz, 2),
            flange_style="UG-387/U",
            wall_thickness_mm=1.0,
        )
    raise ValueError(f"center_freq_mhz ({center_freq_mhz}) must be >= 1000 MHz for waveguide synthesis.")


def _marcuvitz_thick_iris_k_and_phi(
    w_mm: float,
    a_mm: float,
    lambda_0_mm: float,
    lambda_g_mm: float,
    t_mm: float,
) -> tuple[float, float]:
    """Marcuvitz §5.2a / MYJ Eq. 8.03-1 finite-thickness symmetric inductive iris T-network (K/Z0, phi_rad).

    Reference planes are placed at the **outer septum faces** (z = -t/2, +t/2), matching the
    face-to-face ``cavity_lengths_mm`` geometry used by ``bridge_em/waveguide_3d.py``.
    Models BOTH:
      1. Exact slot cutoff/propagation wavenumber ``k_s = sqrt(|(pi/w)^2 - (2*pi/lambda_0)^2|)``
         inside finite wall thickness ``t_mm`` (evanescent attenuation when ``w < lambda_0/2``).
      2. Face-referenced positive inductive series arm reactance ``X_s / Z0 >= 0`` (vanishing as
         ``w -> 0`` or ``t -> 0``), ensuring strictly negative phase loading ``phi < 0`` and
         physical face-to-face cavity lengths ``L_cav < lambda_g / 2``.
    Recovers the exact thin-iris formula ``K = (-1 + sqrt(1 + 4*X^2)) / (2*X)``, ``phi = -atan(2*X)``
    smoothly as ``t_mm -> 0``.
    """
    ratio = max(0.005, min(0.96, w_mm / a_mm))
    tan_arg = math.tan(0.5 * math.pi * ratio)
    # Marcuvitz §5.2a symmetric zero-thickness inductive iris shunt reactance X_thin / Z0
    x_thin = (a_mm / lambda_g_mm) * (tan_arg * tan_arg) * (
        1.0 + 0.16 * (1.0 - ratio) * (1.0 - ratio)
    )
    if t_mm > 0.0 and w_mm > 1e-4:
        k0 = 2.0 * math.pi / max(1e-6, lambda_0_mm)
        kc_slot = math.pi / w_mm
        if kc_slot > k0:
            # Below-cutoff evanescent TE10 attenuation through thick inductive aperture
            gamma_s = math.sqrt(kc_slot * kc_slot - k0 * k0)
            x_p = max(1e-8, x_thin * math.exp(-gamma_s * t_mm))
            half_gt = 0.5 * gamma_s * t_mm
            shape_fac = math.tanh(half_gt) / half_gt if half_gt > 1e-6 else 1.0
        else:
            # Above-cutoff propagating slot (wide iris w > lambda_0/2)
            beta_s = math.sqrt(max(0.0, k0 * k0 - kc_slot * kc_slot))
            half_bt = min(1.15, 0.5 * beta_s * t_mm)
            x_p = max(1e-8, x_thin / max(0.35, math.cos(half_bt)))
            shape_fac = math.tan(half_bt) / half_bt if half_bt > 1e-6 else 1.0
        # Face-referenced inductive series reactance X_s / Z0 >= 0 (vanishes smoothly at w->0, w->a, and t->0)
        x_s = ((math.pi * t_mm) / max(1e-6, lambda_g_mm)) * ratio * (1.0 - ratio) * shape_fac
    else:
        x_p = max(1e-8, x_thin)
        x_s = 0.0

    # Matthaei-Young-Jones Eq. (8.03-1): exact T-network impedance inverter & electrical phase shift
    atan_xs = math.atan(x_s)
    phi = -math.atan(2.0 * x_p + x_s) - atan_xs
    k_val = abs(math.tan(0.5 * phi + atan_xs))
    return float(min(0.999, max(1e-8, k_val))), float(phi)


def _inductive_iris_k_value(
    w_mm: float,
    a_mm: float,
    lambda_g_mm: float,
    t_mm: float,
    lambda_0_mm: float | None = None,
) -> float:
    """Marcuvitz symmetric inductive iris normalized K-inverter ``K / Z0`` with finite thickness ``t_mm``."""
    lam0 = (
        float(lambda_0_mm)
        if lambda_0_mm is not None and lambda_0_mm > 0.0
        else (lambda_g_mm / math.sqrt(1.0 + (lambda_g_mm / (2.0 * a_mm)) ** 2))
    )
    k_val, _ = _marcuvitz_thick_iris_k_and_phi(w_mm, a_mm, lam0, lambda_g_mm, t_mm)
    return k_val


def _solve_iris_width_mm(
    k_target: float,
    a_mm: float,
    lambda_g_mm: float,
    t_mm: float,
    lambda_0_mm: float | None = None,
) -> tuple[float, float]:
    """Solve inductive iris aperture width ``w_mm`` and T-network phase ``phi_rad`` for ``k_target``."""
    lam0 = (
        float(lambda_0_mm)
        if lambda_0_mm is not None and lambda_0_mm > 0.0
        else (lambda_g_mm / math.sqrt(1.0 + (lambda_g_mm / (2.0 * a_mm)) ** 2))
    )
    k_clamped = max(1e-4, min(0.95, float(k_target)))
    w_lo = 0.005 * a_mm
    w_hi = 0.94 * a_mm
    k_lo, phi_lo = _marcuvitz_thick_iris_k_and_phi(w_lo, a_mm, lam0, lambda_g_mm, t_mm)
    k_hi, phi_hi = _marcuvitz_thick_iris_k_and_phi(w_hi, a_mm, lam0, lambda_g_mm, t_mm)
    if k_lo - k_clamped >= 0.0:
        return w_lo, phi_lo
    if k_hi - k_clamped <= 0.0:
        return w_hi, phi_hi
    w_sol = float(
        brentq(
            lambda w: _marcuvitz_thick_iris_k_and_phi(w, a_mm, lam0, lambda_g_mm, t_mm)[0] - k_clamped,
            w_lo,
            w_hi,
            xtol=1e-5,
        )
    )
    _, phi_sol = _marcuvitz_thick_iris_k_and_phi(w_sol, a_mm, lam0, lambda_g_mm, t_mm)
    return w_sol, phi_sol


def _extract_facing_folded_cross_couplings(cm_obj: CouplingMatrix) -> tuple[bool, list[tuple[int, int, float]]] | None:
    """Validate matrix as inline OR even-order facing-folded CQ/Folded; return None if unsupported (e.g. transversal)."""
    n = cm_obj.order
    mat = cm_obj.matrix
    # Source must couple ONLY to R1; Load must couple ONLY to RN (rejects transversal!)
    if abs(float(mat[0, 1])) <= 1e-6 or abs(float(mat[n, n + 1])) <= 1e-6:
        return None
    for k in range(2, n + 2):
        if abs(float(mat[0, k])) > 1e-5:
            return None
    for k in range(0, n):
        if abs(float(mat[k, n + 1])) > 1e-5:
            return None
    # Active sequential main chain 1-2-...-N required
    for k in range(1, n):
        if abs(float(mat[k, k + 1])) <= 1e-6:
            return None

    cross: list[tuple[int, int, float]] = []
    for i in range(1, n + 1):
        for j in range(i + 2, n + 1):
            val = float(mat[i, j])
            if abs(val) > 1e-5:
                cross.append((i - 1, j - 1, val))
    if not cross:
        return False, []
    # Folded H-plane waveguide requires even order >= 4 with strictly facing cross-pairs (c, n-1-c)
    if n < 4 or (n % 2 != 0):
        return None
    for ci, cj, _ in cross:
        if cj != n - 1 - ci:
            return None
    return True, cross


def synthesize_waveguide_iris_filter(
    cm: CouplingMatrix | np.ndarray,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    band_name: str | None = None,
    iris_thickness_mm: float | None = None,
    material: str = "silver",
) -> dict[str, Any]:
    """Synthesize a rectangular waveguide inductive-iris bandpass filter (inline or even-order H-plane folded)."""
    cm_obj = cm if isinstance(cm, CouplingMatrix) else CouplingMatrix.from_array(np.asarray(cm, dtype=np.float64), "custom")
    n = cm_obj.order
    if n < 2:
        raise ValueError(f"Waveguide filter requires order >= 2, got {n}.")
    mat = cm_obj.matrix

    if is_inline_topology(cm_obj):
        is_folded_wg, raw_cross = False, []
    else:
        chk = _extract_facing_folded_cross_couplings(cm_obj)
        if chk is None:
            raise ValueError(
                "Rectangular waveguide iris synthesis requires an inline or even-order U-folded/CQ coupling matrix "
                "(active S-1-2-...-N-L chain with at most symmetric facing cross-couplings M_{i, N+1-i})."
            )
        is_folded_wg, raw_cross = chk

    f0 = float(center_freq_mhz)
    bw = float(bandwidth_mhz)
    if f0 <= 0.0 or bw <= 0.0 or bw >= 0.45 * f0:
        raise ValueError(f"Invalid frequency/bandwidth for waveguide synthesis: f0={f0} MHz, BW={bw} MHz.")

    band = select_waveguide_band(f0, band_name=band_name)
    a_mm, b_mm = band.a_mm, band.b_mm
    fc10_mhz = C0_MM_MHZ / (2.0 * a_mm)
    fc20_mhz = 2.0 * fc10_mhz
    if f0 <= 1.05 * fc10_mhz:
        raise ValueError(
            f"f0={f0:.1f} MHz is below or too close to {band.name} TE10 cutoff ({fc10_mhz:.1f} MHz)."
        )

    lambda_0 = C0_MM_MHZ / f0
    lambda_g = lambda_0 / math.sqrt(1.0 - (fc10_mhz / f0) ** 2)

    # Guided-wavelength fractional bandwidth w_lambda = (lambda_g1 - lambda_g2) / lambda_g0
    f1 = f0 - 0.5 * bw
    f2 = f0 + 0.5 * bw
    if f1 <= 1.02 * fc10_mhz:
        raise ValueError(f"Lower passband edge {f1:.1f} MHz falls below {band.name} TE10 cutoff ({fc10_mhz:.1f} MHz).")
    lg1 = (C0_MM_MHZ / f1) / math.sqrt(1.0 - (fc10_mhz / f1) ** 2)
    lg2 = (C0_MM_MHZ / f2) / math.sqrt(1.0 - (fc10_mhz / f2) ** 2)
    w_lambda = abs(lg1 - lg2) / lambda_g

    t_iris = float(iris_thickness_mm) if iris_thickness_mm is not None else round(max(0.4, min(2.0, 0.10 * a_mm)), 2)
    if t_iris <= 0.0 or t_iris >= 0.45 * lambda_g:
        raise ValueError(f"iris_thickness_mm ({t_iris}) out of physical range.")

    # Convert normalized coupling matrix M to waveguide K-inverters:
    # K_{0,1}/Z0 = M_{S,1} * sqrt(pi * w_lambda / 2)
    # K_{i,i+1}/Z0 = M_{i,i+1} * (pi * w_lambda / 2)
    # K_{N,N+1}/Z0 = M_{N,L} * sqrt(pi * w_lambda / 2)
    scale_io = math.sqrt(0.5 * math.pi * w_lambda)
    scale_int = 0.5 * math.pi * w_lambda
    k_vals: list[float] = [abs(float(mat[0, 1])) * scale_io]
    for i in range(1, n):
        k_vals.append(abs(float(mat[i, i + 1])) * scale_int)
    k_vals.append(abs(float(mat[n, n + 1])) * scale_io)

    iris_widths_mm: list[float] = []
    iris_phases_rad: list[float] = []
    for idx_k, k_val in enumerate(k_vals):
        if not (1e-4 <= k_val <= 0.95):
            raise ValueError(
                f"Required waveguide K-inverter K[{idx_k}]={k_val:.4f} is outside realizable inductive-iris range "
                "[0.0001, 0.95]; reduce fractional bandwidth or choose a narrower waveguide band."
            )
        w_ap, phi = _solve_iris_width_mm(k_val, a_mm, lambda_g, t_iris, lambda_0_mm=lambda_0)
        iris_widths_mm.append(round(w_ap, 4))
        iris_phases_rad.append(phi)

    # Half-wave cavity physical lengths with phase-loading compensation & diagonal M_ii detuning
    cavity_lengths_mm: list[float] = []
    for k in range(n):
        theta_k = math.pi + 0.5 * (iris_phases_rad[k] + iris_phases_rad[k + 1])
        m_ii = float(mat[k + 1, k + 1])
        theta_k *= 1.0 + 0.5 * m_ii * w_lambda
        l_k = (lambda_g / (2.0 * math.pi)) * max(0.35 * math.pi, theta_k)
        cavity_lengths_mm.append(round(l_k, 4))

    # Exact Pozar Eq. (6.45) dimensionless rectangular TE101 unloaded Q_u (with 0.85 surface-finish derating):
    # Q_TE101 = (1 / delta_s) * [a * b * d * (a^2 + d^2)] / [2*b*(a^3 + d^3) + a*d*(a^2 + d^2)]
    sigma = _CONDUCTIVITY_S_M.get(str(material).lower(), 6.1e7)
    delta_s_mm = math.sqrt(1.0 / (math.pi * f0 * 1e6 * MU0 * sigma)) * 1e3
    l_avg = float(np.mean(cavity_lengths_mm))
    num = a_mm * b_mm * l_avg * (a_mm**2 + l_avg**2)
    den = (a_mm**3) * (l_avg + 2.0 * b_mm) + (l_avg**3) * (a_mm + 2.0 * b_mm)
    qu_est = round(float((1.0 / max(1e-9, delta_s_mm)) * (num / max(1e-9, den)) * 0.85), 1)
    fbw = bw / f0
    est_il_db = round(float(4.343 * n / max(0.5, qu_est * fbw)), 3)

    # Recommended CNC corner fillet radius & lambda_g-scaled port stub (suppresses evanescent TE30 iris modes)
    corner_r = round(min(1.0, max(0.25, 0.12 * min(iris_widths_mm))), 2)
    port_stub_len = round(max(4.0, 0.35 * lambda_g), 3)
    total_len = round(sum(cavity_lengths_mm) + (n + 1) * t_iris + 2.0 * port_stub_len, 3)

    warnings: list[str] = []
    if f0 > 0.92 * fc20_mhz:
        warnings.append(
            f"中心频率 {f0/1000:.2f} GHz 接近 {band.name} TE20 高次模截止 ({fc20_mhz/1000:.2f} GHz)，阻带易出现 TE20 寄生杂散。"
        )
    if min(iris_widths_mm) < 0.18 * a_mm:
        warnings.append("最窄耦合窗偏小，建议选用更高精度慢走丝 (Wire-EDM) 或适当减小膜片厚度 t_iris。")

    # Optional folded H-plane cross-coupling apertures (0-based ci, cj, width_mm)
    cross_iris_list: list[list[float | int]] = []
    neg_cross_pairs: list[list[int]] = []
    if is_folded_wg and raw_cross:
        for ci, cj, m_val in raw_cross:
            k_c = max(1e-4, min(0.90, abs(m_val) * scale_int))
            w_c, _ = _solve_iris_width_mm(k_c, a_mm, lambda_g, t_iris, lambda_0_mm=lambda_0)
            cross_iris_list.append([int(ci), int(cj), round(w_c, 4)])
            if m_val < 0.0:
                neg_cross_pairs.append([int(ci), int(cj)])

    return {
        "band": band.name,
        "layout": "u_folded" if is_folded_wg else "inline",
        "a_mm": a_mm,
        "b_mm": b_mm,
        "flange_style": band.flange_style,
        "wall_thickness_mm": band.wall_thickness_mm,
        "order": n,
        "center_freq_mhz": f0,
        "bandwidth_mhz": bw,
        "fc10_ghz": round(fc10_mhz / 1000.0, 3),
        "fc20_ghz": round(fc20_mhz / 1000.0, 3),
        "lambda_g_mm": round(lambda_g, 4),
        "iris_thickness_mm": t_iris,
        "iris_model": "marcuvitz_thick_t_network",
        "iris_phases_deg": [round(math.degrees(p), 3) for p in iris_phases_rad],
        "iris_corner_radius_mm": corner_r,
        "k_inverters": [round(v, 5) for v in k_vals],
        "iris_widths_mm": iris_widths_mm,
        "cavity_lengths_mm": cavity_lengths_mm,
        "cross_iris": cross_iris_list,
        "negative_cross_pairs": neg_cross_pairs,
        "port_stub_length_mm": port_stub_len,
        "total_length_mm": total_len,
        "estimated_unloaded_q": qu_est,
        "estimated_il_db": est_il_db,
        "warnings": warnings,
    }
