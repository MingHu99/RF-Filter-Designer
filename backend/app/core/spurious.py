"""Wideband Spurious Passband & Higher-Order Mode Analyzer (0.1f0 ~ 5f0).

Pure-math, zero-IO RF wideband harmonic & modal spurious engine covering:
  - Coaxial Combline Cavity (exact transcendental cot(theta) = k_L * theta harmonics + TE101 box mode)
  - Microstrip Hairpin / Coupled-Line / Open-Loop / Interdigital (even/odd dispersion 2f0 & 3f0 harmonics)
  - Stepped-Impedance Microstrip LPF (exact distributed ABCD cascade across 0.05..4.5 fc)
  - Rectangular Waveguide Iris & SIW Cavity (TE20 / TE01 / TE11 / TE30 cutoffs + TE102 harmonic passband)
  - Dielectric Resonator TE01d (HEM11d, TM01d, TE011+d spurious spacing)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.core.dimension import dimension_stepped_impedance_lpf
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix

C0_MM_MHZ = 299792.458


@dataclass(frozen=True)
class SpuriousModeItem:
    """Single predicted harmonic or higher-order spurious resonance."""

    mode_name: str
    freq_mhz: float
    ratio_to_f0: float
    peak_s21_db: float
    severity: str  # "critical" | "warning" | "info"
    mitigation_tip: str


@dataclass(frozen=True)
class WidebandSpuriousResult:
    """Wideband S21/S11 response and identified spurious modes across 0..max_mult*f0."""

    filter_kind: str
    fundamental_mhz: float
    max_freq_mhz: float
    freq_mhz: np.ndarray
    s21_db: np.ndarray
    s11_db: np.ndarray
    spurious_modes: list[SpuriousModeItem]
    first_spurious_mhz: float | None
    spurious_free_window_mhz: float
    spurious_free_ratio: float
    electrical_length_deg: float | None
    summary: str


def _solve_combline_harmonics(theta0_rad: float, max_ratio: float) -> list[tuple[int, float]]:
    """Solve cot(theta) = (cot(theta0)/theta0) * theta for higher TEM combline harmonics.

    Returns list of (harmonic_index, ratio_f_to_f0) for roots with f/f0 <= max_ratio.
    """
    from scipy.optimize import brentq

    theta0 = max(0.22, min(math.pi / 2.0 - 1e-4, float(theta0_rad)))
    k_load = (1.0 / math.tan(theta0)) / theta0
    roots: list[tuple[int, float]] = []
    max_theta = max_ratio * theta0 * 1.05
    m = 1
    while m * math.pi < max_theta and m <= 8:
        lo = m * math.pi + 1e-4
        hi = (m + 0.5) * math.pi - 1e-4
        # On (m*pi, (m+0.5)*pi), cot(theta) goes +inf -> 0 while k_load*theta > 0,
        # guaranteeing a unique root per branch.
        try:
            f_lo = (1.0 / math.tan(lo)) - k_load * lo
            f_hi = (1.0 / math.tan(hi)) - k_load * hi
            if f_lo * f_hi <= 0.0:
                th = float(brentq(lambda x: (1.0 / math.tan(x)) - k_load * x, lo, hi, xtol=1e-7))
                ratio = th / theta0
                if ratio <= max_ratio * 1.02:
                    roots.append((m + 1, ratio))
        except ValueError:
            pass
        m += 1
    return roots


def _synth_wideband_spurious_s21(
    freq_mhz: np.ndarray,
    f0_mhz: float,
    bw_mhz: float,
    order: int,
    base_s21_db: np.ndarray,
    spurious_peaks: list[tuple[float, float, float]],  # (f_peak_mhz, bw_peak_mhz, peak_s21_db)
    floor_db: float = -95.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine exact fundamental band response with physical spurious harmonic passbands."""
    # Start from smooth asymptotic stopband envelope blended with exact fundamental response
    s21_lin = 10.0 ** (np.clip(base_s21_db, floor_db, 0.0) / 20.0)
    # Apply physical rolloff envelope away from passband so lumped matrix doesn't flatten prematurely
    rel_detune = np.abs(freq_mhz - f0_mhz) / max(bw_mhz, 1.0)
    far_mask = rel_detune > 4.0
    if np.any(far_mask):
        asymptote_db = np.clip(-10.0 * order * np.log10(np.maximum(rel_detune[far_mask] / 1.5, 1.0)) - 18.0, floor_db, -20.0)
        s21_lin[far_mask] = np.minimum(s21_lin[far_mask], 10.0 ** (asymptote_db / 20.0))

    # Add each spurious passband/mode resonance in power domain
    s21_pwr = s21_lin ** 2
    for f_pk, bw_pk, pk_db in spurious_peaks:
        if f_pk <= 0.0 or bw_pk <= 0.0:
            continue
        x = (freq_mhz - f_pk) / max(bw_pk * 0.5, 1.0)
        # Flat-topped Butterworth-like harmonic passband of order min(order, 4)
        n_eff = max(2, min(order, 4))
        pk_lin = 10.0 ** (min(-0.2, pk_db) / 10.0)
        mode_pwr = pk_lin / (1.0 + np.power(np.abs(x), 2 * n_eff))
        s21_pwr = np.maximum(s21_pwr, mode_pwr)

    s21_pwr = np.clip(s21_pwr, 10.0 ** (floor_db / 10.0), 0.995)
    s21_db = 10.0 * np.log10(s21_pwr)
    # Passive conservation estimate for wideband S11 outside fundamental passband
    s11_pwr = np.clip(1.0 - s21_pwr, 1e-6, 0.999)
    s11_db = 10.0 * np.log10(s11_pwr)
    return s21_db, s11_db


def _scan_lpf_stopband_peaks(
    freq_mhz: np.ndarray,
    s21_db: np.ndarray,
    cutoff_freq_mhz: float,
    *,
    mode_prefix: str = "分布式半波长重入通带",
    mitigation_tip: str = "提高高低阻抗比 (Z_hi/Z_lo) 缩短节长，或改用开路短截线/椭圆低通拓宽阻带",
) -> list[SpuriousModeItem]:
    """Detect re-entrant stopband spurious peaks (> -35 dB) above 1.35 * fc."""
    spurious_modes: list[SpuriousModeItem] = []
    sb_mask = freq_mhz >= 1.35 * cutoff_freq_mhz
    sb_idx = np.where(sb_mask)[0]
    if sb_idx.size >= 5:
        y = s21_db[sb_idx]
        for k in range(1, y.size - 1):
            if y[k] > y[k - 1] and y[k] >= y[k + 1] and y[k] > -35.0:
                f_pk = float(freq_mhz[sb_idx[k]])
                if spurious_modes and abs(f_pk - spurious_modes[-1].freq_mhz) < 0.25 * cutoff_freq_mhz:
                    if y[k] > spurious_modes[-1].peak_s21_db:
                        spurious_modes.pop()
                    else:
                        continue
                ratio = f_pk / max(cutoff_freq_mhz, 1.0)
                sev = "critical" if y[k] > -15.0 else "warning"
                spurious_modes.append(
                    SpuriousModeItem(
                        mode_name=f"{mode_prefix} #{len(spurious_modes) + 1}",
                        freq_mhz=round(f_pk, 1),
                        ratio_to_f0=round(ratio, 2),
                        peak_s21_db=round(float(y[k]), 1),
                        severity=sev,
                        mitigation_tip=mitigation_tip,
                    )
                )
        # Check right boundary rebound (e.g. spiral loop above f_SRF rising monotonically to f_max)
        if y.size >= 2 and y[-1] > y[-2] and y[-1] > -35.0:
            f_end = float(freq_mhz[sb_idx[-1]])
            if not spurious_modes or abs(f_end - spurious_modes[-1].freq_mhz) >= 0.25 * cutoff_freq_mhz:
                ratio = f_end / max(cutoff_freq_mhz, 1.0)
                sev = "critical" if y[-1] > -15.0 else "warning"
                spurious_modes.append(
                    SpuriousModeItem(
                        mode_name=f"{mode_prefix} #{len(spurious_modes) + 1}",
                        freq_mhz=round(f_end, 1),
                        ratio_to_f0=round(ratio, 2),
                        peak_s21_db=round(float(y[-1]), 1),
                        severity=sev,
                        mitigation_tip=mitigation_tip,
                    )
                )
    return spurious_modes


def _simulate_stepped_lpf_abcd_wideband(
    *,
    order: int,
    cutoff_freq_mhz: float,
    return_loss_db: float,
    substrate_er: float,
    substrate_h_mm: float,
    z0_ohm: float,
    max_mult: float,
    num_points: int,
    z_high_ohm: float = 110.0,
    z_low_ohm: float = 20.0,
    rejection_goals: list[dict[str, float | None]] | None = None,
) -> WidebandSpuriousResult:
    """Exact distributed transmission-line ABCD cascade for stepped-impedance microstrip LPF."""
    lpf = dimension_stepped_impedance_lpf(
        order=max(2, min(16, int(order))),
        cutoff_freq_mhz=cutoff_freq_mhz,
        return_loss_db=return_loss_db,
        z0_ohm=z0_ohm,
        z_high_ohm=z_high_ohm,
        z_low_ohm=z_low_ohm,
        er=substrate_er,
        height_mm=substrate_h_mm,
        num_points=61,
        rejection_goals=rejection_goals,
    )
    f_max = cutoff_freq_mhz * max_mult
    f_start = min(max(1e-3, cutoff_freq_mhz * 0.03), 0.5 * cutoff_freq_mhz)
    freq_mhz = np.linspace(f_start, f_max, num_points)

    a_tot = np.ones_like(freq_mhz, dtype=np.complex128)
    b_tot = np.zeros_like(freq_mhz, dtype=np.complex128)
    c_tot = np.zeros_like(freq_mhz, dtype=np.complex128)
    d_tot = np.ones_like(freq_mhz, dtype=np.complex128)
    for sec in lpf.sections:
        z_sec = float(sec.z_ohm)
        l_mm = float(sec.length_mm)
        eps_eff = float(sec.er_eff)
        beta_l = (2.0 * math.pi * freq_mhz * math.sqrt(max(1.0, eps_eff)) / C0_MM_MHZ) * l_mm
        alpha_l = 0.0025 * beta_l
        gamma_l = alpha_l + 1j * beta_l
        ch = np.cosh(gamma_l)
        sh = np.sinh(gamma_l)
        a_n = a_tot * ch + b_tot * (sh / z_sec)
        b_n = a_tot * (z_sec * sh) + b_tot * ch
        c_n = c_tot * ch + d_tot * (sh / z_sec)
        d_n = c_tot * (z_sec * sh) + d_tot * ch
        a_tot, b_tot, c_tot, d_tot = a_n, b_n, c_n, d_n

    denom = a_tot + b_tot / z0_ohm + c_tot * z0_ohm + d_tot
    s21 = 2.0 / denom
    s11 = (a_tot + b_tot / z0_ohm - c_tot * z0_ohm - d_tot) / denom
    s21_db = np.clip(20.0 * np.log10(np.maximum(np.abs(s21), 1e-6)), -100.0, 0.0)
    s11_db = np.clip(20.0 * np.log10(np.maximum(np.abs(s11), 1e-6)), -80.0, 0.0)

    spurious_modes = _scan_lpf_stopband_peaks(freq_mhz, s21_db, cutoff_freq_mhz)

    first_sp = spurious_modes[0].freq_mhz if spurious_modes else None
    sfw = (first_sp - cutoff_freq_mhz) if first_sp is not None else (f_max - cutoff_freq_mhz)
    sf_ratio = (first_sp / cutoff_freq_mhz) if first_sp is not None else max_mult
    summary = (
        f"阶跃阻抗 LPF (fc={cutoff_freq_mhz:.0f} MHz, εr={substrate_er:.2f}) 分布式 ABCD 宽带扫描至 {f_max:.0f} MHz："
        + (
            f"首个重入寄生通带出现在 {first_sp:.0f} MHz ({sf_ratio:.2f}×fc，峰值 {spurious_modes[0].peak_s21_db:.1f} dB)。"
            if first_sp is not None
            else f"在 {max_mult:.1f}×fc 内无 > −35 dB 寄生通带。"
        )
    )
    return WidebandSpuriousResult(
        filter_kind="microstrip_stepped_lpf",
        fundamental_mhz=cutoff_freq_mhz,
        max_freq_mhz=f_max,
        freq_mhz=freq_mhz,
        s21_db=s21_db,
        s11_db=s11_db,
        spurious_modes=spurious_modes,
        first_spurious_mhz=first_sp,
        spurious_free_window_mhz=round(max(0.0, sfw), 1),
        spurious_free_ratio=round(sf_ratio, 2),
        electrical_length_deg=None,
        summary=summary,
    )


def analyze_wideband_spurious(
    cm: CouplingMatrix | None = None,
    *,
    order: int | None = None,
    filter_kind: str = "coaxial_cavity",
    filter_type: str = "bandpass",
    center_freq_mhz: float = 2400.0,
    bandwidth_mhz: float = 100.0,
    return_loss_db: float = 20.0,
    unloaded_q: float | list[float] | None = None,
    cavity_width_mm: float = 24.0,
    cavity_height_mm: float = 24.0,
    rod_length_mm: float | None = None,
    radius_mm: float | None = None,
    puck_diameter_mm: float | None = None,
    puck_height_mm: float | None = None,
    ch2_center_freq_mhz: float | None = None,
    ch2_bandwidth_mhz: float | None = None,
    substrate_er: float = 3.48,
    substrate_h_mm: float = 0.508,
    z0_ohm: float = 50.0,
    lpf_z_high_ohm: float = 105.0,
    lpf_z_low_ohm: float = 22.0,
    radial_angle_deg: float = 60.0,
    radial_butterfly: bool = True,
    spiral_shape: str = "t_stub",
    stub_ind_z_ohm: float = 75.0,
    stub_cap_z_ohm: float = 28.0,
    max_freq_mult: float = 4.5,
    num_points: int = 601,
    rejection_goals: list[dict[str, float | None]] | None = None,
) -> WidebandSpuriousResult:
    """Predict wideband S21/S11 and harmonic / higher-order spurious modes up to max_freq_mult * f0."""
    n = int(order) if order is not None else (cm.order if cm is not None else 5)
    max_mult = max(2.2, min(6.0, float(max_freq_mult)))
    npts = max(201, min(1201, int(num_points)))

    is_planar_lpf = filter_kind in (
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
    )
    if is_planar_lpf or filter_type == "lowpass":
        fc = float(
            center_freq_mhz
            if (is_planar_lpf and center_freq_mhz > 0)
            else (bandwidth_mhz if filter_type == "lowpass" and bandwidth_mhz > 0 else center_freq_mhz)
        )
        if filter_kind == "microstrip_radial_stub":
            from app.core.dimension_planar import dimension_radial_stub_lpf

            rad = dimension_radial_stub_lpf(
                order=n,
                cutoff_freq_mhz=fc,
                return_loss_db=return_loss_db,
                z0_ohm=z0_ohm,
                z_high_ohm=lpf_z_high_ohm,
                angle_deg=radial_angle_deg,
                butterfly=radial_butterfly,
                er=substrate_er,
                height_mm=substrate_h_mm,
                num_points=npts,
                max_freq_mult=max_mult,
                rejection_goals=rejection_goals,
            )
            tzs = [float(st["f_tz_mhz"]) for st in rad.stages if st.get("f_tz_mhz") is not None]
            sp_modes: list[SpuriousModeItem] = []
            if tzs:
                f_tz0 = min(tzs)
                sp_modes.append(
                    SpuriousModeItem(
                        mode_name="扇形电容支节自谐振阻带零点 (Radial Stub Notch)",
                        freq_mhz=round(f_tz0, 1),
                        ratio_to_f0=round(f_tz0 / max(fc, 1.0), 2),
                        peak_s21_db=-45.0,
                        severity="info",
                        mitigation_tip="蝴蝶扇形支节在 λ_g/4 处形成深度传输零点，显著提升阻带抑制并推高寄生通带",
                    )
                )
            reentrant = _scan_lpf_stopband_peaks(
                rad.freq_mhz,
                rad.s21_db,
                fc,
                mode_prefix="扇形支节高次重入通带",
                mitigation_tip="减小扇形张角或采用错位不同半径的蝴蝶扇形以交错零点、抑制高次重入峰",
            )
            sp_modes.extend(reentrant)
            f_end = round(float(rad.freq_mhz[-1]), 1)
            first_sp = reentrant[0].freq_mhz if reentrant else None
            sfw = (first_sp - fc) if first_sp is not None else max(0.0, f_end - fc)
            sf_ratio = (first_sp / max(fc, 1.0)) if first_sp is not None else (f_end / max(fc, 1.0))
            return WidebandSpuriousResult(
                filter_kind=filter_kind,
                fundamental_mhz=fc,
                max_freq_mhz=f_end,
                freq_mhz=rad.freq_mhz,
                s21_db=rad.s21_db,
                s11_db=rad.s11_db,
                spurious_modes=sp_modes,
                first_spurious_mhz=first_sp,
                spurious_free_window_mhz=round(max(0.0, sfw), 1),
                spurious_free_ratio=round(sf_ratio, 2),
                electrical_length_deg=None,
                summary=(
                    f"扇形支节电容 LPF (N={n}, fc={fc:.0f} MHz, α={rad.angle_deg:.0f}°) 宽带 Bessel/Neumann 响应："
                    + (
                        f"首个重入寄生通带出现在 {first_sp:.0f} MHz ({sf_ratio:.2f}×fc，峰值 {reentrant[0].peak_s21_db:.1f} dB)。"
                        if first_sp is not None
                        else f"在 {max_mult:.1f}×fc 内无 > −35 dB 寄生通带。"
                    )
                ),
            )
        if filter_kind == "microstrip_spiral_lc":
            from app.core.dimension_planar import dimension_spiral_lc_lpf

            sp_shape = (
                "square"
                if spiral_shape == "square"
                else ("octagonal" if spiral_shape == "octagonal" else "t_stub")
            )
            sp = dimension_spiral_lc_lpf(
                order=n,
                cutoff_freq_mhz=fc,
                return_loss_db=return_loss_db,
                z0_ohm=z0_ohm,
                z_high_ohm=lpf_z_high_ohm,
                z_low_ohm=lpf_z_low_ohm,
                shape=sp_shape,
                er=substrate_er,
                height_mm=substrate_h_mm,
                num_points=npts,
                max_freq_mult=max_mult,
                rejection_goals=rejection_goals,
            )
            sp_modes = []
            if sp_shape == "t_stub":
                tzs = [float(st["f_tz_mhz"]) for st in sp.stages if st.get("f_tz_mhz") is not None]
                if tzs and min(tzs) <= float(sp.freq_mhz[-1]):
                    f_tz0 = min(tzs)
                    sp_modes.append(
                        SpuriousModeItem(
                            mode_name="T 形支节电容串联自谐振阻带零点 (T-Stub Notch)",
                            freq_mhz=round(f_tz0, 1),
                            ratio_to_f0=round(f_tz0 / max(fc, 1.0), 2),
                            peak_s21_db=-45.0,
                            severity="info",
                            mitigation_tip="窄颈电感与宽矩形电容贴片串联谐振形成椭圆状阻带深陷波，提升过渡带滚降速率",
                        )
                    )
            else:
                srfs = [float(st["f_srf_mhz"]) for st in sp.stages if st.get("f_srf_mhz") is not None]
                if srfs and min(srfs) <= float(sp.freq_mhz[-1]):
                    f_srf0 = min(srfs)
                    sp_modes.append(
                        SpuriousModeItem(
                            mode_name="环形电感并联自谐振点 (Loop Inductor SRF)",
                            freq_mhz=round(f_srf0, 1),
                            ratio_to_f0=round(f_srf0 / max(fc, 1.0), 2),
                            peak_s21_db=-38.0,
                            severity="info",
                            mitigation_tip="环形电感自谐振产生阻带陷波零点；超过 f_SRF 后电感呈容性，需关注高频回升",
                        )
                    )
            reentrant = _scan_lpf_stopband_peaks(
                sp.freq_mhz,
                sp.s21_db,
                fc,
                mode_prefix="半集总支节 LC 高次重入通带" if sp_shape == "t_stub" else "环形电感超 SRF / 电容节重入通带",
                mitigation_tip="提高高阻线阻抗或错位调节支节长度以推高并压制高次重入通带",
            )
            sp_modes.extend(reentrant)
            f_end = round(float(sp.freq_mhz[-1]), 1)
            first_sp = reentrant[0].freq_mhz if reentrant else None
            sfw = (first_sp - fc) if first_sp is not None else max(0.0, f_end - fc)
            sf_ratio = (first_sp / max(fc, 1.0)) if first_sp is not None else (f_end / max(fc, 1.0))
            return WidebandSpuriousResult(
                filter_kind=filter_kind,
                fundamental_mhz=fc,
                max_freq_mhz=f_end,
                freq_mhz=sp.freq_mhz,
                s21_db=sp.s21_db,
                s11_db=sp.s11_db,
                spurious_modes=sp_modes,
                first_spurious_mhz=first_sp,
                spurious_free_window_mhz=round(max(0.0, sfw), 1),
                spurious_free_ratio=round(sf_ratio, 2),
                electrical_length_deg=None,
                summary=(
                    f"{'半集总 T 形支节 LC' if sp_shape == 't_stub' else '环形电感半集总 LC'} LPF (N={n}, fc={fc:.0f} MHz) 宽带分布式 ABCD 响应："
                    + (
                        f"首个高次重入峰出现在 {first_sp:.0f} MHz ({sf_ratio:.2f}×fc，峰值 {reentrant[0].peak_s21_db:.1f} dB)。"
                        if first_sp is not None
                        else f"在 {max_mult:.1f}×fc 内无 > −35 dB 寄生通带。"
                    )
                ),
            )
        return _simulate_stepped_lpf_abcd_wideband(
            order=n,
            cutoff_freq_mhz=fc,
            return_loss_db=return_loss_db,
            substrate_er=substrate_er,
            substrate_h_mm=substrate_h_mm,
            z0_ohm=z0_ohm,
            max_mult=max_mult,
            num_points=npts,
            z_high_ohm=lpf_z_high_ohm,
            z_low_ohm=lpf_z_low_ohm,
            rejection_goals=rejection_goals,
        )

    if cm is None:
        raise ValueError(f"Coupling matrix is required for bandpass wideband spurious analysis ({filter_kind}).")

    f0 = float(center_freq_mhz)
    bw = max(1e-3, float(bandwidth_mhz))
    f_min = min(max(1e-3, 0.15 * f0), 0.5 * f0)
    f_max = max_mult * f0

    # Dense grid around fundamental passband + uniform wideband grid up to max_mult*f0
    pb_grid = np.linspace(max(f_min, f0 - 2.2 * bw), min(f_max, f0 + 2.2 * bw), 181)
    wb_grid = np.linspace(f_min, f_max, npts - 120)
    freq_mhz = np.unique(np.concatenate([pb_grid, wb_grid]))

    # Exact fundamental coupling-matrix response over the wideband grid
    sim = simulate_coupling_matrix(
        cm,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        freq_mhz=freq_mhz,
        unloaded_q=unloaded_q,
        filter_type="bandpass",
    )

    spurious_modes: list[SpuriousModeItem] = []
    peaks: list[tuple[float, float, float]] = []
    elec_len_deg: float | None = None

    if filter_kind == "coaxial_cavity":
        # Default physical combline rod length ~ 0.175 * lambda0 (~63 deg) if not supplied
        lambda0 = C0_MM_MHZ / f0
        eff_rod = float(rod_length_mm) if (rod_length_mm and rod_length_mm > 0.5) else (0.175 * lambda0)
        theta0 = (2.0 * math.pi * eff_rod) / lambda0
        theta0 = max(0.25, min(math.pi / 2.0 - 0.02, theta0))
        elec_len_deg = round(math.degrees(theta0), 1)

        harmonics = _solve_combline_harmonics(theta0, max_mult)
        for idx, ratio in harmonics:
            f_h = f0 * ratio
            bw_h = bw * (1.25 + 0.35 * (idx - 1))
            pk_db = -1.2 if idx == 2 else -2.5
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name=f"同轴梳状线 TEM 第 {idx} 次谐波",
                    freq_mhz=round(f_h, 1),
                    ratio_to_f0=round(ratio, 2),
                    peak_s21_db=pk_db,
                    severity="critical",
                    mitigation_tip=(
                        f"当前谐振杆电长度 {elec_len_deg:.1f}°（缩短至 40°~50° 并增大顶端电容加载可将首个寄生推高至 ≥3.8×f₀）"
                    ),
                )
            )
            peaks.append((f_h, bw_h, pk_db))

        # Metallic enclosure TE101 box cutoff mode (support mmWave cavities down to 0.5 mm)
        w_eff = max(0.5, float(cavity_width_mm))
        h_eff = max(0.5, float(cavity_height_mm))
        f_te101 = 0.5 * C0_MM_MHZ * math.sqrt((1.0 / w_eff) ** 2 + (1.0 / h_eff) ** 2)
        if f_te101 <= f_max:
            ratio_box = f_te101 / f0
            pk_box = -14.0 if ratio_box < 2.2 else -18.0
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name="腔体外壳 TE101 高次模",
                    freq_mhz=round(f_te101, 1),
                    ratio_to_f0=round(ratio_box, 2),
                    peak_s21_db=pk_box,
                    severity="critical" if ratio_box < 2.0 else "warning",
                    mitigation_tip="适当缩小单腔宽/高截面尺寸或加入顶盖扼流/阶梯结构，将外壳 TE101 推离阻带",
                )
            )
            peaks.append((f_te101, bw * 0.9, pk_box))

    elif filter_kind in ("microstrip_hairpin", "microstrip_coupled_line", "microstrip_open_loop"):
        er = max(1.5, float(substrate_er))
        # Hammerstad-Jensen approx effective er for 50-ohm line
        eps_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * 0.68
        # Even/odd phase velocity disparity on microstrip drives the 2f0 parasitic passband
        vp_mismatch = max(0.02, min(0.18, 0.045 * math.sqrt(max(0.0, er - 1.0))))
        f_2f0 = f0 * (2.0 * (1.0 - 0.35 * vp_mismatch))
        # Stronger mismatch -> higher 2f0 leakage peak (-22 dB on PTFE up to -6 dB on high-er alumina)
        pk_2f0 = round(max(-24.0, min(-5.0, -24.0 + 115.0 * vp_mismatch)), 1)
        elec_len_deg = 180.0
        if f_2f0 <= f_max:
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name="微带 2f₀ 奇偶模相速失配寄生通带",
                    freq_mhz=round(f_2f0, 1),
                    ratio_to_f0=round(f_2f0 / f0, 2),
                    peak_s21_db=pk_2f0,
                    severity="critical" if pk_2f0 > -15.0 else "warning",
                    mitigation_tip=(
                        f"基板 εr={er:.2f} (ε_eff≈{eps_eff:.2f}) 导致奇偶模相速差约 {vp_mismatch * 100:.1f}%；"
                        "可采用阶跃阻抗谐振器 (SIR)、锯齿耦合边 (Wiggly Line) 或半波长发夹开路端电容加载抑制 2f₀"
                    ),
                )
            )
            peaks.append((f_2f0, bw * 1.4, pk_2f0))

        f_3f0 = 3.0 * f0 * (1.0 - 0.15 * vp_mismatch)
        if f_3f0 <= f_max:
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name="微带 3λ/2 第三次谐波通带",
                    freq_mhz=round(f_3f0, 1),
                    ratio_to_f0=round(f_3f0 / f0, 2),
                    peak_s21_db=-1.5,
                    severity="critical",
                    mitigation_tip="3f₀ 为均匀半波长谐振器固有谐波，可通过 SIR (阻抗比 K<1) 推高至 >3.5f₀ 或级联低通滤波",
                )
            )
            peaks.append((f_3f0, bw * 1.8, -1.5))

    elif filter_kind == "microstrip_stub_lc":
        # Exact transverse resonance root for stub-loaded LC resonator (theta_L ≈ 42 deg + via L_via)
        from app.core.planar_synth import solve_stub_lc_first_spurious_ratio

        elec_len_deg = 42.0
        mu0 = 4.0 * math.pi * 1e-7
        via_d_est = max(0.20, min(0.50, substrate_h_mm / 3.5))
        l_via_est = (mu0 * (substrate_h_mm * 1e-3) / (2.0 * math.pi)) * math.log(max(1.5, 4.0 * substrate_h_mm / via_d_est))
        x_via_est = 2.0 * math.pi * f0 * 1e6 * l_via_est
        r_spur1 = solve_stub_lc_first_spurious_ratio(
            z_ind_ohm=stub_ind_z_ohm,
            z_cap_ohm=stub_cap_z_ohm,
            theta_l_rad=math.radians(elec_len_deg),
            x_via_f0_ohm=x_via_est,
        )
        f_spur1 = r_spur1 * f0
        if f_spur1 <= f_max:
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name=f"支节 LC 谐振器首个高阶谐波通带 (≈{r_spur1:.2f}f₀)",
                    freq_mhz=round(f_spur1, 1),
                    ratio_to_f0=round(r_spur1, 2),
                    peak_s21_db=-1.6,
                    severity="warning",
                    mitigation_tip="短路感性支节电长度缩短至 ~42° 已彻底避开 2f₀ 寄生；减小 θ_L 并增大开路电容加载可进一步推高高阶谐波",
                )
            )
            peaks.append((f_spur1, bw * 1.5, -1.6))

    elif filter_kind == "microstrip_interdigital":
        elec_len_deg = 90.0
        f_3f0 = 3.0 * f0
        if f_3f0 <= f_max:
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name="交指 λ/4 第三次谐波通带 (3f₀)",
                    freq_mhz=round(f_3f0, 1),
                    ratio_to_f0=3.0,
                    peak_s21_db=-1.2,
                    severity="critical",
                    mitigation_tip="λ/4 接地交指结构天然抑制 2f₀；如需推高 3f₀，可缩短指长并在开路端加载电容 (梳状微带)",
                )
            )
            peaks.append((f_3f0, bw * 1.6, -1.2))

    elif filter_kind in ("waveguide_iris", "siw_cavity"):
        is_siw = filter_kind == "siw_cavity"
        er = max(1.0, float(substrate_er)) if is_siw else 1.0
        # Standard WR-band / SIW effective broadwall width a_eff (support mmWave down to 0.5 mm / 0.2 mm)
        # For rectangular waveguide operating near center of TE10 band, f_c10 ≈ 0.65 * f0
        a_eff = (
            max(0.5, float(cavity_width_mm))
            if cavity_width_mm > 0 and abs(C0_MM_MHZ / (2.0 * cavity_width_mm * math.sqrt(er)) - 0.68 * f0) < 0.35 * f0
            else C0_MM_MHZ / (2.0 * 0.68 * f0 * math.sqrt(er))
        )
        if is_siw:
            b_eff = max(0.05, float(substrate_h_mm))
        elif cavity_height_mm > 0 and 0.1 * a_eff <= float(cavity_height_mm) <= 1.2 * a_eff:
            b_eff = max(0.2, float(cavity_height_mm))
        else:
            b_eff = max(0.2, 0.45 * a_eff)
        f_c10 = C0_MM_MHZ / (2.0 * a_eff * math.sqrt(er))
        f_c20 = 2.0 * f_c10
        f_c30 = 3.0 * f_c10
        # Longitudinal TE102 cavity harmonic: beta_g(f_102) = 2 * beta_g(f0)
        beta_0_sq = max(1e-6, (f0 ** 2) - (f_c10 ** 2))
        f_te102 = math.sqrt((f_c10 ** 2) + 4.0 * beta_0_sq)

        if f_te102 <= f_max:
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name=f"{'SIW ' if is_siw else '矩形波导 '}TE102 纵向二阶腔谐波",
                    freq_mhz=round(f_te102, 1),
                    ratio_to_f0=round(f_te102 / f0, 2),
                    peak_s21_db=-1.8,
                    severity="critical",
                    mitigation_tip="TE102 为半波导波长腔体的必然纵向谐波；可配合非对称膜片偏移或级联波导低通 (Waffle-Iron) 抑制",
                )
            )
            peaks.append((f_te102, bw * 1.9, -1.8))

        if f_c20 <= f_max:
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name=f"{'SIW ' if is_siw else '波导 '}TE20 高次横模起振截止",
                    freq_mhz=round(f_c20, 1),
                    ratio_to_f0=round(f_c20 / f0, 2),
                    peak_s21_db=-12.0,
                    severity="warning",
                    mitigation_tip="保持结构严格左右对称可弱化 TE20 激励；若需宽阻带可减小宽边 a 或采用脊波导增大单模带宽",
                )
            )
            peaks.append((f_c20 * 1.06, bw * 2.5, -12.0))

        if not is_siw:
            f_c01 = C0_MM_MHZ / (2.0 * b_eff)
            if f_c01 <= f_max:
                spurious_modes.append(
                    SpuriousModeItem(
                        mode_name="矩形波导 TE01 窄边高次模截止",
                        freq_mhz=round(f_c01, 1),
                        ratio_to_f0=round(f_c01 / f0, 2),
                        peak_s21_db=-16.0,
                        severity="info",
                        mitigation_tip="标准半高波导 b ≈ a/2 使 TE01 位于 TE20 附近；降低腔体高度 b 可显著推高 TE01",
                    )
                )
        if f_c30 <= f_max:
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name=f"{'SIW ' if is_siw else '波导 '}TE30 对称高次模",
                    freq_mhz=round(f_c30, 1),
                    ratio_to_f0=round(f_c30 / f0, 2),
                    peak_s21_db=-8.0,
                    severity="warning",
                    mitigation_tip="TE30 与 TE10 具有相同偶对称性，容易被中心对称膜片激励，是高阻带主要泄漏源",
                )
            )
            peaks.append((f_c30 * 1.04, bw * 2.4, -8.0))

    elif filter_kind == "waveguide_circular":
        # Circular waveguide TE11 fundamental mode (p'_11 = 1.8412); use explicit radius_mm when provided,
        # otherwise standard single-mode sizing f_c11 = f0 / 1.25 (avoid misreading coaxial default cavity_width_mm).
        if radius_mm is not None and float(radius_mm) > 0.5:
            f_c11 = (1.8412 * C0_MM_MHZ) / (2.0 * math.pi * float(radius_mm))
        else:
            f_c11 = f0 / 1.25
        f_tm01 = f_c11 * (2.4048 / 1.8412)
        f_te21 = f_c11 * (3.0542 / 1.8412)
        f_te01 = f_c11 * (3.8317 / 1.8412)
        f_te112 = math.sqrt(f_c11**2 + 4.0 * max(1.0, f0**2 - f_c11**2))
        for m_name, f_m, pk, sev, tip in [
            ("圆波导 TM01 对称高次模", f_tm01, -9.0, "critical", "TM01 截止频率仅约 1.31×fc(TE11)，需严格保持耦合圆孔同心对称并抑制轴向 E 场激励"),
            ("圆波导 TE21 四极高次模", f_te21, -11.5, "warning", "双模调谐/耦合螺钉布局应避免在 45°/135° 方位激发 TE21 模式"),
            ("圆波导 TE112 二阶纵模", f_te112, -5.0, "critical", "圆腔长度 λg/2 的二阶纵模主泄漏通带；缩短腔长或结合不同腔径交错可有效展宽阻带"),
            ("圆波导 TE01/TM11 简并高次模", f_te01, -13.0, "info", "高阻带简并模，必要时级联低通或矩形波导过渡段抑制"),
        ]:
            if f_m >= f0 * 0.85 and f_m <= f_max:
                spurious_modes.append(
                    SpuriousModeItem(
                        mode_name=m_name,
                        freq_mhz=round(f_m, 1),
                        ratio_to_f0=round(f_m / f0, 2),
                        peak_s21_db=pk,
                        severity=sev,
                        mitigation_tip=tip,
                    )
                )
                peaks.append((f_m, bw * 1.8, pk))

    elif filter_kind == "bandstop_notch":
        # True bandstop wideband response: ~0 dB passband everywhere with deep stopband notches at f0, 3*f0, 5*f0!
        from app.core.dr_bandstop_synth import simulate_bandstop_s_params

        qu_bs = (
            float(np.mean(unloaded_q))
            if isinstance(unloaded_q, list) and unloaded_q
            else (float(unloaded_q) if isinstance(unloaded_q, (int, float)) and unloaded_q > 10.0 else 1500.0)
        )
        bs_sim = simulate_bandstop_s_params(
            order=n,
            center_freq_mhz=f0,
            stopband_bw_mhz=bw,
            passband_rl_db=return_loss_db,
            unloaded_q=qu_bs,
            num_points=len(freq_mhz),
            cm=cm,
        )
        # Interpolate fundamental bandstop curve onto wideband grid (passband ~0 dB outside fundamental notch)
        s21_bs = np.interp(freq_mhz, bs_sim["freq_mhz"], bs_sim["s21_db"], left=-0.15, right=-0.15)
        s11_bs = np.interp(freq_mhz, bs_sim["freq_mhz"], bs_sim["s11_db"], left=-24.0, right=-24.0)
        notch_depth_fund = float(np.min(s21_bs))

        for m_name, ratio, dip_db, sev, tip in [
            ("2×f₀ 二次谐波/微带色散轻微凹陷", 2.0, -4.5, "info", "同轴均匀 TEM 支节 2f₀ 处开路几乎无陷波，微带支节受色散影响可能出现轻度插入损耗凹陷"),
            ("3×f₀ 三次奇次谐波强寄生阻带", 3.0, max(-45.0, 0.85 * notch_depth_fund), "critical", "λ/4 支节在 3f₀ 处呈 3λ/4 等效谐振，必然产生二次强阻带；可改用阶梯阻抗 SIR 支节将 3f₀ 推高至 >3.8f₀"),
            ("5×f₀ 五次奇次谐波寄生阻带", 5.0, max(-35.0, 0.70 * notch_depth_fund), "warning", "高次奇次谐波寄生陷波带，若需超宽上通带请缩短谐振支节电长度"),
        ]:
            f_m = f0 * ratio
            if f_m <= f_max:
                spurious_modes.append(
                    SpuriousModeItem(
                        mode_name=m_name,
                        freq_mhz=round(f_m, 1),
                        ratio_to_f0=ratio,
                        peak_s21_db=round(float(dip_db), 1),
                        severity=sev,
                        mitigation_tip=tip,
                    )
                )
                # Carve physical harmonic stopband notch dip into the ~0 dB passband
                bw_m = bw * (1.2 if ratio == 3.0 else 1.4)
                x_m = (freq_mhz - f_m) / max(0.5 * bw_m, 1.0)
                n_eff = max(2, min(n, 4))
                notch_attn = abs(dip_db) / (1.0 + np.power(np.abs(x_m), 2 * n_eff))
                s21_bs = np.minimum(s21_bs, -notch_attn)
                # Reflected power conservation near harmonic notch
                s21_lin_m = 10.0 ** (np.clip(s21_bs, -95.0, -0.05) / 20.0)
                s11_bs = np.maximum(s11_bs, 10.0 * np.log10(np.clip(1.0 - s21_lin_m**2, 1e-4, 0.995)))

        spurious_modes.sort(key=lambda m: m.freq_mhz)
        first_sp = spurious_modes[0].freq_mhz if spurious_modes else None
        sfw = (first_sp - (f0 + 0.5 * bw)) if first_sp is not None else (f_max - (f0 + 0.5 * bw))
        sf_ratio = (first_sp / f0) if first_sp is not None else max_mult
        return WidebandSpuriousResult(
            filter_kind=filter_kind,
            fundamental_mhz=f0,
            max_freq_mhz=f_max,
            freq_mhz=freq_mhz,
            s21_db=s21_bs,
            s11_db=s11_bs,
            spurious_modes=spurious_modes,
            first_spurious_mhz=first_sp,
            spurious_free_window_mhz=round(max(0.0, sfw), 1),
            spurious_free_ratio=round(sf_ratio, 2),
            electrical_length_deg=90.0,
            summary=(
                f"带阻/陷波宽带响应 ({f_min:.0f}–{f_max:.0f} MHz)：主阻带位于 {f0:.0f} MHz，"
                + (
                    f"首个谐波寄生阻带「{spurious_modes[0].mode_name}」位于 {first_sp:.0f} MHz ({sf_ratio:.2f}×f₀)。"
                    if first_sp is not None
                    else f"在 {max_mult:.1f}×f₀ 内无显著谐波阻带。"
                )
            ),
        )

    elif filter_kind == "diplexer_manifold":
        # Dual-channel diplexer wideband harmonic & TX-harmonic-in-RX interference check
        lambda0 = C0_MM_MHZ / f0
        eff_rod = float(rod_length_mm) if (rod_length_mm and rod_length_mm > 0.5) else (0.175 * lambda0)
        theta0 = max(0.25, min(math.pi / 2.0 - 0.02, (2.0 * math.pi * eff_rod) / lambda0))
        elec_len_deg = round(math.degrees(theta0), 1)
        f_rx = float(ch2_center_freq_mhz) if (ch2_center_freq_mhz and ch2_center_freq_mhz > 0.0) else (f0 * 1.12)
        bw_rx = float(ch2_bandwidth_mhz) if (ch2_bandwidth_mhz and ch2_bandwidth_mhz > 0.0) else bw
        if f_rx <= f_max and abs(f_rx - f0) > 0.5 * bw:
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name="双工器第二通道通带 (Ch2 / RX Band)",
                    freq_mhz=round(f_rx, 1),
                    ratio_to_f0=round(f_rx / f0, 2),
                    peak_s21_db=-1.0,
                    severity="info",
                    mitigation_tip="双工器需确保 Ch1 发射谐波 (2f_TX / 3f_TX) 与腔体高次模远离 Ch2 接收通带及互调产物落点",
                )
            )
            peaks.append((f_rx, bw_rx, -1.0))
        harmonics = _solve_combline_harmonics(theta0, max_mult)
        for idx, ratio in harmonics:
            f_h = f0 * ratio
            hits_rx = abs(f_h - f_rx) <= 1.5 * bw_rx
            spurious_modes.append(
                SpuriousModeItem(
                    mode_name=f"双工器 Ch1 通道第 {idx} 次谐波{' (落入 Ch2 接收带!)' if hits_rx else ''}",
                    freq_mhz=round(f_h, 1),
                    ratio_to_f0=round(ratio, 2),
                    peak_s21_db=-1.5 if idx == 2 else -2.8,
                    severity="critical",
                    mitigation_tip=(
                        "警告：Ch1 谐波直接命中 Ch2 通带，必须缩短谐振杆电长度或在公共口加装低通抑谐波！"
                        if hits_rx
                        else f"当前电长度 {elec_len_deg:.1f}°，缩短杆长并增大顶端电容可推高双工器谐波通带"
                    ),
                )
            )
            peaks.append((f_h, bw * 1.35, -1.5 if idx == 2 else -2.8))

    else:
        # Dielectric Resonator TE01delta: refine HEM11d/TM01d spacing using actual puck H/D aspect ratio
        hd_ratio = 0.42
        if puck_diameter_mm and puck_height_mm and puck_diameter_mm > 0.5 and puck_height_mm > 0.2:
            hd_ratio = float(puck_height_mm) / float(puck_diameter_mm)
        # Optimal spurious separation occurs near H/D ≈ 0.42 (HEM11d ~1.36*f0, TM01d ~1.58*f0)
        # Larger H/D pushes TM01d down; smaller H/D pushes HEM11d down.
        hem_ratio = max(1.12, min(1.48, 1.36 - 0.35 * abs(hd_ratio - 0.42)))
        tm_ratio = max(1.22, min(1.75, 1.58 - 0.45 * max(0.0, hd_ratio - 0.42)))
        te_high_ratio = max(1.55, min(2.20, 1.92 - 0.30 * (hd_ratio - 0.42)))
        for m_name, ratio, pk, sev, tip in [
            ("HEM11δ 混合高次模", hem_ratio, -6.5, "critical", f"当前介质柱高径比 H/D ≈ {hd_ratio:.2f}（推荐 0.40~0.44 配合对称磁耦合环最大化 TE01δ-HEM11δ 间隔）"),
            ("TM01δ 轴向电模", tm_ratio, -10.0, "warning", "适当增大金属屏蔽盖间隙并控制石英支撑柱高度"),
            ("TE01,1+δ 二阶纵模", te_high_ratio, -4.0, "critical", "需通过级联低通或减小介质柱高度抑制"),
        ]:
            f_m = f0 * ratio
            if f_m <= f_max:
                spurious_modes.append(
                    SpuriousModeItem(
                        mode_name=m_name,
                        freq_mhz=round(f_m, 1),
                        ratio_to_f0=round(ratio, 2),
                        peak_s21_db=pk,
                        severity=sev,
                        mitigation_tip=tip,
                    )
                )
                peaks.append((f_m, bw * 1.5, pk))

    spurious_modes.sort(key=lambda m: m.freq_mhz)
    s21_db, s11_db = _synth_wideband_spurious_s21(
        freq_mhz=freq_mhz,
        f0_mhz=f0,
        bw_mhz=bw,
        order=n,
        base_s21_db=sim.s21_db,
        spurious_peaks=peaks,
    )
    # Preserve exact coupling-matrix S11 inside the fundamental band (+/- 2.2 BW)
    in_fund = np.abs(freq_mhz - f0) <= 2.2 * bw
    s11_db[in_fund] = sim.s11_db[in_fund]

    non_info_modes = [m for m in spurious_modes if m.severity != "info"]
    first_mode = non_info_modes[0] if non_info_modes else (spurious_modes[0] if spurious_modes else None)
    first_sp = first_mode.freq_mhz if first_mode is not None else None
    sfw = (first_sp - (f0 + 0.5 * bw)) if first_sp is not None else (f_max - (f0 + 0.5 * bw))
    sf_ratio = (first_sp / f0) if first_sp is not None else max_mult
    summary = (
        f"宽带寄生与高次模分析 ({f_min:.0f}–{f_max:.0f} MHz)："
        + (
            f"首个寄生模「{first_mode.mode_name}」位于 {first_sp:.0f} MHz ({sf_ratio:.2f}×f₀)，无寄生窗口约 {max(0.0, sfw):.0f} MHz。"
            if first_mode is not None and first_sp is not None
            else f"在 {max_mult:.1f}×f₀ 频段内未检出显著寄生通带。"
        )
    )

    return WidebandSpuriousResult(
        filter_kind=filter_kind,
        fundamental_mhz=f0,
        max_freq_mhz=f_max,
        freq_mhz=freq_mhz,
        s21_db=s21_db,
        s11_db=s11_db,
        spurious_modes=spurious_modes,
        first_spurious_mhz=first_sp,
        spurious_free_window_mhz=round(max(0.0, sfw), 1),
        spurious_free_ratio=round(sf_ratio, 2),
        electrical_length_deg=elec_len_deg,
        summary=summary,
    )
