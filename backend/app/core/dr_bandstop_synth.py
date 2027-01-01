"""Dielectric Resonator (TE01δ) Cavity Synthesis & Bandstop / Notch Filter Synthesis (P2-1b/c).

Pure-math, zero-IO synthesis module cleanly separated from coaxial and planar engines:
  1. ``synthesize_dr_filter``: Commercial high-εr low-loss microwave ceramic puck catalog
     (ZST εr=36, BMT εr=24, Alumina εr=9.8, CTNA εr=45), Kajfez/Guillon TE01δ resonant puck
     sizing inside a cylindrical/square metallic shield with low-εr quartz support spacer,
     inter-cavity coupling spacing/iris aperture, unloaded Q_u (dielectric + shield loss),
     and HEM11δ spurious mode separation.
  2. ``synthesize_bandstop_notch_filter``: Exact N-pole Chebyshev bandstop (notch) filter
     synthesis via exact lowpass-to-bandstop transformation ``Omega_BS = -1 / Omega_BP``,
     computing prototype g-values, shunt/series resonator slope parameters, finite-Q notch
     depth, simulated S11/S21 dB response, and 3 dB / rejection bandwidth metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.matrix import CouplingMatrix
from app.core.response import bandpass_to_lowpass_omega
from app.core.synth import is_inline_topology, synthesize_coupling_matrix

C0_MM_MHZ = 299792.458


@dataclass(frozen=True)
class DielectricCeramicPreset:
    """Commercial microwave dielectric resonator ceramic material specification."""

    id: str
    name: str
    er: float
    qf_ghz: float  # Q * f0 product in GHz (e.g., 45000 -> Q_d = 9000 at 5 GHz)
    tau_f_ppm_per_c: float  # Temperature coefficient of resonant frequency (ppm/°C)
    max_freq_ghz: float


DR_CERAMIC_CATALOG: dict[str, DielectricCeramicPreset] = {
    "zst_36": DielectricCeramicPreset(
        id="zst_36",
        name="ZrSnTiO4 (ZST, εr=36, 零温漂基站介质)",
        er=36.0,
        qf_ghz=45000.0,
        tau_f_ppm_per_c=0.5,
        max_freq_ghz=12.0,
    ),
    "bmt_24": DielectricCeramicPreset(
        id="bmt_24",
        name="Ba(Mg1/3Ta2/3)O3 (BMT, εr=24, 超高Q卫星介质)",
        er=24.0,
        qf_ghz=180000.0,
        tau_f_ppm_per_c=1.0,
        max_freq_ghz=30.0,
    ),
    "ctna_45": DielectricCeramicPreset(
        id="ctna_45",
        name="CaTiO3-NdAlO3 (CTNA, εr=45, 紧凑高介电)",
        er=45.0,
        qf_ghz=44000.0,
        tau_f_ppm_per_c=0.0,
        max_freq_ghz=8.0,
    ),
    "alumina_98": DielectricCeramicPreset(
        id="alumina_98",
        name="99.6% 氧化铝陶瓷 (Al2O3, εr=9.8, 毫米波低损耗)",
        er=9.8,
        qf_ghz=120000.0,
        tau_f_ppm_per_c=-45.0,
        max_freq_ghz=60.0,
    ),
}


def _validate_dr_facing_folded_cross(cm_obj: CouplingMatrix) -> tuple[bool, list[tuple[int, int, float]]]:
    """Validate DR coupling matrix as inline OR even-order facing-folded CQ/Folded.

    Raises a descriptive ``ValueError`` listing the exact unsupported coupling edges or missing
    backbone couplings so finite transmission zeros are never silently discarded.
    """
    n = cm_obj.order
    mat = cm_obj.matrix
    missing_ports: list[str] = []
    if abs(float(mat[0, 1])) <= 1e-6:
        missing_ports.append("(S, 1)")
    if abs(float(mat[n, n + 1])) <= 1e-6:
        missing_ports.append(f"({n}, L)")
    if missing_ports:
        raise ValueError(
            f"TE01δ dielectric resonator synthesis requires non-zero end-port couplings; missing {missing_ports}."
        )

    bad_port_edges: list[str] = []
    if abs(float(mat[0, n + 1])) > 1e-5:
        bad_port_edges.append(f"(S, L)[M={float(mat[0, n + 1]):+.4f}]")
    for k in range(2, n + 1):
        if abs(float(mat[0, k])) > 1e-5:
            bad_port_edges.append(f"(S, {k})[M={float(mat[0, k]):+.4f}]")
    for k in range(1, n):
        if abs(float(mat[k, n + 1])) > 1e-5:
            bad_port_edges.append(f"({k}, L)[M={float(mat[k, n + 1]):+.4f}]")
    if bad_port_edges:
        raise ValueError(
            "TE01δ dielectric resonator cavity synthesis does not support transversal / multi-port / direct "
            f"Source-Load couplings; unsupported port edge(s): {', '.join(bad_port_edges)}."
        )

    missing_seq = [f"({k}, {k + 1})" for k in range(1, n) if abs(float(mat[k, k + 1])) <= 1e-6]
    cross: list[tuple[int, int, float]] = []
    for i in range(1, n + 1):
        for j in range(i + 2, n + 1):
            val = float(mat[i, j])
            if abs(val) > 1e-5:
                cross.append((i - 1, j - 1, val))

    if not cross and not missing_seq:
        return False, []

    if n < 4 or (n % 2 != 0):
        unsupported_cross = [(ci + 1, cj + 1, val) for ci, cj, val in cross]
        reason = (
            f"odd-order / N={n} TE01δ dielectric resonator layout only supports all-pole inline chains "
            "(cannot fold asymmetric/CT triplets without dropping finite transmission zeros)"
        )
    else:
        unsupported_cross = [(ci + 1, cj + 1, val) for ci, cj, val in cross if cj != n - 1 - ci]
        reason = (
            f"even-order N={n} U-folded TE01δ dielectric resonator layout only supports symmetric facing "
            f"cross-couplings M[i, {n + 1}-i]"
        )

    if unsupported_cross or missing_seq:
        details: list[str] = []
        if unsupported_cross:
            edge_str = ", ".join(f"({i}, {j})[M_{i},{j}={val:+.4f}]" for i, j, val in unsupported_cross)
            details.append(f"unsupported cross-coupling edge(s): [{edge_str}]")
        if missing_seq:
            details.append(f"missing sequential main-chain edge(s): [{', '.join(missing_seq)}]")
        raise ValueError(
            f"TE01δ dielectric resonator synthesis rejected unsupported topology ({reason}); "
            + "; ".join(details)
            + ". Refusing to silently fall back to all-pole inline and discard finite transmission zeros."
        )

    return True, cross


def _extract_dr_facing_folded_cross(cm_obj: CouplingMatrix) -> tuple[bool, list[tuple[int, int, float]]] | None:
    """Compatibility wrapper returning ``(is_folded, cross_list)`` or ``None`` if not DR-foldable."""
    try:
        return _validate_dr_facing_folded_cross(cm_obj)
    except ValueError:
        return None


def synthesize_dr_filter(
    cm: CouplingMatrix | np.ndarray,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    ceramic_preset: str = "zst_36",
    er: float | None = None,
    aspect_ratio_h_over_d: float = 0.42,
    shield_ratio: float = 1.65,
) -> dict[str, Any]:
    """Synthesize a TE01δ dielectric resonator puck-in-cavity bandpass filter (inline or U-folded CQ)."""
    cm_obj = cm if isinstance(cm, CouplingMatrix) else CouplingMatrix.from_array(np.asarray(cm, dtype=np.float64), "custom")
    n = cm_obj.order
    if n < 2:
        raise ValueError(f"Dielectric resonator filter requires order >= 2, got {n}.")
    if is_inline_topology(cm_obj):
        is_folded_dr, raw_cross_dr = False, []
    else:
        is_folded_dr, raw_cross_dr = _validate_dr_facing_folded_cross(cm_obj)

    f0 = float(center_freq_mhz)
    bw = float(bandwidth_mhz)
    if f0 <= 100.0 or bw <= 0.0 or bw >= 0.35 * f0:
        raise ValueError(f"Invalid frequency/bandwidth for DR filter: f0={f0} MHz, BW={bw} MHz.")

    preset = DR_CERAMIC_CATALOG.get(str(ceramic_preset).lower())
    if preset is None:
        raise ValueError(f"Unknown ceramic_preset '{ceramic_preset}'. Valid: {sorted(DR_CERAMIC_CATALOG.keys())}.")

    eff_er = float(er) if er is not None else preset.er
    if eff_er < 4.0 or eff_er > 150.0:
        raise ValueError(f"Ceramic dielectric constant er ({eff_er}) must be in [4, 150].")
    ar = max(0.30, min(0.65, float(aspect_ratio_h_over_d)))
    sr = max(1.35, min(2.40, float(shield_ratio)))

    # Kajfez-Guillon TE01δ closed-form resonant frequency formula (accurate to ~1.5% across 0.3 <= H/D <= 0.65):
    # f0 (GHz) ≈ (34 / (a_mm * sqrt(er))) * (a / H + 3.45)  where a = D/2
    # Shield proximity raises f0 slightly (~1 + 0.14 * exp(-2.2*(sr - 1)))
    shield_shift = 1.0 + 0.14 * math.exp(-2.2 * (sr - 1.0))
    f0_ghz = f0 / 1000.0
    # With H = ar * D = 2 * ar * a -> a / H = 1 / (2 * ar)
    a_puck_mm = (34.0 * shield_shift / (f0_ghz * math.sqrt(eff_er))) * (1.0 / (2.0 * ar) + 3.45)
    d_puck_mm = 2.0 * a_puck_mm
    h_puck_mm = ar * d_puck_mm

    # Metallic enclosure cavity & low-er quartz support pedestal (er_support ≈ 3.8)
    cav_w_mm = sr * d_puck_mm
    support_h_mm = 0.55 * h_puck_mm
    support_d_mm = 0.55 * d_puck_mm
    air_top_mm = 0.65 * h_puck_mm
    cav_h_mm = support_h_mm + h_puck_mm + air_top_mm

    # Unloaded Q: 1/Qu = 1/Qd + 1/Qc_shield (shield loss decays exponentially with shield ratio sr)
    q_diel = preset.qf_ghz / max(0.1, f0_ghz)
    ceramic_tan_d = round(float(1.0 / max(q_diel, 1.0)), 7)
    q_shield = 8000.0 * math.exp(1.8 * (sr - 1.3)) / math.sqrt(max(0.2, f0_ghz))
    qu_est = round(float(1.0 / (1.0 / q_diel + 1.0 / q_shield)), 1)
    fbw = bw / f0
    est_il_db = round(float(4.343 * n / max(0.5, qu_est * fbw)), 3)

    # First spurious mode (HEM11δ / TM01δ) occurs around ~1.30..1.42 * f0 for H/D ≈ 0.42
    spurious_ratio = 1.38 - 0.35 * abs(ar - 0.42)
    f_spurious_ghz = round(f0_ghz * spurious_ratio, 3)

    # Convert inter-resonator couplings k_{i,i+1} = FBW * |M_{i,i+1}| to iris aperture widths
    mat = cm_obj.matrix
    iris_widths_mm: list[float] = []
    for i in range(1, n):
        k_ij = max(1e-4, abs(float(mat[i, i + 1])) * fbw)
        # Magnetic TE01δ dipole coupling through rectangular iris scales ~ (w / cav_w)^3
        w_ratio = min(0.82, max(0.18, 0.92 * (k_ij / 0.04) ** (1.0 / 3.0)))
        iris_widths_mm.append(round(w_ratio * cav_w_mm, 3))

    warnings: list[str] = []
    if f0_ghz > preset.max_freq_ghz:
        warnings.append(
            f"中心频率 {f0_ghz:.2f} GHz 超出 {preset.id} 推荐上限 ({preset.max_freq_ghz:.1f} GHz)，建议选用更高 Q·f 陶瓷 (如 BMT / Al2O3)。"
        )
    ceramic_name = preset.name if er is None else f"{preset.name} [自定义 εr={eff_er:.2f}]"

    cross_iris_dr: list[list[float | int]] = []
    neg_cross_dr: list[list[int]] = []
    if is_folded_dr and raw_cross_dr:
        for ci, cj, m_val in raw_cross_dr:
            k_c = max(1e-4, abs(m_val) * fbw)
            w_r_c = min(0.78, max(0.16, 0.90 * (k_c / 0.04) ** (1.0 / 3.0)))
            cross_iris_dr.append([int(ci), int(cj), round(w_r_c * cav_w_mm, 3)])
            if m_val < 0.0:
                neg_cross_dr.append([int(ci), int(cj)])

    return {
        "ceramic_preset": preset.id,
        "ceramic_name": ceramic_name,
        "layout": "u_folded" if is_folded_dr else "inline",
        "er": eff_er,
        "ceramic_tan_d": ceramic_tan_d,
        "tau_f_ppm_per_c": preset.tau_f_ppm_per_c,
        "order": n,
        "center_freq_mhz": f0,
        "bandwidth_mhz": bw,
        "puck_diameter_mm": round(d_puck_mm, 3),
        "puck_height_mm": round(h_puck_mm, 3),
        "support_diameter_mm": round(support_d_mm, 3),
        "support_height_mm": round(support_h_mm, 3),
        "cavity_width_mm": round(cav_w_mm, 3),
        "cavity_height_mm": round(cav_h_mm, 3),
        "iris_widths_mm": iris_widths_mm,
        "cross_iris": cross_iris_dr,
        "negative_cross_pairs": neg_cross_dr,
        "estimated_unloaded_q": qu_est,
        "estimated_il_db": est_il_db,
        "first_spurious_mode": "HEM11δ / TM01δ",
        "first_spurious_ghz": f_spurious_ghz,
        "warnings": warnings,
    }


def simulate_bandstop_s_params(
    *,
    order: int,
    center_freq_mhz: float,
    stopband_bw_mhz: float,
    passband_rl_db: float = 20.0,
    unloaded_q: float = 1500.0,
    num_points: int = 401,
    cm: CouplingMatrix | None = None,
) -> dict[str, Any]:
    """Simulate exact N-pole Chebyshev bandstop complex S-parameters via Omega_BS = -1 / (Omega_BP - j*sigma)."""
    n = int(order)
    if n < 2 or n > 16:
        raise ValueError(f"Bandstop order must be in [2, 16], got {n}.")
    f0 = float(center_freq_mhz)
    bw = float(stopband_bw_mhz)
    if f0 <= 1.0 or bw <= 0.0 or bw >= 0.6 * f0:
        raise ValueError(f"Invalid bandstop f0={f0} MHz, stopband_bw={bw} MHz.")
    qu = float(unloaded_q)
    if qu < 20.0:
        raise ValueError(f"unloaded_q ({qu}) must be >= 20.")

    if cm is None:
        synth_res = synthesize_coupling_matrix(
            order=n,
            return_loss_db=float(passband_rl_db),
            transmission_zeros=[],
            topology="inline",
        )
        cm = synth_res.matrix

    span = min(4.0 * bw, 0.85 * f0)
    f_arr = np.linspace(f0 - span, f0 + span, max(101, int(num_points)), dtype=np.float64)
    omega_bp = bandpass_to_lowpass_omega(f_arr, f0, bw)
    fbw_stop = bw / f0
    sigma_bs = 1.0 / max(1e-9, qu * fbw_stop)

    m_mat = cm.matrix
    n_tot = n + 2
    r_ports = np.zeros(n_tot, dtype=np.complex128)
    r_ports[0] = 1.0
    r_ports[-1] = 1.0
    base = m_mat.astype(np.complex128) - 1j * np.diag(r_ports)

    omega_bs_c = -1.0 / (omega_bp - 1j * sigma_bs)
    a_batch = np.broadcast_to(base, (f_arr.size, n_tot, n_tot)).copy()
    diag_idx = np.arange(1, n + 1)
    a_batch[:, diag_idx, diag_idx] += omega_bs_c[:, None]

    rhs = np.zeros((f_arr.size, n_tot, 2), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    rhs[:, n_tot - 1, 1] = 1.0
    sol = np.linalg.solve(a_batch, rhs)

    s11 = 1.0 + 2j * sol[:, 0, 0]
    s21 = -2j * sol[:, n_tot - 1, 0]
    s22 = 1.0 + 2j * sol[:, n_tot - 1, 1]
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-12))
    ph = np.unwrap(np.angle(s21))
    dph_dw = np.gradient(ph, 2.0 * math.pi * f_arr * 1e6)
    gd_ns = np.clip(-dph_dw * 1e9, 0.0, 1e4)

    return {
        "cm": cm,
        "freq_mhz": f_arr,
        "omega_bp": omega_bp,
        "s11": s11,
        "s21": s21,
        "s22": s22,
        "s11_db": s11_db,
        "s21_db": s21_db,
        "group_delay_ns": gd_ns,
    }


def compute_microstrip_bandstop_stub_diagnostics(
    *,
    center_freq_mhz: float,
    stopband_bw_mhz: float,
    prototype_g_values: list[float] | tuple[float, ...],
    z0_ohm: float = 50.0,
    max_stub_z_ohm: float = 125.0,
) -> dict[str, Any]:
    """Diagnose microstrip quarter-wave open-stub high-impedance saturation (Z_s > 125 Ohm)."""
    f0 = max(1.0, float(center_freq_mhz))
    bw = max(1e-6, float(stopband_bw_mhz))
    fbw = bw / f0
    z0 = max(10.0, float(z0_ohm))
    z_max = max(50.0, float(max_stub_z_ohm))
    g_clean = [max(1e-6, float(g)) for g in prototype_g_values] or [1.0]

    target_zs = [(4.0 * z0) / (math.pi * fbw * gk) for gk in g_clean]
    clamped_zs = [max(22.0, min(z_max, zt)) for zt in target_zs]
    sat_indices = [idx + 1 for idx, zt in enumerate(target_zs) if zt > z_max + 1e-9]
    is_saturated = len(sat_indices) > 0
    min_g = min(g_clean)
    max_g = max(g_clean)
    # Minimum stopband BW where ALL direct-connected open shunt stubs satisfy Z_s <= z_max
    min_direct_bw_mhz = round(f0 * (4.0 * z0) / (math.pi * z_max * min_g), 2)
    # Threshold below which EVERY direct-connected open shunt stub saturates at z_max
    all_sat_bw_mhz = round(f0 * (4.0 * z0) / (math.pi * z_max * max_g), 2)

    warnings: list[str] = []
    if is_saturated:
        warnings.append(
            f"微带直接并联 λg/4 开路枝节目标特征阻抗最高达 {max(target_zs):.1f} Ω（饱和枝节序号 {sat_indices}），"
            f"超出常规 PCB 蚀刻上限 {z_max:.1f} Ω（直接并联无饱和物理最小阻带带宽 ≥ {min_direct_bw_mhz:.2f} MHz, "
            f"FBW ≥ {100.0 * min_direct_bw_mhz / f0:.2f}%）；3D 版图已自动切换为间隙电容耦合等效枝节谐振器以保持窄带带宽可区分。"
        )
    return {
        "z0_ohm": round(z0, 3),
        "max_stub_impedance_ohm": round(z_max, 2),
        "target_stub_impedances_ohm": [round(zt, 2) for zt in target_zs],
        "clamped_stub_impedances_ohm": [round(zc, 2) for zc in clamped_zs],
        "microstrip_stub_saturated": is_saturated,
        "impedance_saturated": is_saturated,
        "saturated_stub_indices": sat_indices,
        "min_realizable_direct_stub_bw_mhz": min_direct_bw_mhz,
        "all_stubs_saturated_below_bw_mhz": all_sat_bw_mhz,
        "warnings": warnings,
    }


def synthesize_bandstop_notch_filter(
    *,
    order: int,
    center_freq_mhz: float,
    stopband_bw_mhz: float,
    passband_rl_db: float = 20.0,
    unloaded_q: float = 1500.0,
    num_points: int = 401,
    z0_ohm: float = 50.0,
    max_stub_z_ohm: float = 125.0,
) -> dict[str, Any]:
    """Synthesize an N-pole Chebyshev bandstop (notch) filter via exact lowpass-to-bandstop mapping.

    Uses the exact dual transformation:
      * Synthesizes an N-pole Chebyshev bandpass prototype coupling matrix ``M_lp``.
      * Evaluates it on the inverted normalized frequency axis ``Omega_BS = -1 / Omega_BP``
        where ``Omega_BP = (f0 / BW_stop) * (f/f0 - f0/f)``.
      * Under this exact transformation, passband and stopband swap roles:
          - |Omega_BP| <= 1 (inside notch band) -> |Omega_BS| >= 1 (deep rejection notch!)
          - |Omega_BP| > 1  (outside notch)     -> |Omega_BS| < 1  (equiripple passband RL!)
    """
    n = int(order)
    f0 = float(center_freq_mhz)
    bw = float(stopband_bw_mhz)
    qu = float(unloaded_q)
    sim = simulate_bandstop_s_params(
        order=n,
        center_freq_mhz=f0,
        stopband_bw_mhz=bw,
        passband_rl_db=passband_rl_db,
        unloaded_q=qu,
        num_points=num_points,
    )
    cm = sim["cm"]
    m_mat = cm.matrix
    f_arr = sim["freq_mhz"]
    omega_bp = sim["omega_bp"]
    s11_db = sim["s11_db"]
    s21_db = sim["s21_db"]

    # Extract notch metrics
    notch_depth_db = float(-np.min(s21_db))
    # 3 dB rejection bandwidth (where S21 <= -3 dB)
    rej_3db_idx = np.where(s21_db <= -3.0)[0]
    bw_3db_mhz = float(f_arr[rej_3db_idx[-1]] - f_arr[rej_3db_idx[0]]) if rej_3db_idx.size >= 2 else 0.0
    # Passband outer region (|Omega_BP| >= 2.0) worst IL and worst RL
    outer_mask = np.abs(omega_bp) >= 2.0
    passband_il_db = float(-np.min(s21_db[outer_mask])) if np.any(outer_mask) else 0.0
    passband_rl_meas_db = float(-np.max(s11_db[outer_mask])) if np.any(outer_mask) else float(passband_rl_db)

    # Extract classic quarter-wave bandstop stub/cavity slope parameters from prototype matrix
    # (g_k derived from adjacent M couplings for physical shunt-stub or cavity-coupled bandstop)
    m_s1 = abs(float(m_mat[0, 1]))
    g_approx: list[float] = [round(1.0 / max(1e-6, m_s1 * m_s1), 4)]
    for i in range(1, n):
        m_ij = abs(float(m_mat[i, i + 1]))
        g_next = 1.0 / max(1e-6, g_approx[-1] * m_ij * m_ij)
        g_approx.append(round(g_next, 4))

    # Physical quarter-wave air-cavity / TEM resonator length at f0
    qw_len_mm = round(0.25 * C0_MM_MHZ / f0, 3)
    stub_diag = compute_microstrip_bandstop_stub_diagnostics(
        center_freq_mhz=f0,
        stopband_bw_mhz=bw,
        prototype_g_values=g_approx,
        z0_ohm=z0_ohm,
        max_stub_z_ohm=max_stub_z_ohm,
    )

    return {
        "order": n,
        "center_freq_mhz": f0,
        "stopband_bw_mhz": bw,
        "target_passband_rl_db": float(passband_rl_db),
        "unloaded_q": qu,
        "notch_depth_db": round(notch_depth_db, 2),
        "bw_3db_mhz": round(bw_3db_mhz, 2),
        "outer_passband_il_db": round(passband_il_db, 3),
        "outer_passband_rl_db": round(passband_rl_meas_db, 2),
        "quarter_wave_length_mm": qw_len_mm,
        "prototype_g_values": g_approx,
        **stub_diag,
        "coupling_matrix": np.round(m_mat, 6).tolist(),
        "freq_mhz": [round(float(f), 3) for f in f_arr],
        "s11_db": [round(float(v), 3) for v in s11_db],
        "s21_db": [round(float(v), 3) for v in s21_db],
    }
