"""Stage ⑤ PCB & SIW Reliability Engine: TCDk Thermal Drift, Etch/Δεr/Drill Yield & Breakdown Power (P1-2).

Pure-math, strictly decoupled from coaxial CNC reliability in ``analysis.py``:
  1. ``analyze_pcb_thermal_drift``: Combines substrate TCDk (tau_er) + in-plane CTE across
     temperature range, quantifies the blind-spot error of metal-CTE-only models, and ranks
     lower-drift commercial laminate alternatives (e.g., RO3003 vs. RO5880 at Ka-band).
  2. ``analyze_pcb_process_yield``: Monte Carlo screwless first-pass yield under copper side-etch
     (±um), substrate Δεr, dielectric thickness (±%), and via drill registration (±um), with
     physically separated (ΔM)^2 variance-attribution breakdown across resonators, inter-resonator,
     I/O external, and cross couplings.
  3. ``analyze_pcb_power_handling``: Evaluates microstrip coupling-gap air/surface flashover
     (altitude-derated with Paschen minimum floor), substrate dielectric puncture, SIW TE101
     modal-impedance peak E-field, and substrate/conductor-Q-derived steady-state thermal rise.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.core.matrix import CouplingMatrix
from app.core.response import lowpass_to_bandpass_freq_mhz, simulate_coupling_matrix
from app.core.substrate_catalog import SUBSTRATE_CATALOG, resolve_substrate

ETA0 = 376.730313668
C0_MM_MHZ = 299792.458


def _microstrip_er_filling_sensitivity(er: float, w_over_h: float) -> float:
    """Dimensionless filling factor q_eff = (er / er_eff) * d(er_eff)/d(er) in (0.5, 1.0)."""
    f_geo = 1.0 / math.sqrt(1.0 + 12.0 / max(w_over_h, 0.05))
    q_fill = 0.5 * (1.0 + f_geo)
    er_eff = 1.0 + q_fill * (er - 1.0)
    return float((er / max(er_eff, 1.0)) * q_fill)


def estimate_pcb_unloaded_q(
    *,
    filter_kind: str,
    center_freq_mhz: float,
    er: float,
    tan_d: float,
    height_mm: float,
    copper_thickness_mm: float = 0.0175,
    roughness_rq_um: float = 0.4,
    sigma_s_per_m: float = 5.8e7,
) -> float:
    """Estimate realistic planar/SIW unloaded Q combining dielectric (1/tan_d) and conductor loss."""
    f_hz = max(1e6, float(center_freq_mhz) * 1e6)
    h_m = max(5e-5, float(height_mm) * 1e-3)
    # Conductor bulk conductivity (e.g. Cu 5.8e7, Au 4.1e7, Ag 6.17e7 S/m) + Hammerstad roughness factor
    sigma = max(1e5, float(sigma_s_per_m))
    mu0 = 4.0 * math.pi * 1e-7
    delta_s = math.sqrt(1.0 / (math.pi * f_hz * mu0 * sigma))
    rq_m = max(0.0, float(roughness_rq_um) * 1e-6)
    k_rough = 1.0 + (2.0 / math.pi) * math.atan(1.4 * ((rq_m / max(delta_s, 1e-9)) ** 2))
    rs = (1.0 / (sigma * delta_s)) * k_rough

    q_d = 1.0 / max(1e-5, float(tan_d))
    is_siw = filter_kind == "siw_cavity"
    if is_siw:
        # SIW TE101 conductor Q_c ≈ (pi * eta_d / (2 * Rs)) * (h / (lambda_d / sqrt(2) + 2*h))
        lambda_d_m = (C0_MM_MHZ * 1e-3) / (max(100.0, float(center_freq_mhz)) * math.sqrt(max(1.0, er)))
        a_eff_m = lambda_d_m / math.sqrt(2.0)
        eta_d = ETA0 / math.sqrt(max(1.0, er))
        q_c = (math.pi * eta_d / max(1e-6, 4.0 * rs)) * (h_m / (0.5 * a_eff_m + h_m)) * 1.6
    else:
        # Microstrip conductor Q_c using exact 50-Ohm Hammerstad width W, guided wavelength lambda_g,
        # and Pucel/Wheeler finite-width current-crowding factor.
        from app.core.dimension import microstrip_synthesize_width

        ms = microstrip_synthesize_width(
            50.0,
            max(0.05, float(height_mm)),
            max(1.0, float(er)),
            max(100.0, float(center_freq_mhz)),
            thickness_mm=max(0.0, float(copper_thickness_mm)),
        )
        w_m = max(1e-5, ms.width_mm * 1e-3)
        w_over_h = w_m / h_m
        lambda_g_m = max(1e-6, ms.lambda_g_mm * 1e-3)
        crowding = 1.0 / (1.0 + 0.35 / max(0.25, w_over_h))
        q_c = ((math.pi * 50.0 * w_m) / max(1e-9, rs * lambda_g_m)) * crowding
    q_c = max(40.0, min(8000.0, q_c))
    q_tot = 1.0 / (1.0 / q_d + 1.0 / q_c)
    return round(float(max(30.0, min(5000.0, q_tot))), 1)


def analyze_pcb_thermal_drift(
    *,
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    substrate_preset: str = "rogers_5880",
    er: float | None = None,
    tcdk_ppm_per_c: float | None = None,
    cte_xy_ppm_per_c: float | None = None,
    temp_min_c: float = -40.0,
    temp_max_c: float = 85.0,
    temp_ref_c: float = 25.0,
    strip_w_over_h: float = 2.0,
) -> dict[str, Any]:
    """Compute exact PCB / SIW thermal frequency drift including substrate TCDk (tau_er)."""
    if float(temp_max_c) <= float(temp_min_c):
        raise ValueError(f"temp_max_c ({temp_max_c}) must be strictly greater than temp_min_c ({temp_min_c}).")
    sub = resolve_substrate(substrate_preset, er=er)
    eff_er = float(sub["er"])
    eff_tcdk = float(tcdk_ppm_per_c) if tcdk_ppm_per_c is not None else float(sub["tcdk_ppm_per_c"])
    eff_cte = float(cte_xy_ppm_per_c) if cte_xy_ppm_per_c is not None else float(sub["cte_xy_ppm_per_c"])
    is_siw = filter_kind == "siw_cavity"

    q_er = 1.0 if is_siw else _microstrip_er_filling_sensitivity(eff_er, strip_w_over_h)

    coeff_tcdk_ppm = -0.5 * q_er * eff_tcdk
    coeff_cte_ppm = -eff_cte
    total_ppm_per_c = coeff_tcdk_ppm + coeff_cte_ppm

    dt_cold = float(temp_min_c) - float(temp_ref_c)
    dt_hot = float(temp_max_c) - float(temp_ref_c)
    df_cold_mhz = center_freq_mhz * total_ppm_per_c * 1e-6 * dt_cold
    df_hot_mhz = center_freq_mhz * total_ppm_per_c * 1e-6 * dt_hot
    total_span_mhz = abs(df_hot_mhz - df_cold_mhz)
    cte_only_span_mhz = abs(center_freq_mhz * coeff_cte_ppm * 1e-6 * (temp_max_c - temp_min_c))
    drift_pct_of_bw = (total_span_mhz / max(1e-6, bandwidth_mhz)) * 100.0

    f0_ghz = center_freq_mhz / 1000.0
    alternatives: list[dict[str, Any]] = []
    for preset in SUBSTRATE_CATALOG.values():
        if preset.max_recommended_ghz < f0_ghz:
            continue
        q_alt = 1.0 if is_siw else _microstrip_er_filling_sensitivity(preset.er, strip_w_over_h)
        ppm_alt = -0.5 * q_alt * preset.tcdk_ppm_per_c - preset.cte_xy_ppm_per_c
        span_alt = abs(center_freq_mhz * ppm_alt * 1e-6 * (temp_max_c - temp_min_c))
        alternatives.append(
            {
                "preset_id": preset.id,
                "name": preset.name,
                "er": preset.er,
                "tan_d": preset.tan_d,
                "tcdk_ppm_per_c": preset.tcdk_ppm_per_c,
                "total_ppm_per_c": round(ppm_alt, 2),
                "total_drift_mhz": round(span_alt, 3),
                "drift_pct_of_bw": round((span_alt / max(1e-6, bandwidth_mhz)) * 100.0, 2),
            }
        )
    alternatives.sort(key=lambda x: x["total_drift_mhz"])

    return {
        "substrate_preset": sub["preset_id"],
        "substrate_name": sub["name"],
        "er": eff_er,
        "q_er_filling_factor": round(q_er, 4),
        "tcdk_ppm_per_c": round(eff_tcdk, 2),
        "cte_xy_ppm_per_c": round(eff_cte, 2),
        "coeff_tcdk_freq_ppm_per_c": round(coeff_tcdk_ppm, 2),
        "coeff_cte_freq_ppm_per_c": round(coeff_cte_ppm, 2),
        "total_freq_coeff_ppm_per_c": round(total_ppm_per_c, 2),
        "temp_range_c": [temp_min_c, temp_max_c],
        "temp_ref_c": temp_ref_c,
        "df_cold_mhz": round(df_cold_mhz, 3),
        "df_hot_mhz": round(df_hot_mhz, 3),
        "total_drift_span_mhz": round(total_span_mhz, 3),
        "cte_only_span_mhz": round(cte_only_span_mhz, 3),
        "drift_pct_of_bw": round(drift_pct_of_bw, 2),
        "status": "PASS" if drift_pct_of_bw <= 15.0 else ("WARN" if drift_pct_of_bw <= 30.0 else "FAIL"),
        "alternatives": alternatives[:5],
    }


def analyze_pcb_process_yield(
    *,
    matrix: np.ndarray | None = None,
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    order: int | None = None,
    return_loss_db: float = 20.0,
    z0_ohm: float = 50.0,
    lpf_z_high_ohm: float = 105.0,
    lpf_z_low_ohm: float = 22.0,
    radial_angle_deg: float = 60.0,
    radial_butterfly: bool = True,
    spiral_shape: str = "t_stub",
    substrate_preset: str = "rogers_5880",
    er: float | None = None,
    tan_d: float | None = None,
    height_mm: float | None = None,
    copper_thickness_mm: float | None = None,
    roughness_rq_um: float = 0.4,
    etch_tol_um: float = 15.0,
    er_tol: float | None = None,
    h_tol_pct: float = 5.0,
    drill_tol_um: float = 25.0,
    min_gap_mm: float | None = None,
    target_rl_db: float = 16.0,
    unloaded_q: float | None = None,
    num_samples: int = 250,
    seed: int = 42,
    rejection_goals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Monte Carlo screwless PCB / SIW manufacturing yield under etch, Δεr, thickness, and drill tolerances."""
    sub = resolve_substrate(
        substrate_preset,
        er=er,
        tan_d=tan_d,
        height_mm=height_mm,
        copper_thickness_mm=copper_thickness_mm,
    )
    eff_er = float(sub["er"])
    eff_tan_d = float(sub["tan_d"])
    eff_er_tol = float(er_tol) if er_tol is not None else float(sub["er_tol"])
    eff_h = float(sub["height_mm"])
    eff_cu = float(sub.get("copper_thickness_mm", 0.0175))
    is_siw = filter_kind == "siw_cavity"
    is_lpf = filter_kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc")

    eff_qu = (
        float(unloaded_q)
        if unloaded_q is not None
        else estimate_pcb_unloaded_q(
            filter_kind=filter_kind,
            center_freq_mhz=center_freq_mhz,
            er=eff_er,
            tan_d=eff_tan_d,
            height_mm=eff_h,
            copper_thickness_mm=eff_cu,
            roughness_rq_um=roughness_rq_um,
            sigma_s_per_m=float(sub["sigma_s_per_m"]),
        )
    )

    sig_etch_mm = max(0.0, float(etch_tol_um)) * 1e-3 / 3.0
    sig_er = max(0.0, eff_er_tol) / 3.0
    sig_h_rel = max(0.0, float(h_tol_pct)) * 1e-2 / 3.0
    sig_drill_mm = max(0.0, float(drill_tol_um)) * 1e-3 / 3.0
    rng = np.random.default_rng(seed)
    n_s = max(30, min(2000, int(num_samples)))

    # Matrix-less physical ABCD Monte Carlo yield for all 3 planar LPF topologies
    if is_lpf:
        from app.core.dimension import microstrip_analyze
        from app.core.dimension_planar import (
            dimension_radial_stub_lpf,
            dimension_spiral_lc_lpf,
            dimension_stepped_impedance_lpf,
            planar_loop_inductance_nh,
            radial_stub_susceptance_siemens,
        )

        eff_n = int(order) if order is not None else (
            max(2, int(np.asarray(matrix).shape[0]) - 2) if matrix is not None else 5
        )
        fc = max(10.0, float(center_freq_mhz))
        eval_freqs = np.linspace(max(1.0, 0.05 * fc), 0.96 * fc, 25, dtype=np.float64)
        omega_eval = 2.0 * math.pi * eval_freqs * 1e6
        c0_m = 299792458.0
        design_rl = float(return_loss_db)

        if filter_kind == "microstrip_radial_stub":
            nom_rad = dimension_radial_stub_lpf(
                order=eff_n,
                cutoff_freq_mhz=fc,
                return_loss_db=design_rl,
                z0_ohm=z0_ohm,
                z_high_ohm=lpf_z_high_ohm,
                angle_deg=radial_angle_deg,
                butterfly=radial_butterfly,
                er=eff_er,
                height_mm=eff_h,
                thickness_mm=eff_cu,
                num_points=31,
                rejection_goals=rejection_goals,
            )
            nom_stages: list[dict[str, Any]] = [dict(st) for st in nom_rad.stages]
            eff_gap = max(0.10, float(min_gap_mm) if min_gap_mm is not None else min(float(st["width_mm"]) for st in nom_stages))
        elif filter_kind == "microstrip_spiral_lc":
            sp_shape = (
                "square"
                if spiral_shape == "square"
                else ("octagonal" if spiral_shape == "octagonal" else "t_stub")
            )
            nom_sp = dimension_spiral_lc_lpf(
                order=eff_n,
                cutoff_freq_mhz=fc,
                return_loss_db=design_rl,
                z0_ohm=z0_ohm,
                z_high_ohm=lpf_z_high_ohm,
                z_low_ohm=lpf_z_low_ohm,
                shape=sp_shape,
                er=eff_er,
                height_mm=eff_h,
                thickness_mm=eff_cu,
                num_points=31,
                rejection_goals=rejection_goals,
            )
            nom_stages = [dict(st) for st in nom_sp.stages]
            in_gaps = [float(st["d_in_mm"]) for st in nom_stages if st.get("role") == "loop_inductor"]
            eff_gap = max(
                0.08,
                float(min_gap_mm)
                if min_gap_mm is not None
                else (min(in_gaps) if in_gaps else min(float(st.get("w_neck_mm", st["width_mm"])) for st in nom_stages)),
            )
        else:
            nom_st = dimension_stepped_impedance_lpf(
                order=eff_n,
                cutoff_freq_mhz=fc,
                return_loss_db=design_rl,
                z0_ohm=z0_ohm,
                z_high_ohm=lpf_z_high_ohm,
                z_low_ohm=lpf_z_low_ohm,
                er=eff_er,
                height_mm=eff_h,
                thickness_mm=eff_cu,
                num_points=31,
                rejection_goals=rejection_goals,
            )
            nom_stages = [
                {
                    "role": s.role,
                    "width_mm": s.width_mm,
                    "length_mm": s.length_mm,
                    "z_ohm": s.z_ohm,
                    "er_eff": s.er_eff,
                }
                for s in nom_st.sections
            ]
            eff_gap = max(0.10, float(min_gap_mm) if min_gap_mm is not None else min(float(st["width_mm"]) for st in nom_stages))

        rl_samples = np.empty(n_s, dtype=np.float64)
        il_samples = np.empty(n_s, dtype=np.float64)
        var_contrib = {"er_tol": 0.0, "etch_tol": 0.0, "thickness_tol": 0.0, "drill_tol": 0.0}
        inv_2qu = 1.0 / max(40.0, 2.0 * eff_qu)

        for s_idx in range(n_s):
            d_er = float(rng.normal(0.0, sig_er))
            d_h_rel = float(rng.normal(0.0, sig_h_rel))
            d_etch_g = float(rng.normal(0.0, 0.75 * sig_etch_mm))
            d_etch_loc = rng.normal(0.0, 0.65 * sig_etch_mm, size=len(nom_stages))

            er_s = max(1.05, eff_er + d_er)
            h_s = max(0.05, eff_h * (1.0 + d_h_rel))

            # Track normalized electrical sensitivity contributions per physical cause
            rel_er = 0.5 * (d_er / max(1.0, eff_er))
            rel_h = 0.45 * d_h_rel
            rel_etch = (2.0 * d_etch_g) / max(0.15, eff_gap)
            var_contrib["er_tol"] += rel_er * rel_er
            var_contrib["thickness_tol"] += rel_h * rel_h
            var_contrib["etch_tol"] += rel_etch * rel_etch

            a_t = np.ones(eval_freqs.size, dtype=np.complex128)
            b_t = np.zeros(eval_freqs.size, dtype=np.complex128)
            c_t = np.zeros(eval_freqs.size, dtype=np.complex128)
            d_t = np.ones(eval_freqs.size, dtype=np.complex128)

            for k_s, st in enumerate(nom_stages):
                de = d_etch_g + float(d_etch_loc[k_s])
                role = str(st.get("role", "inductor"))
                w_p = max(0.04, float(st["width_mm"]) - 2.0 * de)
                l_p = max(0.10, float(st["length_mm"]) - 2.0 * de)

                if role == "radial_capacitor":
                    hub_p = microstrip_analyze(w_p, h_s, er_s, fc, eff_cu)
                    half_m = 0.5 * w_p * 1e-3
                    bl_h = (omega_eval * math.sqrt(hub_p.er_eff) / c0_m) * half_m
                    gl_h = bl_h * inv_2qu + 1j * bl_h
                    ch_h, sh_h = np.cosh(gl_h), np.sinh(gl_h)
                    bh_h, yh_h = hub_p.z0_ohm * sh_h, sh_h / hub_p.z0_ohm
                    r_o_p = max(float(st["r_inner_mm"]) + 0.12, float(st["r_outer_mm"]) - de)
                    b_fc, _, _ = radial_stub_susceptance_siemens(
                        r_inner_mm=float(st["r_inner_mm"]),
                        r_outer_mm=r_o_p,
                        angle_deg=float(st.get("angle_deg", radial_angle_deg)),
                        height_mm=h_s,
                        er=er_s,
                        freq_mhz=fc,
                        thickness_mm=eff_cu,
                        butterfly=bool(st.get("butterfly", radial_butterfly)),
                    )
                    # Accurate low-frequency scaling B(f) ~ B(fc) * (f/fc) / (1 - (f/f_tz)^2) * (1 - (fc/f_tz)^2)
                    f_tz_p = max(1.25 * fc, float(st.get("f_tz_mhz", 2.8 * fc)) * math.sqrt(eff_er / er_s))
                    denom_f = np.maximum(0.08, 1.0 - (eval_freqs / f_tz_p) ** 2)
                    denom_fc = max(0.08, 1.0 - (fc / f_tz_p) ** 2)
                    b_vec = b_fc * (eval_freqs / fc) * (denom_fc / denom_f)
                    y_sh = (np.abs(b_vec) * inv_2qu) + 1j * b_vec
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
                elif role == "t_stub_capacitor":
                    wn_p = max(0.04, float(st.get("w_neck_mm", 0.25)) - 2.0 * de)
                    ln_p = max(0.10, float(st.get("l_neck_mm", 1.0)) + de)
                    wp_p = max(wn_p + 0.08, float(st.get("w_patch_mm", w_p)) - 2.0 * de)
                    lp_p = max(0.10, float(st.get("l_patch_mm", l_p)) - 2.0 * de)
                    neck_l = microstrip_analyze(wn_p, h_s, er_s, fc, eff_cu)
                    patch_l = microstrip_analyze(wp_p, h_s, er_s, fc, eff_cu)
                    half_m = 0.5 * wn_p * 1e-3
                    bl_h = (omega_eval * math.sqrt(neck_l.er_eff) / c0_m) * half_m
                    gl_h = bl_h * inv_2qu + 1j * bl_h
                    ch_h, sh_h = np.cosh(gl_h), np.sinh(gl_h)
                    bh_h, yh_h = neck_l.z0_ohm * sh_h, sh_h / neck_l.z0_ohm
                    th_n = (omega_eval * math.sqrt(neck_l.er_eff) / c0_m) * (ln_p * 1e-3)
                    th_p = (omega_eval * math.sqrt(patch_l.er_eff) / c0_m) * ((lp_p + patch_l.delta_l_open_mm) * 1e-3)
                    sn, cn = np.sin(th_n), np.cos(th_n)
                    sp_a, cp_a = np.sin(th_p), np.cos(th_p)
                    num_b = neck_l.z0_ohm * sp_a * cn + patch_l.z0_ohm * cp_a * sn
                    den_b = patch_l.z0_ohm * cp_a * cn - neck_l.z0_ohm * sp_a * sn
                    den_s = np.where(np.abs(den_b) < 1e-6, np.where(den_b >= 0.0, 1e-6, -1e-6), den_b)
                    b_vec = num_b / (neck_l.z0_ohm * den_s)
                    y_sh = (np.abs(b_vec) * inv_2qu) + 1j * b_vec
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
                elif role == "loop_inductor":
                    d_o_p = max(2.3 * w_p, float(st["d_out_mm"]) - 2.0 * de)
                    l_nh_p = planar_loop_inductance_nh(
                        d_out_mm=d_o_p,
                        width_mm=w_p,
                        height_mm=h_s,
                        shape="square" if st.get("shape") == "square" else "octagonal",
                    )
                    f_srf_p = max(1.35 * fc, float(st.get("f_srf_mhz", 3.0 * fc)) * math.sqrt(eff_er / er_s))
                    srf_den = np.maximum(0.08, 1.0 - (eval_freqs / f_srf_p) ** 2)
                    x_ser = (omega_eval * l_nh_p * 1e-9) / srf_den
                    z_ser = (x_ser * inv_2qu) + 1j * x_ser
                    b_t = a_t * z_ser + b_t
                    d_t = c_t * z_ser + d_t
                else:
                    line_p = microstrip_analyze(w_p, h_s, er_s, fc, eff_cu)
                    bl = (omega_eval * math.sqrt(line_p.er_eff) / c0_m) * (l_p * 1e-3)
                    gl = bl * inv_2qu + 1j * bl
                    ch, sh = np.cosh(gl), np.sinh(gl)
                    bs, cs = line_p.z0_ohm * sh, sh / line_p.z0_ohm
                    a_t, b_t, c_t, d_t = (
                        a_t * ch + b_t * cs,
                        a_t * bs + b_t * ch,
                        c_t * ch + d_t * cs,
                        c_t * bs + d_t * ch,
                    )

            den = a_t + b_t / z0_ohm + c_t * z0_ohm + d_t
            s11_p = (a_t + b_t / z0_ohm - c_t * z0_ohm - d_t) / den
            s21_p = 2.0 / den
            rl_samples[s_idx] = float(-20.0 * np.log10(np.max(np.maximum(np.abs(s11_p), 1e-12))))
            il_samples[s_idx] = float(-20.0 * np.log10(np.min(np.maximum(np.abs(s21_p), 1e-12))))

        passed = int(np.sum(rl_samples >= float(target_rl_db)))
        yield_pct = 100.0 * passed / n_s
        tot_v = sum(var_contrib.values()) + 1e-12
        attribution = {k: round(100.0 * v / tot_v, 1) for k, v in var_contrib.items()}
        dominant = max(attribution.items(), key=lambda kv: kv[1])[0]
        advice_map = {
            "er_tol": f"主导良率杀手为板材 Δεr (±{eff_er_tol:.3f})：建议选用紧公差板材（如 RO5880 ±0.02 / 熔融石英）或增加通带设计余量。",
            "etch_tol": f"主导良率杀手为铜箔侧蚀 (±{etch_tol_um:.0f} µm)：建议适当加宽低通高阻电感线或升级激光直接成像 LDI 精蚀刻。",
            "drill_tol": f"主导良率杀手为通孔钻偏 (±{drill_tol_um:.0f} µm)：建议提高 CNC 钻孔对位精度。",
            "thickness_tol": "主导良率杀手为介质厚度公差：建议要求板厂来料分档管控板厚。",
        }
        return {
            "num_samples": n_s,
            "target_rl_db": float(target_rl_db),
            "yield_pct": round(yield_pct, 2),
            "rl_p05_db": round(float(np.percentile(rl_samples, 5)), 2),
            "rl_p50_db": round(float(np.percentile(rl_samples, 50)), 2),
            "rl_p95_db": round(float(np.percentile(rl_samples, 95)), 2),
            "il_p95_db": round(float(np.percentile(il_samples, 95)), 2),
            "variance_attribution_pct": attribution,
            "dominant_killer": dominant,
            "recommendation": advice_map[dominant],
            "inputs": {
                "substrate_preset": sub["preset_id"],
                "er": eff_er,
                "tan_d": eff_tan_d,
                "er_tol": eff_er_tol,
                "height_mm": eff_h,
                "min_gap_mm": round(eff_gap, 3),
                "estimated_unloaded_q": eff_qu,
                "etch_tol_um": float(etch_tol_um),
                "h_tol_pct": float(h_tol_pct),
                "drill_tol_um": float(drill_tol_um),
            },
        }

    if matrix is None:
        raise ValueError(f"Coupling matrix is required for bandpass PCB yield analysis ({filter_kind}).")

    base_mat = np.asarray(matrix, dtype=np.float64)
    cm_base = CouplingMatrix.from_array(base_mat, "custom")
    n = cm_base.order
    fbw = max(0.005, float(bandwidth_mhz) / max(1.0, float(center_freq_mhz)))

    lambda_d_mm = C0_MM_MHZ / (max(100.0, center_freq_mhz) * math.sqrt(eff_er))
    res_dim_mm = max(1.5, (lambda_d_mm / math.sqrt(2.0)) if is_siw else (0.5 * lambda_d_mm))
    # Estimate realistic coupling gap from substrate thickness & FBW when not explicitly given
    eff_gap = max(0.08, float(min_gap_mm) if min_gap_mm is not None else max(0.12, min(0.60, 0.45 * eff_h / math.sqrt(max(0.02, fbw) / 0.08))))
    if is_siw:
        w_over_h_50 = 2.0
    else:
        from app.core.dimension import microstrip_synthesize_width

        w_over_h_50 = microstrip_synthesize_width(
            50.0, eff_h, eff_er, max(100.0, center_freq_mhz), thickness_mm=eff_cu
        ).width_mm / max(0.05, eff_h)

    eval_freqs = lowpass_to_bandpass_freq_mhz(
        np.linspace(-1.0, 1.0, 31),
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
    )

    rl_samples = np.empty(n_s, dtype=np.float64)
    il_samples = np.empty(n_s, dtype=np.float64)

    # Identify all active off-diagonal couplings (I/O, main-line, and cross-couplings)
    active_couplings: list[tuple[int, int, float]] = []
    for i in range(n + 2):
        for j in range(i + 1, n + 2):
            val = float(base_mat[i, j])
            if abs(val) > 1e-4:
                active_couplings.append((i, j, val))
    n_coup = max(1, len(active_couplings))

    # Track per-source squared (ΔM)^2 energy cleanly separated by physical cause
    var_contrib = {"er_tol": 0.0, "etch_tol": 0.0, "thickness_tol": 0.0, "drill_tol": 0.0}

    for s_idx in range(n_s):
        mat = base_mat.copy()
        d_er = float(rng.normal(0.0, sig_er))
        d_h_rel = float(rng.normal(0.0, sig_h_rel))
        d_etch_global = float(rng.normal(0.0, 0.75 * sig_etch_mm))
        d_etch_local = rng.normal(0.0, 0.65 * sig_etch_mm, size=n)
        d_drill_local = rng.normal(0.0, sig_drill_mm, size=n) if is_siw else np.zeros(n)

        q_er = 1.0 if is_siw else _microstrip_er_filling_sensitivity(eff_er, w_over_h_50)
        dm_er = (q_er / fbw) * (d_er / max(1.0, eff_er))
        dm_h = (0.01 if is_siw else 0.08) * d_h_rel / fbw
        var_contrib["er_tol"] += dm_er * dm_er
        var_contrib["thickness_tol"] += dm_h * dm_h

        for i in range(n):
            d_dim_etch = -2.0 * (d_etch_global + float(d_etch_local[i])) if not is_siw else 0.0
            d_dim_drill = float(d_drill_local[i]) if is_siw else 0.0
            dm_etch_i = (2.0 / fbw) * (d_dim_etch / res_dim_mm)
            dm_drill_i = (2.0 / fbw) * (d_dim_drill / res_dim_mm)
            var_contrib["etch_tol"] += (dm_etch_i * dm_etch_i) / n
            var_contrib["drill_tol"] += (dm_drill_i * dm_drill_i) / n
            mat[i + 1, i + 1] += dm_er + dm_h + dm_etch_i + dm_drill_i

        # Perturb ALL active couplings (inter-resonator, I/O, and cross-couplings) in consistent (ΔM_ij)^2 units
        for ci, cj, m_ij in active_couplings:
            is_io = (ci == 0) or (cj == n + 1)
            if is_siw:
                sens = 1.2 if is_io else 2.4
                rel_drill = sens * (float(rng.normal(0.0, sig_drill_mm)) / max(0.5, 0.35 * res_dim_mm))
                rel_h = 0.05 * d_h_rel if is_io else 0.0
                dm_drill_k = m_ij * rel_drill
                dm_h_k = m_ij * rel_h
                var_contrib["drill_tol"] += (dm_drill_k * dm_drill_k) / n_coup
                var_contrib["thickness_tol"] += (dm_h_k * dm_h_k) / n_coup
                rel_k = rel_drill + rel_h
            else:
                dg = 2.0 * (d_etch_global + float(rng.normal(0.0, 0.5 * sig_etch_mm)))
                rel_etch = (-0.6 if is_io else -1.5) * (dg / eff_gap)
                rel_h = (0.25 if is_io else 0.35) * d_h_rel
                var_contrib["etch_tol"] += ((m_ij * rel_etch) ** 2) / n_coup
                var_contrib["thickness_tol"] += ((m_ij * rel_h) ** 2) / n_coup
                rel_k = rel_etch + rel_h

            scale_k = max(0.5, min(1.5, 1.0 + rel_k))
            mat[ci, cj] *= scale_k
            mat[cj, ci] *= scale_k

        sim = simulate_coupling_matrix(
            mat,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            freq_mhz=eval_freqs,
            unloaded_q=eff_qu,
            filter_type="bandpass",
        )
        rl_samples[s_idx] = float(-20.0 * np.log10(np.max(np.maximum(np.abs(sim.s11), 1e-12))))
        il_samples[s_idx] = float(-20.0 * np.log10(np.min(np.maximum(np.abs(sim.s21), 1e-12))))

    passed = int(np.sum(rl_samples >= float(target_rl_db)))
    yield_pct = 100.0 * passed / n_s
    tot_v = sum(var_contrib.values()) + 1e-12
    attribution = {k: round(100.0 * v / tot_v, 1) for k, v in var_contrib.items()}
    dominant = max(attribution.items(), key=lambda kv: kv[1])[0]

    advice_map = {
        "er_tol": f"主导良率杀手为板材 Δεr (±{eff_er_tol:.3f})：建议选用紧公差板材（如 RO5880 ±0.02 / 熔融石英）或增加通带设计余量。",
        "etch_tol": f"主导良率杀手为铜箔侧蚀 (±{etch_tol_um:.0f} µm)：建议升级激光直接成像 LDI 精蚀刻 (±8~10 µm) 或薄膜光刻工艺。",
        "drill_tol": f"主导良率杀手为通孔钻偏 (±{drill_tol_um:.0f} µm)：建议提高 CNC 钻孔对位精度或适当增大耦合窗宽以降低灵敏度。",
        "thickness_tol": "主导良率杀手为介质厚度公差：建议要求板厂来料分档管控板厚。",
    }

    return {
        "num_samples": n_s,
        "target_rl_db": float(target_rl_db),
        "yield_pct": round(yield_pct, 2),
        "rl_p05_db": round(float(np.percentile(rl_samples, 5)), 2),
        "rl_p50_db": round(float(np.percentile(rl_samples, 50)), 2),
        "rl_p95_db": round(float(np.percentile(rl_samples, 95)), 2),
        "il_p95_db": round(float(np.percentile(il_samples, 95)), 2),
        "variance_attribution_pct": attribution,
        "dominant_killer": dominant,
        "recommendation": advice_map[dominant],
        "inputs": {
            "substrate_preset": sub["preset_id"],
            "er": eff_er,
            "tan_d": eff_tan_d,
            "er_tol": eff_er_tol,
            "height_mm": eff_h,
            "min_gap_mm": round(eff_gap, 3),
            "estimated_unloaded_q": eff_qu,
            "etch_tol_um": float(etch_tol_um),
            "h_tol_pct": float(h_tol_pct),
            "drill_tol_um": float(drill_tol_um),
        },
    }


def analyze_pcb_power_handling(
    *,
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    order: int = 4,
    substrate_preset: str = "rogers_5880",
    er: float | None = None,
    tan_d: float | None = None,
    height_mm: float | None = None,
    copper_thickness_mm: float | None = None,
    roughness_rq_um: float = 0.4,
    min_gap_mm: float | None = None,
    z0_ohm: float = 50.0,
    unloaded_q: float | None = None,
    input_power_w: float = 10.0,
    altitude_km: float = 0.0,
) -> dict[str, Any]:
    """Evaluate PCB / SIW peak RF voltage breakdown (air gap flashover + dielectric puncture) and thermal rise."""
    sub = resolve_substrate(
        substrate_preset,
        er=er,
        tan_d=tan_d,
        height_mm=height_mm,
        copper_thickness_mm=copper_thickness_mm,
    )
    eff_er = float(sub["er"])
    eff_tan_d = float(sub["tan_d"])
    eff_h = float(sub["height_mm"])
    eff_cu = float(sub.get("copper_thickness_mm", 0.0175))
    e_diel_kv_mm = float(sub["breakdown_kv_per_mm"])
    fbw = max(0.005, float(bandwidth_mhz) / max(1.0, float(center_freq_mhz)))
    is_siw = filter_kind == "siw_cavity"
    is_lpf = filter_kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc")

    eff_qu = (
        float(unloaded_q)
        if unloaded_q is not None
        else estimate_pcb_unloaded_q(
            filter_kind=filter_kind,
            center_freq_mhz=center_freq_mhz,
            er=eff_er,
            tan_d=eff_tan_d,
            height_mm=eff_h,
            copper_thickness_mm=eff_cu,
            roughness_rq_um=roughness_rq_um,
            sigma_s_per_m=float(sub["sigma_s_per_m"]),
        )
    )
    eff_gap = max(0.08, float(min_gap_mm) if min_gap_mm is not None else max(0.12, min(0.60, 0.45 * eff_h / math.sqrt(max(0.02, fbw) / 0.08))))

    q_ext = max(1.5, 1.0 / fbw)
    # Sea-level air breakdown 3.0 kV/mm with altitude pressure derating & Paschen-minimum floor (>= 0.08)
    air_pressure_factor = max(0.08, math.exp(-max(0.0, float(altitude_km)) / 8.5))
    e_air_surface_v_mm = 3000.0 * air_pressure_factor * 0.65
    e_diel_v_mm = e_diel_kv_mm * 1000.0 * 0.50  # 50% RF CW derating factor

    p_eff = max(1e-3, float(input_power_w))
    if is_siw:
        # SIW TE101 modal impedance Z_pv ≈ (2 * eta_d * h / a_eff) -> V_pk scales as sqrt(h), E_pk as 1/sqrt(h)
        lambda_d_mm = C0_MM_MHZ / (max(100.0, float(center_freq_mhz)) * math.sqrt(max(1.0, eff_er)))
        a_eff_mm = max(1.0, lambda_d_mm / math.sqrt(2.0))
        eta_d = ETA0 / math.sqrt(max(1.0, eff_er))
        z_modal = max(2.0, min(120.0, 2.0 * eta_d * (eff_h / a_eff_mm)))
        v_pk_v = math.sqrt(2.0 * p_eff * z_modal * q_ext * (0.45 * max(2, order)))
        e_peak_v_mm = v_pk_v / max(0.05, eff_h)
        e_limit_v_mm = e_diel_v_mm
        limiting_mechanism = "SIW 介质垂直击穿 (Substrate Dielectric Breakdown)"
    elif is_lpf:
        # Stepped-impedance LPF: no narrow resonant coupling gap; evaluate dielectric puncture under capacitive pad
        v_pk_v = math.sqrt(2.0 * p_eff * float(z0_ohm) * (1.2 + 0.15 * max(2, order)))
        e_peak_v_mm = v_pk_v / max(0.05, eff_h)
        e_limit_v_mm = e_diel_v_mm
        limiting_mechanism = "微带低通电容节介质垂直击穿 (LPF Dielectric Breakdown)"
    else:
        v_pk_v = math.sqrt(2.0 * p_eff * float(z0_ohm) * q_ext * (0.45 * max(2, order)))
        e_gap_v_mm = (1.4 * v_pk_v) / max(0.05, eff_gap)
        e_sub_v_mm = v_pk_v / max(0.05, eff_h)
        if e_gap_v_mm / e_air_surface_v_mm >= e_sub_v_mm / e_diel_v_mm:
            e_peak_v_mm = e_gap_v_mm
            e_limit_v_mm = e_air_surface_v_mm
            limiting_mechanism = "微带窄耦合缝沿面空气击穿 (Surface Flashover)"
        else:
            e_peak_v_mm = e_sub_v_mm
            e_limit_v_mm = e_diel_v_mm
            limiting_mechanism = "微带基板介质垂直击穿 (Dielectric Breakdown)"

    safety_margin_ratio = e_limit_v_mm / max(1e-6, e_peak_v_mm)
    max_efield_power_w = p_eff * (safety_margin_ratio**2) * 0.5  # 3 dB E-field margin

    est_il_db = (
        4.343 * (0.45 * order) / max(0.5, eff_qu)
        if is_lpf
        else 4.343 * order / max(0.5, eff_qu * fbw)
    )
    diss_frac = max(0.0, 1.0 - 10.0 ** (-est_il_db / 10.0))
    p_diss_w = p_eff * diss_frac
    r_th_c_per_w = 12.0 if is_siw else 22.0
    delta_t_c = p_diss_w * r_th_c_per_w
    delta_t_per_w = diss_frac * r_th_c_per_w
    # Steady-state safe CW thermal ceiling: 85 °C absolute fail limit with 2x (42.5 °C) engineering margin
    max_thermal_power_w = (42.5 / delta_t_per_w) if delta_t_per_w > 1e-9 else max_efield_power_w
    if max_thermal_power_w < max_efield_power_w:
        max_safe_power_w = max_thermal_power_w
        limiting_mechanism = f"PCB 插损热温升受限 (Thermal Limit, ΔT≤42.5°C safe / 85°C max; {limiting_mechanism})"
    else:
        max_safe_power_w = max_efield_power_w

    if safety_margin_ratio < 1.2 or delta_t_c > 85.0:
        status = "FAIL"
    elif safety_margin_ratio >= 2.0 and delta_t_c <= 35.0:
        status = "PASS"
    else:
        status = "WARN"

    return {
        "input_power_w": float(input_power_w),
        "estimated_unloaded_q": eff_qu,
        "peak_voltage_v": round(v_pk_v, 1),
        "peak_e_field_v_per_mm": round(e_peak_v_mm, 1),
        "e_field_limit_v_per_mm": round(e_limit_v_mm, 1),
        "e_safety_factor": round(safety_margin_ratio, 2),
        "max_efield_power_w": round(max_efield_power_w, 2),
        "max_thermal_power_w": round(max_thermal_power_w, 2),
        "max_safe_cw_power_w": round(max_safe_power_w, 2),
        "limiting_mechanism": limiting_mechanism,
        "estimated_il_db": round(est_il_db, 3),
        "dissipated_power_w": round(p_diss_w, 3),
        "estimated_temp_rise_c": round(delta_t_c, 1),
        "status": status,
    }
