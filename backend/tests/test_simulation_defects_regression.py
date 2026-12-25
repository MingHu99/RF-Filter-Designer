"""Comprehensive regression tests covering all 18 verified simulation defects across:
  - Core circuit & reliability solvers (response.py, analysis.py, diplexer.py, cme.py, dispersive_cme.py)
  - Physical EM models (pcb_reliability.py, dimension.py, siw_synth.py, waveguide_synth.py, dr_bandstop_synth.py)
  - HFSS full-wave script generation & planar ASM adjoint fallback (hfss_planar_siw.py, aedt_universal_template.py, planar_asm.py)
  - Open-source EM solvers (opensource_runner.py, hfss_scripts.py)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.core.analysis import (
    compute_power_handling,
    compute_thermal_drift,
    compute_time_domain,
    run_cnc_tolerance_analysis,
    run_monte_carlo,
)
from app.core.cme import extract_coupling_matrix
from app.core.dimension import (
    _P11_PRIME_BESSEL,
    C0,
    ETA0,
    MU0,
    _solve_combline_resonance_mhz,
    dimension_stepped_impedance_lpf,
    simulate_single_resonator_unit,
)
from app.core.diplexer import DiplexerChannelSpec, simulate_diplexer, synthesize_diplexer
from app.core.dispersive_cme import extract_dispersive_coupling_matrix, simulate_dispersive_coupling_matrix
from app.core.dr_bandstop_synth import synthesize_dr_filter
from app.core.pcb_reliability import (
    analyze_pcb_power_handling,
    analyze_pcb_process_yield,
    estimate_pcb_unloaded_q,
)
from app.core.response import (
    simulate_coupling_matrix,
)
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from app.core.waveguide_synth import synthesize_waveguide_iris_filter
from app.services.planar_asm import PlanarAutoAsmManager
from bridge_em.aedt_universal_template import build_universal_aedt_script
from bridge_em.hfss_planar_siw import _extract_planar_spec, build_native_planar_or_siw_hfss_script
from bridge_em.hfss_scripts import build_openems_palace_bundle
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
from bridge_em.opensource_runner import convert_openems_probes_to_s2p, convert_palace_csv_to_s2p
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth
from app.services.touchstone import parse_touchstone_s2p_string


# ---------------------------------------------------------------------------
# #1 & #8: CNC tolerance solver RHS sign (+1.0, passive) & geometric passband
# ---------------------------------------------------------------------------


def test_01_cnc_tolerance_passive_and_geometric_passband() -> None:
    cm = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    res = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        rod_lengths_mm=[24.0, 24.0, 24.0, 24.0],
        cavity_height_mm=28.0,
        tuning_screw_diameters_mm=[3.0, 3.0, 3.0, 3.0],
        tuning_screw_depths_mm=[1.5, 1.5, 1.5, 1.5],
        iris_widths_mm=[8.0, 6.0, 8.0],
        rod_tol_mm=0.0005,
        iris_tol_mm=0.0005,
        unloaded_q=5000.0,
        target_rl_db=18.0,
        num_samples=40,
        seed=7,
    )
    # Must be strictly passive (S21 <= 0 dB, never +7.6 dB active gain!) and ~100% yield at 0.5 um
    assert float(np.max(res.mc_result.s21_p95_db)) <= 1e-4
    assert res.as_machined_yield_pct >= 95.0

    # Wideband (60% FBW) check: geometric passband [f1, f2] where f1*f2 = f0^2
    res_wb = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=1000.0,
        bandwidth_mhz=600.0,
        rod_lengths_mm=[60.0, 60.0, 60.0, 60.0],
        cavity_height_mm=70.0,
        tuning_screw_diameters_mm=[3.0, 3.0, 3.0, 3.0],
        tuning_screw_depths_mm=[2.0, 2.0, 2.0, 2.0],
        iris_widths_mm=[18.0, 14.0, 18.0],
        rod_tol_mm=0.0005,
        iris_tol_mm=0.0005,
        unloaded_q=None,
        target_rl_db=19.0,
        num_samples=30,
        seed=11,
    )
    assert res_wb.as_machined_yield_pct >= 95.0


# ---------------------------------------------------------------------------
# #2 & #18c: Odd-order diplexer nonsingular nodal solver & sparsity preservation
# ---------------------------------------------------------------------------


def test_02_diplexer_odd_order_unitarity_and_topology_preservation() -> None:
    for order in (3, 5):
        ch1 = synthesize_coupling_matrix(order, 20.0, [], topology="inline").matrix
        ch2 = synthesize_coupling_matrix(order, 20.0, [], topology="inline").matrix
        sim = simulate_diplexer(
            ch1,
            ch1_f0_mhz=1950.0,
            ch1_bw_mhz=60.0,
            ch2_cm=ch2,
            ch2_f0_mhz=2140.0,
            ch2_bw_mhz=60.0,
            num_points=401,
        )
        assert sim.max_unitarity_error < 1e-13
        assert sim.max_passivity_violation < 1e-13
        assert np.all(np.isfinite(sim.s11))
        assert np.all(np.isfinite(sim.s21))
        assert np.all(np.isfinite(sim.s31))
        assert sim.ch1_passband_rl_db > 10.0
        assert sim.ch2_passband_rl_db > 10.0

    # Cul-de-sac diplexer synthesis must preserve zero entries outside active edges
    dip = synthesize_diplexer(
        ch1=DiplexerChannelSpec(
            order=4,
            center_freq_mhz=1950.0,
            bandwidth_mhz=60.0,
            return_loss_db=20.0,
            transmission_zeros=(1.8j, -1.8j),
            topology="cul_de_sac",
        ),
        ch2=DiplexerChannelSpec(
            order=4,
            center_freq_mhz=2140.0,
            bandwidth_mhz=60.0,
            return_loss_db=20.0,
            transmission_zeros=(1.8j, -1.8j),
            topology="cul_de_sac",
        ),
    )
    m1 = dip.ch1_matrix.matrix
    base_cds = synthesize_coupling_matrix(4, 20.0, [1.8j, -1.8j], topology="cul_de_sac").matrix.matrix
    zero_mask = np.abs(base_cds) < 1e-6
    np.fill_diagonal(zero_mask, False)
    assert float(np.max(np.abs(m1[zero_mask]))) < 1e-6
    assert dip.response.max_unitarity_error < 1e-13


# ---------------------------------------------------------------------------
# #3, #7, #12, #16, #18d: Blind CME S21 phase, nonuniform Q, long phase, PD cone
# ---------------------------------------------------------------------------


def test_03_blind_cme_s21_phase_nonuniform_q_and_long_feedline() -> None:
    cm = synthesize_coupling_matrix(4, 20.0, [1.8j, -1.8j], topology="cq").matrix
    f0, bw = 2400.0, 120.0
    sim = simulate_coupling_matrix(cm, center_freq_mhz=f0, bandwidth_mhz=bw, num_points=251)
    omega = sim.omega_norm

    # #3: Blind CME (target_matrix=None) with port phase loading must NOT suffer 180-deg S21 sign error
    phi1 = 0.7 - 2.2 * omega
    phi2 = -0.9 - 1.8 * omega
    s11_p = sim.s11 * np.exp(2j * phi1)
    s21_p = sim.s21 * np.exp(1j * (phi1 + phi2))
    s22_p = sim.s22 * np.exp(2j * phi2)

    blind = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=s11_p,
        s21=s21_p,
        s22=s22_p,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=4,
        target_topology="cq",
        target_matrix=None,
    )
    assert blind.complex_rmse < 2e-3

    # #12: Long feedline delay (tau = -18 rad/omega > old +-12 clip) + asymmetric sweep containing omega ≈ 0
    f_asym = np.linspace(f0 - 0.8 * bw, f0 + 2.6 * bw, 241)
    sim_a = simulate_coupling_matrix(cm, center_freq_mhz=f0, bandwidth_mhz=bw, freq_mhz=f_asym)
    wa = sim_a.omega_norm
    p1_long = 0.4 - 18.0 * wa
    p2_long = -0.6 - 16.5 * wa
    res_long = extract_coupling_matrix(
        freq_mhz=f_asym,
        s11=sim_a.s11 * np.exp(2j * p1_long),
        s21=sim_a.s21 * np.exp(1j * (p1_long + p2_long)),
        s22=sim_a.s22 * np.exp(2j * p2_long),
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=4,
        target_topology="cq",
        target_matrix=cm,
    )
    assert res_long.complex_rmse < 5e-3
    assert abs(res_long.port_phase.port1_slope_rad_per_omega - (-18.0)) < 0.25

    # #7 & #16: Nonuniform loss with mixed lossless/lossy cavities must never crash and uses harmonic mean Q
    q_vec = [1e9, 400.0, 600.0, 1e9]
    sim_nu = simulate_coupling_matrix(cm, center_freq_mhz=f0, bandwidth_mhz=bw, unloaded_q=q_vec, num_points=201)
    res_nu = extract_coupling_matrix(
        freq_mhz=sim_nu.freq_mhz,
        s11=sim_nu.s11,
        s21=sim_nu.s21,
        s22=sim_nu.s22,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=4,
        target_topology="cq",
        target_matrix=cm,
        fit_loss="nonuniform",
    )
    assert res_nu.complex_rmse < 5e-3
    assert res_nu.mean_unloaded_q is not None
    # Harmonic mean of [inf, 400, 600, inf] is 4 / (1/400 + 1/600) = 960 (NOT arithmetic mean ~500!)
    assert 800.0 < res_nu.mean_unloaded_q < 1150.0

    # #18d: Dispersive CME enforces I_N + M_slope_RR positive definiteness and supports allow_io_dispersion=False
    m_slope = np.zeros_like(cm.matrix)
    m_slope[1, 2] = m_slope[2, 1] = 0.12 * cm.matrix[1, 2]
    m_slope[2, 3] = m_slope[3, 2] = 0.12 * cm.matrix[2, 3]
    m_slope[3, 4] = m_slope[4, 3] = 0.12 * cm.matrix[3, 4]
    s11_d, s21_d, s22_d = simulate_dispersive_coupling_matrix(cm.matrix, m_slope, omega_norm=omega, sigma_loss=0.002)
    disp = extract_dispersive_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=s11_d,
        s21=s21_d,
        s22=s22_d,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=4,
        target_topology="cq",
        target_matrix=cm,
        allow_io_dispersion=False,
    )
    ms_out = np.asarray(disp["m_slope_matrix"], dtype=np.float64)
    assert abs(ms_out[0, 1]) < 1e-9 and abs(ms_out[4, 5]) < 1e-9
    min_eig = float(np.min(np.linalg.eigvalsh(np.eye(4) + ms_out[1:5, 1:5])))
    assert min_eig >= 0.05 - 1e-6


# ---------------------------------------------------------------------------
# #14: Analytical group delay (TZ smoothness + coarse grid accuracy)
# ---------------------------------------------------------------------------


def test_04_analytical_group_delay_tz_and_coarse_grid() -> None:
    cm = synthesize_coupling_matrix(4, 20.0, [1.5j, -1.5j], topology="cq").matrix
    f0, bw = 2400.0, 100.0
    # Fine grid vs coarse 41-point grid at identical interior frequencies
    sim_fine = simulate_coupling_matrix(cm, center_freq_mhz=f0, bandwidth_mhz=bw, num_points=2001)
    f_coarse = np.linspace(sim_fine.freq_mhz[0], sim_fine.freq_mhz[-1], 41)
    sim_coarse = simulate_coupling_matrix(cm, center_freq_mhz=f0, bandwidth_mhz=bw, freq_mhz=f_coarse)
    # Analytical group delay must be EXACTLY grid-resolution independent!
    gd_fine_at_coarse = np.interp(f_coarse, sim_fine.freq_mhz, sim_fine.group_delay_ns)
    assert float(np.max(np.abs(sim_coarse.group_delay_ns - gd_fine_at_coarse))) < 1e-3

    # Right across lossless jw-axis TZs: must NOT show +/-200 ns phase-unwrap spikes!
    assert float(np.max(np.abs(sim_fine.group_delay_ns))) < 50.0


# ---------------------------------------------------------------------------
# #9, #15, #18a, #18b: Lowpass TDR, Foster energy & Paschen vacuum, LPF MC, Thermal ndarray Q
# ---------------------------------------------------------------------------


def test_05_lowpass_tdr_power_foster_vacuum_lpf_mc_and_thermal_ndarray() -> None:
    cm5 = synthesize_coupling_matrix(5, 20.0, [], topology="inline").matrix
    fc = 2000.0

    # #9: Lowpass TDR baseband half-window preserves DC energy (h21 peak delay positive & stable across span_factor!)
    sim_lp_a = simulate_coupling_matrix(cm5, center_freq_mhz=fc, bandwidth_mhz=fc, filter_type="lowpass", span_factor=2.5, num_points=251)
    sim_lp_b = simulate_coupling_matrix(cm5, center_freq_mhz=fc, bandwidth_mhz=fc, filter_type="lowpass", span_factor=4.0, num_points=401)
    tdr_a = compute_time_domain(sim_lp_a, window="hann")
    tdr_b = compute_time_domain(sim_lp_b, window="hann")
    # Peak transmission delay should match physical LPF group delay (~0.4-0.9 ns) and remain consistent across spans
    assert 0.2 < tdr_a.peak_delay_ns < 1.2
    assert abs(tdr_a.peak_delay_ns - tdr_b.peak_delay_ns) < 0.08
    # Cumulative impulse integral (DC transmission) must be strongly non-zero (not zeroed by two-sided Hann!)
    assert float(np.max(tdr_a.h21_mag)) > 0.15

    # #15: Foster stored energy exact scaling + vacuum Paschen rise (> Paschen minimum at 1 Torr)
    pw_min = compute_power_handling(
        cm5, center_freq_mhz=2400.0, bandwidth_mhz=100.0, unloaded_q=4000.0, ambient_pressure_torr=1.0
    )
    pw_vac = compute_power_handling(
        cm5, center_freq_mhz=2400.0, bandwidth_mhz=100.0, unloaded_q=4000.0, ambient_pressure_torr=1e-5
    )
    # In high vacuum (1e-5 Torr), Paschen gas-ionization breakdown MUST exceed Paschen minimum (1 Torr)!
    assert pw_vac.estimated_air_breakdown_power_w > pw_min.estimated_air_breakdown_power_w * 5.0
    assert pw_vac.estimated_multipactor_power_w > 0.0

    # #18a: Lowpass Monte Carlo preserves exact DC match (|S11(f->0)| ≈ 0)
    mc_lpf = run_monte_carlo(
        cm5,
        center_freq_mhz=fc,
        bandwidth_mhz=fc,
        freq_tol_mhz=15.0,
        coupling_tol_pct=2.0,
        num_samples=25,
        num_points=81,
        filter_type="lowpass",
        seed=42,
    )
    # At lowest frequency near DC, worst-case S11 must stay well matched (< -20 dB; no non-physical M_ii DC shift!)
    assert float(mc_lpf.s11_worst_db[0]) < -20.0

    # #18b: compute_thermal_drift accepts 1D np.ndarray unloaded_q without crashing
    q_arr = np.array([3500.0, 4000.0, 4200.0, 4000.0, 3500.0], dtype=np.float64)
    td = compute_thermal_drift(
        cm5,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        unloaded_q=q_arr,
        delta_temp_c=60.0,
    )
    assert td.nominal_passband_il_db > 0.0
    assert np.isfinite(td.shifted_passband_il_db)


# ---------------------------------------------------------------------------
# #8b, #13, #18e: PCB reliability, TE111 Q_u, Alumina SIW coax, even LPF, combline, IL clamp
# ---------------------------------------------------------------------------


def test_06_physical_em_models_pcb_wg_siw_lpf_and_combline() -> None:
    # PCB Q_u uses Alumina gold conductivity & true narrow 50-Ohm W/h (much lower than naive Cu W/h=2.2)
    qu_al = estimate_pcb_unloaded_q(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=10000.0,
        er=9.8,
        tan_d=0.0002,
        height_mm=0.254,
        roughness_rq_um=0.05,
        sigma_s_per_m=4.1e7,
    )
    assert 55.0 < qu_al < 130.0

    # PCB power handling flags thermal runaway (> 85 C) as FAIL even when E-field margin is high
    pw_hot = analyze_pcb_power_handling(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=10000.0,
        bandwidth_mhz=200.0,
        order=4,
        substrate_preset="rogers_4350b",
        unloaded_q=100.0,
        min_gap_mm=0.60,
        input_power_w=50.0,
    )
    assert pw_hot["estimated_temp_rise_c"] > 85.0
    assert pw_hot["status"] == "FAIL"

    # PCB yield on microstrip_stepped_lpf runs lowpass passband cleanly with high yield at tight tolerance
    cm5 = synthesize_coupling_matrix(5, 20.0, [], topology="inline").matrix
    y_lpf = analyze_pcb_process_yield(
        matrix=cm5.matrix,
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=2000.0,
        substrate_preset="rogers_5880",
        etch_tol_um=2.0,
        er_tol=0.005,
        h_tol_pct=1.0,
        target_rl_db=15.0,
        num_samples=40,
    )
    assert y_lpf["yield_pct"] >= 90.0

    # Circular WG TE111 Q_u matches exact Pozar Eq. (6.53)
    a_mm, d_mm = 11.5, 22.0
    res_cwg = simulate_single_resonator_unit(
        kind="waveguide_circular",
        radius_mm=a_mm,
        cavity_length_mm=d_mm,
        material="copper",
    )
    a_m, d_m = a_mm * 1e-3, d_mm * 1e-3
    p11 = _P11_PRIME_BESSEL
    f_hz = (C0 / (2.0 * math.pi)) * math.sqrt((p11 / a_m) ** 2 + (math.pi / d_m) ** 2)
    rs = math.sqrt(math.pi * f_hz * MU0 / 5.8e7)
    ka = math.sqrt(p11**2 + (math.pi * a_m / d_m) ** 2)
    q_pozar = (
        (ETA0 / (2.0 * rs))
        * (1.0 - 1.0 / (p11**2))
        * (ka**3)
        / (p11**2 + (2.0 * a_m / d_m) * ((math.pi * a_m / d_m) ** 2) + (1.0 - 2.0 * a_m / d_m) * ((math.pi * a_m / (p11 * d_m)) ** 2))
    )
    assert abs(res_cwg.unloaded_q - q_pozar) / q_pozar < 1e-6

    # Alumina 15 GHz SIW coax probe anti-pad must fit cleanly inside cavity and maintain 50 Ohm PTFE Z0
    cm4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    siw_al = synthesize_siw_filter(
        cm4,
        center_freq_mhz=15000.0,
        bandwidth_mhz=750.0,
        substrate_preset="alumina_996",
        feed_type="coax_probe",
    )
    cav_w = siw_al.cavities[0].effective_dim_mm
    assert siw_al.feed.antipad_diameter_mm < 0.45 * cav_w
    z0_ptfe = (60.0 / math.sqrt(2.1)) * math.log(siw_al.feed.antipad_diameter_mm / siw_al.feed.probe_diameter_mm)
    assert abs(z0_ptfe - 50.0) < 0.5

    # Stepped-impedance LPF: both even (N=4, 6) and odd (N=5) orders achieve >= 16.5 dB passband RL
    for n_lpf in (4, 5, 6):
        lpf = dimension_stepped_impedance_lpf(order=n_lpf, cutoff_freq_mhz=2000.0, return_loss_db=20.0)
        pb_mask = lpf.freq_mhz <= 2000.0
        min_pb_rl = float(-np.max(lpf.s11_db[pb_mask]))
        assert min_pb_rl >= 16.5, f"Order N={n_lpf} passband min RL was only {min_pb_rl:.2f} dB"

    # Combline eigenmode root finder handles extreme capacitive loading without brentq sign failure
    f1_mhz, f2_mhz = _solve_combline_resonance_mhz(
        rod_length_mm=20.0,
        inner_diameter_mm=12.0,
        z0_tem_ohm=75.0,
        gap_mm=0.05,  # 0.05 mm extreme capacitive loading!
        er=1.0,
        outer_diameter_mm=24.0,
    )
    assert 0.0 < f1_mhz < f2_mhz

    # Narrowband waveguide & DR filters must not clamp Q_u * FBW at 10.0
    wg_nb = synthesize_waveguide_iris_filter(cm4, center_freq_mhz=10000.0, bandwidth_mhz=5.0, band_name="WR-90")
    assert wg_nb["estimated_il_db"] > 2.5
    dr_nb = synthesize_dr_filter(cm4, center_freq_mhz=3500.0, bandwidth_mhz=1.0, ceramic_preset="zst_36")
    assert dr_nb["estimated_il_db"] > 2.0


# ---------------------------------------------------------------------------
# #4, #6, #13c: HFSS planar open-air cutouts, coax IntLine, LPF sweep, coaxial IntLine, zero-adjoint guard
# ---------------------------------------------------------------------------


def test_07_hfss_planar_open_air_coax_intline_lpf_and_zero_adjoint_fallback(tmp_path: Path) -> None:
    cm4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix

    # 1. Open-air planar script emits RadEnd cutout sheets (no accidental PEC port end-walls)
    siw_open = synthesize_siw_filter(cm4, center_freq_mhz=28000.0, bandwidth_mhz=1400.0, feed_type="microstrip_taper")
    mdl_open = build_siw_filter_model(siw_params_from_synth(siw_open))
    assert not bool(mdl_open.metadata.get("shield_enabled", False))
    sc_open = build_native_planar_or_siw_hfss_script(
        mdl_open,
        project_path=str(tmp_path / "open.aedt"),
        s2p_out_path=str(tmp_path / "open.s2p"),
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
    )
    compile(sc_open, "siw_open.py", "exec")
    assert "RadEnd_" in sc_open
    assert "Rad_OpenAir_Ports" in sc_open

    # 2. SIW coax_probe uses PTFE RF_Coax_PTFE, de-embedding & explicit radial IntLine
    siw_pr = synthesize_siw_filter(cm4, center_freq_mhz=15000.0, bandwidth_mhz=750.0, substrate_preset="alumina_996", feed_type="coax_probe")
    mdl_pr = build_siw_filter_model(siw_params_from_synth(siw_pr))
    sc_pr = build_native_planar_or_siw_hfss_script(
        mdl_pr,
        project_path=str(tmp_path / "probe.aedt"),
        s2p_out_path=str(tmp_path / "probe.s2p"),
        center_freq_mhz=15000.0,
        bandwidth_mhz=750.0,
    )
    compile(sc_pr, "siw_probe.py", "exec")
    assert "RF_Coax_PTFE" in sc_pr
    assert '"UseIntLine:=", True' in sc_pr
    assert '"DeembedDist:=", "%.5fmm" % stub_len' in sc_pr

    # 3. Stepped-impedance LPF HFSS spec adapts above cutoff and sweeps from near-DC to 2.5*fc
    cm5 = synthesize_coupling_matrix(5, 20.0, [], topology="inline").matrix
    lpf_synth = synthesize_microstrip_filter(
        cm5,
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=2000.0,
        substrate_preset="rogers_4350b",
    )
    mdl_lpf = build_microstrip_filter_model(microstrip_params_from_synth(lpf_synth))
    spec_lpf = _extract_planar_spec(mdl_lpf, center_freq_mhz=2000.0, bandwidth_mhz=2000.0)
    assert spec_lpf["f_start_ghz"] <= 0.15
    assert spec_lpf["f_stop_ghz"] >= 4.9
    assert spec_lpf["adapt_freq_ghz"] >= 3.5

    # 4. Coaxial universal AEDT template emits explicit deterministic radial IntLine
    sc_coax = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path=str(tmp_path / "coax.step"),
        project_path=str(tmp_path / "coax.aedt"),
        s2p_path=str(tmp_path / "coax.s2p"),
        status_path=str(tmp_path / "status.json"),
        bbox_min_mm=(-40.0, -15.0, 0.0),
        bbox_max_mm=(40.0, 15.0, 30.0),
        port_planes=[],
    )
    compile(sc_coax, "coax_aedt.py", "exec")
    assert "'UseIntLine:=', True" in sc_coax
    assert "'NAME:IntLine'" in sc_coax

    # 5. Planar ASM detects identically zero adjoint derivatives and auto-disarms without claiming adjoint use
    base_payload: dict[str, Any] = {
        "filter_kind": "siw_cavity",
        "order": 4,
        "center_freq_mhz": 28000.0,
        "bandwidth_mhz": 1400.0,
        "substrate_preset": siw_open.substrate["preset_id"],
        "substrate_er": siw_open.substrate["er"],
        "substrate_tan_d": siw_open.substrate["tan_d"],
        "substrate_height_mm": siw_open.substrate["height_mm"],
        "copper_thickness_mm": siw_open.substrate["copper_thickness_mm"],
        "roughness_rq_um": siw_open.substrate["roughness_rq_um"],
        "z0_ohm": siw_open.z0_ohm,
        "via_diameter_mm": siw_open.via_diameter_mm,
        "via_pitch_mm": siw_open.via_pitch_mm,
        "siw_cavities": [
            [c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_open.cavities
        ],
        "siw_iris_apertures": [
            [a.i, a.j, a.aperture_width_mm] for a in siw_open.apertures if a.aperture_width_mm > 0
        ],
        "siw_cross_slots": [],
        "feed_width_mm": siw_open.feed.feed_width_mm,
        "feed_length_mm": siw_open.feed.feed_length_mm,
        "taper_width_mm": siw_open.feed.taper_width_mm,
        "taper_length_mm": siw_open.feed.taper_length_mm,
        "equivalent_wall_mode": False,
    }
    deriv_calls = {"count": 0}

    class _ZeroAdjointMockWorker:
        def __init__(self, job_dir: Path) -> None:
            self.job_dir = job_dir
            self.eval_i = 0

        def start(self) -> None:
            pass

        def close(self) -> None:
            pass

        def init_project(self, **kwargs: Any) -> None:
            pass

        def rebuild_stage(self, **kwargs: Any) -> None:
            pass

        def solve(self, **kwargs: Any) -> dict[str, Any]:
            self.eval_i += 1
            s2p_out = Path(kwargs["s2p_out"])
            # Slight detune on Pass 0 so loop executes >= 2 evals
            m_use = cm4.matrix.copy()
            if self.eval_i == 1:
                m_use[1, 1] += 0.08
                m_use[4, 4] += 0.08
            sim = simulate_coupling_matrix(m_use, center_freq_mhz=28000.0, bandwidth_mhz=1400.0, num_points=121)
            lines = ["# MHz S RI R 50"]
            for f, a, b, d in zip(sim.freq_mhz, sim.s11, sim.s21, sim.s22, strict=True):
                lines.append(f"{f:.6f} {a.real:.6e} {a.imag:.6e} {b.real:.6e} {b.imag:.6e} {b.real:.6e} {b.imag:.6e} {d.real:.6e} {d.imag:.6e}")
            s2p_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
            out: dict[str, Any] = {"ok": True}
            if kwargs.get("compute_derivatives"):
                deriv_calls["count"] += 1
                z_arr = [0.0] * sim.freq_mhz.size
                d_vars = {
                    vn: {
                        "ds11_re": z_arr,
                        "ds11_im": z_arr,
                        "ds21_re": z_arr,
                        "ds21_im": z_arr,
                        "ds22_re": z_arr,
                        "ds22_im": z_arr,
                    }
                    for vn in (kwargs.get("derivative_vars") or [])
                }
                out["s_derivatives"] = {"freq_mhz": sim.freq_mhz.tolist(), "vars": d_vars}
            return out

    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm")
    job = mgr.start_job(
        payload=base_payload,
        target_matrix=cm4.matrix,
        topology="inline",
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        target_rl_db=20.0,
        max_iterations=3,
        two_stage_siw=False,
        use_adjoint_derivatives=True,
        worker_factory=_ZeroAdjointMockWorker,
    )
    import time

    deadline = time.time() + 15.0
    st = mgr.get_job(job["job_id"])
    while st["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.05)
        st = mgr.get_job(job["job_id"])
    mgr.shutdown()
    assert st["used_adjoint_derivatives"] is False
    # Zero derivatives detected on Pass 0 -> compute_derivatives requested AT MOST ONCE!
    assert deriv_calls["count"] == 1


# ---------------------------------------------------------------------------
# #5, #10, #11, #17: openEMS dt/2 probe DFT, CFL grid, timesteps & Palace Absorbing/Ports/FreqStep
# ---------------------------------------------------------------------------


def test_08_openems_yee_halfstep_dft_cfl_grid_and_palace_absorbing_setup(tmp_path: Path) -> None:
    # 1. Exact Yee leapfrog dt/2 probe alignment: matched 50-Ohm load must give |S11| < 1e-3, |S21| ≈ 1.0!
    z0 = 50.0
    dt = 2.0e-12  # 2 ps -> at 28 GHz, pi*f*dt = 0.176 rad (~10 deg phase shift if ignored!)
    n_t = 4096
    t_u = np.arange(n_t, dtype=np.float64) * dt
    t_i = t_u + 0.5 * dt  # Exact Yee FDTD H-field half-step stagger!
    t0 = 200.0 * dt
    tau = 25.0 * dt
    f0_hz = 28.0e9

    def _pulse(t_arr: np.ndarray) -> np.ndarray:
        return np.exp(-(((t_arr - t0) / tau) ** 2)) * np.cos(2.0 * np.pi * f0_hz * (t_arr - t0))

    # Ideal matched through line with delay 40*dt: u1(t)=p(t), i1(t)=p(t)/Z0, u2(t)=p(t-td), i2(t)=-p(t-td)/Z0
    td = 40.0 * dt
    u1, i1 = _pulse(t_u), _pulse(t_i) / z0
    u2, i2 = _pulse(t_u - td), -_pulse(t_i - td) / z0

    for fname, ts, vals in (
        ("port_ut1", t_u, u1),
        ("port_it1", t_i, i1),
        ("port_ut2", t_u, u2),
        ("port_it2", t_i, i2),
    ):
        (tmp_path / fname).write_text(
            "\n".join(f"{t:.12e} {v:.12e}" for t, v in zip(ts, vals, strict=True)) + "\n",
            encoding="utf-8",
        )

    s2p_path = convert_openems_probes_to_s2p(tmp_path, f_start_hz=26e9, f_stop_hz=30e9, num_points=41, z0_ohm=z0)
    assert s2p_path is not None and s2p_path.is_file()
    parsed = parse_touchstone_s2p_string(s2p_path.read_text(encoding="utf-8"))
    # With exact ti1/ti2 timestamps, matched 50-Ohm line yields |S11| ≈ 0 and |S21| ≈ 1.0!
    assert float(np.max(np.abs(parsed.s11))) < 1e-3
    assert float(np.max(np.abs(np.abs(parsed.s21) - 1.0))) < 1e-3

    # 2. Palace CSV converter handles independent S12/S22 and MHz/Hz headers
    csv_hz = tmp_path / "port-S-hz.csv"
    csv_hz.write_text(
        "f (Hz), |S[1][1]| (dB), arg(S[1][1]) (deg), |S[2][1]| (dB), arg(S[2][1]) (deg), "
        "|S[1][2]| (dB), arg(S[1][2]) (deg), |S[2][2]| (dB), arg(S[2][2]) (deg)\n"
        "2400000000, -22.0, -40.0, -0.5, 10.0, -0.6, 12.0, -19.5, -55.0\n"
        "2425000000, -20.0, -60.0, -0.8, -10.0, -0.9, -8.0, -18.5, -70.0\n"
        "2450000000, -18.0, -80.0, -1.2, -30.0, -1.3, -28.0, -17.0, -90.0\n"
        "2475000000, -14.0, -110.0, -2.5, -60.0, -2.6, -58.0, -13.5, -115.0\n"
        "2500000000, -9.0, -140.0, -6.0, -90.0, -6.1, -88.0, -8.5, -145.0\n",
        encoding="utf-8",
    )
    s2p_pal = parse_touchstone_s2p_string(convert_palace_csv_to_s2p(csv_hz, tmp_path / "pal.s2p"))
    assert math.isclose(float(s2p_pal.freq_mhz[0]), 2400.0, abs_tol=1e-3)
    assert abs(20.0 * math.log10(abs(s2p_pal.s22[0])) - (-19.5)) < 0.02
    assert abs(20.0 * math.log10(abs(s2p_pal.s12[0])) - (-0.6)) < 0.02

    # 3. Palace + openEMS bundle checks: Absorbing BC, explicit port rects, multi-excitation, FreqStep, CFL grid, timesteps
    cm4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    siw = synthesize_siw_filter(cm4, center_freq_mhz=28000.0, bandwidth_mhz=10.0, substrate_preset="rogers_5880")
    mdl = build_siw_filter_model(siw_params_from_synth(siw))
    bmin, bmax = mdl.bounding_box_mm
    bundle = build_openems_palace_bundle(
        filter_kind="siw_cavity",
        center_freq_mhz=28000.0,
        bandwidth_mhz=10.0,  # Narrowband 10 MHz to test FreqStep floor!
        bbox_min_mm=bmin,
        bbox_max_mm=bmax,
        dielectric_er=float(siw.substrate["er"]),
        substrate_height_mm=float(siw.substrate["height_mm"]),
        copper_thickness_mm=float(siw.substrate["copper_thickness_mm"]),
        port_specs=list(mdl.metadata.get("port_specs") or ()),
        dielectric_groups=[{"key": "substrate", "step_file": "dielectric_substrate.step", "stl_file": "dielectric_substrate.stl", "er": 2.2, "tan_d": 0.0009, "priority": 50, "part_bboxes": [[bmin[0], bmin[1], 0.0, bmax[0], bmax[1], float(siw.substrate["height_mm"])]]}],
    )
    pal = json.loads(bundle["palace_json"])
    assert pal["Boundaries"]["Absorbing"] == {"Attributes": [4], "Order": 2}
    assert pal["Boundaries"]["LumpedPort"][0]["Excitation"] == 1
    assert pal["Boundaries"]["LumpedPort"][1]["Excitation"] == 2
    assert pal["Solver"]["Driven"]["FreqStep"] <= 0.00051

    geo = bundle["gmsh_geo"]
    assert "p1_rect = news;" in geo and "p2_rect = news;" in geo
    assert 'Physical Surface("AbsorbingWalls", 4)' in geo

    assert 'NumberOfTimesteps="200000"' in bundle["openems_xml"]
    assert 'endCriteria="1e-4"' in bundle["openems_xml"]
    assert "NrTS=250000, EndCriteria=1e-5" in bundle["openems_py"]

    # Extract ZLines from openems_xml and verify 0.0 and sub_h are strictly present with CFL-safe spacing (> 0.04 mm)
    import re

    z_match = re.search(r"<ZLines>([^<]+)</ZLines>", bundle["openems_xml"])
    assert z_match is not None
    z_vals = np.array([float(x) for x in z_match.group(1).split(",")], dtype=np.float64)
    sub_h = float(siw.substrate["height_mm"])
    assert np.any(np.isclose(z_vals, 0.0, atol=1e-4))
    assert np.any(np.isclose(z_vals, sub_h, atol=1e-4))
    assert float(np.min(np.diff(z_vals))) >= 0.04 - 1e-6


# ---------------------------------------------------------------------------
# Second-pass UX & simulation defect regressions:
#   - Waveguide HFSS IntLine + FiniteCond + WavePort Deembed
#   - DR Quartz support material tag
#   - Space-vacuum PowerHandlingRequest (1e-5 Torr)
#   - Stepped-Z LPF return_loss_db pass-through
#   - Planar Auto-ASM resume & /s2p route
#   - Open-source EM bundle ZIP, stop cancellation & LPF/WG/Diplexer auto-synthesis
# ---------------------------------------------------------------------------


def test_12_waveguide_hfss_intline_finitecond_deembed_and_dr_quartz() -> None:
    from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model
    from bridge_em.waveguide_3d import WaveguideIris3DParams, build_native_waveguide_hfss_script

    wg_params = WaveguideIris3DParams(
        order=4,
        a_mm=22.86,
        b_mm=10.16,
        cavity_lengths_mm=(16.2, 16.5, 16.5, 16.2),
        iris_widths_mm=(10.5, 6.2, 5.4, 6.2, 10.5),
        port_stub_length_mm=8.0,
        housing_material="aluminum",
    )
    script = build_native_waveguide_hfss_script(
        wg_params,
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
    )
    assert '"NAME:Modes"' in script
    assert '"Modes:="' not in script
    assert '"UseIntLine:=", True' in script
    assert '"DoDeembed:=", deembed_on' in script
    assert '"DeembedDist:=", _mm(l_stub)' in script
    assert "AssignFiniteCond" in script
    assert '"housing_material": "aluminum"' in script
    compile(script, "<waveguide_hfss>", "exec")

    dr_mdl = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=3,
            puck_diameter_mm=14.0,
            puck_height_mm=6.0,
            support_diameter_mm=7.5,
            support_height_mm=3.3,
            cavity_width_mm=23.0,
            cavity_height_mm=13.5,
            iris_widths_mm=(10.0, 10.0),
        )
    )
    supports = [p for p in dr_mdl.parts if p.id.startswith("dr_support_")]
    assert len(supports) == 3
    assert all(p.material == "quartz" for p in supports)


def test_13_vacuum_power_request_and_stepped_lpf_return_loss_passthrough() -> None:
    from fastapi.testclient import TestClient

    from app.core.matrix import CouplingMatrix
    from app.core.planar_synth import synthesize_microstrip_filter
    from app.main import app
    from app.schemas import PowerHandlingRequest

    cm4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    # Schema must accept space vacuum (1e-5 Torr) without 422
    req = PowerHandlingRequest(
        matrix=cm4.matrix.tolist(),
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        resonator_gap_mm=1.2,
        ambient_pressure_torr=1e-5,
    )
    assert req.ambient_pressure_torr == 1e-5

    client = TestClient(app)
    resp = client.post("/api/v1/analyze/power", json=req.model_dump())
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["data"]["ambient_pressure_torr"] <= 1e-4
    assert body["data"]["multipactor_fd_ghz_mm"] > 0.0

    # Stepped-Z LPF must honor explicit return_loss_db instead of hardcoded 20 dB
    cm_dummy = CouplingMatrix.from_array(np.zeros((7, 7), dtype=np.float64), "inline")
    lpf_16 = synthesize_microstrip_filter(
        cm_dummy,
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=400.0,
        return_loss_db=16.0,
    )
    lpf_26 = synthesize_microstrip_filter(
        cm_dummy,
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=400.0,
        return_loss_db=26.0,
    )
    assert not np.allclose(lpf_16.resonator_lengths_mm, lpf_26.resonator_lengths_mm, atol=1e-2)


def test_14_planar_asm_resume_s2p_and_opensource_zip_stop_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import zipfile
    from fastapi.testclient import TestClient

    from app.main import app
    from app.services.planar_asm import PlanarAutoAsmManager
    from bridge_em import opensource_runner

    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path / "os_jobs"))
    client = TestClient(app)

    # 1. Stepped-Z LPF dry-run bundle must synthesize real stepped widths (not uniform placeholder!)
    r_lpf = client.post(
        "/api/v1/em/opensource/launch",
        json={
            "solver": "openems",
            "filter_kind": "microstrip_stepped_lpf",
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 400.0,
            "geometry_payload": {"order": 5, "substrate_preset": "rogers_4350b", "return_loss_db": 18.0},
            "dry_run_export_only": True,
        },
    )
    assert r_lpf.status_code == 200, r_lpf.text
    lpf_job = r_lpf.json()["data"]
    lpf_job_id = lpf_job["job_id"]
    assert lpf_job["status"] == "completed"
    assert "openems_sim.xml" in lpf_job["files"]

    # 2. Bundle ZIP endpoint must serve a valid ZIP containing expected simulation files
    r_zip = client.get(f"/api/v1/em/opensource/jobs/{lpf_job_id}/bundle.zip")
    assert r_zip.status_code == 200
    assert r_zip.headers["content-type"].startswith("application/zip")
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        names = set(zf.namelist())
        assert "openems_sim.xml" in names
        assert "run_openems.py" in names

    # 3. Diplexer manifold dry-run launch auto-derives valid 3-port combline geometry, Gmsh, Palace & openEMS
    r_dip = client.post(
        "/api/v1/em/opensource/launch",
        json={
            "solver": "palace",
            "filter_kind": "diplexer_manifold",
            "center_freq_mhz": 2045.0,
            "bandwidth_mhz": 250.0,
            "geometry_payload": {
                "low_order": 3,
                "high_order": 3,
                "low_freq_mhz": 1950.0,
                "high_freq_mhz": 2140.0,
                "low_bw_mhz": 60.0,
                "high_bw_mhz": 60.0,
            },
            "dry_run_export_only": True,
        },
    )
    assert r_dip.status_code == 200, r_dip.text
    dip_data = r_dip.json()["data"]
    assert dip_data["status"] == "completed"
    dip_dir = Path(dip_data["workdir"])
    dip_pal = json.loads((dip_dir / "palace_config.json").read_text(encoding="utf-8"))
    assert len(dip_pal["Boundaries"]["LumpedPort"]) == 3
    assert [p["Index"] for p in dip_pal["Boundaries"]["LumpedPort"]] == [1, 2, 3]
    assert dip_pal["Boundaries"]["PEC"]["Attributes"] == [4]
    dip_geo = (dip_dir / "gmsh_mesh.geo").read_text(encoding="utf-8")
    assert 'Physical Surface("Port3", 3)' in dip_geo
    assert 'Physical Surface("PECWalls", 4)' in dip_geo
    dip_xml = (dip_dir / "openems_sim.xml").read_text(encoding="utf-8")
    assert 'Name="port_resist_3"' in dip_xml
    assert 'Name="port_ut3"' in dip_xml
    assert 'Name="port_it3"' in dip_xml
    dip_py = (dip_dir / "run_openems.py").read_text(encoding="utf-8")
    assert "result.s3p" in dip_py
    compile(dip_py, "<diplexer_openems_py>", "exec")

    # 3b. 3-port Palace CSV -> .s3p conversion & _discover_s2p_text discovery
    csv3 = dip_dir / "port-S.csv"
    csv3.write_text(
        "f (GHz), |S[1][1]| (dB), arg(S[1][1]) (deg), |S[2][1]| (dB), arg(S[2][1]) (deg), "
        "|S[3][1]| (dB), arg(S[3][1]) (deg), |S[2][2]| (dB), arg(S[2][2]) (deg), "
        "|S[3][2]| (dB), arg(S[3][2]) (deg), |S[3][3]| (dB), arg(S[3][3]) (deg)\n"
        "1.95, -22.0, 10.0, -0.5, -45.0, -45.0, 90.0, -21.0, 5.0, -50.0, 0.0, -0.2, 180.0\n"
        "2.14, -20.5, -12.0, -48.0, 80.0, -0.6, -60.0, -0.3, 175.0, -52.0, 0.0, -21.5, -5.0\n",
        encoding="utf-8",
    )
    s3p_txt = opensource_runner.convert_palace_csv_to_s2p(csv3, dip_dir / "palace_result.s2p")
    assert (dip_dir / "palace_result.s3p").is_file()
    assert "# MHz S DB R 50" in s3p_txt
    disc_name, disc_txt = opensource_runner._discover_s2p_text(dip_dir)
    assert disc_name == "palace_result.s3p"
    assert disc_txt == s3p_txt

    # 4. Stop endpoint must preserve an already-completed job & its s2p output (no stale overwrite)
    completed_dir = Path(lpf_job["workdir"])
    s2p_payload = "# MHz S DB R 50\n1000 -20 0 -0.2 0 -0.2 0 -20 0\n2000 -18 0 -0.4 0 -0.4 0 -18 0\n"
    st_completed = opensource_runner.get_opensource_em_job(lpf_job_id)
    st_completed["status"] = "completed"
    st_completed["s2p_filename"] = "openems_result.s2p"
    st_completed["s2p_text"] = s2p_payload
    opensource_runner._write_status_atomic(completed_dir, st_completed)
    r_stop = client.post(f"/api/v1/em/opensource/jobs/{lpf_job_id}/stop")
    assert r_stop.status_code == 200
    assert r_stop.json()["data"]["status"] == "completed"
    assert r_stop.json()["data"]["s2p_text"] == s2p_payload

    # 5. PlanarAutoAsmManager.resume_job warm-starts cleanly from persisted planar_asm_request.json
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm")
    old_id = "pasm_test_prev"
    old_dir = tmp_path / "pasm" / old_id
    old_dir.mkdir(parents=True)
    cm3 = synthesize_coupling_matrix(3, 20.0, [], topology="inline").matrix
    best_s2p = old_dir / "final_hfss.s2p"
    best_s2p.write_text("# MHz S DB R 50\n2350 -10 0 -1 0 -1 0 -10 0\n2400 -25 0 -0.2 0 -0.2 0 -25 0\n2450 -10 0 -1 0 -1 0 -10 0\n", encoding="utf-8")
    req_doc = {
        "payload": {
            "filter_kind": "microstrip_hairpin",
            "order": 3,
            "strip_widths_mm": [1.0, 1.0, 1.0],
            "strip_lengths_mm": [18.0, 18.0, 18.0],
            "gaps_mm": [0.4, 0.4],
            "feed_width_mm": 1.0,
            "tap_offset_mm": 4.0,
        },
        "target_matrix": cm3.matrix.tolist(),
        "topology": "inline",
        "center_freq_mhz": 2400.0,
        "bandwidth_mhz": 100.0,
        "target_rl_db": 20.0,
        "max_iterations": 2,
        "two_stage_siw": False,
        "snap_grid_mm": 0.01,
    }
    state_doc = {
        "job_id": old_id,
        "job_dir": str(old_dir),
        "filter_kind": "microstrip_hairpin",
        "order": 3,
        "status": "stopped",
        "best_payload": {**req_doc["payload"], "strip_lengths_mm": [17.85, 17.9, 17.85]},
        "best_s2p_path": str(best_s2p),
    }
    (old_dir / "planar_asm_request.json").write_text(json.dumps(req_doc), encoding="utf-8")
    (old_dir / "planar_asm_state.json").write_text(json.dumps(state_doc), encoding="utf-8")

    captured: dict[str, object] = {}

    def _fake_start_job(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"job_id": "pasm_resumed_1", "status": "running"}

    monkeypatch.setattr(mgr, "start_job", _fake_start_job)
    resumed = mgr.resume_job(old_id, max_iterations=4, target_rl_db=22.0)
    assert resumed["job_id"] == "pasm_resumed_1"
    assert captured["max_iterations"] == 4
    assert captured["target_rl_db"] == 22.0
    assert captured["payload"]["strip_lengths_mm"] == [17.85, 17.9, 17.85]  # type: ignore[index]
    assert opensource_runner.build_opensource_bundle_zip(lpf_job_id)[0].endswith("_bundle.zip")

