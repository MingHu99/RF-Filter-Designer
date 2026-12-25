"""Regression tests for all P1 & P2 calculation engine fixes from the Codex audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from app.core.analysis import SpecMaskRule, run_monte_carlo
from app.core.dfm_pcb import evaluate_siw_dfm_rules
from app.core.dimension import dimension_coaxial_cavity, simulate_single_resonator_unit
from app.core.dispersive_cme import (
    extract_dispersive_coupling_matrix,
    simulate_dispersive_coupling_matrix,
)
from app.core.pcb_reliability import analyze_pcb_power_handling
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.response import bandpass_to_lowpass_omega
from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from app.services.touchstone import parse_touchstone_s2p_string
from bridge_em.aedt_worker import _combine_even_odd_s1p_to_s2p
from bridge_em.hfss_scripts import build_openems_palace_bundle
from bridge_em.hfss_symmetry import combine_even_odd_s1p_to_s2p
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
from bridge_em.opensource_runner import convert_openems_probes_to_s2p, convert_palace_csv_to_s2p


# ---------------------------------------------------------------------------
# P1-8: PCB Power Handling includes CW thermal ceiling alongside E-field
# ---------------------------------------------------------------------------


def test_p1_8_pcb_power_handling_enforces_thermal_ceiling() -> None:
    res = analyze_pcb_power_handling(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2000.0,
        bandwidth_mhz=100.0,
        order=4,
        unloaded_q=500.0,
        min_gap_mm=1.0,
        input_power_w=10.0,
    )
    assert res["max_thermal_power_w"] < res["max_efield_power_w"]
    assert res["max_safe_cw_power_w"] == pytest.approx(res["max_thermal_power_w"], rel=1e-4)
    # 10 W gives ~40-50 C rise -> 2x margin thermal ceiling (42.5 C) must be < 20 W (never 269 W!)
    assert res["max_safe_cw_power_w"] < 20.0
    assert "热" in res["limiting_mechanism"] or "Thermal" in res["limiting_mechanism"]


# ---------------------------------------------------------------------------
# P1-9: Monte Carlo rejects partially out-of-band mask rules
# ---------------------------------------------------------------------------


def test_p1_9_monte_carlo_rejects_partially_out_of_band_mask() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    # With f0=2000, BW=100, span_factor=2.0 -> sweep covers [1800, 2200] MHz
    partial_oob_rule = SpecMaskRule(
        parameter="s21",
        f_start_mhz=2180.0,
        f_stop_mhz=2300.0,
        limit_db=-40.0,
        comparator="le",
    )
    with pytest.raises(ValueError, match="not fully covered"):
        run_monte_carlo(
            cm,
            center_freq_mhz=2000.0,
            bandwidth_mhz=100.0,
            num_samples=20,
            freq_tol_mhz=0.5,
            coupling_tol_pct=1.0,
            span_factor=2.0,
            masks=[partial_oob_rule],
        )


# ---------------------------------------------------------------------------
# P1-7: Coaxial cavity gap floor clamp re-solves rod length to exact f0
# ---------------------------------------------------------------------------


def test_p1_7_coax_gap_clamp_resolves_resonance_frequency() -> None:
    cm = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    # Circular D=10 mm, 2400 MHz, 60 deg triggers raw_gap < 0.25 mm clamp
    dim = dimension_coaxial_cavity(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        outer_diameter_mm=10.0,
        electrical_length_deg=60.0,
    )
    assert dim.tuning_gap_mm >= 0.25 - 1e-6
    unit = simulate_single_resonator_unit(
        kind="coaxial",
        outer_diameter_mm=10.0,
        inner_diameter_mm=dim.inner_diameter_mm,
        rod_length_mm=dim.rod_length_mm,
        cavity_height_mm=dim.cavity_height_mm,
        cross_section="circular",
    )
    assert abs(unit.f_res_mhz - 2400.0) / 2400.0 < 0.002


# ---------------------------------------------------------------------------
# P1-10: SIW coaxial probe Z0 recomputed after clamp + DFM-SIW-08 check
# ---------------------------------------------------------------------------


def test_p1_10_siw_coax_probe_z0_clamped_and_dfm_flagged() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    siw = synthesize_siw_filter(
        cm,
        center_freq_mhz=60000.0,
        bandwidth_mhz=2000.0,
        substrate_preset="rogers_5880",
        feed_type="coax_probe",
        z0_ohm=120.0,
    )
    assert siw.feed.target_z0_ohm == pytest.approx(120.0, rel=1e-4)
    # Physical antipad/pin ratio clamps achievable Z0 below 120 Ohm
    expected_z0 = (60.0 / math.sqrt(2.1)) * math.log(siw.feed.antipad_diameter_mm / siw.feed.probe_diameter_mm)
    assert siw.feed.z0_ohm == pytest.approx(expected_z0, rel=1e-3)
    assert siw.feed.z0_ohm < 110.0

    dfm = evaluate_siw_dfm_rules(
        cavity_span_mm=siw.cavities[0].width_siw_mm,
        via_diameter_mm=siw.via_diameter_mm,
        via_pitch_mm=siw.via_pitch_mm,
        substrate_height_mm=float(siw.substrate["height_mm"]),
        er=float(siw.substrate["er"]),
        center_freq_mhz=60000.0,
        bandwidth_mhz=2000.0,
        feed_target_z0_ohm=siw.feed.target_z0_ohm,
        feed_actual_z0_ohm=siw.feed.z0_ohm,
    )
    z0_rules = [r for r in dfm["rules"] if r["rule_id"] == "DFM-SIW-08"]
    assert len(z0_rules) == 1
    assert z0_rules[0]["severity"] in ("warning", "prohibited")


# ---------------------------------------------------------------------------
# P1-6 & P2-5: Dispersive CME passivity + loss consistency after clamp
# ---------------------------------------------------------------------------


def test_p1_6_p2_5_dispersive_cme_io_passivity_and_sigma_consistency() -> None:
    cm = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    m0 = cm.matrix.copy()
    # Strong dispersive slope including I/O to exercise allow_io_dispersion + passivity clamp
    ms = np.zeros_like(m0)
    ms[0, 1] = ms[1, 0] = 0.25
    ms[1, 2] = ms[2, 1] = 0.20
    ms[2, 3] = ms[3, 2] = 0.20
    ms[3, 4] = ms[4, 3] = 0.25
    f_mhz = np.linspace(1850.0, 2150.0, 121)
    omega = bandpass_to_lowpass_omega(f_mhz, 2000.0, 100.0)
    s11, s21, s22 = simulate_dispersive_coupling_matrix(
        m0=m0,
        m_slope=ms,
        omega_norm=omega,
        sigma_loss=0.02,
    )
    res = extract_dispersive_coupling_matrix(
        freq_mhz=f_mhz,
        s11=s11,
        s21=s21,
        s22=s22,
        center_freq_mhz=2000.0,
        bandwidth_mhz=100.0,
        order=3,
        target_topology="inline",
        target_matrix=cm,
        max_slope_ratio=0.8,
        max_nfev=40,
        allow_io_dispersion=True,
    )
    ms_out = np.asarray(res["m_slope_matrix"], dtype=np.float64)
    # Full (n+2)x(n+2) matrix I + M_slope must remain strictly positive definite (>= 0.05)
    min_eig_full = float(np.min(np.linalg.eigvalsh(np.eye(ms_out.shape[0]) + ms_out)))
    assert min_eig_full >= 0.05 - 1e-6
    assert np.isfinite(res["dispersive_rmse"])
    assert res["dispersive_rmse"] >= 0.0


# ---------------------------------------------------------------------------
# P1-1, P1-2, P1-3: Microstrip Open-Loop 3-pole CT, multi-gap folded, feed guard
# ---------------------------------------------------------------------------


def test_p1_1_open_loop_3pole_ct_triangular_3d_geometry() -> None:
    # 3-pole Cascaded Triplet with one transmission zero -> M13 != 0
    cm3_ct = synthesize_coupling_matrix(
        order=3,
        return_loss_db=20.0,
        transmission_zeros=[2.2j],
        topology="ct",
    ).matrix
    assert abs(float(cm3_ct.matrix[1, 3])) > 0.05
    planar = synthesize_microstrip_filter(
        cm3_ct,
        filter_kind="microstrip_open_loop",
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        substrate_preset="rogers_4350b",
    )
    params = microstrip_params_from_synth(planar)
    assert len(params.cross_coupling_gaps) == 1
    assert params.cross_coupling_gaps[0][0] == 1 and params.cross_coupling_gaps[0][1] == 3
    # P1-3: tapped feed must NOT carry an edge-coupled gap
    assert params.feed_mode == "tapped"
    assert params.io_coupled_gap_mm is None

    mdl = build_microstrip_filter_model(params)
    assert mdl.is_watertight, "3-pole CT open-loop must be strictly watertight"
    # Verify R1 and R3 share the bottom row Y and R2 sits strictly above them
    r1_parts = [p for p in mdl.parts if p.id == "open_loop_1"]
    r2_parts = [p for p in mdl.parts if p.id == "open_loop_2"]
    r3_parts = [p for p in mdl.parts if p.id == "open_loop_3"]
    assert r1_parts and r2_parts and r3_parts
    y_r1 = 0.5 * (min(p.bounds_mm[0][1] for p in r1_parts) + max(p.bounds_mm[1][1] for p in r1_parts))
    y_r2 = 0.5 * (min(p.bounds_mm[0][1] for p in r2_parts) + max(p.bounds_mm[1][1] for p in r2_parts))
    y_r3 = 0.5 * (min(p.bounds_mm[0][1] for p in r3_parts) + max(p.bounds_mm[1][1] for p in r3_parts))
    assert abs(y_r1 - y_r3) < 1e-4
    assert y_r2 > y_r1 + 1.0
    # Horizontal clearance between R1 and R3 must match g_13
    g_13 = params.cross_coupling_gaps[0][2]
    r1_x_max = max(p.bounds_mm[1][0] for p in r1_parts)
    r3_x_min = min(p.bounds_mm[0][0] for p in r3_parts)
    assert (r3_x_min - r1_x_max) == pytest.approx(g_13, abs=1e-3)


def test_p1_2_folded_open_loop_independent_per_column_cross_gaps() -> None:
    # 6-pole folded open-loop with two DISTINCT cross-coupling gaps (1,6) and (2,5)
    cm6 = synthesize_coupling_matrix(
        order=6,
        return_loss_db=20.0,
        transmission_zeros=[-1.8j, 1.8j],
        topology="folded",
    ).matrix
    planar = synthesize_microstrip_filter(
        cm6,
        filter_kind="microstrip_open_loop",
        center_freq_mhz=2400.0,
        bandwidth_mhz=150.0,
        substrate_preset="rogers_4350b",
    )
    base_params = microstrip_params_from_synth(planar)
    # Override explicit distinct cross-coupling gaps for (1,6)=1.20 mm and (2,5)=0.45 mm
    from dataclasses import replace

    params = replace(
        base_params,
        cross_coupling_gaps=((1, 6, 1.20, False), (2, 5, 0.45, True)),
    )
    mdl = build_microstrip_filter_model(params)
    assert mdl.is_watertight

    def _y_bounds(res_idx: int) -> tuple[float, float]:
        ps = [p for p in mdl.parts if p.id == f"open_loop_{res_idx}"]
        return min(p.bounds_mm[0][1] for p in ps), max(p.bounds_mm[1][1] for p in ps)

    r1_lo, r1_hi = _y_bounds(1)
    r6_lo, r6_hi = _y_bounds(6)
    r2_lo, r2_hi = _y_bounds(2)
    r5_lo, r5_hi = _y_bounds(5)
    gap_16 = r1_lo - r6_hi
    gap_25 = r2_lo - r5_hi
    assert gap_16 == pytest.approx(1.20, abs=1e-3)
    assert gap_25 == pytest.approx(0.45, abs=1e-3)


# ---------------------------------------------------------------------------
# P1-4, P1-5, P2-6: Open-Source EM Z0, Multi-Port Excitation, & S1P Symmetry Z0
# ---------------------------------------------------------------------------


def test_p1_4_p1_5_openems_palace_z0_and_full_multiport(tmp_path: Path) -> None:
    bundle = build_openems_palace_bundle(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        z0_ohm=75.0,
    )
    pal = json.loads(bundle["palace_json"])
    assert all(p["R"] == pytest.approx(75.0) for p in pal["Boundaries"]["LumpedPort"])
    assert 'R="75"' in bundle["openems_xml"]
    assert bundle["openems_meta"]["z0_ohm"] == pytest.approx(75.0)
    assert "Z0_OHM = 75" in bundle["openems_py"]
    assert "for exc_port in range(1, num_ports + 1):" in bundle["openems_py"]
    compile(bundle["openems_py"], "<openems_py_75ohm>", "exec")
    xml_ports = bundle["openems_xml_ports"]
    assert set(xml_ports.keys()) == {"openems_sim_p1.xml", "openems_sim_p2.xml"}
    assert 'Name="port_excite_1"' in xml_ports["openems_sim_p1.xml"]
    assert 'Name="port_excite_2"' in xml_ports["openems_sim_p2.xml"]
    assert 'Name="port_p2_ut1"' in xml_ports["openems_sim_p2.xml"]

    # Verify multi-port probe DFT yields asymmetric S11 != S22 at Z0=75 Ohm
    z0 = 75.0
    dt = 2.0e-12
    n_t = 4096
    t_u = np.arange(n_t, dtype=np.float64) * dt
    t_i = t_u + 0.5 * dt
    t0, tau, f0_hz = 200.0 * dt, 25.0 * dt, 2.4e9

    def _pulse(t_arr: np.ndarray) -> np.ndarray:
        return np.exp(-(((t_arr - t0) / tau) ** 2)) * np.cos(2.0 * np.pi * f0_hz * (t_arr - t0))

    p_inc = _pulse(t_u)
    p_inc_i = _pulse(t_i)
    # Port 1 excited: S11 = 0.0 (matched), S21 = 0.8
    # Port 2 excited: S22 = 0.5 (mismatched!), S12 = 0.8
    probes = {
        "port_p1_ut1": (t_u, p_inc),
        "port_p1_it1": (t_i, p_inc_i / z0),
        "port_p1_ut2": (t_u, 0.8 * p_inc),
        "port_p1_it2": (t_i, -0.8 * p_inc_i / z0),
        "port_p2_ut2": (t_u, 1.5 * p_inc),
        "port_p2_it2": (t_i, 0.5 * p_inc_i / z0),
        "port_p2_ut1": (t_u, 0.8 * p_inc),
        "port_p2_it1": (t_i, -0.8 * p_inc_i / z0),
    }
    for fname, (ts, vals) in probes.items():
        (tmp_path / fname).write_text(
            "\n".join(f"{t:.12e} {v:.12e}" for t, v in zip(ts, vals, strict=True)) + "\n",
            encoding="utf-8",
        )
    s2p_out = convert_openems_probes_to_s2p(tmp_path, f_start_hz=2.2e9, f_stop_hz=2.6e9, num_points=21, z0_ohm=z0)
    assert s2p_out is not None and s2p_out.is_file()
    txt = s2p_out.read_text(encoding="utf-8")
    assert "# MHz S RI R 75" in txt
    parsed = parse_touchstone_s2p_string(txt)
    assert float(np.max(np.abs(parsed.s11))) < 1e-2
    assert float(np.max(np.abs(parsed.s22 - 0.5))) < 1e-2
    assert float(np.max(np.abs(parsed.s21 - 0.8))) < 1e-2
    assert float(np.max(np.abs(parsed.s12 - 0.8))) < 1e-2

    # Palace CSV converter preserves custom Z0 in header
    csv_p = tmp_path / "port-S.csv"
    csv_p.write_text(
        "f (GHz), |S[1][1]| (dB), arg(S[1][1]) (deg), |S[2][1]| (dB), arg(S[2][1]) (deg)\n"
        "2.3, -20.0, 0.0, -0.5, -10.0\n"
        "2.5, -18.0, 5.0, -0.6, -20.0\n",
        encoding="utf-8",
    )
    pal_s2p = convert_palace_csv_to_s2p(csv_p, tmp_path / "pal75.s2p", z0_ohm=75.0)
    assert "# MHz S DB R 75" in pal_s2p


def test_p2_6_even_odd_s1p_combiner_renormalizes_mismatched_z0(tmp_path: Path) -> None:
    # Exact symmetric lossless 2-port with Z_even = j*80 Ohm, Z_odd = -j*31.25 Ohm -> matched at Z0 = 50 Ohm!
    # In Z0_e = 50 Ohm: ge = (j*80 - 50)/(j*80 + 50)
    # In Z0_o = 75 Ohm: go_75 = (-j*31.25 - 75)/(-j*31.25 + 75)
    # After exact renormalization of go_75 -> 50 Ohm: go_50 = (-j*31.25 - 50)/(-j*31.25 + 50)
    # Notice Z_e * Z_o = 80 * 31.25 = 2500 = 50^2 => exact all-pass matched S11 = 0, |S21| = 1!
    z_e = 80.0j
    z_o = -31.25j
    ge_50 = (z_e - 50.0) / (z_e + 50.0)
    go_75 = (z_o - 75.0) / (z_o + 75.0)
    go_50 = (z_o - 50.0) / (z_o + 50.0)
    expected_s11 = 0.5 * (ge_50 + go_50)
    expected_s21 = 0.5 * (ge_50 - go_50)
    assert abs(expected_s11) < 1e-12
    assert abs(abs(expected_s21) - 1.0) < 1e-12

    ev_path = tmp_path / "even.s1p"
    od_path = tmp_path / "odd.s1p"
    freqs_ghz = [2.1, 2.2, 2.3, 2.4, 2.5]
    ev_path.write_text(
        "# GHz S RI R 50\n"
        + "\n".join(f"{fg:.6f} {ge_50.real:.12e} {ge_50.imag:.12e}" for fg in freqs_ghz)
        + "\n",
        encoding="utf-8",
    )
    od_path.write_text(
        "# GHz S RI R 75\n"
        + "\n".join(f"{fg:.6f} {go_75.real:.12e} {go_75.imag:.12e}" for fg in freqs_ghz)
        + "\n",
        encoding="utf-8",
    )

    out1 = tmp_path / "combined_sym.s2p"
    combine_even_odd_s1p_to_s2p(ev_path, od_path, out1)
    p1 = parse_touchstone_s2p_string(out1.read_text(encoding="utf-8"))
    assert abs(p1.s11[0] - expected_s11) < 1e-7
    assert abs(p1.s21[0] - expected_s21) < 1e-7

    out2 = tmp_path / "combined_worker.s2p"
    _combine_even_odd_s1p_to_s2p(str(ev_path), str(od_path), str(out2))
    p2 = parse_touchstone_s2p_string(out2.read_text(encoding="utf-8"))
    assert abs(p2.s11[0] - expected_s11) < 1e-7
    assert abs(p2.s21[0] - expected_s21) < 1e-7


# ---------------------------------------------------------------------------
# P2-1, P2-2, P2-3: Single-resonator LPF / Rectangular WG / Circular WG fixes
# ---------------------------------------------------------------------------


def test_p2_1_p2_2_p2_3_single_resonator_unit_fixes() -> None:
    # P2-2: Rectangular waveguide with b > a -> TE011 is LOWER than TE101, f_spurious_mhz must stay > f_res_mhz + warn
    wg_tall = simulate_single_resonator_unit(
        kind="waveguide_rect",
        a_mm=20.0,
        b_mm=24.0,  # b > a -> TE011 lower than TE101!
        cavity_length_mm=22.0,
    )
    assert wg_tall.f_spurious_mhz > wg_tall.f_res_mhz
    assert "低频竞争模" in wg_tall.mode_label

    # P2-3: Circular waveguide enumerates adjacent modes strictly above f_res_mhz (no 1.01x blind spot)
    wg_circ = simulate_single_resonator_unit(
        kind="waveguide_circular",
        radius_mm=9.0,
        cavity_length_mm=25.0,
    )
    assert wg_circ.f_spurious_mhz > wg_circ.f_res_mhz

    # P2-1: LPF unit uses physical Qu (not hardcoded 150.0) and reports explicit 0.0 when no -3dB crossing
    lpf_normal = simulate_single_resonator_unit(
        kind="lpf",
        cutoff_freq_mhz=2000.0,
        z_high_ohm=120.0,
        z_low_ohm=25.0,
        l_high_mm=10.0,
        l_low_mm=8.0,
        er=3.66,
        height_mm=0.508,
        tan_delta=0.0037,
    )
    assert lpf_normal.unloaded_q != 150.0
    assert lpf_normal.loaded_q == 0.0
    assert lpf_normal.bw_3db_mhz > 0.0

    lpf_flat = simulate_single_resonator_unit(
        kind="lpf",
        cutoff_freq_mhz=2000.0,
        z_high_ohm=50.5,
        z_low_ohm=49.5,
        l_high_mm=2.0,
        l_low_mm=2.0,
        er=2.2,
        height_mm=0.508,
        tan_delta=0.0009,
    )
    assert lpf_flat.bw_3db_mhz == 0.0
    assert "未达 -3 dB" in lpf_flat.mode_label
