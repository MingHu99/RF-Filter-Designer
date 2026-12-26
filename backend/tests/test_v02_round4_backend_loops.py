"""Round-4 v0.2.0 regression tests for backend EM script fixes, CME/CAT 1-path VNA guards, and solver validation."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.analysis import run_cnc_tolerance_analysis
from app.core.cat_tuner import build_cat_initial_jacobian, build_screw_map
from app.core.cme import apply_time_domain_gating, estimate_and_remove_port_phase
from app.core.dispersive_cme import extract_dispersive_coupling_matrix, simulate_dispersive_coupling_matrix
from app.core.response import bandpass_to_lowpass_omega, simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.cat_vna import ParsedTouchstoneS2P, VnaSweepFrame, apply_port_extension_and_deembed
from bridge_em.aedt_universal_template import build_universal_aedt_script
from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script
from bridge_em.hfss_scripts import build_openems_palace_bundle, build_pyaedt_hfss_script
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth
from app.core.siw_synth import synthesize_siw_filter


def test_siw_coax_probe_hfss_subtract_order_prevents_inner_core_overlap() -> None:
    """P0-1: CoaxOuter must subtract full CoaxDiel BEFORE CoaxDiel subtracts CoaxPin."""
    cm = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    synth = synthesize_siw_filter(
        cm,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        feed_type="coax_probe",
    )
    params = siw_params_from_synth(synth)
    mdl = build_siw_filter_model(params)
    src = build_native_planar_or_siw_hfss_script(
        mdl,
        project_path="C:/tmp/test_siw.aedt",
        s2p_out_path="C:/tmp/test_siw.s2p",
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
    )
    compile(src, "<siw_coax_probe_hfss>", "exec")
    idx_outer = src.index('"Blank Parts:=", outer_n, "Tool Parts:=", diel_n')
    idx_diel = src.index('"Blank Parts:=", diel_n, "Tool Parts:=", pin_n')
    assert idx_outer < idx_diel, "outer_n must subtract solid diel_n before pin_n voids diel_n"


def test_pyaedt_open_air_radiation_bc_and_universal_aedt_guards() -> None:
    """P0-2, P0-3, P1-8, P2-13: Exterior-only Radiation BC, sub-50 MHz sweep, substrate/tuner rules, circular WG WavePorts."""
    src_ms = build_pyaedt_hfss_script(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        design_dict={"order": 4, "note": 'contains """ triple quotes', "z0_ohm": 75.0, "shield_enabled": False},
    )
    compile(src_ms, "<pyaedt_ms_openair>", "exec")
    assert "assign_radiation_boundary_to_faces" in src_ms
    assert "Rad_OpenAir" in src_ms

    # Sub-50 MHz sweep & circular WG dual-mode ports in universal AEDT script
    src_u = build_universal_aedt_script(
        filter_kind="waveguide_circular",
        order=4,
        center_freq_mhz=20.0,
        bandwidth_mhz=2.0,
        step_path="C:/tmp/cwg.step",
        project_path="C:/tmp/cwg.aedt",
        s2p_path="C:/tmp/cwg.s2p",
        status_path="C:/tmp/status.json",
        bbox_min_mm=(-20.0, -10.0, -10.0),
        bbox_max_mm=(20.0, 10.0, 10.0),
        port_planes=[
            {
                "name": "Port1",
                "port_kind": "waveguide_circular",
                "axis": "X",
                "sign": -1.0,
                "center_mm": [-20.0, 0.0, 0.0],
                "radius_mm": 8.0,
                "barrel_radius_mm": 11.0,
                "deembed_mm": 9.0,
                "num_modes": 2,
            }
        ],
        substrate_er=3.55,
        substrate_tan_d=0.0027,
    )
    compile(src_u, "<universal_cwg_sub50>", "exec")
    assert '"f_start_ghz": 0.01' in src_u
    assert '"f_stop_ghz": 0.024' in src_u
    assert "'substrate' in low" in src_u
    assert "'tuner_' in str(n).lower()" in src_u
    assert "is_circ_wg_port" in src_u
    assert "NAME:Mode2" in src_u

    # Dual-mode circular WG Palace WavePort excites Mode 1 & Mode 2 and openEMS notes caveat
    bundle = build_openems_palace_bundle(
        filter_kind="waveguide_circular",
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        dual_mode=True,
    )
    pal = json.loads(bundle["palace_json"])
    assert [p["Mode"] for p in pal["Boundaries"]["WavePort"]] == [1, 2, 1, 2]
    assert bundle["openems_meta"]["circular_wg_caveat"] is not None
    assert "Circular waveguide uses rectangular TE10 aperture approximation" in bundle["openems_py"]


def test_external_asm_validation_and_1path_vna_cme_guards() -> None:
    """P1-6, P1-7, P2-9: External ASM bounds, 1-path VNA fixture rejection, Port-2 S21 phase init, TD gating guards."""
    client = TestClient(app)
    r_bad = client.post(
        "/api/v1/em/asm/session/start",
        json={
            "filter_kind": "coaxial_cavity",
            "matrix": [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]],
            "center_freq_mhz": -100.0,
            "bandwidth_mhz": 50.0,
        },
    )
    assert r_bad.status_code == 422

    # 1-path T/R VNA rejects 2-port T-matrix fixture de-embedding
    freqs = np.linspace(2300.0, 2500.0, 41)
    dummy_s = np.full(freqs.size, 0.1 + 0.0j, dtype=np.complex128)
    frame = VnaSweepFrame(freq_mhz=freqs, s11=dummy_s, s21=dummy_s, s22=dummy_s, timestamp=0.0)
    fix = ParsedTouchstoneS2P(
        freq_mhz=freqs,
        s11=np.zeros_like(dummy_s),
        s21=np.ones_like(dummy_s),
        s12=np.ones_like(dummy_s),
        s22=np.zeros_like(dummy_s),
    )
    with pytest.raises(ValueError, match="单向 T/R 矢网"):
        apply_port_extension_and_deembed(frame, fixture_left=fix, supports_s22=False)
    # Scalar port delay extension remains allowed on 1-path VNA
    delayed = apply_port_extension_and_deembed(frame, port1_delay_ps=10.0, supports_s22=False)
    assert delayed.s11.shape == frame.s11.shape

    # Port-phase estimation with use_s22=False ignores forged s22 and recovers Port-2 phase from S21
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="cq", transmission_zeros=[-1.8j, 1.8j]).matrix
    sim = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=121, span_factor=2.5)
    u = 2.0 * (sim.freq_mhz - 2400.0) / 100.0
    s11_p = sim.s11 * np.exp(2j * (0.4 + 0.2 * u))
    s21_p = sim.s21 * np.exp(1j * ((0.4 + 0.2 * u) + (-0.6 + 0.35 * u)))
    est, _, _, _ = estimate_and_remove_port_phase(
        sim.omega_norm,
        s11_p,
        s21_p,
        s11_p.copy(),  # forged S22 = S11
        bandwidth_mhz=100.0,
        target_s21=sim.s21,
        u_phys=u,
        use_s22=False,
    )
    assert abs(est.port2_phase_rad - (-0.6)) < 0.15
    assert abs(est.port2_slope_rad_per_omega - 0.35) < 0.15

    # apply_time_domain_gating rejects mismatched lengths, non-monotonic freq, and NaN gate bounds
    with pytest.raises(ValueError, match="identical lengths"):
        apply_time_domain_gating(freqs, dummy_s[:-1], dummy_s, dummy_s)
    with pytest.raises(ValueError, match="strictly increasing"):
        apply_time_domain_gating(freqs[::-1], dummy_s, dummy_s, dummy_s)
    with pytest.raises(ValueError, match="finite"):
        apply_time_domain_gating(freqs, dummy_s, dummy_s, dummy_s, gate_start_ns=float("nan"), gate_stop_ns=5.0)


def test_cat_negative_coupling_pull_sign_cnc_wideband_and_dispersive_cap() -> None:
    """P2-10, P2-11, P2-12: CAT negative cross-coupling Jacobian pull > 0, wideband CNC clamp, dispersive slope cap."""
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, topology="cq", transmission_zeros=[-1.8j, 1.8j]
    ).matrix
    screws = build_screw_map(cm, bandwidth_mhz=100.0)
    jac, _ = build_cat_initial_jacobian(screws)
    # Find negative cross-coupling (1, 4) screw and resonator R1/R4 rows
    idx_r1 = next(i for i, sc in enumerate(screws) if sc.kind == "resonator" and sc.row == 1)
    idx_r4 = next(i for i, sc in enumerate(screws) if sc.kind == "resonator" and sc.row == 4)
    idx_m14 = next(i for i, sc in enumerate(screws) if sc.kind == "coupling" and sc.row == 1 and sc.col == 4)
    assert screws[idx_m14].nominal_slope_per_turn < 0.0
    assert jac[idx_r1, idx_m14] > 0.0
    assert jac[idx_r4, idx_m14] > 0.0

    # Wideband CNC tolerance analysis clamps f_start > 0 and rejects num_samples < 1
    cnc_kwargs = {
        "rod_lengths_mm": [20.0, 20.0, 20.0, 20.0],
        "cavity_height_mm": 28.0,
        "tuning_screw_diameters_mm": [3.0, 3.0, 3.0, 3.0],
        "tuning_screw_depths_mm": [2.0, 2.0, 2.0, 2.0],
    }
    with pytest.raises(ValueError, match="num_samples"):
        run_cnc_tolerance_analysis(
            cm,
            center_freq_mhz=1000.0,
            bandwidth_mhz=1000.0,
            num_samples=0,
            **cnc_kwargs,
        )
    cnc = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=1000.0,
        bandwidth_mhz=1000.0,
        num_samples=16,
        **cnc_kwargs,
    )
    assert float(np.min(cnc.mc_result.freq_mhz)) > 0.0

    # Dispersive CME honors tight max_slope_ratio=0.01 instead of flooring at 0.05
    cm3 = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    f3 = np.linspace(1900.0, 2100.0, 81)
    w3 = bandpass_to_lowpass_omega(f3, 2000.0, 100.0)
    ms_true = np.zeros_like(cm3.matrix)
    ms_true[1, 2] = ms_true[2, 1] = 0.04
    ms_true[2, 3] = ms_true[3, 2] = 0.04
    s11, s21, s22 = simulate_dispersive_coupling_matrix(m0=cm3.matrix, m_slope=ms_true, omega_norm=w3, sigma_loss=0.01)
    disp = extract_dispersive_coupling_matrix(
        freq_mhz=f3,
        s11=s11,
        s21=s21,
        s22=s22,
        center_freq_mhz=2000.0,
        bandwidth_mhz=100.0,
        order=3,
        target_topology="inline",
        target_matrix=cm3,
        max_slope_ratio=0.01,
        max_nfev=30,
        allow_io_dispersion=False,
    )
    ms_est = np.asarray(disp["m_slope_matrix"], dtype=np.float64)
    assert abs(ms_est[1, 2]) <= 0.01 * abs(cm3.matrix[1, 2]) + 1e-4


def test_native_waveguide_hfss_script_utf8_and_compatible_com_lock() -> None:
    """P0-4: Waveguide native HFSS script has UTF-8 header, ASCII CFG JSON, and msvcrt/FileStream COM lock."""
    from bridge_em.waveguide_3d import WaveguideIris3DParams, build_native_waveguide_hfss_script

    wg_p = WaveguideIris3DParams(
        order=3,
        a_mm=22.86,
        b_mm=10.16,
        cavity_lengths_mm=(16.0, 16.5, 16.0),
        iris_widths_mm=(11.0, 8.2, 8.2, 11.0),
    )
    src = build_native_waveguide_hfss_script(
        wg_p,
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        project_path="C:/工程目录/波导.aedt",
        s2p_path="C:/工程目录/波导.s2p",
        com_lock_path="C:/工程目录/.hfss_com.lock",
    )
    assert src.startswith("# -*- coding: utf-8 -*-")
    assert "O_EXCL" not in src
    assert "msvcrt.locking" in src and "FileStream" in src and "fcntl.flock" in src
    # CFG line must be ASCII-escaped so IronPython 2.7 never hits Non-ASCII SyntaxError on Unicode paths
    cfg_line = next(ln for ln in src.splitlines() if ln.startswith("CFG = json.loads("))
    cfg_line.encode("ascii")
    compile(src, "<native_wg_hfss_utf8>", "exec")

