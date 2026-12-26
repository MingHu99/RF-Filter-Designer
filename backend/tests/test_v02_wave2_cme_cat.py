"""Regression tests for v0.2.0 Wave 2 CME, Dispersive CME, CAT & VNA closed-loop upgrades."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.core.cat_tuner import (
    build_cat_initial_jacobian,
    build_screw_map,
    diagnose_and_advise_cat_frame,
)
from app.core.cme import extract_coupling_matrix
from app.core.matrix import CouplingMatrix, canonicalize_signs
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.services.cat_vna import (
    CatSessionManager,
    NanoVnaSerialVna,
    _interp_fixture_to_t,
)
from app.services.touchstone import ParsedTouchstoneS2P


def test_cme_physical_frequency_cable_delay_wideband_no_quadratic_detuning() -> None:
    """Wideband 15% FBW + 2.0 ns real physical coax cable must extract accurately with zero phantom detuning."""
    cm = synthesize_coupling_matrix(
        order=6, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix
    f0 = 3000.0
    bw = 450.0  # 15% FBW
    sim = simulate_coupling_matrix(
        cm, center_freq_mhz=f0, bandwidth_mhz=bw, num_points=241, span_factor=3.0, unloaded_q=2500.0
    )
    # Exact physical cable delay: phi(f) = phi0 - 2*pi*t_d*(f - f0)
    td1_ns = 2.0
    td2_ns = 1.6
    phi1 = 0.55 - 2.0 * math.pi * (td1_ns * 1e-9) * ((sim.freq_mhz - f0) * 1e6)
    phi2 = -0.35 - 2.0 * math.pi * (td2_ns * 1e-9) * ((sim.freq_mhz - f0) * 1e6)
    s11 = sim.s11 * np.exp(2j * phi1)
    s21 = sim.s21 * np.exp(1j * (phi1 + phi2))
    s22 = sim.s22 * np.exp(2j * phi2)

    res = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=s11,
        s21=s21,
        s22=s22,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=6,
        target_topology="cq",
        target_matrix=cm,
        remove_port_phase=True,
        fit_loss="uniform",
    )
    assert res.converged is True
    assert res.complex_rmse < 0.005
    max_df = max(abs(d.delta_freq_mhz) for d in res.resonator_detunings)
    assert max_df < 0.5, f"Expected near-zero phantom detuning, got {max_df:.3f} MHz"
    assert res.port_phase.port1_delay_ns == pytest.approx(td1_ns, abs=0.05)
    assert res.port_phase.port2_delay_ns == pytest.approx(td2_ns, abs=0.05)


def test_canonicalize_signs_eliminates_box_interblock_sign_ambiguity() -> None:
    """Flipping an entire downstream block {3,4} in N=4 Box must canonicalize back to the exact same matrix."""
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[1.8j], topology="box"
    ).matrix
    c1 = canonicalize_signs(cm, normalize_port_l=True)
    m_flip = cm.matrix.copy()
    for node in (3, 4):
        m_flip[node, :] *= -1.0
        m_flip[:, node] *= -1.0
    c2 = canonicalize_signs(CouplingMatrix.from_array(m_flip, "box"), normalize_port_l=True)
    assert float(np.max(np.abs(c1.matrix - c2.matrix))) < 1e-10


def test_cme_blind_box_seed_connected_and_converges() -> None:
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[1.8j], topology="box"
    ).matrix
    sim = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=201)
    res = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=4,
        target_topology="box",
        target_matrix=None,
        remove_port_phase=False,
        fit_loss="none",
    )
    assert res.converged is True
    assert res.complex_rmse < 0.01


def test_cme_one_path_vna_use_s22_false_handles_asymmetric_detuning() -> None:
    """With use_s22=False, CME must ignore fabricated S22=S11 and still fit asymmetric S11/S21 cleanly."""
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    m_asym = cm.matrix.copy()
    m_asym[1, 1] += 0.25  # strongly asymmetric R1 detuning (S11 != S22)
    cm_asym = CouplingMatrix.from_array(m_asym, "inline")
    sim = simulate_coupling_matrix(cm_asym, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=201)
    # Feed bogus S22 = S11 (1-path NanoVNA transport) with use_s22=False
    res = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s11.copy(),
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=4,
        target_topology="inline",
        target_matrix=cm,
        remove_port_phase=False,
        fit_loss="none",
        use_s22=False,
    )
    assert res.converged is True
    assert res.complex_rmse < 0.01
    assert abs(res.extracted_matrix.matrix[1, 1] - m_asym[1, 1]) < 0.03


def test_nanovna_echo_and_cal_parsing_and_polar_fixture_interp() -> None:
    class _FakeSerial:
        def __init__(self, responses: dict[str, list[bytes]]) -> None:
            self._responses = responses
            self._buf: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            cmd = data.decode("ascii").strip()
            self._buf = list(self._responses.get(cmd, [b"ch>\r\n"]))
            return len(data)

        def flush(self) -> None:
            pass

        def readline(self) -> bytes:
            return self._buf.pop(0) if self._buf else b""

        def close(self) -> None:
            pass

    vna = NanoVnaSerialVna.__new__(NanoVnaSerialVna)
    vna._port_path = "COM99"
    vna._is_real_serial = False
    vna._ser = _FakeSerial(
        {
            "scan 1000 2000 2 7": [
                b"ch> scan 1000 2000 2 7\r\n",
                b"1000 0.1 0.2 0.8 0.1\r\n",
                b"2000 0.2 0.1 0.7 0.2\r\n",
                b"ch>\r\n",
            ],
            "cal": [
                b"ch> cal\r\n",
                b"usage: cal [on|off|reset|load]\r\n",
                b"ch>\r\n",
            ],
        }
    )
    rows = vna._send_command("scan 1000 2000 2 7")
    assert len(rows) == 2
    assert vna.supports_s22 is False
    # Must return None (indeterminate usage text), NOT False!
    assert vna.check_calibration_status() is None

    # Polar fixture interpolation preserves unit magnitude across coarse 120-deg phase steps
    f_coarse = np.array([1000.0, 2000.0, 3000.0])
    phi_c = np.array([0.0, -2.0, -4.0])
    fix = ParsedTouchstoneS2P(
        freq_mhz=f_coarse,
        s11=np.zeros(3, dtype=np.complex128),
        s21=np.exp(1j * phi_c),
        s12=np.exp(1j * phi_c),
        s22=np.zeros(3, dtype=np.complex128),
    )
    t_mid = _interp_fixture_to_t(fix, np.array([1500.0, 2500.0]))
    # |T_22| = |1/S21| must stay 1.0 (Cartesian interp would shrink |S21| to cos(1 rad)=0.54!)
    assert np.allclose(np.abs(t_mid[:, 1, 1]), 1.0, atol=1e-6)


def test_cat_broyden_travel_limits_undo_and_export_s2p() -> None:
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix
    screws = build_screw_map(cm, bandwidth_mhz=100.0)
    jac, mask = build_cat_initial_jacobian(screws)
    assert jac.shape == (len(screws), len(screws))
    assert mask.shape == jac.shape

    # Test travel limit clamping
    m_det = cm.matrix.copy()
    m_det[1, 1] -= 0.45  # demands large CW insertion
    sim = simulate_coupling_matrix(CouplingMatrix.from_array(m_det, "cq"), center_freq_mhz=2400.0, bandwidth_mhz=100.0)
    diag = diagnose_and_advise_cat_frame(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        ideal_cm=cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        screws=screws,
        adapted_jacobian=jac,
        current_positions=np.zeros(len(screws)),
        min_positions=np.full(len(screws), -2.0),
        max_positions=np.full(len(screws), 0.25),
    )
    r1_item = next(g for g in diag.guidance if g.screw_id == "R1")
    assert r1_item.recommended_turns <= 0.25 + 1e-6
    assert r1_item.limit_hit == "max_depth"

    # Test full session step -> undo -> export_s2p lifecycle
    mgr = CatSessionManager()
    sess = mgr.start_virtual_session(
        ideal_cm=cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        detune_severity_pct=15.0,
        seed=11,
    )
    pos0 = sess.tracked_screw_positions.copy()
    rl0 = sess.best_rl_db
    mgr.step_session(sess.session_id)
    assert sess.step == 1
    assert len(sess.undo_stack) == 1

    fname, s2p_txt = mgr.export_session_s2p(sess.session_id)
    assert fname.endswith(".s2p")
    assert "# MHz S RI R 50" in s2p_txt

    undone, rev = mgr.undo_session(sess.session_id)
    assert undone.step == 0
    assert undone.best_step == 0
    assert undone.best_rl_db == rl0
    assert np.allclose(undone.tracked_screw_positions, pos0)
    assert isinstance(rev, dict)


def test_cme_api_physical_coupling_error_delta_hints_and_hfss_odd_autodetect() -> None:
    from fastapi.testclient import TestClient

    from app.main import app
    from bridge_em.hfss_scripts import build_hfss_update_variables_script

    # 1. HFSS update-variables script auto-detects _Odd_E companion design when active is _Even_H
    script = build_hfss_update_variables_script(
        variables={"rod_L1": "15.2mm"},
        run_simulation=True,
        s2p_path="G:/tmp/out.s2p",
        status_path="G:/tmp/status.json",
    )
    assert "('_Even_H', '_Odd_E')" in script
    assert "GetTopDesignList" in script

    # 2. CME /api/v1/extract/matrix returns Δiris_width / Δtap_height physical hints
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix
    m_pert = cm.matrix.copy()
    m_pert[0, 1] = m_pert[1, 0] = cm.matrix[0, 1] * 0.88
    m_pert[1, 2] = m_pert[2, 1] = cm.matrix[1, 2] * 0.85
    sim = simulate_coupling_matrix(
        CouplingMatrix.from_array(m_pert, "cq"), center_freq_mhz=2400.0, bandwidth_mhz=100.0
    )
    tc = TestClient(app)
    resp = tc.post(
        "/api/v1/extract/matrix",
        json={
            "freq_mhz": sim.freq_mhz.tolist(),
            "s11_re": sim.s11.real.tolist(),
            "s11_im": sim.s11.imag.tolist(),
            "s21_re": sim.s21.real.tolist(),
            "s21_im": sim.s21.imag.tolist(),
            "s22_re": sim.s22.real.tolist(),
            "s22_im": sim.s22.imag.tolist(),
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "target_topology": "cq",
            "target_matrix": cm.matrix.tolist(),
            "cavity_geometry": {
                "cavity_width_mm": 22.0,
                "cavity_height_mm": 24.0,
                "rod_diameter_mm": 6.0,
                "rod_length_mm": 18.0,
                "iris_widths_mm": [10.0, 8.5, 10.0],
                "tap_heights_mm": [5.5, 5.5],
            },
        },
    )
    assert resp.status_code == 200, resp.text
    errs = resp.json()["data"]["coupling_errors"]
    tap_in = next(e for e in errs if e["row"] == 0 and e["col"] == 1)
    iris_12 = next(e for e in errs if e["row"] == 1 and e["col"] == 2)
    assert tap_in["physical_param"] == "tap_h_in"
    assert tap_in["recommended_delta_mm"] is not None and tap_in["recommended_delta_mm"] > 0.0
    assert iris_12["physical_param"] == "iris_w_1_2"
    assert iris_12["recommended_delta_mm"] is not None and iris_12["recommended_delta_mm"] > 0.0
