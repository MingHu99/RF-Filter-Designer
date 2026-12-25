"""Unit & API integration tests for Batch 1 RF engineering capabilities:
- Wideband Spurious & Higher-Order Mode Analysis (0.1f0 ~ 5f0)
- Tolerance Sensitivity Tornado & Parametric Sweep
- Time-Domain Gating (VNA fixture reflection stripping)
- Lossy Pre-distortion API pass-through
"""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.core.cme import apply_time_domain_gating
from app.core.response import simulate_coupling_matrix
from app.core.sensitivity import compute_parametric_sweep, compute_sensitivity_tornado
from app.core.spurious import analyze_wideband_spurious
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.touchstone import export_raw_s2p_string

client = TestClient(app)


def _sample_n4_matrix():
    out = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[1.6j, -1.6j],
        topology="cq",
    )
    return out.matrix


def test_wideband_spurious_all_families():
    cm = _sample_n4_matrix()

    coax = analyze_wideband_spurious(
        cm,
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        cavity_width_mm=24.0,
        cavity_height_mm=24.0,
        rod_length_mm=16.5,  # ~47.6 deg combline -> first harmonic > 3.5x f0
        max_freq_mult=4.8,
    )
    assert coax.electrical_length_deg is not None
    assert 40.0 <= coax.electrical_length_deg <= 55.0
    assert len(coax.spurious_modes) >= 1
    assert coax.first_spurious_mhz is not None
    assert coax.spurious_free_ratio >= 3.0

    hairpin = analyze_wideband_spurious(
        cm,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        substrate_er=3.48,
        substrate_h_mm=0.508,
        max_freq_mult=3.8,
    )
    assert any("2f" in m.mode_name for m in hairpin.spurious_modes)
    assert any("3λ/2" in m.mode_name for m in hairpin.spurious_modes)

    lpf = analyze_wideband_spurious(
        cm,
        filter_kind="microstrip_stepped_lpf",
        filter_type="lowpass",
        center_freq_mhz=1000.0,
        bandwidth_mhz=1000.0,
        substrate_er=3.48,
        substrate_h_mm=0.508,
        max_freq_mult=4.5,
    )
    assert lpf.filter_kind == "microstrip_stepped_lpf"
    assert len(lpf.freq_mhz) == 601
    assert float(lpf.s21_db[0]) > -2.0

    wg = analyze_wideband_spurious(
        cm,
        filter_kind="waveguide_iris",
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        cavity_width_mm=22.86,
        max_freq_mult=2.8,
    )
    assert any("TE102" in m.mode_name for m in wg.spurious_modes)
    assert any("TE20" in m.mode_name for m in wg.spurious_modes)


def test_sensitivity_tornado_and_parametric_sweep():
    cm = _sample_n4_matrix()
    tornado = compute_sensitivity_tornado(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        freq_tol_mhz=0.6,
        coupling_tol_pct=2.0,
        unloaded_q=4000.0,
    )
    assert tornado.nominal_rl_db > 17.0
    assert len(tornado.items) >= 8  # 4 resonators + IO + main + cross couplings
    drops = [it.worst_rl_drop_db for it in tornado.items]
    assert drops == sorted(drops, reverse=True)
    assert tornado.items[0].worst_rl_drop_db > 0.0

    sweep_m = compute_parametric_sweep(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        sweep_mode="matrix_entry",
        row=1,
        col=2,
        span_pct=12.0,
        num_steps=5,
    )
    assert len(sweep_m.traces) == 5
    assert any(tr.is_nominal for tr in sweep_m.traces)

    sweep_q = compute_parametric_sweep(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        sweep_mode="unloaded_q",
        q_min=500.0,
        q_max=5000.0,
        num_steps=5,
    )
    assert len(sweep_q.traces) == 5
    assert sweep_q.traces[0].il_at_f0_db > sweep_q.traces[-1].il_at_f0_db


def test_time_domain_gating_strips_late_fixture_ripple():
    cm = _sample_n4_matrix()
    sim = simulate_coupling_matrix(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        num_points=401,
        span_factor=3.5,
        unloaded_q=4000.0,
    )
    # Inject a strong late fixture reflection at t_echo = 180 ns onto S11
    f_ghz = sim.freq_mhz / 1000.0
    t_echo_ns = 180.0
    echo = 0.08 * np.exp(-1j * 2.0 * np.pi * f_ghz * t_echo_ns)
    s11_corrupted = sim.s11 + echo

    gated = apply_time_domain_gating(
        sim.freq_mhz,
        s11_corrupted,
        sim.s21,
        sim.s22,
        gate_start_ns=-20.0,
        gate_stop_ns=85.0,
    )
    # In-band RMSE against clean S11 should improve significantly after gating out the 180 ns echo
    pb = np.abs(sim.freq_mhz - 2400.0) <= 45.0
    err_raw = float(np.sqrt(np.mean(np.abs(s11_corrupted[pb] - sim.s11[pb]) ** 2)))
    err_gated = float(np.sqrt(np.mean(np.abs(gated.s11_gated[pb] - sim.s11[pb]) ** 2)))
    assert err_gated < err_raw * 0.35


def test_batch1_api_endpoints_and_predistortion():
    cm = _sample_n4_matrix()
    mat = cm.matrix.tolist()

    # 1. Pre-distortion synthesis endpoint
    r_pre = client.post(
        "/api/v1/synth/matrix",
        json={
            "spec": {
                "name": "PreDistTest",
                "filter_type": "bandpass",
                "prototype": "generalized_chebyshev",
                "order": 4,
                "return_loss_db": 20.0,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "unloaded_q": 1500.0,
                "transmission_zeros": [],
                "topology": "folded",
            },
            "predistort_qu": 1500.0,
        },
    )
    assert r_pre.status_code == 200
    assert r_pre.json()["ok"] is True

    # 2. Spurious endpoint
    r_sp = client.post(
        "/api/v1/analyze/spurious",
        json={
            "matrix": mat,
            "filter_kind": "coaxial_cavity",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
        },
    )
    assert r_sp.status_code == 200
    assert len(r_sp.json()["data"]["spurious_modes"]) >= 1

    # 3. Sensitivity & Sweep endpoints
    r_sens = client.post(
        "/api/v1/analyze/sensitivity",
        json={"matrix": mat, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
    )
    assert r_sens.status_code == 200
    assert len(r_sens.json()["data"]["items"]) >= 8

    r_sw = client.post(
        "/api/v1/analyze/sweep",
        json={
            "matrix": mat,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "sweep_mode": "matrix_entry",
            "row": 1,
            "col": 2,
            "num_steps": 5,
        },
    )
    assert r_sw.status_code == 200
    assert len(r_sw.json()["data"]["traces"]) == 5

    # 4. TD Gate Preview endpoint
    sim = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=201)
    s2p = export_raw_s2p_string(sim.freq_mhz, sim.s11, sim.s21, sim.s22)
    r_td = client.post("/api/v1/extract/td-gate-preview", json={"s2p_text": s2p})
    assert r_td.status_code == 200
    td_data = r_td.json()["data"]
    assert len(td_data["time_ns"]) > 10
    assert "gated_s2p_text" in td_data
