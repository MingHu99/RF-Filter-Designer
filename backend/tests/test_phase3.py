"""Phase 3 acceptance tests: Advanced topologies, Diplexer, Physical Dimensioning, Open Library."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.dimension import (
    dimension_coaxial_cavity,
    dimension_microstrip_coupled_line,
    dimension_siw,
    dimension_stepped_impedance_lpf,
    dimension_waveguide_circular,
    dimension_waveguide_rect,
    microstrip_analyze,
    microstrip_synthesize_width,
)
from app.core.diplexer import build_default_diplexer_channels, synthesize_diplexer
from app.core.polynomials import synthesize_polynomials
from app.core.response import simulate_coupling_matrix
from app.core.synth import is_ct_topology, synthesize_coupling_matrix
from app.core.topology_opt import (
    box_section_mask,
    extended_box_mask,
    synthesize_arbitrary_topology,
)
from app.main import app
from app.services.topology_library import build_topology_library, load_topology_library

client = TestClient(app)


def test_phase3_core_modules_are_zero_io() -> None:
    core_dir = Path(__file__).resolve().parents[1] / "app" / "core"
    forbidden = {"fastapi", "starlette", "httpx", "skrf", "sqlite3", "pathlib", "io", "os"}
    for fname in ("topology_opt.py", "diplexer.py", "dimension.py"):
        tree = ast.parse((core_dir / fname).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden), f"{fname} imported forbidden IO modules: {imported & forbidden}"


def test_box_extended_box_dual_ct_and_self_equalized_convergence() -> None:
    # 1. 6th-order Box Section with 2 TZs (residual < 1e-8)
    poly6 = synthesize_polynomials(6, 20.0, [complex(0.0, -1.5), complex(0.0, 1.6)])
    res_box6 = synthesize_arbitrary_topology(poly6, box_section_mask(6), topology_name="box")
    assert res_box6.converged
    assert res_box6.cost < 1e-8
    # Verify zero diagonal cross-couplings outside mask
    mask6 = box_section_mask(6)
    assert np.max(np.abs(res_box6.matrix.matrix[~mask6])) < 1e-12

    # 2. 8th-order Extended Box with 2 TZs (residual < 1e-8)
    poly8 = synthesize_polynomials(8, 20.0, [complex(0.0, -1.45), complex(0.0, 1.55)])
    res_ebox8 = synthesize_arbitrary_topology(
        poly8, extended_box_mask(8), topology_name="extended_box"
    )
    assert res_ebox8.converged
    assert res_ebox8.cost < 1e-8

    # 3. 6th-order Dual-CT (2 upper TZs -> pure CT sparsity!)
    out_ct6 = synthesize_coupling_matrix(
        6, 20.0, [complex(0.0, 1.35), complex(0.0, 1.85)], topology="ct"
    )
    assert out_ct6.matrix.topology == "ct"
    assert is_ct_topology(out_ct6.matrix)

    # 4. 6th-order self-equalized (1 pair real-axis TZs ±1.5) in Box topology
    poly_eq6 = synthesize_polynomials(6, 20.0, [complex(-1.5, 0.0), complex(1.5, 0.0)])
    res_eq6 = synthesize_arbitrary_topology(poly_eq6, box_section_mask(6), topology_name="box")
    assert res_eq6.converged
    assert res_eq6.cost < 1e-8


def test_three_port_diplexer_unitarity_and_junction_compensation() -> None:
    ch1, ch2 = build_default_diplexer_channels(
        ch1_f0_mhz=1950.0,
        ch1_bw_mhz=60.0,
        ch2_f0_mhz=2140.0,
        ch2_bw_mhz=60.0,
        order=4,
        return_loss_db=20.0,
    )
    unopt = synthesize_diplexer(ch1, ch2, optimize_junction=False)
    opt = synthesize_diplexer(ch1, ch2, optimize_junction=True)

    # Exact 3-port lossless energy conservation: |S11|^2 + |S21|^2 + |S31|^2 == 1 (< 1e-10)
    assert opt.response.max_unitarity_error < 1e-10
    # Junction compensation improves passband return loss on both channels
    assert opt.response.ch1_passband_rl_db > 18.0
    assert opt.response.ch2_passband_rl_db > 18.0
    assert opt.response.ch1_passband_rl_db >= unopt.response.ch1_passband_rl_db
    assert opt.response.min_isolation_db > 25.0


def test_microstrip_hammerstad_jensen_and_hong_lancaster_5th_order_filter() -> None:
    # 1. Exact Hammerstad-Jensen forward <-> inverse round-trip (< 1e-8 ohm)
    for target_z in (25.0, 50.0, 75.0, 110.0):
        syn = microstrip_synthesize_width(target_z, height_mm=1.27, er=10.2, freq_mhz=2000.0)
        chk = microstrip_analyze(syn.width_mm, 1.27, 10.2, 2000.0)
        assert abs(chk.z0_ohm - target_z) < 1e-8

    # 2. Classic 50-ohm line on er=10.2, h=1.27 mm -> W ≈ 1.18-1.22 mm (Hong & Lancaster standard)
    line50 = microstrip_synthesize_width(50.0, height_mm=1.27, er=10.2, freq_mhz=2000.0, thickness_mm=0.0)
    assert 1.15 < line50.width_mm < 1.25
    assert 6.6 < line50.er_eff < 7.1

    # 3. 5th-order parallel-coupled microstrip Chebyshev bandpass filter (f0=2 GHz, BW=10%, er=10.2, h=1.27mm)
    out5 = synthesize_coupling_matrix(5, 20.0, [], topology="inline", prototype="chebyshev")
    ms = dimension_microstrip_coupled_line(
        out5.matrix, center_freq_mhz=2000.0, bandwidth_mhz=200.0, er=10.2, height_mm=1.27
    )
    assert len(ms.sections) == 6
    # Symmetric filter -> sections[0] mirrors sections[-1]
    assert abs(ms.sections[0].width_mm - ms.sections[-1].width_mm) < 1e-6
    assert abs(ms.sections[0].gap_mm - ms.sections[-1].gap_mm) < 1e-6
    # Center sections have wider gaps (weaker coupling) than outer sections
    assert ms.sections[2].gap_mm > ms.sections[0].gap_mm


def test_stepped_impedance_lpf_coaxial_waveguide_and_siw() -> None:
    # 1. Stepped-impedance microstrip LPF + ABCD cascade
    lpf = dimension_stepped_impedance_lpf(
        order=5, cutoff_freq_mhz=2000.0, z_high_ohm=110.0, z_low_ohm=20.0
    )
    assert len(lpf.sections) == 5
    # Passivity & DC transmission ~ 0 dB, high-frequency stopband rejection > 20 dB
    assert lpf.s21_db[0] > -0.05
    assert lpf.s21_db[-1] < -20.0

    # 2. Coaxial combline cavity optimal b/a ≈ 3.5911 -> Z0 ≈ 76.7 ohm
    out4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline")
    coax = dimension_coaxial_cavity(
        out4.matrix, center_freq_mhz=2400.0, bandwidth_mhz=100.0, outer_diameter_mm=24.0
    )
    assert abs(coax.z0_tem_ohm - 76.67) < 0.2
    assert coax.unloaded_q > 3000.0
    assert coax.external_qe_input > 10.0

    # 3. WR-90 Rectangular Waveguide (a=22.86 mm -> fc_10 = 6557.14 MHz exact!)
    wg = dimension_waveguide_rect(
        out4.matrix, center_freq_mhz=10000.0, bandwidth_mhz=300.0, a_mm=22.86, b_mm=10.16
    )
    assert abs(wg.cutoff_te10_mhz - 6557.14) < 1.0
    assert len(wg.irises) == 5
    # Outer irises wider than inner irises for stronger I/O coupling
    assert wg.irises[0].aperture_width_mm > wg.irises[2].aperture_width_mm
    assert wg.unloaded_q_te101 > 5000.0

    # 4. Circular Waveguide mode ordering: fc(TE11) < fc(TM01) < fc(TE21) < fc(TE01)
    cwg = dimension_waveguide_circular(radius_mm=11.5, center_freq_mhz=10000.0)
    assert cwg.cutoff_te11_mhz < cwg.cutoff_tm01_mhz < cwg.cutoff_te21_mhz < cwg.cutoff_te01_mhz

    # 5. SIW synthesis + DRC check
    siw = dimension_siw(center_freq_mhz=28000.0, er=3.55, via_diameter_mm=0.3, via_pitch_mm=0.55)
    assert siw.a_siw_mm > siw.a_eff_mm > 0.0
    assert siw.drc_ok


def test_open_topology_library_and_phase3_apis(tmp_path: Path) -> None:
    # 1. Self-generated topology library builds JSON + NPZ cleanly
    lib_dir = tmp_path / "topo_lib"
    idx = build_topology_library(lib_dir)
    assert idx["count"] >= 12
    assert (lib_dir / "index.json").exists()
    assert (lib_dir / "matrices.npz").exists()
    reloaded = load_topology_library(lib_dir)
    assert reloaded["count"] == idx["count"]

    # 2. Custom topology REST API
    mask6 = box_section_mask(6).tolist()
    r_custom = client.post(
        "/api/v1/synth/custom-topology",
        json={
            "spec": {
                "order": 6,
                "return_loss_db": 20.0,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "transmission_zeros": [{"real": 0.0, "imag": -1.5}, {"real": 0.0, "imag": 1.6}],
                "topology": "custom",
            },
            "mask": mask6,
        },
    )
    assert r_custom.status_code == 200
    assert r_custom.json()["ok"] is True

    # 3. Diplexer & Dimensioning REST APIs
    r_dip = client.post(
        "/api/v1/diplexer/synthesize",
        json={
            "ch1": {"order": 4, "center_freq_mhz": 1950.0, "bandwidth_mhz": 60.0},
            "ch2": {"order": 4, "center_freq_mhz": 2140.0, "bandwidth_mhz": 60.0},
            "optimize_junction": True,
        },
    )
    assert r_dip.status_code == 200
    assert r_dip.json()["data"]["max_unitarity_error"] < 1e-10

    out4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline")
    mat4 = out4.matrix.matrix.tolist()

    for path, body in [
        ("/api/v1/dimension/microstrip", {"matrix": mat4, "center_freq_mhz": 2000.0, "bandwidth_mhz": 150.0}),
        ("/api/v1/dimension/lpf", {"order": 5, "cutoff_freq_mhz": 2000.0}),
        ("/api/v1/dimension/coaxial", {"matrix": mat4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0}),
        ("/api/v1/dimension/waveguide", {"mode": "rect", "matrix": mat4, "center_freq_mhz": 10000.0, "bandwidth_mhz": 300.0}),
        ("/api/v1/dimension/waveguide", {"mode": "circular", "center_freq_mhz": 10000.0}),
        ("/api/v1/dimension/waveguide", {"mode": "siw", "center_freq_mhz": 28000.0}),
    ]:
        resp = client.post(path, json=body)
        assert resp.status_code == 200, f"{path} failed: {resp.text}"
        assert resp.json()["ok"] is True

    # Verify simulated response of custom-synthesized box matches ideal return loss
    m_box = np.asarray(r_custom.json()["data"]["matrix"]["matrix"])
    sim_b = simulate_coupling_matrix(m_box, omega_norm=np.linspace(-1.0, 1.0, 201))
    assert abs(float(np.max(sim_b.s11_db)) - (-20.0)) < 0.02


def test_phase3_verification_regressions() -> None:
    """Regressions for all 7 Phase 3 verification findings."""
    import pytest

    from app.core.diplexer import simulate_diplexer
    from app.core.matrix import CouplingMatrix

    # 1. Isolated channel in 3-port diplexer MUST match 2-port simulate_coupling_matrix
    #    in BOTH magnitude AND complex phase (S11, S21, S22 < 1e-13)!
    ch1 = synthesize_coupling_matrix(4, 20.0, [complex(0.0, 1.5)], topology="folded").matrix
    ch2_uncoupled = CouplingMatrix.from_array(np.zeros((6, 6)), "custom")
    f_test = np.linspace(2250.0, 2550.0, 101)
    sim_2p = simulate_coupling_matrix(ch1, center_freq_mhz=2400.0, bandwidth_mhz=100.0, freq_mhz=f_test)
    sim_3p = simulate_diplexer(
        ch1, 2400.0, 100.0, ch2_uncoupled, 3000.0, 100.0, freq_mhz=f_test
    )
    np.testing.assert_allclose(sim_3p.s11, sim_2p.s11, atol=1e-12)
    np.testing.assert_allclose(sim_3p.s21, sim_2p.s21, atol=1e-12)
    np.testing.assert_allclose(sim_3p.s22, sim_2p.s22, atol=1e-12)
    assert sim_3p.max_unitarity_error < 1e-12
    assert sim_3p.max_passivity_violation < 1e-12

    # 2. Lossy diplexer reports exact Frobenius ||S^H S - I||_F unitarity residual
    #    while remaining passive (spectral norm ||S||_2 <= 1)
    sim_lossy = simulate_diplexer(
        ch1,
        2400.0,
        100.0,
        ch1,
        2800.0,
        150.0,
        ch1_unloaded_q=500.0,
        ch2_unloaded_q=800.0,
        freq_mhz=f_test,
    )
    s3_lossy = np.stack(
        [
            np.stack([sim_lossy.s11, sim_lossy.s21, sim_lossy.s31], axis=-1),
            np.stack([sim_lossy.s21, sim_lossy.s22, sim_lossy.s32], axis=-1),
            np.stack([sim_lossy.s31, sim_lossy.s32, sim_lossy.s33], axis=-1),
        ],
        axis=1,
    )
    gram_lossy = np.einsum("kji,kjl->kil", np.conj(s3_lossy), s3_lossy)
    expected_fro = float(np.max(np.linalg.norm(gram_lossy - np.eye(3)[None, :, :], ord="fro", axis=(1, 2))))
    assert abs(sim_lossy.max_unitarity_error - expected_fro) < 1e-12
    assert sim_lossy.max_unitarity_error > 0.01
    assert sim_lossy.max_passivity_violation < 1e-12

    # 3. Stepped-impedance LPF rejects unrealizable g-values (no silent 0.95 clipping)
    with pytest.raises(ValueError, match="unrealizable"):
        dimension_stepped_impedance_lpf(
            order=5, return_loss_db=10.0, z0_ohm=50.0, z_high_ohm=110.0, z_low_ohm=20.0
        )

    # 4. Custom topology API rejects non-converged (insufficient DOF), asymmetric, and disconnected masks with 422
    inline_mask_4 = np.zeros((6, 6), dtype=bool)
    for i in range(1, 5):
        inline_mask_4[i, i] = True
    for i in range(5):
        inline_mask_4[i, i + 1] = inline_mask_4[i + 1, i] = True

    r_infeasible = client.post(
        "/api/v1/synth/custom-topology",
        json={
            "spec": {
                "order": 4,
                "return_loss_db": 20.0,
                "transmission_zeros": [{"real": 0.0, "imag": -1.5}, {"real": 0.0, "imag": 1.5}],
                "topology": "custom",
            },
            "mask": inline_mask_4.tolist(),
        },
    )
    assert r_infeasible.status_code == 422

    asym_mask = inline_mask_4.copy()
    asym_mask[1, 4] = True  # one-sided asymmetric edge
    r_asym_mask = client.post(
        "/api/v1/synth/custom-topology",
        json={"spec": {"order": 4, "topology": "custom"}, "mask": asym_mask.tolist()},
    )
    assert r_asym_mask.status_code == 422

    disc_mask = inline_mask_4.copy()
    disc_mask[2, 3] = disc_mask[3, 2] = False
    r_disc_mask = client.post(
        "/api/v1/synth/custom-topology",
        json={"spec": {"order": 4, "topology": "custom"}, "mask": disc_mask.tolist()},
    )
    assert r_disc_mask.status_code == 422

    # 5. Microstrip & rectangular waveguide dimensioners reject cross-coupled matrices
    cq_mat = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cq"
    ).matrix.matrix.tolist()
    assert (
        client.post(
            "/api/v1/dimension/microstrip",
            json={"matrix": cq_mat, "center_freq_mhz": 2000.0, "bandwidth_mhz": 150.0},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/dimension/waveguide",
            json={"mode": "rect", "matrix": cq_mat, "center_freq_mhz": 10000.0, "bandwidth_mhz": 300.0},
        ).status_code
        == 422
    )

    # 6. Coaxial dimensioner rejects zero-port coupling, NaN bandwidth, and subnormal overflow
    zero_mat = np.zeros((6, 6)).tolist()
    assert (
        client.post(
            "/api/v1/dimension/coaxial",
            json={"matrix": zero_mat, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
        ).status_code
        == 422
    )
    with pytest.raises(ValueError, match="bandwidth_mhz"):
        dimension_coaxial_cavity(ch1, center_freq_mhz=2400.0, bandwidth_mhz=float("nan"))
    with pytest.raises(ValueError, match="finite|overflow"):
        dimension_coaxial_cavity(ch1, center_freq_mhz=2400.0, bandwidth_mhz=1e-320)
    # Overflowing port couplings (1e200)^2 -> inf must be rejected (never external_qe=0.0)
    huge_mat = ch1.matrix.copy()
    huge_mat[0, 1] = huge_mat[1, 0] = 1e200
    huge_mat[4, 5] = huge_mat[5, 4] = 1e200
    with pytest.raises(ValueError, match="finite|overflow"):
        dimension_coaxial_cavity(
            CouplingMatrix.from_array(huge_mat, "custom"),
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
        )


def test_single_resonator_unit_simulation_all_modes() -> None:
    """Single-resonator eigenmode + weakly-coupled S21/S11 physics & API checks."""
    from app.core.dimension import simulate_single_resonator_unit

    # 1. Coaxial combline: matches analytical f0 at nominal gap & screwing in lowers f_res monotonically
    cm4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    coax = dimension_coaxial_cavity(cm4, center_freq_mhz=2400.0, bandwidth_mhz=100.0)
    sim0 = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=coax.outer_diameter_mm,
        inner_diameter_mm=coax.inner_diameter_mm,
        rod_length_mm=coax.rod_length_mm,
        cavity_height_mm=coax.cavity_height_mm,
        tuning_screw_depth_mm=0.0,
        cross_section="circular",
    )
    assert abs(sim0.f_res_mhz - 2400.0) < 5.0
    # Square cavity has larger equivalent bore (1.079*b) -> higher Z0 -> slightly lower f_res
    sim_sq = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=coax.outer_diameter_mm,
        inner_diameter_mm=coax.inner_diameter_mm,
        rod_length_mm=coax.rod_length_mm,
        cavity_height_mm=coax.cavity_height_mm,
        tuning_screw_depth_mm=0.0,
        cross_section="square",
    )
    assert sim_sq.f_res_mhz < sim0.f_res_mhz
    assert sim0.spurious_ratio > 2.5
    assert sim0.unloaded_q > 2000.0
    assert sim0.tuning_sensitivity_mhz_per_mm is not None and sim0.tuning_sensitivity_mhz_per_mm < 0.0

    sim_in = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=coax.outer_diameter_mm,
        inner_diameter_mm=coax.inner_diameter_mm,
        rod_length_mm=coax.rod_length_mm,
        cavity_height_mm=coax.cavity_height_mm,
        tuning_screw_depth_mm=0.4,
    )
    assert sim_in.f_res_mhz < sim0.f_res_mhz - 15.0

    # Passivity check: |S11|^2 + |S21|^2 <= 1 + 1e-9 across all sweep points
    p_tot = 10.0 ** (sim0.s11_db / 10.0) + 10.0 ** (sim0.s21_db / 10.0)
    assert float(np.max(p_tot)) <= 1.0 + 1e-9

    # 2. All 6 modes via REST API POST /api/v1/dimension/unit-sim
    payloads = [
        {
            "kind": "coaxial",
            "outer_diameter_mm": coax.outer_diameter_mm,
            "inner_diameter_mm": coax.inner_diameter_mm,
            "rod_length_mm": coax.rod_length_mm,
            "cavity_height_mm": coax.cavity_height_mm,
            "tuning_screw_depth_mm": 0.2,
        },
        {"kind": "microstrip", "width_mm": 1.15, "length_mm": 22.0, "height_mm": 1.27, "er": 10.2},
        {
            "kind": "lpf",
            "cutoff_freq_mhz": 2000.0,
            "w_high_mm": 0.45,
            "l_high_mm": 7.5,
            "w_low_mm": 9.2,
            "l_low_mm": 6.2,
            "er": 4.4,
            "height_mm": 1.6,
        },
        {"kind": "waveguide_rect", "a_mm": 22.86, "b_mm": 10.16, "cavity_length_mm": 19.86},
        {"kind": "waveguide_circular", "radius_mm": 11.5, "cavity_length_mm": 21.5},
        {
            "kind": "waveguide_siw",
            "a_siw_mm": 4.2,
            "cavity_length_mm": 4.1,
            "height_mm": 0.508,
            "er": 3.55,
            "via_diameter_mm": 0.4,
            "via_pitch_mm": 0.75,
        },
    ]
    for body in payloads:
        resp = client.post("/api/v1/dimension/unit-sim", json=body)
        assert resp.status_code == 200, f"unit-sim {body['kind']} failed: {resp.text}"
        d = resp.json()["data"]
        assert d["f_res_mhz"] > 0.0
        assert d["f_spurious_mhz"] > d["f_res_mhz"]
        assert len(d["freq_mhz"]) == len(d["s11_db"]) == len(d["s21_db"]) == 241

    # 3. All 4 coaxial resonator post styles + solve-rod + 3 tap Qe sweeps (coaxial calibration wizard)
    for post_style in ("straight_rod", "top_hat_disk", "hollow_post", "stepped_sir"):
        r_solve = client.post(
            "/api/v1/dimension/solve-rod",
            json={
                "target_f0_mhz": 2400.0,
                "outer_diameter_mm": 24.0,
                "inner_diameter_mm": 6.68,
                "cavity_height_mm": 28.0,
                "cross_section": "square",
                "post_style": post_style,
                "top_hat_diameter_mm": 11.0,
                "hollow_bore_diameter_mm": 4.2,
            },
        )
        assert r_solve.status_code == 200, f"solve-rod {post_style} failed: {r_solve.text}"
        solved_l = r_solve.json()["data"]["rod_length_mm"]
        r_chk = client.post(
            "/api/v1/dimension/unit-sim",
            json={
                "kind": "coaxial",
                "outer_diameter_mm": 24.0,
                "inner_diameter_mm": 6.68,
                "rod_length_mm": solved_l,
                "cavity_height_mm": 28.0,
                "cross_section": "square",
                "post_style": post_style,
                "top_hat_diameter_mm": 11.0,
                "hollow_bore_diameter_mm": 4.2,
            },
        )
        assert r_chk.status_code == 200
        assert abs(r_chk.json()["data"]["f_res_mhz"] - 2400.0) < 2.0

    for tap_style in ("direct_tap", "capacitive_probe", "inductive_loop"):
        r_tap = client.post(
            "/api/v1/dimension/tap-qe-sweep",
            json={
                "tap_style": tap_style,
                "port_face": "side_wall",
                "center_freq_mhz": 2400.0,
                "outer_diameter_mm": 24.0,
                "inner_diameter_mm": 6.68,
                "rod_length_mm": 24.5,
                "target_qe_in": 24.0,
                "target_qe_out": 24.0,
            },
        )
        assert r_tap.status_code == 200, f"tap-qe-sweep {tap_style} failed: {r_tap.text}"
        td = r_tap.json()["data"]
        assert len(td["sweep_values"]) == len(td["qe_values"]) == 25
        assert td["recommended_in"] > 0.0 and td["recommended_out"] > 0.0


def test_astra_h1_cross_iris_zero_based_contract():
    """H1 regression: lone M[1,3] (0-based (0, 2)) on order 4 must never shift to (1, 3)."""
    from app.main import _resolve_geometry_payload
    from app.schemas import Geometry3DRequest

    # Order-4 matrix with a single cross-coupling M[1,3] = -0.18 (resonators 1 & 3 -> 0-based 0 & 2)
    m6 = [
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.85, -0.18, 0.0, 0.0],
        [0.0, 0.85, 0.0, 0.72, 0.0, 0.0],
        [0.0, -0.18, 0.72, 0.0, 0.85, 0.0],
        [0.0, 0.0, 0.0, 0.85, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    ]

    # 1. Auto-derived from matrix must emit 0-based (0, 2)
    req_auto = Geometry3DRequest(
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=4,
        matrix=m6,
        cavity_width_mm=24.0,
    )
    resolved_auto = _resolve_geometry_payload(req_auto)
    assert len(resolved_auto["cross_iris"]) == 1
    assert resolved_auto["cross_iris"][0][0] == 0
    assert resolved_auto["cross_iris"][0][1] == 2

    # 2. Explicit 0-based cross_iris=[[0, 2, 5.0]] must stay (0, 2) through both API & bridge_em
    req_explicit = Geometry3DRequest(
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=4,
        cavity_width_mm=24.0,
        rod_diameter_mm=6.68,
        rod_lengths_mm=[24.5, 24.5, 24.5, 24.5],
        iris_widths_mm=[8.0, 7.5, 8.0],
        cross_iris=[(0, 2, 5.0)],
    )
    resolved_explicit = _resolve_geometry_payload(req_explicit)
    assert [tuple(x) for x in resolved_explicit["cross_iris"]] == [(0, 2, 5.0)]

    # Verify bridge_em CoaxialCavity3DParams keeps (0, 2) without shifting to (1, 3)
    from app.services.em_bridge_client import _ensure_project_root_on_path

    _ensure_project_root_on_path()
    from bridge_em.geometry_3d import CoaxialCavity3DParams

    params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=24.0,
        cavity_height_mm=28.0,
        rod_diameter_mm=6.68,
        rod_lengths_mm=(24.5, 24.5, 24.5, 24.5),
        iris_widths_mm=(8.0, 7.5, 8.0),
        cross_iris=tuple((int(i), int(j), float(w)) for i, j, w in resolved_explicit["cross_iris"]),
    )
    assert params.cross_iris == ((0, 2, 5.0),)

    # 3. Out-of-range 1-based index (e.g. (1, 4) for order 4) must be rejected with HTTP 422
    client = TestClient(app)
    r_bad = client.post(
        "/api/v1/em/geometry/preview",
        json={
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "order": 4,
            "cavity_width_mm": 24.0,
            "rod_diameter_mm": 6.68,
            "rod_lengths_mm": [24.5, 24.5, 24.5, 24.5],
            "iris_widths_mm": [8.0, 7.5, 8.0],
            "cross_iris": [[1, 4, 5.0]],
        },
    )
    assert r_bad.status_code == 422


def test_astra_m1_m2_m3_physics_bounds():
    """M1/M2/M3 regressions: infeasible solve-rod, long-rod tap monotonicity, and screw clearance."""
    client = TestClient(app)

    # M1: solve-rod rejects unreachable targets instead of silently clamping to an endpoint
    for bad_f0 in (100.0, 50000.0):
        r_m1 = client.post(
            "/api/v1/dimension/solve-rod",
            json={
                "target_f0_mhz": bad_f0,
                "outer_diameter_mm": 24.0,
                "inner_diameter_mm": 6.68,
                "cavity_height_mm": 28.0,
                "cross_section": "square",
                "post_style": "straight_rod",
            },
        )
        assert r_m1.status_code == 422, f"Expected 422 for f0={bad_f0}, got {r_m1.status_code}"
        assert "achievable range" in r_m1.json()["detail"].lower()

    # M2: direct_tap Qe sweep stays strictly monotonic below quarter-wavelength even for long rods
    r_m2 = client.post(
        "/api/v1/dimension/tap-qe-sweep",
        json={
            "tap_style": "direct_tap",
            "port_face": "side_wall",
            "center_freq_mhz": 2400.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.68,
            "rod_length_mm": 500.0,
            "target_qe_in": 100.0,
            "target_qe_out": 40.0,
        },
    )
    assert r_m2.status_code == 200, r_m2.text
    td = r_m2.json()["data"]
    sweep = td["sweep_values"]
    qes = td["qe_values"]
    assert max(sweep) < 31.25  # Below lambda/4 at 2400 MHz
    assert all(qes[i] > qes[i + 1] for i in range(len(qes) - 1))
    assert td["recommended_in"] < td["recommended_out"]

    # M3: unit-sim rejects impossible tuning_screw_depth_mm beyond lid-to-post gap
    r_m3_huge = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.68,
            "rod_length_mm": 25.0,
            "cavity_height_mm": 27.5,
            "post_style": "straight_rod",
            "tuning_screw_depth_mm": 100.0,
        },
    )
    assert r_m3_huge.status_code == 422

    # Hollow post allows telescoping into the bore, but still rejects depth > gap + 0.85*rod
    r_m3_hollow_ok = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.68,
            "rod_length_mm": 25.0,
            "cavity_height_mm": 27.5,
            "post_style": "hollow_post",
            "hollow_bore_diameter_mm": 4.2,
            "tuning_screw_depth_mm": 4.0,
        },
    )
    assert r_m3_hollow_ok.status_code == 200

    r_m3_hollow_bad = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.68,
            "rod_length_mm": 25.0,
            "cavity_height_mm": 27.5,
            "post_style": "hollow_post",
            "hollow_bore_diameter_mm": 4.2,
            "tuning_screw_depth_mm": 100.0,
        },
    )
    assert r_m3_hollow_bad.status_code == 422


def test_stepped_external_port_vs_internal_tap_height():
    """Verify independent external SMA port height vs internal tap height physics, clearance, and 3D CAD."""
    client = TestClient(app)

    # 1. Centered external port (14 mm) with low internal tap (Qe=13.4) has zero clearance warnings
    r_safe = client.post(
        "/api/v1/dimension/tap-qe-sweep",
        json={
            "tap_style": "direct_tap",
            "port_face": "side_wall",
            "center_freq_mhz": 2400.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.0,
            "rod_length_mm": 22.5,
            "cavity_height_mm": 28.0,
            "port_height_in_mm": 14.0,
            "port_height_out_mm": 14.0,
            "target_qe_in": 13.4,
            "target_qe_out": 13.4,
        },
    )
    assert r_safe.status_code == 200, r_safe.text
    ds = r_safe.json()["data"]
    assert ds["clearance_warnings"] == []
    assert ds["recommended_port_height_mm"] == 14.0
    assert ds["port_height_in_mm"] == 14.0
    assert ds["jog_inductance_nh_in"] > 0.0
    # Stepped tap series inductance raises Qe slightly -> needs slightly higher internal tap than straight tap
    r_straight = client.post(
        "/api/v1/dimension/tap-qe-sweep",
        json={
            "tap_style": "direct_tap",
            "port_face": "side_wall",
            "center_freq_mhz": 2400.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.0,
            "rod_length_mm": 22.5,
            "cavity_height_mm": 28.0,
            "target_qe_in": 13.4,
            "target_qe_out": 13.4,
        },
    )
    assert r_straight.status_code == 200
    assert ds["recommended_in"] >= r_straight.json()["data"]["recommended_in"]

    # 2. Low external port (3.0 mm) triggers mechanical SMA flange / insulator clearance warning
    r_low = client.post(
        "/api/v1/dimension/tap-qe-sweep",
        json={
            "tap_style": "direct_tap",
            "port_face": "side_wall",
            "center_freq_mhz": 2400.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.0,
            "rod_length_mm": 22.5,
            "cavity_height_mm": 28.0,
            "port_height_in_mm": 3.0,
            "port_height_out_mm": 25.5,
            "target_qe_in": 13.4,
            "target_qe_out": 13.4,
        },
    )
    assert r_low.status_code == 200
    assert len(r_low.json()["data"]["clearance_warnings"]) >= 2

    # 3. Full 3D preview accepts independent tap_heights_mm & port_heights_mm cleanly
    r_geom = client.post(
        "/api/v1/em/geometry/preview",
        json={
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "order": 4,
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 28.0,
            "rod_diameter_mm": 6.0,
            "rod_lengths_mm": [22.5, 22.5, 22.5, 22.5],
            "iris_widths_mm": [8.0, 7.5, 8.0],
            "tap_heights_mm": [3.7, 3.7],
            "port_heights_mm": [14.0, 14.0],
        },
    )
    assert r_geom.status_code == 200, r_geom.text


def test_full_fidelity_coaxial_3d_assembly_step_dxf_and_hfss_automation():
    """Verify full-fidelity Step 1-3 geometry carries 1:1 into Step 4 3D mesh, STEP, DXF, and HFSS scripts."""
    import ast

    from bridge_em.geometry_3d import CoaxialCavity3DParams, build_coaxial_cavity_model
    from bridge_em.solvers import build_universal_aedt_script, extract_coaxial_port_planes

    client = TestClient(app)

    configs = [
        # Circular bore + top-hat disk + capacitive probe + side wall
        {
            "order": 4,
            "cross_section": "circular",
            "post_style": "top_hat_disk",
            "top_hat_diameter_mm": 11.0,
            "top_hat_thickness_mm": 3.0,
            "tap_style": "capacitive_probe",
            "port_face": "side_wall",
            "probe_gap_mm": 1.2,
            "port_heights_mm": [14.0, 14.0],
            "housing_material": "copper",
        },
        # Folded order-4 + hollow post (deep screw inside bore) + flyover capacitive cross-coupling probe
        {
            "order": 4,
            "cross_section": "square",
            "post_style": "hollow_post",
            "hollow_bore_diameter_mm": 4.2,
            "tuning_screw_depths_mm": [5.0, 5.0, 5.0, 5.0],
            "tap_style": "direct_tap",
            "port_face": "end_wall",
            "tap_heights_mm": [3.7, 3.7],
            "port_heights_mm": [14.0, 14.0],
            "cross_iris": [[0, 3, 5.0]],
            "cross_coupling_style": "capacitive_probe",
            "housing_material": "aluminum",
        },
        # Folded order-4 + circular bore + stepped SIR + inductive loop + bottom floor feed
        {
            "order": 4,
            "cross_section": "circular",
            "post_style": "stepped_sir",
            "top_hat_diameter_mm": 9.8,
            "tap_style": "inductive_loop",
            "port_face": "bottom_floor",
            "loop_area_mm2": 18.0,
            "cross_iris": [[0, 3, 5.5]],
            "cross_coupling_style": "inductive_iris",
            "housing_material": "silver",
        },
    ]

    for cfg in configs:
        base = {
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 28.0,
            "rod_diameter_mm": 6.4,
            "rod_lengths_mm": [23.0, 23.0, 23.0, 23.0],
            "iris_widths_mm": [8.5, 7.2, 8.5],
            **cfg,
        }
        r_prev = client.post("/api/v1/em/geometry/preview", json=base)
        assert r_prev.status_code == 200, f"preview failed for {cfg}: {r_prev.text}"
        prev = r_prev.json()["data"]
        assert prev["watertight"] is True
        assert prev["total_triangles"] > 200

        for fmt in ("step", "dxf"):
            r_exp = client.post("/api/v1/em/geometry/export", json={**base, "fmt": fmt})
            assert r_exp.status_code == 200, f"export {fmt} failed for {cfg}: {r_exp.text}"
            exp = r_exp.json()["data"]
            assert exp["bytes"] > 500
            if fmt == "step":
                assert "ISO-10303-21;" in exp["content"]
            else:
                assert "ENTITIES" in exp["content"]

    # Verify upgraded pyAEDT 1.x script uses Path(__file__), new_desktop=False, and setup.update()
    r_scr = client.post(
        "/api/v1/em/scripts",
        json={
            "solver": "pyaedt",
            "filter_kind": "coaxial_cavity",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "design": {"order": 4, "housing_material": "copper", "post_style": "stepped_sir"},
        },
    )
    assert r_scr.status_code == 200, r_scr.text
    script = r_scr.json()["data"]["script"]
    assert "new_desktop=False" in script
    assert "non_graphical=False" in script
    assert "coaxial_cavity_order4.step" in script
    assert "setup.update()" in script
    assert 'METAL_MATERIAL = "copper"' in script

    # Verify universal native AEDT script (IronPython 2.7 + CPython 3.x safe) & port plane extraction
    r_inst = client.get("/api/v1/em/hfss/installations")
    assert r_inst.status_code == 200
    assert isinstance(r_inst.json()["data"], list)

    model = build_coaxial_cavity_model(
        CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=24.0,
            cavity_height_mm=28.0,
            rod_diameter_mm=6.4,
            rod_lengths_mm=(23.0, 23.0, 23.0, 23.0),
            iris_widths_mm=(8.5, 7.2, 8.5),
            tap_heights_mm=(3.7, 3.7),
            port_heights_mm=(14.0, 14.0),
            post_style="stepped_sir",
            cross_section="circular",
        )
    )
    planes = extract_coaxial_port_planes(model)
    assert len(planes) == 2
    assert {p["name"] for p in planes} == {"Port1", "Port2"}

    native_script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path=r"C:\tmp\test.step",
        project_path=r"C:\tmp\test.aedt",
        s2p_path=r"C:\tmp\test.s2p",
        status_path=r"C:\tmp\status.json",
        bbox_min_mm=model.bounding_box_min,
        bbox_max_mm=model.bounding_box_max,
        port_planes=planes,
        housing_material="silver",
        run_simulation=True,
    )
    ast.parse(native_script)
    assert "ScriptEnv.Initialize" in native_script
    assert "AssignWavePort" in native_script
    assert "ExportNetworkData" in native_script


def test_square_resonator_post_and_solid_bottom_hollow_bore():
    """Verify square resonator posts and solid-bottom/open-top hollow bore across physics, 3D mesh, STEP & DXF."""
    client = TestClient(app)

    # 1. Square straight post has lower f_res than equal-width circular post (larger conformal diameter & top area)
    r_circ = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.4,
            "rod_length_mm": 23.0,
            "cavity_height_mm": 27.5,
            "post_cross_section": "circular",
            "post_style": "straight_rod",
        },
    )
    r_sq = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.4,
            "rod_length_mm": 23.0,
            "cavity_height_mm": 27.5,
            "post_cross_section": "square",
            "post_style": "straight_rod",
        },
    )
    assert r_circ.status_code == 200 and r_sq.status_code == 200
    assert r_sq.json()["data"]["f_res_mhz"] < r_circ.json()["data"]["f_res_mhz"]
    assert "方柱" in r_sq.json()["data"]["mode_label"]

    # 2. solve-rod + unit-sim agree tightly for square solid-bottom/open-top hollow post
    r_solve = client.post(
        "/api/v1/dimension/solve-rod",
        json={
            "target_f0_mhz": 2400.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.6,
            "cavity_height_mm": 28.0,
            "cross_section": "square",
            "post_cross_section": "square",
            "post_style": "hollow_post",
            "hollow_bore_diameter_mm": 4.2,
            "hollow_bore_depth_mm": 12.0,
            "tuning_screw_depth_mm": 4.0,
        },
    )
    assert r_solve.status_code == 200, r_solve.text
    solved_len = r_solve.json()["data"]["rod_length_mm"]
    r_chk = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.6,
            "rod_length_mm": solved_len,
            "cavity_height_mm": 28.0,
            "cross_section": "square",
            "post_cross_section": "square",
            "post_style": "hollow_post",
            "hollow_bore_diameter_mm": 4.2,
            "hollow_bore_depth_mm": 12.0,
            "tuning_screw_depth_mm": 4.0,
        },
    )
    assert r_chk.status_code == 200, r_chk.text
    assert abs(r_chk.json()["data"]["f_res_mhz"] - 2400.0) < 2.0

    # 3. Tuning screw plunging past open top bore into solid bottom base must be rejected (422)
    r_hit_base = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.6,
            "rod_length_mm": 23.0,
            "cavity_height_mm": 27.0,
            "post_cross_section": "square",
            "post_style": "hollow_post",
            "hollow_bore_diameter_mm": 4.2,
            "hollow_bore_depth_mm": 6.0,
            "tuning_screw_depth_mm": 12.0,  # gap(4.0) + bore(6.0) = 10.0 < 12.0 -> hits solid bottom!
        },
    )
    assert r_hit_base.status_code == 422

    # 4. Full-fidelity 3D preview + STEP + DXF for square solid-bottom/open-top hollow post
    payload = {
        "center_freq_mhz": 2400.0,
        "bandwidth_mhz": 100.0,
        "order": 4,
        "cavity_width_mm": 24.0,
        "cavity_height_mm": 28.0,
        "rod_diameter_mm": 6.6,
        "rod_lengths_mm": [23.0, 23.0, 23.0, 23.0],
        "iris_widths_mm": [8.5, 7.2, 8.5],
        "tap_heights_mm": [3.8, 3.8],
        "port_heights_mm": [14.0, 14.0],
        "post_cross_section": "square",
        "post_style": "hollow_post",
        "hollow_bore_diameter_mm": 4.2,
        "hollow_bore_depth_mm": 13.0,
        "tuning_screw_depths_mm": [6.0, 6.0, 6.0, 6.0],
    }
    r_prev = client.post("/api/v1/em/geometry/preview", json=payload)
    assert r_prev.status_code == 200, r_prev.text
    assert r_prev.json()["data"]["watertight"] is True
    for fmt in ("step", "dxf"):
        r_exp = client.post("/api/v1/em/geometry/export", json={**payload, "fmt": fmt})
        assert r_exp.status_code == 200, r_exp.text
        assert r_exp.json()["data"]["bytes"] > 500


def test_astra_round2_regressions():
    """Regressions for Astra round-2 audit: H1 solve/sim hollow screw, H2/H3 HFSS ports+subtract, M1 diag, M2 pyAEDT."""
    import ast

    from app.services.em_bridge_client import _ensure_project_root_on_path

    _ensure_project_root_on_path()

    from bridge_em.geometry_3d import CoaxialCavity3DParams, build_coaxial_cavity_model
    from bridge_em.solvers import (
        build_pyaedt_hfss_script,
        build_universal_aedt_script,
        extract_coaxial_port_planes,
    )

    client = TestClient(app)

    # H1: solve-rod must reject deep hollow-post screw that violates solid-bottom clearance in unit-sim
    r_h1 = client.post(
        "/api/v1/dimension/solve-rod",
        json={
            "target_f0_mhz": 1800.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.68,
            "cavity_height_mm": 28.0,
            "post_cross_section": "square",
            "post_style": "hollow_post",
            "hollow_bore_diameter_mm": 4.2,
            "hollow_bore_depth_mm": 10.0,
            "tuning_screw_depth_mm": 25.0,
        },
    )
    assert r_h1.status_code == 422

    # M1: Circular cavity rejects square post whose diagonal corners exceed bore clearance
    r_m1_geom = client.post(
        "/api/v1/em/geometry/preview",
        json={
            "order": 4,
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 28.0,
            "rod_diameter_mm": 18.0,
            "rod_lengths_mm": [22.0, 22.0, 22.0, 22.0],
            "iris_widths_mm": [8.0, 7.5, 8.0],
            "cross_section": "circular",
            "post_cross_section": "square",
        },
    )
    assert r_m1_geom.status_code == 422

    r_m1_unit = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 18.0,
            "rod_length_mm": 22.0,
            "cavity_height_mm": 28.0,
            "cross_section": "circular",
            "post_cross_section": "square",
        },
    )
    assert r_m1_unit.status_code == 422

    # M2: pyAEDT script parses as valid Python and loads JSON via json.loads (never bare null/true/false)
    import json

    py_script = build_pyaedt_hfss_script(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        design_dict={"order": 4, "port_heights_mm": None, "converged": True, "failed": False},
    )
    tree = ast.parse(py_script)
    assign_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "DESIGN_PARAMS" for t in n.targets)
    )
    assert isinstance(assign_node.value, ast.Call)
    assert isinstance(assign_node.value.args[0], ast.Constant)
    parsed_params = json.loads(str(assign_node.value.args[0].value))
    assert parsed_params["port_heights_mm"] is None
    assert parsed_params["converged"] is True
    assert parsed_params["failed"] is False

    # H2 & H3: Wave Port sits on exposed outer SMA barrel face (for side_wall, end_wall, bottom_floor)
    # and AirRegion subtracts all imported solids + PEC caps
    for pf, expected_axis, expected_sign in (
        ("side_wall", "Y", -1.0),
        ("end_wall", "X", -1.0),
        ("bottom_floor", "Z", -1.0),
    ):
        model = build_coaxial_cavity_model(
            CoaxialCavity3DParams(
                order=4,
                cavity_width_mm=24.0,
                cavity_height_mm=28.0,
                rod_diameter_mm=6.4,
                rod_lengths_mm=(23.0, 23.0, 23.0, 23.0),
                iris_widths_mm=(8.5, 7.2, 8.5),
                tap_heights_mm=(3.7, 3.7),
                port_heights_mm=(14.0, 14.0),
                port_face=pf,
            )
        )
        planes = extract_coaxial_port_planes(model)
        assert len(planes) == 2
        p1 = planes[0]
        assert p1["axis"] == expected_axis and p1["sign"] == expected_sign
        # Verify Port1 outer plane sits flush on the model's outermost SMA face along port axis
        ax_i = {"X": 0, "Y": 1, "Z": 2}[expected_axis]
        assert abs(p1["center_mm"][ax_i] - model.bounding_box_min[ax_i]) < 0.05
        assert p1["coax_ext_len_mm"] > 0.5

        native = build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path=r"C:\tmp\test.step",
            project_path=r"C:\tmp\test.aedt",
            s2p_path=r"C:\tmp\test.s2p",
            status_path=r"C:\tmp\status.json",
            bbox_min_mm=model.bounding_box_min,
            bbox_max_mm=model.bounding_box_max,
            port_planes=planes,
        )
        ast.parse(native)
        assert "oEditor.Subtract(" in native
        assert "def safe_subtract(" in native
        assert "for idx, feed in enumerate(feed_solids):" in native
        assert "safe_subtract(feed, resonator_solids)" in native
        assert "safe_subtract(feed, feed_solids[:idx])" in native
        assert "for diel in ptfe_solids:" in native
        assert "for ext_diel in created_diel_solids:" in native
        assert "for metal in outer_metal_solids:" in native
        assert "safe_subtract('AirRegion', all_tools)" in native

    # H3 pairwise overlap coverage check: verify EVERY overlapping 3D solid pair across all tap styles,
    # cross-coupling styles (capacitive_probe, reversed_post, coupling_screw_window), and iris coupling screws
    for ts, cross_iris, cross_style, iris_screw in (
        ("direct_tap", (), "capacitive_probe", 0.0),
        ("capacitive_probe", (), "capacitive_probe", 0.0),
        ("inductive_loop", (), "capacitive_probe", 0.0),
        ("direct_tap", ((0, 3, 3.5),), "capacitive_probe", 0.0),
        ("direct_tap", ((0, 3, 5.0),), "reversed_post", 4.0),
        ("direct_tap", ((0, 3, 5.0),), "coupling_screw_window", 3.5),
    ):
        m = build_coaxial_cavity_model(
            CoaxialCavity3DParams(
                order=4,
                cavity_width_mm=24.0,
                cavity_height_mm=28.0,
                rod_diameter_mm=6.4,
                rod_lengths_mm=(23.0, 23.0, 23.0, 23.0),
                iris_widths_mm=(8.5, 7.2, 8.5),
                tap_heights_mm=(3.7, 3.7),
                port_heights_mm=(14.0, 14.0),
                tap_style=ts,
                cross_iris=cross_iris,
                cross_coupling_style=cross_style,
                iris_coupling_screw_depth_mm=iris_screw,
            )
        )
        names = [p.name for p in m.parts]
        housing_kw = ("wall", "floor", "lid", "cover", "iris", "housing")
        resonator_solids = [n for n in names if "post" in n.lower() or "resonator" in n.lower()]
        ptfe_solids = [
            n
            for n in names
            if n not in resonator_solids
            and "sleeve" not in n.lower()
            and "pin" not in n.lower()
            and any(k in n.lower() for k in ("teflon", "ptfe", "insulator", "bushing", "glass", "bead"))
        ]
        sleeve_solids = [
            n for n in names if n not in resonator_solids and n not in ptfe_solids and "sleeve" in n.lower()
        ]
        screw_solids = [
            n
            for n in names
            if n not in resonator_solids and n not in ptfe_solids and n not in sleeve_solids and "screw" in n.lower()
        ]
        feed_solids = [
            n
            for n in names
            if n not in resonator_solids
            and n not in ptfe_solids
            and n not in sleeve_solids
            and n not in screw_solids
            and not any(w in n.lower() for w in housing_kw)
            and any(k in n.lower() for k in ("pin", "tap", "probe", "loop"))
        ]
        outer_metal_solids = [
            n
            for n in names
            if n not in resonator_solids
            and n not in ptfe_solids
            and n not in sleeve_solids
            and n not in screw_solids
            and n not in feed_solids
        ]

        carved_pairs: set[frozenset[str]] = set()
        for idx, feed in enumerate(feed_solids):
            for r in resonator_solids:
                carved_pairs.add(frozenset((feed, r)))
            for prev_f in feed_solids[:idx]:
                carved_pairs.add(frozenset((feed, prev_f)))
        for diel in ptfe_solids:
            for f in feed_solids:
                carved_pairs.add(frozenset((diel, f)))
        for slv in sleeve_solids:
            for t in ptfe_solids + feed_solids:
                carved_pairs.add(frozenset((slv, t)))
        for metal in outer_metal_solids:
            for t in ptfe_solids + sleeve_solids + feed_solids + screw_solids:
                carved_pairs.add(frozenset((metal, t)))

        bbs = [(p.name, p.vertices.min(axis=0), p.vertices.max(axis=0)) for p in m.parts]
        for i in range(len(bbs)):
            for j in range(i + 1, len(bbs)):
                n1, a1, b1 = bbs[i]
                n2, a2, b2 = bbs[j]
                if all(min(b1[k], b2[k]) - max(a1[k], a2[k]) > 1e-4 for k in range(3)):
                    assert frozenset((n1, n2)) in carved_pairs, (
                        f"Uncarved overlap for tap_style={ts}, cross_style={cross_style}: {n1!r} <-> {n2!r}"
                    )

    # Full-fidelity 3D preview & STEP/DXF export for reversed_post and coupling_screw_window via HTTP API
    for cs in ("reversed_post", "coupling_screw_window"):
        req_payload = {
            "order": 4,
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 28.0,
            "rod_diameter_mm": 6.4,
            "rod_lengths_mm": [23.0, 23.0, 23.0, 23.0],
            "iris_widths_mm": [8.5, 7.2, 8.5],
            "iris_thickness_mm": 2.5,
            "iris_coupling_screw_depth_mm": 3.5,
            "tap_heights_mm": [3.7, 3.7],
            "port_heights_mm": [14.0, 14.0],
            "cross_iris": [[0, 3, 5.0]],
            "cross_coupling_style": cs,
        }
        r_prev = client.post("/api/v1/em/geometry/preview", json=req_payload)
        assert r_prev.status_code == 200, r_prev.text
        assert r_prev.json()["data"]["watertight"] is True
        r_step = client.post("/api/v1/em/geometry/export", json={**req_payload, "fmt": "step"})
        assert r_step.status_code == 200 and r_step.json()["data"]["bytes"] > 500
        r_dxf = client.post("/api/v1/em/geometry/export", json={**req_payload, "fmt": "dxf"})
        assert r_dxf.status_code == 200 and r_dxf.json()["data"]["bytes"] > 500

    # Fast native analytic HFSS builder: zero STEP import, exact analytic primitives, stepped tap clearance
    from bridge_em.solvers import extract_native_coax_hfss_spec

    for cs in ("capacitive_probe", "reversed_post", "coupling_screw_window", "inductive_iris"):
        p_native = CoaxialCavity3DParams(
            order=6,
            cavity_width_mm=20.0,
            cavity_height_mm=20.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=(16.5,) * 6,
            iris_widths_mm=(10.7, 9.3, 9.8, 9.3, 10.7),
            iris_thickness_mm=1.5,
            iris_coupling_screw_depth_mm=3.0,
            tap_heights_mm=(3.52, 3.52),
            port_heights_mm=(7.0, 7.0),
            post_cross_section="square",
            post_style="stepped_sir",
            cross_iris=((1, 4, 6.1),),
            cross_coupling_style=cs,
        )
        nspec = extract_native_coax_hfss_spec(p_native)
        assert nspec["layout"] == "u_folded"
        assert len(nspec["centers"]) == 6
        assert len(nspec["ports"]) == 2
        assert abs(nspec["ports"][0]["outer"][2] - 7.0) < 1e-3
        assert abs(nspec["ports"][0]["tap"][2] - 3.52) < 1e-3
        native_fast = build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=6,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="",
            project_path=r"C:\tmp\fast.aedt",
            s2p_path=r"C:\tmp\fast.s2p",
            status_path=r"C:\tmp\fast_status.json",
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(1.0, 1.0, 1.0),
            port_planes=[],
            native_coax_spec=nspec,
        )
        ast.parse(native_fast)
        assert "def build_native_coax(" in native_fast
        assert "def define_local_vars(" in native_fast
        assert "AnsoftHfss.HfssScriptInterface" in native_fast
        assert "'SaveRadFields:=', False" in native_fast
        assert "sub_parts('VacuumCavity'" in native_fast
        assert "sub_parts('HousingBlock'" in native_fast

    from bridge_em.solvers import build_hfss_update_variables_script

    upd_script = build_hfss_update_variables_script(
        variables={"rod_L1": "16.3000mm", "iris_w_1_2": "10.5000mm"},
        status_path=r"C:\tmp\upd_status.json",
        s2p_path=r"C:\tmp\upd.s2p",
        run_simulation=True,
    )
    ast.parse(upd_script)
    assert "AnsoftHfss.HfssScriptInterface" in upd_script
    assert ".SetVariableValue(" in upd_script
    assert "oDesign.Analyze(" in upd_script


def test_astra_native_hfss_geometry_parity():
    """Regressions for positive-axis ports, inline cross-couplings, inverted taps, and top-hat/screw parity."""
    from app.services.em_bridge_client import _ensure_project_root_on_path

    _ensure_project_root_on_path()
    from bridge_em.geometry_3d import (
        CoaxialCavity3DParams,
        _resolve_cross_coupling_screw_depth,
        _resolve_top_hat_diameter,
    )
    from bridge_em.solvers import build_universal_aedt_script, extract_native_coax_hfss_spec

    class _FakeBoundary:
        def __init__(self) -> None:
            self.ports: list[str] = []

        def AssignWavePort(self, args: list[object]) -> None:
            self.ports.append(str(args[0]))

    class _FakeDesign:
        def __init__(self) -> None:
            self.boundary = _FakeBoundary()
            self.vars: list[object] = []

        def ChangeProperty(self, payload: object) -> None:
            self.vars.append(payload)

        def SetVariableValue(self, k: str, v: str) -> None:
            self.vars.append((k, v))

        def GetModule(self, _name: str) -> _FakeBoundary:
            return self.boundary

    class _FakeEditor:
        def __init__(self) -> None:
            self.cylinders: list[dict[str, object]] = []
            self.boxes: list[dict[str, object]] = []
            self.subtracts: list[tuple[str, str]] = []

        @staticmethod
        def _kv(params: list[object]) -> dict[str, object]:
            out: dict[str, object] = {}
            for i in range(1, len(params) - 1, 2):
                out[str(params[i]).rstrip(":=")] = params[i + 1]
            return out

        def CreateCylinder(self, geom: list[object], attrs: list[object]) -> None:
            rec = self._kv(geom)
            rec["Name"] = self._kv(attrs).get("Name")
            self.cylinders.append(rec)

        def CreateBox(self, geom: list[object], attrs: list[object]) -> None:
            rec = self._kv(geom)
            rec["Name"] = self._kv(attrs).get("Name")
            self.boxes.append(rec)

        def CreateCircle(self, _geom: list[object], _attrs: list[object]) -> None:
            pass

        def Unite(self, _sel: list[object], _params: list[object]) -> None:
            pass

        def Subtract(self, sel: list[object], _params: list[object]) -> None:
            kv = self._kv(sel)
            self.subtracts.append((str(kv.get("Blank Parts", "")), str(kv.get("Tool Parts", ""))))

        def Rotate(self, _sel: list[object], _params: list[object]) -> None:
            pass

        def Move(self, _sel: list[object], _params: list[object]) -> None:
            pass

        def FitAll(self) -> None:
            pass

    def _run_build_native_coax(params: CoaxialCavity3DParams) -> tuple[dict[str, object], _FakeEditor]:
        spec = extract_native_coax_hfss_spec(params)
        script = build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=params.order,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="",
            project_path=r"C:\tmp\p.aedt",
            s2p_path=r"C:\tmp\p.s2p",
            status_path=r"C:\tmp\p_status.json",
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(1.0, 1.0, 1.0),
            port_planes=[],
            native_coax_spec=spec,
        )
        prefix = script.split("\ndef build_from_step(")[0]
        ns: dict[str, object] = {}
        exec(compile(prefix, "<native_hfss_script>", "exec"), ns)  # noqa: S102
        ns["write_status"] = lambda *_a, **_kw: None
        editor = _FakeEditor()
        design = _FakeDesign()
        ns["build_native_coax"](editor, design, spec)
        return spec, editor

    def _parse_numeric_mm(val: object) -> float | None:
        s = str(val).strip()
        if s.endswith("mm"):
            try:
                return float(s[:-2])
            except ValueError:
                return None
        return None

    # 1. [P1] Positive-axis side_wall (+Y), end_wall (+X), and bottom_floor (+X) ports must have positive heights
    for port_face, cross_iris in (
        ("side_wall", ((1, 4, 6.0),)),  # folded: Port1 is +Y
        ("end_wall", ()),  # inline: Port2 is +X
        ("bottom_floor", ()),  # inline: Port2 is +X offset
    ):
        for tap_style in ("direct_tap", "capacitive_probe", "inductive_loop"):
            order = 6 if cross_iris else 4
            p = CoaxialCavity3DParams(
                order=order,
                cavity_width_mm=20.0,
                cavity_height_mm=22.0,
                rod_diameter_mm=6.0,
                rod_lengths_mm=(16.0,) * order,
                iris_widths_mm=(8.5,) * (order - 1),
                tap_heights_mm=(4.0, 4.0),
                port_heights_mm=(8.0, 8.0),
                tap_style=tap_style,
                port_face=port_face,
                cross_iris=cross_iris,
            )
            spec, editor = _run_build_native_coax(p)
            assert editor.cylinders, "Expected cylinders to be emitted"
            for cyl in editor.cylinders:
                h_num = _parse_numeric_mm(cyl["Height"])
                if h_num is not None:
                    assert h_num > 0.0, f"Non-positive cylinder height for {port_face}/{tap_style}: {cyl}"
            for box in editor.boxes:
                for k in ("XSize", "YSize", "ZSize"):
                    d_num = _parse_numeric_mm(box[k])
                    if d_num is not None:
                        assert d_num > 0.0, f"Non-positive box {k} for {port_face}/{tap_style}: {box}"
            if port_face == "side_wall" and tap_style == "direct_tap":
                p1_ptfe = next(c for c in editor.cylinders if c["Name"] == "Port1_PTFE")
                assert abs(_parse_numeric_mm(p1_ptfe["YCenter"]) - spec["ports"][0]["inner"][1]) < 1e-3
                assert abs(_parse_numeric_mm(p1_ptfe["Height"]) - p.wall_thickness_mm) < 1e-3
            if port_face == "end_wall" and tap_style == "direct_tap":
                p2_ptfe = next(c for c in editor.cylinders if c["Name"] == "Port2_PTFE")
                assert abs(_parse_numeric_mm(p2_ptfe["XCenter"]) - spec["ports"][1]["inner"][0]) < 1e-3
                assert abs(_parse_numeric_mm(p2_ptfe["Height"]) - p.wall_thickness_mm) < 1e-3

    # 2. [P1] Inline cross-coupling geometry (flyover bridge & coupling_screw_window) must not be omitted
    # Use odd-order skip-3 cross pair (0, 3) which stays strictly inline (skip-2 triplets now route to cascaded_triplet)
    p_inline_cross = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.0,) * 5,
        iris_widths_mm=(8.0,) * 4,
        iris_coupling_screw_depth_mm=0.0,
        cross_iris=((0, 3, 5.0),),
        cross_coupling_style="coupling_screw_window",
    )
    spec_ic, editor_ic = _run_build_native_coax(p_inline_cross)
    assert spec_ic["layout"] == "inline"
    assert len(spec_ic["cross_bridges"]) == 1
    assert len(spec_ic["cross_screws"]) == 1
    assert abs(spec_ic["cross_screws"][0]["depth"] - _resolve_cross_coupling_screw_depth(p_inline_cross)) < 1e-4
    box_names_ic = {str(b["Name"]) for b in editor_ic.boxes}
    cyl_names_ic = {str(c["Name"]) for c in editor_ic.cylinders}
    assert "CrossBridge_1_4_1" in box_names_ic
    assert "CrossScrew_1_4" in cyl_names_ic
    assert any(blank == "VacuumCavity" and "CrossBridge_1_4_1" in tools for blank, tools in editor_ic.subtracts)
    assert any(blank == "HousingBlock" and "CrossBridge_1_4_1" in tools for blank, tools in editor_ic.subtracts)

    # Adjacent inline coupling_screw_window replaces main iris screw on wall 0 instead of duplicating
    p_adj_cross = CoaxialCavity3DParams(
        order=3,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.0, 16.0, 16.0),
        iris_widths_mm=(8.0, 8.0),
        iris_coupling_screw_depth_mm=3.0,
        cross_iris=((0, 1, 6.0),),
        cross_coupling_style="coupling_screw_window",
    )
    spec_adj, editor_adj = _run_build_native_coax(p_adj_cross)
    assert spec_adj["skip_main_iris_screws"] == [0]
    cyl_names_adj = {str(c["Name"]) for c in editor_adj.cylinders}
    assert "CrossScrew_1_2" in cyl_names_adj
    assert "IrisScrew_1_2" not in cyl_names_adj
    assert "IrisScrew_2_3" in cyl_names_adj

    # 3. [P1] Inverted output resonator tap height clamping must match geometry_3d.py (h=22, L=15, raw=20 -> 7.12 mm)
    p_inv = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(15.0, 15.0, 15.0, 15.0),
        iris_widths_mm=(8.0, 7.5, 8.0),
        tap_heights_mm=(4.0, 20.0),
        cross_iris=((0, 3, 5.0),),
        cross_coupling_style="reversed_post",
    )
    spec_inv = extract_native_coax_hfss_spec(p_inv)
    assert 3 in spec_inv["inverted_posts"]
    assert abs(spec_inv["ports"][1]["tap"][2] - 7.12) < 1e-3

    # 4. [P2] Top-hat diameter & cross-coupling screw depth must match reference geometry_3d.py formulas
    p_hat = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=12.0,
        rod_lengths_mm=(15.0, 15.0, 15.0, 15.0),
        iris_widths_mm=(8.0, 7.5, 8.0),
        post_style="top_hat_disk",
        top_hat_diameter_mm=None,
    )
    spec_hat = extract_native_coax_hfss_spec(p_hat)
    ref_hat = _resolve_top_hat_diameter(p_hat)
    assert ref_hat is not None
    assert abs(spec_hat["top_hat_diameter_mm"] - ref_hat) < 1e-4
    assert abs(spec_hat["top_hat_diameter_mm"] - 14.4) < 1e-4

    # Low-height coupling_screw_window parity (h=1.8 -> 0.25 mm; h=3.5 -> 2.0 mm)
    for ch_val, expected_d in ((1.8, 0.25), (3.5, 2.0), (22.0, 2.5)):
        p_cs = CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=20.0,
            cavity_height_mm=ch_val,
            rod_diameter_mm=6.0,
            rod_lengths_mm=(ch_val * 0.7,) * 4,
            iris_widths_mm=(8.0, 7.5, 8.0),
            tap_heights_mm=(ch_val * 0.3, ch_val * 0.3),
            iris_coupling_screw_depth_mm=0.0,
            cross_iris=((0, 3, 5.0),),
            cross_coupling_style="coupling_screw_window",
        )
        spec_cs = extract_native_coax_hfss_spec(p_cs)
        assert len(spec_cs["cross_screws"]) == 1
        assert abs(spec_cs["cross_screws"][0]["depth"] - _resolve_cross_coupling_screw_depth(p_cs)) < 1e-4
        assert abs(spec_cs["cross_screws"][0]["depth"] - expected_d) < 1e-4

    # 5. Parametric geometry expressions actually reference cav_h, iris_w_*, iris_screw_d, tap_h_*, port_h_*
    p_param = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.0,) * 4,
        iris_widths_mm=(8.5, 7.2, 8.5),
        iris_coupling_screw_depth_mm=2.8,
        tap_heights_mm=(4.0, 4.0),
        port_heights_mm=(8.0, 8.0),
    )
    _spec_p, editor_p = _run_build_native_coax(p_param)
    all_geom_exprs = " ".join(
        str(v) for rec in (*editor_p.cylinders, *editor_p.boxes) for v in rec.values()
    )
    for var_name in (
        "cav_h",
        "iris_screw_1_2",
        "iris_w_1_2",
        "rod_L1",
        "screw_depth_1",
        "tap_h_in",
        "tap_h_out",
        "port_h_in",
        "port_h_out",
    ):
        assert var_name in all_geom_exprs, f"Variable {var_name!r} not referenced in native HFSS geometry"

    # 6. Update-variables script fails fast on SetVariableValue error & accepts Solve() returning None or 0
    import tempfile
    from pathlib import Path

    from bridge_em.solvers import build_hfss_update_variables_script

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        lock_file = td_path / ".hfss_com.lock"
        status_file = td_path / "status.json"
        s2p_file = td_path / "out.s2p"
        upd_code = build_hfss_update_variables_script(
            variables={"rod_L1": "16.1000mm", "bad_var": "1.0mm"},
            status_path=str(status_file),
            s2p_path=str(s2p_file),
            run_simulation=True,
            com_lock_path=str(lock_file),
        )
        assert "acquire_com_lock" in upd_code
        assert "release_com_lock" in upd_code
        assert "solve_rc is False" in build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="",
            project_path=str(td_path / "a.aedt"),
            s2p_path=str(s2p_file),
            status_path=str(status_file),
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(1.0, 1.0, 1.0),
            port_planes=[],
            com_lock_path=str(lock_file),
        )
        assert "GetTopDesignList" in build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="",
            project_path=str(td_path / "b.aedt"),
            s2p_path=str(s2p_file),
            status_path=str(status_file),
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(1.0, 1.0, 1.0),
            port_planes=[],
            com_lock_path=str(lock_file),
        )
        # Verify acquire_com_lock enforces mutual exclusion and releases cleanly
        lock_prefix = upd_code.split("\ndef main():")[0]
        lock_ns: dict[str, object] = {}
        exec(compile(lock_prefix, "<com_lock_test>", "exec"), lock_ns)  # noqa: S102
        fp1 = lock_ns["acquire_com_lock"](str(lock_file), 1.0)
        try:
            failed_second = False
            try:
                lock_ns["acquire_com_lock"](str(lock_file), 0.3)
            except RuntimeError:
                failed_second = True
            assert failed_second, "Second acquire_com_lock should time out while first lock is held"
        finally:
            lock_ns["release_com_lock"](fp1)
        fp2 = lock_ns["acquire_com_lock"](str(lock_file), 1.0)
        lock_ns["release_com_lock"](fp2)

        # Verify immediate fail-fast + rollback on SetVariableValue failure and None return from Solve(['Setup1'])
        assert ".GetVariables()" in upd_code
        assert "reversed(applied)" in upd_code
        assert "if rc is False or (isinstance(rc, (int, float))" in upd_code

        # Execute update-variables main() against a mock win32com to verify fail-fast & rollback behavior
        import sys
        import types

        class _MockUpdateDesign:
            def __init__(self, *, fail_key: str | None = None, solve_rc: object = None) -> None:
                self.vars = {"rod_L1": "16.0mm", "bad_var": "2.0mm", "rod_L2": "16.0mm"}
                self.calls: list[tuple[str, str]] = []
                self.fail_key = fail_key
                self.solve_rc = solve_rc

            def GetVariables(self) -> list[str]:
                return list(self.vars.keys())

            def GetVariableValue(self, k: str) -> str:
                return self.vars[k]

            def SetVariableValue(self, k: str, v: str) -> None:
                self.calls.append((k, v))
                if k == self.fail_key:
                    raise ValueError("COM SetVariableValue rejected")
                self.vars[k] = v

            def GetName(self) -> str:
                return "MockDesign"

            def Solve(self, _setups: list[str]) -> object:
                return self.solve_rc

            def GetModule(self, _name: str) -> object:
                class _Sol:
                    @staticmethod
                    def ExportNetworkData(*args: object) -> None:
                        Path(str(args[3])).write_text("! mock s2p\n", encoding="utf-8")

                return _Sol()

        def _run_update_main(code_str: str, design_obj: _MockUpdateDesign) -> None:
            fake_mod = types.ModuleType("win32com.client")

            class _Proj:
                def GetActiveDesign(self) -> _MockUpdateDesign:
                    return design_obj

                def SetActiveDesign(self, _n: str) -> _MockUpdateDesign:
                    return design_obj

            class _Desk:
                def GetActiveProject(self) -> _Proj:
                    return _Proj()

            class _App:
                def GetAppDesktop(self) -> _Desk:
                    return _Desk()

            fake_mod.Dispatch = lambda _pid: _App()  # type: ignore[attr-defined]
            fake_pkg = types.ModuleType("win32com")
            fake_pkg.client = fake_mod  # type: ignore[attr-defined]
            old_pkg = sys.modules.get("win32com")
            old_client = sys.modules.get("win32com.client")
            sys.modules["win32com"] = fake_pkg
            sys.modules["win32com.client"] = fake_mod
            try:
                body = code_str.split("\n_COM_LOCK_FP = None")[0]
                ns_u: dict[str, object] = {}
                exec(compile(body, "<upd_test>", "exec"), ns_u)  # noqa: S102
                ns_u["main"]()
            finally:
                if old_pkg is None:
                    sys.modules.pop("win32com", None)
                else:
                    sys.modules["win32com"] = old_pkg
                if old_client is None:
                    sys.modules.pop("win32com.client", None)
                else:
                    sys.modules["win32com.client"] = old_client

        # (a) Fail-fast on bad_var: stops before rod_L2 and rolls back rod_L1 to 16.0mm
        upd_fail_code = build_hfss_update_variables_script(
            variables={"rod_L1": "16.5mm", "bad_var": "999mm", "rod_L2": "16.5mm"},
            status_path=str(status_file),
            s2p_path=str(s2p_file),
            run_simulation=False,
            com_lock_path=str(lock_file),
        )
        d_fail = _MockUpdateDesign(fail_key="bad_var")
        raised_fail = False
        try:
            _run_update_main(upd_fail_code, d_fail)
        except RuntimeError:
            raised_fail = True
        assert raised_fail
        assert d_fail.vars["rod_L1"] == "16.0mm"
        assert d_fail.vars["rod_L2"] == "16.0mm"
        assert ("rod_L2", "16.5mm") not in d_fail.calls

        # (b) Solve() returning None succeeds and exports S2P
        upd_ok_code = build_hfss_update_variables_script(
            variables={"rod_L1": "16.2mm"},
            status_path=str(status_file),
            s2p_path=str(s2p_file),
            run_simulation=True,
            com_lock_path=str(lock_file),
        )
        d_ok = _MockUpdateDesign(solve_rc=None)
        _run_update_main(upd_ok_code, d_ok)
        assert d_ok.vars["rod_L1"] == "16.2mm"
        assert s2p_file.is_file() and s2p_file.stat().st_size > 0


def test_half_symmetry_hfss_even_odd_pipeline():
    """Verify half-model mirror symmetry validation, ACIS half construction, Perfect H/E, and Even/Odd S2P synthesis."""
    import math
    import sys
    import tempfile
    import types
    from pathlib import Path

    from app.services.em_bridge_client import _ensure_project_root_on_path

    _ensure_project_root_on_path()
    from bridge_em.geometry_3d import CoaxialCavity3DParams
    from bridge_em.solvers import (
        build_hfss_update_variables_script,
        build_universal_aedt_script,
        check_coax_half_symmetry,
        combine_even_odd_s1p_to_s2p,
        extract_native_coax_hfss_spec,
    )

    # 1. Eligibility checks: symmetric 6-pole U-folded CQ passes; reversed_post (1,4) & asymmetric designs rejected
    p_sym_cq = CoaxialCavity3DParams(
        order=6,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.20, 16.20, 16.22, 16.22, 16.20, 16.20),
        iris_widths_mm=(10.7, 9.5, 10.0, 9.5, 10.7),
        iris_thickness_mm=2.0,
        iris_coupling_screw_depth_mm=2.5,
        tap_heights_mm=(5.2, 5.2),
        port_heights_mm=(7.0, 7.0),
        post_cross_section="square",
        post_style="stepped_sir",
        cross_iris=((1, 4, 6.6),),
        cross_coupling_style="inductive_iris",
    )
    ok, _ = check_coax_half_symmetry(p_sym_cq)
    assert ok is True

    p_rev_cq = CoaxialCavity3DParams(
        order=6,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.2,) * 6,
        iris_widths_mm=(10.7, 9.5, 10.0, 9.5, 10.7),
        cross_iris=((1, 4, 6.6),),
        cross_coupling_style="reversed_post",
    )
    ok_rev, reason_rev = check_coax_half_symmetry(p_rev_cq)
    assert ok_rev is False and "reversed_post" in reason_rev

    p_asym_cross = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.0,) * 4,
        iris_widths_mm=(8.5, 7.5, 8.5),
        cross_iris=((0, 2, 5.0),),
    )
    ok_ac, _ = check_coax_half_symmetry(p_asym_cross)
    assert ok_ac is False

    # 2. Half-model spec extraction for U-folded (Y>=0) and odd inline (X<=0)
    spec_half_u = extract_native_coax_hfss_spec(p_sym_cq, half_symmetry=True)
    assert spec_half_u["half_symmetry"] is True
    assert spec_half_u["symmetry_plane"] == "ZX"
    assert spec_half_u["symmetry_axis"] == "Y"
    assert spec_half_u["keep_side"] == "PositiveOnly"
    assert len(spec_half_u["centers"]) == 3
    assert len(spec_half_u["ports"]) == 1 and spec_half_u["ports"][0]["name"] == "Port1"
    assert len(spec_half_u["main_irises"]) == 3
    assert spec_half_u["main_irises"][2]["on_sym_plane"] is True
    assert abs(spec_half_u["main_irises"][2]["y0"]) < 1e-6
    assert abs(spec_half_u["open_cross_irises"][0]["y0"]) < 1e-6

    p_odd_inline = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.0, 16.1, 16.2, 16.1, 16.0),
        iris_widths_mm=(9.0, 8.0, 8.0, 9.0),
        tap_heights_mm=(4.5, 4.5),
        cross_iris=(),
    )
    spec_half_odd_long = extract_native_coax_hfss_spec(p_odd_inline, half_symmetry=True)
    assert spec_half_odd_long["half_symmetry"] is True
    assert spec_half_odd_long["symmetry_mode"] == "longitudinal_h"
    assert spec_half_odd_long["symmetry_plane"] == "ZX"
    assert spec_half_odd_long["symmetry_axis"] == "Y"
    assert spec_half_odd_long["keep_side"] == "PositiveOnly"
    assert len(spec_half_odd_long["centers"]) == 5
    assert len(spec_half_odd_long["main_irises"]) == 4
    assert len(spec_half_odd_long["ports"]) == 2

    spec_half_odd = extract_native_coax_hfss_spec(p_odd_inline, half_symmetry=True, symmetry_mode="even_odd")
    assert spec_half_odd["half_symmetry"] is True
    assert spec_half_odd["symmetry_mode"] == "even_odd"
    assert spec_half_odd["symmetry_plane"] == "YZ"
    assert spec_half_odd["symmetry_axis"] == "X"
    assert spec_half_odd["keep_side"] == "NegativeOnly"
    assert len(spec_half_odd["centers"]) == 3
    assert len(spec_half_odd["main_irises"]) == 2
    assert abs(spec_half_odd["centers"][2][0]) < 1e-6

    # 3. Mock-COM execution of build_native_coax on Even_H and Odd_E verifies Perfect H / Perfect E & Split
    class _SymBoundary:
        def __init__(self) -> None:
            self.wave_ports: list[str] = []
            self.perfect_h: list[list[int]] = []
            self.perfect_e: list[list[int]] = []

        def AssignWavePort(self, args: list[object]) -> None:
            self.wave_ports.append(str(args[0]))

        def AssignPerfectH(self, args: list[object]) -> None:
            self.perfect_h.append(list(args[2]))  # type: ignore[arg-type]

        def AssignPerfectE(self, args: list[object]) -> None:
            self.perfect_e.append(list(args[2]))  # type: ignore[arg-type]

    class _SymDesign:
        def __init__(self) -> None:
            self.boundary = _SymBoundary()

        def ChangeProperty(self, _payload: object) -> None:
            pass

        def SetVariableValue(self, _k: str, _v: str) -> None:
            pass

        def GetModule(self, _name: str) -> _SymBoundary:
            return self.boundary

    class _SymEditor:
        def __init__(self, sym_axis: str) -> None:
            self.sym_axis = sym_axis
            self.boxes: list[dict[str, object]] = []
            self.splits: list[str] = []

        @staticmethod
        def _kv(params: list[object]) -> dict[str, object]:
            return {str(params[i]).rstrip(":="): params[i + 1] for i in range(1, len(params) - 1, 2)}

        def CreateBox(self, geom: list[object], attrs: list[object]) -> None:
            rec = self._kv(geom)
            rec["Name"] = self._kv(attrs).get("Name")
            self.boxes.append(rec)

        def CreateCylinder(self, _geom: list[object], _attrs: list[object]) -> None:
            pass

        def CreateCircle(self, _geom: list[object], _attrs: list[object]) -> None:
            pass

        def Unite(self, _sel: list[object], _params: list[object]) -> None:
            pass

        def Subtract(self, _sel: list[object], _params: list[object]) -> None:
            pass

        def Split(self, sel: list[object], _params: list[object]) -> None:
            self.splits.append(str(self._kv(sel).get("Selections", "")))

        def GetFaceIDs(self, obj_name: str) -> list[int]:
            return [101, 102] if obj_name == "VacuumCavity" else []

        def GetFaceCenter(self, fid: int) -> list[float]:
            if fid == 101:
                return [22.0, 0.0, 10.0] if self.sym_axis == "Y" else [0.0, 0.0, 10.0]
            return [22.0, 11.0, 10.0] if self.sym_axis == "Y" else [-11.0, 0.0, 10.0]

        def FitAll(self) -> None:
            pass

    for test_spec in (spec_half_u, spec_half_odd):
        script = build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=int(test_spec["order"]),
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="",
            project_path=r"C:\tmp\half.aedt",
            s2p_path=r"C:\tmp\half.s2p",
            status_path=r"C:\tmp\half_status.json",
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(1.0, 1.0, 1.0),
            port_planes=[],
            native_coax_spec=test_spec,
        )
        ast.parse(script)
        prefix = script.split("\ndef build_from_step(")[0]
        ns: dict[str, object] = {}
        exec(compile(prefix, "<half_script>", "exec"), ns)  # noqa: S102
        ns["write_status"] = lambda *_a, **_kw: None

        ed_e = _SymEditor(str(test_spec["symmetry_axis"]))
        des_e = _SymDesign()
        ports_e = ns["build_native_coax"](ed_e, des_e, test_spec, sym_mode="even_h")
        assert ports_e == ["Port1"]
        assert des_e.boundary.perfect_h == [[101]]
        assert des_e.boundary.perfect_e == []

        ed_o = _SymEditor(str(test_spec["symmetry_axis"]))
        des_o = _SymDesign()
        ns["build_native_coax"](ed_o, des_o, test_spec, sym_mode="odd_e")
        assert des_o.boundary.perfect_e == [[101]]
        assert des_o.boundary.perfect_h == []

        hb = next(b for b in ed_e.boxes if b["Name"] == "HousingBlock")
        if test_spec["symmetry_axis"] == "Y":
            assert hb["YPosition"] == "0.0000mm"
            assert hb["YSize"] == f"{float(test_spec['outer_y']):.4f}mm"
            assert "IrisScrew_3_4" in ed_e.splits
        else:
            assert hb["XSize"] == f"{float(test_spec['outer_x']):.4f}mm"
            assert "Resonator_3" in ed_e.splits

    # 4. Exact Even/Odd Touchstone .s1p -> .s2p superposition & passivity check
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ev_p = td_p / "even.s1p"
        od_p = td_p / "odd.s1p"
        out_p = td_p / "combined.s2p"
        # Use MA format in MHz for even, DB format in GHz for odd to exercise full parser
        ev_p.write_text("# MHz S MA R 50\n2400.0 1.0 60.0\n2450.0 1.0 -30.0\n", encoding="utf-8")
        od_p.write_text("# GHz S DB R 50\n2.400 0.0 -120.0\n2.450 0.0 90.0\n", encoding="utf-8")
        n_pts = combine_even_odd_s1p_to_s2p(ev_p, od_p, out_p)
        assert n_pts == 2
        data_lines = [
            ln.strip()
            for ln in out_p.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith(("!", "#"))
        ]
        assert len(data_lines) == 2
        row0 = [float(x) for x in data_lines[0].split()]
        assert abs(row0[0] - 2.4) < 1e-6
        # At 2.4 GHz: Gamma_e = e^{j60}, Gamma_o = e^{-j120} = -Gamma_e => S11 = 0, |S21| = 1!
        s11_0 = complex(row0[1], row0[2])
        s21_0 = complex(row0[3], row0[4])
        assert abs(s11_0) < 1e-6
        assert abs(abs(s21_0) - 1.0) < 1e-6
        row1 = [float(x) for x in data_lines[1].split()]
        s11_1 = complex(row1[1], row1[2])
        s21_1 = complex(row1[3], row1[4])
        assert abs((abs(s11_1) ** 2 + abs(s21_1) ** 2) - 1.0) < 1e-6
        assert abs(math.hypot(s11_1.real, s11_1.imag) - math.sqrt(0.25)) < 1e-6

        # 5. Dual-design atomic rollback & Even/Odd solve in update-variables script
        class _HalfMockDesign:
            def __init__(
                self,
                name: str,
                *,
                fail_on: str | None = None,
                phase_deg: float = 0.0,
                solve_rc: int = 0,
            ) -> None:
                self.name = name
                self.vars = {"rod_L1": "16.0mm", "screw_depth_1": "1.3mm"}
                self.fail_on = fail_on
                self.phase_deg = phase_deg
                self.solve_rc = solve_rc

            def GetVariables(self) -> list[str]:
                return list(self.vars.keys())

            def GetVariableValue(self, k: str) -> str:
                return self.vars[k]

            def SetVariableValue(self, k: str, v: str) -> None:
                if k == self.fail_on:
                    raise ValueError(f"Rejected {k} on {self.name}")
                self.vars[k] = v

            def GetName(self) -> str:
                return self.name

            def Solve(self, _setups: list[str]) -> int:
                return self.solve_rc

            def GetModule(self, _name: str) -> object:
                ph = self.phase_deg

                class _Sol:
                    @staticmethod
                    def ExportNetworkData(*args: object) -> None:
                        Path(str(args[3])).write_text(
                            f"# GHz S MA R 50\n2.400 1.0 {ph}\n",
                            encoding="utf-8",
                        )

                return _Sol()

        def _exec_dual_update(
            even_d: _HalfMockDesign, odd_d: _HalfMockDesign, *, run_sim: bool
        ) -> Path:
            st_f = td_p / "dual_status.json"
            s2p_f = td_p / "dual_out.s2p"
            code = build_hfss_update_variables_script(
                variables={"rod_L1": "16.8mm", "screw_depth_1": "2.1mm"},
                status_path=str(st_f),
                s2p_path=str(s2p_f),
                design_name=even_d.name,
                odd_design_name=odd_d.name,
                run_simulation=run_sim,
                com_lock_path=str(td_p / ".lock"),
            )
            ast.parse(code)
            designs = {even_d.name: even_d, odd_d.name: odd_d}
            fake_mod = types.ModuleType("win32com.client")

            class _Proj:
                def SetActiveDesign(self, n: str) -> _HalfMockDesign | None:
                    return designs.get(n)

                def GetActiveDesign(self) -> _HalfMockDesign:
                    return even_d

            class _Desk:
                def GetActiveProject(self) -> _Proj:
                    return _Proj()

            class _App:
                def GetAppDesktop(self) -> _Desk:
                    return _Desk()

            fake_mod.Dispatch = lambda _pid: _App()  # type: ignore[attr-defined]
            fake_pkg = types.ModuleType("win32com")
            fake_pkg.client = fake_mod  # type: ignore[attr-defined]
            old_pkg, old_cli = sys.modules.get("win32com"), sys.modules.get("win32com.client")
            sys.modules["win32com"] = fake_pkg
            sys.modules["win32com.client"] = fake_mod
            try:
                body = code.split("\n_COM_LOCK_FP = None")[0]
                ns_d: dict[str, object] = {}
                exec(compile(body, "<dual_upd>", "exec"), ns_d)  # noqa: S102
                ns_d["main"]()
            finally:
                if old_pkg is None:
                    sys.modules.pop("win32com", None)
                else:
                    sys.modules["win32com"] = old_pkg
                if old_cli is None:
                    sys.modules.pop("win32com.client", None)
                else:
                    sys.modules["win32com.client"] = old_cli
            return s2p_f

        # Rollback across BOTH Even_H and Odd_E when Odd_E fails mid-update
        ev_rb = _HalfMockDesign("Filter_Even_H")
        od_rb = _HalfMockDesign("Filter_Odd_E", fail_on="screw_depth_1")
        rb_raised = False
        try:
            _exec_dual_update(ev_rb, od_rb, run_sim=False)
        except RuntimeError:
            rb_raised = True
        assert rb_raised
        assert ev_rb.vars == {"rod_L1": "16.0mm", "screw_depth_1": "1.3mm"}
        assert od_rb.vars == {"rod_L1": "16.0mm", "screw_depth_1": "1.3mm"}

        # Rollback across BOTH Even_H and Odd_E when Odd_E Solve() fails after variable update
        ev_solve_rb = _HalfMockDesign("Filter_Even_H", phase_deg=0.0, solve_rc=0)
        od_solve_rb = _HalfMockDesign("Filter_Odd_E", phase_deg=180.0, solve_rc=-1)
        solve_rb_raised = False
        try:
            _exec_dual_update(ev_solve_rb, od_solve_rb, run_sim=True)
        except RuntimeError:
            solve_rb_raised = True
        assert solve_rb_raised
        assert ev_solve_rb.vars == {"rod_L1": "16.0mm", "screw_depth_1": "1.3mm"}
        assert od_solve_rb.vars == {"rod_L1": "16.0mm", "screw_depth_1": "1.3mm"}

        # Happy path: updates BOTH and synthesizes combined 2-port S2P
        ev_ok = _HalfMockDesign("Filter_Even_H", phase_deg=0.0)
        od_ok = _HalfMockDesign("Filter_Odd_E", phase_deg=180.0)
        s2p_out = _exec_dual_update(ev_ok, od_ok, run_sim=True)
        assert ev_ok.vars["rod_L1"] == "16.8mm" and od_ok.vars["rod_L1"] == "16.8mm"
        assert s2p_out.is_file() and s2p_out.stat().st_size > 0
        out_rows = [
            ln.strip()
            for ln in s2p_out.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith(("!", "#"))
        ]
        vals = [float(x) for x in out_rows[0].split()]
        assert abs(complex(vals[1], vals[2])) < 1e-6  # S11 = 0
        assert abs(abs(complex(vals[3], vals[4])) - 1.0) < 1e-6  # |S21| = 1

        # 6. End-to-end launch_local_hfss_job wiring test (verifies native_coax_spec reaches auto_hfss_run.py)
        import bridge_em.solvers as solvers_mod

        fake_exe = td_p / "ansysedt.exe"
        fake_exe.write_text("", encoding="utf-8")

        class _FakeProc:
            pid = 42424

        orig_popen = solvers_mod.subprocess.Popen
        orig_running = solvers_mod.is_aedt_running
        solvers_mod.subprocess.Popen = lambda *_a, **_kw: _FakeProc()  # type: ignore[assignment]
        solvers_mod.is_aedt_running = lambda: False  # type: ignore[assignment]
        try:
            job_meta = solvers_mod.launch_local_hfss_job(
                model=None,
                step_content="",
                filter_kind="coaxial_cavity",
                order=6,
                center_freq_mhz=2400.0,
                bandwidth_mhz=100.0,
                aedt_exe_path=str(fake_exe),
                exports_root=td_p / "jobs",
                native_coax_spec=spec_half_u,
            )
        finally:
            solvers_mod.subprocess.Popen = orig_popen  # type: ignore[assignment]
            solvers_mod.is_aedt_running = orig_running  # type: ignore[assignment]

        assert job_meta["half_symmetry"] is True
        assert str(job_meta["design_name"]).endswith("_Even_H")
        assert str(job_meta["odd_design_name"]).endswith("_Odd_E")
        written_script = Path(str(job_meta["script_path"])).read_text(encoding="utf-8")
        assert '"half_symmetry": true' in written_script
        assert '"symmetry_plane": "ZX"' in written_script


def test_hfss_pull_s2p_script_and_latest_s2p_endpoint():
    """Verify 1-click HFSS S2P pull script generation and latest-s2p discovery + API endpoint."""
    import ast
    import os
    import tempfile
    import time
    from pathlib import Path

    from app.services import em_bridge_client

    em_bridge_client._ensure_project_root_on_path()
    import bridge_em.solvers as solvers_mod

    build_hfss_pull_s2p_script = solvers_mod.build_hfss_pull_s2p_script
    get_latest_hfss_s2p = solvers_mod.get_latest_hfss_s2p

    # 1. Verify pull script syntax & key COM/Even-Odd capabilities
    script = build_hfss_pull_s2p_script(
        s2p_path=r"C:\tmp\pulled.s2p",
        status_path=r"C:\tmp\pull_status.json",
        design_name="Filter_Even_H",
        odd_design_name="Filter_Odd_E",
        com_prog_id="Ansoft.ElectronicsDesktop.2023.2",
        com_lock_path=r"C:\tmp\.hfss_com.lock",
    )
    ast.parse(script)
    assert "Ansoft.ElectronicsDesktop.2023.2" in script
    assert "AnsoftHfss.HfssScriptInterface" in script
    assert "ExportNetworkData" in script
    assert "_Even_H" in script and "_Odd_E" in script

    # 2. Verify get_latest_hfss_s2p picks newest non-empty .s2p by mtime
    sample_s2p_old = "# GHZ S RI R 50\n2.400 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0\n"
    sample_s2p_new = "# GHZ S RI R 50\n2.400 0.02 0.0 0.98 0.0 0.98 0.0 0.02 0.0\n"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        raised_empty = False
        try:
            get_latest_hfss_s2p(exports_root=root)
        except ValueError:
            raised_empty = True
        assert raised_empty

        job_old = root / "hfss_job_old"
        job_new = root / "hfss_job_new"
        job_empty = root / "hfss_job_empty"
        job_old.mkdir()
        job_new.mkdir()
        job_empty.mkdir()

        f_old = job_old / "filter_old.s2p"
        f_new = job_new / "filter_new.s2p"
        f_empty = job_empty / "empty.s2p"

        f_old.write_text(sample_s2p_old, encoding="utf-8")
        f_new.write_text(sample_s2p_new, encoding="utf-8")
        f_empty.write_text("   \n", encoding="utf-8")

        now = time.time()
        os.utime(f_old, (now - 120, now - 120))
        os.utime(f_new, (now - 10, now - 10))
        os.utime(f_empty, (now, now))

        latest = get_latest_hfss_s2p(exports_root=root)
        assert latest["filename"] == "filter_new.s2p"
        assert latest["s2p_text"] == sample_s2p_new
        assert latest["source"] == "latest_job"

        # 3. Verify GET /api/v1/em/hfss/latest-s2p FastAPI route
        client = TestClient(app)
        orig_fn = solvers_mod.get_latest_hfss_s2p
        try:
            solvers_mod.get_latest_hfss_s2p = lambda exports_root=None: orig_fn(exports_root=root)  # type: ignore[assignment]
            resp = client.get("/api/v1/em/hfss/latest-s2p")
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["ok"] is True
            assert body["data"]["filename"] == "filter_new.s2p"
            assert body["data"]["s2p_text"] == sample_s2p_new

            empty_root = root / "none_here"
            empty_root.mkdir()
            solvers_mod.get_latest_hfss_s2p = lambda exports_root=None: orig_fn(exports_root=empty_root)  # type: ignore[assignment]
            resp_404 = client.get("/api/v1/em/hfss/latest-s2p")
            assert resp_404.status_code == 404
        finally:
            solvers_mod.get_latest_hfss_s2p = orig_fn  # type: ignore[assignment]

        # 4. Execute build_hfss_pull_s2p_script against a mock COM project with _Even_H / _Odd_E
        #    without passing explicit design names -> must auto-detect & combine into 2-port S2P
        import json as _json
        import sys as _sys
        import types as _types

        auto_s2p = root / "auto_pulled.s2p"
        auto_status = root / "auto_status.json"
        auto_script = build_hfss_pull_s2p_script(
            s2p_path=str(auto_s2p),
            status_path=str(auto_status),
            design_name=None,
            odd_design_name=None,
            com_prog_id="Ansoft.ElectronicsDesktop.2023.2",
            com_lock_path="",
        )

        class _MockPullDesign:
            def __init__(self, name: str, s11_re: float) -> None:
                self._name = name
                self._s11_re = s11_re
                self.exported_calls: list[tuple[str, list[str]]] = []

            def GetName(self) -> str:
                return self._name

            def GetNominalVariation(self) -> str:
                return "rod_L1='22mm'"

            def GetModule(self, _mod: str):
                s11_re = self._s11_re
                calls = self.exported_calls

                class _Mod:
                    def GetSetups(self):
                        return ["Setup1", "Setup2"]

                    def GetSweeps(self, setup: str):
                        return ["Sweep1"] if setup == "Setup1" else ["SweepSolved"]

                    def GetAvailableVariations(self, label: str):
                        # Setup1:Sweep1 is invalidated/unsolved; Setup2:SweepSolved has nominal variation
                        if "Setup2" in label:
                            return ["rod_L1='22mm'"]
                        return []

                    def ExportNetworkData(self, var_str, sols, _fmt, out_path, *_rest):
                        calls.append((var_str, list(sols)))
                        if "Setup2" not in sols[0] or var_str != "rod_L1='22mm'":
                            raise RuntimeError("Solution data is not available.")
                        Path(out_path).write_text(
                            f"# GHZ S RI R 50\n2.400 {s11_re:.6f} 0.0\n",
                            encoding="utf-8",
                        )

                return _Mod()

        ev_des = _MockPullDesign("CavFilter_Even_H", 1.0)
        od_des = _MockPullDesign("CavFilter_Odd_E", -1.0)

        class _MockProject:
            def GetActiveDesign(self):
                return ev_des

            def GetTopDesignList(self):
                return ["CavFilter_Even_H", "CavFilter_Odd_E"]

            def SetActiveDesign(self, name: str):
                return ev_des if name == "CavFilter_Even_H" else od_des

        class _MockDesktop:
            def GetActiveProject(self):
                return _MockProject()

        class _MockApp:
            def GetAppDesktop(self):
                return _MockDesktop()

        fake_win32 = _types.ModuleType("win32com")
        fake_win32_client = _types.ModuleType("win32com.client")
        fake_win32_client.Dispatch = lambda _prog: _MockApp()  # type: ignore[attr-defined]
        fake_win32.client = fake_win32_client  # type: ignore[attr-defined]
        orig_w32 = _sys.modules.get("win32com")
        orig_w32c = _sys.modules.get("win32com.client")
        _sys.modules["win32com"] = fake_win32
        _sys.modules["win32com.client"] = fake_win32_client
        try:
            exec(compile(auto_script, "<pull_s2p_auto_test>", "exec"), {})  # noqa: S102
        finally:
            if orig_w32 is None:
                _sys.modules.pop("win32com", None)
            else:
                _sys.modules["win32com"] = orig_w32
            if orig_w32c is None:
                _sys.modules.pop("win32com.client", None)
            else:
                _sys.modules["win32com.client"] = orig_w32c

        status_data = _json.loads(auto_status.read_text(encoding="utf-8"))
        assert status_data["stage"] == "completed"
        assert status_data["half_symmetry"] is True
        assert status_data["design_name"] == "CavFilter_Even_H"
        assert status_data["odd_design_name"] == "CavFilter_Odd_E"
        assert status_data["setup_sweep"] == "Setup2 : SweepSolved"
        assert ev_des.exported_calls == [("rod_L1='22mm'", ["Setup2 : SweepSolved"])]
        assert auto_s2p.is_file() and auto_s2p.stat().st_size > 32

        # 5. Verify subprocess.TimeoutExpired in pull_local_hfss_s2p translates to HTTP 422 (not 500)
        import subprocess as _sub

        orig_run = solvers_mod.subprocess.run
        orig_running = solvers_mod.is_aedt_running
        orig_find_py = solvers_mod.find_aedt_python
        fake_exe = root / "ansysedt.exe"
        fake_exe.write_text("", encoding="utf-8")
        try:
            solvers_mod.is_aedt_running = lambda: True  # type: ignore[assignment]
            solvers_mod.find_aedt_python = lambda _p: fake_exe  # type: ignore[assignment]

            def _raise_timeout(*_a, **_kw):
                raise _sub.TimeoutExpired(cmd="aedt_py", timeout=45)

            solvers_mod.subprocess.run = _raise_timeout  # type: ignore[assignment]
            resp_to = client.post(
                "/api/v1/em/hfss/pull-s2p",
                json={"aedt_exe_path": str(fake_exe)},
            )
            assert resp_to.status_code == 422
            assert "超时" in resp_to.json()["detail"]
        finally:
            solvers_mod.subprocess.run = orig_run  # type: ignore[assignment]
            solvers_mod.is_aedt_running = orig_running  # type: ignore[assignment]
            solvers_mod.find_aedt_python = orig_find_py  # type: ignore[assignment]


def test_stepped_sir_honors_explicit_upper_step_height():
    """Verify stepped_sir honors explicit top_hat_thickness_mm (e.g. 3 mm on 16.5 mm rod) in 3D, HFSS, and physics."""
    from app.services import em_bridge_client

    em_bridge_client._ensure_project_root_on_path()
    from bridge_em.geometry_3d import CoaxialCavity3DParams, build_coaxial_cavity_model
    from bridge_em.solvers import build_universal_aedt_script, extract_native_coax_hfss_spec

    # 1. 3D CAD geometry: square SIR with rod_length=16.5 mm and upper step height=3.0 mm
    params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.5, 16.5, 16.5, 16.5),
        iris_widths_mm=(8.0, 7.2, 8.0),
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=11.0,
        top_hat_thickness_mm=3.0,
    )
    model = build_coaxial_cavity_model(params)
    sir_part = next(p for p in model.parts if p.id == "resonator_1_sir_step")
    z_min, z_max = sir_part.bounds_mm[0][2], sir_part.bounds_mm[1][2]
    assert abs((z_max - z_min) - 3.0) < 1e-3, f"Expected 3.0 mm SIR upper step, got {z_max - z_min}"
    assert abs(z_min - 13.5) < 1e-3, f"Expected SIR step to start at z=13.5 mm, got {z_min}"

    # 2. Native HFSS script honors hat_t instead of hardcoded 0.58/0.42
    native_spec = extract_native_coax_hfss_spec(params)
    script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path=r"C:\tmp\sir.step",
        project_path=r"C:\tmp\sir.aedt",
        s2p_path=r"C:\tmp\sir.s2p",
        status_path=r"C:\tmp\sir_status.json",
        bbox_min_mm=model.bounding_box_min,
        bbox_max_mm=model.bounding_box_max,
        port_planes=[],
        native_coax_spec=native_spec,
    )
    assert "0.42*" not in script
    assert "'%s - hat_t' % v_rl" in script
    assert "'hat_t'" in script
    assert "'hat_t + 0.1mm'" in script
    assert "'rod_d'" in script
    assert "'hat_d'" in script
    assert "('bore_d', mm(bore_d))" in script
    assert "'0.5 * min(bore_d, rod_d - 0.5mm)'" in script

    # 3. Physics unit-sim responds monotonically to stepped_sir upper height (3 mm vs 8 mm)
    client = TestClient(app)
    r_thin = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 20.0,
            "inner_diameter_mm": 6.0,
            "rod_length_mm": 16.5,
            "cavity_height_mm": 20.0,
            "post_cross_section": "square",
            "post_style": "stepped_sir",
            "top_hat_diameter_mm": 11.0,
            "top_hat_thickness_mm": 3.0,
        },
    )
    r_thick = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 20.0,
            "inner_diameter_mm": 6.0,
            "rod_length_mm": 16.5,
            "cavity_height_mm": 20.0,
            "post_cross_section": "square",
            "post_style": "stepped_sir",
            "top_hat_diameter_mm": 11.0,
            "top_hat_thickness_mm": 8.0,
        },
    )
    assert r_thin.status_code == 200 and r_thick.status_code == 200
    assert r_thick.json()["data"]["f_res_mhz"] < r_thin.json()["data"]["f_res_mhz"]


def test_hfss_sync_and_solve_uses_analyze_without_solve_method():
    """Regression: AEDT v261 COM oDesign exposes Analyze(setup), NOT Solve(['Setup1'])."""
    import sys
    import tempfile
    import types
    from pathlib import Path

    from app.services import em_bridge_client

    em_bridge_client._ensure_project_root_on_path()
    from bridge_em.solvers import build_hfss_update_variables_script, build_universal_aedt_script

    class _Aedt261Design:
        """Realistic AEDT v261 COM mock: has Analyze(setup_name), deliberately NO Solve()."""

        def __init__(self) -> None:
            self.vars = {
                "cav_h": "20.0000mm",
                "rod_d": "6.0000mm",
                "hat_d": "11.0000mm",
                "hat_t": "6.9300mm",
                "rod_L1": "16.5000mm",
            }
            self.analyzed_setups: list[str] = []

        def GetVariables(self) -> list[str]:
            return list(self.vars.keys())

        def GetVariableValue(self, k: str) -> str:
            return self.vars[k]

        def SetVariableValue(self, k: str, v: str) -> None:
            self.vars[k] = v

        def GetName(self) -> str:
            return "RF_Filter_N6_Test"

        def GetNominalVariation(self) -> str:
            return "hat_t='3.0000mm'"

        def Analyze(self, setup_name: str) -> None:
            self.analyzed_setups.append(setup_name)

        def GetModule(self, mod_name: str) -> object:
            if mod_name == "AnalysisSetup":
                class _An:
                    @staticmethod
                    def GetSetups() -> list[str]:
                        return ["Setup1"]

                    @staticmethod
                    def GetSweeps(_setup: str) -> list[str]:
                        return ["Sweep1"]

                return _An()

            class _Sol:
                @staticmethod
                def ExportNetworkData(*args: object) -> None:
                    Path(str(args[3])).write_text("! mock aedt261 s2p\n", encoding="utf-8")

            return _Sol()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        status_f = td_p / "status.json"
        s2p_f = td_p / "updated.s2p"
        upd_code = build_hfss_update_variables_script(
            variables={
                "hat_t": "3.0000mm",
                "hat_d": "11.0000mm",
                "rod_d": "6.0000mm",
                "rod_L1": "16.5000mm",
                "bore_d": "3.2000mm",
                "bore_depth": "8.0000mm",
            },
            status_path=str(status_f),
            s2p_path=str(s2p_f),
            run_simulation=True,
            com_lock_path=str(td_p / ".lock"),
        )
        design = _Aedt261Design()
        assert not hasattr(design, "Solve")

        fake_mod = types.ModuleType("win32com.client")

        class _Proj:
            def GetActiveDesign(self) -> _Aedt261Design:
                return design

            def SetActiveDesign(self, _n: str) -> _Aedt261Design:
                return design

            def Save(self) -> None:
                pass

        class _Desk:
            def GetActiveProject(self) -> _Proj:
                return _Proj()

        class _App:
            def GetAppDesktop(self) -> _Desk:
                return _Desk()

        fake_mod.Dispatch = lambda _pid: _App()  # type: ignore[attr-defined]
        fake_pkg = types.ModuleType("win32com")
        fake_pkg.client = fake_mod  # type: ignore[attr-defined]
        old_pkg, old_cli = sys.modules.get("win32com"), sys.modules.get("win32com.client")
        sys.modules["win32com"] = fake_pkg
        sys.modules["win32com.client"] = fake_mod
        try:
            body = upd_code.split("\n_COM_LOCK_FP = None")[0]
            ns: dict[str, object] = {}
            exec(compile(body, "<aedt261_upd>", "exec"), ns)  # noqa: S102
            ns["main"]()
        finally:
            if old_pkg is None:
                sys.modules.pop("win32com", None)
            else:
                sys.modules["win32com"] = old_pkg
            if old_cli is None:
                sys.modules.pop("win32com.client", None)
            else:
                sys.modules["win32com.client"] = old_cli

        assert design.vars["hat_t"] == "3.0000mm"
        assert design.analyzed_setups == ["Setup1"]
        assert s2p_f.is_file() and s2p_f.stat().st_size > 0

        # Also verify build_universal_aedt_script's _solve_and_export works on AEDT v261 without .Solve()
        s2p_f2 = td_p / "launch.s2p"
        launch_code = build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="",
            project_path=str(td_p / "p.aedt"),
            s2p_path=str(s2p_f2),
            status_path=str(status_f),
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(1.0, 1.0, 1.0),
            port_planes=[],
            run_simulation=True,
        )
        ns2: dict[str, object] = {}
        exec(compile(launch_code.split("\n_COM_LOCK_FP = None")[0], "<aedt261_launch>", "exec"), ns2)  # noqa: S102
        ns2["_solve_and_export"](design, _Proj(), str(s2p_f2), True)
        assert design.analyzed_setups == ["Setup1", "Setup1"]
        assert s2p_f2.is_file() and s2p_f2.stat().st_size > 0


def test_calibration_sir_and_uturn_compensation_plus_parametric_cross_vars():
    """Verify SIR + U-turn corner calibration compensation and HFSS cross_w/cross_pen parameterization."""
    from app.core.opt import run_em_calibration_wizard
    from app.core.synth import synthesize_coupling_matrix
    from app.services import em_bridge_client

    em_bridge_client._ensure_project_root_on_path()
    from bridge_em.geometry_3d import CoaxialCavity3DParams
    from bridge_em.solvers import build_universal_aedt_script, extract_native_coax_hfss_spec

    cm6 = synthesize_coupling_matrix(6, 20.0, [complex(0.0, 1.5), complex(0.0, -1.5)], topology="cq").matrix
    cal_straight = run_em_calibration_wizard(
        cm6,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        cavity_width_mm=20.0,
        iris_thickness_mm=2.0,
        post_style="straight_rod",
        post_cross_section="circular",
        rod_diameter_mm=6.0,
    )
    cal_sir = run_em_calibration_wizard(
        cm6,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        cavity_width_mm=20.0,
        iris_thickness_mm=2.0,
        post_style="stepped_sir",
        post_cross_section="square",
        rod_diameter_mm=6.0,
        top_hat_diameter_mm=11.0,
        top_hat_thickness_mm=3.0,
    )
    # 1. Wide top-hat SIR reduces net inductive k_ij -> calibrated main irises widen,
    #    while capacitive_probe cross-dim is not inflated by combline E-H cancellation
    assert cal_sir.initial_dimensions["coupling_dims_mm"][0] > cal_straight.initial_dimensions["coupling_dims_mm"][0]
    assert abs(cal_sir.initial_dimensions["cross_dims_mm"][0] - cal_straight.initial_dimensions["cross_dims_mm"][0]) < 0.05
    # 2. U-folded corner cavities R3 & R4 (indices 2, 3) are pre-lengthened relative to R2 & R5 (indices 1, 4)
    rods = cal_sir.initial_dimensions["resonator_lengths_mm"]
    assert rods[2] > rods[1] + 0.05 and rods[3] > rods[4] + 0.05

    # 3. Native HFSS script parameterizes cross_w_2_5 (open iris) and cross_pen_2_5 (capacitive probe)
    for style, expected_var in (("inductive_iris", "cross_w_2_5"), ("capacitive_probe", "cross_pen_2_5")):
        p = CoaxialCavity3DParams(
            order=6,
            cavity_width_mm=20.0,
            cavity_height_mm=20.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=(16.5,) * 6,
            iris_widths_mm=(10.0, 9.2, 10.2, 9.2, 10.0),
            cross_iris=((1, 4, 6.5),),
            cross_coupling_style=style,
        )
        spec = extract_native_coax_hfss_spec(p)
        script = build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=6,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="",
            project_path=r"C:\tmp\c.aedt",
            s2p_path=r"C:\tmp\c.s2p",
            status_path=r"C:\tmp\c_status.json",
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(1.0, 1.0, 1.0),
            port_planes=[],
            native_coax_spec=spec,
        )
        assert expected_var in script or (
            "cross_w_%d_%d" in script if style == "inductive_iris" else "cross_pen_%d_%d" in script
        )
        if style == "inductive_iris":
            assert spec["open_cross_irises"][0]["ci"] == 1 and spec["open_cross_irises"][0]["cj"] == 4
        else:
            assert spec["cross_probes"][0]["ci"] == 1 and spec["cross_probes"][0]["cj"] == 4
            assert spec["cross_probes"][0]["pen"] > 1.0
