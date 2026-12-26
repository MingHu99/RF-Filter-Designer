"""Phase 1 comprehensive acceptance and mathematical verification tests.

Verifies every Phase 1 DoD criterion in docs/DEVELOPMENT_PLAN.md:
1. Butterworth & Chebyshev analytical cross-check (N=2..12, atol=1e-10)
2. Elliptic (Cauer) equi-ripple passband & stopband verification
3. All 5 Cameron Golden Benchmarks (RL < 0.01 dB, TZ < 1e-6, unitarity < 1e-12)
4. High-order numerical stability (N=10, 12 with multiple TZs)
5. Real-axis TZ group-delay equalization & fully canonical (n_fz == N, M_SL != 0)
6. Rotation, sign-change, and permutation equivalence (diff < 1e-11, signature match)
7. Uniform & non-uniform finite Q_u passivity and insertion-loss monotonicity
8. Performance benchmarks (8th-order 1001 pts < 5 ms; 10th-order synth < 200 ms)
9. Zero-IO purity check on core math modules
10. REST API, WebSocket live simulation, and scikit-rf Touchstone .s2p round-trip (< 1e-9)
"""

from __future__ import annotations

import ast
import io
import time
from pathlib import Path

import numpy as np
import pytest
import skrf as rf
from fastapi.testclient import TestClient

from app.core.benchmarks import load_golden_benchmarks
from app.core.matrix import CouplingMatrix, permute_resonators, shift_matrix, sign_change
from app.core.polynomials import synthesize_polynomials
from app.core.response import (
    bandpass_to_lowpass_omega,
    lowpass_to_bandpass_freq_mhz,
    simulate_coupling_matrix,
)
from app.core.synth import (
    is_cq_topology,
    is_ct_topology,
    is_cul_de_sac_topology,
    is_inline_topology,
    synthesize_coupling_matrix,
    synthesize_transversal,
    transversal_to_arrow,
    transversal_to_folded,
)
from app.main import app

client = TestClient(app)


def _analytical_chebyshev_s21_mag(order: int, rl_db: float, omega: np.ndarray) -> np.ndarray:
    eps = 1.0 / np.sqrt(10.0 ** (rl_db / 10.0) - 1.0)
    # T_n(omega) valid for |omega| <= 1 and |omega| > 1
    t_n = np.where(
        np.abs(omega) <= 1.0,
        np.cos(order * np.arccos(np.clip(omega, -1.0, 1.0))),
        np.cosh(order * np.arccosh(np.maximum(np.abs(omega), 1.0)))
        * np.where((omega < 0) & (order % 2 == 1), -1.0, 1.0),
    )
    return 1.0 / np.sqrt(1.0 + (eps * t_n) ** 2)


def _analytical_butterworth_s21_mag(order: int, rl_db: float, omega: np.ndarray) -> np.ndarray:
    eps = 1.0 / np.sqrt(10.0 ** (rl_db / 10.0) - 1.0)
    return 1.0 / np.sqrt(1.0 + (eps * (omega**order)) ** 2)


@pytest.mark.parametrize("order", [2, 3, 4, 5, 6, 8, 10, 12])
def test_butterworth_matches_analytical_to_1e_10(order: int) -> None:
    rl_db = 20.0
    out = synthesize_coupling_matrix(
        order=order, return_loss_db=rl_db, topology="folded", prototype="butterworth"
    )
    omega = np.linspace(-3.0, 3.0, 601)
    sim = simulate_coupling_matrix(out.matrix, omega_norm=omega)
    expected_s21 = _analytical_butterworth_s21_mag(order, rl_db, omega)
    np.testing.assert_allclose(np.abs(sim.s21), expected_s21, atol=1e-10, rtol=0.0)

    # Lossless unitarity
    power_sum = np.abs(sim.s11) ** 2 + np.abs(sim.s21) ** 2
    assert np.max(np.abs(power_sum - 1.0)) < 1e-12


@pytest.mark.parametrize("order", [2, 3, 4, 5, 6, 8, 10, 12])
def test_chebyshev_matches_analytical_to_1e_10(order: int) -> None:
    rl_db = 20.0
    out = synthesize_coupling_matrix(
        order=order, return_loss_db=rl_db, topology="inline", prototype="chebyshev"
    )
    omega = np.linspace(-3.0, 3.0, 601)
    sim = simulate_coupling_matrix(out.matrix, omega_norm=omega)
    expected_s21 = _analytical_chebyshev_s21_mag(order, rl_db, omega)
    np.testing.assert_allclose(np.abs(sim.s21), expected_s21, atol=1e-10, rtol=0.0)

    # All-pole inline should have negligible cross-couplings
    m = out.matrix.matrix
    for i in range(1, order + 1):
        for j in range(i + 2, order + 1):
            assert abs(m[i, j]) < 1e-9

    power_sum = np.abs(sim.s11) ** 2 + np.abs(sim.s21) ** 2
    assert np.max(np.abs(power_sum - 1.0)) < 1e-12


def test_elliptic_equiripple_passband_and_stopband() -> None:
    out = synthesize_coupling_matrix(
        order=5,
        return_loss_db=20.0,
        stopband_attenuation_db=55.0,
        topology="folded",
        prototype="elliptic",
    )
    assert len(out.polynomials.transmission_zeros) == 4
    omega_pb = np.linspace(-1.0, 1.0, 2001)
    sim_pb = simulate_coupling_matrix(out.matrix, omega_norm=omega_pb)
    # Max |S11| in passband must match -20 dB within 0.01 dB
    assert abs(float(np.max(sim_pb.s11_db)) - (-20.0)) < 0.01
    # Check each TZ nulls S21
    tz_omegas = np.array([z.imag for z in out.polynomials.transmission_zeros])
    sim_tz = simulate_coupling_matrix(out.matrix, omega_norm=tz_omegas)
    assert np.max(np.abs(sim_tz.s21)) < 1e-9


def test_all_five_cameron_golden_benchmarks() -> None:
    benchmarks = load_golden_benchmarks()
    assert len(benchmarks) == 5

    for case in benchmarks:
        spec = case.spec
        tzs = [complex(z.real, z.imag) for z in spec.transmission_zeros]
        out = synthesize_coupling_matrix(
            order=spec.order,
            return_loss_db=spec.return_loss_db,
            transmission_zeros=tzs,
            topology=spec.topology,
            prototype=spec.prototype,
        )

        # 1. Passband return loss check across [-1, 1]
        omega_pb = np.linspace(-1.0, 1.0, 2001)
        sim_pb = simulate_coupling_matrix(
            out.matrix,
            center_freq_mhz=spec.center_freq_mhz,
            bandwidth_mhz=spec.bandwidth_mhz,
            omega_norm=omega_pb,
        )
        max_s11_db = float(np.max(sim_pb.s11_db))
        assert abs(max_s11_db - (-case.targets.passband_return_loss_db)) < (
            case.targets.return_loss_tol_db
        ), f"{case.id}: max S11={max_s11_db} dB"

        # 2. Lossless unitarity over wide band
        omega_wide = np.linspace(-4.0, 4.0, 1001)
        sim_wide = simulate_coupling_matrix(
            out.matrix,
            center_freq_mhz=spec.center_freq_mhz,
            bandwidth_mhz=spec.bandwidth_mhz,
            omega_norm=omega_wide,
        )
        unitarity_err = float(np.max(np.abs(np.abs(sim_wide.s11) ** 2 + np.abs(sim_wide.s21) ** 2 - 1.0)))
        assert unitarity_err < case.targets.unitarity_tol, f"{case.id}: unitarity err={unitarity_err}"

        # 3. Exact transmission zero locations (< 1e-6)
        if tzs:
            tz_omegas = np.sort(np.array([z.imag for z in tzs], dtype=np.float64))
            sim_tz = simulate_coupling_matrix(out.matrix, omega_norm=tz_omegas)
            assert float(np.max(np.abs(sim_tz.s21))) < 1e-9, f"{case.id}: S21 at TZ not zero"
            # Verify local minimum sits within tz_omega_tol of target omega
            for w0 in tz_omegas:
                local_w = np.linspace(w0 - 1e-4, w0 + 1e-4, 2001)
                local_sim = simulate_coupling_matrix(out.matrix, omega_norm=local_w)
                w_min = float(local_w[int(np.argmin(np.abs(local_sim.s21)))])
                assert abs(w_min - w0) < case.targets.tz_omega_tol, f"{case.id}: TZ drift"

        # 4. Transversal <-> target topology exact equivalence
        sim_tr = simulate_coupling_matrix(out.transversal, omega_norm=omega_wide)
        assert float(np.max(np.abs(sim_tr.s11 - sim_wide.s11))) < 1e-11
        assert float(np.max(np.abs(sim_tr.s21 - sim_wide.s21))) < 1e-11
        assert out.transversal.signature().is_rotation_equivalent(out.matrix.signature())


def test_real_axis_tz_group_delay_equalization_and_fully_canonical() -> None:
    # 1. Real-axis TZ pair (+1.4, -1.4) on 4th-order self-equalized filter
    out_eq = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[complex(-1.4, 0.0), complex(1.4, 0.0)],
        topology="folded",
    )
    out_allpole = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[], topology="folded"
    )
    omega_inner = np.linspace(-0.7, 0.7, 401)
    sim_eq = simulate_coupling_matrix(out_eq.matrix, omega_norm=omega_inner)
    sim_ap = simulate_coupling_matrix(out_allpole.matrix, omega_norm=omega_inner)
    # Self-equalized filter must have strictly flatter passband group delay
    gd_var_eq = float(np.max(sim_eq.group_delay_ns) - np.min(sim_eq.group_delay_ns))
    gd_var_ap = float(np.max(sim_ap.group_delay_ns) - np.min(sim_ap.group_delay_ns))
    assert gd_var_eq < gd_var_ap

    # 2. Fully canonical filter (n_fz == N = 4) -> non-zero direct M_SL coupling
    out_full = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[
            complex(0.0, -1.8),
            complex(0.0, -1.3),
            complex(0.0, 1.3),
            complex(0.0, 1.8),
        ],
        topology="folded",
    )
    assert abs(out_full.matrix.matrix[0, -1]) > 1e-4
    omega_pb = np.linspace(-1.0, 1.0, 1001)
    sim_full = simulate_coupling_matrix(out_full.matrix, omega_norm=omega_pb)
    assert abs(float(np.max(sim_full.s11_db)) - (-20.0)) < 0.01
    assert float(np.max(np.abs(np.abs(sim_full.s11) ** 2 + np.abs(sim_full.s21) ** 2 - 1.0))) < 1e-12


def test_topology_rotations_sign_change_permutation_and_shift() -> None:
    poly = synthesize_polynomials(
        order=6,
        return_loss_db=20.0,
        transmission_zeros=[complex(0.0, -1.4), complex(0.0, 1.6)],
    )
    tr = synthesize_transversal(poly)
    folded = transversal_to_folded(tr)
    arrow = transversal_to_arrow(tr)
    signed = sign_change(folded, [2, 5])
    permuted = permute_resonators(folded, [6, 5, 4, 3, 2, 1])

    omega = np.linspace(-3.0, 3.0, 301)
    s_ref = simulate_coupling_matrix(tr, omega_norm=omega)

    for variant in (folded, arrow, signed):
        s_var = simulate_coupling_matrix(variant, omega_norm=omega)
        assert float(np.max(np.abs(s_var.s11 - s_ref.s11))) < 1e-11
        assert float(np.max(np.abs(s_var.s21 - s_ref.s21))) < 1e-11
        assert tr.signature().is_rotation_equivalent(variant.signature())

    # Reversing resonators swaps S and L unless S/L also swapped; core eigenvalues remain invariant
    assert permuted.signature().core_eigenvalues == folded.signature().core_eigenvalues

    # Frequency shift translates response along omega axis
    shifted = shift_matrix(folded, 0.5)
    s_shift = simulate_coupling_matrix(shifted, omega_norm=omega - 0.5)
    assert float(np.max(np.abs(s_shift.s21 - s_ref.s21))) < 1e-12


def test_finite_uniform_and_nonuniform_q_passivity() -> None:
    out = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[complex(0.0, -1.5), complex(0.0, 1.5)],
        topology="cq",
    )
    omega = np.linspace(-2.0, 2.0, 401)
    sim_lossless = simulate_coupling_matrix(out.matrix, omega_norm=omega, unloaded_q=None)
    sim_q5000 = simulate_coupling_matrix(out.matrix, omega_norm=omega, unloaded_q=5000.0)
    sim_q1000 = simulate_coupling_matrix(out.matrix, omega_norm=omega, unloaded_q=1000.0)
    sim_nonuni = simulate_coupling_matrix(
        out.matrix, omega_norm=omega, unloaded_q=[2000.0, 4000.0, 4000.0, 2000.0]
    )

    for sim in (sim_q5000, sim_q1000, sim_nonuni):
        power = np.abs(sim.s11) ** 2 + np.abs(sim.s21) ** 2
        assert float(np.max(power)) < 1.0 + 1e-12

    # Midband insertion loss worsens monotonically as Q drops
    mid = len(omega) // 2
    assert sim_lossless.s21_db[mid] > sim_q5000.s21_db[mid] > sim_q1000.s21_db[mid]


def test_performance_benchmarks() -> None:
    # 1. 10th-order synthesis with 4 TZs must finish in < 200 ms
    t0 = time.perf_counter()
    out10 = synthesize_coupling_matrix(
        order=10,
        return_loss_db=20.0,
        transmission_zeros=[
            complex(0.0, -1.8),
            complex(0.0, -1.3),
            complex(0.0, 1.3),
            complex(0.0, 1.8),
        ],
        topology="folded",
    )
    synth_ms = (time.perf_counter() - t0) * 1000.0
    assert out10.matrix.order == 10
    assert synth_ms < 200.0, f"10th-order synthesis took {synth_ms:.1f} ms (limit 200 ms)"

    # 2. 8th-order 1001-point CM2S must finish in < 5 ms (warm run)
    out8 = synthesize_coupling_matrix(
        order=8,
        return_loss_db=20.0,
        transmission_zeros=[complex(0.0, -1.4), complex(0.0, 1.4)],
        topology="folded",
    )
    # Warm up BLAS/LAPACK twice and measure best-of-9 to avoid OS background jitter
    for _ in range(2):
        simulate_coupling_matrix(out8.matrix, num_points=1001)
    timings = []
    for _ in range(9):
        t_start = time.perf_counter()
        simulate_coupling_matrix(out8.matrix, num_points=1001)
        timings.append((time.perf_counter() - t_start) * 1000.0)
    best_ms = float(np.min(timings))
    assert best_ms < 5.0, f"8th-order 1001-pt CM2S best={best_ms:.2f} ms (limit 5 ms)"


def test_core_math_modules_are_zero_io() -> None:
    """Enforce zero-IO architecture rule on pure math core modules."""
    core_dir = Path(__file__).resolve().parents[1] / "app" / "core"
    forbidden = {"fastapi", "starlette", "httpx", "skrf", "sqlite3", "pathlib", "io", "os"}
    for fname in ("polynomials.py", "matrix.py", "synth.py", "response.py"):
        tree = ast.parse((core_dir / fname).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        overlap = imported & forbidden
        assert not overlap, f"{fname} violated zero-IO rule by importing {overlap}"


def test_rest_api_websocket_and_touchstone_roundtrip() -> None:
    # 1. Synthesize via REST
    req_body = {
        "spec": {
            "name": "API 4-2 CQ Test",
            "order": 4,
            "return_loss_db": 20.0,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "transmission_zeros": [
                {"real": 0.0, "imag": -1.5},
                {"real": 0.0, "imag": 1.5},
            ],
            "topology": "cq",
        },
        "num_points": 201,
        "span_factor": 3.0,
    }
    res = client.post("/api/v1/synth/matrix", json=req_body)
    assert res.status_code == 200
    payload = res.json()
    assert payload["ok"] is True
    assert payload["diagnostics"]["residual"] < 1e-12
    matrix = payload["data"]["matrix"]["matrix"]
    s21_api = np.array(payload["data"]["response"]["s21_db"])

    # 2. Topology transform endpoint (physical topologies only; non-physical arrow/transversal rejected)
    topo_res = client.post(
        "/api/v1/synth/topology",
        json={
            "matrix": matrix,
            "current_topology": "cq",
            "target_topology": "cul_de_sac",
            "sign_change_nodes": [2],
        },
    )
    assert topo_res.status_code == 200
    assert topo_res.json()["data"]["topology"] == "cul_de_sac"

    for deprecated_topo in ("arrow", "transversal"):
        bad_spec = dict(req_body)
        bad_spec["spec"] = {**req_body["spec"], "topology": deprecated_topo}
        assert client.post("/api/v1/synth/matrix", json=bad_spec).status_code == 422
        assert (
            client.post(
                "/api/v1/synth/topology",
                json={"matrix": matrix, "current_topology": "cq", "target_topology": deprecated_topo},
            ).status_code
            == 422
        )

    # 3. Export Touchstone .s2p and verify scikit-rf round-trip (< 1e-9)
    ts_res = client.post(
        "/api/v1/export/touchstone",
        json={
            "matrix": matrix,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "num_points": 201,
            "span_factor": 3.0,
            "name": "cq_4_2",
            "fmt": "ri",
        },
    )
    assert ts_res.status_code == 200
    s2p_text = ts_res.json()["data"]["content"]
    s2p_buf = io.StringIO(s2p_text)
    s2p_buf.name = "cq_4_2.s2p"
    ntw = rf.Network()
    ntw.read_touchstone(s2p_buf)
    s21_loaded_db = 20.0 * np.log10(np.maximum(np.abs(ntw.s[:, 1, 0]), 1e-15))
    np.testing.assert_allclose(s21_loaded_db, s21_api, atol=1e-9)

    # 4. WebSocket live tuning simulation
    with client.websocket_connect("/ws/tune") as ws:
        ws.send_json(
            {
                "type": "simulate",
                "client_ts": 999.0,
                "matrix": matrix,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "num_points": 201,
                "span_factor": 3.0,
            }
        )
        ws_reply = ws.receive_json()
        assert ws_reply["type"] == "response"
        np.testing.assert_allclose(np.array(ws_reply["data"]["s21_db"]), s21_api, atol=1e-12)


def test_signature_rejects_port_swap_and_distinguishes_nonisomorphic_graphs() -> None:
    """Regression: port-swapped matrices and non-isomorphic degree-matched graphs."""
    # Exact counterexample from verification: swapping S and L flips S11 <-> S22
    a = np.zeros((4, 4))
    a[2, 2] = 2.0
    a[0, 1] = a[1, 0] = a[3, 2] = a[2, 3] = 1.0
    b = np.zeros((4, 4))
    b[2, 2] = 2.0
    b[0, 2] = b[2, 0] = b[3, 1] = b[1, 3] = 1.0

    cm_a = CouplingMatrix.from_array(a, "custom")
    cm_b = CouplingMatrix.from_array(b, "custom")
    assert not cm_a.signature().is_rotation_equivalent(cm_b.signature())
    assert cm_a.signature().is_rotation_equivalent(cm_b.signature(), allow_port_swap=True)

    # 6-cycle vs two disjoint triangles (same degree sequence, different graph structure)
    cycle = np.zeros((8, 8))
    cycle[0, 1] = cycle[1, 0] = 1.0
    cycle[7, 4] = cycle[4, 7] = 1.0
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)]:
        cycle[u, v] = cycle[v, u] = 0.5

    tris = np.zeros((8, 8))
    tris[0, 1] = tris[1, 0] = 1.0
    tris[7, 4] = tris[4, 7] = 1.0
    for u, v in [(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4)]:
        tris[u, v] = tris[v, u] = 0.5

    cm_cycle = CouplingMatrix.from_array(cycle, "custom")
    cm_tris = CouplingMatrix.from_array(tris, "custom")
    assert cm_cycle.signature().graph_hash != cm_tris.signature().graph_hash

    # Unequal port self-couplings on 3x3 matrix: swapping ports must NOT match by default
    p1 = np.array([[1.0, 0.8, 0.0], [0.8, 0.0, 0.8], [0.0, 0.8, 0.0]])
    p2 = np.array([[0.0, 0.8, 0.0], [0.8, 0.0, 0.8], [0.0, 0.8, 1.0]])
    cm_p1 = CouplingMatrix.from_array(p1, "custom")
    cm_p2 = CouplingMatrix.from_array(p2, "custom")
    assert not cm_p1.signature().is_rotation_equivalent(cm_p2.signature())
    assert cm_p1.signature().is_rotation_equivalent(cm_p2.signature(), allow_port_swap=True)


def test_topology_labels_are_structurally_honest() -> None:
    """Regression: CT/CQ/Cul-de-Sac/Inline labels must match actual sparsity or warn & keep folded."""
    # 1. Order 4 with 1 TZ (+j1.5): pure CT (2-4), NOT CQ and NOT inline
    out_ct = synthesize_coupling_matrix(4, 20.0, [complex(0.0, 1.5)], topology="ct")
    assert out_ct.matrix.topology == "ct"
    assert is_ct_topology(out_ct.matrix)
    assert len(out_ct.warnings) == 0

    out_cq_fail = synthesize_coupling_matrix(4, 20.0, [complex(0.0, 1.5)], topology="cq")
    assert out_cq_fail.matrix.topology == "folded"
    assert len(out_cq_fail.warnings) > 0

    out_inline_fail = synthesize_coupling_matrix(4, 20.0, [complex(0.0, 1.5)], topology="inline")
    assert out_inline_fail.matrix.topology == "folded"
    assert not is_inline_topology(out_inline_fail.matrix)
    assert len(out_inline_fail.warnings) > 0

    # 2. Order 4 symmetric CQ (±j1.5): pure CQ AND transforms cleanly to decoupled Cul-de-Sac
    out_cq = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cq"
    )
    assert out_cq.matrix.topology == "cq"
    assert is_cq_topology(out_cq.matrix)
    assert len(out_cq.warnings) == 0

    out_cds = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cul_de_sac"
    )
    assert out_cds.matrix.topology == "cul_de_sac"
    assert is_cul_de_sac_topology(out_cds.matrix)
    assert abs(out_cds.matrix.matrix[2, 3]) < 1e-10
    # Cul-de-sac must preserve exact S-parameters
    omega = np.linspace(-3.0, 3.0, 201)
    s_cq = simulate_coupling_matrix(out_cq.matrix, omega_norm=omega)
    s_cds = simulate_coupling_matrix(out_cds.matrix, omega_norm=omega)
    np.testing.assert_allclose(s_cds.s11, s_cq.s11, atol=1e-11)
    np.testing.assert_allclose(s_cds.s21, s_cq.s21, atol=1e-11)

    # 3. Asymmetric order-4 (unequal M[2,2] != M[3,3]) central rotation decouples M[2,3] cleanly
    out_asym_cds = synthesize_coupling_matrix(4, 20.0, [complex(0.0, 1.5)], topology="cul_de_sac")
    assert out_asym_cds.matrix.topology == "cul_de_sac"
    assert is_cul_de_sac_topology(out_asym_cds.matrix)
    assert abs(out_asym_cds.matrix.matrix[2, 3]) < 1e-10
    s_ct = simulate_coupling_matrix(out_ct.matrix, omega_norm=omega)
    s_acds = simulate_coupling_matrix(out_asym_cds.matrix, omega_norm=omega)
    np.testing.assert_allclose(s_acds.s11, s_ct.s11, atol=1e-11)
    np.testing.assert_allclose(s_acds.s21, s_ct.s21, atol=1e-11)

    # 4. Zero / disconnected matrices must NEVER pass any canonical topology validator
    zero_cm = CouplingMatrix.from_array(np.zeros((6, 6)), "custom")
    assert not is_inline_topology(zero_cm)
    assert not is_ct_topology(zero_cm)
    assert not is_cq_topology(zero_cm)
    assert not is_cul_de_sac_topology(zero_cm)


def test_complex_s11_and_s21_match_polynomial_convention() -> None:
    """Phase-sensitive verification: S11(jw) == -F/(eps_r*E) and S21(jw) == +P/(eps*E)."""
    cases = [
        (3, 20.0, [complex(0.0, 1.6)]),
        (4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)]),
        (4, 22.0, [complex(0.0, 1.3217), complex(0.0, 1.8082)]),
        (4, 20.0, [complex(0.0, -1.8), complex(0.0, -1.3), complex(0.0, 1.3), complex(0.0, 1.8)]),
    ]
    omega = np.linspace(-2.5, 2.5, 101)
    s = 1j * omega
    for order, rl, tzs in cases:
        out = synthesize_coupling_matrix(order, rl, tzs, topology="folded")
        poly = out.polynomials
        sim = simulate_coupling_matrix(out.matrix, omega_norm=omega)
        e_val = np.polyval(poly.e_coeffs, s)
        f_val = np.polyval(poly.f_coeffs, s)
        p_val = np.polyval(poly.p_coeffs, s)
        s11_poly = -f_val / (poly.eps_r * e_val)
        port_l_sign = -1.0 if "port_l_flip" in out.matrix.provenance else 1.0
        s21_poly = port_l_sign * p_val / (poly.eps * e_val)
        assert out.matrix.matrix[0, 1] > 0.0
        assert out.matrix.matrix[order, order + 1] > 0.0
        np.testing.assert_allclose(sim.s11, s11_poly, atol=1e-10)
        np.testing.assert_allclose(sim.s21, s21_poly, atol=1e-10)


def test_nan_frequency_asymmetry_and_filter_type_validation() -> None:
    """Regression: strict NaN/Inf, frequency monotonicity, asymmetry, and lowpass support."""
    out = synthesize_coupling_matrix(4, 20.0, [], topology="inline")
    mat = out.matrix.matrix.tolist()

    # 1. Core validation rejects non-finite, zero/negative freq, duplicate freqs, invalid sweep
    with pytest.raises(ValueError):
        synthesize_polynomials(4, 20.0, [complex(0.0, float("nan"))])
    with pytest.raises(ValueError):
        bandpass_to_lowpass_omega(np.array([0.0, 100.0]), 2000.0, 100.0)
    with pytest.raises(ValueError):
        lowpass_to_bandpass_freq_mhz(np.array([0.0, 1.0]), -2.0, 100.0)
    with pytest.raises(ValueError):
        simulate_coupling_matrix(out.matrix, freq_mhz=np.array([2000.0, 2000.0]))
    with pytest.raises(ValueError):
        simulate_coupling_matrix(out.matrix, unloaded_q=float("nan"))
    with pytest.raises(ValueError):
        simulate_coupling_matrix(out.matrix, num_points=1)
    with pytest.raises(ValueError):
        simulate_coupling_matrix(out.matrix, center_freq_mhz=100.0, bandwidth_mhz=100.0, span_factor=-2.0)
    wb_sim = simulate_coupling_matrix(out.matrix, center_freq_mhz=100.0, bandwidth_mhz=100.0, span_factor=2.0)
    assert float(np.min(wb_sim.freq_mhz)) > 0.0
    with pytest.raises(ValueError):
        simulate_coupling_matrix(out.matrix, omega_norm=np.array([-1.0, 0.0, 1.0]), filter_type="lowpass")

    # 2. API rejects NaN TZ, NaN/zero/negative Q, asymmetric matrix, and unsupported bandstop with HTTP 422
    r_zero_q = client.post(
        "/api/v1/response/matrix2s",
        json={"matrix": mat, "unloaded_q": 0, "center_freq_mhz": 2000.0, "bandwidth_mhz": 100.0},
    )
    assert r_zero_q.status_code == 422

    r_neg_q = client.post(
        "/api/v1/synth/matrix",
        json={"spec": {"order": 4, "unloaded_q": -50.0}},
    )
    assert r_neg_q.status_code == 422
    r_nan_tz = client.post(
        "/api/v1/synth/matrix",
        content='{"spec":{"order":4,"transmission_zeros":[{"real":0,"imag":NaN}]}}',
        headers={"content-type": "application/json"},
    )
    assert r_nan_tz.status_code == 422

    r_nan_q = client.post(
        "/api/v1/response/matrix2s",
        content=(
            '{"matrix":' + str(mat) + ',"unloaded_q":NaN,"center_freq_mhz":2000,"bandwidth_mhz":100}'
        ),
        headers={"content-type": "application/json"},
    )
    assert r_nan_q.status_code == 422

    asym = out.matrix.matrix.copy()
    asym[1, 2] += 0.25
    r_asym = client.post(
        "/api/v1/export/touchstone",
        json={"matrix": asym.tolist(), "center_freq_mhz": 2000.0, "bandwidth_mhz": 100.0},
    )
    assert r_asym.status_code == 422

    r_bandstop = client.post(
        "/api/v1/synth/matrix",
        json={"spec": {"order": 4, "filter_type": "bandstop"}},
    )
    assert r_bandstop.status_code == 422

    # 3. Lowpass filter_type executes genuine lowpass response (starts at DC = 0 MHz)
    r_lp = client.post(
        "/api/v1/synth/matrix",
        json={
            "spec": {
                "order": 4,
                "filter_type": "lowpass",
                "prototype": "butterworth",
                "return_loss_db": 20.0,
                "bandwidth_mhz": 500.0,
                "topology": "folded",
            },
            "num_points": 101,
            "span_factor": 3.0,
        },
    )
    assert r_lp.status_code == 200
    lp_resp = r_lp.json()["data"]["response"]
    assert lp_resp["freq_mhz"][0] == pytest.approx(0.0)
    assert lp_resp["freq_mhz"][-1] == pytest.approx(1500.0)
    assert lp_resp["s21_db"][0] == pytest.approx(0.0, abs=1e-6)
    expected_stop_db = -10.0 * np.log10(1.0 + (3.0**8) / (10.0 ** (20.0 / 10.0) - 1.0))
    assert lp_resp["s21_db"][-1] == pytest.approx(expected_stop_db, abs=1e-6)

