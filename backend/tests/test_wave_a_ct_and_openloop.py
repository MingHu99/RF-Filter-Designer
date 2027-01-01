"""Wave A regressions for exact CT synthesis and manufacturable ASM variables."""

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.core.cme import _default_topology_mask
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix, transform_topology
from app.core.topology_opt import ct_candidate_masks
from app.routers.synth_response import api_synthesize_matrix
from app.schemas import SynthesizeRequest
from app.services.hfss_auto_asm_plan import build_asm_variable_plan
from app.services.planar_asm import (
    PlanarAutoAsmManager,
    apply_planar_asm_vector,
    build_planar_asm_var_plan,
)
from app.services.planar_asm_math import evaluate_bpf_metrics, evaluate_passband_metrics
from app.services.touchstone import export_raw_s2p_string, parse_touchstone_s2p_string
from bridge_em.coax_native_hfss_spec import extract_native_coax_hfss_spec
from bridge_em.dxf_export import decode_dxf_gb_text, export_dxf_string
from bridge_em.geometry_3d import build_coaxial_cavity_model
from bridge_em.hfss_planar_siw import _extract_planar_spec
from bridge_em.model_factory import build_coax_params_from_payload, build_model_from_payload
from bridge_em.solvers import build_universal_aedt_script


def _assert_same_response(a: CouplingMatrix, b: CouplingMatrix) -> None:
    omega = np.linspace(-3, 3, 1201)
    reference = simulate_coupling_matrix(a, omega_norm=omega)
    actual = simulate_coupling_matrix(b, omega_norm=omega)
    for name in ("s11", "s21", "s12", "s22"):
        assert np.max(np.abs(getattr(reference, name) - getattr(actual, name))) < 1e-6


@pytest.mark.parametrize(
    "order, zeros",
    [(5, [-1.5j, 1.5j]), (5, [1.5j, 1.9j]), (7, [-1.5j, 1.5j, 2j])],
)
def test_issue_1_shared_ct(order, zeros):
    result = synthesize_coupling_matrix(order, 20, zeros, "ct")
    assert result.target_met and result.matrix.topology == "ct"
    assert result.iterations > 0 and result.max_s_error < 1e-6
    assert not result.warnings
    _assert_same_response(result.transversal, result.matrix)
    mask = _default_topology_mask(order, "ct", result.matrix.matrix)
    for i in range(1, order - 1, 2):
        assert abs(result.matrix.matrix[i, i + 2]) > 1e-6
        assert mask[i, i + 2]

    response = api_synthesize_matrix(SynthesizeRequest.model_validate({
        "spec": {"order": order, "topology": "ct",
                 "transmission_zeros": [{"imag": z.imag} for z in zeros]},
    }))
    assert response.data.requested_topology == response.data.realized_topology == "ct"
    assert response.data.target_met and response.data.max_s_error < 1e-6
    assert response.diagnostics.iterations == result.iterations


def test_infeasible_cq_reports_the_numerical_residual():
    result = api_synthesize_matrix(SynthesizeRequest.model_validate({
        "spec": {"order": 4, "topology": "cq", "transmission_zeros": [{"imag": 1.5}]},
    }))
    assert result.data.requested_topology == "cq"
    assert result.data.realized_topology == "folded"
    assert not result.data.target_met and result.data.max_s_error > 1e-6
    assert result.diagnostics.iterations > 0
    assert any("ΔS" in warning for warning in result.diagnostics.warnings)


def test_ct_masks_and_guided_cme_keep_physical_edges():
    assert ct_candidate_masks(3)[0][1, 3]
    assert ct_candidate_masks(4)[0][2, 4]
    assert ct_candidate_masks(6)[0][4, 6]
    assert ct_candidate_masks(7, 2)[0][4, 6]
    assert any(m[3, 5] for m in ct_candidate_masks(5, 1))
    single = synthesize_coupling_matrix(5, 20, [1.5j], "ct")
    assert single.target_met and abs(single.matrix.matrix[1, 3]) > 1e-6
    for order in range(3, 21):
        for mask in ct_candidate_masks(order):
            starts = np.flatnonzero(np.diag(mask, k=2))
            assert len(starts) == (order - 1) // 2
            assert np.all(np.diff(starts) >= 2)
    seed = ct_candidate_masks(5, 1)[-1]
    mask = _default_topology_mask(5, "ct", seed)
    assert mask[3, 5] and not mask[1, 3]


@pytest.mark.parametrize("order", [5, 6])
def test_ct_transform_is_idempotent_and_can_fit_folded(order):
    ct = synthesize_coupling_matrix(order, 20, [-1.5j, 1.5j], "ct").matrix
    again, warnings = transform_topology(ct, "ct")
    assert not warnings and again.topology == "ct"
    np.testing.assert_array_equal(again.matrix, ct.matrix)
    _assert_same_response(ct, again)
    folded, _ = transform_topology(ct, "folded")
    recovered, warnings = transform_topology(folded, "ct")
    assert not warnings and recovered.topology == "ct"
    _assert_same_response(ct, recovered)


@pytest.mark.parametrize("topology, order", [("cq", 6), ("box", 6), ("extended_box", 6)])
def test_numerical_transform_preserves_complex_response(topology, order):
    folded = synthesize_coupling_matrix(order, 20, [-1.5j, 1.6j], "folded").matrix
    realized, warnings = transform_topology(folded, topology)
    assert not warnings and realized.topology == topology
    _assert_same_response(folded, realized)
    again, warnings = transform_topology(realized, topology)
    assert not warnings and again is realized


@pytest.mark.parametrize("thickness", [3.0, 2.0])
def test_ct_iris_widths_cad_hfss_asm_dxf(thickness):
    limit = (24 - thickness) / 2 - 0.35
    requested = [14.0, 8.0, 13.0, 16.0]
    expected = [limit, 8.0, limit, limit]
    params = build_coax_params_from_payload({
        "filter_kind": "coaxial_cavity", "order": 5, "cavity_width_mm": 24,
        "iris_widths_mm": requested, "iris_thickness_mm": thickness,
        "cross_iris": [[0, 2, 5.0], [2, 4, 5.0]], "cross_coupling_style": "inductive_iris",
    })
    model = build_coaxial_cavity_model(params)
    parts = {part.id: part for part in model.parts}
    spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    plan = build_asm_variable_plan(
        order=5, cavity_w=24, cavity_h=params.cavity_height_mm, rod_d=params.rod_diameter_mm,
        hat_d=None, post_style=params.post_style, rod_lengths=list(params.rod_lengths_mm),
        screw_depths=list(params.tuning_screw_depths_mm), iris_widths=requested,
        tap_heights=params.tap_heights_mm, cross_pairs=[(0, 2), (2, 4)],
        cross_style=params.cross_coupling_style, cross_widths={(0, 2): 5, (2, 4): 5},
        cross_pens={}, mode="geometry", half_symmetry=False,
        **({"iris_thickness_mm": thickness} if thickness != 3 else {}),
    )
    windows = [v for v in plan if v.kind == "iris_w"]
    assert len(windows) == len(spec["main_irises"]) == 4
    for idx, width in enumerate(expected):
        tag = f"ct_iris_y_{idx + 1}_{idx + 2}"
        left = parts[tag + "_left"].primitives[0]
        right = parts[tag + "_right"].primitives[0]
        assert right.x_min - left.x_max == pytest.approx(width)
        assert spec["main_irises"][idx]["width"] == width
        assert windows[idx].lo <= windows[idx].init_val == width
        assert windows[idx].hi == limit
    assert spec["iris_width_clamps"] == model.metadata["iris_width_clamps"]
    assert len(spec["iris_width_clamps"]) == 3
    assert len(model.metadata["iris_width_clamp_warnings"]) == 3
    assert spec["iris_width_clamps"][0] == {
        "pair": (1, 2), "requested_mm": 14.0, "effective_mm": limit, "max_mm": limit,
    }
    dxf = decode_dxf_gb_text(export_dxf_string(model))
    assert "耦合窗宽 " + "/".join(f"{v:g}" for v in expected) in dxf


def test_ct_5th_order_24mm_all_four_windows_strictly_10_15_mm():
    """5th-order 24mm CT cavity (t=3mm): CAD, HFSS, AEDT script, ASM upper bound, and DXF all == 10.15 mm."""
    requested = [14.5, 13.2, 13.2, 14.5]
    params = build_coax_params_from_payload({
        "filter_kind": "coaxial_cavity",
        "order": 5,
        "cavity_width_mm": 24.0,
        "iris_widths_mm": requested,
        "iris_thickness_mm": 3.0,
        "cross_iris": [[0, 2, 5.0], [2, 4, 5.0]],
        "cross_coupling_style": "inductive_iris",
    })
    model = build_coaxial_cavity_model(params)
    parts = {part.id: part for part in model.parts}
    spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    plan = build_asm_variable_plan(
        order=5,
        cavity_w=24.0,
        cavity_h=params.cavity_height_mm,
        rod_d=params.rod_diameter_mm,
        hat_d=None,
        post_style=params.post_style,
        rod_lengths=list(params.rod_lengths_mm),
        screw_depths=list(params.tuning_screw_depths_mm),
        iris_widths=requested,
        tap_heights=params.tap_heights_mm,
        cross_pairs=[(0, 2), (2, 4)],
        cross_style=params.cross_coupling_style,
        cross_widths={(0, 2): 5.0, (2, 4): 5.0},
        cross_pens={},
        mode="geometry",
        half_symmetry=False,
    )
    windows = [v for v in plan if v.kind == "iris_w"]
    assert len(windows) == len(spec["main_irises"]) == 4

    # Shared Y-wall spans for N=5 W=24 t=3: R1[-39,-15], R2[-25.5,-1.5], R3[-12,12], R4[1.5,25.5], R5[15,39]
    shared_wall_spans = [(-25.5, -15.0), (-12.0, -1.5), (1.5, 12.0), (15.0, 25.5)]
    for idx, (wx0, wx1) in enumerate(shared_wall_spans):
        tag = f"ct_iris_y_{idx + 1}_{idx + 2}"
        left = parts[tag + "_left"].primitives[0]
        right = parts[tag + "_right"].primitives[0]
        assert left.x_min == pytest.approx(wx0)
        assert right.x_max == pytest.approx(wx1)
        assert left.x_max < right.x_min
        assert right.x_min - left.x_max == pytest.approx(10.15)
        assert spec["main_irises"][idx]["width"] == pytest.approx(10.15)
        assert windows[idx].init_val == pytest.approx(10.15)
        assert windows[idx].hi == pytest.approx(10.15)

    assert tuple(model.metadata["iris_widths_mm"]) == pytest.approx((10.15, 10.15, 10.15, 10.15))
    assert len(model.metadata["iris_width_clamps"]) == 4
    assert len(model.metadata["iris_width_clamp_warnings"]) == 4

    aedt_script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=5,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="dummy.step",
        project_path="dummy.aedt",
        s2p_path="dummy.s2p",
        status_path="dummy.json",
        bbox_min_mm=(-60.0, -30.0, -4.0),
        bbox_max_mm=(60.0, 30.0, 32.0),
        port_planes=[],
        native_coax_spec=spec,
    )
    assert '"main_irises"' in aedt_script
    assert aedt_script.count('"width": 10.15') == 4

    dxf = decode_dxf_gb_text(export_dxf_string(model))
    assert "耦合窗宽 10.15/10.15/10.15/10.15" in dxf


@pytest.mark.parametrize("symmetric", [True, False])
def test_cq_open_loop_every_variable_moves_cad_and_hfss(symmetric):
    cm = synthesize_coupling_matrix(4, 20, [-1.5j, 1.5j], "cq").matrix
    payload = {
        "filter_kind": "microstrip_open_loop", "order": 4,
        "strip_widths_mm": [1.0] * 4, "strip_lengths_mm": [24.0] * 4,
        "gaps_mm": [0.4, 0.55, 0.4], "feed_width_mm": 1.0, "tap_offset_mm": 0.0,
        "cross_coupling_gap_mm": 0.6, "cross_coupling_gaps": [[4, 1, 0.6, True]],
    }
    plan = build_planar_asm_var_plan(payload, cm.matrix, symmetric=symmetric)
    names = {var.name for var in plan}
    assert {"gap_1_2", "gap_2_3", "cross_gap"} <= names
    if not symmetric:
        assert {"gap_3_4", "tap_offset_in", "tap_offset_out"} <= names
    x = np.array([v.init_val for v in plan])

    def geometry(values):
        design, _ = apply_planar_asm_vector(payload, plan, values)
        assert design["cross_coupling_gap_mm"] == design["cross_coupling_gaps"][0][2]
        model = build_model_from_payload(design)
        spec = _extract_planar_spec(model, center_freq_mhz=3500, bandwidth_mhz=250)
        shapes = {p.id: p.primitives[0].points_xy for p in model.parts
                  if p.category in ("copper_trace", "port") and not p.id.startswith("cpwg_")}
        for i, j in ((1, 2), (4, 3)):
            a, b = shapes[f"open_loop_{i}"], shapes[f"open_loop_{j}"]
            gap = min(p[0] for p in b) - max(p[0] for p in a)
            assert gap == pytest.approx(design["gaps_mm"][min(i, j) - 1])
        return shapes, spec["copper_polys"]

    cad, hfss = geometry(x)
    for i, var in enumerate(plan):
        if var.kind == "tap_offset":
            assert 0.35 <= var.max_step <= var.hi
        moved = x.copy()
        moved[i] += 0.01
        new_cad, new_hfss = geometry(moved)
        assert new_cad != cad, var.name
        assert new_hfss != hfss, var.name


@pytest.mark.parametrize("start, stop", [(100, 200), (999, 1100), (900, 1049)])
def test_uncovered_s2p_cannot_converge(start, stop):
    freq = np.linspace(start, stop, 201)
    s11 = np.full_like(freq, 0.01, dtype=complex)
    s21 = np.full_like(freq, 0.99, dtype=complex)
    ts = parse_touchstone_s2p_string(export_raw_s2p_string(freq, s11, s21, s22=s11, s12=s21))
    args = (np.asarray(ts.freq_mhz), np.asarray(ts.s11), np.asarray(ts.s21))
    band = dict(center_freq_mhz=1000, bandwidth_mhz=100)
    assert evaluate_passband_metrics(*args, **band) == (0, 99)
    metrics = evaluate_bpf_metrics(*args, np.asarray(ts.s22), **band)
    assert not metrics.covered and not metrics.meets_target(20)


@pytest.mark.parametrize("s22, s21, detuned, ok", [
    (0.01, 0.98, False, True), (0.3, 0.98, False, False),
    (0.01, 0.15, False, False), (0.01, 0.98, True, False), (0.01, 1.3, False, False),
])
def test_bpf_requires_both_ports_and_plausible_transmission(s22, s21, detuned, ok):
    freq = np.linspace(800, 1200, 201)
    ones = np.ones_like(freq, dtype=complex)
    metrics = evaluate_bpf_metrics(
        freq, 0.01 * ones, s21 * ones, s22 * ones, center_freq_mhz=1000,
        bandwidth_mhz=100, detuned=detuned,
    )
    assert metrics.meets_target(20) is ok


class _StaticS2pWorker:
    """Mock AEDT worker returning a pre-built Touchstone S2P string on every solve."""

    def __init__(self, s2p_text: str) -> None:
        self.s2p_text = s2p_text
        self.solve_calls = 0

    def start(self) -> dict[str, Any]:
        return {"ok": True}

    def init_project(self, **_kwargs: Any) -> dict[str, Any]:
        return {"ok": True}

    def rebuild_stage(self, **_kwargs: Any) -> dict[str, Any]:
        return {"ok": True}

    def solve(self, *, s2p_out: str, **_kwargs: Any) -> dict[str, Any]:
        self.solve_calls += 1
        Path(s2p_out).write_text(self.s2p_text, encoding="utf-8")
        return {"ok": True}

    def prune_non_nominal(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        return None


def _run_planar_job_to_completion(
    tmp_path: Path,
    worker: _StaticS2pWorker,
    *,
    max_iterations: int = 2,
) -> dict[str, Any]:
    cm = synthesize_coupling_matrix(4, 20, [-1.5j, 1.5j], "cq").matrix
    payload = {
        "filter_kind": "microstrip_open_loop",
        "order": 4,
        "strip_widths_mm": [1.0] * 4,
        "strip_lengths_mm": [24.0] * 4,
        "gaps_mm": [0.4, 0.55, 0.4],
        "feed_width_mm": 1.0,
        "tap_offset_mm": 0.0,
        "cross_coupling_gap_mm": 0.6,
        "cross_coupling_gaps": [[4, 1, 0.6, True]],
    }
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm.matrix,
            topology="cq",
            center_freq_mhz=3500.0,
            bandwidth_mhz=250.0,
            target_rl_db=18.0,
            max_iterations=max_iterations,
            two_stage_siw=False,
            snap_grid_mm=0.01,
            enable_design_centering=False,
            worker_factory=lambda _d: worker,
        )
        deadline = time.time() + 15.0
        while time.time() < deadline:
            st = mgr.get_job(started["job_id"])
            if st["status"] in ("converged", "completed", "failed", "stopped"):
                return st
            time.sleep(0.03)
        raise TimeoutError("PlanarAutoAsmManager mock job timed out.")
    finally:
        mgr.shutdown()


def test_planar_asm_manager_rejects_out_of_band_sweep_s2p(tmp_path: Path) -> None:
    """Out-of-band sweep [1000, 2000] MHz (vs f0=3500, BW=250) must never report bogus 40 dB RL or converge."""
    freq = np.linspace(1000.0, 2000.0, 201)
    s11 = np.full_like(freq, 0.01, dtype=np.complex128)  # -40 dB out-of-band reflection
    s21 = np.full_like(freq, 0.99, dtype=np.complex128)
    s2p_text = export_raw_s2p_string(freq, s11, s21, s22=s11, s12=s21)
    assert evaluate_passband_metrics(freq, s11, s21, center_freq_mhz=3500.0, bandwidth_mhz=250.0) == (0.0, 99.0)

    worker = _StaticS2pWorker(s2p_text)
    st = _run_planar_job_to_completion(tmp_path, worker, max_iterations=2)
    assert st["status"] == "failed"
    assert st["status"] != "converged"
    assert "未完整覆盖目标通带" in st["message"]
    assert st["best_rl_db"] is None


def test_planar_asm_manager_rejects_abnormal_s22_convergence(tmp_path: Path) -> None:
    """Even when in-band S11 RL=40 dB and S21 IL=0.35 dB, poor S22 (RL~6.9 dB) must never converge."""
    freq = np.linspace(2800.0, 4200.0, 201)
    s11 = np.full_like(freq, 0.01, dtype=np.complex128)  # 40 dB input RL >= 18 dB target
    s21 = np.full_like(freq, 0.96, dtype=np.complex128)  # ~0.35 dB IL
    s22 = np.full_like(freq, 0.45, dtype=np.complex128)  # ~6.94 dB output RL (anomalous Port 2 mismatch)
    s2p_text = export_raw_s2p_string(freq, s11, s21, s22=s22, s12=s21)

    worker = _StaticS2pWorker(s2p_text)
    st = _run_planar_job_to_completion(tmp_path, worker, max_iterations=1)
    assert st["status"] == "completed"
    assert st["status"] != "converged"
    assert st["best_rl_db"] == pytest.approx(40.0, abs=0.05)
    assert "拒判收敛" in st["message"]
