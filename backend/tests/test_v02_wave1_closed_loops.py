"""Regression tests for v0.2.0 Wave 1 closed-loop & optimization fixes."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.cme import generate_synthetic_measured_s2p_data
from app.core.diplexer import DiplexerChannelSpec, synthesize_diplexer
from app.core.opt import run_space_mapping
from app.core.polynomials import synthesize_polynomials
from app.core.response import simulate_coupling_matrix
from app.core.spec_wizard import StopbandConstraint, recommend_filter_spec
from app.core.synth import synthesize_coupling_matrix, transform_topology
from app.services.external_asm_session import external_asm_session_manager
from app.services.hfss_auto_asm import AsmVarSpec, _reconstruct_design_dict
from app.services.planar_asm import (
    apply_planar_asm_vector,
    build_planar_asm_var_plan,
    extract_coarse_target_vector,
)
from app.services.planar_trim_tuner import generate_planar_revision_guidance
from app.services.touchstone import export_touchstone_s2p_string


def test_symmetric_tapped_coupled_line_updates_both_ports() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    payload = {
        "filter_kind": "microstrip_coupled_line",
        "feed_mode": "tapped",
        "process_tier": "thin_film",
        "strip_lengths_mm": [10.0, 10.0, 10.0],
        "strip_widths_mm": [0.8, 0.8, 0.8],
        "gaps_mm": [0.05, 0.20, 0.05],
        "tap_offset_in_mm": 1.6,
        "tap_offset_out_mm": 1.6,
        "tap_offset_mm": 1.6,
    }
    plan = build_planar_asm_var_plan(payload, cm.matrix, symmetric=True)
    tap_vars = [v for v in plan if v.kind == "tap_offset"]
    assert len(tap_vars) == 1
    assert tap_vars[0].indices == (0, 1)
    # thin_film gap lower bound should NOT be stuck at 0.08 mm when g0 = 0.05 mm
    gap_vars = [v for v in plan if v.kind == "gap"]
    assert any(v.lo < 0.05 for v in gap_vars)

    x_new = np.array([v.init_val for v in plan], dtype=np.float64)
    tap_idx = next(i for i, v in enumerate(plan) if v.kind == "tap_offset")
    x_new[tap_idx] = 2.1
    out_payload, _ = apply_planar_asm_vector(payload, plan, x_new)
    assert out_payload["tap_offset_in_mm"] == pytest.approx(2.1, abs=1e-3)
    assert out_payload["tap_offset_out_mm"] == pytest.approx(2.1, abs=1e-3)


def test_signed_cross_coupling_projection_detects_sign_flip() -> None:
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix
    # Construct a minimal variable spec targeting (1, 4)
    from app.services.planar_asm import PlanarAsmVarSpec

    spec = [
        PlanarAsmVarSpec(
            name="cross_1_4",
            kind="cross_slot",
            indices=(0,),
            init_val=2.0,
            lo=0.5,
            hi=5.0,
            max_step=0.2,
            cm_pairs=((1, 4),),
            expected_sign=+1.0,
        )
    ]
    t_star = extract_coarse_target_vector(cm.matrix, spec, ref_mat=cm.matrix)
    assert t_star[0] > 0.0
    m_flipped = cm.matrix.copy()
    m_flipped[1, 4] = m_flipped[4, 1] = -m_flipped[1, 4]
    t_flip = extract_coarse_target_vector(m_flipped, spec, ref_mat=cm.matrix)
    assert t_flip[0] < 0.0  # preserves opposite sign instead of masking via abs()


def test_even_interdigital_out_tap_reconstruct_not_double_inverted() -> None:
    vars_plan = [
        AsmVarSpec("tap_h_in", ("tap_h_in",), "tap", (0,), 0.5, 20.0, 1.0, 5.0, 0.2),
        AsmVarSpec("tap_h_out", ("tap_h_out",), "tap", (1,), 5.0, 25.5, 1.0, 21.0, -0.2),
    ]
    x = np.array([5.2, 20.8], dtype=np.float64)
    snap = _reconstruct_design_dict(
        x,
        vars_plan,
        order=4,
        half_symmetry=False,
        base_rods=[20.0] * 4,
        base_screws=[1.0] * 4,
        base_iris_w=[8.0] * 3,
        base_iris_screws=[0.0] * 3,
        base_taps=(5.0, 5.0),
        base_cross_pens={},
        base_cross_w={},
        out_tap_inverted=True,
        cavity_height_mm=26.0,
    )
    assert snap["tap_heights_mm"][0] == pytest.approx(5.2, abs=1e-4)
    # 26.0 - 20.8 = 5.2 (root-relative), NOT 20.8!
    assert snap["tap_heights_mm"][1] == pytest.approx(5.2, abs=1e-4)


def test_planar_trim_tuner_supports_waveguide_iris_with_coupled_solve() -> None:
    cm_tgt = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    m_ext = cm_tgt.matrix.copy()
    m_ext[1, 1] += 0.08
    m_ext[2, 3] = m_ext[3, 2] = m_ext[2, 3] * 0.94
    res = generate_planar_revision_guidance(
        target_matrix=cm_tgt.matrix,
        extracted_matrix=m_ext,
        base_payload={"filter_kind": "waveguide_iris", "band_name": "WR-90"},
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
    )
    assert res["filter_kind"] == "waveguide_iris"
    assert res["significant_change_count"] >= 1
    assert "cavity_lengths_mm" in res["rev2_payload"]
    assert "iris_widths_mm" in res["rev2_payload"]


def test_space_mapping_with_calibrated_overrides_avoids_double_compensation() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    base = run_space_mapping(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        max_iterations=4,
    )
    rerun = run_space_mapping(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        rod_lengths_mm=list(base.final_design.resonator_lengths_mm),
        iris_widths_mm=list(base.final_design.coupling_dims_mm),
        tap_heights_mm=list(base.final_design.port_dims_mm),
        max_iterations=3,
    )
    # Feeding already-converged dimensions back in should stay near optimal on iter 0 (no -2.7% double shift!)
    assert rerun.history[0].passband_rl_db >= 17.0


def test_polynomial_tz_validation_deadzone_closed() -> None:
    with pytest.raises(ValueError):
        synthesize_polynomials(order=4, return_loss_db=20.0, transmission_zeros=[5e-11 + 0.5j])


def test_transform_topology_to_transversal_diagonalizes_folded() -> None:
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix
    trans, _ = transform_topology(cm, "transversal")
    assert trans.topology == "transversal"
    core = trans.matrix[1:5, 1:5]
    off_diag = core - np.diag(np.diag(core))
    assert float(np.max(np.abs(off_diag))) < 1e-8
    # Response must be strictly preserved
    s_orig = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=81)
    s_trans = simulate_coupling_matrix(trans, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=81)
    assert float(np.max(np.abs(s_orig.s21 - s_trans.s21))) < 1e-6


def test_spec_wizard_interval_constraint_and_diplexer_fast_cost() -> None:
    rec = recommend_filter_spec(
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        return_loss_db=20.0,
        stopband_specs=[StopbandConstraint(freq_mhz=2520.0, freq_end_mhz=2650.0, min_atten_db=40.0)],
        max_order=8,
    )
    assert rec["all_specs_met"] is True
    assert rec["recommended"]["stopband_checks"][0]["freq_end_mhz"] == pytest.approx(2650.0)

    dip = synthesize_diplexer(
        DiplexerChannelSpec(order=4, center_freq_mhz=1950.0, bandwidth_mhz=60.0),
        DiplexerChannelSpec(order=4, center_freq_mhz=2140.0, bandwidth_mhz=60.0),
        optimize_junction=True,
        num_points=121,
    )
    assert dip.response.ch1_passband_rl_db >= 16.0
    assert dip.response.ch2_passband_rl_db >= 16.0


def test_external_asm_session_full_closed_loop_and_rollback() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    sess = external_asm_session_manager.start_session(
        filter_kind="waveguide_iris",
        target_matrix=cm.matrix.tolist(),
        topology="inline",
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        base_payload={"filter_kind": "waveguide_iris", "band_name": "WR-90"},
        target_rl_db=20.0,
    )
    sid = sess["session_id"]
    assert sess["iteration_count"] == 0
    assert "cavity_lengths_mm" in sess["current_payload"]

    # Feed detuned S2P into iter 1, then cleaner S2P into iter 2 (triggers Broyden update)
    _, f1, s11_1, s21_1, s22_1 = generate_synthetic_measured_s2p_data(
        cm, center_freq_mhz=10000.0, bandwidth_mhz=300.0, detune_pct=6.0, noise_db=-70.0, seed=7
    )
    sim1_s2p = _pack_s2p(f1, s11_1, s21_1, s22_1)
    st1 = external_asm_session_manager.step_session(sid, s2p_text=sim1_s2p)
    assert st1["iteration_count"] == 1
    assert st1["latest_step"]["delta_vars_mm"]

    sim_ideal = simulate_coupling_matrix(cm, center_freq_mhz=10000.0, bandwidth_mhz=300.0, num_points=201)
    s2p_ideal = export_touchstone_s2p_string(sim_ideal, name="ideal_step2")
    st2 = external_asm_session_manager.step_session(sid, s2p_text=s2p_ideal)
    assert st2["iteration_count"] == 2
    assert st2["best_iter"] == 2
    assert st2["converged"] is True

    rb = external_asm_session_manager.rollback_session(sid, target_iteration=1)
    assert rb["rolled_back_to_iteration"] == 1
    assert external_asm_session_manager.get_session(sid)["session_id"] == sid


def test_external_asm_session_coaxial_cavity_sign_and_loop() -> None:
    """Coaxial external ASM must start cleanly with PlanarAsmVarSpec.indices and move rods in the right direction."""
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    sess = external_asm_session_manager.start_session(
        filter_kind="coaxial_cavity",
        target_matrix=cm.matrix.tolist(),
        topology="inline",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        base_payload={
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 26.0,
            "rod_diameter_mm": 8.0,
            "rod_lengths_mm": [20.5, 20.5, 20.5, 20.5],
            "iris_widths_mm": [10.0, 8.5, 10.0],
            "tap_heights_mm": [5.5, 5.5],
            "channel_mode": "iris_septum",
        },
        target_rl_db=20.0,
        symmetric=True,
    )
    sid = sess["session_id"]
    assert sess["filter_kind"] == "coaxial_cavity"
    assert "rod_L1" in sess["current_vars_mm"]
    assert "iris_w_1_2" in sess["current_vars_mm"]
    assert "tap_h" in sess["current_vars_mm"]

    # Simulate a filter tuned LOW in frequency (M_ii > 0 -> rods are too long -> ASM MUST shorten rod_L!)
    cm_low_freq = cm.matrix.copy()
    for k in range(1, 5):
        cm_low_freq[k, k] += 0.35
    from app.core.matrix import CouplingMatrix

    sim_low = simulate_coupling_matrix(
        CouplingMatrix.from_array(cm_low_freq, "inline"),
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        num_points=201,
    )
    s2p_low = export_touchstone_s2p_string(sim_low, name="coax_low_freq")
    st1 = external_asm_session_manager.step_session(sid, s2p_text=s2p_low)
    assert st1["iteration_count"] == 1
    assert st1["latest_step"]["delta_vars_mm"]["rod_L1"] < 0.0
    assert st1["latest_step"]["delta_vars_mm"]["rod_L2"] < 0.0

    # Ideal S2P on step 2 triggers Broyden update and converges
    sim_ideal = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=201)
    st2 = external_asm_session_manager.step_session(
        sid, s2p_text=export_touchstone_s2p_string(sim_ideal, name="coax_ideal")
    )
    assert st2["iteration_count"] == 2
    assert st2["converged"] is True
    rb = external_asm_session_manager.rollback_session(sid, target_iteration=1)
    assert rb["rolled_back_to_iteration"] == 1


def _pack_s2p(f_mhz: np.ndarray, s11: np.ndarray, s21: np.ndarray, s22: np.ndarray) -> str:
    lines = ["# MHz S RI R 50"]
    for f, a, b, d in zip(f_mhz, s11, s21, s22, strict=True):
        lines.append(
            f"{f:.6f} {a.real:.8f} {a.imag:.8f} {b.real:.8f} {b.imag:.8f} "
            f"{b.real:.8f} {b.imag:.8f} {d.real:.8f} {d.imag:.8f}"
        )
    return "\n".join(lines) + "\n"
