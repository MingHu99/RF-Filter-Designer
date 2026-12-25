"""Unit and closed-loop regression tests for ASM v2 optimization upgrades.

Covers:
1. Direction-preserving adaptive trust-region LM step & gain-ratio rho controller.
2. Physics-informed off-diagonal Jacobian priors & Schubert (1970) sparse Broyden.
3. End-stage Output Space Mapping (OSM) + passband |S11| minimax target correction.
4. Automatic wideband / dispersive CME extraction with base_result reuse.
5. Closed-loop Space Mapping convergence across standard & dispersive fine-EM models.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from app.core.asm_math import (
    TrustRegionState,
    build_coax_interaction_mask,
    build_coax_physics_jacobian,
    compute_adjoint_coarse_jacobian,
    compute_default_safety_margins,
    compute_osm_target_shift,
    compute_yield_centering_shift,
    evaluate_tolerance_margin_report,
    extract_asm_coupling_matrix_adaptive,
    solve_margin_barrier_lm_step,
    solve_trust_region_lm_step,
    update_sparse_scaled_broyden,
    update_trust_region_state,
)
from app.core.dispersive_cme import simulate_dispersive_coupling_matrix
from app.core.matrix import CouplingMatrix
from app.core.opt import FineEmEvaluation, build_initial_physical_design, run_space_mapping
from app.core.response import bandpass_to_lowpass_omega, simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.services.hfss_auto_asm import (
    HfssAutoAsmManager,
    solve_scaled_lm_step,
    update_scaled_broyden,
)
from app.services.planar_asm import PlanarAsmVarSpec, build_initial_jacobian, build_planar_interaction_mask
from bridge_em.aedt_worker import _combine_even_odd_derivatives, _query_hfss_derivative_traces


def test_trust_region_lm_preserves_exact_direction_under_step_cap() -> None:
    """When one variable exceeds max_step, scaling dx / max_r must preserve exact LM direction."""
    B = np.array(
        [
            [2.0, 0.4, 0.0],
            [0.3, 1.5, 0.2],
            [0.0, 0.2, 0.5],
        ],
        dtype=np.float64,
    )
    f_res = np.array([0.8, -0.3, 1.6], dtype=np.float64)
    big_steps = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    tight_steps = np.array([0.5, 0.5, 0.5], dtype=np.float64)

    dx_unbounded = solve_trust_region_lm_step(B, f_res, big_steps, lam=0.03, trust_radius=1.0)
    dx_capped = solve_trust_region_lm_step(B, f_res, tight_steps, lam=0.03, trust_radius=1.0)
    dx_wrapper = solve_scaled_lm_step(B, f_res, tight_steps, lam=0.03, trust_radius=1.0)

    assert np.allclose(dx_capped, dx_wrapper, atol=1e-12)
    assert float(np.max(np.abs(dx_capped) / tight_steps)) == pytest.approx(1.0, rel=1e-6)

    # Cosine similarity must be 1.0 (unlike per-component np.clip which twists the vector!)
    cos_sim = float(np.dot(dx_unbounded, dx_capped)) / (
        float(np.linalg.norm(dx_unbounded)) * float(np.linalg.norm(dx_capped))
    )
    assert cos_sim == pytest.approx(1.0, abs=1e-9)

    # Half trust_radius scales capped step cleanly by 0.5
    dx_half = solve_trust_region_lm_step(B, f_res, tight_steps, lam=0.03, trust_radius=0.5)
    assert np.allclose(dx_half, 0.5 * dx_capped, atol=1e-12)


def test_trust_region_gain_ratio_adapts_radius_and_damping() -> None:
    B = np.diag([2.0, 1.5])
    f_prev = np.array([1.0, -0.8])
    dx = np.array([-0.5, 0.5333333])  # exact Newton step -> pred_f = 0

    st0 = TrustRegionState(trust_radius=1.0, lam=0.05, stagnation_count=0)

    # Excellent agreement (rho ~ 0.96) -> expand radius, reduce lam
    f_good = np.array([0.15, -0.10])
    st_good, rho_good = update_trust_region_state(st0, B, dx, f_prev, f_good)
    assert rho_good > 0.75
    assert st_good.trust_radius > st0.trust_radius
    assert st_good.lam < st0.lam
    assert st_good.stagnation_count == 0

    # Poor agreement (rho < 0.2) -> contract radius, increase lam
    f_bad = np.array([1.05, -0.78])
    st_bad, rho_bad = update_trust_region_state(st0, B, dx, f_prev, f_bad)
    assert rho_bad < 0.20
    assert st_bad.trust_radius < st0.trust_radius
    assert st_bad.lam > st0.lam
    assert st_bad.stagnation_count == 1

    # Non-descent box-clipped step (pred_sq >= prev_sq) must force rho == 0.0 and NEVER expand radius
    dx_bad_clip = np.array([0.4, -0.3])
    st_clip, rho_clip = update_trust_region_state(st0, B, dx_bad_clip, f_prev, np.array([0.95, -0.75]))
    assert rho_clip == 0.0
    assert st_clip.trust_radius < st0.trust_radius


def test_physics_jacobian_and_schubert_sparse_broyden_properties() -> None:
    """Verify physical off-diagonal loading signs, strict sparsity preservation, and secant equation."""
    order = 6
    var_kinds = ["rod"] * 6 + ["iris_w"] * 5 + ["tap", "tap"]
    var_indices: list[tuple[int, ...]] = (
        [(i,) for i in range(6)] + [(i,) for i in range(5)] + [(0,), (1,)]
    )
    diag_sens = [1.8] * 6 + [0.35] * 5 + [0.22, 0.22]
    init_vals = [24.0] * 6 + [8.0] * 5 + [5.5, 5.5]

    B0 = build_coax_physics_jacobian(
        var_kinds, var_indices, diag_sens, init_vals, order=order, fbw=0.04
    )
    mask = build_coax_interaction_mask(var_kinds, var_indices, order=order)

    # Inductive iris_w_12 (col 6) loads R1 (row 0) and R2 (row 1) positively, NOT R5/R6
    assert B0[0, 6] > 0.0 and B0[1, 6] > 0.0
    assert B0[4, 6] == 0.0 and B0[5, 6] == 0.0
    # Input tap (col 11) loads R1 (row 0), NOT R6 (row 5)
    assert B0[0, 11] > 0.0 and B0[5, 11] == 0.0
    # Far-field pairs are strictly masked out
    assert not mask[0, 5] and not mask[0, 10] and not mask[5, 6]

    # Schubert Sparse Broyden at damping=1.0 satisfies exact secant equation while preserving zero mask
    rng = np.random.default_rng(7)
    dx = rng.uniform(-0.3, 0.3, size=len(var_kinds))
    # True sparse perturbation
    B_true = B0 + np.where(mask, rng.uniform(-0.08, 0.08, size=B0.shape), 0.0)
    df = B_true @ dx
    scales = np.ones(len(var_kinds), dtype=np.float64)

    B1 = update_sparse_scaled_broyden(
        B0, dx, df, scales, sparsity_mask=mask, damping=1.0, diag_sign_anchor=np.array(diag_sens)
    )
    # Zero entries outside sparsity mask remain strictly zero
    assert np.all(B1[~mask] == 0.0)
    # Exact secant consistency on every row
    assert np.allclose(B1 @ dx, df, atol=1e-9)

    # Row-wide stability guard prevents BOTH diagonal sign flip AND off-diagonal explosion
    bad_df = -50.0 * (B0 @ dx)
    B_guarded = update_scaled_broyden(
        B0, dx, bad_df, scales, damping=1.0, sparsity_mask=mask, diag_sign_anchor=np.array(diag_sens)
    )
    assert np.all(np.sign(np.diag(B_guarded)) == np.sign(diag_sens))
    assert float(np.max(np.abs(B_guarded))) < 10.0


def test_physics_jacobian_paired_symmetry_and_inverted_tap_signs() -> None:
    """Verify paired_symmetry aperture counting on even/odd orders and negative off-diagonal for inverted taps."""
    # Even N=4 CQ paired symmetry: rods 0,1; irises (0,1) & central (1,2); tap 0; cross (0,3)
    kinds_4 = ["rod", "rod", "iris_w", "iris_w", "tap", "cross_pen"]
    idx_4: list[tuple[int, ...]] = [(0,), (1,), (0,), (1,), (0,), (0, 3)]
    diag_4 = [1.8, 1.8, 0.35, 0.35, 0.22, -0.12]
    vals_4 = [24.0, 24.0, 8.0, 8.0, 5.0, 3.0]
    B4 = build_coax_physics_jacobian(
        kinds_4, idx_4, diag_4, vals_4, order=4, fbw=0.04, paired_symmetry=True
    )
    exp_iris = 0.0088 / (0.04 * 8.0)
    exp_cross = 0.0090 / (0.04 * 3.0)
    # Central iris (1,2) is self-mirror -> loads R2 (row 1) ONCE, NOT twice
    assert B4[1, 3] == pytest.approx(exp_iris, rel=1e-6)
    assert B4[0, 3] == 0.0
    # Cross (0,3) is self-mirror -> loads R1 (row 0) ONCE, NOT twice
    assert B4[0, 5] == pytest.approx(exp_cross, rel=1e-6)

    # Odd N=5 paired symmetry: rods 0,1,2; irises (0,1) & (1,2) (mirrors onto (2,3))
    kinds_5 = ["rod", "rod", "rod", "iris_w", "iris_w"]
    idx_5: list[tuple[int, ...]] = [(0,), (1,), (2,), (0,), (1,)]
    diag_5 = [1.8, 1.8, 1.8, 0.35, 0.35]
    vals_5 = [24.0, 24.0, 24.0, 8.0, 8.0]
    B5 = build_coax_physics_jacobian(
        kinds_5, idx_5, diag_5, vals_5, order=5, fbw=0.04, paired_symmetry=True
    )
    # Mirrored iris pair {(1,2), (2,3)} touches center cavity R3 (index 2, row 2) from BOTH sides -> 2 * loading!
    assert B5[2, 4] == pytest.approx(2.0 * exp_iris, rel=1e-6)
    # R2 (index 1, row 1) is touched once by (1,2)
    assert B5[1, 4] == pytest.approx(exp_iris, rel=1e-6)

    # Inverted output tap (diag_sens < 0) must yield negative off-diagonal loading on RN
    B_inv = build_coax_physics_jacobian(
        ["rod", "rod", "tap", "tap"],
        [(0,), (1,), (0,), (1,)],
        [1.8, 1.8, 0.22, -0.22],
        [24.0, 24.0, 5.0, 27.0],
        order=2,
        fbw=0.04,
        paired_symmetry=False,
    )
    assert B_inv[0, 2] > 0.0
    assert B_inv[1, 3] < 0.0


def test_planar_jacobian_and_interaction_mask_off_diagonals() -> None:
    plan = [
        PlanarAsmVarSpec("cav_1", "cav_dim", (0,), 12.0, 10.0, 15.0, 0.5, ((1, 1),), 1.0),
        PlanarAsmVarSpec("cav_2", "cav_dim", (1,), 12.0, 10.0, 15.0, 0.5, ((2, 2),), 1.0),
        PlanarAsmVarSpec("cav_3", "cav_dim", (2,), 12.0, 10.0, 15.0, 0.5, ((3, 3),), 1.0),
        PlanarAsmVarSpec("iris_12", "iris_w", (0,), 5.0, 2.0, 8.0, 0.4, ((1, 2),), 1.0),
        PlanarAsmVarSpec("iris_23", "iris_w", (1,), 5.0, 2.0, 8.0, 0.4, ((2, 3),), 1.0),
    ]
    x_star = np.array([0.0, 0.0, 0.0, 0.85, 0.85])
    B0 = build_initial_jacobian(plan, x_star, fbw=0.05)
    mask = build_planar_interaction_mask(plan, order=3)

    assert B0[0, 3] > 0.0 and B0[1, 3] > 0.0 and B0[2, 3] == 0.0
    assert B0[1, 4] > 0.0 and B0[2, 4] > 0.0 and B0[0, 4] == 0.0
    assert mask[0, 3] and mask[1, 3] and not mask[2, 3]
    assert not mask[0, 2]

    # Symmetric paired planar plan: central iris (2,3) averages R2 & R3 cleanly without 2x over-counting
    sym_plan = [
        PlanarAsmVarSpec("cav_14", "cav_dim", (0, 3), 12.0, 10.0, 15.0, 0.5, ((1, 1), (4, 4)), 1.0),
        PlanarAsmVarSpec("cav_23", "cav_dim", (1, 2), 12.0, 10.0, 15.0, 0.5, ((2, 2), (3, 3)), 1.0),
        PlanarAsmVarSpec("iris_12_34", "iris_w", (0, 2), 5.0, 2.0, 8.0, 0.4, ((1, 2), (3, 4)), 1.0),
        PlanarAsmVarSpec("iris_23", "iris_w", (1,), 5.0, 2.0, 8.0, 0.4, ((2, 3),), 1.0),
    ]
    B_sym = build_initial_jacobian(sym_plan, np.array([0.0, 0.0, 0.85, 0.72]), fbw=0.05)
    exp_load = 0.0065 / (0.05 * 5.0)
    assert B_sym[0, 2] == pytest.approx(exp_load, rel=1e-6)
    assert B_sym[1, 2] == pytest.approx(exp_load, rel=1e-6)
    assert B_sym[1, 3] == pytest.approx(exp_load, rel=1e-6)


def test_osm_target_shift_improves_passband_rl_under_output_mismatch() -> None:
    """When fine-EM output has systematic dispersion/loss discrepancy dS, OSM pre-distorts M* to lift RL."""
    cm_star = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, topology="cq", transmission_zeros=[1.6j, -1.6j]
    ).matrix
    f0, bw = 2400.0, 100.0
    sim_star = simulate_coupling_matrix(
        cm_star, center_freq_mhz=f0, bandwidth_mhz=bw, num_points=201, span_factor=3.0, unloaded_q=3000.0
    )
    omega = sim_star.omega_norm

    # Inject realistic parasitic passband mismatch (degrades RL from ~20 dB down to ~14-15 dB)
    ds_tilt = 0.075 * (sim_star.s11 / np.maximum(np.abs(sim_star.s11), 1e-6)) * (0.7 + 0.3 * omega)
    s11_fine = sim_star.s11 + ds_tilt
    pb = np.abs(omega) <= 0.94
    raw_rl_db = float(-20.0 * np.log10(np.max(np.abs(s11_fine[pb]))))
    assert raw_rl_db < 16.5

    m_osm, diag = compute_osm_target_shift(
        cm_star,
        cm_star,
        freq_mhz=sim_star.freq_mhz,
        s11_fine_deemb=s11_fine,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        unloaded_q=3000.0,
        target_rl_db=20.0,
        enforce_symmetry=True,
    )
    assert diag["applied"] == 1.0
    assert diag["pred_rl_gain_db"] >= 2.0
    assert np.allclose(m_osm, m_osm.T, atol=1e-12)
    # Mirror symmetry preserved when enforce_symmetry=True
    assert m_osm[1, 1] == pytest.approx(m_osm[4, 4], abs=1e-12)
    assert m_osm[2, 2] == pytest.approx(m_osm[3, 3], abs=1e-12)
    assert m_osm[0, 1] == pytest.approx(m_osm[4, 5], abs=1e-12)
    # Cross-coupling M[1,4] tightly capped to <= 20% relative shift (preserving TZ location)
    max_cross_cap = max(0.015, 0.20 * abs(float(cm_star.matrix[1, 4])))
    assert abs(float(m_osm[1, 4] - cm_star.matrix[1, 4])) <= max_cross_cap + 1e-9

    # Localized single-ripple peak test (would fail if pk were dynamically recomputed inside _residual)
    gauss_peak = 0.095 * np.exp(-((omega - 0.55) / 0.14) ** 2) * (
        sim_star.s11 / np.maximum(np.abs(sim_star.s11), 1e-6)
    )
    _, diag_peak = compute_osm_target_shift(
        cm_star,
        cm_star,
        freq_mhz=sim_star.freq_mhz,
        s11_fine_deemb=sim_star.s11 + gauss_peak,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        unloaded_q=3000.0,
        target_rl_db=20.0,
    )
    assert diag_peak["applied"] == 1.0
    assert diag_peak["pred_rl_gain_db"] >= 1.5

    # Zero-perturbation check when fine == coarse
    m_noop, diag_noop = compute_osm_target_shift(
        cm_star,
        cm_star,
        freq_mhz=sim_star.freq_mhz,
        s11_fine_deemb=sim_star.s11,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        unloaded_q=3000.0,
        target_rl_db=20.0,
    )
    assert diag_noop["applied"] == 0.0
    assert np.allclose(m_noop, cm_star.matrix)


def test_adaptive_dispersive_cme_recovers_wideband_center_matrix() -> None:
    """On a 12% FBW dispersive CQ filter, adaptive extraction upgrades to dispersive CME and cuts RMSE."""
    cm_star = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, topology="cq", transmission_zeros=[1.6j, -1.6j]
    ).matrix
    f0, bw = 2400.0, 288.0  # 12% FBW
    freq_mhz = np.linspace(f0 - 1.5 * bw, f0 + 1.5 * bw, 201)
    omega = bandpass_to_lowpass_omega(freq_mhz, f0, bw)

    m0_true = cm_star.matrix.copy()
    m0_true[1, 1] += 0.12
    m0_true[2, 2] -= 0.09
    m_slope = np.zeros_like(m0_true)
    for i in range(m0_true.shape[0]):
        for j in range(i + 1, m0_true.shape[0]):
            if abs(m0_true[i, j]) > 1e-4:
                m_slope[i, j] = m_slope[j, i] = 0.14 * m0_true[i, j]

    s11, s21, s22 = simulate_dispersive_coupling_matrix(m0_true, m_slope, omega_norm=omega, sigma_loss=0.002)
    # Add realistic port phase loading
    phi1 = 0.55 - 0.12 * omega
    phi2 = -0.70 - 0.10 * omega
    s11_p = s11 * np.exp(2j * phi1)
    s21_p = s21 * np.exp(1j * (phi1 + phi2))
    s22_p = s22 * np.exp(2j * phi2)

    _, eff_mat, meta = extract_asm_coupling_matrix_adaptive(
        freq_mhz=freq_mhz,
        s11=s11_p,
        s21=s21_p,
        s22=s22_p,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=4,
        target_topology="cq",
        target_matrix=cm_star,
    )
    assert meta["used_dispersive_cme"] is True
    assert meta["disp_improvement_pct"] >= 45.0
    assert float(np.linalg.norm(eff_mat - m0_true)) < 0.05
    assert meta["deembedded_s11"].shape == freq_mhz.shape

    # High-order N=8 wideband (12% FBW) dispersive extraction verifies scaled max_nfev + RMSE unit parity
    cm8 = synthesize_coupling_matrix(
        order=8, return_loss_db=20.0, topology="folded", transmission_zeros=[1.6j, -1.6j]
    ).matrix
    m8_true = cm8.matrix.copy()
    m8_true[1, 1] += 0.06
    m8_true[4, 4] -= 0.05
    m8_slope = np.zeros_like(m8_true)
    for i in range(m8_true.shape[0]):
        for j in range(i + 1, m8_true.shape[0]):
            if abs(m8_true[i, j]) > 1e-4:
                m8_slope[i, j] = m8_slope[j, i] = 0.10 * m8_true[i, j]
    s11_8, s21_8, s22_8 = simulate_dispersive_coupling_matrix(
        m8_true, m8_slope, omega_norm=omega, sigma_loss=0.0015
    )
    cme8, eff8, meta8 = extract_asm_coupling_matrix_adaptive(
        freq_mhz=freq_mhz,
        s11=s11_8 * np.exp(2j * phi1),
        s21=s21_8 * np.exp(1j * (phi1 + phi2)),
        s22=s22_8 * np.exp(2j * phi2),
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=8,
        target_topology="folded",
        target_matrix=cm8,
    )
    assert meta8["used_dispersive_cme"] is True
    assert meta8["eff_rmse"] < cme8.complex_rmse
    assert float(np.linalg.norm(eff8 - m8_true)) < 0.12


def test_asm_v2_converges_on_strongly_coupled_dispersive_fine_em() -> None:
    """Closed-loop ASM v2 converges cleanly even with strong iris-to-cavity loading + wideband dispersion."""
    cm_star = synthesize_coupling_matrix(
        order=6, return_loss_db=20.0, topology="ct", transmission_zeros=[-1.5j, 1.8j]
    ).matrix
    f0, bw = 2400.0, 240.0  # 10% FBW
    nom = build_initial_physical_design(cm_star, center_freq_mhz=f0, bandwidth_mhz=bw)
    freq_mhz = np.linspace(f0 - 1.5 * bw, f0 + 1.5 * bw, 201)
    omega = bandpass_to_lowpass_omega(freq_mhz, f0, bw)
    fbw = bw / f0

    def dispersive_strong_loading_eval(design) -> FineEmEvaluation:
        m_em = cm_star.matrix.copy()
        n = design.order
        for i in range(1, n):
            rw = max(0.1, design.coupling_dims_mm[i - 1] / nom.coupling_dims_mm[i - 1])
            sgn = -1.0 if cm_star.matrix[i, i + 1] < 0 else 1.0
            m_em[i, i + 1] = m_em[i + 1, i] = sgn * abs(cm_star.matrix[i, i + 1]) * (1.12 * (rw**2.9))
        for idx_c, (ci, cj) in enumerate(design.cross_pairs):
            rc = max(0.1, design.cross_dims_mm[idx_c] / nom.cross_dims_mm[idx_c])
            sgn = -1.0 if cm_star.matrix[ci, cj] < 0 else 1.0
            m_em[ci, cj] = m_em[cj, ci] = sgn * abs(cm_star.matrix[ci, cj]) * (1.10 * (rc**2.8))
        r_in = max(0.1, design.port_dims_mm[0] / nom.port_dims_mm[0])
        r_out = max(0.1, design.port_dims_mm[1] / nom.port_dims_mm[1])
        m_em[0, 1] = m_em[1, 0] = abs(cm_star.matrix[0, 1]) * (0.90 * (r_in**0.95))
        m_em[n, n + 1] = m_em[n + 1, n] = abs(cm_star.matrix[n, n + 1]) * (0.90 * (r_out**0.95))
        for i in range(1, n + 1):
            dl = (design.resonator_lengths_mm[i - 1] - nom.resonator_lengths_mm[i - 1]) / nom.resonator_lengths_mm[i - 1]
            # Strong realistic iris & tap frequency loading
            load = -0.015
            if i > 1:
                load -= 0.0055 * ((design.coupling_dims_mm[i - 2] / nom.coupling_dims_mm[i - 2]) ** 2)
            if i < n:
                load -= 0.0055 * ((design.coupling_dims_mm[i - 1] / nom.coupling_dims_mm[i - 1]) ** 2)
            if i == 1:
                load -= 0.0050 * (r_in**1.5)
            elif i == n:
                load -= 0.0050 * (r_out**1.5)
            m_em[i, i] = cm_star.matrix[i, i] - (2.0 / fbw) * (-1.04 * dl + load)

        # Add linear wideband coupling dispersion M_slope = 0.09 * M_off
        m_slope = np.zeros_like(m_em)
        for i in range(n + 2):
            for j in range(i + 1, n + 2):
                if abs(m_em[i, j]) > 1e-4:
                    m_slope[i, j] = m_slope[j, i] = 0.09 * m_em[i, j]

        s11, s21, s22 = simulate_dispersive_coupling_matrix(m_em, m_slope, omega_norm=omega, sigma_loss=1.0 / (3500.0 * fbw))
        phi1 = 0.45 - 0.14 * omega
        phi2 = -0.55 - 0.14 * omega
        s11_p = s11 * np.exp(2j * phi1)
        s21_p = s21 * np.exp(1j * (phi1 + phi2))
        s22_p = s22 * np.exp(2j * phi2)
        s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_p), 1e-12))
        s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_p), 1e-12))
        pb = np.abs(omega) <= 0.92
        sb = np.abs(omega) >= 1.8
        return FineEmEvaluation(
            freq_mhz=freq_mhz,
            s11=s11_p,
            s21=s21_p,
            s22=s22_p,
            s11_db=s11_db,
            s21_db=s21_db,
            passband_rl_db=float(-np.max(s11_db[pb])),
            min_stopband_rej_db=float(-np.max(s21_db[sb])),
            measured_f0_mhz=f0,
            measured_bw_mhz=bw,
            effective_matrix=CouplingMatrix.from_array(m_em, cm_star.topology),
            unloaded_q=3500.0,
        )

    res = run_space_mapping(
        cm_star,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        target_rl_db=19.0,
        max_iterations=8,
        fine_evaluator=dispersive_strong_loading_eval,
        enable_margin_barrier=True,
        enable_design_centering=True,
        cnc_tolerance_mm=0.02,
    )
    assert res.final_rl_db >= 18.8
    assert res.final_rl_db > res.initial_rl_db + 12.0
    assert res.tolerance_margin_report is not None
    assert "worst_case_rl_db" in res.tolerance_margin_report


def test_adjoint_coarse_jacobian_matches_finite_difference_with_port_phase_nuisance() -> None:
    """Adjoint S-derivative inversion accurately recovers full B (including off-diagonals) despite d(phi)/dx != 0."""
    cm_star = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, topology="cq", transmission_zeros=[1.6j, -1.6j]
    ).matrix
    f0, bw = 2400.0, 120.0
    freq_mhz = np.linspace(f0 - 1.8 * bw, f0 + 1.8 * bw, 161)
    omega = bandpass_to_lowpass_omega(freq_mhz, f0, bw)
    fbw = bw / f0
    qu = 3000.0
    sigma = 1.0 / (qu * fbw)

    m0 = cm_star.matrix.copy()
    m_slope = np.zeros_like(m0)
    for i in range(m0.shape[0]):
        for j in range(i + 1, m0.shape[0]):
            if abs(m0[i, j]) > 1e-4:
                m_slope[i, j] = m_slope[j, i] = 0.06 * m0[i, j]

    # 4 representative variables: rod_1, iris_12, tap_1, cross_14
    var_kinds = ["rod", "iris_w", "tap", "cross_pen"]
    var_indices = [(0,), (0,), (0,), (0, 3)]
    # True physical Jacobian B_true (including iris-to-rod and tap-to-rod cross-loading!)
    B_true = np.array(
        [
            [2.40, 0.35, 0.22, 0.00],  # dM11 / d(rod1, iris12, tap1, cross14)
            [0.00, 0.45, 0.00, 0.00],  # dM12 / d(...)
            [0.00, 0.00, 0.32, 0.00],  # dMS1 / d(...)
            [0.00, 0.00, 0.00, -0.18],  # dM14 / d(...)
        ],
        dtype=np.float64,
    )
    # Strong port-phase derivatives when tap_1 moves (tests nuisance-column decoupling!)
    dphi10_dx = np.array([0.02, 0.0, 0.65, 0.0], dtype=np.float64)
    dtau1_dx = np.array([0.0, 0.0, -0.18, 0.0], dtype=np.float64)
    phi0 = (0.42, -0.11, -0.58, -0.09)

    def _eval_s(dx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dm_vec = B_true @ dx
        m_c = m0.copy()
        m_c[1, 1] += dm_vec[0]
        m_c[1, 2] = m_c[2, 1] = m_c[1, 2] + dm_vec[1]
        m_c[0, 1] = m_c[1, 0] = m_c[0, 1] + dm_vec[2]
        m_c[1, 4] = m_c[4, 1] = m_c[1, 4] + dm_vec[3]
        s11, s21, s22 = simulate_dispersive_coupling_matrix(m_c, m_slope, omega_norm=omega, sigma_loss=sigma)
        p1 = (phi0[0] + float(np.dot(dphi10_dx, dx))) + (phi0[1] + float(np.dot(dtau1_dx, dx))) * omega
        p2 = phi0[2] + phi0[3] * omega
        return s11 * np.exp(2j * p1), s21 * np.exp(1j * (p1 + p2)), s22 * np.exp(2j * p2)

    eps = 1e-6
    s_derivs: list[dict[str, np.ndarray] | None] = []
    for j in range(4):
        ej = np.zeros(4, dtype=np.float64)
        ej[j] = eps
        sp = _eval_s(ej)
        sm = _eval_s(-ej)
        s_derivs.append(
            {
                "ds11": (sp[0] - sm[0]) / (2.0 * eps),
                "ds21": (sp[1] - sm[1]) / (2.0 * eps),
                "ds22": (sp[2] - sm[2]) / (2.0 * eps),
            }
        )

    B_fallback = np.diag([2.0, 0.4, 0.3, -0.2])
    B_est, meta = compute_adjoint_coarse_jacobian(
        cm_extracted=CouplingMatrix.from_array(m0, "cq"),
        freq_mhz=freq_mhz,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        s_derivatives=s_derivs,
        var_kinds=var_kinds,
        var_indices=var_indices,
        B_fallback=B_fallback,
        port_phase=phi0,
        unloaded_q=qu,
        m_slope=m_slope,
        diag_sign_anchor=np.diag(B_fallback),
    )
    assert meta["cols_updated"] == 4
    assert meta["mean_fit_rel_err"] < 1e-3
    assert np.allclose(B_est, B_true, atol=2e-3, rtol=1e-2)

    # Corrupted column must cleanly retain its fallback column while valid columns still update
    rng = np.random.default_rng(7)
    s_derivs_noisy = list(s_derivs)
    s_derivs_noisy[2] = {
        "ds11": rng.standard_normal(freq_mhz.size) + 1j * rng.standard_normal(freq_mhz.size),
        "ds21": rng.standard_normal(freq_mhz.size) + 1j * rng.standard_normal(freq_mhz.size),
        "ds22": rng.standard_normal(freq_mhz.size) + 1j * rng.standard_normal(freq_mhz.size),
    }
    B_partial, meta_p = compute_adjoint_coarse_jacobian(
        cm_extracted=CouplingMatrix.from_array(m0, "cq"),
        freq_mhz=freq_mhz,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        s_derivatives=s_derivs_noisy,
        var_kinds=var_kinds,
        var_indices=var_indices,
        B_fallback=B_fallback,
        port_phase=phi0,
        unloaded_q=qu,
        m_slope=m_slope,
        diag_sign_anchor=np.diag(B_fallback),
    )
    assert meta_p["cols_updated"] == 3
    assert 2 not in meta_p["updated_indices"]
    assert np.allclose(B_partial[:, 2], B_fallback[:, 2])

    # P1-3 regression: omitting ds22 on an asymmetric variable must NOT fabricate ds22 == ds11
    s_derivs_no22 = [
        {"ds11": s_derivs[0]["ds11"], "ds21": s_derivs[0]["ds21"]},
        None,
        None,
        None,
    ]
    B_no22, meta_no22 = compute_adjoint_coarse_jacobian(
        cm_extracted=CouplingMatrix.from_array(m0, "cq"),
        freq_mhz=freq_mhz,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        s_derivatives=s_derivs_no22,
        var_kinds=var_kinds,
        var_indices=var_indices,
        B_fallback=B_fallback,
        port_phase=phi0,
        unloaded_q=qu,
        m_slope=m_slope,
        diag_sign_anchor=np.diag(B_fallback),
    )
    assert meta_no22["cols_updated"] == 1
    assert B_no22[0, 0] == pytest.approx(B_true[0, 0], rel=2e-2)


def test_aedt_worker_combine_even_odd_derivatives() -> None:
    """Even/Odd 1-port adjoint derivatives combine linearly into 2-port dS11, dS21, dS22."""
    even_d = {
        "freq_mhz": [2300.0, 2400.0, 2500.0],
        "vars": {
            "rod_L_1": {
                "ds11_re": [0.4, 0.2, -0.2],
                "ds11_im": [0.1, -0.3, 0.5],
            }
        },
    }
    odd_d = {
        "freq_mhz": [2300.0, 2400.0, 2500.0],
        "vars": {
            "rod_L_1": {
                "ds11_re": [-0.2, 0.6, 0.4],
                "ds11_im": [0.3, 0.1, -0.1],
            }
        },
    }
    comb = _combine_even_odd_derivatives(even_d, odd_d)
    assert comb is not None
    v = comb["vars"]["rod_L_1"]
    assert np.allclose(v["ds11_re"], [0.1, 0.4, 0.1])
    assert np.allclose(v["ds21_re"], [0.3, -0.2, -0.3])
    assert np.allclose(v["ds22_im"], v["ds11_im"])

    # Frequency mismatch returns None cleanly
    odd_bad = {"freq_mhz": [2300.0, 2405.0, 2500.0], "vars": odd_d["vars"]}
    assert _combine_even_odd_derivatives(even_d, odd_bad) is None


def test_aedt_worker_query_hfss_derivative_traces_port_names_and_si_units() -> None:
    """P1-1 regression: discovers Port1/Port2 excitations and converts SI Hz->MHz & 1/m->1/mm cleanly."""
    freqs_hz = [2.3e9, 2.35e9, 2.4e9, 2.45e9, 2.5e9]

    class _FakeSolData:
        def GetSweepValues(self, name: str, si_val: bool = True):
            return freqs_hz if si_val else [f * 1e-9 for f in freqs_hz]

        def GetSweepUnits(self, name: str) -> str:
            return "GHz"  # Display unit differs from SIValue=True Hz

        def GetRealDataValues(self, expr: str, si_val: bool = True):
            if "Port1" not in expr and "Port2" not in expr:
                return []
            if "rod_L1" in expr:
                # 120.0 (1/m) -> 0.12 (1/mm)
                return [120.0] * 5 if expr.startswith("re(") else [-40.0] * 5
            return []

        def GetDataUnits(self, expr: str) -> str:
            return "m^-1"

    class _FakeReport:
        def GetSolutionDataPerVariation(self, rep_type, sol_name, domain, ctxt, exprs):
            if any("Port1" in e for e in exprs):
                return [_FakeSolData()]
            return []

    class _FakeAn:
        def GetSweeps(self, setup: str):
            return ["Sweep1"]

    class _FakeBound:
        def GetExcitations(self):
            return ["Port1", "Wave Port", "Port2", "Wave Port"]

    class _FakeDesign:
        def GetModule(self, name: str):
            if name == "ReportSetup":
                return _FakeReport()
            if name == "AnalysisSetup":
                return _FakeAn()
            if name == "BoundarySetup":
                return _FakeBound()
            raise KeyError(name)

        def GetNominalVariation(self) -> str:
            return "rod_L1='22mm'"

    res = _query_hfss_derivative_traces(_FakeDesign(), ["rod_L1", "missing_var"], is_one_port=False)
    assert res is not None
    assert np.allclose(res["freq_mhz"], [2300.0, 2350.0, 2400.0, 2450.0, 2500.0])
    assert "rod_L1" in res["vars"]
    assert "missing_var" not in res["vars"]
    assert np.allclose(res["vars"]["rod_L1"]["ds11_re"], [0.12] * 5)
    assert np.allclose(res["vars"]["rod_L1"]["ds11_im"], [-0.04] * 5)


def test_margin_barrier_lm_step_zero_interior_perturbation_and_edge_pullback() -> None:
    """Smooth margin barrier leaves interior steps bitwise identical and brakes moves into danger margins."""
    B = np.array([[2.0, 0.2], [0.1, 1.5]], dtype=np.float64)
    f_res = np.array([-0.2, -0.15], dtype=np.float64)
    lo = np.array([5.0, 2.0], dtype=np.float64)
    hi = np.array([15.0, 10.0], dtype=np.float64)
    max_steps = np.array([1.0, 1.0], dtype=np.float64)
    m_lo, m_hi = compute_default_safety_margins(["rod", "iris_w"], lo, hi)

    # Well inside safe interior: must match standard LM step identically
    x_interior = np.array([10.0, 6.0], dtype=np.float64)
    dx_std = solve_trust_region_lm_step(B, f_res, max_steps, lam=0.03, trust_radius=1.0)
    dx_bar = solve_margin_barrier_lm_step(
        B, f_res, x_interior, lo, hi, max_steps, margin_lo=m_lo, margin_hi=m_hi, lam=0.03, trust_radius=1.0
    )
    assert np.array_equal(dx_bar, dx_std)

    # Near upper safety ceiling: barrier must softly reduce outward motion into [hi - m_hi, hi]
    x_near_hi = np.array([hi[0] - 0.1 * m_hi[0], 6.0], dtype=np.float64)
    dx_edge = solve_margin_barrier_lm_step(
        B,
        f_res,
        x_near_hi,
        lo,
        hi,
        max_steps,
        margin_lo=m_lo,
        margin_hi=m_hi,
        barrier_weight=0.25,
        lam=0.03,
        trust_radius=1.0,
    )
    assert dx_edge[0] < dx_std[0]

    # P0-2 regression (a): healthy inward escape from inside [hi - m_hi, hi] MUST NOT be braked!
    f_inward = np.array([+0.8, 0.0], dtype=np.float64)  # wants dx[0] < 0 back into interior
    dx_in_std = solve_trust_region_lm_step(B, f_inward, max_steps, lam=0.03, trust_radius=1.0)
    dx_in_bar = solve_margin_barrier_lm_step(
        B,
        f_inward,
        x_near_hi,
        lo,
        hi,
        max_steps,
        margin_lo=m_lo,
        margin_hi=m_hi,
        barrier_weight=0.25,
        lam=0.03,
        trust_radius=1.0,
    )
    assert np.array_equal(dx_in_bar, dx_in_std)

    # P0-2 regression (b): low-sensitivity iris_w (||B||=0.14) with real deficit must STILL reach hi - 0.08
    # so Stage-2 Coupling-Screw Escalation is never blocked by unscaled Hessian dominance.
    B_iris = np.array([[0.14]], dtype=np.float64)
    f_deficit = np.array([-0.25], dtype=np.float64)
    x_iris = np.array([22.60], dtype=np.float64)
    dx_iris = solve_margin_barrier_lm_step(
        B_iris,
        f_deficit,
        x_iris,
        np.array([4.0]),
        np.array([22.80]),
        np.array([1.2]),
        margin_lo=np.array([0.15]),
        margin_hi=np.array([0.20]),
        barrier_weight=0.06,
        lam=0.03,
        trust_radius=1.0,
    )
    assert float(np.clip(x_iris[0] + dx_iris[0], 4.0, 22.80)) >= 22.80 - 0.08


def test_tolerance_margin_report_and_yield_centering_shift() -> None:
    """Tolerance report flags sensitivity and Design Centering lifts worst-case +/-0.02mm passband RL."""
    cm_star = synthesize_coupling_matrix(
        order=4, return_loss_db=22.0, topology="inline", transmission_zeros=[]
    ).matrix
    f0, bw = 2400.0, 100.0
    # Slightly off-center nominal matrix: nominal RL still >=20 dB, but skewed toward one edge of the tolerance box
    m_skew = cm_star.matrix.copy()
    m_skew[1, 1] += 0.030
    m_skew[4, 4] += 0.030
    cm_skew = CouplingMatrix.from_array(m_skew, "inline")
    sim = simulate_coupling_matrix(
        cm_skew, center_freq_mhz=f0, bandwidth_mhz=bw, num_points=181, span_factor=2.5, unloaded_q=4000.0
    )
    # 5 physical variables: rod1..4 + tap1
    var_names = ["rod_1", "rod_2", "rod_3", "rod_4", "tap_1"]
    var_kinds = ["rod", "rod", "rod", "rod", "tap"]
    var_indices = [(0,), (1,), (2,), (3,), (0,)]
    B = np.diag([2.8, 2.8, 2.8, 2.8, 0.35])

    report = evaluate_tolerance_margin_report(
        cm_extracted=cm_skew,
        B=B,
        var_names=var_names,
        var_kinds=var_kinds,
        var_indices=var_indices,
        freq_mhz=sim.freq_mhz,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        cnc_tolerance_mm=0.02,
        target_rl_db=20.0,
        unloaded_q=4000.0,
        s11_fine_deemb=sim.s11,
    )
    assert report["nominal_rl_db"] >= 19.0
    assert report["worst_case_rl_db"] < report["nominal_rl_db"]
    assert len(report["most_sensitive_vars"]) == 5

    x_cur = np.array([25.0, 25.0, 25.0, 25.0, 6.0], dtype=np.float64)
    dx_c, diag = compute_yield_centering_shift(
        x_cur=x_cur,
        lo=np.array([20.0, 20.0, 20.0, 20.0, 2.0]),
        hi=np.array([30.0, 30.0, 30.0, 30.0, 12.0]),
        max_steps=np.array([0.8, 0.8, 0.8, 0.8, 0.8]),
        cm_extracted=cm_skew,
        B=B,
        var_kinds=var_kinds,
        var_indices=var_indices,
        freq_mhz=sim.freq_mhz,
        s11_fine_deemb=sim.s11,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        cnc_tolerance_mm=0.02,
        target_rl_db=20.0,
        unloaded_q=4000.0,
    )
    assert diag["applied"] == 1.0
    assert diag["worst_rl_gain_db"] >= 0.35
    assert diag["centered_worst_rl_db"] > diag["base_worst_rl_db"]
    assert dx_c[0] < 0.0 and dx_c[3] < 0.0

    # P1-2 regression: N=6 filter with ALL 6 cavities uniformly skewed must center all >3 cavities cleanly
    cm6 = synthesize_coupling_matrix(order=6, return_loss_db=22.0, topology="inline", transmission_zeros=[]).matrix
    m6_skew = cm6.matrix.copy()
    for i_r in range(1, 7):
        m6_skew[i_r, i_r] += 0.030
    cm6_skew = CouplingMatrix.from_array(m6_skew, "inline")
    sim6 = simulate_coupling_matrix(
        cm6_skew, center_freq_mhz=f0, bandwidth_mhz=bw, num_points=181, span_factor=2.5, unloaded_q=4000.0
    )
    dx6, diag6 = compute_yield_centering_shift(
        x_cur=np.full(6, 25.0),
        lo=np.full(6, 20.0),
        hi=np.full(6, 30.0),
        max_steps=np.full(6, 0.8),
        cm_extracted=cm6_skew,
        B=np.diag([2.8] * 6),
        var_kinds=["rod"] * 6,
        var_indices=[(i,) for i in range(6)],
        freq_mhz=sim6.freq_mhz,
        s11_fine_deemb=sim6.s11,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        cnc_tolerance_mm=0.02,
        target_rl_db=19.0,
        unloaded_q=4000.0,
    )
    assert diag6["applied"] == 1.0
    assert diag6["centered_worst_rl_db"] > diag6["base_worst_rl_db"] + 0.5
    assert np.all(dx6 < 0.0)


def test_hfss_auto_asm_mock_worker_adjoint_and_design_centering(tmp_path: Path) -> None:
    """Closed-loop Auto-ASM with adjoint derivatives + margin barrier + design centering converges cleanly."""
    cm_star = synthesize_coupling_matrix(
        order=4, return_loss_db=22.0, topology="inline", transmission_zeros=[]
    ).matrix
    f0, bw = 2400.0, 100.0
    freq_mhz = np.linspace(f0 - 1.8 * bw, f0 + 1.8 * bw, 161)

    payload = {
        "order": 4,
        "center_freq_mhz": f0,
        "bandwidth_mhz": bw,
        "topology": "inline",
        "cavity_width_mm": 24.0,
        "cavity_height_mm": 28.0,
        "rod_diameter_mm": 6.5,
        "rod_lengths_mm": [22.0, 22.0, 22.0, 22.0],
        "iris_widths_mm": [9.0, 7.5, 9.0],
        "tap_heights_mm": [6.0, 6.0],
        "tuning_screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
        "iris_screw_depths_mm": [0.0, 0.0, 0.0],
        "wall_thickness_mm": 2.0,
        "iris_thickness_mm": 2.0,
        "port_wall": "end_wall",
    }

    # True plant targets using exact HFSS variable names emitted by build_asm_variable_plan
    x_true = {
        "rod_L1": 22.14,
        "rod_L2": 21.88,
        "rod_L3": 21.88,
        "rod_L4": 22.14,
        "iris_w_1_2": 9.45,
        "iris_w_2_3": 7.95,
        "iris_w_3_4": 9.45,
        "tap_h_in": 6.45,
        "tap_h_out": 6.45,
    }

    def _eval_plant(var_vals: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = cm_star.matrix.copy()
        for r_i in range(4):
            rl = var_vals.get(f"rod_L{r_i + 1}", x_true[f"rod_L{r_i + 1}"])
            m[r_i + 1, r_i + 1] = 2.6 * (rl - x_true[f"rod_L{r_i + 1}"])
        for k_i in range(3):
            iw = var_vals.get(f"iris_w_{k_i + 1}_{k_i + 2}", x_true[f"iris_w_{k_i + 1}_{k_i + 2}"])
            delta_iw = iw - x_true[f"iris_w_{k_i + 1}_{k_i + 2}"]
            m[k_i + 1, k_i + 2] = m[k_i + 2, k_i + 1] = cm_star.matrix[k_i + 1, k_i + 2] + 0.14 * delta_iw
            # Realistic iris-to-adjacent-cavity frequency loading
            m[k_i + 1, k_i + 1] += 0.08 * delta_iw
            m[k_i + 2, k_i + 2] += 0.08 * delta_iw
        t1 = var_vals.get("tap_h_in", x_true["tap_h_in"])
        t2 = var_vals.get("tap_h_out", x_true["tap_h_out"])
        m[0, 1] = m[1, 0] = cm_star.matrix[0, 1] + 0.18 * (t1 - x_true["tap_h_in"])
        m[4, 5] = m[5, 4] = cm_star.matrix[4, 5] + 0.18 * (t2 - x_true["tap_h_out"])
        sim = simulate_coupling_matrix(
            CouplingMatrix.from_array(m, "inline"),
            center_freq_mhz=f0,
            bandwidth_mhz=bw,
            freq_mhz=freq_mhz,
            unloaded_q=4500.0,
        )
        return sim.s11, sim.s21, sim.s22

    class _MockAdjointWorker:
        def start(self) -> dict[str, object]:
            return {"ok": True}

        def init_project(self, **kwargs) -> dict[str, object]:
            return {"ok": True}

        def rebuild_stage(self, **kwargs) -> dict[str, object]:
            return {"ok": True}

        def solve(
            self,
            *,
            variables: dict[str, str],
            s2p_out: str,
            max_delta_s: float | None = None,
            max_passes: int | None = None,
            enable_derivatives: bool = False,
            derivative_vars: list[str] | None = None,
            derivatives_out: str | None = None,
        ) -> dict[str, object]:
            vals = {k: float(str(v).replace("mm", "").strip()) for k, v in variables.items()}
            s11, s21, s22 = _eval_plant(vals)
            lines = ["# MHz S RI R 50"]
            for i_f, fm in enumerate(freq_mhz):
                lines.append(
                    f"{fm:.6f} {s11[i_f].real:.8e} {s11[i_f].imag:.8e} "
                    f"{s21[i_f].real:.8e} {s21[i_f].imag:.8e} "
                    f"{s21[i_f].real:.8e} {s21[i_f].imag:.8e} "
                    f"{s22[i_f].real:.8e} {s22[i_f].imag:.8e}"
                )
            Path(s2p_out).write_text("\n".join(lines) + "\n", encoding="utf-8")

            saved_deriv = ""
            if enable_derivatives and derivative_vars and derivatives_out:
                eps = 1e-5
                vars_d: dict[str, dict[str, list[float]]] = {}
                for vn in derivative_vars:
                    vp = dict(vals)
                    vm = dict(vals)
                    vp[vn] = vals[vn] + eps
                    vm[vn] = vals[vn] - eps
                    sp = _eval_plant(vp)
                    sm = _eval_plant(vm)
                    ds11 = (sp[0] - sm[0]) / (2.0 * eps)
                    ds21 = (sp[1] - sm[1]) / (2.0 * eps)
                    ds22 = (sp[2] - sm[2]) / (2.0 * eps)
                    vars_d[vn] = {
                        "ds11_re": ds11.real.tolist(),
                        "ds11_im": ds11.imag.tolist(),
                        "ds21_re": ds21.real.tolist(),
                        "ds21_im": ds21.imag.tolist(),
                        "ds22_re": ds22.real.tolist(),
                        "ds22_im": ds22.imag.tolist(),
                    }
                Path(derivatives_out).write_text(
                    json.dumps({"freq_mhz": freq_mhz.tolist(), "vars": vars_d}),
                    encoding="utf-8",
                )
                saved_deriv = derivatives_out

            return {"ok": True, "elapsed_s": 0.05, "s2p_out": s2p_out, "derivatives_out": saved_deriv}

        def apply_vars(self, *, variables: dict[str, str]) -> dict[str, object]:
            return {"ok": True}

        def prune_non_nominal(self) -> dict[str, object]:
            return {"ok": True}

        def verify_full(self, **kwargs) -> dict[str, object]:
            return {"ok": True}

        def close(self) -> None:
            return None

    mgr = HfssAutoAsmManager(exports_root=tmp_path)
    started = mgr.start_job(
        payload=payload,
        target_matrix=cm_star.matrix,
        topology="inline",
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        target_rl_db=20.0,
        max_iterations=6,
        half_symmetry=True,
        verify_full_model=False,
        worker_factory=lambda _dir: _MockAdjointWorker(),
        use_adjoint_derivatives=True,
        enable_margin_barrier=True,
        enable_design_centering=True,
        cnc_tolerance_mm=0.02,
    )
    job_id = started["job_id"]
    deadline = time.time() + 30.0
    st = mgr.get_job(job_id)
    while st["status"] in ("starting", "running", "verifying_full") and time.time() < deadline:
        time.sleep(0.05)
        st = mgr.get_job(job_id)

    assert st["status"] == "completed", st.get("error")
    assert st["converged"] is True
    assert st["used_adjoint_derivatives"] is True
    assert st["best_rl_db"] is not None and st["best_rl_db"] >= 20.0
    assert st["tolerance_margin_report"] is not None
    assert "worst_case_rl_db" in st["tolerance_margin_report"]
    # P2-1 regression: ALL active variable columns (rod, iris, tap) must update via adjoint derivatives!
    assert any(h.get("adjoint_cols_updated", 0) == len(st["active_vars"]) for h in st["history"])


def test_planar_auto_asm_start_route_accepts_default_v2_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0-1 regression: planar/SIW POST /api/v1/em/hfss/auto-asm/start must not raise TypeError."""
    from fastapi.testclient import TestClient

    from app.main import app
    from app.routers import em_hfss as em_hfss_router

    captured: dict[str, object] = {}

    def _fake_planar_start_job(**kwargs):
        captured.update(kwargs)
        return {"job_id": "planar_test_001", "status": "starting"}

    monkeypatch.setattr(em_hfss_router.planar_asm_manager, "start_job", _fake_planar_start_job)
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline", transmission_zeros=[]).matrix
    client = TestClient(app)
    resp = client.post(
        "/api/v1/em/hfss/auto-asm/start",
        json={
            "filter_kind": "siw_cavity",
            "order": 4,
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 500.0,
            "matrix": cm4.matrix.tolist(),
            "topology": "inline",
            "substrate_er": 3.55,
            "substrate_height_mm": 0.508,
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["job_id"] == "planar_test_001"
    assert captured["use_adjoint_derivatives"] is False
    assert captured["enable_margin_barrier"] is True
    assert captured["enable_design_centering"] is False
    assert float(captured["cnc_tolerance_mm"]) > 0.0
