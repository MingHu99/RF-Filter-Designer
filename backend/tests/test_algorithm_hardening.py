"""Comprehensive regression tests for P0/P1/P2 algorithm hardening & modularization."""

from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import pytest

from app.core.analysis import compute_power_handling, run_cnc_tolerance_analysis
from app.core.asm_math import (
    compute_osm_target_shift,
    compute_yield_centering_shift,
    update_sparse_scaled_broyden,
)
from app.core.cme import extract_coupling_matrix
from app.core.dispersive_cme import (
    extract_dispersive_coupling_matrix,
    simulate_dispersive_coupling_matrix,
)
from app.core.matrix import CouplingMatrix, canonicalize_signs
from app.core.polynomials import predistort_polynomials, synthesize_polynomials
from app.core.response import simulate_coupling_matrix
from app.core.synth import is_ct_topology, synthesize_coupling_matrix, synthesize_transversal
from app.core.topology_opt import box_section_mask, synthesize_arbitrary_topology
from app.services.eviction import prune_terminal_dict
from app.services.hfss_auto_asm import AutoAsmJobState, PersistentAedtWorker
from app.services.planar_asm import (
    PlanarAsmVarSpec,
    build_initial_jacobian,
    detect_oof_frequency_shift_scale,
)


def test_auto_asm_job_state_started_at_prunes_cleanly() -> None:
    """P0 regression: AutoAsmJobState must define started_at so prune_terminal_dict never raises AttributeError."""
    jobs: dict[str, AutoAsmJobState] = {}
    for idx in range(5):
        st = AutoAsmJobState(
            job_id=f"asm_{idx}",
            job_dir=Path(f"job_{idx}"),
            project_path=f"job_{idx}/test.aedt",
            mode="design_screwless",
            half_symmetry=True,
            target_rl_db=20.0,
            max_iterations=6,
            status="completed",
        )
        assert isinstance(st.started_at, float) and st.started_at > 0.0
        st.started_at = time.time() - (10.0 - idx)
        jobs[st.job_id] = st

    evicted = prune_terminal_dict(
        jobs,
        max_terminal=2,
        ttl_s=86400.0,
        is_terminal=lambda s: s.status in ("converged", "completed", "stopped", "failed"),
        get_timestamp=lambda s: s.started_at,
    )
    assert len(evicted) == 3
    assert set(jobs.keys()) == {"asm_3", "asm_4"}


def test_broyden_offdiag_cap_scales_by_column_anchor_not_row_anchor() -> None:
    """P0 regression: Huge rod row anchor must not let an iris column off-diagonal explode to +-85/mm."""
    b_init = np.diag([100.0, 0.2])
    dx = np.array([0.0, 0.05], dtype=np.float64)
    df = np.array([25.0, 0.01], dtype=np.float64)  # huge spurious dM11/d(iris) = +500/mm
    anchor = np.array([100.0, 0.2], dtype=np.float64)
    scales = np.array([0.01, 5.0], dtype=np.float64)
    mask = np.ones((2, 2), dtype=bool)

    b_upd = update_sparse_scaled_broyden(
        b_init,
        dx,
        df,
        scales,
        sparsity_mask=mask,
        damping=1.0,
        diag_sign_anchor=anchor,
        max_offdiag_ratio=0.85,
    )
    # Column 1 anchor is 0.2 -> cap = 0.85 * max(0.2, 0.25) = 0.2125 (NOT 0.85 * 100 = 85.0!)
    assert abs(float(b_upd[0, 1])) <= 0.2125 + 1e-9


def test_planar_asm_waveguide_dispersion_jacobian_and_oof_s11_fallback() -> None:
    """Waveguide iris Jacobian applies 0.55 dispersion scaling, and OOF falls back to S11 when |S21| < -28 dB."""
    plan = [
        PlanarAsmVarSpec(
            name="wg_cav_len_1",
            kind="cav_dim",
            indices=(0,),
            cm_pairs=((1, 1),),
            init_val=15.0,
            lo=10.0,
            hi=20.0,
            max_step=0.5,
        ),
        PlanarAsmVarSpec(
            name="wg_iris_1_2",
            kind="iris_w",
            indices=(0,),
            cm_pairs=((1, 2),),
            init_val=8.0,
            lo=3.0,
            hi=15.0,
            max_step=0.5,
        ),
    ]
    xc_star = np.array([0.0, 0.85], dtype=np.float64)
    b_planar = build_initial_jacobian(plan, xc_star, fbw=0.05, filter_kind="microstrip_hairpin")
    b_wg = build_initial_jacobian(plan, xc_star, fbw=0.05, filter_kind="waveguide_iris")
    assert b_wg[0, 0] == pytest.approx(0.55 * b_planar[0, 0], rel=1e-6)

    # Severely under-coupled & detuned filter: peak |S21| < -32 dB, but S11 dips clearly at 2520 MHz
    f0, bw = 2400.0, 100.0
    freq_mhz = np.linspace(2150.0, 2650.0, 201)
    s21_weak = np.full_like(freq_mhz, 10.0 ** (-35.0 / 20.0), dtype=np.complex128)
    s11_dip = np.exp(-1j * 0.02 * (freq_mhz - 2400.0)) * (
        1.0 - 0.55 * np.exp(-0.5 * ((freq_mhz - 2520.0) / 18.0) ** 2)
    )
    is_oof, scale, f_meas = detect_oof_frequency_shift_scale(
        freq_mhz,
        s21_weak,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        s11=s11_dip,
    )
    assert is_oof is True
    assert abs(f_meas - 2520.0) < 25.0
    assert scale > 1.02


def test_cme_large_tau_deembedding_and_dispersive_analytical_jacobian() -> None:
    """CME handles |tau| > 25 rad/omega delays and dispersive CME analytical Jacobian fits accurately."""
    cm = synthesize_coupling_matrix(4, 20.0, [1.6j, -1.6j], topology="cq").matrix
    f0, bw = 2400.0, 120.0
    sim = simulate_coupling_matrix(cm, center_freq_mhz=f0, bandwidth_mhz=bw, num_points=401, unloaded_q=3000.0)
    w = sim.omega_norm

    # Long coaxial feedlines producing |tau| = 36 > old hard-coded 25 bound!
    phi1 = 0.4 - 36.0 * w
    phi2 = -0.5 - 32.0 * w
    cme = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11 * np.exp(2j * phi1),
        s21=sim.s21 * np.exp(1j * (phi1 + phi2)),
        s22=sim.s22 * np.exp(2j * phi2),
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=4,
        target_topology="cq",
        target_matrix=cm,
        remove_port_phase=True,
    )
    assert cme.complex_rmse < 2e-3
    assert abs(cme.port_phase.port1_slope_rad_per_omega - (-36.0)) < 0.5
    assert abs(cme.port_phase.port2_slope_rad_per_omega - (-32.0)) < 0.5

    # Dispersive CME with allow_io_dispersion=False strictly freezes port slopes at 0 and keeps PD I+M_slope_rr
    m0 = cm.matrix.copy()
    ms = np.zeros_like(m0)
    for i in range(1, 5):
        for j in range(i + 1, 5):
            if abs(m0[i, j]) > 1e-4:
                ms[i, j] = ms[j, i] = 0.12 * m0[i, j]
    s11_d, s21_d, s22_d = simulate_dispersive_coupling_matrix(m0, ms, omega_norm=w, sigma_loss=0.002)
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
    ms_fit = np.asarray(disp["m_slope_matrix"], dtype=np.float64)
    assert disp["dispersive_rmse"] < 2e-3
    assert abs(float(ms_fit[0, 1])) < 1e-10 and abs(float(ms_fit[4, 5])) < 1e-10
    assert float(np.min(np.linalg.eigvalsh(np.eye(4) + ms_fit[1:5, 1:5]))) >= 0.05 - 1e-9


def test_high_order_cameron_degree_n_factorization_n4_ct_and_isolated_sign_canon() -> None:
    """High-order N=14 degree-N factorization, predistorted pivoting, N=4 CT, and Phase-2 sign canonicalization."""
    # 1. N=14 generalized Chebyshev with 4 TZs via Cameron degree-N Q(s) factorization
    poly14 = synthesize_polynomials(
        order=14,
        return_loss_db=22.0,
        transmission_zeros=[1.3j, -1.3j, 1.8j, -1.8j],
    )
    assert len(poly14.poles) == 14
    assert all(p.real < 0.0 for p in poly14.poles)
    w = np.linspace(-3.0, 3.0, 301)
    s = 1j * w
    e = np.polyval(poly14.e_coeffs, s)
    f = np.polyval(poly14.f_coeffs, s)
    p = np.polyval(poly14.p_coeffs, s)
    fk_err = float(np.max(np.abs(np.abs(f / (poly14.eps_r * e)) ** 2 + np.abs(p / (poly14.eps * e)) ** 2 - 1.0)))
    assert fk_err < 1e-11

    # 2. Asymmetric predistorted filter transversal synthesis (exercises r11/r22 pivoting)
    poly4 = synthesize_polynomials(order=4, return_loss_db=20.0, transmission_zeros=[1.8j])
    poly4_pre, _ = predistort_polynomials(poly4, unloaded_q=800.0, center_freq_mhz=2400.0, bandwidth_mhz=100.0)
    tr_pre = synthesize_transversal(poly4_pre)
    sim_pre = simulate_coupling_matrix(tr_pre, omega_norm=w)
    s11_poly = -np.polyval(poly4_pre.f_coeffs, s) / (poly4_pre.eps_r * np.polyval(poly4_pre.e_coeffs, s))
    s21_poly = np.polyval(poly4_pre.p_coeffs, s) / (poly4_pre.eps * np.polyval(poly4_pre.e_coeffs, s))
    assert float(np.max(np.abs(sim_pre.s11 - s11_poly))) < 1e-9
    assert float(np.max(np.abs(np.abs(sim_pre.s21) - np.abs(s21_poly)))) < 1e-9

    # 3. N=4 CT numerical fallback (previously gated at order >= 5)
    ct4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[1.7j], topology="ct")
    assert ct4.matrix.topology == "ct"
    assert is_ct_topology(ct4.matrix)

    # 4. canonicalize_signs Phase-2 anchors an isolated resonator with zero sequential neighbors
    m_iso = np.zeros((6, 6), dtype=np.float64)
    m_iso[0, 1] = m_iso[1, 0] = 1.0
    m_iso[1, 2] = m_iso[2, 1] = 0.8
    m_iso[1, 3] = m_iso[3, 1] = -0.6  # R3 has NO sequential neighbor (M23 == M34 == 0)
    m_iso[2, 4] = m_iso[4, 2] = 0.7
    m_iso[4, 5] = m_iso[5, 4] = 1.0
    cm_canon = canonicalize_signs(CouplingMatrix.from_array(m_iso, "custom"))
    assert float(cm_canon.matrix[1, 3]) > 0.0


def test_vectorized_power_handling_group_delay_tz_and_yield_centering() -> None:
    """Verify TZ group-delay spike suppression, bidirectional power handling, and vectorized OSM/yield."""
    # 1. Exact TZ on frequency grid must not create +-1e6 ns group-delay spike
    cm4 = synthesize_coupling_matrix(4, 20.0, [1.5j, -1.5j], topology="cq").matrix
    w_with_tz = np.array([-2.0, -1.5, -1.0, 0.0, 1.0, 1.5, 2.0], dtype=np.float64)
    sim_tz = simulate_coupling_matrix(cm4, center_freq_mhz=2400.0, bandwidth_mhz=100.0, omega_norm=w_with_tz)
    assert np.all(np.isfinite(sim_tz.group_delay_ns))
    assert float(np.max(np.abs(sim_tz.group_delay_ns))) < 100.0

    # 2. Bidirectional power handling selects bottleneck by peak stored energy
    pw = compute_power_handling(cm4, center_freq_mhz=2400.0, bandwidth_mhz=100.0, unloaded_q=3000.0)
    assert pw.bottleneck_resonator == pw.resonator_labels[int(np.argmax(pw.peak_energy_nj_per_w))]

    # 3. Vectorized CNC tolerance maps active-only iris widths 1-to-1 with zero Jensen gap
    cnc_full = run_cnc_tolerance_analysis(
        cm4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        rod_lengths_mm=[24.0] * 4,
        cavity_height_mm=28.0,
        tuning_screw_diameters_mm=[3.0] * 4,
        tuning_screw_depths_mm=[1.0] * 4,
        iris_widths_mm=[12.0, 8.0, 12.0],
        num_samples=60,
        seed=7,
    )
    assert float(np.max(cnc_full.mc_result.s21_p95_db)) <= 1e-4

    # 4. Vectorized OSM & Yield Centering produce finite improvements quickly
    sim = simulate_coupling_matrix(cm4, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=121, unloaded_q=3000.0)
    ds = 0.06 * (sim.s11 / np.maximum(np.abs(sim.s11), 1e-6))
    _, osm_diag = compute_osm_target_shift(
        cm4,
        cm4,
        freq_mhz=sim.freq_mhz,
        s11_fine_deemb=sim.s11 + ds,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        unloaded_q=3000.0,
        target_rl_db=20.0,
    )
    assert osm_diag["applied"] == 1.0

    # Asymmetric perturbation so yield centering has room to improve worst-case corner RL
    m_det = cm4.matrix.copy()
    m_det[1, 1] += 0.05
    sim_d = simulate_coupling_matrix(
        CouplingMatrix.from_array(m_det, "cq"),
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        num_points=121,
        unloaded_q=3000.0,
    )
    dx_c, yc_diag = compute_yield_centering_shift(
        cm_extracted=CouplingMatrix.from_array(m_det, "cq"),
        B=np.diag([2.5, 2.5]),
        x_cur=np.array([22.0, 22.0]),
        lo=np.array([18.0, 18.0]),
        hi=np.array([26.0, 26.0]),
        max_steps=np.array([0.4, 0.4]),
        var_kinds=["rod", "rod"],
        var_indices=[(0,), (1,)],
        freq_mhz=sim_d.freq_mhz,
        s11_fine_deemb=sim_d.s11,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        cnc_tolerance_mm=0.02,
        target_rl_db=18.0,
        unloaded_q=3000.0,
        paired_symmetry=True,
    )
    assert dx_c.shape == (2,)
    assert np.all(np.isfinite(dx_c))
    assert "base_worst_rl_db" in yc_diag


def test_modularized_facades_preserve_exports_and_zero_io() -> None:
    """Verify Stage 5 extracted modules preserve backward-compatible exports and Zero-IO invariants."""
    from app.core import dimension, dimension_planar, dimension_waveguide
    from app.services import aedt_worker_client

    assert PersistentAedtWorker is aedt_worker_client.PersistentAedtWorker
    assert dimension.microstrip_analyze is dimension_planar.microstrip_analyze
    assert dimension.dimension_stepped_impedance_lpf is dimension_planar.dimension_stepped_impedance_lpf
    assert dimension.dimension_waveguide_rect is dimension_waveguide.dimension_waveguide_rect
    assert dimension.dimension_siw is dimension_waveguide.dimension_siw

    # Verify extracted core modules stay strictly Zero-IO and defer scipy
    core_dir = Path(__file__).resolve().parents[1] / "app" / "core"
    forbidden = {"fastapi", "starlette", "httpx", "skrf", "sqlite3", "pathlib", "io", "os", "scipy"}
    for fname in ("dimension_planar.py", "dimension_waveguide.py"):
        tree = ast.parse((core_dir / fname).read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        assert not (top_imports & forbidden), f"{fname} had forbidden top-level imports: {top_imports & forbidden}"

    # Verify Schur-eigh cached topology_opt converges cleanly on Box N=4
    poly4 = synthesize_polynomials(4, 20.0, [1.5j])
    res_box4 = synthesize_arbitrary_topology(poly4, box_section_mask(4), topology_name="box")
    assert res_box4.converged and res_box4.cost < 1e-10


def test_wave4_microstrip_tapped_gap_and_narrowband_brent_regression() -> None:
    """P0 #1 & P2 #12: Tapped microstrip staircase uses right-half width wb; narrowband 0.5% FBW succeeds."""
    from app.core.dimension_planar import dimension_microstrip_coupled_line
    from app.core.planar_synth import synthesize_microstrip_filter
    from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth

    cm4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix

    # Wideband tapped N=4 on RO4350B & RT/duroid 5880 must have exact positive inter-resonator gaps (zero overlap)
    for preset in ("rogers_4350b", "rogers_5880"):
        ms = synthesize_microstrip_filter(
            cm4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=720.0,
            filter_kind="microstrip_coupled_line",
            feed_mode="tapped",
            substrate_preset=preset,
        )
        params = microstrip_params_from_synth(ms)
        mdl = build_microstrip_filter_model(params)
        assert mdl.is_watertight
        res_polys = [
            p.primitives[0].points_xy
            for p in mdl.parts
            if p.id.startswith("resonator_")
        ]
        assert len(res_polys) == 4
        # Compare right-half bottom of resonator r against top of resonator r+1
        for r in range(3):
            p_cur = res_polys[r]
            p_nxt = res_polys[r + 1]
            # Right half of resonator r has largest x coordinates; its bottom y is min y among vertices with x == max_x
            max_x = max(pt[0] for pt in p_cur)
            y_right_bot = min(pt[1] for pt in p_cur if abs(pt[0] - max_x) < 1e-6)
            y_nxt_top = max(pt[1] for pt in p_nxt)
            actual_gap = y_right_bot - y_nxt_top
            assert actual_gap > 0.0
            assert actual_gap == pytest.approx(params.gaps_mm[r], abs=1e-4)

    # P2 #12: Narrowband 0.5% FBW (12 MHz @ 2400 MHz) on RT/duroid 5880 must NOT crash or bogus-switch to tapped
    cl_nb = dimension_microstrip_coupled_line(
        cm4, center_freq_mhz=2400.0, bandwidth_mhz=12.0, er=2.2, height_mm=0.508, tapped_io=False
    )
    assert len(cl_nb.sections) == 5
    assert all(s.gap_mm > 0.0 for s in cl_nb.sections)
    ms_nb = synthesize_microstrip_filter(
        cm4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=12.0,
        filter_kind="microstrip_coupled_line",
        feed_mode="auto",
        substrate_preset="rogers_5880",
    )
    assert ms_nb.feed_mode == "coupled"


def test_wave4_high_order_synth_wg_qu_td_dispersive_and_spec_wizard() -> None:
    """P1 #3, #4, #5, #9, #10: High-order Butterworth/Elliptic, WG TE111 Qu, even-N LP TD, dispersive CME & spec wizard."""
    from app.core.analysis import compute_time_domain
    from app.core.dimension_waveguide import dimension_waveguide_circular
    from app.core.response import bandpass_to_lowpass_omega
    from app.core.spec_wizard import StopbandConstraint, recommend_filter_spec

    # P1 #3: High-order Butterworth (N=16, 18, 20) & Elliptic (N=20) converge with exact unitarity
    w_test = np.linspace(-2.0, 2.0, 41)
    for proto, order, tzs in (
        ("butterworth", 16, []),
        ("butterworth", 20, []),
        ("elliptic", 20, []),
    ):
        out = synthesize_coupling_matrix(order=order, return_loss_db=20.0, transmission_zeros=tzs, prototype=proto)
        sim = simulate_coupling_matrix(out.matrix, omega_norm=w_test)
        power_sum = np.abs(sim.s11) ** 2 + np.abs(sim.s21) ** 2
        assert float(np.max(np.abs(power_sum - 1.0))) < 1e-6

    # P1 #4: Circular waveguide TE111 Qu matches Pozar Eq. (6.53) (~12823.22 @ 10 GHz, r=11.5 mm, silver)
    wg = dimension_waveguide_circular(radius_mm=11.5, center_freq_mhz=10000.0, material="silver")
    assert wg.unloaded_q_te111 == pytest.approx(12823.22, rel=1e-3)

    # P1 #5: Even-order lowpass baseband impulse response de-rotates Cameron +-j phase before irfft
    for order, max_expected_ns in ((2, 0.16), (4, 0.50)):
        cm_lp = synthesize_coupling_matrix(order=order, return_loss_db=20.0, prototype="chebyshev").matrix
        f_lp = np.linspace(0.0, 8000.0, 257)
        sim_lp = simulate_coupling_matrix(
            cm_lp,
            center_freq_mhz=0.0,
            bandwidth_mhz=1000.0,
            freq_mhz=f_lp,
            filter_type="lowpass",
        )
        td = compute_time_domain(sim_lp, window="hann")
        assert td.peak_delay_ns < max_expected_ns

    # P1 #9: Default extract_dispersive_coupling_matrix freezes I/O slopes to avoid RHP unstable poles
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    f_d = np.linspace(9000.0, 11000.0, 101)
    w_d = bandpass_to_lowpass_omega(f_d, 10000.0, 1000.0)
    ms_true = np.zeros_like(cm4.matrix)
    for i in range(1, 4):
        ms_true[i, i + 1] = ms_true[i + 1, i] = 0.10 * cm4.matrix[i, i + 1]
    s11_d, s21_d, s22_d = simulate_dispersive_coupling_matrix(cm4.matrix, ms_true, omega_norm=w_d, sigma_loss=0.005)
    disp = extract_dispersive_coupling_matrix(
        freq_mhz=f_d,
        s11=s11_d,
        s21=s21_d,
        s22=s22_d,
        center_freq_mhz=10000.0,
        bandwidth_mhz=1000.0,
        order=4,
        target_topology="inline",
        target_matrix=cm4,
    )
    ms_fit = np.asarray(disp["m_slope_matrix"], dtype=np.float64)
    assert abs(ms_fit[0, 1]) <= 1e-10 and abs(ms_fit[4, 5]) <= 1e-10
    u_mat = np.diag([0.0] + [1.0] * 4 + [0.0])
    assert float(np.min(np.linalg.eigvalsh(u_mat + ms_fit))) >= -1e-9

    # P1 #10: recommend_filter_spec handles unsorted & duplicate stopband frequencies without crashing
    rec = recommend_filter_spec(
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        return_loss_db=20.0,
        stopband_specs=[
            StopbandConstraint(freq_mhz=2550.0, min_atten_db=40.0),
            StopbandConstraint(freq_mhz=2250.0, min_atten_db=40.0),
            StopbandConstraint(freq_mhz=2550.0, min_atten_db=35.0),
        ],
    )
    assert rec["recommended"] is not None
    assert len(rec["recommended"]["stopband_checks"]) == 3


def test_wave4_step_y_axis_gerber_siw_and_coax_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #2, #6, #7, #8 & P2 #11: CadQuery +Y plane, lazy import, Gerber G01*/FMAT,2, SIW antipad/vias, CdS/CT."""
    import math

    from app.core.siw_synth import synthesize_siw_filter
    from bridge_em import step_export
    from bridge_em.coax_params import CoaxialCavity3DParams
    from bridge_em.geometry_3d import build_coaxial_cavity_model
    from bridge_em.gerber_export import export_pcb_gerber_bundle
    from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth

    # Check #3: geometry_3d must NOT eagerly import cadquery at module top level
    geom_src = (Path(__file__).resolve().parents[2] / "bridge_em" / "geometry_3d.py").read_text(encoding="utf-8")
    assert "import cadquery" not in geom_src

    # P1 #2: _cq_workplane_for_axis("y", ...) uses explicit right-handed +Y Plane matching _axis_basis("y")
    captured: dict[str, object] = {}

    class _FakeCq:
        @staticmethod
        def Plane(*, origin: object, xDir: object, normal: object) -> dict[str, object]:
            captured["origin"] = origin
            captured["xDir"] = xDir
            captured["normal"] = normal
            return captured

        @staticmethod
        def Workplane(arg: object) -> object:
            return arg

    monkeypatch.setattr(step_export, "_CQ_MODULE", _FakeCq)
    step_export._cq_workplane_for_axis("y", (1.5, 2.5, 3.5))
    assert captured["origin"] == (1.5, 2.5, 3.5)
    assert captured["xDir"] == (0.0, 0.0, 1.0)
    assert captured["normal"] == (0.0, 1.0, 0.0)

    # P1 #6, #7 & P2 #11: SIW coax_probe cuts anti-pad in ground_plane; circular SIW has zero floating vias; Gerber G01*
    cm4 = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    siw_probe = synthesize_siw_filter(
        cm4, center_freq_mhz=10000.0, bandwidth_mhz=500.0, cavity_shape="rectangular", feed_type="coax_probe"
    )
    mdl_probe = build_siw_filter_model(siw_params_from_synth(siw_probe))
    assert mdl_probe.is_watertight
    gnd_parts = [p for p in mdl_probe.parts if p.id.startswith("ground_plane")]
    assert len(gnd_parts) >= 2 or any(len(p.indices) > 36 for p in gnd_parts)

    gerber_pack = export_pcb_gerber_bundle(mdl_probe)
    for fname, content in gerber_pack["files"].items():
        if fname.endswith(".drl"):
            assert "M48\nFMAT,2\n" in content
        else:
            assert "G01*\n" in content
            if "D01*" in content:
                assert content.index("G01*") < content.index("D01*")

    siw_circ = synthesize_siw_filter(
        cm4, center_freq_mhz=10000.0, bandwidth_mhz=500.0, cavity_shape="circular", feed_type="microstrip_taper"
    )
    p_circ = siw_params_from_synth(siw_circ)
    mdl_circ = build_siw_filter_model(p_circ)
    assert mdl_circ.is_watertight
    r_plate = 0.5 * p_circ.cavities[0][2] + 0.75 * p_circ.via_diameter_mm
    for vx, vy, _vd in mdl_circ.metadata.get("via_coords", []):
        min_d = min(math.hypot(vx - c[0], vy - c[1]) for c in p_circ.cavities)
        assert min_d <= r_plate + 1e-4

    # P1 #8: Cul-de-Sac N=4 side_wall with narrow t_sep raises ValueError; circular & fillets work on CdS & CT
    with pytest.raises(ValueError, match="side_wall"):
        build_coaxial_cavity_model(
            CoaxialCavity3DParams(
                order=4,
                cavity_width_mm=20.0,
                cavity_height_mm=28.0,
                rod_diameter_mm=6.0,
                rod_lengths_mm=(22.0, 22.0, 22.0, 22.0),
                iris_widths_mm=(8.0, 0.0, 8.0),
                cross_iris=((0, 2, 6.0), (0, 3, 5.0), (1, 3, 6.0)),
                iris_thickness_mm=2.0,
                port_face="side_wall",
            )
        )

    for expected_layout, order, ir_w, cross_ir in (
        ("cul_de_sac", 4, (8.0, 0.0, 8.0), ((0, 2, 6.0), (0, 3, 5.0), (1, 3, 6.0))),
        ("cascaded_triplet", 3, (8.0, 8.0), ((0, 2, 5.0),)),
    ):
        mdl_c = build_coaxial_cavity_model(
            CoaxialCavity3DParams(
                order=order,
                cavity_width_mm=20.0,
                cavity_height_mm=28.0,
                cross_section="circular",
                rod_diameter_mm=6.0,
                rod_lengths_mm=(22.0,) * order,
                iris_widths_mm=ir_w,
                cross_iris=cross_ir,
                iris_thickness_mm=2.0,
                port_face="end_wall",
            )
        )
        assert mdl_c.metadata["layout"] == expected_layout
        assert mdl_c.is_watertight
        assert any("_corner_" in p.id for p in mdl_c.parts)

        mdl_f = build_coaxial_cavity_model(
            CoaxialCavity3DParams(
                order=order,
                cavity_width_mm=20.0,
                cavity_height_mm=28.0,
                cross_section="square",
                cavity_corner_radius_mm=1.5,
                rod_diameter_mm=6.0,
                rod_lengths_mm=(22.0,) * order,
                iris_widths_mm=ir_w,
                cross_iris=cross_ir,
                iris_thickness_mm=2.0,
                port_face="end_wall",
            )
        )
        assert mdl_f.metadata["layout"] == expected_layout
        assert mdl_f.is_watertight
        assert any("fillet" in p.id for p in mdl_f.parts)
