"""Regression suite for coaxial initial rod-length & thick-wall inductive iris calibration vs HFSS 2026.1."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.core.coax_loading import (
    EPS0,
    TopDielectricRingSpec,
    compute_coaxial_open_end_capacitance_f,
    compute_straight_rod_top_capacitance_f,
)
from app.core.dimension import (
    dimension_coaxial_cavity,
    effective_square_cavity_bore_mm,
    recommend_coaxial_screw_adjustment,
    simulate_single_resonator_unit,
    solve_coaxial_rod_length_mm,
)
from app.core.dimension_unit_sim import (
    calibrate_coaxial_tap_qe,
    compute_coaxial_direct_tap_qe,
    compute_coaxial_inductive_iris_k,
    solve_coaxial_direct_tap_height_mm,
    solve_coaxial_iris_width_mm,
)
from app.core.opt_calibration import (
    build_initial_physical_design,
    evaluate_calibration,
    run_em_calibration_wizard,
)
from app.core.synth import synthesize_coupling_matrix
from app.services.hfss_auto_asm_plan import (
    build_asm_variable_plan,
    transfer_escalated_jacobian,
)


def test_hfss_2400mhz_anchor_rod_length_calibration() -> None:
    """Verify 2400 MHz initial rod length lands within ±0.35 mm of real HFSS 2026.1 (~25.9-26.15 mm)."""
    b_eff = effective_square_cavity_bore_mm(24.0, "square", 0.0)

    # 1. Reference anchor: W=24 mm, H=32 mm, D_rod=8.0 mm, f0=2400 MHz, 0.5 mm M3 tuning screw
    rod_8_sc05 = solve_coaxial_rod_length_mm(
        2400.0,
        outer_diameter_mm=b_eff,
        inner_diameter_mm=8.0,
        cavity_height_mm=32.0,
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.5,
        cavity_width_mm=24.0,
    )
    assert 25.70 <= rod_8_sc05 <= 26.35, f"Expected ~26.0 mm vs HFSS ~25.9-26.15 mm, got {rod_8_sc05:.3f} mm"
    # Must be ~2.0 mm shorter than the old 1.35*A/g over-prediction (~28.0-28.28 mm)
    assert rod_8_sc05 < 26.50

    # 2. Exact HFSS job geometry (hfss_asm_20270101_162915_6a528d): W=24, H=32, D_rod=6.5, sd=0.5 M3
    rod_65_sc05 = solve_coaxial_rod_length_mm(
        2400.0,
        outer_diameter_mm=b_eff,
        inner_diameter_mm=6.5,
        cavity_height_mm=32.0,
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.5,
        cavity_width_mm=24.0,
    )
    # Verified HFSS resonance was at [26.15, 25.73, 25.73, 26.15] mm (vs old 28.28 mm!)
    assert abs(rod_65_sc05 - 26.15) <= 0.35, f"Expected within ±0.35 mm of 26.15 mm, got {rod_65_sc05:.3f} mm"

    # 3. Verify build_initial_physical_design produces calibrated ~26.0 mm rods
    cm_cq = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[1.5j, -1.5j],
        topology="cq",
    ).matrix
    design = build_initial_physical_design(
        cm_cq,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=8.0,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.5,
        iris_thickness_mm=2.0,
    )
    for rl in design.resonator_lengths_mm:
        assert 25.70 <= rl <= 26.35


def test_open_end_capacitance_physics_regimes_and_monotonicity() -> None:
    """Verify g/d -> 0 parallel-plate dominance, g/d ~ 0.75 radial fringing boost, and strict monotonicity."""
    d_mm = 8.0
    b_mm = 25.896
    r_m = 0.5 * d_mm * 1e-3
    area_m2 = math.pi * r_m * r_m
    perim_m = 2.0 * math.pi * r_m

    # At g = 6.0 mm (g/d = 0.75), true open-end capacitance is > 2.3x larger than old 1.35 * eps0 * A / g
    c_g6 = compute_coaxial_open_end_capacitance_f(
        top_area_m2=area_m2,
        perimeter_m=perim_m,
        outer_diameter_mm=b_mm,
        eff_inner_span_mm=d_mm,
        gap_mm=6.0,
    )
    c_old_g6 = 1.35 * EPS0 * area_m2 / (6.0e-3)
    assert c_g6 > 2.3 * c_old_g6

    # At small g/d -> 0.025 (g = 0.20 mm), parallel-plate C_pp smoothly dominates total C_open
    c_g02 = compute_coaxial_open_end_capacitance_f(
        top_area_m2=area_m2,
        perimeter_m=perim_m,
        outer_diameter_mm=b_mm,
        eff_inner_span_mm=d_mm,
        gap_mm=0.20,
    )
    c_pp_g02 = EPS0 * area_m2 / (0.20e-3)
    assert 1.0 < (c_g02 / c_pp_g02) < 1.30

    # Strictly decreasing wrt gap across [0.15, 20.0] mm
    gaps = np.linspace(0.15, 20.0, 60)
    caps = np.array(
        [
            compute_coaxial_open_end_capacitance_f(
                top_area_m2=area_m2,
                perimeter_m=perim_m,
                outer_diameter_mm=b_mm,
                eff_inner_span_mm=d_mm,
                gap_mm=float(gv),
            )
            for gv in gaps
        ]
    )
    assert np.all(np.diff(caps) < 0.0)

    # Exact parity with compute_straight_rod_top_capacitance_f when dielectric loading is disabled
    c_sr, c_br, eta = compute_straight_rod_top_capacitance_f(
        rod_diameter_mm=d_mm,
        gap_mm=6.0,
        er_bg=1.0,
        resolved_diel=None,
        outer_diameter_mm=b_mm,
    )
    assert c_sr == pytest.approx(c_g6, rel=1e-12)
    assert c_br == 0.0 and eta == 0.0


@pytest.mark.parametrize(
    ("f0_mhz", "cav_w_mm", "cav_h_mm", "rod_d_mm", "screw_d_mm", "screw_dep_mm"),
    [
        (1000.0, 56.0, 74.0, 16.0, 4.0, 1.2),
        (2400.0, 24.0, 32.0, 8.0, 3.0, 0.5),
        (5800.0, 10.0, 13.5, 3.2, 2.5, 0.25),
        (10000.0, 5.8, 7.8, 1.8, 1.6, 0.15),
        (28000.0, 2.2, 2.8, 0.68, 1.0, 0.06),
        (40000.0, 1.6, 2.0, 0.50, 0.8, 0.0),
    ],
)
def test_multiband_1_to_40ghz_forward_inverse_roundtrip_under_0_1_pct(
    f0_mhz: float,
    cav_w_mm: float,
    cav_h_mm: float,
    rod_d_mm: float,
    screw_d_mm: float,
    screw_dep_mm: float,
) -> None:
    """Verify exact <0.1% round-trip inverse across 1-40 GHz for screw=0 and screw>0."""
    for cross_sec in ("square", "circular"):
        b_eff = effective_square_cavity_bore_mm(cav_w_mm, cross_sec, 0.0)
        for sd in (0.0, screw_dep_mm):
            rod_l = solve_coaxial_rod_length_mm(
                f0_mhz,
                outer_diameter_mm=b_eff,
                inner_diameter_mm=rod_d_mm,
                cavity_height_mm=cav_h_mm,
                post_cross_section="circular",
                post_style="straight_rod",
                tuning_screw_diameter_mm=screw_d_mm,
                tuning_screw_depth_mm=sd,
                cavity_width_mm=cav_w_mm,
            )
            # Physical quarter-wave sanity: shortened combline post is strictly < lambda0 / 4
            lambda_qtr_mm = 299_792.458 / (4.0 * f0_mhz)
            assert 0.50 * lambda_qtr_mm < rod_l < 0.96 * lambda_qtr_mm

            sim = simulate_single_resonator_unit(
                "coaxial",
                outer_diameter_mm=cav_w_mm,
                inner_diameter_mm=rod_d_mm,
                rod_length_mm=rod_l,
                cavity_height_mm=cav_h_mm,
                cross_section=cross_sec,
                post_cross_section="circular",
                post_style="straight_rod",
                tuning_screw_diameter_mm=screw_d_mm,
                tuning_screw_depth_mm=sd,
                num_points=41,
            )
            rel_err_pct = 100.0 * abs(sim.f_res_mhz - f0_mhz) / f0_mhz
            assert rel_err_pct < 0.05, f"{f0_mhz} MHz round-trip err {rel_err_pct:.4f}%"


@pytest.mark.parametrize(
    ("post_style", "post_xs"),
    [
        ("straight_rod", "circular"),
        ("straight_rod", "square"),
        ("top_hat_disk", "circular"),
        ("top_hat_disk", "square"),
        ("hollow_post", "circular"),
        ("stepped_sir", "circular"),
        ("stepped_sir", "square"),
        ("t_shaped_sir", "square"),
    ],
)
def test_all_post_styles_and_screw_tuning_roundtrip_consistency(
    post_style: str,
    post_xs: str,
) -> None:
    """All post styles, cross-sections, dimension_coaxial_cavity, and screw recommendations use unified physics."""
    f0_mhz = 2400.0
    cav_w = 24.0
    cav_h = 29.0
    rod_d = 6.8
    hat_d = 10.5 if post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir") else None
    b_eff = effective_square_cavity_bore_mm(cav_w, "square", 1.5)

    for sd in (0.0, 0.6):
        rod_l = solve_coaxial_rod_length_mm(
            f0_mhz,
            outer_diameter_mm=b_eff,
            inner_diameter_mm=rod_d,
            cavity_height_mm=cav_h,
            post_cross_section=post_xs,  # type: ignore[arg-type]
            post_style=post_style,  # type: ignore[arg-type]
            top_hat_diameter_mm=hat_d,
            top_hat_thickness_mm=3.0,
            hollow_bore_diameter_mm=4.0 if post_style == "hollow_post" else None,
            hollow_bore_depth_mm=10.0 if post_style == "hollow_post" else None,
            tuning_screw_diameter_mm=3.0,
            tuning_screw_depth_mm=sd,
            cavity_width_mm=cav_w,
        )
        sim = simulate_single_resonator_unit(
            "coaxial",
            outer_diameter_mm=cav_w,
            inner_diameter_mm=rod_d,
            rod_length_mm=rod_l,
            cavity_height_mm=cav_h,
            cross_section="square",
            cavity_corner_radius_mm=1.5,
            post_cross_section=post_xs,  # type: ignore[arg-type]
            post_style=post_style,  # type: ignore[arg-type]
            top_hat_diameter_mm=hat_d,
            top_hat_thickness_mm=3.0,
            hollow_bore_diameter_mm=4.0 if post_style == "hollow_post" else None,
            hollow_bore_depth_mm=10.0 if post_style == "hollow_post" else None,
            tuning_screw_diameter_mm=3.0,
            tuning_screw_depth_mm=sd,
            num_points=41,
        )
        assert 100.0 * abs(sim.f_res_mhz - f0_mhz) / f0_mhz < 0.05

    # Also verify dimension_coaxial_cavity circular cavity round-trip consistency
    cm4 = synthesize_coupling_matrix(4, 20.0, [], "inline").matrix
    dim = dimension_coaxial_cavity(cm4, center_freq_mhz=2400.0, bandwidth_mhz=100.0, outer_diameter_mm=24.0)
    sim_dim = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=dim.outer_diameter_mm,
        inner_diameter_mm=dim.inner_diameter_mm,
        rod_length_mm=dim.rod_length_mm,
        cavity_height_mm=dim.cavity_height_mm,
        cross_section="circular",
        num_points=41,
    )
    assert 100.0 * abs(sim_dim.f_res_mhz - 2400.0) / 2400.0 < 0.05

    # Verify non-linear screw adjustment cancels detuning on unified straight_rod + top_diel
    td = TopDielectricRingSpec(enabled=True, preset="alumina_996", er=9.8, tan_d=0.0002, thickness_mm=1.2, inner_diameter_mm=4.2)
    rec = recommend_coaxial_screw_adjustment(
        delta_freq_mhz=18.0,
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=21.5,
        cavity_height_mm=26.0,
        current_screw_depth_mm=0.6,
        tuning_screw_diameter_mm=3.0,
        top_diel=td,
    )
    assert rec.limit_hit is None
    f_before = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=21.5,
        cavity_height_mm=26.0,
        tuning_screw_depth_mm=0.6,
        top_diel=td,
        num_points=41,
    ).f_res_mhz
    f_after = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=21.5,
        cavity_height_mm=26.0,
        tuning_screw_depth_mm=rec.recommended_depth_mm,
        top_diel=td,
        num_points=41,
    ).f_res_mhz
    assert abs((f_before - f_after) - 18.0) < 0.15


def test_hfss_2400mhz_anchor_inductive_iris_calibration_and_stage2_parity() -> None:
    """Verify thick-wall inductive coupling iris model against real HFSS 2026.1 & Stage 2 calibration parity."""
    # 1. At W=24, H=32, D=8, L=26, t_wall=2.0, f0=2400 MHz:
    #    w = 15.5 mm must predict k ~ 0.015-0.018 (~45 MHz BW3, NOT 0.036!)
    k_at_15p5 = compute_coaxial_inductive_iris_k(
        15.5,
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=8.0,
        rod_length_mm=26.0,
        iris_thickness_mm=2.0,
        center_freq_mhz=2400.0,
    )
    assert 0.015 <= k_at_15p5 <= 0.018, f"Expected k(15.5mm) in [0.015, 0.018], got {k_at_15p5:.5f}"

    # 2. At exact HFSS job geometry (D=6.5, t_wall=3.0, w=15.5312 mm): CME-extracted k_HFSS = 0.01220
    k_job_15p53 = compute_coaxial_inductive_iris_k(
        15.5312,
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=6.5,
        rod_length_mm=25.9,
        iris_thickness_mm=3.0,
        center_freq_mhz=2400.0,
    )
    assert abs(k_job_15p53 - 0.01220) < 0.0020

    # 3. Inverted initial iris widths for target k_12 ≈ 0.0358, k_23 ≈ 0.0298 at W=24, D=8, t=2.0
    w_k12 = solve_coaxial_iris_width_mm(
        0.0358,
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=8.0,
        rod_length_mm=26.0,
        iris_thickness_mm=2.0,
        center_freq_mhz=2400.0,
    )
    w_k23_uturn = solve_coaxial_iris_width_mm(
        0.0298 / 0.93,
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=8.0,
        rod_length_mm=26.0,
        iris_thickness_mm=2.0,
        center_freq_mhz=2400.0,
    )
    assert 19.5 <= w_k12 <= 21.5, f"Expected w_12 in [19.5, 21.5] mm, got {w_k12:.3f} mm"
    assert 18.5 <= w_k23_uturn <= 21.0, f"Expected U-turn w_23 in [18.5, 21.0] mm, got {w_k23_uturn:.3f} mm"
    assert w_k12 <= 0.90 * 24.0 + 1e-9

    # 4. Verify 100% parity between build_initial_physical_design, run_em_calibration_wizard, and dimension_unit_sim
    cm_inline = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[],
        topology="inline",
    ).matrix
    init_inline = build_initial_physical_design(
        cm_inline,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=8.0,
        iris_thickness_mm=2.0,
    )
    assert 19.5 <= init_inline.coupling_dims_mm[0] <= 21.5

    cm_cq = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[1.5j, -1.5j],
        topology="cq",
    ).matrix
    init_vec = build_initial_physical_design(
        cm_cq,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=8.0,
        iris_thickness_mm=2.0,
    )
    cal = run_em_calibration_wizard(
        cm_cq,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=8.0,
        iris_thickness_mm=2.0,
    )
    assert 19.2 <= init_vec.coupling_dims_mm[0] <= 21.5
    assert 18.5 <= init_vec.coupling_dims_mm[1] <= 21.0
    assert cal.initial_dimensions["coupling_dims_mm"][0] == pytest.approx(
        init_vec.coupling_dims_mm[0], rel=5e-3
    )
    assert cal.initial_dimensions["coupling_dims_mm"][1] == pytest.approx(
        init_vec.coupling_dims_mm[1], rel=5e-3
    )

    # Every knot of Stage 2 coupling_k_curve must match compute_coaxial_inductive_iris_k exactly
    l0_cal = solve_coaxial_rod_length_mm(
        2400.0,
        outer_diameter_mm=effective_square_cavity_bore_mm(24.0, "square", 0.0),
        inner_diameter_mm=8.0,
        cavity_height_mm=32.0,
        cavity_width_mm=24.0,
    )
    for w_knot, k_knot in zip(cal.coupling_k_curve.dims, cal.coupling_k_curve.params, strict=True):
        k_unit = compute_coaxial_inductive_iris_k(
            w_knot,
            cavity_width_mm=24.0,
            cavity_height_mm=32.0,
            rod_diameter_mm=8.0,
            rod_length_mm=l0_cal,
            iris_thickness_mm=2.0,
            center_freq_mhz=2400.0,
        )
        assert k_knot == pytest.approx(k_unit, rel=1e-12)
        assert evaluate_calibration(cal.coupling_k_curve, w_knot) == pytest.approx(k_unit, rel=1e-9)

    # 5. Auto-ASM variable plan bounds safely accommodate calibrated ~20.2 mm irises without wall breakage
    plan = build_asm_variable_plan(
        order=4,
        cavity_w=24.0,
        cavity_h=32.0,
        rod_d=8.0,
        hat_d=None,
        post_style="straight_rod",
        rod_lengths=list(init_vec.resonator_lengths_mm),
        screw_depths=[0.5, 0.5, 0.5, 0.5],
        iris_widths=list(init_vec.coupling_dims_mm),
        iris_thickness_mm=2.0,
        tap_heights=init_vec.port_dims_mm,
        cross_pairs=[(0, 3)],
        cross_style="capacitive_probe",
        cross_widths={},
        cross_pens={(0, 3): 3.2},
        mode="design_screwless",
        half_symmetry=True,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
    )
    iris_vars = [v for v in plan if v.kind == "iris_w"]
    assert len(iris_vars) == 2
    for iv in iris_vars:
        assert iv.lo <= iv.init_val <= iv.hi
        # Safe CNC septum fin >= 0.90 mm per side (hi <= 22.2 mm < 24.0 mm)
        assert 21.6 <= iv.hi <= 22.8
        assert iv.max_step >= 2.0


def test_inductive_iris_monotonicity_wall_attenuation_and_scale_invariance() -> None:
    """Verify strict monotonicity wrt width & wall thickness and exact Maxwell scale invariance across 1-40 GHz."""
    widths = np.linspace(3.0, 22.0, 40)
    k_thin = np.array(
        [
            compute_coaxial_inductive_iris_k(
                float(w),
                cavity_width_mm=24.0,
                cavity_height_mm=32.0,
                rod_diameter_mm=8.0,
                rod_length_mm=26.0,
                iris_thickness_mm=1.0,
                center_freq_mhz=2400.0,
            )
            for w in widths
        ]
    )
    k_thick = np.array(
        [
            compute_coaxial_inductive_iris_k(
                float(w),
                cavity_width_mm=24.0,
                cavity_height_mm=32.0,
                rod_diameter_mm=8.0,
                rod_length_mm=26.0,
                iris_thickness_mm=3.0,
                center_freq_mhz=2400.0,
            )
            for w in widths
        ]
    )
    assert np.all(np.diff(k_thin) > 0.0)
    assert np.all(np.diff(k_thick) > 0.0)
    assert np.all(k_thick < k_thin)

    # Exact Maxwell scale invariance from 1 GHz to 40 GHz
    k_ref = compute_coaxial_inductive_iris_k(
        20.2,
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=8.0,
        rod_length_mm=26.0,
        iris_thickness_mm=2.0,
        center_freq_mhz=2400.0,
    )
    for f_band in (1000.0, 5800.0, 10000.0, 28000.0, 40000.0):
        sc = 2400.0 / f_band
        k_scaled = compute_coaxial_inductive_iris_k(
            20.2 * sc,
            cavity_width_mm=24.0 * sc,
            cavity_height_mm=32.0 * sc,
            rod_diameter_mm=8.0 * sc,
            rod_length_mm=26.0 * sc,
            iris_thickness_mm=2.0 * sc,
            center_freq_mhz=f_band,
        )
        assert k_scaled == pytest.approx(k_ref, rel=1e-12)


def test_hfss_2400mhz_anchor_direct_tap_radial_arm_qe_and_pipeline_parity() -> None:
    """Verify radial-arm L_arm + L_jog direct-tap Qe model against HFSS job hfss_asm_20270102_102337_317b39."""
    f0_mhz = 2400.0
    bw_mhz = 100.0
    fbw = bw_mhz / f0_mhz

    # 1. Anchor 1 (Iter 0 coplanar h_tap = 2.8927 mm at W=24, H=32, D=6.5, L=26.13, arm 2.0x1.8):
    #    Real HFSS measured M_S1 = 0.6583 (Qe = 55.38), ~2.47x higher Qe than zero-inductance Dishal!
    qe_at_2p89 = compute_coaxial_direct_tap_qe(
        2.8927,
        center_freq_mhz=f0_mhz,
        outer_diameter_mm=24.0,
        inner_diameter_mm=6.5,
        cross_section="square",
        post_cross_section="circular",
        post_style="straight_rod",
        rod_length_mm=26.1299,
        port_face="end_wall",
        tap_connection_style="integral_arm",
        tap_arm_width_mm=2.0,
        tap_arm_thickness_mm=1.8,
        tap_wall_clearance_mm=1.2,
    )
    ms1_at_2p89 = math.sqrt(1.0 / (fbw * qe_at_2p89))
    assert 0.60 <= ms1_at_2p89 <= 0.72, (
        f"Expected M_S1(2.89mm) in [0.60, 0.72] vs HFSS 0.658, got {ms1_at_2p89:.4f} (Qe={qe_at_2p89:.2f})"
    )

    # Stepped Iter-9 anchor (h_tap = 6.5627 mm, port_h = 4.2427 mm, L = 26.5287 mm): HFSS M_S1 = 1.0258
    qe_iter9_stepped = compute_coaxial_direct_tap_qe(
        6.5627,
        center_freq_mhz=f0_mhz,
        outer_diameter_mm=24.0,
        inner_diameter_mm=6.5,
        cross_section="square",
        post_cross_section="circular",
        post_style="straight_rod",
        rod_length_mm=26.5287,
        port_face="end_wall",
        port_height_mm=4.2427,
        tap_connection_style="integral_arm",
        tap_arm_width_mm=2.0,
        tap_arm_thickness_mm=1.8,
        tap_wall_clearance_mm=1.2,
    )
    ms1_iter9 = math.sqrt(1.0 / (fbw * qe_iter9_stepped))
    assert abs(ms1_iter9 - 1.0258) <= 0.04

    # 2. Anchor 2: Inverted initial coplanar h_tap for target BW=100 MHz, M_S1=1.03515 (Qe=22.398)
    cm4 = synthesize_coupling_matrix(4, 20.0, [], "inline").matrix
    target_ms1 = abs(float(cm4.matrix[0, 1]))
    target_qe = 1.0 / (fbw * target_ms1 * target_ms1)
    h_tap_inv = solve_coaxial_direct_tap_height_mm(
        target_qe,
        center_freq_mhz=f0_mhz,
        outer_diameter_mm=24.0,
        inner_diameter_mm=6.5,
        cross_section="square",
        post_cross_section="circular",
        post_style="straight_rod",
        rod_length_mm=26.1299,
        port_face="end_wall",
        tap_connection_style="integral_arm",
        tap_arm_width_mm=2.0,
        tap_arm_thickness_mm=1.8,
        tap_wall_clearance_mm=1.2,
    )
    assert 5.50 <= h_tap_inv <= 6.50, f"Expected initial h_tap in [5.5, 6.5] mm, got {h_tap_inv:.3f} mm"

    # 3. Exact parity across calibrate_coaxial_tap_qe, build_initial_physical_design, and run_em_calibration_wizard
    sw = calibrate_coaxial_tap_qe(
        tap_style="direct_tap",
        port_face="end_wall",
        center_freq_mhz=f0_mhz,
        outer_diameter_mm=24.0,
        inner_diameter_mm=6.5,
        cross_section="square",
        post_cross_section="circular",
        post_style="straight_rod",
        rod_length_mm=26.1299,
        cavity_height_mm=32.0,
        tap_connection_style="integral_arm",
        tap_arm_width_mm=2.0,
        tap_arm_thickness_mm=1.8,
        tap_wall_clearance_mm=1.2,
        target_qe_in=target_qe,
        target_qe_out=target_qe,
    )
    assert sw.recommended_in == pytest.approx(h_tap_inv, rel=1e-4)

    init_des = build_initial_physical_design(
        cm4,
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=bw_mhz,
        filter_kind="coaxial_cavity",
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=6.5,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.5,
        iris_thickness_mm=3.0,
        port_face="end_wall",
    )
    assert 5.50 <= init_des.port_dims_mm[0] <= 6.50
    assert init_des.port_dims_mm[0] == pytest.approx(init_des.port_dims_mm[1], rel=1e-9)

    cal = run_em_calibration_wizard(
        cm4,
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=bw_mhz,
        filter_kind="coaxial_cavity",
        cavity_width_mm=24.0,
        cavity_height_mm=32.0,
        rod_diameter_mm=6.5,
        iris_thickness_mm=3.0,
        port_face="end_wall",
    )
    assert 5.50 <= cal.initial_dimensions["port_dims_mm"][0] <= 6.50
    l0_cal = solve_coaxial_rod_length_mm(
        f0_mhz,
        outer_diameter_mm=effective_square_cavity_bore_mm(24.0, "square", 0.0),
        inner_diameter_mm=6.5,
        cavity_height_mm=32.0,
        cavity_width_mm=24.0,
    )
    for p_knot, qe_knot in zip(cal.port_qe_curve.dims, cal.port_qe_curve.params, strict=True):
        qe_unit = compute_coaxial_direct_tap_qe(
            p_knot,
            center_freq_mhz=f0_mhz,
            outer_diameter_mm=24.0,
            inner_diameter_mm=6.5,
            rod_length_mm=l0_cal,
            port_face="end_wall",
        )
        assert qe_knot == pytest.approx(qe_unit, rel=1e-12)


@pytest.mark.parametrize(
    ("f0_mhz", "cav_w_mm", "cav_h_mm", "rod_d_mm"),
    [
        (1000.0, 56.0, 74.0, 15.2),
        (2400.0, 24.0, 32.0, 6.5),
        (5800.0, 10.0, 13.5, 2.8),
        (10000.0, 5.8, 7.8, 1.6),
        (28000.0, 2.2, 2.8, 0.62),
        (40000.0, 1.6, 2.0, 0.45),
    ],
)
def test_direct_tap_multiband_1_to_40ghz_scaling_and_roundtrip_consistency(
    f0_mhz: float,
    cav_w_mm: float,
    cav_h_mm: float,
    rod_d_mm: float,
) -> None:
    """Verify smooth physical tap scaling across 1-40 GHz and exact forward/inverse round-trip."""
    b_eff = effective_square_cavity_bore_mm(cav_w_mm, "square", 0.0)
    rod_l = solve_coaxial_rod_length_mm(
        f0_mhz,
        outer_diameter_mm=b_eff,
        inner_diameter_mm=rod_d_mm,
        cavity_height_mm=cav_h_mm,
        cavity_width_mm=cav_w_mm,
    )
    min_tap = min(0.5, max(0.10, rod_l * 0.12))
    max_tap = 0.85 * rod_l
    target_qe = 22.4

    h_sol = solve_coaxial_direct_tap_height_mm(
        target_qe,
        center_freq_mhz=f0_mhz,
        outer_diameter_mm=cav_w_mm,
        inner_diameter_mm=rod_d_mm,
        rod_length_mm=rod_l,
        min_tap_mm=min_tap,
        max_tap_mm=max_tap,
    )
    assert min_tap < h_sol < max_tap
    assert 0.18 <= (h_sol / rod_l) <= 0.30

    qe_back = compute_coaxial_direct_tap_qe(
        h_sol,
        center_freq_mhz=f0_mhz,
        outer_diameter_mm=cav_w_mm,
        inner_diameter_mm=rod_d_mm,
        rod_length_mm=rod_l,
    )
    assert qe_back == pytest.approx(target_qe, rel=1e-3)

    # Exact calibrate_coaxial_tap_qe round-trip consistency across all bands
    scale = cav_w_mm / 24.0
    sw = calibrate_coaxial_tap_qe(
        tap_style="direct_tap",
        port_face="end_wall",
        center_freq_mhz=f0_mhz,
        outer_diameter_mm=cav_w_mm,
        inner_diameter_mm=rod_d_mm,
        rod_length_mm=rod_l,
        cavity_height_mm=cav_h_mm,
        flange_half_height_mm=max(0.25, 6.35 * scale),
        insulator_radius_mm=max(0.20, 1.025 * scale),
        tap_arm_width_mm=2.0 * scale,
        tap_arm_thickness_mm=1.8 * scale,
        tap_wall_clearance_mm=1.2 * scale,
        target_qe_in=target_qe,
        target_qe_out=target_qe,
    )
    assert sw.recommended_in == pytest.approx(h_sol, rel=2e-3)


def test_multi_iris_independent_screw_auto_activation_and_jacobian_preservation(
    tmp_path: object,
) -> None:
    """Verify staggered multi-iris saturation activates both isc_1_2 and isc_2_3 while preserving Jacobian B."""
    from pathlib import Path
    import time

    from app.core.asm_math import build_coax_physics_jacobian
    from app.core.matrix import CouplingMatrix
    from app.core.response import simulate_coupling_matrix
    from app.services.hfss_auto_asm import HfssAutoAsmManager

    # 1. Pure unit test on transfer_escalated_jacobian: learned columns survive iris_w_2_3 -> iris_screw_2_3
    plan_s2_first = build_asm_variable_plan(
        order=4,
        cavity_w=24.0,
        cavity_h=32.0,
        rod_d=6.5,
        hat_d=None,
        post_style="straight_rod",
        rod_lengths=[26.4, 25.3, 25.3, 26.4],
        screw_depths=[0.5] * 4,
        iris_widths=[22.2, 22.2, 22.2],
        iris_screw_depths=[10.7, 0.0, 10.7],
        tap_heights=(5.6, 5.6),
        cross_pairs=[],
        cross_style="capacitive_probe",
        cross_widths={},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=True,
        escalated_iris_indices={0},
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
    )
    plan_s2_both = build_asm_variable_plan(
        order=4,
        cavity_w=24.0,
        cavity_h=32.0,
        rod_d=6.5,
        hat_d=None,
        post_style="straight_rod",
        rod_lengths=[26.4, 25.3, 25.3, 26.4],
        screw_depths=[0.5] * 4,
        iris_widths=[22.2, 22.2, 22.2],
        iris_screw_depths=[10.7, 6.0, 10.7],
        tap_heights=(5.6, 5.6),
        cross_pairs=[],
        cross_style="capacitive_probe",
        cross_widths={},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=True,
        escalated_iris_indices={0, 1},
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
    )
    assert [v.name for v in plan_s2_first] == [
        "rod_L1",
        "rod_L2",
        "tap_h_in",
        "iris_screw_1_2",
        "iris_w_2_3",
    ]
    assert [v.name for v in plan_s2_both] == [
        "rod_L1",
        "rod_L2",
        "tap_h_in",
        "iris_screw_1_2",
        "iris_screw_2_3",
    ]

    b_learned = np.arange(1.0, 26.0, dtype=np.float64).reshape(5, 5) * 0.11
    b_phys_new = build_coax_physics_jacobian(
        [v.kind for v in plan_s2_both],
        [v.index for v in plan_s2_both],
        [v.init_diag_sens for v in plan_s2_both],
        [v.init_val for v in plan_s2_both],
        order=4,
        fbw=100.0 / 2400.0,
        paired_symmetry=True,
    )
    b_merged = transfer_escalated_jacobian(b_learned, plan_s2_first, b_phys_new, plan_s2_both)
    # Columns 0..3 (rod_L1, rod_L2, tap_h_in, iris_screw_1_2) preserved verbatim; column 4 initialized from physics prior
    np.testing.assert_allclose(b_merged[:, :4], b_learned[:, :4], rtol=1e-12)
    np.testing.assert_allclose(b_merged[:, 4], b_phys_new[:, 4], rtol=1e-12)

    # 2. End-to-end Auto-ASM simulation reproducing staggered saturation:
    #    iris_1_2 hits 22.2 mm ceiling early (M_12 max without screw = 0.515 vs target 0.911),
    #    while iris_2_3 starts at 19.5 mm and only hits 22.2 mm ceiling on a LATER iteration
    #    (M_23 max without screw = 0.540 vs target 0.700). Both must independently escalate and converge!
    f0 = 2400.0
    bw = 100.0
    cm_star = synthesize_coupling_matrix(4, 20.0, [], "inline").matrix
    freq_mhz = np.linspace(2200.0, 2600.0, 161, dtype=np.float64)

    payload = {
        "filter_kind": "coaxial_cavity",
        "order": 4,
        "cavity_width_mm": 24.0,
        "cavity_height_mm": 32.0,
        "wall_thickness_mm": 4.0,
        "iris_thickness_mm": 3.0,
        "rod_diameter_mm": 6.5,
        "rod_lengths_mm": [26.13, 26.13, 26.13, 26.13],
        "iris_widths_mm": [21.90, 19.20, 21.90],
        "tap_heights_mm": [5.60, 5.60],
        "tuning_screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
        "iris_screw_depths_mm": [0.0, 0.0, 0.0],
        "tap_style": "direct_tap",
        "port_face": "end_wall",
        "tap_connection_style": "integral_arm",
    }
    rebuild_events: list[dict[str, object]] = []

    class _StaggeredSaturationWorker:
        def __init__(self) -> None:
            self.cur_vars: dict[str, float] = {
                "rod_L1": 26.13,
                "rod_L2": 26.13,
                "rod_L3": 26.13,
                "rod_L4": 26.13,
                "tap_h_in": 5.60,
                "tap_h_out": 5.60,
                "iris_w_1_2": 21.90,
                "iris_w_2_3": 19.20,
                "iris_w_3_4": 21.90,
                "iris_screw_1_2": 0.0,
                "iris_screw_2_3": 0.0,
                "iris_screw_3_4": 0.0,
            }

        def start(self) -> dict[str, object]:
            return {"ok": True}

        def _sync_from_script(self, script_path: str) -> None:
            import json as _json
            import re as _re

            src = Path(script_path).read_text(encoding="utf-8")
            m_cfg = _re.search(r"CFG\s*=\s*json\.loads\(r'''(.*?)'''\)", src, _re.S)
            assert m_cfg is not None
            nc = _json.loads(m_cfg.group(1))["native_coax"]
            for idx_r, rl_v in enumerate(nc["rod_lengths_mm"]):
                self.cur_vars[f"rod_L{idx_r + 1}"] = float(rl_v)
            for ir in nc["main_irises"]:
                s_i = int(ir["slot"])
                self.cur_vars[f"iris_w_{s_i + 1}_{s_i + 2}"] = float(ir["width"])
                self.cur_vars[f"iris_screw_{s_i + 1}_{s_i + 2}"] = float(ir["screw_depth"])
            self.cur_vars["tap_h_in"] = float(nc["ports"][0]["tap"][2])
            self.cur_vars["tap_h_out"] = float(nc["ports"][-1]["tap"][2])

        def init_project(self, *, build_script_path: str, **kwargs: object) -> dict[str, object]:
            self._sync_from_script(build_script_path)
            return {"ok": True}

        def rebuild_stage(
            self,
            *,
            build_script_path: str,
            full_name: str = "",
            delete_previous_designs: bool = False,
            **kwargs: object,
        ) -> dict[str, object]:
            self._sync_from_script(build_script_path)
            rebuild_events.append(
                {
                    "script_name": Path(build_script_path).name,
                    "full_name": full_name,
                    "delete_previous_designs": delete_previous_designs,
                    "isc_1_2": self.cur_vars["iris_screw_1_2"],
                    "isc_2_3": self.cur_vars["iris_screw_2_3"],
                }
            )
            return {"ok": True}

        def solve(self, *, variables: dict[str, str], s2p_out: str, **kwargs: object) -> dict[str, object]:
            for k_v, raw_v in variables.items():
                self.cur_vars[k_v] = float(str(raw_v).replace("mm", "").strip())

            m = np.zeros((6, 6), dtype=np.float64)
            # True full-wave plant matching HFSS job 317b39 physics:
            # Bare 22.2 mm irises saturate at M_12 = 0.515 (< 0.911) and M_23 = 0.540 (< 0.700),
            # requiring coupling screws isc_1_2 ≈ 11.1 mm and isc_2_3 ≈ 6.1 mm to reach target!
            m12 = 0.515 + 0.065 * (self.cur_vars["iris_w_1_2"] - 22.2) + 0.048 * max(0.0, self.cur_vars["iris_screw_1_2"] - 2.8)
            m23 = 0.540 + 0.065 * (self.cur_vars["iris_w_2_3"] - 22.2) + 0.048 * max(0.0, self.cur_vars["iris_screw_2_3"] - 2.8)
            m34 = 0.515 + 0.065 * (self.cur_vars["iris_w_3_4"] - 22.2) + 0.048 * max(0.0, self.cur_vars["iris_screw_3_4"] - 2.8)
            ms1 = float(cm_star.matrix[0, 1]) + 0.13 * (self.cur_vars["tap_h_in"] - 5.85)
            m4l = float(cm_star.matrix[4, 5]) + 0.13 * (self.cur_vars["tap_h_out"] - 5.85)

            m[0, 1] = m[1, 0] = ms1
            m[4, 5] = m[5, 4] = m4l
            m[1, 2] = m[2, 1] = m12
            m[2, 3] = m[3, 2] = m23
            m[3, 4] = m[4, 3] = m34
            m[1, 1] = 1.8 * (self.cur_vars["rod_L1"] - 26.25)
            m[2, 2] = 1.8 * (self.cur_vars["rod_L2"] - 25.95)
            m[3, 3] = 1.8 * (self.cur_vars["rod_L3"] - 25.95)
            m[4, 4] = 1.8 * (self.cur_vars["rod_L4"] - 26.25)

            sim = simulate_coupling_matrix(
                CouplingMatrix.from_array(m, "inline"),
                center_freq_mhz=f0,
                bandwidth_mhz=bw,
                freq_mhz=freq_mhz,
                unloaded_q=4200.0,
            )
            lines = ["# MHz S RI R 50"]
            for idx_f, fm in enumerate(freq_mhz):
                lines.append(
                    f"{fm:.6f} {sim.s11[idx_f].real:.8e} {sim.s11[idx_f].imag:.8e} "
                    f"{sim.s21[idx_f].real:.8e} {sim.s21[idx_f].imag:.8e} "
                    f"{sim.s21[idx_f].real:.8e} {sim.s21[idx_f].imag:.8e} "
                    f"{sim.s22[idx_f].real:.8e} {sim.s22[idx_f].imag:.8e}"
                )
            Path(s2p_out).write_text("\n".join(lines) + "\n", encoding="utf-8")
            return {"ok": True, "elapsed_s": 0.02}

        def apply_vars(self, *, variables: dict[str, str]) -> dict[str, object]:
            return {"ok": True}

        def close(self) -> None:
            return None

    mgr = HfssAutoAsmManager(exports_root=Path(str(tmp_path)) / "hfss_jobs")
    started = mgr.start_job(
        payload=payload,
        target_matrix=cm_star.matrix,
        topology="inline",
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        mode="design_screwless",
        target_rl_db=20.0,
        max_iterations=8,
        half_symmetry=True,
        verify_full_model=False,
        worker_factory=lambda _d: _StaggeredSaturationWorker(),
    )
    job_id = started["job_id"]
    deadline = time.time() + 25.0
    st = mgr.get_job(job_id)
    while st["status"] in ("starting", "running", "verifying_full") and time.time() < deadline:
        time.sleep(0.03)
        st = mgr.get_job(job_id)

    # Verify BOTH staggered stage-2 rebuilds occurred with distinct HFSS design names!
    assert len(rebuild_events) == 2, f"Expected 2 staggered Stage-2 rebuilds, got {rebuild_events}"
    assert rebuild_events[0]["full_name"] != rebuild_events[1]["full_name"]
    assert float(rebuild_events[0]["isc_1_2"]) > 6.0 and float(rebuild_events[0]["isc_2_3"]) == 0.0
    assert float(rebuild_events[1]["isc_1_2"]) > 6.0 and float(rebuild_events[1]["isc_2_3"]) > 4.5
    assert rebuild_events[1]["delete_previous_designs"] is True

    assert st["escalated_iris_indices"] == [0, 1]
    assert st["active_vars"] == [
        "rod_L1",
        "rod_L2",
        "tap_h_in",
        "iris_screw_1_2",
        "iris_screw_2_3",
    ]
    assert st["converged"] is True, f"Expected RL >= 20 dB convergence, got state: {st['message']}"
    assert float(st["best_rl_db"]) >= 20.0
    best_isc = st["best_design"]["iris_screw_depths_mm"]
    assert best_isc[0] > 9.0 and best_isc[1] > 5.0 and best_isc[2] == pytest.approx(best_isc[0])
