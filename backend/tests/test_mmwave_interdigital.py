"""End-to-end regression suite for V7.3 mmWave interdigital inline square stepped-SIR filters.

Validates the full 47.2–52.2 GHz (f0 = 49.64 GHz) 9th-order compact CNC-manufacturable
design across synthesis, single-unit eigenmode physics, EM calibration, 3D CAD,
flush 67 GHz feedthrough beads, half-model HFSS pyAEDT script generation, CNC BOM,
and tolerance analysis.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.analysis import run_cnc_tolerance_analysis  # noqa: E402
from app.core.dimension import (  # noqa: E402
    select_metric_screw_diameter_mm,
    simulate_single_resonator_unit,
    solve_coaxial_rod_length_mm,
)
from app.core.opt import run_em_calibration_wizard, run_space_mapping  # noqa: E402
from app.core.response import simulate_coupling_matrix  # noqa: E402
from app.core.synth import synthesize_coupling_matrix  # noqa: E402
from app.services.hfss_auto_asm import build_asm_variable_plan  # noqa: E402
from bridge_em.bom_export import build_coaxial_machining_bom  # noqa: E402
from bridge_em.geometry_3d import (  # noqa: E402
    CoaxialCavity3DParams,
    build_coaxial_cavity_model,
    resolve_feedthrough_dims,
)
from bridge_em.solvers import (  # noqa: E402
    build_universal_aedt_script,
    check_coax_half_symmetry,
    extract_coaxial_port_planes,
    extract_native_coax_hfss_spec,
)


def _synthesize_49p64ghz_n9(unloaded_q: float) -> tuple[Any, dict[str, float]]:
    out = synthesize_coupling_matrix(
        order=9,
        return_loss_db=22.0,
        prototype="chebyshev",
        topology="inline",
    )
    cm = out.matrix
    M = cm.matrix if hasattr(cm, "matrix") else np.asarray(cm, dtype=float)

    # Dense passband sweep (47.2 - 52.2 GHz) + wide stopband sweep (0.5 - 67.0 GHz)
    pb_resp = simulate_coupling_matrix(
        M,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        num_points=401,
        span_factor=1.2,
        unloaded_q=unloaded_q,
    )
    f_pb = pb_resp.freq_mhz
    in_pb = (f_pb >= 47200.0) & (f_pb <= 52200.0)
    s21_pb = pb_resp.s21_db[in_pb]
    s11_pb = pb_resp.s11_db[in_pb]
    gd_pb = pb_resp.group_delay_ns[in_pb]

    il_max_db = float(-np.min(s21_pb))
    il_min_db = float(-np.max(s21_pb))
    ripple_db = il_max_db - il_min_db
    rl_min_db = float(-np.max(s11_pb))
    gamma_max = 10.0 ** (-rl_min_db / 20.0)
    vswr_max = (1.0 + gamma_max) / max(1e-9, 1.0 - gamma_max)
    gd_var_ns = float(np.max(gd_pb) - np.min(gd_pb))

    # Stopband sweep covering DC-43.5 GHz and 56-67 GHz
    sb_resp = simulate_coupling_matrix(
        M,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        freq_mhz=np.linspace(500.0, 67000.0, 1331),
        unloaded_q=unloaded_q,
    )
    f_sb = sb_resp.freq_mhz
    low_sb = (f_sb >= 500.0) & (f_sb <= 43500.0)
    high_sb = (f_sb >= 56000.0) & (f_sb <= 67000.0)
    rej_low_db = float(np.max(sb_resp.s21_db[low_sb]))
    rej_high_db = float(np.max(sb_resp.s21_db[high_sb]))

    return cm, {
        "il_max_db": il_max_db,
        "ripple_db": ripple_db,
        "vswr_max": vswr_max,
        "gd_var_ns": gd_var_ns,
        "rej_low_db": rej_low_db,
        "rej_high_db": rej_high_db,
    }


@pytest.mark.parametrize("unloaded_q", [900.0, 1200.0])
def test_47p2_52p2ghz_n9_synthesis_meets_all_six_specs(unloaded_q: float) -> None:
    """N=9 inline Chebyshev (f0=49.64 GHz, BW=5.9 GHz, RL=22 dB) meets all 6 user specs."""
    _, metrics = _synthesize_49p64ghz_n9(unloaded_q)
    assert metrics["il_max_db"] <= 1.5, f"IL={metrics['il_max_db']:.3f} dB > 1.5 dB"
    assert metrics["vswr_max"] <= 1.3, f"VSWR={metrics['vswr_max']:.3f} > 1.3"
    assert metrics["ripple_db"] <= 0.4, f"Ripple={metrics['ripple_db']:.3f} dB > 0.4 dB"
    assert metrics["gd_var_ns"] <= 0.30, f"GD var={metrics['gd_var_ns']:.4f} ns > 0.30 ns"
    assert metrics["rej_low_db"] <= -80.0, f"DC-43.5GHz={metrics['rej_low_db']:.2f} dBc > -80"
    assert metrics["rej_high_db"] <= -60.0, f"56-67GHz={metrics['rej_high_db']:.2f} dBc > -60"


def test_mmwave_square_stepped_sir_unit_physics() -> None:
    """Square stepped-SIR resonator at 49.64 GHz solves cleanly with spurious > 100 GHz."""
    rod_len_mm = solve_coaxial_rod_length_mm(
        49640.0,
        outer_diameter_mm=2.20,
        inner_diameter_mm=0.54,
        cavity_height_mm=1.80,
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=0.90,
        top_hat_thickness_mm=0.40,
        tuning_screw_depth_mm=0.0,
        tuning_screw_diameter_mm=0.80,
    )
    assert 0.70 < rod_len_mm < 1.20

    # Hollow waveguide TE10 cutoff for b = 2.20 mm must exceed 67 GHz stopband ceiling
    fc_te10_ghz = 299.792458 / (2.0 * 2.20)
    assert fc_te10_ghz > 67.0

    unit = simulate_single_resonator_unit(
        kind="coaxial",
        material="silver",
        outer_diameter_mm=2.20,
        inner_diameter_mm=0.54,
        rod_length_mm=rod_len_mm,
        cavity_height_mm=1.80,
        cross_section="square",
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=0.90,
        top_hat_thickness_mm=0.40,
        tuning_screw_depth_mm=0.0,
        tuning_screw_diameter_mm=0.80,
        cavity_corner_radius_mm=0.30,
    )
    assert abs(unit.f_res_mhz - 49640.0) < 120.0
    assert unit.unloaded_q > 1200.0
    assert unit.f_spurious_mhz > 100000.0

    # Ka/V-band metric screw selector unlocks M0.8
    assert select_metric_screw_diameter_mm(49640.0, 2.20, 0.54) == (0.8, "M0.8")
    assert select_metric_screw_diameter_mm(32000.0, 3.60, 1.35) == (1.0, "M1.0")


def test_em_calibration_interdigital_inline_mmwave() -> None:
    """EM calibration wizard handles interdigital_inline square stepped-SIR at 49.64 GHz."""
    cm, _ = _synthesize_49p64ghz_n9(1200.0)
    cal = run_em_calibration_wizard(
        cm,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=2.20,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.54,
        iris_thickness_mm=0.60,
        cross_coupling_style="interdigital_inline",
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=0.90,
        top_hat_thickness_mm=0.40,
    )
    init = cal.initial_dimensions
    assert len(init["resonator_lengths_mm"]) == 9
    # Calibrated square stepped-SIR rod lengths must match ~0.942 mm (not circular straight-rod 1.19 mm!)
    assert all(0.85 < rl < 1.05 for rl in init["resonator_lengths_mm"])
    assert len(init["coupling_dims_mm"]) == 8
    assert all(0.30 < iw < 2.15 for iw in init["coupling_dims_mm"])
    # Symmetric iris widths across odd N=9
    for k in range(4):
        assert init["coupling_dims_mm"][k] == pytest.approx(
            init["coupling_dims_mm"][7 - k], abs=1e-3
        )
    assert 0.12 < init["port_dims_mm"][0] < init["resonator_lengths_mm"][0]
    assert init["port_dims_mm"][0] == pytest.approx(init["port_dims_mm"][1], abs=1e-3)

    # Space Mapping ASM must converge cleanly at 49.64 GHz without lb > ub inversion
    sm = run_space_mapping(
        cm,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        filter_kind="coaxial_cavity",
        target_rl_db=18.0,
        max_iterations=8,
        cavity_width_mm=2.20,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.54,
        rod_lengths_mm=init["resonator_lengths_mm"],
        iris_widths_mm=init["coupling_dims_mm"],
        tap_heights_mm=init["port_dims_mm"],
    )
    assert sm.converged is True
    assert sm.final_rl_db >= 18.0
    assert all(0.5 < rl < 1.7 for rl in sm.final_design.resonator_lengths_mm)
    assert all(0.08 <= th < 1.2 for th in sm.final_design.port_dims_mm)


def test_mmwave_interdigital_3d_hfss_bom_and_tolerance() -> None:
    """Verify 3D CAD, flush 67 GHz beads, screwless vs M0.8, half-symmetry, HFSS script, BOM & tolerance."""
    # 1. Both 67 GHz feedthrough presets hit 50.0 ohm with TE11 > 75 GHz
    for preset, min_te11 in (("conn_185_ptfe_030", 100.0), ("bead_020_mmwave", 75.0)):
        p_ft = CoaxialCavity3DParams(
            order=9,
            cavity_width_mm=2.20,
            cavity_height_mm=1.80,
            cavity_corner_radius_mm=0.30,
            cross_section="square",
            post_cross_section="square",
            post_style="stepped_sir",
            rod_diameter_mm=0.54,
            top_hat_diameter_mm=0.90,
            top_hat_thickness_mm=0.40,
            rod_lengths_mm=(0.942,) * 9,
            iris_widths_mm=(1.819, 1.674, 1.645, 1.637, 1.637, 1.645, 1.674, 1.819),
            iris_thickness_mm=0.60,
            wall_thickness_mm=2.20,
            tuning_screw_diameter_mm=0.80,
            tuning_screw_depths_mm=(0.0,) * 9,
            tap_heights_mm=(0.251, 0.251),
            port_heights_mm=(0.90, 0.90),
            port_face="end_wall",
            tap_style="direct_tap",
            tap_connection_style="bent_pin",
            feedthrough_preset=preset,
            cross_coupling_style="interdigital_inline",
            housing_material="silver",
        )
        ft = resolve_feedthrough_dims(p_ft)
        assert float(ft["z0_ohm"]) == pytest.approx(50.0, abs=0.5)
        assert float(ft["te11_ghz"]) > min_te11

    # 2. Screwless 3D model: watertight, 0 tuning screws, 0 external SMA flanges, exact envelope
    p_screwless = CoaxialCavity3DParams(
        order=9,
        cavity_width_mm=2.20,
        cavity_height_mm=1.80,
        cavity_corner_radius_mm=0.30,
        cross_section="square",
        post_cross_section="square",
        post_style="stepped_sir",
        rod_diameter_mm=0.54,
        top_hat_diameter_mm=0.90,
        top_hat_thickness_mm=0.40,
        rod_lengths_mm=(0.942,) * 9,
        iris_widths_mm=(1.819, 1.674, 1.645, 1.637, 1.637, 1.645, 1.674, 1.819),
        iris_thickness_mm=0.60,
        wall_thickness_mm=2.20,
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depths_mm=(0.0,) * 9,
        tap_heights_mm=(0.251, 0.251),
        port_heights_mm=(0.90, 0.90),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="bent_pin",
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="interdigital_inline",
        housing_material="silver",
    )
    mdl_sl = build_coaxial_cavity_model(p_screwless)
    assert mdl_sl.is_watertight
    assert [pt.id for pt in mdl_sl.parts if pt.category == "tuning_screw"] == []
    assert [
        pt.id
        for pt in mdl_sl.parts
        if "flange" in pt.id or "barrel" in pt.id or "hex_nut" in pt.id
    ] == []
    bmin, bmax = mdl_sl.bounding_box_mm
    assert (bmax[0] - bmin[0]) == pytest.approx(29.0, abs=0.05)
    assert (bmax[1] - bmin[1]) == pytest.approx(6.6, abs=0.05)
    assert (bmax[2] - bmin[2]) == pytest.approx(6.2, abs=0.05)

    # 3. Screwed M0.8 variant: 9 tuning screws (5 top-lid + 4 bottom-floor)
    p_m08 = CoaxialCavity3DParams(
        order=9,
        cavity_width_mm=2.20,
        cavity_height_mm=1.80,
        cavity_corner_radius_mm=0.30,
        cross_section="square",
        post_cross_section="square",
        post_style="stepped_sir",
        rod_diameter_mm=0.54,
        top_hat_diameter_mm=0.90,
        top_hat_thickness_mm=0.40,
        rod_lengths_mm=(0.942,) * 9,
        iris_widths_mm=(1.819, 1.674, 1.645, 1.637, 1.637, 1.645, 1.674, 1.819),
        iris_thickness_mm=0.60,
        wall_thickness_mm=2.20,
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depths_mm=(0.12,) * 9,
        tap_heights_mm=(0.251, 0.251),
        port_heights_mm=(0.90, 0.90),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="bent_pin",
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="interdigital_inline",
        housing_material="silver",
    )
    mdl_m08 = build_coaxial_cavity_model(p_m08)
    assert mdl_m08.is_watertight
    assert len([pt for pt in mdl_m08.parts if pt.category == "tuning_screw"]) == 9

    # 4. Half-symmetry routing:
    #    - Inline end_wall (both odd N=9 and even N=8 interdigital_inline) -> Y=0 longitudinal_h!
    #    - Explicit Even/Odd (or side_wall) rejects even N=8 interdigital_inline with clear message.
    ok_9, _ = check_coax_half_symmetry(p_screwless)
    assert ok_9 is True
    p_even8 = CoaxialCavity3DParams(
        order=8,
        cavity_width_mm=2.20,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.54,
        rod_lengths_mm=(0.942,) * 8,
        iris_widths_mm=(1.80, 1.65, 1.63, 1.62, 1.63, 1.65, 1.80),
        iris_thickness_mm=0.60,
        wall_thickness_mm=2.20,
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depths_mm=(0.0,) * 8,
        tap_heights_mm=(0.25, 0.25),
        port_heights_mm=(0.90, 0.90),
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="interdigital_inline",
    )
    ok_8_long, _ = check_coax_half_symmetry(p_even8)
    assert ok_8_long is True
    ok_8_eo, reason_8 = check_coax_half_symmetry(p_even8, symmetry_mode="even_odd")
    assert ok_8_eo is False
    assert "偶数阶" in reason_8

    # 5. Native HFSS pyAEDT script compiles cleanly with half_symmetry=True (auto -> longitudinal_h Y>=0)
    spec_half = extract_native_coax_hfss_spec(p_screwless, half_symmetry=True)
    assert spec_half["half_symmetry"] is True
    assert spec_half["symmetry_mode"] == "longitudinal_h"
    assert spec_half["symmetry_plane"] == "ZX"
    assert spec_half["symmetry_axis"] == "Y"
    assert spec_half["keep_side"] == "PositiveOnly"
    assert spec_half["inverted_posts"] == [1, 3, 5, 7]
    assert len(spec_half["ports"]) == 2
    script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=9,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        step_path="dummy.step",
        project_path="dummy.aedt",
        s2p_path="dummy.s2p",
        status_path="dummy.json",
        bbox_min_mm=mdl_sl.bounding_box_mm[0],
        bbox_max_mm=mdl_sl.bounding_box_mm[1],
        port_planes=[],
        native_coax_spec=spec_half,
    )
    compile(script, "<mmwave_hfss>", "exec")
    assert "'hat_t + 0.03mm'" in script

    # 6. BOM: 0 fasteners in screwless mode, 9 M0.8 in screwed mode, EDM craft note present
    bom_sl = build_coaxial_machining_bom(p_screwless, center_freq_mhz=49640.0, bandwidth_mhz=5900.0)
    assert bom_sl["screw_bom"] == []
    assert "阶梯方形 SIR 加工工艺提示" in bom_sl["markdown"]
    assert all(row["has_tuning_screw"] is False for row in bom_sl["cavities"])
    assert [row["post_orientation"] for row in bom_sl["cavities"]] == [
        "upright_floor",
        "inverted_lid",
        "upright_floor",
        "inverted_lid",
        "upright_floor",
        "inverted_lid",
        "upright_floor",
        "inverted_lid",
        "upright_floor",
    ]

    bom_m08 = build_coaxial_machining_bom(p_m08, center_freq_mhz=49640.0, bandwidth_mhz=5900.0)
    assert len(bom_m08["screw_bom"]) == 1
    assert bom_m08["screw_bom"][0]["spec"] == "M0.8×0.20"
    assert bom_m08["screw_bom"][0]["qty"] == 9

    # 7. CNC tolerance analysis works cleanly at mmWave scale
    cm, _ = _synthesize_49p64ghz_n9(1200.0)
    tol_m08 = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        cavity_height_mm=1.80,
        rod_lengths_mm=[0.942] * 9,
        iris_widths_mm=[1.819, 1.674, 1.645, 1.637, 1.637, 1.645, 1.674, 1.819],
        tuning_screw_diameters_mm=[0.80] * 9,
        tuning_screw_depths_mm=[0.12] * 9,
        rod_tol_mm=0.01,
        iris_tol_mm=0.01,
        num_samples=60,
        seed=42,
        unloaded_q=1200.0,
    )
    assert math.isfinite(tol_m08.as_machined_yield_pct)
    assert len(tol_m08.per_cavity_margin) == 9
    assert tol_m08.per_cavity_margin[0]["screw_spec"] == "M0.8"

    # 8. Screwless CNC tolerance + bead_only port-plane extraction + Auto-ASM odd/even/screw_tune plans
    tol_sl = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        cavity_height_mm=1.80,
        rod_lengths_mm=[0.942] * 9,
        iris_widths_mm=[1.819, 1.674, 1.645, 1.637, 1.637, 1.645, 1.674, 1.819],
        tuning_screw_diameters_mm=[0.80] * 9,
        tuning_screw_depths_mm=[0.0] * 9,
        rod_tol_mm=0.005,
        iris_tol_mm=0.005,
        num_samples=40,
        seed=42,
        unloaded_q=1200.0,
    )
    assert math.isfinite(tol_sl.as_machined_yield_pct)

    planes = extract_coaxial_port_planes(mdl_sl)
    assert len(planes) == 2
    assert all(0.35 <= float(pl["radius_mm"]) <= 0.70 for pl in planes)

    # Odd N=9 half-symmetry design_screwless plan
    plan_odd = build_asm_variable_plan(
        order=9,
        cavity_w=2.20,
        cavity_h=1.80,
        rod_d=0.54,
        hat_d=0.90,
        post_style="stepped_sir",
        rod_lengths=[0.942] * 9,
        screw_depths=[0.0] * 9,
        iris_widths=[1.819, 1.674, 1.645, 1.637, 1.637, 1.645, 1.674, 1.819],
        tap_heights=(0.251, 0.251),
        cross_pairs=[],
        cross_style="interdigital_inline",
        cross_widths={},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=True,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
    )
    assert all(v.lo < v.hi for v in plan_odd)
    assert any(v.name == "tap_h_in" and v.init_diag_sens > 0 for v in plan_odd)
    rod1_var = next(v for v in plan_odd if v.name == "rod_L1")
    assert 12.0 < rod1_var.init_diag_sens < 30.0
    assert rod1_var.max_step <= 0.12

    # Even N=8 full-model plan: output post R8 is inverted -> tap_h_out in world Z (~1.55 mm) with negative sens
    plan_even = build_asm_variable_plan(
        order=8,
        cavity_w=2.20,
        cavity_h=1.80,
        rod_d=0.54,
        hat_d=0.90,
        post_style="stepped_sir",
        rod_lengths=[0.942] * 8,
        screw_depths=[0.0] * 8,
        iris_widths=[1.80, 1.65, 1.63, 1.62, 1.63, 1.65, 1.80],
        tap_heights=(0.25, 0.25),
        cross_pairs=[],
        cross_style="interdigital_inline",
        cross_widths={},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=False,
    )
    tap_out_var = next(v for v in plan_even if v.name == "tap_h_out")
    assert tap_out_var.init_val == pytest.approx(1.55, abs=0.02)
    assert tap_out_var.lo > 0.85 and tap_out_var.hi < 1.80
    assert tap_out_var.init_diag_sens < 0

    # mmWave screw_tune plan keeps valid lo < hi and small max_step
    plan_screw = build_asm_variable_plan(
        order=9,
        cavity_w=2.20,
        cavity_h=1.80,
        rod_d=0.54,
        hat_d=0.90,
        post_style="stepped_sir",
        rod_lengths=[0.942] * 9,
        screw_depths=[0.12] * 9,
        iris_widths=[1.819, 1.674, 1.645, 1.637, 1.637, 1.645, 1.674, 1.819],
        iris_screw_depths=[0.10] * 8,
        tap_heights=(0.251, 0.251),
        cross_pairs=[],
        cross_style="interdigital_inline",
        cross_widths={},
        cross_pens={},
        mode="screw_tune",
        half_symmetry=True,
        tuning_screw_diameters=[0.8] * 9,
        iris_screw_diameters=[0.8] * 8,
    )
    assert all(v.lo < v.hi and v.max_step <= 0.25 for v in plan_screw)


def test_mmwave_rfproj_http_api_roundtrip() -> None:
    """FastAPI HTTP roundtrip simulating opening the 49.64 GHz N=9 .rfproj.json in the Web UI.

    Verifies that every Stage 2/3 endpoint accepts both clean gated payloads and legacy
    stepped_sir payloads that include hollow_bore_diameter_mm=0.3 / hollow_bore_depth_mm=0.3.
    """
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    cm, _ = _synthesize_49p64ghz_n9(1200.0)
    matrix = cm.matrix.tolist() if hasattr(cm, "matrix") else np.asarray(cm, dtype=float).tolist()
    iris_widths = [1.8192, 1.6743, 1.645, 1.6365, 1.6365, 1.645, 1.6743, 1.8192]

    geom_payload = {
        "filter_kind": "coaxial_cavity",
        "order": 9,
        "matrix": matrix,
        "center_freq_mhz": 49640.0,
        "bandwidth_mhz": 5900.0,
        "fmt": "step",
        "cavity_width_mm": 2.2,
        "cavity_height_mm": 1.8,
        "rod_diameter_mm": 0.54,
        "rod_lengths_mm": [0.942] * 9,
        "iris_widths_mm": iris_widths,
        "tap_heights_mm": [0.2514, 0.2514],
        "cross_section": "square",
        "cavity_corner_radius_mm": 0.3,
        "post_cross_section": "square",
        "post_style": "stepped_sir",
        "top_hat_diameter_mm": 0.9,
        "top_hat_thickness_mm": 0.4,
        "tuning_screw_diameter_mm": 0.8,
        "iris_screw_diameter_mm": 0.8,
        "iris_screw_diameters_mm": [0.8] * 8,
        "tuning_screw_depths_mm": [0.0] * 9,
        "wall_thickness_mm": 2.2,
        "iris_thickness_mm": 0.6,
        "iris_thicknesses_mm": [0.6] * 8,
        "iris_screw_depths_mm": [0.0] * 8,
        "iris_coupling_screw_depth_mm": 0.0,
        "tap_style": "direct_tap",
        "port_face": "end_wall",
        "probe_gap_mm": 0.2,
        "loop_area_mm2": 1.0,
        "cross_coupling_style": "interdigital_inline",
        "housing_material": "silver",
        "resonator_material": "silver",
        "screw_material": "silver",
        "waveport_deembed": True,
        "feedthrough_preset": "conn_185_ptfe_030",
        "feedthrough_dielectric": "ptfe",
        "feedthrough_er": 2.05,
        "feedthrough_tand": 0.0002,
        "feedthrough_pin_diameter_mm": 0.3,
        "feedthrough_diel_diameter_mm": 0.99,
        "feedthrough_sleeve_diameter_mm": 1.35,
        "feedthrough_pin_protrusion_mm": 0.38,
        "tap_connection_style": "bent_pin",
        "tap_arm_width_mm": 0.15,
        "tap_arm_thickness_mm": 0.15,
        "tap_wall_clearance_mm": 0.15,
        "port_heights_mm": [0.9, 0.9],
    }

    # 1. Clean gated payload -> 200 OK, exact 29.0 x 6.6 x 6.2 mm envelope, 0 tuning screws
    r_prev = client.post("/api/v1/em/geometry/preview", json=geom_payload)
    assert r_prev.status_code == 200, r_prev.text
    d_prev = r_prev.json()["data"]
    assert d_prev["watertight"] is True
    assert d_prev["bounding_box_mm"]["size"] == pytest.approx([29.0, 6.6, 6.2], abs=0.05)
    assert d_prev["metadata"]["top_hat_diameter_mm"] == pytest.approx(0.9, abs=1e-3)
    assert [p for p in d_prev["parts"] if p["category"] == "tuning_screw"] == []

    # 2. Legacy payload carrying hollow_bore_* = 0.3 on stepped_sir -> must NOT 422
    legacy_payload = {
        **geom_payload,
        "hollow_bore_diameter_mm": 0.3,
        "hollow_bore_depth_mm": 0.3,
    }
    r_legacy = client.post("/api/v1/em/geometry/preview", json=legacy_payload)
    assert r_legacy.status_code == 200, r_legacy.text

    # 3. BOM endpoint -> 200 OK
    r_bom = client.post("/api/v1/em/geometry/bom", json=geom_payload)
    assert r_bom.status_code == 200, r_bom.text

    # 4. Single-unit eigenmode, solve-rod, tap-qe-sweep -> 200 OK
    r_unit = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "material": "silver",
            "resonator_material": "silver",
            "er": 1.0,
            "outer_diameter_mm": 2.2,
            "inner_diameter_mm": 0.54,
            "rod_length_mm": 0.942,
            "cavity_height_mm": 1.8,
            "tuning_screw_depth_mm": 0.0,
            "cross_section": "square",
            "cavity_corner_radius_mm": 0.3,
            "post_cross_section": "square",
            "post_style": "stepped_sir",
            "top_hat_diameter_mm": 0.9,
            "top_hat_thickness_mm": 0.4,
            "hollow_bore_diameter_mm": None,
            "hollow_bore_depth_mm": None,
            "tuning_screw_diameter_mm": 0.8,
        },
    )
    assert r_unit.status_code == 200, r_unit.text

    r_solve = client.post(
        "/api/v1/dimension/solve-rod",
        json={
            "target_f0_mhz": 49640.0,
            "outer_diameter_mm": 2.2,
            "inner_diameter_mm": 0.54,
            "cavity_height_mm": 1.8,
            "cross_section": "square",
            "cavity_corner_radius_mm": 0.3,
            "post_cross_section": "square",
            "post_style": "stepped_sir",
            "top_hat_diameter_mm": 0.9,
            "top_hat_thickness_mm": 0.4,
            "hollow_bore_diameter_mm": None,
            "hollow_bore_depth_mm": None,
            "tuning_screw_diameter_mm": 0.8,
            "tuning_screw_depth_mm": 0.0,
        },
    )
    assert r_solve.status_code == 200, r_solve.text

    r_tap = client.post(
        "/api/v1/dimension/tap-qe-sweep",
        json={
            "tap_style": "direct_tap",
            "port_face": "end_wall",
            "center_freq_mhz": 49640.0,
            "outer_diameter_mm": 2.2,
            "inner_diameter_mm": 0.54,
            "post_cross_section": "square",
            "rod_length_mm": 0.942,
            "cavity_height_mm": 1.8,
            "port_height_in_mm": 0.9,
            "port_height_out_mm": 0.9,
            "insulator_radius_mm": 0.495,
            "tap_connection_style": "bent_pin",
            "tap_arm_width_mm": 0.15,
            "tap_arm_thickness_mm": 0.15,
            "tap_wall_clearance_mm": 0.15,
            "target_qe_in": 8.0,
            "target_qe_out": 8.0,
        },
    )
    assert r_tap.status_code == 200, r_tap.text

    # 5. Calibration & Space Mapping -> 200 OK
    r_cal = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": matrix,
            "center_freq_mhz": 49640.0,
            "bandwidth_mhz": 5900.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 2.2,
            "cavity_height_mm": 1.8,
            "rod_diameter_mm": 0.54,
            "post_style": "stepped_sir",
            "post_cross_section": "square",
            "top_hat_diameter_mm": 0.9,
            "top_hat_thickness_mm": 0.4,
            "iris_thickness_mm": 0.6,
            "iris_coupling_screw_depth_mm": 0.0,
            "cross_coupling_style": "interdigital_inline",
        },
    )
    assert r_cal.status_code == 200, r_cal.text

    r_sm = client.post(
        "/api/v1/em/space-mapping",
        json={
            "matrix": matrix,
            "topology": "inline",
            "center_freq_mhz": 49640.0,
            "bandwidth_mhz": 5900.0,
            "filter_kind": "coaxial_cavity",
            "target_rl_db": 18.0,
            "max_iterations": 8,
            "cavity_width_mm": 2.2,
            "cavity_height_mm": 1.8,
            "rod_diameter_mm": 0.54,
            "rod_lengths_mm": [0.942] * 9,
            "iris_widths_mm": iris_widths,
            "tap_heights_mm": [0.2514, 0.2514],
        },
    )
    assert r_sm.status_code == 200, r_sm.text
    assert r_sm.json()["data"]["converged"] is True


def test_all_topology_port_l_sign_canonicalization() -> None:
    """All topologies normalize Port S & Port L positive while preserving physical TZ signs."""
    cases = [
        (4, "inline", []),
        (5, "inline", []),
        (9, "inline", []),
        (4, "folded", [-2.0j, 2.0j]),
        (4, "cq", [-2.2j, 2.2j]),
        (3, "ct", [2.2j]),
        (4, "cul_de_sac", [-2.2j, 2.2j]),
        (4, "arrow", [-2.2j, 2.2j]),
        (4, "box", [2.2j]),
        (6, "extended_box", [-2.0j, 2.0j]),
    ]
    for order, topo, tzs in cases:
        res = synthesize_coupling_matrix(
            order=order,
            return_loss_db=20.0,
            prototype="generalized_chebyshev" if tzs else "chebyshev",
            topology=topo,
            transmission_zeros=tzs,
        )
        M = res.matrix.matrix
        assert M[0, 1] > 0.0, f"{topo} N={order}: M[S,1]={M[0,1]} not positive"
        assert M[order, order + 1] > 0.0, f"{topo} N={order}: M[N,L]={M[order, order+1]} not positive"
        if topo == "inline" and not tzs:
            assert float(np.min(M)) >= -1e-9, f"inline N={order} had negative entry: {np.min(M)}"
            for k in range(1, order):
                assert M[k, k + 1] > 0.0
        if topo == "cq":
            # Symmetric real-axis TZ pair requires negative cross-coupling M[1,4] < 0
            assert M[1, 4] < 0.0


def test_open_channel_wall_less_interdigital_full_pipeline() -> None:
    """Wall-less open-channel interdigital square stepped-SIR (0 iris walls) end-to-end."""
    from fastapi.testclient import TestClient

    from app.main import app

    cm, _ = _synthesize_49p64ghz_n9(1450.0)
    cal = run_em_calibration_wizard(
        cm,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.52,
        iris_thickness_mm=0.0,
        cross_coupling_style="interdigital_inline",
        channel_mode="open_channel",
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=0.86,
        top_hat_thickness_mm=0.40,
    )
    assert cal.coupling_k_curve.increasing is False
    init = cal.initial_dimensions
    assert init["channel_mode"] == "open_channel"
    assert len(init["post_spacings_mm"]) == 8
    for k in range(4):
        assert init["post_spacings_mm"][k] == pytest.approx(
            init["post_spacings_mm"][7 - k], abs=1e-3
        )

    sm = run_space_mapping(
        cm,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        filter_kind="coaxial_cavity",
        target_rl_db=20.0,
        max_iterations=8,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.52,
        rod_lengths_mm=init["resonator_lengths_mm"],
        post_spacings_mm=init["post_spacings_mm"],
        channel_mode="open_channel",
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=0.86,
        top_hat_thickness_mm=0.40,
        tap_heights_mm=init["port_dims_mm"],
    )
    assert sm.converged is True
    assert sm.final_rl_db >= 20.0
    assert sm.final_design.channel_mode == "open_channel"
    assert len(sm.final_design.coupling_dims_mm) == 8

    params = CoaxialCavity3DParams(
        order=9,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        cavity_corner_radius_mm=0.25,
        cross_section="square",
        post_cross_section="square",
        post_style="stepped_sir",
        rod_diameter_mm=0.52,
        top_hat_diameter_mm=0.86,
        top_hat_thickness_mm=0.40,
        rod_lengths_mm=tuple(sm.final_design.resonator_lengths_mm),
        iris_widths_mm=(1.90,) * 8,
        post_spacings_mm=tuple(sm.final_design.coupling_dims_mm),
        end_wall_clearances_mm=(0.95, 0.95),
        channel_mode="open_channel",
        iris_thickness_mm=0.0,
        wall_thickness_mm=2.00,
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depths_mm=(0.0,) * 9,
        tap_heights_mm=tuple(sm.final_design.port_dims_mm),
        port_heights_mm=(0.90, 0.90),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="interdigital_inline",
        housing_material="silver",
    )
    mdl = build_coaxial_cavity_model(params)
    assert mdl.is_watertight
    assert [pt.id for pt in mdl.parts if pt.id.startswith("iris_wall_")] == []
    assert len([pt.id for pt in mdl.parts if "fillet" in pt.id]) == 4
    bmin, bmax = mdl.bounding_box_mm
    assert 20.0 < (bmax[0] - bmin[0]) < 24.5
    assert (bmax[1] - bmin[1]) == pytest.approx(5.90, abs=0.05)
    assert (bmax[2] - bmin[2]) == pytest.approx(5.80, abs=0.05)

    # Half-symmetry, native HFSS parametric pitch variables, and BOM spacing table
    ok_sym, _ = check_coax_half_symmetry(params)
    assert ok_sym is True
    spec_hfss = extract_native_coax_hfss_spec(params, half_symmetry=True)
    assert spec_hfss["channel_mode"] == "open_channel"
    assert spec_hfss["main_irises"] == []
    script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=9,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        step_path="model.step",
        project_path="model.aedt",
        s2p_path="model.s2p",
        status_path="status.json",
        bbox_min_mm=bmin,
        bbox_max_mm=bmax,
        port_planes=extract_coaxial_port_planes(mdl),
        native_coax_spec=spec_hfss,
    )
    assert '"channel_mode": "open_channel"' in script
    assert "post_spacings_mm" in script
    assert "pitch_%d_%d" in script
    assert "s_end_in" in script

    bom = build_coaxial_machining_bom(params)
    assert "中心节距 s_ij" in bom["markdown"]

    # Bead-only tap-qe-sweep produces ZERO bogus SMA flange warnings
    client = TestClient(app)
    r_tap = client.post(
        "/api/v1/dimension/tap-qe-sweep",
        json={
            "tap_style": "direct_tap",
            "port_face": "end_wall",
            "center_freq_mhz": 49640.0,
            "outer_diameter_mm": 1.90,
            "inner_diameter_mm": 0.52,
            "post_cross_section": "square",
            "rod_length_mm": sm.final_design.resonator_lengths_mm[0],
            "cavity_height_mm": 1.80,
            "port_height_in_mm": 0.90,
            "port_height_out_mm": 0.90,
            "insulator_radius_mm": 0.495,
            "flange_half_height_mm": 0.675,
            "tap_connection_style": "integral_arm",
            "tap_arm_width_mm": 0.35,
            "tap_arm_thickness_mm": 0.25,
            "tap_wall_clearance_mm": 0.25,
            "target_qe_in": 8.0,
            "target_qe_out": 8.0,
        },
    )
    assert r_tap.status_code == 200, r_tap.text
    assert r_tap.json()["data"]["clearance_warnings"] == []


def test_managed_project_workspace_structure_data_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Managed workspace stores structure/ and data/ strictly separated and supports full CRUD."""
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path))
    client = TestClient(app)

    bundle = {
        "schema_version": 5,
        "name": "Test Open-Channel Project",
        "structure": {
            "spec": {"name": "Test Open-Channel Project", "order": 4, "center_freq_mhz": 49640.0, "bandwidth_mhz": 5900.0, "topology": "inline"},
            "active_matrix": [[0.0] * 6 for _ in range(6)],
            "cavity_config": {"channelMode": "open_channel", "cavityWidthMm": 1.9},
        },
        "data": {
            "em_space_mapping": {"converged": True, "final_rl_db": 22.1},
            "cat_session": {"converged": True, "step_count": 2},
            "cme_result": {"rmse_db": 0.05},
        },
    }
    r_save = client.post(
        "/api/v1/projects/demo_50ghz/save",
        json={"bundle": bundle, "artifacts": {"bom.md": "# Test BOM\n"}},
    )
    assert r_save.status_code == 200, r_save.text
    mf = r_save.json()["data"]
    assert mf["project_id"] == "demo_50ghz"
    assert set(mf["structure_files"]) == {"bom.md", "cavity_config.json", "matrix.json", "spec.json"}
    assert set(mf["data_files"]) == {"bench_cat_cme.json", "em_sim.json", "reliability.json", "synthesis.json"}
    assert mf["summary"]["has_asm"] is True and mf["summary"]["has_cat"] is True and mf["summary"]["has_cme"] is True

    # Verify files on disk are cleanly separated
    assert (tmp_path / "demo_50ghz" / "structure" / "spec.json").is_file()
    assert (tmp_path / "demo_50ghz" / "data" / "bench_cat_cme.json").is_file()

    # List & load
    r_list = client.get("/api/v1/projects")
    assert r_list.status_code == 200
    assert len(r_list.json()["data"]) == 1

    r_load = client.get("/api/v1/projects/demo_50ghz")
    assert r_load.status_code == 200
    loaded = r_load.json()["data"]
    assert loaded["structure"]["cavity_config"]["channelMode"] == "open_channel"
    assert loaded["data"]["cat_session"]["converged"] is True
    assert loaded["data"]["em_space_mapping"]["final_rl_db"] == 22.1

    # Delete
    r_del = client.delete("/api/v1/projects/demo_50ghz")
    assert r_del.status_code == 200
    assert not (tmp_path / "demo_50ghz").exists()

    # Punctuation-only / invalid project IDs must fail with 422 instead of silently mapping to untitled_filter
    assert client.get("/api/v1/projects/___").status_code == 422
    assert client.delete("/api/v1/projects/___").status_code == 422


def test_cross_review_open_channel_regressions() -> None:
    """Regression suite covering Carbon & Astra cross-review findings for open-channel & HFSS Auto-ASM."""
    from fastapi.testclient import TestClient

    from app.core.opt import build_initial_physical_design, evaluate_fine_em_surrogate
    from app.main import app
    from app.services.hfss_auto_asm import (
        _reconstruct_design_dict,
        extract_coarse_vector,
        solve_scaled_lm_step,
    )

    cm9, _ = _synthesize_49p64ghz_n9(1450.0)
    # 1. Calibration forwards & returns user-selected end_wall_clearances_mm
    client = TestClient(app)
    r_cal = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": cm9.matrix.tolist(),
            "center_freq_mhz": 49640.0,
            "bandwidth_mhz": 5900.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 1.90,
            "cavity_height_mm": 1.80,
            "rod_diameter_mm": 0.52,
            "post_style": "stepped_sir",
            "post_cross_section": "square",
            "top_hat_diameter_mm": 0.86,
            "top_hat_thickness_mm": 0.40,
            "iris_thickness_mm": 0.0,
            "cross_coupling_style": "interdigital_inline",
            "channel_mode": "open_channel",
            "end_wall_clearances_mm": [1.05, 1.05],
        },
    )
    assert r_cal.status_code == 200, r_cal.text
    assert r_cal.json()["data"]["initial_dimensions"]["end_wall_clearances_mm"] == [1.05, 1.05]

    # 2. evaluate_fine_em_surrogate(..., nominal_design=None) honors open_channel & stepped_sir
    cal = run_em_calibration_wizard(
        cm9,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.52,
        iris_thickness_mm=0.0,
        cross_coupling_style="interdigital_inline",
        channel_mode="open_channel",
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=0.86,
        top_hat_thickness_mm=0.40,
    )
    sm = run_space_mapping(
        cm9,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        filter_kind="coaxial_cavity",
        target_rl_db=20.0,
        max_iterations=6,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.52,
        rod_lengths_mm=cal.initial_dimensions["resonator_lengths_mm"],
        post_spacings_mm=cal.initial_dimensions["post_spacings_mm"],
        channel_mode="open_channel",
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=0.86,
        top_hat_thickness_mm=0.40,
        tap_heights_mm=cal.initial_dimensions["port_dims_mm"],
    )
    nom_open = build_initial_physical_design(
        cm9,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.52,
        channel_mode="open_channel",
        post_cross_section="square",
        post_style="stepped_sir",
        top_hat_diameter_mm=0.86,
        top_hat_thickness_mm=0.40,
    )
    ev_none = evaluate_fine_em_surrogate(
        nom_open,
        cm9,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        nominal_design=None,
    )
    ev_explicit = evaluate_fine_em_surrogate(
        nom_open,
        cm9,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        nominal_design=nom_open,
    )
    assert ev_none.passband_rl_db == pytest.approx(ev_explicit.passband_rl_db, abs=1e-9)
    assert ev_none.effective_matrix.matrix[1, 2] == pytest.approx(1.035 * cm9.matrix[1, 2], rel=1e-3)

    # 3. Open-channel Auto-ASM variable plan & reconstruction (design_screwless + screw_tune)
    spacings = list(sm.final_design.coupling_dims_mm)
    plan_sl = build_asm_variable_plan(
        order=9,
        cavity_w=1.90,
        cavity_h=1.80,
        rod_d=0.52,
        hat_d=0.86,
        post_style="stepped_sir",
        rod_lengths=list(sm.final_design.resonator_lengths_mm),
        screw_depths=[0.0] * 9,
        iris_widths=[1.90] * 8,
        iris_screw_depths=[0.0] * 8,
        tap_heights=tuple(sm.final_design.port_dims_mm),
        cross_pairs=[],
        cross_style="interdigital_inline",
        cross_widths={},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=True,
        channel_mode="open_channel",
        post_spacings=spacings,
    )
    pitch_vars = [v for v in plan_sl if v.kind == "pitch"]
    assert [v.name for v in pitch_vars] == ["pitch_1_2", "pitch_2_3", "pitch_3_4", "pitch_4_5"]
    assert all(v.init_diag_sens < 0.0 for v in pitch_vars)
    xc_vec = extract_coarse_vector(cm9.matrix, plan_sl)
    assert xc_vec.shape == (len(plan_sl),)
    B_init = np.diag([v.init_diag_sens for v in plan_sl])
    step_vec = np.array([v.max_step for v in plan_sl], dtype=float)
    dx_lm = solve_scaled_lm_step(B_init, np.full(len(plan_sl), 0.02), step_vec)
    assert dx_lm.shape == (len(plan_sl),) and np.all(np.isfinite(dx_lm))
    # Positive residual (+0.02 M excess) with negative dM/ds -> positive pitch increase (wider spacing!)
    for idx_v, vs in enumerate(plan_sl):
        if vs.kind == "pitch":
            assert dx_lm[idx_v] > 0.0
    x_test = np.array([v.init_val + (0.05 if v.kind == "pitch" else 0.0) for v in plan_sl], dtype=float)
    rec = _reconstruct_design_dict(
        x_test,
        plan_sl,
        9,
        True,
        list(sm.final_design.resonator_lengths_mm),
        [0.0] * 9,
        [1.90] * 8,
        [0.0] * 8,
        tuple(sm.final_design.port_dims_mm),
        {},
        {},
        channel_mode="open_channel",
        base_post_spacings=spacings,
    )
    assert rec["channel_mode"] == "open_channel"
    assert rec["post_spacings_mm"][0] == pytest.approx(spacings[0] + 0.05, abs=1e-3)
    assert rec["post_spacings_mm"][7] == pytest.approx(spacings[0] + 0.05, abs=1e-3)

    plan_sc = build_asm_variable_plan(
        order=9,
        cavity_w=1.90,
        cavity_h=1.80,
        rod_d=0.52,
        hat_d=0.86,
        post_style="stepped_sir",
        rod_lengths=list(sm.final_design.resonator_lengths_mm),
        screw_depths=[0.2] * 9,
        iris_widths=[1.90] * 8,
        iris_screw_depths=[0.0] * 8,
        tap_heights=tuple(sm.final_design.port_dims_mm),
        cross_pairs=[],
        cross_style="interdigital_inline",
        cross_widths={},
        cross_pens={},
        mode="screw_tune",
        half_symmetry=True,
        channel_mode="open_channel",
        post_spacings=spacings,
    )
    assert not any(v.kind == "iris_screw" for v in plan_sc)

    # 4. Even-order folded open-channel with non-adjacent cross-coupling is explicitly rejected
    with pytest.raises(ValueError, match="open_channel"):
        CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=2.0,
            cavity_height_mm=1.8,
            rod_diameter_mm=0.52,
            rod_lengths_mm=(0.95,) * 4,
            iris_widths_mm=(2.0,) * 3,
            post_spacings_mm=(1.8, 2.0, 1.8),
            channel_mode="open_channel",
            iris_thickness_mm=0.0,
            cross_iris=((0, 3, 0.8),),
            cross_coupling_style="interdigital_inline",
        )

    # 5. Even-order symmetric inline open-channel defines central pitch_2_3 in half-symmetry HFSS script
    p4_open = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=2.0,
        cavity_height_mm=1.8,
        rod_diameter_mm=0.52,
        rod_lengths_mm=(0.95,) * 4,
        iris_widths_mm=(2.0,) * 3,
        post_spacings_mm=(1.85, 2.10, 1.85),
        end_wall_clearances_mm=(0.95, 0.95),
        channel_mode="open_channel",
        iris_thickness_mm=0.0,
        wall_thickness_mm=2.0,
        tuning_screw_diameter_mm=0.8,
        tuning_screw_depths_mm=(0.0,) * 4,
        tap_heights_mm=(0.28, 0.28),
        port_heights_mm=(0.90, 0.90),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="reversed_post",
    )
    ok4, _ = check_coax_half_symmetry(p4_open)
    assert ok4 is True
    spec4 = extract_native_coax_hfss_spec(p4_open, half_symmetry=True)
    mdl4 = build_coaxial_cavity_model(p4_open)
    scr4 = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        step_path="",
        project_path="p4.aedt",
        s2p_path="p4.s2p",
        status_path="p4.json",
        bbox_min_mm=mdl4.bounding_box_mm[0],
        bbox_max_mm=mdl4.bounding_box_mm[1],
        port_planes=extract_coaxial_port_planes(mdl4),
        native_coax_spec=spec4,
    )
    assert spec4["symmetry_mode"] == "longitudinal_h"
    assert "n_p_vars = (n_all // 2) if is_even_odd" in scr4
    assert "ChangeImpedanceMult(0.5)" in scr4
    assert "AssignSymmetry" in scr4
    assert "pin_x0_e = p_wall_out_x" in scr4
    assert "to_wall_gap=eff_g_wall" in scr4
