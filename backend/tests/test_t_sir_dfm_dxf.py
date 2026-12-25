"""Comprehensive verification suite for:
  1. 2.5D T-Shaped SIR resonator (`t_shaped_sir`) physics, 3D CAD, and crevice-free tap shoulder
  2. Native HFSS script generation & mock-editor execution across FULL, longitudinal_h, and even_odd
  3. Decoupled DFM rules engine (`bridge_em/dfm_rules.py`) & BOM integration
  4. Standalone 3-view AutoCAD DXF exporter (`bridge_em/dxf_export.py`)
  5. Regenerated 47.2-52.2 GHz N=9 Open-Channel Interdigital T-SIR project bundle
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.dimension import simulate_single_resonator_unit, solve_coaxial_rod_length_mm  # noqa: E402
from app.main import app  # noqa: E402
from bridge_em.bom_export import build_coaxial_machining_bom  # noqa: E402
from bridge_em.dfm_rules import evaluate_coax_dfm_rules  # noqa: E402
from bridge_em.dxf_export import decode_dxf_gb_text, export_dxf_string  # noqa: E402
from bridge_em.geometry_3d import (  # noqa: E402
    CoaxialCavity3DParams,
    build_coaxial_cavity_model,
    export_dxf_string as reexported_dxf_string,
    export_step_string,
)
from bridge_em.solvers import (  # noqa: E402
    build_universal_aedt_script,
    extract_coaxial_port_planes,
    extract_native_coax_hfss_spec,
)

client = TestClient(app)


def _aabb(part: Any) -> tuple[float, float, float, float, float, float]:
    bmin, bmax = part.bounds_mm
    return (bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2])


def _overlap_vol(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> float:
    ox = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    oy = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
    oz = max(0.0, min(a[5], b[5]) - max(a[4], b[4]))
    return ox * oy * oz


def _parse_dxf_header_extents(
    dxf_text: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    lines = [ln.strip() for ln in dxf_text.splitlines()]
    ext_min = (0.0, 0.0, 0.0)
    ext_max = (0.0, 0.0, 0.0)
    for i in range(len(lines) - 7):
        if lines[i] == "9" and lines[i + 1] == "$EXTMIN":
            ext_min = (float(lines[i + 3]), float(lines[i + 5]), float(lines[i + 7]))
        elif lines[i] == "9" and lines[i + 1] == "$EXTMAX":
            ext_max = (float(lines[i + 3]), float(lines[i + 5]), float(lines[i + 7]))
    return ext_min, ext_max


def test_t_shaped_sir_physics_and_rest_endpoints() -> None:
    """Verify 2D T-bar (`hat_d x rod_d`) TEM physics ordering, monotonicity, and REST solve-rod/unit-sim."""
    common = dict(
        outer_diameter_mm=1.90,
        inner_diameter_mm=0.52,
        cavity_height_mm=1.80,
        cross_section="square",
        cavity_corner_radius_mm=0.25,
        post_cross_section="square",
        top_hat_diameter_mm=0.80,
        top_hat_thickness_mm=0.40,
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depth_mm=0.0,
    )

    # 1. At fixed rod length, capacitive loading orders f_res(stepped_sir) < f_res(t_shaped_sir) < f_res(straight_rod)
    u_rod = simulate_single_resonator_unit("coaxial", rod_length_mm=1.12, post_style="straight_rod", **common)
    u_tsir = simulate_single_resonator_unit("coaxial", rod_length_mm=1.12, post_style="t_shaped_sir", **common)
    u_sir4 = simulate_single_resonator_unit("coaxial", rod_length_mm=1.12, post_style="stepped_sir", **common)
    assert u_sir4.f_res_mhz < u_tsir.f_res_mhz < u_rod.f_res_mhz
    assert u_tsir.spurious_ratio > u_rod.spurious_ratio
    assert "T-Shaped SIR" in u_tsir.mode_label

    # 2. Monotonic decrease of f_res with taller T-bar head thickness and wider X-span
    u_tsir_tall = simulate_single_resonator_unit(
        "coaxial",
        rod_length_mm=1.12,
        post_style="t_shaped_sir",
        **{**common, "top_hat_thickness_mm": 0.65},
    )
    u_tsir_wide = simulate_single_resonator_unit(
        "coaxial",
        rod_length_mm=1.12,
        post_style="t_shaped_sir",
        **{**common, "top_hat_diameter_mm": 0.96},
    )
    assert u_tsir_tall.f_res_mhz < u_tsir.f_res_mhz
    assert u_tsir_wide.f_res_mhz < u_tsir.f_res_mhz

    # 3. At fixed target f0 = 49.64 GHz, solved rod length satisfies L(stepped_sir) < L(t_shaped_sir) < L(straight_rod)
    solve_kw = {k: v for k, v in common.items() if k not in ("cross_section", "cavity_corner_radius_mm")}
    l_rod = solve_coaxial_rod_length_mm(49640.0, post_style="straight_rod", **solve_kw)
    l_tsir = solve_coaxial_rod_length_mm(49640.0, post_style="t_shaped_sir", **solve_kw)
    l_sir4 = solve_coaxial_rod_length_mm(49640.0, post_style="stepped_sir", **solve_kw)
    assert l_sir4 < l_tsir < l_rod

    # 4. REST /api/v1/dimension/solve-rod -> /api/v1/dimension/unit-sim round-trip for t_shaped_sir
    r_solve = client.post(
        "/api/v1/dimension/solve-rod",
        json={"target_f0_mhz": 49640.0, "post_style": "t_shaped_sir", **common},
    )
    assert r_solve.status_code == 200, r_solve.text
    solved_l = float(r_solve.json()["data"]["rod_length_mm"])

    r_unit = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "rod_length_mm": solved_l,
            "post_style": "t_shaped_sir",
            **common,
        },
    )
    assert r_unit.status_code == 200, r_unit.text
    assert r_unit.json()["data"]["f_res_mhz"] == pytest.approx(49640.0, abs=1.5)


def test_t_shaped_sir_3d_watertight_perpendicular_y_flare_and_crevice_free_shoulder() -> None:
    """Verify perpendicular-to-channel Y-flare (dx=rod_d, dy=hat_d), watertightness, and ZERO tap-arm crevice."""
    for order, post_xs, p_face in (
        (9, "square", "end_wall"),
        (4, "square", "end_wall"),
        (4, "circular", "end_wall"),
        (4, "square", "side_wall"),
    ):
        is_open = p_face == "end_wall"
        p = CoaxialCavity3DParams(
            order=order,
            cavity_width_mm=1.90,
            cavity_height_mm=1.80,
            cavity_corner_radius_mm=0.25,
            cross_section="square",
            post_cross_section=post_xs,  # type: ignore[arg-type]
            post_style="t_shaped_sir",
            rod_diameter_mm=0.52,
            top_hat_diameter_mm=0.80,
            top_hat_thickness_mm=0.40,
            rod_lengths_mm=(1.12,) * order,
            iris_widths_mm=(1.90,) * (order - 1) if is_open else (1.10,) * (order - 1),
            post_spacings_mm=(1.82,) * (order - 1) if is_open else None,
            end_wall_clearances_mm=(1.08, 1.08) if is_open else None,
            channel_mode="open_channel" if is_open else "iris_septum",
            iris_thickness_mm=0.0 if is_open else 0.40,
            wall_thickness_mm=2.00,
            tuning_screw_diameter_mm=0.80,
            tuning_screw_depths_mm=(0.15,) * order,
            tap_heights_mm=(0.35, 0.35),
            port_heights_mm=(0.90, 0.90),
            port_face=p_face,  # type: ignore[arg-type]
            tap_style="direct_tap",
            tap_connection_style="integral_arm",
            tap_arm_width_mm=0.42,
            tap_arm_thickness_mm=0.25,
            tap_wall_clearance_mm=0.45 if p_face == "side_wall" else 0.52,
            feedthrough_preset="conn_185_ptfe_030",
            feedthrough_pin_protrusion_mm=0.55 if p_face == "side_wall" else 0.60,
            cross_coupling_style="interdigital_inline",
        )
        mdl = build_coaxial_cavity_model(p)
        assert mdl.is_watertight, f"Model not watertight for order={order}, post_xs={post_xs}, face={p_face}"
        by_id = {pt.id: pt for pt in mdl.parts}

        # Verify EVERY resonator stem is 0.52 x 0.52 mm and T-bar head is 0.52 (X) x 0.80 (Y) mm
        # (perpendicular to channel X -> ZERO X-overhang!)
        for i in range(1, order + 1):
            stem_box = _aabb(by_id[f"resonator_{i}"])
            head_box = _aabb(by_id[f"resonator_{i}_sir_step"])
            assert (stem_box[1] - stem_box[0]) == pytest.approx(0.52, abs=1e-5)
            assert (stem_box[3] - stem_box[2]) == pytest.approx(0.52, abs=1e-5)
            assert (head_box[1] - head_box[0]) == pytest.approx(0.52, abs=1e-5)
            assert (head_box[3] - head_box[2]) == pytest.approx(0.80, abs=1e-5)
            assert _overlap_vol(stem_box, head_box) < 1e-9

        # Verify NO vertical Z-bracket riser (`_tap_arm_riser`) exists on either port -> ZERO dead-end crevice!
        assert "port1_tap_arm_riser" not in by_id
        assert "port2_tap_arm_riser" not in by_id

        # Verify zero volumetric AABB overlap between resonator, tap shoulder parts, and center pin
        for p_idx, r_idx in ((1, 1), (2, order)):
            pref = f"port{p_idx}"
            stem_b = _aabb(by_id[f"resonator_{r_idx}"])
            head_b = _aabb(by_id[f"resonator_{r_idx}_sir_step"])
            root_b = _aabb(by_id[f"{pref}_tap_arm_root"])
            pin_b = _aabb(by_id[f"{pref}_pin"])
            assert _overlap_vol(root_b, stem_b) < 1e-6
            assert _overlap_vol(root_b, head_b) < 1e-6
            assert _overlap_vol(root_b, pin_b) < 1e-6
            assert _overlap_vol(head_b, pin_b) < 1e-6
            if p_face == "end_wall":
                # Zero X-overhang -> single clean monolithic shoulder flush against X face of post!
                assert f"{pref}_tap_arm_pad" not in by_id
                gap_post_root_x = max(0.0, max(stem_b[0], root_b[0]) - min(stem_b[1], root_b[1]))
                assert gap_post_root_x == pytest.approx(0.0, abs=1e-6)
            else:
                # Y-overhang on side_wall -> under-head fill (`_tap_arm_root`) + flush shoulder (`_tap_arm_pad`)!
                assert f"{pref}_tap_arm_pad" in by_id
                pad_b = _aabb(by_id[f"{pref}_tap_arm_pad"])
                assert _overlap_vol(pad_b, root_b) < 1e-6
                assert _overlap_vol(pad_b, head_b) < 1e-6
                assert _overlap_vol(pad_b, pin_b) < 1e-6
                gap_head_pad_y = max(0.0, max(head_b[2], pad_b[2]) - min(head_b[3], pad_b[3]))
                assert gap_head_pad_y == pytest.approx(0.0, abs=1e-6)

        # Verify smooth flat ZX side cover plate (`housing_lid_side_zx`, category='lid') on -Y (end_wall)
        # or +Y (side_wall), while top wall (+Z) is part of the fixed monolithic housing frame!
        lid_parts = [pt for pt in mdl.parts if pt.category == "lid"]
        assert len(lid_parts) == 1 and lid_parts[0].id == "housing_lid_side_zx"
        assert lid_parts[0].cutaway_hide is True
        assert len(lid_parts[0].primitives) == 1  # Pure smooth flat cover plate (zero screw/port holes!)
        lid_box = _aabb(lid_parts[0])
        if p_face == "side_wall":
            assert lid_box[2] == pytest.approx(0.95, abs=1e-5)
            assert lid_box[3] == pytest.approx(2.95, abs=1e-5)
            assert mdl.metadata["dfm_summary"]["split_side"] == "+y"
        else:
            assert lid_box[2] == pytest.approx(-2.95, abs=1e-5)
            assert lid_box[3] == pytest.approx(-0.95, abs=1e-5)
            assert mdl.metadata["dfm_summary"]["split_side"] == "-y"
        top_wall_parts = [pt for pt in mdl.parts if pt.id.startswith("housing_top_wall")]
        assert top_wall_parts and all(pt.category == "housing" and not pt.cutaway_hide for pt in top_wall_parts)
        for hpt in mdl.parts:
            if hpt.category == "housing":
                assert _overlap_vol(lid_box, _aabb(hpt)) < 1e-6

        step_str = export_step_string(mdl)
        assert "ISO-10303-21;" in step_str


def test_folded_y_clearance_inductive_loop_and_mmwave_crevice_audit() -> None:
    """Audit Part 2: folded cross-probe vs Y-flared T-SIR, inductive_loop X vs Y clearance, & mmWave crevices."""
    # 1. Folded CQ filter with wide Y-flared t_shaped_sir + excessive requested cross_probe_pens_mm:
    #    3D model & HFSS spec must clamp probe penetration safely clear of Y-flared T-heads, while DFM flags it!
    p_folded_tsir = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=16.0,
        cavity_height_mm=18.0,
        rod_diameter_mm=4.5,
        top_hat_diameter_mm=12.4,  # r_y = 6.2 mm -> 0.5*cw - r_y = 1.8 mm
        top_hat_thickness_mm=5.5,
        post_style="t_shaped_sir",
        post_cross_section="square",
        rod_lengths_mm=(14.0,) * 4,
        iris_widths_mm=(8.5, 7.8, 8.5),
        iris_thickness_mm=2.0,
        wall_thickness_mm=3.0,
        tuning_screw_diameter_mm=2.0,
        tuning_screw_depths_mm=(1.0,) * 4,
        tap_heights_mm=(4.0, 4.0),
        port_heights_mm=(8.5, 8.5),
        cross_iris=((0, 3, 5.0),),
        cross_coupling_style="capacitive_probe",
        cross_probe_pens_mm=((0, 3, 4.5),),  # Would collide with Y-flared T-head if unclamped!
    )
    mdl_f = build_coaxial_cavity_model(p_folded_tsir)
    assert mdl_f.is_watertight
    by_id_f = {pt.id: pt for pt in mdl_f.parts}
    probe_b = _aabb(by_id_f["cross_probe_1_4_col_1"])
    head1_b = _aabb(by_id_f["resonator_1_sir_step"])
    head4_b = _aabb(by_id_f["resonator_4_sir_step"])
    assert _overlap_vol(probe_b, head1_b) == 0.0
    assert _overlap_vol(probe_b, head4_b) == 0.0
    # Clear Y gap between probe tips and both facing Y-flared T-SIR heads >= 0.40 mm
    assert (head1_b[2] - probe_b[3]) >= 0.40
    assert (probe_b[2] - head4_b[3]) >= 0.40

    spec_f = extract_native_coax_hfss_spec(p_folded_tsir, half_symmetry=False)
    assert len(spec_f["cross_probes"]) == 1
    assert float(spec_f["cross_probes"][0]["pen"]) <= 16.0 * 0.5 - 12.4 * 0.5 - 0.6 + 1e-4

    dfm_f = evaluate_coax_dfm_rules(p_folded_tsir)
    assert any(r["category"] == "cross_probe_post_gap" and r["severity"] == "prohibited" for r in dfm_f["rules"])

    # 1b. Ultra-tight T-SIR head where avail_clr (0.255 mm) < nominal min_pen (0.30 mm):
    #     Both explicit and default cross_probe_pens_mm must NEVER collide with T-SIR heads in CAD or HFSS!
    for req_pens in (((0, 3, 2.0),), ()):
        p_ultra_tight = CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=16.0,
            cavity_height_mm=18.0,
            rod_diameter_mm=4.5,
            top_hat_diameter_mm=15.49,  # avail_clr = 0.5*(16.0 - 15.49) = 0.255 mm < 0.30 mm
            top_hat_thickness_mm=5.5,
            post_style="t_shaped_sir",
            post_cross_section="square",
            rod_lengths_mm=(14.0,) * 4,
            iris_widths_mm=(8.5, 7.8, 8.5),
            iris_thickness_mm=2.0,
            wall_thickness_mm=3.0,
            tuning_screw_diameter_mm=2.0,
            tuning_screw_depths_mm=(1.0,) * 4,
            tap_heights_mm=(4.0, 4.0),
            port_heights_mm=(8.5, 8.5),
            cross_iris=((0, 3, 5.0),),
            cross_coupling_style="capacitive_probe",
            cross_probe_pens_mm=req_pens,
        )
        mdl_ut = build_coaxial_cavity_model(p_ultra_tight)
        assert mdl_ut.is_watertight
        by_ut = {pt.id: pt for pt in mdl_ut.parts}
        pr_ut = _aabb(by_ut["cross_probe_1_4_col_1"])
        h1_ut = _aabb(by_ut["resonator_1_sir_step"])
        h4_ut = _aabb(by_ut["resonator_4_sir_step"])
        assert _overlap_vol(pr_ut, h1_ut) == 0.0
        assert _overlap_vol(pr_ut, h4_ut) == 0.0
        assert (h1_ut[2] - pr_ut[3]) > 0.10
        assert (pr_ut[2] - h4_ut[3]) > 0.10

        spec_ut = extract_native_coax_hfss_spec(p_ultra_tight, half_symmetry=False)
        assert len(spec_ut["cross_probes"]) == 1
        hfss_pen_ut = float(spec_ut["cross_probes"][0]["pen"])
        assert 0.0 < hfss_pen_ut < 0.255
        # Exact CAD vs HFSS single-source-of-truth parity
        cad_pen_ut = 0.5 * (pr_ut[3] - pr_ut[2] - p_ultra_tight.iris_thickness_mm)
        assert cad_pen_ut == pytest.approx(hfss_pen_ut, abs=1e-3)

        dfm_ut = evaluate_coax_dfm_rules(p_ultra_tight)
        assert any(
            r["category"] == "cross_probe_post_gap" and r["severity"] == "prohibited"
            for r in dfm_ut["rules"]
        )

    # 2. Tight mmWave straight_rod & hollow_post must ALSO eliminate <0.40 mm vertical Z-riser crevices!
    for p_style in ("straight_rod", "hollow_post"):
        p_mmw = CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=1.90,
            cavity_height_mm=1.80,
            rod_diameter_mm=0.52,
            hollow_bore_diameter_mm=0.28 if p_style == "hollow_post" else None,
            hollow_bore_depth_mm=0.45 if p_style == "hollow_post" else None,
            post_style=p_style,  # type: ignore[arg-type]
            post_cross_section="circular",
            rod_lengths_mm=(1.12,) * 4,
            iris_widths_mm=(1.10,) * 3,
            iris_thickness_mm=0.40,
            wall_thickness_mm=2.0,
            tuning_screw_diameter_mm=0.80,
            tuning_screw_depths_mm=(0.0,) * 4,
            tap_heights_mm=(0.35, 0.35),
            port_heights_mm=(0.90, 0.90),
            port_face="end_wall",
            tap_style="direct_tap",
            tap_connection_style="integral_arm",
            tap_arm_width_mm=0.40,
            tap_arm_thickness_mm=0.25,
            tap_wall_clearance_mm=0.50,
            feedthrough_preset="conn_185_ptfe_030",
        )
        mdl_mmw = build_coaxial_cavity_model(p_mmw)
        assert mdl_mmw.is_watertight
        ids_mmw = {pt.id: pt for pt in mdl_mmw.parts}
        assert "port1_tap_arm_riser" not in ids_mmw
        assert "port2_tap_arm_riser" not in ids_mmw
        assert _overlap_vol(_aabb(ids_mmw["port1_tap_arm_root"]), _aabb(ids_mmw["port1_pin"])) < 1e-6

    # 3. Inductive loop clearance on end_wall (X: r_rod) vs side_wall (Y: 0.5*hat_d) with inverted T-SIR posts
    for loop_face in ("end_wall", "side_wall"):
        p_loop = CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=18.0,
            cavity_height_mm=18.0,
            rod_diameter_mm=5.0,
            top_hat_diameter_mm=9.0,
            top_hat_thickness_mm=5.0,
            post_style="t_shaped_sir",
            post_cross_section="square",
            rod_lengths_mm=(13.5,) * 4,
            iris_widths_mm=(8.5,) * 3,
            iris_thickness_mm=2.0,
            wall_thickness_mm=3.0,
            tuning_screw_diameter_mm=2.0,
            tuning_screw_depths_mm=(0.5,) * 4,
            tap_heights_mm=(4.0, 4.0),
            port_heights_mm=(9.0, 9.0),
            port_face=loop_face,  # type: ignore[arg-type]
            tap_style="inductive_loop",
            loop_area_mm2=14.0,
            tap_wall_clearance_mm=1.2,
            cross_coupling_style="interdigital_inline",  # Resonator 4 is inverted!
        )
        mdl_lp = build_coaxial_cavity_model(p_loop)
        assert mdl_lp.is_watertight
        by_lp = {pt.id: pt for pt in mdl_lp.parts}
        head4_lp = _aabb(by_lp["resonator_4_sir_step"])
        post2_lp = _aabb(by_lp["port2_loop_bracket_post"])
        assert _overlap_vol(head4_lp, post2_lp) == 0.0
        spec_lp = extract_native_coax_hfss_spec(p_loop, half_symmetry=False)
        if loop_face == "end_wall":
            assert spec_lp["ports"][1]["has_head_overhang"] is False
            assert spec_lp["ports"][1]["clear_r"] == pytest.approx(2.5, abs=1e-4)
        else:
            assert spec_lp["ports"][1]["has_head_overhang"] is True
            assert spec_lp["ports"][1]["clear_r"] == pytest.approx(4.5, abs=1e-4)

    # 4. DFM catches too-wide Y-flared t_shaped_sir (`0.5*(cav_w - hat_d) < 0.40 mm`) & port wall ligament violation
    p_wide_tsir = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.52,
        top_hat_diameter_mm=1.24,  # 0.5*(1.90 - 1.24) = 0.33 mm < 0.40 mm!
        top_hat_thickness_mm=0.40,
        post_style="t_shaped_sir",
        post_cross_section="square",
        rod_lengths_mm=(1.12,) * 4,
        iris_widths_mm=(1.90,) * 3,
        post_spacings_mm=(1.80,) * 3,
        end_wall_clearances_mm=(1.08, 1.08),
        channel_mode="open_channel",
        iris_thickness_mm=0.0,
        wall_thickness_mm=2.0,
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depths_mm=(0.0,) * 4,
        tap_heights_mm=(0.35, 0.35),
        port_heights_mm=(0.45, 0.45),  # 0.45 - 0.675 < 0.12 -> port_wall_ligament prohibited!
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_wall_clearance_mm=0.52,
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="interdigital_inline",
    )
    rep_wide = evaluate_coax_dfm_rules(p_wide_tsir)
    assert rep_wide["status"] == "prohibited"
    cats_prohib = {r["category"] for r in rep_wide["rules"] if r["severity"] == "prohibited"}
    assert "wire_edm_side_wall_gap" in cats_prohib
    assert "port_wall_ligament" in cats_prohib


def test_t_shaped_sir_hfss_native_script_all_symmetry_modes() -> None:
    """Execute `build_native_coax` against a mock HFSS editor across FULL, longitudinal_h, and even_odd."""

    class _MockBoundary:
        def __init__(self) -> None:
            self.wave_ports: list[Any] = []
            self.symmetries: list[Any] = []

        def AssignWavePort(self, args: list[Any]) -> None:
            self.wave_ports.append(args)

        def AssignSymmetry(self, args: list[Any]) -> None:
            self.symmetries.append(args)

        def AssignPerfectH(self, args: list[Any]) -> None:
            self.symmetries.append(args)

        def AssignPerfectE(self, args: list[Any]) -> None:
            self.symmetries.append(args)

    class _MockDefMgr:
        def DoesMaterialExist(self, _name: str) -> bool:
            return False

        def AddMaterial(self, _args: list[Any]) -> None:
            pass

    class _MockProject:
        def GetDefinitionManager(self) -> _MockDefMgr:
            return _MockDefMgr()

    class _MockDesign:
        def __init__(self) -> None:
            self.boundary = _MockBoundary()
            self.vars: dict[str, str] = {}

        def ChangeProperty(self, args: list[Any]) -> None:
            pass

        def SetVariableValue(self, k: str, v: str) -> None:
            self.vars[k] = v

        def GetModule(self, _name: str) -> _MockBoundary:
            return self.boundary

        def GetParent(self) -> _MockProject:
            return _MockProject()

    class _MockEditor:
        def __init__(self) -> None:
            self.boxes: dict[str, tuple[Any, ...]] = {}
            self.cyls: dict[str, tuple[Any, ...]] = {}
            self.splits: list[tuple[str, str, str]] = []
            self.unites: list[list[str]] = []

        def CreateBox(self, box_params: list[Any], attrs: list[Any]) -> None:
            name = str(attrs[attrs.index("Name:=") + 1])
            xp = box_params[box_params.index("XPosition:=") + 1]
            yp = box_params[box_params.index("YPosition:=") + 1]
            zp = box_params[box_params.index("ZPosition:=") + 1]
            xs = box_params[box_params.index("XSize:=") + 1]
            ys = box_params[box_params.index("YSize:=") + 1]
            zs = box_params[box_params.index("ZSize:=") + 1]
            self.boxes[name] = (xp, yp, zp, xs, ys, zs)

        def CreateCylinder(self, cyl_params: list[Any], attrs: list[Any]) -> None:
            name = str(attrs[attrs.index("Name:=") + 1])
            self.cyls[name] = tuple(cyl_params)

        def CreateCircle(self, _params: list[Any], _attrs: list[Any]) -> None:
            pass

        def Unite(self, sel: list[Any], _params: list[Any]) -> None:
            self.unites.append(str(sel[sel.index("Selections:=") + 1]).split(","))

        def Subtract(self, _sel: list[Any], _params: list[Any]) -> None:
            pass

        def Split(self, sel: list[Any], sp: list[Any]) -> None:
            nm = str(sel[sel.index("Selections:=") + 1])
            pl = str(sp[sp.index("SplitPlane:=") + 1])
            ws = str(sp[sp.index("WhichSide:=") + 1])
            self.splits.append((nm, pl, ws))

        def GetFaceIDs(self, _obj: str) -> list[int]:
            return [101]

        def GetFaceCenter(self, _fid: int) -> list[str]:
            return ["0mm", "0mm", "0.9mm"]

        def FitAll(self) -> None:
            pass

    cases = [
        # 1. Full 3D model (half_symmetry=False)
        ("full", False, "end_wall", "open_channel", 5),
        # 2. Longitudinal Y=0 Perfect-H half-symmetry (half_symmetry=True on inline end_wall)
        ("longitudinal_h", True, "end_wall", "open_channel", 5),
        # 3. Transverse X=0 Even/Odd symmetry (half_symmetry=True on inline side_wall, odd N=5 splits Resonator_3!)
        ("even_odd", True, "side_wall", "iris_septum", 5),
    ]

    for expected_mode, half_sym, p_face, ch_mode, n_ord in cases:
        params = CoaxialCavity3DParams(
            order=n_ord,
            cavity_width_mm=1.90 if ch_mode == "open_channel" else 16.0,
            cavity_height_mm=1.80 if ch_mode == "open_channel" else 18.0,
            cavity_corner_radius_mm=0.25 if ch_mode == "open_channel" else 1.5,
            cross_section="square",
            post_cross_section="square",
            post_style="t_shaped_sir",
            rod_diameter_mm=0.52 if ch_mode == "open_channel" else 4.5,
            top_hat_diameter_mm=0.80 if ch_mode == "open_channel" else 7.2,
            top_hat_thickness_mm=0.40 if ch_mode == "open_channel" else 4.0,
            rod_lengths_mm=(1.12,) * n_ord if ch_mode == "open_channel" else (13.5,) * n_ord,
            iris_widths_mm=(1.90,) * (n_ord - 1) if ch_mode == "open_channel" else (8.5,) * (n_ord - 1),
            post_spacings_mm=(1.82,) * (n_ord - 1) if ch_mode == "open_channel" else None,
            end_wall_clearances_mm=(1.08, 1.08) if ch_mode == "open_channel" else None,
            channel_mode=ch_mode,  # type: ignore[arg-type]
            iris_thickness_mm=0.0 if ch_mode == "open_channel" else 2.0,
            wall_thickness_mm=2.0,
            tuning_screw_diameter_mm=0.8 if ch_mode == "open_channel" else 2.0,
            tuning_screw_depths_mm=(0.0,) * n_ord,
            tap_heights_mm=(0.35, 0.35) if ch_mode == "open_channel" else (3.8, 3.8),
            port_heights_mm=(0.90, 0.90) if ch_mode == "open_channel" else (9.0, 9.0),
            port_face=p_face,  # type: ignore[arg-type]
            tap_style="direct_tap",
            tap_connection_style="integral_arm",
            tap_arm_width_mm=0.42 if ch_mode == "open_channel" else 2.0,
            tap_arm_thickness_mm=0.25 if ch_mode == "open_channel" else 1.6,
            tap_wall_clearance_mm=0.52 if ch_mode == "open_channel" else 1.2,
            feedthrough_preset="conn_185_ptfe_030" if ch_mode == "open_channel" else "bead_038",
            feedthrough_pin_protrusion_mm=0.60 if ch_mode == "open_channel" else 1.8,
            cross_coupling_style="interdigital_inline" if ch_mode == "open_channel" else "capacitive_probe",
        )
        mdl = build_coaxial_cavity_model(params)
        spec = extract_native_coax_hfss_spec(params, half_symmetry=half_sym)
        if expected_mode == "full":
            assert spec["half_symmetry"] is False
        elif expected_mode == "longitudinal_h":
            assert spec["symmetry_mode"] == "longitudinal_h"
            assert spec["symmetry_plane"] == "ZX" and spec["keep_side"] == "PositiveOnly"
        else:
            assert spec["symmetry_mode"] == "even_odd"
            assert spec["symmetry_plane"] == "YZ" and spec["keep_side"] == "NegativeOnly"

        script_src = build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=n_ord,
            center_freq_mhz=49640.0 if ch_mode == "open_channel" else 2400.0,
            bandwidth_mhz=5900.0 if ch_mode == "open_channel" else 100.0,
            step_path="m.step",
            project_path="m.aedt",
            s2p_path="m.s2p",
            status_path="m.json",
            bbox_min_mm=mdl.bounding_box_mm[0],
            bbox_max_mm=mdl.bounding_box_mm[1],
            port_planes=extract_coaxial_port_planes(mdl),
            native_coax_spec=spec,
        )
        idx_def = script_src.index("def define_local_vars(")
        idx_end = script_src.index("def build_from_step(")
        helper_src = (
            "import math\n"
            "CFG = {'metal': 'silver', 'resonator_metal': 'silver', 'solution': 'DrivenModal'}\n"
            "def mm(v):\n"
            "    return ('%.4fmm' % v) if isinstance(v, (int, float)) else str(v)\n"
            "def write_status(st, msg):\n"
            "    pass\n"
            + script_src[idx_def:idx_end]
        )
        ns: dict[str, Any] = {}
        exec(compile(helper_src, f"<hfss_tsir_{expected_mode}>", "exec"), ns)
        ed = _MockEditor()
        des = _MockDesign()
        run_sym = (
            "longitudinal_h"
            if expected_mode == "longitudinal_h"
            else ("even_h" if expected_mode == "even_odd" else None)
        )
        ports = ns["build_native_coax"](ed, des, spec, run_sym, _MockProject())

        # Every created Resonator_k_Head box must flare PERPENDICULAR to channel along Y (XSize='rod_d', YSize='hat_d')!
        head_boxes = {k: v for k, v in ed.boxes.items() if k.endswith("_Head")}
        assert len(head_boxes) == (3 if expected_mode == "even_odd" else n_ord)
        for hname, hbox in head_boxes.items():
            assert hbox[3] == "rod_d", f"{hname} XSize expected 'rod_d', got {hbox[3]}"
            assert hbox[4] == "hat_d", f"{hname} YSize expected 'hat_d', got {hbox[4]}"

        if expected_mode in ("full", "longitudinal_h"):
            assert ports == ["Port1", "Port2"]
            # End-wall T-SIR has zero X-overhang -> clean single-piece monolithic shoulder (no riser, no under-head fill!)
            assert "Port1_TapArmRiser" not in ed.boxes
            assert "Port2_TapArmRiser" not in ed.boxes
            assert "Port1_TapArmRoot" in ed.boxes
            assert "Port1_TapArmFill" not in ed.boxes
        if expected_mode == "longitudinal_h":
            assert any(s == ("Resonator_1", "ZX", "PositiveOnly") for s in ed.splits)
        if expected_mode == "even_odd":
            assert ports == ["Port1"]
            assert "Port1_TapArmRiser" not in ed.boxes
            assert "Port1_TapArmFill" in ed.boxes
            assert any(s == ("Resonator_3", "YZ", "NegativeOnly") for s in ed.splits)


def test_dfm_rules_prohibited_restricted_and_zx_split_craft_plan() -> None:
    """Verify DFM-EDM-01 (<0.40 mm prohibited), DFM-CNC-02, DFM-CNC-03, DFM-SCREW-04, and ZX craft plan."""
    # 1. Tight < 0.40 mm inter-post & tap-wall gaps + 4-sided stepped_sir -> prohibited + restricted
    bad_params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        cavity_corner_radius_mm=0.12,  # < 0.20 mm -> DFM-CNC-03 restricted
        cross_section="square",
        post_cross_section="square",
        post_style="stepped_sir",      # 4-sided overhang -> DFM-CNC-02 restricted
        rod_diameter_mm=0.52,
        top_hat_diameter_mm=0.92,
        top_hat_thickness_mm=0.40,
        rod_lengths_mm=(1.10,) * 4,
        iris_widths_mm=(1.90,) * 3,
        post_spacings_mm=(1.22, 1.30, 1.22),  # 1.22 - 0.92 = 0.30 mm < 0.40 mm -> prohibited!
        end_wall_clearances_mm=(0.78, 0.78),  # 0.78 - 0.46 = 0.32 mm < 0.40 mm -> prohibited!
        channel_mode="open_channel",
        iris_thickness_mm=0.0,
        wall_thickness_mm=0.65,               # < 0.80 mm -> DFM-SCREW-04 prohibited!
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depths_mm=(0.59,) * 4,   # 1.80 - 1.10 - 0.59 = 0.11 mm < 0.12 mm -> DFM-SCREW-04 restricted
        tap_heights_mm=(0.35, 0.35),
        port_heights_mm=(0.90, 0.90),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_wall_clearance_mm=0.22,           # < 0.40 mm -> DFM-EDM-01 prohibited!
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="interdigital_inline",
    )
    bad_rep = evaluate_coax_dfm_rules(bad_params)
    assert bad_rep["status"] == "prohibited"
    assert bad_rep["prohibited_count"] >= 3
    assert bad_rep["min_edm_gap_mm"] < 0.40
    rule_ids_by_sev = {(r["rule_id"], r["severity"]) for r in bad_rep["rules"]}
    assert ("DFM-EDM-01", "prohibited") in rule_ids_by_sev
    assert ("DFM-CNC-02", "restricted") in rule_ids_by_sev
    assert ("DFM-CNC-03", "restricted") in rule_ids_by_sev
    assert ("DFM-SCREW-04", "prohibited") in rule_ids_by_sev

    # 2. Valid N=9 T-Shaped SIR open-channel design -> 0 prohibited, 0 restricted, ZX split plan
    good_params = CoaxialCavity3DParams(
        order=9,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        cavity_corner_radius_mm=0.25,
        cross_section="square",
        post_cross_section="square",
        post_style="t_shaped_sir",
        rod_diameter_mm=0.52,
        top_hat_diameter_mm=0.80,
        top_hat_thickness_mm=0.40,
        rod_lengths_mm=(1.12,) * 9,
        iris_widths_mm=(1.90,) * 8,
        post_spacings_mm=(1.76, 1.98, 2.06, 2.09, 2.09, 2.06, 1.98, 1.76),
        end_wall_clearances_mm=(1.08, 1.08),
        channel_mode="open_channel",
        iris_thickness_mm=0.0,
        wall_thickness_mm=2.00,
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depths_mm=(0.0,) * 9,
        tap_heights_mm=(0.35, 0.35),
        port_heights_mm=(0.90, 0.90),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_arm_width_mm=0.42,
        tap_arm_thickness_mm=0.25,
        tap_wall_clearance_mm=0.52,
        feedthrough_preset="conn_185_ptfe_030",
        feedthrough_pin_protrusion_mm=0.60,
        cross_coupling_style="interdigital_inline",
    )
    good_rep = evaluate_coax_dfm_rules(good_params)
    assert good_rep["status"] == "pass"
    assert good_rep["prohibited_count"] == 0
    assert good_rep["restricted_count"] == 0
    assert good_rep["min_edm_gap_mm"] >= 0.50
    assert good_rep["craft_plan"]["split_plane"] == "ZX"
    assert "ZX 面切分" in good_rep["craft_plan"]["summary_zh"]

    bom = build_coaxial_machining_bom(good_params)
    assert bom["dfm_all_ok"] is True
    assert bom["dfm_report"]["prohibited_count"] == 0
    assert bom["dfm_report"]["restricted_count"] == 0
    assert "## DFM 禁限用工艺审查与 ZX 面切分加工规范" in bom["markdown"]

    # Restricted-only design (4-sided stepped_sir lateral undercut, 0 prohibited) must set dfm_all_ok=False
    restricted_params = CoaxialCavity3DParams(
        **{**good_params.__dict__, "post_style": "stepped_sir"}
    )
    bom_restricted = build_coaxial_machining_bom(restricted_params)
    assert bom_restricted["dfm_report"]["prohibited_count"] == 0
    assert bom_restricted["dfm_report"]["restricted_count"] >= 1
    assert bom_restricted["dfm_all_ok"] is False

    mdl = build_coaxial_cavity_model(good_params)
    assert mdl.metadata["dfm_summary"]["status"] == "pass"
    assert mdl.metadata["dfm_summary"]["split_plane"] == "ZX"


def test_three_view_dxf_exporter_and_regenerated_n9_bundle() -> None:
    """Verify full 3-view DXF layout, layers, extents, and regenerated N=9 project deliverables."""
    params = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        cavity_corner_radius_mm=0.25,
        cross_section="square",
        post_cross_section="square",
        post_style="t_shaped_sir",
        rod_diameter_mm=0.52,
        top_hat_diameter_mm=0.80,
        top_hat_thickness_mm=0.40,
        rod_lengths_mm=(1.10, 1.13, 1.14, 1.13, 1.10),
        iris_widths_mm=(1.90,) * 4,
        post_spacings_mm=(1.78, 1.98, 1.98, 1.78),
        end_wall_clearances_mm=(1.08, 1.08),
        channel_mode="open_channel",
        iris_thickness_mm=0.0,
        wall_thickness_mm=2.00,
        tuning_screw_diameter_mm=0.80,
        tuning_screw_depths_mm=(0.15,) * 5,
        tap_heights_mm=(0.35, 0.35),
        port_heights_mm=(0.90, 0.90),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_arm_width_mm=0.42,
        tap_arm_thickness_mm=0.25,
        tap_wall_clearance_mm=0.52,
        feedthrough_preset="conn_185_ptfe_030",
        feedthrough_pin_protrusion_mm=0.60,
        cross_coupling_style="interdigital_inline",
    )
    mdl = build_coaxial_cavity_model(params)
    bmin, bmax = mdl.bounding_box_mm

    dxf_top_only = export_dxf_string(mdl, three_view=False)
    dxf_3view = reexported_dxf_string(mdl)
    dxf_3view_dec = decode_dxf_gb_text(dxf_3view)
    assert "AC1009" in dxf_3view
    assert "ANSI_936" in dxf_3view
    assert "GB_FANGSONG" in dxf_3view
    assert "gbenor.shx" in dxf_3view and "gbcbig.shx" in dxf_3view
    assert "C-C 剖视图 (俯视 · 底面直立谐振杆及底壁螺孔)" in dxf_3view_dec
    assert "D-D 剖视图 (顶壁视图 · 顶面倒置谐振杆及顶壁螺孔)" in dxf_3view_dec
    assert "A-A 全剖视图 (主视 · 机加工件)" in dxf_3view_dec
    assert "B-B 剖视图 (左视 · 示ZX分体侧盖板)" in dxf_3view_dec
    assert "谐振杆及孔位加工坐标明细表" in dxf_3view_dec
    assert "ZX面平板侧盖板" in dxf_3view_dec and "线切割最小净隙 >= 0.40 mm" in dxf_3view_dec
    assert "装配参考示意图" in dxf_3view_dec
    for req_layer in (
        "OUTLINE",
        "CAVITY_WALLS",
        "RESONATORS",
        "PORTS",
        "TUNING_SCREWS",
        "THREAD_MINOR",
        "HATCH_SECTION",
        "HIDDEN",
        "SPLIT_LINE",
        "DIMENSIONS",
        "ANNOTATIONS",
        "ASSEMBLY_REF",
    ):
        assert f"\n{req_layer}\n" in dxf_3view
    # Verify GB/T 4459.1 internal thread drafting, section hatching, and mechanical arrows
    assert "\nARC\n" in dxf_3view
    assert "\nSOLID\n" in dxf_3view
    assert "GB/T 4459.1" in dxf_3view_dec and "M0.8-6H" in dxf_3view_dec
    # Verify main machining views exclude hex locknuts/purchased screws (via both direct & re-exported wrapper)
    dxf_machining_only = reexported_dxf_string(mdl, three_view=True, include_assembly_ref=False)
    assert "装配参考示意图" not in decode_dxf_gb_text(dxf_machining_only)
    assert "\nHATCH_SECTION\n" in dxf_machining_only
    assert "\nDIMENSIONS\n" in dxf_machining_only

    # Verify Folded/CQ filter routes to XY top-lid split (never ZX side-cover) in DFM, BOM, and 3-view DXF
    p_cq = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.0,) * 4,
        iris_widths_mm=(10.0, 9.0, 10.0),
        iris_thickness_mm=2.0,
        wall_thickness_mm=4.0,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depths_mm=(1.2,) * 4,
        tap_heights_mm=(4.5, 4.5),
        port_heights_mm=(8.0, 8.0),
        cross_iris=((0, 3, 5.0),),
        cross_coupling_style="capacitive_probe",
        post_style="straight_rod",
    )
    cq_dfm = evaluate_coax_dfm_rules(p_cq)
    assert cq_dfm["craft_plan"]["split_plane"] == "XY"
    cq_bom = build_coaxial_machining_bom(p_cq)
    assert "## DFM 禁限用工艺审查与 XY 面顶盖板加工规范" in cq_bom["markdown"]
    mdl_cq = build_coaxial_cavity_model(p_cq)
    assert mdl_cq.metadata["dfm_summary"]["split_plane"] == "XY"
    dxf_cq = export_dxf_string(mdl_cq)
    dxf_cq_dec = decode_dxf_gb_text(dxf_cq)
    assert "俯视图 (XY · 机加工件)" in dxf_cq_dec
    assert "B-B 剖视图 (左视 · 示XY分体顶盖板)" in dxf_cq_dec
    assert "XY面分体顶盖板" in dxf_cq_dec
    assert "GB/T 4459.1" in dxf_cq_dec and "4x M3-6H" in dxf_cq_dec
    assert "\nARC\n" in dxf_cq

    ext_min_1, ext_max_1 = _parse_dxf_header_extents(dxf_top_only)
    ext_min_3, ext_max_3 = _parse_dxf_header_extents(dxf_3view)
    assert ext_max_1[0] == pytest.approx(bmax[0], abs=1e-4)
    assert ext_max_1[1] == pytest.approx(bmax[1], abs=1e-4)
    # 3-view extents expand rightward (Left View) and upward (Front + Left Views) and downward (Annotations)
    assert ext_max_3[0] > bmax[0] + 4.0
    assert ext_max_3[1] > bmax[1] + 5.0
    assert ext_min_3[1] < bmin[1]

    # Verify regenerated 47.2-52.2 GHz N=9 project bundle & exports on disk when present locally
    # (exports/ and projects/ are gitignored runtime artifacts and absent in fresh CI checkouts)
    exp_dxf = REPO_ROOT / "exports" / "filter_47p2_52p2ghz_n9_interdigital_sir.dxf"
    proj_dxf = REPO_ROOT / "projects" / "mmwave_49p64ghz_n9_interdigital_sir" / "structure" / "drawing_2d.dxf"
    exp_json = REPO_ROOT / "exports" / "filter_47p2_52p2ghz_n9_interdigital_sir.rfproj.json"
    exp_hfss = REPO_ROOT / "exports" / "hfss_47p2_52p2ghz_n9_interdigital_sir.py"
    exp_bom = REPO_ROOT / "exports" / "bom_47p2_52p2ghz_n9_interdigital_sir.md"

    if all(p.is_file() for p in (exp_dxf, proj_dxf, exp_json, exp_hfss, exp_bom)):
        assert "A-A 全剖视图 (主视 · 机加工件)" in decode_dxf_gb_text(exp_dxf.read_text(encoding="utf-8"))
        assert exp_dxf.read_text(encoding="utf-8") == proj_dxf.read_text(encoding="utf-8")

        bundle = json.loads(exp_json.read_text(encoding="utf-8"))
        assert bundle["structure"]["cavity_config"]["postStyle"] == "t_shaped_sir"
        assert bundle["data"]["em_space_mapping"]["converged"] is True
        assert bundle["data"]["em_space_mapping"]["final_rl_db"] >= 22.0
        assert bundle["data"]["em_scene_data"]["metadata"]["dfm_summary"]["prohibited_count"] == 0

        hfss_txt = exp_hfss.read_text(encoding="utf-8")
        assert "_Half_H" in hfss_txt and '"post_style": "t_shaped_sir"' in hfss_txt
        assert "port_wall_t" in hfss_txt
        bom_txt = exp_bom.read_text(encoding="utf-8")
        assert "## DFM 禁限用工艺审查与 ZX 面切分加工规范" in bom_txt
        assert "M1.0×0.25" in bom_txt
        assert "盖板 `1.20 mm`" in bom_txt


def test_per_face_wall_thicknesses_m1_screws_and_tap_floor_edm_gap() -> None:
    """Verify engineering per-face wall thicknesses, insulator-driven port wall, M1.0 screws, and tap floor EDM gap."""
    from bridge_em.geometry_3d import recommend_housing_wall_thicknesses

    rec_mmw = recommend_housing_wall_thicknesses(
        cavity_width_mm=1.90,
        feedthrough_preset="conn_185_ptfe_030",
    )
    assert 1.0 <= rec_mmw["cover_thickness_mm"] <= 1.5
    assert rec_mmw["wall_thickness_mm"] == pytest.approx(2.0, abs=1e-6)
    assert rec_mmw["port_wall_thickness_mm"] == pytest.approx(1.6, abs=1e-6)

    rec_low = recommend_housing_wall_thicknesses(
        cavity_width_mm=24.0,
        feedthrough_preset="sma_ptfe_127",
    )
    assert 1.0 <= rec_low["cover_thickness_mm"] <= 1.5
    assert rec_low["wall_thickness_mm"] >= 3.5
    assert rec_low["port_wall_thickness_mm"] == pytest.approx(3.2, abs=1e-6)

    # Full per-face wall build with M1.0 tuning screws & low tap_h = 0.28 mm (must NOT create < 0.40 mm floor crevice!)
    p = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        cavity_corner_radius_mm=0.25,
        cross_section="square",
        post_cross_section="square",
        post_style="t_shaped_sir",
        rod_diameter_mm=0.52,
        top_hat_diameter_mm=0.80,
        top_hat_thickness_mm=0.40,
        rod_lengths_mm=(1.15,) * 5,
        iris_widths_mm=(1.90,) * 4,
        post_spacings_mm=(1.86, 2.12, 2.12, 1.86),
        end_wall_clearances_mm=(1.08, 1.08),
        channel_mode="open_channel",
        iris_thickness_mm=0.0,
        wall_thickness_mm=2.00,
        cover_thickness_mm=1.20,
        side_wall_thickness_mm=1.50,
        port_wall_thickness_mm=1.60,
        tuning_screw_diameter_mm=1.00,
        tuning_screw_depths_mm=(0.15,) * 5,
        tap_heights_mm=(0.28, 0.28),
        port_heights_mm=(0.90, 0.90),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_arm_width_mm=0.42,
        tap_arm_thickness_mm=0.25,
        tap_wall_clearance_mm=0.52,
        feedthrough_preset="conn_185_ptfe_030",
        feedthrough_pin_protrusion_mm=0.65,
        cross_coupling_style="interdigital_inline",
    )
    mdl = build_coaxial_cavity_model(p)
    assert mdl.is_watertight
    by_id = {pt.id: pt for pt in mdl.parts}

    # Verify exact per-face wall thicknesses & zero overlap between smooth ZX cover and housing frame
    lid_b = _aabb(by_id["housing_lid_side_zx"])
    back_b = _aabb(by_id["housing_wall_back"])
    left_b = _aabb(by_id["housing_wall_left"])
    diel1_b = _aabb(by_id["port1_diel"])
    assert (lid_b[3] - lid_b[2]) == pytest.approx(1.20, abs=1e-4)
    assert (back_b[3] - back_b[2]) == pytest.approx(1.50, abs=1e-4)
    assert (left_b[1] - left_b[0]) == pytest.approx(1.60, abs=1e-4)
    assert (diel1_b[1] - diel1_b[0]) == pytest.approx(1.60, abs=1e-4)
    for pt in mdl.parts:
        if pt.category == "housing":
            assert _overlap_vol(lid_b, _aabb(pt)) == 0.0

    # Verify all 5 M1.0 tuning screws exist & tap-arm floor clearance >= 0.40 mm (exact 0.50 mm!)
    for idx in range(1, 6):
        assert f"tuning_screw_{idx}" in by_id
    tap1_b = _aabb(by_id["port1_tap_arm_root"])
    tap2_b = _aabb(by_id["port2_tap_arm_root"])
    assert tap1_b[4] == pytest.approx(0.50, abs=1e-4)
    assert tap2_b[4] == pytest.approx(0.50, abs=1e-4)

    # Verify both top upright and bottom inverted M1.0 tuning screws include hex locknuts seated on exterior walls
    for idx_s in range(1, 6):
        sp = by_id[f"tuning_screw_{idx_s}"]
        hex_prims = [pr for pr in sp.primitives if type(pr).__name__ == "PolygonPrismPrimitive3D"]
        cyl_prims = [pr for pr in sp.primitives if type(pr).__name__ == "CylinderPrimitive3D"]
        assert len(cyl_prims) == 1 and len(hex_prims) == 1
        assert len(hex_prims[0].points_xy) == 6
        if idx_s % 2 == 1:  # upright post -> top wall z = 1.80 + 2.00 = 3.80 mm
            assert hex_prims[0].z_min == pytest.approx(3.80, abs=1e-4)
            assert hex_prims[0].z_max > hex_prims[0].z_min + 0.40
        else:  # inverted post -> bottom wall z = -2.00 mm
            assert hex_prims[0].z_max == pytest.approx(-2.00, abs=1e-4)
            assert hex_prims[0].z_min < hex_prims[0].z_max - 0.40

    # Verify HFSS spec & WavePort deembed match port_wall_thickness_mm (1.60 mm)
    spec = extract_native_coax_hfss_spec(p, half_symmetry=True)
    assert spec["port_wall_thickness_mm"] == pytest.approx(1.60, abs=1e-4)
    assert spec["cover_thickness_mm"] == pytest.approx(1.20, abs=1e-4)
    assert spec["side_wall_thickness_mm"] == pytest.approx(1.50, abs=1e-4)
    planes = extract_coaxial_port_planes(mdl)
    assert all(pl["deembed_mm"] == pytest.approx(1.60, abs=1e-3) for pl in planes)

    # Verify DFM passes cleanly AND flags tap_arm_floor_gap when port_heights_mm forces z_shelf_0 < 0.40 mm
    dfm_ok = evaluate_coax_dfm_rules(p)
    assert dfm_ok["status"] == "pass"
    assert dfm_ok["prohibited_count"] == 0
    assert dfm_ok["min_edm_gap_mm"] >= 0.50 - 1e-6

    p_bad_tap = CoaxialCavity3DParams(
        **{**p.__dict__, "port_heights_mm": (0.72, 0.72)}  # z_shelf_0 = 0.72 - 0.15 - 0.25 = 0.32 < 0.40 mm!
    )
    dfm_bad = evaluate_coax_dfm_rules(p_bad_tap)
    assert any(
        r["category"] == "tap_arm_floor_gap" and r["severity"] == "prohibited"
        for r in dfm_bad["rules"]
    )

    # Verify 3-view DXF has GB/T 4459.1 M1-6H threaded holes & BOM reports per-face walls
    dxf_str = export_dxf_string(mdl)
    assert "M1-6H" in dxf_str and "THREAD_MINOR" in dxf_str
    bom = build_coaxial_machining_bom(p)
    assert bom["dfm_all_ok"] is True
    assert "盖板 `1.20 mm`" in bom["markdown"]
    assert "端口绝缘子穿墙壁 `1.60 mm`" in bom["markdown"]
    assert "顶壁倒置" in bom["markdown"]

    # Verify XY-split active-screw wall recommendation, DFM-SCREW-04 remediation param, 3-piece Z-bracket floor crevice, and pyAEDT deembed
    rec_xy_m3 = recommend_housing_wall_thicknesses(
        cavity_width_mm=24.0,
        feedthrough_preset="sma_ptfe_127",
        split_plane="XY",
        tuning_screw_diameter_mm=3.0,
        has_active_tuning_screws=True,
    )
    assert rec_xy_m3["cover_thickness_mm"] >= 4.5
    p_xy_thin_lid = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(16.0,) * 4,
        iris_widths_mm=(10.0, 9.0, 10.0),
        iris_thickness_mm=2.5,
        wall_thickness_mm=4.0,
        cover_thickness_mm=1.5,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depths_mm=(1.5,) * 4,
        tap_heights_mm=(4.5, 4.5),
        port_heights_mm=(8.0, 8.0),
        cross_iris=((0, 3, 5.0),),
        cross_coupling_style="capacitive_probe",
        post_style="straight_rod",
    )
    dfm_xy_thin = evaluate_coax_dfm_rules(p_xy_thin_lid)
    screw_rules = [r for r in dfm_xy_thin["rules"] if r["category"] == "screw_thread_engagement"]
    assert screw_rules and screw_rules[0]["severity"] == "prohibited"
    assert "cover_thickness_mm" in screw_rules[0]["recommendation"]

    p_zbracket_low = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=10.0,
        cavity_height_mm=8.0,
        rod_diameter_mm=2.8,
        rod_lengths_mm=(6.0,) * 4,
        iris_widths_mm=(5.0,) * 3,
        iris_thickness_mm=1.5,
        wall_thickness_mm=3.0,
        tuning_screw_diameter_mm=1.6,
        tuning_screw_depths_mm=(0.0,) * 4,
        tap_heights_mm=(0.55, 0.55),  # z_root_0 = 0.25 mm < 0.40 mm on 3-piece Z-bracket!
        port_heights_mm=(2.5, 2.5),
        tap_arm_thickness_mm=1.0,
        tap_wall_clearance_mm=1.0,
        post_style="straight_rod",
    )
    dfm_zb = evaluate_coax_dfm_rules(p_zbracket_low)
    assert any(
        r["category"] == "tap_arm_floor_gap" and r["severity"] == "prohibited"
        for r in dfm_zb["rules"]
    )

    from bridge_em.hfss_scripts import build_pyaedt_hfss_script

    pyaedt_src = build_pyaedt_hfss_script(
        filter_kind="coaxial_cavity",
        center_freq_mhz=49640.0,
        bandwidth_mhz=5900.0,
        design_dict={"order": 9, "wall_thickness_mm": 2.0, "port_wall_thickness_mm": 1.6},
    )
    assert "DEEMBED_DIST_MM = 1.6000" in pyaedt_src


def _parse_dxf_entities_for_test(dxf_str: str) -> list[dict]:
    lines = [ln.strip() for ln in dxf_str.splitlines()]
    i = 0
    in_entities = False
    ents: list[dict] = []
    cur: dict | None = None
    in_poly = False
    poly_pts: list[tuple[float, float]] = []
    while i + 1 < len(lines):
        code = int(lines[i])
        val = lines[i + 1]
        i += 2
        if code == 2 and val == "ENTITIES":
            in_entities = True
            continue
        if code == 0 and val == "ENDSEC" and in_entities:
            if cur:
                ents.append(cur)
                cur = None
            break
        if not in_entities:
            continue
        if code == 0:
            if val == "VERTEX" and in_poly:
                poly_pts.append((0.0, 0.0))
                continue
            if val == "SEQEND" and in_poly:
                if cur:
                    cur["pts"] = list(poly_pts)
                    ents.append(cur)
                    cur = None
                in_poly = False
                poly_pts = []
                continue
            if cur:
                ents.append(cur)
            cur = {"type": val}
            if val == "POLYLINE":
                in_poly = True
                poly_pts = []
        elif cur is not None:
            if in_poly and poly_pts:
                px, py = poly_pts[-1]
                if code == 10:
                    poly_pts[-1] = (float(val), py)
                elif code == 20:
                    poly_pts[-1] = (px, float(val))
            else:
                cur[code] = val
    return ents


def _assert_zero_dxf_overlaps_and_strict_r12(dxf_str: str) -> list[dict]:
    import math

    from bridge_em.dxf_export import _display_char_units

    assert all(ord(ch) < 128 for ch in dxf_str), "DXF must be pure ASCII for R12 ANSI_936 compatibility"
    ext_min, ext_max = _parse_dxf_header_extents(dxf_str)
    assert ext_min[2] == pytest.approx(0.0, abs=1e-9)
    assert ext_max[2] == pytest.approx(0.0, abs=1e-9)

    ents = _parse_dxf_entities_for_test(dxf_str)
    texts = [e for e in ents if e["type"] == "TEXT"]
    solids = [e for e in ents if e["type"] == "SOLID"]
    polys = [e for e in ents if e["type"] == "POLYLINE"]
    assert all(10 in p and 20 in p and 30 in p for p in polys), "R12 POLYLINE requires dummy 10/20/30"
    assert not any(p[8] == "HIDDEN" for p in polys), "ASSEMBLY_REF frame must not leak onto HIDDEN layer"

    # 1. Zero 2D rotated-bbox TEXT vs TEXT collisions
    t_boxes: list[tuple[tuple[float, float, float, float], str]] = []
    for e in texts:
        x, y, h = float(e[10]), float(e[20]), float(e[40])
        rot = float(e.get(50, 0.0))
        txt = decode_dxf_gb_text(str(e[1]))
        w = h * _display_char_units(txt)
        rad = math.radians(rot)
        ca, sa = math.cos(rad), math.sin(rad)
        xs = [x, x + w * ca, x - h * sa, x + w * ca - h * sa]
        ys = [y, y + w * sa, y + h * ca, y + w * sa + h * ca]
        t_boxes.append(((min(xs), min(ys), max(xs), max(ys)), txt))

    for i in range(len(t_boxes)):
        b0, t0 = t_boxes[i]
        for j in range(i + 1, len(t_boxes)):
            b1, t1 = t_boxes[j]
            ox = min(b0[2], b1[2]) - max(b0[0], b1[0])
            oy = min(b0[3], b1[3]) - max(b0[1], b1[1])
            assert not (ox > 0.01 and oy > 0.01), f"Text overlap ({ox:.2f}x{oy:.2f}): {t0!r} vs {t1!r}"

    # 2. Zero TEXT-vs-LINE crossings across ALL non-hatch drawing lines (SPLIT_LINE, CENTERLINES, DIMENSIONS, etc.)
    def _seg_hits_box(
        x0: float, y0: float, x1: float, y1: float, box: tuple[float, float, float, float], shrink: float = 0.03
    ) -> bool:
        bx0, by0, bx1, by1 = box[0] + shrink, box[1] + shrink, box[2] - shrink, box[3] - shrink
        if bx1 <= bx0 or by1 <= by0:
            return False
        dx, dy = x1 - x0, y1 - y0
        t0, t1 = 0.0, 1.0
        for p, q in ((-dx, x0 - bx0), (dx, bx1 - x0), (-dy, y0 - by0), (dy, by1 - y0)):
            if abs(p) < 1e-12:
                if q < 0:
                    return False
            else:
                r = q / p
                if p < 0:
                    if r > t1:
                        return False
                    t0 = max(t0, r)
                else:
                    if r < t0:
                        return False
                    t1 = min(t1, r)
        return t0 <= t1

    for le in ents:
        if le["type"] != "LINE" or le[8] == "HATCH_SECTION":
            continue
        x0, y0, x1, y1 = float(le[10]), float(le[20]), float(le[11]), float(le[21])
        for box, txt in t_boxes:
            assert not _seg_hits_box(x0, y0, x1, y1, box), (
                f"LINE[{le[8]}] ({x0:.2f},{y0:.2f})->({x1:.2f},{y1:.2f}) crosses TEXT {txt!r} {box}"
            )

    # 3. Zero double-stacked SOLID arrowheads
    s_boxes = []
    for s in solids:
        xs = [float(s[10]), float(s[11]), float(s[12])]
        ys = [float(s[20]), float(s[21]), float(s[22])]
        s_boxes.append((min(xs), min(ys), max(xs), max(ys)))
    for i in range(len(s_boxes)):
        for j in range(i + 1, len(s_boxes)):
            ox = min(s_boxes[i][2], s_boxes[j][2]) - max(s_boxes[i][0], s_boxes[j][0])
            oy = min(s_boxes[i][3], s_boxes[j][3]) - max(s_boxes[i][1], s_boxes[j][1])
            assert not (ox > 0.03 and oy > 0.03), f"Double-stacked SOLID arrowheads ({ox:.2f}x{oy:.2f})"
    return ents


def test_dxf_gb_machining_purity_first_angle_and_zero_overlap() -> None:
    """Entity-level regression suite for GB/T 2D machining DXF purity, First-Angle B-B, hatching & zero overlaps."""
    # 1. N=9 49.64 GHz interdigital T-SIR (distinct L1..L9 = 1.16 / 0.94 / 0.93, asymmetric ZX walls 1.5 vs 1.2)
    p_n9 = CoaxialCavity3DParams(
        order=9,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        wall_thickness_mm=2.00,
        cover_thickness_mm=1.20,
        side_wall_thickness_mm=1.50,
        port_wall_thickness_mm=1.60,
        channel_mode="open_channel",
        post_spacings_mm=(1.67, 1.93, 1.99, 2.01, 2.01, 1.99, 1.93, 1.67),
        end_wall_clearances_mm=(1.08, 1.08),
        cross_section="square",
        cavity_corner_radius_mm=0.25,
        post_cross_section="square",
        post_style="t_shaped_sir",
        rod_diameter_mm=0.52,
        rod_lengths_mm=(1.16, 0.94, 0.94, 0.94, 0.93, 0.94, 0.94, 0.94, 1.16),
        top_hat_diameter_mm=0.80,
        top_hat_thickness_mm=0.40,
        tuning_screw_diameter_mm=1.00,
        tuning_screw_depths_mm=(0.125, 0.160, 0.120, 0.125, 0.170, 0.125, 0.120, 0.160, 0.125),
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_arm_width_mm=0.30,
        tap_arm_thickness_mm=0.25,
        tap_wall_clearance_mm=0.52,
        feedthrough_pin_protrusion_mm=0.65,
        tap_heights_mm=(0.55, 0.55),
        port_face="end_wall",
        port_heights_mm=(0.80, 0.80),
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="interdigital_inline",
    )
    dxf_n9 = export_dxf_string(build_coaxial_cavity_model(p_n9), three_view=True, include_assembly_ref=True)
    ents_n9 = _assert_zero_dxf_overlaps_and_strict_r12(dxf_n9)
    dec_n9 = decode_dxf_gb_text(dxf_n9)
    assert "谐振杆及孔位加工坐标明细表" in dec_n9
    for token in ("1.16", "0.94", "0.93", "R1", "R9", "C-C 剖视图", "D-D 剖视图", "抽头臂"):
        assert token in dec_n9
    # Verify First-Angle B-B orientation: +Y rear wall (1.5) sits LEFT of -Y front cover (1.2)
    bb_dims = [
        (float(e[10]), decode_dxf_gb_text(str(e[1])))
        for e in ents_n9
        if e["type"] == "TEXT" and e[8] == "DIMENSIONS" and decode_dxf_gb_text(str(e[1])) in ("1.5", "1.2")
    ]
    x_15 = [x for x, t in bb_dims if t == "1.5"]
    x_12 = [x for x, t in bb_dims if t == "1.2"]
    assert x_15 and x_12 and min(x_15) < max(x_12), "First-Angle B-B must place +Y (1.5) left of -Y (1.2)"
    # Verify A-A, B-B, C-C, D-D cutting-plane letters exist
    cut_letters = {decode_dxf_gb_text(str(e[1])) for e in ents_n9 if e["type"] == "TEXT" and e[8] == "ANNOTATIONS"}
    assert {"A", "B", "C", "D"}.issubset(cut_letters)
    # Verify B-B filters threaded holes to x_cut_b (R3 is upright -> ONLY top hole in B-B, ZERO bottom hole!)
    bb_thread_lines = [
        e
        for e in ents_n9
        if e["type"] == "LINE" and e[8] == "TUNING_SCREWS" and float(e[10]) > 15.0
    ]
    assert bb_thread_lines
    y_min_bb_thread = min(min(float(e[20]), float(e[21])) for e in bb_thread_lines)
    # Bottom wall of A-A/B-B sits near y_front_base - 2.0 (~11.33); top wall starts at y_front_base + 1.8 (~15.13)
    assert y_min_bb_thread > 14.5, f"Out-of-plane bottom hole leaked into B-B under upright R3 (y={y_min_bb_thread})"
    # Verify zero Y=0 double-seam CAVITY_WALLS polylines inside port bores in C-C / D-D
    assert not any(
        e["type"] == "POLYLINE" and e[8] == "CAVITY_WALLS" and any(abs(py) < 1e-4 for _px, py in e.get("pts", ()))
        for e in ents_n9
    )

    # 2. Folded CQ with capacitive_probe (PTFE cross_bushing stripped!), mixed M3+M2 screws, sma_ptfe_127 clipped!
    p_cq = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=7.0,
        rod_lengths_mm=(15.2, 15.6, 15.6, 15.2),
        iris_widths_mm=(11.0, 10.5, 11.0),
        iris_thickness_mm=2.0,
        wall_thickness_mm=4.0,
        tuning_screw_diameter_mm=3.0,
        iris_screw_diameter_mm=2.0,
        iris_coupling_screw_depth_mm=2.5,
        tuning_screw_depths_mm=(2.0, 2.2, 2.2, 2.0),
        tap_heights_mm=(8.0, 8.0),
        cross_iris=((0, 3, 5.0),),
        cross_coupling_style="capacitive_probe",
        feedthrough_preset="sma_ptfe_127",
    )
    mdl_cq = build_coaxial_cavity_model(p_cq)
    dxf_cq = export_dxf_string(mdl_cq, three_view=True, include_assembly_ref=False)
    ents_cq = _assert_zero_dxf_overlaps_and_strict_r12(dxf_cq)
    dec_cq = decode_dxf_gb_text(dxf_cq)
    assert "4x M3-6H + 3x M2-6H 贯通(顶壁)" in dec_cq
    # Exact B-B inner Y span is 2*20 + 2 = 42 mm (never 20!)
    dim_txts_cq = {decode_dxf_gb_text(str(e[1])) for e in ents_cq if e["type"] == "TEXT" and e[8] == "DIMENSIONS"}
    assert "42" in dim_txts_cq and "50" in dim_txts_cq
    # Zero PTFE cross_bushing polylines on PORTS layer and zero SMA barrel protruding outside ox0/ox1
    assert not any(e["type"] == "POLYLINE" and e[8] == "PORTS" for e in ents_cq)
    (ox0_cq, _oy0_cq), (ox1_cq, _oy1_cq) = mdl_cq.metadata["housing_outer_bounds_xy_mm"]
    top_port_lines = [e for e in ents_cq if e["type"] == "LINE" and e[8] == "PORTS" and float(e[20]) < 30.0]
    assert top_port_lines
    assert all(ox0_cq - 1e-4 <= float(e[10]) <= ox1_cq + 1e-4 for e in top_port_lines)
    assert all(ox0_cq - 1e-4 <= float(e[11]) <= ox1_cq + 1e-4 for e in top_port_lines)
    assert not any(e[8] == "ASSEMBLY_REF" for e in ents_cq)

    # 3. Bottom-floor reversed_post + square hollow_post: zero overlaps & HIDDEN hollow bore lines emitted
    p_bot = CoaxialCavity3DParams(
        order=3,
        cavity_width_mm=16.0,
        cavity_height_mm=18.0,
        rod_diameter_mm=6.4,
        rod_lengths_mm=(12.4, 12.8, 12.4),
        iris_widths_mm=(9.5, 9.5),
        iris_thickness_mm=2.0,
        wall_thickness_mm=3.0,
        tuning_screw_diameter_mm=2.5,
        tuning_screw_depths_mm=(2.0, 2.0, 2.0),
        tap_heights_mm=(6.0, 6.0),
        port_face="bottom_floor",
        post_cross_section="square",
        post_style="hollow_post",
        hollow_bore_diameter_mm=3.8,
        hollow_bore_depth_mm=6.0,
        cross_coupling_style="reversed_post",
        cross_iris=((0, 2, 4.0),),
    )
    dxf_bot = export_dxf_string(build_coaxial_cavity_model(p_bot), three_view=True, include_assembly_ref=True)
    ents_bot = _assert_zero_dxf_overlaps_and_strict_r12(dxf_bot)
    assert "底壁馈通通孔" in decode_dxf_gb_text(dxf_bot)
    assert any(e["type"] == "LINE" and e[8] == "HIDDEN" for e in ents_bot)

    # 4. Side-wall inductive-loop T-SIR (verifies SPLIT_LINE clears sec_note & loop_bracket appears in ASSEMBLY_REF)
    p_loop = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=18.0,
        cavity_height_mm=18.0,
        rod_diameter_mm=5.0,
        rod_lengths_mm=(12.2, 12.6, 12.6, 12.2),
        iris_widths_mm=(10.0, 9.5, 10.0),
        iris_thickness_mm=2.0,
        wall_thickness_mm=3.0,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depths_mm=(1.5,) * 4,
        tap_heights_mm=(6.5, 6.5),
        port_heights_mm=(8.0, 8.0),
        port_face="side_wall",
        tap_style="inductive_loop",
        post_cross_section="square",
        post_style="t_shaped_sir",
        top_hat_diameter_mm=9.0,
        top_hat_thickness_mm=5.0,
    )
    dxf_loop = export_dxf_string(build_coaxial_cavity_model(p_loop), three_view=True, include_assembly_ref=True)
    _assert_zero_dxf_overlaps_and_strict_r12(dxf_loop)
    assert "侧壁馈通通孔" in decode_dxf_gb_text(dxf_loop)

    # 5. U-folded side_wall (verifies vertical port CENTERLINES never pierce R1/R6 tags)
    p_fold_sw = CoaxialCavity3DParams(
        order=6,
        cavity_width_mm=18.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(14.0,) * 6,
        iris_widths_mm=(10.0,) * 5,
        iris_thickness_mm=2.0,
        wall_thickness_mm=3.5,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depths_mm=(1.8,) * 6,
        tap_heights_mm=(7.0, 7.0),
        port_face="side_wall",
        cross_iris=((0, 5, 5.0),),
        cross_coupling_style="capacitive_probe",
    )
    dxf_fsw = export_dxf_string(build_coaxial_cavity_model(p_fold_sw), three_view=True, include_assembly_ref=True)
    _assert_zero_dxf_overlaps_and_strict_r12(dxf_fsw)

    # 6. U-folded reversed_post (verifies inverted R4 tags on D-D instead of C-C)
    p_fold_rev = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=18.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(14.0,) * 4,
        iris_widths_mm=(10.0,) * 3,
        iris_thickness_mm=2.0,
        wall_thickness_mm=3.5,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depths_mm=(1.8,) * 4,
        tap_heights_mm=(7.0, 7.0),
        cross_iris=((0, 3, 5.0),),
        cross_coupling_style="reversed_post",
    )
    dxf_frev = export_dxf_string(build_coaxial_cavity_model(p_fold_rev), three_view=True, include_assembly_ref=False)
    ents_frev = _assert_zero_dxf_overlaps_and_strict_r12(dxf_frev)
    r4_tags_y = [
        float(e[20])
        for e in ents_frev
        if e["type"] == "TEXT" and e[8] == "ANNOTATIONS" and decode_dxf_gb_text(str(e[1])) == "R4"
    ]
    # R4 is inverted -> must appear on D-D view (y < -40), NOT on C-C front row (~ -24)!
    assert any(y < -40.0 for y in r4_tags_y), f"Inverted R4 tag missing from D-D view: {r4_tags_y}"

    # 7. Verify B-B filters port_bores to x_cut_b (no out-of-plane ports in B-B on p_bot / p_cq / p_loop)
    assert not any(e["type"] == "CIRCLE" and e[8] == "PORTS" and float(e[10]) > 50.0 for e in ents_cq)
    assert not any(e["type"] == "LINE" and e[8] == "PORTS" and float(e[10]) > 50.0 for e in ents_bot)

    # 8. Tall L-band & tall-Q cavities + circular cavity + split side_wall: zero centerline piercing Tier-1!
    p_lband = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=36.0,
        cavity_height_mm=44.0,
        rod_diameter_mm=11.0,
        rod_lengths_mm=(32.0,) * 4,
        iris_widths_mm=(18.0, 16.0, 18.0),
        iris_thickness_mm=3.0,
        wall_thickness_mm=5.0,
        tuning_screw_diameter_mm=4.0,
        tuning_screw_depths_mm=(3.0,) * 4,
        tap_heights_mm=(12.0, 12.0),
        cross_iris=((0, 3, 8.0),),
        cross_coupling_style="capacitive_probe",
    )
    _assert_zero_dxf_overlaps_and_strict_r12(export_dxf_string(build_coaxial_cavity_model(p_lband)))

    p_tall_tsir = CoaxialCavity3DParams(
        order=3,
        cavity_width_mm=10.0,
        cavity_height_mm=40.0,
        rod_diameter_mm=3.2,
        rod_lengths_mm=(28.0, 29.0, 28.0),
        iris_widths_mm=(6.0, 6.0),
        iris_thickness_mm=1.5,
        wall_thickness_mm=3.0,
        tuning_screw_diameter_mm=2.0,
        tuning_screw_depths_mm=(1.5,) * 3,
        tap_heights_mm=(8.0, 8.0),
        port_face="side_wall",
        post_cross_section="square",
        post_style="t_shaped_sir",
        top_hat_diameter_mm=5.2,
        top_hat_thickness_mm=4.0,
        cross_coupling_style="interdigital_inline",
    )
    dxf_tall = export_dxf_string(build_coaxial_cavity_model(p_tall_tsir))
    ents_tall = _assert_zero_dxf_overlaps_and_strict_r12(dxf_tall)
    tall_letters = {decode_dxf_gb_text(str(e[1])) for e in ents_tall if e["type"] == "TEXT" and e[8] == "ANNOTATIONS"}
    assert {"A", "B", "C", "D"}.issubset(tall_letters)

    p_circ = CoaxialCavity3DParams(
        order=3,
        cavity_width_mm=16.0,
        cavity_height_mm=18.0,
        rod_diameter_mm=5.5,
        rod_lengths_mm=(12.4, 12.8, 12.4),
        iris_widths_mm=(9.0, 9.0),
        iris_thickness_mm=2.0,
        wall_thickness_mm=3.0,
        tuning_screw_diameter_mm=2.5,
        tuning_screw_depths_mm=(2.0,) * 3,
        tap_heights_mm=(6.0, 6.0),
        cross_section="circular",
    )
    _assert_zero_dxf_overlaps_and_strict_r12(export_dxf_string(build_coaxial_cavity_model(p_circ)))


def test_same_side_tuning_screws_moves_cover_lid_to_top_xy() -> None:
    """When all tuning screws sit on the same +Z face (combline), cover lid MUST move to +Z (XY split)."""
    p_comb_tsir = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=2.10,
        cavity_height_mm=1.80,
        rod_diameter_mm=0.52,
        rod_lengths_mm=(1.12,) * 5,
        iris_widths_mm=(1.60,) * 4,
        iris_thickness_mm=0.40,
        wall_thickness_mm=2.0,
        cover_thickness_mm=1.5,
        tuning_screw_diameter_mm=1.0,
        tuning_screw_depths_mm=(0.20,) * 5,
        tap_heights_mm=(0.35, 0.35),
        port_face="end_wall",
        post_cross_section="square",
        post_style="t_shaped_sir",
        top_hat_diameter_mm=0.80,
        top_hat_thickness_mm=0.40,
        cross_coupling_style="capacitive_probe",  # All resonators upright on floor, all tuning screws on +Z!
    )
    mdl_comb = build_coaxial_cavity_model(p_comb_tsir)
    dfm_sum = mdl_comb.metadata["dfm_summary"]
    assert dfm_sum["split_plane"] == "XY"
    assert dfm_sum["split_side"] == "+z"
    lid_parts = [p for p in mdl_comb.parts if p.category == "lid"]
    assert lid_parts and all(p.id.startswith("housing_lid_top") for p in lid_parts)
    assert all(p.cutaway_hide for p in lid_parts)
    assert not any(p.id == "housing_lid_side_zx" for p in mdl_comb.parts)
    assert any(p.id.startswith("housing_wall_front") and p.category == "housing" for p in mdl_comb.parts)
    # [P1-1] Verify combline T-SIR DFM flags XY undercut (not false PASS) & BOM matches XY top lid!
    from bridge_em.bom_export import build_coaxial_machining_bom
    from bridge_em.dfm_rules import evaluate_coax_dfm_rules

    dfm_comb = evaluate_coax_dfm_rules(p_comb_tsir)
    cnc02 = [r for r in dfm_comb["rules"] if r["rule_id"] == "DFM-CNC-02"]
    assert cnc02 and cnc02[0]["severity"] == "restricted"
    bom_comb = build_coaxial_machining_bom(p_comb_tsir)
    assert "| 盖板 |" in bom_comb["markdown"]
    assert "top_lid" in bom_comb["csv"]
    assert "top_wall" not in bom_comb["csv"]
    _assert_zero_dxf_overlaps_and_strict_r12(export_dxf_string(mdl_comb))


def test_xband_compact_cavity_z_tap_bracket_does_not_fuse_to_post() -> None:
    """Regression: 10 GHz cavity (b=6.6, H=7.0, a=2.0, L=4.9, port_z=3.50, tap_z=0.99, g_wall=1.20,
    legacy t_arm=1.80) MUST build an RF-isolated 3-piece Z-bracket with >=0.40 mm riser-to-post air gap
    and open vertical window between root arm and landing pad (never fuse into a solid post block)."""
    p = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=6.60,
        cavity_height_mm=7.00,
        rod_diameter_mm=2.00,
        rod_lengths_mm=(4.90,) * 4,
        iris_widths_mm=(3.60, 3.20, 3.60),
        iris_thickness_mm=1.20,
        wall_thickness_mm=2.50,
        tuning_screw_diameter_mm=1.60,
        tuning_screw_depths_mm=(0.40,) * 4,
        tap_heights_mm=(0.99, 0.99),
        port_heights_mm=(3.50, 3.50),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_arm_thickness_mm=1.80,  # Legacy S-band default left unscaled!
        tap_arm_width_mm=2.00,
        tap_wall_clearance_mm=1.20,
        feedthrough_preset="bead_038",
        feedthrough_pin_protrusion_mm=1.80,
    )
    mdl = build_coaxial_cavity_model(p)
    assert mdl.is_watertight
    by_id = {pt.id: pt for pt in mdl.parts}

    for p_idx, r_idx in ((1, 1), (2, 4)):
        pref = f"port{p_idx}"
        assert f"{pref}_tap_arm_root" in by_id
        assert f"{pref}_tap_arm_riser" in by_id, "Compact X-band Z-bracket collapsed into monolithic block!"
        assert f"{pref}_tap_arm_pad" in by_id

        post_b = _aabb(by_id[f"resonator_{r_idx}"])
        root_b = _aabb(by_id[f"{pref}_tap_arm_root"])
        riser_b = _aabb(by_id[f"{pref}_tap_arm_riser"])
        pad_b = _aabb(by_id[f"{pref}_tap_arm_pad"])
        pin_b = _aabb(by_id[f"{pref}_pin"])

        # Zero volumetric overlap between parts
        assert _overlap_vol(post_b, riser_b) == 0.0
        assert _overlap_vol(post_b, pad_b) == 0.0
        assert _overlap_vol(root_b, pad_b) == 0.0
        assert _overlap_vol(pin_b, post_b) == 0.0

        # Horizontal air gap along X between resonator post face and vertical Z-riser >= 0.40 mm
        gap_post_riser_x = max(0.0, max(post_b[0], riser_b[0]) - min(post_b[1], riser_b[1]))
        assert gap_post_riser_x >= 0.40, f"Riser-to-post gap too small: {gap_post_riser_x:.3f} mm"

        # Wide-open vertical air window between root tap arm top and landing pad bottom (>= 0.40 mm)
        z_window = pad_b[4] - root_b[5]
        assert z_window >= 0.40, f"Root arm and landing shelf vertically fused: z_window={z_window:.3f} mm"

    # HFSS universal template script must compile cleanly and carry outer-biased Z-bracket parity
    import ast
    from bridge_em.aedt_universal_template import build_universal_aedt_script

    spec = extract_native_coax_hfss_spec(p, half_symmetry=False)
    bmin, bmax = mdl.bounding_box_mm
    py_src = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=10000.0,
        bandwidth_mhz=500.0,
        step_path="xband.step",
        project_path="xband.aedt",
        s2p_path="xband.s2p",
        status_path="status.json",
        bbox_min_mm=bmin,
        bbox_max_mm=bmax,
        port_planes=[],
        native_coax_spec=spec,
    )
    ast.parse(py_src)
    assert "t_arm_z" in py_src and "_TapArmRiser" in py_src


def test_coaxial_z_tap_port_below_tap_z_no_pin_riser_collision() -> None:
    """Regression for Carbon P0-3: when port_z < tap_z (e.g. port_z=1.50, tap_z=3.50)
    or on inverted interdigital posts, the center pin must NEVER penetrate TapArmRiser
    in 3D CAD or get severed into 2 disconnected lumps by HFSS Subtract."""
    p_low_port = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=6.60,
        cavity_height_mm=7.00,
        rod_diameter_mm=2.00,
        post_style="straight_rod",
        post_cross_section="circular",
        rod_lengths_mm=(4.90,) * 4,
        iris_widths_mm=(3.40,) * 3,
        iris_thickness_mm=1.00,
        wall_thickness_mm=2.00,
        tuning_screw_diameter_mm=1.60,
        tuning_screw_depths_mm=(0.80,) * 4,
        tap_heights_mm=(3.50, 3.50),
        port_heights_mm=(1.50, 1.50),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_arm_thickness_mm=1.80,
        tap_arm_width_mm=2.00,
        tap_wall_clearance_mm=1.20,
        feedthrough_preset="bead_038",
        feedthrough_pin_protrusion_mm=1.80,
    )
    mdl = build_coaxial_cavity_model(p_low_port)
    assert mdl.is_watertight
    by_id = {pt.id: pt for pt in mdl.parts}
    for p_idx in (1, 2):
        pref = f"port{p_idx}"
        assert f"{pref}_tap_arm_riser" in by_id
        riser_b = _aabb(by_id[f"{pref}_tap_arm_riser"])
        pin_b = _aabb(by_id[f"{pref}_pin"])
        assert _overlap_vol(pin_b, riser_b) == 0.0, f"{pref}_pin collides with vertical Z-riser!"

    # Also verify inverted interdigital cavity has zero pin-riser collision
    p_inter = CoaxialCavity3DParams(
        order=4,
        cross_coupling_style="interdigital_inline",
        cavity_width_mm=6.60,
        cavity_height_mm=7.00,
        rod_diameter_mm=2.00,
        post_style="straight_rod",
        post_cross_section="circular",
        rod_lengths_mm=(4.90,) * 4,
        iris_widths_mm=(3.40,) * 3,
        iris_thickness_mm=1.00,
        wall_thickness_mm=2.00,
        tuning_screw_diameter_mm=1.60,
        tuning_screw_depths_mm=(0.80,) * 4,
        tap_heights_mm=(1.20, 1.20),
        port_heights_mm=(3.50, 3.50),
        port_face="end_wall",
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_arm_thickness_mm=1.80,
        tap_arm_width_mm=2.00,
        tap_wall_clearance_mm=1.20,
        feedthrough_preset="bead_038",
        feedthrough_pin_protrusion_mm=1.80,
    )
    mdl_int = build_coaxial_cavity_model(p_inter)
    assert mdl_int.is_watertight
    by_int = {pt.id: pt for pt in mdl_int.parts}
    for p_idx in (1, 2):
        pref = f"port{p_idx}"
        if f"{pref}_tap_arm_riser" in by_int:
            assert _overlap_vol(_aabb(by_int[f"{pref}_pin"]), _aabb(by_int[f"{pref}_tap_arm_riser"])) == 0.0



