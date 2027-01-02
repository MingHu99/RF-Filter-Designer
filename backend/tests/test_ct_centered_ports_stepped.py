"""Tests for Scheme A2-Stepped Cascaded Triplet (CT): centered Y=0 spine, alternating S-CT & conformal stepped housing.

Verifies across N = 3, 4, 5, 6, 7:
1. Left & right end-wall ports and all base-spine cavities sit strictly at Y = 0.0.
2. Alternating apex cavities sit at s_k * (W + t) with s_k = (-1)^k (180-deg point-symmetric S-CT for N=5, 6).
3. Zero corner dead filler blocks; conformal stepped 12-gon (N=5) / 8-gon (N=3,4) housing saves ~27%+ metal mass
   while preserving 100% 2-manifold watertightness and zero solid-solid overlaps.
4. Perimeter lid fasteners follow the stepped wall centerline with zero mid-air bolts and zero cavity wall collisions.
5. N=5 (W=24mm, t=3mm) 10.15 mm staggered shared-wall clamping, coaxial M35 flying capacitive E-probe + U-slot PTFE
   block clearance, native HFSS spec parity, and STEP AP214 + 3-view DXF stepped OUTLINE & A-A spine section export.
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pytest

from app.services import em_bridge_client

em_bridge_client._ensure_project_root_on_path()

from bridge_em.coax_fasteners import (  # noqa: E402
    _dist_point_to_aabb_2d,
    _dist_point_to_poly_edges_2d,
    _point_in_poly_2d,
)
from bridge_em.coax_layouts_advanced_3d import resolve_ct_stepped_housing_plan  # noqa: E402
from bridge_em.coax_native_hfss_spec import (  # noqa: E402
    extract_coaxial_port_planes,
    extract_native_coax_hfss_spec,
)
from bridge_em.coax_params import (  # noqa: E402
    CoaxialCavity3DParams,
    is_cascaded_triplet_coax_params,
    resolve_cascaded_triplet_centers_xy,
)
from bridge_em.dxf_export import decode_dxf_gb_text, export_dxf_string  # noqa: E402
from bridge_em.geometry_3d import (  # noqa: E402
    build_coaxial_cavity_model,
    export_step_string,
    model_to_three_mesh_dict,
)
from bridge_em.primitives_3d import CylinderPrimitive3D  # noqa: E402
from bridge_em.solvers import build_universal_aedt_script  # noqa: E402


def _signed_mesh_volume_mm3(part: Any) -> float:
    """Exact divergence-theorem volume of a closed watertight triangle mesh part in mm^3."""
    verts = np.asarray(part.positions, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(part.indices, dtype=np.int64).reshape(-1, 3)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return float(abs(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) / 6.0)


def _metal_shell_volume_mm3(model: Any) -> float:
    """Sum volume of all machined housing, iris_wall, and lid metal solids (excluding screws/ports/PTFE)."""
    total = 0.0
    for p in model.parts:
        if p.category in ("housing", "lid", "iris_wall") and str(p.material).lower() != "ptfe":
            if "_loop_bracket" not in p.id:
                total += _signed_mesh_volume_mm3(p)
    return total


def _dxf_closed_polylines_on_layer(dxf_text: str, layer_name: str) -> list[list[tuple[float, float]]]:
    """Parse all POLYLINE vertex lists on ``layer_name`` from an AC1009 R12 DXF string."""
    lines = [ln.strip() for ln in dxf_text.splitlines()]
    polys: list[list[tuple[float, float]]] = []
    i = 0
    mode = ""
    target_poly = False
    cur_pts: list[tuple[float, float]] = []
    vx: float | None = None
    vy: float | None = None

    while i + 1 < len(lines):
        code, val = lines[i], lines[i + 1]
        if code == "0":
            if mode == "VERTEX" and target_poly and vx is not None and vy is not None:
                cur_pts.append((vx, vy))
            vx, vy = None, None
            if val == "POLYLINE":
                mode = "POLYLINE"
                target_poly = False
                cur_pts = []
            elif val == "VERTEX":
                mode = "VERTEX"
            elif val == "SEQEND":
                if target_poly and cur_pts:
                    polys.append(cur_pts)
                mode = ""
                target_poly = False
                cur_pts = []
            else:
                mode = val
        elif mode == "POLYLINE" and code == "8":
            target_poly = val == layer_name
        elif mode == "VERTEX" and target_poly:
            if code == "10":
                vx = float(val)
            elif code == "20":
                vy = float(val)
        i += 2
    return polys


def _make_ct_params(
    order: int,
    *,
    cavity_w: float = 24.0,
    cavity_h: float = 28.0,
    t_sep: float = 3.0,
    t_wall: float = 3.0,
    iris_ws: tuple[float, ...] | None = None,
    cross_iris: tuple[tuple[int, int, float], ...] | None = None,
    neg_pairs: tuple[tuple[int, int], ...] = (),
    cross_style: str = "inductive_iris",
    port_face: str = "end_wall",
) -> CoaxialCavity3DParams:
    default_cross: dict[int, tuple[tuple[int, int, float], ...]] = {
        3: ((0, 2, 5.5),),
        4: ((1, 3, 5.5),),
        5: ((0, 2, 5.5), (2, 4, 5.5)),
        6: ((0, 2, 5.5), (3, 5, 5.5)),
        7: ((0, 2, 5.5), (3, 5, 5.5)),
    }
    ci = cross_iris if cross_iris is not None else default_cross[order]
    iw = iris_ws if iris_ws is not None else (9.5,) * (order - 1)
    return CoaxialCavity3DParams(
        order=order,
        cavity_width_mm=cavity_w,
        cavity_height_mm=cavity_h,
        rod_diameter_mm=6.68,
        rod_lengths_mm=(21.0,) * order,
        iris_widths_mm=iw,
        iris_thickness_mm=t_sep,
        wall_thickness_mm=t_wall,
        tap_heights_mm=(7.5, 7.5),
        cross_iris=ci,
        negative_cross_pairs=neg_pairs,
        cross_coupling_style=cross_style,  # type: ignore[arg-type]
        port_face=port_face,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("order", [3, 4, 5, 6, 7])
def test_ct_orders_3_to_7_centered_ports_alternating_apexes_and_zero_dead_blocks(order: int) -> None:
    """All N=3..7 CT filters center spine & ports at Y=0, alternate apexes +/- (W+t), and eliminate dead blocks."""
    params = _make_ct_params(order)
    assert is_cascaded_triplet_coax_params(params) is True

    ct_res = resolve_cascaded_triplet_centers_xy(
        order, params.cavity_width_mm, params.iris_thickness_mm, params.iris_widths_mm, params.cross_iris
    )
    assert ct_res is not None
    base_order, signed_apexes, centers_xy = ct_res
    plan = resolve_ct_stepped_housing_plan(params)

    # 1. Every spine cavity (including R1 at 0 and R_N at order-1) sits strictly on Y = 0.0
    assert base_order[0] == 0 and base_order[-1] == order - 1
    for r_idx in base_order:
        assert centers_xy[r_idx][1] == pytest.approx(0.0, abs=1e-9)

    # 2. Alternating apexes follow s_k = (-1)^k -> +27.0 mm, -27.0 mm, ...
    pitch = params.cavity_width_mm + params.iris_thickness_mm  # 27.0 mm
    for k_idx, (apex_res, _c_left, sign_y) in enumerate(signed_apexes):
        expected_sign = 1 if (k_idx % 2 == 0) else -1
        assert sign_y == expected_sign
        assert centers_xy[apex_res][1] == pytest.approx(expected_sign * pitch, abs=1e-9)

    model = build_coaxial_cavity_model(params)
    assert model.is_watertight is True
    three_payload = model_to_three_mesh_dict(model, verify_watertight=True)
    assert three_payload["watertight"] is True
    assert model.metadata["layout"] == "cascaded_triplet"

    # 3. Zero dead filler blocks in 3D CAD
    assert not any("filler" in p.id.lower() for p in model.parts)

    # 4. Left & right end-wall ports sit strictly at Y = 0.0 in BOTH 3D mesh port planes and native HFSS spec
    port_planes = extract_coaxial_port_planes(model)
    assert len(port_planes) == 2
    for pp in port_planes:
        assert pp["axis"] == "X"
        assert pp["center_mm"][1] == pytest.approx(0.0, abs=1e-4)

    spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    assert spec["layout"] == "cascaded_triplet"
    assert len(spec["ports"]) == 2
    for sp in spec["ports"]:
        assert sp["axis"] == "X"
        assert sp["outer"][1] == pytest.approx(0.0, abs=1e-4)
        assert sp["inner"][1] == pytest.approx(0.0, abs=1e-4)
        assert sp["post"][1] == pytest.approx(0.0, abs=1e-4)
    for idx_c, (cx_m, cy_m) in enumerate(model.metadata["cavity_centers_xy_mm"]):
        assert spec["centers"][idx_c][0] == pytest.approx(cx_m, abs=1e-4)
        assert spec["centers"][idx_c][1] == pytest.approx(cy_m, abs=1e-4)

    # 5. Metal volume strictly and substantially below rectangular outer bounding envelope (zero dead blocks!)
    (ox0, oy0), (ox1, oy1) = model.metadata["housing_outer_bounds_xy_mm"]
    total_z = params.cavity_height_mm + 2.0 * params.wall_thickness_mm  # 34.0 mm
    rect_box_vol = (ox1 - ox0) * (oy1 - oy0) * total_z
    approx_cavity_air_vol = order * (params.cavity_width_mm**2) * params.cavity_height_mm
    rect_metal_vol_lower_bound = rect_box_vol - approx_cavity_air_vol * 1.06
    actual_metal_vol = _metal_shell_volume_mm3(model)
    assert actual_metal_vol < 0.85 * rect_metal_vol_lower_bound

    # 6. Lid fasteners strictly follow stepped perimeter wall (zero mid-air bolts, zero cavity intrusion)
    fasteners = model.metadata["mechanical_fasteners"]
    lid_bolts = fasteners["lid_bolts"]
    assert len(lid_bolts) >= 6
    poly = plan.outer_polygon_xy
    for b in lid_bolts:
        bx, by = float(b["x_mm"]), float(b["y_mm"])
        r_b = 0.5 * float(b["diameter_mm"])
        assert _point_in_poly_2d(bx, by, poly), f"Bolt ({bx}, {by}) landed in mid-air outside stepped housing!"
        assert _dist_point_to_poly_edges_2d(bx, by, poly) >= r_b + 0.295
        for vbox in plan.inner_void_boxes_xy:
            assert _dist_point_to_aabb_2d(bx, by, vbox) >= r_b + 0.295, (
                f"Bolt ({bx}, {by}) breached inner cavity/iris wall {vbox}!"
            )


def test_n5_stepped_12gon_point_symmetry_10_15mm_clamping_m35_probe_and_step_dxf_parity() -> None:
    """Full verification of N=5 (W=24mm, t=3mm) S-CT: 12-gon shell, ~27% weight reduction, 10.15mm windows, M35 probe, STEP & DXF."""
    params = _make_ct_params(
        5,
        cavity_w=24.0,
        cavity_h=28.0,
        t_sep=3.0,
        t_wall=3.0,
        iris_ws=(14.0, 13.5, 13.5, 14.0),  # all 4 exceed staggered shared-wall cap 10.15 mm
        cross_iris=((0, 2, 6.2), (2, 4, 5.4)),  # M13 positive iris + M35 negative flying E-probe
        neg_pairs=((2, 4),),
        cross_style="capacitive_probe",
        port_face="end_wall",
    )
    plan = resolve_ct_stepped_housing_plan(params)
    model = build_coaxial_cavity_model(params)
    assert model.is_watertight is True

    # 1. Exact 180-deg central point symmetry (X, Y) -> (-X, -Y) across R1..R5
    centers = model.metadata["cavity_centers_xy_mm"]
    assert centers[0] == pytest.approx((-27.0, 0.0))
    assert centers[1] == pytest.approx((-13.5, +27.0))
    assert centers[2] == pytest.approx((0.0, 0.0))
    assert centers[3] == pytest.approx((+13.5, -27.0))
    assert centers[4] == pytest.approx((+27.0, 0.0))
    for i in range(5):
        assert centers[i][0] == pytest.approx(-centers[4 - i][0], abs=1e-9)
        assert centers[i][1] == pytest.approx(-centers[4 - i][1], abs=1e-9)

    # 2. Exact 12-gon S-shaped conformal outer contour with 30 mm centered port end walls (x = +-42, y in [-15, +15])
    outer_poly = model.metadata["housing_outer_polygon_xy_mm"]
    assert outer_poly == plan.outer_polygon_xy
    assert len(outer_poly) == 12
    left_end_ys = sorted(py for px, py in outer_poly if abs(px - (-42.0)) < 1e-5)
    right_end_ys = sorted(py for px, py in outer_poly if abs(px - 42.0) < 1e-5)
    assert left_end_ys == pytest.approx([-15.0, +15.0])
    assert right_end_ys == pytest.approx([-15.0, +15.0])

    # Metal shell weight reduction vs legacy 2-row rectangular shell (84 x 57 x 34 mm) >= 25% (~27.8%)
    actual_metal_vol = _metal_shell_volume_mm3(model)
    legacy_2row_outer_vol = 84.0 * 57.0 * 34.0
    stepped_outer_area = 84.0 * 30.0 + 2.0 * (30.0 * 27.0)  # 4140.0 mm^2 vs 4788.0 mm^2
    interior_air_vol = stepped_outer_area * 34.0 - actual_metal_vol
    legacy_2row_metal_vol = legacy_2row_outer_vol - interior_air_vol
    weight_saving_ratio = (legacy_2row_metal_vol - actual_metal_vol) / legacy_2row_metal_vol
    assert 0.25 <= weight_saving_ratio <= 0.31

    # 3. All 4 staggered main windows clamped to (24 - 3)/2 - 0.35 = 10.15 mm across CAD & HFSS
    assert tuple(model.metadata["iris_widths_mm"]) == pytest.approx((10.15, 10.15, 10.15, 10.15))
    spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    assert [ir["width"] for ir in spec["main_irises"]] == pytest.approx([10.15, 10.15, 10.15, 10.15])

    # 4. M13 positive window & M35 negative flying E-probe coaxial along Y = 0.0 with safe post clearance
    by_id = {p.id: p for p in model.parts}
    assert "ct_iris_x_1_3_hi" in by_id and "ct_iris_x_1_3_lo" in by_id
    m13_gap_y = by_id["ct_iris_x_1_3_hi"].bounds_mm[0][1] - by_id["ct_iris_x_1_3_lo"].bounds_mm[1][1]
    assert m13_gap_y == pytest.approx(6.2, abs=1e-5)

    probe_35 = by_id["cross_probe_3_5"]
    p_cyl = probe_35.primitives[0]
    assert isinstance(p_cyl, CylinderPrimitive3D)
    assert p_cyl.axis == "x"
    assert p_cyl.center_start[1] == pytest.approx(0.0, abs=1e-6)  # 100% coaxial with R3 & R5 at Y=0!
    r_post = 0.5 * params.rod_diameter_mm
    x_tip_r3 = float(p_cyl.center_start[0])
    x_tip_r5 = float(p_cyl.center_start[0] + p_cyl.length)
    assert x_tip_r3 - (0.0 + r_post) >= 0.60 - 1e-5
    assert (27.0 - r_post) - x_tip_r5 >= 0.60 - 1e-5

    assert len(spec["open_cross_irises"]) == 1
    assert spec["open_cross_irises"][0]["name"] == "CrossIris_1_3"
    assert spec["open_cross_irises"][0]["cy"] == pytest.approx(0.0, abs=1e-4)
    assert len(spec["cross_probes"]) == 1
    cp35 = spec["cross_probes"][0]
    assert cp35["tag"] == "Cross_3_5"
    assert cp35["axis"] == "X"
    assert cp35["cx"] == pytest.approx(13.5, abs=1e-4)
    assert cp35["cy"] == pytest.approx(0.0, abs=1e-4)
    assert cp35["cz"] == pytest.approx(p_cyl.center_start[2], abs=1e-4)
    assert cp35["probe_len"] == pytest.approx(p_cyl.length, abs=1e-4)

    aedt_script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=5,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="dummy.step",
        project_path="dummy.aedt",
        s2p_path="dummy.s2p",
        status_path="dummy.json",
        bbox_min_mm=model.bounding_box_min,
        bbox_max_mm=model.bounding_box_max,
        port_planes=extract_coaxial_port_planes(model),
        native_coax_spec=spec,
    )
    ast.parse(aedt_script)

    # 5. STEP AP214 & DXF export (12-vertex stepped OUTLINE + center-spine A-A section projection)
    step_str = export_step_string(model, use_cadquery=False)
    assert "ISO-10303-21;" in step_str
    assert "MANIFOLD_SOLID_BREP" in step_str
    assert "cross_probe_3_5" in step_str

    dxf_3v = export_dxf_string(model, three_view=True)
    outline_polys = _dxf_closed_polylines_on_layer(dxf_3v, "OUTLINE")
    assert any(len(pts) == 12 for pts in outline_polys), (
        f"Expected 12-vertex stepped OUTLINE polyline in DXF, got {[len(p) for p in outline_polys]}"
    )
    decoded_dxf = decode_dxf_gb_text(dxf_3v)
    assert "耦合窗宽 10.15/10.15/10.15/10.15" in decoded_dxf

    dxf_1v = export_dxf_string(model, three_view=False)
    outline_polys_1v = _dxf_closed_polylines_on_layer(dxf_1v, "OUTLINE")
    assert any(len(pts) == 12 for pts in outline_polys_1v)


def test_n7_triple_ct_and_all_port_faces_watertight() -> None:
    """N=7 vertex-sharing triple-CT (+Y, -Y, +Y -> 16-gon) and side_wall/bottom_floor port modes stay watertight."""
    # Triple-CT N=7: (1,3), (3,5), (5,7) -> base=[R1,R3,R5,R7] at Y=0, apexes R2(+Y), R4(-Y), R6(+Y)
    triple_n7 = _make_ct_params(
        7,
        cross_iris=((0, 2, 5.5), (2, 4, 5.5), (4, 6, 5.5)),
        neg_pairs=((2, 4),),
        cross_style="capacitive_probe",
    )
    mdl_7 = build_coaxial_cavity_model(triple_n7)
    assert mdl_7.is_watertight is True
    c7 = mdl_7.metadata["cavity_centers_xy_mm"]
    for b_i in (0, 2, 4, 6):
        assert c7[b_i][1] == pytest.approx(0.0)
    assert c7[1][1] == pytest.approx(+27.0)
    assert c7[3][1] == pytest.approx(-27.0)
    assert c7[5][1] == pytest.approx(+27.0)
    assert len(mdl_7.metadata["housing_outer_polygon_xy_mm"]) == 16

    # Verify side_wall and bottom_floor port faces on N=5 S-CT (zero collision with -Y apex R4!)
    for pface in ("side_wall", "bottom_floor"):
        mdl_pf = build_coaxial_cavity_model(_make_ct_params(5, port_face=pface))
        assert mdl_pf.is_watertight is True
        spec_pf = extract_native_coax_hfss_spec(_make_ct_params(5, port_face=pface), half_symmetry=False)
        if pface == "side_wall":
            # Port 1 exits -Y from R1; Port 2 exits +Y from R5 (avoiding -Y apex R4!)
            assert spec_pf["ports"][0]["axis"] == "Y" and spec_pf["ports"][0]["sign"] == -1.0
            assert spec_pf["ports"][1]["axis"] == "Y" and spec_pf["ports"][1]["sign"] == +1.0
        else:
            assert spec_pf["ports"][0]["outer"][1] == pytest.approx(0.0)
            assert spec_pf["ports"][1]["outer"][1] == pytest.approx(0.0)
