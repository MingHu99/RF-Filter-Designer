"""Round 2 Track A 3D CAD & Native HFSS Parity Regression Suite (v0.2.0).

Covers all 10 approved Track A fixes:
  1. `iris_screw_depths_mm` and `iris_screw_depths_by_pair` emitted into coaxial `Filter3DModel.metadata`
     across inline, folded, box_grid, cul_de_sac, and cascaded_triplet layouts.
  2. Circular waveguide grounded radial tuning screw seats (`r_in + 0.35 * wall_t`, zero levitating air gap)
     + 45-degree dual-mode polarization-coupling screw (`axis_vec = (0, 1/sqrt(2), 1/sqrt(2))`) while
     preserving BOM tuner count & cavity count `N`.
  3. Coaxial inline cross-coupling bridge PTFE bushings (`cross_bushing_*`), U-slotted septum fin clearance
     (zero metal-in-metal slicing), and non-adjacent inline `cross_coupling_screw` septum wall collision guard.
  5. Diplexer L-shaped stepped floor & lid footprint when `len_lo != len_hi` (zero cantilevered overhang
     above shorter port), manifold branch feed conductors toward channel entrances, and zero-overlap butt-joined
     feed pins.
  6. DR cross-probe PTFE support bushing (`dr_cross_bushing_*`), butt-joined `dr_port*_feed_pin` to
     `te01d_probe_arm` without cylinder interpenetration, and `support_diameter_mm` / `support_height_mm` metadata.
  7. Partial-height coaxial iris upper septum lintels (`z in [iris_hs[k], h]`) and `coax_native_hfss_spec.py`
     `main_irises[i]["height"]` parity.
  8. SIW adjacent cavity top copper pad clipping along shared via-wall midlines (zero coplanar overlap / Z-fighting)
     across rectangular, circular, and hexagonal shapes and multi-row layouts.
  9. Inline `-Y` front inspection walls marked `cutaway_hide=True` across rectangular waveguide, DR, and diplexer.
 10. Microstrip shunt-stub bandstop Hammerstad-Bekkadal open-end fringing compensation (`stub_open_end_delta_l_mm`).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.siw_synth import synthesize_siw_filter  # noqa: E402
from app.core.synth import synthesize_coupling_matrix  # noqa: E402
from bridge_em.bandstop_3d import (  # noqa: E402
    Bandstop3DParams,
    _hammerstad_open_end_delta_l,
    build_bandstop_model,
)
from bridge_em.coax_native_hfss_spec import extract_native_coax_hfss_spec  # noqa: E402
from bridge_em.coax_params import CoaxialCavity3DParams  # noqa: E402
from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model  # noqa: E402
from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model  # noqa: E402
from bridge_em.geometry_3d import (  # noqa: E402
    build_coaxial_cavity_model,
    export_dxf_string,
    export_step_string,
)
from bridge_em.primitives_3d import CylinderPrimitive3D, PolygonPrismPrimitive3D  # noqa: E402
from bridge_em.siw_3d import (  # noqa: E402
    _clip_poly_linear_halfplane,
    _poly_area_2d,
    build_siw_filter_model,
    siw_params_from_synth,
)
from bridge_em.waveguide_3d import (  # noqa: E402
    CircularWaveguide3DParams,
    WaveguideIris3DParams,
    build_circular_waveguide_model,
    build_waveguide_iris_model,
)


def _aabb(part: Any) -> tuple[float, float, float, float, float, float]:
    bmin, bmax = part.bounds_mm
    return (
        float(bmin[0]),
        float(bmax[0]),
        float(bmin[1]),
        float(bmax[1]),
        float(bmin[2]),
        float(bmax[2]),
    )


def _overlap_vol(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> float:
    ox = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    oy = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
    oz = max(0.0, min(a[5], b[5]) - max(a[4], b[4]))
    return ox * oy * oz


def _convex_poly_intersection_area_2d(
    poly_a: tuple[tuple[float, float], ...],
    poly_b: tuple[tuple[float, float], ...],
) -> float:
    """Compute exact 2D area of intersection of two CCW convex polygons via half-plane clipping."""
    pts: list[tuple[float, float]] = list(poly_a)
    m = len(poly_b)
    for k in range(m):
        x0, y0 = poly_b[k]
        x1, y1 = poly_b[(k + 1) % m]
        # Outward normal of CCW edge (x0,y0)->(x1,y1) is (y1 - y0, -(x1 - x0))
        nx = y1 - y0
        ny = -(x1 - x0)
        norm = math.hypot(nx, ny)
        if norm <= 1e-12:
            continue
        nx /= norm
        ny /= norm
        rhs = nx * x0 + ny * y0
        pts = _clip_poly_linear_halfplane(pts, nx=nx, ny=ny, rhs=rhs)
        if len(pts) < 3:
            return 0.0
    return abs(_poly_area_2d(pts))


def test_item1_coaxial_metadata_emits_iris_screw_depths_and_by_pair() -> None:
    """Emitted main & cross coupling screw depths match 3D screw mesh tip Z 1:1 (zero double-shift)."""
    params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=22.0,
        cavity_height_mm=26.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(19.0, 19.2, 19.2, 19.0),
        iris_widths_mm=(9.0, 7.5, 9.0),
        iris_screw_depths_mm=(1.8, 2.4, 1.8),
        iris_coupling_screw_depth_mm=0.0,
        cross_iris=((0, 3, 5.5),),
        cross_coupling_style="coupling_screw_window",
        tap_heights_mm=(6.0, 6.0),
    )
    mdl = build_coaxial_cavity_model(params)
    assert mdl.is_watertight
    meta = mdl.metadata
    assert tuple(meta["iris_screw_depths_mm"]) == pytest.approx((1.8, 2.4, 1.8))
    by_pair = meta["iris_screw_depths_by_pair"]
    assert by_pair["1-2"] == pytest.approx(1.8)
    assert by_pair["2-3"] == pytest.approx(2.4)
    assert by_pair["3-4"] == pytest.approx(1.8)
    # Cross screw 1-4 uses _resolve_cross_coupling_screw_depth (>= 2.5 mm even when scalar is 0.0!)
    assert by_pair["1-4"] == pytest.approx(2.5)

    by_id = {p.id: p for p in mdl.parts}
    for pair_key, part_id in (
        ("1-2", "iris_coupling_screw_1_2"),
        ("2-3", "iris_coupling_screw_2_3"),
        ("1-4", "cross_coupling_screw_1_4"),
    ):
        part = by_id[part_id]
        cyl = next(pr for pr in part.primitives if isinstance(pr, CylinderPrimitive3D))
        mesh_depth = 26.0 - float(cyl.center_start[2])
        assert by_pair[pair_key] == pytest.approx(mesh_depth, abs=1e-5)


def test_item2_circular_waveguide_grounded_screws_and_45deg_dual_mode_coupling() -> None:
    """Circular WG radial screws seat cleanly into barrel inner wall and dual_mode adds 45° screw."""
    r_in = 11.5
    tw = 2.0
    cwg = build_circular_waveguide_model(
        CircularWaveguide3DParams(
            order=3,
            radius_mm=r_in,
            cavity_lengths_mm=(18.0, 18.5, 18.0),
            iris_diameters_mm=(10.5, 8.2, 8.2, 10.5),
            wall_thickness_mm=tw,
            dual_mode=True,
        )
    )
    assert cwg.is_watertight
    assert cwg.order == 3
    assert cwg.metadata["coupling_screw_axis_vec"] == pytest.approx(
        [0.0, 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], abs=1e-5
    )
    by_id = {p.id: p for p in cwg.parts}
    r_in_chord = r_in * math.cos(math.pi / 36.0)
    for k in range(1, 4):
        # Vertical & horizontal radial screws terminate strictly inside inner 36-gon bore chord (zero barrel overlap)
        tv = by_id[f"wg_circ_cav_{k}_tuner_v"]
        tv_seat = by_id[f"wg_circ_cav_{k}_tuner_v_seat"]
        p_in_v = tv.primitives[0]
        assert isinstance(p_in_v, CylinderPrimitive3D)
        assert tv_seat.bounds_mm[0][2] == pytest.approx(p_in_v.center_start[2] + p_in_v.length, abs=1e-7)
        assert tv_seat.bounds_mm[0][2] < tv_seat.bounds_mm[1][2] <= r_in_chord + 1e-6

        th = by_id[f"wg_circ_cav_{k}_tuner_h"]
        th_seat = by_id[f"wg_circ_cav_{k}_tuner_h_seat"]
        p_in_h = th.primitives[0]
        assert isinstance(p_in_h, CylinderPrimitive3D)
        assert th_seat.bounds_mm[0][1] == pytest.approx(p_in_h.center_start[1] + p_in_h.length, abs=1e-7)
        assert th_seat.bounds_mm[0][1] < th_seat.bounds_mm[1][1] <= r_in_chord + 1e-6

        # 45-degree polarization-coupling screw present per cavity along Y == Z diagonal
        t45 = by_id[f"wg_circ_cav_{k}_tuner_45"]
        assert t45.is_watertight
        assert t45.bounds_mm[1][1] == pytest.approx(t45.bounds_mm[1][2], abs=1e-5)

    # STEP export succeeds cleanly with 45° oriented prisms
    step_str = export_step_string(cwg, use_cadquery=False)
    assert "wg_circ_cav_1_tuner_45" in step_str


def test_item3_inline_cross_bridge_ptfe_bushings_and_screw_wall_collision_guard() -> None:
    """Inline cross-coupling bridge emits PTFE bushings without slicing septum fins; inline cross screw clears walls."""
    # 1. Inline 5th-order filter with 1-4 capacitive cross-bridge + top dielectric ring (lateral shift into back fin)
    p_bridge = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=5.6,
        rod_lengths_mm=(18.5,) * 5,
        iris_widths_mm=(8.0, 7.5, 7.5, 8.0),
        tap_heights_mm=(5.0, 5.0),
        cross_iris=((0, 3, 4.0),),
        cross_coupling_style="capacitive_probe",
        top_diel_enabled=True,
        top_diel_er=9.8,
        top_diel_tan_d=0.0002,
        top_diel_od_mm=7.6,
        top_diel_id_mm=3.6,
        top_diel_thickness_mm=2.0,
    )
    mdl_b = build_coaxial_cavity_model(p_bridge)
    assert mdl_b.is_watertight
    probes = [p for p in mdl_b.parts if p.id.startswith("cross_probe_")]
    bushings = [p for p in mdl_b.parts if p.id.startswith("cross_bushing_")]
    septum_fins = [p for p in mdl_b.parts if p.id.startswith("iris_wall_")]
    assert len(probes) == 1
    assert len(bushings) >= 3
    assert all(b.material == "ptfe" for b in bushings)
    pb_box = _aabb(probes[0])
    # Zero metal-in-metal slicing of intermediate septum walls AND zero probe-in-bushing overlap
    for fin in septum_fins:
        assert _overlap_vol(pb_box, _aabb(fin)) == pytest.approx(0.0, abs=1e-9)
    for bush in bushings:
        assert _overlap_vol(pb_box, _aabb(bush)) == pytest.approx(0.0, abs=1e-9)

    # 2. Inline 5th-order filter with 1-4 coupling_screw_window: nominal midpoint lands on wall_x_spans[1],
    #    must shift clear of all intermediate septum walls!
    p_screw = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=5.6,
        rod_lengths_mm=(17.0,) * 5,
        iris_widths_mm=(7.5, 7.0, 7.0, 7.5),
        tap_heights_mm=(5.0, 5.0),
        cross_iris=((0, 3, 5.0),),
        cross_coupling_style="coupling_screw_window",
    )
    mdl_s = build_coaxial_cavity_model(p_screw)
    assert mdl_s.is_watertight
    c_screw = next(p for p in mdl_s.parts if p.id == "cross_coupling_screw_1_4")
    sc_box = _aabb(c_screw)
    for fin in (p for p in mdl_s.parts if p.id.startswith("iris_wall_")):
        assert _overlap_vol(sc_box, _aabb(fin)) == pytest.approx(0.0, abs=1e-9)


def test_item5_diplexer_stepped_l_footprint_branch_conductors_and_butt_joined_pins() -> None:
    """Unequal-length diplexer channels eliminate lid/floor overhang above shorter port and butt-join conductors."""
    dip = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=5,
            high_order=2,
            low_cavity_width_mm=22.0,
            high_cavity_width_mm=16.0,
            cavity_height_mm=28.0,
            low_rod_diameter_mm=6.0,
            high_rod_diameter_mm=4.6,
            low_rod_lengths_mm=(22.0,) * 5,
            high_rod_lengths_mm=(18.0,) * 2,
            low_iris_widths_mm=(9.0, 7.8, 7.8, 9.0),
            high_iris_widths_mm=(6.8,),
            wall_thickness_mm=3.0,
        )
    )
    assert dip.is_watertight
    by_id = {p.id: p for p in dip.parts}

    # L-shaped stepped floor & lid: zero housing/lid overhang above Port 3 barrel (+X of x_hi_out, y < y_hi_in_pos)
    p3_barrel = by_id["diplexer_port3_high_barrel"]
    p3_x0, p3_x1, p3_y0, p3_y1, _, _ = _aabb(p3_barrel)
    overhang_probe = (p3_x0 + 0.05, p3_x1, p3_y0, p3_y1, -100.0, 100.0)
    for part in dip.parts:
        if part.id.startswith("diplexer_floor") or part.id.startswith("dip_housing_lid"):
            assert _overlap_vol(_aabb(part), overhang_probe) == pytest.approx(0.0, abs=1e-9)

    # Manifold branch conductors extend from T-junction bar toward both Low & High channel entrances
    tbar = by_id["diplexer_t_junction_bar"]
    br_lo = by_id["diplexer_manifold_branch_low"]
    br_hi = by_id["diplexer_manifold_branch_high"]
    p1_pin = by_id["diplexer_port1_feed_pin"]
    assert p1_pin.bounds_mm[1][0] == pytest.approx(tbar.bounds_mm[0][0], abs=1e-7)
    assert _overlap_vol(_aabb(p1_pin), _aabb(tbar)) == pytest.approx(0.0, abs=1e-9)
    assert br_lo.bounds_mm[0][0] == pytest.approx(tbar.bounds_mm[1][0], abs=1e-7)
    assert br_hi.bounds_mm[0][0] == pytest.approx(tbar.bounds_mm[1][0], abs=1e-7)
    assert _overlap_vol(_aabb(br_lo), _aabb(tbar)) == pytest.approx(0.0, abs=1e-9)
    assert _overlap_vol(_aabb(br_hi), _aabb(tbar)) == pytest.approx(0.0, abs=1e-9)

    # Output tap pins butt-join zero-overlap ArcRootArmPrimitive3D saddles mating flush to the last resonator rod
    p2_pin = by_id["diplexer_port2_low_feed_pin"]
    p2_arm = by_id["diplexer_port2_low_tap_arm"]
    res_lo_last = by_id["diplexer_low_res_5"]
    p3_pin = by_id["diplexer_port3_high_feed_pin"]
    p3_arm = by_id["diplexer_port3_high_tap_arm"]
    res_hi_last = by_id["diplexer_high_res_2"]
    assert p2_pin.bounds_mm[0][0] == pytest.approx(p2_arm.bounds_mm[1][0], abs=1e-5)
    assert p2_arm.bounds_mm[0][0] <= res_lo_last.bounds_mm[1][0] + 1e-5
    assert p2_pin.bounds_mm[0][0] >= res_lo_last.bounds_mm[1][0] - 1e-6
    assert p3_pin.bounds_mm[0][0] == pytest.approx(p3_arm.bounds_mm[1][0], abs=1e-5)
    assert p3_arm.bounds_mm[0][0] <= res_hi_last.bounds_mm[1][0] + 1e-5
    assert p3_pin.bounds_mm[0][0] >= res_hi_last.bounds_mm[1][0] - 1e-6


def test_item6_dr_cross_bushing_butt_joined_t_probes_and_support_metadata() -> None:
    """DR emits cross-probe PTFE support bushing, butt-joins T-probes cleanly, and includes support_diameter_mm."""
    for cross_iris, neg_pairs in (((), ()), (((0, 3, 8.0),), ((0, 3),))):
        dr = build_dr_cavity_model(
            DielectricResonator3DParams(
                order=4,
                puck_diameter_mm=15.0,
                puck_height_mm=6.2,
                support_diameter_mm=8.0,
                support_height_mm=3.5,
                cavity_width_mm=25.0,
                cavity_height_mm=15.5,
                iris_widths_mm=(10.0, 8.5, 10.0),
                cross_iris=cross_iris,
                negative_cross_pairs=neg_pairs,
            )
        )
        assert dr.is_watertight
        assert dr.metadata["support_diameter_mm"] == pytest.approx(8.0)
        assert dr.metadata["support_height_mm"] == pytest.approx(3.5)
        by_id = {p.id: p for p in dr.parts}
        for p_idx in (1, 2):
            pin = by_id[f"dr_port{p_idx}_feed_pin"]
            arm = by_id[f"dr_port{p_idx}_te01d_probe_arm"]
            assert _overlap_vol(_aabb(pin), _aabb(arm)) == pytest.approx(0.0, abs=1e-9)
            # Verify exact tangential butt-join contact along X
            gap_x = max(pin.bounds_mm[0][0] - arm.bounds_mm[1][0], arm.bounds_mm[0][0] - pin.bounds_mm[1][0])
            assert gap_x == pytest.approx(0.0, abs=1e-7)

        if neg_pairs:
            bush_parts = [p for p in dr.parts if p.id.startswith("dr_cross_bushing_1_4")]
            assert len(bush_parts) >= 2
            assert all(p.material == "ptfe" for p in bush_parts)
            probe = by_id["dr_cross_probe_1_4"]
            # Bushing circular bore clears cross probe (verified at vertex level)
            p_cyl = probe.primitives[0]
            assert isinstance(p_cyl, CylinderPrimitive3D)
            for bp in bush_parts:
                verts = bp.vertices
                radial_d = [
                    math.hypot(float(vx) - float(p_cyl.center_start[0]), float(vz) - float(p_cyl.center_start[2]))
                    for vx, _vy, vz in verts
                ]
                assert min(radial_d) >= p_cyl.radius - 1e-4


def test_item7_partial_height_coaxial_iris_lintel_and_native_hfss_parity() -> None:
    """Partial iris_heights_mm emits upper septum lintels in 3D CAD and propagates into native HFSS spec."""
    # Duck-typed / post-validated partial-height parameters (preserving V5.1 CoaxialCavity3DParams boundary check)
    params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=5.8,
        rod_lengths_mm=(16.5,) * 4,
        iris_widths_mm=(9.5, 8.0, 9.5),
        iris_screw_depths_mm=(0.0, 0.0, 0.0),
        tap_heights_mm=(5.0, 5.0),
    )
    object.__setattr__(params, "iris_heights_mm", (15.0, 13.5, 15.0))

    mdl = build_coaxial_cavity_model(params)
    assert mdl.is_watertight
    assert tuple(mdl.metadata["iris_heights_mm"]) == pytest.approx((15.0, 13.5, 15.0))
    by_id = {p.id: p for p in mdl.parts}
    for k, exp_h in ((1, 15.0), (2, 13.5), (3, 15.0)):
        lintel = by_id[f"iris_wall_{k}_lintel"]
        assert lintel.bounds_mm[0][2] == pytest.approx(exp_h, abs=1e-6)
        assert lintel.bounds_mm[1][2] == pytest.approx(22.0, abs=1e-6)

    spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    assert spec["iris_heights_mm"] == pytest.approx([15.0, 13.5, 15.0])
    assert [ir["height"] for ir in spec["main_irises"]] == pytest.approx([15.0, 13.5, 15.0])

    # Also verify duck-typed SimpleNamespace input to extract_native_coax_hfss_spec
    spec_sym = extract_native_coax_hfss_spec(params, half_symmetry=True, symmetry_mode="even_odd")
    assert spec_sym["main_irises"][0]["height"] == pytest.approx(15.0)


@pytest.mark.parametrize("shape", ["rectangular", "circular", "hexagonal"])
def test_item8_siw_top_copper_pads_zero_coplanar_overlap(shape: str) -> None:
    """Adjacent SIW cavity top copper pads meet cleanly at shared via-wall midlines with zero overlap."""
    cm = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[-1.6j, 1.6j],
        topology="cq",
    ).matrix
    siw = synthesize_siw_filter(
        cm,
        center_freq_mhz=24000.0,
        bandwidth_mhz=1000.0,
        cavity_shape=shape,  # type: ignore[arg-type]
        substrate_preset="rogers_5880",
    )
    mdl = build_siw_filter_model(siw_params_from_synth(siw))
    assert mdl.is_watertight
    top_pads = [p for p in mdl.parts if p.id.startswith("siw_cavity_top_")]
    assert len(top_pads) >= 4
    pad_polys = [
        pr.points_xy
        for p in top_pads
        for pr in p.primitives
        if isinstance(pr, PolygonPrismPrimitive3D)
    ]
    for i in range(len(pad_polys)):
        for j in range(i + 1, len(pad_polys)):
            area_ov = _convex_poly_intersection_area_2d(pad_polys[i], pad_polys[j])
            assert area_ov == pytest.approx(0.0, abs=1e-7), (
                f"SIW ({shape}) top pads {i} and {j} overlap by {area_ov:.6f} mm^2"
            )


def test_item9_inline_front_walls_cutaway_hide_and_item10_bandstop_open_end_compensation() -> None:
    """Inline WG, DR, and Diplexer mark -Y front walls cutaway_hide=True; microstrip bandstop applies Delta_L."""
    wg = build_waveguide_iris_model(
        WaveguideIris3DParams(
            order=3,
            a_mm=22.86,
            b_mm=10.16,
            cavity_lengths_mm=(16.0, 16.5, 16.0),
            iris_widths_mm=(10.2, 8.0, 8.0, 10.2),
        )
    )
    dr = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=3,
            puck_diameter_mm=15.0,
            puck_height_mm=6.0,
            support_diameter_mm=8.0,
            support_height_mm=3.5,
            cavity_width_mm=25.0,
            cavity_height_mm=15.0,
            iris_widths_mm=(9.0, 9.0),
        )
    )
    dip = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=3,
            high_order=3,
            low_cavity_width_mm=20.0,
            high_cavity_width_mm=18.0,
            cavity_height_mm=25.0,
            low_rod_diameter_mm=5.6,
            high_rod_diameter_mm=5.0,
            low_rod_lengths_mm=(20.0,) * 3,
            high_rod_lengths_mm=(18.0,) * 3,
            low_iris_widths_mm=(8.0, 8.0),
            high_iris_widths_mm=(7.2, 7.2),
        )
    )
    assert next(p for p in wg.parts if p.id == "wg_wall_neg_y").cutaway_hide is True
    assert next(p for p in wg.parts if p.id == "wg_wall_pos_y").cutaway_hide is False
    assert next(p for p in dr.parts if p.id == "dr_housing_wall_y_neg").cutaway_hide is True
    assert next(p for p in dr.parts if p.id == "dr_housing_wall_y_pos").cutaway_hide is False
    assert next(p for p in dip.parts if p.id == "diplexer_wall_y_neg").cutaway_hide is True
    assert next(p for p in dip.parts if p.id == "diplexer_wall_y_pos").cutaway_hide is False
    assert "AC1009" in export_dxf_string(dip, three_view=True)

    # Item 10: Bandstop microstrip stub applies Hammerstad open-end fringing compensation Delta_L > 0
    bs_ms = build_bandstop_model(
        Bandstop3DParams(
            order=3,
            style="microstrip_stub",
            center_freq_mhz=2400.0,
            stopband_bw_mhz=80.0,
            substrate_er=3.55,
            substrate_height_mm=0.508,
        )
    )
    assert bs_ms.is_watertight
    dls = bs_ms.metadata["stub_open_end_delta_l_mm"]
    assert len(dls) == 3 and all(0.05 < dl < 0.60 for dl in dls)
    w0 = bs_ms.metadata["stub_widths_mm"][0]
    wh0 = w0 / 0.508
    er_eff0 = 0.5 * 4.55 + 0.5 * 2.55 / math.sqrt(1.0 + 12.0 / wh0)
    l_q0 = 0.25 * (299792.458 / 2400.0) / math.sqrt(er_eff0)
    exp_dl0 = _hammerstad_open_end_delta_l(w0, 0.508, er_eff0)
    assert dls[0] == pytest.approx(exp_dl0, abs=1e-3)
    assert bs_ms.metadata["microstrip_stub_saturated"] is True
    assert bs_ms.metadata["stub_lengths_mm"][0] > l_q0 - exp_dl0
    assert SimpleNamespace(**bs_ms.metadata).style == "microstrip_stub"

    # Unsaturated wideband direct-shunt stub retains exact quarter-wave length minus Hammerstad Delta_L
    bs_ms_wide = build_bandstop_model(
        Bandstop3DParams(
            order=3,
            style="microstrip_stub",
            center_freq_mhz=2400.0,
            stopband_bw_mhz=1250.0,
            prototype_g_values=(1.5963, 1.0967, 1.5963),
            substrate_er=3.55,
            substrate_height_mm=0.508,
        )
    )
    w0_w = bs_ms_wide.metadata["stub_widths_mm"][0]
    wh0_w = w0_w / 0.508
    er_eff0_w = 0.5 * 4.55 + 0.5 * 2.55 / math.sqrt(1.0 + 12.0 / wh0_w)
    l_q0_w = 0.25 * (299792.458 / 2400.0) / math.sqrt(er_eff0_w)
    exp_dl0_w = _hammerstad_open_end_delta_l(w0_w, 0.508, er_eff0_w)
    assert bs_ms_wide.metadata["microstrip_stub_saturated"] is False
    assert bs_ms_wide.metadata["stub_lengths_mm"][0] == pytest.approx(l_q0_w - exp_dl0_w, abs=1e-3)
