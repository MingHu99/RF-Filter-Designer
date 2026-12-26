"""Round 4 3D CAD, Exporter & Physical Combline/mmWave Regression Suite (v0.2.0).

Covers all verified backend findings from the Round-4 3D CAD & Exporter audit:
  - P0-1 & P2-2 (`dr_3d.py`):
      * Planar-contact `BoxPrimitive3D` crossbar (`dr_port{1,2}_te01d_probe_arm`) mating flush
        against `dr_port{1,2}_feed_pin` (eliminating the 11.6 um mesh gap & 1D tangent STEP line).
      * Strict puck air-gap clamping (`pin_protrusion + crossbar_x_thickness <= (0.5*cw - r_puck) - min_air_gap`)
        preserving exact 50-Ohm PTFE ratio even at tight `cw=14.8, d_puck=14.0`.
      * mmWave-proportional DR iris margins (`min(0.6, 0.20 * cw)`).
      * Floor-mounted zero-gap PTFE bushing bore seating `dr_cross_probe_{c+1}_{n-c}` with
        `category="iris_wall"` (never levitating, not `"resonator"`).
  - P0-2 & P2-2 (`waveguide_3d.py`):
      * Zero solid interpenetration between `wg_circ_cav_{k}_tuner_{v,h}` / `tuner_{v,h}_seat` / `tuner_45`
        and the un-bored 36-gon barrel `[r_in_chord, r_out]`.
      * Proportional `screw_r` and `screw_pen` when `r_in < 2.5 mm` with near-axis anti-collision caps
        across co-planar `0 deg`, `45 deg`, and `90 deg` tips.
      * `wg_circ_cav_{k}_tuner_45` uses `category="tuning_screw"` so BOM counts `3 * N` tuners on dual-mode.
      * Proportional `min(0.6, 0.20 * lc)` folded-waveguide iris margins.
      * Concave 36-gon saddle top on `wg_circ_cradle_base` conforming to the outer barrel.
  - P0-3 (`diplexer_3d.py`):
      * Zero-overlap `ArcRootArmPrimitive3D` output tap arms (`diplexer_port{2,3}_{low,high}_tap_arm`)
        eliminating feed-pin interpenetration into `diplexer_{low,high}_res_{N}`.
      * Full-span `ArcRootArmPrimitive3D(outward_dir="-x")` on `diplexer_manifold_branch_{low,high}`
        connecting `diplexer_t_junction_bar` directly into `diplexer_{low,high}_res_1`, plus floor-mounted
        PTFE support post `diplexer_t_junction_support`.
      * `port_r <= 0.46 * min(w_lo, w_hi, ch)` and `r_ptfe <= 0.72 * port_r` preventing divider collisions.
  - P0-4 (`bandstop_3d.py`):
      * `metadata["domain_boxes_mm"] = [bus_box, *notch_cavity_boxes]` eliminating 6 exterior parasitic air pockets.
      * Physical combline foreshortening `Z0_cav * tan(beta * rod_l) = 1 / (omega0 * C_top)` with
        wavelength-scaled bounds across `[100 MHz, 180 GHz]` so 2.4 GHz resonates near 2.4 GHz.
  - P1-3 (`primitives_3d.py`):
      * `2e-5 mm` interior-vertex guard in `ArcRootArmPrimitive3D.mesh_points_xy()` and adjacent-vertex
        dedup threshold in `_ensure_ccw_polygon_2d` (above `1e-6` mesh and `1e-5` STEP weld tolerances).
  - P1-4 (`pcb_svg_drawing.py` & `dxf_export.py`):
      * `cpwg_vias_xy_d_mm` passed to `_collect_pcb_drill_table` in `export_planar_siw_svg_string`.
      * Non-coax 3-view DXF invokes port bores, emits `DIMENSIONS`, skips external 6-sided hex locknuts
        when `machining_only=True`, and extracts/renders `top`, `radial_y`, and `radial_45` threaded holes.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
for p in (REPO_ROOT, BACKEND_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.core.dimension import _solve_combline_resonance_mhz, effective_square_cavity_bore_mm  # noqa: E402
from bridge_em.bandstop_3d import Bandstop3DParams, build_bandstop_model  # noqa: E402
from bridge_em.coax_params import Microstrip3DParams  # noqa: E402
from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model  # noqa: E402
from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model  # noqa: E402
from bridge_em.dxf_export import (  # noqa: E402
    _collect_port_bores,
    _collect_threaded_holes,
    export_dxf_string,
)
from bridge_em.geometry_3d import export_step_string  # noqa: E402
from bridge_em.microstrip_3d import build_microstrip_filter_model  # noqa: E402
from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string  # noqa: E402
from bridge_em.primitives_3d import (  # noqa: E402
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    OrientedPrismPrimitive3D,
    _ensure_ccw_polygon_2d,
    _make_part,
)
from bridge_em.waveguide_3d import (  # noqa: E402
    CircularWaveguide3DParams,
    WaveguideIris3DParams,
    build_circular_waveguide_model,
    build_waveguide_iris_model,
)
from bridge_em.waveguide_bom import build_waveguide_bom  # noqa: E402


def _part_map(model: Any) -> dict[str, Any]:
    return {p.id: p for p in model.parts}


def _dxf_entities_on_layer(dxf_text: str, layer_name: str) -> list[str]:
    lines = [ln.strip() for ln in dxf_text.splitlines()]
    entities: list[str] = []
    i = 0
    cur_ent = ""
    while i + 1 < len(lines):
        code, val = lines[i], lines[i + 1]
        if code == "0":
            cur_ent = val
        elif code == "8" and val == layer_name and cur_ent not in ("LAYER", ""):
            entities.append(cur_ent)
        i += 2
    return entities


def _dxf_polyline_vertex_counts_on_layer(dxf_text: str, layer_name: str) -> list[int]:
    lines = [ln.strip() for ln in dxf_text.splitlines()]
    counts: list[int] = []
    i = 0
    in_target_poly = False
    cur_ent = ""
    cur_vertices = 0
    while i + 1 < len(lines):
        code, val = lines[i], lines[i + 1]
        if code == "0":
            if val == "POLYLINE":
                in_target_poly = False
                cur_vertices = 0
                cur_ent = "POLYLINE"
            elif val == "VERTEX" and in_target_poly:
                cur_vertices += 1
                cur_ent = "VERTEX"
            elif val == "SEQEND":
                if in_target_poly:
                    counts.append(cur_vertices)
                in_target_poly = False
                cur_ent = "SEQEND"
            else:
                cur_ent = val
        elif code == "8" and cur_ent == "POLYLINE":
            in_target_poly = val == layer_name
        i += 2
    return counts


def test_p0_1_and_p2_2_dr_planar_probe_contact_puck_clearance_and_bushing() -> None:
    """P0-1 & P2-2: DR feed_pin mates flush on planar BoxPrimitive3D crossbar, clears tight pucks, scales mmWave iris, and seats cross_probe in PTFE bushing."""
    ptfe_50_ratio = math.exp(-50.0 * math.sqrt(2.1) / 59.9584916)

    # 1. Tight wall-to-puck clearance case: cw=14.8, d_puck=14.0 -> radial gap = 0.40 mm
    tight_model = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=2,
            puck_diameter_mm=14.0,
            puck_height_mm=6.0,
            support_diameter_mm=7.0,
            support_height_mm=3.0,
            cavity_width_mm=14.8,
            cavity_height_mm=14.0,
            iris_widths_mm=(5.2,),
        )
    )
    assert tight_model.is_watertight
    pm_tight = _part_map(tight_model)
    puck1 = pm_tight["dr_puck_1"]
    puck2 = pm_tight["dr_puck_2"]

    for port_idx, puck, is_left in ((1, puck1, True), (2, puck2, False)):
        pin = pm_tight[f"dr_port{port_idx}_feed_pin"]
        arm = pm_tight[f"dr_port{port_idx}_te01d_probe_arm"]
        ptfe = pm_tight[f"dr_port{port_idx}_ptfe_insulator"]
        assert len(arm.primitives) == 1 and isinstance(arm.primitives[0], BoxPrimitive3D)
        assert len(pin.primitives) == 1 and isinstance(pin.primitives[0], CylinderPrimitive3D)
        assert len(ptfe.primitives) == 1 and isinstance(ptfe.primitives[0], AnnularCylinderPrimitive3D)
        r_pin = float(pin.primitives[0].radius)
        r_ptfe = float(ptfe.primitives[0].r_outer)
        assert abs((r_pin / r_ptfe) - ptfe_50_ratio) < 1e-3

        pin_bmin, pin_bmax = pin.bounds_mm
        arm_bmin, arm_bmax = arm.bounds_mm
        puck_bmin, puck_bmax = puck.bounds_mm
        # 2D planar contact: pin circular end face rests completely inside flat crossbar X-face (zero gap, zero overlap)
        if is_left:
            assert abs(pin_bmax[0] - arm_bmin[0]) < 1e-6
            assert arm_bmax[0] <= puck_bmin[0] - 0.029
        else:
            assert abs(pin_bmin[0] - arm_bmax[0]) < 1e-6
            assert arm_bmin[0] >= puck_bmax[0] + 0.029
        assert (arm_bmax[1] - arm_bmin[1]) >= 2.0 * r_pin - 1e-6
        assert (arm_bmax[2] - arm_bmin[2]) >= 2.0 * r_pin - 1e-6

    step_tight = export_step_string(tight_model)
    assert "CLOSED_SHELL" in step_tight

    # 2. U-folded 4-pole DR with negative cross-coupling capacitive probe + floor-mounted PTFE bushing
    folded_model = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=4,
            puck_diameter_mm=10.0,
            puck_height_mm=4.6,
            support_diameter_mm=5.2,
            support_height_mm=2.5,
            cavity_width_mm=16.0,
            cavity_height_mm=13.0,
            iris_widths_mm=(6.4, 5.4, 6.4),
            cross_iris=((0, 3, 2.6),),
            negative_cross_pairs=((0, 3),),
        )
    )
    assert folded_model.is_watertight
    pm_fold = _part_map(folded_model)
    probe = pm_fold["dr_cross_probe_1_4"]
    bushing_parts = [p for p in folded_model.parts if p.id.startswith("dr_cross_bushing_1_4")]
    assert len(bushing_parts) >= 2
    assert probe.category == "iris_wall"
    assert all(bp.material == "ptfe" for bp in bushing_parts)
    bush_x0 = min(bp.bounds_mm[0][0] for bp in bushing_parts)
    bush_x1 = max(bp.bounds_mm[1][0] for bp in bushing_parts)
    bush_z0 = min(bp.bounds_mm[0][2] for bp in bushing_parts)
    bush_z1 = max(bp.bounds_mm[1][2] for bp in bushing_parts)
    assert abs(bush_z0 - 0.0) < 1e-6
    # Probe cylinder sits inside bushing's bored panel envelope (zero levitation)
    probe_bmin, probe_bmax = probe.bounds_mm
    assert bush_x0 <= 0.5 * (probe_bmin[0] + probe_bmax[0]) <= bush_x1
    assert bush_z0 <= probe_bmin[2] and probe_bmax[2] <= bush_z1
    # Folded both ports exit at -X side and mate flush onto rectangular crossbars
    for port_idx in (1, 2):
        pin_f = pm_fold[f"dr_port{port_idx}_feed_pin"]
        arm_f = pm_fold[f"dr_port{port_idx}_te01d_probe_arm"]
        assert isinstance(arm_f.primitives[0], BoxPrimitive3D)
        assert abs(pin_f.bounds_mm[1][0] - arm_f.bounds_mm[0][0]) < 1e-6

    # 3. Sub-mm mmWave DR iris proportional margin: cw=1.0 mm -> margin = min(0.6, 0.20*1.0) = 0.20 mm (not collapsed)
    mmw_dr = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=2,
            puck_diameter_mm=0.58,
            puck_height_mm=0.28,
            support_diameter_mm=0.30,
            support_height_mm=0.18,
            cavity_width_mm=1.00,
            cavity_height_mm=0.85,
            iris_widths_mm=(0.68,),
            iris_thickness_mm=0.18,
            wall_thickness_mm=0.35,
        )
    )
    assert mmw_dr.is_watertight
    pm_mmw = _part_map(mmw_dr)
    iris_part = pm_mmw["dr_iris_1_2"]
    iris_open_mm = iris_part.primitives[1].y_min - iris_part.primitives[0].y_max
    assert abs(iris_open_mm - 0.68) < 1e-5


def test_p0_2_and_p2_2_circular_and_folded_waveguide_tuners_bom_and_cradle() -> None:
    """P0-2 & P2-2: Circular WG tuners never penetrate barrel wall, scale for r_in<2.5mm without tip collision, count 3*N in BOM, and rest on concave saddle."""
    r_in = 11.5
    tw = 2.0
    r_out = r_in + tw
    r_in_chord = r_in * math.cos(math.pi / 36.0)
    r_in_chord_45 = r_in * math.cos(math.pi / 72.0)

    cwg_dual = build_circular_waveguide_model(
        CircularWaveguide3DParams(
            order=3,
            radius_mm=r_in,
            cavity_lengths_mm=(26.0, 27.5, 26.0),
            iris_diameters_mm=(9.2, 7.6, 7.6, 9.2),
            wall_thickness_mm=tw,
            dual_mode=True,
        )
    )
    assert cwg_dual.is_watertight
    pm_dual = _part_map(cwg_dual)

    for k in range(1, 4):
        tv = pm_dual[f"wg_circ_cav_{k}_tuner_v"]
        tv_seat = pm_dual[f"wg_circ_cav_{k}_tuner_v_seat"]
        th = pm_dual[f"wg_circ_cav_{k}_tuner_h"]
        th_seat = pm_dual[f"wg_circ_cav_{k}_tuner_h_seat"]
        t45 = pm_dual[f"wg_circ_cav_{k}_tuner_45"]
        assert t45.category == "tuning_screw"

        # Seat collars terminate strictly at inner bore chord (<= r_in_chord)
        assert tv_seat.bounds_mm[1][2] <= r_in_chord + 1e-6
        assert th_seat.bounds_mm[1][1] <= r_in_chord + 1e-6

        # Every primitive of tuner_v (+Z) and tuner_h (+Y) lies completely outside (r_in_chord, r_out)
        for prim in tv.primitives:
            b0, b1 = prim.bounds_mm
            assert b1[2] <= r_in_chord + 1e-6 or b0[2] >= r_out - 1e-6
        for prim in th.primitives:
            b0, b1 = prim.bounds_mm
            assert b1[1] <= r_in_chord + 1e-6 or b0[1] >= r_out - 1e-6

        # Diagonal 45-deg primitives projected onto u45 = (y + z) / sqrt(2) lie outside (r_in_chord_45, r_out)
        inv_s2 = 1.0 / math.sqrt(2.0)
        for prim in t45.primitives:
            assert isinstance(prim, OrientedPrismPrimitive3D)
            oy, oz = prim.origin[1], prim.origin[2]
            u_vals = [((oy + u) + (oz + v)) * inv_s2 for (u, v) in prim.points_uv]
            assert max(u_vals) <= r_in_chord_45 + 1e-6 or min(u_vals) >= r_out - 1e-6

    # BOM counts 3*N = 9 tuners on dual-mode and N = 3 on single-mode
    bom_dual = build_waveguide_bom(cwg_dual, {"order": 3, "dual_mode": True})
    assert bom_dual["tuner_count"] == 9
    cwg_single = build_circular_waveguide_model(
        CircularWaveguide3DParams(
            order=3,
            radius_mm=r_in,
            cavity_lengths_mm=(26.0, 27.5, 26.0),
            iris_diameters_mm=(9.2, 7.6, 7.6, 9.2),
            wall_thickness_mm=tw,
            dual_mode=False,
        )
    )
    assert build_waveguide_bom(cwg_single, {"order": 3, "dual_mode": False})["tuner_count"] == 3

    # Cradle base has concave 36-gon saddle rising above -r_out on the flanks without penetrating the barrel
    cradle = pm_dual["wg_circ_cradle_base"]
    assert cradle.bounds_mm[1][2] > -r_out + 0.5
    assert isinstance(cradle.primitives[0], OrientedPrismPrimitive3D)
    c_oy, c_oz = cradle.primitives[0].origin[1], cradle.primitives[0].origin[2]
    for u, v in cradle.primitives[0].points_uv:
        vy, vz = c_oy + u, c_oz + v
        if vz > -r_out + 1e-5:
            assert math.hypot(vy, vz) >= r_out * math.cos(math.pi / 36.0) - 1e-4

    # Sub-mm W/D-band circular WG (r_in = 0.75 < 2.5 mm): proportional screw_r/screw_pen & zero tip collision
    cwg_mmw = build_circular_waveguide_model(
        CircularWaveguide3DParams(
            order=2,
            radius_mm=0.75,
            cavity_lengths_mm=(1.60, 1.60),
            iris_diameters_mm=(0.56, 0.44, 0.56),
            iris_thickness_mm=0.15,
            wall_thickness_mm=0.45,
            port_stub_length_mm=0.80,
            dual_mode=True,
        )
    )
    assert cwg_mmw.is_watertight
    pm_cwg_mmw = _part_map(cwg_mmw)
    tv_m = pm_cwg_mmw["wg_circ_cav_1_tuner_v"]
    th_m = pm_cwg_mmw["wg_circ_cav_1_tuner_h"]
    t45_m = pm_cwg_mmw["wg_circ_cav_1_tuner_45"]
    inner_cyl_v = min(
        (p for p in tv_m.primitives if isinstance(p, CylinderPrimitive3D)),
        key=lambda p: p.center_start[2],
    )
    screw_r_mmw = float(inner_cyl_v.radius)
    assert screw_r_mmw < 0.25  # Scaled below old hardcoded 0.30 mm floor
    z_tip_v = float(tv_m.bounds_mm[0][2])
    y_tip_h = float(th_m.bounds_mm[0][1])
    assert z_tip_v >= math.sqrt(2.0) * screw_r_mmw + 0.015
    assert y_tip_h >= math.sqrt(2.0) * screw_r_mmw + 0.015
    # Verify 45-deg prism stays completely clear of +Z and +Y cylinder envelopes in YZ
    t45_inner = min(
        (p for p in t45_m.primitives if isinstance(p, OrientedPrismPrimitive3D)),
        key=lambda p: min((p.origin[1] + u) + (p.origin[2] + v) for (u, v) in p.points_uv),
    )
    for u, v in t45_inner.points_uv:
        vy = t45_inner.origin[1] + u
        vz = t45_inner.origin[2] + v
        # Distance from +Z screw axis (y=0, z >= z_tip_v) and +Y screw axis (z=0, y >= y_tip_h)
        dz_clamped = max(z_tip_v, vz)
        assert math.hypot(vy, vz - dz_clamped) > screw_r_mmw + 0.01
        dy_clamped = max(y_tip_h, vy)
        assert math.hypot(vy - dy_clamped, vz) > screw_r_mmw + 0.01

    # U-folded mmWave rectangular WG proportional iris clamp: lc=1.2 mm -> min(0.6, 0.20*1.2)=0.24 mm margin
    wg_fold_mmw = build_waveguide_iris_model(
        WaveguideIris3DParams(
            order=4,
            a_mm=1.65,
            b_mm=0.825,
            cavity_lengths_mm=(1.20, 1.20, 1.20, 1.20),
            iris_widths_mm=(0.95, 0.80, 0.88, 0.80, 0.95),
            iris_thickness_mm=0.16,
            wall_thickness_mm=0.40,
            port_stub_length_mm=0.80,
            cross_iris=((0, 3, 0.90),),
        )
    )
    assert wg_fold_mmw.is_watertight
    pm_wgf = _part_map(wg_fold_mmw)
    turn_part = pm_wgf["wg_turnaround_iris_2_3"]
    turn_open = turn_part.primitives[1].x_min - turn_part.primitives[0].x_max
    assert abs(turn_open - 0.88) < 1e-5  # Not crushed down to old lc - 0.6 = 0.60 mm!


def test_p0_3_diplexer_manifold_tap_saddles_support_post_and_port_clamping() -> None:
    """P0-3: Diplexer output & manifold tap arms mate cleanly via ArcRootArmPrimitive3D, T-bar has PTFE support, and stepped mmWave ports clear divider."""
    dip = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=4,
            high_order=2,
            low_cavity_width_mm=20.0,
            high_cavity_width_mm=16.0,
            cavity_height_mm=22.0,
            low_rod_diameter_mm=6.0,
            high_rod_diameter_mm=5.0,
            low_rod_lengths_mm=(17.5, 17.8, 17.8, 17.5),
            high_rod_lengths_mm=(14.6, 14.4),
            low_iris_widths_mm=(9.0, 7.6, 9.0),
            high_iris_widths_mm=(7.2,),
        )
    )
    assert dip.is_watertight
    pm = _part_map(dip)

    # 1. PTFE support pillar under diplexer_t_junction_bar
    tbar = pm["diplexer_t_junction_bar"]
    tsup = pm["diplexer_t_junction_support"]
    assert tsup.material == "ptfe"
    assert abs(tsup.bounds_mm[0][2] - 0.0) < 1e-6
    assert abs(tsup.bounds_mm[1][2] - tbar.bounds_mm[0][2]) < 1e-6

    # 2. Manifold branches bridge continuously from t_junction_bar into low_res_1 / high_res_1
    for tag, res1_id in (("low", "diplexer_low_res_1"), ("high", "diplexer_high_res_1")):
        br = pm[f"diplexer_manifold_branch_{tag}"]
        res1 = pm[res1_id]
        assert len(br.primitives) == 1 and isinstance(br.primitives[0], ArcRootArmPrimitive3D)
        arm_prim = br.primitives[0]
        assert arm_prim.outward_dir == "-x"
        assert abs(br.bounds_mm[0][0] - tbar.bounds_mm[1][0]) < 1e-6
        # Reaches all the way onto res_1 outer cylinder (no 7-9 mm floating gap)
        assert br.bounds_mm[1][0] > res1.bounds_mm[0][0] + 1e-3

    # 3. Output ports 2 & 3 use ArcRootArmPrimitive3D(+x) tap arms with zero feed-pin penetration into res_N
    for p_idx, tag, resn_id in (
        (2, "low", "diplexer_low_res_4"),
        (3, "high", "diplexer_high_res_2"),
    ):
        tap_arm = pm[f"diplexer_port{p_idx}_{tag}_tap_arm"]
        feed_pin = pm[f"diplexer_port{p_idx}_{tag}_feed_pin"]
        res_n = pm[resn_id]
        assert len(tap_arm.primitives) == 1 and isinstance(tap_arm.primitives[0], ArcRootArmPrimitive3D)
        assert tap_arm.primitives[0].outward_dir == "+x"
        # Feed pin butt-joins at tap_arm outer face, strictly outside res_N cylinder
        assert abs(feed_pin.bounds_mm[0][0] - tap_arm.bounds_mm[1][0]) < 1e-6
        assert feed_pin.bounds_mm[0][0] >= res_n.bounds_mm[1][0] + 0.05

    assert "CLOSED_SHELL" in export_step_string(dip)

    # 4. Narrow/mmWave stepped-order diplexer: port_r <= 0.46*min(w_lo, w_hi, ch) & r_ptfe <= 0.72*port_r, zero divider collision
    dip_mmw = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=4,
            high_order=2,
            low_cavity_width_mm=1.6,
            high_cavity_width_mm=1.0,
            cavity_height_mm=1.8,
            low_rod_diameter_mm=0.50,
            high_rod_diameter_mm=0.32,
            low_rod_lengths_mm=(1.3, 1.32, 1.32, 1.3),
            high_rod_lengths_mm=(1.05, 1.04),
            low_iris_widths_mm=(0.72, 0.60, 0.72),
            high_iris_widths_mm=(0.46,),
            wall_thickness_mm=0.8,
            iris_thickness_mm=0.4,
            manifold_length_mm=3.6,
        )
    )
    assert dip_mmw.is_watertight
    pm_mmw = _part_map(dip_mmw)
    divider = pm_mmw["diplexer_wall_divider"]
    div_bmin, div_bmax = divider.bounds_mm
    min_chan = min(1.6, 1.0, 1.8)
    for p_idx, tag, ptfe_id in (
        (1, "common", "diplexer_port1_ptfe_insulator"),
        (2, "low", "diplexer_port2_low_ptfe_insulator"),
        (3, "high", "diplexer_port3_high_ptfe_insulator"),
    ):
        barrel = pm_mmw[f"diplexer_port{p_idx}_{tag}_barrel"]
        ptfe = pm_mmw[ptfe_id]
        port_r = float(barrel.primitives[0].r_outer)
        r_ptfe = float(ptfe.primitives[0].r_outer)
        assert port_r <= 0.46 * min_chan + 1e-6
        assert r_ptfe <= 0.72 * port_r + 1e-6
        if p_idx == 3:
            # Short high-band Port 3 barrel sits adjacent in X to the extended divider: Y must not overlap!
            b_min, b_max = barrel.bounds_mm
            x_overlaps = min(b_max[0], div_bmax[0]) > max(b_min[0], div_bmin[0]) + 1e-6
            if x_overlaps:
                assert b_max[1] <= div_bmin[1] + 1e-6


def test_p0_4_bandstop_domain_boxes_and_combline_foreshortening_100mhz_to_180ghz() -> None:
    """P0-4: Coax notch bandstop emits exact RF domain_boxes_mm, resonates near 2.4 GHz, and scales cleanly across [100 MHz, 180 GHz]."""
    bs_2g4 = build_bandstop_model(
        Bandstop3DParams(
            order=3,
            style="coax_notch",
            center_freq_mhz=2400.0,
            stopband_bw_mhz=120.0,
        )
    )
    assert bs_2g4.is_watertight
    meta = bs_2g4.metadata

    # 1. Exact interior domain_boxes_mm: 1 through-bus + 3 notch cavities = 4 boxes (no 6 exterior air chambers)
    dboxes = meta["domain_boxes_mm"]
    assert len(dboxes) == 4
    bus_box = dboxes[0]
    cav_boxes = dboxes[1:]
    sum_vol = 0.0
    for x0, y0, z0, x1, y1, z1 in dboxes:
        vol = (x1 - x0) * (y1 - y0) * (z1 - z0)
        assert vol > 0.0
        sum_vol += vol
    # Each notch cavity overlaps the bus domain across the coupling iris septum so Gmsh BooleanUnion fuses into 1 volume
    bx0, by0, _bz0, bx1, by1, _bz1 = bus_box
    for cx0, cy0, _cz0, cx1, cy1, _cz1 in cav_boxes:
        assert min(cy1, by1) > max(cy0, by0) + 0.1
        assert cx0 >= bx0 and cx1 <= bx1
    env_x0 = min(b[0] for b in dboxes)
    env_x1 = max(b[3] for b in dboxes)
    env_y0 = min(b[1] for b in dboxes)
    env_y1 = max(b[4] for b in dboxes)
    env_z0 = min(b[2] for b in dboxes)
    env_z1 = max(b[5] for b in dboxes)
    bounding_prism_vol = (env_x1 - env_x0) * (env_y1 - env_y0) * (env_z1 - env_z0)
    assert sum_vol < 0.72 * bounding_prism_vol

    # 2. Verify physical combline foreshortening at 2400 MHz via canonical _solve_combline_resonance_mhz
    cav_w = float(meta["cavity_width_mm"])
    cav_h = float(meta["cavity_height_mm"])
    rod_d = float(meta["rod_diameter_mm"])
    rod_l = float(meta["rod_length_mm"])
    screw_depth = float(meta["tuning_screw_depths_mm"][0])
    pm_2g4 = _part_map(bs_2g4)
    screw_cyls = [
        p for p in pm_2g4["bs_tuning_screw_1"].primitives if isinstance(p, CylinderPrimitive3D)
    ]
    screw_d = 2.0 * float(screw_cyls[0].radius)
    eff_b = effective_square_cavity_bore_mm(cav_w, "square", 0.0)
    z0_cav = (376.730313668 / (2.0 * math.pi)) * math.log(eff_b / rod_d)
    f_res_mhz, _ = _solve_combline_resonance_mhz(
        rod_length_mm=rod_l,
        inner_diameter_mm=rod_d,
        z0_tem_ohm=z0_cav,
        gap_mm=cav_h - rod_l,
        er=1.0,
        outer_diameter_mm=eff_b,
        tuning_screw_diameter_mm=screw_d,
        tuning_screw_depth_mm=screw_depth,
        cavity_width_mm=cav_w,
    )
    assert abs(f_res_mhz - 2400.0) < 35.0  # Resonates right at 2.40 GHz (old 0.78*cav_h was ~3.45 GHz!)

    # 3. Wavelength-scaled monotonic scaling without freezing across [100 MHz, 180 GHz]
    freqs = (100.0, 2400.0, 28_000.0, 180_000.0)
    rod_lengths: list[float] = []
    cav_widths: list[float] = []
    for f_mhz in freqs:
        m_f = build_bandstop_model(
            Bandstop3DParams(
                order=3,
                style="coax_notch",
                center_freq_mhz=f_mhz,
                stopband_bw_mhz=0.05 * f_mhz,
            )
        )
        assert m_f.is_watertight
        assert len(m_f.metadata["domain_boxes_mm"]) == 4
        rod_lengths.append(float(m_f.metadata["rod_length_mm"]))
        cav_widths.append(float(m_f.metadata["cavity_width_mm"]))

    assert rod_lengths[0] > 500.0  # 100 MHz UHF quarter-wave ~700 mm
    assert rod_lengths[-1] < 0.50  # 180 GHz G-band sub-mm rod
    for idx in range(len(freqs) - 1):
        assert rod_lengths[idx] > rod_lengths[idx + 1] * 4.0
        assert cav_widths[idx] > cav_widths[idx + 1] * 4.0


def test_p1_3_arc_root_arm_and_ccw_polygon_20um_vertex_dedup_guard() -> None:
    """P1-3: 2e-5 mm guard in _ensure_ccw_polygon_2d & ArcRootArmPrimitive3D eliminates near-coincident ring vertices."""
    # 1. _ensure_ccw_polygon_2d deduplicates adjacent vertices within 8e-6 mm (< 2e-5 mm, > 1e-6 / 1e-5 weld eps)
    raw_poly = [
        (0.0, 0.0),
        (4.0, 0.0),
        (4.0, 8e-6),
        (4.0, 3.0),
        (5e-6, 3.0),
        (0.0, 3.0),
    ]
    cleaned = _ensure_ccw_polygon_2d(raw_poly)
    assert len(cleaned) == 4
    for i in range(len(cleaned)):
        x0, y0 = cleaned[i]
        x1, y1 = cleaned[(i + 1) % len(cleaned)]
        assert math.hypot(x1 - x0, y1 - y0) > 2e-5

    # 2. ArcRootArmPrimitive3D with half_width within +/-1.5e-5 mm of a post polygon vertex Y
    r_post = 3.0
    n_seg = 20
    y_ring_vtx = r_post * math.sin(2.0 * math.pi / n_seg)
    for delta in (-1.5e-5, -5e-6, 0.0, 5e-6, 1.5e-5):
        for out_dir in ("+x", "-x", "+y", "-y"):
            arm = ArcRootArmPrimitive3D(
                cx=0.0,
                cy=0.0,
                r_post=r_post,
                u_outer=6.5,
                half_width=y_ring_vtx + delta,
                z_min=2.0,
                z_max=4.0,
                outward_dir=out_dir,  # type: ignore[arg-type]
                post_segments=n_seg,
            )
            pts = _ensure_ccw_polygon_2d(arm.mesh_points_xy())
            for i in range(len(pts)):
                p0 = pts[i]
                p1 = pts[(i + 1) % len(pts)]
                assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 2e-5

            part = _make_part(
                part_id=f"test_arm_{out_dir}",
                name="Test Arm",
                category="port",
                material="silver",
                color="#cbd5e1",
                primitives=(arm,),
            )
            assert part.is_watertight


def test_p1_4_pcb_svg_cpwg_drill_table_and_non_coax_3view_dxf_completeness() -> None:
    """P1-4: PCB SVG includes CPWG vias in Excellon drill table; 3-view DXF emits dimensions, non-coax port bores, dual-mode radial holes, and skips hex nuts."""
    # 1. PCB SVG blueprint includes CPWG stitching vias in Excellon drill summary table
    ms_cpwg = build_microstrip_filter_model(
        Microstrip3DParams(
            order=3,
            style="hairpin",
            strip_widths_mm=(0.45, 0.45, 0.45),
            strip_lengths_mm=(12.0, 12.2, 12.0),
            gaps_mm=(0.25, 0.25),
            feed_width_mm=0.55,
            feed_length_mm=4.0,
            substrate_height_mm=0.508,
        )
    )
    assert any(p.id.startswith("cpwg_stitch_via_") for p in ms_cpwg.parts)
    svg_text = export_planar_siw_svg_string(ms_cpwg)
    assert "CPWG 端口接地缝合过孔" in svg_text

    # 2. Build all 5 _NON_COAX_3D_CAVITY_KINDS and verify 3-view GB/T DXF completeness
    wg_rect = build_waveguide_iris_model(
        WaveguideIris3DParams(
            order=3,
            a_mm=22.86,
            b_mm=10.16,
            cavity_lengths_mm=(18.5, 19.2, 18.5),
            iris_widths_mm=(11.2, 8.6, 8.6, 11.2),
        )
    )
    wg_circ = build_circular_waveguide_model(
        CircularWaveguide3DParams(
            order=3,
            radius_mm=11.5,
            cavity_lengths_mm=(26.0, 27.0, 26.0),
            iris_diameters_mm=(9.2, 7.6, 7.6, 9.2),
            dual_mode=True,
        )
    )
    dr_mdl = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=3,
            puck_diameter_mm=10.0,
            puck_height_mm=4.5,
            support_diameter_mm=5.0,
            support_height_mm=2.5,
            cavity_width_mm=16.0,
            cavity_height_mm=13.0,
            iris_widths_mm=(6.2, 6.2),
        )
    )
    dip_mdl = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=3,
            high_order=2,
            low_cavity_width_mm=18.0,
            high_cavity_width_mm=15.0,
            cavity_height_mm=20.0,
            low_rod_diameter_mm=5.4,
            high_rod_diameter_mm=4.5,
            low_rod_lengths_mm=(15.5, 15.8, 15.5),
            high_rod_lengths_mm=(13.2, 13.0),
            low_iris_widths_mm=(8.0, 8.0),
            high_iris_widths_mm=(6.8,),
        )
    )
    bs_mdl = build_bandstop_model(
        Bandstop3DParams(
            order=3,
            style="coax_notch",
            center_freq_mhz=2400.0,
            stopband_bw_mhz=120.0,
        )
    )

    # Dual-mode circular WG extracts 3*N = 9 threaded holes (top + radial_y + radial_45)
    cwg_holes = _collect_threaded_holes(wg_circ)
    assert len(cwg_holes) == 9
    assert {h["face"] for h in cwg_holes} == {"top", "radial_y", "radial_45"}

    for mdl in (wg_rect, wg_circ, dr_mdl, dip_mdl, bs_mdl):
        dxf_3v = export_dxf_string(mdl, three_view=True)
        # DIMENSIONS layer populated for every _NON_COAX_3D_CAVITY_KINDS
        dim_ents = _dxf_entities_on_layer(dxf_3v, "DIMENSIONS")
        assert len(dim_ents) >= 6, f"Expected DIMENSIONS entities for {mdl.filter_kind}"

        # External 6-sided hex locknut polygons skipped on main machining TUNING_SCREWS layer
        poly_vcounts = _dxf_polyline_vertex_counts_on_layer(dxf_3v, "TUNING_SCREWS")
        assert 6 not in poly_vcounts, f"6-vertex hex locknut leaked onto TUNING_SCREWS for {mdl.filter_kind}"

        # Coaxial-port non-coax families populate _collect_port_bores and PORTS layer
        if mdl.filter_kind in ("dielectric_resonator", "diplexer_manifold", "bandstop_notch"):
            bores = _collect_port_bores(
                mdl,
                mdl.bounding_box_mm[0],
                mdl.bounding_box_mm[1],
                {"x_neg": 3.0, "x_pos": 3.0, "y_neg": 3.0, "y_pos": 3.0},
            )
            assert len(bores) >= 2
            port_ents = _dxf_entities_on_layer(dxf_3v, "PORTS")
            assert len(port_ents) >= 4

    # Dual-mode circular WG 3-view DXF renders GB/T 4459.1 THREAD_MINOR crest arcs/lines & diagonal POLYLINE
    dxf_cwg = export_dxf_string(wg_circ, three_view=True)
    assert len(_dxf_entities_on_layer(dxf_cwg, "THREAD_MINOR")) >= 9
    assert "POLYLINE" in _dxf_entities_on_layer(dxf_cwg, "TUNING_SCREWS")
