"""Round 3 Track A 3D CAD, STEP/DXF Export, and Planar/Coax/mmWave Regression Suite (v0.2.0).

Covers all approved backend fixes from the Round-3 3D CAD audit:
  - P0-1: Edge-coupled `coupled_line` (`N+1` section) horizontal lead-in steps (`dx_lead`) prevent wide 50-Ohm
          `port_in` / `port_out` traces from overlapping `resonator_1` / `resonator_n`.
  - P0-2: `_planar_ring_loop_poly` / `_build_spiral_lc_microstrip` horizontal series lead necks (`l_lead`) at `y=0`
          prevent square/octagonal ring-loop vertical legs from shorting into wide `shunt_cap_pad_*` or `port_*`.
  - P0-3: mmWave (`< 5 mm`, down to `w=0.8 mm, h=0.61 mm`) capacitive cross-probe proportional scaling (`r_probe`,
          `z_margin`, PTFE bushing clearance, and `_append_panel_with_circular_holes` edge guard) so
          `r_bore_wall > r_probe_hole > r_probe` and hole centers stay aligned with `z_probe`.
  - P0-4: Upright `tuning_screw_*`, `*_coupling_screw_*`, and inverted `tuning_screw_*` shafts split into lower
          and upper `CylinderPrimitive3D` segments around the hex locknut (zero STEP AP214 solid overlap).
  - P1-1: `model_factory.py` defaults `coupled_line` (`feed_mode='coupled'`) arrays to `N+1`, and
          `_build_coupled_line_microstrip` `else:` branch synthesizes coupled I/O arms across `gaps[0]`/`gaps[-1]`.
  - P1-2: `microstrip_3d.py` and `siw_3d.py` emit 3D `cpwg_gnd_pad_*`, `cpwg_pin_taper_*`, and `cpwg_stitch_via_*`,
          while `gerber_export.py` deduplicates `.gtl` regions and `.drl` Excellon drill hits.
  - P1-3: Open-loop `tap_lim` subtracts `mc = miter_cut_mm`; coupled-hairpin floors `arm_l_in` / `arm_l_out` at
          `max(0.72 * arm_h, feed_w + 0.15)`; `Microstrip3DParams.io_coupled_gap_out_mm` forwarded from synth.
  - P1-5: Per-corner (`nw`, `ne`, `sw`, `se`) iris interval tracking in Cul-de-Sac and Cascaded Triplet + circular
          wedge `a_h`/`a_v` up to `R` (no wedge emitted when opening reaches `>= R`).
  - P1-6: Cul-de-Sac quartet Y-wall probe uses `_post_radius_at_z(..., axis='y')`; Cascaded Triplet `triplet_y_walls`
          honors `neg_pairs`; Box-Grid applies mmWave-scaled upright/inverted `tap_in`/`tap_out` clamping.
  - P1-7: `cutaway_hide=True` on Cul-de-Sac `housing_wing_front_left/right`, folded `dr_housing_wall_y_neg`, and
          `-Y`-side bandstop `coax_notch` walls.
  - P1-8 & P2-1: `OrientedPrismPrimitive3D(axis='x')` polyline projection in `_project_primitive_yz`; non-coax
          `TUNING_SCREWS` layer populated across `waveguide_*`, `dielectric_resonator`, `diplexer_manifold`, and
          `bandstop_notch`; `_collect_inverted_indices` checks `inverted_posts`; `export_dxf_string(..., three_view=False)`
          routes planar/SIW models to `export_planar_siw_dxf_string`.
  - P1-10: SIW cross-slot part IDs encode exact resonator pair `siw_cross_slot_{a}_{b}`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.siw_synth import synthesize_siw_filter  # noqa: E402
from app.core.synth import synthesize_coupling_matrix  # noqa: E402
from bridge_em.bandstop_3d import Bandstop3DParams, build_bandstop_model  # noqa: E402
from bridge_em.coax_params import CoaxialCavity3DParams, Microstrip3DParams  # noqa: E402
from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model  # noqa: E402
from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model  # noqa: E402
from bridge_em.dxf_export import (  # noqa: E402
    _collect_inverted_indices,
    _collect_port_bores,
    _collect_threaded_holes,
    export_dxf_string,
)
from bridge_em.geometry_3d import build_coaxial_cavity_model, export_step_string  # noqa: E402
from bridge_em.gerber_export import export_pcb_gerber_bundle  # noqa: E402
from bridge_em.microstrip_3d import (  # noqa: E402
    build_microstrip_filter_model,
    microstrip_params_from_synth,
)
from bridge_em.model_factory import build_model_from_payload  # noqa: E402
from bridge_em.primitives_3d import (  # noqa: E402
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    OrientedPrismPrimitive3D,
    PolygonPrismPrimitive3D,
    _make_part,
)
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth  # noqa: E402
from bridge_em.waveguide_3d import (  # noqa: E402
    CircularWaveguide3DParams,
    WaveguideIris3DParams,
    build_circular_waveguide_model,
    build_waveguide_iris_model,
)


def _xy_bbox(part: Any) -> tuple[float, float, float, float]:
    bmin, bmax = part.bounds_mm
    return (float(bmin[0]), float(bmin[1]), float(bmax[0]), float(bmax[1]))


def _xy_boxes_clearance(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return math.hypot(dx, dy)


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


def test_p0_1_and_p1_1_coupled_line_lead_step_and_factory_defaults() -> None:
    """P0-1 & P1-1: Wide 50-Ohm feeds never overlap resonator_1/resonator_n; factory & N-section fallback build coupled arms."""
    # P0-1: feed_w = 2.4 >> widths[0] + 2*gaps[0] = 0.40 + 0.30 = 0.70
    params = Microstrip3DParams(
        order=3,
        style="coupled_line",
        strip_widths_mm=(0.40, 0.52, 0.52, 0.40),
        strip_lengths_mm=(7.5, 7.8, 7.8, 7.5),
        gaps_mm=(0.15, 0.28, 0.28, 0.15),
        feed_width_mm=2.40,
        feed_length_mm=3.5,
        feed_mode="coupled",
    )
    model = build_microstrip_filter_model(params)
    assert model.is_watertight
    by_id = {p.id: p for p in model.parts}
    p_in_bb = _xy_bbox(by_id["port_in"])
    p_out_bb = _xy_bbox(by_id["port_out"])
    r1_bb = _xy_bbox(by_id["resonator_1"])
    r3_bb = _xy_bbox(by_id["resonator_3"])
    assert _xy_boxes_clearance(p_in_bb, r1_bb) >= 0.35 - 1e-5
    assert _xy_boxes_clearance(p_out_bb, r3_bb) >= 0.35 - 1e-5

    # P1-1a: model_factory defaults coupled_line (coupled mode) arrays to N+1 sections
    fac_model = build_model_from_payload({"filter_kind": "microstrip_coupled_line", "order": 4, "feed_width_mm": 1.8})
    fac_ids = {p.id for p in fac_model.parts}
    assert {"coupled_arm_in", "coupled_arm_out", "resonator_1", "resonator_4"}.issubset(fac_ids)
    fac_by_id = {p.id: p for p in fac_model.parts}
    assert _xy_boxes_clearance(_xy_bbox(fac_by_id["port_in"]), _xy_bbox(fac_by_id["resonator_1"])) >= 0.35 - 1e-5

    # P1-1b: Direct N-section fallback synthesizes I/O coupled arms across gaps[0]/gaps[-1] instead of shorting
    fallback_params = Microstrip3DParams(
        order=3,
        style="coupled_line",
        strip_widths_mm=(0.55, 0.60, 0.55),
        strip_lengths_mm=(10.0, 10.2, 10.0),
        gaps_mm=(0.20, 0.24),
        feed_width_mm=1.60,
        feed_length_mm=3.0,
        feed_mode="coupled",
        io_coupled_gap_mm=0.16,
        io_coupled_gap_out_mm=0.22,
    )
    fb_model = build_microstrip_filter_model(fallback_params)
    fb_by_id = {p.id: p for p in fb_model.parts}
    assert "coupled_arm_in" in fb_by_id and "coupled_arm_out" in fb_by_id
    assert _xy_boxes_clearance(_xy_bbox(fb_by_id["coupled_arm_in"]), _xy_bbox(fb_by_id["resonator_1"])) >= 0.16 - 1e-5
    assert _xy_boxes_clearance(_xy_bbox(fb_by_id["coupled_arm_out"]), _xy_bbox(fb_by_id["resonator_3"])) >= 0.22 - 1e-5
    assert _xy_boxes_clearance(_xy_bbox(fb_by_id["port_in"]), _xy_bbox(fb_by_id["resonator_1"])) >= 0.35 - 1e-5
    assert _xy_boxes_clearance(_xy_bbox(fb_by_id["port_out"]), _xy_bbox(fb_by_id["resonator_3"])) >= 0.35 - 1e-5


def test_p0_2_spiral_lc_ring_loop_series_leads_prevent_cap_and_port_shorts() -> None:
    """P0-2: Square & octagonal ring-loop inductors include narrow y=0 horizontal leads clearing wide cap/port pads."""
    for shape in ("square", "octagonal"):
        params = Microstrip3DParams(
            order=3,
            style="spiral_lc",
            spiral_shape=shape,  # type: ignore[arg-type]
            strip_widths_mm=(0.22, 4.80, 0.22),
            strip_lengths_mm=(2.80, 2.40, 2.80),
            gaps_mm=(),
            feed_width_mm=2.20,
            feed_length_mm=3.2,
            stages=(
                {"role": "loop_inductor", "shape": shape},
                {"role": "capacitor"},
                {"role": "loop_inductor", "shape": shape},
            ),
        )
        model = build_microstrip_filter_model(params)
        assert model.is_watertight
        by_id = {p.id: p for p in model.parts}
        cap_bb = _xy_bbox(by_id["shunt_cap_pad_2"])
        p1_bb = _xy_bbox(by_id["port_1"])
        p2_bb = _xy_bbox(by_id["port_2"])

        for loop_id, left_adj, right_adj in (
            ("loop_inductor_1", p1_bb, cap_bb),
            ("loop_inductor_3", cap_bb, p2_bb),
        ):
            prim = by_id[loop_id].primitives[0]
            assert isinstance(prim, PolygonPrismPrimitive3D)
            # Every vertex protruding vertically beyond the narrow lead neck (|y| > 0.5*0.22 + 1e-4)
            # must stay strictly >= l_lead (>= 0.35 mm) clear of adjacent wide port/cap pads along X!
            off_neck_xs = [pt[0] for pt in prim.points_xy if abs(pt[1]) > 0.11 + 1e-3]
            assert off_neck_xs
            assert min(off_neck_xs) - left_adj[2] >= 0.35 - 1e-4
            assert right_adj[0] - max(off_neck_xs) >= 0.35 - 1e-4


def test_p0_3_mmwave_sub_mm_capacitive_cross_probe_scaling_and_hole_alignment() -> None:
    """P0-3: Capacitive cross-probe & PTFE bushing bore scale cleanly down to w=0.8 mm, h=0.61 mm across all layouts."""
    cos16 = math.cos(math.pi / 16.0)
    # Test Box-Grid, Cul-de-Sac (both X-wall & staggered Y-wall), and Cascaded Triplet at w=0.8, h=0.61
    configs = [
        # Box-Grid (R1-R2 Y-rung & R1-R3 X-rail capacitive probes)
        CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=0.80,
            cavity_height_mm=0.61,
            rod_diameter_mm=0.22,
            rod_lengths_mm=(0.44, 0.44, 0.44, 0.44),
            iris_widths_mm=(0.24, 0.0, 0.24),
            iris_thickness_mm=0.12,
            wall_thickness_mm=0.25,
            tuning_screw_diameter_mm=0.16,
            tuning_screw_depths_mm=(0.05, 0.05, 0.05, 0.05),
            tap_heights_mm=(0.22, 0.22),
            feedthrough_preset="bead_020_mmwave",
            feedthrough_pin_diameter_mm=0.10,
            feedthrough_diel_diameter_mm=0.24,
            feedthrough_sleeve_diameter_mm=None,
            cross_iris=((0, 2, 0.22), (1, 3, 0.22)),
            negative_cross_pairs=((0, 2), (0, 1)),
            cross_coupling_style="capacitive_probe",
        ),
        # Cul-de-Sac N=6 with staggered quartet Y-wall capacitive probe
        CoaxialCavity3DParams(
            order=6,
            cavity_width_mm=0.80,
            cavity_height_mm=0.61,
            rod_diameter_mm=0.22,
            rod_lengths_mm=(0.44, 0.44, 0.44, 0.44, 0.44, 0.44),
            iris_widths_mm=(0.24, 0.20, 0.0, 0.0, 0.24),
            iris_thickness_mm=0.12,
            wall_thickness_mm=0.25,
            tuning_screw_diameter_mm=0.16,
            tuning_screw_depths_mm=(0.05,) * 6,
            tap_heights_mm=(0.22, 0.22),
            feedthrough_preset="bead_020_mmwave",
            feedthrough_pin_diameter_mm=0.10,
            feedthrough_diel_diameter_mm=0.24,
            feedthrough_sleeve_diameter_mm=None,
            cross_iris=((1, 3, 0.18), (1, 4, 0.20), (2, 4, 0.18), (3, 4, 0.18)),
            negative_cross_pairs=((1, 3), (1, 4)),
            cross_coupling_style="capacitive_probe",
        ),
        # Cascaded Triplet N=3 with X-wall & Y-wall capacitive probes
        CoaxialCavity3DParams(
            order=3,
            cavity_width_mm=0.80,
            cavity_height_mm=0.61,
            rod_diameter_mm=0.22,
            rod_lengths_mm=(0.44, 0.44, 0.44),
            iris_widths_mm=(0.18, 0.18),
            iris_thickness_mm=0.12,
            wall_thickness_mm=0.25,
            tuning_screw_diameter_mm=0.16,
            tuning_screw_depths_mm=(0.05, 0.05, 0.05),
            tap_heights_mm=(0.22, 0.22),
            feedthrough_preset="bead_020_mmwave",
            feedthrough_pin_diameter_mm=0.10,
            feedthrough_diel_diameter_mm=0.24,
            feedthrough_sleeve_diameter_mm=None,
            cross_iris=((0, 2, 0.22),),
            negative_cross_pairs=((0, 2), (0, 1)),
            cross_coupling_style="capacitive_probe",
        ),
    ]

    for cfg in configs:
        mdl = build_coaxial_cavity_model(cfg)
        assert mdl.is_watertight
        probes = [p for p in mdl.parts if p.id.startswith("cross_probe_")]
        assert probes
        for pr_part in probes:
            cyl = pr_part.primitives[0]
            assert isinstance(cyl, CylinderPrimitive3D)
            r_probe = float(cyl.radius)
            z_probe = float(cyl.center_start[2])
            tag = "_".join(pr_part.id.split("_")[2:4])
            bushings = [p for p in mdl.parts if p.id.startswith(f"cross_bushing_{tag}")]
            assert len(bushings) == 2
            b0, b1 = bushings[0].bounds_mm, bushings[1].bounds_mm
            b_min = tuple(min(b0[0][k], b1[0][k]) for k in range(3))
            b_max = tuple(max(b0[1][k], b1[1][k]) for k in range(3))
            if cyl.axis == "x":
                r_bore_wall = 0.5 * (b_max[1] - b_min[1])
                # Vertical split plane between the 2 BSP halves passes through uc = cy_probe
                split_y = b0[1][1] if b0[1][1] < b_max[1] - 1e-5 else b0[0][1]
                assert abs(split_y - float(cyl.center_start[1])) < 1e-4
                pr_poly = bushings[0].primitives[0]
                assert isinstance(pr_poly, OrientedPrismPrimitive3D)
                arc_vs = [v for u, v in pr_poly.points_uv if abs(u - split_y) > 1e-5 and u > b_min[1] + 1e-5]
                z_hole_mid = 0.5 * (min(arc_vs) + max(arc_vs))
                r_hole_est = max(math.hypot(u - split_y, v - z_probe) for u, v in pr_poly.points_uv if abs(u - split_y) > 1e-5 and b_min[1] + 1e-5 < u < b_max[1] - 1e-5)
            else:
                r_bore_wall = 0.5 * (b_max[0] - b_min[0])
                split_z = b0[1][2] if b0[1][2] < b_max[2] - 1e-5 else b0[0][2]
                z_hole_mid = split_z
                pr_poly = bushings[0].primitives[0]
                assert isinstance(pr_poly, OrientedPrismPrimitive3D)
                xm = float(cyl.center_start[0])
                r_hole_est = max(math.hypot(u - z_probe, v - xm) for u, v in pr_poly.points_uv if abs(u - split_z) > 1e-5 and b_min[2] + 1e-5 < u < b_max[2] - 1e-5)
            assert abs(z_hole_mid - z_probe) < 1e-4
            assert r_bore_wall > r_hole_est > (r_probe / cos16) > r_probe > 0.0


def test_p0_4_coaxial_screw_shafts_split_cleanly_around_hex_locknut_for_step() -> None:
    """P0-4: Upright, coupling, and inverted coaxial screws split shaft cylinders around hex locknut (zero overlap)."""
    params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=24.0,
        rod_diameter_mm=5.6,
        rod_lengths_mm=(18.0, 18.0, 18.0, 18.0),
        iris_widths_mm=(8.5, 7.2, 8.5),
        iris_screw_depths_mm=(2.0, 2.5, 2.0),
        tuning_screw_depths_mm=(1.8, 1.8, 1.8, 1.8),
        tap_heights_mm=(6.0, 6.0),
        cross_coupling_style="reversed_post",
        negative_cross_pairs=((1, 2),),
    )
    model = build_coaxial_cavity_model(params)
    screw_parts = [p for p in model.parts if p.category == "tuning_screw"]
    assert len(screw_parts) == 7  # 4 resonator screws (incl. inverted) + 3 iris coupling screws
    for sp in screw_parts:
        cyls = [pr for pr in sp.primitives if isinstance(pr, CylinderPrimitive3D)]
        nuts = [pr for pr in sp.primitives if isinstance(pr, PolygonPrismPrimitive3D)]
        assert len(cyls) == 2 and len(nuts) == 1
        zn0, zn1 = float(nuts[0].z_min), float(nuts[0].z_max)
        for c in cyls:
            zc0 = float(c.center_start[2])
            zc1 = zc0 + float(c.length)
            # Zero Z-interval overlap between shaft cylinder and hex locknut
            assert zc1 <= zn0 + 1e-6 or zc0 >= zn1 - 1e-6

    step_txt = export_step_string(model)
    assert "MANIFOLD_SOLID_BREP" in step_txt


def test_p1_2_cpwg_3d_parts_and_gerber_deduplication_microstrip_and_siw() -> None:
    """P1-2: microstrip_3d & siw_3d emit 3D CPWG pads/tapers/vias and gerber_export deduplicates 1:1."""
    # Narrow mmWave feed (0.32 mm < 0.45 mm) triggers cpwg_pin_taper_*, cpwg_gnd_pad_*, and cpwg_stitch_via_*
    ms_params = Microstrip3DParams(
        order=3,
        style="interdigital",
        strip_widths_mm=(0.35, 0.35, 0.35),
        strip_lengths_mm=(3.2, 3.2, 3.2),
        gaps_mm=(0.20, 0.20),
        feed_width_mm=0.32,
        feed_length_mm=2.4,
        ground_via_diameter_mm=0.22,
    )
    ms_model = build_microstrip_filter_model(ms_params)
    assert ms_model.is_watertight
    ms_ids = [p.id for p in ms_model.parts]
    assert any(pid.startswith("cpwg_gnd_pad_") for pid in ms_ids)
    assert any(pid.startswith("cpwg_pin_taper_") for pid in ms_ids)
    assert any(pid.startswith("cpwg_stitch_via_") for pid in ms_ids)

    gerb = export_pcb_gerber_bundle(ms_model)
    g_sum = gerb["summary"]
    n_stitch = sum(len(p.primitives) for p in ms_model.parts if p.id.startswith("cpwg_stitch_via_"))
    assert g_sum["cpwg_stitch_via_count"] == n_stitch > 0
    assert g_sum["drill_hole_count"] == 3 + n_stitch

    # Zero duplicate drill coordinates in Excellon .drl
    drl_hits = [ln for ln in gerb["files"]["drill_vias.drl"].splitlines() if ln.startswith("X") and "Y" in ln]
    assert len(drl_hits) == len(set(drl_hits)) == 3 + n_stitch

    # .gtl G36* region count equals exact count of copper_trace & port primitives in model.parts (zero double-emit)
    expected_gtl_regions = sum(
        len(p.primitives) for p in ms_model.parts if p.category in ("copper_trace", "port")
    )
    actual_gtl_regions = gerb["files"]["top_copper.gtl"].count("G36*")
    assert actual_gtl_regions == expected_gtl_regions

    # SIW microstrip_taper also emits 3D CPWG ground pads & stitching vias without duplicating drills
    cm = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[-1.6j, 1.6j],
        topology="cq",
    ).matrix
    siw_syn = synthesize_siw_filter(
        cm,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1200.0,
        cavity_shape="rectangular",
        feed_type="microstrip_taper",
        substrate_preset="rogers_5880",
        height_mm=0.254,
    )
    siw_mdl = build_siw_filter_model(siw_params_from_synth(siw_syn))
    assert any(p.id.startswith("cpwg_gnd_pad_") for p in siw_mdl.parts)
    assert any(p.id.startswith("cpwg_stitch_via_") for p in siw_mdl.parts)
    # P1-10: SIW cross-slot part ID encodes resonator pair (1, 4)
    assert any(p.id == "siw_cross_slot_1_4" for p in siw_mdl.parts)
    siw_gerb = export_pcb_gerber_bundle(siw_mdl)
    siw_drl_hits = [ln for ln in siw_gerb["files"]["drill_vias.drl"].splitlines() if ln.startswith("X") and "Y" in ln]
    assert len(siw_drl_hits) == len(set(siw_drl_hits)) == siw_gerb["summary"]["drill_hole_count"]


def test_p1_3_open_loop_miter_tap_limit_hairpin_arm_floor_and_io_gap_out() -> None:
    """P1-3: Open-loop tap_lim subtracts miter_cut_mm; coupled-hairpin floors arm_l & honors io_coupled_gap_out_mm."""
    # Open-loop with large miter_cut_mm and aggressive tap_offset_mm stays below mitered corner
    ol_params = Microstrip3DParams(
        order=4,
        style="open_loop",
        strip_widths_mm=(0.9,) * 4,
        strip_lengths_mm=(22.0,) * 4,
        gaps_mm=(0.35, 0.45, 0.35),
        open_loop_side_mm=6.2,
        open_loop_gap_mm=0.4,
        cross_coupling_gap_mm=0.5,
        miter_cut_mm=0.65,
        feed_width_mm=1.2,
        tap_offset_mm=9.9,  # intentionally huge to hit tap_lim
    )
    ol_model = build_microstrip_filter_model(ol_params)
    ol_by_id = {p.id: p for p in ol_model.parts}
    p_in_bb = _xy_bbox(ol_by_id["port_in"])
    r1_prim = ol_by_id["open_loop_1"].primitives[0]
    assert isinstance(r1_prim, PolygonPrismPrimitive3D)
    x_left = min(pt[0] for pt in r1_prim.points_xy)
    left_edge_ys = [pt[1] for pt in r1_prim.points_xy if abs(pt[0] - x_left) < 1e-4]
    # Entire Y-span of port_in must land strictly on the flat un-mitered left vertical edge of open_loop_1
    assert p_in_bb[1] >= min(left_edge_ys) - 1e-4
    assert p_in_bb[3] <= max(left_edge_ys) + 1e-4

    # Coupled hairpin with short mmWave arms & asymmetric io_coupled_gap_out_mm via microstrip_params_from_synth
    fake_synth = SimpleNamespace(
        filter_kind="microstrip_hairpin",
        order=3,
        substrate={"er": 3.66, "tan_d": 0.0037, "height_mm": 0.508, "copper_thickness_mm": 0.0175, "preset_id": "rogers_4350b"},
        stages=[],
        resonator_width_mm=0.35,
        resonator_lengths_mm=[1.2, 1.2, 1.2],
        coupling_gaps_mm=[0.25, 0.25],
        z0_ohm=50.0,
        feed_width_mm=1.10,
        feed_length_mm=2.5,
        miter_cut_mm=0.1,
        tap_offset_mm=None,
        tap_offset_in_mm=None,
        tap_offset_out_mm=None,
        feed_mode="coupled",
        io_coupled_gap_in_mm=0.14,
        io_coupled_gap_out_mm=0.29,
        ground_via_diameter_mm=0.3,
        open_loop_side_mm=None,
        open_loop_gap_mm=0.3,
        cross_coupling_pairs=[],
        shield_enclosure_mm=None,
    )
    hp_params = microstrip_params_from_synth(fake_synth)
    assert hp_params.io_coupled_gap_mm == 0.14
    assert hp_params.io_coupled_gap_out_mm == 0.29
    hp_model = build_microstrip_filter_model(hp_params)
    hp_by_id = {p.id: p for p in hp_model.parts}
    arm_in_bb = _xy_bbox(hp_by_id["coupled_arm_in"])
    arm_out_bb = _xy_bbox(hp_by_id["coupled_arm_out"])
    assert (arm_in_bb[3] - arm_in_bb[1]) >= 1.10 + 0.15 - 1e-5
    assert (arm_out_bb[3] - arm_out_bb[1]) >= 1.10 + 0.15 - 1e-5
    assert abs((_xy_bbox(hp_by_id["hairpin_1"])[0] - arm_in_bb[2]) - 0.14) < 1e-4
    assert abs((arm_out_bb[0] - _xy_bbox(hp_by_id["hairpin_3"])[2]) - 0.29) < 1e-4


def test_p1_5_p1_6_p1_7_coaxial_dr_bandstop_wedges_sir_probes_and_cutaway() -> None:
    """P1-5, P1-6 & P1-7: Per-corner circular wedges, SIR Y-wall probe clearance, CT neg Y-walls, and cutaway flags."""
    # P1-5 & P1-6 & P1-7 on Circular Cul-de-Sac with t_shaped_sir + Y-wall capacitive probe
    cds_params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=24.0,
        rod_diameter_mm=5.0,
        rod_lengths_mm=(18.0, 18.0, 18.0, 18.0),
        iris_widths_mm=(7.5, 0.0, 7.5),  # R1-R2 active staggered Y-iris, R2-R3 solid, R3-R4 active
        iris_thickness_mm=2.0,
        wall_thickness_mm=3.0,
        cross_section="circular",
        post_cross_section="square",
        post_style="t_shaped_sir",
        top_hat_diameter_mm=11.0,
        top_hat_thickness_mm=6.0,
        cross_iris=((0, 2, 7.0), (0, 3, 6.0)),
        negative_cross_pairs=((0, 2),),
        cross_coupling_style="capacitive_probe",
        tap_heights_mm=(6.0, 6.0),
    )
    cds_model = build_coaxial_cavity_model(cds_params)
    assert cds_model.is_watertight
    cds_by_id = {p.id: p for p in cds_model.parts}

    # P1-7: Both -Y flanking wings hide on cutaway
    assert cds_by_id["housing_wing_front_left"].cutaway_hide is True
    assert cds_by_id["housing_wing_front_right"].cutaway_hide is True

    # P1-5: R1 (center-left, cx = -11) has solid NW outer corner (y=+10, x in [-21..-11]), while NE has staggered iris to R2.
    # Its NW wedge must retain full unclipped extent up to cy + R = +10 and cx - R = -21, while no wedge protrudes into R1-R2 iris!
    nw_r1 = cds_by_id["cavity_1_corner_nw"]
    nw_bb = _xy_bbox(nw_r1)
    assert abs(nw_bb[0] - (-21.0)) < 1e-4 and abs(nw_bb[3] - 10.0) < 1e-4
    # R2 (top pocket, cx=0, cy=22) has active iris on SW (R1-R2) reaching x=-10 (== cx - R), and solid wall on SE (R2-R4 is 0).
    # Therefore SE corner wedge MUST exist and SW corner wedge must NOT block [-9.25, -1.75]!
    assert "cavity_2_corner_se" in cds_by_id
    if "cavity_2_corner_sw" in cds_by_id:
        sw2_bb = _xy_bbox(cds_by_id["cavity_2_corner_sw"])
        assert sw2_bb[2] <= -9.25 + 1e-4  # never protrudes into R1-R2 iris window

    # P1-6a: Y-wall capacitive probe (1-3) stops clear of T-shaped SIR Y-flared head (half-Y = 5.5 mm)
    pr_13 = cds_by_id["cross_probe_1_3"].primitives[0]
    assert isinstance(pr_13, CylinderPrimitive3D)
    y_tip_r1 = float(pr_13.center_start[1])  # penetrates toward R1 at cy=0 with T-head y in [-5.5, +5.5]
    assert y_tip_r1 <= -5.5 - 0.15 or float(pr_13.center_start[2]) > 18.0  # strictly clear of T-head!

    # P1-6b: Cascaded Triplet triplet_y_walls honors negative_cross_pairs
    ct_params = CoaxialCavity3DParams(
        order=3,
        cavity_width_mm=20.0,
        cavity_height_mm=24.0,
        rod_diameter_mm=5.6,
        rod_lengths_mm=(18.0, 18.0, 18.0),
        iris_widths_mm=(7.0, 7.0),
        iris_thickness_mm=2.0,
        cross_iris=((0, 2, 6.0),),
        negative_cross_pairs=((0, 1),),
        cross_coupling_style="capacitive_probe",
        tap_heights_mm=(6.0, 6.0),
    )
    ct_model = build_coaxial_cavity_model(ct_params)
    assert any(p.id == "cross_probe_1_2" for p in ct_model.parts)

    # P1-6c: Box-Grid mmWave upright & inverted tap_heights_mm exceeding rod span clamps cleanly without crashing
    for inv_flag in (False, True):
        bg_mmw = CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=2.2,
            cavity_height_mm=1.8,
            rod_diameter_mm=0.6,
            rod_lengths_mm=(1.3, 1.3, 1.3, 1.3),
            iris_widths_mm=(0.8, 0.0, 0.8),
            iris_thickness_mm=0.3,
            wall_thickness_mm=0.5,
            tuning_screw_diameter_mm=0.4,
            tuning_screw_depths_mm=(0.15,) * 4,
            tap_heights_mm=(1.55, 1.55) if not inv_flag else (0.12, 0.12),
            feedthrough_preset="bead_020_mmwave",
            feedthrough_pin_diameter_mm=0.20,
            feedthrough_diel_diameter_mm=0.46,
            feedthrough_sleeve_diameter_mm=None,
            cross_iris=((0, 2, 0.7), (1, 3, 0.7)),
            cross_coupling_style="reversed_post" if inv_flag else "inductive_iris",
            negative_cross_pairs=((0, 2),) if inv_flag else (),
        )
        bg_mdl = build_coaxial_cavity_model(bg_mmw)
        assert bg_mdl.is_watertight

    # P1-7: Folded DR -Y shield wall & -Y bandstop notch walls have cutaway_hide=True
    dr_folded = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=4,
            puck_diameter_mm=12.0,
            puck_height_mm=5.0,
            support_diameter_mm=6.0,
            support_height_mm=3.0,
            cavity_width_mm=20.0,
            cavity_height_mm=12.0,
            iris_widths_mm=(8.0, 7.0, 8.0),
            cross_iris=((0, 3, 5.0),),
        )
    )
    dr_by_id = {p.id: p for p in dr_folded.parts}
    assert dr_by_id["dr_housing_wall_y_neg"].cutaway_hide is True

    bs_coax = build_bandstop_model(Bandstop3DParams(order=4, style="coax_notch", center_freq_mhz=2400.0, stopband_bw_mhz=80.0))
    bs_by_id = {p.id: p for p in bs_coax.parts}
    assert bs_by_id["bs_cav_2_wall_end"].cutaway_hide is True
    assert any(p.id.startswith("bs_bus_wall_neg_y_") and p.cutaway_hide for p in bs_coax.parts)


def test_p1_8_and_p2_1_dxf_oriented_prism_yz_noncoax_tuning_screws_and_planar_routing() -> None:
    """P1-8 & P2-1: YZ OrientedPrism polyline, non-coax TUNING_SCREWS layer, inverted_posts key, and planar three_view=False."""
    # 1. OrientedPrismPrimitive3D(axis='x') projects exact 45-deg rotated polygon vertices in YZ Left View
    cwg_dual = build_circular_waveguide_model(
        CircularWaveguide3DParams(
            order=2,
            radius_mm=11.0,
            cavity_lengths_mm=(18.0, 18.0),
            iris_diameters_mm=(9.5, 8.0, 9.5),
            dual_mode=True,
        )
    )
    dxf_cwg = export_dxf_string(cwg_dual, three_view=True)
    assert "POLYLINE" in _dxf_entities_on_layer(dxf_cwg, "TUNING_SCREWS")

    # 2. All 5 non-coax 3D cavity/waveguide filter kinds populate TUNING_SCREWS in 3-view DXF & _collect_threaded_holes/_collect_port_bores
    non_coax_models = [
        cwg_dual,
        build_waveguide_iris_model(
            WaveguideIris3DParams(order=3, a_mm=22.86, b_mm=10.16, cavity_lengths_mm=(16.0, 16.5, 16.0), iris_widths_mm=(10.0, 8.0, 8.0, 10.0))
        ),
        build_dr_cavity_model(
            DielectricResonator3DParams(
                order=3,
                puck_diameter_mm=12.0,
                puck_height_mm=5.0,
                support_diameter_mm=6.0,
                support_height_mm=3.0,
                cavity_width_mm=20.0,
                cavity_height_mm=12.0,
                iris_widths_mm=(8.0, 8.0),
            )
        ),
        build_diplexer_manifold_model(
            Diplexer3DParams(
                low_order=3,
                high_order=3,
                low_cavity_width_mm=22.0,
                high_cavity_width_mm=18.0,
                cavity_height_mm=26.0,
                low_rod_diameter_mm=6.0,
                high_rod_diameter_mm=5.0,
                low_rod_lengths_mm=(20.0, 20.0, 20.0),
                high_rod_lengths_mm=(17.0, 17.0, 17.0),
                low_iris_widths_mm=(8.0, 8.0),
                high_iris_widths_mm=(7.0, 7.0),
            )
        ),
        build_bandstop_model(Bandstop3DParams(order=3, style="coax_notch")),
    ]
    for mdl in non_coax_models:
        assert len(_collect_threaded_holes(mdl)) >= mdl.order
        assert len(_collect_port_bores(mdl, mdl.bounding_box_mm[0], mdl.bounding_box_mm[1], {})) >= 2
        dxf_txt = export_dxf_string(mdl, three_view=True)
        assert len(_dxf_entities_on_layer(dxf_txt, "TUNING_SCREWS")) > 0, f"Missing TUNING_SCREWS for {mdl.filter_kind}"

    # 3. _collect_inverted_indices checks metadata['inverted_posts'] as well as 'inverted_post_indices'
    dummy_coax = Filter3DModel(
        filter_kind="coaxial_cavity",
        order=3,
        parts=(
            _make_part(
                part_id="housing_floor",
                name="Floor",
                category="housing",
                material="silver",
                color="#ccc",
                primitives=[BoxPrimitive3D(0.0, 0.0, -2.0, 10.0, 10.0, 0.0)],
            ),
        ),
        bounding_box_mm=((0.0, 0.0, -2.0), (10.0, 10.0, 10.0)),
        metadata={"cavity_height_mm": 10.0, "inverted_posts": (1,)},
    )
    assert _collect_inverted_indices(dummy_coax) == {1}

    # 4. P2-1: Planar microstrip & SIW route to export_planar_siw_dxf_string even when three_view=False
    hp_mdl = build_model_from_payload({"filter_kind": "microstrip_hairpin", "order": 3})
    dxf_planar_1v = export_dxf_string(hp_mdl, three_view=False)
    dxf_planar_3v = export_dxf_string(hp_mdl, three_view=True)
    assert dxf_planar_1v == dxf_planar_3v
    assert "Excellon Drill Table" in dxf_planar_1v
