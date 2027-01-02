"""Phase 5 parametric 3D CAD modeling, watertight mesh generation, and STEP/DXF export.

Pure Python 3.12 + NumPy + stdlib implementation with optional ``cadquery`` integration.
Supports:
- Coaxial combline cavity filters (inline array & U-folded cross-coupled cavity blocks)
  with full-fidelity 1:1 machining-grade CAD:
  * Square & CNC-milled circular cavity pockets (watertight corner filler wedges)
  * All 5 resonator post styles: straight_rod, top_hat_disk, hollow_post, stepped_sir, t_shaped_sir
  * All 3 I/O feed structures: direct_tap, capacitive_probe, inductive_loop
  * All 3 port mount faces: side_wall, end_wall, bottom_floor (+ stepped port_heights_mm)
  * Both cross-coupling styles: capacitive_probe (flyover probe + PTFE bushing), inductive_iris
  * All 5 housing/conductor materials: silver, copper, aluminum, brass, gold
- Microstrip bandpass filters (parallel edge-coupled line & U-shaped hairpin)
- Closed 2-manifold Three.js triangle mesh generation & mathematical watertightness check
- ISO 10303-21 STEP AP214 solid B-Rep export (FreeCAD / OCCT / Gmsh / HFSS compatible)
- AutoCAD R12 (AC1009) 2D fabrication DXF export (metric mm layers, bores, concentric posts & centerlines)
"""

from __future__ import annotations

import base64
from typing import Any

import numpy as np

# Re-exported from decoupled bridge_em/primitives_3d.py (Wave B3 monolith slimming)
from bridge_em.primitives_3d import (  # noqa: F401
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    AxisName,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    FilterKind,
    OrientedPrismPrimitive3D,
    PartCategory,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    RevolvedProfilePrimitive3D,
    SolidPrimitive3D,
    _axis_basis,
    _compute_model_bbox,
    _cross_2d,
    _ensure_ccw_polygon_2d,
    _make_part,
    _mesh_annular_cylinder,
    _mesh_box,
    _mesh_cylinder,
    _mesh_from_primitives,
    _mesh_oriented_prism,
    _mesh_polygon_prism,
    _mesh_revolved_profile,
    _point_in_triangle_2d,
    _polygon_signed_area_2d,
    _triangulate_ccw_polygon_2d,
    verify_mesh_watertight,
)

# Re-exported from decoupled bridge_em/coax_params.py (Wave 3B parameter layer extraction)
from bridge_em.coax_params import (  # noqa: F401
    CavityCrossSection,
    PostCrossSection,
    ResonatorPostStyle,
    PortTapStyle,
    PortMountFace,
    CrossCouplingStyle,
    HousingMaterial,
    ScrewMaterial,
    FeedthroughPreset,
    FeedthroughDielectric,
    TapConnectionStyle,
    _VALID_CROSS_SECTIONS,
    _VALID_POST_CROSS_SECTIONS,
    _VALID_POST_STYLES,
    _VALID_TAP_STYLES,
    _VALID_PORT_FACES,
    _VALID_CROSS_COUPLING_STYLES,
    _VALID_HOUSING_MATERIALS,
    _VALID_SCREW_MATERIALS,
    _VALID_FEEDTHROUGH_PRESETS,
    _VALID_FEEDTHROUGH_DIELECTRICS,
    _VALID_TAP_CONNECTION_STYLES,
    _FEEDTHROUGH_PRESET_SPECS,
    _UNSET_DEPTHS,
    _is_real_number,
    _require_finite_positive,
    _require_finite_nonneg,
    _is_strict_int,
    _require_order,
    _require_literal,
    _clamp,
    CoaxialCavity3DParams,
    Microstrip3DParams,
    _CoaxialPalette,
    _resolve_screw_palette,
    _resolve_coaxial_palette,
    _effective_hollow_bore_depth,
    _resolve_hollow_bore_depth,
    _resolve_top_hat_diameter,
    _resolve_hollow_bore_diameter,
    _resolve_top_hat_thickness,
    _resolve_sir_upper_height,
    _post_radius_at_z,
    _post_max_radius,
    resolve_iris_thicknesses,
    resolve_iris_heights,
    resolve_iris_screw_depths,
    resolve_tuning_screw_diameters,
    resolve_iris_screw_diameters,
    resolve_cross_probe_pen,
    resolve_feedthrough_dims,
    is_box_grid_coax_params,
    is_cascaded_triplet_coax_params,
    is_cul_de_sac_coax_params,
    is_u_folded_coax_params,
    resolve_cascaded_triplet_centers_xy,
    resolve_cascaded_triplet_layout,
    _resolve_inverted_posts,
    recommend_housing_wall_thicknesses,
    resolve_coax_use_zx_split,
    resolve_housing_wall_thicknesses,
)


# Re-exported shared coaxial sub-assembly helpers (modularized from geometry_3d.py)
from bridge_em.coax_subassemblies_3d import (  # noqa: F401
    _append_circular_cavity_corner_wedges,
    _append_coaxial_port_assembly,
    _append_flyover_capacitive_cross_probe,
    _append_inline_cross_coupling_bridges,
    _append_panel_with_circular_holes,
    _append_resonator_and_screw,
    _append_square_cavity_corner_fillets,
    _append_top_coupling_screw,
    _clamp_wall_port_z,
    _coaxial_port_teflon_radius,
    _dedupe_holes_uvr,
    _floor_port_offset,
    _hex_polygon_xy,
    _resolve_cross_coupling_screw_depth,
    _resolve_wall_tap_bracket_clearance,
    _square_hollow_cup_quadrant_prisms,
)


def build_coaxial_cavity_model(params: CoaxialCavity3DParams) -> Filter3DModel:
    """Build parametric 3D coaxial combline cavity filter solid model."""
    if not isinstance(params, CoaxialCavity3DParams):
        raise TypeError("params must be an instance of CoaxialCavity3DParams.")

    use_box_grid = is_box_grid_coax_params(params)
    use_cul_de_sac = is_cul_de_sac_coax_params(params)
    use_ct = is_cascaded_triplet_coax_params(params)
    use_folded = is_u_folded_coax_params(params)
    palette = _resolve_coaxial_palette(
        params.housing_material, params.resonator_material, params.screw_material
    )
    inverted_posts = _resolve_inverted_posts(params)

    if use_cul_de_sac or use_ct or use_box_grid:
        from bridge_em.coax_layouts_advanced_3d import (
            _build_box_grid_coaxial_parts,
            _build_cascaded_triplet_coaxial_parts,
            _build_cul_de_sac_coaxial_parts,
            resolve_ct_iris_widths,
            resolve_ct_stepped_housing_plan,
        )

        if use_cul_de_sac:
            parts, centers_xy, cross_centerlines = _build_cul_de_sac_coaxial_parts(
                params, palette, inverted_posts
            )
        elif use_ct:
            parts, centers_xy, cross_centerlines = _build_cascaded_triplet_coaxial_parts(
                params, palette, inverted_posts
            )
        else:
            parts, centers_xy, cross_centerlines = _build_box_grid_coaxial_parts(
                params, palette, inverted_posts
            )
    else:
        from bridge_em.coax_layouts_standard_3d import (
            _build_folded_coaxial_parts,
            _build_inline_coaxial_parts,
        )

        if use_folded:
            parts, centers_xy, cross_centerlines = _build_folded_coaxial_parts(
                params, palette, inverted_posts
            )
        else:
            parts, centers_xy, cross_centerlines = _build_inline_coaxial_parts(
                params, palette, inverted_posts
            )
    bbox = _compute_model_bbox(parts)
    iris_ts = resolve_iris_thicknesses(params)
    raw_ih_meta = getattr(params, "iris_heights_mm", None)
    iris_hs = (
        tuple(_clamp(float(v), 0.1, float(params.cavity_height_mm)) for v in raw_ih_meta)
        if raw_ih_meta is not None and len(raw_ih_meta) == max(0, params.order - 1)
        else resolve_iris_heights(params)
    )
    ft_dims = resolve_feedthrough_dims(params)
    r_hole = max(float(ft_dims["r_diel"]), float(ft_dims["r_sleeve"]))
    raw_ports = (
        params.port_heights_mm if params.port_heights_mm is not None else params.tap_heights_mm
    )
    resolved_ports = (
        raw_ports
        if params.port_face == "bottom_floor"
        else (
            round(_clamp_wall_port_z(raw_ports[0], params.cavity_height_mm, r_hole), 6),
            round(_clamp_wall_port_z(raw_ports[1], params.cavity_height_mm, r_hole), 6),
        )
    )
    resolved_hat_d = _resolve_top_hat_diameter(params)
    resolved_bore_d = _resolve_hollow_bore_diameter(params)
    resolved_bore_depth = _resolve_hollow_bore_depth(params)

    n = params.order
    w = params.cavity_width_mm
    walls = resolve_housing_wall_thicknesses(params)
    ct_stepped_plan = None
    if use_cul_de_sac:
        n_center = n - 2
        t_cds = float(params.iris_thickness_mm)
        inner_len_x = n_center * w + (n_center - 1) * t_cds
        inner_len_y = 3.0 * w + 2.0 * t_cds
    elif use_ct:
        ct_layout = resolve_cascaded_triplet_layout(n, params.iris_widths_mm, params.cross_iris)
        assert ct_layout is not None
        ct_stepped_plan = resolve_ct_stepped_housing_plan(params)
        n_base_ct = len(ct_layout[0])
        ct_widths = resolve_ct_iris_widths(w, params.iris_thickness_mm, params.iris_widths_mm, ct_layout[1])
        t_ct = float(params.iris_thickness_mm)
        inner_len_x = n_base_ct * w + (n_base_ct - 1) * t_ct
        inner_len_y = (
            (3.0 * w + 2.0 * t_ct) if ct_stepped_plan.bot_apex_boxes else (2.0 * w + t_ct)
        )
    elif use_box_grid:
        n_cols = n // 2
        t_col_box = float(params.iris_thickness_mm)
        t_mid_box = iris_ts[0] if iris_ts else t_col_box
        inner_len_x = n_cols * w + (n_cols - 1) * t_col_box
        inner_len_y = 2.0 * w + t_mid_box
    elif use_folded:
        is_odd_folded = (n % 2 == 1)
        n_pairs = n // 2
        n_cols = n_pairs + (1 if is_odd_folded else 0)
        n_x_walls = n_pairs if is_odd_folded else (n_pairs - 1)
        t_mid_fold = float(params.iris_thickness_mm) if is_odd_folded else iris_ts[n_pairs - 1]
        inner_len_x = n_cols * w + sum(iris_ts[c] for c in range(n_x_walls))
        inner_len_y = 2.0 * w + t_mid_fold
    elif params.channel_mode == "open_channel":
        s_end_in, s_end_out = (
            params.end_wall_clearances_mm if params.end_wall_clearances_mm is not None else (0.5 * w, 0.5 * w)
        )
        pitches = params.post_spacings_mm or (w,) * (n - 1)
        inner_len_x = s_end_in + sum(pitches) + s_end_out
        inner_len_y = w
    else:
        inner_len_x = n * w + sum(iris_ts)
        inner_len_y = w
    if ct_stepped_plan is not None:
        outer_x_min = ct_stepped_plan.x_outer_lo
        outer_x_max = ct_stepped_plan.x_outer_hi
        outer_y_min = ct_stepped_plan.y_outer_lo
        outer_y_max = ct_stepped_plan.y_outer_hi
    else:
        outer_x_min = -0.5 * inner_len_x - walls["t_x_in"]
        outer_x_max = 0.5 * inner_len_x + walls["t_x_out"]
        outer_y_min = -0.5 * inner_len_y - walls["t_y_neg"]
        outer_y_max = 0.5 * inner_len_y + walls["t_y_pos"]

    from bridge_em.coax_fasteners import build_coax_fastener_3d_parts, build_coax_fastener_plan
    from bridge_em.dfm_rules import evaluate_coax_dfm_rules

    dfm_rep = evaluate_coax_dfm_rules(
        params,
        cavity_centers_xy=[(float(c[0]), float(c[1])) for c in centers_xy],
    )
    dfm_summary = {
        "status": dfm_rep["status"],
        "prohibited_count": int(dfm_rep["prohibited_count"]),
        "restricted_count": int(dfm_rep["restricted_count"]),
        "advisory_count": int(dfm_rep["advisory_count"]),
        "min_edm_gap_mm": float(dfm_rep["min_edm_gap_mm"]),
        "wire_edm_limit_mm": float(dfm_rep["wire_edm_limit_mm"]),
        "split_plane": str(dfm_rep["craft_plan"]["split_plane"]),
        "split_side": str(dfm_rep["craft_plan"].get("split_side", "+z")),
        "craft_summary": str(dfm_rep["craft_plan"]["summary_zh"]),
    }
    # Extract exact outer port wall coordinates from canonical native spec (100% 3D/DXF/BOM single source of truth!)
    from bridge_em.solvers import extract_native_coax_hfss_spec

    canon_spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    port_centers_xyz: list[tuple[float, float, float]] = [
        (float(p["outer"][0]), float(p["outer"][1]), float(p["outer"][2]))
        for p in (canon_spec.get("ports") or ())
        if p.get("outer") is not None
    ]
    if ct_stepped_plan is not None and params.port_face == "side_wall" and len(port_centers_xyz) >= 2:
        port_centers_xyz = [
            (port_centers_xyz[0][0], ct_stepped_plan.y_base_out_lo, port_centers_xyz[0][2]),
            (
                port_centers_xyz[1][0],
                ct_stepped_plan.y_base_out_hi
                if ct_stepped_plan.p2_side_wall_pos_y
                else ct_stepped_plan.y_base_out_lo,
                port_centers_xyz[1][2],
            ),
        ]
    import re

    tuning_screw_xy: list[tuple[float, float, float]] = []
    base_iris_screw_ds = list(resolve_iris_screw_depths(params))
    iris_screw_depths_by_pair: dict[str, float] = {
        f"{k_idx + 1}-{k_idx + 2}": round(float(d_val), 6)
        for k_idx, d_val in enumerate(base_iris_screw_ds)
    }
    coup_screw_re = re.compile(
        r"^(?:iris_coupling_screw|cross_coupling_screw|box_coupling_screw|cds_coupling_screw|ct_coupling_screw)_(\d+)_(\d+)$"
    )
    for p in parts:
        if p.category == "tuning_screw":
            m_cs = coup_screw_re.match(p.id)
            for prim in p.primitives:
                if isinstance(prim, CylinderPrimitive3D) and prim.axis == "z":
                    if m_cs is not None:
                        ca, cb = int(m_cs.group(1)), int(m_cs.group(2))
                        lo_p, hi_p = (ca, cb) if ca < cb else (cb, ca)
                        d_emitted = round(
                            max(0.0, float(params.cavity_height_mm) - float(prim.center_start[2])),
                            6,
                        )
                        iris_screw_depths_by_pair[f"{lo_p}-{hi_p}"] = d_emitted
                        if hi_p == lo_p + 1 and 0 <= lo_p - 1 < len(base_iris_screw_ds):
                            base_iris_screw_ds[lo_p - 1] = d_emitted
                    else:
                        tuning_screw_xy.append(
                            (
                                float(prim.center_start[0]),
                                float(prim.center_start[1]),
                                float(prim.radius),
                            )
                        )
                    break
    resolved_iris_screw_ds = tuple(round(float(v), 6) for v in base_iris_screw_ds)

    mechanical_fasteners = build_coax_fastener_plan(
        outer_bounds_xy=((outer_x_min, outer_y_min), (outer_x_max, outer_y_max)),
        cavity_height_mm=params.cavity_height_mm,
        walls=walls,
        split_plane=dfm_summary["split_plane"],
        split_side=dfm_summary["split_side"],
        feedthrough_preset=str(ft_dims["preset"]),
        port_face=params.port_face,
        port_centers_xyz=port_centers_xyz,
        port_bore_radius_mm=float(r_hole),
        tuning_screw_xy=tuning_screw_xy,
        cavity_centers_xy=[(float(c[0]), float(c[1])) for c in centers_xy],
        outer_polygon_xy=(
            ct_stepped_plan.outer_polygon_xy if ct_stepped_plan is not None else None
        ),
        inner_void_boxes_xy=(
            ct_stepped_plan.inner_void_boxes_xy if ct_stepped_plan is not None else None
        ),
    )
    parts.extend(build_coax_fastener_3d_parts(mechanical_fasteners))
    bbox = _compute_model_bbox(parts)

    from bridge_em.coax_dielectric import resolve_coax_top_dielectric

    resolved_top_diel = resolve_coax_top_dielectric(
        params,
        inverted_posts=inverted_posts,
        tuning_screw_diameters_mm=resolve_tuning_screw_diameters(params),
    )

    return Filter3DModel(
        filter_kind="coaxial_cavity",
        order=params.order,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "top_diel_enabled": resolved_top_diel.enabled,
            "top_diel_preset": resolved_top_diel.preset,
            "top_diel_label": resolved_top_diel.label,
            "top_diel_er": resolved_top_diel.er,
            "top_diel_tan_d": resolved_top_diel.tan_d,
            "top_diel_material_name": resolved_top_diel.material_name,
            "top_diel_od_mm": resolved_top_diel.od_mm if resolved_top_diel.enabled else None,
            "top_diel_id_mm": resolved_top_diel.id_mm if resolved_top_diel.enabled else None,
            "top_diel_thickness_mm": resolved_top_diel.thickness_mm if resolved_top_diel.enabled else None,
            "layout": (
                "cul_de_sac"
                if use_cul_de_sac
                else (
                    "cascaded_triplet"
                    if use_ct
                    else (
                        "box_grid"
                        if use_box_grid
                        else ("u_folded" if use_folded else ("open_channel" if params.channel_mode == "open_channel" else "inline"))
                    )
                )
            ),
            "channel_mode": params.channel_mode,
            "post_spacings_mm": params.post_spacings_mm,
            "end_wall_clearances_mm": params.end_wall_clearances_mm,
            "cavity_width_mm": params.cavity_width_mm,
            "cavity_height_mm": params.cavity_height_mm,
            "rod_diameter_mm": params.rod_diameter_mm,
            "rod_lengths_mm": params.rod_lengths_mm,
            **(ct_widths.metadata() if use_ct else {"iris_widths_mm": params.iris_widths_mm}),
            "iris_heights_mm": iris_hs,
            "iris_thickness_mm": params.iris_thickness_mm,
            "iris_thicknesses_mm": iris_ts,
            "iris_coupling_screw_depth_mm": params.iris_coupling_screw_depth_mm,
            "iris_screw_depths_mm": resolved_iris_screw_ds,
            "iris_screw_depths_by_pair": iris_screw_depths_by_pair,
            "wall_thickness_mm": params.wall_thickness_mm,
            "cover_thickness_mm": walls["t_cover"],
            "side_wall_thickness_mm": walls["t_side"],
            "port_wall_thickness_mm": walls["t_port"],
            "wall_thicknesses_mm": walls,
            "tuning_screw_diameter_mm": params.tuning_screw_diameter_mm,
            "tuning_screw_diameters_mm": resolve_tuning_screw_diameters(params),
            "iris_screw_diameter_mm": params.iris_screw_diameter_mm,
            "iris_screw_diameters_mm": resolve_iris_screw_diameters(params),
            "tuning_screw_depths_mm": params.tuning_screw_depths_mm,
            "tap_heights_mm": params.tap_heights_mm,
            "port_heights_mm": resolved_ports,
            "cross_iris": params.cross_iris,
            "cross_probe_pens_mm": params.cross_probe_pens_mm,
            "cross_section": params.cross_section,
            "cavity_corner_radius_mm": round(params.cavity_corner_radius_mm, 4),
            "post_cross_section": params.post_cross_section,
            "post_style": params.post_style,
            "top_hat_diameter_mm": resolved_hat_d,
            "top_hat_thickness_mm": params.top_hat_thickness_mm,
            "hollow_bore_diameter_mm": resolved_bore_d,
            "hollow_bore_depth_mm": resolved_bore_depth,
            "tap_style": params.tap_style,
            "port_face": params.port_face,
            "probe_gap_mm": params.probe_gap_mm,
            "loop_area_mm2": params.loop_area_mm2,
            "cross_coupling_style": params.cross_coupling_style,
            "feedthrough_preset": str(ft_dims["preset"]),
            "feedthrough_dielectric": str(ft_dims["dielectric_kind"]),
            "feedthrough_er": float(ft_dims["er"]),
            "feedthrough_tand": float(ft_dims["tand"]),
            "feedthrough_pin_diameter_mm": float(ft_dims["d_pin"]),
            "feedthrough_diel_diameter_mm": float(ft_dims["d_diel"]),
            "feedthrough_sleeve_diameter_mm": float(ft_dims["d_sleeve"]),
            "feedthrough_pin_protrusion_mm": float(ft_dims["pin_in_mm"]),
            "feedthrough_recommended_wall_mm": float(ft_dims["recommended_wall_mm"]),
            "feedthrough_z0_ohm": float(ft_dims["z0_ohm"]),
            "feedthrough_te11_ghz": float(ft_dims["te11_ghz"]),
            "tap_connection_style": params.tap_connection_style,
            "tap_arm_width_mm": params.tap_arm_width_mm,
            "tap_arm_thickness_mm": params.tap_arm_thickness_mm,
            "tap_wall_clearance_mm": params.tap_wall_clearance_mm,
            "tap_wall_clearance_effective_mm": round(
                min(
                    _resolve_wall_tap_bracket_clearance(
                        params,
                        params.rod_lengths_mm[0],
                        (params.cavity_height_mm - params.tap_heights_mm[0])
                        if (0 in inverted_posts)
                        else params.tap_heights_mm[0],
                        0 in inverted_posts,
                        wall_dist_mm=(
                            (params.end_wall_clearances_mm[0] if params.end_wall_clearances_mm else 0.5 * w)
                            if (not use_folded and params.channel_mode == "open_channel" and params.port_face == "end_wall")
                            else None
                        ),
                        outward_axis=("y" if params.port_face == "side_wall" else "x"),
                    )[0],
                    _resolve_wall_tap_bracket_clearance(
                        params,
                        params.rod_lengths_mm[-1],
                        (params.cavity_height_mm - params.tap_heights_mm[1])
                        if ((params.order - 1) in inverted_posts)
                        else params.tap_heights_mm[1],
                        (params.order - 1) in inverted_posts,
                        wall_dist_mm=(
                            (params.end_wall_clearances_mm[1] if params.end_wall_clearances_mm else 0.5 * w)
                            if (not use_folded and params.channel_mode == "open_channel" and params.port_face == "end_wall")
                            else None
                        ),
                        outward_axis=("y" if params.port_face == "side_wall" else "x"),
                    )[0],
                ),
                4,
            ),
            "inverted_posts": tuple(sorted(inverted_posts)),
            "housing_material": params.housing_material,
            "resonator_material": params.resonator_material or params.housing_material,
            "screw_material": params.screw_material,
            "waveport_deembed": params.waveport_deembed,
            "housing_outer_bounds_xy_mm": (
                (round(outer_x_min, 6), round(outer_y_min, 6)),
                (round(outer_x_max, 6), round(outer_y_max, 6)),
            ),
            **(
                {
                    "housing_outer_polygon_xy_mm": tuple(
                        (round(px, 6), round(py, 6)) for px, py in ct_stepped_plan.outer_polygon_xy
                    ),
                    "ct_top_apex_x_spans_mm": tuple(
                        (round(ax0, 6), round(ax1, 6))
                        for _ar, ax0, ax1, _cxa, _px0, _px1 in ct_stepped_plan.top_apex_boxes
                    ),
                    "ct_bot_apex_x_spans_mm": tuple(
                        (round(ax0, 6), round(ax1, 6))
                        for _ar, ax0, ax1, _cxa, _px0, _px1 in ct_stepped_plan.bot_apex_boxes
                    ),
                }
                if ct_stepped_plan is not None
                else {}
            ),
            "cavity_centers_xy_mm": tuple(centers_xy),
            "cross_coupling_centerlines_xy_mm": tuple(cross_centerlines),
            "dfm_summary": dfm_summary,
            "mechanical_fasteners": mechanical_fasteners,
        },
    )


# ---------------------------------------------------------------------------
# Builder 2: Microstrip Bandpass Filter (Parallel Coupled-Line & Hairpin)
# ---------------------------------------------------------------------------


def build_microstrip_filter_model(params: Microstrip3DParams) -> Filter3DModel:
    """Build parametric 3D microstrip coupled-line or hairpin bandpass filter solid model."""
    from bridge_em.microstrip_3d import build_microstrip_filter_model as _build_ms_impl

    return _build_ms_impl(params)


# ---------------------------------------------------------------------------
# Export 1: ISO 10303-21 STEP AP214 Manifold Solid B-Rep Writer
# Extracted cleanly to bridge_em.step_export and re-exported here for backwards compatibility.
# ---------------------------------------------------------------------------


def export_step_string(model: Filter3DModel, *, use_cadquery: bool = True) -> str:
    """Export ``Filter3DModel`` as a strictly valid ISO 10303-21 STEP AP214 string."""
    from bridge_em.step_export import export_step_string as _export_step_impl

    return _export_step_impl(model, use_cadquery=use_cadquery)


# ---------------------------------------------------------------------------
# Export 2: AutoCAD DXF (AC1009 / R12 Metric Millimetres) 3-View Engineering Drawing
# Extracted cleanly to bridge_em.dxf_export and re-exported here for backwards compatibility.
# ---------------------------------------------------------------------------


def export_dxf_string(
    model: Filter3DModel,
    *,
    three_view: bool = True,
    include_assembly_ref: bool = True,
) -> str:
    """Export 3-view (or top-down) mechanical/photolithography AutoCAD DXF (AC1009, mm)."""
    from bridge_em.dxf_export import export_dxf_string as _export_dxf_impl

    return _export_dxf_impl(
        model,
        three_view=three_view,
        include_assembly_ref=include_assembly_ref,
    )


# ---------------------------------------------------------------------------
# Export 3: JSON-Serializable Three.js BufferGeometry Scene Payload
# ---------------------------------------------------------------------------


def model_to_three_mesh_dict(
    model: Filter3DModel,
    *,
    verify_watertight: bool = True,
    binary_buffers: bool = False,
) -> dict[str, Any]:
    """Serialize ``Filter3DModel`` to a JSON-ready Three.js scene dictionary.

    When ``binary_buffers=True``, packs vertex positions/normals as little-endian IEEE-754
    float32 Base64 (``positions_f32_b64``, ``normals_f32_b64``) and triangle indices as
    little-endian uint16/uint32 Base64 (``indices_u16_b64`` or ``indices_u32_b64``), cutting
    payload size by ~2x-3x and eliminating JSON float formatting/parsing overhead.
    """
    if not isinstance(model, Filter3DModel) or not model.parts:
        raise ValueError("model must be a non-empty Filter3DModel.")

    bmin, bmax = model.bounding_box_mm
    size = [
        round(bmax[0] - bmin[0], 6),
        round(bmax[1] - bmin[1], 6),
        round(bmax[2] - bmin[2], 6),
    ]

    total_triangles = 0
    all_watertight = True
    parts_payload: list[dict[str, Any]] = []

    for part in model.parts:
        n_tris = len(part.indices) // 3
        total_triangles += n_tris
        if verify_watertight and all_watertight:
            if not verify_mesh_watertight(part.positions, part.indices):
                all_watertight = False

        part_entry: dict[str, Any] = {
            "id": part.id,
            "name": part.name,
            "category": part.category,
            "material": part.material,
            "color": part.color,
            "opacity": round(float(part.opacity), 4),
            "cutaway_hide": bool(part.cutaway_hide),
        }

        if binary_buffers:
            pos_f32 = np.asarray(part.positions, dtype="<f4")
            norm_f32 = np.asarray(part.normals, dtype="<f4")
            idx_i64 = np.asarray(part.indices, dtype=np.int64)
            part_entry["positions_f32_b64"] = base64.b64encode(pos_f32.tobytes()).decode("ascii")
            part_entry["normals_f32_b64"] = base64.b64encode(norm_f32.tobytes()).decode("ascii")
            if idx_i64.size == 0 or int(idx_i64.max()) < 65536:
                part_entry["indices_u16_b64"] = base64.b64encode(
                    idx_i64.astype("<u2").tobytes()
                ).decode("ascii")
            else:
                part_entry["indices_u32_b64"] = base64.b64encode(
                    idx_i64.astype("<u4").tobytes()
                ).decode("ascii")
        else:
            part_entry["positions"] = np.round(np.asarray(part.positions, dtype=np.float64), 6).tolist()
            part_entry["normals"] = np.round(np.asarray(part.normals, dtype=np.float64), 6).tolist()
            part_entry["indices"] = np.asarray(part.indices, dtype=np.int64).tolist()

        parts_payload.append(part_entry)

    out: dict[str, Any] = {
        "filter_kind": model.filter_kind,
        "order": int(model.order),
        "bounding_box_mm": {
            "min": [round(float(c), 6) for c in bmin],
            "max": [round(float(c), 6) for c in bmax],
            "size": size,
        },
        "total_triangles": int(total_triangles),
        "watertight": bool(all_watertight),
        "metadata": dict(model.metadata),
        "parts": parts_payload,
    }
    if binary_buffers:
        out["mesh_encoding"] = "f32_b64"
    return out
