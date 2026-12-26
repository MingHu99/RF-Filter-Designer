"""Standard coaxial cavity 3D layout builders (Inline, Open-Channel, U-Folded CQ)."""

from __future__ import annotations

import math

from bridge_em.coax_dielectric import resolve_coax_top_dielectric
from bridge_em.primitives_3d import (
    BoxPrimitive3D,
    PartMesh3D,
    _make_part,
)
from bridge_em.coax_params import (
    _clamp,
    CoaxialCavity3DParams,
    _CoaxialPalette,
    _post_max_radius,
    resolve_iris_thicknesses,
    resolve_iris_heights,
    resolve_iris_screw_depths,
    resolve_tuning_screw_diameters,
    resolve_iris_screw_diameters,
    resolve_feedthrough_dims,
    resolve_coax_use_zx_split,
    resolve_housing_wall_thicknesses,
)

from bridge_em.coax_subassemblies_3d import (
    _clamp_wall_port_z,
    _floor_port_offset,
    _append_panel_with_circular_holes,
    _append_circular_cavity_corner_wedges,
    _append_square_cavity_corner_fillets,
    _resolve_cross_coupling_screw_depth,
    _append_top_coupling_screw,
    _append_resonator_and_screw,
    _append_coaxial_port_assembly,
    _append_inline_cross_coupling_bridges,
    _plan_inline_cross_coupling_bridges,
    _append_flyover_capacitive_cross_probe,
    _dedupe_holes_uvr,
)


def _resolve_effective_iris_heights(params: CoaxialCavity3DParams) -> tuple[float, ...]:
    """Resolve per-iris window heights (mm), honoring partial heights < cavity_height_mm when set."""
    n_ir = max(0, int(params.order) - 1)
    h = float(params.cavity_height_mm)
    if params.channel_mode == "open_channel":
        return (h,) * n_ir
    raw_hs = getattr(params, "iris_heights_mm", None)
    if raw_hs is not None and len(raw_hs) == n_ir:
        return tuple(_clamp(float(v), 0.1, h) for v in raw_hs)
    return resolve_iris_heights(params)


def _avoid_inline_septum_wall_x_collision(
    cx_nom: float,
    cy_sc: float,
    r_guard: float,
    wall_x_spans: list[tuple[float, float]],
    centers_xy: list[tuple[float, float]],
    x_min_in: float,
    x_max_in: float,
) -> float:
    """Shift non-adjacent inline cross_coupling_screw X clear of intermediate septum wall_x_spans."""
    cx = cx_nom
    for wx0, wx1 in wall_x_spans:
        if wx0 - r_guard < cx < wx1 + r_guard:
            cand_l = wx0 - r_guard
            cand_r = wx1 + r_guard
            valid: list[tuple[float, float]] = []
            for cand in (cand_l, cand_r):
                if not (x_min_in + r_guard <= cand <= x_max_in - r_guard):
                    continue
                if any(ox0 - r_guard < cand < ox1 + r_guard for ox0, ox1 in wall_x_spans):
                    continue
                min_post_d = min(math.hypot(cand - rx, cy_sc - ry) for rx, ry in centers_xy)
                valid.append((min_post_d - 0.1 * abs(cand - cx_nom), cand))
            if valid:
                cx = max(valid, key=lambda item: item[0])[1]
            else:
                cx = cand_r if cx_nom >= 0.5 * (wx0 + wx1) else cand_l
            break
    return cx


def _build_inline_coaxial_parts(
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    inverted_posts: set[int],
) -> tuple[list[PartMesh3D], list[tuple[float, float]], list[tuple[tuple[float, float], tuple[float, float]]]]:
    n = params.order
    w = params.cavity_width_mm
    h = params.cavity_height_mm
    iris_ts = resolve_iris_thicknesses(params)
    iris_hs = _resolve_effective_iris_heights(params)
    walls = resolve_housing_wall_thicknesses(params)
    t_x_in = walls["t_x_in"]
    t_x_out = walls["t_x_out"]
    t_y_neg = walls["t_y_neg"]
    t_y_pos = walls["t_y_pos"]
    t_z_bot = walls["t_z_bot"]
    t_z_top = walls["t_z_top"]
    raw_tap_in, raw_tap_out = params.tap_heights_mm
    in_inverted = 0 in inverted_posts
    out_inverted = (n - 1) in inverted_posts
    tap_in = (
        _clamp(h - raw_tap_in, max(0.25, h - params.rod_lengths_mm[0] + 0.12), h - 0.25)
        if in_inverted
        else raw_tap_in
    )
    tap_out = (
        _clamp(h - raw_tap_out, max(0.25, h - params.rod_lengths_mm[-1] + 0.12), h - 0.25)
        if out_inverted
        else raw_tap_out
    )

    ft = resolve_feedthrough_dims(params)
    r_hole = max(float(ft["r_diel"]), float(ft["r_sleeve"]))
    raw_port_in, raw_port_out = (
        params.port_heights_mm if params.port_heights_mm is not None else (tap_in, tap_out)
    )
    port_in = _clamp_wall_port_z(raw_port_in, h, r_hole)
    port_out = _clamp_wall_port_z(raw_port_out, h, r_hole)

    is_open_channel = params.channel_mode == "open_channel"
    s_end_in, s_end_out = (
        params.end_wall_clearances_mm if params.end_wall_clearances_mm is not None else (0.5 * w, 0.5 * w)
    )
    if is_open_channel:
        pitches = params.post_spacings_mm or (w,) * (n - 1)
        inner_len_x = s_end_in + sum(pitches) + s_end_out
        x_min_in = -0.5 * inner_len_x
        x_max_in = 0.5 * inner_len_x
        y_min_in = -0.5 * w
        y_max_in = 0.5 * w
        wall_x_spans: list[tuple[float, float]] = []
        centers_xy: list[tuple[float, float]] = []
        acc_x = x_min_in + s_end_in
        for i in range(n):
            centers_xy.append((acc_x, 0.0))
            if i < n - 1:
                acc_x += pitches[i]
    else:
        inner_len_x = n * w + sum(iris_ts)
        x_min_in = -0.5 * inner_len_x
        x_max_in = 0.5 * inner_len_x
        y_min_in = -0.5 * w
        y_max_in = 0.5 * w

        cur_x = x_min_in
        cav_x_spans: list[tuple[float, float]] = []
        wall_x_spans = []
        for i in range(n):
            cav_x_spans.append((cur_x, cur_x + w))
            cur_x += w
            if i < n - 1:
                t_k = iris_ts[i]
                wall_x_spans.append((cur_x, cur_x + t_k))
                cur_x += t_k

        centers_xy = [(0.5 * (x0 + x1), 0.0) for x0, x1 in cav_x_spans]
    cx_first = centers_xy[0][0]
    cx_last = centers_xy[-1][0]

    left_holes_yz: list[tuple[float, float, float]] = []
    right_holes_yz: list[tuple[float, float, float]] = []
    front_holes_zx: list[tuple[float, float, float]] = []
    floor_holes_xy: list[tuple[float, float, float]] = []

    if params.port_face == "end_wall":
        left_holes_yz.append((0.0, port_in, r_hole))
        right_holes_yz.append((0.0, port_out, r_hole))
    elif params.port_face == "side_wall":
        front_holes_zx.append((port_in, cx_first, r_hole))
        front_holes_zx.append((port_out, cx_last, r_hole))
    else:
        off_in = _floor_port_offset(
            params=params,
            rod_len=params.rod_lengths_mm[0],
            teflon_r=r_hole,
            post_inverted=in_inverted,
        )
        off_out = _floor_port_offset(
            params=params,
            rod_len=params.rod_lengths_mm[-1],
            teflon_r=r_hole,
            post_inverted=out_inverted,
        )
        floor_holes_xy.append((cx_first - off_in, 0.0, r_hole))
        floor_holes_xy.append((cx_last + off_out, 0.0, r_hole))

    # Bottom-mounted tuning screw bores for inverted posts (zero solid overlap with housing_floor)
    tuning_screw_diams = resolve_tuning_screw_diameters(params)
    iris_screw_diams = resolve_iris_screw_diameters(params)
    cross_screw_default_d = (
        float(params.iris_screw_diameter_mm)
        if params.iris_screw_diameter_mm is not None
        else float(params.tuning_screw_diameter_mm)
    )
    for i, (cx, cy) in enumerate(centers_xy):
        if i in inverted_posts and params.tuning_screw_depths_mm[i] > 0.005:
            _bore_r_i = (0.5 * tuning_screw_diams[i]) / math.cos(math.pi / 16.0) + 0.02
            floor_holes_xy.append((cx, cy, _bore_r_i))

    parts: list[PartMesh3D] = []
    lid_holes_xy: list[tuple[float, float, float]] = []

    # Determine fabrication split architecture:
    # - Inline interdigital (inverted_posts non-empty, tuning screws on BOTH +Z and -Z) -> smooth flat ZX
    #   side cover plate (category='lid') on -Y or +Y, while top & bottom walls are monolithic fixed frame.
    # - Inline combline / same-side tuning screws (inverted_posts empty, ALL tuning screws on +Z) ->
    #   removable XY top cover lid (category='lid') on the +Z tuning-screw face!
    use_zx_split = resolve_coax_use_zx_split(params, inverted_posts)
    zx_cover_side = "+y" if params.port_face == "side_wall" else "-y"
    body_y_min = y_min_in if (use_zx_split and zx_cover_side == "-y") else (y_min_in - t_y_neg)
    body_y_max = y_max_in if (use_zx_split and zx_cover_side == "+y") else (y_max_in + t_y_pos)

    # 1. Outer Housing Shell (Monolithic Body + Removable Smooth ZX Side Cover or XY Top Lid)
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_floor",
        name_prefix="Cavity Housing Floor",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="z",
        u_min=x_min_in - t_x_in,
        u_max=x_max_in + t_x_out,
        v_min=body_y_min,
        v_max=body_y_max,
        w_min=-t_z_bot,
        w_max=0.0,
        holes_uvr=floor_holes_xy,
        dxf_layer="OUTLINE",
        dxf_emit=(not use_zx_split and len(floor_holes_xy) == 0),
    )
    if use_zx_split and zx_cover_side == "+y":
        parts.append(
            _make_part(
                part_id="housing_lid_side_zx",
                name=f"Removable Smooth ZX Side Cover Plate (+Y, t={t_y_pos:.2f} mm)",
                category="lid",
                material=palette.lid_material,
                color=palette.lid_color,
                opacity=0.32,
                cutaway_hide=True,
                primitives=[
                    BoxPrimitive3D(
                        x_min_in - t_x_in,
                        y_max_in,
                        -t_z_bot,
                        x_max_in + t_x_out,
                        y_max_in + t_y_pos,
                        h + t_z_top,
                        dxf_layer="CAVITY_WALLS",
                    )
                ],
            )
        )
    else:
        parts.append(
            _make_part(
                part_id="housing_wall_back",
                name="Cavity Back Wall",
                category="housing",
                material=palette.housing_material,
                color=palette.housing_color,
                primitives=[
                    BoxPrimitive3D(
                        x_min_in - t_x_in,
                        y_max_in,
                        0.0,
                        x_max_in + t_x_out,
                        y_max_in + t_y_pos,
                        h,
                        dxf_layer="CAVITY_WALLS",
                    )
                ],
            )
        )
    if use_zx_split and zx_cover_side == "-y":
        parts.append(
            _make_part(
                part_id="housing_lid_side_zx",
                name=f"Removable Smooth ZX Side Cover Plate (-Y, t={t_y_neg:.2f} mm)",
                category="lid",
                material=palette.lid_material,
                color=palette.lid_color,
                opacity=0.32,
                cutaway_hide=True,
                primitives=[
                    BoxPrimitive3D(
                        x_min_in - t_x_in,
                        y_min_in - t_y_neg,
                        -t_z_bot,
                        x_max_in + t_x_out,
                        y_min_in,
                        h + t_z_top,
                        dxf_layer="CAVITY_WALLS",
                    )
                ],
            )
        )
    else:
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix="housing_wall_front",
            name_prefix="Cavity Front Inspection Wall",
            category="housing",
            material=palette.housing_material,
            color=palette.housing_color,
            axis="y",
            u_min=0.0,
            u_max=h,
            v_min=x_min_in - t_x_in,
            v_max=x_max_in + t_x_out,
            w_min=y_min_in - t_y_neg,
            w_max=y_min_in,
            holes_uvr=front_holes_zx,
            cutaway_hide=(not use_zx_split),
            dxf_layer="CAVITY_WALLS",
            dxf_emit=True,
        )
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_left",
        name_prefix="Cavity Input End Wall",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="x",
        u_min=y_min_in,
        u_max=y_max_in,
        v_min=0.0,
        v_max=h,
        w_min=x_min_in - t_x_in,
        w_max=x_min_in,
        holes_uvr=left_holes_yz,
        dxf_layer="CAVITY_WALLS",
        dxf_emit=True,
    )
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_right",
        name_prefix="Cavity Output End Wall",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="x",
        u_min=y_min_in,
        u_max=y_max_in,
        v_min=0.0,
        v_max=h,
        w_min=x_max_in,
        w_max=x_max_in + t_x_out,
        holes_uvr=right_holes_yz,
        dxf_layer="CAVITY_WALLS",
        dxf_emit=True,
    )

    # Pre-plan inline cross-coupling bridges & iris screw depths so septum fins/lintels never slice through them
    bridge_entries = [
        (ii, jj, w_c)
        for ii, jj, w_c in params.cross_iris
        if not (
            params.cross_coupling_style in ("reversed_post", "coupling_screw_window")
            and abs(ii - jj) == 1
        )
    ]
    _td_b1 = resolve_coax_top_dielectric(
        params,
        inverted_posts=inverted_posts,
        tuning_screw_diameters_mm=tuning_screw_diams,
    )
    _post_r_b1 = max(_post_max_radius(params, axis="x"), _post_max_radius(params, axis="y"))
    _td_r_b1 = 0.5 * _td_b1.od_mm if _td_b1.enabled else 0.0
    _bridge_clr_b1 = max(
        0.6 * max(2.0 * _post_r_b1, max(tuning_screw_diams)),
        max(_post_r_b1, _td_r_b1) + (0.20 if w < 5.0 else 0.35),
    )
    planned_bridges = _plan_inline_cross_coupling_bridges(
        cross_entries=bridge_entries,
        centers_xy=centers_xy,
        rod_lengths=params.rod_lengths_mm,
        cavity_height=h,
        clearance_r=_bridge_clr_b1,
        cavity_width=w,
        top_diel_thickness_mm=_td_b1.thickness_mm if _td_b1.enabled else 0.0,
        inverted_posts=inverted_posts,
    )
    iris_screw_ds = resolve_iris_screw_depths(params)
    d_cross_adj = (
        _resolve_cross_coupling_screw_depth(params)
        if params.cross_coupling_style == "coupling_screw_window"
        else 0.0
    )
    adj_cross_walls_pre = {
        min(ii, jj)
        for ii, jj, _ in params.cross_iris
        if params.cross_coupling_style == "coupling_screw_window" and abs(ii - jj) == 1
    }

    def _emit_notched_septum_fin(
        *,
        base_id: str,
        base_name: str,
        ix0_f: float,
        ix1_f: float,
        fy0: float,
        fy1: float,
        fz0: float,
        fz1: float,
        notches_yz: list[tuple[float, float, float]],
        dxf_emit_fin: bool = True,
    ) -> None:
        if fy1 - fy0 <= 1e-4 or fz1 - fz0 <= 1e-4:
            return
        active_notches = [
            (max(fy0, ny0), min(fy1, ny1), max(fz0, nz0))
            for ny0, ny1, nz0 in notches_yz
            if min(fy1, ny1) - max(fy0, ny0) > 1e-4 and nz0 < fz1 - 1e-4
        ]
        if not active_notches:
            parts.append(
                _make_part(
                    part_id=base_id,
                    name=base_name,
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(
                            ix0_f,
                            fy0,
                            fz0,
                            ix1_f,
                            fy1,
                            fz1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=dxf_emit_fin,
                        )
                    ],
                )
            )
            return
        # Merge overlapping Y-notches into a single clean 3-axis CNC top-open U-slot
        ny_lo = min(n_item[0] for n_item in active_notches)
        ny_hi = max(n_item[1] for n_item in active_notches)
        nz_lo = min(n_item[2] for n_item in active_notches)
        sub_boxes: list[tuple[str, str, float, float, float, float]] = []
        if ny_lo - fy0 > 1e-4:
            sub_boxes.append(("", "", fy0, ny_lo, fz0, fz1))
        if fy1 - ny_hi > 1e-4:
            sub_boxes.append(("_outer" if sub_boxes else "", " (Outer)", ny_hi, fy1, fz0, fz1))
        if nz_lo - fz0 > 1e-4:
            sub_boxes.append(("_sill" if sub_boxes else "", " (U-Slot Sill)", ny_lo, ny_hi, fz0, nz_lo))
        for s_tag, s_lbl, by0_s, by1_s, bz0_s, bz1_s in sub_boxes:
            parts.append(
                _make_part(
                    part_id=f"{base_id}{s_tag}",
                    name=f"{base_name}{s_lbl}",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(
                            ix0_f,
                            by0_s,
                            bz0_s,
                            ix1_f,
                            by1_s,
                            bz1_s,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=(dxf_emit_fin and bz0_s <= 1e-4),
                        )
                    ],
                )
            )

    # 2. Split 3-Axis CNC Iris Partition Walls + Optional Upper Partial-Height Lintels (omitted in open_channel)
    if not is_open_channel:
        for k in range(n - 1):
            iw = params.iris_widths_mm[k]
            ih_k = iris_hs[k]
            ix0, ix1 = wall_x_spans[k]
            half_ap = 0.5 * iw
            wall_notches: list[tuple[float, float, float]] = []
            for pl_b in planned_bridges:
                if bool(pl_b["is_inline_span"]) and ix1 > float(pl_b["x_lo"]) + 0.05 and ix0 < float(pl_b["x_hi"]) - 0.05:  # type: ignore[arg-type]
                    wall_notches.append(
                        (
                            float(pl_b["y_slot_lo"]),  # type: ignore[arg-type]
                            float(pl_b["y_slot_hi"]),  # type: ignore[arg-type]
                            float(pl_b["z_slot_bot"]),  # type: ignore[arg-type]
                        )
                    )
            _emit_notched_septum_fin(
                base_id=f"iris_wall_{k + 1}_back",
                base_name=f"Iris {k + 1}-{k + 2} Back Fin (w={iw:.2f}, t={ix1 - ix0:.2f} mm)",
                ix0_f=ix0,
                ix1_f=ix1,
                fy0=half_ap,
                fy1=y_max_in,
                fz0=0.0,
                fz1=h,
                notches_yz=wall_notches,
                dxf_emit_fin=True,
            )
            _emit_notched_septum_fin(
                base_id=f"iris_wall_{k + 1}_front",
                base_name=f"Iris {k + 1}-{k + 2} Front Fin (w={iw:.2f}, t={ix1 - ix0:.2f} mm)",
                ix0_f=ix0,
                ix1_f=ix1,
                fy0=y_min_in,
                fy1=-half_ap,
                fz0=0.0,
                fz1=h,
                notches_yz=wall_notches,
                dxf_emit_fin=True,
            )
            if iw > 1e-6 and ih_k < h - 1e-4:
                eff_sc_d = d_cross_adj if k in adj_cross_walls_pre else iris_screw_ds[k]
                lintel_holes: list[tuple[float, float, float]] = []
                if eff_sc_d > 0.05 and (h - eff_sc_d) < h - 1e-4:
                    sc_r_l = min(0.5 * iris_screw_diams[k], max(0.22, 0.38 * iw))
                    bore_r_l = sc_r_l / math.cos(math.pi / 16.0) + 0.02
                    lintel_holes.append((0.5 * (ix0 + ix1), 0.0, bore_r_l))
                if lintel_holes:
                    _append_panel_with_circular_holes(
                        parts=parts,
                        part_id_prefix=f"iris_wall_{k + 1}_lintel",
                        name_prefix=f"Iris {k + 1}-{k + 2} Upper Lintel (z={ih_k:.2f}..{h:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.iris_color,
                        axis="z",
                        u_min=ix0,
                        u_max=ix1,
                        v_min=-half_ap,
                        v_max=half_ap,
                        w_min=ih_k,
                        w_max=h,
                        holes_uvr=lintel_holes,
                        dxf_layer="CAVITY_WALLS",
                        dxf_emit=False,
                    )
                else:
                    _emit_notched_septum_fin(
                        base_id=f"iris_wall_{k + 1}_lintel",
                        base_name=f"Iris {k + 1}-{k + 2} Upper Lintel (z={ih_k:.2f}..{h:.2f} mm)",
                        ix0_f=ix0,
                        ix1_f=ix1,
                        fy0=-half_ap,
                        fy1=half_ap,
                        fz0=ih_k,
                        fz1=h,
                        notches_yz=wall_notches,
                        dxf_emit_fin=False,
                    )

    # 3. Circular Bore Corner Wedges OR Square Cavity CNC End-Mill Corner Fillets
    if is_open_channel:
        if params.cavity_corner_radius_mm > 1e-4:
            open_end = (r_hole, h) if params.port_face == "end_wall" else 0.0
            _append_square_cavity_corner_fillets(
                parts=parts,
                cavity_index=0,
                cx=0.0,
                cy=0.0,
                cavity_w=w,
                cavity_h=h,
                corner_radius_mm=params.cavity_corner_radius_mm,
                open_east=open_end,
                open_north=0.0,
                open_west=open_end,
                open_south=0.0,
                palette=palette,
                half_len_x=0.5 * inner_len_x,
            )
    elif params.cross_section == "circular" or (
        params.cross_section == "square" and params.cavity_corner_radius_mm > 1e-4
    ):
        for i, (cx, cy) in enumerate(centers_xy):
            open_w: float | tuple[float, float] = (
                (0.5 * params.iris_widths_mm[i - 1], iris_hs[i - 1])
                if i > 0
                else ((r_hole, h) if params.port_face == "end_wall" else 0.0)
            )
            open_e: float | tuple[float, float] = (
                (0.5 * params.iris_widths_mm[i], iris_hs[i])
                if i < n - 1
                else ((r_hole, h) if params.port_face == "end_wall" else 0.0)
            )
            open_s: float | tuple[float, float] = (
                (r_hole, h)
                if ((i == 0 or i == n - 1) and params.port_face == "side_wall")
                else 0.0
            )
            if params.cross_section == "circular":
                _append_circular_cavity_corner_wedges(
                    parts=parts,
                    cavity_index=i,
                    cx=cx,
                    cy=cy,
                    cavity_w=w,
                    cavity_h=h,
                    open_east=open_e,
                    open_north=0.0,
                    open_west=open_w,
                    open_south=open_s,
                    palette=palette,
                )
            else:
                _append_square_cavity_corner_fillets(
                    parts=parts,
                    cavity_index=i,
                    cx=cx,
                    cy=cy,
                    cavity_w=w,
                    cavity_h=h,
                    corner_radius_mm=params.cavity_corner_radius_mm,
                    open_east=open_e,
                    open_north=0.0,
                    open_west=open_w,
                    open_south=open_s,
                    palette=palette,
                )

    # 4. Resonator Posts & Tuning Screws (upright or top-lid inverted)
    for i, (cx, cy) in enumerate(centers_xy):
        _append_resonator_and_screw(
            parts=parts,
            params=params,
            palette=palette,
            index=i,
            cx=cx,
            cy=cy,
            inverted=(i in inverted_posts),
        )
        if i not in inverted_posts and params.tuning_screw_depths_mm[i] > 0.005:
            _bore_r_i = (0.5 * tuning_screw_diams[i]) / math.cos(math.pi / 16.0) + 0.02
            lid_holes_xy.append((cx, cy, _bore_r_i))

    # 4b. Main Inter-Cavity Iris Coupling Tuning Screws & Inline Cross-Coupling Screws
    adjacent_cross_screw_walls: set[int] = set()
    if params.cross_coupling_style == "coupling_screw_window" and params.cross_iris:
        d_cross = _resolve_cross_coupling_screw_depth(params)
        seen_cross_pairs: set[tuple[int, int]] = set()
        for ii, jj, w_c in params.cross_iris:
            ci, cj = (ii, jj) if ii < jj else (jj, ii)
            if (ci, cj) in seen_cross_pairs:
                continue
            seen_cross_pairs.add((ci, cj))
            if cj - ci == 1:
                adjacent_cross_screw_walls.add(ci)
                cx_sc = 0.5 * (centers_xy[ci][0] + centers_xy[cj][0])
                cy_sc = 0.0
                sc_diam_cross = iris_screw_diams[ci]
            else:
                cx_nom = 0.5 * (centers_xy[ci][0] + centers_xy[cj][0])
                cy_sc = 0.32 * w
                sc_diam_cross = cross_screw_default_d
                sc_r_est = min(0.5 * sc_diam_cross, max(0.22, 0.38 * w_c))
                r_guard = sc_r_est * 1.68 + (0.15 if w < 5.0 else 0.25)
                cx_sc = _avoid_inline_septum_wall_x_collision(
                    cx_nom,
                    cy_sc,
                    r_guard,
                    wall_x_spans,
                    centers_xy,
                    x_min_in,
                    x_max_in,
                )
            sc_x, sc_y, sc_r = _append_top_coupling_screw(
                parts=parts,
                part_id=f"cross_coupling_screw_{ci + 1}_{cj + 1}",
                name=f"Cross-Coupling {ci + 1}-{cj + 1} Tuning Screw (D={sc_diam_cross:.2f}, d={d_cross:.2f} mm)",
                cx=cx_sc,
                cy=cy_sc,
                depth_mm=d_cross,
                cavity_h=h,
                wall_t=t_z_top,
                screw_diameter_mm=sc_diam_cross,
                aperture_width_mm=w_c,
                screw_material=palette.screw_material,
                screw_color=palette.screw_color,
            )
            lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    iris_screw_ds = resolve_iris_screw_depths(params)
    for k in range(n - 1):
        if k in adjacent_cross_screw_walls:
            continue
        iw = params.iris_widths_mm[k]
        if iw <= 1e-6:
            continue
        d_main = iris_screw_ds[k]
        if d_main <= 0.05:
            continue
        mx = 0.5 * (centers_xy[k][0] + centers_xy[k + 1][0])
        my = 0.5 * (centers_xy[k][1] + centers_xy[k + 1][1])
        sc_x, sc_y, sc_r = _append_top_coupling_screw(
            parts=parts,
            part_id=f"iris_coupling_screw_{k + 1}_{k + 2}",
            name=f"Iris {k + 1}-{k + 2} Coupling Screw (D={iris_screw_diams[k]:.2f}, d={d_main:.2f} mm)",
            cx=mx,
            cy=my,
            depth_mm=d_main,
            cavity_h=h,
            wall_t=t_z_top,
            screw_diameter_mm=iris_screw_diams[k],
            aperture_width_mm=iw,
            screw_material=palette.screw_material,
            screw_color=palette.screw_color,
        )
        lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    # 5. Optional Inline Cross-Coupling Bridges + PTFE Insulating Standoffs/Bushings
    _wall_spans_ap = (
        [(wall_x_spans[k][0], wall_x_spans[k][1], params.iris_widths_mm[k]) for k in range(n - 1)]
        if not is_open_channel
        else []
    )
    _append_inline_cross_coupling_bridges(
        parts=parts,
        cross_entries=bridge_entries,
        centers_xy=centers_xy,
        rod_lengths=params.rod_lengths_mm,
        cavity_height=h,
        clearance_r=_bridge_clr_b1,
        cavity_width=w,
        top_diel_thickness_mm=_td_b1.thickness_mm if _td_b1.enabled else 0.0,
        inverted_posts=inverted_posts,
        wall_spans_and_apertures=_wall_spans_ap,
    )
    cross_centerlines = [
        (centers_xy[ii], centers_xy[jj]) for ii, jj, _ in params.cross_iris
    ]

    # 6. Input & Output Port Assemblies
    if params.port_face == "end_wall":
        p1_mount, p1_dir = ("wall", "-x")
        p2_mount, p2_dir = ("wall", "+x")
    elif params.port_face == "side_wall":
        p1_mount, p1_dir = ("wall", "-y")
        p2_mount, p2_dir = ("wall", "-y")
    else:
        p1_mount, p1_dir = ("floor", "-x")
        p2_mount, p2_dir = ("floor", "+x")

    _append_coaxial_port_assembly(
        parts=parts,
        params=params,
        palette=palette,
        port_index=1,
        part_prefix="port1",
        mount_kind=p1_mount,  # type: ignore[arg-type]
        outward_dir=p1_dir,  # type: ignore[arg-type]
        cx_cav=cx_first,
        cy_cav=0.0,
        rod_len=params.rod_lengths_mm[0],
        tap_z=tap_in,
        port_z=port_in,
        post_inverted=in_inverted,
        raw_tap_h=raw_tap_in,
        wall_dist_mm=(s_end_in if (is_open_channel and params.port_face == "end_wall") else None),
    )
    _append_coaxial_port_assembly(
        parts=parts,
        params=params,
        palette=palette,
        port_index=2,
        part_prefix="port2",
        mount_kind=p2_mount,  # type: ignore[arg-type]
        outward_dir=p2_dir,  # type: ignore[arg-type]
        cx_cav=cx_last,
        cy_cav=0.0,
        rod_len=params.rod_lengths_mm[-1],
        tap_z=tap_out,
        port_z=port_out,
        post_inverted=out_inverted,
        raw_tap_h=raw_tap_out,
        wall_dist_mm=(s_end_out if (is_open_channel and params.port_face == "end_wall") else None),
    )

    # 7. Top Wall (+Z): Monolithic Fixed Housing Top Wall (for ZX side-cover split) or Removable XY Top Lid
    if use_zx_split:
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix="housing_top_wall",
            name_prefix="Cavity Monolithic Top Wall",
            category="housing",
            material=palette.housing_material,
            color=palette.housing_color,
            axis="z",
            u_min=x_min_in - t_x_in,
            u_max=x_max_in + t_x_out,
            v_min=body_y_min,
            v_max=body_y_max,
            w_min=h,
            w_max=h + t_z_top,
            holes_uvr=_dedupe_holes_uvr(lid_holes_xy),
            opacity=1.0,
            cutaway_hide=False,
            dxf_layer="OUTLINE",
            dxf_emit=False,
        )
    else:
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix="housing_lid_top",
            name_prefix=f"Removable Top Cover Lid (t={t_z_top:.2f} mm)",
            category="lid",
            material=palette.lid_material,
            color=palette.lid_color,
            axis="z",
            u_min=x_min_in - t_x_in,
            u_max=x_max_in + t_x_out,
            v_min=y_min_in - t_y_neg,
            v_max=y_max_in + t_y_pos,
            w_min=h,
            w_max=h + t_z_top,
            holes_uvr=_dedupe_holes_uvr(lid_holes_xy),
            opacity=0.32,
            cutaway_hide=True,
            dxf_layer="OUTLINE",
            dxf_emit=False,
        )

    return parts, centers_xy, cross_centerlines



def _build_folded_coaxial_parts(
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    inverted_posts: set[int],
) -> tuple[list[PartMesh3D], list[tuple[float, float]], list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Build 2-row U-folded canonical coaxial cavity block for orders >= 4 (even 2xK or odd centered-apex)."""
    n = params.order
    is_odd = (n % 2 == 1)
    n_pairs = n // 2
    n_cols = n_pairs + (1 if is_odd else 0)
    w = params.cavity_width_mm
    h = params.cavity_height_mm
    iris_ts = resolve_iris_thicknesses(params)
    iris_hs = _resolve_effective_iris_heights(params)
    t_col = [iris_ts[c] for c in range(n_cols - 1)]
    t_mid = float(params.iris_thickness_mm) if is_odd else iris_ts[n_pairs - 1]
    walls = resolve_housing_wall_thicknesses(params)
    t_x_in = walls["t_x_in"]
    t_x_out = walls["t_x_out"]
    t_y_neg = walls["t_y_neg"]
    t_y_pos = walls["t_y_pos"]
    t_z_bot = walls["t_z_bot"]
    t_z_top = walls["t_z_top"]

    inner_len_x = n_cols * w + sum(t_col)
    inner_len_y = 2.0 * w + t_mid
    x_min_in = -0.5 * inner_len_x
    x_max_in = 0.5 * inner_len_x
    y_min_in = -0.5 * inner_len_y
    y_max_in = 0.5 * inner_len_y

    cy_back = 0.5 * (w + t_mid)
    cy_front = -0.5 * (w + t_mid)
    raw_tap_in, raw_tap_out = params.tap_heights_mm
    in_inverted = 0 in inverted_posts
    out_inverted = (n - 1) in inverted_posts
    tap_in = (
        _clamp(h - raw_tap_in, max(0.25, h - params.rod_lengths_mm[0] + 0.12), h - 0.25)
        if in_inverted
        else raw_tap_in
    )
    tap_out = (
        _clamp(h - raw_tap_out, max(0.25, h - params.rod_lengths_mm[-1] + 0.12), h - 0.25)
        if out_inverted
        else raw_tap_out
    )

    ft = resolve_feedthrough_dims(params)
    r_hole = max(float(ft["r_diel"]), float(ft["r_sleeve"]))
    raw_port_in, raw_port_out = (
        params.port_heights_mm if params.port_heights_mm is not None else (tap_in, tap_out)
    )
    port_in = _clamp_wall_port_z(raw_port_in, h, r_hole)
    port_out = _clamp_wall_port_z(raw_port_out, h, r_hole)

    cur_x = x_min_in
    col_x_spans: list[tuple[float, float]] = []
    col_wall_x_spans: list[tuple[float, float]] = []
    for c in range(n_cols):
        col_x_spans.append((cur_x, cur_x + w))
        cur_x += w
        if c < n_cols - 1:
            col_wall_x_spans.append((cur_x, cur_x + t_col[c]))
            cur_x += t_col[c]

    centers_xy: list[tuple[float, float]] = []
    for i in range(n):
        if i < n_pairs:
            col = i
            cy = cy_back
        elif is_odd and i == n_pairs:
            col = n_pairs
            cy = 0.0
        else:
            col = n - 1 - i
            cy = cy_front
        cx = 0.5 * (col_x_spans[col][0] + col_x_spans[col][1])
        centers_xy.append((cx, cy))
    cx_col0 = centers_xy[0][0]

    left_holes_yz: list[tuple[float, float, float]] = []
    back_holes_zx: list[tuple[float, float, float]] = []
    front_holes_zx: list[tuple[float, float, float]] = []
    floor_holes_xy: list[tuple[float, float, float]] = []

    if params.port_face == "end_wall":
        left_holes_yz.append((cy_front, port_out, r_hole))
        left_holes_yz.append((cy_back, port_in, r_hole))
    elif params.port_face == "side_wall":
        # Cavity 1 outer side wall is +Y (back); Cavity N outer side wall is -Y (front)
        back_holes_zx.append((port_in, cx_col0, r_hole))
        front_holes_zx.append((port_out, cx_col0, r_hole))
    else:
        off_in = _floor_port_offset(
            params=params,
            rod_len=params.rod_lengths_mm[0],
            teflon_r=r_hole,
            post_inverted=in_inverted,
        )
        off_out = _floor_port_offset(
            params=params,
            rod_len=params.rod_lengths_mm[-1],
            teflon_r=r_hole,
            post_inverted=out_inverted,
        )
        floor_holes_xy.append((cx_col0 - off_in, cy_back, r_hole))
        floor_holes_xy.append((cx_col0 - off_out, cy_front, r_hole))

    # Bottom-mounted tuning screw bores for inverted posts (zero solid overlap with housing_floor)
    tuning_screw_diams = resolve_tuning_screw_diameters(params)
    iris_screw_diams = resolve_iris_screw_diameters(params)
    cross_screw_default_d = (
        float(params.iris_screw_diameter_mm)
        if params.iris_screw_diameter_mm is not None
        else float(params.tuning_screw_diameter_mm)
    )
    for i, (cx, cy) in enumerate(centers_xy):
        if i in inverted_posts and params.tuning_screw_depths_mm[i] > 0.005:
            _bore_r_i = (0.5 * tuning_screw_diams[i]) / math.cos(math.pi / 16.0) + 0.02
            floor_holes_xy.append((cx, cy, _bore_r_i))

    parts: list[PartMesh3D] = []
    lid_holes_xy: list[tuple[float, float, float]] = []

    # 1. Outer Housing Shell + Removable Cutaway Lid & Front Inspection Wall
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_floor",
        name_prefix="Folded Cavity Housing Floor",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="z",
        u_min=x_min_in - t_x_in,
        u_max=x_max_in + t_x_out,
        v_min=y_min_in - t_y_neg,
        v_max=y_max_in + t_y_pos,
        w_min=-t_z_bot,
        w_max=0.0,
        holes_uvr=floor_holes_xy,
        dxf_layer="OUTLINE",
        dxf_emit=(len(floor_holes_xy) == 0),
    )
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_back",
        name_prefix="Folded Cavity Back Wall",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="y",
        u_min=0.0,
        u_max=h,
        v_min=x_min_in - t_x_in,
        v_max=x_max_in + t_x_out,
        w_min=y_max_in,
        w_max=y_max_in + t_y_pos,
        holes_uvr=back_holes_zx,
        dxf_layer="CAVITY_WALLS",
        dxf_emit=True,
    )
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_front",
        name_prefix="Folded Cavity Front Inspection Wall",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="y",
        u_min=0.0,
        u_max=h,
        v_min=x_min_in - t_x_in,
        v_max=x_max_in + t_x_out,
        w_min=y_min_in - t_y_neg,
        w_max=y_min_in,
        holes_uvr=front_holes_zx,
        cutaway_hide=True,
        dxf_layer="CAVITY_WALLS",
        dxf_emit=True,
    )
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_left",
        name_prefix="Folded Cavity Port End Wall",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="x",
        u_min=y_min_in,
        u_max=y_max_in,
        v_min=0.0,
        v_max=h,
        w_min=x_min_in - t_x_in,
        w_max=x_min_in,
        holes_uvr=left_holes_yz,
        dxf_layer="CAVITY_WALLS",
        dxf_emit=True,
    )
    parts.append(
        _make_part(
            part_id="housing_wall_right",
            name="Folded Cavity Turnaround End Wall",
            category="housing",
            material=palette.housing_material,
            color=palette.housing_color,
            primitives=[
                BoxPrimitive3D(
                    x_max_in,
                    y_min_in,
                    0.0,
                    x_max_in + t_x_out,
                    y_max_in,
                    h,
                    dxf_layer="CAVITY_WALLS",
                )
            ],
        )
    )

    # 2. Sequential Irises in Back Row (0 .. n_pairs - 2, full-height 3-axis CNC)
    for c in range(n_pairs - 1):
        iw = params.iris_widths_mm[c]
        ix0, ix1 = col_wall_x_spans[c]
        if iw <= 1e-6:
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{c + 1}_solid",
                    name=f"Partition Wall {c + 1}-{c + 2} Solid (t={ix1 - ix0:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(ix0, 0.5 * t_mid, 0.0, ix1, y_max_in, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            continue
        parts.append(
            _make_part(
                part_id=f"iris_wall_{c + 1}_outer",
                name=f"Iris {c + 1}-{c + 2} Outer Fin (w={iw:.2f}, t={ix1 - ix0:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=palette.iris_color,
                primitives=[
                    BoxPrimitive3D(
                        ix0, cy_back + 0.5 * iw, 0.0, ix1, y_max_in, h, dxf_layer="CAVITY_WALLS"
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"iris_wall_{c + 1}_inner",
                name=f"Iris {c + 1}-{c + 2} Inner Fin (w={iw:.2f}, t={ix1 - ix0:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=palette.iris_color,
                primitives=[
                    BoxPrimitive3D(
                        ix0, 0.5 * t_mid, 0.0, ix1, cy_back - 0.5 * iw, h, dxf_layer="CAVITY_WALLS"
                    )
                ],
            )
        )
        if iris_hs[c] < h - 1e-4:
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{c + 1}_lintel",
                    name=f"Iris {c + 1}-{c + 2} Upper Lintel (z={iris_hs[c]:.2f}..{h:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(
                            ix0,
                            cy_back - 0.5 * iw,
                            iris_hs[c],
                            ix1,
                            cy_back + 0.5 * iw,
                            h,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=False,
                        )
                    ],
                )
            )

    # 3. Sequential Irises in Front Row (k = n - n_pairs .. n - 2, right-to-left)
    for k in range(n - n_pairs, n - 1):
        iw = params.iris_widths_mm[k]
        col_right = n - 1 - k
        col_left = col_right - 1
        ix0, ix1 = col_wall_x_spans[col_left]
        if iw <= 1e-6:
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{k + 1}_solid",
                    name=f"Partition Wall {k + 1}-{k + 2} Solid (t={ix1 - ix0:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(ix0, y_min_in, 0.0, ix1, -0.5 * t_mid, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            continue
        parts.append(
            _make_part(
                part_id=f"iris_wall_{k + 1}_inner",
                name=f"Iris {k + 1}-{k + 2} Inner Fin (w={iw:.2f}, t={ix1 - ix0:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=palette.iris_color,
                primitives=[
                    BoxPrimitive3D(
                        ix0,
                        cy_front + 0.5 * iw,
                        0.0,
                        ix1,
                        -0.5 * t_mid,
                        h,
                        dxf_layer="CAVITY_WALLS",
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"iris_wall_{k + 1}_outer",
                name=f"Iris {k + 1}-{k + 2} Outer Fin (w={iw:.2f}, t={ix1 - ix0:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=palette.iris_color,
                primitives=[
                    BoxPrimitive3D(
                        ix0,
                        y_min_in,
                        0.0,
                        ix1,
                        cy_front - 0.5 * iw,
                        h,
                        dxf_layer="CAVITY_WALLS",
                    )
                ],
            )
        )
        if iris_hs[k] < h - 1e-4:
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{k + 1}_lintel",
                    name=f"Iris {k + 1}-{k + 2} Upper Lintel (z={iris_hs[k]:.2f}..{h:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(
                            ix0,
                            cy_front - 0.5 * iw,
                            iris_hs[k],
                            ix1,
                            cy_front + 0.5 * iw,
                            h,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=False,
                        )
                    ],
                )
            )

    # 3b. Odd-Order Centered Apex Turnaround Column & Staggered Dual-Row Irises
    iw_odd_up_eff = 0.0
    iw_odd_lo_eff = 0.0
    y_up_mid = 0.25 * (w + t_mid)
    y_lo_mid = -0.25 * (w + t_mid)
    if is_odd:
        ax0, ax1 = col_x_spans[n_pairs]
        ix0, ix1 = col_wall_x_spans[n_pairs - 1]
        # Solid CNC billet filler blocks flanking centered apex cavity (y in [-w/2, +w/2])
        parts.append(
            _make_part(
                part_id="apex_filler_back",
                name="Apex Column Back CNC Filler Block",
                category="housing",
                material=palette.housing_material,
                color=palette.housing_color,
                primitives=[BoxPrimitive3D(ax0, 0.5 * w, 0.0, ax1, y_max_in, h, dxf_layer="CAVITY_WALLS")],
            )
        )
        parts.append(
            _make_part(
                part_id="apex_filler_front",
                name="Apex Column Front CNC Filler Block",
                category="housing",
                material=palette.housing_material,
                color=palette.housing_color,
                primitives=[BoxPrimitive3D(ax0, y_min_in, 0.0, ax1, -0.5 * w, h, dxf_layer="CAVITY_WALLS")],
            )
        )
        # Turnaround vertical septum wall non-overlapping outer caps + central T-pillar
        parts.append(
            _make_part(
                part_id="apex_septum_top_cap",
                name="Apex Turnaround Septum Back Cap",
                category="iris_wall",
                material=palette.housing_material,
                color=palette.housing_color,
                primitives=[BoxPrimitive3D(ix0, 0.5 * w, 0.0, ix1, y_max_in, h, dxf_layer="CAVITY_WALLS")],
            )
        )
        parts.append(
            _make_part(
                part_id="apex_septum_bot_cap",
                name="Apex Turnaround Septum Front Cap",
                category="iris_wall",
                material=palette.housing_material,
                color=palette.housing_color,
                primitives=[BoxPrimitive3D(ix0, y_min_in, 0.0, ix1, -0.5 * w, h, dxf_layer="CAVITY_WALLS")],
            )
        )
        parts.append(
            _make_part(
                part_id="apex_septum_center_pillar",
                name="Apex Turnaround Central Pillar",
                category="iris_wall",
                material=palette.housing_material,
                color=palette.housing_color,
                primitives=[BoxPrimitive3D(ix0, -0.5 * t_mid, 0.0, ix1, 0.5 * t_mid, h, dxf_layer="CAVITY_WALLS")],
            )
        )
        ov_span = max(0.2, 0.5 * w - 0.5 * t_mid)
        min_fin = 0.15 if w < 5.0 else 0.35
        k_up = n_pairs - 1
        k_lo = n_pairs
        iw_odd_up_eff = min(float(params.iris_widths_mm[k_up]), max(0.0, ov_span - 2.0 * min_fin))
        iw_odd_lo_eff = min(float(params.iris_widths_mm[k_lo]), max(0.0, ov_span - 2.0 * min_fin))
        if iw_odd_up_eff <= 1e-6:
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{k_up + 1}_solid",
                    name=f"Turnaround Septum {k_up + 1}-{k_up + 2} Solid",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[BoxPrimitive3D(ix0, 0.5 * t_mid, 0.0, ix1, 0.5 * w, h, dxf_layer="CAVITY_WALLS")],
                )
            )
        else:
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{k_up + 1}_outer",
                    name=f"Turnaround Iris {k_up + 1}-{k_up + 2} Outer Fin (w={iw_odd_up_eff:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(ix0, y_up_mid + 0.5 * iw_odd_up_eff, 0.0, ix1, 0.5 * w, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{k_up + 1}_inner",
                    name=f"Turnaround Iris {k_up + 1}-{k_up + 2} Inner Fin (w={iw_odd_up_eff:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(ix0, 0.5 * t_mid, 0.0, ix1, y_up_mid - 0.5 * iw_odd_up_eff, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
        if iw_odd_lo_eff <= 1e-6:
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{k_lo + 1}_solid",
                    name=f"Turnaround Septum {k_lo + 1}-{k_lo + 2} Solid",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[BoxPrimitive3D(ix0, -0.5 * w, 0.0, ix1, -0.5 * t_mid, h, dxf_layer="CAVITY_WALLS")],
                )
            )
        else:
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{k_lo + 1}_inner",
                    name=f"Turnaround Iris {k_lo + 1}-{k_lo + 2} Inner Fin (w={iw_odd_lo_eff:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(ix0, y_lo_mid + 0.5 * iw_odd_lo_eff, 0.0, ix1, -0.5 * t_mid, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{k_lo + 1}_outer",
                    name=f"Turnaround Iris {k_lo + 1}-{k_lo + 2} Outer Fin (w={iw_odd_lo_eff:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(ix0, -0.5 * w, 0.0, ix1, y_lo_mid - 0.5 * iw_odd_lo_eff, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )

    # 4. Central Longitudinal Partition Wall + Turnaround Iris + Cross-Coupling (Iris OR Probe)
    facing_cross_map: dict[int, float] = {}
    extra_cross: list[tuple[int, int, float]] = []
    for ii, jj, w_c in params.cross_iris:
        a, b = (ii, jj) if ii < jj else (jj, ii)
        if a < n_pairs and b == n - 1 - a and (is_odd or a < n_pairs - 1):
            facing_cross_map[a] = w_c
        else:
            extra_cross.append((ii, jj, w_c))

    central_openings: dict[int, tuple[float, float]] = {}
    for c in range(n_pairs):
        cx0, cx1 = col_x_spans[c]
        cx_mid = 0.5 * (cx0 + cx1)
        if c < n_pairs - 1:
            px0, px1 = col_wall_x_spans[c]
            parts.append(
                _make_part(
                    part_id=f"center_pillar_{c + 1}",
                    name=f"Central Partition Pillar {c + 1}",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(
                            px0,
                            -0.5 * t_mid,
                            0.0,
                            px1,
                            0.5 * t_mid,
                            h,
                            dxf_layer="CAVITY_WALLS",
                        )
                    ],
                )
            )

        if (not is_odd) and c == n_pairs - 1:
            iw_turn = params.iris_widths_mm[n_pairs - 1]
            ih_turn = iris_hs[n_pairs - 1]
            if iw_turn <= 1e-6:
                central_openings[c] = (0.0, 0.0)
                parts.append(
                    _make_part(
                        part_id=f"center_wall_{c + 1}",
                        name=f"Central Partition Wall {c + 1} Solid",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.housing_color,
                        primitives=[
                            BoxPrimitive3D(cx0, -0.5 * t_mid, 0.0, cx1, 0.5 * t_mid, h, dxf_layer="CAVITY_WALLS")
                        ],
                    )
                )
            else:
                central_openings[c] = (0.5 * iw_turn, ih_turn)
                parts.append(
                    _make_part(
                        part_id=f"iris_wall_{n_pairs}_left",
                        name=f"Turnaround Iris {n_pairs}-{n_pairs + 1} Left Fin (w={iw_turn:.2f}, t={t_mid:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.iris_color,
                        primitives=[
                            BoxPrimitive3D(
                                cx0,
                                -0.5 * t_mid,
                                0.0,
                                cx_mid - 0.5 * iw_turn,
                                0.5 * t_mid,
                                h,
                                dxf_layer="CAVITY_WALLS",
                            )
                        ],
                    )
                )
                parts.append(
                    _make_part(
                        part_id=f"iris_wall_{n_pairs}_right",
                        name=f"Turnaround Iris {n_pairs}-{n_pairs + 1} Right Fin (w={iw_turn:.2f}, t={t_mid:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.iris_color,
                        primitives=[
                            BoxPrimitive3D(
                                cx_mid + 0.5 * iw_turn,
                                -0.5 * t_mid,
                                0.0,
                                cx1,
                                0.5 * t_mid,
                                h,
                                dxf_layer="CAVITY_WALLS",
                            )
                        ],
                    )
                )
                if ih_turn < h - 1e-4:
                    parts.append(
                        _make_part(
                            part_id=f"iris_wall_{n_pairs}_lintel",
                            name=f"Turnaround Iris {n_pairs}-{n_pairs + 1} Upper Lintel (z={ih_turn:.2f}..{h:.2f} mm)",
                            category="iris_wall",
                            material=palette.housing_material,
                            color=palette.iris_color,
                            primitives=[
                                BoxPrimitive3D(
                                    cx_mid - 0.5 * iw_turn,
                                    -0.5 * t_mid,
                                    ih_turn,
                                    cx_mid + 0.5 * iw_turn,
                                    0.5 * t_mid,
                                    h,
                                    dxf_layer="CAVITY_WALLS",
                                    dxf_emit=False,
                                )
                            ],
                        )
                    )
        elif c in facing_cross_map:
            w_cross = facing_cross_map[c]
            res_back = c
            res_front = n - 1 - c
            if params.cross_coupling_style in (
                "inductive_iris",
                "reversed_post",
                "coupling_screw_window",
            ):
                central_openings[c] = (0.5 * w_cross, h)
                parts.append(
                    _make_part(
                        part_id=f"cross_iris_{c + 1}_{n - c}_left",
                        name=f"Cross Iris {c + 1}-{n - c} Left Fin (w={w_cross:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color="#38bdf8",
                        primitives=[
                            BoxPrimitive3D(
                                cx0,
                                -0.5 * t_mid,
                                0.0,
                                cx_mid - 0.5 * w_cross,
                                0.5 * t_mid,
                                h,
                                dxf_layer="CAVITY_WALLS",
                            )
                        ],
                    )
                )
                parts.append(
                    _make_part(
                        part_id=f"cross_iris_{c + 1}_{n - c}_right",
                        name=f"Cross Iris {c + 1}-{n - c} Right Fin (w={w_cross:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color="#38bdf8",
                        primitives=[
                            BoxPrimitive3D(
                                cx_mid + 0.5 * w_cross,
                                -0.5 * t_mid,
                                0.0,
                                cx1,
                                0.5 * t_mid,
                                h,
                                dxf_layer="CAVITY_WALLS",
                            )
                        ],
                    )
                )
                if params.cross_coupling_style == "coupling_screw_window":
                    d_cross = _resolve_cross_coupling_screw_depth(params)
                    sc_x, sc_y, sc_r = _append_top_coupling_screw(
                        parts=parts,
                        part_id=f"cross_coupling_screw_{c + 1}_{n - c}",
                        name=(
                            f"Cross-Coupling {c + 1}-{n - c} Tuning Screw "
                            f"(d={d_cross:.2f} mm)"
                        ),
                        cx=cx_mid,
                        cy=0.0,
                        depth_mm=d_cross,
                        cavity_h=h,
                        wall_t=t_z_top,
                        screw_diameter_mm=cross_screw_default_d,
                        aperture_width_mm=w_cross,
                        screw_material=palette.screw_material,
                        screw_color=palette.screw_color,
                    )
                    lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))
            else:
                # V5.1 3-axis CNC Top-Open U-Slot in central septum wall (zero horizontal blind drilling!)
                d_bore_wall = min(4.2, 0.35 * w, 0.5 * h)
                r_bore_wall = 0.5 * d_bore_wall
                z_probe = _clamp(
                    0.76 * min(params.rod_lengths_mm[res_back], params.rod_lengths_mm[res_front]),
                    r_bore_wall + 0.5,
                    h - r_bore_wall - 0.5,
                )
                z_slot_bot = max(0.5, z_probe - r_bore_wall)
                central_openings[c] = (r_bore_wall, h)
                parts.append(
                    _make_part(
                        part_id=f"center_wall_{c + 1}_left",
                        name=f"Central Partition Wall {c + 1} Left (U-Slot)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.housing_color,
                        primitives=[
                            BoxPrimitive3D(
                                cx0,
                                -0.5 * t_mid,
                                0.0,
                                cx_mid - r_bore_wall,
                                0.5 * t_mid,
                                h,
                                dxf_layer="CAVITY_WALLS",
                            )
                        ],
                    )
                )
                parts.append(
                    _make_part(
                        part_id=f"center_wall_{c + 1}_right",
                        name=f"Central Partition Wall {c + 1} Right (U-Slot)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.housing_color,
                        primitives=[
                            BoxPrimitive3D(
                                cx_mid + r_bore_wall,
                                -0.5 * t_mid,
                                0.0,
                                cx1,
                                0.5 * t_mid,
                                h,
                                dxf_layer="CAVITY_WALLS",
                            )
                        ],
                    )
                )
                parts.append(
                    _make_part(
                        part_id=f"center_wall_{c + 1}_sill",
                        name=f"Central Partition Wall {c + 1} U-Slot Sill (z=0..{z_slot_bot:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.housing_color,
                        primitives=[
                            BoxPrimitive3D(
                                cx_mid - r_bore_wall,
                                -0.5 * t_mid,
                                0.0,
                                cx_mid + r_bore_wall,
                                0.5 * t_mid,
                                z_slot_bot,
                                dxf_layer="CAVITY_WALLS",
                                dxf_emit=False,
                            )
                        ],
                    )
                )
                _append_flyover_capacitive_cross_probe(
                    parts=parts,
                    params=params,
                    col_idx=c,
                    res_back_idx=res_back,
                    res_front_idx=res_front,
                    cx_mid=cx_mid,
                    cy_back=cy_back,
                    cy_front=cy_front,
                    w_cross=w_cross,
                    z_probe=z_probe,
                    r_bore_wall=r_bore_wall,
                    t_mid=t_mid,
                    inverted_posts=inverted_posts,
                )
        else:
            central_openings[c] = (0.0, 0.0)
            parts.append(
                _make_part(
                    part_id=f"center_wall_{c + 1}",
                    name=f"Central Partition Wall {c + 1}",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(
                            cx0,
                            -0.5 * t_mid,
                            0.0,
                            cx1,
                            0.5 * t_mid,
                            h,
                            dxf_layer="CAVITY_WALLS",
                        )
                    ],
                )
            )

    # 5. Circular Bore Corner Wedges OR Square Cavity CNC End-Mill Corner Fillets
    if params.cross_section == "circular" or (
        params.cross_section == "square" and params.cavity_corner_radius_mm > 1e-4
    ):
        for i, (cx, cy) in enumerate(centers_xy):
            if i < n_pairs:
                col = i
                open_w: float | tuple[float, float] = (
                    (0.5 * params.iris_widths_mm[col - 1], iris_hs[col - 1])
                    if col > 0
                    else ((r_hole, h) if params.port_face == "end_wall" else 0.0)
                )
                if col < n_pairs - 1:
                    open_e: float | tuple[float, float] = (0.5 * params.iris_widths_mm[col], iris_hs[col])
                elif is_odd and iw_odd_up_eff > 1e-6:
                    open_e = (min(0.5 * w - 0.05, cy_back - (y_up_mid - 0.5 * iw_odd_up_eff)), h)
                else:
                    open_e = 0.0
                open_n: float | tuple[float, float] = (
                    (r_hole, h) if (i == 0 and params.port_face == "side_wall") else 0.0
                )
                open_s: float | tuple[float, float] = central_openings.get(col, (0.0, 0.0))
            elif is_odd and i == n_pairs:
                max_w_ext = max(
                    (y_up_mid + 0.5 * iw_odd_up_eff) if iw_odd_up_eff > 1e-6 else 0.0,
                    abs(y_lo_mid - 0.5 * iw_odd_lo_eff) if iw_odd_lo_eff > 1e-6 else 0.0,
                )
                open_w = (min(0.5 * w - 0.05, max_w_ext), h) if max_w_ext > 1e-6 else 0.0
                open_e = 0.0
                open_n = 0.0
                open_s = 0.0
            else:
                col = n - 1 - i
                open_w = (
                    (0.5 * params.iris_widths_mm[i], iris_hs[i])
                    if col > 0
                    else ((r_hole, h) if params.port_face == "end_wall" else 0.0)
                )
                if col < n_pairs - 1:
                    open_e = (0.5 * params.iris_widths_mm[i - 1], iris_hs[i - 1])
                elif is_odd and iw_odd_lo_eff > 1e-6:
                    open_e = (min(0.5 * w - 0.05, (y_lo_mid + 0.5 * iw_odd_lo_eff) - cy_front), h)
                else:
                    open_e = 0.0
                open_n = central_openings.get(col, (0.0, 0.0))
                open_s = (r_hole, h) if (i == n - 1 and params.port_face == "side_wall") else 0.0

            if params.cross_section == "circular":
                _append_circular_cavity_corner_wedges(
                    parts=parts,
                    cavity_index=i,
                    cx=cx,
                    cy=cy,
                    cavity_w=w,
                    cavity_h=h,
                    open_east=open_e,
                    open_north=open_n,
                    open_west=open_w,
                    open_south=open_s,
                    palette=palette,
                )
            else:
                _append_square_cavity_corner_fillets(
                    parts=parts,
                    cavity_index=i,
                    cx=cx,
                    cy=cy,
                    cavity_w=w,
                    cavity_h=h,
                    corner_radius_mm=params.cavity_corner_radius_mm,
                    open_east=open_e,
                    open_north=open_n,
                    open_west=open_w,
                    open_south=open_s,
                    palette=palette,
                )

    # 6. Resonator Posts & Tuning Screws along U-Folded Path (upright or top-lid inverted)
    for i, (cx, cy) in enumerate(centers_xy):
        _append_resonator_and_screw(
            parts=parts,
            params=params,
            palette=palette,
            index=i,
            cx=cx,
            cy=cy,
            inverted=(i in inverted_posts),
        )
        if i not in inverted_posts and params.tuning_screw_depths_mm[i] > 0.005:
            _bore_r_i = (0.5 * tuning_screw_diams[i]) / math.cos(math.pi / 16.0) + 0.02
            lid_holes_xy.append((cx, cy, _bore_r_i))

    # 6b. Main Inter-Cavity Iris Coupling Tuning Screws (per-iris independent) & Extra Cross-Coupling Screws
    iris_screw_ds = resolve_iris_screw_depths(params)
    for k in range(n - 1):
        d_main = iris_screw_ds[k]
        iw = (
            iw_odd_up_eff
            if (is_odd and k == n_pairs - 1)
            else (iw_odd_lo_eff if (is_odd and k == n_pairs) else params.iris_widths_mm[k])
        )
        if d_main <= 0.05 or iw <= 1e-6:
            continue
        mx = 0.5 * (centers_xy[k][0] + centers_xy[k + 1][0])
        my = 0.5 * (centers_xy[k][1] + centers_xy[k + 1][1])
        sc_x, sc_y, sc_r = _append_top_coupling_screw(
            parts=parts,
            part_id=f"iris_coupling_screw_{k + 1}_{k + 2}",
            name=f"Iris {k + 1}-{k + 2} Coupling Screw (D={iris_screw_diams[k]:.2f}, d={d_main:.2f} mm)",
            cx=mx,
            cy=my,
            depth_mm=d_main,
            cavity_h=h,
            wall_t=t_z_top,
            screw_diameter_mm=iris_screw_diams[k],
            aperture_width_mm=iw,
            screw_material=palette.screw_material,
            screw_color=palette.screw_color,
        )
        lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    if params.cross_coupling_style == "coupling_screw_window" and extra_cross:
        d_cross = _resolve_cross_coupling_screw_depth(params)
        seen_extra: set[tuple[int, int]] = set()
        for ii, jj, w_c in extra_cross:
            ci, cj = (ii, jj) if ii < jj else (jj, ii)
            if (ci, cj) in seen_extra:
                continue
            seen_extra.add((ci, cj))
            mx = 0.5 * (centers_xy[ci][0] + centers_xy[cj][0])
            my = 0.5 * (centers_xy[ci][1] + centers_xy[cj][1])
            if any(
                math.hypot(mx - rx, my - ry) < 0.75 * params.rod_diameter_mm + 1.5
                for rx, ry in centers_xy
            ):
                my += 0.32 * w if my >= 0.0 else -0.32 * w
            sc_x, sc_y, sc_r = _append_top_coupling_screw(
                parts=parts,
                part_id=f"cross_coupling_screw_{ci + 1}_{cj + 1}",
                name=f"Cross-Coupling {ci + 1}-{cj + 1} Tuning Screw (D={cross_screw_default_d:.2f}, d={d_cross:.2f} mm)",
                cx=mx,
                cy=my,
                depth_mm=d_cross,
                cavity_h=h,
                wall_t=t_z_top,
                screw_diameter_mm=cross_screw_default_d,
                aperture_width_mm=w_c,
                screw_material=palette.screw_material,
                screw_color=palette.screw_color,
            )
            lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    _td_b2 = resolve_coax_top_dielectric(
        params,
        inverted_posts=inverted_posts,
        tuning_screw_diameters_mm=tuning_screw_diams,
    )
    _post_r_b2 = max(_post_max_radius(params, axis="x"), _post_max_radius(params, axis="y"))
    _td_r_b2 = 0.5 * _td_b2.od_mm if _td_b2.enabled else 0.0
    _append_inline_cross_coupling_bridges(
        parts=parts,
        cross_entries=extra_cross,
        centers_xy=centers_xy,
        rod_lengths=params.rod_lengths_mm,
        cavity_height=h,
        clearance_r=max(
            0.6 * max(2.0 * _post_r_b2, max(tuning_screw_diams)),
            max(_post_r_b2, _td_r_b2) + (0.20 if w < 5.0 else 0.35),
        ),
        cavity_width=w,
        top_diel_thickness_mm=_td_b2.thickness_mm if _td_b2.enabled else 0.0,
        inverted_posts=inverted_posts,
    )
    cross_centerlines = [
        (centers_xy[ii], centers_xy[jj]) for ii, jj, _ in params.cross_iris
    ]

    # 7. Input & Output Port Assemblies on Cavity 1 and Cavity N
    if params.port_face == "end_wall":
        p1_mount, p1_dir = ("wall", "-x")
        p2_mount, p2_dir = ("wall", "-x")
    elif params.port_face == "side_wall":
        p1_mount, p1_dir = ("wall", "+y")
        p2_mount, p2_dir = ("wall", "-y")
    else:
        p1_mount, p1_dir = ("floor", "-x")
        p2_mount, p2_dir = ("floor", "-x")

    _append_coaxial_port_assembly(
        parts=parts,
        params=params,
        palette=palette,
        port_index=1,
        part_prefix="port1",
        mount_kind=p1_mount,  # type: ignore[arg-type]
        outward_dir=p1_dir,  # type: ignore[arg-type]
        cx_cav=cx_col0,
        cy_cav=cy_back,
        rod_len=params.rod_lengths_mm[0],
        tap_z=tap_in,
        port_z=port_in,
        post_inverted=in_inverted,
        raw_tap_h=raw_tap_in,
    )
    _append_coaxial_port_assembly(
        parts=parts,
        params=params,
        palette=palette,
        port_index=2,
        part_prefix="port2",
        mount_kind=p2_mount,  # type: ignore[arg-type]
        outward_dir=p2_dir,  # type: ignore[arg-type]
        cx_cav=cx_col0,
        cy_cav=cy_front,
        rod_len=params.rod_lengths_mm[-1],
        tap_z=tap_out,
        port_z=port_out,
        post_inverted=out_inverted,
        raw_tap_h=raw_tap_out,
    )

    # 8. Drilled Removable XY Top Cover Lid (Folded/CQ always splits on XY top plane)
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_lid_top",
        name_prefix=f"Removable Top Cover Lid (t={t_z_top:.2f} mm)",
        category="lid",
        material=palette.lid_material,
        color=palette.lid_color,
        axis="z",
        u_min=x_min_in - t_x_in,
        u_max=x_max_in + t_x_out,
        v_min=y_min_in - t_y_neg,
        v_max=y_max_in + t_y_pos,
        w_min=h,
        w_max=h + t_z_top,
        holes_uvr=_dedupe_holes_uvr(lid_holes_xy),
        opacity=0.32,
        cutaway_hide=True,
        dxf_layer="OUTLINE",
        dxf_emit=False,
    )

    return parts, centers_xy, cross_centerlines

