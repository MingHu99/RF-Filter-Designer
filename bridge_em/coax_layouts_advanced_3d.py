"""Advanced coaxial cavity 3D layout builders (Box-Grid, Cul-de-Sac, Cascaded Triplet)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from bridge_em.primitives_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    PartMesh3D,
    _make_part,
)
from bridge_em.coax_params import (
    _clamp,
    CoaxialCavity3DParams,
    _CoaxialPalette,
    _post_radius_at_z,
    resolve_iris_thicknesses,
    resolve_iris_heights,
    resolve_iris_screw_depths,
    resolve_tuning_screw_diameters,
    resolve_iris_screw_diameters,
    resolve_cross_probe_pen,
    resolve_feedthrough_dims,
    resolve_cascaded_triplet_layout,
    resolve_housing_wall_thicknesses,
)

from bridge_em.coax_subassemblies_cross import CROSS_PROBE_MATERIAL
from bridge_em.coax_subassemblies_3d import (
    _clamp_wall_port_z,
    _floor_port_offset,
    _append_panel_with_circular_holes,
    _append_cutaway_wall_with_port_pads,
    _append_circular_cavity_corner_wedges,
    _append_square_cavity_corner_fillets,
    _resolve_cross_coupling_screw_depth,
    _resolve_mmwave_cross_probe_dims,
    _append_top_coupling_screw,
    _append_resonator_and_screw,
    _append_coaxial_port_assembly,
    _append_flyover_capacitive_cross_probe,
    _dedupe_holes_uvr,
)


def _new_quadrant_openings(n: int) -> list[dict[str, list[float]]]:
    """Initialize per-cavity per-quadrant [horiz_y_ext, vert_x_ext] opening trackers."""
    return [{"ne": [0.0, 0.0], "nw": [0.0, 0.0], "sw": [0.0, 0.0], "se": [0.0, 0.0]} for _ in range(n)]


def _record_quadrant_wall_opening(
    corners: dict[str, list[float]],
    cx: float,
    cy: float,
    side: str,
    u0: float,
    u1: float,
) -> None:
    """Record an opening interval [u0, u1] on wall ``side`` ('e'|'w'|'n'|'s') ONLY into overlapped quadrants."""
    lo, hi = (u0, u1) if u0 <= u1 else (u1, u0)
    if hi - lo <= 1e-6:
        return
    if side == "e":
        if hi > cy + 1e-6:
            corners["ne"][0] = max(corners["ne"][0], hi - cy)
        if lo < cy - 1e-6:
            corners["se"][0] = max(corners["se"][0], cy - lo)
    elif side == "w":
        if hi > cy + 1e-6:
            corners["nw"][0] = max(corners["nw"][0], hi - cy)
        if lo < cy - 1e-6:
            corners["sw"][0] = max(corners["sw"][0], cy - lo)
    elif side == "n":
        if hi > cx + 1e-6:
            corners["ne"][1] = max(corners["ne"][1], hi - cx)
        if lo < cx - 1e-6:
            corners["nw"][1] = max(corners["nw"][1], cx - lo)
    elif side == "s":
        if hi > cx + 1e-6:
            corners["se"][1] = max(corners["se"][1], hi - cx)
        if lo < cx - 1e-6:
            corners["sw"][1] = max(corners["sw"][1], cx - lo)


def _build_box_grid_coaxial_parts(
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    inverted_posts: set[int],
) -> tuple[list[PartMesh3D], list[tuple[float, float]], list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Build 2x(N/2) planar Box / Extended Box coaxial cavity block (even orders >= 4).

    Cavity numbering (0-based):
      * Back row (+Y): col c -> resonator 2*c     (1-based R1, R3, R5, ...)
      * Front row (-Y): col c -> resonator 2*c + 1 (1-based R2, R4, R6, ...)
    Port 1 attaches to R1 (col 0, +Y); Port 2 attaches to RN (col n_cols - 1, -Y).
    All couplings sit on shared orthogonal box walls (zero diagonal cross-couplings).
    """
    n = params.order
    n_cols = n // 2
    w = params.cavity_width_mm
    h = params.cavity_height_mm
    iris_ts = resolve_iris_thicknesses(params)
    iris_hs = resolve_iris_heights(params)
    t_default = float(params.iris_thickness_mm)
    t_col = [t_default for _ in range(n_cols - 1)]
    t_mid = iris_ts[0] if iris_ts else t_default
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
    tap_z_min = 0.10 if h < 5.0 else 0.25
    tap_top_clr = 0.08 if h < 5.0 else 0.12
    tap_in = (
        _clamp(h - raw_tap_in, max(tap_z_min, h - params.rod_lengths_mm[0] + tap_top_clr), h - tap_z_min)
        if in_inverted
        else _clamp(raw_tap_in, tap_z_min, max(tap_z_min, params.rod_lengths_mm[0] - tap_top_clr))
    )
    tap_out = (
        _clamp(h - raw_tap_out, max(tap_z_min, h - params.rod_lengths_mm[-1] + tap_top_clr), h - tap_z_min)
        if out_inverted
        else _clamp(raw_tap_out, tap_z_min, max(tap_z_min, params.rod_lengths_mm[-1] - tap_top_clr))
    )

    ft = resolve_feedthrough_dims(params)
    r_hole = max(float(ft["r_diel"]), float(ft["r_sleeve"]))
    r_bore_clr = r_hole / math.cos(math.pi / 16.0) + 0.02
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
        col = i // 2
        cy = cy_back if (i % 2 == 0) else cy_front
        cx = 0.5 * (col_x_spans[col][0] + col_x_spans[col][1])
        centers_xy.append((cx, cy))
    cx_col0 = centers_xy[0][0]
    cx_col_last = centers_xy[-1][0]

    left_holes_yz: list[tuple[float, float, float]] = []
    right_holes_yz: list[tuple[float, float, float]] = []
    back_holes_zx: list[tuple[float, float, float]] = []
    front_holes_zx: list[tuple[float, float, float]] = []
    floor_holes_xy: list[tuple[float, float, float]] = []

    if params.port_face == "end_wall":
        left_holes_yz.append((cy_back, port_in, r_bore_clr))
        right_holes_yz.append((cy_front, port_out, r_bore_clr))
    elif params.port_face == "side_wall":
        back_holes_zx.append((port_in, cx_col0, r_bore_clr))
        front_holes_zx.append((port_out, cx_col_last, r_bore_clr))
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
        floor_holes_xy.append((cx_col0 - off_in, cy_back, r_bore_clr))
        floor_holes_xy.append((cx_col_last + off_out, cy_front, r_bore_clr))

    tuning_screw_diams = resolve_tuning_screw_diameters(params)
    iris_screw_diams = resolve_iris_screw_diameters(params)
    iris_screw_ds = resolve_iris_screw_depths(params)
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
    neg_pairs = set(params.negative_cross_pairs)
    cross_map: dict[tuple[int, int], float] = {}
    for ii, jj, cw_val in params.cross_iris:
        a, b = (int(ii), int(jj)) if int(ii) < int(jj) else (int(jj), int(ii))
        cross_map[(a, b)] = float(cw_val)

    # 1. Outer Housing Shell (Left port1 wall, Right port2 wall, Back, Front, Floor)
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_floor",
        name_prefix="Box-Grid Cavity Housing Floor",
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
        name_prefix="Box-Grid Cavity Back Wall",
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
    _append_cutaway_wall_with_port_pads(
        parts=parts,
        part_id_prefix="housing_wall_front",
        name_prefix="Box-Grid Cavity Front Inspection Wall",
        material=palette.housing_material,
        color=palette.housing_color,
        x_min=x_min_in - t_x_in,
        x_max=x_max_in + t_x_out,
        y_min=y_min_in - t_y_neg,
        y_max=y_min_in,
        z_min=0.0,
        z_max=h,
        holes_zx=front_holes_zx,
        dxf_layer="CAVITY_WALLS",
        dxf_emit=True,
    )
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_left",
        name_prefix="Box-Grid Cavity Port 1 End Wall",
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
        name_prefix="Box-Grid Cavity Port 2 End Wall",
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

    def _append_x_rail_wall(
        pair_a: int,
        pair_b: int,
        ix0: float,
        ix1: float,
        y_lo: float,
        y_hi: float,
        cy_row: float,
    ) -> tuple[float, float]:
        iw = cross_map.get((pair_a, pair_b), 0.0)
        tag = f"{pair_a + 1}_{pair_b + 1}"
        if iw <= 1e-6:
            parts.append(
                _make_part(
                    part_id=f"box_rail_wall_{tag}_solid",
                    name=f"Box Rail Partition {pair_a + 1}-{pair_b + 1} Solid",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[BoxPrimitive3D(ix0, y_lo, 0.0, ix1, y_hi, h, dxf_layer="CAVITY_WALLS")],
                )
            )
            return (0.0, 0.0)
        is_neg = (pair_a, pair_b) in neg_pairs
        t_wall_x = ix1 - ix0
        if is_neg and params.cross_coupling_style == "capacitive_probe":
            # Top-open U-slot + X-oriented capacitive flying E-probe across inter-column septum
            r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot = _resolve_mmwave_cross_probe_dims(
                w, h, params.rod_lengths_mm[pair_a], params.rod_lengths_mm[pair_b]
            )
            parts.append(
                _make_part(
                    part_id=f"box_rail_wall_{tag}_outer",
                    name=f"Box Rail {pair_a + 1}-{pair_b + 1} Outer Wall (U-Slot)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(ix0, cy_row + r_bore_wall, 0.0, ix1, y_hi, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"box_rail_wall_{tag}_inner",
                    name=f"Box Rail {pair_a + 1}-{pair_b + 1} Inner Wall (U-Slot)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(ix0, y_lo, 0.0, ix1, cy_row - r_bore_wall, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"box_rail_wall_{tag}_sill",
                    name=f"Box Rail {pair_a + 1}-{pair_b + 1} U-Slot Sill (z=0..{z_slot_bot:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(
                            ix0, cy_row - r_bore_wall, 0.0, ix1, cy_row + r_bore_wall, z_slot_bot,
                            dxf_layer="CAVITY_WALLS", dxf_emit=False,
                        )
                    ],
                )
            )
            z_samples = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
            r_post_max = max(
                max(
                    _post_radius_at_z(
                        params,
                        params.rod_lengths_mm[pair_a],
                        (h - zs) if (pair_a in inverted_posts) else zs,
                        axis="x",
                    )
                    for zs in z_samples
                ),
                max(
                    _post_radius_at_z(
                        params,
                        params.rod_lengths_mm[pair_b],
                        (h - zs) if (pair_b in inverted_posts) else zs,
                        axis="x",
                    )
                    for zs in z_samples
                ),
            )
            pen = resolve_cross_probe_pen(params, pair_a, pair_b, r_post_max=r_post_max)
            x_probe_start = ix0 - pen
            probe_len = t_wall_x + 2.0 * pen
            _append_panel_with_circular_holes(
                parts=parts,
                part_id_prefix=f"cross_bushing_{pair_a + 1}_{pair_b + 1}",
                name_prefix=(
                    f"Cross-Coupling {pair_a + 1}-{pair_b + 1} "
                    f"Drop-In PTFE Insulator Block (U-Slot z={z_slot_bot:.2f}..{h:.2f} mm)"
                ),
                category="iris_wall",
                material="ptfe",
                color="#f1f5f9",
                axis="x",
                u_min=cy_row - r_bore_wall,
                u_max=cy_row + r_bore_wall,
                v_min=z_slot_bot,
                v_max=h,
                w_min=ix0,
                w_max=ix1,
                holes_uvr=((cy_row, z_probe, r_probe_hole),),
                opacity=0.88,
                dxf_layer="PORTS",
                dxf_emit=True,
            )
            parts.append(
                _make_part(
                    part_id=f"cross_probe_{tag}",
                    name=f"Cross-Coupling {pair_a + 1}-{pair_b + 1} Capacitive E-Probe (pen={pen:.2f} mm)",
                    category="iris_wall",
                    material=CROSS_PROBE_MATERIAL,
                    color="#fbbf24",
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(x_probe_start, cy_row, z_probe),
                            axis="x",
                            length=probe_len,
                            radius=r_probe,
                            segments=16,
                            dxf_layer="PORTS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            return (r_bore_wall, h)

        fin_color = "#38bdf8" if is_neg else palette.iris_color
        parts.append(
            _make_part(
                part_id=f"box_iris_{tag}_hi",
                name=f"Box Iris {pair_a + 1}-{pair_b + 1} Upper Fin (w={iw:.2f}, t={t_wall_x:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=fin_color,
                primitives=[
                    BoxPrimitive3D(ix0, cy_row + 0.5 * iw, 0.0, ix1, y_hi, h, dxf_layer="CAVITY_WALLS")
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"box_iris_{tag}_lo",
                name=f"Box Iris {pair_a + 1}-{pair_b + 1} Lower Fin (w={iw:.2f}, t={t_wall_x:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=fin_color,
                primitives=[
                    BoxPrimitive3D(ix0, y_lo, 0.0, ix1, cy_row - 0.5 * iw, h, dxf_layer="CAVITY_WALLS")
                ],
            )
        )
        d_sc = (
            _resolve_cross_coupling_screw_depth(params)
            if (is_neg and params.cross_coupling_style == "coupling_screw_window")
            else float(params.iris_coupling_screw_depth_mm)
        )
        if d_sc > 0.05:
            sc_x, sc_y, sc_r = _append_top_coupling_screw(
                parts=parts,
                part_id=f"box_coupling_screw_{tag}",
                name=f"Box Rail {pair_a + 1}-{pair_b + 1} Coupling Screw (d={d_sc:.2f} mm)",
                cx=0.5 * (ix0 + ix1),
                cy=cy_row,
                depth_mm=d_sc,
                cavity_h=h,
                wall_t=t_z_top,
                screw_diameter_mm=cross_screw_default_d,
                aperture_width_mm=iw,
                screw_material=palette.screw_material,
                screw_color=palette.screw_color,
            )
            lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))
        return (0.5 * iw, h)

    # 2 & 3. Horizontal Rail Irises along Back Row (+Y: 1-3, 3-5, ...) & Front Row (-Y: 2-4, 4-6, ...)
    back_rail_openings: dict[int, tuple[float, float]] = {}
    front_rail_openings: dict[int, tuple[float, float]] = {}
    for c in range(n_cols - 1):
        ix0, ix1 = col_wall_x_spans[c]
        back_rail_openings[c] = _append_x_rail_wall(
            2 * c, 2 * c + 2, ix0, ix1, 0.5 * t_mid, y_max_in, cy_back
        )
        front_rail_openings[c] = _append_x_rail_wall(
            2 * c + 1, 2 * c + 3, ix0, ix1, y_min_in, -0.5 * t_mid, cy_front
        )

    # 4. Central Partition Wall (Y=0) + Vertical Rung Irises (1-2, 3-4, 5-6, ...)
    central_openings: dict[int, tuple[float, float]] = {}
    for c in range(n_cols):
        cx0, cx1 = col_x_spans[c]
        cx_mid = 0.5 * (cx0 + cx1)
        if c < n_cols - 1:
            px0, px1 = col_wall_x_spans[c]
            parts.append(
                _make_part(
                    part_id=f"center_pillar_{c + 1}",
                    name=f"Central Partition Pillar {c + 1}",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(px0, -0.5 * t_mid, 0.0, px1, 0.5 * t_mid, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
        rung_idx = 2 * c
        iw_rung = float(params.iris_widths_mm[rung_idx]) if rung_idx < len(params.iris_widths_mm) else 0.0
        ih_rung = iris_hs[rung_idx] if rung_idx < len(iris_hs) else h
        is_neg_rung = (rung_idx, rung_idx + 1) in neg_pairs
        if iw_rung <= 1e-6:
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
        elif is_neg_rung and params.cross_coupling_style == "capacitive_probe":
            r_bore_wall, _r_p_rung, _r_ph_rung, z_probe, z_slot_bot = _resolve_mmwave_cross_probe_dims(
                w, h, params.rod_lengths_mm[rung_idx], params.rod_lengths_mm[rung_idx + 1]
            )
            central_openings[c] = (r_bore_wall, h)
            parts.append(
                _make_part(
                    part_id=f"center_wall_{c + 1}_left",
                    name=f"Central Partition Wall {c + 1} Left (U-Slot)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(cx0, -0.5 * t_mid, 0.0, cx_mid - r_bore_wall, 0.5 * t_mid, h, dxf_layer="CAVITY_WALLS")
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
                        BoxPrimitive3D(cx_mid + r_bore_wall, -0.5 * t_mid, 0.0, cx1, 0.5 * t_mid, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"center_wall_{c + 1}_sill",
                    name=f"Central Partition Wall {c + 1} U-Slot Sill",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(
                            cx_mid - r_bore_wall, -0.5 * t_mid, 0.0, cx_mid + r_bore_wall, 0.5 * t_mid, z_slot_bot,
                            dxf_layer="CAVITY_WALLS", dxf_emit=False,
                        )
                    ],
                )
            )
            _append_flyover_capacitive_cross_probe(
                parts=parts,
                params=params,
                col_idx=c,
                res_back_idx=rung_idx,
                res_front_idx=rung_idx + 1,
                cx_mid=cx_mid,
                cy_back=cy_back,
                cy_front=cy_front,
                w_cross=iw_rung,
                z_probe=z_probe,
                r_bore_wall=r_bore_wall,
                t_mid=t_mid,
                inverted_posts=inverted_posts,
            )
        else:
            central_openings[c] = (0.5 * iw_rung, ih_rung)
            rung_color = "#38bdf8" if is_neg_rung else palette.iris_color
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{rung_idx + 1}_left",
                    name=f"Box Rung Iris {rung_idx + 1}-{rung_idx + 2} Left Fin (w={iw_rung:.2f}, t={t_mid:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=rung_color,
                    primitives=[
                        BoxPrimitive3D(
                            cx0, -0.5 * t_mid, 0.0, cx_mid - 0.5 * iw_rung, 0.5 * t_mid, h, dxf_layer="CAVITY_WALLS"
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"iris_wall_{rung_idx + 1}_right",
                    name=f"Box Rung Iris {rung_idx + 1}-{rung_idx + 2} Right Fin (w={iw_rung:.2f}, t={t_mid:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=rung_color,
                    primitives=[
                        BoxPrimitive3D(
                            cx_mid + 0.5 * iw_rung, -0.5 * t_mid, 0.0, cx1, 0.5 * t_mid, h, dxf_layer="CAVITY_WALLS"
                        )
                    ],
                )
            )
            if ih_rung < h - 1e-4:
                parts.append(
                    _make_part(
                        part_id=f"iris_wall_{rung_idx + 1}_lintel",
                        name=f"Box Rung Iris {rung_idx + 1}-{rung_idx + 2} Upper Lintel (z={ih_rung:.2f}..{h:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=rung_color,
                        primitives=[
                            BoxPrimitive3D(
                                cx_mid - 0.5 * iw_rung,
                                -0.5 * t_mid,
                                ih_rung,
                                cx_mid + 0.5 * iw_rung,
                                0.5 * t_mid,
                                h,
                                dxf_layer="CAVITY_WALLS",
                                dxf_emit=False,
                            )
                        ],
                    )
                )
            d_rung = iris_screw_ds[rung_idx] if rung_idx < len(iris_screw_ds) else 0.0
            if is_neg_rung and params.cross_coupling_style == "coupling_screw_window":
                d_rung = max(d_rung, _resolve_cross_coupling_screw_depth(params))
            if d_rung > 0.05:
                sc_x, sc_y, sc_r = _append_top_coupling_screw(
                    parts=parts,
                    part_id=f"iris_coupling_screw_{rung_idx + 1}_{rung_idx + 2}",
                    name=f"Box Rung {rung_idx + 1}-{rung_idx + 2} Coupling Screw (D={iris_screw_diams[rung_idx]:.2f}, d={d_rung:.2f} mm)",
                    cx=cx_mid,
                    cy=0.0,
                    depth_mm=d_rung,
                    cavity_h=h,
                    wall_t=t_z_top,
                    screw_diameter_mm=iris_screw_diams[rung_idx],
                    aperture_width_mm=iw_rung,
                    screw_material=palette.screw_material,
                    screw_color=palette.screw_color,
                )
                lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    # 5. Circular Bore Corner Wedges OR Square Cavity CNC End-Mill Corner Fillets
    if params.cross_section == "circular" or (
        params.cross_section == "square" and params.cavity_corner_radius_mm > 1e-4
    ):
        for i, (cx, cy) in enumerate(centers_xy):
            col = i // 2
            is_back = (i % 2 == 0)
            if is_back:
                open_w: float | tuple[float, float] = (
                    back_rail_openings.get(col - 1, (0.0, 0.0))
                    if col > 0
                    else ((r_hole, h) if params.port_face == "end_wall" else 0.0)
                )
                open_e: float | tuple[float, float] = (
                    back_rail_openings.get(col, (0.0, 0.0)) if col < n_cols - 1 else 0.0
                )
                open_n: float | tuple[float, float] = (
                    (r_hole, h) if (i == 0 and params.port_face == "side_wall") else 0.0
                )
                open_s: float | tuple[float, float] = central_openings.get(col, (0.0, 0.0))
            else:
                open_w = front_rail_openings.get(col - 1, (0.0, 0.0)) if col > 0 else 0.0
                open_e = (
                    front_rail_openings.get(col, (0.0, 0.0))
                    if col < n_cols - 1
                    else ((r_hole, h) if params.port_face == "end_wall" else 0.0)
                )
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

    # 6. Resonator Posts & Tuning Screws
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

    cross_centerlines = [(centers_xy[ii], centers_xy[jj]) for ii, jj, _ in params.cross_iris]

    # 7. Input Port 1 (R1: col 0, +Y) & Output Port 2 (RN: col n_cols - 1, -Y)
    if params.port_face == "end_wall":
        p1_mount, p1_dir = ("wall", "-x")
        p2_mount, p2_dir = ("wall", "+x")
    elif params.port_face == "side_wall":
        p1_mount, p1_dir = ("wall", "+y")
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
        cx_cav=cx_col_last,
        cy_cav=cy_front,
        rod_len=params.rod_lengths_mm[-1],
        tap_z=tap_out,
        port_z=port_out,
        post_inverted=out_inverted,
        raw_tap_h=raw_tap_out,
    )

    # 8. Drilled Removable XY Top Cover Lid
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



def _build_cul_de_sac_coaxial_parts(
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    inverted_posts: set[int],
) -> tuple[list[PartMesh3D], list[tuple[float, float]], list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Build staggered 3-row Cul-de-Sac coaxial cavity block (even orders >= 4, e.g. N=4/6).

    Textbook Cameron staggered Cul-de-Sac layout (0-based, m = N // 2, c_L = m - 2, p_T = m - 1, p_B = m, c_R = m + 1):
      * Center row (Y = 0): [0 .. c_L, c_R .. N-1] (N-2 inline cavities; c_L at -0.5*(W+t), c_R at +0.5*(W+t))
      * Top cul-de-sac pocket (+Y): p_T at (0, +(W+t)), sharing +Y wall halves with c_L and c_R
      * Bottom cul-de-sac pocket (-Y): p_B at (0, -(W+t)), sharing -Y wall halves with c_L and c_R
    Every active coupling in Cul-de-Sac is a clean orthogonal shared wall with zero diagonal crossings.
    """
    n = params.order
    m = n // 2
    c_l, p_t, p_b, c_r = m - 2, m - 1, m, m + 1
    n_center = n - 2
    w = params.cavity_width_mm
    h = params.cavity_height_mm
    t_sep = float(params.iris_thickness_mm)
    walls = resolve_housing_wall_thicknesses(params)
    t_x_in, t_x_out = walls["t_x_in"], walls["t_x_out"]
    t_y_neg, t_y_pos = walls["t_y_neg"], walls["t_y_pos"]
    t_z_bot, t_z_top = walls["t_z_bot"], walls["t_z_top"]
    iris_screw_ds = resolve_iris_screw_depths(params)
    tuning_screw_diams = resolve_tuning_screw_diameters(params)
    iris_screw_diams = resolve_iris_screw_diameters(params)
    cross_screw_default_d = (
        float(params.iris_screw_diameter_mm)
        if params.iris_screw_diameter_mm is not None
        else float(params.tuning_screw_diameter_mm)
    )
    neg_pairs: set[tuple[int, int]] = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in getattr(params, "negative_cross_pairs", ())
    }
    cross_width_map: dict[tuple[int, int], float] = {
        (min(int(a), int(b)), max(int(a), int(b))): float(cw)
        for a, b, cw in params.cross_iris
        if float(cw) > 1e-6
    }

    inner_len_x = n_center * w + (n_center - 1) * t_sep
    x_min_in = -0.5 * inner_len_x
    x_max_in = 0.5 * inner_len_x
    y_min_in = -(1.5 * w + t_sep)
    y_max_in = 1.5 * w + t_sep
    x_outer_lo = x_min_in - t_x_in
    x_outer_hi = x_max_in + t_x_out
    y_outer_lo = y_min_in - t_y_neg
    y_outer_hi = y_max_in + t_y_pos

    center_order = list(range(0, c_l + 1)) + list(range(c_r, n))
    centers_xy: list[tuple[float, float]] = [(0.0, 0.0)] * n
    col_bounds_x: list[tuple[float, float]] = []
    for col_idx, res_i in enumerate(center_order):
        x0_c = x_min_in + col_idx * (w + t_sep)
        x1_c = x0_c + w
        col_bounds_x.append((x0_c, x1_c))
        centers_xy[res_i] = (0.5 * (x0_c + x1_c), 0.0)
    centers_xy[p_t] = (0.0, w + t_sep)
    centers_xy[p_b] = (0.0, -(w + t_sep))

    parts: list[PartMesh3D] = []
    lid_holes_xy: list[tuple[float, float, float]] = []
    floor_holes_xy: list[tuple[float, float, float]] = []

    ft_dims = resolve_feedthrough_dims(params)
    r_hole = max(float(ft_dims["r_diel"]), float(ft_dims["r_sleeve"]))
    r_bore_clr = r_hole / math.cos(math.pi / 16.0) + 0.02

    raw_tap_in, raw_tap_out = params.tap_heights_mm
    in_inverted = 0 in inverted_posts
    out_inverted = (n - 1) in inverted_posts
    tap_z_min = 0.10 if h < 5.0 else 0.25
    tap_top_clr = 0.08 if h < 5.0 else 0.12
    tap_in = (
        _clamp(h - raw_tap_in, max(tap_z_min, h - params.rod_lengths_mm[0] + tap_top_clr), h - tap_z_min)
        if in_inverted
        else _clamp(raw_tap_in, tap_z_min, max(tap_z_min, params.rod_lengths_mm[0] - tap_top_clr))
    )
    tap_out = (
        _clamp(h - raw_tap_out, max(tap_z_min, h - params.rod_lengths_mm[-1] + tap_top_clr), h - tap_z_min)
        if out_inverted
        else _clamp(raw_tap_out, tap_z_min, max(tap_z_min, params.rod_lengths_mm[-1] - tap_top_clr))
    )
    if params.port_heights_mm is not None:
        port_in = _clamp_wall_port_z(params.port_heights_mm[0], h, r_hole)
        port_out = _clamp_wall_port_z(params.port_heights_mm[1], h, r_hole)
    else:
        port_in = _clamp_wall_port_z(tap_in, h, r_hole)
        port_out = _clamp_wall_port_z(tap_out, h, r_hole)

    cx_p1 = centers_xy[0][0]
    cx_p2 = centers_xy[n - 1][0]
    if params.port_face == "side_wall" and ((-0.5 * w) - cx_p1) < (r_bore_clr + 0.25):
        raise ValueError(
            f"Cul-de-Sac N={n} side_wall port bore (r={r_bore_clr:.2f} mm) requires at least "
            f"{r_bore_clr + 0.25:.2f} mm clearance to the bottom pocket wall (available "
            f"{(-0.5 * w) - cx_p1:.2f} mm with iris_thickness_mm={t_sep:.2f} mm). "
            "Use port_face='end_wall' or 'bottom_floor', or increase iris_thickness_mm."
        )
    if params.port_face == "bottom_floor":
        f_off_in = _floor_port_offset(params=params, rod_len=params.rod_lengths_mm[0], teflon_r=r_hole, post_inverted=in_inverted)
        f_off_out = _floor_port_offset(params=params, rod_len=params.rod_lengths_mm[-1], teflon_r=r_hole, post_inverted=out_inverted)
        floor_holes_xy.append((cx_p1 - f_off_in, 0.0, r_bore_clr))
        floor_holes_xy.append((cx_p2 + f_off_out, 0.0, r_bore_clr))
    for i, (cx, cy) in enumerate(centers_xy):
        if i in inverted_posts and params.tuning_screw_depths_mm[i] > 0.005:
            floor_holes_xy.append((cx, cy, (0.5 * tuning_screw_diams[i]) / math.cos(math.pi / 16.0) + 0.02))

    # 1. Bottom Floor Plate (-t_z_bot .. 0)
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_floor",
        name_prefix=f"Machined Cul-de-Sac Floor (t={t_z_bot:.2f} mm)",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="z",
        u_min=x_outer_lo,
        u_max=x_outer_hi,
        v_min=y_outer_lo,
        v_max=y_outer_hi,
        w_min=-t_z_bot,
        w_max=0.0,
        holes_uvr=_dedupe_holes_uvr(floor_holes_xy),
        dxf_layer="OUTLINE",
        dxf_emit=False,
    )

    # 2. Outer -X / +X End Walls
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_left",
        name_prefix=f"Housing Left (-X) Port Wall (t={t_x_in:.2f} mm)",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="x",
        u_min=y_outer_lo,
        u_max=y_outer_hi,
        v_min=0.0,
        v_max=h,
        w_min=x_outer_lo,
        w_max=x_min_in,
        holes_uvr=((0.0, port_in, r_bore_clr),) if params.port_face == "end_wall" else (),
        dxf_layer="OUTLINE",
    )
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_right",
        name_prefix=f"Housing Right (+X) Port Wall (t={t_x_out:.2f} mm)",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="x",
        u_min=y_outer_lo,
        u_max=y_outer_hi,
        v_min=0.0,
        v_max=h,
        w_min=x_max_in,
        w_max=x_outer_hi,
        holes_uvr=((0.0, port_out, r_bore_clr),) if params.port_face == "end_wall" else (),
        dxf_layer="OUTLINE",
    )

    # 3. Outer +Y / -Y Walls & Solid Corner Wing Blocks flanking top/bottom cul-de-sac pockets
    parts.append(
        _make_part(
            part_id="housing_wall_back_mid",
            name=f"Housing Back (+Y) Top Pocket Wall (t={t_y_pos:.2f} mm)",
            category="housing",
            material=palette.housing_material,
            color=palette.housing_color,
            primitives=[BoxPrimitive3D(-0.5 * w, y_max_in, 0.0, 0.5 * w, y_outer_hi, h, dxf_layer="OUTLINE")],
        )
    )
    parts.append(
        _make_part(
            part_id="housing_wall_front",
            name=f"Housing Front (-Y) Bottom Pocket Wall (t={t_y_neg:.2f} mm)",
            category="housing",
            material=palette.housing_material,
            color=palette.housing_color,
            cutaway_hide=True,
            primitives=[BoxPrimitive3D(-0.5 * w, y_outer_lo, 0.0, 0.5 * w, y_min_in, h, dxf_layer="OUTLINE")],
        )
    )
    # Left & Right +Y flanking solid metal blocks (x_min_in .. -0.5w) and (+0.5w .. x_max_in), y = +0.5w .. y_outer_hi
    parts.append(
        _make_part(
            part_id="housing_wing_back_left",
            name="Housing +Y Left Flanking Block",
            category="housing",
            material=palette.housing_material,
            color=palette.housing_color,
            primitives=[BoxPrimitive3D(x_min_in, 0.5 * w, 0.0, -0.5 * w, y_outer_hi, h, dxf_layer="CAVITY_WALLS")],
        )
    )
    parts.append(
        _make_part(
            part_id="housing_wing_back_right",
            name="Housing +Y Right Flanking Block",
            category="housing",
            material=palette.housing_material,
            color=palette.housing_color,
            primitives=[BoxPrimitive3D(0.5 * w, 0.5 * w, 0.0, x_max_in, y_outer_hi, h, dxf_layer="CAVITY_WALLS")],
        )
    )
    # Left & Right -Y flanking solid metal blocks (y = y_outer_lo .. -0.5w), bored for side_wall ports when active
    _append_cutaway_wall_with_port_pads(
        parts=parts,
        part_id_prefix="housing_wing_front_left",
        name_prefix="Housing -Y Left Flanking Block",
        pad_id_prefix="housing_wing_front_left_pad",
        material=palette.housing_material,
        color=palette.housing_color,
        x_min=x_min_in,
        x_max=-0.5 * w,
        y_min=y_outer_lo,
        y_max=-0.5 * w,
        z_min=0.0,
        z_max=h,
        holes_zx=((port_in, cx_p1, r_bore_clr),) if params.port_face == "side_wall" else (),
        dxf_layer="CAVITY_WALLS",
        dxf_emit=(params.port_face != "side_wall"),
    )
    _append_cutaway_wall_with_port_pads(
        parts=parts,
        part_id_prefix="housing_wing_front_right",
        name_prefix="Housing -Y Right Flanking Block",
        pad_id_prefix="housing_wing_front_right_pad",
        material=palette.housing_material,
        color=palette.housing_color,
        x_min=0.5 * w,
        x_max=x_max_in,
        y_min=y_outer_lo,
        y_max=-0.5 * w,
        z_min=0.0,
        z_max=h,
        holes_zx=((port_out, cx_p2, r_bore_clr),) if params.port_face == "side_wall" else (),
        dxf_layer="CAVITY_WALLS",
        dxf_emit=(params.port_face != "side_wall"),
    )
    # Center pillar stubs at x in [-0.5*t_sep, +0.5*t_sep] separating the left & right staggered Y-walls
    parts.append(
        _make_part(
            part_id="cds_pillar_top",
            name="Cul-de-Sac +Y Center Pillar Stub",
            category="iris_wall",
            material=palette.housing_material,
            color=palette.iris_color,
            primitives=[BoxPrimitive3D(-0.5 * t_sep, 0.5 * w, 0.0, 0.5 * t_sep, 0.5 * w + t_sep, h, dxf_layer="CAVITY_WALLS")],
        )
    )
    parts.append(
        _make_part(
            part_id="cds_pillar_bot",
            name="Cul-de-Sac -Y Center Pillar Stub",
            category="iris_wall",
            material=palette.housing_material,
            color=palette.iris_color,
            primitives=[BoxPrimitive3D(-0.5 * t_sep, -(0.5 * w + t_sep), 0.0, 0.5 * t_sep, -0.5 * w, h, dxf_layer="CAVITY_WALLS")],
        )
    )

    cross_screw_depth = (
        max(0.2, min(max(0.2, h - 0.3), max(0.25, params.iris_coupling_screw_depth_mm)))
        if h <= 2.0
        else min(h - 1.5, max(2.5, params.iris_coupling_screw_depth_mm))
    )
    iw_min = 0.25 if w < 5.0 else 1.0
    iw_margin = 0.15 if w < 5.0 else 0.4

    # 4. Center-Row X-Septum Walls (c = 0 .. n_center - 2)
    cds_corners = _new_quadrant_openings(n)
    if params.port_face == "end_wall":
        _record_quadrant_wall_opening(cds_corners[0], centers_xy[0][0], centers_xy[0][1], "w", -r_hole, r_hole)
        _record_quadrant_wall_opening(
            cds_corners[n - 1], centers_xy[n - 1][0], centers_xy[n - 1][1], "e", -r_hole, r_hole
        )
    elif params.port_face == "side_wall":
        _record_quadrant_wall_opening(
            cds_corners[0], centers_xy[0][0], centers_xy[0][1], "s", cx_p1 - r_hole, cx_p1 + r_hole
        )
        _record_quadrant_wall_opening(
            cds_corners[n - 1], centers_xy[n - 1][0], centers_xy[n - 1][1], "s", cx_p2 - r_hole, cx_p2 + r_hole
        )

    for col_i in range(n_center - 1):
        res_a = center_order[col_i]
        res_b = center_order[col_i + 1]
        lo_p, hi_p = (res_a, res_b) if res_a < res_b else (res_b, res_a)
        ix0 = col_bounds_x[col_i][1]
        ix1 = col_bounds_x[col_i + 1][0]
        xm = 0.5 * (ix0 + ix1)
        is_seq = (hi_p == lo_p + 1)
        raw_iw = float(params.iris_widths_mm[lo_p]) if is_seq else float(cross_width_map.get((lo_p, hi_p), 0.0))
        is_neg = (lo_p, hi_p) in neg_pairs
        tag = f"{lo_p + 1}_{hi_p + 1}"

        if raw_iw <= 1e-6:
            parts.append(
                _make_part(
                    part_id=f"cds_wall_x_{tag}_solid",
                    name=f"Cul-de-Sac Solid X-Wall {lo_p + 1}-{hi_p + 1}",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[BoxPrimitive3D(ix0, -0.5 * w, 0.0, ix1, 0.5 * w, h, dxf_layer="CAVITY_WALLS")],
                )
            )
            continue

        if is_neg and params.cross_coupling_style == "capacitive_probe":
            r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot = _resolve_mmwave_cross_probe_dims(
                w, h, params.rod_lengths_mm[lo_p], params.rod_lengths_mm[hi_p]
            )
            _record_quadrant_wall_opening(
                cds_corners[res_a], centers_xy[res_a][0], centers_xy[res_a][1], "e", -r_bore_wall, r_bore_wall
            )
            _record_quadrant_wall_opening(
                cds_corners[res_b], centers_xy[res_b][0], centers_xy[res_b][1], "w", -r_bore_wall, r_bore_wall
            )
            parts.append(
                _make_part(
                    part_id=f"cds_wall_x_{tag}_hi",
                    name=f"Cul-de-Sac X-Wall {lo_p + 1}-{hi_p + 1} +Y Side",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[BoxPrimitive3D(ix0, r_bore_wall, 0.0, ix1, 0.5 * w, h, dxf_layer="CAVITY_WALLS")],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"cds_wall_x_{tag}_lo",
                    name=f"Cul-de-Sac X-Wall {lo_p + 1}-{hi_p + 1} -Y Side",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[BoxPrimitive3D(ix0, -0.5 * w, 0.0, ix1, -r_bore_wall, h, dxf_layer="CAVITY_WALLS")],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"cds_wall_x_{tag}_sill",
                    name=f"Cul-de-Sac X-Wall {lo_p + 1}-{hi_p + 1} U-Slot Sill",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(
                            ix0, -r_bore_wall, 0.0, ix1, r_bore_wall, z_slot_bot, dxf_layer="CAVITY_WALLS", dxf_emit=False
                        )
                    ],
                )
            )
            z_samples = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
            r_post_max = max(
                max(_post_radius_at_z(params, params.rod_lengths_mm[lo_p], (h - zs) if (lo_p in inverted_posts) else zs, axis="x") for zs in z_samples),
                max(_post_radius_at_z(params, params.rod_lengths_mm[hi_p], (h - zs) if (hi_p in inverted_posts) else zs, axis="x") for zs in z_samples),
            )
            pen = resolve_cross_probe_pen(params, lo_p, hi_p, r_post_max=r_post_max)
            _append_panel_with_circular_holes(
                parts=parts,
                part_id_prefix=f"cross_bushing_{tag}",
                name_prefix=f"Cross-Coupling {lo_p + 1}-{hi_p + 1} Drop-In PTFE Insulator Block",
                category="iris_wall",
                material="ptfe",
                color="#f1f5f9",
                axis="x",
                u_min=-r_bore_wall,
                u_max=r_bore_wall,
                v_min=z_slot_bot,
                v_max=h,
                w_min=ix0,
                w_max=ix1,
                holes_uvr=((0.0, z_probe, r_probe_hole),),
                opacity=0.88,
                dxf_layer="PORTS",
                dxf_emit=True,
            )
            parts.append(
                _make_part(
                    part_id=f"cross_probe_{tag}",
                    name=f"Cross-Coupling {lo_p + 1}-{hi_p + 1} Capacitive E-Probe (pen={pen:.2f} mm)",
                    category="iris_wall",
                    material=CROSS_PROBE_MATERIAL,
                    color="#fbbf24",
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(ix0 - pen, 0.0, z_probe),
                            axis="x",
                            length=t_sep + 2.0 * pen,
                            radius=r_probe,
                            segments=16,
                            dxf_layer="PORTS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            continue

        iw = _clamp(raw_iw, iw_min, max(iw_min, w - iw_margin))
        _record_quadrant_wall_opening(
            cds_corners[res_a], centers_xy[res_a][0], centers_xy[res_a][1], "e", -0.5 * iw, 0.5 * iw
        )
        _record_quadrant_wall_opening(
            cds_corners[res_b], centers_xy[res_b][0], centers_xy[res_b][1], "w", -0.5 * iw, 0.5 * iw
        )
        fin_color = "#38bdf8" if is_neg else palette.iris_color
        parts.append(
            _make_part(
                part_id=f"cds_iris_x_{tag}_hi",
                name=f"Cul-de-Sac Iris {lo_p + 1}-{hi_p + 1} Upper Fin (w={iw:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=fin_color,
                primitives=[BoxPrimitive3D(ix0, 0.5 * iw, 0.0, ix1, 0.5 * w, h, dxf_layer="CAVITY_WALLS")],
            )
        )
        parts.append(
            _make_part(
                part_id=f"cds_iris_x_{tag}_lo",
                name=f"Cul-de-Sac Iris {lo_p + 1}-{hi_p + 1} Lower Fin (w={iw:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=fin_color,
                primitives=[BoxPrimitive3D(ix0, -0.5 * w, 0.0, ix1, -0.5 * iw, h, dxf_layer="CAVITY_WALLS")],
            )
        )
        sc_d = iris_screw_ds[lo_p] if is_seq else params.iris_coupling_screw_depth_mm
        if is_neg and params.cross_coupling_style == "coupling_screw_window":
            sc_d = max(sc_d, cross_screw_depth)
        if sc_d > 0.05:
            sc_diam = iris_screw_diams[lo_p] if is_seq else cross_screw_default_d
            sc_x, sc_y, sc_r = _append_top_coupling_screw(
                parts=parts,
                part_id=f"cds_coupling_screw_{tag}",
                name=f"Cul-de-Sac {lo_p + 1}-{hi_p + 1} Coupling Screw (D={sc_diam:.2f}, d={sc_d:.2f} mm)",
                cx=xm,
                cy=0.0,
                depth_mm=sc_d,
                cavity_h=h,
                wall_t=t_z_top,
                screw_diameter_mm=sc_diam,
                aperture_width_mm=iw,
                screw_material=palette.screw_material,
                screw_color=palette.screw_color,
            )
            lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    # 5. Four Staggered Quartet Y-Walls (each spanning L_ov = 0.5*(w - t_sep) in X, thickness t_sep in Y)
    l_ov = max(iw_min, 0.5 * (w - t_sep))
    cds_y_max_w = max(iw_min, l_ov - (0.15 if w < 5.0 else 0.35))
    quartet_y_walls = [
        (c_l, p_t, -0.5 * w, -0.5 * t_sep, 0.5 * w, 0.5 * w + t_sep),
        (p_t, c_r, 0.5 * t_sep, 0.5 * w, 0.5 * w, 0.5 * w + t_sep),
        (c_l, p_b, -0.5 * w, -0.5 * t_sep, -(0.5 * w + t_sep), -0.5 * w),
        (p_b, c_r, 0.5 * t_sep, 0.5 * w, -(0.5 * w + t_sep), -0.5 * w),
    ]
    for ra, rb, wx0, wx1, wy0, wy1 in quartet_y_walls:
        lo_p, hi_p = (ra, rb) if ra < rb else (rb, ra)
        is_seq = (hi_p == lo_p + 1)
        raw_iw = float(params.iris_widths_mm[lo_p]) if is_seq else float(cross_width_map.get((lo_p, hi_p), 0.0))
        is_neg = (lo_p, hi_p) in neg_pairs
        xm = 0.5 * (wx0 + wx1)
        ym = 0.5 * (wy0 + wy1)
        tag = f"{lo_p + 1}_{hi_p + 1}"

        if raw_iw <= 1e-6:
            parts.append(
                _make_part(
                    part_id=f"cds_wall_y_{tag}_solid",
                    name=f"Cul-de-Sac Solid Y-Wall {lo_p + 1}-{hi_p + 1}",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[BoxPrimitive3D(wx0, wy0, 0.0, wx1, wy1, h, dxf_layer="CAVITY_WALLS")],
                )
            )
            continue

        if is_neg and params.cross_coupling_style == "capacitive_probe":
            r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot = _resolve_mmwave_cross_probe_dims(
                l_ov, h, params.rod_lengths_mm[lo_p], params.rod_lengths_mm[hi_p]
            )
            lo_y_cav, hi_y_cav = (ra, rb) if centers_xy[ra][1] < centers_xy[rb][1] else (rb, ra)
            _record_quadrant_wall_opening(
                cds_corners[lo_y_cav], centers_xy[lo_y_cav][0], centers_xy[lo_y_cav][1], "n", xm - r_bore_wall, xm + r_bore_wall
            )
            _record_quadrant_wall_opening(
                cds_corners[hi_y_cav], centers_xy[hi_y_cav][0], centers_xy[hi_y_cav][1], "s", xm - r_bore_wall, xm + r_bore_wall
            )
            parts.append(
                _make_part(
                    part_id=f"cds_wall_y_{tag}_left",
                    name=f"Cul-de-Sac Y-Wall {lo_p + 1}-{hi_p + 1} Left Side",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[BoxPrimitive3D(wx0, wy0, 0.0, xm - r_bore_wall, wy1, h, dxf_layer="CAVITY_WALLS")],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"cds_wall_y_{tag}_right",
                    name=f"Cul-de-Sac Y-Wall {lo_p + 1}-{hi_p + 1} Right Side",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[BoxPrimitive3D(xm + r_bore_wall, wy0, 0.0, wx1, wy1, h, dxf_layer="CAVITY_WALLS")],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"cds_wall_y_{tag}_sill",
                    name=f"Cul-de-Sac Y-Wall {lo_p + 1}-{hi_p + 1} U-Slot Sill",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(
                            xm - r_bore_wall, wy0, 0.0, xm + r_bore_wall, wy1, z_slot_bot,
                            dxf_layer="CAVITY_WALLS", dxf_emit=False,
                        )
                    ],
                )
            )
            z_samples_q = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
            r_post_max_q = max(
                max(
                    _post_radius_at_z(
                        params, params.rod_lengths_mm[lo_p], (h - zs) if (lo_p in inverted_posts) else zs, axis="y"
                    )
                    for zs in z_samples_q
                ),
                max(
                    _post_radius_at_z(
                        params, params.rod_lengths_mm[hi_p], (h - zs) if (hi_p in inverted_posts) else zs, axis="y"
                    )
                    for zs in z_samples_q
                ),
            )
            pen = resolve_cross_probe_pen(params, lo_p, hi_p, r_post_max=r_post_max_q)
            _append_panel_with_circular_holes(
                parts=parts,
                part_id_prefix=f"cross_bushing_{tag}",
                name_prefix=f"Cross-Coupling {lo_p + 1}-{hi_p + 1} Drop-In PTFE Insulator Block",
                category="iris_wall",
                material="ptfe",
                color="#f1f5f9",
                axis="y",
                u_min=z_slot_bot,
                u_max=h,
                v_min=xm - r_bore_wall,
                v_max=xm + r_bore_wall,
                w_min=wy0,
                w_max=wy1,
                holes_uvr=((z_probe, xm, r_probe_hole),),
                opacity=0.88,
                dxf_layer="PORTS",
                dxf_emit=True,
            )
            parts.append(
                _make_part(
                    part_id=f"cross_probe_{tag}",
                    name=f"Cross-Coupling {lo_p + 1}-{hi_p + 1} Capacitive E-Probe (pen={pen:.2f} mm)",
                    category="iris_wall",
                    material=CROSS_PROBE_MATERIAL,
                    color="#fbbf24",
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(xm, wy0 - pen, z_probe),
                            axis="y",
                            length=t_sep + 2.0 * pen,
                            radius=r_probe,
                            segments=16,
                            dxf_layer="PORTS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            continue

        iw_y = _clamp(raw_iw, iw_min, cds_y_max_w)
        lo_y_cav, hi_y_cav = (ra, rb) if centers_xy[ra][1] < centers_xy[rb][1] else (rb, ra)
        _record_quadrant_wall_opening(
            cds_corners[lo_y_cav], centers_xy[lo_y_cav][0], centers_xy[lo_y_cav][1], "n", xm - 0.5 * iw_y, xm + 0.5 * iw_y
        )
        _record_quadrant_wall_opening(
            cds_corners[hi_y_cav], centers_xy[hi_y_cav][0], centers_xy[hi_y_cav][1], "s", xm - 0.5 * iw_y, xm + 0.5 * iw_y
        )
        fin_color = "#38bdf8" if is_neg else palette.iris_color
        if xm - 0.5 * iw_y > wx0 + 1e-4:
            parts.append(
                _make_part(
                    part_id=f"cds_iris_y_{tag}_left",
                    name=f"Cul-de-Sac Y-Iris {lo_p + 1}-{hi_p + 1} Left Fin (w={iw_y:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=fin_color,
                    primitives=[BoxPrimitive3D(wx0, wy0, 0.0, xm - 0.5 * iw_y, wy1, h, dxf_layer="CAVITY_WALLS")],
                )
            )
        if wx1 > xm + 0.5 * iw_y + 1e-4:
            parts.append(
                _make_part(
                    part_id=f"cds_iris_y_{tag}_right",
                    name=f"Cul-de-Sac Y-Iris {lo_p + 1}-{hi_p + 1} Right Fin (w={iw_y:.2f} mm)",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=fin_color,
                    primitives=[BoxPrimitive3D(xm + 0.5 * iw_y, wy0, 0.0, wx1, wy1, h, dxf_layer="CAVITY_WALLS")],
                )
            )
        sc_d = iris_screw_ds[lo_p] if is_seq else params.iris_coupling_screw_depth_mm
        if is_neg and params.cross_coupling_style == "coupling_screw_window":
            sc_d = max(sc_d, cross_screw_depth)
        if sc_d > 0.05:
            sc_diam = iris_screw_diams[lo_p] if is_seq else cross_screw_default_d
            sc_x, sc_y, sc_r = _append_top_coupling_screw(
                parts=parts,
                part_id=f"cds_coupling_screw_{tag}",
                name=f"Cul-de-Sac {lo_p + 1}-{hi_p + 1} Coupling Screw (D={sc_diam:.2f}, d={sc_d:.2f} mm)",
                cx=xm,
                cy=ym,
                depth_mm=sc_d,
                cavity_h=h,
                wall_t=t_z_top,
                screw_diameter_mm=sc_diam,
                aperture_width_mm=iw_y,
                screw_material=palette.screw_material,
                screw_color=palette.screw_color,
            )
            lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    # 5b. Circular Bore Corner Wedges OR Square Cavity CNC End-Mill Corner Fillets
    if params.cross_section == "circular" or (
        params.cross_section == "square" and params.cavity_corner_radius_mm > 1e-4
    ):
        for i, (cx, cy) in enumerate(centers_xy):
            c_map = {k: (v[0], v[1]) for k, v in cds_corners[i].items()}
            if params.cross_section == "circular":
                _append_circular_cavity_corner_wedges(
                    parts=parts,
                    cavity_index=i,
                    cx=cx,
                    cy=cy,
                    cavity_w=w,
                    cavity_h=h,
                    open_east=0.0,
                    open_north=0.0,
                    open_west=0.0,
                    open_south=0.0,
                    palette=palette,
                    corner_openings=c_map,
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
                    open_east=0.0,
                    open_north=0.0,
                    open_west=0.0,
                    open_south=0.0,
                    palette=palette,
                    corner_openings=c_map,
                )

    # 6. Resonator Posts & Tuning Screws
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
            lid_holes_xy.append((cx, cy, (0.5 * tuning_screw_diams[i]) / math.cos(math.pi / 16.0) + 0.02))

    cross_centerlines = [(centers_xy[ii], centers_xy[jj]) for ii, jj, _ in params.cross_iris]

    # 7. Port 1 (R1 at left end of center row) & Port 2 (RN at right end of center row)
    if params.port_face == "bottom_floor":
        p1_mount, p1_dir = "floor", "-x"
        p2_mount, p2_dir = "floor", "+x"
        p_wall_ov: float | None = None
    elif params.port_face == "end_wall":
        p1_mount, p1_dir = "wall", "-x"
        p2_mount, p2_dir = "wall", "+x"
        p_wall_ov = None
    else:  # side_wall (-Y through flanking wing block)
        p1_mount, p1_dir = "wall", "-y"
        p2_mount, p2_dir = "wall", "-y"
        p_wall_ov = w + t_sep + t_y_neg

    _append_coaxial_port_assembly(
        parts=parts,
        params=params,
        palette=palette,
        port_index=1,
        part_prefix="port1",
        mount_kind=p1_mount,  # type: ignore[arg-type]
        outward_dir=p1_dir,  # type: ignore[arg-type]
        cx_cav=cx_p1,
        cy_cav=0.0,
        rod_len=params.rod_lengths_mm[0],
        tap_z=tap_in,
        port_z=port_in,
        post_inverted=in_inverted,
        raw_tap_h=raw_tap_in,
        port_wall_thickness_override_mm=p_wall_ov,
    )
    _append_coaxial_port_assembly(
        parts=parts,
        params=params,
        palette=palette,
        port_index=2,
        part_prefix="port2",
        mount_kind=p2_mount,  # type: ignore[arg-type]
        outward_dir=p2_dir,  # type: ignore[arg-type]
        cx_cav=cx_p2,
        cy_cav=0.0,
        rod_len=params.rod_lengths_mm[-1],
        tap_z=tap_out,
        port_z=port_out,
        post_inverted=out_inverted,
        raw_tap_h=raw_tap_out,
        port_wall_thickness_override_mm=p_wall_ov,
    )

    # 8. Drilled Removable XY Top Cover Lid
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_lid_top",
        name_prefix=f"Removable Top Cover Lid (t={t_z_top:.2f} mm)",
        category="lid",
        material=palette.lid_material,
        color=palette.lid_color,
        axis="z",
        u_min=x_outer_lo,
        u_max=x_outer_hi,
        v_min=y_outer_lo,
        v_max=y_outer_hi,
        w_min=h,
        w_max=h + t_z_top,
        holes_uvr=_dedupe_holes_uvr(lid_holes_xy),
        opacity=0.32,
        cutaway_hide=True,
        dxf_layer="OUTLINE",
        dxf_emit=False,
    )

    return parts, centers_xy, cross_centerlines



@dataclass(frozen=True)
class CtIrisWidths:
    requested: tuple[float, ...]
    effective: tuple[float, ...]
    upper: tuple[float, ...]
    minimum: float

    def metadata(self) -> dict[str, object]:
        clamps = [
            {"pair": (i + 1, i + 2), "requested_mm": raw, "effective_mm": actual, "max_mm": limit}
            for i, (raw, actual, limit) in enumerate(zip(self.requested, self.effective, self.upper))
            if abs(raw - actual) > 1e-8
        ]
        return {
            "iris_widths_mm": self.effective,
            "requested_iris_widths_mm": self.requested,
            "iris_width_limits_mm": self.upper,
            "iris_width_clamps": clamps,
            "iris_width_clamp_warnings": [
                (
                    f"CT iris {c['pair'][0]}-{c['pair'][1]} width clamped from "
                    f"{c['requested_mm']:.2f} mm to {c['effective_mm']:.2f} mm "
                    f"(shared-wall max {c['max_mm']:.2f} mm)."
                )
                for c in clamps
            ],
        }


def resolve_ct_iris_widths(
    cavity_width_mm: float,
    iris_thickness_mm: float,
    widths: Sequence[float],
    apex_entries: Sequence[tuple[int, int]],
) -> CtIrisWidths:
    """Each apex consumes half of the shared wall on both incident main links."""
    w = cavity_width_mm
    half_wall = 0.5 * (w - iris_thickness_mm)
    if half_wall <= 0.0:
        raise ValueError("CT shared wall is too short for the minimum iris width.")
    minimum = min(0.25 if w < 5.0 else 1.0, max(0.05, 0.9 * half_wall))
    full = max(minimum, w - (0.15 if w < 5.0 else 0.4))
    staggered = max(minimum, half_wall - (0.15 if w < 5.0 else 0.35))
    slots = {i for apex, _ in apex_entries for i in (apex - 1, apex)}
    upper = tuple(staggered if i in slots else full for i in range(len(widths)))
    effective = tuple(
        _clamp(float(raw), minimum, limit) if raw > 1e-6 else 0.0
        for raw, limit in zip(widths, upper)
    )
    return CtIrisWidths(tuple(widths), effective, upper, minimum)


def _build_cascaded_triplet_coaxial_parts(
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    inverted_posts: set[int],
) -> tuple[list[PartMesh3D], list[tuple[float, float]], list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Build staggered 2-row Cascaded Triplet (CT) coaxial cavity block (N >= 3, e.g. N=3,4,5,6,7...).

    Textbook staggered triangular CT layout:
      * Base row (Y = -0.5*(W+t)): all non-apex cavities (including Port 1 at left & Port 2 at right).
        Each triplet's cross-coupled pair (a, a+2) sits directly adjacent across a shared vertical X-wall!
      * Apex row (Y = +0.5*(W+t)): each triplet's middle cavity (a+1) sits directly above the shared
        vertical wall between (a) and (a+2), sharing two staggered horizontal Y half-walls of span
        0.5*(W-t) with (a) and (a+2).
    Zero diagonal flying rods piercing middle cavities; every coupling occurs across a direct shared wall.
    """
    layout_res = resolve_cascaded_triplet_layout(
        int(params.order), params.iris_widths_mm, params.cross_iris
    )
    if layout_res is None:
        raise ValueError("Parameters do not form a valid staggered Cascaded Triplet (CT) layout.")
    base_order, apex_entries = layout_res
    n = params.order
    n_base = len(base_order)
    w = params.cavity_width_mm
    h = params.cavity_height_mm
    t_sep = float(params.iris_thickness_mm)
    walls = resolve_housing_wall_thicknesses(params)
    t_x_in, t_x_out = walls["t_x_in"], walls["t_x_out"]
    t_y_neg, t_y_pos = walls["t_y_neg"], walls["t_y_pos"]
    t_z_bot, t_z_top = walls["t_z_bot"], walls["t_z_top"]
    iris_screw_ds = resolve_iris_screw_depths(params)
    tuning_screw_diams = resolve_tuning_screw_diameters(params)
    iris_screw_diams = resolve_iris_screw_diameters(params)
    cross_screw_default_d = (
        float(params.iris_screw_diameter_mm)
        if params.iris_screw_diameter_mm is not None
        else float(params.tuning_screw_diameter_mm)
    )
    neg_pairs: set[tuple[int, int]] = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in getattr(params, "negative_cross_pairs", ())
    }
    cross_width_map: dict[tuple[int, int], float] = {
        (min(int(a), int(b)), max(int(a), int(b))): float(cw)
        for a, b, cw in params.cross_iris
        if float(cw) > 1e-6
    }

    inner_len_x = n_base * w + (n_base - 1) * t_sep
    x_min_in = -0.5 * inner_len_x
    x_max_in = 0.5 * inner_len_x
    cy_base = -0.5 * (w + t_sep)
    cy_apex = 0.5 * (w + t_sep)
    y_min_in = -(w + 0.5 * t_sep)
    y_max_in = w + 0.5 * t_sep
    x_outer_lo = x_min_in - t_x_in
    x_outer_hi = x_max_in + t_x_out
    y_outer_lo = y_min_in - t_y_neg
    y_outer_hi = y_max_in + t_y_pos

    centers_xy: list[tuple[float, float]] = [(0.0, 0.0)] * n
    col_bounds_x: list[tuple[float, float]] = []
    for col_idx, res_i in enumerate(base_order):
        x0_c = x_min_in + col_idx * (w + t_sep)
        x1_c = x0_c + w
        col_bounds_x.append((x0_c, x1_c))
        centers_xy[res_i] = (0.5 * (x0_c + x1_c), cy_base)

    apex_spans: list[tuple[int, int, float, float, float]] = []
    for apex_res, c_left in apex_entries:
        cx_a = 0.5 * (col_bounds_x[c_left][1] + col_bounds_x[c_left + 1][0])
        centers_xy[apex_res] = (cx_a, cy_apex)
        apex_spans.append((apex_res, c_left, cx_a - 0.5 * w, cx_a + 0.5 * w, cx_a))
    apex_spans.sort(key=lambda item: item[2])

    parts: list[PartMesh3D] = []
    lid_holes_xy: list[tuple[float, float, float]] = []
    floor_holes_xy: list[tuple[float, float, float]] = []

    ft_dims = resolve_feedthrough_dims(params)
    r_hole = max(float(ft_dims["r_diel"]), float(ft_dims["r_sleeve"]))
    r_bore_clr = r_hole / math.cos(math.pi / 16.0) + 0.02

    raw_tap_in, raw_tap_out = params.tap_heights_mm
    in_inverted = 0 in inverted_posts
    out_inverted = (n - 1) in inverted_posts
    tap_z_min = 0.10 if h < 5.0 else 0.25
    tap_top_clr = 0.08 if h < 5.0 else 0.12
    tap_in = (
        _clamp(h - raw_tap_in, max(tap_z_min, h - params.rod_lengths_mm[0] + tap_top_clr), h - tap_z_min)
        if in_inverted
        else _clamp(raw_tap_in, tap_z_min, max(tap_z_min, params.rod_lengths_mm[0] - tap_top_clr))
    )
    tap_out = (
        _clamp(h - raw_tap_out, max(tap_z_min, h - params.rod_lengths_mm[-1] + tap_top_clr), h - tap_z_min)
        if out_inverted
        else _clamp(raw_tap_out, tap_z_min, max(tap_z_min, params.rod_lengths_mm[-1] - tap_top_clr))
    )
    if params.port_heights_mm is not None:
        port_in = _clamp_wall_port_z(params.port_heights_mm[0], h, r_hole)
        port_out = _clamp_wall_port_z(params.port_heights_mm[1], h, r_hole)
    else:
        port_in = _clamp_wall_port_z(tap_in, h, r_hole)
        port_out = _clamp_wall_port_z(tap_out, h, r_hole)

    cx_p1 = centers_xy[0][0]
    cx_p2 = centers_xy[n - 1][0]
    if params.port_face == "bottom_floor":
        f_off_in = _floor_port_offset(
            params=params, rod_len=params.rod_lengths_mm[0], teflon_r=r_hole, post_inverted=in_inverted
        )
        f_off_out = _floor_port_offset(
            params=params, rod_len=params.rod_lengths_mm[-1], teflon_r=r_hole, post_inverted=out_inverted
        )
        floor_holes_xy.append((cx_p1 - f_off_in, cy_base, r_bore_clr))
        floor_holes_xy.append((cx_p2 + f_off_out, cy_base, r_bore_clr))
    for i, (cx, cy) in enumerate(centers_xy):
        if i in inverted_posts and params.tuning_screw_depths_mm[i] > 0.005:
            floor_holes_xy.append((cx, cy, (0.5 * tuning_screw_diams[i]) / math.cos(math.pi / 16.0) + 0.02))

    # 1. Bottom Floor Plate (-t_z_bot .. 0)
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_floor",
        name_prefix=f"Machined CT Floor (t={t_z_bot:.2f} mm)",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="z",
        u_min=x_outer_lo,
        u_max=x_outer_hi,
        v_min=y_outer_lo,
        v_max=y_outer_hi,
        w_min=-t_z_bot,
        w_max=0.0,
        holes_uvr=_dedupe_holes_uvr(floor_holes_xy),
        dxf_layer="OUTLINE",
        dxf_emit=False,
    )

    # 2. Outer -X / +X End Walls
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_left",
        name_prefix=f"Housing Left (-X) Port Wall (t={t_x_in:.2f} mm)",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="x",
        u_min=y_outer_lo,
        u_max=y_outer_hi,
        v_min=0.0,
        v_max=h,
        w_min=x_outer_lo,
        w_max=x_min_in,
        holes_uvr=((cy_base, port_in, r_bore_clr),) if params.port_face == "end_wall" else (),
        dxf_layer="OUTLINE",
    )
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_wall_right",
        name_prefix=f"Housing Right (+X) Port Wall (t={t_x_out:.2f} mm)",
        category="housing",
        material=palette.housing_material,
        color=palette.housing_color,
        axis="x",
        u_min=y_outer_lo,
        u_max=y_outer_hi,
        v_min=0.0,
        v_max=h,
        w_min=x_max_in,
        w_max=x_outer_hi,
        holes_uvr=((cy_base, port_out, r_bore_clr),) if params.port_face == "end_wall" else (),
        dxf_layer="OUTLINE",
    )

    # 3. Outer -Y Front Wall (directly adjacent to base row; bored for side_wall ports) & Outer +Y Back Wall
    _append_cutaway_wall_with_port_pads(
        parts=parts,
        part_id_prefix="housing_wall_front",
        name_prefix=f"Housing Front (-Y) Wall (t={t_y_neg:.2f} mm)",
        material=palette.housing_material,
        color=palette.housing_color,
        x_min=x_min_in,
        x_max=x_max_in,
        y_min=y_outer_lo,
        y_max=y_min_in,
        z_min=0.0,
        z_max=h,
        holes_zx=(
            ((port_in, cx_p1, r_bore_clr), (port_out, cx_p2, r_bore_clr))
            if params.port_face == "side_wall"
            else ()
        ),
        dxf_layer="OUTLINE",
        dxf_emit=True,
    )
    parts.append(
        _make_part(
            part_id="housing_wall_back",
            name=f"Housing Back (+Y) Wall (t={t_y_pos:.2f} mm)",
            category="housing",
            material=palette.housing_material,
            color=palette.housing_color,
            primitives=[BoxPrimitive3D(x_min_in, y_max_in, 0.0, x_max_in, y_outer_hi, h, dxf_layer="OUTLINE")],
        )
    )

    # 3b. Solid +Y Filler Blocks occupying every non-apex X-interval on y in [-0.5*t_sep, y_max_in]
    cursor_x = x_min_in
    for idx_sp, (_apex_res, _c_left, ax0, ax1, _cx_a) in enumerate(apex_spans):
        if ax0 > cursor_x + 1e-4:
            parts.append(
                _make_part(
                    part_id=f"ct_filler_top_{idx_sp}",
                    name=f"CT +Y Solid Filler Block {idx_sp + 1}",
                    category="housing",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        BoxPrimitive3D(cursor_x, -0.5 * t_sep, 0.0, ax0, y_max_in, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
        cursor_x = ax1
    if x_max_in > cursor_x + 1e-4:
        parts.append(
            _make_part(
                part_id=f"ct_filler_top_{len(apex_spans)}",
                name=f"CT +Y Solid Filler Block {len(apex_spans) + 1}",
                category="housing",
                material=palette.housing_material,
                color=palette.housing_color,
                primitives=[
                    BoxPrimitive3D(cursor_x, -0.5 * t_sep, 0.0, x_max_in, y_max_in, h, dxf_layer="CAVITY_WALLS")
                ],
            )
        )

    # 3c. Center Pillar Stubs under each apex cavity (separating its left & right staggered Y-irises)
    for apex_res, _c_left, _ax0, _ax1, cx_a in apex_spans:
        parts.append(
            _make_part(
                part_id=f"ct_pillar_r{apex_res + 1}",
                name=f"CT Apex R{apex_res + 1} Center Pillar Stub",
                category="iris_wall",
                material=palette.housing_material,
                color=palette.iris_color,
                primitives=[
                    BoxPrimitive3D(
                        cx_a - 0.5 * t_sep,
                        -0.5 * t_sep,
                        0.0,
                        cx_a + 0.5 * t_sep,
                        0.5 * t_sep,
                        h,
                        dxf_layer="CAVITY_WALLS",
                    )
                ],
            )
        )

    cross_screw_depth = (
        max(0.2, min(max(0.2, h - 0.3), max(0.25, params.iris_coupling_screw_depth_mm)))
        if h <= 2.0
        else min(h - 1.5, max(2.5, params.iris_coupling_screw_depth_mm))
    )
    iw_min = 0.25 if w < 5.0 else 1.0
    iw_margin = 0.15 if w < 5.0 else 0.4
    ct_widths = resolve_ct_iris_widths(w, t_sep, params.iris_widths_mm, apex_entries)

    # 4. Base-Row Vertical X-Septum Walls (c = 0 .. n_base - 2)
    #    Handles both direct sequential links (k, k+1) AND triplet cross-couplings (a, a+2)!
    ct_corners = _new_quadrant_openings(n)
    if params.port_face == "end_wall":
        _record_quadrant_wall_opening(
            ct_corners[0], centers_xy[0][0], centers_xy[0][1], "w", cy_base - r_hole, cy_base + r_hole
        )
        _record_quadrant_wall_opening(
            ct_corners[n - 1], centers_xy[n - 1][0], centers_xy[n - 1][1], "e", cy_base - r_hole, cy_base + r_hole
        )
    elif params.port_face == "side_wall":
        _record_quadrant_wall_opening(
            ct_corners[0], centers_xy[0][0], centers_xy[0][1], "s", cx_p1 - r_hole, cx_p1 + r_hole
        )
        _record_quadrant_wall_opening(
            ct_corners[n - 1], centers_xy[n - 1][0], centers_xy[n - 1][1], "s", cx_p2 - r_hole, cx_p2 + r_hole
        )

    for col_i in range(n_base - 1):
        res_a = base_order[col_i]
        res_b = base_order[col_i + 1]
        lo_p, hi_p = (res_a, res_b) if res_a < res_b else (res_b, res_a)
        ix0 = col_bounds_x[col_i][1]
        ix1 = col_bounds_x[col_i + 1][0]
        xm = 0.5 * (ix0 + ix1)
        is_seq = hi_p == lo_p + 1
        raw_iw = float(params.iris_widths_mm[lo_p]) if is_seq else float(cross_width_map.get((lo_p, hi_p), 0.0))
        is_neg = (lo_p, hi_p) in neg_pairs
        tag = f"{lo_p + 1}_{hi_p + 1}"

        if raw_iw <= 1e-6:
            parts.append(
                _make_part(
                    part_id=f"ct_wall_x_{tag}_solid",
                    name=f"CT Solid X-Wall {lo_p + 1}-{hi_p + 1}",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[BoxPrimitive3D(ix0, y_min_in, 0.0, ix1, -0.5 * t_sep, h, dxf_layer="CAVITY_WALLS")],
                )
            )
            continue

        if is_neg and params.cross_coupling_style == "capacitive_probe":
            r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot = _resolve_mmwave_cross_probe_dims(
                w, h, params.rod_lengths_mm[lo_p], params.rod_lengths_mm[hi_p]
            )
            _record_quadrant_wall_opening(
                ct_corners[res_a], centers_xy[res_a][0], centers_xy[res_a][1], "e", cy_base - r_bore_wall, cy_base + r_bore_wall
            )
            _record_quadrant_wall_opening(
                ct_corners[res_b], centers_xy[res_b][0], centers_xy[res_b][1], "w", cy_base - r_bore_wall, cy_base + r_bore_wall
            )
            parts.append(
                _make_part(
                    part_id=f"ct_wall_x_{tag}_hi",
                    name=f"CT X-Wall {lo_p + 1}-{hi_p + 1} +Y Side",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(ix0, cy_base + r_bore_wall, 0.0, ix1, -0.5 * t_sep, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"ct_wall_x_{tag}_lo",
                    name=f"CT X-Wall {lo_p + 1}-{hi_p + 1} -Y Side",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(ix0, y_min_in, 0.0, ix1, cy_base - r_bore_wall, h, dxf_layer="CAVITY_WALLS")
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"ct_wall_x_{tag}_sill",
                    name=f"CT X-Wall {lo_p + 1}-{hi_p + 1} U-Slot Sill",
                    category="iris_wall",
                    material=palette.housing_material,
                    color=palette.iris_color,
                    primitives=[
                        BoxPrimitive3D(
                            ix0,
                            cy_base - r_bore_wall,
                            0.0,
                            ix1,
                            cy_base + r_bore_wall,
                            z_slot_bot,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=False,
                        )
                    ],
                )
            )
            z_samples = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
            r_post_max = max(
                max(
                    _post_radius_at_z(
                        params, params.rod_lengths_mm[lo_p], (h - zs) if (lo_p in inverted_posts) else zs, axis="x"
                    )
                    for zs in z_samples
                ),
                max(
                    _post_radius_at_z(
                        params, params.rod_lengths_mm[hi_p], (h - zs) if (hi_p in inverted_posts) else zs, axis="x"
                    )
                    for zs in z_samples
                ),
            )
            pen = resolve_cross_probe_pen(params, lo_p, hi_p, r_post_max=r_post_max)
            _append_panel_with_circular_holes(
                parts=parts,
                part_id_prefix=f"cross_bushing_{tag}",
                name_prefix=f"CT Cross {lo_p + 1}-{hi_p + 1} Drop-In PTFE Insulator Block",
                category="iris_wall",
                material="ptfe",
                color="#f1f5f9",
                axis="x",
                u_min=cy_base - r_bore_wall,
                u_max=cy_base + r_bore_wall,
                v_min=z_slot_bot,
                v_max=h,
                w_min=ix0,
                w_max=ix1,
                holes_uvr=((cy_base, z_probe, r_probe_hole),),
                opacity=0.88,
                dxf_layer="PORTS",
                dxf_emit=True,
            )
            parts.append(
                _make_part(
                    part_id=f"cross_probe_{tag}",
                    name=f"CT Cross {lo_p + 1}-{hi_p + 1} Capacitive E-Probe (pen={pen:.2f} mm)",
                    category="iris_wall",
                    material=CROSS_PROBE_MATERIAL,
                    color="#fbbf24",
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(ix0 - pen, cy_base, z_probe),
                            axis="x",
                            length=t_sep + 2.0 * pen,
                            radius=r_probe,
                            segments=16,
                            dxf_layer="PORTS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            continue

        iw = ct_widths.effective[lo_p] if is_seq else _clamp(raw_iw, iw_min, max(iw_min, w - iw_margin))
        _record_quadrant_wall_opening(
            ct_corners[res_a], centers_xy[res_a][0], centers_xy[res_a][1], "e", cy_base - 0.5 * iw, cy_base + 0.5 * iw
        )
        _record_quadrant_wall_opening(
            ct_corners[res_b], centers_xy[res_b][0], centers_xy[res_b][1], "w", cy_base - 0.5 * iw, cy_base + 0.5 * iw
        )
        fin_color = "#38bdf8" if is_neg else palette.iris_color
        parts.append(
            _make_part(
                part_id=f"ct_iris_x_{tag}_hi",
                name=f"CT Iris {lo_p + 1}-{hi_p + 1} Upper Fin (w={iw:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=fin_color,
                primitives=[
                    BoxPrimitive3D(ix0, cy_base + 0.5 * iw, 0.0, ix1, -0.5 * t_sep, h, dxf_layer="CAVITY_WALLS")
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"ct_iris_x_{tag}_lo",
                name=f"CT Iris {lo_p + 1}-{hi_p + 1} Lower Fin (w={iw:.2f} mm)",
                category="iris_wall",
                material=palette.housing_material,
                color=fin_color,
                primitives=[
                    BoxPrimitive3D(ix0, y_min_in, 0.0, ix1, cy_base - 0.5 * iw, h, dxf_layer="CAVITY_WALLS")
                ],
            )
        )
        sc_d = iris_screw_ds[lo_p] if is_seq else params.iris_coupling_screw_depth_mm
        if is_neg and params.cross_coupling_style == "coupling_screw_window":
            sc_d = max(sc_d, cross_screw_depth)
        if sc_d > 0.05:
            sc_diam = iris_screw_diams[lo_p] if is_seq else cross_screw_default_d
            sc_x, sc_y, sc_r = _append_top_coupling_screw(
                parts=parts,
                part_id=f"ct_coupling_screw_{tag}",
                name=f"CT {lo_p + 1}-{hi_p + 1} Coupling Screw (D={sc_diam:.2f}, d={sc_d:.2f} mm)",
                cx=xm,
                cy=cy_base,
                depth_mm=sc_d,
                cavity_h=h,
                wall_t=t_z_top,
                screw_diameter_mm=sc_diam,
                aperture_width_mm=iw,
                screw_material=palette.screw_material,
                screw_color=palette.screw_color,
            )
            lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    # 5. Staggered Horizontal Y-Walls connecting each apex cavity (a+1) to its left (a) & right (a+2) base cavities
    l_ov = max(iw_min, 0.5 * (w - t_sep))
    for apex_res, _c_left, ax0, ax1, cx_a in apex_spans:
        triplet_y_walls = [
            (apex_res - 1, apex_res, ax0, cx_a - 0.5 * t_sep),
            (apex_res, apex_res + 1, cx_a + 0.5 * t_sep, ax1),
        ]
        for ra, rb, wx0, wx1 in triplet_y_walls:
            lo_p, hi_p = (ra, rb) if ra < rb else (rb, ra)
            is_seq = hi_p == lo_p + 1
            raw_iw = float(params.iris_widths_mm[lo_p]) if is_seq else float(cross_width_map.get((lo_p, hi_p), 0.0))
            is_neg = (lo_p, hi_p) in neg_pairs
            xm = 0.5 * (wx0 + wx1)
            ym = 0.0
            tag = f"{lo_p + 1}_{hi_p + 1}"
            if raw_iw <= 1e-6:
                parts.append(
                    _make_part(
                        part_id=f"ct_wall_y_{tag}_solid",
                        name=f"CT Solid Y-Wall {lo_p + 1}-{hi_p + 1}",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.iris_color,
                        primitives=[
                            BoxPrimitive3D(wx0, -0.5 * t_sep, 0.0, wx1, 0.5 * t_sep, h, dxf_layer="CAVITY_WALLS")
                        ],
                    )
                )
                continue
            lo_y_cav, hi_y_cav = (ra, rb) if centers_xy[ra][1] < centers_xy[rb][1] else (rb, ra)
            if is_neg and params.cross_coupling_style == "capacitive_probe":
                r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot = _resolve_mmwave_cross_probe_dims(
                    l_ov, h, params.rod_lengths_mm[lo_p], params.rod_lengths_mm[hi_p]
                )
                _record_quadrant_wall_opening(
                    ct_corners[lo_y_cav],
                    centers_xy[lo_y_cav][0],
                    centers_xy[lo_y_cav][1],
                    "n",
                    xm - r_bore_wall,
                    xm + r_bore_wall,
                )
                _record_quadrant_wall_opening(
                    ct_corners[hi_y_cav],
                    centers_xy[hi_y_cav][0],
                    centers_xy[hi_y_cav][1],
                    "s",
                    xm - r_bore_wall,
                    xm + r_bore_wall,
                )
                if xm - r_bore_wall > wx0 + 1e-4:
                    parts.append(
                        _make_part(
                            part_id=f"ct_wall_y_{tag}_left",
                            name=f"CT Y-Wall {lo_p + 1}-{hi_p + 1} Left Side",
                            category="iris_wall",
                            material=palette.housing_material,
                            color=palette.iris_color,
                            primitives=[
                                BoxPrimitive3D(
                                    wx0, -0.5 * t_sep, 0.0, xm - r_bore_wall, 0.5 * t_sep, h, dxf_layer="CAVITY_WALLS"
                                )
                            ],
                        )
                    )
                if wx1 > xm + r_bore_wall + 1e-4:
                    parts.append(
                        _make_part(
                            part_id=f"ct_wall_y_{tag}_right",
                            name=f"CT Y-Wall {lo_p + 1}-{hi_p + 1} Right Side",
                            category="iris_wall",
                            material=palette.housing_material,
                            color=palette.iris_color,
                            primitives=[
                                BoxPrimitive3D(
                                    xm + r_bore_wall, -0.5 * t_sep, 0.0, wx1, 0.5 * t_sep, h, dxf_layer="CAVITY_WALLS"
                                )
                            ],
                        )
                    )
                parts.append(
                    _make_part(
                        part_id=f"ct_wall_y_{tag}_sill",
                        name=f"CT Y-Wall {lo_p + 1}-{hi_p + 1} U-Slot Sill",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=palette.iris_color,
                        primitives=[
                            BoxPrimitive3D(
                                xm - r_bore_wall,
                                -0.5 * t_sep,
                                0.0,
                                xm + r_bore_wall,
                                0.5 * t_sep,
                                z_slot_bot,
                                dxf_layer="CAVITY_WALLS",
                                dxf_emit=False,
                            )
                        ],
                    )
                )
                z_samples_cty = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
                r_post_max_cty = max(
                    max(
                        _post_radius_at_z(
                            params, params.rod_lengths_mm[lo_p], (h - zs) if (lo_p in inverted_posts) else zs, axis="y"
                        )
                        for zs in z_samples_cty
                    ),
                    max(
                        _post_radius_at_z(
                            params, params.rod_lengths_mm[hi_p], (h - zs) if (hi_p in inverted_posts) else zs, axis="y"
                        )
                        for zs in z_samples_cty
                    ),
                )
                pen = resolve_cross_probe_pen(params, lo_p, hi_p, r_post_max=r_post_max_cty)
                _append_panel_with_circular_holes(
                    parts=parts,
                    part_id_prefix=f"cross_bushing_{tag}",
                    name_prefix=f"CT Cross {lo_p + 1}-{hi_p + 1} Drop-In PTFE Insulator Block",
                    category="iris_wall",
                    material="ptfe",
                    color="#f1f5f9",
                    axis="y",
                    u_min=z_slot_bot,
                    u_max=h,
                    v_min=xm - r_bore_wall,
                    v_max=xm + r_bore_wall,
                    w_min=-0.5 * t_sep,
                    w_max=0.5 * t_sep,
                    holes_uvr=((z_probe, xm, r_probe_hole),),
                    opacity=0.88,
                    dxf_layer="PORTS",
                    dxf_emit=True,
                )
                parts.append(
                    _make_part(
                        part_id=f"cross_probe_{tag}",
                        name=f"CT Cross {lo_p + 1}-{hi_p + 1} Capacitive E-Probe (pen={pen:.2f} mm)",
                        category="iris_wall",
                        material="brass",
                        color="#fbbf24",
                        primitives=[
                            CylinderPrimitive3D(
                                center_start=(xm, -0.5 * t_sep - pen, z_probe),
                                axis="y",
                                length=t_sep + 2.0 * pen,
                                radius=r_probe,
                                segments=16,
                                dxf_layer="PORTS",
                                dxf_emit=True,
                            )
                        ],
                    )
                )
                continue

            iw_y = ct_widths.effective[lo_p]
            _record_quadrant_wall_opening(
                ct_corners[lo_y_cav],
                centers_xy[lo_y_cav][0],
                centers_xy[lo_y_cav][1],
                "n",
                xm - 0.5 * iw_y,
                xm + 0.5 * iw_y,
            )
            _record_quadrant_wall_opening(
                ct_corners[hi_y_cav],
                centers_xy[hi_y_cav][0],
                centers_xy[hi_y_cav][1],
                "s",
                xm - 0.5 * iw_y,
                xm + 0.5 * iw_y,
            )
            fin_color_y = "#38bdf8" if is_neg else palette.iris_color
            if xm - 0.5 * iw_y > wx0 + 1e-4:
                parts.append(
                    _make_part(
                        part_id=f"ct_iris_y_{tag}_left",
                        name=f"CT Y-Iris {lo_p + 1}-{hi_p + 1} Left Fin (w={iw_y:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=fin_color_y,
                        primitives=[
                            BoxPrimitive3D(
                                wx0, -0.5 * t_sep, 0.0, xm - 0.5 * iw_y, 0.5 * t_sep, h, dxf_layer="CAVITY_WALLS"
                            )
                        ],
                    )
                )
            if wx1 > xm + 0.5 * iw_y + 1e-4:
                parts.append(
                    _make_part(
                        part_id=f"ct_iris_y_{tag}_right",
                        name=f"CT Y-Iris {lo_p + 1}-{hi_p + 1} Right Fin (w={iw_y:.2f} mm)",
                        category="iris_wall",
                        material=palette.housing_material,
                        color=fin_color_y,
                        primitives=[
                            BoxPrimitive3D(
                                xm + 0.5 * iw_y, -0.5 * t_sep, 0.0, wx1, 0.5 * t_sep, h, dxf_layer="CAVITY_WALLS"
                            )
                        ],
                    )
                )
            sc_d = iris_screw_ds[lo_p] if is_seq else params.iris_coupling_screw_depth_mm
            if is_neg and params.cross_coupling_style == "coupling_screw_window":
                sc_d = max(sc_d, cross_screw_depth)
            if sc_d > 0.05:
                sc_diam = iris_screw_diams[lo_p] if is_seq else cross_screw_default_d
                sc_x, sc_y, sc_r = _append_top_coupling_screw(
                    parts=parts,
                    part_id=f"ct_coupling_screw_{tag}",
                    name=f"CT {lo_p + 1}-{hi_p + 1} Coupling Screw (D={sc_diam:.2f}, d={sc_d:.2f} mm)",
                    cx=xm,
                    cy=ym,
                    depth_mm=sc_d,
                    cavity_h=h,
                    wall_t=t_z_top,
                    screw_diameter_mm=sc_diam,
                    aperture_width_mm=iw_y,
                    screw_material=palette.screw_material,
                    screw_color=palette.screw_color,
                )
                lid_holes_xy.append((sc_x, sc_y, sc_r / math.cos(math.pi / 16.0) + 0.02))

    # 5b. Circular Bore Corner Wedges OR Square Cavity CNC End-Mill Corner Fillets
    if params.cross_section == "circular" or (
        params.cross_section == "square" and params.cavity_corner_radius_mm > 1e-4
    ):
        for i, (cx, cy) in enumerate(centers_xy):
            c_map = {k: (v[0], v[1]) for k, v in ct_corners[i].items()}
            if params.cross_section == "circular":
                _append_circular_cavity_corner_wedges(
                    parts=parts,
                    cavity_index=i,
                    cx=cx,
                    cy=cy,
                    cavity_w=w,
                    cavity_h=h,
                    open_east=0.0,
                    open_north=0.0,
                    open_west=0.0,
                    open_south=0.0,
                    palette=palette,
                    corner_openings=c_map,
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
                    open_east=0.0,
                    open_north=0.0,
                    open_west=0.0,
                    open_south=0.0,
                    palette=palette,
                    corner_openings=c_map,
                )

    # 6. Resonator Posts & Tuning Screws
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
            lid_holes_xy.append((cx, cy, (0.5 * tuning_screw_diams[i]) / math.cos(math.pi / 16.0) + 0.02))

    cross_centerlines = [(centers_xy[ii], centers_xy[jj]) for ii, jj, _ in params.cross_iris]

    # 7. Port 1 (R1 at left end of base row) & Port 2 (RN at right end of base row)
    if params.port_face == "bottom_floor":
        p1_mount, p1_dir = "floor", "-x"
        p2_mount, p2_dir = "floor", "+x"
    elif params.port_face == "end_wall":
        p1_mount, p1_dir = "wall", "-x"
        p2_mount, p2_dir = "wall", "+x"
    else:  # side_wall (-Y directly through front wall t_y_neg)
        p1_mount, p1_dir = "wall", "-y"
        p2_mount, p2_dir = "wall", "-y"

    _append_coaxial_port_assembly(
        parts=parts,
        params=params,
        palette=palette,
        port_index=1,
        part_prefix="port1",
        mount_kind=p1_mount,  # type: ignore[arg-type]
        outward_dir=p1_dir,  # type: ignore[arg-type]
        cx_cav=cx_p1,
        cy_cav=cy_base,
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
        cx_cav=cx_p2,
        cy_cav=cy_base,
        rod_len=params.rod_lengths_mm[-1],
        tap_z=tap_out,
        port_z=port_out,
        post_inverted=out_inverted,
        raw_tap_h=raw_tap_out,
    )

    # 8. Drilled Removable XY Top Cover Lid
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="housing_lid_top",
        name_prefix=f"Removable Top Cover Lid (t={t_z_top:.2f} mm)",
        category="lid",
        material=palette.lid_material,
        color=palette.lid_color,
        axis="z",
        u_min=x_outer_lo,
        u_max=x_outer_hi,
        v_min=y_outer_lo,
        v_max=y_outer_hi,
        w_min=h,
        w_max=h + t_z_top,
        holes_uvr=_dedupe_holes_uvr(lid_holes_xy),
        opacity=0.32,
        cutaway_hide=True,
        dxf_layer="OUTLINE",
        dxf_emit=False,
    )

    return parts, centers_xy, cross_centerlines

