"""Coaxial cavity panels, cutaways, corners, and shared profile geometry."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from bridge_em.coax_params import _clamp, _CoaxialPalette
from bridge_em.primitives_3d import (
    AxisName,
    BoxPrimitive3D,
    OrientedPrismPrimitive3D,
    PartCategory,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    _axis_basis,
    _make_part,
)


def _append_panel_with_circular_holes(
    *,
    parts: list[PartMesh3D],
    part_id_prefix: str,
    name_prefix: str,
    category: PartCategory,
    material: str,
    color: str,
    axis: AxisName,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    w_min: float,
    w_max: float,
    holes_uvr: Sequence[tuple[float, float, float]],
    opacity: float = 1.0,
    cutaway_hide: bool = False,
    dxf_layer: str = "CAVITY_WALLS",
    dxf_emit: bool = True,
) -> None:
    """Append watertight wall/floor/lid panel(s) with exact circular through-holes (2D BSP)."""
    if not holes_uvr:
        e1, e2, e3 = _axis_basis(axis)
        xs = [
            u * e1[0] + v * e2[0] + w * e3[0]
            for u in (u_min, u_max)
            for v in (v_min, v_max)
            for w in (w_min, w_max)
        ]
        ys = [
            u * e1[1] + v * e2[1] + w * e3[1]
            for u in (u_min, u_max)
            for v in (v_min, v_max)
            for w in (w_min, w_max)
        ]
        zs = [
            u * e1[2] + v * e2[2] + w * e3[2]
            for u in (u_min, u_max)
            for v in (v_min, v_max)
            for w in (w_min, w_max)
        ]
        parts.append(
            _make_part(
                part_id=part_id_prefix,
                name=name_prefix,
                category=category,
                material=material,
                color=color,
                opacity=opacity,
                cutaway_hide=cutaway_hide,
                primitives=[
                    BoxPrimitive3D(
                        min(xs),
                        min(ys),
                        min(zs),
                        max(xs),
                        max(ys),
                        max(zs),
                        dxf_layer=dxf_layer,
                        dxf_emit=dxf_emit,
                    )
                ],
            )
        )
        return

    # Recursive 2D BSP partitioning handles arbitrary 1D and 2D hole layouts cleanly
    def _partition_2d(
        u0: float,
        u1: float,
        v0: float,
        v1: float,
        hs: list[tuple[float, float, float]],
    ) -> list[tuple[float, float, float, float, tuple[float, float, float]]]:
        if len(hs) == 1:
            return [(u0, u1, v0, v1, hs[0])]
        best_clear = -1e9
        best_split: tuple[
            str, float, list[tuple[float, float, float]], list[tuple[float, float, float]]
        ] | None = None
        for axis_tag, coord_idx, lo_bound, hi_bound in (
            ("u", 0, u0, u1),
            ("v", 1, v0, v1),
        ):
            ordered = sorted(hs, key=lambda item: item[coord_idx])
            for idx_s in range(len(ordered) - 1):
                if ordered[idx_s + 1][coord_idx] - ordered[idx_s][coord_idx] < 1e-4:
                    continue
                left_grp = ordered[: idx_s + 1]
                right_grp = ordered[idx_s + 1 :]
                max_left = max(h[coord_idx] + h[2] for h in left_grp)
                min_right = min(h[coord_idx] - h[2] for h in right_grp)
                split_pos = 0.5 * (max_left + min_right)
                clear = min_right - max_left
                if not (lo_bound + 1e-4 < split_pos < hi_bound - 1e-4):
                    continue
                if clear > best_clear:
                    best_clear = clear
                    best_split = (axis_tag, split_pos, left_grp, right_grp)
        if best_split is None:
            # Degenerate overlapping centers fallback: split along wider spread
            u_span = max(h[0] for h in hs) - min(h[0] for h in hs)
            v_span = max(h[1] for h in hs) - min(h[1] for h in hs)
            c_idx = 0 if u_span >= v_span else 1
            ordered = sorted(hs, key=lambda item: item[c_idx])
            mid = len(ordered) // 2
            s_pos = 0.5 * (ordered[mid - 1][c_idx] + ordered[mid][c_idx])
            if c_idx == 0:
                return _partition_2d(u0, s_pos, v0, v1, ordered[:mid]) + _partition_2d(
                    s_pos, u1, v0, v1, ordered[mid:]
                )
            return _partition_2d(u0, u1, v0, s_pos, ordered[:mid]) + _partition_2d(
                u0, u1, s_pos, v1, ordered[mid:]
            )
        axis_tag, split_pos, left_grp, right_grp = best_split
        if axis_tag == "u":
            return _partition_2d(u0, split_pos, v0, v1, left_grp) + _partition_2d(
                split_pos, u1, v0, v1, right_grp
            )
        return _partition_2d(u0, u1, v0, split_pos, left_grp) + _partition_2d(
            u0, u1, split_pos, v1, right_grp
        )

    sub_panels = _partition_2d(u_min, u_max, v_min, v_max, list(holes_uvr))

    n_semi = 8
    seg_idx = 0
    for ua, ub, va, vb, (uc_raw, vc_raw, rh_raw) in sub_panels:
        span_u = max(1e-6, ub - ua)
        span_v = max(1e-6, vb - va)
        edge_guard = min(0.04, max(0.003, 0.05 * min(span_u, span_v)))
        rh = min(
            rh_raw,
            max(0.004, 0.5 * span_u - edge_guard),
            max(0.004, 0.5 * span_v - edge_guard),
        )
        uc = _clamp(uc_raw, ua + rh + edge_guard, ub - rh - edge_guard)
        vc = _clamp(vc_raw, va + rh + edge_guard, vb - rh - edge_guard)

        left_arc = [
            (
                uc - rh * math.cos(-0.5 * math.pi + math.pi * k / n_semi),
                vc + rh * math.sin(-0.5 * math.pi + math.pi * k / n_semi),
            )
            for k in range(1, n_semi)
        ]
        left_poly: tuple[tuple[float, float], ...] = (
            (ua, va),
            (uc, va),
            (uc, vc - rh),
            *left_arc,
            (uc, vc + rh),
            (uc, vb),
            (ua, vb),
        )

        right_arc = [
            (
                uc + rh * math.cos(0.5 * math.pi - math.pi * k / n_semi),
                vc + rh * math.sin(0.5 * math.pi - math.pi * k / n_semi),
            )
            for k in range(1, n_semi)
        ]
        right_poly: tuple[tuple[float, float], ...] = (
            (uc, va),
            (ub, va),
            (ub, vb),
            (uc, vb),
            (uc, vc + rh),
            *right_arc,
            (uc, vc - rh),
        )

        for poly in (left_poly, right_poly):
            seg_idx += 1
            pid = part_id_prefix if seg_idx == 1 else f"{part_id_prefix}_{seg_idx}"
            pname = name_prefix if seg_idx == 1 else f"{name_prefix} (Section {seg_idx})"
            parts.append(
                _make_part(
                    part_id=pid,
                    name=pname,
                    category=category,
                    material=material,
                    color=color,
                    opacity=opacity,
                    cutaway_hide=cutaway_hide,
                    primitives=[
                        OrientedPrismPrimitive3D(
                            origin=(0.0, 0.0, 0.0),
                            axis=axis,
                            points_uv=poly,
                            w_min=w_min,
                            w_max=w_max,
                            dxf_layer=dxf_layer,
                            dxf_emit=dxf_emit,
                        )
                    ],
                )
            )


def _append_cutaway_wall_with_port_pads(
    *,
    parts: list[PartMesh3D],
    part_id_prefix: str,
    name_prefix: str,
    pad_id_prefix: str = "housing_wall_port_pad",
    material: str,
    color: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
    holes_zx: Sequence[tuple[float, float, float]],
    pad_margin_mm: float | None = None,
    dxf_layer: str = "CAVITY_WALLS",
    dxf_emit: bool = True,
) -> None:
    """Append a -Y/+Y inspection wall that cuts open in cutaway while keeping floor-anchored port mounting pads."""
    if not holes_zx:
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix=part_id_prefix,
            name_prefix=name_prefix,
            category="housing",
            material=material,
            color=color,
            axis="y",
            u_min=z_min,
            u_max=z_max,
            v_min=x_min,
            v_max=x_max,
            w_min=y_min,
            w_max=y_max,
            holes_uvr=(),
            cutaway_hide=True,
            dxf_layer=dxf_layer,
            dxf_emit=dxf_emit,
        )
        return

    h_span = max(1e-4, z_max - z_min)
    min_strip = min(0.25, max(0.05, 0.06 * h_span))
    ordered = sorted(holes_zx, key=lambda item: float(item[1]))

    # Build desired [px0, px1, pz1, holes_list] per hole, then merge overlapping X pedestals cleanly
    raw_pads: list[list[object]] = []
    for z_c_raw, x_c_raw, r_h_raw in ordered:
        z_c = float(z_c_raw)
        x_c = float(x_c_raw)
        r_h = float(r_h_raw)
        pad_m = (
            float(pad_margin_mm)
            if pad_margin_mm is not None
            else max(0.18, min(1.5, 0.44 * r_h, 0.14 * h_span))
        )
        px0 = max(x_min, x_c - r_h - pad_m)
        px1 = min(x_max, x_c + r_h + pad_m)
        if px0 - x_min < min_strip:
            px0 = x_min
        if x_max - px1 < min_strip:
            px1 = x_max
        pz1 = min(z_max, z_c + r_h + pad_m)
        if z_max - pz1 < min_strip:
            pz1 = z_max
        raw_pads.append([px0, px1, pz1, [(z_c, x_c, r_h)]])

    merged_pads: list[tuple[float, float, float, list[tuple[float, float, float]]]] = []
    for item in raw_pads:
        px0_cur = float(item[0])  # type: ignore[arg-type]
        px1_cur = float(item[1])  # type: ignore[arg-type]
        pz1_cur = float(item[2])  # type: ignore[arg-type]
        hs_cur = list(item[3])  # type: ignore[arg-type]
        if not merged_pads:
            merged_pads.append((px0_cur, px1_cur, pz1_cur, hs_cur))
            continue
        prev_x0, prev_x1, prev_z1, prev_hs = merged_pads[-1]
        if px0_cur < prev_x1 + min_strip:
            max_prev_hole_x = max(h_it[1] + h_it[2] for h_it in prev_hs)
            min_cur_hole_x = min(h_it[1] - h_it[2] for h_it in hs_cur)
            if min_cur_hole_x - max_prev_hole_x >= 0.16:
                x_split = 0.5 * (max_prev_hole_x + min_cur_hole_x)
                merged_pads[-1] = (prev_x0, x_split, prev_z1, prev_hs)
                merged_pads.append((x_split, max(x_split + 0.08, px1_cur), pz1_cur, hs_cur))
            else:
                merged_pads[-1] = (
                    prev_x0,
                    max(prev_x1, px1_cur),
                    max(prev_z1, pz1_cur),
                    prev_hs + hs_cur,
                )
        else:
            merged_pads.append((px0_cur, px1_cur, pz1_cur, hs_cur))

    cut_idx = 0
    cursor_x = x_min
    emit_sub_xy = bool(dxf_emit and not part_id_prefix.startswith("housing_wall_"))

    def _add_cut_box(bx0: float, bx1: float, bz0: float, bz1: float, emit_xy: bool) -> None:
        nonlocal cut_idx
        if bx1 - bx0 < 1e-4 or bz1 - bz0 < 1e-4:
            return
        cut_idx += 1
        pid = part_id_prefix if cut_idx == 1 else f"{part_id_prefix}_{cut_idx}"
        pname = name_prefix if cut_idx == 1 else f"{name_prefix} (Cutaway Section {cut_idx})"
        parts.append(
            _make_part(
                part_id=pid,
                name=pname,
                category="housing",
                material=material,
                color=color,
                cutaway_hide=True,
                primitives=[
                    BoxPrimitive3D(
                        bx0,
                        y_min,
                        bz0,
                        bx1,
                        y_max,
                        bz1,
                        dxf_layer=dxf_layer,
                        dxf_emit=emit_xy,
                    )
                ],
            )
        )

    for pad_idx, (px0, px1, pz1, pad_holes) in enumerate(merged_pads, start=1):
        if px0 > cursor_x + 1e-4:
            _add_cut_box(cursor_x, px0, z_min, z_max, emit_sub_xy)
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix=f"{pad_id_prefix}_{pad_idx}",
            name_prefix=f"{name_prefix} Port {pad_idx} Mounting Collar",
            category="housing",
            material=material,
            color=color,
            axis="y",
            u_min=z_min,
            u_max=pz1,
            v_min=px0,
            v_max=px1,
            w_min=y_min,
            w_max=y_max,
            holes_uvr=pad_holes,
            cutaway_hide=False,
            dxf_layer=dxf_layer,
            dxf_emit=False,
        )
        if z_max > pz1 + 1e-4:
            _add_cut_box(px0, px1, pz1, z_max, False)
        cursor_x = px1

    if x_max > cursor_x + 1e-4:
        _add_cut_box(cursor_x, x_max, z_min, z_max, emit_sub_xy)


def _append_circular_cavity_corner_wedges(
    *,
    parts: list[PartMesh3D],
    cavity_index: int,
    cx: float,
    cy: float,
    cavity_w: float,
    cavity_h: float,
    open_east: float | tuple[float, float],
    open_north: float | tuple[float, float],
    open_west: float | tuple[float, float],
    open_south: float | tuple[float, float],
    palette: _CoaxialPalette,
    corner_openings: Mapping[
        str, tuple[float | tuple[float, float], float | tuple[float, float]]
    ]
    | None = None,
) -> None:
    """Append 4 CNC-milled circular bore corner filler wedges inside square cell [-R, +R]^2.

    Supports ``(open_half_width, open_height)`` per side or per-quadrant ``corner_openings``:
    when any adjacent side has a partial-height iris (``open_height < cavity_h - 1e-4``), splits
    the corner filler cleanly into watertight Z-tiers so the upper lintel region closes to ``0.0``
    with zero floating gaps, and omits the wedge cleanly when an opening reaches ``>= R``.
    """

    def _norm_side(spec: float | tuple[float, float]) -> tuple[float, float]:
        if isinstance(spec, tuple):
            sw, sh = float(spec[0]), float(spec[1])
            if sw <= 1e-4 or sh <= 1e-4:
                return (0.0, 0.0)
            return (sw, _clamp(sh, 0.0, cavity_h))
        sw = float(spec)
        return (sw, cavity_h) if sw > 1e-4 else (0.0, 0.0)

    e_spec = _norm_side(open_east)
    n_spec = _norm_side(open_north)
    w_spec = _norm_side(open_west)
    s_spec = _norm_side(open_south)

    def _corner_pair(
        key: str,
        def_h: tuple[float, float],
        def_v: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        if corner_openings is not None and key in corner_openings:
            ch_raw, cv_raw = corner_openings[key]
            return (_norm_side(ch_raw), _norm_side(cv_raw))
        return (def_h, def_v)

    R = 0.5 * cavity_w
    corners: tuple[
        tuple[str, str, float, float, tuple[float, float], tuple[float, float]], ...
    ] = (
        ("ne", "NE", 1.0, 1.0, *_corner_pair("ne", e_spec, n_spec)),
        ("nw", "NW", -1.0, 1.0, *_corner_pair("nw", w_spec, n_spec)),
        ("sw", "SW", -1.0, -1.0, *_corner_pair("sw", w_spec, s_spec)),
        ("se", "SE", 1.0, -1.0, *_corner_pair("se", e_spec, s_spec)),
    )

    for suffix, label, sx, sy, (w_horiz, h_horiz), (w_vert, h_vert) in corners:
        raw_breaks = [0.0, cavity_h]
        for w_s, h_s in ((w_horiz, h_horiz), (w_vert, h_vert)):
            if w_s > 1e-4 and 1e-4 < h_s < cavity_h - 1e-4:
                raw_breaks.append(h_s)
        raw_breaks.sort()
        z_breaks: list[float] = [raw_breaks[0]]
        for zv in raw_breaks[1:]:
            if zv - z_breaks[-1] > 1e-4:
                z_breaks.append(zv)
            elif abs(zv - cavity_h) <= 1e-9:
                z_breaks[-1] = cavity_h

        n_tiers = len(z_breaks) - 1
        emitted_idx = 0
        for t_idx in range(n_tiers):
            z0 = z_breaks[t_idx]
            z1 = z_breaks[t_idx + 1]
            if z1 - z0 <= 1e-4:
                continue
            a_horiz_raw = w_horiz if (w_horiz > 1e-4 and h_horiz > z0 + 1e-4) else 0.0
            a_vert_raw = w_vert if (w_vert > 1e-4 and h_vert > z0 + 1e-4) else 0.0
            if a_horiz_raw >= R - 1e-4 or a_vert_raw >= R - 1e-4:
                continue
            a_h = _clamp(a_horiz_raw, 0.0, R)
            a_v = _clamp(a_vert_raw, 0.0, R)
            th0 = math.asin(_clamp(a_h / R, 0.0, 1.0))
            th1 = math.acos(_clamp(a_v / R, 0.0, 1.0))
            if th1 - th0 <= 0.05:
                continue

            n_arc = max(4, math.ceil(8.0 * (th1 - th0) / (0.5 * math.pi)))
            q1_pts: list[tuple[float, float]] = [(R, R)]
            if a_v > 1e-4:
                q1_pts.append((a_v, R))
            for k in range(n_arc + 1):
                th = th1 - (th1 - th0) * k / n_arc
                q1_pts.append((R * math.cos(th), R * math.sin(th)))
            if a_h > 1e-4:
                q1_pts.append((R, a_h))

            world_pts = [(cx + sx * u, cy + sy * v) for u, v in q1_pts]
            if sx * sy < 0.0:
                world_pts.reverse()

            emitted_idx += 1
            pid = (
                f"cavity_{cavity_index + 1}_corner_{suffix}"
                if n_tiers == 1
                else f"cavity_{cavity_index + 1}_corner_{suffix}_tier_{emitted_idx}"
            )
            pname = (
                f"Cavity {cavity_index + 1} Circular Bore {label} Web"
                if n_tiers == 1
                else f"Cavity {cavity_index + 1} Circular Bore {label} Web (z={z0:.2f}..{z1:.2f} mm)"
            )
            parts.append(
                _make_part(
                    part_id=pid,
                    name=pname,
                    category="housing",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        PolygonPrismPrimitive3D(
                            points_xy=tuple(world_pts),
                            z_min=z0,
                            z_max=z1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=(z0 <= 1e-4),
                        )
                    ],
                )
            )


def _append_square_cavity_corner_fillets(
    *,
    parts: list[PartMesh3D],
    cavity_index: int,
    cx: float,
    cy: float,
    cavity_w: float,
    cavity_h: float,
    corner_radius_mm: float,
    open_east: float | tuple[float, float],
    open_north: float | tuple[float, float],
    open_west: float | tuple[float, float],
    open_south: float | tuple[float, float],
    palette: _CoaxialPalette,
    half_len_x: float | None = None,
    corner_openings: Mapping[
        str, tuple[float | tuple[float, float], float | tuple[float, float]]
    ]
    | None = None,
) -> None:
    """Append 4 CNC end-mill internal corner fillet wedges inside rectangular pocket [-Rx, +Rx] x [-Ry, +Ry].

    Each wedge fills the concave corner outside the quarter-circle of radius ``corner_radius_mm``
    centered at ``(Rx - r_c, Ry - r_c)`` and automatically clips against any adjacent iris or port
    opening (including watertight Z-tier splitting for partial-height irises).
    """
    Ry = 0.5 * cavity_w
    Rx = float(half_len_x) if half_len_x is not None else Ry
    r_c = _clamp(float(corner_radius_mm), 0.0, 0.44 * min(cavity_w, 2.0 * Rx))
    if r_c <= 1e-4:
        return
    inner_x = Rx - r_c
    inner_y = Ry - r_c

    def _norm_side(spec: float | tuple[float, float]) -> tuple[float, float]:
        if isinstance(spec, tuple):
            sw, sh = float(spec[0]), float(spec[1])
            if sw <= 1e-4 or sh <= 1e-4:
                return (0.0, 0.0)
            return (sw, _clamp(sh, 0.0, cavity_h))
        sw = float(spec)
        return (sw, cavity_h) if sw > 1e-4 else (0.0, 0.0)

    e_spec = _norm_side(open_east)
    n_spec = _norm_side(open_north)
    w_spec = _norm_side(open_west)
    s_spec = _norm_side(open_south)

    def _corner_pair(
        key: str,
        def_h: tuple[float, float],
        def_v: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        if corner_openings is not None and key in corner_openings:
            ch_raw, cv_raw = corner_openings[key]
            return (_norm_side(ch_raw), _norm_side(cv_raw))
        return (def_h, def_v)

    corners: tuple[
        tuple[str, str, float, float, tuple[float, float], tuple[float, float]], ...
    ] = (
        ("ne", "NE", 1.0, 1.0, *_corner_pair("ne", e_spec, n_spec)),
        ("nw", "NW", -1.0, 1.0, *_corner_pair("nw", w_spec, n_spec)),
        ("sw", "SW", -1.0, -1.0, *_corner_pair("sw", w_spec, s_spec)),
        ("se", "SE", 1.0, -1.0, *_corner_pair("se", e_spec, s_spec)),
    )

    for suffix, label, sx, sy, (w_horiz, h_horiz), (w_vert, h_vert) in corners:
        raw_breaks = [0.0, cavity_h]
        for w_s, h_s, lim_in in ((w_horiz, h_horiz, inner_y), (w_vert, h_vert, inner_x)):
            if w_s > lim_in + 1e-4 and 1e-4 < h_s < cavity_h - 1e-4:
                raw_breaks.append(h_s)
        raw_breaks.sort()
        z_breaks: list[float] = [raw_breaks[0]]
        for zv in raw_breaks[1:]:
            if zv - z_breaks[-1] > 1e-4:
                z_breaks.append(zv)
            elif abs(zv - cavity_h) <= 1e-9:
                z_breaks[-1] = cavity_h

        n_tiers = len(z_breaks) - 1
        emitted_idx = 0
        for t_idx in range(n_tiers):
            z0 = z_breaks[t_idx]
            z1 = z_breaks[t_idx + 1]
            if z1 - z0 <= 1e-4:
                continue
            a_horiz_raw = w_horiz if (w_horiz > 1e-4 and h_horiz > z0 + 1e-4) else 0.0
            a_vert_raw = w_vert if (w_vert > 1e-4 and h_vert > z0 + 1e-4) else 0.0
            if a_horiz_raw >= Ry - 0.02 or a_vert_raw >= Rx - 0.02:
                continue

            # Clip arc only when an opening actually encroaches past (R - r_c)
            th0 = (
                math.asin(_clamp((a_horiz_raw - inner_y) / r_c, 0.0, 0.999))
                if a_horiz_raw > inner_y + 1e-4
                else 0.0
            )
            th1 = (
                math.acos(_clamp((a_vert_raw - inner_x) / r_c, 0.0, 0.999))
                if a_vert_raw > inner_x + 1e-4
                else 0.5 * math.pi
            )
            if th1 - th0 <= 0.05:
                continue

            n_arc = max(4, math.ceil(6.0 * (th1 - th0) / (0.5 * math.pi)))
            q1_pts: list[tuple[float, float]] = [(Rx, Ry)]
            if a_vert_raw > inner_x + 1e-4:
                q1_pts.append((a_vert_raw, Ry))
            else:
                q1_pts.append((inner_x, Ry))
            for k in range(n_arc + 1):
                th = th1 - (th1 - th0) * k / n_arc
                q1_pts.append((inner_x + r_c * math.cos(th), inner_y + r_c * math.sin(th)))
            if a_horiz_raw > inner_y + 1e-4:
                q1_pts.append((Rx, a_horiz_raw))
            else:
                q1_pts.append((Rx, inner_y))

            # Deduplicate consecutive near-identical vertices
            clean_q1: list[tuple[float, float]] = []
            for pt in q1_pts:
                if not clean_q1 or math.hypot(pt[0] - clean_q1[-1][0], pt[1] - clean_q1[-1][1]) > 1e-5:
                    clean_q1.append(pt)
            if len(clean_q1) < 3:
                continue

            world_pts = [(cx + sx * u, cy + sy * v) for u, v in clean_q1]
            if sx * sy < 0.0:
                world_pts.reverse()

            emitted_idx += 1
            pid = (
                f"cavity_{cavity_index + 1}_fillet_{suffix}"
                if n_tiers == 1
                else f"cavity_{cavity_index + 1}_fillet_{suffix}_tier_{emitted_idx}"
            )
            pname = (
                f"Cavity {cavity_index + 1} CNC Corner Fillet R{r_c:.2f} {label}"
                if n_tiers == 1
                else f"Cavity {cavity_index + 1} CNC Corner Fillet R{r_c:.2f} {label} (z={z0:.2f}..{z1:.2f} mm)"
            )
            parts.append(
                _make_part(
                    part_id=pid,
                    name=pname,
                    category="housing",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        PolygonPrismPrimitive3D(
                            points_xy=tuple(world_pts),
                            z_min=z0,
                            z_max=z1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=(z0 <= 1e-4),
                        )
                    ],
                )
            )


def _square_hollow_cup_quadrant_prisms(
    *,
    cx: float,
    cy: float,
    half_a: float,
    r_bore: float,
    z_min: float,
    z_max: float,
    n_quarter: int = 6,
) -> list[tuple[str, str, OrientedPrismPrimitive3D]]:
    """Build 4 exact watertight quadrant wedges forming a square-outer / circular-inner hollow cup."""
    rb = _clamp(r_bore, 0.1, half_a - 0.08)
    q1_uv: list[tuple[float, float]] = [
        (rb, 0.0),
        (half_a, 0.0),
        (half_a, half_a),
        (0.0, half_a),
        (0.0, rb),
    ]
    for k in range(1, n_quarter):
        th = 0.5 * math.pi * (1.0 - k / n_quarter)
        q1_uv.append((rb * math.cos(th), rb * math.sin(th)))

    quads: tuple[tuple[str, str, int], ...] = (
        ("ne", "NE", 0),
        ("nw", "NW", 1),
        ("sw", "SW", 2),
        ("se", "SE", 3),
    )
    out: list[tuple[str, str, OrientedPrismPrimitive3D]] = []
    for suffix, label, rot_idx in quads:
        if rot_idx == 0:
            rot_uv = tuple(q1_uv)
        elif rot_idx == 1:
            rot_uv = tuple((-v, u) for u, v in q1_uv)
        elif rot_idx == 2:
            rot_uv = tuple((-u, -v) for u, v in q1_uv)
        else:
            rot_uv = tuple((v, -u) for u, v in q1_uv)

        out.append(
            (
                suffix,
                label,
                OrientedPrismPrimitive3D(
                    origin=(cx, cy, 0.0),
                    axis="z",
                    points_uv=rot_uv,
                    w_min=z_min,
                    w_max=z_max,
                    dxf_layer="RESONATORS",
                    dxf_emit=False,
                ),
            )
        )
    return out


def _dedupe_holes_uvr(
    holes: Sequence[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    """Deduplicate identical hole centers so 2D BSP partitioning never shifts coincident bores."""
    out: list[tuple[float, float, float]] = []
    seen: dict[tuple[int, int], int] = {}
    for u, v, r in holes:
        key = (round(u * 1000), round(v * 1000))
        if key in seen:
            idx_e = seen[key]
            if r > out[idx_e][2]:
                out[idx_e] = (u, v, r)
        else:
            seen[key] = len(out)
            out.append((u, v, r))
    return out


def _hex_polygon_xy(cx: float, cy: float, radius: float) -> tuple[tuple[float, float], ...]:
    return tuple(
        (
            cx + radius * math.cos(math.pi * k / 3.0),
            cy + radius * math.sin(math.pi * k / 3.0),
        )
        for k in range(6)
    )
