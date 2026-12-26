"""Shared coaxial cavity 3D CAD sub-assemblies (resonators, ports, panels, cross-probes)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

from bridge_em.primitives_3d import (
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    AxisName,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    OrientedPrismPrimitive3D,
    PartCategory,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    RevolvedProfilePrimitive3D,
    SolidPrimitive3D,
    _axis_basis,
    _make_part,
)
from bridge_em.coax_params import (
    _clamp,
    CoaxialCavity3DParams,
    _CoaxialPalette,
    _effective_hollow_bore_depth,
    _resolve_top_hat_diameter,
    _resolve_hollow_bore_diameter,
    _resolve_top_hat_thickness,
    _resolve_sir_upper_height,
    _post_radius_at_z,
    _post_max_radius,
    resolve_tuning_screw_diameters,
    resolve_cross_probe_pen,
    resolve_feedthrough_dims,
    resolve_housing_wall_thicknesses,
)


class _ScrewOuterShaftCylinder3D(CylinderPrimitive3D):
    """Outer screw shaft stub beyond the hex locknut (is-a CylinderPrimitive3D for STEP/mesh/DXF)."""


def _resolve_mmwave_cross_probe_dims(
    w_span: float,
    h: float,
    rl_a: float,
    rl_b: float,
) -> tuple[float, float, float, float, float]:
    """Compute mmWave-proportional (r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot)."""
    is_mmw = w_span < 5.0 or h < 5.0
    z_margin = min(0.5, max(0.03, 0.10 * h)) if is_mmw else 0.5
    d_bore_wall = min(4.2, 0.35 * w_span, 0.5 * h, max(0.10, h - 2.0 * z_margin))
    r_bore_wall = max(0.05, 0.5 * d_bore_wall)
    z_lo = r_bore_wall + z_margin
    z_hi = max(z_lo, h - r_bore_wall - z_margin)
    z_probe = _clamp(0.76 * min(rl_a, rl_b), z_lo, z_hi)
    z_slot_bot = max(min(0.5, z_margin), z_probe - r_bore_wall)

    r_floor = 0.03 if is_mmw else 0.35
    bush_wall_min = min(0.06, max(0.012, 0.16 * r_bore_wall)) if is_mmw else 0.06
    hole_pad = min(0.01, max(0.002, 0.03 * r_bore_wall)) if is_mmw else 0.01
    cos16 = math.cos(math.pi / 16.0)
    max_r_hole = max(0.02, r_bore_wall - bush_wall_min)
    max_r_probe = max(0.015, (max_r_hole - hole_pad) * cos16 - 1e-4)
    r_probe = min(0.95, max(r_floor, 0.44 * r_bore_wall), max_r_probe)
    r_probe_hole = min(max_r_hole, r_probe / cos16 + hole_pad)
    return (r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot)


def _clamp_wall_port_z(port_z: float, cavity_h: float, r_hole: float) -> float:
    """Clamp wall feedthrough height inside safe vertical margins."""
    margin = max(0.15, r_hole + 0.12) if cavity_h < 5.0 else max(0.5, r_hole + 0.35)
    if cavity_h <= 2.0 * margin:
        return 0.5 * cavity_h
    return _clamp(port_z, margin, cavity_h - margin)



def _coaxial_port_teflon_radius(
    *,
    cavity_w: float,
    rod_r: float,
    corridor: float,
    cavity_h: float,
    tap_z: float,
    port_z: float,
) -> tuple[float, float, float]:
    """Compute coordinated (pin_r, teflon_r, barrel_r) for coaxial SMA feedthroughs."""
    barrel_r = min(3.15, 0.18 * cavity_w)
    pin_r = max(
        0.08,
        min(
            0.65,
            0.35 * rod_r,
            0.22 * max(0.4, corridor),
            0.75 * min(port_z, tap_z),
            0.75 * max(0.12, cavity_h - max(port_z, tap_z)),
        ),
    )
    teflon_r = max(pin_r * 1.45, min(2.0, barrel_r * 0.64, 0.16 * cavity_w))
    return pin_r, teflon_r, barrel_r



def _floor_port_offset(
    *,
    params: CoaxialCavity3DParams,
    rod_len: float,
    teflon_r: float,
    post_inverted: bool = False,
) -> float:
    """Compute radial distance from cavity center to bottom-floor SMA feedthrough."""
    R = 0.5 * params.cavity_width_mm
    r_rod = 0.5 * params.rod_diameter_mm
    r_max_post = _post_max_radius(params, axis="x")
    hi = max(r_rod + 0.65, R - teflon_r - 0.35)
    if params.tap_style == "inductive_loop":
        lo_loop = (r_max_post if post_inverted else r_rod) + teflon_r + 0.45
        return _clamp(R - teflon_r - 0.45, min(hi, lo_loop), hi)
    if params.tap_style == "capacitive_probe":
        probe_dist = _clamp(params.tap_heights_mm[0], 0.8, max(0.8, rod_len - 0.3))
        r_t = _post_radius_at_z(params, rod_len, probe_dist)
        if post_inverted:
            r_t = max(r_t, r_max_post)
        target = max(r_t + params.probe_gap_mm + 1.1, r_rod + 0.65 * (R - r_rod))
        return _clamp(target, r_rod + teflon_r + 0.35, hi)
    # direct_tap
    lo = max(r_rod + teflon_r + 0.35, min(hi, r_max_post + 0.55))
    return _clamp(0.58 * (R + lo), lo, hi)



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



def _resolve_cross_coupling_screw_depth(params: CoaxialCavity3DParams) -> float:
    """Resolve brass coupling screw depth inside a ``coupling_screw_window`` cross-iris."""
    ch = params.cavity_height_mm
    if ch <= 2.0:
        return _clamp(max(0.25, params.iris_coupling_screw_depth_mm), 0.2, max(0.2, ch - 0.3))
    return min(ch - 1.5, max(2.5, params.iris_coupling_screw_depth_mm))



def _hex_polygon_xy(cx: float, cy: float, radius: float) -> tuple[tuple[float, float], ...]:
    return tuple(
        (
            cx + radius * math.cos(math.pi * k / 3.0),
            cy + radius * math.sin(math.pi * k / 3.0),
        )
        for k in range(6)
    )



def _append_top_coupling_screw(
    *,
    parts: list[PartMesh3D],
    part_id: str,
    name: str,
    cx: float,
    cy: float,
    depth_mm: float,
    cavity_h: float,
    wall_t: float,
    screw_diameter_mm: float,
    aperture_width_mm: float,
    screw_material: str = "silver_plated_brass",
    screw_color: str = "#e2e8f0",
) -> tuple[float, float, float]:
    """Append watertight coupling tuning screw (smooth shaft + hex locknut above top lid).

    Returns ``(cx, cy, screw_r)`` so the caller can drill a matching lid bore.
    """
    screw_r = min(0.5 * screw_diameter_mm, max(0.22, 0.38 * aperture_width_mm))
    z_tip = cavity_h - depth_mm
    z_lid_top = cavity_h + wall_t
    nut_h = min(1.2, max(0.6, 0.4 * wall_t))
    z_nut_0 = z_lid_top
    z_nut_1 = z_lid_top + nut_h
    z_shaft_top = z_nut_1 + 0.8
    r_hex = screw_r * 1.68

    parts.append(
        _make_part(
            part_id=part_id,
            name=name,
            category="tuning_screw",
            material=screw_material,
            color=screw_color,
            primitives=[
                CylinderPrimitive3D(
                    center_start=(cx, cy, z_tip),
                    axis="z",
                    length=max(0.05, z_nut_0 - z_tip),
                    radius=screw_r,
                    segments=16,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
                PolygonPrismPrimitive3D(
                    points_xy=_hex_polygon_xy(cx, cy, r_hex),
                    z_min=z_nut_0,
                    z_max=z_nut_1,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
                _ScrewOuterShaftCylinder3D(
                    center_start=(cx, cy, z_nut_1),
                    axis="z",
                    length=max(0.05, z_shaft_top - z_nut_1),
                    radius=screw_r,
                    segments=16,
                    dxf_layer="RESONATORS",
                    dxf_emit=False,
                ),
            ],
        )
    )
    return (cx, cy, screw_r)



def _append_resonator_and_screw(
    *,
    parts: list[PartMesh3D],
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    index: int,
    cx: float,
    cy: float,
    inverted: bool = False,
) -> None:
    """Append resonator post (upright or top-lid inverted across all 4 styles) and tuning screw."""
    rl = params.rod_lengths_mm[index]
    sd = params.tuning_screw_depths_mm[index]
    h = params.cavity_height_mm
    walls = resolve_housing_wall_thicknesses(params)
    t_z_bot = walls["t_z_bot"]
    t_z_top = walls["t_z_top"]
    r_rod = 0.5 * params.rod_diameter_mm
    half_a = r_rod
    is_square_post = params.post_cross_section == "square"
    screw_r = 0.5 * resolve_tuning_screw_diameters(params)[index]

    def _add_res_part(pid: str, pname: str, prim: SolidPrimitive3D) -> None:
        parts.append(
            _make_part(
                part_id=pid,
                name=pname,
                category="resonator",
                material=palette.resonator_material,
                color=palette.resonator_color,
                primitives=[prim],
            )
        )

    def _add_top_dielectric_ring(z_start: float) -> None:
        if not getattr(params, "top_diel_enabled", False):
            return
        from bridge_em.coax_dielectric import (
            TOP_LOAD_MATERIAL_TOKEN,
            TOP_LOAD_PART_ID_PREFIX,
            resolve_coax_top_dielectric,
        )

        td = resolve_coax_top_dielectric(
            params,
            tuning_screw_diameters_mm=resolve_tuning_screw_diameters(params),
        )
        r_od = 0.5 * td.od_mm
        r_id = 0.5 * td.id_mm
        prim: SolidPrimitive3D = (
            AnnularCylinderPrimitive3D(
                center_start=(cx, cy, z_start),
                axis="z",
                length=td.thickness_mm,
                r_inner=r_id,
                r_outer=r_od,
                segments=24,
                dxf_layer="DIELECTRIC",
                dxf_emit=True,
            )
            if r_id > 0.025
            else CylinderPrimitive3D(
                center_start=(cx, cy, z_start),
                axis="z",
                length=td.thickness_mm,
                radius=r_od,
                segments=24,
                dxf_layer="DIELECTRIC",
                dxf_emit=True,
            )
        )
        parts.append(
            _make_part(
                part_id=f"{TOP_LOAD_PART_ID_PREFIX}{index + 1}",
                name=(
                    f"Top Ceramic Ring {index + 1} ({td.label}, "
                    f"OD={td.od_mm:.2f}, ID={td.id_mm:.2f}, t={td.thickness_mm:.2f} mm, εr={td.er:.2f})"
                ),
                category="substrate",
                material=TOP_LOAD_MATERIAL_TOKEN,
                color="#e8dcc8",
                opacity=0.84,
                primitives=[prim],
            )
        )

    if inverted:
        z_bot = h - rl
        if params.post_style == "top_hat_disk":
            d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.65)
            r_hat = 0.5 * d_hat
            hat_t = _resolve_top_hat_thickness(params, rl)
            z_disk_top = z_bot + hat_t
            if is_square_post:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Square Stem (a={params.rod_diameter_mm:.2f}, H={h - z_disk_top:.2f} mm)",
                    BoxPrimitive3D(
                        cx - half_a,
                        cy - half_a,
                        z_disk_top,
                        cx + half_a,
                        cy + half_a,
                        h,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
                _add_res_part(
                    f"resonator_{index + 1}_top_hat",
                    f"Resonator Post {index + 1} Inverted Square Top-Hat (W={d_hat:.2f}, t={hat_t:.2f} mm)",
                    BoxPrimitive3D(
                        cx - r_hat,
                        cy - r_hat,
                        z_bot,
                        cx + r_hat,
                        cy + r_hat,
                        z_disk_top,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
            else:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Top-Hat (L={rl:.2f}, Dhat={d_hat:.2f} mm)",
                    RevolvedProfilePrimitive3D(
                        origin=(cx, cy, z_bot),
                        axis="z",
                        profile_rw=(
                            (0.0, 0.0),
                            (r_hat, 0.0),
                            (r_hat, hat_t),
                            (r_rod, hat_t),
                            (r_rod, rl),
                            (0.0, rl),
                        ),
                        segments=20,
                        dxf_layer="RESONATORS",
                        dxf_radii=(r_rod, r_hat),
                    ),
                )
        elif params.post_style == "stepped_sir":
            d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
            r_hat = 0.5 * d_hat
            h_open = _resolve_sir_upper_height(params, rl)
            h_stem = round(max(0.12 if rl < 2.5 else 0.5, rl - h_open), 6)
            z_step_inv = h - h_stem
            if is_square_post:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Square SIR Stem (a={params.rod_diameter_mm:.2f}, H={h_stem:.2f} mm)",
                    BoxPrimitive3D(
                        cx - half_a,
                        cy - half_a,
                        z_step_inv,
                        cx + half_a,
                        cy + half_a,
                        h,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
                _add_res_part(
                    f"resonator_{index + 1}_sir_step",
                    f"Resonator Post {index + 1} Inverted Square SIR Lower Block (W={d_hat:.2f}, L={rl:.2f} mm)",
                    BoxPrimitive3D(
                        cx - r_hat,
                        cy - r_hat,
                        z_bot,
                        cx + r_hat,
                        cy + r_hat,
                        z_step_inv,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
            else:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Stepped SIR (L={rl:.2f}, Dstep={d_hat:.2f} mm)",
                    RevolvedProfilePrimitive3D(
                        origin=(cx, cy, z_bot),
                        axis="z",
                        profile_rw=(
                            (0.0, 0.0),
                            (r_hat, 0.0),
                            (r_hat, h_open),
                            (r_rod, h_open),
                            (r_rod, rl),
                            (0.0, rl),
                        ),
                        segments=20,
                        dxf_layer="RESONATORS",
                        dxf_radii=(r_rod, r_hat),
                    ),
                )
        elif params.post_style == "t_shaped_sir":
            d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
            r_hat = 0.5 * d_hat
            h_open = _resolve_sir_upper_height(params, rl)
            h_stem = round(max(0.12 if rl < 2.5 else 0.5, rl - h_open), 6)
            z_step_inv = h - h_stem
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Inverted T-SIR Stem (a={params.rod_diameter_mm:.2f}, H={h_stem:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    z_step_inv,
                    cx + half_a,
                    cy + half_a,
                    h,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
            _add_res_part(
                f"resonator_{index + 1}_sir_step",
                f"Resonator Post {index + 1} Inverted T-SIR Head (Wx={params.rod_diameter_mm:.2f}, Wy={d_hat:.2f}, L={rl:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - r_hat,
                    z_bot,
                    cx + half_a,
                    cy + r_hat,
                    z_step_inv,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
        elif params.post_style == "hollow_post":
            d_bore = _resolve_hollow_bore_diameter(params) or (params.rod_diameter_mm * 0.62)
            r_bore = 0.5 * d_bore
            eff_bore = _effective_hollow_bore_depth(rl, params.hollow_bore_depth_mm)
            h_base = max(0.2, rl - eff_bore)
            bore_len = max(0.2, rl - h_base)
            z_bore_ceil = h - h_base
            if h - sd <= rl + 0.1:
                screw_r = min(screw_r, max(0.15, r_bore - 0.12))

            if is_square_post:
                _add_res_part(
                    f"resonator_{index + 1}",
                    (
                        f"Resonator Post {index + 1} Inverted Square Solid Top Base "
                        f"(a={params.rod_diameter_mm:.2f}, Hbase={h_base:.2f} mm)"
                    ),
                    BoxPrimitive3D(
                        cx - half_a,
                        cy - half_a,
                        z_bore_ceil,
                        cx + half_a,
                        cy + half_a,
                        h,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
                for suffix, label, q_prim in _square_hollow_cup_quadrant_prisms(
                    cx=cx,
                    cy=cy,
                    half_a=half_a,
                    r_bore=r_bore,
                    z_min=z_bot,
                    z_max=z_bore_ceil,
                ):
                    _add_res_part(
                        f"resonator_{index + 1}_cup_{suffix}",
                        (
                            f"Resonator Post {index + 1} Inverted Square Hollow Cup {label} "
                            f"(Dbore={d_bore:.2f}, depth={bore_len:.2f} mm)"
                        ),
                        q_prim,
                    )
            else:
                _add_res_part(
                    f"resonator_{index + 1}",
                    (
                        f"Resonator Post {index + 1} Inverted Solid Top Base "
                        f"(D={params.rod_diameter_mm:.2f}, Hbase={h_base:.2f} mm)"
                    ),
                    CylinderPrimitive3D(
                        center_start=(cx, cy, z_bore_ceil),
                        axis="z",
                        length=h_base,
                        radius=r_rod,
                        segments=20,
                        dxf_layer="RESONATORS",
                        dxf_emit=False,
                    ),
                )
                _add_res_part(
                    f"resonator_{index + 1}_cup",
                    (
                        f"Resonator Post {index + 1} Inverted Hollow Lower Cup "
                        f"(Dbore={d_bore:.2f}, depth={bore_len:.2f} mm)"
                    ),
                    AnnularCylinderPrimitive3D(
                        center_start=(cx, cy, z_bot),
                        axis="z",
                        length=bore_len,
                        r_inner=r_bore,
                        r_outer=r_rod,
                        segments=20,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
        else:
            if is_square_post:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Square Rod (a={params.rod_diameter_mm:.2f}, L={rl:.2f} mm)",
                    BoxPrimitive3D(
                        cx - half_a,
                        cy - half_a,
                        z_bot,
                        cx + half_a,
                        cy + half_a,
                        h,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
            else:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted (L={rl:.2f} mm)",
                    CylinderPrimitive3D(
                        center_start=(cx, cy, z_bot),
                        axis="z",
                        length=rl,
                        radius=r_rod,
                        segments=20,
                        dxf_layer="RESONATORS",
                    ),
                )

        if getattr(params, "top_diel_enabled", False):
            _add_top_dielectric_ring(z_bot - float(params.top_diel_thickness_mm))

        # Bottom-mounted upward tuning screw (omit entirely in screwless sd <= 0.005 mm mode)
        if sd > 0.005:
            nut_h = min(1.0, max(0.45, 0.35 * t_z_bot)) if screw_r < 0.6 else min(1.2, max(0.6, 0.4 * t_z_bot))
            z_nut_1 = -t_z_bot
            z_nut_0 = -t_z_bot - nut_h
            z_shaft_bot = z_nut_0 - (0.5 if screw_r < 0.6 else 0.8)
            r_hex = screw_r * 1.65

            parts.append(
                _make_part(
                    part_id=f"tuning_screw_{index + 1}",
                    name=f"Tuning Screw {index + 1} (Bottom Inverted, d={sd:.2f} mm)",
                    category="tuning_screw",
                    material=palette.screw_material,
                    color=palette.screw_color,
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(cx, cy, z_nut_1),
                            axis="z",
                            length=max(0.05, sd - z_nut_1),
                            radius=screw_r,
                            segments=16,
                            dxf_layer="RESONATORS",
                            dxf_emit=True,
                        ),
                        PolygonPrismPrimitive3D(
                            points_xy=_hex_polygon_xy(cx, cy, r_hex),
                            z_min=z_nut_0,
                            z_max=z_nut_1,
                            dxf_layer="RESONATORS",
                            dxf_emit=True,
                        ),
                        _ScrewOuterShaftCylinder3D(
                            center_start=(cx, cy, z_shaft_bot),
                            axis="z",
                            length=max(0.05, z_nut_0 - z_shaft_bot),
                            radius=screw_r,
                            segments=16,
                            dxf_layer="RESONATORS",
                            dxf_emit=False,
                        ),
                    ],
                )
            )
        return

    if params.post_style == "top_hat_disk":
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.65)
        r_hat = 0.5 * d_hat
        hat_t = _resolve_top_hat_thickness(params, rl)
        z_step = rl - hat_t
        if is_square_post:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Square Stem (a={params.rod_diameter_mm:.2f}, H={z_step:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    0.0,
                    cx + half_a,
                    cy + half_a,
                    z_step,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
            _add_res_part(
                f"resonator_{index + 1}_top_hat",
                f"Resonator Post {index + 1} Square Top-Hat (W={d_hat:.2f}, t={hat_t:.2f} mm)",
                BoxPrimitive3D(
                    cx - r_hat,
                    cy - r_hat,
                    z_step,
                    cx + r_hat,
                    cy + r_hat,
                    rl,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
        else:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Top-Hat (L={rl:.2f}, Dhat={d_hat:.2f} mm)",
                RevolvedProfilePrimitive3D(
                    origin=(cx, cy, 0.0),
                    axis="z",
                    profile_rw=(
                        (0.0, 0.0),
                        (r_rod, 0.0),
                        (r_rod, z_step),
                        (r_hat, z_step),
                        (r_hat, rl),
                        (0.0, rl),
                    ),
                    segments=20,
                    dxf_layer="RESONATORS",
                    dxf_radii=(r_rod, r_hat),
                ),
            )
    elif params.post_style == "stepped_sir":
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
        r_hat = 0.5 * d_hat
        h_open = _resolve_sir_upper_height(params, rl)
        h_stem = round(max(0.12 if rl < 2.5 else 0.5, rl - h_open), 6)
        if is_square_post:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Square SIR Stem (a={params.rod_diameter_mm:.2f}, H={h_stem:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    0.0,
                    cx + half_a,
                    cy + half_a,
                    h_stem,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
            _add_res_part(
                f"resonator_{index + 1}_sir_step",
                f"Resonator Post {index + 1} Square SIR Upper Block (W={d_hat:.2f}, L={rl:.2f} mm)",
                BoxPrimitive3D(
                    cx - r_hat,
                    cy - r_hat,
                    h_stem,
                    cx + r_hat,
                    cy + r_hat,
                    rl,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
        else:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Stepped SIR (L={rl:.2f}, Dstep={d_hat:.2f} mm)",
                RevolvedProfilePrimitive3D(
                    origin=(cx, cy, 0.0),
                    axis="z",
                    profile_rw=(
                        (0.0, 0.0),
                        (r_rod, 0.0),
                        (r_rod, h_stem),
                        (r_hat, h_stem),
                        (r_hat, rl),
                        (0.0, rl),
                    ),
                    segments=20,
                    dxf_layer="RESONATORS",
                    dxf_radii=(r_rod, r_hat),
                ),
            )
    elif params.post_style == "t_shaped_sir":
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
        r_hat = 0.5 * d_hat
        h_open = _resolve_sir_upper_height(params, rl)
        h_stem = round(max(0.12 if rl < 2.5 else 0.5, rl - h_open), 6)
        _add_res_part(
            f"resonator_{index + 1}",
            f"Resonator Post {index + 1} T-SIR Stem (a={params.rod_diameter_mm:.2f}, H={h_stem:.2f} mm)",
            BoxPrimitive3D(
                cx - half_a,
                cy - half_a,
                0.0,
                cx + half_a,
                cy + half_a,
                h_stem,
                dxf_layer="RESONATORS",
                dxf_emit=True,
            ),
        )
        _add_res_part(
            f"resonator_{index + 1}_sir_step",
            f"Resonator Post {index + 1} T-SIR Head (Wx={params.rod_diameter_mm:.2f}, Wy={d_hat:.2f}, L={rl:.2f} mm)",
            BoxPrimitive3D(
                cx - half_a,
                cy - r_hat,
                h_stem,
                cx + half_a,
                cy + r_hat,
                rl,
                dxf_layer="RESONATORS",
                dxf_emit=True,
            ),
        )
    elif params.post_style == "hollow_post":
        d_bore = _resolve_hollow_bore_diameter(params) or (params.rod_diameter_mm * 0.62)
        r_bore = 0.5 * d_bore
        eff_bore = _effective_hollow_bore_depth(rl, params.hollow_bore_depth_mm)
        z_base_top = max(0.2, rl - eff_bore)
        bore_len = max(0.2, rl - z_base_top)
        if h - sd <= rl + 0.1:
            screw_r = min(screw_r, max(0.15, r_bore - 0.12))

        if is_square_post:
            _add_res_part(
                f"resonator_{index + 1}",
                (
                    f"Resonator Post {index + 1} Square Solid Base "
                    f"(a={params.rod_diameter_mm:.2f}, Hbase={z_base_top:.2f} mm)"
                ),
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    0.0,
                    cx + half_a,
                    cy + half_a,
                    z_base_top,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
            for suffix, label, q_prim in _square_hollow_cup_quadrant_prisms(
                cx=cx,
                cy=cy,
                half_a=half_a,
                r_bore=r_bore,
                z_min=z_base_top,
                z_max=rl,
            ):
                _add_res_part(
                    f"resonator_{index + 1}_cup_{suffix}",
                    (
                        f"Resonator Post {index + 1} Square Hollow Cup {label} "
                        f"(Dbore={d_bore:.2f}, depth={bore_len:.2f} mm)"
                    ),
                    q_prim,
                )
        else:
            _add_res_part(
                f"resonator_{index + 1}",
                (
                    f"Resonator Post {index + 1} Solid Base "
                    f"(D={params.rod_diameter_mm:.2f}, Hbase={z_base_top:.2f} mm)"
                ),
                CylinderPrimitive3D(
                    center_start=(cx, cy, 0.0),
                    axis="z",
                    length=z_base_top,
                    radius=r_rod,
                    segments=20,
                    dxf_layer="RESONATORS",
                    dxf_emit=False,
                ),
            )
            _add_res_part(
                f"resonator_{index + 1}_cup",
                (
                    f"Resonator Post {index + 1} Hollow Upper Cup "
                    f"(Dbore={d_bore:.2f}, depth={bore_len:.2f} mm)"
                ),
                AnnularCylinderPrimitive3D(
                    center_start=(cx, cy, z_base_top),
                    axis="z",
                    length=bore_len,
                    r_inner=r_bore,
                    r_outer=r_rod,
                    segments=20,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
    else:
        if is_square_post:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Square Rod (a={params.rod_diameter_mm:.2f}, L={rl:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    0.0,
                    cx + half_a,
                    cy + half_a,
                    rl,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
        else:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} (L={rl:.2f} mm)",
                CylinderPrimitive3D(
                    center_start=(cx, cy, 0.0),
                    axis="z",
                    length=rl,
                    radius=r_rod,
                    segments=20,
                    dxf_layer="RESONATORS",
                ),
            )

    if getattr(params, "top_diel_enabled", False):
        _add_top_dielectric_ring(rl)

    if sd > 0.005:
        nut_h = min(1.0, max(0.45, 0.35 * t_z_top)) if screw_r < 0.6 else min(1.2, max(0.6, 0.4 * t_z_top))
        z_nut_0 = h + t_z_top
        z_nut_1 = z_nut_0 + nut_h
        z_shaft_top = z_nut_1 + (0.5 if screw_r < 0.6 else 0.8)
        r_hex = screw_r * 1.65
        screw_z_bot = h - sd
        parts.append(
            _make_part(
                part_id=f"tuning_screw_{index + 1}",
                name=f"Tuning Screw {index + 1} (d={sd:.2f} mm)",
                category="tuning_screw",
                material=palette.screw_material,
                color=palette.screw_color,
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(cx, cy, screw_z_bot),
                        axis="z",
                        length=max(0.05, z_nut_0 - screw_z_bot),
                        radius=screw_r,
                        segments=16,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                    PolygonPrismPrimitive3D(
                        points_xy=_hex_polygon_xy(cx, cy, r_hex),
                        z_min=z_nut_0,
                        z_max=z_nut_1,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                    _ScrewOuterShaftCylinder3D(
                        center_start=(cx, cy, z_nut_1),
                        axis="z",
                        length=max(0.05, z_shaft_top - z_nut_1),
                        radius=screw_r,
                        segments=16,
                        dxf_layer="RESONATORS",
                        dxf_emit=False,
                    ),
                ],
            )
        )



def _append_coaxial_port_assembly(
    *,
    parts: list[PartMesh3D],
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    port_index: int,
    part_prefix: str,
    mount_kind: Literal["wall", "floor"],
    outward_dir: Literal["-x", "+x", "-y", "+y"],
    cx_cav: float,
    cy_cav: float,
    rod_len: float,
    tap_z: float,
    port_z: float,
    post_inverted: bool = False,
    raw_tap_h: float | None = None,
    wall_dist_mm: float | None = None,
    port_wall_thickness_override_mm: float | None = None,
) -> None:
    """Append full-fidelity 50-ohm glass-bead/PTFE feedthrough + sleeve + internal feed."""
    w = params.cavity_width_mm
    h = params.cavity_height_mm
    walls = resolve_housing_wall_thicknesses(params)
    t_w = (
        float(port_wall_thickness_override_mm)
        if port_wall_thickness_override_mm is not None
        else walls["t_port"]
    )
    t_z_bot = walls["t_z_bot"]
    t_z_top = walls["t_z_top"]
    R = float(wall_dist_mm) if wall_dist_mm is not None else 0.5 * w
    r_rod = 0.5 * params.rod_diameter_mm
    horiz_axis: AxisName = "x" if outward_dir in ("-x", "+x") else "y"
    r_max_post = _post_max_radius(params, axis=horiz_axis)

    ft = resolve_feedthrough_dims(params)
    pin_r = float(ft["r_pin"])
    r_diel = float(ft["r_diel"])
    r_sleeve = float(ft["r_sleeve"])
    pin_in_mm = float(ft["pin_in_mm"])
    diel_kind = str(ft["dielectric_kind"])
    has_metal_sleeve = r_sleeve > r_diel + 0.05
    r_hole = max(r_diel, r_sleeve)

    if mount_kind == "wall":
        port_z = _clamp_wall_port_z(port_z, h, r_hole)

    bead_only = params.feedthrough_preset in ("conn_185_ptfe_030", "bead_020_mmwave")
    diel_hole_r = min(r_diel - 0.04, pin_r)
    sma_len = 0.0 if bead_only else 6.0
    barrel_r = max(r_hole + 0.35, min(3.15, 0.18 * w))
    flange_half = min(max(r_hole + 0.9, 4.5), max(r_hole + 0.65, 0.24 * w))
    flange_t = min(1.4, 0.44 * t_w)
    hex_len = min(1.6, 0.27 * sma_len)
    hex_r = min(max(barrel_r * 1.18, 4.1), max(barrel_r * 1.18, 0.22 * w))
    barrel_len = max(1.2, sma_len - flange_t - hex_len)
    diel_len = t_w if (bead_only or diel_kind != "ptfe") else (t_w + 0.65 * sma_len)

    dir_sign = -1.0 if outward_dir in ("-x", "-y") else 1.0

    def _radial_span_to_world(u_a: float, u_b: float) -> tuple[float, float]:
        c0 = (cx_cav if horiz_axis == "x" else cy_cav) + dir_sign * u_a
        c1 = (cx_cav if horiz_axis == "x" else cy_cav) + dir_sign * u_b
        return (min(c0, c1), max(c0, c1))

    def _box_horiz(
        u_a: float,
        u_b: float,
        half_lat: float,
        z_a: float,
        z_b: float,
        *,
        dxf_layer: str = "RESONATORS",
        dxf_emit: bool = True,
    ) -> BoxPrimitive3D:
        s0, s1 = _radial_span_to_world(u_a, u_b)
        if horiz_axis == "x":
            return BoxPrimitive3D(
                s0,
                cy_cav - half_lat,
                z_a,
                s1,
                cy_cav + half_lat,
                z_b,
                dxf_layer=dxf_layer,
                dxf_emit=dxf_emit,
            )
        return BoxPrimitive3D(
            cx_cav - half_lat,
            s0,
            z_a,
            cx_cav + half_lat,
            s1,
            z_b,
            dxf_layer=dxf_layer,
            dxf_emit=dxf_emit,
        )

    def _cyl_horiz(
        u_a: float,
        u_b: float,
        z_c: float,
        rad: float,
        *,
        segs: int = 16,
        dxf_emit: bool = True,
    ) -> CylinderPrimitive3D:
        s0, s1 = _radial_span_to_world(u_a, u_b)
        if horiz_axis == "x":
            return CylinderPrimitive3D(
                center_start=(s0, cy_cav, z_c),
                axis="x",
                length=max(0.05, s1 - s0),
                radius=rad,
                segments=segs,
                dxf_layer="PORTS",
                dxf_emit=dxf_emit,
            )
        return CylinderPrimitive3D(
            center_start=(cx_cav, s0, z_c),
            axis="y",
            length=max(0.05, s1 - s0),
            radius=rad,
            segments=segs,
            dxf_layer="PORTS",
            dxf_emit=dxf_emit,
        )

    def _ann_horiz(
        u_a: float,
        u_b: float,
        z_c: float,
        r_in: float,
        r_out: float,
        *,
        dxf_emit: bool = False,
    ) -> AnnularCylinderPrimitive3D:
        s0, s1 = _radial_span_to_world(u_a, u_b)
        start = (s0, cy_cav, z_c) if horiz_axis == "x" else (cx_cav, s0, z_c)
        return AnnularCylinderPrimitive3D(
            center_start=start,
            axis=horiz_axis,
            length=max(0.05, s1 - s0),
            r_inner=r_in,
            r_outer=r_out,
            segments=16,
            dxf_layer="PORTS",
            dxf_emit=dxf_emit,
        )

    def _point_at_u(u_val: float) -> tuple[float, float]:
        if horiz_axis == "x":
            return (cx_cav + dir_sign * u_val, cy_cav)
        return (cx_cav, cy_cav + dir_sign * u_val)

    def _strap_prism_uz(
        pts_uz: Sequence[tuple[float, float]], half_lat: float
    ) -> OrientedPrismPrimitive3D:
        """Build a monolithic copper strap in radial-vertical (u, z) extruded across lateral half_lat."""
        if horiz_axis == "x":
            pts_zx = [(z_v, cx_cav + dir_sign * u_v) for u_v, z_v in pts_uz]
            return OrientedPrismPrimitive3D(
                origin=(0.0, 0.0, 0.0),
                axis="y",
                points_uv=tuple(pts_zx),
                w_min=cy_cav - half_lat,
                w_max=cy_cav + half_lat,
                dxf_layer="PORTS",
                dxf_emit=True,
            )
        pts_yz = [(cy_cav + dir_sign * u_v, z_v) for u_v, z_v in pts_uz]
        return OrientedPrismPrimitive3D(
            origin=(0.0, 0.0, 0.0),
            axis="x",
            points_uv=tuple(pts_yz),
            w_min=cx_cav - half_lat,
            w_max=cx_cav + half_lat,
            dxf_layer="PORTS",
            dxf_emit=True,
        )

    # 1. External SMA Bulkhead Hardware + Sintered Glass Bead / PTFE + Kovar Welding Sleeve
    u_floor = _floor_port_offset(
        params=params, rod_len=rod_len, teflon_r=r_hole, post_inverted=post_inverted
    )
    sleeve_prim: SolidPrimitive3D | None = None
    if mount_kind == "wall":
        f0, f1 = _radial_span_to_world(R + t_w, R + t_w + flange_t)
        hx0, hx1 = _radial_span_to_world(R + t_w + flange_t, R + t_w + flange_t + hex_len)
        flange_z0 = max(-t_z_bot, port_z - flange_half)
        flange_z1 = min(h + t_z_top, port_z + flange_half)
        if horiz_axis == "x":
            flange_box = BoxPrimitive3D(
                f0,
                cy_cav - flange_half,
                flange_z0,
                f1,
                cy_cav + flange_half,
                flange_z1,
                dxf_layer="PORTS",
            )
            hex_prim: SolidPrimitive3D = OrientedPrismPrimitive3D(
                origin=(0.0, cy_cav, port_z),
                axis="x",
                points_uv=_hex_polygon_xy(0.0, 0.0, hex_r),
                w_min=hx0,
                w_max=hx1,
                dxf_layer="PORTS",
                dxf_emit=False,
            )
        else:
            flange_box = BoxPrimitive3D(
                cx_cav - flange_half,
                f0,
                flange_z0,
                cx_cav + flange_half,
                f1,
                flange_z1,
                dxf_layer="PORTS",
            )
            hex_prim = OrientedPrismPrimitive3D(
                origin=(cx_cav, 0.0, port_z),
                axis="y",
                points_uv=_hex_polygon_xy(0.0, 0.0, hex_r),
                w_min=hx0,
                w_max=hx1,
                dxf_layer="PORTS",
                dxf_emit=False,
            )
        barrel_prim = _cyl_horiz(
            R + t_w + flange_t + hex_len,
            R + t_w + sma_len,
            port_z,
            barrel_r,
            segs=16,
            dxf_emit=True,
        )
        diel_prim: SolidPrimitive3D = _ann_horiz(
            R, R + diel_len, port_z, diel_hole_r, r_diel, dxf_emit=False
        )
        if has_metal_sleeve:
            sleeve_prim = _ann_horiz(R, R + t_w, port_z, r_diel, r_sleeve, dxf_emit=True)
        mount_desc = f"({outward_dir.upper()} wall, z={port_z:.2f} mm)"
    else:
        fx, fy = _point_at_u(u_floor)
        flange_box = BoxPrimitive3D(
            fx - flange_half,
            fy - flange_half,
            -t_w - flange_t,
            fx + flange_half,
            fy + flange_half,
            -t_w,
            dxf_layer="PORTS",
        )
        hex_prim = PolygonPrismPrimitive3D(
            points_xy=_hex_polygon_xy(fx, fy, hex_r),
            z_min=-t_w - flange_t - hex_len,
            z_max=-t_w - flange_t,
            dxf_layer="PORTS",
            dxf_emit=False,
        )
        barrel_prim = CylinderPrimitive3D(
            center_start=(fx, fy, -t_w - sma_len),
            axis="z",
            length=barrel_len,
            radius=barrel_r,
            segments=16,
            dxf_layer="PORTS",
            dxf_emit=True,
        )
        diel_prim = AnnularCylinderPrimitive3D(
            center_start=(fx, fy, -diel_len),
            axis="z",
            length=diel_len,
            r_inner=diel_hole_r,
            r_outer=r_diel,
            segments=16,
            dxf_layer="PORTS",
            dxf_emit=True,
        )
        if has_metal_sleeve:
            sleeve_prim = AnnularCylinderPrimitive3D(
                center_start=(fx, fy, -t_w),
                axis="z",
                length=t_w,
                r_inner=r_diel,
                r_outer=r_sleeve,
                segments=16,
                dxf_layer="PORTS",
                dxf_emit=True,
            )
        mount_desc = f"(bottom floor, r={u_floor:.2f} mm)"

    if not bead_only:
        parts.append(
            _make_part(
                part_id=f"{part_prefix}_flange",
                name=f"Port {port_index} SMA Bulkhead Flange {mount_desc}",
                category="port",
                material="brass_gold",
                color="#d4a017",
                primitives=[flange_box],
            )
        )
        parts.append(
            _make_part(
                part_id=f"{part_prefix}_hex_nut",
                name=f"Port {port_index} SMA Hex Locknut",
                category="port",
                material="brass_gold",
                color="#ca8a04",
                primitives=[hex_prim],
            )
        )
        parts.append(
            _make_part(
                part_id=f"{part_prefix}_barrel",
                name=f"Port {port_index} SMA Coaxial Barrel",
                category="port",
                material="brass_gold",
                color="#fbbf24",
                primitives=[barrel_prim],
            )
        )
    if sleeve_prim is not None:
        parts.append(
            _make_part(
                part_id=f"{part_prefix}_sleeve",
                name=(
                    f"Port {port_index} Hermetic Kovar/Gold Feedthrough Sleeve "
                    f"(OD={2.0 * r_sleeve:.2f} mm) {mount_desc}"
                ),
                category="port",
                material="kovar_gold",
                color="#e2e8f0",
                primitives=[sleeve_prim],
            )
        )

    is_glass = diel_kind != "ptfe"
    parts.append(
        _make_part(
            part_id=f"{part_prefix}_diel",
            name=(
                f"Port {port_index} {'Sintered Glass Bead' if is_glass else 'PTFE'} Dielectric "
                f"(OD={2.0 * r_diel:.2f} mm, Z0={float(ft['z0_ohm']):.1f} ohm) {mount_desc}"
            ),
            category="port",
            material="glass_bead" if is_glass else "ptfe_teflon",
            color="#bae6fd" if is_glass else "#f8fafc",
            opacity=0.78 if is_glass else 1.0,
            primitives=[diel_prim],
        )
    )

    # 2. Internal Feed Conductor Structure (direct_tap | capacitive_probe | inductive_loop)
    if params.tap_style == "direct_tap":
        if params.tap_connection_style == "integral_arm":
            arm_min = 0.15 if (w < 5.0 or h < 5.0) else 0.4
            z_clr_arm = 0.10 if h < 5.0 else 0.25
            w_arm = _clamp(params.tap_arm_width_mm, arm_min, max(arm_min, w - (0.4 if w < 5.0 else 1.2)))
            t_arm = _clamp(
                params.tap_arm_thickness_mm,
                arm_min,
                max(arm_min, min(0.45 * h, rod_len - (0.15 if rod_len < 2.5 else 0.4))),
            )
            half_w_arm = 0.5 * w_arm
            if post_inverted:
                z_lo_arm = max(0.5 * t_arm + z_clr_arm, h - rod_len + 0.5 * t_arm + z_clr_arm)
                z_hi_arm = h - 0.5 * t_arm - z_clr_arm
            else:
                z_lo_arm = 0.5 * t_arm + z_clr_arm
                z_hi_arm = rod_len - 0.5 * t_arm - z_clr_arm
            tap_z_eff = _clamp(tap_z, min(z_lo_arm, z_hi_arm), max(z_lo_arm, z_hi_arm))
            r_target = _post_radius_at_z(
                params,
                rod_len,
                (h - tap_z_eff) if post_inverted else tap_z_eff,
                axis=horiz_axis,
            )

            def _make_tap_arm_root_prim(
                u_outer: float,
                z_a: float,
                z_b: float,
                *,
                u_inner: float | None = None,
                half_lat_override: float | None = None,
            ) -> SolidPrimitive3D:
                """Build a solid arm root that shares an exact finite face with square OR circular posts."""
                r_in = r_target if u_inner is None else u_inner
                lat_h = half_w_arm if half_lat_override is None else half_lat_override
                if (
                    params.post_cross_section != "circular"
                    or params.post_style == "t_shaped_sir"
                    or r_in <= 0.1
                ):
                    return _box_horiz(
                        r_in,
                        u_outer,
                        lat_h,
                        z_a,
                        z_b,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    )
                eff_half_w = min(lat_h, 0.96 * r_in)
                return ArcRootArmPrimitive3D(
                    cx=cx_cav,
                    cy=cy_cav,
                    r_post=r_in,
                    u_outer=u_outer,
                    half_width=eff_half_w,
                    z_min=z_a,
                    z_max=z_b,
                    outward_dir=outward_dir,
                    post_segments=20,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                )

            if mount_kind == "wall":
                _g_wall, u_arm_end = _resolve_wall_tap_bracket_clearance(
                    params,
                    rod_len,
                    tap_z,
                    post_inverted,
                    wall_dist_mm=R,
                    outward_axis=horiz_axis,
                )
                u_root_0 = r_target

                # V5.1 Z-Shaped Suspended Rigid Tap Bracket + Crevice-Free Monolithic Tap Shoulder:
                # Eliminates <0.40 mm dead-end vertical/under-head crevices on overhanging SIR/top-hat posts,
                # while keeping macro non-overhanging cavities as clean RF-isolated 3-piece Z-brackets.
                is_mmw_tap = w < 5.0 or h < 5.0
                z_clr_sh = 0.10 if is_mmw_tap else 0.25
                avail_span = max(0.2, u_arm_end - u_root_0)
                has_head_overhang = (
                    params.post_style in ("top_hat_disk", "stepped_sir")
                    or (params.post_style == "t_shaped_sir" and horiz_axis == "y")
                ) and (r_max_post > r_rod + 1e-4)

                # Clamp effective vertical Z-arm thickness on compact macro cavities so legacy S-band
                # t_arm (e.g. 1.8 mm) never vertically merges the root arm and landing shelf into a solid block.
                t_arm_z = t_arm
                z_shelf_top_est = _clamp(port_z - pin_r, z_clr_sh + 0.15, max(z_clr_sh + 0.15, h - z_clr_sh))
                if not is_mmw_tap:
                    t_cap_floor = 2.0 * max(0.0, tap_z_eff - z_clr_sh)
                    t_cap_span = 0.48 * avail_span
                    t_cap = min(t_cap_floor, t_cap_span)
                    if abs(z_shelf_top_est - tap_z_eff) > 0.18:
                        if z_shelf_top_est >= tap_z_eff:
                            t_cap_z = (z_shelf_top_est - tap_z_eff - 0.40) / 1.5
                        else:
                            t_cap_z = 2.0 * (tap_z_eff - z_shelf_top_est - 2.0 * pin_r - 0.40)
                        t_cap = min(t_cap, t_cap_z)
                    t_arm_z = min(t_arm, max(0.42, t_cap))

                z_root_0 = _clamp(tap_z_eff - 0.5 * t_arm_z, z_clr_sh, max(z_clr_sh, h - t_arm_z - z_clr_sh))
                z_root_1 = z_root_0 + t_arm_z
                z_shelf_1 = _clamp(port_z - pin_r, t_arm_z + z_clr_sh, max(t_arm_z + z_clr_sh, h - z_clr_sh))
                z_shelf_0 = z_shelf_1 - t_arm_z
                coplanar_pin = abs(z_shelf_1 - z_root_1) <= 0.08

                use_crevice_free_shoulder = False
                h_stem_ov = rod_len
                riser_t_cand = min(
                    t_arm_z,
                    max(0.18 if is_mmw_tap else 0.38, 0.34 * avail_span),
                )
                bend_clr = 0.12 if is_mmw_tap else 0.25
                pad_min = (
                    0.12
                    if is_mmw_tap
                    else (
                        min(0.35, max(0.20, avail_span - riser_t_cand - 0.42))
                        if z_shelf_top_est < tap_z_eff
                        else 0.20
                    )
                )
                u_bend_centered = 0.5 * (u_root_0 + u_arm_end) - 0.5 * riser_t_cand
                u_bend_max = max(u_root_0 + bend_clr, u_arm_end - riser_t_cand - pad_min)
                if not is_mmw_tap and not has_head_overhang:
                    # Bias Z-riser outward toward the port wall when compact cavities have tight span,
                    # preserving a >=0.44 mm EDM-clean air gap to the resonator post (prevents post shorting!).
                    u_bend_0_cand = _clamp(
                        max(u_bend_centered, u_root_0 + 0.44),
                        u_root_0 + bend_clr,
                        u_bend_max,
                    )
                else:
                    u_bend_0_cand = _clamp(
                        u_bend_centered,
                        u_root_0 + bend_clr,
                        max(u_root_0 + bend_clr, u_arm_end - riser_t_cand - bend_clr),
                    )
                if not coplanar_pin:
                    if post_inverted:
                        can_seat_pin = (port_z + pin_r) >= (h - rod_len) - 1e-4 and (
                            port_z + pin_r + t_arm
                        ) <= h - z_clr_sh
                    else:
                        can_seat_pin = (port_z - pin_r) <= rod_len + 1e-4
                    crevice_stem = u_bend_0_cand - u_root_0
                    if has_head_overhang:
                        h_head_ov = (
                            _resolve_top_hat_thickness(params, rod_len)
                            if params.post_style == "top_hat_disk"
                            else _resolve_sir_upper_height(params, rod_len)
                        )
                        h_stem_ov = round(max(0.12 if rod_len < 2.5 else 0.5, rod_len - h_head_ov), 6)
                        z_riser_0_cand = min(z_root_0, z_shelf_0)
                        z_riser_1_cand = max(z_root_1, z_shelf_1)
                        if post_inverted:
                            z_step_inv_ov = h - h_stem_ov
                            enters_head = z_riser_0_cand < z_step_inv_ov + 0.05
                            pocket_z = z_root_0 - z_step_inv_ov
                        else:
                            enters_head = z_riser_1_cand > h_stem_ov - 0.05
                            pocket_z = h_stem_ov - z_root_1
                        crevice_head = u_bend_0_cand - r_max_post
                        if can_seat_pin and (
                            (params.post_style == "t_shaped_sir" and is_mmw_tap)
                            or (u_arm_end - r_max_post) < 1.0
                            or crevice_head < 0.40
                            or (enters_head and pocket_z < 0.40)
                        ):
                            use_crevice_free_shoulder = True
                    else:
                        # Non-overhanging face (e.g. end_wall t_shaped_sir, straight_rod, hollow_post):
                        # eliminate <0.40 mm vertical Z-riser crevices on mmWave/ultra-tight spans,
                        # while letting macro cavities with >=0.90 mm span and >=0.40 mm post clearance build
                        # a thin RF-isolated 3-piece Z-bracket so tap_z remains electrically well-defined!
                        if can_seat_pin and (
                            (params.post_style == "t_shaped_sir" and is_mmw_tap)
                            or avail_span < (1.0 if is_mmw_tap else 0.90)
                            or crevice_stem < 0.40
                        ):
                            use_crevice_free_shoulder = True

                if use_crevice_free_shoulder:
                    half_w_sh = (
                        min(half_w_arm, r_rod)
                        if params.post_style == "t_shaped_sir"
                        else half_w_arm
                    )
                    min_sh_ext = 0.12 if is_mmw_tap else 0.35
                    g_min_sh = 0.15 if is_mmw_tap else 0.50
                    u_sh_end = max(
                        r_max_post + min_sh_ext,
                        min(R - g_min_sh, u_arm_end),
                    )
                    if post_inverted:
                        z_sh_bot = _clamp(port_z + pin_r, h - rod_len, max(h - rod_len, h - t_arm_z - z_clr_sh))
                        z_root_1_inv = _clamp(tap_z_eff + 0.5 * t_arm_z, z_clr_sh + t_arm_z, h - z_clr_sh)
                        z_sh_top = max(z_root_1_inv, min(h - z_clr_sh, z_sh_bot + t_arm_z))
                        z_ceil_base = h - (z_sh_bot + t_arm_z)
                        z_edm_margin = 0.50
                        if (h - z_sh_top) < 0.40 - 1e-6 and z_ceil_base >= 0.40 - 1e-6:
                            z_sh_top = max(z_sh_bot + t_arm_z, h - min(z_ceil_base, z_edm_margin))
                        if has_head_overhang:
                            z_step_inv_ov = h - h_stem_ov
                            if z_sh_top > z_step_inv_ov + 1e-4:
                                parts.append(
                                    _make_part(
                                        part_id=f"{part_prefix}_tap_arm_root",
                                        name=(
                                            f"Port {port_index} Crevice-Free Inverted Tap Root Fill "
                                            f"(w={2.0 * half_w_sh:.2f}, z={z_step_inv_ov:.2f}..{z_sh_top:.2f} mm)"
                                        ),
                                        category="resonator",
                                        material=palette.resonator_material,
                                        color=palette.resonator_color,
                                        primitives=[
                                            _make_tap_arm_root_prim(
                                                r_max_post,
                                                z_step_inv_ov,
                                                z_sh_top,
                                                u_inner=r_rod,
                                                half_lat_override=half_w_sh,
                                            )
                                        ],
                                    )
                                )
                                pad_id_sh = f"{part_prefix}_tap_arm_pad"
                            else:
                                pad_id_sh = f"{part_prefix}_tap_arm_root"
                            parts.append(
                                _make_part(
                                    part_id=pad_id_sh,
                                    name=(
                                        f"Port {port_index} Crevice-Free Monolithic Tap Shoulder "
                                        f"(g_wall={R - u_sh_end:.2f}, z={z_sh_bot:.2f}..{z_sh_top:.2f} mm)"
                                    ),
                                    category="resonator",
                                    material=palette.resonator_material,
                                    color=palette.resonator_color,
                                    primitives=[
                                        _box_horiz(
                                            r_max_post,
                                            u_sh_end,
                                            half_w_sh,
                                            z_sh_bot,
                                            z_sh_top,
                                            dxf_layer="RESONATORS",
                                            dxf_emit=True,
                                        )
                                    ],
                                )
                            )
                        else:
                            parts.append(
                                _make_part(
                                    part_id=f"{part_prefix}_tap_arm_root",
                                    name=(
                                        f"Port {port_index} Crevice-Free Monolithic Tap Shoulder "
                                        f"(g_wall={R - u_sh_end:.2f}, z={z_sh_bot:.2f}..{z_sh_top:.2f} mm)"
                                    ),
                                    category="resonator",
                                    material=palette.resonator_material,
                                    color=palette.resonator_color,
                                    primitives=[
                                        _make_tap_arm_root_prim(
                                            u_sh_end,
                                            z_sh_bot,
                                            z_sh_top,
                                            u_inner=r_rod,
                                            half_lat_override=half_w_sh,
                                        )
                                    ],
                                )
                            )
                        pin_clears_face = (port_z + pin_r) <= (z_sh_bot + 1e-6)
                    else:
                        z_sh_bot = min(z_root_0, z_shelf_0)
                        z_edm_margin = 0.50
                        if z_sh_bot < 0.40 - 1e-6 and z_shelf_0 >= 0.40 - 1e-6:
                            # Prevent < 0.40 mm unmachinable floor crevice underneath the tap shoulder
                            z_sh_bot = min(z_shelf_0, z_edm_margin)
                        z_sh_top = max(
                            z_sh_bot + (0.12 if is_mmw_tap else 0.25),
                            z_shelf_1 if has_head_overhang else max(z_root_1, z_shelf_1),
                        )
                        z_ceil_base_up = h - z_shelf_1
                        if (h - z_sh_top) < 0.40 - 1e-6 and z_ceil_base_up >= 0.40 - 1e-6:
                            z_sh_top = max(z_shelf_1, h - min(z_ceil_base_up, z_edm_margin))
                        if has_head_overhang:
                            if z_sh_bot < h_stem_ov - 1e-4:
                                parts.append(
                                    _make_part(
                                        part_id=f"{part_prefix}_tap_arm_root",
                                        name=(
                                            f"Port {port_index} Crevice-Free Under-Head Tap Root Fill "
                                            f"(w={2.0 * half_w_sh:.2f}, z={z_sh_bot:.2f}..{h_stem_ov:.2f} mm)"
                                        ),
                                        category="resonator",
                                        material=palette.resonator_material,
                                        color=palette.resonator_color,
                                        primitives=[
                                            _make_tap_arm_root_prim(
                                                r_max_post,
                                                z_sh_bot,
                                                h_stem_ov,
                                                u_inner=r_rod,
                                                half_lat_override=half_w_sh,
                                            )
                                        ],
                                    )
                                )
                                pad_id_sh = f"{part_prefix}_tap_arm_pad"
                            else:
                                pad_id_sh = f"{part_prefix}_tap_arm_root"
                            parts.append(
                                _make_part(
                                    part_id=pad_id_sh,
                                    name=(
                                        f"Port {port_index} Crevice-Free Monolithic Tap Shoulder "
                                        f"(g_wall={R - u_sh_end:.2f}, z={z_sh_bot:.2f}..{z_sh_top:.2f} mm)"
                                    ),
                                    category="resonator",
                                    material=palette.resonator_material,
                                    color=palette.resonator_color,
                                    primitives=[
                                        _box_horiz(
                                            r_max_post,
                                            u_sh_end,
                                            half_w_sh,
                                            z_sh_bot,
                                            z_sh_top,
                                            dxf_layer="RESONATORS",
                                            dxf_emit=True,
                                        )
                                    ],
                                )
                            )
                        else:
                            parts.append(
                                _make_part(
                                    part_id=f"{part_prefix}_tap_arm_root",
                                    name=(
                                        f"Port {port_index} Crevice-Free Monolithic Tap Shoulder "
                                        f"(g_wall={R - u_sh_end:.2f}, z={z_sh_bot:.2f}..{z_sh_top:.2f} mm)"
                                    ),
                                    category="resonator",
                                    material=palette.resonator_material,
                                    color=palette.resonator_color,
                                    primitives=[
                                        _make_tap_arm_root_prim(
                                            u_sh_end,
                                            z_sh_bot,
                                            z_sh_top,
                                            u_inner=r_rod,
                                            half_lat_override=half_w_sh,
                                        )
                                    ],
                                )
                            )
                        pin_clears_face = (port_z - pin_r) >= (z_sh_top - 1e-6)
                    if pin_clears_face:
                        u_pin_in = _clamp(
                            R - pin_in_mm,
                            r_max_post + 0.04,
                            max(r_max_post + 0.04, u_sh_end - 0.02),
                        )
                    else:
                        u_pin_in = u_sh_end
                elif coplanar_pin or avail_span < (1.0 if is_mmw_tap else 0.90):
                    # Coplanar straight suspended horizontal bracket from resonator post to R - g_wall
                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_arm_root",
                            name=(
                                f"Port {port_index} Suspended Horizontal Tap Bracket "
                                f"(w={w_arm:.2f}, g_wall={R - u_arm_end:.2f}, z={z_shelf_0:.2f}..{z_shelf_1:.2f} mm)"
                            ),
                            category="resonator",
                            material=palette.resonator_material,
                            color=palette.resonator_color,
                            primitives=[_make_tap_arm_root_prim(u_arm_end, z_shelf_0, z_shelf_1)],
                        )
                    )
                    if (port_z - pin_r) >= (z_shelf_1 - 1e-6):
                        u_pin_in = _clamp(R - pin_in_mm, u_root_0 + 0.2, u_arm_end)
                    else:
                        u_pin_in = u_arm_end
                else:
                    # 3-piece non-overlapping Z-bracket: root arm -> vertical rigid riser -> landing shelf
                    # Reuse the exact outer-biased riser_t_cand & u_bend_0_cand validated above!
                    riser_t = riser_t_cand
                    u_bend_0 = u_bend_0_cand
                    u_bend_1 = u_bend_0 + riser_t
                    z_riser_0 = min(z_root_0, z_shelf_0)
                    z_riser_1 = max(z_root_1, z_shelf_1)

                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_arm_root",
                            name=(
                                f"Port {port_index} Z-Tap Bracket Root Arm "
                                f"(w={w_arm:.2f}, z={z_root_0:.2f}..{z_root_1:.2f} mm)"
                            ),
                            category="resonator",
                            material=palette.resonator_material,
                            color=palette.resonator_color,
                            primitives=[_make_tap_arm_root_prim(u_bend_0, z_root_0, z_root_1)],
                        )
                    )
                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_arm_riser",
                            name=(
                                f"Port {port_index} Z-Tap Bracket Vertical Riser "
                                f"(z={z_riser_0:.2f}..{z_riser_1:.2f} mm)"
                            ),
                            category="resonator",
                            material=palette.resonator_material,
                            color=palette.resonator_color,
                            primitives=[
                                _box_horiz(
                                    u_bend_0,
                                    u_bend_1,
                                    half_w_arm,
                                    z_riser_0,
                                    z_riser_1,
                                    dxf_layer="RESONATORS",
                                    dxf_emit=True,
                                )
                            ],
                        )
                    )
                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_arm_pad",
                            name=(
                                f"Port {port_index} Z-Tap Bracket Landing Shelf "
                                f"(g_wall={R - u_arm_end:.2f}, z={z_shelf_0:.2f}..{z_shelf_1:.2f} mm)"
                            ),
                            category="resonator",
                            material=palette.resonator_material,
                            color=palette.resonator_color,
                            primitives=[
                                _box_horiz(
                                    u_bend_1,
                                    u_arm_end,
                                    half_w_arm,
                                    z_shelf_0,
                                    z_shelf_1,
                                    dxf_layer="RESONATORS",
                                    dxf_emit=True,
                                )
                            ],
                        )
                    )
                    if (port_z - pin_r) >= (z_shelf_1 - 1e-6):
                        # When port_z < tap_z (or inverted interdigital post), vertical riser rises across
                        # the pin elevation -> stop center pin cleanly outside u_bend_1 (zero solid overlap!).
                        pin_inner_stop = (
                            (u_bend_1 + 0.02) if (z_riser_1 > port_z - pin_r + 1e-6) else (u_bend_0 + 0.05)
                        )
                        u_pin_in = _clamp(R - pin_in_mm, min(u_arm_end, pin_inner_stop), u_arm_end)
                    else:
                        u_pin_in = u_arm_end

                pin_prims: list[SolidPrimitive3D] = [
                    _cyl_horiz(u_pin_in, R + t_w + sma_len, port_z, pin_r, segs=16)
                ]
                pin_name = (
                    f"Port {port_index} Straight Glass-Bead Center Pin "
                    f"(d={2.0 * pin_r:.2f} mm, z={port_z:.2f} mm)"
                )
            else:
                # Bottom-floor feedthrough: suspended horizontal tap bracket at tap_z (zero floor shorting)
                u_root_0 = r_target
                u_ped_end = max(
                    u_root_0 + 0.35,
                    min(u_floor - r_diel - 0.35, 0.5 * (u_root_0 + u_floor)),
                )
                z_ped_0 = _clamp(tap_z_eff - 0.5 * t_arm, 0.25, max(0.25, h - t_arm - 0.25))
                z_ped_1 = z_ped_0 + t_arm
                parts.append(
                    _make_part(
                        part_id=f"{part_prefix}_tap_arm_root",
                        name=(
                            f"Port {port_index} Floor Suspended Tap Bracket "
                            f"(w={w_arm:.2f}, z={z_ped_0:.2f}..{z_ped_1:.2f} mm)"
                        ),
                        category="resonator",
                        material=palette.resonator_material,
                        color=palette.resonator_color,
                        primitives=[_make_tap_arm_root_prim(u_ped_end, z_ped_0, z_ped_1)],
                    )
                )
                z_br_0 = _clamp(tap_z_eff - pin_r, 0.1, h - 0.2 - 2.0 * pin_r)
                z_br_1 = z_br_0 + max(0.3, 2.0 * pin_r)
                if u_floor + pin_r > u_ped_end + 0.05:
                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_solder_strap",
                            name=(
                                f"Port {port_index} Floor Horizontal Tap Strap "
                                f"(z={tap_z_eff:.2f} mm)"
                            ),
                            category="port",
                            material="copper_gold",
                            color="#f59e0b",
                            primitives=[
                                _box_horiz(
                                    u_ped_end,
                                    u_floor + pin_r,
                                    min(half_w_arm, max(0.35, 1.5 * pin_r)),
                                    z_br_0,
                                    z_br_1,
                                    dxf_layer="PORTS",
                                    dxf_emit=False,
                                )
                            ],
                        )
                    )
                fx, fy = _point_at_u(u_floor)
                # Flush against bottom face z_br_0 of horizontal solder strap (zero solid overlap)
                z_pin_top = max(0.05, z_br_0)
                pin_prims = [
                    CylinderPrimitive3D(
                        center_start=(fx, fy, -t_w - sma_len),
                        axis="z",
                        length=z_pin_top - (-t_w - sma_len),
                        radius=pin_r,
                        segments=16,
                        dxf_layer="PORTS",
                        dxf_emit=True,
                    )
                ]
                pin_name = (
                    f"Port {port_index} Straight Floor Feedthrough Pin "
                    f"(d={2.0 * pin_r:.2f} mm, tap={tap_z_eff:.2f} mm)"
                )
        else:
            # Legacy bent_pin fallback (also recommended for mmWave 0.30 mm flush bead launch)
            pin_z_min = 0.12 if h < 5.0 else 0.25
            if post_inverted:
                tap_z_eff = _clamp(tap_z, max(pin_z_min, h - rod_len + 0.08), h - pin_z_min)
                r_target = _post_radius_at_z(params, rod_len, h - tap_z_eff, axis=horiz_axis)
            else:
                tap_z_eff = _clamp(tap_z, pin_z_min, max(pin_z_min + 0.05, rod_len - 0.08))
                r_target = _post_radius_at_z(params, rod_len, tap_z_eff, axis=horiz_axis)

            if mount_kind == "wall":
                needs_step = abs(port_z - tap_z_eff) > 0.05 or (
                    r_max_post > r_target + 0.05
                    and (
                        min(port_z, tap_z_eff) < h - 0.55 * rod_len
                        if post_inverted
                        else max(port_z, tap_z_eff) > 0.55 * rod_len
                    )
                )
                if not needs_step:
                    pin_prims = [
                        _cyl_horiz(0.85 * r_target, R + t_w + sma_len, tap_z_eff, pin_r, segs=16)
                    ]
                    pin_name = f"Port {port_index} Direct Tap Pin (z={tap_z_eff:.2f} mm)"
                else:
                    jog_r = pin_r * 1.14
                    u_jog_lo = min(
                        R - 1.3 * pin_r, max(r_max_post + 1.3 * pin_r, 0.5 * (R + r_target))
                    )
                    u_jog = _clamp(
                        u_jog_lo,
                        r_target + 1.2 * pin_r,
                        max(r_target + 1.25 * pin_r, R - 1.25 * pin_r),
                    )
                    z_low = min(port_z, tap_z_eff)
                    z_high = max(port_z, tap_z_eff)
                    z_jog_start = max(0.08, z_low - 1.15 * pin_r)
                    z_jog_len = max(0.25, min(h - 0.08, z_high + 1.15 * pin_r) - z_jog_start)
                    jx, jy = _point_at_u(u_jog)
                    pin_prims = [
                        _cyl_horiz(u_jog - 0.92 * pin_r, R + t_w + sma_len, port_z, pin_r, segs=12),
                        CylinderPrimitive3D(
                            center_start=(jx, jy, z_jog_start),
                            axis="z",
                            length=z_jog_len,
                            radius=jog_r,
                            segments=12,
                            dxf_layer="PORTS",
                            dxf_emit=False,
                        ),
                        _cyl_horiz(
                            0.85 * r_target,
                            u_jog + 0.92 * pin_r,
                            tap_z_eff,
                            pin_r * 0.94,
                            segs=12,
                        ),
                    ]
                    pin_name = (
                        f"Port {port_index} Stepped Direct Tap (tap={tap_z_eff:.2f}, port={port_z:.2f} mm)"
                    )
            else:
                fx, fy = _point_at_u(u_floor)
                z_riser_top = min(h - 0.1, tap_z_eff + 1.15 * pin_r)
                pin_prims = [
                    CylinderPrimitive3D(
                        center_start=(fx, fy, -t_w - sma_len),
                        axis="z",
                        length=z_riser_top - (-t_w - sma_len),
                        radius=pin_r,
                        segments=12,
                        dxf_layer="PORTS",
                        dxf_emit=False,
                    ),
                    _cyl_horiz(
                        0.85 * r_target, u_floor + 0.85 * pin_r, tap_z_eff, pin_r * 0.92, segs=12
                    ),
                ]
                pin_name = f"Port {port_index} Floor Direct Tap (tap={tap_z_eff:.2f} mm)"

        parts.append(
            _make_part(
                part_id=f"{part_prefix}_pin",
                name=pin_name,
                category="port",
                material="copper_gold",
                color="#f97316",
                primitives=pin_prims,
            )
        )

    elif params.tap_style == "capacitive_probe":
        pz_min = 0.15 if h < 5.0 else 1.0
        pz_top = 0.10 if h < 5.0 else 0.25
        if post_inverted:
            th_eff = raw_tap_h if raw_tap_h is not None else (h - tap_z)
            probe_z = _clamp(h - th_eff, max(pz_min, h - rod_len + pz_top), max(pz_min, h - pz_min))
            r_target = _post_radius_at_z(params, rod_len, h - probe_z, axis=horiz_axis)
        else:
            probe_z = _clamp(tap_z, pz_min, max(pz_min, min(h - pz_min, rod_len - pz_top)))
            r_target = _post_radius_at_z(params, rod_len, probe_z, axis=horiz_axis)
        avail_rad = max(0.25 if w < 5.0 else 0.65, R - r_target)
        disk_t = min(0.8, 0.28 * avail_rad)
        gap_eff = _clamp(params.probe_gap_mm, 0.06, max(0.08, avail_rad - disk_t - (0.08 if w < 5.0 else 0.22)))
        u_disk_in = r_target + gap_eff
        u_disk_out = u_disk_in + disk_t
        d_disk = min(
            6.0,
            0.55 * params.rod_diameter_mm,
            2.0 * min(probe_z - 0.25, h - probe_z - 0.25),
        )
        r_disk = max(pin_r * 1.45, 0.5 * d_disk)

        parts.append(
            _make_part(
                part_id=f"{part_prefix}_probe_disk",
                name=f"Port {port_index} Capacitive Probe Disk (gap={gap_eff:.2f} mm, z={probe_z:.2f} mm)",
                category="port",
                material="copper_gold",
                color="#fbbf24",
                primitives=[
                    _cyl_horiz(u_disk_in, u_disk_out, probe_z, r_disk, segs=16, dxf_emit=True)
                ],
            )
        )

        if mount_kind == "wall":
            if abs(port_z - probe_z) <= 0.05:
                probe_pin_prims: list[SolidPrimitive3D] = [
                    _cyl_horiz(
                        u_disk_out - 0.35 * disk_t,
                        R + t_w + sma_len,
                        probe_z,
                        pin_r,
                        segs=16,
                    )
                ]
            else:
                jog_r = pin_r * 1.14
                u_clear = max(u_disk_out + 1.15 * pin_r, r_max_post + 1.15 * pin_r)
                u_jog = _clamp(
                    0.5 * (u_clear + R),
                    u_disk_out + 0.9 * pin_r,
                    max(u_disk_out + 0.95 * pin_r, R - 1.15 * pin_r),
                )
                z_low = min(port_z, probe_z)
                z_high = max(port_z, probe_z)
                z_jog_start = max(0.08, z_low - 1.15 * pin_r)
                z_jog_len = max(0.25, min(h - 0.08, z_high + 1.15 * pin_r) - z_jog_start)
                jx, jy = _point_at_u(u_jog)
                probe_pin_prims = [
                    _cyl_horiz(u_jog - 0.9 * pin_r, R + t_w + sma_len, port_z, pin_r, segs=12),
                    CylinderPrimitive3D(
                        center_start=(jx, jy, z_jog_start),
                        axis="z",
                        length=z_jog_len,
                        radius=jog_r,
                        segments=12,
                        dxf_layer="PORTS",
                        dxf_emit=False,
                    ),
                    _cyl_horiz(
                        u_disk_out - 0.35 * disk_t,
                        u_jog + 0.9 * pin_r,
                        probe_z,
                        pin_r * 0.92,
                        segs=12,
                    ),
                ]
        else:
            fx, fy = _point_at_u(u_floor)
            u_target_end = u_disk_out - 0.35 * disk_t
            z_riser_top = min(h - 0.1, probe_z + 1.15 * pin_r)
            probe_pin_prims = [
                CylinderPrimitive3D(
                    center_start=(fx, fy, -t_w - sma_len),
                    axis="z",
                    length=z_riser_top - (-t_w - sma_len),
                    radius=pin_r,
                    segments=12,
                    dxf_layer="PORTS",
                    dxf_emit=False,
                ),
                _cyl_horiz(
                    min(u_target_end, u_floor),
                    max(u_target_end, u_floor) + 0.85 * pin_r,
                    probe_z,
                    pin_r * 0.92,
                    segs=12,
                ),
            ]

        parts.append(
            _make_part(
                part_id=f"{part_prefix}_pin",
                name=f"Port {port_index} Capacitive Probe Feed Pin",
                category="port",
                material="copper_gold",
                color="#f97316",
                primitives=probe_pin_prims,
            )
        )

    else:
        # inductive_loop: V5.1 Machined Grounded CNC Loop Bracket + Soldered Straight Glass-Bead Pin (ZERO extra wire bends, ZERO solid overlap!)
        is_mmw_loop = w < 5.0 or h < 5.0
        arm_min_lp = 0.15 if is_mmw_loop else 0.4
        w_arm = _clamp(params.tap_arm_width_mm, arm_min_lp, max(arm_min_lp, w - (0.4 if is_mmw_loop else 1.2)))
        t_arm = _clamp(params.tap_arm_thickness_mm, arm_min_lp, max(arm_min_lp, min(0.35 * h, 4.0)))
        half_w_arm = 0.5 * w_arm
        r_post_clear = (r_max_post if post_inverted else r_rod) + (0.15 if is_mmw_loop else 0.45)

        if mount_kind == "wall":
            eff_g_wall, u_arm_end = _resolve_wall_tap_bracket_clearance(
                params,
                rod_len,
                tap_z,
                post_inverted,
                wall_dist_mm=R,
                outward_axis=horiz_axis,
            )
            avail_rad = max(0.35 if is_mmw_loop else 1.1, R - r_post_clear)
            eff_span_z = max(0.4 if is_mmw_loop else 1.5, (h - port_z) if post_inverted else port_z)
            min_w_loop = min(avail_rad, eff_g_wall + max(0.25 if is_mmw_loop else 0.6, t_arm + (0.08 if is_mmw_loop else 0.15)))
            w_loop = _clamp(params.loop_area_mm2 / eff_span_z, min_w_loop, avail_rad)
            u_loop_0 = _clamp(
                R - w_loop,
                r_post_clear,
                max(r_post_clear, u_arm_end - (0.18 if is_mmw_loop else 0.55)),
            )
            span_u = max(0.18 if is_mmw_loop else 0.45, u_arm_end - u_loop_0)
            post_t = min(t_arm, max(0.12 if is_mmw_loop else 0.32, 0.62 * span_u))
            u_loop_1 = min(u_arm_end - (0.05 if is_mmw_loop else 0.15), u_loop_0 + post_t)

            if post_inverted:
                z_shelf_0 = _clamp(port_z + pin_r, 0.25, max(0.25, h - t_arm - 0.2))
                z_shelf_1 = min(h, z_shelf_0 + t_arm)
                z_post_0, z_post_1 = z_shelf_0, h
                if (port_z + pin_r) <= (z_shelf_0 + 1e-6):
                    u_pin_in = _clamp(R - pin_in_mm, u_loop_0 + 0.05, u_arm_end)
                else:
                    u_pin_in = u_arm_end
            else:
                z_shelf_1 = _clamp(port_z - pin_r, t_arm + 0.2, max(t_arm + 0.2, h - 0.25))
                z_shelf_0 = max(0.0, z_shelf_1 - t_arm)
                z_post_0, z_post_1 = 0.0, z_shelf_1
                if (port_z - pin_r) >= (z_shelf_1 - 1e-6):
                    u_pin_in = _clamp(R - pin_in_mm, u_loop_0 + 0.05, u_arm_end)
                else:
                    u_pin_in = u_arm_end

            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_loop_bracket_post",
                    name=(
                        f"Port {port_index} Grounded CNC Inductive Loop Post "
                        f"(A={params.loop_area_mm2:.1f} mm^2, z={z_post_0:.2f}..{z_post_1:.2f} mm)"
                    ),
                    category="housing",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        _box_horiz(
                            u_loop_0,
                            u_loop_1,
                            half_w_arm,
                            z_post_0,
                            z_post_1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_loop_bracket_pad",
                    name=(
                        f"Port {port_index} CNC Inductive Loop Landing Shelf "
                        f"(g_wall={R - u_arm_end:.2f} mm, z={z_shelf_0:.2f}..{z_shelf_1:.2f} mm)"
                    ),
                    category="housing",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        _box_horiz(
                            u_loop_1,
                            u_arm_end,
                            half_w_arm,
                            z_shelf_0,
                            z_shelf_1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_pin",
                    name=(
                        f"Port {port_index} Straight Glass-Bead Center Pin "
                        f"(d={2.0 * pin_r:.2f} mm, z={port_z:.2f} mm)"
                    ),
                    category="port",
                    material="copper_gold",
                    color="#f97316",
                    primitives=[_cyl_horiz(u_pin_in, R + t_w + sma_len, port_z, pin_r, segs=16)],
                )
            )
        else:
            # Bottom-floor mount: straight vertical glass-bead pin + non-overlapping floor-grounded CNC L-bracket
            fx, fy = _point_at_u(u_floor)
            u_pad_end = max(r_post_clear + 0.65, u_floor - pin_r)
            u_post_max = max(
                r_post_clear + 0.45,
                min(u_pad_end - 0.2, u_floor - r_hole - 0.25),
            )
            max_span = max(0.8, u_floor - r_post_clear)
            w_loop_fl = _clamp(
                math.sqrt(params.loop_area_mm2 * 0.72),
                min(max_span, max(0.8, t_arm + 0.4)),
                max_span,
            )
            u_loop_0 = _clamp(
                u_floor - w_loop_fl, r_post_clear, max(r_post_clear, u_post_max - 0.35)
            )
            post_t = min(t_arm, max(0.3, 0.62 * max(0.5, u_pad_end - u_loop_0)))
            u_loop_1 = min(
                u_pad_end - 0.15,
                max(u_loop_0 + 0.25, min(u_post_max, u_loop_0 + post_t)),
            )
            h_loop_fl = _clamp(
                params.loop_area_mm2 / max(0.8, u_floor - u_loop_0),
                max(t_arm + 0.8, 2.2),
                0.58 * h,
            )
            z_shelf_1 = h_loop_fl
            z_shelf_0 = max(0.5, z_shelf_1 - t_arm)

            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_loop_bracket_post",
                    name=(
                        f"Port {port_index} Floor Grounded CNC Inductive Loop Post "
                        f"(A={params.loop_area_mm2:.1f} mm^2, z=0.00..{z_shelf_1:.2f} mm)"
                    ),
                    category="housing",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        _box_horiz(
                            u_loop_0,
                            u_loop_1,
                            half_w_arm,
                            0.0,
                            z_shelf_1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_loop_bracket_pad",
                    name=(
                        f"Port {port_index} Floor CNC Inductive Loop Shelf "
                        f"(z={z_shelf_0:.2f}..{z_shelf_1:.2f} mm)"
                    ),
                    category="housing",
                    material=palette.housing_material,
                    color=palette.housing_color,
                    primitives=[
                        _box_horiz(
                            u_loop_1,
                            u_pad_end,
                            half_w_arm,
                            z_shelf_0,
                            z_shelf_1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_pin",
                    name=(
                        f"Port {port_index} Straight Floor Feedthrough Pin "
                        f"(d={2.0 * pin_r:.2f} mm, z_top={z_shelf_1:.2f} mm)"
                    ),
                    category="port",
                    material="copper_gold",
                    color="#f97316",
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(fx, fy, -t_w - sma_len),
                            axis="z",
                            length=z_shelf_1 - (-t_w - sma_len),
                            radius=pin_r,
                            segments=16,
                            dxf_layer="PORTS",
                            dxf_emit=True,
                        )
                    ],
                )
            )



def _plan_inline_cross_coupling_bridges(
    *,
    cross_entries: Sequence[tuple[int, int, float]],
    centers_xy: Sequence[tuple[float, float]],
    rod_lengths: Sequence[float],
    cavity_height: float,
    clearance_r: float,
    cavity_width: float | None = None,
    top_diel_thickness_mm: float = 0.0,
    inverted_posts: set[int] | None = None,
) -> list[dict[str, object]]:
    """Compute exact 3D bar & PTFE standoff coordinates for inline/non-facing cross-coupling bridges."""
    inv_set = inverted_posts or set()
    td_t = max(0.0, float(top_diel_thickness_mm))
    is_mmw = (cavity_width is not None and cavity_width < 5.0) or cavity_height < 5.0
    b_pad = 0.18 if is_mmw else 0.35
    plans: list[dict[str, object]] = []
    for idx, (ii, jj, w_c) in enumerate(cross_entries):
        x0, y0 = centers_xy[ii]
        x1, y1 = centers_xy[jj]
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist <= 2.0 * clearance_r + 0.4:
            continue
        ux = dx / dist
        uy = dy / dist
        px = -uy
        py = ux
        half_bar_w = max(0.6, min(1.8, 0.12 * w_c))
        if cavity_width is not None:
            half_bar_w = min(half_bar_w, max(0.25, 0.36 * cavity_width))
        s0 = clearance_r
        s1 = dist - clearance_r
        ax, ay = x0 + s0 * ux, y0 + s0 * uy
        bx, by = x0 + s1 * ux, y0 + s1 * uy

        is_inline_span = abs(dy) <= 1e-3 and abs(ii - jj) >= 2
        span_ids = range(min(ii, jj), max(ii, jj) + 1) if is_inline_span else (ii, jj)
        max_crown_z = max(
            rod_lengths[k] + (td_t if k not in inv_set else 0.0)
            for k in span_ids
        )
        z_top = cavity_height - (0.10 if (td_t > 0.0 and is_mmw) else 0.18)
        z_bot = max(
            min(max(rod_lengths[ii], rod_lengths[jj]) + 0.12, cavity_height - 0.48),
            max_crown_z + (0.08 if is_mmw else 0.15),
        )
        if z_top - z_bot > 1.2:
            z_bot = z_top - 1.2
        z_bot = max(0.1, min(z_top - 0.15, z_bot))

        lat_shift = 0.0
        if is_inline_span and (td_t > 0.0 or z_bot < max_crown_z + 0.05):
            lat_need = clearance_r + half_bar_w + (0.10 if is_mmw else 0.15)
            lat_max = (
                max(0.0, 0.5 * cavity_width - half_bar_w - b_pad - (0.08 if is_mmw else 0.15))
                if cavity_width is not None
                else lat_need
            )
            lat_shift = min(lat_max, lat_need)

        poly = (
            (ax + (lat_shift - half_bar_w) * px, ay + (lat_shift - half_bar_w) * py),
            (bx + (lat_shift - half_bar_w) * px, by + (lat_shift - half_bar_w) * py),
            (bx + (lat_shift + half_bar_w) * px, by + (lat_shift + half_bar_w) * py),
            (ax + (lat_shift + half_bar_w) * px, ay + (lat_shift + half_bar_w) * py),
        )
        y_bar_lo = min(pt[1] for pt in poly)
        y_bar_hi = max(pt[1] for pt in poly)
        y_lim = 0.5 * cavity_width - 0.04 if cavity_width is not None else 1e6
        y_slot_lo = max(-y_lim, y_bar_lo - b_pad)
        y_slot_hi = min(y_lim, y_bar_hi + b_pad)
        z_slot_bot = max(0.15, z_bot - b_pad)
        plans.append(
            {
                "idx": idx,
                "ii": ii,
                "jj": jj,
                "w_c": float(w_c),
                "ax": ax,
                "ay": ay,
                "bx": bx,
                "by": by,
                "ux": ux,
                "uy": uy,
                "px": px,
                "py": py,
                "bar_len": s1 - s0,
                "half_bar_w": half_bar_w,
                "lat_shift": lat_shift,
                "b_pad": b_pad,
                "z_bot": z_bot,
                "z_top": z_top,
                "z_slot_bot": z_slot_bot,
                "is_inline_span": is_inline_span,
                "x_lo": min(ax, bx),
                "x_hi": max(ax, bx),
                "y_bar_lo": y_bar_lo,
                "y_bar_hi": y_bar_hi,
                "y_slot_lo": y_slot_lo,
                "y_slot_hi": y_slot_hi,
                "poly": poly,
            }
        )
    return plans


def _append_inline_cross_coupling_bridges(
    *,
    parts: list[PartMesh3D],
    cross_entries: Sequence[tuple[int, int, float]],
    centers_xy: Sequence[tuple[float, float]],
    rod_lengths: Sequence[float],
    cavity_height: float,
    clearance_r: float,
    cavity_width: float | None = None,
    top_diel_thickness_mm: float = 0.0,
    inverted_posts: set[int] | None = None,
    wall_spans_and_apertures: Sequence[tuple[float, float, float]] = (),
) -> None:
    plans = _plan_inline_cross_coupling_bridges(
        cross_entries=cross_entries,
        centers_xy=centers_xy,
        rod_lengths=rod_lengths,
        cavity_height=cavity_height,
        clearance_r=clearance_r,
        cavity_width=cavity_width,
        top_diel_thickness_mm=top_diel_thickness_mm,
        inverted_posts=inverted_posts,
    )
    for pl in plans:
        idx = int(pl["idx"])  # type: ignore[arg-type]
        ii = int(pl["ii"])  # type: ignore[arg-type]
        jj = int(pl["jj"])  # type: ignore[arg-type]
        w_c = float(pl["w_c"])  # type: ignore[arg-type]
        ax = float(pl["ax"])  # type: ignore[arg-type]
        ay = float(pl["ay"])  # type: ignore[arg-type]
        ux = float(pl["ux"])  # type: ignore[arg-type]
        uy = float(pl["uy"])  # type: ignore[arg-type]
        px = float(pl["px"])  # type: ignore[arg-type]
        py = float(pl["py"])  # type: ignore[arg-type]
        bar_len = float(pl["bar_len"])  # type: ignore[arg-type]
        half_bar_w = float(pl["half_bar_w"])  # type: ignore[arg-type]
        lat_shift = float(pl["lat_shift"])  # type: ignore[arg-type]
        b_pad = float(pl["b_pad"])  # type: ignore[arg-type]
        z_bot = float(pl["z_bot"])  # type: ignore[arg-type]
        z_top = float(pl["z_top"])  # type: ignore[arg-type]
        z_slot_bot = float(pl["z_slot_bot"])  # type: ignore[arg-type]
        is_inline_span = bool(pl["is_inline_span"])
        x_lo = float(pl["x_lo"])  # type: ignore[arg-type]
        x_hi = float(pl["x_hi"])  # type: ignore[arg-type]
        y_bar_lo = float(pl["y_bar_lo"])  # type: ignore[arg-type]
        y_bar_hi = float(pl["y_bar_hi"])  # type: ignore[arg-type]
        y_slot_lo = float(pl["y_slot_lo"])  # type: ignore[arg-type]
        y_slot_hi = float(pl["y_slot_hi"])  # type: ignore[arg-type]
        poly = pl["poly"]  # type: ignore[assignment]

        parts.append(
            _make_part(
                part_id=f"cross_probe_{ii + 1}_{jj + 1}_{idx + 1}",
                name=f"Cross-Coupling Probe {ii + 1}-{jj + 1} (w={w_c:.2f} mm)",
                category="iris_wall",
                material="copper_gold",
                color="#38bdf8",
                primitives=[
                    PolygonPrismPrimitive3D(
                        points_xy=poly,  # type: ignore[arg-type]
                        z_min=z_bot,
                        z_max=z_top,
                        dxf_layer="RESONATORS",
                    )
                ],
            )
        )

        # PTFE insulating standoffs & septum U-slot bushings (strictly zero solid overlap with bridge bar!)
        bushing_seq = 0
        lo_i, hi_i = (ii, jj) if ii < jj else (jj, ii)
        crossed_walls: list[tuple[float, float, float]] = []
        if is_inline_span and wall_spans_and_apertures:
            for wx0, wx1, iw_k in wall_spans_and_apertures:
                if wx1 > x_lo + 0.05 and wx0 < x_hi - 0.05:
                    crossed_walls.append((float(wx0), float(wx1), float(iw_k)))

        def _add_ptfe_bushing_box(bx0: float, by0: float, bz0: float, bx1: float, by1: float, bz1: float, label: str) -> None:
            nonlocal bushing_seq
            if bx1 - bx0 <= 0.02 or by1 - by0 <= 0.02 or bz1 - bz0 <= 0.02:
                return
            bushing_seq += 1
            parts.append(
                _make_part(
                    part_id=f"cross_bushing_{lo_i + 1}_{hi_i + 1}_{idx + 1}_{bushing_seq}",
                    name=f"Cross-Coupling {lo_i + 1}-{hi_i + 1} PTFE {label} {bushing_seq}",
                    category="iris_wall",
                    material="ptfe",
                    color="#f1f5f9",
                    opacity=0.88,
                    primitives=[
                        BoxPrimitive3D(
                            bx0,
                            by0,
                            bz0,
                            bx1,
                            by1,
                            bz1,
                            dxf_layer="PORTS",
                            dxf_emit=False,
                        )
                    ],
                )
            )

        for wx0, wx1, iw_k in crossed_walls:
            bx0 = max(x_lo, wx0)
            bx1 = min(x_hi, wx1)
            half_ap = 0.5 * iw_k
            # Top ceiling standoff anchoring the bridge bar at septum wall plane [z_top, cavity_height]
            _add_ptfe_bushing_box(bx0, y_slot_lo, z_top, bx1, y_slot_hi, cavity_height, "Ceiling Standoff")
            # If the bridge encroaches into a notched septum fin U-slot, insulate bottom & sides inside U-slot
            if y_slot_hi > half_ap + 1e-4 or y_slot_lo < -half_ap - 1e-4:
                _add_ptfe_bushing_box(bx0, y_slot_lo, z_slot_bot, bx1, y_slot_hi, z_bot, "U-Slot Saddle")
                _add_ptfe_bushing_box(bx0, y_slot_lo, z_bot, bx1, y_bar_lo, z_top, "U-Slot Cheek")
                _add_ptfe_bushing_box(bx0, y_bar_hi, z_bot, bx1, y_slot_hi, z_top, "U-Slot Cheek")

        if cavity_height - z_top > 0.03:
            # Terminal PTFE ceiling standoffs near both bridge ends (avoiding any crossed septum X-intervals)
            pad_len = min(max(0.45, 1.4 * half_bar_w), 0.24 * bar_len)
            half_bush_w = half_bar_w + 0.5 * b_pad
            if cavity_width is not None:
                half_bush_w = min(half_bush_w, max(half_bar_w, 0.5 * cavity_width - abs(lat_shift) - 0.04))
            for end_idx, (s_a, s_b) in enumerate(((0.08 * bar_len, 0.08 * bar_len + pad_len), (0.92 * bar_len - pad_len, 0.92 * bar_len)), start=1):
                if s_b - s_a <= 0.12:
                    continue
                p0x, p0y = ax + s_a * ux, ay + s_a * uy
                p1x, p1y = ax + s_b * ux, ay + s_b * uy
                seg_x0, seg_x1 = min(p0x, p1x), max(p0x, p1x)
                if any(wx1 + 0.05 > seg_x0 and wx0 - 0.05 < seg_x1 for wx0, wx1, _ in crossed_walls):
                    continue
                bushing_seq += 1
                standoff_poly = (
                    (p0x + (lat_shift - half_bush_w) * px, p0y + (lat_shift - half_bush_w) * py),
                    (p1x + (lat_shift - half_bush_w) * px, p1y + (lat_shift - half_bush_w) * py),
                    (p1x + (lat_shift + half_bush_w) * px, p1y + (lat_shift + half_bush_w) * py),
                    (p0x + (lat_shift + half_bush_w) * px, p0y + (lat_shift + half_bush_w) * py),
                )
                parts.append(
                    _make_part(
                        part_id=f"cross_bushing_{lo_i + 1}_{hi_i + 1}_{idx + 1}_{bushing_seq}",
                        name=f"Cross-Coupling {lo_i + 1}-{hi_i + 1} PTFE End Standoff {end_idx}",
                        category="iris_wall",
                        material="ptfe",
                        color="#f1f5f9",
                        opacity=0.88,
                        primitives=[
                            PolygonPrismPrimitive3D(
                                points_xy=standoff_poly,
                                z_min=z_top,
                                z_max=cavity_height,
                                dxf_layer="PORTS",
                                dxf_emit=False,
                            )
                        ],
                    )
                )



def _append_flyover_capacitive_cross_probe(
    *,
    parts: list[PartMesh3D],
    params: CoaxialCavity3DParams,
    col_idx: int,
    res_back_idx: int,
    res_front_idx: int,
    cx_mid: float,
    cy_back: float,
    cy_front: float,
    w_cross: float,
    z_probe: float,
    r_bore_wall: float,
    t_mid: float,
    inverted_posts: set[int] | None = None,
) -> None:
    """Append PTFE insulating wall bushing + straight cylindrical capacitive cross-probe rod."""
    h = params.cavity_height_mm
    rl_back = params.rod_lengths_mm[res_back_idx]
    rl_front = params.rod_lengths_mm[res_front_idx]
    inv_set = inverted_posts or set()

    is_mmw = params.cavity_width_mm < 5.0 or h < 5.0
    z_margin = min(0.5, max(0.03, 0.10 * h)) if is_mmw else 0.5
    r_floor = 0.03 if is_mmw else 0.35
    bush_wall_min = min(0.06, max(0.012, 0.16 * r_bore_wall)) if is_mmw else 0.06
    hole_pad = min(0.01, max(0.002, 0.03 * r_bore_wall)) if is_mmw else 0.01
    cos16 = math.cos(math.pi / 16.0)
    max_r_hole = max(0.02, r_bore_wall - bush_wall_min)
    max_r_probe = max(0.015, (max_r_hole - hole_pad) * cos16 - 1e-4)
    r_probe_rod = min(0.95, max(r_floor, 0.44 * r_bore_wall), max_r_probe)
    # Clearance bore radius so 16-gon STEP bore chords stay strictly outside analytic probe cylinder
    r_probe_hole = min(max_r_hole, r_probe_rod / cos16 + hole_pad)
    z_slot_bot = max(min(0.5, z_margin), z_probe - r_bore_wall)

    # V5.1 3-axis CNC Drop-In Square PTFE Insulator Block inside Top-Open U-Slot (z_slot_bot .. h)
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix=f"cross_bushing_{res_back_idx + 1}_{res_front_idx + 1}",
        name_prefix=(
            f"Cross-Coupling {res_back_idx + 1}-{res_front_idx + 1} "
            f"Drop-In PTFE Insulator Block (U-Slot z={z_slot_bot:.2f}..{h:.2f} mm)"
        ),
        category="iris_wall",
        material="ptfe",
        color="#f1f5f9",
        axis="y",
        u_min=z_slot_bot,
        u_max=h,
        v_min=cx_mid - r_bore_wall,
        v_max=cx_mid + r_bore_wall,
        w_min=-0.5 * t_mid,
        w_max=0.5 * t_mid,
        holes_uvr=((z_probe, cx_mid, r_probe_hole),),
        dxf_layer="PORTS",
        dxf_emit=True,
    )

    z_samples = (max(0.0, z_probe - r_probe_rod), z_probe, min(h, z_probe + r_probe_rod))
    r_res_front = max(
        _post_radius_at_z(
            params, rl_front, (h - zs) if (res_front_idx in inv_set) else zs, axis="y"
        )
        for zs in z_samples
    )
    r_res_back = max(
        _post_radius_at_z(
            params, rl_back, (h - zs) if (res_back_idx in inv_set) else zs, axis="y"
        )
        for zs in z_samples
    )
    r_post_max_local = max(r_res_front, r_res_back)
    pen = resolve_cross_probe_pen(
        params, res_back_idx, res_front_idx, r_post_max=r_post_max_local
    )
    y_f0 = -0.5 * t_mid - pen
    probe_len = t_mid + 2.0 * pen

    parts.append(
        _make_part(
            part_id=f"cross_probe_{res_back_idx + 1}_{res_front_idx + 1}_col_{col_idx + 1}",
            name=(
                f"Flyover Capacitive Cross-Coupling Probe {res_back_idx + 1}-{res_front_idx + 1} "
                f"(pen={pen:.2f} mm, z={z_probe:.2f} mm)"
            ),
            category="iris_wall",
            material="copper_gold",
            color="#f59e0b",
            primitives=[
                CylinderPrimitive3D(
                    center_start=(cx_mid, y_f0, z_probe),
                    axis="y",
                    length=probe_len,
                    radius=r_probe_rod,
                    segments=16,
                    dxf_layer="PORTS",
                    dxf_emit=True,
                )
            ],
        )
    )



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



def _resolve_wall_tap_bracket_clearance(
    params: CoaxialCavity3DParams,
    rod_len: float,
    tap_z: float,
    post_inverted: bool,
    *,
    wall_dist_mm: float | None = None,
    outward_axis: AxisName = "x",
) -> tuple[float, float]:
    """Single-source-of-truth wall clearance & bracket outer u_arm_end (accounts for direct_tap & inductive_loop)."""
    R = float(wall_dist_mm) if wall_dist_mm is not None else 0.5 * params.cavity_width_mm
    h = params.cavity_height_mm
    is_mmwave = params.cavity_width_mm < 5.0 or h < 5.0
    arm_min = 0.15 if is_mmwave else 0.4
    g_min = 0.15 if is_mmwave else 0.5
    if params.tap_style == "inductive_loop":
        t_arm = _clamp(params.tap_arm_thickness_mm, arm_min, max(arm_min, min(0.35 * h, 4.0)))
        r_post_clear = (
            _post_max_radius(params, axis=outward_axis)
            if post_inverted
            else 0.5 * params.rod_diameter_mm
        ) + (0.15 if is_mmwave else 0.45)
        avail_rad = max(0.35 if is_mmwave else 1.1, R - r_post_clear)
        max_safe_g_wall = max(g_min, avail_rad - max(0.25 if is_mmwave else 0.6, t_arm + 0.10))
        g_wall = _clamp(params.tap_wall_clearance_mm, g_min, max_safe_g_wall)
        u_arm_end = max(r_post_clear + (0.20 if is_mmwave else 0.6), R - g_wall)
        eff_clear = max(0.0, R - u_arm_end)
        return eff_clear, u_arm_end

    t_arm = _clamp(
        params.tap_arm_thickness_mm,
        arm_min,
        max(arm_min, min(0.45 * h, rod_len - (0.15 if rod_len < 2.5 else 0.4))),
    )
    z_clr = 0.10 if h < 5.0 else 0.25
    if post_inverted:
        z_lo_arm = max(0.5 * t_arm + z_clr, h - rod_len + 0.5 * t_arm + z_clr)
        z_hi_arm = h - 0.5 * t_arm - z_clr
    else:
        z_lo_arm = 0.5 * t_arm + z_clr
        z_hi_arm = rod_len - 0.5 * t_arm - z_clr
    tap_z_eff = _clamp(tap_z, min(z_lo_arm, z_hi_arm), max(z_lo_arm, z_hi_arm))
    r_target = _post_radius_at_z(
        params,
        rod_len,
        (h - tap_z_eff) if post_inverted else tap_z_eff,
        axis=outward_axis,
    )
    if params.post_style == "t_shaped_sir":
        r_ref = _post_max_radius(params, axis=outward_axis)
        min_sh = 0.12 if is_mmwave else 0.35
        max_safe_g_wall = max(g_min, R - r_ref - min_sh)
        g_wall = _clamp(params.tap_wall_clearance_mm, g_min, max_safe_g_wall)
        u_arm_end = max(r_ref + min_sh, R - g_wall)
    else:
        max_safe_g_wall = max(g_min, R - r_target - (0.18 if is_mmwave else 0.55))
        g_wall = _clamp(params.tap_wall_clearance_mm, g_min, max_safe_g_wall)
        u_arm_end = max(r_target + (0.15 if is_mmwave else 0.45), R - g_wall)
    eff_clear = max(0.0, R - u_arm_end)
    return eff_clear, u_arm_end

