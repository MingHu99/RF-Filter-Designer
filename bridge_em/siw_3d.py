"""Parametric 3D CAD Builder for Rectangular, Circular, and Hexagonal SIW Cavity Filters.

Generates production-ready 3D solid models with:
  * Bottom continuous copper ground plane + dielectric substrate + top copper SIW plate
  * Exact discrete copper metalized via fence (automatically deduplicated on shared walls and
    cleanly opened across every inductive coupling iris window & port feed throat!)
  * Optional ``equivalent_wall_mode=True`` (solid copper perimeter walls for fast coarse HFSS ASM)
  * All 3 external feed transitions: Microstrip Linear Taper, GCPW Taper (with stitching vias),
    and Vertical Coaxial Probe (with bottom ground anti-pad metadata)
  * Top-metal etched capacitive cross-coupling slots for CQ / CT finite transmission zeros
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from bridge_em.coax_subassemblies_3d import _append_panel_with_circular_holes
from bridge_em.geometry_3d import (
    AnnularCylinderPrimitive3D,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    _compute_model_bbox,
    _make_part,
)
from bridge_em.gerber_export import _collect_cpwg_launch_features, _prim_xy_bounds

SiwShape3D = Literal["rectangular", "circular", "hexagonal"]
SiwLayout3D = Literal["inline", "folded_cq", "triplet_ct", "box_grid", "cul_de_sac"]
SiwFeed3D = Literal["microstrip_taper", "gcpw_taper", "coax_probe"]


@dataclass(frozen=True)
class Siw3DParams:
    """Complete parametric 3D specification for a Rectangular, Circular, or Hexagonal SIW filter."""

    order: int
    cavity_shape: SiwShape3D = "rectangular"
    layout: SiwLayout3D = "inline"
    feed_type: SiwFeed3D = "microstrip_taper"
    substrate_preset: str = "rogers_5880"
    substrate_er: float = 2.20
    substrate_tan_d: float = 0.0009
    substrate_height_mm: float = 0.254
    copper_thickness_mm: float = 0.0175
    roughness_rq_um: float = 0.35
    z0_ohm: float = 50.0
    via_diameter_mm: float = 0.30
    via_pitch_mm: float = 0.55
    # Per-cavity specs: (center_x, center_y, width_siw, length_siw)
    cavities: tuple[tuple[float, float, float, float], ...] = ()
    # Coupling windows: (i_1based_or_0_source, j_1based_or_Nplus1_load, aperture_width_mm)
    iris_apertures: tuple[tuple[int, int, float], ...] = ()
    # Optional top-metal capacitive cross-coupling slots: (cx, cy, length_mm, width_mm, angle_deg)
    cross_slots: tuple[tuple[float, float, float, float, float], ...] = ()
    # Optional 1-based resonator pair (a, b) for each entry in cross_slots
    cross_slot_pairs: tuple[tuple[int, int], ...] = ()
    feed_width_mm: float = 0.78
    feed_length_mm: float = 2.20
    taper_width_mm: float = 1.60
    taper_length_mm: float = 2.60
    cpw_gap_mm: float = 0.15
    probe_diameter_mm: float = 0.30
    antipad_diameter_mm: float = 1.05
    probe_inset_mm: float = 1.20
    board_margin_mm: float = 1.80
    equivalent_wall_mode: bool = False


def _poly_area_2d(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def _clip_poly_linear_halfplane(
    poly: Sequence[tuple[float, float]],
    *,
    nx: float,
    ny: float,
    rhs: float,
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of a 2D polygon against nx * x + ny * y <= rhs."""
    if len(poly) < 3:
        return []
    eps = 1e-9

    def _eval(pt: tuple[float, float]) -> float:
        return nx * pt[0] + ny * pt[1] - rhs

    out: list[tuple[float, float]] = []
    prev = poly[-1]
    prev_val = _eval(prev)
    prev_in = prev_val <= eps
    for curr in poly:
        curr_val = _eval(curr)
        curr_in = curr_val <= eps
        if curr_in:
            if not prev_in:
                denom = prev_val - curr_val
                t = max(0.0, min(1.0, prev_val / denom)) if abs(denom) > 1e-12 else 0.0
                out.append((prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])))
            out.append(curr)
        elif prev_in:
            denom = prev_val - curr_val
            t = max(0.0, min(1.0, prev_val / denom)) if abs(denom) > 1e-12 else 0.0
            out.append((prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])))
        prev = curr
        prev_val = curr_val
        prev_in = curr_in

    cleaned: list[tuple[float, float]] = []
    for pt in out:
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-7:
            cleaned.append(pt)
    if len(cleaned) >= 2 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-7:
        cleaned.pop()
    return cleaned if len(cleaned) >= 3 else []


def _clip_adjacent_siw_cavity_pads(
    cavity_polys: list[tuple[tuple[float, float], ...]],
    cavities: Sequence[tuple[float, float, float, float]],
    shape: SiwShape3D,
    pad_ext: float,
) -> list[tuple[tuple[float, float], ...]]:
    """Clip adjacent SIW cavity top copper pads along shared via-wall midlines (zero coplanar overlap!)."""
    n_cavs = len(cavity_polys)
    clipped = [list(poly) for poly in cavity_polys]
    for i in range(n_cavs):
        cxi, cyi, wi, li = cavities[i]
        for j in range(i + 1, n_cavs):
            cxj, cyj, wj, lj = cavities[j]
            if shape == "rectangular":
                hli_p, hwi_p = 0.5 * li + pad_ext, 0.5 * wi + pad_ext
                hlj_p, hwj_p = 0.5 * lj + pad_ext, 0.5 * wj + pad_ext
                if (
                    min(cxi + hli_p, cxj + hlj_p) - max(cxi - hli_p, cxj - hlj_p) <= 1e-6
                    or min(cyi + hwi_p, cyj + hwj_p) - max(cyi - hwi_p, cyj - hwj_p) <= 1e-6
                ):
                    continue
                xi0, xi1 = cxi - 0.5 * li, cxi + 0.5 * li
                yi0, yi1 = cyi - 0.5 * wi, cyi + 0.5 * wi
                xj0, xj1 = cxj - 0.5 * lj, cxj + 0.5 * lj
                yj0, yj1 = cyj - 0.5 * wj, cyj + 0.5 * wj
                gap_x = max(xi0 - xj1, xj0 - xi1)
                gap_y = max(yi0 - yj1, yj0 - yi1)
                if gap_x >= -1e-4 and gap_y >= -1e-4:
                    # Diagonal corner-only touch: chamfer cleanly along 45-deg corner bisector
                    sx = 1.0 if cxj >= cxi else -1.0
                    sy = 1.0 if cyj >= cyi else -1.0
                    mx = 0.5 * ((xi1 + xj0) if sx > 0 else (xi0 + xj1))
                    my = 0.5 * ((yi1 + yj0) if sy > 0 else (yi0 + yj1))
                    inv_rt2 = 1.0 / math.sqrt(2.0)
                    nx_c, ny_c = sx * inv_rt2, sy * inv_rt2
                    rhs_c = nx_c * mx + ny_c * my
                elif gap_x >= gap_y:
                    sx = 1.0 if cxj >= cxi else -1.0
                    x_mid = 0.5 * ((xi1 + xj0) if sx > 0 else (xi0 + xj1))
                    nx_c, ny_c, rhs_c = sx, 0.0, sx * x_mid
                else:
                    sy = 1.0 if cyj >= cyi else -1.0
                    y_mid = 0.5 * ((yi1 + yj0) if sy > 0 else (yi0 + yj1))
                    nx_c, ny_c, rhs_c = 0.0, sy, sy * y_mid
            else:
                dx = cxj - cxi
                dy = cyj - cyi
                dist = math.hypot(dx, dy)
                if dist <= 1e-6:
                    continue
                scale = (2.0 / math.sqrt(3.0)) if shape == "hexagonal" else 1.0
                ri_p = scale * (0.5 * wi + pad_ext)
                rj_p = scale * (0.5 * wj + pad_ext)
                if dist >= ri_p + rj_p - 1e-6:
                    continue
                nx_c, ny_c = dx / dist, dy / dist
                s_mid = 0.5 * (dist + 0.5 * wi - 0.5 * wj)
                mx = cxi + s_mid * nx_c
                my = cyi + s_mid * ny_c
                rhs_c = nx_c * mx + ny_c * my

            cand_i = _clip_poly_linear_halfplane(clipped[i], nx=nx_c, ny=ny_c, rhs=rhs_c)
            cand_j = _clip_poly_linear_halfplane(clipped[j], nx=-nx_c, ny=-ny_c, rhs=-rhs_c)
            if len(cand_i) >= 3 and abs(_poly_area_2d(cand_i)) > 1e-6:
                clipped[i] = cand_i
            if len(cand_j) >= 3 and abs(_poly_area_2d(cand_j)) > 1e-6:
                clipped[j] = cand_j

    out_polys: list[tuple[tuple[float, float], ...]] = []
    for pts in clipped:
        if _poly_area_2d(pts) < 0.0:
            pts = list(reversed(pts))
        out_polys.append(tuple(pts))
    return out_polys


def _clip_poly_halfplane(
    poly: Sequence[tuple[float, float]],
    *,
    axis: int,
    bound: float,
    keep_le: bool,
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of a 2D polygon against u <= bound (keep_le=True) or u >= bound."""
    if len(poly) < 3:
        return []
    eps = 1e-9

    def _inside(pt: tuple[float, float]) -> bool:
        return (pt[axis] <= bound + eps) if keep_le else (pt[axis] >= bound - eps)

    def _intersect(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float]:
        d = p2[axis] - p1[axis]
        if abs(d) < 1e-12:
            return p1
        t = max(0.0, min(1.0, (bound - p1[axis]) / d))
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))

    out: list[tuple[float, float]] = []
    prev = poly[-1]
    prev_in = _inside(prev)
    for curr in poly:
        curr_in = _inside(curr)
        if curr_in:
            if not prev_in:
                out.append(_intersect(prev, curr))
            out.append(curr)
        elif prev_in:
            out.append(_intersect(prev, curr))
        prev = curr
        prev_in = curr_in

    cleaned: list[tuple[float, float]] = []
    for pt in out:
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-7:
            cleaned.append(pt)
    if len(cleaned) >= 2 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1e-7:
        cleaned.pop()
    return cleaned if len(cleaned) >= 3 else []


def _subtract_slot_from_convex_poly(
    poly_xy: tuple[tuple[float, float], ...],
    slot: tuple[float, float, float, float, float],
) -> list[tuple[tuple[float, float], ...]]:
    """Subtract an oriented rectangular slot (cx, cy, length, width, angle_deg) from a 2D convex polygon."""
    sx, sy, sl, sw, sang = slot
    if sl <= 1e-6 or sw <= 1e-6:
        return [poly_xy]
    hl, hw = 0.5 * sl, 0.5 * sw
    rad = math.radians(sang)
    ca, sa = math.cos(rad), math.sin(rad)

    poly_uv = [((x - sx) * ca + (y - sy) * sa, -(x - sx) * sa + (y - sy) * ca) for x, y in poly_xy]
    inter = _clip_poly_halfplane(poly_uv, axis=0, bound=-hl, keep_le=False)
    inter = _clip_poly_halfplane(inter, axis=0, bound=hl, keep_le=True)
    inter = _clip_poly_halfplane(inter, axis=1, bound=-hw, keep_le=False)
    inter = _clip_poly_halfplane(inter, axis=1, bound=hw, keep_le=True)
    if abs(_poly_area_2d(inter)) <= 1e-7:
        return [poly_xy]

    mid_strip = _clip_poly_halfplane(
        _clip_poly_halfplane(poly_uv, axis=0, bound=-hl, keep_le=False),
        axis=0,
        bound=hl,
        keep_le=True,
    )
    pieces_uv = [
        _clip_poly_halfplane(poly_uv, axis=0, bound=-hl, keep_le=True),
        _clip_poly_halfplane(poly_uv, axis=0, bound=hl, keep_le=False),
        _clip_poly_halfplane(mid_strip, axis=1, bound=-hw, keep_le=True),
        _clip_poly_halfplane(mid_strip, axis=1, bound=hw, keep_le=False),
    ]
    result: list[tuple[tuple[float, float], ...]] = []
    for p_uv in pieces_uv:
        if len(p_uv) < 3 or abs(_poly_area_2d(p_uv)) <= 1e-6:
            continue
        if _poly_area_2d(p_uv) < 0.0:
            p_uv = list(reversed(p_uv))
        world_pts = tuple((sx + u * ca - v * sa, sy + u * sa + v * ca) for u, v in p_uv)
        result.append(world_pts)
    return result


def _subtract_slots_from_convex_poly(
    poly_xy: tuple[tuple[float, float], ...],
    slots: Sequence[tuple[float, float, float, float, float]],
) -> list[tuple[tuple[float, float], ...]]:
    """Iteratively subtract all oriented cross-coupling slots from a convex top copper polygon."""
    pieces: list[tuple[tuple[float, float], ...]] = [poly_xy]
    for slot in slots:
        next_pieces: list[tuple[tuple[float, float], ...]] = []
        for piece in pieces:
            next_pieces.extend(_subtract_slot_from_convex_poly(piece, slot))
        pieces = next_pieces
    return pieces


def _rect_shared_wall_geometry(
    ci: tuple[float, float, float, float],
    cj: tuple[float, float, float, float],
) -> tuple[float, float, float, float, float]:
    """Return ``(center_x, center_y, normal_x, normal_y, shared_span)`` for two adjacent rectangular SIW cavities."""
    cxi, cyi, wi, li = ci
    cxj, cyj, wj, lj = cj
    xi0, xi1 = cxi - 0.5 * li, cxi + 0.5 * li
    yi0, yi1 = cyi - 0.5 * wi, cyi + 0.5 * wi
    xj0, xj1 = cxj - 0.5 * lj, cxj + 0.5 * lj
    yj0, yj1 = cyj - 0.5 * wj, cyj + 0.5 * wj
    ov_x0, ov_x1 = max(xi0, xj0), min(xi1, xj1)
    ov_y0, ov_y1 = max(yi0, yj0), min(yi1, yj1)
    span_x = ov_x1 - ov_x0
    span_y = ov_y1 - ov_y0
    if span_x >= span_y:
        # Shared horizontal wall (normal along Y)
        y_wall = 0.5 * (yi1 + yj0) if cyi < cyj else 0.5 * (yi0 + yj1)
        return (0.5 * (ov_x0 + ov_x1), y_wall, 0.0, 1.0, max(0.0, span_x))
    # Shared vertical wall (normal along X)
    x_wall = 0.5 * (xi1 + xj0) if cxi < cxj else 0.5 * (xi0 + xj1)
    return (x_wall, 0.5 * (ov_y0 + ov_y1), 1.0, 0.0, max(0.0, span_y))


def siw_params_from_synth(synth: Any, *, equivalent_wall_mode: bool = False) -> Siw3DParams:
    """Convert a ``SiwFilterSynthResult`` directly into a ``Siw3DParams`` CAD blueprint."""
    cavs = tuple(
        (c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm)
        for c in synth.cavities
    )
    irises = tuple(
        (a.i, a.j, a.aperture_width_mm)
        for a in synth.apertures
        if a.aperture_width_mm > 0.0
    )
    slots: list[tuple[float, float, float, float, float]] = []
    slot_pairs: list[tuple[int, int]] = []
    for a in synth.apertures:
        if a.kind == "cross_slot" and a.slot_length_mm > 0.0 and a.slot_width_mm > 0.0:
            c1 = synth.cavities[a.i - 1]
            c2 = synth.cavities[a.j - 1]
            if synth.cavity_shape == "rectangular":
                mx, my, nx, ny, _ = _rect_shared_wall_geometry(
                    (c1.center_x_mm, c1.center_y_mm, c1.width_siw_mm, c1.length_siw_mm),
                    (c2.center_x_mm, c2.center_y_mm, c2.width_siw_mm, c2.length_siw_mm),
                )
                ang = math.degrees(math.atan2(ny, nx))
            else:
                mx = 0.5 * (c1.center_x_mm + c2.center_x_mm)
                my = 0.5 * (c1.center_y_mm + c2.center_y_mm)
                ang = math.degrees(math.atan2(c2.center_y_mm - c1.center_y_mm, c2.center_x_mm - c1.center_x_mm))
            slots.append((mx, my, a.slot_length_mm, a.slot_width_mm, ang))
            slot_pairs.append((min(int(a.i), int(a.j)), max(int(a.i), int(a.j))))

    sub = synth.substrate
    fd = synth.feed
    return Siw3DParams(
        order=int(synth.order),
        cavity_shape=synth.cavity_shape,
        layout=synth.layout,
        feed_type=fd.feed_type,
        substrate_preset=str(sub.get("preset_id", "custom")),
        substrate_er=float(sub["er"]),
        substrate_tan_d=float(sub["tan_d"]),
        substrate_height_mm=float(sub["height_mm"]),
        copper_thickness_mm=float(sub["copper_thickness_mm"]),
        roughness_rq_um=float(sub.get("roughness_rq_um", 0.60)),
        z0_ohm=float(synth.z0_ohm),
        via_diameter_mm=float(synth.via_diameter_mm),
        via_pitch_mm=float(synth.via_pitch_mm),
        cavities=cavs,
        iris_apertures=irises,
        cross_slots=tuple(slots),
        cross_slot_pairs=tuple(slot_pairs),
        feed_width_mm=float(fd.feed_width_mm),
        feed_length_mm=float(fd.feed_length_mm),
        taper_width_mm=float(fd.taper_width_mm),
        taper_length_mm=float(fd.taper_length_mm),
        cpw_gap_mm=float(fd.cpw_gap_mm),
        probe_diameter_mm=float(fd.probe_diameter_mm),
        antipad_diameter_mm=float(fd.antipad_diameter_mm),
        probe_inset_mm=float(fd.probe_inset_mm),
        board_margin_mm=max(1.2, 2.2 * float(synth.via_pitch_mm)),
        equivalent_wall_mode=equivalent_wall_mode,
    )


def _sample_segment_vias(
    p0: tuple[float, float],
    p1: tuple[float, float],
    pitch: float,
    *,
    gap_center: tuple[float, float] | None = None,
    gap_half_w: float = 0.0,
) -> list[tuple[float, float]]:
    """Sample uniformly spaced via coordinates along segment p0->p1, cleanly opening any centered gap."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-6:
        return []
    n_steps = max(1, round(seg_len / max(pitch, 0.05)))
    pts: list[tuple[float, float]] = []
    for k in range(n_steps + 1):
        t = k / n_steps
        x = p0[0] + t * dx
        y = p0[1] + t * dy
        if (
            gap_center is not None
            and gap_half_w > 1e-5
            and math.hypot(x - gap_center[0], y - gap_center[1]) < gap_half_w - 1e-4
        ):
            continue
        pts.append((x, y))
    return pts


def _hexagon_vertices(cx: float, cy: float, r_in: float) -> list[tuple[float, float]]:
    """Return 6 CCW vertices of a pointy-top regular hexagon (vertical left/right flat edges at +/- r_in)."""
    a = (2.0 / math.sqrt(3.0)) * r_in
    # Pointy-top: angles 30, 90, 150, 210, 270, 330 deg -> vertical edges at x = cx +/- r_in!
    return [
        (cx + a * math.cos(math.radians(deg)), cy + a * math.sin(math.radians(deg)))
        for deg in (30.0, 90.0, 150.0, 210.0, 270.0, 330.0)
    ]


def _deduplicate_vias(raw_pts: list[tuple[float, float]], min_dist: float) -> list[tuple[float, float]]:
    """Deduplicate near-coincident vias on shared walls while keeping fence spacing uniform."""
    kept: list[tuple[float, float]] = []
    min_d2 = min_dist * min_dist
    for x, y in raw_pts:
        if all((x - kx) ** 2 + (y - ky) ** 2 >= min_d2 for kx, ky in kept):
            kept.append((x, y))
    return kept


def _point_inside_cavity_interior(
    x: float,
    y: float,
    cav: tuple[float, float, float, float],
    shape: SiwShape3D,
    margin: float,
) -> bool:
    cx, cy, w_siw, l_siw = cav
    if shape == "rectangular":
        return abs(x - cx) < 0.5 * l_siw - margin and abs(y - cy) < 0.5 * w_siw - margin
    if shape == "circular":
        r = 0.5 * w_siw
        return math.hypot(x - cx, y - cy) < r - margin
    # Hexagonal interior: max projection along the 3 flat-edge normals < r_in - margin
    r_in = 0.5 * w_siw
    dx, dy = abs(x - cx), abs(y - cy)
    d_flat = max(dx, 0.5 * dx + 0.5 * math.sqrt(3.0) * dy)
    return d_flat < r_in - margin


def build_siw_filter_model(params: Siw3DParams) -> Filter3DModel:
    """Build complete 3D CAD solid model for Rectangular, Circular, or Hexagonal SIW bandpass filters."""
    if not isinstance(params, Siw3DParams) or not params.cavities:
        raise ValueError("params must be a Siw3DParams instance with non-empty cavities.")

    n = len(params.cavities)
    sub_h = params.substrate_height_mm
    cu_t = params.copper_thickness_mm
    d_via = params.via_diameter_mm
    p_via = params.via_pitch_mm
    r_via = 0.5 * d_via
    z_top0, z_top1 = sub_h, sub_h + cu_t

    # Map coupling aperture widths by pair (i, j)
    iris_map: dict[tuple[int, int], float] = {}
    for ii, jj, w_ap in params.iris_apertures:
        iris_map[(min(ii, jj), max(ii, jj))] = float(w_ap)

    # Identify input & output port edge centers and directions
    c_in = params.cavities[0]
    c_out = params.cavities[-1]
    in_half_x = 0.5 * (c_in[3] if params.cavity_shape == "rectangular" else c_in[2])
    out_half_x = 0.5 * (c_out[3] if params.cavity_shape == "rectangular" else c_out[2])

    in_dir = -1.0  # Port 1 enters from -X
    out_dir = -1.0 if params.layout == "folded_cq" else 1.0  # Folded CQ has both ports on -X; inline/triplet on +X
    p1_throat = (c_in[0] + in_dir * in_half_x, c_in[1])
    p2_throat = (c_out[0] + out_dir * out_half_x, c_out[1])

    w_io1 = iris_map.get((0, 1), max(params.taper_width_mm, 1.5 * d_via))
    w_io2 = iris_map.get((n, n + 1), max(params.taper_width_mm, 1.5 * d_via))
    inline_rect = params.cavity_shape == "rectangular" and params.layout == "inline"
    wall_offset = 1.08 * d_via**2 / max(p_via, d_via + 0.05)

    # Build list of all open window zones (center_x, center_y, half_width) where vias MUST be omitted!
    open_zones: list[tuple[float, float, float]] = []
    if params.feed_type != "coax_probe" and not inline_rect:
        open_zones.append((p1_throat[0], p1_throat[1], 0.5 * max(w_io1, params.taper_width_mm) + 0.25 * d_via))
        open_zones.append((p2_throat[0], p2_throat[1], 0.5 * max(w_io2, params.taper_width_mm) + 0.25 * d_via))
    for (ii, jj), w_ap in iris_map.items():
        if not inline_rect and 1 <= ii <= n and 1 <= jj <= n:
            ci, cj = params.cavities[ii - 1], params.cavities[jj - 1]
            if params.cavity_shape == "rectangular":
                mx, my, _nx, _ny, shared_span = _rect_shared_wall_geometry(ci, cj)
                safe_hw = min(0.5 * w_ap, max(0.10, 0.5 * shared_span - 0.85 * d_via))
                open_zones.append((mx, my, safe_hw))
            else:
                open_zones.append((0.5 * (ci[0] + cj[0]), 0.5 * (ci[1] + cj[1]), 0.5 * w_ap))

    # 1. Generate discrete via fence coordinates for Rectangular / Circular / Hexagonal cavities
    # Expand top copper plates outward by pad_ext = 0.75 * d_via so every via barrel sits inside a solid PCB annular ring!
    pad_ext = 0.75 * d_via
    raw_vias: list[tuple[float, float]] = []
    cavity_polys: list[tuple[tuple[float, float], ...]] = []
    for idx_c, (cx, cy, w_siw, l_siw) in enumerate(params.cavities):
        if params.cavity_shape == "rectangular":
            hl, hw = 0.5 * l_siw, 0.5 * w_siw
            corners = [(cx - hl, cy - hw), (cx + hl, cy - hw), (cx + hl, cy + hw), (cx - hl, cy + hw)]
            hl_p, hw_p = hl + pad_ext, hw + pad_ext
            cavity_polys.append(((cx - hl_p, cy - hw_p), (cx + hl_p, cy - hw_p), (cx + hl_p, cy + hw_p), (cx - hl_p, cy + hw_p)))
            for k in range(4):
                if inline_rect and k in (1, 3):
                    # Anchor the first posts at the specified aperture instead
                    # of dropping whole pitches from a pre-sampled wall.
                    boundary = idx_c + 1 if k == 1 else idx_c
                    if boundary in (0, n):
                        throat = w_io1 if boundary == 0 else w_io2
                        aperture = 0.0 if params.feed_type == "coax_probe" else max(throat, params.taper_width_mm)
                    else:
                        # Stage 1 cuts w_ap - d/2 in its equivalent wall.
                        aperture = iris_map.get((boundary, boundary + 1), 0.0) - 0.5 * d_via
                    if aperture > 0.0:
                        half_gap = min(max(0.0, hw - d_via), 0.5 * (aperture + wall_offset))
                        x_wall = corners[k][0]
                        for sign in (-1, 1):
                            edge = (x_wall, cy + sign * half_gap)
                            corner = (x_wall, cy + sign * hw)
                            raw_vias.extend(_sample_segment_vias(edge, corner, p_via))
                        continue
                raw_vias.extend(_sample_segment_vias(corners[k], corners[(k + 1) % 4], p_via))
        elif params.cavity_shape == "circular":
            r_c = 0.5 * w_siw
            n_ring = max(12, round((2.0 * math.pi * r_c) / max(p_via, 0.05)))
            ring_pts = [
                (cx + r_c * math.cos(2.0 * math.pi * k / n_ring), cy + r_c * math.sin(2.0 * math.pi * k / n_ring))
                for k in range(n_ring)
            ]
            r_p = r_c + pad_ext
            n_plate = max(24, n_ring)
            plate_pts = [
                (cx + r_p * math.cos(2.0 * math.pi * k / n_plate), cy + r_p * math.sin(2.0 * math.pi * k / n_plate))
                for k in range(n_plate)
            ]
            cavity_polys.append(tuple(plate_pts))
            raw_vias.extend(ring_pts)
        else:
            r_in = 0.5 * w_siw
            verts = _hexagon_vertices(cx, cy, r_in)
            cavity_polys.append(tuple(_hexagon_vertices(cx, cy, r_in + pad_ext)))
            for k in range(6):
                raw_vias.extend(_sample_segment_vias(verts[k], verts[(k + 1) % 6], p_via))

        # Keep explicit iris fence posts right at aperture edges for crisp window width control
        if idx_c == 0 and params.feed_type != "coax_probe" and not inline_rect:
            dy1 = 0.5 * w_io1 + 0.5 * d_via
            if params.cavity_shape == "circular":
                r_c = 0.5 * w_siw
                dy1 = min(dy1, 0.95 * r_c)
                dx1 = math.sqrt(max(0.0, r_c * r_c - dy1 * dy1))
                tx1 = cx + in_dir * dx1
            elif params.cavity_shape == "hexagonal":
                dy1 = min(dy1, (0.5 * w_siw) / math.sqrt(3.0))
                tx1 = p1_throat[0]
            else:
                tx1 = p1_throat[0]
            raw_vias.append((tx1, p1_throat[1] - dy1))
            raw_vias.append((tx1, p1_throat[1] + dy1))
        if idx_c == n - 1 and params.feed_type != "coax_probe" and not inline_rect:
            dy2 = 0.5 * w_io2 + 0.5 * d_via
            if params.cavity_shape == "circular":
                r_c = 0.5 * w_siw
                dy2 = min(dy2, 0.95 * r_c)
                dx2 = math.sqrt(max(0.0, r_c * r_c - dy2 * dy2))
                tx2 = cx + out_dir * dx2
            elif params.cavity_shape == "hexagonal":
                dy2 = min(dy2, (0.5 * w_siw) / math.sqrt(3.0))
                tx2 = p2_throat[0]
            else:
                tx2 = p2_throat[0]
            raw_vias.append((tx2, p2_throat[1] - dy2))
            raw_vias.append((tx2, p2_throat[1] + dy2))

    # Clip adjacent top copper cavity pads along shared via-wall midlines so zero coplanar Z-fighting occurs
    cavity_polys = _clip_adjacent_siw_cavity_pads(
        cavity_polys, params.cavities, params.cavity_shape, pad_ext
    )

    # Filter out vias inside any open iris/port window or inside an adjacent overlapping cavity's interior
    filtered_vias: list[tuple[float, float]] = []
    for vx, vy in raw_vias:
        if any(math.hypot(vx - ox, vy - oy) < r_open - 1e-4 for ox, oy, r_open in open_zones):
            continue
        if any(_point_inside_cavity_interior(vx, vy, cav, params.cavity_shape, 0.45 * d_via) for cav in params.cavities):
            continue
        filtered_vias.append((vx, vy))

    via_coords = _deduplicate_vias(filtered_vias, min_dist=0.72 * p_via)

    # 2. Build Top Copper SIW Plate + External Feed Transitions (Microstrip Taper / GCPW / Coax Probe)
    all_cav_xs = [pt[0] for poly in cavity_polys for pt in poly]
    all_cav_ys = [pt[1] for poly in cavity_polys for pt in poly]
    siw_x0, siw_x1 = min(all_cav_xs) - 0.85 * d_via, max(all_cav_xs) + 0.85 * d_via
    siw_y0, siw_y1 = min(all_cav_ys) - 0.85 * d_via, max(all_cav_ys) + 0.85 * d_via

    feed_polys: list[tuple[str, str, tuple[tuple[float, float], ...]]] = []
    port_specs: list[dict[str, float | str]] = []
    gcpw_stitch_vias: list[tuple[float, float]] = []
    probe_specs: list[dict[str, float]] = []

    if params.feed_type in ("microstrip_taper", "gcpw_taper"):
        fw = params.feed_width_mm
        fl = params.feed_length_mm
        tw = params.taper_width_mm
        tl = params.taper_length_mm
        # Pre-compute board X envelope across cavities + nominal port extensions so EVERY -x/+x feed
        # terminates 100% flush on x_board_min / x_board_max (even for staggered hexagonal folded_cq!).
        nom_port_xs: list[float] = []
        for throat, sgn in ((p1_throat, in_dir), (p2_throat, out_dir)):
            tx0, _ty = throat
            fl_min = max(fl, params.board_margin_mm + pad_ext - tl + 0.25)
            nom_port_xs.append(tx0 + sgn * (tl + fl_min))
        x_board_min = min([siw_x0 - params.board_margin_mm] + nom_port_xs)
        x_board_max = max([siw_x1 + params.board_margin_mm] + nom_port_xs)

        for p_idx, (throat, sgn) in enumerate(((p1_throat, in_dir), (p2_throat, out_dir)), start=1):
            tx0, ty = throat
            tx_taper_end = tx0 + sgn * tl
            tx_port_edge = x_board_min if sgn < 0 else x_board_max
            fl_eff = abs(tx_port_edge - tx_taper_end)
            cav_ref = c_in if p_idx == 1 else c_out
            r_in_ref = 0.5 * cav_ref[2]
            if (
                params.cavity_shape in ("rectangular", "hexagonal")
                and tl > pad_ext + 0.15
                and (
                    params.cavity_shape == "rectangular"
                    or 0.5 * tw <= (r_in_ref + pad_ext) / math.sqrt(3.0) + 1e-5
                )
            ):
                # Butt-join taper flush against the flat outer edge of the top cavity pad (zero coplanar overlap!)
                tx_in = tx0 + sgn * pad_ext
            elif params.cavity_shape == "circular":
                r_pad_c = r_in_ref + pad_ext
                chord_x = math.sqrt(max(0.0, r_pad_c * r_pad_c - (0.5 * tw) ** 2))
                tx_in = cav_ref[0] + sgn * chord_x
            else:
                in_ov = max(0.5 * d_via, 0.18 * (in_half_x if p_idx == 1 else out_half_x))
                tx_in = tx0 - sgn * in_ov
            # Linear taper trapezoid connecting SIW throat (width tw) to feed strip (width fw)
            taper_poly = (
                (tx_in, ty - 0.5 * tw),
                (tx_taper_end, ty - 0.5 * fw),
                (tx_taper_end, ty + 0.5 * fw),
                (tx_in, ty + 0.5 * tw),
            )
            feed_poly = (
                (tx_taper_end, ty - 0.5 * fw),
                (tx_port_edge, ty - 0.5 * fw),
                (tx_port_edge, ty + 0.5 * fw),
                (tx_taper_end, ty + 0.5 * fw),
            )
            feed_polys.append((f"port{p_idx}_taper", f"Port {p_idx} SIW Linear Taper (W={tw:.2f}->{fw:.2f} mm)", taper_poly))
            feed_polys.append((f"port{p_idx}_feed", f"Port {p_idx} Z0={params.z0_ohm:g} Ohm Feed (W={fw:.2f} mm)", feed_poly))
            port_specs.append(
                {
                    "id": f"port{p_idx}",
                    "side": "-x" if sgn < 0 else "+x",
                    "x_edge": tx_port_edge,
                    "y_center": ty,
                    "width_mm": fw,
                    "deembed_mm": fl_eff,
                }
            )
            if params.feed_type == "gcpw_taper":
                # Add symmetric GCPW coplanar ground islands & stitching vias alongside feed strip
                g_cpw = max(0.10, params.cpw_gap_mm)
                gnd_w = max(1.0, 2.2 * d_via)
                xa_f, xb_f = sorted((tx_taper_end, tx_port_edge))
                for s_y in (-1.0, 1.0):
                    y_in_g = ty + s_y * (0.5 * fw + g_cpw)
                    y_out_g = y_in_g + s_y * gnd_w
                    ya_g, yb_g = sorted((y_in_g, y_out_g))
                    feed_polys.append(
                        (
                            f"port{p_idx}_gcpw_gnd_{'p' if s_y > 0 else 'n'}",
                            f"Port {p_idx} GCPW Coplanar Ground",
                            ((xa_f, ya_g), (xb_f, ya_g), (xb_f, yb_g), (xa_f, yb_g)),
                        )
                    )
                    gcpw_stitch_vias.extend(
                        _sample_segment_vias(
                            (xa_f + 0.5 * d_via, 0.5 * (ya_g + yb_g)),
                            (xb_f - 0.5 * d_via, 0.5 * (ya_g + yb_g)),
                            p_via,
                        )
                    )
    else:
        x_board_min = siw_x0 - params.board_margin_mm
        x_board_max = siw_x1 + params.board_margin_mm
        # Coaxial vertical probe feeds with bottom-ground anti-pads & bottom -Z coaxial launch stubs
        r_p = 0.5 * params.probe_diameter_mm
        r_ap = 0.5 * params.antipad_diameter_mm
        coax_stub_len = max(1.0, 2.0 * sub_h)
        z_port_bot = round(-cu_t - coax_stub_len, 5)
        for p_idx, (cav, sgn) in enumerate(((c_in, in_dir), (c_out, out_dir)), start=1):
            half_x = 0.5 * (cav[3] if params.cavity_shape == "rectangular" else cav[2])
            px = cav[0] + sgn * max(0.15 * half_x, half_x - params.probe_inset_mm)
            py = cav[1]
            probe_specs.append(
                {
                    "port_index": p_idx,
                    "cx": px,
                    "cy": py,
                    "r_pin": r_p,
                    "r_antipad": r_ap,
                    "stub_len_mm": coax_stub_len,
                    "z_port_bottom_mm": z_port_bot,
                }
            )
            port_specs.append(
                {
                    "id": f"port{p_idx}",
                    "kind": "coax_probe",
                    "side": "-z",
                    "axis": "z",
                    "sign": -1.0,
                    "center_mm": [round(px, 5), round(py, 5), z_port_bot],
                    "pin_radius_mm": round(r_p, 5),
                    "diel_radius_mm": round(r_ap, 5),
                    "x_edge": px,
                    "y_center": py,
                    "width_mm": params.probe_diameter_mm,
                    "deembed_mm": round(coax_stub_len, 5),
                }
            )

    # Board envelope encompasses SIW plate, feeds & margins (x_board_min/max already flush with edge feeds!)
    feed_ys = [pt[1] for _, _, poly in feed_polys for pt in poly]
    y_board_min = min([siw_y0 - params.board_margin_mm] + [y - params.board_margin_mm for y in feed_ys])
    y_board_max = max([siw_y1 + params.board_margin_mm] + [y + params.board_margin_mm for y in feed_ys])

    parts: list[PartMesh3D] = []
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="ground_plane",
        name_prefix="SIW Bottom Copper Ground Plane",
        category="ground",
        material="copper",
        color="#b45309",
        axis="z",
        u_min=x_board_min,
        u_max=x_board_max,
        v_min=y_board_min,
        v_max=y_board_max,
        w_min=-cu_t,
        w_max=0.0,
        holes_uvr=tuple((float(pr["cx"]), float(pr["cy"]), float(pr["r_antipad"])) for pr in probe_specs),
        dxf_layer="OUTLINE",
        dxf_emit=False,
    )
    parts.append(
        _make_part(
            part_id="dielectric_substrate",
            name=f"SIW Substrate ({params.substrate_preset}, er={params.substrate_er:g}, h={sub_h:g} mm)",
            category="substrate",
            material=f"rogers_er_{params.substrate_er:g}",
            color="#0f766e",
            opacity=0.78,
            primitives=[
                BoxPrimitive3D(
                    x_board_min,
                    y_board_min,
                    0.0,
                    x_board_max,
                    y_board_max,
                    sub_h,
                    dxf_layer="OUTLINE",
                    dxf_emit=True,
                )
            ],
        )
    )

    # Top copper SIW cavity polygons (physically cut around any etched cross_slots so openings are real air gaps!)
    # Emit each cut convex sub-polygon as its own watertight PartMesh3D (no shared non-manifold seams).
    for idx_c, cpoly in enumerate(cavity_polys, start=1):
        cut_polys = _subtract_slots_from_convex_poly(cpoly, params.cross_slots) if params.cross_slots else [cpoly]
        for sub_idx, sub_poly in enumerate(cut_polys, start=1):
            pid_c = f"siw_cavity_top_{idx_c}" if len(cut_polys) == 1 else f"siw_cavity_top_{idx_c}_{sub_idx}"
            name_c = (
                f"SIW {params.cavity_shape.title()} Cavity {idx_c} Top Copper"
                if len(cut_polys) == 1
                else f"SIW {params.cavity_shape.title()} Cavity {idx_c} Top Copper (Sec {sub_idx})"
            )
            parts.append(
                _make_part(
                    part_id=pid_c,
                    name=name_c,
                    category="copper_trace",
                    material="copper",
                    color="#d97706",
                    cutaway_hide=True,
                    primitives=[
                        PolygonPrismPrimitive3D(
                            points_xy=sub_poly,
                            z_min=z_top0,
                            z_max=z_top1,
                            dxf_layer="COPPER_TOP",
                        )
                    ],
                )
            )

    # Top-metal feed tapers & Z0 strips
    for pid, pname, poly in feed_polys:
        is_port = pid.endswith("_feed")
        parts.append(
            _make_part(
                part_id=pid,
                name=pname,
                category="port" if is_port else "copper_trace",
                material="copper",
                color="#f59e0b" if is_port else "#d97706",
                primitives=[
                    PolygonPrismPrimitive3D(
                        points_xy=poly,
                        z_min=z_top0,
                        z_max=z_top1,
                        dxf_layer="PORTS" if is_port else "COPPER_TOP",
                    )
                ],
            )
        )

    # Top-metal capacitive cross-coupling slot visual air markers (zero overlap with cut copper, strictly material="air")
    used_slot_ids: set[str] = set()
    for idx_s, (sx, sy, sl, sw, sang) in enumerate(params.cross_slots, start=1):
        pair_ab: tuple[int, int] | None = None
        if idx_s - 1 < len(params.cross_slot_pairs):
            pa, pb = params.cross_slot_pairs[idx_s - 1]
            if 1 <= int(pa) < int(pb) <= n:
                pair_ab = (int(pa), int(pb))
        if pair_ab is None and n >= 2:
            scored_cavs: list[tuple[float, float, int]] = []
            for c_idx, (ccx, ccy, cw_s, cl_s) in enumerate(params.cavities, start=1):
                if params.cavity_shape == "rectangular":
                    dx_b = max(0.0, abs(sx - ccx) - 0.5 * cl_s)
                    dy_b = max(0.0, abs(sy - ccy) - 0.5 * cw_s)
                    d_edge = math.hypot(dx_b, dy_b)
                else:
                    d_edge = abs(math.hypot(sx - ccx, sy - ccy) - 0.5 * cw_s)
                scored_cavs.append((d_edge, math.hypot(sx - ccx, sy - ccy), c_idx))
            scored_cavs.sort()
            a_inf, b_inf = sorted((scored_cavs[0][2], scored_cavs[1][2]))
            pair_ab = (a_inf, b_inf)
        if pair_ab is not None:
            cand_id = f"siw_cross_slot_{pair_ab[0]}_{pair_ab[1]}"
            slot_pid = cand_id if cand_id not in used_slot_ids else f"{cand_id}_{idx_s}"
            slot_label = f"SIW Capacitive Cross-Coupling Slot {pair_ab[0]}-{pair_ab[1]} ({sl:.2f}x{sw:.2f} mm)"
        else:
            slot_pid = f"siw_cross_slot_{idx_s}"
            slot_label = f"SIW Capacitive Cross-Coupling Slot {idx_s} ({sl:.2f}x{sw:.2f} mm)"
        used_slot_ids.add(slot_pid)

        rad = math.radians(sang)
        ca, sa = math.cos(rad), math.sin(rad)
        hl, hw = 0.5 * sl, 0.5 * sw
        slot_pts = tuple(
            (sx + u * ca - v * sa, sy + u * sa + v * ca)
            for u, v in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))
        )
        parts.append(
            _make_part(
                part_id=slot_pid,
                name=slot_label,
                category="iris_wall",
                material="air",
                color="#38bdf8",
                opacity=0.35,
                primitives=[
                    PolygonPrismPrimitive3D(
                        points_xy=slot_pts,
                        z_min=z_top0,
                        z_max=z_top1,
                        dxf_layer="CAVITY_WALLS",
                    )
                ],
            )
        )

    # Coaxial probe pins + bottom -Z PTFE dielectric sleeves & outer copper coaxial barrels (if coax_probe)
    for pr in probe_specs:
        stub_len = float(pr.get("stub_len_mm", max(1.0, 2.0 * sub_h)))
        z_bot_stub = -cu_t - stub_len
        r_pin_pr = float(pr["r_pin"])
        r_ap_pr = max(r_pin_pr + 0.08, float(pr["r_antipad"]))
        r_out_pr = r_ap_pr + 0.30
        p_idx_pr = int(pr["port_index"])
        parts.append(
            _make_part(
                part_id=f"port{p_idx_pr}_coax_probe",
                name=f"Port {p_idx_pr} Coaxial Probe (D={2.0 * r_pin_pr:.2f} mm)",
                category="port",
                material="copper",
                color="#f59e0b",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(pr["cx"], pr["cy"], z_bot_stub),
                        axis="z",
                        length=sub_h + 2.0 * cu_t + stub_len,
                        radius=r_pin_pr,
                        segments=16,
                        dxf_layer="PORTS",
                        dxf_emit=True,
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"port{p_idx_pr}_coax_ptfe",
                name=f"Port {p_idx_pr} Coaxial PTFE Sleeve (OD={2.0 * r_ap_pr:.2f} mm)",
                category="substrate",
                material="ptfe",
                color="#f8fafc",
                opacity=0.82,
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(pr["cx"], pr["cy"], z_bot_stub),
                        axis="z",
                        length=stub_len + cu_t,
                        r_inner=r_pin_pr,
                        r_outer=r_ap_pr,
                        segments=20,
                        dxf_layer="PORTS",
                        dxf_emit=False,
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"port{p_idx_pr}_coax_barrel",
                name=f"Port {p_idx_pr} Coaxial Outer Barrel (ID={2.0 * r_ap_pr:.2f} mm)",
                category="port",
                material="copper",
                color="#b45309",
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(pr["cx"], pr["cy"], z_bot_stub),
                        axis="z",
                        length=stub_len,
                        r_inner=r_ap_pr,
                        r_outer=r_out_pr,
                        segments=20,
                        dxf_layer="PORTS",
                        dxf_emit=False,
                    )
                ],
            )
        )

    # Discrete copper metalized via fence (or skip discrete vias in fast equivalent_wall_mode)
    all_via_hits: list[tuple[float, float, float]] = []
    if not params.equivalent_wall_mode:
        combined_vias = _deduplicate_vias(via_coords + gcpw_stitch_vias, min_dist=0.65 * p_via)
        via_prims = []
        for vx, vy in combined_vias:
            all_via_hits.append((round(vx, 5), round(vy, 5), round(d_via, 5)))
            via_prims.append(
                CylinderPrimitive3D(
                    center_start=(vx, vy, -cu_t),
                    axis="z",
                    length=sub_h + 2.0 * cu_t,
                    radius=r_via,
                    segments=12,
                    dxf_layer="TUNING_SCREWS",
                    dxf_emit=True,
                )
            )
        if via_prims:
            parts.append(
                _make_part(
                    part_id="siw_via_fence",
                    name=f"SIW Metalized Via Fence ({len(via_prims)}x D={d_via:.2f}, p={p_via:.2f} mm)",
                    category="via",
                    material="copper",
                    color="#e5e7eb",
                    primitives=via_prims,
                )
            )

    # Emit 3D CPWG edge-launch ground pads, mmWave signal-pin tapers, and plated stitching vias
    if params.feed_type in ("microstrip_taper", "gcpw_taper"):
        base_rf_boxes_siw: list[tuple[float, float, float, float]] = []
        edge_launch_ports_siw: list[dict[str, Any]] = []
        for part in parts:
            if part.category not in ("copper_trace", "port"):
                continue
            for prim in part.primitives:
                bb = _prim_xy_bounds(prim)
                if bb is None:
                    continue
                base_rf_boxes_siw.append(bb)
                if part.category == "port":
                    px0, py0, px1, py1 = bb
                    touches_left = abs(px0 - x_board_min) <= 0.25
                    touches_right = abs(px1 - x_board_max) <= 0.25
                    if touches_left or touches_right:
                        edge_launch_ports_siw.append(
                            {
                                "part_id": part.id,
                                "side": "left" if touches_left else "right",
                                "x0": px0,
                                "x1": px1,
                                "yc": 0.5 * (py0 + py1),
                                "w": max(0.05, py1 - py0),
                                "len": max(0.1, px1 - px0),
                            }
                        )
        cpwg_vias_seed = (
            all_via_hits
            if all_via_hits
            else [(round(vx, 5), round(vy, 5), round(d_via, 5)) for vx, vy in (via_coords + gcpw_stitch_vias)]
        )
        cpwg_feat_siw = _collect_cpwg_launch_features(
            bx0=x_board_min,
            by0=y_board_min,
            bx1=x_board_max,
            by1=y_board_max,
            rf_boxes=base_rf_boxes_siw,
            edge_launch_ports=edge_launch_ports_siw,
            existing_vias=cpwg_vias_seed,
        )
        for idx_tp, (_port_ref, wing_neg, wing_pos) in enumerate(cpwg_feat_siw["taper_wing_pairs"], start=1):
            parts.append(
                _make_part(
                    part_id=f"cpwg_pin_taper_{idx_tp}",
                    name=f"CPWG Signal Pin Taper {idx_tp}",
                    category="copper_trace",
                    material="copper",
                    color="#f59e0b",
                    primitives=[
                        PolygonPrismPrimitive3D(points_xy=wing_neg, z_min=z_top0, z_max=z_top1, dxf_layer="COPPER_TOP"),
                        PolygonPrismPrimitive3D(points_xy=wing_pos, z_min=z_top0, z_max=z_top1, dxf_layer="COPPER_TOP"),
                    ],
                )
            )
        for idx_gp, gpoly in enumerate(cpwg_feat_siw["ground_polys"], start=1):
            parts.append(
                _make_part(
                    part_id=f"cpwg_gnd_pad_{idx_gp}",
                    name=f"CPWG Launch Ground Pad {idx_gp}",
                    category="copper_trace",
                    material="copper",
                    color="#b45309",
                    primitives=[
                        PolygonPrismPrimitive3D(points_xy=gpoly, z_min=z_top0, z_max=z_top1, dxf_layer="COPPER_TOP"),
                    ],
                )
            )
        if not params.equivalent_wall_mode:
            for idx_sv, (svx, svy, svd) in enumerate(cpwg_feat_siw["cpwg_vias"], start=1):
                parts.append(
                    _make_part(
                        part_id=f"cpwg_stitch_via_{idx_sv}",
                        name=f"CPWG Stitching Via {idx_sv} (D={svd:.2f} mm)",
                        category="via",
                        material="copper",
                        color="#e5e7eb",
                        primitives=[
                            CylinderPrimitive3D(
                                center_start=(svx, svy, -cu_t),
                                axis="z",
                                length=sub_h + 2.0 * cu_t,
                                radius=0.5 * svd,
                                segments=16,
                                dxf_layer="TUNING_SCREWS",
                                dxf_emit=True,
                            )
                        ],
                    )
                )

    bbox = _compute_model_bbox(parts)
    return Filter3DModel(
        filter_kind="siw_cavity",
        order=n,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "cavity_shape": params.cavity_shape,
            "layout": params.layout,
            "feed_type": params.feed_type,
            "equivalent_wall_mode": params.equivalent_wall_mode,
            "substrate_preset": params.substrate_preset,
            "substrate_er": params.substrate_er,
            "substrate_tan_d": params.substrate_tan_d,
            "substrate_height_mm": sub_h,
            "copper_thickness_mm": cu_t,
            "roughness_rq_um": params.roughness_rq_um,
            "z0_ohm": params.z0_ohm,
            "via_diameter_mm": d_via,
            "via_pitch_mm": p_via,
            "via_count": len(all_via_hits),
            "via_hits_xy_d_mm": all_via_hits,
            "cavities": [list(c) for c in params.cavities],
            "iris_apertures": [list(a) for a in params.iris_apertures],
            "cross_slots": [list(s) for s in params.cross_slots],
            "board_bounds_xy_mm": ((x_board_min, y_board_min), (x_board_max, y_board_max)),
            "port_specs": port_specs,
            "probe_specs": probe_specs,
            "feed_width_mm": params.feed_width_mm,
            "feed_length_mm": params.feed_length_mm,
            "taper_width_mm": params.taper_width_mm,
            "taper_length_mm": params.taper_length_mm,
            "cpw_gap_mm": params.cpw_gap_mm,
        },
    )
