"""Coaxial Cavity Mechanical Assembly Fasteners, Connector Flange Holes & RF Gasket Groove (P1-1).

Standalone, decoupled CAD/DXF/BOM generator for CNC coaxial metal cavities:
  1. Perimeter split-cover fastener array (M1.2 / M1.6 / M2 / M2.5 / M3 auto-sized to wall thickness
     with >= 0.35 mm thread ligament on both sides, flush-countersunk inside the cover plate so the
     machined housing envelope is preserved, respecting XY top-lid vs. ZX side-lid split planes and
     strictly clearing port bores and tuning screws).
  2. Connector bulkhead flange mounting holes (SMA 4-bolt, 2.92mm 2-bolt, 1.85mm 2-bolt) matched to
     ``feedthrough_preset``, resolved to the actual port wall side (-x/+x/-y/+y/-z), clamped to
     blind wall ligament (wall_t - 0.35 mm), and verified against outer walls & lid bolts.
  3. RF conductive gasket / step-lip perimeter groove enabled ONLY when inner metal strip between
     cavity wall and bolt major thread provides >= 0.35 mm ligament on both sides (zero bolt
     collision; rendered cleanly on CAVITY_WALLS, never HIDDEN).

Consumed cleanly via thin hooks in ``geometry_3d.py``, ``dxf_export.py``, and ``bom_export.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

# Metric fastener lookup: (nominal_dia_mm, label, tap_drill_mm, counterbore_d_mm, min_wall_mm)
# Every entry enforces min_wall_mm >= d_nom + 0.70 mm (>= 0.35 mm ligament on each side of thread).
_METRIC_LID_BOLTS: tuple[tuple[float, str, float, float, float], ...] = (
    (3.0, "M3", 2.50, 5.50, 3.70),
    (2.5, "M2.5", 2.05, 4.50, 3.20),
    (2.0, "M2", 1.60, 3.80, 2.70),
    (1.6, "M1.6", 1.25, 3.00, 2.30),
    (1.2, "M1.2", 0.95, 2.30, 1.90),
)


def _select_lid_bolt_spec(wall_t_mm: float) -> tuple[float, str, float, float] | None:
    """Pick the largest metric lid fastener keeping >= 0.35 mm metal wall on each side."""
    for d_nom, label, tap_d, cb_d, min_w in _METRIC_LID_BOLTS:
        if wall_t_mm >= min_w:
            return d_nom, label, tap_d, cb_d
    return None


def _select_flange_pattern(feedthrough_preset: str) -> dict[str, Any]:
    """Return standard RF connector flange bolt pattern specs."""
    p = str(feedthrough_preset or "").lower()
    if "185" in p or "020" in p:
        return {
            "style": "1.85mm_2bolt",
            "bolt_spec": "M2",
            "bolt_dia_mm": 2.0,
            "tap_drill_mm": 1.60,
            "offsets_uv_mm": ((0.0, -4.76), (0.0, +4.76)),  # 9.52 mm pitch
        }
    if "030" in p or "038" in p:
        return {
            "style": "2.92mm_2bolt",
            "bolt_spec": "M2",
            "bolt_dia_mm": 2.0,
            "tap_drill_mm": 1.60,
            "offsets_uv_mm": ((0.0, -6.10), (0.0, +6.10)),  # 12.20 mm pitch
        }
    return {
        "style": "sma_4bolt",
        "bolt_spec": "M2.5",
        "bolt_dia_mm": 2.5,
        "tap_drill_mm": 2.05,
        "offsets_uv_mm": ((-4.32, -4.32), (+4.32, -4.32), (+4.32, +4.32), (-4.32, +4.32)),  # 8.64 mm square
    }


def _segment_distance_3d(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    q0: tuple[float, float, float],
    q1: tuple[float, float, float],
) -> float:
    """Exact Euclidean distance between two 3D line segments [p0, p1] and [q0, q1]."""
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]
    wx, wy, wz = p0[0] - q0[0], p0[1] - q0[1], p0[2] - q0[2]
    a = ux * ux + uy * uy + uz * uz
    b = ux * vx + uy * vy + uz * vz
    c = vx * vx + vy * vy + vz * vz
    d = ux * wx + uy * wy + uz * wz
    e = vx * wx + vy * wy + vz * wz
    denom = a * c - b * b
    eps = 1e-12

    if a <= eps and c <= eps:
        return math.sqrt(wx * wx + wy * wy + wz * wz)
    if a <= eps:
        t = max(0.0, min(1.0, e / c))
        dx, dy, dz = wx - t * vx, wy - t * vy, wz - t * vz
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    if c <= eps:
        s = max(0.0, min(1.0, -d / a))
        dx, dy, dz = wx + s * ux, wy + s * uy, wz + s * uz
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    s_n, s_d = 0.0, denom
    t_n, t_d = 0.0, denom
    if denom < eps:
        s_n, s_d = 0.0, 1.0
        t_n, t_d = e, c
    else:
        s_n = b * e - c * d
        t_n = a * e - b * d
        if s_n < 0.0:
            s_n = 0.0
            t_n, t_d = e, c
        elif s_n > s_d:
            s_n = s_d
            t_n, t_d = e + b, c

    if t_n < 0.0:
        t_n = 0.0
        if -d < 0.0:
            s_n = 0.0
        elif -d > a:
            s_n = s_d
        else:
            s_n, s_d = -d, a
    elif t_n > t_d:
        t_n = t_d
        if (-d + b) < 0.0:
            s_n = 0.0
        elif (-d + b) > a:
            s_n = s_d
        else:
            s_n, s_d = -d + b, a

    sc = 0.0 if abs(s_n) < eps else s_n / s_d
    tc = 0.0 if abs(t_n) < eps else t_n / t_d
    dx = wx + sc * ux - tc * vx
    dy = wy + sc * uy - tc * vy
    dz = wz + sc * uz - tc * vz
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _hole_segment_3d(
    x: float, y: float, z: float, inward_dir: tuple[float, float, float], depth: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return 3D drill-bore centerline segment from entry point inward by ``depth``."""
    return (x, y, z), (x + inward_dir[0] * depth, y + inward_dir[1] * depth, z + inward_dir[2] * depth)


def _resolve_port_wall_side(
    px: float,
    py: float,
    pz: float,
    port_face: str,
    ox0: float,
    ox1: float,
    oy0: float,
    oy1: float,
    oz0: float,
) -> str:
    """Identify the exact outer wall side (-x/+x/-y/+y/-z) hosting a port."""
    if port_face == "bottom_floor":
        return "-z"
    if port_face == "side_wall":
        return "-y" if abs(py - oy0) <= abs(py - oy1) else "+y"
    return "-x" if abs(px - ox0) <= abs(px - ox1) else "+x"


def _point_in_poly_2d(px: float, py: float, poly: Sequence[tuple[float, float]]) -> bool:
    """Return True if (px, py) lies strictly inside or within 1e-7 of simple polygon ``poly``."""
    inside = False
    m = len(poly)
    for i in range(m):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % m]
        if ((y0 > py) != (y1 > py)) and (px < (x1 - x0) * (py - y0) / (y1 - y0) + x0):
            inside = not inside
    return inside


def _dist_point_to_poly_edges_2d(px: float, py: float, poly: Sequence[tuple[float, float]]) -> float:
    """Minimum Euclidean distance from (px, py) to all boundary edges of ``poly``."""
    best = math.inf
    m = len(poly)
    for i in range(m):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % m]
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        if l2 <= 1e-12:
            d = math.hypot(px - x0, py - y0)
        else:
            t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
            d = math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
        if d < best:
            best = d
    return best


def _dist_point_to_aabb_2d(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    """Distance from (px, py) to axis-aligned 2D box (x0, y0, x1, y1); 0.0 if inside."""
    dx = max(0.0, box[0] - px, px - box[2])
    dy = max(0.0, box[1] - py, py - box[3])
    return math.hypot(dx, dy)


def _inset_ccw_ortho_polygon(
    poly: Sequence[tuple[float, float]],
    *,
    ox0: float,
    ox1: float,
    t_x_in: float,
    t_x_out: float,
    t_y_neg: float,
    t_y_pos: float,
    t_side: float,
    wall_fraction: float | None = 0.5,
    wall_minus_offset: float | None = None,
) -> list[tuple[float, float]]:
    """Inset every edge of a CCW orthogonal outer polygon inward into its perimeter wall."""
    m = len(poly)
    lines: list[tuple[str, float]] = []
    for i in range(m):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % m]
        if abs(y1 - y0) <= 1e-6:
            out_neg_y = x1 > x0
            t_e = t_y_neg if out_neg_y else t_y_pos
            d_in = (t_e - wall_minus_offset) if wall_minus_offset is not None else ((wall_fraction or 0.5) * t_e)
            lines.append(("h", (y0 + d_in) if out_neg_y else (y0 - d_in)))
        else:
            out_pos_x = y1 > y0
            if out_pos_x:
                t_e = t_x_out if abs(x0 - ox1) < 1e-4 else t_side
                d_in = (t_e - wall_minus_offset) if wall_minus_offset is not None else ((wall_fraction or 0.5) * t_e)
                lines.append(("v", x0 - d_in))
            else:
                t_e = t_x_in if abs(x0 - ox0) < 1e-4 else t_side
                d_in = (t_e - wall_minus_offset) if wall_minus_offset is not None else ((wall_fraction or 0.5) * t_e)
                lines.append(("v", x0 + d_in))

    out_pts: list[tuple[float, float]] = []
    for i in range(m):
        k_prev, v_prev = lines[(i - 1) % m]
        k_cur, v_cur = lines[i]
        if k_prev == "h" and k_cur == "v":
            out_pts.append((v_cur, v_prev))
        elif k_prev == "v" and k_cur == "h":
            out_pts.append((v_prev, v_cur))
        else:
            out_pts.append(poly[i])
    return out_pts


def build_coax_fastener_plan(
    *,
    outer_bounds_xy: tuple[tuple[float, float], tuple[float, float]],
    cavity_height_mm: float,
    walls: dict[str, float],
    split_plane: str = "XY",
    split_side: str = "+z",
    feedthrough_preset: str = "bead_038",
    port_face: str = "end_wall",
    port_centers_xyz: list[tuple[float, float, float]] | None = None,
    port_bore_radius_mm: float = 1.25,
    tuning_screw_xy: list[tuple[float, float, float]] | None = None,
    cavity_centers_xy: list[tuple[float, float]] | None = None,
    outer_polygon_xy: Sequence[tuple[float, float]] | None = None,
    inner_void_boxes_xy: Sequence[tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """Compute non-colliding perimeter lid bolts, connector flange holes, and RF gasket groove."""
    (ox0, oy0), (ox1, oy1) = outer_bounds_xy
    t_x_in = float(walls.get("t_x_in", 2.0))
    t_x_out = float(walls.get("t_x_out", 2.0))
    t_y_neg = float(walls.get("t_y_neg", 2.0))
    t_y_pos = float(walls.get("t_y_pos", 2.0))
    t_side = float(walls.get("t_side", min(t_y_neg, t_y_pos)))
    t_z_bot = float(walls.get("t_z_bot", 2.0))
    t_z_top = float(walls.get("t_z_top", 2.0))

    oz0 = -t_z_bot
    oz1 = float(cavity_height_mm) + t_z_top
    ix0, ix1 = ox0 + t_x_in, ox1 - t_x_out
    iy0, iy1 = oy0 + t_y_neg, oy1 - t_y_pos

    has_stepped_poly = bool(outer_polygon_xy and len(outer_polygon_xy) >= 6)
    stepped_poly = tuple((float(p[0]), float(p[1])) for p in outer_polygon_xy) if has_stepped_poly else ()  # type: ignore[union-attr]
    void_boxes = tuple(inner_void_boxes_xy or ())

    min_perim_wall = (
        (
            min(t_x_in, t_x_out, t_y_neg, t_y_pos, t_side)
            if has_stepped_poly
            else min(t_x_in, t_x_out, t_y_neg, t_y_pos)
        )
        if split_plane == "XY"
        else min(t_x_in, t_x_out, t_z_bot, t_z_top)
    )
    t_cover_axis = (
        (t_z_top if split_side == "+z" else t_z_bot)
        if split_plane == "XY"
        else (t_y_neg if split_side == "-y" else t_y_pos)
    )
    bolt_choice = _select_lid_bolt_spec(min_perim_wall)
    lid_bolts: list[dict[str, Any]] = []
    warnings: list[str] = []

    ports_list = list(port_centers_xyz or [])
    if not ports_list:
        ym = 0.5 * (iy0 + iy1)
        xm_in = (cavity_centers_xy[0][0] if cavity_centers_xy else 0.5 * (ix0 + ix1))
        xm_out = (cavity_centers_xy[-1][0] if cavity_centers_xy else 0.5 * (ix0 + ix1))
        zm = 0.45 * float(cavity_height_mm)
        if port_face == "side_wall":
            ports_list = [(xm_in, oy0, zm), (xm_out, oy0, zm)]
        elif port_face == "bottom_floor":
            ports_list = [(xm_in, ym, oz0), (xm_out, ym, oz0)]
        else:
            ports_list = [(ox0, ym, zm), (ox1, ym, zm)]

    r_port_clr = max(0.8, float(port_bore_radius_mm))
    screws = list(tuning_screw_xy or [])

    if bolt_choice is None:
        warnings.append(
            f"外壳周圈壁厚仅 {min_perim_wall:.2f} mm (< 1.90 mm)，跳过周圈盖板螺孔布置以保证 ≥0.35 mm 单侧壁厚余量。"
        )
    else:
        d_nom, b_lbl, tap_d, cb_d = bolt_choice
        # Clamp head/counterbore radius strictly inside outer perimeter wall
        head_r_safe = min(0.75 * d_nom, max(0.5 * d_nom, 0.5 * min_perim_wall - 0.12))
        head_h_safe = min(max(0.45, 0.65 * t_cover_axis), 0.65 * d_nom)
        max_pitch = max(7.0, min(16.0, 0.45 * max(ox1 - ox0, oy1 - oy0)))
        port_clear_dist = r_port_clr + 0.5 * d_nom + 0.50

        if split_plane == "XY" and has_stepped_poly:
            z_entry = oz1 if split_side == "+z" else oz0
            cl_poly = _inset_ccw_ortho_polygon(
                stepped_poly,
                ox0=ox0,
                ox1=ox1,
                t_x_in=t_x_in,
                t_x_out=t_x_out,
                t_y_neg=t_y_neg,
                t_y_pos=t_y_pos,
                t_side=t_side,
                wall_fraction=0.5,
            )
            cand_xy: list[tuple[float, float]] = []
            m_cl = len(cl_poly)
            for idx_e in range(m_cl):
                xa, ya = cl_poly[idx_e]
                xb, yb = cl_poly[(idx_e + 1) % m_cl]
                seg_len = math.hypot(xb - xa, yb - ya)
                if seg_len <= 1e-6:
                    continue
                n_sub = max(1, int(math.ceil(seg_len / max_pitch)))
                for s_i in range(n_sub):
                    frac = s_i / n_sub
                    cand_xy.append((xa + (xb - xa) * frac, ya + (yb - ya) * frac))

            lig_guard = 0.5 * d_nom + 0.30
            min_bolt_sep = max(2.2 * d_nom, 0.38 * max_pitch)
            accepted_xy: list[tuple[float, float]] = []
            idx_b = 0
            for bx, by in cand_xy:
                if not _point_in_poly_2d(bx, by, stepped_poly):
                    continue
                if _dist_point_to_poly_edges_2d(bx, by, stepped_poly) < lig_guard - 1e-6:
                    continue
                if any(_dist_point_to_aabb_2d(bx, by, vb) < lig_guard - 1e-6 for vb in void_boxes):
                    continue
                if any(math.hypot(bx - ax_p, by - ay_p) < min_bolt_sep for ax_p, ay_p in accepted_xy):
                    continue
                too_close = False
                for px, py, _ in ports_list:
                    w_side = _resolve_port_wall_side(px, py, 0.0, port_face, ox0, ox1, oy0, oy1, oz0)
                    if w_side in ("-x", "+x"):
                        w_t_p = t_x_in if w_side == "-x" else t_x_out
                        if abs(bx - px) <= w_t_p + 0.5 * d_nom and abs(by - py) < port_clear_dist:
                            too_close = True
                            break
                    elif w_side in ("-y", "+y"):
                        w_t_p = t_y_neg if w_side == "-y" else t_y_pos
                        if abs(by - py) <= w_t_p + 0.5 * d_nom and abs(bx - px) < port_clear_dist:
                            too_close = True
                            break
                    else:
                        if math.hypot(bx - px, by - py) < port_clear_dist:
                            too_close = True
                            break
                if too_close:
                    continue
                for sx, sy, sr in screws:
                    if math.hypot(bx - sx, by - sy) < sr + 0.5 * d_nom + 0.40:
                        too_close = True
                        break
                if too_close:
                    continue
                accepted_xy.append((bx, by))
                idx_b += 1
                lid_bolts.append(
                    {
                        "id": f"lid_bolt_{idx_b}",
                        "spec": b_lbl,
                        "diameter_mm": d_nom,
                        "tap_drill_mm": tap_d,
                        "counterbore_mm": round(2.0 * head_r_safe, 3),
                        "head_radius_mm": round(head_r_safe, 3),
                        "head_height_mm": round(head_h_safe, 3),
                        "axis": "z",
                        "face": split_side,
                        "x_mm": round(bx, 3),
                        "y_mm": round(by, 3),
                        "z_mm": round(z_entry, 3),
                        "thread_depth_mm": round(min(3.5 * d_nom, max(2.0, 0.75 * cavity_height_mm)), 2),
                    }
                )
        elif split_plane == "XY":
            x_l = ox0 + 0.5 * t_x_in
            x_r = ox1 - 0.5 * t_x_out
            y_b = oy0 + 0.5 * t_y_neg
            y_t = oy1 - 0.5 * t_y_pos
            z_entry = oz1 if split_side == "+z" else oz0
            nx = max(2, int(math.ceil((x_r - x_l) / max_pitch)) + 1)
            ny = max(2, int(math.ceil((y_t - y_b) / max_pitch)) + 1)
            xs = [x_l + (x_r - x_l) * k / (nx - 1) for k in range(nx)]
            ys = [y_b + (y_t - y_b) * k / (ny - 1) for k in range(ny)]

            cand_xy: list[tuple[float, float]] = []
            for x in xs:
                cand_xy.append((x, y_b))
                cand_xy.append((x, y_t))
            for y in ys[1:-1]:
                cand_xy.append((x_l, y))
                cand_xy.append((x_r, y))

            idx_b = 0
            for bx, by in cand_xy:
                too_close = False
                for px, py, _ in ports_list:
                    # End-wall port spans wall thickness along X; side-wall along Y; bottom along Z
                    w_side = _resolve_port_wall_side(px, py, 0.0, port_face, ox0, ox1, oy0, oy1, oz0)
                    if w_side in ("-x", "+x"):
                        on_same_wall = (w_side == "-x" and abs(bx - x_l) < 1e-3) or (
                            w_side == "+x" and abs(bx - x_r) < 1e-3
                        )
                        if on_same_wall and abs(by - py) < port_clear_dist:
                            too_close = True
                            break
                    elif w_side in ("-y", "+y"):
                        on_same_wall = (w_side == "-y" and abs(by - y_b) < 1e-3) or (
                            w_side == "+y" and abs(by - y_t) < 1e-3
                        )
                        if on_same_wall and abs(bx - px) < port_clear_dist:
                            too_close = True
                            break
                    else:
                        if math.hypot(bx - px, by - py) < port_clear_dist:
                            too_close = True
                            break
                if too_close:
                    continue
                for sx, sy, sr in screws:
                    if math.hypot(bx - sx, by - sy) < sr + 0.5 * d_nom + 0.40:
                        too_close = True
                        break
                if too_close:
                    continue
                idx_b += 1
                lid_bolts.append(
                    {
                        "id": f"lid_bolt_{idx_b}",
                        "spec": b_lbl,
                        "diameter_mm": d_nom,
                        "tap_drill_mm": tap_d,
                        "counterbore_mm": round(2.0 * head_r_safe, 3),
                        "head_radius_mm": round(head_r_safe, 3),
                        "head_height_mm": round(head_h_safe, 3),
                        "axis": "z",
                        "face": split_side,
                        "x_mm": round(bx, 3),
                        "y_mm": round(by, 3),
                        "z_mm": round(z_entry, 3),
                        "thread_depth_mm": round(min(3.5 * d_nom, max(2.0, 0.75 * cavity_height_mm)), 2),
                    }
                )
        else:
            # ZX side-lid split: bolts enter along Y from split_side (-y or +y) along perimeter walls
            x_l = ox0 + 0.5 * t_x_in
            x_r = ox1 - 0.5 * t_x_out
            z_b = oz0 + 0.5 * t_z_bot
            z_t = oz1 - 0.5 * t_z_top
            y_entry = oy0 if split_side == "-y" else oy1
            nx = max(2, int(math.ceil((x_r - x_l) / max_pitch)) + 1)
            nz = max(2, int(math.ceil((z_t - z_b) / max_pitch)) + 1)
            xs = [x_l + (x_r - x_l) * k / (nx - 1) for k in range(nx)]
            zs = [z_b + (z_t - z_b) * k / (nz - 1) for k in range(nz)]

            cand_xz: list[tuple[float, float]] = []
            for x in xs:
                cand_xz.append((x, z_b))
                cand_xz.append((x, z_t))
            for z in zs[1:-1]:
                cand_xz.append((x_l, z))
                cand_xz.append((x_r, z))

            idx_b = 0
            for bx, bz in cand_xz:
                too_close = False
                for px, py, pz in ports_list:
                    w_side = _resolve_port_wall_side(px, py, pz, port_face, ox0, ox1, oy0, oy1, oz0)
                    if w_side in ("-x", "+x"):
                        on_same_wall = (w_side == "-x" and abs(bx - x_l) < 1e-3) or (
                            w_side == "+x" and abs(bx - x_r) < 1e-3
                        )
                        if on_same_wall and abs(bz - pz) < port_clear_dist:
                            too_close = True
                            break
                    elif w_side in ("-y", "+y"):
                        if math.hypot(bx - px, bz - pz) < port_clear_dist:
                            too_close = True
                            break
                    else:
                        if abs(bz - z_b) < 1e-3 and abs(bx - px) < port_clear_dist:
                            too_close = True
                            break
                if too_close:
                    continue
                for sx, _, sr in screws:
                    # Top/bottom wall bolts along Y must clear vertical tuning screws on the same X
                    if (abs(bz - z_t) < 1e-3 or abs(bz - z_b) < 1e-3) and abs(bx - sx) < sr + 0.5 * d_nom + 0.40:
                        too_close = True
                        break
                if too_close:
                    continue
                idx_b += 1
                lid_bolts.append(
                    {
                        "id": f"lid_bolt_{idx_b}",
                        "spec": b_lbl,
                        "diameter_mm": d_nom,
                        "tap_drill_mm": tap_d,
                        "counterbore_mm": round(2.0 * head_r_safe, 3),
                        "head_radius_mm": round(head_r_safe, 3),
                        "head_height_mm": round(head_h_safe, 3),
                        "axis": "y",
                        "face": split_side,
                        "x_mm": round(bx, 3),
                        "y_mm": round(y_entry, 3),
                        "z_mm": round(bz, 3),
                        "thread_depth_mm": round(min(3.5 * d_nom, max(2.0, 0.75 * (oy1 - oy0))), 2),
                    }
                )

    # 2. Connector Flange Mounting Holes (resolved to exact wall side & clamped to blind wall ligament)
    flange_pat = _select_flange_pattern(feedthrough_preset)
    flange_holes: list[dict[str, Any]] = []
    wall_t_map = {"-x": t_x_in, "+x": t_x_out, "-y": t_y_neg, "+y": t_y_pos, "-z": t_z_bot}

    for p_idx, (px, py, pz) in enumerate(ports_list, start=1):
        d_f = float(flange_pat["bolt_dia_mm"])
        td_f = float(flange_pat["tap_drill_mm"])
        f_lbl = str(flange_pat["bolt_spec"])
        margin = 0.5 * d_f + 0.35
        w_side = _resolve_port_wall_side(px, py, pz, port_face, ox0, ox1, oy0, oy1, oz0)
        wall_t = wall_t_map[w_side]
        if wall_t < 1.60:
            warnings.append(
                f"端口 {p_idx} 所在外壁 ({w_side}) 厚度仅 {wall_t:.2f} mm (< 1.60 mm)，跳过法兰盲孔以防穿透腔体。"
            )
            continue
        t_depth = round(min(4.0, max(1.0, wall_t - 0.35)), 2)

        for h_idx, (du, dv) in enumerate(flange_pat["offsets_uv_mm"], start=1):
            if w_side in ("-x", "+x"):
                hx = px if has_stepped_poly else (ox0 if w_side == "-x" else ox1)
                hy, hz = py + du, pz + dv
                if not ((oy0 + margin <= hy <= oy1 - margin) and (oz0 + margin <= hz <= oz1 - margin)):
                    continue
                if has_stepped_poly:
                    probe_x = hx + (0.5 * wall_t if w_side == "-x" else -0.5 * wall_t)
                    if not (
                        _point_in_poly_2d(probe_x, hy - margin, stepped_poly)
                        and _point_in_poly_2d(probe_x, hy + margin, stepped_poly)
                    ):
                        continue
                ax_f = "x"
            elif w_side in ("-y", "+y"):
                hy = py if has_stepped_poly else (oy0 if w_side == "-y" else oy1)
                hx, hz = px + du, pz + dv
                if not ((ox0 + margin <= hx <= ox1 - margin) and (oz0 + margin <= hz <= oz1 - margin)):
                    continue
                if has_stepped_poly:
                    probe_y = hy + (0.5 * wall_t if w_side == "-y" else -0.5 * wall_t)
                    if not (
                        _point_in_poly_2d(hx - margin, probe_y, stepped_poly)
                        and _point_in_poly_2d(hx + margin, probe_y, stepped_poly)
                    ):
                        continue
                ax_f = "y"
            else:
                hz = oz0
                hx, hy = px + du, py + dv
                if not ((ox0 + margin <= hx <= ox1 - margin) and (oy0 + margin <= hy <= oy1 - margin)):
                    continue
                if has_stepped_poly and not (
                    _point_in_poly_2d(hx, hy, stepped_poly)
                    and _dist_point_to_poly_edges_2d(hx, hy, stepped_poly) >= margin - 1e-6
                ):
                    continue
                ax_f = "z"

            # General exact 3D segment-to-segment clearance check against ALL lid bolts (XY and ZX splits!)
            f_dir_map = {
                "-x": (1.0, 0.0, 0.0),
                "+x": (-1.0, 0.0, 0.0),
                "-y": (0.0, 1.0, 0.0),
                "+y": (0.0, -1.0, 0.0),
                "-z": (0.0, 0.0, 1.0),
            }
            lb_dir_map = {
                "+z": (0.0, 0.0, -1.0),
                "-z": (0.0, 0.0, 1.0),
                "-y": (0.0, 1.0, 0.0),
                "+y": (0.0, -1.0, 0.0),
                "-x": (1.0, 0.0, 0.0),
                "+x": (-1.0, 0.0, 0.0),
            }
            p0_f, p1_f = _hole_segment_3d(hx, hy, hz, f_dir_map[w_side], t_depth)
            collides_lid = False
            for lb in lid_bolts:
                lb_r = 0.5 * float(lb["diameter_mm"])
                min_sep = lb_r + 0.5 * d_f + 0.35
                lb_face = str(lb.get("face", "+z"))
                lb_depth = t_cover_axis + float(lb["thread_depth_mm"])
                q0_lb, q1_lb = _hole_segment_3d(
                    float(lb["x_mm"]),
                    float(lb["y_mm"]),
                    float(lb["z_mm"]),
                    lb_dir_map.get(lb_face, (0.0, 0.0, -1.0)),
                    lb_depth,
                )
                if _segment_distance_3d(p0_f, p1_f, q0_lb, q1_lb) < min_sep:
                    collides_lid = True
                    break
            if collides_lid:
                continue

            flange_holes.append(
                {
                    "id": f"port{p_idx}_flange_{h_idx}",
                    "port": p_idx,
                    "wall_side": w_side,
                    "style": flange_pat["style"],
                    "spec": f_lbl,
                    "diameter_mm": d_f,
                    "tap_drill_mm": td_f,
                    "axis": ax_f,
                    "x_mm": round(hx, 3),
                    "y_mm": round(hy, 3),
                    "z_mm": round(hz, 3),
                    "thread_depth_mm": t_depth,
                }
            )

    # 3. RF Conductive Gasket / Step-Lip Groove
    # Enabled ONLY when inner wall strip between cavity wall and bolt major thread >= g_w + 0.70 mm
    # (>= 0.35 mm ligament to cavity inner edge AND >= 0.35 mm ligament to bolt thread edge).
    gasket_groove: dict[str, Any] | None = None
    if split_plane == "XY":
        d_bolt_eff = float(bolt_choice[0]) if bolt_choice is not None else 0.0
        avail_in = 0.5 * (min_perim_wall - d_bolt_eff)
        g_w = 0.60
        if avail_in >= g_w + 0.70:
            # Floor to 0.01 mm so ligament_to_bolt_mm is strictly >= 0.350 mm for all wall thicknesses
            g_w = math.floor(min(1.00, max(0.60, avail_in - 0.70)) * 100.0) / 100.0
            g_d = round(min(0.80, 0.55 * g_w), 2)
            # Place groove strictly inside [ix0 - 0.35 - g_w, ix0 - 0.35] (zero cavity/bolt collision)
            lig_in = 0.35
            g_in_off = lig_in
            g_out_off = lig_in + g_w
            g_mid_off = lig_in + 0.5 * g_w
            gasket_groove = {
                "enabled": True,
                "plane": "XY",
                "x_min_mm": round(ix0 - g_mid_off, 3),
                "x_max_mm": round(ix1 + g_mid_off, 3),
                "y_min_mm": round(iy0 - g_mid_off, 3),
                "y_max_mm": round(iy1 + g_mid_off, 3),
                "inner_rect_xy": (
                    round(ix0 - g_in_off, 3),
                    round(iy0 - g_in_off, 3),
                    round(ix1 + g_in_off, 3),
                    round(iy1 + g_in_off, 3),
                ),
                "outer_rect_xy": (
                    round(ix0 - g_out_off, 3),
                    round(iy0 - g_out_off, 3),
                    round(ix1 + g_out_off, 3),
                    round(iy1 + g_out_off, 3),
                ),
                "width_mm": g_w,
                "depth_mm": g_d,
                "ligament_to_cavity_mm": lig_in,
                "ligament_to_bolt_mm": round(avail_in - g_out_off, 3),
                "note": f"导电橡胶/金属簧片密封止口槽 ({g_w:.2f}×{g_d:.2f} mm，内外壁安全余量 ≥0.35 mm)",
            }
            if has_stepped_poly:
                g_in_poly = _inset_ccw_ortho_polygon(
                    stepped_poly,
                    ox0=ox0,
                    ox1=ox1,
                    t_x_in=t_x_in,
                    t_x_out=t_x_out,
                    t_y_neg=t_y_neg,
                    t_y_pos=t_y_pos,
                    t_side=t_side,
                    wall_fraction=None,
                    wall_minus_offset=g_in_off,
                )
                g_out_poly = _inset_ccw_ortho_polygon(
                    stepped_poly,
                    ox0=ox0,
                    ox1=ox1,
                    t_x_in=t_x_in,
                    t_x_out=t_x_out,
                    t_y_neg=t_y_neg,
                    t_y_pos=t_y_pos,
                    t_side=t_side,
                    wall_fraction=None,
                    wall_minus_offset=g_out_off,
                )
                gasket_groove["inner_poly_xy"] = tuple((round(x, 3), round(y, 3)) for x, y in g_in_poly)
                gasket_groove["outer_poly_xy"] = tuple((round(x, 3), round(y, 3)) for x, y in g_out_poly)

    return {
        "split_plane": split_plane,
        "split_side": split_side,
        "lid_bolt_spec": bolt_choice[1] if bolt_choice else None,
        "lid_bolt_count": len(lid_bolts),
        "lid_bolts": lid_bolts,
        "flange_style": flange_pat["style"],
        "flange_hole_count": len(flange_holes),
        "flange_holes": flange_holes,
        "gasket_groove": gasket_groove,
        "warnings": warnings,
    }


def build_coax_fastener_3d_parts(fasteners: dict[str, Any] | None) -> list[Any]:
    """Build realistic socket/button cap bolt heads seated flush on the cover outer surface."""
    if not isinstance(fasteners, dict):
        return []
    from bridge_em.geometry_3d import CylinderPrimitive3D, _make_part

    out_parts: list[Any] = []
    for b in fasteners.get("lid_bolts") or ():
        axis = str(b.get("axis", "z"))
        face = str(b.get("face", "+z"))
        bx, by, bz = float(b["x_mm"]), float(b["y_mm"]), float(b["z_mm"])
        d_nom = float(b["diameter_mm"])
        head_r = float(b.get("head_radius_mm") or (0.65 * d_nom))
        # Seat realistic cap head flush directly on cover outer face (zero 2 um air gap, zero z-fighting shimmer,
        # and zero solid-solid penetration into housing_lid_*).
        head_h = max(0.35, float(b.get("head_height_mm") or (0.55 * d_nom)))
        if axis == "z":
            z0 = bz if face == "+z" else (bz - head_h)
            c_start = (bx, by, z0)
        elif axis == "y":
            y0 = by if face == "+y" else (by - head_h)
            c_start = (bx, y0, bz)
        else:
            x0 = bx if face == "+x" else (bx - head_h)
            c_start = (x0, by, bz)
        out_parts.append(
            _make_part(
                part_id=str(b["id"]),
                name=f"Lid Fastener {b['spec']} ({b['id']})",
                category="fastener",
                material="steel",
                color="#94a3b8",
                cutaway_hide=True,
                primitives=[
                    CylinderPrimitive3D(
                        center_start=c_start,
                        axis=axis,  # type: ignore[arg-type]
                        length=head_h,
                        radius=head_r,
                        segments=16,
                        dxf_layer="TUNING_SCREWS",
                        dxf_emit=False,
                    )
                ],
            )
        )
    return out_parts


def emit_coax_fasteners_dxf_plan(canvas: Any, fasteners: dict[str, Any] | None) -> None:
    """Draw XY perimeter lid bolt circles & optional RF gasket groove cleanly onto a ``_DxfCanvas``."""
    if not isinstance(fasteners, dict):
        return
    for b in fasteners.get("lid_bolts") or ():
        if str(b.get("axis")) != "z":
            continue
        bx = float(b["x_mm"])
        by = float(b["y_mm"])
        r_nom = 0.5 * float(b["diameter_mm"])
        r_tap = 0.5 * float(b["tap_drill_mm"])
        # Match GB/T 4459.1 internal thread convention used by _emit_gb_threaded_holes_top
        canvas.circle("TUNING_SCREWS", bx, by, r_tap)
        canvas.arc("THREAD_MINOR", bx, by, r_nom, 90.0, 360.0)
        # Keep crosshairs compact inside the perimeter wall so they never cross callout text
        c_ext = 1.10 * r_nom
        canvas.line("CENTERLINES", bx - c_ext, by, bx + c_ext, by)
        canvas.line("CENTERLINES", bx, by - c_ext, bx, by + c_ext)

    gg = fasteners.get("gasket_groove")
    if isinstance(gg, dict) and gg.get("enabled") and gg.get("plane") == "XY":
        # Emit explicit inner & outer groove channel walls on CAVITY_WALLS (never HIDDEN!)
        in_poly = gg.get("inner_poly_xy")
        out_poly = gg.get("outer_poly_xy")
        in_r = gg.get("inner_rect_xy")
        out_r = gg.get("outer_rect_xy")
        if in_poly and out_poly:
            canvas.closed_polyline("CAVITY_WALLS", tuple((float(p[0]), float(p[1])) for p in in_poly))
            canvas.closed_polyline("CAVITY_WALLS", tuple((float(p[0]), float(p[1])) for p in out_poly))
        elif in_r and out_r:
            canvas.rect("CAVITY_WALLS", float(in_r[0]), float(in_r[1]), float(in_r[2]), float(in_r[3]))
            canvas.rect("CAVITY_WALLS", float(out_r[0]), float(out_r[1]), float(out_r[2]), float(out_r[3]))
        else:
            canvas.rect(
                "CAVITY_WALLS",
                float(gg["x_min_mm"]),
                float(gg["y_min_mm"]),
                float(gg["x_max_mm"]),
                float(gg["y_max_mm"]),
            )


def format_fasteners_bom_markdown(fasteners: dict[str, Any] | None) -> list[str]:
    """Return Markdown BOM rows summarizing lid bolts, connector flange holes, and RF gasket groove."""
    if not isinstance(fasteners, dict):
        return []
    lines = ["", "## 机械紧固螺孔、连接器法兰孔与射频密封止口 (P1-1)", ""]
    lines.append("| 装配特征 | 规格 | 数量 | 底孔径 (mm) | 安装面 / 说明 |")
    lines.append("|:---|:---|---:|---:|:---|")
    lb_cnt = int(fasteners.get("lid_bolt_count", 0))
    if lb_cnt > 0:
        b0 = fasteners["lid_bolts"][0]
        lines.append(
            f"| 盖板周圈紧固螺孔 | {b0['spec']} 沉头内六角 | {lb_cnt} | Ø{b0['tap_drill_mm']:.2f} | "
            f"{fasteners['split_plane']} 剖分面 ({fasteners['split_side']})，均布避让端口 |"
        )
    fh_cnt = int(fasteners.get("flange_hole_count", 0))
    if fh_cnt > 0:
        f0 = fasteners["flange_holes"][0]
        lines.append(
            f"| 连接器法兰安装孔 | {f0['spec']} ({fasteners['flange_style']}) | {fh_cnt} | Ø{f0['tap_drill_mm']:.2f} | "
            f"端口外壁螺纹盲孔，深 {f0['thread_depth_mm']:.1f} mm |"
        )
    gg = fasteners.get("gasket_groove")
    if isinstance(gg, dict) and gg.get("enabled"):
        lines.append(
            f"| 射频导电密封止口槽 | {gg['width_mm']:.2f}×{gg['depth_mm']:.2f} mm | 1 | - | {gg['note']} |"
        )
    if lb_cnt == 0 and fh_cnt == 0 and not gg:
        lines.append("| 极薄壁 mmWave 壳体 | - | 0 | - | 壳体壁厚不足以布置标准螺孔，建议采用激光焊接/真空钎焊封盖 |")
    return lines
