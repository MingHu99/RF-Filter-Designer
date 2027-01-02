"""Plan views, primitive projections, and machining sections for DXF drawings."""

from __future__ import annotations

from collections.abc import Sequence

from bridge_em.dxf_canvas import _DxfCanvas
from bridge_em.dxf_export_holes import (
    _NON_COAX_3D_CAVITY_KINDS,
    _NON_COAX_COAXIAL_PORT_KINDS,
    _emit_gb_threaded_holes_section,
    _emit_gb_threaded_holes_top,
    _emit_port_bores_section,
    _emit_port_bores_top,
    _is_external_hex_locknut_prim,
    _is_purchased_nonmetal_part,
    _part_resonator_index,
    _subtract_intervals,
    _yz_x,
)
from bridge_em.geometry_3d import (
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    OrientedPrismPrimitive3D,
    PolygonPrismPrimitive3D,
    RevolvedProfilePrimitive3D,
    SolidPrimitive3D,
    _ensure_ccw_polygon_2d,
)


def _clip_port_bores_to_stepped_poly(
    port_bores: Sequence[dict[str, float | str]],
    outer_poly_xy: Sequence[tuple[float, float]] | None,
) -> list[dict[str, float | str]]:
    """Clip Y-oriented side-wall port bores to the exact stepped housing Y-span at ``cx``."""
    if not outer_poly_xy or len(outer_poly_xy) < 6:
        return list(port_bores)
    pts = [(float(p[0]), float(p[1])) for p in outer_poly_xy]
    m = len(pts)
    clipped: list[dict[str, float | str]] = []
    for b in port_bores:
        if str(b.get("axis")) != "y":
            clipped.append(b)
            continue
        cx = float(b["cx"])
        ys_at_cx: list[float] = []
        for i in range(m):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % m]
            if abs(y1 - y0) <= 1e-6 and min(x0, x1) - 1e-5 <= cx <= max(x0, x1) + 1e-5:
                ys_at_cx.append(0.5 * (y0 + y1))
        if not ys_at_cx:
            clipped.append(b)
            continue
        nb = dict(b)
        if str(b.get("wall_side")) == "-y":
            nb["y0"] = max(float(b["y0"]), min(ys_at_cx))
        elif str(b.get("wall_side")) == "+y":
            nb["y1"] = min(float(b["y1"]), max(ys_at_cx))
        clipped.append(nb)
    return clipped


def _emit_stepped_ct_inner_cavity_walls_xy(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    port_bores: Sequence[dict[str, float | str]],
    y_shift: float,
) -> None:
    """Emit clean port-interrupted inner CAVITY_WALLS contour for stepped S-CT housing."""
    meta = model.metadata
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    cav_w = float(meta.get("cavity_width_mm", 0.0))
    t_sep = float(meta.get("iris_thickness_mm", 0.0))
    if not centers or cav_w <= 0.0:
        return
    ix0_w = min(float(c[0]) for c in centers) - 0.5 * cav_w
    ix1_w = max(float(c[0]) for c in centers) + 0.5 * cav_w
    y_in_lo = -0.5 * cav_w
    y_in_hi = 0.5 * cav_w

    left_gaps = [
        (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
        for b in port_bores
        if str(b["axis"]) == "x" and str(b["wall_side"]) == "-x"
    ]
    right_gaps = [
        (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
        for b in port_bores
        if str(b["axis"]) == "x" and str(b["wall_side"]) == "+x"
    ]
    bot_gaps = [
        (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
        for b in port_bores
        if str(b["axis"]) == "y" and str(b["wall_side"]) == "-y"
    ]
    top_gaps = [
        (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
        for b in port_bores
        if str(b["axis"]) == "y" and str(b["wall_side"]) == "+y"
    ]

    for sy0, sy1 in _subtract_intervals(y_in_lo, y_in_hi, left_gaps):
        canvas.line("CAVITY_WALLS", ix0_w, sy0 + y_shift, ix0_w, sy1 + y_shift)
    for sy0, sy1 in _subtract_intervals(y_in_lo, y_in_hi, right_gaps):
        canvas.line("CAVITY_WALLS", ix1_w, sy0 + y_shift, ix1_w, sy1 + y_shift)

    top_apex_spans = [(float(a0), float(a1)) for a0, a1 in (meta.get("ct_top_apex_x_spans_mm") or ())]
    bot_apex_spans = [(float(a0), float(a1)) for a0, a1 in (meta.get("ct_bot_apex_x_spans_mm") or ())]

    for sx0, sx1 in _subtract_intervals(ix0_w, ix1_w, [*top_apex_spans, *top_gaps]):
        canvas.line("CAVITY_WALLS", sx0, y_in_hi + y_shift, sx1, y_in_hi + y_shift)
    for ax0, ax1 in top_apex_spans:
        yt0 = y_in_hi + t_sep
        yt1 = yt0 + cav_w
        canvas.line("CAVITY_WALLS", ax0, yt0 + y_shift, ax0, yt1 + y_shift)
        canvas.line("CAVITY_WALLS", ax0, yt1 + y_shift, ax1, yt1 + y_shift)
        canvas.line("CAVITY_WALLS", ax1, yt0 + y_shift, ax1, yt1 + y_shift)

    for sx0, sx1 in _subtract_intervals(ix0_w, ix1_w, [*bot_apex_spans, *bot_gaps]):
        canvas.line("CAVITY_WALLS", sx0, y_in_lo + y_shift, sx1, y_in_lo + y_shift)
    for ax0, ax1 in bot_apex_spans:
        yb1 = y_in_lo - t_sep
        yb0 = yb1 - cav_w
        canvas.line("CAVITY_WALLS", ax0, yb0 + y_shift, ax0, yb1 + y_shift)
        canvas.line("CAVITY_WALLS", ax0, yb0 + y_shift, ax1, yb0 + y_shift)
        canvas.line("CAVITY_WALLS", ax1, yb0 + y_shift, ax1, yb1 + y_shift)


def _emit_plan_view_xy(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    machining_only: bool,
    include_split_line: bool,
    split_plane: str = "ZX",
    split_side: str = "-y",
    threaded_holes: Sequence[dict[str, float | str]] = (),
    port_bores: Sequence[dict[str, float | str]] = (),
    walls: dict[str, float] | None = None,
    y_shift: float = 0.0,
    post_filter: str | None = None,
    inverted_indices: set[int] | None = None,
    hole_face_filter: str | None = None,
) -> None:
    """Emit an XY plan or horizontal section view (C-C bottom upright posts / D-D top inverted posts / full Top)."""
    inv_set = inverted_indices or set()
    outer_poly_xy = (
        model.metadata.get("housing_outer_polygon_xy_mm")
        if model.filter_kind == "coaxial_cavity"
        else None
    )
    eff_port_bores = _clip_port_bores_to_stepped_poly(port_bores, outer_poly_xy)
    if model.filter_kind == "coaxial_cavity" and outer_poly_xy:
        canvas.closed_polyline(
            "OUTLINE",
            tuple((float(px), float(py) + y_shift) for px, py in outer_poly_xy),
        )
        if model.metadata.get("cross_section") != "circular":
            _emit_stepped_ct_inner_cavity_walls_xy(
                canvas,
                model,
                port_bores=eff_port_bores if machining_only else (),
                y_shift=y_shift,
            )
    elif model.filter_kind == "coaxial_cavity" and (
        model.metadata.get("port_face") == "bottom_floor" or split_plane == "ZX" or machining_only
    ):
        outer_xy = model.metadata.get("housing_outer_bounds_xy_mm")
        if outer_xy is not None:
            (ox0, oy0), (ox1, oy1) = outer_xy
            canvas.closed_polyline(
                "OUTLINE",
                (
                    (ox0, oy0 + y_shift),
                    (ox1, oy0 + y_shift),
                    (ox1, oy1 + y_shift),
                    (ox0, oy1 + y_shift),
                ),
            )
            # In machining-only XY views, emit clean inner cavity boundary skipping port bore mouths
            # (replaces raw 2D-BSP housing_wall_* sub-panel splits that otherwise draw seams at Y=0!).
            if machining_only and walls and model.metadata.get("cross_section") != "circular":
                ix0_w, ix1_w = walls["ix0"], walls["ix1"]
                iy0_w, iy1_w = walls["iy0"], walls["iy1"]
                left_gaps = [
                    (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
                    for b in port_bores
                    if str(b["axis"]) == "x" and str(b["wall_side"]) == "-x"
                ]
                right_gaps = [
                    (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
                    for b in port_bores
                    if str(b["axis"]) == "x" and str(b["wall_side"]) == "+x"
                ]
                bot_gaps = [
                    (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
                    for b in port_bores
                    if str(b["axis"]) == "y" and str(b["wall_side"]) == "-y"
                ]
                top_gaps = [
                    (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
                    for b in port_bores
                    if str(b["axis"]) == "y" and str(b["wall_side"]) == "+y"
                ]
                for sy0, sy1 in _subtract_intervals(iy0_w, iy1_w, left_gaps):
                    canvas.line("CAVITY_WALLS", ix0_w, sy0 + y_shift, ix0_w, sy1 + y_shift)
                for sy0, sy1 in _subtract_intervals(iy0_w, iy1_w, right_gaps):
                    canvas.line("CAVITY_WALLS", ix1_w, sy0 + y_shift, ix1_w, sy1 + y_shift)
                for sx0, sx1 in _subtract_intervals(ix0_w, ix1_w, bot_gaps):
                    canvas.line("CAVITY_WALLS", sx0, iy0_w + y_shift, sx1, iy0_w + y_shift)
                for sx0, sx1 in _subtract_intervals(ix0_w, ix1_w, top_gaps):
                    canvas.line("CAVITY_WALLS", sx0, iy1_w + y_shift, sx1, iy1_w + y_shift)

    if model.filter_kind == "coaxial_cavity":
        cav_w = float(model.metadata.get("cavity_width_mm", 0.0))
        centers = model.metadata.get("cavity_centers_xy_mm") or ()
        if model.metadata.get("cross_section") == "circular" and cav_w > 0.0:
            r_bore = 0.5 * cav_w
            for cx, cy in centers:
                canvas.circle("CAVITY_WALLS", float(cx), float(cy) + y_shift, r_bore)

        if (
            model.metadata.get("post_cross_section") == "square"
            and model.metadata.get("post_style") == "hollow_post"
        ):
            hollow_d = float(model.metadata.get("hollow_bore_diameter_mm") or 0.0)
            if hollow_d > 0.0:
                for idx_c, (cx, cy) in enumerate(centers):
                    if post_filter == "upright" and idx_c in inv_set:
                        continue
                    if post_filter == "inverted" and idx_c not in inv_set:
                        continue
                    canvas.circle("RESONATORS", float(cx), float(cy) + y_shift, 0.5 * hollow_d)

        cross_hair = max(0.75, 0.12 * cav_w) if cav_w > 0.0 else 1.4
        for idx_c, (cx, cy) in enumerate(centers):
            if post_filter == "upright" and idx_c in inv_set:
                continue
            if post_filter == "inverted" and idx_c not in inv_set:
                continue
            canvas.line("CENTERLINES", cx - cross_hair, cy + y_shift, cx + cross_hair, cy + y_shift)
            canvas.line("CENTERLINES", cx, cy + y_shift - cross_hair, cx, cy + y_shift + cross_hair)

        for (x0, y0), (x1, y1) in model.metadata.get("cross_coupling_centerlines_xy_mm") or ():
            canvas.line("CENTERLINES", float(x0), float(y0) + y_shift, float(x1), float(y1) + y_shift)

        if include_split_line and split_plane == "ZX":
            outer_xy = model.metadata.get("housing_outer_bounds_xy_mm")
            wall_t = float(model.metadata.get("wall_thickness_mm", 0.0))
            wmap_t = (
                model.metadata.get("wall_thicknesses_mm")
                if isinstance(model.metadata.get("wall_thicknesses_mm"), dict)
                else {}
            )
            t_y_neg = float(wmap_t.get("t_y_neg", wall_t))
            t_y_pos = float(wmap_t.get("t_y_pos", wall_t))
            if outer_xy is not None and (t_y_neg > 0.0 or t_y_pos > 0.0):
                (ox0, oy0), (ox1, oy1) = outer_xy
                y_split = ((float(oy0) + t_y_neg) if split_side == "-y" else (float(oy1) - t_y_pos)) + y_shift
                ext = max(0.8, 0.04 * abs(float(ox1) - float(ox0)))
                canvas.line("SPLIT_LINE", float(ox0) - ext, y_split, float(ox1) + ext, y_split)

        if threaded_holes:
            _emit_gb_threaded_holes_top(
                canvas,
                threaded_holes,
                y_shift=y_shift,
                face_filter=hole_face_filter,
            )
        if machining_only and eff_port_bores:
            _emit_port_bores_top(canvas, eff_port_bores, y_shift=y_shift)
    elif machining_only and model.filter_kind in _NON_COAX_3D_CAVITY_KINDS:
        if threaded_holes:
            _emit_gb_threaded_holes_top(
                canvas,
                threaded_holes,
                y_shift=y_shift,
                face_filter=hole_face_filter,
            )
        if model.filter_kind in _NON_COAX_COAXIAL_PORT_KINDS and port_bores:
            _emit_port_bores_top(canvas, port_bores, y_shift=y_shift)

    n_ord = int(model.order)
    for part in model.parts:
        if machining_only and model.filter_kind == "coaxial_cavity":
            if part.category in ("tuning_screw", "port"):
                continue
            if _is_purchased_nonmetal_part(part):
                continue
            # Skip raw 2D-BSP sub-panel perimeter housing walls & duplicate floor OUTLINE in machining XY views
            # (clean port-interrupted CAVITY_WALLS + OUTLINE already emitted above -> zero Y=0 mesh seams!)
            if (
                walls
                and part.category == "housing"
                and (part.id.startswith("housing_wall_") or part.id == "housing_floor")
            ):
                continue
        if post_filter is not None and part.category == "resonator":
            r_idx = _part_resonator_index(part.id)
            if r_idx is not None:
                is_inv = r_idx in inv_set
                if post_filter == "upright" and is_inv:
                    continue
                if post_filter == "inverted" and not is_inv:
                    continue
            elif part.id.startswith("port1_tap_arm"):
                p1_inv = 0 in inv_set
                if (post_filter == "upright" and p1_inv) or (post_filter == "inverted" and not p1_inv):
                    continue
            elif part.id.startswith("port2_tap_arm"):
                p2_inv = (n_ord - 1) in inv_set
                if (post_filter == "upright" and p2_inv) or (post_filter == "inverted" and not p2_inv):
                    continue

        is_non_coax_tuner = (
            machining_only
            and model.filter_kind in _NON_COAX_3D_CAVITY_KINDS
            and part.category == "tuning_screw"
        )
        for prim in part.primitives:
            if machining_only and _is_external_hex_locknut_prim(part, prim):
                continue
            is_tuner_prim = is_non_coax_tuner or (
                machining_only
                and model.filter_kind in _NON_COAX_3D_CAVITY_KINDS
                and str(getattr(prim, "dxf_layer", "")) == "TUNING_SCREWS"
            )
            if not prim.dxf_emit and not is_tuner_prim:
                continue
            lyr = "TUNING_SCREWS" if is_tuner_prim else prim.dxf_layer
            if isinstance(prim, BoxPrimitive3D):
                canvas.closed_polyline(
                    lyr,
                    (
                        (prim.x_min, prim.y_min + y_shift),
                        (prim.x_max, prim.y_min + y_shift),
                        (prim.x_max, prim.y_max + y_shift),
                        (prim.x_min, prim.y_max + y_shift),
                    ),
                )
            elif isinstance(prim, PolygonPrismPrimitive3D):
                pts_s = tuple((px, py + y_shift) for px, py in _ensure_ccw_polygon_2d(prim.points_xy))
                canvas.closed_polyline(lyr, pts_s)
            elif isinstance(prim, ArcRootArmPrimitive3D):
                pts_s = tuple((px, py + y_shift) for px, py in _ensure_ccw_polygon_2d(prim.mesh_points_xy()))
                canvas.closed_polyline(lyr, pts_s)
            elif isinstance(prim, OrientedPrismPrimitive3D):
                if prim.axis == "z":
                    ox, oy, _ = prim.origin
                    pts = tuple((ox + u, oy + v + y_shift) for u, v in prim.points_uv)
                    canvas.closed_polyline(lyr, _ensure_ccw_polygon_2d(pts))
                else:
                    pmin, pmax = prim.bounds_mm
                    canvas.rect(lyr, pmin[0], pmin[1] + y_shift, pmax[0], pmax[1] + y_shift)
            elif isinstance(prim, CylinderPrimitive3D):
                if prim.axis == "z":
                    canvas.circle(lyr, prim.center_start[0], prim.center_start[1] + y_shift, prim.radius)
                else:
                    pmin, pmax = prim.bounds_mm
                    canvas.rect(lyr, pmin[0], pmin[1] + y_shift, pmax[0], pmax[1] + y_shift)
            elif isinstance(prim, AnnularCylinderPrimitive3D):
                if prim.axis == "z":
                    canvas.circle(lyr, prim.center_start[0], prim.center_start[1] + y_shift, prim.r_outer)
                    canvas.circle(lyr, prim.center_start[0], prim.center_start[1] + y_shift, prim.r_inner)
                else:
                    pmin, pmax = prim.bounds_mm
                    canvas.rect(lyr, pmin[0], pmin[1] + y_shift, pmax[0], pmax[1] + y_shift)
            elif isinstance(prim, RevolvedProfilePrimitive3D):
                if prim.axis == "z":
                    radii = prim.dxf_radii or tuple(
                        sorted({round(r, 6) for r, _ in prim.profile_rw if r > 1e-6})
                    )
                    seen_r: set[float] = set()
                    for rad in radii:
                        rk = round(float(rad), 6)
                        if rk > 1e-6 and rk not in seen_r:
                            seen_r.add(rk)
                            canvas.circle(lyr, prim.origin[0], prim.origin[1] + y_shift, float(rad))
                else:
                    ox, oy, _ = prim.origin
                    mid_rw = prim.profile_rw[1:-1]
                    for s in range(len(mid_rw) - 1):
                        r0, w0 = mid_rw[s]
                        r1, w1 = mid_rw[s + 1]
                        if abs(w1 - w0) <= 1e-5:
                            continue
                        rmax = max(r0, r1)
                        wa, wb = min(w0, w1), max(w0, w1)
                        if prim.axis == "y":
                            canvas.rect(lyr, ox - rmax, oy + wa + y_shift, ox + rmax, oy + wb + y_shift)
                        else:
                            canvas.rect(lyr, ox + wa, oy - rmax + y_shift, ox + wb, oy + rmax + y_shift)

    # P1-1: Emit perimeter lid fastener bolt circles & optional RF gasket groove in XY plan view
    # (Skip on bottom-only C-C section where hole_face_filter == "bottom" so +z lid features never leak)
    if (
        model.filter_kind == "coaxial_cavity"
        and y_shift == 0.0
        and post_filter in (None, "upright")
        and hole_face_filter != "bottom"
    ):
        from bridge_em.coax_fasteners import emit_coax_fasteners_dxf_plan

        emit_coax_fasteners_dxf_plan(canvas, model.metadata.get("mechanical_fasteners"))


def _project_primitive_xz(
    canvas: _DxfCanvas,
    layer: str,
    prim: SolidPrimitive3D,
    y_base: float,
    x_shift: float = 0.0,
    *,
    show_bore_hidden: bool = True,
) -> None:
    """Project a 3D primitive cleanly onto an XZ elevation/section plane."""
    if isinstance(prim, BoxPrimitive3D):
        canvas.rect(layer, x_shift + prim.x_min, y_base + prim.z_min, x_shift + prim.x_max, y_base + prim.z_max)
    elif isinstance(prim, CylinderPrimitive3D):
        if prim.axis == "y":
            canvas.circle(layer, x_shift + prim.center_start[0], y_base + prim.center_start[2], prim.radius)
        else:
            pmin, pmax = prim.bounds_mm
            canvas.rect(layer, x_shift + pmin[0], y_base + pmin[2], x_shift + pmax[0], y_base + pmax[2])
    elif isinstance(prim, AnnularCylinderPrimitive3D):
        if prim.axis == "y":
            canvas.circle(layer, x_shift + prim.center_start[0], y_base + prim.center_start[2], prim.r_outer)
            canvas.circle(layer, x_shift + prim.center_start[0], y_base + prim.center_start[2], prim.r_inner)
        else:
            pmin, pmax = prim.bounds_mm
            canvas.rect(layer, x_shift + pmin[0], y_base + pmin[2], x_shift + pmax[0], y_base + pmax[2])
            if show_bore_hidden and prim.axis == "z" and prim.r_inner > 1e-4:
                cx_a = x_shift + float(prim.center_start[0])
                canvas.line("HIDDEN", cx_a - prim.r_inner, y_base + pmin[2], cx_a - prim.r_inner, y_base + pmax[2])
                canvas.line("HIDDEN", cx_a + prim.r_inner, y_base + pmin[2], cx_a + prim.r_inner, y_base + pmax[2])
    elif isinstance(prim, OrientedPrismPrimitive3D) and prim.axis == "y":
        ox, _oy, oz = prim.origin
        pts_xz = tuple((x_shift + ox + v, y_base + oz + u) for u, v in prim.points_uv)
        canvas.closed_polyline(layer, pts_xz)
    elif isinstance(prim, RevolvedProfilePrimitive3D) and prim.axis == "z":
        ox, _oy, oz = prim.origin
        mid_rw = prim.profile_rw[1:-1]
        for s in range(len(mid_rw) - 1):
            r0, w0 = mid_rw[s]
            r1, w1 = mid_rw[s + 1]
            if abs(w1 - w0) <= 1e-5:
                continue
            rmax = max(r0, r1)
            wa, wb = min(w0, w1), max(w0, w1)
            canvas.rect(layer, x_shift + ox - rmax, y_base + oz + wa, x_shift + ox + rmax, y_base + oz + wb)
    else:
        pmin, pmax = prim.bounds_mm
        canvas.rect(layer, x_shift + pmin[0], y_base + pmin[2], x_shift + pmax[0], y_base + pmax[2])


def _project_primitive_yz(
    canvas: _DxfCanvas,
    layer: str,
    prim: SolidPrimitive3D,
    x_left_mid: float,
    y_base: float,
    *,
    show_bore_hidden: bool = True,
) -> None:
    """Project a 3D primitive onto a GB/T First-Angle YZ Left View (+Y rear on left, -Y front on right)."""
    if isinstance(prim, BoxPrimitive3D):
        xa, xb = sorted((_yz_x(x_left_mid, prim.y_min), _yz_x(x_left_mid, prim.y_max)))
        canvas.rect(layer, xa, y_base + prim.z_min, xb, y_base + prim.z_max)
    elif isinstance(prim, CylinderPrimitive3D):
        if prim.axis == "x":
            canvas.circle(layer, _yz_x(x_left_mid, prim.center_start[1]), y_base + prim.center_start[2], prim.radius)
        else:
            pmin, pmax = prim.bounds_mm
            xa, xb = sorted((_yz_x(x_left_mid, pmin[1]), _yz_x(x_left_mid, pmax[1])))
            canvas.rect(layer, xa, y_base + pmin[2], xb, y_base + pmax[2])
    elif isinstance(prim, AnnularCylinderPrimitive3D):
        if prim.axis == "x":
            lx = _yz_x(x_left_mid, prim.center_start[1])
            canvas.circle(layer, lx, y_base + prim.center_start[2], prim.r_outer)
            canvas.circle(layer, lx, y_base + prim.center_start[2], prim.r_inner)
        else:
            pmin, pmax = prim.bounds_mm
            xa, xb = sorted((_yz_x(x_left_mid, pmin[1]), _yz_x(x_left_mid, pmax[1])))
            canvas.rect(layer, xa, y_base + pmin[2], xb, y_base + pmax[2])
            if show_bore_hidden and prim.axis == "z" and prim.r_inner > 1e-4:
                ly_c = _yz_x(x_left_mid, float(prim.center_start[1]))
                canvas.line("HIDDEN", ly_c - prim.r_inner, y_base + pmin[2], ly_c - prim.r_inner, y_base + pmax[2])
                canvas.line("HIDDEN", ly_c + prim.r_inner, y_base + pmin[2], ly_c + prim.r_inner, y_base + pmax[2])
    elif isinstance(prim, OrientedPrismPrimitive3D) and prim.axis == "x":
        _ox, oy, oz = prim.origin
        pts_yz = tuple((_yz_x(x_left_mid, oy + u), y_base + oz + v) for u, v in prim.points_uv)
        canvas.closed_polyline(layer, pts_yz)
    elif isinstance(prim, RevolvedProfilePrimitive3D) and prim.axis == "z":
        _ox, oy, oz = prim.origin
        mid_rw = prim.profile_rw[1:-1]
        lx = _yz_x(x_left_mid, oy)
        for s in range(len(mid_rw) - 1):
            r0, w0 = mid_rw[s]
            r1, w1 = mid_rw[s + 1]
            if abs(w1 - w0) <= 1e-5:
                continue
            rmax = max(r0, r1)
            wa, wb = min(w0, w1), max(w0, w1)
            canvas.rect(layer, lx - rmax, y_base + oz + wa, lx + rmax, y_base + oz + wb)
    else:
        pmin, pmax = prim.bounds_mm
        xa, xb = sorted((_yz_x(x_left_mid, pmin[1]), _yz_x(x_left_mid, pmax[1])))
        canvas.rect(layer, xa, y_base + pmin[2], xb, y_base + pmax[2])


def _resolve_section_cut_planes(
    model: Filter3DModel,
    inverted_indices: set[int],
) -> tuple[float, float, list[int]]:
    """Choose clean A-A horizontal cut Y, B-B vertical cut X, and B-B representative resonator indices."""
    meta = model.metadata
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    layout = str(meta.get("layout", ""))
    is_folded = layout in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")
    if not centers:
        return 0.0, 0.0, [0]

    if is_folded:
        y_cut_a = float(centers[0][1])
        x_cut_b = float(centers[0][0])
        # One representative resonator per distinct Y row at column x_cut_b
        rep_by_row: dict[float, int] = {}
        for idx, (cx, cy) in enumerate(centers):
            if abs(float(cx) - x_cut_b) <= max(0.5, 0.35 * float(meta.get("cavity_width_mm", 2.0))):
                rk = round(float(cy), 2)
                if rk not in rep_by_row:
                    rep_by_row[rk] = idx
        rep_indices = sorted(rep_by_row.values()) or [0]
        return y_cut_a, x_cut_b, rep_indices

    # Inline / open_channel: cut A-A along Y=0, cut B-B through one clean interior upright resonator
    upright_idxs = [i for i in range(len(centers)) if i not in inverted_indices]
    if 2 in upright_idxs:
        rep_idx = 2
    elif upright_idxs:
        rep_idx = upright_idxs[len(upright_idxs) // 2]
    else:
        rep_idx = 0
    return 0.0, float(centers[rep_idx][0]), [rep_idx]


def _emit_machining_section_views(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    y_front_base: float,
    x_left_mid: float,
    split_plane: str,
    split_side: str,
    y_cut_a: float,
    x_cut_b: float,
    bb_rep_indices: Sequence[int],
    inverted_indices: set[int],
    threaded_holes: Sequence[dict[str, float | str]],
    port_bores: Sequence[dict[str, float | str]],
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    walls: dict[str, float],
) -> None:
    """Emit pure-machining A-A Front Section (XZ) & First-Angle B-B Left Section (YZ) with GB/T 4458.6 hatching."""
    meta = model.metadata
    if model.filter_kind != "coaxial_cavity":
        if threaded_holes:
            _emit_gb_threaded_holes_section(
                canvas,
                threaded_holes,
                threaded_holes,
                y_front_base=y_front_base,
                x_left_mid=x_left_mid,
            )
        if model.filter_kind in _NON_COAX_COAXIAL_PORT_KINDS and port_bores:
            _emit_port_bores_section(
                canvas,
                port_bores,
                port_bores,
                y_front_base=y_front_base,
                x_left_mid=x_left_mid,
            )
        for part in model.parts:
            is_non_coax_tuner = part.category == "tuning_screw"
            for prim in part.primitives:
                if _is_external_hex_locknut_prim(part, prim):
                    continue
                is_tuner_prim = is_non_coax_tuner or str(getattr(prim, "dxf_layer", "")) == "TUNING_SCREWS"
                if not prim.dxf_emit and not is_tuner_prim:
                    continue
                lyr = (
                    "TUNING_SCREWS"
                    if is_tuner_prim
                    else str(getattr(prim, "dxf_layer", "") or ("RESONATORS" if part.category == "resonator" else "OUTLINE"))
                )
                _project_primitive_xz(canvas, lyr, prim, y_front_base)
                _project_primitive_yz(canvas, lyr, prim, x_left_mid, y_front_base)
        return

    ox0_f, oy0_f, oz0_f = hbox_min
    ox1_f, oy1_f, oz1_f = hbox_max
    cav_h = walls["cav_h"]
    cav_w = walls["cav_w"]
    ix0, ix1 = walls["ix0"], walls["ix1"]
    iy0, iy1 = walls["iy0"], walls["iy1"]
    layout = str(meta.get("layout", ""))
    is_folded = layout in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")
    is_center_spine = layout in ("cul_de_sac", "cascaded_triplet") and abs(y_cut_a) <= 0.25 * cav_w
    eff_sec_bores = _clip_port_bores_to_stepped_poly(
        port_bores, meta.get("housing_outer_polygon_xy_mm")
    )
    hatch_sp = max(0.32, min(1.8, 0.14 * max(cav_h, cav_w, 2.0)))

    # Filter A-A features to the A-A cutting plane row on folded models (never mash front+back rows)
    aa_row_tol = (0.49 * cav_w) if is_center_spine else (0.55 * cav_w)

    def _in_aa_row_y(y_val: float) -> bool:
        return (not is_folded) or (abs(y_val - y_cut_a) <= aa_row_tol)

    holes_aa = [h for h in threaded_holes if _in_aa_row_y(float(h["y"]))]
    # Filter B-B threaded holes strictly to the x_cut_b cut plane so out-of-plane bottom holes from
    # adjacent inverted cavities never sever an upright resonator's solid base in B-B!
    holes_bb = [h for h in threaded_holes if abs(float(h["x"]) - x_cut_b) <= 0.48 * cav_w + 1e-3]
    bores_aa = [
        b
        for b in eff_sec_bores
        if (not is_folded)
        or (
            str(b["axis"]) == "y"
            and (
                str(meta.get("layout", "")) != "box_grid"
                or (float(b["cy"]) * y_cut_a >= -1e-3)
            )
        )
        or _in_aa_row_y(float(b["cy"]))
    ]
    bores_bb = [
        b
        for b in eff_sec_bores
        if (
            (str(b["axis"]) in ("y", "z") and float(b["x0"]) - 1e-3 <= x_cut_b <= float(b["x1"]) + 1e-3)
            or (str(b["axis"]) == "x" and float(b["x1"]) > x_cut_b + 1e-3)
        )
    ]

    # 1. A-A Front Section View (XZ): machined housing outer & inner cavity boundaries
    canvas.rect("OUTLINE", ox0_f, y_front_base + oz0_f, ox1_f, y_front_base + oz1_f)
    canvas.rect("CAVITY_WALLS", ix0, y_front_base + 0.0, ix1, y_front_base + cav_h)

    top_hole_spans = [
        (float(h["x"]) - float(h["r_major"]), float(h["x"]) + float(h["r_major"]))
        for h in holes_aa
        if str(h["face"]) == "top"
    ] + [
        (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
        for b in bores_aa
        if str(b["axis"]) == "z" and str(b["wall_side"]) == "+z"
    ]
    bot_hole_spans = [
        (float(h["x"]) - float(h["r_major"]), float(h["x"]) + float(h["r_major"]))
        for h in holes_aa
        if str(h["face"]) == "bottom"
    ] + [
        (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
        for b in bores_aa
        if str(b["axis"]) == "z" and str(b["wall_side"]) == "-z"
    ]
    for sx0, sx1 in _subtract_intervals(ox0_f, ox1_f, top_hole_spans):
        canvas.hatch_rect(
            "HATCH_SECTION", sx0, y_front_base + cav_h, sx1, y_front_base + oz1_f, spacing=hatch_sp, angle_deg=45.0
        )
    for sx0, sx1 in _subtract_intervals(ox0_f, ox1_f, bot_hole_spans):
        canvas.hatch_rect(
            "HATCH_SECTION", sx0, y_front_base + oz0_f, sx1, y_front_base + 0.0, spacing=hatch_sp, angle_deg=45.0
        )
    left_port_z = [
        (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
        for b in bores_aa
        if str(b["axis"]) == "x" and str(b["wall_side"]) == "-x"
    ]
    right_port_z = [
        (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
        for b in bores_aa
        if str(b["axis"]) == "x" and str(b["wall_side"]) == "+x"
    ]
    for sz0, sz1 in _subtract_intervals(0.0, cav_h, left_port_z):
        canvas.hatch_rect(
            "HATCH_SECTION", ox0_f, y_front_base + sz0, ix0, y_front_base + sz1, spacing=hatch_sp, angle_deg=45.0
        )
    for sz0, sz1 in _subtract_intervals(0.0, cav_h, right_port_z):
        canvas.hatch_rect(
            "HATCH_SECTION", ix1, y_front_base + sz0, ox1_f, y_front_base + sz1, spacing=hatch_sp, angle_deg=45.0
        )

    # 2. B-B Left Section View (YZ, GB/T First-Angle: +Y rear on left, -Y front on right)
    bx_outer_l, bx_outer_r = sorted((_yz_x(x_left_mid, oy0_f), _yz_x(x_left_mid, oy1_f)))
    bx_inner_l, bx_inner_r = sorted((_yz_x(x_left_mid, iy0), _yz_x(x_left_mid, iy1)))
    canvas.rect("OUTLINE", bx_outer_l, y_front_base + oz0_f, bx_outer_r, y_front_base + oz1_f)
    canvas.rect("CAVITY_WALLS", bx_inner_l, y_front_base + 0.0, bx_inner_r, y_front_base + cav_h)

    top_y_holes = [
        (float(h["y"]) - float(h["r_major"]), float(h["y"]) + float(h["r_major"]))
        for h in holes_bb
        if str(h["face"]) == "top"
    ] + [
        (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
        for b in bores_bb
        if str(b["axis"]) == "z" and str(b["wall_side"]) == "+z"
    ]
    bot_y_holes = [
        (float(h["y"]) - float(h["r_major"]), float(h["y"]) + float(h["r_major"]))
        for h in holes_bb
        if str(h["face"]) == "bottom"
    ] + [
        (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
        for b in bores_bb
        if str(b["axis"]) == "z" and str(b["wall_side"]) == "-z"
    ]
    neg_y_port_z = [
        (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
        for b in bores_bb
        if str(b["axis"]) == "y" and str(b["wall_side"]) == "-y"
    ]
    pos_y_port_z = [
        (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
        for b in bores_bb
        if str(b["axis"]) == "y" and str(b["wall_side"]) == "+y"
    ]

    def _hatch_yz_world_rect(
        wy0: float,
        wy1: float,
        wz0: float,
        wz1: float,
        *,
        angle_deg: float,
    ) -> None:
        xa, xb = sorted((_yz_x(x_left_mid, wy0), _yz_x(x_left_mid, wy1)))
        canvas.hatch_rect("HATCH_SECTION", xa, y_front_base + wz0, xb, y_front_base + wz1, spacing=hatch_sp, angle_deg=angle_deg)

    span_x_sec = max(1.0, float(ox1_f - ox0_f))
    txt_h_sec = max(0.42, min(1.8, 0.032 * max(span_x_sec, 12.0)))
    dim_h_sec = max(0.34, 0.72 * txt_h_sec)
    split_ext = max(0.65, 0.14 * (oz1_f - oz0_f))
    # Cap upward/downward vertical centerline & split-line tails relative to dim_h so Tier-1 numerals
    # and bottom annotations are NEVER pierced even on tall L-band cavities!
    top_sp_ext = min(split_ext, 1.15 * dim_h_sec)
    bot_sp_ext = min(split_ext, 2.00 * dim_h_sec)
    top_cl_ext = min(0.55 * split_ext, 0.85 * dim_h_sec)
    bot_cl_ext = min(0.55 * split_ext, 1.20 * dim_h_sec)
    if split_plane == "ZX":
        y_split_yz = iy0 if split_side == "-y" else iy1
        x_split_yz = _yz_x(x_left_mid, y_split_yz)
        canvas.line(
            "SPLIT_LINE",
            x_split_yz,
            y_front_base + oz0_f - bot_sp_ext,
            x_split_yz,
            y_front_base + oz1_f + top_sp_ext,
        )
        cover_y0, cover_y1 = (oy0_f, iy0) if split_side == "-y" else (iy1, oy1_f)
        body_side_y0, body_side_y1 = (iy1, oy1_f) if split_side == "-y" else (oy0_f, iy0)
        body_y0, body_y1 = (iy0, oy1_f) if split_side == "-y" else (oy0_f, iy1)
        cover_port_z = neg_y_port_z if split_side == "-y" else pos_y_port_z
        body_side_port_z = pos_y_port_z if split_side == "-y" else neg_y_port_z

        for sz0, sz1 in _subtract_intervals(oz0_f, oz1_f, cover_port_z):
            _hatch_yz_world_rect(cover_y0, cover_y1, sz0, sz1, angle_deg=135.0)
        for sy0, sy1 in _subtract_intervals(body_y0, body_y1, top_y_holes):
            _hatch_yz_world_rect(sy0, sy1, cav_h, oz1_f, angle_deg=45.0)
        for sy0, sy1 in _subtract_intervals(body_y0, body_y1, bot_y_holes):
            _hatch_yz_world_rect(sy0, sy1, oz0_f, 0.0, angle_deg=45.0)
        for sz0, sz1 in _subtract_intervals(0.0, cav_h, body_side_port_z):
            _hatch_yz_world_rect(body_side_y0, body_side_y1, sz0, sz1, angle_deg=45.0)
    else:
        horiz_sp_ext = min(split_ext, 1.50 * dim_h_sec)
        canvas.line("SPLIT_LINE", ox0_f - horiz_sp_ext, y_front_base + cav_h, ox1_f + horiz_sp_ext, y_front_base + cav_h)
        canvas.line(
            "SPLIT_LINE",
            bx_outer_l - horiz_sp_ext,
            y_front_base + cav_h,
            bx_outer_r + horiz_sp_ext,
            y_front_base + cav_h,
        )
        for sy0, sy1 in _subtract_intervals(oy0_f, oy1_f, top_y_holes):
            _hatch_yz_world_rect(sy0, sy1, cav_h, oz1_f, angle_deg=135.0)
        for sy0, sy1 in _subtract_intervals(oy0_f, oy1_f, bot_y_holes):
            _hatch_yz_world_rect(sy0, sy1, oz0_f, 0.0, angle_deg=45.0)
        for sz0, sz1 in _subtract_intervals(0.0, cav_h, neg_y_port_z):
            _hatch_yz_world_rect(oy0_f, iy0, sz0, sz1, angle_deg=45.0)
        for sz0, sz1 in _subtract_intervals(0.0, cav_h, pos_y_port_z):
            _hatch_yz_world_rect(iy1, oy1_f, sz0, sz1, angle_deg=45.0)

    # Symmetry Y=0 centerline in Left View (capped so it never pierces Tier-1 dimensions!)
    canvas.line(
        "CENTERLINES",
        _yz_x(x_left_mid, 0.0),
        y_front_base + oz0_f - bot_cl_ext,
        _yz_x(x_left_mid, 0.0),
        y_front_base + oz1_f + top_cl_ext,
    )

    # Resonator vertical centerlines in Front Section View (unique X in A-A cut row, capped below Tier-1!)
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    seen_cx: set[float] = set()
    for cx_raw, cy_raw in centers:
        if not _in_aa_row_y(float(cy_raw)):
            continue
        cx = round(float(cx_raw), 5)
        if cx in seen_cx:
            continue
        seen_cx.add(cx)
        canvas.line(
            "CENTERLINES",
            cx,
            y_front_base + oz0_f - bot_cl_ext,
            cx,
            y_front_base + oz1_f + top_cl_ext,
        )

    # Unified per-resonator aggregation for hollow_post (BOTH circular & square!):
    # Emits ONE clean outer RESONATORS silhouette (zero false horizontal step seam!) + exact HIDDEN blind-bore
    # walls & blind bottom/ceiling (z0_cup for upright, z1_cup for inverted).
    hollow_full_bounds: dict[int, list[tuple[tuple[float, float, float], tuple[float, float, float]]]] = {}
    hollow_cup_z: dict[int, list[tuple[float, float]]] = {}
    rep_set = set(bb_rep_indices)
    hollow_d = float(meta.get("hollow_bore_diameter_mm") or 0.0)
    is_hollow_post = meta.get("post_style") == "hollow_post" and hollow_d > 1e-4
    iris_t_nom = float(meta.get("iris_thickness_mm") or 0.0)
    # Locate the first +X inter-cavity iris plane visible behind B-B cut plane x_cut_b
    bb_iris_x_max = x_cut_b + cav_w + iris_t_nom + 0.5

    for part in model.parts:
        cat = part.category
        pid = part.id
        if _is_purchased_nonmetal_part(part):
            continue

        if cat == "resonator":
            r_idx = _part_resonator_index(pid)
            if is_hollow_post and r_idx is not None:
                for prim in part.primitives:
                    pmin, pmax = prim.bounds_mm
                    hollow_full_bounds.setdefault(r_idx, []).append((pmin, pmax))
                    if "_cup" in pid or isinstance(prim, AnnularCylinderPrimitive3D):
                        hollow_cup_z.setdefault(r_idx, []).append((float(pmin[2]), float(pmax[2])))
                continue

            in_aa = True
            if is_folded and r_idx is not None and r_idx < len(centers):
                in_aa = _in_aa_row_y(float(centers[r_idx][1]))
            elif is_folded and part.primitives:
                p_cy = 0.5 * (part.primitives[0].bounds_mm[0][1] + part.primitives[0].bounds_mm[1][1])
                in_aa = _in_aa_row_y(p_cy)

            if in_aa:
                for prim in part.primitives:
                    _project_primitive_xz(canvas, "RESONATORS", prim, y_front_base)
            if r_idx is not None and r_idx in rep_set:
                for prim in part.primitives:
                    _project_primitive_yz(canvas, "RESONATORS", prim, x_left_mid, y_front_base)

        elif cat == "iris_wall":
            for prim in part.primitives:
                pmin, pmax = prim.bounds_mm
                p_cy = 0.5 * (pmin[1] + pmax[1])
                p_cx = 0.5 * (pmin[0] + pmax[0])
                if is_folded:
                    if (abs(p_cy) > 0.25 * cav_w or is_center_spine) and _in_aa_row_y(p_cy):
                        _project_primitive_xz(canvas, "CAVITY_WALLS", prim, y_front_base)
                    # B-B: sliced central septum (outline + 45 deg section hatch!) + first +X column iris fins
                    if pmin[0] - 1e-3 <= x_cut_b <= pmax[0] + 1e-3:
                        _project_primitive_yz(canvas, "CAVITY_WALLS", prim, x_left_mid, y_front_base)
                        _hatch_yz_world_rect(
                            float(pmin[1]), float(pmax[1]), float(pmin[2]), float(pmax[2]), angle_deg=45.0
                        )
                    elif x_cut_b < pmin[0] and p_cx <= bb_iris_x_max:
                        _project_primitive_yz(canvas, "CAVITY_WALLS", prim, x_left_mid, y_front_base)
                else:
                    _project_primitive_xz(canvas, "CAVITY_WALLS", prim, y_front_base)
                    # Inline iris fin sits at x_cut_b + 0.5*cav_w + 0.5*iris_t -> visible looking +X in B-B!
                    if pmin[0] >= x_cut_b - 1e-3 and p_cx <= bb_iris_x_max:
                        _project_primitive_yz(canvas, "CAVITY_WALLS", prim, x_left_mid, y_front_base)

        elif cat == "housing" and "loop_bracket" in pid.lower():
            for prim in part.primitives:
                pmin, pmax = prim.bounds_mm
                p_cy = 0.5 * (pmin[1] + pmax[1])
                if _in_aa_row_y(p_cy):
                    _project_primitive_xz(canvas, "RESONATORS", prim, y_front_base)
                if (0 in rep_set and pid.startswith("port1")) or (
                    (model.order - 1) in rep_set and pid.startswith("port2")
                ):
                    _project_primitive_yz(canvas, "RESONATORS", prim, x_left_mid, y_front_base)

    # Hatch solid flanking/filler metal blocks sliced by B-B on Cul-de-Sac & Cascaded Triplet
    if layout in ("cul_de_sac", "cascaded_triplet"):
        bb_solid_blocks: set[tuple[float, float, float, float]] = set()
        for part in model.parts:
            if part.category != "housing":
                continue
            pid_l = part.id.lower()
            if not ("wing_" in pid_l or "filler_" in pid_l):
                continue
            for prim in part.primitives:
                pmin, pmax = prim.bounds_mm
                if pmin[0] - 1e-3 <= x_cut_b <= pmax[0] + 1e-3:
                    wy0 = max(iy0, float(pmin[1]))
                    wy1 = min(iy1, float(pmax[1]))
                    wz0 = max(0.0, float(pmin[2]))
                    wz1 = min(cav_h, float(pmax[2]))
                    if wy1 > wy0 + 1e-4 and wz1 > wz0 + 1e-4:
                        bb_solid_blocks.add((round(wy0, 4), round(wy1, 4), round(wz0, 4), round(wz1, 4)))
        for wy0, wy1, wz0, wz1 in sorted(bb_solid_blocks):
            xa_b, xb_b = sorted((_yz_x(x_left_mid, wy0), _yz_x(x_left_mid, wy1)))
            canvas.rect("CAVITY_WALLS", xa_b, y_front_base + wz0, xb_b, y_front_base + wz1)
            block_port_z = [
                (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
                for b in bores_bb
                if str(b["axis"]) == "y"
                and float(b["y1"]) > wy0 + 1e-4
                and float(b["y0"]) < wy1 - 1e-4
            ]
            for sz0, sz1 in _subtract_intervals(wz0, wz1, block_port_z):
                _hatch_yz_world_rect(wy0, wy1, sz0, sz1, angle_deg=45.0)

    # Emit unified hollow_post silhouettes (zero false horizontal step seam!) + exact HIDDEN blind bore
    for r_idx, b_list in hollow_full_bounds.items():
        if not b_list or r_idx >= len(centers):
            continue
        x0_p = min(b[0][0] for b in b_list)
        y0_p = min(b[0][1] for b in b_list)
        z0_p = min(b[0][2] for b in b_list)
        x1_p = max(b[1][0] for b in b_list)
        y1_p = max(b[1][1] for b in b_list)
        z1_p = max(b[1][2] for b in b_list)
        cx_c, cy_c = float(centers[r_idx][0]), float(centers[r_idx][1])
        r_b = 0.5 * hollow_d
        cup_zs = hollow_cup_z.get(r_idx) or []
        is_inv_post = r_idx in inverted_indices
        if cup_zs:
            zc0 = min(z[0] for z in cup_zs)
            zc1 = max(z[1] for z in cup_zs)
            z_blind = zc1 if is_inv_post else zc0
        else:
            zc0, zc1, z_blind = z0_p, z1_p, (z1_p if is_inv_post else z0_p)

        if _in_aa_row_y(cy_c):
            canvas.rect("RESONATORS", x0_p, y_front_base + z0_p, x1_p, y_front_base + z1_p)
            if cup_zs:
                canvas.line("HIDDEN", cx_c - r_b, y_front_base + zc0, cx_c - r_b, y_front_base + zc1)
                canvas.line("HIDDEN", cx_c + r_b, y_front_base + zc0, cx_c + r_b, y_front_base + zc1)
                canvas.line("HIDDEN", cx_c - r_b, y_front_base + z_blind, cx_c + r_b, y_front_base + z_blind)
        if r_idx in rep_set:
            xa, xb = sorted((_yz_x(x_left_mid, y0_p), _yz_x(x_left_mid, y1_p)))
            lx_c = _yz_x(x_left_mid, cy_c)
            canvas.rect("RESONATORS", xa, y_front_base + z0_p, xb, y_front_base + z1_p)
            if cup_zs:
                canvas.line("HIDDEN", lx_c - r_b, y_front_base + zc0, lx_c - r_b, y_front_base + zc1)
                canvas.line("HIDDEN", lx_c + r_b, y_front_base + zc0, lx_c + r_b, y_front_base + zc1)
                canvas.line("HIDDEN", lx_c - r_b, y_front_base + z_blind, lx_c + r_b, y_front_base + z_blind)

    if holes_aa or holes_bb:
        _emit_gb_threaded_holes_section(
            canvas,
            holes_aa,
            holes_bb,
            y_front_base=y_front_base,
            x_left_mid=x_left_mid,
        )
    if bores_aa or bores_bb:
        _emit_port_bores_section(
            canvas,
            bores_aa,
            bores_bb,
            y_front_base=y_front_base,
            x_left_mid=x_left_mid,
        )
