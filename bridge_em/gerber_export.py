"""Production Gerber RS-274X (.gtl/.gbl/.gts/.gbs/.gto/.gko) & Excellon 2 Drill (.drl) Exporter.

Generates fab-ready PCB fabrication files directly from ``Filter3DModel`` for microstrip & SIW filters:
  * ``top_copper.gtl``      — Top copper (regions G36/G37, edge-launch SMA/2.92mm CPWG pads & via pads)
  * ``bottom_ground.gbl``   — Continuous bottom copper ground plane (+ LPC anti-pads for coax probes)
  * ``top_soldermask.gts``  — Top soldermask relief opening over RF traces/resonators/SMA launch pads
  * ``bottom_soldermask.gbs``— Bottom soldermask relief over SMA ground tabs & coax probe pads
  * ``top_silkscreen.gto``  — Top silkscreen orientation ticks & P1/P2 port markers
  * ``board_outline.gko``   — Routing board profile (0.15 mm stroke)
  * ``drill_vias.drl``      — Excellon 2 metric drill file with tool table T01..Tn & exact X/Y hits
"""

from __future__ import annotations

import io
from typing import Any

from bridge_em.geometry_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    PolygonPrismPrimitive3D,
    _ensure_ccw_polygon_2d,
)


def _fmt_gerber_coord(val_mm: float) -> str:
    """Format millimetre coordinate to RS-274X 3.5 integer units (1e-5 mm resolution)."""
    return f"{round(val_mm * 100_000.0):d}"


def _emit_gerber_region(buf: io.StringIO, pts_xy: list[tuple[float, float]] | tuple[tuple[float, float], ...]) -> None:
    if len(pts_xy) < 3:
        return
    ccw = _ensure_ccw_polygon_2d(pts_xy)
    buf.write("G36*\n")
    buf.write(f"X{_fmt_gerber_coord(ccw[0][0])}Y{_fmt_gerber_coord(ccw[0][1])}D02*\n")
    buf.writelines(f"X{_fmt_gerber_coord(x)}Y{_fmt_gerber_coord(y)}D01*\n" for x, y in ccw[1:])
    buf.write(f"X{_fmt_gerber_coord(ccw[0][0])}Y{_fmt_gerber_coord(ccw[0][1])}D01*\n")
    buf.write("G37*\n")


def _prim_xy_bounds(prim: Any) -> tuple[float, float, float, float] | None:
    if isinstance(prim, PolygonPrismPrimitive3D) and prim.points_xy:
        xs = [float(p[0]) for p in prim.points_xy]
        ys = [float(p[1]) for p in prim.points_xy]
        return (min(xs), min(ys), max(xs), max(ys))
    if isinstance(prim, BoxPrimitive3D):
        return (float(prim.x_min), float(prim.y_min), float(prim.x_max), float(prim.y_max))
    return None


def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _emit_gerber_stroke(buf: io.StringIO, x0: float, y0: float, x1: float, y1: float) -> None:
    buf.write(f"X{_fmt_gerber_coord(x0)}Y{_fmt_gerber_coord(y0)}D02*\n")
    buf.write(f"X{_fmt_gerber_coord(x1)}Y{_fmt_gerber_coord(y1)}D01*\n")


def _emit_silk_glyph(buf: io.StringIO, ch: str, ox: float, oy: float, w: float, h: float) -> None:
    """Emit minimal RS-274X vector strokes for port markers ('P', '1', '2')."""
    if ch == "P":
        _emit_gerber_stroke(buf, ox, oy, ox, oy + h)
        _emit_gerber_stroke(buf, ox, oy + h, ox + w, oy + h)
        _emit_gerber_stroke(buf, ox + w, oy + h, ox + w, oy + 0.5 * h)
        _emit_gerber_stroke(buf, ox + w, oy + 0.5 * h, ox, oy + 0.5 * h)
    elif ch == "1":
        _emit_gerber_stroke(buf, ox + 0.5 * w, oy, ox + 0.5 * w, oy + h)
        _emit_gerber_stroke(buf, ox + 0.2 * w, oy + 0.8 * h, ox + 0.5 * w, oy + h)
    elif ch == "2":
        _emit_gerber_stroke(buf, ox, oy + h, ox + w, oy + h)
        _emit_gerber_stroke(buf, ox + w, oy + h, ox + w, oy + 0.5 * h)
        _emit_gerber_stroke(buf, ox + w, oy + 0.5 * h, ox, oy + 0.5 * h)
        _emit_gerber_stroke(buf, ox, oy + 0.5 * h, ox, oy)
        _emit_gerber_stroke(buf, ox, oy, ox + w, oy)


def is_planar_pcb_model(model: Filter3DModel) -> bool:
    """Return True if ``model`` is a planar microstrip, SIW, or microstrip-stub bandstop PCB filter."""
    kind = str(model.filter_kind)
    if kind == "siw_cavity" or kind.startswith("microstrip_"):
        return True
    if kind == "bandstop_notch":
        meta = model.metadata or {}
        style = str(meta.get("style") or meta.get("implementation_style") or "")
        return style == "microstrip_stub"
    return False


def _collect_cpwg_launch_features(
    *,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    rf_boxes: list[tuple[float, float, float, float]],
    edge_launch_ports: list[dict[str, Any]],
    existing_vias: list[tuple[float, float, float]],
    process_tier: str = "rf_precision_pcb",
) -> dict[str, Any]:
    """Synthesize non-colliding CPWG edge-launch ground pads, mmWave signal-pin tapers & stitching vias."""
    work_rf_boxes = list(rf_boxes)
    ports = [dict(lp) for lp in edge_launch_ports]

    taper_pad_polys: list[tuple[tuple[float, float], ...]] = []
    taper_wing_pairs: list[
        tuple[str, tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]
    ] = []
    for lp in ports:
        w_f = float(lp["w"])
        yc = float(lp["yc"])
        is_left = lp["side"] == "left"
        launch_len = min(2.2, max(0.75, 0.70 * float(lp["len"])))
        lx0 = bx0 if is_left else (bx1 - launch_len)
        lx1 = (bx0 + launch_len) if is_left else bx1
        g_cpwg = max(0.20, min(0.45, 0.35 * max(w_f, 0.50)))
        w_land = w_f

        # Optional tapered launch pad for ultra-narrow mmWave feeds (w_f < 0.45 mm -> 0.50 mm 2.92mm pin land)
        if w_f < 0.45 and launch_len >= 0.75:
            w_land = min(0.55, max(w_f + 0.12, 0.48))
            t_len = min(0.45, 0.45 * launch_len)
            if is_left:
                t_poly: tuple[tuple[float, float], ...] = (
                    (bx0, yc - 0.5 * w_land),
                    (bx0 + t_len, yc - 0.5 * w_f),
                    (bx0 + t_len, yc + 0.5 * w_f),
                    (bx0, yc + 0.5 * w_land),
                )
                wing_neg: tuple[tuple[float, float], ...] = (
                    (bx0, yc - 0.5 * w_land),
                    (bx0 + t_len, yc - 0.5 * w_f),
                    (bx0, yc - 0.5 * w_f),
                )
                wing_pos: tuple[tuple[float, float], ...] = (
                    (bx0, yc + 0.5 * w_f),
                    (bx0 + t_len, yc + 0.5 * w_f),
                    (bx0, yc + 0.5 * w_land),
                )
                work_rf_boxes.append((bx0, yc - 0.5 * w_land, bx0 + t_len, yc + 0.5 * w_land))
            else:
                t_poly = (
                    (bx1 - t_len, yc - 0.5 * w_f),
                    (bx1, yc - 0.5 * w_land),
                    (bx1, yc + 0.5 * w_land),
                    (bx1 - t_len, yc + 0.5 * w_f),
                )
                wing_neg = (
                    (bx1 - t_len, yc - 0.5 * w_f),
                    (bx1, yc - 0.5 * w_land),
                    (bx1, yc - 0.5 * w_f),
                )
                wing_pos = (
                    (bx1 - t_len, yc + 0.5 * w_f),
                    (bx1, yc + 0.5 * w_f),
                    (bx1, yc + 0.5 * w_land),
                )
                work_rf_boxes.append((bx1 - t_len, yc - 0.5 * w_land, bx1, yc + 0.5 * w_land))
            taper_pad_polys.append(t_poly)
            taper_wing_pairs.append((str(lp.get("part_id", "port")), wing_neg, wing_pos))

        lp["launch_len"] = launch_len
        lp["lx0"] = lx0
        lp["lx1"] = lx1
        lp["g_cpwg"] = g_cpwg
        lp["half_sig"] = 0.5 * max(w_f, w_land, 0.50)

    cpwg_ground_polys: list[tuple[tuple[float, float], ...]] = []
    cpwg_ground_boxes: list[tuple[float, float, float, float]] = []
    cpwg_vias: list[tuple[float, float, float]] = []
    bottom_launch_reliefs: list[tuple[tuple[float, float], ...]] = []
    min_tier_drill = {"standard_pcb": 0.20, "rf_precision_pcb": 0.15, "thin_film": 0.075}.get(
        str(process_tier or "rf_precision_pcb"),
        0.15,
    )

    for lp_idx, lp in enumerate(ports):
        w_f = float(lp["w"])
        yc = float(lp["yc"])
        launch_len = float(lp["launch_len"])
        lx0 = float(lp["lx0"])
        lx1 = float(lp["lx1"])
        g_cpwg = float(lp["g_cpwg"])
        half_sig = float(lp["half_sig"])
        gnd_pad_w = max(0.75, min(1.60, 1.15 * max(w_f, 0.65)))

        for sgn in (-1.0, +1.0):
            if sgn < 0:
                gy1 = yc - half_sig - g_cpwg
                gy0 = max(by0 + 0.12, gy1 - gnd_pad_w)
                for o_idx, other in enumerate(ports):
                    if o_idx == lp_idx or other["side"] != lp["side"]:
                        continue
                    o_yc = float(other["yc"])
                    if o_yc < yc:
                        other_clear_y = o_yc + float(other["half_sig"]) + float(other["g_cpwg"])
                        mid_y = 0.5 * (gy1 + other_clear_y)
                        safe_lo = max(other_clear_y, mid_y + 0.05)
                        if gy0 < safe_lo:
                            gy0 = safe_lo
            else:
                gy0 = yc + half_sig + g_cpwg
                gy1 = min(by1 - 0.12, gy0 + gnd_pad_w)
                for o_idx, other in enumerate(ports):
                    if o_idx == lp_idx or other["side"] != lp["side"]:
                        continue
                    o_yc = float(other["yc"])
                    if o_yc > yc:
                        other_clear_y = o_yc - float(other["half_sig"]) - float(other["g_cpwg"])
                        mid_y = 0.5 * (gy0 + other_clear_y)
                        safe_hi = min(other_clear_y, mid_y - 0.05)
                        if gy1 > safe_hi:
                            gy1 = safe_hi

            if gy1 - gy0 < 0.15:
                continue
            cand_bb = (lx0, gy0, lx1, gy1)
            clr_margin = max(0.0, g_cpwg - 1e-6)
            if any(_rects_overlap(cand_bb, rb, pad=clr_margin) for rb in work_rf_boxes):
                continue
            if any(_rects_overlap(cand_bb, gb, pad=0.02) for gb in cpwg_ground_boxes):
                continue
            cpwg_ground_boxes.append(cand_bb)
            cpwg_ground_polys.append(((lx0, gy0), (lx1, gy0), (lx1, gy1), (lx0, gy1)))
            pad_w_eff = gy1 - gy0
            d_sv = min(0.30, 0.45 * pad_w_eff, pad_w_eff - 0.15)
            n_sv = max(2, min(3, int(launch_len / 0.75) + 1))
            vx_margin = max(0.32, d_sv)
            if d_sv >= max(0.15, min_tier_drill) - 1e-6 and lx1 - lx0 > 2.0 * vx_margin:
                for iv in range(n_sv):
                    t_v = iv / max(1, n_sv - 1)
                    vx = (lx0 + vx_margin) + t_v * ((lx1 - vx_margin) - (lx0 + vx_margin))
                    vy = 0.5 * (gy0 + gy1)
                    if all(
                        (vx - ex) ** 2 + (vy - ey) ** 2 > (d_sv + 0.15) ** 2
                        for ex, ey, _ in (*existing_vias, *cpwg_vias)
                    ):
                        cpwg_vias.append((vx, vy, round(d_sv, 4)))

        bm_half_y = half_sig + g_cpwg + gnd_pad_w
        b_y0 = max(by0 + 0.10, yc - bm_half_y)
        b_y1 = min(by1 - 0.10, yc + bm_half_y)
        bottom_launch_reliefs.append(((lx0, b_y0), (lx1, b_y0), (lx1, b_y1), (lx0, b_y1)))

    return {
        "taper_polys": taper_pad_polys,
        "taper_wing_pairs": taper_wing_pairs,
        "ground_polys": cpwg_ground_polys,
        "ground_boxes": cpwg_ground_boxes,
        "cpwg_vias": cpwg_vias,
        "bottom_launch_reliefs": bottom_launch_reliefs,
        "rf_boxes_with_tapers": work_rf_boxes,
    }


def export_pcb_gerber_bundle(model: Filter3DModel) -> dict[str, Any]:
    """Export complete fab-ready Gerber RS-274X + Excellon 2 drill package for microstrip & SIW filters."""
    if not is_planar_pcb_model(model):
        raise ValueError(
            f"PCB Gerber export is only supported for planar microstrip and SIW filters, not '{model.filter_kind}'."
        )

    meta = model.metadata
    board = meta.get("board_bounds_xy_mm")
    if board is not None:
        (bx0, by0), (bx1, by1) = board
    else:
        bmin, bmax = model.bounding_box_mm
        bx0, by0, bx1, by1 = float(bmin[0]), float(bmin[1]), float(bmax[0]), float(bmax[1])
    bx0, by0, bx1, by1 = float(bx0), float(by0), float(bx1), float(by1)

    via_hits: list[tuple[float, float, float]] = [
        (float(x), float(y), float(d)) for x, y, d in (meta.get("via_hits_xy_d_mm") or ())
    ]
    probe_specs: list[dict[str, Any]] = list(meta.get("probe_specs") or ())

    existing_gnd_parts = [p for p in model.parts if p.id.startswith("cpwg_gnd_pad_")]
    existing_taper_parts = [p for p in model.parts if p.id.startswith("cpwg_pin_taper_")]
    existing_stitch_parts = [p for p in model.parts if p.id.startswith("cpwg_stitch_via_")]

    # Collect top-layer base RF copper primitives (excluding 3D CPWG launch pads/tapers so deduplication is 1:1)
    base_rf_boxes: list[tuple[float, float, float, float]] = []
    rf_all_boxes: list[tuple[float, float, float, float]] = []
    edge_launch_ports: list[dict[str, Any]] = []
    for part in model.parts:
        if part.category not in ("copper_trace", "port"):
            continue
        is_cpwg_gnd = part.id.startswith("cpwg_gnd_pad_")
        is_cpwg_taper = part.id.startswith("cpwg_pin_taper_")
        for prim in part.primitives:
            bb = _prim_xy_bounds(prim)
            if bb is None:
                continue
            if not is_cpwg_gnd:
                rf_all_boxes.append(bb)
            if not is_cpwg_gnd and not is_cpwg_taper:
                base_rf_boxes.append(bb)
            if part.category == "port":
                px0, py0, px1, py1 = bb
                touches_left = abs(px0 - bx0) <= 0.25
                touches_right = abs(px1 - bx1) <= 0.25
                if touches_left or touches_right:
                    edge_launch_ports.append(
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

    # Fallback for microstrip models whose continuous through-line is tagged copper_trace (e.g. microstrip_stub bandstop)
    if not edge_launch_ports:
        for p_idx, pspec in enumerate(meta.get("port_specs") or (), start=1):
            if not isinstance(pspec, dict) or str(pspec.get("kind", "")) != "microstrip":
                continue
            pside = str(pspec.get("side", ""))
            if pside not in ("-x", "+x"):
                continue
            w_p = max(0.05, float(pspec.get("width_mm") or meta.get("feed_width_mm") or 0.5))
            yc_p = float(pspec.get("y_center", 0.0))
            lead_p = min(2.2, max(0.75, 0.15 * max(1.0, bx1 - bx0)))
            if pside == "-x":
                px0, px1, side_lbl = bx0, min(bx1, bx0 + lead_p), "left"
            else:
                px0, px1, side_lbl = max(bx0, bx1 - lead_p), bx1, "right"
            edge_launch_ports.append(
                {
                    "part_id": str(pspec.get("name") or f"port{p_idx}"),
                    "side": side_lbl,
                    "x0": px0,
                    "x1": px1,
                    "yc": yc_p,
                    "w": w_p,
                    "len": max(0.1, px1 - px0),
                }
            )

    cpwg_feat = _collect_cpwg_launch_features(
        bx0=bx0,
        by0=by0,
        bx1=bx1,
        by1=by1,
        rf_boxes=base_rf_boxes,
        edge_launch_ports=edge_launch_ports,
        existing_vias=via_hits,
        process_tier=str(meta.get("process_tier") or "rf_precision_pcb"),
    )

    if existing_taper_parts:
        # 3D model already carries cpwg_pin_taper_* parts; model.parts loop emits them into .gtl
        taper_pad_polys: list[tuple[tuple[float, float], ...]] = []
    else:
        taper_pad_polys = list(cpwg_feat["taper_polys"])
        rf_all_boxes = list(cpwg_feat["rf_boxes_with_tapers"])

    emit_extra_cpwg_ground_gtl = not bool(existing_gnd_parts)
    if existing_gnd_parts:
        cpwg_ground_polys: list[tuple[tuple[float, float], ...]] = []
        cpwg_ground_boxes: list[tuple[float, float, float, float]] = []
        for gp in existing_gnd_parts:
            for prim in gp.primitives:
                bb = _prim_xy_bounds(prim)
                if bb is not None:
                    cpwg_ground_boxes.append(bb)
                if isinstance(prim, PolygonPrismPrimitive3D):
                    cpwg_ground_polys.append(tuple((float(x), float(y)) for x, y in prim.points_xy))
                elif isinstance(prim, BoxPrimitive3D):
                    cpwg_ground_polys.append(
                        ((prim.x_min, prim.y_min), (prim.x_max, prim.y_min), (prim.x_max, prim.y_max), (prim.x_min, prim.y_max))
                    )
    else:
        cpwg_ground_polys = list(cpwg_feat["ground_polys"])
        cpwg_ground_boxes = list(cpwg_feat["ground_boxes"])

    if existing_stitch_parts:
        # Deduplicate 3D cpwg_stitch_via_* primitives against via_hits so .gtl pads and .drl drills never double-hit
        raw_stitch_vias: list[tuple[float, float, float]] = []
        for sp in existing_stitch_parts:
            for prim in sp.primitives:
                if isinstance(prim, CylinderPrimitive3D):
                    raw_stitch_vias.append(
                        (
                            float(prim.center_start[0]),
                            float(prim.center_start[1]),
                            round(2.0 * float(prim.radius), 4),
                        )
                    )
        cpwg_vias: list[tuple[float, float, float]] = []
        for vx, vy, vd in raw_stitch_vias:
            if all((vx - ex) ** 2 + (vy - ey) ** 2 > 1e-6 for ex, ey, _ in (*via_hits, *cpwg_vias)):
                cpwg_vias.append((vx, vy, vd))
        # Ensure via_hits has no duplicate entries already matching existing_stitch_parts if metadata overlapped
        via_hits = [
            (vx, vy, vd)
            for vx, vy, vd in via_hits
            if all((vx - sx) ** 2 + (vy - sy) ** 2 > 1e-6 for sx, sy, _ in raw_stitch_vias)
        ]
        for vx, vy, vd in raw_stitch_vias:
            if all((vx - ex) ** 2 + (vy - ey) ** 2 > 1e-6 for ex, ey, _ in (*via_hits, *cpwg_vias)):
                cpwg_vias.append((vx, vy, vd))
    else:
        cpwg_vias = list(cpwg_feat["cpwg_vias"])

    bottom_launch_reliefs: list[tuple[tuple[float, float], ...]] = list(cpwg_feat["bottom_launch_reliefs"])

    all_top_vias = list(via_hits) + list(cpwg_vias)

    # 1. Top Copper (.gtl)
    gtl = io.StringIO()
    gtl.write("G04 RF_FilterDesigner Gerber RS-274X Top Copper Layer (mm)*\n")
    gtl.write("%FSLAX35Y35*%\n")
    gtl.write("%MOMM*%\n")
    gtl.write("G01*\n")
    gtl.write("%LPD*%\n")
    # Define circular capture-pad apertures for distinct via diameters (pad = d + 0.15 mm annular ring)
    via_diams = sorted({round(d, 4) for _, _, d in all_top_vias})
    ap_map: dict[float, int] = {}
    for idx_d, d_v in enumerate(via_diams, start=11):
        pad_d = round(d_v + 0.15, 4)
        ap_map[d_v] = idx_d
        gtl.write(f"%ADD{idx_d}C,{pad_d:.4f}*%\n")
    gtl.write("%ADD10C,0.0500*%\n")
    gtl.write("D10*\n")

    # Emit positive copper trace & port polygons
    for part in model.parts:
        if part.category not in ("copper_trace", "port"):
            continue
        for prim in part.primitives:
            if isinstance(prim, PolygonPrismPrimitive3D):
                _emit_gerber_region(gtl, prim.points_xy)
            elif isinstance(prim, BoxPrimitive3D):
                _emit_gerber_region(
                    gtl,
                    ((prim.x_min, prim.y_min), (prim.x_max, prim.y_min), (prim.x_max, prim.y_max), (prim.x_min, prim.y_max)),
                )

    # Emit edge-launch tapered transition pads & CPWG ground pads (only if not already emitted from model.parts)
    for poly in taper_pad_polys:
        _emit_gerber_region(gtl, poly)
    if emit_extra_cpwg_ground_gtl:
        for poly in cpwg_ground_polys:
            _emit_gerber_region(gtl, poly)

    # Flash via capture pads on top copper
    for d_v, d_code in ap_map.items():
        gtl.write(f"D{d_code}*\n")
        for vx, vy, vd in all_top_vias:
            if abs(round(vd, 4) - d_v) < 1e-6:
                gtl.write(f"X{_fmt_gerber_coord(vx)}Y{_fmt_gerber_coord(vy)}D03*\n")

    # Clear top-metal capacitive cross-coupling slots using LPC polarity!
    slot_parts = [p for p in model.parts if p.id.startswith("siw_cross_slot_")]
    if slot_parts:
        gtl.write("%LPC*%\n")
        gtl.write("D10*\n")
        for sp in slot_parts:
            for prim in sp.primitives:
                if isinstance(prim, PolygonPrismPrimitive3D):
                    _emit_gerber_region(gtl, prim.points_xy)
        gtl.write("%LPD*%\n")

    gtl.write("M02*\n")

    # 2. Bottom Ground Plane (.gbl)
    gbl = io.StringIO()
    gbl.write("G04 RF_FilterDesigner Gerber RS-274X Bottom Ground Layer (mm)*\n")
    gbl.write("%FSLAX35Y35*%\n")
    gbl.write("%MOMM*%\n")
    gbl.write("G01*\n")
    gbl.write("%LPD*%\n")
    gbl.write("%ADD10C,0.0500*%\n")
    probe_pad_codes: list[tuple[int, int, float, float]] = []
    for idx_p, pr in enumerate(probe_specs):
        ap_code = 20 + 2 * idx_p
        pad_code = ap_code + 1
        d_anti = 2.0 * float(pr["r_antipad"])
        d_pin = 2.0 * float(pr["r_pin"])
        # Inner PTH capture pad inside bottom anti-pad (ensures copper annular ring with >= 0.12 mm isolation gap)
        d_pad = min(d_anti - 0.12, d_pin + 0.15)
        gbl.write(f"%ADD{ap_code}C,{d_anti:.4f}*%\n")
        if d_pad > d_pin + 0.02:
            gbl.write(f"%ADD{pad_code}C,{d_pad:.4f}*%\n")
        probe_pad_codes.append((ap_code, pad_code if d_pad > d_pin + 0.02 else 0, float(pr["cx"]), float(pr["cy"])))
    gbl.write("D10*\n")
    _emit_gerber_region(gbl, ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)))
    if probe_pad_codes:
        gbl.write("%LPC*%\n")
        for ap_code, _pad_code, px, py in probe_pad_codes:
            gbl.write(f"D{ap_code}*\n")
            gbl.write(f"X{_fmt_gerber_coord(px)}Y{_fmt_gerber_coord(py)}D03*\n")
        gbl.write("%LPD*%\n")
        for _ap_code, pad_code, px, py in probe_pad_codes:
            if pad_code:
                gbl.write(f"D{pad_code}*\n")
                gbl.write(f"X{_fmt_gerber_coord(px)}Y{_fmt_gerber_coord(py)}D03*\n")
    gbl.write("M02*\n")

    # 3. Top Soldermask Relief Layer (.gts) — LPD = Soldermask OPENING (bare ENIG copper, zero green resist over RF!)
    gts = io.StringIO()
    gts.write("G04 RF_FilterDesigner Gerber RS-274X Top Soldermask Relief Layer (mm)*\n")
    gts.write("G04 Positive (LPD) regions open soldermask over RF resonators, gaps & edge-launch SMA pads*\n")
    gts.write("%FSLAX35Y35*%\n")
    gts.write("%MOMM*%\n")
    gts.write("G01*\n")
    gts.write("%LPD*%\n")
    gts.write("%ADD10C,0.0500*%\n")
    gts.write("D10*\n")
    gts_open_boxes: list[tuple[float, float, float, float]] = []
    if rf_all_boxes:
        sm_pad = 0.15
        rf_x0 = max(bx0, min(b[0] for b in rf_all_boxes) - sm_pad)
        rf_y0 = max(by0, min(b[1] for b in rf_all_boxes) - sm_pad)
        rf_x1 = min(bx1, max(b[2] for b in rf_all_boxes) + sm_pad)
        rf_y1 = min(by1, max(b[3] for b in rf_all_boxes) + sm_pad)
        _emit_gerber_region(gts, ((rf_x0, rf_y0), (rf_x1, rf_y0), (rf_x1, rf_y1), (rf_x0, rf_y1)))
        gts_open_boxes.append((rf_x0, rf_y0, rf_x1, rf_y1))
    else:
        rf_x0, rf_y0, rf_x1, rf_y1 = bx0 + 0.25, by0 + 0.25, bx1 - 0.25, by1 - 0.25
        _emit_gerber_region(gts, ((rf_x0, rf_y0), (rf_x1, rf_y0), (rf_x1, rf_y1), (rf_x0, rf_y1)))
        gts_open_boxes.append((rf_x0, rf_y0, rf_x1, rf_y1))
    for poly in cpwg_ground_polys:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        ox0, oy0 = max(bx0, min(xs) - 0.08), max(by0, min(ys) - 0.08)
        ox1, oy1 = min(bx1, max(xs) + 0.08), min(by1, max(ys) + 0.08)
        _emit_gerber_region(gts, ((ox0, oy0), (ox1, oy0), (ox1, oy1), (ox0, oy1)))
        gts_open_boxes.append((ox0, oy0, ox1, oy1))
    gts.write("M02*\n")

    # 4. Bottom Soldermask Relief Layer (.gbs) — opens SMA ground solder tabs & bottom coax probe pads
    gbs = io.StringIO()
    gbs.write("G04 RF_FilterDesigner Gerber RS-274X Bottom Soldermask Relief Layer (mm)*\n")
    gbs.write("%FSLAX35Y35*%\n")
    gbs.write("%MOMM*%\n")
    gbs.write("G01*\n")
    gbs.write("%LPD*%\n")
    gbs.write("%ADD10C,0.0500*%\n")
    gbs_probe_codes: list[tuple[int, float, float]] = []
    for idx_p, pr in enumerate(probe_specs):
        ap_code = 30 + idx_p
        d_open = round(2.0 * float(pr["r_antipad"]) + 0.20, 4)
        gbs.write(f"%ADD{ap_code}C,{d_open:.4f}*%\n")
        gbs_probe_codes.append((ap_code, float(pr["cx"]), float(pr["cy"])))
    gbs.write("D10*\n")
    for poly in bottom_launch_reliefs:
        _emit_gerber_region(gbs, poly)
    for ap_code, px, py in gbs_probe_codes:
        gbs.write(f"D{ap_code}*\n")
        gbs.write(f"X{_fmt_gerber_coord(px)}Y{_fmt_gerber_coord(py)}D03*\n")
    gbs.write("M02*\n")

    # 5. Top Silkscreen Legend (.gto) — collision-checked corner alignment ticks + port-proximity P1/P2 markers
    gto = io.StringIO()
    gto.write("G04 RF_FilterDesigner Gerber RS-274X Top Silkscreen Legend (mm)*\n")
    gto.write("%FSLAX35Y35*%\n")
    gto.write("%MOMM*%\n")
    gto.write("G01*\n")
    gto.write("%LPD*%\n")
    gto.write("%ADD10C,0.1500*%\n")
    gto.write("D10*\n")
    tick = min(1.0, 0.12 * min(bx1 - bx0, by1 - by0))
    inset = 0.25

    def _seg_clear_of_soldermask(x0: float, y0: float, x1: float, y1: float) -> bool:
        s_bb = (min(x0, x1) - 0.08, min(y0, y1) - 0.08, max(x0, x1) + 0.08, max(y0, y1) + 0.08)
        return not any(_rects_overlap(s_bb, ob, pad=0.15) for ob in gts_open_boxes)

    # 4 corner registration L-ticks (only emit strokes strictly clear of top_soldermask.gts openings!)
    corner_segs = (
        (bx0 + inset, by0 + inset, bx0 + inset + tick, by0 + inset),
        (bx0 + inset, by0 + inset, bx0 + inset, by0 + inset + tick),
        (bx1 - inset, by0 + inset, bx1 - inset - tick, by0 + inset),
        (bx1 - inset, by0 + inset, bx1 - inset, by0 + inset + tick),
        (bx0 + inset, by1 - inset, bx0 + inset + tick, by1 - inset),
        (bx0 + inset, by1 - inset, bx0 + inset, by1 - inset - tick),
        (bx1 - inset, by1 - inset, bx1 - inset - tick, by1 - inset),
        (bx1 - inset, by1 - inset, bx1 - inset, by1 - inset - tick),
    )
    for sx0, sy0, sx1, sy1 in corner_segs:
        if _seg_clear_of_soldermask(sx0, sy0, sx1, sy1):
            _emit_gerber_stroke(gto, sx0, sy0, sx1, sy1)

    # Port P1/P2 labels placed by Euclidean proximity to actual port locations (edge-launch OR coax_probe)
    # and strictly collision-checked against ALL top_soldermask.gts openings (zero ink on bare copper/SMA pads!)
    gw, gh, gsp = 0.50, 0.80, 0.20
    lbl_w = 2.0 * gw + gsp
    placed_silk_boxes: list[tuple[float, float, float, float]] = []

    def _can_place_silk(x0: float, y0: float) -> bool:
        if x0 < bx0 + 0.25 or x0 + lbl_w > bx1 - 0.25 or y0 < by0 + 0.25 or y0 + gh > by1 - 0.25:
            return False
        cand = (x0, y0, x0 + lbl_w, y0 + gh)
        if any(_rects_overlap(cand, ob, pad=0.15) for ob in gts_open_boxes):
            return False
        if any(_rects_overlap(cand, sb, pad=0.20) for sb in placed_silk_boxes):
            return False
        return True

    def _try_place_port_label(digit: str, anchor_x: float, anchor_y: float, candidates: list[tuple[float, float]]) -> None:
        ordered = sorted(
            candidates,
            key=lambda p: ((p[0] + 0.5 * lbl_w - anchor_x) ** 2 + (p[1] + 0.5 * gh - anchor_y) ** 2),
        )
        for lx, ly in ordered:
            if _can_place_silk(lx, ly):
                _emit_silk_glyph(gto, "P", lx, ly, gw, gh)
                _emit_silk_glyph(gto, digit, lx + gw + gsp, ly, gw, gh)
                placed_silk_boxes.append((lx, ly, lx + lbl_w, ly + gh))
                return

    port_targets: list[tuple[str, float, float, str]] = []
    for idx_lp, lp in enumerate(edge_launch_ports[:2], start=1):
        pid_low = str(lp["part_id"]).lower()
        dig = "1" if ("in" in pid_low or "1" in pid_low or idx_lp == 1) else "2"
        if any(t[0] == dig for t in port_targets):
            dig = "2" if dig == "1" else "1"
        ax = bx0 if lp["side"] == "left" else bx1
        port_targets.append((dig, ax, float(lp["yc"]), str(lp["side"])))
    if not port_targets and probe_specs:
        for idx_pr, pr in enumerate(probe_specs[:2], start=1):
            px_c, py_c = float(pr["cx"]), float(pr["cy"])
            side = "left" if (px_c - bx0) <= (bx1 - px_c) else "right"
            port_targets.append((str(idx_pr), px_c, py_c, side))

    for dig, ax, yc, side in port_targets:
        x_edge = (bx0 + 0.40) if side == "left" else (bx1 - 0.40 - lbl_w)
        x_inward = (bx0 + 2.65) if side == "left" else (bx1 - 2.65 - lbl_w)
        x_near = max(bx0 + 0.35, min(bx1 - 0.35 - lbl_w, ax - 0.5 * lbl_w))
        cands = [
            (x_edge, by1 - 0.35 - gh),
            (x_edge, by0 + 0.35),
            (x_inward, by1 - 0.35 - gh),
            (x_inward, by0 + 0.35),
            (x_near, by1 - 0.35 - gh),
            (x_near, by0 + 0.35),
            (x_edge, yc + 1.2),
            (x_edge, yc - 1.2 - gh),
        ]
        _try_place_port_label(dig, ax, yc, cands)
    gto.write("M02*\n")

    # 6. Board Outline (.gko)
    gko = io.StringIO()
    gko.write("G04 RF_FilterDesigner Gerber RS-274X Board Outline (mm)*\n")
    gko.write("%FSLAX35Y35*%\n")
    gko.write("%MOMM*%\n")
    gko.write("G01*\n")
    gko.write("%LPD*%\n")
    gko.write("%ADD10C,0.1500*%\n")
    gko.write("D10*\n")
    gko.write(f"X{_fmt_gerber_coord(bx0)}Y{_fmt_gerber_coord(by0)}D02*\n")
    gko.write(f"X{_fmt_gerber_coord(bx1)}Y{_fmt_gerber_coord(by0)}D01*\n")
    gko.write(f"X{_fmt_gerber_coord(bx1)}Y{_fmt_gerber_coord(by1)}D01*\n")
    gko.write(f"X{_fmt_gerber_coord(bx0)}Y{_fmt_gerber_coord(by1)}D01*\n")
    gko.write(f"X{_fmt_gerber_coord(bx0)}Y{_fmt_gerber_coord(by0)}D01*\n")
    gko.write("M02*\n")

    # 7. Excellon 2 Drill File (.drl) — includes SIW/interdigital vias + edge-launch CPWG stitching vias + coax probes
    drl = io.StringIO()
    drl.write("M48\n")
    drl.write("FMAT,2\n")
    drl.write("; RF_FilterDesigner Excellon 2 Plated Through-Hole Drill File\n")
    drl.write("METRIC,TZ\n")
    all_drills: list[tuple[float, float, float]] = list(all_top_vias)
    for pr in probe_specs:
        all_drills.append((float(pr["cx"]), float(pr["cy"]), round(2.0 * float(pr["r_pin"]), 4)))
    drill_diams = sorted({round(d, 4) for _, _, d in all_drills})
    tool_map: dict[float, int] = {}
    for idx_t, d_v in enumerate(drill_diams, start=1):
        tool_map[d_v] = idx_t
        drl.write(f"T{idx_t:02d}C{d_v:.4f}\n")
    drl.write("%\n")
    drl.write("G90\n")
    drl.write("G05\n")
    for d_v, t_num in tool_map.items():
        drl.write(f"T{t_num:02d}\n")
        for hx, hy, hd in all_drills:
            if abs(round(hd, 4) - d_v) < 1e-6:
                drl.write(f"X{hx:.4f}Y{hy:.4f}\n")
    drl.write("T00\n")
    drl.write("M30\n")

    files = {
        "top_copper.gtl": gtl.getvalue(),
        "bottom_ground.gbl": gbl.getvalue(),
        "top_soldermask.gts": gts.getvalue(),
        "bottom_soldermask.gbs": gbs.getvalue(),
        "top_silkscreen.gto": gto.getvalue(),
        "board_outline.gko": gko.getvalue(),
        "drill_vias.drl": drl.getvalue(),
    }
    return {
        "files": files,
        "summary": {
            "board_x_mm": round(bx1 - bx0, 3),
            "board_y_mm": round(by1 - by0, 3),
            "drill_hole_count": len(all_drills),
            "drill_tools_mm": drill_diams,
            "layers": list(files.keys()),
            "soldermask_relief_enabled": True,
            "edge_launch_port_count": len(edge_launch_ports),
            "cpwg_stitch_via_count": len(cpwg_vias),
            "cpwg_vias_xy_d_mm": [
                (round(vx, 4), round(vy, 4), round(vd, 4)) for vx, vy, vd in cpwg_vias
            ],
            "cpwg_ground_pads_xy": [
                (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))
                for x0, y0, x1, y1 in cpwg_ground_boxes
            ],
        },
    }
