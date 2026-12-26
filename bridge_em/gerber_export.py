"""Production Gerber RS-274X (.gtl/.gbl/.gts/.gbs/.gto/.gko) & Excellon 2 Drill (.drl) Exporter.

Generates fab-ready PCB fabrication files directly from ``Filter3DModel`` via the single-source
``extract_pcb_fabrication_data`` extractor for microstrip & SIW filters:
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
    Filter3DModel,
    PolygonPrismPrimitive3D,
    _ensure_ccw_polygon_2d,
)
from bridge_em.pcb_fabrication_data import (
    _collect_cpwg_launch_features,
    _prim_xy_bounds,
    _rects_overlap,
    extract_pcb_fabrication_data,
    is_planar_pcb_model,
)

__all__ = [
    "_collect_cpwg_launch_features",
    "_prim_xy_bounds",
    "export_pcb_gerber_bundle",
    "is_planar_pcb_model",
]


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


def export_pcb_gerber_bundle(model: Filter3DModel) -> dict[str, Any]:
    """Export complete fab-ready Gerber RS-274X + Excellon 2 drill package for microstrip & SIW filters."""
    if not is_planar_pcb_model(model):
        raise ValueError(
            f"PCB Gerber export is only supported for planar microstrip and SIW filters, not '{model.filter_kind}'."
        )

    fab = extract_pcb_fabrication_data(model)
    (bx0, by0), (bx1, by1) = fab.board_bounds_xy_mm
    all_top_vias = fab.all_top_vias_xy_d_mm
    probe_bores = fab.probe_bores_xy_rpin_rap_mm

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
    for poly in fab.cpwg_taper_polys:
        _emit_gerber_region(gtl, poly)
    if fab.emit_extra_cpwg_ground_copper:
        for poly in fab.cpwg_ground_polys:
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
    for idx_p, (px_p, py_p, r_pin, r_ap) in enumerate(probe_bores):
        ap_code = 20 + 2 * idx_p
        pad_code = ap_code + 1
        d_anti = 2.0 * float(r_ap)
        d_pin = 2.0 * float(r_pin)
        # Inner PTH capture pad inside bottom anti-pad (ensures copper annular ring with >= 0.12 mm isolation gap)
        d_pad = min(d_anti - 0.12, d_pin + 0.15)
        gbl.write(f"%ADD{ap_code}C,{d_anti:.4f}*%\n")
        if d_pad > d_pin + 0.02:
            gbl.write(f"%ADD{pad_code}C,{d_pad:.4f}*%\n")
        probe_pad_codes.append((ap_code, pad_code if d_pad > d_pin + 0.02 else 0, float(px_p), float(py_p)))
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
    if fab.rf_all_boxes_xy:
        sm_pad = 0.15
        rf_x0 = max(bx0, min(b[0] for b in fab.rf_all_boxes_xy) - sm_pad)
        rf_y0 = max(by0, min(b[1] for b in fab.rf_all_boxes_xy) - sm_pad)
        rf_x1 = min(bx1, max(b[2] for b in fab.rf_all_boxes_xy) + sm_pad)
        rf_y1 = min(by1, max(b[3] for b in fab.rf_all_boxes_xy) + sm_pad)
        _emit_gerber_region(gts, ((rf_x0, rf_y0), (rf_x1, rf_y0), (rf_x1, rf_y1), (rf_x0, rf_y1)))
        gts_open_boxes.append((rf_x0, rf_y0, rf_x1, rf_y1))
    else:
        rf_x0, rf_y0, rf_x1, rf_y1 = bx0 + 0.25, by0 + 0.25, bx1 - 0.25, by1 - 0.25
        _emit_gerber_region(gts, ((rf_x0, rf_y0), (rf_x1, rf_y0), (rf_x1, rf_y1), (rf_x0, rf_y1)))
        gts_open_boxes.append((rf_x0, rf_y0, rf_x1, rf_y1))
    for poly in fab.cpwg_ground_polys:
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
    for idx_p, (px_p, py_p, _r_pin, r_ap) in enumerate(probe_bores):
        ap_code = 30 + idx_p
        d_open = round(2.0 * float(r_ap) + 0.20, 4)
        gbs.write(f"%ADD{ap_code}C,{d_open:.4f}*%\n")
        gbs_probe_codes.append((ap_code, float(px_p), float(py_p)))
    gbs.write("D10*\n")
    for poly in fab.bottom_launch_reliefs:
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
    for idx_lp, lp in enumerate(fab.edge_launch_ports[:2], start=1):
        pid_low = str(lp["part_id"]).lower()
        dig = "1" if ("in" in pid_low or "1" in pid_low or idx_lp == 1) else "2"
        if any(t[0] == dig for t in port_targets):
            dig = "2" if dig == "1" else "1"
        ax = bx0 if lp["side"] == "left" else bx1
        port_targets.append((dig, ax, float(lp["yc"]), str(lp["side"])))
    if not port_targets and probe_bores:
        for idx_pr, (px_c, py_c, _r_pin, _r_ap) in enumerate(probe_bores[:2], start=1):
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

    # 7. Excellon 2 Drill File (.drl) — driven 1:1 by fab.drill_tools and fab.all_drills_xy_d_mm
    drl = io.StringIO()
    drl.write("M48\n")
    drl.write("FMAT,2\n")
    drl.write("; RF_FilterDesigner Excellon 2 Plated Through-Hole Drill File\n")
    drl.write("METRIC,TZ\n")
    all_drills = fab.all_drills_xy_d_mm
    drill_diams = [float(t["diameter_mm"]) for t in fab.drill_tools]
    for t in fab.drill_tools:
        drl.write(f"{t['tool']}C{float(t['diameter_mm']):.4f}\n")
    drl.write("%\n")
    drl.write("G90\n")
    drl.write("G05\n")
    for t in fab.drill_tools:
        d_v = float(t["diameter_mm"])
        drl.write(f"{t['tool']}\n")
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
            "drill_tools": [dict(t) for t in fab.drill_tools],
            "layers": list(files.keys()),
            "soldermask_relief_enabled": True,
            "edge_launch_port_count": len(fab.edge_launch_ports),
            "cpwg_stitch_via_count": len(fab.cpwg_vias_xy_d_mm),
            "cpwg_vias_xy_d_mm": list(fab.cpwg_vias_xy_d_mm),
            "cpwg_ground_pads_xy": list(fab.cpwg_ground_pads_xy),
            "pth_vias_xy_d_mm": list(fab.pth_vias_xy_d_mm),
            "probe_bores_xy_rpin_rap_mm": list(fab.probe_bores_xy_rpin_rap_mm),
        },
    }
