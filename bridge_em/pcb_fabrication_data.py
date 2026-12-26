"""Canonical Single-Source PCB / SIW Fabrication Geometry & Drill Extractor.

Derives all planar microstrip, SIW, and microstrip-stub bandstop manufacturing primitives
from ``Filter3DModel`` ONCE so Gerber RS-274X / Excellon 2, 2D AutoCAD R12 DXF,
2D SVG Engineering Blueprints, and PCB Fabrication BOM / Process Sheets share 1:1
board bounds, CPWG launch pads, stitching vias, PTH ground/fence vias, coax probe bores,
and deterministic ``T01..Tk`` Excellon drill tool tables without cross-calling exporters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from bridge_em.geometry_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    PolygonPrismPrimitive3D,
)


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


def _prim_xy_bounds(prim: Any) -> tuple[float, float, float, float] | None:
    if isinstance(prim, PolygonPrismPrimitive3D) and prim.points_xy:
        xs = [float(p[0]) for p in prim.points_xy]
        ys = [float(p[1]) for p in prim.points_xy]
        return (min(xs), min(ys), max(xs), max(ys))
    if isinstance(prim, BoxPrimitive3D):
        return (float(prim.x_min), float(prim.y_min), float(prim.x_max), float(prim.y_max))
    return None


def _rects_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 0.0,
) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def resolve_probe_radii(prb: dict[str, Any]) -> tuple[float, float]:
    """Resolve exact ``(r_pin, r_antipad)`` in mm from ``siw_3d.py`` ``probe_specs`` metadata."""
    if prb.get("r_pin") is not None:
        r_pin = float(prb["r_pin"])
    else:
        r_pin = 0.5 * float(prb.get("pin_d_mm", prb.get("probe_diameter_mm", 0.30)))
    if prb.get("r_antipad") is not None:
        r_ap = float(prb["r_antipad"])
    else:
        r_ap = 0.5 * float(prb.get("antipad_d_mm", prb.get("antipad_diameter_mm", 1.00)))
    r_pin = max(0.02, r_pin)
    r_ap = max(r_pin + 0.05, r_ap)
    return r_pin, r_ap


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


_SINGLE_USAGE_LABELS: dict[str, str] = {
    "siw_via": "SIW 金属化通孔墙",
    "rf_via": "射频接地通孔",
    "cpwg_via": "CPWG 端口接地缝合过孔",
    "coax_probe": "同轴探针馈电孔",
}

_MERGED_USAGE_LABELS: dict[str, str] = {
    "siw_via": "SIW通孔墙",
    "rf_via": "接地通孔",
    "cpwg_via": "CPWG缝合过孔",
    "coax_probe": "同轴探针孔",
}


def build_pcb_drill_tools(
    *,
    filter_kind: str,
    pth_vias_xy_d_mm: Sequence[tuple[float, float, float]],
    cpwg_vias_xy_d_mm: Sequence[tuple[float, float, float]],
    probe_bores_xy_rpin_rap_mm: Sequence[tuple[float, float, float, float]],
) -> tuple[dict[str, Any], ...]:
    """Build deterministic ascending-diameter Excellon tool table ``T01..Tk`` across all PTH drills."""
    by_diam: dict[float, tuple[int, list[str]]] = {}
    via_cat = "siw_via" if str(filter_kind) == "siw_cavity" else "rf_via"

    def _add(diam_mm: float, cat_key: str) -> None:
        dk = round(float(diam_mm), 4)
        cnt, cats = by_diam.get(dk, (0, []))
        if cat_key not in cats:
            cats = [*cats, cat_key]
        by_diam[dk] = (cnt + 1, cats)

    for _x, _y, vd in pth_vias_xy_d_mm:
        _add(vd, via_cat)
    for _x, _y, vd in cpwg_vias_xy_d_mm:
        _add(vd, "cpwg_via")
    for _x, _y, r_pin, _r_ap in probe_bores_xy_rpin_rap_mm:
        _add(2.0 * float(r_pin), "coax_probe")

    tools: list[dict[str, Any]] = []
    for idx, (dk, (cnt, cats)) in enumerate(sorted(by_diam.items()), start=1):
        if len(cats) == 1:
            usage = _SINGLE_USAGE_LABELS[cats[0]]
        else:
            usage = " + ".join(_MERGED_USAGE_LABELS[c] for c in cats)
        tools.append(
            {
                "tool": f"T{idx:02d}",
                "diameter_mm": dk,
                "count": int(cnt),
                "plating": "PTH",
                "tol": "±0.03",
                "usage": usage,
            }
        )
    return tuple(tools)


@dataclass(frozen=True)
class PcbFabricationData:
    """Single-source planar/SIW PCB fabrication primitives extracted once from ``Filter3DModel``."""

    board_bounds_xy_mm: tuple[tuple[float, float], tuple[float, float]]
    cpwg_ground_pads_xy: tuple[tuple[float, float, float, float], ...]
    cpwg_vias_xy_d_mm: tuple[tuple[float, float, float], ...]
    pth_vias_xy_d_mm: tuple[tuple[float, float, float], ...]
    probe_bores_xy_rpin_rap_mm: tuple[tuple[float, float, float, float], ...]
    drill_tools: tuple[dict[str, Any], ...]
    cpwg_ground_polys: tuple[tuple[tuple[float, float], ...], ...] = ()
    cpwg_taper_polys: tuple[tuple[tuple[float, float], ...], ...] = ()
    bottom_launch_reliefs: tuple[tuple[tuple[float, float], ...], ...] = ()
    rf_all_boxes_xy: tuple[tuple[float, float, float, float], ...] = ()
    edge_launch_ports: tuple[dict[str, Any], ...] = ()
    emit_extra_cpwg_ground_copper: bool = False

    @property
    def all_top_vias_xy_d_mm(self) -> tuple[tuple[float, float, float], ...]:
        """All top-layer PTH vias (SIW fence / RF ground vias + CPWG stitching vias)."""
        return (*self.pth_vias_xy_d_mm, *self.cpwg_vias_xy_d_mm)

    @property
    def all_drills_xy_d_mm(self) -> tuple[tuple[float, float, float], ...]:
        """All drilled holes in deterministic order (PTH vias + CPWG stitching vias + coax probe pins)."""
        probe_drills = tuple(
            (px, py, round(2.0 * r_pin, 4)) for px, py, r_pin, _r_ap in self.probe_bores_xy_rpin_rap_mm
        )
        return (*self.pth_vias_xy_d_mm, *self.cpwg_vias_xy_d_mm, *probe_drills)

    @property
    def total_drill_count(self) -> int:
        return len(self.pth_vias_xy_d_mm) + len(self.cpwg_vias_xy_d_mm) + len(self.probe_bores_xy_rpin_rap_mm)


def extract_pcb_fabrication_data(model: Filter3DModel) -> PcbFabricationData:
    """Derive all planar/SIW PCB manufacturing primitives and Excellon tool table from ``model`` once."""
    if not isinstance(model, Filter3DModel) or not model.parts:
        raise ValueError("model must be a non-empty Filter3DModel.")
    if not is_planar_pcb_model(model):
        raise ValueError(
            f"PCB fabrication data extraction is only supported for planar microstrip and SIW filters, not '{model.filter_kind}'."
        )

    meta = model.metadata or {}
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
    for part in model.parts:
        if str(part.id).startswith("cpwg_stitch_via_") or part.category != "via":
            continue
        for prim in part.primitives:
            if isinstance(prim, CylinderPrimitive3D):
                cx = float(prim.center_start[0])
                cy = float(prim.center_start[1])
                cd = round(2.0 * float(prim.radius), 5)
                if all((cx - ex) ** 2 + (cy - ey) ** 2 > 1e-6 for ex, ey, _ in via_hits):
                    via_hits.append((cx, cy, cd))

    probe_bores: list[tuple[float, float, float, float]] = []
    for pr in meta.get("probe_specs") or ():
        if not isinstance(pr, dict):
            continue
        px = float(pr.get("cx", pr.get("x_mm", 0.0)))
        py = float(pr.get("cy", pr.get("y_mm", 0.0)))
        r_pin, r_ap = resolve_probe_radii(pr)
        probe_bores.append((round(px, 4), round(py, 4), round(r_pin, 5), round(r_ap, 5)))

    existing_gnd_parts = [p for p in model.parts if p.id.startswith("cpwg_gnd_pad_")]
    existing_taper_parts = [p for p in model.parts if p.id.startswith("cpwg_pin_taper_")]
    existing_stitch_parts = [p for p in model.parts if p.id.startswith("cpwg_stitch_via_")]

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
        taper_pad_polys: list[tuple[tuple[float, float], ...]] = []
    else:
        taper_pad_polys = list(cpwg_feat["taper_polys"])
        rf_all_boxes = list(cpwg_feat["rf_boxes_with_tapers"])

    emit_extra_cpwg_ground = not bool(existing_gnd_parts)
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
                        (
                            (float(prim.x_min), float(prim.y_min)),
                            (float(prim.x_max), float(prim.y_min)),
                            (float(prim.x_max), float(prim.y_max)),
                            (float(prim.x_min), float(prim.y_max)),
                        )
                    )
    else:
        cpwg_ground_polys = list(cpwg_feat["ground_polys"])
        cpwg_ground_boxes = list(cpwg_feat["ground_boxes"])

    if existing_stitch_parts:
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
        via_hits = [
            (vx, vy, vd)
            for vx, vy, vd in via_hits
            if all((vx - sx) ** 2 + (vy - sy) ** 2 > 1e-6 for sx, sy, _ in raw_stitch_vias)
        ]
        cpwg_vias: list[tuple[float, float, float]] = []
        for vx, vy, vd in raw_stitch_vias:
            if all((vx - ex) ** 2 + (vy - ey) ** 2 > 1e-6 for ex, ey, _ in (*via_hits, *cpwg_vias)):
                cpwg_vias.append((vx, vy, vd))
    else:
        cpwg_vias = list(cpwg_feat["cpwg_vias"])

    cpwg_ground_pads_xy = tuple(
        (round(float(x0), 4), round(float(y0), 4), round(float(x1), 4), round(float(y1), 4))
        for x0, y0, x1, y1 in cpwg_ground_boxes
    )
    cpwg_vias_xy_d_mm = tuple(
        (round(float(vx), 4), round(float(vy), 4), round(float(vd), 4))
        for vx, vy, vd in cpwg_vias
    )
    pth_vias_xy_d_mm = tuple(
        (round(float(vx), 4), round(float(vy), 4), round(float(vd), 4))
        for vx, vy, vd in via_hits
    )
    probe_bores_tuple = tuple(probe_bores)
    drill_tools = build_pcb_drill_tools(
        filter_kind=model.filter_kind,
        pth_vias_xy_d_mm=pth_vias_xy_d_mm,
        cpwg_vias_xy_d_mm=cpwg_vias_xy_d_mm,
        probe_bores_xy_rpin_rap_mm=probe_bores_tuple,
    )

    return PcbFabricationData(
        board_bounds_xy_mm=((bx0, by0), (bx1, by1)),
        cpwg_ground_pads_xy=cpwg_ground_pads_xy,
        cpwg_vias_xy_d_mm=cpwg_vias_xy_d_mm,
        pth_vias_xy_d_mm=pth_vias_xy_d_mm,
        probe_bores_xy_rpin_rap_mm=probe_bores_tuple,
        drill_tools=drill_tools,
        cpwg_ground_polys=tuple(cpwg_ground_polys),
        cpwg_taper_polys=tuple(taper_pad_polys),
        bottom_launch_reliefs=tuple(cpwg_feat["bottom_launch_reliefs"]),
        rf_all_boxes_xy=tuple(rf_all_boxes),
        edge_launch_ports=tuple(dict(lp) for lp in edge_launch_ports),
        emit_extra_cpwg_ground_copper=emit_extra_cpwg_ground,
    )
