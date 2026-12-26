"""Fabrication-Grade 2D PCB / SIW Engineering Drawing DXF Exporter (P0-3).

Produces complete, zero-overlap AutoCAD R12 (AC1009, Metric mm, GB/T 14691 + IPC-2221)
2D fabrication drawings for ALL 6 planar microstrip & SIW filter kinds:
  1. 1:1 Plan View (Board outline, Top Copper resonators/feeds/tapers, SIW cross-coupling slots,
     PTH via drills + coax probe antipads, datum crosshairs).
  2. GB/T Linear Dimensions (Overall L x W ±0.10 mm, feed width, key resonator/iris/gap callouts).
  3. Enlarged PCB Stackup Cross-Section (Top Cu / Dielectric core / Bottom Cu / PTH Via / Shield).
  4. Ruled Excellon Drill & Feature Summary Table (Tool T01..Tk, Ø mm, PTH/NPTH, Qty, Tol).
  5. IPC / GB/T PCB Fabrication Notes & Title Block.

Strictly decoupled from coaxial CNC drawing logic in ``bridge_em/dxf_export.py`` while reusing its
shared ``_DxfCanvas`` & ``serialize_r12_dxf`` serializer.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from bridge_em.dxf_canvas import (
    _DxfCanvas,
    _fmt_mm,
    serialize_r12_dxf,
)
from bridge_em.geometry_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    PolygonPrismPrimitive3D,
    _ensure_ccw_polygon_2d,
)

_KIND_CN_NAMES: dict[str, str] = {
    "siw_cavity": "SIW 介质集成波导滤波器",
    "microstrip_hairpin": "微带发夹滤波器 (Hairpin)",
    "microstrip_coupled_line": "微带平行耦合滤波器 (Coupled-Line)",
    "microstrip_open_loop": "微带开环谐振滤波器 (Open-Loop CQ)",
    "microstrip_interdigital": "微带交指通孔滤波器 (Interdigital)",
    "microstrip_stub_lc": "微带支节 LC 谐振滤波器 (Stub-Loaded LC)",
    "microstrip_stepped_lpf": "微带高低阻低通滤波器 (Stepped-Z LPF)",
    "microstrip_radial_stub": "微带扇形支节电容低通滤波器 (Radial-Stub LPF)",
    "microstrip_spiral_lc": "半集总 T 形支节 LC 低通滤波器 (Semi-Lumped T-Stub LPF)",
}


def _resolve_probe_radii(prb: dict[str, Any]) -> tuple[float, float]:
    """Resolve exact ``(r_pin, r_antipad)`` in mm from ``siw_3d.py`` probe_specs metadata."""
    if prb.get("r_pin") is not None:
        r_pin = float(prb["r_pin"])
    else:
        r_pin = 0.5 * float(prb.get("probe_diameter_mm", 0.30))
    if prb.get("r_antipad") is not None:
        r_ap = float(prb["r_antipad"])
    else:
        r_ap = 0.5 * float(prb.get("antipad_diameter_mm", 1.00))
    return max(0.05, r_pin), max(r_pin + 0.1, r_ap)


def _resolve_cpwg_launch_summary(model: Filter3DModel) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float]]]:
    """Reuse Gerber exporter's CPWG launch ground pads & stitching vias so DXF/SVG/Gerber/BOM match 1:1."""
    try:
        from bridge_em.gerber_export import export_pcb_gerber_bundle

        summary = export_pcb_gerber_bundle(model).get("summary") or {}
        pads = [
            (float(p[0]), float(p[1]), float(p[2]), float(p[3]))
            for p in (summary.get("cpwg_ground_pads_xy") or ())
            if len(p) == 4
        ]
        vias = [
            (float(v[0]), float(v[1]), float(v[2]))
            for v in (summary.get("cpwg_vias_xy_d_mm") or ())
            if len(v) == 3
        ]
        return pads, vias
    except Exception:  # noqa: BLE001
        return [], []


def _collect_pcb_drill_table(
    model: Filter3DModel,
    *,
    cpwg_vias_xy_d_mm: list[tuple[float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate all drilled vias, CPWG edge-launch stitching vias, and coax probe bores."""
    meta = model.metadata
    counts: Counter[tuple[float, str, str]] = Counter()
    for part in model.parts:
        if str(part.id).startswith("cpwg_stitch_via_"):
            continue
        if part.category == "via":
            usage = "SIW 金属化通孔墙" if model.filter_kind == "siw_cavity" else "射频接地通孔"
            for prim in part.primitives:
                if isinstance(prim, CylinderPrimitive3D):
                    d_mm = round(2.0 * float(prim.radius), 3)
                    counts[(d_mm, "PTH", usage)] += 1

    for _vx, _vy, vd in cpwg_vias_xy_d_mm or ():
        counts[(round(float(vd), 3), "PTH", "CPWG 端口接地缝合过孔")] += 1

    for prb in meta.get("probe_specs") or ():
        if isinstance(prb, dict):
            r_pin, _ = _resolve_probe_radii(prb)
            counts[(round(2.0 * r_pin, 3), "PTH", "同轴馈电探针孔")] += 1

    rows: list[dict[str, Any]] = []
    for idx, ((d_mm, plating, usage), cnt) in enumerate(sorted(counts.items()), start=1):
        rows.append(
            {
                "tool": f"T{idx:02d}",
                "diameter_mm": d_mm,
                "plating": plating,
                "count": int(cnt),
                "tol": "±0.03",
                "usage": usage,
            }
        )
    return rows


def _emit_pcb_plan_view(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    *,
    datum_size: float,
    cpwg_pads_xy: list[tuple[float, float, float, float]] | None = None,
    cpwg_vias_xy_d_mm: list[tuple[float, float, float]] | None = None,
) -> list[tuple[float, float, float]]:
    """Emit 1:1 board outline, top copper traces, CPWG launch pads/vias, slots, and drill holes."""
    canvas.rect("OUTLINE", bx0, by0, bx1, by1)
    canvas.line("CENTERLINES", bx0 - datum_size, by0, bx0 + datum_size, by0)
    canvas.line("CENTERLINES", bx0, by0 - datum_size, bx0, by0 + datum_size)

    vias: list[tuple[float, float, float]] = []
    for part in model.parts:
        pid = str(part.id)
        if pid.startswith(("cpwg_gnd_pad_", "cpwg_stitch_via_")):
            continue
        if part.category in ("copper_trace", "port"):
            layer = "PORTS" if part.category == "port" else "COPPER_TOP"
            for prim in part.primitives:
                if isinstance(prim, PolygonPrismPrimitive3D):
                    canvas.closed_polyline(layer, _ensure_ccw_polygon_2d(prim.points_xy))
                elif isinstance(prim, BoxPrimitive3D):
                    canvas.rect(layer, prim.x_min, prim.y_min, prim.x_max, prim.y_max)
        elif part.id.startswith("siw_cross_slot_"):
            for prim in part.primitives:
                if isinstance(prim, PolygonPrismPrimitive3D):
                    canvas.closed_polyline("HIDDEN", _ensure_ccw_polygon_2d(prim.points_xy))
        elif part.category == "via":
            for prim in part.primitives:
                if isinstance(prim, CylinderPrimitive3D):
                    cx, cy, r = float(prim.center_start[0]), float(prim.center_start[1]), float(prim.radius)
                    canvas.circle("TUNING_SCREWS", cx, cy, r)
                    vias.append((cx, cy, r))

    for px0, py0, px1, py1 in cpwg_pads_xy or ():
        canvas.rect("COPPER_TOP", px0, py0, px1, py1)
    for vx, vy, vd in cpwg_vias_xy_d_mm or ():
        vr = 0.5 * float(vd)
        canvas.circle("TUNING_SCREWS", vx, vy, vr)
        vias.append((vx, vy, vr))

    for prb in model.metadata.get("probe_specs") or ():
        if isinstance(prb, dict):
            px = float(prb.get("cx", 0.0))
            py = float(prb.get("cy", 0.0))
            r_pin, r_ap = _resolve_probe_radii(prb)
            canvas.circle("PORTS", px, py, r_pin)
            canvas.circle("HIDDEN", px, py, r_ap)
    return vias


def _emit_stackup_diagram(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    x0: float,
    y0: float,
    width: float,
    height: float,
    txt_h: float,
) -> float:
    """Draw an enlarged PCB stackup cross-section diagram with zero shield/title overlap."""
    meta = model.metadata
    sub_preset = str(meta.get("substrate_preset", "custom"))
    er = float(meta.get("substrate_er", 3.55))
    tan_d = float(meta.get("substrate_tan_d", 0.0027))
    sub_h = float(meta.get("substrate_height_mm", 0.508))
    cu_t = float(meta.get("copper_thickness_mm", 0.0175))
    rq_um = float(meta.get("roughness_rq_um", 0.60))
    shield_on = bool(meta.get("shield_enabled", False))
    shield_h = float(meta.get("shield_air_height_mm") or 0.0)

    cu_h = max(0.12 * height, 0.7 * txt_h)
    core_h = max(0.45 * height, height - 2.0 * cu_h)
    y_bot_cu0 = y0
    y_bot_cu1 = y_bot_cu0 + cu_h
    y_core1 = y_bot_cu1 + core_h
    y_top_cu1 = y_core1 + cu_h

    # Bottom Cu, Dielectric Core, Top Cu rectangles
    canvas.rect("COPPER_TOP", x0, y_bot_cu0, x0 + width, y_bot_cu1)
    canvas.rect("OUTLINE", x0, y_bot_cu1, x0 + width, y_core1)
    canvas.rect("COPPER_TOP", x0, y_core1, x0 + width, y_top_cu1)

    for k in range(1, 6):
        hx = x0 + (width * k) / 6.0
        canvas.line("HATCH_SECTION", hx, y_bot_cu1, min(x0 + width, hx + core_h * 0.45), y_core1)

    # Representative PTH via barrel
    vx = x0 + 0.5 * width
    vr = max(0.06 * width, 0.45 * txt_h)
    canvas.line("TUNING_SCREWS", vx - vr, y_bot_cu0, vx - vr, y_top_cu1)
    canvas.line("TUNING_SCREWS", vx + vr, y_bot_cu0, vx + vr, y_top_cu1)
    canvas.line("CENTERLINES", vx, y_bot_cu0 - 0.5 * txt_h, vx, y_top_cu1 + 0.5 * txt_h)

    lx = x0 + width + 1.2 * txt_h
    sh = 0.78 * txt_h
    max_x = x0 + width
    max_x = max(
        max_x,
        canvas.text("ANNOTATIONS", lx, y_core1 + 0.1 * cu_h, sh, f"L1 顶层铜箔: {cu_t * 1000:.1f} um (Rq={rq_um:.2f}um)"),
    )
    max_x = max(
        max_x,
        canvas.text("ANNOTATIONS", lx, y_bot_cu1 + 0.42 * core_h, sh, f"介质芯板: {sub_preset} H={_fmt_mm(sub_h)} mm"),
    )
    max_x = max(
        max_x,
        canvas.text("ANNOTATIONS", lx, y_bot_cu1 + 0.12 * core_h, sh, f"er={er:.2f}, tanD={tan_d:.4f}"),
    )
    max_x = max(
        max_x,
        canvas.text("ANNOTATIONS", lx, y_bot_cu0 + 0.1 * cu_h, sh, f"L2 底层接地铜箔: {cu_t * 1000:.1f} um"),
    )

    y_top_feature = y_top_cu1
    if shield_on and shield_h > 0.0:
        y_sh = y_top_cu1 + 1.5 * txt_h
        canvas.line("HIDDEN", x0, y_sh, x0 + width, y_sh)
        canvas.line("HIDDEN", x0, y_top_cu1, x0, y_sh)
        canvas.line("HIDDEN", x0 + width, y_top_cu1, x0 + width, y_sh)
        max_x = max(
            max_x,
            canvas.text("ANNOTATIONS", lx, y_sh - 0.3 * sh, sh, f"金属屏蔽罩净空: {_fmt_mm(shield_h)} mm"),
        )
        y_top_feature = y_sh

    # Place stackup heading strictly ABOVE top copper / shield enclosure lid
    canvas.text("ANNOTATIONS", x0, y_top_feature + 1.15 * txt_h, 0.95 * txt_h, "叠层剖面示意图 (放大比例)")
    return max_x


def _emit_drill_table(
    canvas: _DxfCanvas,
    rows: list[dict[str, Any]],
    *,
    x0: float,
    y_top: float,
    txt_h: float,
) -> float:
    """Draw a ruled Excellon drill table. Returns bottom Y coordinate."""
    row_h = max(1.6 * txt_h, 0.9)
    sh = 0.76 * txt_h
    col_w = [
        max(3.6 * txt_h, 2.2),
        max(5.5 * txt_h, 3.4),
        max(4.0 * txt_h, 2.4),
        max(3.6 * txt_h, 2.2),
        max(4.5 * txt_h, 2.8),
        max(11.0 * txt_h, 6.8),
    ]
    total_w = sum(col_w)
    canvas.text("ANNOTATIONS", x0, y_top + 0.55 * txt_h, 0.92 * txt_h, "钻孔与通孔统计表 (Excellon Drill Table)")

    headers = ["刀号", "成品孔径(mm)", "孔型", "数量", "公差", "用途说明"]
    display_rows = rows if rows else [
        {"tool": "-", "diameter_mm": 0.0, "plating": "N/A", "count": 0, "tol": "-", "usage": "无钻孔 (纯平面微带)"}
    ]
    n_rows = 1 + len(display_rows)
    y_bot = y_top - n_rows * row_h

    canvas.rect("OUTLINE", x0, y_bot, x0 + total_w, y_top)
    for r_i in range(1, n_rows):
        ry = y_top - r_i * row_h
        canvas.line("OUTLINE", x0, ry, x0 + total_w, ry)
    cx = x0
    for w in col_w[:-1]:
        cx += w
        canvas.line("OUTLINE", cx, y_bot, cx, y_top)

    cx = x0
    for hdr, w in zip(headers, col_w):
        canvas.text("ANNOTATIONS", cx + 0.35 * txt_h, y_top - 0.74 * row_h, sh, hdr)
        cx += w

    for idx, row in enumerate(display_rows, start=1):
        ry = y_top - (idx + 0.74) * row_h
        vals = [
            str(row["tool"]),
            f"Ø{row['diameter_mm']:.3f}" if row["diameter_mm"] > 0 else "-",
            str(row["plating"]),
            str(row["count"]),
            str(row["tol"]),
            str(row["usage"]),
        ]
        cx = x0
        for val, w in zip(vals, col_w):
            canvas.text("ANNOTATIONS", cx + 0.35 * txt_h, ry, sh, val)
            cx += w
    return y_bot


def _collect_element_dim_rows(model: Filter3DModel) -> list[list[str]]:
    """Collect per-element physical dimensions for the engineering drawing schedule table."""
    meta = model.metadata
    stages = list(meta.get("stages") or ())
    rows: list[list[str]] = []
    if stages:
        for st in stages:
            if not isinstance(st, dict):
                continue
            idx = st.get("index", len(rows) + 1)
            role = str(st.get("role", "section"))
            if role == "stub_lc_resonator":
                rows.append(
                    [
                        f"R{idx}",
                        "支节LC谐振器",
                        f"WL={float(st.get('w_ind_mm', 0)):.3f}/WC={float(st.get('w_cap_mm', 0)):.2f}",
                        f"LL={float(st.get('l_ind_mm', 0)):.2f}+LC={float(st.get('l_cap_mm', 0)):.2f}",
                        f"L={float(st.get('l_eq_nh', 0)):.2f}nH C={float(st.get('c_eq_pf', 0)):.2f}pF",
                    ]
                )
            elif role == "radial_capacitor":
                tag = "双扇形电容" if st.get("butterfly", True) else "单扇形电容"
                rows.append(
                    [
                        f"C{idx}",
                        tag,
                        f"ri={float(st.get('r_inner_mm', 0)):.2f} a={float(st.get('angle_deg', 60)):.0f}deg",
                        f"ro={float(st.get('r_outer_mm', 0)):.3f}",
                        f"C={float(st.get('c_eq_pf', 0)):.2f}pF tz={float(st.get('f_tz_mhz', 0)):.0f}M",
                    ]
                )
            elif role == "t_stub_capacitor":
                rows.append(
                    [
                        f"C{idx}",
                        "T形支节电容",
                        f"Wn={float(st.get('w_neck_mm', 0)):.2f}/Wp={float(st.get('w_patch_mm', 0)):.2f}",
                        f"Ln={float(st.get('l_neck_mm', 0)):.2f}/Lp={float(st.get('l_patch_mm', 0)):.2f}",
                        f"C={float(st.get('c_eq_pf', 0)):.2f}pF tz={float(st.get('f_tz_mhz', 0)):.0f}M",
                    ]
                )
            elif role == "loop_inductor":
                sh = "八角环电感" if st.get("shape") == "octagonal" else "方形环电感"
                rows.append(
                    [
                        f"L{idx}",
                        sh,
                        f"W={float(st.get('width_mm', 0)):.3f}",
                        f"Do={float(st.get('d_out_mm', 0)):.3f}",
                        f"L={float(st.get('l_eq_nh', 0)):.2f}nH SRF={float(st.get('f_srf_mhz', 0)):.0f}M",
                    ]
                )
            elif role == "inductor":
                l_eq = st.get("l_eq_nh")
                note = f"Z={float(st.get('z_ohm', 0)):.0f}Ohm" + (f" L={float(l_eq):.2f}nH" if l_eq else "")
                rows.append(
                    [
                        f"L{idx}",
                        "高阻感性线",
                        f"W={float(st.get('width_mm', 0)):.3f}",
                        f"L={float(st.get('length_mm', 0)):.3f}",
                        note,
                    ]
                )
            elif role == "capacitor":
                c_eq = st.get("c_eq_pf")
                note = f"Z={float(st.get('z_ohm', 0)):.0f}Ohm" + (f" C={float(c_eq):.2f}pF" if c_eq else "")
                rows.append(
                    [
                        f"C{idx}",
                        "低阻容性贴片",
                        f"W={float(st.get('width_mm', 0)):.3f}",
                        f"L={float(st.get('length_mm', 0)):.3f}",
                        note,
                    ]
                )
            else:
                gap_s = f"g={float(st['gap_mm']):.3f}" if st.get("gap_mm") is not None else f"Z={float(st.get('z_ohm', 50)):.0f}Ohm"
                rows.append(
                    [
                        f"S{idx}",
                        "耦合节段",
                        f"W={float(st.get('width_mm', 0)):.3f}",
                        f"L={float(st.get('length_mm', 0)):.3f}",
                        gap_s,
                    ]
                )
        return rows

    lengths = list(meta.get("strip_lengths_mm") or ())
    gaps = list(meta.get("gaps_mm") or ())
    for idx, lv in enumerate(lengths[:12], start=1):
        g_txt = f"g{idx}{idx+1}={float(gaps[idx - 1]):.3f}mm" if idx - 1 < len(gaps) else "—"
        rows.append([f"R{idx}", "微带谐振单元", "—", f"L={float(lv):.3f}", g_txt])
    return rows


def _emit_element_table(
    canvas: _DxfCanvas,
    rows: list[list[str]],
    *,
    x0: float,
    y_top: float,
    txt_h: float,
) -> tuple[float, float]:
    """Draw a ruled per-element physical dimension schedule table. Returns ``(max_x, y_bot)``."""
    row_h = max(1.55 * txt_h, 0.85)
    sh = 0.72 * txt_h
    col_w = [
        max(3.6 * txt_h, 2.2),
        max(8.0 * txt_h, 5.2),
        max(10.5 * txt_h, 6.8),
        max(9.5 * txt_h, 6.0),
        max(13.0 * txt_h, 8.2),
    ]
    total_w = sum(col_w)
    canvas.text("ANNOTATIONS", x0, y_top + 0.55 * txt_h, 0.90 * txt_h, "关键物理尺寸明细表 (Element Schedule, mm)")
    headers = ["编号", "单元类型", "线宽/内径", "长度/外径", "等效参数 / 耦合缝"]
    n_rows = 1 + len(rows)
    y_bot = y_top - n_rows * row_h

    canvas.rect("OUTLINE", x0, y_bot, x0 + total_w, y_top)
    for r_i in range(1, n_rows):
        ry = y_top - r_i * row_h
        canvas.line("OUTLINE", x0, ry, x0 + total_w, ry)
    cx = x0
    for w in col_w[:-1]:
        cx += w
        canvas.line("OUTLINE", cx, y_bot, cx, y_top)
    cx = x0
    for hdr, w in zip(headers, col_w):
        canvas.text("ANNOTATIONS", cx + 0.30 * txt_h, y_top - 0.74 * row_h, sh, hdr)
        cx += w
    for idx, rvals in enumerate(rows, start=1):
        ry = y_top - (idx + 0.74) * row_h
        cx = x0
        for val, w in zip(rvals, col_w):
            canvas.text("ANNOTATIONS", cx + 0.30 * txt_h, ry, sh, val)
            cx += w
    return x0 + total_w, y_bot


def export_planar_siw_dxf_string(
    model: Filter3DModel,
    *,
    title: str = "",
    include_stackup: bool = True,
    include_drill_table: bool = True,
) -> str:
    """Export a fabrication-ready 2D PCB / SIW engineering drawing (AutoCAD R12 AC1009, mm)."""
    if not isinstance(model, Filter3DModel) or not model.parts:
        raise ValueError("model must be a non-empty Filter3DModel.")

    meta = model.metadata
    board = meta.get("board_bounds_xy_mm")
    if board is not None:
        (bx0, by0), (bx1, by1) = board
        bx0, by0, bx1, by1 = float(bx0), float(by0), float(bx1), float(by1)
    else:
        bmin, bmax = model.bounding_box_mm
        bx0, by0, bx1, by1 = float(bmin[0]), float(bmin[1]), float(bmax[0]), float(bmax[1])

    span_x = max(4.0, bx1 - bx0)
    span_y = max(3.0, by1 - by0)
    txt_h = max(0.45, min(1.6, 0.032 * max(span_x, 14.0)))
    dim_h = max(0.36, 0.76 * txt_h)
    dim_x_left = bx0 - 2.4 * txt_h
    datum_sz = min(0.45 * abs(bx0 - dim_x_left), max(0.55, 0.03 * min(span_x, span_y)))

    canvas = _DxfCanvas((bx0, by0, 0.0), (bx1, by1, 0.0))

    # 1. Plan view (1:1 mm) + P1 / P2 port markers + Gerber-matched CPWG pads/stitching vias
    cpwg_pads_xy, cpwg_vias_xy_d = _resolve_cpwg_launch_summary(model)
    vias = _emit_pcb_plan_view(
        canvas,
        model,
        bx0,
        by0,
        bx1,
        by1,
        datum_size=datum_sz,
        cpwg_pads_xy=cpwg_pads_xy,
        cpwg_vias_xy_d_mm=cpwg_vias_xy_d,
    )
    mid_x = 0.5 * (bx0 + bx1)
    placed_ports: list[tuple[str, float]] = []
    for p_idx, pspec in enumerate(meta.get("port_specs") or (), start=1):
        if isinstance(pspec, dict):
            pside = str(pspec.get("side", "-x"))
            if pside == "-z":
                eff_side = "-x" if float(pspec.get("x_edge", mid_x)) <= mid_x else "+x"
            elif pside == "-x":
                eff_side = "-x"
            else:
                eff_side = "+x"
            py_c = float(pspec.get("y_center", 0.5 * (by0 + by1)))
            while any(s == eff_side and abs(py_c - py_old) < 1.35 * txt_h for s, py_old in placed_ports):
                py_c -= 1.50 * txt_h
            placed_ports.append((eff_side, py_c))
            if eff_side == "-x":
                canvas.text("PORTS", bx0 - 1.9 * txt_h, py_c - 0.35 * txt_h, 0.78 * txt_h, f"P{p_idx}")
            else:
                canvas.text("PORTS", bx1 + 0.45 * txt_h, py_c - 0.35 * txt_h, 0.78 * txt_h, f"P{p_idx}")
    kind_cn = _KIND_CN_NAMES.get(model.filter_kind, model.filter_kind)
    hdr = title or f"{kind_cn} N={model.order} 制板工程图 (1:1 mm)"
    canvas.text("ANNOTATIONS", bx0, by1 + 3.4 * txt_h, 1.05 * txt_h, hdr)

    # 2. GB/T Linear Dimensions (non-overlapping top & left offsets)
    dim_y_top = by1 + 1.5 * txt_h
    canvas.dim_horizontal(bx0, bx1, by1, dim_y_top, f"L={_fmt_mm(span_x)} ±0.10", txt_h=dim_h, layer="DIMENSIONS")
    canvas.dim_vertical(by0, by1, bx0, dim_x_left, f"W={_fmt_mm(span_y)} ±0.10", txt_h=dim_h, layer="DIMENSIONS")

    # Key feature callout below board (supports both SIW and all 5 microstrip topologies)
    feat_parts: list[str] = []
    if meta.get("feed_width_mm") is not None:
        feat_parts.append(f"馈线宽 W_50={_fmt_mm(float(meta['feed_width_mm']))}mm")
    elif meta.get("port_specs"):
        p0 = meta["port_specs"][0]
        if isinstance(p0, dict):
            pw = p0.get("trace_w_mm") or p0.get("width_mm")
            if pw:
                feat_parts.append(f"馈线宽 W={_fmt_mm(float(pw))}mm")
    if model.filter_kind == "siw_cavity":
        d_v = float(meta.get("via_diameter_mm", 0.30))
        p_v = float(meta.get("via_pitch_mm", 0.55))
        feat_parts.append(f"通孔 Ø{d_v:.2f}/节距 {p_v:.2f}mm (共 {len(vias)} 孔)")
        irises = meta.get("iris_apertures") or ()
        if irises:
            w_list = ", ".join(f"{float(a[2]):.2f}" for a in irises[:5])
            feat_parts.append(f"耦合窗宽(mm): [{w_list}]")
    elif meta.get("gaps_mm"):
        g_list = ", ".join(f"{float(g):.3f}" for g in list(meta["gaps_mm"])[:5])
        feat_parts.append(f"耦合间隙(mm): [{g_list}]")

    y_cursor = by0 - max(2.0 * txt_h, datum_sz + 1.4 * txt_h)
    if feat_parts:
        canvas.text("DIMENSIONS", bx0, y_cursor, 0.80 * txt_h, "关键特征: " + " · ".join(feat_parts))
        y_cursor -= 2.0 * txt_h

    # 3. Enlarged PCB Stackup Cross-Section placed strictly to the right of plan view
    if include_stackup:
        st_x0 = bx1 + max(4.5, 4.5 * txt_h)
        st_w = max(8.0, 0.28 * span_x)
        st_h = max(4.5, 6.2 * txt_h)
        st_y0 = by0 + max(0.0, 0.5 * (span_y - st_h))
        _emit_stackup_diagram(canvas, model, x0=st_x0, y0=st_y0, width=st_w, height=st_h, txt_h=txt_h)

    # 4. Ruled Drill Table strictly below plan view (synced with Gerber/Excellon CPWG stitching vias)
    if include_drill_table:
        drill_rows = _collect_pcb_drill_table(model, cpwg_vias_xy_d_mm=cpwg_vias_xy_d)
        y_cursor = _emit_drill_table(canvas, drill_rows, x0=bx0, y_top=y_cursor, txt_h=txt_h) - 2.2 * txt_h

    # 4b. Ruled Element Dimension Schedule Table (for stub-LC / radial-stub / loop-LC / resonators)
    elem_rows = _collect_element_dim_rows(model)
    if elem_rows:
        _, y_cursor = _emit_element_table(canvas, elem_rows, x0=bx0, y_top=y_cursor, txt_h=txt_h)
        y_cursor -= 2.0 * txt_h

    # 5. IPC / GB/T Fabrication Technical Notes
    sub_preset = str(meta.get("substrate_preset", "custom"))
    er = float(meta.get("substrate_er", 3.55))
    tan_d = float(meta.get("substrate_tan_d", 0.0027))
    sub_h = float(meta.get("substrate_height_mm", 0.508))
    cu_t_um = float(meta.get("copper_thickness_mm", 0.0175)) * 1000.0
    z0_ohm = float(meta.get("z0_ohm", 50.0))
    notes = [
        "制板技术要求 (IPC-6012 Class 2 / GB/T 4588):",
        f"1. 基板材料: {sub_preset} (er={er:.2f}, tanD={tan_d:.4f}, 介质厚 {_fmt_mm(sub_h)} mm, 铜厚 {cu_t_um:.1f} um)。",
        f"2. 阻抗与线宽公差: 射频微带/馈线特征阻抗 Z0={z0_ohm:g} Ohm (±5%), 蚀刻线宽与间隙公差 ±0.015 mm。",
        "3. 表面处理与阻焊: 推荐沉银 (Immersion Silver) 或沉金 (ENIG); 射频图形区开窗不盖阻焊油墨。",
        "4. 外形与钻孔: CNC 精密锣边外形公差 ±0.10 mm; PTH 金属化过孔孔壁镀铜 >= 20 um, 孔径公差 ±0.03 mm。",
    ]
    nh = 0.78 * txt_h
    step_y = 1.45 * nh
    for idx, line in enumerate(notes):
        canvas.text("ANNOTATIONS", bx0, y_cursor - idx * step_y, nh, line)

    return serialize_r12_dxf(canvas)
