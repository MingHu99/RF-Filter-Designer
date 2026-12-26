"""Fabrication-Grade 2D PCB / SIW Engineering Blueprint SVG Generator.

Renders a crisp, self-contained metric SVG engineering drawing directly from the
canonical ``Filter3DModel`` (exact same copper polygons, ground vias, board outline,
and stackup metadata as STEP, DXF, Gerber RS-274X, and HFSS).

Includes:
  - Formal GB/T-style drawing frame & title block (板材 / εr / h / 铜厚 / Z0 / 外形尺寸)
  - Scaled 1:1-proportion top-copper layout (supports arbitrary polygons: radial fans,
    octagonal/square ring inductors, T-shaped stub-LC resonators, hairpins, open-loops, SIW)
  - Solder-mask relief window, P1 / P2 port markers, PTH via drills + capture pads
  - GB/T overall L × W ±0.10 mm dimension lines
  - Enlarged PCB stackup cross-section inset & Excellon drill summary table
"""

from __future__ import annotations

import html
from typing import Any

from bridge_em.dxf_pcb import _KIND_CN_NAMES, _collect_element_dim_rows, _collect_pcb_drill_table
from bridge_em.gerber_export import is_planar_pcb_model
from bridge_em.geometry_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    PolygonPrismPrimitive3D,
)


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def export_planar_siw_svg_string(
    model: Filter3DModel,
    *,
    title: str = "",
    dark_mode: bool = False,
) -> str:
    """Export a complete, print-ready 2D PCB / SIW engineering blueprint SVG string."""
    if not isinstance(model, Filter3DModel) or not model.parts:
        raise ValueError("model must be a non-empty Filter3DModel.")
    if not is_planar_pcb_model(model):
        raise ValueError(
            f"2D PCB/SIW SVG blueprint export applies to planar microstrip and SIW filters, not '{model.filter_kind}'."
        )

    meta = model.metadata
    board = meta.get("board_bounds_xy_mm")
    if board is not None:
        (bx0, by0), (bx1, by1) = board
        bx0, by0, bx1, by1 = float(bx0), float(by0), float(bx1), float(by1)
    else:
        bmin, bmax = model.bounding_box_mm
        bx0, by0, bx1, by1 = float(bmin[0]), float(bmin[1]), float(bmax[0]), float(bmax[1])

    span_x = max(2.0, bx1 - bx0)
    span_y = max(2.0, by1 - by0)

    # Pre-collect element schedule so canvas height dynamically fits ALL rows (no truncation above N=8!)
    elem_rows = _collect_element_dim_rows(model)
    tb_x, tb_y = 40.0, 526.0
    tb_h = max(204.0, 54.0 + max(1, len(elem_rows)) * 18.0 + 14.0)

    # Fit-to-sheet high-res engineering sheet canvas (exact 1:1 metric CAM uses DXF/Gerber)
    W = 1120.0
    H = tb_y + tb_h + 30.0
    bg = "#0b1120" if dark_mode else "#ffffff"
    panel_bg = "#111827" if dark_mode else "#f8fafc"
    ink = "#e2e8f0" if dark_mode else "#0f172a"
    muted = "#94a3b8" if dark_mode else "#475569"
    frame_stroke = "#334155" if dark_mode else "#1e293b"
    dim_col = "#38bdf8" if dark_mode else "#0284c7"
    sub_fill = "#064e3b" if dark_mode else "#d1fae5"
    sub_stroke = "#10b981" if dark_mode else "#047857"
    cu_fill = "#d97706" if dark_mode else "#b45309"
    cu_stroke = "#fbbf24" if dark_mode else "#78350f"
    port_fill = "#f59e0b"
    via_fill = "#e2e8f0" if dark_mode else "#ffffff"
    via_ring = "#f59e0b"

    # Main 2D Plan View viewport region (frame x=[40, 728], y=[78, 512])
    # Reserve explicit outer margins for W dimension + P1 pill (left), P2 pill (right), and L dimension (top)
    vp_x, vp_y, vp_w, vp_h = 64.0, 96.0, 640.0, 396.0
    avail_left = (vp_x - 24.0) + 84.0
    avail_right = (vp_x + vp_w + 24.0) - 48.0
    avail_top = (vp_y - 18.0) + 58.0
    avail_bot = (vp_y + vp_h + 20.0) - 20.0
    avail_w = max(80.0, avail_right - avail_left)
    avail_h = max(80.0, avail_bot - avail_top)
    scale = min(avail_w / span_x, avail_h / span_y)
    draw_w = span_x * scale
    draw_h = span_y * scale
    ox = avail_left + 0.5 * (avail_w - draw_w)
    oy = avail_top + 0.5 * (avail_h - draw_h)

    def sx(x_mm: float) -> float:
        return ox + (x_mm - bx0) * scale

    def sy(y_mm: float) -> float:
        # Flip Y so +Y points upward in CAD convention
        return oy + (by1 - y_mm) * scale

    kind_cn = _KIND_CN_NAMES.get(
        model.filter_kind,
        "微带开路支节带阻滤波器 (Microstrip-Stub Bandstop)"
        if model.filter_kind == "bandstop_notch"
        else model.filter_kind,
    )
    hdr = title or f"{kind_cn} · N={model.order} 制板工程蓝图 (Fit-to-Sheet)"
    sub_preset = str(meta.get("substrate_preset", "custom"))
    er = float(meta.get("substrate_er", 3.66))
    tan_d = float(meta.get("substrate_tan_d", 0.0037))
    sub_h = float(meta.get("substrate_height_mm", 0.508))
    cu_um = float(meta.get("copper_thickness_mm", 0.0175)) * 1000.0
    rq_um = float(meta.get("roughness_rq_um", 0.60))
    z0 = float(meta.get("z0_ohm", 50.0))

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" height="{H:.0f}" '
        f'style="font-family: \'Segoe UI\', \'PingFang SC\', \'Microsoft YaHei\', monospace; background:{bg};">',
        "<defs>",
        f'  <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'    <path d="M 0 1 L 10 5 L 0 9 z" fill="{dim_col}"/>'
        "  </marker>",
        f'  <pattern id="pcbGrid" width="20" height="20" patternUnits="userSpaceOnUse">'
        f'    <path d="M 20 0 L 0 0 0 20" fill="none" stroke="{frame_stroke}" stroke-opacity="0.14" stroke-width="0.7"/>'
        "  </pattern>",
        "</defs>",
        # Outer GB/T drawing border
        f'<rect x="14" y="14" width="{W - 28:.0f}" height="{H - 28:.0f}" fill="{bg}" stroke="{frame_stroke}" stroke-width="2"/>',
        f'<rect x="20" y="20" width="{W - 40:.0f}" height="{H - 40:.0f}" fill="none" stroke="{frame_stroke}" stroke-width="0.8"/>',
        # Top Header Bar
        f'<rect x="20" y="20" width="{W - 40:.0f}" height="44" fill="{panel_bg}" stroke="{frame_stroke}" stroke-width="0.8"/>',
        f'<text x="34" y="47" fill="{ink}" font-size="16" font-weight="700">{_esc(hdr)}</text>',
        f'<text x="{W - 34:.0f}" y="46" text-anchor="end" fill="{muted}" font-size="11">'
        f'外形 {span_x:.2f} × {span_y:.2f} ±0.10 mm · 图幅缩放 {scale:.2f} px/mm (1:1 加工见 DXF/Gerber) · Z₀={z0:g}Ω</text>',
        # Plan View Frame + Grid
        f'<rect x="{vp_x - 24:.1f}" y="{vp_y - 18:.1f}" width="{vp_w + 48:.1f}" height="{vp_h + 38:.1f}" '
        f'fill="url(#pcbGrid)" stroke="{frame_stroke}" stroke-opacity="0.45" stroke-width="0.8" rx="4"/>',
        f'<text x="{vp_x - 14:.1f}" y="{vp_y - 2:.1f}" fill="{muted}" font-size="11" font-weight="600">'
        "俯视图 TOP VIEW (L1 顶层射频图形 + 阻焊开窗 + 接地过孔)</text>",
        # Substrate board outline
        '<g id="layer-board">',
        f'  <rect x="{sx(bx0):.2f}" y="{sy(by1):.2f}" width="{draw_w:.2f}" height="{draw_h:.2f}" '
        f'fill="{sub_fill}" fill-opacity="0.42" stroke="{sub_stroke}" stroke-width="1.6"/>',
        "</g>",
    ]

    # Top copper polygons (L1) + ports
    svg.append('<g id="layer-copper-top">')
    for part in model.parts:
        if str(part.id).startswith("cpwg_gnd_pad_"):
            continue
        if part.category in ("copper_trace", "port"):
            fill_c = port_fill if part.category == "port" else cu_fill
            for prim in part.primitives:
                if isinstance(prim, PolygonPrismPrimitive3D):
                    pts_str = " ".join(f"{sx(px):.2f},{sy(py):.2f}" for px, py in prim.points_xy)
                    svg.append(
                        f'  <polygon points="{pts_str}" fill="{fill_c}" fill-opacity="0.90" '
                        f'stroke="{cu_stroke}" stroke-width="0.9">'
                        f"<title>{_esc(part.name)}</title></polygon>"
                    )
                elif isinstance(prim, BoxPrimitive3D):
                    rx0, ry0 = sx(prim.x_min), sy(prim.y_max)
                    rw = (prim.x_max - prim.x_min) * scale
                    rh = (prim.y_max - prim.y_min) * scale
                    svg.append(
                        f'  <rect x="{rx0:.2f}" y="{ry0:.2f}" width="{rw:.2f}" height="{rh:.2f}" '
                        f'fill="{fill_c}" fill-opacity="0.90" stroke="{cu_stroke}" stroke-width="0.9">'
                        f"<title>{_esc(part.name)}</title></rect>"
                    )
        elif part.id.startswith("siw_cross_slot_"):
            for prim in part.primitives:
                if isinstance(prim, PolygonPrismPrimitive3D):
                    pts_str = " ".join(f"{sx(px):.2f},{sy(py):.2f}" for px, py in prim.points_xy)
                    svg.append(
                        f'  <polygon points="{pts_str}" fill="{bg}" fill-opacity="0.85" '
                        f'stroke="{dim_col}" stroke-dasharray="3 2" stroke-width="0.9"/>'
                    )
    # Gerber-synced CPWG edge-launch ground pads
    cpwg_pads_svg: list[tuple[float, float, float, float]] = []
    cpwg_vias_svg: list[tuple[float, float, float]] = []
    try:
        from bridge_em.gerber_export import export_pcb_gerber_bundle

        _gs = export_pcb_gerber_bundle(model).get("summary") or {}
        cpwg_pads_svg = [
            (float(p[0]), float(p[1]), float(p[2]), float(p[3]))
            for p in (_gs.get("cpwg_ground_pads_xy") or ())
            if len(p) == 4
        ]
        cpwg_vias_svg = [
            (float(v[0]), float(v[1]), float(v[2]))
            for v in (_gs.get("cpwg_vias_xy_d_mm") or ())
            if len(v) == 3
        ]
    except Exception:  # noqa: BLE001
        pass

    for px0, py0, px1, py1 in cpwg_pads_svg:
        rx0, ry0 = sx(px0), sy(py1)
        rw = (px1 - px0) * scale
        rh = (py1 - py0) * scale
        svg.append(
            f'  <rect x="{rx0:.2f}" y="{ry0:.2f}" width="{rw:.2f}" height="{rh:.2f}" '
            f'fill="{cu_fill}" fill-opacity="0.55" stroke="{cu_stroke}" stroke-width="0.7" stroke-dasharray="2 1">'
            f"<title>CPWG Launch Ground Pad</title></rect>"
        )
    svg.append("</g>")

    # Plated ground vias & capture pads + CPWG stitching vias + SIW coaxial feed probes (pin + anti-pad)
    svg.append('<g id="layer-vias">')
    for part in model.parts:
        if str(part.id).startswith("cpwg_stitch_via_"):
            continue
        if part.category == "via":
            for prim in part.primitives:
                if isinstance(prim, CylinderPrimitive3D):
                    vx = sx(float(prim.center_start[0]))
                    vy = sy(float(prim.center_start[1]))
                    vr = max(2.2, float(prim.radius) * scale)
                    svg.append(
                        f'  <circle cx="{vx:.2f}" cy="{vy:.2f}" r="{vr + 1.4:.2f}" '
                        f'fill="{via_ring}" fill-opacity="0.65"/>'
                    )
                    svg.append(
                        f'  <circle cx="{vx:.2f}" cy="{vy:.2f}" r="{vr:.2f}" '
                        f'fill="{via_fill}" stroke="{frame_stroke}" stroke-width="0.9">'
                        f"<title>{_esc(part.name)}</title></circle>"
                    )
    for vx_mm, vy_mm, vd_mm in cpwg_vias_svg:
        vx = sx(vx_mm)
        vy = sy(vy_mm)
        vr = max(2.0, 0.5 * vd_mm * scale)
        svg.append(
            f'  <circle cx="{vx:.2f}" cy="{vy:.2f}" r="{vr + 1.2:.2f}" '
            f'fill="{via_ring}" fill-opacity="0.60"/>'
        )
        svg.append(
            f'  <circle cx="{vx:.2f}" cy="{vy:.2f}" r="{vr:.2f}" '
            f'fill="{via_fill}" stroke="{frame_stroke}" stroke-width="0.85">'
            f"<title>CPWG Stitching Via Ø{vd_mm:.2f} mm</title></circle>"
        )
    for pr_idx, pspec in enumerate(meta.get("probe_specs") or (), start=1):
        if isinstance(pspec, dict):
            px_val = pspec.get("cx", pspec.get("x_mm", 0.0))
            py_val = pspec.get("cy", pspec.get("y_mm", 0.0))
            px_p = sx(float(px_val))
            py_p = sy(float(py_val))
            r_pin_mm = (
                float(pspec["r_pin"])
                if pspec.get("r_pin") is not None
                else 0.5 * float(pspec.get("pin_d_mm", pspec.get("probe_diameter_mm", 0.30)))
            )
            r_anti_mm = (
                float(pspec["r_antipad"])
                if pspec.get("r_antipad") is not None
                else 0.5 * float(pspec.get("antipad_d_mm", pspec.get("antipad_diameter_mm", 1.05)))
            )
            r_pin = max(2.4, r_pin_mm * scale)
            r_anti = max(r_pin + 2.5, r_anti_mm * scale)
            svg.append(
                f'  <circle cx="{px_p:.2f}" cy="{py_p:.2f}" r="{r_anti:.2f}" '
                f'fill="none" stroke="{dim_col}" stroke-width="1.1" stroke-dasharray="3 2">'
                f"<title>Coax Probe P{pr_idx} Anti-Pad</title></circle>"
            )
            svg.append(
                f'  <circle cx="{px_p:.2f}" cy="{py_p:.2f}" r="{r_pin:.2f}" '
                f'fill="{port_fill}" stroke="{cu_stroke}" stroke-width="1.0">'
                f"<title>Coax Probe P{pr_idx} Pin</title></circle>"
            )
    svg.append("</g>")

    # P1 / P2 Port Callout Badges + GB/T L & W Overall Dimensions
    svg.append('<g id="layer-dimensions">')
    mid_x = 0.5 * (bx0 + bx1)
    placed_svg_ports: list[tuple[str, float]] = []
    for idx_p, pspec in enumerate(meta.get("port_specs") or (), start=1):
        if isinstance(pspec, dict):
            pside = str(pspec.get("side", "-x"))
            if pside == "-z":
                eff_side = "-x" if float(pspec.get("x_edge", mid_x)) <= mid_x else "+x"
            elif pside == "-x":
                eff_side = "-x"
            else:
                eff_side = "+x"
            py_px = sy(float(pspec.get("y_center", 0.5 * (by0 + by1))))
            while any(s == eff_side and abs(py_px - y_old) < 22.0 for s, y_old in placed_svg_ports):
                py_px += 22.0
            placed_svg_ports.append((eff_side, py_px))
            px_px = (sx(bx0) - 20.0) if eff_side == "-x" else (sx(bx1) + 20.0)
            svg.append(
                f'  <rect x="{px_px - 13:.1f}" y="{py_px - 9:.1f}" width="26" height="18" rx="4" '
                f'fill="{dim_col}" fill-opacity="0.18" stroke="{dim_col}" stroke-width="1"/>'
            )
            svg.append(
                f'  <text x="{px_px:.1f}" y="{py_px + 4:.1f}" text-anchor="middle" '
                f'fill="{dim_col}" font-size="10.5" font-weight="700">P{idx_p}</text>'
            )

    # Top Horizontal L dimension
    y_dim_top = sy(by1) - 18.0
    svg.append(
        f'  <line x1="{sx(bx0):.1f}" y1="{sy(by1):.1f}" x2="{sx(bx0):.1f}" y2="{y_dim_top - 4:.1f}" '
        f'stroke="{dim_col}" stroke-width="0.8" stroke-dasharray="2 2"/>'
    )
    svg.append(
        f'  <line x1="{sx(bx1):.1f}" y1="{sy(by1):.1f}" x2="{sx(bx1):.1f}" y2="{y_dim_top - 4:.1f}" '
        f'stroke="{dim_col}" stroke-width="0.8" stroke-dasharray="2 2"/>'
    )
    svg.append(
        f'  <line x1="{sx(bx0) + 2:.1f}" y1="{y_dim_top:.1f}" x2="{sx(bx1) - 2:.1f}" y2="{y_dim_top:.1f}" '
        f'stroke="{dim_col}" stroke-width="1.2" marker-start="url(#arr)" marker-end="url(#arr)"/>'
    )
    svg.append(
        f'  <text x="{0.5 * (sx(bx0) + sx(bx1)):.1f}" y="{y_dim_top - 6:.1f}" text-anchor="middle" '
        f'fill="{dim_col}" font-size="11" font-weight="600">L = {span_x:.2f} ±0.10 mm</text>'
    )

    # Left Vertical W dimension (explicitly placed outside P1 port callout badge for zero collision)
    x_dim_left = sx(bx0) - 52.0
    svg.append(
        f'  <line x1="{sx(bx0):.1f}" y1="{sy(by0):.1f}" x2="{x_dim_left - 4:.1f}" y2="{sy(by0):.1f}" '
        f'stroke="{dim_col}" stroke-width="0.8" stroke-dasharray="2 2"/>'
    )
    svg.append(
        f'  <line x1="{sx(bx0):.1f}" y1="{sy(by1):.1f}" x2="{x_dim_left - 4:.1f}" y2="{sy(by1):.1f}" '
        f'stroke="{dim_col}" stroke-width="0.8" stroke-dasharray="2 2"/>'
    )
    svg.append(
        f'  <line x1="{x_dim_left:.1f}" y1="{sy(by1) + 2:.1f}" x2="{x_dim_left:.1f}" y2="{sy(by0) - 2:.1f}" '
        f'stroke="{dim_col}" stroke-width="1.2" marker-start="url(#arr)" marker-end="url(#arr)"/>'
    )
    ym_w = 0.5 * (sy(by0) + sy(by1))
    svg.append(
        f'  <text x="{x_dim_left - 8:.1f}" y="{ym_w:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {x_dim_left - 8:.1f} {ym_w:.1f})" '
        f'fill="{dim_col}" font-size="11" font-weight="600">W = {span_y:.2f} ±0.10 mm</text>'
    )
    svg.append("</g>")

    # Right-Top Inset: Enlarged PCB Stackup Cross-Section
    st_x, st_y, st_w, st_h = 740.0, 78.0, 352.0, 186.0
    svg.extend(
        [
            f'<rect x="{st_x:.0f}" y="{st_y:.0f}" width="{st_w:.0f}" height="{st_h:.0f}" '
            f'fill="{panel_bg}" stroke="{frame_stroke}" stroke-opacity="0.6" stroke-width="0.9" rx="4"/>',
            f'<text x="{st_x + 12:.0f}" y="{st_y + 20:.0f}" fill="{ink}" font-size="11.5" font-weight="700">'
            "叠层结构剖面 (PCB STACKUP)</text>",
            # L1 Top Cu, Core, L2 Bot Cu
            f'<rect x="{st_x + 16:.0f}" y="{st_y + 44:.0f}" width="110" height="14" fill="{cu_fill}" stroke="{cu_stroke}" stroke-width="0.8"/>',
            f'<rect x="{st_x + 16:.0f}" y="{st_y + 58:.0f}" width="110" height="62" fill="{sub_fill}" stroke="{sub_stroke}" stroke-width="0.9"/>',
            f'<rect x="{st_x + 16:.0f}" y="{st_y + 120:.0f}" width="110" height="14" fill="{cu_fill}" stroke="{cu_stroke}" stroke-width="0.8"/>',
            # PTH Via barrel in stackup
            f'<rect x="{st_x + 65:.0f}" y="{st_y + 44:.0f}" width="12" height="90" fill="{via_fill}" stroke="{cu_stroke}" stroke-width="1.2"/>',
            # Stackup labels
            f'<text x="{st_x + 136:.0f}" y="{st_y + 55:.0f}" fill="{ink}" font-size="10.5">L1 顶层铜: {cu_um:.1f} μm (Rq={rq_um:.2f}μm)</text>',
            f'<text x="{st_x + 136:.0f}" y="{st_y + 84:.0f}" fill="{ink}" font-size="10.5">芯板: {_esc(sub_preset)}</text>',
            f'<text x="{st_x + 136:.0f}" y="{st_y + 101:.0f}" fill="{muted}" font-size="10">H={sub_h:.3f}mm · εr={er:.2f} · tanδ={tan_d:.4f}</text>',
            f'<text x="{st_x + 136:.0f}" y="{st_y + 131:.0f}" fill="{ink}" font-size="10.5">L2 底层地: {cu_um:.1f} μm (全铺铜)</text>',
            f'<text x="{st_x + 16:.0f}" y="{st_y + 158:.0f}" fill="{muted}" font-size="10">'
            f'表面处理: 沉银 / ENIG · 射频图形区阻焊开窗 · 屏蔽盒: {"启用" if meta.get("shield_enabled") else "开放式"}</text>',
        ]
    )

    # Right-Middle Inset: Excellon Drill Summary Table
    dr_x, dr_y, dr_w, dr_h = 740.0, 278.0, 352.0, 234.0
    drill_rows = _collect_pcb_drill_table(model, cpwg_vias_xy_d_mm=cpwg_vias_svg)
    svg.extend(
        [
            f'<rect x="{dr_x:.0f}" y="{dr_y:.0f}" width="{dr_w:.0f}" height="{dr_h:.0f}" '
            f'fill="{panel_bg}" stroke="{frame_stroke}" stroke-opacity="0.6" stroke-width="0.9" rx="4"/>',
            f'<text x="{dr_x + 12:.0f}" y="{dr_y + 20:.0f}" fill="{ink}" font-size="11.5" font-weight="700">'
            "钻孔统计表 (EXCELLON DRILL TABLE)</text>",
            f'<line x1="{dr_x + 10:.0f}" y1="{dr_y + 38:.0f}" x2="{dr_x + dr_w - 10:.0f}" y2="{dr_y + 38:.0f}" stroke="{frame_stroke}" stroke-width="0.8"/>',
            f'<text x="{dr_x + 14:.0f}" y="{dr_y + 34:.0f}" fill="{muted}" font-size="9.5">刀号</text>',
            f'<text x="{dr_x + 60:.0f}" y="{dr_y + 34:.0f}" fill="{muted}" font-size="9.5">孔径(mm)</text>',
            f'<text x="{dr_x + 134:.0f}" y="{dr_y + 34:.0f}" fill="{muted}" font-size="9.5">数量</text>',
            f'<text x="{dr_x + 180:.0f}" y="{dr_y + 34:.0f}" fill="{muted}" font-size="9.5">公差</text>',
            f'<text x="{dr_x + 234:.0f}" y="{dr_y + 34:.0f}" fill="{muted}" font-size="9.5">用途</text>',
        ]
    )
    disp_drills = drill_rows or [
        {"tool": "-", "diameter_mm": 0.0, "count": 0, "tol": "-", "usage": "无钻孔 (纯平面微带)"}
    ]
    for idx_d, r in enumerate(disp_drills[:7]):
        ry = dr_y + 56.0 + idx_d * 22.0
        d_txt = f"Ø{r['diameter_mm']:.3f}" if r["diameter_mm"] > 0 else "—"
        svg.extend(
            [
                f'<text x="{dr_x + 14:.0f}" y="{ry:.0f}" fill="{ink}" font-size="10">{_esc(r["tool"])}</text>',
                f'<text x="{dr_x + 60:.0f}" y="{ry:.0f}" fill="{ink}" font-size="10">{d_txt}</text>',
                f'<text x="{dr_x + 134:.0f}" y="{ry:.0f}" fill="{ink}" font-size="10">{r["count"]}</text>',
                f'<text x="{dr_x + 180:.0f}" y="{ry:.0f}" fill="{muted}" font-size="10">{_esc(r["tol"])}</text>',
                f'<text x="{dr_x + 234:.0f}" y="{ry:.0f}" fill="{muted}" font-size="9.5">{_esc(r["usage"])}</text>',
            ]
        )

    # Bottom Panel: Full Element Dimensions Schedule (all N rows, never truncated!) + Formal Title Block
    svg.extend(
        [
            f'<rect x="{tb_x:.0f}" y="{tb_y:.0f}" width="688" height="{tb_h:.0f}" '
            f'fill="{panel_bg}" stroke="{frame_stroke}" stroke-opacity="0.6" stroke-width="0.9" rx="4"/>',
            f'<text x="{tb_x + 12:.0f}" y="{tb_y + 20:.0f}" fill="{ink}" font-size="11.5" font-weight="700">'
            f'关键物理尺寸明细表 (ELEMENT SCHEDULE, 共 {len(elem_rows)} 项, mm)</text>',
            f'<line x1="{tb_x + 10:.0f}" y1="{tb_y + 38:.0f}" x2="{tb_x + 678:.0f}" y2="{tb_y + 38:.0f}" stroke="{frame_stroke}" stroke-width="0.8"/>',
            f'<text x="{tb_x + 14:.0f}" y="{tb_y + 34:.0f}" fill="{muted}" font-size="9.5">编号</text>',
            f'<text x="{tb_x + 62:.0f}" y="{tb_y + 34:.0f}" fill="{muted}" font-size="9.5">类型</text>',
            f'<text x="{tb_x + 178:.0f}" y="{tb_y + 34:.0f}" fill="{muted}" font-size="9.5">线宽 / 内径</text>',
            f'<text x="{tb_x + 342:.0f}" y="{tb_y + 34:.0f}" fill="{muted}" font-size="9.5">长度 / 外径</text>',
            f'<text x="{tb_x + 480:.0f}" y="{tb_y + 34:.0f}" fill="{muted}" font-size="9.5">等效值 / 耦合参数</text>',
        ]
    )
    for idx_e, rvals in enumerate(elem_rows):
        ry = tb_y + 55.0 + idx_e * 18.0
        svg.extend(
            [
                f'<text x="{tb_x + 14:.0f}" y="{ry:.0f}" fill="{ink}" font-size="9.5" font-weight="600">{_esc(rvals[0])}</text>',
                f'<text x="{tb_x + 62:.0f}" y="{ry:.0f}" fill="{ink}" font-size="9.5">{_esc(rvals[1])}</text>',
                f'<text x="{tb_x + 178:.0f}" y="{ry:.0f}" fill="{ink}" font-size="9.5">{_esc(rvals[2])}</text>',
                f'<text x="{tb_x + 342:.0f}" y="{ry:.0f}" fill="{ink}" font-size="9.5">{_esc(rvals[3])}</text>',
                f'<text x="{tb_x + 480:.0f}" y="{ry:.0f}" fill="{muted}" font-size="9.5">{_esc(rvals[4])}</text>',
            ]
        )

    # Bottom-Right Formal Title Block (GB/T 14689)
    ttl_x, ttl_y, ttl_w, ttl_h = 740.0, tb_y, 352.0, tb_h
    svg.extend(
        [
            f'<rect x="{ttl_x:.0f}" y="{ttl_y:.0f}" width="{ttl_w:.0f}" height="{ttl_h:.0f}" '
            f'fill="{panel_bg}" stroke="{frame_stroke}" stroke-width="1.2" rx="4"/>',
            f'<line x1="{ttl_x:.0f}" y1="{ttl_y + 34:.0f}" x2="{ttl_x + ttl_w:.0f}" y2="{ttl_y + 34:.0f}" stroke="{frame_stroke}" stroke-width="0.9"/>',
            f'<line x1="{ttl_x:.0f}" y1="{ttl_y + 122:.0f}" x2="{ttl_x + ttl_w:.0f}" y2="{ttl_y + 122:.0f}" stroke="{frame_stroke}" stroke-width="0.9"/>',
            f'<text x="{ttl_x + 12:.0f}" y="{ttl_y + 22:.0f}" fill="{ink}" font-size="11.5" font-weight="700">'
            "制板技术要求 &amp; 标题栏 (IPC-6012 Class 2)</text>",
            f'<text x="{ttl_x + 12:.0f}" y="{ttl_y + 52:.0f}" fill="{muted}" font-size="9.5">1. 蚀刻线宽与缝宽公差 ±0.015 mm，阻抗 Z₀={z0:g}Ω ±5%。</text>',
            f'<text x="{ttl_x + 12:.0f}" y="{ttl_y + 70:.0f}" fill="{muted}" font-size="9.5">2. 射频微带/扇形/环形区阻焊开窗，禁用绿油覆盖。</text>',
            f'<text x="{ttl_x + 12:.0f}" y="{ttl_y + 88:.0f}" fill="{muted}" font-size="9.5">3. PTH 孔壁镀铜 ≥20 μm，CNC 锣边外形公差 ±0.10 mm。</text>',
            f'<text x="{ttl_x + 12:.0f}" y="{ttl_y + 106:.0f}" fill="{muted}" font-size="9.5">4. 表面处理优先沉银 (Immersion Silver) 或 ENIG 沉金。</text>',
            f'<text x="{ttl_x + 12:.0f}" y="{ttl_y + 144:.0f}" fill="{ink}" font-size="11" font-weight="700">{_esc(kind_cn)}</text>',
            f'<text x="{ttl_x + 12:.0f}" y="{ttl_y + 164:.0f}" fill="{muted}" font-size="10">阶数 N={model.order} · 基板 {_esc(sub_preset)} (H={sub_h:.3f}mm)</text>',
            f'<text x="{ttl_x + 12:.0f}" y="{ttl_y + 184:.0f}" fill="{muted}" font-size="10">RF Filter Designer · Single-Source CAD / Gerber / HFSS</text>',
        ]
    )

    svg.append("</svg>")
    return "\n".join(svg)
