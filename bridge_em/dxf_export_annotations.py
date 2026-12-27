"""Coordinate tables, machining dimensions, and assembly references for DXF drawings."""

from __future__ import annotations

import math
from collections.abc import Sequence

from bridge_em.dxf_canvas import _display_char_units, _DxfCanvas
from bridge_em.dxf_export_holes import (
    _NON_COAX_3D_CAVITY_KINDS,
    _NON_COAX_COAXIAL_PORT_KINDS,
    _fmt_metric_thread,
    _fmt_mm,
    _format_hole_group_label,
    _part_resonator_index,
    _yz_x,
)
from bridge_em.dxf_export_views import _project_primitive_xz, _project_primitive_yz
from bridge_em.geometry_3d import Filter3DModel


def _emit_resonator_coordinate_table(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    x0: float,
    y_top: float,
    txt_h: float,
    inverted_indices: set[int],
    threaded_holes: Sequence[dict[str, float | str]],
    walls: dict[str, float],
) -> float:
    """Draw a ruled GB/T Chinese coordinate & height table so arbitrary per-resonator heights L1..LN are crystal clear.

    Returns the bottom Y coordinate of the rendered table.
    """
    if model.filter_kind != "coaxial_cavity":
        return y_top
    meta = model.metadata
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    rls = list(meta.get("rod_lengths_mm") or ())
    n = min(len(centers), len(rls))
    if n == 0:
        return y_top

    layout = str(meta.get("layout", ""))
    is_folded = layout in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")
    rod_d = float(meta.get("rod_diameter_mm", 0.0))
    hat_d = meta.get("top_hat_diameter_mm")
    hat_t = meta.get("top_hat_thickness_mm")
    hollow_d = meta.get("hollow_bore_diameter_mm")
    hollow_dp = meta.get("hollow_bore_depth_mm")
    post_style = str(meta.get("post_style", "straight_rod"))
    if hat_d and hat_t and post_style in ("t_shaped_sir", "stepped_sir", "top_hat_disk"):
        head_spec = f"{_fmt_mm(float(hat_d))}x{_fmt_mm(float(hat_t))}"
    elif post_style == "hollow_post" and hollow_d:
        dp_s = f"x{_fmt_mm(float(hollow_dp))}" if hollow_dp else ""
        head_spec = f"内孔Ø{_fmt_mm(float(hollow_d))}{dp_s}"
    else:
        head_spec = f"D{_fmt_mm(rod_d)}"

    # Map each resonator (x, y) to its opposing threaded hole label
    hole_by_xy: dict[tuple[float, float], str] = {}
    for h in threaded_holes:
        key = (round(float(h["x"]), 2), round(float(h["y"]), 2))
        face_cn = "顶壁" if str(h["face"]) == "top" else "底壁"
        hole_by_xy[key] = f"{face_cn} {_fmt_metric_thread(float(h['d_nom']))}-6H"

    cell_h = max(0.36, 0.72 * txt_h)
    row_h = max(1.05, 2.05 * cell_h)
    coord_hdr = "坐标(X,Y)" if is_folded else "中心X(mm)"
    coord_w = (12.0 * cell_h) if is_folded else (8.5 * cell_h)
    col_specs = [
        ("编号", 5.0 * cell_h),
        ("安装面", 9.5 * cell_h),
        (coord_hdr, coord_w),
        ("杆长L(±0.01)", 10.0 * cell_h),
        ("头部/内孔", 10.5 * cell_h),
        ("对侧调谐螺孔", 11.5 * cell_h),
        ("中心距S(±0.01)", 11.5 * cell_h),
    ]
    total_w = sum(w for _, w in col_specs)

    title_y = y_top + 0.45 * cell_h
    canvas.text(
        "ANNOTATIONS",
        x0,
        title_y,
        0.88 * txt_h,
        "谐振杆及孔位加工坐标明细表 (各杆独立高度 L1..LN, 单位: mm)",
    )

    n_rows = n + 1
    y_bot = y_top - n_rows * row_h

    canvas.rect("OUTLINE", x0, y_bot, x0 + total_w, y_top)
    for r in range(1, n_rows):
        yr = y_top - r * row_h
        canvas.line("DIMENSIONS", x0, yr, x0 + total_w, yr)
    cx_col = x0
    col_centers: list[float] = []
    for idx_c, (hdr, cw) in enumerate(col_specs):
        col_centers.append(cx_col + 0.5 * cw)
        if idx_c > 0:
            canvas.line("DIMENSIONS", cx_col, y_bot, cx_col, y_top)
        canvas.text(
            "ANNOTATIONS",
            cx_col + 0.5 * cw,
            y_top - 0.72 * row_h,
            cell_h,
            hdr,
            h_align="center",
        )
        cx_col += cw

    ix0 = walls.get("ix0", 0.0)
    for i in range(n):
        cx_i, cy_i = float(centers[i][0]), float(centers[i][1])
        rl_i = float(rls[i])
        is_inv = i in inverted_indices
        mount_cn = "顶面(倒置)" if is_inv else "底面(直立)"
        hole_lbl = hole_by_xy.get((round(cx_i, 2), round(cy_i, 2)), "无螺孔")
        if i == 0:
            sp_lbl = f"端距 {abs(cx_i - ix0):.2f}"
        else:
            dist_prev = math.hypot(cx_i - float(centers[i - 1][0]), cy_i - float(centers[i - 1][1]))
            sp_lbl = f"S{i}{i + 1}={dist_prev:.2f}"
        coord_val = f"({cx_i:+.1f},{cy_i:+.1f})" if is_folded else f"{cx_i:+.2f}"
        vals = [
            f"R{i + 1}",
            mount_cn,
            coord_val,
            f"{rl_i:.2f}",
            head_spec,
            hole_lbl,
            sp_lbl,
        ]
        ry = y_top - (i + 1.72) * row_h
        for c_i, val in enumerate(vals):
            canvas.text("ANNOTATIONS", col_centers[c_i], ry, cell_h, val, h_align="center")

    return y_bot


def _emit_non_coax_machining_dimensions(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    y_front_base: float,
    x_left_mid: float,
    port_bores: Sequence[dict[str, float | str]],
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    txt_h: float,
) -> tuple[float, float, float, float]:
    """Emit GB/T overall envelope + cavity/iris/port DIMENSIONS entities for _NON_COAX_3D_CAVITY_KINDS."""
    meta = model.metadata
    ox0, oy0, oz0 = hbox_min
    ox1, oy1, oz1 = hbox_max
    dim_h = max(0.34, 0.72 * txt_h)
    tier1 = max(1.30, 2.8 * dim_h)
    tier2 = tier1 + max(1.30, 2.7 * dim_h)
    top_y = y_front_base + oz1
    bot_y = y_front_base + oz0
    bx_outer_l = _yz_x(x_left_mid, oy1)
    bx_outer_r = _yz_x(x_left_mid, oy0)

    # 1. Overall X, Z (Front XZ) and Y (Left YZ) envelope linear dimensions
    if meta.get("inner_x_min_mm") is not None and meta.get("inner_x_max_mm") is not None:
        ix0_nc = float(meta["inner_x_min_mm"])
        ix1_nc = float(meta["inner_x_max_mm"])
        if ox0 + 1e-4 < ix0_nc < ix1_nc < ox1 - 1e-4:
            canvas.dim_horizontal(ix0_nc, ix1_nc, top_y, top_y + tier1, _fmt_mm(ix1_nc - ix0_nc), txt_h=dim_h)
    canvas.dim_horizontal(ox0, ox1, top_y, top_y + tier2, _fmt_mm(ox1 - ox0), txt_h=dim_h)

    if model.filter_kind == "waveguide_circular":
        r_in_wg = float(meta.get("radius_mm", 0.0))
        if r_in_wg > 1e-4:
            canvas.dim_vertical(
                y_front_base - r_in_wg,
                y_front_base + r_in_wg,
                ox1,
                ox1 + tier1,
                f"Ø{_fmt_mm(2.0 * r_in_wg)}",
                txt_h=dim_h,
            )
    else:
        inner_h = float(
            meta.get("b_mm")
            if model.filter_kind == "waveguide_iris"
            else meta.get("cavity_height_mm", 0.0)
        )
        if 1e-4 < inner_h < (oz1 - oz0) - 1e-4:
            canvas.dim_vertical(
                y_front_base + 0.0,
                y_front_base + inner_h,
                ox1,
                ox1 + tier1,
                _fmt_mm(inner_h),
                txt_h=dim_h,
            )
    canvas.dim_vertical(bot_y, top_y, ox1, ox1 + tier2, _fmt_mm(oz1 - oz0), txt_h=dim_h)

    # 2. Inner cavity / waveguide aperture / bus width in YZ Left View
    x_bb_max = bx_outer_r
    if model.filter_kind == "waveguide_iris":
        a_wg = float(meta.get("a_mm", 0.0))
        if a_wg > 1e-4 and str(meta.get("layout", "")) != "u_folded":
            canvas.dim_horizontal(
                _yz_x(x_left_mid, 0.5 * a_wg),
                _yz_x(x_left_mid, -0.5 * a_wg),
                top_y,
                top_y + tier1,
                _fmt_mm(a_wg),
                txt_h=dim_h,
            )
    elif model.filter_kind == "waveguide_circular":
        r_in_wg = float(meta.get("radius_mm", 0.0))
        if r_in_wg > 1e-4:
            canvas.dim_horizontal(
                _yz_x(x_left_mid, r_in_wg),
                _yz_x(x_left_mid, -r_in_wg),
                top_y,
                top_y + tier1,
                f"Ø{_fmt_mm(2.0 * r_in_wg)}",
                txt_h=dim_h,
            )
    elif model.filter_kind == "dielectric_resonator":
        cw_dr = float(meta.get("cavity_width_mm", 0.0))
        if cw_dr > 1e-4 and str(meta.get("layout", "")) != "u_folded":
            canvas.dim_horizontal(
                _yz_x(x_left_mid, 0.5 * cw_dr),
                _yz_x(x_left_mid, -0.5 * cw_dr),
                top_y,
                top_y + tier1,
                _fmt_mm(cw_dr),
                txt_h=dim_h,
            )
    elif model.filter_kind == "bandstop_notch":
        bw_bs = float(meta.get("bus_width_mm", 0.0))
        if bw_bs > 1e-4:
            canvas.dim_horizontal(
                _yz_x(x_left_mid, 0.5 * bw_bs),
                _yz_x(x_left_mid, -0.5 * bw_bs),
                top_y,
                top_y + tier1,
                _fmt_mm(bw_bs),
                txt_h=dim_h,
            )
    canvas.dim_horizontal(bx_outer_l, bx_outer_r, top_y, top_y + tier2, _fmt_mm(oy1 - oy0), txt_h=dim_h)

    # 3. Port bore / waveport callout leader on left of Front View
    x_port_bores = [b for b in port_bores if str(b.get("axis", "")) == "x"]
    if model.filter_kind in _NON_COAX_COAXIAL_PORT_KINDS and x_port_bores:
        b0 = x_port_bores[0]
        pz = float(b0["cz"])
        d_b = float(b0["d_bore"])
        r_b = float(b0["r_bore"])
        if pz > 1e-4:
            canvas.dim_vertical(y_front_base + 0.0, y_front_base + pz, ox0, ox0 - tier1, _fmt_mm(pz), txt_h=dim_h)
        canvas.leader(
            float(b0["x0"]),
            y_front_base + pz + r_b,
            ox0 - tier2 - 1.5 * dim_h,
            top_y - 0.35 * dim_h,
            f"{len(x_port_bores)}x Ø{_fmt_mm(d_b)} 端口馈通孔",
            txt_h=dim_h,
        )
    elif model.filter_kind == "waveguide_iris":
        a_wg = float(meta.get("a_mm", 0.0))
        b_wg = float(meta.get("b_mm", 0.0))
        if a_wg > 1e-4 and b_wg > 1e-4:
            canvas.leader(
                ox0,
                y_front_base + 0.5 * b_wg,
                ox0 - tier1 - 1.2 * dim_h,
                top_y - 0.35 * dim_h,
                f"波导口 {_fmt_mm(a_wg)}x{_fmt_mm(b_wg)}",
                txt_h=dim_h,
            )
    elif model.filter_kind == "waveguide_circular":
        r_in_wg = float(meta.get("radius_mm", 0.0))
        if r_in_wg > 1e-4:
            canvas.leader(
                ox0,
                y_front_base + r_in_wg,
                ox0 - tier1 - 1.2 * dim_h,
                top_y - 0.35 * dim_h,
                f"圆波导口 Ø{_fmt_mm(2.0 * r_in_wg)}",
                txt_h=dim_h,
            )

    # 4. Iris / cavity feature summary note beneath YZ Left View
    iris_note = ""
    if model.filter_kind in ("waveguide_iris", "dielectric_resonator", "bandstop_notch"):
        iws = [float(v) for v in (meta.get("iris_widths_mm") or ()) if float(v) > 1e-4]
        if iws:
            iris_note = f"耦合窗宽 W={ '/'.join(_fmt_mm(v) for v in iws[:5]) } mm"
    elif model.filter_kind == "waveguide_circular":
        ids = [float(v) for v in (meta.get("iris_diameters_mm") or ()) if float(v) > 1e-4]
        if ids:
            iris_note = f"膜片孔径 Ø={ '/'.join(_fmt_mm(v) for v in ids[:5]) } mm"
    elif model.filter_kind == "diplexer_manifold":
        iris_note = f"双通道阶数 N_lo={meta.get('low_order', '')} / N_hi={meta.get('high_order', '')}"
    y_bb_note = bot_y - 1.85 * dim_h
    if iris_note:
        x_note_max = canvas.text("DIMENSIONS", bx_outer_l, y_bb_note, dim_h, iris_note, h_align="left")
        x_bb_max = max(x_bb_max, x_note_max)

    # 5. Inter-cavity center pitch / cavity length linear dimension below XY Plan View
    raw_xs: list[float] = []
    if isinstance(meta.get("cavity_x_centers_mm"), (list, tuple)):
        raw_xs = [float(v) for v in meta["cavity_x_centers_mm"]]
    elif isinstance(meta.get("cavity_centers_x_mm"), (list, tuple)):
        raw_xs = [float(v) for v in meta["cavity_centers_x_mm"]]
    elif isinstance(meta.get("cavity_centers_xy_mm"), (list, tuple)):
        raw_xs = [float(c[0]) for c in meta["cavity_centers_xy_mm"] if isinstance(c, (list, tuple)) and len(c) >= 2]
    xs_unique = sorted({round(v, 4) for v in raw_xs})
    low_y_plan = oy0 - 1.4 * txt_h
    if len(xs_unique) >= 2:
        y_dim_p = oy0 - tier1
        canvas.dim_horizontal(
            xs_unique[0],
            xs_unique[1],
            oy0,
            y_dim_p,
            _fmt_mm(xs_unique[1] - xs_unique[0]),
            txt_h=dim_h,
            text_above=False,
        )
        low_y_plan = y_dim_p - 1.85 * dim_h

    y_front_title_max = min(bot_y - 2.6 * txt_h, y_bb_note - 1.85 * txt_h)
    return low_y_plan, y_front_title_max, x_bb_max, oy0 - 1.4 * txt_h


def _emit_machining_dimensions(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    y_front_base: float,
    x_left_mid: float,
    y_cc_shift: float,
    y_dd_shift: float | None,
    y_cut_a: float,
    x_cut_b: float,
    inverted_indices: set[int],
    threaded_holes: Sequence[dict[str, float | str]],
    port_bores: Sequence[dict[str, float | str]],
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    walls: dict[str, float],
    txt_h: float,
) -> tuple[float, float, float, float]:
    """Emit collision-free GB/T 4458.4 mechanical dimensions, A-A / B-B / C-C / D-D cut symbols, and leaders.

    Returns ``(low_y_after_dims, y_front_title_max, x_bb_max, y_bb_cut_bot)``.
    """
    if model.filter_kind != "coaxial_cavity":
        if model.filter_kind in _NON_COAX_3D_CAVITY_KINDS:
            return _emit_non_coax_machining_dimensions(
                canvas,
                model,
                y_front_base=y_front_base,
                x_left_mid=x_left_mid,
                port_bores=port_bores,
                hbox_min=hbox_min,
                hbox_max=hbox_max,
                txt_h=txt_h,
            )
        return (
            hbox_min[1] - 2.0 * txt_h,
            y_front_base + hbox_min[2] - 2.0 * txt_h,
            x_left_mid + 0.5 * (hbox_max[1] - hbox_min[1]) + 4.0,
            hbox_min[1] - 2.0 * txt_h,
        )

    meta = model.metadata
    ox0, oy0, oz0 = hbox_min
    ox1, oy1, oz1 = hbox_max
    cav_h = walls["cav_h"]
    ix0, ix1 = walls["ix0"], walls["ix1"]
    iy0, iy1 = walls["iy0"], walls["iy1"]
    t_x_in, t_x_out = walls["t_x_in"], walls["t_x_out"]
    t_y_neg, t_y_pos = walls["t_y_neg"], walls["t_y_pos"]
    t_z_bot, t_z_top = walls["t_z_bot"], walls["t_z_top"]
    layout = str(meta.get("layout", ""))
    is_folded = layout in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")

    dim_h = max(0.34, 0.72 * txt_h)
    tier1 = max(1.30, 2.8 * dim_h)
    tier2 = tier1 + max(1.30, 2.7 * dim_h)
    top_y = y_front_base + oz1
    bot_y = y_front_base + oz0

    # --- 1. A-A Front Section (XZ) Dimensions ---
    canvas.dim_horizontal(
        ox0, ix0, top_y, top_y + tier1, _fmt_mm(t_x_in), txt_h=dim_h, outside_text_side="left", shared_side="right"
    )
    canvas.dim_horizontal(ix0, ix1, top_y, top_y + tier1, _fmt_mm(ix1 - ix0), txt_h=dim_h)
    canvas.dim_horizontal(
        ix1, ox1, top_y, top_y + tier1, _fmt_mm(t_x_out), txt_h=dim_h, outside_text_side="right", shared_side="left"
    )
    canvas.dim_horizontal(ox0, ox1, top_y, top_y + tier2, _fmt_mm(ox1 - ox0), txt_h=dim_h)

    rx1 = ox1 + tier1
    rx2 = ox1 + tier2
    canvas.dim_vertical(bot_y, y_front_base + 0.0, ox1, rx1, _fmt_mm(t_z_bot), txt_h=dim_h)
    canvas.dim_vertical(y_front_base + 0.0, y_front_base + cav_h, ox1, rx1, _fmt_mm(cav_h), txt_h=dim_h)
    canvas.dim_vertical(y_front_base + cav_h, top_y, ox1, rx1, _fmt_mm(t_z_top), txt_h=dim_h)
    canvas.dim_vertical(bot_y, top_y, ox1, rx2, _fmt_mm(oz1 - oz0), txt_h=dim_h)

    # Left vertical port height & port bore leader (all 3 port faces: end_wall X, side_wall Y, bottom_floor Z!)
    x_port_bores = [b for b in port_bores if str(b["axis"]) == "x"]
    y_port_bores = [b for b in port_bores if str(b["axis"]) == "y"]
    z_port_bores = [b for b in port_bores if str(b["axis"]) == "z"]
    if x_port_bores:
        b0 = x_port_bores[0]
        pz = float(b0["cz"])
        d_b = float(b0["d_bore"])
        r_b = float(b0["r_bore"])
        canvas.dim_vertical(y_front_base + 0.0, y_front_base + pz, ox0, ox0 - tier1, _fmt_mm(pz), txt_h=dim_h)
        # Route port leader UP-LEFT well above the vertical pz numeral -> zero stem/text crossing!
        canvas.leader(
            float(b0["x0"]),
            y_front_base + pz + r_b,
            ox0 - tier2 - 1.5 * dim_h,
            y_front_base + cav_h + 0.45 * t_z_top,
            f"{len(x_port_bores)}x Ø{_fmt_mm(d_b)} 端壁馈通通孔",
            txt_h=dim_h,
        )
    elif y_port_bores:
        b0 = y_port_bores[0]
        pz = float(b0["cz"])
        canvas.dim_vertical(y_front_base + 0.0, y_front_base + pz, ox0, ox0 - tier1, _fmt_mm(pz), txt_h=dim_h)
    elif z_port_bores:
        b0 = z_port_bores[0]
        d_b = float(b0["d_bore"])
        r_b = float(b0["r_bore"])
        canvas.leader(
            float(b0["cx"]) - r_b,
            y_front_base + float(b0["z0"]),
            ox0 - tier1 - 1.4 * dim_h,
            bot_y - 1.4 * dim_h,
            f"{len(z_port_bores)}x Ø{_fmt_mm(d_b)} 底壁馈通通孔",
            txt_h=dim_h,
        )

    # Top-wall threaded hole leader — strictly above Tier-2 overall length numeral & clear of centered '50'!
    top_holes = [h for h in threaded_holes if str(h["face"]) == "top"]
    bot_holes = [h for h in threaded_holes if str(h["face"]) == "bottom"]
    if top_holes:
        # Pick a right-of-center top hole (or route up-left when all top holes sit left of center, e.g. N=2)
        # so the slanted stem NEVER crosses the centered Tier-2 overall-length numeral!
        top_aa = [h for h in top_holes if (not is_folded) or abs(float(h["y"]) - y_cut_a) <= 0.55 * walls["cav_w"]]
        cand = sorted(top_aa or top_holes, key=lambda hh: float(hh["x"]))
        mid_x = 0.5 * (ox0 + ox1)
        ov_w = dim_h * _display_char_units(_fmt_mm(ox1 - ox0))
        right_cand = [hh for hh in cand if float(hh["x"]) >= mid_x - 1e-3]
        elbow_y_top = top_y + tier2 + 2.15 * dim_h
        if right_cand:
            h_pick = right_cand[-2] if len(right_cand) >= 2 else right_cand[0]
            tip_x_top = float(h_pick["x"]) + float(h_pick["r_major"])
            elbow_x_top = max(float(h_pick["x"]) + max(0.9, 1.6 * dim_h), mid_x + 0.65 * ov_w + 1.2 * dim_h)
        else:
            h_pick = cand[0]
            tip_x_top = float(h_pick["x"]) - float(h_pick["r_major"])
            elbow_x_top = min(float(h_pick["x"]) - max(0.9, 1.6 * dim_h), mid_x - 0.65 * ov_w - 1.2 * dim_h)
        canvas.leader(
            tip_x_top,
            top_y,
            elbow_x_top,
            elbow_y_top,
            _format_hole_group_label(top_holes, "顶壁"),
            txt_h=dim_h,
        )

    # Resonator tags R1..RN cleanly beneath A-A bottom wall & centerline tails (row 1),
    # and bottom-wall threaded hole leader strictly below R-tags (row 2) — ZERO collision!
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    tag_h = max(0.28, 0.72 * dim_h)
    cl_tail = max(0.32, 0.08 * (oz1 - oz0))
    y_tag_row = bot_y - cl_tail - 1.35 * tag_h
    if centers and not is_folded:
        for i_c, (cx_c, _cy_c) in enumerate(centers):
            canvas.text("ANNOTATIONS", float(cx_c), y_tag_row, tag_h, f"R{i_c + 1}", h_align="center")
    elif centers and is_folded:
        for i_c, (cx_c, cy_c) in enumerate(centers):
            if abs(float(cy_c) - y_cut_a) <= 0.55 * walls["cav_w"]:
                canvas.text("ANNOTATIONS", float(cx_c), y_tag_row, tag_h, f"R{i_c + 1}", h_align="center")

    y_below_aa_items = y_tag_row - 0.6 * dim_h
    if bot_holes:
        bot_aa = [h for h in bot_holes if (not is_folded) or abs(float(h["y"]) - y_cut_a) <= 0.55 * walls["cav_w"]]
        h_pick = max(bot_aa or bot_holes, key=lambda hh: float(hh["x"]))
        y_bot_leader = y_tag_row - 2.35 * dim_h
        canvas.leader(
            float(h_pick["x"]) + float(h_pick["r_major"]),
            bot_y,
            float(h_pick["x"]) + max(1.4, 2.2 * dim_h),
            y_bot_leader,
            _format_hole_group_label(bot_holes, "底壁"),
            txt_h=dim_h,
        )
        y_below_aa_items = y_bot_leader - 0.8 * dim_h

    # --- 2. B-B Left Section (YZ, First-Angle: +Y rear on left, -Y front on right) Dimensions ---
    ly_top = y_front_base + oz1
    bx_outer_l = _yz_x(x_left_mid, oy1)
    bx_inner_l = _yz_x(x_left_mid, iy1)
    bx_inner_r = _yz_x(x_left_mid, iy0)
    bx_outer_r = _yz_x(x_left_mid, oy0)

    canvas.dim_horizontal(
        bx_outer_l,
        bx_inner_l,
        ly_top,
        ly_top + tier1,
        _fmt_mm(t_y_pos),
        txt_h=dim_h,
        outside_text_side="left",
        shared_side="right",
    )
    canvas.dim_horizontal(
        bx_inner_l,
        bx_inner_r,
        ly_top,
        ly_top + tier1,
        _fmt_mm(iy1 - iy0),
        txt_h=dim_h,
        outside_text_side="center",
    )
    x_bb_right_dim = canvas.dim_horizontal(
        bx_inner_r,
        bx_outer_r,
        ly_top,
        ly_top + tier1,
        _fmt_mm(t_y_neg),
        txt_h=dim_h,
        outside_text_side="right",
        shared_side="left",
    )
    canvas.dim_horizontal(
        bx_outer_l,
        bx_outer_r,
        ly_top,
        ly_top + tier2,
        _fmt_mm(oy1 - oy0),
        txt_h=dim_h,
    )

    # Clean post-section summary directly beneath B-B (strictly below SPLIT_LINE & Z-port centerline overhang!)
    x_bb_max = max(bx_outer_r, x_bb_right_dim)
    split_ext_bb = min(max(0.65, 0.14 * (oz1 - oz0)), 2.00 * dim_h)
    z_port_ext_bb = max(0.45, 0.32 * t_z_bot) if z_port_bores else 0.0
    bb_bot_tail = max(split_ext_bb, z_port_ext_bb, cl_tail)

    # Route side_wall port bore leader cleanly:
    # - When sliced by B-B (e.g., u_folded side_wall without split C-C/D-D conflict), lead from B-B outer wall face;
    # - Otherwise (inline side_wall not sliced by B-B, or split C-C/D-D occupying B-B right), lead from C-C outer port mouth!
    y_bores_in_bb = [b for b in y_port_bores if float(b["x0"]) - 1e-3 <= x_cut_b <= float(b["x1"]) + 1e-3]
    if y_port_bores:
        b0 = y_port_bores[0]
        d_b = float(b0["d_bore"])
        r_b = float(b0["r_bore"])
        if y_bores_in_bb and y_dd_shift is None:
            b_right = next((b for b in y_bores_in_bb if str(b["wall_side"]) == "-y"), None)
            if b_right is not None:
                x_pl_max = canvas.leader(
                    bx_outer_r,
                    y_front_base + float(b_right["cz"]) + r_b,
                    bx_outer_r + max(1.6, 2.5 * dim_h),
                    y_front_base + cav_h + 0.35 * t_z_top,
                    f"{len(y_port_bores)}x Ø{_fmt_mm(d_b)} 侧壁馈通通孔",
                    txt_h=dim_h,
                )
                x_bb_max = max(x_bb_max, x_pl_max)
            else:
                x_pl_max = canvas.leader(
                    bx_outer_l,
                    y_front_base + float(y_bores_in_bb[0]["cz"]) + r_b,
                    bx_outer_l + max(1.2, 1.8 * dim_h),
                    ly_top + tier2 + 2.15 * dim_h,
                    f"{len(y_port_bores)}x Ø{_fmt_mm(d_b)} 侧壁馈通通孔",
                    txt_h=dim_h,
                )
                x_bb_max = max(x_bb_max, x_pl_max)
        else:
            # Lead cleanly down-left (or up-left) from outer port mouth in C-C / Top View -> zero wall/text crossing!
            b_cc = min(y_port_bores, key=lambda bb: float(bb["cx"]))
            y_mouth = (oy0 if str(b_cc["wall_side"]) == "-y" else oy1) + y_cc_shift
            if str(b_cc["wall_side"]) == "-y":
                elbow_y_cc = oy0 + y_cc_shift - max(1.6, 2.6 * dim_h)
            else:
                elbow_y_cc = oy1 + y_cc_shift + max(1.6, 2.6 * dim_h)
            canvas.leader(
                float(b_cc["cx"]) - r_b,
                y_mouth,
                ox0 - max(1.6, 2.5 * dim_h),
                elbow_y_cc,
                f"{len(y_port_bores)}x Ø{_fmt_mm(d_b)} 侧壁馈通通孔",
                txt_h=dim_h,
            )

    hat_d = meta.get("top_hat_diameter_mm")
    hat_t = meta.get("top_hat_thickness_mm")
    rod_d = meta.get("rod_diameter_mm")
    y_bb_note = bot_y - bb_bot_tail - 1.65 * dim_h
    if rod_d is not None:
        if hat_d and hat_t and str(meta.get("post_style", "")) in ("t_shaped_sir", "stepped_sir", "top_hat_disk"):
            sec_note = f"杆宽 {_fmt_mm(float(rod_d))} / T头 {_fmt_mm(float(hat_d))}x{_fmt_mm(float(hat_t))}"
        elif str(meta.get("post_style", "")) == "hollow_post" and meta.get("hollow_bore_diameter_mm"):
            sec_note = (
                f"杆径 {_fmt_mm(float(rod_d))} / 空心孔 Ø{_fmt_mm(float(meta['hollow_bore_diameter_mm']))}"
            )
        else:
            sec_note = f"谐振杆径 {_fmt_mm(float(rod_d))}"
        x_note_max = canvas.text("DIMENSIONS", bx_outer_l, y_bb_note, dim_h, sec_note, h_align="left")
        x_bb_max = max(x_bb_max, x_note_max)

    y_front_title_max = min(y_below_aa_items - 1.45 * txt_h, y_bb_note - 1.85 * txt_h, bot_y - bb_bot_tail - 4.8 * dim_h)

    # --- 3. Section Cut Symbols A-A, B-B, and (when split) C-C / D-D ---
    cut_len = max(0.85, 2.0 * dim_h)
    arr_cut = max(0.30, 0.90 * dim_h)

    # C-C / D-D horizontal section cut indicators on open RIGHT side of B-B (GB/T 4458.6 — always emitted when split!)
    if y_dd_shift is not None:
        x_cd0 = bx_outer_r + 0.55 * cut_len
        x_cd1 = x_cd0 + 0.78 * cut_len
        x_cd_mid = 0.5 * (x_cd0 + x_cd1)
        y_c_cut = y_front_base + 0.25 * cav_h
        y_d_cut = y_front_base + 0.78 * cav_h
        # C-C looks downward (-Z) at bottom upright posts
        canvas.line("OUTLINE", x_cd0, y_c_cut, x_cd1, y_c_cut)
        canvas.line("OUTLINE", x_cd0, y_c_cut + 0.06, x_cd1, y_c_cut + 0.06)
        canvas.line("OUTLINE", x_cd_mid, y_c_cut, x_cd_mid, y_c_cut - 0.85 * cut_len)
        canvas.arrow("OUTLINE", x_cd_mid, y_c_cut - 0.85 * cut_len, 0.0, -1.0, arr_cut)
        x_c_max = canvas.text(
            "ANNOTATIONS", x_cd1 + 0.45 * dim_h, y_c_cut - 0.85 * cut_len - 0.25 * txt_h, txt_h, "C", h_align="left"
        )
        # D-D looks upward (+Z) at top inverted posts
        canvas.line("OUTLINE", x_cd0, y_d_cut, x_cd1, y_d_cut)
        canvas.line("OUTLINE", x_cd0, y_d_cut + 0.06, x_cd1, y_d_cut + 0.06)
        canvas.line("OUTLINE", x_cd_mid, y_d_cut, x_cd_mid, y_d_cut + 0.85 * cut_len)
        canvas.arrow("OUTLINE", x_cd_mid, y_d_cut + 0.85 * cut_len, 0.0, 1.0, arr_cut)
        x_d_max = canvas.text(
            "ANNOTATIONS", x_cd1 + 0.45 * dim_h, y_d_cut + 0.85 * cut_len - 0.25 * txt_h, txt_h, "D", h_align="left"
        )
        x_bb_max = max(x_bb_max, x_c_max, x_d_max)

    # Offset A-A cut bars strictly OUTSIDE end_wall port centerline extensions!
    x_port_ext = max(0.50, 0.40 * max(t_x_in, t_x_out)) if x_port_bores else 0.0
    y_a_line = y_cut_a + y_cc_shift
    for sx_end, sgn_x in (
        (ox0 - x_port_ext - 0.85 * cut_len, -1.0),
        (ox1 + x_port_ext + 0.85 * cut_len, 1.0),
    ):
        canvas.line("OUTLINE", sx_end - 0.42 * cut_len, y_a_line, sx_end + 0.42 * cut_len, y_a_line)
        canvas.line("OUTLINE", sx_end - 0.42 * cut_len, y_a_line + 0.06, sx_end + 0.42 * cut_len, y_a_line + 0.06)
        canvas.line("OUTLINE", sx_end, y_a_line, sx_end, y_a_line + cut_len)
        canvas.arrow("OUTLINE", sx_end, y_a_line + cut_len, 0.0, 1.0, arr_cut)
        canvas.text(
            "ANNOTATIONS",
            sx_end + sgn_x * 0.65 * dim_h,
            y_a_line + cut_len + 0.18 * dim_h,
            1.02 * txt_h,
            "A",
            h_align="center",
        )

    # Account for vertical side_wall port centerline overhang above oy1 / below oy0 so R-tags NEVER get pierced!
    y_port_ext = max(0.35, 0.35 * max(t_y_neg, t_y_pos)) if y_port_bores else 0.0
    tag_clear_top = (y_port_ext + 0.55 * tag_h) if y_port_bores else (0.35 * tag_h)
    tag_clear_bot = (y_port_ext + 1.55 * tag_h) if y_port_bores else (1.35 * tag_h)

    # Tag resonators cleanly above C-C (upright) & D-D (inverted) — handles BOTH inline and U-folded reversed_post!
    if centers and not is_folded:
        for i_c, (cx_c, _cy_c) in enumerate(centers):
            is_inv = i_c in inverted_indices
            y_v = y_dd_shift if (y_dd_shift is not None and is_inv) else y_cc_shift
            canvas.text(
                "ANNOTATIONS", float(cx_c), oy1 + y_v + tag_clear_top, tag_h, f"R{i_c + 1}", h_align="center"
            )
    elif centers and is_folded:
        for i_c, (cx_c, cy_c) in enumerate(centers):
            is_inv = i_c in inverted_indices
            y_v = y_dd_shift if (y_dd_shift is not None and is_inv) else y_cc_shift
            if float(cy_c) >= 0.0:
                canvas.text(
                    "ANNOTATIONS", float(cx_c), oy1 + y_v + tag_clear_top, tag_h, f"R{i_c + 1}", h_align="center"
                )
            else:
                canvas.text(
                    "ANNOTATIONS", float(cx_c), oy0 + y_v - tag_clear_bot, tag_h, f"R{i_c + 1}", h_align="center"
                )

    # B-B vertical cutting-plane symbol on C-C / Top View at x_cut_b (strictly clear of R-tags & side_wall port CLs!)
    y_b_top0 = oy1 + y_cc_shift + tag_clear_top + 1.85 * tag_h
    y_b_top1 = y_b_top0 + 0.78 * cut_len
    y_b_bot_start = oy0 + y_cc_shift - (
        (tag_clear_bot + 0.85 * tag_h) if is_folded else max(y_port_ext + 0.45 * cut_len, 0.55 * cut_len)
    )
    y_b_bot_end = y_b_bot_start - 0.78 * cut_len
    for yb0, yb1, yb_mid in (
        (y_b_top0, y_b_top1, 0.5 * (y_b_top0 + y_b_top1)),
        (y_b_bot_end, y_b_bot_start, 0.5 * (y_b_bot_end + y_b_bot_start)),
    ):
        canvas.line("OUTLINE", x_cut_b, yb0, x_cut_b, yb1)
        canvas.line("OUTLINE", x_cut_b + 0.06, yb0, x_cut_b + 0.06, yb1)
        canvas.line("OUTLINE", x_cut_b, yb_mid, x_cut_b + cut_len, yb_mid)
        canvas.arrow("OUTLINE", x_cut_b + cut_len, yb_mid, 1.0, 0.0, arr_cut)
        canvas.text(
            "ANNOTATIONS",
            x_cut_b + cut_len + 0.55 * dim_h,
            yb_mid - 0.42 * txt_h,
            1.02 * txt_h,
            "B",
            h_align="left",
        )

    # Lowest Y of plan view(s) + clean left end-wall clearance & first pitch below the lowest plan view
    low_y_plan = oy0 + (y_dd_shift if y_dd_shift is not None else y_cc_shift)
    if y_dd_shift is None:
        low_y_plan = min(low_y_plan, y_b_bot_end - 0.35 * dim_h)
    elif is_folded:
        low_y_plan = min(low_y_plan, oy0 + y_dd_shift - tag_clear_bot - 0.35 * dim_h)

    xs_unique = sorted({round(float(cx), 4) for cx, _cy in centers})
    if len(xs_unique) >= 2 and not is_folded:
        y_dim_p = low_y_plan - tier1
        canvas.dim_horizontal(
            ix0,
            xs_unique[0],
            oy0 + (y_dd_shift if y_dd_shift is not None else y_cc_shift),
            y_dim_p,
            _fmt_mm(xs_unique[0] - ix0),
            txt_h=dim_h,
            text_above=False,
            outside_text_side="left",
            shared_side="right",
        )
        canvas.dim_horizontal(
            xs_unique[0],
            xs_unique[1],
            oy0 + (y_dd_shift if y_dd_shift is not None else y_cc_shift),
            y_dim_p,
            _fmt_mm(xs_unique[1] - xs_unique[0]),
            txt_h=dim_h,
            text_above=False,
            outside_text_side="right",
            shared_side="left",
        )
        return y_dim_p - 1.75 * dim_h, y_front_title_max, x_bb_max, y_b_bot_end

    return low_y_plan - 1.25 * txt_h, y_front_title_max, x_bb_max, y_b_bot_end


def _emit_assembly_reference_panel(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    x_ref_start: float,
    y_front_base: float,
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    txt_h: float,
) -> None:
    """Emit side-by-side Assembly Reference Schematic strictly on ASSEMBLY_REF layer (including frame!)."""
    if model.filter_kind != "coaxial_cavity":
        return

    bmin, bmax = model.bounding_box_mm
    ox0, oy0, oz0 = hbox_min
    ox1, oy1, oz1 = hbox_max
    span_x_full = max(1.0, float(bmax[0] - bmin[0]))
    span_y_full = max(1.0, float(bmax[1] - bmin[1]))
    span_z_full = max(1.0, float(bmax[2] - bmin[2]))
    x_shift_xz = x_ref_start - float(bmin[0])
    ref_gap = max(2.8, 0.48 * span_y_full)
    # First-Angle YZ midpoint for assembly reference: [x_left_ref_mid - bmax[1], x_left_ref_mid - bmin[1]]
    x_left_ref_mid = x_shift_xz + float(bmax[0]) + ref_gap + float(bmax[1])

    pad = max(1.6, 2.5 * txt_h)
    frame_x0 = x_ref_start - pad
    frame_x1 = _yz_x(x_left_ref_mid, float(bmin[1])) + pad
    # Ensure frame encloses the header & footer text completely
    hdr_txt = "装配参考示意图 (含调谐螺钉/螺母及馈通组件, 加工可关闭 ASSEMBLY_REF 图层)"
    ftr_txt = f"总装包络(含外购螺钉/螺母): X={span_x_full:.2f} x Y={span_y_full:.2f} x Z={span_z_full:.2f} mm"
    min_frame_w = max(
        0.90 * txt_h * _display_char_units(hdr_txt),
        0.78 * txt_h * _display_char_units(ftr_txt),
    ) + 1.2 * pad
    frame_x1 = max(frame_x1, frame_x0 + min_frame_w)
    frame_y0 = y_front_base + min(oz0, float(bmin[2])) - 3.4 * txt_h
    frame_y1 = y_front_base + max(oz1, float(bmax[2])) + 3.4 * txt_h

    # Frame strictly on ASSEMBLY_REF layer so turning ASSEMBLY_REF off hides EVERYTHING in this panel!
    canvas.rect("ASSEMBLY_REF", frame_x0, frame_y0, frame_x1, frame_y1)
    canvas.rect("ASSEMBLY_REF", x_shift_xz + ox0, y_front_base + oz0, x_shift_xz + ox1, y_front_base + oz1)
    bx_l, bx_r = sorted((_yz_x(x_left_ref_mid, oy0), _yz_x(x_left_ref_mid, oy1)))
    canvas.rect("ASSEMBLY_REF", bx_l, y_front_base + oz0, bx_r, y_front_base + oz1)

    is_folded = str(model.metadata.get("layout", "")) in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")
    is_hollow_ref = model.metadata.get("post_style") == "hollow_post"
    hollow_ref_bounds: dict[int, list[tuple[tuple[float, float, float], tuple[float, float, float]]]] = {}
    for part in model.parts:
        cat = part.category
        pid = part.id
        if cat == "resonator":
            r_idx = _part_resonator_index(pid)
            if is_hollow_ref and r_idx is not None:
                for prim in part.primitives:
                    hollow_ref_bounds.setdefault(r_idx, []).append(prim.bounds_mm)
                continue
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
            if is_folded or pid in ("resonator_1", "resonator_2") or pid.startswith(
                ("resonator_1_", "resonator_2_", "port1_tap_arm")
            ):
                for prim in part.primitives:
                    _project_primitive_yz(
                        canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                    )
        elif cat in ("iris_wall", "tuning_screw"):
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
                _project_primitive_yz(
                    canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                )
        elif cat == "housing" and "loop_bracket" in pid.lower():
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
                if is_folded or pid.startswith("port1"):
                    _project_primitive_yz(
                        canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                    )
        elif cat == "port":
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
            if is_folded or pid.startswith("port1"):
                for prim in part.primitives:
                    _project_primitive_yz(
                        canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                    )
        elif pid.lower().startswith("top_load_ceramic_") or str(part.material).lower() == "top_load_ceramic":
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
            if is_folded or pid.lower().endswith(("_1", "_2")):
                for prim in part.primitives:
                    _project_primitive_yz(
                        canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                    )

    for r_idx, b_list in hollow_ref_bounds.items():
        x0_p = min(b[0][0] for b in b_list)
        y0_p = min(b[0][1] for b in b_list)
        z0_p = min(b[0][2] for b in b_list)
        x1_p = max(b[1][0] for b in b_list)
        y1_p = max(b[1][1] for b in b_list)
        z1_p = max(b[1][2] for b in b_list)
        canvas.rect("ASSEMBLY_REF", x_shift_xz + x0_p, y_front_base + z0_p, x_shift_xz + x1_p, y_front_base + z1_p)
        if is_folded or r_idx in (0, 1):
            xa, xb = sorted((_yz_x(x_left_ref_mid, y0_p), _yz_x(x_left_ref_mid, y1_p)))
            canvas.rect("ASSEMBLY_REF", xa, y_front_base + z0_p, xb, y_front_base + z1_p)

    canvas.text("ASSEMBLY_REF", frame_x0 + 0.5 * pad, frame_y1 - 1.75 * txt_h, 0.90 * txt_h, hdr_txt)
    canvas.text("ASSEMBLY_REF", frame_x0 + 0.5 * pad, frame_y0 + 0.65 * txt_h, 0.78 * txt_h, ftr_txt)
