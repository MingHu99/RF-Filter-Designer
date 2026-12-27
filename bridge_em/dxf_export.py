"""Standalone AutoCAD DXF (AC1009 / R12 Metric Millimetres) GB/T Machining Drawing Exporter.

Generates production-ready 2D CNC / Wire-EDM machining drawings following Chinese National
Standards (GB/T 14691 长仿宋字体, GB/T 4458.1 第一角画法, GB/T 4458.4 尺寸注法,
GB/T 4458.6 剖视图, GB/T 4459.1 螺纹画法):

  * Legacy single Top View (``three_view=False``) at exact 1:1 world XY coordinates.
  * Full GB/T Machining Drawing (``three_view=True``, default):
      1. Main machining area (LEFT) — **machined metal parts & holes ONLY** (zero purchased
         screws, hex locknuts, PTFE insulators/bushings, or connector pins):
           - A-A Full Section Front View (XZ) with 45 deg solid-metal hatching (skipping all
             threaded & port bores), R1..RN resonator tags, and full GB/T linear dimensions
           - B-B Section Left View (YZ, GB/T First-Angle projection: +Y rear on left, -Y front
             on right) with opposing 45/135 deg hatching distinguishing body vs split cover plate
           - Split Horizontal Section Views for interdigital filters (C-C bottom upright posts
             & bottom threaded holes; D-D top inverted posts & top threaded holes) so upper and
             lower resonators never mash together; single clean Top View (XY) for non-interdigital
           - Ruled Resonator & Hole Coordinate Table (``谐振杆及孔位加工坐标明细表``) explicitly
             specifying per-resonator height L_i (±0.01 mm), coordinates, mounting face, head/bore
             spec, opposing thread hole, and pitch/end clearance
           - Chinese GB/T Technical Requirements block (``技术要求``)
      2. Optional Assembly Reference panel (RIGHT, dedicated ``ASSEMBLY_REF`` layer including
         its frame) — preserves the assembled XZ + YZ schematic with tuning screws, hex locknuts,
         and feedthrough insulators/pins for quick assembly cross-check (toggle layer off for shop).
"""

from __future__ import annotations

# Preserve the original module namespace for callers importing helpers directly.
import math as math
import re as re
from collections.abc import Sequence as Sequence

from bridge_em.dxf_canvas import (  # noqa: F401
    _DXF_LAYERS,
    _GB_BIG_FONT,
    _GB_PRIMARY_FONT,
    _GB_TEXT_STYLE,
    _GB_WIDTH_FACTOR,
    _display_char_units,
    _dxf_pair,
    _DxfCanvas,
    decode_dxf_gb_text,
    encode_dxf_gb_text,
    serialize_r12_dxf,
)
from bridge_em.dxf_export_annotations import (  # noqa: F401
    _emit_assembly_reference_panel,
    _emit_machining_dimensions,
    _emit_non_coax_machining_dimensions,
    _emit_resonator_coordinate_table,
)
from bridge_em.dxf_export_holes import (  # noqa: F401
    _NON_COAX_3D_CAVITY_KINDS,
    _NON_COAX_COAXIAL_PORT_KINDS,
    _NON_METAL_MATERIALS,
    _collect_inverted_indices,
    _collect_port_bores,
    _collect_threaded_holes,
    _emit_gb_threaded_holes_section,
    _emit_gb_threaded_holes_top,
    _emit_port_bores_section,
    _emit_port_bores_top,
    _fmt_metric_thread,
    _fmt_mm,
    _format_hole_group_label,
    _is_external_hex_locknut_prim,
    _is_planar_or_siw_filter,
    _is_purchased_nonmetal_part,
    _part_resonator_index,
    _resolve_machined_housing_box,
    _resolve_split_plane,
    _subtract_intervals,
    _yz_x,
)
from bridge_em.dxf_export_views import (  # noqa: F401
    _emit_machining_section_views,
    _emit_plan_view_xy,
    _project_primitive_xz,
    _project_primitive_yz,
    _resolve_section_cut_planes,
)
from bridge_em.geometry_3d import (  # noqa: F401
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    OrientedPrismPrimitive3D,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    RevolvedProfilePrimitive3D,
    SolidPrimitive3D,
    _ensure_ccw_polygon_2d,
)
from bridge_em.gerber_export import is_planar_pcb_model  # noqa: F401


def export_dxf_string(
    model: Filter3DModel,
    *,
    three_view: bool = True,
    include_assembly_ref: bool = True,
) -> str:
    """Export strict AutoCAD R12 (AC1009, mm) GB/T machining drawing with optional assembly reference."""
    if not isinstance(model, Filter3DModel) or not model.parts:
        raise ValueError("model must be a non-empty Filter3DModel.")

    if _is_planar_or_siw_filter(model):
        from bridge_em.dxf_pcb import export_planar_siw_dxf_string

        return export_planar_siw_dxf_string(model)

    bmin, bmax = model.bounding_box_mm
    hbox_min, hbox_max, walls = _resolve_machined_housing_box(model)
    init_min = hbox_min if (three_view and model.filter_kind == "coaxial_cavity") else bmin
    init_max = hbox_max if (three_view and model.filter_kind == "coaxial_cavity") else bmax
    canvas = _DxfCanvas(init_min, init_max)

    split_plane, split_side = _resolve_split_plane(model)
    threaded_holes = _collect_threaded_holes(model)
    port_bores = _collect_port_bores(model, hbox_min, hbox_max, walls)
    inverted_indices = _collect_inverted_indices(model)
    split_upper_lower = bool(three_view and model.filter_kind == "coaxial_cavity" and inverted_indices)

    # 1. Primary Horizontal Plan / C-C Bottom-Post Section View at original world XY coordinates
    _emit_plan_view_xy(
        canvas,
        model,
        machining_only=bool(three_view),
        include_split_line=bool(three_view),
        split_plane=split_plane,
        split_side=split_side,
        threaded_holes=threaded_holes,
        port_bores=port_bores,
        walls=walls or None,
        y_shift=0.0,
        post_filter="upright" if split_upper_lower else None,
        inverted_indices=inverted_indices,
        hole_face_filter="bottom" if split_upper_lower else None,
    )

    # 2. Full GB/T Machining Section Views, Split D-D Top-Post View, Coordinate Table, Notes & Assembly Ref
    if three_view:
        meta = model.metadata
        ox0, oy0, oz0 = hbox_min
        ox1, oy1, oz1 = hbox_max
        span_x = max(1.0, float(ox1 - ox0))
        span_y = max(1.0, float(oy1 - oy0))
        span_z = max(0.5, float(oz1 - oz0))
        txt_h = max(0.42, min(1.8, 0.032 * max(span_x, 12.0)))
        dim_h = max(0.34, 0.72 * txt_h)
        cut_len = max(0.85, 2.0 * dim_h)

        # Generous non-overlapping view gutters (clears A-A title, B-B split overhang, and side_wall port CLs!)
        y_port_pad = max(0.35, 0.35 * max(walls.get("t_y_neg", 0.0), walls.get("t_y_pos", 0.0))) if any(
            str(b["axis"]) == "y" for b in port_bores
        ) else 0.0
        view_gap_y = max(8.5, 1.15 * max(span_y, span_z), 13.5 * txt_h) + y_port_pad
        view_gap_x = max(8.8, 1.25 * max(span_y, span_z), 13.0 * txt_h)

        y_front_base = float(oy1) + view_gap_y - float(oz0)
        # First-Angle Left View midpoint: world +Y (oy1) sits at ox1 + view_gap_x, -Y (oy0) at ox1 + view_gap_x + span_y
        x_left_mid = float(ox1) + view_gap_x + float(oy1)
        y_cut_a, x_cut_b, bb_rep_indices = _resolve_section_cut_planes(model, inverted_indices)

        _emit_machining_section_views(
            canvas,
            model,
            y_front_base=y_front_base,
            x_left_mid=x_left_mid,
            split_plane=split_plane,
            split_side=split_side,
            y_cut_a=y_cut_a,
            x_cut_b=x_cut_b,
            bb_rep_indices=bb_rep_indices,
            inverted_indices=inverted_indices,
            threaded_holes=threaded_holes,
            port_bores=port_bores,
            hbox_min=hbox_min,
            hbox_max=hbox_max,
            walls=walls,
        )

        # Separate D-D Top-Mounted Inverted Resonator View cleanly below C-C for interdigital / reversed_post!
        y_dd_shift: float | None = None
        if split_upper_lower:
            dd_gap = max(5.6, 0.65 * span_y, 8.2 * txt_h) + 2.0 * y_port_pad
            y_dd_shift = float(oy0) - dd_gap - float(oy1)
            _emit_plan_view_xy(
                canvas,
                model,
                machining_only=True,
                include_split_line=True,
                split_plane=split_plane,
                split_side=split_side,
                threaded_holes=threaded_holes,
                port_bores=port_bores,
                walls=walls or None,
                y_shift=y_dd_shift,
                post_filter="inverted",
                inverted_indices=inverted_indices,
                hole_face_filter="top",
            )

        low_y_after_dims, y_front_title, x_bb_max, y_bb_cut_bot = _emit_machining_dimensions(
            canvas,
            model,
            y_front_base=y_front_base,
            x_left_mid=x_left_mid,
            y_cc_shift=0.0,
            y_dd_shift=y_dd_shift,
            y_cut_a=y_cut_a,
            x_cut_b=x_cut_b,
            inverted_indices=inverted_indices,
            threaded_holes=threaded_holes,
            port_bores=port_bores,
            hbox_min=hbox_min,
            hbox_max=hbox_max,
            walls=walls,
            txt_h=txt_h,
        )

        # View Titles (placed strictly below all R-tags, B-B cut markers, and bottom-hole leaders!)
        if model.filter_kind == "coaxial_cavity":
            front_title = "A-A 全剖视图 (主视 · 机加工件)"
            left_title = (
                "B-B 剖视图 (左视 · 示ZX分体侧盖板)"
                if split_plane == "ZX"
                else "B-B 剖视图 (左视 · 示XY分体顶盖板)"
            )
            top_view_title = "俯视图 (XY · 机加工件)"
            note1_text = (
                f"1. 机加工金属壳体外形: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm "
                f"(N={model.order} 阶, 不含外购螺钉/螺母及绝缘子)。"
            )
        else:
            _non_coax_titles: dict[str, tuple[str, str, str, str]] = {
                "waveguide_circular": (
                    "主视图 (XZ · 圆波导 TE111 轴向视图)",
                    "左视图 (YZ · 圆波导端面/耦合孔视图)",
                    "俯视图 (XY · 圆波导总图)",
                    f"1. 圆波导 TE111 滤波器总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含法兰/膜片与调谐结构)。",
                ),
                "waveguide_iris": (
                    "主视图 (XZ · 矩形波导 H-面膜片滤波器)",
                    "左视图 (YZ · 波导口径/法兰视图)",
                    "俯视图 (XY · 矩形波导总图)",
                    f"1. 矩形波导膜片滤波器总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含法兰/膜片腔体)。",
                ),
                "dielectric_resonator": (
                    "主视图 (XZ · 介质谐振器腔体视图)",
                    "左视图 (YZ · 介质谐振器侧视图)",
                    "俯视图 (XY · 介质谐振器总图)",
                    f"1. 介质谐振器 (DR) 滤波器总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含陶瓷环/支撑柱/屏蔽腔)。",
                ),
                "bandstop_notch": (
                    "主视图 (XZ · 同轴陷波带阻滤波器)",
                    "左视图 (YZ · 同轴母线/侧腔视图)",
                    "俯视图 (XY · 同轴带阻总图)",
                    f"1. 同轴陷波带阻滤波器总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含50Ω主母线与交替侧耦陷波腔)。",
                ),
                "diplexer_manifold": (
                    "主视图 (XZ · 双工器公共端与分支通道视图)",
                    "左视图 (YZ · 双工器侧视图)",
                    "俯视图 (XY · 双工器总图)",
                    f"1. 双工器公共汇流腔总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含公共端口与Tx/Rx支路)。",
                ),
            }
            front_title, left_title, top_view_title, note1_text = _non_coax_titles.get(
                model.filter_kind,
                (
                    f"主视图 (XZ · {model.filter_kind})",
                    f"左视图 (YZ · {model.filter_kind})",
                    f"俯视图 (XY · {model.filter_kind})",
                    f"1. 滤波器三维包络外形: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶)。",
                ),
            )

        aa_title_max_x = canvas.text("ANNOTATIONS", ox0, y_front_title, txt_h, front_title)
        bb_title_x0 = max(_yz_x(x_left_mid, oy1), aa_title_max_x + 2.0 * txt_h)
        bb_title_max_x = canvas.text("ANNOTATIONS", bb_title_x0, y_front_title, txt_h, left_title)
        x_bb_max = max(x_bb_max, bb_title_max_x)

        if split_upper_lower and y_dd_shift is not None:
            y_cc_title = min(oy0 - 1.55 * cut_len - 1.65 * txt_h, y_bb_cut_bot - 1.55 * txt_h)
            canvas.text(
                "ANNOTATIONS",
                ox0,
                y_cc_title,
                txt_h,
                "C-C 剖视图 (俯视 · 底面直立谐振杆及底壁螺孔)",
            )
            canvas.text(
                "ANNOTATIONS",
                ox0,
                low_y_after_dims - 1.35 * txt_h,
                txt_h,
                "D-D 剖视图 (顶壁视图 · 顶面倒置谐振杆及顶壁螺孔)",
            )
            y_after_titles = low_y_after_dims - 2.8 * txt_h
        else:
            canvas.text("ANNOTATIONS", ox0, low_y_after_dims - 1.35 * txt_h, txt_h, top_view_title)
            y_after_titles = low_y_after_dims - 2.8 * txt_h

        # Ruled Resonator & Hole Coordinate Table (handles arbitrary distinct rod heights L1..LN!)
        table_top = y_after_titles - 1.9 * txt_h
        table_bot = _emit_resonator_coordinate_table(
            canvas,
            model,
            x0=ox0,
            y_top=table_top,
            txt_h=txt_h,
            inverted_indices=inverted_indices,
            threaded_holes=threaded_holes,
            walls=walls,
        )

        # Chinese GB/T Technical Requirements Block (技术要求) cleanly below the table
        notes_y0 = table_bot - 1.95 * txt_h
        note_step = 1.48 * txt_h
        nh = 0.80 * txt_h
        tech_lines: list[str] = [
            "技术要求 (GB/T 14691 长仿宋 / 第一角画法 / 单位: mm):",
            note1_text,
        ]
        if model.filter_kind == "coaxial_cavity":
            r_corner = float(meta.get("cavity_corner_radius_mm") or 0.0)
            fillet_str = f"; 内腔圆角 R{_fmt_mm(r_corner)}" if r_corner > 1e-4 else ""
            if split_plane == "ZX":
                cov_t = walls["t_y_neg"] if split_side == "-y" else walls["t_y_pos"]
                tech_lines.append(
                    f"2. 分体工艺: ZX面平板侧盖板(厚 {_fmt_mm(cov_t)} mm) + 一体慢走丝腔体本体; 线切割最小净隙 >= 0.40 mm{fillet_str}。"
                )
            else:
                tech_lines.append(
                    f"2. 分体工艺: XY面分体顶盖板(厚 {_fmt_mm(walls['t_z_top'])} mm) + 三轴立铣一体腔体; 最小净隙 >= 0.40 mm{fillet_str}。"
                )
            if threaded_holes:
                top_hs = [h for h in threaded_holes if str(h["face"]) == "top"]
                bot_hs = [h for h in threaded_holes if str(h["face"]) == "bottom"]
                parts_th: list[str] = []
                if top_hs:
                    parts_th.append(_format_hole_group_label(top_hs, "顶壁"))
                if bot_hs:
                    parts_th.append(_format_hole_group_label(bot_hs, "底壁"))
                tech_lines.append(
                    f"3. 螺纹通孔 (GB/T 4459.1): {' / '.join(parts_th)}, 孔口去毛刺且严禁倒角损伤内腔棱边。"
                )
            if port_bores:
                d_set = sorted({round(float(b["d_bore"]), 3) for b in port_bores})
                d_txt = "/".join(f"Ø{_fmt_mm(d)}" for d in d_set)
                pface = str(meta.get("port_face", "end_wall"))
                pface_cn = {"end_wall": "端壁", "side_wall": "侧壁", "bottom_floor": "底壁"}.get(pface, pface)
                tech_lines.append(
                    f"4. 端口绝缘子穿墙孔({pface_cn}): {len(port_bores)}x {d_txt} 通孔 (按馈通焊套 H7 铰孔), 严禁混入绝缘子装配实体。"
                )
            detail_bits: list[str] = ["各杆独立高度 L1..LN 与坐标见上表"]
            tap_w = meta.get("tap_arm_width_mm")
            tap_t = meta.get("tap_arm_thickness_mm")
            tap_clr = meta.get("tap_wall_clearance_effective_mm") or meta.get("tap_wall_clearance_mm")
            tap_hs = meta.get("tap_heights_mm")
            if tap_w and tap_t and any("tap_arm" in p.id for p in model.parts):
                floor_gap_s = ""
                if isinstance(tap_hs, (list, tuple)) and tap_hs:
                    fg = max(0.0, float(tap_hs[0]) - 0.5 * float(tap_t))
                    floor_gap_s = f"/底隙{_fmt_mm(fg)}"
                clr_s = f"/壁隙{_fmt_mm(float(tap_clr))}" if tap_clr else ""
                detail_bits.append(f"抽头臂 宽{_fmt_mm(float(tap_w))}x厚{_fmt_mm(float(tap_t))}{clr_s}{floor_gap_s}")
            iris_ws = meta.get("iris_widths_mm")
            if str(meta.get("layout", "")) in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet") and isinstance(iris_ws, (list, tuple)) and iris_ws:
                active_iw = [float(w_i) for w_i in iris_ws if float(w_i) > 1e-6]
                if active_iw:
                    iw_s = "/".join(_fmt_mm(w_i) for w_i in active_iw)
                    detail_bits.append(f"耦合窗宽 {iw_s}")
            tech_lines.append(
                f"5. 关键加工特征: {'; '.join(detail_bits)}; 射频关键尺寸公差 ±0.01 mm, 未注公差按 GB/T 1804-m。"
            )
            screw_note = (
                "装配后用调谐螺钉与六角锁紧螺母锁紧调谐。"
                if threaded_holes
                else "无螺钉定频结构, 装配盖板后直接测试。"
            )
            tech_lines.append(
                f"6. 材质与镀层: 6061-T6 铝合金或无氧铜, 内腔化学镀银 5~8 um (Ra <= 0.8 um), {screw_note}"
            )
        for idx_l, line_txt in enumerate(tech_lines):
            canvas.text("ANNOTATIONS", ox0, notes_y0 - idx_l * note_step, nh, line_txt)

        # ISO 1101 / GB/T 1182 GD&T Feature Control Frame Block on dedicated GDT_CALLOUTS layer
        gdt_top = notes_y0 - (len(tech_lines) + 0.6) * note_step
        gdt_row_h = 1.65 * txt_h
        gdt_w = max(span_x, 42.0 * nh)
        gdt_feature_label = {
            "waveguide_iris": "[ 膜片/波导腔 ]",
            "waveguide_circular": "[ 圆波导腔/耦合孔 ]",
            "dielectric_resonator": "[ 介质谐振器/孔位 ]",
            "bandstop_notch": "[ 带阻谐振腔/母线 ]",
            "diplexer_manifold": "[ 双工器分支腔/公共端 ]",
        }.get(model.filter_kind, "[ 谐振杆/孔位 ]")
        gdt_rows = [
            "GD&T 形位公差基准控制框 (ISO 1101 / GB/T 1182):",
            "[ 基准 A ] 底壁安装/内腔基准面 · 平面度 [ FLAT | 0.02 ] · 表面粗糙度 Ra <= 0.8 um",
            "[ 基准 B ] 端口端壁基准面 · 垂直度 [ PERP | 0.02 | A ] · 端口孔同轴度 [ COAX | Ø0.03 | A | B ]",
            f"{gdt_feature_label} 位置度 [ POS | Ø0.03 | A | B ] · 关键射频尺寸 ±0.01 mm · 未注公差 ISO 2768-mK",
        ]
        gdt_bot = gdt_top - len(gdt_rows) * gdt_row_h
        canvas.rect("GDT_CALLOUTS", ox0, gdt_bot, ox0 + gdt_w, gdt_top)
        for r_i, gdt_txt in enumerate(gdt_rows):
            ry_top = gdt_top - r_i * gdt_row_h
            if r_i > 0:
                canvas.line("GDT_CALLOUTS", ox0, ry_top, ox0 + gdt_w, ry_top)
            canvas.text("GDT_CALLOUTS", ox0 + 0.6 * nh, ry_top - 1.15 * txt_h, 0.78 * txt_h, gdt_txt)

        # 3. Optional Side-by-Side Assembly Reference Panel (dynamically placed strictly right of ALL B-B text/dims!)
        if include_assembly_ref and model.filter_kind == "coaxial_cavity":
            x_ref_start = max(
                _yz_x(x_left_mid, oy0) + max(8.0, 1.4 * span_y, 10.0 * txt_h),
                x_bb_max + max(4.5, 6.5 * txt_h),
            )
            _emit_assembly_reference_panel(
                canvas,
                model,
                x_ref_start=x_ref_start,
                y_front_base=y_front_base,
                hbox_min=hbox_min,
                hbox_max=hbox_max,
                txt_h=txt_h,
            )

    return serialize_r12_dxf(canvas)
