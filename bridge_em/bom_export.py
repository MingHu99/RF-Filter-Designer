"""CNC Machining Delivery Pack & Engineering BOM Generator for Coaxial Cavity Filters.

Derives exact workshop coordinates, ISO metric thread & tap-drill callouts, drilled-bore
anti-breakthrough ligament clearances, outer-wall glass-bead feedthrough bore coordinates,
and surface plating notes directly from canonical CoaxialCavity3DParams & native HFSS spec.
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any

from bridge_em.dfm_rules import evaluate_coax_dfm_rules, render_dfm_markdown_section
from bridge_em.geometry_3d import (
    CoaxialCavity3DParams,
    resolve_iris_screw_diameters,
    resolve_tuning_screw_diameters,
)
from bridge_em.solvers import extract_native_coax_hfss_spec

# (nominal_d_mm, label, coarse_pitch_mm, iso_tap_drill_mm)
_METRIC_SPEC_TABLE: tuple[tuple[float, str, float, float], ...] = (
    (0.8, "M0.8", 0.20, 0.60),
    (1.0, "M1.0", 0.25, 0.75),
    (1.2, "M1.2", 0.25, 0.95),
    (1.4, "M1.4", 0.30, 1.10),
    (1.6, "M1.6", 0.35, 1.25),
    (2.0, "M2", 0.40, 1.60),
    (2.5, "M2.5", 0.45, 2.05),
    (3.0, "M3", 0.50, 2.50),
    (4.0, "M4", 0.70, 3.30),
    (5.0, "M5", 0.80, 4.20),
    (6.0, "M6", 1.00, 5.00),
)

_MATERIAL_NOTES: dict[str, str] = {
    "silver": "腔体/杆体表面镀银 (Ag ≥ 5 μm, Ra ≤ 0.8 μm)",
    "copper": "无氧铜 T2 / C10100 本色或防氧化钝化",
    "aluminum": "铝合金 6061-T6 (建议内腔化学镀镍打底 + 镀银 ≥ 5 μm)",
    "brass": "黄铜 H62 / C36000 (建议镀银)",
    "gold": "表面镀金 (Au ≥ 2 μm)",
    "invar_silver": "殷钢 4J36 镀银 (低 CTE 温度补偿)",
    "stainless_steel": "304 不锈钢 (高强度耐磨调谐螺钉)",
}


def _metric_spec(d_mm: float) -> tuple[str, float, float, float]:
    """Return (designation, thread_pitch_mm, iso_tap_drill_mm, cad_clearance_od_mm)."""
    d = max(0.4, float(d_mm))
    nearest = min(_METRIC_SPEC_TABLE, key=lambda r: abs(r[0] - d))
    if abs(nearest[0] - d) <= 0.12:
        label, pitch, tap_drill = nearest[1], nearest[2], nearest[3]
    else:
        label = f"M{d:g}"
        pitch = round(max(0.20, min(1.25, 0.155 * d + 0.06)), 2)
        tap_drill = round(max(0.3, d - pitch), 2)
    # Match exact CAD lid bore outer clearance used for anti-breakthrough ligament checks
    cad_od = 2.0 * ((0.5 * d) / math.cos(math.pi / 16.0) + 0.02)
    return (label, pitch, tap_drill, round(cad_od, 3))


def build_coaxial_machining_bom(
    params: CoaxialCavity3DParams,
    *,
    center_freq_mhz: float | None = None,
    bandwidth_mhz: float | None = None,
    target_rl_db: float | None = None,
    topology: str | None = None,
) -> dict[str, Any]:
    """Build structured CNC machining BOM + Markdown + CSV workshop tables."""
    spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    n = int(params.order)
    layout_name = str(topology or spec.get("layout") or "inline")
    centers = list(spec.get("centers", []))
    inverted_posts = {int(i) for i in spec.get("inverted_posts", [])}
    skip_main_iris_screws = {int(i) for i in spec.get("skip_main_iris_screws", [])}
    tune_diams = list(resolve_tuning_screw_diameters(params))
    iris_diams = list(resolve_iris_screw_diameters(params))
    tune_depths = list(params.tuning_screw_depths_mm)
    main_irises = list(spec.get("main_irises", []))
    ports = list(spec.get("ports", []))
    cross_probes = list(spec.get("cross_probes", []))
    open_cross_irises = list(spec.get("open_cross_irises", []))
    cross_screws = list(spec.get("cross_screws", []))

    from bridge_em.coax_dielectric import resolve_coax_top_dielectric
    from bridge_em.geometry_3d import resolve_housing_wall_thicknesses

    resolved_top_diel = resolve_coax_top_dielectric(
        params,
        inverted_posts=inverted_posts,
        tuning_screw_diameters_mm=tune_diams,
    )
    walls = resolve_housing_wall_thicknesses(params)
    outer_x = float(spec.get("outer_x_neg", spec["outer_x"])) + float(spec.get("outer_x_pos", spec["outer_x"]))
    outer_y = float(spec.get("outer_y_neg", spec["outer_y"])) + float(spec.get("outer_y_pos", spec["outer_y"]))
    outer_z = float(params.cavity_height_mm) + walls["t_z_bot"] + walls["t_z_top"]

    housing_mat = str(params.housing_material)
    res_mat = str(params.resonator_material or params.housing_material)
    screw_mat = str(params.screw_material)
    corner_r = float(getattr(params, "cavity_corner_radius_mm", 0.0))

    summary = {
        "order": n,
        "topology": layout_name,
        "center_freq_mhz": round(float(center_freq_mhz), 3) if center_freq_mhz else None,
        "bandwidth_mhz": round(float(bandwidth_mhz), 3) if bandwidth_mhz else None,
        "target_rl_db": round(float(target_rl_db), 2) if target_rl_db else None,
        "envelope_mm": {
            "length_x": round(outer_x, 3),
            "width_y": round(outer_y, 3),
            "height_z": round(outer_z, 3),
        },
        "cavity_width_mm": round(float(params.cavity_width_mm), 3),
        "cavity_height_mm": round(float(params.cavity_height_mm), 3),
        "cross_section": str(params.cross_section),
        "cavity_corner_radius_mm": round(corner_r, 3),
        "wall_thickness_mm": round(float(params.wall_thickness_mm), 3),
        "cover_thickness_mm": round(walls["t_cover"], 3),
        "side_wall_thickness_mm": round(walls["t_side"], 3),
        "port_wall_thickness_mm": round(walls["t_port"], 3),
        "channel_mode": str(getattr(params, "channel_mode", "iris_septum")),
        "post_spacings_mm": list(params.post_spacings_mm) if getattr(params, "post_spacings_mm", None) else None,
        "end_wall_clearances_mm": (
            list(params.end_wall_clearances_mm) if getattr(params, "end_wall_clearances_mm", None) else None
        ),
        "rod_diameter_mm": round(float(params.rod_diameter_mm), 3),
        "post_style": str(params.post_style),
        "post_cross_section": str(params.post_cross_section),
        "top_hat_diameter_mm": (
            round(float(params.top_hat_diameter_mm), 3)
            if params.top_hat_diameter_mm is not None and params.post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir")
            else None
        ),
        "top_hat_thickness_mm": (
            round(float(params.top_hat_thickness_mm), 3)
            if params.top_hat_thickness_mm is not None and params.post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir")
            else None
        ),
        "hollow_bore_diameter_mm": (
            round(float(params.hollow_bore_diameter_mm), 3)
            if params.hollow_bore_diameter_mm is not None and params.post_style == "hollow_post"
            else None
        ),
        "hollow_bore_depth_mm": (
            round(float(params.hollow_bore_depth_mm), 3)
            if params.hollow_bore_depth_mm is not None and params.post_style == "hollow_post"
            else None
        ),
        "housing_material": housing_mat,
        "resonator_material": res_mat,
        "screw_material": screw_mat,
        "plating_notes": {
            "housing": _MATERIAL_NOTES.get(housing_mat, housing_mat),
            "resonator": _MATERIAL_NOTES.get(res_mat, res_mat),
            "screw": _MATERIAL_NOTES.get(screw_mat, screw_mat),
        },
        "top_dielectric": (
            {
                "enabled": True,
                "preset": resolved_top_diel.preset,
                "label": resolved_top_diel.label,
                "er": round(resolved_top_diel.er, 4),
                "tan_d": round(resolved_top_diel.tan_d, 6),
                "material_name": resolved_top_diel.material_name,
                "od_mm": round(resolved_top_diel.od_mm, 3),
                "id_mm": round(resolved_top_diel.id_mm, 3),
                "thickness_mm": round(resolved_top_diel.thickness_mm, 3),
                "min_residual_air_gap_mm": round(resolved_top_diel.min_residual_air_gap_mm, 3),
                "quantity": n,
            }
            if resolved_top_diel.enabled
            else {"enabled": False}
        ),
    }

    # 1. Per-cavity & resonator rows
    cavity_rows: list[dict[str, Any]] = []
    for i in range(n):
        cx, cy = (float(centers[i][0]), float(centers[i][1])) if i < len(centers) else (0.0, 0.0)
        lbl, pitch, tap_drill, cad_od = _metric_spec(tune_diams[i])
        rod_l = float(params.rod_lengths_mm[i])
        gap_mm = float(params.cavity_height_mm) - rod_l
        nom_depth = float(tune_depths[i])
        has_tscrew = nom_depth > 0.005
        mount_face = "bottom_floor" if i in inverted_posts else "top_lid"
        cavity_rows.append(
            {
                "cavity": i + 1,
                "center_x_mm": round(cx, 3),
                "center_y_mm": round(cy, 3),
                "rod_length_mm": round(rod_l, 4),
                "top_gap_mm": round(gap_mm, 4),
                "corner_r_mm": round(corner_r, 3) if params.cross_section == "square" else None,
                "post_orientation": "inverted_lid" if i in inverted_posts else "upright_floor",
                "has_tuning_screw": has_tscrew,
                "screw_mount_face": mount_face if has_tscrew else "none",
                "tuning_screw_spec": f"{lbl}×{pitch:.2f}" if has_tscrew else None,
                "tuning_screw_diameter_mm": round(float(tune_diams[i]), 2) if has_tscrew else None,
                "thread_pitch_mm": pitch if has_tscrew else None,
                "tap_drill_diameter_mm": tap_drill if has_tscrew else None,
                "cad_clearance_od_mm": cad_od if has_tscrew else None,
                "nominal_depth_mm": round(nom_depth, 4),
            }
        )

    # 2. Per-iris & active coupling screw rows (omit phantom holes when depth <= 0.05 or skipped)
    iris_rows: list[dict[str, Any]] = []
    min_ligament_found: float | None = None
    for idx, ir in enumerate(main_irises):
        slot_i = int(ir.get("slot", idx))
        raw_depth = float(ir.get("screw_depth", 0.0))
        has_screw = (raw_depth > 0.05) and (slot_i not in skip_main_iris_screws)
        # Honor CAD aperture-clamped screw diameter when present
        eff_ir_d = float(ir.get("screw_diameter_mm", iris_diams[slot_i] if slot_i < len(iris_diams) else tune_diams[0]))
        cx_ir = float(ir["cx"])
        cy_ir = float(ir["cy"])
        if has_screw:
            lbl, pitch, ir_tap_drill, ir_cad_od = _metric_spec(eff_ir_d)
            ligs: list[float] = []
            for adj_idx in (slot_i, slot_i + 1):
                if (
                    adj_idx < len(centers)
                    and adj_idx not in inverted_posts
                    and cavity_rows[adj_idx]["has_tuning_screw"]
                ):
                    ax, ay = float(centers[adj_idx][0]), float(centers[adj_idx][1])
                    _, _, _, adj_cad_od = _metric_spec(tune_diams[adj_idx])
                    dist = math.hypot(cx_ir - ax, cy_ir - ay)
                    ligs.append(dist - 0.5 * ir_cad_od - 0.5 * adj_cad_od)
            lig_mm = round(min(ligs), 3) if ligs else None
            if lig_mm is not None:
                min_ligament_found = lig_mm if min_ligament_found is None else min(min_ligament_found, lig_mm)
            screw_spec_str: str | None = f"{lbl}×{pitch:.2f}"
            ir_d_out: float | None = round(eff_ir_d, 2)
            ir_pitch_out: float | None = pitch
            ir_drill_out: float | None = ir_tap_drill
            ir_od_out: float | None = ir_cad_od
        else:
            lig_mm = None
            screw_spec_str = None
            ir_d_out = None
            ir_pitch_out = None
            ir_drill_out = None
            ir_od_out = None

        iris_rows.append(
            {
                "window": f"M{slot_i + 1},{slot_i + 2}",
                "orient": str(ir.get("orient", "x")).upper(),
                "center_x_mm": round(cx_ir, 3),
                "center_y_mm": round(cy_ir, 3),
                "width_mm": round(float(ir["width"]), 4),
                "height_mm": round(float(ir["height"]), 4),
                "thickness_mm": round(float(ir["thickness"]), 3),
                "has_coupling_screw": has_screw,
                "coupling_screw_spec": screw_spec_str,
                "coupling_screw_diameter_mm": ir_d_out,
                "thread_pitch_mm": ir_pitch_out,
                "tap_drill_diameter_mm": ir_drill_out,
                "cad_clearance_od_mm": ir_od_out,
                "nominal_depth_mm": round(raw_depth, 4) if has_screw else 0.0,
                "min_ligament_mm": lig_mm,
                "dfm_ok": (lig_mm is None) or (lig_mm >= 0.85),
            }
        )

    # 3. Port & glass-bead feedthrough rows — use p["outer"] for actual CNC housing wall/floor drill coords!
    port_rows: list[dict[str, Any]] = []
    for p_idx, p in enumerate(ports):
        outer = p.get("outer") or p.get("tap", [0.0, 0.0, 0.0])
        tap = p.get("tap", outer)
        port_rows.append(
            {
                "port": f"Port {p_idx + 1}",
                "face": str(params.port_face),
                "tap_style": str(params.tap_style),
                "tap_connection_style": str(params.tap_connection_style),
                "bore_x_mm": round(float(outer[0]), 3),
                "bore_y_mm": round(float(outer[1]), 3),
                "bore_z_mm": round(float(outer[2]), 4),
                "tap_x_mm": round(float(tap[0]), 3),
                "tap_y_mm": round(float(tap[1]), 3),
                "tap_height_z_mm": round(float(tap[2]), 4),
                "feedthrough_preset": str(params.feedthrough_preset),
                "feedthrough_dielectric": str(params.feedthrough_dielectric),
                "pin_diameter_mm": round(float(params.feedthrough_pin_diameter_mm), 3),
                "diel_diameter_mm": round(float(params.feedthrough_diel_diameter_mm or 2.05), 3),
                "wall_bore_diameter_mm": round(float(params.feedthrough_sleeve_diameter_mm or 2.50), 3),
            }
        )

    # 4. Cross-coupling features (probes, open cross-irises, and cross-coupling screws)
    cross_rows: list[dict[str, Any]] = []
    for cp in cross_probes:
        cross_rows.append(
            {
                "pair": f"M{int(cp.get('ci', 0)) + 1},{int(cp.get('cj', 0)) + 1}",
                "kind": "capacitive_probe (PTFE 飞杆探针)",
                "x_mm": round(float(cp.get("cx", 0.0)), 3),
                "y_mm": round(float(cp.get("cy", 0.0)), 3),
                "dimension_mm": round(float(cp.get("pen", 0.0)), 4),
                "screw_spec": None,
                "tap_drill_diameter_mm": None,
                "note": f"单侧伸入深度 {float(cp.get('pen', 0.0)):.3f} mm",
            }
        )
    for ci_ir in open_cross_irises:
        is_box_rail_bom = str(ci_ir.get("orient", "y")).lower() == "x"
        cross_rows.append(
            {
                "pair": f"M{int(ci_ir.get('ci', 0)) + 1},{int(ci_ir.get('cj', 0)) + 1}",
                "kind": "inductive_iris (盒型感性耦合纵窗)" if is_box_rail_bom else "inductive_iris (感性跨耦合窗)",
                "x_mm": round(float(ci_ir.get("cx", 0.0)), 3),
                "y_mm": round(float(ci_ir.get("cy", 0.0)), 3),
                "dimension_mm": round(float(ci_ir.get("width", ci_ir.get("dx", 0.0))), 4),
                "screw_spec": None,
                "tap_drill_diameter_mm": None,
                "note": f"开窗宽度 {float(ci_ir.get('width', ci_ir.get('dx', 0.0))):.3f} mm",
            }
        )
    for cs in cross_screws:
        cs_d = 2.0 * float(cs.get("r", 1.0))
        lbl, pitch, cs_drill, _ = _metric_spec(cs_d)
        cross_rows.append(
            {
                "pair": str(cs.get("name", "CrossScrew")),
                "kind": "coupling_screw (跨耦合螺钉)",
                "x_mm": round(float(cs.get("cx", 0.0)), 3),
                "y_mm": round(float(cs.get("cy", 0.0)), 3),
                "dimension_mm": round(float(cs.get("depth", 0.0)), 4),
                "screw_spec": f"{lbl}×{pitch:.2f}",
                "tap_drill_diameter_mm": cs_drill,
                "note": f"{lbl}×{pitch:.2f} 攻牙底孔 Ø{cs_drill:.2f} mm, 深度 {float(cs.get('depth', 0.0)):.3f} mm",
            }
        )

    # 5. Screw fastener BOM aggregation (only physically present screws > 0.005 mm)
    screw_counts: dict[str, dict[str, Any]] = {}
    for row in cavity_rows:
        if row["has_tuning_screw"] and row["tuning_screw_spec"]:
            k = f"调谐螺钉 {row['tuning_screw_spec']} ({screw_mat})"
            ent = screw_counts.setdefault(
                k, {"role": "调谐螺钉", "spec": row["tuning_screw_spec"], "material": screw_mat, "qty": 0}
            )
            ent["qty"] += 1
    for row in iris_rows:
        if row["has_coupling_screw"] and row["coupling_screw_spec"]:
            k = f"耦合螺钉 {row['coupling_screw_spec']} ({screw_mat})"
            ent = screw_counts.setdefault(
                k, {"role": "耦合螺钉", "spec": row["coupling_screw_spec"], "material": screw_mat, "qty": 0}
            )
            ent["qty"] += 1
    for row in cross_rows:
        if row.get("screw_spec"):
            k = f"跨耦合螺钉 {row['screw_spec']} ({screw_mat})"
            ent = screw_counts.setdefault(
                k, {"role": "跨耦合螺钉", "spec": row["screw_spec"], "material": screw_mat, "qty": 0}
            )
            ent["qty"] += 1

    from bridge_em.geometry_3d import resolve_coax_use_zx_split

    is_zx_split_bom = resolve_coax_use_zx_split(params)
    # Render Markdown workshop sheet
    md_lines = [
        f"# 同轴腔体滤波器 CNC 加工交付清单 (N={n}, {layout_name.upper()})",
        "",
        "## 1. 总体包络与工艺要求",
        f"- **外形包络 (X × Y × Z)**: `{outer_x:.2f} × {outer_y:.2f} × {outer_z:.2f} mm`",
        f"- **单腔尺寸**: `{params.cavity_width_mm:.2f} mm` ({params.cross_section}"
        + (f", 立铣刀内 R 角 `R{corner_r:.2f} mm`" if params.cross_section == "square" and corner_r > 0 else ", 90°直角")
        + f") × 腔高 `{params.cavity_height_mm:.2f} mm`",
        f"- **工程分面壁厚**: 谐振柱支撑壁 `{walls['t_res']:.2f} mm` · 盖板 `{walls['t_cover']:.2f} mm` · 固定侧壁 `{walls['t_side']:.2f} mm` · 端口绝缘子穿墙壁 `{walls['t_port']:.2f} mm`",
        f"- **谐振杆**: Φ`{params.rod_diameter_mm:.2f} mm` (`{params.post_style}` / `{params.post_cross_section}`)"
        + (
            f" · 顶部台阶/帽头 `{summary['top_hat_diameter_mm']:.2f} × {summary['top_hat_thickness_mm']:.2f} mm`"
            if summary.get("top_hat_diameter_mm") and summary.get("top_hat_thickness_mm")
            else ""
        )
        + (
            f" · 中空盲孔 Φ`{summary['hollow_bore_diameter_mm']:.2f} × 深 {summary['hollow_bore_depth_mm']:.2f} mm`"
            if summary.get("hollow_bore_diameter_mm") and summary.get("hollow_bore_depth_mm")
            else ""
        ),
        f"- **腔体材质/表面**: {summary['plating_notes']['housing']}",
        f"- **谐振杆材质/表面**: {summary['plating_notes']['resonator']}",
        f"- **螺钉材质/表面**: {summary['plating_notes']['screw']}",
        "- **建议加工公差**: "
        + (
            "毫米波精密无螺钉加工建议谐振杆长与窗宽 `±0.005 mm`（或配 M0.8 调谐螺钉放宽至 `±0.02 mm`），内腔粗糙度 `Ra ≤ 0.4 μm`。"
            if float(params.cavity_width_mm) < 5.0
            else "谐振杆长与耦合窗宽 `±0.02 mm`，孔位中心距 `±0.03 mm`，内腔粗糙度 `Ra ≤ 0.8 μm`。"
        ),
        *(
            [
                "- **T字型阶梯 SIR 与 ZX 面切分工艺提示**: `t_shaped_sir` 头部垂直于通道沿 Y 向展宽 (`dy = hat_d`)、沿通道 X 向与杆身等厚 (`dx = rod_d`，X 向零悬挑)，相邻杆间与端壁抽头区无倒扣死角，推荐采用 **双道正交慢走丝 Wire-EDM (≥ 0.40 mm) 成型含谐振杆的整体固定腔体 + 沿 ZX 面切分平板侧盖板 + 顶/底面安装调谐螺钉及锁紧螺母微调**。"
            ]
            if (params.post_style == "t_shaped_sir" and is_zx_split_bom)
            else (
                [
                    "- **XY 顶盖梳状 T-SIR 工艺提示**: 同侧调谐螺钉梳状结构采用 XY 面顶盖板，`t_shaped_sir` 横向 Y 悬挑需配合分体装配式电容帽或改用直杆 `straight_rod` 以实现三轴一体立铣。"
                ]
                if params.post_style == "t_shaped_sir"
                else (
                    [
                        "- **阶梯方形 SIR 加工工艺提示**: 四面悬挑 `stepped_sir` 在杆间 X 向与侧向均存在倒扣台阶，建议切换 `t_shaped_sir`（头部垂直于通道沿 Y 向展宽、X 向等厚无夹缝），或采用独立线切割 SIR 嵌件装配工艺。"
                    ]
                    if (params.post_style == "stepped_sir" and float(params.cavity_width_mm) < 5.0)
                    else []
                )
            )
        ),
        "- **螺纹说明**: 表中 `攻牙底孔径` 为 ISO 粗牙攻丝前钻孔直径（`d - P`）；`防破孔最小净壁厚` 按螺纹大径含安全余量核算；标称旋入 `0.000 mm` 时采用无调谐螺钉精密成型工艺（盖板/底板不开螺钉孔）。",
        "",
        "## 2. 逐腔谐振杆与调谐螺钉攻牙孔坐标表",
        "| 腔号 | 起杆面 | 攻牙面 | 中心 X (mm) | 中心 Y (mm) | 杆长 L (mm) | 顶隙 (mm) | 调谐螺钉规格 | 攻牙底孔径 (mm) | 标称旋入 (mm) |",
        "|---:|:---:|:---:|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for r in cavity_rows:
        post_lbl = (
            ("顶壁倒置" if is_zx_split_bom else "盖板倒置")
            if r["post_orientation"] == "inverted_lid"
            else "底板正向"
        )
        face_lbl = (
            "底板"
            if r["screw_mount_face"] == "bottom_floor"
            else (("顶壁" if is_zx_split_bom else "盖板") if r["screw_mount_face"] == "top_lid" else "无孔")
        )
        t_spec = r["tuning_screw_spec"] or "无螺钉"
        t_drill = f"{r['tap_drill_diameter_mm']:.2f}" if r["tap_drill_diameter_mm"] is not None else "-"
        md_lines.append(
            f"| C{r['cavity']} | {post_lbl} | {face_lbl} | {r['center_x_mm']:.3f} | {r['center_y_mm']:.3f} | "
            f"{r['rod_length_mm']:.4f} | {r['top_gap_mm']:.3f} | {t_spec} | "
            f"{t_drill} | {r['nominal_depth_mm']:.3f} |"
        )

    is_open_channel = str(getattr(params, "channel_mode", "iris_septum")) == "open_channel"
    post_spacing_rows: list[dict[str, Any]] = []
    if is_open_channel and params.post_spacings_mm:
        max_span_x = max(
            float(params.rod_diameter_mm),
            float(params.top_hat_diameter_mm)
            if params.top_hat_diameter_mm is not None
            and params.post_style in ("top_hat_disk", "stepped_sir")
            else float(params.rod_diameter_mm),
        )
        max_span_y = max(
            float(params.rod_diameter_mm),
            float(params.top_hat_diameter_mm)
            if params.top_hat_diameter_mm is not None
            and params.post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir")
            else float(params.rod_diameter_mm),
        )
        sidewall_gap = round(0.5 * (float(params.cavity_width_mm) - max_span_y), 4)
        for idx, sp_mm in enumerate(params.post_spacings_mm):
            head_gap = round(float(sp_mm) - max_span_x, 4)
            same_half_gap: float | None = None
            if idx + 1 < len(params.post_spacings_mm):
                same_half_gap = round(float(sp_mm) + float(params.post_spacings_mm[idx + 1]) - max_span_x, 4)
            elif idx > 0:
                same_half_gap = round(float(params.post_spacings_mm[idx - 1]) + float(sp_mm) - max_span_x, 4)
            post_spacing_rows.append(
                {
                    "pair": f"R{idx + 1}-R{idx + 2}",
                    "pitch_mm": round(float(sp_mm), 4),
                    "head_air_gap_mm": head_gap,
                    "same_half_cnc_gap_mm": same_half_gap,
                    "sidewall_gap_mm": sidewall_gap,
                    "dfm_ok": (head_gap >= 0.40 and sidewall_gap >= 0.40),
                }
            )

    if is_open_channel:
        md_lines += [
            "",
            "## 3. 无隔墙交指槽道节距与立铣刀净空校核表",
            "| 相邻谐振对 | 中心节距 s_ij (mm) | SIR 头部 3D 净距 (mm) | 同半块 CNC 铣削净空 (mm) | 侧壁净距 (mm) | DFM |",
            "|:---:|---:|---:|---:|---:|:---:|",
        ]
        for r in post_spacing_rows:
            sh_s = f"{r['same_half_cnc_gap_mm']:.3f}" if r["same_half_cnc_gap_mm"] is not None else "-"
            ok_s = "OK" if r["dfm_ok"] else "PROHIB (<0.40)"
            md_lines.append(
                f"| {r['pair']} | {r['pitch_mm']:.4f} | {r['head_air_gap_mm']:.3f} | "
                f"{sh_s} | {r['sidewall_gap_mm']:.3f} | {ok_s} |"
            )
    else:
        md_lines += [
            "",
            "## 3. 耦合窗口与耦合螺钉坐标表（含防破孔净壁厚校核）",
            "| 窗口 | 方向 | 中心 X (mm) | 中心 Y (mm) | 窗宽 (mm) | 窗厚 (mm) | 耦合螺钉 | 攻牙底孔 (mm) | 深度 (mm) | 最小净壁厚 (mm) | DFM |",
            "|:---:|:---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|",
        ]
        for r in iris_rows:
            sc_s = r["coupling_screw_spec"] or "无螺钉"
            dr_s = f"{r['tap_drill_diameter_mm']:.2f}" if r["tap_drill_diameter_mm"] is not None else "-"
            dp_s = f"{r['nominal_depth_mm']:.3f}" if r["has_coupling_screw"] else "0"
            lig_s = f"{r['min_ligament_mm']:.3f}" if r["min_ligament_mm"] is not None else "-"
            ok_s = "OK" if r["dfm_ok"] else "WARN (<0.85)"
            md_lines.append(
                f"| {r['window']} | {r['orient']} | {r['center_x_mm']:.3f} | {r['center_y_mm']:.3f} | "
                f"{r['width_mm']:.4f} | {r['thickness_mm']:.3f} | {sc_s} | {dr_s} | {dp_s} | {lig_s} | {ok_s} |"
            )

    md_lines += [
        "",
        "## 4. 端口外壁穿墙绝缘子钻孔与内部抽头坐标",
        "| 端口 | 安装面 | 外壁孔 X (mm) | 外壁孔 Y (mm) | 外壁孔 Z (mm) | 内部抽头高 Z (mm) | 绝缘子规格 | 穿墙孔径 (mm) | 针径 (mm) |",
        "|:---:|:---:|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for r in port_rows:
        md_lines.append(
            f"| {r['port']} | {r['face']} | {r['bore_x_mm']:.3f} | {r['bore_y_mm']:.3f} | "
            f"{r['bore_z_mm']:.4f} | {r['tap_height_z_mm']:.4f} | "
            f"{r['feedthrough_preset']} ({r['feedthrough_dielectric']}) | "
            f"{r['wall_bore_diameter_mm']:.3f} | {r['pin_diameter_mm']:.3f} |"
        )

    if resolved_top_diel.enabled:
        md_lines += [
            "",
            "## 4b. 顶端局部介质加载陶瓷环采购清单（Phase 1）",
            "| 物料名称 | 材质规格 | εr / tanδ | 外径 OD (mm) | 内孔 ID (mm) | 厚度 t (mm) | 最小残余气隙 (mm) | 数量 |",
            "|:---|:---|:---:|---:|---:|---:|---:|---:|",
            (
                f"| 谐振杆顶端加载陶瓷环 | {resolved_top_diel.label} | "
                f"{resolved_top_diel.er:.2f} / {resolved_top_diel.tan_d:.5f} | "
                f"{resolved_top_diel.od_mm:.3f} | {resolved_top_diel.id_mm:.3f} | "
                f"{resolved_top_diel.thickness_mm:.3f} | {resolved_top_diel.min_residual_air_gap_mm:.3f} | {n} |"
            ),
        ]

    if cross_rows:
        md_lines += [
            "",
            "## 5. 交叉耦合特征表",
            "| 耦合对 | 类型 | X (mm) | Y (mm) | 关键尺寸 (mm) | 说明 |",
            "|:---:|:---|---:|---:|---:|:---|",
        ]
        for r in cross_rows:
            md_lines.append(
                f"| {r['pair']} | {r['kind']} | {r['x_mm']:.3f} | {r['y_mm']:.3f} | "
                f"{r['dimension_mm']:.4f} | {r['note']} |"
            )

    if screw_counts:
        md_lines += [
            "",
            "## 6. 标准件螺钉采购 BOM",
            "| 用途 | 公制螺纹规格 | 材质 | 数量 |",
            "|:---|:---:|:---|---:|",
        ]
        for ent in screw_counts.values():
            md_lines.append(f"| {ent['role']} | {ent['spec']} | {ent['material']} | {ent['qty']} |")

    dfm_report = evaluate_coax_dfm_rules(params)
    md_lines += render_dfm_markdown_section(dfm_report)

    from bridge_em.coax_fasteners import build_coax_fastener_plan, format_fasteners_bom_markdown
    from bridge_em.geometry_3d import resolve_feedthrough_dims

    ft_dims_bom = resolve_feedthrough_dims(params)
    r_hole_bom = max(float(ft_dims_bom["r_diel"]), float(ft_dims_bom["r_sleeve"]))
    bom_tuning_xy: list[tuple[float, float, float]] = [
        (float(r["center_x_mm"]), float(r["center_y_mm"]), 0.5 * float(r["tuning_screw_diameter_mm"]))
        for r in cavity_rows
        if r.get("has_tuning_screw") and r.get("tuning_screw_diameter_mm")
    ] + [
        (float(r["center_x_mm"]), float(r["center_y_mm"]), 0.5 * float(r["coupling_screw_diameter_mm"]))
        for r in iris_rows
        if r.get("has_coupling_screw") and r.get("coupling_screw_diameter_mm")
    ] + [
        (float(cs.get("cx", 0.0)), float(cs.get("cy", 0.0)), float(cs.get("r", 0.0)))
        for cs in cross_screws
        if float(cs.get("r", 0.0)) > 0.0
    ]
    bom_port_centers_xyz: list[tuple[float, float, float]] = [
        (float(p["outer"][0]), float(p["outer"][1]), float(p["outer"][2]))
        for p in ports
        if p.get("outer") is not None
    ]
    mech_fasteners = build_coax_fastener_plan(
        outer_bounds_xy=(
            (-float(spec.get("outer_x_neg", spec["outer_x"])), -float(spec.get("outer_y_neg", spec["outer_y"]))),
            (+float(spec.get("outer_x_pos", spec["outer_x"])), +float(spec.get("outer_y_pos", spec["outer_y"]))),
        ),
        cavity_height_mm=float(params.cavity_height_mm),
        walls=walls,
        split_plane=str(dfm_report["craft_plan"]["split_plane"]),
        split_side=str(dfm_report["craft_plan"].get("split_side", "+z")),
        feedthrough_preset=str(ft_dims_bom["preset"]),
        port_face=str(params.port_face),
        port_centers_xyz=bom_port_centers_xyz,
        port_bore_radius_mm=r_hole_bom,
        tuning_screw_xy=bom_tuning_xy,
        cavity_centers_xy=[(float(r["center_x_mm"]), float(r["center_y_mm"])) for r in cavity_rows],
    )
    fastener_bom: list[dict[str, Any]] = []
    if mech_fasteners["lid_bolt_count"] > 0:
        b0 = mech_fasteners["lid_bolts"][0]
        fastener_bom.append(
            {
                "role": "盖板紧固螺钉",
                "spec": str(b0["spec"]),
                "material": "304 不锈钢 (内六角沉头)",
                "qty": int(mech_fasteners["lid_bolt_count"]),
            }
        )
    if mech_fasteners["flange_hole_count"] > 0:
        f0 = mech_fasteners["flange_holes"][0]
        fastener_bom.append(
            {
                "role": "连接器法兰螺钉",
                "spec": str(f0["spec"]),
                "material": "304 不锈钢",
                "qty": int(mech_fasteners["flange_hole_count"]),
            }
        )
    md_lines += format_fasteners_bom_markdown(mech_fasteners)

    # Render CSV hole & feature table for direct CNC CAM / Excel import
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["Feature", "ID", "Mount_Face", "X_mm", "Y_mm", "Z_or_Len_mm", "Width_or_Dia_mm", "Thread_Spec", "Tap_Drill_mm", "Ligament_mm", "Note"]
    )
    top_face_csv = "top_wall" if is_zx_split_bom else "top_lid"
    for r in cavity_rows:
        csv_mount_face = (
            top_face_csv if r["screw_mount_face"] == "top_lid" else r["screw_mount_face"]
        )
        extra_post_note = ""
        if summary.get("top_hat_diameter_mm") and summary.get("top_hat_thickness_mm"):
            extra_post_note = f"; head={summary['top_hat_diameter_mm']}x{summary['top_hat_thickness_mm']}mm"
        elif summary.get("hollow_bore_diameter_mm") and summary.get("hollow_bore_depth_mm"):
            extra_post_note = f"; bore=D{summary['hollow_bore_diameter_mm']}x{summary['hollow_bore_depth_mm']}mm"
        writer.writerow([
            "Cavity_Resonator",
            f"C{r['cavity']}",
            csv_mount_face,
            r["center_x_mm"],
            r["center_y_mm"],
            r["rod_length_mm"],
            params.rod_diameter_mm,
            r["tuning_screw_spec"] or "",
            r["tap_drill_diameter_mm"] if r["tap_drill_diameter_mm"] is not None else "",
            "",
            f"depth={r['nominal_depth_mm']}mm; corner_R={r['corner_r_mm']}{extra_post_note}",
        ])
    for r in iris_rows:
        writer.writerow([
            "Coupling_Iris",
            r["window"],
            top_face_csv if r["has_coupling_screw"] else "none",
            r["center_x_mm"],
            r["center_y_mm"],
            r["height_mm"],
            r["width_mm"],
            r["coupling_screw_spec"] or "",
            r["tap_drill_diameter_mm"] if r["tap_drill_diameter_mm"] is not None else "",
            r["min_ligament_mm"] if r["min_ligament_mm"] is not None else "",
            f"t={r['thickness_mm']}mm; depth={r['nominal_depth_mm']}mm; dfm={'OK' if r['dfm_ok'] else 'WARN'}",
        ])
    for r in port_rows:
        writer.writerow([
            "Port_Feedthrough_Bore",
            r["port"],
            r["face"],
            r["bore_x_mm"],
            r["bore_y_mm"],
            r["bore_z_mm"],
            r["wall_bore_diameter_mm"],
            r["feedthrough_preset"],
            r["wall_bore_diameter_mm"],
            "",
            f"internal_tap_z={r['tap_height_z_mm']}mm; pin={r['pin_diameter_mm']}mm",
        ])
    for r in cross_rows:
        writer.writerow([
            "Cross_Coupling",
            r["pair"],
            top_face_csv if r.get("screw_spec") else "interior",
            r["x_mm"],
            r["y_mm"],
            r["dimension_mm"],
            "",
            r.get("screw_spec") or "",
            r.get("tap_drill_diameter_mm") if r.get("tap_drill_diameter_mm") is not None else "",
            "",
            r["note"],
        ])
    for lb in mech_fasteners["lid_bolts"]:
        writer.writerow([
            "Lid_Fastener_Hole",
            lb["id"],
            lb["face"],
            lb["x_mm"],
            lb["y_mm"],
            lb["z_mm"],
            lb["diameter_mm"],
            lb["spec"],
            lb["tap_drill_mm"],
            "",
            f"axis={lb['axis']}; depth={lb['thread_depth_mm']}mm; cb={lb['counterbore_mm']}mm",
        ])
    for fh in mech_fasteners["flange_holes"]:
        writer.writerow([
            "Connector_Flange_Hole",
            fh["id"],
            fh["wall_side"],
            fh["x_mm"],
            fh["y_mm"],
            fh["z_mm"],
            fh["diameter_mm"],
            fh["spec"],
            fh["tap_drill_mm"],
            "",
            f"port={fh['port']}; style={fh['style']}; depth={fh['thread_depth_mm']}mm",
        ])

    if resolved_top_diel.enabled:
        for i in range(n):
            cx_d, cy_d = (float(centers[i][0]), float(centers[i][1])) if i < len(centers) else (0.0, 0.0)
            z0_d, z1_d, res_air_d = resolved_top_diel.per_cavity_z[i]
            writer.writerow([
                "Top_Load_Ceramic_Ring",
                f"C{i + 1}",
                "on_post_top",
                round(cx_d, 3),
                round(cy_d, 3),
                round(z0_d, 3),
                round(resolved_top_diel.od_mm, 3),
                resolved_top_diel.label,
                round(resolved_top_diel.id_mm, 3),
                round(resolved_top_diel.thickness_mm, 3),
                (
                    f"er={resolved_top_diel.er:.2f}; tan_d={resolved_top_diel.tan_d:.5f}; "
                    f"z_top={z1_d:.3f}mm; residual_air_gap={res_air_d:.3f}mm"
                ),
            ])

    return {
        "summary": summary,
        "top_dielectric_bom": (
            [
                {
                    "part_name": "谐振杆顶端加载陶瓷环",
                    "preset": resolved_top_diel.preset,
                    "material": resolved_top_diel.label,
                    "er": round(resolved_top_diel.er, 4),
                    "tan_d": round(resolved_top_diel.tan_d, 6),
                    "od_mm": round(resolved_top_diel.od_mm, 3),
                    "id_mm": round(resolved_top_diel.id_mm, 3),
                    "thickness_mm": round(resolved_top_diel.thickness_mm, 3),
                    "quantity": n,
                }
            ]
            if resolved_top_diel.enabled
            else []
        ),
        "cavities": cavity_rows,
        "irises": iris_rows,
        "ports": port_rows,
        "cross_couplings": cross_rows,
        "screw_bom": list(screw_counts.values()),
        "fastener_bom": fastener_bom,
        "min_ligament_mm": min_ligament_found,
        "dfm_all_ok": bool(
            all(r["dfm_ok"] for r in iris_rows)
            and all(r["dfm_ok"] for r in post_spacing_rows)
            and int(dfm_report["prohibited_count"]) == 0
            and int(dfm_report["restricted_count"]) == 0
        ),
        "dfm_report": dfm_report,
        "mechanical_fasteners": mech_fasteners,
        "markdown": "\n".join(md_lines) + "\n",
        "csv": buf.getvalue(),
    }
