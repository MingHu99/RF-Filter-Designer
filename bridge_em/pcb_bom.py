"""PCB & Thin-Film Fabrication BOM / Process Sheet Generator for Microstrip & SIW Filters."""

from __future__ import annotations

from typing import Any

from bridge_em.geometry_3d import Filter3DModel


def build_pcb_fabrication_bom(
    model: Filter3DModel,
    dfm: dict[str, Any] | None = None,
    extra_drills: list[tuple[float, float, float]] | tuple[tuple[float, float, float], ...] | None = None,
) -> dict[str, Any]:
    """Generate structured Chinese PCB fabrication process sheet & drill table for planar/SIW filters."""
    meta = model.metadata
    board = meta.get("board_bounds_xy_mm")
    if board is not None:
        (bx0, by0), (bx1, by1) = board
        span_x, span_y = float(bx1 - bx0), float(by1 - by0)
    else:
        bmin, bmax = model.bounding_box_mm
        span_x, span_y = float(bmax[0] - bmin[0]), float(bmax[1] - bmin[1])

    sub_name = str(meta.get("substrate_preset", "custom"))
    er = float(meta.get("substrate_er", 3.55))
    tand = float(meta.get("substrate_tan_d", 0.0027))
    sub_h = float(meta.get("substrate_height_mm", 0.508))
    cu_t = float(meta.get("copper_thickness_mm", 0.0175))
    rq = float(meta.get("roughness_rq_um", 0.60))
    z0 = float(meta.get("z0_ohm", 50.0))
    vias = list(meta.get("via_hits_xy_d_mm") or ())
    cpwg_drills = list(extra_drills or ())
    probe_specs = list(meta.get("probe_specs") or ())

    lines: list[str] = [
        f"# 平面高频滤波器 PCB 制板工艺单 ({model.filter_kind.upper()}, N={model.order})",
        "",
        "## 1. 基板叠层与外形规格",
        f"- **板材型号**: `{sub_name}` (`εr = {er:.2f}`, `tanδ = {tand:.4f}`)",
        f"- **介质厚度**: `{sub_h:.3f} mm` · **铜厚**: `{cu_t * 1000.0:.1f} μm` (表面粗糙度 `Rq ≈ {rq:.2f} μm`)",
        f"- **系统阻抗**: `{z0:g} Ω` · **外形尺寸 (X × Y)**: `{span_x:.2f} × {span_y:.2f} mm`",
    ]
    if model.filter_kind == "siw_cavity":
        lines.append(
            f"- **SIW 腔型与馈电**: `{meta.get('cavity_shape')}` ({meta.get('layout')}) · 馈电过渡 `{meta.get('feed_type')}`"
        )
        lines.append(
            f"- **过孔栅栏**: 共 `{len(vias)}` 孔 (`Ø{float(meta.get('via_diameter_mm', 0.3)):.2f} mm`, 节距 `p = {float(meta.get('via_pitch_mm', 0.55)):.2f} mm`, 全金属化通孔 PTH)"
        )
    else:
        lines.append(f"- **微带拓扑**: `{meta.get('style')}` · 金属屏蔽盒: `{'启用' if meta.get('shield_enabled') else '开放式'}`")
        if vias:
            lines.append(f"- **接地通孔**: 共 `{len(vias)}` 孔 (PTH 全金属化通孔)")

    lines.extend(
        [
            "- **表面处理**: 化镍浸金 (ENIG, Au ≥ 0.05 μm) 或沉银 (Immersion Silver，推荐毫米波低损)",
            "- **阻焊要求**: 射频微带线/SIW 腔体区与馈电焊盘**开窗不盖绿油**（避免阻焊层引入额外介质损耗与频偏）",
            "",
            "## 2. 钻孔刀具汇总表 (Excellon 2)",
            "| 刀具号 | 成品孔径 (mm) | 孔数 | 类型 |",
            "|:---:|---:|---:|:---:|",
        ]
    )
    by_d: dict[float, tuple[int, str]] = {}
    for _x, _y, d in vias:
        dk = round(float(d), 4)
        cnt, kind_lbl = by_d.get(dk, (0, "PTH 金属化过孔"))
        by_d[dk] = (cnt + 1, kind_lbl)
    for _x, _y, d in cpwg_drills:
        dk = round(float(d), 4)
        cnt, kind_lbl = by_d.get(dk, (0, "PTH 端口 CPWG 缝合地孔"))
        merged_lbl = "PTH 金属化过孔 + CPWG 缝合孔" if (cnt > 0 and "缝合" not in kind_lbl) else kind_lbl
        by_d[dk] = (cnt + 1, merged_lbl)
    for pr in probe_specs:
        dk = round(2.0 * float(pr["r_pin"]), 4)
        cnt, kind_lbl = by_d.get(dk, (0, "PTH 同轴探针馈电孔"))
        merged_lbl = "PTH 过孔 + 同轴探针孔" if (cnt > 0 and "过孔" in kind_lbl) else "PTH 同轴探针馈电孔"
        by_d[dk] = (cnt + 1, merged_lbl)
    if by_d:
        for idx_t, (dv, (cnt, kind_lbl)) in enumerate(sorted(by_d.items()), start=1):
            lines.append(f"| T{idx_t:02d} | {dv:.3f} | {cnt} | {kind_lbl} |")
    else:
        lines.append("| — | — | 0 | 无钻孔（纯单面微带蚀刻） |")

    stages = list(meta.get("stages") or ())
    strip_lengths = list(meta.get("strip_lengths_mm") or ())
    gaps = list(meta.get("gaps_mm") or ())

    csv_lines: list[str] = ["section,index,role,width_or_ri_mm,length_or_ro_mm,aux_spec"]
    if stages:
        lines.extend(
            [
                "",
                "## 2b. 关键物理尺寸与等效 LC 明细表",
                "| 编号 | 单元类型 | 宽/内径 (mm) | 长/外径 (mm) | 等效电气与工艺参数 |",
                "|:---:|:---|---:|---:|:---|",
            ]
        )
        for row_idx, st in enumerate(stages, start=1):
            if not isinstance(st, dict):
                continue
            idx = st.get("index", st.get("stage", row_idx))
            role = str(st.get("role", "section"))
            if role == "stub_lc_resonator":
                w_str = f"WL={float(st.get('w_ind_mm', 0)):.3f} / WC={float(st.get('w_cap_mm', 0)):.3f}"
                l_str = f"LL={float(st.get('l_ind_mm', 0)):.3f} + LC={float(st.get('l_cap_mm', 0)):.3f}"
                aux = (
                    f"L={float(st.get('l_eq_nh', 0)):.3f} nH, C={float(st.get('c_eq_pf', 0)):.3f} pF, "
                    f"过孔 Ø{float(st.get('via_d_mm', 0)):.2f} mm"
                )
                role_cn = "支节 LC 谐振器"
            elif role == "radial_capacitor":
                w_str = f"ri={float(st.get('r_inner_mm', 0)):.3f} (W_neck={float(st.get('width_mm', 0)):.3f})"
                l_str = f"ro={float(st.get('r_outer_mm', 0)):.3f}"
                aux = (
                    f"{'蝴蝶双扇' if st.get('butterfly', True) else '单扇'} α={float(st.get('angle_deg', 60)):.1f}°, "
                    f"C={float(st.get('c_eq_pf', 0)):.3f} pF, f_tz≈{float(st.get('f_tz_mhz', 0)):.0f} MHz"
                )
                role_cn = "扇形支节电容"
            elif role == "t_stub_capacitor":
                w_str = f"Wn={float(st.get('w_neck_mm', 0)):.3f} / Wp={float(st.get('w_patch_mm', 0)):.3f}"
                l_str = f"Ln={float(st.get('l_neck_mm', 0)):.3f} / Lp={float(st.get('l_patch_mm', 0)):.3f}"
                aux = (
                    f"Z_p={float(st.get('z_ohm', 0)):.1f} Ω, "
                    f"C={float(st.get('c_eq_pf', 0)):.3f} pF, f_tz≈{float(st.get('f_tz_mhz', 0)):.0f} MHz"
                )
                role_cn = "T 形支节电容"
            elif role == "loop_inductor":
                w_str = f"{float(st.get('width_mm', 0)):.3f}"
                l_str = f"D_out={float(st.get('d_out_mm', 0)):.3f} (D_in={float(st.get('d_in_mm', 0)):.3f})"
                aux = (
                    f"{'八角环' if st.get('shape') == 'octagonal' else '方形环'}, "
                    f"L={float(st.get('l_eq_nh', 0)):.3f} nH, f_SRF≈{float(st.get('f_srf_mhz', 0)):.0f} MHz"
                )
                role_cn = "平面环形电感"
            else:
                w_str = f"{float(st.get('width_mm', 0)):.3f}"
                l_str = f"{float(st.get('length_mm', 0)):.3f}"
                aux_parts: list[str] = []
                if st.get("z_ohm") is not None:
                    aux_parts.append(f"Z={float(st['z_ohm']):.1f} Ω")
                if st.get("l_eq_nh") is not None:
                    aux_parts.append(f"L={float(st['l_eq_nh']):.3f} nH")
                if st.get("c_eq_pf") is not None:
                    aux_parts.append(f"C={float(st['c_eq_pf']):.3f} pF")
                if st.get("gap_mm") is not None:
                    aux_parts.append(f"gap={float(st['gap_mm']):.3f} mm")
                aux = ", ".join(aux_parts) or "—"
                role_cn = "高阻感性线" if role == "inductor" else ("低阻容性贴片" if role == "capacitor" else "耦合节段")
            lines.append(f"| #{idx} | {role_cn} | {w_str} | {l_str} | {aux} |")
            csv_lines.append(f'element,{idx},"{role_cn}","{w_str}","{l_str}","{aux}"')
    elif strip_lengths:
        lines.extend(
            [
                "",
                "## 2b. 谐振器长度与耦合间隙表",
                "| 编号 | 长度 L (mm) | 下一级耦合缝 g (mm) |",
                "|:---:|---:|---:|",
            ]
        )
        for i_r, lv in enumerate(strip_lengths, start=1):
            gv = f"{float(gaps[i_r - 1]):.4f}" if i_r - 1 < len(gaps) else "—"
            lines.append(f"| R{i_r} | {float(lv):.4f} | {gv} |")
            csv_lines.append(f'resonator,{i_r},"microstrip_resonator","", "{float(lv):.4f}","gap={gv}"')

    for idx_t, (dv, (cnt, kind_lbl)) in enumerate(sorted(by_d.items()), start=1):
        csv_lines.append(f'drill,T{idx_t:02d},"{kind_lbl}","{dv:.3f}","qty={cnt}","tol=±0.03mm"')

    if dfm:
        lines.extend(
            [
                "",
                f"## 3. PCB DFM 工艺审查 ({dfm.get('process_label', '')})",
                (
                    f"- **总评**: `{str(dfm.get('status', 'pass')).upper()}` "
                    f"(禁用 `{dfm.get('prohibited_count', 0)}` / 警告 `{dfm.get('warning_count', 0)}` / 通过 `{dfm.get('pass_count', 0)}`)"
                ),
            ]
        )

    dfm_all_ok = True if not dfm else (str(dfm.get("status", "pass")) != "prohibited")
    return {
        "markdown": "\n".join(lines) + "\n",
        "csv": "\n".join(csv_lines) + "\n",
        "board_x_mm": round(span_x, 3),
        "board_y_mm": round(span_y, 3),
        "via_count": len(vias) + len(cpwg_drills),
        "cpwg_via_count": len(cpwg_drills),
        "probe_count": len(probe_specs),
        "dfm": dfm,
        "dfm_all_ok": dfm_all_ok,
        "drill_summary": [
            {"diameter_mm": d, "count": cnt, "type": kind_lbl}
            for d, (cnt, kind_lbl) in sorted(by_d.items())
        ],
    }
