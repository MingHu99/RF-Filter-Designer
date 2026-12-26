"""PCB & Thin-Film Fabrication BOM / Process Sheet Generator for Microstrip & SIW Filters."""

from __future__ import annotations

from typing import Any

from bridge_em.geometry_3d import Filter3DModel
from bridge_em.pcb_fabrication_data import (
    build_pcb_drill_tools,
    extract_pcb_fabrication_data,
)


def build_pcb_fabrication_bom(
    model: Filter3DModel,
    dfm: dict[str, Any] | None = None,
    extra_drills: list[tuple[float, float, float]] | tuple[tuple[float, float, float], ...] | None = None,
    dfm_error: str | None = None,
) -> dict[str, Any]:
    """Generate structured Chinese PCB fabrication process sheet & drill table for planar/SIW filters."""
    fab = extract_pcb_fabrication_data(model)
    (bx0, by0), (bx1, by1) = fab.board_bounds_xy_mm
    span_x, span_y = float(bx1 - bx0), float(by1 - by0)

    meta = model.metadata
    sub_name = str(meta.get("substrate_preset", "custom"))
    er = float(meta.get("substrate_er", 3.55))
    tand = float(meta.get("substrate_tan_d", 0.0027))
    sub_h = float(meta.get("substrate_height_mm", 0.508))
    cu_t = float(meta.get("copper_thickness_mm", 0.0175))
    rq = float(meta.get("roughness_rq_um", 0.60))
    z0 = float(meta.get("z0_ohm", 50.0))

    vias = list(fab.pth_vias_xy_d_mm)
    probe_bores = list(fab.probe_bores_xy_rpin_rap_mm)
    if extra_drills is None:
        cpwg_drills = list(fab.cpwg_vias_xy_d_mm)
        drill_tools = list(fab.drill_tools)
    else:
        cpwg_drills = [(float(x), float(y), float(d)) for x, y, d in extra_drills]
        drill_tools = list(
            build_pcb_drill_tools(
                filter_kind=model.filter_kind,
                pth_vias_xy_d_mm=fab.pth_vias_xy_d_mm,
                cpwg_vias_xy_d_mm=cpwg_drills,
                probe_bores_xy_rpin_rap_mm=fab.probe_bores_xy_rpin_rap_mm,
            )
        )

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
    if cpwg_drills:
        lines.append(f"- **端口 CPWG 缝合过孔**: 共 `{len(cpwg_drills)}` 孔 (PTH 全金属化通孔)")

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
    if drill_tools:
        for t in drill_tools:
            kind_lbl = f"{t['plating']} {t['usage']}"
            lines.append(f"| {t['tool']} | {float(t['diameter_mm']):.3f} | {int(t['count'])} | {kind_lbl} |")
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

    for t in drill_tools:
        kind_lbl = f"{t['plating']} {t['usage']}"
        csv_lines.append(
            f'drill,{t["tool"]},"{kind_lbl}","{float(t["diameter_mm"]):.3f}","qty={int(t["count"])}","tol={t["tol"]}mm"'
        )

    clean_dfm_error: str | None = (
        str(dfm_error).strip() if dfm_error is not None and str(dfm_error).strip() else None
    )
    if clean_dfm_error is None and isinstance(dfm, dict):
        dict_err = str(dfm.get("error") or dfm.get("message") or "").strip()
        if str(dfm.get("status", "")).strip().lower() in ("error", "failed") and dict_err:
            clean_dfm_error = dict_err

    raw_dfm_status = (
        str(dfm.get("status", "")).strip().lower() if isinstance(dfm, dict) else ""
    )

    if clean_dfm_error or raw_dfm_status in ("error", "prohibited", "failed"):
        dfm_all_ok = False
        if not clean_dfm_error and raw_dfm_status == "prohibited":
            dfm_status = "prohibited"
            proc_lbl = dfm.get("process_label", "") if isinstance(dfm, dict) else ""
            proh_cnt = dfm.get("prohibited_count", 0) if isinstance(dfm, dict) else 0
            warn_cnt = dfm.get("warning_count", 0) if isinstance(dfm, dict) else 0
            pass_cnt = dfm.get("pass_count", 0) if isinstance(dfm, dict) else 0
            lines.extend(
                [
                    "",
                    f"## 3. PCB DFM 工艺审查 ({proc_lbl})",
                    (
                        f"- **总评**: `PROHIBITED` "
                        f"(禁用 `{proh_cnt}` / 警告 `{warn_cnt}` / 通过 `{pass_cnt}`)"
                    ),
                    "- **投板阻断告警**: 检测到超出当前 PCB 制程极限的禁用特征 (`PROHIBITED`)，禁止直接投板，请升级工艺等级或放宽线宽/间距/孔径规格。",
                ]
            )
        else:
            dfm_status = "error"
            proc_lbl = (
                dfm.get("process_label")
                if isinstance(dfm, dict) and dfm.get("process_label")
                else "DFM 评估异常 / ERROR"
            )
            err_detail = clean_dfm_error or (
                f"DFM status reported '{raw_dfm_status or 'error'}'"
            )
            lines.extend(
                [
                    "",
                    f"## 3. PCB DFM 工艺审查 ({proc_lbl})",
                    "- **总评**: `ERROR` (DFM 工艺审查执行失败，禁止在未完成工艺校验的情况下直接投板)",
                    f"- **异常与错误详情**: `{err_detail}`",
                ]
            )
    elif isinstance(dfm, dict) and dfm:
        dfm_status = raw_dfm_status or "pass"
        dfm_all_ok = True
        lines.extend(
            [
                "",
                f"## 3. PCB DFM 工艺审查 ({dfm.get('process_label', '')})",
                (
                    f"- **总评**: `{dfm_status.upper()}` "
                    f"(禁用 `{dfm.get('prohibited_count', 0)}` / 警告 `{dfm.get('warning_count', 0)}` / 通过 `{dfm.get('pass_count', 0)}`)"
                ),
            ]
        )
    else:
        dfm_status = "not_evaluated"
        dfm_all_ok = True

    drill_summary = [
        {
            "tool": str(t["tool"]),
            "diameter_mm": float(t["diameter_mm"]),
            "count": int(t["count"]),
            "plating": str(t["plating"]),
            "usage": str(t["usage"]),
            "type": f"{t['plating']} {t['usage']}",
        }
        for t in drill_tools
    ]
    return {
        "markdown": "\n".join(lines) + "\n",
        "csv": "\n".join(csv_lines) + "\n",
        "board_x_mm": round(span_x, 3),
        "board_y_mm": round(span_y, 3),
        "via_count": len(vias) + len(cpwg_drills),
        "cpwg_via_count": len(cpwg_drills),
        "probe_count": len(probe_bores),
        "dfm": dfm,
        "dfm_status": dfm_status,
        "dfm_error": clean_dfm_error,
        "dfm_all_ok": dfm_all_ok,
        "drill_tools": [dict(t) for t in drill_tools],
        "drill_summary": drill_summary,
    }
