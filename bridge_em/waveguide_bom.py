"""Machining tables shared by individual downloads and engineering release archives."""

from typing import Any

from bridge_em.geometry_3d import Filter3DModel


def _eval_wg_dfm_safe(**kwargs: Any) -> dict[str, Any] | None:
    try:
        from app.core.dfm_pcb import evaluate_waveguide_dfm_rules

        return evaluate_waveguide_dfm_rules(**kwargs)
    except Exception:  # noqa: BLE001
        return None


def _render_wg_dfm_md(dfm: dict[str, Any] | None) -> list[str]:
    if not dfm:
        return []
    out = [
        "",
        f"## DFM 工艺审查 ({dfm.get('process_label', '波导 CNC')})",
        f"- **总评**: `{str(dfm.get('status', 'pass')).upper()}` "
        f"(禁用 `{dfm.get('prohibited_count', 0)}` / 警告 `{dfm.get('warning_count', 0)}` / 通过 `{dfm.get('pass_count', 0)}`)",
    ]
    for r in dfm.get("rules") or ():
        if r.get("severity") != "pass":
            out.append(f"- **[{r.get('rule_id')}] {r.get('title')}**: {r.get('recommendation')}")
    return out


def build_waveguide_bom(mdl: Filter3DModel, payload: dict[str, Any]) -> dict[str, Any]:
    if mdl.filter_kind == "waveguide_circular":
        return _circular_bom(mdl)
    if mdl.filter_kind != "waveguide_iris":
        raise ValueError("Expected a waveguide model")
    meta = dict(mdl.metadata or {})
    band_name = str(meta.get("band_name") or payload.get("band_name") or "WR-90")
    flange_style = str(meta.get("flange_style") or payload.get("flange_style") or "UG-39/U")
    a_mm = float(meta.get("a_mm") or payload.get("a_mm") or 22.86)
    b_mm = float(meta.get("b_mm") or payload.get("b_mm") or 10.16)
    t_iris = float(meta.get("iris_thickness_mm") or payload.get("iris_thickness_mm") or 2.0)
    t_wall = float(meta.get("wall_thickness_mm") or payload.get("wall_thickness_mm") or 1.6)
    p_stub = float(meta.get("port_stub_length_mm") or payload.get("port_stub_length_mm") or 6.0)
    layout = str(meta.get("layout") or payload.get("layout") or "inline")
    cav_lens = [float(v) for v in (meta.get("cavity_lengths_mm") or payload.get("cavity_lengths_mm") or [])]
    iris_ws = [float(v) for v in (meta.get("iris_widths_mm") or payload.get("iris_widths_mm") or [])]
    cross_iris_raw = meta.get("cross_iris") if meta.get("cross_iris") is not None else payload.get("cross_iris")
    cross_rows: list[tuple[str, str, float]] = []
    if isinstance(cross_iris_raw, dict):
        for pair_k, val_v in cross_iris_raw.items():
            if isinstance(val_v, dict):
                w_val = float(val_v.get("width_mm") or val_v.get("penetration_mm") or val_v.get("value") or 0.0)
                k_lbl = str(val_v.get("kind") or "cross_aperture")
            else:
                w_val = float(val_v or 0.0)
                k_lbl = "capacitive_probe" if w_val < 0 else "inductive_iris"
            cross_rows.append((str(pair_k), k_lbl, abs(w_val)))
    elif isinstance(cross_iris_raw, (list, tuple)):
        for idx_c, item_c in enumerate(cross_iris_raw, start=1):
            if isinstance(item_c, dict):
                pair_lbl = str(item_c.get("pair") or f"CC{idx_c}")
                k_lbl = str(item_c.get("kind") or ("capacitive_probe" if item_c.get("negative") else "inductive_iris"))
                w_val = float(item_c.get("width_mm") or item_c.get("penetration_mm") or item_c.get("value") or 0.0)
                cross_rows.append((pair_lbl, k_lbl, abs(w_val)))
            elif isinstance(item_c, (list, tuple)) and len(item_c) >= 3:
                ci_c, cj_c, w_raw = int(item_c[0]), int(item_c[1]), float(item_c[2])
                pair_lbl = f"C{ci_c + 1}-C{cj_c + 1}"
                k_lbl = "capacitive_probe" if w_raw < 0 else "inductive_iris"
                cross_rows.append((pair_lbl, k_lbl, abs(w_raw)))
    mat_name = str(meta.get("housing_material") or payload.get("housing_material") or "silver")
    dfm = _eval_wg_dfm_safe(
        filter_kind="waveguide_iris",
        wall_thickness_mm=t_wall,
        iris_thickness_mm=t_iris,
        a_mm=a_mm,
        b_mm=b_mm,
        iris_widths_mm=iris_ws,
    )
    dfm_ok = bool(mdl.is_watertight) and (dfm is None or str(dfm.get("status", "pass")) != "prohibited")
    layout_label = "U 型弯折 (u_folded)" if layout == "u_folded" else "直列 (inline)"
    cross_md: list[str] = []
    if cross_rows:
        cross_md = [
            "",
            "## 3. 弯折交叉耦合特征表",
            "| 耦合对 | 类型 | 关键尺寸 (mm) |",
            "|:---|:---|---:|",
        ] + [f"| {pair_lbl} | {k_lbl} | {w_val:.4f} |" for pair_lbl, k_lbl, w_val in cross_rows]
    md_lines = (
        [
            f"# 矩形波导 H-面电感膜片 CNC 加工 BOM 清单 ({band_name})",
            "",
            f"- **工艺族**: `waveguide_iris` ({layout_label}) · **阶数**: N={int(payload.get('order') or len(cav_lens) or mdl.order)}",
            f"- **波导内腔尺寸 (a × b)**: `{a_mm:.3f} × {b_mm:.3f} mm` · **法兰标准**: `{flange_style}`",
            f"- **膜片厚度**: `{t_iris:.3f} mm` · **外壳壁厚**: `{t_wall:.3f} mm` · **端口过渡段**: `{p_stub:.3f} mm`",
            f"- **主体材质**: `{mat_name}` · **3D 实体数**: {len(mdl.parts)}",
            "",
            "## 1. 谐振腔长度表",
            "| 腔号 | 腔长 L_i (mm) |",
            "|---:|---:|",
        ]
        + [f"| Cavity {i + 1} | {lv:.4f} |" for i, lv in enumerate(cav_lens)]
        + [
            "",
            "## 2. 膜片窗宽表",
            "| 膜片号 | 窗宽 W_k (mm) | 厚度 t (mm) |",
            "|---:|---:|---:|",
        ]
        + [f"| Iris {i + 1} | {wv:.4f} | {t_iris:.3f} |" for i, wv in enumerate(iris_ws)]
        + cross_md
        + _render_wg_dfm_md(dfm)
    )
    csv_lines = ["type,index,value_mm,thickness_mm,notes"]
    for i, lv in enumerate(cav_lens):
        csv_lines.append(f"cavity_length,{i + 1},{lv:.4f},,{band_name}")
    for i, wv in enumerate(iris_ws):
        csv_lines.append(f"iris_width,{i + 1},{wv:.4f},{t_iris:.3f},{flange_style}")
    for pair_lbl, k_lbl, w_val in cross_rows:
        csv_lines.append(f"cross_coupling,{pair_lbl},{w_val:.4f},{t_iris:.3f},{k_lbl}")
    return {
        "filter_kind": "waveguide_iris",
        "layout": layout,
        "band_name": band_name,
        "flange_style": flange_style,
        "a_mm": round(a_mm, 4),
        "b_mm": round(b_mm, 4),
        "iris_thickness_mm": round(t_iris, 4),
        "wall_thickness_mm": round(t_wall, 4),
        "port_stub_length_mm": round(p_stub, 4),
        "housing_material": mat_name,
        "cavity_lengths_mm": [round(v, 4) for v in cav_lens],
        "iris_widths_mm": [round(v, 4) for v in iris_ws],
        "cross_couplings": [{"pair": p, "kind": k, "dimension_mm": round(w, 4)} for p, k, w in cross_rows],
        "part_count": len(mdl.parts),
        "dfm": dfm,
        "dfm_all_ok": dfm_ok,
        "markdown": "\n".join(md_lines) + "\n",
        "csv": "\n".join(csv_lines) + "\n",
    }


def _circular_bom(model: Filter3DModel) -> dict[str, Any]:
    meta = model.metadata
    thickness = float(meta["iris_thickness_mm"])
    wall_t = float(meta["wall_thickness_mm"])
    diam_mm = float(meta["diameter_mm"])
    iris_ds = [float(v) for v in meta["iris_diameters_mm"]]
    dfm = _eval_wg_dfm_safe(
        filter_kind="waveguide_circular",
        wall_thickness_mm=wall_t,
        iris_thickness_mm=thickness,
        diameter_mm=diam_mm,
        iris_diameters_mm=iris_ds,
    )
    dfm_ok = bool(model.is_watertight) and (dfm is None or str(dfm.get("status", "pass")) != "prohibited")
    mode = "正交双模" if meta["dual_mode"] else "单模"
    tuners = sum(part.category == "tuning_screw" for part in model.parts)
    lines = [
        f"# 圆波导 TE111 加工清单 · {mode} · N={model.order}",
        "",
        f"- 壳体材料 {meta['housing_material']} · 调谐螺钉 {tuners} 颗",
        f"- 内径 {diam_mm:.4f} mm · 壁厚 {wall_t:.4f} mm",
        f"- 端口延伸长度 {meta['port_stub_length_mm']:.4f} mm · 膜片厚度 {thickness:.4f} mm",
        "",
        "| 部件 | 序号 | 轴向中心 X (mm) | 尺寸 (mm) |",
        "|---|---:|---:|---:|",
    ]
    rows = ["type,index,x_center_mm,value_mm,thickness_mm"]
    for kind, label, values, centers, wall in (
        ("cavity_length", "腔长", meta["cavity_lengths_mm"], meta["cavity_x_centers_mm"], wall_t),
        ("iris_diameter", "膜片孔径", iris_ds, meta["iris_x_centers_mm"], thickness),
    ):
        for index, (value, center) in enumerate(zip(values, centers, strict=True), 1):
            lines.append(f"| {label} | {index} | {center:.5f} | {value:.4f} |")
            rows.append(f"{kind},{index},{center:.5f},{value:.4f},{wall:.4f}")
    lines.extend(_render_wg_dfm_md(dfm))
    return {
        "filter_kind": model.filter_kind,
        "order": model.order,
        "dual_mode": meta["dual_mode"],
        "housing_material": meta["housing_material"],
        "wall_thickness_mm": wall_t,
        "iris_thickness_mm": thickness,
        "cavity_lengths_mm": meta["cavity_lengths_mm"],
        "iris_diameters_mm": iris_ds,
        "tuner_count": tuners,
        "part_count": len(model.parts),
        "dfm": dfm,
        "dfm_all_ok": dfm_ok,
        "markdown": "\n".join(lines) + "\n",
        "csv": "\n".join(rows) + "\n",
    }
