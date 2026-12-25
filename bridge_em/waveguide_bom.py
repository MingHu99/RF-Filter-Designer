"""Machining tables shared by individual downloads and engineering release archives."""

from typing import Any

from bridge_em.geometry_3d import Filter3DModel


def build_waveguide_bom(mdl: Filter3DModel, payload: dict[str, Any]) -> dict[str, Any]:
    if mdl.filter_kind == "waveguide_circular":
        return _circular_bom(mdl)
    if mdl.filter_kind != "waveguide_iris":
        raise ValueError("Expected a waveguide model")
    band_name = str(payload.get("band_name") or "WR-90")
    flange_style = str(payload.get("flange_style") or "UG-39/U")
    a_mm = float(payload.get("a_mm") or 22.86)
    b_mm = float(payload.get("b_mm") or 10.16)
    t_iris = float(payload.get("iris_thickness_mm") or 2.0)
    t_wall = float(payload.get("wall_thickness_mm") or 4.0)
    p_stub = float(payload.get("port_stub_length_mm") or 10.0)
    cav_lens = [float(v) for v in (payload.get("cavity_lengths_mm") or [])]
    iris_ws = [float(v) for v in (payload.get("iris_widths_mm") or [])]
    mat_name = str(payload.get("housing_material") or "aluminum_6061")
    md_lines = [
        f"# 矩形波导 H-面电感膜片 CNC 加工 BOM 清单 ({band_name})",
        "",
        f"- **工艺族**: `waveguide_iris` · **阶数**: N={int(payload.get('order') or len(cav_lens) or mdl.order)}",
        f"- **波导内腔尺寸 (a × b)**: `{a_mm:.3f} × {b_mm:.3f} mm` · **法兰标准**: `{flange_style}`",
        f"- **膜片厚度**: `{t_iris:.3f} mm` · **外壳壁厚**: `{t_wall:.3f} mm` · **端口过渡段**: `{p_stub:.3f} mm`",
        f"- **主体材质**: `{mat_name}` · **3D 实体数**: {len(mdl.parts)}",
        "",
        "## 1. 谐振腔长度表",
        "| 腔号 | 腔长 L_i (mm) |",
        "|---:|---:|",
    ] + [f"| Cavity {i + 1} | {lv:.4f} |" for i, lv in enumerate(cav_lens)] + [
        "",
        "## 2. 膜片窗宽表",
        "| 膜片号 | 窗宽 W_k (mm) | 厚度 t (mm) |",
        "|---:|---:|---:|",
    ] + [f"| Iris {i + 1} | {wv:.4f} | {t_iris:.3f} |" for i, wv in enumerate(iris_ws)]
    csv_lines = ["type,index,value_mm,thickness_mm,notes"]
    for i, lv in enumerate(cav_lens):
        csv_lines.append(f"cavity_length,{i + 1},{lv:.4f},,{band_name}")
    for i, wv in enumerate(iris_ws):
        csv_lines.append(f"iris_width,{i + 1},{wv:.4f},{t_iris:.3f},{flange_style}")
    return {
        "filter_kind": "waveguide_iris",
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
        "part_count": len(mdl.parts),
        "dfm_all_ok": bool(mdl.is_watertight),
        "markdown": "\n".join(md_lines) + "\n",
        "csv": "\n".join(csv_lines) + "\n",
    }


def _circular_bom(model: Filter3DModel) -> dict[str, Any]:
    meta = model.metadata
    thickness = meta["iris_thickness_mm"]
    mode = "正交双模" if meta["dual_mode"] else "单模"
    tuners = sum(part.category == "tuning_screw" for part in model.parts)
    lines = [
        f"# 圆波导 TE111 加工清单 · {mode} · N={model.order}",
        "",
        f"- 壳体材料 {meta['housing_material']} · 调谐螺钉 {tuners} 颗",
        f"- 内径 {meta['diameter_mm']:.4f} mm · 壁厚 {meta['wall_thickness_mm']:.4f} mm",
        f"- 端口延伸长度 {meta['port_stub_length_mm']:.4f} mm · 膜片厚度 {thickness:.4f} mm",
        "",
        "| 部件 | 序号 | 轴向中心 X (mm) | 尺寸 (mm) |",
        "|---|---:|---:|---:|",
    ]
    rows = ["type,index,x_center_mm,value_mm,thickness_mm"]
    for kind, label, values, centers, wall in (
        ("cavity_length", "腔长", meta["cavity_lengths_mm"], meta["cavity_x_centers_mm"], meta["wall_thickness_mm"]),
        ("iris_diameter", "膜片孔径", meta["iris_diameters_mm"], meta["iris_x_centers_mm"], thickness),
    ):
        for index, (value, center) in enumerate(zip(values, centers, strict=True), 1):
            lines.append(f"| {label} | {index} | {center:.5f} | {value:.4f} |")
            rows.append(f"{kind},{index},{center:.5f},{value:.4f},{wall:.4f}")
    return {
        "filter_kind": model.filter_kind,
        "order": model.order,
        "dual_mode": meta["dual_mode"],
        "housing_material": meta["housing_material"],
        "wall_thickness_mm": meta["wall_thickness_mm"],
        "iris_thickness_mm": thickness,
        "cavity_lengths_mm": meta["cavity_lengths_mm"],
        "iris_diameters_mm": meta["iris_diameters_mm"],
        "tuner_count": tuners,
        "part_count": len(model.parts),
        "markdown": "\n".join(lines) + "\n",
        "csv": "\n".join(rows) + "\n",
    }
