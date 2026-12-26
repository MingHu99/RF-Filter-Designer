"""PCB & Thin-Film DFM Rules Engine for Microstrip & SIW Bandpass Filters.

Evaluates manufacturability across 3 industry process tiers (standard PCB, RF precision PCB,
thin-film photolithography) and emits structured pass/warning/prohibited rules compatible
with the frontend ``DfmLintBar``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

ProcessTier = Literal["standard_pcb", "rf_precision_pcb", "thin_film"]

C0 = 299_792_458.0


@dataclass(frozen=True)
class PcbProcessLimits:
    tier: ProcessTier
    label: str
    min_trace_mm: float
    min_gap_mm: float
    min_drill_mm: float
    min_via_wall_mm: float
    max_aspect_ratio: float
    min_annular_ring_mm: float
    grid_mm: float


PROCESS_LIMITS: dict[ProcessTier, PcbProcessLimits] = {
    "standard_pcb": PcbProcessLimits(
        tier="standard_pcb",
        label="常规高频 PCB (4 mil / 0.10 mm)",
        min_trace_mm=0.10,
        min_gap_mm=0.10,
        min_drill_mm=0.20,
        min_via_wall_mm=0.20,
        max_aspect_ratio=8.0,
        min_annular_ring_mm=0.075,
        grid_mm=0.025,
    ),
    "rf_precision_pcb": PcbProcessLimits(
        tier="rf_precision_pcb",
        label="精密高频 PCB (0.08 mm)",
        min_trace_mm=0.08,
        min_gap_mm=0.08,
        min_drill_mm=0.15,
        min_via_wall_mm=0.18,
        max_aspect_ratio=10.0,
        min_annular_ring_mm=0.050,
        grid_mm=0.010,
    ),
    "thin_film": PcbProcessLimits(
        tier="thin_film",
        label="陶瓷/石英薄膜光刻 (25 um)",
        min_trace_mm=0.025,
        min_gap_mm=0.025,
        min_drill_mm=0.075,
        min_via_wall_mm=0.075,
        max_aspect_ratio=6.0,
        min_annular_ring_mm=0.025,
        grid_mm=0.005,
    ),
}


def _make_rule(
    rule_id: str,
    category: str,
    severity: Literal["pass", "warning", "prohibited"],
    title: str,
    measured: float,
    limit: float,
    unit: str,
    recommendation: str,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "category": category,
        "severity": severity,
        "title": title,
        "measured": round(float(measured), 4),
        "limit": round(float(limit), 4),
        "unit": unit,
        "recommendation": recommendation,
    }


def _summarize_rules(rules: list[dict[str, Any]], tier: PcbProcessLimits) -> dict[str, Any]:
    prohibited = sum(1 for r in rules if r["severity"] == "prohibited")
    warnings = sum(1 for r in rules if r["severity"] == "warning")
    status = "prohibited" if prohibited > 0 else ("warning" if warnings > 0 else "pass")
    return {
        "status": status,
        "prohibited_count": prohibited,
        "warning_count": warnings,
        "pass_count": sum(1 for r in rules if r["severity"] == "pass"),
        "process_tier": tier.tier,
        "process_label": tier.label,
        "manufacturing_grid_mm": tier.grid_mm,
        "rules": rules,
    }


def evaluate_microstrip_dfm_rules(
    *,
    strip_widths_mm: list[float] | tuple[float, ...],
    gaps_mm: list[float] | tuple[float, ...],
    substrate_height_mm: float,
    er: float,
    center_freq_mhz: float,
    bandwidth_mhz: float = 0.0,
    ground_via_diameter_mm: float | None = None,
    ground_via_pad_diameter_mm: float | None = None,
    enclosure_width_mm: float | None = None,
    enclosure_height_mm: float | None = None,
    process_tier: ProcessTier = "rf_precision_pcb",
    min_gap_mm_override: float | None = None,
    min_trace_mm_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate PCB/thin-film manufacturability and RF waveguide-box cutoff for a microstrip filter."""
    lim = PROCESS_LIMITS[process_tier]
    eff_min_trace = (
        float(min_trace_mm_override)
        if min_trace_mm_override is not None and float(min_trace_mm_override) > 0.0
        else lim.min_trace_mm
    )
    eff_min_gap = (
        float(min_gap_mm_override)
        if min_gap_mm_override is not None and float(min_gap_mm_override) > 0.0
        else lim.min_gap_mm
    )
    rules: list[dict[str, Any]] = []

    min_w = min((float(w) for w in strip_widths_mm if w > 0.0), default=1.0)
    if min_w < eff_min_trace - 1e-6:
        sev_w: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_w = f"最小线宽 {min_w:.3f} mm 低于 {lim.label} 红线 ({eff_min_trace:.3f} mm)，请选用更厚板材、降低高阻段阻抗或切换薄膜工艺。"
    elif min_w < 1.25 * eff_min_trace:
        sev_w = "warning"
        rec_w = f"最小线宽 {min_w:.3f} mm 接近工艺下限 ({eff_min_trace:.3f} mm)，建议蚀刻补偿 (+0.015 mm) 并做公差敏感度分析。"
    else:
        sev_w = "pass"
        rec_w = f"最小线宽 {min_w:.3f} mm 满足 {lim.label} 加工要求。"
    rules.append(_make_rule("DFM-PCB-01", "min_trace_width", sev_w, "最小微带线宽", min_w, eff_min_trace, "mm", rec_w))

    pos_gaps = [float(g) for g in gaps_mm if g > 0.0]
    if pos_gaps:
        min_g = min(pos_gaps)
        if min_g < eff_min_gap - 1e-6:
            sev_g: Literal["pass", "warning", "prohibited"] = "prohibited"
            rec_g = f"最小耦合缝宽 {min_g:.3f} mm < {eff_min_gap:.3f} mm 蚀刻红线，极易桥连短路！建议启用 50Ω 抽头馈电、增加板厚或降低 εr。"
        elif min_g < 1.30 * eff_min_gap:
            sev_g = "warning"
            rec_g = f"最小耦合缝宽 {min_g:.3f} mm 偏紧（下限 {eff_min_gap:.3f} mm），建议优先选用 0.5 oz 铜箔减少侧蚀。"
        else:
            sev_g = "pass"
            rec_g = f"最小耦合缝宽 {min_g:.3f} mm 蚀刻裕量充足。"
        rules.append(_make_rule("DFM-PCB-02", "min_coupling_gap", sev_g, "最小耦合间隙", min_g, eff_min_gap, "mm", rec_g))

    f_hi_hz = (center_freq_mhz + 0.5 * max(bandwidth_mhz, 0.0)) * 1e6
    lambda_d_mm = (C0 / (max(f_hi_hz, 1e6) * math.sqrt(max(er, 1.0)))) * 1e3
    max_h_rec = 0.125 * lambda_d_mm
    if substrate_height_mm > 1.35 * max_h_rec:
        sev_h: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_h = f"板厚 {substrate_height_mm:.3f} mm 超过 λ_d/8 ({max_h_rec:.3f} mm)，高频端将激起强烈表面波与辐射损耗，请换薄板材。"
    elif substrate_height_mm > max_h_rec:
        sev_h = "warning"
        rec_h = f"板厚 {substrate_height_mm:.3f} mm 略高于 λ_d/8 ({max_h_rec:.3f} mm)，建议评估辐射损耗或加装金属屏蔽盖。"
    else:
        sev_h = "pass"
        rec_h = f"板厚 {substrate_height_mm:.3f} mm <= λ_d/8 ({max_h_rec:.3f} mm)，无表面波泄漏风险。"
    rules.append(_make_rule("DFM-PCB-03", "substrate_surface_wave", sev_h, "介质板厚表面波校核", substrate_height_mm, max_h_rec, "mm", rec_h))

    if ground_via_diameter_mm is not None and ground_via_diameter_mm > 0.0:
        if ground_via_diameter_mm < lim.min_drill_mm - 1e-6:
            sev_vd: Literal["pass", "warning", "prohibited"] = "prohibited"
            rec_vd = f"接地过孔孔径 Ø{ground_via_diameter_mm:.3f} mm 低于 {lim.label} 最小钻径 ({lim.min_drill_mm:.3f} mm)。"
        else:
            sev_vd = "pass"
            rec_vd = f"接地过孔孔径 Ø{ground_via_diameter_mm:.2f} mm 满足 {lim.label} 钻孔下限。"
        rules.append(_make_rule("DFM-PCB-04A", "ground_via_drill", sev_vd, "接地过孔最小钻径", ground_via_diameter_mm, lim.min_drill_mm, "mm", rec_vd))

        ar = substrate_height_mm / ground_via_diameter_mm
        if ar > lim.max_aspect_ratio + 1e-6:
            sev_v: Literal["pass", "warning", "prohibited"] = "prohibited"
            rec_v = f"接地过孔厚径比 h/d = {ar:.1f}:1 超出 {lim.label} 电镀上限 ({lim.max_aspect_ratio:.1f}:1)。"
        else:
            sev_v = "pass"
            rec_v = f"接地过孔 Ø{ground_via_diameter_mm:.2f} mm (厚径比 {ar:.1f}:1) 满足金属化通孔工艺。"
        rules.append(_make_rule("DFM-PCB-04", "ground_via_aspect", sev_v, "接地通孔厚径比", ar, lim.max_aspect_ratio, ":1", rec_v))

        pad_d = (
            float(ground_via_pad_diameter_mm)
            if ground_via_pad_diameter_mm is not None and ground_via_pad_diameter_mm > 0.0
            else (ground_via_diameter_mm + 0.15)
        )
        annular = max(0.0, 0.5 * (pad_d - ground_via_diameter_mm))
        if annular < lim.min_annular_ring_mm - 1e-6:
            sev_ar: Literal["pass", "warning", "prohibited"] = "prohibited"
            rec_ar = f"接地过孔焊盘单边环宽 {annular:.3f} mm < {lim.label} 要求 ({lim.min_annular_ring_mm:.3f} mm)，易钻破焊环。"
        else:
            sev_ar = "pass"
            rec_ar = f"接地过孔焊环宽 {annular:.3f} mm 满足 {lim.label} 焊盘工艺要求。"
        rules.append(_make_rule("DFM-PCB-06", "via_annular_ring", sev_ar, "过孔焊盘单边环宽", annular, lim.min_annular_ring_mm, "mm", rec_ar))

    if enclosure_width_mm and enclosure_height_mm and enclosure_width_mm > 0.0 and enclosure_height_mm > 0.0:
        # Dielectric-loaded waveguide box cutoff: partially filled substrate lowers fc by ~1/sqrt(eps_box_eff)
        h_tot = max(float(enclosure_height_mm), substrate_height_mm + 0.1)
        fill_frac = min(0.95, max(0.0, substrate_height_mm / h_tot))
        eps_box_eff = 1.0 + fill_frac * (max(float(er), 1.0) - 1.0)
        fc_box_ghz = (
            C0 / (2.0 * max(enclosure_width_mm, h_tot) * 1e-3 * math.sqrt(eps_box_eff))
        ) / 1e9
        f_hi_ghz = f_hi_hz / 1e9
        ratio_box = fc_box_ghz / max(f_hi_ghz, 1e-6)
        if ratio_box < 1.10:
            sev_b: Literal["pass", "warning", "prohibited"] = "prohibited"
            rec_b = f"金属屏蔽盒介质加载盒模截止 {fc_box_ghz:.2f} GHz 逼近工作上限 {f_hi_ghz:.2f} GHz，将产生通带寄生盒模谐振！请收窄盒宽或加抑模隔板。"
        elif ratio_box < 1.25:
            sev_b = "warning"
            rec_b = f"屏蔽盒模截止裕量 {ratio_box:.2f}x (fc={fc_box_ghz:.2f} GHz) 偏紧，建议在 HFSS 屏蔽盒模式下核验带外寄生。"
        else:
            sev_b = "pass"
            rec_b = f"屏蔽盒模截止 {fc_box_ghz:.2f} GHz ({ratio_box:.2f}x f_hi)，通带无盒模干扰。"
        rules.append(_make_rule("DFM-PCB-05", "enclosure_box_mode", sev_b, "金属屏蔽盒盒模截止裕量", ratio_box, 1.25, "x", rec_b))

    return _summarize_rules(rules, lim)


def evaluate_siw_dfm_rules(
    *,
    cavity_span_mm: float,
    via_diameter_mm: float,
    via_pitch_mm: float,
    substrate_height_mm: float,
    er: float,
    center_freq_mhz: float,
    bandwidth_mhz: float = 0.0,
    min_iris_window_mm: float | None = None,
    min_trace_or_slot_mm: float | None = None,
    process_tier: ProcessTier = "rf_precision_pcb",
    min_gap_mm_override: float | None = None,
    feed_target_z0_ohm: float | None = None,
    feed_actual_z0_ohm: float | None = None,
) -> dict[str, Any]:
    """Evaluate electromagnetic via-fence leakage AND mechanical PCB manufacturability for SIW filters."""
    lim = PROCESS_LIMITS[process_tier]
    eff_min_slot = (
        float(min_gap_mm_override)
        if min_gap_mm_override is not None and float(min_gap_mm_override) > 0.0
        else lim.min_gap_mm
    )
    rules: list[dict[str, Any]] = []

    f_hi_hz = (center_freq_mhz + 0.5 * max(bandwidth_mhz, 0.0)) * 1e6
    lambda_d_mm = (C0 / (max(f_hi_hz, 1e6) * math.sqrt(max(er, 1.0)))) * 1e3

    p_over_d = via_pitch_mm / max(via_diameter_mm, 1e-6)
    if p_over_d > 2.25:
        sev_pd: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_pd = f"过孔节距比 p/d = {p_over_d:.2f} > 2.25，侧壁电磁泄漏严重导致 Q_u 恶化！请加密过孔。"
    elif p_over_d > 2.0:
        sev_pd = "warning"
        rec_pd = f"过孔节距比 p/d = {p_over_d:.2f} 略超推荐值 2.0，高频损耗略有增加。"
    else:
        sev_pd = "pass"
        rec_pd = f"过孔节距比 p/d = {p_over_d:.2f} <= 2.0，侧壁等效电壁密封良好。"
    rules.append(_make_rule("DFM-SIW-01", "via_pitch_ratio", sev_pd, "SIW 过孔防泄漏节距比 (p/d)", p_over_d, 2.0, "x", rec_pd))

    d_over_ld = via_diameter_mm / max(lambda_d_mm, 1e-6)
    if d_over_ld > 0.16:
        sev_dl: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_dl = f"孔径电尺寸 d/λ_d = {d_over_ld:.3f} > 0.16，易在通带产生过孔阵列布拉格带隙/高泄漏，请减小过孔直径。"
    elif d_over_ld > 0.12:
        sev_dl = "warning"
        rec_dl = f"孔径电尺寸 d/λ_d = {d_over_ld:.3f} 偏大，建议适当减小孔径以提高等效壁精度。"
    else:
        sev_dl = "pass"
        rec_dl = f"孔径电尺寸 d/λ_d = {d_over_ld:.3f} <= 0.12，满足连续等效电壁条件。"
    rules.append(_make_rule("DFM-SIW-02", "via_electrical_size", sev_dl, "SIW 过孔电尺寸 (d/λ_d)", d_over_ld, 0.12, "λ_d", rec_dl))

    via_wall = via_pitch_mm - via_diameter_mm
    if via_wall < lim.min_via_wall_mm - 1e-6:
        sev_w: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_w = f"相邻过孔孔壁净距 p-d = {via_wall:.3f} mm < {lim.min_via_wall_mm:.3f} mm，钻孔极易破壁连孔！请增大节距或缩小孔径。"
    elif via_wall < 1.25 * lim.min_via_wall_mm:
        sev_w = "warning"
        rec_w = f"过孔孔壁净距 {via_wall:.3f} mm 偏紧，建议优先激光钻孔或控制钻偏 <= ±0.03 mm。"
    else:
        sev_w = "pass"
        rec_w = f"过孔孔壁净距 {via_wall:.3f} mm 满足机械钻孔安全余量。"
    rules.append(_make_rule("DFM-SIW-03", "via_wall_clearance", sev_w, "相邻过孔孔壁净距 (p-d)", via_wall, lim.min_via_wall_mm, "mm", rec_w))

    if via_diameter_mm < lim.min_drill_mm - 1e-6:
        sev_dd: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_dd = f"过孔直径 Ø{via_diameter_mm:.3f} mm < {lim.label} 最小钻径 ({lim.min_drill_mm:.3f} mm)。"
    else:
        sev_dd = "pass"
        rec_dd = f"过孔直径 Ø{via_diameter_mm:.2f} mm 满足 {lim.label} 最小钻径要求。"
    rules.append(_make_rule("DFM-SIW-04A", "via_min_drill", sev_dd, "SIW 过孔最小钻径", via_diameter_mm, lim.min_drill_mm, "mm", rec_dd))

    aspect = substrate_height_mm / max(via_diameter_mm, 1e-6)
    if aspect > lim.max_aspect_ratio + 1e-6:
        sev_d: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_d = f"过孔厚径比 h/d = {aspect:.2f}:1 > {lim.max_aspect_ratio:.1f}:1，电镀孔铜易空洞断路！"
    else:
        sev_d = "pass"
        rec_d = f"过孔 Ø{via_diameter_mm:.2f} mm、厚径比 {aspect:.2f}:1 符合 {lim.label} 金属化电镀要求。"
    rules.append(_make_rule("DFM-SIW-04", "via_drill_aspect", sev_d, "金属化过孔厚径比", aspect, lim.max_aspect_ratio, ":1", rec_d))

    # Gerber via capture pad uses pad_d = via_d + 0.15 mm (annular ring 0.075 mm)
    siw_annular = 0.075
    if siw_annular < lim.min_annular_ring_mm - 1e-6:
        sev_sa: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_sa = f"SIW 过孔焊环宽 {siw_annular:.3f} mm < {lim.min_annular_ring_mm:.3f} mm，需增大焊盘或提升板厂等级。"
    else:
        sev_sa = "pass"
        rec_sa = f"SIW 过孔焊环宽 {siw_annular:.3f} mm 满足 {lim.label} 要求。"
    rules.append(_make_rule("DFM-SIW-09", "via_annular_ring", sev_sa, "SIW 过孔焊盘单边环宽", siw_annular, lim.min_annular_ring_mm, "mm", rec_sa))

    d_over_w = via_diameter_mm / max(cavity_span_mm, 1e-6)
    if d_over_w > 0.22:
        sev_dw: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_dw = f"过孔直径占腔体跨度 {d_over_w:.2%} > 22%，腔体等效边界畸变严重，请减小孔径。"
    elif d_over_w > 0.18:
        sev_dw = "warning"
        rec_dw = f"过孔直径占腔体跨度 {d_over_w:.2%} 偏大，建议适当减小孔径提升频点精度。"
    else:
        sev_dw = "pass"
        rec_dw = f"过孔直径占比 {d_over_w:.2%} 合理。"
    rules.append(_make_rule("DFM-SIW-05", "via_cavity_ratio", sev_dw, "过孔占腔跨度比 (d/W)", d_over_w, 0.20, "x", rec_dw))

    if min_iris_window_mm is not None and min_iris_window_mm > 0.0:
        min_clear = min_iris_window_mm - via_diameter_mm
        if min_clear < lim.min_via_wall_mm:
            sev_i: Literal["pass", "warning", "prohibited"] = "prohibited"
            rec_i = f"最小感性耦合窗净宽 {min_clear:.3f} mm 过窄，过孔焊盘将封闭耦合窗。"
        else:
            sev_i = "pass"
            rec_i = f"最小感性耦合窗净宽 {min_clear:.3f} mm 加工裕量充足。"
        rules.append(_make_rule("DFM-SIW-06", "iris_window_clearance", sev_i, "感性耦合窗净开口", min_clear, lim.min_via_wall_mm, "mm", rec_i))

    if min_trace_or_slot_mm is not None and min_trace_or_slot_mm > 0.0:
        if min_trace_or_slot_mm < eff_min_slot - 1e-6:
            sev_f: Literal["pass", "warning", "prohibited"] = "prohibited"
            rec_f = f"馈电过渡最小线宽/缝宽 {min_trace_or_slot_mm:.3f} mm < {eff_min_slot:.3f} mm 蚀刻下限。"
        else:
            sev_f = "pass"
            rec_f = f"馈电过渡特征 {min_trace_or_slot_mm:.3f} mm 满足 PCB 蚀刻要求。"
        rules.append(_make_rule("DFM-SIW-07", "feed_transition_etch", sev_f, "SIW 馈电过渡蚀刻尺寸", min_trace_or_slot_mm, eff_min_slot, "mm", rec_f))

    if (
        feed_target_z0_ohm is not None
        and feed_actual_z0_ohm is not None
        and feed_target_z0_ohm > 1.0
    ):
        z0_err_pct = abs(feed_actual_z0_ohm - feed_target_z0_ohm) / feed_target_z0_ohm * 100.0
        if z0_err_pct > 15.0:
            sev_z: Literal["pass", "warning", "prohibited"] = "prohibited"
            rec_z = (
                f"SIW 馈线受腔体几何截断，实际阻抗 {feed_actual_z0_ohm:.1f} Ω 偏离目标 "
                f"{feed_target_z0_ohm:.1f} Ω（偏差 {z0_err_pct:.1f}%），请改用微带/GCPW 过渡或降低目标 Z0。"
            )
        elif z0_err_pct > 5.0:
            sev_z = "warning"
            rec_z = (
                f"SIW 馈线实际阻抗 {feed_actual_z0_ohm:.1f} Ω 略偏离目标 {feed_target_z0_ohm:.1f} Ω"
                f"（偏差 {z0_err_pct:.1f}%），建议在全波仿真中重新匹配端口。"
            )
        else:
            sev_z = "pass"
            rec_z = f"SIW 馈线阻抗 {feed_actual_z0_ohm:.1f} Ω 匹配目标 {feed_target_z0_ohm:.1f} Ω。"
        rules.append(
            _make_rule(
                "DFM-SIW-08",
                "feed_impedance_match",
                sev_z,
                "SIW 馈电端口实际阻抗匹配",
                feed_actual_z0_ohm,
                feed_target_z0_ohm,
                "Ω",
                rec_z,
            )
        )

    return _summarize_rules(rules, lim)


def evaluate_waveguide_dfm_rules(
    *,
    filter_kind: Literal["waveguide_iris", "waveguide_circular"],
    wall_thickness_mm: float,
    iris_thickness_mm: float,
    a_mm: float | None = None,
    b_mm: float | None = None,
    iris_widths_mm: list[float] | tuple[float, ...] = (),
    diameter_mm: float | None = None,
    iris_diameters_mm: list[float] | tuple[float, ...] = (),
) -> dict[str, Any]:
    """Evaluate CNC / Wire-EDM manufacturability for rectangular and circular waveguide filters."""
    rules: list[dict[str, Any]] = []
    span_ref = float(a_mm or diameter_mm or 20.0)
    is_mmw = span_ref < 8.0

    # 1. Housing wall thickness (flange bolt engagement & rigidity)
    min_wall = 1.0 if is_mmw else 2.0
    warn_wall = 1.5 if is_mmw else 3.0
    if wall_thickness_mm < min_wall - 1e-6:
        sev_w: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_w = f"波导外壳壁厚 {wall_thickness_mm:.2f} mm < {min_wall:.2f} mm，法兰锁紧或调谐攻丝易变形破壁。"
    elif wall_thickness_mm < warn_wall - 1e-6:
        sev_w = "warning"
        rec_w = f"外壳壁厚 {wall_thickness_mm:.2f} mm 偏薄（推荐 ≥ {warn_wall:.2f} mm），注意装夹变形与防漏波。"
    else:
        sev_w = "pass"
        rec_w = f"波导外壳壁厚 {wall_thickness_mm:.2f} mm 刚性与法兰攻丝余量充足。"
    rules.append(_make_rule("DFM-WG-01", "housing_wall_thickness", sev_w, "波导外壳壁厚", wall_thickness_mm, min_wall, "mm", rec_w))

    # 2. Iris septum thickness (CNC milling / Wire-EDM stiffness)
    min_t = 0.25 if is_mmw else 0.50
    warn_t = 0.40 if is_mmw else 1.00
    if iris_thickness_mm < min_t - 1e-6:
        sev_t: Literal["pass", "warning", "prohibited"] = "prohibited"
        rec_t = f"膜片厚度 {iris_thickness_mm:.2f} mm 低于 {min_t:.2f} mm 机加工变形红线，建议增厚膜片并重新综合。"
    elif iris_thickness_mm < warn_t - 1e-6:
        sev_t = "warning"
        rec_t = f"膜片厚度 {iris_thickness_mm:.2f} mm 偏薄（推荐 ≥ {warn_t:.2f} mm），精铣时易颤刀。"
    else:
        sev_t = "pass"
        rec_t = f"膜片厚度 {iris_thickness_mm:.2f} mm 满足 CNC 精铣刚性要求。"
    rules.append(_make_rule("DFM-WG-02", "iris_thickness", sev_t, "感性膜片厚度刚性", iris_thickness_mm, min_t, "mm", rec_t))

    if filter_kind == "waveguide_iris":
        pos_w = [float(v) for v in iris_widths_mm if float(v) > 1e-6]
        if pos_w:
            min_iw = min(pos_w)
            min_w_lim = 0.40
            if min_iw < min_w_lim - 1e-6:
                sev_iw: Literal["pass", "warning", "prohibited"] = "prohibited"
                rec_iw = f"最小膜片窗宽 {min_iw:.3f} mm < 0.40 mm 慢走丝/微径立铣下限，无法成型。"
            elif min_iw < 1.0 and not is_mmw:
                sev_iw = "warning"
                rec_iw = f"最小膜片窗宽 {min_iw:.3f} mm 较窄，需采用慢走丝或小径立铣刀清根。"
            else:
                sev_iw = "pass"
                rec_iw = f"最小膜片窗宽 {min_iw:.3f} mm 满足 CNC/慢走丝加工要求。"
            rules.append(_make_rule("DFM-WG-03", "min_iris_window", sev_iw, "最小膜片耦合窗宽", min_iw, min_w_lim, "mm", rec_iw))

            if b_mm is not None and b_mm > 0.0:
                ar_wg = float(b_mm) / max(min_iw, 1e-3)
                if ar_wg > 8.0:
                    sev_ar: Literal["pass", "warning", "prohibited"] = "prohibited"
                    rec_ar = f"膜片窄窗深宽比 b/W_min = {ar_wg:.1f}:1 > 8:1，立铣刀长径比超限，必须改用慢走丝或双半壳剖分。"
                elif ar_wg > 5.0:
                    sev_ar = "warning"
                    rec_ar = f"膜片窄窗深宽比 b/W_min = {ar_wg:.1f}:1 偏高，推荐采用 E 面剖分双半壳或慢走丝加工。"
                else:
                    sev_ar = "pass"
                    rec_ar = f"膜片窄窗深宽比 b/W_min = {ar_wg:.1f}:1 适中。"
                rules.append(_make_rule("DFM-WG-04", "iris_aspect_ratio", sev_ar, "膜片窄窗深宽比 (b/W)", ar_wg, 5.0, ":1", rec_ar))

            if a_mm is not None and a_mm > 0.0:
                max_iw = max(pos_w)
                post_web = 0.5 * (float(a_mm) - max_iw)
                min_web = 0.35 if is_mmw else 0.60
                if post_web < min_web - 1e-6:
                    sev_web: Literal["pass", "warning", "prohibited"] = "prohibited"
                    rec_web = f"最大膜片窗宽 {max_iw:.3f} mm 接近宽边 a={a_mm:.2f} mm，单边凸台剩余仅 {post_web:.3f} mm (< {min_web:.2f} mm)。"
                else:
                    sev_web = "pass"
                    rec_web = f"膜片单边最小凸台宽 {post_web:.3f} mm 满足定位与加工要求。"
                rules.append(_make_rule("DFM-WG-05", "iris_side_post_width", sev_web, "膜片侧凸台最小宽度", post_web, min_web, "mm", rec_web))
    else:
        pos_d = [float(v) for v in iris_diameters_mm if float(v) > 1e-6]
        if pos_d:
            min_id = min(pos_d)
            if min_id < 0.40 - 1e-6:
                sev_id: Literal["pass", "warning", "prohibited"] = "prohibited"
                rec_id = f"最小圆膜片孔径 Ø{min_id:.3f} mm < 0.40 mm 钻/镗下限。"
            else:
                sev_id = "pass"
                rec_id = f"最小圆膜片孔径 Ø{min_id:.3f} mm 可正常车/钻加工。"
            rules.append(_make_rule("DFM-WG-03", "min_iris_bore", sev_id, "圆波导最小膜片孔径", min_id, 0.40, "mm", rec_id))

            if diameter_mm is not None and diameter_mm > 0.0:
                max_id = max(pos_d)
                ann_ring = 0.5 * (float(diameter_mm) - max_id)
                min_ring = 0.40 if is_mmw else 0.80
                if ann_ring < min_ring - 1e-6:
                    sev_r: Literal["pass", "warning", "prohibited"] = "prohibited"
                    rec_r = f"最大膜片孔径 Ø{max_id:.3f} mm 距圆腔内壁单边环宽仅 {ann_ring:.3f} mm (< {min_ring:.2f} mm)。"
                else:
                    sev_r = "pass"
                    rec_r = f"膜片最小单边环宽 {ann_ring:.3f} mm 满足装夹与密封要求。"
                rules.append(_make_rule("DFM-WG-05", "iris_radial_rim", sev_r, "圆膜片最小单边环宽", ann_ring, min_ring, "mm", rec_r))

    prohibited = sum(1 for r in rules if r["severity"] == "prohibited")
    warnings = sum(1 for r in rules if r["severity"] == "warning")
    status = "prohibited" if prohibited > 0 else ("warning" if warnings > 0 else "pass")
    return {
        "status": status,
        "prohibited_count": prohibited,
        "warning_count": warnings,
        "pass_count": sum(1 for r in rules if r["severity"] == "pass"),
        "process_tier": "cnc_waveguide",
        "process_label": "波导 CNC / 慢走丝精密加工",
        "manufacturing_grid_mm": 0.01,
        "rules": rules,
    }
