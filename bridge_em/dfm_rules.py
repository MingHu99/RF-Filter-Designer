"""Decoupled DFM (Design for Manufacturability) Prohibited & Restricted Rules Engine.

Evaluates coaxial/interdigital cavity filter geometries against precision CNC & Wire-EDM
fabrication constraints:
  * DFM-EDM-01: Wire-EDM minimum clearance >= 0.40 mm (prohibited < 0.40 mm, restricted 0.40-0.50 mm)
  * DFM-CNC-02: Lateral undercuts & trapped dead-end crevices (4-sided SIR vs 2.5D T-SIR)
  * DFM-CNC-03: Pocket/slot aspect ratio (H / min_gap <= 5.0) & internal corner fillet radius
  * DFM-SCREW-04: Tuning screw thread engagement, post-tip gap, and hex locknut wrench spacing
  * Craft Split Plan: ZX-plane flat side cover plate + monolithic fixed resonator housing body
    + top/bottom tuning screws & hex locknuts
"""

from __future__ import annotations

import math
from typing import Any, Literal

from bridge_em.geometry_3d import (
    CoaxialCavity3DParams,
    _clamp_wall_port_z,
    _resolve_inverted_posts,
    _resolve_top_hat_diameter,
    _resolve_wall_tap_bracket_clearance,
    resolve_feedthrough_dims,
    resolve_housing_wall_thicknesses,
    resolve_iris_screw_depths,
    resolve_iris_screw_diameters,
    resolve_iris_thicknesses,
    resolve_tuning_screw_diameters,
)

DfmSeverity = Literal["prohibited", "restricted", "advisory", "pass"]

WIRE_EDM_MIN_GAP_MM: float = 0.40
WIRE_EDM_RESTRICTED_GAP_MM: float = 0.50


def _rule_entry(
    *,
    rule_id: str,
    category: str,
    severity: DfmSeverity,
    title: str,
    location: str,
    measured_mm: float | None,
    limit_mm: float | None,
    message: str,
    recommendation: str,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "category": category,
        "severity": severity,
        "title": title,
        "location": location,
        "measured_mm": round(float(measured_mm), 4) if measured_mm is not None else None,
        "limit_mm": round(float(limit_mm), 4) if limit_mm is not None else None,
        "message": message,
        "recommendation": recommendation,
    }


def _classify_edm_gap(gap_mm: float) -> DfmSeverity:
    if gap_mm < WIRE_EDM_MIN_GAP_MM - 1e-6:
        return "prohibited"
    if gap_mm < WIRE_EDM_RESTRICTED_GAP_MM - 1e-6:
        return "restricted"
    return "pass"


def evaluate_coax_dfm_rules(
    params: CoaxialCavity3DParams,
    cavity_centers_xy: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate prohibited, restricted, and advisory CNC / Wire-EDM DFM rules."""
    n = int(params.order)
    cav_w = float(params.cavity_width_mm)
    cav_h = float(params.cavity_height_mm)
    walls = resolve_housing_wall_thicknesses(params)
    wall_t = walls["t_res"]
    t_cover = walls["t_cover"]
    t_side = walls["t_side"]
    t_port = walls["t_port"]
    t_z_bot = walls["t_z_bot"]
    t_z_top = walls["t_z_top"]
    rod_d = float(params.rod_diameter_mm)
    rod_lens = [float(v) for v in params.rod_lengths_mm]
    post_style = str(params.post_style)
    is_mmw = cav_w < 5.0 or cav_h < 5.0
    is_open_channel = str(params.channel_mode) == "open_channel"
    from bridge_em.coax_params import (
        is_box_grid_coax_params,
        is_cascaded_triplet_coax_params,
        is_cul_de_sac_coax_params,
        is_u_folded_coax_params,
    )

    use_box_grid = is_box_grid_coax_params(params)
    use_cul_de_sac = is_cul_de_sac_coax_params(params)
    use_ct = is_cascaded_triplet_coax_params(params)
    use_folded = is_u_folded_coax_params(params)

    resolved_hat_d = _resolve_top_hat_diameter(params)
    hat_d = float(resolved_hat_d) if resolved_hat_d is not None else rod_d

    if post_style in ("top_hat_disk", "stepped_sir"):
        post_x_span = max(rod_d, hat_d)
        post_y_span = max(rod_d, hat_d)
    elif post_style == "t_shaped_sir":
        post_x_span = rod_d
        post_y_span = max(rod_d, hat_d)
    else:
        post_x_span = rod_d
        post_y_span = rod_d

    inverted_posts = _resolve_inverted_posts(params)
    rules: list[dict[str, Any]] = []
    edm_gaps: list[float] = []

    # ------------------------------------------------------------------
    # 1. DFM-EDM-01: Wire-EDM Minimum Machining Clearance >= 0.40 mm
    # ------------------------------------------------------------------
    # 1a. Inter-post / coupling window clear gap along X
    if is_open_channel:
        spacings = list(params.post_spacings_mm or (cav_w,) * max(1, n - 1))
        min_inter_gap = math.inf
        worst_pair = "R1-R2"
        for idx, sp_v in enumerate(spacings):
            g_x = float(sp_v) - post_x_span
            if g_x < min_inter_gap:
                min_inter_gap = g_x
                worst_pair = f"R{idx + 1}-R{idx + 2}"
        edm_gaps.append(min_inter_gap)
        sev_inter = _classify_edm_gap(min_inter_gap)
        rules.append(
            _rule_entry(
                rule_id="DFM-EDM-01",
                category="wire_edm_inter_post_gap",
                severity=sev_inter,
                title="相邻谐振杆 X 向净间隙 (Wire-EDM ≥ 0.40 mm)",
                location=worst_pair,
                measured_mm=min_inter_gap,
                limit_mm=WIRE_EDM_MIN_GAP_MM,
                message=(
                    f"{worst_pair} 相邻杆头 X 向最小净距 {min_inter_gap:.3f} mm "
                    f"({'< 0.40 mm 禁用！线切割电极丝无法穿丝清根' if sev_inter == 'prohibited' else ('处于 0.40~0.50 mm 慢走丝限用区' if sev_inter == 'restricted' else '满足 ≥ 0.40 mm 线切割工艺规范')})"
                ),
                recommendation=(
                    (
                        f"增大节距 post_spacings_mm 或将 rod_diameter_mm 减小至 ≤ {min(spacings) - 0.42:.2f} mm。"
                        if post_style in ("straight_rod", "hollow_post", "t_shaped_sir")
                        else f"增大节距 post_spacings_mm 或将 top_hat_diameter_mm 减小至 ≤ {min(spacings) - 0.42:.2f} mm。"
                    )
                    if sev_inter != "pass"
                    else "保持当前节距与谐振杆 X 向净距裕量。"
                ),
            )
        )
    else:
        iris_ws = [float(v) for v in params.iris_widths_mm if float(v) > 1e-6]
        iris_ws.extend(float(cw) for _, _, cw in params.cross_iris if float(cw) > 1e-6)
        min_iw = min(iris_ws) if iris_ws else cav_w
        septum_post_gap = 0.5 * (cav_w - post_x_span)
        min_inter_gap = min(min_iw, septum_post_gap)
        edm_gaps.append(min_inter_gap)
        sev_inter = _classify_edm_gap(min_inter_gap)
        rules.append(
            _rule_entry(
                rule_id="DFM-EDM-01",
                category="wire_edm_iris_gap",
                severity=sev_inter,
                title="耦合窗宽与杆-隔墙净距 (Wire-EDM ≥ 0.40 mm)",
                location="Main Irises / Cavities",
                measured_mm=min_inter_gap,
                limit_mm=WIRE_EDM_MIN_GAP_MM,
                message=f"耦合窗宽/杆距隔墙最小净空 {min_inter_gap:.3f} mm。",
                recommendation=(
                    "放宽耦合窗口宽度或减小杆径/顶帽直径，确保最小净距 ≥ 0.40 mm。"
                    if sev_inter != "pass"
                    else "耦合窗与隔墙间隙满足加工要求。"
                ),
            )
        )

    # 1b. End-wall to first/last resonator clear gap along X
    if is_open_channel:
        s_in, s_out = (
            (float(params.end_wall_clearances_mm[0]), float(params.end_wall_clearances_mm[1]))
            if params.end_wall_clearances_mm is not None
            else (0.5 * cav_w, 0.5 * cav_w)
        )
        end_gap_in = s_in - 0.5 * post_x_span
        end_gap_out = s_out - 0.5 * post_x_span
        min_end_gap = min(end_gap_in, end_gap_out)
        end_loc = "Input End-Wall (R1)" if end_gap_in <= end_gap_out else f"Output End-Wall (R{n})"
    else:
        min_end_gap = 0.5 * (cav_w - post_x_span)
        end_loc = f"End Cavities (R1 / R{n})"
    edm_gaps.append(min_end_gap)
    sev_end = _classify_edm_gap(min_end_gap)
    rules.append(
        _rule_entry(
            rule_id="DFM-EDM-01",
            category="wire_edm_end_wall_gap",
            severity=sev_end,
            title="端壁至首末谐振杆净距 (Wire-EDM ≥ 0.40 mm)",
            location=end_loc,
            measured_mm=min_end_gap,
            limit_mm=WIRE_EDM_MIN_GAP_MM,
            message=f"{end_loc} 端壁至杆头外沿净距 {min_end_gap:.3f} mm。",
            recommendation=(
                f"将端壁中心距 s_end 增大至 ≥ {0.5 * post_x_span + 0.42:.2f} mm 或减小杆头宽度。"
                if sev_end != "pass"
                else "端壁净空满足线切割/立铣清角要求。"
            ),
        )
    )

    # 1c. Post-to-side-wall clear gap along Y
    side_wall_gap = 0.5 * (cav_w - post_y_span)
    edm_gaps.append(side_wall_gap)
    sev_side = _classify_edm_gap(side_wall_gap)
    rules.append(
        _rule_entry(
            rule_id="DFM-EDM-01",
            category="wire_edm_side_wall_gap",
            severity=sev_side,
            title="谐振杆至侧壁/盖板面 Y 向净距 (Wire-EDM ≥ 0.40 mm)",
            location="Cavity Y-Sidewalls / ZX Cover",
            measured_mm=side_wall_gap,
            limit_mm=WIRE_EDM_MIN_GAP_MM,
            message=(
                f"Y 向单侧腔壁净距 {side_wall_gap:.3f} mm (杆 Y 向厚度 {post_y_span:.3f} mm, 腔宽 {cav_w:.3f} mm)。"
            ),
            recommendation=(
                "减小 T 型头/顶帽横向宽度 top_hat_diameter_mm 或增大腔宽 cavity_width_mm 以保证 Y 向单侧净距 ≥ 0.40 mm。"
                if sev_side != "pass"
                else "Y 向侧壁及 ZX 盖板贴合面净空充足。"
            ),
        )
    )

    # 1d. Port tap-arm-to-outer-wall gap & vertical tap-arm-to-head crevice check
    outward_ax: Literal["x", "y"] = "y" if params.port_face == "side_wall" else "x"
    if params.port_face != "bottom_floor" and params.tap_style in ("direct_tap", "inductive_loop"):
        if params.tap_style == "direct_tap" and params.tap_connection_style != "integral_arm":
            # Bent-pin clearance
            tap_wall_gap = min_end_gap if outward_ax == "x" else side_wall_gap
        else:
            w_in = (
                (float(params.end_wall_clearances_mm[0]) if params.end_wall_clearances_mm else 0.5 * cav_w)
                if (not use_folded and is_open_channel and params.port_face == "end_wall")
                else None
            )
            w_out = (
                (float(params.end_wall_clearances_mm[1]) if params.end_wall_clearances_mm else 0.5 * cav_w)
                if (not use_folded and is_open_channel and params.port_face == "end_wall")
                else None
            )
            g_in, u_end_in = _resolve_wall_tap_bracket_clearance(
                params,
                rod_lens[0],
                (cav_h - float(params.tap_heights_mm[0])) if (0 in inverted_posts) else float(params.tap_heights_mm[0]),
                0 in inverted_posts,
                wall_dist_mm=w_in,
                outward_axis=outward_ax,
            )
            g_out, u_end_out = _resolve_wall_tap_bracket_clearance(
                params,
                rod_lens[-1],
                (cav_h - float(params.tap_heights_mm[1]))
                if ((n - 1) in inverted_posts)
                else float(params.tap_heights_mm[1]),
                (n - 1) in inverted_posts,
                wall_dist_mm=w_out,
                outward_axis=outward_ax,
            )
            tap_wall_gap = min(g_in, g_out)
        edm_gaps.append(tap_wall_gap)
        sev_tap = _classify_edm_gap(tap_wall_gap)
        rules.append(
            _rule_entry(
                rule_id="DFM-EDM-01",
                category="wire_edm_tap_wall_gap",
                severity=sev_tap,
                title="抽头肩台/支架距外壁净间隙 g_wall (Wire-EDM ≥ 0.40 mm)",
                location="Port 1 / Port 2 Tap Shoulder",
                measured_mm=tap_wall_gap,
                limit_mm=WIRE_EDM_MIN_GAP_MM,
                message=f"端口一体抽头台至腔体内壁净距 g_wall = {tap_wall_gap:.3f} mm。",
                recommendation=(
                    "将 tap_wall_clearance_mm 设为 ≥ 0.40 mm 并确保端壁距 s_end 留足肩台伸出余量。"
                    if sev_tap != "pass"
                    else "抽头距壁防短路间隙满足 Wire-EDM ≥ 0.40 mm 要求。"
                ),
            )
        )
    elif params.tap_style == "capacitive_probe":
        probe_g = float(params.probe_gap_mm)
        edm_gaps.append(probe_g)
        sev_probe = _classify_edm_gap(probe_g)
        rules.append(
            _rule_entry(
                rule_id="DFM-EDM-01",
                category="wire_edm_probe_gap",
                severity=sev_probe,
                title="电容探针耦合间隙 (≥ 0.40 mm)",
                location="Port 1 / Port 2 Probe Disk",
                measured_mm=probe_g,
                limit_mm=WIRE_EDM_MIN_GAP_MM,
                message=f"电容探针盘距杆间隙 {probe_g:.3f} mm。",
                recommendation=(
                    "增大 probe_gap_mm ≥ 0.40 mm 或改用一体式直接抽头。"
                    if sev_probe != "pass"
                    else "电容探针装配间隙合规。"
                ),
            )
        )

    # 1e. Check if any non-shoulder Z-bracket vertical crevice arises on Port 1 / Port 2 (all post styles, upright & inverted)
    if (
        params.port_face != "bottom_floor"
        and params.tap_style == "direct_tap"
        and params.tap_connection_style == "integral_arm"
    ):
        ft = resolve_feedthrough_dims(params)
        pin_r = float(ft["r_pin"])
        r_hole = max(float(ft["r_diel"]), float(ft["r_sleeve"]))
        raw_p = params.port_heights_mm if params.port_heights_mm is not None else params.tap_heights_mm
        has_overhang_ax = (
            post_style in ("top_hat_disk", "stepped_sir")
            or (post_style == "t_shaped_sir" and outward_ax == "y")
        ) and (hat_d > rod_d + 1e-4)
        r_clear_ax = (0.5 * hat_d) if has_overhang_ax else (0.5 * rod_d)
        z_clr_sh = 0.10 if cav_h < 5.0 else 0.25
        t_arm_eff = min(float(params.tap_arm_thickness_mm), 0.45 * cav_h)

        for p_num, cav_i, raw_pz, raw_tz in (
            (1, 0, float(raw_p[0]), float(params.tap_heights_mm[0])),
            (2, n - 1, float(raw_p[1]), float(params.tap_heights_mm[1])),
        ):
            pz_eff = _clamp_wall_port_z(raw_pz, cav_h, r_hole)
            rl_i = rod_lens[cav_i]
            inv_i = cav_i in inverted_posts
            tz_eff = (cav_h - raw_tz) if inv_i else raw_tz
            z_root_1 = min(cav_h - z_clr_sh, max(z_clr_sh + t_arm_eff, tz_eff + 0.5 * t_arm_eff))
            z_shelf_1 = min(cav_h - z_clr_sh, max(t_arm_eff + z_clr_sh, pz_eff - pin_r))
            coplanar_p = abs(z_shelf_1 - z_root_1) <= 0.08
            can_seat_p = (
                ((pz_eff + pin_r) >= (cav_h - rl_i) - 1e-4 and (pz_eff + pin_r + t_arm_eff) <= cav_h - z_clr_sh)
                if inv_i
                else ((pz_eff - pin_r) <= rl_i + 1e-4)
            )
            # Resolve actual tap-arm bracket mode matching geometry_3d.py
            w_dist_p = (
                (
                    float(params.end_wall_clearances_mm[0 if p_num == 1 else 1])
                    if params.end_wall_clearances_mm
                    else 0.5 * cav_w
                )
                if (not use_folded and is_open_channel and params.port_face == "end_wall")
                else 0.5 * cav_w
            )
            _, u_end_p = _resolve_wall_tap_bracket_clearance(
                params, rl_i, tz_eff, inv_i, wall_dist_mm=w_dist_p, outward_axis=outward_ax
            )
            riser_t_p = min(
                t_arm_eff,
                max(0.18 if is_mmw else 0.45, 0.36 * max(0.2, u_end_p - 0.5 * rod_d)),
            )
            bend_clr_p = 0.12 if is_mmw else 0.25
            u_bend_0_p = max(
                0.5 * rod_d + bend_clr_p,
                min(u_end_p - riser_t_p - bend_clr_p, 0.5 * (0.5 * rod_d + u_end_p) - 0.5 * riser_t_p),
            )
            crevice_head_p = max(0.0, u_bend_0_p - r_clear_ax)
            crevice_stem_p = max(0.0, u_bend_0_p - 0.5 * rod_d)
            use_cf_p = (not coplanar_p) and can_seat_p and (
                post_style == "t_shaped_sir"
                or (has_overhang_ax and ((u_end_p - r_clear_ax) < 1.0 or crevice_head_p < WIRE_EDM_MIN_GAP_MM))
                or ((not has_overhang_ax) and ((u_end_p - 0.5 * rod_d) < 1.0 or crevice_stem_p < WIRE_EDM_MIN_GAP_MM))
            )

            # When not coplanar and pin cannot seat on monolithic shoulder, 3-piece Z-bracket riser is forced
            if not coplanar_p and not can_seat_p:
                if (u_end_p - 0.5 * rod_d) >= 1.0 and crevice_head_p < WIRE_EDM_MIN_GAP_MM:
                    edm_gaps.append(crevice_head_p)
                    rules.append(
                        _rule_entry(
                            rule_id="DFM-EDM-01",
                            category="tap_arm_head_crevice",
                            severity="prohibited",
                            title="抽头竖折臂与谐振杆/头部盲缝检查",
                            location=f"Port {p_num} / R{cav_i + 1} Post-to-Riser",
                            measured_mm=crevice_head_p,
                            limit_mm=WIRE_EDM_MIN_GAP_MM,
                            message=(
                                f"Port {p_num} 端口针超出谐振杆高度包络 (L={rl_i:.3f} mm)，"
                                f"被迫采用 Z 字竖折臂并产生 {crevice_head_p:.3f} mm (<0.40 mm) 死角夹缝。"
                            ),
                            recommendation="调整 port_heights_mm 使针落入谐振杆高度范围，启用无夹缝一体阶梯抽头肩台。",
                        )
                    )

            # 1e-ii. Tap arm/shoulder vertical clearance to BOTH cavity floor (Z=0) AND ceiling (Z=cav_h) (>= 0.40 mm)
            z_root_0_p = min(cav_h - z_clr_sh - t_arm_eff, max(z_clr_sh, tz_eff - 0.5 * t_arm_eff))
            z_shelf_0_p = z_shelf_1 - t_arm_eff
            if use_cf_p:
                if inv_i:
                    z_sh_bot_p = max(cav_h - rl_i, min(cav_h - t_arm_eff - z_clr_sh, pz_eff + pin_r))
                    z_sh_top_p = max(z_root_1, min(cav_h - z_clr_sh, z_sh_bot_p + t_arm_eff))
                    z_ceil_base_p = cav_h - (z_sh_bot_p + t_arm_eff)
                    if (cav_h - z_sh_top_p) < WIRE_EDM_MIN_GAP_MM - 1e-6 and z_ceil_base_p >= WIRE_EDM_MIN_GAP_MM - 1e-6:
                        z_sh_top_p = max(z_sh_bot_p + t_arm_eff, cav_h - min(z_ceil_base_p, 0.50))
                else:
                    z_sh_bot_p = min(z_root_0_p, z_shelf_0_p)
                    if z_sh_bot_p < WIRE_EDM_MIN_GAP_MM - 1e-6 and z_shelf_0_p >= WIRE_EDM_MIN_GAP_MM - 1e-6:
                        z_sh_bot_p = min(z_shelf_0_p, 0.50)
                    z_sh_top_p = max(
                        z_sh_bot_p + (0.12 if is_mmw else 0.25),
                        z_shelf_1 if has_overhang_ax else max(z_root_1, z_shelf_1),
                    )
                    z_ceil_base_up_p = cav_h - z_shelf_1
                    if (cav_h - z_sh_top_p) < WIRE_EDM_MIN_GAP_MM - 1e-6 and z_ceil_base_up_p >= WIRE_EDM_MIN_GAP_MM - 1e-6:
                        z_sh_top_p = max(z_shelf_1, cav_h - min(z_ceil_base_up_p, 0.50))
            elif coplanar_p:
                z_sh_bot_p = z_shelf_0_p
                z_sh_top_p = z_shelf_1
            else:
                # 3-piece Z-bracket spans [min(z_root_0, z_shelf_0), max(z_root_1, z_shelf_1)]
                z_sh_bot_p = min(z_root_0_p, z_shelf_0_p)
                z_sh_top_p = max(z_root_1, z_shelf_1)

            tap_floor_gap = min(z_sh_bot_p, cav_h - z_sh_top_p)
            edm_gaps.append(max(0.0, tap_floor_gap))
            if tap_floor_gap < WIRE_EDM_MIN_GAP_MM - 1e-6:
                rules.append(
                    _rule_entry(
                        rule_id="DFM-EDM-01",
                        category="tap_arm_floor_gap",
                        severity="prohibited",
                        title="抽头支节至腔体底/顶面慢走丝净距 (≥ 0.40 mm)",
                        location=f"Port {p_num} / R{cav_i + 1} Tap-to-Floor/Ceiling",
                        measured_mm=max(0.0, tap_floor_gap),
                        limit_mm=WIRE_EDM_MIN_GAP_MM,
                        message=(
                            f"Port {p_num} 抽头支节距腔体底/顶面净距仅 {max(0.0, tap_floor_gap):.3f} mm "
                            f"(< 0.40 mm)，慢走丝/立铣无法切出该窄缝。"
                        ),
                        recommendation="调整 port_heights_mm 或 tap_heights_mm 使抽头支节与腔底及腔顶净距均 ≥ 0.40 mm。",
                    )
                )

    # 1f. Wall port dielectric/sleeve to cavity floor/ceiling vertical ligament check
    if params.port_face != "bottom_floor":
        ft_lig = resolve_feedthrough_dims(params)
        r_diel_lig = float(ft_lig["r_diel"])
        r_slv_lig = max(r_diel_lig, float(ft_lig["r_sleeve"]))
        raw_p_lig = params.port_heights_mm if params.port_heights_mm is not None else params.tap_heights_mm
        min_lig_req = 0.12 if is_mmw else 0.35
        worst_lig = min(
            float(raw_p_lig[0]) - r_slv_lig,
            cav_h - float(raw_p_lig[0]) - r_slv_lig,
            float(raw_p_lig[1]) - r_slv_lig,
            cav_h - float(raw_p_lig[1]) - r_slv_lig,
        )
        worst_diel_lig = min(
            float(raw_p_lig[0]) - r_diel_lig,
            cav_h - float(raw_p_lig[0]) - r_diel_lig,
            float(raw_p_lig[1]) - r_diel_lig,
            cav_h - float(raw_p_lig[1]) - r_diel_lig,
        )
        if worst_diel_lig < (0.10 if is_mmw else 0.25) - 1e-6 or worst_lig < min_lig_req - 1e-6:
            edm_gaps.append(max(0.0, worst_lig))
            rules.append(
                _rule_entry(
                    rule_id="DFM-EDM-01",
                    category="port_wall_ligament",
                    severity="prohibited",
                    title="馈通孔/焊套距腔底/腔顶最小壁厚筋检查",
                    location="Port 1 / Port 2 Wall Bore",
                    measured_mm=max(0.0, worst_lig),
                    limit_mm=min_lig_req,
                    message=(
                        f"外壁馈通焊套/介质孔距腔底或腔顶最小剩余筋厚 {max(0.0, worst_lig):.3f} mm "
                        f"(< {min_lig_req:.2f} mm)，存在破壁干涉风险。"
                    ),
                    recommendation="将 port_heights_mm 移向腔高中心或选用更小外径毫米波馈通连接器。",
                )
            )

    # 1g. Folded / Box-Grid / Cul-de-Sac / CT capacitive cross-coupling probe to post/head clearance check
    if (use_folded or use_box_grid or use_cul_de_sac or use_ct) and str(params.cross_coupling_style) == "capacitive_probe":
        pen_map = {
            (min(int(a), int(b)), max(int(a), int(b))): float(p_v)
            for a, b, p_v in getattr(params, "cross_probe_pens_mm", ())
        }
        neg_set_dfm = {
            (min(int(a), int(b)), max(int(a), int(b)))
            for a, b in getattr(params, "negative_cross_pairs", ())
        }
        probe_checks: list[tuple[str, float, float]] = []  # (label, pen_mm, post_span_mm)
        if use_box_grid:
            for ii, jj, _ in params.cross_iris:
                lo_p, hi_p = (int(ii), int(jj)) if int(ii) < int(jj) else (int(jj), int(ii))
                if (lo_p, hi_p) in neg_set_dfm and (hi_p - lo_p) == 2:
                    pen_v = pen_map.get(
                        (lo_p, hi_p),
                        min(3.5, max(0.25 if is_mmw else 1.2, min(0.5 * cav_w - 0.5 * post_x_span - (0.25 if is_mmw else 0.8), 0.28 * cav_w))),
                    )
                    probe_checks.append((f"Box X-Rail Probe M{lo_p + 1},{hi_p + 1}", pen_v, post_x_span))
            for c_idx in range(n // 2):
                rung_pair = (2 * c_idx, 2 * c_idx + 1)
                if rung_pair in neg_set_dfm and float(params.iris_widths_mm[2 * c_idx]) > 1e-6:
                    pen_v = pen_map.get(
                        rung_pair,
                        min(3.5, max(0.25 if is_mmw else 1.2, min(0.5 * cav_w - 0.5 * post_y_span - (0.25 if is_mmw else 0.8), 0.28 * cav_w))),
                    )
                    probe_checks.append((f"Box Y-Rung Probe M{rung_pair[0] + 1},{rung_pair[1] + 1}", pen_v, post_y_span))
        elif use_cul_de_sac or use_ct:
            for ii, jj, cw_v in params.cross_iris:
                lo_p, hi_p = (int(ii), int(jj)) if int(ii) < int(jj) else (int(jj), int(ii))
                if float(cw_v) <= 1e-6:
                    continue
                if neg_set_dfm and (lo_p, hi_p) not in neg_set_dfm:
                    continue
                pen_v = pen_map.get(
                    (lo_p, hi_p),
                    min(3.5, max(0.25 if is_mmw else 1.2, min(0.5 * cav_w - 0.5 * max(post_x_span, post_y_span) - (0.25 if is_mmw else 0.8), 0.28 * cav_w))),
                )
                topo_lbl = "Cul-de-Sac" if use_cul_de_sac else "CT"
                probe_checks.append((f"{topo_lbl} Probe M{lo_p + 1},{hi_p + 1}", pen_v, max(post_x_span, post_y_span)))
        elif params.cross_iris:
            n_cols_f = n // 2
            has_facing_f = any(
                min(int(ii), int(jj)) < n_cols_f - 1 and max(int(ii), int(jj)) == n - 1 - min(int(ii), int(jj))
                for ii, jj, _ in params.cross_iris
            )
            if has_facing_f:
                pen_vals = [float(p_v) for _, _, p_v in params.cross_probe_pens_mm]
                pen_check = (
                    max(pen_vals)
                    if pen_vals
                    else min(3.5, max(0.25 if is_mmw else 1.2, min(0.5 * cav_w - 0.5 * post_y_span - (0.25 if is_mmw else 0.8), 0.28 * cav_w)))
                )
                probe_checks.append(("Folded Capacitive Cross-Probe", pen_check, post_y_span))

        for loc_lbl, pen_check, span_axis in probe_checks:
            probe_gap = 0.5 * cav_w - 0.5 * span_axis - pen_check
            if probe_gap < WIRE_EDM_MIN_GAP_MM - 1e-6:
                edm_gaps.append(max(0.0, probe_gap))
                rules.append(
                    _rule_entry(
                        rule_id="DFM-EDM-01",
                        category="cross_probe_post_gap",
                        severity="prohibited",
                        title="电容飞杆至谐振杆/T型头防碰净距 (≥ 0.40 mm)",
                        location=loc_lbl,
                        measured_mm=max(0.0, probe_gap),
                        limit_mm=WIRE_EDM_MIN_GAP_MM,
                        message=(
                            f"交叉耦合电容飞杆探入深度 ({pen_check:.3f} mm) 距谐振杆外沿净距仅 "
                            f"{probe_gap:.3f} mm (< 0.40 mm)，存在探针碰头短路风险！"
                        ),
                        recommendation="减小 cross_probe_pens_mm 探入深度、减小 top_hat_diameter_mm 或增大腔宽 cavity_width_mm。",
                    )
                )

    # 1h. Reversed-post signed-graph 2-colorability check on 2xM box_grid
    if use_box_grid and str(params.cross_coupling_style) == "reversed_post":
        neg_set_rp = {
            (min(int(a), int(b)), max(int(a), int(b)))
            for a, b in getattr(params, "negative_cross_pairs", ())
        }
        adj_signed: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
        for k_i, iw_k in enumerate(params.iris_widths_mm):
            if float(iw_k) > 1e-6:
                sgn = -1 if (k_i, k_i + 1) in neg_set_rp else 1
                adj_signed[k_i].append((k_i + 1, sgn))
                adj_signed[k_i + 1].append((k_i, sgn))
        for ci_r, cj_r, cw_r in params.cross_iris:
            if float(cw_r) > 1e-6:
                lo_r, hi_r = (int(ci_r), int(cj_r)) if int(ci_r) < int(cj_r) else (int(cj_r), int(ci_r))
                sgn = -1 if (lo_r, hi_r) in neg_set_rp else 1
                adj_signed[lo_r].append((hi_r, sgn))
                adj_signed[hi_r].append((lo_r, sgn))
        color_map: dict[int, int] = {}
        is_two_colorable = True
        for start_node in range(n):
            if start_node in color_map:
                continue
            color_map[start_node] = 0
            q_rp = [start_node]
            while q_rp and is_two_colorable:
                u = q_rp.pop()
                for v, sgn in adj_signed[u]:
                    want_col = color_map[u] if sgn > 0 else (1 - color_map[u])
                    if v not in color_map:
                        color_map[v] = want_col
                        q_rp.append(v)
                    elif color_map[v] != want_col:
                        is_two_colorable = False
                        break
        if not is_two_colorable:
            rules.append(
                _rule_entry(
                    rule_id="DFM-RF-02",
                    category="reversed_post_sign_conflict",
                    severity="advisory",
                    title="盒型耦合图含奇负环：单一反向起杆无法同时满足全部正/负耦合极性",
                    location="Box-Grid Reversed-Post Polarity",
                    measured_mm=0.0,
                    limit_mm=0.0,
                    message=(
                        "当前 2×M 盒型耦合环路包含奇数条负耦合边（产生有限传输零点的必要条件），"
                        "倒置谐振杆会同时翻转相邻正耦合纵窗/横窗极性，导致通带或零点畸变。"
                    ),
                    recommendation="建议将负耦合结构切换为「电容飞杆探针 (capacitive_probe)」以在不翻转相邻正耦合的前提下实现独立负耦合。",
                )
            )

    # ------------------------------------------------------------------
    # 2. DFM-CNC-02: Undercut & Split-Plane Machinability (ZX Side Cover vs XY Top Lid)
    # ------------------------------------------------------------------
    # Folded/CQ filters and same-side combline filters (no inverted posts) use an XY top cover lid (+Z).
    # Inline interdigital filters (inverted_posts non-empty) use a ZX side cover plate (-Y / +Y).
    from bridge_em.geometry_3d import resolve_coax_use_zx_split

    supports_zx_split = resolve_coax_use_zx_split(params, inverted_posts)
    if post_style in ("stepped_sir", "top_hat_disk"):
        y_overhang = max(0.0, 0.5 * (hat_d - rod_d))
        if use_folded or use_box_grid or use_cul_de_sac or use_ct:
            rules.append(
                _rule_entry(
                    rule_id="DFM-CNC-02",
                    category="undercut_check",
                    severity="restricted",
                    title="弯折/CQ 顶盖方案谐振杆倒扣限用检查",
                    location="All Resonator Heads (XY Top-Lid Undercut)",
                    measured_mm=y_overhang,
                    limit_mm=0.0,
                    message=(
                        f"弯折/CQ 拓扑必须采用 XY 面顶盖板三轴立铣开腔，`{post_style}` 头部单边外扩 "
                        f"{y_overhang:.3f} mm 形成底面悬挑倒扣，三轴立铣无法直接一体铣出。"
                    ),
                    recommendation=(
                        "弯折/CQ 腔体若需三轴一体加工建议采用 `straight_rod` / `hollow_post`，"
                        "或采用分体旋装电容盘/底部装配式谐振杆工艺。"
                    ),
                )
            )
        else:
            rules.append(
                _rule_entry(
                    rule_id="DFM-CNC-02",
                    category="undercut_check",
                    severity="restricted",
                    title="四面悬挑阶梯头杆间与抽头区倒扣限用检查",
                    location="All Resonator Heads (4-Sided Overhang)",
                    measured_mm=y_overhang,
                    limit_mm=0.0,
                    message=(
                        f"`{post_style}` 在通道 X 向与横向 Y 向均存在单边 {y_overhang:.3f} mm 悬挑倒扣，"
                        "导致相邻谐振杆间缝隙及端壁抽头区无法单向无夹缝加工。"
                    ),
                    recommendation=(
                        "推荐切换为 `t_shaped_sir` (T字型阶梯柱：头部垂直于通道沿 Y 向展宽 dy=hat_d，沿通道 X 向与杆身等厚 dx=rod_d 无悬挑)，"
                        "通过双道正交慢走丝配合沿 ZX 面分体侧盖板即可无夹缝成型。"
                    ),
                )
            )
    elif (not supports_zx_split) and post_style == "t_shaped_sir" and hat_d > rod_d + 1e-6:
        y_overhang_t = max(0.0, 0.5 * (hat_d - rod_d))
        rules.append(
            _rule_entry(
                rule_id="DFM-CNC-02",
                category="undercut_check",
                severity="restricted",
                title="XY 顶盖三轴立铣与 T 型阶梯头悬挑倒扣检查",
                location="Folded/CQ or Combline Resonator Heads",
                measured_mm=y_overhang_t,
                limit_mm=0.0,
                message=(
                    f"当前结构采用 XY 面顶盖板（{'弯折/CQ 双排' if use_folded else '同侧螺钉梳状拓扑'}），"
                    f"在 XY 顶盖三轴立铣下，`t_shaped_sir` 沿横向 Y 向存在单边 {y_overhang_t:.3f} mm 悬挑倒扣，"
                    "无法单向自顶向下三轴一次立铣成型。"
                ),
                recommendation="XY 顶盖三轴一体立铣建议改用 `straight_rod` / `hollow_post`，或改用分体装夹/交指 ZX 侧盖板慢走丝工艺。",
            )
        )
    else:
        rules.append(
            _rule_entry(
                rule_id="DFM-CNC-02",
                category="undercut_check",
                severity="pass",
                title=(
                    "通道 X 向等厚零悬挑与无盲缝检查"
                    if supports_zx_split
                    else "XY 面顶盖三轴立铣无倒扣检查"
                ),
                location="All Resonators & Tap Shoulders",
                measured_mm=0.0,
                limit_mm=0.0,
                message=(
                    (
                        f"`t_shaped_sir` 头部垂直于通道沿 Y 向展宽 (dy={post_y_span:.3f} mm)、沿通道 X 向与杆身等厚 "
                        f"(dx={post_x_span:.3f} mm，X 向零悬挑)，杆间缝隙与端壁抽头区无倒扣死角，支持双道正交慢走丝 + ZX 面侧盖板工艺。"
                        if post_style == "t_shaped_sir"
                        else f"`{post_style}` 全高无悬挑倒扣 (X/Y 厚 {post_x_span:.3f} mm)，"
                        "完全支持「ZX 面平板侧盖板 + 含谐振杆固定腔体」2.5D 铣削/线切割一体加工。"
                    )
                    if supports_zx_split
                    else f"`{post_style}` 无悬挑倒扣，完全支持「XY 面平板顶盖板 + 三轴立铣一体腔体」加工。"
                ),
                recommendation=(
                    "符合 ZX 面切分与双道慢走丝免盲缝工艺规范。"
                    if supports_zx_split
                    else "符合 XY 面顶盖三轴立铣工艺规范。"
                ),
            )
        )

    # ------------------------------------------------------------------
    # 3. DFM-CNC-03: Slot Aspect Ratio & Corner Fillet Radius
    # ------------------------------------------------------------------
    min_edm_gap = min(edm_gaps) if edm_gaps else cav_w
    aspect_ratio = cav_h / max(min_edm_gap, 1e-3)
    rules.append(
        _rule_entry(
            rule_id="DFM-CNC-03",
            category="slot_aspect_ratio",
            severity="restricted" if aspect_ratio > 5.0 else "pass",
            title="窄槽深宽比检查 (H / min_gap ≤ 5.0)",
            location="Cavity Interior Slots",
            measured_mm=aspect_ratio,
            limit_mm=5.0,
            message=f"腔深与最小净隙深宽比 H/g_min = {aspect_ratio:.2f}:1 (阈值 ≤ 5.0:1)。",
            recommendation=(
                "深宽比 > 5.0 时立铣排屑困难，建议采用沿 Y 向贯穿慢走丝 (Wire-EDM) 成型谐振杆。"
                if aspect_ratio > 5.0
                else "深宽比适中，立铣与慢走丝均可稳定加工。"
            ),
        )
    )

    if params.cross_section == "square":
        corner_r = float(params.cavity_corner_radius_mm)
        if 0.0 < corner_r < 0.20 - 1e-6:
            rules.append(
                _rule_entry(
                    rule_id="DFM-CNC-03",
                    category="corner_fillet_radius",
                    severity="restricted",
                    title="内腔清角半径检查 (R ≥ 0.20 mm)",
                    location="Square Cavity Corners",
                    measured_mm=corner_r,
                    limit_mm=0.20,
                    message=f"内腔清角 R{corner_r:.3f} mm < R0.20 mm，标准微径立铣刀 (<Ø0.40 mm) 易折刀。",
                    recommendation="将 cavity_corner_radius_mm 增大至 ≥ 0.20 mm (推荐 R0.25~R0.50 mm)。",
                )
            )
        elif corner_r <= 1e-6:
            rules.append(
                _rule_entry(
                    rule_id="DFM-CNC-03",
                    category="corner_fillet_radius",
                    severity="advisory",
                    title="内腔直角清根工艺提示",
                    location="Square Cavity Corners",
                    measured_mm=0.0,
                    limit_mm=0.20,
                    message="内腔设为 90° 尖角 (R=0)，三轴立铣需做清根让位或直接给出容差 R 角。",
                    recommendation="若采用立铣开腔建议设置 R ≥ 0.25 mm 内圆角；慢走丝通槽可保持小 R 角。",
                )
            )

    # ------------------------------------------------------------------
    # 4. DFM-SCREW-04: Tuning Screw & Hex Locknut Assembly Margin
    # ------------------------------------------------------------------
    tune_diams = list(resolve_tuning_screw_diameters(params))
    tune_depths = [float(v) for v in params.tuning_screw_depths_mm]
    iris_diams = list(resolve_iris_screw_diameters(params))
    iris_depths = list(resolve_iris_screw_depths(params))

    # 4a. Per-face wall thickness thread engagement on active screw-bearing walls (minimum >= 1.5 * screw_d)
    top_active_ds = [tune_diams[i] for i in range(n) if i not in inverted_posts and tune_depths[i] > 0.005]
    if not is_open_channel:
        top_active_ds.extend(iris_diams[k] for k, d_ir in enumerate(iris_depths) if d_ir > 0.05)
    if str(params.cross_coupling_style) == "coupling_screw_window" and params.cross_iris:
        cross_screw_def_d = (
            float(params.iris_screw_diameter_mm)
            if params.iris_screw_diameter_mm is not None
            else float(params.tuning_screw_diameter_mm)
        )
        for ii, jj, _ in params.cross_iris:
            ci, cj = (int(ii), int(jj)) if int(ii) < int(jj) else (int(jj), int(ii))
            if cj - ci == 1 and 0 <= ci < len(iris_diams):
                top_active_ds.append(iris_diams[ci])
            else:
                top_active_ds.append(cross_screw_def_d)
    bot_active_ds = [tune_diams[i] for i in range(n) if i in inverted_posts and tune_depths[i] > 0.005]

    face_checks: list[tuple[str, float, float, str]] = []
    if top_active_ds:
        top_param_name = "wall_thickness_mm" if supports_zx_split else "cover_thickness_mm"
        face_checks.append(("Top Tuning Wall", t_z_top, max(top_active_ds), top_param_name))
    if bot_active_ds:
        bot_param_name = "port_wall_thickness_mm" if str(params.port_face) == "bottom_floor" else "wall_thickness_mm"
        face_checks.append(("Bottom Tuning Wall", t_z_bot, max(bot_active_ds), bot_param_name))

    if not face_checks:
        rules.append(
            _rule_entry(
                rule_id="DFM-SCREW-04",
                category="screw_thread_engagement",
                severity="pass",
                title="顶/底壁调谐螺钉有效旋合壁厚 (无螺钉免检)",
                location="Top / Bottom Walls",
                measured_mm=min(t_z_top, t_z_bot),
                limit_mm=0.0,
                message="当前未启用主动调谐或耦合螺钉（无孔工艺），免除螺纹有效旋合壁厚约束。",
                recommendation="无调谐螺钉精密成型工艺可直接保持紧凑壁厚。",
            )
        )
    else:
        worst_face_lbl, screw_wall_t, worst_screw_d, fix_param_name = min(
            face_checks, key=lambda item: item[1] / max(item[2], 1e-6)
        )
        req_wall_t = 1.5 * worst_screw_d
        if screw_wall_t < worst_screw_d - 1e-6:
            screw_wall_sev: DfmSeverity = "prohibited"
        elif screw_wall_t < req_wall_t - 1e-6:
            screw_wall_sev = "restricted"
        else:
            screw_wall_sev = "pass"
        rules.append(
            _rule_entry(
                rule_id="DFM-SCREW-04",
                category="screw_thread_engagement",
                severity=screw_wall_sev,
                title="顶/底壁调谐螺钉有效旋合壁厚 (wall_t ≥ 1.5×d)",
                location=worst_face_lbl,
                measured_mm=screw_wall_t,
                limit_mm=req_wall_t,
                message=(
                    f"{worst_face_lbl} 螺钉安装壁厚 {screw_wall_t:.2f} mm，"
                    f"M{worst_screw_d:g} 调谐螺钉要求有效攻丝壁厚 ≥ {req_wall_t:.2f} mm。"
                ),
                recommendation=(
                    f"将 {fix_param_name} 增厚至 ≥ {req_wall_t:.2f} mm 以保证螺纹啮合牙数与防松螺母锁紧力。"
                    if screw_wall_sev != "pass"
                    else "螺钉安装壁厚满足调谐螺钉攻丝及外置六角锁紧螺母装配要求。"
                ),
            )
        )

    # 4b. Post-tip-to-screw gap on active tuning screws
    active_tune_indices = [i for i, d in enumerate(tune_depths) if d > 0.005]
    if active_tune_indices and post_style != "hollow_post":
        min_tip_limit = 0.12 if is_mmw else 0.35
        prohib_tip_limit = 0.08 if is_mmw else 0.20
        worst_tip_gap = math.inf
        worst_tip_cav = "C1"
        for i in active_tune_indices:
            g_tip = cav_h - rod_lens[i] - tune_depths[i]
            if g_tip < worst_tip_gap:
                worst_tip_gap = g_tip
                worst_tip_cav = f"C{i + 1}"
        tip_sev: DfmSeverity = (
            "prohibited"
            if worst_tip_gap < prohib_tip_limit - 1e-6
            else ("restricted" if worst_tip_gap < min_tip_limit - 1e-6 else "pass")
        )
        rules.append(
            _rule_entry(
                rule_id="DFM-SCREW-04",
                category="screw_tip_clearance",
                severity=tip_sev,
                title="调谐螺钉端面至谐振杆顶防打火净隙",
                location=worst_tip_cav,
                measured_mm=worst_tip_gap,
                limit_mm=min_tip_limit,
                message=f"{worst_tip_cav} 螺钉端面距杆顶净隙 {worst_tip_gap:.3f} mm (安全阈值 ≥ {min_tip_limit:.2f} mm)。",
                recommendation=(
                    "减小调谐螺钉旋入深度或略微缩短谐振杆标称长度以预留双向微调行程。"
                    if tip_sev != "pass"
                    else "调谐螺钉端面净隙安全。"
                ),
            )
        )

    # 4c. Adjacent same-face locknut spacing across ALL layouts (2D Euclidean distance; active screws prioritized)
    if n >= 2:
        iris_ts = list(resolve_iris_thicknesses(params))
        if cavity_centers_xy is not None and len(cavity_centers_xy) == n:
            centers_2d = [(float(cx), float(cy)) for cx, cy in cavity_centers_xy]
        elif use_folded and n % 2 == 0:
            n_cols = n // 2
            row_pitch = cav_w + float(params.iris_thickness_mm)
            centers_2d = []
            for idx_c in range(n):
                if idx_c < n_cols:
                    centers_2d.append((idx_c * (cav_w + float(params.iris_thickness_mm)), 0.0))
                else:
                    col_c = (n - 1) - idx_c
                    centers_2d.append((col_c * (cav_w + float(params.iris_thickness_mm)), row_pitch))
        elif use_box_grid and n % 2 == 0:
            col_pitch = cav_w + float(params.iris_thickness_mm)
            row_pitch = cav_w + float(params.iris_thickness_mm)
            centers_2d = [((idx_c // 2) * col_pitch, (idx_c % 2) * row_pitch) for idx_c in range(n)]
        elif use_cul_de_sac or use_ct:
            # Approximate 2D staggered grid pitch for cul-de-sac / CT when explicit centers not passed
            p_2d = cav_w + float(params.iris_thickness_mm)
            centers_2d = [((idx_c // 2) * p_2d, (idx_c % 2) * p_2d) for idx_c in range(n)]
        else:
            pitches = (
                list(params.post_spacings_mm or (cav_w,) * (n - 1))
                if is_open_channel
                else [cav_w + iris_ts[k] for k in range(n - 1)]
            )
            xs = [0.0]
            for p_v in pitches:
                xs.append(xs[-1] + float(p_v))
            centers_2d = [(x_v, 0.0) for x_v in xs]

        # Build active same-face screw list: (label, x, y, screw_d, is_active)
        top_screws: list[tuple[str, float, float, float, bool]] = []
        bot_screws: list[tuple[str, float, float, float, bool]] = []
        for i in range(n):
            cx_i, cy_i = centers_2d[i]
            is_act = tune_depths[i] > 0.005
            entry = (f"C{i + 1}", cx_i, cy_i, tune_diams[i], is_act)
            if i in inverted_posts:
                bot_screws.append(entry)
            else:
                top_screws.append(entry)
        if not is_open_channel:
            for k_ir, d_ir in enumerate(iris_depths):
                if d_ir <= 0.05 or k_ir + 1 >= n:
                    continue
                mx = 0.5 * (centers_2d[k_ir][0] + centers_2d[k_ir + 1][0])
                my = 0.5 * (centers_2d[k_ir][1] + centers_2d[k_ir + 1][1])
                top_screws.append((f"M{k_ir + 1},{k_ir + 2}", mx, my, iris_diams[k_ir], True))

        min_nut_clr = math.inf
        worst_nut_pair = "Top/Bottom Locknuts"
        worst_pair_active = False
        for face_name, sc_list in (("Top", top_screws), ("Bottom", bot_screws)):
            # Prefer checking active screws; if none active on this face, still check nominal layout as advisory
            active_only = [s for s in sc_list if s[4]]
            check_list = active_only if len(active_only) >= 2 else sc_list
            for ia in range(len(check_list)):
                la, xa, ya, da, acta = check_list[ia]
                for ib in range(ia + 1, len(check_list)):
                    lb, xb, yb, db, actb = check_list[ib]
                    dist_ab = math.hypot(xb - xa, yb - ya)
                    clr_ab = dist_ab - 0.825 * (da + db)
                    if clr_ab < min_nut_clr:
                        min_nut_clr = clr_ab
                        worst_nut_pair = f"{face_name} {la}-{lb}"
                        worst_pair_active = bool(acta and actb)
        if math.isfinite(min_nut_clr):
            wrench_min = 0.25 if is_mmw else 0.60
            if min_nut_clr < 0.0:
                nut_sev: DfmSeverity = "prohibited" if worst_pair_active else "restricted"
            elif min_nut_clr < wrench_min:
                nut_sev = "restricted" if worst_pair_active else "advisory"
            else:
                nut_sev = "pass"
            rules.append(
                _rule_entry(
                    rule_id="DFM-SCREW-04",
                    category="locknut_wrench_spacing",
                    severity=nut_sev,
                    title="顶/底面六角防松锁紧螺母外径防干涉裕量",
                    location=worst_nut_pair,
                    measured_mm=min_nut_clr,
                    limit_mm=wrench_min,
                    message=(
                        f"{worst_nut_pair} 同面相邻六角锁紧螺母 2D 净间距 {min_nut_clr:.3f} mm "
                        f"(套筒扳手建议裕量 ≥ {wrench_min:.2f} mm)。"
                    ),
                    recommendation=(
                        "选用更小公制螺纹规格 (如 M0.8/M1.0) 或采用交指正反交替布局使相邻螺钉分置顶/底两面。"
                        if nut_sev != "pass"
                        else "同面锁紧螺母间距宽裕，支持标准套筒锁紧微调。"
                    ),
                )
            )

    # 4d. Top/bottom screw bore edge ligament (minimum metal margin from screw thread OD to cavity wall / cover edge)
    if active_tune_indices:
        min_bore_lig = min(
            0.5 * cav_w - 0.5 * tune_diams[i] for i in active_tune_indices
        )
        bore_lig_limit = 0.40 if is_mmw else 0.80
        if min_bore_lig < (0.20 if is_mmw else 0.45) - 1e-6:
            bore_lig_sev: DfmSeverity = "prohibited"
        elif min_bore_lig < bore_lig_limit - 1e-6:
            bore_lig_sev = "restricted"
        else:
            bore_lig_sev = "pass"
        rules.append(
            _rule_entry(
                rule_id="DFM-SCREW-04",
                category="screw_bore_wall_ligament",
                severity=bore_lig_sev,
                title="调谐螺钉孔至腔壁内缘金属壁厚裕量",
                location="Top/Bottom Tuning Screw Bores",
                measured_mm=min_bore_lig,
                limit_mm=bore_lig_limit,
                message=f"调谐螺钉螺纹外缘距内腔侧壁最小净距 {min_bore_lig:.3f} mm (建议 ≥ {bore_lig_limit:.2f} mm)。",
                recommendation=(
                    "减小调谐螺钉公称直径或增大单腔宽度 cavity_width_mm，避免攻丝破壁或锁紧螺母越出顶盖边缘。"
                    if bore_lig_sev != "pass"
                    else "调谐螺钉孔距腔壁边缘安全裕量充足。"
                ),
            )
        )

    # 5. Phase 1 Top-end localized dielectric ring DFM checks (wall clearance, screw bore, air-gap tolerance)
    if getattr(params, "top_diel_enabled", False):
        from bridge_em.coax_dielectric import resolve_coax_top_dielectric

        td = resolve_coax_top_dielectric(
            params,
            inverted_posts=inverted_posts,
            tuning_screw_diameters_mm=tune_diams,
        )
        radial_wall_mm = 0.5 * (td.od_mm - td.id_mm)
        min_ceramic_wall = 0.30 if is_mmw else 0.60
        wall_sev: DfmSeverity = (
            "restricted" if radial_wall_mm < min_ceramic_wall else "pass"
        )
        rules.append(
            _rule_entry(
                rule_id="DFM-DIEL-01",
                category="ceramic_ring_geometry",
                severity=wall_sev,
                title="陶瓷加载环径向壁厚与腔壁安全间距",
                location="All Cavities (Top Ceramic Ring)",
                measured_mm=radial_wall_mm,
                limit_mm=min_ceramic_wall,
                message=(
                    f"陶瓷环 OD={td.od_mm:.2f} mm / ID={td.id_mm:.2f} mm / t={td.thickness_mm:.2f} mm "
                    f"(径向壁厚 {radial_wall_mm:.2f} mm，距腔壁净距 {td.wall_clearance_mm:.2f} mm)。"
                ),
                recommendation=(
                    "建议陶瓷环径向壁厚 ≥ 0.60 mm（毫米波 ≥ 0.30 mm）以防止精磨与装配脆裂。"
                    if wall_sev != "pass"
                    else "陶瓷环径向壁厚与腔壁间距满足装配可靠性要求。"
                ),
            )
        )

        if active_tune_indices:
            min_sc_rad = td.min_screw_radial_clearance_mm
            sc_rad_limit = 0.15 if is_mmw else 0.30
            sc_sev: DfmSeverity = (
                "prohibited"
                if min_sc_rad < (0.08 if is_mmw else 0.15)
                else ("restricted" if min_sc_rad < sc_rad_limit else "pass")
            )
            rules.append(
                _rule_entry(
                    rule_id="DFM-DIEL-02",
                    category="ceramic_screw_clearance",
                    severity=sc_sev,
                    title="调谐螺钉与陶瓷环内孔径向防干涉裕量",
                    location="Top Ceramic Ring Bore",
                    measured_mm=min_sc_rad,
                    limit_mm=sc_rad_limit,
                    message=(
                        f"陶瓷环内孔 ID={td.id_mm:.2f} mm 相对调谐螺钉的单边径向间隙 {min_sc_rad:.3f} mm "
                        f"(建议 ≥ {sc_rad_limit:.2f} mm)。"
                    ),
                    recommendation=(
                        "增大陶瓷环内径 ID 或改用更小规格调谐螺钉，避免旋入时擦碰或顶裂陶瓷环。"
                        if sc_sev != "pass"
                        else "调谐螺钉可自由穿过陶瓷环中心孔，无机械干涉。"
                    ),
                )
            )

        air_term = td.min_residual_air_gap_mm
        diel_term = td.thickness_mm / max(td.er, 1.0)
        tight_air_lim = 0.15 if is_mmw else 0.30
        if air_term < tight_air_lim - 1e-6:
            gap_sev: DfmSeverity = "restricted"
            gap_lim = tight_air_lim
            gap_rec = (
                f"顶部残余空气隙 {air_term:.3f} mm < {tight_air_lim:.2f} mm，"
                "对 ±0.02 mm 装配/胶层公差高度敏感且存在压碎陶瓷环风险，建议增大腔高或减薄陶瓷环。"
            )
        elif td.er > 1.25 and air_term > 3.0 * diel_term:
            gap_sev = "advisory"
            gap_lim = round(3.0 * diel_term, 3)
            gap_rec = "残余空气隙远大于 t/εr，陶瓷加载缩杆效益被空气隙主导削弱；可适当加厚陶瓷环或缩小顶隙。"
        else:
            gap_sev = "pass"
            gap_lim = tight_air_lim
            gap_rec = "残余空气隙与介质层厚度比例合理。"
        rules.append(
            _rule_entry(
                rule_id="DFM-DIEL-03",
                category="ceramic_air_gap_sensitivity",
                severity=gap_sev,
                title="顶部残余空气隙公差敏感度与装贴间隙校核",
                location="Post Top - Ceramic - Lid Stack",
                measured_mm=air_term,
                limit_mm=gap_lim,
                message=(
                    f"最小顶部残余空气隙 {air_term:.3f} mm（等效介质层厚度 t/εr={diel_term:.3f} mm，εr={td.er:.2f}）。"
                ),
                recommendation=gap_rec,
            )
        )

    prohibited_count = sum(1 for r in rules if r["severity"] == "prohibited")
    restricted_count = sum(1 for r in rules if r["severity"] == "restricted")
    advisory_count = sum(1 for r in rules if r["severity"] == "advisory")

    overall_status: Literal["prohibited", "restricted", "pass"] = (
        "prohibited"
        if prohibited_count > 0
        else ("restricted" if restricted_count > 0 else "pass")
    )

    if supports_zx_split:
        zx_side = "+y" if str(params.port_face) == "side_wall" else "-y"
        zx_plane_lbl = "Y = +W/2" if zx_side == "+y" else "Y = -W/2"
        craft_plan = {
            "split_plane": "ZX",
            "split_side": zx_side,
            "cover_thickness_mm": round(t_cover, 3),
            "resonator_wall_thickness_mm": round(wall_t, 3),
            "side_wall_thickness_mm": round(t_side, 3),
            "port_wall_thickness_mm": round(t_port, 3),
            "cover_component": f"沿 ZX 面切分常规光滑平板侧盖板 (Smooth Flat ZX Side Cover Plate, {zx_plane_lbl} 贴合密封面，厚 {t_cover:.2f} mm，无孔无杆)",
            "body_component": "顶壁、底板、背壁与谐振杆一体成型的固定腔体框 (Fixed Monolithic Resonator Housing Frame)",
            "tuning_mechanism": "顶/底面安装调谐螺钉及六角防松锁紧螺母微调 (Top/Bottom Tuning Screws + Hex Locknuts)",
            "primary_process": (
                "直条单排结构采用固定腔体侧数控开腔 + 双道正交慢走丝线切割 (X 向走 YZ 面 T 字轮廓 + Y 向切杆间直槽，最小净隙 ≥ 0.40 mm) "
                "成型垂直于通道展宽的 T 字型阶梯谐振杆 (`dx = rod_d, dy = hat_d`，杆间与端壁抽头区零悬挑无夹缝)；"
                "常规光滑侧盖板沿 ZX 面直接螺钉密封装配。"
            ),
            "summary_zh": "直条单排结构谐振杆与腔体外框一体固定，沿 ZX 面切分在谐振杆侧面配常规光滑平板侧盖板，顶/底面安装调谐螺钉及锁紧螺母微调。",
        }
    elif use_folded:
        craft_plan = {
            "split_plane": "XY",
            "split_side": "+z",
            "cover_thickness_mm": round(t_cover, 3),
            "resonator_wall_thickness_mm": round(wall_t, 3),
            "side_wall_thickness_mm": round(t_side, 3),
            "port_wall_thickness_mm": round(t_port, 3),
            "cover_component": f"沿 XY 面切分平板顶盖板 (Flat XY Top Lid, Z = cav_h 贴合密封面，厚 {t_cover:.2f} mm；弯折/CQ 不可沿 ZX 面开盖)",
            "body_component": "三轴数控一体铣削弯折/CQ 腔体底壳（含双排拐弯谐振杆与通高耦合窗）",
            "tuning_mechanism": "顶盖面安装调谐螺钉、耦合螺钉及六角防松锁紧螺母微调 (Top-Lid Screws + Hex Locknuts)",
            "primary_process": (
                "弯折/CQ 双排结构采用 XY 面顶盖板方案：底壳由三轴立铣自顶向下开腔成型（无通孔侧向遮挡），"
                "顶盖板沿 XY 面精密螺钉密封装配并攻丝安装调谐/耦合螺钉与锁紧螺母。"
            ),
            "summary_zh": "弯折/CQ 结构存在拐弯双排腔体，只能沿 XY 面切分做顶盖板，腔体底壳三轴立铣一体成型，顶盖上螺钉螺母调谐。",
        }
    else:
        craft_plan = {
            "split_plane": "XY",
            "split_side": "+z",
            "cover_thickness_mm": round(t_cover, 3),
            "resonator_wall_thickness_mm": round(wall_t, 3),
            "side_wall_thickness_mm": round(t_side, 3),
            "port_wall_thickness_mm": round(t_port, 3),
            "cover_component": f"沿 XY 面切分平板顶盖板 (Flat XY Top Lid, Z = cav_h 贴合密封面，厚 {t_cover:.2f} mm)",
            "body_component": "三轴数控一体铣削直条隔墙腔体底壳（含谐振杆与通高耦合窗）",
            "tuning_mechanism": "顶盖面安装调谐螺钉、耦合螺钉及六角防松锁紧螺母微调 (Top-Lid Screws + Hex Locknuts)",
            "primary_process": (
                "直条隔墙梳状结构默认采用 XY 面顶盖三轴立铣一体开腔；若切换为 `t_shaped_sir` 或 `open_channel` 交指贯通结构，"
                "可改为 ZX 面切分侧盖板 + Y 向慢走丝一次成型。"
            ),
            "summary_zh": "直条隔墙结构采用 XY 面顶盖板 + 三轴立铣固定腔体，顶盖上螺钉螺母调谐（切换 T-SIR/贯通交指可改用 ZX 面侧盖板）。",
        }

    violations = [r for r in rules if r["severity"] in ("prohibited", "restricted", "advisory")]

    return {
        "status": overall_status,
        "prohibited_count": prohibited_count,
        "restricted_count": restricted_count,
        "advisory_count": advisory_count,
        "wire_edm_limit_mm": WIRE_EDM_MIN_GAP_MM,
        "min_edm_gap_mm": round(min(edm_gaps), 4) if edm_gaps else round(cav_w, 4),
        "craft_plan": craft_plan,
        "rules": rules,
        "violations": violations,
    }


def render_dfm_markdown_section(dfm_report: dict[str, Any]) -> list[str]:
    """Render structured Markdown workshop section for BOM export."""
    craft = dfm_report["craft_plan"]
    status_badge = {
        "pass": "PASS (0 禁用 / 0 限用)",
        "restricted": f"RESTRICTED (0 禁用 / {dfm_report['restricted_count']} 限用)",
        "prohibited": f"PROHIBITED ({dfm_report['prohibited_count']} 项禁用超限!)",
    }.get(str(dfm_report["status"]), str(dfm_report["status"]).upper())
    sev_label = {
        "prohibited": "禁用 (PROHIBITED)",
        "restricted": "限用 (RESTRICTED)",
        "advisory": "建议 (ADVISORY)",
        "pass": "通过 (PASS)",
    }

    is_zx = str(craft.get("split_plane", "ZX")).upper() == "ZX"
    sec_title = (
        "## DFM 禁限用工艺审查与 ZX 面切分加工规范"
        if is_zx
        else "## DFM 禁限用工艺审查与 XY 面顶盖板加工规范"
    )
    cover_label = "侧向盖板件" if is_zx else "顶盖板件"
    lines = [
        "",
        sec_title,
        f"- **审查总评**: `{status_badge}` · 全局最小线切割净隙 `min_edm_gap = {dfm_report['min_edm_gap_mm']:.3f} mm` (禁用红线 `< {dfm_report['wire_edm_limit_mm']:.2f} mm`)",
        f"- **分体式结构方案 (`split_plane = {craft['split_plane']}`)**: {craft['summary_zh']}",
        f"  - **固定腔体件**: {craft['body_component']}",
        f"  - **{cover_label}**: {craft['cover_component']}",
        f"  - **微调锁紧机构**: {craft['tuning_mechanism']}",
        f"  - **核心成型工艺**: {craft['primary_process']}",
        "",
        "| 规则编号 | 等级 | 审查项目 | 位置 | 实测值 | 工艺红线/阈值 | 审查结论与整改建议 |",
        "|:---:|:---:|:---|:---|---:|---:|:---|",
    ]
    for r in dfm_report["rules"]:
        m_str = f"{r['measured_mm']:.3f}" if r["measured_mm"] is not None else "-"
        l_str = f"{r['limit_mm']:.2f}" if r["limit_mm"] is not None else "-"
        note = r["message"] if r["severity"] == "pass" else f"{r['message']} 建议：{r['recommendation']}"
        sev_str = sev_label.get(r["severity"], str(r["severity"]).upper())
        lines.append(
            f"| {r['rule_id']} | {sev_str} | {r['title']} | {r['location']} | {m_str} | {l_str} | {note} |"
        )
    return lines
