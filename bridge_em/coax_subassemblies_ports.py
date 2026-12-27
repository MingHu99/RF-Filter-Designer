"""Coaxial feedthroughs, tap brackets, coupling loops, and probes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from bridge_em.coax_params import (
    _clamp,
    CoaxialCavity3DParams,
    _CoaxialPalette,
    _resolve_top_hat_thickness,
    _resolve_sir_upper_height,
    _post_radius_at_z,
    _post_max_radius,
    resolve_feedthrough_dims,
    resolve_housing_wall_thicknesses,
)
from bridge_em.coax_subassemblies_panels import _hex_polygon_xy
from bridge_em.primitives_3d import (
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    AxisName,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    OrientedPrismPrimitive3D,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    SolidPrimitive3D,
    _make_part,
)


def _clamp_wall_port_z(port_z: float, cavity_h: float, r_hole: float) -> float:
    """Clamp wall feedthrough height inside safe vertical margins."""
    margin = max(0.15, r_hole + 0.12) if cavity_h < 5.0 else max(0.5, r_hole + 0.35)
    if cavity_h <= 2.0 * margin:
        return 0.5 * cavity_h
    return _clamp(port_z, margin, cavity_h - margin)


def _coaxial_port_teflon_radius(
    *,
    cavity_w: float,
    rod_r: float,
    corridor: float,
    cavity_h: float,
    tap_z: float,
    port_z: float,
) -> tuple[float, float, float]:
    """Compute coordinated (pin_r, teflon_r, barrel_r) for coaxial SMA feedthroughs."""
    barrel_r = min(3.15, 0.18 * cavity_w)
    pin_r = max(
        0.08,
        min(
            0.65,
            0.35 * rod_r,
            0.22 * max(0.4, corridor),
            0.75 * min(port_z, tap_z),
            0.75 * max(0.12, cavity_h - max(port_z, tap_z)),
        ),
    )
    teflon_r = max(pin_r * 1.45, min(2.0, barrel_r * 0.64, 0.16 * cavity_w))
    return pin_r, teflon_r, barrel_r


def _floor_port_offset(
    *,
    params: CoaxialCavity3DParams,
    rod_len: float,
    teflon_r: float,
    post_inverted: bool = False,
) -> float:
    """Compute radial distance from cavity center to bottom-floor SMA feedthrough."""
    R = 0.5 * params.cavity_width_mm
    r_rod = 0.5 * params.rod_diameter_mm
    r_max_post = _post_max_radius(params, axis="x")
    hi = max(r_rod + 0.65, R - teflon_r - 0.35)
    if params.tap_style == "inductive_loop":
        lo_loop = (r_max_post if post_inverted else r_rod) + teflon_r + 0.45
        return _clamp(R - teflon_r - 0.45, min(hi, lo_loop), hi)
    if params.tap_style == "capacitive_probe":
        probe_dist = _clamp(params.tap_heights_mm[0], 0.8, max(0.8, rod_len - 0.3))
        r_t = _post_radius_at_z(params, rod_len, probe_dist)
        if post_inverted:
            r_t = max(r_t, r_max_post)
        target = max(r_t + params.probe_gap_mm + 1.1, r_rod + 0.65 * (R - r_rod))
        return _clamp(target, r_rod + teflon_r + 0.35, hi)
    # direct_tap
    lo = max(r_rod + teflon_r + 0.35, min(hi, r_max_post + 0.55))
    return _clamp(0.58 * (R + lo), lo, hi)


def _resolve_wall_tap_bracket_clearance(
    params: CoaxialCavity3DParams,
    rod_len: float,
    tap_z: float,
    post_inverted: bool,
    *,
    wall_dist_mm: float | None = None,
    outward_axis: AxisName = "x",
) -> tuple[float, float]:
    """Single-source-of-truth wall clearance & bracket outer u_arm_end (accounts for direct_tap & inductive_loop)."""
    R = float(wall_dist_mm) if wall_dist_mm is not None else 0.5 * params.cavity_width_mm
    h = params.cavity_height_mm
    is_mmwave = params.cavity_width_mm < 5.0 or h < 5.0
    arm_min = 0.15 if is_mmwave else 0.4
    g_min = 0.15 if is_mmwave else 0.5
    if params.tap_style == "inductive_loop":
        t_arm = _clamp(params.tap_arm_thickness_mm, arm_min, max(arm_min, min(0.35 * h, 4.0)))
        r_post_clear = (
            _post_max_radius(params, axis=outward_axis)
            if post_inverted
            else 0.5 * params.rod_diameter_mm
        ) + (0.15 if is_mmwave else 0.45)
        avail_rad = max(0.35 if is_mmwave else 1.1, R - r_post_clear)
        max_safe_g_wall = max(g_min, avail_rad - max(0.25 if is_mmwave else 0.6, t_arm + 0.10))
        g_wall = _clamp(params.tap_wall_clearance_mm, g_min, max_safe_g_wall)
        u_arm_end = max(r_post_clear + (0.20 if is_mmwave else 0.6), R - g_wall)
        eff_clear = max(0.0, R - u_arm_end)
        return eff_clear, u_arm_end

    t_arm = _clamp(
        params.tap_arm_thickness_mm,
        arm_min,
        max(arm_min, min(0.45 * h, rod_len - (0.15 if rod_len < 2.5 else 0.4))),
    )
    z_clr = 0.10 if h < 5.0 else 0.25
    if post_inverted:
        z_lo_arm = max(0.5 * t_arm + z_clr, h - rod_len + 0.5 * t_arm + z_clr)
        z_hi_arm = h - 0.5 * t_arm - z_clr
    else:
        z_lo_arm = 0.5 * t_arm + z_clr
        z_hi_arm = rod_len - 0.5 * t_arm - z_clr
    tap_z_eff = _clamp(tap_z, min(z_lo_arm, z_hi_arm), max(z_lo_arm, z_hi_arm))
    r_target = _post_radius_at_z(
        params,
        rod_len,
        (h - tap_z_eff) if post_inverted else tap_z_eff,
        axis=outward_axis,
    )
    if params.post_style == "t_shaped_sir":
        r_ref = _post_max_radius(params, axis=outward_axis)
        min_sh = 0.12 if is_mmwave else 0.35
        max_safe_g_wall = max(g_min, R - r_ref - min_sh)
        g_wall = _clamp(params.tap_wall_clearance_mm, g_min, max_safe_g_wall)
        u_arm_end = max(r_ref + min_sh, R - g_wall)
    else:
        max_safe_g_wall = max(g_min, R - r_target - (0.18 if is_mmwave else 0.55))
        g_wall = _clamp(params.tap_wall_clearance_mm, g_min, max_safe_g_wall)
        u_arm_end = max(r_target + (0.15 if is_mmwave else 0.45), R - g_wall)
    eff_clear = max(0.0, R - u_arm_end)
    return eff_clear, u_arm_end


def _append_coaxial_port_assembly(
    *,
    parts: list[PartMesh3D],
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    port_index: int,
    part_prefix: str,
    mount_kind: Literal["wall", "floor"],
    outward_dir: Literal["-x", "+x", "-y", "+y"],
    cx_cav: float,
    cy_cav: float,
    rod_len: float,
    tap_z: float,
    port_z: float,
    post_inverted: bool = False,
    raw_tap_h: float | None = None,
    wall_dist_mm: float | None = None,
    port_wall_thickness_override_mm: float | None = None,
) -> None:
    """Append full-fidelity 50-ohm glass-bead/PTFE feedthrough + sleeve + internal feed."""
    w = params.cavity_width_mm
    h = params.cavity_height_mm
    walls = resolve_housing_wall_thicknesses(params)
    t_w = (
        float(port_wall_thickness_override_mm)
        if port_wall_thickness_override_mm is not None
        else walls["t_port"]
    )
    t_z_bot = walls["t_z_bot"]
    t_z_top = walls["t_z_top"]
    R = float(wall_dist_mm) if wall_dist_mm is not None else 0.5 * w
    r_rod = 0.5 * params.rod_diameter_mm
    horiz_axis: AxisName = "x" if outward_dir in ("-x", "+x") else "y"
    r_max_post = _post_max_radius(params, axis=horiz_axis)

    ft = resolve_feedthrough_dims(params)
    pin_r = float(ft["r_pin"])
    r_diel = float(ft["r_diel"])
    r_sleeve = float(ft["r_sleeve"])
    pin_in_mm = float(ft["pin_in_mm"])
    diel_kind = str(ft["dielectric_kind"])
    has_metal_sleeve = r_sleeve > r_diel + 0.05
    r_hole = max(r_diel, r_sleeve)

    if mount_kind == "wall":
        port_z = _clamp_wall_port_z(port_z, h, r_hole)

    bead_only = params.feedthrough_preset in ("conn_185_ptfe_030", "bead_020_mmwave")
    diel_hole_r = min(r_diel - 0.04, pin_r)
    sma_len = 0.0 if bead_only else 6.0
    barrel_r = max(r_hole + 0.35, min(3.15, 0.18 * w))
    flange_half = min(max(r_hole + 0.9, 4.5), max(r_hole + 0.65, 0.24 * w))
    flange_t = min(1.4, 0.44 * t_w)
    hex_len = min(1.6, 0.27 * sma_len)
    hex_r = min(max(barrel_r * 1.18, 4.1), max(barrel_r * 1.18, 0.22 * w))
    barrel_len = max(1.2, sma_len - flange_t - hex_len)
    diel_len = t_w if (bead_only or diel_kind != "ptfe") else (t_w + 0.65 * sma_len)

    dir_sign = -1.0 if outward_dir in ("-x", "-y") else 1.0

    def _radial_span_to_world(u_a: float, u_b: float) -> tuple[float, float]:
        c0 = (cx_cav if horiz_axis == "x" else cy_cav) + dir_sign * u_a
        c1 = (cx_cav if horiz_axis == "x" else cy_cav) + dir_sign * u_b
        return (min(c0, c1), max(c0, c1))

    def _box_horiz(
        u_a: float,
        u_b: float,
        half_lat: float,
        z_a: float,
        z_b: float,
        *,
        dxf_layer: str = "RESONATORS",
        dxf_emit: bool = True,
    ) -> BoxPrimitive3D:
        s0, s1 = _radial_span_to_world(u_a, u_b)
        if horiz_axis == "x":
            return BoxPrimitive3D(
                s0,
                cy_cav - half_lat,
                z_a,
                s1,
                cy_cav + half_lat,
                z_b,
                dxf_layer=dxf_layer,
                dxf_emit=dxf_emit,
            )
        return BoxPrimitive3D(
            cx_cav - half_lat,
            s0,
            z_a,
            cx_cav + half_lat,
            s1,
            z_b,
            dxf_layer=dxf_layer,
            dxf_emit=dxf_emit,
        )

    def _cyl_horiz(
        u_a: float,
        u_b: float,
        z_c: float,
        rad: float,
        *,
        segs: int = 16,
        dxf_emit: bool = True,
    ) -> CylinderPrimitive3D:
        s0, s1 = _radial_span_to_world(u_a, u_b)
        if horiz_axis == "x":
            return CylinderPrimitive3D(
                center_start=(s0, cy_cav, z_c),
                axis="x",
                length=max(0.05, s1 - s0),
                radius=rad,
                segments=segs,
                dxf_layer="PORTS",
                dxf_emit=dxf_emit,
            )
        return CylinderPrimitive3D(
            center_start=(cx_cav, s0, z_c),
            axis="y",
            length=max(0.05, s1 - s0),
            radius=rad,
            segments=segs,
            dxf_layer="PORTS",
            dxf_emit=dxf_emit,
        )

    def _ann_horiz(
        u_a: float,
        u_b: float,
        z_c: float,
        r_in: float,
        r_out: float,
        *,
        dxf_emit: bool = False,
    ) -> AnnularCylinderPrimitive3D:
        s0, s1 = _radial_span_to_world(u_a, u_b)
        start = (s0, cy_cav, z_c) if horiz_axis == "x" else (cx_cav, s0, z_c)
        return AnnularCylinderPrimitive3D(
            center_start=start,
            axis=horiz_axis,
            length=max(0.05, s1 - s0),
            r_inner=r_in,
            r_outer=r_out,
            segments=16,
            dxf_layer="PORTS",
            dxf_emit=dxf_emit,
        )

    def _point_at_u(u_val: float) -> tuple[float, float]:
        if horiz_axis == "x":
            return (cx_cav + dir_sign * u_val, cy_cav)
        return (cx_cav, cy_cav + dir_sign * u_val)

    def _strap_prism_uz(
        pts_uz: Sequence[tuple[float, float]], half_lat: float
    ) -> OrientedPrismPrimitive3D:
        """Build a monolithic copper strap in radial-vertical (u, z) extruded across lateral half_lat."""
        if horiz_axis == "x":
            pts_zx = [(z_v, cx_cav + dir_sign * u_v) for u_v, z_v in pts_uz]
            return OrientedPrismPrimitive3D(
                origin=(0.0, 0.0, 0.0),
                axis="y",
                points_uv=tuple(pts_zx),
                w_min=cy_cav - half_lat,
                w_max=cy_cav + half_lat,
                dxf_layer="PORTS",
                dxf_emit=True,
            )
        pts_yz = [(cy_cav + dir_sign * u_v, z_v) for u_v, z_v in pts_uz]
        return OrientedPrismPrimitive3D(
            origin=(0.0, 0.0, 0.0),
            axis="x",
            points_uv=tuple(pts_yz),
            w_min=cx_cav - half_lat,
            w_max=cx_cav + half_lat,
            dxf_layer="PORTS",
            dxf_emit=True,
        )

    # 1. External SMA Bulkhead Hardware + Sintered Glass Bead / PTFE + Kovar Welding Sleeve
    u_floor = _floor_port_offset(
        params=params, rod_len=rod_len, teflon_r=r_hole, post_inverted=post_inverted
    )
    sleeve_prim: SolidPrimitive3D | None = None
    if mount_kind == "wall":
        f0, f1 = _radial_span_to_world(R + t_w, R + t_w + flange_t)
        hx0, hx1 = _radial_span_to_world(R + t_w + flange_t, R + t_w + flange_t + hex_len)
        flange_z0 = max(-t_z_bot, port_z - flange_half)
        flange_z1 = min(h + t_z_top, port_z + flange_half)
        if horiz_axis == "x":
            flange_box = BoxPrimitive3D(
                f0,
                cy_cav - flange_half,
                flange_z0,
                f1,
                cy_cav + flange_half,
                flange_z1,
                dxf_layer="PORTS",
            )
            hex_prim: SolidPrimitive3D = OrientedPrismPrimitive3D(
                origin=(0.0, cy_cav, port_z),
                axis="x",
                points_uv=_hex_polygon_xy(0.0, 0.0, hex_r),
                w_min=hx0,
                w_max=hx1,
                dxf_layer="PORTS",
                dxf_emit=False,
            )
        else:
            flange_box = BoxPrimitive3D(
                cx_cav - flange_half,
                f0,
                flange_z0,
                cx_cav + flange_half,
                f1,
                flange_z1,
                dxf_layer="PORTS",
            )
            hex_prim = OrientedPrismPrimitive3D(
                origin=(cx_cav, 0.0, port_z),
                axis="y",
                points_uv=_hex_polygon_xy(0.0, 0.0, hex_r),
                w_min=hx0,
                w_max=hx1,
                dxf_layer="PORTS",
                dxf_emit=False,
            )
        barrel_prim = _cyl_horiz(
            R + t_w + flange_t + hex_len,
            R + t_w + sma_len,
            port_z,
            barrel_r,
            segs=16,
            dxf_emit=True,
        )
        diel_prim: SolidPrimitive3D = _ann_horiz(
            R, R + diel_len, port_z, diel_hole_r, r_diel, dxf_emit=False
        )
        if has_metal_sleeve:
            sleeve_prim = _ann_horiz(R, R + t_w, port_z, r_diel, r_sleeve, dxf_emit=True)
        mount_desc = f"({outward_dir.upper()} wall, z={port_z:.2f} mm)"
    else:
        fx, fy = _point_at_u(u_floor)
        flange_box = BoxPrimitive3D(
            fx - flange_half,
            fy - flange_half,
            -t_w - flange_t,
            fx + flange_half,
            fy + flange_half,
            -t_w,
            dxf_layer="PORTS",
        )
        hex_prim = PolygonPrismPrimitive3D(
            points_xy=_hex_polygon_xy(fx, fy, hex_r),
            z_min=-t_w - flange_t - hex_len,
            z_max=-t_w - flange_t,
            dxf_layer="PORTS",
            dxf_emit=False,
        )
        barrel_prim = CylinderPrimitive3D(
            center_start=(fx, fy, -t_w - sma_len),
            axis="z",
            length=barrel_len,
            radius=barrel_r,
            segments=16,
            dxf_layer="PORTS",
            dxf_emit=True,
        )
        diel_prim = AnnularCylinderPrimitive3D(
            center_start=(fx, fy, -diel_len),
            axis="z",
            length=diel_len,
            r_inner=diel_hole_r,
            r_outer=r_diel,
            segments=16,
            dxf_layer="PORTS",
            dxf_emit=True,
        )
        if has_metal_sleeve:
            sleeve_prim = AnnularCylinderPrimitive3D(
                center_start=(fx, fy, -t_w),
                axis="z",
                length=t_w,
                r_inner=r_diel,
                r_outer=r_sleeve,
                segments=16,
                dxf_layer="PORTS",
                dxf_emit=True,
            )
        mount_desc = f"(bottom floor, r={u_floor:.2f} mm)"

    if not bead_only:
        parts.append(
            _make_part(
                part_id=f"{part_prefix}_flange",
                name=f"Port {port_index} SMA Bulkhead Flange {mount_desc}",
                category="port",
                material="brass_gold",
                color="#d4a017",
                primitives=[flange_box],
            )
        )
        parts.append(
            _make_part(
                part_id=f"{part_prefix}_hex_nut",
                name=f"Port {port_index} SMA Hex Locknut",
                category="port",
                material="brass_gold",
                color="#ca8a04",
                primitives=[hex_prim],
            )
        )
        parts.append(
            _make_part(
                part_id=f"{part_prefix}_barrel",
                name=f"Port {port_index} SMA Coaxial Barrel",
                category="port",
                material="brass_gold",
                color="#fbbf24",
                primitives=[barrel_prim],
            )
        )
    if sleeve_prim is not None:
        parts.append(
            _make_part(
                part_id=f"{part_prefix}_sleeve",
                name=(
                    f"Port {port_index} Hermetic Kovar/Gold Feedthrough Sleeve "
                    f"(OD={2.0 * r_sleeve:.2f} mm) {mount_desc}"
                ),
                category="port",
                material="kovar_gold",
                color="#e2e8f0",
                primitives=[sleeve_prim],
            )
        )

    is_glass = diel_kind != "ptfe"
    parts.append(
        _make_part(
            part_id=f"{part_prefix}_diel",
            name=(
                f"Port {port_index} {'Sintered Glass Bead' if is_glass else 'PTFE'} Dielectric "
                f"(OD={2.0 * r_diel:.2f} mm, Z0={float(ft['z0_ohm']):.1f} ohm) {mount_desc}"
            ),
            category="port",
            material="glass_bead" if is_glass else "ptfe_teflon",
            color="#bae6fd" if is_glass else "#f8fafc",
            opacity=0.78 if is_glass else 1.0,
            primitives=[diel_prim],
        )
    )

    # 2. Internal Feed Conductor Structure (direct_tap | capacitive_probe | inductive_loop)
    if params.tap_style == "direct_tap":
        if params.tap_connection_style == "integral_arm":
            arm_min = 0.15 if (w < 5.0 or h < 5.0) else 0.4
            z_clr_arm = 0.10 if h < 5.0 else 0.25
            w_arm = _clamp(params.tap_arm_width_mm, arm_min, max(arm_min, w - (0.4 if w < 5.0 else 1.2)))
            t_arm = _clamp(
                params.tap_arm_thickness_mm,
                arm_min,
                max(arm_min, min(0.45 * h, rod_len - (0.15 if rod_len < 2.5 else 0.4))),
            )
            half_w_arm = 0.5 * w_arm
            if post_inverted:
                z_lo_arm = max(0.5 * t_arm + z_clr_arm, h - rod_len + 0.5 * t_arm + z_clr_arm)
                z_hi_arm = h - 0.5 * t_arm - z_clr_arm
            else:
                z_lo_arm = 0.5 * t_arm + z_clr_arm
                z_hi_arm = rod_len - 0.5 * t_arm - z_clr_arm
            tap_z_eff = _clamp(tap_z, min(z_lo_arm, z_hi_arm), max(z_lo_arm, z_hi_arm))
            r_target = _post_radius_at_z(
                params,
                rod_len,
                (h - tap_z_eff) if post_inverted else tap_z_eff,
                axis=horiz_axis,
            )

            def _make_tap_arm_root_prim(
                u_outer: float,
                z_a: float,
                z_b: float,
                *,
                u_inner: float | None = None,
                half_lat_override: float | None = None,
            ) -> SolidPrimitive3D:
                """Build a solid arm root that shares an exact finite face with square OR circular posts."""
                r_in = r_target if u_inner is None else u_inner
                lat_h = half_w_arm if half_lat_override is None else half_lat_override
                if (
                    params.post_cross_section != "circular"
                    or params.post_style == "t_shaped_sir"
                    or r_in <= 0.1
                ):
                    return _box_horiz(
                        r_in,
                        u_outer,
                        lat_h,
                        z_a,
                        z_b,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    )
                eff_half_w = min(lat_h, 0.96 * r_in)
                return ArcRootArmPrimitive3D(
                    cx=cx_cav,
                    cy=cy_cav,
                    r_post=r_in,
                    u_outer=u_outer,
                    half_width=eff_half_w,
                    z_min=z_a,
                    z_max=z_b,
                    outward_dir=outward_dir,
                    post_segments=20,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                )

            if mount_kind == "wall":
                _g_wall, u_arm_end = _resolve_wall_tap_bracket_clearance(
                    params,
                    rod_len,
                    tap_z,
                    post_inverted,
                    wall_dist_mm=R,
                    outward_axis=horiz_axis,
                )
                u_root_0 = r_target

                # V5.1 Z-Shaped Suspended Rigid Tap Bracket + Crevice-Free Monolithic Tap Shoulder:
                # Eliminates <0.40 mm dead-end vertical/under-head crevices on overhanging SIR/top-hat posts,
                # while keeping macro non-overhanging cavities as clean RF-isolated 3-piece Z-brackets.
                is_mmw_tap = w < 5.0 or h < 5.0
                z_clr_sh = 0.10 if is_mmw_tap else 0.25
                avail_span = max(0.2, u_arm_end - u_root_0)
                has_head_overhang = (
                    params.post_style in ("top_hat_disk", "stepped_sir")
                    or (params.post_style == "t_shaped_sir" and horiz_axis == "y")
                ) and (r_max_post > r_rod + 1e-4)

                # Clamp effective vertical Z-arm thickness on compact macro cavities so legacy S-band
                # t_arm (e.g. 1.8 mm) never vertically merges the root arm and landing shelf into a solid block.
                t_arm_z = t_arm
                z_shelf_top_est = _clamp(port_z - pin_r, z_clr_sh + 0.15, max(z_clr_sh + 0.15, h - z_clr_sh))
                if not is_mmw_tap:
                    t_cap_floor = 2.0 * max(0.0, tap_z_eff - z_clr_sh)
                    t_cap_span = 0.48 * avail_span
                    t_cap = min(t_cap_floor, t_cap_span)
                    if abs(z_shelf_top_est - tap_z_eff) > 0.18:
                        if z_shelf_top_est >= tap_z_eff:
                            t_cap_z = (z_shelf_top_est - tap_z_eff - 0.40) / 1.5
                        else:
                            t_cap_z = 2.0 * (tap_z_eff - z_shelf_top_est - 2.0 * pin_r - 0.40)
                        t_cap = min(t_cap, t_cap_z)
                    t_arm_z = min(t_arm, max(0.42, t_cap))

                z_root_0 = _clamp(tap_z_eff - 0.5 * t_arm_z, z_clr_sh, max(z_clr_sh, h - t_arm_z - z_clr_sh))
                z_root_1 = z_root_0 + t_arm_z
                z_shelf_1 = _clamp(port_z - pin_r, t_arm_z + z_clr_sh, max(t_arm_z + z_clr_sh, h - z_clr_sh))
                z_shelf_0 = z_shelf_1 - t_arm_z
                coplanar_pin = abs(z_shelf_1 - z_root_1) <= 0.08

                use_crevice_free_shoulder = False
                h_stem_ov = rod_len
                riser_t_cand = min(
                    t_arm_z,
                    max(0.18 if is_mmw_tap else 0.38, 0.34 * avail_span),
                )
                bend_clr = 0.12 if is_mmw_tap else 0.25
                pad_min = (
                    0.12
                    if is_mmw_tap
                    else (
                        min(0.35, max(0.20, avail_span - riser_t_cand - 0.42))
                        if z_shelf_top_est < tap_z_eff
                        else 0.20
                    )
                )
                u_bend_centered = 0.5 * (u_root_0 + u_arm_end) - 0.5 * riser_t_cand
                u_bend_max = max(u_root_0 + bend_clr, u_arm_end - riser_t_cand - pad_min)
                if not is_mmw_tap and not has_head_overhang:
                    # Bias Z-riser outward toward the port wall when compact cavities have tight span,
                    # preserving a >=0.44 mm EDM-clean air gap to the resonator post (prevents post shorting!).
                    u_bend_0_cand = _clamp(
                        max(u_bend_centered, u_root_0 + 0.44),
                        u_root_0 + bend_clr,
                        u_bend_max,
                    )
                else:
                    u_bend_0_cand = _clamp(
                        u_bend_centered,
                        u_root_0 + bend_clr,
                        max(u_root_0 + bend_clr, u_arm_end - riser_t_cand - bend_clr),
                    )
                if not coplanar_pin:
                    if post_inverted:
                        can_seat_pin = (port_z + pin_r) >= (h - rod_len) - 1e-4 and (
                            port_z + pin_r + t_arm
                        ) <= h - z_clr_sh
                    else:
                        can_seat_pin = (port_z - pin_r) <= rod_len + 1e-4
                    crevice_stem = u_bend_0_cand - u_root_0
                    if has_head_overhang:
                        h_head_ov = (
                            _resolve_top_hat_thickness(params, rod_len)
                            if params.post_style == "top_hat_disk"
                            else _resolve_sir_upper_height(params, rod_len)
                        )
                        h_stem_ov = round(max(0.12 if rod_len < 2.5 else 0.5, rod_len - h_head_ov), 6)
                        z_riser_0_cand = min(z_root_0, z_shelf_0)
                        z_riser_1_cand = max(z_root_1, z_shelf_1)
                        if post_inverted:
                            z_step_inv_ov = h - h_stem_ov
                            enters_head = z_riser_0_cand < z_step_inv_ov + 0.05
                            pocket_z = z_root_0 - z_step_inv_ov
                        else:
                            enters_head = z_riser_1_cand > h_stem_ov - 0.05
                            pocket_z = h_stem_ov - z_root_1
                        crevice_head = u_bend_0_cand - r_max_post
                        if can_seat_pin and (
                            (params.post_style == "t_shaped_sir" and is_mmw_tap)
                            or (u_arm_end - r_max_post) < 1.0
                            or crevice_head < 0.40
                            or (enters_head and pocket_z < 0.40)
                        ):
                            use_crevice_free_shoulder = True
                    else:
                        # Non-overhanging face (e.g. end_wall t_shaped_sir, straight_rod, hollow_post):
                        # eliminate <0.40 mm vertical Z-riser crevices on mmWave/ultra-tight spans,
                        # while letting macro cavities with >=0.90 mm span and >=0.40 mm post clearance build
                        # a thin RF-isolated 3-piece Z-bracket so tap_z remains electrically well-defined!
                        if can_seat_pin and (
                            (params.post_style == "t_shaped_sir" and is_mmw_tap)
                            or avail_span < (1.0 if is_mmw_tap else 0.90)
                            or crevice_stem < 0.40
                        ):
                            use_crevice_free_shoulder = True

                if use_crevice_free_shoulder:
                    half_w_sh = (
                        min(half_w_arm, r_rod)
                        if params.post_style == "t_shaped_sir"
                        else half_w_arm
                    )
                    min_sh_ext = 0.12 if is_mmw_tap else 0.35
                    g_min_sh = 0.15 if is_mmw_tap else 0.50
                    u_sh_end = max(
                        r_max_post + min_sh_ext,
                        min(R - g_min_sh, u_arm_end),
                    )
                    if post_inverted:
                        z_sh_bot = _clamp(port_z + pin_r, h - rod_len, max(h - rod_len, h - t_arm_z - z_clr_sh))
                        z_root_1_inv = _clamp(tap_z_eff + 0.5 * t_arm_z, z_clr_sh + t_arm_z, h - z_clr_sh)
                        z_sh_top = max(z_root_1_inv, min(h - z_clr_sh, z_sh_bot + t_arm_z))
                        z_ceil_base = h - (z_sh_bot + t_arm_z)
                        z_edm_margin = 0.50
                        if (h - z_sh_top) < 0.40 - 1e-6 and z_ceil_base >= 0.40 - 1e-6:
                            z_sh_top = max(z_sh_bot + t_arm_z, h - min(z_ceil_base, z_edm_margin))
                        if has_head_overhang:
                            z_step_inv_ov = h - h_stem_ov
                            if z_sh_top > z_step_inv_ov + 1e-4:
                                parts.append(
                                    _make_part(
                                        part_id=f"{part_prefix}_tap_arm_root",
                                        name=(
                                            f"Port {port_index} Crevice-Free Inverted Tap Root Fill "
                                            f"(w={2.0 * half_w_sh:.2f}, z={z_step_inv_ov:.2f}..{z_sh_top:.2f} mm)"
                                        ),
                                        category="bracket",  # type: ignore[arg-type]
                                        material=palette.resonator_material,
                                        color="#e5b869",
                                        primitives=[
                                            _make_tap_arm_root_prim(
                                                r_max_post,
                                                z_step_inv_ov,
                                                z_sh_top,
                                                u_inner=r_rod,
                                                half_lat_override=half_w_sh,
                                            )
                                        ],
                                    )
                                )
                                pad_id_sh = f"{part_prefix}_tap_arm_pad"
                            else:
                                pad_id_sh = f"{part_prefix}_tap_arm_root"
                            parts.append(
                                _make_part(
                                    part_id=pad_id_sh,
                                    name=(
                                        f"Port {port_index} Crevice-Free Monolithic Tap Shoulder "
                                        f"(g_wall={R - u_sh_end:.2f}, z={z_sh_bot:.2f}..{z_sh_top:.2f} mm)"
                                    ),
                                    category="bracket",  # type: ignore[arg-type]
                                    material=palette.resonator_material,
                                    color="#e5b869",
                                    primitives=[
                                        _box_horiz(
                                            r_max_post,
                                            u_sh_end,
                                            half_w_sh,
                                            z_sh_bot,
                                            z_sh_top,
                                            dxf_layer="RESONATORS",
                                            dxf_emit=True,
                                        )
                                    ],
                                )
                            )
                        else:
                            parts.append(
                                _make_part(
                                    part_id=f"{part_prefix}_tap_arm_root",
                                    name=(
                                        f"Port {port_index} Crevice-Free Monolithic Tap Shoulder "
                                        f"(g_wall={R - u_sh_end:.2f}, z={z_sh_bot:.2f}..{z_sh_top:.2f} mm)"
                                    ),
                                    category="bracket",  # type: ignore[arg-type]
                                    material=palette.resonator_material,
                                    color="#e5b869",
                                    primitives=[
                                        _make_tap_arm_root_prim(
                                            u_sh_end,
                                            z_sh_bot,
                                            z_sh_top,
                                            u_inner=r_rod,
                                            half_lat_override=half_w_sh,
                                        )
                                    ],
                                )
                            )
                        pin_clears_face = (port_z + pin_r) <= (z_sh_bot + 1e-6)
                    else:
                        z_sh_bot = min(z_root_0, z_shelf_0)
                        z_edm_margin = 0.50
                        if z_sh_bot < 0.40 - 1e-6 and z_shelf_0 >= 0.40 - 1e-6:
                            # Prevent < 0.40 mm unmachinable floor crevice underneath the tap shoulder
                            z_sh_bot = min(z_shelf_0, z_edm_margin)
                        z_sh_top = max(
                            z_sh_bot + (0.12 if is_mmw_tap else 0.25),
                            z_shelf_1 if has_head_overhang else max(z_root_1, z_shelf_1),
                        )
                        z_ceil_base_up = h - z_shelf_1
                        if (h - z_sh_top) < 0.40 - 1e-6 and z_ceil_base_up >= 0.40 - 1e-6:
                            z_sh_top = max(z_shelf_1, h - min(z_ceil_base_up, z_edm_margin))
                        if has_head_overhang:
                            if z_sh_bot < h_stem_ov - 1e-4:
                                parts.append(
                                    _make_part(
                                        part_id=f"{part_prefix}_tap_arm_root",
                                        name=(
                                            f"Port {port_index} Crevice-Free Under-Head Tap Root Fill "
                                            f"(w={2.0 * half_w_sh:.2f}, z={z_sh_bot:.2f}..{h_stem_ov:.2f} mm)"
                                        ),
                                        category="bracket",  # type: ignore[arg-type]
                                        material=palette.resonator_material,
                                        color="#e5b869",
                                        primitives=[
                                            _make_tap_arm_root_prim(
                                                r_max_post,
                                                z_sh_bot,
                                                h_stem_ov,
                                                u_inner=r_rod,
                                                half_lat_override=half_w_sh,
                                            )
                                        ],
                                    )
                                )
                                pad_id_sh = f"{part_prefix}_tap_arm_pad"
                            else:
                                pad_id_sh = f"{part_prefix}_tap_arm_root"
                            parts.append(
                                _make_part(
                                    part_id=pad_id_sh,
                                    name=(
                                        f"Port {port_index} Crevice-Free Monolithic Tap Shoulder "
                                        f"(g_wall={R - u_sh_end:.2f}, z={z_sh_bot:.2f}..{z_sh_top:.2f} mm)"
                                    ),
                                    category="bracket",  # type: ignore[arg-type]
                                    material=palette.resonator_material,
                                    color="#e5b869",
                                    primitives=[
                                        _box_horiz(
                                            r_max_post,
                                            u_sh_end,
                                            half_w_sh,
                                            z_sh_bot,
                                            z_sh_top,
                                            dxf_layer="RESONATORS",
                                            dxf_emit=True,
                                        )
                                    ],
                                )
                            )
                        else:
                            parts.append(
                                _make_part(
                                    part_id=f"{part_prefix}_tap_arm_root",
                                    name=(
                                        f"Port {port_index} Crevice-Free Monolithic Tap Shoulder "
                                        f"(g_wall={R - u_sh_end:.2f}, z={z_sh_bot:.2f}..{z_sh_top:.2f} mm)"
                                    ),
                                    category="bracket",  # type: ignore[arg-type]
                                    material=palette.resonator_material,
                                    color="#e5b869",
                                    primitives=[
                                        _make_tap_arm_root_prim(
                                            u_sh_end,
                                            z_sh_bot,
                                            z_sh_top,
                                            u_inner=r_rod,
                                            half_lat_override=half_w_sh,
                                        )
                                    ],
                                )
                            )
                        pin_clears_face = (port_z - pin_r) >= (z_sh_top - 1e-6)
                    if pin_clears_face:
                        u_pin_in = _clamp(
                            R - pin_in_mm,
                            r_max_post + 0.04,
                            max(r_max_post + 0.04, u_sh_end - 0.02),
                        )
                    else:
                        u_pin_in = u_sh_end
                elif coplanar_pin or avail_span < (1.0 if is_mmw_tap else 0.90):
                    # Coplanar straight suspended horizontal bracket from resonator post to R - g_wall
                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_arm_root",
                            name=(
                                f"Port {port_index} Suspended Horizontal Tap Bracket "
                                f"(w={w_arm:.2f}, g_wall={R - u_arm_end:.2f}, z={z_shelf_0:.2f}..{z_shelf_1:.2f} mm)"
                            ),
                            category="bracket",  # type: ignore[arg-type]
                            material=palette.resonator_material,
                            color="#e5b869",
                            primitives=[_make_tap_arm_root_prim(u_arm_end, z_shelf_0, z_shelf_1)],
                        )
                    )
                    if (port_z - pin_r) >= (z_shelf_1 - 1e-6):
                        u_pin_in = _clamp(R - pin_in_mm, u_root_0 + 0.2, u_arm_end)
                    else:
                        u_pin_in = u_arm_end
                else:
                    # 3-piece non-overlapping Z-bracket: root arm -> vertical rigid riser -> landing shelf
                    # Reuse the exact outer-biased riser_t_cand & u_bend_0_cand validated above!
                    riser_t = riser_t_cand
                    u_bend_0 = u_bend_0_cand
                    u_bend_1 = u_bend_0 + riser_t
                    z_riser_0 = min(z_root_0, z_shelf_0)
                    z_riser_1 = max(z_root_1, z_shelf_1)

                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_arm_root",
                            name=(
                                f"Port {port_index} Z-Tap Bracket Root Arm "
                                f"(w={w_arm:.2f}, z={z_root_0:.2f}..{z_root_1:.2f} mm)"
                            ),
                            category="bracket",  # type: ignore[arg-type]
                            material=palette.resonator_material,
                            color="#e5b869",
                            primitives=[_make_tap_arm_root_prim(u_bend_0, z_root_0, z_root_1)],
                        )
                    )
                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_arm_riser",
                            name=(
                                f"Port {port_index} Z-Tap Bracket Vertical Riser "
                                f"(z={z_riser_0:.2f}..{z_riser_1:.2f} mm)"
                            ),
                            category="bracket",  # type: ignore[arg-type]
                            material=palette.resonator_material,
                            color="#e5b869",
                            primitives=[
                                _box_horiz(
                                    u_bend_0,
                                    u_bend_1,
                                    half_w_arm,
                                    z_riser_0,
                                    z_riser_1,
                                    dxf_layer="RESONATORS",
                                    dxf_emit=True,
                                )
                            ],
                        )
                    )
                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_arm_pad",
                            name=(
                                f"Port {port_index} Z-Tap Bracket Landing Shelf "
                                f"(g_wall={R - u_arm_end:.2f}, z={z_shelf_0:.2f}..{z_shelf_1:.2f} mm)"
                            ),
                            category="bracket",  # type: ignore[arg-type]
                            material=palette.resonator_material,
                            color="#e5b869",
                            primitives=[
                                _box_horiz(
                                    u_bend_1,
                                    u_arm_end,
                                    half_w_arm,
                                    z_shelf_0,
                                    z_shelf_1,
                                    dxf_layer="RESONATORS",
                                    dxf_emit=True,
                                )
                            ],
                        )
                    )
                    if (port_z - pin_r) >= (z_shelf_1 - 1e-6):
                        # When port_z < tap_z (or inverted interdigital post), vertical riser rises across
                        # the pin elevation -> stop center pin cleanly outside u_bend_1 (zero solid overlap!).
                        pin_inner_stop = (
                            (u_bend_1 + 0.02) if (z_riser_1 > port_z - pin_r + 1e-6) else (u_bend_0 + 0.05)
                        )
                        u_pin_in = _clamp(R - pin_in_mm, min(u_arm_end, pin_inner_stop), u_arm_end)
                    else:
                        u_pin_in = u_arm_end

                pin_prims: list[SolidPrimitive3D] = [
                    _cyl_horiz(u_pin_in, R + t_w + sma_len, port_z, pin_r, segs=16)
                ]
                pin_name = (
                    f"Port {port_index} Straight Glass-Bead Center Pin "
                    f"(d={2.0 * pin_r:.2f} mm, z={port_z:.2f} mm)"
                )
            else:
                # Bottom-floor feedthrough: suspended horizontal tap bracket at tap_z (zero floor shorting)
                u_root_0 = r_target
                u_ped_end = max(
                    u_root_0 + 0.35,
                    min(u_floor - r_diel - 0.35, 0.5 * (u_root_0 + u_floor)),
                )
                z_ped_0 = _clamp(tap_z_eff - 0.5 * t_arm, 0.25, max(0.25, h - t_arm - 0.25))
                z_ped_1 = z_ped_0 + t_arm
                parts.append(
                    _make_part(
                        part_id=f"{part_prefix}_tap_arm_root",
                        name=(
                            f"Port {port_index} Floor Suspended Tap Bracket "
                            f"(w={w_arm:.2f}, z={z_ped_0:.2f}..{z_ped_1:.2f} mm)"
                        ),
                        category="bracket",  # type: ignore[arg-type]
                        material=palette.resonator_material,
                        color="#e5b869",
                        primitives=[_make_tap_arm_root_prim(u_ped_end, z_ped_0, z_ped_1)],
                    )
                )
                z_br_0 = _clamp(tap_z_eff - pin_r, 0.1, h - 0.2 - 2.0 * pin_r)
                z_br_1 = z_br_0 + max(0.3, 2.0 * pin_r)
                if u_floor + pin_r > u_ped_end + 0.05:
                    parts.append(
                        _make_part(
                            part_id=f"{part_prefix}_tap_solder_strap",
                            name=(
                                f"Port {port_index} Floor Horizontal Tap Strap "
                                f"(z={tap_z_eff:.2f} mm)"
                            ),
                            category="port",
                            material="copper_gold",
                            color="#f59e0b",
                            primitives=[
                                _box_horiz(
                                    u_ped_end,
                                    u_floor + pin_r,
                                    min(half_w_arm, max(0.35, 1.5 * pin_r)),
                                    z_br_0,
                                    z_br_1,
                                    dxf_layer="PORTS",
                                    dxf_emit=False,
                                )
                            ],
                        )
                    )
                fx, fy = _point_at_u(u_floor)
                # Flush against bottom face z_br_0 of horizontal solder strap (zero solid overlap)
                z_pin_top = max(0.05, z_br_0)
                pin_prims = [
                    CylinderPrimitive3D(
                        center_start=(fx, fy, -t_w - sma_len),
                        axis="z",
                        length=z_pin_top - (-t_w - sma_len),
                        radius=pin_r,
                        segments=16,
                        dxf_layer="PORTS",
                        dxf_emit=True,
                    )
                ]
                pin_name = (
                    f"Port {port_index} Straight Floor Feedthrough Pin "
                    f"(d={2.0 * pin_r:.2f} mm, tap={tap_z_eff:.2f} mm)"
                )
        else:
            # Legacy bent_pin fallback (also recommended for mmWave 0.30 mm flush bead launch)
            pin_z_min = 0.12 if h < 5.0 else 0.25
            if post_inverted:
                tap_z_eff = _clamp(tap_z, max(pin_z_min, h - rod_len + 0.08), h - pin_z_min)
                r_target = _post_radius_at_z(params, rod_len, h - tap_z_eff, axis=horiz_axis)
            else:
                tap_z_eff = _clamp(tap_z, pin_z_min, max(pin_z_min + 0.05, rod_len - 0.08))
                r_target = _post_radius_at_z(params, rod_len, tap_z_eff, axis=horiz_axis)

            if mount_kind == "wall":
                needs_step = abs(port_z - tap_z_eff) > 0.05 or (
                    r_max_post > r_target + 0.05
                    and (
                        min(port_z, tap_z_eff) < h - 0.55 * rod_len
                        if post_inverted
                        else max(port_z, tap_z_eff) > 0.55 * rod_len
                    )
                )
                if not needs_step:
                    pin_prims = [
                        _cyl_horiz(0.85 * r_target, R + t_w + sma_len, tap_z_eff, pin_r, segs=16)
                    ]
                    pin_name = f"Port {port_index} Direct Tap Pin (z={tap_z_eff:.2f} mm)"
                else:
                    jog_r = pin_r * 1.14
                    u_jog_lo = min(
                        R - 1.3 * pin_r, max(r_max_post + 1.3 * pin_r, 0.5 * (R + r_target))
                    )
                    u_jog = _clamp(
                        u_jog_lo,
                        r_target + 1.2 * pin_r,
                        max(r_target + 1.25 * pin_r, R - 1.25 * pin_r),
                    )
                    z_low = min(port_z, tap_z_eff)
                    z_high = max(port_z, tap_z_eff)
                    z_jog_start = max(0.08, z_low - 1.15 * pin_r)
                    z_jog_len = max(0.25, min(h - 0.08, z_high + 1.15 * pin_r) - z_jog_start)
                    jx, jy = _point_at_u(u_jog)
                    pin_prims = [
                        _cyl_horiz(u_jog - 0.92 * pin_r, R + t_w + sma_len, port_z, pin_r, segs=12),
                        CylinderPrimitive3D(
                            center_start=(jx, jy, z_jog_start),
                            axis="z",
                            length=z_jog_len,
                            radius=jog_r,
                            segments=12,
                            dxf_layer="PORTS",
                            dxf_emit=False,
                        ),
                        _cyl_horiz(
                            0.85 * r_target,
                            u_jog + 0.92 * pin_r,
                            tap_z_eff,
                            pin_r * 0.94,
                            segs=12,
                        ),
                    ]
                    pin_name = (
                        f"Port {port_index} Stepped Direct Tap (tap={tap_z_eff:.2f}, port={port_z:.2f} mm)"
                    )
            else:
                fx, fy = _point_at_u(u_floor)
                z_riser_top = min(h - 0.1, tap_z_eff + 1.15 * pin_r)
                pin_prims = [
                    CylinderPrimitive3D(
                        center_start=(fx, fy, -t_w - sma_len),
                        axis="z",
                        length=z_riser_top - (-t_w - sma_len),
                        radius=pin_r,
                        segments=12,
                        dxf_layer="PORTS",
                        dxf_emit=False,
                    ),
                    _cyl_horiz(
                        0.85 * r_target, u_floor + 0.85 * pin_r, tap_z_eff, pin_r * 0.92, segs=12
                    ),
                ]
                pin_name = f"Port {port_index} Floor Direct Tap (tap={tap_z_eff:.2f} mm)"

        parts.append(
            _make_part(
                part_id=f"{part_prefix}_pin",
                name=pin_name,
                category="port",
                material="copper_gold",
                color="#f97316",
                primitives=pin_prims,
            )
        )

    elif params.tap_style == "capacitive_probe":
        pz_min = 0.15 if h < 5.0 else 1.0
        pz_top = 0.10 if h < 5.0 else 0.25
        if post_inverted:
            th_eff = raw_tap_h if raw_tap_h is not None else (h - tap_z)
            probe_z = _clamp(h - th_eff, max(pz_min, h - rod_len + pz_top), max(pz_min, h - pz_min))
            r_target = _post_radius_at_z(params, rod_len, h - probe_z, axis=horiz_axis)
        else:
            probe_z = _clamp(tap_z, pz_min, max(pz_min, min(h - pz_min, rod_len - pz_top)))
            r_target = _post_radius_at_z(params, rod_len, probe_z, axis=horiz_axis)
        avail_rad = max(0.25 if w < 5.0 else 0.65, R - r_target)
        disk_t = min(0.8, 0.28 * avail_rad)
        gap_eff = _clamp(params.probe_gap_mm, 0.06, max(0.08, avail_rad - disk_t - (0.08 if w < 5.0 else 0.22)))
        u_disk_in = r_target + gap_eff
        u_disk_out = u_disk_in + disk_t
        d_disk = min(
            6.0,
            0.55 * params.rod_diameter_mm,
            2.0 * min(probe_z - 0.25, h - probe_z - 0.25),
        )
        r_disk = max(pin_r * 1.45, 0.5 * d_disk)

        parts.append(
            _make_part(
                part_id=f"{part_prefix}_probe_disk",
                name=f"Port {port_index} Capacitive Probe Disk (gap={gap_eff:.2f} mm, z={probe_z:.2f} mm)",
                category="port",
                material="copper_gold",
                color="#fbbf24",
                primitives=[
                    _cyl_horiz(u_disk_in, u_disk_out, probe_z, r_disk, segs=16, dxf_emit=True)
                ],
            )
        )

        if mount_kind == "wall":
            if abs(port_z - probe_z) <= 0.05:
                probe_pin_prims: list[SolidPrimitive3D] = [
                    _cyl_horiz(
                        u_disk_out - 0.35 * disk_t,
                        R + t_w + sma_len,
                        probe_z,
                        pin_r,
                        segs=16,
                    )
                ]
            else:
                jog_r = pin_r * 1.14
                u_clear = max(u_disk_out + 1.15 * pin_r, r_max_post + 1.15 * pin_r)
                u_jog = _clamp(
                    0.5 * (u_clear + R),
                    u_disk_out + 0.9 * pin_r,
                    max(u_disk_out + 0.95 * pin_r, R - 1.15 * pin_r),
                )
                z_low = min(port_z, probe_z)
                z_high = max(port_z, probe_z)
                z_jog_start = max(0.08, z_low - 1.15 * pin_r)
                z_jog_len = max(0.25, min(h - 0.08, z_high + 1.15 * pin_r) - z_jog_start)
                jx, jy = _point_at_u(u_jog)
                probe_pin_prims = [
                    _cyl_horiz(u_jog - 0.9 * pin_r, R + t_w + sma_len, port_z, pin_r, segs=12),
                    CylinderPrimitive3D(
                        center_start=(jx, jy, z_jog_start),
                        axis="z",
                        length=z_jog_len,
                        radius=jog_r,
                        segments=12,
                        dxf_layer="PORTS",
                        dxf_emit=False,
                    ),
                    _cyl_horiz(
                        u_disk_out - 0.35 * disk_t,
                        u_jog + 0.9 * pin_r,
                        probe_z,
                        pin_r * 0.92,
                        segs=12,
                    ),
                ]
        else:
            fx, fy = _point_at_u(u_floor)
            u_target_end = u_disk_out - 0.35 * disk_t
            z_riser_top = min(h - 0.1, probe_z + 1.15 * pin_r)
            probe_pin_prims = [
                CylinderPrimitive3D(
                    center_start=(fx, fy, -t_w - sma_len),
                    axis="z",
                    length=z_riser_top - (-t_w - sma_len),
                    radius=pin_r,
                    segments=12,
                    dxf_layer="PORTS",
                    dxf_emit=False,
                ),
                _cyl_horiz(
                    min(u_target_end, u_floor),
                    max(u_target_end, u_floor) + 0.85 * pin_r,
                    probe_z,
                    pin_r * 0.92,
                    segs=12,
                ),
            ]

        parts.append(
            _make_part(
                part_id=f"{part_prefix}_pin",
                name=f"Port {port_index} Capacitive Probe Feed Pin",
                category="port",
                material="copper_gold",
                color="#f97316",
                primitives=probe_pin_prims,
            )
        )

    else:
        # inductive_loop: V5.1 Machined Grounded CNC Loop Bracket + Soldered Straight Glass-Bead Pin (ZERO extra wire bends, ZERO solid overlap!)
        is_mmw_loop = w < 5.0 or h < 5.0
        arm_min_lp = 0.15 if is_mmw_loop else 0.4
        w_arm = _clamp(params.tap_arm_width_mm, arm_min_lp, max(arm_min_lp, w - (0.4 if is_mmw_loop else 1.2)))
        t_arm = _clamp(params.tap_arm_thickness_mm, arm_min_lp, max(arm_min_lp, min(0.35 * h, 4.0)))
        half_w_arm = 0.5 * w_arm
        r_post_clear = (r_max_post if post_inverted else r_rod) + (0.15 if is_mmw_loop else 0.45)

        if mount_kind == "wall":
            eff_g_wall, u_arm_end = _resolve_wall_tap_bracket_clearance(
                params,
                rod_len,
                tap_z,
                post_inverted,
                wall_dist_mm=R,
                outward_axis=horiz_axis,
            )
            avail_rad = max(0.35 if is_mmw_loop else 1.1, R - r_post_clear)
            eff_span_z = max(0.4 if is_mmw_loop else 1.5, (h - port_z) if post_inverted else port_z)
            min_w_loop = min(avail_rad, eff_g_wall + max(0.25 if is_mmw_loop else 0.6, t_arm + (0.08 if is_mmw_loop else 0.15)))
            w_loop = _clamp(params.loop_area_mm2 / eff_span_z, min_w_loop, avail_rad)
            u_loop_0 = _clamp(
                R - w_loop,
                r_post_clear,
                max(r_post_clear, u_arm_end - (0.18 if is_mmw_loop else 0.55)),
            )
            span_u = max(0.18 if is_mmw_loop else 0.45, u_arm_end - u_loop_0)
            post_t = min(t_arm, max(0.12 if is_mmw_loop else 0.32, 0.62 * span_u))
            u_loop_1 = min(u_arm_end - (0.05 if is_mmw_loop else 0.15), u_loop_0 + post_t)

            if post_inverted:
                z_shelf_0 = _clamp(port_z + pin_r, 0.25, max(0.25, h - t_arm - 0.2))
                z_shelf_1 = min(h, z_shelf_0 + t_arm)
                z_post_0, z_post_1 = z_shelf_0, h
                if (port_z + pin_r) <= (z_shelf_0 + 1e-6):
                    u_pin_in = _clamp(R - pin_in_mm, u_loop_0 + 0.05, u_arm_end)
                else:
                    u_pin_in = u_arm_end
            else:
                z_shelf_1 = _clamp(port_z - pin_r, t_arm + 0.2, max(t_arm + 0.2, h - 0.25))
                z_shelf_0 = max(0.0, z_shelf_1 - t_arm)
                z_post_0, z_post_1 = 0.0, z_shelf_1
                if (port_z - pin_r) >= (z_shelf_1 - 1e-6):
                    u_pin_in = _clamp(R - pin_in_mm, u_loop_0 + 0.05, u_arm_end)
                else:
                    u_pin_in = u_arm_end

            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_loop_bracket_post",
                    name=(
                        f"Port {port_index} Grounded CNC Inductive Loop Post "
                        f"(A={params.loop_area_mm2:.1f} mm^2, z={z_post_0:.2f}..{z_post_1:.2f} mm)"
                    ),
                    category="bracket",  # type: ignore[arg-type]
                    material=palette.housing_material,
                    color="#d6a85a",
                    primitives=[
                        _box_horiz(
                            u_loop_0,
                            u_loop_1,
                            half_w_arm,
                            z_post_0,
                            z_post_1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_loop_bracket_pad",
                    name=(
                        f"Port {port_index} CNC Inductive Loop Landing Shelf "
                        f"(g_wall={R - u_arm_end:.2f} mm, z={z_shelf_0:.2f}..{z_shelf_1:.2f} mm)"
                    ),
                    category="bracket",  # type: ignore[arg-type]
                    material=palette.housing_material,
                    color="#d6a85a",
                    primitives=[
                        _box_horiz(
                            u_loop_1,
                            u_arm_end,
                            half_w_arm,
                            z_shelf_0,
                            z_shelf_1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_pin",
                    name=(
                        f"Port {port_index} Straight Glass-Bead Center Pin "
                        f"(d={2.0 * pin_r:.2f} mm, z={port_z:.2f} mm)"
                    ),
                    category="port",
                    material="copper_gold",
                    color="#f97316",
                    primitives=[_cyl_horiz(u_pin_in, R + t_w + sma_len, port_z, pin_r, segs=16)],
                )
            )
        else:
            # Bottom-floor mount: straight vertical glass-bead pin + non-overlapping floor-grounded CNC L-bracket
            fx, fy = _point_at_u(u_floor)
            u_pad_end = max(r_post_clear + 0.65, u_floor - pin_r)
            u_post_max = max(
                r_post_clear + 0.45,
                min(u_pad_end - 0.2, u_floor - r_hole - 0.25),
            )
            max_span = max(0.8, u_floor - r_post_clear)
            w_loop_fl = _clamp(
                math.sqrt(params.loop_area_mm2 * 0.72),
                min(max_span, max(0.8, t_arm + 0.4)),
                max_span,
            )
            u_loop_0 = _clamp(
                u_floor - w_loop_fl, r_post_clear, max(r_post_clear, u_post_max - 0.35)
            )
            post_t = min(t_arm, max(0.3, 0.62 * max(0.5, u_pad_end - u_loop_0)))
            u_loop_1 = min(
                u_pad_end - 0.15,
                max(u_loop_0 + 0.25, min(u_post_max, u_loop_0 + post_t)),
            )
            h_loop_fl = _clamp(
                params.loop_area_mm2 / max(0.8, u_floor - u_loop_0),
                max(t_arm + 0.8, 2.2),
                0.58 * h,
            )
            z_shelf_1 = h_loop_fl
            z_shelf_0 = max(0.5, z_shelf_1 - t_arm)

            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_loop_bracket_post",
                    name=(
                        f"Port {port_index} Floor Grounded CNC Inductive Loop Post "
                        f"(A={params.loop_area_mm2:.1f} mm^2, z=0.00..{z_shelf_1:.2f} mm)"
                    ),
                    category="bracket",  # type: ignore[arg-type]
                    material=palette.housing_material,
                    color="#d6a85a",
                    primitives=[
                        _box_horiz(
                            u_loop_0,
                            u_loop_1,
                            half_w_arm,
                            0.0,
                            z_shelf_1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_loop_bracket_pad",
                    name=(
                        f"Port {port_index} Floor CNC Inductive Loop Shelf "
                        f"(z={z_shelf_0:.2f}..{z_shelf_1:.2f} mm)"
                    ),
                    category="bracket",  # type: ignore[arg-type]
                    material=palette.housing_material,
                    color="#d6a85a",
                    primitives=[
                        _box_horiz(
                            u_loop_1,
                            u_pad_end,
                            half_w_arm,
                            z_shelf_0,
                            z_shelf_1,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"{part_prefix}_pin",
                    name=(
                        f"Port {port_index} Straight Floor Feedthrough Pin "
                        f"(d={2.0 * pin_r:.2f} mm, z_top={z_shelf_1:.2f} mm)"
                    ),
                    category="port",
                    material="copper_gold",
                    color="#f97316",
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(fx, fy, -t_w - sma_len),
                            axis="z",
                            length=z_shelf_1 - (-t_w - sma_len),
                            radius=pin_r,
                            segments=16,
                            dxf_layer="PORTS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
