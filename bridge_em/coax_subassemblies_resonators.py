"""Coaxial resonator posts, tuning screws, and coupling screws."""

from __future__ import annotations

from bridge_em.coax_params import (
    _clamp,
    CoaxialCavity3DParams,
    _CoaxialPalette,
    _effective_hollow_bore_depth,
    _resolve_top_hat_diameter,
    _resolve_hollow_bore_diameter,
    _resolve_top_hat_thickness,
    _resolve_sir_upper_height,
    resolve_tuning_screw_diameters,
    resolve_housing_wall_thicknesses,
)
from bridge_em.coax_subassemblies_panels import (
    _hex_polygon_xy,
    _square_hollow_cup_quadrant_prisms,
)
from bridge_em.primitives_3d import (
    AnnularCylinderPrimitive3D,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    RevolvedProfilePrimitive3D,
    SolidPrimitive3D,
    _make_part,
)


class _ScrewOuterShaftCylinder3D(CylinderPrimitive3D):
    """Outer screw shaft stub beyond the hex locknut (is-a CylinderPrimitive3D for STEP/mesh/DXF)."""


def _resolve_cross_coupling_screw_depth(params: CoaxialCavity3DParams) -> float:
    """Resolve brass coupling screw depth inside a ``coupling_screw_window`` cross-iris."""
    ch = params.cavity_height_mm
    if ch <= 2.0:
        return _clamp(max(0.25, params.iris_coupling_screw_depth_mm), 0.2, max(0.2, ch - 0.3))
    return min(ch - 1.5, max(2.5, params.iris_coupling_screw_depth_mm))


def _append_top_coupling_screw(
    *,
    parts: list[PartMesh3D],
    part_id: str,
    name: str,
    cx: float,
    cy: float,
    depth_mm: float,
    cavity_h: float,
    wall_t: float,
    screw_diameter_mm: float,
    aperture_width_mm: float,
    screw_material: str = "silver_plated_brass",
    screw_color: str = "#e2e8f0",
) -> tuple[float, float, float]:
    """Append watertight coupling tuning screw (smooth shaft + hex locknut above top lid).

    Returns ``(cx, cy, screw_r)`` so the caller can drill a matching lid bore.
    """
    screw_r = min(0.5 * screw_diameter_mm, max(0.22, 0.38 * aperture_width_mm))
    z_tip = cavity_h - depth_mm
    z_lid_top = cavity_h + wall_t
    nut_h = min(1.2, max(0.6, 0.4 * wall_t))
    z_nut_0 = z_lid_top
    z_nut_1 = z_lid_top + nut_h
    z_shaft_top = z_nut_1 + 0.8
    r_hex = screw_r * 1.68

    parts.append(
        _make_part(
            part_id=part_id,
            name=name,
            category="tuning_screw",
            material=screw_material,
            color=screw_color,
            primitives=[
                CylinderPrimitive3D(
                    center_start=(cx, cy, z_tip),
                    axis="z",
                    length=max(0.05, z_nut_0 - z_tip),
                    radius=screw_r,
                    segments=16,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
                PolygonPrismPrimitive3D(
                    points_xy=_hex_polygon_xy(cx, cy, r_hex),
                    z_min=z_nut_0,
                    z_max=z_nut_1,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
                _ScrewOuterShaftCylinder3D(
                    center_start=(cx, cy, z_nut_1),
                    axis="z",
                    length=max(0.05, z_shaft_top - z_nut_1),
                    radius=screw_r,
                    segments=16,
                    dxf_layer="RESONATORS",
                    dxf_emit=False,
                ),
            ],
        )
    )
    return (cx, cy, screw_r)


def _append_resonator_and_screw(
    *,
    parts: list[PartMesh3D],
    params: CoaxialCavity3DParams,
    palette: _CoaxialPalette,
    index: int,
    cx: float,
    cy: float,
    inverted: bool = False,
) -> None:
    """Append resonator post (upright or top-lid inverted across all 4 styles) and tuning screw."""
    rl = params.rod_lengths_mm[index]
    sd = params.tuning_screw_depths_mm[index]
    h = params.cavity_height_mm
    walls = resolve_housing_wall_thicknesses(params)
    t_z_bot = walls["t_z_bot"]
    t_z_top = walls["t_z_top"]
    r_rod = 0.5 * params.rod_diameter_mm
    half_a = r_rod
    is_square_post = params.post_cross_section == "square"
    screw_r = 0.5 * resolve_tuning_screw_diameters(params)[index]

    def _add_res_part(pid: str, pname: str, prim: SolidPrimitive3D) -> None:
        parts.append(
            _make_part(
                part_id=pid,
                name=pname,
                category="resonator",
                material=palette.resonator_material,
                color=palette.resonator_color,
                primitives=[prim],
            )
        )

    def _add_top_dielectric_ring(z_start: float) -> None:
        if not getattr(params, "top_diel_enabled", False):
            return
        from bridge_em.coax_dielectric import (
            TOP_LOAD_MATERIAL_TOKEN,
            TOP_LOAD_PART_ID_PREFIX,
            resolve_coax_top_dielectric,
        )

        td = resolve_coax_top_dielectric(
            params,
            tuning_screw_diameters_mm=resolve_tuning_screw_diameters(params),
        )
        r_od = 0.5 * td.od_mm
        r_id = 0.5 * td.id_mm
        prim: SolidPrimitive3D = (
            AnnularCylinderPrimitive3D(
                center_start=(cx, cy, z_start),
                axis="z",
                length=td.thickness_mm,
                r_inner=r_id,
                r_outer=r_od,
                segments=24,
                dxf_layer="DIELECTRIC",
                dxf_emit=True,
            )
            if r_id > 0.025
            else CylinderPrimitive3D(
                center_start=(cx, cy, z_start),
                axis="z",
                length=td.thickness_mm,
                radius=r_od,
                segments=24,
                dxf_layer="DIELECTRIC",
                dxf_emit=True,
            )
        )
        parts.append(
            _make_part(
                part_id=f"{TOP_LOAD_PART_ID_PREFIX}{index + 1}",
                name=(
                    f"Top Ceramic Ring {index + 1} ({td.label}, "
                    f"OD={td.od_mm:.2f}, ID={td.id_mm:.2f}, t={td.thickness_mm:.2f} mm, εr={td.er:.2f})"
                ),
                category="substrate",
                material=TOP_LOAD_MATERIAL_TOKEN,
                color="#e8dcc8",
                opacity=0.84,
                primitives=[prim],
            )
        )

    if inverted:
        z_bot = h - rl
        if params.post_style == "top_hat_disk":
            d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.65)
            r_hat = 0.5 * d_hat
            hat_t = _resolve_top_hat_thickness(params, rl)
            z_disk_top = z_bot + hat_t
            if is_square_post:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Square Stem (a={params.rod_diameter_mm:.2f}, H={h - z_disk_top:.2f} mm)",
                    BoxPrimitive3D(
                        cx - half_a,
                        cy - half_a,
                        z_disk_top,
                        cx + half_a,
                        cy + half_a,
                        h,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
                _add_res_part(
                    f"resonator_{index + 1}_top_hat",
                    f"Resonator Post {index + 1} Inverted Square Top-Hat (W={d_hat:.2f}, t={hat_t:.2f} mm)",
                    BoxPrimitive3D(
                        cx - r_hat,
                        cy - r_hat,
                        z_bot,
                        cx + r_hat,
                        cy + r_hat,
                        z_disk_top,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
            else:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Top-Hat (L={rl:.2f}, Dhat={d_hat:.2f} mm)",
                    RevolvedProfilePrimitive3D(
                        origin=(cx, cy, z_bot),
                        axis="z",
                        profile_rw=(
                            (0.0, 0.0),
                            (r_hat, 0.0),
                            (r_hat, hat_t),
                            (r_rod, hat_t),
                            (r_rod, rl),
                            (0.0, rl),
                        ),
                        segments=20,
                        dxf_layer="RESONATORS",
                        dxf_radii=(r_rod, r_hat),
                    ),
                )
        elif params.post_style == "stepped_sir":
            d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
            r_hat = 0.5 * d_hat
            h_open = _resolve_sir_upper_height(params, rl)
            h_stem = round(max(0.12 if rl < 2.5 else 0.5, rl - h_open), 6)
            z_step_inv = h - h_stem
            if is_square_post:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Square SIR Stem (a={params.rod_diameter_mm:.2f}, H={h_stem:.2f} mm)",
                    BoxPrimitive3D(
                        cx - half_a,
                        cy - half_a,
                        z_step_inv,
                        cx + half_a,
                        cy + half_a,
                        h,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
                _add_res_part(
                    f"resonator_{index + 1}_sir_step",
                    f"Resonator Post {index + 1} Inverted Square SIR Lower Block (W={d_hat:.2f}, L={rl:.2f} mm)",
                    BoxPrimitive3D(
                        cx - r_hat,
                        cy - r_hat,
                        z_bot,
                        cx + r_hat,
                        cy + r_hat,
                        z_step_inv,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
            else:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Stepped SIR (L={rl:.2f}, Dstep={d_hat:.2f} mm)",
                    RevolvedProfilePrimitive3D(
                        origin=(cx, cy, z_bot),
                        axis="z",
                        profile_rw=(
                            (0.0, 0.0),
                            (r_hat, 0.0),
                            (r_hat, h_open),
                            (r_rod, h_open),
                            (r_rod, rl),
                            (0.0, rl),
                        ),
                        segments=20,
                        dxf_layer="RESONATORS",
                        dxf_radii=(r_rod, r_hat),
                    ),
                )
        elif params.post_style == "t_shaped_sir":
            d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
            r_hat = 0.5 * d_hat
            h_open = _resolve_sir_upper_height(params, rl)
            h_stem = round(max(0.12 if rl < 2.5 else 0.5, rl - h_open), 6)
            z_step_inv = h - h_stem
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Inverted T-SIR Stem (a={params.rod_diameter_mm:.2f}, H={h_stem:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    z_step_inv,
                    cx + half_a,
                    cy + half_a,
                    h,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
            _add_res_part(
                f"resonator_{index + 1}_sir_step",
                f"Resonator Post {index + 1} Inverted T-SIR Head (Wx={params.rod_diameter_mm:.2f}, Wy={d_hat:.2f}, L={rl:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - r_hat,
                    z_bot,
                    cx + half_a,
                    cy + r_hat,
                    z_step_inv,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
        elif params.post_style == "hollow_post":
            d_bore = _resolve_hollow_bore_diameter(params) or (params.rod_diameter_mm * 0.62)
            r_bore = 0.5 * d_bore
            eff_bore = _effective_hollow_bore_depth(rl, params.hollow_bore_depth_mm)
            h_base = max(0.2, rl - eff_bore)
            bore_len = max(0.2, rl - h_base)
            z_bore_ceil = h - h_base
            if h - sd <= rl + 0.1:
                screw_r = min(screw_r, max(0.15, r_bore - 0.12))

            if is_square_post:
                _add_res_part(
                    f"resonator_{index + 1}",
                    (
                        f"Resonator Post {index + 1} Inverted Square Solid Top Base "
                        f"(a={params.rod_diameter_mm:.2f}, Hbase={h_base:.2f} mm)"
                    ),
                    BoxPrimitive3D(
                        cx - half_a,
                        cy - half_a,
                        z_bore_ceil,
                        cx + half_a,
                        cy + half_a,
                        h,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
                for suffix, label, q_prim in _square_hollow_cup_quadrant_prisms(
                    cx=cx,
                    cy=cy,
                    half_a=half_a,
                    r_bore=r_bore,
                    z_min=z_bot,
                    z_max=z_bore_ceil,
                ):
                    _add_res_part(
                        f"resonator_{index + 1}_cup_{suffix}",
                        (
                            f"Resonator Post {index + 1} Inverted Square Hollow Cup {label} "
                            f"(Dbore={d_bore:.2f}, depth={bore_len:.2f} mm)"
                        ),
                        q_prim,
                    )
            else:
                _add_res_part(
                    f"resonator_{index + 1}",
                    (
                        f"Resonator Post {index + 1} Inverted Solid Top Base "
                        f"(D={params.rod_diameter_mm:.2f}, Hbase={h_base:.2f} mm)"
                    ),
                    CylinderPrimitive3D(
                        center_start=(cx, cy, z_bore_ceil),
                        axis="z",
                        length=h_base,
                        radius=r_rod,
                        segments=20,
                        dxf_layer="RESONATORS",
                        dxf_emit=False,
                    ),
                )
                _add_res_part(
                    f"resonator_{index + 1}_cup",
                    (
                        f"Resonator Post {index + 1} Inverted Hollow Lower Cup "
                        f"(Dbore={d_bore:.2f}, depth={bore_len:.2f} mm)"
                    ),
                    AnnularCylinderPrimitive3D(
                        center_start=(cx, cy, z_bot),
                        axis="z",
                        length=bore_len,
                        r_inner=r_bore,
                        r_outer=r_rod,
                        segments=20,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
        else:
            if is_square_post:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted Square Rod (a={params.rod_diameter_mm:.2f}, L={rl:.2f} mm)",
                    BoxPrimitive3D(
                        cx - half_a,
                        cy - half_a,
                        z_bot,
                        cx + half_a,
                        cy + half_a,
                        h,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                )
            else:
                _add_res_part(
                    f"resonator_{index + 1}",
                    f"Resonator Post {index + 1} Inverted (L={rl:.2f} mm)",
                    CylinderPrimitive3D(
                        center_start=(cx, cy, z_bot),
                        axis="z",
                        length=rl,
                        radius=r_rod,
                        segments=20,
                        dxf_layer="RESONATORS",
                    ),
                )

        if getattr(params, "top_diel_enabled", False):
            _add_top_dielectric_ring(z_bot - float(params.top_diel_thickness_mm))

        # Bottom-mounted upward tuning screw (omit entirely in screwless sd <= 0.005 mm mode)
        if sd > 0.005:
            nut_h = min(1.0, max(0.45, 0.35 * t_z_bot)) if screw_r < 0.6 else min(1.2, max(0.6, 0.4 * t_z_bot))
            z_nut_1 = -t_z_bot
            z_nut_0 = -t_z_bot - nut_h
            z_shaft_bot = z_nut_0 - (0.5 if screw_r < 0.6 else 0.8)
            r_hex = screw_r * 1.65

            parts.append(
                _make_part(
                    part_id=f"tuning_screw_{index + 1}",
                    name=f"Tuning Screw {index + 1} (Bottom Inverted, d={sd:.2f} mm)",
                    category="tuning_screw",
                    material=palette.screw_material,
                    color=palette.screw_color,
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(cx, cy, z_nut_1),
                            axis="z",
                            length=max(0.05, sd - z_nut_1),
                            radius=screw_r,
                            segments=16,
                            dxf_layer="RESONATORS",
                            dxf_emit=True,
                        ),
                        PolygonPrismPrimitive3D(
                            points_xy=_hex_polygon_xy(cx, cy, r_hex),
                            z_min=z_nut_0,
                            z_max=z_nut_1,
                            dxf_layer="RESONATORS",
                            dxf_emit=True,
                        ),
                        _ScrewOuterShaftCylinder3D(
                            center_start=(cx, cy, z_shaft_bot),
                            axis="z",
                            length=max(0.05, z_nut_0 - z_shaft_bot),
                            radius=screw_r,
                            segments=16,
                            dxf_layer="RESONATORS",
                            dxf_emit=False,
                        ),
                    ],
                )
            )
        return

    if params.post_style == "top_hat_disk":
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.65)
        r_hat = 0.5 * d_hat
        hat_t = _resolve_top_hat_thickness(params, rl)
        z_step = rl - hat_t
        if is_square_post:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Square Stem (a={params.rod_diameter_mm:.2f}, H={z_step:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    0.0,
                    cx + half_a,
                    cy + half_a,
                    z_step,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
            _add_res_part(
                f"resonator_{index + 1}_top_hat",
                f"Resonator Post {index + 1} Square Top-Hat (W={d_hat:.2f}, t={hat_t:.2f} mm)",
                BoxPrimitive3D(
                    cx - r_hat,
                    cy - r_hat,
                    z_step,
                    cx + r_hat,
                    cy + r_hat,
                    rl,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
        else:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Top-Hat (L={rl:.2f}, Dhat={d_hat:.2f} mm)",
                RevolvedProfilePrimitive3D(
                    origin=(cx, cy, 0.0),
                    axis="z",
                    profile_rw=(
                        (0.0, 0.0),
                        (r_rod, 0.0),
                        (r_rod, z_step),
                        (r_hat, z_step),
                        (r_hat, rl),
                        (0.0, rl),
                    ),
                    segments=20,
                    dxf_layer="RESONATORS",
                    dxf_radii=(r_rod, r_hat),
                ),
            )
    elif params.post_style == "stepped_sir":
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
        r_hat = 0.5 * d_hat
        h_open = _resolve_sir_upper_height(params, rl)
        h_stem = round(max(0.12 if rl < 2.5 else 0.5, rl - h_open), 6)
        if is_square_post:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Square SIR Stem (a={params.rod_diameter_mm:.2f}, H={h_stem:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    0.0,
                    cx + half_a,
                    cy + half_a,
                    h_stem,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
            _add_res_part(
                f"resonator_{index + 1}_sir_step",
                f"Resonator Post {index + 1} Square SIR Upper Block (W={d_hat:.2f}, L={rl:.2f} mm)",
                BoxPrimitive3D(
                    cx - r_hat,
                    cy - r_hat,
                    h_stem,
                    cx + r_hat,
                    cy + r_hat,
                    rl,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
        else:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Stepped SIR (L={rl:.2f}, Dstep={d_hat:.2f} mm)",
                RevolvedProfilePrimitive3D(
                    origin=(cx, cy, 0.0),
                    axis="z",
                    profile_rw=(
                        (0.0, 0.0),
                        (r_rod, 0.0),
                        (r_rod, h_stem),
                        (r_hat, h_stem),
                        (r_hat, rl),
                        (0.0, rl),
                    ),
                    segments=20,
                    dxf_layer="RESONATORS",
                    dxf_radii=(r_rod, r_hat),
                ),
            )
    elif params.post_style == "t_shaped_sir":
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
        r_hat = 0.5 * d_hat
        h_open = _resolve_sir_upper_height(params, rl)
        h_stem = round(max(0.12 if rl < 2.5 else 0.5, rl - h_open), 6)
        _add_res_part(
            f"resonator_{index + 1}",
            f"Resonator Post {index + 1} T-SIR Stem (a={params.rod_diameter_mm:.2f}, H={h_stem:.2f} mm)",
            BoxPrimitive3D(
                cx - half_a,
                cy - half_a,
                0.0,
                cx + half_a,
                cy + half_a,
                h_stem,
                dxf_layer="RESONATORS",
                dxf_emit=True,
            ),
        )
        _add_res_part(
            f"resonator_{index + 1}_sir_step",
            f"Resonator Post {index + 1} T-SIR Head (Wx={params.rod_diameter_mm:.2f}, Wy={d_hat:.2f}, L={rl:.2f} mm)",
            BoxPrimitive3D(
                cx - half_a,
                cy - r_hat,
                h_stem,
                cx + half_a,
                cy + r_hat,
                rl,
                dxf_layer="RESONATORS",
                dxf_emit=True,
            ),
        )
    elif params.post_style == "hollow_post":
        d_bore = _resolve_hollow_bore_diameter(params) or (params.rod_diameter_mm * 0.62)
        r_bore = 0.5 * d_bore
        eff_bore = _effective_hollow_bore_depth(rl, params.hollow_bore_depth_mm)
        z_base_top = max(0.2, rl - eff_bore)
        bore_len = max(0.2, rl - z_base_top)
        if h - sd <= rl + 0.1:
            screw_r = min(screw_r, max(0.15, r_bore - 0.12))

        if is_square_post:
            _add_res_part(
                f"resonator_{index + 1}",
                (
                    f"Resonator Post {index + 1} Square Solid Base "
                    f"(a={params.rod_diameter_mm:.2f}, Hbase={z_base_top:.2f} mm)"
                ),
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    0.0,
                    cx + half_a,
                    cy + half_a,
                    z_base_top,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
            for suffix, label, q_prim in _square_hollow_cup_quadrant_prisms(
                cx=cx,
                cy=cy,
                half_a=half_a,
                r_bore=r_bore,
                z_min=z_base_top,
                z_max=rl,
            ):
                _add_res_part(
                    f"resonator_{index + 1}_cup_{suffix}",
                    (
                        f"Resonator Post {index + 1} Square Hollow Cup {label} "
                        f"(Dbore={d_bore:.2f}, depth={bore_len:.2f} mm)"
                    ),
                    q_prim,
                )
        else:
            _add_res_part(
                f"resonator_{index + 1}",
                (
                    f"Resonator Post {index + 1} Solid Base "
                    f"(D={params.rod_diameter_mm:.2f}, Hbase={z_base_top:.2f} mm)"
                ),
                CylinderPrimitive3D(
                    center_start=(cx, cy, 0.0),
                    axis="z",
                    length=z_base_top,
                    radius=r_rod,
                    segments=20,
                    dxf_layer="RESONATORS",
                    dxf_emit=False,
                ),
            )
            _add_res_part(
                f"resonator_{index + 1}_cup",
                (
                    f"Resonator Post {index + 1} Hollow Upper Cup "
                    f"(Dbore={d_bore:.2f}, depth={bore_len:.2f} mm)"
                ),
                AnnularCylinderPrimitive3D(
                    center_start=(cx, cy, z_base_top),
                    axis="z",
                    length=bore_len,
                    r_inner=r_bore,
                    r_outer=r_rod,
                    segments=20,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
    else:
        if is_square_post:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} Square Rod (a={params.rod_diameter_mm:.2f}, L={rl:.2f} mm)",
                BoxPrimitive3D(
                    cx - half_a,
                    cy - half_a,
                    0.0,
                    cx + half_a,
                    cy + half_a,
                    rl,
                    dxf_layer="RESONATORS",
                    dxf_emit=True,
                ),
            )
        else:
            _add_res_part(
                f"resonator_{index + 1}",
                f"Resonator Post {index + 1} (L={rl:.2f} mm)",
                CylinderPrimitive3D(
                    center_start=(cx, cy, 0.0),
                    axis="z",
                    length=rl,
                    radius=r_rod,
                    segments=20,
                    dxf_layer="RESONATORS",
                ),
            )

    if getattr(params, "top_diel_enabled", False):
        _add_top_dielectric_ring(rl)

    if sd > 0.005:
        nut_h = min(1.0, max(0.45, 0.35 * t_z_top)) if screw_r < 0.6 else min(1.2, max(0.6, 0.4 * t_z_top))
        z_nut_0 = h + t_z_top
        z_nut_1 = z_nut_0 + nut_h
        z_shaft_top = z_nut_1 + (0.5 if screw_r < 0.6 else 0.8)
        r_hex = screw_r * 1.65
        screw_z_bot = h - sd
        parts.append(
            _make_part(
                part_id=f"tuning_screw_{index + 1}",
                name=f"Tuning Screw {index + 1} (d={sd:.2f} mm)",
                category="tuning_screw",
                material=palette.screw_material,
                color=palette.screw_color,
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(cx, cy, screw_z_bot),
                        axis="z",
                        length=max(0.05, z_nut_0 - screw_z_bot),
                        radius=screw_r,
                        segments=16,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                    PolygonPrismPrimitive3D(
                        points_xy=_hex_polygon_xy(cx, cy, r_hex),
                        z_min=z_nut_0,
                        z_max=z_nut_1,
                        dxf_layer="RESONATORS",
                        dxf_emit=True,
                    ),
                    _ScrewOuterShaftCylinder3D(
                        center_start=(cx, cy, z_nut_1),
                        axis="z",
                        length=max(0.05, z_shaft_top - z_nut_1),
                        radius=screw_r,
                        segments=16,
                        dxf_layer="RESONATORS",
                        dxf_emit=False,
                    ),
                ],
            )
        )
