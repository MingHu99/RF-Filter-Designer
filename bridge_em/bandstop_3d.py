"""Bandstop / Notch Filter Parametric 3D CAD Model Builder.

Supports two physically realizable microwave bandstop hardware implementations:
  1. ``coax_notch`` — 50-Ohm rectangular coaxial through-line bus bar with end-wall
     SMA feedthroughs and N alternating +Y/-Y side-coupled quarter-wave combline
     notch cavities spaced by lambda_0 / 4 along the bus channel.
  2. ``microstrip_stub`` — 50-Ohm microstrip through-line on low-loss microwave
     substrate with N alternating +Y/-Y open-circuited quarter-wave shunt stubs
     spaced by lambda_g / 4 along the through-line.

Both styles produce strictly zero-overlap, watertight ``Filter3DModel`` assemblies
ready for Three.js cutaway preview, ISO STEP / AutoCAD DXF export, and openEMS/Palace EM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from bridge_em.geometry_3d import (
    AnnularCylinderPrimitive3D,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    _append_panel_with_circular_holes,
    _compute_model_bbox,
    _hex_polygon_xy,
    _make_part,
)

C0_MM_MHZ = 299792.458
BandstopStyle3D = Literal["coax_notch", "microstrip_stub"]


def _microstrip_width_and_ereff(z_ohm: float, h_mm: float, er: float) -> tuple[float, float]:
    """Closed-form Hammerstad-Jensen microstrip width (mm) and effective permittivity."""
    z = max(15.0, min(160.0, float(z_ohm)))
    er_v = max(1.05, float(er))
    a_coef = (z / 60.0) * math.sqrt(0.5 * (er_v + 1.0)) + ((er_v - 1.0) / (er_v + 1.0)) * (
        0.23 + 0.11 / er_v
    )
    b_coef = (377.0 * math.pi) / (2.0 * z * math.sqrt(er_v))
    if a_coef > 1.52:
        wh = (8.0 * math.exp(a_coef)) / max(1e-6, math.exp(2.0 * a_coef) - 2.0)
    else:
        wh = (2.0 / math.pi) * (
            b_coef
            - 1.0
            - math.log(max(1.05, 2.0 * b_coef - 1.0))
            + ((er_v - 1.0) / (2.0 * er_v))
            * (math.log(max(1.05, b_coef - 1.0)) + 0.39 - 0.61 / er_v)
        )
    wh = max(0.08, min(12.0, wh))
    er_eff = 0.5 * (er_v + 1.0) + 0.5 * (er_v - 1.0) / math.sqrt(1.0 + 12.0 / max(wh, 1e-4))
    return float(wh * h_mm), float(er_eff)


@dataclass(frozen=True)
class Bandstop3DParams:
    """Parametric 3D specification for an N-pole coaxial-notch or microstrip-stub bandstop filter."""

    order: int
    style: BandstopStyle3D = "coax_notch"
    center_freq_mhz: float = 2400.0
    stopband_bw_mhz: float = 80.0
    prototype_g_values: tuple[float, ...] = ()
    z0_ohm: float = 50.0
    housing_material: str = "silver"
    substrate_er: float = 3.55
    substrate_tan_d: float = 0.0027
    substrate_height_mm: float = 0.508
    copper_thickness_mm: float = 0.035

    def __post_init__(self) -> None:
        if self.order < 2 or self.order > 16:
            raise ValueError(f"Bandstop order must be in [2, 16], got {self.order}.")
        if self.style not in ("coax_notch", "microstrip_stub"):
            raise ValueError(f"Unsupported bandstop style: {self.style!r}.")
        if self.center_freq_mhz <= 1.0 or self.stopband_bw_mhz <= 0.0:
            raise ValueError("center_freq_mhz and stopband_bw_mhz must be strictly positive.")
        if self.z0_ohm <= 10.0 or self.z0_ohm >= 200.0:
            raise ValueError("z0_ohm must be in (10, 200) Ohm.")


def _resolve_g_values(params: Bandstop3DParams) -> tuple[float, ...]:
    n = int(params.order)
    if len(params.prototype_g_values) == n:
        return tuple(max(0.2, float(g)) for g in params.prototype_g_values)
    # Symmetric Chebyshev fallback prototype g_k ~ 1.0..1.8
    return tuple(
        round(1.0 + 0.55 * math.sin(math.pi * (k + 0.5) / max(1, n)), 4)
        for k in range(n)
    )


def _solve_combline_notch_rod_length_mm(
    *,
    f0_mhz: float,
    cav_w_mm: float,
    cav_h_mm: float,
    rod_d_mm: float,
    screw_r_mm: float,
    screw_depth_frac: float = 0.35,
) -> tuple[float, float]:
    """Solve physical combline foreshortening Z0_cav * tan(beta * rod_l) = 1 / (omega0 * C_top) across [100 MHz, 180 GHz]."""
    eps0 = 8.854187817e-12
    eta0 = 376.730313668
    c0_m_s = 299_792_458.0
    f_hz = float(f0_mhz) * 1e6
    omega0 = 2.0 * math.pi * f_hz
    beta_per_mm = (2.0 * math.pi * float(f0_mhz)) / C0_MM_MHZ

    # Square-cavity conformal equivalent coaxial bore b_eq = 1.079 * cav_w
    eff_outer_mm = 1.079 * float(cav_w_mm)
    z0_cav = (eta0 / (2.0 * math.pi)) * math.log(max(1.15, eff_outer_mm / float(rod_d_mm)))
    r_rod_m = 0.5 * float(rod_d_mm) * 1e-3
    top_area_m2 = math.pi * r_rod_m * r_rod_m
    rod_perim_m = 2.0 * math.pi * r_rod_m
    s_wall_m = max(1e-6, 0.5 * max(0.02 * eff_outer_mm, eff_outer_mm - float(rod_d_mm)) * 1e-3)
    r_s_m = max(1e-6, float(screw_r_mm) * 1e-3)
    a_screw_m2 = math.pi * r_s_m * r_s_m
    a_s_eff = (
        min(max(top_area_m2, math.sqrt(top_area_m2 * a_screw_m2)), 1.35 * top_area_m2)
        if a_screw_m2 > top_area_m2
        else a_screw_m2
    )

    def _c_top_farad(gap_mm: float) -> float:
        g_m = max(1e-8, gap_mm * 1e-3)
        d_m = max(0.0, screw_depth_frac * gap_mm) * 1e-3
        g_s = max(1e-8, g_m - d_m)
        g_eff = g_s + 0.20 * r_s_m
        g_m_eff = g_m + 0.20 * r_s_m
        delta_c_screw = (
            eps0
            * (
                a_s_eff * max(0.0, (1.0 / g_eff) - (1.0 / g_m_eff))
                + 0.85 * r_s_m * math.log(1.0 + (2.0 * d_m) / (g_eff + 0.5 * r_s_m))
            )
            if d_m > 0.0
            else 0.0
        )
        # Match canonical Whinnery-Jamieson / Marcuvitz / Somlo coaxial open-end capacitance
        cf_norm = 0.5083 + (2.0 / math.pi) * math.log(1.0 + 0.3825 * (s_wall_m / g_m))
        c_open = eps0 * top_area_m2 / g_m + eps0 * rod_perim_m * cf_norm
        return c_open + delta_c_screw

    min_gap_mm = max(0.008, min(0.45, 0.015 * float(cav_h_mm)))
    max_qtr_mm = 0.995 * (c0_m_s / (4.0 * f_hz)) * 1e3
    l_lo = max(0.02 * float(cav_h_mm), 1e-4)
    l_hi = min(float(cav_h_mm) - min_gap_mm, max_qtr_mm)
    if l_hi <= l_lo:
        rod_l = max(1e-4, 0.85 * float(cav_h_mm))
        return round(rod_l, 5), round(screw_depth_frac * max(1e-4, float(cav_h_mm) - rod_l), 5)

    def _residual(l_mm: float) -> float:
        theta = beta_per_mm * l_mm
        gap = max(1e-6, float(cav_h_mm) - l_mm)
        return math.cos(theta) - (omega0 * z0_cav * _c_top_farad(gap)) * math.sin(theta)

    r_lo = _residual(l_lo)
    r_hi = _residual(l_hi)
    if r_lo <= 0.0:
        rod_l = l_lo
    elif r_hi >= 0.0:
        rod_l = l_hi
    else:
        a, b = l_lo, l_hi
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _residual(mid) > 0.0:
                a = mid
            else:
                b = mid
        rod_l = 0.5 * (a + b)

    gap_final = max(min_gap_mm, float(cav_h_mm) - rod_l)
    screw_depth = screw_depth_frac * gap_final
    return round(rod_l, 5), round(screw_depth, 5)


def _build_coax_notch_model(params: Bandstop3DParams) -> Filter3DModel:
    """Build watertight 50-Ohm coaxial through-line + N alternating side-coupled combline notch cavities."""
    n = int(params.order)
    f0 = float(params.center_freq_mhz)
    fbw = max(0.002, min(0.45, float(params.stopband_bw_mhz) / f0))
    lam0 = C0_MM_MHZ / f0
    g_vals = _resolve_g_values(params)

    # Wavelength-scaled combline cavity & 50-Ohm rectangular coaxial through-line bus across [100 MHz, 180 GHz]
    bus_w = round(0.095 * lam0, 5)
    cav_w = round(0.14 * lam0, 5)
    cav_h = round(0.24 * lam0, 5)
    tw = round(max(0.04, min(12.0, 0.14 * cav_w)), 5)
    ti = round(max(0.03, min(8.0, 0.11 * cav_w)), 5)

    # Quarter-wave pitch along bus; alternating +Y/-Y cavities avoid physical collision!
    pitch_x = round(max(0.58 * (cav_w + tw), min(0.25 * lam0, 2.2 * cav_w)), 5)
    # Ensure same-side neighboring cavities (spaced by 2*pitch_x) always have non-overlapping walls
    same_side_gap = 2.0 * pitch_x - cav_w
    tw_cav_x = round(min(tw, max(0.02, 0.45 * same_side_gap)), 5)

    end_lead = round(max(0.55 * cav_w + tw_cav_x, 0.8 * bus_w), 5)
    x_first = -0.5 * (n - 1) * pitch_x
    x_last = +0.5 * (n - 1) * pitch_x
    bus_x0 = x_first - end_lead
    bus_x1 = x_last + end_lead
    by0 = -0.5 * bus_w
    by1 = +0.5 * bus_w

    # 50-Ohm coaxial bus center conductor & end-wall SMA/mmWave feedthrough
    z_bus = round(min(0.42 * cav_h, 0.5 * bus_w), 5)
    r_bus_rod = round(min(0.22 * bus_w, 0.36 * z_bus, 0.22 * (cav_h - z_bus)), 5)
    ptfe_50_ratio = math.exp(-50.0 * math.sqrt(2.1) / 59.9584916)
    z_port_margin = min(0.20, 0.15 * min(z_bus, cav_h - z_bus))
    r_ptfe_lim = max(
        0.015,
        min(
            0.38 * bus_w,
            z_bus - z_port_margin,
            cav_h - z_bus - z_port_margin,
            max(2.05, 0.04 * bus_w),
        ),
    )
    r_pin = min(r_bus_rod, ptfe_50_ratio * r_ptfe_lim)
    r_ptfe = r_pin / ptfe_50_ratio
    barrel_wall = min(0.30, max(0.015, 0.35 * r_ptfe))
    port_r = max(r_ptfe + barrel_wall, min(max(2.6, 0.06 * bus_w), 0.46 * bus_w))
    barrel_len = round(max(min(1.5, 0.45 * bus_w), min(5.5, 0.45 * bus_w)), 5)

    rod_d = round(0.28 * cav_w, 5)
    rod_r = 0.5 * rod_d
    screw_r = round(min(0.42 * rod_r, max(min(0.25, 0.06 * cav_w), 0.08 * cav_w)), 5)
    rod_l, screw_depth = _solve_combline_notch_rod_length_mm(
        f0_mhz=f0,
        cav_w_mm=cav_w,
        cav_h_mm=cav_h,
        rod_d_mm=rod_d,
        screw_r_mm=screw_r,
        screw_depth_frac=0.35,
    )
    bore_pad = min(0.02, 0.08 * screw_r)
    screw_bore_r = screw_r / math.cos(math.pi / 16.0) + bore_pad
    z_lid_top = cav_h + tw
    nut_h = min(1.2, max(min(0.45, 0.4 * tw), 0.4 * tw))
    z_nut_1 = z_lid_top + nut_h
    z_shaft_top = z_nut_1 + min(0.8, max(0.03, 1.1 * screw_r))
    r_hex = screw_r * 1.65

    metal_color = "#cbd5e1" if params.housing_material == "silver" else "#d97706"
    lid_color = "#94a3b8"
    iris_color = "#e2e8f0"
    post_color = "#f59e0b"

    parts: list[PartMesh3D] = []

    # 1. Central Bus Floor, Removable Top Lid, Perforated End Walls, and 50-Ohm Through-Line Bus Rod
    parts.append(
        _make_part(
            part_id="bs_bus_floor",
            name="Bandstop 50-Ohm Through-Line Floor",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            primitives=[
                BoxPrimitive3D(bus_x0 - tw, by0 - ti, -tw, bus_x1 + tw, by1 + ti, 0.0, dxf_layer="OUTLINE")
            ],
        )
    )
    parts.append(
        _make_part(
            part_id="bs_bus_lid",
            name="Bandstop 50-Ohm Through-Line Top Cover",
            category="lid",
            material=params.housing_material,
            color=lid_color,
            cutaway_hide=True,
            primitives=[
                BoxPrimitive3D(
                    bus_x0 - tw, by0 - ti, cav_h, bus_x1 + tw, by1 + ti, cav_h + tw, dxf_layer="OUTLINE", dxf_emit=False
                )
            ],
        )
    )
    for w_tag, x0_w, x1_w in (("x_neg", bus_x0 - tw, bus_x0), ("x_pos", bus_x1, bus_x1 + tw)):
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix=f"bs_bus_endwall_{w_tag}",
            name_prefix=f"Bandstop Bus End Wall ({w_tag})",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            axis="x",
            u_min=by0 - ti,
            u_max=by1 + ti,
            v_min=0.0,
            v_max=cav_h,
            w_min=x0_w,
            w_max=x1_w,
            holes_uvr=[(0.0, z_bus, r_ptfe)],
            dxf_layer="CAVITY_WALLS",
        )
    parts.append(
        _make_part(
            part_id="bs_through_bus_rod",
            name="50-Ohm Coaxial Through-Line Bus Bar",
            category="port",
            material="gold",
            color="#facc15",
            primitives=[
                CylinderPrimitive3D(
                    center_start=(bus_x0, 0.0, z_bus),
                    axis="x",
                    length=bus_x1 - bus_x0,
                    radius=r_bus_rod,
                    segments=20,
                    dxf_layer="RESONATORS",
                )
            ],
        )
    )

    # Port 1 (-X) and Port 2 (+X) hollow annular coaxial barrels, PTFE insulators, and feed pins
    for p_idx, (px_out, px_in, ext_dir) in enumerate(((bus_x0 - tw, bus_x0, -1.0), (bus_x1 + tw, bus_x1, +1.0)), start=1):
        x_b0 = (px_out - barrel_len) if ext_dir < 0 else px_out
        x_p0 = (px_out - barrel_len) if ext_dir < 0 else px_in
        parts.append(
            _make_part(
                part_id=f"bs_port{p_idx}_barrel",
                name=f"Bandstop Port {p_idx} SMA Coaxial Barrel",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(x_b0, 0.0, z_bus),
                        axis="x",
                        length=barrel_len,
                        r_inner=r_ptfe,
                        r_outer=port_r,
                        segments=18,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"bs_port{p_idx}_ptfe",
                name=f"Bandstop Port {p_idx} PTFE Insulator",
                category="substrate",
                material="ptfe",
                color="#f8fafc",
                opacity=0.82,
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(x_p0, 0.0, z_bus),
                        axis="x",
                        length=barrel_len + tw,
                        r_inner=r_pin,
                        r_outer=r_ptfe,
                        segments=18,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"bs_port{p_idx}_pin",
                name=f"Bandstop Port {p_idx} Coaxial Feed Pin",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(x_p0, 0.0, z_bus),
                        axis="x",
                        length=barrel_len + tw,
                        radius=r_pin,
                        segments=14,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )

    # 2. Alternating +Y / -Y Side-Coupled Notch Cavities + Partitioned Bus Sidewalls
    pos_spans: list[tuple[float, float]] = []
    neg_spans: list[tuple[float, float]] = []
    cav_centers_xy: list[tuple[float, float]] = []
    iris_widths: list[float] = []
    bus_domain_box = [
        round(bus_x0 - tw, 5),
        round(by0 - ti, 5),
        round(-tw, 5),
        round(bus_x1 + tw, 5),
        round(by1 + ti, 5),
        round(cav_h + tw, 5),
    ]
    notch_cavity_boxes: list[list[float]] = []

    for k in range(n):
        cx = x_first + k * pitch_x
        side = 1.0 if (k % 2 == 0) else -1.0
        cx0, cx1 = cx - 0.5 * cav_w, cx + 0.5 * cav_w
        if side > 0:
            pos_spans.append((cx0, cx1))
            y_sep0, y_sep1 = by1, by1 + ti
            y_cav0, y_cav1 = y_sep1, y_sep1 + cav_w
            y_out0, y_out1 = y_cav1, y_cav1 + tw
            notch_cavity_boxes.append(
                [
                    round(cx0 - tw_cav_x, 5),
                    round(y_sep0, 5),
                    round(-tw, 5),
                    round(cx1 + tw_cav_x, 5),
                    round(y_out1, 5),
                    round(cav_h + tw, 5),
                ]
            )
        else:
            neg_spans.append((cx0, cx1))
            y_sep0, y_sep1 = by0 - ti, by0
            y_cav0, y_cav1 = y_sep0 - cav_w, y_sep0
            y_out0, y_out1 = y_cav0 - tw, y_cav0
            notch_cavity_boxes.append(
                [
                    round(cx0 - tw_cav_x, 5),
                    round(y_out0, 5),
                    round(-tw, 5),
                    round(cx1 + tw_cav_x, 5),
                    round(y_sep1, 5),
                    round(cav_h + tw, 5),
                ]
            )
        cy = 0.5 * (y_cav0 + y_cav1)
        cav_centers_xy.append((round(cx, 4), round(cy, 4)))

        # Side coupling iris width scaled monotonically with sqrt(fbw / g_k)
        k_coup = math.sqrt(fbw / max(0.25, g_vals[k]))
        w_ir = round(max(0.22 * cav_w, min(0.74 * cav_w, cav_w * (0.24 + 0.85 * k_coup))), 3)
        iris_widths.append(w_ir)

        # Coupling iris septum fins between 50-Ohm bus and notch cavity k
        parts.append(
            _make_part(
                part_id=f"bs_iris_{k + 1}",
                name=f"Notch Cavity {k + 1} Bus Coupling Iris (w={w_ir:.2f} mm)",
                category="iris_wall",
                material=params.housing_material,
                color=iris_color,
                primitives=[
                    BoxPrimitive3D(cx0, y_sep0, 0.0, cx - 0.5 * w_ir, y_sep1, cav_h, dxf_layer="CAVITY_WALLS"),
                    BoxPrimitive3D(cx + 0.5 * w_ir, y_sep0, 0.0, cx1, y_sep1, cav_h, dxf_layer="CAVITY_WALLS"),
                ],
            )
        )

        # Cavity outer walls (left, right, outer end, floor) as separate watertight solids — zero shared seams!
        for w_sub, w_lbl, w_prim in (
            ("wall_l", "Left Wall", BoxPrimitive3D(cx0 - tw_cav_x, y_cav0, 0.0, cx0, y_cav1, cav_h, dxf_layer="CAVITY_WALLS")),
            ("wall_r", "Right Wall", BoxPrimitive3D(cx1, y_cav0, 0.0, cx1 + tw_cav_x, y_cav1, cav_h, dxf_layer="CAVITY_WALLS")),
            ("wall_end", "Outer End Wall", BoxPrimitive3D(cx0 - tw_cav_x, y_out0, 0.0, cx1 + tw_cav_x, y_out1, cav_h, dxf_layer="CAVITY_WALLS")),
            (
                "floor",
                "Floor",
                BoxPrimitive3D(
                    cx0 - tw_cav_x, min(y_cav0, y_out0), -tw, cx1 + tw_cav_x, max(y_cav1, y_out1), 0.0, dxf_layer="OUTLINE"
                ),
            ),
        ):
            parts.append(
                _make_part(
                    part_id=f"bs_cav_{k + 1}_{w_sub}",
                    name=f"Notch Cavity {k + 1} {w_lbl}",
                    category="housing",
                    material=params.housing_material,
                    color=metal_color,
                    cutaway_hide=(w_sub in ("wall_l", "wall_r") or (side < 0 and w_sub == "wall_end")),
                    primitives=[w_prim],
                )
            )
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix=f"bs_cav_{k + 1}_lid",
            name_prefix=f"Notch Cavity {k + 1} Top Cover",
            category="lid",
            material=params.housing_material,
            color=lid_color,
            axis="z",
            u_min=cx0 - tw_cav_x,
            u_max=cx1 + tw_cav_x,
            v_min=min(y_cav0, y_out0),
            v_max=max(y_cav1, y_out1),
            w_min=cav_h,
            w_max=cav_h + tw,
            holes_uvr=[(cx, cy, screw_bore_r)],
            opacity=0.34,
            cutaway_hide=True,
            dxf_layer="OUTLINE",
            dxf_emit=False,
        )

        # Combline quarter-wave notch resonator post + top tuning screw extending through lid with hex locknut
        parts.append(
            _make_part(
                part_id=f"bs_resonator_{k + 1}",
                name=f"Notch Combline Resonator {k + 1} (L={rod_l:.2f} mm)",
                category="resonator",
                material="silver",
                color=post_color,
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(cx, cy, 0.0),
                        axis="z",
                        length=rod_l,
                        radius=rod_r,
                        segments=24,
                        dxf_layer="RESONATORS",
                    )
                ],
            )
        )
        z_screw_tip = cav_h - screw_depth
        parts.append(
            _make_part(
                part_id=f"bs_tuning_screw_{k + 1}",
                name=f"Notch Cavity {k + 1} Tuning Screw",
                category="tuning_screw",
                material="brass",
                color="#eab308",
                cutaway_hide=False,
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(cx, cy, z_screw_tip),
                        axis="z",
                        length=z_lid_top - z_screw_tip,
                        radius=screw_r,
                        segments=16,
                        dxf_layer="TUNING_SCREWS",
                        dxf_emit=False,
                    ),
                    PolygonPrismPrimitive3D(
                        points_xy=_hex_polygon_xy(cx, cy, r_hex),
                        z_min=z_lid_top,
                        z_max=z_nut_1,
                        dxf_layer="TUNING_SCREWS",
                        dxf_emit=False,
                    ),
                    CylinderPrimitive3D(
                        center_start=(cx, cy, z_nut_1),
                        axis="z",
                        length=z_shaft_top - z_nut_1,
                        radius=screw_r,
                        segments=16,
                        dxf_layer="TUNING_SCREWS",
                        dxf_emit=False,
                    ),
                ],
            )
        )

    # 3. Solid Bus Sidewalls filling gaps strictly between cavity apertures on +Y and -Y
    for side_tag, y_w0, y_w1, spans in (
        ("pos_y", by1, by1 + ti, sorted(pos_spans)),
        ("neg_y", by0 - ti, by0, sorted(neg_spans)),
    ):
        is_neg_y_bus = side_tag == "neg_y"
        cursor = bus_x0
        seg_idx = 0
        for sx0, sx1 in spans:
            if sx0 - cursor > 1e-4:
                seg_idx += 1
                parts.append(
                    _make_part(
                        part_id=f"bs_bus_wall_{side_tag}_{seg_idx}",
                        name=f"Bus Side Wall ({side_tag}) Seg {seg_idx}",
                        category="housing",
                        material=params.housing_material,
                        color=metal_color,
                        cutaway_hide=is_neg_y_bus,
                        primitives=[BoxPrimitive3D(cursor, y_w0, 0.0, sx0, y_w1, cav_h, dxf_layer="CAVITY_WALLS")],
                    )
                )
            cursor = max(cursor, sx1)
        if bus_x1 - cursor > 1e-4:
            seg_idx += 1
            parts.append(
                _make_part(
                    part_id=f"bs_bus_wall_{side_tag}_{seg_idx}",
                    name=f"Bus Side Wall ({side_tag}) Seg {seg_idx}",
                    category="housing",
                    material=params.housing_material,
                    color=metal_color,
                    cutaway_hide=is_neg_y_bus,
                    primitives=[BoxPrimitive3D(cursor, y_w0, 0.0, bus_x1, y_w1, cav_h, dxf_layer="CAVITY_WALLS")],
                )
            )

    bbox = _compute_model_bbox(parts)
    x_port1 = round(bus_x0 - tw - barrel_len, 5)
    x_port2 = round(bus_x1 + tw + barrel_len, 5)
    return Filter3DModel(
        filter_kind="bandstop_notch",
        order=n,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "style": "coax_notch",
            "housing_material": params.housing_material,
            "center_freq_mhz": f0,
            "stopband_bw_mhz": float(params.stopband_bw_mhz),
            "bus_width_mm": bus_w,
            "cavity_width_mm": cav_w,
            "cavity_height_mm": cav_h,
            "wall_thickness_mm": tw,
            "quarter_wave_pitch_mm": pitch_x,
            "rod_diameter_mm": rod_d,
            "rod_length_mm": rod_l,
            "tuning_screw_diameter_mm": round(2.0 * screw_r, 5),
            "tuning_screw_depths_mm": [screw_depth] * n,
            "iris_widths_mm": iris_widths,
            "cavity_centers_xy_mm": cav_centers_xy,
            "domain_boxes_mm": [bus_domain_box, *notch_cavity_boxes],
            "coax_feedthroughs": [
                {
                    "port": 1,
                    "x_wall": [round(bus_x0 - tw, 5), round(bus_x0, 5)],
                    "y_mm": 0.0,
                    "z_mm": z_bus,
                    "r_ptfe_mm": round(r_ptfe, 5),
                    "r_pin_mm": round(r_pin, 5),
                },
                {
                    "port": 2,
                    "x_wall": [round(bus_x1, 5), round(bus_x1 + tw, 5)],
                    "y_mm": 0.0,
                    "z_mm": z_bus,
                    "r_ptfe_mm": round(r_ptfe, 5),
                    "r_pin_mm": round(r_pin, 5),
                },
            ],
            "port_specs": [
                {
                    "port": 1,
                    "name": "Port1",
                    "kind": "coax",
                    "axis": "x",
                    "sign": -1.0,
                    "center_mm": [x_port1, 0.0, z_bus],
                    "pin_radius_mm": round(r_pin, 5),
                    "diel_radius_mm": round(r_ptfe, 5),
                    "r_inner_mm": round(r_pin, 5),
                    "r_outer_mm": round(r_ptfe, 5),
                    "er": 2.1,
                },
                {
                    "port": 2,
                    "name": "Port2",
                    "kind": "coax",
                    "axis": "x",
                    "sign": 1.0,
                    "center_mm": [x_port2, 0.0, z_bus],
                    "pin_radius_mm": round(r_pin, 5),
                    "diel_radius_mm": round(r_ptfe, 5),
                    "r_inner_mm": round(r_pin, 5),
                    "r_outer_mm": round(r_ptfe, 5),
                    "er": 2.1,
                },
            ],
        },
    )


def _hammerstad_open_end_delta_l(w_mm: float, h_mm: float, er_eff: float) -> float:
    """Hammerstad-Bekkadal microstrip open-end capacitive fringing extension Delta_L (mm)."""
    wh = max(0.05, float(w_mm) / max(1e-4, float(h_mm)))
    ee = max(1.01, float(er_eff))
    num = (ee + 0.3) * (wh + 0.264)
    den = max(1e-6, (ee - 0.258) * (wh + 0.8))
    return float(0.412 * h_mm * (num / den))


def _solve_series_cap_stub_chi(rho_slope: float) -> float:
    """Solve Matthaei series-capacitively-coupled open-stub slope ratio equation for chi = omega0 * C_c * Z_r.

    Normalized reactance slope ratio relative to a direct quarter-wave open stub (pi/4 * Z_r):
        (2 / pi) * [ 1 / chi + (pi - atan(chi)) * (1 + 1 / chi^2) ] == rho_slope  (for rho_slope > 1).
    Strictly monotonically decreasing on (0, +inf) with limits +inf at 0+ and 1.0 at +inf.
    """
    rho = max(1.0 + 1e-6, float(rho_slope))

    def _lhs(chi_v: float) -> float:
        inv = 1.0 / max(chi_v, 1e-12)
        return (2.0 / math.pi) * (inv + (math.pi - math.atan(chi_v)) * (1.0 + inv * inv))

    lo = min(1e-4, 0.5 / math.sqrt(rho))
    while _lhs(lo) <= rho and lo > 1e-9:
        lo *= 0.25
    hi = max(50.0, 4.0 / max(1e-4, rho - 1.0))
    while _lhs(hi) >= rho and hi < 1e8:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _lhs(mid) > rho:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _build_microstrip_stub_bandstop_model(params: Bandstop3DParams) -> Filter3DModel:
    """Build watertight 50-Ohm microstrip through-line + N alternating shunt/gap-coupled notch stubs."""
    n = int(params.order)
    f0 = float(params.center_freq_mhz)
    bw_mhz = float(params.stopband_bw_mhz)
    fbw = max(1e-4, min(0.60, bw_mhz / f0))
    er = max(1.05, float(params.substrate_er))
    h_sub = max(0.10, float(params.substrate_height_mm))
    t_cu = max(0.008, float(params.copper_thickness_mm))
    z0 = float(params.z0_ohm)
    z_max_ohm = 125.0
    g_vals = _resolve_g_values(params)

    w50, er_eff50 = _microstrip_width_and_ereff(z0, h_sub, er)
    lam_g50 = (C0_MM_MHZ / f0) / math.sqrt(er_eff50)
    pitch_x = round(max(1.5 * w50, 0.25 * lam_g50), 4)
    lead_x = round(max(2.0 * w50, 0.12 * lam_g50), 4)

    eps0_f_per_mm = 8.854187817e-15
    omega0 = 2.0 * math.pi * f0 * 1e6

    def _c_edge_f_per_mm(g_mm: float) -> float:
        g_v = max(0.03, float(g_mm))
        return eps0_f_per_mm * er_eff50 * (
            0.55 * (t_cu / g_v) + (2.0 / math.pi) * math.log(1.0 + 1.5 * h_sub / g_v) + 0.32
        )

    stub_specs: list[tuple[float, float, float, float, float, float, float, float]] = []
    target_stub_zs: list[float] = []
    sat_indices: list[int] = []
    stub_delta_ls: list[float] = []
    max_y_extent = 0.0
    for k in range(n):
        # Exact target quarter-wave open shunt stub impedance: Z_s = Z0 * 4 / (pi * FBW * g_k)
        z_target = (4.0 * z0) / max(1e-6, math.pi * fbw * g_vals[k])
        target_stub_zs.append(round(z_target, 2))
        is_sat = z_target > z_max_ohm + 1e-9
        if is_sat:
            sat_indices.append(k + 1)

        z_stub = max(22.0, min(z_max_ohm, z_target))
        w_s, _ = _microstrip_width_and_ereff(z_stub, h_sub, er)
        # Keep adjacent same-side stubs cleanly separated and recompute er_eff for actual physical width
        w_s = min(w_s, 0.45 * pitch_x)
        wh_s = max(0.08, w_s / h_sub)
        er_eff_s = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / math.sqrt(1.0 + 12.0 / wh_s)
        lam_g_s = (C0_MM_MHZ / f0) / math.sqrt(er_eff_s)
        l_quarter = 0.25 * lam_g_s
        dl_open = _hammerstad_open_end_delta_l(w_s, h_sub, er_eff_s)

        if not is_sat:
            gap_k = 0.0
            w_pad_k = 0.0
            t_pad_k = 0.0
            theta_deg = 90.0
            l_s = max(0.35 * l_quarter, l_quarter - dl_open)
        else:
            # Matthaei series-capacitively-coupled open-stub design for narrowband high-Z saturation:
            # keeps trace width manufacturable at 125 Ohm while decoupling via gap_k + T-head bar w_pad_k
            # and elongating electrical length theta_0 = pi - atan(chi) in (90, 180) deg.
            rho_k = z_target / z_stub
            chi_k = _solve_series_cap_stub_chi(rho_k)
            c_coup_f = chi_k / (omega0 * z_stub)
            theta_rad = math.pi - math.atan(chi_k)
            theta_deg = math.degrees(theta_rad)

            g_min = max(0.08, min(0.15, 0.25 * h_sub))
            g_max = max(g_min + 0.35, min(1.60, 2.8 * h_sub))
            w_pad_max = max(w_s + 0.30, min(0.68 * pitch_x, 0.18 * lam_g_s))
            w_pad_min = max(w_s + 0.16, min(1.2, 0.30 * w_pad_max))
            c_hi_cap = w_pad_max * _c_edge_f_per_mm(g_min)
            c_lo_cap = w_pad_min * _c_edge_f_per_mm(g_max)
            u_c = max(
                0.0,
                min(
                    1.0,
                    math.log(max(1.0, c_hi_cap / max(c_coup_f, 1e-18)))
                    / max(1e-6, math.log(max(1.05, c_hi_cap / max(c_lo_cap, 1e-18)))),
                ),
            )
            w_pad_k = max(w_s + 0.12, w_pad_max * ((w_pad_min / max(w_pad_max, 1e-4)) ** (0.5 * u_c)))
            target_c_per_mm = c_coup_f / w_pad_k
            g_lo_b, g_hi_b = 0.04, 3.50
            if _c_edge_f_per_mm(g_lo_b) <= target_c_per_mm:
                gap_k = g_lo_b
            elif _c_edge_f_per_mm(g_hi_b) >= target_c_per_mm:
                gap_k = g_hi_b
            else:
                for _ in range(52):
                    g_mid = 0.5 * (g_lo_b + g_hi_b)
                    if _c_edge_f_per_mm(g_mid) > target_c_per_mm:
                        g_lo_b = g_mid
                    else:
                        g_hi_b = g_mid
                gap_k = 0.5 * (g_lo_b + g_hi_b)
            t_pad_k = max(w_s, min(1.5 * h_sub, 0.65 * w50))
            step_foreshorten = 0.18 * t_pad_k * ((w_pad_k / max(w_s, 0.05)) ** 0.25)
            l_phys_tot = (theta_rad / (2.0 * math.pi)) * lam_g_s - dl_open - step_foreshorten
            l_s = max(max(l_quarter, t_pad_k + 0.5), l_phys_tot)

        max_y_extent = max(max_y_extent, gap_k + l_s)
        stub_delta_ls.append(round(dl_open, 4))
        stub_specs.append(
            (
                round(w_s, 4),
                round(l_s, 4),
                round(z_stub, 2),
                round(er_eff_s, 3),
                round(gap_k, 4),
                round(w_pad_k, 4),
                round(t_pad_k, 4),
                round(theta_deg, 2),
            )
        )

    is_saturated = len(sat_indices) > 0
    min_direct_bw_mhz = round(f0 * (4.0 * z0) / (math.pi * z_max_ohm * min(g_vals)), 2)
    warnings: list[str] = []
    if is_saturated:
        warnings.append(
            f"微带直接并联 λg/4 开路枝节目标特征阻抗最高达 {max(target_stub_zs):.1f} Ω（饱和枝节序号 {sat_indices}），"
            f"超出常规 PCB 蚀刻上限 {z_max_ohm:.1f} Ω（直接并联无饱和物理最小阻带带宽 ≥ {min_direct_bw_mhz:.2f} MHz）；"
            "已采用间隙电容耦合 T 型谐振枝节等效设计以实现窄带阻带带宽。"
        )

    x_first = -0.5 * (n - 1) * pitch_x
    x_last = +0.5 * (n - 1) * pitch_x
    board_x0 = x_first - lead_x
    board_x1 = x_last + lead_x
    margin_y = max(2.0, 2.5 * h_sub)
    board_y0 = -(0.5 * w50 + max_y_extent + margin_y)
    board_y1 = +(0.5 * w50 + max_y_extent + margin_y)

    parts: list[PartMesh3D] = [
        _make_part(
            part_id="bs_ms_gnd",
            name="Microstrip Bandstop Bottom Ground Plane",
            category="ground",
            material="copper",
            color="#d97706",
            primitives=[
                BoxPrimitive3D(board_x0, board_y0, -t_cu, board_x1, board_y1, 0.0, dxf_layer="OUTLINE", dxf_emit=False)
            ],
        ),
        _make_part(
            part_id="bs_ms_substrate",
            name=f"Bandstop Dielectric Substrate (er={er:.2f}, h={h_sub:.3f} mm)",
            category="substrate",
            material="rogers",
            color="#065f46",
            opacity=0.72,
            primitives=[
                BoxPrimitive3D(board_x0, board_y0, 0.0, board_x1, board_y1, h_sub, dxf_layer="OUTLINE")
            ],
        ),
        _make_part(
            part_id="bs_ms_through_line",
            name=f"50-Ohm Microstrip Through-Line (w={w50:.3f} mm)",
            category="copper_trace",
            material="copper",
            color="#f59e0b",
            primitives=[
                BoxPrimitive3D(
                    board_x0, -0.5 * w50, h_sub, board_x1, +0.5 * w50, h_sub + t_cu, dxf_layer="COPPER_TOP"
                )
            ],
        ),
    ]

    for k, (w_s, l_s, z_s, _, gap_k, w_pad_k, t_pad_k, theta_deg) in enumerate(stub_specs):
        cx = x_first + k * pitch_x
        if gap_k <= 1e-6 or w_pad_k <= w_s + 1e-4:
            if k % 2 == 0:
                sy0, sy1 = +0.5 * w50, +0.5 * w50 + l_s
            else:
                sy0, sy1 = -(0.5 * w50 + l_s), -0.5 * w50
            parts.append(
                _make_part(
                    part_id=f"bs_ms_stub_{k + 1}",
                    name=f"Quarter-Wave Shunt Notch Stub {k + 1} (Z={z_s:.1f} Ohm, L={l_s:.2f} mm)",
                    category="copper_trace",
                    material="copper",
                    color="#fbbf24",
                    primitives=[
                        BoxPrimitive3D(
                            cx - 0.5 * w_s, sy0, h_sub, cx + 0.5 * w_s, sy1, h_sub + t_cu, dxf_layer="COPPER_TOP"
                        )
                    ],
                )
            )
        else:
            if k % 2 == 0:
                y0 = +0.5 * w50 + gap_k
                y1 = y0 + t_pad_k
                y2 = y0 + l_s
                t_poly = (
                    (cx - 0.5 * w_pad_k, y0),
                    (cx + 0.5 * w_pad_k, y0),
                    (cx + 0.5 * w_pad_k, y1),
                    (cx + 0.5 * w_s, y1),
                    (cx + 0.5 * w_s, y2),
                    (cx - 0.5 * w_s, y2),
                    (cx - 0.5 * w_s, y1),
                    (cx - 0.5 * w_pad_k, y1),
                )
            else:
                y0 = -(0.5 * w50 + gap_k)
                y1 = y0 - t_pad_k
                y2 = y0 - l_s
                t_poly = (
                    (cx - 0.5 * w_s, y2),
                    (cx + 0.5 * w_s, y2),
                    (cx + 0.5 * w_s, y1),
                    (cx + 0.5 * w_pad_k, y1),
                    (cx + 0.5 * w_pad_k, y0),
                    (cx - 0.5 * w_pad_k, y0),
                    (cx - 0.5 * w_pad_k, y1),
                    (cx - 0.5 * w_s, y1),
                )
            parts.append(
                _make_part(
                    part_id=f"bs_ms_stub_{k + 1}",
                    name=(
                        f"Gap-Coupled Notch Resonator {k + 1} "
                        f"(gap={gap_k:.3f} mm, pad={w_pad_k:.2f} mm, L={l_s:.2f} mm, θ={theta_deg:.1f}°)"
                    ),
                    category="copper_trace",
                    material="copper",
                    color="#fbbf24",
                    primitives=[
                        PolygonPrismPrimitive3D(
                            points_xy=t_poly,
                            z_min=h_sub,
                            z_max=h_sub + t_cu,
                            dxf_layer="COPPER_TOP",
                        )
                    ],
                )
            )

    bbox = _compute_model_bbox(parts)
    return Filter3DModel(
        filter_kind="bandstop_notch",
        order=n,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "style": "microstrip_stub",
            "implementation_style": "microstrip_stub",
            "board_bounds_xy_mm": [
                [round(board_x0, 5), round(board_y0, 5)],
                [round(board_x1, 5), round(board_y1, 5)],
            ],
            "center_freq_mhz": f0,
            "stopband_bw_mhz": float(params.stopband_bw_mhz),
            "z0_ohm": z0,
            "substrate_er": er,
            "substrate_tan_d": float(params.substrate_tan_d),
            "substrate_height_mm": h_sub,
            "copper_thickness_mm": t_cu,
            "feed_width_mm": round(w50, 4),
            "quarter_wave_pitch_mm": pitch_x,
            "stub_widths_mm": [s[0] for s in stub_specs],
            "stub_lengths_mm": [s[1] for s in stub_specs],
            "stub_open_end_delta_l_mm": stub_delta_ls,
            "stub_impedances_ohm": [s[2] for s in stub_specs],
            "target_stub_impedances_ohm": target_stub_zs,
            "max_stub_impedance_ohm": z_max_ohm,
            "microstrip_stub_saturated": is_saturated,
            "impedance_saturated": is_saturated,
            "saturated_stub_indices": sat_indices,
            "min_realizable_direct_stub_bw_mhz": min_direct_bw_mhz,
            "coupling_mode": "capacitive_gap_coupled" if is_saturated else "direct_shunt",
            "stub_coupling_gaps_mm": [s[4] for s in stub_specs],
            "stub_coupling_pad_widths_mm": [s[5] for s in stub_specs],
            "stub_coupling_pad_depths_mm": [s[6] for s in stub_specs],
            "stub_electrical_lengths_deg": [s[7] for s in stub_specs],
            "warnings": warnings,
            "port_specs": [
                {
                    "port": 1,
                    "name": "Port1",
                    "kind": "microstrip",
                    "side": "-x",
                    "x_edge": round(board_x0, 5),
                    "y_center": 0.0,
                    "axis": "x",
                    "sign": -1.0,
                    "center_mm": [round(board_x0, 5), 0.0, round(0.5 * h_sub, 5)],
                    "width_mm": round(w50, 4),
                    "height_mm": round(h_sub, 4),
                    "z0_ohm": z0,
                },
                {
                    "port": 2,
                    "name": "Port2",
                    "kind": "microstrip",
                    "side": "+x",
                    "x_edge": round(board_x1, 5),
                    "y_center": 0.0,
                    "axis": "x",
                    "sign": 1.0,
                    "center_mm": [round(board_x1, 5), 0.0, round(0.5 * h_sub, 5)],
                    "width_mm": round(w50, 4),
                    "height_mm": round(h_sub, 4),
                    "z0_ohm": z0,
                },
            ],
        },
    )


def build_bandstop_model(params: Bandstop3DParams) -> Filter3DModel:
    """Build a watertight 3D bandstop / notch filter model (coaxial cavity or microstrip stub)."""
    if params.style == "microstrip_stub":
        return _build_microstrip_stub_bandstop_model(params)
    return _build_coax_notch_model(params)
