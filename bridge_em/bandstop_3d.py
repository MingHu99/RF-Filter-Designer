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
    _append_panel_with_circular_holes,
    _compute_model_bbox,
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


def _build_coax_notch_model(params: Bandstop3DParams) -> Filter3DModel:
    """Build watertight 50-Ohm coaxial through-line + N alternating side-coupled combline notch cavities."""
    n = int(params.order)
    f0 = float(params.center_freq_mhz)
    fbw = max(0.002, min(0.45, float(params.stopband_bw_mhz) / f0))
    lam0 = C0_MM_MHZ / f0
    g_vals = _resolve_g_values(params)

    # Physically scaled combline cavity & 50-Ohm rectangular coaxial through-line bus
    bus_w = round(max(2.4, min(14.0, 0.10 * lam0)), 3)
    cav_w = round(max(2.6, min(26.0, 0.14 * lam0)), 3)
    cav_h = round(max(bus_w + 1.2, min(38.0, 0.21 * lam0)), 3)
    tw = round(max(0.9, min(3.0, 0.14 * cav_w)), 3)
    ti = round(max(0.6, min(2.4, 0.11 * cav_w)), 3)

    # Quarter-wave pitch along bus; alternating +Y/-Y cavities avoid physical collision!
    pitch_x = round(max(0.58 * (cav_w + tw), min(0.25 * lam0, 2.2 * cav_w)), 3)
    # Ensure same-side neighboring cavities (spaced by 2*pitch_x) always have non-overlapping walls
    same_side_gap = 2.0 * pitch_x - cav_w
    tw_cav_x = round(min(tw, max(0.4, 0.45 * same_side_gap)), 3)

    end_lead = round(max(0.55 * cav_w + tw_cav_x, 0.8 * bus_w), 3)
    x_first = -0.5 * (n - 1) * pitch_x
    x_last = +0.5 * (n - 1) * pitch_x
    bus_x0 = x_first - end_lead
    bus_x1 = x_last + end_lead
    by0 = -0.5 * bus_w
    by1 = +0.5 * bus_w

    # 50-Ohm coaxial bus center conductor & end-wall SMA feedthrough
    z_bus = round(min(0.42 * cav_h, 0.5 * bus_w), 3)
    r_bus_rod = round(min(0.22 * bus_w, 0.36 * z_bus, 0.22 * (cav_h - z_bus)), 3)
    ptfe_50_ratio = math.exp(-50.0 * math.sqrt(2.1) / 59.9584916)
    r_ptfe_lim = max(0.18, min(0.38 * bus_w, z_bus - 0.2, cav_h - z_bus - 0.2, 2.05))
    r_pin = min(r_bus_rod, ptfe_50_ratio * r_ptfe_lim)
    r_ptfe = max(0.18, min(r_ptfe_lim, r_pin / ptfe_50_ratio))
    r_pin = r_ptfe * ptfe_50_ratio
    port_r = max(r_ptfe + 0.3, min(2.6, 0.48 * bus_w))
    barrel_len = round(max(1.5, min(5.5, 0.45 * bus_w)), 3)

    rod_d = round(0.28 * cav_w, 3)
    rod_r = 0.5 * rod_d
    rod_l = round(min(cav_h - max(0.45, 0.16 * cav_h), 0.78 * cav_h), 3)
    screw_r = round(min(0.42 * rod_r, max(0.25, 0.08 * cav_w)), 3)
    screw_depth = round(max(0.25, 0.35 * (cav_h - rod_l)), 3)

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

    for k in range(n):
        cx = x_first + k * pitch_x
        side = 1.0 if (k % 2 == 0) else -1.0
        cx0, cx1 = cx - 0.5 * cav_w, cx + 0.5 * cav_w
        if side > 0:
            pos_spans.append((cx0, cx1))
            y_sep0, y_sep1 = by1, by1 + ti
            y_cav0, y_cav1 = y_sep1, y_sep1 + cav_w
            y_out0, y_out1 = y_cav1, y_cav1 + tw
        else:
            neg_spans.append((cx0, cx1))
            y_sep0, y_sep1 = by0 - ti, by0
            y_cav0, y_cav1 = y_sep0 - cav_w, y_sep0
            y_out0, y_out1 = y_cav0 - tw, y_cav0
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
                    primitives=[w_prim],
                )
            )
        parts.append(
            _make_part(
                part_id=f"bs_cav_{k + 1}_lid",
                name=f"Notch Cavity {k + 1} Top Cover",
                category="lid",
                material=params.housing_material,
                color=lid_color,
                cutaway_hide=True,
                primitives=[
                    BoxPrimitive3D(
                        cx0 - tw_cav_x,
                        min(y_cav0, y_out0),
                        cav_h,
                        cx1 + tw_cav_x,
                        max(y_cav1, y_out1),
                        cav_h + tw,
                        dxf_layer="OUTLINE",
                        dxf_emit=False,
                    )
                ],
            )
        )

        # Combline quarter-wave notch resonator post + top tuning screw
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
        parts.append(
            _make_part(
                part_id=f"bs_tuning_screw_{k + 1}",
                name=f"Notch Cavity {k + 1} Tuning Screw",
                category="tuning_screw",
                material="brass",
                color="#eab308",
                cutaway_hide=True,
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(cx, cy, cav_h - screw_depth),
                        axis="z",
                        length=screw_depth,
                        radius=screw_r,
                        segments=16,
                        dxf_layer="TUNING_SCREWS",
                        dxf_emit=False,
                    )
                ],
            )
        )

    # 3. Solid Bus Sidewalls filling gaps strictly between cavity apertures on +Y and -Y
    for side_tag, y_w0, y_w1, spans in (
        ("pos_y", by1, by1 + ti, sorted(pos_spans)),
        ("neg_y", by0 - ti, by0, sorted(neg_spans)),
    ):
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
            "quarter_wave_pitch_mm": pitch_x,
            "rod_length_mm": rod_l,
            "iris_widths_mm": iris_widths,
            "cavity_centers_xy_mm": cav_centers_xy,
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


def _build_microstrip_stub_bandstop_model(params: Bandstop3DParams) -> Filter3DModel:
    """Build watertight 50-Ohm microstrip through-line + N alternating lambda_g/4 open shunt notch stubs."""
    n = int(params.order)
    f0 = float(params.center_freq_mhz)
    fbw = max(0.005, min(0.50, float(params.stopband_bw_mhz) / f0))
    er = max(1.05, float(params.substrate_er))
    h_sub = max(0.10, float(params.substrate_height_mm))
    t_cu = max(0.008, float(params.copper_thickness_mm))
    z0 = float(params.z0_ohm)
    g_vals = _resolve_g_values(params)

    w50, er_eff50 = _microstrip_width_and_ereff(z0, h_sub, er)
    lam_g50 = (C0_MM_MHZ / f0) / math.sqrt(er_eff50)
    pitch_x = round(max(1.5 * w50, 0.25 * lam_g50), 4)
    lead_x = round(max(2.0 * w50, 0.12 * lam_g50), 4)

    stub_specs: list[tuple[float, float, float, float]] = []
    max_stub_l = 0.0
    for k in range(n):
        # Quarter-wave open shunt stub impedance: Z_s = Z0 * 4 / (pi * FBW * g_k)
        z_stub = max(22.0, min(125.0, (4.0 * z0) / max(0.15, math.pi * fbw * g_vals[k])))
        w_s, er_eff_s = _microstrip_width_and_ereff(z_stub, h_sub, er)
        # Keep adjacent same-side stubs cleanly separated
        w_s = min(w_s, 0.45 * pitch_x)
        l_s = 0.25 * (C0_MM_MHZ / f0) / math.sqrt(er_eff_s)
        max_stub_l = max(max_stub_l, l_s)
        stub_specs.append((round(w_s, 4), round(l_s, 4), round(z_stub, 2), round(er_eff_s, 3)))

    x_first = -0.5 * (n - 1) * pitch_x
    x_last = +0.5 * (n - 1) * pitch_x
    board_x0 = x_first - lead_x
    board_x1 = x_last + lead_x
    margin_y = max(2.0, 2.5 * h_sub)
    board_y0 = -(0.5 * w50 + max_stub_l + margin_y)
    board_y1 = +(0.5 * w50 + max_stub_l + margin_y)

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

    for k, (w_s, l_s, z_s, _) in enumerate(stub_specs):
        cx = x_first + k * pitch_x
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
            "stub_impedances_ohm": [s[2] for s in stub_specs],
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
