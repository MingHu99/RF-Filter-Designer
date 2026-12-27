"""3-Port Coaxial Manifold Diplexer 3D CAD Model Builder (P2-1d).

Constructs a watertight, zero-overlap 3-port T-junction coaxial manifold diplexer assembly:
  * Port 1 (Common Antenna Port) feeding a central coaxial star/T-junction manifold block
    with a coaxial feed pin bridging the end wall cleanly into the internal splitter bar
  * Channel 1 (Low-Band, Port 2) combline cavity bank extending along +X at +Y, terminating
    at its own stepped outer wall ``x_lo_1 + tw`` so Port 2 mounts directly on the last cavity
  * Channel 2 (High-Band, Port 3) combline cavity bank extending along +X at -Y, terminating
    at its own stepped outer wall ``x_hi_1 + tw`` so Port 3 mounts directly on the last cavity
  * Removable monolithic top cover plate (``cutaway_hide=True``)

Directly compatible with Three.js 3D preview, ISO 10303-21 STEP export, and AutoCAD R12 DXF export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from bridge_em.geometry_3d import (
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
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


@dataclass(frozen=True)
class Diplexer3DParams:
    """Parametric 3D assembly dimensions for a 3-port coaxial T-junction manifold diplexer."""

    low_order: int
    high_order: int
    low_cavity_width_mm: float
    high_cavity_width_mm: float
    cavity_height_mm: float
    low_rod_diameter_mm: float
    high_rod_diameter_mm: float
    low_rod_lengths_mm: tuple[float, ...]
    high_rod_lengths_mm: tuple[float, ...]
    low_iris_widths_mm: tuple[float, ...]
    high_iris_widths_mm: tuple[float, ...]
    wall_thickness_mm: float = 3.0
    iris_thickness_mm: float = 2.0
    manifold_length_mm: float = 16.0
    low_freq_mhz: float = 1800.0
    high_freq_mhz: float = 2100.0

    def __post_init__(self) -> None:
        if self.low_order < 2 or self.high_order < 2:
            raise ValueError("Both low and high diplexer channel orders must be >= 2.")
        if len(self.low_rod_lengths_mm) != self.low_order or len(self.high_rod_lengths_mm) != self.high_order:
            raise ValueError("Rod length counts must match channel orders.")
        if len(self.low_iris_widths_mm) != self.low_order - 1 or len(self.high_iris_widths_mm) != self.high_order - 1:
            raise ValueError("Iris width counts must equal channel order - 1.")
        if (
            self.low_cavity_width_mm <= 0.8
            or self.high_cavity_width_mm <= 0.8
            or self.cavity_height_mm <= 1.2
            or self.low_rod_diameter_mm <= 0.1
            or self.high_rod_diameter_mm <= 0.1
            or self.wall_thickness_mm <= 0.3
            or self.iris_thickness_mm <= 0.2
            or self.manifold_length_mm <= 1.0
        ):
            raise ValueError("All diplexer geometric dimensions must be strictly positive.")
        if self.low_rod_diameter_mm >= self.low_cavity_width_mm - min(0.5, 0.15 * self.low_cavity_width_mm):
            raise ValueError("low_rod_diameter_mm must stay strictly inside low_cavity_width_mm.")
        if self.high_rod_diameter_mm >= self.high_cavity_width_mm - min(0.5, 0.15 * self.high_cavity_width_mm):
            raise ValueError("high_rod_diameter_mm must stay strictly inside high_cavity_width_mm.")


def build_diplexer_manifold_model(params: Diplexer3DParams) -> Filter3DModel:
    """Build a watertight, zero-overlap 3-port coaxial T-junction diplexer 3D CAD assembly."""
    tw = max(0.8, float(params.wall_thickness_mm))
    ti = max(0.4, float(params.iris_thickness_mm))
    ch = float(params.cavity_height_mm)
    w_lo = float(params.low_cavity_width_mm)
    w_hi = float(params.high_cavity_width_mm)
    n_lo = int(params.low_order)
    n_hi = int(params.high_order)

    len_lo = n_lo * w_lo + (n_lo - 1) * ti
    len_hi = n_hi * w_hi + (n_hi - 1) * ti
    l_man = max(3.5, float(params.manifold_length_mm))

    y_sep = 0.5 * (max(w_lo, w_hi) + tw + min(4.0, 0.25 * max(w_lo, w_hi)))
    x_man_0 = -0.5 * l_man
    x_man_1 = +0.5 * l_man
    x_ch_0 = x_man_1 + ti
    x_lo_1 = x_ch_0 + len_lo
    x_hi_1 = x_ch_0 + len_hi
    x_lo_out = x_lo_1 + tw
    x_hi_out = x_hi_1 + tw
    x_div_end = max(x_lo_1, x_hi_1)
    x_max_out = max(x_lo_out, x_hi_out)

    y_lo_c = +y_sep
    y_hi_c = -y_sep
    y_lo_in_neg = y_lo_c - 0.5 * w_lo
    y_lo_in_pos = y_lo_c + 0.5 * w_lo
    y_hi_in_neg = y_hi_c - 0.5 * w_hi
    y_hi_in_pos = y_hi_c + 0.5 * w_hi
    oy_min = y_hi_in_neg - tw
    oy_max = y_lo_in_pos + tw
    ox_min = x_man_0 - tw

    parts: list[PartMesh3D] = []
    has_stepped_channels = abs(x_lo_out - x_hi_out) > 1e-4
    y_step_split = y_hi_in_pos if x_lo_out >= x_hi_out else y_lo_in_neg

    # 1. CNC machined chassis base floor (split into L-shaped stepped zones when len_lo != len_hi so zero overhang!)
    if not has_stepped_channels:
        parts.append(
            _make_part(
                part_id="diplexer_floor",
                name="Diplexer Monolithic Chassis Floor",
                category="housing",
                material="silver",
                color="#cbd5e1",
                primitives=[BoxPrimitive3D(x_min=ox_min, y_min=oy_min, z_min=-tw, x_max=x_max_out, y_max=oy_max, z_max=0.0, dxf_layer="OUTLINE")],
            )
        )
    else:
        for fl_id, fl_name, fx0, fx1, fy0, fy1 in (
            ("diplexer_floor", "Diplexer Manifold Chassis Floor", ox_min, x_man_1, oy_min, oy_max),
            ("diplexer_floor_low", "Diplexer Low-Band Channel Floor", x_man_1, x_lo_out, y_step_split, oy_max),
            ("diplexer_floor_high", "Diplexer High-Band Channel Floor", x_man_1, x_hi_out, oy_min, y_step_split),
        ):
            parts.append(
                _make_part(
                    part_id=fl_id,
                    name=fl_name,
                    category="housing",
                    material="silver",
                    color="#cbd5e1",
                    primitives=[BoxPrimitive3D(x_min=fx0, y_min=fy0, z_min=-tw, x_max=fx1, y_max=fy1, z_max=0.0, dxf_layer="OUTLINE")],
                )
            )

    # 2. Port tap geometry & circular coaxial feedthrough sizing (strictly watertight 2-manifold bores!)
    def _clamped_rod_len(raw_l: float) -> float:
        return min(ch - min(0.8, 0.15 * ch), max(0.35, float(raw_l)))

    min_end_r_len = min(
        _clamped_rod_len(params.low_rod_lengths_mm[0]),
        _clamped_rod_len(params.low_rod_lengths_mm[-1]),
        _clamped_rod_len(params.high_rod_lengths_mm[0]),
        _clamped_rod_len(params.high_rod_lengths_mm[-1]),
    )
    min_dim = min(w_lo, w_hi, ch)
    min_r_rod = 0.5 * min(float(params.low_rod_diameter_mm), float(params.high_rod_diameter_mm))
    z_tap = min(0.35 * ch, 0.65 * min_end_r_len)
    tbar_hh = min(0.8, 0.20 * ch, 0.28 * min_end_r_len, 0.75 * z_tap)
    max_port_r = 0.46 * min_dim
    port_r = min(2.2, max_port_r, max(min(0.35, 0.36 * min_dim), 0.38 * min_dim))
    # Lock exact 50-Ohm PTFE (er=2.1) coaxial ratio while clamping port_r <= 0.46*min_dim & r_ptfe <= 0.72*port_r
    ptfe_50_ratio = math.exp(-50.0 * math.sqrt(2.1) / 59.9584916)
    port_z_margin = min(0.15, 0.10 * min(z_tap, ch - z_tap))
    r_ptfe_lim = min(
        0.72 * port_r,
        0.38 * min_dim,
        max(0.03, z_tap - port_z_margin),
        max(0.03, ch - z_tap - port_z_margin),
    )
    r_pin = min(0.65, 0.60 * tbar_hh, 0.80 * min_r_rod, ptfe_50_ratio * r_ptfe_lim)
    r_ptfe = r_pin / ptfe_50_ratio
    barrel_wall = min(0.25, max(0.04, 0.35 * r_ptfe))
    port_r = min(max_port_r, max(port_r, min(max_port_r, r_ptfe + barrel_wall), r_ptfe / 0.72))
    barrel_len = min(5.5, max(1.5, 0.35 * max(w_lo, w_hi)))
    tbar_x0 = x_man_0 + max(0.4, min(1.0, 0.25 * l_man))
    tbar_x1 = min(x_man_1 - 0.3, tbar_x0 + max(0.4, min(2.0, 0.30 * l_man)))

    # Outer endwalls with exact watertight circular coaxial through-holes (zero RF short-circuit!)
    for w_tag, x0, x1, y0, y1, yc in (
        ("x_neg", ox_min, x_man_0, oy_min, oy_max, 0.0),
        ("x_pos_low", x_lo_1, x_lo_out, y_lo_in_neg, y_lo_in_pos, y_lo_c),
        ("x_pos_high", x_hi_1, x_hi_out, y_hi_in_neg, y_hi_in_pos, y_hi_c),
    ):
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix=f"diplexer_wall_{w_tag}",
            name_prefix=f"Diplexer Housing Wall ({w_tag})",
            category="housing",
            material="silver",
            color="#cbd5e1",
            axis="x",
            u_min=y0,
            u_max=y1,
            v_min=0.0,
            v_max=ch,
            w_min=x0,
            w_max=x1,
            holes_uvr=[(yc, z_tap, r_ptfe)],
            dxf_layer="CAVITY_WALLS",
        )
    # Solid side walls & split central channel divider (-Y front wall & upper divider marked cutaway_hide=True so rear Low-Band channel & Port 2 tap are unobstructed!)
    z_div_sill = round(max(0.16 * ch, min(0.28 * ch, max(0.08 * ch, z_tap - 1.2 * tbar_hh))), 5)
    for w_tag, w_box, w_hide in (
        (
            "y_pos",
            BoxPrimitive3D(x_min=x_man_0, y_min=y_lo_in_pos, z_min=0.0, x_max=x_lo_out, y_max=oy_max, z_max=ch, dxf_layer="CAVITY_WALLS"),
            False,
        ),
        (
            "y_neg",
            BoxPrimitive3D(x_min=x_man_0, y_min=oy_min, z_min=0.0, x_max=x_hi_out, y_max=y_hi_in_neg, z_max=ch, dxf_layer="CAVITY_WALLS"),
            True,
        ),
        (
            "divider",
            BoxPrimitive3D(x_min=x_man_1, y_min=y_hi_in_pos, z_min=0.0, x_max=x_div_end + tw, y_max=y_lo_in_neg, z_max=z_div_sill, dxf_layer="CAVITY_WALLS"),
            False,
        ),
        (
            "divider_upper",
            BoxPrimitive3D(
                x_min=x_man_1,
                y_min=y_hi_in_pos,
                z_min=z_div_sill,
                x_max=x_div_end + tw,
                y_max=y_lo_in_neg,
                z_max=ch,
                dxf_layer="CAVITY_WALLS",
                dxf_emit=False,
            ),
            True,
        ),
    ):
        parts.append(
            _make_part(
                part_id=f"diplexer_wall_{w_tag}",
                name=f"Diplexer Housing Wall ({w_tag})",
                category="housing",
                material="silver",
                color="#cbd5e1",
                cutaway_hide=w_hide,
                primitives=[w_box],
            )
        )

    # 3. Common Port 1: hollow annular outer coaxial barrel + full-length annular PTFE + butt-joined feed pin
    #    meeting T-junction splitter bar cleanly at x = tbar_x0 + branch conductors to Low/High channel entrances!
    tbar_hw = min(tbar_hh, 0.20 * min(w_lo, w_hi))
    parts.append(
        _make_part(
            part_id="diplexer_port1_common_barrel",
            name="Port 1 Common Antenna Coaxial Outer Barrel",
            category="port",
            material="gold",
            color="#facc15",
            primitives=[
                AnnularCylinderPrimitive3D(
                    center_start=(ox_min - barrel_len, 0.0, z_tap),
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
            part_id="diplexer_port1_ptfe_insulator",
            name="Port 1 Coaxial PTFE Feedthrough Insulator",
            category="substrate",
            material="ptfe",
            color="#f8fafc",
            opacity=0.82,
            primitives=[
                AnnularCylinderPrimitive3D(
                    center_start=(ox_min - barrel_len, 0.0, z_tap),
                    axis="x",
                    length=barrel_len + (x_man_0 - ox_min),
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
            part_id="diplexer_port1_feed_pin",
            name="Port 1 Continuous Coaxial Center Pin",
            category="port",
            material="gold",
            color="#facc15",
            primitives=[
                CylinderPrimitive3D(
                    center_start=(ox_min - barrel_len, 0.0, z_tap),
                    axis="x",
                    length=max(0.2, tbar_x0 - (ox_min - barrel_len)),
                    radius=r_pin,
                    segments=14,
                    dxf_layer="PORTS",
                )
            ],
        )
    )
    parts.append(
        _make_part(
            part_id="diplexer_t_junction_bar",
            name="Internal T-Junction Splitter Bar",
            category="port",
            material="gold",
            color="#facc15",
            primitives=[
                BoxPrimitive3D(
                    x_min=tbar_x0,
                    y_min=y_hi_c - tbar_hw,
                    z_min=z_tap - tbar_hh,
                    x_max=tbar_x1,
                    y_max=y_lo_c + tbar_hw,
                    z_max=z_tap + tbar_hh,
                    dxf_layer="PORTS",
                )
            ],
        )
    )
    # PTFE dielectric standoff supporting the internal T-junction bar flush on the manifold floor
    z_sup_top = z_tap - tbar_hh
    r_sup_post = min(1.2, 0.46 * (tbar_x1 - tbar_x0), 0.90 * max(tbar_hw, r_pin))
    if z_sup_top > 0.02 and r_sup_post > 0.02:
        parts.append(
            _make_part(
                part_id="diplexer_t_junction_support",
                name="Manifold T-Junction PTFE Support Post",
                category="substrate",
                material="ptfe",
                color="#f8fafc",
                opacity=0.86,
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(0.5 * (tbar_x0 + tbar_x1), 0.0, 0.0),
                        axis="z",
                        length=z_sup_top,
                        radius=r_sup_post,
                        segments=18,
                        dxf_layer="PORTS",
                        dxf_emit=False,
                    )
                ],
            )
        )
    for br_tag, br_y_c, br_w_ch, br_d_rod in (
        ("low", y_lo_c, w_lo, float(params.low_rod_diameter_mm)),
        ("high", y_hi_c, w_hi, float(params.high_rod_diameter_mm)),
    ):
        ent_margin = min(0.5, 0.15 * br_w_ch)
        w_ent_br = min(br_w_ch - ent_margin, max(min(0.5, 0.25 * br_w_ch), 0.55 * br_w_ch))
        br_r_rod = 0.5 * br_d_rod
        br_hw = min(tbar_hw, 0.88 * br_r_rod, 0.34 * w_ent_br, max(r_pin, 0.18 * w_ent_br))
        cx_first_br = x_ch_0 + 0.5 * br_w_ch
        u_branch_out = cx_first_br - tbar_x1
        if u_branch_out > br_r_rod + 0.05:
            parts.append(
                _make_part(
                    part_id=f"diplexer_manifold_branch_{br_tag}",
                    name=f"{br_tag.upper()} Band Manifold Branch Feed Conductor",
                    category="port",
                    material="gold",
                    color="#facc15",
                    primitives=[
                        ArcRootArmPrimitive3D(
                            cx=cx_first_br,
                            cy=br_y_c,
                            r_post=br_r_rod,
                            u_outer=u_branch_out,
                            half_width=br_hw,
                            z_min=z_tap - tbar_hh,
                            z_max=z_tap + tbar_hh,
                            outward_dir="-x",
                            post_segments=24,
                            dxf_layer="PORTS",
                        )
                    ],
                )
            )

    # 4. Build both Low-Band (+Y, Port 2) and High-Band (-Y, Port 3) coaxial cavity banks
    lid_holes_xy: list[tuple[float, float, float]] = []
    screw_depths_all: list[float] = []
    z_lid_top = ch + tw
    nut_h = min(1.2, max(0.45, 0.4 * tw))
    z_nut_1 = z_lid_top + nut_h
    channel_specs = (
        ("low", 2, n_lo, w_lo, y_lo_c, params.low_rod_diameter_mm, params.low_rod_lengths_mm, params.low_iris_widths_mm, x_lo_out, "#38bdf8"),
        ("high", 3, n_hi, w_hi, y_hi_c, params.high_rod_diameter_mm, params.high_rod_lengths_mm, params.high_iris_widths_mm, x_hi_out, "#f97316"),
    )
    for ch_tag, p_num, n_ch, w_ch, y_c, d_rod, rod_lens, iris_ws, x_port_face, color in channel_specs:
        screw_r = round(min(0.42 * 0.5 * float(d_rod), max(0.20, 0.08 * w_ch)), 4)
        screw_bore_r = screw_r / math.cos(math.pi / 16.0) + 0.02
        z_shaft_top = z_nut_1 + (0.5 if screw_r < 0.6 else 0.8)
        r_hex = screw_r * 1.65
        # Manifold-to-channel entrance iris septum at [x_man_1, x_ch_0]
        ent_margin = min(0.5, 0.15 * w_ch)
        w_ent = min(w_ch - ent_margin, max(min(0.5, 0.25 * w_ch), 0.55 * w_ch))
        parts.append(
            _make_part(
                part_id=f"diplexer_{ch_tag}_entry_iris_neg",
                name=f"{ch_tag.upper()} Band Entrance Iris (-Y)",
                category="iris_wall",
                material="silver",
                color="#94a3b8",
                primitives=[
                    BoxPrimitive3D(x_min=x_man_1, y_min=y_c - 0.5 * w_ch, z_min=0.0, x_max=x_ch_0, y_max=y_c - 0.5 * w_ent, z_max=ch, dxf_layer="CAVITY_WALLS"),
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"diplexer_{ch_tag}_entry_iris_pos",
                name=f"{ch_tag.upper()} Band Entrance Iris (+Y)",
                category="iris_wall",
                material="silver",
                color="#94a3b8",
                primitives=[
                    BoxPrimitive3D(x_min=x_man_1, y_min=y_c + 0.5 * w_ent, z_min=0.0, x_max=x_ch_0, y_max=y_c + 0.5 * w_ch, z_max=ch, dxf_layer="CAVITY_WALLS"),
                ],
            )
        )
        for k in range(n_ch):
            cx = x_ch_0 + (k + 0.5) * w_ch + k * ti
            r_len = _clamped_rod_len(rod_lens[k])
            parts.append(
                _make_part(
                    part_id=f"diplexer_{ch_tag}_res_{k + 1}",
                    name=f"{ch_tag.upper()} Band Resonator {k + 1}",
                    category="resonator",
                    material="silver",
                    color=color,
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(cx, y_c, 0.0),
                            axis="z",
                            length=r_len,
                            radius=0.5 * float(d_rod),
                            segments=24,
                            dxf_layer="RESONATORS",
                        )
                    ],
                )
            )
            top_gap = max(0.16, ch - r_len)
            screw_depth = round(max(0.06, min(0.40 * top_gap, top_gap - 0.08)), 4)
            screw_depths_all.append(screw_depth)
            lid_holes_xy.append((cx, y_c, screw_bore_r))
            z_screw_tip = ch - screw_depth
            parts.append(
                _make_part(
                    part_id=f"dip_{ch_tag}_tuning_screw_{k + 1}",
                    name=f"{ch_tag.upper()} Band Cavity {k + 1} Tuning Screw (d={screw_depth:.2f} mm)",
                    category="tuning_screw",
                    material="brass",
                    color="#eab308",
                    cutaway_hide=False,
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(cx, y_c, z_screw_tip),
                            axis="z",
                            length=z_lid_top - z_screw_tip,
                            radius=screw_r,
                            segments=16,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        ),
                        PolygonPrismPrimitive3D(
                            points_xy=_hex_polygon_xy(cx, y_c, r_hex),
                            z_min=z_lid_top,
                            z_max=z_nut_1,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        ),
                        CylinderPrimitive3D(
                            center_start=(cx, y_c, z_nut_1),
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
            if k < n_ch - 1:
                ir_margin = min(0.4, 0.15 * w_ch)
                iw = min(w_ch - ir_margin, max(min(0.4, 0.20 * w_ch), float(iris_ws[k])))
                ix_a = x_ch_0 + (k + 1) * w_ch + k * ti
                ix_b = ix_a + ti
                parts.append(
                    _make_part(
                        part_id=f"diplexer_{ch_tag}_iris_{k + 1}_{k + 2}_neg",
                        name=f"{ch_tag.upper()} Iris {k + 1}-{k + 2} (-Y, w={iw:.2f} mm)",
                        category="iris_wall",
                        material="silver",
                        color="#94a3b8",
                        primitives=[
                            BoxPrimitive3D(x_min=ix_a, y_min=y_c - 0.5 * w_ch, z_min=0.0, x_max=ix_b, y_max=y_c - 0.5 * iw, z_max=ch, dxf_layer="CAVITY_WALLS"),
                        ],
                    )
                )
                parts.append(
                    _make_part(
                        part_id=f"diplexer_{ch_tag}_iris_{k + 1}_{k + 2}_pos",
                        name=f"{ch_tag.upper()} Iris {k + 1}-{k + 2} (+Y, w={iw:.2f} mm)",
                        category="iris_wall",
                        material="silver",
                        color="#94a3b8",
                        primitives=[
                            BoxPrimitive3D(x_min=ix_a, y_min=y_c + 0.5 * iw, z_min=0.0, x_max=ix_b, y_max=y_c + 0.5 * w_ch, z_max=ch, dxf_layer="CAVITY_WALLS"),
                        ],
                    )
                )

        # Channel output connector: hollow annular outer barrel + full-length annular PTFE
        # + zero-overlap ArcRootArmPrimitive3D tap saddle mating cleanly against Resonator N + butt-joined pin!
        x_ch_in_wall = x_port_face - tw
        cx_last = x_ch_0 + (n_ch - 0.5) * w_ch + (n_ch - 1) * ti
        r_rod_ch = 0.5 * float(d_rod)
        out_gap = max(0.05, x_ch_in_wall - (cx_last + r_rod_ch))
        u_tap_out = r_rod_ch + min(0.65 * out_gap, max(0.03, out_gap - min(0.15, 0.22 * out_gap)))
        x_tap_joint = cx_last + u_tap_out
        tap_hw = min(0.88 * r_rod_ch, max(1.08 * r_pin, 0.42 * r_rod_ch))
        tap_hh = max(1.05 * r_pin, tbar_hh)
        r_len_last = _clamped_rod_len(rod_lens[-1])
        tap_z1 = min(r_len_last, z_tap + tap_hh)
        tap_z0 = max(0.03, min(z_tap - tap_hh, tap_z1 - 2.05 * r_pin))
        x_port_outer = x_port_face + barrel_len
        parts.append(
            _make_part(
                part_id=f"diplexer_port{p_num}_{ch_tag}_barrel",
                name=f"Port {p_num} ({ch_tag.upper()} Band) Coaxial Outer Barrel",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(x_port_face, y_c, z_tap),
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
                part_id=f"diplexer_port{p_num}_{ch_tag}_ptfe_insulator",
                name=f"Port {p_num} ({ch_tag.upper()} Band) Coaxial PTFE Feedthrough",
                category="substrate",
                material="ptfe",
                color="#f8fafc",
                opacity=0.82,
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(x_ch_in_wall, y_c, z_tap),
                        axis="x",
                        length=tw + barrel_len,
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
                part_id=f"diplexer_port{p_num}_{ch_tag}_tap_arm",
                name=f"Port {p_num} ({ch_tag.upper()} Band) Resonator Tap Saddle Arm",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    ArcRootArmPrimitive3D(
                        cx=cx_last,
                        cy=y_c,
                        r_post=r_rod_ch,
                        u_outer=u_tap_out,
                        half_width=tap_hw,
                        z_min=tap_z0,
                        z_max=tap_z1,
                        outward_dir="+x",
                        post_segments=24,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"diplexer_port{p_num}_{ch_tag}_feed_pin",
                name=f"Port {p_num} ({ch_tag.upper()} Band) Continuous Coaxial Tap Pin",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(x_tap_joint, y_c, z_tap),
                        axis="x",
                        length=max(0.1, x_port_outer - x_tap_joint),
                        radius=r_pin,
                        segments=16,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )

    # 5. Perforated removable top cover plate (split into L-shaped stepped zones when len_lo != len_hi)
    if not has_stepped_channels:
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix="dip_housing_lid",
            name_prefix="Diplexer Removable Top Cover Lid",
            category="lid",
            material="silver",
            color="#94a3b8",
            axis="z",
            u_min=ox_min,
            u_max=x_max_out,
            v_min=oy_min,
            v_max=oy_max,
            w_min=ch,
            w_max=ch + tw,
            holes_uvr=lid_holes_xy,
            opacity=0.34,
            cutaway_hide=True,
            dxf_layer="OUTLINE",
            dxf_emit=False,
        )
    else:
        lo_holes_xy = [(hx, hy, hr) for hx, hy, hr in lid_holes_xy if hy >= y_step_split]
        hi_holes_xy = [(hx, hy, hr) for hx, hy, hr in lid_holes_xy if hy < y_step_split]
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix="dip_housing_lid_manifold",
            name_prefix="Diplexer Manifold Top Cover Lid",
            category="lid",
            material="silver",
            color="#94a3b8",
            axis="z",
            u_min=ox_min,
            u_max=x_man_1,
            v_min=oy_min,
            v_max=oy_max,
            w_min=ch,
            w_max=ch + tw,
            holes_uvr=[],
            opacity=0.34,
            cutaway_hide=True,
            dxf_layer="OUTLINE",
            dxf_emit=False,
        )
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix="dip_housing_lid_low",
            name_prefix="Diplexer Low-Band Top Cover Lid",
            category="lid",
            material="silver",
            color="#94a3b8",
            axis="z",
            u_min=x_man_1,
            u_max=x_lo_out,
            v_min=y_step_split,
            v_max=oy_max,
            w_min=ch,
            w_max=ch + tw,
            holes_uvr=lo_holes_xy,
            opacity=0.34,
            cutaway_hide=True,
            dxf_layer="OUTLINE",
            dxf_emit=False,
        )
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix="dip_housing_lid_high",
            name_prefix="Diplexer High-Band Top Cover Lid",
            category="lid",
            material="silver",
            color="#94a3b8",
            axis="z",
            u_min=x_man_1,
            u_max=x_hi_out,
            v_min=oy_min,
            v_max=y_step_split,
            w_min=ch,
            w_max=ch + tw,
            holes_uvr=hi_holes_xy,
            opacity=0.34,
            cutaway_hide=True,
            dxf_layer="OUTLINE",
            dxf_emit=False,
        )

    bbox = _compute_model_bbox(parts)
    return Filter3DModel(
        filter_kind="diplexer_manifold",
        order=n_lo + n_hi,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "port_count": 3,
            "ports": ["Port 1 (Common Antenna)", "Port 2 (Low Band)", "Port 3 (High Band)"],
            "low_order": n_lo,
            "high_order": n_hi,
            "low_freq_mhz": params.low_freq_mhz,
            "high_freq_mhz": params.high_freq_mhz,
            "cavity_height_mm": ch,
            "tuning_screw_depths_mm": screw_depths_all,
            "coax_feedthroughs": [
                {"port": 1, "x_wall": [round(ox_min, 3), round(x_man_0, 3)], "y_mm": 0.0, "z_mm": round(z_tap, 3), "r_ptfe_mm": round(r_ptfe, 4), "r_pin_mm": round(r_pin, 4)},
                {"port": 2, "x_wall": [round(x_lo_1, 3), round(x_lo_out, 3)], "y_mm": round(y_lo_c, 3), "z_mm": round(z_tap, 3), "r_ptfe_mm": round(r_ptfe, 4), "r_pin_mm": round(r_pin, 4)},
                {"port": 3, "x_wall": [round(x_hi_1, 3), round(x_hi_out, 3)], "y_mm": round(y_hi_c, 3), "z_mm": round(z_tap, 3), "r_ptfe_mm": round(r_ptfe, 4), "r_pin_mm": round(r_pin, 4)},
            ],
            "port_faces_x_mm": {"port1": round(ox_min, 3), "port2": round(x_lo_out, 3), "port3": round(x_hi_out, 3)},
            "domain_boxes_mm": [
                [round(ox_min, 5), round(oy_min, 5), round(-tw, 5), round(x_man_1 + 0.5 * ti, 5), round(oy_max, 5), round(ch + tw, 5)],
                [round(x_man_1, 5), round(y_hi_in_pos, 5), round(-tw, 5), round(x_lo_out, 5), round(oy_max, 5), round(ch + tw, 5)],
                [round(x_man_1, 5), round(oy_min, 5), round(-tw, 5), round(x_hi_out, 5), round(y_lo_in_neg, 5), round(ch + tw, 5)],
            ],
            "envelope_mm": [
                round(x_max_out - ox_min, 2),
                round(oy_max - oy_min, 2),
                round(ch + 2.0 * tw, 2),
            ],
        },
    )
