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
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    PartMesh3D,
    _append_panel_with_circular_holes,
    _compute_model_bbox,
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

    # 1. Unified CNC machined chassis base floor & removable top cover (each stepped cleanly per bank)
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
    parts.append(
        _make_part(
            part_id="diplexer_lid_top",
            name="Diplexer Removable Top Cover Lid",
            category="lid",
            material="silver",
            color="#94a3b8",
            cutaway_hide=True,
            primitives=[BoxPrimitive3D(x_min=ox_min, y_min=oy_min, z_min=ch, x_max=x_max_out, y_max=oy_max, z_max=ch + tw, dxf_layer="OUTLINE", dxf_emit=False)],
        )
    )

    # 2. Port tap geometry & circular coaxial feedthrough sizing (strictly watertight 2-manifold bores!)
    z_tap = 0.35 * ch
    tbar_hh = min(0.8, 0.20 * ch)  # Guarantees z_min = z_tap - tbar_hh >= 0.15 * ch > 0 (zero floor overlap!)
    port_r = min(2.2, max(0.35, 0.28 * min(w_lo, w_hi, ch)))
    # Lock exact 50-Ohm PTFE (er=2.1) coaxial ratio even in compact mmWave diplexers
    ptfe_50_ratio = math.exp(-50.0 * math.sqrt(2.1) / 59.9584916)
    r_ptfe_lim = max(0.18, min(0.75 * port_r, 0.38 * min(w_lo, w_hi, ch), z_tap - 0.15, ch - z_tap - 0.15))
    r_pin = min(0.65, 0.60 * tbar_hh, ptfe_50_ratio * r_ptfe_lim)
    r_ptfe = max(0.18, min(r_ptfe_lim, r_pin / ptfe_50_ratio))
    r_pin = r_ptfe * ptfe_50_ratio
    port_r = max(port_r, r_ptfe + 0.25)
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
    # Solid side walls & central channel divider
    for w_tag, w_box in (
        ("y_pos", BoxPrimitive3D(x_min=x_man_0, y_min=y_lo_in_pos, z_min=0.0, x_max=x_lo_out, y_max=oy_max, z_max=ch, dxf_layer="CAVITY_WALLS")),
        ("y_neg", BoxPrimitive3D(x_min=x_man_0, y_min=oy_min, z_min=0.0, x_max=x_hi_out, y_max=y_hi_in_neg, z_max=ch, dxf_layer="CAVITY_WALLS")),
        ("divider", BoxPrimitive3D(x_min=x_man_1, y_min=y_hi_in_pos, z_min=0.0, x_max=x_div_end + tw, y_max=y_lo_in_neg, z_max=ch, dxf_layer="CAVITY_WALLS")),
    ):
        parts.append(
            _make_part(
                part_id=f"diplexer_wall_{w_tag}",
                name=f"Diplexer Housing Wall ({w_tag})",
                category="housing",
                material="silver",
                color="#cbd5e1",
                primitives=[w_box],
            )
        )

    # 3. Common Port 1: hollow annular outer coaxial barrel + full-length annular PTFE + continuous feed pin
    #    extending from outer launch face (ox_min - barrel_len) straight into solid electrical contact with splitter bar!
    tbar_embed = min(0.35, 0.35 * max(0.1, tbar_x1 - tbar_x0))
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
                    length=max(0.2, (tbar_x0 + tbar_embed) - (ox_min - barrel_len)),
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
                    y_min=y_hi_c,
                    z_min=z_tap - tbar_hh,
                    x_max=tbar_x1,
                    y_max=y_lo_c,
                    z_max=z_tap + tbar_hh,
                    dxf_layer="PORTS",
                )
            ],
        )
    )

    # 4. Build both Low-Band (+Y, Port 2) and High-Band (-Y, Port 3) coaxial cavity banks
    channel_specs = (
        ("low", 2, n_lo, w_lo, y_lo_c, params.low_rod_diameter_mm, params.low_rod_lengths_mm, params.low_iris_widths_mm, x_lo_out, "#38bdf8"),
        ("high", 3, n_hi, w_hi, y_hi_c, params.high_rod_diameter_mm, params.high_rod_lengths_mm, params.high_iris_widths_mm, x_hi_out, "#f97316"),
    )
    for ch_tag, p_num, n_ch, w_ch, y_c, d_rod, rod_lens, iris_ws, x_port_face, color in channel_specs:
        # Manifold-to-channel entrance iris septum at [x_man_1, x_ch_0]
        w_ent = min(w_ch - 0.5, max(0.5, 0.55 * w_ch))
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
            r_len = min(ch - min(0.8, 0.15 * ch), max(0.4, float(rod_lens[k])))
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
            if k < n_ch - 1:
                iw = min(w_ch - 0.4, max(0.4, float(iris_ws[k])))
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

        # Channel output connector: hollow annular outer barrel + full-length annular PTFE + continuous tap pin
        # embedded into last resonator post (cx_last + 0.25*d_rod < cx_last + 0.5*d_rod for real electrical contact!)
        x_ch_in_wall = x_port_face - tw
        cx_last = x_ch_0 + (n_ch - 0.5) * w_ch + (n_ch - 1) * ti
        x_tap_start = min(x_ch_in_wall - 0.2, cx_last + 0.25 * float(d_rod))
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
                part_id=f"diplexer_port{p_num}_{ch_tag}_feed_pin",
                name=f"Port {p_num} ({ch_tag.upper()} Band) Continuous Coaxial Tap Pin",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(x_tap_start, y_c, z_tap),
                        axis="x",
                        length=max(0.2, x_port_outer - x_tap_start),
                        radius=r_pin,
                        segments=14,
                        dxf_layer="PORTS",
                    )
                ],
            )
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
