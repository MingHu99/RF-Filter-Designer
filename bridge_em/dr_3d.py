"""Dielectric Resonator (TE01δ) Cavity Filter Parametric 3D CAD Model Builder (P2-1b).

Builds a watertight, zero-overlap 3D solid model of a multi-cavity ceramic puck dielectric
resonator filter:
  * Monolithic metallic outer housing + floor + removable top cover lid (``cutaway_hide=True``)
  * Inductive coupling iris septum walls between adjacent DR cavities
  * Low-εr quartz support pedestals resting cleanly on the cavity floor
  * High-εr cylindrical ceramic pucks resting cleanly on the support pedestals
  * Top metallic tuning discs/screws suspended from the top lid
  * Input/output coaxial bulkhead feed ports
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
    PolygonPrismPrimitive3D,
    _append_panel_with_circular_holes,
    _compute_model_bbox,
    _hex_polygon_xy,
    _make_part,
)


@dataclass(frozen=True)
class DielectricResonator3DParams:
    """Parametric 3D geometry for an inline TE01δ dielectric resonator cavity filter."""

    order: int
    puck_diameter_mm: float
    puck_height_mm: float
    support_diameter_mm: float
    support_height_mm: float
    cavity_width_mm: float
    cavity_height_mm: float
    iris_widths_mm: tuple[float, ...]
    iris_thickness_mm: float = 2.0
    wall_thickness_mm: float = 3.0
    ceramic_er: float = 36.0
    ceramic_tan_d: float = 0.0001
    ceramic_name: str = "ZST (εr=36)"
    screw_material: str = "brass"
    # Optional facing cross-coupling apertures (0-based i, j, width_mm) for 2-row U-folded DR CQ/Folded
    cross_iris: tuple[tuple[int, int, float], ...] = ()
    negative_cross_pairs: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.order < 2 or self.order > 16:
            raise ValueError(f"DR filter order must be in [2, 16], got {self.order}.")
        if len(self.iris_widths_mm) != self.order - 1:
            raise ValueError("len(iris_widths_mm) must equal order - 1.")
        if (
            self.puck_diameter_mm <= 0.1
            or self.puck_height_mm <= 0.05
            or self.support_diameter_mm <= 0.05
            or self.support_height_mm <= 0.05
            or self.cavity_width_mm <= 0.3
            or self.cavity_height_mm <= 0.3
        ):
            raise ValueError("DR puck, support, and cavity dimensions must be strictly positive.")
        min_w_clr = min(0.5, 0.08 * self.cavity_width_mm)
        min_h_clr = min(0.5, 0.08 * self.cavity_height_mm)
        if self.puck_diameter_mm >= self.cavity_width_mm - min_w_clr:
            raise ValueError(f"puck_diameter_mm must be smaller than cavity_width_mm - {min_w_clr:.3f} mm.")
        if self.support_diameter_mm >= self.cavity_width_mm - min_w_clr:
            raise ValueError("support_diameter_mm must stay strictly inside cavity_width_mm.")
        if self.support_height_mm + self.puck_height_mm >= self.cavity_height_mm - min_h_clr:
            raise ValueError(
                f"support_height_mm + puck_height_mm must stay below cavity_height_mm - {min_h_clr:.3f} mm."
            )


def _resolve_dr_port_probe_dims(
    *,
    cw: float,
    ch: float,
    z_port: float,
    h_sup: float,
    r_puck: float,
    r_sup: float,
) -> dict[str, float]:
    """Compute 50-Ohm PTFE feedthrough and planar-contact TE01d crossbar probe dims with strict puck clearance."""
    ptfe_50_ratio = math.exp(-50.0 * math.sqrt(2.1) / 59.9584916)
    wall_to_puck_gap = 0.5 * cw - r_puck
    min_air_gap = max(0.03, min(0.18, 0.22 * wall_to_puck_gap))
    max_total_reach = max(0.04, wall_to_puck_gap - min_air_gap)
    if r_sup > r_puck and (z_port - 0.65 <= h_sup + 0.03):
        sup_gap = 0.5 * cw - r_sup
        sup_air = max(0.03, min(0.18, 0.22 * sup_gap))
        max_total_reach = min(max_total_reach, max(0.04, sup_gap - sup_air))

    min_dim = min(cw, ch)
    z_margin = min(0.15, 0.12 * min(z_port, ch - z_port))
    port_r_nom = min(2.1, max(min(0.25, 0.25 * min_dim), 0.30 * min_dim))
    # Cap r_pin so crossbar_x_thickness = 2*r_pin <= 0.72 * max_total_reach, leaving >= 0.28 * max_total_reach for pin_protrusion
    r_ptfe_lim = min(
        0.74 * port_r_nom,
        0.36 * min_dim,
        max(0.03, z_port - z_margin),
        max(0.03, ch - z_port - z_margin),
        (0.36 * max_total_reach) / ptfe_50_ratio,
    )
    r_pin = min(0.65, ptfe_50_ratio * r_ptfe_lim)
    r_ptfe = r_pin / ptfe_50_ratio
    barrel_wall = min(0.25, max(0.04, 0.35 * r_ptfe))
    port_r = min(0.45 * min_dim, max(port_r_nom, r_ptfe + barrel_wall))
    barrel_len = min(5.0, max(min(1.2, 0.45 * cw), 0.45 * cw))

    crossbar_x_thickness = 2.0 * r_pin
    min_protrusion = min(0.04, 0.20 * max_total_reach)
    target_reach = min(
        max_total_reach,
        max(crossbar_x_thickness + min_protrusion, min(max_total_reach, 0.58 * wall_to_puck_gap)),
    )
    pin_protrusion = max(0.01, target_reach - crossbar_x_thickness)
    probe_pen = pin_protrusion + crossbar_x_thickness

    arm_half_z = max(r_pin, min(1.08 * r_pin, z_port - z_margin, ch - z_port - z_margin))
    y_wall_margin = min(0.30, 0.12 * cw)
    arm_half_y = max(1.35 * r_pin, min(0.36 * cw, 0.65 * r_puck, 0.5 * cw - y_wall_margin))
    return {
        "port_r": port_r,
        "r_ptfe": r_ptfe,
        "r_pin": r_pin,
        "barrel_len": barrel_len,
        "pin_protrusion": pin_protrusion,
        "crossbar_x_thickness": crossbar_x_thickness,
        "probe_pen": probe_pen,
        "arm_half_y": arm_half_y,
        "arm_half_z": arm_half_z,
        "min_air_gap": min_air_gap,
    }


def _build_folded_dr_cavity_model(params: DielectricResonator3DParams) -> Filter3DModel:
    """Build watertight 2-row U-folded TE01δ dielectric resonator cavity filter with central cross-coupling."""
    n = int(params.order)
    n_cols = n // 2
    cw = float(params.cavity_width_mm)
    ch = float(params.cavity_height_mm)
    tw = max(min(1.5, 0.25 * cw), float(params.wall_thickness_mm))
    ti = max(min(0.8, 0.15 * cw), float(params.iris_thickness_mm))

    inner_len_x = n_cols * cw + (n_cols - 1) * ti
    inner_len_y = 2.0 * cw + ti
    ix0, ix1 = -0.5 * inner_len_x, +0.5 * inner_len_x
    iy0, iy1 = -0.5 * inner_len_y, +0.5 * inner_len_y
    ox0, ox1 = ix0 - tw, ix1 + tw
    oy0, oy1 = iy0 - tw, iy1 + tw
    cy_back = +0.5 * (cw + ti)
    cy_front = -0.5 * (cw + ti)

    r_sup = 0.5 * float(params.support_diameter_mm)
    h_sup = float(params.support_height_mm)
    r_puck = 0.5 * float(params.puck_diameter_mm)
    h_puck = float(params.puck_height_mm)
    z_port = h_sup + 0.5 * h_puck
    pdims = _resolve_dr_port_probe_dims(
        cw=cw, ch=ch, z_port=z_port, h_sup=h_sup, r_puck=r_puck, r_sup=r_sup
    )
    port_r = pdims["port_r"]
    r_ptfe = pdims["r_ptfe"]
    r_pin = pdims["r_pin"]
    barrel_len = pdims["barrel_len"]
    pin_protrusion = pdims["pin_protrusion"]
    crossbar_x_thickness = pdims["crossbar_x_thickness"]
    probe_pen = pdims["probe_pen"]
    arm_half_y = pdims["arm_half_y"]
    arm_half_z = pdims["arm_half_z"]

    parts: list[PartMesh3D] = [
        _make_part(
            part_id="dr_housing_floor",
            name="Folded DR Metallic Cavity Floor",
            category="housing",
            material="silver",
            color="#cbd5e1",
            primitives=[BoxPrimitive3D(ox0, oy0, -tw, ox1, oy1, 0.0, dxf_layer="OUTLINE")],
        ),
        _make_part(
            part_id="dr_housing_wall_x_pos",
            name="Folded DR Turnaround End Wall (+X)",
            category="housing",
            material="silver",
            color="#cbd5e1",
            primitives=[BoxPrimitive3D(ix1, oy0, 0.0, ox1, oy1, ch, dxf_layer="CAVITY_WALLS")],
        ),
        _make_part(
            part_id="dr_housing_wall_y_neg",
            name="Folded DR Front Shield Wall (-Y)",
            category="housing",
            material="silver",
            color="#cbd5e1",
            cutaway_hide=True,
            primitives=[BoxPrimitive3D(ix0, oy0, 0.0, ix1, iy0, ch, dxf_layer="CAVITY_WALLS")],
        ),
        _make_part(
            part_id="dr_housing_wall_y_pos",
            name="Folded DR Back Shield Wall (+Y)",
            category="housing",
            material="silver",
            color="#cbd5e1",
            primitives=[BoxPrimitive3D(ix0, iy1, 0.0, ix1, oy1, ch, dxf_layer="CAVITY_WALLS")],
        ),
    ]

    # Perforated -X port end wall with dual circular coaxial bores at cy_front (Port 2) & cy_back (Port 1)
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="dr_housing_wall_x_neg",
        name_prefix="Folded DR Port End Wall (-X)",
        category="housing",
        material="silver",
        color="#cbd5e1",
        axis="x",
        u_min=oy0,
        u_max=oy1,
        v_min=0.0,
        v_max=ch,
        w_min=ox0,
        w_max=ix0,
        holes_uvr=[(cy_front, z_port, r_ptfe), (cy_back, z_port, r_ptfe)],
        dxf_layer="CAVITY_WALLS",
    )

    # Cavity centers & quartz supports + ceramic pucks + tuning discs/stems + lid bores
    z_puck_top = h_sup + h_puck
    tune_gap = max(0.3, 0.45 * (ch - z_puck_top))
    disc_r = min(0.65 * r_puck, 0.42 * cw)
    disc_t = min(0.8, 0.35 * (ch - z_puck_top))
    stem_r = min(1.5, 0.22 * r_puck)
    stem_bore_r = stem_r / math.cos(math.pi / 16.0) + 0.02
    z_lid_top = ch + tw
    nut_h = min(1.2, max(0.45, 0.4 * tw))
    z_nut_1 = z_lid_top + nut_h
    z_stem_top = z_nut_1 + (0.5 if stem_r < 0.6 else 0.8)
    r_hex = stem_r * 1.65
    col_x_spans = [(ix0 + c * (cw + ti), ix0 + c * (cw + ti) + cw) for c in range(n_cols)]
    centers_xy: list[list[float]] = []
    lid_holes_xy: list[tuple[float, float, float]] = []
    tuner_depths_mm: list[float] = []

    for i in range(n):
        c = i if i < n_cols else (n - 1 - i)
        cx = 0.5 * (col_x_spans[c][0] + col_x_spans[c][1])
        cy = cy_back if i < n_cols else cy_front
        centers_xy.append([round(cx, 4), round(cy, 4)])
        parts.append(
            _make_part(
                part_id=f"dr_support_{i + 1}",
                name=f"Quartz Support Spacer {i + 1}",
                category="substrate",
                material="quartz",
                color="#e2e8f0",
                opacity=0.82,
                primitives=[CylinderPrimitive3D((cx, cy, 0.0), "z", h_sup, r_sup, segments=24, dxf_layer="RESONATORS")],
            )
        )
        parts.append(
            _make_part(
                part_id=f"dr_puck_{i + 1}",
                name=f"Ceramic Puck {i + 1} ({params.ceramic_name})",
                category="resonator",
                material="ceramic",
                color="#f59e0b",
                primitives=[CylinderPrimitive3D((cx, cy, h_sup), "z", h_puck, r_puck, segments=32, dxf_layer="RESONATORS")],
            )
        )
        z_disc_bot = ch - tune_gap - disc_t
        if z_disc_bot > z_puck_top + 0.25:
            tuner_depths_mm.append(round(ch - z_disc_bot, 4))
            lid_holes_xy.append((cx, cy, stem_bore_r))
            z_stem_bot = z_disc_bot + disc_t
            parts.append(
                _make_part(
                    part_id=f"dr_tuner_disc_{i + 1}",
                    name=f"DR Tuning Disc {i + 1}",
                    category="tuning_screw",
                    material=params.screw_material,
                    color="#eab308",
                    cutaway_hide=False,
                    primitives=[CylinderPrimitive3D((cx, cy, z_disc_bot), "z", disc_t, disc_r, segments=20, dxf_emit=False)],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"dr_tuner_stem_{i + 1}",
                    name=f"DR Tuning Screw Stem {i + 1}",
                    category="tuning_screw",
                    material=params.screw_material,
                    color="#eab308",
                    cutaway_hide=False,
                    primitives=[
                        CylinderPrimitive3D(
                            (cx, cy, z_stem_bot),
                            "z",
                            max(0.2, z_lid_top - z_stem_bot),
                            stem_r,
                            segments=16,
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
                            (cx, cy, z_nut_1),
                            "z",
                            z_stem_top - z_nut_1,
                            stem_r,
                            segments=16,
                            dxf_emit=False,
                        ),
                    ],
                )
            )
        else:
            tuner_depths_mm.append(0.0)

    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="dr_housing_lid",
        name_prefix="Folded DR Removable Top Shield Cover",
        category="lid",
        material="silver",
        color="#94a3b8",
        axis="z",
        u_min=ox0,
        u_max=ox1,
        v_min=oy0,
        v_max=oy1,
        w_min=ch,
        w_max=ch + tw,
        holes_uvr=lid_holes_xy,
        opacity=0.34,
        cutaway_hide=True,
        dxf_layer="OUTLINE",
        dxf_emit=False,
    )

    # Inter-column sequential irises (back row + front row + center pillars)
    iris_margin = min(0.6, 0.20 * cw)
    iris_min = min(1.0, 0.15 * cw)
    for c in range(n_cols - 1):
        wx0 = col_x_spans[c][1]
        wx1 = wx0 + ti
        # Back row iris c (R_{c+1} - R_{c+2})
        w_b = min(cw - iris_margin, max(iris_min, float(params.iris_widths_mm[c])))
        parts.append(
            _make_part(
                part_id=f"dr_iris_{c + 1}_{c + 2}",
                name=f"DR Back-Row Iris {c + 1}-{c + 2} (w={w_b:.2f} mm)",
                category="iris_wall",
                material="silver",
                color="#94a3b8",
                primitives=[
                    BoxPrimitive3D(wx0, 0.5 * ti, 0.0, wx1, cy_back - 0.5 * w_b, ch, dxf_layer="CAVITY_WALLS"),
                    BoxPrimitive3D(wx0, cy_back + 0.5 * w_b, 0.0, wx1, iy1, ch, dxf_layer="CAVITY_WALLS"),
                ],
            )
        )
        # Front row iris n-2-c
        ir_f = n - 2 - c
        w_f = min(cw - iris_margin, max(iris_min, float(params.iris_widths_mm[ir_f])))
        parts.append(
            _make_part(
                part_id=f"dr_iris_{ir_f + 1}_{ir_f + 2}",
                name=f"DR Front-Row Iris {ir_f + 1}-{ir_f + 2} (w={w_f:.2f} mm)",
                category="iris_wall",
                material="silver",
                color="#94a3b8",
                primitives=[
                    BoxPrimitive3D(wx0, iy0, 0.0, wx1, cy_front - 0.5 * w_f, ch, dxf_layer="CAVITY_WALLS"),
                    BoxPrimitive3D(wx0, cy_front + 0.5 * w_f, 0.0, wx1, -0.5 * ti, ch, dxf_layer="CAVITY_WALLS"),
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"dr_center_pillar_{c + 1}",
                name=f"DR Central Partition Pillar {c + 1}",
                category="iris_wall",
                material="silver",
                color="#cbd5e1",
                primitives=[BoxPrimitive3D(wx0, -0.5 * ti, 0.0, wx1, 0.5 * ti, ch, dxf_layer="CAVITY_WALLS")],
            )
        )

    # Central horizontal septum wall (turnaround iris at c == n_cols - 1 + cross-coupling apertures/probes)
    cross_map: dict[int, float] = {}
    neg_set = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in params.negative_cross_pairs}
    for ci, cj, w_c in params.cross_iris:
        lo_i, hi_i = (int(ci), int(cj)) if int(ci) < int(cj) else (int(cj), int(ci))
        if lo_i < n_cols - 1 and hi_i == n - 1 - lo_i and float(w_c) > 1e-4:
            cross_map[lo_i] = float(w_c)

    for c in range(n_cols):
        cx0, cx1 = col_x_spans[c]
        cx_mid = 0.5 * (cx0 + cx1)
        if c == n_cols - 1:
            w_t = min(cw - iris_margin, max(iris_min, float(params.iris_widths_mm[n_cols - 1])))
            parts.append(
                _make_part(
                    part_id=f"dr_iris_{n_cols}_{n_cols + 1}",
                    name=f"DR Turnaround Iris {n_cols}-{n_cols + 1} (w={w_t:.2f} mm)",
                    category="iris_wall",
                    material="silver",
                    color="#94a3b8",
                    primitives=[
                        BoxPrimitive3D(cx0, -0.5 * ti, 0.0, cx_mid - 0.5 * w_t, 0.5 * ti, ch, dxf_layer="CAVITY_WALLS"),
                        BoxPrimitive3D(cx_mid + 0.5 * w_t, -0.5 * ti, 0.0, cx1, 0.5 * ti, ch, dxf_layer="CAVITY_WALLS"),
                    ],
                )
            )
        elif c in cross_map:
            w_cr = min(cw - iris_margin, max(iris_min, cross_map[c]))
            is_neg = (c, n - 1 - c) in neg_set
            parts.append(
                _make_part(
                    part_id=f"dr_cross_iris_{c + 1}_{n - c}",
                    name=f"DR Cross-Coupling Aperture {c + 1}-{n - c} (w={w_cr:.2f} mm)",
                    category="iris_wall",
                    material="silver",
                    color="#38bdf8",
                    primitives=[
                        BoxPrimitive3D(cx0, -0.5 * ti, 0.0, cx_mid - 0.5 * w_cr, 0.5 * ti, ch, dxf_layer="CAVITY_WALLS"),
                        BoxPrimitive3D(cx_mid + 0.5 * w_cr, -0.5 * ti, 0.0, cx1, 0.5 * ti, ch, dxf_layer="CAVITY_WALLS"),
                    ],
                )
            )
            if is_neg:
                # Capacitive flyover coupling probe seated inside a zero-gap floor-mounted PTFE bushing bore
                puck_wall_gap_y = 0.5 * cw - r_puck
                min_air_y = max(0.03, min(0.18, 0.22 * puck_wall_gap_y))
                probe_protrude_y = min(0.55 * puck_wall_gap_y, max(0.02, puck_wall_gap_y - min_air_y))
                probe_len_y = ti + 2.0 * probe_protrude_y

                half_bush_x = min(0.46 * w_cr, max(0.32 * w_cr, min(1.5, 0.20 * cw)))
                z_top_clr = min(0.15, 0.06 * ch)
                z_bush_max = ch - z_top_clr
                avail_r = max(0.025, min(half_bush_x, z_port, z_bush_max - z_port))
                bush_wall_min = min(0.12, 0.28 * avail_r)
                max_probe_r = max(0.012, avail_r - bush_wall_min)
                probe_r = min(0.55, max(min(0.18, 0.04 * cw), 0.06 * cw), 0.55 * avail_r, max_probe_r)
                z_bush_top = min(z_bush_max, max(z_port + probe_r + bush_wall_min, z_port + 2.2 * probe_r))

                _append_panel_with_circular_holes(
                    parts=parts,
                    part_id_prefix=f"dr_cross_bushing_{c + 1}_{n - c}",
                    name_prefix=f"DR Cross-Coupling PTFE Support Bushing {c + 1}-{n - c}",
                    category="substrate",
                    material="ptfe",
                    color="#f8fafc",
                    axis="y",
                    u_min=0.0,
                    u_max=z_bush_top,
                    v_min=cx_mid - half_bush_x,
                    v_max=cx_mid + half_bush_x,
                    w_min=-0.5 * ti,
                    w_max=0.5 * ti,
                    holes_uvr=[(z_port, cx_mid, probe_r)],
                    opacity=0.84,
                    dxf_layer="PORTS",
                    dxf_emit=False,
                )
                parts.append(
                    _make_part(
                        part_id=f"dr_cross_probe_{c + 1}_{n - c}",
                        name=f"DR Capacitive Cross-Coupling Probe {c + 1}-{n - c}",
                        category="iris_wall",
                        material="gold",
                        color="#facc15",
                        primitives=[
                            CylinderPrimitive3D(
                                (cx_mid, -0.5 * probe_len_y, z_port), "y", probe_len_y, probe_r, segments=16, dxf_emit=False
                            )
                        ],
                    )
                )
        else:
            z_dr_sill = round(max(0.08 * ch, min(0.85 * h_sup, 0.25 * ch)), 5)
            parts.append(
                _make_part(
                    part_id=f"dr_center_wall_{c + 1}",
                    name=f"DR Central Isolation Wall {c + 1}",
                    category="iris_wall",
                    material="silver",
                    color="#cbd5e1",
                    cutaway_hide=False,
                    primitives=[BoxPrimitive3D(cx0, -0.5 * ti, 0.0, cx1, 0.5 * ti, z_dr_sill, dxf_layer="CAVITY_WALLS")],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"dr_center_wall_{c + 1}_upper",
                    name=f"DR Central Isolation Wall {c + 1} Upper Cutaway",
                    category="iris_wall",
                    material="silver",
                    color="#cbd5e1",
                    cutaway_hide=True,
                    primitives=[
                        BoxPrimitive3D(
                            cx0,
                            -0.5 * ti,
                            z_dr_sill,
                            cx1,
                            0.5 * ti,
                            ch,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=False,
                        )
                    ],
                )
            )

    # Port 1 (+Y back) & Port 2 (-Y front) on -X end wall with planar-contact TE01δ tangential crossbar arms
    for p_idx, py_c in ((1, cy_back), (2, cy_front)):
        x_b0 = ox0 - barrel_len
        x_join = ix0 + pin_protrusion
        x_arm_end = x_join + crossbar_x_thickness
        parts.append(
            _make_part(
                part_id=f"dr_port{p_idx}_barrel",
                name=f"DR Port {p_idx} Coaxial Outer Barrel",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[AnnularCylinderPrimitive3D((x_b0, py_c, z_port), "x", barrel_len, r_ptfe, port_r, segments=18, dxf_layer="PORTS")],
            )
        )
        parts.append(
            _make_part(
                part_id=f"dr_port{p_idx}_ptfe_insulator",
                name=f"DR Port {p_idx} Coaxial PTFE Feedthrough",
                category="substrate",
                material="ptfe",
                color="#f8fafc",
                opacity=0.82,
                primitives=[AnnularCylinderPrimitive3D((x_b0, py_c, z_port), "x", barrel_len + tw, r_pin, r_ptfe, segments=18, dxf_layer="PORTS")],
            )
        )
        parts.append(
            _make_part(
                part_id=f"dr_port{p_idx}_feed_pin",
                name=f"DR Port {p_idx} Continuous Coaxial Feed Pin",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[CylinderPrimitive3D((x_b0, py_c, z_port), "x", barrel_len + tw + pin_protrusion, r_pin, segments=16, dxf_layer="PORTS")],
            )
        )
        parts.append(
            _make_part(
                part_id=f"dr_port{p_idx}_te01d_probe_arm",
                name=f"DR Port {p_idx} TE01δ Tangential Coupling Arm",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    BoxPrimitive3D(
                        x_join,
                        py_c - arm_half_y,
                        z_port - arm_half_z,
                        x_arm_end,
                        py_c + arm_half_y,
                        z_port + arm_half_z,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )

    bbox = _compute_model_bbox(parts)
    return Filter3DModel(
        filter_kind="dielectric_resonator",
        order=n,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "layout": "u_folded",
            "ceramic_name": params.ceramic_name,
            "ceramic_er": params.ceramic_er,
            "ceramic_tan_d": params.ceramic_tan_d,
            "screw_material": params.screw_material,
            "support_er": 3.8,
            "wall_thickness_mm": tw,
            "puck_diameter_mm": params.puck_diameter_mm,
            "puck_height_mm": params.puck_height_mm,
            "support_diameter_mm": params.support_diameter_mm,
            "support_height_mm": params.support_height_mm,
            "cavity_width_mm": cw,
            "cavity_height_mm": ch,
            "iris_widths_mm": list(params.iris_widths_mm),
            "tuning_screw_depths_mm": tuner_depths_mm,
            "cross_iris": [list(c) for c in params.cross_iris],
            "cavity_centers_xy_mm": centers_xy,
            "housing_bounds_mm": ((round(ox0, 5), round(oy0, 5), round(-tw, 5)), (round(ox1, 5), round(oy1, 5), round(ch + tw, 5))),
            "coax_feedthroughs": [
                {"port": 1, "x_wall": [round(ox0, 3), round(ix0, 3)], "y_mm": round(cy_back, 3), "z_mm": round(z_port, 3), "r_ptfe_mm": round(r_ptfe, 4), "r_pin_mm": round(r_pin, 4), "probe_pen_mm": round(probe_pen, 4), "te01d_arm_half_y_mm": round(arm_half_y, 4)},
                {"port": 2, "x_wall": [round(ox0, 3), round(ix0, 3)], "y_mm": round(cy_front, 3), "z_mm": round(z_port, 3), "r_ptfe_mm": round(r_ptfe, 4), "r_pin_mm": round(r_pin, 4), "probe_pen_mm": round(probe_pen, 4), "te01d_arm_half_y_mm": round(arm_half_y, 4)},
            ],
        },
    )


def build_dr_cavity_model(params: DielectricResonator3DParams) -> Filter3DModel:
    """Build a watertight 3D dielectric resonator puck-in-cavity filter model (inline or U-folded)."""
    has_facing_cross = (
        params.order >= 4
        and (params.order % 2 == 0)
        and any(abs(int(i) - int(j)) > 1 and float(w) > 1e-4 for i, j, w in params.cross_iris)
    )
    if has_facing_cross:
        return _build_folded_dr_cavity_model(params)
    n = int(params.order)
    cw = float(params.cavity_width_mm)
    ch = float(params.cavity_height_mm)
    tw = max(min(1.5, 0.25 * cw), float(params.wall_thickness_mm))
    ti = max(min(0.8, 0.15 * cw), float(params.iris_thickness_mm))

    inner_len_x = n * cw + (n - 1) * ti
    ix0, ix1 = -0.5 * inner_len_x, +0.5 * inner_len_x
    iy0, iy1 = -0.5 * cw, +0.5 * cw
    ox0, ox1 = ix0 - tw, ix1 + tw
    oy0, oy1 = iy0 - tw, iy1 + tw

    parts: list[PartMesh3D] = []

    # Pre-compute coaxial feedthrough port geometry so -X/+X end walls have watertight circular bores
    r_sup = 0.5 * float(params.support_diameter_mm)
    h_sup = float(params.support_height_mm)
    r_puck = 0.5 * float(params.puck_diameter_mm)
    h_puck = float(params.puck_height_mm)
    z_port = h_sup + 0.5 * h_puck
    pdims = _resolve_dr_port_probe_dims(
        cw=cw, ch=ch, z_port=z_port, h_sup=h_sup, r_puck=r_puck, r_sup=r_sup
    )
    port_r = pdims["port_r"]
    r_ptfe = pdims["r_ptfe"]
    r_pin = pdims["r_pin"]
    barrel_len = pdims["barrel_len"]
    pin_protrusion = pdims["pin_protrusion"]
    crossbar_x_thickness = pdims["crossbar_x_thickness"]
    probe_pen = pdims["probe_pen"]
    arm_half_y = pdims["arm_half_y"]
    arm_half_z = pdims["arm_half_z"]

    # 1. Metallic housing floor, side walls, perforated end walls (circular coaxial bores), and top cover
    parts.append(
        _make_part(
            part_id="dr_housing_floor",
            name="DR Metallic Cavity Floor",
            category="housing",
            material="silver",
            color="#cbd5e1",
            primitives=[BoxPrimitive3D(x_min=ox0, y_min=oy0, z_min=-tw, x_max=ox1, y_max=oy1, z_max=0.0, dxf_layer="OUTLINE")],
        )
    )
    for w_tag, x0, x1 in (("x_neg", ox0, ix0), ("x_pos", ix1, ox1)):
        _append_panel_with_circular_holes(
            parts=parts,
            part_id_prefix=f"dr_housing_wall_{w_tag}",
            name_prefix=f"DR Outer Shield Wall ({w_tag})",
            category="housing",
            material="silver",
            color="#cbd5e1",
            axis="x",
            u_min=oy0,
            u_max=oy1,
            v_min=0.0,
            v_max=ch,
            w_min=x0,
            w_max=x1,
            holes_uvr=[(0.0, z_port, r_ptfe)],
            dxf_layer="CAVITY_WALLS",
        )
    for w_tag, w_prim in (
        ("y_neg", BoxPrimitive3D(x_min=ix0, y_min=oy0, z_min=0.0, x_max=ix1, y_max=iy0, z_max=ch, dxf_layer="CAVITY_WALLS")),
        ("y_pos", BoxPrimitive3D(x_min=ix0, y_min=iy1, z_min=0.0, x_max=ix1, y_max=oy1, z_max=ch, dxf_layer="CAVITY_WALLS")),
    ):
        parts.append(
            _make_part(
                part_id=f"dr_housing_wall_{w_tag}",
                name=f"DR Outer Shield Wall ({w_tag})",
                category="housing",
                material="silver",
                color="#cbd5e1",
                cutaway_hide=(w_tag == "y_neg"),
                primitives=[w_prim],
            )
        )

    # 2. Cavities: quartz support spacer + ceramic puck + top tuning disc/stem + perforated top cover
    z_puck_top = h_sup + h_puck
    tune_gap = max(0.3, 0.45 * (ch - z_puck_top))
    disc_r = min(0.65 * r_puck, 0.42 * cw)
    disc_t = min(0.8, 0.35 * (ch - z_puck_top))
    stem_r = min(1.5, 0.22 * r_puck)
    stem_bore_r = stem_r / math.cos(math.pi / 16.0) + 0.02
    z_lid_top = ch + tw
    nut_h = min(1.2, max(0.45, 0.4 * tw))
    z_nut_1 = z_lid_top + nut_h
    z_stem_top = z_nut_1 + (0.5 if stem_r < 0.6 else 0.8)
    r_hex = stem_r * 1.65

    cav_centers_x: list[float] = []
    lid_holes_xy: list[tuple[float, float, float]] = []
    tuner_depths_mm: list[float] = []
    for k in range(n):
        cx = ix0 + (k + 0.5) * cw + k * ti
        cav_centers_x.append(round(cx, 4))
        parts.append(
            _make_part(
                part_id=f"dr_support_{k + 1}",
                name=f"Quartz Support Spacer {k + 1}",
                category="substrate",
                material="quartz",
                color="#e2e8f0",
                opacity=0.82,
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(cx, 0.0, 0.0),
                        axis="z",
                        length=h_sup,
                        radius=r_sup,
                        segments=24,
                        dxf_layer="RESONATORS",
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"dr_puck_{k + 1}",
                name=f"Ceramic Puck {k + 1} ({params.ceramic_name})",
                category="resonator",
                material="ceramic",
                color="#f59e0b",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(cx, 0.0, h_sup),
                        axis="z",
                        length=h_puck,
                        radius=r_puck,
                        segments=32,
                        dxf_layer="RESONATORS",
                    )
                ],
            )
        )
        # Top frequency tuning screw + disc extending cleanly through perforated ceiling lid with external hex locknut
        z_disc_bot = ch - tune_gap - disc_t
        if z_disc_bot > z_puck_top + 0.25:
            tuner_depths_mm.append(round(ch - z_disc_bot, 4))
            lid_holes_xy.append((cx, 0.0, stem_bore_r))
            z_stem_bot = z_disc_bot + disc_t
            parts.append(
                _make_part(
                    part_id=f"dr_tuner_disc_{k + 1}",
                    name=f"DR Tuning Disc {k + 1}",
                    category="tuning_screw",
                    material=params.screw_material,
                    color="#eab308",
                    cutaway_hide=False,
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(cx, 0.0, z_disc_bot),
                            axis="z",
                            length=disc_t,
                            radius=disc_r,
                            segments=20,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"dr_tuner_stem_{k + 1}",
                    name=f"DR Tuning Screw Stem {k + 1}",
                    category="tuning_screw",
                    material=params.screw_material,
                    color="#eab308",
                    cutaway_hide=False,
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(cx, 0.0, z_stem_bot),
                            axis="z",
                            length=max(0.2, z_lid_top - z_stem_bot),
                            radius=stem_r,
                            segments=16,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        ),
                        PolygonPrismPrimitive3D(
                            points_xy=_hex_polygon_xy(cx, 0.0, r_hex),
                            z_min=z_lid_top,
                            z_max=z_nut_1,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        ),
                        CylinderPrimitive3D(
                            center_start=(cx, 0.0, z_nut_1),
                            axis="z",
                            length=z_stem_top - z_nut_1,
                            radius=stem_r,
                            segments=16,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        ),
                    ],
                )
            )
        else:
            tuner_depths_mm.append(0.0)

        # Inter-cavity inductive coupling iris wall
        if k < n - 1:
            iris_margin = min(0.6, 0.20 * cw)
            iris_min = min(1.0, 0.15 * cw)
            w_ir = min(cw - iris_margin, max(iris_min, float(params.iris_widths_mm[k])))
            half_w = 0.5 * w_ir
            wx0 = ix0 + (k + 1) * cw + k * ti
            wx1 = wx0 + ti
            parts.append(
                _make_part(
                    part_id=f"dr_iris_{k + 1}_{k + 2}",
                    name=f"DR Coupling Iris {k + 1}-{k + 2} (w={w_ir:.2f} mm)",
                    category="iris_wall",
                    material="silver",
                    color="#94a3b8",
                    primitives=[
                        BoxPrimitive3D(x_min=wx0, y_min=iy0, z_min=0.0, x_max=wx1, y_max=-half_w, z_max=ch, dxf_layer="CAVITY_WALLS"),
                        BoxPrimitive3D(x_min=wx0, y_min=half_w, z_min=0.0, x_max=wx1, y_max=iy1, z_max=ch, dxf_layer="CAVITY_WALLS"),
                    ],
                )
            )

    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix="dr_housing_lid",
        name_prefix="DR Removable Top Shield Cover",
        category="lid",
        material="silver",
        color="#94a3b8",
        axis="z",
        u_min=ox0,
        u_max=ox1,
        v_min=oy0,
        v_max=oy1,
        w_min=ch,
        w_max=ch + tw,
        holes_uvr=lid_holes_xy,
        opacity=0.34,
        cutaway_hide=True,
        dxf_layer="OUTLINE",
        dxf_emit=False,
    )

    # 3. Input / Output hollow annular coaxial barrels + full-length annular PTFE + planar-contact feed pins
    #    + tangential Y-axis TE01δ rectangular crossbar coupling arms (zero mesh gap, zero puck penetration!)
    for p_idx, (px_out, px_in, ext_dir) in enumerate(((ox0, ix0, -1.0), (ox1, ix1, +1.0)), start=1):
        x_barrel_start = (px_out - barrel_len) if ext_dir < 0 else px_out
        x_ptfe_start = (px_out - barrel_len) if ext_dir < 0 else px_in
        x_join = (px_in + pin_protrusion) if ext_dir < 0 else (px_in - pin_protrusion)
        x_arm_0 = x_join if ext_dir < 0 else (x_join - crossbar_x_thickness)
        x_arm_1 = (x_join + crossbar_x_thickness) if ext_dir < 0 else x_join
        x_pin_start = (px_out - barrel_len) if ext_dir < 0 else x_join
        ptfe_len = barrel_len + tw
        pin_len = barrel_len + tw + pin_protrusion
        parts.append(
            _make_part(
                part_id=f"dr_port{p_idx}_barrel",
                name=f"DR Port {p_idx} Coaxial Outer Barrel",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(x_barrel_start, 0.0, z_port),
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
                part_id=f"dr_port{p_idx}_ptfe_insulator",
                name=f"DR Port {p_idx} Coaxial PTFE Feedthrough",
                category="substrate",
                material="ptfe",
                color="#f8fafc",
                opacity=0.82,
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(x_ptfe_start, 0.0, z_port),
                        axis="x",
                        length=ptfe_len,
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
                part_id=f"dr_port{p_idx}_feed_pin",
                name=f"DR Port {p_idx} Continuous Coaxial Feed Pin",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(x_pin_start, 0.0, z_port),
                        axis="x",
                        length=pin_len,
                        radius=r_pin,
                        segments=16,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )
        # Tangential Y-axis crossbar coupling arm (flush 2D planar contact with feed_pin, strictly clear of puck)
        parts.append(
            _make_part(
                part_id=f"dr_port{p_idx}_te01d_probe_arm",
                name=f"DR Port {p_idx} TE01δ Tangential Coupling Arm",
                category="port",
                material="gold",
                color="#facc15",
                primitives=[
                    BoxPrimitive3D(
                        x_min=x_arm_0,
                        y_min=-arm_half_y,
                        z_min=z_port - arm_half_z,
                        x_max=x_arm_1,
                        y_max=arm_half_y,
                        z_max=z_port + arm_half_z,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )

    bbox = _compute_model_bbox(parts)
    return Filter3DModel(
        filter_kind="dielectric_resonator",
        order=n,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "ceramic_name": params.ceramic_name,
            "ceramic_er": params.ceramic_er,
            "ceramic_tan_d": params.ceramic_tan_d,
            "screw_material": params.screw_material,
            "support_er": 3.8,
            "wall_thickness_mm": tw,
            "puck_diameter_mm": params.puck_diameter_mm,
            "puck_height_mm": params.puck_height_mm,
            "support_diameter_mm": params.support_diameter_mm,
            "support_height_mm": params.support_height_mm,
            "cavity_width_mm": cw,
            "cavity_height_mm": ch,
            "iris_widths_mm": list(params.iris_widths_mm),
            "tuning_screw_depths_mm": tuner_depths_mm,
            "cavity_centers_x_mm": cav_centers_x,
            "housing_bounds_mm": ((round(ox0, 5), round(oy0, 5), round(-tw, 5)), (round(ox1, 5), round(oy1, 5), round(ch + tw, 5))),
            "coax_feedthroughs": [
                {"port": 1, "x_wall": [round(ox0, 3), round(ix0, 3)], "y_mm": 0.0, "z_mm": round(z_port, 3), "r_ptfe_mm": round(r_ptfe, 4), "r_pin_mm": round(r_pin, 4), "probe_pen_mm": round(probe_pen, 4), "te01d_arm_half_y_mm": round(arm_half_y, 4)},
                {"port": 2, "x_wall": [round(ix1, 3), round(ox1, 3)], "y_mm": 0.0, "z_mm": round(z_port, 3), "r_ptfe_mm": round(r_ptfe, 4), "r_pin_mm": round(r_pin, 4), "probe_pen_mm": round(probe_pen, 4), "te01d_arm_half_y_mm": round(arm_half_y, 4)},
            ],
        },
    )
