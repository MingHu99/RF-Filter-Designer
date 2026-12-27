"""Shared microstrip polygons, board construction, and model finalization."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from bridge_em.geometry_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    FilterKind,
    Microstrip3DParams,
    PartCategory,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    _compute_model_bbox,
    _make_part,
)
from bridge_em.gerber_export import _collect_cpwg_launch_features, _prim_xy_bounds


def _mitered_u_polygon(
    x_l: float,
    x_r: float,
    y_b: float,
    y_t: float,
    w: float,
    *,
    open_top: bool,
    miter: float,
) -> tuple[tuple[float, float], ...]:
    """Build a clean CCW U-shaped hairpin polygon with optional 45 deg Douville-James outer bend miters."""
    m = max(0.0, min(miter, 0.85 * w, 0.45 * (x_r - x_l), 0.45 * (y_t - y_b)))
    if open_top:
        if m > 1e-4:
            return (
                (x_l + m, y_b),
                (x_r - m, y_b),
                (x_r, y_b + m),
                (x_r, y_t),
                (x_r - w, y_t),
                (x_r - w, y_b + w),
                (x_l + w, y_b + w),
                (x_l + w, y_t),
                (x_l, y_t),
                (x_l, y_b + m),
            )
        return (
            (x_l, y_b),
            (x_r, y_b),
            (x_r, y_t),
            (x_r - w, y_t),
            (x_r - w, y_b + w),
            (x_l + w, y_b + w),
            (x_l + w, y_t),
            (x_l, y_t),
        )
    if m > 1e-4:
        return (
            (x_l, y_b),
            (x_l + w, y_b),
            (x_l + w, y_t - w),
            (x_r - w, y_t - w),
            (x_r - w, y_b),
            (x_r, y_b),
            (x_r, y_t - m),
            (x_r - m, y_t),
            (x_l + m, y_t),
            (x_l, y_t - m),
        )
    return (
        (x_l, y_b),
        (x_l + w, y_b),
        (x_l + w, y_t - w),
        (x_r - w, y_t - w),
        (x_r - w, y_b),
        (x_r, y_b),
        (x_r, y_t),
        (x_l, y_t),
    )


def _open_loop_polygon(
    cx: float,
    cy: float,
    side: float,
    w: float,
    gap: float,
    *,
    gap_dir: str = "top",
    miter: float = 0.0,
) -> tuple[tuple[float, float], ...]:
    """Build a CCW square open-loop resonator polygon with open gap facing 'top', 'bottom', 'left', or 'right'."""
    hs = 0.5 * side
    hg = min(0.5 * gap, hs - w - 0.05)
    m = max(0.0, min(miter, 0.75 * w, 0.35 * (side - 2.0 * w)))
    # Base shape: open gap on TOP (+Y), outer corners (-hs,-hs), (+hs,-hs), (+hs,+hs), (-hs,+hs)
    pts: list[tuple[float, float]] = [
        (-hg, hs),
        (-hg, hs - w),
        (-hs + w, hs - w),
        (-hs + w, -hs + w),
        (hs - w, -hs + w),
        (hs - w, hs - w),
        (hg, hs - w),
        (hg, hs),
    ]
    if m > 1e-4:
        pts.extend(
            [
                (hs - m, hs),
                (hs, hs - m),
                (hs, -hs + m),
                (hs - m, -hs),
                (-hs + m, -hs),
                (-hs, -hs + m),
                (-hs, hs - m),
                (-hs + m, hs),
            ]
        )
    else:
        pts.extend([(hs, hs), (hs, -hs), (-hs, -hs), (-hs, hs)])

    # Rotate according to gap_dir
    out: list[tuple[float, float]] = []
    for px, py in pts:
        if gap_dir == "top":
            rx, ry = px, py
        elif gap_dir == "bottom":
            rx, ry = -px, -py
        elif gap_dir == "right":
            rx, ry = py, -px
        else:  # left
            rx, ry = -py, px
        out.append((cx + rx, cy + ry))
    return tuple(out)


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    """Axis-aligned CCW rectangle polygon."""
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _radial_fan_poly(
    x_mid: float,
    y_edge: float,
    w_neck: float,
    r_out: float,
    angle_deg: float,
    *,
    sign_y: float = 1.0,
    n_arc: int = 16,
) -> tuple[tuple[float, float], ...]:
    """Build a strictly simple CCW circular-sector fan polygon touching y=y_edge along [x_mid-w/2, x_mid+w/2]."""
    alpha_rad = math.radians(max(25.0, min(135.0, float(angle_deg))))
    half_a = 0.5 * alpha_rad
    r_in = max(0.08, (0.5 * w_neck) / max(math.sin(half_a), 0.12))
    r_eff = max(r_in + 0.12, float(r_out))
    # Apex coordinates such that the inner chord at radius r_in lies exactly on y = y_edge
    y_apex = y_edge - sign_y * r_in * math.cos(half_a)

    pts: list[tuple[float, float]] = [
        (x_mid - 0.5 * w_neck, y_edge),
        (x_mid + 0.5 * w_neck, y_edge),
    ]
    # Sweep outer arc from right (+half_a) to left (-half_a) around +Y (then mirror/reverse if sign_y < 0)
    for k in range(n_arc + 1):
        ang = (0.5 * math.pi - half_a) + (alpha_rad * k) / n_arc
        px = x_mid + r_eff * math.cos(ang)
        py = y_apex + sign_y * r_eff * math.sin(ang)
        pts.append((px, py))
    if sign_y < 0.0:
        pts.reverse()
    return tuple(pts)


def _planar_ring_loop_poly(
    x0: float,
    d_out: float,
    w_trace: float,
    *,
    shape: str = "octagonal",
    sign_y: float = 1.0,
    l_lead: float = 0.0,
) -> tuple[tuple[float, float], ...]:
    """Single-layer hole-free CCW planar ring/loop inductor ribbon polygon with optional y=0 horizontal leads."""
    w = max(0.06, float(w_trace))
    d = max(2.6 * w, float(d_out))
    lead = max(0.0, float(l_lead))
    x_l0 = x0 + lead
    x_l1 = x_l0 + d
    x_end = x_l1 + lead
    y_bot = -0.5 * w
    y_neck_top = 0.5 * w
    y_top = d - 0.5 * w

    c = min(0.28 * d, 0.35 * (d - 2.0 * w)) if shape == "octagonal" else 0.0
    # Exact constant-width 45 deg diagonal miter: c_in = c - (2 - sqrt(2)) * w
    c_in = max(0.0, c - 0.58578644 * w) if c > 0.65 * w else 0.0

    pts: list[tuple[float, float]] = [
        (x0, y_bot),
        (x_l0 + w, y_bot),
    ]
    if c_in > 1e-4:
        pts.extend(
            [
                (x_l0 + w, y_top - w - c_in),
                (x_l0 + w + c_in, y_top - w),
                (x_l1 - w - c_in, y_top - w),
                (x_l1 - w, y_top - w - c_in),
            ]
        )
    else:
        pts.extend(
            [
                (x_l0 + w, y_top - w),
                (x_l1 - w, y_top - w),
            ]
        )
    pts.extend(
        [
            (x_l1 - w, y_bot),
            (x_end, y_bot),
        ]
    )
    if lead > 1e-4:
        pts.extend(
            [
                (x_end, y_neck_top),
                (x_l1, y_neck_top),
            ]
        )
    if c > 1e-4:
        pts.extend(
            [
                (x_l1, y_top - c),
                (x_l1 - c, y_top),
                (x_l0 + c, y_top),
                (x_l0, y_top - c),
            ]
        )
    else:
        pts.extend(
            [
                (x_l1, y_top),
                (x_l0, y_top),
            ]
        )
    if lead > 1e-4:
        pts.extend(
            [
                (x_l0, y_neck_top),
                (x0, y_neck_top),
            ]
        )

    if sign_y < 0.0:
        pts = [(px, -py) for px, py in reversed(pts)]
    return tuple(pts)


def _t_stub_poly(
    x_mid: float,
    y_edge: float,
    w_neck: float,
    l_neck: float,
    w_patch: float,
    l_patch: float,
    *,
    sign_y: float = 1.0,
) -> tuple[tuple[float, float], ...]:
    """Strictly simple 8-vertex CCW T-shaped shunt open-stub (narrow vertical neck + wide rectangular patch)."""
    wn = max(0.06, float(w_neck))
    ln = max(0.15, float(l_neck))
    wp = max(wn + 0.08, float(w_patch))
    lp = max(0.15, float(l_patch))
    y0 = float(y_edge)
    y1 = y0 + ln
    y2 = y1 + lp
    pts: list[tuple[float, float]] = [
        (x_mid - 0.5 * wn, y0),
        (x_mid + 0.5 * wn, y0),
        (x_mid + 0.5 * wn, y1),
        (x_mid + 0.5 * wp, y1),
        (x_mid + 0.5 * wp, y2),
        (x_mid - 0.5 * wp, y2),
        (x_mid - 0.5 * wp, y1),
        (x_mid - 0.5 * wn, y1),
    ]
    if sign_y < 0.0:
        pts = [(px, -py) for px, py in reversed(pts)]
    return tuple(pts)


def _finalize_microstrip_model(
    *,
    params: Microstrip3DParams,
    filter_kind: FilterKind,
    copper_specs: Sequence[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]],
    vias_xy_d: Sequence[tuple[float, float, float]],
    z0: float,
    z1: float,
    margin: float,
    stages_override: Sequence[dict[str, Any]] | None = None,
) -> Filter3DModel:
    all_xs = [p[0] for _, _, _, poly in copper_specs for p in poly]
    all_ys = [p[1] for _, _, _, poly in copper_specs for p in poly]
    raw_x_min, raw_x_max = min(all_xs), max(all_xs)
    port_xs = [p[0] for _, _, pcat, poly in copper_specs if pcat == "port" for p in poly]
    has_neg_x_port = bool(port_xs) and (min(port_xs) <= raw_x_min + 1e-4)
    has_pos_x_port = bool(port_xs) and (max(port_xs) >= raw_x_max - 1e-4)
    # Add full board margin on any X-edge without an edge-launched port (prevents folded CQ R2/R3 shorting to shield!)
    b_x0_raw = raw_x_min - (0.0 if has_neg_x_port else margin)
    b_x1_raw = raw_x_max + (0.0 if has_pos_x_port else margin)
    cx_shift = 0.5 * (b_x0_raw + b_x1_raw)
    cy_shift = 0.5 * (min(all_ys) + max(all_ys))

    x_board_min = b_x0_raw - cx_shift
    x_board_max = b_x1_raw - cx_shift
    y_board_min = (min(all_ys) - cy_shift) - margin
    y_board_max = (max(all_ys) - cy_shift) + margin

    parts: list[PartMesh3D] = [
        _make_part(
            part_id="ground_plane",
            name="Bottom Copper Ground Plane",
            category="ground",
            material="copper",
            color="#b45309",
            primitives=[
                BoxPrimitive3D(
                    x_board_min,
                    y_board_min,
                    -params.copper_thickness_mm,
                    x_board_max,
                    y_board_max,
                    0.0,
                    dxf_layer="OUTLINE",
                    dxf_emit=False,
                )
            ],
        ),
        _make_part(
            part_id="dielectric_substrate",
            name=f"Dielectric Substrate ({params.substrate_preset}, er={params.substrate_er:g}, h={params.substrate_height_mm:g} mm)",
            category="substrate",
            material=f"rogers_er_{params.substrate_er:g}",
            color="#0f766e",
            primitives=[
                BoxPrimitive3D(
                    x_board_min,
                    y_board_min,
                    0.0,
                    x_board_max,
                    y_board_max,
                    params.substrate_height_mm,
                    dxf_layer="OUTLINE",
                    dxf_emit=True,
                )
            ],
        ),
    ]

    port_meta: list[dict[str, float | str]] = []
    for pid, pname, pcat, poly in copper_specs:
        shifted_poly = tuple((x - cx_shift, y - cy_shift) for x, y in poly)
        dxf_layer = "PORTS" if pcat == "port" else "COPPER_TOP"
        # Visually distinguish input/output coupled feed arms & tap risers (gold) from the N inner resonators (copper)
        is_feed_arm = pcat == "port" or pid in ("coupled_arm_in", "coupled_arm_out", "tap_riser_in", "tap_riser_out")
        color = "#f59e0b" if is_feed_arm else "#d97706"
        parts.append(
            _make_part(
                part_id=pid,
                name=pname,
                category=pcat,
                material="copper",
                color=color,
                primitives=[
                    PolygonPrismPrimitive3D(
                        points_xy=shifted_poly,
                        z_min=z0,
                        z_max=z1,
                        dxf_layer=dxf_layer,
                    )
                ],
            )
        )
        if pcat == "port":
            pxs = [p[0] for p in shifted_poly]
            pys = [p[1] for p in shifted_poly]
            side = "-x" if min(pxs) <= x_board_min + 1e-4 else "+x"
            port_meta.append(
                {
                    "id": pid,
                    "side": side,
                    "x_edge": min(pxs) if side == "-x" else max(pxs),
                    "y_center": 0.5 * (min(pys) + max(pys)),
                    "width_mm": max(pys) - min(pys),
                    "deembed_mm": max(pxs) - min(pxs),
                }
            )

    shifted_vias: list[tuple[float, float, float]] = []
    for idx_v, (vx, vy, vd) in enumerate(vias_xy_d, start=1):
        svx, svy = vx - cx_shift, vy - cy_shift
        shifted_vias.append((round(svx, 5), round(svy, 5), round(vd, 5)))
        parts.append(
            _make_part(
                part_id=f"ground_via_{idx_v}",
                name=f"Ground Via {idx_v} (D={vd:.2f} mm)",
                category="via",
                material="copper",
                color="#e5e7eb",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(svx, svy, -params.copper_thickness_mm),
                        axis="z",
                        length=params.substrate_height_mm + 2.0 * params.copper_thickness_mm,
                        radius=0.5 * vd,
                        segments=16,
                        dxf_layer="TUNING_SCREWS",
                        dxf_emit=True,
                    )
                ],
            )
        )

    # Emit 3D CPWG edge-launch ground pads, mmWave signal-pin tapers, and plated stitching vias
    base_rf_boxes: list[tuple[float, float, float, float]] = []
    edge_launch_ports: list[dict[str, Any]] = []
    for part in parts:
        if part.category not in ("copper_trace", "port"):
            continue
        for prim in part.primitives:
            bb = _prim_xy_bounds(prim)
            if bb is None:
                continue
            base_rf_boxes.append(bb)
            if part.category == "port":
                px0, py0, px1, py1 = bb
                touches_left = abs(px0 - x_board_min) <= 0.25
                touches_right = abs(px1 - x_board_max) <= 0.25
                if touches_left or touches_right:
                    edge_launch_ports.append(
                        {
                            "part_id": part.id,
                            "side": "left" if touches_left else "right",
                            "x0": px0,
                            "x1": px1,
                            "yc": 0.5 * (py0 + py1),
                            "w": max(0.05, py1 - py0),
                            "len": max(0.1, px1 - px0),
                        }
                    )

    cpwg_feat = _collect_cpwg_launch_features(
        bx0=x_board_min,
        by0=y_board_min,
        bx1=x_board_max,
        by1=y_board_max,
        rf_boxes=base_rf_boxes,
        edge_launch_ports=edge_launch_ports,
        existing_vias=shifted_vias,
    )
    for idx_tp, (_port_ref, wing_neg, wing_pos) in enumerate(cpwg_feat["taper_wing_pairs"], start=1):
        parts.append(
            _make_part(
                part_id=f"cpwg_pin_taper_{idx_tp}",
                name=f"CPWG Signal Pin Taper {idx_tp}",
                category="copper_trace",
                material="copper",
                color="#f59e0b",
                primitives=[
                    PolygonPrismPrimitive3D(points_xy=wing_neg, z_min=z0, z_max=z1, dxf_layer="COPPER_TOP"),
                    PolygonPrismPrimitive3D(points_xy=wing_pos, z_min=z0, z_max=z1, dxf_layer="COPPER_TOP"),
                ],
            )
        )
    for idx_gp, gpoly in enumerate(cpwg_feat["ground_polys"], start=1):
        parts.append(
            _make_part(
                part_id=f"cpwg_gnd_pad_{idx_gp}",
                name=f"CPWG Launch Ground Pad {idx_gp}",
                category="copper_trace",
                material="copper",
                color="#b45309",
                primitives=[
                    PolygonPrismPrimitive3D(points_xy=gpoly, z_min=z0, z_max=z1, dxf_layer="COPPER_TOP"),
                ],
            )
        )
    for idx_sv, (svx, svy, svd) in enumerate(cpwg_feat["cpwg_vias"], start=1):
        parts.append(
            _make_part(
                part_id=f"cpwg_stitch_via_{idx_sv}",
                name=f"CPWG Stitching Via {idx_sv} (D={svd:.2f} mm)",
                category="via",
                material="copper",
                color="#e5e7eb",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(svx, svy, -params.copper_thickness_mm),
                        axis="z",
                        length=params.substrate_height_mm + 2.0 * params.copper_thickness_mm,
                        radius=0.5 * svd,
                        segments=16,
                        dxf_layer="TUNING_SCREWS",
                        dxf_emit=True,
                    )
                ],
            )
        )

    if params.shield_enabled:
        wt = max(0.5, float(params.shield_wall_thickness_mm))
        z_air_top = params.substrate_height_mm + max(1.0, float(params.shield_air_height_mm))
        parts.append(
            _make_part(
                part_id="shield_enclosure_lid",
                name=f"Metal Shield Enclosure Lid (Hair={params.shield_air_height_mm:.2f} mm)",
                category="lid",
                material="aluminum",
                color="#94a3b8",
                opacity=0.22,
                cutaway_hide=True,
                primitives=[
                    BoxPrimitive3D(
                        x_board_min - wt,
                        y_board_min - wt,
                        z_air_top,
                        x_board_max + wt,
                        y_board_max + wt,
                        z_air_top + wt,
                        dxf_layer="OUTLINE",
                        dxf_emit=False,
                    )
                ],
            )
        )
        for wid, x0w, y0w, x1w, y1w in (
            ("shield_wall_front", x_board_min - wt, y_board_min - wt, x_board_max + wt, y_board_min),
            ("shield_wall_back", x_board_min - wt, y_board_max, x_board_max + wt, y_board_max + wt),
        ):
            parts.append(
                _make_part(
                    part_id=wid,
                    name=f"Metal Shield Side Wall ({wid})",
                    category="housing",
                    material="aluminum",
                    color="#64748b",
                    opacity=0.35,
                    cutaway_hide=(wid == "shield_wall_front"),
                    primitives=[
                        BoxPrimitive3D(x0w, y0w, 0.0, x1w, y1w, z_air_top, dxf_layer="OUTLINE", dxf_emit=False)
                    ],
                )
            )
        port_sides_ms = {str(pm.get("side", "-x")).lower() for pm in port_meta}
        for side_tag, wid, x0w, x1w in (
            ("-x", "shield_wall_west", x_board_min - wt, x_board_min),
            ("+x", "shield_wall_east", x_board_max, x_board_max + wt),
        ):
            if side_tag not in port_sides_ms:
                parts.append(
                    _make_part(
                        part_id=wid,
                        name=f"Metal Shield End Wall ({wid})",
                        category="housing",
                        material="aluminum",
                        color="#64748b",
                        opacity=0.35,
                        primitives=[
                            BoxPrimitive3D(
                                x0w, y_board_min, 0.0, x1w, y_board_max, z_air_top, dxf_layer="OUTLINE", dxf_emit=False
                            )
                        ],
                    )
                )

    if stages_override is not None:
        resolved_stages = [dict(s) for s in stages_override]
    elif params.stages:
        resolved_stages = []
        for idx_s, raw_s in enumerate(params.stages):
            sd = dict(raw_s)
            if idx_s < len(params.strip_lengths_mm):
                sd["length_mm"] = round(float(params.strip_lengths_mm[idx_s]), 4)
            if idx_s < len(params.strip_widths_mm):
                sd["width_mm"] = round(float(params.strip_widths_mm[idx_s]), 4)
            if idx_s < len(params.gaps_mm) and ("gap_mm" in sd or filter_kind == "microstrip_coupled_line"):
                sd["gap_mm"] = round(float(params.gaps_mm[idx_s]), 4)
            resolved_stages.append(sd)
    else:
        resolved_stages = []

    bbox = _compute_model_bbox(parts)
    return Filter3DModel(
        filter_kind=filter_kind,
        order=params.order,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "style": params.style,
            "substrate_preset": params.substrate_preset,
            "substrate_er": params.substrate_er,
            "substrate_tan_d": params.substrate_tan_d,
            "substrate_height_mm": params.substrate_height_mm,
            "copper_thickness_mm": params.copper_thickness_mm,
            "roughness_rq_um": params.roughness_rq_um,
            "z0_ohm": params.z0_ohm,
            "feed_width_mm": params.feed_width_mm,
            "gaps_mm": [round(float(g), 4) for g in params.gaps_mm],
            "strip_lengths_mm": [round(float(v), 4) for v in params.strip_lengths_mm],
            "shield_enabled": params.shield_enabled,
            "shield_air_height_mm": params.shield_air_height_mm if params.shield_enabled else None,
            "board_bounds_xy_mm": ((x_board_min, y_board_min), (x_board_max, y_board_max)),
            "board_x_bounds_mm": [round(float(x_board_min), 5), round(float(x_board_max), 5)],
            "port_specs": port_meta,
            "via_hits_xy_d_mm": shifted_vias,
            "stages": resolved_stages,
        },
    )
