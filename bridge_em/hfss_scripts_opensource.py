"""Generate openEMS and Palace simulation bundles and waveguide grids."""

from __future__ import annotations

import json
import math
from typing import Any


def _waveguide_grid(planes: list[float], target: float, padding: int) -> list[float]:
    """Subdivide CAD intervals without leaving a short remainder next to a snap plane."""
    anchors = sorted({round(v, 5) for v in planes})
    if len(anchors) < 2 or target <= 0:
        raise ValueError("A waveguide grid needs distinct end planes and a positive cell size.")
    spans = [b - a for a, b in zip(anchors, anchors[1:], strict=False)]
    counts = [max(1, round(span / target)) for span in spans]
    # Refine the coarser side of each transition. Leave headroom for XML rounding.
    changed = True
    while changed:
        changed = False
        for i in range(len(spans) - 1):
            for a, b in ((i, i + 1), (i + 1, i)):
                limit = 1.49 * spans[b] / counts[b]
                if spans[a] / counts[a] > limit:
                    counts[a] = math.ceil(spans[a] / limit)
                    changed = True

    lines = [anchors[0]]
    for start, span, count in zip(anchors[:-1], spans, counts, strict=True):
        lines.extend(round(start + span * j / count, 8) for j in range(1, count + 1))
    left_step, right_step = lines[1] - lines[0], lines[-1] - lines[-2]
    left = [round(lines[0] - j * left_step, 8) for j in range(padding, 0, -1)]
    right = [round(lines[-1] + j * right_step, 8) for j in range(1, padding + 1)]
    return left + lines + right


def build_openems_palace_bundle(
    filter_kind: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    step_filename: str = "filter_model.step",
    *,
    bbox_min_mm: tuple[float, float, float] | None = None,
    bbox_max_mm: tuple[float, float, float] | None = None,
    port_specs: list[dict[str, Any]] | None = None,
    has_metal_stl: bool = True,
    metal_geometry: dict[str, Any] | None = None,
    has_dielectric_stl: bool = False,
    dielectric_er: float = 2.1,
    dielectric_groups: list[dict[str, Any]] | None = None,
    metal_step_filename: str | None = None,
    substrate_height_mm: float | None = None,
    copper_thickness_mm: float | None = None,
    z0_ohm: float = 50.0,
    shield_enabled: bool = False,
    shield_air_height_mm: float | None = None,
    board_x_bounds_mm: list[float] | tuple[float, float] | None = None,
    air_domain_boxes_mm: list[list[float]] | None = None,
    dual_mode: bool = False,
) -> dict[str, Any]:
    """Generate multi-domain Gmsh MSH2 mesh script, AWS Palace FEM JSON, and CAD-backed openEMS FDTD driver."""
    z0_val = max(1.0, float(z0_ohm))
    safe_kind = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(filter_kind or "filter")) or "filter"
    safe_step = (
        "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(step_filename or "filter_model.step"))
        or "filter_model.step"
    )
    safe_metal_step = (
        "".join(
            ch if ch.isalnum() or ch in ("_", "-", ".") else "_"
            for ch in str(metal_step_filename or safe_step)
        )
        or safe_step
    )
    f0_ghz = center_freq_mhz / 1000.0
    bw_ghz = bandwidth_mhz / 1000.0
    is_planar_lpf = safe_kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc")
    if is_planar_lpf:
        f_start_ghz = max(0.005, min(0.05 * f0_ghz, 0.5 * f0_ghz))
        f_stop_ghz = max(f_start_ghz + 0.05, 3.0 * f0_ghz)
    else:
        f_start_ghz = max(min(0.05, 0.5 * f0_ghz), f0_ghz - 2.0 * bw_ghz)
        f_stop_ghz = max(f_start_ghz + 0.01, f0_ghz + 2.0 * bw_ghz)

    bmin = tuple(float(v) for v in (bbox_min_mm or (-25.0, -15.0, 0.0)))
    bmax = tuple(float(v) for v in (bbox_max_mm or (25.0, 15.0, 30.0)))
    dx = max(2.0, bmax[0] - bmin[0])
    dy = max(2.0, bmax[1] - bmin[1])
    dz = max(2.0, bmax[2] - bmin[2])
    is_planar = (
        safe_kind == "siw_cavity"
        or safe_kind.startswith("microstrip_")
        or (
            safe_kind == "bandstop_notch"
            and bool(port_specs and str(port_specs[0].get("kind", "")).lower() == "microstrip")
        )
    )
    is_waveguide = safe_kind in ("waveguide_iris", "waveguide_circular") or bool(
        port_specs and str(port_specs[0].get("kind", "")).lower() in ("waveguide_rect", "waveguide_circ")
    )
    is_siw_coax_probe = is_planar and bool(
        port_specs
        and (
            str(port_specs[0].get("side", "")).lower() == "-z"
            or str(port_specs[0].get("kind", "")).lower() == "coax_probe"
        )
    )
    is_planar_edge = is_planar and not is_siw_coax_probe
    use_shield = bool(shield_enabled) and is_planar
    sub_h = float(substrate_height_mm) if substrate_height_mm is not None and substrate_height_mm > 0 else max(0.254, dz)

    # Direct script-only callers may supply a pre-existing STL without a CAD model.
    if metal_geometry is None:
        metal_geometry = {"boxes": [], "stl_files": ["metal_parts.stl"] if has_metal_stl else []}

    # Normalize multi-material dielectric groups (preserving legacy has_dielectric_stl/dielectric_er callers)
    diel_list: list[dict[str, Any]] = []
    if dielectric_groups:
        for idx, dg in enumerate(dielectric_groups, start=1):
            d_key = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(dg.get("key") or f"diel_{idx}"))
            d_stl = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(dg.get("stl_file") or f"dielectric_{d_key}.stl"))
            d_step = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in str(dg.get("step_file") or f"dielectric_{d_key}.step"))
            diel_list.append(
                {
                    "key": d_key,
                    "attr_id": idx + 1,  # Attribute 1 is reserved for AirDomain
                    "geometry": dg.get("geometry", {"boxes": [], "stl_files": [d_stl]}),
                    "step_file": d_step,
                    "er": max(1.0, float(dg.get("er", 2.1))),
                    "tan_d": max(0.0, float(dg.get("tan_d", 0.0))),
                    "priority": int(dg.get("priority", 50 + idx)),
                    "part_bboxes": [
                        [float(v) for v in bb]
                        for bb in (dg.get("part_bboxes") or [])
                        if isinstance(bb, (list, tuple)) and len(bb) == 6
                    ],
                }
            )
    elif has_dielectric_stl:
        diel_list.append(
            {
                "key": "dielectric",
                "attr_id": 2,
                "geometry": {"boxes": [], "stl_files": ["dielectric_parts.stl"]},
                "step_file": "dielectric_parts.step",
                "er": max(1.0, float(dielectric_er)),
                "tan_d": 0.0,
                "priority": 50,
                "part_bboxes": [[bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]],
            }
        )

    # Air domain envelope:
    # - Planar/SIW open-air: flush with ground/probe-bottom & port X-edges; pad Y and +Z for Absorbing BC.
    # - Planar/SIW shielded: match exact shield_air_height_mm cavity ceiling & metallic PECWalls (no Absorbing BC).
    # - Coaxial/DR/Diplexer/Waveguide: tightly flush with housing/branch boxes so port planes sit strictly on exterior boundary!
    pad_y = 0.0 if (not is_planar or use_shield) else max(1.0, 0.08 * max(dx, dy))
    pad_z_top = (
        max(1.0, float(shield_air_height_mm))
        if (use_shield and shield_air_height_mm is not None and float(shield_air_height_mm) > 0.0)
        else (max(3.0, 5.0 * sub_h) if is_planar else 0.0)
    )
    air_x0 = bmin[0]
    air_y0 = bmin[1] - pad_y
    air_z0 = bmin[2] if (not is_planar or is_siw_coax_probe) else 0.0
    air_dx = dx
    air_dy = dy + 2.0 * pad_y
    air_dz = (sub_h + pad_z_top - air_z0) if is_planar else dz
    use_absorbing_bc = is_planar and (not use_shield)

    # Resolve real per-port geometry independently for every port (supporting heterogeneous multi-axis ports!)
    def_w = max(0.4, min(2.0, 0.12 * min(dy, dz)))
    resolved_ports: list[dict[str, Any]] = []
    wg_a_mm = max(2.0, dy)
    wg_b_mm = max(1.0, dz)

    if is_waveguide:
        p1_raw = port_specs[0] if (port_specs and len(port_specs) >= 2) else {}
        p2_raw = port_specs[1] if (port_specs and len(port_specs) >= 2) else {}
        wg_a_mm = max(0.5, float(p1_raw.get("width_mm", dy)))
        wg_b_mm = max(0.25, float(p1_raw.get("height_mm", dz)))
        if safe_kind == "waveguide_circular" or str(p1_raw.get("kind", "")).lower() == "waveguide_circ":
            # Exact TE11 circular waveguide cutoff: fc = 1.84118 * c / (2 * pi * R) = 1.84118 * c / (pi * D)
            fc10_ghz = (1.84118378 * 299.792458) / (math.pi * wg_a_mm)
        else:
            fc10_ghz = 299.792458 / (2.0 * wg_a_mm)
        f_start_ghz = max(f_start_ghz, round(1.03 * fc10_ghz, 4))
        f_stop_ghz = max(f_start_ghz + 0.05, f_stop_ghz)
        for p_idx, (ps, def_x, def_sgn) in enumerate(((p1_raw, bmin[0], -1.0), (p2_raw, bmax[0], 1.0)), start=1):
            c_raw = ps.get("center_mm")
            pc = (
                (float(c_raw[0]), float(c_raw[1]), float(c_raw[2]))
                if isinstance(c_raw, (list, tuple)) and len(c_raw) == 3
                else (def_x, 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2]))
            )
            ax_k = str(ps.get("axis", "x")).lower()
            sgn_k = float(ps.get("sign", def_sgn))
            e_dir_k = str(ps.get("e_dir", "z")).lower()
            resolved_ports.append(
                {
                    "index": p_idx,
                    "mode": "waveguide_rect",
                    "center": pc,
                    "axis": ax_k,
                    "sign": sgn_k,
                    "exc_dir": e_dir_k,
                    "width_mm": max(0.5, float(ps.get("width_mm", wg_a_mm))),
                    "height_mm": max(0.25, float(ps.get("height_mm", wg_b_mm))),
                }
            )
    elif is_planar_edge:
        ps_list = list(port_specs[:2]) if (port_specs and len(port_specs) >= 2) else [{}, {}]
        for p_idx, (ps, def_side, def_x) in enumerate(
            ((ps_list[0], "-x", bmin[0]), (ps_list[1], "+x", bmax[0])), start=1
        ):
            side_k = str(ps.get("side", def_side)).lower()
            px_k = float(ps["x_edge"]) if "x_edge" in ps else def_x
            py_k = float(ps["y_center"]) if "y_center" in ps else 0.5 * (bmin[1] + bmax[1])
            pw_k = max(0.15, float(ps.get("width_mm", def_w)))
            resolved_ports.append(
                {
                    "index": p_idx,
                    "mode": "planar_edge",
                    "side": side_k,
                    "center": (px_k, py_k, 0.5 * sub_h),
                    "axis": "x",
                    "sign": -1.0 if side_k == "-x" else 1.0,
                    "exc_dir": "z",
                    "width_mm": pw_k,
                }
            )
        ported_sides = {str(p["side"]).lower() for p in resolved_ports}
        neg_x_ports = [float(p["center"][0]) for p in resolved_ports if str(p["side"]).lower() == "-x"]
        pos_x_ports = [float(p["center"][0]) for p in resolved_ports if str(p["side"]).lower() == "+x"]
        if use_shield:
            bx0_lim = (
                float(board_x_bounds_mm[0])
                if (board_x_bounds_mm is not None and len(board_x_bounds_mm) == 2)
                else (min(neg_x_ports) if neg_x_ports else bmin[0])
            )
            bx1_lim = (
                float(board_x_bounds_mm[1])
                if (board_x_bounds_mm is not None and len(board_x_bounds_mm) == 2)
                else (max(pos_x_ports) if pos_x_ports else bmax[0])
            )
            air_x0 = bx0_lim if ("-x" in ported_sides) else min(bmin[0], *(p["center"][0] for p in resolved_ports))
            air_x1 = bx1_lim if ("+x" in ported_sides) else max(bmax[0], *(p["center"][0] for p in resolved_ports))
            air_dx = max(0.1, air_x1 - air_x0)
        else:
            air_x0 = min(bmin[0], *(p["center"][0] for p in resolved_ports))
            air_dx = max(bmax[0], *(p["center"][0] for p in resolved_ports)) - air_x0
    else:
        # Coaxial 3D ports (coaxial_cavity, dielectric_resonator, diplexer_manifold, or SIW coax_probe)
        raw_list = list(port_specs) if (port_specs and len(port_specs) >= 2) else [
            {"center_mm": [bmin[0], 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])], "axis": "x", "sign": -1.0},
            {"center_mm": [bmax[0], 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])], "axis": "x", "sign": 1.0},
        ]
        for p_idx, ps in enumerate(raw_list, start=1):
            c_raw = ps.get("center_mm")
            if isinstance(c_raw, (list, tuple)) and len(c_raw) == 3:
                pc = (float(c_raw[0]), float(c_raw[1]), float(c_raw[2]))
            else:
                def_x = bmin[0] if p_idx == 1 else bmax[0]
                pc = (def_x, 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2]))
            r_d = max(0.25, float(ps.get("diel_radius_mm", ps.get("radius_mm", max(0.4, def_w)))))
            r_p = max(0.06, min(0.75 * r_d, float(ps.get("pin_radius_mm", 0.30 * r_d))))
            ax_k = str(ps.get("axis", "z" if is_siw_coax_probe else "x")).lower()
            sgn_k = float(ps.get("sign", -1.0 if (p_idx == 1 or is_siw_coax_probe) else 1.0))
            ax_i_k = {"x": 0, "y": 1, "z": 2}.get(ax_k, 0)
            exc_i_k = 2 if ax_i_k in (0, 1) else 0
            resolved_ports.append(
                {
                    "index": p_idx,
                    "mode": "coax_probe" if is_siw_coax_probe else "coax",
                    "center": pc,
                    "axis": ax_k,
                    "sign": sgn_k,
                    "exc_dir": ("x", "y", "z")[exc_i_k],
                    "r_diel": r_d,
                    "r_pin": r_p,
                    "width_mm": r_d,
                }
            )
        if is_siw_coax_probe and resolved_ports:
            air_z0 = min(air_z0, *(p["center"][2] for p in resolved_ports))
            air_dz = (sub_h + pad_z_top) - air_z0

    num_ports = len(resolved_ports)
    pec_attr_id = num_ports + 1
    abs_attr_id = pec_attr_id + 1

    # Build multi-domain Gmsh OpenCASCADE script that preserves EVERY dielectric material volume
    # while carving ONLY conductors (metal_parts.step) out as PEC!
    planar_port_geo_lines: list[str] = []
    if is_planar_edge:
        # Explicit planar microstrip/SIW lumped port sheets embedded conformally into boundary walls
        for rp in resolved_ports:
            idx_pp = int(rp["index"])
            pc_x, pc_y, _ = rp["center"]
            pw = float(rp["width_mm"])
            ya, yb = pc_y - 0.5 * pw, pc_y + 0.5 * pw
            planar_port_geo_lines.extend(
                [
                    f"pp{idx_pp}_1 = newp; Point(pp{idx_pp}_1) = {{{pc_x:.4f}, {ya:.4f}, 0.0}};",
                    f"pp{idx_pp}_2 = newp; Point(pp{idx_pp}_2) = {{{pc_x:.4f}, {yb:.4f}, 0.0}};",
                    f"pp{idx_pp}_3 = newp; Point(pp{idx_pp}_3) = {{{pc_x:.4f}, {yb:.4f}, {sub_h:.4f}}};",
                    f"pp{idx_pp}_4 = newp; Point(pp{idx_pp}_4) = {{{pc_x:.4f}, {ya:.4f}, {sub_h:.4f}}};",
                    f"pl{idx_pp}_1 = newl; Line(pl{idx_pp}_1) = {{pp{idx_pp}_1, pp{idx_pp}_2}};",
                    f"pl{idx_pp}_2 = newl; Line(pl{idx_pp}_2) = {{pp{idx_pp}_2, pp{idx_pp}_3}};",
                    f"pl{idx_pp}_3 = newl; Line(pl{idx_pp}_3) = {{pp{idx_pp}_3, pp{idx_pp}_4}};",
                    f"pl{idx_pp}_4 = newl; Line(pl{idx_pp}_4) = {{pp{idx_pp}_4, pp{idx_pp}_1}};",
                    f"pcl{idx_pp} = newcl; Curve Loop(pcl{idx_pp}) = {{pl{idx_pp}_1, pl{idx_pp}_2, pl{idx_pp}_3, pl{idx_pp}_4}};",
                    f"p{idx_pp}_rect = news; Plane Surface(p{idx_pp}_rect) = {{pcl{idx_pp}}};",
                ]
            )

    # Support multi-box union air domain (e.g., non-convex T-junction diplexer) so every port sits on exterior boundary!
    valid_domain_boxes = [
        [float(v) for v in bb]
        for bb in (air_domain_boxes_mm or [])
        if isinstance(bb, (list, tuple)) and len(bb) == 6
    ]
    if len(valid_domain_boxes) >= 2:
        air_box_init_lines: list[str] = []
        box_vars: list[str] = []
        for b_i, bb in enumerate(valid_domain_boxes):
            bv = f"air_box_{b_i}"
            box_vars.append(bv)
            air_box_init_lines.append(f"{bv} = newv;")
            air_box_init_lines.append(
                f"Box({bv}) = {{{bb[0]:.4f}, {bb[1]:.4f}, {bb[2]:.4f}, "
                f"{max(0.1, bb[3] - bb[0]):.4f}, {max(0.1, bb[4] - bb[1]):.4f}, {max(0.1, bb[5] - bb[2]):.4f}}};"
            )
        rest_boxes = ", ".join(box_vars[1:])
        air_box_init_lines.append(
            f"air_box_vols() = BooleanUnion{{ Volume{{{box_vars[0]}}}; Delete; }}{{ Volume{{{rest_boxes}}}; Delete; }};"
        )
        air_box_geo_decl = "\n".join(air_box_init_lines)
        air_box_ref = "air_box_vols()"
    elif safe_kind == "waveguide_circular":
        # Cylindrical air domain strictly inside the circular waveguide barrel wall (never square-box corner spill!)
        air_r_cyl = max(0.5, 0.5 * min(air_dy, air_dz))
        air_cy_cyl = air_y0 + 0.5 * air_dy
        air_cz_cyl = air_z0 + 0.5 * air_dz
        air_box_geo_decl = (
            "air_box = newv;\n"
            f"Cylinder(air_box) = {{{air_x0:.4f}, {air_cy_cyl:.4f}, {air_cz_cyl:.4f}, {air_dx:.4f}, 0.0, 0.0, {air_r_cyl:.4f}}};"
        )
        air_box_ref = "air_box"
    else:
        air_box_geo_decl = (
            "air_box = newv;\n"
            f"Box(air_box) = {{{air_x0:.4f}, {air_y0:.4f}, {air_z0:.4f}, {air_dx:.4f}, {air_dy:.4f}, {air_dz:.4f}}};"
        )
        air_box_ref = "air_box"

    # Sort dielectric groups by ascending total bounding-box volume so nested inner dielectrics are claimed
    # before outer enclosing dielectrics (preventing Volume In BoundingBox from swallowing inner domains!).
    def _diel_group_vol(dg_item: dict[str, Any]) -> float:
        bbs = dg_item.get("part_bboxes") or [[bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]]
        return sum(
            max(1e-6, (bb[3] - bb[0]) * (bb[4] - bb[1]) * (bb[5] - bb[2]))
            for bb in bbs
        )

    diel_import_lines: list[str] = []
    diel_post_frag_lines: list[str] = []
    if diel_list:
        diel_import_lines.append("all_diel_vols() = {};")
        diel_post_frag_lines.append("diel_claimed() = {};")
        for dg in diel_list:
            k = dg["key"]
            diel_import_lines.append(f'raw_diel_{k}() = ShapeFromFile("{dg["step_file"]}");')
            diel_import_lines.append(
                f"diel_{k}() = BooleanDifference{{ Volume{{raw_diel_{k}()}}; Delete; }}{{ Volume{{metal_vols()}}; }};"
            )
            diel_import_lines.append(f"all_diel_vols() += {{diel_{k}()}};")

        for dg in sorted(diel_list, key=_diel_group_vol):
            k = dg["key"]
            # Re-identify live post-BooleanFragments dielectric volumes via per-part bounding boxes
            # (never referencing deleted pre-fragment IDs!) and exclude already-claimed nested volumes.
            diel_post_frag_lines.append(f"post_diel_{k}() = {{}};")
            part_bbs = dg["part_bboxes"] or [[bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]]
            for x0b, y0b, z0b, x1b, y1b, z1b in part_bbs:
                diel_post_frag_lines.append(
                    f"post_diel_{k}() += Volume In BoundingBox{{"
                    f"{x0b - 0.05:.4f}, {y0b - 0.05:.4f}, {z0b - 0.05:.4f}, "
                    f"{x1b + 0.05:.4f}, {y1b + 0.05:.4f}, {z1b + 0.05:.4f}}};"
                )
            diel_post_frag_lines.append(
                f"If (#diel_claimed() > 0)\n"
                f"  post_diel_{k}() -= {{diel_claimed()}};\n"
                f"EndIf\n"
                f"If (#post_diel_{k}() > 0)\n"
                f'  Physical Volume("Diel_{k}", {dg["attr_id"]}) = {{post_diel_{k}()}};\n'
                f"  diel_claimed() += {{post_diel_{k}()}};\n"
                f"  air_rem() -= {{post_diel_{k}()}};\n"
                f"EndIf"
            )

        frag_rhs = (
            "Volume{all_diel_vols()}; Surface{p1_rect, p2_rect}; Delete;"
            if is_planar_edge
            else "Volume{all_diel_vols()}; Delete;"
        )
        gmsh_domain_ops = "\n".join(
            [
                *planar_port_geo_lines,
                *diel_import_lines,
                f"air_fluid() = BooleanDifference{{ Volume{{{air_box_ref}}}; Delete; }}{{ Volume{{metal_vols()}}; Volume{{all_diel_vols()}}; }};",
                "Delete{ Volume{metal_vols()}; }",
                "// Conformal interface mesh between air, dielectric volumes, and explicit port sheets",
                f"frag_all() = BooleanFragments{{ Volume{{air_fluid()}}; Delete; }}{{ {frag_rhs} }};",
                "frag_vols() = Volume{:};",
                "air_rem() = frag_vols();",
                *diel_post_frag_lines,
                "If (#air_rem() > 0)",
                '  Physical Volume("AirDomain", 1) = {air_rem()};',
                "EndIf",
                "// Abs(CombinedBoundary) selects ONLY exterior PEC/absorbing/port walls (excluding internal air-dielectric interfaces) with unsigned tags!",
                "all_s() = Abs(CombinedBoundary{ Volume{frag_vols()}; });",
            ]
        )
    else:
        gmsh_domain_ops = "\n".join(
            [
                *planar_port_geo_lines,
                f"fluid_vols() = BooleanDifference{{ Volume{{{air_box_ref}}}; Delete; }}{{ Volume{{metal_vols()}}; Delete; }};",
                *(
                    [
                        "frag_all() = BooleanFragments{ Volume{fluid_vols()}; Delete; }{ Surface{p1_rect, p2_rect}; Delete; };",
                        "fluid_vols() = Volume{:};",
                    ]
                    if is_planar_edge
                    else []
                ),
                'Physical Volume("AirDomain", 1) = {fluid_vols()};',
                "all_s() = Abs(CombinedBoundary{ Volume{fluid_vols()}; });",
            ]
        )

    # Per-port Gmsh BoundingBox surface selectors
    port_sel_geo = ""
    port_phys_geo = ""
    port_pec_sub_geo = ""
    port_abs_sub_geo = ""
    for rp in resolved_ports:
        p_idx = int(rp["index"])
        pc = rp["center"]
        if rp["mode"] == "planar_edge":
            pw = float(rp["width_mm"])
            p_bb = (
                pc[0] - 0.10, pc[1] - 0.55 * pw, -0.05,
                pc[0] + 0.10, pc[1] + 0.55 * pw, sub_h + 0.05,
            )
        elif rp["mode"] == "waveguide_rect":
            ax_k = rp["axis"]
            w_ap = float(rp["width_mm"])
            h_ap = float(rp["height_mm"])
            if ax_k == "x":
                p_bb = (
                    pc[0] - 0.12, pc[1] - 0.5 * w_ap - 0.05, pc[2] - 0.5 * h_ap - 0.05,
                    pc[0] + 0.12, pc[1] + 0.5 * w_ap + 0.05, pc[2] + 0.5 * h_ap + 0.05,
                )
            elif ax_k == "y":
                p_bb = (
                    pc[0] - 0.5 * w_ap - 0.05, pc[1] - 0.12, pc[2] - 0.5 * h_ap - 0.05,
                    pc[0] + 0.5 * w_ap + 0.05, pc[1] + 0.12, pc[2] + 0.5 * h_ap + 0.05,
                )
            else:
                p_bb = (
                    pc[0] - 0.5 * w_ap - 0.05, pc[1] - 0.5 * h_ap - 0.05, pc[2] - 0.12,
                    pc[0] + 0.5 * w_ap + 0.05, pc[1] + 0.5 * h_ap + 0.05, pc[2] + 0.12,
                )
        else:
            ax_k = rp["axis"]
            tol_p = max(0.35, 1.15 * float(rp["r_diel"]))
            p_bb = (
                pc[0] - (0.12 if ax_k == "x" else tol_p),
                pc[1] - (0.12 if ax_k == "y" else tol_p),
                pc[2] - (0.12 if ax_k == "z" else tol_p),
                pc[0] + (0.12 if ax_k == "x" else tol_p),
                pc[1] + (0.12 if ax_k == "y" else tol_p),
                pc[2] + (0.12 if ax_k == "z" else tol_p),
            )
        port_sel_geo += (
            f"p{p_idx}_s() = Surface In BoundingBox{{\n"
            f"  {p_bb[0]:.4f}, {p_bb[1]:.4f}, {p_bb[2]:.4f},\n"
            f"  {p_bb[3]:.4f}, {p_bb[4]:.4f}, {p_bb[5]:.4f}\n"
            f"}};\n"
        )
        port_phys_geo += (
            f"If (#p{p_idx}_s() > 0)\n"
            f'  Physical Surface("Port{p_idx}", {p_idx}) = {{p{p_idx}_s()}};\n'
            f"ElseIf (#all_s() >= {p_idx})\n"
            f'  Physical Surface("Port{p_idx}", {p_idx}) = {{all_s({p_idx - 1})}};\n'
            f"EndIf\n"
        )
        port_pec_sub_geo += (
            f"If (#p{p_idx}_s() > 0)\n"
            f"  pec_s() -= {{p{p_idx}_s()}};\n"
            f"EndIf\n"
        )
        port_abs_sub_geo += (
            f"If (#p{p_idx}_s() > 0)\n"
            f"  abs_s() -= {{p{p_idx}_s()}};\n"
            f"EndIf\n"
        )

    if use_absorbing_bc:
        air_x1, air_y1, air_z1 = air_x0 + air_dx, air_y0 + air_dy, air_z0 + air_dz
        planar_absorbing_geo = f"""// Open-air outer faces (top + 4 sides, excluding ports) assigned 2nd-order Absorbing BC (Attr {abs_attr_id})
abs_s() = {{}};
abs_s() += Surface In BoundingBox{{{air_x0 - 0.05:.4f}, {air_y0 - 0.05:.4f}, {air_z1 - 0.05:.4f}, {air_x1 + 0.05:.4f}, {air_y1 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
abs_s() += Surface In BoundingBox{{{air_x0 - 0.05:.4f}, {air_y0 - 0.05:.4f}, {air_z0 - 0.05:.4f}, {air_x1 + 0.05:.4f}, {air_y0 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
abs_s() += Surface In BoundingBox{{{air_x0 - 0.05:.4f}, {air_y1 - 0.05:.4f}, {air_z0 - 0.05:.4f}, {air_x1 + 0.05:.4f}, {air_y1 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
abs_s() += Surface In BoundingBox{{{air_x0 - 0.05:.4f}, {air_y0 - 0.05:.4f}, {air_z0 - 0.05:.4f}, {air_x0 + 0.05:.4f}, {air_y1 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
abs_s() += Surface In BoundingBox{{{air_x1 - 0.05:.4f}, {air_y0 - 0.05:.4f}, {air_z0 - 0.05:.4f}, {air_x1 + 0.05:.4f}, {air_y1 + 0.05:.4f}, {air_z1 + 0.05:.4f}}};
{port_abs_sub_geo}If (#abs_s() > 0)
  Physical Surface("AbsorbingWalls", {abs_attr_id}) = {{abs_s()}};
  pec_s() -= {{abs_s()}};
EndIf
"""
    else:
        planar_absorbing_geo = ""

    gmsh_geo = f"""// Auto-generated Multi-Domain Gmsh script for {safe_kind} (MSH v2.2 for AWS Palace)
SetFactory("OpenCASCADE");
metal_vols() = ShapeFromFile("{safe_metal_step}");
{air_box_geo_decl}
// Carve ONLY metallic conductors as PEC while preserving all dielectric volumes as separate material domains!
{gmsh_domain_ops}
{port_sel_geo}{port_phys_geo}pec_s() = all_s();
{port_pec_sub_geo}{planar_absorbing_geo}If (#pec_s() > 0)
  Physical Surface("PECWalls", {pec_attr_id}) = {{pec_s()}};
EndIf
Mesh.MshFileVersion = 2.2;
Mesh.CharacteristicLengthMin = {max(0.15, min(0.5, 0.04 * min(dx, dy, dz))):.4f};
Mesh.CharacteristicLengthMax = {max(0.8, min(3.0, 0.12 * max(dx, dy, dz))):.4f};
Mesh.Algorithm3D = 1; // Delaunay
Mesh 3;
Save "filter_mesh.msh";
"""

    palace_materials: list[dict[str, Any]] = [
        {"Attributes": [1], "Permittivity": 1.0, "Permeability": 1.0}
    ]
    for dg in diel_list:
        mat_entry: dict[str, Any] = {
            "Attributes": [dg["attr_id"]],
            "Permittivity": round(float(dg["er"]), 4),
            "Permeability": 1.0,
        }
        if float(dg["tan_d"]) > 0.0:
            mat_entry["LossTan"] = round(float(dg["tan_d"]), 6)
        palace_materials.append(mat_entry)

    # AWS Palace boundaries:
    # - Waveguide: modal WavePort (Mode 1 = TE10)
    # - Planar edge microstrip/SIW: LumpedPort Direction "+Z"
    # - Coaxial (cavity/DR/diplexer/SIW coax_probe): LumpedPort Direction "+R"
    palace_boundaries: dict[str, Any] = {
        "PEC": {"Attributes": [pec_attr_id]},
    }
    if use_absorbing_bc:
        palace_boundaries["Absorbing"] = {"Attributes": [abs_attr_id], "Order": 2}
    palace_port_mode_map: dict[str, Any] | None = None
    if is_waveguide:
        if safe_kind == "waveguide_circular" and bool(dual_mode):
            # Dual-mode circular waveguide: excite both orthogonal degenerate TE11 modes (Mode 1 & Mode 2)
            wp_entries: list[dict[str, Any]] = []
            mode_ports: list[dict[str, Any]] = []
            wp_idx = 1
            for p_i in range(1, num_ports + 1):
                role = "input" if p_i == 1 else ("output" if p_i == 2 else f"port{p_i}")
                for mode_num in (1, 2):
                    wp_entries.append(
                        {"Index": wp_idx, "Attributes": [p_i], "Mode": mode_num, "Excitation": wp_idx}
                    )
                    mode_ports.append(
                        {
                            "touchstone_port": wp_idx,
                            "physical_port": p_i,
                            "direction": role,
                            "mode": mode_num,
                            "label": f"Port{p_i}_TE11_Mode{mode_num}",
                        }
                    )
                    wp_idx += 1
            palace_boundaries["WavePort"] = wp_entries
            if len(mode_ports) == 4:
                palace_port_mode_map = {
                    "port_count": 4,
                    "dual_mode": True,
                    "touchstone_ext": ".s4p",
                    "ports": mode_ports,
                    "co_polar_transmission": ["S31", "S42"],
                    "cross_polar_transmission": ["S41", "S32"],
                    "cross_polar_leakage": ["S21", "S43"],
                    "modal_reflection": ["S11", "S22", "S33", "S44"],
                }
        else:
            palace_boundaries["WavePort"] = [
                {"Index": p_i, "Attributes": [p_i], "Mode": 1, "Excitation": p_i}
                for p_i in range(1, num_ports + 1)
            ]
    else:
        palace_port_dir = "+Z" if is_planar_edge else "+R"
        palace_boundaries["LumpedPort"] = [
            {"Index": p_i, "Attributes": [p_i], "R": round(z0_val, 4), "Direction": palace_port_dir, "Excitation": p_i}
            for p_i in range(1, num_ports + 1)
        ]
    palace_cfg = json.dumps(
        {
            "Problem": {
                "Type": "Driven",
                "Verbose": 2,
                "Output": "postpro",
            },
            "Model": {
                "Mesh": "filter_mesh.msh",
                "L0": 1e-3,
            },
            "Domains": {
                "Materials": palace_materials,
            },
            "Boundaries": palace_boundaries,
            "Solver": {
                "Order": 2,
                "Driven": {
                    "MinFreq": round(f_start_ghz, 4),
                    "MaxFreq": round(f_stop_ghz, 4),
                    "FreqStep": round(max(0.0005, bw_ghz / 20.0), 5),
                    "AdaptiveTol": 1e-3,
                },
            },
        },
        indent=2,
    )

    # openEMS port geometry & critical Yee mesh snap lines (per-port independent axis & excitation direction!)
    snap_x: list[float] = [round(bmin[0], 5), round(bmax[0], 5)]
    snap_y: list[float] = [round(bmin[1], 5), round(bmax[1], 5)]
    snap_z: list[float] = [round(bmin[2], 5), round(bmax[2], 5)]
    priority_snap_x: list[float] = []
    priority_snap_y: list[float] = []
    priority_snap_z: list[float] = []
    port_priority = 90
    all_openems_ports: list[dict[str, Any]] = []

    rect_te10 = safe_kind == "waveguide_iris" and all(
        p["axis"] == "x" and p["exc_dir"] == "z" for p in resolved_ports
    )
    if rect_te10:
        # Resolve both faces of each iris. A folded guide also has a closed end
        # opposite its two feeds. Two clear cells separate the source from PML_8.
        x_faces = [p["center"][0] for p in resolved_ports]
        x_faces.extend(corner[0] for box in metal_geometry["boxes"] for corner in box)
        if len({round(x, 5) for x in x_faces}) == 1:
            x_faces.extend([bmin[0], bmax[0]])
        max_step = min(5.0, wg_a_mm / 18, wg_b_mm / 8, 299.792458 / (20 * f_stop_ghz))
        py_x_lines = _waveguide_grid(x_faces, max_step, padding=11)

    if is_planar_edge:
        priority_snap_z.extend([0.0, round(0.5 * sub_h, 5), round(sub_h, 5)])
        snap_z.extend(priority_snap_z)
        for rp in resolved_ports:
            pc = rp["center"]
            pw = float(rp["width_mm"])
            side_k = rp["side"]
            px0 = pc[0] if side_k == "-x" else (pc[0] - max(0.2, 0.4 * pw))
            px1 = (pc[0] + max(0.2, 0.4 * pw)) if side_k == "-x" else pc[0]
            p_lo = [round(px0, 4), round(pc[1] - 0.5 * pw, 4), 0.0]
            p_hi = [round(px1, 4), round(pc[1] + 0.5 * pw, 4), round(sub_h, 4)]
            all_openems_ports.append(
                {
                    "index": int(rp["index"]),
                    "mode": "lumped",
                    "p_lo": p_lo,
                    "p_hi": p_hi,
                    "exc_dir": "z",
                    "z0_ohm": z0_val,
                }
            )
            priority_snap_x.extend([round(px0, 5), round(px1, 5)])
            priority_snap_y.extend([round(pc[1] - 0.5 * pw, 5), round(pc[1] + 0.5 * pw, 5)])
            snap_x.extend([round(px0, 5), round(px1, 5)])
            snap_y.extend([round(pc[1] - 0.5 * pw, 5), round(pc[1], 5), round(pc[1] + 0.5 * pw, 5)])
    elif is_waveguide:
        if safe_kind == "waveguide_circular":
            fc10_hz = (1.84118378 * 299_792_458.0) / (math.pi * wg_a_mm * 1e-3)
        else:
            fc10_hz = 299_792_458.0 / (2.0 * wg_a_mm * 1e-3)
        f0_hz_wg = max(float(center_freq_mhz) * 1e6, 1.05 * fc10_hz)
        z_te10 = 376.730313668 / math.sqrt(max(0.05, 1.0 - (fc10_hz / f0_hz_wg) ** 2))
        for rp in resolved_ports:
            pc = rp["center"]
            ax_k = str(rp["axis"]).lower()
            ax_i_k = {"x": 0, "y": 1, "z": 2}.get(ax_k, 0)
            sgn_k = float(rp["sign"])
            w_ap = float(rp["width_mm"])
            h_ap = float(rp["height_mm"])
            # Preserve inward propagation direction for openEMS AddRectWaveGuidePort:
            # Port 1 (sgn_k < 0 at -X): start[ax] < stop[ax] (+X inward into filter)
            # Port 2 (sgn_k > 0 at +X): start[ax] > stop[ax] (-X inward into filter — NEVER min/max sort!)
            a0 = pc[ax_i_k]
            if rect_te10:
                face = py_x_lines.index(round(a0, 5))
                # Measure at the flange between equal cells. Launch one cell
                # upstream in the straight sleeve, clear of the measurement plane.
                a1 = py_x_lines[face]
                a0 = py_x_lines[face + (1 if sgn_k > 0 else -1)]
            else:
                a1 = pc[ax_i_k] - (0.25 if sgn_k > 0 else -0.25)
            p_start = [round(a0, 8), round(pc[1] - 0.5 * w_ap, 5), round(pc[2] - 0.5 * h_ap, 5)]
            p_stop = [round(a1, 5), round(pc[1] + 0.5 * w_ap, 5), round(pc[2] + 0.5 * h_ap, 5)]
            if ax_i_k != 0:
                p_start[0], p_stop[0] = round(pc[0] - 0.5 * w_ap, 5), round(pc[0] + 0.5 * w_ap, 5)
                p_start[ax_i_k], p_stop[ax_i_k] = round(a0, 5), round(a1, 5)
            p_min_bb = [min(p_start[k], p_stop[k]) for k in range(3)]
            p_max_bb = [max(p_start[k], p_stop[k]) for k in range(3)]
            all_openems_ports.append(
                {
                    "index": int(rp["index"]),
                    "mode": "waveguide_rect",
                    "p_lo": p_start,
                    "p_hi": p_stop,
                    "p_min": p_min_bb,
                    "p_max": p_max_bb,
                    "center": [round(pc[0], 5), round(pc[1], 5), round(pc[2], 5)],
                    "sign": sgn_k,
                    "prop_dir": ax_k,
                    "exc_dir": rp["exc_dir"],
                    "a_m": round(w_ap * 1e-3, 7),
                    "b_m": round(h_ap * 1e-3, 7),
                    "width_mm": round(w_ap, 5),
                    "height_mm": round(h_ap, 5),
                    "z0_ohm": round(z_te10, 5),
                }
            )
            priority_snap_x.extend([p_min_bb[0], p_max_bb[0]])
            priority_snap_y.extend([p_min_bb[1], p_max_bb[1]])
            priority_snap_z.extend([p_min_bb[2], p_max_bb[2]])
            snap_x.extend([p_min_bb[0], p_max_bb[0]])
            snap_y.extend([p_min_bb[1], p_max_bb[1]])
            snap_z.extend([p_min_bb[2], p_max_bb[2]])
    else:
        if is_siw_coax_probe:
            priority_snap_z.extend([0.0, round(0.5 * sub_h, 5), round(sub_h, 5)])
            snap_z.extend(priority_snap_z)
        for rp in resolved_ports:
            pc = rp["center"]
            ax_k = rp["axis"]
            sgn_k = float(rp["sign"])
            r_pin_k = float(rp["r_pin"])
            r_diel_k = float(rp["r_diel"])
            ax_i_k = {"x": 0, "y": 1, "z": 2}.get(ax_k, 0)
            exc_i_k = 2 if ax_i_k in (0, 1) else 0
            other_i_k = 3 - ax_i_k - exc_i_k
            exc_dir_k = ("x", "y", "z")[exc_i_k]
            lo = [0.0, 0.0, 0.0]
            hi = [0.0, 0.0, 0.0]
            a0 = pc[ax_i_k]
            a1 = pc[ax_i_k] - (0.25 if sgn_k > 0 else -0.25)
            lo[ax_i_k], hi[ax_i_k] = round(min(a0, a1), 4), round(max(a0, a1), 4)
            lo[exc_i_k], hi[exc_i_k] = round(pc[exc_i_k] + r_pin_k, 4), round(pc[exc_i_k] + r_diel_k, 4)
            lo[other_i_k], hi[other_i_k] = round(pc[other_i_k] - 0.5 * r_pin_k, 4), round(pc[other_i_k] + 0.5 * r_pin_k, 4)
            all_openems_ports.append(
                {
                    "index": int(rp["index"]),
                    "mode": "lumped",
                    "p_lo": lo,
                    "p_hi": hi,
                    "exc_dir": exc_dir_k,
                    "z0_ohm": z0_val,
                }
            )
            priority_snap_x.extend([lo[0], hi[0]])
            priority_snap_y.extend([lo[1], hi[1]])
            priority_snap_z.extend([lo[2], hi[2]])
            snap_x.extend([lo[0], hi[0]])
            snap_y.extend([lo[1], hi[1]])
            snap_z.extend([lo[2], hi[2]])

    gx0, gx1 = round(air_x0 - 2.0, 4), round(air_x0 + air_dx + 2.0, 4)
    gy0, gy1 = round(air_y0 - 2.0, 4), round(air_y0 + air_dy + 2.0, 4)
    gz0, gz1 = round(air_z0 - 1.0, 4), round(air_z0 + air_dz + 2.0, 4)
    nx_g = max(31, min(91, int(round((gx1 - gx0) / max(0.4, min(1.5, dx / 40.0)))) + 1))
    ny_g = max(21, min(71, int(round((gy1 - gy0) / max(0.4, min(1.5, dy / 30.0)))) + 1))
    nz_g = max(21, min(61, int(round((gz1 - gz0) / max(0.3, min(1.5, dz / 25.0)))) + 1))

    def _merge_grid_lines_list(
        lo_v: float,
        hi_v: float,
        n_pts: int,
        snaps: list[float],
        priority_snaps: list[float],
        min_gap_floor: float = 0.08,
        pml_cells: int = 8,
    ) -> list[float]:
        # Always preserve critical priority planes (e.g. z=0 ground, z=sub_h trace, port bounds)
        # while enforcing CFL-safe spacing on background & auxiliary lines, then explicitly append
        # `pml_cells` uniform buffer cells strictly OUTSIDE [lo_v, hi_v] so PML_8 NEVER overlaps
        # ports, ground planes, or cavity resonators!
        min_gap = max(min_gap_floor, (hi_v - lo_v) / 220.0)
        prio_sorted = sorted({round(v, 5) for v in priority_snaps})
        kept: list[float] = []
        for v in prio_sorted:
            if not kept or (v - kept[-1]) >= 0.04:
                kept.append(v)
        base = [lo_v + (hi_v - lo_v) * i / max(1, n_pts - 1) for i in range(n_pts)]
        candidates = sorted({round(v, 5) for v in (base + snaps)})
        for v in candidates:
            if all(abs(v - k) >= min_gap for k in kept):
                kept.append(v)
        kept.sort()
        if pml_cells > 0 and len(kept) >= 2:
            nom_step = max(min_gap, (hi_v - lo_v) / max(1, n_pts - 1))
            step_lo = max(min_gap, min(nom_step, kept[1] - kept[0] if (kept[1] - kept[0]) > 1e-4 else nom_step))
            step_hi = max(min_gap, min(nom_step, kept[-1] - kept[-2] if (kept[-1] - kept[-2]) > 1e-4 else nom_step))
            pad_lo = [round(kept[0] - step_lo * k, 5) for k in range(pml_cells, 0, -1)]
            pad_hi = [round(kept[-1] + step_hi * k, 5) for k in range(1, pml_cells + 1)]
            kept = pad_lo + kept + pad_hi
        return kept

    z_gap_floor = max(0.05, min(0.08, 0.35 * sub_h)) if is_planar else 0.08
    if rect_te10:
        # PEC transverse boundaries lie one grid cell behind the aperture walls.
        # Keep resolvable iris edges, merging near-coincident tips symmetrically.
        y_planes = list(priority_snap_y)
        y_step = min(max_step, wg_a_mm / 28)
        y_edges = {corner[1] for box in metal_geometry["boxes"] for corner in box}
        y_mid = (min(y_planes) + max(y_planes)) / 2
        for edge in sorted(y_edges, key=lambda v: (abs(v - y_mid), v)):
            if min(y_planes) < edge < max(y_planes) and min(abs(edge - v) for v in y_planes) >= 0.5 * y_step:
                y_planes.append(edge)
        py_y_lines = _waveguide_grid(y_planes, y_step, padding=1)
        py_z_lines = _waveguide_grid(priority_snap_z, min(max_step, wg_b_mm / 10), padding=1)
    else:
        py_x_lines = _merge_grid_lines_list(gx0, gx1, nx_g, snap_x, priority_snap_x)
        py_y_lines = _merge_grid_lines_list(gy0, gy1, ny_g, snap_y, priority_snap_y)
        py_z_lines = _merge_grid_lines_list(gz0, gz1, nz_g, snap_z, priority_snap_z, min_gap_floor=z_gap_floor)
    pml_x0, pml_x1 = py_x_lines[0], py_x_lines[-1]
    pml_y0, pml_y1 = py_y_lines[0], py_y_lines[-1]
    pml_z0, pml_z1 = py_z_lines[0], py_z_lines[-1]

    # Extend rectangular waveguide outer metal sleeve walls straight into the outer PML_8 boundary
    # so TE10 ports never suffer open-air gap scattering between the flange face and PML!
    # Skip rectangular box sleeves for circular waveguide, and clamp shared-face folded waveguide
    # inner walls to the septum midplane so adjacent ports never short-circuit each other.
    wg_pml_ext_boxes: list[tuple[list[float], list[float]]] = []
    if is_waveguide and safe_kind != "waveguide_circular":
        for p_wg in all_openems_ports:
            pc_w = p_wg["center"]
            w_ap_w = float(p_wg["width_mm"])
            h_ap_w = float(p_wg["height_mm"])
            sgn_w = float(p_wg["sign"])
            wt_ext = max(1.0, min(2.5, 0.15 * min(w_ap_w, h_ap_w)))
            x_e0, x_e1 = (pml_x0, float(pc_w[0])) if sgn_w < 0 else (float(pc_w[0]), pml_x1)
            if x_e1 - x_e0 <= 1e-4:
                continue
            yi0, yi1 = p_wg["p_min"][1], p_wg["p_max"][1]
            zi0, zi1 = p_wg["p_min"][2], p_wg["p_max"][2]
            # Detect adjacent same-face waveguide port (e.g. u_folded) and clamp inner wall at midplane
            yo0_lim = pml_y0
            yo1_lim = pml_y1
            for other_p in all_openems_ports:
                if other_p["index"] == p_wg["index"]:
                    continue
                if float(other_p["sign"]) == sgn_w and abs(float(other_p["center"][0]) - float(pc_w[0])) < 1.0:
                    y_mid = 0.5 * (float(pc_w[1]) + float(other_p["center"][1]))
                    if float(other_p["center"][1]) < float(pc_w[1]):
                        yo0_lim = max(yo0_lim, y_mid)
                    else:
                        yo1_lim = min(yo1_lim, y_mid)
            yo0 = round(max(yo0_lim, yi0 - wt_ext), 4)
            yo1 = round(min(yo1_lim, yi1 + wt_ext), 4)
            zo0 = round(max(pml_z0, zi0 - wt_ext), 4)
            zo1 = round(min(pml_z1, zi1 + wt_ext), 4)
            wg_pml_ext_boxes.extend(
                [
                    ([x_e0, yo0, zo0], [x_e1, yo1, zi0]),
                    ([x_e0, yo0, zi1], [x_e1, yo1, zo1]),
                    ([x_e0, yo0, zi0], [x_e1, yi0, zi1]),
                    ([x_e0, yi1, zi0], [x_e1, yo1, zi1]),
                ]
            )

    def _geometry_py(prop: str, geometry: dict[str, Any], priority: int) -> list[str]:
        code = [
            f"    {prop}.AddBox({list(lo)}, {list(hi)}, priority={priority})"
            for lo, hi in geometry["boxes"]
        ]
        for filename in geometry["stl_files"]:
            code.append(f"    {prop}.AddPolyhedronReader({filename!r}, priority={priority}).ReadFile()")
        return code

    geometry_code = []
    if metal_geometry["boxes"] or metal_geometry["stl_files"]:
        geometry_code.append('    metal_prop = CSX.AddMetal("FilterMetal")')
        geometry_code.extend(_geometry_py("metal_prop", metal_geometry, 100))
    for dg in diel_list:
        geometry_code.append(
            f'    diel_prop = CSX.AddMaterial("Diel_{dg["key"]}", epsilon={dg["er"]}, '
            f'kappa=2.0 * math.pi * f0 * EPS0 * {dg["er"]} * {dg["tan_d"]})'
        )
        geometry_code.extend(_geometry_py("diel_prop", dg["geometry"], dg["priority"]))
    geometry_py = "\n".join(geometry_code)

    if is_waveguide:
        port_defs_py = ",\n    ".join(
            f"({p['index']}, {p['p_lo']}, {p['p_hi']}, {p['prop_dir']!r}, {p['a_m']}, {p['b_m']})"
            for p in all_openems_ports
        )
        wg_ext_py_block = ""
        if wg_pml_ext_boxes:
            ext_items = ",\n        ".join(f"({b1}, {b2})" for b1, b2 in wg_pml_ext_boxes)
            wg_ext_py_block = (
                "    # Extend waveguide metal outer walls seamlessly into PML_8 to prevent open-air gap scattering\n"
                "    wg_pml_metal = CSX.AddMetal(\"WaveguidePMLExtension\")\n"
                "    for ext_b1, ext_b2 in [\n"
                f"        {ext_items}\n"
                "    ]:\n"
                "        wg_pml_metal.AddBox(ext_b1, ext_b2, priority=100)\n\n"
            )
        wg_circ_warn_py = (
            "    print('[openEMS][WARN] Circular waveguide uses rectangular TE10 aperture approximation in Cartesian FDTD; use AWS Palace FEM (filter_mesh.msh + palace_config.json) for exact cylindrical TE11/dual-mode extraction.')\n"
            if safe_kind == "waveguide_circular"
            else ""
        )
        openems_add_ports_code = (
            wg_circ_warn_py
            + wg_ext_py_block
            + "    ports = {}\n"
            "    for p_idx, p_lo, p_hi, prop_dir, wg_a_m, wg_b_m in PORT_DEFS:\n"
            "        ports[p_idx] = FDTD.AddRectWaveGuidePort(\n"
            "            p_idx,\n"
            "            p_lo,\n"
            "            p_hi,\n"
            "            prop_dir,\n"
            "            wg_a_m,\n"
            "            wg_b_m,\n"
            "            \"TE10\",\n"
            "            excite=(1.0 if p_idx == exc_port_idx else 0.0),\n"
            f"            priority={port_priority},\n"
            "        )"
        )
    else:
        port_defs_py = ",\n    ".join(
            f"({p['index']}, {p['p_lo']}, {p['p_hi']}, {p['exc_dir']!r})"
            for p in all_openems_ports
        )
        openems_add_ports_code = (
            "    ports = {}\n"
            "    for p_idx, p_lo, p_hi, exc_dir in PORT_DEFS:\n"
            "        ports[p_idx] = FDTD.AddLumpedPort(\n"
            "            p_idx,\n"
            "            Z0_OHM,\n"
            "            p_lo,\n"
            "            p_hi,\n"
            "            exc_dir,\n"
            "            excite=(1.0 if p_idx == exc_port_idx else 0.0),\n"
            f"            priority={port_priority},\n"
            "        )"
        )

    if num_ports >= 3:
        openems_export_block = (
            "lines = [\n"
            "    \"! openEMS full multi-port 3-port FDTD output (multi-material CAD geometry imported)\",\n"
            "    f\"# MHz S RI R {Z0_OHM:g}\",\n"
            "]\n"
            "for k_f, f_hz in enumerate(f_sweep):\n"
            "    s11, s12, s13 = s_mat[k_f, 0, 0], s_mat[k_f, 0, 1], s_mat[k_f, 0, 2]\n"
            "    s21, s22, s23 = s_mat[k_f, 1, 0], s_mat[k_f, 1, 1], s_mat[k_f, 1, 2]\n"
            "    s31, s32, s33 = s_mat[k_f, 2, 0], s_mat[k_f, 2, 1], s_mat[k_f, 2, 2]\n"
            "    lines.append(\n"
            "        f\"{f_hz / 1e6:.6f} {s11.real:.6e} {s11.imag:.6e} \"\n"
            "        f\"{s12.real:.6e} {s12.imag:.6e} {s13.real:.6e} {s13.imag:.6e}\"\n"
            "    )\n"
            "    lines.append(\n"
            "        f\"           {s21.real:.6e} {s21.imag:.6e} \"\n"
            "        f\"{s22.real:.6e} {s22.imag:.6e} {s23.real:.6e} {s23.imag:.6e}\"\n"
            "    )\n"
            "    lines.append(\n"
            "        f\"           {s31.real:.6e} {s31.imag:.6e} \"\n"
            "        f\"{s32.real:.6e} {s32.imag:.6e} {s33.real:.6e} {s33.imag:.6e}\"\n"
            "    )\n"
            "Path(\"result.s3p\").write_text(\"\\n\".join(lines) + \"\\n\", encoding=\"utf-8\")\n"
        )
    else:
        openems_export_block = (
            "lines = [\n"
            "    \"! openEMS full 2-port FDTD output (multi-material CAD geometry imported)\",\n"
            "    f\"# MHz S RI R {Z0_OHM:g}\",\n"
            "]\n"
            "for k_f, f_hz in enumerate(f_sweep):\n"
            "    s11 = s_mat[k_f, 0, 0]\n"
            "    s21 = s_mat[k_f, 1, 0]\n"
            "    s12 = s_mat[k_f, 0, 1]\n"
            "    s22 = s_mat[k_f, 1, 1]\n"
            "    lines.append(\n"
            "        f\"{f_hz / 1e6:.6f} {s11.real:.6e} {s11.imag:.6e} {s21.real:.6e} {s21.imag:.6e} \"\n"
            "        f\"{s12.real:.6e} {s12.imag:.6e} {s22.real:.6e} {s22.imag:.6e}\"\n"
            "    )\n"
            "Path(\"result.s2p\").write_text(\"\\n\".join(lines) + \"\\n\", encoding=\"utf-8\")\n"
        )

    boundaries = ["PML_8"] * 2 + (["PEC"] * 4 if rect_te10 else ["PML_8"] * 4)
    boundary_xml = " ".join(
        f'{side}="{bc}"'
        for side, bc in zip(("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"), boundaries, strict=True)
    )
    eff_meta_z0 = float(all_openems_ports[0]["z0_ohm"]) if all_openems_ports else z0_val
    openems_py = f'''"""Auto-generated Multi-Material CAD-backed runnable openEMS FDTD driver for {safe_kind}."""
from pathlib import Path
import math
import numpy as np
import CSXCAD
from openEMS import openEMS

FILTER_KIND = {safe_kind!r}
STEP_FILE = {safe_step!r}
SIM_DIR = Path("sim_openems")
SIM_DIR.mkdir(parents=True, exist_ok=True)
Z0_OHM = {eff_meta_z0:g}
PORT_DEFS = [
    {port_defs_py}
]

f0 = {center_freq_mhz * 1e6:.3e}
fc = {max(bandwidth_mhz * 2.5e6, 50e6):.3e}
f_sweep = np.linspace({f_start_ghz * 1e9:.3e}, {f_stop_ghz * 1e9:.3e}, 201)
x_lines = np.array({py_x_lines}, dtype=np.float64)
y_lines = np.array({py_y_lines}, dtype=np.float64)
z_lines = np.array({py_z_lines}, dtype=np.float64)
EPS0 = 8.854187817e-12


def _run_port_excitation(exc_port_idx: int) -> dict[int, np.ndarray]:
    FDTD = openEMS(NrTS=250000, EndCriteria=1e-5)
    FDTD.SetGaussExcite(f0, fc)
    FDTD.SetBoundaryCond({boundaries!r})

    CSX = CSXCAD.ContinuousStructure()
    FDTD.SetCSX(CSX)

    # Use native boxes and one closed mesh per remaining CAD solid.
{geometry_py}

    # CFL-safe adaptive Yee grid preserving exact ground, substrate & port snap planes
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(1e-3)
    mesh.AddLine("x", x_lines)
    mesh.AddLine("y", y_lines)
    mesh.AddLine("z", z_lines)

    # Ports aligned per-port to real CAD feed traces / coax radial gaps / waveguide TE10 apertures
{openems_add_ports_code}

    p_dir = SIM_DIR / f"port_{{exc_port_idx}}"
    p_dir.mkdir(parents=True, exist_ok=True)
    FDTD.Run(str(p_dir), cleanup=True)
    for p_idx in ports:
        ports[p_idx].CalcPort(str(p_dir), f_sweep)
    inc = ports[exc_port_idx].uf_inc
    denom = np.where(np.abs(inc) > 1e-18, inc, 1e-18)
    return {{r_idx: ports[r_idx].uf_ref / denom for r_idx in ports}}


# Excite every port sequentially to assemble the true full N x N S-parameter matrix
num_ports = len(PORT_DEFS)
s_mat = np.zeros((len(f_sweep), num_ports, num_ports), dtype=np.complex128)
for exc_port in range(1, num_ports + 1):
    col = _run_port_excitation(exc_port)
    for r_idx, s_vec in col.items():
        s_mat[:, r_idx - 1, exc_port - 1] = s_vec

{openems_export_block}'''
    # Build standalone native openEMS XML (per-port independent excitation axes & probe orientations!)
    dir_map = {"x": 0, "y": 1, "z": 2}
    f0_hz = float(center_freq_mhz) * 1e6
    fc_hz = max(float(bandwidth_mhz) * 2.5e6, 50e6)
    f_max_hz = max(f_stop_ghz * 1e9 * 1.15, f0_hz + fc_hz)
    eps0 = 8.854187817e-12

    def _port_probe_boxes(
        p_lo: list[float],
        p_hi: list[float],
        exc_ax_i: int,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        mid = [round(0.5 * (p_lo[k] + p_hi[k]), 5) for k in range(3)]
        # Voltage probe: 1D segment along this port's excitation axis through port center
        u1 = list(mid)
        u2 = list(mid)
        u1[exc_ax_i] = round(p_lo[exc_ax_i], 5)
        u2[exc_ax_i] = round(p_hi[exc_ax_i], 5)
        # Current probe: 2D rectangular surface perpendicular to this port's excitation axis
        i1 = [round(p_lo[k], 5) for k in range(3)]
        i2 = [round(p_hi[k], 5) for k in range(3)]
        i1[exc_ax_i] = mid[exc_ax_i]
        i2[exc_ax_i] = mid[exc_ax_i]
        for k in range(3):
            if k != exc_ax_i:
                span_k = abs(i2[k] - i1[k])
                pad_k = max(0.25, 0.25 * span_k)
                i1[k] = round(min(i1[k], i2[k]) - pad_k, 5)
                i2[k] = round(max(i1[k], i2[k]) + pad_k, 5)
        return u1, u2, i1, i2

    if rect_te10:
        port_probe_tuples = []
        for port in all_openems_ports:
            # ProcessModeMatch drops the final row on the dual grid. TE10 is
            # constant along z and normalized by sqrt(area), hence sqrt(N/(N-1)).
            x = port["p_hi"][0]
            inner_y = [y for y in py_y_lines if port["p_min"][1] < y < port["p_max"][1]]
            inner_z = [z for z in py_z_lines if port["p_min"][2] < z < port["p_max"][2]]
            port["current_weight"] = -port["sign"] * math.sqrt(len(inner_z) / (len(inner_z) - 1))
            lo, hi = [x, inner_y[0], inner_z[0]], [x, inner_y[-1], inner_z[-1]]
            port_probe_tuples.append((lo, hi, lo, hi))
        xml_lines = (py_x_lines, py_y_lines, py_z_lines)
    else:
        port_probe_tuples = [
            _port_probe_boxes(
                p.get("p_min", p["p_lo"]),
                p.get("p_max", p["p_hi"]),
                dir_map.get(str(p["exc_dir"]), 2),
            )
            for p in all_openems_ports
        ]
        xml_snap_x = list(snap_x)
        xml_snap_y = list(snap_y)
        xml_snap_z = list(snap_z)
        for u1, _u2, i1, i2 in port_probe_tuples:
            xml_snap_x.extend([u1[0], i1[0], i2[0]])
            xml_snap_y.extend([u1[1], i1[1], i2[1]])
            xml_snap_z.extend([u1[2], i1[2], i2[2]])

        xml_lines = (
            _merge_grid_lines_list(gx0, gx1, nx_g, xml_snap_x, priority_snap_x),
            _merge_grid_lines_list(gy0, gy1, ny_g, xml_snap_y, priority_snap_y),
            _merge_grid_lines_list(gz0, gz1, nz_g, xml_snap_z, priority_snap_z, min_gap_floor=z_gap_floor),
        )
    x_lines_xml, y_lines_xml, z_lines_xml = (",".join(f"{v:.12g}" for v in axis) for axis in xml_lines)

    def _box_xml(prio: int, b1: list[float], b2: list[float]) -> str:
        return (
            f'<Box Priority="{prio}">'
            f'<P1 X="{b1[0]:.12g}" Y="{b1[1]:.12g}" Z="{b1[2]:.12g}"/>'
            f'<P2 X="{b2[0]:.12g}" Y="{b2[1]:.12g}" Z="{b2[2]:.12g}"/>'
            f"</Box>"
        )

    def _geometry_xml(geometry: dict[str, Any], priority: int) -> str:
        boxes = "".join(_box_xml(priority, lo, hi) for lo, hi in geometry["boxes"])
        readers = "".join(
            f'<PolyhedronReader Priority="{priority}" FileName="{filename}" FileType="STL"/>'
            for filename in geometry["stl_files"]
        )
        return boxes + readers

    xml_base_props: list[str] = []
    if metal_geometry["boxes"] or metal_geometry["stl_files"]:
        xml_base_props.append(
            '      <Metal Name="FilterMetal">\n'
            f'        <Primitives>{_geometry_xml(metal_geometry, 100)}</Primitives>\n'
            "      </Metal>"
        )
    if wg_pml_ext_boxes:
        ext_boxes_xml = "".join(_box_xml(100, b1, b2) for b1, b2 in wg_pml_ext_boxes)
        xml_base_props.append(
            '      <Metal Name="WaveguidePMLExtension">\n'
            f"        <Primitives>{ext_boxes_xml}</Primitives>\n"
            "      </Metal>"
        )
    for dg in diel_list:
        er_v = float(dg["er"])
        td_v = float(dg["tan_d"])
        kappa_v = 2.0 * math.pi * f0_hz * eps0 * er_v * td_v if td_v > 0.0 else 0.0
        xml_base_props.append(
            f'      <Material Name="Diel_{dg["key"]}">\n'
            f'        <Property Epsilon="{er_v:.5g}" Kappa="{kappa_v:.6e}"/>\n'
            f'        <Primitives>{_geometry_xml(dg["geometry"], dg["priority"])}</Primitives>\n'
            f"      </Material>"
        )

    # Allow high-Q ring-down, terminating on energy decay as in the Python driver.
    max_timesteps, end_criteria = (250000, "1e-5") if rect_te10 else (200000, "1e-4")

    def _build_openems_xml(exc_port_idx: int, probe_prefix: str) -> str:
        xml_props = list(xml_base_props)
        for p_spec, (u1, u2, i1, i2) in zip(all_openems_ports, port_probe_tuples, strict=True):
            p_idx = int(p_spec["index"])
            p_lo = p_spec.get("p_min", p_spec["p_lo"])
            p_hi = p_spec.get("p_max", p_spec["p_hi"])
            exc_ax_k = dir_map.get(str(p_spec["exc_dir"]), 2)
            exc_vec_k = ",".join("1" if k == exc_ax_k else "0" for k in range(3))
            if rect_te10:
                # The soft source launches into the guide and the opposite PML.
                # H_y = -E_z/Z for +X propagation. Orient both currents inward.
                source_lo = p_spec["p_lo"]
                source_hi = [source_lo[0], p_hi[1], p_hi[2]]
                profile = f'sin(pi*(y-({p_lo[1]:.12g}))/{p_spec["width_mm"]:.12g})'
                if p_idx == exc_port_idx:
                    xml_props.append(
                        f'      <Excitation Name="port_excite_{p_idx}" Type="0" Excite="0,0,1">\n'
                        f'        <Weight X="0" Y="0" Z="{profile}"/>\n'
                        f'        <Primitives>{_box_xml(port_priority, source_lo, source_hi)}</Primitives>\n'
                        f'      </Excitation>'
                    )
                xml_props.append(
                    f'      <ProbeBox Name="{probe_prefix}ut{p_idx}" Type="10" Weight="1" NormDir="0">\n'
                    f'        <ModeFunction X="0" Y="0" Z="{profile}"/>\n'
                    f'        <Primitives>{_box_xml(0, u1, u2)}</Primitives>\n'
                    f'      </ProbeBox>'
                )
                xml_props.append(
                    f'      <ProbeBox Name="{probe_prefix}it{p_idx}" Type="11" Weight="{p_spec["current_weight"]:.12g}" NormDir="0">\n'
                    f'        <ModeFunction X="0" Y="-{profile}" Z="0"/>\n'
                    f'        <Primitives>{_box_xml(0, i1, i2)}</Primitives>\n'
                    f'      </ProbeBox>'
                )
                continue
            r_port_k = float(p_spec["z0_ohm"])
            xml_props.append(
                f'      <LumpedElement Name="port_resist_{p_idx}" R="{r_port_k:g}" Direction="{exc_ax_k}" Caps="1">\n'
                f'        <Primitives>{_box_xml(port_priority, p_lo, p_hi)}</Primitives>\n'
                f"      </LumpedElement>"
            )
            if p_idx == exc_port_idx:
                if p_spec.get("mode") == "waveguide_rect":
                    a_mm_p = float(p_spec.get("width_mm", wg_a_mm))
                    yc_p = float((p_spec.get("center") or [0.0, 0.0, 0.0])[1])
                    y_shift = 0.5 * a_mm_p - yc_p
                    y_expr = f"y + {y_shift:.5g}" if y_shift >= 0.0 else f"y - {abs(y_shift):.5g}"
                    te10_weight = f"sin(pi*({y_expr})/{a_mm_p:.5g})"
                    w_attrs = " ".join(
                        f'{axis_u}="{te10_weight if k == exc_ax_k else "1"}"'
                        for k, axis_u in enumerate(("X", "Y", "Z"))
                    )
                    xml_props.append(
                        f'      <Excitation Name="port_excite_{p_idx}" Type="0" Excite="{exc_vec_k}">\n'
                        f"        <Weight {w_attrs}/>\n"
                        f'        <Primitives>{_box_xml(port_priority, p_lo, p_hi)}</Primitives>\n'
                        f"      </Excitation>"
                    )
                else:
                    xml_props.append(
                        f'      <Excitation Name="port_excite_{p_idx}" Type="0" Excite="{exc_vec_k}">\n'
                        f'        <Primitives>{_box_xml(port_priority, p_lo, p_hi)}</Primitives>\n'
                        f"      </Excitation>"
                    )
            xml_props.append(
                f'      <ProbeBox Name="{probe_prefix}ut{p_idx}" Type="0" Weight="-1">\n'
                f'        <Primitives>{_box_xml(0, u1, u2)}</Primitives>\n'
                f"      </ProbeBox>"
            )
            xml_props.append(
                f'      <ProbeBox Name="{probe_prefix}it{p_idx}" Type="1" Weight="1" NormalDir="{exc_ax_k}">\n'
                f'        <Primitives>{_box_xml(0, i1, i2)}</Primitives>\n'
                f"      </ProbeBox>"
            )
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n'
            "<openEMS>\n"
            f'  <FDTD NumberOfTimesteps="{max_timesteps}" OverSampling="0" endCriteria="{end_criteria}" f_max="{f_max_hz:.6e}">\n'
            f'    <Excitation Type="0" f0="{f0_hz:.6e}" fc="{fc_hz:.6e}"/>\n'
            f'    <BoundaryCond {boundary_xml}/>\n'
            "  </FDTD>\n"
            '  <ContinuousStructure CoordSystem="0">\n'
            "    <Properties>\n"
            + "\n".join(xml_props)
            + "\n    </Properties>\n"
            '    <RectilinearGrid DeltaUnit="0.001" CoordSystem="0">\n'
            f"      <XLines>{x_lines_xml}</XLines>\n"
            f"      <YLines>{y_lines_xml}</YLines>\n"
            f"      <ZLines>{z_lines_xml}</ZLines>\n"
            "    </RectilinearGrid>\n"
            "  </ContinuousStructure>\n"
            "</openEMS>\n"
        )

    openems_xml = _build_openems_xml(1, "port_")
    openems_xml_ports = {
        f"openems_sim_p{k}.xml": _build_openems_xml(k, f"port_p{k}_")
        for k in range(1, num_ports + 1)
    }

    palace_num_ports = 4 if palace_port_mode_map is not None else num_ports
    return {
        "gmsh_geo": gmsh_geo,
        "palace_json": palace_cfg,
        "openems_py": openems_py,
        "openems_xml": openems_xml,
        "openems_xml_ports": openems_xml_ports,
        "palace_meta": {
            "num_ports": palace_num_ports,
            "touchstone_ext": f".s{palace_num_ports}p",
            "dual_mode": bool(dual_mode and safe_kind == "waveguide_circular"),
            "port_mode_map": palace_port_mode_map,
        },
        "openems_meta": {
            "circular_wg_caveat": (
                "Cartesian openEMS approximates circular TE11 via rectangular aperture; AWS Palace FEM is recommended for exact circular/dual-mode waveguides."
                if safe_kind == "waveguide_circular"
                else None
            ),
            "dual_mode": bool(dual_mode),
            "palace_port_mode_map": palace_port_mode_map,
            "te10_cutoff_hz": fc10_hz if rect_te10 else None,
            "f_start_hz": f_start_ghz * 1e9,
            "f_stop_hz": f_stop_ghz * 1e9,
            "num_points": 201,
            "z0_ohm": round(eff_meta_z0, 4),
            "num_ports": num_ports,
        },
    }
