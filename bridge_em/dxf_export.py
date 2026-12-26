"""Standalone AutoCAD DXF (AC1009 / R12 Metric Millimetres) GB/T Machining Drawing Exporter.

Generates production-ready 2D CNC / Wire-EDM machining drawings following Chinese National
Standards (GB/T 14691 长仿宋字体, GB/T 4458.1 第一角画法, GB/T 4458.4 尺寸注法,
GB/T 4458.6 剖视图, GB/T 4459.1 螺纹画法):

  * Legacy single Top View (``three_view=False``) at exact 1:1 world XY coordinates.
  * Full GB/T Machining Drawing (``three_view=True``, default):
      1. Main machining area (LEFT) — **machined metal parts & holes ONLY** (zero purchased
         screws, hex locknuts, PTFE insulators/bushings, or connector pins):
           - A-A Full Section Front View (XZ) with 45 deg solid-metal hatching (skipping all
             threaded & port bores), R1..RN resonator tags, and full GB/T linear dimensions
           - B-B Section Left View (YZ, GB/T First-Angle projection: +Y rear on left, -Y front
             on right) with opposing 45/135 deg hatching distinguishing body vs split cover plate
           - Split Horizontal Section Views for interdigital filters (C-C bottom upright posts
             & bottom threaded holes; D-D top inverted posts & top threaded holes) so upper and
             lower resonators never mash together; single clean Top View (XY) for non-interdigital
           - Ruled Resonator & Hole Coordinate Table (``谐振杆及孔位加工坐标明细表``) explicitly
             specifying per-resonator height L_i (±0.01 mm), coordinates, mounting face, head/bore
             spec, opposing thread hole, and pitch/end clearance
           - Chinese GB/T Technical Requirements block (``技术要求``)
      2. Optional Assembly Reference panel (RIGHT, dedicated ``ASSEMBLY_REF`` layer including
         its frame) — preserves the assembled XZ + YZ schematic with tuning screws, hex locknuts,
         and feedthrough insulators/pins for quick assembly cross-check (toggle layer off for shop).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from bridge_em.dxf_canvas import (  # noqa: F401
    _DXF_LAYERS,
    _GB_BIG_FONT,
    _GB_PRIMARY_FONT,
    _GB_TEXT_STYLE,
    _GB_WIDTH_FACTOR,
    _display_char_units,
    _dxf_pair,
    _DxfCanvas,
    decode_dxf_gb_text,
    encode_dxf_gb_text,
    serialize_r12_dxf,
)
from bridge_em.gerber_export import is_planar_pcb_model
from bridge_em.geometry_3d import (
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    OrientedPrismPrimitive3D,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    RevolvedProfilePrimitive3D,
    SolidPrimitive3D,
    _ensure_ccw_polygon_2d,
)

_NON_METAL_MATERIALS = frozenset(
    {"ptfe", "teflon", "ceramic", "alumina", "glass", "air", "vacuum", "top_load_ceramic"}
)

_NON_COAX_3D_CAVITY_KINDS = frozenset(
    {
        "waveguide_iris",
        "waveguide_circular",
        "dielectric_resonator",
        "diplexer_manifold",
        "bandstop_notch",
    }
)

_NON_COAX_COAXIAL_PORT_KINDS = frozenset(
    {
        "dielectric_resonator",
        "diplexer_manifold",
        "bandstop_notch",
    }
)


def _is_external_hex_locknut_prim(part: PartMesh3D, prim: SolidPrimitive3D) -> bool:
    """Return True for external 6-sided hex locknut polygons on purchased tuning/coupling screws."""
    if not isinstance(prim, PolygonPrismPrimitive3D) or len(prim.points_xy) != 6:
        return False
    return part.category == "tuning_screw" or str(getattr(prim, "dxf_layer", "")) in (
        "TUNING_SCREWS",
        "RESONATORS",
    )


def _is_planar_or_siw_filter(model: Filter3DModel) -> bool:
    """Return True if ``model`` is a planar microstrip, SIW, or microstrip-stub bandstop PCB filter."""
    return is_planar_pcb_model(model)


def _yz_x(x_left_mid: float, y_world: float) -> float:
    """GB/T 4458.1 First-Angle Left View horizontal coordinate (+Y rear on left, -Y front on right)."""
    return x_left_mid - y_world


def _is_purchased_nonmetal_part(part: PartMesh3D) -> bool:
    """Return True for purchased non-metal parts (PTFE bushings/insulators, ceramic rings, probes) excluded from machining."""
    if str(part.material).lower() in _NON_METAL_MATERIALS:
        return True
    pid_l = part.id.lower()
    return any(tok in pid_l for tok in ("cross_bushing", "cross_probe", "ptfe", "insulator", "top_load_ceramic_"))


def _subtract_intervals(
    lo: float,
    hi: float,
    holes: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract 1D hole spans from [lo, hi] so section hatching skips threaded/port bores."""
    segs = [(lo, hi)]
    for h0, h1 in holes:
        ha, hb = (h0, h1) if h0 <= h1 else (h1, h0)
        next_segs: list[tuple[float, float]] = []
        for s0, s1 in segs:
            if hb <= s0 + 1e-6 or ha >= s1 - 1e-6:
                next_segs.append((s0, s1))
            else:
                if ha > s0 + 1e-5:
                    next_segs.append((s0, ha))
                if hb < s1 - 1e-5:
                    next_segs.append((hb, s1))
        segs = next_segs
    return segs


def _resolve_split_plane(model: Filter3DModel) -> tuple[str, str]:
    """Resolve fabrication split plane & cover side: ('ZX', '-y'|'+y') vs ('XY', '+z')."""
    meta = model.metadata
    dfm_sum = meta.get("dfm_summary")
    if isinstance(dfm_sum, dict) and dfm_sum.get("split_plane") in ("ZX", "XY"):
        sp = str(dfm_sum["split_plane"])
        side = str(
            dfm_sum.get("split_side")
            or ("+z" if sp == "XY" else ("+y" if meta.get("port_face") == "side_wall" else "-y"))
        )
        return sp, side
    if str(meta.get("layout", "")) in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet"):
        return "XY", "+z"
    if str(meta.get("cross_coupling_style", "")) == "interdigital_inline":
        return "ZX", ("+y" if meta.get("port_face") == "side_wall" else "-y")
    return "XY", "+z"


def _resolve_machined_housing_box(
    model: Filter3DModel,
) -> tuple[tuple[float, float, float], tuple[float, float, float], dict[str, float]]:
    """Compute exact machined-metal housing outer bounds (excluding purchased screws/connectors)."""
    bmin, bmax = model.bounding_box_mm
    meta = model.metadata
    if model.filter_kind != "coaxial_cavity":
        return bmin, bmax, {}

    cav_h = float(meta.get("cavity_height_mm", bmax[2] - bmin[2]))
    wall_t = float(meta.get("wall_thickness_mm", 2.0))
    wmap = meta.get("wall_thicknesses_mm") if isinstance(meta.get("wall_thicknesses_mm"), dict) else {}
    t_x_in = float(wmap.get("t_x_in", wall_t))
    t_x_out = float(wmap.get("t_x_out", wall_t))
    t_y_neg = float(wmap.get("t_y_neg", wall_t))
    t_y_pos = float(wmap.get("t_y_pos", wall_t))
    t_z_bot = float(wmap.get("t_z_bot", wall_t))
    t_z_top = float(wmap.get("t_z_top", wall_t))
    outer_xy = meta.get("housing_outer_bounds_xy_mm")
    if outer_xy is not None:
        (ox0, oy0), (ox1, oy1) = outer_xy
        ox0_f, oy0_f, ox1_f, oy1_f = float(ox0), float(oy0), float(ox1), float(oy1)
    else:
        ox0_f, oy0_f, ox1_f, oy1_f = float(bmin[0]), float(bmin[1]), float(bmax[0]), float(bmax[1])
    oz0_f = -t_z_bot
    oz1_f = cav_h + t_z_top
    walls = {
        "cav_h": cav_h,
        "cav_w": float(meta.get("cavity_width_mm", (oy1_f - oy0_f) - t_y_neg - t_y_pos)),
        "t_x_in": t_x_in,
        "t_x_out": t_x_out,
        "t_y_neg": t_y_neg,
        "t_y_pos": t_y_pos,
        "t_z_bot": t_z_bot,
        "t_z_top": t_z_top,
        "ix0": ox0_f + t_x_in,
        "ix1": ox1_f - t_x_out,
        "iy0": oy0_f + t_y_neg,
        "iy1": oy1_f - t_y_pos,
    }
    return (ox0_f, oy0_f, oz0_f), (ox1_f, oy1_f, oz1_f), walls


def _collect_inverted_indices(model: Filter3DModel) -> set[int]:
    """Identify 0-based resonator indices mounted inverted from the top ceiling."""
    if model.filter_kind != "coaxial_cavity":
        return set()
    meta = model.metadata
    cav_h = float(meta.get("cavity_height_mm", 0.0))
    inv_meta = meta.get("inverted_posts") if meta.get("inverted_posts") is not None else meta.get("inverted_post_indices")
    if isinstance(inv_meta, (list, tuple, set)):
        return {int(i) for i in inv_meta}
    inv: set[int] = set()
    res_re = re.compile(r"^resonator_(\d+)$")
    for part in model.parts:
        if part.category != "resonator":
            continue
        m = res_re.match(part.id)
        if not m or not part.primitives:
            continue
        idx = int(m.group(1)) - 1
        z_min = min(pr.bounds_mm[0][2] for pr in part.primitives)
        z_max = max(pr.bounds_mm[1][2] for pr in part.primitives)
        if cav_h > 0.0 and z_max >= cav_h - 1e-3 and z_min > 1e-3:
            inv.add(idx)
    return inv


def _collect_threaded_holes(model: Filter3DModel) -> list[dict[str, float | str]]:
    """Extract vertical internal threaded hole specs (x, y, d_nom, z_lo, z_hi, face) from tuning/coupling screws."""
    if _is_planar_or_siw_filter(model):
        return []
    if model.filter_kind != "coaxial_cavity" and model.filter_kind not in _NON_COAX_3D_CAVITY_KINDS:
        return []
    meta = model.metadata
    if model.filter_kind == "waveguide_circular":
        r_in_wg = float(meta.get("radius_mm", 10.0))
        wall_t = float(meta.get("wall_thickness_mm", 2.0))
        cav_h = r_in_wg
        t_z_bot = wall_t
        t_z_top = wall_t
    elif model.filter_kind == "waveguide_iris":
        cav_h = float(meta.get("b_mm", 10.16))
        wall_t = float(meta.get("wall_thickness_mm", 1.6))
        t_z_bot = wall_t
        t_z_top = wall_t
    else:
        cav_h = float(meta.get("cavity_height_mm", model.bounding_box_mm[1][2]))
        wall_t = float(meta.get("wall_thickness_mm", 2.0))
        wmap = meta.get("wall_thicknesses_mm") if isinstance(meta.get("wall_thicknesses_mm"), dict) else {}
        t_z_bot = float(wmap.get("t_z_bot", wall_t))
        t_z_top = float(wmap.get("t_z_top", wall_t))

    holes: list[dict[str, float | str]] = []
    seen_xy_face: set[tuple[float, float, str]] = set()
    v_radius_by_x: dict[float, float] = {}
    for part in model.parts:
        if part.category != "tuning_screw" or part.id.startswith("dr_tuner_disc_"):
            continue
        for prim in part.primitives:
            if isinstance(prim, CylinderPrimitive3D) and prim.axis == "z" and prim.radius > 1e-4:
                sx = float(prim.center_start[0])
                sy = float(prim.center_start[1])
                z0 = float(prim.center_start[2])
                z1 = z0 + float(prim.length)
                if model.filter_kind == "coaxial_cavity" and z0 < 0.0 and z1 <= cav_h - 1e-3:
                    face = "bottom"
                    z_lo, z_hi = -t_z_bot, 0.0
                else:
                    face = "top"
                    z_lo, z_hi = cav_h, cav_h + t_z_top
                key = (round(sx, 4), round(sy, 4), face)
                if key in seen_xy_face:
                    continue
                seen_xy_face.add(key)
                v_radius_by_x[round(sx, 3)] = float(prim.radius)
                holes.append(
                    {
                        "x": sx,
                        "y": sy,
                        "d_nom": round(2.0 * float(prim.radius), 4),
                        "r_major": float(prim.radius),
                        "r_minor": 0.85 * float(prim.radius),
                        "z_lo": z_lo,
                        "z_hi": z_hi,
                        "face": face,
                    }
                )
                break
            if (
                model.filter_kind == "waveguide_circular"
                and isinstance(prim, CylinderPrimitive3D)
                and prim.axis == "y"
                and prim.radius > 1e-4
            ):
                sx = float(prim.center_start[0])
                r_maj = float(prim.radius)
                r_lo = cav_h
                r_hi = cav_h + wall_t
                y_mid = 0.5 * (r_lo + r_hi)
                key = (round(sx, 4), round(y_mid, 4), "radial_y")
                if key in seen_xy_face:
                    continue
                seen_xy_face.add(key)
                holes.append(
                    {
                        "x": sx,
                        "y": y_mid,
                        "d_nom": round(2.0 * r_maj, 4),
                        "r_major": r_maj,
                        "r_minor": 0.85 * r_maj,
                        "z_lo": -r_maj,
                        "z_hi": r_maj,
                        "r_wall_lo": r_lo,
                        "r_wall_hi": r_hi,
                        "face": "radial_y",
                    }
                )
                break
            if (
                model.filter_kind == "waveguide_circular"
                and isinstance(prim, OrientedPrismPrimitive3D)
                and prim.axis == "x"
                and part.id.endswith("_tuner_45")
            ):
                sx = 0.5 * (float(prim.w_min) + float(prim.w_max))
                hw_45 = max(1e-4, 0.5 * (float(prim.w_max) - float(prim.w_min)))
                r_maj = v_radius_by_x.get(round(sx, 3), round(hw_45 / 0.82, 4))
                r_lo = cav_h
                r_hi = cav_h + wall_t
                inv_rt2 = 1.0 / math.sqrt(2.0)
                r_mid = 0.5 * (r_lo + r_hi)
                key = (round(sx, 4), round(r_mid * inv_rt2, 4), "radial_45")
                if key in seen_xy_face:
                    continue
                seen_xy_face.add(key)
                holes.append(
                    {
                        "x": sx,
                        "y": r_mid * inv_rt2,
                        "d_nom": round(2.0 * r_maj, 4),
                        "r_major": r_maj,
                        "r_minor": 0.85 * r_maj,
                        "z_lo": r_lo * inv_rt2,
                        "z_hi": r_hi * inv_rt2,
                        "r_wall_lo": r_lo,
                        "r_wall_hi": r_hi,
                        "face": "radial_45",
                    }
                )
                break

    # Rectangular waveguide broadwall cavity tuning tap positions when model carries cavity centers without screw solids
    if model.filter_kind == "waveguide_iris" and not any(
        not p.id.startswith("wg_cross_cap_probe_") and p.category == "tuning_screw" for p in model.parts
    ):
        a_wg = float(meta.get("a_mm", 22.86))
        r_wg_tuner = round(min(1.5, max(0.25, 0.07 * a_wg)), 4)
        wg_centers_xy = list(meta.get("cavity_centers_xy_mm") or ())
        if not wg_centers_xy:
            wg_centers_xy = [[float(xc), 0.0] for xc in (meta.get("cavity_x_centers_mm") or ())]
        for c_xy in wg_centers_xy:
            sx = float(c_xy[0])
            sy = float(c_xy[1])
            key = (round(sx, 4), round(sy, 4), "top")
            if key in seen_xy_face:
                continue
            seen_xy_face.add(key)
            holes.append(
                {
                    "x": sx,
                    "y": sy,
                    "d_nom": round(2.0 * r_wg_tuner, 4),
                    "r_major": r_wg_tuner,
                    "r_minor": 0.85 * r_wg_tuner,
                    "z_lo": cav_h,
                    "z_hi": cav_h + t_z_top,
                    "face": "top",
                }
            )
    return holes


def _collect_port_bores(
    model: Filter3DModel,
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    walls: dict[str, float],
) -> list[dict[str, float | str]]:
    """Extract machined housing wall mounting bores clipped strictly to the metal wall thickness."""
    if _is_planar_or_siw_filter(model):
        return []
    if model.filter_kind != "coaxial_cavity":
        non_coax_bores: list[dict[str, float | str]] = []
        meta = model.metadata
        if model.filter_kind in _NON_COAX_COAXIAL_PORT_KINDS and meta.get("coax_feedthroughs"):
            for ft in meta.get("coax_feedthroughs") or ():
                if not isinstance(ft, dict):
                    continue
                xw = ft.get("x_wall") or [hbox_min[0], hbox_min[0] + float(meta.get("wall_thickness_mm", 2.0))]
                r_b = float(ft.get("r_ptfe_mm", 1.0))
                p_num = int(ft.get("port", len(non_coax_bores) + 1))
                x0_b, x1_b = float(min(xw)), float(max(xw))
                cy_b = float(ft.get("y_mm", 0.0))
                cz_b = float(ft.get("z_mm", 0.0))
                non_coax_bores.append(
                    {
                        "port": f"port{p_num}",
                        "axis": "x",
                        "wall_side": "-x" if 0.5 * (x0_b + x1_b) <= 0.5 * (hbox_min[0] + hbox_max[0]) else "+x",
                        "cx": 0.5 * (x0_b + x1_b),
                        "cy": cy_b,
                        "cz": cz_b,
                        "r_bore": r_b,
                        "d_bore": round(2.0 * r_b, 4),
                        "x0": x0_b,
                        "x1": x1_b,
                        "y0": cy_b - r_b,
                        "y1": cy_b + r_b,
                        "z0": cz_b - r_b,
                        "z1": cz_b + r_b,
                    }
                )
            if non_coax_bores:
                return non_coax_bores
        for part in model.parts:
            pid_l = part.id.lower()
            if not any(k in pid_l for k in ("ptfe", "insulator")) or "cross" in pid_l:
                continue
            for prim in part.primitives:
                if isinstance(prim, AnnularCylinderPrimitive3D) and prim.r_outer > 1e-4:
                    pmin, pmax = prim.bounds_mm
                    r_b = float(prim.r_outer)
                    non_coax_bores.append(
                        {
                            "port": part.id,
                            "axis": str(prim.axis),
                            "wall_side": "-x" if float(prim.center_start[0]) <= 0.5 * (hbox_min[0] + hbox_max[0]) else "+x",
                            "cx": float(prim.center_start[0]),
                            "cy": float(prim.center_start[1]),
                            "cz": float(prim.center_start[2]),
                            "r_bore": r_b,
                            "d_bore": round(2.0 * r_b, 4),
                            "x0": float(pmin[0]),
                            "x1": float(pmax[0]),
                            "y0": float(pmin[1]),
                            "y1": float(pmax[1]),
                            "z0": float(pmin[2]),
                            "z1": float(pmax[2]),
                        }
                    )
                    break
        if non_coax_bores:
            return non_coax_bores
        for pspec in meta.get("port_specs") or ():
            if not isinstance(pspec, dict):
                continue
            c_mm = pspec.get("center_mm")
            if not isinstance(c_mm, (list, tuple)) or len(c_mm) < 3:
                continue
            r_b = float(pspec.get("diel_radius_mm") or pspec.get("radius_mm") or (0.5 * float(pspec.get("height_mm", 2.0))))
            ax_p = str(pspec.get("axis", "x"))
            sgn_p = float(pspec.get("sign", -1.0))
            non_coax_bores.append(
                {
                    "port": str(pspec.get("name") or f"port{len(non_coax_bores) + 1}").lower(),
                    "axis": ax_p,
                    "wall_side": f"{'-' if sgn_p < 0 else '+'}{ax_p}",
                    "cx": float(c_mm[0]),
                    "cy": float(c_mm[1]),
                    "cz": float(c_mm[2]),
                    "r_bore": r_b,
                    "d_bore": round(2.0 * r_b, 4),
                    "x0": float(c_mm[0]),
                    "x1": float(c_mm[0]),
                    "y0": float(c_mm[1]) - r_b,
                    "y1": float(c_mm[1]) + r_b,
                    "z0": float(c_mm[2]) - r_b,
                    "z1": float(c_mm[2]) + r_b,
                }
            )
        return non_coax_bores
    ox0, oy0, oz0 = hbox_min
    ox1, oy1, oz1 = hbox_max
    ix0, ix1 = walls["ix0"], walls["ix1"]
    iy0, iy1 = walls["iy0"], walls["iy1"]
    cav_h = walls["cav_h"]

    by_port: dict[str, dict[str, dict[str, float | str]]] = {}
    for part in model.parts:
        if part.category != "port":
            continue
        pid = part.id.lower()
        if pid.startswith("port1_"):
            pkey = "port1"
        elif pid.startswith("port2_"):
            pkey = "port2"
        else:
            continue
        kind = "sleeve" if "sleeve" in pid else ("diel" if "diel" in pid else "")
        if not kind:
            continue
        for prim in part.primitives:
            if isinstance(prim, AnnularCylinderPrimitive3D) and prim.r_outer > 1e-4:
                pmin, pmax = prim.bounds_mm
                ax = str(prim.axis)
                r_b = float(prim.r_outer)
                cx_p, cy_p, cz_p = (
                    float(prim.center_start[0]),
                    float(prim.center_start[1]),
                    float(prim.center_start[2]),
                )
            elif isinstance(prim, CylinderPrimitive3D) and prim.radius > 1e-4:
                pmin, pmax = prim.bounds_mm
                ax = str(prim.axis)
                r_b = float(prim.radius)
                cx_p, cy_p, cz_p = (
                    float(prim.center_start[0]),
                    float(prim.center_start[1]),
                    float(prim.center_start[2]),
                )
            else:
                continue

            bx0, by0, bz0 = float(pmin[0]), float(pmin[1]), float(pmin[2])
            bx1, by1, bz1 = float(pmax[0]), float(pmax[1]), float(pmax[2])
            # Clip bore strictly to the machined metal housing wall (never protrude external SMA PTFE barrel!)
            wall_side = ""
            if ax == "x":
                if 0.5 * (bx0 + bx1) < 0.5 * (ox0 + ox1):
                    bx0, bx1 = ox0, ix0
                    wall_side = "-x"
                else:
                    bx0, bx1 = ix1, ox1
                    wall_side = "+x"
            elif ax == "y":
                # Derive bore Y span from actual port*_sleeve / port*_diel primitive bounds clipped to
                # outer housing [oy0, oy1] so deep recessed wing bores (e.g. Cul-de-Sac 22 mm wing) are exact!
                if 0.5 * (by0 + by1) < 0.5 * (oy0 + oy1):
                    wall_side = "-y"
                    y_inner_actual = min(oy1, by1)
                    by0 = oy0
                    by1 = y_inner_actual if y_inner_actual > oy0 + 1e-4 else iy0
                else:
                    wall_side = "+y"
                    y_inner_actual = max(oy0, by0)
                    by0 = y_inner_actual if y_inner_actual < oy1 - 1e-4 else iy1
                    by1 = oy1
            elif ax == "z":
                if 0.5 * (bz0 + bz1) <= 0.5 * cav_h:
                    bz0, bz1 = oz0, 0.0
                    wall_side = "-z"
                else:
                    bz0, bz1 = cav_h, oz1
                    wall_side = "+z"

            by_port.setdefault(pkey, {})[kind] = {
                "port": pkey,
                "axis": ax,
                "wall_side": wall_side,
                "cx": cx_p,
                "cy": cy_p,
                "cz": cz_p,
                "r_bore": r_b,
                "d_bore": round(2.0 * r_b, 4),
                "x0": bx0,
                "x1": bx1,
                "y0": by0,
                "y1": by1,
                "z0": bz0,
                "z1": bz1,
            }
            break

    bores: list[dict[str, float | str]] = []
    for pkey in ("port1", "port2"):
        entry = by_port.get(pkey)
        if not entry:
            continue
        chosen = entry.get("sleeve") or entry.get("diel")
        if chosen is not None:
            bores.append(chosen)
    return bores


def _fmt_metric_thread(d_nom: float) -> str:
    s = f"{d_nom:.2f}".rstrip("0").rstrip(".")
    return f"M{s}"


def _fmt_mm(val: float) -> str:
    return f"{val:.2f}".rstrip("0").rstrip(".") if abs(val - round(val, 2)) < 1e-6 else f"{val:.2f}"


def _format_hole_group_label(holes: Sequence[dict[str, float | str]], face_cn: str) -> str:
    """Format exact threaded-hole summary preserving mixed screw sizes (e.g., '4x M3-6H + 3x M2-6H 贯通(顶壁)')."""
    counts: dict[float, int] = {}
    for h in holes:
        d_k = round(float(h["d_nom"]), 3)
        counts[d_k] = counts.get(d_k, 0) + 1
    parts = [f"{cnt}x {_fmt_metric_thread(d)}-6H" for d, cnt in sorted(counts.items(), key=lambda kv: -kv[0])]
    return f"{' + '.join(parts)} 贯通({face_cn})"


def _emit_gb_threaded_holes_top(
    canvas: _DxfCanvas,
    holes: Sequence[dict[str, float | str]],
    *,
    y_shift: float = 0.0,
    face_filter: str | None = None,
) -> None:
    """Draw GB/T 4459.1 internal threaded holes in end-on (XY) view, optionally filtered by top/bottom face."""
    inv_rt2 = 1.0 / math.sqrt(2.0)
    for h in holes:
        face = str(h["face"])
        if face_filter is not None and face != face_filter:
            continue
        cx = float(h["x"])
        cy = float(h["y"]) + y_shift
        r_maj = float(h["r_major"])
        r_min = float(h["r_minor"])
        if face == "radial_y":
            y0 = float(h.get("r_wall_lo", cy - y_shift - r_maj)) + y_shift
            y1 = float(h.get("r_wall_hi", cy - y_shift + r_maj)) + y_shift
            ext = max(0.25, 0.35 * r_maj)
            canvas.line("TUNING_SCREWS", cx - r_min, y0, cx - r_min, y1)
            canvas.line("TUNING_SCREWS", cx + r_min, y0, cx + r_min, y1)
            canvas.line("TUNING_SCREWS", cx - r_min, y0, cx + r_min, y0)
            canvas.line("TUNING_SCREWS", cx - r_min, y1, cx + r_min, y1)
            canvas.line("THREAD_MINOR", cx - r_maj, y0, cx - r_maj, y1)
            canvas.line("THREAD_MINOR", cx + r_maj, y0, cx + r_maj, y1)
            canvas.line("CENTERLINES", cx, y0 - ext, cx, y1 + ext)
            continue
        if face == "radial_45":
            y0 = float(h.get("r_wall_lo", 0.0)) * inv_rt2 + y_shift
            y1 = float(h.get("r_wall_hi", 0.0)) * inv_rt2 + y_shift
            ext = max(0.20, 0.30 * r_maj)
            canvas.line("TUNING_SCREWS", cx - r_min, y0, cx - r_min, y1)
            canvas.line("TUNING_SCREWS", cx + r_min, y0, cx + r_min, y1)
            canvas.line("THREAD_MINOR", cx - r_maj, y0, cx - r_maj, y1)
            canvas.line("THREAD_MINOR", cx + r_maj, y0, cx + r_maj, y1)
            canvas.line("CENTERLINES", cx, y0 - ext, cx, y1 + ext)
            continue
        minor_layer = "TUNING_SCREWS" if (face_filter is not None or face == "top") else "HIDDEN"
        canvas.circle(minor_layer, cx, cy, r_min)
        canvas.arc("THREAD_MINOR", cx, cy, r_maj, 90.0, 360.0)
        ch = 1.35 * r_maj
        canvas.line("CENTERLINES", cx - ch, cy, cx + ch, cy)
        canvas.line("CENTERLINES", cx, cy - ch, cx, cy + ch)


def _emit_gb_threaded_holes_section(
    canvas: _DxfCanvas,
    holes_aa: Sequence[dict[str, float | str]],
    holes_bb: Sequence[dict[str, float | str]],
    *,
    y_front_base: float,
    x_left_mid: float,
) -> None:
    """Draw GB/T 4459.1 internal threaded holes in Front (A-A) and First-Angle Left (B-B) section views."""
    inv_rt2 = 1.0 / math.sqrt(2.0)
    for h in holes_aa:
        sx = float(h["x"])
        r_maj = float(h["r_major"])
        r_min = float(h["r_minor"])
        face = str(h["face"])
        if face == "radial_y":
            cz_y = y_front_base
            canvas.circle("TUNING_SCREWS", sx, cz_y, r_min)
            canvas.arc("THREAD_MINOR", sx, cz_y, r_maj, 90.0, 360.0)
            ch = 1.35 * r_maj
            canvas.line("CENTERLINES", sx - ch, cz_y, sx + ch, cz_y)
            canvas.line("CENTERLINES", sx, cz_y - ch, sx, cz_y + ch)
            continue
        z0 = y_front_base + float(h["z_lo"])
        z1 = y_front_base + float(h["z_hi"])
        ext = max(0.25, 0.35 * r_maj)

        canvas.line("TUNING_SCREWS", sx - r_min, z0, sx - r_min, z1)
        canvas.line("TUNING_SCREWS", sx + r_min, z0, sx + r_min, z1)
        canvas.line("TUNING_SCREWS", sx - r_min, z0, sx + r_min, z0)
        canvas.line("TUNING_SCREWS", sx - r_min, z1, sx + r_min, z1)
        canvas.line("THREAD_MINOR", sx - r_maj, z0, sx - r_maj, z1)
        canvas.line("THREAD_MINOR", sx + r_maj, z0, sx + r_maj, z1)
        canvas.line("CENTERLINES", sx, z0 - ext, sx, z1 + ext)

    seen_left: set[tuple[float, str, float]] = set()
    for h in holes_bb:
        sy = float(h["y"])
        r_maj = float(h["r_major"])
        r_min = float(h["r_minor"])
        z0 = y_front_base + float(h["z_lo"])
        z1 = y_front_base + float(h["z_hi"])
        face = str(h["face"])
        ext = max(0.25, 0.35 * r_maj)
        lkey = (round(sy, 4), face, round(r_maj, 4))
        if lkey in seen_left:
            continue
        seen_left.add(lkey)
        if face == "radial_y":
            r_lo = float(h.get("r_wall_lo", sy - r_maj))
            r_hi = float(h.get("r_wall_hi", sy + r_maj))
            xa, xb = sorted((_yz_x(x_left_mid, r_lo), _yz_x(x_left_mid, r_hi)))
            cz_y = y_front_base
            canvas.line("TUNING_SCREWS", xa, cz_y - r_min, xb, cz_y - r_min)
            canvas.line("TUNING_SCREWS", xa, cz_y + r_min, xb, cz_y + r_min)
            canvas.line("TUNING_SCREWS", xa, cz_y - r_min, xa, cz_y + r_min)
            canvas.line("TUNING_SCREWS", xb, cz_y - r_min, xb, cz_y + r_min)
            canvas.line("THREAD_MINOR", xa, cz_y - r_maj, xb, cz_y - r_maj)
            canvas.line("THREAD_MINOR", xa, cz_y + r_maj, xb, cz_y + r_maj)
            canvas.line("CENTERLINES", xa - ext, cz_y, xb + ext, cz_y)
            continue
        if face == "radial_45":
            r_lo = float(h.get("r_wall_lo", 0.0))
            r_hi = float(h.get("r_wall_hi", 0.0))
            p0_x = x_left_mid - r_lo * inv_rt2
            p0_y = y_front_base + r_lo * inv_rt2
            p1_x = x_left_mid - r_hi * inv_rt2
            p1_y = y_front_base + r_hi * inv_rt2
            nx, ny = inv_rt2, inv_rt2
            for sgn in (-1.0, 1.0):
                canvas.line(
                    "TUNING_SCREWS",
                    p0_x + sgn * r_min * nx,
                    p0_y + sgn * r_min * ny,
                    p1_x + sgn * r_min * nx,
                    p1_y + sgn * r_min * ny,
                )
                canvas.line(
                    "THREAD_MINOR",
                    p0_x + sgn * r_maj * nx,
                    p0_y + sgn * r_maj * ny,
                    p1_x + sgn * r_maj * nx,
                    p1_y + sgn * r_maj * ny,
                )
            canvas.line(
                "TUNING_SCREWS",
                p0_x - r_min * nx,
                p0_y - r_min * ny,
                p0_x + r_min * nx,
                p0_y + r_min * ny,
            )
            canvas.line(
                "TUNING_SCREWS",
                p1_x - r_min * nx,
                p1_y - r_min * ny,
                p1_x + r_min * nx,
                p1_y + r_min * ny,
            )
            canvas.line(
                "CENTERLINES",
                x_left_mid - (r_lo - ext) * inv_rt2,
                y_front_base + (r_lo - ext) * inv_rt2,
                x_left_mid - (r_hi + ext) * inv_rt2,
                y_front_base + (r_hi + ext) * inv_rt2,
            )
            continue
        lx = _yz_x(x_left_mid, sy)
        canvas.line("TUNING_SCREWS", lx - r_min, z0, lx - r_min, z1)
        canvas.line("TUNING_SCREWS", lx + r_min, z0, lx + r_min, z1)
        canvas.line("TUNING_SCREWS", lx - r_min, z0, lx + r_min, z0)
        canvas.line("TUNING_SCREWS", lx - r_min, z1, lx + r_min, z1)
        canvas.line("THREAD_MINOR", lx - r_maj, z0, lx - r_maj, z1)
        canvas.line("THREAD_MINOR", lx + r_maj, z0, lx + r_maj, z1)
        canvas.line("CENTERLINES", lx, z0 - ext, lx, z1 + ext)


def _emit_port_bores_top(
    canvas: _DxfCanvas,
    bores: Sequence[dict[str, float | str]],
    *,
    y_shift: float = 0.0,
) -> None:
    """Emit ONLY the machined housing wall port mounting bores in an XY plan/section view."""
    for b in bores:
        ax = str(b["axis"])
        r = float(b["r_bore"])
        if ax == "x":
            x0, x1 = float(b["x0"]), float(b["x1"])
            cy = float(b["cy"]) + y_shift
            canvas.line("PORTS", x0, cy - r, x1, cy - r)
            canvas.line("PORTS", x0, cy + r, x1, cy + r)
            ext = max(0.35, 0.35 * (x1 - x0))
            canvas.line("CENTERLINES", x0 - ext, cy, x1 + ext, cy)
        elif ax == "y":
            y0, y1 = float(b["y0"]) + y_shift, float(b["y1"]) + y_shift
            cx = float(b["cx"])
            canvas.line("PORTS", cx - r, y0, cx - r, y1)
            canvas.line("PORTS", cx + r, y0, cx + r, y1)
            ext = max(0.35, 0.35 * (y1 - y0))
            canvas.line("CENTERLINES", cx, y0 - ext, cx, y1 + ext)
        elif ax == "z":
            cx, cy = float(b["cx"]), float(b["cy"]) + y_shift
            canvas.circle("PORTS", cx, cy, r)
            ch = 1.35 * r
            canvas.line("CENTERLINES", cx - ch, cy, cx + ch, cy)
            canvas.line("CENTERLINES", cx, cy - ch, cx, cy + ch)


def _emit_port_bores_section(
    canvas: _DxfCanvas,
    bores_aa: Sequence[dict[str, float | str]],
    bores_bb: Sequence[dict[str, float | str]],
    *,
    y_front_base: float,
    x_left_mid: float,
) -> None:
    """Emit ONLY machined housing wall port mounting bores in Front (A-A) & First-Angle Left (B-B) views."""
    for b in bores_aa:
        ax = str(b["axis"])
        r = float(b["r_bore"])
        if ax == "x":
            x0, x1 = float(b["x0"]), float(b["x1"])
            cz = float(b["cz"])
            canvas.line("PORTS", x0, y_front_base + cz - r, x1, y_front_base + cz - r)
            canvas.line("PORTS", x0, y_front_base + cz + r, x1, y_front_base + cz + r)
            canvas.line("PORTS", x0, y_front_base + cz - r, x0, y_front_base + cz + r)
            canvas.line("PORTS", x1, y_front_base + cz - r, x1, y_front_base + cz + r)
            ext = max(0.45, 0.32 * (x1 - x0))
            canvas.line("CENTERLINES", x0 - ext, y_front_base + cz, x1 + ext, y_front_base + cz)
        elif ax == "y":
            cx = float(b["cx"])
            cz = float(b["cz"])
            canvas.circle("PORTS", cx, y_front_base + cz, r)
            ch = 1.35 * r
            canvas.line("CENTERLINES", cx - ch, y_front_base + cz, cx + ch, y_front_base + cz)
            canvas.line("CENTERLINES", cx, y_front_base + cz - ch, cx, y_front_base + cz + ch)
        elif ax == "z":
            z0, z1 = float(b["z0"]), float(b["z1"])
            cx = float(b["cx"])
            canvas.line("PORTS", cx - r, y_front_base + z0, cx - r, y_front_base + z1)
            canvas.line("PORTS", cx + r, y_front_base + z0, cx + r, y_front_base + z1)
            canvas.line("PORTS", cx - r, y_front_base + z0, cx + r, y_front_base + z0)
            canvas.line("PORTS", cx - r, y_front_base + z1, cx + r, y_front_base + z1)
            ext = max(0.45, 0.32 * (z1 - z0))
            canvas.line("CENTERLINES", cx, y_front_base + z0 - ext, cx, y_front_base + z1 + ext)

    seen_left: set[tuple[str, float, float, float, float]] = set()
    for b in bores_bb:
        ax = str(b["axis"])
        r = float(b["r_bore"])
        if ax == "x":
            cy = float(b["cy"])
            cz = float(b["cz"])
            key = ("x", round(cy, 4), round(cz, 4), round(r, 4), 0.0)
            if key in seen_left:
                continue
            seen_left.add(key)
            lx = _yz_x(x_left_mid, cy)
            ly = y_front_base + cz
            canvas.circle("PORTS", lx, ly, r)
            ch = 1.35 * r
            canvas.line("CENTERLINES", lx - ch, ly, lx + ch, ly)
            canvas.line("CENTERLINES", lx, ly - ch, lx, ly + ch)
        elif ax == "y":
            y0, y1 = float(b["y0"]), float(b["y1"])
            cz = float(b["cz"])
            key = ("y", round(y0, 4), round(y1, 4), round(cz, 4), round(r, 4))
            if key in seen_left:
                continue
            seen_left.add(key)
            xa, xb = sorted((_yz_x(x_left_mid, y0), _yz_x(x_left_mid, y1)))
            canvas.line("PORTS", xa, y_front_base + cz - r, xb, y_front_base + cz - r)
            canvas.line("PORTS", xa, y_front_base + cz + r, xb, y_front_base + cz + r)
            canvas.line("PORTS", xa, y_front_base + cz - r, xa, y_front_base + cz + r)
            canvas.line("PORTS", xb, y_front_base + cz - r, xb, y_front_base + cz + r)
            ext = max(0.45, 0.32 * (xb - xa))
            canvas.line("CENTERLINES", xa - ext, y_front_base + cz, xb + ext, y_front_base + cz)
        elif ax == "z":
            z0, z1 = float(b["z0"]), float(b["z1"])
            cy = float(b["cy"])
            key = ("z", round(cy, 4), round(z0, 4), round(z1, 4), round(r, 4))
            if key in seen_left:
                continue
            seen_left.add(key)
            lx = _yz_x(x_left_mid, cy)
            canvas.line("PORTS", lx - r, y_front_base + z0, lx - r, y_front_base + z1)
            canvas.line("PORTS", lx + r, y_front_base + z0, lx + r, y_front_base + z1)
            canvas.line("PORTS", lx - r, y_front_base + z0, lx + r, y_front_base + z0)
            canvas.line("PORTS", lx - r, y_front_base + z1, lx + r, y_front_base + z1)
            ext = max(0.45, 0.32 * (z1 - z0))
            canvas.line("CENTERLINES", lx, y_front_base + z0 - ext, lx, y_front_base + z1 + ext)


def _part_resonator_index(part_id: str) -> int | None:
    m = re.match(r"^resonator_(\d+)(?:_|$)", part_id)
    return (int(m.group(1)) - 1) if m else None


def _emit_plan_view_xy(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    machining_only: bool,
    include_split_line: bool,
    split_plane: str = "ZX",
    split_side: str = "-y",
    threaded_holes: Sequence[dict[str, float | str]] = (),
    port_bores: Sequence[dict[str, float | str]] = (),
    walls: dict[str, float] | None = None,
    y_shift: float = 0.0,
    post_filter: str | None = None,
    inverted_indices: set[int] | None = None,
    hole_face_filter: str | None = None,
) -> None:
    """Emit an XY plan or horizontal section view (C-C bottom upright posts / D-D top inverted posts / full Top)."""
    inv_set = inverted_indices or set()
    if model.filter_kind == "coaxial_cavity" and (
        model.metadata.get("port_face") == "bottom_floor" or split_plane == "ZX" or machining_only
    ):
        outer_xy = model.metadata.get("housing_outer_bounds_xy_mm")
        if outer_xy is not None:
            (ox0, oy0), (ox1, oy1) = outer_xy
            canvas.closed_polyline(
                "OUTLINE",
                (
                    (ox0, oy0 + y_shift),
                    (ox1, oy0 + y_shift),
                    (ox1, oy1 + y_shift),
                    (ox0, oy1 + y_shift),
                ),
            )
            # In machining-only XY views, emit clean inner cavity boundary skipping port bore mouths
            # (replaces raw 2D-BSP housing_wall_* sub-panel splits that otherwise draw seams at Y=0!).
            if machining_only and walls and model.metadata.get("cross_section") != "circular":
                ix0_w, ix1_w = walls["ix0"], walls["ix1"]
                iy0_w, iy1_w = walls["iy0"], walls["iy1"]
                left_gaps = [
                    (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
                    for b in port_bores
                    if str(b["axis"]) == "x" and str(b["wall_side"]) == "-x"
                ]
                right_gaps = [
                    (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
                    for b in port_bores
                    if str(b["axis"]) == "x" and str(b["wall_side"]) == "+x"
                ]
                bot_gaps = [
                    (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
                    for b in port_bores
                    if str(b["axis"]) == "y" and str(b["wall_side"]) == "-y"
                ]
                top_gaps = [
                    (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
                    for b in port_bores
                    if str(b["axis"]) == "y" and str(b["wall_side"]) == "+y"
                ]
                for sy0, sy1 in _subtract_intervals(iy0_w, iy1_w, left_gaps):
                    canvas.line("CAVITY_WALLS", ix0_w, sy0 + y_shift, ix0_w, sy1 + y_shift)
                for sy0, sy1 in _subtract_intervals(iy0_w, iy1_w, right_gaps):
                    canvas.line("CAVITY_WALLS", ix1_w, sy0 + y_shift, ix1_w, sy1 + y_shift)
                for sx0, sx1 in _subtract_intervals(ix0_w, ix1_w, bot_gaps):
                    canvas.line("CAVITY_WALLS", sx0, iy0_w + y_shift, sx1, iy0_w + y_shift)
                for sx0, sx1 in _subtract_intervals(ix0_w, ix1_w, top_gaps):
                    canvas.line("CAVITY_WALLS", sx0, iy1_w + y_shift, sx1, iy1_w + y_shift)

    if model.filter_kind == "coaxial_cavity":
        cav_w = float(model.metadata.get("cavity_width_mm", 0.0))
        centers = model.metadata.get("cavity_centers_xy_mm") or ()
        if model.metadata.get("cross_section") == "circular" and cav_w > 0.0:
            r_bore = 0.5 * cav_w
            for cx, cy in centers:
                canvas.circle("CAVITY_WALLS", float(cx), float(cy) + y_shift, r_bore)

        if (
            model.metadata.get("post_cross_section") == "square"
            and model.metadata.get("post_style") == "hollow_post"
        ):
            hollow_d = float(model.metadata.get("hollow_bore_diameter_mm") or 0.0)
            if hollow_d > 0.0:
                for idx_c, (cx, cy) in enumerate(centers):
                    if post_filter == "upright" and idx_c in inv_set:
                        continue
                    if post_filter == "inverted" and idx_c not in inv_set:
                        continue
                    canvas.circle("RESONATORS", float(cx), float(cy) + y_shift, 0.5 * hollow_d)

        cross_hair = max(0.75, 0.12 * cav_w) if cav_w > 0.0 else 1.4
        for idx_c, (cx, cy) in enumerate(centers):
            if post_filter == "upright" and idx_c in inv_set:
                continue
            if post_filter == "inverted" and idx_c not in inv_set:
                continue
            canvas.line("CENTERLINES", cx - cross_hair, cy + y_shift, cx + cross_hair, cy + y_shift)
            canvas.line("CENTERLINES", cx, cy + y_shift - cross_hair, cx, cy + y_shift + cross_hair)

        for (x0, y0), (x1, y1) in model.metadata.get("cross_coupling_centerlines_xy_mm") or ():
            canvas.line("CENTERLINES", float(x0), float(y0) + y_shift, float(x1), float(y1) + y_shift)

        if include_split_line and split_plane == "ZX":
            outer_xy = model.metadata.get("housing_outer_bounds_xy_mm")
            wall_t = float(model.metadata.get("wall_thickness_mm", 0.0))
            wmap_t = (
                model.metadata.get("wall_thicknesses_mm")
                if isinstance(model.metadata.get("wall_thicknesses_mm"), dict)
                else {}
            )
            t_y_neg = float(wmap_t.get("t_y_neg", wall_t))
            t_y_pos = float(wmap_t.get("t_y_pos", wall_t))
            if outer_xy is not None and (t_y_neg > 0.0 or t_y_pos > 0.0):
                (ox0, oy0), (ox1, oy1) = outer_xy
                y_split = ((float(oy0) + t_y_neg) if split_side == "-y" else (float(oy1) - t_y_pos)) + y_shift
                ext = max(0.8, 0.04 * abs(float(ox1) - float(ox0)))
                canvas.line("SPLIT_LINE", float(ox0) - ext, y_split, float(ox1) + ext, y_split)

        if threaded_holes:
            _emit_gb_threaded_holes_top(
                canvas,
                threaded_holes,
                y_shift=y_shift,
                face_filter=hole_face_filter,
            )
        if machining_only and port_bores:
            _emit_port_bores_top(canvas, port_bores, y_shift=y_shift)
    elif machining_only and model.filter_kind in _NON_COAX_3D_CAVITY_KINDS:
        if threaded_holes:
            _emit_gb_threaded_holes_top(
                canvas,
                threaded_holes,
                y_shift=y_shift,
                face_filter=hole_face_filter,
            )
        if model.filter_kind in _NON_COAX_COAXIAL_PORT_KINDS and port_bores:
            _emit_port_bores_top(canvas, port_bores, y_shift=y_shift)

    n_ord = int(model.order)
    for part in model.parts:
        if machining_only and model.filter_kind == "coaxial_cavity":
            if part.category in ("tuning_screw", "port"):
                continue
            if _is_purchased_nonmetal_part(part):
                continue
            # Skip raw 2D-BSP sub-panel perimeter housing walls & duplicate floor OUTLINE in machining XY views
            # (clean port-interrupted CAVITY_WALLS + OUTLINE already emitted above -> zero Y=0 mesh seams!)
            if (
                walls
                and part.category == "housing"
                and (part.id.startswith("housing_wall_") or part.id == "housing_floor")
            ):
                continue
        if post_filter is not None and part.category == "resonator":
            r_idx = _part_resonator_index(part.id)
            if r_idx is not None:
                is_inv = r_idx in inv_set
                if post_filter == "upright" and is_inv:
                    continue
                if post_filter == "inverted" and not is_inv:
                    continue
            elif part.id.startswith("port1_tap_arm"):
                p1_inv = 0 in inv_set
                if (post_filter == "upright" and p1_inv) or (post_filter == "inverted" and not p1_inv):
                    continue
            elif part.id.startswith("port2_tap_arm"):
                p2_inv = (n_ord - 1) in inv_set
                if (post_filter == "upright" and p2_inv) or (post_filter == "inverted" and not p2_inv):
                    continue

        is_non_coax_tuner = (
            machining_only
            and model.filter_kind in _NON_COAX_3D_CAVITY_KINDS
            and part.category == "tuning_screw"
        )
        for prim in part.primitives:
            if machining_only and _is_external_hex_locknut_prim(part, prim):
                continue
            is_tuner_prim = is_non_coax_tuner or (
                machining_only
                and model.filter_kind in _NON_COAX_3D_CAVITY_KINDS
                and str(getattr(prim, "dxf_layer", "")) == "TUNING_SCREWS"
            )
            if not prim.dxf_emit and not is_tuner_prim:
                continue
            lyr = "TUNING_SCREWS" if is_tuner_prim else prim.dxf_layer
            if isinstance(prim, BoxPrimitive3D):
                canvas.closed_polyline(
                    lyr,
                    (
                        (prim.x_min, prim.y_min + y_shift),
                        (prim.x_max, prim.y_min + y_shift),
                        (prim.x_max, prim.y_max + y_shift),
                        (prim.x_min, prim.y_max + y_shift),
                    ),
                )
            elif isinstance(prim, PolygonPrismPrimitive3D):
                pts_s = tuple((px, py + y_shift) for px, py in _ensure_ccw_polygon_2d(prim.points_xy))
                canvas.closed_polyline(lyr, pts_s)
            elif isinstance(prim, ArcRootArmPrimitive3D):
                pts_s = tuple((px, py + y_shift) for px, py in _ensure_ccw_polygon_2d(prim.mesh_points_xy()))
                canvas.closed_polyline(lyr, pts_s)
            elif isinstance(prim, OrientedPrismPrimitive3D):
                if prim.axis == "z":
                    ox, oy, _ = prim.origin
                    pts = tuple((ox + u, oy + v + y_shift) for u, v in prim.points_uv)
                    canvas.closed_polyline(lyr, _ensure_ccw_polygon_2d(pts))
                else:
                    pmin, pmax = prim.bounds_mm
                    canvas.rect(lyr, pmin[0], pmin[1] + y_shift, pmax[0], pmax[1] + y_shift)
            elif isinstance(prim, CylinderPrimitive3D):
                if prim.axis == "z":
                    canvas.circle(lyr, prim.center_start[0], prim.center_start[1] + y_shift, prim.radius)
                else:
                    pmin, pmax = prim.bounds_mm
                    canvas.rect(lyr, pmin[0], pmin[1] + y_shift, pmax[0], pmax[1] + y_shift)
            elif isinstance(prim, AnnularCylinderPrimitive3D):
                if prim.axis == "z":
                    canvas.circle(lyr, prim.center_start[0], prim.center_start[1] + y_shift, prim.r_outer)
                    canvas.circle(lyr, prim.center_start[0], prim.center_start[1] + y_shift, prim.r_inner)
                else:
                    pmin, pmax = prim.bounds_mm
                    canvas.rect(lyr, pmin[0], pmin[1] + y_shift, pmax[0], pmax[1] + y_shift)
            elif isinstance(prim, RevolvedProfilePrimitive3D):
                if prim.axis == "z":
                    radii = prim.dxf_radii or tuple(
                        sorted({round(r, 6) for r, _ in prim.profile_rw if r > 1e-6})
                    )
                    seen_r: set[float] = set()
                    for rad in radii:
                        rk = round(float(rad), 6)
                        if rk > 1e-6 and rk not in seen_r:
                            seen_r.add(rk)
                            canvas.circle(lyr, prim.origin[0], prim.origin[1] + y_shift, float(rad))
                else:
                    ox, oy, _ = prim.origin
                    mid_rw = prim.profile_rw[1:-1]
                    for s in range(len(mid_rw) - 1):
                        r0, w0 = mid_rw[s]
                        r1, w1 = mid_rw[s + 1]
                        if abs(w1 - w0) <= 1e-5:
                            continue
                        rmax = max(r0, r1)
                        wa, wb = min(w0, w1), max(w0, w1)
                        if prim.axis == "y":
                            canvas.rect(lyr, ox - rmax, oy + wa + y_shift, ox + rmax, oy + wb + y_shift)
                        else:
                            canvas.rect(lyr, ox + wa, oy - rmax + y_shift, ox + wb, oy + rmax + y_shift)

    # P1-1: Emit perimeter lid fastener bolt circles & optional RF gasket groove in XY plan view
    # (Skip on bottom-only C-C section where hole_face_filter == "bottom" so +z lid features never leak)
    if (
        model.filter_kind == "coaxial_cavity"
        and y_shift == 0.0
        and post_filter in (None, "upright")
        and hole_face_filter != "bottom"
    ):
        from bridge_em.coax_fasteners import emit_coax_fasteners_dxf_plan

        emit_coax_fasteners_dxf_plan(canvas, model.metadata.get("mechanical_fasteners"))


def _project_primitive_xz(
    canvas: _DxfCanvas,
    layer: str,
    prim: SolidPrimitive3D,
    y_base: float,
    x_shift: float = 0.0,
    *,
    show_bore_hidden: bool = True,
) -> None:
    """Project a 3D primitive cleanly onto an XZ elevation/section plane."""
    if isinstance(prim, BoxPrimitive3D):
        canvas.rect(layer, x_shift + prim.x_min, y_base + prim.z_min, x_shift + prim.x_max, y_base + prim.z_max)
    elif isinstance(prim, CylinderPrimitive3D):
        if prim.axis == "y":
            canvas.circle(layer, x_shift + prim.center_start[0], y_base + prim.center_start[2], prim.radius)
        else:
            pmin, pmax = prim.bounds_mm
            canvas.rect(layer, x_shift + pmin[0], y_base + pmin[2], x_shift + pmax[0], y_base + pmax[2])
    elif isinstance(prim, AnnularCylinderPrimitive3D):
        if prim.axis == "y":
            canvas.circle(layer, x_shift + prim.center_start[0], y_base + prim.center_start[2], prim.r_outer)
            canvas.circle(layer, x_shift + prim.center_start[0], y_base + prim.center_start[2], prim.r_inner)
        else:
            pmin, pmax = prim.bounds_mm
            canvas.rect(layer, x_shift + pmin[0], y_base + pmin[2], x_shift + pmax[0], y_base + pmax[2])
            if show_bore_hidden and prim.axis == "z" and prim.r_inner > 1e-4:
                cx_a = x_shift + float(prim.center_start[0])
                canvas.line("HIDDEN", cx_a - prim.r_inner, y_base + pmin[2], cx_a - prim.r_inner, y_base + pmax[2])
                canvas.line("HIDDEN", cx_a + prim.r_inner, y_base + pmin[2], cx_a + prim.r_inner, y_base + pmax[2])
    elif isinstance(prim, OrientedPrismPrimitive3D) and prim.axis == "y":
        ox, _oy, oz = prim.origin
        pts_xz = tuple((x_shift + ox + v, y_base + oz + u) for u, v in prim.points_uv)
        canvas.closed_polyline(layer, pts_xz)
    elif isinstance(prim, RevolvedProfilePrimitive3D) and prim.axis == "z":
        ox, _oy, oz = prim.origin
        mid_rw = prim.profile_rw[1:-1]
        for s in range(len(mid_rw) - 1):
            r0, w0 = mid_rw[s]
            r1, w1 = mid_rw[s + 1]
            if abs(w1 - w0) <= 1e-5:
                continue
            rmax = max(r0, r1)
            wa, wb = min(w0, w1), max(w0, w1)
            canvas.rect(layer, x_shift + ox - rmax, y_base + oz + wa, x_shift + ox + rmax, y_base + oz + wb)
    else:
        pmin, pmax = prim.bounds_mm
        canvas.rect(layer, x_shift + pmin[0], y_base + pmin[2], x_shift + pmax[0], y_base + pmax[2])


def _project_primitive_yz(
    canvas: _DxfCanvas,
    layer: str,
    prim: SolidPrimitive3D,
    x_left_mid: float,
    y_base: float,
    *,
    show_bore_hidden: bool = True,
) -> None:
    """Project a 3D primitive onto a GB/T First-Angle YZ Left View (+Y rear on left, -Y front on right)."""
    if isinstance(prim, BoxPrimitive3D):
        xa, xb = sorted((_yz_x(x_left_mid, prim.y_min), _yz_x(x_left_mid, prim.y_max)))
        canvas.rect(layer, xa, y_base + prim.z_min, xb, y_base + prim.z_max)
    elif isinstance(prim, CylinderPrimitive3D):
        if prim.axis == "x":
            canvas.circle(layer, _yz_x(x_left_mid, prim.center_start[1]), y_base + prim.center_start[2], prim.radius)
        else:
            pmin, pmax = prim.bounds_mm
            xa, xb = sorted((_yz_x(x_left_mid, pmin[1]), _yz_x(x_left_mid, pmax[1])))
            canvas.rect(layer, xa, y_base + pmin[2], xb, y_base + pmax[2])
    elif isinstance(prim, AnnularCylinderPrimitive3D):
        if prim.axis == "x":
            lx = _yz_x(x_left_mid, prim.center_start[1])
            canvas.circle(layer, lx, y_base + prim.center_start[2], prim.r_outer)
            canvas.circle(layer, lx, y_base + prim.center_start[2], prim.r_inner)
        else:
            pmin, pmax = prim.bounds_mm
            xa, xb = sorted((_yz_x(x_left_mid, pmin[1]), _yz_x(x_left_mid, pmax[1])))
            canvas.rect(layer, xa, y_base + pmin[2], xb, y_base + pmax[2])
            if show_bore_hidden and prim.axis == "z" and prim.r_inner > 1e-4:
                ly_c = _yz_x(x_left_mid, float(prim.center_start[1]))
                canvas.line("HIDDEN", ly_c - prim.r_inner, y_base + pmin[2], ly_c - prim.r_inner, y_base + pmax[2])
                canvas.line("HIDDEN", ly_c + prim.r_inner, y_base + pmin[2], ly_c + prim.r_inner, y_base + pmax[2])
    elif isinstance(prim, OrientedPrismPrimitive3D) and prim.axis == "x":
        _ox, oy, oz = prim.origin
        pts_yz = tuple((_yz_x(x_left_mid, oy + u), y_base + oz + v) for u, v in prim.points_uv)
        canvas.closed_polyline(layer, pts_yz)
    elif isinstance(prim, RevolvedProfilePrimitive3D) and prim.axis == "z":
        _ox, oy, oz = prim.origin
        mid_rw = prim.profile_rw[1:-1]
        lx = _yz_x(x_left_mid, oy)
        for s in range(len(mid_rw) - 1):
            r0, w0 = mid_rw[s]
            r1, w1 = mid_rw[s + 1]
            if abs(w1 - w0) <= 1e-5:
                continue
            rmax = max(r0, r1)
            wa, wb = min(w0, w1), max(w0, w1)
            canvas.rect(layer, lx - rmax, y_base + oz + wa, lx + rmax, y_base + oz + wb)
    else:
        pmin, pmax = prim.bounds_mm
        xa, xb = sorted((_yz_x(x_left_mid, pmin[1]), _yz_x(x_left_mid, pmax[1])))
        canvas.rect(layer, xa, y_base + pmin[2], xb, y_base + pmax[2])


def _resolve_section_cut_planes(
    model: Filter3DModel,
    inverted_indices: set[int],
) -> tuple[float, float, list[int]]:
    """Choose clean A-A horizontal cut Y, B-B vertical cut X, and B-B representative resonator indices."""
    meta = model.metadata
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    layout = str(meta.get("layout", ""))
    is_folded = layout in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")
    if not centers:
        return 0.0, 0.0, [0]

    if is_folded:
        y_cut_a = float(centers[0][1])
        x_cut_b = float(centers[0][0])
        # One representative resonator per distinct Y row at column x_cut_b
        rep_by_row: dict[float, int] = {}
        for idx, (cx, cy) in enumerate(centers):
            if abs(float(cx) - x_cut_b) <= max(0.5, 0.35 * float(meta.get("cavity_width_mm", 2.0))):
                rk = round(float(cy), 2)
                if rk not in rep_by_row:
                    rep_by_row[rk] = idx
        rep_indices = sorted(rep_by_row.values()) or [0]
        return y_cut_a, x_cut_b, rep_indices

    # Inline / open_channel: cut A-A along Y=0, cut B-B through one clean interior upright resonator
    upright_idxs = [i for i in range(len(centers)) if i not in inverted_indices]
    if 2 in upright_idxs:
        rep_idx = 2
    elif upright_idxs:
        rep_idx = upright_idxs[len(upright_idxs) // 2]
    else:
        rep_idx = 0
    return 0.0, float(centers[rep_idx][0]), [rep_idx]


def _emit_machining_section_views(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    y_front_base: float,
    x_left_mid: float,
    split_plane: str,
    split_side: str,
    y_cut_a: float,
    x_cut_b: float,
    bb_rep_indices: Sequence[int],
    inverted_indices: set[int],
    threaded_holes: Sequence[dict[str, float | str]],
    port_bores: Sequence[dict[str, float | str]],
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    walls: dict[str, float],
) -> None:
    """Emit pure-machining A-A Front Section (XZ) & First-Angle B-B Left Section (YZ) with GB/T 4458.6 hatching."""
    meta = model.metadata
    if model.filter_kind != "coaxial_cavity":
        if threaded_holes:
            _emit_gb_threaded_holes_section(
                canvas,
                threaded_holes,
                threaded_holes,
                y_front_base=y_front_base,
                x_left_mid=x_left_mid,
            )
        if model.filter_kind in _NON_COAX_COAXIAL_PORT_KINDS and port_bores:
            _emit_port_bores_section(
                canvas,
                port_bores,
                port_bores,
                y_front_base=y_front_base,
                x_left_mid=x_left_mid,
            )
        for part in model.parts:
            is_non_coax_tuner = part.category == "tuning_screw"
            for prim in part.primitives:
                if _is_external_hex_locknut_prim(part, prim):
                    continue
                is_tuner_prim = is_non_coax_tuner or str(getattr(prim, "dxf_layer", "")) == "TUNING_SCREWS"
                if not prim.dxf_emit and not is_tuner_prim:
                    continue
                lyr = (
                    "TUNING_SCREWS"
                    if is_tuner_prim
                    else str(getattr(prim, "dxf_layer", "") or ("RESONATORS" if part.category == "resonator" else "OUTLINE"))
                )
                _project_primitive_xz(canvas, lyr, prim, y_front_base)
                _project_primitive_yz(canvas, lyr, prim, x_left_mid, y_front_base)
        return

    ox0_f, oy0_f, oz0_f = hbox_min
    ox1_f, oy1_f, oz1_f = hbox_max
    cav_h = walls["cav_h"]
    cav_w = walls["cav_w"]
    ix0, ix1 = walls["ix0"], walls["ix1"]
    iy0, iy1 = walls["iy0"], walls["iy1"]
    layout = str(meta.get("layout", ""))
    is_folded = layout in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")
    hatch_sp = max(0.32, min(1.8, 0.14 * max(cav_h, cav_w, 2.0)))

    # Filter A-A features to the A-A cutting plane row on folded models (never mash front+back rows)
    def _in_aa_row_y(y_val: float) -> bool:
        return (not is_folded) or (abs(y_val - y_cut_a) <= 0.55 * cav_w)

    holes_aa = [h for h in threaded_holes if _in_aa_row_y(float(h["y"]))]
    # Filter B-B threaded holes strictly to the x_cut_b cut plane so out-of-plane bottom holes from
    # adjacent inverted cavities never sever an upright resonator's solid base in B-B!
    holes_bb = [h for h in threaded_holes if abs(float(h["x"]) - x_cut_b) <= 0.48 * cav_w + 1e-3]
    bores_aa = [
        b
        for b in port_bores
        if (not is_folded)
        or (
            str(b["axis"]) == "y"
            and (
                str(meta.get("layout", "")) != "box_grid"
                or (float(b["cy"]) * y_cut_a >= -1e-3)
            )
        )
        or _in_aa_row_y(float(b["cy"]))
    ]
    bores_bb = [
        b
        for b in port_bores
        if (
            (str(b["axis"]) in ("y", "z") and float(b["x0"]) - 1e-3 <= x_cut_b <= float(b["x1"]) + 1e-3)
            or (str(b["axis"]) == "x" and float(b["x1"]) > x_cut_b + 1e-3)
        )
    ]

    # 1. A-A Front Section View (XZ): machined housing outer & inner cavity boundaries
    canvas.rect("OUTLINE", ox0_f, y_front_base + oz0_f, ox1_f, y_front_base + oz1_f)
    canvas.rect("CAVITY_WALLS", ix0, y_front_base + 0.0, ix1, y_front_base + cav_h)

    top_hole_spans = [
        (float(h["x"]) - float(h["r_major"]), float(h["x"]) + float(h["r_major"]))
        for h in holes_aa
        if str(h["face"]) == "top"
    ] + [
        (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
        for b in bores_aa
        if str(b["axis"]) == "z" and str(b["wall_side"]) == "+z"
    ]
    bot_hole_spans = [
        (float(h["x"]) - float(h["r_major"]), float(h["x"]) + float(h["r_major"]))
        for h in holes_aa
        if str(h["face"]) == "bottom"
    ] + [
        (float(b["cx"]) - float(b["r_bore"]), float(b["cx"]) + float(b["r_bore"]))
        for b in bores_aa
        if str(b["axis"]) == "z" and str(b["wall_side"]) == "-z"
    ]
    for sx0, sx1 in _subtract_intervals(ox0_f, ox1_f, top_hole_spans):
        canvas.hatch_rect(
            "HATCH_SECTION", sx0, y_front_base + cav_h, sx1, y_front_base + oz1_f, spacing=hatch_sp, angle_deg=45.0
        )
    for sx0, sx1 in _subtract_intervals(ox0_f, ox1_f, bot_hole_spans):
        canvas.hatch_rect(
            "HATCH_SECTION", sx0, y_front_base + oz0_f, sx1, y_front_base + 0.0, spacing=hatch_sp, angle_deg=45.0
        )
    left_port_z = [
        (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
        for b in bores_aa
        if str(b["axis"]) == "x" and str(b["wall_side"]) == "-x"
    ]
    right_port_z = [
        (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
        for b in bores_aa
        if str(b["axis"]) == "x" and str(b["wall_side"]) == "+x"
    ]
    for sz0, sz1 in _subtract_intervals(0.0, cav_h, left_port_z):
        canvas.hatch_rect(
            "HATCH_SECTION", ox0_f, y_front_base + sz0, ix0, y_front_base + sz1, spacing=hatch_sp, angle_deg=45.0
        )
    for sz0, sz1 in _subtract_intervals(0.0, cav_h, right_port_z):
        canvas.hatch_rect(
            "HATCH_SECTION", ix1, y_front_base + sz0, ox1_f, y_front_base + sz1, spacing=hatch_sp, angle_deg=45.0
        )

    # 2. B-B Left Section View (YZ, GB/T First-Angle: +Y rear on left, -Y front on right)
    bx_outer_l, bx_outer_r = sorted((_yz_x(x_left_mid, oy0_f), _yz_x(x_left_mid, oy1_f)))
    bx_inner_l, bx_inner_r = sorted((_yz_x(x_left_mid, iy0), _yz_x(x_left_mid, iy1)))
    canvas.rect("OUTLINE", bx_outer_l, y_front_base + oz0_f, bx_outer_r, y_front_base + oz1_f)
    canvas.rect("CAVITY_WALLS", bx_inner_l, y_front_base + 0.0, bx_inner_r, y_front_base + cav_h)

    top_y_holes = [
        (float(h["y"]) - float(h["r_major"]), float(h["y"]) + float(h["r_major"]))
        for h in holes_bb
        if str(h["face"]) == "top"
    ] + [
        (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
        for b in bores_bb
        if str(b["axis"]) == "z" and str(b["wall_side"]) == "+z"
    ]
    bot_y_holes = [
        (float(h["y"]) - float(h["r_major"]), float(h["y"]) + float(h["r_major"]))
        for h in holes_bb
        if str(h["face"]) == "bottom"
    ] + [
        (float(b["cy"]) - float(b["r_bore"]), float(b["cy"]) + float(b["r_bore"]))
        for b in bores_bb
        if str(b["axis"]) == "z" and str(b["wall_side"]) == "-z"
    ]
    neg_y_port_z = [
        (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
        for b in bores_bb
        if str(b["axis"]) == "y" and str(b["wall_side"]) == "-y"
    ]
    pos_y_port_z = [
        (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
        for b in bores_bb
        if str(b["axis"]) == "y" and str(b["wall_side"]) == "+y"
    ]

    def _hatch_yz_world_rect(
        wy0: float,
        wy1: float,
        wz0: float,
        wz1: float,
        *,
        angle_deg: float,
    ) -> None:
        xa, xb = sorted((_yz_x(x_left_mid, wy0), _yz_x(x_left_mid, wy1)))
        canvas.hatch_rect("HATCH_SECTION", xa, y_front_base + wz0, xb, y_front_base + wz1, spacing=hatch_sp, angle_deg=angle_deg)

    span_x_sec = max(1.0, float(ox1_f - ox0_f))
    txt_h_sec = max(0.42, min(1.8, 0.032 * max(span_x_sec, 12.0)))
    dim_h_sec = max(0.34, 0.72 * txt_h_sec)
    split_ext = max(0.65, 0.14 * (oz1_f - oz0_f))
    # Cap upward/downward vertical centerline & split-line tails relative to dim_h so Tier-1 numerals
    # and bottom annotations are NEVER pierced even on tall L-band cavities!
    top_sp_ext = min(split_ext, 1.15 * dim_h_sec)
    bot_sp_ext = min(split_ext, 2.00 * dim_h_sec)
    top_cl_ext = min(0.55 * split_ext, 0.85 * dim_h_sec)
    bot_cl_ext = min(0.55 * split_ext, 1.20 * dim_h_sec)
    if split_plane == "ZX":
        y_split_yz = iy0 if split_side == "-y" else iy1
        x_split_yz = _yz_x(x_left_mid, y_split_yz)
        canvas.line(
            "SPLIT_LINE",
            x_split_yz,
            y_front_base + oz0_f - bot_sp_ext,
            x_split_yz,
            y_front_base + oz1_f + top_sp_ext,
        )
        cover_y0, cover_y1 = (oy0_f, iy0) if split_side == "-y" else (iy1, oy1_f)
        body_side_y0, body_side_y1 = (iy1, oy1_f) if split_side == "-y" else (oy0_f, iy0)
        body_y0, body_y1 = (iy0, oy1_f) if split_side == "-y" else (oy0_f, iy1)
        cover_port_z = neg_y_port_z if split_side == "-y" else pos_y_port_z
        body_side_port_z = pos_y_port_z if split_side == "-y" else neg_y_port_z

        for sz0, sz1 in _subtract_intervals(oz0_f, oz1_f, cover_port_z):
            _hatch_yz_world_rect(cover_y0, cover_y1, sz0, sz1, angle_deg=135.0)
        for sy0, sy1 in _subtract_intervals(body_y0, body_y1, top_y_holes):
            _hatch_yz_world_rect(sy0, sy1, cav_h, oz1_f, angle_deg=45.0)
        for sy0, sy1 in _subtract_intervals(body_y0, body_y1, bot_y_holes):
            _hatch_yz_world_rect(sy0, sy1, oz0_f, 0.0, angle_deg=45.0)
        for sz0, sz1 in _subtract_intervals(0.0, cav_h, body_side_port_z):
            _hatch_yz_world_rect(body_side_y0, body_side_y1, sz0, sz1, angle_deg=45.0)
    else:
        horiz_sp_ext = min(split_ext, 1.50 * dim_h_sec)
        canvas.line("SPLIT_LINE", ox0_f - horiz_sp_ext, y_front_base + cav_h, ox1_f + horiz_sp_ext, y_front_base + cav_h)
        canvas.line(
            "SPLIT_LINE",
            bx_outer_l - horiz_sp_ext,
            y_front_base + cav_h,
            bx_outer_r + horiz_sp_ext,
            y_front_base + cav_h,
        )
        for sy0, sy1 in _subtract_intervals(oy0_f, oy1_f, top_y_holes):
            _hatch_yz_world_rect(sy0, sy1, cav_h, oz1_f, angle_deg=135.0)
        for sy0, sy1 in _subtract_intervals(oy0_f, oy1_f, bot_y_holes):
            _hatch_yz_world_rect(sy0, sy1, oz0_f, 0.0, angle_deg=45.0)
        for sz0, sz1 in _subtract_intervals(0.0, cav_h, neg_y_port_z):
            _hatch_yz_world_rect(oy0_f, iy0, sz0, sz1, angle_deg=45.0)
        for sz0, sz1 in _subtract_intervals(0.0, cav_h, pos_y_port_z):
            _hatch_yz_world_rect(iy1, oy1_f, sz0, sz1, angle_deg=45.0)

    # Symmetry Y=0 centerline in Left View (capped so it never pierces Tier-1 dimensions!)
    canvas.line(
        "CENTERLINES",
        _yz_x(x_left_mid, 0.0),
        y_front_base + oz0_f - bot_cl_ext,
        _yz_x(x_left_mid, 0.0),
        y_front_base + oz1_f + top_cl_ext,
    )

    # Resonator vertical centerlines in Front Section View (unique X in A-A cut row, capped below Tier-1!)
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    seen_cx: set[float] = set()
    for cx_raw, cy_raw in centers:
        if not _in_aa_row_y(float(cy_raw)):
            continue
        cx = round(float(cx_raw), 5)
        if cx in seen_cx:
            continue
        seen_cx.add(cx)
        canvas.line(
            "CENTERLINES",
            cx,
            y_front_base + oz0_f - bot_cl_ext,
            cx,
            y_front_base + oz1_f + top_cl_ext,
        )

    # Unified per-resonator aggregation for hollow_post (BOTH circular & square!):
    # Emits ONE clean outer RESONATORS silhouette (zero false horizontal step seam!) + exact HIDDEN blind-bore
    # walls & blind bottom/ceiling (z0_cup for upright, z1_cup for inverted).
    hollow_full_bounds: dict[int, list[tuple[tuple[float, float, float], tuple[float, float, float]]]] = {}
    hollow_cup_z: dict[int, list[tuple[float, float]]] = {}
    rep_set = set(bb_rep_indices)
    hollow_d = float(meta.get("hollow_bore_diameter_mm") or 0.0)
    is_hollow_post = meta.get("post_style") == "hollow_post" and hollow_d > 1e-4
    iris_t_nom = float(meta.get("iris_thickness_mm") or 0.0)
    # Locate the first +X inter-cavity iris plane visible behind B-B cut plane x_cut_b
    bb_iris_x_max = x_cut_b + cav_w + iris_t_nom + 0.5

    for part in model.parts:
        cat = part.category
        pid = part.id
        if _is_purchased_nonmetal_part(part):
            continue

        if cat == "resonator":
            r_idx = _part_resonator_index(pid)
            if is_hollow_post and r_idx is not None:
                for prim in part.primitives:
                    pmin, pmax = prim.bounds_mm
                    hollow_full_bounds.setdefault(r_idx, []).append((pmin, pmax))
                    if "_cup" in pid or isinstance(prim, AnnularCylinderPrimitive3D):
                        hollow_cup_z.setdefault(r_idx, []).append((float(pmin[2]), float(pmax[2])))
                continue

            in_aa = True
            if is_folded and r_idx is not None and r_idx < len(centers):
                in_aa = _in_aa_row_y(float(centers[r_idx][1]))
            elif is_folded and part.primitives:
                p_cy = 0.5 * (part.primitives[0].bounds_mm[0][1] + part.primitives[0].bounds_mm[1][1])
                in_aa = _in_aa_row_y(p_cy)

            if in_aa:
                for prim in part.primitives:
                    _project_primitive_xz(canvas, "RESONATORS", prim, y_front_base)
            if r_idx is not None and r_idx in rep_set:
                for prim in part.primitives:
                    _project_primitive_yz(canvas, "RESONATORS", prim, x_left_mid, y_front_base)

        elif cat == "iris_wall":
            for prim in part.primitives:
                pmin, pmax = prim.bounds_mm
                p_cy = 0.5 * (pmin[1] + pmax[1])
                p_cx = 0.5 * (pmin[0] + pmax[0])
                if is_folded:
                    allow_center_cds = layout == "cul_de_sac" and abs(y_cut_a) <= 0.25 * cav_w
                    if (abs(p_cy) > 0.25 * cav_w or allow_center_cds) and _in_aa_row_y(p_cy):
                        _project_primitive_xz(canvas, "CAVITY_WALLS", prim, y_front_base)
                    # B-B: sliced central septum (outline + 45 deg section hatch!) + first +X column iris fins
                    if pmin[0] - 1e-3 <= x_cut_b <= pmax[0] + 1e-3:
                        _project_primitive_yz(canvas, "CAVITY_WALLS", prim, x_left_mid, y_front_base)
                        _hatch_yz_world_rect(
                            float(pmin[1]), float(pmax[1]), float(pmin[2]), float(pmax[2]), angle_deg=45.0
                        )
                    elif x_cut_b < pmin[0] and p_cx <= bb_iris_x_max:
                        _project_primitive_yz(canvas, "CAVITY_WALLS", prim, x_left_mid, y_front_base)
                else:
                    _project_primitive_xz(canvas, "CAVITY_WALLS", prim, y_front_base)
                    # Inline iris fin sits at x_cut_b + 0.5*cav_w + 0.5*iris_t -> visible looking +X in B-B!
                    if pmin[0] >= x_cut_b - 1e-3 and p_cx <= bb_iris_x_max:
                        _project_primitive_yz(canvas, "CAVITY_WALLS", prim, x_left_mid, y_front_base)

        elif cat == "housing" and "loop_bracket" in pid.lower():
            for prim in part.primitives:
                pmin, pmax = prim.bounds_mm
                p_cy = 0.5 * (pmin[1] + pmax[1])
                if _in_aa_row_y(p_cy):
                    _project_primitive_xz(canvas, "RESONATORS", prim, y_front_base)
                if (0 in rep_set and pid.startswith("port1")) or (
                    (model.order - 1) in rep_set and pid.startswith("port2")
                ):
                    _project_primitive_yz(canvas, "RESONATORS", prim, x_left_mid, y_front_base)

    # Hatch solid flanking/filler metal blocks sliced by B-B on Cul-de-Sac & Cascaded Triplet
    if layout in ("cul_de_sac", "cascaded_triplet"):
        bb_solid_blocks: set[tuple[float, float, float, float]] = set()
        for part in model.parts:
            if part.category != "housing":
                continue
            pid_l = part.id.lower()
            if not ("wing_" in pid_l or "filler_" in pid_l):
                continue
            for prim in part.primitives:
                pmin, pmax = prim.bounds_mm
                if pmin[0] - 1e-3 <= x_cut_b <= pmax[0] + 1e-3:
                    wy0 = max(iy0, float(pmin[1]))
                    wy1 = min(iy1, float(pmax[1]))
                    wz0 = max(0.0, float(pmin[2]))
                    wz1 = min(cav_h, float(pmax[2]))
                    if wy1 > wy0 + 1e-4 and wz1 > wz0 + 1e-4:
                        bb_solid_blocks.add((round(wy0, 4), round(wy1, 4), round(wz0, 4), round(wz1, 4)))
        for wy0, wy1, wz0, wz1 in sorted(bb_solid_blocks):
            xa_b, xb_b = sorted((_yz_x(x_left_mid, wy0), _yz_x(x_left_mid, wy1)))
            canvas.rect("CAVITY_WALLS", xa_b, y_front_base + wz0, xb_b, y_front_base + wz1)
            block_port_z = [
                (float(b["cz"]) - float(b["r_bore"]), float(b["cz"]) + float(b["r_bore"]))
                for b in bores_bb
                if str(b["axis"]) == "y"
                and float(b["y1"]) > wy0 + 1e-4
                and float(b["y0"]) < wy1 - 1e-4
            ]
            for sz0, sz1 in _subtract_intervals(wz0, wz1, block_port_z):
                _hatch_yz_world_rect(wy0, wy1, sz0, sz1, angle_deg=45.0)

    # Emit unified hollow_post silhouettes (zero false horizontal step seam!) + exact HIDDEN blind bore
    for r_idx, b_list in hollow_full_bounds.items():
        if not b_list or r_idx >= len(centers):
            continue
        x0_p = min(b[0][0] for b in b_list)
        y0_p = min(b[0][1] for b in b_list)
        z0_p = min(b[0][2] for b in b_list)
        x1_p = max(b[1][0] for b in b_list)
        y1_p = max(b[1][1] for b in b_list)
        z1_p = max(b[1][2] for b in b_list)
        cx_c, cy_c = float(centers[r_idx][0]), float(centers[r_idx][1])
        r_b = 0.5 * hollow_d
        cup_zs = hollow_cup_z.get(r_idx) or []
        is_inv_post = r_idx in inverted_indices
        if cup_zs:
            zc0 = min(z[0] for z in cup_zs)
            zc1 = max(z[1] for z in cup_zs)
            z_blind = zc1 if is_inv_post else zc0
        else:
            zc0, zc1, z_blind = z0_p, z1_p, (z1_p if is_inv_post else z0_p)

        if _in_aa_row_y(cy_c):
            canvas.rect("RESONATORS", x0_p, y_front_base + z0_p, x1_p, y_front_base + z1_p)
            if cup_zs:
                canvas.line("HIDDEN", cx_c - r_b, y_front_base + zc0, cx_c - r_b, y_front_base + zc1)
                canvas.line("HIDDEN", cx_c + r_b, y_front_base + zc0, cx_c + r_b, y_front_base + zc1)
                canvas.line("HIDDEN", cx_c - r_b, y_front_base + z_blind, cx_c + r_b, y_front_base + z_blind)
        if r_idx in rep_set:
            xa, xb = sorted((_yz_x(x_left_mid, y0_p), _yz_x(x_left_mid, y1_p)))
            lx_c = _yz_x(x_left_mid, cy_c)
            canvas.rect("RESONATORS", xa, y_front_base + z0_p, xb, y_front_base + z1_p)
            if cup_zs:
                canvas.line("HIDDEN", lx_c - r_b, y_front_base + zc0, lx_c - r_b, y_front_base + zc1)
                canvas.line("HIDDEN", lx_c + r_b, y_front_base + zc0, lx_c + r_b, y_front_base + zc1)
                canvas.line("HIDDEN", lx_c - r_b, y_front_base + z_blind, lx_c + r_b, y_front_base + z_blind)

    if holes_aa or holes_bb:
        _emit_gb_threaded_holes_section(
            canvas,
            holes_aa,
            holes_bb,
            y_front_base=y_front_base,
            x_left_mid=x_left_mid,
        )
    if bores_aa or bores_bb:
        _emit_port_bores_section(
            canvas,
            bores_aa,
            bores_bb,
            y_front_base=y_front_base,
            x_left_mid=x_left_mid,
        )


def _emit_resonator_coordinate_table(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    x0: float,
    y_top: float,
    txt_h: float,
    inverted_indices: set[int],
    threaded_holes: Sequence[dict[str, float | str]],
    walls: dict[str, float],
) -> float:
    """Draw a ruled GB/T Chinese coordinate & height table so arbitrary per-resonator heights L1..LN are crystal clear.

    Returns the bottom Y coordinate of the rendered table.
    """
    if model.filter_kind != "coaxial_cavity":
        return y_top
    meta = model.metadata
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    rls = list(meta.get("rod_lengths_mm") or ())
    n = min(len(centers), len(rls))
    if n == 0:
        return y_top

    layout = str(meta.get("layout", ""))
    is_folded = layout in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")
    rod_d = float(meta.get("rod_diameter_mm", 0.0))
    hat_d = meta.get("top_hat_diameter_mm")
    hat_t = meta.get("top_hat_thickness_mm")
    hollow_d = meta.get("hollow_bore_diameter_mm")
    hollow_dp = meta.get("hollow_bore_depth_mm")
    post_style = str(meta.get("post_style", "straight_rod"))
    if hat_d and hat_t and post_style in ("t_shaped_sir", "stepped_sir", "top_hat_disk"):
        head_spec = f"{_fmt_mm(float(hat_d))}x{_fmt_mm(float(hat_t))}"
    elif post_style == "hollow_post" and hollow_d:
        dp_s = f"x{_fmt_mm(float(hollow_dp))}" if hollow_dp else ""
        head_spec = f"内孔Ø{_fmt_mm(float(hollow_d))}{dp_s}"
    else:
        head_spec = f"D{_fmt_mm(rod_d)}"

    # Map each resonator (x, y) to its opposing threaded hole label
    hole_by_xy: dict[tuple[float, float], str] = {}
    for h in threaded_holes:
        key = (round(float(h["x"]), 2), round(float(h["y"]), 2))
        face_cn = "顶壁" if str(h["face"]) == "top" else "底壁"
        hole_by_xy[key] = f"{face_cn} {_fmt_metric_thread(float(h['d_nom']))}-6H"

    cell_h = max(0.36, 0.72 * txt_h)
    row_h = max(1.05, 2.05 * cell_h)
    coord_hdr = "坐标(X,Y)" if is_folded else "中心X(mm)"
    coord_w = (12.0 * cell_h) if is_folded else (8.5 * cell_h)
    col_specs = [
        ("编号", 5.0 * cell_h),
        ("安装面", 9.5 * cell_h),
        (coord_hdr, coord_w),
        ("杆长L(±0.01)", 10.0 * cell_h),
        ("头部/内孔", 10.5 * cell_h),
        ("对侧调谐螺孔", 11.5 * cell_h),
        ("中心距S(±0.01)", 11.5 * cell_h),
    ]
    total_w = sum(w for _, w in col_specs)

    title_y = y_top + 0.45 * cell_h
    canvas.text(
        "ANNOTATIONS",
        x0,
        title_y,
        0.88 * txt_h,
        "谐振杆及孔位加工坐标明细表 (各杆独立高度 L1..LN, 单位: mm)",
    )

    n_rows = n + 1
    y_bot = y_top - n_rows * row_h

    canvas.rect("OUTLINE", x0, y_bot, x0 + total_w, y_top)
    for r in range(1, n_rows):
        yr = y_top - r * row_h
        canvas.line("DIMENSIONS", x0, yr, x0 + total_w, yr)
    cx_col = x0
    col_centers: list[float] = []
    for idx_c, (hdr, cw) in enumerate(col_specs):
        col_centers.append(cx_col + 0.5 * cw)
        if idx_c > 0:
            canvas.line("DIMENSIONS", cx_col, y_bot, cx_col, y_top)
        canvas.text(
            "ANNOTATIONS",
            cx_col + 0.5 * cw,
            y_top - 0.72 * row_h,
            cell_h,
            hdr,
            h_align="center",
        )
        cx_col += cw

    ix0 = walls.get("ix0", 0.0)
    for i in range(n):
        cx_i, cy_i = float(centers[i][0]), float(centers[i][1])
        rl_i = float(rls[i])
        is_inv = i in inverted_indices
        mount_cn = "顶面(倒置)" if is_inv else "底面(直立)"
        hole_lbl = hole_by_xy.get((round(cx_i, 2), round(cy_i, 2)), "无螺孔")
        if i == 0:
            sp_lbl = f"端距 {abs(cx_i - ix0):.2f}"
        else:
            dist_prev = math.hypot(cx_i - float(centers[i - 1][0]), cy_i - float(centers[i - 1][1]))
            sp_lbl = f"S{i}{i + 1}={dist_prev:.2f}"
        coord_val = f"({cx_i:+.1f},{cy_i:+.1f})" if is_folded else f"{cx_i:+.2f}"
        vals = [
            f"R{i + 1}",
            mount_cn,
            coord_val,
            f"{rl_i:.2f}",
            head_spec,
            hole_lbl,
            sp_lbl,
        ]
        ry = y_top - (i + 1.72) * row_h
        for c_i, val in enumerate(vals):
            canvas.text("ANNOTATIONS", col_centers[c_i], ry, cell_h, val, h_align="center")

    return y_bot


def _emit_non_coax_machining_dimensions(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    y_front_base: float,
    x_left_mid: float,
    port_bores: Sequence[dict[str, float | str]],
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    txt_h: float,
) -> tuple[float, float, float, float]:
    """Emit GB/T overall envelope + cavity/iris/port DIMENSIONS entities for _NON_COAX_3D_CAVITY_KINDS."""
    meta = model.metadata
    ox0, oy0, oz0 = hbox_min
    ox1, oy1, oz1 = hbox_max
    dim_h = max(0.34, 0.72 * txt_h)
    tier1 = max(1.30, 2.8 * dim_h)
    tier2 = tier1 + max(1.30, 2.7 * dim_h)
    top_y = y_front_base + oz1
    bot_y = y_front_base + oz0
    bx_outer_l = _yz_x(x_left_mid, oy1)
    bx_outer_r = _yz_x(x_left_mid, oy0)

    # 1. Overall X, Z (Front XZ) and Y (Left YZ) envelope linear dimensions
    if meta.get("inner_x_min_mm") is not None and meta.get("inner_x_max_mm") is not None:
        ix0_nc = float(meta["inner_x_min_mm"])
        ix1_nc = float(meta["inner_x_max_mm"])
        if ox0 + 1e-4 < ix0_nc < ix1_nc < ox1 - 1e-4:
            canvas.dim_horizontal(ix0_nc, ix1_nc, top_y, top_y + tier1, _fmt_mm(ix1_nc - ix0_nc), txt_h=dim_h)
    canvas.dim_horizontal(ox0, ox1, top_y, top_y + tier2, _fmt_mm(ox1 - ox0), txt_h=dim_h)

    if model.filter_kind == "waveguide_circular":
        r_in_wg = float(meta.get("radius_mm", 0.0))
        if r_in_wg > 1e-4:
            canvas.dim_vertical(
                y_front_base - r_in_wg,
                y_front_base + r_in_wg,
                ox1,
                ox1 + tier1,
                f"Ø{_fmt_mm(2.0 * r_in_wg)}",
                txt_h=dim_h,
            )
    else:
        inner_h = float(
            meta.get("b_mm")
            if model.filter_kind == "waveguide_iris"
            else meta.get("cavity_height_mm", 0.0)
        )
        if 1e-4 < inner_h < (oz1 - oz0) - 1e-4:
            canvas.dim_vertical(
                y_front_base + 0.0,
                y_front_base + inner_h,
                ox1,
                ox1 + tier1,
                _fmt_mm(inner_h),
                txt_h=dim_h,
            )
    canvas.dim_vertical(bot_y, top_y, ox1, ox1 + tier2, _fmt_mm(oz1 - oz0), txt_h=dim_h)

    # 2. Inner cavity / waveguide aperture / bus width in YZ Left View
    x_bb_max = bx_outer_r
    if model.filter_kind == "waveguide_iris":
        a_wg = float(meta.get("a_mm", 0.0))
        if a_wg > 1e-4 and str(meta.get("layout", "")) != "u_folded":
            canvas.dim_horizontal(
                _yz_x(x_left_mid, 0.5 * a_wg),
                _yz_x(x_left_mid, -0.5 * a_wg),
                top_y,
                top_y + tier1,
                _fmt_mm(a_wg),
                txt_h=dim_h,
            )
    elif model.filter_kind == "waveguide_circular":
        r_in_wg = float(meta.get("radius_mm", 0.0))
        if r_in_wg > 1e-4:
            canvas.dim_horizontal(
                _yz_x(x_left_mid, r_in_wg),
                _yz_x(x_left_mid, -r_in_wg),
                top_y,
                top_y + tier1,
                f"Ø{_fmt_mm(2.0 * r_in_wg)}",
                txt_h=dim_h,
            )
    elif model.filter_kind == "dielectric_resonator":
        cw_dr = float(meta.get("cavity_width_mm", 0.0))
        if cw_dr > 1e-4 and str(meta.get("layout", "")) != "u_folded":
            canvas.dim_horizontal(
                _yz_x(x_left_mid, 0.5 * cw_dr),
                _yz_x(x_left_mid, -0.5 * cw_dr),
                top_y,
                top_y + tier1,
                _fmt_mm(cw_dr),
                txt_h=dim_h,
            )
    elif model.filter_kind == "bandstop_notch":
        bw_bs = float(meta.get("bus_width_mm", 0.0))
        if bw_bs > 1e-4:
            canvas.dim_horizontal(
                _yz_x(x_left_mid, 0.5 * bw_bs),
                _yz_x(x_left_mid, -0.5 * bw_bs),
                top_y,
                top_y + tier1,
                _fmt_mm(bw_bs),
                txt_h=dim_h,
            )
    canvas.dim_horizontal(bx_outer_l, bx_outer_r, top_y, top_y + tier2, _fmt_mm(oy1 - oy0), txt_h=dim_h)

    # 3. Port bore / waveport callout leader on left of Front View
    x_port_bores = [b for b in port_bores if str(b.get("axis", "")) == "x"]
    if model.filter_kind in _NON_COAX_COAXIAL_PORT_KINDS and x_port_bores:
        b0 = x_port_bores[0]
        pz = float(b0["cz"])
        d_b = float(b0["d_bore"])
        r_b = float(b0["r_bore"])
        if pz > 1e-4:
            canvas.dim_vertical(y_front_base + 0.0, y_front_base + pz, ox0, ox0 - tier1, _fmt_mm(pz), txt_h=dim_h)
        canvas.leader(
            float(b0["x0"]),
            y_front_base + pz + r_b,
            ox0 - tier2 - 1.5 * dim_h,
            top_y - 0.35 * dim_h,
            f"{len(x_port_bores)}x Ø{_fmt_mm(d_b)} 端口馈通孔",
            txt_h=dim_h,
        )
    elif model.filter_kind == "waveguide_iris":
        a_wg = float(meta.get("a_mm", 0.0))
        b_wg = float(meta.get("b_mm", 0.0))
        if a_wg > 1e-4 and b_wg > 1e-4:
            canvas.leader(
                ox0,
                y_front_base + 0.5 * b_wg,
                ox0 - tier1 - 1.2 * dim_h,
                top_y - 0.35 * dim_h,
                f"波导口 {_fmt_mm(a_wg)}x{_fmt_mm(b_wg)}",
                txt_h=dim_h,
            )
    elif model.filter_kind == "waveguide_circular":
        r_in_wg = float(meta.get("radius_mm", 0.0))
        if r_in_wg > 1e-4:
            canvas.leader(
                ox0,
                y_front_base + r_in_wg,
                ox0 - tier1 - 1.2 * dim_h,
                top_y - 0.35 * dim_h,
                f"圆波导口 Ø{_fmt_mm(2.0 * r_in_wg)}",
                txt_h=dim_h,
            )

    # 4. Iris / cavity feature summary note beneath YZ Left View
    iris_note = ""
    if model.filter_kind in ("waveguide_iris", "dielectric_resonator", "bandstop_notch"):
        iws = [float(v) for v in (meta.get("iris_widths_mm") or ()) if float(v) > 1e-4]
        if iws:
            iris_note = f"耦合窗宽 W={ '/'.join(_fmt_mm(v) for v in iws[:5]) } mm"
    elif model.filter_kind == "waveguide_circular":
        ids = [float(v) for v in (meta.get("iris_diameters_mm") or ()) if float(v) > 1e-4]
        if ids:
            iris_note = f"膜片孔径 Ø={ '/'.join(_fmt_mm(v) for v in ids[:5]) } mm"
    elif model.filter_kind == "diplexer_manifold":
        iris_note = f"双通道阶数 N_lo={meta.get('low_order', '')} / N_hi={meta.get('high_order', '')}"
    y_bb_note = bot_y - 1.85 * dim_h
    if iris_note:
        x_note_max = canvas.text("DIMENSIONS", bx_outer_l, y_bb_note, dim_h, iris_note, h_align="left")
        x_bb_max = max(x_bb_max, x_note_max)

    # 5. Inter-cavity center pitch / cavity length linear dimension below XY Plan View
    raw_xs: list[float] = []
    if isinstance(meta.get("cavity_x_centers_mm"), (list, tuple)):
        raw_xs = [float(v) for v in meta["cavity_x_centers_mm"]]
    elif isinstance(meta.get("cavity_centers_x_mm"), (list, tuple)):
        raw_xs = [float(v) for v in meta["cavity_centers_x_mm"]]
    elif isinstance(meta.get("cavity_centers_xy_mm"), (list, tuple)):
        raw_xs = [float(c[0]) for c in meta["cavity_centers_xy_mm"] if isinstance(c, (list, tuple)) and len(c) >= 2]
    xs_unique = sorted({round(v, 4) for v in raw_xs})
    low_y_plan = oy0 - 1.4 * txt_h
    if len(xs_unique) >= 2:
        y_dim_p = oy0 - tier1
        canvas.dim_horizontal(
            xs_unique[0],
            xs_unique[1],
            oy0,
            y_dim_p,
            _fmt_mm(xs_unique[1] - xs_unique[0]),
            txt_h=dim_h,
            text_above=False,
        )
        low_y_plan = y_dim_p - 1.85 * dim_h

    y_front_title_max = min(bot_y - 2.6 * txt_h, y_bb_note - 1.85 * txt_h)
    return low_y_plan, y_front_title_max, x_bb_max, oy0 - 1.4 * txt_h


def _emit_machining_dimensions(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    y_front_base: float,
    x_left_mid: float,
    y_cc_shift: float,
    y_dd_shift: float | None,
    y_cut_a: float,
    x_cut_b: float,
    inverted_indices: set[int],
    threaded_holes: Sequence[dict[str, float | str]],
    port_bores: Sequence[dict[str, float | str]],
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    walls: dict[str, float],
    txt_h: float,
) -> tuple[float, float, float, float]:
    """Emit collision-free GB/T 4458.4 mechanical dimensions, A-A / B-B / C-C / D-D cut symbols, and leaders.

    Returns ``(low_y_after_dims, y_front_title_max, x_bb_max, y_bb_cut_bot)``.
    """
    if model.filter_kind != "coaxial_cavity":
        if model.filter_kind in _NON_COAX_3D_CAVITY_KINDS:
            return _emit_non_coax_machining_dimensions(
                canvas,
                model,
                y_front_base=y_front_base,
                x_left_mid=x_left_mid,
                port_bores=port_bores,
                hbox_min=hbox_min,
                hbox_max=hbox_max,
                txt_h=txt_h,
            )
        return (
            hbox_min[1] - 2.0 * txt_h,
            y_front_base + hbox_min[2] - 2.0 * txt_h,
            x_left_mid + 0.5 * (hbox_max[1] - hbox_min[1]) + 4.0,
            hbox_min[1] - 2.0 * txt_h,
        )

    meta = model.metadata
    ox0, oy0, oz0 = hbox_min
    ox1, oy1, oz1 = hbox_max
    cav_h = walls["cav_h"]
    ix0, ix1 = walls["ix0"], walls["ix1"]
    iy0, iy1 = walls["iy0"], walls["iy1"]
    t_x_in, t_x_out = walls["t_x_in"], walls["t_x_out"]
    t_y_neg, t_y_pos = walls["t_y_neg"], walls["t_y_pos"]
    t_z_bot, t_z_top = walls["t_z_bot"], walls["t_z_top"]
    layout = str(meta.get("layout", ""))
    is_folded = layout in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")

    dim_h = max(0.34, 0.72 * txt_h)
    tier1 = max(1.30, 2.8 * dim_h)
    tier2 = tier1 + max(1.30, 2.7 * dim_h)
    top_y = y_front_base + oz1
    bot_y = y_front_base + oz0

    # --- 1. A-A Front Section (XZ) Dimensions ---
    canvas.dim_horizontal(
        ox0, ix0, top_y, top_y + tier1, _fmt_mm(t_x_in), txt_h=dim_h, outside_text_side="left", shared_side="right"
    )
    canvas.dim_horizontal(ix0, ix1, top_y, top_y + tier1, _fmt_mm(ix1 - ix0), txt_h=dim_h)
    canvas.dim_horizontal(
        ix1, ox1, top_y, top_y + tier1, _fmt_mm(t_x_out), txt_h=dim_h, outside_text_side="right", shared_side="left"
    )
    canvas.dim_horizontal(ox0, ox1, top_y, top_y + tier2, _fmt_mm(ox1 - ox0), txt_h=dim_h)

    rx1 = ox1 + tier1
    rx2 = ox1 + tier2
    canvas.dim_vertical(bot_y, y_front_base + 0.0, ox1, rx1, _fmt_mm(t_z_bot), txt_h=dim_h)
    canvas.dim_vertical(y_front_base + 0.0, y_front_base + cav_h, ox1, rx1, _fmt_mm(cav_h), txt_h=dim_h)
    canvas.dim_vertical(y_front_base + cav_h, top_y, ox1, rx1, _fmt_mm(t_z_top), txt_h=dim_h)
    canvas.dim_vertical(bot_y, top_y, ox1, rx2, _fmt_mm(oz1 - oz0), txt_h=dim_h)

    # Left vertical port height & port bore leader (all 3 port faces: end_wall X, side_wall Y, bottom_floor Z!)
    x_port_bores = [b for b in port_bores if str(b["axis"]) == "x"]
    y_port_bores = [b for b in port_bores if str(b["axis"]) == "y"]
    z_port_bores = [b for b in port_bores if str(b["axis"]) == "z"]
    if x_port_bores:
        b0 = x_port_bores[0]
        pz = float(b0["cz"])
        d_b = float(b0["d_bore"])
        r_b = float(b0["r_bore"])
        canvas.dim_vertical(y_front_base + 0.0, y_front_base + pz, ox0, ox0 - tier1, _fmt_mm(pz), txt_h=dim_h)
        # Route port leader UP-LEFT well above the vertical pz numeral -> zero stem/text crossing!
        canvas.leader(
            float(b0["x0"]),
            y_front_base + pz + r_b,
            ox0 - tier2 - 1.5 * dim_h,
            y_front_base + cav_h + 0.45 * t_z_top,
            f"{len(x_port_bores)}x Ø{_fmt_mm(d_b)} 端壁馈通通孔",
            txt_h=dim_h,
        )
    elif y_port_bores:
        b0 = y_port_bores[0]
        pz = float(b0["cz"])
        canvas.dim_vertical(y_front_base + 0.0, y_front_base + pz, ox0, ox0 - tier1, _fmt_mm(pz), txt_h=dim_h)
    elif z_port_bores:
        b0 = z_port_bores[0]
        d_b = float(b0["d_bore"])
        r_b = float(b0["r_bore"])
        canvas.leader(
            float(b0["cx"]) - r_b,
            y_front_base + float(b0["z0"]),
            ox0 - tier1 - 1.4 * dim_h,
            bot_y - 1.4 * dim_h,
            f"{len(z_port_bores)}x Ø{_fmt_mm(d_b)} 底壁馈通通孔",
            txt_h=dim_h,
        )

    # Top-wall threaded hole leader — strictly above Tier-2 overall length numeral & clear of centered '50'!
    top_holes = [h for h in threaded_holes if str(h["face"]) == "top"]
    bot_holes = [h for h in threaded_holes if str(h["face"]) == "bottom"]
    if top_holes:
        # Pick a right-of-center top hole (or route up-left when all top holes sit left of center, e.g. N=2)
        # so the slanted stem NEVER crosses the centered Tier-2 overall-length numeral!
        top_aa = [h for h in top_holes if (not is_folded) or abs(float(h["y"]) - y_cut_a) <= 0.55 * walls["cav_w"]]
        cand = sorted(top_aa or top_holes, key=lambda hh: float(hh["x"]))
        mid_x = 0.5 * (ox0 + ox1)
        ov_w = dim_h * _display_char_units(_fmt_mm(ox1 - ox0))
        right_cand = [hh for hh in cand if float(hh["x"]) >= mid_x - 1e-3]
        elbow_y_top = top_y + tier2 + 2.15 * dim_h
        if right_cand:
            h_pick = right_cand[-2] if len(right_cand) >= 2 else right_cand[0]
            tip_x_top = float(h_pick["x"]) + float(h_pick["r_major"])
            elbow_x_top = max(float(h_pick["x"]) + max(0.9, 1.6 * dim_h), mid_x + 0.65 * ov_w + 1.2 * dim_h)
        else:
            h_pick = cand[0]
            tip_x_top = float(h_pick["x"]) - float(h_pick["r_major"])
            elbow_x_top = min(float(h_pick["x"]) - max(0.9, 1.6 * dim_h), mid_x - 0.65 * ov_w - 1.2 * dim_h)
        canvas.leader(
            tip_x_top,
            top_y,
            elbow_x_top,
            elbow_y_top,
            _format_hole_group_label(top_holes, "顶壁"),
            txt_h=dim_h,
        )

    # Resonator tags R1..RN cleanly beneath A-A bottom wall & centerline tails (row 1),
    # and bottom-wall threaded hole leader strictly below R-tags (row 2) — ZERO collision!
    centers = list(meta.get("cavity_centers_xy_mm") or ())
    tag_h = max(0.28, 0.72 * dim_h)
    cl_tail = max(0.32, 0.08 * (oz1 - oz0))
    y_tag_row = bot_y - cl_tail - 1.35 * tag_h
    if centers and not is_folded:
        for i_c, (cx_c, _cy_c) in enumerate(centers):
            canvas.text("ANNOTATIONS", float(cx_c), y_tag_row, tag_h, f"R{i_c + 1}", h_align="center")
    elif centers and is_folded:
        for i_c, (cx_c, cy_c) in enumerate(centers):
            if abs(float(cy_c) - y_cut_a) <= 0.55 * walls["cav_w"]:
                canvas.text("ANNOTATIONS", float(cx_c), y_tag_row, tag_h, f"R{i_c + 1}", h_align="center")

    y_below_aa_items = y_tag_row - 0.6 * dim_h
    if bot_holes:
        bot_aa = [h for h in bot_holes if (not is_folded) or abs(float(h["y"]) - y_cut_a) <= 0.55 * walls["cav_w"]]
        h_pick = max(bot_aa or bot_holes, key=lambda hh: float(hh["x"]))
        y_bot_leader = y_tag_row - 2.35 * dim_h
        canvas.leader(
            float(h_pick["x"]) + float(h_pick["r_major"]),
            bot_y,
            float(h_pick["x"]) + max(1.4, 2.2 * dim_h),
            y_bot_leader,
            _format_hole_group_label(bot_holes, "底壁"),
            txt_h=dim_h,
        )
        y_below_aa_items = y_bot_leader - 0.8 * dim_h

    # --- 2. B-B Left Section (YZ, First-Angle: +Y rear on left, -Y front on right) Dimensions ---
    ly_top = y_front_base + oz1
    bx_outer_l = _yz_x(x_left_mid, oy1)
    bx_inner_l = _yz_x(x_left_mid, iy1)
    bx_inner_r = _yz_x(x_left_mid, iy0)
    bx_outer_r = _yz_x(x_left_mid, oy0)

    canvas.dim_horizontal(
        bx_outer_l,
        bx_inner_l,
        ly_top,
        ly_top + tier1,
        _fmt_mm(t_y_pos),
        txt_h=dim_h,
        outside_text_side="left",
        shared_side="right",
    )
    canvas.dim_horizontal(
        bx_inner_l,
        bx_inner_r,
        ly_top,
        ly_top + tier1,
        _fmt_mm(iy1 - iy0),
        txt_h=dim_h,
        outside_text_side="center",
    )
    x_bb_right_dim = canvas.dim_horizontal(
        bx_inner_r,
        bx_outer_r,
        ly_top,
        ly_top + tier1,
        _fmt_mm(t_y_neg),
        txt_h=dim_h,
        outside_text_side="right",
        shared_side="left",
    )
    canvas.dim_horizontal(
        bx_outer_l,
        bx_outer_r,
        ly_top,
        ly_top + tier2,
        _fmt_mm(oy1 - oy0),
        txt_h=dim_h,
    )

    # Clean post-section summary directly beneath B-B (strictly below SPLIT_LINE & Z-port centerline overhang!)
    x_bb_max = max(bx_outer_r, x_bb_right_dim)
    split_ext_bb = min(max(0.65, 0.14 * (oz1 - oz0)), 2.00 * dim_h)
    z_port_ext_bb = max(0.45, 0.32 * t_z_bot) if z_port_bores else 0.0
    bb_bot_tail = max(split_ext_bb, z_port_ext_bb, cl_tail)

    # Route side_wall port bore leader cleanly:
    # - When sliced by B-B (e.g., u_folded side_wall without split C-C/D-D conflict), lead from B-B outer wall face;
    # - Otherwise (inline side_wall not sliced by B-B, or split C-C/D-D occupying B-B right), lead from C-C outer port mouth!
    y_bores_in_bb = [b for b in y_port_bores if float(b["x0"]) - 1e-3 <= x_cut_b <= float(b["x1"]) + 1e-3]
    if y_port_bores:
        b0 = y_port_bores[0]
        d_b = float(b0["d_bore"])
        r_b = float(b0["r_bore"])
        if y_bores_in_bb and y_dd_shift is None:
            b_right = next((b for b in y_bores_in_bb if str(b["wall_side"]) == "-y"), None)
            if b_right is not None:
                x_pl_max = canvas.leader(
                    bx_outer_r,
                    y_front_base + float(b_right["cz"]) + r_b,
                    bx_outer_r + max(1.6, 2.5 * dim_h),
                    y_front_base + cav_h + 0.35 * t_z_top,
                    f"{len(y_port_bores)}x Ø{_fmt_mm(d_b)} 侧壁馈通通孔",
                    txt_h=dim_h,
                )
                x_bb_max = max(x_bb_max, x_pl_max)
            else:
                x_pl_max = canvas.leader(
                    bx_outer_l,
                    y_front_base + float(y_bores_in_bb[0]["cz"]) + r_b,
                    bx_outer_l + max(1.2, 1.8 * dim_h),
                    ly_top + tier2 + 2.15 * dim_h,
                    f"{len(y_port_bores)}x Ø{_fmt_mm(d_b)} 侧壁馈通通孔",
                    txt_h=dim_h,
                )
                x_bb_max = max(x_bb_max, x_pl_max)
        else:
            # Lead cleanly down-left (or up-left) from outer port mouth in C-C / Top View -> zero wall/text crossing!
            b_cc = min(y_port_bores, key=lambda bb: float(bb["cx"]))
            y_mouth = (oy0 if str(b_cc["wall_side"]) == "-y" else oy1) + y_cc_shift
            if str(b_cc["wall_side"]) == "-y":
                elbow_y_cc = oy0 + y_cc_shift - max(1.6, 2.6 * dim_h)
            else:
                elbow_y_cc = oy1 + y_cc_shift + max(1.6, 2.6 * dim_h)
            canvas.leader(
                float(b_cc["cx"]) - r_b,
                y_mouth,
                ox0 - max(1.6, 2.5 * dim_h),
                elbow_y_cc,
                f"{len(y_port_bores)}x Ø{_fmt_mm(d_b)} 侧壁馈通通孔",
                txt_h=dim_h,
            )

    hat_d = meta.get("top_hat_diameter_mm")
    hat_t = meta.get("top_hat_thickness_mm")
    rod_d = meta.get("rod_diameter_mm")
    y_bb_note = bot_y - bb_bot_tail - 1.65 * dim_h
    if rod_d is not None:
        if hat_d and hat_t and str(meta.get("post_style", "")) in ("t_shaped_sir", "stepped_sir", "top_hat_disk"):
            sec_note = f"杆宽 {_fmt_mm(float(rod_d))} / T头 {_fmt_mm(float(hat_d))}x{_fmt_mm(float(hat_t))}"
        elif str(meta.get("post_style", "")) == "hollow_post" and meta.get("hollow_bore_diameter_mm"):
            sec_note = (
                f"杆径 {_fmt_mm(float(rod_d))} / 空心孔 Ø{_fmt_mm(float(meta['hollow_bore_diameter_mm']))}"
            )
        else:
            sec_note = f"谐振杆径 {_fmt_mm(float(rod_d))}"
        x_note_max = canvas.text("DIMENSIONS", bx_outer_l, y_bb_note, dim_h, sec_note, h_align="left")
        x_bb_max = max(x_bb_max, x_note_max)

    y_front_title_max = min(y_below_aa_items - 1.45 * txt_h, y_bb_note - 1.85 * txt_h, bot_y - bb_bot_tail - 4.8 * dim_h)

    # --- 3. Section Cut Symbols A-A, B-B, and (when split) C-C / D-D ---
    cut_len = max(0.85, 2.0 * dim_h)
    arr_cut = max(0.30, 0.90 * dim_h)

    # C-C / D-D horizontal section cut indicators on open RIGHT side of B-B (GB/T 4458.6 — always emitted when split!)
    if y_dd_shift is not None:
        x_cd0 = bx_outer_r + 0.55 * cut_len
        x_cd1 = x_cd0 + 0.78 * cut_len
        x_cd_mid = 0.5 * (x_cd0 + x_cd1)
        y_c_cut = y_front_base + 0.25 * cav_h
        y_d_cut = y_front_base + 0.78 * cav_h
        # C-C looks downward (-Z) at bottom upright posts
        canvas.line("OUTLINE", x_cd0, y_c_cut, x_cd1, y_c_cut)
        canvas.line("OUTLINE", x_cd0, y_c_cut + 0.06, x_cd1, y_c_cut + 0.06)
        canvas.line("OUTLINE", x_cd_mid, y_c_cut, x_cd_mid, y_c_cut - 0.85 * cut_len)
        canvas.arrow("OUTLINE", x_cd_mid, y_c_cut - 0.85 * cut_len, 0.0, -1.0, arr_cut)
        x_c_max = canvas.text(
            "ANNOTATIONS", x_cd1 + 0.45 * dim_h, y_c_cut - 0.85 * cut_len - 0.25 * txt_h, txt_h, "C", h_align="left"
        )
        # D-D looks upward (+Z) at top inverted posts
        canvas.line("OUTLINE", x_cd0, y_d_cut, x_cd1, y_d_cut)
        canvas.line("OUTLINE", x_cd0, y_d_cut + 0.06, x_cd1, y_d_cut + 0.06)
        canvas.line("OUTLINE", x_cd_mid, y_d_cut, x_cd_mid, y_d_cut + 0.85 * cut_len)
        canvas.arrow("OUTLINE", x_cd_mid, y_d_cut + 0.85 * cut_len, 0.0, 1.0, arr_cut)
        x_d_max = canvas.text(
            "ANNOTATIONS", x_cd1 + 0.45 * dim_h, y_d_cut + 0.85 * cut_len - 0.25 * txt_h, txt_h, "D", h_align="left"
        )
        x_bb_max = max(x_bb_max, x_c_max, x_d_max)

    # Offset A-A cut bars strictly OUTSIDE end_wall port centerline extensions!
    x_port_ext = max(0.50, 0.40 * max(t_x_in, t_x_out)) if x_port_bores else 0.0
    y_a_line = y_cut_a + y_cc_shift
    for sx_end, sgn_x in (
        (ox0 - x_port_ext - 0.85 * cut_len, -1.0),
        (ox1 + x_port_ext + 0.85 * cut_len, 1.0),
    ):
        canvas.line("OUTLINE", sx_end - 0.42 * cut_len, y_a_line, sx_end + 0.42 * cut_len, y_a_line)
        canvas.line("OUTLINE", sx_end - 0.42 * cut_len, y_a_line + 0.06, sx_end + 0.42 * cut_len, y_a_line + 0.06)
        canvas.line("OUTLINE", sx_end, y_a_line, sx_end, y_a_line + cut_len)
        canvas.arrow("OUTLINE", sx_end, y_a_line + cut_len, 0.0, 1.0, arr_cut)
        canvas.text(
            "ANNOTATIONS",
            sx_end + sgn_x * 0.65 * dim_h,
            y_a_line + cut_len + 0.18 * dim_h,
            1.02 * txt_h,
            "A",
            h_align="center",
        )

    # Account for vertical side_wall port centerline overhang above oy1 / below oy0 so R-tags NEVER get pierced!
    y_port_ext = max(0.35, 0.35 * max(t_y_neg, t_y_pos)) if y_port_bores else 0.0
    tag_clear_top = (y_port_ext + 0.55 * tag_h) if y_port_bores else (0.35 * tag_h)
    tag_clear_bot = (y_port_ext + 1.55 * tag_h) if y_port_bores else (1.35 * tag_h)

    # Tag resonators cleanly above C-C (upright) & D-D (inverted) — handles BOTH inline and U-folded reversed_post!
    if centers and not is_folded:
        for i_c, (cx_c, _cy_c) in enumerate(centers):
            is_inv = i_c in inverted_indices
            y_v = y_dd_shift if (y_dd_shift is not None and is_inv) else y_cc_shift
            canvas.text(
                "ANNOTATIONS", float(cx_c), oy1 + y_v + tag_clear_top, tag_h, f"R{i_c + 1}", h_align="center"
            )
    elif centers and is_folded:
        for i_c, (cx_c, cy_c) in enumerate(centers):
            is_inv = i_c in inverted_indices
            y_v = y_dd_shift if (y_dd_shift is not None and is_inv) else y_cc_shift
            if float(cy_c) >= 0.0:
                canvas.text(
                    "ANNOTATIONS", float(cx_c), oy1 + y_v + tag_clear_top, tag_h, f"R{i_c + 1}", h_align="center"
                )
            else:
                canvas.text(
                    "ANNOTATIONS", float(cx_c), oy0 + y_v - tag_clear_bot, tag_h, f"R{i_c + 1}", h_align="center"
                )

    # B-B vertical cutting-plane symbol on C-C / Top View at x_cut_b (strictly clear of R-tags & side_wall port CLs!)
    y_b_top0 = oy1 + y_cc_shift + tag_clear_top + 1.85 * tag_h
    y_b_top1 = y_b_top0 + 0.78 * cut_len
    y_b_bot_start = oy0 + y_cc_shift - (
        (tag_clear_bot + 0.85 * tag_h) if is_folded else max(y_port_ext + 0.45 * cut_len, 0.55 * cut_len)
    )
    y_b_bot_end = y_b_bot_start - 0.78 * cut_len
    for yb0, yb1, yb_mid in (
        (y_b_top0, y_b_top1, 0.5 * (y_b_top0 + y_b_top1)),
        (y_b_bot_end, y_b_bot_start, 0.5 * (y_b_bot_end + y_b_bot_start)),
    ):
        canvas.line("OUTLINE", x_cut_b, yb0, x_cut_b, yb1)
        canvas.line("OUTLINE", x_cut_b + 0.06, yb0, x_cut_b + 0.06, yb1)
        canvas.line("OUTLINE", x_cut_b, yb_mid, x_cut_b + cut_len, yb_mid)
        canvas.arrow("OUTLINE", x_cut_b + cut_len, yb_mid, 1.0, 0.0, arr_cut)
        canvas.text(
            "ANNOTATIONS",
            x_cut_b + cut_len + 0.55 * dim_h,
            yb_mid - 0.42 * txt_h,
            1.02 * txt_h,
            "B",
            h_align="left",
        )

    # Lowest Y of plan view(s) + clean left end-wall clearance & first pitch below the lowest plan view
    low_y_plan = oy0 + (y_dd_shift if y_dd_shift is not None else y_cc_shift)
    if y_dd_shift is None:
        low_y_plan = min(low_y_plan, y_b_bot_end - 0.35 * dim_h)
    elif is_folded:
        low_y_plan = min(low_y_plan, oy0 + y_dd_shift - tag_clear_bot - 0.35 * dim_h)

    xs_unique = sorted({round(float(cx), 4) for cx, _cy in centers})
    if len(xs_unique) >= 2 and not is_folded:
        y_dim_p = low_y_plan - tier1
        canvas.dim_horizontal(
            ix0,
            xs_unique[0],
            oy0 + (y_dd_shift if y_dd_shift is not None else y_cc_shift),
            y_dim_p,
            _fmt_mm(xs_unique[0] - ix0),
            txt_h=dim_h,
            text_above=False,
            outside_text_side="left",
            shared_side="right",
        )
        canvas.dim_horizontal(
            xs_unique[0],
            xs_unique[1],
            oy0 + (y_dd_shift if y_dd_shift is not None else y_cc_shift),
            y_dim_p,
            _fmt_mm(xs_unique[1] - xs_unique[0]),
            txt_h=dim_h,
            text_above=False,
            outside_text_side="right",
            shared_side="left",
        )
        return y_dim_p - 1.75 * dim_h, y_front_title_max, x_bb_max, y_b_bot_end

    return low_y_plan - 1.25 * txt_h, y_front_title_max, x_bb_max, y_b_bot_end


def _emit_assembly_reference_panel(
    canvas: _DxfCanvas,
    model: Filter3DModel,
    *,
    x_ref_start: float,
    y_front_base: float,
    hbox_min: tuple[float, float, float],
    hbox_max: tuple[float, float, float],
    txt_h: float,
) -> None:
    """Emit side-by-side Assembly Reference Schematic strictly on ASSEMBLY_REF layer (including frame!)."""
    if model.filter_kind != "coaxial_cavity":
        return

    bmin, bmax = model.bounding_box_mm
    ox0, oy0, oz0 = hbox_min
    ox1, oy1, oz1 = hbox_max
    span_x_full = max(1.0, float(bmax[0] - bmin[0]))
    span_y_full = max(1.0, float(bmax[1] - bmin[1]))
    span_z_full = max(1.0, float(bmax[2] - bmin[2]))
    x_shift_xz = x_ref_start - float(bmin[0])
    ref_gap = max(2.8, 0.48 * span_y_full)
    # First-Angle YZ midpoint for assembly reference: [x_left_ref_mid - bmax[1], x_left_ref_mid - bmin[1]]
    x_left_ref_mid = x_shift_xz + float(bmax[0]) + ref_gap + float(bmax[1])

    pad = max(1.6, 2.5 * txt_h)
    frame_x0 = x_ref_start - pad
    frame_x1 = _yz_x(x_left_ref_mid, float(bmin[1])) + pad
    # Ensure frame encloses the header & footer text completely
    hdr_txt = "装配参考示意图 (含调谐螺钉/螺母及馈通组件, 加工可关闭 ASSEMBLY_REF 图层)"
    ftr_txt = f"总装包络(含外购螺钉/螺母): X={span_x_full:.2f} x Y={span_y_full:.2f} x Z={span_z_full:.2f} mm"
    min_frame_w = max(
        0.90 * txt_h * _display_char_units(hdr_txt),
        0.78 * txt_h * _display_char_units(ftr_txt),
    ) + 1.2 * pad
    frame_x1 = max(frame_x1, frame_x0 + min_frame_w)
    frame_y0 = y_front_base + min(oz0, float(bmin[2])) - 3.4 * txt_h
    frame_y1 = y_front_base + max(oz1, float(bmax[2])) + 3.4 * txt_h

    # Frame strictly on ASSEMBLY_REF layer so turning ASSEMBLY_REF off hides EVERYTHING in this panel!
    canvas.rect("ASSEMBLY_REF", frame_x0, frame_y0, frame_x1, frame_y1)
    canvas.rect("ASSEMBLY_REF", x_shift_xz + ox0, y_front_base + oz0, x_shift_xz + ox1, y_front_base + oz1)
    bx_l, bx_r = sorted((_yz_x(x_left_ref_mid, oy0), _yz_x(x_left_ref_mid, oy1)))
    canvas.rect("ASSEMBLY_REF", bx_l, y_front_base + oz0, bx_r, y_front_base + oz1)

    is_folded = str(model.metadata.get("layout", "")) in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet")
    is_hollow_ref = model.metadata.get("post_style") == "hollow_post"
    hollow_ref_bounds: dict[int, list[tuple[tuple[float, float, float], tuple[float, float, float]]]] = {}
    for part in model.parts:
        cat = part.category
        pid = part.id
        if cat == "resonator":
            r_idx = _part_resonator_index(pid)
            if is_hollow_ref and r_idx is not None:
                for prim in part.primitives:
                    hollow_ref_bounds.setdefault(r_idx, []).append(prim.bounds_mm)
                continue
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
            if is_folded or pid in ("resonator_1", "resonator_2") or pid.startswith(
                ("resonator_1_", "resonator_2_", "port1_tap_arm")
            ):
                for prim in part.primitives:
                    _project_primitive_yz(
                        canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                    )
        elif cat in ("iris_wall", "tuning_screw"):
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
                _project_primitive_yz(
                    canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                )
        elif cat == "housing" and "loop_bracket" in pid.lower():
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
                if is_folded or pid.startswith("port1"):
                    _project_primitive_yz(
                        canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                    )
        elif cat == "port":
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
            if is_folded or pid.startswith("port1"):
                for prim in part.primitives:
                    _project_primitive_yz(
                        canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                    )
        elif pid.lower().startswith("top_load_ceramic_") or str(part.material).lower() == "top_load_ceramic":
            for prim in part.primitives:
                _project_primitive_xz(
                    canvas, "ASSEMBLY_REF", prim, y_front_base, x_shift=x_shift_xz, show_bore_hidden=False
                )
            if is_folded or pid.lower().endswith(("_1", "_2")):
                for prim in part.primitives:
                    _project_primitive_yz(
                        canvas, "ASSEMBLY_REF", prim, x_left_ref_mid, y_front_base, show_bore_hidden=False
                    )

    for r_idx, b_list in hollow_ref_bounds.items():
        x0_p = min(b[0][0] for b in b_list)
        y0_p = min(b[0][1] for b in b_list)
        z0_p = min(b[0][2] for b in b_list)
        x1_p = max(b[1][0] for b in b_list)
        y1_p = max(b[1][1] for b in b_list)
        z1_p = max(b[1][2] for b in b_list)
        canvas.rect("ASSEMBLY_REF", x_shift_xz + x0_p, y_front_base + z0_p, x_shift_xz + x1_p, y_front_base + z1_p)
        if is_folded or r_idx in (0, 1):
            xa, xb = sorted((_yz_x(x_left_ref_mid, y0_p), _yz_x(x_left_ref_mid, y1_p)))
            canvas.rect("ASSEMBLY_REF", xa, y_front_base + z0_p, xb, y_front_base + z1_p)

    canvas.text("ASSEMBLY_REF", frame_x0 + 0.5 * pad, frame_y1 - 1.75 * txt_h, 0.90 * txt_h, hdr_txt)
    canvas.text("ASSEMBLY_REF", frame_x0 + 0.5 * pad, frame_y0 + 0.65 * txt_h, 0.78 * txt_h, ftr_txt)


def export_dxf_string(
    model: Filter3DModel,
    *,
    three_view: bool = True,
    include_assembly_ref: bool = True,
) -> str:
    """Export strict AutoCAD R12 (AC1009, mm) GB/T machining drawing with optional assembly reference."""
    if not isinstance(model, Filter3DModel) or not model.parts:
        raise ValueError("model must be a non-empty Filter3DModel.")

    if _is_planar_or_siw_filter(model):
        from bridge_em.dxf_pcb import export_planar_siw_dxf_string

        return export_planar_siw_dxf_string(model)

    bmin, bmax = model.bounding_box_mm
    hbox_min, hbox_max, walls = _resolve_machined_housing_box(model)
    init_min = hbox_min if (three_view and model.filter_kind == "coaxial_cavity") else bmin
    init_max = hbox_max if (three_view and model.filter_kind == "coaxial_cavity") else bmax
    canvas = _DxfCanvas(init_min, init_max)

    split_plane, split_side = _resolve_split_plane(model)
    threaded_holes = _collect_threaded_holes(model)
    port_bores = _collect_port_bores(model, hbox_min, hbox_max, walls)
    inverted_indices = _collect_inverted_indices(model)
    split_upper_lower = bool(three_view and model.filter_kind == "coaxial_cavity" and inverted_indices)

    # 1. Primary Horizontal Plan / C-C Bottom-Post Section View at original world XY coordinates
    _emit_plan_view_xy(
        canvas,
        model,
        machining_only=bool(three_view),
        include_split_line=bool(three_view),
        split_plane=split_plane,
        split_side=split_side,
        threaded_holes=threaded_holes,
        port_bores=port_bores,
        walls=walls or None,
        y_shift=0.0,
        post_filter="upright" if split_upper_lower else None,
        inverted_indices=inverted_indices,
        hole_face_filter="bottom" if split_upper_lower else None,
    )

    # 2. Full GB/T Machining Section Views, Split D-D Top-Post View, Coordinate Table, Notes & Assembly Ref
    if three_view:
        meta = model.metadata
        ox0, oy0, oz0 = hbox_min
        ox1, oy1, oz1 = hbox_max
        span_x = max(1.0, float(ox1 - ox0))
        span_y = max(1.0, float(oy1 - oy0))
        span_z = max(0.5, float(oz1 - oz0))
        txt_h = max(0.42, min(1.8, 0.032 * max(span_x, 12.0)))
        dim_h = max(0.34, 0.72 * txt_h)
        cut_len = max(0.85, 2.0 * dim_h)

        # Generous non-overlapping view gutters (clears A-A title, B-B split overhang, and side_wall port CLs!)
        y_port_pad = max(0.35, 0.35 * max(walls.get("t_y_neg", 0.0), walls.get("t_y_pos", 0.0))) if any(
            str(b["axis"]) == "y" for b in port_bores
        ) else 0.0
        view_gap_y = max(8.5, 1.15 * max(span_y, span_z), 13.5 * txt_h) + y_port_pad
        view_gap_x = max(8.8, 1.25 * max(span_y, span_z), 13.0 * txt_h)

        y_front_base = float(oy1) + view_gap_y - float(oz0)
        # First-Angle Left View midpoint: world +Y (oy1) sits at ox1 + view_gap_x, -Y (oy0) at ox1 + view_gap_x + span_y
        x_left_mid = float(ox1) + view_gap_x + float(oy1)
        y_cut_a, x_cut_b, bb_rep_indices = _resolve_section_cut_planes(model, inverted_indices)

        _emit_machining_section_views(
            canvas,
            model,
            y_front_base=y_front_base,
            x_left_mid=x_left_mid,
            split_plane=split_plane,
            split_side=split_side,
            y_cut_a=y_cut_a,
            x_cut_b=x_cut_b,
            bb_rep_indices=bb_rep_indices,
            inverted_indices=inverted_indices,
            threaded_holes=threaded_holes,
            port_bores=port_bores,
            hbox_min=hbox_min,
            hbox_max=hbox_max,
            walls=walls,
        )

        # Separate D-D Top-Mounted Inverted Resonator View cleanly below C-C for interdigital / reversed_post!
        y_dd_shift: float | None = None
        if split_upper_lower:
            dd_gap = max(5.6, 0.65 * span_y, 8.2 * txt_h) + 2.0 * y_port_pad
            y_dd_shift = float(oy0) - dd_gap - float(oy1)
            _emit_plan_view_xy(
                canvas,
                model,
                machining_only=True,
                include_split_line=True,
                split_plane=split_plane,
                split_side=split_side,
                threaded_holes=threaded_holes,
                port_bores=port_bores,
                walls=walls or None,
                y_shift=y_dd_shift,
                post_filter="inverted",
                inverted_indices=inverted_indices,
                hole_face_filter="top",
            )

        low_y_after_dims, y_front_title, x_bb_max, y_bb_cut_bot = _emit_machining_dimensions(
            canvas,
            model,
            y_front_base=y_front_base,
            x_left_mid=x_left_mid,
            y_cc_shift=0.0,
            y_dd_shift=y_dd_shift,
            y_cut_a=y_cut_a,
            x_cut_b=x_cut_b,
            inverted_indices=inverted_indices,
            threaded_holes=threaded_holes,
            port_bores=port_bores,
            hbox_min=hbox_min,
            hbox_max=hbox_max,
            walls=walls,
            txt_h=txt_h,
        )

        # View Titles (placed strictly below all R-tags, B-B cut markers, and bottom-hole leaders!)
        if model.filter_kind == "coaxial_cavity":
            front_title = "A-A 全剖视图 (主视 · 机加工件)"
            left_title = (
                "B-B 剖视图 (左视 · 示ZX分体侧盖板)"
                if split_plane == "ZX"
                else "B-B 剖视图 (左视 · 示XY分体顶盖板)"
            )
            top_view_title = "俯视图 (XY · 机加工件)"
            note1_text = (
                f"1. 机加工金属壳体外形: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm "
                f"(N={model.order} 阶, 不含外购螺钉/螺母及绝缘子)。"
            )
        else:
            _non_coax_titles: dict[str, tuple[str, str, str, str]] = {
                "waveguide_circular": (
                    "主视图 (XZ · 圆波导 TE111 轴向视图)",
                    "左视图 (YZ · 圆波导端面/耦合孔视图)",
                    "俯视图 (XY · 圆波导总图)",
                    f"1. 圆波导 TE111 滤波器总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含法兰/膜片与调谐结构)。",
                ),
                "waveguide_iris": (
                    "主视图 (XZ · 矩形波导 H-面膜片滤波器)",
                    "左视图 (YZ · 波导口径/法兰视图)",
                    "俯视图 (XY · 矩形波导总图)",
                    f"1. 矩形波导膜片滤波器总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含法兰/膜片腔体)。",
                ),
                "dielectric_resonator": (
                    "主视图 (XZ · 介质谐振器腔体视图)",
                    "左视图 (YZ · 介质谐振器侧视图)",
                    "俯视图 (XY · 介质谐振器总图)",
                    f"1. 介质谐振器 (DR) 滤波器总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含陶瓷环/支撑柱/屏蔽腔)。",
                ),
                "bandstop_notch": (
                    "主视图 (XZ · 同轴陷波带阻滤波器)",
                    "左视图 (YZ · 同轴母线/侧腔视图)",
                    "俯视图 (XY · 同轴带阻总图)",
                    f"1. 同轴陷波带阻滤波器总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含50Ω主母线与交替侧耦陷波腔)。",
                ),
                "diplexer_manifold": (
                    "主视图 (XZ · 双工器公共端与分支通道视图)",
                    "左视图 (YZ · 双工器侧视图)",
                    "俯视图 (XY · 双工器总图)",
                    f"1. 双工器公共汇流腔总包络尺寸: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶, 含公共端口与Tx/Rx支路)。",
                ),
            }
            front_title, left_title, top_view_title, note1_text = _non_coax_titles.get(
                model.filter_kind,
                (
                    f"主视图 (XZ · {model.filter_kind})",
                    f"左视图 (YZ · {model.filter_kind})",
                    f"俯视图 (XY · {model.filter_kind})",
                    f"1. 滤波器三维包络外形: 长X={span_x:.2f} x 宽Y={span_y:.2f} x 高Z={span_z:.2f} mm (N={model.order} 阶)。",
                ),
            )

        aa_title_max_x = canvas.text("ANNOTATIONS", ox0, y_front_title, txt_h, front_title)
        bb_title_x0 = max(_yz_x(x_left_mid, oy1), aa_title_max_x + 2.0 * txt_h)
        bb_title_max_x = canvas.text("ANNOTATIONS", bb_title_x0, y_front_title, txt_h, left_title)
        x_bb_max = max(x_bb_max, bb_title_max_x)

        if split_upper_lower and y_dd_shift is not None:
            y_cc_title = min(oy0 - 1.55 * cut_len - 1.65 * txt_h, y_bb_cut_bot - 1.55 * txt_h)
            canvas.text(
                "ANNOTATIONS",
                ox0,
                y_cc_title,
                txt_h,
                "C-C 剖视图 (俯视 · 底面直立谐振杆及底壁螺孔)",
            )
            canvas.text(
                "ANNOTATIONS",
                ox0,
                low_y_after_dims - 1.35 * txt_h,
                txt_h,
                "D-D 剖视图 (顶壁视图 · 顶面倒置谐振杆及顶壁螺孔)",
            )
            y_after_titles = low_y_after_dims - 2.8 * txt_h
        else:
            canvas.text("ANNOTATIONS", ox0, low_y_after_dims - 1.35 * txt_h, txt_h, top_view_title)
            y_after_titles = low_y_after_dims - 2.8 * txt_h

        # Ruled Resonator & Hole Coordinate Table (handles arbitrary distinct rod heights L1..LN!)
        table_top = y_after_titles - 1.9 * txt_h
        table_bot = _emit_resonator_coordinate_table(
            canvas,
            model,
            x0=ox0,
            y_top=table_top,
            txt_h=txt_h,
            inverted_indices=inverted_indices,
            threaded_holes=threaded_holes,
            walls=walls,
        )

        # Chinese GB/T Technical Requirements Block (技术要求) cleanly below the table
        notes_y0 = table_bot - 1.95 * txt_h
        note_step = 1.48 * txt_h
        nh = 0.80 * txt_h
        tech_lines: list[str] = [
            "技术要求 (GB/T 14691 长仿宋 / 第一角画法 / 单位: mm):",
            note1_text,
        ]
        if model.filter_kind == "coaxial_cavity":
            r_corner = float(meta.get("cavity_corner_radius_mm") or 0.0)
            fillet_str = f"; 内腔圆角 R{_fmt_mm(r_corner)}" if r_corner > 1e-4 else ""
            if split_plane == "ZX":
                cov_t = walls["t_y_neg"] if split_side == "-y" else walls["t_y_pos"]
                tech_lines.append(
                    f"2. 分体工艺: ZX面平板侧盖板(厚 {_fmt_mm(cov_t)} mm) + 一体慢走丝腔体本体; 线切割最小净隙 >= 0.40 mm{fillet_str}。"
                )
            else:
                tech_lines.append(
                    f"2. 分体工艺: XY面分体顶盖板(厚 {_fmt_mm(walls['t_z_top'])} mm) + 三轴立铣一体腔体; 最小净隙 >= 0.40 mm{fillet_str}。"
                )
            if threaded_holes:
                top_hs = [h for h in threaded_holes if str(h["face"]) == "top"]
                bot_hs = [h for h in threaded_holes if str(h["face"]) == "bottom"]
                parts_th: list[str] = []
                if top_hs:
                    parts_th.append(_format_hole_group_label(top_hs, "顶壁"))
                if bot_hs:
                    parts_th.append(_format_hole_group_label(bot_hs, "底壁"))
                tech_lines.append(
                    f"3. 螺纹通孔 (GB/T 4459.1): {' / '.join(parts_th)}, 孔口去毛刺且严禁倒角损伤内腔棱边。"
                )
            if port_bores:
                d_set = sorted({round(float(b["d_bore"]), 3) for b in port_bores})
                d_txt = "/".join(f"Ø{_fmt_mm(d)}" for d in d_set)
                pface = str(meta.get("port_face", "end_wall"))
                pface_cn = {"end_wall": "端壁", "side_wall": "侧壁", "bottom_floor": "底壁"}.get(pface, pface)
                tech_lines.append(
                    f"4. 端口绝缘子穿墙孔({pface_cn}): {len(port_bores)}x {d_txt} 通孔 (按馈通焊套 H7 铰孔), 严禁混入绝缘子装配实体。"
                )
            detail_bits: list[str] = ["各杆独立高度 L1..LN 与坐标见上表"]
            tap_w = meta.get("tap_arm_width_mm")
            tap_t = meta.get("tap_arm_thickness_mm")
            tap_clr = meta.get("tap_wall_clearance_effective_mm") or meta.get("tap_wall_clearance_mm")
            tap_hs = meta.get("tap_heights_mm")
            if tap_w and tap_t and any("tap_arm" in p.id for p in model.parts):
                floor_gap_s = ""
                if isinstance(tap_hs, (list, tuple)) and tap_hs:
                    fg = max(0.0, float(tap_hs[0]) - 0.5 * float(tap_t))
                    floor_gap_s = f"/底隙{_fmt_mm(fg)}"
                clr_s = f"/壁隙{_fmt_mm(float(tap_clr))}" if tap_clr else ""
                detail_bits.append(f"抽头臂 宽{_fmt_mm(float(tap_w))}x厚{_fmt_mm(float(tap_t))}{clr_s}{floor_gap_s}")
            iris_ws = meta.get("iris_widths_mm")
            if str(meta.get("layout", "")) in ("u_folded", "box_grid", "cul_de_sac", "cascaded_triplet") and isinstance(iris_ws, (list, tuple)) and iris_ws:
                active_iw = [float(w_i) for w_i in iris_ws if float(w_i) > 1e-6]
                if active_iw:
                    iw_s = "/".join(_fmt_mm(w_i) for w_i in active_iw)
                    detail_bits.append(f"耦合窗宽 {iw_s}")
            tech_lines.append(
                f"5. 关键加工特征: {'; '.join(detail_bits)}; 射频关键尺寸公差 ±0.01 mm, 未注公差按 GB/T 1804-m。"
            )
            screw_note = (
                "装配后用调谐螺钉与六角锁紧螺母锁紧调谐。"
                if threaded_holes
                else "无螺钉定频结构, 装配盖板后直接测试。"
            )
            tech_lines.append(
                f"6. 材质与镀层: 6061-T6 铝合金或无氧铜, 内腔化学镀银 5~8 um (Ra <= 0.8 um), {screw_note}"
            )
        for idx_l, line_txt in enumerate(tech_lines):
            canvas.text("ANNOTATIONS", ox0, notes_y0 - idx_l * note_step, nh, line_txt)

        # ISO 1101 / GB/T 1182 GD&T Feature Control Frame Block on dedicated GDT_CALLOUTS layer
        gdt_top = notes_y0 - (len(tech_lines) + 0.6) * note_step
        gdt_row_h = 1.65 * txt_h
        gdt_w = max(span_x, 42.0 * nh)
        gdt_feature_label = {
            "waveguide_iris": "[ 膜片/波导腔 ]",
            "waveguide_circular": "[ 圆波导腔/耦合孔 ]",
            "dielectric_resonator": "[ 介质谐振器/孔位 ]",
            "bandstop_notch": "[ 带阻谐振腔/母线 ]",
            "diplexer_manifold": "[ 双工器分支腔/公共端 ]",
        }.get(model.filter_kind, "[ 谐振杆/孔位 ]")
        gdt_rows = [
            "GD&T 形位公差基准控制框 (ISO 1101 / GB/T 1182):",
            "[ 基准 A ] 底壁安装/内腔基准面 · 平面度 [ FLAT | 0.02 ] · 表面粗糙度 Ra <= 0.8 um",
            "[ 基准 B ] 端口端壁基准面 · 垂直度 [ PERP | 0.02 | A ] · 端口孔同轴度 [ COAX | Ø0.03 | A | B ]",
            f"{gdt_feature_label} 位置度 [ POS | Ø0.03 | A | B ] · 关键射频尺寸 ±0.01 mm · 未注公差 ISO 2768-mK",
        ]
        gdt_bot = gdt_top - len(gdt_rows) * gdt_row_h
        canvas.rect("GDT_CALLOUTS", ox0, gdt_bot, ox0 + gdt_w, gdt_top)
        for r_i, gdt_txt in enumerate(gdt_rows):
            ry_top = gdt_top - r_i * gdt_row_h
            if r_i > 0:
                canvas.line("GDT_CALLOUTS", ox0, ry_top, ox0 + gdt_w, ry_top)
            canvas.text("GDT_CALLOUTS", ox0 + 0.6 * nh, ry_top - 1.15 * txt_h, 0.78 * txt_h, gdt_txt)

        # 3. Optional Side-by-Side Assembly Reference Panel (dynamically placed strictly right of ALL B-B text/dims!)
        if include_assembly_ref and model.filter_kind == "coaxial_cavity":
            x_ref_start = max(
                _yz_x(x_left_mid, oy0) + max(8.0, 1.4 * span_y, 10.0 * txt_h),
                x_bb_max + max(4.5, 6.5 * txt_h),
            )
            _emit_assembly_reference_panel(
                canvas,
                model,
                x_ref_start=x_ref_start,
                y_front_base=y_front_base,
                hbox_min=hbox_min,
                hbox_max=hbox_max,
                txt_h=txt_h,
            )

    return serialize_r12_dxf(canvas)
