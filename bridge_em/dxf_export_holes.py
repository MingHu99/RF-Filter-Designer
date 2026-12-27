"""Machined housing geometry, threaded holes, and port bores for DXF drawings."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from bridge_em.dxf_canvas import _DxfCanvas
from bridge_em.geometry_3d import (
    AnnularCylinderPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    OrientedPrismPrimitive3D,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    SolidPrimitive3D,
)
from bridge_em.gerber_export import is_planar_pcb_model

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
