"""Inline cross-coupling bridges and flyover capacitive probes."""

from __future__ import annotations

import math
from collections.abc import Sequence

from bridge_em.coax_params import (
    _clamp,
    CoaxialCavity3DParams,
    _post_radius_at_z,
    resolve_cross_probe_pen,
)
from bridge_em.coax_subassemblies_panels import _append_panel_with_circular_holes
from bridge_em.primitives_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    _make_part,
)


CROSS_PROBE_MATERIAL = "copper"


def _resolve_probe_rod_and_hole_from_bore(
    r_bore_wall: float,
    *,
    is_mmw: bool,
) -> tuple[float, float]:
    """Compute (r_probe, r_probe_hole) inside a U-slot PTFE insulator block of half-width r_bore_wall."""
    r_floor = 0.03 if is_mmw else 0.35
    bush_wall_min = min(0.06, max(0.012, 0.16 * r_bore_wall)) if is_mmw else 0.06
    hole_pad = min(0.01, max(0.002, 0.03 * r_bore_wall)) if is_mmw else 0.01
    cos16 = math.cos(math.pi / 16.0)
    max_r_hole = max(0.02, r_bore_wall - bush_wall_min)
    max_r_probe = max(0.015, (max_r_hole - hole_pad) * cos16 - 1e-4)
    r_probe = min(0.95, max(r_floor, 0.44 * r_bore_wall), max_r_probe)
    r_probe_hole = min(max_r_hole, r_probe / cos16 + hole_pad)
    return (r_probe, r_probe_hole)


def _resolve_mmwave_cross_probe_dims(
    w_span: float,
    h: float,
    rl_a: float,
    rl_b: float,
) -> tuple[float, float, float, float, float]:
    """Compute mmWave-proportional (r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot)."""
    is_mmw = w_span < 5.0 or h < 5.0
    z_margin = min(0.5, max(0.03, 0.10 * h)) if is_mmw else 0.5
    d_bore_wall = min(4.2, 0.35 * w_span, 0.5 * h, max(0.10, h - 2.0 * z_margin))
    r_bore_wall = max(0.05, 0.5 * d_bore_wall)
    z_lo = r_bore_wall + z_margin
    z_hi = max(z_lo, h - r_bore_wall - z_margin)
    z_probe = _clamp(0.76 * min(rl_a, rl_b), z_lo, z_hi)
    z_slot_bot = max(min(0.5, z_margin), z_probe - r_bore_wall)
    r_probe, r_probe_hole = _resolve_probe_rod_and_hole_from_bore(r_bore_wall, is_mmw=is_mmw)
    return (r_bore_wall, r_probe, r_probe_hole, z_probe, z_slot_bot)


def _plan_inline_cross_coupling_bridges(
    *,
    cross_entries: Sequence[tuple[int, int, float]],
    centers_xy: Sequence[tuple[float, float]],
    rod_lengths: Sequence[float],
    cavity_height: float,
    clearance_r: float,
    cavity_width: float | None = None,
    top_diel_thickness_mm: float = 0.0,
    inverted_posts: set[int] | None = None,
) -> list[dict[str, object]]:
    """Compute exact 3D bar & PTFE standoff coordinates for inline/non-facing cross-coupling bridges."""
    inv_set = inverted_posts or set()
    td_t = max(0.0, float(top_diel_thickness_mm))
    is_mmw = (cavity_width is not None and cavity_width < 5.0) or cavity_height < 5.0
    b_pad = 0.18 if is_mmw else 0.35
    plans: list[dict[str, object]] = []
    for idx, (ii, jj, w_c) in enumerate(cross_entries):
        x0, y0 = centers_xy[ii]
        x1, y1 = centers_xy[jj]
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist <= 2.0 * clearance_r + 0.4:
            continue
        ux = dx / dist
        uy = dy / dist
        px = -uy
        py = ux
        half_bar_w = max(0.6, min(1.8, 0.12 * w_c))
        if cavity_width is not None:
            half_bar_w = min(half_bar_w, max(0.25, 0.36 * cavity_width))
        s0 = clearance_r
        s1 = dist - clearance_r
        ax, ay = x0 + s0 * ux, y0 + s0 * uy
        bx, by = x0 + s1 * ux, y0 + s1 * uy

        is_inline_span = abs(dy) <= 1e-3 and abs(ii - jj) >= 2
        span_ids = range(min(ii, jj), max(ii, jj) + 1) if is_inline_span else (ii, jj)
        max_crown_z = max(
            rod_lengths[k] + (td_t if k not in inv_set else 0.0)
            for k in span_ids
        )
        z_top = cavity_height - (0.10 if (td_t > 0.0 and is_mmw) else 0.18)
        z_bot = max(
            min(max(rod_lengths[ii], rod_lengths[jj]) + 0.12, cavity_height - 0.48),
            max_crown_z + (0.08 if is_mmw else 0.15),
        )
        if z_top - z_bot > 1.2:
            z_bot = z_top - 1.2
        z_bot = max(0.1, min(z_top - 0.15, z_bot))

        lat_shift = 0.0
        if is_inline_span and (td_t > 0.0 or z_bot < max_crown_z + 0.05):
            lat_need = clearance_r + half_bar_w + (0.10 if is_mmw else 0.15)
            lat_max = (
                max(0.0, 0.5 * cavity_width - half_bar_w - b_pad - (0.08 if is_mmw else 0.15))
                if cavity_width is not None
                else lat_need
            )
            lat_shift = min(lat_max, lat_need)

        poly = (
            (ax + (lat_shift - half_bar_w) * px, ay + (lat_shift - half_bar_w) * py),
            (bx + (lat_shift - half_bar_w) * px, by + (lat_shift - half_bar_w) * py),
            (bx + (lat_shift + half_bar_w) * px, by + (lat_shift + half_bar_w) * py),
            (ax + (lat_shift + half_bar_w) * px, ay + (lat_shift + half_bar_w) * py),
        )
        y_bar_lo = min(pt[1] for pt in poly)
        y_bar_hi = max(pt[1] for pt in poly)
        y_lim = 0.5 * cavity_width - 0.04 if cavity_width is not None else 1e6
        y_slot_lo = max(-y_lim, y_bar_lo - b_pad)
        y_slot_hi = min(y_lim, y_bar_hi + b_pad)
        z_slot_bot = max(0.15, z_bot - b_pad)
        plans.append(
            {
                "idx": idx,
                "ii": ii,
                "jj": jj,
                "w_c": float(w_c),
                "ax": ax,
                "ay": ay,
                "bx": bx,
                "by": by,
                "ux": ux,
                "uy": uy,
                "px": px,
                "py": py,
                "bar_len": s1 - s0,
                "half_bar_w": half_bar_w,
                "lat_shift": lat_shift,
                "b_pad": b_pad,
                "z_bot": z_bot,
                "z_top": z_top,
                "z_slot_bot": z_slot_bot,
                "is_inline_span": is_inline_span,
                "x_lo": min(ax, bx),
                "x_hi": max(ax, bx),
                "y_bar_lo": y_bar_lo,
                "y_bar_hi": y_bar_hi,
                "y_slot_lo": y_slot_lo,
                "y_slot_hi": y_slot_hi,
                "poly": poly,
            }
        )
    return plans


def _append_inline_cross_coupling_bridges(
    *,
    parts: list[PartMesh3D],
    cross_entries: Sequence[tuple[int, int, float]],
    centers_xy: Sequence[tuple[float, float]],
    rod_lengths: Sequence[float],
    cavity_height: float,
    clearance_r: float,
    cavity_width: float | None = None,
    top_diel_thickness_mm: float = 0.0,
    inverted_posts: set[int] | None = None,
    wall_spans_and_apertures: Sequence[tuple[float, float, float]] = (),
) -> None:
    plans = _plan_inline_cross_coupling_bridges(
        cross_entries=cross_entries,
        centers_xy=centers_xy,
        rod_lengths=rod_lengths,
        cavity_height=cavity_height,
        clearance_r=clearance_r,
        cavity_width=cavity_width,
        top_diel_thickness_mm=top_diel_thickness_mm,
        inverted_posts=inverted_posts,
    )
    for pl in plans:
        idx = int(pl["idx"])  # type: ignore[arg-type]
        ii = int(pl["ii"])  # type: ignore[arg-type]
        jj = int(pl["jj"])  # type: ignore[arg-type]
        w_c = float(pl["w_c"])  # type: ignore[arg-type]
        ax = float(pl["ax"])  # type: ignore[arg-type]
        ay = float(pl["ay"])  # type: ignore[arg-type]
        ux = float(pl["ux"])  # type: ignore[arg-type]
        uy = float(pl["uy"])  # type: ignore[arg-type]
        px = float(pl["px"])  # type: ignore[arg-type]
        py = float(pl["py"])  # type: ignore[arg-type]
        bar_len = float(pl["bar_len"])  # type: ignore[arg-type]
        half_bar_w = float(pl["half_bar_w"])  # type: ignore[arg-type]
        lat_shift = float(pl["lat_shift"])  # type: ignore[arg-type]
        b_pad = float(pl["b_pad"])  # type: ignore[arg-type]
        z_bot = float(pl["z_bot"])  # type: ignore[arg-type]
        z_top = float(pl["z_top"])  # type: ignore[arg-type]
        z_slot_bot = float(pl["z_slot_bot"])  # type: ignore[arg-type]
        is_inline_span = bool(pl["is_inline_span"])
        x_lo = float(pl["x_lo"])  # type: ignore[arg-type]
        x_hi = float(pl["x_hi"])  # type: ignore[arg-type]
        y_bar_lo = float(pl["y_bar_lo"])  # type: ignore[arg-type]
        y_bar_hi = float(pl["y_bar_hi"])  # type: ignore[arg-type]
        y_slot_lo = float(pl["y_slot_lo"])  # type: ignore[arg-type]
        y_slot_hi = float(pl["y_slot_hi"])  # type: ignore[arg-type]
        poly = pl["poly"]  # type: ignore[assignment]

        parts.append(
            _make_part(
                part_id=f"cross_probe_{ii + 1}_{jj + 1}_{idx + 1}",
                name=f"Cross-Coupling Probe {ii + 1}-{jj + 1} (w={w_c:.2f} mm)",
                category="iris_wall",
                material=CROSS_PROBE_MATERIAL,
                color="#38bdf8",
                primitives=[
                    PolygonPrismPrimitive3D(
                        points_xy=poly,  # type: ignore[arg-type]
                        z_min=z_bot,
                        z_max=z_top,
                        dxf_layer="RESONATORS",
                    )
                ],
            )
        )

        # PTFE insulating standoffs & septum U-slot bushings (strictly zero solid overlap with bridge bar!)
        bushing_seq = 0
        lo_i, hi_i = (ii, jj) if ii < jj else (jj, ii)
        crossed_walls: list[tuple[float, float, float]] = []
        if is_inline_span and wall_spans_and_apertures:
            for wx0, wx1, iw_k in wall_spans_and_apertures:
                if wx1 > x_lo + 0.05 and wx0 < x_hi - 0.05:
                    crossed_walls.append((float(wx0), float(wx1), float(iw_k)))

        def _add_ptfe_bushing_box(bx0: float, by0: float, bz0: float, bx1: float, by1: float, bz1: float, label: str) -> None:
            nonlocal bushing_seq
            if bx1 - bx0 <= 0.02 or by1 - by0 <= 0.02 or bz1 - bz0 <= 0.02:
                return
            bushing_seq += 1
            parts.append(
                _make_part(
                    part_id=f"cross_bushing_{lo_i + 1}_{hi_i + 1}_{idx + 1}_{bushing_seq}",
                    name=f"Cross-Coupling {lo_i + 1}-{hi_i + 1} PTFE {label} {bushing_seq}",
                    category="iris_wall",
                    material="ptfe",
                    color="#f1f5f9",
                    opacity=0.88,
                    primitives=[
                        BoxPrimitive3D(
                            bx0,
                            by0,
                            bz0,
                            bx1,
                            by1,
                            bz1,
                            dxf_layer="PORTS",
                            dxf_emit=False,
                        )
                    ],
                )
            )

        for wx0, wx1, iw_k in crossed_walls:
            bx0 = max(x_lo, wx0)
            bx1 = min(x_hi, wx1)
            half_ap = 0.5 * iw_k
            # Top ceiling standoff anchoring the bridge bar at septum wall plane [z_top, cavity_height]
            _add_ptfe_bushing_box(bx0, y_slot_lo, z_top, bx1, y_slot_hi, cavity_height, "Ceiling Standoff")
            # If the bridge encroaches into a notched septum fin U-slot, insulate bottom & sides inside U-slot
            if y_slot_hi > half_ap + 1e-4 or y_slot_lo < -half_ap - 1e-4:
                _add_ptfe_bushing_box(bx0, y_slot_lo, z_slot_bot, bx1, y_slot_hi, z_bot, "U-Slot Saddle")
                _add_ptfe_bushing_box(bx0, y_slot_lo, z_bot, bx1, y_bar_lo, z_top, "U-Slot Cheek")
                _add_ptfe_bushing_box(bx0, y_bar_hi, z_bot, bx1, y_slot_hi, z_top, "U-Slot Cheek")

        if cavity_height - z_top > 0.03:
            # Terminal PTFE ceiling standoffs near both bridge ends (avoiding any crossed septum X-intervals)
            pad_len = min(max(0.45, 1.4 * half_bar_w), 0.24 * bar_len)
            half_bush_w = half_bar_w + 0.5 * b_pad
            if cavity_width is not None:
                half_bush_w = min(half_bush_w, max(half_bar_w, 0.5 * cavity_width - abs(lat_shift) - 0.04))
            for end_idx, (s_a, s_b) in enumerate(((0.08 * bar_len, 0.08 * bar_len + pad_len), (0.92 * bar_len - pad_len, 0.92 * bar_len)), start=1):
                if s_b - s_a <= 0.12:
                    continue
                p0x, p0y = ax + s_a * ux, ay + s_a * uy
                p1x, p1y = ax + s_b * ux, ay + s_b * uy
                seg_x0, seg_x1 = min(p0x, p1x), max(p0x, p1x)
                if any(wx1 + 0.05 > seg_x0 and wx0 - 0.05 < seg_x1 for wx0, wx1, _ in crossed_walls):
                    continue
                bushing_seq += 1
                standoff_poly = (
                    (p0x + (lat_shift - half_bush_w) * px, p0y + (lat_shift - half_bush_w) * py),
                    (p1x + (lat_shift - half_bush_w) * px, p1y + (lat_shift - half_bush_w) * py),
                    (p1x + (lat_shift + half_bush_w) * px, p1y + (lat_shift + half_bush_w) * py),
                    (p0x + (lat_shift + half_bush_w) * px, p0y + (lat_shift + half_bush_w) * py),
                )
                parts.append(
                    _make_part(
                        part_id=f"cross_bushing_{lo_i + 1}_{hi_i + 1}_{idx + 1}_{bushing_seq}",
                        name=f"Cross-Coupling {lo_i + 1}-{hi_i + 1} PTFE End Standoff {end_idx}",
                        category="iris_wall",
                        material="ptfe",
                        color="#f1f5f9",
                        opacity=0.88,
                        primitives=[
                            PolygonPrismPrimitive3D(
                                points_xy=standoff_poly,
                                z_min=z_top,
                                z_max=cavity_height,
                                dxf_layer="PORTS",
                                dxf_emit=False,
                            )
                        ],
                    )
                )


def _append_flyover_capacitive_cross_probe(
    *,
    parts: list[PartMesh3D],
    params: CoaxialCavity3DParams,
    col_idx: int,
    res_back_idx: int,
    res_front_idx: int,
    cx_mid: float,
    cy_back: float,
    cy_front: float,
    w_cross: float,
    z_probe: float,
    r_bore_wall: float,
    t_mid: float,
    inverted_posts: set[int] | None = None,
) -> None:
    """Append PTFE insulating wall bushing + straight cylindrical capacitive cross-probe rod."""
    h = params.cavity_height_mm
    rl_back = params.rod_lengths_mm[res_back_idx]
    rl_front = params.rod_lengths_mm[res_front_idx]
    inv_set = inverted_posts or set()

    is_mmw = params.cavity_width_mm < 5.0 or h < 5.0
    z_margin = min(0.5, max(0.03, 0.10 * h)) if is_mmw else 0.5
    # Clearance bore radius so 16-gon STEP bore chords stay strictly outside analytic probe cylinder
    r_probe_rod, r_probe_hole = _resolve_probe_rod_and_hole_from_bore(
        r_bore_wall, is_mmw=is_mmw
    )
    z_slot_bot = max(min(0.5, z_margin), z_probe - r_bore_wall)

    # V5.1 3-axis CNC Drop-In Square PTFE Insulator Block inside Top-Open U-Slot (z_slot_bot .. h)
    _append_panel_with_circular_holes(
        parts=parts,
        part_id_prefix=f"cross_bushing_{res_back_idx + 1}_{res_front_idx + 1}",
        name_prefix=(
            f"Cross-Coupling {res_back_idx + 1}-{res_front_idx + 1} "
            f"Drop-In PTFE Insulator Block (U-Slot z={z_slot_bot:.2f}..{h:.2f} mm)"
        ),
        category="iris_wall",
        material="ptfe",
        color="#f1f5f9",
        axis="y",
        u_min=z_slot_bot,
        u_max=h,
        v_min=cx_mid - r_bore_wall,
        v_max=cx_mid + r_bore_wall,
        w_min=-0.5 * t_mid,
        w_max=0.5 * t_mid,
        holes_uvr=((z_probe, cx_mid, r_probe_hole),),
        dxf_layer="PORTS",
        dxf_emit=True,
    )

    z_samples = (max(0.0, z_probe - r_probe_rod), z_probe, min(h, z_probe + r_probe_rod))
    r_res_front = max(
        _post_radius_at_z(
            params, rl_front, (h - zs) if (res_front_idx in inv_set) else zs, axis="y"
        )
        for zs in z_samples
    )
    r_res_back = max(
        _post_radius_at_z(
            params, rl_back, (h - zs) if (res_back_idx in inv_set) else zs, axis="y"
        )
        for zs in z_samples
    )
    r_post_max_local = max(r_res_front, r_res_back)
    pen = resolve_cross_probe_pen(
        params, res_back_idx, res_front_idx, r_post_max=r_post_max_local
    )
    y_f0 = -0.5 * t_mid - pen
    probe_len = t_mid + 2.0 * pen

    parts.append(
        _make_part(
            part_id=f"cross_probe_{res_back_idx + 1}_{res_front_idx + 1}_col_{col_idx + 1}",
            name=(
                f"Flyover Capacitive Cross-Coupling Probe {res_back_idx + 1}-{res_front_idx + 1} "
                f"(pen={pen:.2f} mm, z={z_probe:.2f} mm)"
            ),
            category="iris_wall",
            material=CROSS_PROBE_MATERIAL,
            color="#f59e0b",
            primitives=[
                CylinderPrimitive3D(
                    center_start=(cx_mid, y_f0, z_probe),
                    axis="y",
                    length=probe_len,
                    radius=r_probe_rod,
                    segments=16,
                    dxf_layer="PORTS",
                    dxf_emit=True,
                )
            ],
        )
    )
