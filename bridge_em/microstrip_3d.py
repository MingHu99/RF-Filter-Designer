"""Parametric 3D CAD builders for all 5 planar microstrip filter topologies.

Supports:
  1. ``coupled_line``  — Parallel edge-coupled quarter-wave bandpass
  2. ``hairpin``       — U-folded hairpin with optional Douville-James 45 deg mitered bends & tapped feed
  3. ``open_loop``     — Square open-loop resonators supporting CQ / CT cross-coupling (electric/magnetic)
  4. ``interdigital``  — Alternating quarter-wave grounded-via interdigital microstrip
  5. ``stepped_lpf``   — Stepped-impedance high-Z/low-Z cascaded lowpass filter

Also supports optional 3D metal shield enclosure (``shield_enabled=True``) and emits rich board,
port, and via-hit metadata for STEP, DXF, Gerber/Excellon, and native parametric HFSS export.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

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


def _build_coupled_line_microstrip(params: Microstrip3DParams) -> Filter3DModel:
    n = params.order
    sub_h = params.substrate_height_mm
    cu_t = params.copper_thickness_mm
    z0 = sub_h
    z1 = sub_h + cu_t
    feed_w = params.feed_width_mm
    feed_l = params.feed_length_mm
    margin = params.margin_mm

    widths = params.strip_widths_mm
    lengths = params.strip_lengths_mm
    gaps = params.gaps_mm

    copper_specs: list[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]] = []

    if params.feed_mode == "tapped" and len(widths) == n - 1 and len(gaps) >= n - 1:
        # Wong (1979) Tapped-Line Parallel Coupled-Line Bandpass Filter:
        # Eliminates ultra-tight k=0 & k=N end-coupled sections (<0.08 mm PCB limit).
        # Builds N half-wave resonators across the N-1 interior wider coupled sections,
        # with L-shaped 50 Ohm tapped feeds directly onto R1 (top) and RN (bottom).
        w_in = widths[0]
        w_out = widths[-1]
        l_arm_in = lengths[0]
        l_arm_out = lengths[-1]
        stage_x: list[float] = [0.0, l_arm_in]
        for k in range(n - 1):
            stage_x.append(stage_x[-1] + lengths[k])
        stage_x.append(stage_x[-1] + l_arm_out)

        # Vertical staircase coordinates for the N resonators (R1 at top y=0, stepping downward across gaps[0..n-2])
        res_y_bot: list[float] = [0.0] * n
        res_y_top: list[float] = [0.0] * n
        res_y_bot[0] = 0.0
        res_y_top[0] = w_in
        for r in range(1, n):
            w_right = widths[r] if r < n - 1 else w_out
            res_y_top[r] = res_y_bot[r - 1] - gaps[r - 1]
            res_y_bot[r] = res_y_top[r] - w_right

        # Build N resonators (R1..RN)
        for r in range(n):
            xa, xb, xc = stage_x[r], stage_x[r + 1], stage_x[r + 2]
            if r == 0:
                wa, wb = w_in, widths[0]
            elif r == n - 1:
                wa, wb = widths[n - 2], w_out
            else:
                wa, wb = widths[r - 1], widths[r]
            ya_top = res_y_top[r]
            ya_bot = ya_top - wa
            yb_top = ya_top
            yb_bot = yb_top - wb
            if abs(ya_bot - yb_bot) <= 1e-7:
                poly: tuple[tuple[float, float], ...] = (
                    (xa, ya_bot),
                    (xc, yb_bot),
                    (xc, yb_top),
                    (xa, ya_top),
                )
            else:
                poly = (
                    (xa, ya_bot),
                    (xb, ya_bot),
                    (xb, yb_bot),
                    (xc, yb_bot),
                    (xc, yb_top),
                    (xa, ya_top),
                )
            copper_specs.append(
                (
                    f"resonator_{r + 1}",
                    f"Tapped Coupled Resonator {r + 1} (L={xc - xa:.2f} mm)",
                    "copper_trace",
                    poly,
                )
            )

        # Resolve tap offsets measured from resonator center (xb) toward open end
        tap_def = (
            float(params.tap_offset_mm)
            if params.tap_offset_mm is not None and params.tap_offset_mm > 0.0
            else 0.35 * l_arm_in
        )
        tap_in = (
            float(params.tap_offset_in_mm)
            if params.tap_offset_in_mm is not None and params.tap_offset_in_mm > 0.0
            else tap_def
        )
        tap_out = (
            float(params.tap_offset_out_mm)
            if params.tap_offset_out_mm is not None and params.tap_offset_out_mm > 0.0
            else tap_def
        )
        x_tap1 = max(0.5 * feed_w + 0.08, min(l_arm_in - 0.5 * feed_w - 0.05, l_arm_in - tap_in))
        x_tapn = max(
            stage_x[n] + 0.5 * feed_w + 0.05,
            min(stage_x[n + 1] - 0.5 * feed_w - 0.08, stage_x[n] + tap_out),
        )
        tap_clr = max(0.85, 1.8 * sub_h)

        # Port 1 L-shaped 50 Ohm tapped feed into top edge of R1
        y_r1_top = res_y_top[0]
        y_feed_in_bot = y_r1_top + tap_clr
        y_feed_in_top = y_feed_in_bot + feed_w
        copper_specs.insert(
            0,
            (
                "port_in",
                f"Port 1 Tapped Feed (W={feed_w:.2f}, t_in={tap_in:.2f} mm)",
                "port",
                (
                    (-feed_l, y_feed_in_bot),
                    (x_tap1 + 0.5 * feed_w, y_feed_in_bot),
                    (x_tap1 + 0.5 * feed_w, y_feed_in_top),
                    (-feed_l, y_feed_in_top),
                ),
            ),
        )
        copper_specs.insert(
            1,
            (
                "tap_riser_in",
                f"Port 1 Tap Riser (t_in={tap_in:.2f} mm)",
                "copper_trace",
                (
                    (x_tap1 - 0.5 * feed_w, y_r1_top),
                    (x_tap1 + 0.5 * feed_w, y_r1_top),
                    (x_tap1 + 0.5 * feed_w, y_feed_in_bot),
                    (x_tap1 - 0.5 * feed_w, y_feed_in_bot),
                ),
            ),
        )

        # Port 2 L-shaped 50 Ohm tapped feed into bottom edge of RN
        y_rn_bot = res_y_top[n - 1] - w_out
        y_feed_out_top = y_rn_bot - tap_clr
        y_feed_out_bot = y_feed_out_top - feed_w
        x_end = stage_x[n + 1]
        copper_specs.append(
            (
                "tap_riser_out",
                f"Port 2 Tap Riser (t_out={tap_out:.2f} mm)",
                "copper_trace",
                (
                    (x_tapn - 0.5 * feed_w, y_feed_out_top),
                    (x_tapn + 0.5 * feed_w, y_feed_out_top),
                    (x_tapn + 0.5 * feed_w, y_rn_bot),
                    (x_tapn - 0.5 * feed_w, y_rn_bot),
                ),
            ),
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Tapped Feed (W={feed_w:.2f}, t_out={tap_out:.2f} mm)",
                "port",
                (
                    (x_tapn - 0.5 * feed_w, y_feed_out_bot),
                    (x_end + feed_l, y_feed_out_bot),
                    (x_end + feed_l, y_feed_out_top),
                    (x_tapn - 0.5 * feed_w, y_feed_out_top),
                ),
            ),
        )
    elif len(widths) == n + 1 and len(gaps) >= n + 1:
        stage_x: list[float] = [0.0]
        for k in range(n + 1):
            stage_x.append(stage_x[-1] + lengths[k])

        upper_y_bot: list[float] = [0.0] * (n + 1)
        lower_y_bot: list[float] = [0.0] * (n + 1)
        upper_y_bot[0] = 0.0
        lower_y_bot[0] = -(gaps[0] + widths[0])
        for k in range(1, n + 1):
            shared_top = lower_y_bot[k - 1] + widths[k - 1]
            upper_y_bot[k] = shared_top - widths[k]
            lower_y_bot[k] = upper_y_bot[k] - gaps[k] - widths[k]

        dx_lead_in = max(0.35, 1.5 * gaps[0])
        dx_lead_out = max(0.35, 1.5 * gaps[n])
        y_in_mid = upper_y_bot[0] + 0.5 * widths[0]
        copper_specs.append(
            (
                "port_in",
                f"Port 1 Microstrip Feed (W={feed_w:.2f} mm)",
                "port",
                (
                    (-dx_lead_in - feed_l, y_in_mid - 0.5 * feed_w),
                    (-dx_lead_in, y_in_mid - 0.5 * feed_w),
                    (-dx_lead_in, y_in_mid + 0.5 * feed_w),
                    (-dx_lead_in - feed_l, y_in_mid + 0.5 * feed_w),
                ),
            )
        )
        copper_specs.append(
            (
                "coupled_arm_in",
                f"Input Coupled Arm (W={widths[0]:.2f} mm)",
                "copper_trace",
                (
                    (-dx_lead_in, upper_y_bot[0]),
                    (stage_x[1], upper_y_bot[0]),
                    (stage_x[1], upper_y_bot[0] + widths[0]),
                    (-dx_lead_in, upper_y_bot[0] + widths[0]),
                ),
            )
        )

        for r in range(1, n + 1):
            xa, xb, xc = stage_x[r - 1], stage_x[r], stage_x[r + 1]
            ya_bot = lower_y_bot[r - 1]
            ya_top = ya_bot + widths[r - 1]
            yb_bot = upper_y_bot[r]
            yb_top = yb_bot + widths[r]
            if abs(ya_bot - yb_bot) <= 1e-7:
                poly: tuple[tuple[float, float], ...] = (
                    (xa, ya_bot),
                    (xc, yb_bot),
                    (xc, yb_top),
                    (xa, ya_top),
                )
            else:
                poly = (
                    (xa, ya_bot),
                    (xb, ya_bot),
                    (xb, yb_bot),
                    (xc, yb_bot),
                    (xc, yb_top),
                    (xa, ya_top),
                )
            copper_specs.append(
                (
                    f"resonator_{r}",
                    f"Coupled Resonator {r} (L={lengths[r - 1] + lengths[r]:.2f} mm)",
                    "copper_trace",
                    poly,
                )
            )

        x_end = stage_x[n + 1]
        y_out_bot = lower_y_bot[n]
        y_out_mid = y_out_bot + 0.5 * widths[n]
        copper_specs.append(
            (
                "coupled_arm_out",
                f"Output Coupled Arm (W={widths[n]:.2f} mm)",
                "copper_trace",
                (
                    (stage_x[n], y_out_bot),
                    (x_end + dx_lead_out, y_out_bot),
                    (x_end + dx_lead_out, y_out_bot + widths[n]),
                    (stage_x[n], y_out_bot + widths[n]),
                ),
            )
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Microstrip Feed (W={feed_w:.2f} mm)",
                "port",
                (
                    (x_end + dx_lead_out, y_out_mid - 0.5 * feed_w),
                    (x_end + dx_lead_out + feed_l, y_out_mid - 0.5 * feed_w),
                    (x_end + dx_lead_out + feed_l, y_out_mid + 0.5 * feed_w),
                    (x_end + dx_lead_out, y_out_mid + 0.5 * feed_w),
                ),
            )
        )
    else:
        cur_x = 0.0
        cur_y = 0.0
        strip_boxes: list[tuple[float, float, float, float]] = []
        for i in range(n):
            wi = widths[i]
            li = lengths[i]
            if i > 0:
                prev_x0, prev_y0, prev_x1, _ = strip_boxes[-1]
                cur_x = prev_x0 + 0.5 * (prev_x1 - prev_x0)
                cur_y = prev_y0 - gaps[i - 1] - wi
            strip_boxes.append((cur_x, cur_y, cur_x + li, cur_y + wi))

        g_in = (
            float(params.io_coupled_gap_mm)
            if params.io_coupled_gap_mm is not None and params.io_coupled_gap_mm > 0.0
            else (float(gaps[0]) if gaps else 0.25)
        )
        raw_g_out = getattr(params, "io_coupled_gap_out_mm", None)
        g_out = (
            float(raw_g_out)
            if raw_g_out is not None and float(raw_g_out) > 0.0
            else (
                float(params.io_coupled_gap_mm)
                if params.io_coupled_gap_mm is not None and params.io_coupled_gap_mm > 0.0
                else (float(gaps[-1]) if gaps else g_in)
            )
        )
        dx_lead_in = max(0.35, 1.5 * g_in)
        dx_lead_out = max(0.35, 1.5 * g_out)

        first_x0, _first_y0, first_x1, first_y1 = strip_boxes[0]
        w_arm_in = widths[0]
        y_arm_in_bot = first_y1 + g_in
        y_arm_in_top = y_arm_in_bot + w_arm_in
        y_in_mid = 0.5 * (y_arm_in_bot + y_arm_in_top)
        x_arm_in_end = first_x0 + 0.5 * (first_x1 - first_x0)
        copper_specs.append(
            (
                "port_in",
                f"Port 1 Microstrip Feed (W={feed_w:.2f} mm)",
                "port",
                (
                    (first_x0 - dx_lead_in - feed_l, y_in_mid - 0.5 * feed_w),
                    (first_x0 - dx_lead_in, y_in_mid - 0.5 * feed_w),
                    (first_x0 - dx_lead_in, y_in_mid + 0.5 * feed_w),
                    (first_x0 - dx_lead_in - feed_l, y_in_mid + 0.5 * feed_w),
                ),
            )
        )
        copper_specs.append(
            (
                "coupled_arm_in",
                f"Input Coupled Arm (W={w_arm_in:.2f}, g={g_in:.2f} mm)",
                "copper_trace",
                (
                    (first_x0 - dx_lead_in, y_arm_in_bot),
                    (x_arm_in_end, y_arm_in_bot),
                    (x_arm_in_end, y_arm_in_top),
                    (first_x0 - dx_lead_in, y_arm_in_top),
                ),
            )
        )
        for i, (sx0, sy0, sx1, sy1) in enumerate(strip_boxes):
            copper_specs.append(
                (
                    f"resonator_{i + 1}",
                    f"Coupled Strip {i + 1} (W={widths[i]:.2f}, L={lengths[i]:.2f} mm)",
                    "copper_trace",
                    ((sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)),
                )
            )
        last_x0, last_y0, last_x1, _last_y1 = strip_boxes[-1]
        w_arm_out = widths[-1]
        y_arm_out_top = last_y0 - g_out
        y_arm_out_bot = y_arm_out_top - w_arm_out
        y_out_mid = 0.5 * (y_arm_out_bot + y_arm_out_top)
        x_arm_out_start = last_x0 + 0.5 * (last_x1 - last_x0)
        copper_specs.append(
            (
                "coupled_arm_out",
                f"Output Coupled Arm (W={w_arm_out:.2f}, g={g_out:.2f} mm)",
                "copper_trace",
                (
                    (x_arm_out_start, y_arm_out_bot),
                    (last_x1 + dx_lead_out, y_arm_out_bot),
                    (last_x1 + dx_lead_out, y_arm_out_top),
                    (x_arm_out_start, y_arm_out_top),
                ),
            )
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Microstrip Feed (W={feed_w:.2f} mm)",
                "port",
                (
                    (last_x1 + dx_lead_out, y_out_mid - 0.5 * feed_w),
                    (last_x1 + dx_lead_out + feed_l, y_out_mid - 0.5 * feed_w),
                    (last_x1 + dx_lead_out + feed_l, y_out_mid + 0.5 * feed_w),
                    (last_x1 + dx_lead_out, y_out_mid + 0.5 * feed_w),
                ),
            )
        )

    return _finalize_microstrip_model(
        params=params,
        filter_kind="microstrip_coupled_line",
        copper_specs=copper_specs,
        vias_xy_d=[],
        z0=z0,
        z1=z1,
        margin=margin,
    )


def _build_hairpin_microstrip(params: Microstrip3DParams) -> Filter3DModel:
    n = params.order
    sub_h = params.substrate_height_mm
    cu_t = params.copper_thickness_mm
    z0 = sub_h
    z1 = sub_h + cu_t
    feed_w = params.feed_width_mm
    feed_l = params.feed_length_mm
    margin = params.margin_mm

    widths = params.strip_widths_mm[:n]
    lengths = params.strip_lengths_mm[:n]
    gaps = params.gaps_mm[: n - 1]

    arm_heights: list[float] = []
    slot_widths: list[float] = []
    for wi, li in zip(widths, lengths, strict=True):
        slot_w = 1.4 * wi
        if li > 3.2 * wi:
            # Unwrapped half-wave electrical length l_half -> exact centerline fold with 2 mitered bends
            arm_h = max(1.8 * wi, 0.5 * (li - slot_w + 0.60 * wi))
        else:
            arm_h = max(1.8 * wi, li)
        slot_widths.append(slot_w)
        arm_heights.append(arm_h)

    max_arm_h = max(arm_heights)
    copper_specs: list[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]] = []

    cur_x = 0.0
    hairpin_spans_x: list[tuple[float, float]] = []
    for i in range(n):
        wi = widths[i]
        slot_w = slot_widths[i]
        arm_h = arm_heights[i]
        u_width = 2.0 * wi + slot_w
        if i > 0:
            cur_x += gaps[i - 1]
        x_l = cur_x
        x_r = cur_x + u_width
        cur_x = x_r
        hairpin_spans_x.append((x_l, x_r))

        y_b = -0.5 * arm_h
        y_t = 0.5 * arm_h
        u_poly = _mitered_u_polygon(
            x_l, x_r, y_b, y_t, wi, open_top=(i % 2 == 0), miter=params.miter_cut_mm
        )
        copper_specs.append(
            (
                f"hairpin_{i + 1}",
                f"Hairpin Resonator {i + 1} (W={wi:.2f}, H={arm_h:.2f} mm)",
                "copper_trace",
                u_poly,
            )
        )

    x_first_l = hairpin_spans_x[0][0]
    x_last_r = hairpin_spans_x[-1][1]
    if params.feed_mode == "coupled" and params.io_coupled_gap_mm is not None and params.io_coupled_gap_mm > 0.0:
        # Parallel edge-coupled feed arms flanking outer arms of Hairpin 1 & Hairpin N
        g_io_in = float(params.io_coupled_gap_mm)
        raw_g_io_out = getattr(params, "io_coupled_gap_out_mm", None)
        g_io_out = float(raw_g_io_out) if raw_g_io_out is not None and float(raw_g_io_out) > 0.0 else g_io_in
        arm_w_io_in = min(feed_w, widths[0])
        arm_w_io_out = min(feed_w, widths[-1])
        arm_l_in = max(0.72 * arm_heights[0], feed_w + 0.15)
        arm_l_out = max(0.72 * arm_heights[-1], feed_w + 0.15)
        x_arm1_r = x_first_l - g_io_in
        x_arm1_l = x_arm1_r - arm_w_io_in
        y_arm1_b = -0.5 * arm_heights[0]
        y_arm1_t = y_arm1_b + arm_l_in
        y_p1_mid = y_arm1_b + 0.5 * feed_w
        copper_specs.insert(
            0,
            (
                "port_in",
                f"Port 1 Coupled Feed (W={feed_w:.2f}, g_io={g_io_in:.2f} mm)",
                "port",
                (
                    (x_arm1_l - feed_l, y_p1_mid - 0.5 * feed_w),
                    (x_arm1_l, y_p1_mid - 0.5 * feed_w),
                    (x_arm1_l, y_p1_mid + 0.5 * feed_w),
                    (x_arm1_l - feed_l, y_p1_mid + 0.5 * feed_w),
                ),
            ),
        )
        copper_specs.insert(
            1,
            (
                "coupled_arm_in",
                f"Hairpin Input Coupled Arm (g={g_io_in:.2f} mm)",
                "copper_trace",
                ((x_arm1_l, y_arm1_b), (x_arm1_r, y_arm1_b), (x_arm1_r, y_arm1_t), (x_arm1_l, y_arm1_t)),
            ),
        )
        x_armn_l = x_last_r + g_io_out
        x_armn_r = x_armn_l + arm_w_io_out
        if (n - 1) % 2 == 1:
            y_armn_t = 0.5 * arm_heights[-1]
            y_armn_b = y_armn_t - arm_l_out
            y_p2_mid = y_armn_t - 0.5 * feed_w
        else:
            y_armn_b = -0.5 * arm_heights[-1]
            y_armn_t = y_armn_b + arm_l_out
            y_p2_mid = y_armn_b + 0.5 * feed_w
        copper_specs.append(
            (
                "coupled_arm_out",
                f"Hairpin Output Coupled Arm (g={g_io_out:.2f} mm)",
                "copper_trace",
                ((x_armn_l, y_armn_b), (x_armn_r, y_armn_b), (x_armn_r, y_armn_t), (x_armn_l, y_armn_t)),
            ),
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Coupled Feed (W={feed_w:.2f}, g_io={g_io_out:.2f} mm)",
                "port",
                (
                    (x_armn_r, y_p2_mid - 0.5 * feed_w),
                    (x_armn_r + feed_l, y_p2_mid - 0.5 * feed_w),
                    (x_armn_r + feed_l, y_p2_mid + 0.5 * feed_w),
                    (x_armn_r, y_p2_mid + 0.5 * feed_w),
                ),
            ),
        )
    else:
        tap_default = (
            float(params.tap_offset_mm)
            if params.tap_offset_mm is not None and params.tap_offset_mm > 0.0
            else 0.18 * max_arm_h
        )
        tap_in = (
            float(params.tap_offset_in_mm)
            if params.tap_offset_in_mm is not None and params.tap_offset_in_mm > 0.0
            else tap_default
        )
        tap_out = (
            float(params.tap_offset_out_mm)
            if params.tap_offset_out_mm is not None and params.tap_offset_out_mm > 0.0
            else tap_default
        )
        y_tap_in = max(-0.5 * arm_heights[0] + 0.5 * feed_w, min(0.5 * arm_heights[0] - 0.5 * feed_w, -0.5 * arm_heights[0] + tap_in))
        y_tap_out = (
            max(-0.5 * arm_heights[-1] + 0.5 * feed_w, min(0.5 * arm_heights[-1] - 0.5 * feed_w, 0.5 * arm_heights[-1] - tap_out))
            if (n - 1) % 2 == 1
            else max(-0.5 * arm_heights[-1] + 0.5 * feed_w, min(0.5 * arm_heights[-1] - 0.5 * feed_w, -0.5 * arm_heights[-1] + tap_out))
        )

        copper_specs.insert(
            0,
            (
                "port_in",
                f"Port 1 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                (
                    (x_first_l - feed_l, y_tap_in - 0.5 * feed_w),
                    (x_first_l, y_tap_in - 0.5 * feed_w),
                    (x_first_l, y_tap_in + 0.5 * feed_w),
                    (x_first_l - feed_l, y_tap_in + 0.5 * feed_w),
                ),
            ),
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                (
                    (x_last_r, y_tap_out - 0.5 * feed_w),
                    (x_last_r + feed_l, y_tap_out - 0.5 * feed_w),
                    (x_last_r + feed_l, y_tap_out + 0.5 * feed_w),
                    (x_last_r, y_tap_out + 0.5 * feed_w),
                ),
            ),
        )

    return _finalize_microstrip_model(
        params=params,
        filter_kind="microstrip_hairpin",
        copper_specs=copper_specs,
        vias_xy_d=[],
        z0=z0,
        z1=z1,
        margin=margin,
    )


def _build_open_loop_microstrip(params: Microstrip3DParams) -> Filter3DModel:
    """Build square open-loop resonator filter (inline or folded CQ with electric/magnetic cross-coupling)."""
    n = params.order
    sub_h = params.substrate_height_mm
    cu_t = params.copper_thickness_mm
    z0, z1 = sub_h, sub_h + cu_t
    w = params.strip_widths_mm[0]
    feed_w = params.feed_width_mm
    feed_l = params.feed_length_mm
    margin = params.margin_mm
    gaps = params.gaps_mm[: n - 1]
    # Per-resonator open-loop side lengths: derive individual side_i from strip_lengths_mm[i]
    # whenever resonators are individually detuned (M_ii != 0 or ASM), otherwise honor open_loop_side_mm.
    raw_lens = list(params.strip_lengths_mm)
    has_detuned_lengths = len(raw_lens) >= n and (max(raw_lens[:n]) - min(raw_lens[:n])) > 1e-4
    if params.open_loop_side_mm is not None and params.open_loop_side_mm > 0.0 and not has_detuned_lengths:
        sides = [float(params.open_loop_side_mm)] * n
    else:
        sides = [
            max(3.5 * w, 0.25 * (float(raw_lens[min(i, len(raw_lens) - 1)]) + params.open_loop_gap_mm) + w)
            for i in range(n)
        ]
    cross_map: dict[tuple[int, int], tuple[float, bool]] = {}
    for ci, cj, cg, ce in getattr(params, "cross_coupling_gaps", ()):
        a_i, b_j = (min(int(ci), int(cj)), max(int(ci), int(cj)))
        if 1 <= a_i < b_j <= n and b_j - a_i >= 2 and float(cg) > 0.0:
            cross_map[(a_i, b_j)] = (float(cg), bool(ce))
    if not cross_map and params.cross_coupling_gap_mm is not None:
        if n == 3:
            cross_map[(1, 3)] = (float(params.cross_coupling_gap_mm), bool(params.cross_coupling_electric))
        elif n >= 4:
            cross_map[(1, n)] = (float(params.cross_coupling_gap_mm), bool(params.cross_coupling_electric))

    mc = max(0.0, float(params.miter_cut_mm))
    has_cross = bool(cross_map)
    use_folded_even = has_cross and n >= 4 and (n % 2 == 0)
    use_ct_triplet = has_cross and n == 3
    use_folded_odd = has_cross and n >= 5 and (n % 2 == 1)

    copper_specs: list[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]] = []
    centers: list[tuple[float, float]] = []

    if use_folded_even:
        n_cols = n // 2
        g_default = float(params.cross_coupling_gap_mm or gaps[0])
        g_mid = gaps[n_cols - 1]
        max_col_sides = [max(sides[c], sides[n - 1 - c]) for c in range(n_cols)]
        cur_x = 0.0
        col_xs = [0.0]
        for c in range(1, n_cols):
            cur_x += 0.5 * (max_col_sides[c - 1] + max_col_sides[c]) + gaps[c - 1]
            col_xs.append(cur_x)
        # Honor each cross-coupled column's independent gap & electric/magnetic orientation!
        col_gaps: list[float] = []
        col_elec: list[bool] = []
        for c in range(n_cols):
            pair_key = (c + 1, n - c)
            if c == n_cols - 1:
                col_gaps.append(g_mid)
                col_elec.append(bool(params.cross_coupling_electric))
            elif pair_key in cross_map:
                col_gaps.append(cross_map[pair_key][0])
                col_elec.append(cross_map[pair_key][1])
            else:
                col_gaps.append(max(g_default, g_mid))
                col_elec.append(bool(params.cross_coupling_electric))
        for i in range(n):
            si = sides[i]
            if i < n_cols:
                c = i
                cx = col_xs[c]
                cy = 0.5 * (col_gaps[c] + si)
                gdir = "bottom" if col_elec[c] else "top"
            else:
                c = n - 1 - i
                cx = col_xs[c]
                cy = -0.5 * (col_gaps[c] + si)
                gdir = "top" if col_elec[c] else "bottom"
            centers.append((cx, cy))
            copper_specs.append(
                (
                    f"open_loop_{i + 1}",
                    f"Open-Loop Resonator {i + 1} (Side={si:.2f}, W={w:.2f} mm)",
                    "copper_trace",
                    _open_loop_polygon(cx, cy, si, w, params.open_loop_gap_mm, gap_dir=gdir, miter=params.miter_cut_mm),
                )
            )
        # Input port on R1 left edge, Output port on RN left edge (folded CQ); honor independent I/O tap offsets!
        tap_lim_in = max(0.0, 0.5 * sides[0] - 0.5 * feed_w - 0.15 * w - mc)
        tap_lim_out = max(0.0, 0.5 * sides[-1] - 0.5 * feed_w - 0.15 * w - mc)
        raw_tap_in = (
            float(params.tap_offset_in_mm)
            if params.tap_offset_in_mm is not None and params.tap_offset_in_mm >= 0.0
            else (float(params.tap_offset_mm) if params.tap_offset_mm is not None else 0.0)
        )
        raw_tap_out = (
            float(params.tap_offset_out_mm)
            if params.tap_offset_out_mm is not None and params.tap_offset_out_mm >= 0.0
            else (float(params.tap_offset_mm) if params.tap_offset_mm is not None else 0.0)
        )
        tap_off_in = min(tap_lim_in, raw_tap_in)
        tap_off_out = min(tap_lim_out, raw_tap_out)
        # Shift tap from symmetry plane (cy) toward open-gap side for controlled Q_ext
        s_in = -1.0 if col_elec[0] else 1.0
        s_out = 1.0 if col_elec[0] else -1.0
        x_in = centers[0][0] - 0.5 * sides[0]
        y_in = centers[0][1] + s_in * tap_off_in
        x_out = centers[-1][0] - 0.5 * sides[-1]
        y_out = centers[-1][1] + s_out * tap_off_out
        x_port_edge = min(x_in, x_out) - feed_l
        copper_specs.insert(
            0,
            (
                "port_in",
                f"Port 1 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                ((x_port_edge, y_in - 0.5 * feed_w), (x_in, y_in - 0.5 * feed_w), (x_in, y_in + 0.5 * feed_w), (x_port_edge, y_in + 0.5 * feed_w)),
            ),
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                ((x_port_edge, y_out - 0.5 * feed_w), (x_out, y_out - 0.5 * feed_w), (x_out, y_out + 0.5 * feed_w), (x_port_edge, y_out + 0.5 * feed_w)),
            ),
        )
    elif use_ct_triplet:
        # Classic 3-pole Cascaded Triplet (CT) triangular open-loop topology:
        # R1 and R3 face horizontally across exact cross-coupling gap g_13; R2 sits centered above them.
        g_13, elec_13 = cross_map.get(
            (1, 3),
            (float(params.cross_coupling_gap_mm or gaps[0]), bool(params.cross_coupling_electric)),
        )
        s1, s2, s3 = sides[0], sides[1], sides[2]
        g_12_avg = 0.5 * (gaps[0] + gaps[1])
        x1 = -0.5 * (g_13 + s1)
        x3 = 0.5 * (g_13 + s3)
        y1 = 0.0
        y3 = 0.0
        x2 = 0.0
        y2 = 0.5 * max(s1, s3) + g_12_avg + 0.5 * s2
        gdir1 = "right" if elec_13 else "left"
        gdir3 = "left" if elec_13 else "right"
        gdir2 = "top"
        centers = [(x1, y1), (x2, y2), (x3, y3)]
        for idx_t, (cx_t, cy_t, s_t, gd_t) in enumerate(
            ((x1, y1, s1, gdir1), (x2, y2, s2, gdir2), (x3, y3, s3, gdir3))
        ):
            copper_specs.append(
                (
                    f"open_loop_{idx_t + 1}",
                    f"Open-Loop CT Resonator {idx_t + 1} (Side={s_t:.2f}, W={w:.2f} mm)",
                    "copper_trace",
                    _open_loop_polygon(cx_t, cy_t, s_t, w, params.open_loop_gap_mm, gap_dir=gd_t, miter=params.miter_cut_mm),
                )
            )
        tap_lim_in = max(0.0, 0.5 * s1 - 0.5 * feed_w - 0.15 * w - mc)
        tap_lim_out = max(0.0, 0.5 * s3 - 0.5 * feed_w - 0.15 * w - mc)
        raw_tap_in = (
            float(params.tap_offset_in_mm)
            if params.tap_offset_in_mm is not None and params.tap_offset_in_mm >= 0.0
            else (float(params.tap_offset_mm) if params.tap_offset_mm is not None else 0.0)
        )
        raw_tap_out = (
            float(params.tap_offset_out_mm)
            if params.tap_offset_out_mm is not None and params.tap_offset_out_mm >= 0.0
            else (float(params.tap_offset_mm) if params.tap_offset_mm is not None else 0.0)
        )
        # When magnetic cross-coupling puts open gaps on outer edges (gdir1='left', gdir3='right'),
        # offset tap safely onto solid lower arm so feed never bridges the open-loop gap.
        min_solid_off = 0.5 * params.open_loop_gap_mm + 0.5 * feed_w + 0.08 * w
        tap_off_in = min(tap_lim_in, max(min_solid_off, raw_tap_in) if not elec_13 else raw_tap_in)
        tap_off_out = min(tap_lim_out, max(min_solid_off, raw_tap_out) if not elec_13 else raw_tap_out)
        x_in = x1 - 0.5 * s1
        y_in = -tap_off_in
        x_out = x3 + 0.5 * s3
        y_out = -tap_off_out
        copper_specs.insert(
            0,
            (
                "port_in",
                f"Port 1 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                ((x_in - feed_l, y_in - 0.5 * feed_w), (x_in, y_in - 0.5 * feed_w), (x_in, y_in + 0.5 * feed_w), (x_in - feed_l, y_in + 0.5 * feed_w)),
            ),
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                ((x_out, y_out - 0.5 * feed_w), (x_out + feed_l, y_out - 0.5 * feed_w), (x_out + feed_l, y_out + 0.5 * feed_w), (x_out, y_out + 0.5 * feed_w)),
            ),
        )
    elif use_folded_odd:
        # Odd-order (N>=5) folded open-loop with apex turnaround resonator at the right end
        n_pairs = n // 2
        apex_idx = n_pairs
        g_default = float(params.cross_coupling_gap_mm or gaps[0])
        max_col_sides = [max(sides[c], sides[n - 1 - c]) for c in range(n_pairs)]
        cur_x = 0.0
        col_xs = [0.0]
        for c in range(1, n_pairs):
            cur_x += 0.5 * (max_col_sides[c - 1] + max_col_sides[c]) + gaps[c - 1]
            col_xs.append(cur_x)
        apex_x = col_xs[-1] + 0.5 * (max_col_sides[-1] + sides[apex_idx]) + 0.5 * (gaps[apex_idx - 1] + gaps[apex_idx])
        col_gaps = []
        col_elec = []
        for c in range(n_pairs):
            pk = (c + 1, n - c)
            if pk in cross_map:
                col_gaps.append(cross_map[pk][0])
                col_elec.append(cross_map[pk][1])
            else:
                col_gaps.append(g_default)
                col_elec.append(bool(params.cross_coupling_electric))
        for i in range(n):
            si = sides[i]
            if i < n_pairs:
                c = i
                cx, cy = col_xs[c], 0.5 * (col_gaps[c] + si)
                gdir = "bottom" if col_elec[c] else "top"
            elif i == apex_idx:
                cx, cy = apex_x, 0.0
                gdir = "right"
            else:
                c = n - 1 - i
                cx, cy = col_xs[c], -0.5 * (col_gaps[c] + si)
                gdir = "top" if col_elec[c] else "bottom"
            centers.append((cx, cy))
            copper_specs.append(
                (
                    f"open_loop_{i + 1}",
                    f"Open-Loop Resonator {i + 1} (Side={si:.2f}, W={w:.2f} mm)",
                    "copper_trace",
                    _open_loop_polygon(cx, cy, si, w, params.open_loop_gap_mm, gap_dir=gdir, miter=params.miter_cut_mm),
                )
            )
        tap_lim_in = max(0.0, 0.5 * sides[0] - 0.5 * feed_w - 0.15 * w - mc)
        tap_lim_out = max(0.0, 0.5 * sides[-1] - 0.5 * feed_w - 0.15 * w - mc)
        raw_tap_in = (
            float(params.tap_offset_in_mm)
            if params.tap_offset_in_mm is not None and params.tap_offset_in_mm >= 0.0
            else (float(params.tap_offset_mm) if params.tap_offset_mm is not None else 0.0)
        )
        raw_tap_out = (
            float(params.tap_offset_out_mm)
            if params.tap_offset_out_mm is not None and params.tap_offset_out_mm >= 0.0
            else (float(params.tap_offset_mm) if params.tap_offset_mm is not None else 0.0)
        )
        s_in = -1.0 if col_elec[0] else 1.0
        s_out = 1.0 if col_elec[0] else -1.0
        x_in = centers[0][0] - 0.5 * sides[0]
        y_in = centers[0][1] + s_in * min(tap_lim_in, raw_tap_in)
        x_out = centers[-1][0] - 0.5 * sides[-1]
        y_out = centers[-1][1] + s_out * min(tap_lim_out, raw_tap_out)
        x_port_edge = min(x_in, x_out) - feed_l
        copper_specs.insert(
            0,
            (
                "port_in",
                f"Port 1 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                ((x_port_edge, y_in - 0.5 * feed_w), (x_in, y_in - 0.5 * feed_w), (x_in, y_in + 0.5 * feed_w), (x_port_edge, y_in + 0.5 * feed_w)),
            ),
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                ((x_port_edge, y_out - 0.5 * feed_w), (x_out, y_out - 0.5 * feed_w), (x_out, y_out + 0.5 * feed_w), (x_port_edge, y_out + 0.5 * feed_w)),
            ),
        )
    else:
        cur_x = 0.0
        for i in range(n):
            si = sides[i]
            if i > 0:
                cur_x += 0.5 * (sides[i - 1] + si) + gaps[i - 1]
            gdir = "top" if i % 2 == 0 else "bottom"
            centers.append((cur_x, 0.0))
            copper_specs.append(
                (
                    f"open_loop_{i + 1}",
                    f"Open-Loop Resonator {i + 1} (Side={si:.2f}, W={w:.2f} mm)",
                    "copper_trace",
                    _open_loop_polygon(cur_x, 0.0, si, w, params.open_loop_gap_mm, gap_dir=gdir, miter=params.miter_cut_mm),
                )
            )
        tap_lim_in = max(0.0, 0.5 * sides[0] - 0.5 * feed_w - 0.15 * w - mc)
        tap_lim_out = max(0.0, 0.5 * sides[-1] - 0.5 * feed_w - 0.15 * w - mc)
        raw_tap_in = (
            float(params.tap_offset_in_mm)
            if params.tap_offset_in_mm is not None and params.tap_offset_in_mm >= 0.0
            else (float(params.tap_offset_mm) if params.tap_offset_mm is not None else 0.0)
        )
        raw_tap_out = (
            float(params.tap_offset_out_mm)
            if params.tap_offset_out_mm is not None and params.tap_offset_out_mm >= 0.0
            else (float(params.tap_offset_mm) if params.tap_offset_mm is not None else 0.0)
        )
        tap_off_in = min(tap_lim_in, raw_tap_in)
        tap_off_out = min(tap_lim_out, raw_tap_out)
        x_in = centers[0][0] - 0.5 * sides[0]
        y_in_il = tap_off_in
        x_out = centers[-1][0] + 0.5 * sides[-1]
        y_out_il = tap_off_out if ((n - 1) % 2 == 0) else -tap_off_out
        copper_specs.insert(
            0,
            (
                "port_in",
                f"Port 1 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                ((x_in - feed_l, y_in_il - 0.5 * feed_w), (x_in, y_in_il - 0.5 * feed_w), (x_in, y_in_il + 0.5 * feed_w), (x_in - feed_l, y_in_il + 0.5 * feed_w)),
            ),
        )
        copper_specs.append(
            (
                "port_out",
                f"Port 2 Tapped Feed (W={feed_w:.2f} mm)",
                "port",
                ((x_out, y_out_il - 0.5 * feed_w), (x_out + feed_l, y_out_il - 0.5 * feed_w), (x_out + feed_l, y_out_il + 0.5 * feed_w), (x_out, y_out_il + 0.5 * feed_w)),
            ),
        )

    return _finalize_microstrip_model(
        params=params,
        filter_kind="microstrip_open_loop",
        copper_specs=copper_specs,
        vias_xy_d=[],
        z0=z0,
        z1=z1,
        margin=margin,
    )


def _build_interdigital_microstrip(params: Microstrip3DParams) -> Filter3DModel:
    """Build alternating quarter-wave interdigital microstrip filter with real 3D copper ground vias."""
    n = params.order
    sub_h = params.substrate_height_mm
    cu_t = params.copper_thickness_mm
    z0, z1 = sub_h, sub_h + cu_t
    feed_w = params.feed_width_mm
    feed_l = params.feed_length_mm
    margin = params.margin_mm
    widths = params.strip_widths_mm[:n]
    lengths = params.strip_lengths_mm[:n]
    gaps = params.gaps_mm[: n - 1]
    via_d = max(0.15, float(params.ground_via_diameter_mm))

    copper_specs: list[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]] = []
    vias_xy_d: list[tuple[float, float, float]] = []

    cur_x = 0.0
    bar_xs: list[tuple[float, float]] = []
    for i in range(n):
        wi = widths[i]
        li = lengths[i]
        if i > 0:
            cur_x += gaps[i - 1]
        x_l = cur_x
        x_r = cur_x + wi
        cur_x = x_r
        bar_xs.append((x_l, x_r))
        y_b = -0.5 * li
        y_t = 0.5 * li
        copper_specs.append(
            (
                f"interdigital_{i + 1}",
                f"Interdigital Finger {i + 1} (W={wi:.2f}, L={li:.2f} mm)",
                "copper_trace",
                ((x_l, y_b), (x_r, y_b), (x_r, y_t), (x_l, y_t)),
            )
        )
        # Alternating grounded ends: even grounded at bottom (-Y), odd grounded at top (+Y)
        vy = (y_b + 0.5 * wi) if (i % 2 == 0) else (y_t - 0.5 * wi)
        vias_xy_d.append((0.5 * (x_l + x_r), vy, min(via_d, 0.78 * wi)))

    tap_default = (
        float(params.tap_offset_mm)
        if params.tap_offset_mm is not None and params.tap_offset_mm > 0.0
        else 0.25 * lengths[0]
    )
    tap_in = (
        float(params.tap_offset_in_mm)
        if params.tap_offset_in_mm is not None and params.tap_offset_in_mm > 0.0
        else tap_default
    )
    tap_out = (
        float(params.tap_offset_out_mm)
        if params.tap_offset_out_mm is not None and params.tap_offset_out_mm > 0.0
        else tap_default
    )
    y_in = max(-0.5 * lengths[0] + 0.5 * feed_w, min(0.5 * lengths[0] - 0.5 * feed_w, -0.5 * lengths[0] + tap_in))
    y_out = (
        max(-0.5 * lengths[-1] + 0.5 * feed_w, min(0.5 * lengths[-1] - 0.5 * feed_w, 0.5 * lengths[-1] - tap_out))
        if ((n - 1) % 2 == 1)
        else max(-0.5 * lengths[-1] + 0.5 * feed_w, min(0.5 * lengths[-1] - 0.5 * feed_w, -0.5 * lengths[-1] + tap_out))
    )
    x_l0 = bar_xs[0][0]
    x_rn = bar_xs[-1][1]
    copper_specs.insert(
        0,
        (
            "port_in",
            f"Port 1 Tapped Feed (W={feed_w:.2f} mm)",
            "port",
            ((x_l0 - feed_l, y_in - 0.5 * feed_w), (x_l0, y_in - 0.5 * feed_w), (x_l0, y_in + 0.5 * feed_w), (x_l0 - feed_l, y_in + 0.5 * feed_w)),
        ),
    )
    copper_specs.append(
        (
            "port_out",
            f"Port 2 Tapped Feed (W={feed_w:.2f} mm)",
            "port",
            ((x_rn, y_out - 0.5 * feed_w), (x_rn + feed_l, y_out - 0.5 * feed_w), (x_rn + feed_l, y_out + 0.5 * feed_w), (x_rn, y_out + 0.5 * feed_w)),
        ),
    )

    return _finalize_microstrip_model(
        params=params,
        filter_kind="microstrip_interdigital",
        copper_specs=copper_specs,
        vias_xy_d=vias_xy_d,
        z0=z0,
        z1=z1,
        margin=margin,
    )


def _build_stepped_lpf_microstrip(params: Microstrip3DParams) -> Filter3DModel:
    """Build cascaded high-Z/low-Z stepped-impedance microstrip lowpass filter."""
    n = params.order
    sub_h = params.substrate_height_mm
    cu_t = params.copper_thickness_mm
    z0, z1 = sub_h, sub_h + cu_t
    feed_w = params.feed_width_mm
    feed_l = params.feed_length_mm
    margin = params.margin_mm
    widths = params.strip_widths_mm[:n]
    lengths = params.strip_lengths_mm[:n]

    copper_specs: list[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]] = [
        (
            "port_in",
            f"Port 1 Microstrip Feed (W={feed_w:.2f} mm)",
            "port",
            ((-feed_l, -0.5 * feed_w), (0.0, -0.5 * feed_w), (0.0, 0.5 * feed_w), (-feed_l, 0.5 * feed_w)),
        )
    ]
    cur_x = 0.0
    for i in range(n):
        wi, li = widths[i], lengths[i]
        copper_specs.append(
            (
                f"lpf_section_{i + 1}",
                f"Stepped Section {i + 1} (W={wi:.2f}, L={li:.2f} mm)",
                "copper_trace",
                ((cur_x, -0.5 * wi), (cur_x + li, -0.5 * wi), (cur_x + li, 0.5 * wi), (cur_x, 0.5 * wi)),
            )
        )
        cur_x += li
    copper_specs.append(
        (
            "port_out",
            f"Port 2 Microstrip Feed (W={feed_w:.2f} mm)",
            "port",
            ((cur_x, -0.5 * feed_w), (cur_x + feed_l, -0.5 * feed_w), (cur_x + feed_l, 0.5 * feed_w), (cur_x, 0.5 * feed_w)),
        )
    )
    return _finalize_microstrip_model(
        params=params,
        filter_kind="microstrip_stepped_lpf",
        copper_specs=copper_specs,
        vias_xy_d=[],
        z0=z0,
        z1=z1,
        margin=margin,
    )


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


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    """Axis-aligned CCW rectangle polygon."""
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _build_stub_lc_microstrip(params: Microstrip3DParams) -> Filter3DModel:
    """T-shaped Stub-Loaded LC Resonator BPF (via-grounded inductive stem + wide open capacitive patch)."""
    n = params.order
    z0 = params.substrate_height_mm
    z1 = z0 + params.copper_thickness_mm
    w_feed = params.feed_width_mm
    l_feed = params.feed_length_mm
    via_d = max(0.12, float(params.ground_via_diameter_mm))

    copper_specs: list[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]] = []
    vias_xy_d: list[tuple[float, float, float]] = []

    res_x_centers: list[float] = []
    res_w_ind: list[float] = []
    res_w_cap: list[float] = []
    res_l_ind: list[float] = []
    res_l_cap: list[float] = []

    for i in range(n):
        st = params.stages[i] if i < len(params.stages) and isinstance(params.stages[i], dict) else {}
        l_tot = max(0.65, float(params.strip_lengths_mm[i]))
        w_ind = max(0.08, float(st.get("w_ind_mm", params.strip_widths_mm[i])))
        w_cap = max(w_ind, float(st.get("w_cap_mm", 1.85 * w_ind)))
        l_ind_s = float(st.get("l_ind_mm", 0.62 * l_tot))
        l_cap_s = float(st.get("l_cap_mm", 0.38 * l_tot))
        s_sum = max(1e-4, l_ind_s + l_cap_s)
        l_ind = max(0.30, l_tot * (l_ind_s / s_sum))
        l_cap = max(0.25, l_tot - l_ind)
        res_w_ind.append(w_ind)
        res_w_cap.append(w_cap)
        res_l_ind.append(l_ind)
        res_l_cap.append(l_cap)

    # Lay out T-resonators along +X with exact inter-head coupling gap g_i
    x_cursor = 0.0
    for i in range(n):
        xc = x_cursor + 0.5 * res_w_cap[i]
        res_x_centers.append(xc)
        if i < n - 1:
            g_i = max(0.05, float(params.gaps_mm[i]))
            x_cursor += res_w_cap[i] + g_i

    reconciled_stages: list[dict[str, Any]] = []
    for i in range(n):
        xc = res_x_centers[i]
        wi = res_w_ind[i]
        wc = res_w_cap[i]
        li = res_l_ind[i]
        lc = res_l_cap[i]
        if wc > wi + 1e-4:
            poly_t = (
                (xc - 0.5 * wi, 0.0),
                (xc + 0.5 * wi, 0.0),
                (xc + 0.5 * wi, li),
                (xc + 0.5 * wc, li),
                (xc + 0.5 * wc, li + lc),
                (xc - 0.5 * wc, li + lc),
                (xc - 0.5 * wc, li),
                (xc - 0.5 * wi, li),
            )
        else:
            poly_t = _rect_poly(xc - 0.5 * wi, 0.0, xc + 0.5 * wi, li + lc)
        copper_specs.append(
            (
                f"stub_lc_resonator_{i + 1}",
                f"Stub-LC Resonator {i + 1} (L_ind={li:.2f}, L_cap={lc:.2f}, W_cap={wc:.2f} mm)",
                "copper_trace",
                poly_t,
            )
        )
        # Plated ground via centered inside grounded stem foot
        v_eff = min(via_d, max(0.10, 0.78 * wi))
        vy = max(0.55 * v_eff, min(0.5 * wi, 0.35 * li))
        vias_xy_d.append((xc, vy, v_eff))
        st_base = dict(params.stages[i]) if i < len(params.stages) and isinstance(params.stages[i], dict) else {}
        st_base.update(
            {
                "index": i + 1,
                "role": "stub_lc_resonator",
                "width_mm": round(wi, 4),
                "w_ind_mm": round(wi, 4),
                "w_cap_mm": round(wc, 4),
                "l_ind_mm": round(li, 4),
                "l_cap_mm": round(lc, 4),
                "length_mm": round(li + lc, 4),
                "via_d_mm": round(v_eff, 4),
                "gap_next_mm": round(float(params.gaps_mm[i]), 4) if i < n - 1 and i < len(params.gaps_mm) else None,
            }
        )
        reconciled_stages.append(st_base)

    # Tapped 50-ohm I/O feeds connected cleanly to outer inductive stems without overlapping capacitive T-heads
    def _emit_stub_lc_port(
        *,
        port_id: str,
        port_num: int,
        t_raw: float | None,
        xc: float,
        wi: float,
        wc: float,
        li: float,
        vy: float,
        v_eff: float,
        is_left: bool,
    ) -> None:
        y_floor = max(vy + 0.55 * v_eff + 0.04, 0.14)
        y_ceil = max(y_floor + 0.10, li - 0.04)
        avail_h = y_ceil - y_floor
        val = float(t_raw) if t_raw is not None else (y_floor + 0.5 * avail_h)
        if avail_h >= w_feed:
            y_tap = max(y_floor + 0.5 * w_feed, min(y_ceil - 0.5 * w_feed, val))
            if is_left:
                x_stem = xc - 0.5 * wi
                x_outer = min(x_stem - l_feed, (xc - 0.5 * wc) - max(1.2, 0.6 * l_feed))
                poly_p = _rect_poly(x_outer, y_tap - 0.5 * w_feed, x_stem, y_tap + 0.5 * w_feed)
            else:
                x_stem = xc + 0.5 * wi
                x_outer = max(x_stem + l_feed, (xc + 0.5 * wc) + max(1.2, 0.6 * l_feed))
                poly_p = _rect_poly(x_stem, y_tap - 0.5 * w_feed, x_outer, y_tap + 0.5 * w_feed)
            copper_specs.append((port_id, f"Port {port_num} Tapped 50-Ohm Feed (tap={y_tap:.2f} mm)", "port", poly_p))
        else:
            # Compact high-f0 stem: stop full-width 50-Ohm launch strip outside the capacitive T-head X-span
            # and bridge into the stem with a slim tap neck strictly below the T-head bottom (y < li).
            w_neck = min(w_feed, max(0.10, 0.72 * avail_h))
            y_tap = max(y_floor + 0.5 * w_neck, min(y_ceil - 0.5 * w_neck, val))
            if is_left:
                x_stem = xc - 0.5 * wi
                x_step = min(x_stem - 0.15, (xc - 0.5 * max(wi, wc)) - 0.35)
                x_outer = x_step - l_feed
                copper_specs.append(
                    (port_id, f"Port {port_num} 50-Ohm Launch (tap={y_tap:.2f} mm)", "port", _rect_poly(x_outer, y_tap - 0.5 * w_feed, x_step, y_tap + 0.5 * w_feed))
                )
                copper_specs.append(
                    (f"{port_id}_tap_neck", f"Port {port_num} Tap Neck (W={w_neck:.2f} mm)", "copper_trace", _rect_poly(x_step, y_tap - 0.5 * w_neck, x_stem, y_tap + 0.5 * w_neck))
                )
            else:
                x_stem = xc + 0.5 * wi
                x_step = max(x_stem + 0.15, (xc + 0.5 * max(wi, wc)) + 0.35)
                x_outer = x_step + l_feed
                copper_specs.append(
                    (f"{port_id}_tap_neck", f"Port {port_num} Tap Neck (W={w_neck:.2f} mm)", "copper_trace", _rect_poly(x_stem, y_tap - 0.5 * w_neck, x_step, y_tap + 0.5 * w_neck))
                )
                copper_specs.append(
                    (port_id, f"Port {port_num} 50-Ohm Launch (tap={y_tap:.2f} mm)", "port", _rect_poly(x_step, y_tap - 0.5 * w_feed, x_outer, y_tap + 0.5 * w_feed))
                )

    _emit_stub_lc_port(
        port_id="port_1",
        port_num=1,
        t_raw=params.tap_offset_in_mm if params.tap_offset_in_mm is not None else params.tap_offset_mm,
        xc=res_x_centers[0],
        wi=res_w_ind[0],
        wc=res_w_cap[0],
        li=res_l_ind[0],
        vy=vias_xy_d[0][1],
        v_eff=vias_xy_d[0][2],
        is_left=True,
    )
    _emit_stub_lc_port(
        port_id="port_2",
        port_num=2,
        t_raw=params.tap_offset_out_mm if params.tap_offset_out_mm is not None else params.tap_offset_mm,
        xc=res_x_centers[-1],
        wi=res_w_ind[-1],
        wc=res_w_cap[-1],
        li=res_l_ind[-1],
        vy=vias_xy_d[-1][1],
        v_eff=vias_xy_d[-1][2],
        is_left=False,
    )

    return _finalize_microstrip_model(
        params=params,
        filter_kind="microstrip_stub_lc",
        copper_specs=copper_specs,
        vias_xy_d=vias_xy_d,
        z0=z0,
        z1=z1,
        margin=max(params.margin_mm, 3.0 * params.substrate_height_mm),
        stages_override=reconciled_stages,
    )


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


def _build_radial_stub_microstrip(params: Microstrip3DParams) -> Filter3DModel:
    """High-Z inductive microstrip lines cascaded with butterfly / single radial-stub shunt capacitors."""
    n = params.order
    z0 = params.substrate_height_mm
    z1 = z0 + params.copper_thickness_mm
    w_feed = params.feed_width_mm
    l_feed = params.feed_length_mm

    # Pre-resolve stage roles, widths, lengths, and non-overlapping fan angles for ALL stages (incl. idx=1 & n-1)
    stage_meta: list[dict[str, Any]] = []
    for idx in range(n):
        st = dict(params.stages[idx]) if idx < len(params.stages) and isinstance(params.stages[idx], dict) else {}
        is_cap = (idx % 2 == 1) or str(st.get("role", "")) == "radial_capacitor"
        w_i = max(0.08, float(params.strip_widths_mm[idx]))
        l_i = max(0.25, float(params.strip_lengths_mm[idx]))
        stage_meta.append(
            {
                "st": st,
                "is_cap": is_cap,
                "w_i": w_i,
                "l_i": l_i,
                "angle_deg": float(st.get("angle_deg", params.radial_angle_deg)),
                "butterfly": bool(st.get("butterfly", params.radial_butterfly)),
            }
        )

    # Guard EVERY radial capacitor fan against both left (idx-2) and right (idx+2) capacitor neighbors
    for idx in range(n):
        sm = stage_meta[idx]
        if not sm["is_cap"]:
            continue
        prev_w = stage_meta[idx - 1]["w_i"] if idx - 1 >= 0 else w_feed
        next_w = stage_meta[idx + 1]["w_i"] if idx + 1 < n else w_feed
        h_hub = max(prev_w, next_w, w_feed if (idx <= 1 or idx >= n - 1) else 0.12)
        w_neck = max(sm["w_i"], min(h_hub * 1.4, max(0.20, sm["w_i"])))
        sm["h_hub"] = h_hub
        sm["w_neck"] = w_neck

    for idx in range(n):
        sm = stage_meta[idx]
        if not sm["is_cap"]:
            continue
        r_out = sm["l_i"]
        w_neck = sm["w_neck"]
        ang = sm["angle_deg"]
        max_half_x = 1e9
        if idx - 2 >= 0 and stage_meta[idx - 2]["is_cap"]:
            l_prev = stage_meta[idx - 1]["l_i"]
            wn_prev = stage_meta[idx - 2]["w_neck"]
            max_half_x = min(max_half_x, max(0.22, 0.47 * (l_prev + 0.5 * (w_neck + wn_prev)) - 0.12))
        if idx + 2 < n and stage_meta[idx + 2]["is_cap"]:
            l_next = stage_meta[idx + 1]["l_i"]
            wn_next = stage_meta[idx + 2]["w_neck"]
            max_half_x = min(max_half_x, max(0.22, 0.47 * (l_next + 0.5 * (w_neck + wn_next)) - 0.12))
        if max_half_x < 1e8 and r_out * math.sin(math.radians(0.5 * ang)) > max_half_x and r_out > max_half_x:
            ang = max(25.0, math.degrees(2.0 * math.asin(min(0.95, max_half_x / r_out))))
        sm["angle_deg"] = ang

    # Ensure Port 1 feed line cleanly extends past the first radial fan if it flares into x < 0
    in_feed_l = l_feed
    if n >= 2 and stage_meta[1]["is_cap"]:
        ro_1 = stage_meta[1]["l_i"]
        ang_1 = stage_meta[1]["angle_deg"]
        x_mid_1 = stage_meta[0]["l_i"] + 0.5 * stage_meta[1]["w_neck"]
        overhang_in = ro_1 * math.sin(math.radians(0.5 * ang_1)) - x_mid_1
        if overhang_in > 0.0:
            in_feed_l = max(l_feed, overhang_in + 1.2)

    copper_specs: list[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]] = [
        ("port_1", "Port 1 50-Ohm Feed", "port", _rect_poly(-in_feed_l, -0.5 * w_feed, 0.0, 0.5 * w_feed)),
    ]

    x_cur = 0.0
    reconciled_stages: list[dict[str, Any]] = []
    for idx, sm in enumerate(stage_meta):
        w_i = sm["w_i"]
        l_i = sm["l_i"]
        st_rec = dict(sm["st"])
        if not sm["is_cap"]:
            copper_specs.append(
                (
                    f"ind_line_{idx + 1}",
                    f"Series Inductive Line {idx + 1} (W={w_i:.3f}, L={l_i:.2f} mm)",
                    "copper_trace",
                    _rect_poly(x_cur, -0.5 * w_i, x_cur + l_i, 0.5 * w_i),
                )
            )
            x_cur += l_i
            st_rec.update(
                {
                    "index": idx + 1,
                    "role": "inductor",
                    "width_mm": round(w_i, 4),
                    "length_mm": round(l_i, 4),
                }
            )
        else:
            h_hub = sm["h_hub"]
            w_neck = sm["w_neck"]
            angle_deg = sm["angle_deg"]
            butterfly = sm["butterfly"]
            r_out = l_i
            copper_specs.append(
                (
                    f"radial_hub_{idx + 1}",
                    f"Radial Stub Junction {idx + 1} (W_neck={w_neck:.3f} mm)",
                    "copper_trace",
                    _rect_poly(x_cur, -0.5 * h_hub, x_cur + w_neck, 0.5 * h_hub),
                )
            )
            x_mid = x_cur + 0.5 * w_neck
            copper_specs.append(
                (
                    f"radial_stub_{idx + 1}_top",
                    f"Radial Stub Cap {idx + 1} +Y (r_o={r_out:.2f} mm, alpha={angle_deg:.1f} deg)",
                    "copper_trace",
                    _radial_fan_poly(x_mid, 0.5 * h_hub, w_neck, r_out, angle_deg, sign_y=1.0),
                )
            )
            if butterfly:
                copper_specs.append(
                    (
                        f"radial_stub_{idx + 1}_bot",
                        f"Radial Stub Cap {idx + 1} -Y (r_o={r_out:.2f} mm, alpha={angle_deg:.1f} deg)",
                        "copper_trace",
                        _radial_fan_poly(x_mid, -0.5 * h_hub, w_neck, r_out, angle_deg, sign_y=-1.0),
                    )
                )
            x_cur += w_neck
            st_rec.update(
                {
                    "index": idx + 1,
                    "role": "radial_capacitor",
                    "width_mm": round(w_neck, 4),
                    "length_mm": round(r_out, 4),
                    "r_outer_mm": round(r_out, 4),
                    "angle_deg": round(angle_deg, 2),
                    "butterfly": bool(butterfly),
                }
            )
        reconciled_stages.append(st_rec)

    # Ensure Port 2 feed line cleanly extends past the final radial fan (both even-order and odd-order LPFs)
    out_feed_l = l_feed
    if n >= 2 and stage_meta[-1]["is_cap"]:
        last_ro = stage_meta[-1]["l_i"]
        last_ang = stage_meta[-1]["angle_deg"]
        out_feed_l = max(l_feed, last_ro * math.sin(math.radians(0.5 * last_ang)) + 1.2)
    elif n >= 3 and stage_meta[-2]["is_cap"]:
        ro_prev = stage_meta[-2]["l_i"]
        ang_prev = stage_meta[-2]["angle_deg"]
        dist_to_port2 = stage_meta[-1]["l_i"] + 0.5 * stage_meta[-2]["w_neck"]
        overhang_out = ro_prev * math.sin(math.radians(0.5 * ang_prev)) - dist_to_port2
        if overhang_out > 0.0:
            out_feed_l = max(l_feed, overhang_out + 1.2)

    copper_specs.append(
        ("port_2", "Port 2 50-Ohm Feed", "port", _rect_poly(x_cur, -0.5 * w_feed, x_cur + out_feed_l, 0.5 * w_feed)),
    )
    return _finalize_microstrip_model(
        params=params,
        filter_kind="microstrip_radial_stub",
        copper_specs=copper_specs,
        vias_xy_d=(),
        z0=z0,
        z1=z1,
        margin=max(params.margin_mm, 3.0 * params.substrate_height_mm),
        stages_override=reconciled_stages,
    )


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


def _build_spiral_lc_microstrip(params: Microstrip3DParams) -> Filter3DModel:
    """Semi-lumped LC LPF: alternating T-shaped shunt open-stubs (default) OR planar ring-loop inductors."""
    n = params.order
    z0 = params.substrate_height_mm
    z1 = z0 + params.copper_thickness_mm
    w_feed = params.feed_width_mm
    l_feed = params.feed_length_mm

    is_t_stub = params.spiral_shape == "t_stub" or any(
        isinstance(st, dict) and str(st.get("role", "")) == "t_stub_capacitor"
        for st in (params.stages or ())
    )

    if is_t_stub:
        # Classic Semi-Lumped T-Stub LC Lowpass Filter:
        # 50-Ohm feed -> horizontal narrow high-Z inductive main line -> alternating +Y / -Y
        # T-shaped shunt open-circuited capacitive stubs (narrow vertical neck + wide rectangular patch)
        stage_meta: list[dict[str, Any]] = []
        for idx in range(n):
            st = dict(params.stages[idx]) if idx < len(params.stages) and isinstance(params.stages[idx], dict) else {}
            is_cap = (idx % 2 == 1) or str(st.get("role", "")) == "t_stub_capacitor"
            w_i = max(0.08, float(params.strip_widths_mm[idx]))
            l_i = max(0.22, float(params.strip_lengths_mm[idx]))
            stage_meta.append({"st": st, "is_cap": is_cap, "w_i": w_i, "l_i": l_i})

        # Compute main-line inductive width for seamless T-junction hubs
        ind_ws = [sm["w_i"] for sm in stage_meta if not sm["is_cap"]]
        w_main_nom = ind_ws[0] if ind_ws else max(0.12, 0.35 * w_feed)
        min_clr_cad = max(0.25, float(getattr(params, "min_gap_mm", 0.08) or 0.08) + 0.15)

        for idx, sm in enumerate(stage_meta):
            if not sm["is_cap"]:
                continue
            st = sm["st"]
            prev_w = stage_meta[idx - 1]["w_i"] if idx - 1 >= 0 else w_main_nom
            next_w = stage_meta[idx + 1]["w_i"] if idx + 1 < n else w_main_nom
            h_hub = max(prev_w, next_w, 0.10)
            w_neck = max(0.08, float(st.get("w_neck_mm", h_hub)))
            w_patch = max(w_neck + 0.16, float(st.get("w_patch_mm", sm["w_i"])))
            l_patch = max(0.22, sm["l_i"])
            raw_ln = float(st.get("l_neck_mm", max(0.5 * w_feed + 0.35, 1.2)))
            sm["h_hub"] = h_hub
            sm["w_neck"] = w_neck
            sm["l_neck"] = max(0.25, raw_ln)
            sm["w_patch"] = w_patch
            sm["l_patch"] = l_patch
            sm["ln_clamped"] = False

        # Precompute exact X-positions & enforce zero polygon overlap against Port 1/2 and same-side stubs
        x_scan = 0.0
        stub_ord = 0
        side_stubs: dict[int, list[tuple[int, float]]] = {1: [], -1: []}
        for idx, sm in enumerate(stage_meta):
            if not sm["is_cap"]:
                x_scan += sm["l_i"]
            else:
                x_mid_s = x_scan + 0.5 * sm["w_neck"]
                sm["x_mid_est"] = x_mid_s
                sgn = 1 if (stub_ord % 2 == 0) else -1
                sm["sign_y"] = float(sgn)
                side_stubs[sgn].append((idx, x_mid_s))
                stub_ord += 1
                x_scan += sm["w_neck"]
        x_total_main = x_scan

        # Guard same-side adjacent T-stubs against horizontal patch overlap (e.g., N>=7 aggressive manual inputs)
        for sgn_list in side_stubs.values():
            for pair_i in range(len(sgn_list) - 1):
                i_a, xm_a = sgn_list[pair_i]
                i_b, xm_b = sgn_list[pair_i + 1]
                avail_span = max(0.20, (xm_b - xm_a) - min_clr_cad)
                half_sum = 0.5 * (stage_meta[i_a]["w_patch"] + stage_meta[i_b]["w_patch"])
                if half_sum > avail_span:
                    shrink_ratio = avail_span / max(half_sum, 1e-6)
                    for i_s in (i_a, i_b):
                        wn_s = stage_meta[i_s]["w_neck"]
                        stage_meta[i_s]["w_patch"] = max(wn_s + 0.12, stage_meta[i_s]["w_patch"] * shrink_ratio)

        # Ensure any stub whose patch horizontally overhangs Port 1 (x<=min_clr) or Port 2 (x>=x_total-min_clr)
        # clears the 50-Ohm feed pad vertically, and extend feed pads cleanly past any overhang
        in_feed_l = l_feed
        out_feed_l = l_feed
        for idx, sm in enumerate(stage_meta):
            if not sm["is_cap"]:
                continue
            xm = sm["x_mid_est"]
            hw = 0.5 * sm["w_patch"]
            overhangs_in = (xm - hw) < min_clr_cad
            overhangs_out = (xm + hw) > (x_total_main - min_clr_cad)
            if overhangs_in or overhangs_out or idx <= 1 or idx >= n - 2:
                min_ln_port = max(0.30, 0.5 * w_feed - 0.5 * sm["h_hub"] + min_clr_cad)
                if sm["l_neck"] < min_ln_port - 1e-6:
                    sm["l_neck"] = min_ln_port
                    sm["ln_clamped"] = True
            if (hw - xm) > 0.0:
                in_feed_l = max(in_feed_l, (hw - xm) + 1.0)
            if (xm + hw - x_total_main) > 0.0:
                out_feed_l = max(out_feed_l, (xm + hw - x_total_main) + 1.0)

        copper_specs: list[tuple[str, str, PartCategory, tuple[tuple[float, float], ...]]] = [
            ("port_1", "Port 1 50-Ohm Feed", "port", _rect_poly(-in_feed_l, -0.5 * w_feed, 0.0, 0.5 * w_feed)),
        ]
        x_cur = 0.0
        reconciled_stages: list[dict[str, Any]] = []
        for idx, sm in enumerate(stage_meta):
            st_rec = dict(sm["st"])
            if not sm["is_cap"]:
                w_i = sm["w_i"]
                l_i = sm["l_i"]
                copper_specs.append(
                    (
                        f"ind_line_{idx + 1}",
                        f"Series Inductive Line {idx + 1} (W={w_i:.3f}, L={l_i:.2f} mm)",
                        "copper_trace",
                        _rect_poly(x_cur, -0.5 * w_i, x_cur + l_i, 0.5 * w_i),
                    )
                )
                x_cur += l_i
                st_rec.update(
                    {
                        "index": idx + 1,
                        "role": "inductor",
                        "shape": "t_stub",
                        "width_mm": round(w_i, 4),
                        "length_mm": round(l_i, 4),
                    }
                )
            else:
                h_hub = sm["h_hub"]
                w_neck = sm["w_neck"]
                l_neck = sm["l_neck"]
                w_patch = sm["w_patch"]
                l_patch = sm["l_patch"]
                sign_y = sm["sign_y"]
                copper_specs.append(
                    (
                        f"t_stub_hub_{idx + 1}",
                        f"T-Stub Main-Line Junction {idx + 1} (W={w_neck:.3f} mm)",
                        "copper_trace",
                        _rect_poly(x_cur, -0.5 * h_hub, x_cur + w_neck, 0.5 * h_hub),
                    )
                )
                x_mid = x_cur + 0.5 * w_neck
                dir_tag = "+Y" if sign_y > 0.0 else "-Y"
                copper_specs.append(
                    (
                        f"t_stub_cap_{idx + 1}",
                        f"T-Stub Shunt Cap {idx + 1} {dir_tag} (Wn={w_neck:.2f}, Ln={l_neck:.2f}, Wp={w_patch:.2f}, Lp={l_patch:.2f} mm)",
                        "copper_trace",
                        _t_stub_poly(x_mid, 0.5 * h_hub, w_neck, l_neck, w_patch, l_patch, sign_y=sign_y),
                    )
                )
                x_cur += w_neck
                if sm["ln_clamped"] and st_rec.get("z_neck_ohm") and st_rec.get("z_ohm"):
                    # Recompute physical f_tz_mhz so exported stage metadata matches the adjusted neck length
                    zn = float(st_rec["z_neck_ohm"])
                    zp = float(st_rec["z_ohm"])
                    er_n = max(1.0, float(st_rec.get("er_eff_neck", params.substrate_er)))
                    er_p = max(1.0, float(st_rec.get("er_eff", params.substrate_er)))
                    dr_o = float(st_rec.get("dr_open_mm", 0.0))
                    c0_mm = 299_792.458
                    # Scan for first denominator zero of Zp*cos(th_p)*cos(th_n) - Zn*sin(th_p)*sin(th_n) = 0
                    f_ref = float(st_rec.get("f_tz_mhz") or 0.0)
                    f_phys = c0_mm / max(0.5, 2.0 * math.sqrt(min(er_n, er_p)) * max(l_neck + l_patch + dr_o, 0.25))
                    f_hi = max(500.0, 2.5 * f_ref, 2.0 * f_phys)
                    n_grid = 400
                    f_lo = min(50.0, 0.05 * f_hi)
                    f_prev = f_lo
                    d_prev = zp
                    for k_g in range(1, n_grid + 1):
                        f_c = f_lo + (f_hi - f_lo) * (k_g / n_grid)
                        om = 2.0 * math.pi * f_c / c0_mm
                        tn = om * math.sqrt(er_n) * l_neck
                        tp = om * math.sqrt(er_p) * (l_patch + dr_o)
                        d_cur = zp * math.cos(tp) * math.cos(tn) - zn * math.sin(tp) * math.sin(tn)
                        if d_prev > 0.0 >= d_cur:
                            frac = d_prev / max(d_prev - d_cur, 1e-12)
                            st_rec["f_tz_mhz"] = round(f_prev + frac * (f_c - f_prev), 1)
                            break
                        f_prev, d_prev = f_c, d_cur
                st_rec.update(
                    {
                        "index": idx + 1,
                        "role": "t_stub_capacitor",
                        "shape": "t_stub",
                        "width_mm": round(w_patch, 4),
                        "length_mm": round(l_patch, 4),
                        "w_neck_mm": round(w_neck, 4),
                        "l_neck_mm": round(l_neck, 4),
                        "w_patch_mm": round(w_patch, 4),
                        "l_patch_mm": round(l_patch, 4),
                    }
                )
            reconciled_stages.append(st_rec)

        copper_specs.append(
            ("port_2", "Port 2 50-Ohm Feed", "port", _rect_poly(x_cur, -0.5 * w_feed, x_cur + out_feed_l, 0.5 * w_feed)),
        )
        return _finalize_microstrip_model(
            params=params,
            filter_kind="microstrip_spiral_lc",
            copper_specs=copper_specs,
            vias_xy_d=(),
            z0=z0,
            z1=z1,
            margin=max(params.margin_mm, 3.0 * params.substrate_height_mm),
            stages_override=reconciled_stages,
        )

    copper_specs = [
        ("port_1", "Port 1 50-Ohm Feed", "port", _rect_poly(-l_feed, -0.5 * w_feed, 0.0, 0.5 * w_feed)),
    ]

    x_cur = 0.0
    loop_count = 0
    reconciled_stages: list[dict[str, Any]] = []
    for idx in range(n):
        st = dict(params.stages[idx]) if idx < len(params.stages) and isinstance(params.stages[idx], dict) else {}
        is_cap = (idx % 2 == 1) or str(st.get("role", "")) == "capacitor"
        w_i = max(0.08, float(params.strip_widths_mm[idx]))
        l_i = max(0.30, float(params.strip_lengths_mm[idx]))

        if not is_cap:
            shape = str(st.get("shape", params.spiral_shape))
            d_out = max(2.6 * w_i, l_i)
            d_in = max(0.25 * w_i, d_out - 2.0 * w_i)
            l_lead = max(0.35, 1.2 * w_i, 0.5 * params.substrate_height_mm)
            # Alternate +Y and -Y loop orientation to reduce mutual magnetic crosstalk
            sign_y = 1.0 if (loop_count % 2 == 0) else -1.0
            loop_count += 1
            poly_ring = _planar_ring_loop_poly(x_cur, d_out, w_i, shape=shape, sign_y=sign_y, l_lead=l_lead)
            copper_specs.append(
                (
                    f"loop_inductor_{idx + 1}",
                    f"Planar {shape.title()} Ring Inductor {idx + 1} (D_out={d_out:.2f}, W={w_i:.3f} mm)",
                    "copper_trace",
                    poly_ring,
                )
            )
            x_cur += d_out + 2.0 * l_lead
            st.update(
                {
                    "index": idx + 1,
                    "role": "loop_inductor",
                    "shape": shape,
                    "width_mm": round(w_i, 4),
                    "length_mm": round(d_out, 4),
                    "d_out_mm": round(d_out, 4),
                    "d_in_mm": round(d_in, 4),
                    "l_lead_mm": round(l_lead, 4),
                }
            )
        else:
            copper_specs.append(
                (
                    f"shunt_cap_pad_{idx + 1}",
                    f"Shunt Capacitive Patch {idx + 1} (W={w_i:.2f}, L={l_i:.2f} mm)",
                    "copper_trace",
                    _rect_poly(x_cur, -0.5 * w_i, x_cur + l_i, 0.5 * w_i),
                )
            )
            x_cur += l_i
            st.update(
                {
                    "index": idx + 1,
                    "role": "capacitor",
                    "width_mm": round(w_i, 4),
                    "length_mm": round(l_i, 4),
                }
            )
        reconciled_stages.append(st)

    copper_specs.append(
        ("port_2", "Port 2 50-Ohm Feed", "port", _rect_poly(x_cur, -0.5 * w_feed, x_cur + l_feed, 0.5 * w_feed)),
    )
    return _finalize_microstrip_model(
        params=params,
        filter_kind="microstrip_spiral_lc",
        copper_specs=copper_specs,
        vias_xy_d=(),
        z0=z0,
        z1=z1,
        margin=max(params.margin_mm, 3.0 * params.substrate_height_mm),
        stages_override=reconciled_stages,
    )


def microstrip_params_from_synth(synth: Any) -> Microstrip3DParams:
    """Convert a ``PlanarFilterSynthResult`` directly into a ``Microstrip3DParams`` CAD blueprint."""
    style_map = {
        "microstrip_coupled_line": "coupled_line",
        "microstrip_hairpin": "hairpin",
        "microstrip_open_loop": "open_loop",
        "microstrip_interdigital": "interdigital",
        "microstrip_stub_lc": "stub_lc",
        "microstrip_stepped_lpf": "stepped_lpf",
        "microstrip_radial_stub": "radial_stub",
        "microstrip_spiral_lc": "spiral_lc",
    }
    style = style_map.get(str(synth.filter_kind), "coupled_line")
    sub = synth.substrate
    stages = list(synth.stages or ())
    if style in ("coupled_line", "stepped_lpf", "radial_stub", "spiral_lc") and stages:
        strip_widths = tuple(float(st["width_mm"]) for st in stages)
        strip_lengths = tuple(float(st["length_mm"]) for st in stages)
        gaps = tuple(float(st.get("gap_mm", 0.25)) for st in stages) if style == "coupled_line" else ()
    else:
        strip_widths = tuple(float(synth.resonator_width_mm) for _ in synth.resonator_lengths_mm)
        strip_lengths = tuple(float(v) for v in synth.resonator_lengths_mm)
        gaps = tuple(float(g) for g in synth.coupling_gaps_mm)

    radial_angle = 60.0
    radial_bfly = True
    spiral_sh: Literal["t_stub", "square", "octagonal"] = "t_stub"
    for st in stages:
        if st.get("angle_deg") is not None:
            radial_angle = float(st["angle_deg"])
        if st.get("butterfly") is not None:
            radial_bfly = bool(st["butterfly"])
        if st.get("shape") in ("t_stub", "square", "octagonal"):
            spiral_sh = st["shape"]

    cross_gap: float | None = None
    cross_elec = True
    if synth.cross_coupling_pairs:
        cp0 = synth.cross_coupling_pairs[0]
        cross_gap = float(cp0.get("gap_mm", 0.40))
        cmode = str(cp0.get("coupling_mode", cp0.get("coupling_type", "electric"))).lower()
        cross_elec = "magnetic" not in cmode

    shield = synth.shield_enclosure_mm
    return Microstrip3DParams(
        order=int(synth.order),
        style=style,  # type: ignore[arg-type]
        substrate_er=float(sub["er"]),
        substrate_tan_d=float(sub["tan_d"]),
        substrate_height_mm=float(sub["height_mm"]),
        copper_thickness_mm=float(sub["copper_thickness_mm"]),
        substrate_preset=str(sub.get("preset_id", "custom")),
        roughness_rq_um=float(sub.get("roughness_rq_um", 0.60)),
        z0_ohm=float(synth.z0_ohm),
        strip_widths_mm=strip_widths,
        strip_lengths_mm=strip_lengths,
        gaps_mm=gaps,
        feed_width_mm=float(synth.feed_width_mm),
        feed_length_mm=float(synth.feed_length_mm),
        margin_mm=max(2.0, 3.5 * float(sub["height_mm"])),
        miter_cut_mm=float(synth.miter_cut_mm),
        tap_offset_mm=float(synth.tap_offset_mm) if synth.tap_offset_mm is not None else None,
        tap_offset_in_mm=float(getattr(synth, "tap_offset_in_mm", None))
        if getattr(synth, "tap_offset_in_mm", None) is not None
        else None,
        tap_offset_out_mm=float(getattr(synth, "tap_offset_out_mm", None))
        if getattr(synth, "tap_offset_out_mm", None) is not None
        else None,
        feed_mode=(
            "tapped"
            if str(getattr(synth, "feed_mode", "")).lower() == "tapped"
            else ("coupled" if str(getattr(synth, "feed_mode", "")).lower() == "coupled" else ("coupled" if style == "coupled_line" else "tapped"))
        ),
        io_coupled_gap_mm=(
            float(getattr(synth, "io_coupled_gap_in_mm", None))
            if (
                str(getattr(synth, "feed_mode", "")).lower() == "coupled"
                or (not getattr(synth, "feed_mode", None) and style == "coupled_line")
            )
            and getattr(synth, "io_coupled_gap_in_mm", None) is not None
            else None
        ),
        io_coupled_gap_out_mm=(
            float(getattr(synth, "io_coupled_gap_out_mm", None))
            if (
                str(getattr(synth, "feed_mode", "")).lower() == "coupled"
                or (not getattr(synth, "feed_mode", None) and style == "coupled_line")
            )
            and getattr(synth, "io_coupled_gap_out_mm", None) is not None
            else None
        ),
        ground_via_diameter_mm=float(synth.ground_via_diameter_mm or 0.30),
        open_loop_side_mm=float(synth.open_loop_side_mm) if synth.open_loop_side_mm is not None else None,
        open_loop_gap_mm=float(synth.open_loop_gap_mm or 0.30),
        cross_coupling_gap_mm=cross_gap,
        cross_coupling_electric=cross_elec,
        cross_coupling_gaps=tuple(
            (
                int(cp["i"]),
                int(cp["j"]),
                float(cp.get("gap_mm", 0.40)),
                "magnetic" not in str(cp.get("coupling_mode", cp.get("coupling_type", "electric"))).lower(),
            )
            for cp in (getattr(synth, "cross_coupling_pairs", None) or ())
            if isinstance(cp, dict) and "i" in cp and "j" in cp
        ),
        shield_enabled=bool(shield is not None),
        shield_air_height_mm=float(shield["air_height_mm"]) if shield else 6.0,
        radial_angle_deg=radial_angle,
        radial_butterfly=radial_bfly,
        spiral_shape=spiral_sh,
        stages=tuple(dict(s) for s in stages),
    )


def build_microstrip_filter_model(params: Microstrip3DParams) -> Filter3DModel:
    """Build parametric 3D microstrip filter solid model across all 8 supported topologies."""
    if not isinstance(params, Microstrip3DParams):
        raise TypeError("params must be an instance of Microstrip3DParams.")
    if params.style == "hairpin":
        return _build_hairpin_microstrip(params)
    if params.style == "open_loop":
        return _build_open_loop_microstrip(params)
    if params.style == "interdigital":
        return _build_interdigital_microstrip(params)
    if params.style == "stub_lc":
        return _build_stub_lc_microstrip(params)
    if params.style == "stepped_lpf":
        return _build_stepped_lpf_microstrip(params)
    if params.style == "radial_stub":
        return _build_radial_stub_microstrip(params)
    if params.style == "spiral_lc":
        return _build_spiral_lc_microstrip(params)
    return _build_coupled_line_microstrip(params)
