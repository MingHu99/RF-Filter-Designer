"""Parametric 3D microstrip bandpass filter builders."""

from __future__ import annotations

from typing import Any

from bridge_em.geometry_3d import Filter3DModel, Microstrip3DParams, PartCategory
from bridge_em.microstrip_3d_common import (
    _finalize_microstrip_model,
    _mitered_u_polygon,
    _open_loop_polygon,
    _rect_poly,
)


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
        # Both feeds start at the left. Walk each row independently so each
        # horizontal gap measures edge-to-edge distance even after detuning.
        row_x = [0.0] * n
        for c in range(1, n_cols):
            bottom = n - 1 - c
            row_x[c] = row_x[c - 1] + 0.5 * (sides[c - 1] + sides[c]) + gaps[c - 1]
            row_x[bottom] = (
                row_x[bottom + 1] + 0.5 * (sides[bottom + 1] + sides[bottom]) + gaps[bottom]
            )
        # Honor each cross-coupled column's independent gap & electric/magnetic orientation!
        col_gaps: list[float] = []
        col_elec: list[bool] = []
        for c in range(n_cols):
            pair_key = (c + 1, n - c)
            if c == n_cols - 1:
                col_gaps.append(g_mid)
                # Main-line turnaround pair (n/2, n/2+1) couples magnetically across
                # facing closed backs (M_{n/2,n/2+1} > 0), opposite to electric M_{1,n} < 0.
                col_elec.append(False)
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
                cx = row_x[i]
                cy = 0.5 * (col_gaps[c] + si)
                gdir = "bottom" if col_elec[c] else "top"
            else:
                c = n - 1 - i
                cx = row_x[i]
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
        # Input port on R1, Output port on RN (folded CQ); honor independent I/O tap offsets!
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
        x_in = centers[0][0] - 0.5 * sides[0]
        x_out = centers[-1][0] - 0.5 * sides[-1]
        x_port_edge = min(x_in, x_out) - feed_l
        if col_elec[0]:
            # Electric column-0 cross-coupling (open gaps facing inward across Y=0; outer +Y/-Y closed backs unobstructed):
            # Parameterize tap_offset continuously from the closed-back voltage node (t=0 at x=cx, M_S1=0)
            # outward along the closed back [0, back_span] via a 50-Ohm L-riser, then down the outer
            # vertical side arm (back_span, back_span + 2*tap_lim] so d(|M_S1|)/d(tap_offset) > 0 everywhere.
            back_span_in = max(0.0, 0.5 * (sides[0] - feed_w))
            back_span_out = max(0.0, 0.5 * (sides[-1] - feed_w))
            tap_off_in = min(back_span_in + 2.0 * tap_lim_in, max(0.0, raw_tap_in))
            tap_off_out = min(back_span_out + 2.0 * tap_lim_out, max(0.0, raw_tap_out))
            tap_clr = max(0.85, 2.0 * sub_h)

            if tap_off_in <= back_span_in + 1e-9:
                x_tap_in = centers[0][0] - tap_off_in
                y_r1_top = centers[0][1] + 0.5 * sides[0]
                y_feed_in_bot = y_r1_top + tap_clr
                y_feed_in_top = y_feed_in_bot + feed_w
                y_attach_in = max(y_r1_top - 0.85 * w, y_r1_top - mc - 0.02)
                copper_specs.insert(
                    0,
                    (
                        "port_in",
                        f"Port 1 Tapped Feed (W={feed_w:.2f}, t_in={tap_off_in:.2f} mm)",
                        "port",
                        (
                            (x_port_edge, y_feed_in_bot),
                            (x_tap_in + 0.5 * feed_w, y_feed_in_bot),
                            (x_tap_in + 0.5 * feed_w, y_feed_in_top),
                            (x_port_edge, y_feed_in_top),
                        ),
                    ),
                )
                copper_specs.insert(
                    1,
                    (
                        "tap_riser_in",
                        f"Port 1 Tap Riser (t_in={tap_off_in:.2f} mm)",
                        "copper_trace",
                        (
                            (x_tap_in - 0.5 * feed_w, y_attach_in),
                            (x_tap_in + 0.5 * feed_w, y_attach_in),
                            (x_tap_in + 0.5 * feed_w, y_feed_in_bot),
                            (x_tap_in - 0.5 * feed_w, y_feed_in_bot),
                        ),
                    ),
                )
            else:
                u_in = min(2.0 * tap_lim_in, tap_off_in - back_span_in)
                y_in = centers[0][1] + tap_lim_in - u_in
                copper_specs.insert(
                    0,
                    (
                        "port_in",
                        f"Port 1 Tapped Feed (W={feed_w:.2f}, t_in={tap_off_in:.2f} mm)",
                        "port",
                        (
                            (x_port_edge, y_in - 0.5 * feed_w),
                            (x_in, y_in - 0.5 * feed_w),
                            (x_in, y_in + 0.5 * feed_w),
                            (x_port_edge, y_in + 0.5 * feed_w),
                        ),
                    ),
                )

            if tap_off_out <= back_span_out + 1e-9:
                x_tap_out = centers[-1][0] - tap_off_out
                y_rn_bot = centers[-1][1] - 0.5 * sides[-1]
                y_feed_out_top = y_rn_bot - tap_clr
                y_feed_out_bot = y_feed_out_top - feed_w
                y_attach_out = min(y_rn_bot + 0.85 * w, y_rn_bot + mc + 0.02)
                copper_specs.append(
                    (
                        "tap_riser_out",
                        f"Port 2 Tap Riser (t_out={tap_off_out:.2f} mm)",
                        "copper_trace",
                        (
                            (x_tap_out - 0.5 * feed_w, y_feed_out_top),
                            (x_tap_out + 0.5 * feed_w, y_feed_out_top),
                            (x_tap_out + 0.5 * feed_w, y_attach_out),
                            (x_tap_out - 0.5 * feed_w, y_attach_out),
                        ),
                    ),
                )
                copper_specs.append(
                    (
                        "port_out",
                        f"Port 2 Tapped Feed (W={feed_w:.2f}, t_out={tap_off_out:.2f} mm)",
                        "port",
                        (
                            (x_port_edge, y_feed_out_bot),
                            (x_tap_out + 0.5 * feed_w, y_feed_out_bot),
                            (x_tap_out + 0.5 * feed_w, y_feed_out_top),
                            (x_port_edge, y_feed_out_top),
                        ),
                    ),
                )
            else:
                u_out = min(2.0 * tap_lim_out, tap_off_out - back_span_out)
                y_out = centers[-1][1] - tap_lim_out + u_out
                copper_specs.append(
                    (
                        "port_out",
                        f"Port 2 Tapped Feed (W={feed_w:.2f}, t_out={tap_off_out:.2f} mm)",
                        "port",
                        (
                            (x_port_edge, y_out - 0.5 * feed_w),
                            (x_out, y_out - 0.5 * feed_w),
                            (x_out, y_out + 0.5 * feed_w),
                            (x_port_edge, y_out + 0.5 * feed_w),
                        ),
                    ),
                )
        else:
            tap_off_in = min(2.0 * tap_lim_in, max(0.0, raw_tap_in))
            tap_off_out = min(2.0 * tap_lim_out, max(0.0, raw_tap_out))
            y_in = centers[0][1] + (tap_off_in - tap_lim_in)
            y_out = centers[-1][1] - (tap_off_out - tap_lim_out)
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
