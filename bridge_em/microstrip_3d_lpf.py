"""Parametric 3D microstrip lowpass filter builders."""

from __future__ import annotations

import math
from typing import Any

from bridge_em.geometry_3d import Filter3DModel, Microstrip3DParams, PartCategory
from bridge_em.microstrip_3d_common import (
    _finalize_microstrip_model,
    _planar_ring_loop_poly,
    _radial_fan_poly,
    _rect_poly,
    _t_stub_poly,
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
