"""Coaxial port-plane extraction and native ACIS HFSS parameter specification."""

from __future__ import annotations

import math
from typing import Any

from bridge_em.coax_params import (
    is_box_grid_coax_params,
    is_cascaded_triplet_coax_params,
    is_cul_de_sac_coax_params,
    is_u_folded_coax_params,
    resolve_cascaded_triplet_centers_xy,
    resolve_cascaded_triplet_layout,
)
from bridge_em.coax_subassemblies_cross import (
    CROSS_PROBE_MATERIAL,
    _resolve_mmwave_cross_probe_dims,
)
from bridge_em.hfss_symmetry import resolve_coax_half_symmetry


def extract_coaxial_port_planes(model: Any) -> list[dict[str, Any]]:
    """Extract exact exposed outer SMA coaxial Wave Port planes from a built 3D model.

    Returns outer barrel face coordinates, PTFE coaxial dielectric radius, barrel outer radius,
    and dielectric extension span so HFSS builds a non-overlapping, PEC-backed coaxial Wave Port
    on the exposed SMA outer face across all port_face modes ('side_wall', 'end_wall', 'bottom_floor').
    """
    bmin = model.bounding_box_min
    bmax = model.bounding_box_max
    ports: list[dict[str, Any]] = []

    for port_idx in (1, 2, 3):
        prefixes = (f"port{port_idx}", f"port_{port_idx}")

        def _matches_port(pid_low: str, _prefs: tuple[str, str] = prefixes) -> bool:
            return any(pr in pid_low for pr in _prefs)

        teflon_parts = [
            p
            for p in model.parts
            if _matches_port(p.id.lower())
            and (
                "teflon" in p.id.lower()
                or "ptfe" in p.id.lower()
                or "insulator" in p.id.lower()
                or "glass" in p.id.lower()
                or "bead" in p.id.lower()
                or "diel" in p.id.lower()
            )
            and "sleeve" not in p.id.lower()
        ]
        barrel_parts = [
            p
            for p in model.parts
            if _matches_port(p.id.lower()) and ("barrel" in p.id.lower() or "sma" in p.id.lower())
        ]
        pin_parts = [p for p in model.parts if _matches_port(p.id.lower()) and "pin" in p.id.lower()]
        ref_parts = teflon_parts or barrel_parts
        if not ref_parts:
            continue

        t_verts = [p.vertices for p in ref_parts if len(p.vertices) > 0]
        if not t_verts:
            continue
        tmin = [min(float(v[:, ax].min()) for v in t_verts) for ax in range(3)]
        tmax = [max(float(v[:, ax].max()) for v in t_verts) for ax in range(3)]
        tspan = [tmax[ax] - tmin[ax] for ax in range(3)]
        tcenter = [0.5 * (tmin[ax] + tmax[ax]) for ax in range(3)]

        # Inspect barrel/pin outermost coordinate to land strictly on the exposed SMA outer face
        outer_parts = barrel_parts or ref_parts
        b_verts = [p.vertices for p in outer_parts if len(p.vertices) > 0]
        omin = [min(float(v[:, ax].min()) for v in b_verts) for ax in range(3)]
        omax = [max(float(v[:, ax].max()) for v in b_verts) for ax in range(3)]
        bspan = [omax[ax] - omin[ax] for ax in range(3)]

        # Determine coaxial barrel axis directly from cylinder primitive (falls back to circular span symmetry)
        # so recessed stepped ports (e.g. Diplexer high-band Port 3) ALWAYS get their true axis & outward normal!
        prim_axis: str | None = None
        for op in outer_parts:
            for pr in getattr(op, "primitives", ()):
                ax_attr = getattr(pr, "axis", None)
                if ax_attr in ("x", "y", "z"):
                    prim_axis = str(ax_attr).upper()
                    break
            if prim_axis is not None:
                break
        if prim_axis is not None:
            ax_idx = {"X": 0, "Y": 1, "Z": 2}[prim_axis]
            axis = prim_axis
        else:
            ax_scores = []
            for a_i in (0, 1, 2):
                tr_a = [k for k in (0, 1, 2) if k != a_i]
                circ_err = abs(bspan[tr_a[0]] - bspan[tr_a[1]])
                face_dist = min(abs(omin[a_i] - float(bmin[a_i])), abs(omax[a_i] - float(bmax[a_i])))
                ax_scores.append((round(circ_err, 3), face_dist, a_i))
            _, _, ax_idx = min(ax_scores)
            axis = ("X", "Y", "Z")[ax_idx]

        barrel_mid = 0.5 * (omin[ax_idx] + omax[ax_idx])
        gmid_ax = 0.5 * (float(bmin[ax_idx]) + float(bmax[ax_idx]))
        if abs(barrel_mid - tcenter[ax_idx]) > 0.05:
            sign = 1.0 if barrel_mid > tcenter[ax_idx] else -1.0
        else:
            sign = 1.0 if barrel_mid >= gmid_ax else -1.0
        outer_face_coord = omax[ax_idx] if sign > 0 else omin[ax_idx]
        ptfe_outer_coord = tmax[ax_idx] if sign > 0 else tmin[ax_idx]
        ptfe_inner_coord = tmin[ax_idx] if sign > 0 else tmax[ax_idx]

        # Compute outer coax dielectric radius and brass barrel radius from transverse spans
        trans_axes = [i for i in range(3) if i != ax_idx]
        diel_radius = 0.25 * (tspan[trans_axes[0]] + tspan[trans_axes[1]])
        barrel_radius = max(
            diel_radius + 0.35,
            0.25 * (bspan[trans_axes[0]] + bspan[trans_axes[1]]),
        )
        pin_radius = 0.65
        if pin_parts and len(pin_parts[0].vertices) > 0:
            # Estimate center pin radius from min transverse span when straight along port axis
            pv = pin_parts[0].vertices
            p_trans = [float(pv[:, a].max() - pv[:, a].min()) for a in trans_axes]
            pin_radius = max(0.08, min(diel_radius * 0.45, 0.5 * min(p_trans)))

        plane_center = list(tcenter)
        plane_center[ax_idx] = outer_face_coord
        coax_ext_start = list(tcenter)
        coax_ext_start[ax_idx] = ptfe_outer_coord
        coax_ext_len = (outer_face_coord - ptfe_outer_coord) * sign  # >= 0 along outward normal

        wall_t_meta = (
            float(
                model.metadata.get(
                    "port_wall_thickness_mm",
                    model.metadata.get("wall_thickness_mm", 0.0),
                )
            )
            if isinstance(model.metadata, dict)
            else 0.0
        )
        if teflon_parts:
            # Exact distance from outer SMA WavePort face inward to the cavity inner wall (diel inner end)
            deembed_mm = max(0.0, (outer_face_coord - ptfe_inner_coord) * sign)
        else:
            deembed_mm = max(0.0, coax_ext_len) + max(0.0, wall_t_meta)
        ports.append(
            {
                "name": f"Port{port_idx}",
                "axis": axis,
                "sign": sign,
                "center_mm": [round(c, 4) for c in plane_center],
                "radius_mm": round(max(0.35, min(4.5, diel_radius)), 4),
                "barrel_radius_mm": round(max(0.50, min(6.0, barrel_radius)), 4),
                "pin_radius_mm": round(pin_radius, 4),
                "coax_ext_start_mm": [round(c, 4) for c in coax_ext_start],
                "coax_ext_len_mm": round(max(0.0, coax_ext_len), 4),
                "deembed_mm": round(deembed_mm, 4),
            }
        )

    return ports



def extract_native_coax_hfss_spec(
    params: Any,
    *,
    half_symmetry: bool = False,
    symmetry_mode: str = "auto",
) -> dict[str, Any]:
    """Extract a lean, exact analytic primitive specification from CoaxialCavity3DParams.

    Allows Ansys HFSS to build the entire filter in ~2-5 seconds using pure native ACIS
    CreateBox / CreateCylinder / Unite / Subtract calls (~18 smooth analytic solids,
    ~8 booleans, zero faceted STEP import, zero decorative hex nuts/flanges).
    When ``half_symmetry=True``, automatically routes:
    - Inline filters with ``end_wall`` / ``bottom_floor`` ports -> ``longitudinal_h``
      (Y>=0 Perfect-H symmetry plane, keeping ALL resonators and BOTH semicircular
      WavePorts with ``ChangeImpedanceMult(0.5)`` for a single 2-port solve).
    - Folded/CQ filters (Y>=0) or inline ``side_wall`` filters (X<=0) -> ``even_odd``
      (Even Perfect-H + Odd Perfect-E 1-port solves combined into exact 2-port S2P).
    """
    resolved_sym_mode = "none"
    if half_symmetry and str(symmetry_mode or "auto").strip().lower() != "none":
        ok, resolved_sym_mode, reason = resolve_coax_half_symmetry(params, symmetry_mode=symmetry_mode)
        if not ok:
            raise ValueError(reason)
    eff_half = resolved_sym_mode != "none"
    is_even_odd_sym = resolved_sym_mode == "even_odd"
    is_long_h_sym = resolved_sym_mode == "longitudinal_h"
    n = int(params.order)
    w = float(params.cavity_width_mm)
    h = float(params.cavity_height_mm)
    t_iris = float(params.iris_thickness_mm)
    t_w = float(params.wall_thickness_mm)
    rod_d = float(params.rod_diameter_mm)
    rod_r = 0.5 * rod_d
    rod_lens = [float(x) for x in params.rod_lengths_mm]
    iris_widths = [float(x) for x in params.iris_widths_mm]
    screw_d = float(params.tuning_screw_diameter_mm)
    screw_depths = [float(x) for x in params.tuning_screw_depths_mm]
    cross_iris = [(int(i), int(j), float(cw)) for i, j, cw in params.cross_iris]
    cross_style = str(params.cross_coupling_style)
    post_style = str(params.post_style)
    post_xs = str(params.post_cross_section)
    cav_xs = str(params.cross_section)
    tap_style = str(params.tap_style)
    port_face = str(params.port_face)
    iris_screw_d = float(getattr(params, "iris_coupling_screw_depth_mm", 0.0))

    use_box_grid = is_box_grid_coax_params(params)
    use_cul_de_sac = is_cul_de_sac_coax_params(params)
    use_ct = is_cascaded_triplet_coax_params(params)
    use_folded = is_u_folded_coax_params(params)
    neg_pairs: set[tuple[int, int]] = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in getattr(params, "negative_cross_pairs", ())
    }

    # Resolve inverted posts matching bridge_em.geometry_3d._resolve_inverted_posts
    from bridge_em.geometry_3d import _resolve_inverted_posts

    inverted_posts: set[int] = _resolve_inverted_posts(params)

    raw_iris_t = getattr(params, "iris_thicknesses_mm", None)
    iris_thicknesses = (
        [float(x) for x in raw_iris_t]
        if raw_iris_t is not None and len(raw_iris_t) == n - 1
        else [t_iris] * (n - 1)
    )
    raw_iris_h = getattr(params, "iris_heights_mm", None)
    iris_heights = (
        [max(0.1, min(h, float(x))) for x in raw_iris_h]
        if raw_iris_h is not None and len(raw_iris_h) == n - 1
        else [h] * (n - 1)
    )
    # Per-iris independent top-lid coupling screws (plus optional partial-height upper lintel parity)
    raw_iris_sc = getattr(params, "iris_screw_depths_mm", None)
    iris_screw_depths = (
        [max(0.0, min(h - 0.3, float(x))) for x in raw_iris_sc]
        if raw_iris_sc is not None and len(raw_iris_sc) == n - 1
        else [max(0.0, min(h - 0.3, iris_screw_d))] * (n - 1)
    )
    # Resolve 50-ohm hermetic glass bead / feedthrough specs, wall thicknesses, cross-probe clamp & screw diameters via single source of truth
    from bridge_em.geometry_3d import (
        _post_radius_at_z,
        resolve_cross_probe_pen,
        resolve_feedthrough_dims,
        resolve_housing_wall_thicknesses,
        resolve_iris_screw_diameters,
        resolve_tuning_screw_diameters,
    )
    walls = resolve_housing_wall_thicknesses(params)

    tuning_screw_diams = list(resolve_tuning_screw_diameters(params))
    iris_screw_diams = list(resolve_iris_screw_diameters(params))
    cross_screw_default_d = (
        float(params.iris_screw_diameter_mm)
        if getattr(params, "iris_screw_diameter_mm", None) is not None
        else float(screw_d)
    )
    from bridge_em.coax_dielectric import resolve_coax_top_dielectric

    resolved_top_diel = resolve_coax_top_dielectric(
        params,
        inverted_posts=inverted_posts,
        tuning_screw_diameters_mm=tuning_screw_diams,
    )
    ft = resolve_feedthrough_dims(params)
    ft_er = float(ft["er"])
    ft_tand = float(ft["tand"])
    ft_pin_in = float(ft["pin_in_mm"])
    ft_diel_kind = str(ft["dielectric_kind"])
    tap_conn_style = str(getattr(params, "tap_connection_style", "integral_arm"))
    tap_arm_w = float(getattr(params, "tap_arm_width_mm", 2.0))
    tap_arm_t = float(getattr(params, "tap_arm_thickness_mm", 1.8))
    tap_wall_gap_req = float(getattr(params, "tap_wall_clearance_mm", 1.2))

    # Normalize mirrored iris thicknesses & heights BEFORE computing cavity centers when Even/Odd half_symmetry is active
    if is_even_odd_sym:
        for i in range((n - 1) // 2):
            m_i = (n - 2) - i
            avg_t = round(0.5 * (iris_thicknesses[i] + iris_thicknesses[m_i]), 4)
            iris_thicknesses[i] = avg_t
            iris_thicknesses[m_i] = avg_t
            avg_h_sym = round(0.5 * (iris_heights[i] + iris_heights[m_i]), 4)
            iris_heights[i] = avg_h_sym
            iris_heights[m_i] = avg_h_sym

    # Cavity centers & outer block bounds (supports per-iris, open-channel interdigital, box-grid, cul-de-sac & folded U-layout)
    channel_mode = str(getattr(params, "channel_mode", "iris_septum"))
    is_open_channel = (
        (channel_mode == "open_channel")
        and (not use_folded)
        and (not use_box_grid)
        and (not use_cul_de_sac)
        and (not use_ct)
    )
    raw_post_spacings = getattr(params, "post_spacings_mm", None)
    post_spacings = (
        [float(v) for v in raw_post_spacings]
        if (is_open_channel and raw_post_spacings is not None and len(raw_post_spacings) == n - 1)
        else []
    )
    raw_end_clrs = getattr(params, "end_wall_clearances_mm", None)
    s_end_in, s_end_out = (
        (float(raw_end_clrs[0]), float(raw_end_clrs[1]))
        if (raw_end_clrs is not None and len(raw_end_clrs) == 2)
        else (0.5 * w, 0.5 * w)
    )
    if use_cul_de_sac:
        m_half = n // 2
        c_l, p_t, p_b, c_r = m_half - 2, m_half - 1, m_half, m_half + 1
        n_center = n - 2
        t_mid = t_iris
        inner_len_x = n_center * w + (n_center - 1) * t_iris
        x_min_in = -0.5 * inner_len_x
        center_order = list(range(0, c_l + 1)) + list(range(c_r, n))
        centers = [[0.0, 0.0] for _ in range(n)]
        for col_idx, res_i in enumerate(center_order):
            centers[res_i] = [round(x_min_in + 0.5 * w + col_idx * (w + t_iris), 4), 0.0]
        centers[p_t] = [0.0, round(w + t_mid, 4)]
        centers[p_b] = [0.0, round(-(w + t_mid), 4)]
        outer_x_neg = 0.5 * inner_len_x + walls["t_x_in"]
        outer_x_pos = 0.5 * inner_len_x + walls["t_x_out"]
        outer_y_neg = 1.5 * w + t_mid + walls["t_y_neg"]
        outer_y_pos = 1.5 * w + t_mid + walls["t_y_pos"]
        outer_x = max(outer_x_neg, outer_x_pos)
        outer_y = max(outer_y_neg, outer_y_pos)
    elif use_ct:
        from bridge_em.coax_layouts_advanced_3d import resolve_ct_iris_widths

        ct_centers_res = resolve_cascaded_triplet_centers_xy(n, w, t_iris, iris_widths, cross_iris)
        if ct_centers_res is not None:
            base_order_ct, signed_apex_ct, raw_centers_ct = ct_centers_res
            apex_entries_ct = [(m, c_l) for m, c_l, _s in signed_apex_ct]
        else:
            ct_layout = resolve_cascaded_triplet_layout(n, iris_widths, cross_iris)
            base_order_ct, apex_entries_ct = ct_layout if ct_layout is not None else (list(range(n)), [])
            signed_apex_ct = [
                (m, c_l, 1 if (k_a % 2 == 0) else -1)
                for k_a, (m, c_l) in enumerate(apex_entries_ct)
            ]
            raw_centers_ct = [(0.0, 0.0)] * n
        ct_widths = resolve_ct_iris_widths(w, t_iris, iris_widths, apex_entries_ct)
        iris_widths = list(ct_widths.effective)
        n_base_ct = len(base_order_ct)
        t_mid = t_iris
        inner_len_x = n_base_ct * w + (n_base_ct - 1) * t_iris
        x_min_in = -0.5 * inner_len_x
        centers = [[round(cx_c, 4), round(cy_c, 4)] for cx_c, cy_c in raw_centers_ct]
        has_neg_apex_ct = any(s_y < 0 for _m, _cl, s_y in signed_apex_ct)
        p2_on_pos_y_ct = any(
            c_l == n_base_ct - 2 and s_y < 0 for _m, c_l, s_y in signed_apex_ct
        )
        outer_x_neg = 0.5 * inner_len_x + walls["t_x_in"]
        outer_x_pos = 0.5 * inner_len_x + walls["t_x_out"]
        outer_y_neg = (
            (1.5 * w + t_mid + walls["t_y_neg"])
            if has_neg_apex_ct
            else (0.5 * w + walls["t_y_neg"])
        )
        outer_y_pos = 1.5 * w + t_mid + walls["t_y_pos"]
        outer_x = max(outer_x_neg, outer_x_pos)
        outer_y = max(outer_y_neg, outer_y_pos)
    elif use_box_grid:
        n_cols = n // 2
        col_walls = [t_iris] * max(0, n_cols - 1)
        t_mid = iris_thicknesses[0] if iris_thicknesses else t_iris
        inner_len_x = n_cols * w + sum(col_walls)
        x_min_in = -0.5 * inner_len_x
        cy_back = 0.5 * (w + t_mid)
        cy_front = -0.5 * (w + t_mid)
        col_cx_bg: list[float] = []
        cursor_x = x_min_in
        for c in range(n_cols):
            col_cx_bg.append(cursor_x + 0.5 * w)
            cursor_x += w + (col_walls[c] if c < n_cols - 1 else 0.0)
        centers = []
        for i in range(n):
            col = i // 2
            cy = cy_back if (i % 2 == 0) else cy_front
            centers.append([round(col_cx_bg[col], 4), round(cy, 4)])
        outer_x_neg = 0.5 * inner_len_x + walls["t_x_in"]
        outer_x_pos = 0.5 * inner_len_x + walls["t_x_out"]
        outer_y_neg = 0.5 * (2.0 * w + t_mid) + walls["t_y_neg"]
        outer_y_pos = 0.5 * (2.0 * w + t_mid) + walls["t_y_pos"]
        outer_x = max(outer_x_neg, outer_x_pos)
        outer_y = max(outer_y_neg, outer_y_pos)
    elif use_folded:
        is_odd_folded = (n % 2 == 1)
        n_pairs = n // 2
        n_cols = n_pairs + (1 if is_odd_folded else 0)
        n_x_walls = n_pairs if is_odd_folded else (n_pairs - 1)
        col_walls = [iris_thicknesses[c] for c in range(n_x_walls)]
        for c in range(n_x_walls):
            mirror_t = iris_thicknesses[n - 2 - c]
            if abs(col_walls[c] - mirror_t) > 1e-3:
                raise ValueError(
                    f"U-folded mirrored X-walls must match: iris_thicknesses_mm[{c}]={col_walls[c]} "
                    f"vs iris_thicknesses_mm[{n - 2 - c}]={mirror_t}."
                )
        t_mid = t_iris if is_odd_folded else iris_thicknesses[n_pairs - 1]
        inner_len_x = n_cols * w + sum(col_walls)
        x_min_in = -0.5 * inner_len_x
        cy_back = 0.5 * (w + t_mid)
        cy_front = -0.5 * (w + t_mid)
        col_cx: list[float] = []
        cursor_x = x_min_in
        for c in range(n_cols):
            col_cx.append(cursor_x + 0.5 * w)
            cursor_x += w + (col_walls[c] if c < n_x_walls else 0.0)
        centers = []
        for i in range(n):
            if i < n_pairs:
                col = i
                cy = cy_back
            elif is_odd_folded and i == n_pairs:
                col = n_pairs
                cy = 0.0
            else:
                col = n - 1 - i
                cy = cy_front
            centers.append([round(col_cx[col], 4), round(cy, 4)])
        outer_x_neg = 0.5 * inner_len_x + walls["t_x_in"]
        outer_x_pos = 0.5 * inner_len_x + walls["t_x_out"]
        outer_y_neg = 0.5 * (2.0 * w + t_mid) + walls["t_y_neg"]
        outer_y_pos = 0.5 * (2.0 * w + t_mid) + walls["t_y_pos"]
        outer_x = max(outer_x_neg, outer_x_pos)
        outer_y = max(outer_y_neg, outer_y_pos)
    elif is_open_channel:
        t_mid = 0.0
        if not post_spacings:
            post_spacings = [w] * (n - 1)
        if half_symmetry:
            for i in range((n - 1) // 2):
                avg_s = round(0.5 * (post_spacings[i] + post_spacings[n - 2 - i]), 4)
                post_spacings[i] = avg_s
                post_spacings[n - 2 - i] = avg_s
            avg_e = round(0.5 * (s_end_in + s_end_out), 4)
            s_end_in = s_end_out = avg_e
        inner_len_x = s_end_in + sum(post_spacings) + s_end_out
        x_min_in = -0.5 * inner_len_x
        centers = []
        cursor_x = x_min_in + s_end_in
        for i in range(n):
            centers.append([round(cursor_x, 4), 0.0])
            if i < n - 1:
                cursor_x += post_spacings[i]
        outer_x_neg = 0.5 * inner_len_x + walls["t_x_in"]
        outer_x_pos = 0.5 * inner_len_x + walls["t_x_out"]
        outer_y_neg = 0.5 * w + walls["t_y_neg"]
        outer_y_pos = 0.5 * w + walls["t_y_pos"]
        outer_x = max(outer_x_neg, outer_x_pos)
        outer_y = max(outer_y_neg, outer_y_pos)
    else:
        t_mid = t_iris
        inner_len_x = n * w + sum(iris_thicknesses)
        x_min_in = -0.5 * inner_len_x
        centers = []
        cursor_x = x_min_in
        for i in range(n):
            centers.append([round(cursor_x + 0.5 * w, 4), 0.0])
            cursor_x += w + (iris_thicknesses[i] if i < n - 1 else 0.0)
        outer_x_neg = 0.5 * inner_len_x + walls["t_x_in"]
        outer_x_pos = 0.5 * inner_len_x + walls["t_x_out"]
        outer_y_neg = 0.5 * w + walls["t_y_neg"]
        outer_y_pos = 0.5 * w + walls["t_y_pos"]
        outer_x = max(outer_x_neg, outer_x_pos)
        outer_y = max(outer_y_neg, outer_y_pos)

    # Resolve post top-hat / SIR / hollow bore dimensions matching geometry_3d.py
    is_circ_bore_sq_post = cav_xs == "circular" and post_xs == "square"
    rad_clr = 0.20 if w < 5.0 else 0.5
    rad_hi = 0.22 if w < 5.0 else 0.52
    max_clear = (w - rad_clr) / math.sqrt(2.0) if is_circ_bore_sq_post else (w - rad_clr)
    hi_hat = (w - rad_hi) / math.sqrt(2.0) if is_circ_bore_sq_post else (w - rad_hi)
    hi_bound = max(0.5 * (rod_d + max_clear), hi_hat)
    lo_bound = min(rod_d + (0.10 if w < 5.0 else 0.25), hi_bound)
    if post_style == "top_hat_disk":
        raw_hat_d = (
            float(params.top_hat_diameter_mm)
            if params.top_hat_diameter_mm is not None
            else min(w * 0.72, rod_d * 1.65)
        )
        hat_d = max(lo_bound, min(hi_bound, raw_hat_d))
    elif post_style == "stepped_sir":
        raw_hat_d = (
            float(params.top_hat_diameter_mm)
            if params.top_hat_diameter_mm is not None
            else min(w * 0.70, rod_d * 1.48)
        )
        hat_d = max(lo_bound, min(hi_bound, raw_hat_d))
    elif post_style == "t_shaped_sir":
        max_clear_t = (
            math.sqrt(max(0.04, (w - rad_clr) ** 2 - rod_d**2))
            if cav_xs == "circular"
            else (w - rad_clr)
        )
        hi_hat_t = (
            math.sqrt(max(0.04, (w - rad_hi) ** 2 - rod_d**2))
            if cav_xs == "circular"
            else (w - rad_hi)
        )
        hi_t = max(0.5 * (rod_d + max_clear_t), hi_hat_t)
        lo_t = min(rod_d + (0.10 if w < 5.0 else 0.25), hi_t)
        raw_hat_d = (
            float(params.top_hat_diameter_mm)
            if params.top_hat_diameter_mm is not None
            else min(w * 0.70, rod_d * 1.48)
        )
        hat_d = max(lo_t, min(hi_t, raw_hat_d))
    else:
        raw_hat_d = (
            float(params.top_hat_diameter_mm)
            if params.top_hat_diameter_mm is not None
            else min(w * 0.72, rod_d * 1.65)
        )
        hat_d = max(lo_bound, min(hi_bound, raw_hat_d))
    hat_t = float(params.top_hat_thickness_mm)
    bore_d = (
        float(params.hollow_bore_diameter_mm)
        if params.hollow_bore_diameter_mm is not None
        else max(0.8, min(rod_d - 0.8, rod_d * 0.62))
    )
    bore_d = max(0.6, min(rod_d - 0.5, bore_d))
    min_rod = min(rod_lens) if rod_lens else 10.0
    bore_depth = (
        float(params.hollow_bore_depth_mm)
        if params.hollow_bore_depth_mm is not None
        else max(1.2, min(min_rod - 1.5, min_rod * 0.6))
    )

    # Main irises between consecutive cavities i and i+1 (per-iris thickness & partial height lintel)
    cav_rc = float(getattr(params, "cavity_corner_radius_mm", 0.0)) if cav_xs == "square" else 0.0
    if cav_xs == "circular":
        max_iw = max(list(iris_widths) + [float(cw_c) for _, _, cw_c in cross_iris] + [0.0])
        ratio = min(0.98, max(0.0, max_iw / max(1.0, w)))
        ov = max(0.25, min(0.45 * w, 0.5 * w * (1.0 - math.sqrt(max(0.0, 1.0 - ratio * ratio))) + 0.15))
    elif cav_rc > 1e-4:
        ov = max(0.25, min(0.45 * w, cav_rc + 0.15))
    else:
        ov = 0.25
    iw_min = 0.25 if w < 5.0 else 1.0
    iw_margin = 0.15 if w < 5.0 else 0.4
    main_irises: list[dict[str, Any]] = []
    open_cross_irises: list[dict[str, Any]] = []
    cross_probes: list[dict[str, Any]] = []
    cross_screws: list[dict[str, Any]] = []
    cross_bridges: list[dict[str, Any]] = []
    skip_main_iris_screws: set[int] = set()
    seen_non_facing_screws: set[tuple[int, int]] = set()

    if h <= 2.0:
        cross_screw_depth = max(0.2, min(max(0.2, h - 0.3), max(0.25, iris_screw_d)))
    else:
        cross_screw_depth = min(h - 1.5, max(2.5, iris_screw_d))

    if not is_open_channel:
        cds_ov_span = max(iw_min, 0.5 * (w - t_iris) - (0.15 if w < 5.0 else 0.35))
        for i in range(n - 1):
            if iris_widths[i] <= 1e-6:
                continue
            cx1, cy1 = centers[i]
            cx2, cy2 = centers[i + 1]
            iw = max(iw_min, min(w - iw_margin, iris_widths[i]))
            ti = t_mid if (use_box_grid or use_cul_de_sac or use_ct) else iris_thicknesses[i]
            eff_ir_screw_d = min(iris_screw_diams[i], max(0.44, 0.76 * iw))
            is_cds_stagger_y = (
                (use_cul_de_sac or use_ct)
                and abs(cx1 - cx2) > 1e-3
                and abs(cy1 - cy2) > 1e-3
            )
            if is_cds_stagger_y:
                if use_cul_de_sac:
                    iw = max(iw_min, min(cds_ov_span, iw))
                eff_ir_screw_d = min(iris_screw_diams[i], max(0.44, 0.76 * iw))
                xm = 0.5 * (cx1 + cx2)
                ym = 0.5 * (cy1 + cy2)
                is_neg_cds_seq = (i, i + 1) in neg_pairs
                if is_neg_cds_seq and cross_style == "capacitive_probe":
                    l_ov_seq = max(iw_min, 0.5 * (w - t_iris))
                    r_bush, r_probe, r_probe_hole, z_probe, z_slot_bot = (
                        _resolve_mmwave_cross_probe_dims(l_ov_seq, h, rod_lens[i], rod_lens[i + 1])
                    )
                    z_samples = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
                    r_res_ci = max(
                        _post_radius_at_z(
                            params, rod_lens[i], (h - zs) if (i in inverted_posts) else zs, axis="y"
                        )
                        for zs in z_samples
                    )
                    r_res_cj = max(
                        _post_radius_at_z(
                            params,
                            rod_lens[i + 1],
                            (h - zs) if ((i + 1) in inverted_posts) else zs,
                            axis="y",
                        )
                        for zs in z_samples
                    )
                    pen = resolve_cross_probe_pen(
                        params, i, i + 1, r_post_max=max(r_res_ci, r_res_cj)
                    )
                    cross_probes.append(
                        {
                            "tag": f"Cross_{i + 1}_{i + 2}",
                            "axis": "Y",
                            "ci": i,
                            "cj": i + 1,
                            "pen": round(pen, 4),
                            "wall_t": round(ti, 4),
                            "cx": round(xm, 4),
                            "cy": round(ym, 4),
                            "cz": round(z_probe, 4),
                            "z_slot_bot": round(z_slot_bot, 4),
                            "r_bush": round(r_bush, 4),
                            "r_probe": round(r_probe, 4),
                            "r_probe_hole": round(r_probe_hole, 4),
                            "ptfe_wall_thickness_mm": round(r_bush - r_probe, 4),
                            "cad_bore_wall_thickness_mm": round(r_bush - r_probe_hole, 4),
                            "material": CROSS_PROBE_MATERIAL,
                            "bush_len": round(ti + 1.0, 4),
                            "probe_len": round(ti + 2.0 * pen, 4),
                        }
                    )
                    continue
                sc_depth_cds = (
                    max(iris_screw_depths[i], cross_screw_depth)
                    if (is_neg_cds_seq and cross_style == "coupling_screw_window")
                    else iris_screw_depths[i]
                )
                main_irises.append(
                    {
                        "name": f"Iris_{i + 1}_{i + 2}",
                        "slot": i,
                        "orient": "y",
                        "width": round(iw, 4),
                        "height": round(iris_heights[i], 4),
                        "thickness": round(ti, 4),
                        "screw_depth": round(sc_depth_cds, 4),
                        "screw_diameter_mm": round(eff_ir_screw_d, 4),
                        "x0": round(xm - 0.5 * iw, 4),
                        "y0": round(ym - 0.5 * ti - ov, 4),
                        "dx": round(iw, 4),
                        "dy": round(ti + 2.0 * ov, 4),
                        "cx": round(xm, 4),
                        "cy": round(ym, 4),
                    }
                )
                continue
            is_neg_rung = use_box_grid and ((i, i + 1) in neg_pairs)
            if is_neg_rung and cross_style == "capacitive_probe" and abs(cx1 - cx2) <= 1e-3:
                ym = 0.5 * (cy1 + cy2)
                r_bush, r_probe, r_probe_hole, z_probe, z_slot_bot = (
                    _resolve_mmwave_cross_probe_dims(w, h, rod_lens[i], rod_lens[i + 1])
                )
                z_samples = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
                r_res_ci = max(
                    _post_radius_at_z(
                        params, rod_lens[i], (h - zs) if (i in inverted_posts) else zs, axis="y"
                    )
                    for zs in z_samples
                )
                r_res_cj = max(
                    _post_radius_at_z(
                        params, rod_lens[i + 1], (h - zs) if ((i + 1) in inverted_posts) else zs, axis="y"
                    )
                    for zs in z_samples
                )
                pen = resolve_cross_probe_pen(
                    params, i, i + 1, r_post_max=max(r_res_ci, r_res_cj)
                )
                cross_probes.append(
                    {
                        "tag": f"Cross_{i + 1}_{i + 2}",
                        "axis": "Y",
                        "ci": i,
                        "cj": i + 1,
                        "pen": round(pen, 4),
                        "wall_t": round(ti, 4),
                        "cx": round(cx1, 4),
                        "cy": round(ym, 4),
                        "cz": round(z_probe, 4),
                        "z_slot_bot": round(z_slot_bot, 4),
                        "r_bush": round(r_bush, 4),
                        "r_probe": round(r_probe, 4),
                        "r_probe_hole": round(r_probe_hole, 4),
                        "ptfe_wall_thickness_mm": round(r_bush - r_probe, 4),
                        "cad_bore_wall_thickness_mm": round(r_bush - r_probe_hole, 4),
                        "material": CROSS_PROBE_MATERIAL,
                        "bush_len": round(ti + 1.0, 4),
                        "probe_len": round(ti + 2.0 * pen, 4),
                    }
                )
                continue
            sc_depth_main = (
                max(iris_screw_depths[i], cross_screw_depth)
                if (is_neg_rung and cross_style == "coupling_screw_window")
                else iris_screw_depths[i]
            )
            if use_folded and (n % 2 == 1) and abs(cx1 - cx2) > 1e-3 and abs(cy1 - cy2) > 1e-3:
                # Odd U-folded staggered half-wall turnaround aperture between row cavity and centered apex cavity
                xm = 0.5 * (cx1 + cx2)
                ym = 0.5 * (cy1 + cy2)
                ov_span = max(0.2, 0.5 * w - 0.5 * t_mid)
                min_fin = 0.15 if w < 5.0 else 0.35
                iw_odd = max(iw_min, min(iw, max(iw_min, ov_span - 2.0 * min_fin)))
                main_irises.append(
                    {
                        "name": f"Iris_{i + 1}_{i + 2}",
                        "slot": i,
                        "orient": "x",
                        "width": round(iw_odd, 4),
                        "height": round(iris_heights[i], 4),
                        "thickness": round(ti, 4),
                        "screw_depth": round(sc_depth_main, 4),
                        "screw_diameter_mm": round(eff_ir_screw_d, 4),
                        "x0": round(xm - 0.5 * ti - ov, 4),
                        "y0": round(ym - 0.5 * iw_odd, 4),
                        "dx": round(ti + 2.0 * ov, 4),
                        "dy": round(iw_odd, 4),
                        "cx": round(xm, 4),
                        "cy": round(ym, 4),
                    }
                )
            elif abs(cy1 - cy2) < 1e-3:
                # Horizontal X-direction aperture
                xm = 0.5 * (cx1 + cx2)
                main_irises.append(
                    {
                        "name": f"Iris_{i + 1}_{i + 2}",
                        "slot": i,
                        "orient": "x",
                        "width": round(iw, 4),
                        "height": round(iris_heights[i], 4),
                        "thickness": round(ti, 4),
                        "screw_depth": round(sc_depth_main, 4),
                        "screw_diameter_mm": round(eff_ir_screw_d, 4),
                        "x0": round(xm - 0.5 * ti - ov, 4),
                        "y0": round(cy1 - 0.5 * iw, 4),
                        "dx": round(ti + 2.0 * ov, 4),
                        "dy": round(iw, 4),
                        "cx": round(xm, 4),
                        "cy": round(cy1, 4),
                    }
                )
            else:
                # Turnaround / vertical Y-direction aperture
                ym = 0.5 * (cy1 + cy2)
                main_irises.append(
                    {
                        "name": f"Iris_{i + 1}_{i + 2}",
                        "slot": i,
                        "orient": "y",
                        "width": round(iw, 4),
                        "height": round(iris_heights[i], 4),
                        "thickness": round(ti, 4),
                        "screw_depth": round(sc_depth_main, 4),
                        "screw_diameter_mm": round(eff_ir_screw_d, 4),
                        "x0": round(cx1 - 0.5 * iw, 4),
                        "y0": round(ym - 0.5 * ti - ov, 4),
                        "dx": round(iw, 4),
                        "dy": round(ti + 2.0 * ov, 4),
                        "cx": round(cx1, 4),
                        "cy": round(ym, 4),
                    }
                )

    # Cross couplings (facing folded pairs, box-grid rails, + inline / non-facing bridges & coupling screws)

    if post_style == "t_shaped_sir":
        post_max_r = math.hypot(0.5 * hat_d, rod_r)
    else:
        post_max_r = (0.5 * hat_d) if post_style in ("top_hat_disk", "stepped_sir") else rod_r
        if post_xs == "square":
            post_max_r *= math.sqrt(2.0)
    td_outer_r = 0.5 * resolved_top_diel.od_mm if resolved_top_diel.enabled else 0.0
    td_thick_b = resolved_top_diel.thickness_mm if resolved_top_diel.enabled else 0.0
    bridge_clearance_r = max(
        0.6 * max(2.0 * post_max_r, max(tuning_screw_diams)),
        max(post_max_r, td_outer_r) + (0.20 if w < 5.0 else 0.35),
    )

    for idx_c, (ci, cj, cw_cross) in enumerate(cross_iris):
        if not (0 <= ci < n and 0 <= cj < n) or ci == cj:
            continue
        cx1, cy1 = centers[ci]
        cx2, cy2 = centers[cj]
        iw = max(iw_min, min(w - iw_margin, cw_cross))
        is_facing_folded = use_folded and abs(cx1 - cx2) <= 1e-3 and abs(cy1 - cy2) >= 1e-3
        is_cds_center_x = (
            use_cul_de_sac
            and abs(cy1) <= 1e-3
            and abs(cy2) <= 1e-3
            and abs(abs(cx1 - cx2) - (w + t_iris)) <= 1e-2
        )
        is_cds_stagger_y_cross = (
            use_cul_de_sac
            and abs(cx1 - cx2) > 1e-3
            and abs(abs(cy1 - cy2) - (w + t_iris)) <= 1e-2
        )
        is_ct_base_x = (
            use_ct
            and abs(cy1 - cy2) <= 1e-3
            and abs(abs(cx1 - cx2) - (w + t_iris)) <= 1e-2
        )
        is_box_rail = (
            use_box_grid
            and abs(cy1 - cy2) <= 1e-3
            and abs(abs(cx1 - cx2) - (w + t_iris)) <= 1e-2
        )
        if is_box_rail or is_cds_center_x or is_ct_base_x:
            xm = 0.5 * (cx1 + cx2)
            lo_c, hi_c = (ci, cj) if ci < cj else (cj, ci)
            is_neg_rail = (lo_c, hi_c) in neg_pairs
            if is_neg_rail and cross_style == "capacitive_probe":
                r_bush, r_probe, r_probe_hole, z_probe, z_slot_bot = (
                    _resolve_mmwave_cross_probe_dims(w, h, rod_lens[lo_c], rod_lens[hi_c])
                )
                z_samples = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
                r_res_ci = max(
                    _post_radius_at_z(
                        params,
                        rod_lens[lo_c],
                        (h - zs) if (lo_c in inverted_posts) else zs,
                        axis="x",
                    )
                    for zs in z_samples
                )
                r_res_cj = max(
                    _post_radius_at_z(
                        params,
                        rod_lens[hi_c],
                        (h - zs) if (hi_c in inverted_posts) else zs,
                        axis="x",
                    )
                    for zs in z_samples
                )
                pen = resolve_cross_probe_pen(
                    params,
                    lo_c,
                    hi_c,
                    r_post_max=max(r_res_ci, r_res_cj),
                )
                cross_probes.append(
                    {
                        "tag": f"Cross_{lo_c + 1}_{hi_c + 1}",
                        "axis": "X",
                        "ci": lo_c,
                        "cj": hi_c,
                        "pen": round(pen, 4),
                        "wall_t": round(t_iris, 4),
                        "cx": round(xm, 4),
                        "cy": round(cy1, 4),
                        "cz": round(z_probe, 4),
                        "z_slot_bot": round(z_slot_bot, 4),
                        "r_bush": round(r_bush, 4),
                        "r_probe": round(r_probe, 4),
                        "r_probe_hole": round(r_probe_hole, 4),
                        "ptfe_wall_thickness_mm": round(r_bush - r_probe, 4),
                        "cad_bore_wall_thickness_mm": round(r_bush - r_probe_hole, 4),
                        "material": CROSS_PROBE_MATERIAL,
                        "bush_len": round(t_iris + 1.0, 4),
                        "probe_len": round(t_iris + 2.0 * pen, 4),
                    }
                )
            else:
                open_cross_irises.append(
                    {
                        "name": f"CrossIris_{lo_c + 1}_{hi_c + 1}",
                        "orient": "x",
                        "ci": lo_c,
                        "cj": hi_c,
                        "width": round(iw, 4),
                        "x0": round(xm - 0.5 * t_iris - ov, 4),
                        "y0": round(cy1 - 0.5 * iw, 4),
                        "dx": round(t_iris + 2.0 * ov, 4),
                        "dy": round(iw, 4),
                        "cx": round(xm, 4),
                        "cy": round(cy1, 4),
                    }
                )
                rail_sc_depth = (
                    cross_screw_depth
                    if (is_neg_rail and cross_style == "coupling_screw_window")
                    else iris_screw_d
                )
                if rail_sc_depth > 0.05:
                    r_sc = min(0.5 * cross_screw_default_d, max(0.22, 0.38 * iw))
                    cross_screws.append(
                        {
                            "name": f"CrossScrew_{lo_c + 1}_{hi_c + 1}",
                            "cx": round(xm, 4),
                            "cy": round(cy1, 4),
                            "r": round(r_sc, 4),
                            "depth": round(rail_sc_depth, 4),
                        }
                    )
        elif is_cds_stagger_y_cross:
            xm = 0.5 * (cx1 + cx2)
            ym = 0.5 * (cy1 + cy2)
            lo_c, hi_c = (ci, cj) if ci < cj else (cj, ci)
            is_neg_cds = (lo_c, hi_c) in neg_pairs
            cds_ov_cap = max(iw_min, 0.5 * (w - t_iris) - (0.15 if w < 5.0 else 0.35))
            iw_cds = max(iw_min, min(cds_ov_cap, iw))
            if is_neg_cds and cross_style == "capacitive_probe":
                l_ov_cds = max(iw_min, 0.5 * (w - t_iris))
                r_bush, r_probe, r_probe_hole, z_probe, z_slot_bot = (
                    _resolve_mmwave_cross_probe_dims(l_ov_cds, h, rod_lens[lo_c], rod_lens[hi_c])
                )
                z_samples = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
                r_res_ci = max(
                    _post_radius_at_z(
                        params,
                        rod_lens[lo_c],
                        (h - zs) if (lo_c in inverted_posts) else zs,
                        axis="y",
                    )
                    for zs in z_samples
                )
                r_res_cj = max(
                    _post_radius_at_z(
                        params,
                        rod_lens[hi_c],
                        (h - zs) if (hi_c in inverted_posts) else zs,
                        axis="y",
                    )
                    for zs in z_samples
                )
                pen = resolve_cross_probe_pen(
                    params, lo_c, hi_c, r_post_max=max(r_res_ci, r_res_cj)
                )
                cross_probes.append(
                    {
                        "tag": f"Cross_{lo_c + 1}_{hi_c + 1}",
                        "axis": "Y",
                        "ci": lo_c,
                        "cj": hi_c,
                        "pen": round(pen, 4),
                        "wall_t": round(t_mid, 4),
                        "cx": round(xm, 4),
                        "cy": round(ym, 4),
                        "cz": round(z_probe, 4),
                        "z_slot_bot": round(z_slot_bot, 4),
                        "r_bush": round(r_bush, 4),
                        "r_probe": round(r_probe, 4),
                        "r_probe_hole": round(r_probe_hole, 4),
                        "ptfe_wall_thickness_mm": round(r_bush - r_probe, 4),
                        "cad_bore_wall_thickness_mm": round(r_bush - r_probe_hole, 4),
                        "material": CROSS_PROBE_MATERIAL,
                        "bush_len": round(t_mid + 1.0, 4),
                        "probe_len": round(t_mid + 2.0 * pen, 4),
                    }
                )
            else:
                open_cross_irises.append(
                    {
                        "name": f"CrossIris_{lo_c + 1}_{hi_c + 1}",
                        "orient": "y",
                        "ci": lo_c,
                        "cj": hi_c,
                        "width": round(iw_cds, 4),
                        "x0": round(xm - 0.5 * iw_cds, 4),
                        "y0": round(ym - 0.5 * t_mid - ov, 4),
                        "dx": round(iw_cds, 4),
                        "dy": round(t_mid + 2.0 * ov, 4),
                        "cx": round(xm, 4),
                        "cy": round(ym, 4),
                    }
                )
                cds_sc_depth = (
                    cross_screw_depth
                    if (is_neg_cds and cross_style == "coupling_screw_window")
                    else iris_screw_d
                )
                if cds_sc_depth > 0.05:
                    r_sc = min(0.5 * cross_screw_default_d, max(0.22, 0.38 * iw_cds))
                    cross_screws.append(
                        {
                            "name": f"CrossScrew_{lo_c + 1}_{hi_c + 1}",
                            "cx": round(xm, 4),
                            "cy": round(ym, 4),
                            "r": round(r_sc, 4),
                            "depth": round(cds_sc_depth, 4),
                        }
                    )
        elif is_facing_folded:
            ym = 0.5 * (cy1 + cy2)
            lo_c, hi_c = (ci, cj) if ci < cj else (cj, ci)
            if cross_style == "capacitive_probe":
                # Exact V5.1 parity with Top-Open U-Slot + Drop-In PTFE Block via _resolve_mmwave_cross_probe_dims
                r_bush, r_probe, r_probe_hole, z_probe, z_slot_bot = (
                    _resolve_mmwave_cross_probe_dims(w, h, rod_lens[lo_c], rod_lens[hi_c])
                )
                z_samples = (max(0.0, z_probe - r_probe), z_probe, min(h, z_probe + r_probe))
                r_res_ci = max(
                    _post_radius_at_z(
                        params,
                        rod_lens[lo_c],
                        (h - zs) if (lo_c in inverted_posts) else zs,
                        axis="y",
                    )
                    for zs in z_samples
                )
                r_res_cj = max(
                    _post_radius_at_z(
                        params,
                        rod_lens[hi_c],
                        (h - zs) if (hi_c in inverted_posts) else zs,
                        axis="y",
                    )
                    for zs in z_samples
                )
                pen = resolve_cross_probe_pen(
                    params,
                    lo_c,
                    hi_c,
                    r_post_max=max(r_res_ci, r_res_cj),
                )
                cross_probes.append(
                    {
                        "tag": f"Cross_{lo_c + 1}_{hi_c + 1}",
                        "ci": lo_c,
                        "cj": hi_c,
                        "pen": round(pen, 4),
                        "wall_t": round(t_mid, 4),
                        "cx": round(cx1, 4),
                        "cy": round(ym, 4),
                        "cz": round(z_probe, 4),
                        "z_slot_bot": round(z_slot_bot, 4),
                        "r_bush": round(r_bush, 4),
                        "r_probe": round(r_probe, 4),
                        "r_probe_hole": round(r_probe_hole, 4),
                        "ptfe_wall_thickness_mm": round(r_bush - r_probe, 4),
                        "cad_bore_wall_thickness_mm": round(r_bush - r_probe_hole, 4),
                        "material": CROSS_PROBE_MATERIAL,
                        "bush_len": round(t_mid + 1.0, 4),
                        "probe_len": round(t_mid + 2.0 * pen, 4),
                    }
                )
            else:
                open_cross_irises.append(
                    {
                        "name": f"CrossIris_{lo_c + 1}_{hi_c + 1}",
                        "ci": lo_c,
                        "cj": hi_c,
                        "width": round(iw, 4),
                        "x0": round(cx1 - 0.5 * iw, 4),
                        "y0": round(ym - 0.5 * t_mid - ov, 4),
                        "dx": round(iw, 4),
                        "dy": round(t_mid + 2.0 * ov, 4),
                        "cx": round(cx1, 4),
                        "cy": round(ym, 4),
                    }
                )
                if cross_style == "coupling_screw_window":
                    r_sc = min(0.5 * cross_screw_default_d, max(0.22, 0.38 * iw))
                    cross_screws.append(
                        {
                            "name": f"CrossScrew_{lo_c + 1}_{hi_c + 1}",
                            "cx": round(cx1, 4),
                            "cy": round(ym, 4),
                            "r": round(r_sc, 4),
                            "depth": round(cross_screw_depth, 4),
                        }
                    )
        else:
            # Inline or non-facing folded cross-coupling: mirror geometry_3d.py screws + flyover bridges
            lo, hi = (ci, cj) if ci < cj else (cj, ci)
            if cross_style == "coupling_screw_window" and (lo, hi) not in seen_non_facing_screws:
                seen_non_facing_screws.add((lo, hi))
                cx_sc = 0.5 * (cx1 + cx2)
                if not use_folded:
                    if hi - lo == 1:
                        skip_main_iris_screws.add(lo)
                        cy_sc = 0.0
                        sc_diam_cs = iris_screw_diams[lo]
                    else:
                        cy_sc = 0.32 * w
                        sc_diam_cs = cross_screw_default_d
                        if not is_open_channel:
                            r_sc_est = min(0.5 * sc_diam_cs, max(0.22, 0.38 * iw))
                            r_guard_cs = r_sc_est * 1.68 + (0.15 if w < 5.0 else 0.25)
                            cur_wx = -0.5 * inner_len_x
                            inline_wall_spans: list[tuple[float, float]] = []
                            for k_w in range(n - 1):
                                cur_wx += w
                                inline_wall_spans.append((cur_wx, cur_wx + iris_thicknesses[k_w]))
                                cur_wx += iris_thicknesses[k_w]
                            for wx0_cs, wx1_cs in inline_wall_spans:
                                if wx0_cs - r_guard_cs < cx_sc < wx1_cs + r_guard_cs:
                                    cand_l = wx0_cs - r_guard_cs
                                    cand_r = wx1_cs + r_guard_cs
                                    cx_sc = cand_r if cx_sc >= 0.5 * (wx0_cs + wx1_cs) else cand_l
                                    break
                else:
                    cy_sc = 0.5 * (cy1 + cy2)
                    sc_diam_cs = cross_screw_default_d
                    if any(math.hypot(cx_sc - rx, cy_sc - ry) < 0.75 * rod_d + 1.5 for rx, ry in centers):
                        cy_sc += 0.32 * w if cy_sc >= 0.0 else -0.32 * w
                r_sc = min(0.5 * sc_diam_cs, max(0.22, 0.38 * iw))
                cross_screws.append(
                    {
                        "name": f"CrossScrew_{lo + 1}_{hi + 1}",
                        "cx": round(cx_sc, 4),
                        "cy": round(cy_sc, 4),
                        "r": round(r_sc, 4),
                        "depth": round(cross_screw_depth, 4),
                    }
                )

            skip_bridge = (not use_folded) and cross_style in ("reversed_post", "coupling_screw_window") and abs(ci - cj) == 1
            if not skip_bridge:
                dx_b = cx2 - cx1
                dy_b = cy2 - cy1
                dist_b = math.hypot(dx_b, dy_b)
                if dist_b > 2.0 * bridge_clearance_r + 0.4:
                    bar_len = dist_b - 2.0 * bridge_clearance_r
                    bar_w = 2.0 * max(0.6, min(1.8, 0.12 * iw))
                    z_top = h - (0.10 if (td_thick_b > 0.0 and h < 5.0) else 0.18)
                    # Lift bridge bottom above endpoint & intermediate post + top-dielectric ceramic crowns
                    span_ids = (
                        range(min(ci, cj), max(ci, cj) + 1)
                        if (not use_folded and abs(dy_b) <= 1e-3 and abs(ci - cj) >= 2)
                        else (ci, cj)
                    )
                    max_crown_z = max(
                        rod_lens[k] + (td_thick_b if k not in inverted_posts else 0.0)
                        for k in span_ids
                    )
                    z_bot_cand = max(
                        min(max(rod_lens[ci], rod_lens[cj]) + 0.12, h - 0.48),
                        max_crown_z + (0.08 if w < 5.0 else 0.15),
                    )
                    if z_top - z_bot_cand > 1.2:
                        z_bot_cand = z_top - 1.2
                    z_bot = max(0.1, min(z_top - 0.15, z_bot_cand))
                    # Offset inline multi-cavity flyover laterally in Y when top-dielectric or tight gap risks
                    # colliding with intermediate cavity screws/rings along y=0 centerline.
                    my_bridge = 0.5 * (cy1 + cy2)
                    if (
                        not use_folded
                        and abs(dy_b) <= 1e-3
                        and abs(ci - cj) >= 2
                        and (td_thick_b > 0.0 or z_bot < max_crown_z + 0.05)
                    ):
                        lat_need = bridge_clearance_r + 0.5 * bar_w + (0.10 if w < 5.0 else 0.15)
                        lat_max = max(0.0, 0.5 * w - 0.5 * bar_w - (0.15 if w < 5.0 else 0.25))
                        my_bridge += min(lat_max, lat_need)
                    cross_bridges.append(
                        {
                            "name": f"CrossBridge_{ci + 1}_{cj + 1}_{idx_c + 1}",
                            "mx": round(0.5 * (cx1 + cx2), 4),
                            "my": round(my_bridge, 4),
                            "length": round(bar_len, 4),
                            "width": round(bar_w, 4),
                            "z_bot": round(z_bot, 4),
                            "z_dz": round(z_top - z_bot, 4),
                            "angle_deg": round(math.degrees(math.atan2(dy_b, dx_b)), 4),
                        }
                    )

    # Port definitions (exact 50-ohm analytic coaxial Wave Ports on HousingBlock outer boundary)
    raw_tap_in, raw_tap_out = float(params.tap_heights_mm[0]), float(params.tap_heights_mm[1])
    tap_z_min = 0.10 if h < 5.0 else 0.25
    tap_top_clr = 0.08 if h < 5.0 else 0.12
    port_z_min = 0.15 if h < 5.0 else 0.5
    tap_in = (
        max(max(tap_z_min, h - rod_lens[0] + tap_top_clr), min(h - tap_z_min, h - raw_tap_in))
        if 0 in inverted_posts
        else max(tap_z_min, min(max(tap_z_min, rod_lens[0] - tap_top_clr), raw_tap_in))
    )
    tap_out = (
        max(max(tap_z_min, h - rod_lens[-1] + tap_top_clr), min(h - tap_z_min, h - raw_tap_out))
        if (n - 1) in inverted_posts
        else max(tap_z_min, min(max(tap_z_min, rod_lens[-1] - tap_top_clr), raw_tap_out))
    )
    if params.port_heights_mm is not None:
        port_in = max(port_z_min, min(h - port_z_min, float(params.port_heights_mm[0])))
        port_out = max(port_z_min, min(h - port_z_min, float(params.port_heights_mm[1])))
    else:
        port_in, port_out = tap_in, tap_out

    ports_spec: list[dict[str, Any]] = []
    for p_idx, cav_i, tz, pz in ((1, 0, tap_in, port_in), (2, n - 1, tap_out, port_out)):
        cx_c, cy_c = centers[cav_i]
        # Determine outward axis & sign matching geometry_3d.py
        if port_face == "bottom_floor":
            axis, sign = "Z", -1.0
        elif port_face == "end_wall":
            if use_folded:
                axis, sign = "X", -1.0
            else:
                axis, sign = "X", (-1.0 if p_idx == 1 else 1.0)
        else:  # side_wall
            if use_folded or use_box_grid:
                axis, sign = "Y", (1.0 if p_idx == 1 else -1.0)
            elif use_ct and p_idx == 2 and p2_on_pos_y_ct:
                axis, sign = "Y", 1.0
            else:
                axis, sign = "Y", -1.0

        # Exact 50-ohm hermetic glass bead / feedthrough dimensions (single resolver, never enlarge r_diel!)
        r_pin = float(ft["r_pin"])
        r_diel = float(ft["r_diel"])
        r_sleeve = float(ft["r_sleeve"])
        # Clamp port height so sleeve/dielectric never clips floor/ceiling (never shrink r_diel!)
        if axis != "Z":
            slv_margin = max(0.15, r_sleeve + 0.12) if h < 5.0 else max(0.5, r_sleeve + 0.35)
            min_pz = min(0.5 * h, slv_margin)
            max_pz = max(min_pz, h - min_pz)
            pz = max(min_pz, min(max_pz, pz))

        has_port_overhang = (
            post_style in ("top_hat_disk", "stepped_sir")
            or (post_style == "t_shaped_sir" and axis == "Y")
        )
        clear_r = (0.5 * hat_d) if has_port_overhang else rod_r
        is_mmw = w < 5.0 or h < 5.0
        wall_dist_p = (
            ((s_end_in if p_idx == 1 else s_end_out) if is_open_channel else (0.5 * w))
            if axis == "X"
            else (0.5 * w)
        )
        max_pin_in = max(0.20 if is_mmw else 0.8, wall_dist_p - clear_r - (0.15 if is_mmw else 0.5))
        eff_pin_in = max(0.18 if is_mmw else 0.6, min(ft_pin_in, max_pin_in))
        g_min_w = 0.15 if is_mmw else 0.5
        min_sh_w = (
            (0.12 if is_mmw else 0.35)
            if (has_port_overhang or post_style == "t_shaped_sir")
            else (0.18 if is_mmw else 0.55)
        )
        max_safe_g_wall = max(g_min_w, wall_dist_p - clear_r - min_sh_w)
        g_wall = max(g_min_w, min(max_safe_g_wall, tap_wall_gap_req))

        jog_lo_rad = clear_r + r_pin + (0.12 if is_mmw else 0.4)
        jog_hi_rad = max(jog_lo_rad, 0.5 * w - r_pin - (0.12 if is_mmw else 0.25))
        jog_rad = max(jog_lo_rad, min(jog_hi_rad, 0.5 * (clear_r + 0.5 * w)))
        if axis == "Y":
            inner_wall = cy_c + sign * (0.5 * w)
            outer_wall = -outer_y_neg if sign < 0 else outer_y_pos
            jog_y = cy_c + sign * jog_rad
            p_center_outer = [cx_c, outer_wall, pz]
            p_center_inner = [cx_c, inner_wall, pz]
            jog_pt = [cx_c, jog_y, pz]
            tap_pt = [cx_c, jog_y, tz]
            post_pt = [cx_c, cy_c, tz]
        elif axis == "X":
            wall_dist_x = (s_end_in if p_idx == 1 else s_end_out) if is_open_channel else (0.5 * w)
            jog_rad_x = max(
                jog_lo_rad,
                min(max(jog_lo_rad, wall_dist_x - r_pin - (0.12 if is_mmw else 0.25)), 0.5 * (clear_r + wall_dist_x)),
            )
            inner_wall = cx_c + sign * wall_dist_x
            outer_wall = -outer_x_neg if sign < 0 else outer_x_pos
            jog_x = cx_c + sign * jog_rad_x
            p_center_outer = [outer_wall, cy_c, pz]
            p_center_inner = [inner_wall, cy_c, pz]
            jog_pt = [jog_x, cy_c, pz]
            tap_pt = [jog_x, cy_c, tz]
            post_pt = [cx_c, cy_c, tz]
        else:  # bottom_floor (-Z)
            from bridge_em.geometry_3d import _floor_port_offset

            off_dir = -1.0 if (p_idx == 1 or use_folded) else 1.0
            f_off = _floor_port_offset(
                params=params,
                rod_len=float(rod_lens[cav_i]),
                teflon_r=max(r_diel, r_sleeve),
                post_inverted=(cav_i in inverted_posts),
            )
            px = cx_c + off_dir * f_off
            p_center_outer = [px, cy_c, -walls["t_z_bot"]]
            p_center_inner = [px, cy_c, 0.0]
            jog_pt = [px, cy_c, tz]
            tap_pt = [px, cy_c, tz]
            post_pt = [cx_c, cy_c, tz]

        ports_spec.append(
            {
                "name": f"Port{p_idx}",
                "cav_idx": cav_i,
                "axis": axis,
                "sign": sign,
                "r_diel": round(r_diel, 4),
                "r_pin": round(r_pin, 4),
                "r_sleeve": round(r_sleeve, 4),
                "diel_er": round(ft_er, 4),
                "diel_tand": round(ft_tand, 6),
                "diel_kind": ft_diel_kind,
                "pin_in_mm": round(eff_pin_in, 4),
                "g_wall_mm": round(g_wall, 4),
                "tap_connection_style": tap_conn_style,
                "tap_arm_width_mm": round(tap_arm_w, 4),
                "tap_arm_thickness_mm": round(tap_arm_t, 4),
                "outer": [round(v, 4) for v in p_center_outer],
                "inner": [round(v, 4) for v in p_center_inner],
                "jog": [round(v, 4) for v in jog_pt],
                "tap": [round(v, 4) for v in tap_pt],
                "post": [round(v, 4) for v in post_pt],
                "probe_gap_mm": round(float(params.probe_gap_mm), 4),
                "loop_area_mm2": round(float(params.loop_area_mm2), 4),
                "rod_r": round(rod_r, 4),
                "clear_r": round(clear_r, 4),
                "has_head_overhang": bool(has_port_overhang and axis != "Z"),
                "inverted": cav_i in inverted_posts,
            }
        )

    sym_plane: str | None = None
    sym_axis: str | None = None
    keep_side: str | None = None
    if is_long_h_sym:
        # Longitudinal Y=0 Perfect-H symmetry: keep ALL N resonators, ALL irises/pitches,
        # and BOTH Port1 & Port2 (sliced cleanly along Y>=0 / ZX plane in build_native_coax).
        sym_plane, sym_axis, keep_side = "ZX", "Y", "PositiveOnly"
        cross_screws = [
            {**cs, "on_sym_plane": abs(float(cs["cy"])) <= 1e-3}
            for cs in cross_screws
            if float(cs["cy"]) >= -1e-3
        ]
        cross_bridges = [
            {**cb, "split_sym": abs(float(cb["my"])) <= 1e-3}
            for cb in cross_bridges
            if float(cb["my"]) >= -1e-3
        ]
    elif is_even_odd_sym:
        half_count = (n + 1) // 2
        rod_lens = [0.5 * (rod_lens[i] + rod_lens[n - 1 - i]) for i in range(half_count)]
        screw_depths = [0.5 * (screw_depths[i] + screw_depths[n - 1 - i]) for i in range(half_count)]
        tuning_screw_diams = [
            round(0.5 * (tuning_screw_diams[i] + tuning_screw_diams[n - 1 - i]), 4)
            for i in range(half_count)
        ]
        centers = centers[:half_count]
        inverted_posts = {i for i in inverted_posts if i < half_count}

        # Symmetrize Port1 Z heights with Port2 and keep only Port1
        if len(ports_spec) >= 2:
            p1 = dict(ports_spec[0])
            p2 = ports_spec[1]
            avg_tap_z = round(0.5 * (float(p1["tap"][2]) + float(p2["tap"][2])), 4)
            p1["tap"] = [p1["tap"][0], p1["tap"][1], avg_tap_z]
            p1["post"] = [p1["post"][0], p1["post"][1], avg_tap_z]
            if p1["axis"] != "Z":
                avg_port_z = round(0.5 * (float(p1["outer"][2]) + float(p2["outer"][2])), 4)
                p1["outer"] = [p1["outer"][0], p1["outer"][1], avg_port_z]
                p1["inner"] = [p1["inner"][0], p1["inner"][1], avg_port_z]
                p1["jog"] = [p1["jog"][0], p1["jog"][1], avg_port_z]
            else:
                p1["jog"] = [p1["jog"][0], p1["jog"][1], avg_tap_z]
            ports_spec = [p1]

        half_irises: list[dict[str, Any]] = []
        n_half_irises = (n // 2) if main_irises else 0
        for i in range(n_half_irises):
            ir = dict(main_irises[i])
            mirror_idx = (n - 2) - i
            if mirror_idx != i and 0 <= mirror_idx < len(main_irises):
                avg_w = round(0.5 * (float(ir["width"]) + float(main_irises[mirror_idx]["width"])), 4)
                avg_h_ir = round(
                    0.5 * (float(ir.get("height", h)) + float(main_irises[mirror_idx].get("height", h))),
                    4,
                )
                avg_sc = round(
                    0.5 * (float(ir.get("screw_depth", 0.0)) + float(main_irises[mirror_idx].get("screw_depth", 0.0))),
                    4,
                )
                avg_sd_ir = round(
                    0.5 * (
                        float(ir.get("screw_diameter_mm", screw_d))
                        + float(main_irises[mirror_idx].get("screw_diameter_mm", screw_d))
                    ),
                    4,
                )
                ir["width"] = avg_w
                ir["height"] = avg_h_ir
                ir["screw_depth"] = avg_sc
                ir["screw_diameter_mm"] = avg_sd_ir
                if ir["orient"] == "x":
                    ir["dy"] = avg_w
                    ir["y0"] = round(float(ir["cy"]) - 0.5 * avg_w, 4)
                else:
                    ir["dx"] = avg_w
                    ir["x0"] = round(float(ir["cx"]) - 0.5 * avg_w, 4)
            ti_local = float(ir.get("thickness", t_mid))
            if use_folded and abs(float(ir["cy"])) < 1e-3:
                ir["y0"] = 0.0
                ir["dy"] = round(0.5 * ti_local + ov, 4)
                ir["on_sym_plane"] = True
            elif (not use_folded) and abs(float(ir["cx"])) < 1e-3:
                ir["x0"] = round(-0.5 * ti_local - ov, 4)
                ir["dx"] = round(0.5 * ti_local + ov, 4)
                ir["on_sym_plane"] = True
            elif (not use_folded) and float(ir["x0"]) + float(ir["dx"]) > 0.0:
                ir["dx"] = round(max(0.1, 0.0 - float(ir["x0"])), 4)
            elif use_folded and float(ir["y0"]) < 0.0:
                y1_orig = float(ir["y0"]) + float(ir["dy"])
                ir["y0"] = 0.0
                ir["dy"] = round(max(0.1, y1_orig), 4)
            half_irises.append(ir)
        main_irises = half_irises
        skip_main_iris_screws = {k for k in skip_main_iris_screws if k < len(main_irises)}

        if use_folded:
            sym_plane, sym_axis, keep_side = "ZX", "Y", "PositiveOnly"
            open_cross_irises = [
                {
                    **ir,
                    "y0": 0.0,
                    "dy": round(0.5 * t_mid + ov, 4),
                    "on_sym_plane": True,
                }
                for ir in open_cross_irises
            ]
            cross_probes = [
                {
                    **cp,
                    "bush_len": round(0.5 * float(cp["bush_len"]), 4),
                    "probe_len": round(0.5 * float(cp["probe_len"]), 4),
                    "half_cut": True,
                }
                for cp in cross_probes
            ]
            cross_screws = [
                {**cs, "on_sym_plane": abs(float(cs["cy"])) <= 1e-3}
                for cs in cross_screws
                if float(cs["cy"]) >= -1e-3
            ]
            kept_bridges: list[dict[str, Any]] = []
            for cb in cross_bridges:
                ang_r = math.radians(float(cb.get("angle_deg", 0.0)))
                y_half = 0.5 * (
                    abs(float(cb["length"]) * math.sin(ang_r)) + abs(float(cb["width"]) * math.cos(ang_r))
                )
                if float(cb["my"]) + y_half <= 1e-3:
                    continue
                kept_bridges.append({**cb, "split_sym": (float(cb["my"]) - y_half) < -1e-3})
            cross_bridges = kept_bridges
        else:
            sym_plane, sym_axis, keep_side = "YZ", "X", "NegativeOnly"
            cross_screws = [
                {**cs, "on_sym_plane": abs(float(cs["cx"])) <= 1e-3}
                for cs in cross_screws
                if float(cs["cx"]) <= 1e-3
            ]
            kept_bridges = []
            for cb in cross_bridges:
                ang_r = math.radians(float(cb.get("angle_deg", 0.0)))
                x_half = 0.5 * (
                    abs(float(cb["length"]) * math.cos(ang_r)) + abs(float(cb["width"]) * math.sin(ang_r))
                )
                if float(cb["mx"]) - x_half >= -1e-3:
                    continue
                kept_bridges.append({**cb, "split_sym": (float(cb["mx"]) + x_half) > 1e-3})
            cross_bridges = kept_bridges

    return {
        "order": n,
        "layout": (
            "cul_de_sac"
            if use_cul_de_sac
            else (
                "cascaded_triplet"
                if use_ct
                else ("box_grid" if use_box_grid else ("u_folded" if use_folded else "inline"))
            )
        ),
        "half_symmetry": bool(eff_half),
        "symmetry_mode": resolved_sym_mode,
        "symmetry_plane": sym_plane,
        "symmetry_axis": sym_axis,
        "keep_side": keep_side,
        "cavity_width_mm": round(w, 4),
        "cavity_height_mm": round(h, 4),
        "wall_thickness_mm": round(t_w, 4),
        "cover_thickness_mm": round(walls["t_cover"], 4),
        "side_wall_thickness_mm": round(walls["t_side"], 4),
        "port_wall_thickness_mm": round(walls["t_port"], 4),
        "wall_thicknesses_mm": {k: round(v, 4) for k, v in walls.items()},
        "iris_thickness_mm": round(t_iris, 4),
        **(ct_widths.metadata() if use_ct else {}),
        "iris_mid_thickness_mm": round(t_mid, 4),
        "iris_thicknesses_mm": [round(v, 4) for v in iris_thicknesses],
        "iris_heights_mm": [round(v, 4) for v in iris_heights],
        "iris_screw_depths_mm": [round(float(ir.get("screw_depth", 0.0)), 4) for ir in main_irises],
        "iris_screw_diameter_mm": (
            round(float(params.iris_screw_diameter_mm), 4)
            if getattr(params, "iris_screw_diameter_mm", None) is not None
            else None
        ),
        "iris_screw_diameters_mm": [
            round(float(ir.get("screw_diameter_mm", screw_d)), 4) for ir in main_irises
        ],
        "feedthrough_er": round(ft_er, 4),
        "feedthrough_tand": round(ft_tand, 6),
        "feedthrough_dielectric": ft_diel_kind,
        "tap_connection_style": tap_conn_style,
        "outer_x": round(outer_x, 4),
        "outer_y": round(outer_y, 4),
        "outer_x_neg": round(outer_x_neg, 4),
        "outer_x_pos": round(outer_x_pos, 4),
        "outer_y_neg": round(outer_y_neg, 4),
        "outer_y_pos": round(outer_y_pos, 4),
        "channel_mode": "open_channel" if is_open_channel else "iris_septum",
        "post_spacings_mm": [round(v, 4) for v in post_spacings],
        "end_wall_clearances_mm": [round(s_end_in, 4), round(s_end_out, 4)],
        "inner_len_x": round(inner_len_x, 4),
        "cross_section": cav_xs,
        "cavity_corner_radius_mm": round(float(getattr(params, "cavity_corner_radius_mm", 0.0)), 4),
        "post_cross_section": post_xs,
        "post_style": post_style,
        "rod_diameter_mm": round(rod_d, 4),
        "rod_lengths_mm": [round(v, 4) for v in rod_lens],
        "top_hat_diameter_mm": round(hat_d, 4),
        "top_hat_thickness_mm": round(hat_t, 4),
        "hollow_bore_diameter_mm": round(bore_d, 4),
        "hollow_bore_depth_mm": round(bore_depth, 4),
        "tuning_screw_diameter_mm": round(screw_d, 4),
        "tuning_screw_diameters_mm": [round(v, 4) for v in tuning_screw_diams],
        "tuning_screw_depths_mm": [round(v, 4) for v in screw_depths],
        "iris_coupling_screw_depth_mm": round(iris_screw_d, 4),
        "tap_style": tap_style,
        "port_face": port_face,
        "housing_material": str(getattr(params, "housing_material", "silver")),
        "resonator_material": str(getattr(params, "resonator_material", None) or getattr(params, "housing_material", "silver")),
        "screw_material": str(getattr(params, "screw_material", "silver")),
        "waveport_deembed": bool(getattr(params, "waveport_deembed", True)),
        "centers": centers,
        "inverted_posts": sorted(inverted_posts),
        "main_irises": main_irises,
        "open_cross_irises": open_cross_irises,
        "cross_probes": cross_probes,
        "cross_screws": cross_screws,
        "cross_bridges": cross_bridges,
        "skip_main_iris_screws": sorted(skip_main_iris_screws),
        "ports": ports_spec,
        "top_dielectric": (
            {
                "enabled": True,
                "preset": resolved_top_diel.preset,
                "label": resolved_top_diel.label,
                "er": round(resolved_top_diel.er, 4),
                "tan_d": round(resolved_top_diel.tan_d, 6),
                "material_name": resolved_top_diel.material_name,
                "od_mm": round(resolved_top_diel.od_mm, 4),
                "id_mm": round(resolved_top_diel.id_mm, 4),
                "thickness_mm": round(resolved_top_diel.thickness_mm, 4),
                "min_residual_air_gap_mm": round(resolved_top_diel.min_residual_air_gap_mm, 4),
            }
            if resolved_top_diel.enabled
            else {"enabled": False}
        ),
    }

