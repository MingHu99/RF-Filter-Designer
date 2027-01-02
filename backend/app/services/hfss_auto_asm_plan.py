"""Coaxial Auto-ASM variable planning and scaled quasi-Newton helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.core.asm_math import solve_trust_region_lm_step, update_sparse_scaled_broyden


@dataclass
class AsmVarSpec:
    """Single optimization variable mapped cleanly to HFSS variable name(s) and coarse matrix entry."""

    name: str
    hfss_vars: tuple[str, ...]
    kind: str  # rod | screw | iris_screw | tap | iris_w | cross_pen | cross_w
    index: tuple[int, ...]
    lo: float
    hi: float
    max_step: float
    init_val: float
    init_diag_sens: float


def _format_metric_screw_tag(diam_mm: float) -> str:
    for d_std, label in (
        (4.0, "M4"),
        (3.0, "M3"),
        (2.5, "M2.5"),
        (2.0, "M2"),
        (1.6, "M1.6"),
        (1.2, "M1.2"),
        (1.0, "M1.0"),
        (0.8, "M0.8"),
    ):
        if abs(float(diam_mm) - d_std) <= 0.03:
            return label
    return f"Ø{float(diam_mm):.2g}mm"


def _format_screw_summary(diams: list[float]) -> str:
    seen: list[str] = []
    for d in diams:
        tag = _format_metric_screw_tag(d)
        if tag not in seen:
            seen.append(tag)
    return "/".join(seen) if seen else "M3"


def build_asm_variable_plan(
    *,
    order: int,
    cavity_w: float,
    cavity_h: float,
    rod_d: float,
    hat_d: float | None,
    post_style: str,
    rod_lengths: list[float],
    screw_depths: list[float],
    iris_widths: list[float],
    iris_thickness_mm: float = 3.0,
    iris_screw_depths: list[float] | None = None,
    iris_heights: list[float] | None = None,
    tap_heights: tuple[float, float],
    cross_pairs: list[tuple[int, int]],
    cross_style: str,
    cross_widths: dict[tuple[int, int], float],
    cross_pens: dict[tuple[int, int], float],
    mode: str,
    half_symmetry: bool,
    include_iris_heights: bool = False,
    active_cross_probe_pairs: set[tuple[int, int]] | None = None,
    active_cross_iris_pairs: set[tuple[int, int]] | None = None,
    active_main_iris_slots: set[int] | None = None,
    negative_pairs: set[tuple[int, int]] | None = None,
    escalated_iris_indices: set[int] | None = None,
    tuning_screw_diameters: list[float] | None = None,
    iris_screw_diameters: list[float] | None = None,
    channel_mode: str = "iris_septum",
    post_spacings: list[float] | None = None,
    hfss_has_both_sides: bool = False,
    center_freq_mhz: float | None = None,
    bandwidth_mhz: float | None = None,
    top_diel_enabled: bool = False,
    top_diel_thickness_mm: float = 0.0,
    top_diel_id_mm: float | None = None,
) -> list[AsmVarSpec]:
    """Construct a fixed-dimension variable plan for Scaled-LM Broyden Auto-ASM."""
    n = order
    vars_plan: list[AsmVarSpec] = []
    n_res = (n + 1) // 2 if half_symmetry else n
    n_iris = n // 2 if half_symmetry else (n - 1)
    pair_both = bool(half_symmetry and hfss_has_both_sides)

    def _pair_res_vars(prefix: str, idx: int) -> tuple[str, ...]:
        v_l = f"{prefix}{idx + 1}"
        if pair_both:
            m_i = n - 1 - idx
            if m_i != idx:
                return (v_l, f"{prefix}{m_i + 1}")
        return (v_l,)

    def _pair_iris_vars(prefix: str, idx: int) -> tuple[str, ...]:
        v_l = f"{prefix}{idx + 1}_{idx + 2}"
        if pair_both:
            m_i = n - 2 - idx
            if m_i != idx:
                return (v_l, f"{prefix}{m_i + 1}_{m_i + 2}")
        return (v_l,)
    iris_sc_list = (
        list(iris_screw_depths)
        if iris_screw_depths is not None and len(iris_screw_depths) == n - 1
        else [0.0] * (n - 1)
    )
    t_diam_list = (
        [float(v) for v in tuning_screw_diameters]
        if tuning_screw_diameters is not None and len(tuning_screw_diameters) == n
        else [3.0] * n
    )
    ir_diam_list = (
        [float(v) for v in iris_screw_diameters]
        if iris_screw_diameters is not None and len(iris_screw_diameters) == n - 1
        else [3.0] * (n - 1)
    )

    is_mmw = cavity_w < 5.0 or cavity_h < 5.0
    td_active = bool(top_diel_enabled) and float(top_diel_thickness_mm) > 0.0 and post_style == "straight_rod"
    td_t = float(top_diel_thickness_mm) if td_active else 0.0
    td_id = float(top_diel_id_mm) if (td_active and top_diel_id_mm is not None) else 0.0
    td_rad_clr = 0.08 if is_mmw else 0.15
    td_min_air = 0.08 if is_mmw else 0.12

    if mode == "screw_tune":
        # Jointly tune resonator frequency screws (M_ii) AND per-iris top-lid coupling screws (M_{i,i+1})
        sd_clr = 0.12 if is_mmw else 0.35
        sd_lo = 0.02 if is_mmw else 0.05
        for i in range(n_res):
            rl = rod_lengths[i]
            narrow_td_bore = td_active and (td_id < t_diam_list[i] + 2.0 * td_rad_clr)
            if narrow_td_bore:
                # Solid disk or narrow-bore ceramic ring: screw must stop above ceramic top face!
                max_sd = max(sd_lo, cavity_h - rl - td_t - max(0.08, sd_clr))
            else:
                max_sd = max(sd_lo + 0.08, cavity_h - rl - sd_clr)
            t_scale = float(np.clip((t_diam_list[i] / 3.0) ** 1.6, 0.12, 2.2))
            sd_step = (
                round(min(0.18, max(0.04, 0.25 * max_sd)), 4)
                if is_mmw
                else round(float(np.clip(0.6 / math.sqrt(t_scale), 0.4, 1.2)), 4)
            )
            eff_gap_base = cavity_h - float(rod_lengths[i]) - (td_t if narrow_td_bore else 0.0)
            gap_i = max(0.25, eff_gap_base - float(screw_depths[i]))
            fbw_sc = (
                float(np.clip(float(bandwidth_mhz) / max(float(center_freq_mhz), 1.0), 0.004, 0.4))
                if (center_freq_mhz and bandwidth_mhz and center_freq_mhz > 0 and bandwidth_mhz > 0)
                else 0.04
            )
            # Physics scaling: df/d_screw scales with (d/3)^1.6 / gap^0.6, dM/d_screw = (2/BW)*df/d_screw
            screw_sens = round(
                float(np.clip(1.8 * t_scale * (0.04 / fbw_sc) * ((3.0 / gap_i) ** 0.5), 0.4, 60.0)),
                4,
            )
            vars_plan.append(
                AsmVarSpec(
                    name=f"screw_depth_{i + 1}",
                    hfss_vars=_pair_res_vars("screw_depth_", i),
                    kind="screw",
                    index=(i,),
                    lo=sd_lo,
                    hi=max_sd,
                    max_step=sd_step,
                    init_val=max(sd_lo, min(max_sd, float(screw_depths[i]))),
                    init_diag_sens=screw_sens,
                )
            )
        max_iris_sc = max(0.25, cavity_h - (0.25 if is_mmw else 1.5))
        neg_set_plan = negative_pairs or set()
        if channel_mode != "open_channel":
            for i in range(n_iris):
                if float(iris_widths[i]) <= 1e-6:
                    continue
                if active_main_iris_slots is not None and i not in active_main_iris_slots:
                    continue
                ir_scale = float(np.clip((ir_diam_list[i] / 3.0) ** 1.5, 0.12, 2.2))
                ir_step = (
                    round(min(0.25, max(0.06, 0.25 * max_iris_sc)), 4)
                    if is_mmw
                    else round(float(np.clip(1.2 / math.sqrt(ir_scale), 0.8, 2.4)), 4)
                )
                sgn_ir = -1.0 if (i, i + 1) in neg_set_plan else 1.0
                vars_plan.append(
                    AsmVarSpec(
                        name=f"iris_screw_{i + 1}_{i + 2}",
                        hfss_vars=_pair_iris_vars("iris_screw_", i),
                        kind="iris_screw",
                        index=(i,),
                        lo=sd_lo,
                        hi=max_iris_sc,
                        max_step=ir_step,
                        init_val=max(0.08 if is_mmw else 0.25, min(max_iris_sc, float(iris_sc_list[i]))),
                        init_diag_sens=round(sgn_ir * 0.09 * ir_scale, 4),  # scaled by (d/3.0)^1.5 for M0.8..M4
                    )
                )
        return vars_plan

    # design_screwless mode (3-axis CNC full-height slots): rods + taps + iris_w + cross_pen/w
    fbw_est = (
        float(np.clip(float(bandwidth_mhz) / max(float(center_freq_mhz), 1.0), 0.005, 0.5))
        if (center_freq_mhz and bandwidth_mhz and center_freq_mhz > 0 and bandwidth_mhz > 0)
        else None
    )
    for i in range(n_res):
        sd = screw_depths[i]
        rl_i = max(0.25, float(rod_lengths[i]))
        rod_lo = max(0.30, 0.25 * cavity_h) if cavity_h < 5.0 else max(2.0, 0.25 * cavity_h)
        rod_clr = 0.12 if cavity_h < 5.0 else 0.5
        if td_active:
            narrow_td_bore = td_id < t_diam_list[i] + 2.0 * td_rad_clr
            td_lid_lim = cavity_h - td_t - max(td_min_air, (sd + rod_clr) if (narrow_td_bore and sd > 0.005) else td_min_air)
            screw_lim = cavity_h - sd - rod_clr
            raw_rod_hi = min(screw_lim, td_lid_lim)
            rod_lo = min(rod_lo, max(0.25, raw_rod_hi - 0.15))
            rod_hi = max(rod_lo + 0.05, raw_rod_hi)
        else:
            rod_hi = max(rod_lo + 0.15, cavity_h - sd - rod_clr)
        # Exact TEM scaling: dM_ii/dL = -(2/BW)*(df/dL) ≈ 2 / (FBW * L)
        if fbw_est is not None:
            rod_sens = round(float(np.clip(2.0 / (fbw_est * rl_i), 1.0, 80.0)), 4)
        else:
            rod_sens = round(float(np.clip(5.0 * (25.0 / rl_i), 1.0, 80.0)), 4) if is_mmw else 5.0
        rod_max_step = (
            round(min(0.35, max(0.03, 1.5 / rod_sens)), 4)
            if is_mmw
            else min(0.35, max(0.06, 0.12 * cavity_h))
        )
        vars_plan.append(
            AsmVarSpec(
                name=f"rod_L{i + 1}",
                hfss_vars=_pair_res_vars("rod_L", i),
                kind="rod",
                index=(i,),
                lo=rod_lo,
                hi=rod_hi,
                max_step=rod_max_step,
                init_val=max(rod_lo, min(rod_hi, float(rod_lengths[i]))),
                init_diag_sens=rod_sens,
            )
        )

    # Port tap height(s)
    tap_lo = 0.12 if cavity_h < 5.0 else 1.2
    tap_margin = 0.15 if cavity_h < 5.0 else 1.5
    tap_step = (
        min(0.25, max(0.06, 0.12 * cavity_h))
        if is_mmw
        else min(1.0, max(0.20, 0.10 * cavity_h))
    )
    # Physical direct-tap scaling: d|M_S1|/dh ≈ 0.70 * |M_S1| / h_tap ≈ 0.75 / h_tap
    tap_sens = round(float(np.clip(0.75 / max(float(tap_heights[0]), 0.15), 0.08, 6.0)), 4)
    vars_plan.append(
        AsmVarSpec(
            name="tap_h_in",
            hfss_vars=("tap_h_in", "tap_h_out") if pair_both else ("tap_h_in",),
            kind="tap",
            index=(0,),
            lo=tap_lo,
            hi=max(tap_lo + 0.1, rod_lengths[0] - tap_margin),
            max_step=tap_step,
            init_val=float(tap_heights[0]),
            init_diag_sens=tap_sens,
        )
    )
    if not half_symmetry:
        out_inverted = (cross_style == "interdigital_inline") and ((n - 1) % 2 == 1)
        tap_sens_out = round(float(np.clip(0.75 / max(float(tap_heights[1]), 0.15), 0.08, 6.0)), 4)
        if out_inverted:
            # Inverted output post hangs from z=cavity_h down to cavity_h - rod_L[-1];
            # solvers.py defines HFSS variable tap_h_out in world Z = cavity_h - raw_tap_out.
            out_lo = max(tap_lo, cavity_h - rod_lengths[-1] + tap_margin)
            out_hi = max(out_lo + 0.1, cavity_h - tap_lo)
            out_init = float(np.clip(cavity_h - float(tap_heights[1]), out_lo, out_hi))
            out_sens = -tap_sens_out  # moving toward z=cavity_h (shorted top root) reduces Qe -> lowers M_NL
        else:
            out_lo = tap_lo
            out_hi = max(out_lo + 0.1, rod_lengths[-1] - tap_margin)
            out_init = float(tap_heights[1])
            out_sens = tap_sens_out
        vars_plan.append(
            AsmVarSpec(
                name="tap_h_out",
                hfss_vars=("tap_h_out",),
                kind="tap",
                index=(1,),
                lo=out_lo,
                hi=out_hi,
                max_step=tap_step,
                init_val=out_init,
                init_diag_sens=out_sens,
            )
        )

    # Main coupling variables:
    # - open_channel interdigital: inter-post pitches pitch_i_{i+1} with NEGATIVE sensitivity (dM/ds < 0)
    # - iris_septum: full-height 3-axis CNC iris widths (or escalated top-lid coupling screws)
    if channel_mode == "open_channel":
        max_span_p = max(
            rod_d,
            float(hat_d) if (hat_d and post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir")) else rod_d,
        )
        p_lo = max_span_p + 0.25
        p_hi = max(p_lo + 0.5, 2.4 * cavity_w)
        sp_list = list(post_spacings) if (post_spacings and len(post_spacings) == n - 1) else list(iris_widths)
        for i in range(n_iris):
            s0 = float(sp_list[i]) if i < len(sp_list) else max(p_lo + 0.3, 0.9 * cavity_w)
            pitch_sens = round(-float(np.clip(1.6 / max(s0, 0.4), 0.25, 12.0)), 4)
            vars_plan.append(
                AsmVarSpec(
                    name=f"pitch_{i + 1}_{i + 2}",
                    hfss_vars=_pair_iris_vars("pitch_", i),
                    kind="pitch",
                    index=(i,),
                    lo=p_lo,
                    hi=p_hi,
                    max_step=round(min(0.18, max(0.05, 0.12 * s0)), 4),
                    init_val=float(np.clip(s0, p_lo, p_hi)),
                    init_diag_sens=pitch_sens,
                )
            )
    else:
        esc_set = set(escalated_iris_indices or ())
        neg_set_plan = negative_pairs or set()
        max_iris_sc = max(0.35, cavity_h - (0.25 if cavity_h < 5.0 else 2.0))
        iris_lo = max(0.35, 0.15 * cavity_w) if cavity_w < 6.0 else max(2.0, 0.15 * cavity_w)
        min_fin_asm = 0.20 if cavity_w < 6.0 else 1.2
        iris_hi = max(iris_lo + 0.15, min(0.925 * cavity_w, cavity_w - min_fin_asm))
        iris_step = min(2.4, max(0.15, 0.10 * cavity_w))
        ct_widths = None
        if cross_pairs and all(abs(a - b) == 2 for a, b in cross_pairs):
            from app.runtime_paths import ensure_bundle_root_on_sys_path

            ensure_bundle_root_on_sys_path()
            from bridge_em.coax_layouts_advanced_3d import resolve_ct_iris_widths
            from bridge_em.coax_params import resolve_cascaded_triplet_layout

            layout = resolve_cascaded_triplet_layout(
                n, iris_widths, [(a, b, 1.0) for a, b in cross_pairs]
            )
            if layout is not None:
                ct_widths = resolve_ct_iris_widths(cavity_w, iris_thickness_mm, iris_widths, layout[1])
        for i in range(n_iris):
            if float(iris_widths[i]) <= 1e-6:
                continue
            if active_main_iris_slots is not None and i not in active_main_iris_slots:
                continue
            sgn_ir = -1.0 if (i, i + 1) in neg_set_plan else 1.0
            if i in esc_set:
                ir_scale = float(np.clip((ir_diam_list[i] / 3.0) ** 1.5, 0.15, 2.2))
                ir_max_step = (
                    round(min(0.35 * max_iris_sc, max(0.08, 0.25 * max_iris_sc)), 4)
                    if is_mmw
                    else round(float(np.clip(2.5 / math.sqrt(ir_scale), 0.3, 4.5)), 4)
                )
                vars_plan.append(
                    AsmVarSpec(
                        name=f"iris_screw_{i + 1}_{i + 2}",
                        hfss_vars=_pair_iris_vars("iris_screw_", i),
                        kind="iris_screw",
                        index=(i,),
                        lo=0.10 if cavity_h < 5.0 else 0.5,
                        hi=max_iris_sc,
                        max_step=ir_max_step,
                        init_val=max(0.15 if cavity_h < 5.0 else 1.0, float(iris_sc_list[i])),
                        init_diag_sens=round(sgn_ir * 0.075 * ir_scale, 4),
                    )
                )
            else:
                initial = float(iris_widths[i])
                lower, upper = iris_lo, iris_hi
                if ct_widths is not None:
                    initial = ct_widths.effective[i]
                    lower = max(ct_widths.minimum, min(iris_lo, initial))
                    upper = ct_widths.upper[i] if ct_widths.upper[i] < iris_hi else max(initial, iris_hi)
                w0_i = max(0.35, initial)
                # Bethe iris scaling: dM/dw ≈ 2.6 * |M_nom| / w (~1.8 / w_mm for typical M≈0.7)
                iris_sens = round(sgn_ir * float(np.clip(1.8 / w0_i, 0.08, 12.0)), 4)
                vars_plan.append(
                    AsmVarSpec(
                        name=f"iris_w_{i + 1}_{i + 2}",
                        hfss_vars=_pair_iris_vars("iris_w_", i),
                        kind="iris_w",
                        index=(i,),
                        lo=lower,
                        hi=upper,
                        max_step=iris_step,
                        init_val=initial,
                        init_diag_sens=iris_sens,
                    )
                )

    # Cross-couplings (deduplicate mirrored pairs in half-symmetry and only emit
    # variables that actually exist in the generated native HFSS design — supporting
    # mixed positive open irises + negative capacitive probes on 2xM box_grid topologies!)
    seen_pairs: set[tuple[int, int]] = set()
    r_post = 0.5 * (hat_d if (hat_d and post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir")) else rod_d)
    all_cross_candidates: list[tuple[int, int]] = list(cross_pairs)
    if active_cross_probe_pairs:
        for p_pr in sorted(active_cross_probe_pairs):
            if p_pr not in all_cross_candidates and (p_pr[1], p_pr[0]) not in all_cross_candidates:
                all_cross_candidates.append(p_pr)
    for ci, cj in all_cross_candidates:
        lo, hi = (ci, cj) if ci < cj else (cj, ci)
        if (lo, hi) in seen_pairs:
            continue
        if half_symmetry:
            m_lo, m_hi = n - 1 - hi, n - 1 - lo
            if (m_lo, m_hi) in seen_pairs:
                continue
        seen_pairs.add((lo, hi))
        if active_cross_probe_pairs is not None or active_cross_iris_pairs is not None:
            is_probe_pair = active_cross_probe_pairs is not None and (lo, hi) in active_cross_probe_pairs
            is_open_iris_pair = active_cross_iris_pairs is not None and (lo, hi) in active_cross_iris_pairs
        else:
            is_probe_pair = cross_style == "capacitive_probe"
            is_open_iris_pair = not is_probe_pair

        if is_probe_pair:
            max_pen = max(0.25, 0.5 * cavity_w - r_post - (0.15 if cavity_w < 6.0 else 0.65))
            init_pen = float(cross_pens.get((lo, hi), min(3.2, max_pen)))
            pen_sens = round(-float(np.clip(0.45 / max(init_pen, 0.25), 0.08, 4.0)), 4)
            vars_plan.append(
                AsmVarSpec(
                    name=f"cross_pen_{lo + 1}_{hi + 1}",
                    hfss_vars=(f"cross_pen_{lo + 1}_{hi + 1}",),
                    kind="cross_pen",
                    index=(lo, hi),
                    lo=0.15 if cavity_w < 6.0 else 0.6,
                    hi=max_pen,
                    max_step=min(0.8, max(0.10, 0.2 * cavity_w)),
                    init_val=init_pen,
                    init_diag_sens=pen_sens,  # deeper capacitive probe -> more negative M_ij
                )
            )
        elif is_open_iris_pair:
            cross_lo = 0.35 if cavity_w < 6.0 else 1.5
            cross_hi = max(cross_lo + 0.15, cavity_w - (0.25 if cavity_w < 6.0 else 1.5))
            init_cw = float(cross_widths.get((lo, hi), min(cross_hi, 0.35 * cavity_w)))
            sgn_cw = -1.0 if (lo, hi) in (negative_pairs or set()) else 1.0
            cw_sens = round(sgn_cw * float(np.clip(0.85 / max(init_cw, 0.35), 0.06, 8.0)), 4)
            vars_plan.append(
                AsmVarSpec(
                    name=f"cross_w_{lo + 1}_{hi + 1}",
                    hfss_vars=(f"cross_w_{lo + 1}_{hi + 1}",),
                    kind="cross_w",
                    index=(lo, hi),
                    lo=cross_lo,
                    hi=cross_hi,
                    max_step=min(1.2, max(0.15, 0.25 * cavity_w)),
                    init_val=init_cw,
                    init_diag_sens=cw_sens,
                )
            )
    return vars_plan


def extract_coarse_vector(M: np.ndarray, vars_plan: list[AsmVarSpec]) -> np.ndarray:
    """Map an (N+2)x(N+2) coupling matrix onto the matched coarse response vector."""
    vals: list[float] = []
    n = M.shape[0] - 2
    for vs in vars_plan:
        if vs.kind in ("rod", "screw"):
            i = vs.index[0]
            vals.append(float(M[i + 1, i + 1]))
        elif vs.kind == "tap":
            side = vs.index[0]
            vals.append(float(abs(M[0, 1]) if side == 0 else abs(M[n, n + 1])))
        elif vs.kind in ("iris_w", "iris_screw"):
            i = vs.index[0]
            vals.append(float(M[i + 1, i + 2]))
        elif vs.kind == "pitch":
            i = vs.index[0]
            vals.append(float(abs(M[i + 1, i + 2])))
        elif vs.kind in ("cross_pen", "cross_w"):
            ci, cj = vs.index
            vals.append(float(M[ci + 1, cj + 1]))
    return np.array(vals, dtype=np.float64)


def solve_scaled_lm_step(
    B: np.ndarray,
    f_res: np.ndarray,
    max_steps: np.ndarray,
    lam: float = 0.03,
    trust_radius: float = 1.0,
) -> np.ndarray:
    """Column-normalized LM step with direction-preserving trust-region scaling."""
    return solve_trust_region_lm_step(
        B,
        f_res,
        max_steps,
        lam=lam,
        trust_radius=trust_radius,
    )


def _coarse_entry_key(vs: AsmVarSpec) -> tuple[str, tuple[int, ...]]:
    """Canonical coarse-response row identifier across iris_w -> iris_screw escalation."""
    if vs.kind in ("rod", "screw"):
        return ("res", vs.index)
    if vs.kind == "tap":
        return ("tap", vs.index)
    if vs.kind in ("iris_w", "iris_screw", "pitch"):
        return ("main_coup", vs.index)
    return ("cross_coup", vs.index)


def transfer_escalated_jacobian(
    B_old: np.ndarray,
    old_plan: list[AsmVarSpec],
    B_phys_new: np.ndarray,
    new_plan: list[AsmVarSpec],
) -> np.ndarray:
    """Preserve learned Jacobian columns for already-active variables during iris screw escalation.

    Columns whose physical variable ``(vs.kind, vs.index)`` already existed in ``old_plan``
    retain their learned Broyden/adjoint derivatives ``d(x_c[r])/d(x[c])`` across all matching
    coarse response rows, while newly activated ``iris_screw`` columns use ``B_phys_new``.
    """
    b_out = np.array(B_phys_new, dtype=np.float64, copy=True)
    b_prev = np.asarray(B_old, dtype=np.float64)
    if b_prev.shape != (len(old_plan), len(old_plan)) or b_out.shape != (len(new_plan), len(new_plan)):
        return b_out

    old_col_map = {(vs.kind, vs.index): idx for idx, vs in enumerate(old_plan)}
    old_row_map = {_coarse_entry_key(vs): idx for idx, vs in enumerate(old_plan)}

    for c_new, vs_col in enumerate(new_plan):
        c_old = old_col_map.get((vs_col.kind, vs_col.index))
        if c_old is None:
            continue
        for r_new, vs_row in enumerate(new_plan):
            r_old = old_row_map.get(_coarse_entry_key(vs_row))
            if r_old is not None:
                b_out[r_new, c_new] = b_prev[r_old, c_old]
    return b_out


def update_scaled_broyden(
    B: np.ndarray,
    dx: np.ndarray,
    df: np.ndarray,
    scales: np.ndarray,
    damping: float = 0.7,
    sparsity_mask: np.ndarray | None = None,
    diag_sign_anchor: np.ndarray | None = None,
) -> np.ndarray:
    """Rank-1 (or Schubert sparse) Broyden update in dimensionless scaled coordinates."""
    return update_sparse_scaled_broyden(
        B,
        dx,
        df,
        scales,
        sparsity_mask=sparsity_mask,
        damping=damping,
        diag_sign_anchor=diag_sign_anchor,
    )
