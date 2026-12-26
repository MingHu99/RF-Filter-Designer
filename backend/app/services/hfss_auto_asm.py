"""Production Persistent-COM Full-Wave HFSS Auto-ASM Engine (N=3..10).

Implements:
- Single-slot COM Actor with FastAPI lifespan shutdown cleanup (never touches user GUI projects)
- Two explicit modes:
  * design_screwless (default): iris_screw_d = 0, fixed manufacturing screw reserve, optimizes
    rod_L + tap_h + iris_w (+ optional iris_h lintel) + cross_pen / cross_w
  * screw_tune: freezes CNC metal dimensions and optimizes tuning screw depths
- Automatic symmetry detection (Even/Odd half-model for symmetric filters, Full model for asymmetric)
- Pre-flight RF sanity gate (cross-coupling polarity conflict interception)
- Column-normalized Scaled Levenberg-Marquardt + damped scaled Broyden + backtracking line search
- Coarse-to-fine adaptive mesh tightening + optional final full-model verification
- Best-solution tracking & automatic rollback on stop/completion
"""

from __future__ import annotations

import copy
import html
import json
import math
import re
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.runtime_paths import ensure_bundle_root_on_sys_path, get_aedt_worker_script

_PROJECT_ROOT = ensure_bundle_root_on_sys_path()

from app.core.asm_math import (
    TrustRegionState,
    build_coax_interaction_mask,
    build_coax_physics_jacobian,
    compute_adjoint_coarse_jacobian,
    compute_default_safety_margins,
    compute_osm_target_shift,
    compute_yield_centering_shift,
    evaluate_tolerance_margin_report,
    extract_asm_coupling_matrix_adaptive,
    solve_margin_barrier_lm_step,
    solve_trust_region_lm_step,
    update_sparse_scaled_broyden,
    update_trust_region_state,
)
from app.core.dimension import select_metric_screw_diameter_mm
from app.core.matrix import CouplingMatrix
from app.services.aedt_worker_client import AedtWorkerProtocol, PersistentAedtWorker  # noqa: F401
from app.services.com_slot import release_com_slot, resolve_aedt_python, try_acquire_com_slot
from app.services.eviction import prune_terminal_dict
from app.services.touchstone import parse_touchstone_s2p_string
from bridge_em.hfss_storage import (
    acquire_job_lease,
    get_hfss_jobs_root,
    prune_hfss_jobs,
    release_job_lease,
    touch_job_lease,
    write_json_atomic,
)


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
    tap_step = min(0.6, max(0.08, 0.15 * cavity_h))
    tap_sens = round(max(0.22, 1.8 / max(float(rod_lengths[0]), 0.4)), 4) if is_mmw else 0.22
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
        if out_inverted:
            # Inverted output post hangs from z=cavity_h down to cavity_h - rod_L[-1];
            # solvers.py defines HFSS variable tap_h_out in world Z = cavity_h - raw_tap_out.
            out_lo = max(tap_lo, cavity_h - rod_lengths[-1] + tap_margin)
            out_hi = max(out_lo + 0.1, cavity_h - tap_lo)
            out_init = float(np.clip(cavity_h - float(tap_heights[1]), out_lo, out_hi))
            out_sens = -tap_sens  # moving toward z=cavity_h (shorted top root) reduces Qe -> lowers M_NL
        else:
            out_lo = tap_lo
            out_hi = max(tap_lo + 0.1, rod_lengths[-1] - tap_margin)
            out_init = float(tap_heights[1])
            out_sens = tap_sens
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
        iris_hi = max(iris_lo + 0.15, cavity_w - (0.20 if cavity_w < 6.0 else 1.2))
        iris_step = min(1.6, max(0.15, 0.25 * cavity_w))
        for i in range(n_iris):
            if float(iris_widths[i]) <= 1e-6:
                continue
            if active_main_iris_slots is not None and i not in active_main_iris_slots:
                continue
            sgn_ir = -1.0 if (i, i + 1) in neg_set_plan else 1.0
            if i in esc_set:
                ir_scale = float(np.clip((ir_diam_list[i] / 3.0) ** 1.5, 0.15, 2.2))
                vars_plan.append(
                    AsmVarSpec(
                        name=f"iris_screw_{i + 1}_{i + 2}",
                        hfss_vars=_pair_iris_vars("iris_screw_", i),
                        kind="iris_screw",
                        index=(i,),
                        lo=0.10 if cavity_h < 5.0 else 0.5,
                        hi=max_iris_sc,
                        max_step=round(float(np.clip(2.5 / math.sqrt(ir_scale), 0.3, 4.5)), 4),
                        init_val=max(0.15 if cavity_h < 5.0 else 1.0, float(iris_sc_list[i])),
                        init_diag_sens=round(sgn_ir * 0.075 * ir_scale, 4),
                    )
                )
            else:
                w0_i = max(0.35, float(iris_widths[i]))
                # Bethe iris scaling: dM/dw ≈ 2.6 * |M_nom| / w (~1.8 / w_mm for typical M≈0.7)
                iris_sens = round(sgn_ir * float(np.clip(1.8 / w0_i, 0.08, 12.0)), 4)
                vars_plan.append(
                    AsmVarSpec(
                        name=f"iris_w_{i + 1}_{i + 2}",
                        hfss_vars=_pair_iris_vars("iris_w_", i),
                        kind="iris_w",
                        index=(i,),
                        lo=iris_lo,
                        hi=iris_hi,
                        max_step=iris_step,
                        init_val=float(iris_widths[i]),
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


def _estimate_oof_resonance_mhz(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> float:
    """Estimate actual filter resonance center frequency even when passband is outside or on edge of sweep."""
    f = np.asarray(freq_mhz, dtype=np.float64)
    s21_mag = np.abs(np.asarray(s21, dtype=np.complex128))
    max_s21_db = float(20.0 * np.log10(max(1e-12, float(np.max(s21_mag)))))
    if max_s21_db > -35.0:
        return float(f[int(np.argmax(s21_mag))])
    # Below -35 dB transmission, reflection group delay -d(angle(S11))/df still peaks sharply at f_res
    if len(f) >= 5:
        ph = np.unwrap(np.angle(np.asarray(s11, dtype=np.complex128)))
        gd = -np.gradient(ph, f)
        med = float(np.median(np.abs(gd)))
        pk_idx = int(np.argmax(gd))
        if float(gd[pk_idx]) > max(1e-4, 2.5 * med):
            return float(f[pk_idx])
    # Resonance lies completely beyond one edge of the sweep: check which band edge has clearly stronger |S21|
    k = max(1, min(5, len(s21_mag) // 4))
    left_lvl = float(np.mean(s21_mag[:k]))
    right_lvl = float(np.mean(s21_mag[-k:]))
    peak_edge = max(left_lvl, right_lvl, 1e-12)
    # Only claim high-side OOF if right edge is unambiguously stronger (> +3 dB over left);
    # otherwise default conservatively to low-side (common combline capacitive-loading shift).
    if right_lvl > left_lvl * 1.42 and peak_edge > 1e-5:
        return float(f[-1] + 0.5 * bandwidth_mhz)
    return float(f[0] - 0.5 * bandwidth_mhz)


def _evaluate_s2p_metrics(
    s2p_text: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> dict[str, Any]:
    from app.core.band_metrics import bandpass_edges_mhz, passband_mask

    parsed = parse_touchstone_s2p_string(s2p_text)
    f = parsed.freq_mhz
    s11_db = 20.0 * np.log10(np.maximum(np.abs(parsed.s11), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(parsed.s21), 1e-12))
    f_lo, f_hi = bandpass_edges_mhz(center_freq_mhz, bandwidth_mhz, edge_omega=1.0)
    pb = passband_mask(f, center_freq_mhz, bandwidth_mhz, edge_omega=1.0)
    if not np.any(pb):
        pb = np.ones_like(f, dtype=bool)
    pb_rl_db = float(-np.max(s11_db[pb]))
    mid_idx = int(np.argmin(np.abs(f - center_freq_mhz)))
    pb_il_mid_db = float(-s21_db[mid_idx])
    pb_il_worst_db = float(-np.min(s21_db[pb]))

    # 3dB bandwidth & center freq
    pk = float(np.max(s21_db))
    above3 = np.where(s21_db >= pk - 3.0)[0]
    if above3.size >= 2:
        f_mid = float(0.5 * (f[above3[0]] + f[above3[-1]]))
        bw3 = float(f[above3[-1]] - f[above3[0]])
    else:
        f_mid = float(f[int(np.argmax(s21_db))])
        bw3 = 0.0

    # Local finite transmission zero notches
    tz_lo = None
    tz_hi = None
    lo_cands = [
        (float(f[i]), float(s21_db[i]))
        for i in range(1, len(f) - 1)
        if f[i] < f_lo and s21_db[i] < s21_db[i - 1] and s21_db[i] < s21_db[i + 1]
    ]
    hi_cands = [
        (float(f[i]), float(s21_db[i]))
        for i in range(1, len(f) - 1)
        if f[i] > f_hi and s21_db[i] < s21_db[i - 1] and s21_db[i] < s21_db[i + 1]
    ]
    if lo_cands:
        tz_lo = list(min(lo_cands, key=lambda t: t[1]))
    if hi_cands:
        tz_hi = list(min(hi_cands, key=lambda t: t[1]))

    return {
        "freq_mhz": [round(float(v), 3) for v in f],
        "s11_db": [round(float(v), 2) for v in s11_db],
        "s21_db": [round(float(v), 2) for v in s21_db],
        "pb_rl_db": round(pb_rl_db, 2),
        "pb_il_mid_db": round(pb_il_mid_db, 2),
        "pb_il_worst_db": round(pb_il_worst_db, 2),
        "f_mid_mhz": round(f_mid, 2),
        "bw3_mhz": round(bw3, 2),
        "tz_lo": tz_lo,
        "tz_hi": tz_hi,
    }


def _reconstruct_design_dict(
    x: np.ndarray,
    vars_plan: list[AsmVarSpec],
    order: int,
    half_symmetry: bool,
    base_rods: list[float],
    base_screws: list[float],
    base_iris_w: list[float],
    base_iris_screws: list[float],
    base_taps: tuple[float, float],
    base_cross_pens: dict[tuple[int, int], float],
    base_cross_w: dict[tuple[int, int], float],
    tuning_screw_diameters: list[float] | None = None,
    iris_screw_diameters: list[float] | None = None,
    channel_mode: str = "iris_septum",
    base_post_spacings: list[float] | None = None,
    out_tap_inverted: bool = False,
    cavity_height_mm: float = 0.0,
) -> dict[str, Any]:
    rods = list(base_rods)
    screws = list(base_screws)
    iw = list(base_iris_w)
    pitches = list(base_post_spacings) if base_post_spacings is not None else list(base_iris_w)
    isc = list(base_iris_screws)
    taps = [float(base_taps[0]), float(base_taps[1])]
    cpens = dict(base_cross_pens)
    cws = dict(base_cross_w)
    has_pitch_var = False

    for val, vs in zip(x, vars_plan, strict=True):
        v = round(float(val), 4)
        if vs.kind == "rod":
            i = vs.index[0]
            rods[i] = v
            if half_symmetry:
                rods[order - 1 - i] = v
        elif vs.kind == "screw":
            i = vs.index[0]
            screws[i] = v
            if half_symmetry:
                screws[order - 1 - i] = v
        elif vs.kind == "iris_screw":
            i = vs.index[0]
            isc[i] = v
            if half_symmetry:
                isc[order - 2 - i] = v
        elif vs.kind == "tap":
            side = vs.index[0]
            if side == 1 and out_tap_inverted and cavity_height_mm > 0.0:
                # Convert HFSS world-Z tap_h_out back to root-relative distance from ceiling post root
                taps[1] = round(max(0.05, float(cavity_height_mm) - v), 4)
            else:
                taps[side] = v
            if half_symmetry:
                taps[1] = taps[0]
        elif vs.kind == "pitch":
            has_pitch_var = True
            i = vs.index[0]
            pitches[i] = v
            if half_symmetry:
                pitches[order - 2 - i] = v
        elif vs.kind == "iris_w":
            i = vs.index[0]
            iw[i] = v
            if half_symmetry:
                iw[order - 2 - i] = v
        elif vs.kind == "cross_pen":
            lo, hi = vs.index
            cpens[(lo, hi)] = v
            if half_symmetry:
                cpens[(order - 1 - hi, order - 1 - lo)] = v
        elif vs.kind == "cross_w":
            lo, hi = vs.index
            cws[(lo, hi)] = v
            if half_symmetry:
                cws[(order - 1 - hi, order - 1 - lo)] = v

    out: dict[str, Any] = {
        "rod_lengths_mm": [round(v, 4) for v in rods],
        "screw_depths_mm": [round(v, 4) for v in screws],
        "iris_widths_mm": [round(v, 4) for v in iw],
        "iris_screw_depths_mm": [round(v, 4) for v in isc],
        "tap_heights_mm": [round(taps[0], 4), round(taps[1], 4)],
        "cross_probe_pens_mm": {f"{lo + 1}-{hi + 1}": round(v, 4) for (lo, hi), v in sorted(cpens.items())},
        "cross_widths_mm": {f"{lo + 1}-{hi + 1}": round(v, 4) for (lo, hi), v in sorted(cws.items())},
    }
    if channel_mode == "open_channel" or has_pitch_var:
        out["channel_mode"] = "open_channel"
        out["post_spacings_mm"] = [round(v, 4) for v in pitches]
    if tuning_screw_diameters is not None:
        out["tuning_screw_diameters_mm"] = [round(float(v), 4) for v in tuning_screw_diameters]
    if iris_screw_diameters is not None:
        out["iris_screw_diameters_mm"] = [round(float(v), 4) for v in iris_screw_diameters]
    return out


def _load_and_group_adjoint_derivatives(
    solve_res: dict[str, Any],
    cur_vars_plan: Sequence[Any],
    target_freq_mhz: np.ndarray,
    *,
    job_dir: Path | None = None,
) -> list[dict[str, np.ndarray] | None] | None:
    """Load HFSS adjoint S-derivatives (JSON file or inline mock dict) and group paired symmetry vars."""
    payload: dict[str, Any] | None = None
    inline = solve_res.get("s_derivatives")
    if isinstance(inline, dict) and inline:
        payload = inline
    else:
        dpath_str = str(solve_res.get("derivatives_out") or "").strip()
        if dpath_str:
            dpath = Path(dpath_str)
            confined = True
            if job_dir is not None:
                try:
                    confined = dpath.resolve().parent == job_dir.resolve()
                except Exception:
                    confined = False
            if confined and dpath.is_file():
                try:
                    loaded = json.loads(dpath.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        payload = loaded
                except Exception:
                    payload = None
    if not payload:
        return None

    raw_vars = payload.get("vars") if isinstance(payload.get("vars"), dict) else payload
    if not isinstance(raw_vars, dict) or not raw_vars:
        return None

    f_tgt = np.asarray(target_freq_mhz, dtype=np.float64)
    if f_tgt.size < 5:
        return None
    raw_f = payload.get("freq_mhz")
    f_src = np.asarray(raw_f, dtype=np.float64) if raw_f is not None else None
    need_interp = False
    if f_src is not None:
        if f_src.size < 5:
            return None
        # Ensure ascending order for np.interp
        if f_src[-1] < f_src[0]:
            order_idx = np.argsort(f_src)
            f_src = f_src[order_idx]
        else:
            order_idx = None
        if f_src.size != f_tgt.size or float(np.max(np.abs(f_src - f_tgt))) > 1e-3:
            if float(f_src[0]) > float(f_tgt[0]) + 1.0 or float(f_src[-1]) < float(f_tgt[-1]) - 1.0:
                return None
            need_interp = True
    else:
        order_idx = None

    def _parse_complex_trace(entry: dict[str, Any], key: str) -> np.ndarray | None:
        arr: np.ndarray | None = None
        if key in entry and entry[key] is not None:
            arr = np.asarray(entry[key], dtype=np.complex128)
        elif f"{key}_re" in entry and f"{key}_im" in entry:
            re_a = np.asarray(entry[f"{key}_re"], dtype=np.float64)
            im_a = np.asarray(entry[f"{key}_im"], dtype=np.float64)
            if re_a.size == im_a.size:
                arr = re_a + 1j * im_a
        if arr is None:
            return None
        if f_src is not None:
            if arr.size != f_src.size:
                return None
            if order_idx is not None:
                arr = arr[order_idx]
            if need_interp:
                arr = np.interp(f_tgt, f_src, arr.real) + 1j * np.interp(f_tgt, f_src, arr.imag)
        elif arr.size != f_tgt.size:
            return None
        return arr

    grouped: list[dict[str, np.ndarray] | None] = []
    any_valid = False
    for vs in cur_vars_plan:
        raw_hvars = getattr(vs, "hfss_vars", None)
        hvars = tuple(raw_hvars) if raw_hvars else (str(vs.name),)
        if not hvars or not all(isinstance(raw_vars.get(hv), dict) for hv in hvars):
            grouped.append(None)
            continue
        sum_11 = np.zeros(f_tgt.size, dtype=np.complex128)
        sum_21 = np.zeros(f_tgt.size, dtype=np.complex128)
        sum_22 = np.zeros(f_tgt.size, dtype=np.complex128)
        has_22 = True
        ok_col = True
        for hv in hvars:
            ent = raw_vars[hv]
            a11 = _parse_complex_trace(ent, "ds11")
            a21 = _parse_complex_trace(ent, "ds21")
            a22 = _parse_complex_trace(ent, "ds22")
            if a11 is None or a21 is None:
                ok_col = False
                break
            sum_11 += a11
            sum_21 += a21
            if a22 is not None:
                sum_22 += a22
            else:
                has_22 = False
        if not ok_col:
            grouped.append(None)
            continue
        col_dict: dict[str, np.ndarray] = {"ds11": sum_11, "ds21": sum_21}
        if has_22:
            col_dict["ds22"] = sum_22
        grouped.append(col_dict)
        any_valid = True
    return grouped if any_valid else None


@dataclass
class AutoAsmJobState:
    job_id: str
    job_dir: Path
    status: str = "starting"
    stage: str = "initializing"
    message: str = "正在初始化独立 HFSS COM 引擎..."
    mode: str = "design_screwless"
    half_symmetry: bool = False
    symmetry_mode: str = "none"
    target_rl_db: float = 20.0
    max_iterations: int = 6
    iteration: int = 0
    converged: bool = False
    active_vars: list[str] = field(default_factory=list)
    best_iter: int | None = None
    best_rl_db: float | None = None
    best_err_norm: float | None = None
    best_design: dict[str, Any] | None = None
    best_payload: dict[str, Any] | None = None
    best_s2p_path: str | None = None
    writeback_result: dict[str, Any] | None = None
    project_path: str | None = None
    freq_mhz: list[float] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    full_verify_result: dict[str, Any] | None = None
    tolerance_margin_report: dict[str, Any] | None = None
    used_adjoint_derivatives: bool = False
    used_design_centering: bool = False
    diagnostics_warnings: list[str] = field(default_factory=list)
    escalated_iris_indices: list[int] = field(default_factory=list)
    resumed_from: str | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_dir": str(self.job_dir),
            "status": self.status,
            "stage": self.stage,
            "message": self.message,
            "mode": self.mode,
            "half_symmetry": self.half_symmetry,
            "symmetry_mode": self.symmetry_mode,
            "target_rl_db": self.target_rl_db,
            "max_iterations": self.max_iterations,
            "iteration": self.iteration,
            "converged": self.converged,
            "active_vars": list(self.active_vars),
            "best_iter": self.best_iter,
            "best_rl_db": self.best_rl_db,
            "best_err_norm": self.best_err_norm,
            "best_design": copy.deepcopy(self.best_design),
            "best_payload": copy.deepcopy(self.best_payload),
            "best_s2p_path": self.best_s2p_path,
            "writeback_result": copy.deepcopy(self.writeback_result),
            "project_path": self.project_path,
            "freq_mhz": list(self.freq_mhz),
            "history": copy.deepcopy(self.history),
            "full_verify_result": copy.deepcopy(self.full_verify_result),
            "tolerance_margin_report": copy.deepcopy(self.tolerance_margin_report),
            "used_adjoint_derivatives": self.used_adjoint_derivatives,
            "used_design_centering": self.used_design_centering,
            "diagnostics_warnings": list(self.diagnostics_warnings),
            "escalated_iris_indices": list(self.escalated_iris_indices),
            "resumed_from": self.resumed_from,
            "error": self.error,
        }


class HfssAutoAsmManager:
    """Single-slot COM Actor manager owning background Auto-ASM jobs and lifespan cleanup."""

    def __init__(self, exports_root: Path | None = None) -> None:
        self.exports_root = exports_root or get_hfss_jobs_root()
        self._lock = threading.Lock()
        self._jobs: dict[str, AutoAsmJobState] = {}
        self._active_job_id: str | None = None
        self._active_worker: AedtWorkerProtocol | None = None
        self._active_thread: threading.Thread | None = None
        self._shutting_down: bool = False

    @staticmethod
    def _validate_job_id(job_id: str) -> str:
        clean = str(job_id or "").strip()
        if not clean or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", clean):
            raise ValueError(f"非法的 Auto-ASM 任务 ID: {job_id!r}")
        return clean

    def get_job(self, job_id: str) -> dict[str, Any]:
        clean_id = self._validate_job_id(job_id)
        with self._lock:
            st = self._jobs.get(clean_id)
            if st is not None:
                return st.to_dict()
        # Fallback: read persisted history file from disk if backend restarted
        hist_file = self.exports_root / clean_id / "auto_asm_state.json"
        if hist_file.is_file():
            return json.loads(hist_file.read_text(encoding="utf-8"))
        raise ValueError(f"未找到 Auto-ASM 任务: {clean_id}")

    def stop_job(self, job_id: str) -> dict[str, Any]:
        clean_id = self._validate_job_id(job_id)
        with self._lock:
            st = self._jobs.get(clean_id)
            if st is None:
                raise ValueError(f"未找到运行中的 Auto-ASM 任务: {clean_id}")
            st.stop_event.set()
            if st.status in ("starting", "running", "verifying_full"):
                st.message = "已收到停止请求，本轮结束后自动回写历史最优解并安全退出..."
            return {"job_id": clean_id, "status": st.status, "message": st.message}

    def snapshot_recent_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        """Thread-safe snapshot of recent Coaxial Auto-ASM job summaries for diagnostics."""
        with self._lock:
            items = list(self._jobs.values())[-max(1, int(limit)) :]
            return [
                {
                    "job_id": j.job_id,
                    "status": j.status,
                    "iteration": j.iteration,
                    "best_rl_db": j.best_rl_db,
                    "error": j.error,
                }
                for j in items
            ]

    def shutdown_all(self) -> None:
        """Called by FastAPI lifespan shutdown to stop active jobs and close COM workers cleanly."""
        with self._lock:
            self._shutting_down = True
            for st in self._jobs.values():
                st.stop_event.set()
            worker = self._active_worker
            thread = self._active_thread
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=10.0)

    def start_job(
        self,
        *,
        payload: dict[str, Any],
        target_matrix: np.ndarray,
        topology: str,
        center_freq_mhz: float,
        bandwidth_mhz: float,
        mode: str = "design_screwless",
        target_rl_db: float = 20.0,
        max_iterations: int = 6,
        half_symmetry: bool = True,
        symmetry_mode: str = "auto",
        include_iris_heights: bool = False,
        coarse_to_fine: bool = True,
        verify_full_model: bool = True,
        fixed_screw_depth_mm: float = 0.5,
        nominal_iris_screw_depth_mm: float = 0.0,
        auto_escalate_coupling_screws: bool = True,
        show_gui: bool = False,
        auto_screw_sizing: bool = False,
        aedt_version: str | None = None,
        aedt_exe_path: str | None = None,
        worker_factory: Callable[[Path], AedtWorkerProtocol] | None = None,
        resumed_from: str | None = None,
        escalated_iris_indices: set[int] | None = None,
        preserve_screw_depths: bool = False,
        auto_writeback_project_id: str | None = None,
        use_adjoint_derivatives: bool = False,
        enable_margin_barrier: bool = True,
        enable_design_centering: bool = False,
        cnc_tolerance_mm: float = 0.02,
    ) -> dict[str, Any]:
        job_id = f"hfss_asm_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        # Atomically reserve the shared single COM slot across coaxial & planar managers
        with self._lock:
            if self._shutting_down:
                raise ValueError("后端正在关闭，无法启动新的 Auto-ASM 任务。")
            if self._active_job_id is not None:
                raise ValueError(
                    f"已有 Auto-ASM 任务 ({self._active_job_id}) 正在占用 HFSS COM 引擎，请等待完成或先停止。"
                )
            holder_id = try_acquire_com_slot(job_id)
            if holder_id is not None:
                raise ValueError(
                    f"已有 Auto-ASM 任务 ({holder_id}) 正在占用 HFSS COM 引擎，请等待完成或先停止。"
                )
            self._active_job_id = job_id

        job_dir: Path | None = None
        started_thread = False
        try:
            from bridge_em import geometry_3d as bridge_geom
            from bridge_em import server as bridge_server
            from bridge_em import solvers as bridge_solvers

            # Strictly honor the user's configured engineering screw sizes by default (auto_screw_sizing=False)
            run_payload = dict(payload)
            n_ord = int(run_payload["order"])
            if auto_screw_sizing:
                auto_screw_d, _ = select_metric_screw_diameter_mm(
                    center_freq_mhz=center_freq_mhz,
                    cavity_width_mm=float(run_payload.get("cavity_width_mm") or 24.0),
                    rod_diameter_mm=float(run_payload.get("rod_diameter_mm") or 6.5),
                )
                run_payload["tuning_screw_diameter_mm"] = float(auto_screw_d)
            if mode == "design_screwless":
                if not preserve_screw_depths:
                    run_payload["iris_coupling_screw_depth_mm"] = float(nominal_iris_screw_depth_mm)
                    run_payload["iris_screw_depths_mm"] = [float(nominal_iris_screw_depth_mm)] * (n_ord - 1)
                    run_payload["tuning_screw_depths_mm"] = [float(fixed_screw_depth_mm)] * n_ord
                else:
                    if not run_payload.get("iris_screw_depths_mm") or len(run_payload["iris_screw_depths_mm"]) != n_ord - 1:
                        run_payload["iris_screw_depths_mm"] = [float(nominal_iris_screw_depth_mm)] * (n_ord - 1)
                    if not run_payload.get("tuning_screw_depths_mm") or len(run_payload["tuning_screw_depths_mm"]) != n_ord:
                        run_payload["tuning_screw_depths_mm"] = [float(fixed_screw_depth_mm)] * n_ord
            elif mode == "screw_tune":
                # Ensure all frequency screws and per-iris coupling screws start > 0 so HFSS creates the solids
                is_mmw_run = float(run_payload.get("cavity_height_mm", 28.0)) < 5.0
                min_sd_init = 0.05 if is_mmw_run else 0.1
                min_isc_init = 0.08 if is_mmw_run else 0.25
                cur_sd = list(run_payload.get("tuning_screw_depths_mm") or [min_sd_init] * n_ord)
                run_payload["tuning_screw_depths_mm"] = [max(min_sd_init, float(v)) for v in cur_sd]
                cur_isc = run_payload.get("iris_screw_depths_mm")
                raw_iw_seed = list(run_payload.get("iris_widths_mm") or [1.0] * (n_ord - 1))
                if not cur_isc or len(cur_isc) != n_ord - 1:
                    fb_isc = max(min_isc_init, float(run_payload.get("iris_coupling_screw_depth_mm", 0.0)))
                    cur_isc = [fb_isc] * (n_ord - 1)
                run_payload["iris_screw_depths_mm"] = [
                    0.0 if (i_s < len(raw_iw_seed) and float(raw_iw_seed[i_s]) <= 1e-6) else max(min_isc_init, float(v))
                    for i_s, v in enumerate(cur_isc)
                ]

            if (
                run_payload.get("top_diel_enabled")
                and run_payload.get("rod_lengths_mm")
                and run_payload.get("tuning_screw_depths_mm")
            ):
                from app.services.geometry_resolver import clamp_screw_depths_for_top_diel

                run_payload["tuning_screw_depths_mm"] = clamp_screw_depths_for_top_diel(
                    [float(v) for v in run_payload["tuning_screw_depths_mm"]],
                    top_diel_enabled=True,
                    post_style=str(run_payload.get("post_style") or "straight_rod"),
                    post_cross_section=str(run_payload.get("post_cross_section") or "circular"),
                    cavity_width_mm=float(run_payload.get("cavity_width_mm") or 24.0),
                    cavity_height_mm=float(run_payload.get("cavity_height_mm") or 28.0),
                    rod_diameter_mm=float(run_payload.get("rod_diameter_mm") or 6.68),
                    rod_lengths_mm=[float(v) for v in run_payload["rod_lengths_mm"]],
                    top_diel_thickness_mm=float(run_payload.get("top_diel_thickness_mm", 1.5)),
                    top_diel_id_mm=run_payload.get("top_diel_id_mm"),
                    tuning_screw_diameter_mm=float(run_payload.get("tuning_screw_diameter_mm") or 3.0),
                    tuning_screw_diameters_mm=run_payload.get("tuning_screw_diameters_mm"),
                )

            req_model = bridge_server.GeometryBuildRequest.model_validate(run_payload)
            coax_params = bridge_server.build_coax_params_from_req(req_model)
            resolved_tuning_diams = list(bridge_geom.resolve_tuning_screw_diameters(coax_params))
            resolved_iris_diams = list(bridge_geom.resolve_iris_screw_diameters(coax_params))
            screw_summary_label = _format_screw_summary(resolved_iris_diams)
            screw_ref_diam = float(resolved_iris_diams[0]) if resolved_iris_diams else float(coax_params.tuning_screw_diameter_mm)
            cm_target = CouplingMatrix.from_array(np.asarray(target_matrix, dtype=np.float64), topology)

            # Auto-route symmetry:
            # - Inline end_wall/bottom_floor -> longitudinal_h (Y=0 Perfect-H single 2-port solve;
            #   works even when left-right asymmetric, and pairs HFSS vars when left-right symmetric!)
            # - Folded/CQ or inline side_wall -> even_odd (requires both matrix & geometry mirror symmetry)
            n = cm_target.order
            mat_sym = all(
                (
                    abs(abs(float(cm_target.matrix[i, j])) - abs(float(cm_target.matrix[n + 1 - j, n + 1 - i]))) < 1e-3
                    if (i in (0, n + 1) or j in (0, n + 1))
                    else abs(float(cm_target.matrix[i, j]) - float(cm_target.matrix[n + 1 - j, n + 1 - i])) < 1e-3
                )
                for i in range(n + 2)
                for j in range(n + 2)
            )
            eff_half = False
            eff_sym_mode = "none"
            plan_paired_sym = False
            if half_symmetry and str(symmetry_mode or "auto").strip().lower() != "none":
                ok_geom, cand_mode, _reason = bridge_solvers.resolve_coax_half_symmetry(
                    coax_params, symmetry_mode=symmetry_mode
                )
                if ok_geom and cand_mode == "longitudinal_h":
                    eff_half = True
                    eff_sym_mode = "longitudinal_h"
                    ok_lr, _ = bridge_solvers.check_coax_half_symmetry(coax_params, symmetry_mode="even_odd")
                    plan_paired_sym = bool(mat_sym and ok_lr)
                elif ok_geom and cand_mode == "even_odd" and mat_sym:
                    eff_half = True
                    eff_sym_mode = "even_odd"
                    plan_paired_sym = True
            hfss_has_both_sides = eff_sym_mode != "even_odd"

            # Pre-flight cross-coupling polarity check BEFORE launching AEDT (both cross_iris and active sequential rungs)
            cross_style = str(coax_params.cross_coupling_style)
            target_negative_pairs: set[tuple[int, int]] = set()
            for r_i in range(n):
                for c_j in range(r_i + 1, n):
                    if float(cm_target.matrix[r_i + 1, c_j + 1]) < -1e-5:
                        target_negative_pairs.add((r_i, c_j))
            for ci, cj, _ in coax_params.cross_iris:
                m_tgt = float(cm_target.matrix[ci + 1, cj + 1])
                if m_tgt < -0.02 and cross_style == "inductive_iris":
                    raise ValueError(
                        f"起飞前预检拦截：目标跨耦合 M_{ci + 1},{cj + 1} = {m_tgt:.4f} < 0（负耦合），"
                        "但当前跨耦合结构选择了感性开窗 (inductive_iris)，必然无法产生对称传输零点！"
                        "请先将跨耦合方式切换为电容飞杆探针 (capacitive_probe) 后再启动 Auto-ASM。"
                    )
            for k_r, iw_r in enumerate(coax_params.iris_widths_mm):
                if float(iw_r) > 1e-6:
                    m_tgt = float(cm_target.matrix[k_r + 1, k_r + 2])
                    if m_tgt < -0.02 and cross_style == "inductive_iris":
                        raise ValueError(
                            f"起飞前预检拦截：目标耦合 M_{k_r + 1},{k_r + 2} = {m_tgt:.4f} < 0（负耦合），"
                            "但当前结构选择了感性开窗 (inductive_iris)！"
                            "请先切换为电容飞杆探针 (capacitive_probe) 后再启动 Auto-ASM。"
                        )

            # Verify local AEDT python unless mocked in unit test
            aedt_py: Path | None = None
            if worker_factory is None:
                aedt_py = resolve_aedt_python(
                    aedt_version=aedt_version,
                    aedt_exe_path=aedt_exe_path,
                )

            # Build initial native HFSS spec first so active_vars strictly matches generated variables
            spec_init = bridge_solvers.extract_native_coax_hfss_spec(
                coax_params, half_symmetry=eff_half, symmetry_mode=eff_sym_mode
            )
            active_main_iris_slots = {
                int(ir.get("slot", idx))
                for idx, ir in enumerate(spec_init.get("main_irises", []))
            }
            active_cross_probe_pairs = {
                (min(int(cp["ci"]), int(cp["cj"])), max(int(cp["ci"]), int(cp["cj"])))
                for cp in spec_init.get("cross_probes", [])
            }
            active_cross_iris_pairs = {
                (min(int(ir["ci"]), int(ir["cj"])), max(int(ir["ci"]), int(ir["cj"])))
                for ir in spec_init.get("open_cross_irises", [])
            }

            iris_scs = (
                list(coax_params.iris_screw_depths_mm)
                if coax_params.iris_screw_depths_mm is not None
                else [float(coax_params.iris_coupling_screw_depth_mm)] * (n - 1)
            )
            cross_pairs = [(int(i), int(j)) for i, j, _ in coax_params.cross_iris]
            cross_w_map = {
                (min(int(i), int(j)), max(int(i), int(j))): float(w)
                for i, j, w in coax_params.cross_iris
            }
            cross_p_map = {
                (min(int(i), int(j)), max(int(i), int(j))): float(p)
                for i, j, p in getattr(coax_params, "cross_probe_pens_mm", ())
            }

            init_escalated = {int(i) for i in (escalated_iris_indices or set()) if 0 <= int(i) < n - 1}
            eff_channel_mode = str(getattr(coax_params, "channel_mode", "iris_septum"))
            init_post_spacings = (
                list(coax_params.post_spacings_mm)
                if getattr(coax_params, "post_spacings_mm", None) is not None
                else None
            )
            td_spec_init = spec_init.get("top_dielectric") if isinstance(spec_init, dict) else None
            vars_plan = build_asm_variable_plan(
                order=n,
                cavity_w=float(coax_params.cavity_width_mm),
                cavity_h=float(coax_params.cavity_height_mm),
                rod_d=float(coax_params.rod_diameter_mm),
                hat_d=coax_params.top_hat_diameter_mm,
                post_style=str(coax_params.post_style),
                rod_lengths=list(coax_params.rod_lengths_mm),
                screw_depths=list(coax_params.tuning_screw_depths_mm),
                iris_widths=list(coax_params.iris_widths_mm),
                iris_screw_depths=iris_scs,
                tap_heights=(
                    float(coax_params.tap_heights_mm[0]),
                    float(coax_params.tap_heights_mm[1]),
                ),
                cross_pairs=cross_pairs,
                cross_style=cross_style,
                cross_widths=cross_w_map,
                cross_pens=cross_p_map,
                mode=mode,
                half_symmetry=plan_paired_sym,
                active_cross_probe_pairs=active_cross_probe_pairs,
                active_cross_iris_pairs=active_cross_iris_pairs,
                active_main_iris_slots=active_main_iris_slots,
                negative_pairs=target_negative_pairs,
                escalated_iris_indices=init_escalated or None,
                tuning_screw_diameters=resolved_tuning_diams,
                iris_screw_diameters=resolved_iris_diams,
                channel_mode=eff_channel_mode,
                post_spacings=init_post_spacings,
                hfss_has_both_sides=hfss_has_both_sides,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                top_diel_enabled=bool(td_spec_init and td_spec_init.get("enabled")),
                top_diel_thickness_mm=float(td_spec_init.get("thickness_mm", 0.0)) if td_spec_init else 0.0,
                top_diel_id_mm=float(td_spec_init.get("id_mm", 0.0)) if td_spec_init else None,
            )

            job_dir = self.exports_root / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            acquire_job_lease(job_dir, job_id, kind="auto_asm")

            st = AutoAsmJobState(
                job_id=job_id,
                job_dir=job_dir,
                mode=mode,
                half_symmetry=eff_half,
                symmetry_mode=eff_sym_mode,
                target_rl_db=float(target_rl_db),
                max_iterations=int(max_iterations),
                active_vars=[v.name for v in vars_plan],
                project_path=str(job_dir / f"RF_Filter_N{n}_AutoASM.aedt"),
                escalated_iris_indices=sorted(init_escalated),
                resumed_from=resumed_from,
            )
            write_json_atomic(
                job_dir / "auto_asm_request.json",
                {
                    "payload": run_payload,
                    "target_matrix": np.asarray(target_matrix, dtype=np.float64).tolist(),
                    "topology": topology,
                    "center_freq_mhz": float(center_freq_mhz),
                    "bandwidth_mhz": float(bandwidth_mhz),
                    "mode": mode,
                    "target_rl_db": float(target_rl_db),
                    "max_iterations": int(max_iterations),
                    "half_symmetry": bool(half_symmetry),
                    "symmetry_mode": str(symmetry_mode),
                    "include_iris_heights": bool(include_iris_heights),
                    "coarse_to_fine": bool(coarse_to_fine),
                    "verify_full_model": bool(verify_full_model),
                    "fixed_screw_depth_mm": float(fixed_screw_depth_mm),
                    "nominal_iris_screw_depth_mm": float(nominal_iris_screw_depth_mm),
                    "auto_escalate_coupling_screws": bool(auto_escalate_coupling_screws),
                    "show_gui": bool(show_gui),
                    "auto_screw_sizing": bool(auto_screw_sizing),
                    "aedt_version": aedt_version,
                    "aedt_exe_path": aedt_exe_path,
                    "resumed_from": resumed_from,
                    "auto_writeback_project_id": auto_writeback_project_id,
                    "use_adjoint_derivatives": bool(use_adjoint_derivatives),
                    "enable_margin_barrier": bool(enable_margin_barrier),
                    "enable_design_centering": bool(enable_design_centering),
                    "cnc_tolerance_mm": float(cnc_tolerance_mm),
                },
            )
            write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())

            def _run_loop() -> None:
                worker: AedtWorkerProtocol | None = None
                final_status = "failed"
                final_message = "Auto-ASM 意外中断。"
                best_stage_x: np.ndarray | None = None
                best_stage_plan: list[AsmVarSpec] = []
                has_stage_best = False
                rolled_back = False
                try:
                    suffix = "ASM"
                    base_dname = f"RF_Filter_coaxial_cavity_N{n}_{suffix}"
                    even_name = f"{base_dname}_Even_H"
                    odd_name = f"{base_dname}_Odd_E"
                    full_name = f"{base_dname}_Half_H" if eff_sym_mode == "longitudinal_h" else base_dname
                    worker_even_odd = eff_sym_mode == "even_odd"
                    build_script = job_dir / "build_asm_model.py"
                    build_script.write_text(
                        bridge_solvers.build_universal_aedt_script(
                            filter_kind="coaxial_cavity",
                            order=n,
                            center_freq_mhz=center_freq_mhz,
                            bandwidth_mhz=bandwidth_mhz,
                            step_path="",
                            project_path=str(st.project_path),
                            s2p_path=str(job_dir / "iter_0.s2p"),
                            status_path=str(job_dir / "hfss_status.json"),
                            bbox_min_mm=(0.0, 0.0, 0.0),
                            bbox_max_mm=(10.0, 10.0, 10.0),
                            port_planes=[],
                            housing_material=str(coax_params.housing_material),
                            resonator_material=coax_params.resonator_material,
                            screw_material=str(getattr(coax_params, "screw_material", "silver")),
                            waveport_deembed=bool(getattr(coax_params, "waveport_deembed", True)),
                            study_type="driven_modal",
                            run_simulation=False,
                            native_coax_spec=spec_init,
                            attach_existing=False,
                            com_lock_path="",
                            design_suffix=suffix,
                        ),
                        encoding="utf-8",
                    )

                    if worker_factory is not None:
                        worker = worker_factory(job_dir)
                    else:
                        assert aedt_py is not None
                        worker_script = get_aedt_worker_script()
                        worker = PersistentAedtWorker(aedt_py, worker_script, job_dir, show_gui=show_gui)

                    with self._lock:
                        if self._shutting_down or st.stop_event.is_set():
                            final_status = "stopped"
                            final_message = "任务在启动前已中止。"
                            return
                        self._active_worker = worker

                    worker.start()
                    worker.init_project(
                        project_path=str(st.project_path),
                        build_script_path=str(build_script),
                        half_symmetry=worker_even_odd,
                        even_name=even_name if worker_even_odd else "",
                        odd_name=odd_name if worker_even_odd else "",
                        full_name=full_name,
                    )

                    cur_vars_plan = list(vars_plan)
                    cur_rod_base = list(coax_params.rod_lengths_mm)
                    cur_screw_base = list(coax_params.tuning_screw_depths_mm)
                    cur_iris_w_base = list(coax_params.iris_widths_mm)
                    cur_iris_sc_base = list(iris_scs)
                    cur_tap_base = (
                        float(coax_params.tap_heights_mm[0]),
                        float(coax_params.tap_heights_mm[1]),
                    )

                    fbw_asm = float(bandwidth_mhz) / max(1.0, float(center_freq_mhz))
                    x_c_star = extract_coarse_vector(cm_target.matrix, cur_vars_plan)
                    x_cur = np.array([v.init_val for v in cur_vars_plan], dtype=np.float64)
                    lo_vec = np.array([v.lo for v in cur_vars_plan], dtype=np.float64)
                    hi_vec = np.array([v.hi for v in cur_vars_plan], dtype=np.float64)
                    margin_lo, margin_hi = compute_default_safety_margins(
                        [v.kind for v in cur_vars_plan], lo_vec, hi_vec
                    )
                    step_vec = np.array([v.max_step for v in cur_vars_plan], dtype=np.float64)
                    diag_anchor = np.array([v.init_diag_sens for v in cur_vars_plan], dtype=np.float64)
                    B = build_coax_physics_jacobian(
                        [v.kind for v in cur_vars_plan],
                        [v.index for v in cur_vars_plan],
                        diag_anchor,
                        [v.init_val for v in cur_vars_plan],
                        order=n,
                        fbw=fbw_asm,
                        paired_symmetry=plan_paired_sym,
                    )
                    interaction_mask = build_coax_interaction_mask(
                        [v.kind for v in cur_vars_plan],
                        [v.index for v in cur_vars_plan],
                        order=n,
                        paired_symmetry=plan_paired_sym,
                    )
                    scales = np.array([max(0.01, 1.0 / abs(v.init_diag_sens)) for v in cur_vars_plan], dtype=np.float64)

                    best_stage_x = x_cur.copy()
                    best_stage_plan = list(cur_vars_plan)
                    best_err = float("inf")
                    best_rank_key: tuple[int, float] = (3, float("inf"))
                    best_rl = -999.0
                    best_worst_case_rl = -999.0
                    stage_best_rl = -999.0
                    stage_best_rank_key: tuple[int, float] = (3, float("inf"))
                    prev_x: np.ndarray | None = None
                    prev_xc: np.ndarray | None = None
                    prev_use_fine: bool | None = None
                    active_target_xc = x_c_star.copy()
                    prev_active_err: float | None = None
                    tr_state = TrustRegionState(trust_radius=1.0, lam=0.03)
                    escalated_to_stage2 = bool(init_escalated)
                    centering_applied = False
                    iter_limit = int(max_iterations)

                    st.status = "running"
                    it = 0
                    while it < iter_limit:
                        if st.stop_event.is_set():
                            break
                        touch_job_lease(job_dir)
                        st.iteration = it
                        st.stage = f"iter_{it}"

                        # Coarse-to-fine adaptive mesh scheduling (require genuine clean CME before fine polish)
                        use_fine = (
                            (not coarse_to_fine)
                            or (best_rank_key[0] == 0 and best_err <= 0.09)
                            or (it >= iter_limit - 3)
                        )
                        max_delta_s = 0.012 if use_fine else 0.025
                        max_passes = 15 if use_fine else 10

                        var_dict: dict[str, str] = {}
                        for val, vs in zip(x_cur, cur_vars_plan, strict=True):
                            for hvn in vs.hfss_vars:
                                var_dict[hvn] = f"{float(val):.4f}mm"

                        stage_tag = f"S2·{screw_summary_label}耦合螺钉" if escalated_to_stage2 else "S1·无螺钉"
                        st.message = (
                            f"正在求解第 {it} 轮 ({stage_tag} · {'精网格' if use_fine else '粗网格'} · "
                            f"{'半模型奇偶模' if eff_half else '全模型'})..."
                        )
                        write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())

                        s2p_path = job_dir / f"iter_{it}.s2p"
                        solve_kwargs: dict[str, Any] = {
                            "variables": var_dict,
                            "s2p_out": str(s2p_path),
                            "max_delta_s": max_delta_s,
                            "max_passes": max_passes,
                        }
                        if use_adjoint_derivatives:
                            solve_kwargs["enable_derivatives"] = True
                            solve_kwargs["derivative_vars"] = list(var_dict.keys())
                            solve_kwargs["derivatives_out"] = str(job_dir / f"iter_{it}_derivs.json")
                        try:
                            solve_res = worker.solve(**solve_kwargs)
                        except TypeError:
                            if not use_adjoint_derivatives:
                                raise
                            solve_res = worker.solve(
                                variables=var_dict,
                                s2p_out=str(s2p_path),
                                max_delta_s=max_delta_s,
                                max_passes=max_passes,
                            )
                        s2p_text = s2p_path.read_text(encoding="utf-8", errors="ignore")
                        metrics = _evaluate_s2p_metrics(s2p_text, center_freq_mhz, bandwidth_mhz)
                        st.freq_mhz = metrics["freq_mhz"]

                        parsed = parse_touchstone_s2p_string(s2p_text)
                        cme, eff_ext_mat, disp_meta = extract_asm_coupling_matrix_adaptive(
                            freq_mhz=parsed.freq_mhz,
                            s11=parsed.s11,
                            s21=parsed.s21,
                            s22=parsed.s22,
                            center_freq_mhz=center_freq_mhz,
                            bandwidth_mhz=bandwidth_mhz,
                            order=n,
                            target_topology=topology,
                            target_matrix=cm_target,
                            allow_corner_parasitics=False,
                        )
                        eff_ext_cm = CouplingMatrix.from_array(eff_ext_mat, topology)
                        eff_cme_rmse = float(disp_meta["eff_rmse"])
                        x_c = extract_coarse_vector(eff_ext_mat, cur_vars_plan)
                        f_res = x_c - x_c_star
                        err_norm = float(np.linalg.norm(f_res))
                        f_active = x_c - active_target_xc
                        active_err_norm = float(np.linalg.norm(f_active))

                        # Skip redundant full second CME pass on every fine iteration (saves ~50% CME CPU)
                        par_m24 = None

                        design_snap = _reconstruct_design_dict(
                            x_cur,
                            cur_vars_plan,
                            n,
                            plan_paired_sym,
                            cur_rod_base,
                            cur_screw_base,
                            cur_iris_w_base,
                            cur_iris_sc_base,
                            cur_tap_base,
                            cross_p_map,
                            cross_w_map,
                            tuning_screw_diameters=resolved_tuning_diams,
                            iris_screw_diameters=resolved_iris_diams,
                            channel_mode=eff_channel_mode,
                            base_post_spacings=init_post_spacings,
                            out_tap_inverted=(cross_style == "interdigital_inline") and ((n - 1) % 2 == 1),
                            cavity_height_mm=float(coax_params.cavity_height_mm),
                        )

                        max_s21_db = float(max(metrics["s21_db"])) if metrics.get("s21_db") else -120.0
                        f_mid_off = (
                            abs(float(metrics["f_mid_mhz"]) - center_freq_mhz) > 0.5 * bandwidth_mhz
                        )
                        oof_unreliable = (
                            (max_s21_db < -22.0)
                            or (x_c.size > 0 and float(np.max(np.abs(x_c))) > 6.0)
                            or (eff_cme_rmse > 0.055 and f_mid_off)
                        )
                        if oof_unreliable:
                            if max_s21_db > -22.0 and float(metrics.get("bw3_mhz") or 0.0) > 0.0:
                                f_est_oof = float(metrics["f_mid_mhz"])
                            else:
                                f_est_oof = _estimate_oof_resonance_mhz(
                                    parsed.freq_mhz,
                                    parsed.s11,
                                    parsed.s21,
                                    center_freq_mhz,
                                    bandwidth_mhz,
                                )
                        else:
                            f_est_oof = None

                        stage_str = "fine" if use_fine else "coarse"
                        rec = {
                            "iter": it,
                            "iteration": it,
                            "mesh_stage": stage_str,
                            "stage": stage_str,
                            "asm_stage": 2 if escalated_to_stage2 else 1,
                            "screw_size_label": screw_summary_label,
                            "screw_diameter_mm": round(float(screw_ref_diam), 2),
                            "elapsed_s": float(solve_res.get("elapsed_s", 0.0)),
                            "s2p_path": str(s2p_path),
                            "x": [round(float(v), 4) for v in x_cur],
                            "x_c": [round(float(v), 4) for v in x_c],
                            "err_norm": round(err_norm, 4),
                            "parameter_error_norm": round(err_norm, 4),
                            "pb_rl_db": metrics["pb_rl_db"],
                            "passband_rl_db": metrics["pb_rl_db"],
                            "pb_il_mid_db": metrics["pb_il_mid_db"],
                            "pb_il_worst_db": metrics["pb_il_worst_db"],
                            "f_mid_mhz": metrics["f_mid_mhz"],
                            "measured_f0_mhz": metrics["f_mid_mhz"],
                            "bw3_mhz": metrics["bw3_mhz"],
                            "tz_lo": metrics["tz_lo"],
                            "tz_hi": metrics["tz_hi"],
                            "s11_db": metrics["s11_db"],
                            "s21_db": metrics["s21_db"],
                            "cme_converged": bool(cme.converged) and (not oof_unreliable),
                            "cme_rmse": round(eff_cme_rmse, 5),
                            "used_dispersive_cme": bool(disp_meta["used_dispersive_cme"]),
                            "oof_rescue": bool(oof_unreliable),
                            "f_est_mhz": round(f_est_oof, 2) if f_est_oof is not None else None,
                            "mean_qu": round(float(cme.mean_unloaded_q), 1) if cme.mean_unloaded_q else None,
                            "par_m24": par_m24,
                            "design": design_snap,
                        }
                        with self._lock:
                            st.history.append(rec)

                        # Backtracking divergence guard with strict lexicographic quality tiers:
                        # tier 0 = clean CME, tier 1 = high-RMSE CME, tier 2 = out-of-band/unreliable.
                        # Note: folded CQ probes have natural dispersive RMSE ~0.06-0.07 in-band,
                        # so only flag cme_poor above 0.085 in-band (or >0.055 when passband is off-center).
                        cme_poor = (eff_cme_rmse > 0.085) or (
                            eff_cme_rmse > 0.055 and f_mid_off
                        )
                        quality_tier = 2 if oof_unreliable else (1 if cme_poor else 0)
                        rank_key: tuple[int, float] = (quality_tier, err_norm)
                        cur_rl = float(metrics["pb_rl_db"])

                        # Check divergence against active_target_xc BEFORE Jacobian updates (so OSM polishing
                        # away from x_c_star that improves passband RL is never falsely rolled back!)
                        diverged = (
                            (quality_tier == 0)
                            and (prev_xc is not None)
                            and (prev_active_err is not None)
                            and (best_rank_key[0] == 0)
                            and (active_err_norm > max(1.35 * prev_active_err, prev_active_err + 0.12))
                            and (cur_rl <= best_rl + 0.25)
                        )

                        # Refresh Jacobian B BEFORE tolerance margin reporting & design centering
                        # so both always use the latest adjoint + secant local sensitivities.
                        B_prev_step = B
                        adj_updated_indices: set[int] = set()
                        if quality_tier == 0 and (not diverged):
                            # Item 5: Optional HFSS native adjoint S-derivative -> exact coarse Jacobian B
                            if use_adjoint_derivatives:
                                grouped_derivs = _load_and_group_adjoint_derivatives(
                                    solve_res, cur_vars_plan, parsed.freq_mhz, job_dir=job_dir
                                )
                                if grouped_derivs:
                                    dp1, dt1, dp2, dt2 = disp_meta.get(
                                        "residual_port_phase", (0.0, 0.0, 0.0, 0.0)
                                    )
                                    tot_port_phase = (
                                        float(cme.port_phase.port1_phase_rad) + float(dp1),
                                        float(cme.port_phase.port1_slope_rad_per_omega) + float(dt1),
                                        float(cme.port_phase.port2_phase_rad) + float(dp2),
                                        float(cme.port_phase.port2_slope_rad_per_omega) + float(dt2),
                                    )
                                    B_adj, adj_meta = compute_adjoint_coarse_jacobian(
                                        cm_extracted=eff_ext_cm,
                                        freq_mhz=parsed.freq_mhz,
                                        center_freq_mhz=center_freq_mhz,
                                        bandwidth_mhz=bandwidth_mhz,
                                        s_derivatives=grouped_derivs,
                                        var_kinds=[v.kind for v in cur_vars_plan],
                                        var_indices=[v.index for v in cur_vars_plan],
                                        B_fallback=B,
                                        port_phase=tot_port_phase,
                                        unloaded_q=disp_meta["unloaded_q"],
                                        m_slope=disp_meta["m_slope_matrix"],
                                        sparsity_mask=interaction_mask,
                                        diag_sign_anchor=diag_anchor,
                                    )
                                    if int(adj_meta.get("cols_updated", 0)) > 0:
                                        B = B_adj
                                        adj_updated_indices = set(int(c_i) for c_i in adj_meta["updated_indices"])
                                        with self._lock:
                                            st.used_adjoint_derivatives = True
                                            rec["adjoint_cols_updated"] = int(adj_meta["cols_updated"])
                                            rec["adjoint_fit_rel_err"] = float(adj_meta["mean_fit_rel_err"])

                            # Trust-region gain-ratio controller + Schubert sparse Broyden on non-adjoint columns
                            # Skip secant update across coarse -> fine mesh refinement (avoids attributing mesh shift to dx)
                            mesh_changed = prev_use_fine is not None and (use_fine != prev_use_fine)
                            if prev_x is not None and prev_xc is not None and not mesh_changed:
                                tr_state, _ = update_trust_region_state(
                                    tr_state,
                                    B_prev_step,
                                    x_cur - prev_x,
                                    prev_xc - active_target_xc,
                                    f_active,
                                    lam_min=0.015,
                                    lam_max=1.5,
                                    radius_min=0.25,
                                    radius_max=1.4,
                                )
                                if len(adj_updated_indices) < len(cur_vars_plan):
                                    if tr_state.stagnation_count >= 2:
                                        B_phys = build_coax_physics_jacobian(
                                            [v.kind for v in cur_vars_plan],
                                            [v.index for v in cur_vars_plan],
                                            diag_anchor,
                                            [float(val) for val in x_cur],
                                            order=n,
                                            fbw=fbw_asm,
                                            paired_symmetry=plan_paired_sym,
                                        )
                                        if not adj_updated_indices:
                                            B = B_phys
                                        else:
                                            for c_i in range(len(cur_vars_plan)):
                                                if c_i not in adj_updated_indices:
                                                    B[:, c_i] = B_phys[:, c_i]
                                        tr_state = TrustRegionState(
                                            trust_radius=max(0.45, tr_state.trust_radius),
                                            lam=min(0.25, max(0.03, tr_state.lam)),
                                            stagnation_count=0,
                                        )
                                    else:
                                        # Keep exact adjoint columns frozen & project 100% of remaining secant onto missing cols
                                        if adj_updated_indices:
                                            broy_mask = interaction_mask.copy()
                                            broy_mask[:, list(adj_updated_indices)] = False
                                        else:
                                            broy_mask = interaction_mask
                                        B = update_scaled_broyden(
                                            B,
                                            x_cur - prev_x,
                                            x_c - prev_xc,
                                            scales,
                                            damping=0.7,
                                            sparsity_mask=broy_mask,
                                            diag_sign_anchor=diag_anchor,
                                        )

                        # Item 6: Zero-extra-HFSS-solve worst-case CNC tolerance margin evaluation
                        cur_tol_report: dict[str, Any] | None = None
                        if quality_tier == 0:
                            cur_tol_report = evaluate_tolerance_margin_report(
                                cm_extracted=eff_ext_cm,
                                B=B,
                                var_names=[v.name for v in cur_vars_plan],
                                var_kinds=[v.kind for v in cur_vars_plan],
                                var_indices=[v.index for v in cur_vars_plan],
                                freq_mhz=parsed.freq_mhz,
                                center_freq_mhz=center_freq_mhz,
                                bandwidth_mhz=bandwidth_mhz,
                                cnc_tolerance_mm=cnc_tolerance_mm,
                                target_rl_db=target_rl_db,
                                unloaded_q=disp_meta["unloaded_q"],
                                m_slope=disp_meta["m_slope_matrix"],
                                s11_fine_deemb=disp_meta["deembedded_s11"],
                                paired_symmetry=plan_paired_sym,
                            )
                            with self._lock:
                                rec["worst_case_rl_db"] = cur_tol_report["worst_case_rl_db"]

                        yield_promoted = (
                            centering_applied
                            and quality_tier == 0
                            and cur_rl >= target_rl_db
                            and cur_tol_report is not None
                            and float(cur_tol_report["worst_case_rl_db"]) > best_worst_case_rl + 0.15
                        )
                        if yield_promoted:
                            st.used_design_centering = True
                        rl_stage_promoted = (
                            quality_tier == 0
                            and err_norm <= 0.18
                            and (
                                (cur_rl >= target_rl_db and cur_rl > stage_best_rl)
                                or cur_rl > stage_best_rl + 0.30
                            )
                        )
                        if rank_key < stage_best_rank_key or rl_stage_promoted or yield_promoted:
                            if rank_key < stage_best_rank_key:
                                stage_best_rank_key = rank_key
                            stage_best_rl = max(stage_best_rl, cur_rl)
                            best_stage_x = x_cur.copy()
                            best_stage_plan = list(cur_vars_plan)
                            has_stage_best = True
                        rl_global_promoted = (
                            quality_tier == 0
                            and err_norm <= 0.18
                            and (
                                (cur_rl >= target_rl_db and cur_rl > best_rl)
                                or cur_rl > best_rl + 0.30
                            )
                        )
                        improved = (
                            rank_key < best_rank_key
                            or rl_global_promoted
                            or yield_promoted
                            or (
                                rank_key[0] == best_rank_key[0]
                                and abs(rank_key[1] - best_rank_key[1]) < 0.025
                                and cur_rl > best_rl
                            )
                        )
                        if improved:
                            if rank_key < best_rank_key:
                                best_rank_key = rank_key
                            best_err = min(best_err, err_norm) if (rl_global_promoted or yield_promoted) else err_norm
                            best_rl = cur_rl
                            with self._lock:
                                st.best_iter = it
                                st.best_rl_db = round(best_rl, 2)
                                st.best_err_norm = round(err_norm, 4)
                                st.best_design = copy.deepcopy(design_snap)
                                st.best_s2p_path = str(s2p_path)
                                if cur_tol_report is not None:
                                    st.tolerance_margin_report = copy.deepcopy(cur_tol_report)
                                    best_worst_case_rl = float(cur_tol_report["worst_case_rl_db"])
                        elif cur_tol_report is not None and st.tolerance_margin_report is None:
                            with self._lock:
                                st.tolerance_margin_report = copy.deepcopy(cur_tol_report)
                            best_worst_case_rl = float(cur_tol_report["worst_case_rl_db"])

                        # Live mechanical-bound & cross-coupling probe clearance diagnostics
                        if not oof_unreliable:
                            iter_warns: list[str] = []
                            for idx_v, vs in enumerate(cur_vars_plan):
                                val_v = float(x_cur[idx_v])
                                lo_v = float(lo_vec[idx_v])
                                hi_v = float(hi_vec[idx_v])
                                if vs.kind == "cross_pen":
                                    if val_v >= hi_v - 0.08 and abs(float(x_c[idx_v])) < abs(float(x_c_star[idx_v])) - 0.015:
                                        iter_warns.append(
                                            f"跨耦合容性飞线 {vs.name} 已逼近腔壁安全伸入上限 ({val_v:.2f}/{hi_v:.2f} mm)，"
                                            f"但实测跨耦合 {float(x_c[idx_v]):.4f} 仍弱于目标 {float(x_c_star[idx_v]):.4f}；"
                                            "建议增大飞线直径/减小孔套厚，或改用倒置谐振杆 (reversed_post)。"
                                        )
                                    elif val_v <= lo_v + 0.08 and abs(float(x_c[idx_v])) > abs(float(x_c_star[idx_v])) + 0.015:
                                        iter_warns.append(
                                            f"跨耦合容性飞线 {vs.name} 已退至最小伸入下限 ({val_v:.2f}/{lo_v:.2f} mm)，"
                                            f"但跨耦合 {float(x_c[idx_v]):.4f} 仍强于目标 {float(x_c_star[idx_v]):.4f}；建议减细飞线或增厚隔墙。"
                                        )
                                elif vs.kind == "tap":
                                    at_strong_limit = (
                                        (val_v <= lo_v + 0.08)
                                        if vs.init_diag_sens < 0.0
                                        else (val_v >= hi_v - 0.08)
                                    )
                                    if at_strong_limit and float(x_c[idx_v]) < float(x_c_star[idx_v]) - 0.04:
                                        iter_warns.append(
                                            f"端口抽头 {vs.name} 已达耦合上限 ({val_v:.2f} mm) 但外部耦合仍偏弱"
                                            f"（{float(x_c[idx_v]):.3f} vs 目标 {float(x_c_star[idx_v]):.3f}）；建议加宽抽头臂或缩小端口腔间距。"
                                        )
                            st.diagnostics_warnings = iter_warns

                        write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())

                        # Convergence stop criteria: require genuine RL >= target_rl_db on fine mesh
                        if (
                            (not oof_unreliable)
                            and (err_norm <= 0.03 or active_err_norm <= 0.035 or centering_applied)
                            and metrics["pb_rl_db"] >= target_rl_db
                            and use_fine
                        ):
                            # Item 6: Optional 1-shot Worst-Case CNC Tolerance Design Centering before finishing
                            if (
                                enable_design_centering
                                and (not centering_applied)
                                and quality_tier == 0
                                and it < iter_limit - 1
                                and (not st.stop_event.is_set())
                            ):
                                dx_center, c_diag = compute_yield_centering_shift(
                                    x_cur=x_cur,
                                    lo=lo_vec,
                                    hi=hi_vec,
                                    max_steps=step_vec,
                                    cm_extracted=eff_ext_cm,
                                    B=B,
                                    var_kinds=[v.kind for v in cur_vars_plan],
                                    var_indices=[v.index for v in cur_vars_plan],
                                    freq_mhz=parsed.freq_mhz,
                                    s11_fine_deemb=disp_meta["deembedded_s11"],
                                    center_freq_mhz=center_freq_mhz,
                                    bandwidth_mhz=bandwidth_mhz,
                                    cnc_tolerance_mm=cnc_tolerance_mm,
                                    target_rl_db=target_rl_db,
                                    unloaded_q=disp_meta["unloaded_q"],
                                    m_slope=disp_meta["m_slope_matrix"],
                                    paired_symmetry=plan_paired_sym,
                                    margin_lo=margin_lo if enable_margin_barrier else None,
                                    margin_hi=margin_hi if enable_margin_barrier else None,
                                )
                                if c_diag.get("applied", 0.0) > 0.5:
                                    x_centered = np.clip(x_cur + dx_center, lo_vec, hi_vec)
                                    if float(np.linalg.norm(x_centered - x_cur)) > 1e-4:
                                        centering_applied = True
                                        with self._lock:
                                            rec["design_centering_shift"] = copy.deepcopy(c_diag)
                                        prev_x = None
                                        prev_xc = None
                                        prev_active_err = None
                                        active_target_xc = x_c_star.copy()
                                        x_cur = x_centered
                                        st.message = (
                                            f"第 {it} 轮已达标 (RL={metrics['pb_rl_db']:.2f} dB)，"
                                            f"正在执行 ±{cnc_tolerance_mm:.3f}mm 公差良率中心化校验 "
                                            f"(预计最坏 RL +{c_diag.get('worst_rl_gain_db', 0.0):.2f} dB)..."
                                        )
                                        write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())
                                        it += 1
                                        continue
                            st.converged = True
                            st.message = f"第 {it} 轮已达标收敛（RL={metrics['pb_rl_db']:.2f} dB, ‖Δx_c‖={err_norm:.4f}）。"
                            break

                        # If 1-shot design-centering verification dipped below target_rl_db, keep the
                        # already-converged nominal best_stage_x via rollback and exit cleanly.
                        if centering_applied and best_rl >= target_rl_db and best_rank_key[0] == 0:
                            st.converged = True
                            st.message = (
                                f"公差中心化校验回波 ({metrics['pb_rl_db']:.2f} dB) 低于目标 {target_rl_db:.1f} dB，"
                                f"已自动保留达标最优解（RL={best_rl:.2f} dB）。"
                            )
                            break

                        if it >= iter_limit - 1 or st.stop_event.is_set():
                            break

                        # Out-of-band frequency-centering rescue: when passband lies outside sweep or CME clamps,
                        # do NOT poison Broyden Jacobian; shift all resonator rods/screws uniformly onto f0 first.
                        if oof_unreliable and f_est_oof is not None:
                            df_mhz = float(f_est_oof - center_freq_mhz)
                            blind_floor_mhz = min(15.0, 0.35 * bandwidth_mhz)
                            if max_s21_db < -22.0 and abs(df_mhz) < blind_floor_mhz:
                                df_mhz = -0.75 * bandwidth_mhz
                            freq_scale = max(0.25, center_freq_mhz / 2400.0)
                            x_next = x_cur.copy()
                            moved = False
                            if abs(df_mhz) >= 0.5:
                                if mode == "screw_tune":
                                    ds = float(np.clip(df_mhz / (90.0 * freq_scale), -1.0, 1.0))
                                    for idx_v, vs in enumerate(cur_vars_plan):
                                        if vs.kind == "screw":
                                            nv = float(np.clip(x_cur[idx_v] + ds, lo_vec[idx_v], hi_vec[idx_v]))
                                            if abs(nv - float(x_cur[idx_v])) > 1e-4:
                                                x_next[idx_v] = nv
                                                moved = True
                                else:
                                    mean_rod_mm = (
                                        float(np.mean(cur_rod_base))
                                        if cur_rod_base
                                        else max(2.0, 2400.0 * 25.0 / max(100.0, center_freq_mhz))
                                    )
                                    df_per_mm = max(15.0, 1.25 * center_freq_mhz / max(1.5, mean_rod_mm))
                                    dl_lim = min(1.2, max(0.15, 0.12 * mean_rod_mm))
                                    dl = float(np.clip(df_mhz / df_per_mm, -dl_lim, dl_lim))
                                    for idx_v, vs in enumerate(cur_vars_plan):
                                        if vs.kind == "rod":
                                            nv = float(np.clip(x_cur[idx_v] + dl, lo_vec[idx_v], hi_vec[idx_v]))
                                            if abs(nv - float(x_cur[idx_v])) > 1e-4:
                                                x_next[idx_v] = nv
                                                moved = True
                            if moved:
                                prev_x = None
                                prev_xc = None
                                active_target_xc = x_c_star.copy()
                                prev_active_err = None
                                tr_state = TrustRegionState(trust_radius=1.0, lam=0.03)
                                x_cur = x_next
                                st.message = (
                                    f"第 {it} 轮检测到通带偏频 (f_est≈{f_est_oof:.1f} MHz, max S21={max_s21_db:.1f} dB)，"
                                    "执行全腔同步拉频校正..."
                                )
                                write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())
                                it += 1
                                continue

                        # Autonomous Stage-2 Coupling-Screw Escalation (zero human / zero LLM):
                        # When any full-height iris hits its mechanical width ceiling while still under-coupled,
                        # auto-select metric screw (M4/M3/M2/M1.6/M1.2 by frequency), rebuild Stage-2 HFSS design
                        # with coupling screw(s) replacing saturated iris_w, reset Broyden Jacobian cleanly, and continue!
                        if (
                            mode == "design_screwless"
                            and auto_escalate_coupling_screws
                            and (not escalated_to_stage2)
                            and (not oof_unreliable)
                            and it >= 2
                            and hasattr(worker, "rebuild_stage")
                        ):
                            sat_deficits: dict[int, float] = {}
                            for idx_v, vs in enumerate(cur_vars_plan):
                                if vs.kind == "iris_w":
                                    at_ceiling = float(x_cur[idx_v]) >= float(hi_vec[idx_v]) - 0.08
                                    deficit = float(abs(x_c_star[idx_v]) - abs(x_c[idx_v]))
                                    if at_ceiling and deficit > 0.055:
                                        sat_deficits[int(vs.index[0])] = deficit
                            if sat_deficits:
                                escalated_to_stage2 = True
                                st.escalated_iris_indices = sorted(
                                    set(st.escalated_iris_indices) | set(sat_deficits.keys())
                                )
                                cur_rod_base = list(design_snap["rod_lengths_mm"])
                                cur_screw_base = list(design_snap["screw_depths_mm"])
                                cur_iris_w_base = list(design_snap["iris_widths_mm"])
                                cur_iris_sc_base = list(design_snap["iris_screw_depths_mm"])
                                cur_tap_base = (
                                    float(design_snap["tap_heights_mm"][0]),
                                    float(design_snap["tap_heights_mm"][1]),
                                )
                                cav_w_f = float(coax_params.cavity_width_mm)
                                cav_h_f = float(coax_params.cavity_height_mm)
                                for ir_i, def_val in sat_deficits.items():
                                    locked_w = round(min(cur_iris_w_base[ir_i], max(3.0, cav_w_f - 1.6)), 3)
                                    ir_diam = float(resolved_iris_diams[ir_i])
                                    ir_sens_scale = float(np.clip((ir_diam / 3.0) ** 1.5, 0.25, 2.2))
                                    init_sc = round(
                                        float(
                                            np.clip(
                                                3.0 + def_val / (0.055 * ir_sens_scale),
                                                2.5,
                                                min(14.0, 0.55 * cav_h_f),
                                            )
                                        ),
                                        3,
                                    )
                                    cur_iris_w_base[ir_i] = locked_w
                                    cur_iris_sc_base[ir_i] = init_sc
                                    if plan_paired_sym:
                                        mir_i = n - 2 - ir_i
                                        cur_iris_w_base[mir_i] = locked_w
                                        cur_iris_sc_base[mir_i] = init_sc

                                # Preserve user's exact engineering screw diameters AND converged Stage-1 cross-couplings!
                                s2_payload = dict(run_payload)
                                s2_payload["rod_lengths_mm"] = list(cur_rod_base)
                                s2_payload["tuning_screw_depths_mm"] = list(cur_screw_base)
                                s2_payload["iris_widths_mm"] = list(cur_iris_w_base)
                                s2_payload["iris_screw_depths_mm"] = list(cur_iris_sc_base)
                                s2_payload["tap_heights_mm"] = [cur_tap_base[0], cur_tap_base[1]]
                                if design_snap.get("cross_probe_pens_mm"):
                                    s2_cpens: list[list[float | int]] = []
                                    for k_pair, pen_v in design_snap["cross_probe_pens_mm"].items():
                                        a_s, b_s = str(k_pair).split("-")
                                        lo_i, hi_i = int(a_s) - 1, int(b_s) - 1
                                        cross_p_map[(lo_i, hi_i)] = float(pen_v)
                                        s2_cpens.append([lo_i, hi_i, float(pen_v)])
                                    s2_payload["cross_probe_pens_mm"] = s2_cpens
                                if design_snap.get("cross_widths_mm"):
                                    s2_cws: list[list[float | int]] = []
                                    for k_pair, cw_v in design_snap["cross_widths_mm"].items():
                                        a_s, b_s = str(k_pair).split("-")
                                        lo_i, hi_i = int(a_s) - 1, int(b_s) - 1
                                        cross_w_map[(lo_i, hi_i)] = float(cw_v)
                                        s2_cws.append([lo_i, hi_i, float(cw_v)])
                                    s2_payload["cross_iris"] = s2_cws
                                s2_req = bridge_server.GeometryBuildRequest.model_validate(s2_payload)
                                s2_params = bridge_server.build_coax_params_from_req(s2_req)
                                s2_spec = bridge_solvers.extract_native_coax_hfss_spec(
                                    s2_params, half_symmetry=eff_half, symmetry_mode=eff_sym_mode
                                )
                                s2_suffix = "ASM_S2"
                                s2_base = f"RF_Filter_coaxial_cavity_N{n}_{s2_suffix}"
                                s2_even = f"{s2_base}_Even_H"
                                s2_odd = f"{s2_base}_Odd_E"
                                s2_full = f"{s2_base}_Half_H" if eff_sym_mode == "longitudinal_h" else s2_base
                                s2_script = job_dir / "build_asm_stage2.py"
                                s2_script.write_text(
                                    bridge_solvers.build_universal_aedt_script(
                                        filter_kind="coaxial_cavity",
                                        order=n,
                                        center_freq_mhz=center_freq_mhz,
                                        bandwidth_mhz=bandwidth_mhz,
                                        step_path="",
                                        project_path=str(st.project_path),
                                        s2p_path=str(job_dir / f"iter_{it + 1}.s2p"),
                                        status_path=str(job_dir / "hfss_status.json"),
                                        bbox_min_mm=(0.0, 0.0, 0.0),
                                        bbox_max_mm=(10.0, 10.0, 10.0),
                                        port_planes=[],
                                        housing_material=str(s2_params.housing_material),
                                        resonator_material=s2_params.resonator_material,
                                        screw_material=str(getattr(s2_params, "screw_material", "silver")),
                                        waveport_deembed=bool(getattr(s2_params, "waveport_deembed", True)),
                                        study_type="driven_modal",
                                        run_simulation=False,
                                        native_coax_spec=s2_spec,
                                        attach_existing=False,
                                        com_lock_path="",
                                        design_suffix=s2_suffix,
                                    ),
                                    encoding="utf-8",
                                )
                                sat_labels = ", ".join(
                                    f"{i + 1}-{i + 2}({_format_metric_screw_tag(resolved_iris_diams[i])})"
                                    for i in sorted(sat_deficits)
                                )
                                st.message = (
                                    f"检测到耦合窗 ({sat_labels}) 触顶仍欠耦合，按工程配置切入耦合螺钉并重建 Stage-2 求解域..."
                                )
                                write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())
                                # Persist Stage-1 best variables onto Stage-1 design before branching to Stage-2
                                if has_stage_best and best_stage_x is not None and best_stage_plan:
                                    s1_best_dict: dict[str, str] = {}
                                    for val_s1, vs_s1 in zip(best_stage_x, best_stage_plan, strict=True):
                                        for hvn_s1 in vs_s1.hfss_vars:
                                            s1_best_dict[hvn_s1] = f"{float(val_s1):.4f}mm"
                                    worker.apply_vars(variables=s1_best_dict)
                                worker.rebuild_stage(
                                    build_script_path=str(s2_script),
                                    half_symmetry=worker_even_odd,
                                    even_name=s2_even if worker_even_odd else "",
                                    odd_name=s2_odd if worker_even_odd else "",
                                    full_name=s2_full,
                                )
                                td_spec_s2 = s2_spec.get("top_dielectric") if isinstance(s2_spec, dict) else None
                                cur_vars_plan = build_asm_variable_plan(
                                    order=n,
                                    cavity_w=cav_w_f,
                                    cavity_h=cav_h_f,
                                    rod_d=float(s2_params.rod_diameter_mm),
                                    hat_d=s2_params.top_hat_diameter_mm,
                                    post_style=str(s2_params.post_style),
                                    rod_lengths=cur_rod_base,
                                    screw_depths=cur_screw_base,
                                    iris_widths=cur_iris_w_base,
                                    iris_screw_depths=cur_iris_sc_base,
                                    tap_heights=cur_tap_base,
                                    cross_pairs=cross_pairs,
                                    cross_style=cross_style,
                                    cross_widths=cross_w_map,
                                    cross_pens=cross_p_map,
                                    mode=mode,
                                    half_symmetry=plan_paired_sym,
                                    active_cross_probe_pairs=active_cross_probe_pairs,
                                    active_cross_iris_pairs=active_cross_iris_pairs,
                                    active_main_iris_slots=active_main_iris_slots,
                                    negative_pairs=target_negative_pairs,
                                    escalated_iris_indices=set(sat_deficits.keys()),
                                    tuning_screw_diameters=resolved_tuning_diams,
                                    iris_screw_diameters=resolved_iris_diams,
                                    channel_mode=str(getattr(s2_params, "channel_mode", eff_channel_mode)),
                                    post_spacings=(
                                        list(s2_params.post_spacings_mm)
                                        if getattr(s2_params, "post_spacings_mm", None) is not None
                                        else init_post_spacings
                                    ),
                                    hfss_has_both_sides=hfss_has_both_sides,
                                    center_freq_mhz=center_freq_mhz,
                                    bandwidth_mhz=bandwidth_mhz,
                                    top_diel_enabled=bool(td_spec_s2 and td_spec_s2.get("enabled")),
                                    top_diel_thickness_mm=float(td_spec_s2.get("thickness_mm", 0.0)) if td_spec_s2 else 0.0,
                                    top_diel_id_mm=float(td_spec_s2.get("id_mm", 0.0)) if td_spec_s2 else None,
                                )
                                st.active_vars = [v.name for v in cur_vars_plan]
                                x_c_star = extract_coarse_vector(cm_target.matrix, cur_vars_plan)
                                x_cur = np.array([v.init_val for v in cur_vars_plan], dtype=np.float64)
                                lo_vec = np.array([v.lo for v in cur_vars_plan], dtype=np.float64)
                                hi_vec = np.array([v.hi for v in cur_vars_plan], dtype=np.float64)
                                margin_lo, margin_hi = compute_default_safety_margins(
                                    [v.kind for v in cur_vars_plan], lo_vec, hi_vec
                                )
                                step_vec = np.array([v.max_step for v in cur_vars_plan], dtype=np.float64)
                                diag_anchor = np.array([v.init_diag_sens for v in cur_vars_plan], dtype=np.float64)
                                B = build_coax_physics_jacobian(
                                    [v.kind for v in cur_vars_plan],
                                    [v.index for v in cur_vars_plan],
                                    diag_anchor,
                                    [v.init_val for v in cur_vars_plan],
                                    order=n,
                                    fbw=fbw_asm,
                                    paired_symmetry=plan_paired_sym,
                                )
                                interaction_mask = build_coax_interaction_mask(
                                    [v.kind for v in cur_vars_plan],
                                    [v.index for v in cur_vars_plan],
                                    order=n,
                                    paired_symmetry=plan_paired_sym,
                                )
                                scales = np.array(
                                    [max(0.01, 1.0 / abs(v.init_diag_sens)) for v in cur_vars_plan],
                                    dtype=np.float64,
                                )
                                best_stage_x = x_cur.copy()
                                best_stage_plan = list(cur_vars_plan)
                                has_stage_best = False
                                stage_best_rl = -999.0
                                stage_best_rank_key = (3, float("inf"))
                                prev_x = None
                                prev_xc = None
                                active_target_xc = x_c_star.copy()
                                prev_active_err = None
                                tr_state = TrustRegionState(trust_radius=1.0, lam=0.03)
                                iter_limit = min(int(max_iterations) + 6, max(iter_limit, it + 1 + 7))
                                st.max_iterations = iter_limit
                                write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())
                                it += 1
                                continue

                        if diverged and prev_x is not None:
                            # Reject Jacobian pollution, contract trust region, backtrack halfway from best_stage_x
                            B = B_prev_step
                            tr_state = TrustRegionState(
                                trust_radius=max(0.25, tr_state.trust_radius * 0.5),
                                lam=min(1.5, tr_state.lam * 4.0),
                                stagnation_count=0,
                            )
                            active_target_xc = x_c_star.copy()
                            prev_active_err = None
                            prev_x = None
                            prev_xc = None
                            prev_use_fine = None
                            x_cur = np.clip(best_stage_x + 0.5 * (x_cur - best_stage_x), lo_vec, hi_vec)
                            it += 1
                            continue

                        # End-stage Output Space Mapping (OSM) + passband |S11| minimax polishing
                        next_target_xc = x_c_star
                        f_step_res = f_res
                        if (
                            (not cme_poor)
                            and (not oof_unreliable)
                            and err_norm <= 0.14
                            and float(metrics["pb_rl_db"]) < target_rl_db
                        ):
                            m_osm, osm_diag = compute_osm_target_shift(
                                cm_target,
                                eff_ext_cm,
                                freq_mhz=cme.freq_mhz,
                                s11_fine_deemb=disp_meta["deembedded_s11"],
                                center_freq_mhz=center_freq_mhz,
                                bandwidth_mhz=bandwidth_mhz,
                                unloaded_q=disp_meta["unloaded_q"],
                                m_slope=disp_meta["m_slope_matrix"],
                                target_rl_db=target_rl_db,
                                enforce_symmetry=plan_paired_sym,
                            )
                            if osm_diag.get("applied", 0.0) > 0.5:
                                next_target_xc = extract_coarse_vector(m_osm, cur_vars_plan)
                                f_step_res = x_c - next_target_xc

                        if not cme_poor and not oof_unreliable:
                            prev_x = x_cur.copy()
                            prev_xc = x_c.copy()
                            prev_use_fine = use_fine
                            active_target_xc = next_target_xc.copy()
                            prev_active_err = float(np.linalg.norm(f_step_res))
                            step_lam = tr_state.lam
                            step_radius = tr_state.trust_radius
                        else:
                            prev_x = None
                            prev_xc = None
                            prev_use_fine = None
                            active_target_xc = x_c_star.copy()
                            prev_active_err = None
                            step_lam = max(tr_state.lam, 0.2)
                            step_radius = min(tr_state.trust_radius, 0.6)
                        if enable_margin_barrier:
                            dx = solve_margin_barrier_lm_step(
                                B,
                                f_step_res,
                                x_cur,
                                lo_vec,
                                hi_vec,
                                step_vec,
                                margin_lo=margin_lo,
                                margin_hi=margin_hi,
                                lam=step_lam,
                                trust_radius=step_radius,
                            )
                        else:
                            dx = solve_scaled_lm_step(
                                B,
                                f_step_res,
                                step_vec,
                                lam=step_lam,
                                trust_radius=step_radius,
                            )
                        x_next = np.clip(x_cur + dx, lo_vec, hi_vec)
                        # Dynamic coupled clamp: ensure tap_h stays physically on the current resonator post
                        # even if rod_L1 / rod_LN shrank during ASM iterations.
                        _cav_h_dyn = float(coax_params.cavity_height_mm)
                        tap_margin_dyn = max(0.10, min(0.8, 0.10 * _cav_h_dyn)) if _cav_h_dyn < 8.0 else 0.8
                        rod_l_first = float(cur_rod_base[0])
                        rod_l_last = float(cur_rod_base[-1])
                        for _idx_r, _vs_r in enumerate(cur_vars_plan):
                            if _vs_r.kind == "rod":
                                if _vs_r.index[0] == 0:
                                    rod_l_first = float(x_next[_idx_r])
                                    if plan_paired_sym:
                                        rod_l_last = rod_l_first
                                elif _vs_r.index[0] == n - 1:
                                    rod_l_last = float(x_next[_idx_r])
                        _out_inv_dyn = (cross_style == "interdigital_inline") and ((n - 1) % 2 == 1)
                        for _idx_t, _vs_t in enumerate(cur_vars_plan):
                            if _vs_t.kind == "tap":
                                if _vs_t.index[0] == 0:
                                    dyn_hi = max(float(lo_vec[_idx_t]), rod_l_first - tap_margin_dyn)
                                    x_next[_idx_t] = min(float(x_next[_idx_t]), dyn_hi)
                                elif _vs_t.index[0] == 1:
                                    if _out_inv_dyn:
                                        dyn_lo = min(float(hi_vec[_idx_t]), _cav_h_dyn - rod_l_last + tap_margin_dyn)
                                        x_next[_idx_t] = max(float(x_next[_idx_t]), dyn_lo)
                                    else:
                                        dyn_hi = max(float(lo_vec[_idx_t]), rod_l_last - tap_margin_dyn)
                                        x_next[_idx_t] = min(float(x_next[_idx_t]), dyn_hi)
                        if float(np.linalg.norm(x_next - x_cur)) < 1e-5 and use_fine:
                            break
                        x_cur = x_next
                        it += 1

                    # Always roll back active HFSS design variables to best_stage_x before verification/closing
                    if has_stage_best and best_stage_x is not None and best_stage_plan:
                        best_var_dict: dict[str, str] = {}
                        for val, vs in zip(best_stage_x, best_stage_plan, strict=True):
                            for hvn in vs.hfss_vars:
                                best_var_dict[hvn] = f"{float(val):.4f}mm"
                        worker.apply_vars(variables=best_var_dict)
                        rolled_back = True

                    # Optional final full-model verification when half-symmetry was used
                    if eff_half and verify_full_model and (not st.stop_event.is_set()) and st.best_design is not None:
                        st.status = "verifying_full"
                        st.stage = "verify_full"
                        st.message = "半模型已收敛，正在自动执行一次全模型无对称面终检..."
                        write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())
                        best_payload = dict(run_payload)
                        best_payload["rod_lengths_mm"] = st.best_design["rod_lengths_mm"]
                        best_payload["tuning_screw_depths_mm"] = st.best_design["screw_depths_mm"]
                        best_payload["iris_widths_mm"] = st.best_design["iris_widths_mm"]
                        if st.best_design.get("post_spacings_mm"):
                            best_payload["post_spacings_mm"] = st.best_design["post_spacings_mm"]
                            best_payload["channel_mode"] = "open_channel"
                        best_payload["iris_screw_depths_mm"] = st.best_design["iris_screw_depths_mm"]
                        best_payload["tap_heights_mm"] = st.best_design["tap_heights_mm"]
                        if st.best_design.get("tuning_screw_diameters_mm"):
                            best_payload["tuning_screw_diameters_mm"] = st.best_design["tuning_screw_diameters_mm"]
                        if st.best_design.get("iris_screw_diameters_mm"):
                            best_payload["iris_screw_diameters_mm"] = st.best_design["iris_screw_diameters_mm"]
                        if st.best_design.get("cross_probe_pens_mm"):
                            best_payload["cross_probe_pens_mm"] = [
                                (int(k.split("-")[0]) - 1, int(k.split("-")[1]) - 1, float(v))
                                for k, v in st.best_design["cross_probe_pens_mm"].items()
                            ]
                        if st.best_design.get("cross_widths_mm"):
                            best_payload["cross_iris"] = [
                                (int(k.split("-")[0]) - 1, int(k.split("-")[1]) - 1, float(v))
                                for k, v in st.best_design["cross_widths_mm"].items()
                            ]
                        best_req = bridge_server.GeometryBuildRequest.model_validate(best_payload)
                        best_params = bridge_server.build_coax_params_from_req(best_req)
                        full_spec = bridge_solvers.extract_native_coax_hfss_spec(best_params, half_symmetry=False)
                        v_suffix = "Verified_Full"
                        v_dname = f"RF_Filter_coaxial_cavity_N{n}_{v_suffix}"
                        v_script = job_dir / "build_verify_full.py"
                        v_s2p = job_dir / "verified_full.s2p"
                        v_script.write_text(
                            bridge_solvers.build_universal_aedt_script(
                                filter_kind="coaxial_cavity",
                                order=n,
                                center_freq_mhz=center_freq_mhz,
                                bandwidth_mhz=bandwidth_mhz,
                                step_path="",
                                project_path=str(st.project_path),
                                s2p_path=str(v_s2p),
                                status_path=str(job_dir / "hfss_status.json"),
                                bbox_min_mm=(0.0, 0.0, 0.0),
                                bbox_max_mm=(10.0, 10.0, 10.0),
                                port_planes=[],
                                housing_material=str(best_params.housing_material),
                                resonator_material=best_params.resonator_material,
                                screw_material=str(getattr(best_params, "screw_material", "silver")),
                                waveport_deembed=bool(getattr(best_params, "waveport_deembed", True)),
                                study_type="driven_modal",
                                run_simulation=False,
                                native_coax_spec=full_spec,
                                attach_existing=False,
                                com_lock_path="",
                                design_suffix=v_suffix,
                            ),
                            encoding="utf-8",
                        )
                        v_res = worker.verify_full(
                            full_script_path=str(v_script),
                            full_design_name=v_dname,
                            s2p_out=str(v_s2p),
                        )
                        v_s2p_text = v_s2p.read_text(encoding="utf-8", errors="ignore")
                        v_metrics = _evaluate_s2p_metrics(v_s2p_text, center_freq_mhz, bandwidth_mhz)
                        st.full_verify_result = {
                            "design_name": v_dname,
                            "s2p_path": str(v_s2p),
                            "elapsed_s": float(v_res.get("elapsed_s", 0.0)),
                            "pb_rl_db": v_metrics["pb_rl_db"],
                            "pb_il_mid_db": v_metrics["pb_il_mid_db"],
                            "f_mid_mhz": v_metrics["f_mid_mhz"],
                            "bw3_mhz": v_metrics["bw3_mhz"],
                            "tz_lo": v_metrics["tz_lo"],
                            "tz_hi": v_metrics["tz_hi"],
                            "freq_mhz": v_metrics["freq_mhz"],
                            "s11_db": v_metrics["s11_db"],
                            "s21_db": v_metrics["s21_db"],
                        }

                    final_status = "stopped" if st.stop_event.is_set() else "completed"
                    final_message = (
                        f"已手动中止并回写历史最优解（Iter {st.best_iter}, RL={st.best_rl_db} dB）。"
                        if st.stop_event.is_set()
                        else f"全自动全波优化完成（最佳 Iter {st.best_iter}, RL={st.best_rl_db} dB, ‖Δx_c‖={st.best_err_norm}）。"
                    )
                except Exception as exc:
                    final_status = "failed"
                    final_message = f"Auto-ASM 执行失败: {exc}"
                    st.error = str(exc)
                finally:
                    if worker is not None:
                        if (not rolled_back) and has_stage_best and best_stage_x is not None and best_stage_plan:
                            try:
                                fb_var_dict: dict[str, str] = {}
                                for val_fb, vs_fb in zip(best_stage_x, best_stage_plan, strict=True):
                                    for hvn_fb in vs_fb.hfss_vars:
                                        fb_var_dict[hvn_fb] = f"{float(val_fb):.4f}mm"
                                worker.apply_vars(variables=fb_var_dict)
                                rolled_back = True
                            except Exception as rb_exc:
                                rb_note = f"Rollback to best variables failed: {rb_exc}"
                                st.error = f"{st.error}; {rb_note}" if st.error else rb_note
                        try:
                            worker.close()
                        except Exception:
                            pass
                    if st.best_design is not None:
                        bp = dict(run_payload)
                        bp["rod_lengths_mm"] = st.best_design["rod_lengths_mm"]
                        bp["tuning_screw_depths_mm"] = st.best_design["screw_depths_mm"]
                        bp["iris_widths_mm"] = st.best_design["iris_widths_mm"]
                        if st.best_design.get("post_spacings_mm"):
                            bp["post_spacings_mm"] = st.best_design["post_spacings_mm"]
                            bp["channel_mode"] = "open_channel"
                        bp["iris_screw_depths_mm"] = st.best_design["iris_screw_depths_mm"]
                        bp["tap_heights_mm"] = st.best_design["tap_heights_mm"]
                        if st.best_design.get("tuning_screw_diameters_mm"):
                            bp["tuning_screw_diameters_mm"] = st.best_design["tuning_screw_diameters_mm"]
                        if st.best_design.get("iris_screw_diameters_mm"):
                            bp["iris_screw_diameters_mm"] = st.best_design["iris_screw_diameters_mm"]
                        if st.best_design.get("cross_probe_pens_mm"):
                            bp["cross_probe_pens_mm"] = [
                                (int(k.split("-")[0]) - 1, int(k.split("-")[1]) - 1, float(v))
                                for k, v in st.best_design["cross_probe_pens_mm"].items()
                            ]
                        if st.best_design.get("cross_widths_mm"):
                            bp["cross_iris"] = [
                                (int(k.split("-")[0]) - 1, int(k.split("-")[1]) - 1, float(v))
                                for k, v in st.best_design["cross_widths_mm"].items()
                            ]
                        st.best_payload = bp

                    if auto_writeback_project_id and final_status in ("converged", "completed", "stopped"):
                        try:
                            from app.services.workspace_sync import writeback_hfss_job_to_project

                            snap_coax = st.to_dict()
                            snap_coax["status"] = final_status
                            snap_coax["filter_kind"] = "coaxial_cavity"
                            snap_coax["order"] = n
                            st.writeback_result = writeback_hfss_job_to_project(
                                project_id=auto_writeback_project_id,
                                job_state=snap_coax,
                                center_freq_mhz=center_freq_mhz,
                                bandwidth_mhz=bandwidth_mhz,
                                target_matrix=np.asarray(target_matrix, dtype=np.float64).tolist(),
                                topology=topology,
                            )
                        except Exception as wb_exc:
                            st.writeback_result = {"ok": False, "error": str(wb_exc)}

                    try:
                        with self._lock:
                            if self._active_worker is worker:
                                self._active_worker = None
                            if self._active_job_id == job_id:
                                self._active_job_id = None
                            if self._active_thread is threading.current_thread():
                                self._active_thread = None
                            st.status = final_status
                            st.stage = final_status
                            st.message = final_message
                        release_com_slot(job_id)
                        write_json_atomic(job_dir / "auto_asm_state.json", st.to_dict())
                    finally:
                        release_job_lease(job_dir)
                    try:
                        prune_hfss_jobs(mode="policy", base_dir=self.exports_root)
                    except Exception:
                        pass

            t = threading.Thread(target=_run_loop, name=f"auto-asm-{job_id}", daemon=True)
            with self._lock:
                if self._shutting_down:
                    raise ValueError("后端正在关闭，无法启动新的 Auto-ASM 任务。")
                self._jobs[job_id] = st
                prune_terminal_dict(
                    self._jobs,
                    max_terminal=50,
                    ttl_s=86400.0,
                    is_terminal=lambda s: s.status in ("converged", "completed", "stopped", "failed"),
                    get_timestamp=lambda s: s.started_at,
                )
                self._active_thread = t
                t.start()
                started_thread = True
            return {
                "job_id": job_id,
                "status": st.status,
                "mode": st.mode,
                "half_symmetry": st.half_symmetry,
                "symmetry_mode": st.symmetry_mode,
                "active_vars": st.active_vars,
                "project_path": st.project_path,
            }
        finally:
            if not started_thread:
                with self._lock:
                    if self._active_job_id == job_id:
                        self._active_job_id = None
                release_com_slot(job_id)
                if job_dir is not None:
                    release_job_lease(job_dir)

    def resume_job(
        self,
        job_id: str,
        *,
        max_iterations: int | None = None,
        mode: str | None = None,
        target_rl_db: float | None = None,
        worker_factory: Callable[[Path], AedtWorkerProtocol] | None = None,
    ) -> dict[str, Any]:
        """Warm-start a new Auto-ASM job directly from a prior job's best converged design."""
        clean_id = self._validate_job_id(job_id)
        prev_state = self.get_job(clean_id)
        if prev_state.get("status") in ("starting", "running", "verifying_full"):
            raise ValueError(f"任务 {clean_id} 仍在运行中，请先停止或等待其结束后再断点续跑。")
        req_file = self.exports_root / clean_id / "auto_asm_request.json"
        if not req_file.is_file():
            raise ValueError(
                f"任务 {clean_id} 缺少 auto_asm_request.json（可能由旧版本生成），无法自动热启动续跑。"
            )
        prev_req = json.loads(req_file.read_text(encoding="utf-8"))
        warm_payload = dict(prev_req["payload"])
        best_design = prev_state.get("best_design") or {}
        if best_design:
            if best_design.get("rod_lengths_mm"):
                warm_payload["rod_lengths_mm"] = list(best_design["rod_lengths_mm"])
            if best_design.get("screw_depths_mm"):
                warm_payload["tuning_screw_depths_mm"] = list(best_design["screw_depths_mm"])
            if best_design.get("iris_widths_mm"):
                warm_payload["iris_widths_mm"] = list(best_design["iris_widths_mm"])
            if best_design.get("post_spacings_mm"):
                warm_payload["post_spacings_mm"] = list(best_design["post_spacings_mm"])
                warm_payload["channel_mode"] = "open_channel"
            if best_design.get("iris_screw_depths_mm"):
                warm_payload["iris_screw_depths_mm"] = list(best_design["iris_screw_depths_mm"])
            if best_design.get("tap_heights_mm"):
                warm_payload["tap_heights_mm"] = list(best_design["tap_heights_mm"])
            if best_design.get("tuning_screw_diameters_mm"):
                warm_payload["tuning_screw_diameters_mm"] = list(best_design["tuning_screw_diameters_mm"])
            if best_design.get("iris_screw_diameters_mm"):
                warm_payload["iris_screw_diameters_mm"] = list(best_design["iris_screw_diameters_mm"])
            if best_design.get("cross_probe_pens_mm"):
                warm_payload["cross_probe_pens_mm"] = [
                    [int(k.split("-")[0]) - 1, int(k.split("-")[1]) - 1, float(v)]
                    for k, v in best_design["cross_probe_pens_mm"].items()
                ]
            if best_design.get("cross_widths_mm"):
                warm_payload["cross_iris"] = [
                    [int(k.split("-")[0]) - 1, int(k.split("-")[1]) - 1, float(v)]
                    for k, v in best_design["cross_widths_mm"].items()
                ]

        eff_mode = str(mode or prev_req.get("mode") or "design_screwless")
        eff_iters = int(max_iterations if max_iterations is not None else prev_req.get("max_iterations", 6))
        eff_rl = float(target_rl_db if target_rl_db is not None else prev_req.get("target_rl_db", 20.0))
        # Preserve exact Stage-2 per-iris escalated coupling screw indices & depths (never clobber screwless windows)
        orig_nom_isc = float(prev_req.get("nominal_iris_screw_depth_mm", 0.0))
        warm_isc = [float(v) for v in (warm_payload.get("iris_screw_depths_mm") or [])]
        saved_esc = {int(i) for i in (prev_state.get("escalated_iris_indices") or [])}
        if not saved_esc and eff_mode == "design_screwless":
            saved_esc = {
                idx for idx, depth in enumerate(warm_isc) if depth > max(0.05, orig_nom_isc + 1e-3)
            }
        return self.start_job(
            payload=warm_payload,
            target_matrix=np.asarray(prev_req["target_matrix"], dtype=np.float64),
            topology=str(prev_req.get("topology", "inline")),
            center_freq_mhz=float(prev_req["center_freq_mhz"]),
            bandwidth_mhz=float(prev_req["bandwidth_mhz"]),
            mode=eff_mode,
            target_rl_db=eff_rl,
            max_iterations=eff_iters,
            half_symmetry=bool(prev_req.get("half_symmetry", True)),
            symmetry_mode=str(prev_req.get("symmetry_mode", "auto")),
            include_iris_heights=bool(prev_req.get("include_iris_heights", False)),
            coarse_to_fine=bool(prev_req.get("coarse_to_fine", True)),
            verify_full_model=bool(prev_req.get("verify_full_model", True)),
            fixed_screw_depth_mm=float(prev_req.get("fixed_screw_depth_mm", 0.5)),
            nominal_iris_screw_depth_mm=orig_nom_isc,
            auto_escalate_coupling_screws=bool(prev_req.get("auto_escalate_coupling_screws", True)),
            show_gui=bool(prev_req.get("show_gui", False)),
            auto_screw_sizing=bool(prev_req.get("auto_screw_sizing", False)),
            aedt_version=prev_req.get("aedt_version"),
            aedt_exe_path=prev_req.get("aedt_exe_path"),
            worker_factory=worker_factory,
            resumed_from=clean_id,
            escalated_iris_indices=saved_esc or None,
            preserve_screw_depths=bool(best_design),
            auto_writeback_project_id=prev_req.get("auto_writeback_project_id"),
            use_adjoint_derivatives=bool(prev_req.get("use_adjoint_derivatives", False)),
            enable_margin_barrier=bool(prev_req.get("enable_margin_barrier", True)),
            enable_design_centering=bool(prev_req.get("enable_design_centering", False)),
            cnc_tolerance_mm=float(prev_req.get("cnc_tolerance_mm", 0.02)),
        )

    def build_report(self, job_id: str) -> dict[str, Any]:
        """Generate self-contained offline Markdown + printable HTML verification report."""
        clean_id = self._validate_job_id(job_id)
        st = self.get_job(clean_id)
        req_file = self.exports_root / clean_id / "auto_asm_request.json"
        req_meta = json.loads(req_file.read_text(encoding="utf-8")) if req_file.is_file() else {}
        history = list(st.get("history") or [])
        best_iter = st.get("best_iter")
        best_rec = next((h for h in history if h.get("iter") == best_iter), history[-1] if history else None)
        init_rec = history[0] if history else None
        full_ver = st.get("full_verify_result") or None
        f0 = req_meta.get("center_freq_mhz")
        bw = req_meta.get("bandwidth_mhz")
        topo = req_meta.get("topology", "coaxial_cavity")

        # Build inline SVG S11/S21 chart from full_verify_result (or its .s2p on disk) else best_rec
        use_full_plot = bool(full_ver and full_ver.get("s11_db") and full_ver.get("s21_db"))
        if (not use_full_plot) and full_ver and full_ver.get("s2p_path"):
            v_s2p_p = Path(str(full_ver["s2p_path"]))
            if v_s2p_p.is_file() and f0 and bw:
                try:
                    full_ver = {
                        **full_ver,
                        **_evaluate_s2p_metrics(
                            v_s2p_p.read_text(encoding="utf-8", errors="ignore"),
                            float(f0),
                            float(bw),
                        ),
                    }
                    use_full_plot = True
                except Exception:
                    pass
        plot_src = full_ver if use_full_plot else best_rec
        plot_source_label = (
            f"全模型无对称面终检 ({full_ver.get('design_name', '_Verified_Full')})"
            if use_full_plot and full_ver
            else f"{'半模型' if st.get('half_symmetry') else '全模型'}历史最优迭代 (iter_{best_iter})"
        )
        freq_arr = (full_ver.get("freq_mhz") if use_full_plot and full_ver else st.get("freq_mhz")) or []
        svg_chart = ""
        if plot_src and freq_arr and plot_src.get("s11_db") and plot_src.get("s21_db"):
            n_pts = min(len(freq_arr), len(plot_src["s11_db"]), len(plot_src["s21_db"]))
            if n_pts >= 2:
                W, H, PL, PR, PT, PB = 760, 280, 52, 20, 20, 34
                f_min, f_max = float(freq_arr[0]), float(freq_arr[n_pts - 1])
                f_span = max(1e-3, f_max - f_min)
                y_min, y_max = -80.0, 0.0

                def _xy(fv: float, dbv: float) -> str:
                    x = PL + (fv - f_min) / f_span * (W - PL - PR)
                    y_clamped = max(y_min, min(y_max, dbv))
                    y = PT + (y_max - y_clamped) / (y_max - y_min) * (H - PT - PB)
                    return f"{x:.1f},{y:.1f}"

                pts_s11 = " ".join(_xy(float(freq_arr[i]), float(plot_src["s11_db"][i])) for i in range(n_pts))
                pts_s21 = " ".join(_xy(float(freq_arr[i]), float(plot_src["s21_db"][i])) for i in range(n_pts))
                pb_rect = ""
                if f0 and bw:
                    x1 = PL + max(0.0, (float(f0) - 0.5 * float(bw) - f_min) / f_span) * (W - PL - PR)
                    x2 = PL + min(1.0, (float(f0) + 0.5 * float(bw) - f_min) / f_span) * (W - PL - PR)
                    pb_rect = f'<rect x="{x1:.1f}" y="{PT}" width="{max(1.0, x2 - x1):.1f}" height="{H - PT - PB}" fill="#0ea5e9" fill-opacity="0.10" />'
                grid_lines = []
                for db_tick in (0, -10, -20, -40, -60, -80):
                    gy = PT + (y_max - db_tick) / (y_max - y_min) * (H - PT - PB)
                    grid_lines.append(
                        f'<line x1="{PL}" y1="{gy:.1f}" x2="{W - PR}" y2="{gy:.1f}" stroke="#cbd5e1" stroke-dasharray="3,3" stroke-width="0.8"/>'
                        f'<text x="{PL - 6}" y="{gy + 3:.1f}" text-anchor="end" font-size="10" fill="#475569">{db_tick}</text>'
                    )
                svg_chart = (
                    f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:760px;background:#fff;border:1px solid #e2e8f0;border-radius:8px">'
                    + pb_rect
                    + "".join(grid_lines)
                    + f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{pts_s21}"/>'
                    + f'<polyline fill="none" stroke="#dc2626" stroke-width="1.8" points="{pts_s11}"/>'
                    + f'<text x="{PL}" y="{H - 10}" font-size="10" fill="#334155">{f_min:.1f} MHz</text>'
                    + f'<text x="{W - PR}" y="{H - 10}" text-anchor="end" font-size="10" fill="#334155">{f_max:.1f} MHz</text>'
                    + f'<text x="{W - PR - 140}" y="{PT + 14}" font-size="11" fill="#2563eb">━ S21 (dB)</text>'
                    + f'<text x="{W - PR - 65}" y="{PT + 14}" font-size="11" fill="#dc2626">━ S11 (dB)</text>'
                    + "</svg>"
                )

        # Initial vs Best parameter diff rows
        diff_rows: list[tuple[str, str, str]] = []
        init_d = (init_rec or {}).get("design") or {}
        best_d = st.get("best_design") or {}
        for key, label in (
            ("rod_lengths_mm", "谐振杆长 (mm)"),
            ("post_spacings_mm", "贯通槽道杆中心距 (mm)"),
            ("iris_widths_mm", "主耦合窗宽 (mm)"),
            ("iris_screw_depths_mm", "耦合螺钉深度 (mm)"),
            ("screw_depths_mm", "调谐螺钉深度 (mm)"),
            ("tap_heights_mm", "抽头高度 (mm)"),
            ("tuning_screw_diameters_mm", "调谐螺钉规格 (mm)"),
            ("iris_screw_diameters_mm", "耦合螺钉规格 (mm)"),
            ("cross_probe_pens_mm", "跨耦合探针伸入 (mm)"),
            ("cross_widths_mm", "感性跨耦合窗宽 (mm)"),
        ):
            if key in best_d or key in init_d:
                diff_rows.append((label, str(init_d.get(key, "-")), str(best_d.get(key, "-"))))

        sym_label_md = (
            "Y=0 纵向磁壁半模型"
            if st.get("symmetry_mode") == "longitudinal_h"
            else ("Even/Odd 半模型" if st.get("half_symmetry") else "全模型")
        )
        verdict = "PASS（达标收敛）" if st.get("converged") else f"{st.get('status')}（历史最优 RL={st.get('best_rl_db')} dB）"
        md_lines = [
            f"# Ansys HFSS Auto-ASM 仿真验收报告 — `{clean_id}`",
            "",
            f"- **验收结论**: `{verdict}`",
            f"- **滤波器指标**: `f0 = {f0 or '-'} MHz`, `BW = {bw or '-'} MHz`, 目标回波 `RL ≥ {st.get('target_rl_db')} dB`, 拓扑 `{topo}`",
            f"- **运行模式**: `{st.get('mode')}` | 对称加速: `{sym_label_md}`"
            + (f" | 续跑来源: `{st.get('resumed_from')}`" if st.get("resumed_from") else ""),
            f"- **最优迭代**: `iter_{best_iter}` | `RL = {st.get('best_rl_db')} dB` | `‖Δx_c‖ = {st.get('best_err_norm')}`",
            f"- **AEDT 工程路径**: `{st.get('project_path') or '-'}`",
        ]
        if full_ver:
            md_lines.append(
                f"- **全模型终检 (`_Verified_Full`)**: `RL = {full_ver.get('pb_rl_db')} dB`, "
                f"`IL_mid = {full_ver.get('pb_il_mid_db')} dB`, `f_mid = {full_ver.get('f_mid_mhz')} MHz`, `BW3 = {full_ver.get('bw3_mhz')} MHz`"
            )
        if st.get("diagnostics_warnings"):
            md_lines.append("")
            md_lines.append("## 工程诊断告警")
            for w_msg in st["diagnostics_warnings"]:
                md_lines.append(f"- ⚠️ {w_msg}")

        md_lines += [
            "",
            "## 初始 vs 收敛物理尺寸对比",
            "| 参数项 | 初始值 | 收敛最优值 |",
            "|:---|:---|:---|",
        ]
        for lbl, v0, v1 in diff_rows:
            md_lines.append(f"| {lbl} | `{v0}` | `{v1}` |")

        md_lines += [
            "",
            "## 迭代收敛轨迹",
            "| 轮次 | 阶段 | 网格 | f_mid (MHz) | BW3 (MHz) | RL (dB) | IL (dB) | ‖Δx_c‖ | CME RMSE | 耗时 (s) |",
            "|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for h in history:
            md_lines.append(
                f"| {h.get('iter')} | S{h.get('asm_stage', 1)} | {h.get('mesh_stage', '-')} | "
                f"{h.get('f_mid_mhz', '-')} | {h.get('bw3_mhz', '-')} | {h.get('pb_rl_db', '-')} | "
                f"{h.get('pb_il_mid_db', '-')} | {h.get('err_norm', '-')} | {h.get('cme_rmse', '-')} | {h.get('elapsed_s', '-')} |"
            )

        md_text = "\n".join(md_lines) + "\n"

        # Printable standalone offline HTML
        esc = html.escape
        diff_tr = "".join(
            f"<tr><td>{esc(lbl)}</td><td><code>{esc(v0)}</code></td><td><code>{esc(v1)}</code></td></tr>"
            for lbl, v0, v1 in diff_rows
        )
        hist_tr = "".join(
            f"<tr><td>{esc(str(h.get('iter')))}</td><td>S{esc(str(h.get('asm_stage', 1)))}</td>"
            f"<td>{esc(str(h.get('mesh_stage', '-')))}</td><td>{esc(str(h.get('f_mid_mhz', '-')))}</td>"
            f"<td>{esc(str(h.get('bw3_mhz', '-')))}</td><td><b>{esc(str(h.get('pb_rl_db', '-')))}</b></td>"
            f"<td>{esc(str(h.get('pb_il_mid_db', '-')))}</td><td>{esc(str(h.get('err_norm', '-')))}</td>"
            f"<td>{esc(str(h.get('cme_rmse', '-')))}</td><td>{esc(str(h.get('elapsed_s', '-')))}</td></tr>"
            for h in history
        )
        warn_html = (
            "<div class='warn'><b>工程诊断告警</b><ul>"
            + "".join(f"<li>{esc(str(w))}</li>" for w in st.get("diagnostics_warnings") or [])
            + "</ul></div>"
            if st.get("diagnostics_warnings")
            else ""
        )
        full_html_card = (
            f"<div class='card'><b>全模型无对称面终检 (_Verified_Full)</b>：RL = <b>{esc(str(full_ver.get('pb_rl_db')))} dB</b>，"
            f"IL(f0) = <b>{esc(str(full_ver.get('pb_il_mid_db')))} dB</b>，f_mid = {esc(str(full_ver.get('f_mid_mhz')))} MHz，"
            f"BW3 = {esc(str(full_ver.get('bw3_mhz')))} MHz</div>"
            if full_ver
            else ""
        )
        html_text = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>HFSS Auto-ASM 验收报告 - {esc(clean_id)}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif;max-width:920px;margin:24px auto;padding:0 18px;color:#0f172a;background:#f8fafc}}
h1{{font-size:20px;margin:0 0 8px}} h2{{font-size:15px;margin:20px 0 8px;border-bottom:1px solid #e2e8f0;padding-bottom:4px}}
.meta{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 0}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px 12px;font-size:13px}}
.warn{{background:#fffbeb;border:1px solid #f59e0b;border-radius:8px;padding:10px 14px;margin:12px 0;font-size:13px;color:#92400e}}
table{{width:100%;border-collapse:collapse;background:#fff;font-size:12px;margin:8px 0}}
th,td{{border:1px solid #e2e8f0;padding:6px 8px;text-align:left}} th{{background:#f1f5f9}}
code{{font-family:Consolas,monospace;font-size:11px;background:#f1f5f9;padding:1px 4px;border-radius:4px}}
</style></head><body>
<h1>Ansys HFSS Auto-ASM 全波仿真验收报告</h1>
<div style="font-size:12px;color:#64748b">Job ID: {esc(clean_id)} · 模式: {esc(str(st.get('mode')))} · 结论: <b>{esc(verdict)}</b></div>
<div class="meta">
  <div class="card">目标指标<br><b>{esc(str(f0 or '-'))} MHz / BW {esc(str(bw or '-'))} MHz / RL ≥ {esc(str(st.get('target_rl_db')))} dB</b></div>
  <div class="card">历史最优 (iter_{esc(str(best_iter))})<br><b>RL = {esc(str(st.get('best_rl_db')))} dB · ‖Δx_c‖ = {esc(str(st.get('best_err_norm')))}</b></div>
  <div class="card">求解架构<br><b>{esc(sym_label_md)} · {esc(str(topo))}</b></div>
</div>
{full_html_card}{warn_html}
<h2>S11 / S21 全波响应曲线 <span style="font-size:12px;font-weight:normal;color:#64748b">（数据源：{esc(plot_source_label)}）</span></h2>
{svg_chart or '<p style="font-size:12px;color:#64748b">暂无曲线数据。</p>'}
<h2>初始 vs 收敛物理尺寸对比</h2>
<table><thead><tr><th>参数项</th><th>初始值</th><th>收敛最优值</th></tr></thead><tbody>{diff_tr}</tbody></table>
<h2>迭代收敛轨迹</h2>
<table><thead><tr><th>轮次</th><th>阶段</th><th>网格</th><th>f_mid</th><th>BW3</th><th>RL (dB)</th><th>IL (dB)</th><th>‖Δx_c‖</th><th>RMSE</th><th>耗时(s)</th></tr></thead><tbody>{hist_tr}</tbody></table>
</body></html>"""

        return {
            "job_id": clean_id,
            "filename_md": f"{clean_id}_report.md",
            "filename_html": f"{clean_id}_report.html",
            "markdown": md_text,
            "html": html_text,
        }


auto_asm_manager = HfssAutoAsmManager()
