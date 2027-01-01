"""Solver-Agnostic External-EM / openEMS / Palace Interactive Space Mapping (ASM) Session.

Closes the Stage 2 -> Stage 3 -> Stage 2 optimization loop for ANY external EM solver
(openEMS, AWS Palace, CST Studio, ADS Momentum, Sonnet, manual/remote HFSS, or VNA):
  * Works cross-platform (Windows / macOS / Linux) with zero Ansys COM dependency.
  * Supports ``coaxial_cavity``, ``siw_cavity``, ``waveguide_iris``, and microstrip BPF families.
  * Maintains per-session Schubert Sparse Broyden Jacobian ``B``, adaptive Trust-Region LM
    state, margin-barrier mechanical bounds, iteration history, and arbitrary rollback.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.core.asm_math import (
    TrustRegionState,
    build_coax_interaction_mask,
    build_coax_physics_jacobian,
    compute_default_safety_margins,
    extract_asm_coupling_matrix_adaptive,
    solve_margin_barrier_lm_step,
    update_sparse_scaled_broyden,
    update_trust_region_state,
)
from app.core.matrix import CouplingMatrix
from app.runtime_paths import get_exports_dir
from app.services.planar_asm import (
    PLANAR_SIW_KINDS,
    PlanarAsmVarSpec,
    apply_planar_asm_vector,
    build_initial_jacobian,
    build_planar_asm_var_plan,
    build_planar_interaction_mask,
    extract_coarse_target_vector,
    is_matrix_symmetric,
)
from app.services.planar_trim_tuner import (
    _synthesize_canonical_planar_payload,
    _validate_base_payload,
)
from app.services.touchstone import parse_touchstone_s2p_string

_IDLE_TTL_S = 1800.0
_MAX_SESSIONS = 32
_MAX_HISTORY = 60
_MAX_SNAPSHOTS = 60
_MAX_CHECKPOINTS = 64
_CHECKPOINT_TTL_S = 14 * 86400.0
_CHECKPOINT_TMP_MAX_AGE_S = 300.0
_LOG = logging.getLogger("rf_filter.external_asm_session")
_SUPPORTED_BPF_KINDS = frozenset({"coaxial_cavity"}) | (
    PLANAR_SIW_KINDS - frozenset({"microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc"})
)


def _snap_val(v: float, grid: float) -> float:
    if grid <= 0.0:
        return round(float(v), 4)
    return round(round(float(v) / grid) * grid, 4)


def _parse_cross_triplet_map(raw: Any, n: int) -> dict[tuple[int, int], float]:
    """Parse canonical 0-based [(i, j, val), ...] or legacy {'1-4': val} dict into 1-based {(r_i, r_j): val}."""
    parsed: dict[tuple[int, int], float] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(val) or val <= 0.0:
                continue
            parts = str(k).replace("_", "-").split("-")
            if len(parts) == 2:
                try:
                    a, b = int(parts[0]), int(parts[1])
                except ValueError:
                    continue
                if 1 <= a <= n and 1 <= b <= n and a != b:
                    parsed[(min(a, b), max(a, b))] = val
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                try:
                    ci, cj, val = int(item[0]), int(item[1]), float(item[2])
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(val) or val <= 0.0:
                    continue
                # coax_params stores 0-based resonator indices [0..n-1]
                r_i, r_j = ci + 1, cj + 1
                if 1 <= r_i <= n and 1 <= r_j <= n and r_i != r_j:
                    parsed[(min(r_i, r_j), max(r_i, r_j))] = val
    return parsed


def _merge_cross_triplets(existing_raw: Any, updates_1based: dict[tuple[int, int], float], n: int) -> list[list[Any]]:
    """Merge 1-based {(r_i, r_j): val} updates into canonical 0-based [[ci, cj, val], ...] list for CoaxialCavityParams."""
    merged = _parse_cross_triplet_map(existing_raw, n)
    for (r_i, r_j), val in updates_1based.items():
        if 1 <= r_i <= n and 1 <= r_j <= n and r_i != r_j:
            merged[(min(r_i, r_j), max(r_i, r_j))] = round(float(val), 4)
    return [[r_i - 1, r_j - 1, round(val, 4)] for (r_i, r_j), val in sorted(merged.items())]


def _build_coax_var_plan(
    payload: dict[str, Any],
    cm_mat: np.ndarray,
    *,
    symmetric: bool,
    mode: str = "design_screwless",
) -> tuple[list[PlanarAsmVarSpec], dict[str, Any]]:
    """Construct a clean coaxial physical variable plan + normalized payload for external ASM."""
    n = cm_mat.shape[0] - 2
    out = copy.deepcopy(payload)
    out["filter_kind"] = "coaxial_cavity"
    out["order"] = n
    cav_w = float(out.get("cavity_width_mm") or 24.0)
    cav_h = float(out.get("cavity_height_mm") or 26.0)
    rod_d = float(out.get("rod_diameter_mm") or 8.0)
    post_style = str(out.get("post_style") or "straight_rod").strip().lower()
    raw_cmode = str(out.get("channel_mode") or "").strip().lower()
    # Mirror model_factory.py / coax_params.py: infer open_channel when post_spacings_mm is explicitly provided
    has_post_spacings = isinstance(out.get("post_spacings_mm"), (list, tuple)) and len(out["post_spacings_mm"]) > 0
    is_open = (raw_cmode == "open_channel") or (raw_cmode == "" and has_post_spacings)
    out["channel_mode"] = "open_channel" if is_open else "iris_septum"
    use_sym = bool(symmetric and is_matrix_symmetric(cm_mat))

    rods = [float(v) for v in (out.get("rod_lengths_mm") or [0.78 * cav_h] * n)]
    if len(rods) != n:
        rods = [rods[0] if rods else 0.78 * cav_h] * n
    out["rod_lengths_mm"] = rods

    raw_screws = out.get("tuning_screw_depths_mm")
    default_screw = float(out.get("tuning_screw_depth_mm") or 0.0)
    screws = [float(v) for v in raw_screws] if isinstance(raw_screws, (list, tuple)) and len(raw_screws) == n else [default_screw] * n
    out["tuning_screw_depths_mm"] = screws

    td_active = bool(out.get("top_diel_enabled", False)) and float(out.get("top_diel_thickness_mm") or 0.0) > 0.0
    td_t = float(out.get("top_diel_thickness_mm") or 0.0) if td_active else 0.0
    td_min_air = 0.08 if cav_h < 5.0 else 0.12

    seq_key = "post_spacings_mm" if is_open else "iris_widths_mm"
    default_seq = 0.9 * cav_w if is_open else 0.45 * cav_w
    seq_vals = [float(v) for v in (out.get(seq_key) or [default_seq] * max(0, n - 1))]
    if len(seq_vals) != max(0, n - 1):
        seq_vals = [seq_vals[0] if seq_vals else default_seq] * max(0, n - 1)
    out[seq_key] = seq_vals

    taps = [float(v) for v in (out.get("tap_heights_mm") or [0.35 * rods[0], 0.35 * rods[-1]])]
    if len(taps) != 2:
        taps = [taps[0] if taps else 0.35 * rods[0], taps[0] if taps else 0.35 * rods[-1]]
    out["tap_heights_mm"] = taps

    plan: list[PlanarAsmVarSpec] = []
    n_ru = (n + 1) // 2 if use_sym else n
    is_mmw = cav_w < 5.0 or cav_h < 5.0

    if str(mode or "design_screwless").strip().lower() == "screw_tune":
        sd_lo = 0.02 if is_mmw else 0.05
        sd_clr = 0.15 if is_mmw else 0.35
        for i in range(n_ru):
            m_i = n - 1 - i
            idxs = (i, m_i) if (use_sym and m_i != i) else (i,)
            s0 = screws[i]
            max_sd_i = min(cav_h - rods[k] - (td_t if td_active else 0.0) - sd_clr for k in idxs)
            hi_sd = max(sd_lo + 0.05, max_sd_i)
            s_init = float(np.clip(s0, sd_lo, hi_sd))
            plan.append(
                PlanarAsmVarSpec(
                    name=f"screw_depth_{i + 1}",
                    kind="screw",
                    indices=idxs,
                    init_val=s_init,
                    lo=sd_lo,
                    hi=hi_sd,
                    max_step=min(0.8, max(0.05, 0.25 * hi_sd)),
                    cm_pairs=tuple((k + 1, k + 1) for k in idxs),
                    expected_sign=+1.0,
                )
            )
        if not is_open:
            raw_isc = out.get("iris_screw_depths_mm")
            def_isc = float(out.get("iris_coupling_screw_depth_mm") or 0.0)
            iris_sc = [float(v) for v in raw_isc] if isinstance(raw_isc, (list, tuple)) and len(raw_isc) == max(0, n - 1) else [def_isc] * max(0, n - 1)
            out["iris_screw_depths_mm"] = iris_sc
            max_isc = max(0.25, cav_h - (0.25 if is_mmw else 1.5))
            n_seq = max(0, n - 1)
            n_su = (n_seq + 1) // 2 if use_sym else n_seq
            for i in range(n_su):
                if abs(float(cm_mat[i + 1, i + 2])) <= 1e-6:
                    continue
                m_i = n_seq - 1 - i
                idxs = (i, m_i) if (use_sym and m_i != i) else (i,)
                v0 = float(np.clip(iris_sc[i], sd_lo, max_isc))
                pair = (i + 1, i + 2)
                m_pair = (n - 1 - i, n - i)
                cm_pairs = (pair, m_pair) if (use_sym and m_pair != pair) else (pair,)
                plan.append(
                    PlanarAsmVarSpec(
                        name=f"iris_screw_{i + 1}_{i + 2}",
                        kind="iris_screw",
                        indices=idxs,
                        init_val=v0,
                        lo=sd_lo,
                        hi=max_isc,
                        max_step=min(1.0, max(0.06, 0.25 * max_isc)),
                        cm_pairs=cm_pairs,
                        expected_sign=+1.0,
                    )
                )
        return plan, out

    rod_clr = 0.15 if is_mmw else 0.55
    for i in range(n_ru):
        m_i = n - 1 - i
        idxs = (i, m_i) if (use_sym and m_i != i) else (i,)
        r0 = rods[i]
        # Respect BOTH tuning screw depth and top dielectric thickness so output payloads never crash CAD validation
        max_screw_i = max(screws[k] for k in idxs)
        screw_lim = cav_h - max_screw_i - rod_clr
        td_lim = (cav_h - td_t - max(td_min_air, max_screw_i + rod_clr if max_screw_i > 0.005 else td_min_air)) if td_active else screw_lim
        safe_rod_hi = max(0.4, min(screw_lim, td_lim))
        lo_r = min(r0, max(0.4, 0.65 * r0))
        hi_r = max(lo_r + 0.05, min(safe_rod_hi, max(r0, 1.25 * r0)))
        r_init = float(np.clip(r0, lo_r, hi_r))
        plan.append(
            PlanarAsmVarSpec(
                name=f"rod_L{i + 1}",
                kind="rod",
                indices=idxs,
                init_val=r_init,
                lo=lo_r,
                hi=hi_r,
                max_step=max(0.06, 0.06 * r_init),
                cm_pairs=tuple((k + 1, k + 1) for k in idxs),
                expected_sign=+1.0,
            )
        )

    hat_d = float(out.get("top_hat_diameter_mm") or 0.0)
    eff_post_span = max(rod_d, hat_d) if (hat_d > 0.0 and post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir")) else rod_d

    n_seq = max(0, n - 1)
    n_su = (n_seq + 1) // 2 if use_sym else n_seq
    for i in range(n_su):
        if abs(float(cm_mat[i + 1, i + 2])) <= 1e-6:
            continue
        m_i = n_seq - 1 - i
        idxs = (i, m_i) if (use_sym and m_i != i) else (i,)
        v0 = seq_vals[i]
        pair = (i + 1, i + 2)
        m_pair = (n - 1 - i, n - i)
        cm_pairs = (pair, m_pair) if (use_sym and m_pair != pair) else (pair,)
        if is_open:
            lo_s = min(v0, max(eff_post_span + 0.35, 0.65 * v0))
            hi_s = max(v0, min(2.4 * cav_w, 1.55 * v0))
            plan.append(
                PlanarAsmVarSpec(
                    name=f"pitch_{i + 1}_{i + 2}",
                    kind="pitch",
                    indices=idxs,
                    init_val=v0,
                    lo=lo_s,
                    hi=hi_s,
                    max_step=max(0.06, 0.10 * v0),
                    cm_pairs=cm_pairs,
                    expected_sign=-1.0,
                )
            )
        else:
            lo_w = min(v0, max(0.35, 0.15 * cav_w))
            hi_w = max(v0, min(cav_w * 0.94, 1.50 * v0))
            plan.append(
                PlanarAsmVarSpec(
                    name=f"iris_w_{i + 1}_{i + 2}",
                    kind="iris_w",
                    indices=idxs,
                    init_val=v0,
                    lo=lo_w,
                    hi=hi_w,
                    max_step=max(0.08, 0.12 * v0),
                    cm_pairs=cm_pairs,
                    expected_sign=+1.0,
                )
            )

    # Cross-coupling variables for CQ / CT / Box / Cul-de-Sac (|j - i| >= 2 non-zero entries)
    raw_cross_pens = _parse_cross_triplet_map(out.get("cross_probe_pens_mm"), n)
    raw_cross_w = _parse_cross_triplet_map(out.get("cross_iris"), n)
    if not raw_cross_w:
        raw_cross_w = _parse_cross_triplet_map(out.get("cross_iris_widths_mm"), n)
    neg_pairs_raw = out.get("negative_cross_pairs") or []
    neg_pairs_set: set[tuple[int, int]] = set()
    for np_item in neg_pairs_raw:
        if isinstance(np_item, (list, tuple)) and len(np_item) == 2:
            a, b = int(np_item[0]), int(np_item[1])
            neg_pairs_set.add((min(a, b), max(a, b)))
    max_safe_pen = max(0.35, 0.5 * cav_w - 0.5 * eff_post_span - 0.20)
    seen_cross: set[tuple[int, int]] = set()
    for r_i in range(1, n + 1):
        for r_j in range(r_i + 2, n + 1):
            m_ij = float(cm_mat[r_i, r_j])
            if abs(m_ij) <= 1e-5:
                continue
            key_pair = (r_i, r_j)
            mirror_pair = (n + 1 - r_j, n + 1 - r_i)
            canon = min(key_pair, mirror_pair) if use_sym else key_pair
            if canon in seen_cross:
                continue
            seen_cross.add(canon)
            cm_pairs_c = (key_pair, mirror_pair) if (use_sym and mirror_pair != key_pair) else (key_pair,)
            is_neg_cc = (m_ij < 0.0) or ((r_i - 1, r_j - 1) in neg_pairs_set) or ((r_i, r_j) in neg_pairs_set)
            if is_neg_cc:
                p0 = float(
                    raw_cross_pens.get(key_pair)
                    or out.get("cross_probe_pen_mm")
                    or max(0.8, min(0.30 * cav_w, max_safe_pen, 3.5))
                )
                lo_p = min(p0, max(0.25, 0.25 * p0))
                hi_p = max(p0, min(max_safe_pen, 2.2 * p0))
                plan.append(
                    PlanarAsmVarSpec(
                        name=f"cross_pen_{r_i}_{r_j}",
                        kind="cross_pen",
                        indices=(r_i - 1, r_j - 1),
                        init_val=p0,
                        lo=lo_p,
                        hi=hi_p,
                        max_step=max(0.06, 0.15 * p0),
                        cm_pairs=cm_pairs_c,
                        expected_sign=+1.0,
                    )
                )
            else:
                w0 = float(
                    raw_cross_w.get(key_pair)
                    or max(1.0, min(0.40 * cav_w, 0.35 * cav_w * min(1.5, abs(m_ij))))
                )
                lo_cw = min(w0, max(0.35, 0.15 * cav_w))
                hi_cw = max(w0, min(cav_w * 0.92, 1.8 * w0))
                plan.append(
                    PlanarAsmVarSpec(
                        name=f"cross_w_{r_i}_{r_j}",
                        kind="cross_w",
                        indices=(r_i - 1, r_j - 1),
                        init_val=w0,
                        lo=lo_cw,
                        hi=hi_cw,
                        max_step=max(0.08, 0.15 * w0),
                        cm_pairs=cm_pairs_c,
                        expected_sign=+1.0,
                    )
                )

    tap_margin = max(0.15, min(0.8, 0.10 * cav_h))
    if use_sym:
        t0 = 0.5 * (taps[0] + taps[1])
        plan.append(
            PlanarAsmVarSpec(
                name="tap_h",
                kind="tap",
                indices=(0, 1),
                init_val=t0,
                lo=min(t0, max(0.25, 0.35 * t0)),
                hi=max(t0, min(rods[0] - tap_margin, 1.85 * t0)),
                max_step=max(0.08, 0.12 * t0),
                cm_pairs=((0, 1), (n, n + 1)),
                expected_sign=+1.0,
            )
        )
    else:
        for side, name, pair in ((0, "tap_h_in", (0, 1)), (1, "tap_h_out", (n, n + 1))):
            t0 = taps[side]
            rod_end = rods[0] if side == 0 else rods[-1]
            plan.append(
                PlanarAsmVarSpec(
                    name=name,
                    kind="tap",
                    indices=(side,),
                    init_val=t0,
                    lo=min(t0, max(0.25, 0.35 * t0)),
                    hi=max(t0, min(rod_end - tap_margin, 1.85 * t0)),
                    max_step=max(0.08, 0.12 * t0),
                    cm_pairs=(pair,),
                    expected_sign=+1.0,
                )
            )
    return plan, out


def _apply_coax_vector(
    base_payload: dict[str, Any],
    plan: list[PlanarAsmVarSpec],
    x: np.ndarray,
    *,
    snap_grid_mm: float,
) -> tuple[dict[str, Any], dict[str, float]]:
    out = copy.deepcopy(base_payload)
    rods = [float(v) for v in (out.get("rod_lengths_mm") or [])]
    screws = [float(v) for v in (out.get("tuning_screw_depths_mm") or [])]
    iris_screws = [float(v) for v in (out.get("iris_screw_depths_mm") or [])]
    is_open = str(out.get("channel_mode") or "iris_septum").strip().lower() == "open_channel"
    seq_key = "post_spacings_mm" if is_open else "iris_widths_mm"
    seqs = [float(v) for v in (out.get(seq_key) or [])]
    taps = [float(v) for v in (out.get("tap_heights_mm") or [4.0, 4.0])]
    n_order = max(len(rods), int(out.get("order") or 0))
    cross_pens_updates: dict[tuple[int, int], float] = {}
    cross_w_updates: dict[tuple[int, int], float] = {}
    var_map: dict[str, float] = {}

    for spec, val in zip(plan, x, strict=True):
        clamped = _snap_val(float(np.clip(val, spec.lo, spec.hi)), snap_grid_mm)
        var_map[spec.name] = clamped
        if spec.kind == "rod":
            for idx in spec.indices:
                if idx < len(rods):
                    rods[idx] = clamped
        elif spec.kind == "screw":
            for idx in spec.indices:
                if idx < len(screws):
                    screws[idx] = clamped
        elif spec.kind == "iris_screw":
            for idx in spec.indices:
                if idx < len(iris_screws):
                    iris_screws[idx] = clamped
        elif spec.kind in ("iris_w", "pitch"):
            for idx in spec.indices:
                if idx < len(seqs):
                    seqs[idx] = clamped
        elif spec.kind == "cross_pen":
            for r_i, r_j in spec.cm_pairs:
                cross_pens_updates[(min(r_i, r_j), max(r_i, r_j))] = clamped
        elif spec.kind == "cross_w":
            for r_i, r_j in spec.cm_pairs:
                cross_w_updates[(min(r_i, r_j), max(r_i, r_j))] = clamped
        elif spec.kind == "tap":
            for idx in spec.indices:
                if idx < len(taps):
                    taps[idx] = clamped

    cav_h = float(out.get("cavity_height_mm") or 26.0)
    tap_margin = max(0.15, min(0.8, 0.10 * cav_h))
    if rods and len(taps) >= 2:
        taps[0] = round(min(taps[0], max(0.2, rods[0] - tap_margin)), 4)
        taps[1] = round(min(taps[1], max(0.2, rods[-1] - tap_margin)), 4)
        # Keep var_map synchronized with post-clamp tap heights so Broyden dx_prev matches simulated geometry
        for spec in plan:
            if spec.kind == "tap":
                var_map[spec.name] = taps[spec.indices[0]] if len(spec.indices) == 1 else round(0.5 * (taps[0] + taps[1]), 4)
    out["rod_lengths_mm"] = rods
    if screws:
        out["tuning_screw_depths_mm"] = screws
    if iris_screws:
        out["iris_screw_depths_mm"] = iris_screws
    out[seq_key] = seqs
    out["tap_heights_mm"] = taps
    if cross_pens_updates:
        out["cross_probe_pens_mm"] = _merge_cross_triplets(
            out.get("cross_probe_pens_mm"), cross_pens_updates, n_order
        )
    if cross_w_updates:
        out["cross_iris"] = _merge_cross_triplets(
            out.get("cross_iris"), cross_w_updates, n_order
        )
    return out, var_map


_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


def _compute_geometry_hash(vars_mm: dict[str, float]) -> str:
    canonical = json.dumps(
        {str(k): round(float(v), 4) for k, v in sorted(vars_mm.items())},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _compute_matrix_hash(matrix: Any) -> str:
    """Stable 16-hex fingerprint of the (N+2)x(N+2) target coupling matrix."""
    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError):
        return ""
    if arr.ndim != 2 or arr.size == 0:
        return ""
    rows: list[list[Any]] = []
    for row in arr.tolist():
        row_out: list[Any] = []
        for v in row:
            fv = float(v)
            if not math.isfinite(fv):
                row_out.append("nan")
            else:
                rv = round(fv, 6)
                if abs(rv) < 1e-12:
                    rv = 0.0
                row_out.append(rv)
        rows.append(row_out)
    canonical = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _compute_design_signature(
    *,
    matrix_hash: str,
    filter_kind: str,
    order: int,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    topology: str,
    target_rl_db: float,
) -> str:
    """Stable 16-hex fingerprint binding electrical/EM target parameters to the target matrix."""
    def _num(v: float) -> float:
        fv = float(v)
        if not math.isfinite(fv):
            return 0.0
        rv = round(fv, 6)
        return 0.0 if abs(rv) < 1e-12 else rv

    payload = {
        "filter_kind": str(filter_kind),
        "order": int(order),
        "center_freq_mhz": _num(center_freq_mhz),
        "bandwidth_mhz": _num(bandwidth_mhz),
        "topology": str(topology),
        "target_rl_db": _num(target_rl_db),
        "matrix_hash": str(matrix_hash),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _serialize_plan_spec(v: PlanarAsmVarSpec) -> dict[str, Any]:
    return {
        "name": v.name,
        "kind": v.kind,
        "indices": [int(i) for i in v.indices],
        "init_val": float(v.init_val),
        "lo": float(v.lo),
        "hi": float(v.hi),
        "max_step": float(v.max_step),
        "expected_sign": float(v.expected_sign),
    }


def _deserialize_plan_spec(d: dict[str, Any]) -> PlanarAsmVarSpec:
    return PlanarAsmVarSpec(
        name=str(d["name"]),
        kind=str(d["kind"]),
        indices=tuple(int(i) for i in d["indices"]),
        init_val=float(d["init_val"]),
        lo=float(d["lo"]),
        hi=float(d["hi"]),
        max_step=float(d["max_step"]),
        expected_sign=float(d["expected_sign"]),
    )


def _serialize_tr_state(tr: TrustRegionState) -> dict[str, Any]:
    return {
        "trust_radius": float(tr.trust_radius),
        "lam": float(tr.lam),
        "stagnation_count": int(tr.stagnation_count),
    }


def _deserialize_tr_state(d: dict[str, Any]) -> TrustRegionState:
    return TrustRegionState(
        trust_radius=float(d.get("trust_radius", 1.0)),
        lam=float(d.get("lam", 0.1)),
        stagnation_count=int(d.get("stagnation_count", 0)),
    )


@dataclass
class _AsmRollbackSnapshot:
    iteration: int
    x_cur: np.ndarray
    B: np.ndarray
    tr_state: TrustRegionState
    prev_x: np.ndarray | None
    prev_xc: np.ndarray | None
    payload: dict[str, Any]
    vars_mm: dict[str, float]
    passband_rl_db: float
    passband_il_db: float
    err_norm: float
    cme_rmse: float


@dataclass
class ExternalAsmSession:
    session_id: str
    filter_kind: str
    topology: str
    order: int
    center_freq_mhz: float
    bandwidth_mhz: float
    target_rl_db: float
    snap_grid_mm: float
    symmetric: bool
    cm_target: CouplingMatrix
    base_payload: dict[str, Any]
    plan: list[PlanarAsmVarSpec]
    x_c_star: np.ndarray
    x_cur: np.ndarray
    lo_vec: np.ndarray
    hi_vec: np.ndarray
    max_step_vec: np.ndarray
    margin_lo: np.ndarray
    margin_hi: np.ndarray
    B: np.ndarray
    diag_anchor: np.ndarray
    scales: np.ndarray
    sparsity_mask: np.ndarray
    tr_state: TrustRegionState
    current_payload: dict[str, Any]
    current_vars_mm: dict[str, float]
    prev_x: np.ndarray | None = None
    prev_xc: np.ndarray | None = None
    best_iter: int = 0
    best_rl_db: float = -999.0
    best_err_norm: float = float("inf")
    best_payload: dict[str, Any] = field(default_factory=dict)
    best_vars_mm: dict[str, float] = field(default_factory=dict)
    converged: bool = False
    convergence_reason: str = ""
    current_geometry_hash: str = ""
    matrix_hash: str = ""
    design_signature: str = ""
    last_s2p_sha256: str | None = None
    last_rho: float | None = None
    stepping: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)
    snapshots: list[_AsmRollbackSnapshot] = field(default_factory=list)
    iteration_count: int = 0
    checkpoint_persisted: bool = True
    checkpoint_error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.monotonic)


def _trim_history_and_snapshots(sess: ExternalAsmSession) -> None:
    """Bound in-memory history/snapshots while keeping the most recent entries."""
    if len(sess.history) > _MAX_HISTORY:
        del sess.history[:-_MAX_HISTORY]
    if len(sess.snapshots) > _MAX_SNAPSHOTS:
        del sess.snapshots[:-_MAX_SNAPSHOTS]


class ExternalAsmSessionManager:
    """Thread-safe stateful manager for interactive external-solver Space Mapping sessions."""

    def __init__(self, *, storage_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, ExternalAsmSession] = {}
        self._storage_dir_override = storage_dir

    def _checkpoints_dir(self) -> Path:
        root = self._storage_dir_override or (get_exports_dir() / "external_asm_sessions")
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _checkpoint_path(self, session_id: str) -> Path:
        if not _SESSION_ID_RE.match(session_id or ""):
            raise ValueError(f"Invalid External ASM session_id: {session_id!r}")
        return self._checkpoints_dir() / f"{session_id}.json"

    def _save_checkpoint(self, sess: ExternalAsmSession) -> bool:
        """Atomically persist full External-ASM session state so it survives app restarts.

        On OSError (disk full, permission denied, locked file) logs the failure, cleans any
        residual ``.tmp`` file, records ``checkpoint_persisted=False`` on the session state
        and returns False instead of silently swallowing the failure.
        """
        tmp: Path | None = None
        try:
            path = self._checkpoint_path(sess.session_id)
            doc = {
                "schema_version": 1,
                "session_id": sess.session_id,
                "filter_kind": sess.filter_kind,
                "topology": sess.topology,
                "order": sess.order,
                "center_freq_mhz": sess.center_freq_mhz,
                "bandwidth_mhz": sess.bandwidth_mhz,
                "target_rl_db": sess.target_rl_db,
                "matrix_hash": sess.matrix_hash,
                "design_signature": sess.design_signature,
                "snap_grid_mm": sess.snap_grid_mm,
                "symmetric": sess.symmetric,
                "cm_target_matrix": sess.cm_target.matrix.tolist(),
                "cm_target_topology": sess.cm_target.topology,
                "base_payload": sess.base_payload,
                "plan": [_serialize_plan_spec(v) for v in sess.plan],
                "x_c_star": sess.x_c_star.tolist(),
                "x_cur": sess.x_cur.tolist(),
                "lo_vec": sess.lo_vec.tolist(),
                "hi_vec": sess.hi_vec.tolist(),
                "max_step_vec": sess.max_step_vec.tolist(),
                "margin_lo": sess.margin_lo.tolist(),
                "margin_hi": sess.margin_hi.tolist(),
                "B": sess.B.tolist(),
                "diag_anchor": sess.diag_anchor.tolist(),
                "scales": sess.scales.tolist(),
                "sparsity_mask": sess.sparsity_mask.astype(int).tolist(),
                "tr_state": _serialize_tr_state(sess.tr_state),
                "current_payload": sess.current_payload,
                "current_vars_mm": sess.current_vars_mm,
                "prev_x": sess.prev_x.tolist() if sess.prev_x is not None else None,
                "prev_xc": sess.prev_xc.tolist() if sess.prev_xc is not None else None,
                "best_iter": sess.best_iter,
                "best_rl_db": sess.best_rl_db,
                "best_err_norm": sess.best_err_norm if math.isfinite(sess.best_err_norm) else None,
                "best_payload": sess.best_payload,
                "best_vars_mm": sess.best_vars_mm,
                "converged": sess.converged,
                "convergence_reason": sess.convergence_reason,
                "current_geometry_hash": sess.current_geometry_hash,
                "last_s2p_sha256": sess.last_s2p_sha256,
                "last_rho": sess.last_rho,
                "iteration_count": sess.iteration_count,
                "history": [
                    {k: v for k, v in h.items() if k not in ("freq_mhz", "s11_db", "s21_db")}
                    for h in sess.history
                ],
                "snapshots": [
                    {
                        "iteration": s.iteration,
                        "x_cur": s.x_cur.tolist(),
                        "B": s.B.tolist(),
                        "tr_state": _serialize_tr_state(s.tr_state),
                        "prev_x": s.prev_x.tolist() if s.prev_x is not None else None,
                        "prev_xc": s.prev_xc.tolist() if s.prev_xc is not None else None,
                        "payload": s.payload,
                        "vars_mm": s.vars_mm,
                        "passband_rl_db": s.passband_rl_db,
                        "passband_il_db": s.passband_il_db,
                        "err_norm": s.err_norm if math.isfinite(s.err_norm) else None,
                        "cme_rmse": s.cme_rmse if math.isfinite(s.cme_rmse) else None,
                    }
                    for s in sess.snapshots
                ],
                "created_at": sess.created_at,
                "updated_at": sess.updated_at,
            }
            tmp = path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
            tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
            sess.checkpoint_persisted = True
            sess.checkpoint_error = None
            return True
        except (OSError, TypeError, ValueError) as exc:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            sess.checkpoint_persisted = False
            sess.checkpoint_error = str(exc)
            _LOG.warning(
                "External ASM checkpoint persist failed for session %s: %s",
                sess.session_id,
                exc,
            )
            return False

    def _load_checkpoint_locked(self, session_id: str) -> ExternalAsmSession | None:
        if not _SESSION_ID_RE.match(session_id or ""):
            return None
        path = self._checkpoints_dir() / f"{session_id}.json"
        if not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            cm_target = CouplingMatrix.from_array(
                np.asarray(doc["cm_target_matrix"], dtype=np.float64),
                str(doc.get("cm_target_topology") or doc.get("topology") or "folded"),
            )
            snaps = [
                _AsmRollbackSnapshot(
                    iteration=int(sd["iteration"]),
                    x_cur=np.asarray(sd["x_cur"], dtype=np.float64),
                    B=np.asarray(sd["B"], dtype=np.float64),
                    tr_state=_deserialize_tr_state(sd["tr_state"]),
                    prev_x=np.asarray(sd["prev_x"], dtype=np.float64) if sd.get("prev_x") is not None else None,
                    prev_xc=np.asarray(sd["prev_xc"], dtype=np.float64) if sd.get("prev_xc") is not None else None,
                    payload=dict(sd["payload"]),
                    vars_mm={str(k): float(v) for k, v in dict(sd["vars_mm"]).items()},
                    passband_rl_db=float(sd["passband_rl_db"]),
                    passband_il_db=float(sd["passband_il_db"]),
                    err_norm=float(sd["err_norm"]) if sd.get("err_norm") is not None else float("inf"),
                    cme_rmse=float(sd["cme_rmse"]) if sd.get("cme_rmse") is not None else float("inf"),
                )
                for sd in (doc.get("snapshots") or [])
            ]
            cur_vars = {str(k): float(v) for k, v in dict(doc["current_vars_mm"]).items()}
            filter_kind = str(doc["filter_kind"])
            order = int(doc["order"])
            center_freq_mhz = float(doc["center_freq_mhz"])
            bandwidth_mhz = float(doc["bandwidth_mhz"])
            topology = str(doc["topology"])
            target_rl_db = float(doc["target_rl_db"])
            matrix_hash = str(doc.get("matrix_hash") or "").strip() or _compute_matrix_hash(
                doc.get("cm_target_matrix") or cm_target.matrix.tolist()
            )
            design_signature = str(doc.get("design_signature") or "").strip() or _compute_design_signature(
                matrix_hash=matrix_hash,
                filter_kind=filter_kind,
                order=order,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                topology=topology,
                target_rl_db=target_rl_db,
            )
            loaded_history = list(doc.get("history") or [])
            loaded_iteration_count = int(doc.get("iteration_count") or 0)
            if loaded_iteration_count <= 0:
                candidate_iters = [
                    int(h.get("iteration") or 0) for h in loaded_history if isinstance(h, dict)
                ]
                candidate_iters.extend(int(sd["iteration"]) for sd in (doc.get("snapshots") or []))
                loaded_iteration_count = max([len(loaded_history), 0] + candidate_iters)
            sess = ExternalAsmSession(
                session_id=str(doc["session_id"]),
                filter_kind=filter_kind,
                topology=topology,
                order=order,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                target_rl_db=target_rl_db,
                snap_grid_mm=float(doc["snap_grid_mm"]),
                symmetric=bool(doc["symmetric"]),
                cm_target=cm_target,
                base_payload=dict(doc["base_payload"]),
                plan=[_deserialize_plan_spec(p) for p in doc["plan"]],
                x_c_star=np.asarray(doc["x_c_star"], dtype=np.float64),
                x_cur=np.asarray(doc["x_cur"], dtype=np.float64),
                lo_vec=np.asarray(doc["lo_vec"], dtype=np.float64),
                hi_vec=np.asarray(doc["hi_vec"], dtype=np.float64),
                max_step_vec=np.asarray(doc["max_step_vec"], dtype=np.float64),
                margin_lo=np.asarray(doc["margin_lo"], dtype=np.float64),
                margin_hi=np.asarray(doc["margin_hi"], dtype=np.float64),
                B=np.asarray(doc["B"], dtype=np.float64),
                diag_anchor=np.asarray(doc["diag_anchor"], dtype=np.float64),
                scales=np.asarray(doc["scales"], dtype=np.float64),
                sparsity_mask=np.asarray(doc["sparsity_mask"], dtype=bool),
                tr_state=_deserialize_tr_state(doc["tr_state"]),
                current_payload=dict(doc["current_payload"]),
                current_vars_mm=cur_vars,
                prev_x=np.asarray(doc["prev_x"], dtype=np.float64) if doc.get("prev_x") is not None else None,
                prev_xc=np.asarray(doc["prev_xc"], dtype=np.float64) if doc.get("prev_xc") is not None else None,
                best_iter=int(doc.get("best_iter", 0)),
                best_rl_db=float(doc.get("best_rl_db", -999.0)),
                best_err_norm=float(doc["best_err_norm"]) if doc.get("best_err_norm") is not None else float("inf"),
                best_payload=dict(doc.get("best_payload") or {}),
                best_vars_mm={str(k): float(v) for k, v in dict(doc.get("best_vars_mm") or {}).items()},
                converged=bool(doc.get("converged", False)),
                convergence_reason=str(doc.get("convergence_reason") or ""),
                current_geometry_hash=str(doc.get("current_geometry_hash") or _compute_geometry_hash(cur_vars)),
                matrix_hash=matrix_hash,
                design_signature=design_signature,
                last_s2p_sha256=doc.get("last_s2p_sha256"),
                last_rho=float(doc["last_rho"]) if doc.get("last_rho") is not None else None,
                history=loaded_history,
                snapshots=snaps,
                iteration_count=loaded_iteration_count,
                checkpoint_persisted=True,
                checkpoint_error=None,
                created_at=float(doc.get("created_at", time.time())),
                updated_at=float(doc.get("updated_at", time.time())),
                last_access=time.monotonic(),
            )
            _trim_history_and_snapshots(sess)
            self._sessions[sess.session_id] = sess
            return sess
        except Exception:  # noqa: BLE001
            return None

    def _get_or_restore_locked(self, session_id: str) -> ExternalAsmSession:
        sess = self._sessions.get(session_id)
        if sess is None:
            sess = self._load_checkpoint_locked(session_id)
        if sess is None:
            raise KeyError(f"External ASM session not found: {session_id}")
        sess.last_access = time.monotonic()
        return sess

    def list_sessions(
        self,
        *,
        filter_kind: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List recent persisted and in-memory External-ASM sessions for restart recovery."""
        summaries: dict[str, dict[str, Any]] = {}
        try:
            for fp in self._checkpoints_dir().glob("*.json"):
                try:
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    sid = str(doc.get("session_id") or fp.stem)
                    fk = str(doc.get("filter_kind") or "")
                    if filter_kind and fk != filter_kind:
                        continue
                    order = int(doc.get("order") or 0)
                    center_freq_mhz = float(doc.get("center_freq_mhz") or 0.0)
                    bandwidth_mhz = float(doc.get("bandwidth_mhz") or 0.0)
                    topology = str(doc.get("topology") or "")
                    target_rl_db = float(doc.get("target_rl_db") or 20.0)
                    matrix_hash = str(doc.get("matrix_hash") or "").strip() or _compute_matrix_hash(
                        doc.get("cm_target_matrix") or []
                    )
                    design_signature = str(doc.get("design_signature") or "").strip() or _compute_design_signature(
                        matrix_hash=matrix_hash,
                        filter_kind=fk,
                        order=order,
                        center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz,
                        topology=topology,
                        target_rl_db=target_rl_db,
                    )
                    summaries[sid] = {
                        "session_id": sid,
                        "filter_kind": fk,
                        "topology": topology,
                        "order": order,
                        "center_freq_mhz": center_freq_mhz,
                        "bandwidth_mhz": bandwidth_mhz,
                        "target_rl_db": target_rl_db,
                        "matrix_hash": matrix_hash,
                        "design_signature": design_signature,
                        "iteration_count": int(
                            doc.get("iteration_count") or len(doc.get("history") or [])
                        ),
                        "best_rl_db": (
                            float(doc["best_rl_db"])
                            if doc.get("best_rl_db") is not None and float(doc["best_rl_db"]) > -900.0
                            else None
                        ),
                        "converged": bool(doc.get("converged", False)),
                        "current_geometry_hash": str(doc.get("current_geometry_hash") or ""),
                        "updated_at": float(doc.get("updated_at") or fp.stat().st_mtime),
                    }
                except Exception:  # noqa: BLE001
                    continue
        except OSError:
            pass
        with self._lock:
            for sid, s in self._sessions.items():
                if filter_kind and s.filter_kind != filter_kind:
                    continue
                s_matrix_hash = s.matrix_hash or _compute_matrix_hash(s.cm_target.matrix)
                s_design_signature = s.design_signature or _compute_design_signature(
                    matrix_hash=s_matrix_hash,
                    filter_kind=s.filter_kind,
                    order=s.order,
                    center_freq_mhz=s.center_freq_mhz,
                    bandwidth_mhz=s.bandwidth_mhz,
                    topology=s.topology,
                    target_rl_db=s.target_rl_db,
                )
                summaries[sid] = {
                    "session_id": sid,
                    "filter_kind": s.filter_kind,
                    "topology": s.topology,
                    "order": s.order,
                    "center_freq_mhz": s.center_freq_mhz,
                    "bandwidth_mhz": s.bandwidth_mhz,
                    "target_rl_db": s.target_rl_db,
                    "matrix_hash": s_matrix_hash,
                    "design_signature": s_design_signature,
                    "iteration_count": s.iteration_count or len(s.history),
                    "best_rl_db": s.best_rl_db if s.best_rl_db > -900.0 else None,
                    "converged": s.converged,
                    "current_geometry_hash": s.current_geometry_hash,
                    "updated_at": s.updated_at,
                }
        ordered = sorted(summaries.values(), key=lambda item: float(item.get("updated_at") or 0.0), reverse=True)
        return ordered[: max(1, min(100, int(limit)))]

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [sid for sid, s in self._sessions.items() if (now - s.last_access) > _IDLE_TTL_S and not s.stepping]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) >= _MAX_SESSIONS:
            cands = [(sid, s) for sid, s in self._sessions.items() if not s.stepping]
            if not cands:
                break
            oldest = min(cands, key=lambda kv: kv[1].last_access)[0]
            self._sessions.pop(oldest, None)
            expired.append(oldest)
        if expired:
            self._prune_checkpoints_locked()

    def _prune_checkpoints_locked(self) -> list[str]:
        """Delete stale/over-limit on-disk checkpoints, never touching in-memory sessions."""
        removed: list[str] = []
        try:
            ckpt_dir = self._checkpoints_dir()
            now = time.time()
            entries: list[tuple[Path, str, float, bool]] = []
            for fp in ckpt_dir.glob("*.json"):
                sid = fp.stem
                if not _SESSION_ID_RE.match(sid):
                    continue
                active = sid in self._sessions
                updated_at = 0.0
                try:
                    doc = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(doc, dict) and doc.get("updated_at") is not None:
                        updated_at = float(doc["updated_at"])
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    updated_at = 0.0
                if updated_at <= 0.0:
                    try:
                        updated_at = fp.stat().st_mtime
                    except OSError:
                        continue
                entries.append((fp, sid, updated_at, active))
            for tmp in ckpt_dir.glob("*.tmp"):
                try:
                    if now - tmp.stat().st_mtime > _CHECKPOINT_TMP_MAX_AGE_S:
                        tmp.unlink(missing_ok=True)
                except OSError:
                    continue
            stale_cutoff = now - float(_CHECKPOINT_TTL_S)
            survivors: list[tuple[Path, str, float]] = []
            for fp, sid, updated_at, active in sorted(entries, key=lambda e: e[2]):
                if active:
                    continue
                if updated_at < stale_cutoff:
                    try:
                        fp.unlink(missing_ok=True)
                        removed.append(sid)
                    except OSError:
                        pass
                else:
                    survivors.append((fp, sid, updated_at))
            max_keep = max(0, int(_MAX_CHECKPOINTS))
            excess = max(0, len(survivors) - max_keep)
            for fp, sid, _updated_at in survivors[:excess]:
                try:
                    fp.unlink(missing_ok=True)
                    removed.append(sid)
                except OSError:
                    pass
        except OSError:
            return removed
        return removed

    def _apply_vec(
        self,
        sess_kind: str,
        base_payload: dict[str, Any],
        plan: list[PlanarAsmVarSpec],
        x: np.ndarray,
        snap_grid_mm: float,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        if sess_kind == "coaxial_cavity":
            return _apply_coax_vector(base_payload, plan, x, snap_grid_mm=snap_grid_mm)
        return apply_planar_asm_vector(base_payload, plan, x, snap_grid_mm=snap_grid_mm)

    def start_session(
        self,
        *,
        filter_kind: str,
        target_matrix: list[list[float]],
        topology: str,
        center_freq_mhz: float,
        bandwidth_mhz: float,
        base_payload: dict[str, Any],
        target_rl_db: float = 20.0,
        snap_grid_mm: float = 0.01,
        symmetric: bool = True,
        mode: str = "design_screwless",
    ) -> dict[str, Any]:
        kind = str(filter_kind or base_payload.get("filter_kind") or "").strip().lower()
        if kind not in _SUPPORTED_BPF_KINDS:
            raise ValueError(
                f"Interactive external-S2P ASM supports {sorted(_SUPPORTED_BPF_KINDS)}, got '{kind}'."
            )
        if not (math.isfinite(float(center_freq_mhz)) and float(center_freq_mhz) > 0.0):
            raise ValueError("center_freq_mhz must be finite and > 0.")
        if not (math.isfinite(float(bandwidth_mhz)) and float(bandwidth_mhz) > 0.0):
            raise ValueError("bandwidth_mhz must be finite and > 0.")
        if not (math.isfinite(float(target_rl_db)) and 5.0 < float(target_rl_db) < 50.0):
            raise ValueError("target_rl_db must be finite and in (5, 50) dB.")
        if not (math.isfinite(float(snap_grid_mm)) and 0.0 <= float(snap_grid_mm) <= 0.5):
            raise ValueError("snap_grid_mm must be finite and in [0, 0.5] mm.")
        mat = np.asarray(target_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 4 or not np.all(np.isfinite(mat)):
            raise ValueError("target_matrix must be a finite (N+2)x(N+2) coupling matrix with N >= 2.")
        n = mat.shape[0] - 2
        eff_topo = (
            topology
            if topology in ("inline", "folded", "cq", "ct", "cul_de_sac", "box", "extended_box", "custom")
            else "folded"
        )
        cm_target = CouplingMatrix.from_array(mat, eff_topo)
        fbw = max(0.005, float(bandwidth_mhz) / max(1.0, float(center_freq_mhz)))

        if kind == "coaxial_cavity":
            plan, resolved_payload = _build_coax_var_plan(base_payload, mat, symmetric=symmetric, mode=mode)
            x_c_star = extract_coarse_target_vector(mat, plan, ref_mat=mat)
            diag_init = np.array(
                [
                    (
                        float(np.clip(2.0 / max(fbw * max(v.init_val, 0.5), 0.1), 1.0, 80.0))
                        if v.kind == "rod"
                        else float(np.clip(1.8 * (0.04 / fbw), 0.5, 45.0))
                        if v.kind == "screw"
                        else float(v.expected_sign * 0.09)
                        if v.kind == "iris_screw"
                        else (v.expected_sign * max(0.15, 1.5 / max(v.init_val, 0.4)))
                    )
                    for v in plan
                ],
                dtype=np.float64,
            )
            B = build_coax_physics_jacobian(
                [v.kind for v in plan],
                [v.indices for v in plan],
                diag_init,
                [float(v.init_val) for v in plan],
                order=n,
                fbw=fbw,
                paired_symmetry=bool(symmetric and is_matrix_symmetric(mat)),
            )
            sparsity_mask = build_coax_interaction_mask(
                [v.kind for v in plan],
                [v.indices for v in plan],
                n,
                paired_symmetry=bool(symmetric and is_matrix_symmetric(mat)),
            )
        else:
            needs_auto = (
                (kind == "siw_cavity" and "siw_cavities" not in base_payload)
                or (
                    kind == "waveguide_iris"
                    and ("cavity_lengths_mm" not in base_payload or "iris_widths_mm" not in base_payload)
                )
                or (kind not in ("siw_cavity", "waveguide_iris") and "strip_lengths_mm" not in base_payload)
            )
            resolved_payload = (
                _synthesize_canonical_planar_payload(kind, cm_target, base_payload, center_freq_mhz, bandwidth_mhz)
                if needs_auto
                else copy.deepcopy(base_payload)
            )
            _validate_base_payload(kind, n, resolved_payload)
            plan = build_planar_asm_var_plan(resolved_payload, mat, symmetric=symmetric)
            if not plan:
                raise ValueError(f"No tunable physical variables found for '{kind}'.")
            x_c_star = extract_coarse_target_vector(mat, plan, ref_mat=mat)
            B = build_initial_jacobian(plan, x_c_star, fbw=fbw, filter_kind=kind)
            sparsity_mask = build_planar_interaction_mask(plan, n)

        x0 = np.array([v.init_val for v in plan], dtype=np.float64)
        lo_vec = np.array([v.lo for v in plan], dtype=np.float64)
        hi_vec = np.array([v.hi for v in plan], dtype=np.float64)
        max_step_vec = np.array([v.max_step for v in plan], dtype=np.float64)
        margin_lo, margin_hi = compute_default_safety_margins([v.kind for v in plan], lo_vec, hi_vec)
        diag_anchor = np.diag(B).copy()
        scales = np.maximum(0.01, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))

        cur_payload, cur_vars = self._apply_vec(kind, resolved_payload, plan, x0, snap_grid_mm)
        sid = f"asm_{uuid.uuid4().hex[:12]}"
        tr0 = TrustRegionState(trust_radius=1.0, lam=0.10)
        sess = ExternalAsmSession(
            session_id=sid,
            filter_kind=kind,
            topology=eff_topo,
            order=n,
            center_freq_mhz=float(center_freq_mhz),
            bandwidth_mhz=float(bandwidth_mhz),
            target_rl_db=float(target_rl_db),
            matrix_hash=_compute_matrix_hash(cm_target.matrix),
            design_signature=_compute_design_signature(
                matrix_hash=_compute_matrix_hash(cm_target.matrix),
                filter_kind=kind,
                order=n,
                center_freq_mhz=float(center_freq_mhz),
                bandwidth_mhz=float(bandwidth_mhz),
                topology=eff_topo,
                target_rl_db=float(target_rl_db),
            ),
            snap_grid_mm=float(snap_grid_mm),
            symmetric=bool(symmetric),
            cm_target=cm_target,
            base_payload=resolved_payload,
            plan=plan,
            x_c_star=x_c_star,
            x_cur=x0,
            lo_vec=lo_vec,
            hi_vec=hi_vec,
            max_step_vec=max_step_vec,
            margin_lo=margin_lo,
            margin_hi=margin_hi,
            B=B,
            diag_anchor=diag_anchor,
            scales=scales,
            sparsity_mask=sparsity_mask,
            tr_state=tr0,
            current_payload=cur_payload,
            current_vars_mm=cur_vars,
            best_payload=copy.deepcopy(cur_payload),
            best_vars_mm=dict(cur_vars),
        )
        sess.snapshots.append(
            _AsmRollbackSnapshot(
                iteration=0,
                x_cur=x0.copy(),
                B=B.copy(),
                tr_state=tr0,
                prev_x=None,
                prev_xc=None,
                payload=copy.deepcopy(cur_payload),
                vars_mm=dict(cur_vars),
                passband_rl_db=-999.0,
                passband_il_db=999.0,
                err_norm=float("inf"),
                cme_rmse=float("inf"),
            )
        )
        sess.current_geometry_hash = _compute_geometry_hash(cur_vars)
        with self._lock:
            self._evict_expired()
            self._sessions[sid] = sess
            self._save_checkpoint(sess)
        return self._serialize(sess)

    def step_session(
        self,
        session_id: str,
        *,
        s2p_text: str | None = None,
        opensource_job_id: str | None = None,
        damping_factor: float = 1.0,
        expected_iteration: int | None = None,
        expected_geometry_hash: str | None = None,
    ) -> dict[str, Any]:
        raw_s2p = (s2p_text or "").strip()
        source_label = "uploaded_s2p"
        if not raw_s2p and opensource_job_id:
            from bridge_em.opensource_runner import get_opensource_em_job

            try:
                st_os = get_opensource_em_job(opensource_job_id)
            except FileNotFoundError as exc:
                raise ValueError(f"未找到开源 EM 任务 {opensource_job_id}。") from exc
            raw_s2p = str(st_os.get("s2p_text") or "").strip()
            if not raw_s2p:
                s2p_p = st_os.get("s2p_path")
                if not s2p_p and st_os.get("workdir") and st_os.get("s2p_filename"):
                    s2p_p = str(Path(str(st_os["workdir"])) / str(st_os["s2p_filename"]))
                if s2p_p and Path(str(s2p_p)).is_file():
                    raw_s2p = Path(str(s2p_p)).read_text(encoding="utf-8", errors="ignore").strip()
            if not raw_s2p:
                raise ValueError(f"开源 EM 任务 {opensource_job_id} 尚未生成可用的 .s2p 结果文件。")
            source_label = f"opensource:{opensource_job_id}"
        if not raw_s2p:
            raise ValueError("请提供仿真/实测 .s2p 文本内容，或指定已完成的 openEMS/Palace 任务 ID。")

        s2p_sha256 = hashlib.sha256(raw_s2p.encode("utf-8")).hexdigest()[:16]

        with self._lock:
            sess = self._get_or_restore_locked(session_id)
            if sess.stepping:
                raise ValueError("当前外部 ASM 会话正在执行步进计算，请等待上一轮完成后再提交。")

            cur_iter = sess.iteration_count if sess.iteration_count else len(sess.history)
            clean_exp_hash = (expected_geometry_hash or "").strip() or None

            # Idempotent replay guard: exact duplicate S2P re-submitted -> return current state without advancing twice
            if sess.last_s2p_sha256 and s2p_sha256 == sess.last_s2p_sha256 and sess.history:
                return self._serialize(sess, latest_step=sess.history[-1], idempotent_replay=True)

            if expected_iteration is not None and int(expected_iteration) != cur_iter:
                raise ValueError(
                    f"会话迭代号不匹配（请求期望 #{expected_iteration}，当前已推进至 #{cur_iter}），"
                    "可能存在并发提交或已回滚；请刷新会话后提交当前几何对应 S2P。"
                )
            if clean_exp_hash and sess.current_geometry_hash and clean_exp_hash != sess.current_geometry_hash:
                raise ValueError(
                    f"待评价几何签名不匹配（提交 {clean_exp_hash} ≠ 当前 {sess.current_geometry_hash}），"
                    "已阻止错配 S2P 污染雅可比矩阵。"
                )

            sess.stepping = True
            eval_f0 = sess.center_freq_mhz
            eval_bw = sess.bandwidth_mhz
            eval_order = sess.order
            eval_topo = sess.topology
            eval_cm_target = sess.cm_target
            eval_plan = list(sess.plan)
            eval_xc_star = sess.x_c_star.copy()

        try:
            from app.core.band_metrics import bandpass_edges_mhz, evaluate_passband_metrics
            from bridge_em.em_quality import audit_touchstone_text

            em_quality = audit_touchstone_text(raw_s2p, expected_ports=2, solver=source_label)
            if em_quality["status"] == "anomalous":
                err_detail = "；".join(em_quality.get("errors") or ["S 参数存在严重物理或数值异常"])
                raise ValueError(f"输入 S2P 未通过 EM 质检（{err_detail}），已拒绝进入 ASM 迭代以防污染模型。")

            parsed = parse_touchstone_s2p_string(raw_s2p, filename=f"{session_id}_iter.s2p")
            f_arr = np.asarray(parsed.freq_mhz, dtype=np.float64)
            s11 = np.asarray(parsed.s11, dtype=np.complex128)
            s21 = np.asarray(parsed.s21, dtype=np.complex128)
            s22 = np.asarray(parsed.s22, dtype=np.complex128)

            s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-12))
            s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-12))
            pb_metrics = evaluate_passband_metrics(
                f_arr,
                s11_db,
                s21_db,
                center_freq_mhz=eval_f0,
                bandwidth_mhz=eval_bw,
                edge_omega=1.0,
            )
            if pb_metrics.coverage_status == "uncovered" or pb_metrics.passband_rl_db is None or pb_metrics.max_il_db is None:
                f_lo_pb, f_hi_pb = bandpass_edges_mhz(eval_f0, eval_bw, edge_omega=1.0)
                raise ValueError(
                    f"输入的 S2P 频段 [{f_arr[0]:.1f}, {f_arr[-1]:.1f}] MHz 未覆盖通带 "
                    f"[{f_lo_pb:.1f}, {f_hi_pb:.1f}] MHz。"
                )
            pb_rl_db = float(pb_metrics.passband_rl_db)
            pb_il_db = float(pb_metrics.max_il_db)

            cme_res, eff_ext_mat, disp_meta = extract_asm_coupling_matrix_adaptive(
                freq_mhz=f_arr,
                s11=s11,
                s21=s21,
                s22=s22,
                center_freq_mhz=eval_f0,
                bandwidth_mhz=eval_bw,
                order=eval_order,
                target_topology=eval_topo,
                target_matrix=eval_cm_target,
            )
            eff_rmse = float(disp_meta["eff_rmse"])
            x_c = extract_coarse_target_vector(eff_ext_mat, eval_plan, ref_mat=eval_cm_target.matrix)
            f_res = x_c - eval_xc_star
            err_norm = float(np.linalg.norm(f_res))

            with self._lock:
                it_num = (sess.iteration_count if sess.iteration_count else len(sess.history)) + 1
                x_evaluated = sess.x_cur.copy()
                payload_evaluated = copy.deepcopy(sess.current_payload)
                vars_evaluated = dict(sess.current_vars_mm)
                eval_geom_hash = sess.current_geometry_hash or _compute_geometry_hash(vars_evaluated)
                step_rho: float | None = None

                # Update Trust-Region & Schubert Sparse Broyden Jacobian on iteration >= 2
                if sess.prev_x is not None and sess.prev_xc is not None and eff_rmse < 0.15:
                    dx_prev = x_evaluated - sess.prev_x
                    if float(np.linalg.norm(dx_prev)) > 1e-6:
                        sess.tr_state, rho_val = update_trust_region_state(
                            sess.tr_state,
                            sess.B,
                            dx_prev,
                            sess.prev_xc - sess.x_c_star,
                            f_res,
                            lam_min=0.02,
                            lam_max=2.0,
                            radius_min=0.25,
                            radius_max=1.35,
                        )
                        if math.isfinite(float(rho_val)):
                            step_rho = round(float(rho_val), 4)
                        sess.B = update_sparse_scaled_broyden(
                            sess.B,
                            dx_prev,
                            x_c - sess.prev_xc,
                            sess.scales,
                            damping=0.70,
                            sparsity_mask=sess.sparsity_mask,
                            diag_sign_anchor=sess.diag_anchor,
                        )

                cme_reliable = eff_rmse <= 0.12
                improved = (
                    (pb_rl_db >= sess.target_rl_db and pb_rl_db > sess.best_rl_db)
                    or (cme_reliable and sess.best_rl_db < sess.target_rl_db and err_norm < sess.best_err_norm)
                    or (pb_rl_db > sess.best_rl_db + 0.5)
                )
                if improved or it_num == 1:
                    sess.best_iter = it_num
                    sess.best_rl_db = round(pb_rl_db, 2)
                    sess.best_err_norm = round(err_norm, 4)
                    sess.best_payload = copy.deepcopy(payload_evaluated)
                    sess.best_vars_mm = dict(vars_evaluated)

                rl_ok = pb_rl_db >= sess.target_rl_db - 0.05
                err_ok = err_norm <= 0.04
                rmse_ok = eff_rmse <= 0.06
                sess.converged = bool(rl_ok and err_ok and rmse_ok)
                if sess.converged:
                    sess.convergence_reason = "RL、矩阵残差与 CME 拟合度均达终检收敛标准"
                elif rl_ok:
                    sess.convergence_reason = (
                        f"通带 RL 已达标 ({pb_rl_db:.2f} dB)，但仍需继续确认"
                        + (f" ||ΔM||={err_norm:.4f}>0.04" if not err_ok else "")
                        + (f" CME_RMSE={eff_rmse:.4f}>0.06" if not rmse_ok else "")
                    )
                else:
                    sess.convergence_reason = f"继续迭代：当前 RL={pb_rl_db:.2f} dB < 目标 {sess.target_rl_db:.1f} dB"

                damp = max(0.15, min(1.2, float(damping_factor)))
                dx_next = damp * solve_margin_barrier_lm_step(
                    sess.B,
                    f_res,
                    x_evaluated,
                    sess.lo_vec,
                    sess.hi_vec,
                    sess.max_step_vec,
                    margin_lo=sess.margin_lo,
                    margin_hi=sess.margin_hi,
                    lam=sess.tr_state.lam,
                    trust_radius=sess.tr_state.trust_radius,
                )
                x_next = np.clip(x_evaluated + dx_next, sess.lo_vec, sess.hi_vec)
                next_payload, next_vars = self._apply_vec(
                    sess.filter_kind, sess.base_payload, sess.plan, x_next, sess.snap_grid_mm
                )
                x_snapped = np.array(
                    [float(next_vars.get(v.name, x_next[idx])) for idx, v in enumerate(sess.plan)],
                    dtype=np.float64,
                )
                delta_vars = {
                    k: round(float(next_vars[k]) - float(vars_evaluated.get(k, next_vars[k])), 4)
                    for k in next_vars
                }
                next_geom_hash = _compute_geometry_hash(next_vars)

                sess.prev_x = x_evaluated.copy()
                sess.prev_xc = x_c.copy()
                sess.x_cur = x_snapped
                sess.current_payload = next_payload
                sess.current_vars_mm = next_vars
                sess.current_geometry_hash = next_geom_hash
                sess.last_s2p_sha256 = s2p_sha256
                sess.last_rho = step_rho
                sess.updated_at = time.time()

                rec = {
                    "iteration": it_num,
                    "source": source_label,
                    "s2p_sha256": s2p_sha256,
                    "em_quality_status": em_quality["status"],
                    "evaluated_geometry_hash": eval_geom_hash,
                    "next_geometry_hash": next_geom_hash,
                    "passband_rl_db": round(pb_rl_db, 2),
                    "passband_il_db": round(pb_il_db, 3),
                    "err_norm": round(err_norm, 4),
                    "cme_rmse": round(eff_rmse, 5),
                    "cme_converged": bool(cme_res.converged),
                    "used_dispersive_cme": bool(disp_meta["used_dispersive_cme"]),
                    "trust_region_rho": step_rho,
                    "trust_radius": round(float(sess.tr_state.trust_radius), 3),
                    "lm_lambda": round(float(sess.tr_state.lam), 4),
                    "converged": sess.converged,
                    "convergence_reason": sess.convergence_reason,
                    "evaluated_vars_mm": vars_evaluated,
                    "next_vars_mm": next_vars,
                    "delta_vars_mm": delta_vars,
                    "extracted_matrix": [[round(float(v), 5) for v in row] for row in eff_ext_mat],
                    "freq_mhz": [round(float(f), 3) for f in f_arr],
                    "s11_db": [round(float(v), 2) for v in s11_db],
                    "s21_db": [round(float(v), 2) for v in s21_db],
                }
                sess.history.append(rec)
                sess.snapshots.append(
                    _AsmRollbackSnapshot(
                        iteration=it_num,
                        x_cur=x_evaluated.copy(),
                        B=sess.B.copy(),
                        tr_state=sess.tr_state,
                        prev_x=sess.prev_x.copy() if sess.prev_x is not None else None,
                        prev_xc=sess.prev_xc.copy() if sess.prev_xc is not None else None,
                        payload=copy.deepcopy(payload_evaluated),
                        vars_mm=dict(vars_evaluated),
                        passband_rl_db=round(pb_rl_db, 2),
                        passband_il_db=round(pb_il_db, 3),
                        err_norm=round(err_norm, 4),
                        cme_rmse=round(eff_rmse, 5),
                    )
                )
                sess.iteration_count = it_num
                _trim_history_and_snapshots(sess)
                sess.last_access = time.monotonic()
                self._save_checkpoint(sess)
                return self._serialize(sess, latest_step=rec)
        finally:
            with self._lock:
                if session_id in self._sessions:
                    self._sessions[session_id].stepping = False

    def rollback_session(self, session_id: str, *, target_iteration: int | None = None) -> dict[str, Any]:
        with self._lock:
            sess = self._get_or_restore_locked(session_id)
            if sess.stepping:
                raise ValueError("当前外部 ASM 会话正在执行步进，暂不可回滚。")
            target_it = sess.best_iter if target_iteration is None else int(target_iteration)
            snap = next((s for s in sess.snapshots if s.iteration == target_it), None)
            if snap is None:
                raise ValueError(f"No rollback snapshot found for iteration {target_it}.")
            sess.x_cur = snap.x_cur.copy()
            sess.B = snap.B.copy()
            sess.tr_state = snap.tr_state
            sess.prev_x = None
            sess.prev_xc = None
            sess.current_payload = copy.deepcopy(snap.payload)
            sess.current_vars_mm = dict(snap.vars_mm)
            sess.current_geometry_hash = _compute_geometry_hash(sess.current_vars_mm)
            sess.last_s2p_sha256 = None
            sess.updated_at = time.time()
            sess.last_access = time.monotonic()
            self._save_checkpoint(sess)
            out = self._serialize(sess)
            out["rolled_back_to_iteration"] = snap.iteration
            return out

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            sess = self._get_or_restore_locked(session_id)
            return self._serialize(sess)

    def _serialize(
        self,
        sess: ExternalAsmSession,
        *,
        latest_step: dict[str, Any] | None = None,
        idempotent_replay: bool = False,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session_id": sess.session_id,
            "filter_kind": sess.filter_kind,
            "topology": sess.topology,
            "order": sess.order,
            "center_freq_mhz": sess.center_freq_mhz,
            "bandwidth_mhz": sess.bandwidth_mhz,
            "target_rl_db": sess.target_rl_db,
            "matrix_hash": sess.matrix_hash or _compute_matrix_hash(sess.cm_target.matrix),
            "design_signature": sess.design_signature
            or _compute_design_signature(
                matrix_hash=sess.matrix_hash or _compute_matrix_hash(sess.cm_target.matrix),
                filter_kind=sess.filter_kind,
                order=sess.order,
                center_freq_mhz=sess.center_freq_mhz,
                bandwidth_mhz=sess.bandwidth_mhz,
                topology=sess.topology,
                target_rl_db=sess.target_rl_db,
            ),
            "iteration_count": sess.iteration_count or len(sess.history),
            "checkpoint_persisted": bool(sess.checkpoint_persisted),
            "checkpoint_error": sess.checkpoint_error,
            "converged": sess.converged,
            "convergence_reason": sess.convergence_reason,
            "current_geometry_hash": sess.current_geometry_hash,
            "last_rho": sess.last_rho,
            "idempotent_replay": idempotent_replay,
            "best_iter": sess.best_iter,
            "best_rl_db": sess.best_rl_db if sess.best_rl_db > -900.0 else None,
            "best_err_norm": sess.best_err_norm if math.isfinite(sess.best_err_norm) else None,
            "trust_radius": round(float(sess.tr_state.trust_radius), 3),
            "lm_lambda": round(float(sess.tr_state.lam), 4),
            "updated_at": sess.updated_at,
            "variables": [
                {
                    "name": v.name,
                    "kind": v.kind,
                    "init_val": round(float(v.init_val), 4),
                    "current_val": round(float(sess.current_vars_mm.get(v.name, v.init_val)), 4),
                    "lo": round(float(v.lo), 4),
                    "hi": round(float(v.hi), 4),
                }
                for v in sess.plan
            ],
            "current_vars_mm": dict(sess.current_vars_mm),
            "current_payload": copy.deepcopy(sess.current_payload),
            "best_vars_mm": dict(sess.best_vars_mm),
            "best_payload": copy.deepcopy(sess.best_payload),
            "history": [
                {
                    k: v
                    for k, v in h.items()
                    if k not in ("freq_mhz", "s11_db", "s21_db")
                }
                for h in sess.history
            ],
        }
        if latest_step is not None:
            out["latest_step"] = latest_step
        return out


external_asm_session_manager = ExternalAsmSessionManager()
