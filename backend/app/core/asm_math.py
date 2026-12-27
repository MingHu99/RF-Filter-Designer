"""Shared Mathematical Primitives for Aggressive Space Mapping (ASM v2).

Centralizes four mathematically rigorous upgrades across analytical ASM
(``opt.py``), 3D Coaxial HFSS Auto-ASM (``hfss_auto_asm.py``), and Planar/SIW
Auto-ASM (``planar_asm.py``):

1. Direction-preserving adaptive trust-region Levenberg-Marquardt step solver
   with gain-ratio (rho_k) radius & damping control (all three engines).
2. Physics-informed off-diagonal Jacobian priors + Schubert (1970) sparse
   scaled Broyden rank-1 updates with row-wide monotonicity & off-diagonal
   stability guards (all three engines).
3. End-stage Output Space Mapping (OSM) + frozen-peak passband |S11| minimax
   target shift with optional mirror-symmetry tie & cross-coupling TZ guards
   (``opt.py`` and ``hfss_auto_asm.py``).
4. Automatic wideband / high-RMSE dispersive CME extraction integration with
   consistent complex RMSE normalization and residual port-phase de-embedding
   (all three engines).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np


def least_squares(*args: Any, **kwargs: Any) -> Any:
    from scipy.optimize import least_squares as _least_squares

    return _least_squares(*args, **kwargs)

from app.core.cme import CmeResult, align_signs_to_reference, extract_coupling_matrix
from app.core.dispersive_cme import (
    extract_dispersive_coupling_matrix,
    simulate_dispersive_coupling_matrix,
)
from app.core.matrix import CouplingMatrix
from app.core.response import (
    bandpass_to_lowpass_omega,
    simulate_coupling_matrix,
    solve_port_columns_schur_eigh,
    solve_s_params_batch_schur_eigh,
)


@dataclass(frozen=True)
class TrustRegionState:
    """Adaptive trust-region & LM damping state across ASM iterations."""

    trust_radius: float = 1.0
    lam: float = 0.03
    stagnation_count: int = 0


def solve_trust_region_lm_step(
    B: np.ndarray,
    f_res: np.ndarray,
    max_steps: np.ndarray,
    *,
    lam: float = 0.03,
    trust_radius: float = 1.0,
) -> np.ndarray:
    """Solve column-normalized LM step B @ dx = -f_res with direction-preserving trust-region scaling.

    Unlike per-component ``np.clip`` (which twists the Newton step away from
    coupled frequency/iris compensation directions whenever one variable hits
    its step cap), scaling ``dx / max_r`` preserves the exact LM direction
    within the hyper-box ``|dx_i| <= trust_radius * max_steps[i]``.
    """
    b_arr = np.asarray(B, dtype=np.float64)
    f_arr = np.asarray(f_res, dtype=np.float64)
    steps_arr = np.maximum(np.asarray(max_steps, dtype=np.float64), 1e-6)
    if b_arr.size == 0 or f_arr.size == 0:
        return np.zeros(steps_arr.shape, dtype=np.float64)

    col_norms = np.linalg.norm(b_arr, axis=0)
    col_norms = np.where(col_norms > 1e-6, col_norms, 1.0)
    b_sc = b_arr / col_norms[None, :]
    jtj = b_sc.T @ b_sc
    diag_scale = np.maximum(np.diag(jtj), 1e-3)
    lhs = jtj + max(1e-8, float(lam)) * np.diag(diag_scale)
    rhs = -(b_sc.T @ f_arr)
    try:
        dx_sc = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        dx_sc = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    dx = dx_sc / col_norms

    eff_steps = steps_arr * max(0.05, float(trust_radius))
    max_r = float(np.max(np.abs(dx) / eff_steps)) if dx.size else 0.0
    if max_r > 1.0:
        dx = dx / max_r
    return dx


def update_trust_region_state(
    state: TrustRegionState,
    B_prev: np.ndarray,
    dx: np.ndarray,
    f_prev: np.ndarray,
    f_cur: np.ndarray,
    *,
    lam_min: float = 0.01,
    lam_max: float = 1.5,
    radius_min: float = 0.25,
    radius_max: float = 1.5,
) -> tuple[TrustRegionState, float]:
    """Update trust-region radius and LM damping using gain ratio rho = actual / predicted reduction."""
    prev_sq = float(np.dot(f_prev, f_prev))
    cur_sq = float(np.dot(f_cur, f_cur))
    pred_f = f_prev + B_prev @ dx
    pred_sq = float(np.dot(pred_f, pred_f))

    actual_red = prev_sq - cur_sq
    raw_pred_red = prev_sq - pred_sq
    # Guard against box-clipped non-descent steps falsely inflating rho >> 0.75
    if raw_pred_red <= 1e-12:
        rho = 0.0
    else:
        rho = actual_red / raw_pred_red

    # Track stagnation when relative error norm drop is below 8%
    prev_norm = math.sqrt(max(prev_sq, 0.0))
    cur_norm = math.sqrt(max(cur_sq, 0.0))
    rel_drop = (prev_norm - cur_norm) / max(prev_norm, 1e-12)
    stagnation = 0 if rel_drop >= 0.08 else state.stagnation_count + 1

    if rho > 0.75 and actual_red > 0.0:
        next_radius = min(radius_max, state.trust_radius * 1.25)
        next_lam = max(lam_min, state.lam * 0.65)
    elif rho < 0.20:
        next_radius = max(radius_min, state.trust_radius * 0.55)
        next_lam = min(lam_max, state.lam * 2.5)
    else:
        next_radius = state.trust_radius
        next_lam = max(lam_min, state.lam * 0.85)

    return TrustRegionState(trust_radius=next_radius, lam=next_lam, stagnation_count=stagnation), float(rho)


def build_coax_interaction_mask(
    var_kinds: Sequence[str],
    var_indices: Sequence[tuple[int, ...]],
    order: int,
    *,
    paired_symmetry: bool = False,
) -> np.ndarray:
    """Build physical locality sparsity mask S[r, c] for Schubert Sparse Broyden.

    Entry ``S[r, c]`` is True iff variable ``c`` physically touches at least one
    resonator cavity shared by coarse parameter ``r`` (accounting for mirror
    cavity pairing when ``paired_symmetry=True``).
    """
    m = len(var_kinds)
    if m == 0:
        return np.zeros((0, 0), dtype=bool)

    def _resonator_footprint(kind: str, idx: tuple[int, ...]) -> set[int]:
        res: set[int] = set()
        if kind in ("rod", "screw", "cav_dim", "res_len", "sec_len"):
            res.add(int(idx[0]))
        elif kind in ("tap", "io_iris_w"):
            side = int(idx[0])
            res.add(0 if side == 0 else max(0, order - 1))
        elif kind in ("iris_w", "iris_screw", "pitch", "gap"):
            i = int(idx[0])
            res.add(i)
            res.add(i + 1)
        elif kind in ("cross_pen", "cross_w", "cross_iris_w", "cross_gap"):
            res.add(int(idx[0]))
            res.add(int(idx[1]))
        else:
            res.update(range(order))

        if paired_symmetry:
            res |= {order - 1 - r for r in list(res) if 0 <= r < order}
        return {r for r in res if 0 <= r < order}

    footprints = [_resonator_footprint(k, idx) for k, idx in zip(var_kinds, var_indices, strict=True)]
    mask = np.eye(m, dtype=bool)
    for r in range(m):
        for c in range(m):
            if footprints[r] & footprints[c]:
                mask[r, c] = True
    return mask


def update_sparse_scaled_broyden(
    B: np.ndarray,
    dx: np.ndarray,
    df: np.ndarray,
    scales: np.ndarray,
    *,
    sparsity_mask: np.ndarray | None = None,
    damping: float = 0.7,
    diag_sign_anchor: np.ndarray | None = None,
    min_rel_diag: float = 0.2,
    max_rel_diag: float = 4.0,
    max_offdiag_ratio: float = 2.0,
) -> np.ndarray:
    """Damped scaled Broyden update with Schubert (1970) row-wise sparsity & stability guards.

    When ``sparsity_mask`` is given, each row ``r`` projects ``dx_tilde`` onto
    its physically coupled support ``S[r, :]`` and updates ONLY those entries.
    When ``diag_sign_anchor`` is given, any outlier row update that would flip
    the primary diagonal's monotonicity sign or blow up off-diagonal entries is
    scaled down *row-wide* by a single factor ``alpha_r in [0, 1]`` so matrix
    conditioning is preserved instead of clamping only the diagonal.
    """
    b_arr = np.asarray(B, dtype=np.float64)
    dx_arr = np.asarray(dx, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    sc = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)

    dx_t = dx_arr / sc
    denom_full = float(np.dot(dx_t, dx_t))
    if denom_full < 1e-10:
        return b_arr.copy()

    b_t = b_arr * sc[None, :]
    resid = df_arr - b_t @ dx_t
    mask = np.asarray(sparsity_mask, dtype=bool) if sparsity_mask is not None else None
    anchor = np.asarray(diag_sign_anchor, dtype=np.float64) if diag_sign_anchor is not None else None

    b_new = b_arr.copy()
    n_rows, n_cols = b_arr.shape
    for r in range(n_rows):
        if mask is None:
            dx_r = dx_t
            denom_r = denom_full
        else:
            dx_r = np.where(mask[r], dx_t, 0.0)
            denom_r = float(np.dot(dx_r, dx_r))
        if denom_r <= 1e-10:
            continue

        delta_row = (float(damping) * (resid[r] / denom_r) * dx_r) / sc
        alpha_r = 1.0

        if anchor is not None and r < anchor.size:
            a_r = float(anchor[r])
            if abs(a_r) > 1e-9 and r < n_cols:
                sgn = 1.0 if a_r > 0.0 else -1.0
                lo_mag = abs(a_r) * float(min_rel_diag)
                hi_mag = abs(a_r) * float(max_rel_diag)
                cur_proj = b_arr[r, r] * sgn
                d_proj = delta_row[r] * sgn
                cand_proj = cur_proj + d_proj
                if cand_proj < lo_mag and d_proj < -1e-12:
                    alpha_r = min(alpha_r, max(0.0, (lo_mag - cur_proj) / d_proj))
                elif cand_proj > hi_mag and d_proj > 1e-12:
                    alpha_r = min(alpha_r, max(0.0, (hi_mag - cur_proj) / d_proj))

            # Bound off-diagonal entries using dimensionless column-scaled cap |B[r,c]| <= ratio * |a_c|
            for c in range(n_cols):
                if c == r or abs(delta_row[c]) <= 1e-12:
                    continue
                if mask is not None and not mask[r, c]:
                    continue
                a_c = abs(float(anchor[c])) if c < anchor.size else abs(a_r)
                cap = float(max_offdiag_ratio) * max(a_c, 0.25)
                cur_val = b_arr[r, c]
                cand_val = cur_val + alpha_r * delta_row[c]
                if abs(cand_val) > cap:
                    if delta_row[c] > 0.0:
                        allowed = max(0.0, (cap - cur_val) / delta_row[c])
                    else:
                        allowed = max(0.0, (-cap - cur_val) / delta_row[c])
                    alpha_r = min(alpha_r, allowed)

        b_new[r] = b_arr[r] + alpha_r * delta_row

        # Final diagonal safety clamp if b_arr[r, r] was already outside range
        if anchor is not None and r < anchor.size and r < n_cols:
            a_r = float(anchor[r])
            if abs(a_r) > 1e-9:
                sgn = 1.0 if a_r > 0.0 else -1.0
                lo_mag = abs(a_r) * float(min_rel_diag)
                hi_mag = abs(a_r) * float(max_rel_diag)
                cur_proj = b_new[r, r] * sgn
                if cur_proj < lo_mag or cur_proj > hi_mag:
                    b_new[r, r] = sgn * float(np.clip(cur_proj, lo_mag, hi_mag))

    return b_new


def build_coax_physics_jacobian(
    var_kinds: Sequence[str],
    var_indices: Sequence[tuple[int, ...]],
    diag_sens: Sequence[float],
    init_vals: Sequence[float],
    *,
    order: int,
    fbw: float,
    paired_symmetry: bool = False,
) -> np.ndarray:
    """Build physics-informed initial Jacobian B0 with analytical off-diagonal loading priors.

    Handles both asymmetric and ``paired_symmetry=True`` even/odd layouts without
    double-counting self-mirror apertures (e.g. central iris on even N) while
    properly counting mirrored apertures that load the center cavity on odd N.
    Also respects inverted output taps (``diag_sens[c] < 0``).
    """
    B = np.diag(np.asarray(diag_sens, dtype=np.float64))
    eff_fbw = max(0.005, float(fbw))

    # Map each resonator row to its primary cavity index ONLY (avoid symmetry double-counting)
    row_primary_cav: list[tuple[int, int]] = []
    for r, (kind, idx) in enumerate(zip(var_kinds, var_indices, strict=True)):
        if kind in ("rod", "screw"):
            row_primary_cav.append((r, int(idx[0])))

    for c, (kind, idx, val, d_sens) in enumerate(
        zip(var_kinds, var_indices, init_vals, diag_sens, strict=True)
    ):
        v_safe = max(0.4, float(val))
        if kind in ("iris_w", "iris_screw", "pitch", "cross_pen", "cross_w"):
            if kind in ("iris_w", "iris_screw", "pitch"):
                a, b = int(idx[0]), int(idx[0]) + 1
            else:
                a, b = int(idx[0]), int(idx[1])

            # Deduplicate physical apertures controlled by column c
            base_pair = (min(a, b), max(a, b))
            apertures = {base_pair}
            if paired_symmetry:
                ma, mb = order - 1 - b, order - 1 - a
                if 0 <= ma < order and 0 <= mb < order:
                    apertures.add((min(ma, mb), max(ma, mb)))

            if kind == "iris_w":
                loading = min(1.5, 0.0088 / (eff_fbw * v_safe))
            elif kind == "iris_screw":
                loading = min(1.2, 0.0055 / eff_fbw)
            elif kind == "pitch":
                loading = -min(1.0, 0.0045 / (eff_fbw * v_safe))
            elif kind == "cross_pen":
                loading = min(1.2, 0.0090 / (eff_fbw * v_safe))
            else:
                loading = min(1.2, 0.0072 / (eff_fbw * v_safe))

            for row, prim_cav in row_primary_cav:
                if row == c:
                    continue
                touch_count = sum(1 for ap in apertures if prim_cav in ap)
                if touch_count > 0:
                    B[row, c] += touch_count * loading

        elif kind == "tap":
            cav = 0 if int(idx[0]) == 0 else max(0, order - 1)
            tap_cavs = {cav}
            if paired_symmetry:
                tap_cavs.add(order - 1 - cav)
            # Inverted output tap (diag_sens < 0): increasing var moves toward shorted lid -> less loading
            tap_sgn = -1.0 if float(d_sens) < 0.0 else 1.0
            loading = tap_sgn * min(1.5, 0.0084 / (eff_fbw * v_safe))
            for row, prim_cav in row_primary_cav:
                if row != c and prim_cav in tap_cavs:
                    B[row, c] += loading

    return B


def compute_osm_target_shift(
    cm_target: CouplingMatrix,
    cm_extracted: CouplingMatrix,
    *,
    freq_mhz: np.ndarray,
    s11_fine_deemb: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    unloaded_q: float | None = None,
    m_slope: np.ndarray | None = None,
    target_rl_db: float = 20.0,
    max_shift: float = 0.085,
    reg_weight: float = 0.10,
    max_nfev: int = 32,
    enforce_symmetry: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute an Output Space Mapping (OSM) + passband |S11| minimax target matrix shift.

    Compares de-embedded fine-EM passband ``S11_fine`` against the coarse model
    ``S11_coarse(M_ext)`` (including linear coupling dispersion ``m_slope`` when
    extracted by dispersive CME!) at the exact same port reference plane. Solves
    a bounded soft-minimax LM problem with frozen peak reference ``pk0`` to find
    a pre-distorted target ``M_osm`` around ``M_target`` that equalizes passband
    reflection peaks and compensates both dispersion and output mismatch ``dS``.
    """
    m_star = np.asarray(cm_target.matrix, dtype=np.float64)
    n = cm_target.order
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    s11_f = np.asarray(s11_fine_deemb, dtype=np.complex128)
    omega = bandpass_to_lowpass_omega(f_arr, center_freq_mhz, bandwidth_mhz)

    pb_mask = (f_arr >= center_freq_mhz - 0.5 * bandwidth_mhz) & (f_arr <= center_freq_mhz + 0.5 * bandwidth_mhz)
    if int(np.sum(pb_mask)) < max(9, 2 * n):
        pb_mask = np.abs(omega) <= 1.0
    if int(np.sum(pb_mask)) < max(9, 2 * n):
        return m_star.copy(), {"applied": 0.0, "ds_rms": 0.0, "shift_norm": 0.0}

    w_pb = omega[pb_mask]
    s11_f_pb = s11_f[pb_mask]
    qu_eff = unloaded_q if (unloaded_q is not None and unloaded_q > 10.0) else None
    fbw = float(bandwidth_mhz) / max(1.0, float(center_freq_mhz))
    sigma_eff = (1.0 / (qu_eff * fbw)) if qu_eff is not None else 0.0

    ms_arr: np.ndarray | None = None
    if m_slope is not None:
        cand_ms = np.asarray(m_slope, dtype=np.float64)
        if cand_ms.shape == m_star.shape and float(np.max(np.abs(cand_ms))) > 1e-5:
            ms_arr = cand_ms

    n2 = n + 2
    u_diag_osm = np.zeros(n2, dtype=np.float64)
    u_diag_osm[1 : n + 1] = 1.0
    r_diag_osm = np.zeros(n2, dtype=np.float64)
    r_diag_osm[0] = 1.0
    r_diag_osm[n2 - 1] = 1.0
    r_diag_osm[1 : n + 1] = sigma_eff
    rhs_osm = np.zeros((w_pb.size, n2, 1), dtype=np.complex128)
    rhs_osm[:, 0, 0] = 1.0
    slope_osm = ((ms_arr if ms_arr is not None else np.zeros((n2, n2))) + np.diag(u_diag_osm)).astype(np.complex128)

    def _sim_model_g0_and_s11(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if ms_arr is None:
            g0, _ = solve_port_columns_schur_eigh(mat, w_pb, sigma=sigma_eff)
            return g0, 1.0 + 2j * g0[:, 0]
        base = mat.astype(np.complex128) - 1j * np.diag(r_diag_osm)
        a_batch = base[None, :, :] + w_pb[:, None, None] * slope_osm[None, :, :]
        g0 = np.linalg.solve(a_batch, rhs_osm)[:, :, 0]
        return g0, 1.0 + 2j * g0[:, 0]

    _, coarse_at_ext = _sim_model_g0_and_s11(np.asarray(cm_extracted.matrix, dtype=np.float64))
    ds_osm = s11_f_pb - coarse_at_ext
    ds_rms = float(np.sqrt(np.mean(np.abs(ds_osm) ** 2)))
    fine_rl_db = float(-20.0 * np.log10(max(1e-12, float(np.max(np.abs(s11_f_pb))))))

    # Skip OSM when neither output mismatch nor extracted dispersion degrades RL
    if (ds_rms < 0.008 and ms_arr is None) or fine_rl_db >= target_rl_db + 1.5:
        return m_star.copy(), {
            "applied": 0.0,
            "ds_rms": round(ds_rms, 5),
            "shift_norm": 0.0,
            "fine_rl_db": round(fine_rl_db, 2),
        }

    # Group active upper-triangular entries (optionally tying mirror pairs when enforce_symmetry=True)
    coord_groups: list[list[tuple[int, int]]] = []
    group_bounds: list[float] = []
    seen_coords: set[tuple[int, int]] = set()
    eff_shift_cap = max(float(max_shift), 0.14) if ms_arr is not None else float(max_shift)

    def _add_coord(ri: int, cj: int, cap: float) -> None:
        key = (min(ri, cj), max(ri, cj))
        if key in seen_coords:
            return
        seen_coords.add(key)
        grp = [key]
        if enforce_symmetry:
            m_ri, m_cj = n + 1 - key[1], n + 1 - key[0]
            m_key = (min(m_ri, m_cj), max(m_ri, m_cj))
            if m_key != key and m_key not in seen_coords:
                seen_coords.add(m_key)
                grp.append(m_key)
        coord_groups.append(grp)
        group_bounds.append(cap)

    for i in range(1, n + 1):
        _add_coord(i, i, eff_shift_cap)
    for i in range(n2):
        for j in range(i + 1, n2):
            if abs(m_star[i, j]) > 1e-6:
                is_cross = (1 <= i <= n) and (1 <= j <= n) and (j - i >= 2)
                cap = (
                    min(eff_shift_cap, max(0.015, 0.20 * abs(float(m_star[i, j]))))
                    if is_cross
                    else eff_shift_cap
                )
                _add_coord(i, j, cap)

    s11_goal_mag = 10.0 ** (-min(28.0, target_rl_db + 1.5) / 20.0)
    n_grp = len(coord_groups)
    x0 = np.zeros(n_grp, dtype=np.float64)
    bound = np.asarray(group_bounds, dtype=np.float64)
    eff_max_nfev = max(int(max_nfev), 6 * n_grp + 25)
    thr_mag = 0.5 * s11_goal_mag
    reg_w = float(reg_weight)

    def _unpack_matrix(delta_vec: np.ndarray) -> np.ndarray:
        m_c = m_star.copy()
        for k_idx, grp in enumerate(coord_groups):
            dv = float(delta_vec[k_idx])
            for ri, cj in grp:
                val = m_star[ri, cj] + dv
                m_c[ri, cj] = val
                m_c[cj, ri] = val
        return m_c

    def _eval_osm_s11(delta_vec: np.ndarray) -> np.ndarray:
        return _sim_model_g0_and_s11(_unpack_matrix(delta_vec))[1] + ds_osm

    # Freeze peak denominator pk0 outside _residual so lowering the tallest peak strictly lowers cost
    s11_base = _eval_osm_s11(x0)
    base_max_mag = float(np.max(np.abs(s11_base)))
    pk0 = max(base_max_mag, s11_goal_mag, 1e-6)
    inv_pk0 = 1.0 / pk0

    _osm_cache: dict[str, Any] = {"x": None, "state": None}

    def _eval_osm_state(delta_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cx = _osm_cache["x"]
        if cx is not None and np.array_equal(delta_vec, cx):
            return _osm_cache["state"]
        g0, s11_m = _sim_model_g0_and_s11(_unpack_matrix(delta_vec))
        s11_pred = s11_m + ds_osm
        state = (g0, s11_pred)
        _osm_cache["x"] = delta_vec.copy()
        _osm_cache["state"] = state
        return state

    def _residual(delta_vec: np.ndarray) -> np.ndarray:
        _, s11_pred = _eval_osm_state(delta_vec)
        mags = np.abs(s11_pred)
        weights = 1.0 + 4.0 * ((mags * inv_pk0) ** 4)
        excess = np.maximum(0.0, mags - thr_mag)
        return np.concatenate([weights * excess, reg_w * delta_vec])

    def _jacobian(delta_vec: np.ndarray) -> np.ndarray:
        g0, s11_pred = _eval_osm_state(delta_vec)
        nf = w_pb.size
        mags = np.abs(s11_pred)
        active = mags > thr_mag
        jac = np.zeros((nf + n_grp, n_grp), dtype=np.float64)
        if np.any(active):
            m_act = mags[active]
            ratio = m_act * inv_pk0
            dr_dm = (1.0 + 4.0 * (ratio**4)) + (16.0 * inv_pk0) * (ratio**3) * (m_act - thr_mag)
            unit_conj = np.conj(s11_pred[active]) / np.maximum(m_act, 1e-15)
            g0_act = g0[active]
            jac_s11 = jac[:nf]
            for k_idx, grp in enumerate(coord_groups):
                ds11_dk = np.zeros(m_act.size, dtype=np.complex128)
                for ri, cj in grp:
                    mult = -2j if ri == cj else -4j
                    ds11_dk += mult * g0_act[:, ri] * g0_act[:, cj]
                dm_dk = np.real(unit_conj * ds11_dk)
                jac_s11[active, k_idx] = dr_dm * dm_dk
        jac[nf:, :] = reg_w * np.eye(n_grp, dtype=np.float64)
        return jac

    try:
        opt = least_squares(
            _residual,
            x0,
            jac=_jacobian,
            bounds=(-bound, bound),
            method="trf",
            max_nfev=eff_max_nfev,
        )
        s11_opt = _eval_osm_s11(opt.x)
        opt_max_mag = float(np.max(np.abs(s11_opt)))
        if opt_max_mag < base_max_mag * 0.96:
            m_osm = _unpack_matrix(opt.x)
            return m_osm, {
                "applied": 1.0,
                "ds_rms": round(ds_rms, 5),
                "shift_norm": round(float(np.linalg.norm(opt.x)), 5),
                "pred_rl_gain_db": round(
                    float(20.0 * math.log10(max(base_max_mag, 1e-12) / max(opt_max_mag, 1e-12))),
                    2,
                ),
            }
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        pass

    return m_star.copy(), {"applied": 0.0, "ds_rms": round(ds_rms, 5), "shift_norm": 0.0}


def extract_asm_coupling_matrix_adaptive(
    *,
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    order: int,
    target_topology: str,
    target_matrix: CouplingMatrix,
    allow_corner_parasitics: bool = False,
    dispersive_fbw_threshold: float = 0.08,
    dispersive_rmse_threshold: float = 0.045,
) -> tuple[CmeResult, np.ndarray, dict[str, Any]]:
    """Run standard CME and automatically upgrade to dispersive CME on wideband / dispersive responses.

    Reuses the baseline ``CmeResult`` inside ``extract_dispersive_coupling_matrix``
    so VF + multi-start LM is never executed twice. Returns phase-consistent
    ``deembedded_s11`` and ``unloaded_q`` inside ``meta`` so downstream OSM
    operates at the exact same reference plane as the extracted ``M0``.
    """
    cme = extract_coupling_matrix(
        freq_mhz=freq_mhz,
        s11=s11,
        s21=s21,
        s22=s22,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        order=order,
        target_topology=target_topology,
        target_matrix=target_matrix,
        allow_corner_parasitics=allow_corner_parasitics,
    )
    eff_matrix = np.asarray(cme.extracted_matrix.matrix, dtype=np.float64).copy()
    fbw = float(bandwidth_mhz) / max(1.0, float(center_freq_mhz))
    meta: dict[str, Any] = {
        "used_dispersive_cme": False,
        "std_rmse": float(cme.complex_rmse),
        "eff_rmse": float(cme.complex_rmse),
        "disp_improvement_pct": 0.0,
        "deembedded_s11": np.asarray(cme.deembedded_s11, dtype=np.complex128),
        "unloaded_q": cme.mean_unloaded_q,
        "m_slope_matrix": None,
        "residual_port_phase": (0.0, 0.0, 0.0, 0.0),
    }

    max_s21_db = float(20.0 * np.log10(max(1e-12, float(np.max(np.abs(s21))))))
    should_try_disp = (
        max_s21_db > -18.0
        and float(cme.complex_rmse) < 0.25
        and (
            (fbw >= float(dispersive_fbw_threshold) and float(cme.complex_rmse) > 0.015)
            or float(cme.complex_rmse) > float(dispersive_rmse_threshold)
        )
    )
    if not should_try_disp:
        return cme, eff_matrix, meta

    try:
        disp = extract_dispersive_coupling_matrix(
            freq_mhz=freq_mhz,
            s11=s11,
            s21=s21,
            s22=s22,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            order=order,
            target_topology=target_topology,
            target_matrix=target_matrix,
            allow_io_dispersion=True,
            max_nfev=80,
            base_result=cme,
        )
        std_r = float(disp.get("standard_rmse", cme.complex_rmse))
        disp_r = float(disp.get("dispersive_rmse", std_r))
        if std_r > 1e-9 and disp_r < 0.82 * std_r:
            m0 = np.asarray(disp["m0_matrix"], dtype=np.float64)
            ms_raw = np.asarray(disp.get("m_slope_matrix", np.zeros_like(m0)), dtype=np.float64)
            if (
                m0.shape != eff_matrix.shape
                or ms_raw.shape != m0.shape
                or not np.isfinite(m0).all()
                or not np.isfinite(ms_raw).all()
                or not np.allclose(ms_raw, ms_raw.T)
                or np.linalg.eigvalsh(ms_raw[1:-1, 1:-1])[0] <= -1.0
            ):
                # The resonator frequency coefficient I + M' must be
                # positive definite for a passive, stable pole expansion.
                return cme, eff_matrix, meta
            res_ph = disp.get("residual_port_phase")
            if res_ph is not None and not np.isfinite(res_ph).all():
                return cme, eff_matrix, meta
            fitted_q = disp.get("estimated_unloaded_q")
            if fitted_q is not None and (not math.isfinite(float(fitted_q)) or float(fitted_q) <= 0.0):
                return cme, eff_matrix, meta
            m_ref = np.asarray(target_matrix.matrix, dtype=np.float64)
            m0_aligned, load_sign = align_signs_to_reference(m0, m_ref, allow_load_flip=True)

            # Reject branch if any significant target coupling flipped sign
            sign_flipped = False
            n2 = order + 2
            for i in range(n2):
                for j in range(i + 1, n2):
                    if abs(m_ref[i, j]) > 0.03 and (m0_aligned[i, j] * m_ref[i, j]) < 0.0:
                        sign_flipped = True
                        break
                if sign_flipped:
                    break

            norm_limit = max(0.8, 1.2 * float(np.linalg.norm(eff_matrix - m_ref)) + 0.35)
            if (not sign_flipped) and float(np.linalg.norm(m0_aligned - eff_matrix)) < norm_limit:
                # Reconstruct exact diagonal sign gauge D (m0_aligned = D @ m0 @ D) via BFS
                # so even near-zero m0 edges receive the exact consistent sign in m_slope_matrix.
                d_sign = np.ones(n2, dtype=np.float64)
                d_sign[n2 - 1] = float(load_sign)
                visited = [False] * n2
                visited[0] = True
                queue = [0]
                while queue:
                    u = queue.pop(0)
                    for v in range(n2):
                        if visited[v] or u == v:
                            continue
                        if abs(m0[u, v]) > 1e-9 and abs(m0_aligned[u, v]) > 1e-9:
                            rel = 1.0 if (m0_aligned[u, v] * m0[u, v]) >= 0.0 else -1.0
                            d_sign[v] = d_sign[u] * rel
                            visited[v] = True
                            queue.append(v)
                ms_aligned = (d_sign[:, None] * ms_raw) * d_sign[None, :]
                eff_matrix = m0_aligned
                meta["used_dispersive_cme"] = True
                meta["eff_rmse"] = disp_r
                meta["disp_improvement_pct"] = float(disp.get("rmse_improvement_pct", 0.0))
                meta["m_slope_matrix"] = ms_aligned
                dp1 = dt1 = dp2 = dt2 = 0.0
                if isinstance(res_ph, (list, tuple)) and len(res_ph) >= 2:
                    dp1, dt1 = float(res_ph[0]), float(res_ph[1])
                    if len(res_ph) >= 4:
                        dp2, dt2 = float(res_ph[2]), float(res_ph[3])
                    # The dispersive TRF residual delay is referenced to
                    # linear physical frequency, independently of base CME.
                    u_cme = 2.0 * (cme.freq_mhz - center_freq_mhz) / bandwidth_mhz
                    meta["deembedded_s11"] = np.asarray(cme.deembedded_s11, dtype=np.complex128) * np.exp(
                        -2j * (dp1 + dt1 * u_cme)
                    )
                if load_sign < 0:
                    dp2 += math.pi
                meta["residual_port_phase"] = (dp1, dt1, dp2, dt2)
                if fitted_q is not None:
                    meta["unloaded_q"] = float(fitted_q)
    except Exception:
        pass

    return cme, eff_matrix, meta


# ---------------------------------------------------------------------------
# Item 5: HFSS Native Adjoint Derivative Chain-Rule Jacobian Inversion
# ---------------------------------------------------------------------------


def _extract_signed_coarse_deriv(
    dM: np.ndarray,
    M_ref: np.ndarray,
    var_kinds: Sequence[str],
    var_indices: Sequence[tuple[int, ...]],
    var_cm_pairs: Sequence[tuple[tuple[int, int], ...]] | None = None,
) -> np.ndarray:
    """Map an (N+2)x(N+2) derivative matrix dM/dx_p onto the matched coarse vector derivative dx_c/dx_p."""
    n = M_ref.shape[0] - 2
    out = np.zeros(len(var_kinds), dtype=np.float64)
    if var_cm_pairs is not None:
        for r, pairs in enumerate(var_cm_pairs):
            if not pairs:
                continue
            vals: list[float] = []
            for ri, cj in pairs:
                if ri == cj:
                    vals.append(float(dM[ri, cj]))
                else:
                    sgn = -1.0 if float(M_ref[ri, cj]) < 0.0 else 1.0
                    vals.append(sgn * float(dM[ri, cj]))
            out[r] = float(np.mean(vals))
        return out
    for r, (kind, idx) in enumerate(zip(var_kinds, var_indices, strict=True)):
        if kind in ("rod", "screw"):
            i = int(idx[0])
            out[r] = float(dM[i + 1, i + 1])
        elif kind == "tap":
            side = int(idx[0])
            row_m, col_m = (0, 1) if side == 0 else (n, n + 1)
            sgn = -1.0 if float(M_ref[row_m, col_m]) < 0.0 else 1.0
            out[r] = sgn * float(dM[row_m, col_m])
        elif kind in ("iris_w", "iris_screw"):
            i = int(idx[0])
            out[r] = float(dM[i + 1, i + 2])
        elif kind == "pitch":
            i = int(idx[0])
            sgn = -1.0 if float(M_ref[i + 1, i + 2]) < 0.0 else 1.0
            out[r] = sgn * float(dM[i + 1, i + 2])
        elif kind in ("cross_pen", "cross_w"):
            ci, cj = int(idx[0]), int(idx[1])
            out[r] = float(dM[ci + 1, cj + 1])
    return out


def compute_adjoint_coarse_jacobian(
    *,
    cm_extracted: CouplingMatrix,
    freq_mhz: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    s_derivatives: Sequence[dict[str, np.ndarray] | None],
    var_kinds: Sequence[str],
    var_indices: Sequence[tuple[int, ...]],
    B_fallback: np.ndarray,
    var_cm_pairs: Sequence[tuple[tuple[int, int], ...]] | None = None,
    port_phase: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    unloaded_q: float | None = None,
    m_slope: np.ndarray | None = None,
    sparsity_mask: np.ndarray | None = None,
    diag_sign_anchor: np.ndarray | None = None,
    max_rel_fit_error: float = 0.45,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert HFSS native adjoint S-parameter derivatives dS/dx into coarse Jacobian B = d(x_c)/d(x).

    Uses the exact analytical CME Jacobian J_S = [dS/dM_active, dS/dsigma, dS/d(phi10,tau1,phi20,tau2)]
    computed via G(w) = A(w)^{-1}. Including the 4 port-phase derivative nuisance columns ensures
    electrical-length changes (e.g. tap height moves) do not bias dM/dx.

    Any variable column with missing data, high residual (> max_rel_fit_error), or non-physical
    diagonal sign inversion cleanly retains its column from ``B_fallback``.
    """
    b_out = np.asarray(B_fallback, dtype=np.float64).copy()
    m_mat = np.asarray(cm_extracted.matrix, dtype=np.float64)
    n2 = m_mat.shape[0]
    n = n2 - 2
    n_vars = len(var_kinds)
    meta: dict[str, Any] = {
        "cols_updated": 0,
        "cols_total": n_vars,
        "mean_fit_rel_err": 0.0,
        "updated_indices": [],
    }
    if n_vars == 0 or not s_derivatives:
        return b_out, meta

    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    omega = bandpass_to_lowpass_omega(f_arr, center_freq_mhz, bandwidth_mhz)
    fit_mask = np.abs(omega) <= 2.2
    if int(np.sum(fit_mask)) < max(11, 2 * n):
        fit_mask = np.ones_like(omega, dtype=bool)
    w_fit = omega[fit_mask]
    n_f = int(w_fit.size)

    # Collect active upper-triangular coupling matrix entries (all resonators + active couplings)
    active_ij: list[tuple[int, int]] = [(i, i) for i in range(1, n + 1)]
    for i in range(n2):
        for j in range(i + 1, n2):
            if abs(m_mat[i, j]) > 1e-6:
                active_ij.append((i, j))
    # Ensure every variable's target matrix entry is included even if momentarily tiny
    active_set = set(active_ij)
    for kind, idx in zip(var_kinds, var_indices, strict=True):
        if kind == "tap":
            pair = (0, 1) if int(idx[0]) == 0 else (n, n + 1)
        elif kind in ("iris_w", "iris_screw", "pitch"):
            pair = (int(idx[0]) + 1, int(idx[0]) + 2)
        elif kind in ("cross_pen", "cross_w"):
            a, b = int(idx[0]) + 1, int(idx[1]) + 1
            pair = (min(a, b), max(a, b))
        else:
            continue
        if pair not in active_set:
            active_set.add(pair)
            active_ij.append(pair)
    n_m = len(active_ij)

    # Forward solve A(w) G(w) = [e_0, e_L] on the fit window
    fbw = float(bandwidth_mhz) / max(1.0, float(center_freq_mhz))
    sigma = (1.0 / (float(unloaded_q) * fbw)) if (unloaded_q is not None and unloaded_q > 10.0) else 0.0
    u_diag = np.zeros(n2, dtype=np.float64)
    u_diag[1 : n + 1] = 1.0
    r_diag = np.zeros(n2, dtype=np.float64)
    r_diag[0] = 1.0
    r_diag[n2 - 1] = 1.0
    loss_diag = np.zeros(n2, dtype=np.float64)
    loss_diag[1 : n + 1] = sigma
    ms_arr = (
        np.asarray(m_slope, dtype=np.float64)
        if (m_slope is not None and np.asarray(m_slope).shape == m_mat.shape)
        else np.zeros_like(m_mat)
    )

    base_a = m_mat.astype(np.complex128) - 1j * np.diag(r_diag + loss_diag)
    slope_a = (ms_arr + np.diag(u_diag)).astype(np.complex128)
    a_batch = base_a[None, :, :] + w_fit[:, None, None] * slope_a[None, :, :]
    rhs = np.zeros((n_f, n2, 2), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    rhs[:, n2 - 1, 1] = 1.0
    sol = np.linalg.solve(a_batch, rhs)
    g0 = sol[:, :, 0]
    gl = sol[:, :, 1]

    phi10, tau1, phi20, tau2 = (float(port_phase[0]), float(port_phase[1]), float(port_phase[2]), float(port_phase[3]))
    phi1 = phi10 + tau1 * w_fit
    phi2 = phi20 + tau2 * w_fit
    e11 = np.exp(2j * phi1)
    e21 = np.exp(1j * (phi1 + phi2))
    e22 = np.exp(2j * phi2)

    s11_int = 1.0 + 2j * g0[:, 0]
    s21_int = -2j * gl[:, 0]
    s22_int = 1.0 + 2j * gl[:, n2 - 1]
    s11_ph = s11_int * e11
    s21_ph = s21_int * e21
    s22_ph = s22_int * e22

    # Build exact analytical S-parameter Jacobian J_S (6*n_f, n_m + 5):
    # [dM_active (n_m), dsigma (1), dphi10, dtau1, dphi20, dtau2 (4)]
    n_p = n_m + 5
    j11 = np.zeros((n_f, n_p), dtype=np.complex128)
    j21 = np.zeros((n_f, n_p), dtype=np.complex128)
    j22 = np.zeros((n_f, n_p), dtype=np.complex128)

    idx_i = np.array([p[0] for p in active_ij], dtype=np.intp)
    idx_j = np.array([p[1] for p in active_ij], dtype=np.intp)
    is_diag = idx_i == idx_j
    g0_i, g0_j = g0[:, idx_i], g0[:, idx_j]
    gl_i, gl_j = gl[:, idx_i], gl[:, idx_j]

    dg00 = np.where(is_diag[None, :], -(g0_i * g0_i), -2.0 * g0_i * g0_j)
    dgl0 = np.where(is_diag[None, :], -(gl_i * g0_i), -(gl_i * g0_j + gl_j * g0_i))
    dgll = np.where(is_diag[None, :], -(gl_i * gl_i), -2.0 * gl_i * gl_j)

    j11[:, :n_m] = (2j * e11[:, None]) * dg00
    j21[:, :n_m] = (-2j * e21[:, None]) * dgl0
    j22[:, :n_m] = (2j * e22[:, None]) * dgll

    # Loss derivative column
    g0_r = g0[:, 1 : n + 1]
    gl_r = gl[:, 1 : n + 1]
    j11[:, n_m] = (2j * e11) * (1j * np.sum(g0_r * g0_r, axis=1))
    j21[:, n_m] = (-2j * e21) * (1j * np.sum(gl_r * g0_r, axis=1))
    j22[:, n_m] = (2j * e22) * (1j * np.sum(gl_r * gl_r, axis=1))

    # 4 port-phase derivative nuisance columns
    j11[:, n_m + 1] = 2j * s11_ph
    j11[:, n_m + 2] = 2j * w_fit * s11_ph
    j21[:, n_m + 1] = 1j * s21_ph
    j21[:, n_m + 2] = 1j * w_fit * s21_ph
    j21[:, n_m + 3] = 1j * s21_ph
    j21[:, n_m + 4] = 1j * w_fit * s21_ph
    j22[:, n_m + 3] = 2j * s22_ph
    j22[:, n_m + 4] = 2j * w_fit * s22_ph

    J_real = np.vstack([j11.real, j11.imag, j21.real, j21.imag, j22.real, j22.imag])
    # Tiny ridge regularization handles weakly observable phase/loss combinations cleanly
    JTJ = J_real.T @ J_real
    reg = 1e-8 * max(1.0, float(np.trace(JTJ) / max(1, n_p)))
    JTJ_reg = JTJ + reg * np.eye(n_p)

    # Reduced 4-block (S11 + S21) system when ds22 is omitted (never fabricate ds22 == ds11)
    J_11_21 = J_real[: 4 * n_f]
    JTJ_11_21 = J_11_21.T @ J_11_21
    reg_11_21 = 1e-8 * max(1.0, float(np.trace(JTJ_11_21) / max(1, n_p)))
    JTJ_11_21_reg = JTJ_11_21 + reg_11_21 * np.eye(n_p)

    mask_arr = np.asarray(sparsity_mask, dtype=bool) if sparsity_mask is not None else None
    anchor_arr = np.asarray(diag_sign_anchor, dtype=np.float64) if diag_sign_anchor is not None else None
    fit_errs: list[float] = []
    updated_cols: list[int] = []

    for col_idx in range(min(n_vars, len(s_derivatives))):
        d_item = s_derivatives[col_idx]
        if not d_item:
            continue
        ds11 = d_item.get("ds11")
        ds21 = d_item.get("ds21")
        ds22 = d_item.get("ds22")
        if ds11 is None or ds21 is None:
            continue
        ds11_arr = np.asarray(ds11, dtype=np.complex128)
        ds21_arr = np.asarray(ds21, dtype=np.complex128)
        if ds11_arr.size != f_arr.size or ds21_arr.size != f_arr.size:
            continue
        ds11_f = ds11_arr[fit_mask]
        ds21_f = ds21_arr[fit_mask]
        if ds22 is not None:
            ds22_arr = np.asarray(ds22, dtype=np.complex128)
            if ds22_arr.size != f_arr.size:
                continue
            ds22_f = ds22_arr[fit_mask]
            y_vec = np.concatenate(
                [ds11_f.real, ds11_f.imag, ds21_f.real, ds21_f.imag, ds22_f.real, ds22_f.imag]
            )
            J_use = J_real
            JTJ_use = JTJ_reg
        else:
            y_vec = np.concatenate([ds11_f.real, ds11_f.imag, ds21_f.real, ds21_f.imag])
            J_use = J_11_21
            JTJ_use = JTJ_11_21_reg
        y_norm = float(np.linalg.norm(y_vec))
        if not math.isfinite(y_norm) or y_norm < 1e-10:
            continue

        # Thin SVD Tikhonov solve avoids squaring cond(J) in normal equations J^T J
        try:
            u_s, s_vals, vt_s = np.linalg.svd(J_use, full_matrices=False)
            reg_lambda = 1e-8 * (float(s_vals[0]) ** 2 if s_vals.size > 0 else 1.0)
            filt = s_vals / (s_vals * s_vals + max(reg_lambda, 1e-18))
            theta = vt_s.T @ (filt * (u_s.T @ y_vec))
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(JTJ_use, J_use.T @ y_vec, rcond=None)[0]

        rel_err = float(np.linalg.norm(J_use @ theta - y_vec) / y_norm)
        if not math.isfinite(rel_err) or rel_err > float(max_rel_fit_error):
            continue

        dM = np.zeros((n2, n2), dtype=np.float64)
        for k_ij, (ri, cj) in enumerate(active_ij):
            dM[ri, cj] = dM[cj, ri] = float(theta[k_ij])
        col_vec = _extract_signed_coarse_deriv(
            dM, m_mat, var_kinds, var_indices, var_cm_pairs=var_cm_pairs
        )

        if mask_arr is not None:
            col_vec = np.where(mask_arr[:, col_idx], col_vec, 0.0)

        # Validate diagonal physical monotonicity & column-scaled off-diagonal bounds before adopting
        if anchor_arr is not None and col_idx < anchor_arr.size:
            a_c = float(anchor_arr[col_idx])
            if abs(a_c) > 1e-9:
                sgn = 1.0 if a_c > 0.0 else -1.0
                proj = float(col_vec[col_idx]) * sgn
                if proj < 0.15 * abs(a_c) or proj > 6.0 * abs(a_c):
                    continue
                cap = 2.5 * max(abs(a_c), 0.25)
                for r_i in range(n_vars):
                    if r_i == col_idx:
                        continue
                    col_vec[r_i] = float(np.clip(col_vec[r_i], -cap, cap))

        b_out[:, col_idx] = col_vec
        fit_errs.append(rel_err)
        updated_cols.append(col_idx)

    meta["cols_updated"] = len(updated_cols)
    meta["updated_indices"] = updated_cols
    meta["mean_fit_rel_err"] = round(float(np.mean(fit_errs)), 5) if fit_errs else 0.0
    return b_out, meta


# ---------------------------------------------------------------------------
# Item 6: Smooth Mechanical Margin Barrier & Worst-Case Yield Design Centering
# ---------------------------------------------------------------------------


def compute_default_safety_margins(
    var_kinds: Sequence[str],
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sensible physical safety margin buffers (mm) inside [lo, hi] per variable kind."""
    lo_arr = np.asarray(lo, dtype=np.float64)
    hi_arr = np.asarray(hi, dtype=np.float64)
    span = np.maximum(0.0, hi_arr - lo_arr)
    m_lo = np.zeros_like(span)
    m_hi = np.zeros_like(span)
    for i, kind in enumerate(var_kinds):
        sp = float(span[i])
        if sp <= 1e-6:
            continue
        if kind == "cross_pen":
            # Keep capacitive probe clear of cavity wall/post & minimum drill depth
            m_lo[i] = min(0.18, 0.12 * sp)
            m_hi[i] = min(0.30, 0.15 * sp)
        elif kind in ("rod", "screw"):
            # Keep comfortable top-lid breakdown clearance above rod/screw tip
            m_lo[i] = min(0.15, 0.08 * sp)
            m_hi[i] = min(0.35, 0.12 * sp)
        elif kind == "tap":
            m_lo[i] = min(0.15, 0.10 * sp)
            m_hi[i] = min(0.25, 0.12 * sp)
        else:
            m_lo[i] = min(0.15, 0.08 * sp)
            m_hi[i] = min(0.20, 0.10 * sp)
    return m_lo, m_hi


def solve_margin_barrier_lm_step(
    B: np.ndarray,
    f_res: np.ndarray,
    x_cur: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    max_steps: np.ndarray,
    *,
    margin_lo: np.ndarray | None = None,
    margin_hi: np.ndarray | None = None,
    barrier_weight: float = 0.06,
    lam: float = 0.03,
    trust_radius: float = 1.0,
) -> np.ndarray:
    """Direction-preserving trust-region LM step with smooth one-sided mechanical margin barrier.

    When the projected unconstrained step ``x_cur + dx_base`` stays inside
    ``[lo + margin_lo, hi - margin_hi]`` (including healthy inward recovery from a margin
    back into the safe interior), returns the exact standard LM step with zero perturbation.
    Otherwise augments the normal equations with column-sensitivity-scaled (``||B[:, i]||``)
    one-sided quadratic barrier rows so Hessian dominance stays bounded by ``barrier_weight``
    across all variable types while steering redundant DOFs away from mechanical limits.
    """
    b_arr = np.asarray(B, dtype=np.float64)
    f_arr = np.asarray(f_res, dtype=np.float64)
    dx_base = solve_trust_region_lm_step(
        b_arr, f_arr, max_steps, lam=lam, trust_radius=trust_radius
    )
    if float(barrier_weight) <= 0.0 or (margin_lo is None and margin_hi is None):
        return dx_base

    x_arr = np.asarray(x_cur, dtype=np.float64)
    lo_arr = np.asarray(lo, dtype=np.float64)
    hi_arr = np.asarray(hi, dtype=np.float64)
    m_lo = np.zeros_like(x_arr) if margin_lo is None else np.maximum(0.0, np.asarray(margin_lo, dtype=np.float64))
    m_hi = np.zeros_like(x_arr) if margin_hi is None else np.maximum(0.0, np.asarray(margin_hi, dtype=np.float64))

    n_v = x_arr.size
    col_norms = np.maximum(np.linalg.norm(b_arr, axis=0), 1e-3) if b_arr.size else np.ones(n_v, dtype=np.float64)
    wb = math.sqrt(float(barrier_weight))

    def _collect_active(x_proj_vec: np.ndarray, active_sides: dict[int, int]) -> bool:
        added = False
        for i in range(n_v):
            safe_hi = hi_arr[i] - m_hi[i]
            safe_lo = lo_arr[i] + m_lo[i]
            if safe_hi <= safe_lo:
                continue
            if m_hi[i] > 1e-6 and x_proj_vec[i] > safe_hi:
                if active_sides.get(i) != 1:
                    active_sides[i] = 1
                    added = True
            elif m_lo[i] > 1e-6 and x_proj_vec[i] < safe_lo:
                if active_sides.get(i) != -1:
                    active_sides[i] = -1
                    added = True
        return added

    active: dict[int, int] = {}
    _collect_active(x_arr + dx_base, active)
    if not active:
        return dx_base

    dx_sol = dx_base
    # Up to 2 active-set passes (handles secondary coordinate pushed into margin by first solve)
    for _ in range(2):
        bar_rows: list[np.ndarray] = []
        bar_res: list[float] = []
        for i, side in sorted(active.items()):
            scale_i = wb * float(col_norms[i])
            row = np.zeros(n_v, dtype=np.float64)
            if side > 0:
                safe_hi = hi_arr[i] - m_hi[i]
                row[i] = scale_i
                bar_rows.append(row)
                bar_res.append(scale_i * (x_arr[i] - safe_hi))
            else:
                safe_lo = lo_arr[i] + m_lo[i]
                row[i] = -scale_i
                bar_rows.append(row)
                bar_res.append(scale_i * (safe_lo - x_arr[i]))
        B_aug = np.vstack([b_arr, np.asarray(bar_rows, dtype=np.float64)])
        f_aug = np.concatenate([f_arr, np.asarray(bar_res, dtype=np.float64)])
        dx_sol = solve_trust_region_lm_step(
            B_aug, f_aug, max_steps, lam=lam, trust_radius=trust_radius
        )
        if not _collect_active(x_arr + dx_sol, active):
            break
    return dx_sol


def _apply_coarse_delta_to_matrix(
    m_base: np.ndarray,
    dx_c: np.ndarray,
    var_kinds: Sequence[str],
    var_indices: Sequence[tuple[int, ...]],
    *,
    paired_symmetry: bool = False,
    magnitude_oriented_couplings: bool = False,
    var_cm_pairs: Sequence[tuple[tuple[int, int], ...]] | None = None,
) -> np.ndarray:
    """Apply a coarse-vector perturbation dx_c symmetrically onto an (N+2)x(N+2) coupling matrix."""
    m_out = m_base.copy()
    if var_cm_pairs is not None:
        # Normalize updates when multiple variables map onto the same (ri, cj) coupling
        # (e.g. Wong tapped microstrip_coupled_line shared sections) to avoid double-counting.
        pair_counts: dict[tuple[int, int], int] = {}
        for pairs in var_cm_pairs:
            if not pairs:
                continue
            for ri, cj in pairs:
                key = (ri, cj) if ri <= cj else (cj, ri)
                pair_counts[key] = pair_counts.get(key, 0) + 1
        for delta, pairs in zip(dx_c, var_cm_pairs, strict=True):
            dv = float(delta)
            if abs(dv) <= 1e-12 or not pairs:
                continue
            for ri, cj in pairs:
                key = (ri, cj) if ri <= cj else (cj, ri)
                w = 1.0 / float(pair_counts.get(key, 1))
                if ri == cj:
                    m_out[ri, cj] += dv * w
                else:
                    sgn = -1.0 if float(m_base[ri, cj]) < 0.0 else 1.0
                    m_out[ri, cj] += sgn * dv * w
                    m_out[cj, ri] = m_out[ri, cj]
        return m_out
    n = m_base.shape[0] - 2
    for delta, kind, idx in zip(dx_c, var_kinds, var_indices, strict=True):
        dv = float(delta)
        if abs(dv) <= 1e-12:
            continue
        pairs: list[tuple[int, int]] = []
        orient_by_sign = False
        if kind in ("rod", "screw"):
            i = int(idx[0]) + 1
            pairs.append((i, i))
            if paired_symmetry and (n + 1 - i) != i:
                pairs.append((n + 1 - i, n + 1 - i))
        elif kind == "tap":
            side = int(idx[0])
            p0 = (0, 1) if side == 0 else (n, n + 1)
            pairs.append(p0)
            if paired_symmetry:
                pairs.append((n, n + 1) if side == 0 else (0, 1))
            orient_by_sign = True
        elif kind in ("iris_w", "iris_screw", "pitch", "gap"):
            i = int(idx[0]) + 1
            pairs.append((i, i + 1))
            if paired_symmetry:
                mi, mj = n - i, n + 1 - i
                if (mi, mj) != (i, i + 1):
                    pairs.append((mi, mj))
            orient_by_sign = magnitude_oriented_couplings or (kind in ("pitch", "gap"))
        elif kind in ("cross_pen", "cross_w"):
            ci, cj = int(idx[0]) + 1, int(idx[1]) + 1
            pairs.append((ci, cj))
            if paired_symmetry:
                mi, mj = n + 1 - cj, n + 1 - ci
                if (min(mi, mj), max(mi, mj)) != (min(ci, cj), max(ci, cj)):
                    pairs.append((mi, mj))
            orient_by_sign = magnitude_oriented_couplings
        for ri, cj in pairs:
            sgn = (-1.0 if float(m_base[ri, cj]) < 0.0 else 1.0) if orient_by_sign else 1.0
            m_out[ri, cj] += sgn * dv
            if ri != cj:
                m_out[cj, ri] = m_out[ri, cj]
    return m_out


def _build_multi_var_tolerance_corners(
    b_arr: np.ndarray,
    var_kinds: Sequence[str],
    tol: float,
) -> list[np.ndarray]:
    """Build multi-variable worst-case vertices inside [-tol, +tol]^n (non-degenerate SVD + CNC datum corners)."""
    n_v = len(var_kinds)
    extra: list[np.ndarray] = []
    if n_v < 2:
        return extra
    if b_arr.size > 0:
        try:
            _, _, vt = np.linalg.svd(b_arr, full_matrices=False)
            # Use >= 0 -> +1 so zero entries never collapse the cube vertex onto a 1D axis
            v_dom = np.where(vt[0] >= 0.0, 1.0, -1.0) * tol
            extra.append(v_dom)
            extra.append(-v_dom)
        except np.linalg.LinAlgError:
            pass
    # Uniform & alternating resonator datum/tool-wear corners (critical for passband shift & edge skew)
    res_idx = [i for i, k in enumerate(var_kinds) if k in ("rod", "screw", "cav_dim", "res_len")]
    if len(res_idx) >= 2:
        v_uni = np.zeros(n_v, dtype=np.float64)
        v_alt = np.zeros(n_v, dtype=np.float64)
        for pos, ri in enumerate(res_idx):
            v_uni[ri] = tol
            v_alt[ri] = tol if (pos % 2 == 0) else -tol
        extra.extend([v_uni, -v_uni, v_alt, -v_alt])
    return extra


def evaluate_tolerance_margin_report(
    *,
    cm_extracted: CouplingMatrix,
    B: np.ndarray,
    var_names: Sequence[str],
    var_kinds: Sequence[str],
    var_indices: Sequence[tuple[int, ...]],
    freq_mhz: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    cnc_tolerance_mm: float = 0.02,
    target_rl_db: float = 20.0,
    unloaded_q: float | None = None,
    m_slope: np.ndarray | None = None,
    ds_osm_pb: np.ndarray | None = None,
    s11_fine_deemb: np.ndarray | None = None,
    paired_symmetry: bool = False,
    magnitude_oriented_couplings: bool = False,
    var_cm_pairs: Sequence[tuple[tuple[int, int], ...]] | None = None,
) -> dict[str, Any]:
    """Evaluate zero-extra-HFSS-solve worst-case passband RL under +/- cnc_tolerance_mm errors.

    Evaluates the full passband ``|omega| <= 1.0`` across all ``2*m`` axis corners plus
    non-degenerate SVD and uniform/alternating resonator datum corners.
    """
    m_base = np.asarray(cm_extracted.matrix, dtype=np.float64)
    b_arr = np.asarray(B, dtype=np.float64)
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    omega = bandpass_to_lowpass_omega(f_arr, center_freq_mhz, bandwidth_mhz)
    pb_mask = (f_arr >= center_freq_mhz - 0.5 * bandwidth_mhz) & (f_arr <= center_freq_mhz + 0.5 * bandwidth_mhz)
    if int(np.sum(pb_mask)) < 7:
        pb_mask = np.abs(omega) <= 1.0
    if int(np.sum(pb_mask)) < 7:
        pb_mask = np.ones_like(omega, dtype=bool)
    f_pb = f_arr[pb_mask]
    w_pb = omega[pb_mask]
    fbw = float(bandwidth_mhz) / max(1.0, float(center_freq_mhz))
    qu_eff = unloaded_q if (unloaded_q is not None and unloaded_q > 10.0) else None
    sigma_eff = (1.0 / (qu_eff * fbw)) if qu_eff is not None else 0.0
    ms_arr = (
        np.asarray(m_slope, dtype=np.float64)
        if (m_slope is not None and np.asarray(m_slope).shape == m_base.shape)
        else None
    )
    ds_arr = (
        np.asarray(ds_osm_pb, dtype=np.complex128)
        if (ds_osm_pb is not None and len(ds_osm_pb) == int(w_pb.size))
        else None
    )
    if ds_arr is None and s11_fine_deemb is not None and len(s11_fine_deemb) == int(f_arr.size):
        s11_f_pb = np.asarray(s11_fine_deemb, dtype=np.complex128)[pb_mask]
        if ms_arr is not None:
            s11_m_pb = simulate_dispersive_coupling_matrix(m_base, ms_arr, omega_norm=w_pb, sigma_loss=sigma_eff)[0]
        else:
            s11_m_pb = simulate_coupling_matrix(
                CouplingMatrix.from_array(m_base, cm_extracted.topology),
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                freq_mhz=f_pb,
                unloaded_q=qu_eff,
            ).s11
        ds_arr = s11_f_pb - s11_m_pb

    n_v = len(var_names)
    tol = max(1e-4, float(cnc_tolerance_mm))
    # Build all evaluation offsets at once: [0, +e_0, -e_0, ..., +e_{n-1}, -e_{n-1}, multi_var_corners...]
    corner_offsets: list[np.ndarray] = [np.zeros(n_v, dtype=np.float64)]
    for i in range(n_v):
        e_i = np.zeros(n_v, dtype=np.float64)
        e_i[i] = tol
        corner_offsets.append(e_i)
        corner_offsets.append(-e_i)
    mv_corners = _build_multi_var_tolerance_corners(b_arr, var_kinds, tol)
    corner_offsets.extend(mv_corners)

    m_batch = np.stack(
        [
            _apply_coarse_delta_to_matrix(
                m_base,
                b_arr @ dx_phys,
                var_kinds,
                var_indices,
                paired_symmetry=paired_symmetry,
                magnitude_oriented_couplings=magnitude_oriented_couplings,
                var_cm_pairs=var_cm_pairs,
            )
            for dx_phys in corner_offsets
        ],
        axis=0,
    )
    if ms_arr is not None:
        rls = []
        for idx_c in range(m_batch.shape[0]):
            s11 = simulate_dispersive_coupling_matrix(m_batch[idx_c], ms_arr, omega_norm=w_pb, sigma_loss=sigma_eff)[0]
            if ds_arr is not None:
                s11 = s11 + ds_arr
            rls.append(float(-20.0 * np.log10(max(1e-12, float(np.max(np.abs(s11)))))))
    else:
        s11_batch, _ = solve_s_params_batch_schur_eigh(m_batch, w_pb, sigma=sigma_eff)
        if ds_arr is not None:
            s11_batch = s11_batch + ds_arr[None, :]
        max_abs = np.maximum(1e-12, np.max(np.abs(s11_batch), axis=1))
        rls = [float(v) for v in (-20.0 * np.log10(max_abs))]

    nom_rl = rls[0]
    worst_rl = nom_rl
    ranking: list[dict[str, Any]] = []
    for i in range(n_v):
        rl_plus = rls[1 + 2 * i]
        rl_minus = rls[2 + 2 * i]
        w_i = min(rl_plus, rl_minus)
        worst_rl = min(worst_rl, w_i)
        ranking.append(
            {
                "name": str(var_names[i]),
                "kind": str(var_kinds[i]),
                "worst_rl_db": round(w_i, 2),
                "rl_drop_db": round(max(0.0, nom_rl - w_i), 2),
            }
        )
    for idx_mv in range(1 + 2 * n_v, len(rls)):
        worst_rl = min(worst_rl, rls[idx_mv])

    ranking.sort(key=lambda item: float(item["rl_drop_db"]), reverse=True)
    return {
        "cnc_tolerance_mm": round(tol, 4),
        "nominal_rl_db": round(nom_rl, 2),
        "worst_case_rl_db": round(worst_rl, 2),
        "rl_degradation_db": round(max(0.0, nom_rl - worst_rl), 2),
        "pass_margin_db": round(worst_rl - float(target_rl_db), 2),
        "most_sensitive_vars": ranking[:5],
    }


def compute_yield_centering_shift(
    *,
    x_cur: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    max_steps: np.ndarray,
    cm_extracted: CouplingMatrix,
    B: np.ndarray,
    var_kinds: Sequence[str],
    var_indices: Sequence[tuple[int, ...]],
    freq_mhz: np.ndarray,
    s11_fine_deemb: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    cnc_tolerance_mm: float = 0.02,
    target_rl_db: float = 20.0,
    unloaded_q: float | None = None,
    m_slope: np.ndarray | None = None,
    paired_symmetry: bool = False,
    magnitude_oriented_couplings: bool = False,
    var_cm_pairs: Sequence[tuple[tuple[int, int], ...]] | None = None,
    margin_lo: np.ndarray | None = None,
    margin_hi: np.ndarray | None = None,
    max_nfev: int = 40,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute a zero-extra-HFSS-solve worst-case tolerance Design Centering shift dx_center.

    Optimizes a small bounded shift ``dx`` around ``x_cur`` on the Jacobian-lifted model
    to maximize worst-case passband RL over the nominal point + worst ``+/- cnc_tolerance_mm``
    corners while nudging variables out of mechanical danger margins.
    """
    x_arr = np.asarray(x_cur, dtype=np.float64)
    lo_arr = np.asarray(lo, dtype=np.float64)
    hi_arr = np.asarray(hi, dtype=np.float64)
    b_arr = np.asarray(B, dtype=np.float64)
    n_v = x_arr.size
    if n_v == 0 or b_arr.size == 0:
        return np.zeros(n_v, dtype=np.float64), {"applied": 0.0, "worst_rl_gain_db": 0.0}

    m_base = np.asarray(cm_extracted.matrix, dtype=np.float64)
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    s11_f = np.asarray(s11_fine_deemb, dtype=np.complex128)
    omega = bandpass_to_lowpass_omega(f_arr, center_freq_mhz, bandwidth_mhz)
    pb_mask = (f_arr >= center_freq_mhz - 0.5 * bandwidth_mhz) & (f_arr <= center_freq_mhz + 0.5 * bandwidth_mhz)
    if int(np.sum(pb_mask)) < 9:
        pb_mask = np.abs(omega) <= 1.0
    if int(np.sum(pb_mask)) < 9:
        return np.zeros(n_v, dtype=np.float64), {"applied": 0.0, "worst_rl_gain_db": 0.0}

    w_pb = omega[pb_mask]
    s11_f_pb = s11_f[pb_mask]
    fbw = float(bandwidth_mhz) / max(1.0, float(center_freq_mhz))
    qu_eff = unloaded_q if (unloaded_q is not None and unloaded_q > 10.0) else None
    sigma_eff = (1.0 / (qu_eff * fbw)) if qu_eff is not None else 0.0
    ms_arr = (
        np.asarray(m_slope, dtype=np.float64)
        if (m_slope is not None and np.asarray(m_slope).shape == m_base.shape)
        else None
    )

    n2 = m_base.shape[0]
    n_res_yc = n2 - 2
    # Precompute strictly-linear basis perturbation matrices dM_basis[k] for each fine variable k
    # and batched corner base matrices so all tolerance corners solve in ONE vectorized Schur eigh!
    dm_basis = np.empty((n_v, n2, n2), dtype=np.float64)
    for k_v in range(n_v):
        dm_basis[k_v] = (
            _apply_coarse_delta_to_matrix(
                m_base,
                b_arr[:, k_v],
                var_kinds,
                var_indices,
                paired_symmetry=paired_symmetry,
                magnitude_oriented_couplings=magnitude_oriented_couplings,
                var_cm_pairs=var_cm_pairs,
            )
            - m_base
        )

    def _sim_pb_single(m_mat: np.ndarray) -> np.ndarray:
        if ms_arr is not None:
            return simulate_dispersive_coupling_matrix(m_mat, ms_arr, omega_norm=w_pb, sigma_loss=sigma_eff)[0]
        s11_b, _ = solve_s_params_batch_schur_eigh(m_mat[None, :, :], w_pb, sigma=sigma_eff)
        return s11_b[0]

    ds_osm = s11_f_pb - _sim_pb_single(m_base)
    tol = max(1e-4, float(cnc_tolerance_mm))

    # Build complete tolerance corner set: all 2*n_v axis corners + multi-variable cube vertices
    all_check_corners: list[np.ndarray] = []
    for i in range(n_v):
        e_i = np.zeros(n_v, dtype=np.float64)
        e_i[i] = tol
        all_check_corners.append(e_i)
        all_check_corners.append(-e_i)
    all_check_corners.extend(_build_multi_var_tolerance_corners(b_arr, var_kinds, tol))
    # Optimize over nominal + ALL checked corners so no cavity/variable is ever left un-centered
    corners_arr = np.vstack([np.zeros(n_v, dtype=np.float64), *all_check_corners])  # (C, n_v)
    m_corners_base = m_base[None, :, :] + np.einsum("cv,vij->cij", corners_arr, dm_basis)  # (C, n2, n2)
    n_corners = int(corners_arr.shape[0])

    if ms_arr is not None:
        u_d_yc = np.zeros(n2, dtype=np.float64)
        u_d_yc[1 : n_res_yc + 1] = 1.0
        r_d_yc = np.zeros(n2, dtype=np.float64)
        r_d_yc[0] = 1.0
        r_d_yc[n2 - 1] = 1.0
        r_d_yc[1 : n_res_yc + 1] = sigma_eff
        w_slope_yc = (
            w_pb[:, None, None] * (ms_arr + np.diag(u_d_yc))[None, :, :]
            - 1j * np.diag(r_d_yc)[None, :, :]
        ).astype(np.complex128)
        rhs_yc = np.zeros((n_corners, w_pb.size, n2, 1), dtype=np.complex128)
        rhs_yc[:, :, 0, 0] = 1.0

    def _eval_all_corners_s11(dx_c: np.ndarray) -> np.ndarray:
        m_shift = np.tensordot(dx_c, dm_basis, axes=(0, 0))
        m_batch = m_corners_base + m_shift[None, :, :]
        if ms_arr is None:
            s11_batch, _ = solve_s_params_batch_schur_eigh(m_batch, w_pb, sigma=sigma_eff)
        else:
            a_4d = m_batch[:, None, :, :].astype(np.complex128) + w_slope_yc[None, :, :, :]
            sol_4d = np.linalg.solve(a_4d, rhs_yc)
            s11_batch = 1.0 + 2j * sol_4d[:, :, 0, 0]
        return s11_batch + ds_osm[None, :]

    def _worst_and_nom_mag(dx_c: np.ndarray) -> tuple[float, float]:
        mags_all = np.abs(_eval_all_corners_s11(dx_c))
        nom_m = float(np.max(mags_all[0]))
        worst_m = float(np.max(mags_all))
        return worst_m, nom_m

    base_worst, base_nom = _worst_and_nom_mag(np.zeros(n_v, dtype=np.float64))
    pk0 = max(base_worst, 10.0 ** (-target_rl_db / 20.0), 1e-6)
    s11_goal = 10.0 ** (-min(28.0, target_rl_db + 1.0) / 20.0)

    # Cap centering shift conservatively so first-order Jacobian linearization stays accurate
    step_cap = np.minimum(0.18, 0.25 * np.maximum(np.asarray(max_steps, dtype=np.float64), 1e-4))
    dx_lo = np.maximum(-step_cap, lo_arr - x_arr)
    dx_hi = np.minimum(step_cap, hi_arr - x_arr)
    if np.any(dx_hi <= dx_lo + 1e-8):
        return np.zeros(n_v, dtype=np.float64), {"applied": 0.0, "worst_rl_gain_db": 0.0}

    m_lo = np.zeros(n_v, dtype=np.float64) if margin_lo is None else np.maximum(0.0, np.asarray(margin_lo, dtype=np.float64))
    m_hi = np.zeros(n_v, dtype=np.float64) if margin_hi is None else np.maximum(0.0, np.asarray(margin_hi, dtype=np.float64))
    inv_pk0_yc = 1.0 / pk0
    thr_yc = 0.5 * s11_goal
    inv_cap_yc = 1.0 / np.maximum(step_cap, 1e-4)

    def _residual(dx_c: np.ndarray) -> np.ndarray:
        mags_all = np.abs(_eval_all_corners_s11(dx_c))
        w = 1.0 + 3.0 * ((mags_all * inv_pk0_yc) ** 4)
        corner_res = (w * np.maximum(0.0, mags_all - thr_yc)).ravel()
        # Soft margin barrier away from mechanical edges
        x_try = x_arr + dx_c
        bar = np.zeros(n_v, dtype=np.float64)
        hi_trig = (m_hi > 1e-6) & (x_try > hi_arr - m_hi)
        lo_trig = (~hi_trig) & (m_lo > 1e-6) & (x_try < lo_arr + m_lo)
        if np.any(hi_trig):
            bar[hi_trig] = 0.08 * (x_try[hi_trig] - (hi_arr[hi_trig] - m_hi[hi_trig])) / m_hi[hi_trig]
        if np.any(lo_trig):
            bar[lo_trig] = 0.08 * ((lo_arr[lo_trig] + m_lo[lo_trig]) - x_try[lo_trig]) / m_lo[lo_trig]
        return np.concatenate([corner_res, bar, 0.05 * dx_c * inv_cap_yc])

    try:
        opt = least_squares(
            _residual,
            np.zeros(n_v, dtype=np.float64),
            bounds=(dx_lo, dx_hi),
            method="trf",
            max_nfev=max(int(max_nfev), 5 * n_v + 15),
        )
        opt_worst, opt_nom = _worst_and_nom_mag(opt.x)
        nom_floor_mag = 10.0 ** (-(target_rl_db - 0.15) / 20.0)
        if opt_worst < base_worst * 0.96 and opt_nom <= max(base_nom * 1.03, nom_floor_mag):
            gain_db = float(20.0 * math.log10(max(base_worst, 1e-12) / max(opt_worst, 1e-12)))
            return opt.x.copy(), {
                "applied": 1.0,
                "base_worst_rl_db": round(float(-20.0 * math.log10(max(base_worst, 1e-12))), 2),
                "centered_worst_rl_db": round(float(-20.0 * math.log10(max(opt_worst, 1e-12))), 2),
                "worst_rl_gain_db": round(gain_db, 2),
                "shift_norm_mm": round(float(np.linalg.norm(opt.x)), 5),
            }
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        pass

    return np.zeros(n_v, dtype=np.float64), {
        "applied": 0.0,
        "base_worst_rl_db": round(float(-20.0 * math.log10(max(base_worst, 1e-12))), 2),
        "worst_rl_gain_db": 0.0,
    }

