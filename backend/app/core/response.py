"""High-speed vectorized frequency-domain circuit simulation (CM2S).

Zero-IO pure-function module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.core.matrix import CouplingMatrix

FilterMode = Literal["bandpass", "lowpass"]


@dataclass(frozen=True)
class SimulationResult:
    """Vectorized two-port S-parameter and group-delay simulation output."""

    freq_mhz: np.ndarray
    omega_norm: np.ndarray
    s11: np.ndarray
    s21: np.ndarray
    s12: np.ndarray
    s22: np.ndarray
    s11_db: np.ndarray
    s21_db: np.ndarray
    s11_phase_deg: np.ndarray
    s21_phase_deg: np.ndarray
    group_delay_ns: np.ndarray


def _validate_positive_finite(value: float, name: str) -> float:
    val = float(value)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value}.")
    return val


def bandpass_to_lowpass_omega(
    freq_mhz: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> np.ndarray:
    """Exact bandpass-to-lowpass frequency mapping: Omega = (f0/BW) * (f/f0 - f0/f)."""
    f0 = _validate_positive_finite(center_freq_mhz, "center_freq_mhz")
    bw = _validate_positive_finite(bandwidth_mhz, "bandwidth_mhz")
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    if f_arr.ndim != 1 or f_arr.size == 0:
        raise ValueError("freq_mhz must be a non-empty 1D array.")
    if not np.all(np.isfinite(f_arr)) or np.any(f_arr <= 0.0):
        raise ValueError("All freq_mhz values must be finite and strictly positive.")
    fbw = bw / f0
    return (f_arr / f0 - f0 / f_arr) / fbw


def lowpass_to_bandpass_freq_mhz(
    omega_norm: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> np.ndarray:
    """Inverse exact bandpass mapping from normalized Omega to physical frequency (MHz)."""
    f0 = _validate_positive_finite(center_freq_mhz, "center_freq_mhz")
    bw = _validate_positive_finite(bandwidth_mhz, "bandwidth_mhz")
    w_arr = np.asarray(omega_norm, dtype=np.float64)
    if w_arr.ndim != 1 or w_arr.size == 0:
        raise ValueError("omega_norm must be a non-empty 1D array.")
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("All omega_norm values must be finite.")
    fbw = bw / f0
    half_x = 0.5 * fbw * w_arr
    return f0 * (half_x + np.sqrt(half_x * half_x + 1.0))


_SCHUR_POLE_GUARD = 1e-2


def _is_real_symmetric(m: np.ndarray, atol: float = 1e-12) -> bool:
    return bool(np.allclose(m, m.T, atol=atol, rtol=0.0))


def _solve_linear_batch_safe(
    a_batch: np.ndarray,
    rhs: np.ndarray,
    diag_idx: np.ndarray,
) -> np.ndarray:
    """Solve batched linear systems, falling back to a 1e-15j loss floor on singular dark modes."""
    try:
        return np.linalg.solve(a_batch, rhs)
    except np.linalg.LinAlgError:
        a_reg = a_batch.copy()
        a_reg[..., diag_idx, diag_idx] -= 1e-15j
        return np.linalg.solve(a_reg, rhs)


def _solve_direct_port_cols(
    m: np.ndarray,
    w_pts: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct batched LU port Green's columns for a small set of near-pole frequency points."""
    n2 = m.shape[0]
    n = n2 - 2
    k = w_pts.shape[0]
    r_diag = np.zeros(n2, dtype=np.float64)
    r_diag[0] = 1.0
    r_diag[n2 - 1] = 1.0
    r_diag[1 : n + 1] = sigma
    base = m.astype(np.complex128) - 1j * np.diag(r_diag)
    a_batch = np.broadcast_to(base, (k, n2, n2)).copy()
    diag_idx = np.arange(1, n + 1)
    a_batch[:, diag_idx, diag_idx] += w_pts[:, None]
    rhs = np.zeros((k, n2, 2), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    rhs[:, n2 - 1, 1] = 1.0
    sol = _solve_linear_batch_safe(a_batch, rhs, diag_idx)
    return sol[:, :, 0], sol[:, :, 1]


def solve_port_columns_schur_eigh(
    m: np.ndarray,
    w_arr: np.ndarray,
    sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact port Green's columns G[:, 0] and G[:, N+1] via Schur complement + real eigh.

    Requires ``m`` to be a real symmetric (N+2)x(N+2) coupling matrix and ``sigma >= 0``
    to be uniform across all N internal resonators. Diagonalizes the N x N resonator
    submatrix M_RR ONCE in O(N^3) real arithmetic instead of solving K complex (N+2)x(N+2)
    LU systems in O(K * N^3). Any isolated lossless frequency points within
    ``_SCHUR_POLE_GUARD`` of an internal eigenvalue of -M_RR are automatically solved
    via direct LU to avoid 0/0 or catastrophic cancellation.
    """
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 3:
        raise ValueError("m must be a square (N+2)x(N+2) coupling matrix with N >= 1.")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")
    if not _is_real_symmetric(m):
        raise ValueError("solve_port_columns_schur_eigh requires a real symmetric matrix.")
    n2 = m.shape[0]
    n = n2 - 2
    num_f = w_arr.shape[0]

    # M_RR = Q diag(evals) Q^T (real symmetric => orthogonal eigenvectors)
    evals, q_mat = np.linalg.eigh(m[1 : n + 1, 1 : n + 1])
    # Projected port couplings: V[:, 0] = Q^T m_{R,S}, V[:, 1] = Q^T m_{R,L}
    m_rp = m[1 : n + 1, [0, n2 - 1]]
    v_mat = q_mat.T @ m_rp  # (N, 2)
    v0 = v_mat[:, 0]
    v1 = v_mat[:, 1]

    denom = w_arr[:, None] + evals[None, :] - 1j * sigma  # (Nf, N)
    near_pole = (
        np.min(np.abs(denom), axis=1) < _SCHUR_POLE_GUARD
        if abs(sigma) < _SCHUR_POLE_GUARD
        else None
    )

    g0 = np.empty((num_f, n2), dtype=np.complex128)
    gl = np.empty((num_f, n2), dtype=np.complex128)

    if near_pole is not None and np.any(near_pole):
        good_mask = ~near_pole
        if np.any(good_mask):
            inv_diag = 1.0 / denom[good_mask]
            a = (m[0, 0] - 1j) - inv_diag @ (v0 * v0)
            d = (m[n2 - 1, n2 - 1] - 1j) - inv_diag @ (v1 * v1)
            b = m[0, n2 - 1] - inv_diag @ (v0 * v1)
            inv_det = 1.0 / (a * d - b * b)
            g_00 = d * inv_det
            g_0l = -b * inv_det
            g_ll = a * inv_det
            modal_0 = inv_diag * (g_00[:, None] * v0[None, :] + g_0l[:, None] * v1[None, :])
            modal_l = inv_diag * (g_0l[:, None] * v0[None, :] + g_ll[:, None] * v1[None, :])
            q_t = q_mat.T
            g0[good_mask, 0] = g_00
            g0[good_mask, n2 - 1] = g_0l
            g0[good_mask, 1 : n + 1] = -(modal_0 @ q_t)
            gl[good_mask, 0] = g_0l
            gl[good_mask, n2 - 1] = g_ll
            gl[good_mask, 1 : n + 1] = -(modal_l @ q_t)

        g0_bad, gl_bad = _solve_direct_port_cols(m, w_arr[near_pole], sigma)
        g0[near_pole] = g0_bad
        gl[near_pole] = gl_bad
        return g0, gl

    inv_diag = 1.0 / denom
    a = (m[0, 0] - 1j) - inv_diag @ (v0 * v0)
    d = (m[n2 - 1, n2 - 1] - 1j) - inv_diag @ (v1 * v1)
    b = m[0, n2 - 1] - inv_diag @ (v0 * v1)

    inv_det = 1.0 / (a * d - b * b)
    g_00 = d * inv_det
    g_0l = -b * inv_det
    g_ll = a * inv_det

    modal_0 = inv_diag * (g_00[:, None] * v0[None, :] + g_0l[:, None] * v1[None, :])
    modal_l = inv_diag * (g_0l[:, None] * v0[None, :] + g_ll[:, None] * v1[None, :])

    q_t = q_mat.T
    g0[:, 0] = g_00
    g0[:, n2 - 1] = g_0l
    g0[:, 1 : n + 1] = -(modal_0 @ q_t)

    gl[:, 0] = g_0l
    gl[:, n2 - 1] = g_ll
    gl[:, 1 : n + 1] = -(modal_l @ q_t)
    return g0, gl


def solve_s_params_batch_schur_eigh(
    m_batch: np.ndarray,
    w_arr: np.ndarray,
    sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact batched (S11, S21) for B symmetric (N+2)x(N+2) matrices with uniform loss.

    Computes one batched real symmetric ``eigh`` of shape (B, N, N), reducing K-point
    frequency sweep complexity from O(B * K * N^3) LU to O(B * (N^3 + K * N)).
    Sparse near-pole lossless (sample, freq) entries automatically fall back to direct LU.
    """
    if m_batch.ndim != 3 or m_batch.shape[1] != m_batch.shape[2] or m_batch.shape[1] < 3:
        raise ValueError("m_batch must have shape (B, N+2, N+2) with N >= 1.")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")
    if not np.allclose(m_batch, np.swapaxes(m_batch, -1, -2), atol=1e-12, rtol=0.0):
        raise ValueError("solve_s_params_batch_schur_eigh requires real symmetric matrices.")
    bs, n2, _ = m_batch.shape
    n = n2 - 2
    # Batched real symmetric eigendecomposition: (B, N), (B, N, N)
    evals, q_batch = np.linalg.eigh(m_batch[:, 1 : n + 1, 1 : n + 1])
    # V = Q^T @ M_RP of shape (B, N, 2)
    m_rp = m_batch[:, 1 : n + 1, :][:, :, [0, n2 - 1]]
    v_mat = np.einsum("sji,sjk->sik", q_batch, m_rp)
    v0 = v_mat[:, :, 0]
    v1 = v_mat[:, :, 1]

    denom = w_arr[None, :, None] + evals[:, None, :] - 1j * sigma  # (B, K, N)
    near_pole = (
        np.min(np.abs(denom), axis=2) < _SCHUR_POLE_GUARD
        if abs(sigma) < _SCHUR_POLE_GUARD
        else None
    )

    # Replace near-pole denominators with 1.0 before vectorized inversion (overwritten below)
    if near_pole is not None and np.any(near_pole):
        safe_denom = np.where(near_pole[:, :, None], 1.0 + 0j, denom)
        inv_diag = 1.0 / safe_denom
    else:
        inv_diag = 1.0 / denom

    a = (m_batch[:, 0, 0][:, None] - 1j) - np.einsum("sk,sfk->sf", v0 * v0, inv_diag)
    d = (m_batch[:, n2 - 1, n2 - 1][:, None] - 1j) - np.einsum("sk,sfk->sf", v1 * v1, inv_diag)
    b = m_batch[:, 0, n2 - 1][:, None] - np.einsum("sk,sfk->sf", v0 * v1, inv_diag)

    inv_det = 1.0 / (a * d - b * b)
    s11 = 1.0 + 2j * (d * inv_det)
    s21 = -2j * (-b * inv_det)

    if near_pole is not None and np.any(near_pole):
        bad_s, bad_f = np.nonzero(near_pole)
        n_bad = bad_s.size
        r_diag = np.zeros(n2, dtype=np.float64)
        r_diag[0] = 1.0
        r_diag[n2 - 1] = 1.0
        r_diag[1 : n + 1] = sigma
        a_bad = m_batch[bad_s].astype(np.complex128) - 1j * np.diag(r_diag)[None, :, :]
        diag_idx = np.arange(1, n + 1)
        a_bad[:, diag_idx, diag_idx] += w_arr[bad_f][:, None]
        rhs_bad = np.zeros((n_bad, n2, 1), dtype=np.complex128)
        rhs_bad[:, 0, 0] = 1.0
        sol_bad = _solve_linear_batch_safe(a_bad, rhs_bad, diag_idx)[:, :, 0]
        s11[bad_s, bad_f] = 1.0 + 2j * sol_bad[:, 0]
        s21[bad_s, bad_f] = -2j * sol_bad[:, n2 - 1]

    return s11, s21


def simulate_coupling_matrix(
    cm: CouplingMatrix | np.ndarray,
    center_freq_mhz: float = 2000.0,
    bandwidth_mhz: float = 100.0,
    freq_mhz: np.ndarray | None = None,
    omega_norm: np.ndarray | None = None,
    num_points: int = 1001,
    span_factor: float = 3.0,
    unloaded_q: float | Sequence[float] | None = None,
    filter_type: FilterMode = "bandpass",
) -> SimulationResult:
    """Compute S11, S21, S12, S22, phase, and group delay from an (N+2)x(N+2) coupling matrix.

    Uses Cameron's standard formulation:
        A(Omega) = M + Omega * U - j * (R + L_loss)
        S11 = 1 + 2j * [A^-1]_{0, 0}
        S21 = -2j * [A^-1]_{N+1, 0}
        S12 = -2j * [A^-1]_{0, N+1}
        S22 = 1 + 2j * [A^-1]_{N+1, N+1}

    Supports `filter_type="bandpass"` (exact bandpass mapping centered at `center_freq_mhz`
    with bandwidth `bandwidth_mhz`) and `filter_type="lowpass"` (cutoff `bandwidth_mhz`,
    normalized `Omega = freq_mhz / bandwidth_mhz`).
    """
    m = cm.matrix if isinstance(cm, CouplingMatrix) else np.asarray(cm, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 3:
        raise ValueError(f"Expected square (N+2)x(N+2) matrix with N>=1, got {m.shape}.")
    if not np.all(np.isfinite(m)):
        raise ValueError("Coupling matrix contains non-finite (NaN or Inf) entries.")
    n_plus_2 = m.shape[0]
    n = n_plus_2 - 2

    bw = _validate_positive_finite(bandwidth_mhz, "bandwidth_mhz")
    if filter_type == "bandpass":
        f0 = _validate_positive_finite(center_freq_mhz, "center_freq_mhz")
    elif filter_type == "lowpass":
        f0 = bw
    else:
        raise ValueError(f"Unsupported filter_type '{filter_type}'. Supported: 'bandpass', 'lowpass'.")

    if freq_mhz is not None and omega_norm is not None:
        raise ValueError("Provide at most one of freq_mhz or omega_norm, not both.")

    # Build frequency & normalized Omega axes with strict validation
    if freq_mhz is not None:
        f_arr = np.asarray(freq_mhz, dtype=np.float64)
        if f_arr.ndim != 1 or f_arr.size == 0:
            raise ValueError("freq_mhz must be a non-empty 1D array.")
        if not np.all(np.isfinite(f_arr)):
            raise ValueError("All freq_mhz values must be finite.")
        if filter_type == "bandpass":
            w_arr = bandpass_to_lowpass_omega(f_arr, f0, bw)
        else:
            if np.any(f_arr < 0.0):
                raise ValueError("Lowpass freq_mhz values must be non-negative.")
            w_arr = f_arr / bw
    elif omega_norm is not None:
        w_arr = np.asarray(omega_norm, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.size == 0:
            raise ValueError("omega_norm must be a non-empty 1D array.")
        if not np.all(np.isfinite(w_arr)):
            raise ValueError("All omega_norm values must be finite.")
        if filter_type == "bandpass":
            f_arr = lowpass_to_bandpass_freq_mhz(w_arr, f0, bw)
        else:
            if np.any(w_arr < 0.0):
                raise ValueError("Lowpass omega_norm values must be non-negative.")
            f_arr = w_arr * bw
    else:
        if not isinstance(num_points, int) or num_points < 2:
            raise ValueError(f"num_points must be an integer >= 2 for auto sweep, got {num_points}.")
        sf = _validate_positive_finite(span_factor, "span_factor")
        if filter_type == "bandpass":
            f_start = f0 - sf * bw
            if f_start <= 0.0:
                raise ValueError(
                    f"Auto sweep start frequency ({f_start:.3f} MHz) is non-positive; "
                    f"reduce span_factor ({sf}) or increase center_freq_mhz ({f0})."
                )
            f_stop = f0 + sf * bw
            f_arr = np.linspace(f_start, f_stop, num_points, dtype=np.float64)
            w_arr = bandpass_to_lowpass_omega(f_arr, f0, bw)
        else:
            f_arr = np.linspace(0.0, sf * bw, num_points, dtype=np.float64)
            w_arr = f_arr / bw

    # Reject repeated/non-monotonic frequency points when >= 2 points are given
    if f_arr.size >= 2 and not np.all(np.diff(f_arr) > 0.0):
        raise ValueError("Frequency axis must be strictly increasing with no duplicate points.")

    r_diag = np.zeros(n_plus_2, dtype=np.complex128)
    r_diag[0] = 1.0
    r_diag[-1] = 1.0

    # Inject finite unloaded Q_u loss (uniform or per-resonator non-uniform)
    uniform_sigma: float | None = 0.0
    if unloaded_q is not None:
        fbw = (bw / f0) if filter_type == "bandpass" else 1.0
        if isinstance(unloaded_q, (int, float)):
            q_val = _validate_positive_finite(float(unloaded_q), "unloaded_q")
            uniform_sigma = 1.0 / (fbw * q_val)
            r_diag[1 : n + 1] = uniform_sigma
        else:
            q_list = [float(q) for q in unloaded_q]
            if len(q_list) != n:
                raise ValueError(
                    f"Non-uniform unloaded_q length ({len(q_list)}) must match order ({n})."
                )
            for idx, q in enumerate(q_list):
                _validate_positive_finite(q, f"unloaded_q[{idx}]")
            sig_arr = 1.0 / (fbw * np.asarray(q_list, dtype=np.float64))
            r_diag[1 : n + 1] = sig_arr
            if float(np.max(sig_arr) - np.min(sig_arr)) <= 1e-15:
                uniform_sigma = float(sig_arr[0])
            else:
                uniform_sigma = None

    num_f = len(w_arr)
    if uniform_sigma is not None and num_f >= 8 and _is_real_symmetric(m):
        # Exact O(N^3 + K*N) Schur-complement + real symmetric eigh fast path
        evals, q_mat = np.linalg.eigh(m[1 : n + 1, 1 : n + 1])
        v_mat = q_mat.T @ m[1 : n + 1, [0, n_plus_2 - 1]]
        v0 = v_mat[:, 0]
        v1 = v_mat[:, 1]
        denom = w_arr[:, None] + evals[None, :] - 1j * uniform_sigma
        near_pole = (
            np.min(np.abs(denom), axis=1) < _SCHUR_POLE_GUARD
            if abs(uniform_sigma) < _SCHUR_POLE_GUARD
            else None
        )
        if near_pole is not None and np.any(near_pole):
            safe_denom = np.where(near_pole[:, None], 1.0 + 0j, denom)
            inv_diag = 1.0 / safe_denom
        else:
            inv_diag = 1.0 / denom
        a = (m[0, 0] - 1j) - inv_diag @ (v0 * v0)
        d = (m[n_plus_2 - 1, n_plus_2 - 1] - 1j) - inv_diag @ (v1 * v1)
        b = m[0, n_plus_2 - 1] - inv_diag @ (v0 * v1)
        inv_det = 1.0 / (a * d - b * b)
        g_00 = d * inv_det
        g_0l = -b * inv_det
        g_ll = a * inv_det
        s11 = 1.0 + 2j * g_00
        s21 = -2j * g_0l
        s12 = s21.copy()
        s22 = 1.0 + 2j * g_ll
        # Exact analytical dS21/dOmega = 2j * (modal_l^T modal_0) using Q^T Q = I
        modal_0 = inv_diag * (g_00[:, None] * v0[None, :] + g_0l[:, None] * v1[None, :])
        modal_l = inv_diag * (g_0l[:, None] * v0[None, :] + g_ll[:, None] * v1[None, :])
        ds21_dw: np.ndarray | None = 2j * np.sum(modal_l * modal_0, axis=1)
        if near_pole is not None and np.any(near_pole):
            g0_bad, gl_bad = _solve_direct_port_cols(m, w_arr[near_pole], uniform_sigma)
            s11[near_pole] = 1.0 + 2j * g0_bad[:, 0]
            s21[near_pole] = -2j * g0_bad[:, n_plus_2 - 1]
            s12[near_pole] = -2j * gl_bad[:, 0]
            s22[near_pole] = 1.0 + 2j * gl_bad[:, n_plus_2 - 1]
            ds21_dw[near_pole] = 2j * np.sum(
                gl_bad[:, 1 : n + 1] * g0_bad[:, 1 : n + 1], axis=1
            )
    else:
        # General fallback: batched system A(w) = M + w*U - j*R of shape (K, N+2, N+2)
        base = m.astype(np.complex128) - 1j * np.diag(r_diag)
        a_batch = np.broadcast_to(base, (num_f, n_plus_2, n_plus_2)).copy()
        diag_idx = np.arange(1, n + 1)
        a_batch[:, diag_idx, diag_idx] += w_arr[:, None]

        # Solve simultaneously for ports S (col 0) and L (col N+1) in one LAPACK batch call
        rhs = np.zeros((num_f, n_plus_2, 2), dtype=np.complex128)
        rhs[:, 0, 0] = 1.0
        rhs[:, n_plus_2 - 1, 1] = 1.0
        sol = _solve_linear_batch_safe(a_batch, rhs, diag_idx)

        s11 = 1.0 + 2j * sol[:, 0, 0]
        s21 = -2j * sol[:, n_plus_2 - 1, 0]
        s12 = -2j * sol[:, 0, 1]
        s22 = 1.0 + 2j * sol[:, n_plus_2 - 1, 1]
        if _is_real_symmetric(m):
            ds21_dw = 2j * np.sum(sol[:, 1 : n + 1, 1] * sol[:, 1 : n + 1, 0], axis=1)
        else:
            # Non-reciprocal fallback: solve A^T x = e_{N+1} for exact row (N+1) of A^-1
            rhs_t = np.zeros((num_f, n_plus_2, 1), dtype=np.complex128)
            rhs_t[:, n_plus_2 - 1, 0] = 1.0
            sol_t = _solve_linear_batch_safe(np.swapaxes(a_batch, -1, -2), rhs_t, diag_idx)[:, :, 0]
            ds21_dw = 2j * np.sum(sol_t[:, 1 : n + 1] * sol[:, 1 : n + 1, 0], axis=1)

    eps_floor = 1e-15
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), eps_floor))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), eps_floor))
    s11_phase_deg = np.rad2deg(np.angle(s11))
    s21_phase_deg = np.rad2deg(np.angle(s21))

    # Exact analytical group delay tau_g = -Im((dS21/dOmega) * conj(S21)) / |S21|^2 * (dOmega/d(2*pi*f))
    # Immune to +/-pi phase jumps at finite transmission zeros and coarse-grid unwrapping errors.
    if ds21_dw is not None:
        s21_sq = np.abs(s21) ** 2
        # Guard against +/-1e6 ns numerical spikes right at lossless finite transmission zeros
        # (|S21| < 1e-6 == -120 dB) while preserving exact passband & stopband group delay.
        dphi_dw = np.where(
            s21_sq > 1e-12,
            -np.imag(ds21_dw * np.conj(s21)) / np.maximum(s21_sq, 1e-12),
            0.0,
        )
        if filter_type == "bandpass":
            dw_domega_ns = (1000.0 / (2.0 * np.pi * bw)) * (1.0 + (f0 / f_arr) ** 2)
        else:
            dw_domega_ns = 1000.0 / (2.0 * np.pi * bw)
        group_delay_ns = dphi_dw * dw_domega_ns
    elif num_f >= 2:
        unwrapped_rad = np.unwrap(np.angle(s21))
        freq_hz = f_arr * 1e6
        dphi_df = np.gradient(unwrapped_rad, freq_hz)
        group_delay_ns = (-dphi_df / (2.0 * np.pi)) * 1e9
    else:
        group_delay_ns = np.zeros(num_f, dtype=np.float64)

    return SimulationResult(
        freq_mhz=f_arr,
        omega_norm=w_arr,
        s11=s11,
        s21=s21,
        s12=s12,
        s22=s22,
        s11_db=s11_db,
        s21_db=s21_db,
        s11_phase_deg=s11_phase_deg,
        s21_phase_deg=s21_phase_deg,
        group_delay_ns=group_delay_ns,
    )
