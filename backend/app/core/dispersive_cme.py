"""Stage ④ Wideband Frequency-Dispersive Coupling Matrix Extraction (P1-3a).

Extends standard frequency-invariant CME (``backend/app/core/cme.py``) with a linear
frequency-dispersive coupling model for wideband (FBW > 10%) RF / mmWave filters:

    A(Omega) = (M0 + Omega * M_slope) + Omega * U - j * (R + L_loss)

where ``M_slope`` captures physical dispersive coupling slopes (e.g. iris window / coupled-line
dispersion across wide bandwidths). Initializes cleanly from ``extract_coupling_matrix`` and
refines active coupling edges via bounded Levenberg-Marquardt / TRF least squares.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def least_squares(*args: Any, **kwargs: Any) -> Any:
    from scipy.optimize import least_squares as _least_squares

    return _least_squares(*args, **kwargs)

from app.core.cme import _estimate_single_port_phase, extract_coupling_matrix
from app.core.matrix import CouplingMatrix
from app.core.response import bandpass_to_lowpass_omega


def _safe_batched_solve(a_batch: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve batched complex linear systems A(w) X = RHS with tiny damping / lstsq fallback."""
    try:
        return np.linalg.solve(a_batch, rhs)
    except np.linalg.LinAlgError:
        n_tot = a_batch.shape[-1]
        reg = a_batch + (1e-12j) * np.eye(n_tot, dtype=np.complex128)[None, :, :]
        try:
            return np.linalg.solve(reg, rhs)
        except np.linalg.LinAlgError:
            out = np.empty_like(rhs)
            for k in range(a_batch.shape[0]):
                out[k] = np.linalg.lstsq(a_batch[k], rhs[k], rcond=None)[0]
            return out


def simulate_dispersive_coupling_matrix(
    m0: np.ndarray,
    m_slope: np.ndarray,
    *,
    omega_norm: np.ndarray,
    sigma_loss: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (S11, S21, S22) across normalized lowpass frequency ``omega_norm`` for M(w) = M0 + w * M_slope."""
    m0_arr = np.asarray(m0, dtype=np.float64)
    ms_arr = np.asarray(m_slope, dtype=np.float64)
    n_tot = m0_arr.shape[0]
    n_res = n_tot - 2
    w_arr = np.asarray(omega_norm, dtype=np.float64)

    u_diag = np.zeros(n_tot, dtype=np.float64)
    u_diag[1 : n_res + 1] = 1.0
    u_mat = np.diag(u_diag)

    r_diag = np.zeros(n_tot, dtype=np.float64)
    r_diag[0] = 1.0
    r_diag[n_res + 1] = 1.0
    loss_diag = np.zeros(n_tot, dtype=np.float64)
    loss_diag[1 : n_res + 1] = max(0.0, float(sigma_loss))
    imag_term = -1j * np.diag(r_diag + loss_diag)

    # Vectorized batched solve A(w) = (M0 + w*M_slope) + w*U - j*(R + L_loss)
    base = m0_arr.astype(np.complex128) + imag_term
    slope_c = (ms_arr + u_mat).astype(np.complex128)
    a_batch = base[None, :, :] + w_arr[:, None, None] * slope_c[None, :, :]
    rhs = np.zeros((w_arr.size, n_tot, 2), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    rhs[:, n_res + 1, 1] = 1.0
    sol = _safe_batched_solve(a_batch, rhs)

    s11 = 1.0 + 2j * sol[:, 0, 0]
    s21 = -2j * sol[:, n_res + 1, 0]
    s22 = 1.0 + 2j * sol[:, n_res + 1, 1]
    return s11, s21, s22


def extract_dispersive_coupling_matrix(
    *,
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    order: int,
    target_topology: str = "folded",
    target_matrix: CouplingMatrix | np.ndarray | None = None,
    max_slope_ratio: float = 0.25,
    max_nfev: int = 80,
    base_result: Any | None = None,
    allow_io_dispersion: bool = False,
) -> dict[str, Any]:
    """Extract wideband linear-dispersive coupling matrix M(w) = M0 + w * M_slope and compare RMSE."""
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    s11_arr = np.asarray(s11, dtype=np.complex128)
    s21_arr = np.asarray(s21, dtype=np.complex128)
    s22_arr = np.asarray(s22, dtype=np.complex128)

    # 1. Baseline frequency-invariant extraction via standard CME (reuse if caller already extracted)
    base_res = (
        base_result
        if base_result is not None
        else extract_coupling_matrix(
            freq_mhz=f_arr,
            s11=s11_arr,
            s21=s21_arr,
            s22=s22_arr,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            order=order,
            target_topology=target_topology,
            target_matrix=target_matrix,
        )
    )
    m0_init = np.asarray(base_res.extracted_matrix.matrix, dtype=np.float64).copy()
    n_tot = m0_init.shape[0]
    n_res = n_tot - 2
    fbw = max(1e-4, float(bandwidth_mhz) / max(1e-6, float(center_freq_mhz)))

    # Convert estimated unloaded Q -> normalized loss sigma = 1 / (Q_u * FBW) using harmonic mean
    mean_q = getattr(base_res, "mean_unloaded_q", None)
    if mean_q is None:
        raw_q = getattr(base_res, "estimated_unloaded_q", None)
        if isinstance(raw_q, (list, tuple, np.ndarray)):
            valid_q = [float(x) for x in raw_q if x is not None and math.isfinite(float(x)) and float(x) > 0.0]
            mean_q = float(len(valid_q) / sum(1.0 / q for q in valid_q)) if valid_q else 0.0
        else:
            mean_q = float(raw_q) if raw_q is not None else 0.0
    qu_est = float(mean_q or 0.0)
    sigma_init = (1.0 / (qu_est * fbw)) if qu_est > 10.0 else 0.0

    # Use port-phase de-embedded S-parameters on base_res frequency grid
    f_use = np.asarray(base_res.freq_mhz, dtype=np.float64)
    de_s11 = np.asarray(base_res.deembedded_s11, dtype=np.complex128)
    de_s21 = np.asarray(base_res.deembedded_s21, dtype=np.complex128)
    de_s22 = np.asarray(base_res.deembedded_s22, dtype=np.complex128)

    w_arr = bandpass_to_lowpass_omega(f_use, center_freq_mhz, bandwidth_mhz)
    # Focus fit on passband + transition region (|Omega| <= 2.8) for clean wideband edge accuracy
    u_phys_arr = 2.0 * (f_use - float(center_freq_mhz)) / max(1e-9, float(bandwidth_mhz))
    fit_mask = np.abs(w_arr) <= 2.8
    if int(np.sum(fit_mask)) < max(15, 3 * n_res):
        fit_mask = np.ones_like(w_arr, dtype=bool)
    w_fit = w_arr[fit_mask]
    u_fit = u_phys_arr[fit_mask]
    s11_fit = de_s11[fit_mask]
    s21_fit = de_s21[fit_mask]
    s22_fit = de_s22[fit_mask]

    # Identify active coupling pairs from union of m0_init and target_matrix so edges zeroed by standard CME aren't dropped
    ref_mat_union = (
        np.asarray(target_matrix.matrix, dtype=np.float64)
        if isinstance(target_matrix, CouplingMatrix)
        else (np.asarray(target_matrix, dtype=np.float64) if target_matrix is not None else None)
    )
    active_edges: list[tuple[int, int]] = []
    for i in range(n_tot):
        for j in range(i + 1, n_tot):
            in_init = abs(m0_init[i, j]) > 1e-4
            in_ref = (
                ref_mat_union is not None
                and ref_mat_union.shape == (n_tot, n_tot)
                and abs(ref_mat_union[i, j]) > 1e-4
            )
            if in_init or in_ref:
                active_edges.append((i, j))

    # Evaluate standard (zero-slope) baseline RMSE on complex de-embedded residuals.
    # Normalize by 3 * len(w_fit) (sqrt(2) * RMS over 6*Nf real/imag entries) to match
    # `cme.py`'s exact complex_rmse definition: sqrt(sum(|dS11|^2+|dS21|^2+|dS22|^2)/(3*Nf)).
    s11_std, s21_std, s22_std = simulate_dispersive_coupling_matrix(
        m0_init, np.zeros_like(m0_init), omega_norm=w_fit, sigma_loss=sigma_init
    )
    base_diff = np.concatenate(
        [
            (s11_std - s11_fit).real,
            (s11_std - s11_fit).imag,
            (s21_std - s21_fit).real,
            (s21_std - s21_fit).imag,
            (s22_std - s22_fit).real,
            (s22_std - s22_fit).imag,
        ]
    )
    std_rmse = float(math.sqrt(2.0 * float(np.mean(base_diff * base_diff))))

    def _run_trf_from_seed(
        seed_mat: np.ndarray,
        edges: list[tuple[int, int]],
        *,
        phase_fit: np.ndarray = u_fit,
        s11_target: np.ndarray = s11_fit,
        s21_target: np.ndarray = s21_fit,
        s22_target: np.ndarray = s22_fit,
    ) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float, float, float], float]:
        n_e_loc = len(edges)
        n_params = n_res + 2 * n_e_loc + 5
        eff_nfev = max(int(max_nfev), 6 * n_params)
        x0_loc = np.concatenate(
            [
                np.array([seed_mat[i, i] for i in range(1, n_res + 1)], dtype=np.float64),
                np.array([seed_mat[i, j] for i, j in edges], dtype=np.float64),
                np.zeros(n_e_loc, dtype=np.float64),
                np.array([sigma_init, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            ]
        )
        # Nonzero dispersive slopes on port rows (i=0 or j=N+1) make U + M_slope indefinite
        # and mathematically induce spurious RHP unstable poles; freeze I/O slopes at 0 unless
        # caller explicitly opts into local passband I/O dispersion fitting.
        slope_cap = np.array(
            [
                max(1e-6, float(max_slope_ratio) * max(abs(seed_mat[i, j]), 1e-3))
                if (allow_io_dispersion or (1 <= i <= n_res and 1 <= j <= n_res))
                else 1e-12
                for i, j in edges
            ],
            dtype=np.float64,
        )
        lo_loc = np.concatenate(
            [
                x0_loc[:n_res] - 0.8,
                x0_loc[n_res : n_res + n_e_loc] - np.maximum(0.25, 0.45 * np.abs(x0_loc[n_res : n_res + n_e_loc])),
                -slope_cap,
                np.array([0.0, -0.6, -0.4, -0.6, -0.4]),
            ]
        )
        hi_loc = np.concatenate(
            [
                x0_loc[:n_res] + 0.8,
                x0_loc[n_res : n_res + n_e_loc] + np.maximum(0.25, 0.45 * np.abs(x0_loc[n_res : n_res + n_e_loc])),
                +slope_cap,
                np.array([max(0.2, 4.0 * sigma_init + 0.05), 0.6, 0.4, 0.6, 0.4]),
            ]
        )

        u_diag_loc = np.zeros(n_tot, dtype=np.float64)
        u_diag_loc[1 : n_res + 1] = 1.0
        u_mat_loc = np.diag(u_diag_loc)
        r_diag_loc = np.zeros(n_tot, dtype=np.float64)
        r_diag_loc[0] = 1.0
        r_diag_loc[n_tot - 1] = 1.0
        rhs_loc = np.zeros((w_fit.size, n_tot, 2), dtype=np.complex128)
        rhs_loc[:, 0, 0] = 1.0
        rhs_loc[:, n_tot - 1, 1] = 1.0
        edge_slope_active = [
            bool(allow_io_dispersion or (1 <= i <= n_res and 1 <= j <= n_res)) for i, j in edges
        ]

        def _unpack(
            vec: np.ndarray, *, clamp_pd: bool = False
        ) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float, float, float]]:
            m0_c = np.zeros((n_tot, n_tot), dtype=np.float64)
            ms_c = np.zeros((n_tot, n_tot), dtype=np.float64)
            m0_c[0, 0] = seed_mat[0, 0]
            m0_c[n_tot - 1, n_tot - 1] = seed_mat[n_tot - 1, n_tot - 1]
            for idx_r in range(n_res):
                m0_c[idx_r + 1, idx_r + 1] = vec[idx_r]
            for idx_e, (i, j) in enumerate(edges):
                v0 = vec[n_res + idx_e]
                vs = vec[n_res + n_e_loc + idx_e] if edge_slope_active[idx_e] else 0.0
                m0_c[i, j] = m0_c[j, i] = v0
                ms_c[i, j] = ms_c[j, i] = vs
            if clamp_pd and n_res >= 1:
                ms_rr = ms_c[1 : n_res + 1, 1 : n_res + 1]
                min_eig = float(np.min(np.linalg.eigvalsh(np.eye(n_res) + ms_rr)))
                if min_eig < 0.05:
                    rho_neg = 1.0 - min_eig
                    scale_pd = 0.95 / max(rho_neg, 1e-9)
                    ms_c[1 : n_res + 1, 1 : n_res + 1] *= scale_pd
                if allow_io_dispersion:
                    min_eig_all = float(np.min(np.linalg.eigvalsh(np.eye(n_tot) + ms_c)))
                    if min_eig_all < 0.05:
                        rho_neg_all = 1.0 - min_eig_all
                        scale_all = 0.95 / max(rho_neg_all, 1e-9)
                        ms_c *= scale_all
            sig_idx = n_res + 2 * n_e_loc
            d_ph = (
                float(vec[sig_idx + 1]),
                float(vec[sig_idx + 2]),
                float(vec[sig_idx + 3]),
                float(vec[sig_idx + 4]),
            )
            return m0_c, ms_c, float(vec[sig_idx]), d_ph

        _cache: dict[str, Any] = {"vec": None}

        def _eval_state(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            if _cache["vec"] is not None and np.array_equal(vec, _cache["vec"]):
                return _cache["state"]
            m0_c, ms_c, sig_c, (dp1, dt1, dp2, dt2) = _unpack(vec, clamp_pd=False)
            loss_diag = np.zeros(n_tot, dtype=np.float64)
            loss_diag[1 : n_res + 1] = max(0.0, sig_c)
            base_c = m0_c.astype(np.complex128) - 1j * np.diag(r_diag_loc + loss_diag)
            slope_c = (ms_c + u_mat_loc).astype(np.complex128)
            a_batch = base_c[None, :, :] + w_fit[:, None, None] * slope_c[None, :, :]
            sol = _safe_batched_solve(a_batch, rhs_loc)
            x0 = sol[:, :, 0]
            xl = sol[:, :, 1]
            e1 = np.exp(2j * (dp1 + dt1 * phase_fit))
            e12 = np.exp(1j * ((dp1 + dp2) + (dt1 + dt2) * phase_fit))
            e2 = np.exp(2j * (dp2 + dt2 * phase_fit))
            p11 = (1.0 + 2j * x0[:, 0]) * e1
            p21 = (-2j * x0[:, n_tot - 1]) * e12
            p22 = (1.0 + 2j * xl[:, n_tot - 1]) * e2
            state = (x0, xl, e1, e12, e2, p11, p21, p22)
            _cache["vec"] = vec.copy()
            _cache["state"] = state
            return state

        def _residual(vec: np.ndarray) -> np.ndarray:
            _, _, _, _, _, p11, p21, p22 = _eval_state(vec)
            return np.concatenate(
                [
                    (p11 - s11_target).real,
                    (p11 - s11_target).imag,
                    (p21 - s21_target).real,
                    (p21 - s21_target).imag,
                    (p22 - s22_target).real,
                    (p22 - s22_target).imag,
                ]
            )

        def _jacobian(vec: np.ndarray) -> np.ndarray:
            x0, xl, e1, e12, e2, p11, p21, p22 = _eval_state(vec)
            nf = w_fit.size
            j11 = np.zeros((nf, n_params), dtype=np.complex128)
            j21 = np.zeros((nf, n_params), dtype=np.complex128)
            j22 = np.zeros((nf, n_params), dtype=np.complex128)

            # Diagonal M0[r, r] (r = 1..N)
            for idx_r in range(n_res):
                r = idx_r + 1
                j11[:, idx_r] = -2j * (x0[:, r] * x0[:, r]) * e1
                j21[:, idx_r] = 2j * (xl[:, r] * x0[:, r]) * e12
                j22[:, idx_r] = -2j * (xl[:, r] * xl[:, r]) * e2

            # Symmetric off-diagonal M0[i, j] and dispersive slope M_slope[i, j] (dS/dM_s = w * dS/dM0)
            for idx_e, (i, j) in enumerate(edges):
                c0 = n_res + idx_e
                d11 = -4j * (x0[:, i] * x0[:, j]) * e1
                d21 = 2j * (xl[:, i] * x0[:, j] + xl[:, j] * x0[:, i]) * e12
                d22 = -4j * (xl[:, i] * xl[:, j]) * e2
                j11[:, c0] = d11
                j21[:, c0] = d21
                j22[:, c0] = d22
                if edge_slope_active[idx_e]:
                    cs = n_res + n_e_loc + idx_e
                    j11[:, cs] = w_fit * d11
                    j21[:, cs] = w_fit * d21
                    j22[:, cs] = w_fit * d22

            # Uniform loss sigma (dA/dsigma = -j * U)
            sig_idx = n_res + 2 * n_e_loc
            sum_x0_sq = np.sum(x0[:, 1 : n_res + 1] ** 2, axis=1)
            sum_xl_x0 = np.sum(xl[:, 1 : n_res + 1] * x0[:, 1 : n_res + 1], axis=1)
            sum_xl_sq = np.sum(xl[:, 1 : n_res + 1] ** 2, axis=1)
            j11[:, sig_idx] = -2.0 * sum_x0_sq * e1
            j21[:, sig_idx] = 2.0 * sum_xl_x0 * e12
            j22[:, sig_idx] = -2.0 * sum_xl_sq * e2

            # Residual port phase loading (dp1, dt1, dp2, dt2) in selected phase coordinate
            j11[:, sig_idx + 1] = 2j * p11
            j11[:, sig_idx + 2] = 2j * phase_fit * p11
            j21[:, sig_idx + 1] = 1j * p21
            j21[:, sig_idx + 2] = 1j * phase_fit * p21
            j21[:, sig_idx + 3] = 1j * p21
            j21[:, sig_idx + 4] = 1j * phase_fit * p21
            j22[:, sig_idx + 3] = 2j * p22
            j22[:, sig_idx + 4] = 2j * phase_fit * p22

            return np.vstack([j11.real, j11.imag, j21.real, j21.imag, j22.real, j22.imag])

        opt_loc = least_squares(
            _residual,
            x0_loc,
            jac=_jacobian,
            bounds=(lo_loc, hi_loc),
            method="trf",
            x_scale="jac",
            max_nfev=eff_nfev,
        )
        _, ms_raw, _, _ = _unpack(opt_loc.x, clamp_pd=False)
        m0_o, ms_o, sig_o, dph_o = _unpack(opt_loc.x, clamp_pd=True)
        dp1_o, dt1_o, dp2_o, dt2_o = dph_o
        ph1_o = dp1_o + dt1_o * phase_fit
        ph2_o = dp2_o + dt2_o * phase_fit
        e1_o = np.exp(2j * ph1_o)
        e21_o = np.exp(1j * (ph1_o + ph2_o))
        e2_o = np.exp(2j * ph2_o)

        def _rmse_for_sigma(sig_try: float) -> float:
            p11_t, p21_t, p22_t = simulate_dispersive_coupling_matrix(
                m0_o, ms_o, omega_norm=w_fit, sigma_loss=max(0.0, float(sig_try))
            )
            p11_t = p11_t * e1_o
            p21_t = p21_t * e21_o
            p22_t = p22_t * e2_o
            return float(
                np.sqrt(
                    np.mean(
                        (
                            np.abs(p11_t - s11_target) ** 2
                            + np.abs(p21_t - s21_target) ** 2
                            + np.abs(p22_t - s22_target) ** 2
                        )
                        / 3.0
                    )
                )
            )

        # If strict passivity clamping altered the slope matrix, re-fit scalar loss sigma
        # on the projected passive model so Qu and RMSE stay mutually consistent.
        if float(np.max(np.abs(ms_o - ms_raw))) > 1e-9:
            from scipy.optimize import minimize_scalar

            sig_hi = float(hi_loc[n_res + 2 * n_e_loc])
            res_sig = minimize_scalar(
                _rmse_for_sigma,
                bounds=(0.0, max(sig_hi, 1e-3)),
                method="bounded",
                options={"xatol": 1e-5, "maxiter": 40},
            )
            if math.isfinite(float(res_sig.x)):
                sig_o = max(0.0, float(res_sig.x))
        rmse_o = _rmse_for_sigma(sig_o)
        return m0_o, ms_o, sig_o, dph_o, rmse_o

    used_phase_full = u_phys_arr
    m0_opt, ms_opt, sig_opt, (dp1_opt, dt1_opt, dp2_opt, dt2_opt), disp_rmse = _run_trf_from_seed(
        m0_init, active_edges
    )

    # Multi-start fallback seeded from target_matrix if baseline branch had a sign-flipped edge
    if disp_rmse > 0.03 and target_matrix is not None:
        ref_mat = (
            np.asarray(target_matrix.matrix, dtype=np.float64)
            if isinstance(target_matrix, CouplingMatrix)
            else np.asarray(target_matrix, dtype=np.float64)
        )
        if ref_mat.shape == (n_tot, n_tot):
            ref_edges = [
                (i, j)
                for i in range(n_tot)
                for j in range(i + 1, n_tot)
                if abs(ref_mat[i, j]) > 1e-4
            ]
            if ref_edges:
                m0_ref, ms_ref, sig_ref, dph_ref, rmse_ref = _run_trf_from_seed(ref_mat, ref_edges)
                if rmse_ref < disp_rmse - 1e-4:
                    m0_opt, ms_opt, sig_opt = m0_ref, ms_ref, sig_ref
                    dp1_opt, dt1_opt, dp2_opt, dt2_opt = dph_ref
                    disp_rmse = rmse_ref
                    active_edges = ref_edges

    # Waveguide / dispersive feed-line phase basis check: if linear-f TEM basis still has residual
    # (> 1e-3) on the raw wideband sweep, test Omega-linear port phase de-embedding and adopt if
    # it slashes residual by > 40% (eliminates quadratic Omega vs u_phys bias on dispersive ports).
    if disp_rmse > 1e-3 and f_arr.size == f_use.size and np.allclose(f_arr, f_use, rtol=1e-6, atol=1e-6):
        ms_sq = float(np.sum(m0_init[0, 1 : n_res + 1] ** 2)) or 1.0
        ml_sq = float(np.sum(m0_init[n_res + 1, 1 : n_res + 1] ** 2)) or 1.0
        p1_w, t1_w, _ = _estimate_single_port_phase(w_arr, s11_arr, init_m_sq=ms_sq, u_phys=w_arr)
        p2_w, t2_w, _ = _estimate_single_port_phase(w_arr, s22_arr, init_m_sq=ml_sq, u_phys=w_arr)
        ph1_w = p1_w + t1_w * w_arr
        ph2_w = p2_w + t2_w * w_arr
        de_s11_w = s11_arr * np.exp(-2j * ph1_w)
        de_s21_w = s21_arr * np.exp(-1j * (ph1_w + ph2_w))
        de_s22_w = s22_arr * np.exp(-2j * ph2_w)
        if np.real(np.vdot(de_s21, de_s21_w)) < 0.0:
            de_s21_w = -de_s21_w
        m0_w, ms_w, sig_w, dph_w, rmse_w = _run_trf_from_seed(
            m0_opt,
            active_edges,
            phase_fit=w_fit,
            s11_target=de_s11_w[fit_mask],
            s21_target=de_s21_w[fit_mask],
            s22_target=de_s22_w[fit_mask],
        )
        if rmse_w < 0.6 * disp_rmse:
            m0_opt, ms_opt, sig_opt = m0_w, ms_w, sig_w
            dp1_opt, dt1_opt, dp2_opt, dt2_opt = dph_w
            disp_rmse = rmse_w
            used_phase_full = w_arr

    # If optimizer somehow didn't beat baseline, keep baseline cleanly
    if disp_rmse > std_rmse + 1e-6:
        m0_opt = m0_init
        ms_opt = np.zeros_like(m0_init)
        sig_opt = sigma_init
        dp1_opt = dt1_opt = dp2_opt = dt2_opt = 0.0
        disp_rmse = std_rmse
        used_phase_full = u_phys_arr

    s11_full, s21_full, _ = simulate_dispersive_coupling_matrix(m0_opt, ms_opt, omega_norm=w_arr, sigma_loss=sig_opt)
    ph1_full = dp1_opt + dt1_opt * used_phase_full
    ph2_full = dp2_opt + dt2_opt * used_phase_full
    s11_full = s11_full * np.exp(2j * ph1_full)
    s21_full = s21_full * np.exp(1j * (ph1_full + ph2_full))

    dispersion_edges: list[dict[str, Any]] = []
    for i, j in active_edges:
        lbl_i = "S" if i == 0 else ("L" if i == n_res + 1 else f"R{i}")
        lbl_j = "S" if j == 0 else ("L" if j == n_res + 1 else f"R{j}")
        v0 = float(m0_opt[i, j])
        vs = float(ms_opt[i, j])
        dispersion_edges.append(
            {
                "edge": f"{lbl_i}-{lbl_j}",
                "i": i,
                "j": j,
                "m0": round(v0, 5),
                "m_slope": round(vs, 5),
                "dispersion_pct_per_unit_omega": round(100.0 * vs / max(1e-6, abs(v0)), 2),
            }
        )

    rmse_improvement_pct = (
        round(100.0 * (std_rmse - disp_rmse) / max(1e-9, std_rmse), 2) if std_rmse > 1e-9 else 0.0
    )
    qu_disp = round(1.0 / (sig_opt * fbw), 1) if sig_opt > 1e-7 else None

    return {
        "order": n_res,
        "fbw_pct": round(100.0 * fbw, 2),
        "standard_rmse": round(std_rmse, 6),
        "dispersive_rmse": round(disp_rmse, 6),
        "rmse_improvement_pct": rmse_improvement_pct,
        "estimated_unloaded_q": qu_disp,
        "m0_matrix": np.round(m0_opt, 6).tolist(),
        "m_slope_matrix": np.round(ms_opt, 6).tolist(),
        "dispersion_edges": dispersion_edges,
        "freq_mhz": [round(float(f), 3) for f in f_use],
        "fitted_s11_db": [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s11_full],
        "fitted_s21_db": [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s21_full],
        "base_cme_rmse": round(float(getattr(base_res, "complex_rmse", std_rmse)), 6),
        "residual_port_phase": [
            round(float(dp1_opt), 6),
            round(float(dt1_opt), 6),
            round(float(dp2_opt), 6),
            round(float(dt2_opt), 6),
        ],
    }
