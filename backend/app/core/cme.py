"""Coupling Matrix Extraction & Diagnostics Engine (CME) — strictly Zero-IO.

Pipeline:
1. Input validation, optional passband cropping, and Savitzky-Golay complex smoothing.
2. Automatic port phase loading estimation & de-embedding (PhaseRemove) using
   two-stopband wrap-immune linear+1/Omega regression and complex circular refinement.
3. Complex Relaxed Vector Fitting (Gustavsen & Semlyen 1999 / Deschrijver 2008 fast QR)
   on bounded S-parameters -> analytic continuation of Y(s) on a shifted Bromwich line
   -> Vector Fitting on Y(s) -> exact transversal N+2 coupling matrix & loss estimate.
4. Givens rotation alignment to canonical topology (folded, inline, CQ, CT, cul-de-sac,
   arrow) or projection onto arbitrary target sparsity masks + spanning-tree sign alignment.
5. Joint lossy Levenberg-Marquardt / TRF refinement with exact vectorized analytical
   Jacobians over active coupling entries, uniform or non-uniform unloaded Q_u, and
   residual port phase offset/slope.
6. Diagnostic Delta-M decomposition (per-cavity frequency detuning in MHz and
   per-coupling percentage error).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np


def least_squares(*args, **kwargs):  # type: ignore[no-untyped-def]
    from scipy.optimize import least_squares as _least_squares

    return _least_squares(*args, **kwargs)


def savgol_filter(*args, **kwargs):  # type: ignore[no-untyped-def]
    from scipy.signal import savgol_filter as _savgol_filter

    return _savgol_filter(*args, **kwargs)

from app.core.matrix import CouplingMatrix, canonicalize_signs
from app.core.response import (
    SimulationResult,
    bandpass_to_lowpass_omega,
    simulate_coupling_matrix,
    solve_port_columns_schur_eigh,
)
from app.core.synth import transform_topology, transversal_to_folded
from app.core.topology_opt import (
    box_section_mask,
    dual_ct_mask,
    extended_box_mask,
    multi_cq_mask,
)

LossFitMode = Literal["none", "uniform", "nonuniform"]
VALID_TOPOLOGIES = frozenset(
    {"folded", "inline", "cq", "ct", "cul_de_sac", "arrow", "box", "extended_box", "custom"}
)
VALID_LOSS_MODES = frozenset({"none", "uniform", "nonuniform"})


@dataclass(frozen=True)
class PortPhaseEstimate:
    """Estimated linear port phase loading model phi_p(u) = phi0 + tau * u."""

    port1_phase_rad: float
    port1_slope_rad_per_omega: float
    port2_phase_rad: float
    port2_slope_rad_per_omega: float
    port1_phase_deg: float
    port2_phase_deg: float
    port1_delay_ns: float
    port2_delay_ns: float
    phase_basis: Literal["u_phys", "omega"] = "u_phys"


@dataclass(frozen=True)
class ResonatorDetuning:
    """Diagnostic frequency detuning for a single resonator cavity."""

    index: int
    label: str
    ideal_mii: float
    extracted_mii: float
    delta_mii: float
    delta_freq_mhz: float
    estimated_qu: float | None


@dataclass(frozen=True)
class CouplingErrorItem:
    """Diagnostic coupling error for a single nonzero coupling pair."""

    row: int
    col: int
    label: str
    ideal_value: float
    extracted_value: float
    delta_value: float
    error_pct: float | None


@dataclass(frozen=True)
class CmeResult:
    """Complete Coupling Matrix Extraction result and diagnostic breakdown."""

    extracted_matrix: CouplingMatrix
    delta_matrix: np.ndarray | None
    port_phase: PortPhaseEstimate
    estimated_loss_sigma: tuple[float, ...]
    estimated_unloaded_q: tuple[float | None, ...]
    mean_unloaded_q: float | None
    freq_mhz: np.ndarray
    measured_s11: np.ndarray
    measured_s21: np.ndarray
    measured_s22: np.ndarray
    deembedded_s11: np.ndarray
    deembedded_s21: np.ndarray
    deembedded_s22: np.ndarray
    reconstructed_s11: np.ndarray
    reconstructed_s21: np.ndarray
    reconstructed_s22: np.ndarray
    reconstructed_response: SimulationResult
    complex_rmse: float
    passband_s21_rmse_db: float
    passband_s11_rmse_db: float
    passband_rmse_db: float
    resonator_detunings: tuple[ResonatorDetuning, ...]
    coupling_errors: tuple[CouplingErrorItem, ...]
    method_used: str
    converged: bool
    blind_port_sign_ambiguity: bool = False
    warnings: tuple[str, ...] = ()


@dataclass
class TimeDomainGateResult:
    """Result of VNA-style IFFT time-domain gating for fixture/connector reflection removal."""

    freq_mhz: np.ndarray
    s11_gated: np.ndarray
    s21_gated: np.ndarray
    s22_gated: np.ndarray
    time_ns: np.ndarray
    h11_raw_db: np.ndarray
    h21_raw_db: np.ndarray
    h11_gated_db: np.ndarray
    h21_gated_db: np.ndarray
    gate_start_ns: float
    gate_stop_ns: float
    suggested_start_ns: float
    suggested_stop_ns: float
    time_resolution_ns: float
    max_unambiguous_ns: float


def _build_raised_cosine_gate(
    time_ns: np.ndarray,
    gate_start_ns: float,
    gate_stop_ns: float,
    taper_fraction: float = 0.14,
) -> np.ndarray:
    """Smooth raised-cosine (Tukey) time-domain bandpass gate in [gate_start_ns, gate_stop_ns]."""
    lo = float(min(gate_start_ns, gate_stop_ns))
    hi = float(max(gate_start_ns, gate_stop_ns))
    span = max(hi - lo, 1e-6)
    taper = max(1e-6, span * max(0.02, min(0.45, taper_fraction)))
    gate = np.zeros_like(time_ns, dtype=np.float64)

    inner_lo = lo + taper
    inner_hi = hi - taper
    if inner_hi >= inner_lo:
        gate[(time_ns >= inner_lo) & (time_ns <= inner_hi)] = 1.0
        rise = (time_ns >= lo) & (time_ns < inner_lo)
        fall = (time_ns > inner_hi) & (time_ns <= hi)
        gate[rise] = 0.5 * (1.0 - np.cos(math.pi * (time_ns[rise] - lo) / taper))
        gate[fall] = 0.5 * (1.0 + np.cos(math.pi * (time_ns[fall] - inner_hi) / taper))
    else:
        inside = (time_ns >= lo) & (time_ns <= hi)
        gate[inside] = 0.5 * (1.0 - np.cos(2.0 * math.pi * (time_ns[inside] - lo) / span))
    return gate


def apply_time_domain_gating(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    gate_start_ns: float | None = None,
    gate_stop_ns: float | None = None,
    taper_fraction: float = 0.14,
) -> TimeDomainGateResult:
    """Apply VNA-style IFFT time-domain gating to strip out-of-window fixture/cable reflections.

    Uses zero-padded complex IFFT with an exact invertible uniform-grid mapping so a wide gate
    preserves the original S-parameters cleanly while rejecting late multipath / connector echoes.
    """
    f = np.asarray(freq_mhz, dtype=np.float64)
    s11_c = np.asarray(s11, dtype=np.complex128)
    s21_c = np.asarray(s21, dtype=np.complex128)
    s22_c = np.asarray(s22, dtype=np.complex128)
    if f.ndim != 1 or s11_c.ndim != 1 or s21_c.ndim != 1 or s22_c.ndim != 1:
        raise ValueError("Time-domain gating inputs must be 1-D arrays.")
    n_pts = len(f)
    if not (len(s11_c) == len(s21_c) == len(s22_c) == n_pts):
        raise ValueError("freq_mhz, s11, s21, and s22 must have identical lengths.")
    if n_pts < 11:
        raise ValueError("Time-domain gating requires at least 11 frequency points.")
    if not (
        np.all(np.isfinite(f))
        and np.all(np.isfinite(s11_c))
        and np.all(np.isfinite(s21_c))
        and np.all(np.isfinite(s22_c))
    ):
        raise ValueError("Time-domain gating inputs must contain only finite values.")
    if not np.all(np.diff(f) > 0.0):
        raise ValueError("freq_mhz must be strictly increasing for time-domain gating.")

    f_span = float(f[-1] - f[0])
    if f_span <= 1e-6:
        raise ValueError("Frequency span must be strictly positive for time-domain gating.")

    # Resample onto an exact uniform frequency grid if input spacing is irregular
    df_arr = np.diff(f)
    is_uniform = bool(np.max(np.abs(df_arr - np.mean(df_arr))) <= 1e-4 * np.mean(df_arr))
    if is_uniform:
        f_u = f
        s11_u, s21_u, s22_u = s11_c, s21_c, s22_c
    else:
        f_u = np.linspace(f[0], f[-1], n_pts)
        s11_u = np.interp(f_u, f, s11_c.real) + 1j * np.interp(f_u, f, s11_c.imag)
        s21_u = np.interp(f_u, f, s21_c.real) + 1j * np.interp(f_u, f, s21_c.imag)
        s22_u = np.interp(f_u, f, s22_c.real) + 1j * np.interp(f_u, f, s22_c.imag)

    df_mhz = float((f_u[-1] - f_u[0]) / max(1, n_pts - 1))
    n_fft = 1
    while n_fft < max(4 * n_pts, 1024):
        n_fft <<= 1

    # Unwrapped signed time axis in [-T_max/2, +T_max/2) ns
    max_unamb_ns = 1000.0 / df_mhz
    dt_ns = max_unamb_ns / n_fft
    t_res_ns = 1000.0 / f_span
    idx_signed = np.fft.fftfreq(n_fft, d=1.0) * n_fft  # [-n_fft/2 .. n_fft/2 - 1]
    t_signed_ns = idx_signed * dt_ns

    # Use a gentle Hann window ONLY for estimating the clean visual impulse profile & peak delay
    win = np.hanning(n_pts)
    win_norm = float(np.sum(win)) / n_pts
    h11_vis_raw = np.fft.ifft(s11_u * win, n=n_fft) / max(win_norm, 1e-9)
    h21_vis_raw = np.fft.ifft(s21_u * win, n=n_fft) / max(win_norm, 1e-9)

    # Auto-suggest gate around the filter's physical transmission impulse
    pos_mask = (t_signed_ns >= -2.0 * t_res_ns) & (t_signed_ns <= 0.45 * max_unamb_ns)
    pos_indices = np.where(pos_mask)[0]
    if pos_indices.size > 0:
        pk_local = pos_indices[int(np.argmax(np.abs(h21_vis_raw[pos_indices])))]
        t_peak = float(t_signed_ns[pk_local])
    else:
        t_peak = 2.0 * t_res_ns

    sugg_start = round(max(-0.25 * max_unamb_ns, min(-1.5 * t_res_ns, t_peak - 3.5 * t_res_ns)), 2)
    sugg_stop = round(min(0.46 * max_unamb_ns, max(t_peak + 8.0 * t_res_ns, 3.8 * abs(t_peak) + 5.0 * t_res_ns)), 2)
    if sugg_stop <= sugg_start + t_res_ns:
        sugg_stop = round(min(0.46 * max_unamb_ns, sugg_start + 6.0 * t_res_ns), 2)

    g_start = sugg_start if gate_start_ns is None else float(gate_start_ns)
    g_stop = sugg_stop if gate_stop_ns is None else float(gate_stop_ns)
    if not (math.isfinite(g_start) and math.isfinite(g_stop)):
        raise ValueError("gate_start_ns and gate_stop_ns must be finite numbers.")
    if g_stop <= g_start:
        raise ValueError(f"gate_stop_ns ({g_stop}) must be greater than gate_start_ns ({g_start}).")

    gate_vec = _build_raised_cosine_gate(t_signed_ns, g_start, g_stop, taper_fraction=taper_fraction)

    # Exact invertible complex gating: IFFT -> gate -> FFT
    # Subtract boundary linear baseline from S11/S22 before gating so out-of-band |S11|≈1 does not ring at edges
    def _gate_trace(arr: np.ndarray, subtract_edge_line: bool) -> np.ndarray:
        if subtract_edge_line:
            t_lin = np.linspace(0.0, 1.0, n_pts)
            baseline = arr[0] * (1.0 - t_lin) + arr[-1] * t_lin
            resid = arr - baseline
            td = np.fft.ifft(resid, n=n_fft)
            gated = np.fft.fft(td * gate_vec)[:n_pts] + baseline
            return gated
        td = np.fft.ifft(arr, n=n_fft)
        return np.fft.fft(td * gate_vec)[:n_pts]

    s11_g_u = _gate_trace(s11_u, subtract_edge_line=True)
    s21_g_u = _gate_trace(s21_u, subtract_edge_line=False)
    s22_g_u = _gate_trace(s22_u, subtract_edge_line=True)

    # Map back onto original frequency grid if resampled
    if is_uniform:
        s11_g, s21_g, s22_g = s11_g_u, s21_g_u, s22_g_u
    else:
        s11_g = np.interp(f, f_u, s11_g_u.real) + 1j * np.interp(f, f_u, s11_g_u.imag)
        s21_g = np.interp(f, f_u, s21_g_u.real) + 1j * np.interp(f, f_u, s21_g_u.imag)
        s22_g = np.interp(f, f_u, s22_g_u.real) + 1j * np.interp(f, f_u, s22_g_u.imag)

    # Visual time-domain display slice around [-0.15*T_max, +0.48*T_max] sorted ascending
    order_t = np.argsort(t_signed_ns)
    t_sorted = t_signed_ns[order_t]
    vis_mask = (t_sorted >= max(-0.20 * max_unamb_ns, g_start - 12.0 * t_res_ns)) & (
        t_sorted <= min(0.48 * max_unamb_ns, max(g_stop + 12.0 * t_res_ns, sugg_stop + 8.0 * t_res_ns))
    )
    vis_idx = order_t[vis_mask]
    # Decimate visual TD profile to <= 360 points for snappy ECharts rendering
    if vis_idx.size > 360:
        vis_idx = vis_idx[np.linspace(0, vis_idx.size - 1, 360, dtype=int)]

    h11_vis_gated = np.fft.ifft(s11_g_u * win, n=n_fft) / max(win_norm, 1e-9)
    h21_vis_gated = np.fft.ifft(s21_g_u * win, n=n_fft) / max(win_norm, 1e-9)
    to_db = lambda x: np.clip(20.0 * np.log10(np.maximum(np.abs(x), 1e-7)), -110.0, 5.0)

    return TimeDomainGateResult(
        freq_mhz=f,
        s11_gated=s11_g,
        s21_gated=s21_g,
        s22_gated=s22_g,
        time_ns=t_signed_ns[vis_idx],
        h11_raw_db=to_db(h11_vis_raw[vis_idx]),
        h21_raw_db=to_db(h21_vis_raw[vis_idx]),
        h11_gated_db=to_db(h11_vis_gated[vis_idx]),
        h21_gated_db=to_db(h21_vis_gated[vis_idx]),
        gate_start_ns=round(g_start, 3),
        gate_stop_ns=round(g_stop, 3),
        suggested_start_ns=sugg_start,
        suggested_stop_ns=sugg_stop,
        time_resolution_ns=round(t_res_ns, 3),
        max_unambiguous_ns=round(max_unamb_ns, 2),
    )


# ---------------------------------------------------------------------------
# 1. Preprocessing: validation, passband cropping & smoothing
# ---------------------------------------------------------------------------


def preprocess_s_parameters(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    order: int,
    crop_span_factor: float | None = None,
    smooth_window: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate, optionally crop around passband, and optionally smooth 2-port S-data."""
    if not isinstance(order, int) or order < 2 or order > 16:
        raise ValueError(f"order must be an integer in [2, 16], got {order}.")
    if not (math.isfinite(center_freq_mhz) and center_freq_mhz >= 1e-6):
        raise ValueError(f"center_freq_mhz must be finite and >= 1e-6, got {center_freq_mhz}.")
    if not (math.isfinite(bandwidth_mhz) and bandwidth_mhz >= 1e-6):
        raise ValueError(f"bandwidth_mhz must be finite and >= 1e-6, got {bandwidth_mhz}.")

    f = np.asarray(freq_mhz, dtype=np.float64)
    s11_c = np.asarray(s11, dtype=np.complex128)
    s21_c = np.asarray(s21, dtype=np.complex128)
    s22_c = np.asarray(s22, dtype=np.complex128)

    if f.ndim != 1 or s11_c.shape != f.shape or s21_c.shape != f.shape or s22_c.shape != f.shape:
        raise ValueError("freq_mhz, s11, s21, s22 must be 1D arrays of equal length.")
    if len(f) < max(2 * order + 5, 15):
        raise ValueError(
            f"At least {max(2 * order + 5, 15)} frequency points are required for order {order}."
        )
    if not (np.all(np.isfinite(f)) and np.all(f > 0.0)):
        raise ValueError("freq_mhz must contain strictly positive finite values.")
    if not np.all(np.diff(f) > 0.0):
        raise ValueError("freq_mhz must be strictly increasing.")
    if not (
        np.all(np.isfinite(s11_c)) and np.all(np.isfinite(s21_c)) and np.all(np.isfinite(s22_c))
    ):
        raise ValueError("S-parameter arrays must contain finite complex numbers.")

    omega = bandpass_to_lowpass_omega(f, center_freq_mhz, bandwidth_mhz)
    if float(np.min(omega)) > 0.5 or float(np.max(omega)) < -0.5:
        raise ValueError(
            "Frequency sweep does not overlap the filter passband "
            f"(center={center_freq_mhz} MHz, BW={bandwidth_mhz} MHz)."
        )

    if crop_span_factor is not None:
        if not (math.isfinite(crop_span_factor) and crop_span_factor >= 1.2):
            raise ValueError("crop_span_factor must be finite and >= 1.2.")
        keep = np.abs(omega) <= crop_span_factor
        if int(np.sum(keep)) < max(2 * order + 5, 15):
            raise ValueError(
                f"Passband cropping (span={crop_span_factor}) left too few frequency points "
                f"({int(np.sum(keep))})."
            )
        f = f[keep]
        omega = omega[keep]
        s11_c = s11_c[keep]
        s21_c = s21_c[keep]
        s22_c = s22_c[keep]

    if smooth_window > 0:
        if smooth_window < 3 or smooth_window % 2 == 0 or smooth_window >= len(f):
            raise ValueError(
                f"smooth_window must be 0 or an odd integer in [3, {len(f) - 1}], got {smooth_window}."
            )
        poly = min(3, smooth_window - 1)
        s11_c = savgol_filter(s11_c.real, smooth_window, poly) + 1j * savgol_filter(
            s11_c.imag, smooth_window, poly
        )
        s21_c = savgol_filter(s21_c.real, smooth_window, poly) + 1j * savgol_filter(
            s21_c.imag, smooth_window, poly
        )
        s22_c = savgol_filter(s22_c.real, smooth_window, poly) + 1j * savgol_filter(
            s22_c.imag, smooth_window, poly
        )

    return f, omega, s11_c, s21_c, s22_c


# ---------------------------------------------------------------------------
# 2. Automatic Port Phase Loading Estimation & De-embedding (PhaseRemove)
# ---------------------------------------------------------------------------


def _wrap_angle_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _estimate_single_port_phase(
    omega: np.ndarray,
    s_pp: np.ndarray,
    init_m_sq: float = 1.0,
    u_phys: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Estimate (phi0, tau, oob_cost) in S_pp_meas(f) = exp(j*2*(phi0 + tau*u_coord)) * S_pp_int(Omega).

    Parameterizing electrical cable/feed delay in physical normalized frequency
    ``u_phys = 2 * (f - f0) / BW`` makes ``phi(f) = phi0 - 2*pi*t_d*(f - f0)`` exact for
    arbitrary fractional bandwidths and long VNA cables (zero quadratic Omega distortion).
    """
    u_coord = omega if u_phys is None else np.asarray(u_phys, dtype=np.float64)
    mag = np.abs(s_pp)
    # Select out-of-band points with strong reflection (well outside passband |w| >= 1.45)
    oob = (np.abs(omega) >= 1.45) & (mag >= 0.78)
    if int(np.sum(oob)) < 8:
        oob = (np.abs(omega) >= 1.25) & (mag >= 0.55)
    if int(np.sum(oob)) < 6:
        n_edge = max(3, len(omega) // 5)
        oob = np.zeros(len(omega), dtype=bool)
        oob[:n_edge] = True
        oob[-n_edge:] = True

    # Exclude points near Omega == 0 to prevent 1/w_oob singular denominators on asymmetric sweeps
    nz_oob = oob & (np.abs(omega) >= 0.08)
    if int(np.sum(nz_oob)) >= 4:
        oob = nz_oob
    else:
        top_k = min(len(omega), max(4, len(omega) // 3))
        far_idx = np.argsort(np.abs(omega))[-top_k:]
        oob = np.zeros(len(omega), dtype=bool)
        oob[far_idx] = True
        oob &= np.abs(omega) >= 1e-4
        if not np.any(oob):
            return 0.0, 0.0, 0.0

    w_oob = omega[oob]
    u_oob = u_coord[oob]
    s_oob = s_pp[oob]
    m_oob = np.maximum(np.abs(s_oob), 1e-12)
    z_oob = -s_oob / m_oob
    weights = np.clip(m_oob, 0.1, 1.0) ** 2

    m_sq_0 = float(np.clip(init_m_sq, 0.1, 4.0))
    # Pre-remove physical 2-pole continued-fraction OOB curvature:
    # arg(-S_pp_int) ~= 2 * arctan(m_p^2 / (w - k_p^2 / w))
    w_min_abs = float(np.min(np.abs(w_oob)))
    k_sq_max = min(0.95, 0.65 * (w_min_abs**2))
    k_sq_0 = min(0.55, 0.5 * k_sq_max)
    z_lin = z_oob * np.exp(-2j * np.arctan(m_sq_0 / (w_oob - k_sq_0 / w_oob)))

    # Gap-safe pairwise wrapped phase-difference slope estimator (immune to 2*pi unwrap jumps
    # across stopband TZ notches or long cables where large gaps exceed pi radians).
    left = w_oob < 0.0
    right = w_oob > 0.0
    n_l = int(np.sum(left))
    n_r = int(np.sum(right))

    def _side_slopes(u_s: np.ndarray, z_s: np.ndarray) -> list[float]:
        if u_s.size < 2:
            return []
        du = np.diff(u_s)
        pos_du = du[du > 1e-9]
        if pos_du.size == 0:
            return []
        med_du = float(np.median(pos_du))
        adj = (du > 1e-9) & (du <= max(2.5 * med_du, 1e-6))
        if not np.any(adj):
            adj = du > 1e-9
        dphi = np.angle(z_s[1:][adj] * np.conj(z_s[:-1][adj]))
        return (dphi / du[adj]).tolist()

    local_slopes = _side_slopes(u_oob[left], z_lin[left]) + _side_slopes(u_oob[right], z_lin[right])
    if local_slopes:
        b_init = float(np.median(np.asarray(local_slopes, dtype=np.float64)))
    elif n_l >= 2 and n_r >= 2:
        ul = u_oob[left]
        ur = u_oob[right]
        psi_l = np.unwrap(np.angle(z_lin[left]))
        psi_r = np.unwrap(np.angle(z_lin[right]))
        rows = np.zeros((n_l + n_r, 3), dtype=np.float64)
        rows[:n_l, 0] = 1.0
        rows[n_l:, 1] = 1.0
        rows[:n_l, 2] = ul
        rows[n_l:, 2] = ur
        rhs = np.concatenate([psi_l, psi_r])
        sw = np.sqrt(np.concatenate([weights[left], weights[right]]))
        sol, *_ = np.linalg.lstsq(rows * sw[:, None], rhs * sw, rcond=None)
        b_init = float(sol[2])
    else:
        b_init = 0.0

    # Circular mean for 2*phi0 modulo 2*pi across both stopbands simultaneously
    if not math.isfinite(b_init):
        b_init = 0.0
    b_bound = max(40.0, min(600.0, abs(b_init) + 20.0))
    b_init = float(np.clip(b_init, -b_bound + 1e-3, b_bound - 1e-3))
    de_rotated = z_lin * np.exp(-1j * (b_init * u_oob))
    a_init = float(np.angle(np.sum(weights * de_rotated)))
    if not math.isfinite(a_init):
        a_init = 0.0
    a_init = float(np.clip(a_init, -2.0 * math.pi + 1e-3, 2.0 * math.pi - 1e-3))
    k_sq_hi = max(1e-6, k_sq_max)
    k_sq_0 = float(np.clip(k_sq_0, 0.0, k_sq_hi))

    # Constrained circular nonlinear refinement on 2-pole OOB continued-fraction phase model
    sw_oob = np.sqrt(weights)
    inv_w = 1.0 / w_oob

    def _res(p: np.ndarray) -> np.ndarray:
        denom = w_oob - p[3] * inv_w
        phase = p[0] + p[1] * u_oob + 2.0 * np.arctan(p[2] / denom)
        diff = sw_oob * (np.exp(1j * phase) - z_oob)
        return np.concatenate([diff.real, diff.imag])

    opt = least_squares(
        _res,
        x0=np.array([a_init, b_init, m_sq_0, k_sq_0], dtype=np.float64),
        bounds=([-2.0 * math.pi, -b_bound, 0.05, 0.0], [2.0 * math.pi, b_bound, 5.0, k_sq_hi]),
        max_nfev=60,
    )
    two_phi0 = _wrap_angle_pi(float(opt.x[0]))
    two_tau = float(opt.x[1])
    oob_rms = float(np.sqrt(np.mean(opt.fun**2))) if opt.fun.size else 0.0
    return 0.5 * two_phi0, 0.5 * two_tau, oob_rms


def _select_phase_coordinate(
    omega: np.ndarray,
    s11: np.ndarray,
    s22: np.ndarray,
    u_phys: np.ndarray,
    init_ms_sq: float = 1.0,
    init_ml_sq: float = 1.0,
    use_s22: bool = True,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Select exact physical-frequency TEM delay basis (u_phys) unless OOB phase strongly prefers Omega."""
    phi1_u, tau1_u, rms1_u = _estimate_single_port_phase(
        omega, s11, init_m_sq=init_ms_sq, u_phys=u_phys
    )
    if use_s22:
        phi2_u, tau2_u, rms2_u = _estimate_single_port_phase(
            omega, s22, init_m_sq=init_ml_sq, u_phys=u_phys
        )
        cost_u = math.hypot(rms1_u, rms2_u)
        slope_sum = abs(tau1_u) + abs(tau2_u)
    else:
        phi2_u, tau2_u, rms2_u = 0.0, 0.0, 0.0
        cost_u = rms1_u
        slope_sum = abs(tau1_u)
    if slope_sum > 0.05 and cost_u > 2e-3:
        phi1_w, tau1_w, rms1_w = _estimate_single_port_phase(
            omega, s11, init_m_sq=init_ms_sq, u_phys=omega
        )
        if use_s22:
            phi2_w, tau2_w, rms2_w = _estimate_single_port_phase(
                omega, s22, init_m_sq=init_ml_sq, u_phys=omega
            )
            cost_w = math.hypot(rms1_w, rms2_w)
        else:
            phi2_w, tau2_w = 0.0, 0.0
            cost_w = rms1_w
        if cost_w < 0.65 * cost_u:
            return omega, (phi1_w, tau1_w), (phi2_w, tau2_w)
    return u_phys, (phi1_u, tau1_u), (phi2_u, tau2_u)


def estimate_and_remove_port_phase(
    omega: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    bandwidth_mhz: float,
    target_s21: np.ndarray | None = None,
    init_ms_sq: float = 1.0,
    init_ml_sq: float = 1.0,
    u_phys: np.ndarray | None = None,
    use_s22: bool = True,
) -> tuple[PortPhaseEstimate, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate port phase loading and return de-embedded (S11, S21, S22)."""
    u_coord = omega if u_phys is None else np.asarray(u_phys, dtype=np.float64)
    phi10, tau1, _ = _estimate_single_port_phase(omega, s11, init_m_sq=init_ms_sq, u_phys=u_coord)
    phi1 = phi10 + tau1 * u_coord
    if use_s22:
        phi20, tau2, _ = _estimate_single_port_phase(omega, s22, init_m_sq=init_ml_sq, u_phys=u_coord)
    elif target_s21 is not None:
        # 1-path T/R VNA (no measured S22): derive Port-2 phase strictly from S21 after removing phi1
        s21_rem = s21 * np.exp(-1j * phi1)
        pb = (np.abs(omega) <= 1.25) & (np.abs(s21_rem) > 1e-3) & (np.abs(target_s21) > 1e-3)
        if np.count_nonzero(pb) >= 3:
            ratio = s21_rem[pb] / target_s21[pb]
            u_pb = u_coord[pb]
            w_pb = np.abs(s21_rem[pb]) * np.abs(target_s21[pb])
            ang_pb = np.unwrap(np.angle(ratio))
            A = np.column_stack([np.ones_like(u_pb), u_pb])
            sw = np.sqrt(np.maximum(w_pb, 1e-12))
            sol, *_ = np.linalg.lstsq(A * sw[:, None], ang_pb * sw, rcond=None)
            phi20 = _wrap_angle_pi(float(sol[0])) if math.isfinite(float(sol[0])) else 0.0
            tau2 = float(np.clip(float(sol[1]), -60.0, 60.0)) if math.isfinite(float(sol[1])) else 0.0
        else:
            phi20, tau2 = 0.0, 0.0
    else:
        phi20, tau2 = 0.0, 0.0

    phi2 = phi20 + tau2 * u_coord

    s11_d = s11 * np.exp(-2j * phi1)
    s22_d = s22 * np.exp(-2j * phi2)
    s21_d = s21 * np.exp(-1j * (phi1 + phi2))

    # Resolve the +/-1 sign ambiguity (half-wave pi shift on phi20) using target_s21 if available
    if target_s21 is not None:
        pb = np.abs(omega) <= 1.25
        corr = np.vdot(target_s21[pb], s21_d[pb]) if np.any(pb) else np.vdot(target_s21, s21_d)
        if corr.real < 0.0:
            phi20 = _wrap_angle_pi(phi20 + math.pi)
            s21_d = -s21_d

    # Exact electrical delay t_d [ns]: phi(f) = phi0 + tau * [2*(f-f0)/BW] = phi0 - 2*pi*t_d*(f-f0)
    # => t_d = -tau / (pi * BW_Hz)
    delay1_ns = (-tau1 / (math.pi * bandwidth_mhz * 1e6)) * 1e9
    delay2_ns = (-tau2 / (math.pi * bandwidth_mhz * 1e6)) * 1e9

    est = PortPhaseEstimate(
        port1_phase_rad=phi10,
        port1_slope_rad_per_omega=tau1,
        port2_phase_rad=phi20,
        port2_slope_rad_per_omega=tau2,
        port1_phase_deg=math.degrees(phi10),
        port2_phase_deg=math.degrees(phi20),
        port1_delay_ns=delay1_ns,
        port2_delay_ns=delay2_ns,
    )
    return est, s11_d, s21_d, s22_d


# ---------------------------------------------------------------------------
# 3. Complex Relaxed Vector Fitting (Gustavsen 2006 / Fast QR Deschrijver 2008)
# ---------------------------------------------------------------------------


def vector_fit_rational(
    s: np.ndarray,
    f_cols: np.ndarray,
    order: int,
    init_poles: np.ndarray | None = None,
    n_iter: int = 12,
    enforce_stable: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a multi-component complex rational function with N common poles:

        f_j(s) ~= d_j + sum_{m=1}^{N} c_{j,m} / (s - p_m)

    Parameters
    ----------
    s : ndarray, shape (Nf,)
        Complex evaluation points (e.g. j*Omega or sigma_shift + j*Omega).
    f_cols : ndarray, shape (Nf, K)
        K complex data columns sharing the same N poles.
    order : int
        Number of poles N.
    """
    n_f, n_k = f_cols.shape
    if init_poles is None:
        w_min = float(np.min(s.imag))
        w_max = float(np.max(s.imag))
        span = max(0.5, min(abs(w_min), abs(w_max), 1.25))
        imag_init = np.linspace(-span, span, order)
        poles = (-0.18 + 1j * imag_init).astype(np.complex128)
    else:
        poles = np.asarray(init_poles, dtype=np.complex128).copy()

    # Scale factor for nontriviality constraint
    f_norm = float(np.linalg.norm(f_cols)) / max(1.0, math.sqrt(n_k))
    relax_weight = max(1e-3, f_norm / math.sqrt(n_f))

    for _ in range(n_iter):
        # Cauchy basis A0: shape (Nf, N+1), cols = [1/(s - p_m), ..., 1]
        denom = s[:, None] - poles[None, :]
        denom = np.where(np.abs(denom) < 1e-12, 1e-12 + 0j, denom)
        cauchy = 1.0 / denom
        a0 = np.concatenate([cauchy, np.ones((n_f, 1), dtype=np.complex128)], axis=1)

        # Fast QR block elimination per component
        r22_blocks: list[np.ndarray] = []
        for j in range(n_k):
            bj = -f_cols[:, j : j + 1] * a0
            mat_j = np.concatenate([a0, bj], axis=1)
            _, r_mat = np.linalg.qr(mat_j, mode="reduced")
            r22_blocks.append(r_mat[order + 1 :, order + 1 :])

        # Relaxed nontriviality row: sum_k sigma(s_k) = Nf
        relax_row = (np.sum(a0, axis=0, keepdims=True) / n_f) * relax_weight
        lhs = np.vstack([*r22_blocks, relax_row])
        rhs = np.zeros(lhs.shape[0], dtype=np.complex128)
        rhs[-1] = relax_weight

        # Column scaling for numerical conditioning
        col_norms = np.linalg.norm(lhs, axis=0)
        col_norms = np.where(col_norms > 1e-15, col_norms, 1.0)
        x_scaled, *_ = np.linalg.lstsq(lhs / col_norms[None, :], rhs, rcond=None)
        x_tilde = x_scaled / col_norms

        c_tilde = x_tilde[:order]
        d_tilde = x_tilde[order]
        if abs(d_tilde) < 1e-8:
            d_tilde = 1e-8 if d_tilde == 0 else d_tilde * (1e-8 / abs(d_tilde))

        # Pole relocation via eigenvalues of diag(poles) - ones @ (c_tilde / d_tilde)^T
        h_mat = np.diag(poles) - np.outer(np.ones(order, dtype=np.complex128), c_tilde / d_tilde)
        new_poles = np.linalg.eigvals(h_mat)
        if enforce_stable:
            re = np.where(new_poles.real > 0.0, -new_poles.real, new_poles.real)
            re = np.where(np.abs(re) < 1e-9, -1e-6, re)
            new_poles = re + 1j * new_poles.imag

        # Sort by imaginary part for deterministic convergence tracking
        new_poles = new_poles[np.argsort(new_poles.imag)]
        delta = float(np.max(np.abs(new_poles - poles)))
        poles = new_poles
        if delta < 1e-11:
            break

    # Final residue & direct-term solve with converged poles
    denom_final = s[:, None] - poles[None, :]
    denom_final = np.where(np.abs(denom_final) < 1e-12, 1e-12 + 0j, denom_final)
    cauchy = 1.0 / denom_final
    a0 = np.concatenate([cauchy, np.ones((n_f, 1), dtype=np.complex128)], axis=1)
    sol, *_ = np.linalg.lstsq(a0, f_cols, rcond=None)
    residues = sol[:order, :]  # shape (N, K)
    direct = sol[order, :]  # shape (K,)
    return poles, residues, direct


def _eval_vf(
    s: np.ndarray,
    poles: np.ndarray,
    residues: np.ndarray,
    direct: np.ndarray,
) -> np.ndarray:
    denom = s[:, None] - poles[None, :]
    denom = np.where(np.abs(denom) < 1e-12, 1e-12 + 0j, denom)
    cauchy = 1.0 / denom
    return cauchy @ residues + direct[None, :]


def extract_transversal_via_vf(
    omega: np.ndarray,
    s11_d: np.ndarray,
    s21_d: np.ndarray,
    s22_d: np.ndarray,
    order: int,
    allow_port_direct: bool = False,
) -> tuple[CouplingMatrix, float]:
    """Blind analytical extraction: S(j*Omega) -> VF -> Y(sigma+j*Omega) -> VF -> M_transversal.

    Returns (transversal CouplingMatrix, estimated median resonator loss sigma >= 0).
    """
    s_meas = 1j * omega
    s_cols = np.column_stack([s11_d, s21_d, s22_d])

    # Stage A: Fit bounded S-parameters with N stable poles
    p_s, r_s, d_s = vector_fit_rational(s_meas, s_cols, order=order, n_iter=14, enforce_stable=True)

    # Stage B: Evaluate denoised S_tilde(s) on a shifted line s = sigma_shift + j*Omega.
    # Scale sigma_shift inversely with order for N >= 8 so closely-spaced poles (~2/N) do not blur.
    w_span = max(1.6, min(float(np.max(np.abs(omega))), 4.0))
    w_grid = np.linspace(-w_span, w_span, max(161, 20 * order + 1))
    sigma_shift = min(0.28, 0.85 / max(3, order))
    s_shifted = sigma_shift + 1j * w_grid
    s_fit = _eval_vf(s_shifted, p_s, r_s, d_s)

    # Convert S -> Y under response.py's exact convention:
    # S_tilde = [[S11, -S21], [-S21, S22]], Y = (I + S_tilde)(I - S_tilde)^-1
    s11_f, s21_f, s22_f = s_fit[:, 0], s_fit[:, 1], s_fit[:, 2]
    st = np.zeros((len(w_grid), 2, 2), dtype=np.complex128)
    st[:, 0, 0] = s11_f
    st[:, 0, 1] = -s21_f
    st[:, 1, 0] = -s21_f
    st[:, 1, 1] = s22_f

    eye2 = np.broadcast_to(np.eye(2, dtype=np.complex128), st.shape)
    y_mat = np.linalg.solve(eye2 - st, eye2 + st)
    y_cols = np.column_stack([y_mat[:, 0, 0], y_mat[:, 1, 0], y_mat[:, 1, 1]])

    # Stage C: Fit Y(s) on the shifted contour to extract exact poles q_k = -sigma_k - j*lambda_k
    init_y_poles = (-0.02 + 1j * np.linspace(-1.05, 1.05, order)).astype(np.complex128)
    q_y, res_y, d_y = vector_fit_rational(
        s_shifted, y_cols, order=order, init_poles=init_y_poles, n_iter=14, enforce_stable=True
    )

    # Stage D: Construct N+2 transversal coupling matrix from Y poles & rank-1 real residues
    n2 = order + 2
    m = np.zeros((n2, n2), dtype=np.float64)
    sigmas = np.maximum(0.0, -q_y.real)

    for k in range(order):
        m[k + 1, k + 1] = float(-q_y[k].imag)
        r_mat = np.array(
            [
                [res_y[k, 0].real, res_y[k, 1].real],
                [res_y[k, 1].real, res_y[k, 2].real],
            ],
            dtype=np.float64,
        )
        evals, evecs = np.linalg.eigh(r_mat)
        mu = max(0.0, float(evals[-1]))
        vec = evecs[:, -1] * math.sqrt(mu)
        if vec[0] < 0.0:
            vec = -vec
        m[0, k + 1] = m[k + 1, 0] = float(vec[0])
        m[n2 - 1, k + 1] = m[k + 1, n2 - 1] = float(vec[1])

    if allow_port_direct or abs(d_y[1].imag) > 1e-3:
        m[0, n2 - 1] = m[n2 - 1, 0] = float(d_y[1].imag)
    if allow_port_direct:
        m[0, 0] = float(d_y[0].imag)
        m[n2 - 1, n2 - 1] = float(d_y[2].imag)

    sigma_med = float(np.median(sigmas))
    if sigma_med < 1e-6:
        sigma_med = 0.0
    return CouplingMatrix.from_array(m, "transversal"), sigma_med


# ---------------------------------------------------------------------------
# 4. Sign Alignment & Sparsity Mask Helpers
# ---------------------------------------------------------------------------


def align_signs_to_reference(
    candidate: np.ndarray,
    reference: np.ndarray,
    allow_load_flip: bool = True,
) -> tuple[np.ndarray, int]:
    """Choose diagonal sign gauge D = diag(+1, s_1, ..., s_N, s_L) aligning candidate to reference.

    Returns (aligned_matrix, load_sign) where load_sign in {+1, -1}.
    """
    n2 = candidate.shape[0]
    n = n2 - 2
    signs = np.ones(n2, dtype=np.float64)
    assigned = np.zeros(n2, dtype=bool)
    assigned[0] = True  # port S fixed to +1

    # BFS over edges of reference (strongest couplings first)
    queue: deque[int] = deque([0])
    while queue:
        u = queue.popleft()
        # Sort neighbors by reference coupling magnitude descending
        neighbors = sorted(
            [v for v in range(1, n2) if not assigned[v] and abs(reference[u, v]) > 1e-6],
            key=lambda v: abs(reference[u, v]),
            reverse=True,
        )
        for v in neighbors:
            if v == n2 - 1 and not allow_load_flip:
                signs[v] = 1.0
            else:
                prod = signs[u] * candidate[u, v] * reference[u, v]
                signs[v] = -1.0 if prod < 0.0 else 1.0
            assigned[v] = True
            queue.append(v)

    # Second pass: coordinate ascent on inner product sum_{i<j} s_i s_j C_ij R_ij
    max_idx = n2 if allow_load_flip else (n + 1)
    for _ in range(3):
        changed = False
        for idx in range(1, max_idx):
            score = 0.0
            for j in range(n2):
                if j != idx:
                    score += signs[idx] * signs[j] * candidate[idx, j] * reference[idx, j]
            if score < -1e-12:
                signs[idx] = -signs[idx]
                changed = True
        if not changed:
            break

    aligned = (signs[:, None] * candidate) * signs[None, :]
    return aligned, round(float(signs[n2 - 1]))


def _unlock_corner_parasitic_pairs(mask: np.ndarray, order: int) -> np.ndarray:
    """Unlock U-folded corner diagonal parasitic pairs (e.g. M24, M35, M16 for N=6)."""
    if order < 4:
        return mask
    out = mask.copy()
    mid = order // 2
    if order % 2 == 0:
        # Turnaround corner diagonals (R_{mid-1}-R_{mid+1} and R_{mid}-R_{mid+2})
        for r, c in ((mid - 1, mid + 1), (mid, mid + 2)):
            if 1 <= r < c <= order:
                out[r, c] = out[c, r] = True
        # Facing fold pairs (R_r - R_{N+1-r})
        for r in range(1, mid):
            c = order + 1 - r
            if c > r + 1:
                out[r, c] = out[c, r] = True
    else:
        for r, c in ((mid, mid + 2), (mid + 1, mid + 3)):
            if 1 <= r < c <= order:
                out[r, c] = out[c, r] = True
    return out


def _default_topology_mask(
    order: int,
    topology: str,
    seed_matrix: np.ndarray | None = None,
    allow_corner_parasitics: bool = False,
) -> np.ndarray:
    """Build a symmetric boolean sparsity mask for the requested target topology."""
    n2 = order + 2
    if seed_matrix is not None:
        mask = np.abs(seed_matrix) > 1e-6
        # Always allow resonator self-couplings (detuning!) and port-backbone links
        for i in range(1, order + 1):
            mask[i, i] = True
        mask = mask | mask.T
        if allow_corner_parasitics:
            mask = _unlock_corner_parasitic_pairs(mask, order)
        return mask

    mask = np.zeros((n2, n2), dtype=bool)
    for i in range(1, order + 1):
        mask[i, i] = True
    for i in range(order + 1):
        mask[i, i + 1] = mask[i + 1, i] = True

    if topology == "folded":
        # Exact Cameron canonical folded sparsity pattern (matching transversal_to_folded):
        # anti-diagonal (r, N+1-r), sub-anti-diagonal (r+1, N+1-r), plus (1, N+1) for n_fz == N-1.
        for r in range(1, order - 1):
            c = order + 1 - r
            if c > r + 1:
                mask[r, c] = mask[c, r] = True
            if c > r + 2:
                mask[r + 1, c] = mask[c, r + 1] = True
        if order >= 3:
            mask[1, order + 1] = mask[order + 1, 1] = True
    elif topology == "cq" and order >= 4:
        mask = multi_cq_mask(order)
    elif topology == "ct" and order >= 3:
        mask = dual_ct_mask(order)
    elif topology == "cul_de_sac" and order >= 4 and order % 2 == 0:
        half = order // 2
        # True Cul-de-Sac canonical pocket pattern (breaks direct half <-> half+1 link and
        # couples center pocket edges around the symmetry plane).
        mask[half, half + 1] = mask[half + 1, half] = False
        for r_p, c_p in (
            (half - 1, half + 1),
            (half, half + 2),
            (half - 1, half + 2),
        ):
            if 1 <= r_p < c_p <= order:
                mask[r_p, c_p] = mask[c_p, r_p] = True
    elif topology == "cul_de_sac" and order >= 4:
        mask[0, order] = mask[order, 0] = True
        mask[1, order + 1] = mask[order + 1, 1] = True
    elif topology == "arrow":
        for i in range(1, order + 1):
            mask[0, i] = mask[i, 0] = True
            mask[i, order + 1] = mask[order + 1, i] = True
    elif topology == "box" and order >= 4 and order % 2 == 0:
        mask = box_section_mask(order)
    elif topology == "extended_box" and order >= 6 and order % 2 == 0:
        mask = extended_box_mask(order)

    if allow_corner_parasitics:
        mask = _unlock_corner_parasitic_pairs(mask, order)

    return mask


# ---------------------------------------------------------------------------
# 5. Joint Lossy LM Refinement with Exact Vectorized Analytical Jacobians
# ---------------------------------------------------------------------------


def _refine_lossy_lm(
    init_matrix: np.ndarray,
    mask: np.ndarray,
    omega: np.ndarray,
    s11_meas: np.ndarray,
    s21_meas: np.ndarray,
    s22_meas: np.ndarray,
    init_sigma: np.ndarray,
    init_phase: tuple[float, float, float, float],
    fit_loss: LossFitMode,
    fit_port_phase: bool,
    max_nfev: int = 120,
    u_phys: np.ndarray | None = None,
    use_s22: bool = True,
    matrix_limit: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], float, bool]:
    """Refine active coupling entries, loss sigma, and port phase via TRF with exact Jacobian."""
    u_coord = omega if u_phys is None else np.asarray(u_phys, dtype=np.float64)
    n2 = init_matrix.shape[0]
    n = n2 - 2
    n_f = len(omega)

    # Extract active upper-triangular variable indices
    vars_ij: list[tuple[int, int]] = []
    for i in range(n2):
        for j in range(i, n2):
            if mask[i, j]:
                vars_ij.append((i, j))
    n_m = len(vars_ij)

    # Build parameter vector x = [m_vars, sigma_vars, phase_vars]
    x0_list = [float(init_matrix[i, j]) for i, j in vars_ij]
    lb_list = [-matrix_limit] * n_m
    ub_list = [matrix_limit] * n_m

    if fit_loss == "uniform":
        n_sig = 1
        sig0 = max(0.0, float(np.median(init_sigma)))
        x0_list.append(sig0)
        lb_list.append(0.0)
        ub_list.append(max(2.0, min(20.0, 4.0 * sig0 + 1.0)))
    elif fit_loss == "nonuniform":
        n_sig = n
        for k in range(n):
            sig_k = max(0.0, float(init_sigma[k]))
            x0_list.append(sig_k)
            lb_list.append(0.0)
            ub_list.append(max(2.0, min(20.0, 4.0 * sig_k + 1.0)))
    else:
        n_sig = 0

    if fit_port_phase:
        phi10, tau1, phi20, tau2 = init_phase
        tau_lim = max(25.0, abs(float(tau1)) + 20.0, abs(float(tau2)) + 20.0)
        x0_list.extend([phi10, tau1, phi20, tau2])
        lb_list.extend([-2.0 * math.pi, -tau_lim, -2.0 * math.pi, -tau_lim])
        ub_list.extend([2.0 * math.pi, tau_lim, 2.0 * math.pi, tau_lim])

    x0 = np.asarray(x0_list, dtype=np.float64)
    lb = np.asarray(lb_list, dtype=np.float64)
    ub = np.asarray(ub_list, dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-12, ub - 1e-12)
    n_params = len(x0)

    # Slight passband emphasis improves S11/S21 passband fidelity under noise
    weights = np.where(np.abs(omega) <= 1.15, 1.35, 1.0)
    diag_idx = np.arange(1, n + 1)

    # Pre-allocated RHS [e_0, e_{N+1}] for batched solve A @ X = RHS
    rhs = np.zeros((n_f, n2, 2), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    rhs[:, n + 1, 1] = 1.0

    # Pre-extract index arrays for vectorized Jacobian construction
    idx_i = np.array([ij[0] for ij in vars_ij], dtype=np.intp)
    idx_j = np.array([ij[1] for ij in vars_ij], dtype=np.intp)
    is_diag = idx_i == idx_j

    def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
        m_cur = np.zeros((n2, n2), dtype=np.float64)
        for k, (i, j) in enumerate(vars_ij):
            m_cur[i, j] = m_cur[j, i] = x[k]
        if fit_loss == "uniform":
            sig_vec = np.full(n, x[n_m], dtype=np.float64)
        elif fit_loss == "nonuniform":
            sig_vec = x[n_m : n_m + n].copy()
        else:
            sig_vec = np.zeros(n, dtype=np.float64)
        if fit_port_phase:
            off = n_m + n_sig
            ph = (float(x[off]), float(x[off + 1]), float(x[off + 2]), float(x[off + 3]))
        else:
            ph = init_phase
        return m_cur, sig_vec, ph

    _last_x_bytes: bytes | None = None
    _last_forward: tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ] | None = None

    def _forward_cols_for_x(
        x: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        nonlocal _last_x_bytes, _last_forward
        x_key = np.asarray(x, dtype=np.float64).tobytes()
        if _last_x_bytes == x_key and _last_forward is not None:
            return _last_forward

        m_cur, sig_vec, ph = _unpack(x)
        if fit_loss != "nonuniform":
            # Exact Schur-complement + real symmetric eigh fast path: O(N^3 + Nf*N^2)
            # instead of Nf complex (N+2)x(N+2) LU factorizations.
            uniform_sigma = float(sig_vec[0]) if n > 0 else 0.0
            g0, gl = solve_port_columns_schur_eigh(m_cur, omega, sigma=uniform_sigma)
        else:
            r_diag = np.zeros(n2, dtype=np.float64)
            r_diag[0] = 1.0
            r_diag[n + 1] = 1.0
            r_diag[1 : n + 1] = sig_vec

            base = m_cur.astype(np.complex128) - 1j * np.diag(r_diag)
            a_batch = np.broadcast_to(base, (n_f, n2, n2)).copy()
            a_batch[:, diag_idx, diag_idx] += omega[:, None]

            # X[:, :, 0] = G[:, :, 0] (column 0), X[:, :, 1] = G[:, :, N+1] (column N+1)
            try:
                g_cols = np.linalg.solve(a_batch, rhs)
            except np.linalg.LinAlgError:
                a_reg = a_batch.copy()
                a_reg[:, diag_idx, diag_idx] -= 1e-12j
                try:
                    g_cols = np.linalg.solve(a_reg, rhs)
                except np.linalg.LinAlgError:
                    g_cols = np.empty_like(rhs)
                    for k_f in range(n_f):
                        g_cols[k_f], *_ = np.linalg.lstsq(a_reg[k_f], rhs[k_f], rcond=None)
            g0 = g_cols[:, :, 0]  # (Nf, N+2)
            gl = g_cols[:, :, 1]  # (Nf, N+2)

        s11_int = 1.0 + 2j * g0[:, 0]
        s21_int = -2j * g0[:, n + 1]
        s22_int = 1.0 + 2j * gl[:, n + 1]

        phi1 = ph[0] + ph[1] * u_coord
        phi2 = ph[2] + ph[3] * u_coord
        e11 = np.exp(2j * phi1)
        e21 = np.exp(1j * (phi1 + phi2))
        e22 = np.exp(2j * phi2)

        res = (g0, gl, e11, e21, e22, e11 * s11_int, e21 * s21_int, e22 * s22_int)
        _last_x_bytes = x_key
        _last_forward = res
        return res

    # Mild Tikhonov regularization on non-uniform loss variance prevents symmetric
    # resonator pairs (sigma_k, sigma_{N+1-k}) from splitting erratically under noise.
    _q_reg_lam = 0.015 if (fit_loss == "nonuniform" and n >= 2) else 0.0

    def _residuals(x: np.ndarray) -> np.ndarray:
        _, _, _, _, _, s11_m, s21_m, s22_m = _forward_cols_for_x(x)
        r11 = weights * (s11_m - s11_meas)
        r21 = weights * (s21_m - s21_meas)
        if use_s22:
            r22 = weights * (s22_m - s22_meas)
            parts = [r11.real, r11.imag, r21.real, r21.imag, r22.real, r22.imag]
        else:
            parts = [r11.real, r11.imag, r21.real, r21.imag]
        if _q_reg_lam > 0.0:
            sig_v = x[n_m : n_m + n]
            parts.append(_q_reg_lam * (sig_v - float(np.mean(sig_v))))
        return np.concatenate(parts)

    def _jacobian(x: np.ndarray) -> np.ndarray:
        g0, gl, e11, e21, e22, s11_m, s21_m, s22_m = _forward_cols_for_x(x)

        # Complex Jacobians dS/dx of shape (Nf, n_params)
        j11 = np.zeros((n_f, n_params), dtype=np.complex128)
        j21 = np.zeros((n_f, n_params), dtype=np.complex128)
        j22 = np.zeros((n_f, n_params), dtype=np.complex128) if use_s22 else None

        # 1. Coupling matrix entries M_ij:
        # dG_{p,q}/dM_{ii} = -G_{p,i}*G_{q,i}
        # dG_{p,q}/dM_{ij} = -(G_{p,i}*G_{q,j} + G_{p,j}*G_{q,i})
        g0_i = g0[:, idx_i]
        g0_j = g0[:, idx_j]
        gl_i = gl[:, idx_i]
        gl_j = gl[:, idx_j]

        dg00 = np.where(is_diag[None, :], -(g0_i * g0_i), -2.0 * g0_i * g0_j)
        dgl0 = np.where(is_diag[None, :], -(gl_i * g0_i), -(gl_i * g0_j + gl_j * g0_i))
        j11[:, :n_m] = (2j * e11[:, None]) * dg00
        j21[:, :n_m] = (-2j * e21[:, None]) * dgl0
        if j22 is not None:
            dgll = np.where(is_diag[None, :], -(gl_i * gl_i), -2.0 * gl_i * gl_j)
            j22[:, :n_m] = (2j * e22[:, None]) * dgll

        # 2. Loss sigma: dA/dsigma_r = -j * e_r e_r^T => dG_{p,q}/dsigma_r = +j * G_{p,r} * G_{q,r}
        if fit_loss == "uniform":
            g0_r = g0[:, 1 : n + 1]
            gl_r = gl[:, 1 : n + 1]
            dg00_s = 1j * np.sum(g0_r * g0_r, axis=1)
            dgl0_s = 1j * np.sum(gl_r * g0_r, axis=1)
            j11[:, n_m] = (2j * e11) * dg00_s
            j21[:, n_m] = (-2j * e21) * dgl0_s
            if j22 is not None:
                dgll_s = 1j * np.sum(gl_r * gl_r, axis=1)
                j22[:, n_m] = (2j * e22) * dgll_s
        elif fit_loss == "nonuniform":
            g0_r = g0[:, 1 : n + 1]
            gl_r = gl[:, 1 : n + 1]
            j11[:, n_m : n_m + n] = (2j * e11[:, None]) * (1j * g0_r * g0_r)
            j21[:, n_m : n_m + n] = (-2j * e21[:, None]) * (1j * gl_r * g0_r)
            if j22 is not None:
                j22[:, n_m : n_m + n] = (2j * e22[:, None]) * (1j * gl_r * gl_r)

        # 3. Port phases (phi10, tau1, phi20, tau2) parameterized in physical u_coord = 2*(f-f0)/BW
        if fit_port_phase:
            off = n_m + n_sig
            j11[:, off] = 2j * s11_m
            j11[:, off + 1] = 2j * u_coord * s11_m
            j21[:, off] = 1j * s21_m
            j21[:, off + 1] = 1j * u_coord * s21_m
            j21[:, off + 2] = 1j * s21_m
            j21[:, off + 3] = 1j * u_coord * s21_m
            if j22 is not None:
                j22[:, off + 2] = 2j * s22_m
                j22[:, off + 3] = 2j * u_coord * s22_m

        w = weights[:, None]
        j11 *= w
        j21 *= w
        blocks = [j11.real, j11.imag, j21.real, j21.imag]
        if j22 is not None:
            j22 *= w
            blocks.extend([j22.real, j22.imag])
        if _q_reg_lam > 0.0:
            j_reg = np.zeros((n, n_params), dtype=np.float64)
            j_reg[:, n_m : n_m + n] = _q_reg_lam * (np.eye(n) - np.full((n, n), 1.0 / n))
            blocks.append(j_reg)
        return np.vstack(blocks)

    eff_max_nfev = max(int(max_nfev), 8 * n_params)
    res = least_squares(
        _residuals,
        x0,
        jac=_jacobian,
        bounds=(lb, ub),
        method="trf",
        x_scale="jac",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=eff_max_nfev,
    )
    m_opt, sig_opt, ph_opt = _unpack(res.x)
    # Compute unweighted complex RMSE
    _, _, _, _, _, s11_m, s21_m, s22_m = _forward_cols_for_x(res.x)
    if use_s22:
        rmse = float(
            np.sqrt(
                np.mean(
                    (
                        np.abs(s11_m - s11_meas) ** 2
                        + np.abs(s21_m - s21_meas) ** 2
                        + np.abs(s22_m - s22_meas) ** 2
                    )
                    / 3.0
                )
            )
        )
    else:
        rmse = float(
            np.sqrt(
                np.mean((np.abs(s11_m - s11_meas) ** 2 + np.abs(s21_m - s21_meas) ** 2) / 2.0)
            )
        )
    return m_opt, sig_opt, ph_opt, rmse, bool(rmse < 0.03)


# ---------------------------------------------------------------------------
# 6. Top-Level CME Orchestrator & Diagnostic Reporter
# ---------------------------------------------------------------------------

_CmeCandidate = tuple[str, np.ndarray, np.ndarray, tuple[float, float, float, float], float, bool]


def _init_vf_matrix_candidate(
    omega: np.ndarray,
    s11_d: np.ndarray,
    s21_d: np.ndarray,
    s22_d: np.ndarray,
    order: int,
    target_topology: str,
    mask: np.ndarray,
    ref_arr: np.ndarray | None,
    has_explicit_mask: bool,
    warnings: list[str],
) -> tuple[np.ndarray | None, float, bool]:
    """Build analytical Vector Fitting starting matrix projected onto `mask`.

    Returns ``(matrix, sigma_est, load_phase_flipped)`` where ``load_phase_flipped`` tracks
    whether Port-L sign canonicalization or reference sign alignment negated S21 (requiring +pi on phi20).
    """
    n2 = order + 2
    allow_sl = bool(mask[0, n2 - 1] or mask[0, 0] or mask[n2 - 1, n2 - 1])
    try:
        cm_trans, sigma_est = extract_transversal_via_vf(
            omega, s11_d, s21_d, s22_d, order=order, allow_port_direct=allow_sl
        )
        # Auto-enable direct S-L coupling in blind folded extraction when fully canonical (n_fz == N)
        if (
            ref_arr is None
            and not has_explicit_mask
            and target_topology == "folded"
            and abs(cm_trans.matrix[0, n2 - 1]) > 1e-3
        ):
            mask[0, n2 - 1] = mask[n2 - 1, 0] = True
        if target_topology in ("folded", "inline", "cq", "ct", "cul_de_sac", "arrow"):
            cm_red, _ = transform_topology(cm_trans, target_topology)
            if cm_red.topology != target_topology and target_topology != "folded":
                cm_red = transversal_to_folded(cm_trans)
        else:
            cm_red = transversal_to_folded(cm_trans)
        vf_arr = cm_red.matrix.copy()
        prov_flips = sum(1 for p in getattr(cm_red, "provenance", ()) if "port_l_flip" in str(p))
        load_flipped = (prov_flips % 2) == 1
        if ref_arr is not None:
            vf_arr, load_sign = align_signs_to_reference(vf_arr, ref_arr, allow_load_flip=True)
            if load_sign < 0.0:
                load_flipped = not load_flipped
        masked_seed = np.where(mask, vf_arr, 0.0)
        # Only seed zeroed rail/pocket edges for non-folded split-path topologies
        # (box / extended_box / cul_de_sac) when measured transmission is actually present.
        # Never overwrite legitimate zero cross-couplings in folded/cq/ct/inline masks!
        if target_topology in ("box", "extended_box", "cul_de_sac") and (
            float(np.max(np.abs(s21_d))) > 1e-2
        ):
            for r_e in range(n2):
                for c_e in range(r_e + 1, n2):
                    if mask[r_e, c_e] and abs(masked_seed[r_e, c_e]) < 1e-4:
                        seed_v = (
                            float(ref_arr[r_e, c_e])
                            if (ref_arr is not None and abs(float(ref_arr[r_e, c_e])) > 1e-4)
                            else (0.55 if (c_e - r_e == 2) else 0.25)
                        )
                        masked_seed[r_e, c_e] = masked_seed[c_e, r_e] = seed_v
        return masked_seed, sigma_est, load_flipped
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:  # pragma: no cover
        warnings.append(f"VF analytical initialization fallback: {exc}")
        return None, 0.0, False


def _build_detuned_golden_seed(
    ref_arr: np.ndarray,
    mask: np.ndarray,
    order: int,
    omega: np.ndarray,
    s21_m: np.ndarray,
) -> np.ndarray | None:
    """Construct frequency-shifted / under-coupled golden seed when initial response is heavily detuned."""
    s21_abs = np.abs(s21_m)
    s21_max = float(np.max(s21_abs)) if len(s21_abs) else 0.0
    if s21_max <= 1e-4:
        return None
    w_pow = np.where(s21_abs >= 0.2 * s21_max, s21_abs**2, 0.0)
    w_sum = float(np.sum(w_pow))
    omega_c = float(np.sum(omega * w_pow) / w_sum) if w_sum > 0.0 else 0.0
    if abs(omega_c) <= 0.25 and s21_max >= 0.65:
        return None

    m_shift = np.where(mask, ref_arr, 0.0).copy()
    for idx_r in range(1, order + 1):
        m_shift[idx_r, idx_r] -= omega_c
    if s21_max < 0.65:
        # Under-coupled initial cavity guess (narrower span + weaker port Qe)
        off_diag = mask & ~np.eye(order + 2, dtype=bool)
        m_shift[off_diag] *= 0.65
    return m_shift


def _flip_port2_phase(
    phase_tuple: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        phase_tuple[0],
        phase_tuple[1],
        _wrap_angle_pi(phase_tuple[2] + math.pi),
        phase_tuple[3],
    )


def _bandwidth_seed(
    reference: np.ndarray,
    omega: np.ndarray,
    measured: np.ndarray,
    target: np.ndarray,
) -> np.ndarray | None:
    """Map prototype poles to the observed half-power band before fitting feed delay."""
    def edges(s21: np.ndarray) -> tuple[float, float] | None:
        power = np.abs(s21) ** 2
        peak = float(np.max(power))
        indices = np.flatnonzero(power >= 0.5 * peak)
        if peak < 1e-4 or indices.size < 3:
            return None
        return float(omega[indices[0]]), float(omega[indices[-1]])

    band = edges(measured)
    nominal = edges(target)
    if band is None or nominal is None or nominal[1] <= nominal[0]:
        return None
    scale = float(np.clip((band[1] - band[0]) / (nominal[1] - nominal[0]), 0.25, 4.0))
    shift = 0.5 * (sum(band) - scale * sum(nominal))
    # Congruence under Omega -> (Omega - shift) / scale. Port loading
    # enters quadratically, while internal couplings scale linearly.
    factors = np.full(len(reference), math.sqrt(scale))
    factors[[0, -1]] = 1.0
    seed = reference * factors[:, None] * factors[None, :]
    seed[1:-1, 1:-1] -= shift * np.eye(len(reference) - 2)
    return seed


def _run_multistart_cme_candidates(
    vf_matrix_init: np.ndarray | None,
    ref_arr: np.ndarray | None,
    mask: np.ndarray,
    order: int,
    omega: np.ndarray,
    s11_m: np.ndarray,
    s21_m: np.ndarray,
    s22_m: np.ndarray,
    init_sig_vec: np.ndarray,
    init_phase_tuple: tuple[float, float, float, float],
    fit_loss: LossFitMode,
    remove_port_phase: bool,
    vf_load_flipped: bool = False,
    initial_golden_rmse: float | None = None,
    u_phys: np.ndarray | None = None,
    use_s22: bool = True,
    target_s21: np.ndarray | None = None,
) -> list[_CmeCandidate]:
    """Run multi-start lossy LM refinement across VF, golden, detuned-golden, and pi-flipped seeds."""
    candidates: list[_CmeCandidate] = []

    def _launch(
        label: str,
        seed: np.ndarray,
        phase: tuple[float, float, float, float],
        max_nfev: int,
        fit_phase: bool = remove_port_phase,
        matrix_limit: float = 15.0,
    ) -> float:
        m_fit, sig_fit, ph_fit, rmse_fit, ok_fit = _refine_lossy_lm(
            init_matrix=seed,
            mask=mask,
            omega=omega,
            s11_meas=s11_m,
            s21_meas=s21_m,
            s22_meas=s22_m,
            init_sigma=init_sig_vec,
            init_phase=phase,
            fit_loss=fit_loss,
            fit_port_phase=fit_phase,
            matrix_limit=matrix_limit,
            max_nfev=max_nfev,
            u_phys=u_phys,
            use_s22=use_s22,
        )
        candidates.append((label, m_fit, sig_fit, ph_fit, rmse_fit, ok_fit))
        return rmse_fit

    if vf_matrix_init is not None:
        # In guided mode, align_signs_to_reference already matched vf_matrix_init to ref_arr (and
        # init_phase_tuple was estimated against target_s21_ref). Only blind mode needs +pi shift
        # when canonicalize_signs flipped Port L relative to the de-embedded VF transversal matrix.
        vf_phase = (
            _flip_port2_phase(init_phase_tuple)
            if (ref_arr is None and vf_load_flipped)
            else init_phase_tuple
        )
        vf_rmse = _launch("vf+lm", vf_matrix_init, vf_phase, max_nfev=120)
        if ref_arr is None and vf_rmse > 0.02:
            # Blind-mode 180-deg S21 polarity retry guards against Port-L sign parity mismatch
            _launch(
                "vf+lm(phase-flip)",
                vf_matrix_init,
                _flip_port2_phase(vf_phase),
                max_nfev=120,
                fit_phase=remove_port_phase,
            )

    if ref_arr is None:
        return candidates

    golden_seed = np.where(mask, ref_arr, 0.0)
    if initial_golden_rmse is None:
        best_golden_rmse = _launch("golden+lm", golden_seed, init_phase_tuple, max_nfev=120)
    else:
        best_golden_rmse = initial_golden_rmse

    # A broad band can fill both "stopband" windows used by the delay
    # estimator. Re-estimate phase against the scaled response on the unit
    # circle, starting from zero delay (de-embedded EM reference planes).
    if target_s21 is not None and use_s22 and best_golden_rmse > 0.015:
        scaled = _bandwidth_seed(golden_seed, omega, s21_m, target_s21)
        if scaled is not None:
            phase = init_phase_tuple
            if remove_port_phase:
                g0, gl = solve_port_columns_schur_eigh(scaled, omega, sigma=0.05)
                phi1 = 0.5 * float(np.angle(np.vdot(1.0 + 2j * g0[:, 0], s11_m)))
                phi2 = 0.5 * float(np.angle(np.vdot(1.0 + 2j * gl[:, -1], s22_m)))
                through = -2j * g0[:, -1] * np.exp(1j * (phi1 + phi2))
                phase = (phi1, 0.0, phi2, 0.0)
                if np.vdot(through, s21_m).real < 0:
                    phase = _flip_port2_phase(phase)
            scaled_rmse = _launch("bandwidth+lm", scaled, phase, max_nfev=160)
            best_golden_rmse = min(best_golden_rmse, scaled_rmse)
            if np.max(np.abs(candidates[-1][1])) >= 14.99 and remove_port_phase:
                # Mesh and iris changes can alter the internal bandwidth
                # independently of the taps. Keep the original external Q
                # and test both transmission polarities for this branch.
                scaled[[0, -1], :] = golden_seed[[0, -1], :]
                scaled[:, [0, -1]] = golden_seed[:, [0, -1]]
                # Only the rescue fit is confined to the observed spectral
                # span. The ordinary fit can still recover far-detuned modes.
                limit = max(float(np.max(np.abs(omega))), 1.25 * float(np.max(np.abs(scaled))))
                for start in (phase, _flip_port2_phase(phase)):
                    trial = _launch("fixed-Qe-seed+lm", scaled, start, max_nfev=160, matrix_limit=limit)
                    best_golden_rmse = min(best_golden_rmse, trial)
                    if best_golden_rmse <= 0.015:
                        break

    # Guard against +/-pi half-wave phase ambiguity & severe center-frequency / under-coupled detuning.
    # Trigger whenever the golden-anchored branch itself failed to converge tightly (even if
    # `vf+lm` reached low RMSE on an alternate discrete branch, e.g. swapped dual-CT TZs).
    if best_golden_rmse > 0.015:
        m_shift = _build_detuned_golden_seed(ref_arr, mask, order, omega, s21_m)
        if m_shift is not None:
            rmse_sh = _launch("shifted-golden+lm", m_shift, init_phase_tuple, max_nfev=160)
            best_golden_rmse = min(best_golden_rmse, rmse_sh)
            if remove_port_phase and best_golden_rmse > 0.015:
                rmse_shf = _launch(
                    "shifted-golden+lm(phase-flip)",
                    m_shift,
                    _flip_port2_phase(init_phase_tuple),
                    max_nfev=160,
                    fit_phase=True,
                )
                best_golden_rmse = min(best_golden_rmse, rmse_shf)

    if remove_port_phase and best_golden_rmse > 0.015:
        _launch(
            "golden+lm(phase-flip)",
            golden_seed,
            _flip_port2_phase(init_phase_tuple),
            max_nfev=120,
            fit_phase=True,
        )

    return candidates


def _select_best_cme_candidate(
    candidates: list[_CmeCandidate],
    ref_arr: np.ndarray | None,
    mask: np.ndarray,
    order: int,
    remove_port_phase: bool,
) -> _CmeCandidate:
    """Pick the globally lowest-RMSE candidate, breaking near-ties by physical-branch proximity."""
    if ref_arr is None or len(candidates) <= 1:
        return min(candidates, key=lambda c: c[4])

    # A pole outside the sweep can make LM trade a rail-bound diagonal
    # against an equally large coupling. Prefer an identifiable fit when
    # it reproduces the data within the normal convergence tolerance.
    interior = [c for c in candidates if np.max(np.abs(c[1])) < 14.99]
    if interior and min(c[4] for c in interior) <= min(c[4] for c in candidates) + 0.045:
        candidates = interior
    best_rmse = min(c[4] for c in candidates)
    rmse_tol = max(5e-4, 0.25 * best_rmse)
    near_tied = [c for c in candidates if c[4] <= best_rmse + rmse_tol]

    def _physical_branch_distance(cand: _CmeCandidate) -> tuple[float, float]:
        m_al, _ = align_signs_to_reference(cand[1], ref_arr, allow_load_flip=remove_port_phase)
        diff = np.where(mask, m_al - ref_arr, 0.0)
        # Remove uniform resonator detuning shift so a globally shifted true branch is never
        # penalized against a swapped-TZ branch with flipped M_ii / M_ij signs.
        diag_diff = np.array([diff[i, i] for i in range(1, order + 1)], dtype=np.float64)
        mean_shift = float(np.mean(diag_diff)) if len(diag_diff) else 0.0
        for i in range(1, order + 1):
            diff[i, i] -= mean_shift
        return (float(np.linalg.norm(diff)), float(cand[4]))

    return min(near_tied, key=_physical_branch_distance)


def _build_cme_delta_diagnostics(
    m_best: np.ndarray,
    ref_arr: np.ndarray | None,
    mask: np.ndarray,
    order: int,
    bandwidth_mhz: float,
    q_list: list[float | None],
    allow_corner_parasitics: bool,
    warnings: list[str],
) -> tuple[np.ndarray | None, list[ResonatorDetuning], list[CouplingErrorItem]]:
    """Build per-resonator detuning report, per-coupling errors, and parasitic coupling warnings."""
    n2 = order + 2
    if ref_arr is None:
        detunings = [
            ResonatorDetuning(
                index=idx,
                label=f"R{idx}",
                ideal_mii=0.0,
                extracted_mii=float(m_best[idx, idx]),
                delta_mii=float(m_best[idx, idx]),
                delta_freq_mhz=-0.5 * bandwidth_mhz * float(m_best[idx, idx]),
                estimated_qu=q_list[idx - 1],
            )
            for idx in range(1, order + 1)
        ]
        return None, detunings, []

    delta_mat = m_best - ref_arr
    detunings = [
        ResonatorDetuning(
            index=idx,
            label=f"R{idx}",
            ideal_mii=float(ref_arr[idx, idx]),
            extracted_mii=float(m_best[idx, idx]),
            delta_mii=float(delta_mat[idx, idx]),
            # Resonance satisfies Omega + M_ii = 0 => df_res = -(BW / 2) * dM_ii
            delta_freq_mhz=-0.5 * bandwidth_mhz * float(delta_mat[idx, idx]),
            estimated_qu=q_list[idx - 1],
        )
        for idx in range(1, order + 1)
    ]

    labels = ["S", *[f"R{k}" for k in range(1, order + 1)], "L"]
    coupling_errs: list[CouplingErrorItem] = []
    for i in range(n2):
        for j in range(i + 1, n2):
            if not mask[i, j]:
                continue
            ideal_v = float(ref_arr[i, j])
            ext_v = float(m_best[i, j])
            if abs(ideal_v) <= 1e-6 and abs(ext_v) <= 1e-6:
                continue
            dv = ext_v - ideal_v
            err_pct = (100.0 * dv / abs(ideal_v)) if abs(ideal_v) > 1e-6 else None
            coupling_errs.append(
                CouplingErrorItem(
                    row=i,
                    col=j,
                    label=f"M({labels[i]},{labels[j]})",
                    ideal_value=ideal_v,
                    extracted_value=ext_v,
                    delta_value=dv,
                    error_pct=err_pct,
                )
            )

    if allow_corner_parasitics:
        parasitic_hits = [
            f"{item.label}={item.extracted_value:+.4f}"
            for item in coupling_errs
            if abs(item.ideal_value) <= 1e-6 and abs(item.extracted_value) >= 0.02
        ]
        if parasitic_hits:
            warnings.append("检测到拐角/跨腔寄生耦合: " + ", ".join(parasitic_hits))

    return delta_mat, detunings, coupling_errs


def extract_coupling_matrix(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    order: int,
    target_topology: str = "folded",
    target_matrix: CouplingMatrix | np.ndarray | None = None,
    sparsity_mask: np.ndarray | None = None,
    remove_port_phase: bool = True,
    fit_loss: LossFitMode = "uniform",
    crop_span_factor: float | None = None,
    smooth_window: int = 0,
    allow_corner_parasitics: bool = False,
    use_s22: bool = True,
) -> CmeResult:
    """Extract an N+2 coupling matrix and diagnostic Delta-M from 2-port S-parameters.

    Works both blindly (no `target_matrix`: VF -> Y -> transversal -> topology -> LM)
    and guided (with `target_matrix`: combines analytical VF candidate and golden-anchored
    multi-start lossy LM refinement, selecting the globally lowest residual).
    """
    if target_topology not in VALID_TOPOLOGIES:
        raise ValueError(
            f"Unsupported target_topology '{target_topology}'. Choose from {sorted(VALID_TOPOLOGIES)}."
        )
    if fit_loss not in VALID_LOSS_MODES:
        raise ValueError(
            f"Unsupported fit_loss '{fit_loss}'. Choose from {sorted(VALID_LOSS_MODES)}."
        )

    f, omega, s11_m, s21_m, s22_m = preprocess_s_parameters(
        freq_mhz=freq_mhz,
        s11=s11,
        s21=s21,
        s22=s22,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        order=order,
        crop_span_factor=crop_span_factor,
        smooth_window=smooth_window,
    )
    n2 = order + 2
    warnings: list[str] = []

    ref_arr: np.ndarray | None = None
    target_s21_ref: np.ndarray | None = None
    if target_matrix is not None:
        ref_cm = (
            target_matrix
            if isinstance(target_matrix, CouplingMatrix)
            else CouplingMatrix.from_array(np.asarray(target_matrix, dtype=np.float64), target_topology)
        )
        if ref_cm.order != order:
            raise ValueError(
                f"target_matrix order ({ref_cm.order}) does not match requested order ({order})."
            )
        ref_arr = ref_cm.matrix.copy()
        ref_sim = simulate_coupling_matrix(
            ref_cm,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            freq_mhz=f,
        )
        target_s21_ref = ref_sim.s21

    # Determine target sparsity mask
    if sparsity_mask is not None:
        mask = np.asarray(sparsity_mask, dtype=bool)
        if mask.shape != (n2, n2):
            raise ValueError(f"sparsity_mask must have shape ({n2}, {n2}), got {mask.shape}.")
        if not np.array_equal(mask, mask.T):
            raise ValueError("sparsity_mask must be symmetric.")
        if allow_corner_parasitics:
            mask = _unlock_corner_parasitic_pairs(mask, order)
    else:
        mask = _default_topology_mask(
            order,
            target_topology,
            seed_matrix=ref_arr,
            allow_corner_parasitics=allow_corner_parasitics,
        )

    # Exact linear physical-frequency coordinate u_phys = 2*(f - f0)/BW for cable/feed phase
    u_phys_raw = 2.0 * (f - float(center_freq_mhz)) / max(1e-9, float(bandwidth_mhz))
    phase_coord = u_phys_raw
    phase_basis_used: Literal["u_phys", "omega"] = "u_phys"
    if not use_s22:
        warnings.append("单向 T/R 矢网（无独立 S22）：CME 仅拟合 S11 与 S21，未伪造 S22=S11。")

    # Step 1: Port phase loading estimation & de-embedding
    if remove_port_phase:
        init_ms_sq = (
            float(np.dot(ref_arr[0, 1 : order + 1], ref_arr[0, 1 : order + 1]))
            if ref_arr is not None
            else 1.0
        )
        init_ml_sq = (
            float(np.dot(ref_arr[n2 - 1, 1 : order + 1], ref_arr[n2 - 1, 1 : order + 1]))
            if ref_arr is not None
            else 1.0
        )
        phase_coord, _, _ = _select_phase_coordinate(
            omega,
            s11_m,
            s22_m,
            u_phys=u_phys_raw,
            init_ms_sq=init_ms_sq,
            init_ml_sq=init_ml_sq,
            use_s22=use_s22,
        )
        phase_basis_used = "omega" if phase_coord is omega else "u_phys"
        phase_init, s11_d, s21_d, s22_d = estimate_and_remove_port_phase(
            omega,
            s11_m,
            s21_m,
            s22_m,
            bandwidth_mhz=bandwidth_mhz,
            target_s21=target_s21_ref,
            init_ms_sq=init_ms_sq,
            init_ml_sq=init_ml_sq,
            u_phys=phase_coord,
            use_s22=use_s22,
        )
        init_phase_tuple = (
            phase_init.port1_phase_rad,
            phase_init.port1_slope_rad_per_omega,
            phase_init.port2_phase_rad,
            phase_init.port2_slope_rad_per_omega,
        )
    else:
        s11_d, s21_d, s22_d = s11_m.copy(), s21_m.copy(), s22_m.copy()
        init_phase_tuple = (0.0, 0.0, 0.0, 0.0)

    # Step 2 & 3: Guided fast-path tries golden+lm FIRST when ref_arr is available;
    # skips expensive 84-QR Vector Fitting whenever golden+lm converges tightly (rmse < 2e-3)
    # AND stays cleanly inside the reference physical branch (no sign flip, small off-diag drift).
    candidates: list[_CmeCandidate] = []
    if ref_arr is not None:
        init_sig_zero = np.full(order, 0.005 if fit_loss != "none" else 0.0, dtype=np.float64)
        golden_seed = np.where(mask, ref_arr, 0.0)
        m_g, sig_g, ph_g, rmse_g, ok_g = _refine_lossy_lm(
            init_matrix=golden_seed,
            mask=mask,
            omega=omega,
            s11_meas=s11_m,
            s21_meas=s21_m,
            s22_meas=s22_m,
            init_sigma=init_sig_zero,
            init_phase=init_phase_tuple,
            fit_loss=fit_loss,
            fit_port_phase=remove_port_phase,
            max_nfev=120,
            u_phys=phase_coord,
            use_s22=use_s22,
        )
        candidates.append(("golden+lm", m_g, sig_g, ph_g, rmse_g, ok_g))

        fast_branch_ok = False
        if rmse_g < 2e-3:
            m_g_al, _ = align_signs_to_reference(m_g, ref_arr, allow_load_flip=remove_port_phase)
            off_mask = mask & (~np.eye(order + 2, dtype=bool))
            off_diff = np.where(off_mask, np.abs(m_g_al - ref_arr), 0.0)
            max_off_diff = float(np.max(off_diff)) if off_diff.size else 0.0
            sign_flip = bool(
                np.any(off_mask & (np.abs(ref_arr) > 0.03) & ((m_g_al * ref_arr) < 0.0))
            )
            fast_branch_ok = (not sign_flip) and (max_off_diff < 0.15)

        if not fast_branch_ok:
            if use_s22:
                vf_matrix_init, sigma_est, vf_load_flipped = _init_vf_matrix_candidate(
                    omega=omega,
                    s11_d=s11_d,
                    s21_d=s21_d,
                    s22_d=s22_d,
                    order=order,
                    target_topology=target_topology,
                    mask=mask,
                    ref_arr=ref_arr,
                    has_explicit_mask=sparsity_mask is not None,
                    warnings=warnings,
                )
            else:
                # 1-path T/R VNA: never invert forged S22=S11 in VF Y=(I+S)(I-S)^-1; seed from ref_arr
                vf_matrix_init = np.where(mask, ref_arr, 0.0)
                sigma_est = 0.005 if fit_loss != "none" else 0.0
                vf_load_flipped = False
            init_sig_vec = np.full(order, sigma_est if fit_loss != "none" else 0.0, dtype=np.float64)
            reuse_golden_rmse = (
                rmse_g
                if (fit_loss == "none" or abs(float(sigma_est) - 0.005) <= 0.05)
                else None
            )
            extra = _run_multistart_cme_candidates(
                vf_matrix_init=vf_matrix_init,
                ref_arr=ref_arr,
                mask=mask,
                order=order,
                omega=omega,
                s11_m=s11_m,
                s21_m=s21_m,
                s22_m=s22_m,
                init_sig_vec=init_sig_vec,
                init_phase_tuple=init_phase_tuple,
                fit_loss=fit_loss,
                remove_port_phase=remove_port_phase,
                vf_load_flipped=vf_load_flipped,
                initial_golden_rmse=reuse_golden_rmse,
                target_s21=target_s21_ref,
                u_phys=phase_coord,
                use_s22=use_s22,
            )
            candidates.extend(extra)
    else:
        vf_matrix_init, sigma_est, vf_load_flipped = _init_vf_matrix_candidate(
            omega=omega,
            s11_d=s11_d,
            s21_d=s21_d,
            s22_d=s22_d,
            order=order,
            target_topology=target_topology,
            mask=mask,
            ref_arr=None,
            has_explicit_mask=sparsity_mask is not None,
            warnings=warnings,
        )
        init_sig_vec = np.full(order, sigma_est if fit_loss != "none" else 0.0, dtype=np.float64)
        candidates = _run_multistart_cme_candidates(
            vf_matrix_init=vf_matrix_init,
            ref_arr=None,
            mask=mask,
            order=order,
            omega=omega,
            s11_m=s11_m,
            s21_m=s21_m,
            s22_m=s22_m,
            init_sig_vec=init_sig_vec,
            init_phase_tuple=init_phase_tuple,
            fit_loss=fit_loss,
            remove_port_phase=remove_port_phase,
            vf_load_flipped=vf_load_flipped,
            u_phys=phase_coord,
            use_s22=use_s22,
        )
    if not candidates:
        raise ValueError("CME failed to construct any valid initialization candidate.")

    method_used, m_best, sig_best, ph_best, complex_rmse, converged = _select_best_cme_candidate(
        candidates=candidates,
        ref_arr=ref_arr,
        mask=mask,
        order=order,
        remove_port_phase=remove_port_phase,
    )
    # Physical dead-trace guard: all-zero / near-zero S-parameter data can never be a valid passive filter
    max_s_mag = float(
        max(
            float(np.max(np.abs(s11_m))),
            float(np.max(np.abs(s21_m))),
            float(np.max(np.abs(s22_m))) if use_s22 else 0.0,
        )
    )
    if max_s_mag < 0.05:
        converged = False
        warnings.append(
            "Measured S-parameter amplitude is near zero across the sweep; check VNA connection or .s2p data."
        )
    if not converged:
        warnings.append(
            f"CME optimization did not reach tight convergence (complex RMSE={complex_rmse:.4f}); "
            "verify filter order, center frequency, bandwidth, and target topology."
        )

    # Canonicalize or align final signs consistently with port phases
    phi10_f, tau1_f, phi20_f, tau2_f = ph_best
    if ref_arr is not None:
        m_best, load_sign = align_signs_to_reference(
            m_best, ref_arr, allow_load_flip=remove_port_phase
        )
        if load_sign < 0:
            phi20_f = _wrap_angle_pi(phi20_f + math.pi)
    else:
        cm_canon = canonicalize_signs(
            CouplingMatrix.from_array(m_best, target_topology),
            normalize_port_l=remove_port_phase,
        )
        m_best = cm_canon.matrix
        if "port_l_flip" in cm_canon.provenance:
            phi20_f = _wrap_angle_pi(phi20_f + math.pi)

    # Zero tiny numerical noise outside active mask
    m_best = np.where(mask, m_best, 0.0)
    m_best = 0.5 * (m_best + m_best.T)
    cm_ext = CouplingMatrix.from_array(m_best, target_topology)

    # Convert extracted loss sigma -> unloaded Q_u = f0 / (BW * sigma)
    # Effective unloaded Q is the harmonic mean (since losses add linearly in sigma_k ~ 1/Q_k).
    fbw = bandwidth_mhz / center_freq_mhz
    q_list: list[float | None] = [
        float(1.0 / (fbw * s_val)) if s_val > 1e-7 else None for s_val in sig_best
    ]
    mean_sig = float(np.mean(sig_best)) if len(sig_best) > 0 else 0.0
    mean_qu = float(1.0 / (fbw * mean_sig)) if mean_sig > 1e-7 else None

    # Reconstruct internal & phase-loaded S-parameters (avoid passing None inside mixed list)
    sim_q_arg: list[float] | None = (
        [float(q) if q is not None else 1e12 for q in q_list]
        if any(q is not None for q in q_list)
        else None
    )
    sim_int = simulate_coupling_matrix(
        cm_ext,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=f,
        unloaded_q=sim_q_arg,
    )
    phi1_f = phi10_f + tau1_f * phase_coord
    phi2_f = phi20_f + tau2_f * phase_coord
    s11_rec = sim_int.s11 * np.exp(2j * phi1_f)
    s21_rec = sim_int.s21 * np.exp(1j * (phi1_f + phi2_f))
    s22_rec = sim_int.s22 * np.exp(2j * phi2_f)

    # Final de-embedded measured curves using converged phase parameters
    s11_deemb_f = s11_m * np.exp(-2j * phi1_f)
    s21_deemb_f = s21_m * np.exp(-1j * (phi1_f + phi2_f))
    s22_deemb_f = s22_m * np.exp(-2j * phi2_f)

    # Passband dB RMSE (|Omega| <= 1.0)
    floor = 1e-5
    pb = np.abs(omega) <= 1.0
    if not np.any(pb):
        pb = np.ones(len(omega), dtype=bool)
    s21_m_db = 20.0 * np.log10(np.maximum(np.abs(s21_m[pb]), floor))
    s21_r_db = 20.0 * np.log10(np.maximum(np.abs(s21_rec[pb]), floor))
    s11_m_db = 20.0 * np.log10(np.maximum(np.abs(s11_m[pb]), floor))
    s11_r_db = 20.0 * np.log10(np.maximum(np.abs(s11_rec[pb]), floor))

    pb_s21_rmse = float(np.sqrt(np.mean((s21_m_db - s21_r_db) ** 2)))
    pb_s11_rmse = float(np.sqrt(np.mean((s11_m_db - s11_r_db) ** 2)))
    pb_rmse = float(math.sqrt(0.5 * (pb_s21_rmse**2 + pb_s11_rmse**2)))

    delta_mat, detunings, coupling_errs = _build_cme_delta_diagnostics(
        m_best=m_best,
        ref_arr=ref_arr,
        mask=mask,
        order=order,
        bandwidth_mhz=bandwidth_mhz,
        q_list=q_list,
        allow_corner_parasitics=allow_corner_parasitics,
        warnings=warnings,
    )

    phi10_f = _wrap_angle_pi(phi10_f)
    phi20_f = _wrap_angle_pi(phi20_f)
    port_phase_final = PortPhaseEstimate(
        port1_phase_rad=phi10_f,
        port1_slope_rad_per_omega=tau1_f,
        port2_phase_rad=phi20_f,
        port2_slope_rad_per_omega=tau2_f,
        port1_phase_deg=math.degrees(phi10_f),
        port2_phase_deg=math.degrees(phi20_f),
        port1_delay_ns=(-tau1_f / (math.pi * bandwidth_mhz * 1e6)) * 1e9,
        port2_delay_ns=(-tau2_f / (math.pi * bandwidth_mhz * 1e6)) * 1e9,
        phase_basis=phase_basis_used,
    )

    blind_sign_ambig = bool(remove_port_phase and ref_arr is None)
    if blind_sign_ambig:
        warnings.append(
            "Blind port-phase de-embedding without target_matrix uniquely identifies the coupling "
            "matrix up to an unobservable 180 deg port polarity inversion (S21 <-> -S21)."
        )

    return CmeResult(
        extracted_matrix=cm_ext,
        delta_matrix=delta_mat,
        port_phase=port_phase_final,
        estimated_loss_sigma=tuple(float(v) for v in sig_best),
        estimated_unloaded_q=tuple(q_list),
        mean_unloaded_q=mean_qu,
        freq_mhz=f,
        measured_s11=s11_m,
        measured_s21=s21_m,
        measured_s22=s22_m,
        deembedded_s11=s11_deemb_f,
        deembedded_s21=s21_deemb_f,
        deembedded_s22=s22_deemb_f,
        reconstructed_s11=s11_rec,
        reconstructed_s21=s21_rec,
        reconstructed_s22=s22_rec,
        reconstructed_response=sim_int,
        complex_rmse=complex_rmse,
        passband_s21_rmse_db=pb_s21_rmse,
        passband_s11_rmse_db=pb_s11_rmse,
        passband_rmse_db=pb_rmse,
        resonator_detunings=tuple(detunings),
        coupling_errors=tuple(coupling_errs),
        method_used=method_used,
        converged=converged,
        blind_port_sign_ambiguity=blind_sign_ambig,
        warnings=tuple(warnings),
    )


def generate_synthetic_measured_s2p_data(
    ideal_cm: CouplingMatrix,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    detune_pct: float = 10.0,
    unloaded_q: float = 2500.0,
    port1_phase_deg: float = 65.0,
    port2_phase_deg: float = -125.0,
    port1_slope_rad: float = -0.15,
    port2_slope_rad: float = -0.12,
    noise_db: float = -60.0,
    num_points: int = 201,
    span_factor: float = 3.0,
    seed: int = 42,
) -> tuple[CouplingMatrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a physically realistic detuned, lossy, phase-loaded, noisy 2-port dataset.

    Useful both for closed-loop CME testing and for the frontend 'Generate Noisy Test .s2p' demo.
    """
    if not (math.isfinite(detune_pct) and 0.0 <= detune_pct <= 50.0):
        raise ValueError("detune_pct must be finite and in [0, 50].")
    if not (math.isfinite(unloaded_q) and unloaded_q > 0.0):
        raise ValueError("unloaded_q must be finite and positive.")
    if not (math.isfinite(noise_db) and noise_db <= -10.0):
        raise ValueError("noise_db must be finite and <= -10 dB.")

    rng = np.random.default_rng(seed)
    m_true = ideal_cm.matrix.copy()
    n = ideal_cm.order
    n2 = n + 2
    scale = detune_pct / 100.0

    # Perturb resonator frequencies (self-couplings) and active nonzero couplings
    for i in range(1, n + 1):
        m_true[i, i] += float(rng.uniform(-scale, scale))
    for i in range(n2):
        for j in range(i + 1, n2):
            if abs(m_true[i, j]) > 1e-6:
                factor = 1.0 + float(rng.uniform(-scale, scale))
                m_true[i, j] = m_true[j, i] = m_true[i, j] * factor

    cm_perturbed = CouplingMatrix.from_array(m_true, ideal_cm.topology)
    sim = simulate_coupling_matrix(
        cm_perturbed,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        num_points=num_points,
        span_factor=span_factor,
        unloaded_q=unloaded_q,
    )
    omega = sim.omega_norm
    u_phys = 2.0 * (sim.freq_mhz - float(center_freq_mhz)) / max(1e-9, float(bandwidth_mhz))
    phi1 = math.radians(port1_phase_deg) + port1_slope_rad * u_phys
    phi2 = math.radians(port2_phase_deg) + port2_slope_rad * u_phys

    s11 = sim.s11 * np.exp(2j * phi1)
    s21 = sim.s21 * np.exp(1j * (phi1 + phi2))
    s22 = sim.s22 * np.exp(2j * phi2)

    sigma_n = (10.0 ** (noise_db / 20.0)) / math.sqrt(2.0)
    if sigma_n > 0.0:
        s11 = s11 + sigma_n * (rng.standard_normal(len(omega)) + 1j * rng.standard_normal(len(omega)))
        s21 = s21 + sigma_n * (rng.standard_normal(len(omega)) + 1j * rng.standard_normal(len(omega)))
        s22 = s22 + sigma_n * (rng.standard_normal(len(omega)) + 1j * rng.standard_normal(len(omega)))

    return cm_perturbed, sim.freq_mhz, s11, s21, s22
