"""Phase 3 three-port Star-Junction Diplexer synthesis, simulation, and compensation.

Connects two channel coupling matrices (Channel 1 & Channel 2) in parallel at a
common junction (Port 1 = Common, Port 2 = Ch1, Port 3 = Ch2) using exact
short-circuit Y-matrix star-junction combination, guaranteeing exact 3-port
lossless passivity |S11|^2 + |S21|^2 + |S31|^2 = 1.

Zero-IO pure-function module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def least_squares(*args, **kwargs):  # type: ignore[no-untyped-def]
    from scipy.optimize import least_squares as _least_squares

    return _least_squares(*args, **kwargs)

from app.core.band_metrics import bandpass_edges_mhz, passband_mask
from app.core.matrix import CouplingMatrix
from app.core.response import bandpass_to_lowpass_omega
from app.core.synth import synthesize_coupling_matrix


@dataclass(frozen=True)
class DiplexerChannelSpec:
    """Electrical specification for one channel of a 3-port diplexer."""

    order: int
    center_freq_mhz: float
    bandwidth_mhz: float
    return_loss_db: float = 20.0
    transmission_zeros: tuple[complex, ...] = ()
    topology: str = "folded"
    unloaded_q: float | None = None


@dataclass(frozen=True)
class DiplexerSimulationResult:
    """Three-port S-parameter simulation result for a star-junction diplexer."""

    freq_mhz: np.ndarray
    s11: np.ndarray  # Common port reflection
    s21: np.ndarray  # Common -> Channel 1
    s31: np.ndarray  # Common -> Channel 2
    s22: np.ndarray  # Channel 1 reflection
    s33: np.ndarray  # Channel 2 reflection
    s32: np.ndarray  # Channel-to-channel isolation
    s11_db: np.ndarray
    s21_db: np.ndarray
    s31_db: np.ndarray
    s32_db: np.ndarray
    s22_db: np.ndarray
    s33_db: np.ndarray
    max_unitarity_error: float  # Full 3x3 max |S^H S - I| across all frequencies
    max_passivity_violation: float  # Max positive excess of spectral norm(S^H S) - 1
    ch1_passband_rl_db: float  # Common port P1 (S11) worst RL in Ch1 passband
    ch2_passband_rl_db: float  # Common port P1 (S11) worst RL in Ch2 passband
    p2_port_rl_db: float  # Branch port P2 (S22) worst RL in Ch1 passband
    p3_port_rl_db: float  # Branch port P3 (S33) worst RL in Ch2 passband
    min_isolation_db: float


@dataclass(frozen=True)
class DiplexerDesignResult:
    """Synthesized and junction-compensated diplexer matrices + 3-port simulation."""

    ch1_matrix: CouplingMatrix
    ch2_matrix: CouplingMatrix
    junction_susceptance: float
    response: DiplexerSimulationResult
    iterations: int
    residual: float


def _simulate_diplexer_nodal_s3(
    ch1_cm: CouplingMatrix,
    ch1_f0_mhz: float,
    ch1_bw_mhz: float,
    ch2_cm: CouplingMatrix,
    ch2_f0_mhz: float,
    ch2_bw_mhz: float,
    f_arr: np.ndarray,
    *,
    junction_susceptance: float = 0.0,
    ch1_unloaded_q: float | None = None,
    ch2_unloaded_q: float | None = None,
) -> np.ndarray:
    """Solve 3-port star-junction diplexer directly via coupled (3+N1+N2) nodal system.

    Eliminates the singular intermediate short-circuit admittance inversion ``(Omega*I + M_cc)^-1``
    that crashes on every lossless odd-order symmetric channel and suffers near-pole cancellation.
    Strictly equivalent to parallel star-junction Y combination away from interior poles, while
    remaining nonsingular and unitary to machine precision (~1e-15) at all real frequencies.
    """
    m1 = ch1_cm.matrix.astype(np.complex128)
    m2 = ch2_cm.matrix.astype(np.complex128)
    n1 = ch1_cm.order
    n2 = ch2_cm.order
    num_f = f_arr.size
    dim = 3 + n1 + n2

    w1 = bandpass_to_lowpass_omega(f_arr, ch1_f0_mhz, ch1_bw_mhz)
    w2 = bandpass_to_lowpass_omega(f_arr, ch2_f0_mhz, ch2_bw_mhz)

    sig1 = 0.0
    if ch1_unloaded_q is not None:
        if not (math.isfinite(ch1_unloaded_q) and ch1_unloaded_q > 0.0):
            raise ValueError(f"ch1_unloaded_q must be finite and positive, got {ch1_unloaded_q}.")
        sig1 = 1.0 / ((ch1_bw_mhz / ch1_f0_mhz) * ch1_unloaded_q)

    sig2 = 0.0
    if ch2_unloaded_q is not None:
        if not (math.isfinite(ch2_unloaded_q) and ch2_unloaded_q > 0.0):
            raise ValueError(f"ch2_unloaded_q must be finite and positive, got {ch2_unloaded_q}.")
        sig2 = 1.0 / ((ch2_bw_mhz / ch2_f0_mhz) * ch2_unloaded_q)

    # Assemble static coupled nodal base matrix:
    #   ports = [0: Common, 1: Ch1 out, 2: Ch2 out]
    #   c1    = [3 .. 3+n1-1]
    #   c2    = [3+n1 .. 3+n1+n2-1]
    base = np.zeros((dim, dim), dtype=np.complex128)
    c1_sl = slice(3, 3 + n1)
    c2_sl = slice(3 + n1, dim)

    # Port-port block A_pp = M_pp_sum + B_junc*e0*e0^T - j*I_3
    base[0, 0] = m1[0, 0] + m2[0, 0] + junction_susceptance - 1j
    base[1, 1] = m1[n1 + 1, n1 + 1] - 1j
    base[2, 2] = m2[n2 + 1, n2 + 1] - 1j
    base[0, 1] = base[1, 0] = m1[0, n1 + 1]
    base[0, 2] = base[2, 0] = m2[0, n2 + 1]

    # Port-resonator couplings
    base[0, c1_sl] = m1[0, 1 : n1 + 1]
    base[c1_sl, 0] = m1[1 : n1 + 1, 0]
    base[1, c1_sl] = m1[n1 + 1, 1 : n1 + 1]
    base[c1_sl, 1] = m1[1 : n1 + 1, n1 + 1]

    base[0, c2_sl] = m2[0, 1 : n2 + 1]
    base[c2_sl, 0] = m2[1 : n2 + 1, 0]
    base[2, c2_sl] = m2[n2 + 1, 1 : n2 + 1]
    base[c2_sl, 2] = m2[1 : n2 + 1, n2 + 1]

    # Resonator-resonator blocks (with finite-Q loss)
    base[c1_sl, c1_sl] = m1[1 : n1 + 1, 1 : n1 + 1] - 1j * sig1 * np.eye(n1, dtype=np.complex128)
    base[c2_sl, c2_sl] = m2[1 : n2 + 1, 1 : n2 + 1] - 1j * sig2 * np.eye(n2, dtype=np.complex128)

    a_batch = np.broadcast_to(base, (num_f, dim, dim)).copy()
    idx_c1 = np.arange(3, 3 + n1)
    idx_c2 = np.arange(3 + n1, dim)
    a_batch[:, idx_c1, idx_c1] += w1[:, None]
    a_batch[:, idx_c2, idx_c2] += w2[:, None]

    rhs = np.zeros((num_f, dim, 3), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    rhs[:, 1, 1] = 1.0
    rhs[:, 2, 2] = 1.0
    try:
        g_pp = np.linalg.solve(a_batch, rhs)[:, :3, :]  # (K, 3, 3)
    except np.linalg.LinAlgError:
        a_reg = a_batch.copy()
        res_idx = np.arange(3, dim)
        a_reg[:, res_idx, res_idx] -= 1e-15j
        g_pp = np.linalg.solve(a_reg, rhs)[:, :3, :]

    eye3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (num_f, 3, 3))
    # U3 = I + 2j * [A_dip^-1]_pp == (Y3 - I)(Y3 + I)^-1; apply port flip D = diag(-1, +1, +1)
    u3 = eye3 + 2j * g_pp
    d_sign = np.array([-1.0, 1.0, 1.0], dtype=np.float64)
    return (d_sign[None, :, None] * u3) * d_sign[None, None, :]


def simulate_diplexer(
    ch1_cm: CouplingMatrix,
    ch1_f0_mhz: float,
    ch1_bw_mhz: float,
    ch2_cm: CouplingMatrix,
    ch2_f0_mhz: float,
    ch2_bw_mhz: float,
    *,
    junction_susceptance: float = 0.0,
    ch1_unloaded_q: float | None = None,
    ch2_unloaded_q: float | None = None,
    freq_mhz: np.ndarray | None = None,
    num_points: int = 501,
) -> DiplexerSimulationResult:
    """Simulate 3-port star-junction diplexer S-parameters."""
    if not math.isfinite(junction_susceptance):
        raise ValueError("junction_susceptance must be finite.")
    if ch1_f0_mhz <= 0 or ch1_bw_mhz <= 0 or ch2_f0_mhz <= 0 or ch2_bw_mhz <= 0:
        raise ValueError("Channel center frequencies and bandwidths must be positive.")

    if freq_mhz is None:
        f_low = min(ch1_f0_mhz - 2.0 * ch1_bw_mhz, ch2_f0_mhz - 2.0 * ch2_bw_mhz)
        f_high = max(ch1_f0_mhz + 2.0 * ch1_bw_mhz, ch2_f0_mhz + 2.0 * ch2_bw_mhz)
        f_arr = np.linspace(max(1.0, f_low), f_high, num_points, dtype=np.float64)
    else:
        f_arr = np.asarray(freq_mhz, dtype=np.float64)
        if f_arr.ndim != 1 or f_arr.size == 0 or not np.all(np.isfinite(f_arr)) or np.any(f_arr <= 0):
            raise ValueError("freq_mhz must be a non-empty 1D positive finite array.")

    num_f = len(f_arr)
    eye3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (num_f, 3, 3))
    s3 = _simulate_diplexer_nodal_s3(
        ch1_cm,
        ch1_f0_mhz,
        ch1_bw_mhz,
        ch2_cm,
        ch2_f0_mhz,
        ch2_bw_mhz,
        f_arr,
        junction_susceptance=junction_susceptance,
        ch1_unloaded_q=ch1_unloaded_q,
        ch2_unloaded_q=ch2_unloaded_q,
    )

    s11 = s3[:, 0, 0]
    s21 = s3[:, 1, 0]
    s31 = s3[:, 2, 0]
    s22 = s3[:, 1, 1]
    s33 = s3[:, 2, 2]
    s32 = s3[:, 2, 1]

    floor = 1e-15
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), floor))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), floor))
    s31_db = 20.0 * np.log10(np.maximum(np.abs(s31), floor))
    s32_db = 20.0 * np.log10(np.maximum(np.abs(s32), floor))
    s22_db = 20.0 * np.log10(np.maximum(np.abs(s22), floor))
    s33_db = 20.0 * np.log10(np.maximum(np.abs(s33), floor))

    # Full 3x3 Hermitian Gram matrix S^H S across all 3 columns and all frequencies
    gram = np.einsum("kji,kjl->kil", np.conj(s3), s3)
    max_u_err = float(np.max(np.linalg.norm(gram - eye3, ord="fro", axis=(1, 2))))
    sigma_max = float(np.max(np.linalg.svd(s3, compute_uv=False)))
    max_passivity_viol = max(0.0, sigma_max - 1.0)

    pb1 = passband_mask(f_arr, ch1_f0_mhz, ch1_bw_mhz, edge_omega=1.0)
    pb2 = passband_mask(f_arr, ch2_f0_mhz, ch2_bw_mhz, edge_omega=1.0)
    ch1_rl = float(-np.max(s11_db[pb1])) if np.any(pb1) else 0.0
    ch2_rl = float(-np.max(s11_db[pb2])) if np.any(pb2) else 0.0
    p2_rl = float(-np.max(s22_db[pb1])) if np.any(pb1) else 0.0
    p3_rl = float(-np.max(s33_db[pb2])) if np.any(pb2) else 0.0
    pb_both = pb1 | pb2
    min_iso = float(-np.max(s32_db[pb_both])) if np.any(pb_both) else float(-np.max(s32_db))

    return DiplexerSimulationResult(
        freq_mhz=f_arr,
        s11=s11,
        s21=s21,
        s31=s31,
        s22=s22,
        s33=s33,
        s32=s32,
        s11_db=s11_db,
        s21_db=s21_db,
        s31_db=s31_db,
        s32_db=s32_db,
        s22_db=s22_db,
        s33_db=s33_db,
        max_unitarity_error=max_u_err,
        max_passivity_violation=max_passivity_viol,
        ch1_passband_rl_db=ch1_rl,
        ch2_passband_rl_db=ch2_rl,
        p2_port_rl_db=p2_rl,
        p3_port_rl_db=p3_rl,
        min_isolation_db=min_iso,
    )


def synthesize_diplexer(
    ch1: DiplexerChannelSpec,
    ch2: DiplexerChannelSpec,
    *,
    optimize_junction: bool = True,
    num_points: int = 401,
) -> DiplexerDesignResult:
    """Synthesize a 3-port star-junction diplexer with optional junction-loading compensation."""
    if abs(ch1.center_freq_mhz - ch2.center_freq_mhz) <= 0.5 * (
        ch1.bandwidth_mhz + ch2.bandwidth_mhz
    ):
        raise ValueError("Diplexer channel passbands overlap; increase channel separation.")

    out1 = synthesize_coupling_matrix(
        order=ch1.order,
        return_loss_db=ch1.return_loss_db,
        transmission_zeros=ch1.transmission_zeros,
        topology=ch1.topology,
    )
    out2 = synthesize_coupling_matrix(
        order=ch2.order,
        return_loss_db=ch2.return_loss_db,
        transmission_zeros=ch2.transmission_zeros,
        topology=ch2.topology,
    )

    m1_base = out1.matrix.matrix.copy()
    m2_base = out2.matrix.matrix.copy()
    b_junc = 0.0
    iterations = 0
    residual = 0.0

    if optimize_junction:
        # Optimize front-end resonators & couplings of both channels + junction susceptance
        # across exact canonical geometric passband edges to cancel mutual reactive loading.
        f1_lo, f1_hi = bandpass_edges_mhz(ch1.center_freq_mhz, ch1.bandwidth_mhz, edge_omega=1.0)
        f2_lo, f2_hi = bandpass_edges_mhz(ch2.center_freq_mhz, ch2.bandwidth_mhz, edge_omega=1.0)
        f_pb1 = np.linspace(f1_lo, f1_hi, 31)
        f_pb2 = np.linspace(f2_lo, f2_hi, 31)
        f_opt = np.concatenate([f_pb1, f_pb2])
        target_s11_1 = 10.0 ** (-ch1.return_loss_db / 20.0)
        target_s11_2 = 10.0 ** (-ch2.return_loss_db / 20.0)
        n1_opt = min(ch1.order, 3)
        n2_opt = min(ch2.order, 3)

        # Preserve exact channel topology sparsity: vary only active front-end edges
        # (common-port couplings + first k diagonals + active couplings among first k resonators).
        def _active_front_edges(m_base: np.ndarray, k: int) -> list[tuple[int, int]]:
            edges: list[tuple[int, int]] = []
            n_ch = m_base.shape[0] - 2
            for r in range(1, n_ch + 1):
                if abs(float(m_base[0, r])) > 1e-6:
                    edges.append((0, r))
            for i in range(1, k + 1):
                edges.append((i, i))
            for i in range(1, k + 1):
                for j in range(i + 1, k + 1):
                    if abs(float(m_base[i, j])) > 1e-6:
                        edges.append((i, j))
            return edges

        edges1 = _active_front_edges(m1_base, n1_opt)
        edges2 = _active_front_edges(m2_base, n2_opt)

        def _extract_vars(m1: np.ndarray, m2: np.ndarray, bj: float) -> np.ndarray:
            v: list[float] = [bj]
            for m, ed in ((m1, edges1), (m2, edges2)):
                for r, c in ed:
                    v.append(float(m[r, c]))
            return np.asarray(v, dtype=np.float64)

        def _apply_vars(x: np.ndarray) -> tuple[CouplingMatrix, CouplingMatrix, float]:
            ptr = 0
            bj = float(x[ptr])
            ptr += 1
            mats = []
            for base, ed, topo in (
                (m1_base, edges1, out1.matrix.topology),
                (m2_base, edges2, out2.matrix.topology),
            ):
                m = base.copy()
                for r, c in ed:
                    val = float(x[ptr])
                    m[r, c] = val
                    if r != c:
                        m[c, r] = val
                    ptr += 1
                mats.append(CouplingMatrix.from_array(m, topology=topo, provenance=("diplexer_opt",)))
            return mats[0], mats[1], bj

        def _cost_vec(x: np.ndarray) -> np.ndarray:
            c1, c2, bj = _apply_vars(x)
            s3 = _simulate_diplexer_nodal_s3(
                c1,
                ch1.center_freq_mhz,
                ch1.bandwidth_mhz,
                c2,
                ch2.center_freq_mhz,
                ch2.bandwidth_mhz,
                f_opt,
                junction_susceptance=bj,
                ch1_unloaded_q=ch1.unloaded_q,
                ch2_unloaded_q=ch2.unloaded_q,
            )
            mag_s11 = np.abs(s3[:, 0, 0])
            # Penalize excess reflection above target RL + mild penalty for deep ripple
            n_half = len(f_pb1)
            exc1 = np.maximum(0.0, mag_s11[:n_half] - 0.85 * target_s11_1) * 10.0
            exc2 = np.maximum(0.0, mag_s11[n_half:] - 0.85 * target_s11_2) * 10.0
            return np.concatenate([exc1, exc2, 0.25 * mag_s11])

        x0 = _extract_vars(m1_base, m2_base, 0.0)
        opt = least_squares(_cost_vec, x0, method="trf", ftol=1e-10, xtol=1e-10, max_nfev=120)
        cm1_final, cm2_final, b_junc = _apply_vars(opt.x)
        iterations = int(opt.nfev)
        residual = float(opt.cost)
    else:
        cm1_final = out1.matrix
        cm2_final = out2.matrix

    sim_final = simulate_diplexer(
        cm1_final,
        ch1.center_freq_mhz,
        ch1.bandwidth_mhz,
        cm2_final,
        ch2.center_freq_mhz,
        ch2.bandwidth_mhz,
        junction_susceptance=b_junc,
        ch1_unloaded_q=ch1.unloaded_q,
        ch2_unloaded_q=ch2.unloaded_q,
        num_points=num_points,
    )

    return DiplexerDesignResult(
        ch1_matrix=cm1_final,
        ch2_matrix=cm2_final,
        junction_susceptance=b_junc,
        response=sim_final,
        iterations=iterations,
        residual=residual,
    )


def build_default_diplexer_channels(
    ch1_f0_mhz: float = 1950.0,
    ch1_bw_mhz: float = 60.0,
    ch2_f0_mhz: float = 2140.0,
    ch2_bw_mhz: float = 60.0,
    order: int = 4,
    return_loss_db: float = 20.0,
    tzs_ch1: Sequence[complex] = (),
    tzs_ch2: Sequence[complex] = (),
) -> tuple[DiplexerChannelSpec, DiplexerChannelSpec]:
    """Convenience constructor for standard dual-band diplexer specifications."""
    return (
        DiplexerChannelSpec(
            order=order,
            center_freq_mhz=ch1_f0_mhz,
            bandwidth_mhz=ch1_bw_mhz,
            return_loss_db=return_loss_db,
            transmission_zeros=tuple(tzs_ch1),
        ),
        DiplexerChannelSpec(
            order=order,
            center_freq_mhz=ch2_f0_mhz,
            bandwidth_mhz=ch2_bw_mhz,
            return_loss_db=return_loss_db,
            transmission_zeros=tuple(tzs_ch2),
        ),
    )
