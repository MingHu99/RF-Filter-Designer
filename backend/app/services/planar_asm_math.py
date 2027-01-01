"""Planar / SIW Auto-ASM coarse-model math, fidelity schedule and OOF helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.services.planar_asm_plan import PlanarAsmVarSpec


def extract_coarse_target_vector(
    cm_mat: np.ndarray,
    plan: list[PlanarAsmVarSpec],
    ref_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Extract the coarse coupling-matrix vector corresponding 1-to-1 with ``plan``.

    When ``ref_mat`` is provided, off-diagonal couplings are projected along the target
    polarity ``sign(ref_mat[r, c]) * cm_mat[r, c]`` so a sign-flipped parasitic cross-coupling
    produces a negative value (driving ASM toward stronger target-polarity coupling) rather
    than erroneously reversing direction via ``abs()``.
    """
    arr = np.asarray(cm_mat, dtype=np.float64)
    ref_arr = np.asarray(ref_mat, dtype=np.float64) if ref_mat is not None else None
    vals: list[float] = []
    for spec in plan:
        if not spec.cm_pairs:
            vals.append(0.0)
            continue
        samples = []
        for r, c in spec.cm_pairs:
            if r == c:
                samples.append(float(arr[r, c]))
            elif ref_arr is not None and r < ref_arr.shape[0] and c < ref_arr.shape[1]:
                sgn = 1.0 if float(ref_arr[r, c]) >= 0.0 else -1.0
                samples.append(sgn * float(arr[r, c]))
            else:
                samples.append(abs(float(arr[r, c])))
        vals.append(float(np.mean(samples)))
    return np.asarray(vals, dtype=np.float64)


def build_planar_interaction_mask(plan: list[PlanarAsmVarSpec], order: int) -> np.ndarray:
    """Build physical locality sparsity mask S[r, c] for planar/SIW Schubert Sparse Broyden."""
    m = len(plan)
    if m == 0:
        return np.zeros((0, 0), dtype=bool)
    footprints: list[set[int]] = []
    for spec in plan:
        res: set[int] = set()
        for r, c in spec.cm_pairs:
            if 1 <= r <= order:
                res.add(r)
            if 1 <= c <= order:
                res.add(c)
        if not res:
            res.update(range(1, order + 1))
        footprints.append(res)
    mask = np.eye(m, dtype=bool)
    for r in range(m):
        for c in range(m):
            if footprints[r] & footprints[c]:
                mask[r, c] = True
    return mask


def build_initial_jacobian(
    plan: list[PlanarAsmVarSpec],
    x_c_star: np.ndarray,
    *,
    fbw: float,
    filter_kind: str = "",
) -> np.ndarray:
    """Build a physics-calibrated initial Jacobian B0 = d(x_c)/d(x_mm) with off-diagonal loading priors."""
    m = len(plan)
    B = np.zeros((m, m), dtype=np.float64)
    eff_fbw = max(0.005, float(fbw))
    # Waveguide TE10 cavities have dispersion factor (lambda_0 / lambda_g)^2 ~ 0.45..0.65;
    # square TE101 SIW cavities share resonance equally across width & length (factor ~0.5..0.85).
    len_disp_factor = (
        0.55
        if filter_kind == "waveguide_iris"
        else 0.85
        if filter_kind == "siw_cavity"
        else 1.0
    )

    row_diag_cavs: dict[int, list[int]] = {}
    for i, spec in enumerate(plan):
        x0 = max(0.15, float(spec.init_val))
        t_val = abs(float(x_c_star[i]))
        if spec.kind in ("cav_dim", "res_len", "sec_len"):
            sens = (1.7 * len_disp_factor) / (x0 * eff_fbw)
            B[i, i] = spec.expected_sign * max(0.25, min(25.0, sens))
            cavs = [r for r, c in spec.cm_pairs if r == c and r >= 1]
            if cavs:
                row_diag_cavs[i] = cavs
        elif spec.kind in ("iris_w", "cross_iris_w", "io_iris_w"):
            sens = 2.4 * max(0.35, t_val) / x0
            B[i, i] = spec.expected_sign * max(0.15, min(15.0, sens))
        elif spec.kind in ("gap", "cross_gap"):
            sens = 1.6 * max(0.30, t_val) / x0
            B[i, i] = spec.expected_sign * max(0.20, min(20.0, sens))
        else:
            sens = 1.2 * max(0.30, t_val) / x0
            B[i, i] = spec.expected_sign * max(0.15, min(15.0, sens))

    # Populate exact mean-derivative off-diagonal loading onto resonator rows (handles symmetric pairing)
    for col, spec in enumerate(plan):
        x0 = max(0.15, float(spec.init_val))
        if spec.kind in ("iris_w", "cross_iris_w", "io_iris_w"):
            loading = min(1.2, 0.0065 / (eff_fbw * x0))
        elif spec.kind in ("gap", "cross_gap"):
            loading = -min(1.0, 0.0032 / (eff_fbw * x0))
        else:
            continue

        # Deduplicate physical coupling apertures controlled by column `col`
        unique_pairs = {(min(r, c), max(r, c)) for r, c in spec.cm_pairs}
        for row, diag_cavs in row_diag_cavs.items():
            if row == col:
                continue
            # Derivative of mean(M_{k,k} for k in diag_cavs) wrt column `col`
            total_touches = sum(
                1 for cav in diag_cavs for pair in unique_pairs if cav in pair
            )
            if total_touches > 0:
                B[row, col] += (total_touches / len(diag_cavs)) * loading
    return B


@dataclass(frozen=True)
class BpfMetrics:
    covered: bool
    rl_db: float
    il_db: float
    output_rl_db: float
    detuned: bool

    def meets_target(self, target_rl_db: float) -> bool:
        # Allow 1 dB of port imbalance. A matched attenuator or active gain is
        # not a valid passive passband, even if both reflections are small.
        return (
            self.covered and not self.detuned
            and self.rl_db >= target_rl_db
            and self.output_rl_db >= target_rl_db - 1.0
            and -0.5 <= self.il_db <= 3.0
        )


def evaluate_bpf_metrics(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    detuned: bool = False,
) -> BpfMetrics:
    """Require the requested sweep span and use the common RF passband convention."""
    from app.core.band_metrics import bandpass_edges_mhz, passband_mask

    freq = np.asarray(freq_mhz, dtype=float)
    f_lo, f_hi = bandpass_edges_mhz(center_freq_mhz, bandwidth_mhz)
    tol = max(1e-6, 1e-9 * max(abs(f_hi), 1.0))
    mask = passband_mask(freq, center_freq_mhz, bandwidth_mhz)
    if (
        np.count_nonzero(mask) < 2
        or not np.all(np.isfinite(freq))
        or np.min(freq) > f_lo + tol
        or np.max(freq) < f_hi - tol
        or any(np.shape(s) != freq.shape or not np.all(np.isfinite(s)) for s in (s11, s21, s22))
    ):
        # Finite sentinels keep the legacy (RL, IL) interface JSON-safe.
        return BpfMetrics(False, 0.0, 99.0, 0.0, detuned)

    def loss_db(samples: np.ndarray) -> np.ndarray:
        return -20.0 * np.log10(np.maximum(np.abs(np.asarray(samples)[mask]), 1e-12))

    insertion_loss = loss_db(s21)
    return BpfMetrics(
        True, float(np.min(loss_db(s11))), float(np.max(insertion_loss)),
        float(np.min(loss_db(s22))), detuned or bool(np.min(insertion_loss) < -0.5),
    )


def evaluate_passband_metrics(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    is_lowpass: bool = False,
) -> tuple[float, float]:
    """Worst input RL and IL. An uncovered bandpass returns (0, 99) dB."""
    if not is_lowpass:
        metrics = evaluate_bpf_metrics(
            freq_mhz, s11, s21, s11,
            center_freq_mhz=center_freq_mhz, bandwidth_mhz=bandwidth_mhz,
        )
        return metrics.rl_db, metrics.il_db
    mask = (freq_mhz >= 0.05 * center_freq_mhz) & (freq_mhz <= 0.92 * center_freq_mhz)
    if not np.any(mask):
        mask = np.ones_like(freq_mhz, dtype=bool)
    s11_mag = np.maximum(np.abs(s11[mask]), 1e-12)
    s21_mag = np.maximum(np.abs(s21[mask]), 1e-12)
    rl_db = float(-20.0 * np.log10(np.max(s11_mag)))
    il_db = float(-20.0 * np.log10(np.min(s21_mag)))
    return rl_db, il_db


def evaluate_lpf_composite_residual(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    *,
    cutoff_mhz: float,
    target_rl_db: float,
    order: int = 5,
) -> tuple[float, float]:
    """Evaluate LPF composite cost (RL deficit + Chebyshev-aware 3 dB cutoff + stopband) and f_3dB."""
    rl_db, _ = evaluate_passband_metrics(
        freq_mhz, s11, s21, center_freq_mhz=cutoff_mhz, bandwidth_mhz=cutoff_mhz, is_lowpass=True
    )
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-12))
    # Locate -3 dB cutoff frequency
    below = np.where(s21_db <= -3.0)[0]
    f_3db = float(freq_mhz[below[0]]) if below.size > 0 else float(freq_mhz[-1])
    # Equal-ripple Chebyshev LPFs have their physical -3 dB point above the equal-ripple
    # passband edge fc: omega_3dB = cosh(acosh(1/eps) / N) (~1.12*fc for N=5, RL=15 dB).
    eff_n = max(2, int(order))
    inv_eps = math.sqrt(max(10.0 ** (max(float(target_rl_db), 3.5) / 10.0) - 1.0, 1.0001))
    cheb_3db_ratio = min(1.22, max(1.03, math.cosh(math.acosh(inv_eps) / eff_n)))
    f_lo_ok = 0.98 * cutoff_mhz
    f_hi_ok = cheb_3db_ratio * cutoff_mhz
    if f_3db < f_lo_ok:
        fc_err = (f_lo_ok - f_3db) / max(1.0, cutoff_mhz)
    elif f_3db > f_hi_ok:
        fc_err = (f_3db - f_hi_ok) / max(1.0, cutoff_mhz)
    else:
        fc_err = 0.0
    rl_pen = max(0.0, float(target_rl_db) - rl_db) / max(1.0, float(target_rl_db))
    # Stopband check at >= 1.8 * fc (target >= 20 dB rejection)
    sb_mask = freq_mhz >= 1.8 * cutoff_mhz
    sb_pen = 0.0
    if np.any(sb_mask):
        worst_sb_rej = float(-np.max(s21_db[sb_mask]))
        sb_pen = max(0.0, 20.0 - worst_sb_rej) / 20.0
    return float(rl_pen + 1.8 * fc_err + 0.6 * sb_pen), f_3db


LPF_CONVERGED_RESIDUAL_MAX = 0.25
LPF_PROMOTE_RESIDUAL_MAX = 0.35
COARSE_DELTA_S_MIN = 0.024
FINE_VERIFY_MAX_DELTA_S = 0.01
FINE_VERIFY_MAX_PASSES = 14


def _is_lpf_converged(
    rl_db: float,
    residual: float,
    target_rl_db: float,
    *,
    residual_max: float = LPF_CONVERGED_RESIDUAL_MAX,
) -> bool:
    """LPF converges when passband RL reaches target and cutoff/stopband residual is reasonable."""
    return float(rl_db) >= float(target_rl_db) and float(residual) <= float(residual_max)


def _is_lpf_candidate_better(
    rl_cand: float,
    res_cand: float,
    rl_best: float,
    res_best: float,
    target_rl_db: float,
    *,
    residual_max: float = LPF_CONVERGED_RESIDUAL_MAX,
    promote_residual_max: float = LPF_PROMOTE_RESIDUAL_MAX,
) -> bool:
    """Decide whether an LPF candidate replaces the best solution (convergence-aware, physics-first)."""
    cand_conv = _is_lpf_converged(rl_cand, res_cand, target_rl_db, residual_max=residual_max)
    best_conv = _is_lpf_converged(rl_best, res_best, target_rl_db, residual_max=residual_max)
    if cand_conv != best_conv:
        return cand_conv
    if cand_conv:
        if abs(float(res_cand) - float(res_best)) > 1e-9:
            return float(res_cand) < float(res_best)
        return float(rl_cand) > float(rl_best)
    if (
        float(rl_cand) >= float(target_rl_db)
        and float(rl_best) < float(target_rl_db)
        and float(res_cand) <= float(promote_residual_max)
    ):
        return True
    if float(res_cand) < float(res_best) - 1e-9:
        return True
    return abs(float(res_cand) - float(res_best)) <= 1e-9 and float(rl_cand) > float(rl_best)


@dataclass(frozen=True)
class PlanarFidelityProfile:
    """One HFSS mesh/sweep fidelity tier for a Planar / SIW / Waveguide Auto-ASM evaluation."""

    tier: str  # "coarse" | "medium" | "fine"
    max_delta_s: float
    max_passes: int
    sweep_type: str  # "Interpolating" | "Fast"

    @property
    def is_coarse(self) -> bool:
        return _is_coarse_evaluation(self.max_delta_s, self.sweep_type)


def _is_coarse_evaluation(max_delta_s: float, sweep_type: str) -> bool:
    """True for low-fidelity evaluations that must never directly declare converged."""
    return float(max_delta_s) >= COARSE_DELTA_S_MIN - 1e-12 or str(sweep_type) != "Interpolating"


def _fidelity_changed(
    prev_delta_s: float,
    prev_sweep_type: str,
    delta_s: float,
    sweep_type: str,
    *,
    delta_tol: float = 0.006,
) -> bool:
    """True when mesh delta-S or sweep type changed so a cross-fidelity Broyden secant is invalid."""
    return abs(float(delta_s) - float(prev_delta_s)) > float(delta_tol) or str(sweep_type) != str(
        prev_sweep_type
    )


def _select_planar_fidelity_profile(
    *,
    is_lpf: bool,
    rl_db: float | None,
    target_rl_db: float,
    iteration: int,
    max_iterations: int,
    in_stage2: bool = False,
    filter_kind: str = "",
) -> PlanarFidelityProfile:
    """Deterministic coarse-to-fine HFSS fidelity schedule for Auto-ASM.

    * Microstrip bandpass needs a converged adaptive mesh (>=12 passes, ΔS<=0.02) even
      during coarse centering to avoid 100+ MHz trace-capacitance mesh bias; speedup
      comes safely from ``Fast`` sweep vs ``Interpolating`` sweep.
    * Waveguide / SIW EqWall coarse centering: Fast sweep, 0.025, 10 passes.
    * Medium: Interpolating, 0.015-0.020, 12-14 passes.
    * Final window / near-target / SIW Stage-2: Interpolating, 0.01, 14 (16 Stage-2) passes.
    * LPF always stays ``Interpolating`` (wide 50:1 DC sweep) with 0.02/12 coarse, 0.012/14 fine.
    """
    it = int(iteration)
    max_it = max(1, int(max_iterations))
    rl = -1.0 if rl_db is None else float(rl_db)
    tgt = float(target_rl_db)
    final_window = it >= max_it - 1
    is_microstrip = str(filter_kind or "").startswith("microstrip_")
    if is_lpf:
        if final_window or rl >= tgt - 2.0:
            return PlanarFidelityProfile("fine", 0.012, FINE_VERIFY_MAX_PASSES, "Interpolating")
        return PlanarFidelityProfile("coarse", 0.02, 12, "Interpolating")
    if in_stage2:
        return PlanarFidelityProfile("fine", FINE_VERIFY_MAX_DELTA_S, 16, "Interpolating")
    if final_window or rl >= tgt - 2.0:
        return PlanarFidelityProfile("fine", FINE_VERIFY_MAX_DELTA_S, FINE_VERIFY_MAX_PASSES, "Interpolating")
    coarse_upper = min(12.0, tgt - 4.0)
    if rl < coarse_upper:
        if is_microstrip:
            return PlanarFidelityProfile("coarse", 0.02, 12, "Fast")
        return PlanarFidelityProfile("coarse", 0.025, 10, "Fast")
    if rl < tgt - 2.0:
        if is_microstrip:
            return PlanarFidelityProfile("medium", 0.015, 14, "Interpolating")
        return PlanarFidelityProfile("medium", 0.02, 12, "Interpolating")
    return PlanarFidelityProfile("fine", FINE_VERIFY_MAX_DELTA_S, FINE_VERIFY_MAX_PASSES, "Interpolating")


def detect_oof_frequency_shift_scale(
    freq_mhz: np.ndarray,
    s21: np.ndarray,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    threshold_bw_ratio: float = 0.65,
    s11: np.ndarray | None = None,
) -> tuple[bool, float, float]:
    """Detect an Out-Of-Frame (OOF) passband center-frequency drift before CME extraction.

    Returns ``(is_oof, length_scale_factor, measured_center_mhz)``.
    Because cavity/resonator frequency scales inversely with length (f0 ~ 1/L),
    multiplying resonator dimensions by ``f_meas / f_target`` pulls the passband back in-band.
    """
    f = np.asarray(freq_mhz, dtype=np.float64)
    s21_mag = np.maximum(np.abs(np.asarray(s21, dtype=np.complex128)), 1e-12)
    if f.size < 5:
        return False, 1.0, float(center_freq_mhz)
    s21_db = 20.0 * np.log10(s21_mag)
    peak_idx = int(np.argmax(s21_db))
    peak_db = float(s21_db[peak_idx])
    if peak_db <= -28.0:
        # Deeply out-of-band / strongly detuned passband: use S11 return-loss dip or
        # reflection group-delay peak (or sloped sweep-edge S21) instead of blindly reporting in-band!
        f_est: float | None = None
        if s11 is not None and len(s11) == f.size:
            s11_c = np.asarray(s11, dtype=np.complex128)
            s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_c), 1e-12))
            dip_idx = int(np.argmin(s11_db))
            if float(s11_db[dip_idx]) < min(-2.0, float(np.median(s11_db)) - 2.0):
                f_est = float(f[dip_idx])
            else:
                ph = np.unwrap(np.angle(s11_c))
                df = np.maximum(np.diff(f), 1e-9)
                gd = -np.diff(ph) / (2.0 * math.pi * df)
                if gd.size >= 3:
                    gd_idx = int(np.argmax(gd))
                    if float(gd[gd_idx]) > 2.5 * float(np.median(np.abs(gd)) + 1e-9):
                        f_est = float(0.5 * (f[gd_idx] + f[gd_idx + 1]))
        if f_est is None and (float(peak_db - np.min(s21_db)) >= 3.0):
            f_est = float(f[peak_idx])
        if f_est is None:
            return False, 1.0, float(center_freq_mhz)
        scale = float(np.clip(f_est / max(1e-6, float(center_freq_mhz)), 0.82, 1.22))
        if abs(f_est - float(center_freq_mhz)) > float(threshold_bw_ratio) * max(1e-6, float(bandwidth_mhz)):
            return True, scale, f_est
        return False, 1.0, f_est

    # Compute contiguous -6 dB passband centroid strictly around peak_idx (immune to out-of-band spurious lobes!)
    thresh_db = peak_db - 6.0
    left_idx = peak_idx
    while left_idx > 0 and s21_db[left_idx - 1] >= thresh_db:
        left_idx -= 1
    right_idx = peak_idx
    while right_idx < f.size - 1 and s21_db[right_idx + 1] >= thresh_db:
        right_idx += 1
    f_meas = float(0.5 * (f[left_idx] + f[right_idx]))

    drift_mhz = abs(f_meas - float(center_freq_mhz))
    if drift_mhz > float(threshold_bw_ratio) * max(1e-6, float(bandwidth_mhz)):
        scale = float(np.clip(f_meas / max(1e-6, float(center_freq_mhz)), 0.82, 1.22))
        return True, scale, f_meas
    return False, 1.0, f_meas


def compute_oof_rescue_step(
    x_cur: np.ndarray,
    plan: list[PlanarAsmVarSpec],
    scale: float,
) -> np.ndarray:
    """Compute a uniform resonator/cavity dimension rescue step for OOF center-frequency recovery."""
    dx = np.zeros(len(plan), dtype=np.float64)
    for i, spec in enumerate(plan):
        if spec.kind in ("cav_dim", "res_len"):
            raw = float(x_cur[i]) * (float(scale) - 1.0)
            lim = 2.0 * max(1e-4, float(spec.max_step))
            dx[i] = float(np.clip(raw, -lim, lim))
    return dx


def should_update_broyden_jacobian(
    *,
    step_norm: float,
    cme_fit_rmse_prev: float,
    cme_fit_rmse_cand: float,
    max_cme_rmse: float = 0.18,
) -> bool:
    """Quality gate preventing noisy or OOF CME extractions from poisoning the Broyden Jacobian."""
    if not math.isfinite(step_norm) or step_norm <= 1e-5:
        return False
    if not (math.isfinite(cme_fit_rmse_prev) and math.isfinite(cme_fit_rmse_cand)):
        return False
    return cme_fit_rmse_prev <= max_cme_rmse and cme_fit_rmse_cand <= max_cme_rmse
