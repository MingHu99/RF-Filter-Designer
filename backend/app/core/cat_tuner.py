"""Computer-Aided Tuning (CAT) Auto-Tuning Engine — strictly Zero-IO.

Deterministic, zero-training-data engineering tuning advisor combining:
1. Real-time Phase 4 CME extraction (with Port Phase Cache reuse across frames for < 100 ms latency).
2. Linear Slope strategy (`linear_slope`) using physical & online-adapted sensitivities.
3. Grouped Slope + Benefit Scoring strategy (`grouped_benefit`, multi-screw sensitivity ranking):
   evaluates resonator-group, coupling-group, and joint-damped screw adjustments, scoring each
   candidate's predicted passband Return Loss & matrix error improvement before emitting
   prioritized CW/CCW screw-turn instructions.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.core.asm_math import solve_trust_region_lm_step, update_sparse_scaled_broyden
from app.core.cme import CmeResult, PortPhaseEstimate, extract_coupling_matrix
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix

TuningStrategy = Literal["grouped_benefit", "linear_slope"]


@dataclass(frozen=True)
class ScrewDescriptor:
    """Physical tuning screw mapped to a coupling matrix entry (row, col)."""

    screw_id: str
    kind: Literal["resonator", "coupling"]
    row: int
    col: int
    label: str
    # Nominal sensitivity: change in matrix entry M[row, col] per +1 CW screw turn
    # Resonator screw CW (pushing in) lowers f_res => increases M_ii (+slope > 0)
    # Coupling screw CW (pushing in) increases |M_ij| magnitude
    nominal_slope_per_turn: float
    screw_diameter_mm: float = 3.0
    thread_pitch_mm: float = 0.50
    screw_spec: str = "M3×0.50"


@dataclass(frozen=True)
class ScrewGuidanceItem:
    """Actionable tuning instruction for one physical screw."""

    screw_id: str
    kind: Literal["resonator", "coupling"]
    label: str
    row: int
    col: int
    ideal_value: float
    extracted_value: float
    delta_value: float
    error_display: str  # e.g. "+4.2 MHz" or "-6.5%"
    recommended_turns: float  # positive = CW (旋入), negative = CCW (旋出)
    direction: Literal["cw", "ccw", "aligned"]
    priority: int
    in_tolerance: bool
    screw_spec: str = "M3×0.50"
    thread_pitch_mm: float = 0.50
    recommended_mm: float = 0.0
    action_text: str = ""
    limit_hit: str | None = None


@dataclass(frozen=True)
class CatFrameDiagnosis:
    """Single-frame CAT measurement diagnosis + screw guidance."""

    step: int
    strategy: TuningStrategy
    selected_group: str
    current_passband_rl_db: float
    predicted_next_rl_db: float
    predicted_rl_gain_db: float
    matrix_error_norm: float
    max_freq_error_mhz: float
    max_coupling_error_pct: float
    converged: bool
    extracted_matrix: CouplingMatrix
    cme_result: CmeResult
    guidance: tuple[ScrewGuidanceItem, ...]
    port_phase_cache: PortPhaseEstimate


def build_screw_map(
    ideal_cm: CouplingMatrix,
    bandwidth_mhz: float,
    mhz_per_turn: float = 12.0,
    coupling_pct_per_turn: float = 15.0,
    *,
    tuning_screw_diameters_mm: Sequence[float] | None = None,
    iris_screw_diameters_mm: Sequence[float] | None = None,
) -> tuple[ScrewDescriptor, ...]:
    """Enumerate all physical resonator & active coupling screws with per-screw ISO metric pitches."""
    from app.core.dimension import metric_screw_pitch_mm

    if not (math.isfinite(bandwidth_mhz) and bandwidth_mhz > 0.0):
        raise ValueError("bandwidth_mhz must be finite and positive.")
    if not (math.isfinite(mhz_per_turn) and mhz_per_turn > 0.0):
        raise ValueError("mhz_per_turn must be finite and positive.")
    if not (math.isfinite(coupling_pct_per_turn) and coupling_pct_per_turn > 0.0):
        raise ValueError("coupling_pct_per_turn must be finite and positive.")

    n = ideal_cm.order
    n2 = n + 2
    m = ideal_cm.matrix
    tol = 1e-6

    # Validate Source/Load port couplings and continuous Source-to-Load path
    if not np.any(np.abs(m[0, 1 : n + 1]) > tol):
        raise ValueError("CAT requires at least one non-zero input (Source) coupling.")
    if not np.any(np.abs(m[n + 1, 1 : n + 1]) > tol):
        raise ValueError("CAT requires at least one non-zero output (Load) coupling.")
    visited = {0}
    queue: deque[int] = deque([0])
    while queue:
        u = queue.popleft()
        for v in range(n2):
            if v != u and v not in visited and abs(float(m[u, v])) > tol:
                visited.add(v)
                queue.append(v)
    if (n + 1) not in visited:
        raise ValueError(
            "CAT requires a connected coupling graph from Source (S) to Load (L)."
        )

    labels = ["S", *[f"R{k}" for k in range(1, n + 1)], "L"]
    screws: list[ScrewDescriptor] = []

    def _resolve_diam(seq: Sequence[float] | None, idx: int, fallback: float) -> float:
        if seq is not None and 0 <= idx < len(seq):
            v = float(seq[idx])
            if math.isfinite(v) and v > 0.0:
                return v
        if seq is not None and len(seq) > 0:
            v = float(seq[0])
            if math.isfinite(v) and v > 0.0:
                return v
        return fallback

    # 1. Resonator frequency screws: +1 turn CW lowers f_res by mhz_per_turn * pitch/0.5 * (d/3)^1.6
    base_res_slope = 2.0 * mhz_per_turn / bandwidth_mhz
    for i in range(1, n + 1):
        d_mm = _resolve_diam(tuning_screw_diameters_mm, i - 1, 3.0)
        lbl_m, pitch = metric_screw_pitch_mm(d_mm)
        scale_t = float(np.clip((pitch / 0.50) * ((d_mm / 3.0) ** 1.6), 0.12, 3.0))
        screws.append(
            ScrewDescriptor(
                screw_id=f"R{i}",
                kind="resonator",
                row=i,
                col=i,
                label=f"R{i} 调谐螺钉 ({lbl_m})",
                nominal_slope_per_turn=base_res_slope * scale_t,
                screw_diameter_mm=round(d_mm, 2),
                thread_pitch_mm=pitch,
                screw_spec=f"{lbl_m}×{pitch:.2f}",
            )
        )

    # 2. Active nonzero coupling screws (ports + inter-resonator + cross-couplings)
    frac_per_turn = coupling_pct_per_turn / 100.0
    fallback_ir_d = _resolve_diam(iris_screw_diameters_mm, 0, _resolve_diam(tuning_screw_diameters_mm, 0, 3.0))
    for i in range(n2):
        for j in range(i + 1, n2):
            val = float(m[i, j])
            if abs(val) > 1e-6:
                sgn = 1.0 if val >= 0.0 else -1.0
                if 1 <= i <= n and j == i + 1 and j <= n:
                    d_ir = _resolve_diam(iris_screw_diameters_mm, i - 1, fallback_ir_d)
                else:
                    d_ir = fallback_ir_d
                lbl_m, pitch = metric_screw_pitch_mm(d_ir)
                scale_c = float(np.clip((pitch / 0.50) * ((d_ir / 3.0) ** 1.5), 0.12, 3.0))
                screws.append(
                    ScrewDescriptor(
                        screw_id=f"M_{labels[i]}_{labels[j]}",
                        kind="coupling",
                        row=i,
                        col=j,
                        label=f"M({labels[i]},{labels[j]}) 耦合螺钉 ({lbl_m})",
                        nominal_slope_per_turn=sgn * abs(val) * frac_per_turn * scale_c,
                        screw_diameter_mm=round(d_ir, 2),
                        thread_pitch_mm=pitch,
                        screw_spec=f"{lbl_m}×{pitch:.2f}",
                    )
                )

    return tuple(screws)


def _passband_rl_from_s11(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> float:
    from app.core.band_metrics import passband_mask

    pb = passband_mask(freq_mhz, center_freq_mhz, bandwidth_mhz, edge_omega=1.0)
    if not np.any(pb):
        pb = np.ones(len(freq_mhz), dtype=bool)
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11[pb]), 1e-12))
    return float(-np.max(s11_db))


def _predict_rl_after_delta_m(
    extracted_cm: CouplingMatrix,
    screws: tuple[ScrewDescriptor, ...],
    turns_vec: np.ndarray,
    slopes: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    freq_mhz: np.ndarray,
    unloaded_q: float | None,
    adapted_jacobian: np.ndarray | None = None,
) -> float:
    m_pred = extracted_cm.matrix.copy()
    if adapted_jacobian is not None and adapted_jacobian.shape == (len(screws), len(screws)):
        dm_vec = adapted_jacobian @ turns_vec
    else:
        dm_vec = turns_vec * slopes
    for idx, sc in enumerate(screws):
        dm = float(dm_vec[idx])
        m_pred[sc.row, sc.col] += dm
        if sc.row != sc.col:
            m_pred[sc.col, sc.row] += dm
    cm_pred = CouplingMatrix.from_array(m_pred, extracted_cm.topology)
    sim = simulate_coupling_matrix(
        cm_pred,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=freq_mhz,
        unloaded_q=unloaded_q,
    )
    return _passband_rl_from_s11(sim.freq_mhz, sim.s11, center_freq_mhz, bandwidth_mhz)


def build_cat_initial_jacobian(
    screws: tuple[ScrewDescriptor, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Build initial sparse physical Jacobian J (m x m) and locality interaction mask S (m x m).

    Diagonal entries equal nominal per-turn slopes; off-diagonal coupling-to-adjacent-resonator
    entries capture the realistic ~8% frequency pull induced when pushing a coupling screw.
    """
    m = len(screws)
    jac = np.zeros((m, m), dtype=np.float64)
    mask = np.eye(m, dtype=bool)
    res_by_node: dict[int, int] = {}
    for idx, sc in enumerate(screws):
        jac[idx, idx] = float(sc.nominal_slope_per_turn)
        if sc.kind == "resonator":
            res_by_node[sc.row] = idx
    for idx, sc in enumerate(screws):
        if sc.kind == "coupling":
            for node in (sc.row, sc.col):
                r_idx = res_by_node.get(node)
                if r_idx is not None:
                    mask[r_idx, idx] = True
                    mask[idx, r_idx] = True
                    jac[r_idx, idx] = 0.08 * abs(float(sc.nominal_slope_per_turn))
    return jac, mask


def _estimate_s21_noise_db(s21: np.ndarray) -> float:
    """Estimate complex measurement noise floor (dB) via normalized 2nd-difference MAD."""
    if s21.size < 12:
        return -90.0
    d2 = s21[2:] - 2.0 * s21[1:-1] + s21[:-2]
    # For white complex Gaussian noise with std sigma_n, std(Re(d2)) = sqrt(6) * sigma_n / sqrt(2) = sqrt(3)*sigma_n
    mad = float(np.median(np.abs(d2)))
    if not math.isfinite(mad) or mad <= 1e-10:
        return -100.0
    # Rayleighed median of |CN(0, 6*sigma^2)| is sqrt(6*ln(2)) * sigma ≈ 2.04 * sigma
    sigma_est = mad / 2.04
    return float(20.0 * math.log10(max(sigma_est, 1e-8)))


def diagnose_and_advise_cat_frame(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    ideal_cm: CouplingMatrix,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    step: int = 0,
    strategy: TuningStrategy = "grouped_benefit",
    target_rl_db: float = 20.0,
    screws: tuple[ScrewDescriptor, ...] | None = None,
    adapted_slopes: np.ndarray | None = None,
    port_phase_cache: PortPhaseEstimate | None = None,
    damping: float = 0.85,
    max_turns_per_step: float = 2.5,
    *,
    use_s22: bool = True,
    adapted_jacobian: np.ndarray | None = None,
    current_positions: np.ndarray | None = None,
    min_positions: np.ndarray | None = None,
    max_positions: np.ndarray | None = None,
    stagnation_count: int = 0,
) -> CatFrameDiagnosis:
    """Analyze one VNA sweep frame via CME and compute optimal screw-turn guidance.

    When `port_phase_cache` is provided, pre-de-embeds the VNA frame with the cached
    physical-frequency port reference plane for low-jitter real-time tracking.
    """
    if not (0.1 <= damping <= 1.0):
        raise ValueError("damping must be in [0.1, 1.0].")
    if not (0.1 <= max_turns_per_step <= 10.0):
        raise ValueError("max_turns_per_step must be in [0.1, 10.0].")

    screw_list = screws or build_screw_map(ideal_cm, bandwidth_mhz)
    slopes = (
        np.asarray(adapted_slopes, dtype=np.float64)
        if adapted_slopes is not None
        else np.array([sc.nominal_slope_per_turn for sc in screw_list], dtype=np.float64)
    )
    if slopes.shape != (len(screw_list),):
        raise ValueError("adapted_slopes length must match screws.")

    # Use port phase cache when available to warm-start de-embedding
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    s11_in = np.asarray(s11, dtype=np.complex128)
    s21_in = np.asarray(s21, dtype=np.complex128)
    s22_in = np.asarray(s22, dtype=np.complex128)

    est_noise_db = _estimate_s21_noise_db(s21_in)
    auto_smooth = 5 if (est_noise_db > -45.0 and f_arr.size >= 31) else 0

    if port_phase_cache is not None and stagnation_count == 0:
        if getattr(port_phase_cache, "phase_basis", "u_phys") == "omega":
            from app.core.response import bandpass_to_lowpass_omega

            u_cache = bandpass_to_lowpass_omega(f_arr, float(center_freq_mhz), float(bandwidth_mhz))
        else:
            u_cache = 2.0 * (f_arr - float(center_freq_mhz)) / max(1e-9, float(bandwidth_mhz))
        p1 = port_phase_cache.port1_phase_rad + port_phase_cache.port1_slope_rad_per_omega * u_cache
        p2 = port_phase_cache.port2_phase_rad + port_phase_cache.port2_slope_rad_per_omega * u_cache
        s11_pre = s11_in * np.exp(-2j * p1)
        s21_pre = s21_in * np.exp(-1j * (p1 + p2))
        s22_pre = s22_in * np.exp(-2j * p2)
        cme = extract_coupling_matrix(
            freq_mhz=f_arr,
            s11=s11_pre,
            s21=s21_pre,
            s22=s22_pre,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            order=ideal_cm.order,
            target_topology=ideal_cm.topology,
            target_matrix=ideal_cm,
            remove_port_phase=False,
            fit_loss="uniform",
            smooth_window=auto_smooth,
            use_s22=use_s22,
        )
        # If cache drifted (high RMSE), fall back to full fresh phase estimation
        if cme.complex_rmse > 0.04:
            cme = extract_coupling_matrix(
                freq_mhz=f_arr,
                s11=s11_in,
                s21=s21_in,
                s22=s22_in,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                order=ideal_cm.order,
                target_topology=ideal_cm.topology,
                target_matrix=ideal_cm,
                remove_port_phase=True,
                fit_loss="uniform",
                smooth_window=auto_smooth,
                use_s22=use_s22,
            )
            next_phase_cache = cme.port_phase
        else:
            next_phase_cache = port_phase_cache
    else:
        cme = extract_coupling_matrix(
            freq_mhz=f_arr,
            s11=s11_in,
            s21=s21_in,
            s22=s22_in,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            order=ideal_cm.order,
            target_topology=ideal_cm.topology,
            target_matrix=ideal_cm,
            remove_port_phase=True,
            fit_loss="uniform",
            smooth_window=auto_smooth,
            use_s22=use_s22,
        )
        next_phase_cache = cme.port_phase

    ext_cm = cme.extracted_matrix
    m_ext = ext_cm.matrix
    m_ideal = ideal_cm.matrix
    delta_m = m_ext - m_ideal

    current_rl = _passband_rl_from_s11(f_arr, s11_in, center_freq_mhz, bandwidth_mhz)

    # Compute desired turns per screw: solve J * turns = -delta_vals (coupled Broyden Jacobian if present)
    delta_vals = np.array([float(delta_m[sc.row, sc.col]) for sc in screw_list], dtype=np.float64)
    mat_err_norm = float(np.linalg.norm(delta_vals))
    if stagnation_count > 0:
        eff_damping = max(0.25, damping * (0.65 ** min(stagnation_count, 3)))
    elif auto_smooth > 0:
        # Under noisy measurements, damp gently near convergence to prevent limit-cycle oscillation
        eff_damping = min(damping, 0.72 if mat_err_norm < 0.08 else damping)
    else:
        eff_damping = 0.96 if mat_err_norm < 0.06 else damping

    if (
        adapted_jacobian is not None
        and adapted_jacobian.shape == (len(screw_list), len(screw_list))
    ):
        max_step_vec = np.full(len(screw_list), float(max_turns_per_step), dtype=np.float64)
        coupled_turns = eff_damping * solve_trust_region_lm_step(
            adapted_jacobian,
            delta_vals,
            max_step_vec,
            lam=0.05 if stagnation_count == 0 else 0.20,
            trust_radius=1.0,
        )
        raw_turns = np.clip(coupled_turns, -max_turns_per_step, max_turns_per_step)
    else:
        raw_turns = np.zeros(len(screw_list), dtype=np.float64)
        for idx, sc in enumerate(screw_list):
            dv = float(delta_vals[idx])
            slope = slopes[idx] if abs(slopes[idx]) > 1e-8 else sc.nominal_slope_per_turn
            raw_turns[idx] = np.clip(-eff_damping * dv / slope, -max_turns_per_step, max_turns_per_step)

    # Error summary metrics
    res_indices = [i for i, sc in enumerate(screw_list) if sc.kind == "resonator"]
    cpl_indices = [i for i, sc in enumerate(screw_list) if sc.kind == "coupling"]
    max_freq_err_mhz = (
        max(abs(0.5 * bandwidth_mhz * delta_vals[i]) for i in res_indices) if res_indices else 0.0
    )
    max_cpl_err_pct = (
        max(
            100.0 * abs(delta_vals[i]) / max(abs(float(m_ideal[screw_list[i].row, screw_list[i].col])), 1e-6)
            for i in cpl_indices
        )
        if cpl_indices
        else 0.0
    )

    def _clamp_candidate_turns(vec: np.ndarray) -> np.ndarray:
        if current_positions is None or min_positions is None or max_positions is None:
            return vec
        lo_d = np.asarray(min_positions, dtype=np.float64) - np.asarray(current_positions, dtype=np.float64)
        hi_d = np.asarray(max_positions, dtype=np.float64) - np.asarray(current_positions, dtype=np.float64)
        return np.clip(vec, np.minimum(0.0, lo_d), np.maximum(0.0, hi_d))

    use_jac = (
        adapted_jacobian
        if (adapted_jacobian is not None and adapted_jacobian.shape == (len(screw_list), len(screw_list)))
        else None
    )

    # Candidate group evaluation
    f_eval = f_arr[:: max(1, len(f_arr) // 81)]  # fast 81-pt passband benefit probe
    if strategy == "linear_slope":
        chosen_turns = raw_turns
        selected_group = "linear_all"
        pred_rl = _predict_rl_after_delta_m(
            ext_cm,
            screw_list,
            _clamp_candidate_turns(chosen_turns),
            slopes,
            center_freq_mhz,
            bandwidth_mhz,
            f_eval,
            cme.mean_unloaded_q,
            adapted_jacobian=use_jac,
        )
    elif strategy == "grouped_benefit":
        # Candidate 1: Resonator frequency group only (coarse centering)
        t_res = np.zeros_like(raw_turns)
        t_res[res_indices] = raw_turns[res_indices]
        # Candidate 2: Coupling group only
        t_cpl = np.zeros_like(raw_turns)
        t_cpl[cpl_indices] = raw_turns[cpl_indices]
        # Candidate 3: Joint damped multi-screw group (full Newton/secant step)
        t_joint = raw_turns.copy()
        # Candidate 4: Conservative half-step joint (guards against strong nonlinearity/cross-talk)
        t_half = 0.6 * raw_turns

        candidates = [
            ("resonators_only", t_res),
            ("couplings_only", t_cpl),
            ("joint_damped", t_joint),
            ("joint_conservative", t_half),
        ]
        if stagnation_count >= 1 and len(screw_list) > 0:
            # Escape oscillation/cross-talk deadlock via top-priority single-screw coordinate step
            top_idx = int(np.argmax(np.abs(delta_vals)))
            t_single = np.zeros_like(raw_turns)
            t_single[top_idx] = raw_turns[top_idx]
            candidates.append(("single_screw_escape", t_single))
        best_score = -1e9
        chosen_turns = t_joint
        selected_group = "joint_damped"
        pred_rl = current_rl
        for grp_name, cand_t in candidates:
            eff_cand = _clamp_candidate_turns(cand_t)
            rl_cand = _predict_rl_after_delta_m(
                ext_cm,
                screw_list,
                eff_cand,
                slopes,
                center_freq_mhz,
                bandwidth_mhz,
                f_eval,
                cme.mean_unloaded_q,
                adapted_jacobian=use_jac,
            )
            # Benefit score uses the coupled Jacobian & physically achievable travel-clamped step
            dm_cand = (use_jac @ eff_cand) if use_jac is not None else (eff_cand * slopes)
            rem_err = float(np.linalg.norm(delta_vals + dm_cand))
            score = rl_cand - 2.0 * rem_err
            if score > best_score:
                best_score = score
                chosen_turns = cand_t
                selected_group = grp_name
                pred_rl = rl_cand
    else:
        raise ValueError(f"Unsupported CAT strategy '{strategy}'.")

    # Build prioritized human-readable screw guidance items
    items: list[tuple[float, ScrewGuidanceItem]] = []
    for idx, sc in enumerate(screw_list):
        ideal_v = float(m_ideal[sc.row, sc.col])
        ext_v = float(m_ext[sc.row, sc.col])
        dv = float(delta_vals[idx])
        turns = float(chosen_turns[idx])
        limit_hit: str | None = None
        if current_positions is not None and min_positions is not None and max_positions is not None:
            cur_p = float(current_positions[idx])
            lo_delta = float(min_positions[idx]) - cur_p
            hi_delta = float(max_positions[idx]) - cur_p
            if turns > hi_delta + 1e-5:
                turns = max(0.0, hi_delta)
                limit_hit = "max_depth"
            elif turns < lo_delta - 1e-5:
                turns = min(0.0, lo_delta)
                limit_hit = "min_depth"
        if sc.kind == "resonator":
            df_mhz = -0.5 * bandwidth_mhz * dv
            in_tol = abs(df_mhz) <= max(0.25, 0.004 * bandwidth_mhz)
            err_str = f"{df_mhz:+.2f} MHz"
            mag_score = abs(dv) * 1.2
        else:
            err_pct = 100.0 * dv / max(abs(ideal_v), 1e-6)
            in_tol = abs(err_pct) <= 1.2
            err_str = f"{err_pct:+.2f}%"
            mag_score = abs(dv)

        # Never deadband-freeze fine screw trims while passband RL has not yet reached target_rl_db
        converged_now = current_rl >= target_rl_db and mat_err_norm < 0.08
        direction: Literal["cw", "ccw", "aligned"]
        if (converged_now and in_tol) or abs(turns) < 1e-4:
            direction = "aligned"
            turns = 0.0
        elif turns > 0.0:
            direction = "cw"
        else:
            direction = "ccw"

        rec_mm = round(turns * sc.thread_pitch_mm, 3)
        if direction == "aligned":
            action_txt = f"已对准 ({sc.screw_spec})"
        elif direction == "cw":
            action_txt = f"顺时针旋入 {abs(turns):.2f} 圈 ({abs(rec_mm):.2f} mm, {sc.screw_spec})"
        else:
            action_txt = f"逆时针旋出 {abs(turns):.2f} 圈 ({abs(rec_mm):.2f} mm, {sc.screw_spec})"
        if limit_hit == "max_depth":
            action_txt += " [已达安全旋入上限]"
        elif limit_hit == "min_depth":
            action_txt += " [已达顶盖旋出下限]"

        items.append(
            (
                mag_score,
                ScrewGuidanceItem(
                    screw_id=sc.screw_id,
                    kind=sc.kind,
                    label=sc.label,
                    row=sc.row,
                    col=sc.col,
                    ideal_value=ideal_v,
                    extracted_value=ext_v,
                    delta_value=dv,
                    error_display=err_str,
                    recommended_turns=turns,
                    direction=direction,
                    priority=0,
                    in_tolerance=in_tol,
                    screw_spec=sc.screw_spec,
                    thread_pitch_mm=sc.thread_pitch_mm,
                    recommended_mm=rec_mm,
                    action_text=action_txt,
                    limit_hit=limit_hit,
                ),
            )
        )

    items.sort(key=lambda pair: pair[0], reverse=True)
    ranked_guidance = tuple(
        ScrewGuidanceItem(
            screw_id=it.screw_id,
            kind=it.kind,
            label=it.label,
            row=it.row,
            col=it.col,
            ideal_value=it.ideal_value,
            extracted_value=it.extracted_value,
            delta_value=it.delta_value,
            error_display=it.error_display,
            recommended_turns=it.recommended_turns,
            direction=it.direction,
            priority=rank + 1,
            in_tolerance=it.in_tolerance,
            screw_spec=it.screw_spec,
            thread_pitch_mm=it.thread_pitch_mm,
            recommended_mm=it.recommended_mm,
            action_text=it.action_text,
            limit_hit=it.limit_hit,
        )
        for rank, (_, it) in enumerate(items)
    )

    converged = bool(current_rl >= target_rl_db and mat_err_norm < 0.08)

    return CatFrameDiagnosis(
        step=step,
        strategy=strategy,
        selected_group=selected_group,
        current_passband_rl_db=current_rl,
        predicted_next_rl_db=pred_rl,
        predicted_rl_gain_db=pred_rl - current_rl,
        matrix_error_norm=mat_err_norm,
        max_freq_error_mhz=max_freq_err_mhz,
        max_coupling_error_pct=max_cpl_err_pct,
        converged=converged,
        extracted_matrix=ext_cm,
        cme_result=cme,
        guidance=ranked_guidance,
        port_phase_cache=next_phase_cache,
    )


def update_adapted_slopes(
    prev_slopes: np.ndarray,
    prev_extracted_cm: CouplingMatrix,
    cur_extracted_cm: CouplingMatrix,
    applied_turns: np.ndarray,
    screws: tuple[ScrewDescriptor, ...],
) -> np.ndarray:
    """Online damped secant adaptation of per-screw physical sensitivities."""
    next_slopes = prev_slopes.copy()
    dm_actual = cur_extracted_cm.matrix - prev_extracted_cm.matrix
    for idx, sc in enumerate(screws):
        dt = float(applied_turns[idx])
        if abs(dt) >= 0.08:
            obs_slope = float(dm_actual[sc.row, sc.col]) / dt
            nom = sc.nominal_slope_per_turn
            # Keep adapted slope within physical bounds [0.35x, 2.5x] of nominal & same sign
            if obs_slope * nom > 0.0:
                lo = min(0.35 * nom, 2.5 * nom)
                hi = max(0.35 * nom, 2.5 * nom)
                clamped = float(np.clip(obs_slope, lo, hi))
                next_slopes[idx] = 0.55 * prev_slopes[idx] + 0.45 * clamped
    return next_slopes


def update_cat_broyden_jacobian(
    prev_jac: np.ndarray,
    interaction_mask: np.ndarray,
    prev_extracted_cm: CouplingMatrix,
    cur_extracted_cm: CouplingMatrix,
    applied_turns: np.ndarray,
    screws: tuple[ScrewDescriptor, ...],
) -> np.ndarray:
    """Sparse Broyden update of the multi-screw CAT Jacobian (captures coupling->resonator pull)."""
    m = len(screws)
    if prev_jac.shape != (m, m) or float(np.linalg.norm(applied_turns)) < 0.05:
        return prev_jac.copy()
    dm_actual = cur_extracted_cm.matrix - prev_extracted_cm.matrix
    dy = np.array([float(dm_actual[sc.row, sc.col]) for sc in screws], dtype=np.float64)
    diag_anchor = np.array([float(sc.nominal_slope_per_turn) for sc in screws], dtype=np.float64)
    scales = np.maximum(0.05, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))
    return update_sparse_scaled_broyden(
        prev_jac,
        applied_turns,
        dy,
        scales,
        damping=0.55,
        sparsity_mask=interaction_mask,
        diag_sign_anchor=diag_anchor,
    )
