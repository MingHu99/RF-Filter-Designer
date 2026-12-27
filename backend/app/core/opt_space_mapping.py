"""Aggressive / Output Space Mapping (ASM/OSM) with live CME extraction.

Extracted from ``app.core.opt``. Zero-IO pure-function module with lazy SciPy imports.
Re-exported by ``app.core.opt`` for 100% backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np

from app.core.asm_math import (
    TrustRegionState,
    build_coax_interaction_mask,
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
from app.core.coax_loading import TopDielectricRingSpec
from app.core.matrix import CouplingMatrix
from app.core.opt_calibration import (
    FineEmDesignVector,
    FineEmEvaluation,
    FineEmModelKind,
    build_initial_physical_design,
    compute_open_channel_interdigital_k,
    evaluate_fine_em_surrogate,
)
from app.core.response import simulate_coupling_matrix


# ---------------------------------------------------------------------------
# 4. Aggressive Space Mapping (ASM / OSM) with Live CME Coarse Extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpaceMappingIteration:
    """Record of one fine-EM + CME Space Mapping iteration."""

    iteration: int
    design: FineEmDesignVector
    extracted_matrix: CouplingMatrix
    parameter_error_norm: float
    passband_rl_db: float
    measured_f0_mhz: float
    measured_bw_mhz: float
    s11_db: tuple[float, ...]
    s21_db: tuple[float, ...]


@dataclass(frozen=True)
class SpaceMappingResult:
    """Full Space Mapping closed-loop optimization report."""

    filter_kind: FineEmModelKind
    converged: bool
    iterations_used: int
    target_rl_db: float
    initial_rl_db: float
    final_rl_db: float
    initial_f0_error_pct: float
    initial_bw_error_pct: float
    final_design: FineEmDesignVector
    final_extracted_matrix: CouplingMatrix
    freq_mhz: np.ndarray
    history: tuple[SpaceMappingIteration, ...]
    tolerance_margin_report: dict[str, Any] | None = None


def _design_to_vec(
    d: FineEmDesignVector,
    active_seq_indices: tuple[int, ...] | None = None,
) -> np.ndarray:
    seq_idx = active_seq_indices if active_seq_indices is not None else tuple(range(len(d.coupling_dims_mm)))
    parts = [
        np.asarray(d.resonator_lengths_mm, dtype=np.float64),
        np.asarray([d.coupling_dims_mm[i] for i in seq_idx], dtype=np.float64),
        np.asarray(d.port_dims_mm, dtype=np.float64),
    ]
    if d.cross_dims_mm:
        parts.append(np.asarray(d.cross_dims_mm, dtype=np.float64))
    return np.concatenate(parts)


def _vec_to_design(
    x: np.ndarray,
    template: FineEmDesignVector,
    active_seq_indices: tuple[int, ...] | None = None,
) -> FineEmDesignVector:
    n = template.order
    seq_idx = active_seq_indices if active_seq_indices is not None else tuple(range(n - 1))
    n_seq = len(seq_idx)
    lengths = tuple(float(v) for v in x[:n])
    couplings_list = [0.0] * (n - 1)
    for pos, idx in enumerate(seq_idx):
        couplings_list[idx] = float(x[n + pos])
    ports = (float(x[n + n_seq]), float(x[n + n_seq + 1]))
    n_cross = len(template.cross_pairs)
    cross_start = n + n_seq + 2
    cross_dims = tuple(float(v) for v in x[cross_start : cross_start + n_cross]) if n_cross else ()
    return FineEmDesignVector(
        filter_kind=template.filter_kind,
        order=n,
        resonator_lengths_mm=lengths,
        coupling_dims_mm=tuple(couplings_list),
        port_dims_mm=ports,
        cross_pairs=template.cross_pairs,
        cross_dims_mm=cross_dims,
        cavity_width_mm=template.cavity_width_mm,
        cavity_height_mm=template.cavity_height_mm,
        rod_diameter_mm=template.rod_diameter_mm,
        substrate_er=template.substrate_er,
        substrate_height_mm=template.substrate_height_mm,
        strip_width_mm=template.strip_width_mm,
        channel_mode=template.channel_mode,
        cross_section=template.cross_section,
        cavity_corner_radius_mm=template.cavity_corner_radius_mm,
        post_cross_section=template.post_cross_section,
        post_style=template.post_style,
        top_hat_diameter_mm=template.top_hat_diameter_mm,
        top_hat_thickness_mm=template.top_hat_thickness_mm,
        hollow_bore_diameter_mm=template.hollow_bore_diameter_mm,
        hollow_bore_depth_mm=template.hollow_bore_depth_mm,
        housing_material=template.housing_material,
        resonator_material=template.resonator_material,
        end_wall_clearances_mm=template.end_wall_clearances_mm,
        top_diel=template.top_diel,
    )


def _matrix_to_coarse_vec(
    cm: CouplingMatrix,
    ref_cm: CouplingMatrix,
    cross_pairs: tuple[tuple[int, int], ...] = (),
    active_seq_indices: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Extract coarse feature vector x_c = [M_11..M_NN, |M_seq_active|.., |M_S1|, |M_NL|, |M_cross|...]."""
    n = cm.order
    m = cm.matrix
    m_ref = ref_cm.matrix
    seq_idx = active_seq_indices if active_seq_indices is not None else tuple(range(n - 1))
    diags = [float(m[i, i]) for i in range(1, n + 1)]
    # Preserve reference sign orientation for active inter-resonator, port & cross couplings
    inter = [
        float(m[idx + 1, idx + 2]) * (-1.0 if m_ref[idx + 1, idx + 2] < 0.0 else 1.0)
        for idx in seq_idx
    ]
    p_in = float(m[0, 1]) * (-1.0 if m_ref[0, 1] < 0.0 else 1.0)
    p_out = float(m[n, n + 1]) * (-1.0 if m_ref[n, n + 1] < 0.0 else 1.0)
    cross = [
        float(m[ci, cj]) * (-1.0 if m_ref[ci, cj] < 0.0 else 1.0)
        for ci, cj in cross_pairs
    ]
    return np.asarray([*diags, *inter, p_in, p_out, *cross], dtype=np.float64)


def _initial_jacobian_estimate(
    design: FineEmDesignVector,
    ref_cm: CouplingMatrix,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    active_seq_indices: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Analytical physics-informed initial Jacobian B_0 = d(x_c) / d(x_f) for ASM."""
    n = design.order
    m = ref_cm.matrix
    fbw = bandwidth_mhz / center_freq_mhz
    seq_idx = active_seq_indices if active_seq_indices is not None else tuple(range(n - 1))
    n_seq = len(seq_idx)
    n_cross = len(design.cross_pairs)
    dim = n + n_seq + 2 + n_cross
    b0 = np.zeros((dim, dim), dtype=np.float64)

    # d(M_ii) / d(L_i) ~ +(2 / fbw) / L_i (longer rod/strip -> lower f0 -> higher M_ii)
    for i in range(n):
        l_i = max(0.5, design.resonator_lengths_mm[i])
        b0[i, i] = (2.0 / fbw) / l_i

    # d(|M_{i,i+1}|) / d(c_i) for active sequential couplings + physics off-diagonal frequency loading
    for pos, idx in enumerate(seq_idx):
        col = n + pos
        m_ij = max(0.05, abs(float(m[idx + 1, idx + 2])))
        if design.filter_kind == "coaxial_cavity" and design.channel_mode == "open_channel":
            _, alpha_eff = compute_open_channel_interdigital_k(
                float(design.coupling_dims_mm[idx]),
                channel_width_mm=design.cavity_width_mm,
                cavity_height_mm=design.cavity_height_mm,
                rod_diameter_mm=design.rod_diameter_mm,
                rod_length_mm=float(np.mean(design.resonator_lengths_mm)),
                center_freq_mhz=center_freq_mhz,
                post_cross_section=design.post_cross_section,
                post_style=design.post_style,
                top_hat_diameter_mm=design.top_hat_diameter_mm,
                top_hat_thickness_mm=design.top_hat_thickness_mm,
            )
            b0[col, col] = -alpha_eff * m_ij
            # Wider open-channel pitch lowers mutual loading -> f0 rises -> M_ii decreases
            load_s = -min(1.0, 0.0045 / (max(0.005, fbw) * max(0.5, design.coupling_dims_mm[idx])))
            b0[idx, col] += load_s
            b0[idx + 1, col] += load_s
        elif design.filter_kind == "coaxial_cavity":
            w_i = max(0.5, design.coupling_dims_mm[idx])
            b0[col, col] = 3.0 * m_ij / w_i
            # Wider inductive iris lowers f0 of adjacent cavities -> M_ii increases
            load_w = min(1.5, 0.0088 / (max(0.005, fbw) * w_i))
            b0[idx, col] += load_w
            b0[idx + 1, col] += load_w
        else:
            h_sub = max(0.1, design.substrate_height_mm)
            b0[col, col] = -1.15 * m_ij / h_sub
            # Wider microstrip gap lowers capacitive fringe loading -> f0 rises -> M_ii decreases
            load_g = -min(1.2, 0.0036 / (max(0.005, fbw) * h_sub))
            b0[idx, col] += load_g
            b0[idx + 1, col] += load_g

    # d(|M_p|) / d(h_tap) + end-cavity reactive tap loading
    m_in = max(0.1, abs(float(m[0, 1])))
    m_out = max(0.1, abs(float(m[n, n + 1])))
    p_in_val = max(0.5, design.port_dims_mm[0])
    p_out_val = max(0.5, design.port_dims_mm[1])
    b0[n + n_seq, n + n_seq] = m_in / p_in_val
    b0[n + n_seq + 1, n + n_seq + 1] = m_out / p_out_val
    if design.filter_kind == "coaxial_cavity":
        b0[0, n + n_seq] += min(1.5, 0.0084 / (max(0.005, fbw) * p_in_val))
        b0[n - 1, n + n_seq + 1] += min(1.5, 0.0084 / (max(0.005, fbw) * p_out_val))

    # d(|M_cross|) / d(c_cross) + coupled-resonator loading
    cross_start = n + n_seq + 2
    for idx_c, (ci, cj) in enumerate(design.cross_pairs):
        row = cross_start + idx_c
        m_c = max(0.02, abs(float(m[ci, cj])))
        if design.filter_kind == "coaxial_cavity":
            wc = max(0.5, design.cross_dims_mm[idx_c])
            b0[row, row] = 2.85 * m_c / wc
            load_c = min(1.2, 0.0072 / (max(0.005, fbw) * wc))
            b0[ci - 1, row] += load_c
            b0[cj - 1, row] += load_c
        else:
            h_sub = max(0.1, design.substrate_height_mm)
            b0[row, row] = -1.10 * m_c / h_sub
            load_cg = -min(1.0, 0.0030 / (max(0.005, fbw) * h_sub))
            b0[ci - 1, row] += load_cg
            b0[cj - 1, row] += load_cg
    return b0


def run_space_mapping(
    target_cm: CouplingMatrix,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    filter_kind: FineEmModelKind = "coaxial_cavity",
    target_rl_db: float = 18.5,
    max_iterations: int = 7,
    cavity_width_mm: float = 24.0,
    substrate_er: float = 10.2,
    substrate_height_mm: float = 1.27,
    cavity_height_mm: float | None = None,
    rod_diameter_mm: float | None = None,
    rod_lengths_mm: tuple[float, ...] | None = None,
    iris_widths_mm: tuple[float, ...] | None = None,
    tap_heights_mm: tuple[float, float] | None = None,
    cross_dims_mm: tuple[float, ...] | None = None,
    fine_evaluator: Callable[[FineEmDesignVector], FineEmEvaluation] | None = None,
    channel_mode: Literal["iris_septum", "open_channel"] = "iris_septum",
    post_spacings_mm: tuple[float, ...] | None = None,
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    post_cross_section: Literal["circular", "square"] = "circular",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float = 0.0,
    hollow_bore_diameter_mm: float | None = None,
    hollow_bore_depth_mm: float | None = None,
    housing_material: str = "silver",
    resonator_material: str | None = None,
    end_wall_clearances_mm: tuple[float, float] | None = None,
    enable_margin_barrier: bool = True,
    enable_design_centering: bool = False,
    cnc_tolerance_mm: float = 0.02,
    top_diel: TopDielectricRingSpec | None = None,
) -> SpaceMappingResult:
    """Run Aggressive Space Mapping (ASM) with live Phase 4 CME parameter extraction.

    At each iteration k:
    1. Evaluate fine-EM model (3D surrogate or bridge_em solver) at physical geometry x_f^(k).
    2. Run Phase 4 CME (`extract_coupling_matrix`) on the fine-EM S-parameters to extract
       actual coarse parameters x_c^(k) (automatically removing port phase & finite Q_u!).
    3. Compute residual f^(k) = x_c^(k) - x_c^* and update B_k via Broyden rank-1 update:
         B_k = B_{k-1} + ((f^(k) - f^(k-1) - B_{k-1} h) h^T) / (h^T h)
    4. Take trust-region damped quasi-Newton step h = -B_k^{-1} f^(k).
    """
    if not (2 <= target_cm.order <= 16):
        raise ValueError(f"Space Mapping supports filter orders 2..16, got {target_cm.order}.")
    if not (1 <= max_iterations <= 15):
        raise ValueError(f"max_iterations must be in [1, 15], got {max_iterations}.")

    eff_channel_mode: Literal["iris_septum", "open_channel"] = (
        "open_channel"
        if (channel_mode == "open_channel" or post_spacings_mm is not None)
        else "iris_septum"
    )
    init_design = build_initial_physical_design(
        target_cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        filter_kind=filter_kind,
        cavity_width_mm=cavity_width_mm,
        substrate_er=substrate_er,
        substrate_height_mm=substrate_height_mm,
        cavity_height_mm=cavity_height_mm,
        rod_diameter_mm=rod_diameter_mm,
        rod_lengths_mm=rod_lengths_mm,
        iris_widths_mm=iris_widths_mm,
        tap_heights_mm=tap_heights_mm,
        cross_dims_mm=cross_dims_mm,
        channel_mode=eff_channel_mode,
        post_spacings_mm=post_spacings_mm,
        cross_section=cross_section,
        cavity_corner_radius_mm=cavity_corner_radius_mm,
        post_cross_section=post_cross_section,
        post_style=post_style,
        top_hat_diameter_mm=top_hat_diameter_mm,
        top_hat_thickness_mm=top_hat_thickness_mm,
        hollow_bore_diameter_mm=hollow_bore_diameter_mm,
        hollow_bore_depth_mm=hollow_bore_depth_mm,
        housing_material=housing_material,
        resonator_material=resonator_material,
        end_wall_clearances_mm=end_wall_clearances_mm,
        top_diel=top_diel,
    )
    has_user_geom_overrides = any(
        ov is not None
        for ov in (rod_lengths_mm, iris_widths_mm, tap_heights_mm, cross_dims_mm, post_spacings_mm)
    )
    analytical_nom = (
        build_initial_physical_design(
            target_cm,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            filter_kind=filter_kind,
            cavity_width_mm=cavity_width_mm,
            substrate_er=substrate_er,
            substrate_height_mm=substrate_height_mm,
            cavity_height_mm=cavity_height_mm,
            rod_diameter_mm=rod_diameter_mm,
            channel_mode=eff_channel_mode,
            cross_section=cross_section,
            cavity_corner_radius_mm=cavity_corner_radius_mm,
            post_cross_section=post_cross_section,
            post_style=post_style,
            top_hat_diameter_mm=top_hat_diameter_mm,
            top_hat_thickness_mm=top_hat_thickness_mm,
            hollow_bore_diameter_mm=hollow_bore_diameter_mm,
            hollow_bore_depth_mm=hollow_bore_depth_mm,
            housing_material=housing_material,
            resonator_material=resonator_material,
            end_wall_clearances_mm=end_wall_clearances_mm,
            top_diel=top_diel,
        )
        if has_user_geom_overrides
        else init_design
    )
    # Only anchor the surrogate around analytical_nom when user overrides represent a detuned
    # perturbation of the SAME resonator family (within ±12% of analytical rod length); if a
    # calibrated SIR / top-hat / custom geometry deviates >12%, anchor at init_design so the
    # analytical surrogate does not hallucinate an artificial multi-GHz frequency offset.
    use_analytical_nom = False
    if has_user_geom_overrides and len(init_design.resonator_lengths_mm) == len(
        analytical_nom.resonator_lengths_mm
    ):
        max_rod_rel = max(
            abs(a - b) / max(abs(b), 1e-6)
            for a, b in zip(
                init_design.resonator_lengths_mm,
                analytical_nom.resonator_lengths_mm,
                strict=True,
            )
        )
        use_analytical_nom = max_rod_rel <= 0.12
    surrogate_nom = analytical_nom if use_analytical_nom else init_design
    evaluator = fine_evaluator or (
        lambda d: evaluate_fine_em_surrogate(
            d,
            reference_cm=target_cm,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            num_points=201,
            span_factor=3.0,
            nominal_design=surrogate_nom,
        )
    )
    n = target_cm.order
    active_seq_indices = tuple(
        i for i in range(n - 1) if abs(float(target_cm.matrix[i + 1, i + 2])) > 1e-6
    )
    n_seq = len(active_seq_indices)
    port_start = n + n_seq
    cross_start = port_start + 2
    x_f = _design_to_vec(init_design, active_seq_indices)
    # Physical box bounds around analytical design
    lb = x_f.copy()
    ub = x_f.copy()
    lb[:n] = x_f[:n] * 0.65
    ub[:n] = x_f[:n] * 1.35
    if filter_kind == "coaxial_cavity":
        is_mmw = cavity_width_mm < 5.0 or init_design.cavity_height_mm < 5.0
        rod_clr = 0.12 if is_mmw else 0.5
        iris_floor = 0.25 if is_mmw else 1.5
        tap_floor = 0.08 if is_mmw else 0.5
        tap_top_clr = 0.12 if is_mmw else 0.8
        cross_floor = 0.25 if is_mmw else 1.0
        td_t_sm = (
            float(init_design.top_diel.thickness_mm)
            if (init_design.top_diel is not None and init_design.top_diel.enabled)
            else 0.0
        )
        ub[:n] = np.minimum(init_design.cavity_height_mm - td_t_sm - rod_clr, ub[:n])
        lb[:n] = np.minimum(lb[:n], ub[:n])
        if n_seq > 0:
            if init_design.channel_mode == "open_channel":
                max_post_span = max(
                    init_design.rod_diameter_mm,
                    init_design.top_hat_diameter_mm or init_design.rod_diameter_mm,
                )
                pitch_lo = max_post_span + 0.25
                pitch_hi = max(pitch_lo + 0.5, cavity_width_mm * 2.4)
                lb[n:port_start] = np.maximum(pitch_lo, x_f[n:port_start] * 0.65)
                ub[n:port_start] = np.minimum(pitch_hi, x_f[n:port_start] * 1.45)
            else:
                lb[n:port_start] = np.maximum(iris_floor, x_f[n:port_start] * 0.45)
                ub[n:port_start] = np.minimum(cavity_width_mm * 0.92, x_f[n:port_start] * 1.65)
            lb[n:port_start] = np.minimum(lb[n:port_start], ub[n:port_start])
        lb[port_start:cross_start] = np.maximum(tap_floor, x_f[port_start:cross_start] * 0.4)
        ub[port_start:cross_start] = np.minimum(
            min(
                min(init_design.resonator_lengths_mm) * 0.90,
                max(tap_floor, init_design.cavity_height_mm - tap_top_clr),
            ),
            x_f[port_start:cross_start] * 1.65,
        )
        lb[port_start:cross_start] = np.minimum(lb[port_start:cross_start], ub[port_start:cross_start])
        if init_design.cross_pairs:
            lb[cross_start:] = np.maximum(cross_floor, x_f[cross_start:] * 0.40)
            ub[cross_start:] = np.minimum(cavity_width_mm * 0.88, x_f[cross_start:] * 1.75)
            lb[cross_start:] = np.minimum(lb[cross_start:], ub[cross_start:])
    else:
        if n_seq > 0:
            lb[n:port_start] = np.maximum(0.10, x_f[n:port_start] * 0.30)
            ub[n:port_start] = np.minimum(8.0 * substrate_height_mm, x_f[n:port_start] * 2.2)
        lb[port_start:cross_start] = np.maximum(0.3, x_f[port_start:cross_start] * 0.4)
        ub[port_start:cross_start] = x_f[port_start:cross_start] * 1.8
        if init_design.cross_pairs:
            lb[cross_start:] = np.maximum(0.10, x_f[cross_start:] * 0.30)
            ub[cross_start:] = np.minimum(8.0 * substrate_height_mm, x_f[cross_start:] * 2.2)

    x_c_star = _matrix_to_coarse_vec(target_cm, target_cm, init_design.cross_pairs, active_seq_indices)
    b_mat = _initial_jacobian_estimate(
        init_design, target_cm, center_freq_mhz, bandwidth_mhz, active_seq_indices
    )
    diag_anchor = np.diag(b_mat).copy()
    scales = np.maximum(0.01, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))
    seq_kind = (
        "pitch"
        if (filter_kind == "coaxial_cavity" and eff_channel_mode == "open_channel")
        else ("iris_w" if filter_kind == "coaxial_cavity" else "gap")
    )
    var_kinds: list[str] = (
        ["rod"] * n
        + [seq_kind] * n_seq
        + ["tap", "tap"]
        + ["cross_w"] * len(init_design.cross_pairs)
    )
    var_indices: list[tuple[int, ...]] = (
        [(i,) for i in range(n)]
        + [(idx,) for idx in active_seq_indices]
        + [(0,), (1,)]
        + [(ci - 1, cj - 1) for ci, cj in init_design.cross_pairs]
    )
    var_names: list[str] = (
        [f"res_{i + 1}" for i in range(n)]
        + [f"{seq_kind}_{idx + 1}_{idx + 2}" for idx in active_seq_indices]
        + ["port_1", "port_2"]
        + [f"cross_{ci}_{cj}" for ci, cj in init_design.cross_pairs]
    )
    sparsity_mask = build_coax_interaction_mask(var_kinds, var_indices, n, paired_symmetry=False)
    margin_lo, margin_hi = compute_default_safety_margins(var_kinds, lb, ub)
    tr_state = TrustRegionState(trust_radius=1.0, lam=0.015)

    history: list[SpaceMappingIteration] = []
    prev_x_f: np.ndarray | None = None
    prev_xc: np.ndarray | None = None
    prev_active_target_xc: np.ndarray = x_c_star.copy()
    prev_active_err: float | None = None
    best_x_f: np.ndarray = x_f.copy()
    best_f_res: np.ndarray | None = None
    best_err_norm: float = float("inf")
    best_iter_idx: int = 0
    best_tol_report: dict[str, Any] | None = None
    best_worst_case_rl: float = -999.0
    centering_applied = False
    freq_out: np.ndarray | None = None
    converged = False

    for k in range(max_iterations):
        cur_design = _vec_to_design(x_f, init_design, active_seq_indices)
        em_eval = evaluator(cur_design)
        freq_out = em_eval.freq_mhz

        # Adaptive Phase 4 CME extraction (auto-upgrades to dispersive CME on wideband/dispersive EM)
        cme_res, eff_ext_mat, disp_meta = extract_asm_coupling_matrix_adaptive(
            freq_mhz=em_eval.freq_mhz,
            s11=em_eval.s11,
            s21=em_eval.s21,
            s22=em_eval.s22,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            order=n,
            target_topology=target_cm.topology,
            target_matrix=target_cm,
        )
        eff_ext_cm = CouplingMatrix.from_array(eff_ext_mat, target_cm.topology)
        x_c = _matrix_to_coarse_vec(
            eff_ext_cm, target_cm, init_design.cross_pairs, active_seq_indices
        )
        f_res = x_c - x_c_star
        err_norm = float(np.linalg.norm(f_res))
        f_active = x_c - prev_active_target_xc
        active_err_norm = float(np.linalg.norm(f_active))

        history.append(
            SpaceMappingIteration(
                iteration=k,
                design=cur_design,
                extracted_matrix=eff_ext_cm,
                parameter_error_norm=err_norm,
                passband_rl_db=em_eval.passband_rl_db,
                measured_f0_mhz=em_eval.measured_f0_mhz,
                measured_bw_mhz=em_eval.measured_bw_mhz,
                s11_db=tuple(float(v) for v in em_eval.s11_db),
                s21_db=tuple(float(v) for v in em_eval.s21_db),
            )
        )

        prev_best_rl = history[best_iter_idx].passband_rl_db if k > 0 else -999.0

        # Guard against divergent steps against the active step target BEFORE refreshing B
        step_diverged = (
            prev_active_err is not None
            and active_err_norm > max(1.35 * prev_active_err, prev_active_err + 0.15)
            and em_eval.passband_rl_db <= prev_best_rl + 0.25
        )
        if not step_diverged and prev_x_f is not None and prev_xc is not None:
            # Refresh B with latest secant BEFORE tolerance reporting & design centering
            h_prev = x_f - prev_x_f
            y_diff = x_c - prev_xc
            tr_state, _ = update_trust_region_state(
                tr_state,
                b_mat,
                h_prev,
                prev_xc - prev_active_target_xc,
                f_active,
                lam_min=1e-4,
                lam_max=1.0,
                radius_min=0.30,
                radius_max=1.50,
            )
            if tr_state.stagnation_count >= 2:
                b_mat = _initial_jacobian_estimate(
                    cur_design,
                    target_cm,
                    center_freq_mhz,
                    bandwidth_mhz,
                    active_seq_indices,
                )
                diag_anchor = np.diag(b_mat).copy()
                scales = np.maximum(0.01, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))
                tr_state = TrustRegionState(
                    trust_radius=max(0.45, tr_state.trust_radius),
                    lam=min(0.25, max(0.03, tr_state.lam)),
                    stagnation_count=0,
                )
            else:
                b_mat = update_sparse_scaled_broyden(
                    b_mat,
                    h_prev,
                    y_diff,
                    scales,
                    sparsity_mask=sparsity_mask,
                    damping=0.85,
                    diag_sign_anchor=diag_anchor,
                )

        cur_tol_report = evaluate_tolerance_margin_report(
            cm_extracted=eff_ext_cm,
            B=b_mat,
            var_names=var_names,
            var_kinds=var_kinds,
            var_indices=var_indices,
            freq_mhz=em_eval.freq_mhz,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            cnc_tolerance_mm=cnc_tolerance_mm,
            target_rl_db=target_rl_db,
            unloaded_q=disp_meta["unloaded_q"],
            m_slope=disp_meta["m_slope_matrix"],
            s11_fine_deemb=disp_meta["deembedded_s11"],
            paired_symmetry=False,
            magnitude_oriented_couplings=True,
        )
        yield_promoted = (
            centering_applied
            and em_eval.passband_rl_db >= target_rl_db
            and float(cur_tol_report["worst_case_rl_db"]) > best_worst_case_rl + 0.15
        )
        # Track best physical iterate (highest passband RL, tie-break by lowest matrix error)
        if (
            k == 0
            or yield_promoted
            or em_eval.passband_rl_db > prev_best_rl + 0.15
            or (
                abs(em_eval.passband_rl_db - prev_best_rl) <= 0.15
                and err_norm < best_err_norm
            )
        ):
            best_iter_idx = k
            best_x_f = x_f.copy()
            best_f_res = f_res.copy()
            best_err_norm = err_norm
            best_tol_report = cur_tol_report
            best_worst_case_rl = float(cur_tol_report["worst_case_rl_db"])

        # Convergence gate: RL meets spec AND aligned to either nominal target or active OSM target
        if em_eval.passband_rl_db >= target_rl_db and (
            err_norm < 0.03 or active_err_norm < 0.035 or centering_applied
        ):
            if (
                enable_design_centering
                and (not centering_applied)
                and k < max_iterations - 1
            ):
                max_step_c = np.maximum(0.2, 0.15 * np.abs(x_f))
                dx_center, c_diag = compute_yield_centering_shift(
                    x_cur=x_f,
                    lo=lb,
                    hi=ub,
                    max_steps=max_step_c,
                    cm_extracted=eff_ext_cm,
                    B=b_mat,
                    var_kinds=var_kinds,
                    var_indices=var_indices,
                    freq_mhz=em_eval.freq_mhz,
                    s11_fine_deemb=disp_meta["deembedded_s11"],
                    center_freq_mhz=center_freq_mhz,
                    bandwidth_mhz=bandwidth_mhz,
                    cnc_tolerance_mm=cnc_tolerance_mm,
                    target_rl_db=target_rl_db,
                    unloaded_q=disp_meta["unloaded_q"],
                    m_slope=disp_meta["m_slope_matrix"],
                    paired_symmetry=False,
                    magnitude_oriented_couplings=True,
                    margin_lo=margin_lo if enable_margin_barrier else None,
                    margin_hi=margin_hi if enable_margin_barrier else None,
                )
                if c_diag.get("applied", 0.0) > 0.5:
                    x_centered = np.clip(x_f + dx_center, lb, ub)
                    if float(np.linalg.norm(x_centered - x_f)) > 1e-4:
                        centering_applied = True
                        prev_x_f = None
                        prev_xc = None
                        prev_active_target_xc = x_c_star.copy()
                        prev_active_err = None
                        x_f = x_centered
                        continue
            converged = True
            break

        if centering_applied and history[best_iter_idx].passband_rl_db >= target_rl_db:
            converged = True
            break

        if step_diverged:
            b_mat = _initial_jacobian_estimate(
                history[best_iter_idx].design,
                target_cm,
                center_freq_mhz,
                bandwidth_mhz,
                active_seq_indices,
            )
            diag_anchor = np.diag(b_mat).copy()
            scales = np.maximum(0.01, 1.0 / np.maximum(np.abs(diag_anchor), 1e-3))
            tr_state = TrustRegionState(
                trust_radius=max(0.35, tr_state.trust_radius * 0.55),
                lam=min(1.0, max(0.08, tr_state.lam * 3.0)),
                stagnation_count=0,
            )
            x_base = best_x_f.copy()
            f_base = best_f_res if best_f_res is not None else f_res
            prev_x_f = None
            prev_xc = None
            prev_active_target_xc = x_c_star.copy()
            prev_active_err = best_err_norm
        else:
            x_base = x_f
            f_base = f_res
            prev_x_f = x_f.copy()
            prev_xc = x_c.copy()

        # End-stage Output Space Mapping (OSM) + direct passband |S11| minimax polishing:
        # Uses reference-plane-aligned deembedded_s11 & unloaded_q from adaptive CME.
        next_target_xc = x_c_star
        f_step_target = f_base
        if err_norm <= 0.14 and em_eval.passband_rl_db < target_rl_db and not step_diverged:
            m_osm, osm_diag = compute_osm_target_shift(
                target_cm,
                eff_ext_cm,
                freq_mhz=cme_res.freq_mhz,
                s11_fine_deemb=disp_meta["deembedded_s11"],
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                unloaded_q=disp_meta["unloaded_q"],
                m_slope=disp_meta["m_slope_matrix"],
                target_rl_db=target_rl_db,
            )
            if osm_diag.get("applied", 0.0) > 0.5:
                next_target_xc = _matrix_to_coarse_vec(
                    CouplingMatrix.from_array(m_osm, target_cm.topology),
                    target_cm,
                    init_design.cross_pairs,
                    active_seq_indices,
                )
                f_step_target = x_c - next_target_xc

        prev_active_target_xc = next_target_xc.copy()
        prev_active_err = float(np.linalg.norm(f_step_target))

        # When resonators are severely detuned (e.g. initial passband RL < 3 dB and max
        # |ΔM_ii| > 0.5), weakly-coupled inner irises (|M*| < 0.15) have low observability
        # and tiny Jacobian columns, so a small CME dispersion artifact would otherwise hit
        # max_step and globally throttle every resonator rod update. Gently damp weak-coupling
        # residuals during coarse frequency centering so rods snap to f0 first.
        f_lm_rhs = f_step_target
        if (
            em_eval.passband_rl_db < 5.0
            and n > 0
            and float(np.max(np.abs(f_step_target[:n]))) > 0.25
        ):
            weak_mask = np.abs(x_c_star[n:]) < 0.15
            if np.any(weak_mask):
                f_lm_rhs = f_step_target.copy()
                f_lm_rhs[n:] = np.where(weak_mask, 0.12 * f_lm_rhs[n:], f_lm_rhs[n:])

        # Direction-preserving adaptive trust-region LM step (max 15% base per parameter)
        max_step = np.maximum(0.2, 0.15 * np.abs(x_base))
        if enable_margin_barrier:
            step = solve_margin_barrier_lm_step(
                b_mat,
                f_lm_rhs,
                x_base,
                lb,
                ub,
                max_step,
                margin_lo=margin_lo,
                margin_hi=margin_hi,
                lam=tr_state.lam,
                trust_radius=tr_state.trust_radius,
            )
        else:
            step = solve_trust_region_lm_step(
                b_mat,
                f_lm_rhs,
                max_step,
                lam=tr_state.lam,
                trust_radius=tr_state.trust_radius,
            )
        x_next = np.clip(x_base + step, lb, ub)
        if filter_kind == "coaxial_cavity":
            # Dynamic coupled clamp: keep taps physically anchored on current resonator posts
            x_next[port_start] = min(float(x_next[port_start]), max(float(lb[port_start]), float(x_next[0]) * 0.92))
            x_next[port_start + 1] = min(
                float(x_next[port_start + 1]),
                max(float(lb[port_start + 1]), float(x_next[n - 1]) * 0.92),
            )
        if float(np.linalg.norm(x_next - x_base)) < 1e-5:
            break
        x_f = x_next

    assert freq_out is not None and len(history) >= 1
    first = history[0]
    best = history[best_iter_idx]
    # Compare initial EM -3 dB bandwidth apples-to-apples against ideal target filter's -3 dB BW
    ideal_sim = simulate_coupling_matrix(
        target_cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=freq_out,
    )
    ideal_peak = float(np.max(ideal_sim.s21_db))
    ideal_above = np.where(ideal_sim.s21_db >= ideal_peak - 3.0)[0]
    ideal_bw_3db = (
        float(freq_out[ideal_above[-1]] - freq_out[ideal_above[0]])
        if len(ideal_above) >= 2
        else bandwidth_mhz
    )
    init_f0_err_pct = abs(first.measured_f0_mhz - center_freq_mhz) / center_freq_mhz * 100.0
    init_bw_err_pct = abs(first.measured_bw_mhz - ideal_bw_3db) / max(ideal_bw_3db, 1e-6) * 100.0

    return SpaceMappingResult(
        filter_kind=filter_kind,
        converged=converged,
        iterations_used=len(history),
        target_rl_db=target_rl_db,
        initial_rl_db=first.passband_rl_db,
        final_rl_db=best.passband_rl_db,
        initial_f0_error_pct=init_f0_err_pct,
        initial_bw_error_pct=init_bw_err_pct,
        final_design=best.design,
        final_extracted_matrix=best.extracted_matrix,
        freq_mhz=freq_out,
        history=tuple(history),
        tolerance_margin_report=best_tol_report,
    )
