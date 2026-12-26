"""Phase 5 Optimization, Calibration & Space Mapping Engine (OSM/ASM) — strictly Zero-IO.

Provides:
1. Generic bounded Minimax / Levenberg-Marquardt optimizer (`optimize_minimax_lm`).
2. Physical Dimension <-> EM Parameter Calibration Wizard:
   - Single-cavity resonant frequency f0(h) & unloaded Q_u
   - External port coupling Q_e(tap_pos)
   - Inter-resonator coupling k_ij(iris_or_gap)
   Monotonic curve fitting (PCHIP / monotone polynomial) + exact inverse lookup.
3. Dispersive 3D-Physics Fine-EM Surrogate (`evaluate_fine_em_surrogate`):
   Models realistic full-wave parasitics (post-lid fringing capacitance, iris wall
   thickness phase loading, dispersion, cross-coupling leakage, finite metal Q_u)
   for both coaxial combline cavity and microstrip hairpin/coupled-line filters so
   OSM/ASM closed-loop workflows can be verified end-to-end offline.
4. Aggressive / Output Space Mapping (`run_space_mapping`):
   Uses Phase 4 CME (`extract_coupling_matrix`) as the coarse-model parameter
   extractor on each fine-EM evaluation and updates physical dimensions via
   damped Broyden rank-1 Jacobian iteration, converging S11 < -20 dB in 3-6 steps.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


def PchipInterpolator(*args: Any, **kwargs: Any) -> Any:
    from scipy.interpolate import PchipInterpolator as _PchipInterpolator

    return _PchipInterpolator(*args, **kwargs)


def least_squares(*args: Any, **kwargs: Any) -> Any:
    from scipy.optimize import least_squares as _least_squares

    return _least_squares(*args, **kwargs)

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
from app.core.dimension import (
    CONDUCTIVITY_S_PER_M,
    _effective_coaxial_inner_mm,
    dimension_coaxial_cavity,
    dimension_microstrip_coupled_line,
    effective_square_cavity_bore_mm,
    simulate_single_resonator_unit,
    solve_coaxial_rod_length_mm,
)
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix

FineEmModelKind = Literal["coaxial_cavity", "microstrip_hairpin"]


# ---------------------------------------------------------------------------
# 1. Generic Bounded Minimax / Levenberg-Marquardt Optimizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinimaxLmResult:
    """Result of bounded Minimax or Levenberg-Marquardt optimization."""

    x_opt: np.ndarray
    cost: float
    max_abs_residual: float
    nfev: int
    converged: bool
    message: str


def optimize_minimax_lm(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lower_bounds: np.ndarray | None = None,
    upper_bounds: np.ndarray | None = None,
    mode: Literal["lm", "minimax"] = "lm",
    max_nfev: int = 200,
    tol: float = 1e-8,
) -> MinimaxLmResult:
    """Generic bounded least-squares (TRF/LM) or smooth-p-norm Minimax optimizer.

    In `minimax` mode, progressively sharpens an Lp-norm homotopy (p = 2 -> 6 -> 16)
    around the residual vector to minimize max_i |r_i(x)| while staying differentiable.
    """
    x_init = np.asarray(x0, dtype=np.float64)
    if x_init.ndim != 1 or not np.all(np.isfinite(x_init)):
        raise ValueError("x0 must be a finite 1D array.")
    n = len(x_init)

    lb = np.full(n, -np.inf, dtype=np.float64) if lower_bounds is None else np.asarray(lower_bounds, dtype=np.float64)
    ub = np.full(n, np.inf, dtype=np.float64) if upper_bounds is None else np.asarray(upper_bounds, dtype=np.float64)
    if lb.shape != (n,) or ub.shape != (n,) or np.any(lb >= ub):
        raise ValueError("Bounds must match x0 shape and satisfy lower_bounds < upper_bounds.")

    x_cur = np.clip(x_init, lb, ub)
    r_init = np.asarray(residual_fn(x_cur), dtype=np.float64)
    if r_init.ndim != 1 or r_init.size == 0 or not np.all(np.isfinite(r_init)):
        raise ValueError("residual_fn must return a non-empty finite 1D residual vector.")

    total_nfev = 0
    last_msg = ""
    success = False

    if mode == "lm":
        res = least_squares(
            residual_fn,
            x_cur,
            bounds=(lb, ub),
            method="trf",
            ftol=tol,
            xtol=tol,
            gtol=tol,
            max_nfev=max_nfev,
        )
        x_cur = res.x
        total_nfev = int(res.nfev)
        last_msg = str(res.message)
        success = bool(res.success)
    elif mode == "minimax":
        # Homotopy Lp minimax with fixed per-stage normalization s0 so gradient is exact d(||r||_p^p)/dx
        stages = (2.0, 6.0, 16.0, 32.0)
        per_stage = max(25, max_nfev // len(stages))
        for p_exp in stages:
            half_p = 0.5 * p_exp
            r_stage = np.asarray(residual_fn(x_cur), dtype=np.float64)
            s0 = max(float(np.max(np.abs(r_stage))), 1e-12)

            def _lp_res(x: np.ndarray, hp: float = half_p, scale0: float = s0) -> np.ndarray:
                r = np.asarray(residual_fn(x), dtype=np.float64)
                rn = r / scale0
                return np.sign(rn) * (np.abs(rn) ** hp) * scale0

            res = least_squares(
                _lp_res,
                x_cur,
                bounds=(lb, ub),
                method="trf",
                ftol=tol,
                xtol=tol,
                gtol=tol,
                max_nfev=per_stage,
            )
            x_cur = res.x
            total_nfev += int(res.nfev)
            last_msg = str(res.message)
            success = bool(res.success)
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'lm' or 'minimax'.")

    final_r = np.asarray(residual_fn(x_cur), dtype=np.float64)
    return MinimaxLmResult(
        x_opt=x_cur,
        cost=float(0.5 * np.dot(final_r, final_r)),
        max_abs_residual=float(np.max(np.abs(final_r))) if len(final_r) else 0.0,
        nfev=total_nfev,
        converged=success,
        message=last_msg,
    )


# ---------------------------------------------------------------------------
# 2. Monotonic Calibration Curves (Dimension <-> EM Parameter Wizard)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationCurve:
    """Strictly monotonic physical-dimension <-> EM-parameter lookup curve."""

    name: str
    dim_unit: str
    param_unit: str
    dims: tuple[float, ...]
    params: tuple[float, ...]
    increasing: bool


@dataclass(frozen=True)
class CalibrationWizardResult:
    """Complete single-cavity, port-Qe, and dual-cavity coupling calibration kit."""

    filter_kind: FineEmModelKind
    center_freq_mhz: float
    bandwidth_mhz: float
    single_cavity_curve: CalibrationCurve  # rod_length/strip_length (mm) -> f0 (MHz)
    port_qe_curve: CalibrationCurve        # tap_height/end_gap (mm) -> Q_e
    coupling_k_curve: CalibrationCurve     # iris_width/gap (mm) -> k_ij
    initial_dimensions: dict[str, Any]
    estimated_qu: float
    iris_thickness_mm: float = 3.0
    iris_coupling_screw_depth_mm: float = 0.0
    cross_coupling_style: str = "capacitive_probe"
    channel_mode: Literal["iris_septum", "open_channel"] = "iris_septum"
    cross_coupling_k_curve: CalibrationCurve | None = None


def compute_open_channel_interdigital_k(
    spacing_mm: float,
    *,
    channel_width_mm: float,
    cavity_height_mm: float,
    rod_diameter_mm: float,
    rod_length_mm: float,
    center_freq_mhz: float,
    post_cross_section: Literal["circular", "square"] = "square",
    post_style: str = "stepped_sir",
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float = 0.0,
) -> tuple[float, float]:
    """Closed-form two-mode evanescent waveguide coupling k(s) & effective decay alpha_eff (1/mm).

    Models adjacent alternating upright/inverted interdigital posts inside a single continuous
    wall-less rectangular channel (width b, height H) below TE10 cutoff:
      k(s) = C10 * Phi_z(L/H) * exp(-alpha10 * (s - a_eff))
           + C11 * (a_hat / b) * exp(-alpha11 * (s - a_hat))
    Calibrated against 3D Maxwell curl-curl eigenmodes (C10=0.5713, C11=0.3292, w_SIR=0.1190).
    Returns (k_val, alpha_eff_per_mm).
    """
    b = max(0.8, float(channel_width_mm))
    h = max(0.6, float(cavity_height_mm))
    k0 = 2.0 * math.pi * max(1.0, float(center_freq_mhz)) / 299_792.458
    alpha10 = math.sqrt(max((0.15 * math.pi / b) ** 2, (math.pi / b) ** 2 - k0 * k0))
    alpha11 = math.sqrt(max(alpha10 * alpha10, (math.pi / b) ** 2 + (math.pi / h) ** 2 - k0 * k0))

    eq_scale = 1.0 if (post_cross_section == "square" or post_style == "t_shaped_sir") else 0.88622692545
    a1 = max(0.15, float(rod_diameter_mm) * eq_scale)
    a_hat = max(a1, float(top_hat_diameter_mm) * eq_scale) if top_hat_diameter_mm is not None else a1
    rod_l = max(0.25, float(rod_length_mm))
    hat_h = max(0.0, min(rod_l, float(top_hat_thickness_mm)))
    # t_shaped_sir flares perpendicular to channel across Y (dy = a_hat) with uniform X-span dx = a1 (zero X-overhang!)
    y_hat_factor = a_hat
    a_x_head = a1 if post_style == "t_shaped_sir" else a_hat
    a_eff = a1 + (0.0650 if post_style == "t_shaped_sir" else 0.1190) * (hat_h / rod_l) * (a_hat - a1)
    phi_z = math.sin(0.5 * math.pi * min(rod_l / h, 0.95))

    s = float(spacing_mm)
    k10 = 0.5713 * phi_z * math.exp(-alpha10 * (s - a_eff))
    k11 = 0.3292 * (y_hat_factor / b) * math.exp(-alpha11 * (s - a_x_head))
    k_tot = max(1e-7, k10 + k11)
    alpha_eff = (alpha10 * k10 + alpha11 * k11) / k_tot
    return k_tot, alpha_eff


def fit_monotonic_calibration(
    name: str,
    dims: np.ndarray,
    params: np.ndarray,
    dim_unit: str = "mm",
    param_unit: str = "",
) -> CalibrationCurve:
    """Validate and store a strictly monotonic calibration sweep."""
    d = np.asarray(dims, dtype=np.float64)
    p = np.asarray(params, dtype=np.float64)
    if d.ndim != 1 or p.shape != d.shape or len(d) < 3:
        raise ValueError(f"Calibration '{name}' requires matching 1D arrays of length >= 3.")
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(p))):
        raise ValueError(f"Calibration '{name}' values must be finite.")
    order = np.argsort(d)
    d = d[order]
    p = p[order]
    if not np.all(np.diff(d) > 0.0):
        raise ValueError(f"Calibration '{name}' dimensions must be strictly distinct.")

    dp = np.diff(p)
    if np.all(dp > 0.0):
        inc = True
    elif np.all(dp < 0.0):
        inc = False
    else:
        raise ValueError(f"Calibration '{name}' parameter values must be strictly monotonic.")

    return CalibrationCurve(
        name=name,
        dim_unit=dim_unit,
        param_unit=param_unit,
        dims=tuple(float(v) for v in d),
        params=tuple(float(v) for v in p),
        increasing=inc,
    )


def evaluate_calibration(curve: CalibrationCurve, dim_val: float) -> float:
    """Evaluate forward mapping dim -> EM parameter using shape-preserving PCHIP."""
    interp = PchipInterpolator(np.asarray(curve.dims), np.asarray(curve.params), extrapolate=True)
    return float(interp(dim_val))


def invert_calibration(curve: CalibrationCurve, target_param: float) -> float:
    """Invert strictly monotonic calibration curve EM parameter -> physical dimension."""
    d = np.asarray(curve.dims, dtype=np.float64)
    p = np.asarray(curve.params, dtype=np.float64)
    if not curve.increasing:
        p = p[::-1]
        d = d[::-1]
    interp = PchipInterpolator(p, d, extrapolate=True)
    val = float(interp(target_param))
    # Soft clamp slightly outside sweep bounds to keep physical dimensions reasonable
    d_lo = float(np.min(d)) * 0.7
    d_hi = float(np.max(d)) * 1.35
    return float(np.clip(val, d_lo, d_hi))


# ---------------------------------------------------------------------------
# 3. Dispersive 3D-Physics Fine-EM Surrogate (Coaxial Cavity & Microstrip)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FineEmDesignVector:
    """Physical geometry vector x_f for Space Mapping optimization."""

    filter_kind: FineEmModelKind
    order: int
    # Resonator tuning lengths (mm): rod_lengths_mm (coaxial) or strip_lengths_mm (microstrip)
    resonator_lengths_mm: tuple[float, ...]
    # Inter-resonator coupling dimensions (mm): iris_widths_mm (coaxial) or gaps_mm (microstrip)
    coupling_dims_mm: tuple[float, ...]
    # Input/output port coupling dims (mm): tap_heights_mm (coaxial) or end_gaps_mm (microstrip)
    port_dims_mm: tuple[float, float]
    # Optional explicit non-adjacent cross-coupling pairs (1-based resonator indices) & dims (mm)
    cross_pairs: tuple[tuple[int, int], ...] = ()
    cross_dims_mm: tuple[float, ...] = ()
    # Fixed geometric metadata for 3D CAD & surrogate physics
    cavity_width_mm: float = 24.0
    cavity_height_mm: float = 28.0
    rod_diameter_mm: float = 6.68
    substrate_er: float = 10.2
    substrate_height_mm: float = 1.27
    strip_width_mm: float = 1.18
    channel_mode: Literal["iris_septum", "open_channel"] = "iris_septum"
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: float = 0.0
    post_cross_section: Literal["circular", "square"] = "circular"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_hat_diameter_mm: float | None = None
    top_hat_thickness_mm: float = 0.0
    hollow_bore_diameter_mm: float | None = None
    hollow_bore_depth_mm: float | None = None
    housing_material: str = "silver"
    resonator_material: str | None = None
    end_wall_clearances_mm: tuple[float, float] | None = None
    top_diel: TopDielectricRingSpec | None = None


def is_box_grid_matrix(cm: CouplingMatrix) -> bool:
    """Return True when an even-order N>=4 matrix matches a 2x(N/2) box / extended-box
    planar grid (no diagonal couplings; at least one sequential M[2k, 2k+1] is zero, or
    topology is explicitly 'box'/'extended_box').
    """
    n = cm.order
    if n < 4 or n % 2 != 0:
        return False
    m = cm.matrix
    tol = 1e-6
    has_zero_even_odd = any(abs(float(m[2 * k, 2 * k + 1])) <= tol for k in range(1, n // 2))
    if not has_zero_even_odd and cm.topology not in ("box", "extended_box"):
        return False
    # Allowed orthogonal 2x(N/2) grid edges (1-based resonator indices):
    # - Vertical rungs: (2c+1, 2c+2) for c = 0 .. n//2 - 1
    # - Back rail:      (2c+1, 2c+3) for c = 0 .. n//2 - 2
    # - Front rail:     (2c+2, 2c+4) for c = 0 .. n//2 - 2
    allowed: set[tuple[int, int]] = set()
    for c in range(n // 2):
        top = 2 * c + 1
        bot = 2 * c + 2
        allowed.add((top, bot))
        if c + 1 < n // 2:
            allowed.add((top, top + 2))
            allowed.add((bot, bot + 2))
    has_rail = False
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if abs(float(m[i, j])) > tol:
                if (i, j) not in allowed:
                    return False
                if j == i + 2:
                    has_rail = True
    return has_rail


def is_cul_de_sac_matrix(cm: CouplingMatrix) -> bool:
    """Return True when an even-order N>=4 matrix matches a staggered 3-row Cul-de-Sac topology."""
    n = cm.order
    if n < 4 or n % 2 != 0:
        return False
    if is_box_grid_matrix(cm):
        return False
    m = cm.matrix
    tol = 1e-6
    mid = n // 2
    # 1-based quartet: c_l = mid - 1, p_t = mid, p_b = mid + 1, c_r = mid + 2
    c_l, p_t, p_b, c_r = mid - 1, mid, mid + 1, mid + 2
    if abs(float(m[p_t, p_b])) > tol:
        return False
    allowed: set[tuple[int, int]] = {
        (c_l, p_t),
        (c_l, p_b),
        (c_l, c_r),
        (p_t, c_r),
        (p_b, c_r),
    }
    for k in range(1, c_l):
        allowed.add((k, k + 1))
    for k in range(c_r, n):
        allowed.add((k, k + 1))
    active: set[tuple[int, int]] = set()
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if abs(float(m[i, j])) > tol:
                if (i, j) not in allowed:
                    return False
                active.add((i, j))
    return (c_l, p_b) in active or (p_t, c_r) in active


def _validate_em_realizable_matrix(cm: CouplingMatrix) -> tuple[tuple[int, int], ...]:
    """Validate that cm has single I/O end-port attachments and a connected resonator graph.

    Supports both sequential-backbone topologies (Inline, Folded, CQ, CT) and
    non-backbone planar/sparse topologies (Box, Extended Box, Cul-de-Sac, Custom).
    Returns sorted active non-adjacent coupling pairs (1-based resonator indices).
    """
    n = cm.order
    m = cm.matrix
    tol = 1e-6
    if abs(float(m[0, 1])) <= tol or abs(float(m[n, n + 1])) <= tol:
        raise ValueError(
            "Physical EM design requires non-zero input M[S,1] and output M[N,L] port couplings."
        )
    if abs(float(m[0, 0])) > tol or abs(float(m[n + 1, n + 1])) > tol or abs(float(m[0, n + 1])) > tol:
        raise ValueError(
            "Physical EM design does not support port self-couplings or direct Source-Load coupling M[S,L]."
        )
    for k in range(2, n + 1):
        if abs(float(m[0, k])) > tol:
            raise ValueError(
                f"Unsupported multi-port input coupling M[S,{k}]={m[0, k]:.4f}; only single-tap M[S,1] is supported."
            )
    for k in range(1, n):
        if abs(float(m[k, n + 1])) > tol:
            raise ValueError(
                f"Unsupported multi-port output coupling M[{k},L]={m[k, n + 1]:.4f}; only single-tap M[N,L] is supported."
            )

    # Verify full resonator graph connectivity (BFS from R1 across all non-zero M[u, v])
    visited = {1}
    stack = [1]
    while stack:
        u = stack.pop()
        for v in range(1, n + 1):
            if v != u and v not in visited and abs(float(m[u, v])) > tol:
                visited.add(v)
                stack.append(v)
    if len(visited) != n:
        missing = sorted(set(range(1, n + 1)) - visited)
        raise ValueError(
            f"Disconnected resonator coupling graph (unreachable resonator(s): {missing}); "
            "physical EM design requires all resonators R1..RN to be connected."
        )

    cross_pairs: list[tuple[int, int]] = []
    for i in range(1, n + 1):
        for j in range(i + 2, n + 1):
            if abs(float(m[i, j])) > tol:
                cross_pairs.append((i, j))
    return tuple(cross_pairs)


@dataclass(frozen=True)
class FineEmEvaluation:
    """Output of a single fine-EM (or surrogate full-wave) evaluation."""

    freq_mhz: np.ndarray
    s11: np.ndarray
    s21: np.ndarray
    s22: np.ndarray
    s11_db: np.ndarray
    s21_db: np.ndarray
    passband_rl_db: float
    min_stopband_rej_db: float
    measured_f0_mhz: float
    measured_bw_mhz: float
    effective_matrix: CouplingMatrix
    unloaded_q: float


def build_initial_physical_design(
    cm: CouplingMatrix,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    filter_kind: FineEmModelKind = "coaxial_cavity",
    cavity_width_mm: float = 24.0,
    substrate_er: float = 10.2,
    substrate_height_mm: float = 1.27,
    cavity_height_mm: float | None = None,
    rod_diameter_mm: float | None = None,
    rod_lengths_mm: tuple[float, ...] | None = None,
    iris_widths_mm: tuple[float, ...] | None = None,
    tap_heights_mm: tuple[float, float] | None = None,
    cross_dims_mm: tuple[float, ...] | None = None,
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
    top_diel: TopDielectricRingSpec | None = None,
) -> FineEmDesignVector:
    """Synthesize analytical initial 3D physical dimensions from a coupling matrix."""
    cross_pairs = _validate_em_realizable_matrix(cm)
    is_box_grid = is_box_grid_matrix(cm)
    is_cul_de_sac = is_cul_de_sac_matrix(cm)
    n = cm.order
    m = cm.matrix
    fbw = bandwidth_mhz / center_freq_mhz
    has_missing_seq = any(abs(float(m[i, i + 1])) <= 1e-6 for i in range(1, n))
    eff_channel_mode: Literal["iris_septum", "open_channel"] = (
        "open_channel"
        if (channel_mode == "open_channel" or post_spacings_mm is not None)
        else "iris_septum"
    )
    if eff_channel_mode == "open_channel" and has_missing_seq:
        eff_channel_mode = "iris_septum"

    if filter_kind == "coaxial_cavity":
        coax = dimension_coaxial_cavity(
            cm,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            outer_diameter_mm=cavity_width_mm,
            inner_diameter_mm=rod_diameter_mm,
        )
        l0 = coax.rod_length_mm
        eff_rod_dia = rod_diameter_mm if rod_diameter_mm is not None else coax.inner_diameter_mm
        eff_post_xs: Literal["circular", "square"] = (
            "square" if post_style == "t_shaped_sir" else post_cross_section
        )
        eff_outer_mm = effective_square_cavity_bore_mm(
            cavity_width_mm, cross_section, cavity_corner_radius_mm
        )
        default_cav_h = (
            float(cavity_height_mm)
            if cavity_height_mm is not None
            else max(coax.cavity_height_mm, coax.rod_length_mm + min(3.5, max(0.45, 0.5 * coax.rod_length_mm)))
        )
        has_top_diel = bool(
            top_diel is not None
            and top_diel.enabled
            and post_style == "straight_rod"
            and eff_post_xs == "circular"
        )
        td_spec_eff = top_diel if has_top_diel else None
        # Self-coupling M_ii shifts cavity resonance by df = -(BW/2)*M_ii => dl/l0 ~ -df/f0
        if rod_lengths_mm is not None:
            if len(rod_lengths_mm) != n or any(not math.isfinite(v) or v <= 0.2 for v in rod_lengths_mm):
                raise ValueError(f"rod_lengths_mm must have length {n} with values > 0.2 mm.")
            rod_lengths = tuple(float(v) for v in rod_lengths_mm)
            l0 = float(np.mean(rod_lengths))
        else:
            if (
                post_style != "straight_rod"
                or eff_post_xs == "square"
                or cross_section == "circular"
                or cavity_corner_radius_mm > 1e-4
                or cavity_height_mm is not None
                or has_top_diel
            ):
                try:
                    l0 = solve_coaxial_rod_length_mm(
                        center_freq_mhz,
                        outer_diameter_mm=eff_outer_mm,
                        inner_diameter_mm=eff_rod_dia,
                        cavity_height_mm=default_cav_h,
                        post_cross_section=eff_post_xs,
                        post_style=post_style,
                        top_hat_diameter_mm=top_hat_diameter_mm,
                        top_hat_thickness_mm=(
                            float(top_hat_thickness_mm)
                            if (top_hat_thickness_mm is not None and float(top_hat_thickness_mm) > 0.0)
                            else 3.0
                        ),
                        hollow_bore_diameter_mm=hollow_bore_diameter_mm if post_style == "hollow_post" else None,
                        hollow_bore_depth_mm=hollow_bore_depth_mm if post_style == "hollow_post" else None,
                        tuning_screw_depth_mm=0.0,
                        top_diel=td_spec_eff,
                        cavity_width_mm=cavity_width_mm,
                    )
                except ValueError:
                    pass
            rod_lengths = tuple(
                float(l0 * (1.0 + 0.5 * fbw * float(m[i, i]))) for i in range(1, n + 1)
            )
        td_t_eff = float(td_spec_eff.thickness_mm) if td_spec_eff is not None else 0.0
        min_air_clr = 0.08 if cavity_width_mm < 5.0 else 0.12
        eff_cav_h = (
            float(cavity_height_mm)
            if cavity_height_mm is not None
            else max(default_cav_h, max(rod_lengths) + td_t_eff + (0.25 if cavity_width_mm < 5.0 else 0.8))
        )
        if eff_cav_h <= max(rod_lengths) + td_t_eff + min_air_clr:
            raise ValueError(
                f"cavity_height_mm ({eff_cav_h:.2f}) must exceed max rod length + top dielectric "
                f"({max(rod_lengths) + td_t_eff:.2f}) by > {min_air_clr:.2f} mm."
            )
        eff_hat_d = (
            float(top_hat_diameter_mm)
            if top_hat_diameter_mm is not None and post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir")
            else None
        )
        eff_hat_h = float(top_hat_thickness_mm) if eff_hat_d is not None else 0.0
        min_iris_mm = min(1.5, max(0.30, cavity_width_mm * 0.16))
        if eff_channel_mode == "open_channel":
            max_post_span = (
                max(eff_rod_dia, eff_hat_d or eff_rod_dia)
                if post_style in ("top_hat_disk", "stepped_sir")
                else eff_rod_dia
            )
            s_min = max_post_span + 0.25
            s_max = max(s_min + 0.5, 2.4 * cavity_width_mm)
            raw_spacings = post_spacings_mm if post_spacings_mm is not None else iris_widths_mm
            if raw_spacings is not None:
                if len(raw_spacings) != n - 1 or any(not math.isfinite(v) or v <= 0.2 for v in raw_spacings):
                    raise ValueError(f"post_spacings_mm must have length {n - 1} with values > 0.2 mm.")
                iris_widths = [float(np.clip(v, s_min, s_max)) for v in raw_spacings]
            else:
                s_grid = np.linspace(s_min, s_max, 81)
                k_grid = np.array(
                    [
                        compute_open_channel_interdigital_k(
                            float(sv),
                            channel_width_mm=cavity_width_mm,
                            cavity_height_mm=eff_cav_h,
                            rod_diameter_mm=eff_rod_dia,
                            rod_length_mm=l0,
                            center_freq_mhz=center_freq_mhz,
                            post_cross_section=post_cross_section,
                            post_style=post_style,
                            top_hat_diameter_mm=eff_hat_d,
                            top_hat_thickness_mm=eff_hat_h,
                        )[0]
                        for sv in s_grid
                    ],
                    dtype=np.float64,
                )
                k_curve_tmp = fit_monotonic_calibration("open_channel_k", s_grid, k_grid, "mm", "k")
                iris_widths = [
                    float(
                        np.clip(
                            invert_calibration(k_curve_tmp, max(1e-4, abs(float(m[i, i + 1])) * fbw)),
                            s_min,
                            s_max,
                        )
                    )
                    for i in range(1, n)
                ]
        elif iris_widths_mm is not None:
            if len(iris_widths_mm) != n - 1:
                raise ValueError(f"iris_widths_mm must have length {n - 1}.")
            iris_widths = []
            for i in range(1, n):
                v = float(iris_widths_mm[i - 1])
                if abs(float(m[i, i + 1])) <= 1e-6:
                    if not math.isfinite(v) or v < 0.0:
                        raise ValueError(f"iris_widths_mm[{i - 1}] must be finite and >= 0 for inactive wall M[{i},{i + 1}]=0.")
                    iris_widths.append(0.0)
                else:
                    if not math.isfinite(v) or v <= 0.2:
                        raise ValueError("iris_widths_mm must have finite values > 0.2 mm for active couplings.")
                    iris_widths.append(float(np.clip(v, min_iris_mm, cavity_width_mm * 0.88)))
        else:
            iris_widths = []
            for i in range(1, n):
                if abs(float(m[i, i + 1])) <= 1e-6:
                    iris_widths.append(0.0)
                    continue
                k_ij = max(0.002, abs(float(m[i, i + 1])) * fbw)
                w_mm = cavity_width_mm * ((k_ij / 0.14) ** (1.0 / 3.0))
                iris_widths.append(float(np.clip(w_mm, min_iris_mm, cavity_width_mm * 0.85)))
        max_cross_iris_mm = cavity_width_mm * (0.85 if (is_box_grid or is_cul_de_sac) else 0.82)
        if cross_dims_mm is not None and cross_pairs:
            if len(cross_dims_mm) != len(cross_pairs) or any(not math.isfinite(v) or v <= 0.2 for v in cross_dims_mm):
                raise ValueError(f"cross_dims_mm must have length {len(cross_pairs)} with values > 0.2 mm.")
            cross_dims = [float(np.clip(v, min_iris_mm, max_cross_iris_mm)) for v in cross_dims_mm]
        else:
            cross_dims = []
            for ci, cj in cross_pairs:
                k_c = max(0.001, abs(float(m[ci, cj])) * fbw)
                wc_mm = cavity_width_mm * ((k_c / 0.14) ** (1.0 / 3.0))
                cross_dims.append(float(np.clip(wc_mm, min_iris_mm, max_cross_iris_mm)))
        min_tap_mm = min(0.5, max(0.10, min(rod_lengths) * 0.12))
        if tap_heights_mm is not None:
            if len(tap_heights_mm) != 2 or any(not math.isfinite(v) or v <= 0.08 for v in tap_heights_mm):
                raise ValueError("tap_heights_mm must contain two finite values > 0.08 mm.")
            max_tap = max(min_tap_mm, min(min(rod_lengths) * 0.92, eff_cav_h - 0.15))
            h_in = float(np.clip(tap_heights_mm[0], min_tap_mm, max_tap))
            h_out = float(np.clip(tap_heights_mm[1], min_tap_mm, max_tap))
        else:
            # Combline direct-tap Qe formula matching dimension.py:
            # Q_e = (Z0_port / (2*Z0_tem)) * F(theta0) / sin^2(beta * h_tap)
            beta_mm = 2.0 * math.pi * center_freq_mhz / 299_792.458
            theta0 = min(1.52, max(0.35, beta_mm * l0))
            f_theta = theta0 + 0.5 * math.sin(2.0 * theta0)
            eff_inner_d = _effective_coaxial_inner_mm(eff_rod_dia, eff_outer_mm, eff_post_xs)
            z0_tem = max(10.0, 59.9585 * math.log(max(1.15, eff_outer_mm / max(eff_inner_d, 0.2))))
            qe_in = 1.0 / max(1e-6, fbw * float(m[0, 1] ** 2))
            qe_out = 1.0 / max(1e-6, fbw * float(m[n, n + 1] ** 2))
            sin_in = math.sqrt(min(0.95, max(1e-4, (50.0 / (2.0 * z0_tem)) * f_theta / qe_in)))
            sin_out = math.sqrt(min(0.95, max(1e-4, (50.0 / (2.0 * z0_tem)) * f_theta / qe_out)))
            max_tap = max(min_tap_mm, min(min(rod_lengths) * 0.85, eff_cav_h - 0.15))
            h_in = float(np.clip(math.asin(sin_in) / max(beta_mm, 1e-9), min_tap_mm, max_tap))
            h_out = float(np.clip(math.asin(sin_out) / max(beta_mm, 1e-9), min_tap_mm, max_tap))
        resolved_end_clrs = (
            (float(end_wall_clearances_mm[0]), float(end_wall_clearances_mm[1]))
            if (eff_channel_mode == "open_channel" and end_wall_clearances_mm is not None and len(end_wall_clearances_mm) == 2)
            else ((0.5 * cavity_width_mm, 0.5 * cavity_width_mm) if eff_channel_mode == "open_channel" else None)
        )
        return FineEmDesignVector(
            filter_kind="coaxial_cavity",
            order=n,
            resonator_lengths_mm=rod_lengths,
            coupling_dims_mm=tuple(iris_widths),
            port_dims_mm=(h_in, h_out),
            cross_pairs=cross_pairs,
            cross_dims_mm=tuple(cross_dims),
            cavity_width_mm=cavity_width_mm,
            cavity_height_mm=eff_cav_h,
            rod_diameter_mm=eff_rod_dia,
            channel_mode=eff_channel_mode,
            cross_section=cross_section,
            cavity_corner_radius_mm=float(cavity_corner_radius_mm),
            post_cross_section=eff_post_xs,
            post_style=post_style,
            top_hat_diameter_mm=eff_hat_d,
            top_hat_thickness_mm=eff_hat_h,
            hollow_bore_diameter_mm=float(hollow_bore_diameter_mm) if (hollow_bore_diameter_mm is not None and post_style == "hollow_post") else None,
            hollow_bore_depth_mm=float(hollow_bore_depth_mm) if (hollow_bore_depth_mm is not None and post_style == "hollow_post") else None,
            housing_material=housing_material,
            resonator_material=resonator_material,
            end_wall_clearances_mm=resolved_end_clrs,
            top_diel=td_spec_eff,
        )

    if filter_kind == "microstrip_hairpin":
        # Compute analytical quarter/half-wave microstrip length via Hammerstad-Jensen
        try:
            ms_dim = dimension_microstrip_coupled_line(
                cm,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                er=substrate_er,
                height_mm=substrate_height_mm,
            )
            w_strip = ms_dim.feed_width_mm
            l_half = 2.0 * float(np.mean([st.length_mm for st in ms_dim.sections]))
        except ValueError:
            # Non-inline (e.g. CQ hairpin): approximate effective er & half-wave length
            eps_eff = 0.5 * (substrate_er + 1.0) + 0.5 * (substrate_er - 1.0) / math.sqrt(1.0 + 12.0 * substrate_height_mm / 1.2)
            l_half = (299792.458 / (2.0 * center_freq_mhz * math.sqrt(eps_eff)))
            w_strip = max(0.3, substrate_height_mm * 0.92)

        strip_lengths = tuple(
            float(l_half * (1.0 + 0.5 * fbw * float(m[i, i]))) for i in range(1, n + 1)
        )
        # Exponential microstrip coupling law: k_ij ~ 0.16 * exp(-1.15 * s / h)
        gaps: list[float] = []
        for i in range(1, n):
            if abs(float(m[i, i + 1])) <= 1e-6:
                gaps.append(0.0)
                continue
            k_ij = max(0.002, abs(float(m[i, i + 1])) * fbw)
            gap_mm = -(substrate_height_mm / 1.15) * math.log(min(0.95, k_ij / 0.16))
            gaps.append(float(np.clip(gap_mm, 0.15, 6.0 * substrate_height_mm)))
        cross_dims = []
        for ci, cj in cross_pairs:
            k_c = max(0.001, abs(float(m[ci, cj])) * fbw)
            gc_mm = -(substrate_height_mm / 1.15) * math.log(min(0.95, k_c / 0.16))
            cross_dims.append(float(np.clip(gc_mm, 0.15, 6.0 * substrate_height_mm)))
        ms_sq = max(1e-4, float(m[0, 1] ** 2))
        ml_sq = max(1e-4, float(m[n, n + 1] ** 2))
        t_in = float(np.clip((l_half * 0.25) * math.sqrt(fbw * ms_sq / 0.10), 0.5, l_half * 0.42))
        t_out = float(np.clip((l_half * 0.25) * math.sqrt(fbw * ml_sq / 0.10), 0.5, l_half * 0.42))
        return FineEmDesignVector(
            filter_kind="microstrip_hairpin",
            order=n,
            resonator_lengths_mm=strip_lengths,
            coupling_dims_mm=tuple(gaps),
            port_dims_mm=(t_in, t_out),
            cross_pairs=cross_pairs,
            cross_dims_mm=tuple(cross_dims),
            substrate_er=substrate_er,
            substrate_height_mm=substrate_height_mm,
            strip_width_mm=w_strip,
        )

    raise ValueError(f"Unsupported filter_kind '{filter_kind}'.")


def evaluate_fine_em_surrogate(
    design: FineEmDesignVector,
    reference_cm: CouplingMatrix,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    num_points: int = 201,
    span_factor: float = 3.0,
    nominal_design: FineEmDesignVector | None = None,
) -> FineEmEvaluation:
    """Evaluate a dispersive 3D-physics fine-EM surrogate directly from physical dimensions.

    Models realistic full-wave effects absent from 1st-order analytical formulas:
    - Coaxial cavity: lid fringing capacitance shifts f0 ~ -1.8%, iris aperture loading
      pulls adjacent cavities downward & modifies coupling by ~+9% + nonlinear iris factor,
      tap inductance loads end resonators & adds port phase delay (-0.14 rad/Omega),
      silver-plated cavity Q_u ~ 3800.
    - Microstrip hairpin: open-end fringing & dispersion shift f0 ~ -2.1%, dielectric +
      copper loss yields Q_u ~ 240, adjacent coupling gap exhibits mild nonlinearity & loading.

    This guarantees the analytical initial design has realistic EM error (f0 ~1.5-2.5%,
    BW ~8-12%, S11 ~ -5 to -9 dB), making Space Mapping genuinely earn its convergence!
    """
    n = design.order
    fbw = bandwidth_mhz / center_freq_mhz
    m_ref = reference_cm.matrix
    m_em = m_ref.copy()

    # Analytical baseline design for computing exact geometric sensitivity around nominal
    nom = nominal_design or build_initial_physical_design(
        reference_cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        filter_kind=design.filter_kind,
        cavity_width_mm=design.cavity_width_mm,
        cavity_height_mm=design.cavity_height_mm,
        rod_diameter_mm=design.rod_diameter_mm,
        channel_mode=design.channel_mode,
        cross_section=design.cross_section,
        cavity_corner_radius_mm=design.cavity_corner_radius_mm,
        post_cross_section=design.post_cross_section,
        post_style=design.post_style,
        top_hat_diameter_mm=design.top_hat_diameter_mm,
        top_hat_thickness_mm=design.top_hat_thickness_mm,
        hollow_bore_diameter_mm=design.hollow_bore_diameter_mm,
        hollow_bore_depth_mm=design.hollow_bore_depth_mm,
        housing_material=design.housing_material,
        resonator_material=design.resonator_material,
        end_wall_clearances_mm=design.end_wall_clearances_mm,
        top_diel=design.top_diel,
        substrate_er=design.substrate_er,
        substrate_height_mm=design.substrate_height_mm,
    )

    if design.filter_kind == "coaxial_cavity":
        sigma_h = CONDUCTIVITY_S_PER_M.get((design.housing_material or "silver").lower(), 6.30e7)
        sigma_r = CONDUCTIVITY_S_PER_M.get(
            (design.resonator_material or design.housing_material or "silver").lower(), sigma_h
        )
        qu_mat_scale = math.sqrt(0.5 * (sigma_h + sigma_r) / 6.30e7)
        qu = 3800.0 * qu_mat_scale * (1.03 if design.cross_section == "circular" else 1.0)
        if design.top_diel is not None and design.top_diel.enabled:
            try:
                unit_td = simulate_single_resonator_unit(
                    "coaxial",
                    material=design.housing_material,
                    resonator_material=design.resonator_material,
                    num_points=21,
                    outer_diameter_mm=design.cavity_width_mm,
                    inner_diameter_mm=design.rod_diameter_mm,
                    rod_length_mm=float(np.mean(design.resonator_lengths_mm)),
                    cavity_height_mm=design.cavity_height_mm,
                    cross_section=design.cross_section,
                    cavity_corner_radius_mm=design.cavity_corner_radius_mm,
                    post_cross_section=design.post_cross_section,
                    post_style=design.post_style,
                    top_diel=design.top_diel,
                )
                pe_td = max(0.0, float(getattr(unit_td, "dielectric_pe", 0.0) or 0.0))
                td_loss = max(0.0, float(design.top_diel.tan_d))
                if pe_td > 0.0 and td_loss > 0.0:
                    qu = 1.0 / (1.0 / max(qu, 1.0) + pe_td * td_loss)
            except ValueError:
                pass
        # Full-wave systematic offsets relative to 1st-order analytical model:
        # 1. Fringing capacitance elongates effective electrical length by ~1.7% (f0 shifts ~-1.7%!)
        # 2. Iris apertures load adjacent cavities (delta_f_iris) and couple ~8% tighter
        # 3. Tap probe self-inductance loads end cavities 1 & N
        l_nom = np.asarray(nom.resonator_lengths_mm, dtype=np.float64)
        l_cur = np.asarray(design.resonator_lengths_mm, dtype=np.float64)
        w_nom = np.asarray(nom.coupling_dims_mm, dtype=np.float64)
        w_cur = np.asarray(design.coupling_dims_mm, dtype=np.float64)
        p_nom = np.asarray(nom.port_dims_mm, dtype=np.float64)
        p_cur = np.asarray(design.port_dims_mm, dtype=np.float64)

        # Inter-resonator couplings:
        # - open_channel: exponential evanescent pitch decay k(s) (strictly decreasing wrt s)
        # - iris_septum: aperture power-law k_ij ~ 0.14 * (w / a)^3 * 1.085
        if design.channel_mode == "open_channel":
            l_mean = float(np.mean(l_cur))
            for i in range(1, n):
                sign = -1.0 if m_ref[i, i + 1] < 0.0 else 1.0
                k_cur, _ = compute_open_channel_interdigital_k(
                    float(w_cur[i - 1]),
                    channel_width_mm=design.cavity_width_mm,
                    cavity_height_mm=design.cavity_height_mm,
                    rod_diameter_mm=design.rod_diameter_mm,
                    rod_length_mm=l_mean,
                    center_freq_mhz=center_freq_mhz,
                    post_cross_section=design.post_cross_section,
                    post_style=design.post_style,
                    top_hat_diameter_mm=design.top_hat_diameter_mm,
                    top_hat_thickness_mm=design.top_hat_thickness_mm,
                )
                k_nom, _ = compute_open_channel_interdigital_k(
                    float(w_nom[i - 1]),
                    channel_width_mm=design.cavity_width_mm,
                    cavity_height_mm=design.cavity_height_mm,
                    rod_diameter_mm=design.rod_diameter_mm,
                    rod_length_mm=l_mean,
                    center_freq_mhz=center_freq_mhz,
                    post_cross_section=design.post_cross_section,
                    post_style=design.post_style,
                    top_hat_diameter_mm=design.top_hat_diameter_mm,
                    top_hat_thickness_mm=design.top_hat_thickness_mm,
                )
                em_scale = 1.035 * (k_cur / max(1e-7, k_nom))
                m_em[i, i + 1] = m_em[i + 1, i] = sign * abs(m_ref[i, i + 1]) * em_scale
        else:
            for i in range(1, n):
                if abs(float(m_ref[i, i + 1])) <= 1e-6 or w_nom[i - 1] <= 1e-6:
                    m_em[i, i + 1] = m_em[i + 1, i] = 0.0
                    continue
                sign = -1.0 if m_ref[i, i + 1] < 0.0 else 1.0
                ratio_w = max(0.05, w_cur[i - 1] / w_nom[i - 1])
                em_scale = 1.085 * (ratio_w**2.92)
                m_em[i, i + 1] = m_em[i + 1, i] = sign * abs(m_ref[i, i + 1]) * em_scale
        for idx_c, (ci, cj) in enumerate(design.cross_pairs):
            sign = -1.0 if m_ref[ci, cj] < 0.0 else 1.0
            ratio_c = max(0.05, design.cross_dims_mm[idx_c] / max(1e-6, nom.cross_dims_mm[idx_c]))
            m_em[ci, cj] = m_em[cj, ci] = sign * abs(m_ref[ci, cj]) * (1.07 * (ratio_c**2.85))

        # Port couplings M_{S1}, M_{NL} ~ sqrt(0.12) * (h_tap / l0) * (0.93 full-wave tap factor)
        r_in = max(0.05, p_cur[0] / p_nom[0])
        r_out = max(0.05, p_cur[1] / p_nom[1])
        s_in = -1.0 if m_ref[0, 1] < 0.0 else 1.0
        s_out = -1.0 if m_ref[n, n + 1] < 0.0 else 1.0
        m_em[0, 1] = m_em[1, 0] = s_in * abs(m_ref[0, 1]) * (0.93 * (r_in**0.96))
        m_em[n, n + 1] = m_em[n + 1, n] = s_out * abs(m_ref[n, n + 1]) * (0.93 * (r_out**0.96))

        # Resonator frequencies: df/f0 = -1.05 * (l - l_nom)/l_nom - fringing - iris_loading - tap_loading
        for i in range(1, n + 1):
            dl_rel = (l_cur[i - 1] - l_nom[i - 1]) / l_nom[i - 1]
            # Fringing capacitance pulls f0 down by ~1.4% (about 0.34*BW at 4% FBW!)
            fringe_rel = -0.0135 * (1.0 + 0.08 * ((i - 1) % 2))
            # Coupling loading from neighboring apertures or open-channel mutual pitch loading
            iris_load = 0.0
            if design.channel_mode == "open_channel":
                if i > 1 and abs(float(m_ref[i - 1, i])) > 1e-6:
                    k_l = abs(float(m_em[i - 1, i])) * fbw
                    iris_load -= 0.18 * (k_l * k_l)
                if i < n and abs(float(m_ref[i, i + 1])) > 1e-6:
                    k_r = abs(float(m_em[i, i + 1])) * fbw
                    iris_load -= 0.18 * (k_r * k_r)
            else:
                if i > 1 and w_nom[i - 2] > 1e-6:
                    iris_load -= 0.0022 * ((w_cur[i - 2] / w_nom[i - 2]) ** 2)
                if i < n and w_nom[i - 1] > 1e-6:
                    iris_load -= 0.0022 * ((w_cur[i - 1] / w_nom[i - 1]) ** 2)
                for idx_c, (ci, cj) in enumerate(design.cross_pairs):
                    if (ci == i or cj == i) and nom.cross_dims_mm[idx_c] > 1e-6:
                        iris_load -= 0.0018 * ((design.cross_dims_mm[idx_c] / nom.cross_dims_mm[idx_c]) ** 2)
            # Tap probe loading on end resonators
            tap_load = 0.0
            if i == 1:
                tap_load = -0.0028 * (r_in**1.5)
            elif i == n:
                tap_load = -0.0028 * (r_out**1.5)

            df_rel = -1.04 * dl_rel + fringe_rel + iris_load + tap_load
            # M_ii = M_ii_ref - (2 / fbw) * df_rel
            m_em[i, i] = m_ref[i, i] - (2.0 / fbw) * df_rel

        port_phi1_deg, port_phi2_deg = 28.0, -34.0
        port_sl1, port_sl2 = -0.14, -0.14
    else:
        qu = 320.0
        l_nom = np.asarray(nom.resonator_lengths_mm, dtype=np.float64)
        l_cur = np.asarray(design.resonator_lengths_mm, dtype=np.float64)
        g_nom = np.asarray(nom.coupling_dims_mm, dtype=np.float64)
        g_cur = np.asarray(design.coupling_dims_mm, dtype=np.float64)
        p_nom = np.asarray(nom.port_dims_mm, dtype=np.float64)
        p_cur = np.asarray(design.port_dims_mm, dtype=np.float64)

        # Exponential microstrip coupling sensitivity
        for i in range(1, n):
            if abs(float(m_ref[i, i + 1])) <= 1e-6 or g_nom[i - 1] <= 1e-6:
                m_em[i, i + 1] = m_em[i + 1, i] = 0.0
                continue
            sign = -1.0 if m_ref[i, i + 1] < 0.0 else 1.0
            dg = g_cur[i - 1] - g_nom[i - 1]
            em_scale = 0.94 * math.exp(-1.12 * dg / design.substrate_height_mm)
            m_em[i, i + 1] = m_em[i + 1, i] = sign * abs(m_ref[i, i + 1]) * em_scale
        for idx_c, (ci, cj) in enumerate(design.cross_pairs):
            sign = -1.0 if m_ref[ci, cj] < 0.0 else 1.0
            dg_c = design.cross_dims_mm[idx_c] - nom.cross_dims_mm[idx_c]
            m_em[ci, cj] = m_em[cj, ci] = sign * abs(m_ref[ci, cj]) * (
                0.93 * math.exp(-1.10 * dg_c / design.substrate_height_mm)
            )

        r_in = max(0.05, p_cur[0] / p_nom[0])
        r_out = max(0.05, p_cur[1] / p_nom[1])
        s_in = -1.0 if m_ref[0, 1] < 0.0 else 1.0
        s_out = -1.0 if m_ref[n, n + 1] < 0.0 else 1.0
        m_em[0, 1] = m_em[1, 0] = s_in * abs(m_ref[0, 1]) * (1.04 * (r_in**0.95))
        m_em[n, n + 1] = m_em[n + 1, n] = s_out * abs(m_ref[n, n + 1]) * (1.04 * (r_out**0.95))

        for i in range(1, n + 1):
            dl_rel = (l_cur[i - 1] - l_nom[i - 1]) / l_nom[i - 1]
            fringe_rel = -0.0185 * (1.0 + 0.06 * (i / n))
            gap_load = 0.0
            if i > 1 and g_nom[i - 2] > 1e-6:
                gap_load -= 0.0018 * math.exp(-(g_cur[i - 2] - g_nom[i - 2]) / design.substrate_height_mm)
            if i < n and g_nom[i - 1] > 1e-6:
                gap_load -= 0.0018 * math.exp(-(g_cur[i - 1] - g_nom[i - 1]) / design.substrate_height_mm)
            df_rel = -1.02 * dl_rel + fringe_rel + gap_load
            m_em[i, i] = m_ref[i, i] - (2.0 / fbw) * df_rel

        port_phi1_deg, port_phi2_deg = 42.0, 42.0
        port_sl1, port_sl2 = -0.18, -0.18

    cm_em = CouplingMatrix.from_array(m_em, reference_cm.topology)
    sim = simulate_coupling_matrix(
        cm_em,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        num_points=num_points,
        span_factor=span_factor,
        unloaded_q=qu,
    )
    omega = sim.omega_norm
    phi1 = math.radians(port_phi1_deg) + port_sl1 * omega
    phi2 = math.radians(port_phi2_deg) + port_sl2 * omega
    s11 = sim.s11 * np.exp(2j * phi1)
    s21 = sim.s21 * np.exp(1j * (phi1 + phi2))
    s22 = sim.s22 * np.exp(2j * phi2)

    floor = 1e-12
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), floor))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), floor))

    # Measure passband return loss across full nominal passband |Omega| <= 1.0
    # (consistent with HFSS Auto-ASM, Planar ASM, OSM, and Monte Carlo specs)
    pb = np.abs(omega) <= 1.0 + 1e-9
    pb_rl = float(-np.max(s11_db[pb])) if np.any(pb) else 0.0
    sb = np.abs(omega) >= 1.8
    min_sb = float(-np.max(s21_db[sb])) if np.any(sb) else 0.0

    # Measure actual -3 dB passband center frequency & bandwidth from |S21|
    peak_s21 = float(np.max(s21_db))
    above_3db = np.where(s21_db >= peak_s21 - 3.0)[0]
    if len(above_3db) >= 2:
        f_lo = float(sim.freq_mhz[above_3db[0]])
        f_hi = float(sim.freq_mhz[above_3db[-1]])
        meas_f0 = 0.5 * (f_lo + f_hi)
        meas_bw = f_hi - f_lo
    else:
        meas_f0 = center_freq_mhz
        meas_bw = bandwidth_mhz

    return FineEmEvaluation(
        freq_mhz=sim.freq_mhz,
        s11=s11,
        s21=s21,
        s22=s22,
        s11_db=s11_db,
        s21_db=s21_db,
        passband_rl_db=pb_rl,
        min_stopband_rej_db=min_sb,
        measured_f0_mhz=meas_f0,
        measured_bw_mhz=meas_bw,
        effective_matrix=cm_em,
        unloaded_q=qu,
    )


def run_em_calibration_wizard(
    cm: CouplingMatrix,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    filter_kind: FineEmModelKind = "coaxial_cavity",
    cavity_width_mm: float = 24.0,
    iris_thickness_mm: float = 3.0,
    iris_coupling_screw_depth_mm: float = 0.0,
    cross_coupling_style: Literal[
        "capacitive_probe",
        "reversed_post",
        "interdigital_inline",
        "coupling_screw_window",
        "inductive_iris",
    ] = "capacitive_probe",
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod",
    post_cross_section: Literal["circular", "square"] = "circular",
    cross_section: Literal["square", "circular"] = "square",
    cavity_corner_radius_mm: float = 0.0,
    cavity_height_mm: float | None = None,
    rod_diameter_mm: float | None = None,
    top_hat_diameter_mm: float | None = None,
    top_hat_thickness_mm: float | None = None,
    hollow_bore_diameter_mm: float | None = None,
    hollow_bore_depth_mm: float | None = None,
    housing_material: str = "silver",
    resonator_material: str | None = None,
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall",
    substrate_er: float = 10.2,
    substrate_height_mm: float = 1.27,
    channel_mode: Literal["iris_septum", "open_channel"] | None = None,
    end_wall_clearances_mm: tuple[float, float] | None = None,
    top_diel: TopDielectricRingSpec | None = None,
) -> CalibrationWizardResult:
    """Run automated single-cavity, port-Qe, and dual-cavity coupling sweep calibrations."""
    eff_channel_mode: Literal["iris_septum", "open_channel"] = (
        channel_mode
        if channel_mode is not None
        else (
            "open_channel"
            if (
                filter_kind == "coaxial_cavity"
                and cross_coupling_style == "interdigital_inline"
                and float(iris_thickness_mm) <= 1e-6
            )
            else "iris_septum"
        )
    )
    eff_post_xs: Literal["circular", "square"] = (
        "square" if post_style == "t_shaped_sir" else post_cross_section
    )
    nom = build_initial_physical_design(
        cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        filter_kind=filter_kind,
        cavity_width_mm=cavity_width_mm,
        cavity_height_mm=cavity_height_mm,
        rod_diameter_mm=rod_diameter_mm,
        substrate_er=substrate_er,
        substrate_height_mm=substrate_height_mm,
        channel_mode=eff_channel_mode,
        cross_section=cross_section,
        cavity_corner_radius_mm=cavity_corner_radius_mm,
        post_cross_section=eff_post_xs,
        post_style=post_style,
        top_hat_diameter_mm=top_hat_diameter_mm,
        top_hat_thickness_mm=float(top_hat_thickness_mm) if top_hat_thickness_mm is not None else 0.0,
        hollow_bore_diameter_mm=hollow_bore_diameter_mm,
        hollow_bore_depth_mm=hollow_bore_depth_mm,
        housing_material=housing_material,
        resonator_material=resonator_material,
        end_wall_clearances_mm=end_wall_clearances_mm,
        top_diel=top_diel,
    )
    fbw = bandwidth_mhz / center_freq_mhz
    l0 = float(np.mean(nom.resonator_lengths_mm))
    if filter_kind == "coaxial_cavity":
        eff_outer_cal = effective_square_cavity_bore_mm(
            float(nom.cavity_width_mm), cross_section, cavity_corner_radius_mm
        )
        try:
            l0 = float(
                solve_coaxial_rod_length_mm(
                    center_freq_mhz,
                    outer_diameter_mm=eff_outer_cal,
                    inner_diameter_mm=float(nom.rod_diameter_mm),
                    cavity_height_mm=float(nom.cavity_height_mm),
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    top_hat_diameter_mm=top_hat_diameter_mm,
                    top_hat_thickness_mm=(
                        float(top_hat_thickness_mm) if top_hat_thickness_mm is not None else 3.0
                    ),
                    hollow_bore_diameter_mm=hollow_bore_diameter_mm if post_style == "hollow_post" else None,
                    hollow_bore_depth_mm=hollow_bore_depth_mm if post_style == "hollow_post" else None,
                    top_diel=nom.top_diel,
                    cavity_width_mm=float(nom.cavity_width_mm),
                )
            )
        except ValueError:
            pass
    is_box_grid = is_box_grid_matrix(cm)
    is_cul_de_sac = filter_kind == "coaxial_cavity" and is_cul_de_sac_matrix(cm)
    active_seq_pairs = [
        (i, i + 1, nom.coupling_dims_mm[i - 1])
        for i in range(1, cm.order)
        if abs(float(cm.matrix[i, i + 1])) > 1e-6 and nom.coupling_dims_mm[i - 1] > 1e-6
    ]
    active_cross_pairs = [
        (ci, cj, nom.cross_dims_mm[idx_c])
        for idx_c, (ci, cj) in enumerate(nom.cross_pairs)
        if abs(float(cm.matrix[ci, cj])) > 1e-6 and nom.cross_dims_mm[idx_c] > 1e-6
    ]
    all_active_couplings = [*active_seq_pairs, *active_cross_pairs]
    if not all_active_couplings:
        raise ValueError("Coupling matrix has no active inter-resonator couplings to calibrate.")
    ref_i, ref_j, ref_w = all_active_couplings[0]
    active_widths = [w_val for _, _, w_val in all_active_couplings]
    c_min_active = float(min(active_widths))
    c_max_active = float(max(active_widths))
    p0 = float(np.mean(nom.port_dims_mm))
    t_iris = 0.0 if eff_channel_mode == "open_channel" else max(0.2, float(iris_thickness_mm))
    t_ref = min(3.0, max(0.25, 0.125 * cavity_width_mm))
    screw_d = 0.0 if eff_channel_mode == "open_channel" else max(0.0, float(iris_coupling_screw_depth_mm))

    # 1. Single-cavity f0 sweep vs resonator length
    l_sweep = np.linspace(l0 * 0.88, l0 * 1.12, 9)
    sir_k_factor = 1.0
    circ_iris_factor = 1.0
    sigma_h_cal = CONDUCTIVITY_S_PER_M.get((housing_material or "silver").lower(), 6.30e7)
    sigma_r_cal = CONDUCTIVITY_S_PER_M.get(
        (resonator_material or housing_material or "silver").lower(), sigma_h_cal
    )
    qu_mat_cal = (
        math.sqrt(0.5 * (sigma_h_cal + sigma_r_cal) / 6.30e7)
        * (1.03 if cross_section == "circular" else 1.0)
        * (0.96 if eff_post_xs == "square" else 1.0)
    )
    face_qe_scale = 1.0 if port_face == "end_wall" else (0.945 if port_face == "side_wall" else 0.89)
    if filter_kind == "coaxial_cavity" and eff_channel_mode == "open_channel":
        f0_sweep = center_freq_mhz * (1.0 - 0.0135 - 1.04 * (l_sweep - l0) / l0)
        p_sweep = np.linspace(p0 * 0.6, p0 * 1.4, 9)
        ms_ref = abs(float(cm.matrix[0, 1]))
        qe_sweep = face_qe_scale / (fbw * (ms_ref * 0.93 * ((p_sweep / p0) ** 0.96)) ** 2)
        eff_rod_d = float(nom.rod_diameter_mm)
        eff_hat_d = (
            float(top_hat_diameter_mm)
            if top_hat_diameter_mm is not None and post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir")
            else None
        )
        eff_hat_h = float(top_hat_thickness_mm) if (eff_hat_d is not None and top_hat_thickness_mm is not None) else 0.0
        max_span_x_cal = (
            max(eff_rod_d, eff_hat_d or eff_rod_d)
            if post_style in ("top_hat_disk", "stepped_sir")
            else eff_rod_d
        )
        s_lo = max_span_x_cal + 0.25
        s_hi = max(s_lo + 0.6, 2.2 * cavity_width_mm)
        c_sweep = np.linspace(s_lo, s_hi, 25)
        k_sweep = np.array(
            [
                compute_open_channel_interdigital_k(
                    float(sv),
                    channel_width_mm=cavity_width_mm,
                    cavity_height_mm=float(nom.cavity_height_mm),
                    rod_diameter_mm=eff_rod_d,
                    rod_length_mm=l0,
                    center_freq_mhz=center_freq_mhz,
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    top_hat_diameter_mm=eff_hat_d,
                    top_hat_thickness_mm=eff_hat_h,
                )[0]
                for sv in c_sweep
            ],
            dtype=np.float64,
        )
        base_qu = 3800.0 if cavity_width_mm >= 10.0 else max(800.0, 3800.0 * math.sqrt(cavity_width_mm / 24.0))
        est_qu = base_qu * qu_mat_cal
        if nom.top_diel is not None and nom.top_diel.enabled:
            try:
                unit_cal = simulate_single_resonator_unit(
                    "coaxial",
                    material=housing_material,
                    resonator_material=resonator_material,
                    num_points=21,
                    outer_diameter_mm=float(nom.cavity_width_mm),
                    inner_diameter_mm=float(nom.rod_diameter_mm),
                    rod_length_mm=l0,
                    cavity_height_mm=float(nom.cavity_height_mm),
                    cross_section=cross_section,
                    cavity_corner_radius_mm=cavity_corner_radius_mm,
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    top_diel=nom.top_diel,
                )
                pe_cal = max(0.0, float(getattr(unit_cal, "dielectric_pe", 0.0) or 0.0))
                if pe_cal > 0.0 and nom.top_diel.tan_d > 0.0:
                    est_qu = 1.0 / (1.0 / max(est_qu, 1.0) + pe_cal * nom.top_diel.tan_d)
            except ValueError:
                pass
    elif filter_kind == "coaxial_cavity":
        f0_sweep = center_freq_mhz * (1.0 - 0.0135 - 1.04 * (l_sweep - l0) / l0)
        p_sweep = np.linspace(p0 * 0.6, p0 * 1.4, 9)
        ms_ref = abs(float(cm.matrix[0, 1]))
        qe_sweep = face_qe_scale / (fbw * (ms_ref * 0.93 * ((p_sweep / p0) ** 0.96)) ** 2)
        c_lo = max(min(1.8, max(0.30, cavity_width_mm * 0.16)), min(c_min_active * 0.45, cavity_width_mm * 0.22))
        c_hi = min(cavity_width_mm * 0.88, max(c_max_active * 1.45, cavity_width_mm * 0.82))
        if c_hi <= c_lo + 0.15:
            c_hi = min(cavity_width_mm * 0.92, c_lo + max(0.25, cavity_width_mm * 0.25))
        c_sweep = np.linspace(c_lo, c_hi, 13)
        k_ref = abs(float(cm.matrix[ref_i, ref_j])) * fbw
        # Evanescent TE10 attenuation through finite iris wall thickness t:
        # alpha(w) = sqrt(max(0, (pi / w)^2 - k0^2)), guaranteed strictly increasing k(w, t) for all t > 0
        k0_mm = 2.0 * math.pi * center_freq_mhz / 299_792.458
        alpha_sweep = np.sqrt(np.maximum(0.0, (math.pi / c_sweep) ** 2 - k0_mm**2))
        alpha_c0 = math.sqrt(max(0.0, (math.pi / max(ref_w, 0.25)) ** 2 - k0_mm**2))
        wall_factor = np.exp(-alpha_sweep * t_iris + alpha_c0 * t_ref)
        # Grounded iris coupling screw shields opposing E-field in combline iris -> boosts net inductive k_ij
        screw_factor = 1.0 + 0.045 * screw_d
        # Circular bore / CNC corner fillets slightly constrict outer iris H-field volume near cavity walls
        if cross_section == "circular":
            circ_iris_factor = 0.94
        elif cavity_corner_radius_mm > 1e-4:
            rc_frac = (2.0 * min(0.5 * cavity_width_mm, float(cavity_corner_radius_mm)) / max(cavity_width_mm, 0.8)) ** 2
            circ_iris_factor = 1.0 - 0.06 * rc_frac
        # In interdigital_inline (alternating upright/inverted posts), adjacent E & H couplings add constructively (~1.28x)
        # instead of suffering upright-combline opposing-E SIR cancellation.
        interdigital_main_gain = 1.28 if cross_coupling_style == "interdigital_inline" else 1.0
        if cross_coupling_style != "interdigital_inline" and post_style in ("stepped_sir", "t_shaped_sir", "top_hat_disk"):
            eff_rod_d = float(rod_diameter_mm) if rod_diameter_mm is not None else float(nom.rod_diameter_mm)
            eff_hat_d = (
                float(top_hat_diameter_mm)
                if top_hat_diameter_mm is not None
                else eff_rod_d * (1.48 if post_style in ("stepped_sir", "t_shaped_sir") else 1.65)
            )
            hat_excess = max(0.0, (eff_hat_d - eff_rod_d) / max(cavity_width_mm, 1.0))
            if post_style == "t_shaped_sir":
                hat_excess *= 0.72
            sq_mult = 1.12 if eff_post_xs == "square" else 1.0
            eta_e = min(0.45, 1.15 * hat_excess * sq_mult)
            if top_hat_thickness_mm is not None and l0 > 0.25:
                eta_e = min(0.48, eta_e * (0.90 + 0.35 * min(1.0, float(top_hat_thickness_mm) / l0)))
            shield = min(0.55, 0.11 * screw_d)
            sir_k_factor = max(0.52, 1.0 - eta_e * (1.0 - shield))
        k_sweep = (
            k_ref
            * 1.085
            * interdigital_main_gain
            * ((c_sweep / max(ref_w, 0.25)) ** 2.92)
            * wall_factor
            * screw_factor
            * sir_k_factor
            * circ_iris_factor
        )
        base_qu = 3800.0 if cavity_width_mm >= 10.0 else max(800.0, 3800.0 * math.sqrt(cavity_width_mm / 24.0))
        est_qu = base_qu * qu_mat_cal
        if nom.top_diel is not None and nom.top_diel.enabled:
            try:
                unit_cal = simulate_single_resonator_unit(
                    "coaxial",
                    material=housing_material,
                    resonator_material=resonator_material,
                    num_points=21,
                    outer_diameter_mm=float(nom.cavity_width_mm),
                    inner_diameter_mm=float(nom.rod_diameter_mm),
                    rod_length_mm=l0,
                    cavity_height_mm=float(nom.cavity_height_mm),
                    cross_section=cross_section,
                    cavity_corner_radius_mm=cavity_corner_radius_mm,
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    top_diel=nom.top_diel,
                )
                pe_cal = max(0.0, float(getattr(unit_cal, "dielectric_pe", 0.0) or 0.0))
                if pe_cal > 0.0 and nom.top_diel.tan_d > 0.0:
                    est_qu = 1.0 / (1.0 / max(est_qu, 1.0) + pe_cal * nom.top_diel.tan_d)
            except ValueError:
                pass
    else:
        f0_sweep = center_freq_mhz * (1.0 - 0.0185 - 1.02 * (l_sweep - l0) / l0)
        p_sweep = np.linspace(p0 * 0.6, p0 * 1.4, 9)
        ms_ref = abs(float(cm.matrix[0, 1]))
        qe_sweep = 1.0 / (fbw * (ms_ref * 1.04 * ((p_sweep / p0) ** 0.95)) ** 2)
        c_sweep = np.linspace(max(0.12, c_min_active * 0.45), c_max_active * 1.8, 9)
        k_ref = abs(float(cm.matrix[ref_i, ref_j])) * fbw
        k_sweep = k_ref * 0.94 * np.exp(-1.12 * (c_sweep - ref_w) / substrate_height_mm)
        est_qu = 320.0

    c_f0 = fit_monotonic_calibration("single_cavity_f0", l_sweep, f0_sweep, "mm", "MHz")
    c_qe = fit_monotonic_calibration("port_qe", p_sweep, qe_sweep, "mm", "Qe")
    c_k = fit_monotonic_calibration("inter_resonator_k", c_sweep, k_sweep, "mm", "k")

    # Style-specific coupling calibration curve (reflects exact physics of cross_coupling_style!)
    c_cross_k: CalibrationCurve | None = None
    if filter_kind == "coaxial_cavity":
        if cross_coupling_style == "capacitive_probe":
            # Flying capacitive E-probe penetration p_probe (mm) -> |k_E| (negative cross-coupling)
            eff_r_post = 0.5 * (
                float(top_hat_diameter_mm)
                if top_hat_diameter_mm is not None and post_style in ("top_hat_disk", "stepped_sir")
                else float(rod_diameter_mm if rod_diameter_mm is not None else nom.rod_diameter_mm)
            )
            p_probe_hi = max(1.6, min(0.42 * cavity_width_mm, 0.5 * cavity_width_mm - eff_r_post - 0.35))
            p_probe_lo = min(0.40, 0.16 * p_probe_hi)
            p_probe_sweep = np.linspace(p_probe_lo, p_probe_hi, 13)
            k_cap_max = max(0.06, float(np.max(k_sweep)) * 0.78)
            k_cap_sweep = k_cap_max * ((p_probe_sweep / max(p_probe_hi, 0.5)) ** 2.15)
            c_cross_k = fit_monotonic_calibration(
                "capacitive_probe_k", p_probe_sweep, k_cap_sweep, "mm", "k"
            )
        elif cross_coupling_style == "reversed_post":
            # Opposite-end reversed post (interdigital negative coupling): constructive E+H ~1.28x, no SIR cancellation
            rev_gain = 1.28 / max(1e-6, sir_k_factor)
            c_cross_k = fit_monotonic_calibration(
                "reversed_post_k", c_sweep, k_sweep * rev_gain, "mm", "k"
            )
        elif cross_coupling_style == "coupling_screw_window":
            # Iris coupling screw shields opposing E-field in combline window (default >= 2.5 mm insertion)
            eff_sc_cross = max(2.5, screw_d)
            sc_gain = (1.0 + 0.045 * eff_sc_cross) / max(1e-6, 1.0 + 0.045 * screw_d)
            c_cross_k = fit_monotonic_calibration(
                "coupling_screw_window_k", c_sweep, k_sweep * sc_gain, "mm", "k"
            )
        elif cross_coupling_style == "interdigital_inline":
            c_cross_k = c_k
        else:
            # Pure bare inductive iris (screw_d = 0 reference if user tuned screws separately)
            bare_gain = 1.0 / max(1e-6, 1.0 + 0.045 * screw_d) if screw_d > 0.05 else 1.0
            c_cross_k = fit_monotonic_calibration(
                "inductive_iris_k", c_sweep, k_sweep * bare_gain, "mm", "k"
            )

    # Invert curves to obtain calibrated initial dimensions for the target matrix
    n = cm.order
    m = cm.matrix
    has_non_adj_cross = any(
        abs(float(m[i, j])) > 1e-4 for i in range(1, n + 1) for j in range(i + 2, n + 1)
    )
    is_u_folded = (
        filter_kind == "coaxial_cavity"
        and (not is_box_grid)
        and (not is_cul_de_sac)
        and has_non_adj_cross
        and n >= 4
        and (n % 2 == 0)
    )
    cal_lengths = [
        invert_calibration(c_f0, center_freq_mhz - 0.5 * bandwidth_mhz * float(m[i, i]))
        for i in range(1, n + 1)
    ]
    if is_u_folded:
        # Orthogonal double-iris loading at U-turn corner cavities (R_{N/2}, R_{N/2+1}) shifts f0 upward ~10-12 MHz;
        # pre-lengthen corner rods slightly so all cavities align at first pass without colliding into top ceramic rings.
        mid = n // 2
        td_t_eff = (
            float(nom.top_diel.thickness_mm)
            if (nom.top_diel is not None and nom.top_diel.enabled)
            else 0.0
        )
        is_mmw_cal = cavity_width_mm < 5.0 or float(nom.cavity_height_mm) < 5.0
        min_clr_cal = 0.12 if is_mmw_cal else 0.5
        max_rod_l = max(0.5 if is_mmw_cal else 1.0, float(nom.cavity_height_mm) - td_t_eff - min_clr_cal)
        for corner_idx in (mid - 1, mid):
            cal_lengths[corner_idx] = min(max_rod_l, cal_lengths[corner_idx] + 0.09)
    min_cal_iris = min(1.5, max(0.30, cavity_width_mm * 0.16))
    cal_couplings = []
    for i in range(1, n):
        mv_seq = abs(float(m[i, i + 1]))
        if mv_seq <= 1e-5:
            cal_couplings.append(0.0)
            continue
        k_req = max(1e-4, mv_seq * fbw)
        if is_u_folded and i == n // 2:
            # 180-deg U-turn iris experiences ~6-8% H-field turn loss relative to straight-through calibration
            k_req = k_req / 0.93
        w_inv = invert_calibration(c_k, k_req)
        if filter_kind == "coaxial_cavity" and eff_channel_mode == "open_channel":
            max_post_span = max(
                float(nom.rod_diameter_mm),
                float(top_hat_diameter_mm)
                if top_hat_diameter_mm is not None and post_style in ("top_hat_disk", "stepped_sir")
                else float(nom.rod_diameter_mm),
            )
            cal_couplings.append(
                float(np.clip(w_inv, max_post_span + 0.25, max(max_post_span + 0.6, cavity_width_mm * 2.4)))
            )
        elif filter_kind == "coaxial_cavity":
            cal_couplings.append(float(np.clip(w_inv, min_cal_iris, max(min_cal_iris, cavity_width_mm * 0.85))))
        else:
            cal_couplings.append(w_inv)
    cross_pairs: list[list[int]] = []
    cross_dims: list[float] = []
    negative_cross_pairs: list[list[int]] = []
    # Include negative sequential links (e.g., negative vertical rungs in box/extended_box or
    # negative staggered pocket walls in cul_de_sac) so 3D CAD, HFSS, and ASM honor sign polarity.
    for i in range(1, n):
        if float(m[i, i + 1]) < -1e-5:
            negative_cross_pairs.append([i, i + 1])
    # Cross-coupling aperture physics scaling relative to main combline iris curve:
    # - reversed_post (interdigital upright+inverted): E & H couplings add constructively (~1.28x stronger)
    #   and do NOT suffer upright combline SIR E-H cancellation (cancel out sir_k_factor).
    # - capacitive_probe: couples via top flying E-probe rather than combline inductive iris (cancel out sir_k_factor).
    # - coupling_screw_window / inductive_iris: upright combline cross windows inherit sir_k_factor,
    #   with coupling_screw_window adding >=2.5 mm coupling tuning screw boost.
    cross_gain = 1.0
    if filter_kind == "coaxial_cavity":
        if cross_coupling_style == "reversed_post":
            cross_gain = 1.28 / max(1e-6, sir_k_factor)
        elif cross_coupling_style == "capacitive_probe":
            cross_gain = 1.0 / max(1e-6, sir_k_factor)
        elif cross_coupling_style == "coupling_screw_window":
            eff_cross_screw = max(2.5, screw_d)
            cross_gain = (1.0 + 0.045 * eff_cross_screw) / max(1e-6, 1.0 + 0.045 * screw_d)
    for i in range(1, n + 1):
        for j in range(i + 2, n + 1):
            raw_mv = float(m[i, j])
            mv = abs(raw_mv)
            if mv > 1e-5:
                cross_pairs.append([i, j])
                if raw_mv < 0.0:
                    negative_cross_pairs.append([i, j])
                if (is_box_grid or is_cul_de_sac) and raw_mv > 0.0:
                    # Positive box-grid / staggered cul-de-sac orthogonal wall uses standard inductive iris
                    pair_cross_gain = 1.0
                else:
                    pair_cross_gain = cross_gain
                if filter_kind == "coaxial_cavity" and cross_coupling_style == "interdigital_inline":
                    # Opposite-orientation pairs (odd |j-i|) match the 1.28x interdigital main curve;
                    # same-orientation pairs (even |j-i|) revert to 1.0x combline coupling.
                    pair_cross_gain = 1.0 if ((j - i) % 2 == 1) else (1.0 / 1.28)
                w_cross = invert_calibration(c_k, max(1e-4, (mv * fbw) / pair_cross_gain))
                if filter_kind == "coaxial_cavity":
                    max_cross_w = cavity_width_mm * (0.85 if ((is_box_grid or is_cul_de_sac) and raw_mv > 0.0) else 0.72)
                    w_cross = float(np.clip(w_cross, min_cal_iris, max(min_cal_iris, max_cross_w)))
                cross_dims.append(w_cross)

    qe_in_tgt = 1.0 / max(1e-6, fbw * float(m[0, 1]) ** 2)
    qe_out_tgt = 1.0 / max(1e-6, fbw * float(m[n, n + 1]) ** 2)
    cal_ports = [invert_calibration(c_qe, qe_in_tgt), invert_calibration(c_qe, qe_out_tgt)]

    layout_kind = (
        "box_grid"
        if is_box_grid
        else (
            "cul_de_sac"
            if is_cul_de_sac
            else (
                "u_folded"
                if is_u_folded
                else ("open_channel" if eff_channel_mode == "open_channel" else "inline")
            )
        )
    )
    init_dims: dict[str, Any] = {
        "resonator_lengths_mm": cal_lengths,
        "coupling_dims_mm": cal_couplings,
        "port_dims_mm": cal_ports,
        "channel_mode": eff_channel_mode,
        "layout_kind": layout_kind,
    }
    if negative_cross_pairs:
        init_dims["negative_cross_pairs"] = negative_cross_pairs
    if eff_channel_mode == "open_channel":
        init_dims["post_spacings_mm"] = list(cal_couplings)
        if end_wall_clearances_mm is not None and len(end_wall_clearances_mm) == 2:
            init_dims["end_wall_clearances_mm"] = [
                round(float(end_wall_clearances_mm[0]), 4),
                round(float(end_wall_clearances_mm[1]), 4),
            ]
        else:
            init_dims["end_wall_clearances_mm"] = [0.5 * cavity_width_mm, 0.5 * cavity_width_mm]
    if cross_pairs:
        init_dims["cross_pairs"] = cross_pairs
        init_dims["cross_dims_mm"] = cross_dims

    return CalibrationWizardResult(
        filter_kind=filter_kind,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        single_cavity_curve=c_f0,
        port_qe_curve=c_qe,
        coupling_k_curve=c_k,
        initial_dimensions=init_dims,
        estimated_qu=est_qu,
        iris_thickness_mm=t_iris,
        iris_coupling_screw_depth_mm=screw_d,
        cross_coupling_style=cross_coupling_style,
        channel_mode=eff_channel_mode,
        cross_coupling_k_curve=c_cross_k,
    )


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

        # Direction-preserving adaptive trust-region LM step (max 15% base per parameter)
        max_step = np.maximum(0.2, 0.15 * np.abs(x_base))
        if enable_margin_barrier:
            step = solve_margin_barrier_lm_step(
                b_mat,
                f_step_target,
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
                f_step_target,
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
