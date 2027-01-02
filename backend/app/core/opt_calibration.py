"""Physical-dimension <-> EM-parameter calibration curves and fine-EM surrogate.

Extracted from ``app.core.opt``. Zero-IO pure-function module with lazy SciPy import.
Re-exported by ``app.core.opt`` for 100% backward compatibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from app.core.coax_loading import TopDielectricRingSpec
from app.core.dimension import (
    CONDUCTIVITY_S_PER_M,
    dimension_coaxial_cavity,
    dimension_microstrip_coupled_line,
    effective_square_cavity_bore_mm,
    simulate_single_resonator_unit,
    solve_coaxial_rod_length_mm,
)
from app.core.dimension_unit_sim import (
    compute_coaxial_direct_tap_qe,
    compute_coaxial_inductive_iris_k,
    solve_coaxial_direct_tap_height_mm,
    solve_coaxial_iris_width_mm,
)
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix

FineEmModelKind = Literal["coaxial_cavity", "microstrip_hairpin"]


def PchipInterpolator(*args: Any, **kwargs: Any) -> Any:
    from scipy.interpolate import PchipInterpolator as _PchipInterpolator

    return _PchipInterpolator(*args, **kwargs)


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
    tuning_screw_diameter_mm: float = 3.0,
    tuning_screw_diameters_mm: tuple[float, ...] | None = None,
    tuning_screw_depth_mm: float = 0.0,
    tuning_screw_depths_mm: tuple[float, ...] | None = None,
    iris_thickness_mm: float | None = None,
    iris_coupling_screw_depth_mm: float = 0.0,
    cross_coupling_style: str = "capacitive_probe",
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall",
    tap_connection_style: Literal["integral_arm", "bent_pin"] = "integral_arm",
    tap_arm_width_mm: float | None = None,
    tap_arm_thickness_mm: float | None = None,
    tap_wall_clearance_mm: float | None = None,
    port_heights_mm: tuple[float, float] | None = None,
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
        td_t_eff = float(td_spec_eff.thickness_mm) if td_spec_eff is not None else 0.0
        min_air_clr = 0.08 if cavity_width_mm < 5.0 else 0.12
        screw_diams = (
            [float(v) for v in tuning_screw_diameters_mm]
            if (tuning_screw_diameters_mm is not None and len(tuning_screw_diameters_mm) == n)
            else [float(tuning_screw_diameter_mm)] * n
        )
        screw_depths = (
            [max(0.0, float(v)) for v in tuning_screw_depths_mm]
            if (tuning_screw_depths_mm is not None and len(tuning_screw_depths_mm) == n)
            else [max(0.0, float(tuning_screw_depth_mm))] * n
        )
        eff_hat_t_solve = (
            float(top_hat_thickness_mm)
            if (top_hat_thickness_mm is not None and float(top_hat_thickness_mm) > 0.0)
            else 3.0
        )
        # Self-coupling M_ii shifts cavity resonance by df = -(BW/2)*M_ii
        f_targets = [
            max(50.0, float(center_freq_mhz) * (1.0 - 0.5 * fbw * float(m[i, i])))
            for i in range(1, n + 1)
        ]

        def _solve_rods_at_height(cav_h_try: float) -> tuple[float, ...]:
            solved_cache: dict[tuple[float, float, float], float] = {}
            out_r: list[float] = []
            for idx_r in range(n):
                f_t = f_targets[idx_r]
                s_d = screw_diams[idx_r]
                s_dep = screw_depths[idx_r]
                key = (round(f_t, 6), round(s_d, 6), round(s_dep, 6))
                if key not in solved_cache:
                    solved_cache[key] = solve_coaxial_rod_length_mm(
                        f_t,
                        outer_diameter_mm=eff_outer_mm,
                        inner_diameter_mm=eff_rod_dia,
                        cavity_height_mm=cav_h_try,
                        post_cross_section=eff_post_xs,
                        post_style=post_style,
                        top_hat_diameter_mm=top_hat_diameter_mm,
                        top_hat_thickness_mm=eff_hat_t_solve,
                        hollow_bore_diameter_mm=hollow_bore_diameter_mm if post_style == "hollow_post" else None,
                        hollow_bore_depth_mm=hollow_bore_depth_mm if post_style == "hollow_post" else None,
                        tuning_screw_diameter_mm=s_d,
                        tuning_screw_depth_mm=s_dep,
                        top_diel=td_spec_eff,
                        cavity_width_mm=cavity_width_mm,
                    )
                out_r.append(float(solved_cache[key]))
            return tuple(out_r)

        if rod_lengths_mm is not None:
            if len(rod_lengths_mm) != n or any(not math.isfinite(v) or v <= 0.2 for v in rod_lengths_mm):
                raise ValueError(f"rod_lengths_mm must have length {n} with values > 0.2 mm.")
            rod_lengths = tuple(float(v) for v in rod_lengths_mm)
            l0 = float(np.mean(rod_lengths))
            eff_cav_h = (
                float(cavity_height_mm)
                if cavity_height_mm is not None
                else max(default_cav_h, max(rod_lengths) + td_t_eff + (0.25 if cavity_width_mm < 5.0 else 0.8))
            )
        elif cavity_height_mm is not None:
            eff_cav_h = float(cavity_height_mm)
            try:
                rod_lengths = _solve_rods_at_height(eff_cav_h)
            except ValueError:
                rod_lengths = tuple(
                    float(l0 * (1.0 + 0.5 * fbw * float(m[i, i]))) for i in range(1, n + 1)
                )
            l0 = float(np.mean(rod_lengths))
        else:
            mech_headroom = 0.25 if cavity_width_mm < 5.0 else 0.85
            screw_clr = 0.12 if cavity_width_mm < 5.0 else 0.25
            max_sc_need = max((sd + screw_clr for sd in screw_depths), default=0.0)
            eff_cav_h = max(default_cav_h, td_t_eff + max(mech_headroom, max_sc_need) + 0.5)
            try:
                rod_lengths = _solve_rods_at_height(eff_cav_h)
            except ValueError:
                qtr_max_mm = 299_792.458 / (4.0 * min(f_targets))
                eff_cav_h = round(
                    max(eff_cav_h, qtr_max_mm + td_t_eff + max(mech_headroom, max_sc_need) + 0.25),
                    3,
                )
                rod_lengths = _solve_rods_at_height(eff_cav_h)
            for _ in range(3):
                req_min_h = max(rod_lengths) + td_t_eff + max(mech_headroom, max_sc_need)
                if eff_cav_h >= req_min_h - 1e-9:
                    break
                eff_cav_h = round(req_min_h + (0.15 if cavity_width_mm < 5.0 else 0.55), 3)
                rod_lengths = _solve_rods_at_height(eff_cav_h)
            l0 = float(np.mean(rod_lengths))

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
        min_iris_mm = min(1.5, max(0.30, cavity_width_mm * 0.12))
        min_fin_mm = 0.20 if cavity_width_mm < 6.0 else 1.20
        max_main_iris_mm = min(
            cavity_width_mm * 0.90,
            max(min_iris_mm + 0.15, cavity_width_mm - min_fin_mm),
        )
        eff_iris_t_mm = (
            max(0.10, float(iris_thickness_mm))
            if iris_thickness_mm is not None
            else min(2.5, max(0.20, (2.0 / 24.0) * cavity_width_mm))
        )
        eff_iris_sc_d = max(0.0, float(iris_coupling_screw_depth_mm))
        has_non_adj_init = any(
            abs(float(m[i, j])) > 1e-4 for i in range(1, n + 1) for j in range(i + 2, n + 1)
        )
        is_u_folded_init = (
            (not is_box_grid)
            and (not is_cul_de_sac)
            and has_non_adj_init
            and n >= 4
            and (n % 2 == 0)
        )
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
                    iris_widths.append(float(np.clip(v, min_iris_mm, max_main_iris_mm)))
        else:
            iris_widths = []
            for i in range(1, n):
                if abs(float(m[i, i + 1])) <= 1e-6:
                    iris_widths.append(0.0)
                    continue
                k_ij = max(1e-4, abs(float(m[i, i + 1])) * fbw)
                if is_u_folded_init and i == n // 2:
                    k_ij = k_ij / 0.93
                w_mm = solve_coaxial_iris_width_mm(
                    k_ij,
                    cavity_width_mm=cavity_width_mm,
                    cavity_height_mm=eff_cav_h,
                    rod_diameter_mm=eff_rod_dia,
                    rod_length_mm=l0,
                    iris_thickness_mm=eff_iris_t_mm,
                    center_freq_mhz=center_freq_mhz,
                    cross_section=cross_section,
                    cavity_corner_radius_mm=cavity_corner_radius_mm,
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    top_hat_diameter_mm=eff_hat_d,
                    top_hat_thickness_mm=eff_hat_h if eff_hat_d is not None else None,
                    iris_coupling_screw_depth_mm=eff_iris_sc_d,
                    cross_coupling_style=cross_coupling_style,
                    min_iris_mm=min_iris_mm,
                    max_iris_mm=max_main_iris_mm,
                )
                iris_widths.append(w_mm)
        max_cross_iris_mm = min(
            max_main_iris_mm,
            cavity_width_mm * (0.90 if (is_box_grid or is_cul_de_sac) else 0.85),
        )
        if cross_dims_mm is not None and cross_pairs:
            if len(cross_dims_mm) != len(cross_pairs) or any(not math.isfinite(v) or v <= 0.2 for v in cross_dims_mm):
                raise ValueError(f"cross_dims_mm must have length {len(cross_pairs)} with values > 0.2 mm.")
            cross_dims = [float(np.clip(v, min_iris_mm, max_cross_iris_mm)) for v in cross_dims_mm]
        else:
            cross_dims = []
            for ci, cj in cross_pairs:
                raw_mc = float(m[ci, cj])
                k_c = max(1e-4, abs(raw_mc) * fbw)
                is_pos_ortho = (is_box_grid or is_cul_de_sac) and raw_mc > 0.0
                if is_pos_ortho:
                    wc_mm = solve_coaxial_iris_width_mm(
                        k_c,
                        cavity_width_mm=cavity_width_mm,
                        cavity_height_mm=eff_cav_h,
                        rod_diameter_mm=eff_rod_dia,
                        rod_length_mm=l0,
                        iris_thickness_mm=eff_iris_t_mm,
                        center_freq_mhz=center_freq_mhz,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section=eff_post_xs,
                        post_style=post_style,
                        top_hat_diameter_mm=eff_hat_d,
                        top_hat_thickness_mm=eff_hat_h if eff_hat_d is not None else None,
                        iris_coupling_screw_depth_mm=eff_iris_sc_d,
                        cross_coupling_style=cross_coupling_style,
                        min_iris_mm=min_iris_mm,
                        max_iris_mm=max_cross_iris_mm,
                    )
                elif cross_coupling_style == "capacitive_probe":
                    # Capacitive flying E-probe decouples from magnetic SIR stem/top-hat E-H cancellation
                    l_ref_probe = 0.21 * (299_792.458 / max(1.0, center_freq_mhz))
                    wc_mm = solve_coaxial_iris_width_mm(
                        k_c,
                        cavity_width_mm=cavity_width_mm,
                        cavity_height_mm=eff_cav_h,
                        rod_diameter_mm=eff_rod_dia,
                        rod_length_mm=l_ref_probe,
                        iris_thickness_mm=eff_iris_t_mm,
                        center_freq_mhz=center_freq_mhz,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section="circular",
                        post_style="straight_rod",
                        iris_coupling_screw_depth_mm=0.0,
                        cross_coupling_style="inductive_iris",
                        min_iris_mm=min_iris_mm,
                        max_iris_mm=min(max_cross_iris_mm, cavity_width_mm * 0.78),
                    )
                elif cross_coupling_style == "reversed_post":
                    wc_mm = solve_coaxial_iris_width_mm(
                        k_c / 1.28,
                        cavity_width_mm=cavity_width_mm,
                        cavity_height_mm=eff_cav_h,
                        rod_diameter_mm=eff_rod_dia,
                        rod_length_mm=l0,
                        iris_thickness_mm=eff_iris_t_mm,
                        center_freq_mhz=center_freq_mhz,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section=eff_post_xs,
                        post_style="straight_rod",
                        iris_coupling_screw_depth_mm=eff_iris_sc_d,
                        cross_coupling_style="inductive_iris",
                        min_iris_mm=min_iris_mm,
                        max_iris_mm=max_cross_iris_mm,
                    )
                elif cross_coupling_style == "coupling_screw_window":
                    wc_mm = solve_coaxial_iris_width_mm(
                        k_c,
                        cavity_width_mm=cavity_width_mm,
                        cavity_height_mm=eff_cav_h,
                        rod_diameter_mm=eff_rod_dia,
                        rod_length_mm=l0,
                        iris_thickness_mm=eff_iris_t_mm,
                        center_freq_mhz=center_freq_mhz,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section=eff_post_xs,
                        post_style=post_style,
                        top_hat_diameter_mm=eff_hat_d,
                        top_hat_thickness_mm=eff_hat_h if eff_hat_d is not None else None,
                        iris_coupling_screw_depth_mm=max(2.5, eff_iris_sc_d),
                        cross_coupling_style="coupling_screw_window",
                        min_iris_mm=min_iris_mm,
                        max_iris_mm=max_cross_iris_mm,
                    )
                elif cross_coupling_style == "interdigital_inline":
                    pair_style = "interdigital_inline" if ((cj - ci) % 2 == 1) else "inductive_iris"
                    wc_mm = solve_coaxial_iris_width_mm(
                        k_c,
                        cavity_width_mm=cavity_width_mm,
                        cavity_height_mm=eff_cav_h,
                        rod_diameter_mm=eff_rod_dia,
                        rod_length_mm=l0,
                        iris_thickness_mm=eff_iris_t_mm,
                        center_freq_mhz=center_freq_mhz,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section=eff_post_xs,
                        post_style=post_style,
                        top_hat_diameter_mm=eff_hat_d,
                        top_hat_thickness_mm=eff_hat_h if eff_hat_d is not None else None,
                        iris_coupling_screw_depth_mm=eff_iris_sc_d,
                        cross_coupling_style=pair_style,
                        min_iris_mm=min_iris_mm,
                        max_iris_mm=max_cross_iris_mm,
                    )
                else:
                    wc_mm = solve_coaxial_iris_width_mm(
                        k_c,
                        cavity_width_mm=cavity_width_mm,
                        cavity_height_mm=eff_cav_h,
                        rod_diameter_mm=eff_rod_dia,
                        rod_length_mm=l0,
                        iris_thickness_mm=eff_iris_t_mm,
                        center_freq_mhz=center_freq_mhz,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section=eff_post_xs,
                        post_style=post_style,
                        top_hat_diameter_mm=eff_hat_d,
                        top_hat_thickness_mm=eff_hat_h if eff_hat_d is not None else None,
                        iris_coupling_screw_depth_mm=eff_iris_sc_d,
                        cross_coupling_style="inductive_iris",
                        min_iris_mm=min_iris_mm,
                        max_iris_mm=max_cross_iris_mm,
                    )
                cross_dims.append(wc_mm)
        min_tap_mm = min(0.5, max(0.10, min(rod_lengths) * 0.12))
        if tap_heights_mm is not None:
            if len(tap_heights_mm) != 2 or any(not math.isfinite(v) or v <= 0.08 for v in tap_heights_mm):
                raise ValueError("tap_heights_mm must contain two finite values > 0.08 mm.")
            max_tap = max(min_tap_mm, min(min(rod_lengths) * 0.92, eff_cav_h - 0.15))
            h_in = float(np.clip(tap_heights_mm[0], min_tap_mm, max_tap))
            h_out = float(np.clip(tap_heights_mm[1], min_tap_mm, max_tap))
        else:
            # Unified coaxial direct-tap Qe inversion including horizontal radial arm
            # inductance L_arm (plus vertical Z-jog L_jog when port_heights_mm is stepped):
            qe_in = 1.0 / max(1e-6, fbw * float(m[0, 1] ** 2))
            qe_out = 1.0 / max(1e-6, fbw * float(m[n, n + 1] ** 2))
            max_tap_in = max(min_tap_mm, min(float(rod_lengths[0]) * 0.85, eff_cav_h - 0.15))
            max_tap_out = max(min_tap_mm, min(float(rod_lengths[-1]) * 0.85, eff_cav_h - 0.15))
            p_h_in = (
                float(port_heights_mm[0])
                if (port_heights_mm is not None and len(port_heights_mm) >= 2)
                else None
            )
            p_h_out = (
                float(port_heights_mm[1])
                if (port_heights_mm is not None and len(port_heights_mm) >= 2)
                else None
            )
            h_in = float(
                np.clip(
                    solve_coaxial_direct_tap_height_mm(
                        qe_in,
                        center_freq_mhz=center_freq_mhz,
                        outer_diameter_mm=cavity_width_mm,
                        inner_diameter_mm=eff_rod_dia,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section=eff_post_xs,
                        post_style=post_style,
                        rod_length_mm=float(rod_lengths[0]),
                        port_face=port_face,
                        port_height_mm=p_h_in,
                        tap_connection_style=tap_connection_style,
                        tap_arm_width_mm=tap_arm_width_mm,
                        tap_arm_thickness_mm=tap_arm_thickness_mm,
                        tap_wall_clearance_mm=tap_wall_clearance_mm,
                        min_tap_mm=min_tap_mm,
                        max_tap_mm=max_tap_in,
                    ),
                    min_tap_mm,
                    max_tap_in,
                )
            )
            h_out = float(
                np.clip(
                    solve_coaxial_direct_tap_height_mm(
                        qe_out,
                        center_freq_mhz=center_freq_mhz,
                        outer_diameter_mm=cavity_width_mm,
                        inner_diameter_mm=eff_rod_dia,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section=eff_post_xs,
                        post_style=post_style,
                        rod_length_mm=float(rod_lengths[-1]),
                        port_face=port_face,
                        port_height_mm=p_h_out,
                        tap_connection_style=tap_connection_style,
                        tap_arm_width_mm=tap_arm_width_mm,
                        tap_arm_thickness_mm=tap_arm_thickness_mm,
                        tap_wall_clearance_mm=tap_wall_clearance_mm,
                        min_tap_mm=min_tap_mm,
                        max_tap_mm=max_tap_out,
                    ),
                    min_tap_mm,
                    max_tap_out,
                )
            )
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
    t_iris = 0.0 if eff_channel_mode == "open_channel" else max(0.2, float(iris_thickness_mm))
    screw_d = 0.0 if eff_channel_mode == "open_channel" else max(0.0, float(iris_coupling_screw_depth_mm))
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
        iris_thickness_mm=t_iris if eff_channel_mode != "open_channel" else None,
        iris_coupling_screw_depth_mm=screw_d,
        cross_coupling_style=cross_coupling_style,
        port_face=port_face,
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
    all_active_couplings = list(active_seq_pairs) + list(active_cross_pairs)
    if not all_active_couplings:
        raise ValueError("Coupling matrix has no active inter-resonator couplings to calibrate.")
    ref_i, ref_j, ref_w = all_active_couplings[0]
    active_widths = [w_val for _, _, w_val in all_active_couplings]
    c_min_active = float(min(active_widths))
    c_max_active = float(max(active_widths))
    p0 = float(np.mean(nom.port_dims_mm))

    # 1. Single-cavity f0 sweep vs resonator length
    l_sweep = np.linspace(l0 * 0.88, l0 * 1.12, 9)
    sir_k_factor = 1.0
    sigma_h_cal = CONDUCTIVITY_S_PER_M.get((housing_material or "silver").lower(), 6.30e7)
    sigma_r_cal = CONDUCTIVITY_S_PER_M.get(
        (resonator_material or housing_material or "silver").lower(), sigma_h_cal
    )
    qu_mat_cal = (
        math.sqrt(0.5 * (sigma_h_cal + sigma_r_cal) / 6.30e7)
        * (1.03 if cross_section == "circular" else 1.0)
        * (0.96 if eff_post_xs == "square" else 1.0)
    )
    if filter_kind == "coaxial_cavity":
        td_t_sw = (
            float(nom.top_diel.thickness_mm)
            if (nom.top_diel is not None and nom.top_diel.enabled)
            else 0.0
        )
        min_air_sw = 0.08 if (cavity_width_mm < 5.0 or float(nom.cavity_height_mm) < 5.0) else 0.15
        max_l_sw = max(0.30, float(nom.cavity_height_mm) - td_t_sw - min_air_sw)
        l_sw_lo = max(0.20, min(l0 * 0.88, max_l_sw - 0.16))
        l_sw_hi = min(max_l_sw, max(l_sw_lo + 0.08, l0 * 1.10))
        l_sweep = np.linspace(l_sw_lo, l_sw_hi, 11)
        f0_vals: list[float] = []
        eff_hat_t_cal = float(top_hat_thickness_mm) if top_hat_thickness_mm is not None else 3.0
        for lv in l_sweep:
            try:
                u_lv = simulate_single_resonator_unit(
                    "coaxial",
                    material=housing_material,
                    resonator_material=resonator_material,
                    num_points=41,
                    outer_diameter_mm=float(nom.cavity_width_mm),
                    inner_diameter_mm=float(nom.rod_diameter_mm),
                    rod_length_mm=float(lv),
                    cavity_height_mm=float(nom.cavity_height_mm),
                    cross_section=cross_section,
                    cavity_corner_radius_mm=cavity_corner_radius_mm,
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    top_hat_diameter_mm=top_hat_diameter_mm,
                    top_hat_thickness_mm=eff_hat_t_cal,
                    hollow_bore_diameter_mm=hollow_bore_diameter_mm if post_style == "hollow_post" else None,
                    hollow_bore_depth_mm=hollow_bore_depth_mm if post_style == "hollow_post" else None,
                    top_diel=nom.top_diel,
                )
                f0_vals.append(float(u_lv.f_res_mhz))
            except ValueError:
                f0_vals.append(float(center_freq_mhz * (1.0 - 1.04 * (float(lv) - l0) / max(l0, 0.25))))
        f0_sweep = np.asarray(f0_vals, dtype=np.float64)
        if not np.all(np.diff(f0_sweep) < 0.0):
            f0_sweep = center_freq_mhz * (1.0 - 1.04 * (l_sweep - l0) / max(l0, 0.25))

    def _build_coax_port_qe_sweep(rod_d_qe: float) -> tuple[np.ndarray, np.ndarray]:
        qtr_wave_cal = 299_792.458 / (4.0 * max(1.0, float(center_freq_mhz)))
        h_max_raw = min(0.85 * l0, 0.92 * qtr_wave_cal, float(nom.cavity_height_mm) - 0.15)
        h_lo_raw = min(0.5, max(0.08, min(0.12 * l0, 0.20 * max(h_max_raw, 0.15))))
        h_hi_raw = max(h_lo_raw + 0.08, h_max_raw)
        dense_p = np.linspace(h_lo_raw, h_hi_raw, 65, dtype=np.float64)
        dense_qe = np.array(
            [
                compute_coaxial_direct_tap_qe(
                    float(pv),
                    center_freq_mhz=center_freq_mhz,
                    outer_diameter_mm=cavity_width_mm,
                    inner_diameter_mm=rod_d_qe,
                    cross_section=cross_section,
                    cavity_corner_radius_mm=cavity_corner_radius_mm,
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    rod_length_mm=l0,
                    port_face=port_face,
                )
                for pv in dense_p
            ],
            dtype=np.float64,
        )
        stop_idx = len(dense_p) - 1
        for k_idx in range(len(dense_qe) - 1):
            if float(dense_qe[k_idx + 1]) >= float(dense_qe[k_idx]) - 1e-9:
                stop_idx = k_idx
                break
        stop_idx = max(3, stop_idx)
        p_sw = np.linspace(float(dense_p[0]), float(dense_p[stop_idx]), 17, dtype=np.float64)
        q_sw = np.array(
            [
                compute_coaxial_direct_tap_qe(
                    float(pv),
                    center_freq_mhz=center_freq_mhz,
                    outer_diameter_mm=cavity_width_mm,
                    inner_diameter_mm=rod_d_qe,
                    cross_section=cross_section,
                    cavity_corner_radius_mm=cavity_corner_radius_mm,
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    rod_length_mm=l0,
                    port_face=port_face,
                )
                for pv in p_sw
            ],
            dtype=np.float64,
        )
        return p_sw, q_sw

    if filter_kind == "coaxial_cavity" and eff_channel_mode == "open_channel":
        eff_rod_d = float(nom.rod_diameter_mm)
        p_sweep, qe_sweep = _build_coax_port_qe_sweep(eff_rod_d)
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
                    num_points=41,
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
        eff_rod_d_cal = float(rod_diameter_mm) if rod_diameter_mm is not None else float(nom.rod_diameter_mm)
        p_sweep, qe_sweep = _build_coax_port_qe_sweep(eff_rod_d_cal)
        min_fin_cal = 0.20 if cavity_width_mm < 6.0 else 1.20
        max_iris_cal = min(
            cavity_width_mm * 0.90,
            max(0.45, cavity_width_mm - min_fin_cal),
        )
        c_lo = min(1.5, max(0.30, cavity_width_mm * 0.12))
        c_hi = max(c_lo + 0.20, max_iris_cal)
        c_sweep = np.linspace(c_lo, c_hi, 17)
        if cross_coupling_style != "interdigital_inline" and post_style in (
            "stepped_sir",
            "t_shaped_sir",
            "top_hat_disk",
        ):
            eff_hat_d_cal = (
                float(top_hat_diameter_mm)
                if top_hat_diameter_mm is not None
                else eff_rod_d_cal * (1.48 if post_style in ("stepped_sir", "t_shaped_sir") else 1.65)
            )
            hat_excess = max(0.0, (eff_hat_d_cal - eff_rod_d_cal) / max(cavity_width_mm, 1.0))
            if post_style == "t_shaped_sir":
                hat_excess *= 0.72
            sq_mult = 1.12 if eff_post_xs == "square" else 1.0
            eta_e = min(0.45, 1.15 * hat_excess * sq_mult)
            if top_hat_thickness_mm is not None and l0 > 0.25:
                eta_e = min(0.48, eta_e * (0.90 + 0.35 * min(1.0, float(top_hat_thickness_mm) / l0)))
            screw_ref_h = min(30.0, max(0.5, float(nom.cavity_height_mm)))
            shield = min(0.55, 3.3 * (screw_d / screw_ref_h))
            sir_k_factor = max(0.52, 1.0 - eta_e * (1.0 - shield))
        k_sweep = np.array(
            [
                compute_coaxial_inductive_iris_k(
                    float(wv),
                    cavity_width_mm=cavity_width_mm,
                    cavity_height_mm=float(nom.cavity_height_mm),
                    rod_diameter_mm=eff_rod_d_cal,
                    rod_length_mm=l0,
                    iris_thickness_mm=t_iris,
                    center_freq_mhz=center_freq_mhz,
                    cross_section=cross_section,
                    cavity_corner_radius_mm=cavity_corner_radius_mm,
                    post_cross_section=eff_post_xs,
                    post_style=post_style,
                    top_hat_diameter_mm=top_hat_diameter_mm,
                    top_hat_thickness_mm=top_hat_thickness_mm,
                    iris_coupling_screw_depth_mm=screw_d,
                    cross_coupling_style=cross_coupling_style,
                )
                for wv in c_sweep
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
                    num_points=41,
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
    min_cal_iris = min(1.5, max(0.30, cavity_width_mm * 0.12))
    min_fin_inv = 0.20 if cavity_width_mm < 6.0 else 1.20
    max_cal_iris = min(
        cavity_width_mm * 0.90,
        max(min_cal_iris + 0.15, cavity_width_mm - min_fin_inv),
    )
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
            cal_couplings.append(float(np.clip(w_inv, min_cal_iris, max_cal_iris)))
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
    # - capacitive_probe: couples via top flying E-probe rather than combline inductive iris (post-style invariant).
    # - coupling_screw_window / inductive_iris: upright combline cross windows inherit sir_k_factor,
    #   with coupling_screw_window adding >=2.5 mm coupling tuning screw boost.
    screw_ref_cross = min(30.0, max(0.5, float(nom.cavity_height_mm)))
    cross_gain = 1.0
    if filter_kind == "coaxial_cavity":
        if cross_coupling_style == "reversed_post":
            cross_gain = 1.28 / max(1e-6, sir_k_factor)
        elif cross_coupling_style == "capacitive_probe":
            cross_gain = 1.0 / max(1e-6, sir_k_factor)
        elif cross_coupling_style == "coupling_screw_window":
            eff_cross_screw = max(2.5, screw_d)
            cross_gain = (1.0 + 1.35 * (eff_cross_screw / screw_ref_cross)) / max(
                1e-6, 1.0 + 1.35 * (screw_d / screw_ref_cross)
            )
    for i in range(1, n + 1):
        for j in range(i + 2, n + 1):
            raw_mv = float(m[i, j])
            mv = abs(raw_mv)
            if mv > 1e-5:
                cross_pairs.append([i, j])
                if raw_mv < 0.0:
                    negative_cross_pairs.append([i, j])
                is_pos_ortho = (is_box_grid or is_cul_de_sac) and raw_mv > 0.0
                if filter_kind == "coaxial_cavity" and eff_channel_mode != "open_channel" and (
                    cross_coupling_style == "capacitive_probe" and not is_pos_ortho
                ):
                    l_ref_probe = 0.21 * (299_792.458 / max(1.0, center_freq_mhz))
                    w_cross = solve_coaxial_iris_width_mm(
                        max(1e-4, mv * fbw),
                        cavity_width_mm=cavity_width_mm,
                        cavity_height_mm=float(nom.cavity_height_mm),
                        rod_diameter_mm=float(nom.rod_diameter_mm),
                        rod_length_mm=l_ref_probe,
                        iris_thickness_mm=t_iris,
                        center_freq_mhz=center_freq_mhz,
                        cross_section=cross_section,
                        cavity_corner_radius_mm=cavity_corner_radius_mm,
                        post_cross_section="circular",
                        post_style="straight_rod",
                        iris_coupling_screw_depth_mm=0.0,
                        cross_coupling_style="inductive_iris",
                        min_iris_mm=min_cal_iris,
                        max_iris_mm=min(max_cal_iris, cavity_width_mm * 0.78),
                    )
                else:
                    pair_cross_gain = 1.0 if is_pos_ortho else cross_gain
                    if filter_kind == "coaxial_cavity" and cross_coupling_style == "interdigital_inline":
                        pair_cross_gain = 1.0 if ((j - i) % 2 == 1) else (1.0 / 1.28)
                    w_cross = invert_calibration(c_k, max(1e-4, (mv * fbw) / pair_cross_gain))
                    if filter_kind == "coaxial_cavity":
                        max_cross_w = min(
                            max_cal_iris,
                            cavity_width_mm * (0.90 if is_pos_ortho else 0.85),
                        )
                        w_cross = float(np.clip(w_cross, min_cal_iris, max(min_cal_iris, max_cross_w)))
                cross_dims.append(w_cross)

    qe_in_tgt = 1.0 / max(1e-6, fbw * float(m[0, 1]) ** 2)
    qe_out_tgt = 1.0 / max(1e-6, fbw * float(m[n, n + 1]) ** 2)
    cal_ports = [invert_calibration(c_qe, qe_in_tgt), invert_calibration(c_qe, qe_out_tgt)]
    if filter_kind == "coaxial_cavity":
        min_cal_tap = min(0.5, max(0.10, min(cal_lengths) * 0.12))
        max_cal_tap_in = max(min_cal_tap, min(float(cal_lengths[0]) * 0.85, float(nom.cavity_height_mm) - 0.15))
        max_cal_tap_out = max(min_cal_tap, min(float(cal_lengths[-1]) * 0.85, float(nom.cavity_height_mm) - 0.15))
        cal_ports = [
            float(np.clip(cal_ports[0], min_cal_tap, max_cal_tap_in)),
            float(np.clip(cal_ports[1], min_cal_tap, max_cal_tap_out)),
        ]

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
