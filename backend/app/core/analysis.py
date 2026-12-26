"""Phase 2 pure-function RF engineering analysis suite (Zero-IO).

Provides:
- Time-domain impulse / TDR response via windowed IFFT
- Vectorized Monte Carlo tolerance & yield analysis (deterministic seed)
- Coupled-resonator stored energy / voltage distribution & peak power handling
- Thermal drift (CTE) frequency-shift simulation
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.core.coax_loading import TopDielectricRingSpec, recommend_top_dielectric_ring_dims
from app.core.matrix import CouplingMatrix, shift_matrix
from app.core.response import (
    FilterMode,
    SimulationResult,
    _solve_linear_batch_safe,
    bandpass_to_lowpass_omega,
    simulate_coupling_matrix,
    solve_port_columns_schur_eigh,
    solve_s_params_batch_schur_eigh,
)

WindowKind = Literal["hann", "blackman", "rect"]


@dataclass(frozen=True)
class SpecMaskRule:
    """Frequency-domain pass/fail mask segment."""

    parameter: Literal["s11", "s21"]
    f_start_mhz: float
    f_stop_mhz: float
    limit_db: float
    comparator: Literal["le", "ge"]  # "le": value <= limit_db; "ge": value >= limit_db


@dataclass(frozen=True)
class TimeDomainResult:
    """Impulse / TDR response derived from band-limited S-parameters."""

    time_ns: np.ndarray
    h11_db: np.ndarray
    h21_db: np.ndarray
    h11_mag: np.ndarray
    h21_mag: np.ndarray
    peak_delay_ns: float
    time_resolution_ns: float
    max_unambiguous_ns: float


@dataclass(frozen=True)
class MonteCarloResult:
    """Statistical envelope and yield summary across perturbed coupling matrices."""

    num_samples: int
    passed_count: int
    yield_pct: float
    seed: int
    freq_mhz: np.ndarray
    s11_p05_db: np.ndarray
    s11_p50_db: np.ndarray
    s11_p95_db: np.ndarray
    s11_worst_db: np.ndarray
    s21_p05_db: np.ndarray
    s21_p50_db: np.ndarray
    s21_p95_db: np.ndarray
    s21_worst_db: np.ndarray


@dataclass(frozen=True)
class PowerHandlingResult:
    """Per-resonator stored energy, normalized voltage, and field-level RF breakdown metrics."""

    freq_mhz: np.ndarray
    resonator_labels: tuple[str, ...]
    # Shape: (N, num_f) normalized voltage amplitude |v_k| for 1 W incident power
    voltage_norm_curves: np.ndarray
    peak_voltage_norm: tuple[float, ...]
    peak_energy_nj_per_w: tuple[float, ...]
    peak_freq_mhz: tuple[float, ...]
    bottleneck_resonator: str
    max_voltage_norm: float
    estimated_peak_power_factor: float
    # Field-level RF breakdown & vacuum multipactor metrics (Wave E2)
    resonator_gap_mm: float = 2.0
    ambient_pressure_torr: float = 760.0
    peak_voltage_v_at_1w: float = 0.0
    peak_efield_v_per_m_at_1w: float = 0.0
    air_breakdown_efield_v_per_m: float = 3.0e6
    estimated_air_breakdown_power_w: float = 0.0
    multipactor_fd_ghz_mm: float = 0.0
    multipactor_susceptible: bool = False
    estimated_multipactor_power_w: float = 0.0


@dataclass(frozen=True)
class CavityThermalMaterial:
    """Handbook thermal & RF electrical properties for common cavity filter materials (20-100 C)."""

    id: str
    name: str
    grade: str
    cte_ppm_per_c: float
    thermal_conductivity_w_mk: float
    bulk_conductivity_s_m: float
    surface_conductivity_s_m: float
    tcr_per_c: float
    density_g_cm3: float
    silver_plated: bool
    notes: str
    is_composite_estimate: bool = False


CAVITY_THERMAL_MATERIALS: tuple[CavityThermalMaterial, ...] = (
    CavityThermalMaterial(
        id="aluminum_6061",
        name="铝合金 6061-T6 (镀银)",
        grade="Al 6061-T6 (Ag-plated)",
        cte_ppm_per_c=23.6,
        thermal_conductivity_w_mk=167.0,
        bulk_conductivity_s_m=2.50e7,
        surface_conductivity_s_m=6.30e7,
        tcr_per_c=0.0038,
        density_g_cm3=2.70,
        silver_plated=True,
        notes="机加工腔体主力材料，轻质低成本，内腔镀银提升 Q_u（ASM 20-100°C）",
    ),
    CavityThermalMaterial(
        id="aluminum_pure",
        name="纯铝 1060 / 1100 (裸铝)",
        grade="Al 1060 / 1100",
        cte_ppm_per_c=23.1,
        thermal_conductivity_w_mk=234.0,
        bulk_conductivity_s_m=3.54e7,
        surface_conductivity_s_m=3.54e7,
        tcr_per_c=0.00429,
        density_g_cm3=2.70,
        silver_plated=False,
        notes="高导热纯铝基体，常用于裸铝测试腔体或高散热外壳（NIST 20°C）",
    ),
    CavityThermalMaterial(
        id="aluminum_diecast",
        name="压铸铝 ADC12 / A380 (镀银)",
        grade="ADC12 / A380 (Ag-plated)",
        cte_ppm_per_c=21.0,
        thermal_conductivity_w_mk=96.2,
        bulk_conductivity_s_m=1.80e7,
        surface_conductivity_s_m=6.30e7,
        tcr_per_c=0.0038,
        density_g_cm3=2.74,
        silver_plated=True,
        notes="5G/基站大批量压铸腔体主力材料，CTE 略低于 6061，内壁镀银",
    ),
    CavityThermalMaterial(
        id="red_copper",
        name="紫铜 T2 / 无氧铜 C10100",
        grade="C10100 OFHC / T2 Cu",
        cte_ppm_per_c=16.5,
        thermal_conductivity_w_mk=391.0,
        bulk_conductivity_s_m=5.80e7,
        surface_conductivity_s_m=5.80e7,
        tcr_per_c=0.00393,
        density_g_cm3=8.94,
        silver_plated=False,
        notes="高 Q_u 紫铜/无氧铜谐振杆与腔体，导热导电极佳，频漂比铝低约 30%（IEC/NIST）",
    ),
    CavityThermalMaterial(
        id="brass",
        name="黄铜 H62 / C26000 (铜合金)",
        grade="H62 / C26000 Brass",
        cte_ppm_per_c=19.9,
        thermal_conductivity_w_mk=120.0,
        bulk_conductivity_s_m=1.59e7,
        surface_conductivity_s_m=1.59e7,
        tcr_per_c=0.0015,
        density_g_cm3=8.53,
        silver_plated=False,
        notes="易切削铜锌合金，常用于腔体原型、调谐螺钉与连接器基体（实用常镀银）",
    ),
    CavityThermalMaterial(
        id="invar_36",
        name="因瓦合金 Invar 36 (镀银)",
        grade="Invar 36 Fe-36Ni (Ag-plated)",
        cte_ppm_per_c=1.2,
        thermal_conductivity_w_mk=10.5,
        bulk_conductivity_s_m=1.22e6,
        surface_conductivity_s_m=6.30e7,
        tcr_per_c=0.0038,
        density_g_cm3=8.05,
        silver_plated=True,
        notes="星载/窄带超稳频腔体标杆材料，温漂比铝低约 20 倍，需内壁镀银",
    ),
    CavityThermalMaterial(
        id="titanium_ti6al4v",
        name="钛合金 Ti-6Al-4V (镀银)",
        grade="Ti-6Al-4V Gr.5 (Ag-plated)",
        cte_ppm_per_c=8.6,
        thermal_conductivity_w_mk=6.7,
        bulk_conductivity_s_m=5.80e5,
        surface_conductivity_s_m=6.30e7,
        tcr_per_c=0.0038,
        density_g_cm3=4.43,
        silver_plated=True,
        notes="航空航天轻质中低膨胀腔体，密度约因瓦一半，需内壁镀银",
    ),
    CavityThermalMaterial(
        id="stainless_304",
        name="不锈钢 304 (镀银)",
        grade="SUS304 (Ag-plated)",
        cte_ppm_per_c=17.3,
        thermal_conductivity_w_mk=16.2,
        bulk_conductivity_s_m=1.39e6,
        surface_conductivity_s_m=6.30e7,
        tcr_per_c=0.0038,
        density_g_cm3=8.00,
        silver_plated=True,
        notes="高刚性壳体或调谐螺杆基体，CTE 接近紫铜，内壁需镀银降损",
    ),
    CavityThermalMaterial(
        id="al_invar_comp",
        name="铝腔 + 因瓦杆 (估算温补组合)",
        grade="Composite Estimate (6061 Housing + Invar Rod)",
        cte_ppm_per_c=3.5,
        thermal_conductivity_w_mk=167.0,
        bulk_conductivity_s_m=2.50e7,
        surface_conductivity_s_m=6.30e7,
        tcr_per_c=0.0038,
        density_g_cm3=2.70,
        silver_plated=True,
        notes=(
            "工程估算组合（非单一手册材料）：等效 CTE 3.5 ppm/°C 为典型双金属补偿假设值，"
            "导热/密度按 6061 壳体参考，表面电导率按镀银层参考，实际值取决于腔杆结构比例"
        ),
        is_composite_estimate=True,
    ),
)

_CAVITY_THERMAL_MATERIALS_BY_ID: dict[str, CavityThermalMaterial] = {
    mat.id: mat for mat in CAVITY_THERMAL_MATERIALS
}


def get_cavity_thermal_material(material_id: str) -> CavityThermalMaterial:
    """Look up a cavity thermal material preset by ID."""
    mat = _CAVITY_THERMAL_MATERIALS_BY_ID.get(material_id)
    if mat is None:
        valid = ", ".join(_CAVITY_THERMAL_MATERIALS_BY_ID)
        raise ValueError(f"Unknown thermal material_id '{material_id}'. Valid options: {valid}.")
    return mat


@dataclass(frozen=True)
class ThermalDriftResult:
    """Thermal frequency drift responses at nominal and shifted temperatures."""

    cte_ppm_per_c: float
    delta_temp_c: float
    freq_shift_mhz: float
    delta_omega: float
    nominal: SimulationResult
    shifted: SimulationResult
    nominal_passband_rl_db: float
    shifted_passband_rl_db: float
    material_id: str | None = None
    tcr_per_c: float = 0.0
    q_scale_factor: float = 1.0
    nominal_passband_il_db: float = 0.0
    shifted_passband_il_db: float = 0.0


def _build_loss_diag(
    order: int,
    unloaded_q: float | Sequence[float] | None,
    fbw: float,
) -> np.ndarray:
    """Build port termination + resonator unloaded-Q loss diagonal with strict length checks."""
    r_diag = np.zeros(order + 2, dtype=np.complex128)
    r_diag[0] = 1.0
    r_diag[-1] = 1.0
    if unloaded_q is None:
        return r_diag
    if not (math.isfinite(fbw) and fbw > 0.0):
        raise ValueError(f"Fractional bandwidth must be finite and positive, got {fbw}.")
    if isinstance(unloaded_q, (int, float)):
        q_val = float(unloaded_q)
        if not (math.isfinite(q_val) and q_val > 0.0):
            raise ValueError(f"unloaded_q must be finite and positive, got {unloaded_q}.")
        loss = 1.0 / (fbw * q_val)
        if not math.isfinite(loss):
            raise ValueError("Computed loss factor overflowed; increase bandwidth or unloaded_q.")
        r_diag[1 : order + 1] = loss
    else:
        q_list = [float(q) for q in unloaded_q]
        if len(q_list) != order:
            raise ValueError(
                f"Non-uniform unloaded_q length ({len(q_list)}) must match filter order ({order})."
            )
        for idx, q_val in enumerate(q_list):
            if not (math.isfinite(q_val) and q_val > 0.0):
                raise ValueError(f"unloaded_q[{idx}] must be finite and positive, got {q_val}.")
        losses = 1.0 / (fbw * np.asarray(q_list, dtype=np.float64))
        if not np.all(np.isfinite(losses)):
            raise ValueError("Computed non-uniform loss factor overflowed.")
        r_diag[1 : order + 1] = losses
    return r_diag


def compute_time_domain(
    sim: SimulationResult,
    window: WindowKind = "hann",
    zero_pad_factor: int = 4,
) -> TimeDomainResult:
    """Compute time-domain reflection h11(t) and transmission h21(t) impulse responses.

    Requires a uniformly spaced frequency grid.
    """
    n_f = len(sim.freq_mhz)
    if n_f < 8:
        raise ValueError("Time-domain transform requires at least 8 frequency points.")
    if zero_pad_factor < 1 or zero_pad_factor > 16:
        raise ValueError("zero_pad_factor must be between 1 and 16.")

    diffs = np.diff(sim.freq_mhz)
    df_mhz = float(np.median(diffs))
    if not (math.isfinite(df_mhz) and df_mhz > 0.0):
        raise ValueError("Frequency axis must have positive step size.")
    max_rel_dev = float(np.max(np.abs(diffs - df_mhz)) / df_mhz)
    if max_rel_dev > 1e-4:
        raise ValueError(
            f"Time-domain IFFT requires a uniformly spaced frequency grid "
            f"(max relative step deviation = {max_rel_dev:.3e})."
        )
    df_hz = df_mhz * 1e6

    is_lowpass_baseband = float(sim.freq_mhz[0]) <= 0.25 * df_mhz

    if is_lowpass_baseband:
        # Baseband lowpass spectrum starts at DC (0 Hz): use a DC-centered half-window
        # (peak = 1.0 at DC, tapering smoothly to 0 at f_max) and conjugate-symmetric irfft!
        n_sym = 2 * n_f - 1
        if window == "hann":
            win = np.hanning(n_sym)[n_f - 1 :]
        elif window == "blackman":
            win = np.blackman(n_sym)[n_f - 1 :]
        elif window == "rect":
            win = np.ones(n_f, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported window '{window}'.")
        # Two-sided weight sum (DC counted once, positive & mirrored negative bins counted twice)
        win_sum = float(win[0] + 2.0 * np.sum(win[1:]))
        win_norm = win / max(win_sum / n_sym, 1e-15)
        n_fft = 1 << math.ceil(math.log2(n_sym * zero_pad_factor))
        # Remove constant Cameron N+2 DC inverter phase (e.g. S21(0) = +-j for even N - n_fz)
        # so baseband spectra satisfy Hermitian symmetry before irfft instead of dropping Im(S(0)).
        s11_bb = (
            sim.s11 * np.exp(-1j * np.angle(sim.s11[0]))
            if abs(sim.s11[0]) > 1e-9
            else sim.s11
        )
        s21_bb = (
            sim.s21 * np.exp(-1j * np.angle(sim.s21[0]))
            if abs(sim.s21[0]) > 1e-9
            else sim.s21
        )
        h11 = np.fft.irfft(s11_bb * win_norm, n=n_fft) * (n_fft / n_sym)
        h21 = np.fft.irfft(s21_bb * win_norm, n=n_fft) * (n_fft / n_sym)
        eff_bw_hz = n_sym * df_hz
    else:
        if window == "hann":
            win = np.hanning(n_f)
        elif window == "blackman":
            win = np.blackman(n_f)
        elif window == "rect":
            win = np.ones(n_f, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported window '{window}'.")

        # Normalize window coherent gain so impulse peak reflects true amplitude
        win_norm = win / (np.mean(win) + 1e-15)
        n_fft = 1 << math.ceil(math.log2(n_f * zero_pad_factor))

        h11 = np.fft.ifft(sim.s11 * win_norm, n=n_fft) * (n_fft / n_f)
        h21 = np.fft.ifft(sim.s21 * win_norm, n=n_fft) * (n_fft / n_f)
        eff_bw_hz = n_f * df_hz

    # Keep causal half [0, T_max/2]
    half = n_fft // 2
    dt_ns = (1.0 / (n_fft * df_hz)) * 1e9
    time_ns = np.arange(half, dtype=np.float64) * dt_ns

    h11_mag = np.abs(h11[:half])
    h21_mag = np.abs(h21[:half])
    floor = 1e-12
    h11_db = 20.0 * np.log10(np.maximum(h11_mag, floor))
    h21_db = 20.0 * np.log10(np.maximum(h21_mag, floor))

    peak_idx = int(np.argmax(h21_mag))
    peak_delay_ns = float(time_ns[peak_idx])
    time_res_ns = (1.0 / eff_bw_hz) * 1e9
    max_unambig_ns = (1.0 / (2.0 * df_hz)) * 1e9

    return TimeDomainResult(
        time_ns=time_ns,
        h11_db=h11_db,
        h21_db=h21_db,
        h11_mag=h11_mag,
        h21_mag=h21_mag,
        peak_delay_ns=peak_delay_ns,
        time_resolution_ns=time_res_ns,
        max_unambiguous_ns=max_unambig_ns,
    )


def run_monte_carlo(
    cm: CouplingMatrix,
    center_freq_mhz: float = 2400.0,
    bandwidth_mhz: float = 100.0,
    num_samples: int = 500,
    freq_tol_mhz: float = 0.5,
    coupling_tol_pct: float = 1.0,
    unloaded_q: float | Sequence[float] | None = None,
    num_points: int = 151,
    span_factor: float = 3.0,
    masks: Sequence[SpecMaskRule] = (),
    seed: int = 42,
    filter_type: FilterMode = "bandpass",
) -> MonteCarloResult:
    """Vectorized Monte Carlo tolerance and manufacturing yield simulation."""
    if num_samples < 10 or num_samples > 5000:
        raise ValueError("num_samples must be between 10 and 5000.")
    if not (math.isfinite(freq_tol_mhz) and freq_tol_mhz >= 0.0):
        raise ValueError("freq_tol_mhz must be finite and non-negative.")
    if not (math.isfinite(coupling_tol_pct) and coupling_tol_pct >= 0.0):
        raise ValueError("coupling_tol_pct must be finite and non-negative.")

    base_sim = simulate_coupling_matrix(
        cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        num_points=num_points,
        span_factor=span_factor,
        unloaded_q=unloaded_q,
        filter_type=filter_type,
    )
    f_arr = base_sim.freq_mhz
    w_arr = base_sim.omega_norm
    n = cm.order
    n2 = n + 2
    num_f = len(w_arr)

    # Pre-build termination + loss diagonal with strict order validation
    fbw = (bandwidth_mhz / center_freq_mhz) if filter_type == "bandpass" else 1.0
    r_diag = _build_loss_diag(n, unloaded_q, fbw)

    rng = np.random.default_rng(seed)
    m0 = cm.matrix

    # Perturb diagonal self-couplings for bandpass (delta_Mii = 2 * delta_f / BW).
    # For lowpass prototypes (Omega = f / BW), real LC sections have zero frequency-invariant
    # DC reactance (M_ii == 0); cutoff tolerance scales reactive couplings (sigma_f = df / BW)
    # instead of injecting non-physical DC loss/reflection.
    sigma_diag = (2.0 * freq_tol_mhz / bandwidth_mhz) if filter_type == "bandpass" else 0.0
    sigma_cpl = coupling_tol_pct / 100.0
    sigma_lpf_f = (freq_tol_mhz / bandwidth_mhz) if filter_type == "lowpass" else 0.0

    m_samples = np.broadcast_to(m0, (num_samples, n2, n2)).copy()
    if sigma_diag > 0.0:
        diag_noise = rng.normal(0.0, sigma_diag, size=(num_samples, n))
        idx = np.arange(1, n + 1)
        m_samples[:, idx, idx] += diag_noise

    eff_cpl_sigma = math.hypot(sigma_cpl, sigma_lpf_f)
    if eff_cpl_sigma > 0.0:
        tri_r, tri_c = np.triu_indices(n2, k=1)
        nz_mask = np.abs(m0[tri_r, tri_c]) > 1e-9
        nz_r = tri_r[nz_mask]
        nz_c = tri_c[nz_mask]
        if nz_r.size > 0:
            scale = 1.0 + rng.normal(0.0, eff_cpl_sigma, size=(num_samples, nz_r.size))
            vals = m0[nz_r, nz_c][None, :] * scale
            m_samples[:, nz_r, nz_c] = vals
            m_samples[:, nz_c, nz_r] = vals

    # Default passband return-loss mask if none provided: |Omega| <= 0.95 -> S11 <= -15 dB
    active_masks = list(masks)
    if not active_masks:
        if filter_type == "bandpass":
            active_masks.append(
                SpecMaskRule(
                    parameter="s11",
                    f_start_mhz=center_freq_mhz - 0.45 * bandwidth_mhz,
                    f_stop_mhz=center_freq_mhz + 0.45 * bandwidth_mhz,
                    limit_db=-15.0,
                    comparator="le",
                )
            )
        else:
            active_masks.append(
                SpecMaskRule(
                    parameter="s11",
                    f_start_mhz=0.0,
                    f_stop_mhz=0.9 * bandwidth_mhz,
                    limit_db=-15.0,
                    comparator="le",
                )
            )

    # Validate all masks BEFORE running batch solves (reject reversed, uncovered, or partially out-of-band masks)
    f_lo = float(f_arr[0])
    f_hi = float(f_arr[-1])
    for rule in active_masks:
        if not (math.isfinite(rule.f_start_mhz) and math.isfinite(rule.f_stop_mhz)):
            raise ValueError("Spec mask frequencies must be finite.")
        if rule.f_stop_mhz <= rule.f_start_mhz:
            raise ValueError(
                f"Invalid spec mask [{rule.f_start_mhz}, {rule.f_stop_mhz}] MHz: "
                f"f_stop_mhz must exceed f_start_mhz."
            )
        if rule.f_start_mhz < f_lo - 1e-6 or rule.f_stop_mhz > f_hi + 1e-6:
            raise ValueError(
                f"Spec mask [{rule.f_start_mhz:.2f}, {rule.f_stop_mhz:.2f}] MHz is not fully "
                f"covered by sampled sweep [{f_lo:.2f}, {f_hi:.2f}] MHz; increase span_factor."
            )
        f_mask = (f_arr >= rule.f_start_mhz) & (f_arr <= rule.f_stop_mhz)
        if not np.any(f_mask):
            raise ValueError(
                f"Spec mask [{rule.f_start_mhz}, {rule.f_stop_mhz}] MHz covers zero sampled "
                f"frequency points in [{f_lo:.2f}, {f_hi:.2f}] MHz."
            )

    # Chunked vectorized solve for low memory footprint and high BLAS throughput
    s11_db_all = np.empty((num_samples, num_f), dtype=np.float64)
    s21_db_all = np.empty((num_samples, num_f), dtype=np.float64)
    res_loss = np.real(r_diag[1 : n + 1])
    use_schur = (
        float(np.max(res_loss) - np.min(res_loss)) <= 1e-15
        and bool(np.allclose(m0, m0.T, atol=1e-12, rtol=0.0))
    )

    if use_schur:
        uniform_sigma = float(res_loss[0]) if n > 0 else 0.0
        chunk_size = 250
        for start in range(0, num_samples, chunk_size):
            end = min(start + chunk_size, num_samples)
            s11, s21 = solve_s_params_batch_schur_eigh(
                m_samples[start:end], w_arr, sigma=uniform_sigma
            )
            s11_db_all[start:end] = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
            s21_db_all[start:end] = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))
    else:
        diag_idx = np.arange(1, n + 1)
        r_mat = 1j * np.diag(r_diag)
        chunk_size = 100

        for start in range(0, num_samples, chunk_size):
            end = min(start + chunk_size, num_samples)
            bs = end - start
            # Shape: (bs, num_f, n2, n2)
            base_chunk = m_samples[start:end].astype(np.complex128) - r_mat[None, :, :]
            a_chunk = np.broadcast_to(base_chunk[:, None, :, :], (bs, num_f, n2, n2)).copy()
            a_chunk[:, :, diag_idx, diag_idx] += w_arr[None, :, None]

            rhs = np.zeros((bs, num_f, n2, 1), dtype=np.complex128)
            rhs[:, :, 0, 0] = 1.0
            sol = _solve_linear_batch_safe(a_chunk, rhs, diag_idx)[:, :, :, 0]

            s11 = 1.0 + 2j * sol[:, :, 0]
            s21 = -2j * sol[:, :, n2 - 1]
            s11_db_all[start:end] = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
            s21_db_all[start:end] = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))

    # Evaluate pass/fail yield across all spec masks
    passed = np.ones(num_samples, dtype=bool)
    for rule in active_masks:
        f_mask = (f_arr >= rule.f_start_mhz) & (f_arr <= rule.f_stop_mhz)
        if not np.any(f_mask):
            continue
        arr = s11_db_all[:, f_mask] if rule.parameter == "s11" else s21_db_all[:, f_mask]
        if rule.comparator == "le":
            passed &= np.all(arr <= rule.limit_db, axis=1)
        else:
            passed &= np.all(arr >= rule.limit_db, axis=1)

    passed_count = int(np.sum(passed))
    yield_pct = 100.0 * passed_count / num_samples

    s11_p05, s11_p50, s11_p95 = np.percentile(s11_db_all, [5, 50, 95], axis=0)
    s21_p05, s21_p50, s21_p95 = np.percentile(s21_db_all, [5, 50, 95], axis=0)

    return MonteCarloResult(
        num_samples=num_samples,
        passed_count=passed_count,
        yield_pct=round(yield_pct, 2),
        seed=seed,
        freq_mhz=f_arr,
        s11_p05_db=s11_p05,
        s11_p50_db=s11_p50,
        s11_p95_db=s11_p95,
        s11_worst_db=np.max(s11_db_all, axis=0),
        s21_p05_db=s21_p05,
        s21_p50_db=s21_p50,
        s21_p95_db=s21_p95,
        s21_worst_db=np.min(s21_db_all, axis=0),
    )


def compute_power_handling(
    cm: CouplingMatrix,
    center_freq_mhz: float = 2400.0,
    bandwidth_mhz: float = 100.0,
    unloaded_q: float | Sequence[float] | None = None,
    num_points: int = 301,
    span_factor: float = 1.8,
    filter_type: FilterMode = "bandpass",
    resonator_gap_mm: float = 2.0,
    cavity_impedance_ohm: float = 75.0,
    ambient_pressure_torr: float = 760.0,
    edge_enhancement_beta: float = 1.35,
    filter_kind: str = "coaxial_cavity",
    waveguide_a_mm: float | None = None,
    waveguide_b_mm: float | None = None,
    cavity_length_mm: float | None = None,
    radius_mm: float | None = None,
    top_diel_thickness_mm: float = 0.0,
    top_diel_er: float = 1.0,
    substrate_er: float = 1.0,
) -> PowerHandlingResult:
    """Compute per-resonator stored energy and normalized peak voltage distribution.

    Applies to bandpass coupled-resonator filters. For 1 W incident power at port S,
    the nodal vector v(Omega) = A(Omega)^-1 e_1 yields normalized resonator voltage
    amplitude sqrt(2) * |v_k(Omega)| and stored energy
    W_k(Omega) = (2 / (pi * BW_Hz)) * |v_k(Omega)|^2 [Joules/Watt].
    """
    if filter_type != "bandpass":
        raise ValueError(
            "Coupled-resonator peak power / stored-energy analysis is supported for "
            "bandpass filters only (got filter_type='lowpass')."
        )
    if not (math.isfinite(center_freq_mhz) and center_freq_mhz >= 1e-6):
        raise ValueError(f"center_freq_mhz must be finite and >= 1e-6 MHz, got {center_freq_mhz}.")
    if not (math.isfinite(bandwidth_mhz) and bandwidth_mhz >= 1e-6):
        raise ValueError(f"bandwidth_mhz must be finite and >= 1e-6 MHz, got {bandwidth_mhz}.")
    if not (math.isfinite(span_factor) and span_factor > 0.0):
        raise ValueError(f"span_factor must be finite and positive, got {span_factor}.")

    n = cm.order
    n2 = n + 2
    f_start = center_freq_mhz - span_factor * bandwidth_mhz
    if f_start <= 0.0:
        raise ValueError(
            f"Power analysis sweep start frequency ({f_start:.3f} MHz) is non-positive; "
            f"reduce span_factor or increase center_freq_mhz."
        )
    f_stop = center_freq_mhz + span_factor * bandwidth_mhz
    f_arr = np.linspace(f_start, f_stop, num_points, dtype=np.float64)
    w_arr = bandpass_to_lowpass_omega(f_arr, center_freq_mhz, bandwidth_mhz)

    fbw = bandwidth_mhz / center_freq_mhz
    r_diag = _build_loss_diag(n, unloaded_q, fbw)

    # Solve BOTH Port S (e_0) and Port L (e_{N+1}) excitations so asymmetric / predistorted
    # filters capture the worst-case bidirectional stored-energy envelope. Use O(N^3) real
    # Schur eigendecomposition when loss is uniform across cavities (10x faster than 301 LUs).
    res_loss = r_diag[1 : n + 1]
    is_uniform_loss = bool(np.allclose(res_loss, res_loss[0], rtol=1e-12, atol=1e-15))
    m_arr = np.asarray(cm.matrix, dtype=np.float64)
    if is_uniform_loss and np.allclose(m_arr, m_arr.T, rtol=1e-12, atol=1e-15):
        g0, gl = solve_port_columns_schur_eigh(m_arr, w_arr, sigma=float(np.real(res_loss[0])))
        v_nodes_s = g0[:, 1 : n + 1]
        v_nodes_l = gl[:, 1 : n + 1]
    else:
        base = m_arr.astype(np.complex128) - 1j * np.diag(r_diag)
        a_batch = np.broadcast_to(base, (num_points, n2, n2)).copy()
        diag_idx = np.arange(1, n + 1)
        a_batch[:, diag_idx, diag_idx] += w_arr[:, None]
        rhs = np.zeros((num_points, n2, 2), dtype=np.complex128)
        rhs[:, 0, 0] = 1.0
        rhs[:, n2 - 1, 1] = 1.0
        sol = _solve_linear_batch_safe(a_batch, rhs, diag_idx)
        v_nodes_s = sol[:, 1 : n + 1, 0]
        v_nodes_l = sol[:, 1 : n + 1, 1]

    # Normalized voltage amplitude per resonator for 1 W incident power (bidirectional envelope).
    # Exact Foster stored-energy scaling: W_k(f) = 2 * (dOmega/domega) * |G_{k,p}|^2
    #   = (v_norm^2 / (pi * BW)) * 0.5 * (1 + (f0 / f)^2), preserving sum_k W_k(f) == tau_g(f).
    v_norm = np.sqrt(2.0) * np.maximum(np.abs(v_nodes_s.T), np.abs(v_nodes_l.T))  # shape (N, num_points)
    bw_hz = bandwidth_mhz * 1e6
    foster_scale = 0.5 * (1.0 + (center_freq_mhz / f_arr) ** 2)
    energy_nj_per_w = ((v_norm**2) * foster_scale[None, :] / (np.pi * bw_hz)) * 1e9
    if not (np.all(np.isfinite(v_norm)) and np.all(np.isfinite(energy_nj_per_w))):
        raise ValueError("Numerical overflow while computing stored energy; check bandwidth_mhz.")

    labels = tuple(f"R{i}" for i in range(1, n + 1))
    peak_v = tuple(float(np.max(v_norm[k])) for k in range(n))
    peak_e = tuple(float(np.max(energy_nj_per_w[k])) for k in range(n))
    peak_f = tuple(float(f_arr[int(np.argmax(energy_nj_per_w[k]))]) for k in range(n))

    # Select bottleneck resonator by peak stored energy W_max (governs V_open & breakdown directly)
    worst_idx = int(np.argmax(peak_e))
    max_v = peak_v[worst_idx]
    # Relative power handling factor ~ 1 / max_v^2 (normalized to single resonator baseline)
    power_factor = 1.0 / max(max_v * max_v, 1e-12)

    # Field-level RF breakdown (Paschen air ionization) & vacuum multipactor check (Wave E2 + v0.2 multi-family):
    gap_mm = max(0.05, float(resonator_gap_mm))
    z_cav = max(10.0, float(cavity_impedance_ohm))
    p_torr = max(0.0, float(ambient_pressure_torr))
    beta = max(1.0, float(edge_enhancement_beta))
    w_max_j = float(peak_e[worst_idx]) * 1e-9
    omega0 = 2.0 * math.pi * float(center_freq_mhz) * 1e6
    eps0 = 8.854187817e-12
    c0_mm_mhz = 299_792.458

    fk = str(filter_kind or "coaxial_cavity")
    if fk == "waveguide_iris":
        # Rectangular waveguide TE101 cavity: W = (1/8) * eps0 * E0^2 * a * b * L
        a_m = (float(waveguide_a_mm) if waveguide_a_mm else (c0_mm_mhz / (2.0 * 0.68 * center_freq_mhz))) * 1e-3
        b_m = (float(waveguide_b_mm) if waveguide_b_mm else (0.45 * a_m * 1e3)) * 1e-3
        l_m = (float(cavity_length_mm) if cavity_length_mm else (0.65 * (c0_mm_mhz / center_freq_mhz))) * 1e-3
        gap_mm = max(0.05, b_m * 1e3)
        e0_1w = math.sqrt(max(1e-18, (8.0 * w_max_j) / max(1e-18, eps0 * a_m * b_m * l_m)))
        e_peak_1w = beta * e0_1w
        v_open_1w = e0_1w * b_m
    elif fk == "waveguide_circular":
        # Circular waveguide TE111 cavity: W = (pi/4) * eps0 * E0^2 * R^2 * L * (1 - 1/p'11^2) * J1(p'11)^2
        # (pi/4) * (1 - 1/1.8412^2) * 0.5819^2 ≈ 0.1872
        r_m = (float(radius_mm) if radius_mm else (1.8412 * c0_mm_mhz / (2.0 * math.pi * (center_freq_mhz / 1.25)))) * 1e-3
        l_m = (float(cavity_length_mm) if cavity_length_mm else (0.65 * (c0_mm_mhz / center_freq_mhz))) * 1e-3
        gap_mm = max(0.05, 2.0 * r_m * 1e3)
        e0_1w = math.sqrt(max(1e-18, w_max_j / max(1e-18, 0.1872 * eps0 * (r_m**2) * l_m)))
        e_peak_1w = beta * e0_1w
        v_open_1w = e0_1w * (2.0 * r_m)
    else:
        # Quarter-wave TEM coaxial resonator (or planar/SIW/DR equivalent) of impedance Z_cav:
        #   W_max(1W) = (pi / 8) * V_open^2 / (omega_0 * Z_cav)
        v_open_1w = math.sqrt(max(1e-18, (8.0 * omega0 * z_cav * w_max_j) / math.pi))
        v_mp_1w = v_open_1w
        td_t = max(0.0, float(top_diel_thickness_mm))
        td_er = max(1.0, float(top_diel_er))
        if fk == "coaxial_cavity" and td_t > 1e-4 and td_er > 1.05:
            # Series-capacitor voltage division across residual air gap + top ceramic ring:
            # E_air = V_open / (g_air + t_diel / er_diel), V_air = V_open * (g_air / eff_gap)
            g_air_mm = max(0.05, gap_mm - td_t)
            eff_gap_mm = g_air_mm + td_t / td_er
            e_peak_1w = beta * v_open_1w / (eff_gap_mm * 1e-3)
            v_mp_1w = v_open_1w * (g_air_mm / eff_gap_mm)
            gap_mm = g_air_mm
        else:
            e_peak_1w = beta * v_open_1w / (gap_mm * 1e-3)

    # Paschen air ionization curve: Peek high-pressure right branch (p*d >= 0.57 Torr*cm)
    # and steep left-branch rise in low-pressure / vacuum regimes where multipactor governs.
    d_cm = gap_mm * 0.1
    pd_torr_cm = p_torr * d_cm
    pd_min = 0.57
    if pd_torr_cm >= pd_min:
        p_atm = p_torr / 760.0
        e_bd_air = 3.0e6 * p_atm * (1.0 + 0.30 / math.sqrt(max(1e-4, p_atm * d_cm)))
    else:
        p_atm_min = (pd_min / max(d_cm, 1e-4)) / 760.0
        e_bd_min = 3.0e6 * p_atm_min * (1.0 + 0.30 / math.sqrt(max(1e-4, p_atm_min * d_cm)))
        # Left of Paschen minimum: mean free path exceeds gap, suppressing Townsend air ionization
        e_bd_air = min(1.0e9, e_bd_min * (pd_min / max(pd_torr_cm, 1e-5)) ** 1.5)
    # For SIW cavities filled with solid dielectric substrate (no air gap between metal planes),
    # breakdown occurs inside the PTFE/ceramic substrate (~15 MV/m), whereas open microstrip gaps
    # still suffer surface air flashover at ~3 MV/m (so air limit remains governing).
    if fk == "siw_cavity" and float(substrate_er) > 1.2:
        e_bd_air = max(e_bd_air, 1.5e7)
    p_bd_air_w = (e_bd_air / max(e_peak_1w, 1e-9)) ** 2

    # Vacuum multipactor susceptibility (Hatch-Williams silver/copper band: 0.7 <= f_GHz * d_mm <= 12.0)
    f_ghz = float(center_freq_mhz) / 1000.0
    fd_ghz_mm = f_ghz * gap_mm
    mp_susceptible = 0.7 <= fd_ghz_mm <= 12.0
    v_mp_thresh = 120.0 * (max(0.5, fd_ghz_mm) ** 1.35)
    v_mp_eff = locals().get("v_mp_1w", v_open_1w)
    p_mp_w = (v_mp_thresh / max(v_mp_eff, 1e-9)) ** 2

    return PowerHandlingResult(
        freq_mhz=f_arr,
        resonator_labels=labels,
        voltage_norm_curves=v_norm,
        peak_voltage_norm=peak_v,
        peak_energy_nj_per_w=peak_e,
        peak_freq_mhz=peak_f,
        bottleneck_resonator=labels[worst_idx],
        max_voltage_norm=max_v,
        estimated_peak_power_factor=power_factor,
        resonator_gap_mm=round(gap_mm, 4),
        ambient_pressure_torr=round(p_torr, 2),
        peak_voltage_v_at_1w=round(v_open_1w, 3),
        peak_efield_v_per_m_at_1w=round(e_peak_1w, 2),
        air_breakdown_efield_v_per_m=round(e_bd_air, 1),
        estimated_air_breakdown_power_w=round(p_bd_air_w, 2),
        multipactor_fd_ghz_mm=round(fd_ghz_mm, 3),
        multipactor_susceptible=mp_susceptible,
        estimated_multipactor_power_w=round(p_mp_w, 2),
    )


def compute_thermal_drift(
    cm: CouplingMatrix,
    center_freq_mhz: float = 2400.0,
    bandwidth_mhz: float = 100.0,
    cte_ppm_per_c: float = 23.1,
    delta_temp_c: float = 50.0,
    unloaded_q: float | Sequence[float] | None = None,
    num_points: int = 301,
    span_factor: float = 3.0,
    filter_type: FilterMode = "bandpass",
    tcr_per_c: float = 0.0,
    material_id: str | None = None,
    filter_kind: str = "coaxial_cavity",
    ceramic_tau_f_ppm_per_c: float | None = None,
    top_diel_enabled: bool = False,
    top_diel_tce_ppm_per_c: float | None = None,
    top_diel_loading_fraction: float = 0.35,
) -> ThermalDriftResult:
    """Simulate cavity thermal expansion frequency shift (df = -f0*CTE*dT) and optional Q_u(T) drift."""
    if filter_type != "bandpass":
        raise ValueError(
            "Cavity CTE thermal drift analysis is supported for bandpass filters only "
            "(got filter_type='lowpass')."
        )
    if not math.isfinite(cte_ppm_per_c):
        raise ValueError("cte_ppm_per_c must be finite.")
    if not math.isfinite(delta_temp_c):
        raise ValueError("delta_temp_c must be finite.")
    if not (-120.0 <= delta_temp_c <= 200.0):
        raise ValueError(
            f"delta_temp_c={delta_temp_c:.1f} C is outside the valid linear CTE operating window "
            "[-120, +200] C relative to 20 C nominal."
        )
    if not (math.isfinite(tcr_per_c) and -0.01 <= tcr_per_c <= 0.05):
        raise ValueError("tcr_per_c must be finite and within [-0.01, 0.05] /C.")

    # Surface resistance Rs ~ sqrt(rho(T)) = sqrt(rho_0 * (1 + alpha_R * dT)) => Qu(T) = Qu0 / sqrt(1 + alpha_R * dT)
    # Valid linear metallic TCR range around 20 C nominal is [-85, +150] C (-65 C to +170 C);
    # cryogenic regimes (< -65 C) follow nonlinear Bloch-Gruneisen resistivity and are rejected.
    q_scale_factor = 1.0
    shifted_unloaded_q: float | list[float] | None = (
        [float(q) for q in unloaded_q]
        if isinstance(unloaded_q, (Sequence, np.ndarray)) and not isinstance(unloaded_q, (str, bytes))
        else (float(unloaded_q) if unloaded_q is not None else None)
    )
    if tcr_per_c != 0.0:
        if not (-85.0 <= delta_temp_c <= 150.0):
            raise ValueError(
                f"delta_temp_c={delta_temp_c:.1f} C is outside the valid linear metallic TCR window "
                "[-85, +150] C (-65 C to +170 C around 20 C nominal); cryogenic extrapolation is unsupported."
            )
        rho_ratio = 1.0 + tcr_per_c * delta_temp_c
        if rho_ratio <= 0.05:
            raise ValueError(
                f"Non-physical resistivity scaling (1 + tcr*dT = {rho_ratio:.3f} <= 0.05); "
                "reduce temperature drop or TCR."
            )
        q_scale_factor = 1.0 / math.sqrt(rho_ratio)
        if isinstance(shifted_unloaded_q, list):
            shifted_unloaded_q = [float(q) * q_scale_factor for q in shifted_unloaded_q]
        elif shifted_unloaded_q is not None:
            shifted_unloaded_q = shifted_unloaded_q * q_scale_factor

    eff_cte_ppm = float(cte_ppm_per_c)
    if filter_kind == "dielectric_resonator" and ceramic_tau_f_ppm_per_c is not None:
        # DR composite frequency temperature coefficient: df/f = (tau_f_ceramic - 0.12*CTE_housing) * dT
        # Expressed as effective positive CTE equivalent (-df/(f*dT)):
        eff_cte_ppm = -float(ceramic_tau_f_ppm_per_c) + 0.12 * float(cte_ppm_per_c)
    elif filter_kind == "coaxial_cavity" and top_diel_enabled and top_diel_tce_ppm_per_c is not None:
        # Top-dielectric ring loading: df/f = -(CTE_metal + 0.5 * loading_frac * TCE_er) * dT
        frac = max(0.0, min(1.0, float(top_diel_loading_fraction)))
        eff_cte_ppm = float(cte_ppm_per_c) + 0.5 * frac * float(top_diel_tce_ppm_per_c)

    freq_shift_mhz = -center_freq_mhz * (eff_cte_ppm * 1e-6) * delta_temp_c
    # Shifting cavity resonant frequency by +df shifts normalized self-coupling by -2*df/BW
    delta_omega = -2.0 * freq_shift_mhz / bandwidth_mhz

    nominal = simulate_coupling_matrix(
        cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        num_points=num_points,
        span_factor=span_factor,
        unloaded_q=unloaded_q,
    )
    shifted_cm = shift_matrix(cm, delta_omega)
    shifted = simulate_coupling_matrix(
        shifted_cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=nominal.freq_mhz,
        unloaded_q=shifted_unloaded_q,
    )

    # Exact geometric passband |Omega| <= 1 (handles both narrowband and wideband filters accurately)
    pb_mask = np.abs(nominal.omega_norm) <= 1.0 + 1e-9
    nom_rl = float(-np.max(nominal.s11_db[pb_mask])) if np.any(pb_mask) else 0.0
    sh_rl = float(-np.max(shifted.s11_db[pb_mask])) if np.any(pb_mask) else 0.0
    nom_il = float(-np.min(nominal.s21_db[pb_mask])) if np.any(pb_mask) else 0.0
    sh_il = float(-np.min(shifted.s21_db[pb_mask])) if np.any(pb_mask) else 0.0

    return ThermalDriftResult(
        cte_ppm_per_c=round(eff_cte_ppm, 4),
        delta_temp_c=delta_temp_c,
        freq_shift_mhz=freq_shift_mhz,
        delta_omega=delta_omega,
        nominal=nominal,
        shifted=shifted,
        nominal_passband_rl_db=nom_rl,
        shifted_passband_rl_db=sh_rl,
        material_id=material_id,
        tcr_per_c=tcr_per_c,
        q_scale_factor=q_scale_factor,
        nominal_passband_il_db=nom_il,
        shifted_passband_il_db=sh_il,
    )


@dataclass(frozen=True)
class CncToleranceYieldResult:
    """Physical CNC machining tolerance Monte Carlo yield + screw-tuning compensation margin."""

    rod_tol_mm: float
    iris_tol_mm: float
    derived_freq_tol_mhz: float
    derived_coupling_tol_pct: float
    as_machined_yield_pct: float
    mc_result: MonteCarloResult
    worst_3sigma_df_mhz: float
    per_cavity_margin: tuple[dict[str, float | str | bool], ...]
    tunable_margin_ok: bool
    summary: str


def run_cnc_tolerance_analysis(
    cm: CouplingMatrix,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    rod_lengths_mm: Sequence[float],
    cavity_height_mm: float,
    tuning_screw_diameters_mm: Sequence[float],
    tuning_screw_depths_mm: Sequence[float],
    iris_widths_mm: Sequence[float] = (),
    rod_tol_mm: float = 0.02,
    iris_tol_mm: float = 0.02,
    target_rl_db: float = 18.0,
    num_samples: int = 300,
    unloaded_q: float | Sequence[float] | None = None,
    seed: int = 42,
    channel_mode: Literal["iris_septum", "open_channel"] = "iris_septum",
    cavity_width_mm: float | None = None,
    rod_diameter_mm: float | None = None,
    top_diel: TopDielectricRingSpec | None = None,
) -> CncToleranceYieldResult:
    """Translate physical CNC machining tolerances (±mm) into RF yield & screw-tuning reserve margin."""
    from app.core.dimension import metric_screw_pitch_mm

    n = cm.order
    if len(rod_lengths_mm) != n:
        raise ValueError(f"rod_lengths_mm length ({len(rod_lengths_mm)}) must equal order ({n}).")
    if len(tuning_screw_diameters_mm) != n:
        raise ValueError(
            f"tuning_screw_diameters_mm length ({len(tuning_screw_diameters_mm)}) must equal order ({n})."
        )
    if len(tuning_screw_depths_mm) != n:
        raise ValueError(
            f"tuning_screw_depths_mm length ({len(tuning_screw_depths_mm)}) must equal order ({n})."
        )

    r_tol = max(0.001, float(rod_tol_mm))
    i_tol = max(0.001, float(iris_tol_mm))
    rods = [max(0.25, float(v)) for v in rod_lengths_mm]
    # Per-cavity rod frequency sensitivity: |df_k / dL_k| ≈ 1.25 * f0 / L_k  (±3σ = r_tol)
    per_cav_df_per_mm = np.array(
        [max(10.0, 1.25 * center_freq_mhz / r_l) for r_l in rods], dtype=np.float64
    )
    per_cav_sigma_df_mhz = (r_tol / 3.0) * per_cav_df_per_mm
    sigma_df_mhz = float(np.mean(per_cav_sigma_df_mhz))
    worst_3sigma_df_mhz = float(np.max(r_tol * per_cav_df_per_mm))

    # Inter-resonator coupling sensitivity:
    # - open_channel interdigital: evanescent pitch decay sigma_k/k = alpha_eff * sigma_s
    # - iris_septum: aperture power-law dM/M ≈ 1.6 * dW / W (±3σ = i_tol)
    #   Skip closed solid walls (M[k+1,k+2]==0 or width<=0) so they never distort sigma_coup!
    n_irises = max(0, n - 1)
    m_base = np.asarray(cm.matrix, dtype=np.float64)
    active_iris_mask = [
        (abs(float(m_base[k + 1, k + 2])) > 1e-6)
        and (len(iris_widths_mm) != n_irises or float(iris_widths_mm[k]) > 1e-6)
        for k in range(n_irises)
    ]
    positive_ws = [max(0.25, float(v)) for v in iris_widths_mm if float(v) > 1e-6]
    # Harmonic mean preserves exact mean(1/W) sensitivity when active widths are unequal
    default_active_w = (
        float(len(positive_ws) / sum(1.0 / w for w in positive_ws)) if positive_ws else 10.0
    )
    active_count = sum(1 for a in active_iris_mask if a)
    if len(iris_widths_mm) == n_irises and n_irises > 0:
        ir_ws = [
            max(0.25, float(iris_widths_mm[k])) if active_iris_mask[k] else 0.0
            for k in range(n_irises)
        ]
    elif len(positive_ws) == active_count and active_count > 0:
        # Caller supplied only the active (non-closed) iris widths in sequence: map 1-to-1
        pos_iter = iter(positive_ws)
        ir_ws = [next(pos_iter) if active_iris_mask[k] else 0.0 for k in range(n_irises)]
    elif positive_ws:
        ir_ws = [default_active_w if active_iris_mask[k] else 0.0 for k in range(n_irises)]
    else:
        ir_ws = [10.0 if active_iris_mask[k] else 0.0 for k in range(n_irises)]
    # Bethe-aperture power-law coupling sensitivity dM/M ≈ 2.2 * dW / W for thick coaxial irises
    iris_bethe_exp = 2.2
    if channel_mode == "open_channel":
        k0_mm = 2.0 * math.pi * center_freq_mhz / 299_792.458
        b_ch = max(0.8, float(cavity_width_mm) if cavity_width_mm is not None else max(positive_ws or [2.0]))
        alpha_10 = math.sqrt(max((0.15 * math.pi / b_ch) ** 2, (math.pi / b_ch) ** 2 - k0_mm**2))
        per_iris_sigma_rel = np.array(
            [max(0.0005, alpha_10 * (i_tol / 3.0)) if active_iris_mask[k] else 0.0 for k in range(n_irises)],
            dtype=np.float64,
        )
    else:
        per_iris_sigma_rel = np.array(
            [
                max(0.0005, iris_bethe_exp * (i_tol / 3.0) / ir_ws[k])
                if (active_iris_mask[k] and ir_ws[k] > 0.0)
                else 0.0
                for k in range(n_irises)
            ],
            dtype=np.float64,
        )
    active_sigmas = [float(per_iris_sigma_rel[k]) for k in range(n_irises) if active_iris_mask[k] and per_iris_sigma_rel[k] > 0.0]
    fallback_rel = (
        float(np.mean(active_sigmas))
        if active_sigmas
        else max(0.0005, iris_bethe_exp * (i_tol / 3.0) / max(0.25, default_active_w))
    )
    sigma_coup_pct = fallback_rel * 100.0

    k_samples = int(num_samples)
    if k_samples < 1:
        raise ValueError("num_samples must be >= 1.")

    num_f = 121
    span_factor = 2.4
    f_start = max(1e-3, center_freq_mhz - 0.5 * span_factor * bandwidth_mhz)
    f_stop = max(f_start + 1e-3, center_freq_mhz + 0.5 * span_factor * bandwidth_mhz)
    freq_mhz = np.linspace(
        f_start,
        f_stop,
        num_f,
        dtype=np.float64,
    )
    omega = bandpass_to_lowpass_omega(freq_mhz, center_freq_mhz, bandwidth_mhz)
    fbw = bandwidth_mhz / center_freq_mhz
    r_diag = _build_loss_diag(n, unloaded_q, fbw)

    # Vectorized per-cavity & per-iris geometry-tied Monte Carlo
    rng = np.random.default_rng(int(seed))
    m_stack = np.broadcast_to(m_base[None, :, :], (k_samples, n + 2, n + 2)).copy()

    # 1) Independent per-cavity rod length scatter -> diagonal M_{kk} = -2 * df_k / BW
    for k in range(n):
        d_f = rng.normal(0.0, float(per_cav_sigma_df_mhz[k]), size=k_samples)
        m_stack[:, k + 1, k + 1] += -2.0 * d_f / bandwidth_mhz

    # 2) Independent per-iris aperture width scatter -> main adjacent M_{k, k+1}
    for k in range(n_irises):
        m_nom = float(m_base[k + 1, k + 2])
        if abs(m_nom) > 1e-12:
            rel_sigma = float(per_iris_sigma_rel[k]) if per_iris_sigma_rel[k] > 0.0 else fallback_rel
            rel_err = rng.normal(0.0, rel_sigma, size=k_samples)
            delta_m = m_nom * rel_err
            m_stack[:, k + 1, k + 2] += delta_m
            m_stack[:, k + 2, k + 1] += delta_m

    # 3) Port tap & non-adjacent cross-coupling scatter tied to iris/machining tolerance
    for r_i in range(n + 2):
        for c_j in range(r_i + 1, n + 2):
            if r_i >= 1 and c_j == r_i + 1 and c_j <= n:
                continue  # already sampled with exact per-iris width above
            m_nom = float(m_base[r_i, c_j])
            if abs(m_nom) > 1e-12:
                rel_err = rng.normal(0.0, fallback_rel, size=k_samples)
                delta_m = m_nom * rel_err
                m_stack[:, r_i, c_j] += delta_m
                m_stack[:, c_j, r_i] += delta_m

    # Solve (omega * U - j * R + M) * X = e_0 vectorized over (k_samples, num_f).
    # Fast path: single batched real symmetric Schur eigh O(B*(N^3 + K*N)) when loss is uniform
    # (15-30x faster than K=121 complex LU solves); fallback to complex LU for non-uniform Q_u.
    floor = 1e-12
    res_loss = r_diag[1 : n + 1]
    is_uniform_loss = bool(np.allclose(res_loss, res_loss[0], rtol=1e-12, atol=1e-15))
    if is_uniform_loss and np.allclose(m_base, m_base.T, rtol=1e-12, atol=1e-15):
        s11_all, s21_all = solve_s_params_batch_schur_eigh(
            m_stack, omega, sigma=float(np.real(res_loss[0]))
        )
        s11_db_all = 20.0 * np.log10(np.maximum(np.abs(s11_all), floor))
        s21_db_all = 20.0 * np.log10(np.maximum(np.abs(s21_all), floor))
    else:
        u_diag = np.zeros(n + 2, dtype=np.complex128)
        u_diag[1:-1] = 1.0
        rhs = np.zeros((k_samples, n + 2, 1), dtype=np.complex128)
        rhs[:, 0, 0] = 1.0
        s11_db_all = np.empty((k_samples, num_f), dtype=np.float64)
        s21_db_all = np.empty((k_samples, num_f), dtype=np.float64)
        base_diag = -1j * r_diag
        idx_d = np.arange(n + 2)
        res_idx_d = np.arange(1, n + 1)
        for f_idx, w_val in enumerate(omega):
            a_mat = m_stack.astype(np.complex128)
            a_mat[:, idx_d, idx_d] += w_val * u_diag + base_diag
            sol = _solve_linear_batch_safe(a_mat, rhs, res_idx_d)[:, :, 0]
            s11 = 1.0 + 2j * sol[:, 0]
            s21 = -2j * sol[:, -1]
            s11_db_all[:, f_idx] = 20.0 * np.log10(np.maximum(np.abs(s11), floor))
            s21_db_all[:, f_idx] = 20.0 * np.log10(np.maximum(np.abs(s21), floor))

    pb_mask = np.abs(omega) <= 1.0 + 1e-9
    rl_limit_db = -abs(float(target_rl_db))
    passed_mask = np.all(s11_db_all[:, pb_mask] <= rl_limit_db, axis=1) if np.any(pb_mask) else np.ones(k_samples, dtype=bool)
    passed_count = int(np.sum(passed_mask))
    yield_pct = 100.0 * passed_count / k_samples

    s11_p05, s11_p50, s11_p95 = np.percentile(s11_db_all, [5, 50, 95], axis=0)
    s21_p05, s21_p50, s21_p95 = np.percentile(s21_db_all, [5, 50, 95], axis=0)

    mc = MonteCarloResult(
        num_samples=k_samples,
        passed_count=passed_count,
        yield_pct=yield_pct,
        seed=int(seed),
        freq_mhz=freq_mhz,
        s11_p05_db=s11_p05,
        s11_p50_db=s11_p50,
        s11_p95_db=s11_p95,
        s11_worst_db=np.max(s11_db_all, axis=0),
        s21_p05_db=s21_p05,
        s21_p50_db=s21_p50,
        s21_p95_db=s21_p95,
        s21_worst_db=np.min(s21_db_all, axis=0),
    )

    # Evaluate per-cavity tuning screw ability to absorb full ±3σ machining frequency error
    td_spec: TopDielectricRingSpec | None = top_diel if isinstance(top_diel, TopDielectricRingSpec) else None
    td_active = td_spec is not None and td_spec.enabled
    td_t_mm = max(0.0, float(td_spec.thickness_mm)) if (td_active and td_spec is not None) else 0.0
    eff_cav_w_td = float(cavity_width_mm) if cavity_width_mm is not None else max(6.0, float(cavity_height_mm) * 0.85)
    eff_rod_d_td = float(rod_diameter_mm) if rod_diameter_mm is not None else max(1.0, eff_cav_w_td / 3.6)
    is_mmw_td = (cavity_width_mm is not None and cavity_width_mm < 5.0) or float(cavity_height_mm) < 5.0
    min_td_clr = 0.08 if is_mmw_td else 0.15

    margins: list[dict[str, float | str | bool]] = []
    up_short_cavs: list[int] = []
    down_short_cavs: list[int] = []
    for i in range(n):
        rod_l = rods[i]
        sd_d = float(tuning_screw_diameters_mm[i])
        if not (math.isfinite(sd_d) and sd_d > 0.0):
            raise ValueError(f"tuning_screw_diameters_mm[{i}] must be finite and strictly positive, got {sd_d}.")
        sd_nom = max(0.0, float(tuning_screw_depths_mm[i]))
        gap_mm = max(0.12, float(cavity_height_mm) - rod_l)
        spec_lbl, pitch_mm = metric_screw_pitch_mm(sd_d)

        # Frequency sensitivity of tuning screw scales as (d/3.0)^1.6 * (f0/2400) * (3.5/gap)^0.6
        df_per_mm_screw = (
            110.0
            * max(0.08, (sd_d / 3.0) ** 1.6)
            * max(0.25, center_freq_mhz / 2400.0)
            * float(np.clip((3.5 / max(0.25, gap_mm)) ** 0.6, 0.4, 4.5))
        )
        cav_3sigma_df = r_tol * float(per_cav_df_per_mm[i])
        req_stroke_mm = cav_3sigma_df / max(1.0, df_per_mm_screw)
        req_turns = req_stroke_mm / pitch_mm

        # Bidirectional tuning stroke: withdraw up to sd_nom; insert up to safe top-gap clearance
        min_clr = 0.12 if cavity_height_mm < 3.0 else 0.6
        max_safe_depth = max(0.0, min(gap_mm - min_clr, max(0.20, gap_mm * 0.75)))
        if td_active and td_spec is not None:
            if td_spec.inner_diameter_mm is not None:
                eff_td_id = float(td_spec.inner_diameter_mm)
            else:
                _, eff_td_id, _ = recommend_top_dielectric_ring_dims(
                    cavity_width_mm=eff_cav_w_td,
                    rod_diameter_mm=eff_rod_d_td,
                    top_gap_mm=max(gap_mm, 0.20),
                    tuning_screw_diameter_mm=sd_d,
                    tuning_screw_depth_mm=sd_nom,
                    cavity_height_mm=cavity_height_mm,
                )
            narrow_td_bore = (eff_td_id <= 0.05) or (0.5 * (eff_td_id - sd_d) < min_td_clr - 1e-6)
            if narrow_td_bore:
                res_air_mm = gap_mm - td_t_mm
                td_cap_depth = max(0.0, res_air_mm - min_td_clr)
                max_safe_depth = min(max_safe_depth, td_cap_depth)
        avail_up_mm = sd_nom
        avail_down_mm = max(0.0, max_safe_depth - sd_nom)
        up_ok = avail_up_mm >= req_stroke_mm
        down_ok = avail_down_mm >= req_stroke_mm
        cav_ok = up_ok and down_ok
        if not up_ok:
            up_short_cavs.append(i + 1)
        if not down_ok:
            down_short_cavs.append(i + 1)
        margins.append(
            {
                "cavity": i + 1,
                "screw_spec": spec_lbl,
                "screw_diameter_mm": round(sd_d, 2),
                "pitch_mm": round(pitch_mm, 2),
                "nominal_depth_mm": round(sd_nom, 3),
                "df_3sigma_mhz": round(cav_3sigma_df, 2),
                "req_stroke_mm": round(req_stroke_mm, 3),
                "req_turns": round(req_turns, 2),
                "avail_up_mm": round(avail_up_mm, 3),
                "avail_down_mm": round(avail_down_mm, 3),
                "up_margin_ok": up_ok,
                "down_margin_ok": down_ok,
                "margin_ok": cav_ok,
            }
        )

    all_ok = (len(up_short_cavs) == 0) and (len(down_short_cavs) == 0)
    if all_ok:
        margin_note = "所有腔体调谐螺钉正反向行程均满足 ±3σ 加工散差（100% 可调回）。"
    else:
        notes: list[str] = []
        if up_short_cavs:
            notes.append(
                f"腔 {', '.join(f'C{c}' for c in up_short_cavs)} 退钉余量（标称旋入深度）不足，建议适当加深标称预留深度或微缩杆长"
            )
        if down_short_cavs:
            notes.append(
                f"腔 {', '.join(f'C{c}' for c in down_short_cavs)} 旋入余量（顶隙空间）不足，建议减小初始旋入深度或缩短杆长以增大顶隙"
            )
        margin_note = "；".join(notes) + "。"
    summary = (
        f"±{r_tol:.3f}mm 杆长 / ±{i_tol:.3f}mm 窗宽 CNC 公差下裸腔直通良率 {mc.yield_pct:.1f}%（最差 3σ 频偏 ±{worst_3sigma_df_mhz:.1f} MHz）；"
        + margin_note
    )
    return CncToleranceYieldResult(
        rod_tol_mm=r_tol,
        iris_tol_mm=i_tol,
        derived_freq_tol_mhz=round(sigma_df_mhz, 3),
        derived_coupling_tol_pct=round(sigma_coup_pct, 3),
        as_machined_yield_pct=round(mc.yield_pct, 2),
        mc_result=mc,
        worst_3sigma_df_mhz=round(worst_3sigma_df_mhz, 2),
        per_cavity_margin=tuple(margins),
        tunable_margin_ok=all_ok,
        summary=summary,
    )
