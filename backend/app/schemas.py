"""Shared Pydantic schemas defining the backend <-> frontend data contract."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Value must be finite (NaN/Inf are not allowed).")
    return value


FiniteFloat = Annotated[float, AfterValidator(_ensure_finite)]


class StrictBaseModel(BaseModel):
    """Base schema rejecting NaN/Inf floats cleanly at the API boundary."""

    model_config = ConfigDict(allow_inf_nan=False)


class ComplexPoint(StrictBaseModel):
    """Complex number serialized as {real, imag}."""

    real: FiniteFloat = 0.0
    imag: FiniteFloat = 0.0


class TransmissionZero(StrictBaseModel):
    """Normalized lowpass prototype transmission zero s = sigma + j*omega."""

    real: FiniteFloat = Field(default=0.0, description="Real part (sigma) in s-plane")
    imag: FiniteFloat = Field(..., description="Imaginary part (omega) in s-plane")


def _validate_unloaded_q_field(
    value: float | list[float] | None,
) -> float | list[float] | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError("unloaded_q must be finite and strictly positive.")
        return v
    if len(value) == 0:
        raise ValueError("unloaded_q list must not be empty.")
    out: list[float] = []
    for idx, item in enumerate(value):
        v = float(item)
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"unloaded_q[{idx}] must be finite and strictly positive.")
        out.append(v)
    return out


def _validate_matrix_field(matrix: list[list[float]]) -> list[list[float]]:
    n = len(matrix)
    if n < 3:
        raise ValueError("Coupling matrix must be at least 3x3 (order N >= 1).")
    for r_idx, row in enumerate(matrix):
        if len(row) != n:
            raise ValueError(f"Coupling matrix must be square: row {r_idx} has length {len(row)} != {n}.")
        for c_idx, val in enumerate(row):
            if not math.isfinite(val):
                raise ValueError(f"Matrix entry ({r_idx}, {c_idx}) must be finite.")
    return matrix


class FilterSpec(StrictBaseModel):
    """Electrical specification for RF bandpass/lowpass filter synthesis."""

    name: str = Field(default="Untitled Filter")
    filter_type: Literal["bandpass", "lowpass"] = "bandpass"
    prototype: Literal[
        "generalized_chebyshev",
        "chebyshev",
        "butterworth",
        "elliptic",
    ] = "generalized_chebyshev"
    order: int = Field(..., ge=1, le=20, description="Filter order N")
    return_loss_db: FiniteFloat = Field(default=20.0, gt=0.0, lt=80.0)
    stopband_attenuation_db: FiniteFloat = Field(default=60.0, gt=10.0, lt=160.0)
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    unloaded_q: float | list[float] | None = Field(
        default=None,
        description="Uniform scalar or per-resonator unloaded Q factor; None means lossless",
    )
    transmission_zeros: list[TransmissionZero] = Field(default_factory=list)
    topology: Literal[
        "folded",
        "inline",
        "ct",
        "cq",
        "box",
        "extended_box",
        "cul_de_sac",
        "custom",
    ] = "folded"

    @field_validator("unloaded_q")
    @classmethod
    def _check_unloaded_q(cls, v: float | list[float] | None) -> float | list[float] | None:
        return _validate_unloaded_q_field(v)


class TopologyNode(StrictBaseModel):
    """Graph node representing Source, Load, Resonator, or Non-Resonating Node."""

    id: str
    label: str
    kind: Literal["source", "load", "resonator", "nrn"]
    self_coupling: FiniteFloat = 0.0
    x: FiniteFloat = 0.0
    y: FiniteFloat = 0.0


class TopologyEdge(StrictBaseModel):
    """Graph edge representing coupling between two nodes."""

    source: str
    target: str
    value: FiniteFloat
    kind: Literal["main", "cross", "io"] = "main"


class TopologyGraph(StrictBaseModel):
    """Graph representation of a filter coupling network."""

    nodes: list[TopologyNode]
    edges: list[TopologyEdge]


class MatrixSignatureSchema(StrictBaseModel):
    """Canonical equivalence-class fingerprint for a coupling matrix."""

    order: int
    core_eigenvalues: list[FiniteFloat]
    full_eigenvalues: list[FiniteFloat]
    io_norm_sq: list[FiniteFloat]
    port_self_couplings: list[FiniteFloat]
    m_sl: FiniteFloat
    port_spectral_weights: list[list[FiniteFloat]]
    abs_nonzero_multiset: list[FiniteFloat]
    graph_hash: str


class CouplingMatrixResult(StrictBaseModel):
    """Synthesized or extracted (N+2)x(N+2) normalized coupling matrix."""

    order: int
    topology: str
    node_labels: list[str]
    matrix: list[list[FiniteFloat]]
    provenance: list[str] = Field(default_factory=list)
    signature: MatrixSignatureSchema | None = None
    topology_graph: TopologyGraph | None = None


class PolynomialSummary(StrictBaseModel):
    """Summary of synthesized characteristic polynomials E(s), F(s), P(s)."""

    prototype: str
    eps: FiniteFloat
    eps_r: FiniteFloat
    reflection_zeros: list[ComplexPoint]
    transmission_zeros: list[ComplexPoint]
    poles: list[ComplexPoint]


class FrequencyResponse(StrictBaseModel):
    """Simulated frequency-domain S-parameter response."""

    freq_mhz: list[FiniteFloat]
    omega_norm: list[FiniteFloat]
    s11_db: list[FiniteFloat]
    s21_db: list[FiniteFloat]
    s22_db: list[FiniteFloat] = Field(default_factory=list)
    s11_re: list[FiniteFloat] = Field(default_factory=list)
    s11_im: list[FiniteFloat] = Field(default_factory=list)
    s21_re: list[FiniteFloat] = Field(default_factory=list)
    s21_im: list[FiniteFloat] = Field(default_factory=list)
    s11_phase_deg: list[FiniteFloat]
    s21_phase_deg: list[FiniteFloat]
    group_delay_ns: list[FiniteFloat]


class Diagnostics(StrictBaseModel):
    """Execution metadata returned with every algorithm API response."""

    iterations: int = 0
    residual: FiniteFloat = 0.0
    elapsed_ms: FiniteFloat = 0.0
    warnings: list[str] = Field(default_factory=list)


class ApiEnvelope[T](StrictBaseModel):
    """Standard API envelope for all algorithm endpoints."""

    ok: bool = True
    data: T | None = None
    error: str | None = None
    diagnostics: Diagnostics = Field(default_factory=Diagnostics)


class SynthesizeRequest(StrictBaseModel):
    """Request payload for POST /api/v1/synth/matrix."""

    spec: FilterSpec
    num_points: int = Field(default=601, ge=11, le=5001)
    span_factor: FiniteFloat = Field(default=3.0, gt=0.5, le=20.0)
    predistort_qu: FiniteFloat | None = Field(default=None, gt=50.0, le=1e7)


class SynthesizeResponseData(StrictBaseModel):
    """Response payload for filter synthesis + immediate response preview."""

    matrix: CouplingMatrixResult
    polynomials: PolynomialSummary
    response: FrequencyResponse
    requested_topology: str | None = None
    realized_topology: str | None = None
    target_met: bool = True
    max_s_error: float | None = None


class TopologyTransformRequest(StrictBaseModel):
    """Request payload for POST /api/v1/synth/topology."""

    matrix: list[list[float]]
    current_topology: str = "folded"
    target_topology: Literal[
        "folded",
        "inline",
        "ct",
        "cq",
        "box",
        "extended_box",
        "cul_de_sac",
    ] = "folded"
    sign_change_nodes: list[int] = Field(default_factory=list)
    shift_omega: FiniteFloat = 0.0

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)


class Matrix2SRequest(StrictBaseModel):
    """Request payload for POST /api/v1/response/matrix2s."""

    matrix: list[list[float]]
    filter_type: Literal["bandpass", "lowpass"] = "bandpass"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    num_points: int = Field(default=601, ge=11, le=5001)
    span_factor: FiniteFloat = Field(default=3.0, gt=0.5, le=20.0)
    unloaded_q: float | list[float] | None = None

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)

    @field_validator("unloaded_q")
    @classmethod
    def _check_unloaded_q(cls, v: float | list[float] | None) -> float | list[float] | None:
        return _validate_unloaded_q_field(v)


class TouchstoneExportRequest(Matrix2SRequest):
    """Request payload for POST /api/v1/export/touchstone."""

    name: str = Field(default="rf_filter")
    fmt: Literal["ri", "ma", "db"] = "ri"


class TouchstoneExportData(StrictBaseModel):
    """Serialized Touchstone .s2p response."""

    filename: str
    content: str


class BenchmarkValidationTargets(StrictBaseModel):
    """Expected quantitative acceptance targets for a golden benchmark."""

    passband_return_loss_db: FiniteFloat
    return_loss_tol_db: FiniteFloat = 0.01
    tz_omega_tol: FiniteFloat = 1e-6
    unitarity_tol: FiniteFloat = 1e-12
    expected_canonical_topology: str


class BenchmarkCase(StrictBaseModel):
    """Reference filter synthesis benchmark (from Cameron textbook/papers)."""

    id: str
    title: str
    reference: str
    description: str
    spec: FilterSpec
    targets: BenchmarkValidationTargets


class HealthResponse(StrictBaseModel):
    """Backend runtime health and scientific stack versions."""

    status: Literal["ok"]
    app_version: str = "0.3.0"
    phase: str
    python_version: str
    packages: dict[str, str]
    benchmarks_loaded: int


class SpecMaskSchema(StrictBaseModel):
    """Frequency-domain pass/fail mask segment for Monte Carlo & UI overlay."""

    parameter: Literal["s11", "s21"]
    f_start_mhz: FiniteFloat = Field(..., ge=0.0)
    f_stop_mhz: FiniteFloat = Field(..., gt=0.0)
    limit_db: FiniteFloat
    comparator: Literal["le", "ge"]

    @model_validator(mode="after")
    def _check_bounds(self) -> SpecMaskSchema:
        if self.f_stop_mhz <= self.f_start_mhz:
            raise ValueError(
                f"f_stop_mhz ({self.f_stop_mhz}) must be strictly greater than f_start_mhz ({self.f_start_mhz})."
            )
        return self


class TimeDomainRequest(Matrix2SRequest):
    """Request payload for POST /api/v1/analyze/time-domain."""

    window: Literal["hann", "blackman", "rect"] = "hann"
    zero_pad_factor: int = Field(default=4, ge=1, le=16)


class TimeDomainResponseData(StrictBaseModel):
    """Time-domain impulse/TDR response."""

    task_id: str
    time_ns: list[FiniteFloat]
    h11_db: list[FiniteFloat]
    h21_db: list[FiniteFloat]
    peak_delay_ns: FiniteFloat
    time_resolution_ns: FiniteFloat
    max_unambiguous_ns: FiniteFloat


class MonteCarloRequest(Matrix2SRequest):
    """Request payload for POST /api/v1/analyze/monte-carlo."""

    num_samples: int = Field(default=500, ge=10, le=5000)
    freq_tol_mhz: FiniteFloat = Field(default=0.5, ge=0.0)
    coupling_tol_pct: FiniteFloat = Field(default=1.0, ge=0.0)
    masks: list[SpecMaskSchema] = Field(default_factory=list)
    seed: int = 42


class MonteCarloResponseData(StrictBaseModel):
    """Monte Carlo tolerance envelope and yield summary."""

    task_id: str
    num_samples: int
    passed_count: int
    yield_pct: FiniteFloat
    seed: int
    freq_mhz: list[FiniteFloat]
    s11_p05_db: list[FiniteFloat]
    s11_p50_db: list[FiniteFloat]
    s11_p95_db: list[FiniteFloat]
    s11_worst_db: list[FiniteFloat]
    s21_p05_db: list[FiniteFloat]
    s21_p50_db: list[FiniteFloat]
    s21_p95_db: list[FiniteFloat]
    s21_worst_db: list[FiniteFloat]


class PowerHandlingRequest(Matrix2SRequest):
    """Request payload for POST /api/v1/analyze/power."""

    filter_kind: str = "coaxial_cavity"
    resonator_gap_mm: FiniteFloat = Field(default=2.0, gt=0.05, le=100.0)
    cavity_impedance_ohm: FiniteFloat = Field(default=75.0, ge=10.0, le=300.0)
    ambient_pressure_torr: FiniteFloat = Field(default=760.0, ge=0.0, le=3800.0)
    edge_enhancement_beta: FiniteFloat = Field(default=1.35, ge=1.0, le=5.0)
    waveguide_a_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=500.0)
    waveguide_b_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=500.0)
    cavity_length_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=500.0)
    radius_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=500.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=100.0)
    top_diel_er: FiniteFloat = Field(default=1.0, ge=1.0, le=200.0)
    substrate_er: FiniteFloat = Field(default=1.0, ge=1.0, le=150.0)


class PowerHandlingResponseData(StrictBaseModel):
    """Per-resonator stored energy, normalized voltage, and field-level breakdown metrics."""

    task_id: str
    freq_mhz: list[FiniteFloat]
    resonator_labels: list[str]
    voltage_norm_curves: list[list[FiniteFloat]]
    peak_voltage_norm: list[FiniteFloat]
    peak_energy_nj_per_w: list[FiniteFloat]
    peak_freq_mhz: list[FiniteFloat]
    bottleneck_resonator: str
    max_voltage_norm: FiniteFloat
    estimated_peak_power_factor: FiniteFloat
    resonator_gap_mm: FiniteFloat = 2.0
    ambient_pressure_torr: FiniteFloat = 760.0
    peak_voltage_v_at_1w: FiniteFloat = 0.0
    peak_efield_v_per_m_at_1w: FiniteFloat = 0.0
    air_breakdown_efield_v_per_m: FiniteFloat = 3.0e6
    estimated_air_breakdown_power_w: FiniteFloat = 0.0
    multipactor_fd_ghz_mm: FiniteFloat = 0.0
    multipactor_susceptible: bool = False
    estimated_multipactor_power_w: FiniteFloat = 0.0


class CavityThermalMaterialSchema(StrictBaseModel):
    """Handbook thermal and RF electrical specification for a cavity filter material."""

    id: str
    name: str
    grade: str
    cte_ppm_per_c: FiniteFloat
    thermal_conductivity_w_mk: FiniteFloat
    bulk_conductivity_s_m: FiniteFloat
    surface_conductivity_s_m: FiniteFloat
    tcr_per_c: FiniteFloat
    density_g_cm3: FiniteFloat
    silver_plated: bool
    notes: str
    is_composite_estimate: bool = False


class ThermalDriftRequest(Matrix2SRequest):
    """Request payload for POST /api/v1/analyze/thermal."""

    filter_kind: str = "coaxial_cavity"
    material_id: str | None = None
    cte_ppm_per_c: FiniteFloat | None = None
    tcr_per_c: FiniteFloat | None = None
    delta_temp_c: FiniteFloat = 50.0
    ceramic_tau_f_ppm_per_c: FiniteFloat | None = Field(default=None, ge=-200.0, le=200.0)
    top_diel_enabled: bool = False
    top_diel_tce_ppm_per_c: FiniteFloat | None = Field(default=None, ge=-500.0, le=500.0)
    top_diel_loading_fraction: FiniteFloat = Field(default=0.35, ge=0.0, le=1.0)


class ThermalDriftResponseData(StrictBaseModel):
    """Thermal frequency drift comparison."""

    task_id: str
    material_id: str | None = None
    cte_ppm_per_c: FiniteFloat
    tcr_per_c: FiniteFloat = 0.0
    q_scale_factor: FiniteFloat = 1.0
    delta_temp_c: FiniteFloat
    freq_shift_mhz: FiniteFloat
    delta_omega: FiniteFloat
    nominal_passband_rl_db: FiniteFloat
    shifted_passband_rl_db: FiniteFloat
    nominal_passband_il_db: FiniteFloat = 0.0
    shifted_passband_il_db: FiniteFloat = 0.0
    nominal: FrequencyResponse
    shifted: FrequencyResponse


class TaskSummary(StrictBaseModel):
    """Metadata row from SQLite task result cache."""

    id: str
    kind: str
    timestamp: FiniteFloat


class TaskRecord(TaskSummary):
    """Full stored task result retrieved from SQLite cache."""

    result: dict


# --- Phase 3 Schemas: Custom Topology, Diplexer, Dimensioning ---


class CustomTopologyRequest(StrictBaseModel):
    """Request payload for POST /api/v1/synth/custom-topology."""

    spec: FilterSpec
    mask: list[list[bool]]
    seed: int = 42
    num_points: int = Field(default=401, ge=11, le=5001)
    span_factor: FiniteFloat = Field(default=3.0, gt=0.5, le=20.0)
    predistort_qu: FiniteFloat | None = Field(default=None, gt=10.0)


class DiplexerChannelSchema(StrictBaseModel):
    """Specification for one diplexer channel."""

    order: int = Field(..., ge=2, le=16)
    center_freq_mhz: FiniteFloat = Field(..., ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(..., ge=1e-6, le=1e9)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=0.0, lt=60.0)
    transmission_zeros: list[TransmissionZero] = Field(default_factory=list)
    topology: Literal["folded", "inline", "cq", "ct"] = "folded"
    unloaded_q: FiniteFloat | None = Field(default=None, gt=0.0)


class DiplexerRequest(StrictBaseModel):
    """Request payload for POST /api/v1/diplexer/synthesize."""

    ch1: DiplexerChannelSchema
    ch2: DiplexerChannelSchema
    optimize_junction: bool = True
    num_points: int = Field(default=401, ge=51, le=2001)


class DiplexerResponseData(StrictBaseModel):
    """3-port star-junction diplexer matrices and S-parameters."""

    ch1_matrix: CouplingMatrixResult
    ch2_matrix: CouplingMatrixResult
    junction_susceptance: FiniteFloat
    freq_mhz: list[FiniteFloat]
    s11_db: list[FiniteFloat]
    s21_db: list[FiniteFloat]
    s31_db: list[FiniteFloat]
    s32_db: list[FiniteFloat]
    s22_db: list[FiniteFloat] = Field(default_factory=list)
    s33_db: list[FiniteFloat] = Field(default_factory=list)
    max_unitarity_error: FiniteFloat
    max_passivity_violation: FiniteFloat = 0.0
    ch1_passband_rl_db: FiniteFloat
    ch2_passband_rl_db: FiniteFloat
    p2_port_rl_db: FiniteFloat | None = None
    p3_port_rl_db: FiniteFloat | None = None
    min_isolation_db: FiniteFloat


class MicrostripDimensionRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/microstrip."""

    matrix: list[list[float]]
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    er: FiniteFloat = Field(default=10.2, ge=1.0, le=100.0)
    height_mm: FiniteFloat = Field(default=1.27, gt=0.0, le=50.0)
    z0_ohm: FiniteFloat = Field(default=50.0, ge=10.0, le=200.0)
    thickness_mm: FiniteFloat = Field(default=0.017, ge=0.0, le=5.0)
    feed_mode: Literal["auto", "tapped", "coupled"] = "coupled"
    min_gap_mm: FiniteFloat | None = Field(default=None, gt=0.01, le=2.0)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)


class RejectionGoalItem(StrictBaseModel):
    """Single stopband suppression point or interval goal in MHz / positive dB."""

    freq_mhz: FiniteFloat = Field(gt=0.0, le=1e9)
    freq_end_mhz: FiniteFloat | None = Field(default=None, gt=0.0, le=1e9)
    min_rejection_db: FiniteFloat = Field(default=40.0, ge=1.0, le=120.0)


class PlanarDimensionRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/planar (8 microstrip topologies + substrate catalog + Z0)."""

    matrix: list[list[float]] | None = None
    order: int | None = Field(default=None, ge=2, le=16)
    filter_kind: Literal[
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
    ] = "microstrip_hairpin"
    center_freq_mhz: FiniteFloat = Field(default=10000.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=800.0, ge=1e-6, le=1e9)
    substrate_preset: str = "rogers_4350b"
    er: FiniteFloat | None = Field(default=None, ge=1.0, le=100.0)
    tan_d: FiniteFloat | None = Field(default=None, ge=0.0, le=0.5)
    height_mm: FiniteFloat | None = Field(default=None, gt=0.0, le=50.0)
    copper_thickness_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=5.0)
    roughness_id: str | None = None
    roughness_rq_um: FiniteFloat | None = Field(default=None, ge=0.0, le=20.0)
    z0_ohm: FiniteFloat = Field(default=50.0, ge=15.0, le=150.0)
    resonator_z_ohm: FiniteFloat | None = Field(default=None, ge=15.0, le=180.0)
    shield_enabled: bool = False
    shield_air_height_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    process_tier: Literal["standard_pcb", "rf_precision_pcb", "thin_film"] = "rf_precision_pcb"
    # Advanced planar topology parameters (Stub-LC / Radial-Stub / Spiral-LC / Stepped-Z LPF)
    stages: list[dict] | None = None
    feed_mode: Literal["auto", "tapped", "coupled"] = "auto"
    min_gap_mm: FiniteFloat | None = Field(default=None, gt=0.01, le=2.0)
    lpf_z_high_ohm: FiniteFloat = Field(default=110.0, ge=20.0, le=240.0)
    lpf_z_low_ohm: FiniteFloat = Field(default=20.0, ge=5.0, le=100.0)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=3.0, le=50.0)
    radial_angle_deg: FiniteFloat = Field(default=60.0, ge=30.0, le=125.0)
    radial_butterfly: bool = True
    spiral_shape: Literal["t_stub", "square", "octagonal"] = "t_stub"
    stub_ind_z_ohm: FiniteFloat = Field(default=75.0, ge=30.0, le=140.0)
    stub_cap_z_ohm: FiniteFloat = Field(default=28.0, ge=10.0, le=80.0)
    rejection_goals: list[RejectionGoalItem] | None = Field(default=None, max_length=8)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        return _validate_matrix_field(v) if v is not None else None


class PlanarGoalOptimizeRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/planar/optimize (LPF ABCD & BPF TZ/Order Goal Optimizer)."""

    filter_kind: Literal[
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
        "siw_cavity",
    ] = "microstrip_radial_stub"
    order: int = Field(default=5, ge=2, le=16)
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=6.0, le=40.0)
    rejection_goals: list[RejectionGoalItem] = Field(min_length=1, max_length=8)
    matrix: list[list[float]] | None = None
    substrate_preset: str = "rogers_4350b"
    er: FiniteFloat | None = Field(default=None, ge=1.0, le=100.0)
    tan_d: FiniteFloat | None = Field(default=None, ge=0.0, le=0.5)
    height_mm: FiniteFloat | None = Field(default=None, gt=0.0, le=50.0)
    copper_thickness_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=5.0)
    roughness_rq_um: FiniteFloat | None = Field(default=None, ge=0.0, le=20.0)
    z0_ohm: FiniteFloat = Field(default=50.0, ge=15.0, le=150.0)
    shield_enabled: bool = False
    shield_air_height_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    process_tier: Literal["standard_pcb", "rf_precision_pcb", "thin_film"] = "rf_precision_pcb"
    feed_mode: Literal["auto", "tapped", "coupled"] = "auto"
    min_gap_mm: FiniteFloat | None = Field(default=None, gt=0.01, le=2.0)
    lpf_z_high_ohm: FiniteFloat = Field(default=110.0, ge=20.0, le=240.0)
    lpf_z_low_ohm: FiniteFloat = Field(default=20.0, ge=5.0, le=100.0)
    radial_angle_deg: FiniteFloat = Field(default=60.0, ge=30.0, le=125.0)
    radial_butterfly: bool = True
    spiral_shape: Literal["t_stub", "square", "octagonal"] = "t_stub"
    unloaded_q: FiniteFloat | None = Field(default=None, gt=10.0, le=1e6)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        return _validate_matrix_field(v) if v is not None else None


class SiwDimensionRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/siw (Rectangular / Circular / Hexagonal SIW synthesis)."""

    matrix: list[list[float]]
    center_freq_mhz: FiniteFloat = Field(default=28000.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=1400.0, ge=1e-6, le=1e9)
    cavity_shape: Literal["rectangular", "circular", "hexagonal"] = "rectangular"
    substrate_preset: str = "rogers_5880"
    er: FiniteFloat | None = Field(default=None, ge=1.0, le=100.0)
    tan_d: FiniteFloat | None = Field(default=None, ge=0.0, le=0.5)
    height_mm: FiniteFloat | None = Field(default=None, gt=0.0, le=50.0)
    copper_thickness_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=5.0)
    roughness_id: str | None = None
    roughness_rq_um: FiniteFloat | None = Field(default=None, ge=0.0, le=20.0)
    z0_ohm: FiniteFloat = Field(default=50.0, ge=15.0, le=150.0)
    via_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=10.0)
    via_pitch_mm: FiniteFloat | None = Field(default=None, gt=0.10, le=25.0)
    feed_type: Literal["microstrip_taper", "gcpw_taper", "coax_probe"] = "microstrip_taper"
    process_tier: Literal["standard_pcb", "rf_precision_pcb", "thin_film"] = "rf_precision_pcb"
    min_gap_mm: FiniteFloat | None = Field(default=None, gt=0.01, le=2.0)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)


class SteppedLpfRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/lpf."""

    order: int = Field(default=5, ge=2, le=16)
    cutoff_freq_mhz: FiniteFloat = Field(default=2000.0, ge=1e-6, le=1e9)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=0.0, lt=60.0)
    z0_ohm: FiniteFloat = Field(default=50.0, ge=10.0, le=150.0)
    z_high_ohm: FiniteFloat = Field(default=110.0, ge=20.0, le=240.0)
    z_low_ohm: FiniteFloat = Field(default=20.0, ge=5.0, le=100.0)
    er: FiniteFloat = Field(default=4.4, ge=1.0, le=100.0)
    height_mm: FiniteFloat = Field(default=1.6, gt=0.0, le=50.0)
    thickness_mm: FiniteFloat = Field(default=0.035, ge=0.0, le=5.0)
    min_gap_mm: FiniteFloat | None = Field(default=None, ge=0.01, le=2.0)


class CoaxialDimensionRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/coaxial."""

    matrix: list[list[float]]
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    outer_diameter_mm: FiniteFloat = Field(default=24.0, gt=0.5, le=500.0)
    inner_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=400.0)
    electrical_length_deg: FiniteFloat = Field(default=72.0, ge=30.0, le=89.5)
    material: Literal["silver", "copper", "gold", "aluminum", "brass"] = "silver"
    resonator_material: Literal["silver", "copper", "gold", "aluminum", "brass"] | None = None
    screw_material: Literal["silver", "invar_silver", "copper", "brass", "stainless_steel"] = "silver"
    er: FiniteFloat = Field(default=1.0, ge=1.0, le=100.0)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)


class WaveguideDimensionRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/waveguide."""

    mode: Literal["rect", "circular", "siw"] = "rect"
    matrix: list[list[float]] | None = None
    center_freq_mhz: FiniteFloat = Field(default=10000.0, ge=1.0, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=300.0, ge=1e-3, le=1e8)
    a_mm: FiniteFloat = Field(default=22.86, gt=0.1, le=500.0)
    b_mm: FiniteFloat = Field(default=10.16, gt=0.1, le=500.0)
    radius_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=500.0)
    order: int = Field(default=4, ge=2, le=16)
    dual_mode: bool = False
    include_3d_mesh: bool = False
    export_fmt: Literal["none", "step", "dxf"] = "none"
    material: Literal["silver", "copper", "gold", "aluminum", "brass"] = "silver"
    er: FiniteFloat = Field(default=3.55, ge=1.0, le=100.0)
    height_mm: FiniteFloat = Field(default=0.508, gt=0.05, le=50.0)
    via_diameter_mm: FiniteFloat = Field(default=0.4, gt=0.02, le=20.0)
    via_pitch_mm: FiniteFloat = Field(default=0.75, gt=0.05, le=50.0)
    cutoff_ratio: FiniteFloat = Field(default=0.72, gt=0.5, lt=0.92)


class SingleResonatorSimRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/unit-sim."""

    kind: Literal[
        "coaxial",
        "microstrip",
        "lpf",
        "waveguide_rect",
        "waveguide_circular",
        "waveguide_siw",
    ] = "coaxial"
    material: Literal["silver", "copper", "gold", "aluminum", "brass"] = "silver"
    resonator_material: Literal["silver", "copper", "gold", "aluminum", "brass"] | None = None
    screw_material: Literal["silver", "invar_silver", "copper", "brass", "stainless_steel"] = "silver"
    er: FiniteFloat = Field(default=1.0, ge=1.0, le=100.0)
    tan_delta: FiniteFloat = Field(default=0.0015, ge=0.0, le=0.2)
    external_qe: FiniteFloat = Field(default=180.0, ge=2.0, le=50000.0)
    num_points: int = Field(default=241, ge=41, le=1001)
    # Coaxial
    outer_diameter_mm: FiniteFloat = Field(default=24.0, gt=0.5, le=500.0)
    inner_diameter_mm: FiniteFloat = Field(default=6.68, gt=0.1, le=400.0)
    rod_length_mm: FiniteFloat = Field(default=25.0, gt=0.2, le=500.0)
    cavity_height_mm: FiniteFloat = Field(default=27.5, gt=0.6, le=600.0)
    tuning_screw_depth_mm: FiniteFloat = Field(default=0.0, ge=-5.0, le=100.0)
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=30.0)
    post_cross_section: Literal["circular", "square"] = "circular"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_diel_enabled: bool = False
    top_diel_preset: Literal["alumina_996", "ptfe", "fused_quartz", "bzt_29", "zst_36", "custom"] = "alumina_996"
    top_diel_er: FiniteFloat = Field(default=9.8, ge=1.0, le=200.0)
    top_diel_tan_d: FiniteFloat = Field(default=0.0002, ge=0.0, le=0.2)
    top_diel_od_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_diel_id_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=400.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=1.5, gt=0.02, le=100.0)
    top_hat_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_hat_thickness_mm: FiniteFloat = Field(default=3.0, gt=0.1, le=100.0)
    hollow_bore_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=350.0)
    hollow_bore_depth_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=450.0)
    tuning_screw_diameter_mm: FiniteFloat = Field(default=3.0, gt=0.2, le=50.0)
    # Microstrip
    width_mm: FiniteFloat = Field(default=1.2, gt=0.02, le=200.0)
    length_mm: FiniteFloat = Field(default=20.0, gt=0.2, le=500.0)
    height_mm: FiniteFloat = Field(default=1.27, gt=0.05, le=50.0)
    thickness_mm: FiniteFloat = Field(default=0.035, ge=0.0, le=5.0)
    # LPF unit cell
    cutoff_freq_mhz: FiniteFloat = Field(default=2000.0, ge=1.0, le=1e9)
    z0_ohm: FiniteFloat = Field(default=50.0, ge=10.0, le=200.0)
    z_high_ohm: FiniteFloat = Field(default=120.0, ge=20.0, le=300.0)
    w_high_mm: FiniteFloat = Field(default=0.4, gt=0.02, le=100.0)
    l_high_mm: FiniteFloat = Field(default=8.0, gt=0.1, le=500.0)
    z_low_ohm: FiniteFloat = Field(default=20.0, ge=2.0, le=100.0)
    w_low_mm: FiniteFloat = Field(default=9.0, gt=0.02, le=200.0)
    l_low_mm: FiniteFloat = Field(default=6.0, gt=0.1, le=500.0)
    # Waveguide / SIW
    a_mm: FiniteFloat = Field(default=22.86, gt=0.1, le=500.0)
    b_mm: FiniteFloat = Field(default=10.16, gt=0.1, le=500.0)
    cavity_length_mm: FiniteFloat = Field(default=19.8, gt=0.2, le=500.0)
    radius_mm: FiniteFloat = Field(default=11.5, gt=0.1, le=500.0)
    a_siw_mm: FiniteFloat = Field(default=6.5, gt=0.2, le=500.0)
    via_diameter_mm: FiniteFloat = Field(default=0.4, gt=0.02, le=20.0)
    via_pitch_mm: FiniteFloat = Field(default=0.75, gt=0.05, le=50.0)


class CoaxialRodSolveRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/solve-rod."""

    target_f0_mhz: FiniteFloat = Field(default=2400.0, ge=1.0, le=1e9)
    outer_diameter_mm: FiniteFloat = Field(default=24.0, gt=0.5, le=500.0)
    inner_diameter_mm: FiniteFloat = Field(default=6.68, gt=0.1, le=400.0)
    cavity_height_mm: FiniteFloat = Field(default=28.0, gt=0.6, le=600.0)
    er: FiniteFloat = Field(default=1.0, ge=1.0, le=100.0)
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=30.0)
    post_cross_section: Literal["circular", "square"] = "circular"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_diel_enabled: bool = False
    top_diel_preset: Literal["alumina_996", "ptfe", "fused_quartz", "bzt_29", "zst_36", "custom"] = "alumina_996"
    top_diel_er: FiniteFloat = Field(default=9.8, ge=1.0, le=200.0)
    top_diel_tan_d: FiniteFloat = Field(default=0.0002, ge=0.0, le=0.2)
    top_diel_od_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_diel_id_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=400.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=1.5, gt=0.02, le=100.0)
    top_hat_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_hat_thickness_mm: FiniteFloat = Field(default=3.0, gt=0.1, le=100.0)
    hollow_bore_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=350.0)
    hollow_bore_depth_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=450.0)
    tuning_screw_diameter_mm: FiniteFloat = Field(default=3.0, gt=0.2, le=50.0)
    tuning_screw_depth_mm: FiniteFloat = Field(default=0.0, ge=-5.0, le=100.0)
    solve_mode: Literal["fixed_height", "fixed_gap_miniaturize"] = "fixed_height"
    target_top_gap_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=200.0)
    target_residual_air_gap_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=200.0)


class TapQeSweepRequest(StrictBaseModel):
    """Request payload for POST /api/v1/dimension/tap-qe-sweep."""

    tap_style: Literal["direct_tap", "capacitive_probe", "inductive_loop"] = "direct_tap"
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1.0, le=1e9)
    outer_diameter_mm: FiniteFloat = Field(default=24.0, gt=0.5, le=500.0)
    inner_diameter_mm: FiniteFloat = Field(default=6.68, gt=0.1, le=400.0)
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=30.0)
    post_cross_section: Literal["circular", "square"] = "circular"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_diel_enabled: bool = False
    top_diel_preset: Literal["alumina_996", "ptfe", "fused_quartz", "bzt_29", "zst_36", "custom"] = "alumina_996"
    top_diel_er: FiniteFloat = Field(default=9.8, ge=1.0, le=200.0)
    top_diel_tan_d: FiniteFloat = Field(default=0.0002, ge=0.0, le=0.2)
    top_diel_od_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_diel_id_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=400.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=1.5, gt=0.02, le=100.0)
    top_hat_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_hat_thickness_mm: FiniteFloat = Field(default=3.0, gt=0.1, le=100.0)
    rod_length_mm: FiniteFloat = Field(default=25.0, gt=0.2, le=500.0)
    cavity_height_mm: FiniteFloat | None = Field(default=None, gt=0.6, le=500.0)
    port_height_in_mm: FiniteFloat | None = Field(default=None, gt=0.15, le=500.0)
    port_height_out_mm: FiniteFloat | None = Field(default=None, gt=0.15, le=500.0)
    flange_half_height_mm: FiniteFloat = Field(default=6.35, gt=0.2, le=50.0)
    insulator_radius_mm: FiniteFloat = Field(default=1.025, gt=0.15, le=20.0)
    tap_connection_style: Literal["integral_arm", "bent_pin"] = "integral_arm"
    tap_arm_width_mm: FiniteFloat = Field(default=2.0, gt=0.1, le=12.0)
    tap_arm_thickness_mm: FiniteFloat = Field(default=1.8, gt=0.1, le=12.0)
    tap_wall_clearance_mm: FiniteFloat = Field(default=1.2, ge=0.12, le=6.0)
    target_qe_in: FiniteFloat = Field(default=24.0, gt=0.5, le=50000.0)
    target_qe_out: FiniteFloat = Field(default=24.0, gt=0.5, le=50000.0)
    z0_port_ohm: FiniteFloat = Field(default=50.0, ge=10.0, le=200.0)
    er: FiniteFloat = Field(default=1.0, ge=1.0, le=100.0)


# --- Phase 4 Schemas: Coupling Matrix Extraction & Diagnostics (CME) ---


class CmePortPhaseSchema(StrictBaseModel):
    """Estimated port phase loading offset and group delay."""

    port1_phase_deg: FiniteFloat
    port2_phase_deg: FiniteFloat
    port1_delay_ns: FiniteFloat
    port2_delay_ns: FiniteFloat
    port1_slope_rad_per_omega: FiniteFloat
    port2_slope_rad_per_omega: FiniteFloat


class CmeResonatorDetuningSchema(StrictBaseModel):
    """Per-resonator frequency detuning and loss estimate."""

    index: int
    label: str
    ideal_mii: FiniteFloat
    extracted_mii: FiniteFloat
    delta_mii: FiniteFloat
    delta_freq_mhz: FiniteFloat
    estimated_qu: FiniteFloat | None = None
    current_screw_depth_mm: FiniteFloat | None = None
    recommended_screw_delta_mm: FiniteFloat | None = None
    recommended_screw_depth_mm: FiniteFloat | None = None
    screw_sensitivity_mhz_per_mm: FiniteFloat | None = None
    screw_limit_hit: Literal["max_depth", "min_depth"] | None = None
    remaining_freq_mhz: FiniteFloat | None = None


class CmeCavityHintSchema(StrictBaseModel):
    """Optional coaxial cavity geometry hint for converting CME Δf (MHz) into exact screw Δd (mm)."""

    cavity_width_mm: FiniteFloat = Field(default=20.0, gt=0.8, le=500.0)
    cavity_height_mm: FiniteFloat = Field(default=20.0, gt=0.6, le=500.0)
    rod_diameter_mm: FiniteFloat = Field(default=6.0, gt=0.2, le=200.0)
    rod_length_mm: FiniteFloat = Field(default=16.0, gt=0.2, le=450.0)
    rod_lengths_mm: list[FiniteFloat] | None = None
    tuning_screw_diameter_mm: FiniteFloat = Field(default=2.0, gt=0.2, le=50.0)
    tuning_screw_diameters_mm: list[FiniteFloat] | None = None
    tuning_screw_depth_mm: FiniteFloat = Field(default=1.5, ge=0.0, le=200.0)
    tuning_screw_depths_mm: list[FiniteFloat] | None = None
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=30.0)
    post_cross_section: Literal["circular", "square"] = "circular"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_diel_enabled: bool = False
    top_diel_preset: Literal["alumina_996", "ptfe", "fused_quartz", "bzt_29", "zst_36", "custom"] = "alumina_996"
    top_diel_er: FiniteFloat = Field(default=9.8, ge=1.0, le=200.0)
    top_diel_tan_d: FiniteFloat = Field(default=0.0002, ge=0.0, le=0.2)
    top_diel_od_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_diel_id_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=400.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=1.5, gt=0.02, le=100.0)
    top_hat_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=300.0)
    top_hat_thickness_mm: FiniteFloat = Field(default=3.0, gt=0.1, le=100.0)
    hollow_bore_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=150.0)
    hollow_bore_depth_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=400.0)
    iris_widths_mm: list[FiniteFloat] | None = None
    post_spacings_mm: list[FiniteFloat] | None = None
    tap_heights_mm: list[FiniteFloat] | None = None
    channel_mode: Literal["iris_septum", "open_channel"] = "iris_septum"
    material: Literal["silver", "copper", "aluminum", "brass", "gold"] = "silver"


class CmeCouplingErrorSchema(StrictBaseModel):
    """Per-coupling extracted vs ideal error with optional physical geometry correction hint."""

    row: int
    col: int
    label: str
    ideal_value: FiniteFloat
    extracted_value: FiniteFloat
    delta_value: FiniteFloat
    error_pct: FiniteFloat | None = None
    physical_param: str | None = None
    recommended_delta_mm: FiniteFloat | None = None
    tuning_hint: str | None = None


class CmeExtractRequest(StrictBaseModel):
    """Request payload for POST /api/v1/extract/matrix.

    Accepts either standard Touchstone `.s2p` text (`s2p_text`) or explicit
    `freq_mhz` + complex S-parameter real/imag arrays.
    """

    s2p_text: str | None = None
    freq_mhz: list[FiniteFloat] | None = None
    s11_re: list[FiniteFloat] | None = None
    s11_im: list[FiniteFloat] | None = None
    s21_re: list[FiniteFloat] | None = None
    s21_im: list[FiniteFloat] | None = None
    s22_re: list[FiniteFloat] | None = None
    s22_im: list[FiniteFloat] | None = None

    order: int = Field(..., ge=2, le=16)
    center_freq_mhz: FiniteFloat = Field(..., ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(..., ge=1e-6, le=1e9)
    target_topology: Literal[
        "folded", "inline", "cq", "ct", "cul_de_sac", "box", "extended_box", "custom"
    ] = "folded"
    target_matrix: list[list[float]] | None = None
    sparsity_mask: list[list[bool]] | None = None
    remove_port_phase: bool = True
    fit_loss: Literal["none", "uniform", "nonuniform"] = "uniform"
    crop_span_factor: FiniteFloat | None = Field(default=None, ge=1.2, le=20.0)
    smooth_window: int = Field(default=0, ge=0, le=51)
    allow_corner_parasitics: bool = False
    td_gate_enabled: bool = False
    td_gate_start_ns: FiniteFloat | None = None
    td_gate_stop_ns: FiniteFloat | None = None
    cavity_geometry: CmeCavityHintSchema | None = None

    @field_validator("target_matrix")
    @classmethod
    def _check_target_matrix(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is None:
            return None
        return _validate_matrix_field(v)


class CmeResponseData(StrictBaseModel):
    """Extracted coupling matrix, curve overlay, and Delta-M diagnostics."""

    task_id: str
    extracted_matrix: CouplingMatrixResult
    delta_matrix: list[list[FiniteFloat]] | None = None
    port_phase: CmePortPhaseSchema
    estimated_unloaded_q: list[FiniteFloat | None]
    mean_unloaded_q: FiniteFloat | None = None
    freq_mhz: list[FiniteFloat]
    measured_s11_db: list[FiniteFloat]
    measured_s21_db: list[FiniteFloat]
    measured_s22_db: list[FiniteFloat]
    reconstructed_s11_db: list[FiniteFloat]
    reconstructed_s21_db: list[FiniteFloat]
    reconstructed_s22_db: list[FiniteFloat]
    deembedded_s11_phase_deg: list[FiniteFloat]
    reconstructed_s11_phase_deg: list[FiniteFloat]
    complex_rmse: FiniteFloat
    passband_s11_rmse_db: FiniteFloat
    passband_s21_rmse_db: FiniteFloat
    passband_rmse_db: FiniteFloat
    resonator_detunings: list[CmeResonatorDetuningSchema]
    coupling_errors: list[CmeCouplingErrorSchema]
    method_used: str
    converged: bool
    blind_port_sign_ambiguity: bool = False


class CmeSyntheticS2PRequest(StrictBaseModel):
    """Request payload for POST /api/v1/extract/synthetic-s2p."""

    matrix: list[list[float]]
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    detune_pct: FiniteFloat = Field(default=12.0, ge=0.0, le=50.0)
    unloaded_q: FiniteFloat = Field(default=2500.0, gt=0.0, le=1e7)
    port1_phase_deg: FiniteFloat = Field(default=68.0, ge=-360.0, le=360.0)
    port2_phase_deg: FiniteFloat = Field(default=-132.0, ge=-360.0, le=360.0)
    port1_slope_rad: FiniteFloat = Field(default=-0.18, ge=-5.0, le=5.0)
    port2_slope_rad: FiniteFloat = Field(default=-0.14, ge=-5.0, le=5.0)
    noise_db: FiniteFloat = Field(default=-60.0, ge=-120.0, le=-15.0)
    num_points: int = Field(default=251, ge=51, le=2001)
    span_factor: FiniteFloat = Field(default=3.0, ge=1.5, le=10.0)
    seed: int = 42

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)


class CmeSyntheticS2PData(StrictBaseModel):
    """Generated synthetic measured .s2p text and ground-truth perturbed matrix."""

    s2p_text: str
    perturbed_matrix: list[list[FiniteFloat]]
    detune_pct: FiniteFloat
    unloaded_q: FiniteFloat
    noise_db: FiniteFloat
    port1_phase_deg: FiniteFloat
    port2_phase_deg: FiniteFloat


# --- Phase 5 Schemas: EM Bridge, Calibration Wizard, Space Mapping & 3D CAD ---


class EmCalibrationRequest(StrictBaseModel):
    """Request payload for POST /api/v1/em/calibration."""

    matrix: list[list[float]]
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    filter_kind: Literal["coaxial_cavity", "microstrip_hairpin"] = "coaxial_cavity"
    cavity_width_mm: FiniteFloat = Field(default=24.0, gt=0.8, le=500.0)
    iris_thickness_mm: FiniteFloat = Field(default=3.0, ge=0.0, le=20.0)
    iris_coupling_screw_depth_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=100.0)
    channel_mode: Literal["iris_septum", "open_channel"] | None = None
    end_wall_clearances_mm: tuple[FiniteFloat, FiniteFloat] | None = None
    cross_coupling_style: Literal[
        "capacitive_probe",
        "reversed_post",
        "interdigital_inline",
        "coupling_screw_window",
        "inductive_iris",
    ] = "capacitive_probe"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_diel_enabled: bool = False
    top_diel_preset: Literal["alumina_996", "ptfe", "fused_quartz", "bzt_29", "zst_36", "custom"] = "alumina_996"
    top_diel_er: FiniteFloat = Field(default=9.8, ge=1.0, le=200.0)
    top_diel_tan_d: FiniteFloat = Field(default=0.0002, ge=0.0, le=0.2)
    top_diel_od_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_diel_id_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=400.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=1.5, gt=0.02, le=100.0)
    post_cross_section: Literal["circular", "square"] = "circular"
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=30.0)
    cavity_height_mm: FiniteFloat | None = Field(default=None, gt=0.6, le=500.0)
    rod_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    top_hat_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=400.0)
    top_hat_thickness_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=200.0)
    hollow_bore_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=350.0)
    hollow_bore_depth_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=450.0)
    housing_material: Literal["silver", "copper", "aluminum", "brass", "gold"] = "silver"
    resonator_material: Literal["silver", "copper", "aluminum", "brass", "gold"] | None = None
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall"
    substrate_er: FiniteFloat = Field(default=10.2, ge=1.0, le=100.0)
    substrate_height_mm: FiniteFloat = Field(default=1.27, gt=0.05, le=50.0)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)


class SpaceMappingRequest(StrictBaseModel):
    """Request payload for POST /api/v1/em/space-mapping."""

    matrix: list[list[float]]
    topology: str = "inline"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    filter_kind: Literal["coaxial_cavity", "microstrip_hairpin"] = "coaxial_cavity"
    target_rl_db: FiniteFloat = Field(default=18.5, gt=5.0, lt=45.0)
    max_iterations: int = Field(default=7, ge=1, le=15)
    cavity_width_mm: FiniteFloat = Field(default=24.0, gt=0.8, le=500.0)
    cavity_height_mm: FiniteFloat | None = Field(default=None, gt=0.6, le=500.0)
    rod_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    rod_lengths_mm: list[FiniteFloat] | None = None
    iris_widths_mm: list[FiniteFloat] | None = None
    post_spacings_mm: list[FiniteFloat] | None = None
    channel_mode: Literal["iris_septum", "open_channel"] | None = None
    end_wall_clearances_mm: tuple[FiniteFloat, FiniteFloat] | None = None
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=30.0)
    post_cross_section: Literal["circular", "square"] = "circular"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_diel_enabled: bool = False
    top_diel_preset: Literal["alumina_996", "ptfe", "fused_quartz", "bzt_29", "zst_36", "custom"] = "alumina_996"
    top_diel_er: FiniteFloat = Field(default=9.8, ge=1.0, le=200.0)
    top_diel_tan_d: FiniteFloat = Field(default=0.0002, ge=0.0, le=0.2)
    top_diel_od_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_diel_id_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=400.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=1.5, gt=0.02, le=100.0)
    top_hat_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=400.0)
    top_hat_thickness_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=200.0)
    hollow_bore_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=350.0)
    hollow_bore_depth_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=450.0)
    housing_material: Literal["silver", "copper", "aluminum", "brass", "gold"] = "silver"
    resonator_material: Literal["silver", "copper", "aluminum", "brass", "gold"] | None = None
    tap_heights_mm: tuple[FiniteFloat, FiniteFloat] | None = None
    cross_dims_mm: list[FiniteFloat] | None = None
    substrate_er: FiniteFloat = Field(default=10.2, ge=1.0, le=100.0)
    substrate_height_mm: FiniteFloat = Field(default=1.27, gt=0.05, le=50.0)
    enable_margin_barrier: bool = True
    enable_design_centering: bool = False
    cnc_tolerance_mm: FiniteFloat = Field(default=0.02, ge=0.001, le=0.5)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)


class Geometry3DRequest(StrictBaseModel):
    """Request payload for POST /api/v1/em/geometry/preview and /export."""

    filter_kind: Literal[
        "coaxial_cavity",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
        "siw_cavity",
        "waveguide_iris",
        "waveguide_circular",
        "bandstop_notch",
        "dielectric_resonator",
        "diplexer_manifold",
    ] = "coaxial_cavity"
    matrix: list[list[float]] | None = None
    order: int = Field(default=4, ge=2, le=16)
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=3.0, le=50.0)
    # Optional explicit physical overrides (e.g. from converged Space Mapping design)
    cavity_width_mm: FiniteFloat = Field(default=24.0, gt=0.8, le=500.0)
    cavity_height_mm: FiniteFloat | None = Field(default=None, gt=0.6, le=500.0)
    rod_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    rod_lengths_mm: list[FiniteFloat] | None = None
    iris_widths_mm: list[FiniteFloat] | None = None
    iris_heights_mm: list[FiniteFloat] | None = None
    iris_thicknesses_mm: list[FiniteFloat] | None = None
    iris_screw_depths_mm: list[FiniteFloat] | None = None
    cross_iris: list[tuple[int, int, FiniteFloat]] | None = None
    negative_cross_pairs: list[tuple[int, int]] | None = None
    cross_probe_pens_mm: list[tuple[int, int, FiniteFloat]] | None = None
    tuning_screw_depths_mm: list[FiniteFloat] | None = None
    tuning_screw_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.4, le=30.0)
    tuning_screw_diameters_mm: list[FiniteFloat] | None = None
    iris_screw_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.4, le=30.0)
    iris_screw_diameters_mm: list[FiniteFloat] | None = None
    iris_thickness_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=30.0)
    channel_mode: Literal["iris_septum", "open_channel"] | None = None
    post_spacings_mm: list[FiniteFloat] | None = None
    end_wall_clearances_mm: tuple[FiniteFloat, FiniteFloat] | None = None
    wall_thickness_mm: FiniteFloat = Field(default=4.0, ge=0.5, le=30.0)
    cover_thickness_mm: FiniteFloat | None = Field(default=None, ge=0.4, le=30.0)
    side_wall_thickness_mm: FiniteFloat | None = Field(default=None, ge=0.4, le=30.0)
    port_wall_thickness_mm: FiniteFloat | None = Field(default=None, ge=0.4, le=30.0)
    iris_coupling_screw_depth_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=100.0)
    tap_heights_mm: tuple[FiniteFloat, FiniteFloat] | None = None
    port_heights_mm: tuple[FiniteFloat, FiniteFloat] | None = None
    feedthrough_preset: Literal[
        "bead_038",
        "bead_030",
        "bead_050",
        "bead_0635",
        "sma_ptfe_127",
        "conn_185_ptfe_030",
        "bead_020_mmwave",
        "custom",
    ] = "bead_038"
    feedthrough_dielectric: Literal["corning_7070", "sealing_glass_48", "ptfe", "custom"] = "corning_7070"
    feedthrough_er: FiniteFloat = Field(default=4.1, ge=1.0, le=30.0)
    feedthrough_tand: FiniteFloat = Field(default=0.0006, ge=0.0, le=0.2)
    feedthrough_pin_diameter_mm: FiniteFloat = Field(default=0.38, ge=0.12, le=2.5)
    feedthrough_diel_diameter_mm: FiniteFloat | None = Field(default=2.05, ge=0.35, le=12.0)
    feedthrough_sleeve_diameter_mm: FiniteFloat | None = Field(default=2.50, ge=0.6, le=15.0)
    feedthrough_pin_protrusion_mm: FiniteFloat = Field(default=1.8, ge=0.15, le=8.0)
    tap_connection_style: Literal["integral_arm", "bent_pin"] = "integral_arm"
    tap_arm_width_mm: FiniteFloat = Field(default=2.0, gt=0.1, le=12.0)
    tap_arm_thickness_mm: FiniteFloat = Field(default=1.8, gt=0.1, le=12.0)
    tap_wall_clearance_mm: FiniteFloat = Field(default=1.2, ge=0.12, le=6.0)
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=30.0)
    post_cross_section: Literal["circular", "square"] = "circular"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_diel_enabled: bool = False
    top_diel_preset: Literal["alumina_996", "ptfe", "fused_quartz", "bzt_29", "zst_36", "custom"] = "alumina_996"
    top_diel_er: FiniteFloat = Field(default=9.8, ge=1.0, le=200.0)
    top_diel_tan_d: FiniteFloat = Field(default=0.0002, ge=0.0, le=0.2)
    top_diel_od_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_diel_id_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=400.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=1.5, gt=0.02, le=100.0)
    top_hat_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=300.0)
    top_hat_thickness_mm: FiniteFloat = Field(default=3.0, gt=0.1, le=100.0)
    hollow_bore_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=200.0)
    hollow_bore_depth_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=450.0)
    tap_style: Literal["direct_tap", "capacitive_probe", "inductive_loop"] = "direct_tap"
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall"
    probe_gap_mm: FiniteFloat = Field(default=1.2, gt=0.05, le=100.0)
    loop_area_mm2: FiniteFloat = Field(default=18.0, gt=0.2, le=5000.0)
    cross_coupling_style: Literal[
        "capacitive_probe",
        "reversed_post",
        "interdigital_inline",
        "coupling_screw_window",
        "inductive_iris",
    ] = "capacitive_probe"
    housing_material: Literal["silver", "copper", "aluminum", "brass", "gold"] = "silver"
    resonator_material: Literal["silver", "copper", "aluminum", "brass", "gold"] | None = None
    screw_material: Literal["silver", "invar_silver", "copper", "brass", "stainless_steel"] = "silver"
    waveport_deembed: bool = True
    substrate_preset: str = "rogers_4350b"
    substrate_er: FiniteFloat | None = Field(default=None, ge=1.0, le=100.0)
    substrate_tan_d: FiniteFloat | None = Field(default=None, ge=0.0, le=0.5)
    substrate_height_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=50.0)
    copper_thickness_mm: FiniteFloat | None = Field(default=None, ge=0.001, le=5.0)
    roughness_rq_um: FiniteFloat | None = Field(default=None, ge=0.0, le=20.0)
    z0_ohm: FiniteFloat = Field(default=50.0, ge=15.0, le=150.0)
    strip_widths_mm: list[FiniteFloat] | None = None
    strip_lengths_mm: list[FiniteFloat] | None = None
    gaps_mm: list[FiniteFloat] | None = None
    feed_width_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=50.0)
    feed_length_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=200.0)
    miter_cut_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=50.0)
    tap_offset_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=200.0)
    tap_offset_in_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=200.0)
    tap_offset_out_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=200.0)
    feed_mode: Literal["auto", "tapped", "coupled"] = "auto"
    min_gap_mm: FiniteFloat | None = Field(default=None, gt=0.01, le=2.0)
    io_coupled_gap_mm: FiniteFloat | None = Field(default=None, gt=0.01, le=20.0)
    ground_via_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=10.0)
    open_loop_side_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    open_loop_gap_mm: FiniteFloat | None = Field(default=None, gt=0.02, le=50.0)
    cross_coupling_gap_mm: FiniteFloat | None = Field(default=None, gt=0.02, le=50.0)
    cross_coupling_electric: bool = True
    cross_coupling_gaps: list[tuple[int, int, FiniteFloat, bool]] | None = None
    shield_enabled: bool = False
    shield_air_height_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    process_tier: Literal["standard_pcb", "rf_precision_pcb", "thin_film"] = "rf_precision_pcb"
    # Advanced planar topology parameters (Stub-LC / Radial-Stub / Spiral-LC / Stepped-Z LPF)
    lpf_z_high_ohm: FiniteFloat = Field(default=110.0, ge=20.0, le=240.0)
    lpf_z_low_ohm: FiniteFloat = Field(default=20.0, ge=5.0, le=100.0)
    radial_angle_deg: FiniteFloat = Field(default=60.0, ge=30.0, le=125.0)
    radial_butterfly: bool = True
    spiral_shape: Literal["t_stub", "square", "octagonal"] = "t_stub"
    stub_ind_z_ohm: FiniteFloat = Field(default=75.0, ge=30.0, le=140.0)
    stub_cap_z_ohm: FiniteFloat = Field(default=28.0, ge=10.0, le=80.0)
    rejection_goals: list[RejectionGoalItem] | None = Field(default=None, max_length=8)
    stages: list[dict] | None = None
    # SIW fields
    siw_cavity_shape: Literal["rectangular", "circular", "hexagonal"] = "rectangular"
    siw_layout: Literal["inline", "folded_cq", "triplet_ct", "box_grid", "cul_de_sac"] = "inline"
    siw_feed_type: Literal["microstrip_taper", "gcpw_taper", "coax_probe"] = "microstrip_taper"
    via_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=10.0)
    via_pitch_mm: FiniteFloat | None = Field(default=None, gt=0.10, le=25.0)
    siw_cavities: list[list[FiniteFloat]] | None = None
    siw_iris_apertures: list[list[FiniteFloat]] | None = None
    siw_cross_slots: list[list[FiniteFloat]] | None = None
    taper_width_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=100.0)
    taper_length_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=100.0)
    cpw_gap_mm: FiniteFloat | None = Field(default=None, gt=0.02, le=20.0)
    probe_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=10.0)
    antipad_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.10, le=25.0)
    probe_inset_mm: FiniteFloat | None = Field(default=None, gt=0.05, le=100.0)
    equivalent_wall_mode: bool = False
    # Rectangular waveguide inductive-iris parameters (when filter_kind == "waveguide_iris")
    band_name: str | None = None
    a_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=500.0)
    b_mm: FiniteFloat | None = Field(default=None, gt=0.25, le=300.0)
    cavity_lengths_mm: list[FiniteFloat] | None = None
    port_stub_length_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=200.0)
    # Circular waveguide & bandstop / notch parameters
    radius_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=500.0)
    iris_diameters_mm: list[FiniteFloat] | None = None
    dual_mode: bool = False
    stopband_bw_mhz: FiniteFloat | None = Field(default=None, gt=0.1, le=5e4)
    implementation_style: Literal["coax_notch", "microstrip_stub"] = "coax_notch"
    prototype_g_values: list[FiniteFloat] | None = None
    # Dielectric resonator (TE01δ) parameters
    puck_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=200.0)
    puck_height_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=150.0)
    support_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=150.0)
    support_height_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=150.0)
    ceramic_preset: str = "zst_36"
    ceramic_er: FiniteFloat | None = Field(default=None, gt=1.0, le=300.0)
    ceramic_tan_d: FiniteFloat | None = Field(default=None, ge=0.0, le=0.5)
    ceramic_name: str | None = None
    aspect_ratio_h_over_d: FiniteFloat = Field(default=0.42, ge=0.25, le=0.75)
    shield_ratio: FiniteFloat = Field(default=1.65, ge=1.2, le=3.5)
    # 3-port manifold diplexer parameters
    low_order: int | None = Field(default=None, ge=2, le=12)
    high_order: int | None = Field(default=None, ge=2, le=12)
    low_freq_mhz: FiniteFloat | None = Field(default=None, ge=1.0, le=3e5)
    high_freq_mhz: FiniteFloat | None = Field(default=None, ge=1.0, le=3e5)
    low_bw_mhz: FiniteFloat | None = Field(default=None, ge=0.1, le=1e5)
    high_bw_mhz: FiniteFloat | None = Field(default=None, ge=0.1, le=1e5)
    low_cavity_width_mm: FiniteFloat | None = Field(default=None, gt=0.8, le=500.0)
    high_cavity_width_mm: FiniteFloat | None = Field(default=None, gt=0.8, le=500.0)
    low_rod_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    high_rod_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=200.0)
    low_rod_lengths_mm: list[FiniteFloat] | None = None
    high_rod_lengths_mm: list[FiniteFloat] | None = None
    low_iris_widths_mm: list[FiniteFloat] | None = None
    high_iris_widths_mm: list[FiniteFloat] | None = None
    manifold_length_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=200.0)
    fmt: Literal["step", "dxf", "gerber", "gerber_zip", "svg"] = "step"
    mesh_encoding: Literal["json", "f32_b64"] = "json"
    svg_dark_mode: bool = False

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is None:
            return None
        return _validate_matrix_field(v)


class EmScriptRequest(StrictBaseModel):
    """Request payload for POST /api/v1/em/scripts."""

    solver: Literal["pyaedt", "openems", "palace"] = "pyaedt"
    filter_kind: Literal[
        "coaxial_cavity",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
        "siw_cavity",
        "waveguide_iris",
        "waveguide_circular",
        "bandstop_notch",
        "dielectric_resonator",
        "diplexer_manifold",
    ] = "coaxial_cavity"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    study_type: Literal["driven_modal", "eigenmode"] = "driven_modal"
    aedt_version: str | None = None
    design: dict = Field(default_factory=dict)


class HfssLaunchRequest(Geometry3DRequest):
    """Request payload for POST /api/v1/em/hfss/launch (one-click native AEDT automation)."""

    study_type: Literal["driven_modal", "eigenmode"] = "driven_modal"
    run_simulation: bool = False
    non_graphical: bool = False
    half_symmetry: bool = False
    symmetry_mode: Literal["auto", "longitudinal_h", "even_odd", "none"] = "auto"
    aedt_version: str | None = None
    aedt_exe_path: str | None = None


class HfssUpdateVariablesRequest(StrictBaseModel):
    """Request payload for POST /api/v1/em/hfss/update-variables (in-place COM parameter sync)."""

    variables: dict[str, str]
    design_name: str | None = None
    odd_design_name: str | None = None
    run_simulation: bool = False
    aedt_version: str | None = None
    aedt_exe_path: str | None = None


class HfssPullS2pRequest(StrictBaseModel):
    """Request payload for POST /api/v1/em/hfss/pull-s2p (1-click COM pull of solved Touchstone S2P)."""

    design_name: str | None = None
    odd_design_name: str | None = None
    aedt_version: str | None = None
    aedt_exe_path: str | None = None


class HfssStoragePruneRequest(StrictBaseModel):
    """Request payload for POST /api/v1/em/hfss/storage/prune."""

    mode: Literal["mesh_only", "policy"] = "policy"
    keep_full_projects: int = Field(default=3, ge=0, le=50)
    keep_geom_only_projects: int = Field(default=2, ge=0, le=50)
    keep_var_jobs: int = Field(default=5, ge=0, le=100)
    keep_asm_sessions: int = Field(default=5, ge=0, le=50)


class HfssAutoAsmStartRequest(HfssLaunchRequest):
    """Request payload for POST /api/v1/em/hfss/auto-asm/start."""

    topology: str = "cq"
    mode: Literal["design_screwless", "screw_tune"] = "design_screwless"
    target_rl_db: FiniteFloat = Field(default=20.0, gt=5.0, lt=45.0)
    max_iterations: int = Field(default=6, ge=1, le=20)
    include_iris_heights: bool = False
    coarse_to_fine: bool = True
    verify_full_model: bool = True
    fixed_screw_depth_mm: FiniteFloat = Field(default=0.5, ge=0.0, le=20.0)
    nominal_iris_screw_depth_mm: FiniteFloat = Field(default=0.0, ge=0.0, le=20.0)
    two_stage_siw: bool = True
    snap_grid_mm: FiniteFloat = Field(default=0.01, ge=0.0, le=0.2)
    auto_writeback_project_id: str | None = None
    show_hfss_gui: bool = False
    use_adjoint_derivatives: bool = False
    enable_margin_barrier: bool = True
    enable_design_centering: bool = False
    cnc_tolerance_mm: FiniteFloat = Field(default=0.02, ge=0.001, le=0.5)


class HfssAutoAsmWritebackRequest(StrictBaseModel):
    """Request payload for POST /api/v1/em/hfss/auto-asm/{job_id}/writeback."""

    project_id: str = Field(min_length=1, max_length=80)
    revision_tag: str | None = Field(default=None, max_length=80)
    center_freq_mhz: FiniteFloat | None = Field(default=None, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat | None = Field(default=None, ge=1e-6, le=1e9)
    matrix: list[list[float]] | None = None
    topology: str | None = None


# --- Phase 6 Schemas: Computer-Aided Tuning (CAT / VNA) ---


class CatStartSessionRequest(StrictBaseModel):
    """Request payload for POST /api/v1/cat/session/start."""

    matrix: list[list[float]]
    topology: str = "folded"
    device_resource: str = "VIRTUAL::DETUNED_VNA::0"
    vendor_dialect: str | None = None
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    target_rl_db: FiniteFloat = Field(default=20.0, gt=5.0, lt=45.0)
    strategy: Literal["grouped_benefit", "linear_slope"] = "grouped_benefit"
    detune_severity_pct: FiniteFloat = Field(default=24.0, ge=1.0, le=50.0)
    unloaded_q: FiniteFloat = Field(default=4000.0, gt=50.0, le=1e7)
    noise_db: FiniteFloat = Field(default=-65.0, ge=-120.0, le=-20.0)
    seed: int = 42
    tuning_screw_diameters_mm: list[FiniteFloat] | None = None
    iris_screw_diameters_mm: list[FiniteFloat] | None = None
    sweep_points: int = Field(default=401, ge=51, le=1601)
    use_binary_real64: bool = True
    port1_delay_ps: FiniteFloat = Field(default=0.0, ge=-5000.0, le=5000.0)
    port2_delay_ps: FiniteFloat = Field(default=0.0, ge=-5000.0, le=5000.0)
    fixture_left_s2p: str | None = Field(default=None, max_length=2_000_000)
    fixture_right_s2p: str | None = Field(default=None, max_length=2_000_000)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)


class CatStepRequest(StrictBaseModel):
    """Request payload for POST /api/v1/cat/session/{session_id}/step."""

    manual_turns: dict[str, FiniteFloat] | None = None


class CatAutoTuneRequest(StrictBaseModel):
    """Request payload for POST /api/v1/cat/session/{session_id}/auto-tune."""

    max_steps: int = Field(default=10, ge=1, le=25)
    resume: bool = False


class HfssAutoAsmResumeRequest(StrictBaseModel):
    """Optional overrides for POST /api/v1/em/hfss/auto-asm/{job_id}/resume."""

    max_iterations: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["design_screwless", "screw_tune"] | None = None
    target_rl_db: FiniteFloat | None = Field(default=None, gt=5.0, lt=45.0)


class CncToleranceRequest(StrictBaseModel):
    """Request payload for POST /api/v1/analyze/cnc-tolerance."""

    matrix: list[list[float]]
    topology: str = "inline"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    rod_lengths_mm: list[FiniteFloat]
    cavity_height_mm: FiniteFloat = Field(default=28.0, gt=0.6, le=500.0)
    tuning_screw_diameters_mm: list[FiniteFloat]
    tuning_screw_depths_mm: list[FiniteFloat]
    iris_widths_mm: list[FiniteFloat] = Field(default_factory=list)
    rod_tol_mm: FiniteFloat = Field(default=0.02, gt=0.0, le=0.5)
    iris_tol_mm: FiniteFloat = Field(default=0.02, gt=0.0, le=0.5)
    target_rl_db: FiniteFloat = Field(default=18.0, gt=5.0, lt=45.0)
    num_samples: int = Field(default=300, ge=20, le=2000)
    unloaded_q: float | list[float] | None = Field(default=4000.0)
    seed: int = 42
    channel_mode: Literal["iris_septum", "open_channel"] = "iris_septum"
    cavity_width_mm: FiniteFloat | None = Field(default=None, gt=0.8, le=500.0)
    rod_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.1, le=400.0)
    top_diel_enabled: bool = False
    top_diel_preset: Literal["alumina_996", "ptfe", "fused_quartz", "bzt_29", "zst_36", "custom"] = "alumina_996"
    top_diel_er: FiniteFloat = Field(default=9.8, ge=1.0, le=200.0)
    top_diel_tan_d: FiniteFloat = Field(default=0.0002, ge=0.0, le=0.2)
    top_diel_od_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=450.0)
    top_diel_id_mm: FiniteFloat | None = Field(default=None, ge=0.0, le=400.0)
    top_diel_thickness_mm: FiniteFloat = Field(default=1.5, gt=0.02, le=100.0)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)

    @field_validator("tuning_screw_diameters_mm")
    @classmethod
    def _check_screw_diams(cls, v: list[float]) -> list[float]:
        for idx, d in enumerate(v):
            if not (math.isfinite(d) and 0.1 <= d <= 50.0):
                raise ValueError(f"tuning_screw_diameters_mm[{idx}] must be in [0.1, 50.0] mm, got {d}.")
        return v

    @field_validator("unloaded_q")
    @classmethod
    def _check_unloaded_q(cls, v: float | list[float] | None) -> float | list[float] | None:
        return _validate_unloaded_q_field(v)


class SpuriousAnalysisRequest(StrictBaseModel):
    """Request payload for POST /api/v1/analyze/spurious."""

    matrix: list[list[float]] | None = None
    order: int | None = Field(default=None, ge=2, le=16)
    filter_kind: str = "coaxial_cavity"
    filter_type: Literal["bandpass", "lowpass", "bandstop"] = "bandpass"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    return_loss_db: FiniteFloat = Field(default=20.0, gt=0.0, lt=80.0)
    unloaded_q: float | list[float] | None = None
    cavity_width_mm: FiniteFloat = Field(default=24.0, gt=0.5, le=500.0)
    cavity_height_mm: FiniteFloat = Field(default=24.0, gt=0.5, le=500.0)
    rod_length_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=500.0)
    radius_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=500.0)
    puck_diameter_mm: FiniteFloat | None = Field(default=None, gt=0.5, le=300.0)
    puck_height_mm: FiniteFloat | None = Field(default=None, gt=0.2, le=300.0)
    ch2_center_freq_mhz: FiniteFloat | None = Field(default=None, ge=1e-6, le=1e9)
    ch2_bandwidth_mhz: FiniteFloat | None = Field(default=None, ge=1e-6, le=1e9)
    substrate_er: FiniteFloat = Field(default=3.48, ge=1.0, le=150.0)
    substrate_h_mm: FiniteFloat = Field(default=0.508, gt=0.02, le=50.0)
    z0_ohm: FiniteFloat = Field(default=50.0, gt=5.0, le=200.0)
    lpf_z_high_ohm: FiniteFloat = Field(default=105.0, ge=20.0, le=240.0)
    lpf_z_low_ohm: FiniteFloat = Field(default=22.0, ge=5.0, le=100.0)
    radial_angle_deg: FiniteFloat = Field(default=60.0, ge=25.0, le=135.0)
    radial_butterfly: bool = True
    spiral_shape: Literal["t_stub", "square", "octagonal"] = "t_stub"
    stub_ind_z_ohm: FiniteFloat = Field(default=75.0, ge=30.0, le=140.0)
    stub_cap_z_ohm: FiniteFloat = Field(default=28.0, ge=10.0, le=80.0)
    rejection_goals: list[RejectionGoalItem] | None = Field(default=None, max_length=8)
    max_freq_mult: FiniteFloat = Field(default=4.5, ge=2.2, le=6.0)
    num_points: int = Field(default=601, ge=201, le=1201)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is None:
            return None
        return _validate_matrix_field(v)

    @field_validator("unloaded_q")
    @classmethod
    def _check_unloaded_q(cls, v: float | list[float] | None) -> float | list[float] | None:
        return _validate_unloaded_q_field(v)


class SensitivityTornadoRequest(StrictBaseModel):
    """Request payload for POST /api/v1/analyze/sensitivity."""

    matrix: list[list[float]]
    filter_type: Literal["bandpass", "lowpass"] = "bandpass"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    freq_tol_mhz: FiniteFloat = Field(default=0.5, gt=0.0, le=1000.0)
    coupling_tol_pct: FiniteFloat = Field(default=1.5, gt=0.0, le=50.0)
    unloaded_q: float | list[float] | None = None

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)

    @field_validator("unloaded_q")
    @classmethod
    def _check_unloaded_q(cls, v: float | list[float] | None) -> float | list[float] | None:
        return _validate_unloaded_q_field(v)


class LocalSensitivityRequest(StrictBaseModel):
    """Request payload for POST /api/v1/analyze/local-sensitivity."""

    matrix: list[list[float]]
    freq_mhz: FiniteFloat = Field(..., ge=0.0, le=1e9)
    filter_type: Literal["bandpass", "lowpass"] = "bandpass"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    unloaded_q: float | list[float] | None = None
    target_param: Literal["s11", "s21"] = "s11"

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)

    @field_validator("unloaded_q")
    @classmethod
    def _check_unloaded_q(cls, v: float | list[float] | None) -> float | list[float] | None:
        return _validate_unloaded_q_field(v)


class ParametricSweepRequest(StrictBaseModel):
    """Request payload for POST /api/v1/analyze/sweep."""

    matrix: list[list[float]]
    filter_type: Literal["bandpass", "lowpass"] = "bandpass"
    center_freq_mhz: FiniteFloat = Field(default=2400.0, ge=1e-6, le=1e9)
    bandwidth_mhz: FiniteFloat = Field(default=100.0, ge=1e-6, le=1e9)
    sweep_mode: Literal["matrix_entry", "unloaded_q"] = "matrix_entry"
    row: int = Field(default=1, ge=0, le=22)
    col: int = Field(default=1, ge=0, le=22)
    span_pct: FiniteFloat = Field(default=10.0, gt=0.0, le=80.0)
    freq_span_mhz: FiniteFloat = Field(default=2.0, gt=0.0, le=5000.0)
    q_min: FiniteFloat = Field(default=500.0, gt=50.0, le=1e7)
    q_max: FiniteFloat = Field(default=6000.0, gt=50.0, le=1e7)
    num_steps: int = Field(default=7, ge=3, le=9)
    unloaded_q: float | list[float] | None = None
    num_points: int = Field(default=301, ge=101, le=601)
    span_factor: FiniteFloat = Field(default=2.5, gt=0.5, le=10.0)

    @field_validator("matrix")
    @classmethod
    def _check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_matrix_field(v)

    @field_validator("unloaded_q")
    @classmethod
    def _check_unloaded_q(cls, v: float | list[float] | None) -> float | list[float] | None:
        return _validate_unloaded_q_field(v)


class TimeDomainGatePreviewRequest(StrictBaseModel):
    """Request payload for POST /api/v1/extract/td-gate-preview."""

    s2p_text: str = Field(..., min_length=10, max_length=5_000_000)
    gate_start_ns: FiniteFloat | None = None
    gate_stop_ns: FiniteFloat | None = None
    taper_fraction: FiniteFloat = Field(default=0.14, ge=0.02, le=0.45)




