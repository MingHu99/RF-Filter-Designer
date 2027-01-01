/**
 * Shared TypeScript types mirroring backend/app/schemas.py (Phase 0-2).
 */

export interface ComplexPoint {
  real: number
  imag: number
}

export interface TransmissionZero {
  real: number
  imag: number
}

export type PrototypeKind =
  | 'generalized_chebyshev'
  | 'chebyshev'
  | 'butterworth'
  | 'elliptic'

export type TopologyKind =
  | 'folded'
  | 'inline'
  | 'ct'
  | 'cq'
  | 'box'
  | 'extended_box'
  | 'cul_de_sac'
  | 'custom'

export interface FilterSpec {
  name: string
  filter_type: 'bandpass' | 'lowpass'
  prototype: PrototypeKind
  order: number
  return_loss_db: number
  stopband_attenuation_db: number
  center_freq_mhz: number
  bandwidth_mhz: number
  unloaded_q: number | number[] | null
  transmission_zeros: TransmissionZero[]
  topology: TopologyKind
}

export interface TopologyNode {
  id: string
  label: string
  kind: 'source' | 'load' | 'resonator' | 'nrn'
  self_coupling: number
  x: number
  y: number
}

export interface TopologyEdge {
  source: string
  target: string
  value: number
  kind: 'main' | 'cross' | 'io'
}

export interface TopologyGraph {
  nodes: TopologyNode[]
  edges: TopologyEdge[]
}

export interface MatrixSignature {
  order: number
  core_eigenvalues: number[]
  full_eigenvalues: number[]
  io_norm_sq: number[]
  port_self_couplings: number[]
  m_sl: number
  port_spectral_weights: number[][]
  abs_nonzero_multiset: number[]
  graph_hash: string
}

export interface CouplingMatrixResult {
  order: number
  topology: string
  node_labels: string[]
  matrix: number[][]
  provenance: string[]
  signature: MatrixSignature | null
  topology_graph: TopologyGraph | null
}

export interface PolynomialSummary {
  prototype: string
  eps: number
  eps_r: number
  reflection_zeros: ComplexPoint[]
  transmission_zeros: ComplexPoint[]
  poles: ComplexPoint[]
}

export interface FrequencyResponse {
  freq_mhz: number[]
  omega_norm: number[]
  s11_db: number[]
  s21_db: number[]
  s22_db: number[]
  s11_re: number[]
  s11_im: number[]
  s21_re: number[]
  s21_im: number[]
  s11_phase_deg: number[]
  s21_phase_deg: number[]
  group_delay_ns: number[]
}

export interface Diagnostics {
  iterations: number
  residual: number
  elapsed_ms: number
  warnings: string[]
}

export interface ApiEnvelope<T> {
  ok: boolean
  data: T | null
  error: string | null
  diagnostics: Diagnostics
}

export interface SynthesizeResponseData {
  matrix: CouplingMatrixResult
  polynomials: PolynomialSummary
  response: FrequencyResponse
  requested_topology?: string
  realized_topology?: string
  target_met?: boolean
  max_s_error?: number
}

export interface SpecMaskRule {
  id: string
  parameter: 's11' | 's21'
  f_start_mhz: number
  f_stop_mhz: number
  limit_db: number
  comparator: 'le' | 'ge'
}

export interface SnapshotSpecMeta {
  order: number
  centerFreqMhz: number
  bandwidthMhz: number
  topology: string
  createdAt: number
}

export interface SnapshotCurve {
  id: string
  label: string
  color: string
  freq_mhz: number[]
  s11_db: number[]
  s21_db: number[]
  group_delay_ns: number[]
  /** Electrical spec metadata captured when the snapshot was frozen (optional for legacy projects). */
  specMeta?: SnapshotSpecMeta
}

export interface TimeDomainData {
  task_id: string
  time_ns: number[]
  h11_db: number[]
  h21_db: number[]
  peak_delay_ns: number
  time_resolution_ns: number
  max_unambiguous_ns: number
}

export interface MonteCarloData {
  task_id: string
  num_samples: number
  passed_count: number
  yield_pct: number
  seed: number
  freq_mhz: number[]
  s11_p05_db: number[]
  s11_p50_db: number[]
  s11_p95_db: number[]
  s11_worst_db: number[]
  s21_p05_db: number[]
  s21_p50_db: number[]
  s21_p95_db: number[]
  s21_worst_db: number[]
}

export interface PowerHandlingData {
  task_id: string
  freq_mhz: number[]
  resonator_labels: string[]
  voltage_norm_curves: number[][]
  peak_voltage_norm: number[]
  peak_energy_nj_per_w: number[]
  peak_freq_mhz: number[]
  bottleneck_resonator: string
  max_voltage_norm: number
  estimated_peak_power_factor: number
  resonator_gap_mm?: number
  ambient_pressure_torr?: number
  peak_voltage_v_at_1w?: number
  peak_efield_v_per_m_at_1w?: number
  air_breakdown_efield_v_per_m?: number
  estimated_air_breakdown_power_w?: number
  multipactor_fd_ghz_mm?: number
  multipactor_susceptible?: boolean
  estimated_multipactor_power_w?: number
}

export interface CavityThermalMaterial {
  id: string
  name: string
  grade: string
  cte_ppm_per_c: number
  thermal_conductivity_w_mk: number
  bulk_conductivity_s_m: number
  surface_conductivity_s_m: number
  tcr_per_c: number
  density_g_cm3: number
  silver_plated: boolean
  notes: string
  is_composite_estimate?: boolean
}

export interface ThermalDriftData {
  task_id: string
  material_id?: string | null
  cte_ppm_per_c: number
  tcr_per_c?: number
  q_scale_factor?: number
  delta_temp_c: number
  freq_shift_mhz: number
  delta_omega: number
  nominal_passband_rl_db: number
  shifted_passband_rl_db: number
  nominal_passband_il_db?: number
  shifted_passband_il_db?: number
  nominal: FrequencyResponse
  shifted: FrequencyResponse
}

export interface TaskSummary {
  id: string
  kind: string
  timestamp: number
}

export interface BenchmarkValidationTargets {
  passband_return_loss_db: number
  return_loss_tol_db: number
  tz_omega_tol: number
  unitarity_tol: number
  expected_canonical_topology: string
}

export interface BenchmarkCase {
  id: string
  title: string
  reference: string
  description: string
  spec: FilterSpec
  targets: BenchmarkValidationTargets
}

export interface HealthResponse {
  status: 'ok'
  phase: string
  python_version: string
  packages: Record<string, string>
  benchmarks_loaded: number
}

export interface PlotMarker {
  id: number
  freqMhz: number
}

export interface ProjectCachedResults {
  synthesized_baseline?: CouplingMatrixResult | null
  golden_result?: CouplingMatrixResult | null
  polynomials?: PolynomialSummary | null
  response?: FrequencyResponse | null
  diagnostics?: Diagnostics | null
  time_domain?: TimeDomainData | null
  monte_carlo?: MonteCarloData | null
  power_handling?: PowerHandlingData | null
  thermal_drift?: ThermalDriftData | null
  em_unit_sim?: Record<string, unknown> | null
  em_tap_sweep?: Record<string, unknown> | null
  em_calibration?: Record<string, unknown> | null
  em_space_mapping?: Record<string, unknown> | null
  em_space_mapping_origin_sig?: string | null
  coax_auto_asm_summary?: Record<string, unknown> | null
  planar_asm_converged?: Record<string, unknown> | null
  planar_asm_converged_origin_sig?: string | null
  em_live_tune_overrides_origin_sig?: string | null
  em_scene_data?: Record<string, unknown> | null
  em_cnc_tol?: Record<string, unknown> | null
  wave3_family_data?: {
    waveguide?: Record<string, unknown> | null
    dr?: Record<string, unknown> | null
    bandstop?: Record<string, unknown> | null
  } | null
  cat_session?: Record<string, unknown> | null
  cat_session_origin_sig?: string | null
  cme_s2p_text?: string | null
  cme_source_label?: string | null
  cme_result?: Record<string, unknown> | null
  cme_result_origin_sig?: string | null
  cme_applied_indices?: number[] | null
  cme_recommended_depths?: Record<number, number> | null
}

export interface ManagedProjectSummary {
  schema_version: number
  project_id: string
  name: string
  updated_at: string
  structure_files: string[]
  data_files: string[]
  summary: {
    order?: number
    center_freq_mhz?: number
    bandwidth_mhz?: number
    topology?: string
    channel_mode?: string
    has_asm?: boolean
    asm_rl_db?: number | null
    has_cat?: boolean
    cat_converged?: boolean
    has_cme?: boolean
    has_cnc_tol?: boolean
  }
}

export interface ProjectLiveTuneOverrides {
  perScrewDepths: number[] | null
  perRodLengths: number[] | null
  perIrisWidths: number[] | null
  perIrisHeights?: number[] | null
  perIrisThicknesses?: number[] | null
  perIrisScrewDepths?: number[] | null
  overrideTapHeights: [number, number] | null
  perCrossPens?: Record<string, number> | null
  perCrossWidths?: Record<string, number> | null
}

export interface ProjectTuningRoundSnapshot {
  id: string
  round: number
  label: string
  source: 'asm' | 'manual' | 'cme' | 'hfss'
  ts: number
  screwDepths: number[]
  rodLengths: number[] | null
  irisWidths?: number[] | null
  irisHeights?: number[] | null
  irisThicknesses?: number[] | null
  irisScrewDepths?: number[] | null
  tapHeights?: [number, number] | null
  crossPens?: Record<string, number> | null
  crossWidths?: Record<string, number> | null
  rlDb?: number | null
  maxDetuningMhz?: number | null
  converged?: boolean
  pinned?: boolean
}

export interface DiplexerConfig {
  ch1F0Mhz: number
  ch1BwMhz: number
  ch2F0Mhz: number
  ch2BwMhz: number
  order: number
  optJunction: boolean
}

export interface ProjectFile {
  schema_version: 2 | 3 | 4 | 5
  project_id?: string
  geometry_builder_version?: number
  saved_at: string
  structure?: Record<string, unknown>
  data?: ProjectCachedResults
  spec: FilterSpec
  span_factor?: number
  num_points?: number
  active_matrix: number[][] | null
  masks: SpecMaskRule[]
  snapshots: SnapshotCurve[]
  cavity_config?: Record<string, unknown>
  topology_node_positions?: Record<string, Record<string, { x: number; y: number }>>
  active_stage?: 'synth' | 'analysis' | 'em' | 'hfss' | 'debug'
  active_tab?: string
  reliability_sub_mode?: 'tdr' | 'mc' | 'sensitivity' | 'spurious' | 'power' | 'thermal'
  synthesis_stale?: boolean
  predistort_qu?: number | null
  em_wizard_step?: 1 | 2 | 3 | 4 | 5
  em_target_rl?: number
  em_max_iters?: number
  em_live_tune_overrides?: ProjectLiveTuneOverrides
  sym_tune_lock?: boolean
  hfss_half_symmetry?: boolean
  tuning_timeline?: ProjectTuningRoundSnapshot[]
  active_timeline_id?: string | null
  plot_markers?: PlotMarker[]
  diplexer_config?: DiplexerConfig
  cached_results?: ProjectCachedResults
}

export interface CmePortPhase {
  port1_phase_deg: number
  port2_phase_deg: number
  port1_delay_ns: number
  port2_delay_ns: number
  port1_slope_rad_per_omega: number
  port2_slope_rad_per_omega: number
}

export interface CmeResonatorDetuning {
  index: number
  label: string
  ideal_mii: number
  extracted_mii: number
  delta_mii: number
  delta_freq_mhz: number
  estimated_qu: number | null
  current_screw_depth_mm?: number | null
  recommended_screw_delta_mm?: number | null
  recommended_screw_depth_mm?: number | null
  screw_sensitivity_mhz_per_mm?: number | null
  screw_limit_hit?: 'max_depth' | 'min_depth' | null
  remaining_freq_mhz?: number | null
}

export interface CmeCouplingError {
  row: number
  col: number
  label: string
  ideal_value: number
  extracted_value: number
  delta_value: number
  error_pct: number | null
  physical_param?: string | null
  recommended_delta_mm?: number | null
  tuning_hint?: string | null
}

export interface CmeResponseData {
  task_id: string
  extracted_matrix: CouplingMatrixResult
  delta_matrix: number[][] | null
  port_phase: CmePortPhase
  estimated_unloaded_q: (number | null)[]
  mean_unloaded_q: number | null
  freq_mhz: number[]
  measured_s11_db: number[]
  measured_s21_db: number[]
  measured_s22_db: number[]
  reconstructed_s11_db: number[]
  reconstructed_s21_db: number[]
  reconstructed_s22_db: number[]
  deembedded_s11_phase_deg: number[]
  reconstructed_s11_phase_deg: number[]
  complex_rmse: number
  passband_s11_rmse_db: number
  passband_s21_rmse_db: number
  passband_rmse_db: number
  resonator_detunings: CmeResonatorDetuning[]
  coupling_errors: CmeCouplingError[]
  method_used: string
  converged: boolean
}

export interface LocalSensitivityTarget3D {
  kind: 'resonator' | 'coupling' | 'port'
  index?: number
  pair?: [number, number]
}

export interface LocalSensitivityItem {
  param_key: string
  label: string
  kind: 'resonator' | 'io_coupling' | 'main_coupling' | 'cross_coupling'
  row: number
  col: number
  nominal_value: number
  ds11_db_per_m: number
  ds21_db_per_m: number
  ds11_mag_per_m: number
  ds21_mag_per_m: number
  step_desc: string
  step_ds11_db: number
  step_ds21_db: number
  step_ds11_mag: number
  step_ds21_mag: number
  score: number
  share_pct: number
  tuning_hint: string
  target_3d: LocalSensitivityTarget3D
}

export interface LocalSensitivityData {
  freq_mhz: number
  omega_norm: number
  target_param: 's11' | 's21'
  s11_db: number
  s21_db: number
  s11_mag: number
  s21_mag: number
  top_label: string
  summary: string
  items: LocalSensitivityItem[]
}
