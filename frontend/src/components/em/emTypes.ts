import type {
  ChannelMode,
  CrossCouplingStyle,
  FeedthroughDielectric,
  FeedthroughPreset,
  PortMountFace,
  PortTapStyle,
  ResonatorPostStyle,
} from '../../store/useFilterStore'

export type EmFilterKind =
  | 'coaxial_cavity'
  | 'microstrip_coupled_line'
  | 'microstrip_hairpin'
  | 'microstrip_open_loop'
  | 'microstrip_interdigital'
  | 'microstrip_stub_lc'
  | 'microstrip_stepped_lpf'
  | 'microstrip_radial_stub'
  | 'microstrip_spiral_lc'
  | 'siw_cavity'
  | 'waveguide_iris'

export type SiwCavityShape = 'rectangular' | 'circular' | 'hexagonal'
export type SiwFeedType = 'microstrip_taper' | 'gcpw_taper' | 'coax_probe'
export type PcbProcessTier = 'standard_pcb' | 'rf_precision_pcb' | 'thin_film'
export type MicrostripFeedMode = 'auto' | 'tapped' | 'coupled'

export interface SubstratePresetItem {
  id: string
  name: string
  vendor: string
  family: string
  er: number
  tan_d: number
  standard_thicknesses_mm: number[]
  default_thickness_mm: number
  max_recommended_ghz: number
  cte_z_ppm_per_c: number
  default_copper_oz: number
  default_roughness_id: string
  notes: string
}

export interface SubstrateCatalogPayload {
  substrates: SubstratePresetItem[]
  copper_weights_mm: Record<string, number>
  roughness_profiles: Array<{ id: string; label: string; rq_um: number; notes: string }>
  standard_impedances_ohm: number[]
}

export const METRIC_SCREW_PRESETS = [
  { label: 'M0.8', d: 0.8 },
  { label: 'M1.0', d: 1.0 },
  { label: 'M1.2', d: 1.2 },
  { label: 'M1.6', d: 1.6 },
  { label: 'M2', d: 2.0 },
  { label: 'M2.5', d: 2.5 },
  { label: 'M3', d: 3.0 },
  { label: 'M4', d: 4.0 },
] as const

export function formatMetricScrewTag(d: number): string {
  for (const p of METRIC_SCREW_PRESETS) {
    if (Math.abs(d - p.d) <= 0.03) return p.label
  }
  return `Ø${Number(d.toFixed(2))}`
}

export function summarizeScrewTags(diams: number[]): string {
  const seen: string[] = []
  for (const d of diams) {
    const tag = formatMetricScrewTag(d)
    if (!seen.includes(tag)) seen.push(tag)
  }
  return seen.length > 0 ? seen.join('/') : 'M3'
}

export function recommendMetricScrewByFreq(
  f0Mhz: number,
  cavW: number,
  rodD: number,
): { d: number; label: string } {
  const f0 = Number.isFinite(f0Mhz) && f0Mhz > 0 ? f0Mhz : 2400
  let maxD =
    f0 < 1800
      ? 4.0
      : f0 < 4000
        ? 3.0
        : f0 < 6000
          ? 2.5
          : f0 < 9500
            ? 2.0
            : f0 < 15000
              ? 1.6
              : f0 < 28000
                ? 1.2
                : f0 < 40000
                  ? 1.0
                  : 0.8
  if (Number.isFinite(rodD) && rodD > 0) maxD = Math.min(maxD, 0.78 * rodD)
  if (Number.isFinite(cavW) && cavW > 0) maxD = Math.min(maxD, 0.42 * cavW)
  const floorIdx = f0 >= 28000 ? 0 : 2
  for (let i = METRIC_SCREW_PRESETS.length - 1; i >= floorIdx; i -= 1) {
    if (METRIC_SCREW_PRESETS[i].d <= maxD + 1e-6) {
      return METRIC_SCREW_PRESETS[i]
    }
  }
  return METRIC_SCREW_PRESETS[floorIdx]
}

export interface SpaceMappingIter {
  iteration: number
  parameter_error_norm: number
  passband_rl_db: number
  measured_f0_mhz: number
  measured_bw_mhz: number
  s11_db: number[]
  s21_db: number[]
  design: {
    resonator_lengths_mm: number[]
    coupling_dims_mm: number[]
    port_dims_mm: [number, number]
    cross_pairs?: [number, number][]
    cross_dims_mm?: number[]
    cavity_width_mm: number
    cavity_height_mm: number
    rod_diameter_mm: number
    channel_mode?: ChannelMode
    post_spacings_mm?: number[] | null
    end_wall_clearances_mm?: [number, number] | null
    substrate_er: number
    substrate_height_mm: number
    strip_width_mm: number
  }
}

export interface SpaceMappingData {
  task_id: string
  filter_kind: EmFilterKind
  converged: boolean
  iterations_used: number
  target_rl_db: number
  initial_rl_db: number
  final_rl_db: number
  initial_f0_error_pct: number
  initial_bw_error_pct: number
  final_design: SpaceMappingIter['design']
  freq_mhz: number[]
  history: SpaceMappingIter[]
}

export interface SingleUnitSimData {
  mode_label: string
  f_res_mhz: number
  f_spurious_mhz: number
  spurious_ratio: number
  unloaded_q: number
  q_conductor?: number | null
  q_dielectric?: number | null
  dielectric_pe?: number
  loaded_q: number
  bw_3db_mhz: number
  insertion_loss_db: number
  tuning_sensitivity_mhz_per_mm: number | null
  effective_gap_mm: number | null
  residual_air_gap_mm?: number | null
  air_gap_sensitivity_mhz_per_0p02mm?: number | null
  top_diel_od_mm?: number | null
  top_diel_id_mm?: number | null
  top_diel_thickness_mm?: number | null
  top_diel_warnings?: string[]
  freq_mhz: number[]
  s11_db: number[]
  s21_db: number[]
}

export interface MiniaturizeSolveSummary {
  solveMode: 'fixed_height' | 'fixed_gap_miniaturize'
  rodLengthMm: number
  cavityHeightMm: number
  topGapMm: number
  residualAirGapMm: number
  baselineAirRodLengthMm: number
  baselineAirCavityHeightMm: number
  rodReductionMm: number
  rodReductionPct: number
  heightReductionMm: number
  heightReductionPct: number
  volumeReductionPct: number
  warnings: string[]
}

export interface TapQeSweepData {
  tap_style: PortTapStyle
  port_face: PortMountFace
  param_name: string
  param_unit: string
  sweep_values: number[]
  qe_values: number[]
  target_qe_in: number
  target_qe_out: number
  recommended_in: number
  recommended_out: number
  port_height_in_mm?: number | null
  port_height_out_mm?: number | null
  recommended_port_height_mm?: number
  min_safe_port_height_mm?: number
  max_safe_port_height_mm?: number
  jog_inductance_nh_in?: number
  jog_inductance_nh_out?: number
  clearance_warnings?: string[]
}

export interface CalibrationCurveData {
  name: string
  dim_unit: string
  param_unit: string
  dims: number[]
  params: number[]
  increasing: boolean
}

export interface CalibrationWizardData {
  filter_kind?: string
  center_freq_mhz?: number
  bandwidth_mhz?: number
  single_cavity_curve: CalibrationCurveData
  port_qe_curve: CalibrationCurveData
  coupling_k_curve: CalibrationCurveData
  cross_coupling_k_curve?: CalibrationCurveData | null
  estimated_qu: number
  iris_thickness_mm?: number
  iris_coupling_screw_depth_mm?: number
  cross_coupling_style?: CrossCouplingStyle
  channel_mode?: ChannelMode
  initial_dimensions: {
    resonator_lengths_mm: number[]
    coupling_dims_mm: number[]
    port_dims_mm: [number, number]
    cross_pairs?: [number, number][]
    cross_dims_mm?: number[]
    cavity_width_mm?: number
    cavity_height_mm?: number
    rod_diameter_mm?: number
    channel_mode?: ChannelMode
    post_spacings_mm?: number[] | null
    end_wall_clearances_mm?: [number, number] | null
  }
}

export interface CouplingPairItem {
  i: number
  j: number
  mVal: number
  kVal: number
  bwMhz: number
  isCross: boolean
  isNegative: boolean
  indexInGroup: number
}

export const POST_STYLES: { id: ResonatorPostStyle; title: string; desc: string }[] = [
  { id: 'straight_rod', title: '光杆直柱', desc: '经典 Combline 1/4λ 缩短柱' },
  { id: 'top_hat_disk', title: '电容加载台 (蘑菇头)', desc: '顶圆盘增容，大幅降腔高' },
  { id: 'hollow_post', title: '中空同轴柱', desc: '螺钉入孔，调谐宽/耐功率高' },
  { id: 'stepped_sir', title: '阶梯阻抗台 (SIR)', desc: '双径阶跃，推高一次杂散模' },
  { id: 't_shaped_sir', title: 'T字型阶梯柱 (T-SIR)', desc: '头部垂直通道展宽(Y向)，X向等厚无杆间与抽头夹缝' },
]

export const TAP_STYLES: { id: PortTapStyle; title: string; desc: string }[] = [
  { id: 'direct_tap', title: '直接抽头 (Direct Tap)', desc: '金属抽头杆直焊谐振柱，调高度 h' },
  { id: 'capacitive_probe', title: '电容盘探针', desc: '圆盘间隙电容耦合，调间隙 g' },
  { id: 'inductive_loop', title: '感性耦合环 (落地CNC支架)', desc: '腔底一体CNC接地支架 + 直针搭焊，调面积 A' },
]

export interface FeedthroughPresetSpec {
  id: FeedthroughPreset
  label: string
  dielectric: FeedthroughDielectric
  er: number
  tand: number
  dPin: number
  dDiel: number
  dSleeve: number
  pinIn: number
  beadLen: number
}

export const FEEDTHROUGH_PRESETS: FeedthroughPresetSpec[] = [
  {
    id: 'bead_038',
    label: 'Ø0.38 / Ø2.05 玻璃 / Ø2.50 外壳 (默认 50Ω · 穿墙 2.0mm)',
    dielectric: 'corning_7070',
    er: 4.1,
    tand: 0.0006,
    dPin: 0.38,
    dDiel: 2.05,
    dSleeve: 2.5,
    pinIn: 1.8,
    beadLen: 2.0,
  },
  {
    id: 'bead_030',
    label: 'Ø0.30 / Ø1.62 玻璃 / Ø2.00 外壳 (50Ω 微型 · 穿墙 1.9mm)',
    dielectric: 'corning_7070',
    er: 4.1,
    tand: 0.0006,
    dPin: 0.3,
    dDiel: 1.62,
    dSleeve: 2.0,
    pinIn: 1.5,
    beadLen: 1.9,
  },
  {
    id: 'bead_050',
    label: 'Ø0.50 / Ø2.50 玻璃 / Ø3.00 外壳 (50Ω 标准 · 穿墙 2.5mm)',
    dielectric: 'corning_7070',
    er: 3.75,
    tand: 0.0008,
    dPin: 0.5,
    dDiel: 2.5,
    dSleeve: 3.0,
    pinIn: 2.0,
    beadLen: 2.5,
  },
  {
    id: 'bead_0635',
    label: 'Ø0.635 / Ø3.44 玻璃 / Ø4.00 外壳 (50Ω 大功率 · 穿墙 3.0mm)',
    dielectric: 'corning_7070',
    er: 4.1,
    tand: 0.0006,
    dPin: 0.635,
    dDiel: 3.44,
    dSleeve: 4.0,
    pinIn: 2.2,
    beadLen: 3.0,
  },
  {
    id: 'sma_ptfe_127',
    label: 'Ø1.27 / Ø4.25 PTFE 法兰直压 (50Ω · 穿墙 3.2mm)',
    dielectric: 'ptfe',
    er: 2.1,
    tand: 0.0002,
    dPin: 1.27,
    dDiel: 4.25,
    dSleeve: 4.25,
    pinIn: 2.2,
    beadLen: 3.2,
  },
  {
    id: 'conn_185_ptfe_030',
    label: 'Ø0.30 / Ø0.99 PTFE / Ø1.35 毫米波 67GHz 玻珠 (50Ω · 1.85mm · 穿墙 1.6mm)',
    dielectric: 'ptfe',
    er: 2.05,
    tand: 0.0002,
    dPin: 0.3,
    dDiel: 0.99,
    dSleeve: 1.35,
    pinIn: 0.38,
    beadLen: 1.6,
  },
  {
    id: 'bead_020_mmwave',
    label: 'Ø0.20 / Ø1.06 玻璃 / Ø1.35 气密 67GHz 玻珠 (50Ω · V波段 · 穿墙 1.5mm)',
    dielectric: 'corning_7070',
    er: 4.0,
    tand: 0.0007,
    dPin: 0.2,
    dDiel: 1.06,
    dSleeve: 1.35,
    pinIn: 0.38,
    beadLen: 1.5,
  },
  {
    id: 'custom',
    label: '自定义规格 (Custom)',
    dielectric: 'custom',
    er: 4.1,
    tand: 0.0006,
    dPin: 0.38,
    dDiel: 2.05,
    dSleeve: 2.5,
    pinIn: 1.8,
    beadLen: 2.0,
  },
]

export function recommendWallThicknesses(
  cavityWidthMm: number,
  feedthroughPreset: FeedthroughPreset,
  sleeveDiameterMm?: number,
  options?: {
    splitPlane?: 'ZX' | 'XY'
    tuningScrewDiameterMm?: number
    hasActiveTuningScrews?: boolean
  },
): {
  wallThicknessMm: number
  coverThicknessMm: number
  sideWallThicknessMm: number
  portWallThicknessMm: number
} {
  const cw = Number.isFinite(cavityWidthMm) && cavityWidthMm > 0 ? cavityWidthMm : 16
  let wallThicknessMm = 4.0
  let coverThicknessMm = 1.5
  let sideWallThicknessMm = 4.0
  if (cw < 5.0) {
    wallThicknessMm = 2.0
    coverThicknessMm = 1.2
    sideWallThicknessMm = 1.5
  } else if (cw < 15.0) {
    wallThicknessMm = 2.5
    coverThicknessMm = 1.2
    sideWallThicknessMm = 2.0
  } else if (cw < 24.0) {
    wallThicknessMm = 3.5
    coverThicknessMm = 1.5
    sideWallThicknessMm = 3.0
  }
  const splitPlane = options?.splitPlane ?? 'ZX'
  const screwD = options?.tuningScrewDiameterMm ?? 0
  const activeScrews = options?.hasActiveTuningScrews ?? true
  if (activeScrews && Number.isFinite(screwD) && screwD > 0) {
    const minScrewWall = Number((1.5 * screwD).toFixed(2))
    wallThicknessMm = Math.max(wallThicknessMm, minScrewWall)
    if (splitPlane === 'XY') {
      coverThicknessMm = Math.max(coverThicknessMm, minScrewWall)
    }
  }
  const found = FEEDTHROUGH_PRESETS.find((p) => p.id === feedthroughPreset)
  const portWallThicknessMm =
    found && feedthroughPreset !== 'custom'
      ? found.beadLen
      : Number(Math.max(1.2, Math.min(5.0, 0.85 * (sleeveDiameterMm ?? 2.5))).toFixed(2))
  return { wallThicknessMm, coverThicknessMm, sideWallThicknessMm, portWallThicknessMm }
}

export interface AutoAsmIterRecord {
  iteration?: number
  iter?: number
  stage?: string
  mesh_stage?: string
  passband_rl_db?: number
  pb_rl_db?: number
  rl_db?: number
  parameter_error_norm?: number
  err_norm?: number
  residual_norm?: number
  measured_f0_mhz?: number
  f_mid_mhz?: number
  s11_db?: number[]
  s21_db?: number[]
  design?: Record<string, unknown>
}

export interface AutoAsmJobStatus {
  job_id: string
  stage?: string
  state?: string
  status?: string
  message?: string
  mode?: 'design_screwless' | 'screw_tune'
  converged?: boolean
  half_symmetry?: boolean
  diagnostics_warnings?: string[]
  resumed_from?: string | null
  current_iteration?: number
  max_iterations?: number
  target_rl_db?: number
  best_rl_db?: number
  final_rl_db?: number
  freq_mhz?: number[]
  history?: AutoAsmIterRecord[]
  iterations?: AutoAsmIterRecord[]
  best_design?: Record<string, unknown>
  final_design?: Record<string, unknown>
  current_design?: Record<string, unknown>
  project_path?: string
  verified_project_path?: string
  rfproj_path?: string
}

export interface CncTolResult {
  as_machined_yield_pct: number
  worst_3sigma_df_mhz: number
  tunable_margin_ok: boolean
  summary: string
  per_cavity_margin: Array<{
    cavity: number
    screw_spec: string
    req_stroke_mm: number
    req_turns: number
    margin_ok: boolean
  }>
}

export interface LiveTuneState {
  cavW: number
  cavH: number
  channelMode: ChannelMode
  rodLengths: number[]
  screwDepths: number[]
  maxScrewDepths: number[]
  irisWidths: number[]
  postSpacings: number[]
  irisScrewDepths: number[]
  maxIrisScrewDepth: number
  irisThicknesses: number[]
  crossPens: Record<string, number>
  maxCrossPen: number
  tapHeights: [number, number]
  maxTapH: number
}

export interface MatrixTargetsSummary {
  order: number
  qeIn: number
  qeOut: number
  mainPairs: CouplingPairItem[]
  crossPairs: CouplingPairItem[]
  allPairs: CouplingPairItem[]
}

export interface FeedthroughMetrics {
  z0Ohm: number
  te11Ghz: number
  rHole: number
  minSafePortH: number
  maxSafePortH: number
}
