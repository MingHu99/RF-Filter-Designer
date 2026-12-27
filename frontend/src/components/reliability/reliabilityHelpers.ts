import type { CavityClearanceSummary } from '../../lib/cavityTelemetry'
import {
  resolveEffectiveTopDielectricDims,
  serializeTopDielectricPayload,
} from '../../lib/payloads/coaxDielectric'
import { computeMatrixTargets, deriveCoaxialEffectiveParams } from '../../lib/payloads/coaxialPayload'
import { computeMatrixSignature } from '../../lib/requestEpoch'
import type {
  CavityDesignConfig,
  EmLiveTuneOverrides,
  ReliabilitySubMode,
} from '../../store/filterStore/types'
import type {
  CavityThermalMaterial,
  FilterSpec,
  PowerHandlingData,
} from '../../types/filter'
import { METAL_BY_ID } from '../em/MaterialDualSwatch'

export const STANDARD_WR_BANDS_POWER: ReadonlyArray<{
  band: string
  fMinGhz: number
  fMaxGhz: number
  aMm: number
  bMm: number
}> = [
  { band: 'WR-430', fMinGhz: 1.7, fMaxGhz: 2.6, aMm: 109.22, bMm: 54.61 },
  { band: 'WR-340', fMinGhz: 2.2, fMaxGhz: 3.3, aMm: 86.36, bMm: 43.18 },
  { band: 'WR-284', fMinGhz: 2.6, fMaxGhz: 3.95, aMm: 72.14, bMm: 34.04 },
  { band: 'WR-229', fMinGhz: 3.3, fMaxGhz: 4.9, aMm: 58.17, bMm: 29.08 },
  { band: 'WR-187', fMinGhz: 3.95, fMaxGhz: 5.85, aMm: 47.55, bMm: 22.15 },
  { band: 'WR-137', fMinGhz: 5.85, fMaxGhz: 8.2, aMm: 34.85, bMm: 15.8 },
  { band: 'WR-112', fMinGhz: 7.05, fMaxGhz: 10.0, aMm: 28.5, bMm: 12.62 },
  { band: 'WR-90', fMinGhz: 8.2, fMaxGhz: 12.4, aMm: 22.86, bMm: 10.16 },
  { band: 'WR-75', fMinGhz: 10.0, fMaxGhz: 15.0, aMm: 19.05, bMm: 9.53 },
  { band: 'WR-62', fMinGhz: 12.4, fMaxGhz: 18.0, aMm: 15.8, bMm: 7.9 },
  { band: 'WR-42', fMinGhz: 18.0, fMaxGhz: 26.5, aMm: 10.67, bMm: 4.32 },
  { band: 'WR-28', fMinGhz: 26.5, fMaxGhz: 40.0, aMm: 7.11, bMm: 3.56 },
  { band: 'WR-19', fMinGhz: 40.0, fMaxGhz: 60.0, aMm: 4.78, bMm: 2.39 },
  { band: 'WR-12', fMinGhz: 60.0, fMaxGhz: 90.0, aMm: 3.1, bMm: 1.55 },
]

export interface WaveguidePowerDims {
  bandLabel: string
  aMm: number
  bMm: number
  zTe10Ohm: number
  cavityZOhm: number
}

export function resolveWaveguidePowerDims(params: {
  centerFreqMhz: number
  cavityWidthMm: number
  cavityHeightMm: number
  waveguideData: Record<string, unknown> | null
  planarBestPayload: Record<string, unknown> | null
  emSceneData: Record<string, unknown> | null
}): WaveguidePowerDims {
  const { centerFreqMhz, cavityWidthMm, cavityHeightMm, waveguideData, planarBestPayload, emSceneData } =
    params
  const sceneMeta =
    emSceneData && typeof emSceneData.metadata === 'object' && emSceneData.metadata !== null
      ? (emSceneData.metadata as Record<string, unknown>)
      : null
  const pickPos = (key: string): number | null => {
    for (const src of [waveguideData, planarBestPayload, sceneMeta]) {
      const v = src?.[key]
      if (typeof v === 'number' && Number.isFinite(v) && v > 0.1) return v
    }
    return null
  }
  const pickBand = (): string | null => {
    for (const src of [waveguideData, planarBestPayload, sceneMeta]) {
      const v = src?.band_name ?? src?.band
      if (typeof v === 'string' && v.trim()) return v.trim()
    }
    return null
  }
  const fGhz = Math.max(0.5, centerFreqMhz / 1000)
  const matched =
    STANDARD_WR_BANDS_POWER.find((b) => fGhz >= b.fMinGhz && fGhz <= b.fMaxGhz) ??
    STANDARD_WR_BANDS_POWER.reduce((best, cur) => {
      const curMid = 0.5 * (cur.fMinGhz + cur.fMaxGhz)
      const bestMid = 0.5 * (best.fMinGhz + best.fMaxGhz)
      return Math.abs(curMid - fGhz) < Math.abs(bestMid - fGhz) ? cur : best
    }, STANDARD_WR_BANDS_POWER[7])

  const aMm = pickPos('a_mm') ?? (matched ? matched.aMm : Math.max(2.0, cavityWidthMm))
  const bMm = pickPos('b_mm') ?? (matched ? matched.bMm : Math.max(1.0, cavityHeightMm))
  const fc10Mhz = 299792.458 / (2 * Math.max(0.5, aMm))
  const ratio = fc10Mhz / Math.max(fc10Mhz * 1.05, centerFreqMhz)
  const zTe10Ohm = Number((376.7303 / Math.sqrt(Math.max(0.08, 1 - ratio * ratio))).toFixed(1))
  // Equivalent TE10 voltage-power cavity impedance Z_eq = (b/a) * Z_TE10 clamped to backend schema [10, 300]
  const cavityZOhm = Number(
    Math.min(300, Math.max(10, (bMm / Math.max(0.5, aMm)) * zTe10Ohm)).toFixed(2),
  )
  return {
    bandLabel: pickBand() ?? matched.band,
    aMm: Number(aMm.toFixed(3)),
    bMm: Number(bMm.toFixed(3)),
    zTe10Ohm,
    cavityZOhm,
  }
}

export const FALLBACK_THERMAL_MATERIALS: CavityThermalMaterial[] = [
  {
    id: 'aluminum_6061',
    name: '铝合金 6061-T6 (镀银)',
    grade: 'Al 6061-T6 (Ag-plated)',
    cte_ppm_per_c: 23.6,
    thermal_conductivity_w_mk: 167.0,
    bulk_conductivity_s_m: 2.5e7,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 2.7,
    silver_plated: true,
    notes: '机加工腔体主力材料，轻质低成本，内腔镀银提升 Q_u（ASM 20-100°C）',
  },
  {
    id: 'aluminum_pure',
    name: '纯铝 1060 / 1100 (裸铝)',
    grade: 'Al 1060 / 1100',
    cte_ppm_per_c: 23.1,
    thermal_conductivity_w_mk: 234.0,
    bulk_conductivity_s_m: 3.54e7,
    surface_conductivity_s_m: 3.54e7,
    tcr_per_c: 0.00429,
    density_g_cm3: 2.7,
    silver_plated: false,
    notes: '高导热纯铝基体，常用于裸铝测试腔体或高散热外壳（NIST 20°C）',
  },
  {
    id: 'aluminum_diecast',
    name: '压铸铝 ADC12 / A380 (镀银)',
    grade: 'ADC12 / A380 (Ag-plated)',
    cte_ppm_per_c: 21.0,
    thermal_conductivity_w_mk: 96.2,
    bulk_conductivity_s_m: 1.8e7,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 2.74,
    silver_plated: true,
    notes: '5G/基站大批量压铸腔体主力材料，CTE 略低于 6061，内壁镀银',
  },
  {
    id: 'red_copper',
    name: '紫铜 T2 / 无氧铜 C10100',
    grade: 'C10100 OFHC / T2 Cu',
    cte_ppm_per_c: 16.5,
    thermal_conductivity_w_mk: 391.0,
    bulk_conductivity_s_m: 5.8e7,
    surface_conductivity_s_m: 5.8e7,
    tcr_per_c: 0.00393,
    density_g_cm3: 8.94,
    silver_plated: false,
    notes: '高 Q_u 紫铜/无氧铜谐振杆与腔体，导热导电极佳，频漂比铝低约 30%（IEC/NIST）',
  },
  {
    id: 'brass',
    name: '黄铜 H62 / C26000 (铜合金)',
    grade: 'H62 / C26000 Brass',
    cte_ppm_per_c: 19.9,
    thermal_conductivity_w_mk: 120.0,
    bulk_conductivity_s_m: 1.59e7,
    surface_conductivity_s_m: 1.59e7,
    tcr_per_c: 0.0015,
    density_g_cm3: 8.53,
    silver_plated: false,
    notes: '易切削铜锌合金，常用于腔体原型、调谐螺钉与连接器基体（实用常镀银）',
  },
  {
    id: 'invar_36',
    name: '因瓦合金 Invar 36 (镀银)',
    grade: 'Invar 36 Fe-36Ni (Ag-plated)',
    cte_ppm_per_c: 1.2,
    thermal_conductivity_w_mk: 10.5,
    bulk_conductivity_s_m: 1.22e6,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 8.05,
    silver_plated: true,
    notes: '星载/窄带超稳频腔体标杆材料，温漂比铝低约 20 倍，需内壁镀银',
  },
  {
    id: 'titanium_ti6al4v',
    name: '钛合金 Ti-6Al-4V (镀银)',
    grade: 'Ti-6Al-4V Gr.5 (Ag-plated)',
    cte_ppm_per_c: 8.6,
    thermal_conductivity_w_mk: 6.7,
    bulk_conductivity_s_m: 5.8e5,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 4.43,
    silver_plated: true,
    notes: '航空航天轻质中低膨胀腔体，密度约因瓦一半，需内壁镀银',
  },
  {
    id: 'stainless_304',
    name: '不锈钢 304 (镀银)',
    grade: 'SUS304 (Ag-plated)',
    cte_ppm_per_c: 17.3,
    thermal_conductivity_w_mk: 16.2,
    bulk_conductivity_s_m: 1.39e6,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 8.0,
    silver_plated: true,
    notes: '高刚性壳体或调谐螺杆基体，CTE 接近紫铜，内壁需镀银降损',
  },
  {
    id: 'al_invar_comp',
    name: '铝腔 + 因瓦杆 (估算温补组合)',
    grade: 'Composite Estimate (6061 Housing + Invar Rod)',
    cte_ppm_per_c: 3.5,
    thermal_conductivity_w_mk: 167.0,
    bulk_conductivity_s_m: 2.5e7,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 2.7,
    silver_plated: true,
    notes:
      '工程估算组合（非单一手册材料）：等效 CTE 3.5 ppm/°C 为典型双金属补偿假设值，导热/密度按 6061 壳体参考，表面电导率按镀银层参考，实际值取决于腔杆结构比例',
    is_composite_estimate: true,
  },
]

export interface ReliabilityDesignSigState {
  spec: {
    filter_type: string
    order: number
    center_freq_mhz: number
    bandwidth_mhz: number
    return_loss_db: number
    topology: string
    unloaded_q: number | number[] | null
  }
  cavityConfig: { filterKind: string }
  activeMatrix: number[][] | null
}

export function computeReliabilityDesignSig(state: ReliabilityDesignSigState): string {
  const qSig = Array.isArray(state.spec.unloaded_q)
    ? state.spec.unloaded_q.map((v) => (Number.isFinite(v) ? v.toFixed(1) : 'NaN')).join(',')
    : String(state.spec.unloaded_q ?? 'inf')
  return [
    state.cavityConfig.filterKind,
    state.spec.filter_type,
    state.spec.order,
    state.spec.center_freq_mhz,
    state.spec.bandwidth_mhz,
    state.spec.return_loss_db,
    state.spec.topology,
    qSig,
    computeMatrixSignature(state.activeMatrix),
  ].join('|')
}

export interface CncToleranceData {
  as_machined_yield_pct: number
  derived_freq_tol_mhz?: number
  derived_coupling_tol_pct?: number
  worst_3sigma_df_mhz: number
  tunable_margin_ok: boolean
  summary: string
  per_cavity_margin: { cavity: number; screw_spec: string; req_turns: number; margin_ok: boolean }[]
}

export function resolveReliabilityTitle(subMode: ReliabilitySubMode): string {
  return subMode === 'tdr'
    ? '时域冲激与反射 TDR'
    : subMode === 'mc'
      ? '蒙特卡洛与 CNC 公差良率'
      : subMode === 'power'
        ? '功率与储能容量'
        : '双金属温漂分析 (CTE)'
}

export interface TopDielClearanceMeta {
  residualAirGapMm: number
  thicknessMm: number
  er: number
}

export function resolveTopDielClearanceMeta(params: {
  isCoaxial: boolean
  cavityConfig: CavityDesignConfig
  liveClearanceSummary: CavityClearanceSummary
  liveMinScrewGap: number
}): TopDielClearanceMeta | null {
  const { isCoaxial, cavityConfig, liveClearanceSummary, liveMinScrewGap } = params
  const active =
    isCoaxial &&
    cavityConfig.topDielEnabled &&
    cavityConfig.postStyle === 'straight_rod' &&
    cavityConfig.postCrossSection === 'circular'
  if (!active) return null
  let minResidualAirMm = Infinity
  let maxThicknessMm = 0
  for (let i = 0; i < liveClearanceSummary.rods.length; i++) {
    const screwD =
      cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? cavityConfig.tuningScrewDiameterMm
    const eff = resolveEffectiveTopDielectricDims({
      cfg: cavityConfig,
      cavityWidthMm: cavityConfig.cavityWidthMm,
      cavityHeightMm: liveClearanceSummary.cavH,
      rodDiameterMm: cavityConfig.rodDiameterMm,
      rodLengthMm: liveClearanceSummary.rods[i],
      tuningScrewDiameterMm: screwD,
      tuningScrewDepthMm: liveClearanceSummary.screws[i] ?? cavityConfig.tuningScrewDepthMm,
    })
    if (eff.enabled) {
      minResidualAirMm = Math.min(minResidualAirMm, eff.residualAirGapMm)
      maxThicknessMm = Math.max(maxThicknessMm, eff.thicknessMm)
    }
  }
  if (!Number.isFinite(minResidualAirMm)) return null
  return {
    residualAirGapMm: Number(Math.min(minResidualAirMm, liveMinScrewGap).toFixed(3)),
    thicknessMm: Number(maxThicknessMm.toFixed(3)),
    er: cavityConfig.topDielEr,
  }
}

export interface PowerHandlingRequestOpts {
  resonator_gap_mm?: number
  cavity_impedance_ohm?: number
  ambient_pressure_torr?: number
  filter_kind?: string
  waveguide_a_mm?: number
  waveguide_b_mm?: number
  radius_mm?: number
  top_diel_thickness_mm?: number
  top_diel_er?: number
  substrate_er?: number
}

export function buildPowerHandlingOpts(params: {
  gasPressureKpa: number
  isCoaxial: boolean
  isWaveguide: boolean
  isPcbOrSiw: boolean
  effectivePowerGapMm: number
  effectivePowerZOhm: number
  waveguidePowerDims: WaveguidePowerDims
  topDielClearanceMeta: TopDielClearanceMeta | null
  waveguideData: Record<string, unknown> | null
  cavityConfig: CavityDesignConfig
}): PowerHandlingRequestOpts {
  const {
    gasPressureKpa,
    isCoaxial,
    isWaveguide,
    isPcbOrSiw,
    effectivePowerGapMm,
    effectivePowerZOhm,
    waveguidePowerDims,
    topDielClearanceMeta,
    waveguideData,
    cavityConfig,
  } = params
  const ambientPressureTorr =
    gasPressureKpa <= 0
      ? 1e-5
      : Math.min(3800, Math.max(0.01, Number((gasPressureKpa * 7.50062).toFixed(4))))
  if (isCoaxial) {
    return {
      resonator_gap_mm: effectivePowerGapMm,
      cavity_impedance_ohm: 75.0,
      ambient_pressure_torr: ambientPressureTorr,
      filter_kind: 'coaxial_cavity',
      top_diel_thickness_mm: topDielClearanceMeta?.thicknessMm ?? 0,
      top_diel_er: topDielClearanceMeta?.er ?? 1.0,
    }
  }
  if (isWaveguide) {
    const isCirc = cavityConfig.waveguideMode === 'circular'
    const wgDataObj = (waveguideData ?? null) as Record<string, unknown> | null
    const circRadius =
      isCirc && typeof wgDataObj?.diameter_mm === 'number' && wgDataObj.diameter_mm > 1
        ? Number((wgDataObj.diameter_mm / 2).toFixed(3))
        : undefined
    return {
      resonator_gap_mm: effectivePowerGapMm,
      cavity_impedance_ohm: waveguidePowerDims.cavityZOhm,
      ambient_pressure_torr: ambientPressureTorr,
      filter_kind: isCirc ? 'waveguide_circular' : 'waveguide_iris',
      waveguide_a_mm: waveguidePowerDims.aMm,
      waveguide_b_mm: waveguidePowerDims.bMm,
      radius_mm: circRadius,
    }
  }
  return {
    resonator_gap_mm: effectivePowerGapMm,
    cavity_impedance_ohm: effectivePowerZOhm,
    ambient_pressure_torr: ambientPressureTorr,
    filter_kind: cavityConfig.filterKind,
    substrate_er: isPcbOrSiw ? cavityConfig.substrateEr : 1.0,
  }
}

export interface CncTolerancePayloadParams {
  activeMatrix: number[][]
  spec: FilterSpec
  goldenTopology: string | undefined
  emSmData: Record<string, unknown> | null
  emLiveTuneOverrides: EmLiveTuneOverrides
  cavityConfig: CavityDesignConfig
  specUnloadedQ: number | number[] | null
}

export function buildCncTolerancePayload({
  activeMatrix,
  spec,
  goldenTopology,
  emSmData,
  emLiveTuneOverrides,
  cavityConfig,
  specUnloadedQ,
}: CncTolerancePayloadParams): Record<string, unknown> {
  const order = Math.max(2, activeMatrix.length - 2)
  const smDesign = (emSmData?.final_design ?? null) as Record<string, unknown> | null
  const smRods = Array.isArray(smDesign?.resonator_lengths_mm)
    ? (smDesign.resonator_lengths_mm as number[])
    : null
  const smIrises = Array.isArray(smDesign?.coupling_dims_mm)
    ? (smDesign.coupling_dims_mm as number[])
    : null
  const cavH =
    typeof smDesign?.cavity_height_mm === 'number' && Number.isFinite(smDesign.cavity_height_mm)
      ? smDesign.cavity_height_mm
      : cavityConfig.cavityHeightMm
  const rods =
    emLiveTuneOverrides.perRodLengths && emLiveTuneOverrides.perRodLengths.length === order
      ? emLiveTuneOverrides.perRodLengths
      : smRods && smRods.length === order
        ? smRods
        : Array.from({ length: order }, () => cavityConfig.rodLengthMm)
  const derivedFallbackIrises = (() => {
    const targets = computeMatrixTargets(activeMatrix, spec)
    return deriveCoaxialEffectiveParams(cavityConfig, targets).effectiveIrisWidths
  })()
  const irises =
    emLiveTuneOverrides.perIrisWidths && emLiveTuneOverrides.perIrisWidths.length === order - 1
      ? emLiveTuneOverrides.perIrisWidths
      : smIrises && smIrises.length === order - 1
        ? smIrises
        : derivedFallbackIrises.length === order - 1
          ? derivedFallbackIrises
          : Array.from({ length: order - 1 }, (_, idx) =>
              Math.abs(activeMatrix[idx + 1]?.[idx + 2] ?? 1) <= 1e-5
                ? 0
                : Math.max(2.0, cavityConfig.cavityWidthMm * 0.45),
            )
  const screwDiams = Array.from({ length: order }, (_, i) => {
    const ov = cavityConfig.tuningScrewDiametersByCavity?.[i + 1]
    return typeof ov === 'number' && Number.isFinite(ov) && ov >= 0.8
      ? ov
      : cavityConfig.tuningScrewDiameterMm
  })
  const screwDepths =
    emLiveTuneOverrides.perScrewDepths && emLiveTuneOverrides.perScrewDepths.length === order
      ? emLiveTuneOverrides.perScrewDepths
      : Array.from({ length: order }, () => cavityConfig.tuningScrewDepthMm)
  return {
    matrix: activeMatrix,
    topology: goldenTopology ?? spec.topology,
    center_freq_mhz: spec.center_freq_mhz,
    bandwidth_mhz: spec.bandwidth_mhz,
    rod_lengths_mm: rods,
    cavity_height_mm: cavH,
    cavity_width_mm:
      cavityConfig.cavityWidthMm > 0.8
        ? Math.min(500, cavityConfig.cavityWidthMm)
        : undefined,
    channel_mode: cavityConfig.channelMode,
    rod_diameter_mm: cavityConfig.rodDiameterMm,
    post_style: cavityConfig.postStyle,
    post_cross_section: cavityConfig.postCrossSection,
    tuning_screw_diameters_mm: screwDiams,
    tuning_screw_depths_mm: screwDepths,
    iris_widths_mm: irises,
    rod_tol_mm: 0.02,
    iris_tol_mm: 0.02,
    target_rl_db: Math.max(12, spec.return_loss_db - 2),
    num_samples: 300,
    unloaded_q:
      typeof specUnloadedQ === 'number' ||
      (Array.isArray(specUnloadedQ) && specUnloadedQ.length > 0)
        ? specUnloadedQ
        : 4000,
    ...serializeTopDielectricPayload(cavityConfig),
  }
}

export function resolveCavityThermalPresetId(cavityMaterial: string): string {
  return cavityMaterial === 'copper'
    ? 'red_copper'
    : cavityMaterial === 'aluminum'
      ? 'aluminum_pure'
      : cavityMaterial === 'brass' || cavityMaterial === 'gold'
        ? 'brass'
        : 'aluminum_6061'
}

export interface ThermalDisplayMaterialParams {
  selectedMaterial: CavityThermalMaterial | null
  selectedMaterialId: string
  cavityMaterial: CavityDesignConfig['material']
  resonatorMaterial: CavityDesignConfig['material']
  thermalMaterials: CavityThermalMaterial[]
  stage2MaterialLabel: string
  stage2CompositeCte: number
  cte: number
  tcr: number
}

export function resolveThermalDisplayMaterial({
  selectedMaterial,
  selectedMaterialId,
  cavityMaterial,
  resonatorMaterial,
  thermalMaterials,
  stage2MaterialLabel,
  stage2CompositeCte,
  cte,
  tcr,
}: ThermalDisplayMaterialParams): CavityThermalMaterial {
  if (selectedMaterial) return selectedMaterial
  if (selectedMaterialId === 'stage2_mixed') {
    const housingPresetId = resolveCavityThermalPresetId(cavityMaterial)
    const housingMat =
      thermalMaterials.find((m) => m.id === housingPresetId) ?? thermalMaterials[0]
    const mP = METAL_BY_ID[resonatorMaterial] ?? METAL_BY_ID.silver
    return {
      id: 'stage2_mixed',
      name: `双金属组合：${stage2MaterialLabel}`,
      grade: stage2MaterialLabel,
      cte_ppm_per_c: stage2CompositeCte,
      thermal_conductivity_w_mk: housingMat?.thermal_conductivity_w_mk ?? 167.0,
      bulk_conductivity_s_m: housingMat?.bulk_conductivity_s_m ?? 2.5e7,
      surface_conductivity_s_m: mP.sigma,
      tcr_per_c: tcr,
      density_g_cm3: housingMat?.density_g_cm3 ?? 2.7,
      silver_plated: cavityMaterial === 'silver' || resonatorMaterial === 'silver',
      is_composite_estimate: true,
      notes: `联动阶段 ② 异质双金属（0.28·CTE壳 + 0.72·CTE杆 = ${stage2CompositeCte} ppm/°C），表面电导按谐振杆取均值`,
    }
  }
  return {
    id: 'custom',
    name: '自定义材料',
    grade: '自定义热膨胀参数 (Custom)',
    cte_ppm_per_c: cte,
    thermal_conductivity_w_mk: 167.0,
    bulk_conductivity_s_m: 2.5e7,
    surface_conductivity_s_m: 6.1e7,
    tcr_per_c: tcr,
    density_g_cm3: 2.7,
    silver_plated: true,
    is_composite_estimate: true,
    notes: `手动设定的热膨胀 CTE = ${cte.toFixed(2)} ppm/°C 与电阻温漂系数 α_R`,
  }
}

export function computeMaxStoredEnergy(powerHandling: PowerHandlingData | null): number | null {
  if (!powerHandling || powerHandling.peak_energy_nj_per_w.length === 0) return null
  const finiteEnergies = powerHandling.peak_energy_nj_per_w.filter((v) => Number.isFinite(v))
  return finiteEnergies.length > 0 ? Math.max(...finiteEnergies) : null
}

export function computeLiveBreakdownPower(params: {
  effectivePowerGapMm: number
  gasPressureKpa: number
  maxStoredEnergy: number | null
  powerHandling: PowerHandlingData | null
  bandwidthMhz: number
  centerFreqMhz: number
}): { cwWatts: number; pulseKw: number; effGapMm: number } {
  const {
    effectivePowerGapMm,
    gasPressureKpa,
    maxStoredEnergy,
    powerHandling,
    bandwidthMhz,
    centerFreqMhz,
  } = params
  const effGapMm = Math.max(0.15, effectivePowerGapMm)
  const pRatio = Math.max(0.08, gasPressureKpa / 101.3)
  // Bandwidth-aware energy scaling: physical V_gap^2 / P_in scales with stored energy (nJ/W) ~ 1 / BW
  // Ref baseline: 4.5 nJ/W @ 1.4mm gap, 101.3 kPa -> ~490 W CW
  const fbw = Math.max(0.002, bandwidthMhz / Math.max(10, centerFreqMhz))
  const energyScale =
    maxStoredEnergy !== null && maxStoredEnergy > 0
      ? 4.5 / maxStoredEnergy
      : (fbw / 0.04) * Math.pow(3.2 / (powerHandling ? Math.max(0.5, powerHandling.max_voltage_norm) : 3.2), 2)
  const cwWatts = Math.round(
    490 * Math.pow(effGapMm / 1.4, 1.7) * Math.pow(pRatio, 1.5) * energyScale,
  )
  const pulseKw = (cwWatts * 7.6) / 1000
  return { cwWatts: Math.max(1, cwWatts), pulseKw: Math.max(0.01, pulseKw), effGapMm }
}
