import type {
  CmeCouplingError,
  CmeResonatorDetuning,
  CmeResponseData,
  FilterSpec,
} from '../../types/filter'
import {
  clampCmeScrewDepth,
  computeCavityClearances,
  computeMaxSafeScrewDepth,
  computeSingleCavityClearance,
} from '../../lib/cavityTelemetry'
import { serializeTopDielectricPayload } from '../../lib/payloads/coaxDielectric'
import { isPlanarLpfKind } from '../../lib/payloads/planarAndWaveguidePayload'
import type {
  CavityDesignConfig,
  EmLiveTuneOverrides,
} from '../../store/filterStore/types'
import {
  buildCmeCouplingBarOption,
  buildCmeDetuningBarOption,
  buildCmeOverlayOption,
} from './cmeCharts'

export const ISO_METRIC_PITCH_TABLE: [number, string, number][] = [
  [1.2, 'M1.2', 0.25],
  [1.4, 'M1.4', 0.3],
  [1.6, 'M1.6', 0.35],
  [2.0, 'M2', 0.4],
  [2.5, 'M2.5', 0.45],
  [3.0, 'M3', 0.5],
  [4.0, 'M4', 0.7],
  [5.0, 'M5', 0.8],
  [6.0, 'M6', 1.0],
]

export function resolveIsoPitchMm(diamMm: number): { label: string; pitchMm: number } {
  const d = Number.isFinite(diamMm) && diamMm > 0 ? diamMm : 3.0
  let best = ISO_METRIC_PITCH_TABLE[5]
  let bestDist = Infinity
  for (const row of ISO_METRIC_PITCH_TABLE) {
    const dist = Math.abs(row[0] - d)
    if (dist < bestDist) {
      bestDist = dist
      best = row
    }
  }
  if (bestDist <= 0.12) {
    return { label: `${best[1]}×${best[2].toFixed(2)}`, pitchMm: best[2] }
  }
  const pitchMm = Number(Math.max(0.2, Math.min(1.25, 0.155 * d + 0.06)).toFixed(2))
  const dStr = Number(d.toFixed(2)).toString()
  return { label: `M${dStr}×${pitchMm.toFixed(2)}`, pitchMm }
}

export type CmeFilterFamily =
  | 'coaxial_cavity'
  | 'waveguide_iris'
  | 'siw_cavity'
  | 'planar_bpf'
  | 'planar_lpf'

export function resolveCmeFilterFamily(filterKind: string, filterType: string): CmeFilterFamily {
  if (filterKind === 'coaxial_cavity') return 'coaxial_cavity'
  if (filterKind === 'waveguide_iris') return 'waveguide_iris'
  if (filterKind === 'siw_cavity') return 'siw_cavity'
  if (isPlanarLpfKind(filterKind) || filterType === 'lowpass') return 'planar_lpf'
  return 'planar_bpf'
}

export function matricesNearlyEqual(
  a: number[][] | null | undefined,
  b: number[][] | null | undefined,
  tol = 1e-4,
): boolean {
  if (!a || !b || a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    const ra = a[i]
    const rb = b[i]
    if (!ra || !rb || ra.length !== rb.length) return false
    for (let j = 0; j < ra.length; j++) {
      if (Math.abs((ra[j] ?? 0) - (rb[j] ?? 0)) > tol) return false
    }
  }
  return true
}

export interface RecomputeCmeOptions {
  preserveCurrentScrew?: boolean
  targetMatrixOverride?: number[][] | null
}

export interface CmeRecomputeState {
  cavityConfig: CavityDesignConfig
  spec: FilterSpec
  emSmData: Record<string, unknown> | null
  emLiveTuneOverrides: EmLiveTuneOverrides
}

export function recomputeCmeDeltasForLatestGeometry(
  raw: CmeResponseData,
  state: CmeRecomputeState,
  opts?: RecomputeCmeOptions,
): CmeResponseData {
  const cfg = state.cavityConfig
  const nRes = raw.resonator_detunings.length
  if (nRes === 0) return raw

  const targetMat =
    opts?.targetMatrixOverride &&
    opts.targetMatrixOverride.length === nRes + 2 &&
    raw.delta_matrix !== null
      ? opts.targetMatrixOverride
      : null
  const extMat = raw.extracted_matrix?.matrix ?? null
  const bwMhz = Math.max(1e-6, state.spec.bandwidth_mhz)
  const isCoax = cfg.filterKind === 'coaxial_cavity'
  const order = Math.max(state.spec.order, nRes)
  const clr = isCoax
    ? computeCavityClearances(cfg, state.emSmData, state.emLiveTuneOverrides, order)
    : null

  const updatedDetunings = raw.resonator_detunings.map((d) => {
    let nextIdealMii = d.ideal_mii
    let nextDeltaMii = d.delta_mii
    let nextDeltaFreqMhz = d.delta_freq_mhz
    if (targetMat && targetMat[d.index]) {
      const mIdeal = targetMat[d.index][d.index]
      if (typeof mIdeal === 'number' && Number.isFinite(mIdeal)) {
        nextIdealMii = mIdeal
        nextDeltaMii = d.extracted_mii - nextIdealMii
        nextDeltaFreqMhz = Number((-0.5 * bwMhz * nextDeltaMii).toFixed(3))
      }
    }

    if (!isCoax || !clr || d.recommended_screw_depth_mm == null) {
      return {
        ...d,
        ideal_mii: nextIdealMii,
        delta_mii: nextDeltaMii,
        delta_freq_mhz: nextDeltaFreqMhz,
      }
    }

    const idx = Math.max(0, d.index - 1)
    const latestCur =
      opts?.preserveCurrentScrew && d.current_screw_depth_mm != null
        ? d.current_screw_depth_mm
        : (clr.screws[idx] ?? cfg.tuningScrewDepthMm)
    const rodLen = clr.rods[idx] ?? cfg.rodLengthMm
    const screwD = cfg.tuningScrewDiametersByCavity?.[d.index] ?? cfg.tuningScrewDiameterMm
    const maxDepth = computeMaxSafeScrewDepth(cfg, clr.cavH, rodLen, screwD)
    const isMmW = cfg.cavityWidthMm < 5.0 || cfg.cavityHeightMm < 5.0
    const minDepth = Math.min(maxDepth, isMmW ? 0.05 : 0.2)
    const sens = Math.abs(d.screw_sensitivity_mhz_per_mm ?? 0)
    const dfShift = nextDeltaFreqMhz - d.delta_freq_mhz
    const desiredTarget =
      Math.abs(dfShift) > 1e-4 && sens > 1e-6
        ? d.recommended_screw_depth_mm + dfShift / sens
        : d.recommended_screw_depth_mm
    const clampedTarget = clampCmeScrewDepth(cfg, maxDepth, desiredTarget)
    const nextDelta = Number((clampedTarget - latestCur).toFixed(3))
    const limitHit: 'max_depth' | 'min_depth' | null =
      desiredTarget > maxDepth + 1e-4
        ? 'max_depth'
        : desiredTarget < -1e-4
          ? 'min_depth'
          : d.screw_limit_hit === 'max_depth' && clampedTarget >= maxDepth - 1e-4
            ? 'max_depth'
            : d.screw_limit_hit === 'min_depth' && clampedTarget <= minDepth + 1e-4
              ? 'min_depth'
              : null
    const remFreq =
      limitHit && sens > 1e-6
        ? desiredTarget > maxDepth + 1e-4 || desiredTarget < minDepth - 1e-4
          ? Number((Math.abs(desiredTarget - clampedTarget) * sens).toFixed(2))
          : (d.remaining_freq_mhz ?? 0)
        : 0
    return {
      ...d,
      ideal_mii: nextIdealMii,
      delta_mii: nextDeltaMii,
      delta_freq_mhz: nextDeltaFreqMhz,
      current_screw_depth_mm: Number(latestCur.toFixed(3)),
      recommended_screw_depth_mm: clampedTarget,
      recommended_screw_delta_mm: nextDelta,
      screw_limit_hit: limitHit,
      remaining_freq_mhz: remFreq,
    }
  })

  let updatedDeltaMatrix = raw.delta_matrix
  let updatedCouplingErrors = raw.coupling_errors
  if (targetMat && extMat && extMat.length === targetMat.length) {
    updatedDeltaMatrix = extMat.map((row, r) =>
      row.map((val, c) => val - (targetMat[r]?.[c] ?? 0)),
    )
    updatedCouplingErrors = raw.coupling_errors.map((ce) => {
      const idealVal = targetMat[ce.row]?.[ce.col]
      if (typeof idealVal !== 'number' || !Number.isFinite(idealVal)) return ce
      const deltaVal = ce.extracted_value - idealVal
      const errPct = Math.abs(idealVal) > 1e-6 ? (100 * deltaVal) / Math.abs(idealVal) : null
      return {
        ...ce,
        ideal_value: idealVal,
        delta_value: deltaVal,
        error_pct: errPct,
      }
    })
  }

  return {
    ...raw,
    delta_matrix: updatedDeltaMatrix,
    resonator_detunings: updatedDetunings,
    coupling_errors: updatedCouplingErrors,
  }
}

export interface CmeCavityGeometryParams {
  cavityConfig: CavityDesignConfig
  spec: FilterSpec
  extractOrder: number
  referenceMatrix: number[][] | null
  emSmData: Record<string, unknown> | null
  emLiveTuneOverrides: EmLiveTuneOverrides
}

export function buildCmeCavityGeometry({
  cavityConfig,
  spec,
  extractOrder,
  referenceMatrix,
  emSmData,
  emLiveTuneOverrides,
}: CmeCavityGeometryParams): Record<string, unknown> | null {
  let cavityGeometry: Record<string, unknown> | null = null
  if (cavityConfig.filterKind === 'coaxial_cavity') {
    const smFinal = (emSmData as { final_design?: Record<string, unknown> } | null)?.final_design
    const smRods = Array.isArray(smFinal?.resonator_lengths_mm)
      ? (smFinal.resonator_lengths_mm as number[]).map(Number)
      : null
    const cavW =
      typeof smFinal?.cavity_width_mm === 'number'
        ? smFinal.cavity_width_mm
        : cavityConfig.cavityWidthMm
    const rodDia =
      typeof smFinal?.rod_diameter_mm === 'number'
        ? smFinal.rod_diameter_mm
        : cavityConfig.rodDiameterMm
    const fbw = spec.bandwidth_mhz / Math.max(spec.center_freq_mhz, 1)
    const fallbackRods = Array.from({ length: extractOrder }, (_, idx) => {
      const mii = referenceMatrix?.[idx + 1]?.[idx + 1] ?? 0
      return Number(Math.max(1.0, cavityConfig.rodLengthMm * (1.0 + 0.5 * fbw * mii)).toFixed(3))
    })
    const baseRods = smRods && smRods.length === extractOrder ? smRods : fallbackRods
    const cavH =
      typeof smFinal?.cavity_height_mm === 'number'
        ? smFinal.cavity_height_mm
        : Number(Math.max(cavityConfig.cavityHeightMm, Math.max(...baseRods) + 0.8).toFixed(3))
    const activeRods =
      emLiveTuneOverrides.perRodLengths && emLiveTuneOverrides.perRodLengths.length === extractOrder
        ? emLiveTuneOverrides.perRodLengths.map((v) =>
            Number(Math.max(1.0, Math.min(cavH - 0.5, v)).toFixed(3)),
          )
        : baseRods
    const minRod = Math.min(...activeRods)
    const safeBoreDepth = Number(
      Math.min(Math.max(0.8, minRod - 1.0), Math.max(0.8, cavityConfig.hollowBoreDepthMm)).toFixed(3),
    )
    const activeScrewDiams = Array.from({ length: extractOrder }, (_, idx) => {
      const ov = cavityConfig.tuningScrewDiametersByCavity?.[idx + 1]
      return typeof ov === 'number' && Number.isFinite(ov) && ov >= 0.8
        ? Number(Math.min(12.0, ov).toFixed(2))
        : cavityConfig.tuningScrewDiameterMm
    })
    const activeScrews = activeRods.map((rl, idx) => {
      const screwD = activeScrewDiams[idx] ?? cavityConfig.tuningScrewDiameterMm
      const maxD = computeMaxSafeScrewDepth(cavityConfig, cavH, rl, screwD)
      const hasLive =
        emLiveTuneOverrides.perScrewDepths !== null &&
        emLiveTuneOverrides.perScrewDepths.length === extractOrder
      const desired = hasLive
        ? Number(emLiveTuneOverrides.perScrewDepths![idx])
        : cavityConfig.tuningScrewDepthMm
      return Number(Math.max(0.0, Math.min(maxD, desired)).toFixed(3))
    })
    const smCouplingDims = Array.isArray(smFinal?.coupling_dims_mm)
      ? (smFinal.coupling_dims_mm as number[]).map(Number)
      : null
    const smPortDims = Array.isArray(smFinal?.port_dims_mm)
      ? (smFinal.port_dims_mm as number[]).map(Number)
      : null
    const nAdj = Math.max(0, extractOrder - 1)
    const isOpenCh = cavityConfig.channelMode === 'open_channel'
    const activeIrisWidths = isOpenCh
      ? undefined
      : Array.from({ length: nAdj }, (_, idx) => {
          const live = emLiveTuneOverrides.perIrisWidths?.[idx]
          if (typeof live === 'number' && Number.isFinite(live)) return Number(live.toFixed(3))
          const sm = smCouplingDims?.[idx]
          if (typeof sm === 'number' && Number.isFinite(sm)) return Number(sm.toFixed(3))
          const byPair = cavityConfig.irisWidthsByPair?.[`${idx + 1}-${idx + 2}`]
          if (typeof byPair === 'number' && Number.isFinite(byPair)) return Number(byPair.toFixed(3))
          return Number((cavW * 0.45).toFixed(3))
        })
    const activePostSpacings = isOpenCh
      ? Array.from({ length: nAdj }, (_, idx) => {
          const live = emLiveTuneOverrides.perIrisWidths?.[idx]
          if (typeof live === 'number' && Number.isFinite(live)) return Number(live.toFixed(3))
          const byPair = cavityConfig.postSpacingsByPair?.[`${idx + 1}-${idx + 2}`]
          if (typeof byPair === 'number' && Number.isFinite(byPair)) return Number(byPair.toFixed(3))
          return Number((cavW * 0.9).toFixed(3))
        })
      : undefined
    const activeTapHeights: [number, number] = emLiveTuneOverrides.overrideTapHeights
      ? [
          Number(emLiveTuneOverrides.overrideTapHeights[0].toFixed(3)),
          Number(emLiveTuneOverrides.overrideTapHeights[1].toFixed(3)),
        ]
      : smPortDims && smPortDims.length >= 2
        ? [Number(smPortDims[0].toFixed(3)), Number(smPortDims[1].toFixed(3))]
        : [Number(cavityConfig.tapHeightInMm.toFixed(3)), Number(cavityConfig.tapHeightOutMm.toFixed(3))]
    cavityGeometry = {
      cavity_width_mm: cavW,
      cavity_height_mm: cavH,
      rod_diameter_mm: rodDia,
      rod_length_mm: activeRods[0] ?? cavityConfig.rodLengthMm,
      rod_lengths_mm: activeRods,
      tuning_screw_diameter_mm: cavityConfig.tuningScrewDiameterMm,
      ...(activeScrewDiams.some((d) => Math.abs(d - cavityConfig.tuningScrewDiameterMm) > 1e-3)
        ? { tuning_screw_diameters_mm: activeScrewDiams }
        : {}),
      tuning_screw_depth_mm: activeScrews[0] ?? cavityConfig.tuningScrewDepthMm,
      tuning_screw_depths_mm: activeScrews,
      channel_mode: cavityConfig.channelMode,
      ...(activeIrisWidths && activeIrisWidths.length > 0 ? { iris_widths_mm: activeIrisWidths } : {}),
      ...(activePostSpacings && activePostSpacings.length > 0
        ? { post_spacings_mm: activePostSpacings }
        : {}),
      tap_heights_mm: activeTapHeights,
      cross_section: cavityConfig.crossSection,
      post_cross_section: cavityConfig.postCrossSection,
      post_style: cavityConfig.postStyle,
      top_hat_diameter_mm: cavityConfig.topHatDiameterMm,
      top_hat_thickness_mm: cavityConfig.topHatThicknessMm,
      hollow_bore_diameter_mm:
        cavityConfig.postStyle === 'hollow_post' ? cavityConfig.hollowBoreDiameterMm : null,
      hollow_bore_depth_mm: cavityConfig.postStyle === 'hollow_post' ? safeBoreDepth : null,
      cavity_corner_radius_mm: cavityConfig.cavityCornerRadiusMm,
      material: cavityConfig.material,
      ...serializeTopDielectricPayload(cavityConfig),
    }
  }
  return cavityGeometry
}

export interface CmeWriteBackPreviewRow {
  index: number
  label: string
  curMm: number
  nextMm: number
  deltaMm: number
  clearanceMm: number
  tight: boolean
  pairedWith?: number
}

export interface CmeWriteBackPreviewParams {
  result: CmeResponseData | null
  selectedCavities: number[]
  applySymmetric: boolean
  emSmData: Record<string, unknown> | null
  emLiveTuneOverrides: EmLiveTuneOverrides
  cavityConfig: CavityDesignConfig
}

export function computeCmeWriteBackPreview({
  result,
  selectedCavities,
  applySymmetric,
  emSmData,
  emLiveTuneOverrides,
  cavityConfig,
}: CmeWriteBackPreviewParams): CmeWriteBackPreviewRow[] {
  if (!result || selectedCavities.length === 0) return []
  const n = result.resonator_detunings.length
  const smDesign = (emSmData?.final_design ?? null) as Record<string, unknown> | null
  const smRods = Array.isArray(smDesign?.resonator_lengths_mm)
    ? (smDesign.resonator_lengths_mm as number[])
    : null
  const baseRods =
    emLiveTuneOverrides.perRodLengths && emLiveTuneOverrides.perRodLengths.length === n
      ? emLiveTuneOverrides.perRodLengths
      : smRods && smRods.length === n
        ? smRods
        : Array.from({ length: n }, () => cavityConfig.rodLengthMm)

  const selSet = new Set(selectedCavities)
  const targetByIdx = new Map<number, number>()
  for (const d of result.resonator_detunings) {
    if (selSet.has(d.index) && d.recommended_screw_depth_mm != null) {
      targetByIdx.set(d.index - 1, d.recommended_screw_depth_mm)
    }
  }

  const rows: CmeWriteBackPreviewRow[] = []

  for (let i = 0; i < n; i++) {
    const mirror = n - 1 - i
    const hasDirect = targetByIdx.has(i)
    const hasMirror = applySymmetric && targetByIdx.has(mirror)
    if (!hasDirect && !hasMirror) continue
    const d = result.resonator_detunings[i]
    const curMm =
      d.current_screw_depth_mm ??
      emLiveTuneOverrides.perScrewDepths?.[i] ??
      cavityConfig.tuningScrewDepthMm
    const rawTarget =
      applySymmetric && hasDirect && hasMirror
        ? 0.5 * ((targetByIdx.get(i) ?? curMm) + (targetByIdx.get(mirror) ?? curMm))
        : hasDirect
          ? (targetByIdx.get(i) ?? curMm)
          : (targetByIdx.get(mirror) ?? curMm)
    const effCavH =
      typeof smDesign?.cavity_height_mm === 'number' && Number.isFinite(smDesign.cavity_height_mm)
        ? smDesign.cavity_height_mm
        : Math.max(cavityConfig.cavityHeightMm, Math.max(...baseRods) + 0.8)
    const rodLen = baseRods[i] ?? cavityConfig.rodLengthMm
    const screwD =
      cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? cavityConfig.tuningScrewDiameterMm
    const maxD = computeMaxSafeScrewDepth(cavityConfig, effCavH, rodLen, screwD)
    const nextMm = clampCmeScrewDepth(cavityConfig, maxD, rawTarget)
    const clearanceMm = computeSingleCavityClearance(cavityConfig, effCavH, rodLen, nextMm, screwD)
    const minSafeClearance = cavityConfig.postStyle === 'hollow_post' ? 0.2 : 0.7
    rows.push({
      index: i + 1,
      label: d.label,
      curMm,
      nextMm,
      deltaMm: nextMm - curMm,
      clearanceMm,
      tight: clearanceMm < minSafeClearance,
      pairedWith: applySymmetric && mirror !== i ? mirror + 1 : undefined,
    })
  }
  return rows
}

export interface CmeBenchHeroItem extends CmeResonatorDetuning {
  iso: { label: string; pitchMm: number }
  deltaMm: number | null | undefined
  turns: number | null
  postClr: number | null
  ok: boolean
}

export interface CmeBenchHeroStats {
  measuredRlDb: number | null
  targetRl: number
  isConverged: boolean
  hero: CmeBenchHeroItem | null
  queue: CmeBenchHeroItem[]
  topCoupling: CmeCouplingError | null
}

export interface CmeBenchHeroStatsParams {
  result: CmeResponseData | null
  spec: Pick<FilterSpec, 'center_freq_mhz' | 'bandwidth_mhz' | 'return_loss_db' | 'order'>
  cavityConfig: CavityDesignConfig
  emSmData: Record<string, unknown> | null
  emLiveTuneOverrides: EmLiveTuneOverrides
}

export function computeCmeBenchHeroStats({
  result,
  spec,
  cavityConfig,
  emSmData,
  emLiveTuneOverrides,
}: CmeBenchHeroStatsParams): CmeBenchHeroStats | null {
  if (!result) return null
  const f0 = Math.max(1e-6, spec.center_freq_mhz)
  const bw = Math.max(1e-6, spec.bandwidth_mhz)
  // Exact backend passband definition: |Omega| <= 1, Omega = (f0/BW) * (f/f0 - f0/f)
  let worstPbRl = Infinity
  for (let i = 0; i < result.freq_mhz.length; i++) {
    const f = result.freq_mhz[i]
    if (!Number.isFinite(f) || f <= 0) continue
    const omega = (f0 / bw) * (f / f0 - f0 / f)
    if (Math.abs(omega) <= 1.0) {
      const rl = -result.measured_s11_db[i]
      if (Number.isFinite(rl) && rl < worstPbRl) worstPbRl = rl
    }
  }
  const measuredRlDb = Number.isFinite(worstPbRl) ? Math.max(0, worstPbRl) : null
  const targetRl = spec.return_loss_db

  const sorted = [...result.resonator_detunings].sort(
    (a, b) => Math.abs(b.delta_freq_mhz) - Math.abs(a.delta_freq_mhz),
  )
  const top = sorted[0] ?? null
  const allAligned = sorted.every((d) => Math.abs(d.delta_freq_mhz) <= 0.5)
  const isConverged =
    allAligned && measuredRlDb !== null && measuredRlDb >= targetRl - 0.5

  const clrSummary = computeCavityClearances(
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
    Math.max(spec.order, result.resonator_detunings.length),
  )
  const buildItem = (d: CmeResponseData['resonator_detunings'][number]): CmeBenchHeroItem => {
    const diamMm =
      cavityConfig.tuningScrewDiametersByCavity?.[d.index] ?? cavityConfig.tuningScrewDiameterMm
    const iso = resolveIsoPitchMm(diamMm)
    const deltaMm = d.recommended_screw_delta_mm
    const turns = deltaMm != null ? Math.abs(deltaMm) / iso.pitchMm : null
    const rodL = clrSummary.rods[d.index - 1] ?? cavityConfig.rodLengthMm
    const recDepth = d.recommended_screw_depth_mm
    const postClr =
      recDepth != null
        ? computeSingleCavityClearance(cavityConfig, clrSummary.cavH, rodL, recDepth, diamMm)
        : null
    return {
      ...d,
      iso,
      deltaMm,
      turns,
      postClr,
      ok: Math.abs(d.delta_freq_mhz) <= 0.5,
    }
  }

  const queue = sorted.map(buildItem)
  const hero = top ? buildItem(top) : null
  const topCoupling =
    result.coupling_errors.length > 0
      ? [...result.coupling_errors].sort(
          (a, b) => Math.abs(b.error_pct ?? 0) - Math.abs(a.error_pct ?? 0),
        )[0]
      : null

  return {
    measuredRlDb,
    targetRl,
    isConverged,
    hero,
    queue,
    topCoupling,
  }
}

/** Pure ECharts option bundle builder extracted from the panel's memoized chart options. */
export function buildCmeChartOptions(result: CmeResponseData | null, theme: 'dark' | 'light') {
  return {
    overlayOption: buildCmeOverlayOption(result, theme),
    detuningBarOption: buildCmeDetuningBarOption(result, theme),
    couplingBarOption: buildCmeCouplingBarOption(result, theme),
  }
}

/** Format a number with an explicit leading sign for positive/zero values. */
export function formatSignedNumber(value: number, digits: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`
}
