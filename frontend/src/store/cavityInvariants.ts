/**
 * Coaxial & Planar Cavity Design Configuration Types, Defaults, and Geometric Invariants.
 *
 * Extracted from useFilterStore.ts so cavity clamping and reset formulas are pure, testable,
 * and short-circuit coaxial mechanical clamping when only planar/SIW/substrate keys change.
 */

import type { FilterSpec } from '../types/filter'
import {
  type TopDielectricPreset,
  isTopDielectricScrewBlocked,
  resolveEffectiveTopDielectricDims,
  sanitizeTopDielectricPreset,
} from '../lib/payloads/coaxDielectric'

export type { TopDielectricPreset }

export type CavityCrossSection = 'square' | 'circular'
export type PostCrossSection = 'circular' | 'square'
export type ResonatorPostStyle =
  | 'straight_rod'
  | 'top_hat_disk'
  | 'hollow_post'
  | 'stepped_sir'
  | 't_shaped_sir'
export type PortTapStyle = 'direct_tap' | 'capacitive_probe' | 'inductive_loop'
export type PortMountFace = 'side_wall' | 'end_wall' | 'bottom_floor'
export type CrossCouplingStyle =
  | 'capacitive_probe'
  | 'reversed_post'
  | 'coupling_screw_window'
  | 'inductive_iris'
  | 'interdigital_inline'
export type FeedthroughPreset =
  | 'bead_038'
  | 'bead_030'
  | 'bead_050'
  | 'bead_0635'
  | 'sma_ptfe_127'
  | 'conn_185_ptfe_030'
  | 'bead_020_mmwave'
  | 'custom'
export type FeedthroughDielectric = 'corning_7070' | 'sealing_glass_48' | 'ptfe' | 'custom'
export type ChannelMode = 'iris_septum' | 'open_channel'
export type TapConnectionStyle = 'integral_arm' | 'bent_pin'

export interface EmLiveTuneOverrides {
  perScrewDepths: number[] | null
  perRodLengths: number[] | null
  perIrisWidths: number[] | null
  perIrisHeights: number[] | null
  perIrisThicknesses: number[] | null
  perIrisScrewDepths: number[] | null
  overrideTapHeights: [number, number] | null
  perCrossPens: Record<string, number> | null
  perCrossWidths?: Record<string, number> | null
}

export type ToastLevel = 'info' | 'success' | 'warning' | 'error'

export interface ToastItem {
  id: string
  level: ToastLevel
  message: string
  detail?: string
  ts: number
}

export type SpecPanelMode = 'pinned' | 'rail'

export interface TuningRoundSnapshot {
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

export const EMPTY_LIVE_TUNE_OVERRIDES: EmLiveTuneOverrides = {
  perScrewDepths: null,
  perRodLengths: null,
  perIrisWidths: null,
  perIrisHeights: null,
  perIrisThicknesses: null,
  perIrisScrewDepths: null,
  overrideTapHeights: null,
  perCrossPens: null,
  perCrossWidths: null,
}

export type CavityMetalMaterial = 'silver' | 'copper' | 'gold' | 'aluminum' | 'brass'
export type ScrewMetalMaterial = 'silver' | 'invar_silver' | 'copper' | 'brass' | 'stainless_steel'

const VALID_CAVITY_MATERIALS = new Set<CavityMetalMaterial>([
  'silver',
  'copper',
  'gold',
  'aluminum',
  'brass',
])

const VALID_SCREW_MATERIALS = new Set<ScrewMetalMaterial>([
  'silver',
  'invar_silver',
  'copper',
  'brass',
  'stainless_steel',
])

export function sanitizeCavityMaterial(
  raw: unknown,
  fallback: CavityMetalMaterial,
): CavityMetalMaterial {
  if (typeof raw === 'string') {
    const low = raw.toLowerCase() as CavityMetalMaterial
    if (VALID_CAVITY_MATERIALS.has(low)) return low
  }
  return fallback
}

export function sanitizeScrewMaterial(
  raw: unknown,
  fallback: ScrewMetalMaterial,
): ScrewMetalMaterial {
  if (typeof raw === 'string') {
    const low = raw.toLowerCase() as ScrewMetalMaterial
    if (VALID_SCREW_MATERIALS.has(low)) return low
  }
  return fallback
}

export type FilterKindOption =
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

export type SpiralLoopShapeOption = 't_stub' | 'square' | 'octagonal'

export type SiwCavityShapeOption = 'rectangular' | 'circular' | 'hexagonal'
export type SiwFeedTypeOption = 'microstrip_taper' | 'gcpw_taper' | 'coax_probe'
export type PcbProcessTierOption = 'standard_pcb' | 'rf_precision_pcb' | 'thin_film'
export type MicrostripFeedModeOption = 'auto' | 'tapped' | 'coupled'

export interface PlanarRejectionGoal {
  id: string
  freqMhz: number
  freqEndMhz?: number | null
  minRejectionDb: number
}

export interface CavityDesignConfig {
  filterKind: FilterKindOption
  waveguideMode?: 'rect' | 'circular'
  circularDualMode?: boolean
  substratePreset: string
  substrateEr: number
  substrateTanD: number
  substrateHeightMm: number
  copperThicknessMm: number
  roughnessId: string
  roughnessRqUm: number
  z0Ohm: number
  shieldEnabled: boolean
  shieldAirHeightMm: number
  pcbProcessTier: PcbProcessTierOption
  microstripFeedMode: MicrostripFeedModeOption
  pcbMinGapMm: number
  lpfZHighOhm: number
  lpfZLowOhm: number
  radialAngleDeg: number
  radialButterfly: boolean
  spiralShape: SpiralLoopShapeOption
  stubIndZOhm: number
  stubCapZOhm: number
  planarRejectionGoals: PlanarRejectionGoal[]
  siwCavityShape: SiwCavityShapeOption
  siwFeedType: SiwFeedTypeOption
  siwViaDiameterMm: number | null
  siwViaPitchMm: number | null
  siwEquivalentWallMode: boolean
  crossSection: CavityCrossSection
  material: CavityMetalMaterial
  resonatorMaterial: CavityMetalMaterial
  screwMaterial: ScrewMetalMaterial
  waveportDeembed: boolean
  cavityWidthMm: number
  cavityHeightMm: number
  wallThicknessMm: number
  coverThicknessMm?: number | null
  sideWallThicknessMm?: number | null
  portWallThicknessMm?: number | null
  cavityCornerRadiusMm: number
  postCrossSection: PostCrossSection
  postStyle: ResonatorPostStyle
  rodDiameterMm: number
  rodLengthMm: number
  topHatDiameterMm: number
  topHatThicknessMm: number
  hollowBoreDiameterMm: number
  hollowBoreDepthMm: number
  tuningScrewDiameterMm: number
  irisScrewDiameterMm: number | null
  tuningScrewDiametersByCavity: Record<number, number>
  irisScrewDiametersByPair: Record<string, number>
  tuningScrewDepthMm: number
  tapStyle: PortTapStyle
  portFace: PortMountFace
  tapHeightInMm: number
  tapHeightOutMm: number
  portHeightInMm: number
  portHeightOutMm: number
  probeGapMm: number
  loopAreaMm2: number
  feedthroughPreset: FeedthroughPreset
  feedthroughDielectric: FeedthroughDielectric
  feedthroughEr: number
  feedthroughTand: number
  feedthroughPinDiameterMm: number
  feedthroughDielDiameterMm: number
  feedthroughSleeveDiameterMm: number
  feedthroughPinProtrusionMm: number
  feedthroughLock50Ohm: boolean
  tapConnectionStyle: TapConnectionStyle
  tapArmWidthMm: number
  tapArmThicknessMm: number
  tapWallClearanceMm: number
  irisThicknessMm: number
  channelMode: ChannelMode
  endWallClearanceMm: number | null
  postSpacingsByPair: Record<string, number>
  irisCouplingScrewDepthMm: number
  irisScrewDepthsByPair: Record<string, number>
  irisWidthsByPair: Record<string, number>
  irisHeightsByPair?: Record<string, number>
  irisThicknessesByPair: Record<string, number>
  crossProbePensByPair: Record<string, number>
  crossCouplingStyle: CrossCouplingStyle
  // Phase 1 coaxial top-end localized dielectric loading (concentric ceramic ring)
  topDielEnabled: boolean
  topDielPreset: TopDielectricPreset
  topDielEr: number
  topDielTanD: number
  topDielOdMm: number | null
  topDielIdMm: number | null
  topDielThicknessMm: number
  topDielTargetAirGapMm: number
}

export type CavityConfig = CavityDesignConfig

export const DEFAULT_CAVITY_CONFIG: CavityDesignConfig = {
  filterKind: 'coaxial_cavity',
  waveguideMode: 'rect',
  circularDualMode: false,
  substratePreset: 'rogers_4350b',
  substrateEr: 3.66,
  substrateTanD: 0.0037,
  substrateHeightMm: 0.508,
  copperThicknessMm: 0.0175,
  roughnessId: 'rtf',
  roughnessRqUm: 1.1,
  z0Ohm: 50.0,
  shieldEnabled: false,
  shieldAirHeightMm: 6.0,
  pcbProcessTier: 'rf_precision_pcb',
  microstripFeedMode: 'auto',
  pcbMinGapMm: 0.08,
  lpfZHighOhm: 110.0,
  lpfZLowOhm: 20.0,
  radialAngleDeg: 60.0,
  radialButterfly: true,
  spiralShape: 't_stub',
  stubIndZOhm: 75.0,
  stubCapZOhm: 28.0,
  planarRejectionGoals: [],
  siwCavityShape: 'rectangular',
  siwFeedType: 'microstrip_taper',
  siwViaDiameterMm: null,
  siwViaPitchMm: null,
  siwEquivalentWallMode: false,
  crossSection: 'square',
  material: 'silver',
  resonatorMaterial: 'silver',
  screwMaterial: 'silver',
  waveportDeembed: true,
  cavityWidthMm: 24.0,
  cavityHeightMm: 28.0,
  wallThicknessMm: 4.0,
  coverThicknessMm: null,
  sideWallThicknessMm: null,
  portWallThicknessMm: null,
  cavityCornerRadiusMm: 0.0,
  postCrossSection: 'circular',
  postStyle: 'straight_rod',
  rodDiameterMm: 6.68,
  rodLengthMm: 24.98,
  topHatDiameterMm: 11.0,
  topHatThicknessMm: 3.0,
  hollowBoreDiameterMm: 4.2,
  hollowBoreDepthMm: 14.0,
  tuningScrewDiameterMm: 3.0,
  irisScrewDiameterMm: null,
  tuningScrewDiametersByCavity: {},
  irisScrewDiametersByPair: {},
  tuningScrewDepthMm: 0.0,
  tapStyle: 'direct_tap',
  portFace: 'end_wall',
  tapHeightInMm: 8.2,
  tapHeightOutMm: 8.2,
  portHeightInMm: 14.0,
  portHeightOutMm: 14.0,
  probeGapMm: 1.2,
  loopAreaMm2: 18.0,
  feedthroughPreset: 'bead_038',
  feedthroughDielectric: 'corning_7070',
  feedthroughEr: 4.1,
  feedthroughTand: 0.0006,
  feedthroughPinDiameterMm: 0.38,
  feedthroughDielDiameterMm: 2.05,
  feedthroughSleeveDiameterMm: 2.50,
  feedthroughPinProtrusionMm: 1.8,
  feedthroughLock50Ohm: true,
  tapConnectionStyle: 'integral_arm',
  tapArmWidthMm: 2.0,
  tapArmThicknessMm: 1.8,
  tapWallClearanceMm: 1.2,
  irisThicknessMm: 3.0,
  channelMode: 'iris_septum',
  endWallClearanceMm: null,
  postSpacingsByPair: {},
  irisCouplingScrewDepthMm: 0.0,
  irisScrewDepthsByPair: {},
  irisWidthsByPair: {},
  irisHeightsByPair: {},
  irisThicknessesByPair: {},
  crossProbePensByPair: {},
  crossCouplingStyle: 'capacitive_probe',
  topDielEnabled: false,
  topDielPreset: 'alumina_996',
  topDielEr: 9.8,
  topDielTanD: 0.0002,
  topDielOdMm: null,
  topDielIdMm: null,
  topDielThicknessMm: 1.5,
  topDielTargetAirGapMm: 0.5,
}

const PURE_PLANAR_SIW_KEYS = new Set<keyof CavityDesignConfig>([
  'filterKind',
  'waveguideMode',
  'circularDualMode',
  'substratePreset',
  'substrateEr',
  'substrateTanD',
  'substrateHeightMm',
  'copperThicknessMm',
  'roughnessId',
  'roughnessRqUm',
  'z0Ohm',
  'shieldEnabled',
  'shieldAirHeightMm',
  'pcbProcessTier',
  'microstripFeedMode',
  'pcbMinGapMm',
  'lpfZHighOhm',
  'lpfZLowOhm',
  'radialAngleDeg',
  'radialButterfly',
  'spiralShape',
  'stubIndZOhm',
  'stubCapZOhm',
  'planarRejectionGoals',
  'siwCavityShape',
  'siwFeedType',
  'siwViaDiameterMm',
  'siwViaPitchMm',
  'siwEquivalentWallMode',
])

export const NON_DESTRUCTIVE_CAVITY_KEYS = new Set<keyof CavityDesignConfig>([
  'waveportDeembed',
  'screwMaterial',
  'tuningScrewDiameterMm',
  'irisScrewDiameterMm',
  'tuningScrewDiametersByCavity',
  'irisScrewDiametersByPair',
  'irisWidthsByPair',
  'irisThicknessesByPair',
  'irisHeightsByPair',
  'irisScrewDepthsByPair',
  'crossProbePensByPair',
])

function shallowFieldEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false
    for (let i = 0; i < a.length; i += 1) {
      if (!shallowFieldEqual(a[i], b[i])) return false
    }
    return true
  }
  const recA = a as Record<string, unknown>
  const recB = b as Record<string, unknown>
  const keysA = Object.keys(recA)
  const keysB = Object.keys(recB)
  if (keysA.length !== keysB.length) return false
  for (let i = 0; i < keysA.length; i += 1) {
    const k = keysA[i]
    if (!Object.prototype.hasOwnProperty.call(recB, k)) return false
    if (!shallowFieldEqual(recA[k], recB[k])) return false
  }
  return true
}

export function clampCavityConfig(
  prev: CavityDesignConfig,
  patch: Partial<CavityDesignConfig>,
): { next: CavityDesignConfig; changedKeys: (keyof CavityDesignConfig)[]; destructiveChange: boolean } {
  const next: CavityDesignConfig = { ...prev, ...patch }
  const patchKeys = Object.keys(patch) as (keyof CavityDesignConfig)[]
  const planarOnlyPatch =
    patchKeys.length > 0 && patchKeys.every((k) => PURE_PLANAR_SIW_KEYS.has(k))

  if (!planarOnlyPatch) {
    if (next.postStyle === 't_shaped_sir') {
      next.postCrossSection = 'square'
    }
    // Phase 1 top-end ceramic ring requires circular straight_rod: keep mutually consistent
    if (patch.topDielEnabled === true) {
      next.postStyle = 'straight_rod'
      next.postCrossSection = 'circular'
    } else if (next.postStyle !== 'straight_rod' || next.postCrossSection !== 'circular') {
      next.topDielEnabled = false
    }
    if (next.channelMode === 'open_channel' && next.crossCouplingStyle === 'interdigital_inline') {
      next.crossSection = 'square'
    }
    const isMmWave = next.cavityWidthMm < 5.0 || next.cavityHeightMm < 5.0
    const dimPrec = isMmWave ? 4 : 2
    const dimScale = Math.pow(10, dimPrec)
    const minDielAir = isMmWave ? 0.08 : 0.12
    const radClr = isMmWave ? 0.22 : 0.55
    const maxRodDia =
      next.crossSection === 'circular' && next.postCrossSection === 'square'
        ? Math.max(0.25, Number(((next.cavityWidthMm - radClr) / Math.SQRT2).toFixed(dimPrec)))
        : Math.max(0.25, Number((next.cavityWidthMm * 0.8).toFixed(dimPrec)))
    if (next.rodDiameterMm > maxRodDia) next.rodDiameterMm = maxRodDia
    const topDielActive = Boolean(
      next.topDielEnabled &&
        next.postStyle === 'straight_rod' &&
        next.postCrossSection === 'circular',
    )
    const baseRodHeadroom = isMmWave ? 0.15 : 0.35
    const rawDielTForRod =
      topDielActive && Number.isFinite(next.topDielThicknessMm) && next.topDielThicknessMm > 0
        ? next.topDielThicknessMm
        : topDielActive
          ? 1.5
          : 0
    const onlyEditingDielThick =
      patch.topDielThicknessMm !== undefined &&
      patch.rodLengthMm === undefined &&
      patch.cavityHeightMm === undefined
    const enablingDielWithoutRodEdit =
      patch.topDielEnabled === true && !prev.topDielEnabled && patch.rodLengthMm === undefined
    const rodHeadroom =
      topDielActive && !onlyEditingDielThick && !enablingDielWithoutRodEdit
        ? Math.max(baseRodHeadroom, rawDielTForRod + minDielAir)
        : baseRodHeadroom
    const maxRodLen = Math.max(
      0.25,
      Math.floor((next.cavityHeightMm - rodHeadroom + 1e-9) * dimScale) / dimScale,
    )
    if (next.rodLengthMm > maxRodLen) next.rodLengthMm = maxRodLen
    const maxBoreDia = Math.max(0.15, Number((next.rodDiameterMm - (isMmWave ? 0.2 : 0.6)).toFixed(2)))
    if (next.hollowBoreDiameterMm > maxBoreDia) next.hollowBoreDiameterMm = maxBoreDia
    const maxBoreDepth = Math.max(0.15, Number((next.rodLengthMm - (isMmWave ? 0.2 : 1.0)).toFixed(2)))
    next.hollowBoreDepthMm = Number(
      Math.max(isMmWave ? 0.15 : 0.5, Math.min(maxBoreDepth, next.hollowBoreDepthMm)).toFixed(2),
    )
    const minTapH = isMmWave ? 0.1 : 0.5
    const maxTapH = Math.max(minTapH, Number((next.rodLengthMm * 0.92).toFixed(dimPrec)))
    next.tapHeightInMm = Number(Math.max(minTapH, Math.min(maxTapH, next.tapHeightInMm)).toFixed(dimPrec))
    next.tapHeightOutMm = Number(Math.max(minTapH, Math.min(maxTapH, next.tapHeightOutMm)).toFixed(dimPrec))
    next.wallThicknessMm = Number(Math.max(0.5, Math.min(30.0, next.wallThicknessMm ?? 4.0)).toFixed(2))
    next.coverThicknessMm =
      next.coverThicknessMm !== undefined && next.coverThicknessMm !== null && Number.isFinite(next.coverThicknessMm)
        ? Number(Math.max(0.4, Math.min(30.0, next.coverThicknessMm)).toFixed(2))
        : null
    next.sideWallThicknessMm =
      next.sideWallThicknessMm !== undefined &&
      next.sideWallThicknessMm !== null &&
      Number.isFinite(next.sideWallThicknessMm)
        ? Number(Math.max(0.4, Math.min(30.0, next.sideWallThicknessMm)).toFixed(2))
        : null
    next.portWallThicknessMm =
      next.portWallThicknessMm !== undefined &&
      next.portWallThicknessMm !== null &&
      Number.isFinite(next.portWallThicknessMm)
        ? Number(Math.max(0.4, Math.min(30.0, next.portWallThicknessMm)).toFixed(2))
        : null
    next.irisThicknessMm = Number(Math.max(0.25, Math.min(20.0, next.irisThicknessMm ?? 3.0)).toFixed(2))
    next.feedthroughEr = Number(Math.max(1.0, Math.min(30.0, next.feedthroughEr ?? 4.1)).toFixed(3))
    next.feedthroughTand = Number(Math.max(0.0, Math.min(0.2, next.feedthroughTand ?? 0.0006)).toFixed(6))
    next.feedthroughPinDiameterMm = Number(
      Math.max(0.12, Math.min(2.5, next.feedthroughPinDiameterMm ?? 0.38)).toFixed(3),
    )
    if (
      next.feedthroughLock50Ohm &&
      next.feedthroughPreset === 'custom' &&
      patch.feedthroughDielDiameterMm === undefined &&
      (patch.feedthroughPinDiameterMm !== undefined ||
        patch.feedthroughEr !== undefined ||
        patch.feedthroughLock50Ohm === true)
    ) {
      next.feedthroughDielDiameterMm = Number(
        (next.feedthroughPinDiameterMm * Math.exp(0.83391 * Math.sqrt(next.feedthroughEr))).toFixed(3),
      )
    } else {
      next.feedthroughDielDiameterMm = Number(
        Math.max(
          next.feedthroughPinDiameterMm + 0.12,
          Math.min(12.0, next.feedthroughDielDiameterMm ?? 2.05),
        ).toFixed(3),
      )
    }
    next.feedthroughSleeveDiameterMm = Number(
      Math.max(next.feedthroughDielDiameterMm, Math.min(15.0, next.feedthroughSleeveDiameterMm ?? 2.5)).toFixed(3),
    )
    next.feedthroughPinProtrusionMm = Number(
      Math.max(0.15, Math.min(8.0, next.feedthroughPinProtrusionMm ?? 1.8)).toFixed(2),
    )
    const minArm = isMmWave ? 0.15 : 0.5
    next.tapArmWidthMm = Number(Math.max(minArm, Math.min(12.0, next.tapArmWidthMm ?? 2.0)).toFixed(2))
    next.tapArmThicknessMm = Number(Math.max(minArm, Math.min(12.0, next.tapArmThicknessMm ?? 1.8)).toFixed(2))
    const maxCornerR = Number(Math.max(0, next.cavityWidthMm * 0.22).toFixed(2))
    next.cavityCornerRadiusMm = Number(Math.max(0.0, Math.min(maxCornerR, next.cavityCornerRadiusMm ?? 0.0)).toFixed(2))
    const minWallGap = isMmWave ? 0.15 : 0.5
    const maxTapWallGap = Number(Math.max(minWallGap, (next.cavityWidthMm - next.rodDiameterMm) * 0.42).toFixed(2))
    next.tapWallClearanceMm = Number(
      Math.max(minWallGap, Math.min(Math.min(6.0, maxTapWallGap), next.tapWallClearanceMm ?? 1.2)).toFixed(2),
    )
    const rHole = 0.5 * Math.max(next.feedthroughDielDiameterMm, next.feedthroughSleeveDiameterMm)
    const minPortH = Math.min(
      next.cavityHeightMm * 0.5,
      isMmWave
        ? Math.max(0.25, Number((rHole + 0.12).toFixed(2)))
        : Math.max(1.0, Number((rHole + 0.35).toFixed(2))),
    )
    const maxPortH = Math.max(minPortH, Number((next.cavityHeightMm - minPortH).toFixed(2)))
    next.portHeightInMm = Number(Math.max(minPortH, Math.min(maxPortH, next.portHeightInMm)).toFixed(2))
    next.portHeightOutMm = Number(Math.max(minPortH, Math.min(maxPortH, next.portHeightOutMm)).toFixed(2))
    const maxCouplingScrew = Math.max(0.0, Number((next.cavityHeightMm - (isMmWave ? 0.25 : 1.5)).toFixed(2)))
    next.irisCouplingScrewDepthMm = Number(
      Math.max(0.0, Math.min(maxCouplingScrew, next.irisCouplingScrewDepthMm ?? 0.0)).toFixed(2),
    )
    if (Object.keys(next.irisScrewDepthsByPair ?? {}).length > 0) {
      const clampedSD: Record<string, number> = {}
      for (const [k, v] of Object.entries(next.irisScrewDepthsByPair)) {
        if (Number.isFinite(v)) {
          clampedSD[k] = Number(Math.max(0.0, Math.min(maxCouplingScrew, v)).toFixed(2))
        }
      }
      next.irisScrewDepthsByPair = clampedSD
    } else {
      next.irisScrewDepthsByPair = {}
    }
    const minIris = isMmWave ? 0.3 : 1.5
    const maxIris = Math.max(minIris, Number((next.cavityWidthMm * 0.92).toFixed(dimPrec)))
    if (Object.keys(next.irisWidthsByPair).length > 0) {
      const clamped: Record<string, number> = {}
      for (const [k, v] of Object.entries(next.irisWidthsByPair)) {
        if (Number.isFinite(v)) {
          clamped[k] = v <= 1e-5 ? 0 : Number(Math.max(minIris, Math.min(maxIris, v)).toFixed(dimPrec))
        }
      }
      next.irisWidthsByPair = clamped
    }
    if (Object.keys(next.irisThicknessesByPair ?? {}).length > 0) {
      const clampedT: Record<string, number> = {}
      for (const [k, v] of Object.entries(next.irisThicknessesByPair)) {
        if (Number.isFinite(v)) {
          clampedT[k] = Number(Math.max(0.25, Math.min(20.0, v)).toFixed(2))
        }
      }
      next.irisThicknessesByPair = clampedT
    }
    const maxCrossPen = Math.max(0.25, Number((0.5 * next.cavityWidthMm - (isMmWave ? 0.15 : 0.55)).toFixed(2)))
    if (Object.keys(next.crossProbePensByPair ?? {}).length > 0) {
      const clampedPen: Record<string, number> = {}
      for (const [k, v] of Object.entries(next.crossProbePensByPair)) {
        if (Number.isFinite(v)) {
          clampedPen[k] = Number(Math.max(0.15, Math.min(maxCrossPen, v)).toFixed(2))
        }
      }
      next.crossProbePensByPair = clampedPen
    }
    next.screwMaterial = sanitizeScrewMaterial(next.screwMaterial, prev.screwMaterial)
    const minScrewDia = isMmWave ? 0.6 : 0.8
    const maxScrewDia = Math.max(minScrewDia, Number((next.cavityWidthMm - (isMmWave ? 0.35 : 0.8)).toFixed(2)))
    next.tuningScrewDiameterMm = Number(
      Math.max(minScrewDia, Math.min(maxScrewDia, next.tuningScrewDiameterMm ?? 3.0)).toFixed(2),
    )
    next.irisScrewDiameterMm =
      typeof next.irisScrewDiameterMm === 'number' && Number.isFinite(next.irisScrewDiameterMm)
        ? Number(Math.max(minScrewDia, Math.min(maxScrewDia, next.irisScrewDiameterMm)).toFixed(2))
        : null
    if (Object.keys(next.tuningScrewDiametersByCavity ?? {}).length > 0) {
      const clampedCavD: Record<number, number> = {}
      for (const [k, v] of Object.entries(next.tuningScrewDiametersByCavity)) {
        const ci = Number(k)
        if (Number.isInteger(ci) && ci >= 1 && ci <= 20 && Number.isFinite(v)) {
          clampedCavD[ci] = Number(Math.max(minScrewDia, Math.min(maxScrewDia, v)).toFixed(2))
        }
      }
      next.tuningScrewDiametersByCavity = clampedCavD
    } else {
      next.tuningScrewDiametersByCavity = {}
    }
    if (Object.keys(next.irisScrewDiametersByPair ?? {}).length > 0) {
      const clampedPairD: Record<string, number> = {}
      for (const [k, v] of Object.entries(next.irisScrewDiametersByPair)) {
        if (Number.isFinite(v)) {
          clampedPairD[k] = Number(Math.max(minScrewDia, Math.min(maxScrewDia, v)).toFixed(2))
        }
      }
      next.irisScrewDiametersByPair = clampedPairD
    } else {
      next.irisScrewDiametersByPair = {}
    }
    next.waveportDeembed =
      typeof next.waveportDeembed === 'boolean' ? next.waveportDeembed : prev.waveportDeembed

    // Clamp top-end dielectric loading parameters safely against current cavity envelope
    next.topDielEnabled = Boolean(
      next.topDielEnabled &&
        next.postStyle === 'straight_rod' &&
        next.postCrossSection === 'circular',
    )
    next.topDielPreset = sanitizeTopDielectricPreset(next.topDielPreset)
    next.topDielEr = Number(
      Math.max(1.0, Math.min(200.0, Number.isFinite(next.topDielEr) ? next.topDielEr : 9.8)).toFixed(4),
    )
    next.topDielTanD = Number(
      Math.max(0.0, Math.min(0.2, Number.isFinite(next.topDielTanD) ? next.topDielTanD : 0.0002)).toFixed(6),
    )
    const minDielWallClr = isMmWave ? 0.2 : 0.5
    const minRingWall = isMmWave ? 0.15 : 0.3
    const maxDielOd = Math.max(0.4, next.cavityWidthMm - 2.0 * minDielWallClr)
    if (next.topDielOdMm !== null && next.topDielOdMm !== undefined) {
      const rawOd = Number.isFinite(next.topDielOdMm) ? next.topDielOdMm : next.rodDiameterMm
      next.topDielOdMm = Number(Math.max(0.4, Math.min(maxDielOd, rawOd)).toFixed(3))
    } else {
      next.topDielOdMm = null
    }
    const effOd =
      next.topDielOdMm ?? Math.min(maxDielOd, Math.max(next.rodDiameterMm, minRingWall + 0.4))
    const maxDielId = Math.max(0.0, effOd - 2.0 * minRingWall)
    if (next.topDielIdMm !== null && next.topDielIdMm !== undefined) {
      const rawId = Number.isFinite(next.topDielIdMm) ? next.topDielIdMm : 0.0
      next.topDielIdMm = Number(Math.max(0.0, Math.min(maxDielId, rawId)).toFixed(3))
    } else {
      next.topDielIdMm = null
    }
    const actualTopGap = Math.max(0, next.cavityHeightMm - next.rodLengthMm)
    const maxDielT = Math.max(
      0.05,
      Math.floor((actualTopGap - minDielAir + 1e-9) * 1000) / 1000,
    )
    const rawT = Number.isFinite(next.topDielThicknessMm) ? next.topDielThicknessMm : 1.5
    next.topDielThicknessMm = next.topDielEnabled
      ? Number(Math.max(0.05, Math.min(maxDielT, rawT)).toFixed(3))
      : Number(Math.max(0.05, Math.min(100.0, rawT)).toFixed(3))
    next.topDielTargetAirGapMm = Number(
      Math.max(
        minDielAir,
        Math.min(20.0, Number.isFinite(next.topDielTargetAirGapMm) ? next.topDielTargetAirGapMm : isMmWave ? 0.2 : 0.5),
      ).toFixed(3),
    )

    // Clamp tuning screw depth using resolved effective top-dielectric bore & thickness
    const baseGap = Math.max(0.12, next.cavityHeightMm - next.rodLengthMm)
    const effTopDiel = next.topDielEnabled
      ? resolveEffectiveTopDielectricDims({
          cfg: next,
          cavityWidthMm: next.cavityWidthMm,
          cavityHeightMm: next.cavityHeightMm,
          rodDiameterMm: next.rodDiameterMm,
          rodLengthMm: next.rodLengthMm,
          tuningScrewDiameterMm: next.tuningScrewDiameterMm,
          tuningScrewDepthMm: Math.max(0, next.tuningScrewDepthMm),
        })
      : null
    const ceramicBlocksScrew = Boolean(
      effTopDiel &&
        effTopDiel.enabled &&
        effTopDiel.thicknessMm > 0 &&
        isTopDielectricScrewBlocked(effTopDiel.idMm, next.tuningScrewDiameterMm, isMmWave),
    )
    const rawMaxScrew =
      next.postStyle === 'hollow_post'
        ? baseGap + Math.max(0.0, next.hollowBoreDepthMm - 0.35)
        : ceramicBlocksScrew && effTopDiel
          ? Math.max(0.0, baseGap - effTopDiel.thicknessMm - (isMmWave ? 0.08 : 0.15))
          : Math.max(0.0, baseGap - (isMmWave ? 0.1 : 0.15))
    const maxScrew = Math.floor((Math.max(0.0, rawMaxScrew) + 1e-9) * dimScale) / dimScale
    if (next.tuningScrewDepthMm > maxScrew) next.tuningScrewDepthMm = maxScrew
    if (next.tuningScrewDepthMm < 0) next.tuningScrewDepthMm = 0
  }

  const candidateKeys = planarOnlyPatch
    ? patchKeys
    : (Object.keys(next) as (keyof CavityDesignConfig)[])
  const changedKeys = candidateKeys.filter((k) => !shallowFieldEqual(next[k], prev[k]))
  const destructiveChange =
    changedKeys.length > 0 && changedKeys.some((k) => !NON_DESTRUCTIVE_CAVITY_KEYS.has(k))
  return { next, changedKeys, destructiveChange }
}

export function buildResetCavityConfigFromSpec(
  prev: CavityDesignConfig,
  spec: Pick<FilterSpec, 'center_freq_mhz'>,
): CavityDesignConfig {
  const f0 = Math.max(spec.center_freq_mhz || 2400, 50)
  const rodLen = Number(((299_792.458 / f0) * (72 / 360)).toFixed(2))
  const cw = prev.cavityWidthMm || 24.0
  const rd = Number((cw / 3.59112).toFixed(2))
  const isMmW = cw < 5.0 || rodLen < 2.5
  const cavH = Number((rodLen + Math.max(isMmW ? 0.45 : 2.2, rodLen * 0.12)).toFixed(2))
  return {
    ...prev,
    postCrossSection: prev.postStyle === 't_shaped_sir' ? 'square' : prev.postCrossSection,
    crossSection:
      prev.channelMode === 'open_channel' && prev.crossCouplingStyle === 'interdigital_inline'
        ? 'square'
        : prev.crossSection,
    cavityWidthMm: cw,
    cavityHeightMm: cavH,
    rodDiameterMm: rd,
    rodLengthMm: rodLen,
    topHatDiameterMm: Number(Math.min(cw * 0.72, rd * 1.65).toFixed(2)),
    hollowBoreDiameterMm: Number(
      (isMmW ? Math.max(0.2, rd * 0.58) : Math.max(1.2, Math.min(rd - 0.6, rd * 0.62))).toFixed(2),
    ),
    hollowBoreDepthMm: Number(
      Math.max(isMmW ? 0.25 : 1.0, Math.min(rodLen - (isMmW ? 0.25 : 1.2), rodLen * 0.6)).toFixed(2),
    ),
    tuningScrewDepthMm: 0.0,
    tapHeightInMm: Number((rodLen * 0.32).toFixed(2)),
    tapHeightOutMm: Number((rodLen * 0.32).toFixed(2)),
    portHeightInMm: Number((cavH * 0.5).toFixed(2)),
    portHeightOutMm: Number((cavH * 0.5).toFixed(2)),
    irisCouplingScrewDepthMm: 0.0,
    irisScrewDepthsByPair: {},
    tuningScrewDiametersByCavity: {},
    irisScrewDiametersByPair: {},
    irisWidthsByPair: {},
    irisHeightsByPair: {},
    irisThicknessesByPair: {},
    crossProbePensByPair: {},
    topDielOdMm: null,
    topDielIdMm: null,
    topDielTargetAirGapMm: isMmW ? 0.2 : 0.5,
  }
}
