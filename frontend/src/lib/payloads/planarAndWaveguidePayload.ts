/**
 * Canonical geometry/export payload builder for Planar (Microstrip), SIW, and Waveguide Iris filters.
 *
 * Eliminates 6 duplicated hand-assembled request dicts across EmOptimizationPanel, ExportCenterModal,
 * PlanarSiwStudioCard, PlanarAutoAsmPanel, DimensionDiplexerPanel, and PlanarTrimRevisionCard.
 */

import type { CavityDesignConfig } from '../../store/useFilterStore'
import {
  type PlanarAsmConvergedState,
  computeMatrixSignature,
  computePlanarConfigSignature,
  matchesPlanarConverged,
  sanitizePlanarExportPayload,
} from '../requestEpoch'

export interface PlanarSpecInput {
  order: number
  center_freq_mhz: number
  bandwidth_mhz: number
  return_loss_db?: number
  filter_type?: 'bandpass' | 'lowpass'
  topology?: string
}

export function isPcbOrSiwFilterKind(filterKind: string): boolean {
  return filterKind === 'siw_cavity' || filterKind.startsWith('microstrip_')
}

export function buildCircularWaveguidePayload(
  spec: PlanarSpecInput,
  matrix: number[][] | null,
  config: CavityDesignConfig,
) {
  return {
    mode: 'circular',
    order: Math.max(2, Math.min(16, spec.order)),
    matrix: matrix?.length === spec.order + 2 ? matrix : null,
    center_freq_mhz: spec.center_freq_mhz,
    bandwidth_mhz: spec.bandwidth_mhz,
    material: config.material,
    dual_mode: config.circularDualMode === true,
  }
}

export function buildRectangularWaveguidePayload(
  spec: PlanarSpecInput,
  matrix: number[][] | null,
  config: CavityDesignConfig,
) {
  return {
    matrix,
    order: spec.order,
    center_freq_mhz: spec.center_freq_mhz,
    bandwidth_mhz: spec.bandwidth_mhz,
    material: config.material,
  }
}

export function buildSiwDimensionPayload(
  spec: PlanarSpecInput,
  matrix: number[][],
  config: CavityDesignConfig,
) {
  return {
    matrix,
    center_freq_mhz: spec.center_freq_mhz,
    bandwidth_mhz: spec.bandwidth_mhz,
    cavity_shape: config.siwCavityShape,
    substrate_preset: config.substratePreset,
    er: config.substrateEr,
    tan_d: config.substrateTanD,
    height_mm: config.substrateHeightMm,
    copper_thickness_mm: config.copperThicknessMm,
    roughness_rq_um: config.roughnessRqUm,
    z0_ohm: config.z0Ohm,
    via_diameter_mm: config.siwViaDiameterMm,
    via_pitch_mm: config.siwViaPitchMm,
    feed_type: config.siwFeedType,
    process_tier: config.pcbProcessTier,
    min_gap_mm: config.pcbMinGapMm,
  }
}

export function isPlanarLpfKind(filterKind: string): boolean {
  return (
    filterKind === 'microstrip_stepped_lpf' ||
    filterKind === 'microstrip_radial_stub' ||
    filterKind === 'microstrip_spiral_lc'
  )
}

/**
 * Resolve effective frequency parameters for planar/SIW/waveguide payloads.
 * For planar LPF kinds (`stepped_lpf`, `radial_stub`, `spiral_lc`) when Stage ① is in `lowpass` mode,
 * Stage ① stores cutoff `fc` in `spec.bandwidth_mhz` while leaving `spec.center_freq_mhz` untouched.
 */
export function resolveEffectivePlanarFreqs(
  spec: PlanarSpecInput,
  filterKind: string,
): { centerFreqMhz: number; bandwidthMhz: number } {
  if (isPlanarLpfKind(filterKind)) {
    const fc =
      spec.filter_type === 'lowpass'
        ? Math.max(10, spec.bandwidth_mhz || spec.center_freq_mhz || 2000)
        : Math.max(10, spec.center_freq_mhz || spec.bandwidth_mhz || 2000)
    return {
      centerFreqMhz: fc,
      bandwidthMhz: Math.max(10, fc * 0.2),
    }
  }
  return {
    centerFreqMhz: spec.center_freq_mhz,
    bandwidthMhz: spec.bandwidth_mhz,
  }
}

export interface PlanarBasePayloadOptions {
  cavityConfig: CavityDesignConfig
  spec: PlanarSpecInput
  refMatrix: number[][] | null
  filterKindOverride?: string
  fmt?: 'step' | 'dxf' | 'gerber' | 'gerber_zip' | 'svg'
  includeTopology?: boolean
  substrateErOverride?: number
  substrateHeightOverride?: number
}

export function buildPlanarOrWaveguideBasePayload(
  opts: PlanarBasePayloadOptions,
): Record<string, unknown> {
  const { cavityConfig: cfg, spec, refMatrix } = opts
  const filterKind = opts.filterKindOverride ?? cfg.filterKind
  const isLpfKind = isPlanarLpfKind(filterKind)
  const { centerFreqMhz, bandwidthMhz } = resolveEffectivePlanarFreqs(spec, filterKind)
  const order = isLpfKind
    ? Math.max(2, Math.min(16, spec.order))
    : refMatrix && refMatrix.length >= 3
      ? refMatrix.length - 2
      : spec.order

  const base: Record<string, unknown> = {
    filter_kind: filterKind,
    order,
    matrix: isLpfKind ? null : refMatrix,
    center_freq_mhz: centerFreqMhz,
    bandwidth_mhz: bandwidthMhz,
    return_loss_db: spec.return_loss_db ?? 20.0,
    substrate_preset: cfg.substratePreset,
    substrate_er: opts.substrateErOverride ?? cfg.substrateEr,
    substrate_tan_d: cfg.substrateTanD,
    substrate_height_mm: opts.substrateHeightOverride ?? cfg.substrateHeightMm,
    copper_thickness_mm: cfg.copperThicknessMm,
    roughness_rq_um: cfg.roughnessRqUm,
    z0_ohm: cfg.z0Ohm,
    shield_enabled: cfg.shieldEnabled,
    shield_air_height_mm: cfg.shieldAirHeightMm,
    process_tier: cfg.pcbProcessTier,
    feed_mode: cfg.microstripFeedMode ?? 'auto',
    min_gap_mm: cfg.pcbMinGapMm ?? 0.08,
    lpf_z_high_ohm: cfg.lpfZHighOhm ?? 110.0,
    lpf_z_low_ohm: cfg.lpfZLowOhm ?? 20.0,
    radial_angle_deg: cfg.radialAngleDeg ?? 60.0,
    radial_butterfly: cfg.radialButterfly ?? true,
    spiral_shape: cfg.spiralShape ?? 't_stub',
    stub_ind_z_ohm: cfg.stubIndZOhm ?? 75.0,
    stub_cap_z_ohm: cfg.stubCapZOhm ?? 28.0,
  }

  if (isLpfKind && Array.isArray(cfg.planarRejectionGoals) && cfg.planarRejectionGoals.length > 0) {
    base.rejection_goals = cfg.planarRejectionGoals.map((g) => ({
      freq_mhz: g.freqMhz,
      freq_end_mhz: g.freqEndMhz && g.freqEndMhz > g.freqMhz ? g.freqEndMhz : null,
      min_rejection_db: g.minRejectionDb,
    }))
  }

  if (opts.includeTopology && spec.topology) {
    base.topology = spec.topology
  }
  if (opts.fmt) {
    base.fmt = opts.fmt
  }

  if (filterKind === 'waveguide_iris') base.housing_material = cfg.material
  if (filterKind === 'siw_cavity') {
    base.siw_cavity_shape = cfg.siwCavityShape
    base.siw_feed_type = cfg.siwFeedType
    if (cfg.siwViaDiameterMm !== null) base.via_diameter_mm = cfg.siwViaDiameterMm
    if (cfg.siwViaPitchMm !== null) base.via_pitch_mm = cfg.siwViaPitchMm
    base.equivalent_wall_mode = cfg.siwEquivalentWallMode
  }

  return base
}

export interface PlanarExportPayloadOptions extends PlanarBasePayloadOptions {
  planarAsmConverged?: PlanarAsmConvergedState | null
  /** Explicit converged payload override (e.g. from an active PlanarAutoAsmPanel job). */
  explicitConvergedPayload?: Record<string, unknown> | null
}

/**
 * Normalize converged payload (including waveguide `band` -> `band_name`) and merge over base payload
 * with `matrix: null` when a matching converged Auto-ASM design is active.
 */
export function buildPlanarOrWaveguideExportPayload(
  opts: PlanarExportPayloadOptions,
): { payload: Record<string, unknown>; usedConverged: boolean } {
  const base = buildPlanarOrWaveguideBasePayload(opts)
  const filterKind = String(base.filter_kind)
  const order = Number(base.order)

  let convergedPayload: Record<string, unknown> | null = null
  if (opts.explicitConvergedPayload && Object.keys(opts.explicitConvergedPayload).length > 0) {
    convergedPayload = opts.explicitConvergedPayload
  } else if (
    opts.planarAsmConverged &&
    matchesPlanarConverged(opts.planarAsmConverged, {
      filterKind,
      order,
      centerFreqMhz: Number(base.center_freq_mhz),
      bandwidthMhz: Number(base.bandwidth_mhz),
      substratePreset: opts.cavityConfig.substratePreset,
      matrixSig: isPlanarLpfKind(filterKind) ? '' : computeMatrixSignature(opts.refMatrix),
      configSig: computePlanarConfigSignature(opts.cavityConfig, filterKind, {
        substrateEr: opts.substrateErOverride,
        substrateHeightMm: opts.substrateHeightOverride,
      }),
    })
  ) {
    convergedPayload = opts.planarAsmConverged.bestPayload
  }

  if (!convergedPayload) {
    return { payload: base, usedConverged: false }
  }

  const normalizedConv: Record<string, unknown> = { ...convergedPayload }
  if (
    filterKind === 'waveguide_iris' &&
    typeof normalizedConv.band === 'string' &&
    !normalizedConv.band_name
  ) {
    normalizedConv.band_name = normalizedConv.band
  }

  const merged: Record<string, unknown> = {
    ...base,
    ...normalizedConv,
    matrix: null,
  }
  if (opts.fmt) {
    merged.fmt = opts.fmt
  }
  return {
    payload: sanitizePlanarExportPayload(merged),
    usedConverged: true,
  }
}
