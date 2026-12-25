/**
 * Canonical frontend helper for Phase 1 coaxial top-end localized dielectric loading
 * (concentric ceramic ring seated on circular straight_rod post top).
 *
 * Keeps preset values, dimension recommendations, clamping invariants, and backend
 * snake_case serialization in exact parity with:
 *   - backend/app/core/coax_loading.py
 *   - bridge_em/coax_dielectric.py
 */

export type TopDielectricPreset =
  | 'alumina_996'
  | 'ptfe'
  | 'fused_quartz'
  | 'bzt_29'
  | 'zst_36'
  | 'custom'

export interface TopDielectricPresetInfo {
  id: TopDielectricPreset
  label: string
  shortLabel: string
  er: number
  tanD: number
}

export const TOP_DIELECTRIC_PRESETS: readonly TopDielectricPresetInfo[] = [
  {
    id: 'alumina_996',
    label: '99.6% 氧化铝陶瓷 (Al₂O₃)',
    shortLabel: '氧化铝 εr=9.8',
    er: 9.8,
    tanD: 0.0002,
  },
  {
    id: 'ptfe',
    label: 'PTFE / 特氟龙',
    shortLabel: 'PTFE εr=2.1',
    er: 2.1,
    tanD: 0.0002,
  },
  {
    id: 'fused_quartz',
    label: '熔融石英 (SiO₂)',
    shortLabel: '石英 εr=3.78',
    er: 3.78,
    tanD: 0.0001,
  },
  {
    id: 'bzt_29',
    label: 'BZT 微波陶瓷',
    shortLabel: 'BZT εr=29',
    er: 29.0,
    tanD: 0.00015,
  },
  {
    id: 'zst_36',
    label: 'ZST 微波陶瓷',
    shortLabel: 'ZST εr=36',
    er: 36.0,
    tanD: 0.0001,
  },
  {
    id: 'custom',
    label: '自定义介质参数',
    shortLabel: '自定义',
    er: 9.8,
    tanD: 0.0002,
  },
] as const

const VALID_TOP_DIEL_PRESETS = new Set<string>(TOP_DIELECTRIC_PRESETS.map((p) => p.id))

export function sanitizeTopDielectricPreset(raw: unknown): TopDielectricPreset {
  if (typeof raw === 'string' && VALID_TOP_DIEL_PRESETS.has(raw)) {
    return raw as TopDielectricPreset
  }
  return 'alumina_996'
}

/**
 * Minimum ceramic center-bore diameter (mm) for a tuning screw to pass safely through
 * the ring without radial collision — 100% parity with backend coax_loading.py &
 * bridge_em/coax_dielectric.py (radial clearance >= 0.15 mm standard / 0.08 mm mmWave,
 * i.e. diameter clearance >= +0.30 mm / +0.16 mm).
 */
export function minPassThroughBoreMm(screwDiaMm: number, isMmW: boolean): number {
  const minRadClr = isMmW ? 0.08 : 0.15
  return Number((Math.max(0, screwDiaMm) + 2.0 * minRadClr).toFixed(4))
}

/**
 * Returns true when a top ceramic ring is either a solid disk (id <= 0.05) or has a
 * center bore narrower than the backend's pass-through safety threshold.
 */
export function isTopDielectricScrewBlocked(
  effIdMm: number,
  screwDiaMm: number,
  isMmW: boolean,
): boolean {
  return effIdMm <= 0.05 || effIdMm < minPassThroughBoreMm(screwDiaMm, isMmW) - 1e-6
}

export function getTopDielectricPresetInfo(preset: TopDielectricPreset): TopDielectricPresetInfo {
  return TOP_DIELECTRIC_PRESETS.find((p) => p.id === preset) ?? TOP_DIELECTRIC_PRESETS[0]
}

export interface TopDielectricRingInput {
  topDielEnabled: boolean
  topDielPreset: TopDielectricPreset
  topDielEr: number
  topDielTanD: number
  topDielOdMm: number | null
  topDielIdMm: number | null
  topDielThicknessMm: number
}

export function recommendTopDielectricRingDims(params: {
  cavityWidthMm: number
  rodDiameterMm: number
  topGapMm: number
  tuningScrewDiameterMm?: number
  tuningScrewDepthMm?: number
}): { odMm: number; idMm: number; thicknessMm: number; targetAirGapMm: number } {
  const { cavityWidthMm, rodDiameterMm, topGapMm } = params
  const screwD = params.tuningScrewDiameterMm ?? 3.0
  const screwDepth = params.tuningScrewDepthMm ?? 0.0
  const isMmW = cavityWidthMm < 5.0
  const minWallClr = isMmW ? 0.25 : 0.6
  const minRingWall = isMmW ? 0.3 : 0.6
  const minAirGap = isMmW ? 0.12 : 0.35
  const screwClr = isMmW ? 0.2 : 0.6

  const maxOd = Math.max(rodDiameterMm * 0.8, cavityWidthMm - 2.0 * minWallClr)
  const odMm = Math.min(maxOd, Math.max(rodDiameterMm, minRingWall + 0.4))
  const hasScrew = screwDepth > 0.005 || screwD > 0.0
  const targetId = hasScrew
    ? Math.max(screwD + screwClr, 0.32 * rodDiameterMm)
    : 0.32 * rodDiameterMm
  const maxId = Math.max(0.0, odMm - 2.0 * minRingWall)
  const idMm = Math.max(0.0, Math.min(targetId, maxId))

  const safeGap = Math.max(minAirGap + 0.15, topGapMm)
  const maxT = Math.max(0.1, safeGap - minAirGap)
  const thicknessMm = Math.min(maxT, Math.max(isMmW ? 0.2 : 0.5, 0.6 * safeGap))
  const targetAirGapMm = isMmW ? 0.2 : 0.5

  return {
    odMm: Number(odMm.toFixed(3)),
    idMm: Number(idMm.toFixed(3)),
    thicknessMm: Number(thicknessMm.toFixed(3)),
    targetAirGapMm,
  }
}

export function resolveEffectiveTopDielectricDims(params: {
  cfg: TopDielectricRingInput
  cavityWidthMm: number
  cavityHeightMm: number
  rodDiameterMm: number
  rodLengthMm: number
  tuningScrewDiameterMm: number
  tuningScrewDepthMm: number
}): {
  enabled: boolean
  odMm: number
  idMm: number
  thicknessMm: number
  residualAirGapMm: number
  er: number
  tanD: number
} {
  const { cfg, cavityWidthMm, cavityHeightMm, rodDiameterMm, rodLengthMm } = params
  const topGapMm = Math.max(0.12, cavityHeightMm - rodLengthMm)
  if (!cfg.topDielEnabled) {
    return {
      enabled: false,
      odMm: 0,
      idMm: 0,
      thicknessMm: 0,
      residualAirGapMm: topGapMm,
      er: 1.0,
      tanD: 0.0,
    }
  }
  const rec = recommendTopDielectricRingDims({
    cavityWidthMm,
    rodDiameterMm,
    topGapMm,
    tuningScrewDiameterMm: params.tuningScrewDiameterMm,
    tuningScrewDepthMm: params.tuningScrewDepthMm,
  })
  const isMmW = cavityWidthMm < 5.0 || cavityHeightMm < 5.0
  const minWallClr = isMmW ? 0.2 : 0.5
  const minRingWall = isMmW ? 0.15 : 0.3
  const minAirGap = isMmW ? 0.08 : 0.12
  const maxOd = Math.max(0.4, cavityWidthMm - 2.0 * minWallClr)
  const odMm = Number(
    Math.max(0.4, Math.min(maxOd, cfg.topDielOdMm ?? rec.odMm)).toFixed(3),
  )
  const maxId = Math.max(0.0, odMm - 2.0 * minRingWall)
  const idMm = Number(
    Math.max(0.0, Math.min(maxId, cfg.topDielIdMm ?? rec.idMm)).toFixed(3),
  )
  const maxT = Math.max(0.05, topGapMm - minAirGap)
  const thicknessMm = Number(
    Math.max(0.05, Math.min(maxT, cfg.topDielThicknessMm || rec.thicknessMm)).toFixed(3),
  )
  return {
    enabled: true,
    odMm,
    idMm,
    thicknessMm,
    residualAirGapMm: Number(Math.max(minAirGap, topGapMm - thicknessMm).toFixed(3)),
    er: Number(Math.max(1.0, Math.min(200.0, cfg.topDielEr || 9.8)).toFixed(4)),
    tanD: Number(Math.max(0.0, Math.min(0.2, cfg.topDielTanD ?? 0.0002)).toFixed(6)),
  }
}

export function serializeTopDielectricPayload(
  cfg: TopDielectricRingInput & { postStyle?: string; postCrossSection?: string },
): {
  top_diel_enabled: boolean
  top_diel_preset: TopDielectricPreset
  top_diel_er: number
  top_diel_tan_d: number
  top_diel_od_mm: number | null
  top_diel_id_mm: number | null
  top_diel_thickness_mm: number
} {
  const compatible =
    (cfg.postStyle ?? 'straight_rod') === 'straight_rod' &&
    (cfg.postCrossSection ?? 'circular') === 'circular'
  const enabled = Boolean(cfg.topDielEnabled && compatible)
  return {
    top_diel_enabled: enabled,
    top_diel_preset: sanitizeTopDielectricPreset(cfg.topDielPreset),
    top_diel_er: Number(Math.max(1.0, Math.min(200.0, cfg.topDielEr || 9.8)).toFixed(4)),
    top_diel_tan_d: Number(Math.max(0.0, Math.min(0.2, cfg.topDielTanD ?? 0.0002)).toFixed(6)),
    top_diel_od_mm:
      enabled && typeof cfg.topDielOdMm === 'number' && Number.isFinite(cfg.topDielOdMm)
        ? Number(cfg.topDielOdMm.toFixed(3))
        : null,
    top_diel_id_mm:
      enabled && typeof cfg.topDielIdMm === 'number' && Number.isFinite(cfg.topDielIdMm)
        ? Number(cfg.topDielIdMm.toFixed(3))
        : null,
    top_diel_thickness_mm: Number(
      Math.max(0.05, Math.min(100.0, cfg.topDielThicknessMm || 1.5)).toFixed(3),
    ),
  }
}
