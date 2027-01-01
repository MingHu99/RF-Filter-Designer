/**
 * Pure .rfproj.json v2-v5 project schema validation and cached-result sanitization.
 * Zero Zustand dependency.
 */

import { sanitizeWave3FamilyData } from '../lib/wave3FamilyPersistence'
import type {
  CouplingMatrixResult,
  Diagnostics,
  DiplexerConfig,
  FilterSpec,
  FrequencyResponse,
  MonteCarloData,
  PlotMarker,
  PolynomialSummary,
  PowerHandlingData,
  ProjectCachedResults,
  ProjectFile,
  SnapshotCurve,
  SpecMaskRule,
  ThermalDriftData,
  TimeDomainData,
} from '../types/filter'
import {
  EMPTY_LIVE_TUNE_OVERRIDES,
  type EmLiveTuneOverrides,
  type TuningRoundSnapshot,
} from './cavityInvariants'

function isFiniteNumberArray(val: unknown): val is number[] {
  return Array.isArray(val) && val.every((x) => typeof x === 'number' && Number.isFinite(x))
}

function validateCachedResponse(raw: unknown): FrequencyResponse | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const r = raw as Record<string, unknown>
  const requiredArrays = [
    'freq_mhz',
    'omega_norm',
    's11_db',
    's21_db',
    's22_db',
    's11_re',
    's11_im',
    's21_re',
    's21_im',
    's11_phase_deg',
    's21_phase_deg',
    'group_delay_ns',
  ] as const
  if (!isFiniteNumberArray(r.freq_mhz) || r.freq_mhz.length < 2) return null
  const n = r.freq_mhz.length
  for (const key of requiredArrays) {
    const arr = r[key]
    if (!isFiniteNumberArray(arr) || arr.length !== n) return null
  }
  return raw as FrequencyResponse
}

function validateCachedMatrixResult(raw: unknown, order: number): CouplingMatrixResult | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const m = raw as Record<string, unknown>
  const dim = order + 2
  if (
    m.order !== order ||
    typeof m.topology !== 'string' ||
    m.topology.length === 0 ||
    !Array.isArray(m.node_labels) ||
    m.node_labels.length !== dim ||
    !m.node_labels.every((l) => typeof l === 'string' && l.length > 0) ||
    !Array.isArray(m.provenance) ||
    !m.provenance.every((p) => typeof p === 'string') ||
    !Array.isArray(m.matrix) ||
    m.matrix.length !== dim
  ) {
    return null
  }
  for (const row of m.matrix) {
    if (!isFiniteNumberArray(row) || row.length !== dim) return null
  }
  return raw as CouplingMatrixResult
}

function validateCachedUnitSim(raw: unknown): Record<string, unknown> | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const u = raw as Record<string, unknown>
  if (
    typeof u.f_res_mhz !== 'number' ||
    !Number.isFinite(u.f_res_mhz) ||
    typeof u.unloaded_q !== 'number' ||
    !Number.isFinite(u.unloaded_q) ||
    !isFiniteNumberArray(u.freq_mhz) ||
    !isFiniteNumberArray(u.s11_db) ||
    !isFiniteNumberArray(u.s21_db) ||
    u.freq_mhz.length < 2 ||
    u.s11_db.length !== u.freq_mhz.length ||
    u.s21_db.length !== u.freq_mhz.length
  ) {
    return null
  }
  return u
}

function validateCachedTapSweep(raw: unknown): Record<string, unknown> | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const t = raw as Record<string, unknown>
  if (
    !isFiniteNumberArray(t.sweep_values) ||
    !isFiniteNumberArray(t.qe_values) ||
    t.sweep_values.length < 2 ||
    t.qe_values.length !== t.sweep_values.length ||
    typeof t.recommended_in !== 'number' ||
    !Number.isFinite(t.recommended_in) ||
    typeof t.recommended_out !== 'number' ||
    !Number.isFinite(t.recommended_out)
  ) {
    return null
  }
  return t
}

function validateCachedSceneData(raw: unknown): Record<string, unknown> | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const sc = raw as Record<string, unknown>
  const bbox = sc.bounding_box_mm as Record<string, unknown> | undefined
  if (
    !Array.isArray(sc.parts) ||
    sc.parts.length === 0 ||
    !bbox ||
    typeof bbox !== 'object' ||
    !isFiniteNumberArray(bbox.min) ||
    bbox.min.length !== 3 ||
    !isFiniteNumberArray(bbox.max) ||
    bbox.max.length !== 3 ||
    !isFiniteNumberArray(bbox.size) ||
    bbox.size.length !== 3
  ) {
    return null
  }
  return sc
}

function validateCachedPolynomials(raw: unknown): PolynomialSummary | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const p = raw as Record<string, unknown>
  if (
    typeof p.prototype !== 'string' ||
    typeof p.eps !== 'number' ||
    !Number.isFinite(p.eps) ||
    typeof p.eps_r !== 'number' ||
    !Number.isFinite(p.eps_r) ||
    !Array.isArray(p.reflection_zeros) ||
    !Array.isArray(p.transmission_zeros) ||
    !Array.isArray(p.poles)
  ) {
    return null
  }
  return raw as PolynomialSummary
}

function validateCachedDiagnostics(raw: unknown): Diagnostics | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const d = raw as Record<string, unknown>
  if (
    typeof d.iterations !== 'number' ||
    !Number.isFinite(d.iterations) ||
    typeof d.residual !== 'number' ||
    !Number.isFinite(d.residual) ||
    typeof d.elapsed_ms !== 'number' ||
    !Number.isFinite(d.elapsed_ms) ||
    !Array.isArray(d.warnings)
  ) {
    return null
  }
  return raw as Diagnostics
}

function validateCachedTimeDomain(raw: unknown): TimeDomainData | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const td = raw as Record<string, unknown>
  if (
    !isFiniteNumberArray(td.time_ns) ||
    td.time_ns.length < 2 ||
    !isFiniteNumberArray(td.h11_db) ||
    !isFiniteNumberArray(td.h21_db) ||
    td.h11_db.length !== td.time_ns.length ||
    td.h21_db.length !== td.time_ns.length
  ) {
    return null
  }
  return raw as TimeDomainData
}

function validateCachedMonteCarlo(raw: unknown): MonteCarloData | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const mc = raw as Record<string, unknown>
  if (
    typeof mc.yield_pct !== 'number' ||
    !Number.isFinite(mc.yield_pct) ||
    !isFiniteNumberArray(mc.freq_mhz) ||
    mc.freq_mhz.length < 2 ||
    !isFiniteNumberArray(mc.s11_p50_db) ||
    !isFiniteNumberArray(mc.s21_p50_db) ||
    mc.s11_p50_db.length !== mc.freq_mhz.length ||
    mc.s21_p50_db.length !== mc.freq_mhz.length
  ) {
    return null
  }
  return raw as MonteCarloData
}

function validateCachedPowerHandling(raw: unknown): PowerHandlingData | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const ph = raw as Record<string, unknown>
  if (
    !isFiniteNumberArray(ph.freq_mhz) ||
    ph.freq_mhz.length < 2 ||
    !Array.isArray(ph.resonator_labels) ||
    !Array.isArray(ph.voltage_norm_curves) ||
    !isFiniteNumberArray(ph.peak_voltage_norm)
  ) {
    return null
  }
  return raw as PowerHandlingData
}

function validateCachedCalibration(raw: unknown): Record<string, unknown> | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const cal = raw as Record<string, unknown>
  const hasCurve = (v: unknown) => {
    if (!v || typeof v !== 'object' || Array.isArray(v)) return false
    const c = v as Record<string, unknown>
    return isFiniteNumberArray(c.dims) && isFiniteNumberArray(c.params) && c.dims.length >= 2 && c.params.length === c.dims.length
  }
  const initDims = cal.initial_dimensions
  const validInitDims =
    Boolean(initDims) &&
    typeof initDims === 'object' &&
    !Array.isArray(initDims) &&
    isFiniteNumberArray((initDims as Record<string, unknown>).resonator_lengths_mm) &&
    isFiniteNumberArray((initDims as Record<string, unknown>).coupling_dims_mm) &&
    isFiniteNumberArray((initDims as Record<string, unknown>).port_dims_mm) &&
    ((initDims as Record<string, unknown>).port_dims_mm as number[]).length === 2
  if (
    !hasCurve(cal.single_cavity_curve) ||
    !hasCurve(cal.port_qe_curve) ||
    !hasCurve(cal.coupling_k_curve) ||
    typeof cal.estimated_qu !== 'number' ||
    !Number.isFinite(cal.estimated_qu) ||
    !validInitDims
  ) {
    return null
  }
  return cal
}

function validateCachedSpaceMapping(raw: unknown): Record<string, unknown> | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const sm = raw as Record<string, unknown>
  if (
    !isFiniteNumberArray(sm.freq_mhz) ||
    sm.freq_mhz.length < 2 ||
    !Array.isArray(sm.history) ||
    sm.history.length === 0 ||
    !sm.final_design ||
    typeof sm.final_design !== 'object' ||
    typeof sm.final_rl_db !== 'number' ||
    !Number.isFinite(sm.final_rl_db)
  ) {
    return null
  }
  return sm
}

export function sanitizeCachedResults(raw: unknown, order: number): ProjectCachedResults | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined
  const c = raw as Record<string, unknown>
  const readOriginSig = (key: string): string | null | undefined => {
    if (!Object.prototype.hasOwnProperty.call(c, key)) return undefined
    const val = c[key]
    return typeof val === 'string' && val.length > 0 ? val : null
  }
  const validatedResp = validateCachedResponse(c.response)
  const validatedGolden = validateCachedMatrixResult(c.golden_result, order)
  const validatedBase = validateCachedMatrixResult(c.synthesized_baseline, order)
  const tdRaw =
    c.thermal_drift && typeof c.thermal_drift === 'object' && !Array.isArray(c.thermal_drift)
      ? (c.thermal_drift as Record<string, unknown>)
      : null
  return {
    synthesized_baseline: validatedBase,
    golden_result: validatedGolden,
    polynomials: validateCachedPolynomials(c.polynomials),
    response: validatedResp,
    diagnostics: validateCachedDiagnostics(c.diagnostics),
    time_domain: validateCachedTimeDomain(c.time_domain),
    monte_carlo: validateCachedMonteCarlo(c.monte_carlo),
    power_handling: validateCachedPowerHandling(c.power_handling),
    thermal_drift:
      tdRaw &&
      typeof tdRaw.freq_shift_mhz === 'number' &&
      Number.isFinite(tdRaw.freq_shift_mhz) &&
      validateCachedResponse(tdRaw.nominal) &&
      validateCachedResponse(tdRaw.shifted)
        ? (c.thermal_drift as ThermalDriftData)
        : null,
    em_unit_sim: validateCachedUnitSim(c.em_unit_sim),
    em_tap_sweep: validateCachedTapSweep(c.em_tap_sweep),
    em_calibration: validateCachedCalibration(c.em_calibration),
    em_space_mapping: validateCachedSpaceMapping(c.em_space_mapping),
    em_space_mapping_origin_sig: readOriginSig('em_space_mapping_origin_sig'),
    coax_auto_asm_summary:
      c.coax_auto_asm_summary &&
      typeof c.coax_auto_asm_summary === 'object' &&
      !Array.isArray(c.coax_auto_asm_summary) &&
      typeof (c.coax_auto_asm_summary as Record<string, unknown>).jobId === 'string'
        ? (c.coax_auto_asm_summary as Record<string, unknown>)
        : null,
    planar_asm_converged: (() => {
      const raw = c.planar_asm_converged
      if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
      const rec = raw as Record<string, unknown>
      const fk = typeof rec.filterKind === 'string' ? rec.filterKind : typeof rec.filter_kind === 'string' ? rec.filter_kind : null
      const ord =
        typeof rec.order === 'number' && Number.isFinite(rec.order)
          ? rec.order
          : rec.best_payload && typeof (rec.best_payload as Record<string, unknown>).order === 'number'
            ? Number((rec.best_payload as Record<string, unknown>).order)
            : null
      if (!fk || ord === null) return null
      if (typeof rec.filterKind === 'string' && typeof rec.order === 'number') {
        return rec
      }
      // Upgrade legacy snake_case workspace_sync records cleanly
      return {
        filterKind: fk,
        order: ord,
        centerFreqMhz: Number(rec.centerFreqMhz ?? rec.center_freq_mhz ?? 0),
        bandwidthMhz: Number(rec.bandwidthMhz ?? rec.bandwidth_mhz ?? 0),
        substratePreset: String(rec.substratePreset ?? rec.substrate_preset ?? ''),
        matrixSig: String(rec.matrixSig ?? ''),
        jobId: String(rec.jobId ?? rec.job_id ?? ''),
        status: String(rec.status ?? (rec.converged ? 'converged' : 'completed')),
        bestRlDb: typeof rec.bestRlDb === 'number' ? rec.bestRlDb : typeof rec.best_rl_db === 'number' ? rec.best_rl_db : null,
        bestIlDb: typeof rec.bestIlDb === 'number' ? rec.bestIlDb : typeof rec.best_il_db === 'number' ? rec.best_il_db : null,
        bestVarsMm: (rec.bestVarsMm ?? rec.best_vars_mm ?? {}) as Record<string, number>,
        bestPayload: (rec.bestPayload ?? rec.best_payload ?? {}) as Record<string, unknown>,
        updatedAt: typeof rec.updatedAt === 'number' ? rec.updatedAt : Date.now(),
      }
    })(),
    planar_asm_converged_origin_sig: readOriginSig('planar_asm_converged_origin_sig'),
    em_live_tune_overrides_origin_sig: readOriginSig('em_live_tune_overrides_origin_sig'),
    em_scene_data: validateCachedSceneData(c.em_scene_data),
    em_cnc_tol:
      c.em_cnc_tol && typeof c.em_cnc_tol === 'object' && !Array.isArray(c.em_cnc_tol)
        ? (c.em_cnc_tol as Record<string, unknown>)
        : null,
    wave3_family_data: sanitizeWave3FamilyData(c.wave3_family_data),
    cat_session:
      c.cat_session && typeof c.cat_session === 'object' && !Array.isArray(c.cat_session)
        ? (c.cat_session as Record<string, unknown>)
        : null,
    cat_session_origin_sig: readOriginSig('cat_session_origin_sig'),
    cme_s2p_text: typeof c.cme_s2p_text === 'string' ? c.cme_s2p_text : null,
    cme_source_label: typeof c.cme_source_label === 'string' ? c.cme_source_label : null,
    cme_result:
      c.cme_result && typeof c.cme_result === 'object' && !Array.isArray(c.cme_result)
        ? (c.cme_result as Record<string, unknown>)
        : null,
    cme_result_origin_sig: readOriginSig('cme_result_origin_sig'),
    cme_applied_indices: Array.isArray(c.cme_applied_indices)
      ? c.cme_applied_indices.filter((n): n is number => typeof n === 'number' && Number.isInteger(n))
      : null,
    cme_recommended_depths:
      c.cme_recommended_depths &&
      typeof c.cme_recommended_depths === 'object' &&
      !Array.isArray(c.cme_recommended_depths)
        ? Object.fromEntries(
            Object.entries(c.cme_recommended_depths as Record<string, unknown>).filter(
              ([, v]) => typeof v === 'number' && Number.isFinite(v),
            ) as Array<[string, number]>,
          )
        : null,
  }
}

export const CURRENT_GEOMETRY_BUILDER_VERSION = 5

export function sanitizePairNumberMap(raw: unknown): Record<string, number> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const out: Record<string, number> = {}
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof v === 'number' && Number.isFinite(v) && v > 0) {
      out[k] = v
    }
  }
  return out
}

export function sanitizeNonNegativePairNumberMap(raw: unknown): Record<string, number> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const out: Record<string, number> = {}
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof v === 'number' && Number.isFinite(v) && v >= 0) {
      out[k] = v
    }
  }
  return out
}

export function validateLiveTuneOverrides(raw: unknown, order: number): EmLiveTuneOverrides {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { ...EMPTY_LIVE_TUNE_OVERRIDES }
  }
  const o = raw as Record<string, unknown>
  const nIris = Math.max(0, order - 1)
  const perScrewDepths =
    isFiniteNumberArray(o.perScrewDepths) && o.perScrewDepths.length === order
      ? [...o.perScrewDepths]
      : null
  const perRodLengths =
    isFiniteNumberArray(o.perRodLengths) && o.perRodLengths.length === order
      ? [...o.perRodLengths]
      : null
  const perIrisWidths =
    isFiniteNumberArray(o.perIrisWidths) && o.perIrisWidths.length === nIris
      ? [...o.perIrisWidths]
      : null
  const perIrisHeights =
    isFiniteNumberArray(o.perIrisHeights) && o.perIrisHeights.length === nIris
      ? [...o.perIrisHeights]
      : null
  const perIrisThicknesses =
    isFiniteNumberArray(o.perIrisThicknesses) && o.perIrisThicknesses.length === nIris
      ? [...o.perIrisThicknesses]
      : null
  const perIrisScrewDepths =
    isFiniteNumberArray(o.perIrisScrewDepths) && o.perIrisScrewDepths.length === nIris
      ? o.perIrisScrewDepths.map((x) => Math.max(0, x))
      : null
  const overrideTapHeights: [number, number] | null =
    isFiniteNumberArray(o.overrideTapHeights) && o.overrideTapHeights.length === 2
      ? [o.overrideTapHeights[0], o.overrideTapHeights[1]]
      : null
  let perCrossPens: Record<string, number> | null = null
  if (o.perCrossPens && typeof o.perCrossPens === 'object' && !Array.isArray(o.perCrossPens)) {
    const cleaned = sanitizePairNumberMap(o.perCrossPens)
    if (Object.keys(cleaned).length > 0) perCrossPens = cleaned
  }
  let perCrossWidths: Record<string, number> | null = null
  if (o.perCrossWidths && typeof o.perCrossWidths === 'object' && !Array.isArray(o.perCrossWidths)) {
    const cleaned = sanitizePairNumberMap(o.perCrossWidths)
    if (Object.keys(cleaned).length > 0) perCrossWidths = cleaned
  }
  return {
    perScrewDepths,
    perRodLengths,
    perIrisWidths,
    perIrisHeights,
    perIrisThicknesses,
    perIrisScrewDepths,
    overrideTapHeights,
    perCrossPens,
    perCrossWidths,
  }
}

export function trimTimelineWithPins(items: TuningRoundSnapshot[], maxEntries = 24): TuningRoundSnapshot[] {
  if (items.length <= maxEntries) return items
  const firstId = items[0]?.id ?? null
  let bestRlId: string | null = null
  let bestRlVal = -Infinity
  for (const it of items) {
    if (typeof it.rlDb === 'number' && Number.isFinite(it.rlDb) && it.rlDb > bestRlVal) {
      bestRlVal = it.rlDb
      bestRlId = it.id
    }
  }
  const mustKeep = new Set<string>()
  if (firstId) mustKeep.add(firstId)
  if (bestRlId) mustKeep.add(bestRlId)
  const manualOrPinned = items.filter(
    (it) => !mustKeep.has(it.id) && (it.source === 'manual' || Boolean(it.pinned)),
  )
  const availForManual = Math.max(0, maxEntries - mustKeep.size)
  if (availForManual > 0) {
    for (const mp of manualOrPinned.slice(-availForManual)) {
      mustKeep.add(mp.id)
    }
  }
  const restSlots = Math.max(0, maxEntries - mustKeep.size)
  if (restSlots > 0) {
    const regular = items.filter((it) => !mustKeep.has(it.id))
    for (const reg of regular.slice(-restSlots)) {
      mustKeep.add(reg.id)
    }
  }
  return items.filter((it) => mustKeep.has(it.id))
}

export function validateTuningTimeline(raw: unknown, order: number): TuningRoundSnapshot[] {
  if (!Array.isArray(raw)) return []
  const validSources = new Set(['asm', 'manual', 'cme', 'hfss'])
  const nIris = Math.max(0, order - 1)
  const out: TuningRoundSnapshot[] = []
  for (const item of raw) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue
    const r = item as Record<string, unknown>
    if (
      typeof r.id !== 'string' ||
      !r.id ||
      typeof r.label !== 'string' ||
      typeof r.source !== 'string' ||
      !validSources.has(r.source) ||
      typeof r.round !== 'number' ||
      !Number.isFinite(r.round) ||
      typeof r.ts !== 'number' ||
      !Number.isFinite(r.ts) ||
      !isFiniteNumberArray(r.screwDepths) ||
      r.screwDepths.length !== order
    ) {
      continue
    }
    const rodLengths =
      isFiniteNumberArray(r.rodLengths) && r.rodLengths.length === order ? [...r.rodLengths] : null
    const irisWidths =
      r.irisWidths === undefined
        ? undefined
        : isFiniteNumberArray(r.irisWidths) && r.irisWidths.length === nIris
          ? [...r.irisWidths]
          : null
    const irisHeights =
      r.irisHeights === undefined
        ? undefined
        : isFiniteNumberArray(r.irisHeights) && r.irisHeights.length === nIris
          ? [...r.irisHeights]
          : null
    const irisThicknesses =
      r.irisThicknesses === undefined
        ? undefined
        : isFiniteNumberArray(r.irisThicknesses) && r.irisThicknesses.length === nIris
          ? [...r.irisThicknesses]
          : null
    const irisScrewDepths =
      r.irisScrewDepths === undefined
        ? undefined
        : isFiniteNumberArray(r.irisScrewDepths) && r.irisScrewDepths.length === nIris
          ? r.irisScrewDepths.map((x) => Math.max(0, x))
          : null
    const tapHeights: [number, number] | null | undefined =
      r.tapHeights === undefined
        ? undefined
        : isFiniteNumberArray(r.tapHeights) && r.tapHeights.length === 2
          ? [r.tapHeights[0], r.tapHeights[1]]
          : null
    let crossPens: Record<string, number> | null | undefined = undefined
    if (r.crossPens === null) {
      crossPens = null
    } else if (r.crossPens && typeof r.crossPens === 'object' && !Array.isArray(r.crossPens)) {
      const cleaned = sanitizePairNumberMap(r.crossPens)
      crossPens = Object.keys(cleaned).length > 0 ? cleaned : null
    }
    let crossWidths: Record<string, number> | null | undefined = undefined
    if (r.crossWidths === null) {
      crossWidths = null
    } else if (r.crossWidths && typeof r.crossWidths === 'object' && !Array.isArray(r.crossWidths)) {
      const cleaned = sanitizePairNumberMap(r.crossWidths)
      crossWidths = Object.keys(cleaned).length > 0 ? cleaned : null
    }
    const roundInt = Math.trunc(r.round)
    out.push({
      id: r.id,
      round: roundInt,
      label: r.label,
      source: r.source as TuningRoundSnapshot['source'],
      ts: r.ts,
      screwDepths: [...r.screwDepths],
      rodLengths,
      ...(irisWidths !== undefined ? { irisWidths } : {}),
      ...(irisHeights !== undefined ? { irisHeights } : {}),
      ...(irisThicknesses !== undefined ? { irisThicknesses } : {}),
      ...(irisScrewDepths !== undefined ? { irisScrewDepths } : {}),
      ...(tapHeights !== undefined ? { tapHeights } : {}),
      ...(crossPens !== undefined ? { crossPens } : {}),
      ...(crossWidths !== undefined ? { crossWidths } : {}),
      rlDb: typeof r.rlDb === 'number' && Number.isFinite(r.rlDb) ? r.rlDb : null,
      maxDetuningMhz:
        typeof r.maxDetuningMhz === 'number' && Number.isFinite(r.maxDetuningMhz)
          ? r.maxDetuningMhz
          : null,
      converged: typeof r.converged === 'boolean' ? r.converged : undefined,
      pinned:
        typeof r.pinned === 'boolean'
          ? r.pinned
          : roundInt === 0 || out.length === 0 || r.source === 'manual',
    })
  }
  return trimTimelineWithPins(out, 24)
}

type ValidatedProjectFileV5 = Omit<ProjectFile, 'em_live_tune_overrides' | 'tuning_timeline'> & {
  em_live_tune_overrides?: EmLiveTuneOverrides
  tuning_timeline?: TuningRoundSnapshot[]
}

export function validateProjectFile(raw: unknown): ValidatedProjectFileV5 {
  if (!raw || typeof raw !== 'object') {
    throw new Error('无效的工程文件：根节点必须为 JSON 对象')
  }
  const rawObj = raw as Record<string, unknown>
  const nestedStruct =
    rawObj.structure && typeof rawObj.structure === 'object' && !Array.isArray(rawObj.structure)
      ? (rawObj.structure as Record<string, unknown>)
      : {}
  const obj: Record<string, unknown> = {
    ...nestedStruct,
    ...rawObj,
    cached_results: rawObj.cached_results ?? rawObj.data,
  }
  if (
    obj.schema_version !== 2 &&
    obj.schema_version !== 3 &&
    obj.schema_version !== 4 &&
    obj.schema_version !== 5
  ) {
    throw new Error(`不支持的工程文件版本：${String(obj.schema_version)}（期望 schema_version=2、3、4 或 5）`)
  }
  if (!obj.spec || typeof obj.spec !== 'object') {
    throw new Error('工程文件缺少 spec 字段')
  }
  const sp = obj.spec as Record<string, unknown>
  const order = Number(sp.order)
  if (!Number.isInteger(order) || order < 1 || order > 20) {
    throw new Error(`无效的滤波器阶数 order=${String(sp.order)}`)
  }
  if (sp.filter_type !== 'bandpass' && sp.filter_type !== 'lowpass') {
    throw new Error(`不支持的 filter_type=${String(sp.filter_type)}`)
  }
  for (const field of ['return_loss_db', 'center_freq_mhz', 'bandwidth_mhz'] as const) {
    const val = Number(sp[field])
    if (!Number.isFinite(val) || val <= 0) {
      throw new Error(`无效的正数指标 ${field}=${String(sp[field])}`)
    }
  }
  if (!Array.isArray(sp.transmission_zeros)) {
    throw new Error('transmission_zeros 必须为数组')
  }
  for (const z of sp.transmission_zeros) {
    if (
      !z ||
      typeof z !== 'object' ||
      !Number.isFinite(Number((z as Record<string, unknown>).real)) ||
      !Number.isFinite(Number((z as Record<string, unknown>).imag))
    ) {
      throw new Error('transmission_zeros 包含非法的非有限数值')
    }
  }

  const cavObj =
    obj.cavity_config && typeof obj.cavity_config === 'object' && !Array.isArray(obj.cavity_config)
      ? (obj.cavity_config as Record<string, unknown>)
      : null
  const cavFilterKind = typeof cavObj?.filterKind === 'string' ? cavObj.filterKind : ''
  const isMatrixlessLpfProject =
    cavFilterKind === 'microstrip_stepped_lpf' ||
    cavFilterKind === 'microstrip_radial_stub' ||
    cavFilterKind === 'microstrip_spiral_lc'

  let validatedMatrix: number[][] | null = null
  if (obj.active_matrix !== null && obj.active_matrix !== undefined) {
    if (!Array.isArray(obj.active_matrix) || obj.active_matrix.length !== order + 2) {
      if (!isMatrixlessLpfProject) {
        throw new Error(`active_matrix 维度与阶数不匹配（期望 ${order + 2}×${order + 2}）`)
      }
    } else {
      const mat: number[][] = []
      for (const row of obj.active_matrix) {
        if (!Array.isArray(row) || row.length !== order + 2) {
          throw new Error('active_matrix 必须为方阵')
        }
        const nums = row.map((v) => Number(v))
        if (nums.some((v) => !Number.isFinite(v))) {
          throw new Error('active_matrix 包含 NaN 或 Inf')
        }
        mat.push(nums)
      }
      for (let i = 0; i < order + 2; i++) {
        for (let j = i + 1; j < order + 2; j++) {
          if (Math.abs(mat[i][j] - mat[j][i]) > 1e-5) {
            throw new Error('active_matrix 不满足对称性')
          }
        }
      }
      validatedMatrix = mat
    }
  }

  const masks: SpecMaskRule[] = []
  if (obj.masks !== undefined) {
    if (!Array.isArray(obj.masks)) throw new Error('masks 必须为数组')
    for (const m of obj.masks) {
      const mr = m as Record<string, unknown>
      const f1 = Number(mr?.f_start_mhz)
      const f2 = Number(mr?.f_stop_mhz)
      const lim = Number(mr?.limit_db)
      if (
        (mr?.parameter !== 's11' && mr?.parameter !== 's21') ||
        (mr?.comparator !== 'le' && mr?.comparator !== 'ge') ||
        !Number.isFinite(f1) ||
        !Number.isFinite(f2) ||
        f2 <= f1 ||
        !Number.isFinite(lim)
      ) {
        throw new Error('masks 中存在非法模板区间或限值')
      }
      masks.push({
        id: typeof mr.id === 'string' && mr.id ? mr.id : `mask-${masks.length}`,
        parameter: mr.parameter,
        f_start_mhz: f1,
        f_stop_mhz: f2,
        limit_db: lim,
        comparator: mr.comparator,
      })
    }
  }

  const snapshots: SnapshotCurve[] = []
  if (obj.snapshots !== undefined) {
    if (!Array.isArray(obj.snapshots)) throw new Error('snapshots 必须为数组')
    for (const sn of obj.snapshots) {
      const s = sn as Record<string, unknown>
      if (
        typeof s?.id !== 'string' ||
        typeof s?.label !== 'string' ||
        !isFiniteNumberArray(s?.freq_mhz) ||
        !isFiniteNumberArray(s?.s11_db) ||
        !isFiniteNumberArray(s?.s21_db) ||
        !isFiniteNumberArray(s?.group_delay_ns) ||
        s.freq_mhz.length === 0 ||
        s.s11_db.length !== s.freq_mhz.length ||
        s.s21_db.length !== s.freq_mhz.length ||
        s.group_delay_ns.length !== s.freq_mhz.length
      ) {
        throw new Error('snapshots 中存在损坏或长度不一致的快照记录')
      }
      snapshots.push(sn as SnapshotCurve)
    }
  }

  const plotMarkers: PlotMarker[] = []
  if (Array.isArray(obj.plot_markers)) {
    for (const rawMk of obj.plot_markers) {
      const mk = rawMk as Record<string, unknown>
      const id = Number(mk?.id)
      const f = Number(mk?.freqMhz)
      if (Number.isFinite(id) && Number.isFinite(f) && f >= 0) {
        plotMarkers.push({ id: Math.trunc(id), freqMhz: f })
      }
    }
  }

  const spanFactor =
    typeof obj.span_factor === 'number' && Number.isFinite(obj.span_factor) && obj.span_factor > 0
      ? obj.span_factor
      : undefined
  const numPoints =
    typeof obj.num_points === 'number' && Number.isInteger(obj.num_points) && obj.num_points >= 41
      ? obj.num_points
      : undefined
  const emStep =
    obj.em_wizard_step === 1 ||
    obj.em_wizard_step === 2 ||
    obj.em_wizard_step === 3 ||
    obj.em_wizard_step === 4 ||
    obj.em_wizard_step === 5
      ? obj.em_wizard_step
      : undefined

  const validatedTimeline = validateTuningTimeline(obj.tuning_timeline, order)
  const rawActiveTl = typeof obj.active_timeline_id === 'string' ? obj.active_timeline_id : null
  const activeTimelineId =
    rawActiveTl && validatedTimeline.some((t) => t.id === rawActiveTl) ? rawActiveTl : null

  // Migrate deprecated non-physical mathematical topologies ('transversal', 'arrow') to 'folded'
  const rawTopo = typeof sp.topology === 'string' ? sp.topology : 'folded'
  const normalizedTopology: FilterSpec['topology'] =
    rawTopo === 'folded' ||
    rawTopo === 'inline' ||
    rawTopo === 'ct' ||
    rawTopo === 'cq' ||
    rawTopo === 'box' ||
    rawTopo === 'extended_box' ||
    rawTopo === 'cul_de_sac' ||
    rawTopo === 'custom'
      ? rawTopo
      : 'folded'
  const normalizedSpec: FilterSpec = {
    ...(obj.spec as FilterSpec),
    topology: normalizedTopology,
  }

  return {
    schema_version:
      obj.schema_version === 4 || obj.schema_version === 5
        ? 4
        : obj.schema_version === 3
          ? 3
          : 2,
    geometry_builder_version:
      typeof obj.geometry_builder_version === 'number' &&
      Number.isInteger(obj.geometry_builder_version) &&
      obj.geometry_builder_version >= 1
        ? obj.geometry_builder_version
        : undefined,
    saved_at: typeof obj.saved_at === 'string' ? obj.saved_at : new Date().toISOString(),
    spec: normalizedSpec,
    span_factor: spanFactor,
    num_points: numPoints,
    active_matrix: validatedMatrix,
    synthesis_stale: obj.synthesis_stale === true,
    masks,
    snapshots,
    cavity_config:
      obj.cavity_config && typeof obj.cavity_config === 'object' && !Array.isArray(obj.cavity_config)
        ? (obj.cavity_config as Record<string, unknown>)
        : undefined,
    topology_node_positions:
      obj.topology_node_positions &&
      typeof obj.topology_node_positions === 'object' &&
      !Array.isArray(obj.topology_node_positions)
        ? (obj.topology_node_positions as Record<string, Record<string, { x: number; y: number }>>)
        : undefined,
    active_stage:
      obj.active_stage === 'synth' ||
      obj.active_stage === 'analysis' ||
      obj.active_stage === 'em' ||
      obj.active_stage === 'hfss' ||
      obj.active_stage === 'debug'
        ? obj.active_stage
        : undefined,
    active_tab: typeof obj.active_tab === 'string' ? obj.active_tab : undefined,
    reliability_sub_mode:
      obj.reliability_sub_mode === 'tdr' ||
      obj.reliability_sub_mode === 'mc' ||
      obj.reliability_sub_mode === 'sensitivity' ||
      obj.reliability_sub_mode === 'spurious' ||
      obj.reliability_sub_mode === 'power' ||
      obj.reliability_sub_mode === 'thermal'
        ? obj.reliability_sub_mode
        : undefined,
    predistort_qu:
      typeof obj.predistort_qu === 'number' &&
      Number.isFinite(obj.predistort_qu) &&
      obj.predistort_qu > 50
        ? obj.predistort_qu
        : null,
    em_wizard_step: emStep,
    em_target_rl:
      typeof obj.em_target_rl === 'number' && Number.isFinite(obj.em_target_rl)
        ? obj.em_target_rl
        : undefined,
    em_max_iters:
      typeof obj.em_max_iters === 'number' && Number.isInteger(obj.em_max_iters)
        ? obj.em_max_iters
        : undefined,
    em_live_tune_overrides: validateLiveTuneOverrides(obj.em_live_tune_overrides, order),
    sym_tune_lock: typeof obj.sym_tune_lock === 'boolean' ? obj.sym_tune_lock : undefined,
    hfss_half_symmetry:
      typeof obj.hfss_half_symmetry === 'boolean' ? obj.hfss_half_symmetry : undefined,
    tuning_timeline: validatedTimeline.length > 0 ? validatedTimeline : undefined,
    active_timeline_id: activeTimelineId,
    plot_markers: plotMarkers.length > 0 ? plotMarkers : undefined,
    diplexer_config: (() => {
      const rawDip = obj.diplexer_config
      if (!rawDip || typeof rawDip !== 'object' || Array.isArray(rawDip)) return undefined
      const d = rawDip as Record<string, unknown>
      const ch1F0Mhz = Number(d.ch1F0Mhz)
      const ch1BwMhz = Number(d.ch1BwMhz)
      const ch2F0Mhz = Number(d.ch2F0Mhz)
      const ch2BwMhz = Number(d.ch2BwMhz)
      const ord = Number(d.order)
      if (
        !Number.isFinite(ch1F0Mhz) ||
        !Number.isFinite(ch1BwMhz) ||
        !Number.isFinite(ch2F0Mhz) ||
        !Number.isFinite(ch2BwMhz) ||
        !Number.isInteger(ord)
      ) {
        return undefined
      }
      return {
        ch1F0Mhz: Math.max(1, Math.min(300_000, ch1F0Mhz)),
        ch1BwMhz: Math.max(0.1, Math.min(100_000, ch1BwMhz)),
        ch2F0Mhz: Math.max(1, Math.min(300_000, ch2F0Mhz)),
        ch2BwMhz: Math.max(0.1, Math.min(100_000, ch2BwMhz)),
        order: Math.max(2, Math.min(16, ord)),
        optJunction: typeof d.optJunction === 'boolean' ? d.optJunction : true,
      } satisfies DiplexerConfig
    })(),
    cached_results: sanitizeCachedResults(obj.cached_results ?? obj.data, order),
    project_id: typeof obj.project_id === 'string' ? obj.project_id : undefined,
  }
}
