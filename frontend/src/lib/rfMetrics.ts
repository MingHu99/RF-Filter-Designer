/**
 * Shared RF live telemetry metrics, geometric frequency mapping, spec-mask
 * evaluator, and coupling-matrix helpers. Pure TypeScript (zero React/IO).
 */

import type {
  FilterSpec,
  FrequencyResponse,
  PolynomialSummary,
  SpecMaskRule,
} from '../types/filter'

export type OverallMaskStatus = 'fail' | 'uncovered' | 'partial' | 'pass'

export interface MaskItemEval {
  id: string
  status: 'pass' | 'fail' | 'partial' | 'uncovered'
  /** Positive means headroom above requirement; negative means violation depth (dB). */
  marginDb: number | null
  coveredPoints: number
  worstFreqMhz: number | null
}

export interface MaskEvalSummary {
  overall: OverallMaskStatus
  allPassed: boolean
  anyUncovered: boolean
  anyPartial?: boolean
  passCount: number
  failCount: number
  partialCount?: number
  totalCount: number
  worstMarginDb: number | null
  perMask: Record<string, MaskItemEval>
}

export interface LiveKpiMetrics {
  /** Minimum passband return loss in dB (positive number, e.g. 20.0 dB). */
  passbandRlDb: number | null
  /** Insertion loss at center frequency (or DC for lowpass) in dB (positive number). */
  ilAtF0Db: number | null
  /** Finite j-axis transmission zeros mapped to physical MHz. */
  physicalTzMhz: number[]
  /** Live evaluation of all configured spec masks. */
  maskEval: MaskEvalSummary | null
}

function round1(v: number): number {
  return Math.round(v * 10) / 10
}

/**
 * Exact lowpass-prototype normalized frequency omega -> physical MHz mapping.
 * Bandpass uses geometric symmetry: f = f0 * (omega*FBW/2 + sqrt(1 + (omega*FBW/2)^2)).
 * Lowpass uses linear scaling: f = |omega| * fc.
 */
export function mapNormalizedOmegaToMhz(spec: FilterSpec, omega: number): number {
  const bw = Math.max(spec.bandwidth_mhz, 1e-6)
  if (spec.filter_type === 'lowpass') {
    return Math.abs(omega) * bw
  }
  const f0 = Math.max(spec.center_freq_mhz, 1e-6)
  const fbw = bw / f0
  const halfTerm = (omega * fbw) / 2
  return f0 * (halfTerm + Math.sqrt(1 + halfTerm * halfTerm))
}

/**
 * Derive physically meaningful default passband & stopband spec masks
 * scaled geometrically to the current filter specification.
 */
export function deriveDefaultMasks(spec: FilterSpec): SpecMaskRule[] {
  const rlLimit = -Math.max(3, round1(spec.return_loss_db - 2.0))

  if (spec.filter_type === 'lowpass') {
    const fc = Math.max(spec.bandwidth_mhz, 1e-3)
    return [
      {
        id: 'pb-rl',
        parameter: 's11',
        f_start_mhz: 0,
        f_stop_mhz: round1(0.96 * fc),
        limit_db: rlLimit,
        comparator: 'le',
      },
      {
        id: 'sb-high',
        parameter: 's21',
        f_start_mhz: round1(1.45 * fc),
        f_stop_mhz: round1(2.8 * fc),
        limit_db: -18,
        comparator: 'le',
      },
    ]
  }

  const pbStart = round1(mapNormalizedOmegaToMhz(spec, -0.96))
  const pbStop = round1(mapNormalizedOmegaToMhz(spec, 0.96))
  const sbLowStart = Math.max(0.1, round1(mapNormalizedOmegaToMhz(spec, -4.5)))
  const sbLowStop = round1(mapNormalizedOmegaToMhz(spec, -1.45))
  const sbHighStart = round1(mapNormalizedOmegaToMhz(spec, 1.45))
  const sbHighStop = round1(mapNormalizedOmegaToMhz(spec, 4.5))

  const rules: SpecMaskRule[] = [
    {
      id: 'pb-rl',
      parameter: 's11',
      f_start_mhz: pbStart,
      f_stop_mhz: pbStop,
      limit_db: rlLimit,
      comparator: 'le',
    },
  ]

  if (sbLowStop > sbLowStart) {
    rules.push({
      id: 'sb-low',
      parameter: 's21',
      f_start_mhz: sbLowStart,
      f_stop_mhz: sbLowStop,
      limit_db: -18,
      comparator: 'le',
    })
  }
  if (sbHighStop > sbHighStart) {
    rules.push({
      id: 'sb-high',
      parameter: 's21',
      f_start_mhz: sbHighStart,
      f_stop_mhz: sbHighStop,
      limit_db: -18,
      comparator: 'le',
    })
  }
  return rules
}

function computeMaskEvalUncached(
  response: FrequencyResponse | null,
  masks: SpecMaskRule[],
): MaskEvalSummary | null {
  if (!response || masks.length === 0) return null

  let anyUncovered = false
  let anyPartial = false
  let passCount = 0
  let failCount = 0
  let partialCount = 0
  let worstMarginDb: number | null = null
  const perMask: Record<string, MaskItemEval> = {}

  const freqs = response.freq_mhz
  let fMinData = Infinity
  let fMaxData = -Infinity
  let minStep = Infinity
  for (let i = 0; i < freqs.length; i++) {
    const f = freqs[i]
    if (f < fMinData) fMinData = f
    if (f > fMaxData) fMaxData = f
    if (i > 0) {
      const df = Math.abs(f - freqs[i - 1])
      if (df > 0 && df < minStep) minStep = df
    }
  }
  const edgeTol = Number.isFinite(minStep) ? Math.max(1e-3, 1.5 * minStep) : 1e-3

  for (const m of masks) {
    let covered = 0
    let ok = true
    let minMargin = Infinity
    let worstFreq: number | null = null
    const arr = m.parameter === 's11' ? response.s11_db : response.s21_db

    for (let i = 0; i < response.freq_mhz.length; i++) {
      const f = response.freq_mhz[i]
      if (f >= m.f_start_mhz && f <= m.f_stop_mhz) {
        covered++
        const val = arr[i]
        const margin = m.comparator === 'le' ? m.limit_db - val : val - m.limit_db
        if (margin < minMargin) {
          minMargin = margin
          worstFreq = f
        }
        if (margin < 0) ok = false
      }
    }

    if (covered === 0) {
      perMask[m.id] = {
        id: m.id,
        status: 'uncovered',
        marginDb: null,
        coveredPoints: 0,
        worstFreqMhz: null,
      }
      anyUncovered = true
    } else {
      const fullyCovered = fMinData <= m.f_start_mhz + edgeTol && fMaxData >= m.f_stop_mhz - edgeTol
      const status: MaskItemEval['status'] = !ok ? 'fail' : !fullyCovered ? 'partial' : 'pass'
      if (status === 'pass') passCount++
      else if (status === 'fail') failCount++
      else {
        partialCount++
        anyPartial = true
      }
      perMask[m.id] = {
        id: m.id,
        status,
        marginDb: Number.isFinite(minMargin) ? minMargin : null,
        coveredPoints: covered,
        worstFreqMhz: worstFreq,
      }
      if (Number.isFinite(minMargin)) {
        worstMarginDb = worstMarginDb === null ? minMargin : Math.min(worstMarginDb, minMargin)
      }
    }
  }

  // FAIL always takes priority over UNCOVERED / PARTIAL
  const overall: OverallMaskStatus =
    failCount > 0 ? 'fail' : anyUncovered ? 'uncovered' : anyPartial ? 'partial' : 'pass'

  return {
    overall,
    allPassed: overall === 'pass',
    anyUncovered,
    anyPartial,
    passCount,
    failCount,
    partialCount,
    totalCount: masks.length,
    worstMarginDb,
    perMask,
  }
}

// Shared memoization keyed by live response and masks array identity: dozens of tiny
// store subscribers (badges, footer, ResponsePlots, KPIs) read the same evaluation
// during each 60fps tuning tick without recomputing every mask 7-8 times.
const maskEvalCache = new WeakMap<
  FrequencyResponse,
  WeakMap<SpecMaskRule[], MaskEvalSummary | null>
>()

export function evaluateMasks(
  response: FrequencyResponse | null,
  masks: SpecMaskRule[],
): MaskEvalSummary | null {
  if (!response || masks.length === 0) return null
  let byMasks = maskEvalCache.get(response)
  if (byMasks && byMasks.has(masks)) {
    return byMasks.get(masks) ?? null
  }
  const result = computeMaskEvalUncached(response, masks)
  if (!byMasks) {
    byMasks = new WeakMap<SpecMaskRule[], MaskEvalSummary | null>()
    maskEvalCache.set(response, byMasks)
  }
  byMasks.set(masks, result)
  return result
}

export function mapTzToPhysicalMhz(
  spec: FilterSpec,
  polynomials: PolynomialSummary | null,
): number[] {
  const rawZeros =
    polynomials && polynomials.transmission_zeros.length > 0
      ? polynomials.transmission_zeros
      : spec.transmission_zeros
  if (!rawZeros.length) return []

  const freqs: number[] = []
  for (const z of rawZeros) {
    if (Math.abs(z.real) > 1e-3 || Math.abs(z.imag) < 1e-6) continue
    const w = z.imag
    if (spec.filter_type === 'lowpass' && w <= 0) continue
    const f = mapNormalizedOmegaToMhz(spec, w)
    if (Number.isFinite(f) && f > 0) freqs.push(f)
  }

  freqs.sort((a, b) => a - b)
  const deduped: number[] = []
  for (const f of freqs) {
    if (deduped.length === 0 || Math.abs(f - deduped[deduped.length - 1]) > 0.05) {
      deduped.push(f)
    }
  }
  return deduped
}

export function computeLiveKpis(
  response: FrequencyResponse | null,
  spec: FilterSpec,
  polynomials: PolynomialSummary | null,
  masks: SpecMaskRule[],
): LiveKpiMetrics {
  const maskEval = evaluateMasks(response, masks)
  const physicalTzMhz = mapTzToPhysicalMhz(spec, polynomials)

  if (!response || response.freq_mhz.length === 0) {
    return {
      passbandRlDb: null,
      ilAtF0Db: null,
      physicalTzMhz,
      maskEval,
    }
  }

  // Canonical geometric passband edges (omega = ±1.0) matching backend core/band_metrics.py
  const fStart =
    spec.filter_type === 'bandpass' ? mapNormalizedOmegaToMhz(spec, -1.0) : 0
  const fStop =
    spec.filter_type === 'bandpass'
      ? mapNormalizedOmegaToMhz(spec, 1.0)
      : spec.bandwidth_mhz
  const edgeTol = Math.max(1e-6, 1e-9 * Math.max(Math.abs(fStop), 1.0))
  const targetF0 = spec.filter_type === 'bandpass' ? spec.center_freq_mhz : 0

  let worstS11 = -Infinity
  let hasPbPoint = false
  let nearestIdx = 0
  let nearestDist = Infinity

  for (let i = 0; i < response.freq_mhz.length; i++) {
    const f = response.freq_mhz[i]
    const dist = Math.abs(f - targetF0)
    if (dist < nearestDist) {
      nearestDist = dist
      nearestIdx = i
    }
    if (f >= fStart - edgeTol && f <= fStop + edgeTol) {
      hasPbPoint = true
      if (response.s11_db[i] > worstS11) worstS11 = response.s11_db[i]
    }
  }

  const passbandRlDb = hasPbPoint && Number.isFinite(worstS11) ? -worstS11 : null
  const s21AtF0 = response.s21_db[nearestIdx]
  const ilAtF0Db = Number.isFinite(s21AtF0) ? Math.max(0, -s21AtF0) : null

  return {
    passbandRlDb,
    ilAtF0Db,
    physicalTzMhz,
    maskEval,
  }
}

export function isMatrixModified(
  active: number[][] | null,
  golden: number[][] | null,
  eps = 1e-5,
): boolean {
  if (!active || !golden || active.length !== golden.length) return false
  for (let i = 0; i < active.length; i++) {
    const rA = active[i]
    const rG = golden[i]
    if (!rA || !rG || rA.length !== rG.length) return true
    for (let j = 0; j < rA.length; j++) {
      if (Math.abs(rA[j] - rG[j]) > eps) return true
    }
  }
  return false
}

export function normalizeCell(cell: [number, number]): [number, number] {
  return cell[0] <= cell[1] ? [cell[0], cell[1]] : [cell[1], cell[0]]
}

export function sameCell(a: [number, number] | null, b: [number, number] | null): boolean {
  if (!a || !b) return false
  return (a[0] === b[0] && a[1] === b[1]) || (a[0] === b[1] && a[1] === b[0])
}

export function getDefaultPinnedCells(
  matrix: number[][] | null,
  order: number,
): [number, number][] {
  if (!matrix || order < 1) return []
  const pinned: [number, number][] = []

  // 1. Strongest non-adjacent cross-coupling among resonators (e.g. M[1,4] in 4-2 CQ)
  let bestCross: [number, number] | null = null
  let bestCrossAbs = 1e-4
  for (let i = 1; i <= order; i++) {
    for (let j = i + 2; j <= order; j++) {
      const v = Math.abs(matrix[i]?.[j] ?? 0)
      if (v > bestCrossAbs) {
        bestCrossAbs = v
        bestCross = [i, j]
      }
    }
  }
  if (bestCross) pinned.push(bestCross)

  // 2. Primary main-line coupling M[1,2] (or port coupling M[0,1] for N=1)
  if (order >= 2 && Math.abs(matrix[1]?.[2] ?? 0) > 1e-6) {
    pinned.push([1, 2])
  } else {
    // Fallback to first non-zero off-diagonal coupling
    let fallback: [number, number] | null = null
    for (let i = 0; i < matrix.length && !fallback; i++) {
      for (let j = i + 1; j < matrix.length; j++) {
        if (Math.abs(matrix[i]?.[j] ?? 0) > 1e-6 && !pinned.some((p) => sameCell(p, [i, j]))) {
          fallback = [i, j]
          break
        }
      }
    }
    if (fallback) pinned.push(fallback)
    else pinned.push([0, 1])
  }

  return pinned
}

/**
 * Reconcile pinned and selected cells after synthesis, topology transform, or undo/redo (#M1).
 */
export function reconcilePinsAndSelection(
  matrix: number[][],
  order: number,
  prevPins: [number, number][],
  prevSelected: [number, number] | null,
  mode: 'preserve_user' | 'topology_change',
): { pinnedCells: [number, number][]; selectedCell: [number, number] } {
  const dim = matrix.length
  const isNonZeroOrResonatorDiag = ([r, c]: [number, number]) => {
    if (r < 0 || c < 0 || r >= dim || c >= dim) return false
    if (r === c && r >= 1 && r <= order) return true
    return Math.abs(matrix[r]?.[c] ?? 0) > 1e-6
  }
  const isNonZeroCell = ([r, c]: [number, number]) => {
    if (r < 0 || c < 0 || r >= dim || c >= dim) return false
    return Math.abs(matrix[r]?.[c] ?? 0) > 1e-6
  }

  const defaults = getDefaultPinnedCells(matrix, order)
  const validPrevPins = prevPins.filter(isNonZeroCell).map(normalizeCell)

  let nextPins: [number, number][] = []
  if (mode === 'preserve_user' && validPrevPins.length > 0) {
    nextPins = validPrevPins.slice(0, 3)
  } else {
    nextPins = [...defaults]
    for (const p of validPrevPins) {
      if (nextPins.length >= 3) break
      if (!nextPins.some((e) => sameCell(e, p))) nextPins.push(p)
    }
  }

  const nextSelected: [number, number] =
    prevSelected && isNonZeroOrResonatorDiag(prevSelected)
      ? prevSelected
      : nextPins[0] ?? [1, Math.min(2, order)]

  return { pinnedCells: nextPins, selectedCell: nextSelected }
}
