/**
 * Monotonic request-epoch guards, single-flight coalescing, and planar ASM converged-payload helpers.
 *
 * Pure TypeScript module (zero React/DOM coupling) so concurrency & payload logic can be
 * thoroughly verified in Vitest.
 */

export class EpochGuard {
  private epoch = 0

  /** Advance and return a fresh monotonic request epoch. */
  next(): number {
    this.epoch += 1
    return this.epoch
  }

  /** Invalidate all currently in-flight epochs without returning one. */
  invalidate(): void {
    this.epoch += 1
  }

  /** Return true iff `candidate` is still the latest active epoch. */
  isCurrent(candidate: number): boolean {
    return candidate === this.epoch
  }

  /** Inspect current epoch counter. */
  current(): number {
    return this.epoch
  }
}

/**
 * Single-flight + single-pending coalescer for HTTP fallback requests.
 *
 * Guarantees at most ONE request is in flight at any time. While busy, any number
 * of rapid caller updates overwrite a single `pending` slot so only the latest state
 * executes next (latest-wins, zero request storms).
 */
export class SingleFlightCoalescer<T> {
  private inFlight = false
  private pending: T | null = null
  private hasPending = false
  private readonly runner: (item: T) => Promise<void>

  constructor(runner: (item: T) => Promise<void>) {
    this.runner = runner
  }

  /** Enqueue the latest item; starts immediately if idle, else replaces pending slot. */
  schedule(item: T): void {
    this.pending = item
    this.hasPending = true
    if (!this.inFlight) {
      void this.drain()
    }
  }

  /** Drop any queued (not yet started) pending item. */
  clearPending(): void {
    this.pending = null
    this.hasPending = false
  }

  private async drain(): Promise<void> {
    this.inFlight = true
    try {
      while (this.hasPending) {
        const nextItem = this.pending as T
        this.pending = null
        this.hasPending = false
        await this.runner(nextItem)
      }
    } finally {
      this.inFlight = false
    }
  }
}

export interface PlanarConfigFingerprintInput {
  substrateEr: number
  substrateHeightMm: number
  substrateTanD: number
  copperThicknessMm?: number
  roughnessRqUm?: number
  z0Ohm?: number
  siwCavityShape?: string
  siwFeedType?: string
  siwViaDiameterMm?: number | null
  siwViaPitchMm?: number | null
  siwEquivalentWallMode?: boolean
  microstripFeedMode?: string
  pcbMinGapMm?: number
  pcbProcessTier?: string
  shieldEnabled?: boolean
  shieldAirHeightMm?: number
  lpfZHighOhm?: number
  lpfZLowOhm?: number
  radialAngleDeg?: number
  radialButterfly?: boolean
  spiralShape?: string
  stubIndZOhm?: number
  stubCapZOhm?: number
}

/**
 * Deterministic physical configuration fingerprint for Planar / SIW / Waveguide Auto-ASM payloads.
 * Any substrate, SIW shape/feed/via, microstrip feed/gap, shield, or LPF/stub parameter edit
 * changes this signature so stale converged ASM payloads are immediately invalidated before export.
 */
export function computePlanarConfigSignature(
  cfg: PlanarConfigFingerprintInput,
  filterKind?: string,
  overrides?: { substrateEr?: number; substrateHeightMm?: number },
): string {
  const fmtNum = (v: number | null | undefined, digits = 4): string =>
    typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : ''
  const effEr = overrides?.substrateEr ?? cfg.substrateEr
  const effH = overrides?.substrateHeightMm ?? cfg.substrateHeightMm
  if (filterKind === 'waveguide_iris') {
    return `wg|z0=${fmtNum(cfg.z0Ohm, 2)}`
  }
  return [
    `er=${fmtNum(effEr, 4)}`,
    `h=${fmtNum(effH, 4)}`,
    `td=${fmtNum(cfg.substrateTanD, 6)}`,
    `cu=${fmtNum(cfg.copperThicknessMm, 4)}`,
    `rq=${fmtNum(cfg.roughnessRqUm, 3)}`,
    `z0=${fmtNum(cfg.z0Ohm, 2)}`,
    `siw=${cfg.siwCavityShape ?? ''}:${cfg.siwFeedType ?? ''}:${fmtNum(cfg.siwViaDiameterMm, 3)}:${fmtNum(cfg.siwViaPitchMm, 3)}:${cfg.siwEquivalentWallMode ? 1 : 0}`,
    `ms=${cfg.microstripFeedMode ?? ''}:${fmtNum(cfg.pcbMinGapMm, 4)}:${cfg.pcbProcessTier ?? ''}`,
    `sh=${cfg.shieldEnabled ? `1:${fmtNum(cfg.shieldAirHeightMm, 3)}` : '0'}`,
    `lpf=${fmtNum(cfg.lpfZHighOhm, 2)}:${fmtNum(cfg.lpfZLowOhm, 2)}:${fmtNum(cfg.radialAngleDeg, 2)}:${cfg.radialButterfly ? 1 : 0}:${cfg.spiralShape ?? ''}`,
    `stub=${fmtNum(cfg.stubIndZOhm, 2)}:${fmtNum(cfg.stubCapZOhm, 2)}`,
  ].join('|')
}

export interface PlanarAsmConvergedState {
  filterKind: string
  order: number
  centerFreqMhz: number
  bandwidthMhz: number
  substratePreset: string
  matrixSig: string
  /** Optional physical config fingerprint (backward-compatible with legacy persisted states lacking it). */
  configSig?: string
  jobId: string
  status: string
  bestRlDb: number | null
  bestIlDb: number | null
  bestVarsMm: Record<string, number>
  bestPayload: Record<string, unknown>
  updatedAt: number
}

/** Deterministic 4-decimal coupling matrix fingerprint so spec/matrix edits immediately invalidate stale ASM payloads. */
export function computeMatrixSignature(matrix: number[][] | null | undefined): string {
  if (!Array.isArray(matrix) || matrix.length === 0) return ''
  return matrix
    .map((row) =>
      Array.isArray(row)
        ? row.map((v) => (Number.isFinite(v) ? Number(v).toFixed(4) : 'NaN')).join(',')
        : '',
    )
    .join(';')
}

const OPTIONAL_POSITIVE_FEED_KEYS = [
  'feed_width_mm',
  'feed_length_mm',
  'taper_width_mm',
  'taper_length_mm',
  'cpw_gap_mm',
  'probe_diameter_mm',
  'antipad_diameter_mm',
  'probe_inset_mm',
] as const

/**
 * Check whether a stored planar/SIW Auto-ASM converged payload still matches the active filter.
 */
export function matchesPlanarConverged(
  conv: PlanarAsmConvergedState | null | undefined,
  active: {
    filterKind: string
    order: number
    centerFreqMhz: number
    bandwidthMhz: number
    substratePreset: string
    matrixSig: string
    configSig?: string
  },
): boolean {
  if (!conv || !conv.bestPayload || Object.keys(conv.bestPayload).length === 0) {
    return false
  }
  if (conv.filterKind !== active.filterKind) return false
  if (conv.order !== active.order) return false
  if (Math.abs(conv.centerFreqMhz - active.centerFreqMhz) > 1e-3) return false
  if (Math.abs(conv.bandwidthMhz - active.bandwidthMhz) > 1e-3) return false
  if (!conv.substratePreset || !active.substratePreset || conv.substratePreset !== active.substratePreset) {
    return false
  }
  if (conv.configSig && active.configSig && conv.configSig !== active.configSig) {
    return false
  }
  const isLpf =
    conv.filterKind === 'microstrip_stepped_lpf' ||
    conv.filterKind === 'microstrip_radial_stub' ||
    conv.filterKind === 'microstrip_spiral_lc'
  if (isLpf) {
    if (conv.matrixSig && active.matrixSig && conv.matrixSig !== active.matrixSig) {
      return false
    }
  } else if (!conv.matrixSig || !active.matrixSig || conv.matrixSig !== active.matrixSig) {
    return false
  }
  return true
}

/**
 * Strip non-positive unused optional feed float keys before sending planar/SIW payloads to /geometry/export.
 */
export function sanitizePlanarExportPayload(raw: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...raw }
  for (const k of OPTIONAL_POSITIVE_FEED_KEYS) {
    if (typeof out[k] === 'number' && (out[k] as number) <= 0) {
      delete out[k]
    }
  }
  return out
}
