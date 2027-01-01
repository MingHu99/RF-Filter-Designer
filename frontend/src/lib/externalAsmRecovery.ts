/**
 * Pure helpers for matching persisted External-ASM sessions against the active design.
 *
 * Backend sessions expose stable `matrix_hash` / `design_signature` fields plus the canonical
 * session parameters. Recovery must NEVER fall back to an arbitrary session: only sessions whose
 * complete design parameters (and payload matrix when available) match the current design may load.
 */

import { computeMatrixSignature } from './requestEpoch'

export interface AsmCurrentDesign {
  filterKind: string
  order: number
  centerFreqMhz: number
  bandwidthMhz: number
  topology: string
  returnLossDb: number
  matrix: number[][] | null
}

export interface AsmSessionSummaryLike {
  session_id: string
  filter_kind?: string
  topology?: string
  order?: number
  center_freq_mhz?: number
  bandwidth_mhz?: number
  target_rl_db?: number
  matrix_hash?: string
  design_signature?: string
}

export interface AsmRestoredSessionLike extends AsmSessionSummaryLike {
  current_payload?: Record<string, unknown> | null
  best_payload?: Record<string, unknown> | null
}

const EPS_FREQ_MHZ = 1e-3
const EPS_RL_DB = 0.05

function round3(v: number): number {
  return Number.isFinite(v) ? Number(v.toFixed(3)) : 0
}

/** Effective target RL transmitted to /api/v1/em/asm/session/start. */
export function effectiveAsmTargetRlDb(returnLossDb: number): number {
  if (!Number.isFinite(returnLossDb)) return 20
  return round3(Math.max(14, returnLossDb))
}

interface AsmFingerprintCore {
  filter_kind: string
  order: number
  center_freq_mhz: number
  bandwidth_mhz: number
  topology: string
  target_rl_db: number
  matrix_token: string
}

function encodeFingerprint(core: AsmFingerprintCore): string {
  return JSON.stringify([
    core.filter_kind,
    core.order,
    core.center_freq_mhz,
    core.bandwidth_mhz,
    core.topology,
    core.target_rl_db,
    core.matrix_token,
  ])
}

function extractPayloadMatrix(
  payload: Record<string, unknown> | null | undefined,
): number[][] | null {
  if (!payload || typeof payload !== 'object') return null
  const raw = payload.matrix
  if (!Array.isArray(raw) || raw.length === 0) return null
  if (!raw.every((row) => Array.isArray(row) && row.length === raw.length)) return null
  const matrix: number[][] = []
  for (const row of raw) {
    if (!Array.isArray(row)) return null
    const nums: number[] = []
    for (const v of row) {
      const num = Number(v)
      if (!Number.isFinite(num)) return null
      nums.push(num)
    }
    matrix.push(nums)
  }
  return matrix
}

/**
 * Canonical ASM design fingerprint built from the current workbench design.
 * Includes order, f0, BW, effective topology, return-loss target and matrix hash.
 */
export function computeCurrentAsmSessionFingerprint(input: AsmCurrentDesign): string {
  return encodeFingerprint({
    filter_kind: input.filterKind,
    order: Math.max(0, Math.round(input.order)),
    center_freq_mhz: round3(input.centerFreqMhz),
    bandwidth_mhz: round3(input.bandwidthMhz),
    topology: input.topology,
    target_rl_db: effectiveAsmTargetRlDb(input.returnLossDb),
    matrix_token: computeMatrixSignature(input.matrix),
  })
}

/**
 * Canonical fingerprint reconstructed from a persisted session's OWN parameters/payload.
 * Never accepts an external caller-provided signature (prevents forging originSig from launchSig).
 */
export function computeRestoredAsmSessionFingerprint(
  session: AsmRestoredSessionLike,
): string {
  const payload = session.current_payload ?? session.best_payload ?? null
  const payloadMatrix = extractPayloadMatrix(payload)
  const matrixToken = payloadMatrix
    ? computeMatrixSignature(payloadMatrix)
    : String(session.matrix_hash ?? '')
  return encodeFingerprint({
    filter_kind: String(session.filter_kind ?? ''),
    order: Math.max(0, Math.round(Number(session.order ?? 0))),
    center_freq_mhz: round3(Number(session.center_freq_mhz ?? 0)),
    bandwidth_mhz: round3(Number(session.bandwidth_mhz ?? 0)),
    topology: String(session.topology ?? ''),
    target_rl_db: round3(Number(session.target_rl_db ?? 0)),
    matrix_token: matrixToken,
  })
}

function numbersClose(a: number, b: number, eps: number): boolean {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false
  return Math.abs(a - b) <= eps
}

/**
 * Strict parameter match against a `list_sessions()` summary.
 * Missing optional fields do not wildcard mismatches: all present fields must agree, and the core
 * order / f0 / BW fields are mandatory.
 */
export function matchesAsmSessionParams(
  item: AsmSessionSummaryLike,
  current: AsmCurrentDesign,
): boolean {
  if (typeof item.order !== 'number' || Math.round(item.order) !== Math.round(current.order)) {
    return false
  }
  if (
    typeof item.center_freq_mhz !== 'number' ||
    !numbersClose(item.center_freq_mhz, current.centerFreqMhz, EPS_FREQ_MHZ)
  ) {
    return false
  }
  if (
    typeof item.bandwidth_mhz !== 'number' ||
    !numbersClose(item.bandwidth_mhz, current.bandwidthMhz, EPS_FREQ_MHZ)
  ) {
    return false
  }
  if (item.filter_kind !== undefined && item.filter_kind !== current.filterKind) {
    return false
  }
  if (item.topology !== undefined && item.topology !== current.topology) {
    return false
  }
  if (
    item.target_rl_db !== undefined &&
    !numbersClose(item.target_rl_db, effectiveAsmTargetRlDb(current.returnLossDb), EPS_RL_DB)
  ) {
    return false
  }
  return true
}

/**
 * Verify a full `get_session()` payload before adopting it. Complete parameter equality is
 * mandatory; when the restored payload carries a coupling matrix, its signature must equal the
 * current design matrix signature exactly.
 */
export function matchesRestoredAsmSession(
  restored: AsmRestoredSessionLike,
  current: AsmCurrentDesign,
): boolean {
  if (String(restored.filter_kind ?? '') !== current.filterKind) return false
  if (Math.round(Number(restored.order ?? -1)) !== Math.round(current.order)) return false
  if (
    !numbersClose(
      Number(restored.center_freq_mhz ?? NaN),
      current.centerFreqMhz,
      EPS_FREQ_MHZ,
    )
  ) {
    return false
  }
  if (
    !numbersClose(
      Number(restored.bandwidth_mhz ?? NaN),
      current.bandwidthMhz,
      EPS_FREQ_MHZ,
    )
  ) {
    return false
  }
  if (String(restored.topology ?? '') !== current.topology) return false
  if (
    !numbersClose(
      Number(restored.target_rl_db ?? NaN),
      effectiveAsmTargetRlDb(current.returnLossDb),
      EPS_RL_DB,
    )
  ) {
    return false
  }
  const payloadMatrix = extractPayloadMatrix(
    restored.current_payload ?? restored.best_payload ?? null,
  )
  if (payloadMatrix && current.matrix) {
    if (computeMatrixSignature(payloadMatrix) !== computeMatrixSignature(current.matrix)) {
      return false
    }
  }
  return true
}

/** True iff the restored session fingerprint exactly matches the active design fingerprint. */
export function isRestoredAsmSessionFresh(
  restored: AsmRestoredSessionLike,
  current: AsmCurrentDesign,
): boolean {
  return (
    computeRestoredAsmSessionFingerprint(restored) ===
    computeCurrentAsmSessionFingerprint(current)
  )
}
