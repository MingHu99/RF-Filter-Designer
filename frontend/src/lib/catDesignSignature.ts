/**
 * Deterministic CAT session design signature.
 *
 * Covers everything that changes the physical/electrical design of the filter
 * (including the coupling matrix, return-loss target, filter family and cavity/iris
 * screw diameters) so any edit immediately invalidates an old CAT session into
 * read-only expired mode instead of silently stepping/exporting stale S2P data.
 */

import { computeMatrixSignature } from './requestEpoch'
import type { FilterSpec } from '../types/filter'

export interface CatDesignSignatureInput {
  spec: Pick<
    FilterSpec,
    'order' | 'center_freq_mhz' | 'bandwidth_mhz' | 'topology' | 'return_loss_db'
  > &
    Partial<
      Pick<FilterSpec, 'filter_type' | 'prototype' | 'unloaded_q' | 'transmission_zeros'>
    >
  filterKind: string
  refMatrix: number[][] | null | undefined
  tuningScrewDiametersByCavity?: Record<number, number> | null
  irisScrewDiametersByPair?: Record<string, number> | null
  tuningScrewDiameterMm?: number | null
  irisScrewDiameterMm?: number | null
  projectImportNonce?: number
}

function summarizeNumberMap(
  map: Record<string | number, number> | null | undefined,
): string {
  if (!map) return ''
  const keys = Object.keys(map).sort((a, b) => {
    const na = Number(a)
    const nb = Number(b)
    if (Number.isFinite(na) && Number.isFinite(nb)) return na - nb
    return a.localeCompare(b)
  })
  return keys
    .map((k) => {
      const v = map[k]
      return `${k}:${Number.isFinite(v) ? Number(v).toFixed(4) : 'NaN'}`
    })
    .join(',')
}

export function computeCatDesignSignature(input: CatDesignSignatureInput): string {
  const { spec } = input
  const tzSig = Array.isArray(spec.transmission_zeros)
    ? spec.transmission_zeros
        .map((tz) => [
          Number.isFinite(tz.real) ? Number(tz.real).toFixed(4) : 'NaN',
          Number.isFinite(tz.imag) ? Number(tz.imag).toFixed(4) : 'NaN',
        ])
        .sort((a, b) => `${a[0]},${a[1]}`.localeCompare(`${b[0]},${b[1]}`))
    : []
  const unloadedQSig = Array.isArray(spec.unloaded_q)
    ? spec.unloaded_q.map((v) => (Number.isFinite(v) ? Number(v).toFixed(4) : 'NaN'))
    : typeof spec.unloaded_q === 'number' && Number.isFinite(spec.unloaded_q)
      ? Number(spec.unloaded_q).toFixed(4)
      : null
  return JSON.stringify([
    spec.order,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.topology,
    spec.filter_type ?? null,
    spec.prototype ?? null,
    unloadedQSig,
    tzSig,
    Number.isFinite(spec.return_loss_db) ? Number(spec.return_loss_db).toFixed(4) : 'NaN',
    input.filterKind,
    computeMatrixSignature(input.refMatrix ?? null),
    summarizeNumberMap(input.tuningScrewDiametersByCavity),
    summarizeNumberMap(input.irisScrewDiametersByPair),
    input.tuningScrewDiameterMm ?? null,
    input.irisScrewDiameterMm ?? null,
    input.projectImportNonce ?? 0,
  ])
}
