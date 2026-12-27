/**
 * Pure constants, defaults, history helpers, and validation utilities for the filter workbench store.
 */

import { deriveDefaultMasks } from '../../lib/rfMetrics'
import type {
  CatSessionBadge,
  FilterSpec,
  FilterWorkbenchState,
  FrequencyResponse,
  MatrixHistoryEntry,
  SnapshotCurve,
  SpecMaskRule,
  SpecPanelMode,
  SynthTopologyConstraint,
  TopologyKind,
  WorkflowStage,
} from './types'

export const MAX_HISTORY_ENTRIES = 60

export function appendHistoryEntry(
  history: MatrixHistoryEntry[],
  historyIndex: number,
  entry: MatrixHistoryEntry,
): { history: MatrixHistoryEntry[]; historyIndex: number } {
  const next = history.slice(0, historyIndex + 1)
  next.push(entry)
  if (next.length > MAX_HISTORY_ENTRIES) {
    next.splice(0, next.length - MAX_HISTORY_ENTRIES)
  }
  return { history: next, historyIndex: next.length - 1 }
}

export const SNAPSHOT_COLORS = ['#f472b6', '#a78bfa', '#34d399', '#fbbf24', '#fb7185']

export const DEFAULT_SPEC: FilterSpec = {
  name: '4-2 Symmetric CQ Filter',
  filter_type: 'bandpass',
  prototype: 'generalized_chebyshev',
  order: 4,
  return_loss_db: 20.0,
  stopband_attenuation_db: 60.0,
  center_freq_mhz: 2400.0,
  bandwidth_mhz: 100.0,
  unloaded_q: null,
  transmission_zeros: [
    { real: 0.0, imag: -1.5 },
    { real: 0.0, imag: 1.5 },
  ],
  topology: 'cq',
}

export const DEFAULT_MASKS: SpecMaskRule[] = deriveDefaultMasks(DEFAULT_SPEC)

export function cloneMatrix(m: number[][]): number[][] {
  return m.map((row) => [...row])
}

export const VALID_TOPOLOGY_KINDS = new Set<TopologyKind>([
  'folded',
  'inline',
  'ct',
  'cq',
  'box',
  'extended_box',
  'cul_de_sac',
  'custom',
])

export function isValidTopologyKind(val: string | undefined | null): val is TopologyKind {
  return typeof val === 'string' && VALID_TOPOLOGY_KINDS.has(val as TopologyKind)
}

export const ZERO_CAPABLE_TOPOLOGIES = new Set<TopologyKind>([
  'cq',
  'ct',
  'box',
  'extended_box',
  'cul_de_sac',
  'folded',
])

export function createDefaultAutoTzPair(): { real: number; imag: number }[] {
  return [
    { real: 0.0, imag: -1.5 },
    { real: 0.0, imag: 1.5 },
  ]
}

/**
 * Normalize a partial spec update so order, topology, prototype, and transmission zeros
 * stay mutually consistent without forcing manual TZ deletion/addition:
 *  - Switching to zero-free `inline` automatically clears finite transmission zeros.
 *  - Switching from 0 TZs to any zero-capable cross-coupled topology automatically adds
 *    two symmetric TZs (±j1.5), switches prototype to generalized_chebyshev, and ensures
 *    order meets the topology minimum/parity constraint.
 *  - Changing order trims excess TZs and adapts incompatible topologies cleanly.
 */
export function normalizeSpecPatch(
  prevSpec: FilterSpec,
  patch: Partial<FilterSpec>,
): FilterSpec {
  const next: FilterSpec = { ...prevSpec, ...patch }
  const explicitTzs = patch.transmission_zeros !== undefined
  const explicitTopo = patch.topology !== undefined
  const explicitOrder = patch.order !== undefined
  const explicitProto = patch.prototype !== undefined

  if (explicitOrder) {
    next.order = Math.max(1, Math.min(16, Math.round(next.order)))
  }

  if (explicitTopo && patch.topology !== prevSpec.topology) {
    if (patch.topology === 'inline') {
      if (!explicitTzs) {
        next.transmission_zeros = []
      }
    } else if (ZERO_CAPABLE_TOPOLOGIES.has(patch.topology!)) {
      if (!explicitOrder) {
        if (patch.topology === 'cq') {
          next.order = Math.max(4, next.order)
        } else if (patch.topology === 'ct' || patch.topology === 'folded') {
          next.order = Math.max(3, next.order)
        } else if (patch.topology === 'box' || patch.topology === 'cul_de_sac') {
          const base = Math.max(4, next.order)
          next.order = Math.min(16, base % 2 === 0 ? base : base + 1)
        } else if (patch.topology === 'extended_box') {
          const base = Math.max(6, next.order)
          next.order = Math.min(16, base % 2 === 0 ? base : base + 1)
        }
      }
      if (!explicitTzs && prevSpec.transmission_zeros.length === 0) {
        next.transmission_zeros = createDefaultAutoTzPair()
        if (!explicitProto && next.prototype !== 'generalized_chebyshev') {
          next.prototype = 'generalized_chebyshev'
        }
      }
    }
  }

  if (explicitProto && patch.prototype !== 'generalized_chebyshev' && !explicitTzs) {
    next.transmission_zeros = []
  }

  if (explicitOrder && next.order !== prevSpec.order) {
    if (next.order <= 2) {
      if (!explicitTopo && next.topology !== 'custom') {
        next.topology = 'inline'
      }
      if (!explicitTzs) {
        next.transmission_zeros = []
      }
    } else {
      if (!explicitTopo && next.topology !== 'custom') {
        const orderViolation = validateSynthSpecPreflight({
          ...next,
          transmission_zeros: [],
        })
        if (orderViolation) {
          next.topology = 'folded'
        }
      }
      if (!explicitTzs && next.transmission_zeros.length > next.order) {
        next.transmission_zeros = next.transmission_zeros.slice(0, next.order)
      }
    }
  }

  if (!explicitTzs && next.transmission_zeros.length > next.order) {
    next.transmission_zeros = next.transmission_zeros.slice(0, next.order)
  }

  return next
}

export function validateSynthSpecPreflight(spec: FilterSpec): SynthTopologyConstraint | null {
  if (spec.topology === 'box' && (spec.order < 4 || spec.order % 2 !== 0)) {
    const suggestedOrder = Math.min(
      16,
      Math.max(4, spec.order % 2 === 0 ? spec.order : spec.order + 1),
    )
    return {
      code: 'box_order',
      label: 'Box 盒型',
      minOrder: 4,
      evenOnly: true,
      suggestedOrder,
      message: `Box 盒型拓扑要求偶数阶 N ≥ 4（当前 N=${spec.order} 不支持）`,
    }
  }
  if (spec.topology === 'extended_box' && (spec.order < 6 || spec.order % 2 !== 0)) {
    const suggestedOrder = Math.min(
      16,
      Math.max(6, spec.order % 2 === 0 ? spec.order : spec.order + 1),
    )
    return {
      code: 'extended_box_order',
      label: 'Ext. Box',
      minOrder: 6,
      evenOnly: true,
      suggestedOrder,
      message: `Ext. Box 拓扑要求偶数阶 N ≥ 6（当前 N=${spec.order} 不支持）`,
    }
  }
  if (spec.topology === 'cq' && spec.order < 4) {
    return {
      code: 'cq_order',
      label: 'CQ 四元组',
      minOrder: 4,
      evenOnly: false,
      suggestedOrder: 4,
      message: `CQ 四元组拓扑要求阶数 N ≥ 4（当前 N=${spec.order} 不支持）`,
    }
  }
  if (spec.topology === 'cul_de_sac' && (spec.order < 4 || spec.order % 2 !== 0)) {
    const suggestedOrder = Math.min(
      16,
      Math.max(4, spec.order % 2 === 0 ? spec.order : spec.order + 1),
    )
    return {
      code: 'cul_de_sac_order',
      label: 'Cul-de-Sac',
      minOrder: 4,
      evenOnly: true,
      suggestedOrder,
      message: `Cul-de-Sac 拓扑要求偶数阶 N ≥ 4（当前 N=${spec.order} 不支持）`,
    }
  }
  if (spec.transmission_zeros.length > spec.order) {
    return {
      code: 'tz_exceeds_order',
      label: '传输零点超限',
      message: `传输零点数 (${spec.transmission_zeros.length}) 超过滤波器阶数 N=${spec.order}，请移除多余零点或提高阶数`,
    }
  }
  return null
}

export const EMPTY_STALE_STAGES: Record<WorkflowStage, string | null> = {
  synth: null,
  em: null,
  hfss: null,
  debug: null,
  analysis: null,
}

export const DEFAULT_SPEC_MODE_BY_STAGE: Record<WorkflowStage, SpecPanelMode> = {
  synth: 'pinned',
  em: 'rail',
  hfss: 'rail',
  debug: 'rail',
  analysis: 'rail',
}

export function currentExportMatrix(state: FilterWorkbenchState) {
  if (state.staleStages.synth || state.isSynthesizing) return null
  return state.activeMatrix?.length === state.spec.order + 2 ? state.activeMatrix : null
}

export function createSnapshotCurve(
  response: FrequencyResponse,
  specName: string,
  index: number,
  label?: string,
): SnapshotCurve {
  return {
    id: `snap-${Date.now()}`,
    label: label ?? `${specName} #${index + 1}`,
    color: SNAPSHOT_COLORS[index % SNAPSHOT_COLORS.length],
    freq_mhz: [...response.freq_mhz],
    s11_db: [...response.s11_db],
    s21_db: [...response.s21_db],
    group_delay_ns: [...response.group_delay_ns],
  }
}

export function createCatSessionBadge(
  data: Record<string, unknown> | null,
): CatSessionBadge | null {
  return data && typeof data.session_id === 'string'
    ? {
        sessionId: data.session_id,
        step: Number(data.step ?? 0),
        converged: Boolean(data.converged),
        rlDb: Number(data.current_passband_rl_db ?? 0),
      }
    : null
}
