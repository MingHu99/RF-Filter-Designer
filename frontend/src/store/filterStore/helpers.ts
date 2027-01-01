/**
 * Pure constants, defaults, history helpers, and validation utilities for the filter workbench store.
 */

import { deriveDefaultMasks } from '../../lib/rfMetrics'
import { computeMatrixSignature } from '../../lib/requestEpoch'
import { EMPTY_LIVE_TUNE_OVERRIDES } from '../cavityInvariants'
import type {
  CatSessionBadge,
  FilterSpec,
  FilterWorkbenchState,
  FrequencyResponse,
  MatrixHistoryEntry,
  OrderExcursionMemory,
  SnapshotCurve,
  SpecMaskRule,
  SpecPanelMode,
  SynthFixAction,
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

export const SNAPSHOT_COLORS = [
  '#f472b6',
  '#a78bfa',
  '#34d399',
  '#fbbf24',
  '#fb7185',
  '#38bdf8',
  '#fb923c',
  '#e879f9',
  '#4ade80',
  '#facc15',
]

export const MAX_SNAPSHOTS = 10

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
 * Maximum number of finite transmission zeros exactly realizable by each canonical topology.
 * CT shares the backend CT endpoint triplets: capture floor((N-1)/2) TZs, so N=5 with ±j1.5 is exact.
 */
export function getTopologyTzCapacity(topology: TopologyKind | string, order: number): number {
  const n = Number.isFinite(order) ? Math.max(0, Math.round(order)) : 0
  switch (topology) {
    case 'inline':
      return 0
    case 'ct':
      return n >= 3 ? Math.floor((n - 1) / 2) : 0
    case 'cq':
      return n >= 4 ? 2 * Math.floor(n / 4) : 0
    case 'box':
      return n >= 4 && n % 2 === 0 ? n / 2 - 1 : 0
    case 'extended_box':
      return n >= 6 && n % 2 === 0 ? n / 2 - 1 : 0
    case 'cul_de_sac':
      return n >= 4 && n % 2 === 0 ? Math.max(0, n - 3) : 0
    case 'folded':
      return Math.max(0, n - 2)
    case 'custom':
      return n
    default:
      return 0
  }
}

function pickSingleTzForCapacity(
  tzs: FilterSpec['transmission_zeros'],
): FilterSpec['transmission_zeros'] {
  const preferred =
    tzs.find((tz) => Math.abs(tz.real) < 1e-9 && Math.abs(tz.imag - 1.5) < 1e-9) ??
    tzs.find((tz) => Math.abs(tz.real) < 1e-9 && tz.imag > 0) ??
    tzs[0]
  return [{ real: preferred.real, imag: preferred.imag }]
}

function makeTrimTzAction(
  tzs: FilterSpec['transmission_zeros'],
  capacity: number,
): SynthFixAction | null {
  if (tzs.length <= capacity) return null
  if (capacity <= 0) {
    return { id: 'clear_tz', label: '清空传输零点', patch: { transmission_zeros: [] } }
  }
  if (capacity === 1) {
    const kept = pickSingleTzForCapacity(tzs)
    const isPlusJ15 =
      Math.abs(kept[0].real) < 1e-9 && Math.abs(kept[0].imag - 1.5) < 1e-9
    return {
      id: 'trim_tz_1',
      label: isPlusJ15 ? '保留 1 个零点 (+j1.5)' : '保留 1 个零点',
      patch: { transmission_zeros: kept },
    }
  }
  return {
    id: `trim_tz_${capacity}`,
    label: `保留 ${capacity} 个零点`,
    patch: { transmission_zeros: tzs.slice(0, capacity).map((tz) => ({ ...tz })) },
  }
}

function findMinOrderForTzCapacity(
  topology: TopologyKind,
  currentOrder: number,
  tzCount: number,
): number | null {
  const start = Math.max(1, Math.min(16, currentOrder))
  for (let n = start; n <= 16; n += 1) {
    if (getTopologyTzCapacity(topology, n) >= tzCount) return n
  }
  return null
}

function topologyLabel(topology: TopologyKind): string {
  switch (topology) {
    case 'ct':
      return 'CT 三元组'
    case 'cq':
      return 'CQ 四元组'
    case 'box':
      return 'Box 盒型'
    case 'extended_box':
      return 'Ext. Box'
    case 'cul_de_sac':
      return 'Cul-de-Sac'
    case 'inline':
      return 'Inline 直连'
    case 'folded':
      return 'Folded'
    default:
      return topology
  }
}

function buildCapacityConstraint(
  spec: FilterSpec,
  topology: TopologyKind,
  capacity: number,
): SynthTopologyConstraint {
  const tzCount = spec.transmission_zeros.length
  const label = topologyLabel(topology)
  const actions: SynthFixAction[] = []

  const trimAction = makeTrimTzAction(spec.transmission_zeros, capacity)
  if (trimAction) actions.push(trimAction)

  const raisedOrder = findMinOrderForTzCapacity(topology, Math.max(spec.order + 1, 1), tzCount)
  if (raisedOrder !== null && raisedOrder <= 16) {
    const isDualCt = topology === 'ct' && tzCount === 2
    const raiseLabel = isDualCt
      ? `升阶至 N=${raisedOrder}（双 CT）`
      : `升至 N=${raisedOrder}（容量 ${getTopologyTzCapacity(topology, raisedOrder)}）`
    actions.push({
      id: `raise_order_${raisedOrder}`,
      label: raiseLabel,
      patch: { order: raisedOrder },
    })
  }

  if (topology === 'ct' || topology === 'box' || topology === 'extended_box' || topology === 'cul_de_sac') {
    const cqMinOrder = Math.max(4, spec.order)
    const neededCqOrder = findMinOrderForTzCapacity('cq', cqMinOrder, tzCount)
    if (neededCqOrder !== null) {
      actions.push({
        id: 'switch_to_cq',
        label: '切换为 CQ 四元组',
        patch:
          neededCqOrder !== spec.order
            ? { topology: 'cq', order: neededCqOrder }
            : { topology: 'cq' },
      })
    }
  }

  if (actions.length < 3) {
    actions.push({
      id: 'switch_to_folded',
      label: '切换为 Folded（保留零点）',
      patch: { topology: 'folded' },
    })
  }

  const capacityHint =
    topology === 'ct'
      ? `${label} 在 N=${spec.order} 时最大有限传输零点容量为 ${capacity}（CT 共享端点三元组）`
      : `${label} 在 N=${spec.order} 时最大有限传输零点容量为 ${capacity}`
  return {
    code: `${topology}_tz_capacity` as SynthTopologyConstraint['code'],
    label,
    maxTz: capacity,
    tzCount,
    ...(raisedOrder !== null && raisedOrder <= 16 ? { suggestedOrder: raisedOrder } : {}),
    message: `${capacityHint}，当前设置 ${tzCount} 个零点不可精确实现；请保留 ${capacity} 个零点、升阶或切换拓扑`,
    actions,
  }
}

/**
 * Normalize a partial spec update so order, topology, prototype, and transmission zeros
 * stay mutually consistent without forcing manual TZ deletion/addition:
 *  - Switching to zero-free `inline` automatically clears finite transmission zeros.
 *  - Switching from 0 TZs to any zero-capable cross-coupled topology automatically adds
 *    default TZs according to the exact topology capacity (1 × +j1.5 when capacity == 1,
 *    symmetric ±j1.5 pair when capacity >= 2), switches prototype to generalized_chebyshev,
 *    and ensures order meets the topology minimum/parity constraint.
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
        const capacity = getTopologyTzCapacity(next.topology, next.order)
        if (capacity === 1) {
          next.transmission_zeros = [{ real: 0, imag: 1.5 }]
        } else if (capacity >= 2) {
          next.transmission_zeros = createDefaultAutoTzPair()
        } else {
          next.transmission_zeros = []
        }
        if (
          next.transmission_zeros.length > 0 &&
          !explicitProto &&
          next.prototype !== 'generalized_chebyshev'
        ) {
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

function cloneTransmissionZeros(
  tzs: FilterSpec['transmission_zeros'],
): FilterSpec['transmission_zeros'] {
  return tzs.map((tz) => ({ real: tz.real, imag: tz.imag }))
}

function cloneOrderMemory(memory: OrderExcursionMemory): OrderExcursionMemory {
  return {
    topology: memory.topology,
    transmission_zeros: cloneTransmissionZeros(memory.transmission_zeros),
  }
}

function tryRestoreOrderMemory(
  nextSpec: FilterSpec,
  memory: OrderExcursionMemory,
): { spec: FilterSpec; memory: OrderExcursionMemory | null } | null {
  if (nextSpec.order < 3) return null
  const restoredTzs = cloneTransmissionZeros(memory.transmission_zeros)
  const candidate: FilterSpec = {
    ...nextSpec,
    topology: memory.topology,
    transmission_zeros: restoredTzs,
  }
  if (
    restoredTzs.length > 0 &&
    (candidate.prototype === 'chebyshev' || candidate.prototype === 'butterworth')
  ) {
    candidate.prototype = 'generalized_chebyshev'
  }
  if (validateSynthSpecPreflight(candidate) === null) {
    return { spec: candidate, memory: null }
  }
  // Topology minimum/parity may not be met yet (e.g. CQ at N=3): keep memory pending
  // so the next drag step that satisfies constraints restores it smoothly.
  const capacity = getTopologyTzCapacity(memory.topology, candidate.order)
  const trimmed: FilterSpec = {
    ...candidate,
    transmission_zeros: restoredTzs.slice(0, Math.max(0, capacity)),
  }
  if (validateSynthSpecPreflight(trimmed) === null) {
    return { spec: trimmed, memory: null }
  }
  return null
}

/**
 * Spec normalizer with transient low-order ("order slider passes N<=2") memory:
 * when the order dips to N<=2, normalizeSpecPatch temporarily switches to inline
 * with zero TZs; dragging back to N>=3 restores the user's remembered topology
 * and transmission zeros instead of silently destroying them.
 */
export function normalizeSpecPatchWithOrderMemory(
  prevSpec: FilterSpec,
  patch: Partial<FilterSpec>,
  memory: OrderExcursionMemory | null,
): { spec: FilterSpec; memory: OrderExcursionMemory | null } {
  const nextSpec = normalizeSpecPatch(prevSpec, patch)
  let nextMemory: OrderExcursionMemory | null = memory ? cloneOrderMemory(memory) : null
  const explicitTzs = patch.transmission_zeros !== undefined
  const explicitTopo = patch.topology !== undefined
  const explicitOrder = patch.order !== undefined

  if (explicitTzs || explicitTopo) {
    nextMemory =
      nextSpec.order >= 3
        ? {
            topology: nextSpec.topology,
            transmission_zeros: cloneTransmissionZeros(nextSpec.transmission_zeros),
          }
        : null
    return { spec: nextSpec, memory: nextMemory }
  }

  if (!explicitOrder) {
    return { spec: nextSpec, memory: nextMemory }
  }

  if (nextSpec.order <= 2) {
    if (prevSpec.order >= 3 && nextMemory === null) {
      nextMemory = {
        topology: prevSpec.topology,
        transmission_zeros: cloneTransmissionZeros(prevSpec.transmission_zeros),
      }
    }
    return { spec: nextSpec, memory: nextMemory }
  }

  if (nextMemory) {
    const restored = tryRestoreOrderMemory(nextSpec, nextMemory)
    if (restored) return restored
  }

  // Topology coerced during an order-only drag (e.g. CQ N=4 -> N=3 folded):
  // remember the previous deliberate topology/TZs for a smooth drag-back.
  if (nextSpec.topology !== prevSpec.topology && prevSpec.order >= 3 && nextMemory === null) {
    nextMemory = {
      topology: prevSpec.topology,
      transmission_zeros: cloneTransmissionZeros(prevSpec.transmission_zeros),
    }
  }

  return { spec: nextSpec, memory: nextMemory }
}

export function validateSynthSpecPreflight(spec: FilterSpec): SynthTopologyConstraint | null {
  const topo = spec.topology
  const tzCount = spec.transmission_zeros.length

  const raiseAction = (order: number, labelPrefix = '升至'): SynthFixAction => ({
    id: `raise_order_${order}`,
    label: `${labelPrefix} N=${order}`,
    patch: { order },
  })
  const switchFoldedAction: SynthFixAction = {
    id: 'switch_to_folded',
    label: '切换 Folded',
    patch: { topology: 'folded' },
  }

  if (topo === 'inline' && tzCount > 0) {
    return {
      code: 'inline_tz',
      label: 'Inline 直连',
      maxTz: 0,
      tzCount,
      message: `Inline 直连拓扑不支持传输零点（当前 ${tzCount} 个）；请清空零点或切换为可带零点拓扑`,
      actions: [
        {
          id: 'clear_tz',
          label: '清空传输零点',
          patch: { transmission_zeros: [] },
        },
        {
          id: 'switch_to_folded',
          label: '切换为 Folded（保留零点）',
          patch: { topology: 'folded' },
        },
      ],
    }
  }

  if (topo === 'ct' && spec.order < 3) {
    const suggestedOrder = 3
    return {
      code: 'ct_order',
      label: 'CT 三元组',
      minOrder: 3,
      evenOnly: false,
      suggestedOrder,
      message: `CT 三元组拓扑要求阶数 N ≥ 3（当前 N=${spec.order} 不支持）`,
      actions: [
        raiseAction(suggestedOrder),
        switchFoldedAction,
        {
          id: 'switch_to_inline',
          label: '切换为 Inline',
          patch: { topology: 'inline' },
        },
      ],
    }
  }
  if (topo === 'box' && (spec.order < 4 || spec.order % 2 !== 0)) {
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
      actions: [
        raiseAction(suggestedOrder),
        {
          id: 'switch_to_cq',
          label: '切换为 CQ 四元组',
          patch: { topology: 'cq', order: Math.max(4, spec.order) },
        },
        switchFoldedAction,
      ],
    }
  }
  if (topo === 'extended_box' && (spec.order < 6 || spec.order % 2 !== 0)) {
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
      actions: [raiseAction(suggestedOrder), switchFoldedAction],
    }
  }
  if (topo === 'cq' && spec.order < 4) {
    const suggestedOrder = 4
    return {
      code: 'cq_order',
      label: 'CQ 四元组',
      minOrder: 4,
      evenOnly: false,
      suggestedOrder,
      message: `CQ 四元组拓扑要求阶数 N ≥ 4（当前 N=${spec.order} 不支持）`,
      actions: [
        raiseAction(suggestedOrder),
        switchFoldedAction,
        {
          id: 'switch_to_ct',
          label: '切换为 CT 三元组',
          patch: { topology: 'ct', order: Math.max(3, spec.order) },
        },
      ],
    }
  }
  if (topo === 'cul_de_sac' && (spec.order < 4 || spec.order % 2 !== 0)) {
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
      actions: [
        raiseAction(suggestedOrder),
        {
          id: 'switch_to_cq',
          label: '切换为 CQ 四元组',
          patch: { topology: 'cq', order: Math.max(4, spec.order) },
        },
        switchFoldedAction,
      ],
    }
  }

  if (topo === 'ct' || topo === 'cq' || topo === 'box' || topo === 'extended_box' || topo === 'cul_de_sac') {
    const capacity = getTopologyTzCapacity(topo, spec.order)
    if (tzCount > capacity) {
      return buildCapacityConstraint(spec, topo, capacity)
    }
  }

  if (tzCount > spec.order) {
    return {
      code: 'tz_exceeds_order',
      label: '传输零点超限',
      maxTz: spec.order,
      tzCount,
      message: `传输零点数 (${tzCount}) 超过滤波器阶数 N=${spec.order}，请移除多余零点或提高阶数`,
      actions: [
        makeTrimTzAction(spec.transmission_zeros, spec.order) ?? {
          id: 'clear_tz',
          label: '清空传输零点',
          patch: { transmission_zeros: [] },
        },
      ],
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

export const EMPTY_DISMISSED_STALE_STAGES: Record<WorkflowStage, boolean> = {
  synth: false,
  em: false,
  hfss: false,
  debug: false,
  analysis: false,
}

type StaleStagesRecord = Record<WorkflowStage, string | null>

/** Shallow-merge stale stages while reusing the previous object when nothing changed. */
export function mergeStaleStages(
  prev: StaleStagesRecord,
  patch: Partial<StaleStagesRecord>,
): StaleStagesRecord {
  for (const key of Object.keys(patch) as WorkflowStage[]) {
    if (prev[key] !== patch[key]) {
      return { ...prev, ...patch }
    }
  }
  return prev
}

/** Replace stale stages wholesale, reusing `prev` when all five values are identical. */
export function reuseEqualStaleStages(
  prev: StaleStagesRecord,
  next: StaleStagesRecord,
): StaleStagesRecord {
  return mergeStaleStages(prev, next)
}

type DismissedStaleStagesRecord = Record<WorkflowStage, boolean>

/** Shallow-merge dismissal flags, reusing `prev` when no flag actually changed. */
export function mergeDismissedStaleStages(
  prev: DismissedStaleStagesRecord,
  patch: Partial<DismissedStaleStagesRecord>,
): DismissedStaleStagesRecord {
  for (const key of Object.keys(patch) as WorkflowStage[]) {
    if (prev[key] !== patch[key]) {
      return { ...prev, ...patch }
    }
  }
  return prev
}

export const DEFAULT_SPEC_MODE_BY_STAGE: Record<WorkflowStage, SpecPanelMode> = {
  synth: 'pinned',
  em: 'rail',
  hfss: 'rail',
  debug: 'rail',
  analysis: 'rail',
}

function fingerprintNumber(v: number): number | null {
  return Number.isFinite(v) ? Number(v.toFixed(6)) : null
}

/**
 * Stable design fingerprint covering electrical spec + coupling matrix so cached
 * EM/ASM/live-tune/CME/CAT results from an old design can never silently mix into
 * a new design's geometry export or formal sign-off pack.
 */
export function computeDesignFingerprint(
  spec: FilterSpec,
  matrix: number[][] | null | undefined,
): string {
  const unloadedQ = Array.isArray(spec.unloaded_q)
    ? spec.unloaded_q.map((v) => fingerprintNumber(v))
    : typeof spec.unloaded_q === 'number'
      ? fingerprintNumber(spec.unloaded_q)
      : null
  return JSON.stringify([
    spec.filter_type,
    spec.prototype,
    spec.order,
    fingerprintNumber(spec.return_loss_db),
    fingerprintNumber(spec.stopband_attenuation_db),
    fingerprintNumber(spec.center_freq_mhz),
    fingerprintNumber(spec.bandwidth_mhz),
    unloadedQ,
    spec.topology,
    spec.transmission_zeros.map((tz) => [fingerprintNumber(tz.real), fingerprintNumber(tz.imag)]),
    computeMatrixSignature(matrix ?? null),
  ])
}

/** True iff a cached result was produced for the exact current design fingerprint. */
export function isOriginSigFresh(
  originSig: string | null | undefined,
  currentFingerprint: string,
): boolean {
  return typeof originSig === 'string' && originSig.length > 0 && originSig === currentFingerprint
}

export interface FreshDesignDataSnapshot {
  emSmData: Record<string, unknown> | null
  planarAsmConverged: FilterWorkbenchState['planarAsmConverged']
  emLiveTuneOverrides: FilterWorkbenchState['emLiveTuneOverrides']
  cmeResultData: Record<string, unknown> | null
  catSessionData: Record<string, unknown> | null
}

/**
 * Select ONLY the cached EM/ASM/live-tune/CME/CAT results whose origin fingerprint matches the
 * current electrical spec + matrix. Stale results are returned as null/empty and can never leak
 * silently into geometry exports or formal sign-off packs, even after dismissing a stale banner.
 */
export function selectFreshDesignData(
  state: Pick<
    FilterWorkbenchState,
    | 'spec'
    | 'activeMatrix'
    | 'emSmData'
    | 'emSmDataOriginSig'
    | 'planarAsmConverged'
    | 'planarAsmConvergedOriginSig'
    | 'emLiveTuneOverrides'
    | 'emLiveTuneOverridesOriginSig'
    | 'cmeResultData'
    | 'cmeResultDataOriginSig'
    | 'catSessionData'
    | 'catSessionDataOriginSig'
  >,
): FreshDesignDataSnapshot {
  const currentFingerprint = computeDesignFingerprint(state.spec, state.activeMatrix)
  return {
    emSmData: isOriginSigFresh(state.emSmDataOriginSig, currentFingerprint)
      ? state.emSmData
      : null,
    planarAsmConverged: isOriginSigFresh(
      state.planarAsmConvergedOriginSig,
      currentFingerprint,
    )
      ? state.planarAsmConverged
      : null,
    emLiveTuneOverrides: isOriginSigFresh(
      state.emLiveTuneOverridesOriginSig,
      currentFingerprint,
    )
      ? state.emLiveTuneOverrides
      : { ...EMPTY_LIVE_TUNE_OVERRIDES },
    cmeResultData: isOriginSigFresh(state.cmeResultDataOriginSig, currentFingerprint)
      ? state.cmeResultData
      : null,
    catSessionData: isOriginSigFresh(state.catSessionDataOriginSig, currentFingerprint)
      ? state.catSessionData
      : null,
  }
}

/** Canonical request fingerprint for single-flight synthesis coalescing. */
export function computeSynthRequestKey(
  spec: FilterSpec,
  predistortQu: number | null,
  numPoints: number,
  spanFactor: number,
): string {
  return JSON.stringify({
    spec: {
      filter_type: spec.filter_type,
      prototype: spec.prototype,
      order: spec.order,
      return_loss_db: spec.return_loss_db,
      stopband_attenuation_db: spec.stopband_attenuation_db,
      center_freq_mhz: spec.center_freq_mhz,
      bandwidth_mhz: spec.bandwidth_mhz,
      unloaded_q: spec.unloaded_q,
      transmission_zeros: spec.transmission_zeros,
      topology: spec.topology,
    },
    predistortQu,
    numPoints,
    spanFactor,
  })
}

export function currentExportMatrix(state: FilterWorkbenchState) {
  if (state.staleStages.synth || state.isSynthesizing) return null
  return state.activeMatrix?.length === state.spec.order + 2 ? state.activeMatrix : null
}

export function formatSnapshotMetaShort(
  meta: NonNullable<SnapshotCurve['specMeta']>,
): string {
  const f0 =
    meta.centerFreqMhz >= 1000
      ? `${(meta.centerFreqMhz / 1000).toFixed(meta.centerFreqMhz % 1000 === 0 ? 0 : 2)}G`
      : `${Number(meta.centerFreqMhz.toFixed(2))}M`
  const bw = `${Number(meta.bandwidthMhz.toFixed(2))}M`
  return `N${meta.order} · ${f0} · BW${bw} · ${String(meta.topology).toUpperCase()}`
}

export function formatSnapshotLegendLabel(snap: SnapshotCurve): string {
  if (!snap.specMeta) return snap.label
  return `${snap.label} [${formatSnapshotMetaShort(snap.specMeta)}]`
}

export function createSnapshotCurve(
  response: FrequencyResponse,
  spec: Pick<
    FilterSpec,
    'name' | 'order' | 'center_freq_mhz' | 'bandwidth_mhz' | 'topology'
  >,
  index: number,
  label?: string,
  createdAt: number = Date.now(),
): SnapshotCurve {
  return {
    id: `snap-${createdAt}-${index}`,
    label: label ?? `${spec.name} #${index + 1}`,
    color: SNAPSHOT_COLORS[index % SNAPSHOT_COLORS.length],
    freq_mhz: [...response.freq_mhz],
    s11_db: [...response.s11_db],
    s21_db: [...response.s21_db],
    group_delay_ns: [...response.group_delay_ns],
    specMeta: {
      order: spec.order,
      centerFreqMhz: spec.center_freq_mhz,
      bandwidthMhz: spec.bandwidth_mhz,
      topology: spec.topology,
      createdAt,
    },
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
