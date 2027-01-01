import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { computeCatDesignSignature } from '../lib/catDesignSignature'
import { computeCavityPreviewSignature } from '../lib/emPreviewSignature'
import { formatSemanticFocusLabel } from '../components/viewer3d/cameraAndFocus'
import { DEFAULT_CAVITY_CONFIG, type CavityDesignConfig } from '../store/cavityInvariants'
import {
  EMPTY_DISMISSED_STALE_STAGES,
  EMPTY_STALE_STAGES,
  MAX_SNAPSHOTS,
  createSnapshotCurve,
  formatSnapshotMetaShort,
  mergeStaleStages,
} from '../store/filterStore/helpers'
import { useFilterStore } from '../store/useFilterStore'
import type {
  BenchmarkCase,
  FilterSpec,
  FrequencyResponse,
  LocalSensitivityData,
  LocalSensitivityItem,
} from '../types/filter'

const INITIAL_SNAPSHOT = useFilterStore.getState()

const MAT4 = [
  [0, 1.03, 0, 0, 0, 0],
  [1.03, 0, 0.91, 0, 0, 0],
  [0, 0.91, 0, 0.7, 0, 0],
  [0, 0, 0.7, 0, 0.91, 0],
  [0, 0, 0, 0.91, 0, 1.03],
  [0, 0, 0, 0, 1.03, 0],
]

const TZ_PAIR = [
  { real: 0, imag: -1.5 },
  { real: 0, imag: 1.5 },
]

function makeResponse(): FrequencyResponse {
  const n = 11
  const freq = Array.from({ length: n }, (_, i) => 2300 + i * 20)
  return {
    freq_mhz: freq,
    omega_norm: freq.map((f) => (f - 2400) / 50),
    s11_db: freq.map((f) => (f >= 2350 && f <= 2450 ? -22 : -1)),
    s21_db: freq.map((f) => (f >= 2350 && f <= 2450 ? -0.4 : -45)),
    s22_db: freq.map((f) => (f >= 2350 && f <= 2450 ? -22 : -1)),
    s11_re: freq.map(() => 0.05),
    s11_im: freq.map(() => 0.01),
    s21_re: freq.map(() => 0.95),
    s21_im: freq.map(() => 0.02),
    s11_phase_deg: freq.map(() => 10),
    s21_phase_deg: freq.map((f) => -(f - 2400)),
    group_delay_ns: freq.map(() => 5),
  }
}

function makeSensitivity(): LocalSensitivityData {
  const item: LocalSensitivityItem = {
    param_key: 'M12',
    label: 'M1,2',
    kind: 'main_coupling',
    row: 1,
    col: 2,
    nominal_value: 0.91,
    ds11_db_per_m: 1,
    ds21_db_per_m: 1,
    ds11_mag_per_m: 1,
    ds21_mag_per_m: 1,
    step_desc: 'Δg',
    step_ds11_db: 0.2,
    step_ds21_db: 0.1,
    step_ds11_mag: 0.02,
    step_ds21_mag: 0.01,
    score: 1,
    share_pct: 80,
    tuning_hint: 'test',
    target_3d: { kind: 'coupling', pair: [1, 2] },
  }
  return {
    freq_mhz: 2400,
    omega_norm: 0,
    target_param: 's11',
    s11_db: -22,
    s21_db: -0.4,
    s11_mag: 0.08,
    s21_mag: 0.95,
    top_label: 'M1,2',
    summary: 'test',
    items: [item],
  }
}

function makeSynthEnvelope(order: number, topology: string) {
  const dim = order + 2
  const matrix = Array.from({ length: dim }, (_, r) =>
    Array.from({ length: dim }, (_, c) => (r === c ? 0 : r + c === 1 ? 1.0 : 0)),
  )
  const labels = ['S', ...Array.from({ length: order }, (_, i) => `R${i + 1}`), 'L']
  const resp = makeResponse()
  return new Response(
    JSON.stringify({
      ok: true,
      data: {
        matrix: {
          order,
          topology,
          node_labels: labels,
          matrix,
          provenance: [],
          signature: null,
          topology_graph: null,
        },
        polynomials: {
          prototype: 'generalized_chebyshev',
          eps: 0.1,
          eps_r: 1,
          reflection_zeros: [],
          transmission_zeros: [],
          poles: [],
        },
        response: resp,
        realized_topology: topology,
        target_met: true,
      },
      diagnostics: { iterations: 0, residual: 0, elapsed_ms: 5, warnings: [] },
    }),
    { status: 200, headers: { 'Content-Type': 'application/json' } },
  )
}

describe('Wave C interaction guards', () => {
  beforeEach(() => {
    useFilterStore.setState(INITIAL_SNAPSHOT, true)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('CAT design signature invalidates on zero/RL/matrix/filterKind/screw diameter changes and is key-order stable', () => {
    const spec = useFilterStore.getState().spec
    const base = {
      spec: {
        ...spec,
        order: 4,
        center_freq_mhz: 2400,
        bandwidth_mhz: 100,
        topology: 'cq' as const,
        return_loss_db: 20,
        transmission_zeros: TZ_PAIR,
      },
      filterKind: 'coaxial_cavity',
      refMatrix: MAT4,
      tuningScrewDiametersByCavity: { 1: 3.0, 2: 3.0 },
      irisScrewDiametersByPair: { '1-2': 2.5 },
      tuningScrewDiameterMm: 3.0,
      irisScrewDiameterMm: null,
      projectImportNonce: 0,
    }
    const baseSig = computeCatDesignSignature(base)
    // Same values with different map insertion order must match.
    expect(
      computeCatDesignSignature({
        ...base,
        tuningScrewDiametersByCavity: { 2: 3.0, 1: 3.0 },
      }),
    ).toBe(baseSig)

    const mutatedMatrix = MAT4.map((row) => [...row])
    mutatedMatrix[1][2] = mutatedMatrix[2][1] = 0.88

    const variants = [
      { spec: { ...base.spec, transmission_zeros: [{ real: 0, imag: -1.2 }, { real: 0, imag: 1.2 }] } },
      { spec: { ...base.spec, return_loss_db: 24 } },
      { refMatrix: mutatedMatrix },
      { filterKind: 'waveguide_iris' },
      { tuningScrewDiametersByCavity: { 1: 3.5, 2: 3.0 } },
      { irisScrewDiametersByPair: { '1-2': 3.0 } },
      { projectImportNonce: 1 },
    ]
    for (const patch of variants) {
      expect(computeCatDesignSignature({ ...base, ...patch })).not.toBe(baseSig)
    }
  })

  it('formats honest unmatched-3D focus labels when matchedCount is 0 and keeps matched wording otherwise', () => {
    const unmatched = formatSemanticFocusLabel(
      { kind: 'resonator', index: 2 },
      0,
      'coaxial_cavity',
    )
    expect(unmatched).toBe('未匹配到对应 3D 部件: R2 谐振腔')
    expect(unmatched).not.toContain('已联动定位')
    expect(
      formatSemanticFocusLabel({ kind: 'coupling', pair: [1, 4] }, 0, 'microstrip_hairpin'),
    ).toBe('未匹配到对应 3D 部件: M1,4 交叉耦合')
    expect(
      formatSemanticFocusLabel({ kind: 'port', index: 1 }, 1, 'coaxial_cavity'),
    ).toBe('已联动定位: Port 1 端口')
  })

  it('stores snapshot specMeta, blocks stale/synthesizing snapshots with a prompt, enforces max cap and supports clear-all', () => {
    const response = makeResponse()
    const spec: FilterSpec = {
      ...INITIAL_SNAPSHOT.spec,
      name: 'WaveC_Snap',
      order: 4,
      topology: 'cq',
      center_freq_mhz: 2400,
      bandwidth_mhz: 100,
      return_loss_db: 20,
      transmission_zeros: TZ_PAIR,
    }
    useFilterStore.setState({
      response,
      spec,
      staleStages: { ...EMPTY_STALE_STAGES },
      dismissedStaleStages: { ...EMPTY_DISMISSED_STALE_STAGES },
      isSynthesizing: false,
      snapshots: [],
      toasts: [],
    })

    useFilterStore.getState().addSnapshot('baseline')
    let st = useFilterStore.getState()
    expect(st.snapshots).toHaveLength(1)
    const snap = st.snapshots[0]
    expect(snap.label).toBe('baseline')
    expect(snap.specMeta).toMatchObject({
      order: 4,
      centerFreqMhz: 2400,
      bandwidthMhz: 100,
      topology: 'cq',
    })
    expect(snap.specMeta?.createdAt).toBeGreaterThan(0)
    expect(formatSnapshotMetaShort(snap.specMeta!)).toContain('N4')
    expect(formatSnapshotMetaShort(snap.specMeta!)).toContain('CQ')

    // Editing the spec sets staleStages.synth -> blocked + warning prompt.
    useFilterStore.getState().setSpec({ return_loss_db: 22 })
    st = useFilterStore.getState()
    expect(st.staleStages.synth).toBeTruthy()
    useFilterStore.getState().addSnapshot('should_not_exist')
    st = useFilterStore.getState()
    expect(st.snapshots).toHaveLength(1)
    expect(st.toasts.some((t) => t.level === 'warning' && t.message.includes('已过期'))).toBe(true)

    // Synthesizing in-flight -> also blocked.
    useFilterStore.setState({
      isSynthesizing: true,
      staleStages: { ...EMPTY_STALE_STAGES },
      toasts: [],
    })
    useFilterStore.getState().addSnapshot('also_blocked')
    st = useFilterStore.getState()
    expect(st.snapshots).toHaveLength(1)
    expect(st.toasts.some((t) => t.level === 'warning' && t.message.includes('正在综合'))).toBe(true)

    // Reach the cap, then extra snapshot is rejected with warning prompt.
    useFilterStore.setState({
      isSynthesizing: false,
      staleStages: { ...EMPTY_STALE_STAGES },
      toasts: [],
    })
    for (let i = 1; i < MAX_SNAPSHOTS; i += 1) {
      useFilterStore.getState().addSnapshot(`snap_${i}`)
    }
    st = useFilterStore.getState()
    expect(st.snapshots).toHaveLength(MAX_SNAPSHOTS)
    expect(st.snapshots.every((sn) => Boolean(sn.specMeta))).toBe(true)
    useFilterStore.getState().addSnapshot('overflow')
    st = useFilterStore.getState()
    expect(st.snapshots).toHaveLength(MAX_SNAPSHOTS)
    expect(
      st.toasts.some((t) => t.level === 'warning' && t.message.includes('上限')),
    ).toBe(true)

    // Arbitrary (including oldest) snapshot deletion + clear all.
    const firstId = st.snapshots[0].id
    useFilterStore.getState().removeSnapshot(firstId)
    st = useFilterStore.getState()
    expect(st.snapshots).toHaveLength(MAX_SNAPSHOTS - 1)
    expect(st.snapshots.some((sn) => sn.id === firstId)).toBe(false)
    useFilterStore.getState().clearSnapshots()
    expect(useFilterStore.getState().snapshots).toHaveLength(0)

    // createSnapshotCurve is pure & labels metadata consistently.
    const direct = createSnapshotCurve(response, spec, 2, 'pure', 123456)
    expect(direct.id).toBe('snap-123456-2')
    expect(direct.specMeta).toEqual({
      order: 4,
      centerFreqMhz: 2400,
      bandwidthMhz: 100,
      topology: 'cq',
      createdAt: 123456,
    })
  })

  it('loadBenchmark resets old snapshots and plot markers and clears stale local sensitivity', async () => {
    const response = makeResponse()
    const spec = INITIAL_SNAPSHOT.spec
    useFilterStore.setState({
      response,
      spec,
      staleStages: { ...EMPTY_STALE_STAGES },
      snapshots: [createSnapshotCurve(response, spec, 0, 'old_snap')],
      plotMarkers: [{ id: 1, freqMhz: 2400 }],
      localSensitivity: makeSensitivity(),
      benchmarks: [
        {
          id: 'bm-5',
          title: 'Benchmark 5',
          reference: 'ref',
          description: 'desc',
          spec: {
            ...spec,
            name: 'Loaded_Benchmark',
            prototype: 'generalized_chebyshev',
            order: 5,
            topology: 'ct',
            center_freq_mhz: 2000,
            bandwidth_mhz: 80,
            return_loss_db: 22,
            transmission_zeros: [{ real: 0, imag: 1.5 }],
          },
          targets: {},
        } as unknown as BenchmarkCase,
      ],
    })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => makeSynthEnvelope(5, 'ct')),
    )
    await useFilterStore.getState().loadBenchmark('bm-5')
    const st = useFilterStore.getState()
    expect(st.spec.name).toBe('Loaded_Benchmark')
    expect(st.spec.order).toBe(5)
    expect(st.snapshots).toEqual([])
    expect(st.plotMarkers).toEqual([])
    expect(st.localSensitivity).toBeNull()
    expect(st.orderExcursionMemory).toBeNull()
  })

  it('clears stale localSensitivity on setSpec and updateMatrixCell', () => {
    const spec = INITIAL_SNAPSHOT.spec
    useFilterStore.setState({
      spec,
      activeMatrix: MAT4.map((r) => [...r]),
      goldenResult: {
        order: 4,
        topology: 'cq',
        node_labels: ['S', '1', '2', '3', '4', 'L'],
        matrix: MAT4.map((r) => [...r]),
        provenance: [],
        signature: null,
        topology_graph: null,
      },
      localSensitivity: makeSensitivity(),
    })
    useFilterStore.getState().updateMatrixCell(1, 2, 0.85)
    expect(useFilterStore.getState().localSensitivity).toBeNull()
    expect(useFilterStore.getState().activeMatrix?.[1][2]).toBe(0.85)

    useFilterStore.setState({ localSensitivity: makeSensitivity() })
    useFilterStore.getState().setSpec({ center_freq_mhz: 2450 })
    expect(useFilterStore.getState().localSensitivity).toBeNull()
  })

  it('reuses staleStages (and dismissal flags) object references when values are shallow-equal', () => {
    const before = useFilterStore.getState()
    const initialStale = before.staleStages

    useFilterStore.getState().setEmLiveTuneOverrides({ perScrewDepths: [1, 1, 1, 1] })
    const afterFirst = useFilterStore.getState()
    const stale1 = afterFirst.staleStages
    expect(stale1).not.toBe(initialStale)
    expect(stale1.hfss).toBeTruthy()
    expect(stale1.debug).toBeTruthy()

    // Second tick with identical stale messages must keep the exact same refs.
    useFilterStore.getState().setEmLiveTuneOverrides({ perScrewDepths: [1.1, 1, 1, 0.9] })
    const afterSecond = useFilterStore.getState()
    expect(afterSecond.staleStages).toBe(stale1)
    expect(afterSecond.dismissedStaleStages).toBe(afterFirst.dismissedStaleStages)

    // markDownstreamStale with identical reason reuses the object too.
    const staleDebug = stale1.debug as string
    useFilterStore.getState().markDownstreamStale('hfss', staleDebug)
    expect(useFilterStore.getState().staleStages).toBe(stale1)

    // Pure merge helper semantics.
    const merged = mergeStaleStages(stale1, { hfss: stale1.hfss })
    expect(merged).toBe(stale1)
    const changed = mergeStaleStages(stale1, { hfss: 'new reason' })
    expect(changed).not.toBe(stale1)
    expect(changed.hfss).toBe('new reason')

    // clearEmLiveTuneOverrides sets different messages once, then reuses on repeat.
    useFilterStore.getState().clearEmLiveTuneOverrides()
    const staleCleared = useFilterStore.getState().staleStages
    expect(staleCleared).not.toBe(stale1)
    useFilterStore.getState().clearEmLiveTuneOverrides()
    expect(useFilterStore.getState().staleStages).toBe(staleCleared)
  })

  it('remembers topology/TZs when the order slider transiently passes N<=2 and restores them on drag-back', () => {
    useFilterStore.setState({
      spec: {
        ...INITIAL_SNAPSHOT.spec,
        order: 4,
        topology: 'cq',
        prototype: 'generalized_chebyshev',
        transmission_zeros: TZ_PAIR,
      },
      orderExcursionMemory: null,
    })

    // Direct 4 -> 2 -> 4 excursion
    useFilterStore.getState().setSpec({ order: 2 })
    let st = useFilterStore.getState()
    expect(st.spec.order).toBe(2)
    expect(st.spec.topology).toBe('inline')
    expect(st.spec.transmission_zeros).toEqual([])
    expect(st.orderExcursionMemory?.topology).toBe('cq')

    useFilterStore.getState().setSpec({ order: 4 })
    st = useFilterStore.getState()
    expect(st.spec.order).toBe(4)
    expect(st.spec.topology).toBe('cq')
    expect(st.spec.transmission_zeros).toEqual(TZ_PAIR)
    expect(st.orderExcursionMemory).toBeNull()

    // Full scrub 4 -> 3 -> 2 -> 3 -> 4 still restores the original CQ design
    useFilterStore.setState({
      spec: {
        ...INITIAL_SNAPSHOT.spec,
        order: 4,
        topology: 'cq',
        prototype: 'generalized_chebyshev',
        transmission_zeros: TZ_PAIR,
      },
      orderExcursionMemory: null,
    })
    useFilterStore.getState().setSpec({ order: 3 })
    st = useFilterStore.getState()
    expect(st.spec.order).toBe(3)
    expect(st.orderExcursionMemory?.topology).toBe('cq')

    useFilterStore.getState().setSpec({ order: 2 })
    st = useFilterStore.getState()
    expect(st.spec.topology).toBe('inline')
    expect(st.spec.transmission_zeros).toEqual([])
    expect(st.orderExcursionMemory?.topology).toBe('cq')

    useFilterStore.getState().setSpec({ order: 3 })
    st = useFilterStore.getState()
    // CQ needs N>=4, so memory stays pending and the fallback stays valid.
    expect(st.orderExcursionMemory?.topology).toBe('cq')

    useFilterStore.getState().setSpec({ order: 4 })
    st = useFilterStore.getState()
    expect(st.spec.topology).toBe('cq')
    expect(st.spec.transmission_zeros).toEqual(TZ_PAIR)
    expect(st.orderExcursionMemory).toBeNull()
  })

  it('ignores screw-depth-only cavity fields in preview signature but reacts to geometry changes', () => {
    const base = { ...DEFAULT_CAVITY_CONFIG } as CavityDesignConfig
    const baseSig = computeCavityPreviewSignature(base)
    expect(
      computeCavityPreviewSignature({
        ...base,
        irisScrewDepthsByPair: { '1-2': 1.2 },
        irisCouplingScrewDepthMm: 1.5,
      }),
    ).toBe(baseSig)
    expect(
      computeCavityPreviewSignature({
        ...base,
        irisWidthsByPair: { '1-2': 8.5 },
      }),
    ).not.toBe(baseSig)
    expect(
      computeCavityPreviewSignature({
        ...base,
        irisScrewDiametersByPair: { '1-2': 3.5 },
      }),
    ).not.toBe(baseSig)
  })
})
