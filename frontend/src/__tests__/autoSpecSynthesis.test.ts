import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  getTopologyTzCapacity,
  normalizeSpecPatch,
  useFilterStore,
  validateSynthSpecPreflight,
} from '../store/useFilterStore'
import type { FilterSpec } from '../types/filter'

const INITIAL_SNAPSHOT = useFilterStore.getState()

function tzPair() {
  return [
    { real: 0, imag: -1.5 },
    { real: 0, imag: 1.5 },
  ]
}

function makeSpec(overrides: Partial<FilterSpec> = {}): FilterSpec {
  return {
    ...useFilterStore.getState().spec,
    prototype: 'generalized_chebyshev',
    order: 4,
    topology: 'cq',
    transmission_zeros: tzPair(),
    ...overrides,
  }
}

function makeSynthEnvelope(opts: {
  order: number
  topology: string
  realized_topology?: string
  target_met?: boolean
  max_s_error?: number
  warnings?: string[]
}) {
  const dim = opts.order + 2
  const matrix = Array.from({ length: dim }, (_, r) =>
    Array.from({ length: dim }, (_, c) => (r === c ? 0 : r + c === 1 ? 1.0 : 0)),
  )
  const labels = ['S', ...Array.from({ length: opts.order }, (_, i) => `R${i + 1}`), 'L']
  return new Response(
    JSON.stringify({
      ok: true,
      data: {
        matrix: {
          order: opts.order,
          topology: opts.topology,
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
        response: {
          freq_mhz: [2300, 2400, 2500],
          omega_norm: [-1, 0, 1],
          s11_db: [-1, -20, -1],
          s21_db: [-20, -0.5, -20],
          s22_db: [-1, -20, -1],
          s11_re: [],
          s11_im: [],
          s21_re: [],
          s21_im: [],
          s11_phase_deg: [],
          s21_phase_deg: [],
          group_delay_ns: [],
        },
        ...(opts.realized_topology !== undefined
          ? { realized_topology: opts.realized_topology }
          : {}),
        ...(opts.target_met !== undefined ? { target_met: opts.target_met } : {}),
        ...(opts.max_s_error !== undefined ? { max_s_error: opts.max_s_error } : {}),
      },
      diagnostics: {
        iterations: 0,
        residual: 0,
        elapsed_ms: 4,
        warnings: opts.warnings ?? [],
      },
    }),
    { status: 200, headers: { 'Content-Type': 'application/json' } },
  )
}

describe('Spec auto-normalization for order, topology & transmission zeros', () => {
  beforeEach(() => {
    useFilterStore.getState().setSpec({
      order: 4,
      topology: 'cq',
      prototype: 'generalized_chebyshev',
      transmission_zeros: [
        { real: 0, imag: -1.5 },
        { real: 0, imag: 1.5 },
      ],
    })
  })

  it('clears transmission zeros automatically when switching from TZ topology to inline', () => {
    useFilterStore.getState().setSpec({ topology: 'inline' })
    const spec = useFilterStore.getState().spec
    expect(spec.topology).toBe('inline')
    expect(spec.transmission_zeros).toEqual([])
    expect(validateSynthSpecPreflight(spec)).toBeNull()
  })

  it('adds two symmetric TZs automatically when switching from inline (0 TZs) to a TZ-capable topology', () => {
    useFilterStore.getState().setSpec({ topology: 'inline' })
    expect(useFilterStore.getState().spec.transmission_zeros).toHaveLength(0)

    useFilterStore.getState().setSpec({ topology: 'cq' })
    const cqSpec = useFilterStore.getState().spec
    expect(cqSpec.topology).toBe('cq')
    expect(cqSpec.transmission_zeros).toEqual([
      { real: 0, imag: -1.5 },
      { real: 0, imag: 1.5 },
    ])
    expect(cqSpec.prototype).toBe('generalized_chebyshev')
    expect(validateSynthSpecPreflight(cqSpec)).toBeNull()
  })

  it('bumps order automatically when switching from inline N=3 to extended_box (even N>=6) and adds 2 TZs', () => {
    useFilterStore.getState().setSpec({ order: 3, topology: 'inline', transmission_zeros: [] })
    useFilterStore.getState().setSpec({ topology: 'extended_box' })
    const spec = useFilterStore.getState().spec
    expect(spec.order).toBe(6)
    expect(spec.transmission_zeros).toHaveLength(2)
    expect(validateSynthSpecPreflight(spec)).toBeNull()
  })

  it('adapts topology and trims TZs cleanly when order decreases on cq', () => {
    useFilterStore.getState().setSpec({ order: 3 })
    const n3 = useFilterStore.getState().spec
    expect(n3.order).toBe(3)
    expect(n3.topology).toBe('folded')
    expect(n3.transmission_zeros).toHaveLength(2)
    expect(validateSynthSpecPreflight(n3)).toBeNull()

    useFilterStore.getState().setSpec({ order: 2 })
    const n2 = useFilterStore.getState().spec
    expect(n2.order).toBe(2)
    expect(n2.topology).toBe('inline')
    expect(n2.transmission_zeros).toEqual([])
    expect(validateSynthSpecPreflight(n2)).toBeNull()
  })

  it('preserves explicit transmission_zeros when caller passes them alongside topology', () => {
    const base = useFilterStore.getState().spec
    const customTzs = [{ real: 0, imag: 2.2 }]
    const next = normalizeSpecPatch(
      { ...base, topology: 'inline', transmission_zeros: [] },
      { topology: 'ct', order: 3, transmission_zeros: customTzs },
    )
    expect(next.transmission_zeros).toEqual(customTzs)
  })
})

describe('Topology transmission-zero capacity contract', () => {
  it('computes exact capacity for CT/CQ/Box/ExtBox/CulDeSac/Inline/Folded', () => {
    expect([2, 3, 4, 5, 6, 7, 8, 9, 10].map((n) => getTopologyTzCapacity('ct', n))).toEqual([
      0, 1, 1, 2, 2, 3, 3, 4, 4,
    ])
    expect([3, 4, 7, 8, 11].map((n) => getTopologyTzCapacity('cq', n))).toEqual([
      0, 2, 2, 4, 4,
    ])
    expect([3, 4, 5, 6, 8].map((n) => getTopologyTzCapacity('box', n))).toEqual([
      0, 1, 0, 2, 3,
    ])
    expect([4, 5, 6, 8].map((n) => getTopologyTzCapacity('extended_box', n))).toEqual([
      0, 0, 2, 3,
    ])
    expect([4, 5, 6, 8].map((n) => getTopologyTzCapacity('cul_de_sac', n))).toEqual([
      1, 0, 3, 5,
    ])
    expect([2, 3, 4, 6].map((n) => getTopologyTzCapacity('folded', n))).toEqual([0, 1, 2, 4])
    expect(getTopologyTzCapacity('inline', 6)).toBe(0)
  })

  it('auto-adds exactly one +j1.5 TZ when capacity is 1 (CT N=3/4, Box N=4) and a symmetric pair when capacity >= 2', () => {
    const inline3 = makeSpec({ order: 3, topology: 'inline', prototype: 'chebyshev', transmission_zeros: [] })
    const ct3 = normalizeSpecPatch(inline3, { topology: 'ct' })
    expect(ct3.order).toBe(3)
    expect(ct3.transmission_zeros).toEqual([{ real: 0, imag: 1.5 }])
    expect(ct3.prototype).toBe('generalized_chebyshev')
    expect(validateSynthSpecPreflight(ct3)).toBeNull()

    const inline4 = makeSpec({ order: 4, topology: 'inline', prototype: 'chebyshev', transmission_zeros: [] })
    const ct4 = normalizeSpecPatch(inline4, { topology: 'ct' })
    expect(ct4.transmission_zeros).toEqual([{ real: 0, imag: 1.5 }])
    const box4FromInline3 = normalizeSpecPatch(inline3, { topology: 'box' })
    expect(box4FromInline3.order).toBe(4)
    expect(box4FromInline3.transmission_zeros).toEqual([{ real: 0, imag: 1.5 }])
    expect(validateSynthSpecPreflight(box4FromInline3)).toBeNull()

    const inline5 = makeSpec({ order: 5, topology: 'inline', prototype: 'chebyshev', transmission_zeros: [] })
    const ct5 = normalizeSpecPatch(inline5, { topology: 'ct' })
    expect(ct5.transmission_zeros).toEqual(tzPair())

    const inline6 = makeSpec({ order: 6, topology: 'inline', prototype: 'chebyshev', transmission_zeros: [] })
    const ct6 = normalizeSpecPatch(inline6, { topology: 'ct' })
    expect(ct6.transmission_zeros).toEqual(tzPair())
    const box6 = normalizeSpecPatch(inline6, { topology: 'box' })
    expect(box6.transmission_zeros).toEqual(tzPair())
  })

  it('validates CT N=3..6 x 0/1/2 TZ and offers structured one-click fixes for N=4 CT 2TZ', () => {
    for (const n of [3, 4]) {
      const cap = 1
      expect(
        validateSynthSpecPreflight(makeSpec({ order: n, topology: 'ct', transmission_zeros: [] })),
      ).toBeNull()
      expect(
        validateSynthSpecPreflight(
          makeSpec({ order: n, topology: 'ct', transmission_zeros: [{ real: 0, imag: 1.5 }] }),
        ),
      ).toBeNull()
      const violation = validateSynthSpecPreflight(
        makeSpec({ order: n, topology: 'ct', transmission_zeros: tzPair() }),
      )
      expect(violation).not.toBeNull()
      expect(violation?.maxTz).toBe(cap)
      const labels = violation?.actions?.map((a) => a.label) ?? []
      expect(labels).toContain('保留 1 个零点 (+j1.5)')
      expect(labels).toContain('升阶至 N=5（双 CT）')
      expect(labels).toContain('切换为 CQ 四元组')
    }
    for (const n of [5, 6]) {
      expect(
        validateSynthSpecPreflight(
          makeSpec({ order: n, topology: 'ct', transmission_zeros: tzPair() }),
        ),
      ).toBeNull()
      const over = validateSynthSpecPreflight(
        makeSpec({
          order: n,
          topology: 'ct',
          transmission_zeros: [...tzPair(), { real: 0, imag: 2.4 }],
        }),
      )
      expect(over?.code).toBe('ct_tz_capacity')
      expect(over?.maxTz).toBe(2)
    }

    const n4ct2 = makeSpec({ order: 4, topology: 'ct', transmission_zeros: tzPair() })
    const violation = validateSynthSpecPreflight(n4ct2)
    expect(violation?.code).toBe('ct_tz_capacity')
    for (const action of violation?.actions ?? []) {
      const fixed = normalizeSpecPatch(n4ct2, action.patch)
      expect(validateSynthSpecPreflight(fixed)).toBeNull()
    }
  })

  it('validates Box N=4 capacity=1, Inline nonzero TZ rejection, and fix actions', () => {
    expect(
      validateSynthSpecPreflight(
        makeSpec({ order: 4, topology: 'box', transmission_zeros: [{ real: 0, imag: 1.5 }] }),
      ),
    ).toBeNull()
    const boxOver = validateSynthSpecPreflight(
      makeSpec({ order: 4, topology: 'box', transmission_zeros: tzPair() }),
    )
    expect(boxOver?.code).toBe('box_tz_capacity')
    expect(boxOver?.actions?.map((a) => a.label)).toEqual(
      expect.arrayContaining(['保留 1 个零点 (+j1.5)', '切换为 CQ 四元组']),
    )
    for (const action of boxOver?.actions ?? []) {
      expect(validateSynthSpecPreflight(normalizeSpecPatch(
        makeSpec({ order: 4, topology: 'box', transmission_zeros: tzPair() }),
        action.patch,
      ))).toBeNull()
    }

    const inlineTz = validateSynthSpecPreflight(
      makeSpec({ order: 4, topology: 'inline', transmission_zeros: tzPair() }),
    )
    expect(inlineTz?.code).toBe('inline_tz')
    expect(inlineTz?.actions?.[0]).toMatchObject({
      label: '清空传输零点',
      patch: { transmission_zeros: [] },
    })
    expect(
      validateSynthSpecPreflight(
        normalizeSpecPatch(makeSpec({ topology: 'inline', transmission_zeros: tzPair() }), {
          transmission_zeros: [],
        }),
      ),
    ).toBeNull()
  })
})

describe('Synthesize topology fallback detection & single-flight dedupe', () => {
  beforeEach(() => {
    useFilterStore.setState(INITIAL_SNAPSHOT, true)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('does not clear mismatch/mark green when backend silently falls back CT -> Folded and surfaces warnings', async () => {
    useFilterStore.getState().setSpec({
      order: 5,
      topology: 'ct',
      prototype: 'generalized_chebyshev',
      transmission_zeros: tzPair(),
    })
    expect(validateSynthSpecPreflight(useFilterStore.getState().spec)).toBeNull()
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        makeSynthEnvelope({
          order: 5,
          topology: 'ct', // stale/wrong matrix.topology: realized_topology must win
          realized_topology: 'folded',
          target_met: false,
          max_s_error: 0.031,
          warnings: ['CT topology could not be realized; returned folded matrix.'],
        }),
      ),
    )
    await expect(useFilterStore.getState().synthesize()).resolves.toBe(true)
    const st = useFilterStore.getState()
    expect(st.goldenResult?.topology).toBe('folded')
    expect(st.topologyMismatch).toMatchObject({
      requestedTopology: 'ct',
      realizedTopology: 'folded',
      targetMet: false,
      maxSError: 0.031,
      source: 'synthesis',
    })
    expect(st.topologyMismatch?.warnings).toContain(
      'CT topology could not be realized; returned folded matrix.',
    )
    expect(st.diagnostics?.warnings).toContain(
      'CT topology could not be realized; returned folded matrix.',
    )

    // New backend response: realized topology exact and target_met true -> mismatch clears.
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        makeSynthEnvelope({
          order: 5,
          topology: 'ct',
          realized_topology: 'ct',
          target_met: true,
        }),
      ),
    )
    await expect(useFilterStore.getState().synthesize()).resolves.toBe(true)
    const fixed = useFilterStore.getState()
    expect(fixed.topologyMismatch).toBeNull()
    expect(fixed.goldenResult?.topology).toBe('ct')
  })

  it('detects fallback with legacy backend response (matrix.topology) and target_met=false', async () => {
    useFilterStore.getState().setSpec({
      order: 5,
      topology: 'ct',
      transmission_zeros: tzPair(),
      prototype: 'generalized_chebyshev',
    })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => makeSynthEnvelope({ order: 5, topology: 'folded' })),
    )
    await expect(useFilterStore.getState().synthesize()).resolves.toBe(true)
    expect(useFilterStore.getState().topologyMismatch).toMatchObject({
      requestedTopology: 'ct',
      realizedTopology: 'folded',
      targetMet: null,
    })

    useFilterStore.getState().setSpec({
      order: 5,
      topology: 'ct',
      transmission_zeros: tzPair(),
    })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        makeSynthEnvelope({
          order: 5,
          topology: 'ct',
          realized_topology: 'ct',
          target_met: false,
        }),
      ),
    )
    await expect(useFilterStore.getState().synthesize()).resolves.toBe(true)
    expect(useFilterStore.getState().topologyMismatch).toMatchObject({
      requestedTopology: 'ct',
      realizedTopology: 'ct',
      targetMet: false,
    })
  })

  it('coalesces same-fingerprint in-flight synthesize calls into a single Promise/fetch', async () => {
    useFilterStore.getState().setSpec({
      order: 4,
      topology: 'ct',
      prototype: 'generalized_chebyshev',
      transmission_zeros: [{ real: 0, imag: 1.5 }],
    })
    let resolveFetch!: (res: Response) => void
    const fetchMock = vi.fn(
      () =>
        new Promise<Response>((resolve) => {
          resolveFetch = resolve
        }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const p1 = useFilterStore.getState().synthesize()
    const p2 = useFilterStore.getState().synthesize()
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(p2).toBe(p1)
    expect(useFilterStore.getState().isSynthesizing).toBe(true)

    resolveFetch(
      makeSynthEnvelope({ order: 4, topology: 'ct', realized_topology: 'ct', target_met: true }),
    )
    await expect(p1).resolves.toBe(true)
    const r2 = await p2
    expect(r2).toBe(true)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(useFilterStore.getState().isSynthesizing).toBe(false)

    // A changed spec fingerprint must start a fresh request instead of reusing the old one.
    useFilterStore.getState().setSpec({ center_freq_mhz: 2500 })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        makeSynthEnvelope({ order: 4, topology: 'ct', realized_topology: 'ct', target_met: true }),
      ),
    )
    await expect(useFilterStore.getState().synthesize()).resolves.toBe(true)
    expect(vi.mocked(fetch)).toHaveBeenCalledTimes(1)
  })
})
