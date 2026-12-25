import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import * as downloads from '../lib/download'
import { useFilterStore } from '../store/useFilterStore'

const INITIAL_SNAPSHOT = useFilterStore.getState()
const HAD_WINDOW = typeof globalThis.window !== 'undefined'
const ORIG_WINDOW = globalThis.window

const MAT4 = [
  [0, 1.03, 0, 0, 0, 0],
  [1.03, 0, 0.91, 0, 0, 0],
  [0, 0.91, 0, 0.7, 0, 0],
  [0, 0, 0.7, 0, 0.91, 0],
  [0, 0, 0, 0.91, 0, 1.03],
  [0, 0, 0, 0, 1.03, 0],
]

function makeValidProjectJson(): string {
  return JSON.stringify({
    schema_version: 5,
    spec: {
      name: 'Hydrate_SIW_N4',
      filter_type: 'bandpass',
      prototype: 'chebyshev',
      order: 4,
      return_loss_db: 20,
      center_freq_mhz: 10000,
      bandwidth_mhz: 400,
      topology: 'inline',
      transmission_zeros: [],
      unloaded_q: 600,
    },
    active_matrix: MAT4,
    cavity_config: {
      filterKind: 'siw_cavity',
      substratePreset: 'rogers_5880',
      substrateEr: 2.2,
      substrateHeightMm: 0.254,
    },
    cached_results: {
      golden_result: {
        order: 4,
        topology: 'inline',
        node_labels: ['S', '1', '2', '3', '4', 'L'],
        matrix: MAT4,
        provenance: ['test'],
      },
      polynomials: {
        prototype: 'chebyshev',
        eps: 0.1,
        eps_r: 1.0,
        reflection_zeros: [],
        transmission_zeros: [],
        poles: [],
      },
      response: {
        freq_mhz: [9600, 10000, 10400],
        omega_norm: [-2, 0, 2],
        s11_db: [-1, -24, -1],
        s21_db: [-30, -0.5, -30],
        s22_db: [-1, -24, -1],
        s11_re: [0.9, 0.05, 0.9],
        s11_im: [0.1, 0.02, -0.1],
        s21_re: [0.03, 0.94, 0.03],
        s21_im: [0.01, 0.0, -0.01],
        s11_phase_deg: [10, 20, -10],
        s21_phase_deg: [0, -90, -180],
        group_delay_ns: [1, 2, 1],
      },
      em_space_mapping: {
        converged: true,
        final_rl_db: 22.5,
        final_il_db: 0.7,
        freq_mhz: [9800, 10000, 10200],
        history: [{ iter: 1, rl_db: 22.5, s11_db: [-22.5, -26, -22.5], s21_db: [-0.7, -0.5, -0.7] }],
        final_design: { resonator_lengths_mm: [5.1, 5.2, 5.2, 5.1] },
      },
    },
  })
}

beforeAll(() => {
  if (!HAD_WINDOW) {
    ;(
      globalThis as unknown as {
        window: { setTimeout: typeof setTimeout; clearTimeout: typeof clearTimeout }
      }
    ).window = {
      setTimeout: globalThis.setTimeout.bind(globalThis),
      clearTimeout: globalThis.clearTimeout.bind(globalThis),
    }
  }
})

afterAll(() => {
  if (!HAD_WINDOW) {
    delete (globalThis as unknown as { window?: unknown }).window
  } else {
    ;(globalThis as unknown as { window: Window & typeof globalThis }).window = ORIG_WINDOW
  }
})

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => ({
      ok: true,
      json: async () => ({ ok: true, data: {} }),
    })),
  )
  useFilterStore.setState(INITIAL_SNAPSHOT, true)
})

afterEach(() => {
  vi.clearAllTimers()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('useFilterStore — project hydration, validation & undo/redo integrity', () => {
  it('keeps pending synthesis on reopen without discarding a same-order tuned matrix', async () => {
    const project = JSON.parse(makeValidProjectJson())
    project.structure = { synthesis_stale: true }
    project.cavity_config = { filterKind: 'waveguide_iris', waveguideMode: 'circular', circularDualMode: true }
    expect(await useFilterStore.getState().importProjectJson(JSON.stringify(project))).toBe(true)
    const restored = useFilterStore.getState()
    expect(restored.staleStages.synth).toBeTruthy()
    expect(restored.activeMatrix).toEqual(MAT4)
    expect(restored.goldenResult).toBeNull()
    expect(restored.synthesizedBaseline).toBeNull()
    expect(restored.history).toHaveLength(0)
    expect(restored.cavityConfig.waveguideMode).toBe('circular')
    expect(restored.cavityConfig.circularDualMode).toBe(true)
    await restored.importProjectJson(makeValidProjectJson())
    expect(useFilterStore.getState().staleStages.synth).toBeNull()
  })

  it('preserves the pending matrix through two JSON round trips without recomputing', async () => {
    const download = vi.spyOn(downloads, 'downloadTextBlob').mockImplementation(() => {})
    const store = useFilterStore.getState()
    await store.importProjectJson(makeValidProjectJson())
    store.setSpec({ bandwidth_mhz: 350 })
    for (let round = 0; round < 2; round++) {
      store.exportProjectJson()
      const text = download.mock.calls[round][1]
      expect(await store.importProjectJson(text)).toBe(true)
      const reopened = useFilterStore.getState()
      expect(reopened.activeMatrix).toEqual(MAT4)
      expect(reopened.staleStages.synth).toBeTruthy()
      expect(reopened.response).toBeNull()
      expect(reopened.emSmData).toBeNull()
    }
    await store.exportTouchstone()
    store.triggerEmExport('bom_csv')
    expect(useFilterStore.getState().pendingExportAction).toBeNull()
    expect(fetch).not.toHaveBeenCalled()
  })

  it('routes circular CAD and BOM commands directly without queuing a later export', async () => {
    const download = vi.spyOn(downloads, 'downloadTextBlob').mockImplementation(() => {})
    const store = useFilterStore.getState()
    await store.importProjectJson(makeValidProjectJson())
    store.setCavityConfig({ filterKind: 'waveguide_iris', waveguideMode: 'circular', circularDualMode: true })
    for (const kind of ['step', 'bom_csv'] as const) {
      vi.mocked(fetch).mockResolvedValueOnce(Response.json({
        ok: true, data: { export_content: 'STEP', csv: 'iris_diameter' },
      }))
      store.triggerEmExport(kind)
      expect(useFilterStore.getState().pendingExportAction).toBeNull()
      await vi.waitFor(() => expect(useFilterStore.getState().circularExportBusy).toBe(false))
    }
    expect(download.mock.calls.map((call) => call[1])).toEqual(['STEP', 'iris_diameter'])
    const body = JSON.parse(String(vi.mocked(fetch).mock.calls[1][1]?.body))
    expect(body).toMatchObject({ filter_kind: 'waveguide_circular', matrix: MAT4, dual_mode: true })
  })

  it('exports planar LPF Touchstone without an active coupling matrix', async () => {
    const download = vi.spyOn(downloads, 'downloadTextBlob').mockImplementation(() => {})
    const store = useFilterStore.getState()
    store.setCavityConfig({ filterKind: 'microstrip_radial_stub' })
    store.setSpec({ filter_type: 'lowpass', bandwidth_mhz: 1234 })
    useFilterStore.setState({ activeMatrix: null })
    vi.mocked(fetch).mockResolvedValueOnce(Response.json({
      ok: true, data: { filename: 'response.s2p', content: 'lowpass' },
    }))
    await store.exportTouchstone()
    expect(download).toHaveBeenCalledWith('response.s2p', 'lowpass')
    const [url, init] = vi.mocked(fetch).mock.calls[0]
    expect(String(url)).toContain('/export/planar-lpf-s2p')
    expect(JSON.parse(String(init?.body))).toMatchObject({ center_freq_mhz: 1234, matrix: null })
  })

  it('ignores a synthesis response after the electrical target changes', async () => {
    await useFilterStore.getState().importProjectJson(makeValidProjectJson())
    const pending = useFilterStore.getState().synthesize()
    expect(useFilterStore.getState().isSynthesizing).toBe(true)
    useFilterStore.getState().setSpec({ bandwidth_mhz: 360 })
    expect(await pending).toBe(false)
    const state = useFilterStore.getState()
    expect(state.isSynthesizing).toBe(false)
    expect(state.staleStages.synth).toBeTruthy()
    expect(state.error).toBeNull()
  })

  it('hydrates cached synthesis + emSmData + cavityConfig cleanly on importProjectJson', async () => {
    await useFilterStore.getState().importProjectJson(makeValidProjectJson())
    const st = useFilterStore.getState()
    expect(st.error).toBeNull()
    expect(st.spec.name).toBe('Hydrate_SIW_N4')
    expect(st.cavityConfig.filterKind).toBe('siw_cavity')
    expect((st.emSmData as { final_rl_db?: number } | null)?.final_rl_db).toBeCloseTo(22.5, 3)
  })

  it('maintains matrix undo/redo stack integrity across symmetric cell edits in complete isolation', async () => {
    await useFilterStore.getState().importProjectJson(makeValidProjectJson())
    const st = useFilterStore.getState()
    expect(st.activeMatrix).not.toBeNull()
    const orig = st.activeMatrix![1][2]
    st.updateMatrixCell(1, 2, 0.95, true)
    expect(useFilterStore.getState().activeMatrix![1][2]).toBeCloseTo(0.95, 6)
    expect(useFilterStore.getState().activeMatrix![2][1]).toBeCloseTo(0.95, 6)

    useFilterStore.getState().undo()
    expect(useFilterStore.getState().activeMatrix![1][2]).toBeCloseTo(orig, 6)

    useFilterStore.getState().redo()
    expect(useFilterStore.getState().activeMatrix![1][2]).toBeCloseTo(0.95, 6)
  })

  it('rejects malformed project JSON with a clear error message', async () => {
    await useFilterStore.getState().importProjectJson('{invalid json')
    expect(useFilterStore.getState().error).toBeTruthy()
  })

  it('migrates legacy non-physical arrow/transversal project topologies cleanly to folded', async () => {
    for (const legacyTopo of ['arrow', 'transversal']) {
      const parsed = JSON.parse(makeValidProjectJson()) as { spec: { topology: string } }
      parsed.spec.topology = legacyTopo
      await useFilterStore.getState().importProjectJson(JSON.stringify(parsed))
      const st = useFilterStore.getState()
      expect(st.error).toBeNull()
      expect(st.spec.topology).toBe('folded')
    }
  })
})
