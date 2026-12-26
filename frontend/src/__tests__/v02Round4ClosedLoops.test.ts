import { describe, expect, it } from 'vitest'
import { validateProjectFile } from '../store/projectValidation'
import { useFilterStore } from '../store/useFilterStore'

describe('v0.2.0 Round-4 frontend persistence, timeline & undo closed loops', () => {
  it('restoreTuningRound reverts perRodLengths to null and irisWidthsByPair to {} on baseline round', () => {
    const st = useFilterStore.getState()
    const origTimeline = st.tuningTimeline
    const origOverrides = st.emLiveTuneOverrides
    const origCavity = st.cavityConfig
    try {
      useFilterStore.setState({
        cavityConfig: {
          ...st.cavityConfig,
          irisWidthsByPair: { '1-4': 6.8 },
        },
        emLiveTuneOverrides: {
          ...st.emLiveTuneOverrides,
          perScrewDepths: [1.5, 1.5, 1.5, 1.5],
          perRodLengths: [21.1, 21.2, 21.2, 21.1],
        },
        tuningTimeline: [
          {
            id: 'round-0-baseline',
            round: 0,
            label: '初始基准',
            source: 'manual',
            ts: 1000,
            screwDepths: [0, 0, 0, 0],
            rodLengths: null,
            irisWidths: null,
            crossWidths: null,
            rlDb: 18.0,
            converged: false,
            pinned: false,
          },
        ],
      })

      useFilterStore.getState().restoreTuningRound('round-0-baseline')
      const after = useFilterStore.getState()
      expect(after.emLiveTuneOverrides.perRodLengths).toBeNull()
      expect(after.cavityConfig.irisWidthsByPair).toEqual({})
    } finally {
      useFilterStore.setState({
        tuningTimeline: origTimeline,
        emLiveTuneOverrides: origOverrides,
        cavityConfig: origCavity,
      })
    }
  })

  it('undo syncs spec.order back to entry.golden.order after un-synthesized order change', () => {
    const st = useFilterStore.getState()
    const origSpec = st.spec
    const origHistory = st.history
    const origHistoryIndex = st.historyIndex
    const origGolden = st.goldenResult
    const origMatrix = st.activeMatrix
    try {
      const m4 = [
        [0, 1, 0, 0, 0, 0],
        [1, 0, 0.8, 0, -0.2, 0],
        [0, 0.8, 0, 0.8, 0, 0],
        [0, 0, 0.8, 0, 0.8, 0],
        [0, -0.2, 0, 0.8, 0, 1],
        [0, 0, 0, 0, 1, 0],
      ]
      const m4Mod = m4.map((r) => [...r])
      m4Mod[1][1] = 0.05
      const golden4 = {
        order: 4,
        topology: 'cq' as const,
        matrix: m4,
        source_load_coupling: 0,
        eigenvalues: [],
        node_labels: ['S', '1', '2', '3', '4', 'L'],
        provenance: ['test'],
        signature: {
          order: 4,
          core_eigenvalues: [],
          full_eigenvalues: [],
          io_norm_sq: [1, 1],
          port_self_couplings: [0, 0],
          m_sl: 0,
          port_spectral_weights: [],
          abs_nonzero_multiset: [],
          graph_hash: 'test-n4-cq',
        },
        topology_graph: { nodes: [], edges: [] },
      }
      useFilterStore.setState({
        spec: { ...origSpec, order: 6, topology: 'cq' },
        goldenResult: golden4,
        activeMatrix: m4Mod,
        history: [
          { matrix: m4, golden: golden4 },
          { matrix: m4Mod, golden: golden4 },
        ],
        historyIndex: 1,
      })

      useFilterStore.getState().undo()
      expect(useFilterStore.getState().spec.order).toBe(4)
    } finally {
      useFilterStore.setState({
        spec: origSpec,
        history: origHistory,
        historyIndex: origHistoryIndex,
        goldenResult: origGolden,
        activeMatrix: origMatrix,
      })
    }
  })

  it('projectValidation preserves full DiplexerPanel bounds (order=16, f0=250 GHz, bw=0.5 MHz)', () => {
    const parsed = validateProjectFile({
      schema_version: 5,
      spec: {
        name: 'dip-wide',
        filter_type: 'bandpass',
        order: 4,
        center_freq_mhz: 2400,
        bandwidth_mhz: 100,
        return_loss_db: 20,
        topology: 'folded',
        transmission_zeros: [],
      },
      diplexer_config: {
        ch1F0Mhz: 240_000,
        ch1BwMhz: 0.5,
        ch2F0Mhz: 250_000,
        ch2BwMhz: 0.5,
        order: 16,
        optJunction: true,
      },
    })
    expect(parsed.diplexer_config?.order).toBe(16)
    expect(parsed.diplexer_config?.ch1F0Mhz).toBe(240_000)
    expect(parsed.diplexer_config?.ch1BwMhz).toBe(0.5)
    expect(parsed.diplexer_config?.ch2F0Mhz).toBe(250_000)
  })
})
