import { describe, expect, it, vi } from 'vitest'
import { clampCmeScrewDepth } from '../lib/cavityTelemetry'
import { DEFAULT_CAVITY_CONFIG } from '../store/cavityInvariants'
import { validateProjectFile } from '../store/projectValidation'
import { useFilterStore } from '../store/useFilterStore'

describe('v0.2.0 Round 3 frontend closed loops', () => {
  it('clampCmeScrewDepth allows full 0 mm retraction and mmWave <0.2 mm depths', () => {
    expect(clampCmeScrewDepth(DEFAULT_CAVITY_CONFIG, 5.0, 0.0)).toBe(0)
    expect(clampCmeScrewDepth(DEFAULT_CAVITY_CONFIG, 5.0, 0.004)).toBe(0)
    expect(clampCmeScrewDepth(DEFAULT_CAVITY_CONFIG, 5.0, 1.2346)).toBe(1.235)

    const mmwCfg = { ...DEFAULT_CAVITY_CONFIG, cavityWidthMm: 2.4, cavityHeightMm: 2.6 }
    expect(clampCmeScrewDepth(mmwCfg, 0.8, 0.08)).toBe(0.08)
    expect(clampCmeScrewDepth(mmwCfg, 0.8, 0.02)).toBe(0.05)
  })

  it('clears stale reliability & CNC tolerance slices on spec/matrix mutations', () => {
    const st = useFilterStore.getState()
    const mat = [
      [0, 1.0, 0, 0],
      [1.0, 0, 0.8, 0],
      [0, 0.8, 0, 1.0],
      [0, 0, 1.0, 0],
    ]
    useFilterStore.setState({
      activeMatrix: mat,
      goldenResult: { order: 2, topology: 'inline', matrix: mat, labels: ['S', '1', '2', 'L'] } as never,
      monteCarlo: { task_id: 'mc1' } as never,
      powerHandling: { task_id: 'pw1' } as never,
      thermalDrift: { task_id: 'th1', freq_shift_mhz: 2.0 } as never,
      emCncTolData: { as_machined_yield_pct: 95 },
    })

    st.setSpec({ center_freq_mhz: 2500 })
    const afterSpec = useFilterStore.getState()
    expect(afterSpec.monteCarlo).toBeNull()
    expect(afterSpec.powerHandling).toBeNull()
    expect(afterSpec.thermalDrift).toBeNull()
    expect(afterSpec.emCncTolData).toBeNull()

    useFilterStore.setState({
      monteCarlo: { task_id: 'mc2' } as never,
      emCncTolData: { as_machined_yield_pct: 80 },
    })
    st.updateMatrixCell(1, 2, 0.85, false)
    const afterCell = useFilterStore.getState()
    expect(afterCell.monteCarlo).toBeNull()
    expect(afterCell.emCncTolData).toBeNull()
  })

  it('upgrades legacy snake_case planar_asm_converged and rejects malformed snapshots in validateProjectFile', () => {
    const baseBundle = {
      schema_version: 5,
      spec: {
        name: 'siw_test',
        order: 3,
        filter_type: 'bandpass',
        prototype: 'chebyshev',
        return_loss_db: 20,
        stopband_attenuation_db: 40,
        center_freq_mhz: 10000,
        bandwidth_mhz: 500,
        topology: 'inline',
        transmission_zeros: [],
      },
      cached_results: {
        planar_asm_converged: {
          filter_kind: 'siw_cavity',
          job_id: 'pasm_legacy_1',
          best_rl_db: 21.5,
          best_il_db: 0.4,
          converged: true,
          best_payload: { order: 3, filter_kind: 'siw_cavity' },
          best_vars_mm: { cav_w: 7.1 },
        },
      },
    }
    const parsed = validateProjectFile(baseBundle)
    const conv = parsed.cached_results?.planar_asm_converged as Record<string, unknown>
    expect(conv).not.toBeNull()
    expect(conv.filterKind).toBe('siw_cavity')
    expect(conv.order).toBe(3)
    expect(conv.bestRlDb).toBe(21.5)

    expect(() =>
      validateProjectFile({
        ...baseBundle,
        snapshots: [
          {
            id: 'bad1',
            label: 'corrupt',
            color: '#fff',
            freq_mhz: [1000, 2000],
            s11_db: [-20], // mismatched length!
            s21_db: [-1, -2],
            group_delay_ns: [1, 2],
          },
        ],
      }),
    ).toThrow(/snapshots/)
  })

  it('setCoTuneSplitOpen & triggerCmePullHfss enforce circular waveguide guard with user feedback', () => {
    const prevNotifCount = useFilterStore.getState().notifications.length
    useFilterStore.setState({
      cavityConfig: {
        ...DEFAULT_CAVITY_CONFIG,
        filterKind: 'waveguide_iris',
        waveguideMode: 'circular',
      },
      coTuneSplitOpen: false,
    })

    useFilterStore.getState().setCoTuneSplitOpen(true)
    expect(useFilterStore.getState().coTuneSplitOpen).toBe(false)
    expect(useFilterStore.getState().notifications.length).toBeGreaterThan(prevNotifCount)

    useFilterStore.getState().triggerCmePullHfss('active_com', true)
    expect(useFilterStore.getState().coTuneSplitOpen).toBe(false)
    expect(useFilterStore.getState().activeStage).toBe('debug')
  })

  it('synthesize blocks custom topology without matching customTopologyMask cleanly instead of HTTP 422', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch')
    useFilterStore.setState({
      spec: { ...useFilterStore.getState().spec, order: 4, topology: 'custom' },
      customTopologyMask: null,
    })
    const ok = await useFilterStore.getState().synthesize()
    expect(ok).toBe(false)
    expect(fetchSpy).not.toHaveBeenCalled()
    fetchSpy.mockRestore()
  })
})
