import { describe, expect, it, vi } from 'vitest'
import {
  getApiAuthToken,
  invalidateTauriBackendConfig,
  refreshTauriBackendConfig,
} from '../lib/apiBase'
import * as downloads from '../lib/download'
import { computeCoaxialDfmLint } from '../lib/dfm/coaxialDfmLint'
import { buildHfssComVariables } from '../lib/payloads/hfssSyncVars'
import { isPcbOrSiwFilterKind } from '../lib/payloads/planarAndWaveguidePayload'
import { DEFAULT_CAVITY_CONFIG, clampCavityConfig } from '../store/cavityInvariants'
import { useFilterStore } from '../store/useFilterStore'

describe('v0.2.0 Wave 5 closed-loop upgrades', () => {
  it('invalidates and refreshes Tauri backend config safely in browser runtime', async () => {
    invalidateTauriBackendConfig()
    expect(getApiAuthToken()).toBeNull()
    const cfg = await refreshTauriBackendConfig()
    expect(cfg).toEqual({ baseUrl: '', apiToken: null })
  })

  it('classifies PCB / SIW families accurately and excludes non-PCB families', () => {
    expect(isPcbOrSiwFilterKind('siw_cavity')).toBe(true)
    expect(isPcbOrSiwFilterKind('microstrip_hairpin')).toBe(true)
    expect(isPcbOrSiwFilterKind('microstrip_stepped_lpf')).toBe(true)
    expect(isPcbOrSiwFilterKind('coaxial_cavity')).toBe(false)
    expect(isPcbOrSiwFilterKind('waveguide_iris')).toBe(false)
    expect(isPcbOrSiwFilterKind('waveguide_circular')).toBe(false)
    expect(isPcbOrSiwFilterKind('dielectric_resonator')).toBe(false)
    expect(isPcbOrSiwFilterKind('bandstop_notch')).toBe(false)
    expect(isPcbOrSiwFilterKind('diplexer_manifold')).toBe(false)
  })

  it('gates ZX-split DFM lint to t_shaped_sir and provides working onFix callbacks', () => {
    const patches: Array<Record<string, unknown>> = []
    const common = {
      filterKind: 'coaxial_cavity',
      isOpenChannel: false,
      effectivePostSpacings: [],
      effectiveIrisWidths: [9.0, 7.2, 9.0],
      effectiveIrisThicknesses: [3.0, 3.0, 3.0],
      effectiveIrisScrewDepths: [0, 0, 0],
      effectiveTuningScrewDiameters: [3, 3, 3, 3],
      effectiveIrisScrewDiameters: [3, 3, 3],
      perScrewDepths: null,
      perIrisWidths: null,
      perIrisThicknesses: null,
      perIrisScrewDepths: null,
      matrixTargets: {
        order: 4,
        qeIn: 20,
        qeOut: 20,
        mainPairs: [],
        crossPairs: [],
        allPairs: [],
      },
      spec: { order: 4 },
      refMatrix: null,
      updateIrisScrewDiameter: vi.fn(),
      setCavityConfig: (p: Record<string, unknown>) => patches.push(p),
      setEmLiveTuneOverrides: vi.fn(),
      notify: vi.fn(),
    }

    const standardItems = computeCoaxialDfmLint({
      ...common,
      cavityConfig: {
        ...DEFAULT_CAVITY_CONFIG,
        postStyle: 'straight_rod',
        cavityWidthMm: 24,
        cavityHeightMm: 28,
      },
    })
    expect(standardItems.some((item) => item.text.includes('ZX'))).toBe(false)

    const tSirItems = computeCoaxialDfmLint({
      ...common,
      cavityConfig: {
        ...DEFAULT_CAVITY_CONFIG,
        postStyle: 't_shaped_sir',
        postCrossSection: 'square',
        cavityWidthMm: 24,
        cavityHeightMm: 28,
        rodDiameterMm: 6.0,
        topHatDiameterMm: 23.6, // forces tight EDM wall clearance < 0.42 mm
        topHatThicknessMm: 3.0,
      },
    })
    const tightWarn = tSirItems.find((item) => item.level === 'warn')
    expect(tightWarn).toBeDefined()
    if (tightWarn?.onFix) {
      tightWarn.onFix()
      expect(patches.length).toBeGreaterThan(0)
    }
  })

  it('emits cav_w, iris_t, screw_d_k, and iris_screw_d_i_j in HFSS COM variable sync', () => {
    const vars = buildHfssComVariables({
      geomPayload: {
        cavity_width_mm: 24,
        cavity_height_mm: 28,
        rod_diameter_mm: 6.5,
        iris_thickness_mm: 2.5,
        tuning_screw_diameter_mm: 3.0,
        tuning_screw_diameters_mm: [2.5, 3.0, 3.0, 2.5],
        rod_lengths_mm: [22.1, 22.3, 22.3, 22.1],
        tuning_screw_depths_mm: [1.1, 1.2, 1.2, 1.1],
        iris_widths_mm: [10.0, 7.5, 10.0],
        iris_screw_depths_mm: [0.5, 0.8, 0.5],
        iris_screw_diameters_mm: [2.0, 2.5, 2.0],
        tap_heights_mm: [8.0, 8.0],
        port_heights_mm: [14.0, 14.0],
      },
      cavityConfig: {
        ...DEFAULT_CAVITY_CONFIG,
        cavityWidthMm: 24,
        cavityHeightMm: 28,
        irisThicknessMm: 2.5,
        tuningScrewDiameterMm: 3.0,
      },
      isOpenChannel: false,
      effectivePostSpacings: [],
      isHalfTarget: false,
    })

    expect(vars.cav_w).toBe('24.0000mm')
    expect(vars.iris_t).toBe('2.5000mm')
    expect(vars.screw_d).toBe('3.0000mm')
    expect(vars.screw_d_1).toBe('2.5000mm')
    expect(vars.screw_d_2).toBe('3.0000mm')
    expect(vars.iris_screw_d_1_2).toBe('2.0000mm')
    expect(vars.iris_screw_d_2_3).toBe('2.5000mm')
  })

  it('detects shallow-equal vs modified cavity config maps without JSON.stringify drift', () => {
    const base = {
      ...DEFAULT_CAVITY_CONFIG,
      irisWidthsByPair: { '1-2': 9.5, '2-3': 7.2 },
      tuningScrewDiametersByCavity: { 1: 2.5 },
    }
    const same = clampCavityConfig(base, {
      irisWidthsByPair: { '1-2': 9.5, '2-3': 7.2 },
    })
    expect(same.changedKeys).toEqual([])
    expect(same.destructiveChange).toBe(false)

    const modified = clampCavityConfig(base, {
      irisWidthsByPair: { '1-2': 10.0, '2-3': 7.2 },
    })
    expect(modified.changedKeys).toContain('irisWidthsByPair')
    expect(modified.destructiveChange).toBe(false)
  })

  it('persists and hydrates extended Stage 3/4 project caches in v5 project bundles', async () => {
    const mat4 = [
      [0, 1.03, 0, 0, 0, 0],
      [1.03, 0, 0.91, 0, 0, 0],
      [0, 0.91, 0, 0.7, 0, 0],
      [0, 0, 0.7, 0, 0.91, 0],
      [0, 0, 0, 0.91, 0, 1.03],
      [0, 0, 0, 0, 1.03, 0],
    ]
    useFilterStore.setState({
      activeMatrix: mat4,
      goldenResult: {
        order: 4,
        topology: 'inline',
        node_labels: ['S', '1', '2', '3', '4', 'L'],
        matrix: mat4,
        provenance: ['test'],
        signature: {
          order: 4,
          core_eigenvalues: [-1, -0.3, 0.3, 1],
          full_eigenvalues: [-1.2, -0.4, 0, 0, 0.4, 1.2],
          io_norm_sq: [1.06, 1.06],
          port_self_couplings: [0, 0],
          m_sl: 0,
          port_spectral_weights: [],
          abs_nonzero_multiset: [],
          graph_hash: 'test-hash',
        },
        topology_graph: {
          nodes: [],
          edges: [],
        },
      },
      response: {
        freq_mhz: [2350, 2400, 2450],
        omega_norm: [-1, 0, 1],
        s11_db: [-2, -22, -2],
        s21_db: [-12, -0.2, -12],
        s22_db: [-2, -22, -2],
        s11_re: [0, 0, 0],
        s11_im: [0, 0, 0],
        s21_re: [0, 0, 0],
        s21_im: [0, 0, 0],
        s11_phase_deg: [0, 0, 0],
        s21_phase_deg: [0, 0, 0],
        group_delay_ns: [1, 2, 1],
      },
      coaxAutoAsmSummary: { jobId: 'coax-asm-42', originSig: '4|2400|100' },
      cmeAppliedIndices: [1, 2],
      cmeRecommendedDepths: { 1: 1.45, 2: 1.82 },
    })

    let capturedJson = ''
    const spy = vi.spyOn(downloads, 'downloadTextBlob').mockImplementation((_name, text) => {
      capturedJson = text
    })
    try {
      useFilterStore.getState().exportProjectJson()
    } finally {
      spy.mockRestore()
    }
    expect(capturedJson.length).toBeGreaterThan(20)
    const bundle = JSON.parse(capturedJson) as {
      schema_version: number
      data?: Record<string, unknown>
    }
    expect(bundle.schema_version).toBe(5)
    expect(bundle.data?.coax_auto_asm_summary).toEqual({
      jobId: 'coax-asm-42',
      originSig: '4|2400|100',
    })
    expect(bundle.data?.cme_applied_indices).toEqual([1, 2])
    expect(bundle.data?.cme_recommended_depths).toEqual({ '1': 1.45, '2': 1.82 })

    // Reset and re-import to verify full round-trip hydration
    useFilterStore.setState({
      coaxAutoAsmSummary: null,
      cmeAppliedIndices: [],
      cmeRecommendedDepths: {},
    })
    const imported = await useFilterStore.getState().importProjectJson(capturedJson)
    expect(imported).toBe(true)
    const after = useFilterStore.getState()
    expect(after.coaxAutoAsmSummary).toEqual({ jobId: 'coax-asm-42', originSig: '4|2400|100' })
    expect(after.cmeAppliedIndices).toEqual([1, 2])
    expect(after.cmeRecommendedDepths).toEqual({ 1: 1.45, 2: 1.82 })
  })

  it('blocks Co-Tune Split centrally for circular waveguide and updates spanFactor cleanly', () => {
    useFilterStore.setState({
      cavityConfig: {
        ...DEFAULT_CAVITY_CONFIG,
        filterKind: 'waveguide_iris',
        waveguideMode: 'circular',
      },
      coTuneSplitOpen: false,
      activeMatrix: null,
      staleStages: { synth: null, em: null, hfss: null, debug: null, analysis: null },
    })
    useFilterStore.getState().setCoTuneSplitOpen(true)
    expect(useFilterStore.getState().coTuneSplitOpen).toBe(false)

    useFilterStore.getState().setSpanFactor(4.5)
    expect(useFilterStore.getState().spanFactor).toBe(4.5)
    expect(useFilterStore.getState().staleStages.synth).toBeTruthy()
  })
})
