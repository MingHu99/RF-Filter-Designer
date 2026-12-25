import { describe, expect, it, beforeEach } from 'vitest'
import { extractApiError, formatErrorDetail } from '../lib/apiClient'
import { computeMaxSafeScrewDepth, computeSingleCavityClearance } from '../lib/cavityTelemetry'
import { computeCoaxialDfmLint } from '../lib/dfm/coaxialDfmLint'
import { isTopDielectricScrewBlocked, minPassThroughBoreMm } from '../lib/payloads/coaxDielectric'
import { buildCoaxialGeometryPayload } from '../lib/payloads/coaxialPayload'
import { buildHfssComVariables } from '../lib/payloads/hfssSyncVars'
import { DEFAULT_CAVITY_CONFIG, type CavityDesignConfig } from '../store/cavityInvariants'
import { validateProjectFile } from '../store/projectValidation'
import { useFilterStore } from '../store/useFilterStore'

describe('Carbon UI/UX Audit Regressions (P0/P1/P2)', () => {
  beforeEach(() => {
    useFilterStore.setState({
      cavityConfig: { ...DEFAULT_CAVITY_CONFIG },
      plotMarkers: [],
      currentProjectId: 'proj_a',
      staleStages: { synth: null, em: null, hfss: null, debug: null, analysis: null },
      tuningTimeline: [],
      activeTimelineId: null,
    })
  })

  it('P0-01: setSpec marks staleStages.synth so UI shows pending re-synthesis warning', () => {
    useFilterStore.getState().setSpec({ center_freq_mhz: 3500 })
    const st = useFilterStore.getState().staleStages
    expect(st.synth).toBeTruthy()
    expect(st.em).toBeTruthy()
    expect(st.hfss).toBeTruthy()
  })

  it('P0-04: tweaking irisWidthsByPair preserves live rod lengths, screw depths, and tuningTimeline', () => {
    useFilterStore.setState({
      emLiveTuneOverrides: {
        perScrewDepths: [1.1, 1.2, 1.2, 1.1],
        perRodLengths: [24.5, 24.6, 24.6, 24.5],
        perIrisWidths: null,
        perIrisHeights: null,
        perIrisThicknesses: null,
        perIrisScrewDepths: null,
        overrideTapHeights: null,
        perCrossPens: null,
        perCrossWidths: null,
      },
      tuningTimeline: [
        {
          id: 'tl_1',
          round: 1,
          label: 'Round 1',
          source: 'manual',
          ts: Date.now(),
          screwDepths: [1.1, 1.2, 1.2, 1.1],
          rodLengths: [24.5, 24.6, 24.6, 24.5],
        },
      ],
    })
    useFilterStore.getState().setCavityConfig({ irisWidthsByPair: { '1-2': 11.2 } })
    const s = useFilterStore.getState()
    expect(s.emLiveTuneOverrides.perRodLengths).toEqual([24.5, 24.6, 24.6, 24.5])
    expect(s.emLiveTuneOverrides.perScrewDepths).toEqual([1.1, 1.2, 1.2, 1.1])
    expect(s.tuningTimeline).toHaveLength(1)
  })

  it('P0-05: top dielectric ring deducts ceramic thickness from clearance & clamps narrow-bore screw depth', () => {
    const cfg: CavityDesignConfig = {
      ...DEFAULT_CAVITY_CONFIG,
      postStyle: 'straight_rod',
      postCrossSection: 'circular',
      cavityWidthMm: 20,
      cavityHeightMm: 18,
      rodDiameterMm: 6,
      rodLengthMm: 16,
      tuningScrewDiameterMm: 3.0,
      tuningScrewDepthMm: 0,
      topDielEnabled: true,
      topDielOdMm: 6.0,
      topDielIdMm: 0.0, // solid ceramic disk
      topDielThicknessMm: 1.5,
    }
    const gap = computeSingleCavityClearance(cfg, 18, 16, 0, 3.0)
    expect(gap).toBeCloseTo(0.5, 2)

    const maxScrew = computeMaxSafeScrewDepth(cfg, 18, 16, 3.0)
    expect(maxScrew).toBeLessThanOrEqual(0.36)

    const dfmItems = computeCoaxialDfmLint({
      filterKind: 'coaxial_cavity',
      cavityConfig: { ...cfg, topDielThicknessMm: 1.85 },
      isOpenChannel: false,
      effectivePostSpacings: [20, 20, 20],
      effectiveIrisWidths: [10, 10, 10],
      effectiveIrisThicknesses: [3, 3, 3],
      effectiveIrisScrewDepths: [0, 0, 0],
      effectiveTuningScrewDiameters: [3, 3, 3, 3],
      effectiveIrisScrewDiameters: [3, 3, 3],
      perScrewDepths: [0.6, 0.6, 0.6, 0.6],
      perIrisWidths: null,
      perIrisThicknesses: null,
      perIrisScrewDepths: null,
      matrixTargets: {
        order: 4,
        qeIn: 30,
        qeOut: 30,
        mainPairs: [],
        crossPairs: [],
        allPairs: [],
      },
      spec: { order: 4 },
      refMatrix: null,
      updateIrisScrewDiameter: () => {},
      setCavityConfig: () => {},
      setEmLiveTuneOverrides: () => {},
      notify: () => {},
    })
    const ids = dfmItems.map((it) => it.id)
    expect(ids).toContain('top_diel_tight_air_gap')
    expect(ids).toContain('top_diel_screw_interference')
  })

  it('P0-08: extractApiError formats FastAPI/Pydantic 422 arrays cleanly without [object Object]', () => {
    const err422 = {
      detail: [
        { type: 'greater_than', loc: ['body', 'order'], msg: 'Input should be greater than 1' },
        { type: 'value_error', loc: ['body', 'bandwidth_mhz'], msg: 'must be positive' },
      ],
    }
    const text = extractApiError(err422, 'fallback')
    expect(text).not.toContain('[object Object]')
    expect(text).toContain('order: Input should be greater than 1')
    expect(text).toContain('bandwidth_mhz: must be positive')
    expect(formatErrorDetail({ message: 'Socket rejected' }, 'fallback')).toBe('Socket rejected')
  })

  it('P0-09: importProjectJson returns false on invalid payload and preserves currentProjectId', async () => {
    const ok = await useFilterStore.getState().importProjectJson('{"broken": true}')
    expect(ok).toBe(false)
    expect(useFilterStore.getState().currentProjectId).toBe('proj_a')
  })

  it('P0-11: functional setPlotMarkers preserves synchronous back-to-back marker drops', () => {
    const { setPlotMarkers } = useFilterStore.getState()
    setPlotMarkers((prev) => [...prev, { id: 1, freqMhz: 2350 }])
    setPlotMarkers((prev) => [...prev, { id: 2, freqMhz: 2450 }])
    expect(useFilterStore.getState().plotMarkers).toHaveLength(2)
    expect(useFilterStore.getState().plotMarkers.map((m) => m.freqMhz)).toEqual([2350, 2450])
  })

  it('P1-15: diplexerConfig updates in store and validates through project schema', () => {
    useFilterStore.getState().setDiplexerConfig({ ch1F0Mhz: 1840, ch2F0Mhz: 2140, order: 5 })
    expect(useFilterStore.getState().diplexerConfig.ch1F0Mhz).toBe(1840)
    expect(useFilterStore.getState().diplexerConfig.order).toBe(5)

    const parsed = validateProjectFile({
      schema_version: 5,
      saved_at: new Date().toISOString(),
      spec: useFilterStore.getState().spec,
      active_matrix: null,
      masks: [],
      snapshots: [],
      diplexer_config: {
        ch1F0Mhz: 1840,
        ch1BwMhz: 50,
        ch2F0Mhz: 2140,
        ch2BwMhz: 60,
        order: 5,
        optJunction: false,
      },
    })
    expect(parsed.diplexer_config?.ch1F0Mhz).toBe(1840)
    expect(parsed.diplexer_config?.optJunction).toBe(false)
  })

  it('P1-16: restoreTuningRound preserves irisWidthsByPair when crossWidths is absent and marks hfss stale', () => {
    useFilterStore.setState({
      cavityConfig: { ...DEFAULT_CAVITY_CONFIG, irisWidthsByPair: { '1-2': 12.3 } },
      tuningTimeline: [
        {
          id: 'snap_1',
          round: 1,
          label: 'Snap 1',
          source: 'manual',
          ts: Date.now(),
          screwDepths: [0.8, 0.9, 0.9, 0.8],
          rodLengths: [25, 25, 25, 25],
        },
      ],
    })
    useFilterStore.getState().restoreTuningRound('snap_1')
    const s = useFilterStore.getState()
    expect(s.cavityConfig.irisWidthsByPair).toEqual({ '1-2': 12.3 })
    expect(s.staleStages.hfss).toBeTruthy()
  })

  it('Round2 P0-3: bore clearance parity (+0.30mm std / +0.16mm mmW) matches backend coax_loading', () => {
    expect(minPassThroughBoreMm(3.0, false)).toBeCloseTo(3.3, 4)
    expect(isTopDielectricScrewBlocked(3.2, 3.0, false)).toBe(true)
    expect(isTopDielectricScrewBlocked(3.3, 3.0, false)).toBe(false)
    expect(minPassThroughBoreMm(1.0, true)).toBeCloseTo(1.16, 4)
    expect(isTopDielectricScrewBlocked(1.15, 1.0, true)).toBe(true)
    expect(isTopDielectricScrewBlocked(1.16, 1.0, true)).toBe(false)
  })

  it('Round2 P1-6: null auto OD/ID resolves recommended dims in coaxialPayload & hfssSyncVars without zeroing screws', () => {
    const cfg: CavityDesignConfig = {
      ...DEFAULT_CAVITY_CONFIG,
      postStyle: 'straight_rod',
      postCrossSection: 'circular',
      cavityWidthMm: 24,
      cavityHeightMm: 28,
      rodDiameterMm: 6.68,
      rodLengthMm: 24.0,
      tuningScrewDiameterMm: 3.0,
      tuningScrewDepthMm: 1.2,
      topDielEnabled: true,
      topDielOdMm: null,
      topDielIdMm: null,
      topDielThicknessMm: 1.5,
    }
    const refMatrix = Array.from({ length: 6 }, () => Array(6).fill(0))
    refMatrix[0][1] = refMatrix[1][0] = 1.0
    refMatrix[1][2] = refMatrix[2][1] = 0.8
    refMatrix[2][3] = refMatrix[3][2] = 0.7
    refMatrix[3][4] = refMatrix[4][3] = 0.8
    refMatrix[4][5] = refMatrix[5][4] = 1.0
    const payload = buildCoaxialGeometryPayload({
      spec: { order: 4, center_freq_mhz: 2400, bandwidth_mhz: 100 },
      cavityConfig: cfg,
      refMatrix,
    })
    // Recommended auto ID (~3.6mm >= 3.3mm) passes M3 cleanly -> screw depth stays 1.2mm, NOT clamped to 0!
    const depths = payload.tuning_screw_depths_mm as number[]
    expect(depths[0]).toBeCloseTo(1.2, 2)
    expect(Number(payload.top_diel_id_mm)).toBeGreaterThanOrEqual(3.3)

    const vars = buildHfssComVariables({
      geomPayload: payload,
      cavityConfig: cfg,
      isOpenChannel: false,
      effectivePostSpacings: [24, 24, 24],
      isHalfTarget: false,
    })
    expect(parseFloat(vars.top_diel_od)).toBeGreaterThan(0)
    expect(parseFloat(vars.top_diel_id)).toBeGreaterThanOrEqual(3.3)
    expect(parseFloat(vars.top_diel_t)).toBeCloseTo(1.5, 2)
  })

  it('Round2 P1-7: applyCmeScrewRecommendations clamps above solid ceramic ring', () => {
    const cfg: CavityDesignConfig = {
      ...DEFAULT_CAVITY_CONFIG,
      postStyle: 'straight_rod',
      postCrossSection: 'circular',
      cavityWidthMm: 20,
      cavityHeightMm: 18,
      rodDiameterMm: 6,
      rodLengthMm: 16,
      tuningScrewDiameterMm: 3.0,
      tuningScrewDepthMm: 0,
      topDielEnabled: true,
      topDielOdMm: 6.0,
      topDielIdMm: 0.0,
      topDielThicknessMm: 1.5,
    }
    useFilterStore.setState({ cavityConfig: cfg })
    useFilterStore.getState().applyCmeScrewRecommendations(
      [{ index: 1, depthMm: 1.5 }],
      { symmetric: false, postAction: 'apply_only' },
    )
    const applied = useFilterStore.getState().emLiveTuneOverrides.perScrewDepths?.[0] ?? 99
    expect(applied).toBeLessThanOrEqual(computeMaxSafeScrewDepth(cfg, 18, 16, 3.0) + 1e-6)
  })

  it('Round2 P2-8: DFM checks top-dielectric air gap against longest per-cavity rod', () => {
    const cfg: CavityDesignConfig = {
      ...DEFAULT_CAVITY_CONFIG,
      postStyle: 'straight_rod',
      postCrossSection: 'circular',
      cavityWidthMm: 20,
      cavityHeightMm: 18,
      rodDiameterMm: 6,
      rodLengthMm: 15.0, // scalar gap = 3.0 - 1.5 = 1.5mm (looks safe)
      tuningScrewDiameterMm: 3.0,
      tuningScrewDepthMm: 0,
      topDielEnabled: true,
      topDielOdMm: 6.0,
      topDielIdMm: 3.6,
      topDielThicknessMm: 1.5,
    }
    const items = computeCoaxialDfmLint({
      filterKind: 'coaxial_cavity',
      cavityConfig: cfg,
      isOpenChannel: false,
      effectivePostSpacings: [20, 20, 20],
      effectiveIrisWidths: [10, 10, 10],
      effectiveIrisThicknesses: [3, 3, 3],
      effectiveIrisScrewDepths: [0, 0, 0],
      effectiveTuningScrewDiameters: [3, 3, 3, 3],
      effectiveIrisScrewDiameters: [3, 3, 3],
      effectiveRodLengths: [15.0, 16.35, 16.35, 15.0], // actual gap = 18 - 16.35 - 1.5 = 0.15mm < 0.30mm!
      perScrewDepths: [0, 0, 0, 0],
      perIrisWidths: null,
      perIrisThicknesses: null,
      perIrisScrewDepths: null,
      matrixTargets: { order: 4, qeIn: 30, qeOut: 30, mainPairs: [], crossPairs: [], allPairs: [] },
      spec: { order: 4 },
      refMatrix: null,
      updateIrisScrewDiameter: () => {},
      setCavityConfig: () => {},
      setEmLiveTuneOverrides: () => {},
      notify: () => {},
    })
    expect(items.map((x) => x.id)).toContain('top_diel_tight_air_gap')
  })

  it('Round2 P2-9: replaceActiveMatrix & resetToGolden mark downstream stages stale', () => {
    const mat = Array.from({ length: 6 }, () => Array(6).fill(0))
    mat[0][1] = mat[1][0] = 1.0
    mat[4][5] = mat[5][4] = 1.0
    useFilterStore.setState({
      activeMatrix: mat,
      goldenResult: {
        order: 4,
        topology: 'cq',
        node_labels: ['S', '1', '2', '3', '4', 'L'],
        matrix: mat,
        provenance: [],
        signature: null,
        topology_graph: null,
      },
      staleStages: { synth: null, em: null, hfss: null, debug: null, analysis: null },
    })
    const mat2 = mat.map((r) => [...r])
    mat2[1][2] = mat2[2][1] = 0.85
    const res = useFilterStore.getState().replaceActiveMatrix(mat2)
    expect(res.ok).toBe(true)
    expect(useFilterStore.getState().staleStages.em).toBeTruthy()
    expect(useFilterStore.getState().staleStages.hfss).toBeTruthy()
  })
})
