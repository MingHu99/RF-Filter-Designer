import { describe, expect, it, vi } from 'vitest'
import { isBoxGridCoaxialAssembly } from '../lib/cavityTelemetry'
import {
  buildCoaxialGeometryPayload,
  computeMatrixTargets,
  deriveCoaxialEffectiveParams,
} from '../lib/payloads/coaxialPayload'
import { buildHfssComVariables } from '../lib/payloads/hfssSyncVars'
import {
  buildPlanarOrWaveguideBasePayload,
  buildSiwDimensionPayload,
  buildPlanarOrWaveguideExportPayload,
} from '../lib/payloads/planarAndWaveguidePayload'
import { useFilterStore } from '../store/useFilterStore'

const CHEB4_INLINE_MATRIX: number[][] = [
  [0, 1.035, 0, 0, 0, 0],
  [1.035, 0, 0.9106, 0, 0, 0],
  [0, 0.9106, 0, 0.6999, 0, 0],
  [0, 0, 0.6999, 0, 0.9106, 0],
  [0, 0, 0, 0.9106, 0, 1.035],
  [0, 0, 0, 0, 1.035, 0],
]

describe('Wave 1 canonical geometry payload builders', () => {
  it('preserves zero tuning screw depth and derives consistent coaxial k^(1/3) iris widths', () => {
    const baseCfg = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'coaxial_cavity' as const,
      cavityWidthMm: 24,
      cavityHeightMm: 28,
      rodDiameterMm: 6.68,
      rodLengthMm: 21.5,
      tuningScrewDepthMm: 0,
      irisWidthsByPair: {},
    }
    const spec = { order: 4, center_freq_mhz: 2400, bandwidth_mhz: 100 }
    const targets = computeMatrixTargets(CHEB4_INLINE_MATRIX, spec)
    const derived = deriveCoaxialEffectiveParams(baseCfg, targets)

    const p1 = buildCoaxialGeometryPayload({
      cavityConfig: baseCfg,
      spec,
      refMatrix: CHEB4_INLINE_MATRIX,
      matrixTargets: targets,
      derived,
    })
    const p2 = buildCoaxialGeometryPayload({
      cavityConfig: baseCfg,
      spec,
      refMatrix: CHEB4_INLINE_MATRIX,
    })
    expect(p1).toEqual(p2)
    expect(p1.tuning_screw_depths_mm).toEqual([0, 0, 0, 0])
    expect(Array.isArray(p1.iris_widths_mm)).toBe(true)
    expect((p1.iris_widths_mm as number[]).length).toBe(3)
  })

  it('builds consistent open_channel and hollow_post coaxial payloads', () => {
    const baseCfg = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'coaxial_cavity' as const,
      crossCouplingStyle: 'interdigital_inline' as const,
      channelMode: 'open_channel' as const,
      postStyle: 'hollow_post' as const,
      hollowBoreDiameterMm: 3.2,
      hollowBoreDepthMm: 8.5,
      tuningScrewDepthMm: 2.0,
    }
    const spec = { order: 4, center_freq_mhz: 2400, bandwidth_mhz: 120 }
    const pl = buildCoaxialGeometryPayload({
      cavityConfig: baseCfg,
      spec,
      refMatrix: CHEB4_INLINE_MATRIX,
    })
    expect(pl.channel_mode).toBe('open_channel')
    expect(pl.iris_thickness_mm).toBe(0)
    expect(Array.isArray(pl.post_spacings_mm)).toBe(true)
    expect(pl.hollow_bore_diameter_mm).toBeGreaterThan(0)
    expect(pl.hollow_bore_depth_mm).toBeGreaterThan(0)
  })

  it('keeps custom SIW fabrication values in the dimension table and geometry', () => {
    const cavityConfig = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'siw_cavity' as const,
      siwViaDiameterMm: 0.32,
      siwViaPitchMm: 0.58,
      substrateTanD: 0.002,
    }
    const spec = { order: 4, center_freq_mhz: 10000, bandwidth_mhz: 8 }
    const dims = buildSiwDimensionPayload(spec, CHEB4_INLINE_MATRIX, cavityConfig)
    const geometry = buildPlanarOrWaveguideBasePayload({ spec, cavityConfig, refMatrix: CHEB4_INLINE_MATRIX })
    expect(dims.via_diameter_mm).toBe(geometry.via_diameter_mm)
    expect(dims.via_pitch_mm).toBe(geometry.via_pitch_mm)
    expect(dims.tan_d).toBe(geometry.substrate_tan_d)
    expect(dims.bandwidth_mhz).toBe(8)
  })

  it('normalizes waveguide_iris converged band -> band_name and sets matrix=null', () => {
    const cfg = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'waveguide_iris' as const,
    }
    const spec = { order: 4, center_freq_mhz: 14500, bandwidth_mhz: 500 }
    const { payload, usedConverged } = buildPlanarOrWaveguideExportPayload({
      cavityConfig: cfg,
      spec,
      refMatrix: CHEB4_INLINE_MATRIX,
      fmt: 'step',
      explicitConvergedPayload: {
        band: 'WR-62',
        a_mm: 15.799,
        b_mm: 7.899,
        cavity_lengths_mm: [11.4, 12.1, 12.1, 11.4],
        iris_widths_mm: [8.3, 5.1, 4.6, 5.1, 8.3],
      },
    })
    expect(usedConverged).toBe(true)
    expect(payload.matrix).toBeNull()
    expect(payload.band_name).toBe('WR-62')
    expect(payload.a_mm).toBe(15.799)
    expect(payload.fmt).toBe('step')
  })

  it('includes equivalent_wall_mode for siw_cavity and nulls matrix for microstrip_stepped_lpf', () => {
    const siwCfg = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'siw_cavity' as const,
      siwEquivalentWallMode: true,
    }
    const siwPl = buildPlanarOrWaveguideBasePayload({
      cavityConfig: siwCfg,
      spec: { order: 4, center_freq_mhz: 10000, bandwidth_mhz: 400 },
      refMatrix: CHEB4_INLINE_MATRIX,
    })
    expect(siwPl.equivalent_wall_mode).toBe(true)

    const lpfCfg = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'microstrip_stepped_lpf' as const,
    }
    const lpfPl = buildPlanarOrWaveguideBasePayload({
      cavityConfig: lpfCfg,
      spec: { order: 5, center_freq_mhz: 2000, bandwidth_mhz: 400 },
      refMatrix: CHEB4_INLINE_MATRIX,
    })
    expect(lpfPl.matrix).toBeNull()
    expect(lpfPl.order).toBe(5)

    // New engineering planar models: radial_stub & spiral_lc are matrix-less LPFs; stub_lc carries matrix + Z_L/Z_C
    const radPl = buildPlanarOrWaveguideBasePayload({
      cavityConfig: {
        ...useFilterStore.getState().cavityConfig,
        filterKind: 'microstrip_radial_stub' as const,
        radialAngleDeg: 70,
        radialButterfly: true,
      },
      spec: { order: 5, center_freq_mhz: 3500, bandwidth_mhz: 3500, filter_type: 'lowpass' },
      refMatrix: CHEB4_INLINE_MATRIX,
      fmt: 'gerber_zip',
    })
    expect(radPl.matrix).toBeNull()
    expect(radPl.radial_angle_deg).toBe(70)
    expect(radPl.radial_butterfly).toBe(true)
    expect(radPl.fmt).toBe('gerber_zip')

    const spPl = buildPlanarOrWaveguideBasePayload({
      cavityConfig: {
        ...useFilterStore.getState().cavityConfig,
        filterKind: 'microstrip_spiral_lc' as const,
        spiralShape: 'square',
      },
      spec: { order: 5, center_freq_mhz: 2000, bandwidth_mhz: 2000, filter_type: 'lowpass' },
      refMatrix: CHEB4_INLINE_MATRIX,
      fmt: 'svg',
    })
    expect(spPl.matrix).toBeNull()
    expect(spPl.spiral_shape).toBe('square')
    expect(spPl.fmt).toBe('svg')

    const stubPl = buildPlanarOrWaveguideBasePayload({
      cavityConfig: {
        ...useFilterStore.getState().cavityConfig,
        filterKind: 'microstrip_stub_lc' as const,
        stubIndZOhm: 80,
        stubCapZOhm: 25,
      },
      spec: { order: 4, center_freq_mhz: 4000, bandwidth_mhz: 400 },
      refMatrix: CHEB4_INLINE_MATRIX,
    })
    expect(stubPl.matrix).toBe(CHEB4_INLINE_MATRIX)
    expect(stubPl.stub_ind_z_ohm).toBe(80)
    expect(stubPl.stub_cap_z_ohm).toBe(25)
  })

  it('derives 2xM box_grid coaxial payload with 0 closed walls and sign-aware negative_cross_pairs', () => {
    // N=6 EXTENDED_BOX coupling matrix (M[2,3]=0, M[4,5]=0, positive rails M[2,4]/M[3,5], negative M[1,3]/M[4,6])
    const extBox6: number[][] = [
      [0, 0.996, 0, 0, 0, 0, 0, 0],
      [0.996, 0, 0.831, -0.027, 0, 0, 0, 0],
      [0, 0.831, 0, 0, 0.618, 0, 0, 0],
      [0, -0.027, 0, 0, 0.548, 0.701, 0, 0],
      [0, 0, 0.618, 0.548, 0, 0, -0.152, 0],
      [0, 0, 0, 0.701, 0, 0, 0.818, 0],
      [0, 0, 0, 0, -0.152, 0.818, 0, 0.996],
      [0, 0, 0, 0, 0, 0, 0.996, 0],
    ]
    const spec = { order: 6, center_freq_mhz: 2400, bandwidth_mhz: 100 }
    const baseCfg = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'coaxial_cavity' as const,
      cavityWidthMm: 24,
      cavityHeightMm: 28,
      rodDiameterMm: 6.68,
      rodLengthMm: 21.5,
      irisWidthsByPair: {},
      crossCouplingStyle: 'capacitive_probe' as const,
    }
    expect(isBoxGridCoaxialAssembly(6, extBox6)).toBe(true)
    const targets = computeMatrixTargets(extBox6, spec)
    const derived = deriveCoaxialEffectiveParams(baseCfg, targets)
    expect(derived.isBoxGridLayout).toBe(true)
    expect(derived.isFoldedLayout).toBe(false)
    expect(derived.isOpenChannel).toBe(false)
    expect(derived.effectiveIrisWidths[1]).toBe(0)
    expect(derived.effectiveIrisWidths[3]).toBe(0)
    expect(derived.effectiveIrisWidths[0]).toBeGreaterThan(5)
    expect(derived.effectiveIrisWidths[2]).toBeGreaterThan(5)
    expect(derived.effectiveIrisWidths[4]).toBeGreaterThan(5)

    const payload = buildCoaxialGeometryPayload({
      cavityConfig: baseCfg,
      spec,
      refMatrix: extBox6,
      matrixTargets: targets,
      derived,
    })
    const irisW = payload.iris_widths_mm as number[]
    expect(irisW[1]).toBe(0)
    expect(irisW[3]).toBe(0)
    expect(payload.negative_cross_pairs).toEqual([
      [0, 2],
      [3, 5],
    ])
  })

  it('syncs Extended Box HFSS variables cleanly (skips closed walls, splits positive cross_w vs negative cross_pen)', () => {
    const extBox = Array.from({ length: 8 }, () => Array(8).fill(0))
    const setSym = (i: number, j: number, v: number) => {
      extBox[i][j] = v
      extBox[j][i] = v
    }
    setSym(0, 1, 1.0)
    setSym(6, 7, 1.0)
    setSym(1, 2, 0.75)
    setSym(3, 4, 0.55)
    setSym(5, 6, 0.75)
    setSym(1, 3, -0.25)
    setSym(2, 4, 0.52)
    setSym(3, 5, 0.52)
    setSym(4, 6, -0.25)

    const cfg = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'coaxial_cavity' as const,
      crossCouplingStyle: 'capacitive_probe' as const,
      irisCouplingScrewDepthMm: 1.5,
    }
    const payload = buildCoaxialGeometryPayload({
      cavityConfig: cfg,
      spec: { order: 6, center_freq_mhz: 2400, bandwidth_mhz: 100 },
      refMatrix: extBox,
      overrideDesign: {
        cavity_width_mm: 24,
        cavity_height_mm: 28,
        rod_diameter_mm: 8,
        substrate_er: 1,
        substrate_height_mm: 0,
        strip_width_mm: 0,
        resonator_lengths_mm: [22, 22, 22, 22, 22, 22],
        coupling_dims_mm: [8.5, 0, 7.2, 0, 8.5],
        port_dims_mm: [6.0, 6.0],
        cross_pairs: [
          [1, 3],
          [2, 4],
          [3, 5],
          [4, 6],
        ],
        cross_dims_mm: [5.0, 7.8, 7.8, 5.0],
      },
      liveOverrides: {
        perCrossWidths: { '2-4': 9.1 },
      },
    })

    // Post-ASM perCrossWidths live override must win over overrideDesign.cross_dims_mm
    const crossIris = payload.cross_iris as [number, number, number][]
    const rail24 = crossIris.find(([ci, cj]) => ci === 1 && cj === 3)
    expect(rail24?.[2]).toBeCloseTo(9.1, 3)

    const vars = buildHfssComVariables({
      geomPayload: payload,
      cavityConfig: cfg,
      isOpenChannel: false,
      effectivePostSpacings: [],
      isHalfTarget: false,
    })
    expect(vars.iris_w_1_2).toBeDefined()
    expect(vars.iris_w_2_3).toBeUndefined()
    expect(vars.iris_w_3_4).toBeDefined()
    expect(vars.iris_w_4_5).toBeUndefined()
    expect(vars.iris_w_5_6).toBeDefined()
    expect(vars.iris_screw_2_3).toBeUndefined()
    expect(vars.iris_screw_4_5).toBeUndefined()
    expect(vars.cross_w_2_4).toBe('9.1000mm')
    expect(vars.cross_w_3_5).toBe('7.8000mm')
    expect(vars.cross_w_1_3).toBeUndefined()
    expect(vars.cross_pen_1_3).toBeDefined()
    expect(vars.cross_pen_4_6).toBeDefined()
    expect(vars.cross_pen_2_4).toBeUndefined()
  })

  it('resolves stepped LPF cutoff from bandwidth_mhz in lowpass mode and syncs setDimensionFormat filterKind', () => {
    const lpfCfg = {
      ...useFilterStore.getState().cavityConfig,
      filterKind: 'microstrip_stepped_lpf' as const,
    }
    const pl = buildPlanarOrWaveguideBasePayload({
      cavityConfig: lpfCfg,
      spec: {
        order: 5,
        filter_type: 'lowpass',
        center_freq_mhz: 2400, // stale bandpass center
        bandwidth_mhz: 1500,   // true LPF cutoff fc
        return_loss_db: 18,
      },
      refMatrix: null,
    })
    expect(pl.center_freq_mhz).toBe(1500)
    expect(pl.return_loss_db).toBe(18)

    const store = useFilterStore.getState()
    store.setDimensionFormat('lpf')
    expect(useFilterStore.getState().cavityConfig.filterKind).toBe('microstrip_stepped_lpf')
    store.setDimensionFormat('waveguide')
    expect(useFilterStore.getState().cavityConfig.filterKind).toBe('waveguide_iris')
    store.setDimensionFormat('microstrip')
    expect(useFilterStore.getState().cavityConfig.filterKind).toBe('microstrip_coupled_line')
  })

  it('forwards space-vacuum ambient_pressure_torr (1e-5 Torr) in runPowerHandling without dropping < 1 Torr', async () => {
    useFilterStore.setState({ activeMatrix: CHEB4_INLINE_MATRIX })
    let sentBody: Record<string, unknown> | null = null
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input.toString()
      if (url.includes('/api/v1/analyze/power') && init?.body) {
        sentBody = JSON.parse(String(init.body)) as Record<string, unknown>
        return new Response(
          JSON.stringify({ ok: true, data: { ambient_pressure_torr: 1e-5, multipactor_fd_ghz_mm: 2.88 } }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      return new Response(JSON.stringify({ ok: true, data: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    })
    try {
      await useFilterStore.getState().runPowerHandling({
        resonator_gap_mm: 1.2,
        ambient_pressure_torr: 1e-5,
      })
      expect(sentBody).not.toBeNull()
      expect(sentBody!.ambient_pressure_torr).toBe(1e-5)
    } finally {
      fetchSpy.mockRestore()
    }
  })
})
