import { describe, expect, it } from 'vitest'
import {
  getOpenEmsHighQAdvisory,
  parseOpenEmsProgress,
  type OpenEmsHighQAdvisoryParams,
} from '../lib/openemsProgress'

const TELEMETRY_LINE_9375 =
  '[@     1m36s] Timestep:         9375 || Speed:   60.8 MC/s (9.294e-03 s/TS) || Energy: ~3.39e-11 (- 0.00dB)'

describe('parseOpenEmsProgress', () => {
  it('parses the ramping line with spaced negative zero dB (- 0.00dB)', () => {
    const p = parseOpenEmsProgress(TELEMETRY_LINE_9375, '')
    expect(p.timestep).toBe(9375)
    expect(p.speedMcs).toBeCloseTo(60.8, 6)
    expect(p.secPerTs).toBeCloseTo(9.294e-3, 8)
    expect(p.energyDb).toBe(0)
    expect(Object.is(p.energyDb, -0)).toBe(false)
    expect(p.elapsedLabel).toBe('1m36s')
    expect(p.phase).toBe('ramping')
    expect(p.decayProgressPct).toBe(0)
    expect(p.hasGeometryWarning).toBe(false)
    expect(p.geometryWarningCount).toBe(0)
  })

  it('parses decaying energy with spaces inside negative dB (- 18.45dB)', () => {
    const line =
      '[@     4m12s] Timestep:        24600 || Speed:   61.2 MC/s (9.100e-03 s/TS) || Energy: ~5.10e-9 (- 18.45dB)'
    const p = parseOpenEmsProgress(line, '')
    expect(p.timestep).toBe(24600)
    expect(p.energyDb).toBeCloseTo(-18.45, 6)
    expect(p.elapsedLabel).toBe('4m12s')
    expect(p.phase).toBe('decaying')
    // 18.45 / 40 = 46.125% of the way from 0 dB to -40 dB
    expect(p.decayProgressPct).toBeCloseTo(46.125, 3)
  })

  it('parses decaying energy without spaces (-12.34dB)', () => {
    const line =
      '[@  35s] Timestep:    1200 || Speed:   58.4 MC/s (9.800e-03 s/TS) || Energy: ~1.23e-8 (-12.34dB)'
    const p = parseOpenEmsProgress(line, '')
    expect(p.energyDb).toBeCloseTo(-12.34, 6)
    expect(p.phase).toBe('decaying')
    expect(p.decayProgressPct).toBeCloseTo(30.85, 3)
  })

  it('marks converged when energy reaches or passes the -40 dB end criteria and clamps progress to 100', () => {
    const line =
      '[@    12m01s] Timestep:       70200 || Speed:   60.1 MC/s (9.300e-03 s/TS) || Energy: ~2.00e-14 (-42.10dB)'
    const p = parseOpenEmsProgress(line, '')
    expect(p.energyDb).toBeCloseTo(-42.1, 6)
    expect(p.phase).toBe('converged')
    expect(p.decayProgressPct).toBe(100)
  })

  it('treats -0.5 dB as decaying and below -0.5 dB as ramping (boundary)', () => {
    const decaying = parseOpenEmsProgress(
      '[@ 10s] Timestep: 100 || Speed: 50.0 MC/s (1.0e-02 s/TS) || Energy: ~1e-9 (- 0.50dB)',
      '',
    )
    expect(decaying.phase).toBe('decaying')
    expect(decaying.decayProgressPct).toBeCloseTo(1.25, 4)

    const ramping = parseOpenEmsProgress(
      '[@ 5s] Timestep: 50 || Speed: 50.0 MC/s (1.0e-02 s/TS) || Energy: ~1e-9 (- 0.40dB)',
      '',
    )
    expect(ramping.phase).toBe('ramping')
    expect(ramping.decayProgressPct).toBeCloseTo(1.0, 4)
  })

  it('honors a custom endCriteriaDb for both phase and decay progress', () => {
    const line =
      '[@ 1m] Timestep: 3000 || Speed: 60.0 MC/s (9.000e-03 s/TS) || Energy: ~1e-8 (-15.00dB)'
    const p = parseOpenEmsProgress(line, '', -30)
    expect(p.phase).toBe('decaying')
    expect(p.decayProgressPct).toBeCloseTo(50, 4)

    const converged = parseOpenEmsProgress(
      '[@ 2m] Timestep: 6000 || Speed: 60.0 MC/s (9.000e-03 s/TS) || Energy: ~1e-12 (-31.00dB)',
      '',
      -30,
    )
    expect(converged.phase).toBe('converged')
    expect(converged.decayProgressPct).toBe(100)
  })

  it('uses the last (latest) telemetry line when the tail contains multiple timesteps', () => {
    const stdout = [
      '[@     0m10s] Timestep:          100 || Speed:   55.0 MC/s (9.800e-03 s/TS) || Energy: ~3.00e-11 (- 0.00dB)',
      'some noise line without telemetry',
      TELEMETRY_LINE_9375,
      '[@     5m00s] Timestep:        29300 || Speed:   62.5 MC/s (8.900e-03 s/TS) || Energy: ~1.50e-10 (- 3.20dB)',
    ].join('\n')
    const p = parseOpenEmsProgress(stdout, '')
    expect(p.timestep).toBe(29300)
    expect(p.speedMcs).toBeCloseTo(62.5, 6)
    expect(p.secPerTs).toBeCloseTo(8.9e-3, 8)
    expect(p.energyDb).toBeCloseTo(-3.2, 6)
    expect(p.elapsedLabel).toBe('5m00s')
    expect(p.phase).toBe('decaying')
  })

  it('returns a neutral unknown result for empty or whitespace-only logs', () => {
    for (const [out, err] of [
      ['', ''],
      ['   \n\t\n', '  \r\n '],
    ]) {
      const p = parseOpenEmsProgress(out, err)
      expect(p).toEqual({
        timestep: null,
        speedMcs: null,
        secPerTs: null,
        energyDb: null,
        elapsedLabel: null,
        phase: 'unknown',
        decayProgressPct: 0,
        hasGeometryWarning: false,
        geometryWarningCount: 0,
      })
    }
  })

  it('keeps parsed timestep but unknown phase when energy is absent', () => {
    const p = parseOpenEmsProgress('[@ 3s] Timestep: 42 || Speed: 51.0 MC/s (1.0e-02 s/TS)', '')
    expect(p.timestep).toBe(42)
    expect(p.energyDb).toBeNull()
    expect(p.phase).toBe('unknown')
    expect(p.decayProgressPct).toBe(0)
  })

  it('detects Polyhedron_Builder / invalid faces / invalud faces / not a closed surface warnings in stderr', () => {
    const stderr = [
      'Warning: CGAL Polyhedron_Builder failed for resonator_1.stl',
      '  invalid faces detected in surface',
      '  invalud faces detected in another surface',
      'STL input is not a closed surface',
      'normal solver log line',
    ].join('\n')
    const p = parseOpenEmsProgress(TELEMETRY_LINE_9375, stderr)
    expect(p.hasGeometryWarning).toBe(true)
    expect(p.geometryWarningCount).toBe(4)
    // Telemetry still parses normally alongside geometry warnings.
    expect(p.timestep).toBe(9375)
    expect(p.phase).toBe('ramping')
  })

  it('counts multiple warning lines case-insensitively and ignores clean stderr', () => {
    const clean = parseOpenEmsProgress(TELEMETRY_LINE_9375, 'openEMS: using 4 threads\n')
    expect(clean.hasGeometryWarning).toBe(false)
    expect(clean.geometryWarningCount).toBe(0)

    const warn = parseOpenEmsProgress(
      '',
      'polyhedron_builder: bad face\nNOT A CLOSED SURFACE\nInvalid Faces count=3\n',
    )
    expect(warn.hasGeometryWarning).toBe(true)
    expect(warn.geometryWarningCount).toBe(3)
  })
})

describe('getOpenEmsHighQAdvisory', () => {
  const BASE: OpenEmsHighQAdvisoryParams = {
    solver: 'openems',
    exportOnly: false,
    filterKind: 'waveguide_iris',
    centerFreqMhz: 2400,
    bandwidthMhz: 100,
    openemsMode: 'native_cli',
    palaceAvailable: false,
    hfssReady: true,
  }

  it('warns for waveguide_iris + native_cli + hfssReady and mentions native XML TE10, AddRectWaveGuidePort and local HFSS', () => {
    const adv = getOpenEmsHighQAdvisory(BASE)
    expect(adv).not.toBeNull()
    expect(adv!.level).toBe('warn')
    expect(adv!.fbwPct).toBeCloseTo(4.17, 2)
    expect(adv!.title).toContain('原生 XML')
    expect(adv!.title).toContain('TE10')
    expect(adv!.detail).toContain('AddRectWaveGuidePort')
    expect(adv!.detail).toContain('本机 Ansys HFSS（频域 FEM）')
    expect(adv!.detail).not.toContain('AWS Palace（频域 FEM）')
    expect(adv!.detail).toContain('-0.00 dB')
    expect(adv!.detail).toContain('-50 dB')
  })

  it('mentions AWS Palace (FEM) when palaceAvailable is true and omits native-XML note for Python mode', () => {
    const adv = getOpenEmsHighQAdvisory({
      ...BASE,
      openemsMode: 'python',
      palaceAvailable: true,
      hfssReady: true,
    })
    expect(adv).not.toBeNull()
    expect(adv!.level).toBe('warn')
    expect(adv!.detail).toContain('本机 Ansys HFSS（频域 FEM）')
    expect(adv!.detail).toContain('AWS Palace（频域 FEM）')
    expect(adv!.detail).not.toContain('AddRectWaveGuidePort')
    expect(adv!.title).not.toContain('原生 XML')
  })

  it('still advises for high-Q families even when wideband, and handles no local FEM alternative', () => {
    const adv = getOpenEmsHighQAdvisory({
      ...BASE,
      filterKind: 'coaxial_cavity',
      centerFreqMhz: 2000,
      bandwidthMhz: 400,
      openemsMode: 'native_cli',
      hfssReady: false,
      palaceAvailable: false,
    })
    expect(adv).not.toBeNull()
    expect(adv!.level).toBe('warn')
    expect(adv!.fbwPct).toBeCloseTo(20, 4)
    expect(adv!.detail).not.toContain('本机 Ansys HFSS（频域 FEM）')
    expect(adv!.detail).not.toContain('AWS Palace（频域 FEM）')
    expect(adv!.detail).not.toContain('AddRectWaveGuidePort')
    expect(adv!.detail).toContain('仅打包导出求解文件')
  })

  it('covers waveguide_circular, dielectric_resonator and diplexer_manifold high-Q kinds', () => {
    for (const filterKind of ['waveguide_circular', 'dielectric_resonator', 'diplexer_manifold']) {
      const adv = getOpenEmsHighQAdvisory({ ...BASE, filterKind })
      expect(adv, filterKind).not.toBeNull()
      expect(adv!.level).toBe('warn')
    }
  })

  it('advises on narrowband metallic SIW cavity (< 8% FBW) but not on wideband SIW', () => {
    const narrow = getOpenEmsHighQAdvisory({
      ...BASE,
      filterKind: 'siw_cavity',
      centerFreqMhz: 10000,
      bandwidthMhz: 100,
      openemsMode: 'python',
      hfssReady: false,
      palaceAvailable: false,
    })
    expect(narrow).not.toBeNull()
    expect(narrow!.fbwPct).toBeCloseTo(1, 4)
    expect(narrow!.level).toBe('info')

    const narrowWithHfss = getOpenEmsHighQAdvisory({
      ...BASE,
      filterKind: 'siw_cavity',
      centerFreqMhz: 10000,
      bandwidthMhz: 100,
      openemsMode: 'python',
      hfssReady: true,
    })
    expect(narrowWithHfss).not.toBeNull()
    expect(narrowWithHfss!.level).toBe('warn')

    const wide = getOpenEmsHighQAdvisory({
      ...BASE,
      filterKind: 'siw_cavity',
      centerFreqMhz: 10000,
      bandwidthMhz: 1500,
      openemsMode: 'python',
    })
    expect(wide).toBeNull()
  })

  it('returns null for planar microstrip filters even when narrowband', () => {
    expect(
      getOpenEmsHighQAdvisory({
        ...BASE,
        filterKind: 'microstrip_hairpin',
        openemsMode: 'python',
        hfssReady: false,
      }),
    ).toBeNull()
    expect(
      getOpenEmsHighQAdvisory({
        ...BASE,
        filterKind: 'microstrip_hairpin',
        centerFreqMhz: 2400,
        bandwidthMhz: 10,
      }),
    ).toBeNull()
  })

  it('returns null for Palace solver and for exportOnly mode', () => {
    expect(getOpenEmsHighQAdvisory({ ...BASE, solver: 'palace' })).toBeNull()
    expect(getOpenEmsHighQAdvisory({ ...BASE, exportOnly: true })).toBeNull()
    expect(
      getOpenEmsHighQAdvisory({ ...BASE, filterKind: 'coaxial_cavity', exportOnly: true }),
    ).toBeNull()
  })

  it('handles invalid frequency inputs without producing NaN', () => {
    const adv = getOpenEmsHighQAdvisory({
      ...BASE,
      centerFreqMhz: 0,
      bandwidthMhz: 0,
    })
    expect(adv).not.toBeNull()
    expect(adv!.fbwPct).toBe(0)
    expect(adv!.detail).not.toContain('NaN')
    expect(adv!.detail).not.toContain('FBW≈')

    expect(
      getOpenEmsHighQAdvisory({
        ...BASE,
        filterKind: 'siw_cavity',
        centerFreqMhz: 0,
        bandwidthMhz: 0,
      }),
    ).toBeNull()
  })
})
