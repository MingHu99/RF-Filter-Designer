import { describe, expect, it } from 'vitest'
import {
  DEFAULT_CAVITY_CONFIG,
  clampCavityConfig,
} from '../store/cavityInvariants'
import {
  buildCoaxialGeometryPayload,
  computeMatrixTargets,
} from '../lib/payloads/coaxialPayload'
import { buildHfssComVariables } from '../lib/payloads/hfssSyncVars'
import {
  recommendTopDielectricRingDims,
  serializeTopDielectricPayload,
} from '../lib/payloads/coaxDielectric'

describe('Phase 1 Coaxial Top-End Localized Dielectric Loading', () => {
  it('enforces circular straight_rod mutual consistency and clamps ceramic ring bounds', () => {
    const start = {
      ...DEFAULT_CAVITY_CONFIG,
      postStyle: 'top_hat_disk' as const,
      postCrossSection: 'square' as const,
      cavityWidthMm: 24,
      cavityHeightMm: 27,
      rodDiameterMm: 8,
      rodLengthMm: 24.5,
      tuningScrewDiameterMm: 3,
      tuningScrewDepthMm: 0.5,
    }

    // Enabling topDiel auto-switches to circular straight_rod
    const enabledRes = clampCavityConfig(start, {
      topDielEnabled: true,
      topDielEr: 9.8,
      topDielTanD: 0.0002,
      topDielOdMm: 8.0,
      topDielIdMm: 4.0,
      topDielThicknessMm: 1.5,
    })
    expect(enabledRes.next.topDielEnabled).toBe(true)
    expect(enabledRes.next.postStyle).toBe('straight_rod')
    expect(enabledRes.next.postCrossSection).toBe('circular')
    expect(enabledRes.destructiveChange).toBe(true)

    // Switching post style away from straight_rod disables topDiel automatically
    const switched = clampCavityConfig(enabledRes.next, { postStyle: 'hollow_post' })
    expect(switched.next.topDielEnabled).toBe(false)

    // Excessive thickness gets clamped below top gap - min air clearance
    const thickClamped = clampCavityConfig(enabledRes.next, { topDielThicknessMm: 5.0 })
    expect(thickClamped.next.topDielThicknessMm).toBeLessThanOrEqual(2.5 - 0.12 + 1e-6)
  })

  it('serializes top_diel_* cleanly and guards rod-to-lid clearance in coaxialPayload', () => {
    const cfg = {
      ...DEFAULT_CAVITY_CONFIG,
      cavityWidthMm: 24,
      cavityHeightMm: 20.5,
      rodDiameterMm: 8,
      rodLengthMm: 18.5,
      postStyle: 'straight_rod' as const,
      postCrossSection: 'circular' as const,
      topDielEnabled: true,
      topDielPreset: 'alumina_996' as const,
      topDielEr: 9.8,
      topDielTanD: 0.0002,
      topDielOdMm: 8.0,
      topDielIdMm: 4.0,
      topDielThicknessMm: 1.5,
    }
    const serialized = serializeTopDielectricPayload(cfg)
    expect(serialized.top_diel_enabled).toBe(true)
    expect(serialized.top_diel_er).toBe(9.8)
    expect(serialized.top_diel_tan_d).toBe(0.0002)
    expect(serialized.top_diel_od_mm).toBe(8)
    expect(serialized.top_diel_id_mm).toBe(4)
    expect(serialized.top_diel_thickness_mm).toBe(1.5)

    const mat = [
      [0, 1.0, 0, 0, 0, 0],
      [1.0, 0.15, 0.85, 0, 0, 0],
      [0, 0.85, 0, 0.72, 0, 0],
      [0, 0, 0.72, 0, 0.85, 0],
      [0, 0, 0, 0.85, -0.15, 1.0],
      [0, 0, 0, 0, 1.0, 0],
    ]
    const spec = { order: 4, center_freq_mhz: 2400, bandwidth_mhz: 100 }
    const targets = computeMatrixTargets(mat, spec)
    const payload = buildCoaxialGeometryPayload({
      spec,
      cavityConfig: cfg,
      refMatrix: mat,
      matrixTargets: targets,
    })
    expect(payload.top_diel_enabled).toBe(true)
    expect(payload.top_diel_er).toBe(9.8)
    expect(payload.top_diel_od_mm).toBe(8)
    expect(payload.top_diel_id_mm).toBe(4)
    expect(payload.top_diel_thickness_mm).toBe(1.5)
    // Every cavity retains safe air gap above ceramic ring (cavH - max(rodL) >= t_d + 0.15)
    const rods = payload.rod_lengths_mm as number[]
    const cavH = payload.cavity_height_mm as number
    expect(cavH - Math.max(...rods)).toBeGreaterThanOrEqual(1.64)
  })

  it('recommends safe concentric ceramic ring dimensions for both standard and mmWave cavities', () => {
    const std = recommendTopDielectricRingDims({
      cavityWidthMm: 24,
      rodDiameterMm: 8,
      topGapMm: 2.5,
      tuningScrewDiameterMm: 3,
      tuningScrewDepthMm: 0.5,
    })
    expect(std.odMm).toBe(8)
    expect(std.idMm).toBeGreaterThanOrEqual(3.6)
    expect(std.thicknessMm).toBeGreaterThan(0.5)
    expect(std.thicknessMm).toBeLessThan(2.5)

    const mmw = recommendTopDielectricRingDims({
      cavityWidthMm: 3.2,
      rodDiameterMm: 1.0,
      topGapMm: 0.6,
      tuningScrewDiameterMm: 0.8,
      tuningScrewDepthMm: 0.0,
    })
    expect(mmw.odMm).toBeLessThan(3.2)
    expect(mmw.thicknessMm).toBeLessThan(0.6)
  })

  it('syncs top_diel_* variables in buildHfssComVariables and clamps narrow-bore per-cavity screws', () => {
    const cfgRing = {
      ...DEFAULT_CAVITY_CONFIG,
      cavityWidthMm: 20,
      cavityHeightMm: 20,
      rodDiameterMm: 6,
      rodLengthMm: 16.5,
      postStyle: 'straight_rod' as const,
      postCrossSection: 'circular' as const,
      tuningScrewDiameterMm: 3.0,
      tuningScrewDepthMm: 2.5,
      topDielEnabled: true,
      topDielOdMm: 7.0,
      topDielIdMm: 4.0,
      topDielThicknessMm: 2.0,
    }
    const varsRing = buildHfssComVariables({
      geomPayload: {
        rod_lengths_mm: [16.5, 16.5, 16.5],
        tuning_screw_depths_mm: [1.0, 1.0, 1.0],
        iris_widths_mm: [7.0, 7.0],
        tap_heights_mm: [5.0, 5.0],
        top_diel_enabled: true,
        top_diel_od_mm: 7.0,
        top_diel_id_mm: 4.0,
        top_diel_thickness_mm: 2.0,
      },
      cavityConfig: cfgRing,
      isOpenChannel: false,
      effectivePostSpacings: [],
      isHalfTarget: false,
    })
    expect(varsRing.top_diel_od).toBe('7.0000mm')
    expect(varsRing.top_diel_id).toBe('4.0000mm')
    expect(varsRing.top_diel_t).toBe('2.0000mm')

    // Solid disk (id=0): must omit top_diel_id (no zero-radius cylinder!) AND clamp per-cavity screw above ceramic top!
    const varsSolid = buildHfssComVariables({
      geomPayload: {
        rod_lengths_mm: [16.5, 16.5, 16.5],
        tuning_screw_depths_mm: [0.5, 0.5, 0.5],
        iris_widths_mm: [7.0, 7.0],
        tap_heights_mm: [5.0, 5.0],
        top_diel_enabled: true,
        top_diel_od_mm: 7.0,
        top_diel_id_mm: 0.0,
        top_diel_thickness_mm: 2.0,
      },
      cavityConfig: { ...cfgRing, topDielIdMm: 0 },
      isOpenChannel: false,
      effectivePostSpacings: [],
      isHalfTarget: false,
    })
    expect(varsSolid.top_diel_id).toBeUndefined()
    expect(varsSolid.top_diel_t).toBe('2.0000mm')

    const mat3 = [
      [0, 1.0, 0, 0, 0],
      [1.0, 0, 0.85, 0, 0],
      [0, 0.85, 0, 0.85, 0],
      [0, 0, 0.85, 0, 1.0],
      [0, 0, 0, 1.0, 0],
    ]
    const spec3 = { order: 3, center_freq_mhz: 2400, bandwidth_mhz: 100 }
    const payloadSolid = buildCoaxialGeometryPayload({
      spec: spec3,
      cavityConfig: { ...cfgRing, topDielIdMm: 0.0 },
      refMatrix: mat3,
      matrixTargets: computeMatrixTargets(mat3, spec3),
      liveOverrides: { perScrewDepths: [3.0, 3.0, 3.0] },
    })
    const depths = payloadSolid.tuning_screw_depths_mm as number[]
    const rods = payloadSolid.rod_lengths_mm as number[]
    const cavH = payloadSolid.cavity_height_mm as number
    depths.forEach((d, i) => {
      expect(d).toBeLessThanOrEqual(cavH - rods[i] - 2.0 - 0.15 + 1e-3)
    })
  })
})
