import { describe, expect, it } from 'vitest'
import {
  buildFullRecommendedCavityPatch,
  computeCavityRecommendations,
} from '../lib/cavityRecommendation'

const BASE_CFG = {
  cavityWidthMm: 18,
  cavityHeightMm: 18,
  rodDiameterMm: 6,
  rodLengthMm: 10,
  postStyle: 't_shaped_sir' as const,
  feedthroughPreset: 'bead_050' as const,
  feedthroughSleeveDiameterMm: 3,
  tuningScrewDepthMm: 0.5,
  tuningScrewDiameterMm: 2,
}

describe('computeCavityRecommendations', () => {
  it('recommends sensible ~13mm cavity width & height for 5100 MHz T-SIR and flags 18mm as above range', () => {
    const rec = computeCavityRecommendations(5100, BASE_CFG)
    expect(rec.quarterWaveMm).toBeCloseTo(14.7, 1)
    expect(rec.cavityWidthMm.value).toBeGreaterThanOrEqual(11)
    expect(rec.cavityWidthMm.value).toBeLessThanOrEqual(15)
    expect(rec.cavityHeightMm.value).toBeGreaterThanOrEqual(11)
    expect(rec.cavityHeightMm.value).toBeLessThanOrEqual(16)
    expect(BASE_CFG.cavityWidthMm).toBeGreaterThan(rec.cavityWidthMm.max)
  })

  it('scales dimensions down cleanly for 28 GHz mmWave cavities and recommends Invar36 screw material', () => {
    const rec = computeCavityRecommendations(28000, {
      ...BASE_CFG,
      cavityWidthMm: 2.4,
      cavityHeightMm: 2.2,
      rodDiameterMm: 0.7,
      rodLengthMm: 1.5,
    })
    expect(rec.cavityWidthMm.value).toBeLessThan(3.0)
    expect(rec.cavityHeightMm.value).toBeLessThan(3.0)
    expect(rec.screwMaterial.id).toBe('invar_silver')
    expect(rec.tuningScrew.d).toBeLessThanOrEqual(1.2)
  })

  it('produces a self-consistent full cavity patch via buildFullRecommendedCavityPatch', () => {
    const patch = buildFullRecommendedCavityPatch(5100, BASE_CFG)
    expect(patch.cavityWidthMm).toBeDefined()
    expect(patch.cavityHeightMm).toBeDefined()
    expect(patch.rodDiameterMm!).toBeLessThan(patch.cavityWidthMm! * 0.45)
    expect(patch.rodLengthMm!).toBeLessThan(patch.cavityHeightMm! - 1.5)
    expect(patch.topHatDiameterMm!).toBeGreaterThan(patch.rodDiameterMm!)
    expect(patch.topHatDiameterMm!).toBeLessThan(patch.cavityWidthMm! * 0.75)
    expect(patch.wallThicknessMm).toBeGreaterThan(0)
    expect(patch.coverThicknessMm).toBeGreaterThan(0)
    expect(patch.tapConnectionStyle).toBe('integral_arm')
    expect(patch.tapArmThicknessMm!).toBeGreaterThanOrEqual(0.45)
    expect(patch.tapWallClearanceMm!).toBeGreaterThanOrEqual(0.48)
    expect(patch.feedthroughPinProtrusionMm!).toBeGreaterThan(patch.tapWallClearanceMm! + 0.35)
  })

  it('produces a clean machinable Z-bracket at X-band (10 GHz) with >= 0.44 mm air gap to post', () => {
    const patch = buildFullRecommendedCavityPatch(10000, {
      ...BASE_CFG,
      postStyle: 'straight_rod',
      feedthroughPreset: 'bead_038',
      feedthroughSleeveDiameterMm: 2.5,
    })
    const avail = 0.5 * (patch.cavityWidthMm! - patch.rodDiameterMm!)
    const zSpan = avail - patch.tapWallClearanceMm!
    expect(patch.tapConnectionStyle).toBe('integral_arm')
    // Arm thickness & wall clearance must leave generous radial span for a non-fusing 3-piece Z-bracket
    expect(patch.tapArmThicknessMm!).toBeLessThanOrEqual(0.75)
    expect(zSpan - patch.tapArmThicknessMm!).toBeGreaterThanOrEqual(0.6)
    // Pin must overlap the landing shelf without touching the resonator post
    expect(patch.feedthroughPinProtrusionMm!).toBeGreaterThanOrEqual(patch.tapWallClearanceMm! + 0.4)
    expect(patch.feedthroughPinProtrusionMm!).toBeLessThanOrEqual(avail - 0.5)
    // Vertical separation between root tap arm and landing shelf must stay cleanly open
    const zShelfBot = patch.portHeightInMm! - 0.19 - patch.tapArmThicknessMm!
    const zRootTop = patch.tapHeightInMm! + 0.5 * patch.tapArmThicknessMm!
    expect(zShelfBot - zRootTop).toBeGreaterThan(0.4)
    // Must also satisfy coaxialDfmLint top_port_clash (>= 4.5 mm clearance below top cover)
    expect(patch.cavityHeightMm! - patch.portHeightInMm!).toBeGreaterThanOrEqual(4.5)
  })

  it('satisfies top_port_clash at 10 GHz loaded-post and DFM-EDM-01 (>= 0.50 mm) on Ku/Ka-band', () => {
    const patch10Loaded = buildFullRecommendedCavityPatch(10000, {
      ...BASE_CFG,
      postStyle: 't_shaped_sir',
      feedthroughPreset: 'bead_038',
      feedthroughSleeveDiameterMm: 2.5,
    })
    expect(patch10Loaded.cavityHeightMm! - patch10Loaded.portHeightInMm!).toBeGreaterThanOrEqual(4.5)
    expect(patch10Loaded.tapWallClearanceMm!).toBeGreaterThanOrEqual(0.5)

    for (const fMhz of [18000, 28000]) {
      const pKu = buildFullRecommendedCavityPatch(fMhz, {
        ...BASE_CFG,
        postStyle: 'straight_rod',
        feedthroughPreset: 'conn_185_ptfe_030',
        feedthroughSleeveDiameterMm: 1.8,
      })
      const radialAvail = 0.5 * (pKu.cavityWidthMm! - pKu.rodDiameterMm!)
      if (radialAvail >= 0.85) {
        expect(pKu.tapWallClearanceMm!).toBeGreaterThanOrEqual(0.5)
      }
    }
  })
})
