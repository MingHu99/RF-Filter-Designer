import { describe, expect, it } from 'vitest'
import {
  EMPTY_WAVE3_FAMILY_DATA,
  hasWave3FamilyData,
  sanitizeWave3FamilyData,
} from '../lib/wave3FamilyPersistence'

describe('wave3FamilyPersistence (Wave E3 family workspace persistence)', () => {
  it('returns empty structure for null, undefined, primitives, or arrays', () => {
    expect(sanitizeWave3FamilyData(null)).toEqual(EMPTY_WAVE3_FAMILY_DATA)
    expect(sanitizeWave3FamilyData(undefined)).toEqual(EMPTY_WAVE3_FAMILY_DATA)
    expect(sanitizeWave3FamilyData('bad')).toEqual(EMPTY_WAVE3_FAMILY_DATA)
    expect(sanitizeWave3FamilyData([1, 2, 3])).toEqual(EMPTY_WAVE3_FAMILY_DATA)
    expect(hasWave3FamilyData(EMPTY_WAVE3_FAMILY_DATA)).toBe(false)
  })

  it('preserves valid waveguide, dr, and bandstop sub-objects while rejecting malformed entries', () => {
    const clean = sanitizeWave3FamilyData({
      waveguide: { band: 'WR-90', iris_widths_mm: [11.1, 7.6] },
      dr: ['not-an-object'],
      bandstop: { order: 3, notch_depth_db: 40 },
    })
    expect(clean.waveguide).toEqual({ band: 'WR-90', iris_widths_mm: [11.1, 7.6] })
    expect(clean.dr).toBeNull()
    expect(clean.bandstop).toEqual({ order: 3, notch_depth_db: 40 })
    expect(hasWave3FamilyData(clean)).toBe(true)
  })

  it('detects active family presence across each individual family', () => {
    expect(hasWave3FamilyData({ waveguide: { band: 'WR-28' }, dr: null, bandstop: null })).toBe(true)
    expect(hasWave3FamilyData({ waveguide: null, dr: { er: 36 }, bandstop: null })).toBe(true)
    expect(hasWave3FamilyData({ waveguide: null, dr: null, bandstop: { order: 5 } })).toBe(true)
    expect(hasWave3FamilyData(null)).toBe(false)
  })
})
