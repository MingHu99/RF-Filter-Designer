/**
 * Sanitizer and persistence helpers for Wave 3 RF filter families
 * (Rectangular Waveguide Iris, Dielectric Resonator TE01d, Stub Bandstop).
 */

export interface Wave3FamilyData {
  waveguide: Record<string, unknown> | null
  dr: Record<string, unknown> | null
  bandstop: Record<string, unknown> | null
}

export const EMPTY_WAVE3_FAMILY_DATA: Wave3FamilyData = {
  waveguide: null,
  dr: null,
  bandstop: null,
}

function asPlainObject(raw: unknown): Record<string, unknown> | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  return raw as Record<string, unknown>
}

export function sanitizeWave3FamilyData(raw: unknown): Wave3FamilyData {
  const obj = asPlainObject(raw)
  if (!obj) return { ...EMPTY_WAVE3_FAMILY_DATA }
  return {
    waveguide: asPlainObject(obj.waveguide),
    dr: asPlainObject(obj.dr),
    bandstop: asPlainObject(obj.bandstop),
  }
}

export function hasWave3FamilyData(data: Wave3FamilyData | null | undefined): boolean {
  if (!data) return false
  return Boolean(data.waveguide || data.dr || data.bandstop)
}
