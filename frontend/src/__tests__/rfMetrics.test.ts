import { describe, expect, it } from 'vitest'
import {
  computeLiveKpis,
  deriveDefaultMasks,
  evaluateMasks,
  mapNormalizedOmegaToMhz,
} from '../lib/rfMetrics'
import type { FilterSpec, FrequencyResponse, SpecMaskRule } from '../types/filter'

const BP_SPEC: FilterSpec = {
  name: 'Test_BP_2400',
  filter_type: 'bandpass',
  prototype: 'chebyshev',
  order: 4,
  return_loss_db: 20,
  stopband_attenuation_db: 60,
  center_freq_mhz: 2400,
  bandwidth_mhz: 100,
  topology: 'cq',
  transmission_zeros: [
    { real: 0, imag: -1.8 },
    { real: 0, imag: 1.8 },
  ],
  unloaded_q: 3000,
}

describe('rfMetrics — frequency mapping, masks & KPIs', () => {
  it('preserves exact geometric symmetry f(+w) * f(-w) == f0^2 for bandpass filters', () => {
    const fPlus = mapNormalizedOmegaToMhz(BP_SPEC, 1.5)
    const fMinus = mapNormalizedOmegaToMhz(BP_SPEC, -1.5)
    expect(Math.sqrt(fPlus * fMinus)).toBeCloseTo(BP_SPEC.center_freq_mhz, 5)
    expect(mapNormalizedOmegaToMhz(BP_SPEC, 0)).toBeCloseTo(BP_SPEC.center_freq_mhz, 6)
  })

  it('scales lowpass omega linearly by cutoff frequency', () => {
    const lpfSpec: FilterSpec = { ...BP_SPEC, filter_type: 'lowpass', bandwidth_mhz: 1500 }
    expect(mapNormalizedOmegaToMhz(lpfSpec, 2.0)).toBeCloseTo(3000, 6)
    expect(mapNormalizedOmegaToMhz(lpfSpec, -1.5)).toBeCloseTo(2250, 6)
  })

  it('evaluates pass, fail, and uncovered spec masks accurately', () => {
    const resp: FrequencyResponse = {
      freq_mhz: [2200, 2360, 2400, 2440, 2600],
      omega_norm: [-4.0, -0.8, 0.0, 0.8, 4.0],
      s11_db: [-0.5, -22.0, -25.0, -21.0, -0.5],
      s21_db: [-45.0, -0.5, -0.35, -0.5, -45.0],
      s22_db: [-0.5, -22.0, -25.0, -21.0, -0.5],
      s11_re: [0.9, 0.05, 0.03, 0.05, 0.9],
      s11_im: [0.1, 0.02, 0.01, -0.02, -0.1],
      s21_re: [0.005, 0.9, 0.96, 0.9, 0.005],
      s21_im: [0.001, 0.1, 0.0, -0.1, -0.001],
      s11_phase_deg: [10, 20, 0, -20, -10],
      s21_phase_deg: [0, -30, -90, -150, -180],
      group_delay_ns: [2.0, 6.0, 5.2, 6.1, 2.0],
    }
    const masks: SpecMaskRule[] = [
      { id: 'pb-rl', parameter: 's11', f_start_mhz: 2360, f_stop_mhz: 2440, limit_db: -20, comparator: 'le' },
      { id: 'sb-hi', parameter: 's21', f_start_mhz: 2550, f_stop_mhz: 2650, limit_db: -40, comparator: 'le' },
    ]
    const passEval = evaluateMasks(resp, masks)
    expect(passEval?.overall).toBe('pass')
    expect(passEval?.passCount).toBe(2)

    const failEval = evaluateMasks(resp, [
      ...masks,
      { id: 'too-tight', parameter: 's11', f_start_mhz: 2360, f_stop_mhz: 2440, limit_db: -24, comparator: 'le' },
    ])
    expect(failEval?.overall).toBe('fail')
    expect(failEval?.failCount).toBe(1)

    const uncovEval = evaluateMasks(resp, [
      { id: 'outside', parameter: 's21', f_start_mhz: 5000, f_stop_mhz: 5200, limit_db: -30, comparator: 'le' },
    ])
    expect(uncovEval?.overall).toBe('uncovered')

    const partialEval = evaluateMasks(resp, [
      { id: 'half-outside', parameter: 's21', f_start_mhz: 2550, f_stop_mhz: 3200, limit_db: -40, comparator: 'le' },
    ])
    expect(partialEval?.overall).toBe('partial')
    expect(partialEval?.allPassed).toBe(false)
    expect(partialEval?.partialCount).toBe(1)
  })

  it('computes live passband RL, IL at f0, and default masks', () => {
    const defaultMasks = deriveDefaultMasks(BP_SPEC)
    expect(defaultMasks.length).toBeGreaterThanOrEqual(2)
    const resp: FrequencyResponse = {
      freq_mhz: [2352.5, 2380, 2400, 2420, 2447.5],
      omega_norm: [-0.95, -0.4, 0.0, 0.4, 0.95],
      s11_db: [-20.0, -23.0, -28.0, -23.0, -20.0],
      s21_db: [-0.6, -0.4, -0.32, -0.4, -0.6],
      s22_db: [-20.0, -23.0, -28.0, -23.0, -20.0],
      s11_re: [0.1, 0.05, 0.03, 0.05, 0.1],
      s11_im: [0.01, 0.01, 0.0, -0.01, -0.01],
      s21_re: [0.9, 0.94, 0.96, 0.94, 0.9],
      s21_im: [0.05, 0.02, 0.0, -0.02, -0.05],
      s11_phase_deg: [10, 5, 0, -5, -10],
      s21_phase_deg: [0, -45, -90, -135, -180],
      group_delay_ns: [7.0, 5.5, 5.0, 5.5, 7.0],
    }
    const kpis = computeLiveKpis(resp, BP_SPEC, null, defaultMasks)
    expect(kpis.passbandRlDb).toBeCloseTo(20.0, 3)
    expect(kpis.ilAtF0Db).toBeCloseTo(0.32, 3)
  })
})
