import { describe, expect, it } from 'vitest'
import { evaluateAutoAsmAdvice } from '../lib/autoAsmAdvisor'

const BASE_INPUT = {
  job: null,
  history: [],
  isActive: false,
  mode: 'design_screwless' as const,
  targetRlDb: 20,
  maxIters: 10,
  fixedScrewMm: 0.5,
  centerFreqMhz: 5100,
  bandwidthMhz: 300,
  cavityWidthMm: 18,
  cavityHeightMm: 18,
}

describe('evaluateAutoAsmAdvice', () => {
  it('warns when idle in screw_tune mode and recommends switching to design_screwless', () => {
    const advice = evaluateAutoAsmAdvice({
      ...BASE_INPUT,
      mode: 'screw_tune',
    })
    expect(advice.kind).toBe('idle')
    expect(advice.tone).toBe('warn')
    expect(advice.activeStep).toBe(1)
    expect(advice.primaryAction).toBe('switch_to_design_and_restart')
  })

  it('diagnoses screw_tune locked & stuck when max iterations hit with RL=0.01 dB and off-band f_mid', () => {
    const advice = evaluateAutoAsmAdvice({
      ...BASE_INPUT,
      mode: 'screw_tune',
      maxIters: 6,
      job: {
        job_id: 'asm_test_1',
        status: 'completed',
        mode: 'screw_tune',
        converged: false,
        max_iterations: 6,
        best_rl_db: 0.01,
      },
      history: [
        { iter: 0, stage: 'coarse', pb_rl_db: 0.01, err_norm: 4.0008, f_mid_mhz: 4800 },
        { iter: 5, stage: 'fine', pb_rl_db: 0.01, err_norm: 4.9282, f_mid_mhz: 4810 },
      ],
    })
    expect(advice.kind).toBe('screw_locked_stuck')
    expect(advice.tone).toBe('warn')
    expect(advice.primaryAction).toBe('switch_to_design_and_restart')
    expect(advice.detail).toContain('4810')
    expect(advice.detail).toContain('0.50 mm')
  })

  it('recommends resume when design_screwless is making progress but hit max_iterations', () => {
    const advice = evaluateAutoAsmAdvice({
      ...BASE_INPUT,
      mode: 'design_screwless',
      maxIters: 6,
      job: {
        job_id: 'asm_test_2',
        status: 'completed',
        mode: 'design_screwless',
        converged: false,
        max_iterations: 6,
        best_rl_db: 14.8,
      },
      history: [
        { iter: 0, stage: 'coarse', pb_rl_db: 3.2, err_norm: 2.1 },
        { iter: 5, stage: 'fine', pb_rl_db: 14.8, err_norm: 0.42 },
      ],
    })
    expect(advice.kind).toBe('improving_continue')
    expect(advice.primaryAction).toBe('resume_more_iters')
    expect(advice.secondaryAction).toBe('apply_best')
  })

  it('marks converged and highlights Step 4 apply + CME actions when RL meets target', () => {
    const advice = evaluateAutoAsmAdvice({
      ...BASE_INPUT,
      job: {
        job_id: 'asm_test_3',
        status: 'completed',
        converged: true,
        best_rl_db: 22.4,
      },
      history: [{ iter: 4, stage: 'fine', pb_rl_db: 22.4, err_norm: 0.02 }],
    })
    expect(advice.kind).toBe('converged')
    expect(advice.tone).toBe('ok')
    expect(advice.activeStep).toBe(4)
    expect(advice.primaryAction).toBe('apply_best')
    expect(advice.secondaryAction).toBe('pull_cme')
  })

  it('distinguishes coarse/unverified target RL from true backend final convergence', () => {
    const advice = evaluateAutoAsmAdvice({
      ...BASE_INPUT,
      job: {
        job_id: 'asm_test_4',
        status: 'completed',
        converged: false,
        best_rl_db: 21.5,
      },
      history: [{ iter: 2, stage: 'coarse', pb_rl_db: 21.5, err_norm: 0.14 }],
    })
    expect(advice.kind).toBe('target_rl_unverified')
    expect(advice.tone).toBe('warn')
    expect(advice.activeStep).toBe(3)
    expect(advice.primaryAction).toBe('resume_more_iters')
    expect(advice.secondaryAction).toBe('apply_best')
  })
})
