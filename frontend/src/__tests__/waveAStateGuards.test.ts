import { beforeEach, describe, expect, it } from 'vitest'
import {
  computeCurrentAsmSessionFingerprint,
  computeRestoredAsmSessionFingerprint,
  matchesAsmSessionParams,
  matchesRestoredAsmSession,
  type AsmCurrentDesign,
} from '../lib/externalAsmRecovery'
import { EMPTY_DISMISSED_STALE_STAGES, EMPTY_STALE_STAGES } from '../store/filterStore/helpers'
import {
  computeDesignFingerprint,
  currentExportMatrix,
  isOriginSigFresh,
  selectFreshDesignData,
  useFilterStore,
  validateSynthSpecPreflight,
} from '../store/useFilterStore'
import type { PlanarAsmConvergedState } from '../lib/requestEpoch'
import type { FilterSpec } from '../types/filter'

const INITIAL_SNAPSHOT = useFilterStore.getState()

const MAT4 = [
  [0, 1.03, 0, 0, 0, 0],
  [1.03, 0, 0.91, 0, 0, 0],
  [0, 0.91, 0, 0.7, 0, 0],
  [0, 0, 0.7, 0, 0.91, 0],
  [0, 0, 0, 0.91, 0, 1.03],
  [0, 0, 0, 0, 1.03, 0],
]

const MAT4_MUTATED = MAT4.map((row) => [...row])
MAT4_MUTATED[1][2] = MAT4_MUTATED[2][1] = 0.88

function asmCurrent(overrides: Partial<AsmCurrentDesign> = {}): AsmCurrentDesign {
  return {
    filterKind: 'coaxial_cavity',
    order: 4,
    centerFreqMhz: 2400,
    bandwidthMhz: 100,
    topology: 'ct',
    returnLossDb: 20,
    matrix: MAT4,
    ...overrides,
  }
}

function matchingRestoredSession() {
  return {
    session_id: 'asm_match_01',
    filter_kind: 'coaxial_cavity',
    topology: 'ct',
    order: 4,
    center_freq_mhz: 2400,
    bandwidth_mhz: 100,
    target_rl_db: 20,
    matrix_hash: 'backend_hash_a',
    design_signature: 'backend_sig_a',
    iteration_count: 3,
    current_payload: {
      filter_kind: 'coaxial_cavity',
      order: 4,
      matrix: MAT4,
    },
  }
}

describe('Wave A External-ASM recovery fingerprints', () => {
  it('current ASM design fingerprint includes order, f0, BW, topology, RL target and matrix hash', () => {
    const base = computeCurrentAsmSessionFingerprint(asmCurrent())
    const variants: Partial<AsmCurrentDesign>[] = [
      { order: 5 },
      { centerFreqMhz: 2450 },
      { bandwidthMhz: 120 },
      { topology: 'folded' },
      { returnLossDb: 24 },
      { matrix: MAT4_MUTATED },
    ]
    for (const patch of variants) {
      expect(computeCurrentAsmSessionFingerprint(asmCurrent(patch))).not.toBe(base)
    }
  })

  it('strictly matches session params and never wildcard-matches unrelated sessions', () => {
    const current = asmCurrent()
    const sessions = [
      {
        session_id: 'asm_old_freq',
        filter_kind: 'coaxial_cavity',
        topology: 'ct',
        order: 4,
        center_freq_mhz: 1800,
        bandwidth_mhz: 100,
        target_rl_db: 20,
      },
      {
        session_id: 'asm_old_bw',
        filter_kind: 'coaxial_cavity',
        topology: 'ct',
        order: 4,
        center_freq_mhz: 2400,
        bandwidth_mhz: 140,
        target_rl_db: 20,
      },
      {
        session_id: 'asm_old_topo',
        filter_kind: 'coaxial_cavity',
        topology: 'folded',
        order: 4,
        center_freq_mhz: 2400,
        bandwidth_mhz: 100,
        target_rl_db: 20,
      },
      {
        session_id: 'asm_old_rl',
        filter_kind: 'coaxial_cavity',
        topology: 'ct',
        order: 4,
        center_freq_mhz: 2400,
        bandwidth_mhz: 100,
        target_rl_db: 26,
      },
      {
        session_id: 'asm_match_01',
        filter_kind: 'coaxial_cavity',
        topology: 'ct',
        order: 4,
        center_freq_mhz: 2400,
        bandwidth_mhz: 100,
        target_rl_db: 20,
        matrix_hash: 'backend_hash_a',
      },
    ]
    const matched = sessions.filter((s) => matchesAsmSessionParams(s, current))
    expect(matched.map((s) => s.session_id)).toEqual(['asm_match_01'])
    expect(matchesAsmSessionParams(sessions[0], current)).toBe(false)
    expect(matchesAsmSessionParams(sessions[1], current)).toBe(false)
    expect(matchesAsmSessionParams(sessions[2], current)).toBe(false)
    expect(matchesAsmSessionParams(sessions[3], current)).toBe(false)
  })

  it('verifies restored payload matrix and params strictly, rejecting wrong matrix/topology', () => {
    const current = asmCurrent()
    const restored = matchingRestoredSession()
    expect(matchesRestoredAsmSession(restored, current)).toBe(true)
    expect(
      matchesRestoredAsmSession(
        { ...restored, current_payload: { ...restored.current_payload, matrix: MAT4_MUTATED } },
        current,
      ),
    ).toBe(false)
    expect(
      matchesRestoredAsmSession({ ...restored, topology: 'folded' }, current),
    ).toBe(false)
    expect(
      matchesRestoredAsmSession({ ...restored, center_freq_mhz: 2500 }, current),
    ).toBe(false)
    expect(
      matchesRestoredAsmSession({ ...restored, target_rl_db: 25 }, current),
    ).toBe(false)
  })

  it('rebuilds origin fingerprint from the restored session itself (equals current only when truly matching)', () => {
    const current = asmCurrent()
    const restored = matchingRestoredSession()
    const restoredFp = computeRestoredAsmSessionFingerprint(restored)
    const currentFp = computeCurrentAsmSessionFingerprint(current)
    expect(restoredFp).toBe(currentFp)

    const oldSession = { ...restored, center_freq_mhz: 1800 }
    expect(computeRestoredAsmSessionFingerprint(oldSession)).not.toBe(currentFp)
  })
})

describe('Wave A stale dismissal split & design-fingerprint freshness guards', () => {
  const makeSpec = (overrides: Partial<FilterSpec> = {}): FilterSpec => ({
    ...INITIAL_SNAPSHOT.spec,
    prototype: 'generalized_chebyshev',
    order: 4,
    topology: 'cq',
    transmission_zeros: [
      { real: 0, imag: -1.5 },
      { real: 0, imag: 1.5 },
    ],
    ...overrides,
  })

  beforeEach(() => {
    useFilterStore.setState(INITIAL_SNAPSHOT, true)
    const spec = makeSpec()
    useFilterStore.setState({
      spec,
      activeMatrix: MAT4.map((row) => [...row]),
      goldenResult: {
        order: 4,
        topology: 'cq',
        node_labels: ['S', '1', '2', '3', '4', 'L'],
        matrix: MAT4.map((row) => [...row]),
        provenance: [],
        signature: null,
        topology_graph: null,
      },
      staleStages: { ...EMPTY_STALE_STAGES },
      dismissedStaleStages: { ...EMPTY_DISMISSED_STALE_STAGES },
      topologyMismatch: null,
    })
  })

  it('binds originDesignSig to produced results and filters them out when only RL/f0/BW changes', () => {
    const state0 = useFilterStore.getState()
    const fp0 = computeDesignFingerprint(state0.spec, state0.activeMatrix)
    const smData = { converged: true, final_rl_db: 22, final_design: { resonator_lengths_mm: [23, 24, 24, 23] } }
    const conv: PlanarAsmConvergedState = {
      filterKind: 'coaxial_cavity',
      order: 4,
      centerFreqMhz: 2400,
      bandwidthMhz: 100,
      substratePreset: 'rogers_4350b',
      matrixSig: 'm',
      jobId: 'job-1',
      status: 'completed',
      bestRlDb: 22,
      bestIlDb: 0.7,
      bestVarsMm: { L1: 1 },
      bestPayload: { strip_lengths_mm: [1, 2, 3, 4] },
      updatedAt: 1,
    }
    useFilterStore.getState().setEmSmData(smData)
    useFilterStore.getState().setPlanarAsmConverged(conv)
    useFilterStore.getState().setEmLiveTuneOverrides({ perScrewDepths: [0.8, 0.9, 0.9, 0.8] })
    useFilterStore.getState().setCmeState({ result: { complex_rmse: 0.02, converged: true }, s2pText: 's2p' })
    useFilterStore.getState().setCatSessionData({
      session_id: 'cat-1',
      step: 2,
      converged: false,
      current_passband_rl_db: 19.5,
    })
    const st1 = useFilterStore.getState()
    expect(st1.emSmDataOriginSig).toBe(fp0)
    expect(st1.planarAsmConvergedOriginSig).toBe(fp0)
    expect(st1.emLiveTuneOverridesOriginSig).toBe(fp0)
    expect(st1.cmeResultDataOriginSig).toBe(fp0)
    expect(st1.catSessionDataOriginSig).toBe(fp0)
    const fresh1 = selectFreshDesignData(st1)
    expect(fresh1.emSmData).toEqual(smData)
    expect(fresh1.planarAsmConverged?.jobId).toBe('job-1')
    expect(fresh1.emLiveTuneOverrides.perScrewDepths).toEqual([0.8, 0.9, 0.9, 0.8])
    expect(fresh1.cmeResultData).toEqual({ complex_rmse: 0.02, converged: true })
    expect(fresh1.catSessionData?.session_id).toBe('cat-1')

    // Same order/topology, only RL changes -> design fingerprint must change and invalidate all cached outputs.
    useFilterStore.getState().setSpec({ return_loss_db: 25 })
    const st2 = useFilterStore.getState()
    const fp1 = computeDesignFingerprint(st2.spec, st2.activeMatrix)
    expect(fp1).not.toBe(fp0)
    expect(isOriginSigFresh(st2.emSmDataOriginSig, fp1)).toBe(false)
    const fresh2 = selectFreshDesignData(st2)
    expect(fresh2.emSmData).toBeNull()
    expect(fresh2.planarAsmConverged).toBeNull()
    expect(fresh2.emLiveTuneOverrides.perScrewDepths).toBeNull()
    expect(fresh2.cmeResultData).toBeNull()
    expect(fresh2.catSessionData).toBeNull()
    expect(useFilterStore.getState().staleStages.synth).toBeTruthy()
    expect(validateSynthSpecPreflight(st2.spec)).toBeNull()
  })

  it('dismissing (忽略) hides the banner without clearing staleStages truth or reviving old data into export', () => {
    useFilterStore.getState().setEmSmData({ converged: true, final_design: { resonator_lengths_mm: [23] } })
    useFilterStore.getState().setEmLiveTuneOverrides({ perScrewDepths: [0.8, 0.9, 0.9, 0.8] })
    useFilterStore.getState().setCmeState({ result: { complex_rmse: 0.02 }, s2pText: 's2p' })
    useFilterStore.getState().setSpec({ center_freq_mhz: 2600 })

    const beforeDismiss = useFilterStore.getState()
    expect(beforeDismiss.staleStages.synth).toBeTruthy()
    expect(beforeDismiss.staleStages.em).toBeTruthy()
    expect(currentExportMatrix(beforeDismiss)).toBeNull()

    useFilterStore.getState().dismissStageStale('synth')
    useFilterStore.getState().dismissStageStale('em')
    const afterDismiss = useFilterStore.getState()
    expect(afterDismiss.staleStages.synth).toBeTruthy()
    expect(afterDismiss.staleStages.em).toBeTruthy()
    expect(afterDismiss.dismissedStaleStages.synth).toBe(true)
    expect(afterDismiss.dismissedStaleStages.em).toBe(true)
    // Export/sign-off still blocked & all cached outputs from old design remain filtered out.
    expect(currentExportMatrix(afterDismiss)).toBeNull()
    const fresh = selectFreshDesignData(afterDismiss)
    expect(fresh.emSmData).toBeNull()
    expect(fresh.emLiveTuneOverrides.perScrewDepths).toBeNull()
    expect(fresh.cmeResultData).toBeNull()
    expect(fresh.catSessionData).toBeNull()

    // Programmatic stale resolution still works and also clears dismissal flags.
    useFilterStore.getState().clearStageStale('synth')
    const afterClear = useFilterStore.getState()
    expect(afterClear.staleStages.synth).toBeNull()
    expect(afterClear.dismissedStaleStages.synth).toBe(false)
    expect(selectFreshDesignData(afterClear).emSmData).toBeNull()
  })

  it('new data produced for the new design gets bound to the new fingerprint without reviving old summaries', () => {
    useFilterStore.getState().setEmSmData({ converged: true, tag: 'old' })
    useFilterStore.getState().setCmeState({ result: { complex_rmse: 0.02 }, s2pText: 's2p-old' })
    useFilterStore.getState().setSpec({ bandwidth_mhz: 130 })
    const newState = useFilterStore.getState()
    const newFp = computeDesignFingerprint(newState.spec, newState.activeMatrix)
    useFilterStore.getState().setEmSmData({ converged: true, tag: 'new' })
    const after = useFilterStore.getState()
    expect(after.emSmDataOriginSig).toBe(newFp)
    const fresh = selectFreshDesignData(after)
    expect(fresh.emSmData).toEqual({ converged: true, tag: 'new' })
    expect(fresh.cmeResultData).toBeNull()
  })
})
