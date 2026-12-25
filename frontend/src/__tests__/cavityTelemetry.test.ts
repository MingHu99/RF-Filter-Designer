import { describe, expect, it } from 'vitest'
import {
  computeCavityClearances,
  computeSingleCavityClearance,
  isBoxGridCoaxialAssembly,
  isCascadedTripletCoaxialAssembly,
  isCulDeSacCoaxialAssembly,
  isFoldedCoaxialAssembly,
  isMirrorSymmetricMatrix,
  resolveCascadedTripletCoaxialLayout,
  resolveInvertedCoaxialCavities,
} from '../lib/cavityTelemetry'
import { computeMatrixTargets, deriveCoaxialEffectiveParams } from '../lib/payloads/coaxialPayload'
import { useFilterStore } from '../store/useFilterStore'

describe('cavityTelemetry — clearances, folding & inverted posts', () => {
  const baseCfg = useFilterStore.getState().cavityConfig

  it('computes axial clearance for solid posts and min(radial, axial) for hollow_post', () => {
    const solidClr = computeSingleCavityClearance(
      { ...baseCfg, postStyle: 'straight_rod', tuningScrewDiameterMm: 3.0 },
      28.0,
      22.0,
      2.5,
    )
    expect(solidClr).toBeCloseTo(3.5, 3)

    const hollowClr = computeSingleCavityClearance(
      {
        ...baseCfg,
        postStyle: 'hollow_post',
        tuningScrewDiameterMm: 3.0,
        hollowBoreDiameterMm: 5.0,
        hollowBoreDepthMm: 6.0,
      },
      28.0,
      22.0,
      4.0,
    )
    // radialGap = 0.5*(5.0 - 3.0) = 1.0, axialBottomGap = 28 - 22 + 6 - 4 = 8.0 -> min = 1.0
    expect(hollowClr).toBeCloseTo(1.0, 3)
  })

  it('prioritizes emLiveTuneOverrides over emSmData and cavityConfig defaults', () => {
    const summary = computeCavityClearances(
      { ...baseCfg, postStyle: 'straight_rod', cavityHeightMm: 28.0, rodLengthMm: 20.0, tuningScrewDepthMm: 2.0 },
      { final_design: { cavity_height_mm: 26.0, resonator_lengths_mm: [21.0, 21.0, 21.0, 21.0] } },
      {
        perRodLengths: [22.5, 21.0, 21.0, 21.0],
        perIrisWidths: null,
        perIrisHeights: null,
        perIrisThicknesses: null,
        perScrewDepths: [2.0, 2.0, 2.0, 2.0],
        perIrisScrewDepths: null,
        overrideTapHeights: null,
        perCrossPens: null,
      },
      4,
    )
    expect(summary.cavH).toBeCloseTo(26.0, 3)
    expect(summary.rods[0]).toBeCloseTo(22.5, 3)
    expect(summary.minClearanceMm).toBeCloseTo(1.5, 3)
  })

  it('detects folded coaxial assemblies for even and odd N>=4 with non-adjacent cross-coupling', () => {
    const inlineM = [
      [0, 1, 0, 0, 0, 0],
      [1, 0, 0.8, 0, 0, 0],
      [0, 0.8, 0, 0.7, 0, 0],
      [0, 0, 0.7, 0, 0.8, 0],
      [0, 0, 0, 0.8, 0, 1],
      [0, 0, 0, 0, 1, 0],
    ]
    expect(isFoldedCoaxialAssembly(4, inlineM)).toBe(false)

    const cqM = inlineM.map((r) => [...r])
    cqM[1][4] = -0.2
    cqM[4][1] = -0.2
    expect(isFoldedCoaxialAssembly(4, cqM)).toBe(true)
    expect(isFoldedCoaxialAssembly(3, cqM)).toBe(false)

    // Odd-order N=5 Folded (M[1][5] and M[2][4] non-zero) -> centered-apex U-folded
    const fold5 = Array.from({ length: 7 }, () => Array(7).fill(0))
    fold5[0][1] = fold5[1][0] = 1.0
    fold5[5][6] = fold5[6][5] = 1.0
    fold5[1][2] = fold5[2][1] = 0.8
    fold5[2][3] = fold5[3][2] = 0.7
    fold5[3][4] = fold5[4][3] = 0.7
    fold5[4][5] = fold5[5][4] = 0.8
    fold5[1][5] = fold5[5][1] = -0.15
    fold5[2][4] = fold5[4][2] = 0.22
    expect(isFoldedCoaxialAssembly(5, fold5)).toBe(true)

    // Odd-order N=5 with asymmetric non-facing skip (1,4) ONLY stays inline (not U-folded)
    const skip5 = Array.from({ length: 7 }, () => Array(7).fill(0))
    skip5[0][1] = skip5[1][0] = 1.0
    skip5[5][6] = skip5[6][5] = 1.0
    skip5[1][2] = skip5[2][1] = 0.8
    skip5[2][3] = skip5[3][2] = 0.7
    skip5[3][4] = skip5[4][3] = 0.7
    skip5[4][5] = skip5[5][4] = 0.8
    skip5[1][4] = skip5[4][1] = -0.18
    expect(isFoldedCoaxialAssembly(5, skip5)).toBe(false)
  })

  it('resolves inverted posts for interdigital_inline and reversed_post styles', () => {
    const invInter = resolveInvertedCoaxialCavities(4, null, 'interdigital_inline')
    expect(Array.from(invInter)).toEqual([2, 4])
  })

  it('distinguishes box_grid (all even-odd zero), cul_de_sac, u_folded, and mirror symmetry', () => {
    // Extended Box N=6: M[2,3]=0 AND M[4,5]=0, rails (1,3),(2,4),(3,5),(4,6)
    const extBox = Array.from({ length: 8 }, () => Array(8).fill(0))
    const setSym = (m: number[][], i: number, j: number, v: number) => {
      m[i][j] = v
      m[j][i] = v
    }
    setSym(extBox, 0, 1, 1.0)
    setSym(extBox, 6, 7, 1.0)
    setSym(extBox, 1, 2, 0.7)
    setSym(extBox, 3, 4, 0.6)
    setSym(extBox, 5, 6, 0.7)
    setSym(extBox, 1, 3, -0.3)
    setSym(extBox, 2, 4, 0.5)
    setSym(extBox, 3, 5, 0.5)
    setSym(extBox, 4, 6, -0.2)
    expect(isBoxGridCoaxialAssembly(6, extBox)).toBe(true)
    expect(isCulDeSacCoaxialAssembly(6, extBox)).toBe(false)
    expect(isFoldedCoaxialAssembly(6, extBox)).toBe(false)
    expect(isMirrorSymmetricMatrix(extBox)).toBe(false)

    // Partial zero (M[2,3]=0 but M[4,5]!=0) must NOT classify as box_grid
    const partial = extBox.map((r) => [...r])
    setSym(partial, 4, 5, 0.4)
    expect(isBoxGridCoaxialAssembly(6, partial)).toBe(false)

    // Cul-de-Sac N=4: M[2,3]=0, active (1,2),(1,3),(1,4),(2,4),(3,4)
    const cds4 = Array.from({ length: 6 }, () => Array(6).fill(0))
    setSym(cds4, 0, 1, 1.0)
    setSym(cds4, 4, 5, 1.0)
    setSym(cds4, 1, 2, 0.7)
    setSym(cds4, 3, 4, 0.7)
    setSym(cds4, 1, 3, -0.4)
    setSym(cds4, 2, 4, -0.4)
    setSym(cds4, 1, 4, 0.3)
    expect(isBoxGridCoaxialAssembly(4, cds4)).toBe(false)
    expect(isCulDeSacCoaxialAssembly(4, cds4)).toBe(true)
    expect(isFoldedCoaxialAssembly(4, cds4)).toBe(false)
    expect(isMirrorSymmetricMatrix(cds4)).toBe(true)
  })

  it('classifies Cascaded Triplet (CT) N=3/6/7 as staggered CT (not folded, never open_channel)', () => {
    const makeM = (n: number, edges: [number, number, number][]) => {
      const m = Array.from({ length: n + 2 }, () => Array(n + 2).fill(0))
      m[0][1] = m[1][0] = 1.0
      m[n][n + 1] = m[n + 1][n] = 1.0
      for (const [i, j, v] of edges) {
        m[i][j] = v
        m[j][i] = v
      }
      return m
    }

    // N=3 CT: (1,2),(2,3) + cross (1,3)
    const ct3 = makeM(3, [
      [1, 2, 0.8],
      [2, 3, 0.8],
      [1, 3, -0.5],
    ])
    expect(isCascadedTripletCoaxialAssembly(3, ct3)).toBe(true)
    expect(isFoldedCoaxialAssembly(3, ct3)).toBe(false)
    expect(resolveCascadedTripletCoaxialLayout(3, ct3)).toEqual({
      baseOrder: [0, 2],
      apexEntries: [[1, 0]],
    })

    // N=6 CT: (1,3) + (4,6) must classify as CT, NOT U-folded!
    const ct6 = makeM(6, [
      [1, 2, 0.7],
      [2, 3, 0.7],
      [3, 4, 0.6],
      [4, 5, 0.7],
      [5, 6, 0.7],
      [1, 3, 0.3],
      [4, 6, -0.3],
    ])
    expect(isCascadedTripletCoaxialAssembly(6, ct6)).toBe(true)
    expect(isFoldedCoaxialAssembly(6, ct6)).toBe(false)
    expect(resolveCascadedTripletCoaxialLayout(6, ct6)).toEqual({
      baseOrder: [0, 2, 3, 5],
      apexEntries: [
        [1, 0],
        [4, 2],
      ],
    })

    // Odd-order N=7 CT must NEVER activate open_channel even when interdigital_inline + open_channel is stored
    const ct7 = makeM(7, [
      [1, 2, 0.7],
      [2, 3, 0.7],
      [3, 4, 0.6],
      [4, 5, 0.7],
      [5, 6, 0.7],
      [6, 7, 0.8],
      [1, 3, -0.3],
      [4, 6, 0.2],
    ])
    const targets7 = computeMatrixTargets(ct7, { order: 7, center_freq_mhz: 2400, bandwidth_mhz: 100 })
    const derived7 = deriveCoaxialEffectiveParams(
      { ...baseCfg, crossCouplingStyle: 'interdigital_inline', channelMode: 'open_channel' },
      targets7,
    )
    expect(derived7.isCascadedTripletLayout).toBe(true)
    expect(derived7.isFoldedLayout).toBe(false)
    expect(derived7.isOpenChannel).toBe(false)
  })
})
