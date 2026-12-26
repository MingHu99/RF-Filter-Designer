import type { CavityDesignConfig, CrossCouplingStyle, EmLiveTuneOverrides } from '../store/useFilterStore'
import {
  isTopDielectricScrewBlocked,
  resolveEffectiveTopDielectricDims,
} from './payloads/coaxDielectric'

export interface CavityClearanceSummary {
  cavH: number
  rods: number[]
  screws: number[]
  /** Effective electrical breakdown air gap per cavity (mm), accounting for hollow_post radial bore gap. */
  perCavityClearancesMm: number[]
  minClearanceMm: number
}

/**
 * Single-cavity effective screw-to-post electrical air gap (mm), unified for straight/top_hat/sir,
 * hollow_post, and circular straight_rod with top-end localized ceramic dielectric ring (P0-05).
 */
export function computeSingleCavityClearance(
  cavityConfig: CavityDesignConfig,
  cavH: number,
  rodLen: number,
  screwDepth: number,
  screwDiaMm?: number,
): number {
  const screwD =
    typeof screwDiaMm === 'number' && Number.isFinite(screwDiaMm) && screwDiaMm > 0
      ? screwDiaMm
      : cavityConfig.tuningScrewDiameterMm

  if (cavityConfig.postStyle === 'hollow_post') {
    const radialGap = Math.max(0.15, 0.5 * (cavityConfig.hollowBoreDiameterMm - screwD))
    const axialBottomGap = Math.max(
      0.1,
      cavH - rodLen + Math.max(0, cavityConfig.hollowBoreDepthMm) - screwDepth,
    )
    return Number(Math.min(radialGap, axialBottomGap).toFixed(3))
  }

  const rawAirGap = Math.max(0.05, cavH - rodLen - screwDepth)
  if (
    cavityConfig.topDielEnabled &&
    cavityConfig.postStyle === 'straight_rod' &&
    cavityConfig.postCrossSection === 'circular'
  ) {
    const eff = resolveEffectiveTopDielectricDims({
      cfg: cavityConfig,
      cavityWidthMm: cavityConfig.cavityWidthMm,
      cavityHeightMm: cavH,
      rodDiameterMm: cavityConfig.rodDiameterMm,
      rodLengthMm: rodLen,
      tuningScrewDiameterMm: screwD,
      tuningScrewDepthMm: screwDepth,
    })
    if (eff.enabled && eff.thicknessMm > 0) {
      const isMmW = cavH < 5.0 || cavityConfig.cavityWidthMm < 5.0
      const screwBlockedByCeramic = isTopDielectricScrewBlocked(eff.idMm, screwD, isMmW)
      const effectiveGap = screwBlockedByCeramic
        ? Math.min(eff.residualAirGapMm, cavH - rodLen - eff.thicknessMm - screwDepth)
        : Math.min(eff.residualAirGapMm, rawAirGap)
      return Number(Math.max(0.05, effectiveGap).toFixed(3))
    }
  }
  return Number(rawAirGap.toFixed(3))
}

/**
 * Single source of truth for maximum safe tuning screw penetration depth (mm) per cavity,
 * clamping above solid or narrow-bore top ceramic rings to prevent physical crash (P0-05).
 */
export function computeMaxSafeScrewDepth(
  cavityConfig: CavityDesignConfig,
  cavH: number,
  rodLen: number,
  screwDiaMm?: number,
): number {
  const isMmW = cavH < 5.0 || cavityConfig.cavityWidthMm < 5.0
  const screwD =
    typeof screwDiaMm === 'number' && Number.isFinite(screwDiaMm) && screwDiaMm > 0
      ? screwDiaMm
      : cavityConfig.tuningScrewDiameterMm
  const minClr = isMmW ? 0.1 : 0.25
  const rawGap = Math.max(0.12, cavH - rodLen)

  if (cavityConfig.postStyle === 'hollow_post') {
    return Number(Math.max(0, rawGap + Math.max(0, cavityConfig.hollowBoreDepthMm - 0.4)).toFixed(3))
  }

  if (
    cavityConfig.topDielEnabled &&
    cavityConfig.postStyle === 'straight_rod' &&
    cavityConfig.postCrossSection === 'circular'
  ) {
    const eff = resolveEffectiveTopDielectricDims({
      cfg: cavityConfig,
      cavityWidthMm: cavityConfig.cavityWidthMm,
      cavityHeightMm: cavH,
      rodDiameterMm: cavityConfig.rodDiameterMm,
      rodLengthMm: rodLen,
      tuningScrewDiameterMm: screwD,
      tuningScrewDepthMm: cavityConfig.tuningScrewDepthMm,
    })
    if (eff.enabled && eff.thicknessMm > 0 && isTopDielectricScrewBlocked(eff.idMm, screwD, isMmW)) {
      return Number(Math.max(0, rawGap - eff.thicknessMm - (isMmW ? 0.08 : 0.15)).toFixed(3))
    }
  }

  return Number(Math.max(0, rawGap - minClr).toFixed(3))
}

/**
 * Clamp a CME/CAT recommended screw depth consistently across Stage ④ preview and store writeback:
 * allows full retraction to `0 mm` (rawDepth <= 0.005) and preserves mmWave `< 0.2 mm` targets.
 */
export function clampCmeScrewDepth(
  cavityConfig: CavityDesignConfig,
  maxSafeDepthMm: number,
  rawDepthMm: number,
): number {
  if (!Number.isFinite(rawDepthMm) || !Number.isFinite(maxSafeDepthMm)) return 0
  if (maxSafeDepthMm <= 0.005 || rawDepthMm <= 0.005) return 0
  const isMmW = cavityConfig.cavityWidthMm < 5.0 || cavityConfig.cavityHeightMm < 5.0
  const minD = Math.min(maxSafeDepthMm, isMmW ? 0.05 : 0.2)
  return Number(Math.max(minD, Math.min(maxSafeDepthMm, rawDepthMm)).toFixed(3))
}

/**
 * Single source of truth for coaxial cavity screw-to-post air gap across App, Stage ②, Stage ④, and Stage ⑤.
 * Always incorporates converged emSmData.final_design + emLiveTuneOverrides.
 */
export function computeCavityClearances(
  cavityConfig: CavityDesignConfig,
  emSmData: Record<string, unknown> | null,
  emLiveTuneOverrides: EmLiveTuneOverrides,
  order: number,
): CavityClearanceSummary {
  const n = Math.max(1, order)
  const smDesign = (emSmData?.final_design ?? null) as Record<string, unknown> | null
  const smRods = Array.isArray(smDesign?.resonator_lengths_mm)
    ? (smDesign.resonator_lengths_mm as number[])
    : null
  const rods = Array.from({ length: n }, (_, i) => {
    const live = emLiveTuneOverrides.perRodLengths?.[i]
    if (typeof live === 'number' && Number.isFinite(live)) return live
    const sm = smRods?.[i]
    if (typeof sm === 'number' && Number.isFinite(sm)) return sm
    return cavityConfig.rodLengthMm
  })

  const maxRod = rods.length > 0 ? Math.max(...rods) : cavityConfig.rodLengthMm
  const cavH =
    typeof smDesign?.cavity_height_mm === 'number' && Number.isFinite(smDesign.cavity_height_mm)
      ? smDesign.cavity_height_mm
      : Math.max(cavityConfig.cavityHeightMm, maxRod + (cavityConfig.cavityHeightMm < 5 ? 0.15 : 0.8))

  const screws = Array.from({ length: n }, (_, i) => {
    const live = emLiveTuneOverrides.perScrewDepths?.[i]
    if (typeof live === 'number' && Number.isFinite(live)) return live
    return cavityConfig.tuningScrewDepthMm
  })

  const perCavityClearancesMm = rods.map((rl, i) => {
    const screwD =
      cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? cavityConfig.tuningScrewDiameterMm
    return computeSingleCavityClearance(cavityConfig, cavH, rl, screws[i], screwD)
  })

  const minClearanceMm =
    perCavityClearancesMm.length > 0 ? Math.min(...perCavityClearancesMm) : 1.0

  return { cavH, rods, screws, perCavityClearancesMm, minClearanceMm }
}

/**
 * Exact backend Box / Extended Box 2x(N/2) planar grid rule
 * (matches backend/app/core/opt.py:is_box_grid_matrix & bridge_em/coax_params.py:is_box_grid_coax_params):
 * Even order >= 4, non-adjacent couplings exist and ALL satisfy |j - i| == 2,
 * AND ALL inter-column sequential links M[2c, 2c+1] (c=1..N/2-1) are zero.
 */
export function isBoxGridCoaxialAssembly(
  order: number,
  matrix: number[][] | null | undefined,
): boolean {
  if (order < 4 || order % 2 !== 0 || !matrix || matrix.length < order + 2) return false
  let hasRail = false
  for (let i = 1; i <= order; i++) {
    const row = matrix[i]
    if (!row) continue
    for (let j = i + 2; j <= order; j++) {
      if (Math.abs(row[j] ?? 0) > 1e-5) {
        if (j - i !== 2) return false
        hasRail = true
      }
    }
  }
  if (!hasRail) return false
  for (let i = 2; i < order; i += 2) {
    if (Math.abs(matrix[i]?.[i + 1] ?? 0) > 1e-5) return false
  }
  return true
}

/**
 * Exact backend staggered 3-row Cul-de-Sac rule
 * (matches backend/app/core/opt.py:is_cul_de_sac_matrix & bridge_em/coax_params.py:is_cul_de_sac_coax_params):
 * Even order >= 4, not box_grid, central pocket link M[m, m+1] == 0,
 * all active edges lie within the staggered 3-row quartet + center arms, and
 * at least one pocket cross wall M[m-1, m+1] or M[m, m+2] is active.
 */
export function isCulDeSacCoaxialAssembly(
  order: number,
  matrix: number[][] | null | undefined,
): boolean {
  if (order < 4 || order % 2 !== 0 || !matrix || matrix.length < order + 2) return false
  if (isBoxGridCoaxialAssembly(order, matrix)) return false
  const mid = Math.floor(order / 2)
  const cL = mid - 1
  const pT = mid
  const pB = mid + 1
  const cR = mid + 2
  if (Math.abs(matrix[pT]?.[pB] ?? 0) > 1e-5) return false
  const allowed = new Set<string>([
    `${cL}-${pT}`,
    `${cL}-${pB}`,
    `${cL}-${cR}`,
    `${pT}-${cR}`,
    `${pB}-${cR}`,
  ])
  for (let k = 1; k < cL; k += 1) allowed.add(`${k}-${k + 1}`)
  for (let k = cR; k < order; k += 1) allowed.add(`${k}-${k + 1}`)
  let hasPocketCross = false
  for (let i = 1; i <= order; i++) {
    const row = matrix[i]
    if (!row) continue
    for (let j = i + 1; j <= order; j++) {
      if (Math.abs(row[j] ?? 0) > 1e-5) {
        const key = `${i}-${j}`
        if (!allowed.has(key)) return false
        if (key === `${cL}-${pB}` || key === `${pT}-${cR}`) hasPocketCross = true
      }
    }
  }
  return hasPocketCross
}

/**
 * Exact backend mirror-symmetry predicate (matches backend/app/services/hfss_auto_asm.py):
 * Checks M[i,j] == M[N+1-j, N+1-i] for all resonators and |M[0,1]| == |M[N,N+1]|.
 */
export function isMirrorSymmetricMatrix(matrix: number[][] | null | undefined): boolean {
  if (!matrix || matrix.length < 3) return false
  const n = matrix.length - 2
  const mS = Math.abs(matrix[0]?.[1] ?? 0)
  const mL = Math.abs(matrix[n]?.[n + 1] ?? matrix[n + 1]?.[n] ?? 0)
  if (Math.abs(mS - mL) > 1e-3) return false
  for (let i = 1; i <= n; i++) {
    for (let j = i; j <= n; j++) {
      const mi = n + 1 - j
      const mj = n + 1 - i
      const v1 = matrix[i]?.[j] ?? 0
      const v2 = matrix[mi]?.[mj] ?? 0
      if (Math.abs(v1 - v2) > 1e-3) return false
    }
  }
  return true
}

/**
 * Exact backend staggered 2-row Cascaded Triplet (CT) layout resolver
 * (matches bridge_em/coax_params.py resolve_cascaded_triplet_layout).
 * Returns 0-based { baseOrder, apexEntries: [apexResIdx, leftBaseCol][] } or null.
 */
export function resolveCascadedTripletCoaxialLayout(
  order: number,
  matrix: number[][] | null | undefined,
): { baseOrder: number[]; apexEntries: [number, number][] } | null {
  if (order < 3 || !matrix || matrix.length < order + 2) return null
  if (isBoxGridCoaxialAssembly(order, matrix) || isCulDeSacCoaxialAssembly(order, matrix)) {
    return null
  }
  const crossPairs: [number, number][] = []
  for (let i = 1; i <= order; i++) {
    const row = matrix[i]
    if (!row) continue
    for (let j = i + 2; j <= order; j++) {
      if (Math.abs(row[j] ?? 0) > 1e-5) {
        if (j - i !== 2) return null
        crossPairs.push([i - 1, j - 1])
      }
    }
  }
  if (crossPairs.length === 0) return null
  const apexList = Array.from(new Set(crossPairs.map(([a]) => a + 1))).sort((x, y) => x - y)
  for (const m of apexList) {
    if (m < 1 || m > order - 2) return null
    if (Math.abs(matrix[m]?.[m + 1] ?? 0) <= 1e-5) return null
    if (Math.abs(matrix[m + 1]?.[m + 2] ?? 0) <= 1e-5) return null
  }
  for (let k = 0; k < apexList.length - 1; k++) {
    if (apexList[k + 1] - apexList[k] < 2) return null
  }
  const apexSet = new Set(apexList)
  const baseOrder: number[] = []
  for (let i = 0; i < order; i++) {
    if (!apexSet.has(i)) baseOrder.push(i)
  }
  const colOf = new Map<number, number>()
  baseOrder.forEach((resIdx, col) => colOf.set(resIdx, col))
  const apexEntries: [number, number][] = []
  for (const m of apexList) {
    const cL = colOf.get(m - 1)
    const cR = colOf.get(m + 1)
    if (cL === undefined || cR === undefined || cR !== cL + 1) return null
    apexEntries.push([m, cL])
  }
  return { baseOrder, apexEntries }
}

export function isCascadedTripletCoaxialAssembly(
  order: number,
  matrix: number[][] | null | undefined,
): boolean {
  return resolveCascadedTripletCoaxialLayout(order, matrix) !== null
}

/**
 * Exact backend CAD folding rule (matches bridge_em/coax_params.py:is_u_folded_coax_params):
 * A coaxial cavity filter is folded into U-turn 2 rows (even N=4,6,8... or odd centered-apex
 * N=5,7,9...) whenever order >= 4, NOT box_grid, NOT cul_de_sac, and NOT cascaded_triplet,
 * AND the coupling matrix contains at least one non-adjacent cross-coupling (|i - j| >= 2)
 * — with odd orders additionally requiring at least one facing folded pair (i + j === order + 1).
 */
export function isFoldedCoaxialAssembly(
  order: number,
  matrix: number[][] | null | undefined,
): boolean {
  if (order < 4 || !matrix || matrix.length < order + 2) return false
  if (
    isBoxGridCoaxialAssembly(order, matrix) ||
    isCulDeSacCoaxialAssembly(order, matrix) ||
    isCascadedTripletCoaxialAssembly(order, matrix)
  ) {
    return false
  }
  const isOdd = order % 2 === 1
  for (let i = 1; i <= order; i++) {
    const row = matrix[i]
    if (!row) continue
    for (let j = i + 2; j <= order; j++) {
      if (Math.abs(row[j] ?? 0) > 1e-5) {
        if (!isOdd || i + j === order + 1) return true
      }
    }
  }
  return false
}

/**
 * Exact backend inverted-post resolution (matches bridge_em/coax_params.py _resolve_inverted_posts):
 * Returns 1-based resonator indices (1..order) hung inverted from the top lid (tuning screw on bottom_floor).
 */
export function resolveInvertedCoaxialCavities(
  order: number,
  matrix: number[][] | null | undefined,
  crossCouplingStyle: CrossCouplingStyle,
): Set<number> {
  const inverted = new Set<number>()
  if (crossCouplingStyle === 'interdigital_inline') {
    for (let i = 2; i <= order; i += 2) {
      inverted.add(i)
    }
    return inverted
  }
  if (crossCouplingStyle !== 'reversed_post' || !matrix || matrix.length < order + 2) {
    return inverted
  }
  const isBoxOrCds =
    isBoxGridCoaxialAssembly(order, matrix) ||
    isCulDeSacCoaxialAssembly(order, matrix) ||
    isCascadedTripletCoaxialAssembly(order, matrix)
  for (let i = 1; i <= order; i++) {
    const row = matrix[i]
    if (!row) continue
    for (let j = i + 2; j <= order; j++) {
      const mv = row[j] ?? 0
      const shouldInvert = isBoxOrCds ? mv < -1e-5 : Math.abs(mv) > 1e-5
      if (shouldInvert) {
        if (j === order && i !== 1) {
          inverted.add(i)
        } else {
          inverted.add(j)
        }
      }
    }
  }
  return inverted
}
