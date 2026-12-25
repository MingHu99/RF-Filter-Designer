/**
 * Canonical Coaxial Cavity Geometry Payload & Matrix-Target Derivation Module.
 *
 * Single source of truth shared by EmOptimizationPanel, ExportCenterModal, CmeDiagnosticsPanel,
 * and store writeback helpers so 3D viewport, single-file STEP/DXF, HFSS launch, and Release Pack ZIP
 * produce 100% identical physical dimensions.
 */

import type { CavityDesignConfig } from '../../store/useFilterStore'
import type { CouplingPairItem, SpaceMappingIter } from '../../components/em/emTypes'
import {
  isTopDielectricScrewBlocked,
  resolveEffectiveTopDielectricDims,
  serializeTopDielectricPayload,
} from './coaxDielectric'

export type { CouplingPairItem }

export interface MatrixTargets {
  order: number
  qeIn: number
  qeOut: number
  mainPairs: CouplingPairItem[]
  crossPairs: CouplingPairItem[]
  allPairs: CouplingPairItem[]
}

export interface CoaxialSpecInput {
  order: number
  center_freq_mhz: number
  bandwidth_mhz: number
}

export interface CoaxialLiveOverrides {
  perScrewDepths?: number[] | null
  perRodLengths?: number[] | null
  perIrisWidths?: number[] | null
  perIrisHeights?: number[] | null
  perIrisScrewDepths?: number[] | null
  perIrisThicknesses?: number[] | null
  overrideTapHeights?: [number, number] | null
  perCrossPens?: Record<string, number> | null
  perCrossWidths?: Record<string, number> | null
}

export interface CoaxialFeedthroughMetrics {
  z0Ohm: number
  te11Ghz: number
  rHole: number
  minSafePortH: number
  maxSafePortH: number
}

export interface CoaxialDerivedParams {
  isBoxGridLayout: boolean
  isCulDeSacLayout: boolean
  isCascadedTripletLayout: boolean
  isFoldedLayout: boolean
  isOpenChannel: boolean
  effectiveIrisWidths: number[]
  effectivePostSpacings: number[]
  maxIrisScrewDepth: number
  effectiveIrisScrewDepths: number[]
  effectiveTuningScrewDiameters: number[]
  effectiveIrisScrewDiameters: number[]
  effectiveIrisThicknesses: number[]
  effectiveCrossDims: number[]
  effectiveCrossPens: number[]
  feedthroughMetrics: CoaxialFeedthroughMetrics
  maxScrewDepth: number
}

export function computeMatrixTargets(
  refMatrix: number[][] | null,
  spec: CoaxialSpecInput,
): MatrixTargets {
  if (!refMatrix || refMatrix.length < 3) {
    return {
      order: spec.order,
      qeIn: 24.0,
      qeOut: 24.0,
      mainPairs: [],
      crossPairs: [],
      allPairs: [],
    }
  }
  const n = refMatrix.length - 2
  const fbw = Math.max(spec.bandwidth_mhz / Math.max(spec.center_freq_mhz, 1), 1e-4)

  let msSq = 0
  let mlSq = 0
  for (let i = 1; i <= n; i++) {
    msSq += (refMatrix[0][i] ?? 0) ** 2
    mlSq += (refMatrix[n + 1][i] ?? 0) ** 2
  }
  const qeIn = msSq > 1e-10 ? 1.0 / (fbw * msSq) : 24.0
  const qeOut = mlSq > 1e-10 ? 1.0 / (fbw * mlSq) : 24.0

  const mainPairs: CouplingPairItem[] = []
  const crossPairs: CouplingPairItem[] = []
  for (let i = 1; i < n; i++) {
    const mv = refMatrix[i][i + 1] ?? 0
    mainPairs.push({
      i,
      j: i + 1,
      mVal: mv,
      kVal: Math.abs(mv) * fbw,
      bwMhz: Math.abs(mv) * spec.bandwidth_mhz,
      isCross: false,
      isNegative: mv < 0,
      indexInGroup: i - 1,
    })
  }
  let cIdx = 0
  for (let i = 1; i <= n; i++) {
    for (let j = i + 2; j <= n; j++) {
      const mv = refMatrix[i][j] ?? 0
      if (Math.abs(mv) > 1e-5) {
        crossPairs.push({
          i,
          j,
          mVal: mv,
          kVal: Math.abs(mv) * fbw,
          bwMhz: Math.abs(mv) * spec.bandwidth_mhz,
          isCross: true,
          isNegative: mv < 0,
          indexInGroup: cIdx++,
        })
      }
    }
  }
  return {
    order: n,
    qeIn,
    qeOut,
    mainPairs,
    crossPairs,
    allPairs: [...mainPairs, ...crossPairs],
  }
}

export function deriveCoaxialEffectiveParams(
  cavityConfig: CavityDesignConfig,
  matrixTargets: MatrixTargets,
): CoaxialDerivedParams {
  const nEvenOddLinks = Math.max(0, Math.floor(matrixTargets.order / 2) - 1)
  const isBoxGridLayout =
    matrixTargets.order >= 4 &&
    matrixTargets.order % 2 === 0 &&
    matrixTargets.crossPairs.length > 0 &&
    matrixTargets.crossPairs.every((cp) => cp.j - cp.i === 2) &&
    nEvenOddLinks > 0 &&
    Array.from({ length: nEvenOddLinks }, (_, c) => 2 * c + 1).every(
      (idx) => Math.abs(matrixTargets.mainPairs[idx]?.mVal ?? 0) <= 1e-5,
    )

  const isCulDeSacLayout = (() => {
    const n = matrixTargets.order
    if (isBoxGridLayout || n < 4 || n % 2 !== 0) return false
    const mid = Math.floor(n / 2)
    const cL = mid - 1
    const pT = mid
    const pB = mid + 1
    const cR = mid + 2
    if (Math.abs(matrixTargets.mainPairs[mid - 1]?.mVal ?? 0) > 1e-5) return false
    const allowed = new Set<string>([
      `${cL}-${pT}`,
      `${cL}-${pB}`,
      `${cL}-${cR}`,
      `${pT}-${cR}`,
      `${pB}-${cR}`,
    ])
    for (let k = 1; k < cL; k += 1) allowed.add(`${k}-${k + 1}`)
    for (let k = cR; k < n; k += 1) allowed.add(`${k}-${k + 1}`)
    let hasPocketCross = false
    for (const p of matrixTargets.allPairs) {
      if (Math.abs(p.mVal) <= 1e-5) continue
      const key = `${p.i}-${p.j}`
      if (!allowed.has(key)) return false
      if (key === `${cL}-${pB}` || key === `${pT}-${cR}`) hasPocketCross = true
    }
    return hasPocketCross
  })()

  const isCascadedTripletLayout = (() => {
    const n = matrixTargets.order
    if (isBoxGridLayout || isCulDeSacLayout || n < 3 || matrixTargets.crossPairs.length === 0) {
      return false
    }
    if (!matrixTargets.crossPairs.every((cp) => cp.j - cp.i === 2)) return false
    const apexList = Array.from(new Set(matrixTargets.crossPairs.map((cp) => cp.i + 1))).sort(
      (a, b) => a - b,
    )
    for (const m of apexList) {
      if (m < 2 || m > n - 1) return false
      if (Math.abs(matrixTargets.mainPairs[m - 2]?.mVal ?? 0) <= 1e-5) return false
      if (Math.abs(matrixTargets.mainPairs[m - 1]?.mVal ?? 0) <= 1e-5) return false
    }
    for (let k = 0; k < apexList.length - 1; k += 1) {
      if (apexList[k + 1] - apexList[k] < 2) return false
    }
    return true
  })()

  const isOddOrder = matrixTargets.order % 2 === 1
  const isFoldedLayout =
    !isBoxGridLayout &&
    !isCulDeSacLayout &&
    !isCascadedTripletLayout &&
    matrixTargets.order >= 4 &&
    matrixTargets.crossPairs.some(
      (cp) => Math.abs(cp.i - cp.j) > 1 && (!isOddOrder || cp.i + cp.j === matrixTargets.order + 1),
    )

  const hasAllMainLinks = matrixTargets.mainPairs.every((p) => Math.abs(p.mVal) > 1e-5)

  const cw = cavityConfig.cavityWidthMm
  const isMmW = cw < 5.0
  const minW = isMmW ? 0.25 : 1.5
  const minDefaultW = isMmW ? 0.35 : 2.0
  const maxW = Math.max(minW, cw * (isMmW ? 0.92 : 0.85))
  const prec = isMmW ? 4 : 2

  const effectiveIrisWidths = matrixTargets.mainPairs.map((p) => {
    if (Math.abs(p.mVal) <= 1e-5) return 0
    const key = `${p.i}-${p.j}`
    const existing = cavityConfig.irisWidthsByPair[key]
    if (Number.isFinite(existing) && existing > (isMmW ? 0.15 : 0.5)) {
      return Number(Math.max(minW, Math.min(maxW, existing)).toFixed(prec))
    }
    const w = cw * Math.pow(Math.max(0.002, p.kVal) / 0.14, 1 / 3)
    return Number(Math.max(minDefaultW, Math.min(maxW, w)).toFixed(prec))
  })

  const isOpenChannel =
    !isFoldedLayout &&
    !isBoxGridLayout &&
    !isCulDeSacLayout &&
    !isCascadedTripletLayout &&
    matrixTargets.crossPairs.length === 0 &&
    hasAllMainLinks &&
    cavityConfig.crossCouplingStyle === 'interdigital_inline' &&
    cavityConfig.channelMode === 'open_channel'

  const cwSafe = Math.max(0.8, cavityConfig.cavityWidthMm)
  const postMaxSpan =
    cavityConfig.postStyle === 'top_hat_disk' || cavityConfig.postStyle === 'stepped_sir'
      ? Math.max(cavityConfig.rodDiameterMm, cavityConfig.topHatDiameterMm)
      : cavityConfig.rodDiameterMm
  const minS = Number((postMaxSpan + 0.15).toFixed(3))
  const maxS = Number((cwSafe * 2.4).toFixed(3))
  const effectivePostSpacings = matrixTargets.mainPairs.map((p) => {
    const key = `${p.i}-${p.j}`
    const existing = cavityConfig.postSpacingsByPair?.[key]
    if (Number.isFinite(existing) && existing > minS * 0.8) {
      return Number(Math.max(minS, Math.min(maxS, existing)).toFixed(prec))
    }
    const k = Math.max(0.002, p.kVal)
    const sEst = postMaxSpan + Math.max(0.35, (cwSafe / Math.PI) * Math.log(Math.max(1.2, 0.55 / k)))
    return Number(Math.max(minS, Math.min(maxS, sEst)).toFixed(prec))
  })

  const maxIrisScrewDepth = Number(
    Math.max(0.0, cavityConfig.cavityHeightMm - (cavityConfig.cavityHeightMm < 5 ? 0.25 : 1.5)).toFixed(2),
  )

  const fallbackIrisScrew = Number(
    Math.max(0.0, Math.min(maxIrisScrewDepth, cavityConfig.irisCouplingScrewDepthMm ?? 0.0)).toFixed(2),
  )
  const effectiveIrisScrewDepths = matrixTargets.mainPairs.map((p) => {
    if (Math.abs(p.mVal) <= 1e-5) return 0
    const key = `${p.i}-${p.j}`
    const existing = cavityConfig.irisScrewDepthsByPair?.[key]
    if (typeof existing === 'number' && Number.isFinite(existing) && existing >= 0) {
      return Number(Math.max(0.0, Math.min(maxIrisScrewDepth, existing)).toFixed(2))
    }
    return fallbackIrisScrew
  })

  const defTuneD = Number(Math.max(0.6, Math.min(12.0, cavityConfig.tuningScrewDiameterMm ?? 3.0)).toFixed(2))
  const byCav = cavityConfig.tuningScrewDiametersByCavity ?? {}
  const effectiveTuningScrewDiameters = Array.from({ length: matrixTargets.order }, (_, idx) => {
    const ov = byCav[idx + 1]
    return typeof ov === 'number' && Number.isFinite(ov) && ov >= 0.6
      ? Number(Math.min(12.0, ov).toFixed(2))
      : defTuneD
  })

  const defIrisD = Number(
    Math.max(
      0.6,
      Math.min(12.0, cavityConfig.irisScrewDiameterMm ?? cavityConfig.tuningScrewDiameterMm ?? 3.0),
    ).toFixed(2),
  )
  const byPair = cavityConfig.irisScrewDiametersByPair ?? {}
  const effectiveIrisScrewDiameters = matrixTargets.mainPairs.map((p) => {
    const key = `${p.i}-${p.j}`
    const ov = byPair[key]
    return typeof ov === 'number' && Number.isFinite(ov) && ov >= 0.6
      ? Number(Math.min(12.0, ov).toFixed(2))
      : defIrisD
  })

  const defT = Number(Math.max(0.5, Math.min(20.0, cavityConfig.irisThicknessMm)).toFixed(2))
  const rawThick = matrixTargets.mainPairs.map((p) => {
    const key = `${p.i}-${p.j}`
    const existing = cavityConfig.irisThicknessesByPair?.[key]
    if (Number.isFinite(existing) && existing > 0.2) {
      return Number(Math.max(0.5, Math.min(20.0, existing)).toFixed(2))
    }
    return defT
  })
  if (isFoldedLayout && rawThick.length >= 3) {
    const nPairs = Math.floor(matrixTargets.order / 2)
    const isEvenFolded = matrixTargets.order % 2 === 0
    for (let c = 0; c < nPairs; c += 1) {
      if (isEvenFolded && c === nPairs - 1) continue
      const m = matrixTargets.order - 2 - c
      if (m >= 0 && m < rawThick.length && Math.abs(rawThick[c] - rawThick[m]) > 1e-3) {
        const avg = Number((0.5 * (rawThick[c] + rawThick[m])).toFixed(2))
        rawThick[c] = avg
        rawThick[m] = avg
      }
    }
  }

  const maxCrossW = Math.max(1.5, cw * 0.72)
  const effectiveCrossDims = matrixTargets.crossPairs.map((p) => {
    const capW =
      (isBoxGridLayout || isCulDeSacLayout || isCascadedTripletLayout) && !p.isNegative
        ? maxW
        : maxCrossW
    const key = `${p.i}-${p.j}`
    const existing = cavityConfig.irisWidthsByPair[key]
    if (Number.isFinite(existing) && existing > 0.5) {
      return Number(Math.max(1.5, Math.min(capW, existing)).toFixed(2))
    }
    const w = cw * Math.pow(Math.max(0.001, p.kVal) / 0.14, 1 / 3)
    return Number(Math.max(1.5, Math.min(capW, w)).toFixed(2))
  })

  const rRod = 0.5 * cavityConfig.rodDiameterMm
  const rPostMax =
    cavityConfig.postStyle === 'top_hat_disk' || cavityConfig.postStyle === 'stepped_sir'
      ? Math.max(rRod, 0.5 * cavityConfig.topHatDiameterMm)
      : rRod
  const maxPen = Math.max(0.5, Number((0.5 * cw - 0.55).toFixed(2)))
  const safeDefaultPen = Math.min(
    maxPen,
    Math.max(1.5, Math.min(3.5, 0.5 * cw - rPostMax - 0.8, 0.28 * cw)),
  )
  const effectiveCrossPens = matrixTargets.crossPairs.map((p) => {
    const key = `${p.i}-${p.j}`
    const existing = cavityConfig.crossProbePensByPair?.[key]
    if (Number.isFinite(existing) && existing > 0.2) {
      return Number(Math.max(0.3, Math.min(maxPen, existing)).toFixed(2))
    }
    return Number(safeDefaultPen.toFixed(2))
  })

  const dPin = Math.max(0.08, cavityConfig.feedthroughPinDiameterMm)
  const dDiel = Math.max(dPin + 0.12, cavityConfig.feedthroughDielDiameterMm)
  const dSleeve = Math.max(dDiel, cavityConfig.feedthroughSleeveDiameterMm)
  const er = Math.max(1.0, cavityConfig.feedthroughEr)
  const z0Ohm = (59.9584916 / Math.sqrt(er)) * Math.log(dDiel / dPin)
  const te11Ghz = 190.85384 / (Math.sqrt(er) * (dPin + dDiel))
  const rHole = 0.5 * Math.max(dDiel, dSleeve)
  const portMargin =
    cavityConfig.cavityHeightMm < 5 ? Math.max(0.15, rHole + 0.12) : Math.max(0.5, rHole + 0.35)
  const minSafePortH = Math.min(0.5 * cavityConfig.cavityHeightMm, Number(portMargin.toFixed(2)))
  const maxSafePortH = Math.max(
    minSafePortH,
    Number((cavityConfig.cavityHeightMm - portMargin).toFixed(2)),
  )

  const baseGap = Math.max(0.15, cavityConfig.cavityHeightMm - cavityConfig.rodLengthMm)
  const isMmWMaxScrew = cavityConfig.cavityWidthMm < 5.0 || cavityConfig.cavityHeightMm < 5.0
  const effTopDielDerived =
    cavityConfig.topDielEnabled &&
    cavityConfig.postStyle === 'straight_rod' &&
    cavityConfig.postCrossSection === 'circular'
      ? resolveEffectiveTopDielectricDims({
          cfg: cavityConfig,
          cavityWidthMm: cavityConfig.cavityWidthMm,
          cavityHeightMm: cavityConfig.cavityHeightMm,
          rodDiameterMm: cavityConfig.rodDiameterMm,
          rodLengthMm: cavityConfig.rodLengthMm,
          tuningScrewDiameterMm: cavityConfig.tuningScrewDiameterMm,
          tuningScrewDepthMm: cavityConfig.tuningScrewDepthMm,
        })
      : null
  const topDielBlockedDerived = Boolean(
    effTopDielDerived &&
      effTopDielDerived.enabled &&
      effTopDielDerived.thicknessMm > 0 &&
      isTopDielectricScrewBlocked(
        effTopDielDerived.idMm,
        cavityConfig.tuningScrewDiameterMm,
        isMmWMaxScrew,
      ),
  )
  const maxScrewDepth =
    cavityConfig.postStyle === 'hollow_post'
      ? Number((baseGap + Math.max(0.0, cavityConfig.hollowBoreDepthMm - 0.35)).toFixed(2))
      : topDielBlockedDerived && effTopDielDerived
        ? Math.max(
            0.0,
            Number(
              (baseGap - effTopDielDerived.thicknessMm - (isMmWMaxScrew ? 0.08 : 0.15)).toFixed(2),
            ),
          )
        : Math.max(0.0, Number((baseGap - 0.15).toFixed(2)))

  return {
    isBoxGridLayout,
    isCulDeSacLayout,
    isCascadedTripletLayout,
    isFoldedLayout,
    isOpenChannel,
    effectiveIrisWidths,
    effectivePostSpacings,
    maxIrisScrewDepth,
    effectiveIrisScrewDepths,
    effectiveTuningScrewDiameters,
    effectiveIrisScrewDiameters,
    effectiveIrisThicknesses: rawThick,
    effectiveCrossDims,
    effectiveCrossPens,
    feedthroughMetrics: { z0Ohm, te11Ghz, rHole, minSafePortH, maxSafePortH },
    maxScrewDepth,
  }
}

export interface BuildCoaxialPayloadOptions {
  cavityConfig: CavityDesignConfig
  spec: CoaxialSpecInput
  refMatrix: number[][] | null
  matrixTargets?: MatrixTargets
  derived?: CoaxialDerivedParams
  overrideDesign?: SpaceMappingIter['design']
  liveOverrides?: CoaxialLiveOverrides
  ignoreLiveOverrides?: boolean
  fmt?: 'step' | 'dxf'
}

export function buildCoaxialGeometryPayload(
  opts: BuildCoaxialPayloadOptions,
): Record<string, unknown> {
  const {
    cavityConfig,
    spec,
    refMatrix,
    overrideDesign,
    ignoreLiveOverrides = false,
    fmt = 'step',
  } = opts
  const live = opts.liveOverrides ?? {}
  const perScrewDepths = live.perScrewDepths ?? null
  const perRodLengths = live.perRodLengths ?? null
  const perIrisWidths = live.perIrisWidths ?? null
  const perIrisHeights = live.perIrisHeights ?? null
  const perIrisScrewDepths = live.perIrisScrewDepths ?? null
  const perIrisThicknesses = live.perIrisThicknesses ?? null
  const overrideTapHeights = live.overrideTapHeights ?? null
  const perCrossPens = live.perCrossPens ?? null
  const perCrossWidths = live.perCrossWidths ?? null

  const targets = opts.matrixTargets ?? computeMatrixTargets(refMatrix, spec)
  const derived = opts.derived ?? deriveCoaxialEffectiveParams(cavityConfig, targets)
  const {
    isBoxGridLayout,
    isCulDeSacLayout,
    isFoldedLayout,
    isOpenChannel,
    effectiveIrisWidths,
    effectivePostSpacings,
    effectiveIrisScrewDepths,
    effectiveTuningScrewDiameters,
    effectiveIrisScrewDiameters,
    effectiveIrisThicknesses,
    effectiveCrossDims,
    effectiveCrossPens,
  } = derived

  const order = refMatrix ? refMatrix.length - 2 : spec.order
  const base: Record<string, unknown> = {
    filter_kind: 'coaxial_cavity',
    order,
    matrix: refMatrix,
    center_freq_mhz: spec.center_freq_mhz,
    bandwidth_mhz: spec.bandwidth_mhz,
    fmt,
  }

  const attachFullCoaxialStyle = (cavW: number, cavH: number, rodDia: number, rodLens: number[]) => {
    const minRod = Math.min(...rodLens)
    const isMmWaveGeom = cavW < 5.0 || cavH < 5.0
    const minHatStep = isMmWaveGeom ? 0.08 : 0.4
    const maxHatDia = Math.max(rodDia + minHatStep + 0.05, cavW * 0.84)
    const safeHatDia = Number(
      Math.min(maxHatDia, Math.max(rodDia + minHatStep, cavityConfig.topHatDiameterMm)).toFixed(3),
    )
    const maxHatThick =
      cavityConfig.postStyle === 'stepped_sir' || cavityConfig.postStyle === 't_shaped_sir'
        ? Math.max(minRod < 2.5 ? 0.12 : 0.5, minRod - (minRod < 2.5 ? 0.15 : 0.8))
        : Math.max(minRod < 2.5 ? 0.12 : 0.5, minRod * 0.48)
    const safeHatThick = Number(
      Math.min(maxHatThick, Math.max(minRod < 2.5 ? 0.12 : 0.5, cavityConfig.topHatThicknessMm)).toFixed(3),
    )
    const minBore = isMmWaveGeom ? 0.15 : 0.35
    const boreClr = isMmWaveGeom ? 0.15 : 0.35
    const safeBoreDia = Number(
      Math.min(Math.max(minBore, rodDia - boreClr), Math.max(minBore, cavityConfig.hollowBoreDiameterMm)).toFixed(3),
    )
    const safeBoreDepth = Number(
      Math.min(Math.max(minBore, minRod - boreClr), Math.max(minBore, cavityConfig.hollowBoreDepthMm)).toFixed(3),
    )
    const rHole = 0.5 * Math.max(cavityConfig.feedthroughDielDiameterMm, cavityConfig.feedthroughSleeveDiameterMm)
    const portMargin = isMmWaveGeom ? Math.max(0.15, rHole + 0.12) : Math.max(0.5, rHole + 0.35)
    const minPortH = Math.min(0.5 * cavH, portMargin)
    const maxPortH = Math.max(minPortH, cavH - portMargin)
    const safePortIn = Number(Math.max(minPortH, Math.min(maxPortH, cavityConfig.portHeightInMm)).toFixed(3))
    const safePortOut = Number(Math.max(minPortH, Math.min(maxPortH, cavityConfig.portHeightOutMm)).toFixed(3))
    const minSafeScrewDia = isMmWaveGeom ? 0.6 : 0.8
    const maxSafeScrewDia = Math.max(minSafeScrewDia, cavW - (isMmWaveGeom ? 0.35 : 0.8))
    const safeScrewDia = Number(
      Math.min(maxSafeScrewDia, Math.max(minSafeScrewDia, cavityConfig.tuningScrewDiameterMm)).toFixed(3),
    )
    const safeTuningScrewDiams = Array.from({ length: order }, (_, idx) => {
      const dRaw = effectiveTuningScrewDiameters[idx] ?? safeScrewDia
      return Number(Math.min(maxSafeScrewDia, Math.max(minSafeScrewDia, dRaw)).toFixed(3))
    })
    const safeIrisScrewDefDia =
      cavityConfig.irisScrewDiameterMm !== null && Number.isFinite(cavityConfig.irisScrewDiameterMm)
        ? Number(Math.min(maxSafeScrewDia, Math.max(minSafeScrewDia, cavityConfig.irisScrewDiameterMm)).toFixed(3))
        : null
    const safeIrisScrewDiams = Array.from({ length: Math.max(0, order - 1) }, (_, idx) => {
      const dRaw = effectiveIrisScrewDiameters[idx] ?? safeIrisScrewDefDia ?? safeScrewDia
      return Number(Math.min(maxSafeScrewDia, Math.max(minSafeScrewDia, dRaw)).toFixed(3))
    })
    const tdPayload = serializeTopDielectricPayload(cavityConfig)
    const desiredMaxScrewDepth = Math.max(
      cavityConfig.tuningScrewDepthMm,
      ...(!ignoreLiveOverrides && perScrewDepths !== null && perScrewDepths.length === rodLens.length
        ? perScrewDepths.map((v) => Number(v) || 0)
        : [0]),
    )
    const tdEff = resolveEffectiveTopDielectricDims({
      cfg: {
        ...cavityConfig,
        topDielEnabled: tdPayload.top_diel_enabled,
      },
      cavityWidthMm: cavW,
      cavityHeightMm: cavH,
      rodDiameterMm: rodDia,
      rodLengthMm: Math.max(...rodLens),
      tuningScrewDiameterMm: Math.max(...safeTuningScrewDiams),
      tuningScrewDepthMm: desiredMaxScrewDepth,
    })
    const tdMinRadClr = isMmWaveGeom ? 0.08 : 0.15

    const screwDepths = rodLens.map((rl, idx) => {
      const gap = Math.max(0.12, cavH - rl)
      const narrowTdBore =
        tdEff.enabled &&
        tdEff.thicknessMm > 0 &&
        isTopDielectricScrewBlocked(tdEff.idMm, safeTuningScrewDiams[idx], isMmWaveGeom)
      const maxDepth =
        cavityConfig.postStyle === 'hollow_post'
          ? Math.max(0.25, gap + Math.max(0.0, safeBoreDepth - 0.35))
          : narrowTdBore
            ? Math.max(0.0, gap - tdEff.thicknessMm - tdMinRadClr)
            : Math.max(0.0, gap - (isMmWaveGeom ? 0.12 : 0.25))
      const hasOverride =
        !ignoreLiveOverrides && perScrewDepths !== null && perScrewDepths.length === rodLens.length
      const desired = hasOverride ? Number(perScrewDepths[idx]) : cavityConfig.tuningScrewDepthMm
      if (desired <= 0.005 || maxDepth <= 0.005) {
        return 0.0
      }
      return Number(Math.max(Math.min(0.05, maxDepth), Math.min(maxDepth, desired)).toFixed(3))
    })

    const maxIrisScrew = Math.max(0.0, cavH - (isMmWaveGeom ? 0.25 : 1.5))
    const fallbackScalarScrew = Number(
      Math.max(0.0, Math.min(maxIrisScrew, cavityConfig.irisCouplingScrewDepthMm)).toFixed(3),
    )
    const rawIrisScrews =
      !ignoreLiveOverrides && perIrisScrewDepths !== null && perIrisScrewDepths.length === order - 1
        ? perIrisScrewDepths
        : effectiveIrisScrewDepths
    const safeIrisScrewDepths = Array.from({ length: Math.max(0, order - 1) }, (_, idx) => {
      if (Math.abs(targets.mainPairs[idx]?.mVal ?? 1) <= 1e-5) return 0
      return Number(Math.max(0.0, Math.min(maxIrisScrew, rawIrisScrews[idx] ?? fallbackScalarScrew)).toFixed(3))
    })

    const defIrisT = Number(Math.max(0.25, Math.min(20.0, cavityConfig.irisThicknessMm)).toFixed(3))
    const rawIrisThick =
      !ignoreLiveOverrides && perIrisThicknesses !== null && perIrisThicknesses.length === order - 1
        ? perIrisThicknesses
        : effectiveIrisThicknesses
    const safeIrisThicknesses = Array.from({ length: Math.max(0, order - 1) }, (_, idx) =>
      Number(Math.max(0.25, Math.min(20.0, rawIrisThick[idx] ?? defIrisT)).toFixed(3)),
    )
    if (isFoldedLayout && safeIrisThicknesses.length >= 3) {
      const nPairs = Math.floor(order / 2)
      const isEvenFolded = order % 2 === 0
      for (let c = 0; c < nPairs; c += 1) {
        if (isEvenFolded && c === nPairs - 1) continue
        const m = order - 2 - c
        if (m >= 0 && m < safeIrisThicknesses.length) {
          const symT = Number((0.5 * (safeIrisThicknesses[c] + safeIrisThicknesses[m])).toFixed(3))
          safeIrisThicknesses[c] = symT
          safeIrisThicknesses[m] = symT
        }
      }
    }

    const effCrossSection = isOpenChannel ? 'square' : cavityConfig.crossSection
    base.cross_section = effCrossSection
    base.cavity_corner_radius_mm =
      effCrossSection === 'square' ? cavityConfig.cavityCornerRadiusMm : 0.0
    base.post_cross_section =
      cavityConfig.postStyle === 't_shaped_sir' ? 'square' : cavityConfig.postCrossSection
    base.post_style = cavityConfig.postStyle
    if (
      cavityConfig.postStyle === 'top_hat_disk' ||
      cavityConfig.postStyle === 'stepped_sir' ||
      cavityConfig.postStyle === 't_shaped_sir'
    ) {
      base.top_hat_diameter_mm = safeHatDia
      base.top_hat_thickness_mm = safeHatThick
    }
    if (cavityConfig.postStyle === 'hollow_post') {
      base.hollow_bore_diameter_mm = safeBoreDia
      base.hollow_bore_depth_mm = safeBoreDepth
    }
    base.tuning_screw_diameter_mm = safeScrewDia
    if (safeTuningScrewDiams.some((d) => Math.abs(d - safeScrewDia) > 1e-3)) {
      base.tuning_screw_diameters_mm = safeTuningScrewDiams
    }
    if (safeIrisScrewDefDia !== null) {
      base.iris_screw_diameter_mm = safeIrisScrewDefDia
    }
    if (
      safeIrisScrewDiams.some((d) => Math.abs(d - (safeIrisScrewDefDia ?? safeScrewDia)) > 1e-3) ||
      safeIrisScrewDefDia !== null
    ) {
      base.iris_screw_diameters_mm = safeIrisScrewDiams
    }
    base.tuning_screw_depths_mm = screwDepths
    base.wall_thickness_mm = Number(Math.max(0.5, Math.min(30.0, cavityConfig.wallThicknessMm)).toFixed(3))
    if (cavityConfig.coverThicknessMm !== undefined && cavityConfig.coverThicknessMm !== null) {
      base.cover_thickness_mm = Number(Math.max(0.4, Math.min(30.0, cavityConfig.coverThicknessMm)).toFixed(3))
    }
    if (cavityConfig.sideWallThicknessMm !== undefined && cavityConfig.sideWallThicknessMm !== null) {
      base.side_wall_thickness_mm = Number(
        Math.max(0.4, Math.min(30.0, cavityConfig.sideWallThicknessMm)).toFixed(3),
      )
    }
    if (cavityConfig.portWallThicknessMm !== undefined && cavityConfig.portWallThicknessMm !== null) {
      base.port_wall_thickness_mm = Number(
        Math.max(0.4, Math.min(30.0, cavityConfig.portWallThicknessMm)).toFixed(3),
      )
    }
    base.channel_mode = isOpenChannel ? 'open_channel' : 'iris_septum'
    if (isOpenChannel) {
      const sEndSafe = Number(
        Math.max(0.35, Math.min(cavW * 2.0, cavityConfig.endWallClearanceMm || 0.5 * cavW)).toFixed(4),
      )
      base.end_wall_clearances_mm = [sEndSafe, sEndSafe]
      base.iris_thickness_mm = 0.0
      base.iris_thicknesses_mm = Array.from({ length: Math.max(0, order - 1) }, () => 0.0)
      base.iris_screw_depths_mm = Array.from({ length: Math.max(0, order - 1) }, () => 0.0)
      base.iris_coupling_screw_depth_mm = 0.0
    } else {
      base.iris_thickness_mm = defIrisT
      base.iris_thicknesses_mm = safeIrisThicknesses
      base.iris_screw_depths_mm = safeIrisScrewDepths
      base.iris_coupling_screw_depth_mm = fallbackScalarScrew
      const pairKeys = Array.from({ length: Math.max(0, order - 1) }, (_, idx) => `${idx + 1}-${idx + 2}`)
      const hasLiveIrisH =
        !ignoreLiveOverrides && perIrisHeights !== null && perIrisHeights.length === pairKeys.length
      const hasCfgIrisH =
        Boolean(cavityConfig.irisHeightsByPair) &&
        pairKeys.some(
          (pk) =>
            typeof cavityConfig.irisHeightsByPair?.[pk] === 'number' &&
            Number.isFinite(cavityConfig.irisHeightsByPair[pk]) &&
            cavityConfig.irisHeightsByPair[pk] > 0,
        )
      if (pairKeys.length > 0 && (hasLiveIrisH || hasCfgIrisH)) {
        const minIrisH = isMmWaveGeom ? 0.25 : 1.0
        base.iris_heights_mm = pairKeys.map((pk, idx) => {
          const rawH = hasLiveIrisH
            ? Number(perIrisHeights![idx])
            : cavityConfig.irisHeightsByPair?.[pk]
          const hVal =
            typeof rawH === 'number' && Number.isFinite(rawH) && rawH > 0 ? rawH : cavH
          return Number(Math.max(minIrisH, Math.min(cavH, hVal)).toFixed(4))
        })
      }
    }
    base.tap_style = cavityConfig.tapStyle
    base.port_face = cavityConfig.portFace
    base.probe_gap_mm = Number(Math.max(0.08, Math.min(cavW * 0.45, cavityConfig.probeGapMm)).toFixed(3))
    base.loop_area_mm2 = Number(Math.max(0.25, cavityConfig.loopAreaMm2).toFixed(2))
    base.cross_coupling_style = cavityConfig.crossCouplingStyle
    base.housing_material = cavityConfig.material
    base.resonator_material = cavityConfig.resonatorMaterial
    base.screw_material = cavityConfig.screwMaterial
    base.waveport_deembed = cavityConfig.waveportDeembed
    base.top_diel_enabled = tdPayload.top_diel_enabled
    base.top_diel_preset = tdPayload.top_diel_preset
    base.top_diel_er = tdPayload.top_diel_er
    base.top_diel_tan_d = tdPayload.top_diel_tan_d
    base.top_diel_od_mm = tdPayload.top_diel_enabled ? tdEff.odMm : null
    base.top_diel_id_mm = tdPayload.top_diel_enabled ? tdEff.idMm : null
    base.top_diel_thickness_mm = tdPayload.top_diel_enabled
      ? tdEff.thicknessMm
      : tdPayload.top_diel_thickness_mm
    base.feedthrough_preset = cavityConfig.feedthroughPreset
    base.feedthrough_dielectric = cavityConfig.feedthroughDielectric
    base.feedthrough_er = Number(Math.max(1.0, cavityConfig.feedthroughEr).toFixed(4))
    base.feedthrough_tand = Number(Math.max(0.0, cavityConfig.feedthroughTand).toFixed(6))
    base.feedthrough_pin_diameter_mm = Number(
      Math.max(0.12, Math.min(2.5, cavityConfig.feedthroughPinDiameterMm)).toFixed(4),
    )
    base.feedthrough_diel_diameter_mm = Number(
      Math.max(0.35, Math.min(12.0, cavityConfig.feedthroughDielDiameterMm)).toFixed(4),
    )
    base.feedthrough_sleeve_diameter_mm = Number(
      Math.max(
        cavityConfig.feedthroughDielDiameterMm,
        Math.min(15.0, cavityConfig.feedthroughSleeveDiameterMm),
      ).toFixed(4),
    )
    base.feedthrough_pin_protrusion_mm = Number(
      Math.max(0.15, Math.min(8.0, cavityConfig.feedthroughPinProtrusionMm)).toFixed(4),
    )
    base.tap_connection_style = cavityConfig.tapConnectionStyle
    base.tap_arm_width_mm = Number(Math.max(0.15, Math.min(12.0, cavityConfig.tapArmWidthMm)).toFixed(3))
    base.tap_arm_thickness_mm = Number(
      Math.max(0.15, Math.min(12.0, cavityConfig.tapArmThicknessMm)).toFixed(3),
    )
    base.tap_wall_clearance_mm = Number(
      Math.max(0.15, Math.min(6.0, cavityConfig.tapWallClearanceMm)).toFixed(3),
    )
    if (cavityConfig.portFace !== 'bottom_floor') {
      base.port_heights_mm = [safePortIn, safePortOut]
    }
    const negativePairs = targets.allPairs
      .filter((p) => p.mVal < -1e-5)
      .map((p) => [p.i - 1, p.j - 1])
    if (negativePairs.length > 0) {
      base.negative_cross_pairs = negativePairs
    }
    const probeTargetPairs: { i: number; j: number; fallbackIdx: number | null }[] = [
      ...targets.crossPairs.map((cp, idx) => ({ i: cp.i, j: cp.j, fallbackIdx: idx })),
      ...(isBoxGridLayout || isCulDeSacLayout
        ? targets.mainPairs
            .filter((p) => p.mVal < -1e-5)
            .map((p) => ({ i: p.i, j: p.j, fallbackIdx: null }))
        : []),
    ]
    if (probeTargetPairs.length > 0) {
      const rPostY =
        cavityConfig.postStyle === 'top_hat_disk' ||
        cavityConfig.postStyle === 'stepped_sir' ||
        cavityConfig.postStyle === 't_shaped_sir'
          ? 0.5 * Math.max(cavityConfig.rodDiameterMm, cavityConfig.topHatDiameterMm)
          : 0.5 * cavityConfig.rodDiameterMm
      const isMmW = cavW < 5.0 || cavH < 5.0
      const availClr = Math.max(0, 0.5 * cavW - rPostY)
      const postClr = isMmW ? 0.2 : 0.6
      const nomMinPen = isMmW ? 0.15 : 0.3
      const preferredCap = availClr - postClr
      const maxPen =
        availClr <= 0.02 ? 0 : Math.max(preferredCap, Math.min(nomMinPen, 0.5 * availClr))
      if (maxPen > 0) {
        const minPen = preferredCap >= nomMinPen ? nomMinPen : Math.min(0.05, maxPen)
        const defaultSafePen = Math.min(
          maxPen,
          Math.max(1.5, Math.min(3.5, 0.5 * cavW - rPostY - 0.8, 0.28 * cavW)),
        )
        base.cross_probe_pens_mm = probeTargetPairs.map((pt) => {
          const key = `${pt.i}-${pt.j}`
          const livePen =
            !ignoreLiveOverrides && perCrossPens && Number.isFinite(perCrossPens[key])
              ? perCrossPens[key]
              : undefined
          const cfgPen = cavityConfig.crossProbePensByPair?.[key]
          const ovPen =
            livePen !== undefined
              ? livePen
              : pt.fallbackIdx !== null
                ? (effectiveCrossPens[pt.fallbackIdx] ?? defaultSafePen)
                : Number.isFinite(cfgPen) && (cfgPen ?? 0) > 0.2
                  ? (cfgPen as number)
                  : defaultSafePen
          return [pt.i - 1, pt.j - 1, Number(Math.max(minPen, Math.min(maxPen, ovPen)).toFixed(4))]
        })
      }
    }
  }

  if (overrideDesign) {
    const cavW = overrideDesign.cavity_width_mm
    const cavH = overrideDesign.cavity_height_mm
    const isMmW = cavW < 5.0 || cavH < 5.0
    const minRodL = isMmW ? 0.25 : 1.0
    const dielMinAir = isMmW ? 0.1 : 0.15
    const rodTopClr =
      cavityConfig.topDielEnabled &&
      cavityConfig.postStyle === 'straight_rod' &&
      cavityConfig.postCrossSection === 'circular'
        ? Math.max(isMmW ? 0.12 : 0.5, cavityConfig.topDielThicknessMm + dielMinAir)
        : isMmW
          ? 0.12
          : 0.5
    const minIrisW = isMmW ? 0.25 : 1.2
    const maxIrisW = cavW * (isMmW ? 0.92 : 0.85)
    const minTap = isMmW ? 0.1 : 0.5
    const rodLens =
      !ignoreLiveOverrides && perRodLengths !== null && perRodLengths.length === order
        ? perRodLengths.map((v) => Number(Math.max(minRodL, Math.min(cavH - rodTopClr, v)).toFixed(4)))
        : overrideDesign.resonator_lengths_mm
    const nMainPairs = Math.max(0, order - 1)
    const irisW =
      !ignoreLiveOverrides && perIrisWidths !== null && perIrisWidths.length === nMainPairs
        ? perIrisWidths.map((v, idx) =>
            Math.abs(targets.mainPairs[idx]?.mVal ?? 1) <= 1e-5 || v <= 1e-5
              ? 0
              : Number(Math.max(minIrisW, Math.min(maxIrisW, v)).toFixed(4)),
          )
        : Array.from({ length: nMainPairs }, (_, idx) => {
            if (Math.abs(targets.mainPairs[idx]?.mVal ?? 1) <= 1e-5) return 0
            const pair = targets.mainPairs[idx]
            const key = pair ? `${pair.i}-${pair.j}` : `${idx + 1}-${idx + 2}`
            const explicitW = cavityConfig.irisWidthsByPair?.[key]
            if (typeof explicitW === 'number' && Number.isFinite(explicitW)) {
              return explicitW <= 1e-5
                ? 0
                : Number(Math.max(minIrisW, Math.min(maxIrisW, explicitW)).toFixed(4))
            }
            const smW = overrideDesign.coupling_dims_mm[idx]
            if (typeof smW === 'number' && Number.isFinite(smW)) {
              return smW <= 1e-5 ? 0 : smW
            }
            const effW = effectiveIrisWidths[idx] ?? 0
            return effW <= 1e-5 ? 0 : effW
          })
    const postSpanMax =
      cavityConfig.postStyle === 'top_hat_disk' || cavityConfig.postStyle === 'stepped_sir'
        ? Math.max(overrideDesign.rod_diameter_mm, cavityConfig.topHatDiameterMm)
        : overrideDesign.rod_diameter_mm
    const minPitch = postSpanMax + 0.15
    const maxPitch = cavW * 2.4
    const postSpacings = isOpenChannel
      ? !ignoreLiveOverrides && perIrisWidths !== null && perIrisWidths.length === order - 1
        ? perIrisWidths.map((v) => Number(Math.max(minPitch, Math.min(maxPitch, v)).toFixed(4)))
        : Array.isArray(overrideDesign.post_spacings_mm) &&
            overrideDesign.post_spacings_mm.length === order - 1
          ? overrideDesign.post_spacings_mm.map((v, idx) => {
              const key = `${idx + 1}-${idx + 2}`
              const explicitSp = cavityConfig.postSpacingsByPair?.[key]
              const rawSp =
                typeof explicitSp === 'number' && Number.isFinite(explicitSp) && explicitSp > minPitch * 0.8
                  ? explicitSp
                  : v
              return Number(Math.max(minPitch, Math.min(maxPitch, rawSp)).toFixed(4))
            })
          : effectivePostSpacings
      : null
    const maxTapH = Math.max(minTap, Math.min(cavH - rodTopClr, Math.min(...rodLens) * 0.92))
    const tapHs =
      !ignoreLiveOverrides && overrideTapHeights !== null
        ? [
            Number(Math.max(minTap, Math.min(maxTapH, overrideTapHeights[0])).toFixed(4)),
            Number(Math.max(minTap, Math.min(maxTapH, overrideTapHeights[1])).toFixed(4)),
          ]
        : overrideDesign.port_dims_mm
    base.cavity_width_mm = cavW
    base.cavity_height_mm = cavH
    base.rod_diameter_mm = overrideDesign.rod_diameter_mm
    base.rod_lengths_mm = rodLens
    base.iris_widths_mm = isOpenChannel ? Array.from({ length: Math.max(0, order - 1) }, () => cavW) : irisW
    if (postSpacings) {
      base.post_spacings_mm = postSpacings
    }
    base.tap_heights_mm = tapHs
    attachFullCoaxialStyle(cavW, cavH, overrideDesign.rod_diameter_mm, rodLens)
    const minCrossW = isMmW ? 0.25 : 1.5
    if (overrideDesign.cross_pairs && overrideDesign.cross_dims_mm) {
      base.cross_iris = overrideDesign.cross_pairs.map(([ci, cj], idx) => {
        const key = `${ci}-${cj}`
        const liveW =
          !ignoreLiveOverrides && perCrossWidths && Number.isFinite(perCrossWidths[key])
            ? perCrossWidths[key]
            : undefined
        const cfgCrossW = cavityConfig.irisWidthsByPair?.[key]
        const explicitCrossW =
          typeof cfgCrossW === 'number' && Number.isFinite(cfgCrossW) && cfgCrossW > 1e-5
            ? cfgCrossW
            : undefined
        const rawW =
          liveW !== undefined
            ? liveW
            : explicitCrossW !== undefined
              ? explicitCrossW
              : (overrideDesign.cross_dims_mm?.[idx] ?? 5.0)
        return [
          ci - 1,
          cj - 1,
          Number(Math.max(minCrossW, Math.min(overrideDesign.cavity_width_mm * 0.85, rawW)).toFixed(4)),
        ]
      })
    } else if (targets.crossPairs.length > 0) {
      base.cross_iris = targets.crossPairs.map((cp, idx) => {
        const key = `${cp.i}-${cp.j}`
        const liveW =
          !ignoreLiveOverrides && perCrossWidths && Number.isFinite(perCrossWidths[key])
            ? perCrossWidths[key]
            : undefined
        const capCross = cavW * ((isBoxGridLayout || isCulDeSacLayout) && !cp.isNegative ? 0.85 : 0.75)
        const rawW = liveW !== undefined ? liveW : (effectiveCrossDims[idx] ?? 5.0)
        return [
          cp.i - 1,
          cp.j - 1,
          Number(Math.max(minCrossW, Math.min(capCross, rawW)).toFixed(4)),
        ]
      })
    }
  } else if (refMatrix) {
    const cw = Math.max(1.0, cavityConfig.cavityWidthMm)
    const isMmW = cw < 5.0 || cavityConfig.cavityHeightMm < 5.0
    const minRodL = isMmW ? 0.25 : 1.0
    const dielMinAir = isMmW ? 0.1 : 0.15
    const rodTopClr =
      cavityConfig.topDielEnabled &&
      cavityConfig.postStyle === 'straight_rod' &&
      cavityConfig.postCrossSection === 'circular'
        ? Math.max(isMmW ? 0.12 : 0.5, cavityConfig.topDielThicknessMm + dielMinAir)
        : isMmW
          ? 0.12
          : 0.5
    const minIrisW = isMmW ? 0.25 : 1.2
    const maxIrisW = cw * (isMmW ? 0.92 : 0.85)
    const minTap = isMmW ? 0.1 : 0.5
    const minCrossW = isMmW ? 0.25 : 1.5
    const fbw = spec.bandwidth_mhz / Math.max(spec.center_freq_mhz, 1)
    const baseRodLengths = Array.from({ length: order }, (_, idx) => {
      const mii = refMatrix[idx + 1]?.[idx + 1] ?? 0
      return Number(Math.max(minRodL, cavityConfig.rodLengthMm * (1.0 + 0.5 * fbw * mii)).toFixed(4))
    })
    const cavH = Number(
      Math.max(cavityConfig.cavityHeightMm, Math.max(...baseRodLengths) + rodTopClr).toFixed(4),
    )
    const rodLengths =
      !ignoreLiveOverrides && perRodLengths !== null && perRodLengths.length === order
        ? perRodLengths.map((v) => Number(Math.max(minRodL, Math.min(cavH - rodTopClr, v)).toFixed(4)))
        : baseRodLengths
    const safeRodDia = Number(Math.min(cavityConfig.rodDiameterMm, cw * 0.8).toFixed(4))
    const rawMainIris =
      !ignoreLiveOverrides && perIrisWidths !== null && perIrisWidths.length === order - 1
        ? perIrisWidths
        : effectiveIrisWidths
    const safeMainIris = isOpenChannel
      ? Array.from({ length: Math.max(0, order - 1) }, () => cw)
      : rawMainIris.map((w, idx) =>
          Math.abs(targets.mainPairs[idx]?.mVal ?? 1) <= 1e-5 || w <= 1e-5
            ? 0
            : Number(Math.max(minIrisW, Math.min(maxIrisW, w)).toFixed(4)),
        )
    const postSpanMax =
      cavityConfig.postStyle === 'top_hat_disk' || cavityConfig.postStyle === 'stepped_sir'
        ? Math.max(safeRodDia, cavityConfig.topHatDiameterMm)
        : safeRodDia
    const minPitch = postSpanMax + 0.15
    const maxPitch = cw * 2.4
    const safePostSpacings = isOpenChannel
      ? (
          !ignoreLiveOverrides && perIrisWidths !== null && perIrisWidths.length === order - 1
            ? perIrisWidths
            : effectivePostSpacings
        ).map((s) => Number(Math.max(minPitch, Math.min(maxPitch, s)).toFixed(4)))
      : null
    const maxTapH = Math.max(minTap, Math.min(cavH - rodTopClr, Math.min(...rodLengths) * 0.92))
    const rawTapIn =
      !ignoreLiveOverrides && overrideTapHeights !== null ? overrideTapHeights[0] : cavityConfig.tapHeightInMm
    const rawTapOut =
      !ignoreLiveOverrides && overrideTapHeights !== null ? overrideTapHeights[1] : cavityConfig.tapHeightOutMm
    const safeTapIn = Number(Math.max(minTap, Math.min(maxTapH, rawTapIn)).toFixed(4))
    const safeTapOut = Number(Math.max(minTap, Math.min(maxTapH, rawTapOut)).toFixed(4))

    base.cavity_width_mm = cw
    base.cavity_height_mm = cavH
    base.rod_diameter_mm = safeRodDia
    base.rod_lengths_mm = rodLengths
    base.iris_widths_mm = safeMainIris
    if (safePostSpacings) {
      base.post_spacings_mm = safePostSpacings
    }
    base.tap_heights_mm = [safeTapIn, safeTapOut]
    attachFullCoaxialStyle(cw, cavH, safeRodDia, rodLengths)
    if (targets.crossPairs.length > 0) {
      base.cross_iris = targets.crossPairs.map((cp, idx) => {
        const key = `${cp.i}-${cp.j}`
        const liveW =
          !ignoreLiveOverrides && perCrossWidths && Number.isFinite(perCrossWidths[key])
            ? perCrossWidths[key]
            : undefined
        const capCross = cw * ((isBoxGridLayout || isCulDeSacLayout) && !cp.isNegative ? 0.85 : 0.75)
        const rawW = liveW !== undefined ? liveW : (effectiveCrossDims[idx] ?? 5.0)
        return [
          cp.i - 1,
          cp.j - 1,
          Number(Math.max(minCrossW, Math.min(capCross, rawW)).toFixed(4)),
        ]
      })
    }
  }

  return base
}
