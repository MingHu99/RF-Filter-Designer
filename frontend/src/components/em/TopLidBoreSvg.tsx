import { useMemo } from 'react'
import {
  isBoxGridCoaxialAssembly,
  isCascadedTripletCoaxialAssembly,
  isCulDeSacCoaxialAssembly,
  isFoldedCoaxialAssembly,
  resolveCascadedTripletCoaxialLayout,
  resolveInvertedCoaxialCavities,
} from '../../lib/cavityTelemetry'
import {
  isTopDielectricScrewBlocked,
  resolveEffectiveTopDielectricDims,
} from '../../lib/payloads/coaxDielectric'
import { type CavityConfig, type EmLiveTuneOverrides, useFilterStore } from '../../store/useFilterStore'

export interface TopLidBoreSvgProps {
  order: number
  refMatrix: number[][] | null
  cavityConfig: CavityConfig
  liveOverrides: EmLiveTuneOverrides | null
  irisWidthsMm?: number[] | null
  irisScrewDepthsMm?: number[] | null
  irisThicknessesMm?: number[] | null
  crossDimsMm?: number[] | null
  /** 1-based resonator index (1..N), matching CmeDiagnosticsPanel & Co-Tune rack */
  hoveredResonatorIdx?: number | null
  onHoverResonator?: (idx: number | null) => void
}

function fmtScrewLabel(d: number): string {
  if (Math.abs(d - 0.8) < 0.06) return 'M0.8'
  if (Math.abs(d - 1.0) < 0.06) return 'M1.0'
  if (Math.abs(d - 1.2) < 0.08) return 'M1.2'
  if (Math.abs(d - 1.6) < 0.08) return 'M1.6'
  if (Math.abs(d - 2.0) < 0.12) return 'M2'
  if (Math.abs(d - 2.5) < 0.12) return 'M2.5'
  if (Math.abs(d - 3.0) < 0.12) return 'M3'
  if (Math.abs(d - 4.0) < 0.15) return 'M4'
  return `Ø${d.toFixed(1)}`
}

/** Exact CAD 16-gon circumscribed drilled bore radius: r_bore(d) = 0.5*d/cos(pi/16) + 0.02 */
function cadBoreRadiusMm(d: number): number {
  return (0.5 * d) / Math.cos(Math.PI / 16) + 0.02
}

export function TopLidBoreSvg({
  order,
  refMatrix,
  cavityConfig,
  liveOverrides,
  irisWidthsMm,
  irisScrewDepthsMm,
  irisThicknessesMm,
  crossDimsMm,
  hoveredResonatorIdx = null,
  onHoverResonator,
}: TopLidBoreSvgProps) {
  const theme = useFilterStore((s) => s.theme)
  const isLight = theme === 'light'
  const tuneStroke = isLight ? '#b45309' : 'var(--wa)'
  const tuneFill = isLight ? 'rgba(180,83,9,0.16)' : 'var(--wa-s)'
  const tuneLeader = isLight ? '#b45309' : 'var(--wa)'
  const dielLegendStroke = isLight ? '#6d28d9' : '#8b5cf6'
  const dielLegendFill = isLight ? 'rgba(109,40,217,0.14)' : 'rgba(139,92,246,0.18)'

  const layout = useMemo(() => {
    const n = Math.max(2, Math.min(16, order))
    const b = Math.max(1, cavityConfig.cavityWidthMm)
    const defaultIrisT = Math.max(0.25, cavityConfig.irisThicknessMm)
    const defaultTuneD = Math.max(0.6, cavityConfig.tuningScrewDiameterMm)
    const defaultIrisD = Math.max(0.6, cavityConfig.irisScrewDiameterMm ?? defaultTuneD)
    const isBoxGrid = isBoxGridCoaxialAssembly(n, refMatrix)
    const isCulDeSac = !isBoxGrid && isCulDeSacCoaxialAssembly(n, refMatrix)
    const isCascadedTriplet = !isBoxGrid && !isCulDeSac && isCascadedTripletCoaxialAssembly(n, refMatrix)
    const isFolded = !isBoxGrid && !isCulDeSac && !isCascadedTriplet && isFoldedCoaxialAssembly(n, refMatrix)

    // Exact backend _resolve_inverted_posts parity (protects port resonators {1, n})
    const invertedCavities = resolveInvertedCoaxialCavities(
      n,
      refMatrix,
      cavityConfig.crossCouplingStyle,
    )

    const tuneDias = Array.from({ length: n }, (_, i) => {
      const ov = cavityConfig.tuningScrewDiametersByCavity?.[i + 1]
      return typeof ov === 'number' && Number.isFinite(ov) && ov > 0 ? ov : defaultTuneD
    })
    const irisCount = Math.max(1, n - 1)
    const irisDias = Array.from({ length: irisCount }, (_, k) => {
      const pairKey = `${k + 1}-${k + 2}`
      const ov = cavityConfig.irisScrewDiametersByPair?.[pairKey]
      return typeof ov === 'number' && Number.isFinite(ov) && ov > 0 ? ov : defaultIrisD
    })
    const irisTs = Array.from({ length: irisCount }, (_, k) => {
      const pairKey = `${k + 1}-${k + 2}`
      const v =
        irisThicknessesMm?.[k] ??
        liveOverrides?.perIrisThicknesses?.[k] ??
        cavityConfig.irisThicknessesByPair?.[pairKey]
      return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : defaultIrisT
    })
    const irisWs = Array.from({ length: irisCount }, (_, k) => {
      const pairKey = `${k + 1}-${k + 2}`
      const v =
        irisWidthsMm?.[k] ??
        liveOverrides?.perIrisWidths?.[k] ??
        cavityConfig.irisWidthsByPair?.[pairKey]
      return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : b * 0.45
    })
    const isOpenChannel =
      !isFolded &&
      !isBoxGrid &&
      !isCulDeSac &&
      !isCascadedTriplet &&
      cavityConfig.crossCouplingStyle === 'interdigital_inline' &&
      cavityConfig.channelMode === 'open_channel'
    const sEnd = Math.max(
      0.5 * cavityConfig.rodDiameterMm + 0.2,
      cavityConfig.endWallClearanceMm || 0.5 * b,
    )
    const postSpacings = Array.from({ length: irisCount }, (_, k) => {
      const pairKey = `${k + 1}-${k + 2}`
      const v =
        irisWidthsMm?.[k] ??
        liveOverrides?.perIrisWidths?.[k] ??
        cavityConfig.postSpacingsByPair?.[pairKey]
      return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : b * 1.05
    })
    const irisDepths = Array.from({ length: irisCount }, (_, k) => {
      if (isOpenChannel) return 0
      const pairKey = `${k + 1}-${k + 2}`
      const v =
        irisScrewDepthsMm?.[k] ??
        liveOverrides?.perIrisScrewDepths?.[k] ??
        cavityConfig.irisScrewDepthsByPair?.[pairKey] ??
        cavityConfig.irisCouplingScrewDepthMm
      return typeof v === 'number' && Number.isFinite(v) ? v : 0
    })

    // Exact cavity centers matching bridge_em/geometry_3d.py (using per-iris thicknesses!)
    const centersMm: { id: number; x: number; y: number; d: number; inverted: boolean }[] = []
    if (isBoxGrid) {
      const colPitch = b + defaultIrisT
      const midT = irisTs[0] ?? defaultIrisT
      const pitchY = b + midT
      for (let i = 0; i < n; i++) {
        const col = Math.floor(i / 2)
        const isBack = i % 2 === 0
        centersMm.push({
          id: i + 1,
          x: col * colPitch,
          y: isBack ? -pitchY * 0.5 : pitchY * 0.5,
          d: tuneDias[i],
          inverted: invertedCavities.has(i + 1),
        })
      }
    } else if (isCulDeSac) {
      const mHalf = Math.floor(n / 2)
      const cL = mHalf - 2
      const pT = mHalf - 1
      const pB = mHalf
      const cR = mHalf + 1
      const pitch = b + defaultIrisT
      for (let i = 0; i < n; i++) {
        let cx = 0
        let cy = 0
        if (i <= cL) {
          cx = (-0.5 - (cL - i)) * pitch
          cy = 0
        } else if (i === pT) {
          cx = 0
          cy = -pitch
        } else if (i === pB) {
          cx = 0
          cy = pitch
        } else {
          cx = (0.5 + (i - cR)) * pitch
          cy = 0
        }
        centersMm.push({
          id: i + 1,
          x: cx,
          y: cy,
          d: tuneDias[i],
          inverted: invertedCavities.has(i + 1),
        })
      }
    } else if (isCascadedTriplet) {
      const ctLayout = resolveCascadedTripletCoaxialLayout(n, refMatrix)
      const baseOrder = ctLayout?.baseOrder ?? Array.from({ length: n }, (_, i) => i)
      const apexEntries = ctLayout?.apexEntries ?? []
      const pitch = b + defaultIrisT
      const coords = new Map<number, { x: number; y: number }>()
      baseOrder.forEach((resIdx, col) => {
        coords.set(resIdx, { x: col * pitch, y: pitch * 0.5 })
      })
      for (const [apexIdx, leftCol] of apexEntries) {
        coords.set(apexIdx, { x: (leftCol + 0.5) * pitch, y: -pitch * 0.5 })
      }
      for (let i = 0; i < n; i++) {
        const pt = coords.get(i) ?? { x: i * pitch, y: 0 }
        centersMm.push({
          id: i + 1,
          x: pt.x,
          y: pt.y,
          d: tuneDias[i],
          inverted: invertedCavities.has(i + 1),
        })
      }
    } else if (isFolded) {
      const isOddFolded = n % 2 === 1
      const pairs = Math.floor(n / 2)
      const nCols = pairs + (isOddFolded ? 1 : 0)
      const colX: number[] = [0]
      for (let c = 0; c < nCols - 1; c++) {
        const mirrorIdx = n - 2 - c
        const sepT = 0.5 * ((irisTs[c] ?? defaultIrisT) + (irisTs[mirrorIdx] ?? defaultIrisT))
        colX.push(colX[c] + b + sepT)
      }
      const turnT = isOddFolded ? defaultIrisT : (irisTs[pairs - 1] ?? defaultIrisT)
      const pitchY = b + turnT
      for (let i = 0; i < pairs; i++) {
        centersMm.push({
          id: i + 1,
          x: colX[i],
          y: -pitchY * 0.5,
          d: tuneDias[i],
          inverted: invertedCavities.has(i + 1),
        })
      }
      if (isOddFolded) {
        centersMm.push({
          id: pairs + 1,
          x: colX[pairs],
          y: 0,
          d: tuneDias[pairs],
          inverted: invertedCavities.has(pairs + 1),
        })
      }
      for (let j = 0; j < pairs; j++) {
        const idx = n - pairs + j
        const col = pairs - 1 - j
        centersMm.push({
          id: idx + 1,
          x: colX[col],
          y: pitchY * 0.5,
          d: tuneDias[idx],
          inverted: invertedCavities.has(idx + 1),
        })
      }
    } else {
      let curX = 0
      for (let i = 0; i < n; i++) {
        centersMm.push({
          id: i + 1,
          x: curX,
          y: 0,
          d: tuneDias[i],
          inverted: invertedCavities.has(i + 1),
        })
        if (i < irisCount) {
          curX += isOpenChannel ? postSpacings[i] : b + irisTs[i]
        }
      }
    }

    // Sequential irises — only drill coupling bore & evaluate ligament when iris screw depth > 0.05mm
    const irisesMm: {
      idx: number
      pair: string
      x: number
      y: number
      rawD: number
      effD: number
      hasScrew: boolean
      ligMm: number | null
    }[] = []
    let minLig = Infinity
    let worstPair = '1-2'
    let drilledIrisCount = 0
    for (let k = 0; k < irisCount; k++) {
      if (refMatrix && Math.abs(refMatrix[k + 1]?.[k + 2] ?? 1) <= 1e-5) continue
      const cA = centersMm[k]
      const cB = centersMm[k + 1]
      const mx = 0.5 * (cA.x + cB.x)
      const my = 0.5 * (cA.y + cB.y)
      const hasScrew = irisDepths[k] > 0.05
      const effD = Math.min(irisDias[k], 0.76 * irisWs[k])
      const pair = `${k + 1}-${k + 2}`
      let ligMm: number | null = null
      if (hasScrew) {
        drilledIrisCount++
        const halfDist = 0.5 * Math.hypot(cB.x - cA.x, cB.y - cA.y)
        const ligCandidates: number[] = []
        if (!cA.inverted) ligCandidates.push(halfDist - cadBoreRadiusMm(cA.d) - cadBoreRadiusMm(effD))
        if (!cB.inverted) ligCandidates.push(halfDist - cadBoreRadiusMm(cB.d) - cadBoreRadiusMm(effD))
        ligMm = ligCandidates.length > 0 ? Math.min(...ligCandidates) : halfDist - cadBoreRadiusMm(effD)
        if (ligMm < minLig) {
          minLig = ligMm
          worstPair = pair
        }
      }
      irisesMm.push({ idx: k, pair, x: mx, y: my, rawD: irisDias[k], effD, hasScrew, ligMm })
    }
    if ((isFolded || isBoxGrid || isCulDeSac || isCascadedTriplet) && refMatrix) {
      let extraIdx = irisCount
      let crossIdx = 0
      for (let i = 1; i <= n; i++) {
        for (let j = i + 2; j <= n; j++) {
          const mv = refMatrix[i]?.[j] ?? 0
          if (Math.abs(mv) <= 1e-5) continue
          const thisCrossIdx = crossIdx++
          const cA = centersMm[i - 1]
          const cB = centersMm[j - 1]
          if (!cA || !cB) continue
          const mx = 0.5 * (cA.x + cB.x)
          const my = 0.5 * (cA.y + cB.y)
          const pair = `${i}-${j}`
          const isNegCap = mv < -1e-5 && cavityConfig.crossCouplingStyle === 'capacitive_probe'
          const rawW =
            liveOverrides?.perCrossWidths?.[pair] ??
            crossDimsMm?.[thisCrossIdx] ??
            cavityConfig.irisWidthsByPair?.[pair] ??
            b * 0.45
          const baseCrossDepth =
            cavityConfig.irisScrewDepthsByPair?.[pair] ?? cavityConfig.irisCouplingScrewDepthMm
          const railDepth =
            mv < -1e-5 && cavityConfig.crossCouplingStyle === 'coupling_screw_window'
              ? Math.max(2.5, baseCrossDepth)
              : isNegCap
                ? 0
                : baseCrossDepth
          const pairIrisD =
            typeof cavityConfig.irisScrewDiametersByPair?.[pair] === 'number' &&
            Number.isFinite(cavityConfig.irisScrewDiametersByPair[pair]) &&
            cavityConfig.irisScrewDiametersByPair[pair] > 0
              ? cavityConfig.irisScrewDiametersByPair[pair]
              : defaultIrisD
          const hasScrew = railDepth > 0.05
          const effD = Math.min(pairIrisD, 0.76 * rawW)
          let ligMm: number | null = null
          if (hasScrew) {
            drilledIrisCount++
            const halfDist = 0.5 * Math.hypot(cB.x - cA.x, cB.y - cA.y)
            const ligCandidates: number[] = []
            if (!cA.inverted) ligCandidates.push(halfDist - cadBoreRadiusMm(cA.d) - cadBoreRadiusMm(effD))
            if (!cB.inverted) ligCandidates.push(halfDist - cadBoreRadiusMm(cB.d) - cadBoreRadiusMm(effD))
            ligMm = ligCandidates.length > 0 ? Math.min(...ligCandidates) : halfDist - cadBoreRadiusMm(effD)
            if (ligMm < minLig) {
              minLig = ligMm
              worstPair = pair
            }
          }
          irisesMm.push({ idx: extraIdx++, pair, x: mx, y: my, rawD: pairIrisD, effD, hasScrew, ligMm })
        }
      }
    }

    const xs = centersMm.map((c) => c.x)
    const ys = centersMm.map((c) => c.y)
    const leftEdgeMm = isOpenChannel ? centersMm[0].x - sEnd : Math.min(...xs) - b * 0.55
    const rightEdgeMm = isOpenChannel
      ? centersMm[centersMm.length - 1].x + sEnd
      : Math.max(...xs) + b * 0.55
    const minX = Math.min(leftEdgeMm, Math.min(...xs) - b * 0.55)
    const maxX = Math.max(rightEdgeMm, Math.max(...xs) + b * 0.55)
    const minY = Math.min(...ys) - b * 0.55
    const maxY = Math.max(...ys) + b * 0.55
    const spanX = Math.max(0.5, maxX - minX)
    const spanY = Math.max(0.5, maxY - minY)

    const vbW = 860
    const vbH = 320
    const padLeft = 56
    const padRight = isFolded && n % 2 === 1 ? 92 : 56
    const padTop = 88
    const padBot = 86
    const sc = Math.min((vbW - padLeft - padRight) / spanX, (vbH - padTop - padBot) / spanY)
    const ox = padLeft + (vbW - padLeft - padRight) * 0.5 - ((minX + maxX) * 0.5) * sc
    const oy = padTop + (vbH - padTop - padBot) * 0.5 - ((minY + maxY) * 0.5) * sc

    const minPitchPx =
      centersMm.length >= 2
        ? Math.min(
            ...centersMm.slice(1).map((c, idx) =>
              Math.hypot(c.x - centersMm[idx].x, c.y - centersMm[idx].y) * sc,
            ),
          )
        : 999

    const isMmW = b < 5.0 || cavityConfig.cavityHeightMm < 5.0
    const topDielCompat = Boolean(
      cavityConfig.topDielEnabled &&
        cavityConfig.postStyle === 'straight_rod' &&
        cavityConfig.postCrossSection === 'circular',
    )
    let dielCrashCount = 0
    let dielNarrowCount = 0
    const topDielRings = centersMm.map((c, idx) => {
      if (!topDielCompat) return null
      const rl = liveOverrides?.perRodLengths?.[idx] ?? cavityConfig.rodLengthMm
      const sd = liveOverrides?.perScrewDepths?.[idx] ?? cavityConfig.tuningScrewDepthMm
      const eff = resolveEffectiveTopDielectricDims({
        cfg: cavityConfig,
        cavityWidthMm: b,
        cavityHeightMm: cavityConfig.cavityHeightMm,
        rodDiameterMm: cavityConfig.rodDiameterMm,
        rodLengthMm: rl,
        tuningScrewDiameterMm: c.d,
        tuningScrewDepthMm: sd,
      })
      const hasTuneHole = !c.inverted && sd > 0.005
      const narrowBore = isTopDielectricScrewBlocked(eff.idMm, c.d, isMmW)
      const crash = hasTuneHole && narrowBore && sd > eff.residualAirGapMm - 0.05
      const narrow = !crash && !c.inverted && narrowBore
      if (crash) dielCrashCount++
      else if (narrow) dielNarrowCount++
      return {
        odMm: eff.odMm,
        idMm: eff.idMm,
        thicknessMm: eff.thicknessMm,
        residualAirGapMm: eff.residualAirGapMm,
        interference: (crash ? 'crash' : narrow ? 'narrow' : 'ok') as 'crash' | 'narrow' | 'ok',
      }
    })

    return {
      vbW,
      vbH,
      sc,
      ox,
      oy,
      b,
      minPitchPx,
      isBoxGrid,
      isCulDeSac,
      isCascadedTriplet,
      isFolded,
      isOpenChannel,
      sEnd,
      centersMm,
      irisesMm,
      drilledIrisCount,
      minLig: Number.isFinite(minLig) ? minLig : null,
      worstPair,
      topDielCompat,
      topDielRings,
      dielCrashCount,
      dielNarrowCount,
    }
  }, [order, refMatrix, cavityConfig, liveOverrides, irisWidthsMm, irisScrewDepthsMm, irisThicknessesMm, crossDimsMm])

  const hw = layout.b * 0.5 * layout.sc
  const rFillet =
    cavityConfig.crossSection === 'circular'
      ? hw
      : Math.max(0, Math.min(hw * 0.45, cavityConfig.cavityCornerRadiusMm * layout.sc))
  const critical = (layout.minLig !== null && layout.minLig < 0.7) || layout.dielCrashCount > 0
  const warn =
    !critical &&
    ((layout.minLig !== null && layout.minLig >= 0.7 && layout.minLig < 0.85) ||
      layout.dielNarrowCount > 0)
  const isMultiRow =
    layout.isFolded || layout.isBoxGrid || layout.isCulDeSac || layout.isCascadedTriplet
  const staggerCavLabels = !isMultiRow && layout.minPitchPx < 78
  const staggerIrisLabels = !isMultiRow && layout.minPitchPx < 96
  const ysAll = layout.centersMm.map((c) => c.y)
  const xsAll = layout.centersMm.map((c) => c.x)
  const minCenterX = Math.min(...xsAll)
  const maxCenterX = Math.max(...xsAll)
  const midY = 0.5 * (Math.min(...ysAll) + Math.max(...ysAll))
  const topWallY = layout.oy + Math.min(...ysAll) * layout.sc - hw
  const botWallY = layout.oy + Math.max(...ysAll) * layout.sc + hw

  // Precompute non-overlapping top/bottom/mid-wall iris screw callout positions for 2-row layouts
  const irisCalloutMeta = useMemo(() => {
    type Placement = 'top' | 'bottom' | 'mid_left' | 'mid_right' | 'mid_inline'
    const entries = layout.irisesMm
      .filter((ir) => ir.hasScrew)
      .map((ir) => {
        const sx = layout.ox + ir.x * layout.sc
        const isMid = isMultiRow && Math.abs(ir.y - midY) < 1e-3
        const isTop = isMultiRow && !isMid && ir.y < midY - 1e-3
        let placement: Placement
        if (isMid) {
          if (ir.x >= maxCenterX - 1e-3) {
            placement = 'mid_right'
          } else if (ir.x <= minCenterX + 1e-3 && sx - hw - 12 >= 76) {
            placement = 'mid_left'
          } else {
            placement = 'mid_inline'
          }
        } else if (isTop) {
          placement = 'top'
        } else {
          placement = 'bottom'
        }
        return { idx: ir.idx, sx, placement, tier: 0 }
      })
    for (const groupPlacement of ['top', 'bottom', 'mid_inline'] as const) {
      const group = entries
        .filter((e) => e.placement === groupPlacement)
        .sort((a, b) => a.sx - b.sx)
      for (let i = 1; i < group.length; i++) {
        if (group[i].sx - group[i - 1].sx < 76) {
          group[i].tier = group[i - 1].tier === 0 ? 1 : 0
        }
      }
    }
    const map = new Map<number, { placement: Placement; tier: number }>()
    for (const e of entries) {
      map.set(e.idx, { placement: e.placement, tier: e.tier })
    }
    return map
  }, [layout.irisesMm, layout.ox, layout.sc, isMultiRow, midY, minCenterX, maxCenterX, hw])

  // Precompute non-overlapping cavity callout side & 2-tier stagger (odd-order folded apex routes cleanly to the right)
  const cavCalloutMeta = useMemo(() => {
    type CavSide = 'above' | 'below' | 'right'
    const isOddFolded = layout.isFolded && layout.centersMm.length % 2 === 1
    const entries = layout.centersMm.map((c, idx) => {
      const sx = layout.ox + c.x * layout.sc
      const isApexRight = isOddFolded && Math.abs(c.y - midY) < 1e-3 && c.x >= maxCenterX - 1e-3
      const side: CavSide = isApexRight
        ? 'right'
        : !isMultiRow
          ? 'above'
          : c.y < midY - 1e-3
            ? 'above'
            : c.y > midY + 1e-3
              ? 'below'
              : c.x < 0
                ? 'above'
                : 'below'
      return { id: c.id, idx, sx, side, tier: 0 }
    })
    for (const targetSide of ['above', 'below'] as const) {
      const group = entries.filter((e) => e.side === targetSide).sort((a, b) => a.sx - b.sx)
      for (let i = 1; i < group.length; i++) {
        if (group[i].sx - group[i - 1].sx < 56) {
          group[i].tier = group[i - 1].tier === 0 ? 1 : 0
        }
      }
    }
    const map = new Map<number, { side: CavSide; tier: number }>()
    for (const e of entries) {
      map.set(e.id, { side: e.side, tier: e.tier })
    }
    return map
  }, [layout.centersMm, layout.isFolded, layout.ox, layout.sc, isMultiRow, midY, maxCenterX])

  return (
    <div
      className="w-full h-full flex flex-col overflow-hidden"
      style={{ background: 'var(--s0)' }}
    >
      <svg viewBox={`0 0 ${layout.vbW} ${layout.vbH}`} className="w-full h-full block select-none">
        {/* Top Title + Cavity Spec */}
        <text x="18" y="22" fill="var(--t1)" fontSize="12" fontWeight="600">
          CNC 顶盖攻牙孔防破孔俯视校核图 (
          {layout.isBoxGrid
            ? '盒型双排 (2×M)'
            : layout.isCulDeSac
              ? '交错三排 (Cul-de-Sac)'
              : layout.isCascadedTriplet
                ? '级联三元组 (CT)'
                : layout.isFolded
                  ? '折叠双排'
                  : layout.isOpenChannel
                    ? '贯通槽道无隔墙'
                    : '直排单列'}
          ) · r_bore(d) = 0.5d/cos(π/16)+0.02
        </text>
        <text
          x={layout.vbW - 18}
          y="22"
          textAnchor="end"
          fill="var(--t3)"
          fontSize="11"
          fontFamily="var(--mono)"
        >
          {layout.isOpenChannel || cavityConfig.crossSection === 'square'
            ? `方腔 ${layout.b.toFixed(2)}mm · 立铣R${cavityConfig.cavityCornerRadiusMm.toFixed(1)}`
            : `圆腔 Ø${layout.b.toFixed(2)}mm`}
        </text>

        {/* Compact Legend Row */}
        <g transform="translate(18, 36)" fontSize="10" fill="var(--t3)" fontFamily="var(--mono)">
          <circle cx="5" cy="0" r="4" fill={tuneFill} stroke={tuneStroke} strokeWidth="1.4" />
          <text x="14" y="3.5">顶盖调谐螺孔</text>
          <circle cx="104" cy="0" r="4" fill="none" stroke="var(--ln3)" strokeDasharray="2.5 1.5" strokeWidth="1.1" />
          <text x="113" y="3.5">腔内谐振杆</text>
          <g transform="translate(196, 0)">
            <circle cx="5" cy="0" r="4" fill="none" stroke="var(--t3)" strokeDasharray="2 1.5" strokeWidth="1.1" />
            <line x1="2.5" y1="-2.5" x2="7.5" y2="2.5" stroke="var(--t3)" strokeWidth="1.1" />
            <line x1="7.5" y1="-2.5" x2="2.5" y2="2.5" stroke="var(--t3)" strokeWidth="1.1" />
            <text x="14" y="3.5">顶盖倒置杆(无孔)</text>
          </g>
          <circle cx="332" cy="0" r="4" fill="var(--ok-s)" stroke="var(--ok)" strokeWidth="1.4" />
          <text x="341" y="3.5">耦合窗螺孔(绿安全/黄预警/红破孔)</text>
          {layout.topDielCompat && (
            <g transform="translate(534, 0)">
              <circle cx="5" cy="0" r="4.5" fill={dielLegendFill} stroke={dielLegendStroke} strokeWidth="1.3" />
              <circle cx="5" cy="0" r="2" fill="var(--s0)" stroke={dielLegendStroke} strokeWidth="0.9" />
              <text x="14" y="3.5">顶端陶瓷环(实心/窄孔防干涉)</text>
            </g>
          )}
        </g>

        {/* Open-channel continuous trough outline */}
        {layout.isOpenChannel && layout.centersMm.length > 0 && (() => {
          const xStart = layout.ox + (layout.centersMm[0].x - layout.sEnd) * layout.sc
          const xEnd =
            layout.ox +
            (layout.centersMm[layout.centersMm.length - 1].x + layout.sEnd) * layout.sc
          const cy = layout.oy + layout.centersMm[0].y * layout.sc
          return (
            <rect
              x={xStart.toFixed(1)}
              y={(cy - hw).toFixed(1)}
              width={Math.max(4, xEnd - xStart).toFixed(1)}
              height={(hw * 2).toFixed(1)}
              rx={rFillet.toFixed(1)}
              fill="rgba(56,189,248,0.06)"
              stroke="var(--ac)"
              strokeWidth="1.6"
            />
          )
        })()}

        {/* Resonator Cavities, Posts, Tuning Bores & Non-Overlapping Leader Callouts */}
        {layout.centersMm.map((c, idx) => {
          const sx = layout.ox + c.x * layout.sc
          const sy = layout.oy + c.y * layout.sc
          const rb = Math.max(4, cadBoreRadiusMm(c.d) * layout.sc)
          const rPost = Math.max(3, cavityConfig.rodDiameterMm * 0.5 * layout.sc)
          const isHov = hoveredResonatorIdx === c.id
          const hasTuneHole =
            !c.inverted &&
            (liveOverrides?.perScrewDepths?.[c.id - 1] ?? cavityConfig.tuningScrewDepthMm) > 0.005
          const dielRing = layout.topDielRings[idx] ?? null

          // Place callout outside the cavity outline with multi-row midY split, right-routed odd apex & 2-tier staggering
          const meta = cavCalloutMeta.get(c.id) ?? { side: 'above' as const, tier: 0 }
          const labelRight = meta.side === 'right'
          const labelAbove = meta.side === 'above'
          const tierOffset = !labelRight && (meta.tier === 1 || (staggerCavLabels && idx % 2 === 1)) ? 16 : 0
          const calloutY = labelRight
            ? sy + 3.5
            : labelAbove
              ? topWallY - 12 - tierOffset
              : botWallY + 20 + tierOffset
          const calloutX = labelRight ? Math.min(layout.vbW - 10, sx + hw + 14) : sx
          const leaderStartX = labelRight ? sx + Math.max(rPost, hasTuneHole ? rb : 0) + 2 : sx
          const leaderEndX = labelRight ? Math.min(layout.vbW - 14, sx + hw + 10) : sx
          const leaderStartY = labelRight
            ? sy
            : labelAbove
              ? sy - (hasTuneHole ? rb : rPost) - 2
              : sy + (hasTuneHole ? rb : rPost) + 2
          const leaderEndY = labelRight ? sy : labelAbove ? calloutY + 4 : calloutY - 10
          const labelText = c.inverted
            ? `R${c.id} 倒置`
            : hasTuneHole
              ? `R${c.id} ${fmtScrewLabel(c.d)}${dielRing && dielRing.interference !== 'ok' ? '⚠' : ''}`
              : `R${c.id} 无孔`

          return (
            <g
              key={`cav-${c.id}`}
              onMouseEnter={() => onHoverResonator?.(c.id)}
              onMouseLeave={() => onHoverResonator?.(null)}
              style={{ cursor: 'pointer' }}
            >
              <title>
                {c.inverted
                  ? `R${c.id}：顶盖倒置起杆（顶盖不开调谐螺孔）`
                  : hasTuneHole
                    ? `R${c.id}：调谐螺钉 ${fmtScrewLabel(c.d)} (Ø${c.d.toFixed(2)} mm)${
                        dielRing
                          ? ` · 陶瓷环 OD ${dielRing.odMm.toFixed(2)} / ID ${dielRing.idMm.toFixed(2)} mm${
                              dielRing.interference === 'crash'
                                ? ' ⚠ 螺钉深插已碰撞陶瓷内孔！'
                                : dielRing.interference === 'narrow'
                                  ? ' ⚠ 陶瓷内孔小于螺钉径，行程限位在陶瓷顶面以上'
                                  : ''
                            }`
                          : ''
                      }`
                    : `R${c.id}：无调谐螺孔（定频结构）${
                        dielRing ? ` · 陶瓷环 OD ${dielRing.odMm.toFixed(2)} / ID ${dielRing.idMm.toFixed(2)} mm` : ''
                      }`}
              </title>
              {!layout.isOpenChannel ? (
                <rect
                  x={(sx - hw).toFixed(1)}
                  y={(sy - hw).toFixed(1)}
                  width={(hw * 2).toFixed(1)}
                  height={(hw * 2).toFixed(1)}
                  rx={rFillet.toFixed(1)}
                  fill={isHov ? 'rgba(56,189,248,0.14)' : 'rgba(56,189,248,0.05)'}
                  stroke={isHov ? 'var(--ac2)' : 'var(--ac)'}
                  strokeWidth={isHov ? '2' : '1.3'}
                />
              ) : isHov ? (
                <circle
                  cx={sx.toFixed(1)}
                  cy={sy.toFixed(1)}
                  r={(Math.max(rPost, hasTuneHole ? rb : 0) + 4.5).toFixed(1)}
                  fill="var(--ac-s)"
                  stroke="var(--ac2)"
                  strokeWidth="1.8"
                />
              ) : null}
              {(() => {
                const isTSirSvg = cavityConfig.postStyle === 't_shaped_sir'
                const isSqPostSvg = cavityConfig.postCrossSection === 'square' || isTSirSvg
                const hasHatSvg =
                  cavityConfig.postStyle === 'top_hat_disk' ||
                  cavityConfig.postStyle === 'stepped_sir' ||
                  isTSirSvg
                const rHatSvg = hasHatSvg
                  ? Math.max(
                      rPost + 1.5,
                      Math.min(
                        hw * 0.86,
                        Math.max(cavityConfig.rodDiameterMm, cavityConfig.topHatDiameterMm) *
                          0.5 *
                          layout.sc,
                      ),
                    )
                  : rPost
                const rBoreInSvg =
                  cavityConfig.postStyle === 'hollow_post'
                    ? Math.max(
                        1.5,
                        Math.min(
                          rPost * 0.82,
                          (cavityConfig.hollowBoreDiameterMm ?? cavityConfig.rodDiameterMm * 0.62) *
                            0.5 *
                            layout.sc,
                        ),
                      )
                    : 0
                return (
                  <>
                    {/* Outer Top-Hat / Stepped-SIR / T-Shaped-SIR head footprint */}
                    {hasHatSvg &&
                      (isTSirSvg ? (
                        <rect
                          x={(sx - rPost).toFixed(1)}
                          y={(sy - rHatSvg).toFixed(1)}
                          width={(rPost * 2).toFixed(1)}
                          height={(rHatSvg * 2).toFixed(1)}
                          rx="1"
                          fill="rgba(56,189,248,0.06)"
                          stroke="var(--ac)"
                          strokeOpacity="0.65"
                          strokeDasharray="2.5 1.5"
                          strokeWidth="1"
                        />
                      ) : isSqPostSvg ? (
                        <rect
                          x={(sx - rHatSvg).toFixed(1)}
                          y={(sy - rHatSvg).toFixed(1)}
                          width={(rHatSvg * 2).toFixed(1)}
                          height={(rHatSvg * 2).toFixed(1)}
                          rx="1"
                          fill="none"
                          stroke="var(--ac)"
                          strokeOpacity="0.6"
                          strokeDasharray="2.5 1.5"
                          strokeWidth="1"
                        />
                      ) : (
                        <circle
                          cx={sx.toFixed(1)}
                          cy={sy.toFixed(1)}
                          r={rHatSvg.toFixed(1)}
                          fill="none"
                          stroke="var(--ac)"
                          strokeOpacity="0.6"
                          strokeDasharray="2.5 1.5"
                          strokeWidth="1"
                        />
                      ))}
                    {/* Base resonator stem footprint (square vs circular) */}
                    {isSqPostSvg ? (
                      <rect
                        x={(sx - rPost).toFixed(1)}
                        y={(sy - rPost).toFixed(1)}
                        width={(rPost * 2).toFixed(1)}
                        height={(rPost * 2).toFixed(1)}
                        rx="0.8"
                        fill="none"
                        stroke="var(--ln3)"
                        strokeDasharray="3 2"
                        strokeWidth="1.15"
                      />
                    ) : (
                      <circle
                        cx={sx.toFixed(1)}
                        cy={sy.toFixed(1)}
                        r={rPost.toFixed(1)}
                        fill="none"
                        stroke="var(--ln3)"
                        strokeDasharray="3 2"
                        strokeWidth="1.1"
                      />
                    )}
                    {/* Hollow blind-bore inner circle */}
                    {rBoreInSvg > 0 && (
                      <circle
                        cx={sx.toFixed(1)}
                        cy={sy.toFixed(1)}
                        r={rBoreInSvg.toFixed(1)}
                        fill="none"
                        stroke="var(--t3)"
                        strokeOpacity="0.75"
                        strokeDasharray="1.8 1.5"
                        strokeWidth="0.95"
                      />
                    )}
                    {/* Concentric top-end ceramic ring outline + screw-bore interference flag (P0-05) */}
                    {dielRing && (() => {
                      const rOd = Math.max(3.5, Math.min(hw * 0.92, dielRing.odMm * 0.5 * layout.sc))
                      const rId =
                        dielRing.idMm > 0.05
                          ? Math.max(1.5, Math.min(rOd - 1.4, dielRing.idMm * 0.5 * layout.sc))
                          : 0
                      const ringStroke =
                        dielRing.interference === 'crash'
                          ? 'var(--er)'
                          : dielRing.interference === 'narrow'
                            ? 'var(--wa)'
                            : dielLegendStroke
                      const ringFill =
                        dielRing.interference === 'crash'
                          ? 'var(--er-s)'
                          : dielRing.interference === 'narrow'
                            ? 'var(--wa-s)'
                            : dielLegendFill
                      return (
                        <g>
                          {rId > 0 ? (
                            <path
                              d={`M ${(sx - rOd).toFixed(1)},${sy.toFixed(1)} a ${rOd.toFixed(1)},${rOd.toFixed(1)} 0 1,0 ${(rOd * 2).toFixed(1)},0 a ${rOd.toFixed(1)},${rOd.toFixed(1)} 0 1,0 -${(rOd * 2).toFixed(1)},0 M ${(sx - rId).toFixed(1)},${sy.toFixed(1)} a ${rId.toFixed(1)},${rId.toFixed(1)} 0 1,1 ${(rId * 2).toFixed(1)},0 a ${rId.toFixed(1)},${rId.toFixed(1)} 0 1,1 -${(rId * 2).toFixed(1)},0`}
                              fill={ringFill}
                              fillRule="evenodd"
                              stroke={ringStroke}
                              strokeWidth={dielRing.interference !== 'ok' ? '1.5' : '1.15'}
                            />
                          ) : (
                            <circle
                              cx={sx.toFixed(1)}
                              cy={sy.toFixed(1)}
                              r={rOd.toFixed(1)}
                              fill={ringFill}
                              stroke={ringStroke}
                              strokeWidth={dielRing.interference !== 'ok' ? '1.5' : '1.15'}
                            />
                          )}
                          {rId > 0 && dielRing.interference !== 'ok' && (
                            <circle
                              cx={sx.toFixed(1)}
                              cy={sy.toFixed(1)}
                              r={rId.toFixed(1)}
                              fill="none"
                              stroke={ringStroke}
                              strokeDasharray="2 1.5"
                              strokeWidth="1.4"
                            />
                          )}
                        </g>
                      )
                    })()}
                  </>
                )
              })()}
              {c.inverted ? (
                <>
                  <line
                    x1={(sx - Math.min(5, rPost * 0.55)).toFixed(1)}
                    y1={(sy - Math.min(5, rPost * 0.55)).toFixed(1)}
                    x2={(sx + Math.min(5, rPost * 0.55)).toFixed(1)}
                    y2={(sy + Math.min(5, rPost * 0.55)).toFixed(1)}
                    stroke="var(--t3)"
                    strokeWidth="1.2"
                  />
                  <line
                    x1={(sx + Math.min(5, rPost * 0.55)).toFixed(1)}
                    y1={(sy - Math.min(5, rPost * 0.55)).toFixed(1)}
                    x2={(sx - Math.min(5, rPost * 0.55)).toFixed(1)}
                    y2={(sy + Math.min(5, rPost * 0.55)).toFixed(1)}
                    stroke="var(--t3)"
                    strokeWidth="1.2"
                  />
                </>
              ) : hasTuneHole ? (
                <circle
                  cx={sx.toFixed(1)}
                  cy={sy.toFixed(1)}
                  r={rb.toFixed(1)}
                  fill={tuneFill}
                  stroke={tuneStroke}
                  strokeWidth="1.6"
                />
              ) : null}

              {/* Crisp leader tick + outside callout label */}
              <line
                x1={leaderStartX.toFixed(1)}
                y1={leaderStartY.toFixed(1)}
                x2={leaderEndX.toFixed(1)}
                y2={leaderEndY.toFixed(1)}
                stroke={hasTuneHole ? tuneLeader : 'var(--ln3)'}
                strokeOpacity={hasTuneHole ? (isLight ? 0.65 : 0.55) : 1}
                strokeWidth="1"
                strokeDasharray={hasTuneHole ? undefined : '2 2'}
              />
              <text
                x={calloutX.toFixed(1)}
                y={calloutY.toFixed(1)}
                textAnchor={labelRight ? 'start' : 'middle'}
                fill={hasTuneHole ? 'var(--t0)' : 'var(--t3)'}
                fontSize="10"
                fontWeight={hasTuneHole ? '600' : '500'}
                fontFamily="var(--mono)"
              >
                {labelText}
              </text>
            </g>
          )
        })}

        {/* Coupling Irises / Inter-Cavity Screws with Non-Overlapping Staggered Bottom Callouts */}
        {layout.irisesMm.map((ir) => {
          const sx = layout.ox + ir.x * layout.sc
          const sy = layout.oy + ir.y * layout.sc
          if (!ir.hasScrew) {
            // In open-channel mode (no septum walls / zero iris screws), omit redundant "无螺钉" text spam
            if (layout.isOpenChannel) {
              return (
                <g key={`iris-${ir.idx}`}>
                  <title>{`S${ir.pair}：贯通槽道无隔墙、无耦合螺钉`}</title>
                  <circle cx={sx.toFixed(1)} cy={sy.toFixed(1)} r="2" fill="var(--t4)" opacity="0.55" />
                </g>
              )
            }
            const tierOffset = staggerIrisLabels && ir.idx % 2 === 1 ? 15 : 0
            const labelY = botWallY + 18 + tierOffset
            return (
              <g key={`iris-${ir.idx}`}>
                <title>{`W${ir.pair}：无耦合螺钉孔`}</title>
                <circle
                  cx={sx.toFixed(1)}
                  cy={sy.toFixed(1)}
                  r="2.6"
                  fill="none"
                  stroke="var(--t4)"
                  strokeDasharray="2 2"
                  strokeWidth="1"
                />
                {!isMultiRow && (
                  <>
                    <line
                      x1={sx.toFixed(1)}
                      y1={(sy + 4).toFixed(1)}
                      x2={sx.toFixed(1)}
                      y2={(labelY - 9).toFixed(1)}
                      stroke="var(--ln2)"
                      strokeWidth="0.9"
                      strokeDasharray="2 2"
                    />
                    <text
                      x={sx.toFixed(1)}
                      y={labelY.toFixed(1)}
                      textAnchor="middle"
                      fill="var(--t3)"
                      fontSize="9"
                      fontFamily="var(--mono)"
                    >
                      W{ir.pair} 无孔
                    </text>
                  </>
                )}
              </g>
            )
          }
          const rb = Math.max(3.4, cadBoreRadiusMm(ir.effD) * layout.sc)
          const lig = ir.ligMm ?? 2.0
          const isBad = lig < 0.7
          const isWarn = !isBad && lig < 0.85
          const strokeCol = isBad ? 'var(--er)' : isWarn ? 'var(--wa)' : 'var(--ok)'
          const textCol = isBad ? 'var(--er-tx)' : isWarn ? 'var(--wa-tx)' : 'var(--ok-tx)'
          const tierOffset = staggerIrisLabels && ir.idx % 2 === 1 ? 17 : 0
          const callout = irisCalloutMeta.get(ir.idx) ?? {
            placement: isMultiRow
              ? Math.abs(ir.y - midY) < 1e-3
                ? ('mid_right' as const)
                : ir.y < midY - 1e-3
                  ? ('top' as const)
                  : ('bottom' as const)
              : ('bottom' as const),
            tier: 0,
          }
          const isTopRowIris = callout.placement === 'top'
          const isMidWallIris =
            callout.placement === 'mid_left' ||
            callout.placement === 'mid_right' ||
            callout.placement === 'mid_inline'
          const multiTierOffset = callout.tier === 1 ? 13 : 0
          const labelX =
            callout.placement === 'mid_right'
              ? Math.min(layout.vbW - 14, sx + hw + 14)
              : callout.placement === 'mid_left'
                ? Math.max(14, sx - hw - 14)
                : sx
          const labelY =
            callout.placement === 'mid_right' || callout.placement === 'mid_left'
              ? sy + 3
              : callout.placement === 'mid_inline'
                ? callout.tier === 1
                  ? sy + rb + 11
                  : sy - rb - 5
                : isTopRowIris
                  ? topWallY - 28 - multiTierOffset
                  : isMultiRow
                    ? botWallY + 36 + multiTierOffset
                    : botWallY + 20 + tierOffset
          const labelAnchor =
            callout.placement === 'mid_right'
              ? 'start'
              : callout.placement === 'mid_left'
                ? 'end'
                : 'middle'
          return (
            <g key={`iris-${ir.idx}`}>
              <title>{`W${ir.pair}：${fmtScrewLabel(ir.effD)} 耦合螺孔 · 最小净壁厚 ${lig.toFixed(2)} mm`}</title>
              <circle
                cx={sx.toFixed(1)}
                cy={sy.toFixed(1)}
                r={rb.toFixed(1)}
                fill={isBad ? 'var(--er-s)' : isWarn ? 'var(--wa-s)' : 'var(--ok-s)'}
                stroke={strokeCol}
                strokeWidth="1.6"
              />
              {!isMidWallIris && (
                <line
                  x1={sx.toFixed(1)}
                  y1={(isTopRowIris ? sy - rb - 2 : sy + rb + 2).toFixed(1)}
                  x2={sx.toFixed(1)}
                  y2={(isTopRowIris ? labelY + 4 : labelY - 10).toFixed(1)}
                  stroke={strokeCol}
                  strokeWidth="1"
                  opacity="0.7"
                />
              )}
              <text
                x={labelX.toFixed(1)}
                y={labelY.toFixed(1)}
                textAnchor={labelAnchor}
                fill={textCol}
                fontSize="9.5"
                fontWeight="700"
                fontFamily="var(--mono)"
              >
                W{ir.pair} {fmtScrewLabel(ir.effD)}·{lig.toFixed(2)}
              </text>
            </g>
          )
        })}

        <text
          x="18"
          y={layout.vbH - 14}
          fill={critical ? 'var(--er)' : warn ? 'var(--wa)' : 'var(--ok)'}
          fontSize="11"
          fontWeight="600"
          fontFamily="var(--mono)"
        >
          {layout.minLig === null
            ? `✓ 当前全部耦合窗无攻牙孔（窗螺钉深 ≤ 0.05mm），顶盖仅钻谐振腔调谐孔`
            : `最薄相邻螺孔净壁厚 (W${layout.worstPair}): ${layout.minLig.toFixed(2)} mm ${
                layout.minLig < 0.7
                  ? '⚠ < 0.70mm 破孔风险！'
                  : layout.minLig < 0.85
                    ? '⚠ < 0.85mm 偏薄预警'
                    : '✓ ≥ 0.85mm 安全'
              }`}
          {layout.dielCrashCount > 0
            ? ` · ⚠ ${layout.dielCrashCount} 腔螺钉碰撞陶瓷环！`
            : layout.dielNarrowCount > 0
              ? ` · ⚠ ${layout.dielNarrowCount} 腔陶瓷内孔窄于螺钉(行程受限)`
              : ''}
          {layout.isOpenChannel || cavityConfig.crossSection === 'square'
            ? ` · 立铣圆角 R=${cavityConfig.cavityCornerRadiusMm.toFixed(1)}mm`
            : ''}
        </text>
      </svg>
    </div>
  )
}
