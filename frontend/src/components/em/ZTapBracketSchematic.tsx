import { useId, useMemo } from 'react'
import { resolveEffectiveTopDielectricDims } from '../../lib/payloads/coaxDielectric'
import { type CavityMetalMaterial, useFilterStore } from '../../store/useFilterStore'
import { resolveMetalDisplayColor } from './MaterialDualSwatch'

export interface ZTapBracketSchematicProps {
  cavityWidthMm: number
  cavityHeightMm: number
  wallThicknessMm: number
  rodDiameterMm: number
  rodLengthMm: number
  postCrossSection?: 'circular' | 'square'
  postStyle: 'straight_rod' | 'top_hat_disk' | 'hollow_post' | 'stepped_sir' | 't_shaped_sir'
  topHatDiameterMm: number
  topHatThicknessMm: number
  hollowBoreDiameterMm?: number
  hollowBoreDepthMm?: number
  floorThicknessMm?: number
  coverThicknessMm?: number
  housingMaterial: CavityMetalMaterial
  resonatorMaterial: CavityMetalMaterial
  tapStyle: 'direct_tap' | 'capacitive_probe' | 'inductive_loop'
  tapConnectionStyle: 'integral_arm' | 'bent_pin'
  tapHeightMm: number
  portHeightMm: number
  pinDiameterMm: number
  dielDiameterMm: number
  sleeveDiameterMm: number
  pinProtrusionMm: number
  feedthroughEr: number
  tapArmThicknessMm: number
  tapWallClearanceMm?: number
  probeGapMm?: number
  loopAreaMm2?: number
  portFace?: 'side_wall' | 'end_wall' | 'bottom_floor'
  topDielEnabled?: boolean
  topDielEr?: number
  topDielOdMm?: number | null
  topDielIdMm?: number | null
  topDielThicknessMm?: number
  tuningScrewDiameterMm?: number
  tuningScrewDepthMm?: number
}

/**
 * Interactive 2D Engineering Cross-Section SVG for Step 2:
 * - direct_tap: 50-Ohm Glass Bead + Z-Shaped Suspended Tap Bracket (or bent pin/strap)
 * - capacitive_probe: 50-Ohm Glass Bead + Capacitive Disk Probe (coplanar or 3-segment vertical jog)
 * - inductive_loop: 50-Ohm Glass Bead + Floor-Grounded CNC Loop Bracket (zero extra wire bends)
 */
export function ZTapBracketSchematic(props: ZTapBracketSchematicProps) {
  const {
    cavityWidthMm,
    cavityHeightMm,
    wallThicknessMm,
    rodDiameterMm,
    rodLengthMm,
    postCrossSection = 'circular',
    postStyle,
    topHatDiameterMm,
    topHatThicknessMm,
    hollowBoreDiameterMm,
    hollowBoreDepthMm,
    floorThicknessMm,
    coverThicknessMm,
    housingMaterial,
    resonatorMaterial,
    tapStyle,
    tapConnectionStyle,
    tapHeightMm,
    portHeightMm,
    pinDiameterMm,
    dielDiameterMm,
    sleeveDiameterMm,
    pinProtrusionMm,
    feedthroughEr,
    tapArmThicknessMm,
    tapWallClearanceMm = 1.2,
    probeGapMm = 1.2,
    loopAreaMm2 = 16.0,
    portFace = 'side_wall',
    topDielEnabled = false,
    topDielEr = 9.8,
    topDielOdMm = null,
    topDielIdMm = null,
    topDielThicknessMm = 1.5,
    tuningScrewDiameterMm = 3.0,
    tuningScrewDepthMm = 0.0,
  } = props

  const theme = useFilterStore((s) => s.theme)
  const isLight = theme === 'light'
  const svgUid = useId().replace(/[^a-zA-Z0-9_-]/g, '_')
  const wallHatchId = `${svgUid}_wallHatch`
  const ceramicHatchId = `${svgUid}_ceramicHatch`
  const postGradId = `${svgUid}_postGrad`
  const housingBracketGradId = `${svgUid}_housingBracketGrad`
  const mHColor = resolveMetalDisplayColor(housingMaterial, theme)
  const mPColor = resolveMetalDisplayColor(resonatorMaterial, theme)
  const pinFillCol = isLight ? '#d97706' : '#f59e0b'
  const pinStrokeCol = isLight ? '#b45309' : 'var(--wa)'
  const diskFillCol = isLight ? '#d97706' : 'var(--wa)'
  const diskStrokeCol = isLight ? '#92400e' : 'var(--wa-tx)'
  const solderFillCol = 'var(--ok)'
  const dielStrokeCol = isLight ? '#7c3aed' : '#a78bfa'
  const dielFillCol = isLight ? 'rgba(124, 58, 237, 0.16)' : 'rgba(167, 139, 250, 0.24)'

  const metrics = useMemo(() => {
    const effEr = Number.isFinite(feedthroughEr) ? Math.max(1, feedthroughEr) : 1
    const effPin = Number.isFinite(pinDiameterMm) ? Math.max(0.05, pinDiameterMm) : 0.05
    const effDiel = Number.isFinite(dielDiameterMm)
      ? Math.max(effPin + 0.05, dielDiameterMm)
      : effPin + 0.05
    const z0 =
      Number.isFinite(dielDiameterMm) &&
      Number.isFinite(pinDiameterMm) &&
      dielDiameterMm > pinDiameterMm &&
      Number.isFinite(feedthroughEr) &&
      feedthroughEr >= 1
        ? (60 / Math.sqrt(effEr)) * Math.log(effDiel / effPin)
        : 50
    const denom = Math.PI * Math.sqrt(effEr) * 0.5 * (effDiel + effPin)
    const fcTe11Ghz = Number.isFinite(denom) && denom > 1e-6 ? 300 / denom : 0
    return { z0, fcTe11Ghz }
  }, [dielDiameterMm, pinDiameterMm, feedthroughEr])

  // Generous 158px left margin prevents port_z callout clipping at any parameter value
  const W = 540
  const H = 316
  const padL = 158
  const padR = 112
  const padT = 32
  const padB = 34

  const isMmw = cavityWidthMm < 5.0 || cavityHeightMm < 5.0
  const cavW = Math.max(isMmw ? 1.2 : 4.5, cavityWidthMm)
  const cavH = Math.max(rodLengthMm + (isMmw ? 0.15 : 0.5), cavityHeightMm)
  const topDielActive = Boolean(
    topDielEnabled && postStyle === 'straight_rod' && postCrossSection === 'circular',
  )
  const topDielEff = useMemo(() => {
    if (!topDielActive) return null
    return resolveEffectiveTopDielectricDims({
      cfg: {
        topDielEnabled: true,
        topDielPreset: 'custom',
        topDielEr,
        topDielTanD: 0.0002,
        topDielOdMm,
        topDielIdMm,
        topDielThicknessMm,
      },
      cavityWidthMm: cavW,
      cavityHeightMm: cavH,
      rodDiameterMm,
      rodLengthMm,
      tuningScrewDiameterMm,
      tuningScrewDepthMm,
    })
  }, [
    topDielActive,
    topDielEr,
    topDielOdMm,
    topDielIdMm,
    topDielThicknessMm,
    cavW,
    cavH,
    rodDiameterMm,
    rodLengthMm,
    tuningScrewDiameterMm,
    tuningScrewDepthMm,
  ])
  const wallT = Math.max(isMmw ? 0.4 : 1.0, Math.min(isMmw ? 3.2 : 12, wallThicknessMm))
  const floorT = Math.max(
    isMmw ? 0.4 : 0.8,
    Math.min(isMmw ? 2.4 : 8, floorThicknessMm ?? wallT * 0.72),
  )
  const lidT = Math.max(
    isMmw ? 0.35 : 0.7,
    Math.min(isMmw ? 2.0 : 6, coverThicknessMm ?? wallT * 0.6),
  )
  const spanX = wallT + cavW * 0.86
  const spanY = cavH + floorT + lidT * 0.85
  const k = Math.min((W - padL - padR) / spanX, (H - padT - padB) / spanY)

  const X = (mm: number) => padL + (mm + wallT) * k
  const Yz = (mm: number) => H - padB - floorT * k - mm * k

  const xWallOuter = X(-wallT)
  const xWallInner = X(0)
  const xPostCenter = cavW * 0.5
  const xPostLeft = xPostCenter - rodDiameterMm * 0.5
  const pinR = Math.max(isMmw ? 0.08 : 0.15, pinDiameterMm * 0.5)
  const dielR = Math.max(pinR + (isMmw ? 0.08 : 0.2), dielDiameterMm * 0.5)
  const slvR = Math.max(dielR + (isMmw ? 0.06 : 0.12), sleeveDiameterMm * 0.5)

  const minHatH = rodLengthMm < 2.5 ? 0.12 : 0.5
  const minStemClr = rodLengthMm < 2.5 ? 0.15 : 0.8
  const hatH =
    postStyle === 'top_hat_disk'
      ? Math.max(
          minHatH,
          Math.min(
            Math.max(minHatH, rodLengthMm * 0.45),
            topHatThicknessMm > 0 ? topHatThicknessMm : 1.5,
          ),
        )
      : 0
  const sirH =
    postStyle === 'stepped_sir' || postStyle === 't_shaped_sir'
      ? Math.max(
          minHatH,
          Math.min(
            Math.max(minHatH, rodLengthMm - minStemClr),
            topHatThicknessMm > 0 ? topHatThicknessMm : rodLengthMm * 0.42,
          ),
        )
      : 0
  const capH = postStyle === 'top_hat_disk' ? hatH : sirH
  const isSquarePostSec = postCrossSection === 'square' || postStyle === 't_shaped_sir'
  const isHollowSec = postStyle === 'hollow_post'
  const minBoreWallSec = rodDiameterMm < 1.5 ? 0.16 : 0.45
  const boreDiaSec = isHollowSec
    ? Math.max(
        rodDiameterMm < 1.5 ? 0.12 : 0.5,
        Math.min(
          Math.max(0.12, rodDiameterMm - minBoreWallSec),
          hollowBoreDiameterMm ?? rodDiameterMm * 0.62,
        ),
      )
    : 0
  const boreDepthSec = isHollowSec
    ? Math.max(
        rodLengthMm < 2.5 ? 0.15 : 0.5,
        Math.min(
          Math.max(0.15, rodLengthMm - (rodLengthMm < 2.5 ? 0.2 : 1.0)),
          hollowBoreDepthMm ?? rodLengthMm * 0.6,
        ),
      )
    : 0
  // t_shaped_sir flares perpendicular to the channel (along Y = side_wall; zero overhang along X = end_wall!)
  const hasOverhangInSection =
    postStyle === 'top_hat_disk' ||
    postStyle === 'stepped_sir' ||
    (postStyle === 't_shaped_sir' && portFace === 'side_wall')
  const capD = hasOverhangInSection
    ? Math.max(rodDiameterMm + (isMmw ? 0.1 : 0.5), Math.min(cavW * 0.85, topHatDiameterMm))
    : rodDiameterMm

  const tapZ = Math.max(isMmw ? 0.15 : 0.8, Math.min(rodLengthMm - (isMmw ? 0.1 : 0.5), tapHeightMm))
  const portZ = Math.max(
    dielR + (isMmw ? 0.12 : 0.4),
    Math.min(cavH - dielR - (isMmw ? 0.12 : 0.4), portHeightMm),
  )
  const armTRaw = Math.max(isMmw ? 0.18 : 0.42, Math.min(isMmw ? 0.8 : 2.6, tapArmThicknessMm))

  // 1) Direct-tap Z-bracket / monolithic shoulder geometry (exact 1:1 parity with coax_subassemblies_3d.py)
  const xPadStart = Math.min(
    xPostLeft - (isMmw ? 0.12 : 0.55),
    Math.max(isMmw ? 0.18 : 0.35, tapWallClearanceMm),
  )
  const availSpanSvg = Math.max(0.2, xPostLeft - xPadStart)
  const zClrSvg = isMmw ? 0.1 : 0.25
  const zShelfTopEst = Math.max(zClrSvg + 0.15, Math.min(Math.max(zClrSvg + 0.15, cavH - zClrSvg), portZ - pinR))
  let armT = armTRaw
  if (!isMmw) {
    const tCapFloor = 2 * Math.max(0, tapZ - zClrSvg)
    const tCapSpan = 0.48 * availSpanSvg
    let tCap = Math.min(tCapFloor, tCapSpan)
    if (Math.abs(zShelfTopEst - tapZ) > 0.18) {
      const tCapZ =
        zShelfTopEst >= tapZ
          ? (zShelfTopEst - tapZ - 0.4) / 1.5
          : 2 * (tapZ - zShelfTopEst - 2 * pinR - 0.4)
      tCap = Math.min(tCap, tCapZ)
    }
    armT = Math.min(armTRaw, Math.max(0.42, tCap))
  }
  const halfArm = armT * 0.5
  const zRootBot = Math.max(zClrSvg, Math.min(Math.max(zClrSvg, cavH - armT - zClrSvg), tapZ - halfArm))
  const zRootTop = zRootBot + armT
  const zShelfTop = Math.max(armT + zClrSvg, Math.min(Math.max(armT + zClrSvg, cavH - zClrSvg), portZ - pinR))
  const zShelfBot = Math.max(zClrSvg, zShelfTop - armT)
  const isAligned = Math.abs(zShelfTop - zRootTop) <= 0.08

  const riserT = Math.min(armT, Math.max(isMmw ? 0.18 : 0.38, 0.34 * availSpanSvg))
  const bendClrSvg = isMmw ? 0.12 : 0.25
  const padMinSvg = isMmw
    ? 0.12
    : zShelfTopEst < tapZ
      ? Math.min(0.35, Math.max(0.2, availSpanSvg - riserT - 0.42))
      : 0.2
  // Wall is at x=0 (left), post face is at xPostLeft (right): bias riser left (outer) to keep >=0.44 mm gap to post
  const xBend1Centered = 0.5 * (xPadStart + xPostLeft) + 0.5 * riserT
  const xBend1Min = Math.min(xPostLeft - bendClrSvg, xPadStart + padMinSvg + riserT)
  const xBend1Max = Math.max(xBend1Min, xPostLeft - bendClrSvg)
  const xBend1 =
    !isMmw && !hasOverhangInSection
      ? Math.max(xBend1Min, Math.min(xBend1Max, Math.min(xBend1Centered, xPostLeft - 0.44)))
      : Math.max(
          xPadStart + bendClrSvg + riserT,
          Math.min(xPostLeft - bendClrSvg, xBend1Centered),
        )
  const xBend0 = xBend1 - riserT
  const xBend = 0.5 * (xBend0 + xBend1)
  const airClearMm = Math.max(0, Math.min(zRootBot, zShelfBot))
  const rawXPinTip = Math.min(xPostLeft - (isMmw ? 0.08 : 0.35), Math.max(isMmw ? 0.25 : 0.6, pinProtrusionMm))
  const riserBlocksPinSvg = !isAligned && availSpanSvg >= (isMmw ? 1.0 : 0.9) && zRootTop > zShelfTop + 1e-6
  const xPinTip = riserBlocksPinSvg
    ? Math.min(rawXPinTip, Math.max(xPadStart + 0.05, xBend0 - 0.02))
    : rawXPinTip
  const solderLapMm = Math.max(0, xPinTip - xPadStart)
  const radialGapSvg = Math.max(0.5, 0.5 * (cavW - rodDiameterMm))
  const minWallGapSvg =
    radialGapSvg >= 0.85 ? Math.min(1.0, Math.max(0.45, 0.22 * radialGapSvg)) : 0.25
  const wallGapRisk = xPadStart < minWallGapSvg
  const pinShortRisk = solderLapMm < (isMmw ? 0.08 : 0.3)

  // 2) Capacitive-probe geometry (aligned with ResonatorUnit3DViewer.tsx:2719-2783 & geometry_3d.py:3907-3937)
  const xCapLeft = xPostCenter - capD * 0.5
  const xProbeTarget = capH > 0 && tapZ >= rodLengthMm - capH - 0.15 ? xCapLeft : xPostLeft
  const probeGapEff = Math.max(0.06, Math.min(Math.max(0.12, xProbeTarget - 0.85), probeGapMm))
  const xDiskFace = xProbeTarget - probeGapEff
  const tDisk = Math.max(0.45, Math.min(1.15, xPostLeft * 0.1))
  const xDiskLeft = Math.max(0.3, xDiskFace - tDisk)
  const isMmwDisk = isMmw || cavH < 2.5
  const minRDisk = isMmwDisk ? 0.18 : 1.1
  const diskClearMargin = isMmwDisk ? 0.12 : 0.35
  const maxRDiskByCav = Math.max(
    0.12,
    Math.min(cavH * 0.38, tapZ - diskClearMargin, cavH - tapZ - diskClearMargin),
  )
  const rDisk = Math.min(
    maxRDiskByCav,
    Math.max(minRDisk, Math.min(5.2, rodDiameterMm * 0.42, cavH * 0.12)),
  )
  const rProbeStem = Math.max(pinR, Math.min(0.85, rDisk * 0.24))
  const hasProbeJog = Math.abs(portZ - tapZ) > 0.15
  const xClearForJog = Math.min(xDiskLeft, xCapLeft - 0.35)
  const xProbeJog = Math.max(
    rProbeStem * 1.35,
    Math.min(Math.max(rProbeStem * 1.4, xDiskLeft - rProbeStem * 1.15), 0.5 * xClearForJog),
  )

  // 3) Floor-grounded CNC inductive-loop bracket geometry (zero wire bends!)
  const xLoopMax = Math.max(xPadStart + armT, xPostLeft - 0.8)
  const xLoopPost = Math.max(
    xPadStart + armT,
    Math.min(xLoopMax, loopAreaMm2 / Math.max(1.5, portZ)),
  )
  const xPinTipLoop = Math.min(xLoopPost, Math.max(0.6, pinProtrusionMm))
  const solderLapLoopMm = Math.max(0, xPinTipLoop - xPadStart)
  const pinShortRiskLoop = solderLapLoopMm < 0.3

  const showWallClearanceTag =
    (tapStyle === 'direct_tap' && tapConnectionStyle === 'integral_arm') ||
    tapStyle === 'inductive_loop'

  const isMmwCav = cavW < 5.0 || cavH < 5.0
  const stemGapSvg = xPostLeft - xBend1
  const headGapSvg = xCapLeft - xBend1
  const useCreviceFreeShoulder =
    tapStyle === 'direct_tap' &&
    tapConnectionStyle === 'integral_arm' &&
    !isAligned &&
    zShelfTop <= rodLengthMm + 1e-4 &&
    ((postStyle === 't_shaped_sir' && isMmwCav) ||
      (hasOverhangInSection &&
        (xCapLeft - xPadStart < 1.0 || headGapSvg < 0.4 || rodLengthMm - capH - zRootTop < 0.4)) ||
      (!hasOverhangInSection && (availSpanSvg < (isMmwCav ? 1.0 : 0.9) || stemGapSvg < 0.4)))

  const headerTitle =
    tapStyle === 'capacitive_probe'
      ? '2D 工程剖视 · 50Ω 玻珠与电容盘探针'
      : tapStyle === 'inductive_loop'
        ? '2D 工程剖视 · 50Ω 玻珠与落地CNC感性耦合支架'
        : `2D 工程剖视 · 50Ω 玻珠与${
            tapConnectionStyle === 'integral_arm'
              ? useCreviceFreeShoulder
                ? '一体式无夹缝阶梯抽头肩台'
                : 'Z字型悬空抽头支架'
              : '镀银铜带/弯针'
          }`

  let statusColor = 'var(--t1)'
  let statusText = ''
  if (tapStyle === 'direct_tap') {
    if (tapConnectionStyle === 'integral_arm') {
      statusColor = wallGapRisk || pinShortRisk ? 'var(--wa)' : isAligned || useCreviceFreeShoulder ? 'var(--ok)' : 'var(--t1)'
      statusText = pinShortRisk
        ? `⚠ 搭焊不足 (${solderLapMm.toFixed(2)}mm)`
        : isAligned
          ? `✓ 水平直臂 · 搭焊 ${solderLapMm.toFixed(2)} mm`
          : useCreviceFreeShoulder
            ? `✓ 无夹缝一体肩台 · 消除 <0.40mm 盲缝 · 悬空 ${airClearMm.toFixed(2)} mm`
            : `Z字竖折 Δz = ${(portZ - tapZ >= 0 ? '+' : '') + (portZ - tapZ).toFixed(2)} mm · 悬空 ${airClearMm.toFixed(1)} mm`
    } else {
      statusColor = Math.abs(portZ - tapZ) <= 0.15 ? 'var(--ok)' : 'var(--t1)'
      statusText =
        Math.abs(portZ - tapZ) <= 0.15
          ? '✓ 水平直连搭焊'
          : `竖折 Δz = ${(portZ - tapZ >= 0 ? '+' : '') + (portZ - tapZ).toFixed(2)} mm`
    }
  } else if (tapStyle === 'capacitive_probe') {
    statusColor = hasProbeJog ? 'var(--t1)' : 'var(--ok)'
    statusText = hasProbeJog
      ? `探针间隙 g = ${probeGapEff.toFixed(2)} mm · 竖折 Δz = ${(portZ - tapZ >= 0 ? '+' : '') + (portZ - tapZ).toFixed(2)} mm`
      : `探针间隙 g = ${probeGapEff.toFixed(2)} mm · 水平直连`
  } else {
    statusColor = wallGapRisk || pinShortRiskLoop ? 'var(--wa)' : 'var(--ok)'
    statusText = pinShortRiskLoop
      ? `目标环面积 A = ${loopAreaMm2.toFixed(1)} mm² · 距壁 g_wall = ${xPadStart.toFixed(2)} mm (⚠搭焊${solderLapLoopMm.toFixed(2)}mm)`
      : `目标环面积 A = ${loopAreaMm2.toFixed(1)} mm² · 距壁 g_wall = ${xPadStart.toFixed(2)} mm`
  }

  const xPortCalloutEnd =
    tapStyle === 'capacitive_probe'
      ? hasProbeJog
        ? xProbeJog
        : xDiskLeft
      : tapStyle === 'inductive_loop'
        ? xPinTipLoop
        : xPinTip

  const clampY = (y: number) => Math.max(16, Math.min(H - 12, y))

  return (
    <div
      className="w-full h-full flex flex-col select-none"
      style={{ background: 'var(--s0)' }}
    >
      <div
        className="flex items-center justify-between gap-2 px-2.5 py-1 text-[10.5px] border-b"
        style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
      >
        <div className="flex items-center gap-2 min-w-0 flex-wrap">
          <span className="font-semibold" style={{ color: 'var(--t0)' }}>
            {headerTitle}
          </span>
          <span className="rf-tag cy">Z₀ = {metrics.z0.toFixed(1)} Ω</span>
          <span className="rf-tag">TE₁₁ {metrics.fcTe11Ghz.toFixed(1)} GHz</span>
          <span className="rf-tag">
            {postStyle === 't_shaped_sir'
              ? `T-SIR □${rodDiameterMm.toFixed(2)}×${topHatDiameterMm.toFixed(2)}`
              : `${isSquarePostSec ? '□' : 'Ø'}${rodDiameterMm.toFixed(2)}mm`}
          </span>
          {showWallClearanceTag && (
            <span className={`rf-tag ${wallGapRisk ? 'am' : 'em'}`}>
              距壁 g_wall={xPadStart.toFixed(2)}mm
            </span>
          )}
          {topDielEff && (
            <span className="rf-tag" style={{ borderColor: dielStrokeCol, color: dielStrokeCol }}>
              陶瓷环 εr={topDielEff.er.toFixed(1)} · t={topDielEff.thicknessMm.toFixed(2)} · 气隙 {topDielEff.residualAirGapMm.toFixed(2)}mm
            </span>
          )}
        </div>
        <span className="rf-mono text-[10px] shrink-0" style={{ color: statusColor }}>
          {statusText}
        </span>
      </div>

      <div className="flex-1 min-h-0 flex items-center justify-center p-1">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-full max-h-[340px]">
          <defs>
            <pattern
              id={wallHatchId}
              width="6"
              height="6"
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(45)"
            >
              <line
                x1="0"
                y1="0"
                x2="0"
                y2="6"
                stroke={mHColor.stroke}
                strokeOpacity={isLight ? '0.45' : '0.28'}
                strokeWidth="1.2"
              />
            </pattern>
            <pattern
              id={ceramicHatchId}
              width="5"
              height="5"
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(-45)"
            >
              <line
                x1="0"
                y1="0"
                x2="0"
                y2="5"
                stroke={dielStrokeCol}
                strokeOpacity={isLight ? '0.42' : '0.35'}
                strokeWidth="1"
              />
            </pattern>
            <linearGradient id={postGradId} x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor={mPColor.fill} stopOpacity={isLight ? '0.82' : '0.72'} />
              <stop offset="46%" stopColor={mPColor.fill} stopOpacity="1" />
              <stop offset="100%" stopColor={mPColor.stroke} stopOpacity={isLight ? '0.85' : '0.65'} />
            </linearGradient>
            <linearGradient id={housingBracketGradId} x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor={mHColor.fill} stopOpacity={isLight ? '0.8' : '0.68'} />
              <stop offset="50%" stopColor={mHColor.fill} stopOpacity="0.96" />
              <stop offset="100%" stopColor={mHColor.stroke} stopOpacity={isLight ? '0.82' : '0.62'} />
            </linearGradient>
          </defs>

          {/* Cavity interior */}
          <rect
            x={xWallInner}
            y={Yz(cavH)}
            width={cavW * 0.86 * k}
            height={cavH * k}
            fill="var(--s2)"
            stroke="var(--ln2)"
            strokeWidth="1"
          />

          {/* Outer Left Wall, Floor & Top Lid (hatched housing metal) */}
          <rect
            x={xWallOuter}
            y={Yz(cavH + lidT)}
            width={(wallT + cavW * 0.86) * k}
            height={lidT * k}
            fill={`url(#${wallHatchId})`}
            stroke={mHColor.stroke}
            strokeOpacity={isLight ? '0.82' : '0.55'}
            strokeWidth="1"
          />
          <rect
            x={xWallOuter}
            y={Yz(cavH)}
            width={wallT * k}
            height={(cavH + floorT) * k}
            fill={`url(#${wallHatchId})`}
            stroke={mHColor.stroke}
            strokeOpacity={isLight ? '0.88' : '0.65'}
            strokeWidth="1.1"
          />
          <rect
            x={xWallOuter}
            y={Yz(0)}
            width={(wallT + cavW * 0.86) * k}
            height={floorT * k}
            fill={`url(#${wallHatchId})`}
            stroke={mHColor.stroke}
            strokeOpacity={isLight ? '0.88' : '0.65'}
            strokeWidth="1.1"
          />

          {/* Glass-bead metal sleeve + glass dielectric inside outer wall */}
          <rect
            x={xWallOuter - 7}
            y={Yz(portZ + slvR * 1.15)}
            width={7}
            height={slvR * 2.3 * k}
            rx="1.5"
            fill="var(--ln3)"
            stroke="var(--t3)"
            strokeWidth="0.9"
          />
          <rect
            x={xWallOuter}
            y={Yz(portZ + slvR)}
            width={wallT * k}
            height={slvR * 2 * k}
            fill="var(--s1)"
            stroke="var(--ac)"
            strokeOpacity="0.65"
            strokeWidth="0.9"
          />
          <rect
            x={xWallOuter}
            y={Yz(portZ + dielR)}
            width={wallT * k}
            height={dielR * 2 * k}
            fill="var(--ac-s)"
            stroke="var(--ac)"
            strokeOpacity="0.7"
            strokeWidth="0.8"
          />

          {/* Resonator post (theme-aware metal gradient + hollow blind bore + Phase 1 top ceramic ring) */}
          <rect
            x={X(xPostLeft)}
            y={Yz(rodLengthMm - capH)}
            width={rodDiameterMm * k}
            height={(rodLengthMm - capH) * k}
            fill={`url(#${postGradId})`}
            stroke={mPColor.stroke}
            strokeWidth="1"
          />
          {isHollowSec && boreDiaSec > 0 && boreDepthSec > 0 && (
            <rect
              x={X(xPostCenter - boreDiaSec * 0.5)}
              y={Yz(rodLengthMm) + 0.5}
              width={boreDiaSec * k}
              height={boreDepthSec * k}
              fill="var(--s2)"
              stroke={mPColor.stroke}
              strokeDasharray="2.5 1.5"
              strokeWidth="0.9"
            />
          )}
          {capH > 0 && (
            <rect
              x={X(xPostCenter - capD * 0.5)}
              y={Yz(rodLengthMm)}
              width={capD * k}
              height={capH * k}
              rx={isSquarePostSec ? '0.4' : '1.2'}
              fill={`url(#${postGradId})`}
              stroke={mPColor.stroke}
              strokeWidth="1"
            />
          )}
          {/* Top-end localized ceramic ring/disk seated on circular straight resonator post (P0-05) */}
          {topDielEff && topDielEff.thicknessMm > 0 && (() => {
            const zTopDiel = rodLengthMm + topDielEff.thicknessMm
            const xRingL = xPostCenter - topDielEff.odMm * 0.5
            const xRingR = xPostCenter + topDielEff.odMm * 0.5
            const hasBore = topDielEff.idMm > 0.05 && topDielEff.idMm < topDielEff.odMm - 0.1
            const xBoreL = xPostCenter - topDielEff.idMm * 0.5
            const xBoreR = xPostCenter + topDielEff.idMm * 0.5
            const ringHpx = Math.max(2.4, topDielEff.thicknessMm * k)
            const yRingTop = Yz(zTopDiel)
            const yLidBot = Yz(cavH)
            return (
              <g>
                {hasBore ? (
                  <>
                    <rect
                      x={X(xRingL)}
                      y={yRingTop}
                      width={Math.max(1.5, (xBoreL - xRingL) * k)}
                      height={ringHpx}
                      fill={dielFillCol}
                      stroke={dielStrokeCol}
                      strokeWidth="1"
                    />
                    <rect
                      x={X(xRingL)}
                      y={yRingTop}
                      width={Math.max(1.5, (xBoreL - xRingL) * k)}
                      height={ringHpx}
                      fill={`url(#${ceramicHatchId})`}
                    />
                    <rect
                      x={X(xBoreR)}
                      y={yRingTop}
                      width={Math.max(1.5, (xRingR - xBoreR) * k)}
                      height={ringHpx}
                      fill={dielFillCol}
                      stroke={dielStrokeCol}
                      strokeWidth="1"
                    />
                    <rect
                      x={X(xBoreR)}
                      y={yRingTop}
                      width={Math.max(1.5, (xRingR - xBoreR) * k)}
                      height={ringHpx}
                      fill={`url(#${ceramicHatchId})`}
                    />
                    <line
                      x1={X(xBoreL)}
                      y1={yRingTop}
                      x2={X(xBoreR)}
                      y2={yRingTop}
                      stroke={dielStrokeCol}
                      strokeDasharray="2 1.5"
                      strokeOpacity="0.55"
                      strokeWidth="0.8"
                    />
                  </>
                ) : (
                  <>
                    <rect
                      x={X(xRingL)}
                      y={yRingTop}
                      width={Math.max(3, topDielEff.odMm * k)}
                      height={ringHpx}
                      rx="0.8"
                      fill={dielFillCol}
                      stroke={dielStrokeCol}
                      strokeWidth="1"
                    />
                    <rect
                      x={X(xRingL)}
                      y={yRingTop}
                      width={Math.max(3, topDielEff.odMm * k)}
                      height={ringHpx}
                      fill={`url(#${ceramicHatchId})`}
                    />
                  </>
                )}
                {/* Residual air-gap callout above ceramic top */}
                <line
                  x1={X(xRingR) + 5}
                  y1={yLidBot}
                  x2={X(xRingR) + 5}
                  y2={yRingTop}
                  stroke={dielStrokeCol}
                  strokeWidth="1.1"
                  strokeDasharray="2.5 1.5"
                />
                <line
                  x1={X(xRingR) + 1}
                  y1={yRingTop}
                  x2={X(xRingR) + 9}
                  y2={yRingTop}
                  stroke={dielStrokeCol}
                  strokeWidth="0.9"
                />
                <text
                  x={Math.min(W - 8, X(xRingR) + 12)}
                  y={clampY(0.5 * (yLidBot + yRingTop) + 3)}
                  textAnchor="start"
                  style={{
                    fill: dielStrokeCol,
                    fontSize: 9.2,
                    fontWeight: 600,
                    fontFamily: 'var(--mono)',
                  }}
                >
                  气隙 {topDielEff.residualAirGapMm.toFixed(2)}mm
                </text>
              </g>
            )
          })()}

          {/* Feed Structure */}
          {tapStyle === 'direct_tap' && tapConnectionStyle === 'integral_arm' ? (
            <g>
              {isAligned ? (
                /* Coplanar straight horizontal tap bracket growing out of resonator post (air gap underneath!) */
                <rect
                  x={X(xPadStart)}
                  y={Yz(zShelfTop)}
                  width={(xPostLeft - xPadStart + 0.15) * k}
                  height={armT * k}
                  rx="1"
                  fill={`url(#${postGradId})`}
                  stroke={mPColor.stroke}
                  strokeWidth="1"
                />
              ) : useCreviceFreeShoulder ? (
                /* Crevice-free monolithic solid tap shoulder merging cleanly under T-SIR / SIR head */
                <g>
                  {Math.min(zRootBot, zShelfBot) < rodLengthMm - capH && (
                    <rect
                      x={X(xCapLeft)}
                      y={Yz(rodLengthMm - capH)}
                      width={Math.max(0.05, xPostLeft - xCapLeft + 0.08) * k}
                      height={Math.max(0.08, rodLengthMm - capH - Math.min(zRootBot, zShelfBot)) * k}
                      fill={`url(#${postGradId})`}
                      stroke={mPColor.stroke}
                      strokeWidth="0.95"
                    />
                  )}
                  <rect
                    x={X(xPadStart)}
                    y={Yz(zShelfTop)}
                    width={Math.max(0.1, xCapLeft - xPadStart + 0.08) * k}
                    height={Math.max(armT, zShelfTop - Math.min(zRootBot, zShelfBot)) * k}
                    rx="1"
                    fill={`url(#${postGradId})`}
                    stroke={mPColor.stroke}
                    strokeWidth="0.95"
                  />
                </g>
              ) : (
                /* Z-shaped rigid bracket growing out of resonator post at tapZ -> vertical step -> horizontal shelf at portZ - pinR */
                <g>
                  {/* 1. Root arm emerging horizontally from resonator post at tap_z */}
                  <rect
                    x={X(xBend0)}
                    y={Yz(zRootTop)}
                    width={Math.max(0.1, xPostLeft - xBend0 + 0.15) * k}
                    height={armT * k}
                    fill={`url(#${postGradId})`}
                    stroke={mPColor.stroke}
                    strokeWidth="0.95"
                  />
                  {/* 2. Vertical rigid riser between tap_z and port_z - pinR (clean air gap to post!) */}
                  <rect
                    x={X(xBend0)}
                    y={Yz(Math.max(zRootTop, zShelfTop))}
                    width={riserT * k}
                    height={Math.max(armT, Math.max(zRootTop, zShelfTop) - Math.min(zRootBot, zShelfBot)) * k}
                    fill={`url(#${postGradId})`}
                    stroke={mPColor.stroke}
                    strokeWidth="0.95"
                  />
                  {/* 3. Horizontal landing pad directly under straight glass-bead pin */}
                  <rect
                    x={X(xPadStart)}
                    y={Yz(zShelfTop)}
                    width={Math.max(0.1, xBend1 - xPadStart) * k}
                    height={armT * k}
                    rx="1"
                    fill={`url(#${postGradId})`}
                    stroke={mPColor.stroke}
                    strokeWidth="0.95"
                  />
                </g>
              )}

              {/* Straight glass-bead center pin resting cleanly on top of Z-bracket landing shelf */}
              <rect
                x={xWallOuter - 12}
                y={Yz(portZ + pinR)}
                width={12 + (wallT + xPinTip) * k}
                height={Math.max(3.2, pinR * 2 * k)}
                rx="1"
                fill={pinFillCol}
                stroke={pinStrokeCol}
                strokeWidth="0.7"
              />
              {/* Emerald solder fillet joint (only when pin overlaps bracket shelf) */}
              {solderLapMm >= 0.15 && (
                <ellipse
                  cx={X(xPadStart + solderLapMm * 0.52)}
                  cy={Yz(zShelfTop)}
                  rx={Math.max(4.0, Math.min(solderLapMm * 0.52 * k, pinR * 2.2 * k))}
                  ry={Math.max(2.6, pinR * 1.1 * k)}
                  fill={solderFillCol}
                  fillOpacity="0.92"
                />
              )}
              {/* Explicit horizontal anti-short clearance callout g_wall between cavity wall (x=0) and Z-bracket outer edge */}
              <g>
                <line
                  x1={xWallInner}
                  y1={Yz(zShelfBot) + 9}
                  x2={X(xPadStart)}
                  y2={Yz(zShelfBot) + 9}
                  stroke={wallGapRisk ? 'var(--er)' : 'var(--ok)'}
                  strokeWidth="1.25"
                />
                <line
                  x1={X(xPadStart)}
                  y1={Yz(zShelfBot)}
                  x2={X(xPadStart)}
                  y2={Yz(zShelfBot) + 14}
                  stroke={wallGapRisk ? 'var(--er)' : 'var(--ok)'}
                  strokeDasharray="2 2"
                  strokeWidth="0.9"
                />
                <text
                  x={X(xPadStart * 0.5) + 4}
                  y={clampY(Yz(zShelfBot) + 21)}
                  textAnchor="start"
                  style={{
                    fill: wallGapRisk ? 'var(--er-tx)' : 'var(--ok-tx)',
                    fontSize: 9.5,
                    fontWeight: 600,
                    fontFamily: 'var(--mono)',
                  }}
                >
                  距壁 {xPadStart.toFixed(2)}mm{wallGapRisk ? ' (偏小)' : ''}
                </text>
              </g>
              {/* Suspension air-gap dimension arrow under Z-bracket */}
              {airClearMm > 0.6 && (
                <g>
                  <line
                    x1={X((xPadStart + xPostLeft) * 0.5)}
                    y1={Yz(0)}
                    x2={X((xPadStart + xPostLeft) * 0.5)}
                    y2={Yz(Math.min(zRootBot, zShelfBot))}
                    stroke="var(--t3)"
                    strokeDasharray="3 2"
                    strokeWidth="0.9"
                  />
                  <text
                    x={X((xPadStart + xPostLeft) * 0.5)}
                    y={Yz(airClearMm * 0.45)}
                    textAnchor="middle"
                    style={{ fill: 'var(--t2)', fontSize: 9.5, fontFamily: 'var(--mono)' }}
                  >
                    悬空 {airClearMm.toFixed(1)}mm
                  </text>
                </g>
              )}
            </g>
          ) : tapStyle === 'direct_tap' ? (
            /* Traditional bent pin / silver strap */
            <g>
              <rect
                x={xWallOuter - 12}
                y={Yz(portZ + pinR)}
                width={12 + (wallT + Math.max(1.2, pinProtrusionMm)) * k}
                height={Math.max(3.2, pinR * 2 * k)}
                fill={pinFillCol}
              />
              <path
                d={`M ${X(Math.max(1.2, pinProtrusionMm))} ${Yz(portZ)} L ${X(xBend)} ${Yz(portZ)} L ${X(xBend)} ${Yz(tapZ)} L ${X(xPostLeft)} ${Yz(tapZ)}`}
                fill="none"
                stroke={pinStrokeCol}
                strokeWidth={Math.max(2.6, pinR * 1.6 * k)}
                strokeLinejoin="round"
              />
            </g>
          ) : tapStyle === 'capacitive_probe' ? (
            /* Capacitive Probe Disk: exact coplanar straight stem OR 3-segment vertical jog at xProbeJog */
            <g>
              {/* Translucent amber E-field coupling zone across probeGapEff */}
              <rect
                x={X(xDiskFace)}
                y={Yz(tapZ + rDisk * 0.92)}
                width={Math.max(1.2, probeGapEff * k)}
                height={rDisk * 1.84 * k}
                fill={isLight ? 'rgba(180, 83, 9, 0.14)' : 'var(--wa-s)'}
              />

              {!hasProbeJog ? (
                /* Coplanar straight horizontal pin from glass bead directly into capacitive disk at z = tapZ */
                <rect
                  x={xWallOuter - 12}
                  y={Yz(tapZ + pinR)}
                  width={12 + (wallT + xDiskLeft + 0.1) * k}
                  height={Math.max(3.2, pinR * 2 * k)}
                  rx="1"
                  fill={pinFillCol}
                  stroke={pinStrokeCol}
                  strokeWidth="0.7"
                />
              ) : (
                /* 3-segment vertical jog: 1) outer horizontal stub at portZ -> 2) vertical riser at xProbeJog -> 3) inner horizontal arm to disk at tapZ */
                <g>
                  <rect
                    x={xWallOuter - 12}
                    y={Yz(portZ + pinR)}
                    width={12 + (wallT + xProbeJog + rProbeStem * 0.5) * k}
                    height={Math.max(3.2, pinR * 2 * k)}
                    rx="1"
                    fill={pinFillCol}
                    stroke={pinStrokeCol}
                    strokeWidth="0.7"
                  />
                  <line
                    x1={X(xProbeJog)}
                    y1={Yz(portZ)}
                    x2={X(xProbeJog)}
                    y2={Yz(tapZ)}
                    stroke={pinFillCol}
                    strokeWidth={Math.max(3.0, rProbeStem * 2 * k)}
                    strokeLinecap="round"
                  />
                  <line
                    x1={X(xProbeJog)}
                    y1={Yz(tapZ)}
                    x2={X(xDiskLeft + 0.1)}
                    y2={Yz(tapZ)}
                    stroke={pinFillCol}
                    strokeWidth={Math.max(3.0, rProbeStem * 1.9 * k)}
                    strokeLinecap="round"
                  />
                  <circle
                    cx={X(xProbeJog)}
                    cy={Yz(portZ)}
                    r={Math.max(2.2, rProbeStem * 1.15 * k)}
                    fill={diskFillCol}
                  />
                  <circle
                    cx={X(xProbeJog)}
                    cy={Yz(tapZ)}
                    r={Math.max(2.2, rProbeStem * 1.15 * k)}
                    fill={diskFillCol}
                  />
                </g>
              )}

              {/* Capacitive Coupling Disk with right face strictly at x = xPostLeft - probeGapMm */}
              <rect
                x={X(xDiskLeft)}
                y={Yz(tapZ + rDisk)}
                width={Math.max(2.8, tDisk * k)}
                height={Math.max(8, rDisk * 2 * k)}
                rx="1.2"
                fill={diskFillCol}
                stroke={diskStrokeCol}
                strokeWidth="0.85"
              />

              {/* Explicit amber gap dimension callout g = X.XXmm between capacitive disk and resonator post */}
              <g>
                <line
                  x1={X(xDiskFace)}
                  y1={Yz(tapZ - rDisk)}
                  x2={X(xDiskFace)}
                  y2={Yz(tapZ - rDisk) + 12}
                  stroke={pinStrokeCol}
                  strokeDasharray="2 2"
                  strokeWidth="0.9"
                />
                <line
                  x1={X(xProbeTarget)}
                  y1={Yz(tapZ - rDisk)}
                  x2={X(xProbeTarget)}
                  y2={Yz(tapZ - rDisk) + 12}
                  stroke={pinStrokeCol}
                  strokeDasharray="2 2"
                  strokeWidth="0.9"
                />
                <line
                  x1={X(xDiskFace)}
                  y1={Yz(tapZ - rDisk) + 8}
                  x2={X(xProbeTarget)}
                  y2={Yz(tapZ - rDisk) + 8}
                  stroke={pinStrokeCol}
                  strokeWidth="1.35"
                />
                <text
                  x={X((xDiskFace + xProbeTarget) * 0.5)}
                  y={clampY(Yz(tapZ - rDisk) + 21)}
                  textAnchor="middle"
                  style={{
                    fill: 'var(--wa-tx)',
                    fontSize: 9.5,
                    fontWeight: 600,
                    fontFamily: 'var(--mono)',
                  }}
                >
                  g = {probeGapEff.toFixed(2)}mm
                </text>
              </g>
            </g>
          ) : (
            /* Inductive loop: Floor-Grounded CNC Loop Bracket + Soldered Straight Unbent Glass-Bead Pin (ZERO wire bends!) */
            <g>
              {/* Translucent cyan shaded magnetic H-field flux area enclosed by loop [0, xLoopPost] x [0, portZ] */}
              <rect
                x={xWallInner}
                y={Yz(portZ)}
                width={xLoopPost * k}
                height={portZ * k}
                fill="var(--ac-s)"
                stroke="var(--ac)"
                strokeOpacity="0.55"
                strokeDasharray="3 2"
                strokeWidth="0.9"
              />
              {xLoopPost * k > 26 && portZ * k > 26 && (
                <text
                  x={X(Math.max(0.4, (xLoopPost - armT) * 0.46))}
                  y={Yz(portZ * 0.42)}
                  textAnchor="middle"
                  style={{
                    fill: 'var(--ac-tx)',
                    fontSize: 9.5,
                    fontWeight: 600,
                    fontFamily: 'var(--mono)',
                  }}
                >
                  ⊗ H-flux
                </text>
              )}

              {/* Monolithic Floor-Grounded CNC Loop L-Bracket rising from cavity floor z=0 to zShelfTop = portZ - pinR */}
              <path
                d={`M ${X(xLoopPost - armT)} ${Yz(0)} L ${X(xLoopPost)} ${Yz(0)} L ${X(xLoopPost)} ${Yz(zShelfTop)} L ${X(xPadStart)} ${Yz(zShelfTop)} L ${X(xPadStart)} ${Yz(zShelfBot)} L ${X(xLoopPost - armT)} ${Yz(zShelfBot)} Z`}
                fill={`url(#${housingBracketGradId})`}
                stroke={mHColor.stroke}
                strokeWidth="1.05"
                strokeLinejoin="round"
              />

              {/* Straight unbent 50-ohm glass-bead center pin resting directly on top of CNC bracket shelf */}
              <rect
                x={xWallOuter - 12}
                y={Yz(portZ + pinR)}
                width={12 + (wallT + xPinTipLoop) * k}
                height={Math.max(3.2, pinR * 2 * k)}
                rx="1"
                fill={pinFillCol}
                stroke={pinStrokeCol}
                strokeWidth="0.7"
              />

              {/* Emerald solder fillet joint on top of CNC loop landing shelf */}
              {solderLapLoopMm >= 0.15 && (
                <ellipse
                  cx={X(xPadStart + solderLapLoopMm * 0.52)}
                  cy={Yz(zShelfTop)}
                  rx={Math.max(4.0, Math.min(solderLapLoopMm * 0.52 * k, pinR * 2.2 * k))}
                  ry={Math.max(2.6, pinR * 1.1 * k)}
                  fill={solderFillCol}
                  fillOpacity="0.92"
                />
              )}

              {/* Explicit anti-short clearance callout g_wall between cavity wall (x=0) and CNC bracket shelf */}
              <g>
                <line
                  x1={xWallInner}
                  y1={Yz(zShelfBot) + 8}
                  x2={X(xPadStart)}
                  y2={Yz(zShelfBot) + 8}
                  stroke={wallGapRisk ? 'var(--er)' : 'var(--ok)'}
                  strokeWidth="1.25"
                />
                <line
                  x1={X(xPadStart)}
                  y1={Yz(zShelfBot)}
                  x2={X(xPadStart)}
                  y2={Yz(zShelfBot) + 13}
                  stroke={wallGapRisk ? 'var(--er)' : 'var(--ok)'}
                  strokeDasharray="2 2"
                  strokeWidth="0.9"
                />
                <text
                  x={X(xPadStart * 0.35)}
                  y={clampY(Yz(zShelfBot) + 20)}
                  textAnchor="start"
                  style={{
                    fill: wallGapRisk ? 'var(--er-tx)' : 'var(--ok-tx)',
                    fontSize: 9.2,
                    fontWeight: 600,
                    fontFamily: 'var(--mono)',
                  }}
                >
                  距壁 g_wall={xPadStart.toFixed(2)}
                </text>
              </g>

              {/* Explicit loop radial width callout d_loop across [0, xLoopPost] */}
              <g>
                <line
                  x1={xWallInner}
                  y1={Yz(portZ) - 9}
                  x2={X(xLoopPost)}
                  y2={Yz(portZ) - 9}
                  stroke="var(--ac)"
                  strokeWidth="1.2"
                />
                <line
                  x1={X(xLoopPost)}
                  y1={Yz(zShelfTop)}
                  x2={X(xLoopPost)}
                  y2={Yz(portZ) - 13}
                  stroke="var(--ac)"
                  strokeDasharray="2 2"
                  strokeWidth="0.9"
                />
                <text
                  x={X(xLoopPost * 0.5)}
                  y={clampY(Yz(portZ) - 13)}
                  textAnchor="middle"
                  style={{
                    fill: 'var(--ac-tx)',
                    fontSize: 9.5,
                    fontWeight: 600,
                    fontFamily: 'var(--mono)',
                  }}
                >
                  环宽 d_loop={xLoopPost.toFixed(2)}mm
                </text>
              </g>
            </g>
          )}

          {/* Callouts strictly clamped inside [14, W-14] and [16, H-12] */}
          <line
            x1={xWallOuter - 20}
            y1={Yz(portZ)}
            x2={X(xPortCalloutEnd)}
            y2={Yz(portZ)}
            stroke="var(--ac)"
            strokeOpacity="0.65"
            strokeDasharray="3 2"
            strokeWidth="0.9"
          />
          <text
            x={Math.max(12, xWallOuter - 24)}
            y={clampY(Yz(portZ) + 3)}
            textAnchor="end"
            style={{ fill: 'var(--ac-tx)', fontSize: 10.5, fontWeight: 600, fontFamily: 'var(--mono)' }}
          >
            port_z = {portZ.toFixed(2)}
          </text>
          <text
            x={Math.max(12, xWallOuter - 24)}
            y={clampY(Yz(portZ + slvR) - 6)}
            textAnchor="end"
            style={{ fill: 'var(--t2)', fontSize: 9.5, fontFamily: 'var(--mono)' }}
          >
            Ø{pinDiameterMm.toFixed(2)} / Ø{dielDiameterMm.toFixed(2)} mm
          </text>

          {tapStyle !== 'inductive_loop' && (
            <>
              <line
                x1={X(xPostLeft)}
                y1={Yz(tapZ)}
                x2={X(xPostCenter + cavW * 0.34)}
                y2={Yz(tapZ)}
                stroke="var(--ok)"
                strokeOpacity="0.65"
                strokeDasharray="3 2"
                strokeWidth="0.9"
              />
              <text
                x={Math.min(W - 10, X(xPostCenter + cavW * 0.35) + 4)}
                y={clampY(Yz(tapZ) + 3)}
                textAnchor="start"
                style={{ fill: 'var(--ok-tx)', fontSize: 10.5, fontWeight: 600, fontFamily: 'var(--mono)' }}
              >
                tap_z = {tapZ.toFixed(2)}
              </text>
            </>
          )}
          <text
            x={X(xPostCenter)}
            y={clampY(Yz(topDielEff ? cavH + lidT : rodLengthMm) - (topDielEff ? 5 : 8))}
            textAnchor="middle"
            style={{ fill: 'var(--t1)', fontSize: 9.5, fontWeight: 600, fontFamily: 'var(--mono)' }}
          >
            L={rodLengthMm.toFixed(1)} · H={cavH.toFixed(1)} mm
          </text>
        </svg>
      </div>
    </div>
  )
}
