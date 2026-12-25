import type {
  CavityDesignConfig,
  ResonatorPostStyle,
  ScrewMetalMaterial,
} from '../store/useFilterStore'
import {
  FEEDTHROUGH_PRESETS,
  recommendMetricScrewByFreq,
  recommendWallThicknesses,
} from '../components/em/emTypes'

export interface NumericRec {
  value: number
  min: number
  max: number
  hint: string
}

export interface CavityDimensionRecommendations {
  f0Mhz: number
  lambda0Mm: number
  quarterWaveMm: number
  cavityWidthMm: NumericRec
  cavityHeightMm: NumericRec
  rodDiameterMm: NumericRec
  rodLengthMm: NumericRec
  topHatDiameterMm: NumericRec
  topHatThicknessMm: NumericRec
  hollowBoreDiameterMm: NumericRec
  hollowBoreDepthMm: NumericRec
  tuningScrew: { d: number; label: string }
  irisScrew: { d: number; label: string }
  screwMaterial: { id: ScrewMetalMaterial; label: string; reason: string }
  walls: {
    wallThicknessMm: number
    coverThicknessMm: number
    sideWallThicknessMm: number
    portWallThicknessMm: number
  }
  /** Machinable Z-tap integral bracket proportions scaled to (b, H, a, L) */
  zBracket: {
    tapConnectionStyle: 'integral_arm'
    tapArmThicknessMm: number
    tapArmWidthMm: number
    tapWallClearanceMm: number
    feedthroughPinProtrusionMm: number
    tapHeightMm: number
    portHeightMm: number
  }
  /** Current b/a ratio vs optimal max-Qu ratio (~3.3-3.6). */
  currentBaRatio: number
  baStatus: 'optimal' | 'narrow' | 'wide'
}

function roundStep(val: number, digits = 2): number {
  const factor = 10 ** digits
  return Math.round(val * factor) / factor
}

function isLoadedStyle(style: ResonatorPostStyle): boolean {
  return style === 'top_hat_disk' || style === 'stepped_sir' || style === 't_shaped_sir'
}

/**
 * Compute physics-based engineering recommendations for coaxial cavity dimensions,
 * resonator post proportions, metric screws, and per-face wall thicknesses at f0.
 */
export function computeCavityRecommendations(
  centerFreqMhz: number,
  cfg: Pick<
    CavityDesignConfig,
    | 'cavityWidthMm'
    | 'cavityHeightMm'
    | 'rodDiameterMm'
    | 'rodLengthMm'
    | 'postStyle'
    | 'feedthroughPreset'
    | 'feedthroughSleeveDiameterMm'
    | 'tuningScrewDepthMm'
    | 'tuningScrewDiameterMm'
  >,
  wallOptions?: {
    splitPlane?: 'ZX' | 'XY'
    hasActiveTuningScrews?: boolean
  },
): CavityDimensionRecommendations {
  const f0 = Number.isFinite(centerFreqMhz) && centerFreqMhz > 0 ? centerFreqMhz : 2400
  const lambda0 = 299792.458 / f0
  const quarterWave = 0.25 * lambda0
  const loaded = isLoadedStyle(cfg.postStyle)
  const digits = f0 >= 15000 ? 2 : 1

  // 1. Cavity width b: high-Qu combline avoids waveguide TE10 cutoff (b < 0.35*lambda0)
  //    while keeping adequate volume (b >= 0.16*lambda0); golden target ~0.22*lambda0.
  const bMin = roundStep(Math.max(1.2, 0.16 * lambda0), digits)
  const bMax = roundStep(Math.min(180, 0.30 * lambda0), digits)
  const bRec = roundStep(Math.min(bMax, Math.max(bMin, 0.22 * lambda0)), digits)

  // 2. Cavity height H: straight/hollow combline ~0.24..0.34*lambda0;
  //    capacitively loaded SIR/T-SIR/top-hat shortens cavity to ~0.18..0.28*lambda0.
  const hMin = roundStep(Math.max(1.0, (loaded ? 0.18 : 0.24) * lambda0), digits)
  const hMax = roundStep(Math.min(260, (loaded ? 0.28 : 0.34) * lambda0), digits)
  const hRec = roundStep(
    Math.min(hMax, Math.max(hMin, (loaded ? 0.23 : 0.28) * lambda0)),
    digits,
  )

  // 3. Resonator rod diameter a: max-Qu coaxial ratio b/a ≈ 3.59 (practical 2.6..3.8, target ~3.3).
  //    Compute relative to user's CURRENT cavity width b so field hint stays immediately actionable.
  const bCur = Number.isFinite(cfg.cavityWidthMm) && cfg.cavityWidthMm > 0 ? cfg.cavityWidthMm : bRec
  const hCur = Number.isFinite(cfg.cavityHeightMm) && cfg.cavityHeightMm > 0 ? cfg.cavityHeightMm : hRec
  const aMin = roundStep(Math.max(0.3, bCur / 3.8), 2)
  const aMax = roundStep(Math.max(aMin + 0.1, bCur / 2.5), 2)
  const aRec = roundStep(Math.min(aMax, Math.max(aMin, bCur / 3.3)), 2)

  // 4. Resonator rod length L: ~0.58..0.72 * lambda0/4 for loaded SIR/T-SIR, ~0.72..0.86 for straight rod,
  //    clamped safely below current cavity height H (leaving tuning gap).
  const maxSafeL = Math.max(0.4, hCur - (hCur < 5 ? 0.45 : 2.0))
  const lRatioLo = loaded ? 0.50 : 0.68
  const lRatioHi = loaded ? 0.68 : 0.86
  const lMin = roundStep(Math.min(maxSafeL * 0.85, Math.max(0.3, lRatioLo * quarterWave)), 2)
  const lMax = roundStep(Math.min(maxSafeL, Math.max(lMin + 0.1, lRatioHi * quarterWave)), 2)
  const lRec = roundStep(
    Math.min(lMax, Math.max(lMin, (loaded ? 0.58 : 0.78) * quarterWave)),
    2,
  )

  // 5. Top-hat / SIR / T-SIR head dimensions relative to current a, b, L
  const aCur = Number.isFinite(cfg.rodDiameterMm) && cfg.rodDiameterMm > 0 ? cfg.rodDiameterMm : aRec
  const lCur = Number.isFinite(cfg.rodLengthMm) && cfg.rodLengthMm > 0 ? cfg.rodLengthMm : lRec
  const headMin = roundStep(aCur + (bCur < 5 ? 0.15 : 0.6), 2)
  const headMax = roundStep(Math.max(headMin + 0.1, 0.70 * bCur), 2)
  const headRec = roundStep(Math.min(headMax, Math.max(headMin, 1.45 * aCur)), 2)

  const isTopHat = cfg.postStyle === 'top_hat_disk'
  const thMin = roundStep(Math.max(lCur < 2.5 ? 0.15 : 0.6, (isTopHat ? 0.12 : 0.25) * lCur), 2)
  const thMax = roundStep(
    Math.max(thMin + 0.1, (isTopHat ? 0.28 : 0.45) * lCur),
    2,
  )
  const thRec = roundStep(
    Math.min(thMax, Math.max(thMin, (isTopHat ? 0.20 : 0.35) * lCur)),
    2,
  )

  // 6. Hollow post bore diameter & depth
  const boreDMin = roundStep(Math.max(bCur < 5 ? 0.2 : 1.5, 0.50 * aCur), 2)
  const boreDMax = roundStep(Math.max(boreDMin + 0.1, aCur - (bCur < 5 ? 0.2 : 0.8)), 2)
  const boreDRec = roundStep(Math.min(boreDMax, Math.max(boreDMin, 0.62 * aCur)), 2)

  const boreHMin = roundStep(Math.max(lCur < 2.5 ? 0.2 : 1.0, 0.50 * lCur), 2)
  const boreHMax = roundStep(Math.max(boreHMin + 0.1, lCur - (lCur < 2.5 ? 0.25 : 1.5)), 2)
  const boreHRec = roundStep(Math.min(boreHMax, Math.max(boreHMin, 0.65 * lCur)), 2)

  // 7. Metric tuning & coupling screws
  const tuningScrew = recommendMetricScrewByFreq(f0, bCur, aCur)
  const irisScrew = recommendMetricScrewByFreq(f0, bCur * 0.85, aCur)

  // 8. Screw material recommendation
  const screwMaterial: CavityDimensionRecommendations['screwMaterial'] =
    f0 >= 6000
      ? { id: 'invar_silver', label: '殷钢镀银 (Invar36)', reason: '高频/窄带低热漂移推荐' }
      : { id: 'silver', label: '镀银黄铜', reason: '低损高性价比常规首选' }

  // 9. Per-face wall thicknesses (consistent with recommendWallThicknesses)
  const walls = recommendWallThicknesses(
    bCur,
    cfg.feedthroughPreset,
    cfg.feedthroughSleeveDiameterMm,
    {
      splitPlane: wallOptions?.splitPlane ?? 'ZX',
      tuningScrewDiameterMm: cfg.tuningScrewDiameterMm || tuningScrew.d,
      hasActiveTuningScrews: wallOptions?.hasActiveTuningScrews ?? true,
    },
  )

  // 10. Machinable Z-tap integral bracket proportions (prevents arm-to-post fusing across X/Ku/mmWave)
  const isMmWaveCur = bCur < 5.0 || hCur < 5.0
  const radialAvail = Math.max(0.4, 0.5 * (bCur - aCur))
  const presetInfo = FEEDTHROUGH_PRESETS.find((p) => p.id === cfg.feedthroughPreset)
  const dielD = presetInfo?.dDiel ?? (isMmWaveCur ? 0.99 : 2.05)
  const pinD = presetInfo?.dPin ?? (isMmWaveCur ? 0.30 : 0.38)
  const dielR = 0.5 * dielD
  const pinR = 0.5 * pinD

  const gWallRec =
    radialAvail >= 0.85
      ? roundStep(Math.min(1.20, Math.max(0.50, 0.35 * radialAvail)), 2)
      : roundStep(Math.min(0.48, Math.max(0.28, 0.36 * radialAvail)), 2)
  const zSpan = Math.max(isMmWaveCur ? 0.25 : 0.65, radialAvail - gWallRec)
  const tArmRec = isMmWaveCur
    ? roundStep(Math.min(0.45, Math.max(0.18, Math.min(0.32 * zSpan, 0.16 * lCur))), 2)
    : roundStep(Math.min(1.80, Math.max(0.45, Math.min(0.28 * zSpan, 0.14 * lCur))), 2)
  const wArmRec = isMmWaveCur
    ? roundStep(Math.min(0.75, Math.max(0.28, 0.45 * aCur)), 2)
    : roundStep(Math.min(2.20, Math.max(0.65, 0.45 * aCur)), 2)
  const pinMin = gWallRec + (isMmWaveCur ? 0.16 : 0.40)
  const pinMax = Math.max(pinMin, radialAvail - (isMmWaveCur ? 0.18 : 0.55))
  const pinInRec = roundStep(
    Math.min(
      pinMax,
      Math.max(pinMin, gWallRec + Math.min(isMmWaveCur ? 0.28 : 0.65, 0.42 * zSpan)),
    ),
    2,
  )
  const tapFloorMargin = 0.5 * tArmRec + (isMmWaveCur ? 0.15 : 0.45)
  const tapTopMax = Math.max(tapFloorMargin, lCur - tapFloorMargin)
  let tapHRec = roundStep(Math.min(tapTopMax, Math.max(tapFloorMargin, 0.28 * lCur)), 2)
  const isBeadOnly =
    cfg.feedthroughPreset === 'conn_185_ptfe_030' || cfg.feedthroughPreset === 'bead_020_mmwave'
  const portEdgeMargin = dielR + (isMmWaveCur ? 0.22 : 0.55)
  const portMin = Math.min(0.5 * hCur, portEdgeMargin)
  const rawPortMax = Math.max(portMin, hCur - portEdgeMargin)
  // Honor coaxialDfmLint top_port_clash (4.5 mm SMA flange top clearance) whenever physically feasible
  const lintTopClearMax = !isBeadOnly && !isMmWaveCur ? hCur - 4.55 : rawPortMax
  const portMax =
    lintTopClearMax >= portMin ? Math.min(rawPortMax, lintTopClearMax) : rawPortMax
  let portHRec = roundStep(Math.min(portMax, Math.max(portMin, 0.5 * hCur)), 2)
  // Keep vertical clearance between root tap arm and landing shelf when non-coplanar
  const minZSep = 1.35 * tArmRec + pinR + (isMmWaveCur ? 0.15 : 0.35)
  if (Math.abs(portHRec - tapHRec) > 0.08 && Math.abs(portHRec - tapHRec) < minZSep) {
    const lifted = roundStep(tapHRec + minZSep, 2)
    if (lifted <= portMax) {
      portHRec = lifted
    } else {
      const loweredTap = roundStep(portHRec - minZSep, 2)
      if (loweredTap >= tapFloorMargin) {
        tapHRec = loweredTap
      }
    }
  }

  const zBracket: CavityDimensionRecommendations['zBracket'] = {
    tapConnectionStyle: 'integral_arm',
    tapArmThicknessMm: tArmRec,
    tapArmWidthMm: wArmRec,
    tapWallClearanceMm: gWallRec,
    feedthroughPinProtrusionMm: pinInRec,
    tapHeightMm: tapHRec,
    portHeightMm: portHRec,
  }

  const currentBaRatio = aCur > 1e-6 ? roundStep(bCur / aCur, 2) : 3.3
  const baStatus: 'optimal' | 'narrow' | 'wide' =
    currentBaRatio < 2.2 ? 'narrow' : currentBaRatio > 4.4 ? 'wide' : 'optimal'

  return {
    f0Mhz: f0,
    lambda0Mm: roundStep(lambda0, 2),
    quarterWaveMm: roundStep(quarterWave, 2),
    cavityWidthMm: {
      value: bRec,
      min: bMin,
      max: bMax,
      hint: `λ₀=${lambda0.toFixed(1)}mm，防高次模且兼顾高 Qu 的黄金腔宽区间 ${bMin}~${bMax} mm（典型 ${bRec} mm）`,
    },
    cavityHeightMm: {
      value: hRec,
      min: hMin,
      max: hMax,
      hint: `${loaded ? '电容/SIR 加载腔' : '常规 1/4 波长梳状腔'}建议高度 ${hMin}~${hMax} mm（典型 ${hRec} mm，含顶部调谐余量）`,
    },
    rodDiameterMm: {
      value: aRec,
      min: aMin,
      max: aMax,
      hint: `最大 Qu 黄金比例 b/a ≈ 3.3~3.6；按当前腔宽 ${bCur}mm 建议柱径 ${aMin}~${aMax} mm（典型 ${aRec} mm）`,
    },
    rodLengthMm: {
      value: lRec,
      min: lMin,
      max: lMax,
      hint: `λ₀/4=${quarterWave.toFixed(1)}mm，建议初值 ${lMin}~${lMax} mm（可直接点下方「自动求杆长对准」精确求解）`,
    },
    topHatDiameterMm: {
      value: headRec,
      min: headMin,
      max: headMax,
      hint: `建议 1.35~1.65×柱径且 ≤ 0.70×腔宽（当前建议 ${headRec} mm，区间 ${headMin}~${headMax} mm）`,
    },
    topHatThicknessMm: {
      value: thRec,
      min: thMin,
      max: thMax,
      hint: `${isTopHat ? '顶帽厚度建议 0.15~0.25×L' : '阶梯上段高建议 0.28~0.42×L'}（当前建议 ${thRec} mm）`,
    },
    hollowBoreDiameterMm: {
      value: boreDRec,
      min: boreDMin,
      max: boreDMax,
      hint: `建议 0.55~0.68×柱径，保留足够杆壁厚度（当前建议 ${boreDRec} mm）`,
    },
    hollowBoreDepthMm: {
      value: boreHRec,
      min: boreHMin,
      max: boreHMax,
      hint: `建议 0.55~0.75×柱长，保留底部实心根部（当前建议 ${boreHRec} mm）`,
    },
    tuningScrew,
    irisScrew,
    screwMaterial,
    walls,
    zBracket,
    currentBaRatio,
    baStatus,
  }
}

/**
 * Build a complete one-click CavityDesignConfig patch applying recommended values for the active f0 & postStyle.
 */
export function buildFullRecommendedCavityPatch(
  centerFreqMhz: number,
  cfg: Pick<
    CavityDesignConfig,
    | 'cavityWidthMm'
    | 'cavityHeightMm'
    | 'rodDiameterMm'
    | 'rodLengthMm'
    | 'postStyle'
    | 'feedthroughPreset'
    | 'feedthroughSleeveDiameterMm'
    | 'tuningScrewDepthMm'
    | 'tuningScrewDiameterMm'
  >,
  wallOptions?: { splitPlane?: 'ZX' | 'XY'; hasActiveTuningScrews?: boolean },
): Partial<CavityDesignConfig> {
  // First compute recommended b, H for f0, then compute coherent a, L, head, screws, walls on that b, H!
  const pass1 = computeCavityRecommendations(centerFreqMhz, cfg, wallOptions)
  const bRec = pass1.cavityWidthMm.value
  const hRec = pass1.cavityHeightMm.value
  const pass2 = computeCavityRecommendations(
    centerFreqMhz,
    {
      ...cfg,
      cavityWidthMm: bRec,
      cavityHeightMm: hRec,
    },
    wallOptions,
  )
  const aRec = pass2.rodDiameterMm.value
  const lRec = pass2.rodLengthMm.value
  const pass3 = computeCavityRecommendations(
    centerFreqMhz,
    {
      ...cfg,
      cavityWidthMm: bRec,
      cavityHeightMm: hRec,
      rodDiameterMm: aRec,
      rodLengthMm: lRec,
      tuningScrewDiameterMm: pass2.tuningScrew.d,
    },
    wallOptions,
  )

  return {
    cavityWidthMm: bRec,
    cavityHeightMm: hRec,
    rodDiameterMm: aRec,
    rodLengthMm: lRec,
    topHatDiameterMm: pass3.topHatDiameterMm.value,
    topHatThicknessMm: pass3.topHatThicknessMm.value,
    hollowBoreDiameterMm: pass3.hollowBoreDiameterMm.value,
    hollowBoreDepthMm: pass3.hollowBoreDepthMm.value,
    tuningScrewDiameterMm: pass3.tuningScrew.d,
    irisScrewDiameterMm: null,
    screwMaterial: pass3.screwMaterial.id,
    ...pass3.walls,
    tapConnectionStyle: pass3.zBracket.tapConnectionStyle,
    tapArmThicknessMm: pass3.zBracket.tapArmThicknessMm,
    tapArmWidthMm: pass3.zBracket.tapArmWidthMm,
    tapWallClearanceMm: pass3.zBracket.tapWallClearanceMm,
    feedthroughPinProtrusionMm: pass3.zBracket.feedthroughPinProtrusionMm,
    tapHeightInMm: pass3.zBracket.tapHeightMm,
    tapHeightOutMm: pass3.zBracket.tapHeightMm,
    portHeightInMm: pass3.zBracket.portHeightMm,
    portHeightOutMm: pass3.zBracket.portHeightMm,
  }
}
