import {
  isTopDielectricScrewBlocked,
  resolveEffectiveTopDielectricDims,
} from '../../payloads/coaxDielectric'
import { resolveDualIrisCouplingScrewDepth } from './coaxialUnitBuilders'
import { clamp, resolveHollowBoreMetrics } from './scenePrimitives'
import type {
  CrossCouplingStyle,
  ResonatorPostStyle,
  ResonatorUnit3DSpec,
} from './unitTypes'

// ============================================================================
// HUD Label & Dimension Summary Formatting
// ============================================================================

export function formatPostStyleShortLabel(style: ResonatorPostStyle | undefined): string {
  switch (style) {
    case 'top_hat_disk':
      return '蘑菇头盘'
    case 'hollow_post':
      return '中空柱'
    case 'stepped_sir':
      return '阶梯SIR'
    case 't_shaped_sir':
      return 'T字型SIR'
    default:
      return '直杆'
  }
}

export function formatPostHudSummary(
  unit: ResonatorUnit3DSpec,
  rodLen: number,
  alwaysIncludeStyle: boolean,
): string {
  const isTSir = unit.post_style === 't_shaped_sir'
  const isSquarePost = unit.post_cross_section === 'square' || isTSir
  const isHollow = unit.post_style === 'hollow_post'
  if (!alwaysIncludeStyle && !unit.post_style && !isSquarePost) {
    return ''
  }
  const baseLabel = formatPostStyleShortLabel(unit.post_style)
  const crossPrefix = isTSir ? '矩形柱·' : isSquarePost ? '方柱·' : ''
  const dec = rodLen < 2.5 ? 2 : 1
  if (isHollow) {
    const { boreDepth, solidBase } = resolveHollowBoreMetrics(rodLen, unit.hollow_bore_depth_mm)
    return `${crossPrefix}${baseLabel} · 中空深${boreDepth.toFixed(dec)}/底实${solidBase.toFixed(dec)}`
  }
  return `${crossPrefix}${baseLabel}`
}

export function formatTapHudSuffix(
  unit: ResonatorUnit3DSpec,
  dOut: number,
  dIn: number,
  rodLen: number,
  cavHeight: number,
): string {
  if (!unit.tap_style) return ''
  const isMmw = dOut < 5 || cavHeight < 5
  const dec = isMmw ? 2 : 1
  const faceTag =
    unit.port_face === 'end_wall' ? '端壁' : unit.port_face === 'bottom_floor' ? '底馈' : '侧壁'
  if (unit.tap_style === 'direct_tap') {
    const minTap = isMmw ? 0.1 : 0.5
    const hTap = clamp(unit.tap_height_mm ?? rodLen * 0.28, minTap, Math.max(minTap, rodLen - (isMmw ? 0.08 : 0.3)))
    const tapKindTag =
      (unit.tapConnectionStyle ?? 'integral_arm') === 'integral_arm' ? 'Z字一体支架' : '搭焊抽头'
    if (
      unit.port_face !== 'bottom_floor' &&
      unit.port_height_mm !== undefined &&
      Math.abs(unit.port_height_mm - hTap) > 0.05
    ) {
      const minPort = isMmw ? 0.15 : 1.0
      const hPort = clamp(unit.port_height_mm, minPort, Math.max(minPort, cavHeight - minPort))
      return ` · ${faceTag}${tapKindTag} 内${hTap.toFixed(dec)}/外${hPort.toFixed(dec)}mm`
    }
    return ` · ${faceTag}${tapKindTag}@${hTap.toFixed(dec)}mm`
  }
  if (unit.tap_style === 'capacitive_probe') {
    const g = clamp(unit.probe_gap_mm ?? (0.5 * (dOut - dIn)) * 0.28, 0.06, dOut)
    return ` · ${faceTag}电容探针g=${g.toFixed(2)}mm`
  }
  const defArea = Math.pow(0.5 * (dOut - dIn) * 0.56, 2) * 1.45
  const area = clamp(unit.loop_area_mm2 ?? defArea, isMmw ? 0.2 : 1.0, 500)
  return ` · ${faceTag}耦合环A=${area.toFixed(isMmw ? 2 : 1)}mm²`
}

export function buildUnitHudInfo(unit: ResonatorUnit3DSpec): {
  kindTitle: string
  defaultMode: string
  dimSummary: string
} {
  switch (unit.kind) {
    case 'coaxial': {
      const dOut = clamp(unit.outer_diameter_mm ?? unit.cavity_width_mm ?? 24.0, 0.8, 240)
      const dIn = clamp(unit.inner_diameter_mm ?? dOut / 3.59, 0.2, dOut * 0.85)
      const rodLen = clamp(unit.rod_length_mm ?? 25.0, 0.25, 320)
      const nomGap = clamp(unit.tuning_gap_mm ?? Math.max(0.25, rodLen * 0.12), 0.12, 80)
      const cavHeight = clamp(unit.cavity_height_mm ?? rodLen + nomGap + 2.5, rodLen + 0.12, 380)
      const isHollow = unit.post_style === 'hollow_post'
      const isCircular = unit.cross_section === 'circular'
      const isSquarePost =
        unit.post_cross_section === 'square' || unit.post_style === 't_shaped_sir'
      const isStraightCircularRod =
        (unit.post_style ?? 'straight_rod') === 'straight_rod' && !isSquarePost
      const minBoreD = dIn < 1.5 ? 0.12 : 0.5
      const dHollow = clamp(
        unit.hollow_bore_diameter_mm ?? dIn * 0.62,
        minBoreD,
        Math.max(minBoreD, dIn * 0.85),
      )
      const { boreDepth, solidBase } = resolveHollowBoreMetrics(rodLen, unit.hollow_bore_depth_mm)
      const screwD = clamp(unit.tuning_screw_diameter_mm ?? 3.0, 0.5, dOut * 0.62)
      const isMmW = dOut < 5 || cavHeight < 5
      const effTopDiel =
        isStraightCircularRod && unit.top_diel_enabled
          ? resolveEffectiveTopDielectricDims({
              cfg: {
                topDielEnabled: true,
                topDielPreset: 'custom',
                topDielEr: unit.top_diel_er ?? 9.8,
                topDielTanD: 0.0002,
                topDielOdMm: unit.top_diel_od_mm ?? null,
                topDielIdMm: unit.top_diel_id_mm ?? null,
                topDielThicknessMm: unit.top_diel_thickness_mm ?? 0,
              },
              cavityWidthMm: dOut,
              cavityHeightMm: cavHeight,
              rodDiameterMm: dIn,
              rodLengthMm: rodLen,
              tuningScrewDiameterMm: screwD,
              tuningScrewDepthMm: unit.tuning_screw_depth_mm ?? 0,
            })
          : null
      const screwBlockedByCeramic = Boolean(
        effTopDiel &&
          effTopDiel.enabled &&
          effTopDiel.thicknessMm > 0 &&
          isTopDielectricScrewBlocked(effTopDiel.idMm, screwD, isMmW),
      )
      const maxScrewDepth = isHollow
        ? Math.max(0.15, cavHeight - solidBase - (isMmW ? 0.15 : 0.35))
        : screwBlockedByCeramic && effTopDiel
          ? Math.max(0, cavHeight - rodLen - effTopDiel.thicknessMm - (isMmW ? 0.08 : 0.15))
          : Math.max(0, cavHeight - rodLen - (isMmW ? 0.1 : 0.15))
      const screwDepth =
        unit.tuning_screw_depth_mm !== undefined
          ? clamp(unit.tuning_screw_depth_mm, 0, maxScrewDepth)
          : isHollow
            ? clamp(cavHeight - rodLen + boreDepth * 0.42, 0, maxScrewDepth)
            : unit.tuning_gap_mm !== undefined
              ? clamp(cavHeight - rodLen - unit.tuning_gap_mm, 0, maxScrewDepth)
              : clamp((cavHeight - rodLen) * 0.35, 0, maxScrewDepth)
      const rScrew = clamp((unit.tuning_screw_diameter_mm ?? 3.0) * 0.5, 0.25, Math.max(0.25, dHollow * 0.45))
      const rawGap = Math.max(0.05, cavHeight - rodLen - screwDepth)
      const liveGap =
        isHollow && cavHeight - screwDepth < rodLen
          ? Math.max(0.08, dHollow * 0.5 - rScrew)
          : effTopDiel && effTopDiel.enabled && effTopDiel.thicknessMm > 0
            ? Math.max(
                0.05,
                screwBlockedByCeramic
                  ? Math.min(effTopDiel.residualAirGapMm, cavHeight - rodLen - effTopDiel.thicknessMm - screwDepth)
                  : Math.min(effTopDiel.residualAirGapMm, rawGap),
              )
            : Math.max(0.1, rawGap)
      const topDielTag =
        effTopDiel && effTopDiel.enabled && effTopDiel.thicknessMm > 0
          ? ` (含陶瓷 t=${effTopDiel.thicknessMm.toFixed(2)})`
          : ''
      const postSummary = formatPostHudSummary(unit, rodLen, false)
      const postTag = postSummary ? ` · ${postSummary}` : ''
      const tapTag = formatTapHudSuffix(unit, dOut, dIn, rodLen, cavHeight)
      const outDec = dOut < 5 ? 2 : 1
      const lenDec = rodLen < 2.5 ? 2 : 1
      return {
        kindTitle: isCircular ? '圆柱同轴谐振腔' : '同轴梳状谐振腔',
        defaultMode: 'Quasi-TEM',
        dimSummary: `${isCircular ? 'Ø' : '□'}${dOut.toFixed(outDec)} / ${isSquarePost ? '□' : 'Ø'}${dIn.toFixed(2)} · L=${rodLen.toFixed(lenDec)} · Gap=${liveGap.toFixed(2)} mm${topDielTag}${postTag}${tapTag}`,
      }
    }
    case 'coaxial_dual_iris': {
      const cavW = clamp(unit.cavity_width_mm ?? unit.outer_diameter_mm ?? 24.0, 0.8, 240)
      const rodLen = clamp(unit.rod_length_mm ?? 25.0, 0.25, 320)
      const nomGap = clamp(unit.tuning_gap_mm ?? Math.max(0.25, rodLen * 0.12), 0.12, 80)
      const cavHeight = clamp(unit.cavity_height_mm ?? rodLen + nomGap + 2.5, rodLen + 0.12, 380)
      const tSeptum = clamp(unit.iris_thickness_mm ?? 3.0, 0.0, 24.0)
      const crossStyle: CrossCouplingStyle = unit.cross_coupling_style ?? 'inductive_iris'
      const isCapProbe = crossStyle === 'capacitive_probe'
      const isReversed = crossStyle === 'reversed_post'
      const isInterdigital = crossStyle === 'interdigital_inline'
      const isOpenChannel = isInterdigital && unit.channel_mode === 'open_channel'
      const isCouplingScrewWin = crossStyle === 'coupling_screw_window'
      const rawIris =
        unit.iris_width_mm !== undefined ? unit.iris_width_mm : isCapProbe ? cavW * 0.3 : cavW * 0.48
      const wIris = rawIris <= 0.15 ? 0 : clamp(rawIris, cavW * 0.06, cavW * 0.92)
      const effCouplingScrewDepth = isOpenChannel
        ? 0
        : resolveDualIrisCouplingScrewDepth(
            crossStyle,
            cavHeight,
            unit.iris_coupling_screw_depth_mm,
          )
      const postLabel = formatPostHudSummary(unit, rodLen, true)
      const screwTag =
        effCouplingScrewDepth > 0.05
          ? ` · S_c=${Number.isInteger(Math.round(effCouplingScrewDepth * 100) / 10) ? effCouplingScrewDepth.toFixed(1) : effCouplingScrewDepth.toFixed(2)}mm`
          : ''
      const styleSuffix = isCapProbe
        ? ' · 飞杆探针'
        : isReversed
          ? ' · 顶盖反向起杆'
          : isInterdigital
            ? ' · 交指交替起杆'
            : ''
      const kindTitle = isOpenChannel
        ? '双腔交指贯通槽道单元'
        : isInterdigital
          ? '双腔交指开窗耦合单元'
          : isReversed
            ? '双腔反向起杆耦合单元 · 交指负耦合'
            : isCouplingScrewWin
              ? '双腔螺钉调谐窗耦合单元'
              : isCapProbe
                ? '双腔飞杆交叉耦合单元'
                : '双腔感性窗耦合单元'
      const defaultMode = isOpenChannel
        ? 'Interdigital Open-Channel'
        : isInterdigital
          ? 'Interdigital Iris'
          : isReversed
            ? 'Interdigital Post (M<0)'
            : isCouplingScrewWin
              ? 'Screw-Tuned Iris (M>0)'
              : isCapProbe
                ? 'E-Probe Cross (M<0)'
                : 'H-Iris Coupled (M>0)'
      const dimSummary = isOpenChannel
        ? `2×${cavW.toFixed(1)} · 杆中心距 s_ij=${(unit.post_spacing_mm ?? cavW * 1.05).toFixed(2)}×H${cavHeight.toFixed(1)} mm · ${postLabel}${styleSuffix}`
        : isCapProbe
          ? `2×${cavW.toFixed(1)} · U槽PTFE×t${tSeptum.toFixed(1)} · pen=${(unit.cross_pen_mm ?? 2.8).toFixed(2)} mm · ${postLabel} · 铜飞杆`
          : `2×${cavW.toFixed(1)} · 全高窗=${wIris.toFixed(1)}×H${cavHeight.toFixed(1)}×t${tSeptum.toFixed(1)} mm${screwTag} · ${postLabel}${styleSuffix}`
      return {
        kindTitle,
        defaultMode,
        dimSummary,
      }
    }
    case 'microstrip': {
      const w = clamp(unit.width_mm ?? 1.2, 0.04, 30)
      const g = clamp(unit.gap_mm ?? 0.28, 0.02, 15)
      const lHalf = clamp(unit.length_mm ?? 29.0, 0.35, 240)
      const h = clamp(unit.height_mm ?? 1.27, 0.05, 20)
      const er = clamp(unit.er ?? 10.2, 1.0, 100)
      const lDec = lHalf < 5 ? 2 : 1
      return {
        kindTitle: '微带半波耦合单元',
        defaultMode: 'Quasi-TEM λ/2',
        dimSummary: `W=${w.toFixed(2)} · S=${g.toFixed(2)} · L=${lHalf.toFixed(lDec)} · h=${h.toFixed(2)} mm (εr=${er.toFixed(1)})`,
      }
    }
    case 'lpf': {
      const wHi = clamp(unit.w_high_mm ?? 0.45, 0.08, 12)
      const lHi = clamp(unit.l_high_mm ?? 8.5, 0.5, 120)
      const wLo = clamp(unit.w_low_mm ?? 9.2, 1.0, 80)
      const lLo = clamp(unit.l_low_mm ?? 6.8, 0.5, 120)
      const h = clamp(unit.height_mm ?? 1.6, 0.1, 20)
      return {
        kindTitle: '阶跃阻抗 LPF 单元',
        defaultMode: 'Stepped L-C',
        dimSummary: `Hi-Z ${wHi.toFixed(2)}×${lHi.toFixed(1)} · Lo-Z ${wLo.toFixed(2)}×${lLo.toFixed(1)} · h=${h.toFixed(2)} mm`,
      }
    }
    case 'waveguide_rect': {
      const a = clamp(unit.a_mm ?? 22.86, 0.35, 300)
      const b = clamp(unit.b_mm ?? 10.16, 0.18, 200)
      const d = clamp(unit.cavity_length_mm ?? 19.8, 0.3, 320)
      const iris = clamp(unit.iris_width_mm ?? a * 0.42, a * 0.08, a * 0.92)
      return {
        kindTitle: '矩形波导谐振腔',
        defaultMode: 'TE₁₀₁',
        dimSummary: `${a.toFixed(2)}×${b.toFixed(2)} · d=${d.toFixed(2)} · Iris=${iris.toFixed(2)} mm`,
      }
    }
    case 'waveguide_circular': {
      const r = clamp(unit.radius_mm ?? 11.5, 0.25, 160)
      const l = clamp(unit.cavity_length_mm ?? 26.0, 0.35, 360)
      const dDec = r < 2.5 ? 2 : 1
      return {
        kindTitle: '圆柱波导谐振腔',
        defaultMode: unit.dual_mode ? 'Dual-Mode TE₁₁₁' : 'TE₁₁₁',
        dimSummary: `R=${r.toFixed(2)} (Ø${(r * 2).toFixed(dDec)}) · L=${l.toFixed(2)} mm`,
      }
    }
    case 'waveguide_siw': {
      const aSiw = clamp(unit.a_siw_mm ?? 12.4, 0.35, 150)
      const l = clamp(unit.cavity_length_mm ?? 13.5, 0.35, 200)
      const h = clamp(unit.height_mm ?? 0.787, 0.04, 10)
      const er = clamp(unit.er ?? 2.2, 1.0, 40)
      const dVia = clamp(unit.via_diameter_mm ?? 0.8, 0.05, Math.min(5, aSiw * 0.25))
      const pVia = clamp(unit.via_pitch_mm ?? 1.5, dVia * 1.18, Math.max(dVia * 2, 15))
      const hDec = h < 1 ? 3 : 2
      const erStr = Number(er.toFixed(2)).toString()
      return {
        kindTitle: 'SIW 基片集成波导腔',
        defaultMode: 'SIW TE₁₀₁',
        dimSummary: `a=${aSiw.toFixed(2)} · L=${l.toFixed(2)} · Via Ø${dVia.toFixed(2)}@${pVia.toFixed(2)} · h=${h.toFixed(hDec)} mm (εr=${erStr})`,
      }
    }
  }
}
