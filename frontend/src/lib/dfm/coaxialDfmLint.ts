/**
 * Coaxial Cavity Mechanical & CNC DFM Lint Engine (pure rules + quick-fix action builders).
 */

import type { DfmLintItem } from '../../components/em/DfmLintBar'
import { formatDualMaterialLabel } from '../../components/em/MaterialDualSwatch'
import { METRIC_SCREW_PRESETS, formatMetricScrewTag } from '../../components/em/emTypes'
import type { CavityDesignConfig, EmLiveTuneOverrides, ToastLevel } from '../../store/useFilterStore'
import {
  isBoxGridCoaxialAssembly,
  isCulDeSacCoaxialAssembly,
  isFoldedCoaxialAssembly,
  resolveInvertedCoaxialCavities,
} from '../cavityTelemetry'
import {
  isTopDielectricScrewBlocked,
  minPassThroughBoreMm,
  resolveEffectiveTopDielectricDims,
} from '../payloads/coaxDielectric'
import type { MatrixTargets } from '../payloads/coaxialPayload'

export interface CoaxialDfmLintInput {
  filterKind: string
  cavityConfig: CavityDesignConfig
  isOpenChannel: boolean
  effectivePostSpacings: number[]
  effectiveIrisWidths: number[]
  effectiveIrisThicknesses: number[]
  effectiveIrisScrewDepths: number[]
  effectiveCrossDims?: number[]
  effectiveTuningScrewDiameters: number[]
  effectiveIrisScrewDiameters: number[]
  perScrewDepths: number[] | null
  perRodLengths?: number[] | null
  effectiveRodLengths?: number[]
  perIrisWidths: number[] | null
  perIrisThicknesses: number[] | null
  perIrisScrewDepths: number[] | null
  matrixTargets: MatrixTargets
  spec: { order: number }
  refMatrix: number[][] | null
  updateIrisScrewDiameter: (pairIdx0: number, nextDiam: number | null) => void
  setCavityConfig: (patch: Partial<CavityDesignConfig>) => void
  setEmLiveTuneOverrides: (patch: Partial<EmLiveTuneOverrides>) => void
  notify: (level: ToastLevel, message: string, detail?: string) => void
}

export function computeCoaxialDfmLint(input: CoaxialDfmLintInput): DfmLintItem[] {
  const {
    filterKind,
    cavityConfig,
    isOpenChannel,
    effectivePostSpacings,
    effectiveIrisWidths,
    effectiveIrisThicknesses,
    effectiveIrisScrewDepths,
    effectiveCrossDims = [],
    effectiveTuningScrewDiameters,
    effectiveIrisScrewDiameters,
    perScrewDepths,
    perRodLengths = null,
    effectiveRodLengths = [],
    perIrisWidths,
    perIrisThicknesses,
    perIrisScrewDepths,
    matrixTargets,
    spec,
    refMatrix,
    updateIrisScrewDiameter,
    setCavityConfig,
    setEmLiveTuneOverrides,
    notify,
  } = input
    if (filterKind !== 'coaxial_cavity') return []
    const items: DfmLintItem[] = []
    const isMmWave = cavityConfig.cavityWidthMm < 5.0 || cavityConfig.cavityHeightMm < 5.0
    const minIrisTh = isMmWave ? 0.45 : 1.5
    const recIrisTh = isMmWave ? 0.6 : 2.0
    const minWallTh = isMmWave ? 1.8 : cavityConfig.cavityWidthMm < 15.0 ? 2.2 : 3.2
    const recWallTh = isMmWave ? 2.0 : cavityConfig.cavityWidthMm < 15.0 ? 2.5 : 3.5
    const hasThinIris =
      !isOpenChannel &&
      (cavityConfig.irisThicknessMm < minIrisTh ||
        effectiveIrisThicknesses.some((t) => t < minIrisTh) ||
        (perIrisThicknesses !== null && perIrisThicknesses.some((t) => t < minIrisTh)))
    if (hasThinIris) {
      items.push({
        id: 'thin_iris',
        level: 'warn',
        text: `耦合隔筋 < ${minIrisTh.toFixed(2)} mm，三轴铣削易弹刀变形`,
        fixLabel: `一键设 ${recIrisTh.toFixed(1)}mm`,
        onFix: () => {
          setCavityConfig({ irisThicknessMm: recIrisTh, irisThicknessesByPair: {} })
          setEmLiveTuneOverrides({ perIrisThicknesses: null })
          notify('success', `已将全部耦合隔筋厚度设为 ${recIrisTh.toFixed(1)} mm`)
        },
      })
    }
    if (cavityConfig.wallThicknessMm < minWallTh) {
      items.push({
        id: 'thin_wall',
        level: 'warn',
        text: `外壳壁厚 < ${minWallTh.toFixed(1)} mm，顶盖紧固螺钉/销钉边距紧张`,
        fixLabel: `一键设 ${recWallTh.toFixed(1)}mm`,
        onFix: () => {
          setCavityConfig({ wallThicknessMm: recWallTh })
          notify('success', `已将外腔壁厚设为 ${recWallTh.toFixed(1)} mm`)
        },
      })
    }
    const isBeadOnly =
      cavityConfig.feedthroughPreset === 'conn_185_ptfe_030' ||
      cavityConfig.feedthroughPreset === 'bead_020_mmwave'
    if (
      !isBeadOnly &&
      !isMmWave &&
      cavityConfig.portFace !== 'bottom_floor' &&
      (cavityConfig.cavityHeightMm - cavityConfig.portHeightInMm < 4.5 ||
        cavityConfig.cavityHeightMm - cavityConfig.portHeightOutMm < 4.5)
    ) {
      const safePortMax = Number(Math.max(2.5, cavityConfig.cavityHeightMm - 4.8).toFixed(2))
      items.push({
        id: 'top_port_clash',
        level: 'warn',
        text: '端口接近顶盖接缝，SMA 法兰可能与顶盖干涉',
        fixLabel: `下移至 ${safePortMax}mm`,
        onFix: () => {
          setCavityConfig({
            portHeightInMm: Math.min(cavityConfig.portHeightInMm, safePortMax),
            portHeightOutMm: Math.min(cavityConfig.portHeightOutMm, safePortMax),
          })
          notify('success', `已将外部端口安全下移至 ≤ ${safePortMax} mm`)
        },
      })
    }
    if (
      cavityConfig.portFace !== 'bottom_floor' &&
      ((cavityConfig.tapStyle === 'direct_tap' &&
        cavityConfig.tapConnectionStyle === 'integral_arm') ||
        cavityConfig.tapStyle === 'inductive_loop')
    ) {
      const bracketLabel =
        cavityConfig.tapStyle === 'inductive_loop' ? '感性耦合支架' : '抽头支架'
      const radialGap = Math.max(
        0.5,
        0.5 * (cavityConfig.cavityWidthMm - cavityConfig.rodDiameterMm),
      )
      const minWallGapLint =
        radialGap >= 0.85
          ? Number(Math.min(1.0, Math.max(0.45, 0.22 * radialGap)).toFixed(2))
          : 0.4
      const recWallGapLint =
        radialGap >= 0.85
          ? Number(Math.min(1.2, Math.max(0.52, 0.30 * radialGap)).toFixed(2))
          : Number(Math.max(0.42, 0.45 * radialGap).toFixed(2))
      if (cavityConfig.tapWallClearanceMm < minWallGapLint) {
        items.push({
          id: 'tap_wall_short_risk',
          level: 'warn',
          text: `${bracketLabel}距腔壁间隙 ${cavityConfig.tapWallClearanceMm.toFixed(2)} mm < ${minWallGapLint.toFixed(2)} mm，装配锡焊存在碰壁短路风险`,
          fixLabel: `一键设 ${recWallGapLint}mm`,
          onFix: () => {
            const minPin = Number(
              Math.max(
                cavityConfig.feedthroughPinProtrusionMm,
                isMmWave ? 0.38 : Math.min(1.8, recWallGapLint + 0.6),
              ).toFixed(2),
            )
            setCavityConfig({ tapWallClearanceMm: recWallGapLint, feedthroughPinProtrusionMm: minPin })
            notify('success', `已将支架距壁间隙设为 ${recWallGapLint.toFixed(2)} mm（内针伸入 ${minPin.toFixed(2)} mm）`)
          },
        })
      }
      if (cavityConfig.feedthroughPinProtrusionMm < cavityConfig.tapWallClearanceMm + 0.35) {
        const recPin = Number(Math.min(8.0, cavityConfig.tapWallClearanceMm + 0.6).toFixed(2))
        items.push({
          id: 'tap_pin_lap_short',
          level: 'warn',
          text: `玻珠内针伸入 (${cavityConfig.feedthroughPinProtrusionMm.toFixed(2)} mm) 不足以搭焊到距壁 ${cavityConfig.tapWallClearanceMm.toFixed(2)} mm 的${bracketLabel}`,
          fixLabel: `内针设 ${recPin}mm`,
          onFix: () => {
            setCavityConfig({ feedthroughPinProtrusionMm: recPin })
            notify('success', `已将内针伸入延长至 ${recPin.toFixed(2)} mm，确保 0.6 mm 搭焊余量`)
          },
        })
      }
    }
    if (
      cavityConfig.tapStyle === 'direct_tap' &&
      cavityConfig.tapConnectionStyle === 'integral_arm' &&
      cavityConfig.portFace !== 'bottom_floor' &&
      (Math.abs(cavityConfig.portHeightInMm - cavityConfig.tapHeightInMm) > 0.08 ||
        Math.abs(cavityConfig.portHeightOutMm - cavityConfig.tapHeightOutMm) > 0.08)
    ) {
      items.push({
        id: 'z_bracket_offset',
        level: 'info',
        text: 'Z字抽头支架存在竖向折弯 (port_z ≠ tap_z)',
        fixLabel: '拉平 port_z=tap_z',
        onFix: () => {
          setCavityConfig({
            portHeightInMm: cavityConfig.tapHeightInMm,
            portHeightOutMm: cavityConfig.tapHeightOutMm,
          })
          notify('success', '已对齐 port_z = tap_z，Z字支架自动简化为水平直臂')
        },
      })
    }
    const hasNegCross = matrixTargets.crossPairs.some((cp) => cp.isNegative || cp.mVal < -1e-4)
    if (hasNegCross && cavityConfig.crossCouplingStyle === 'inductive_iris') {
      items.push({
        id: 'neg_cross_polarity',
        level: 'warn',
        text: '矩阵含负交叉耦合，感性开窗无法产生负耦合极性',
        fixLabel: '切换电容飞杆',
        onFix: () => {
          setCavityConfig({ crossCouplingStyle: 'capacitive_probe' })
          notify('success', '已切换交叉耦合结构为 PTFE 电容飞杆')
        },
      })
    }
    const invertedCavsPre = resolveInvertedCoaxialCavities(
      spec.order,
      refMatrix,
      cavityConfig.crossCouplingStyle,
    )
    const isBoxGridPre = isBoxGridCoaxialAssembly(spec.order, refMatrix)
    const isCulDeSacPre = isCulDeSacCoaxialAssembly(spec.order, refMatrix)
    const isFoldedPre = !isBoxGridPre && !isCulDeSacPre && isFoldedCoaxialAssembly(spec.order, refMatrix)
    const supportsZxSplitLint =
      !isFoldedPre && !isBoxGridPre && !isCulDeSacPre && (isOpenChannel || invertedCavsPre.size > 0)

    if (
      cavityConfig.postStyle === 'top_hat_disk' ||
      cavityConfig.postStyle === 'stepped_sir'
    ) {
      items.push({
        id: 'undercut_post',
        level: 'warn',
        text: supportsZxSplitLint
          ? '四面悬挑顶帽/SIR 在杆间与侧向均含倒扣，建议切换 T字型阶梯柱 (垂直通道Y向展宽，X向等厚无夹缝)'
          : 'XY 顶盖三轴立铣下顶帽/阶梯柱存在底面悬挑倒扣，建议改用直柱/空心柱或采用分体装夹工艺',
        fixLabel: supportsZxSplitLint ? '切换 T-SIR 无夹缝' : '切换直柱无倒扣',
        onFix: () => {
          if (supportsZxSplitLint) {
            setCavityConfig({ postStyle: 't_shaped_sir', postCrossSection: 'square' })
            notify('success', '已切换为 T字型阶梯柱 (T-SIR)：头部垂直于通道沿Y展宽，X向等厚零悬挑无夹缝')
          } else {
            setCavityConfig({ postStyle: 'straight_rod' })
            notify('success', '已切换为直柱谐振杆 (straight_rod)，消除 XY 顶盖三轴立铣悬挑倒扣')
          }
        },
      })
    } else if (cavityConfig.postStyle === 't_shaped_sir') {
      items.push({
        id: 't_sir_zx_split',
        level: supportsZxSplitLint ? 'info' : 'warn',
        text: supportsZxSplitLint
          ? 'T字型SIR: 头部垂直通道沿Y展宽、X向等厚零悬挑，双道慢走丝+ZX侧盖板无夹缝'
          : 'XY 顶盖拓扑下 T字型SIR 存在 Y 向单边悬挑倒扣，三轴立铣建议改用直柱/空心柱',
        fixLabel: supportsZxSplitLint ? undefined : '切换直柱无倒扣',
        onFix: supportsZxSplitLint
          ? undefined
          : () => {
              setCavityConfig({ postStyle: 'straight_rod' })
              notify('success', '已切换为直柱谐振杆 (straight_rod)，满足 XY 顶盖三轴立铣无倒扣规范')
            },
      })
    }
    if (cavityConfig.resonatorMaterial !== cavityConfig.material) {
      items.push({
        id: 'split_material_post',
        level: 'info',
        text: `异质分材 (${formatDualMaterialLabel(cavityConfig.material, cavityConfig.resonatorMaterial)})：谐振杆按分体装配加工`,
      })
    }
    if (cavityConfig.screwMaterial === 'stainless_steel') {
      items.push({
        id: 'stainless_screw_qu',
        level: 'warn',
        text: '304 不锈钢螺钉电导率偏低 (1.1e6 S/m)，深插会拉低空载 Q_u',
        fixLabel: '一键切换镀银螺钉',
        onFix: () => {
          setCavityConfig({ screwMaterial: 'silver' })
          notify('success', '已将调谐/耦合螺钉材质切换为镀银螺钉 (Ag-plated)')
        },
      })
    }
    // High-frequency anti-breakthrough (螺钉破孔) check on top lid:
    // Adjacent resonator screw & iris coupling screw center pitch = 0.5 * (cavW + t_iris_k)
    // Match exact CAD drilled bore radius: r_bore(d) = (0.5 * d) / cos(pi/16) + 0.02
    const cavWVal = cavityConfig.cavityWidthMm
    const lidBoreRadius = (dMm: number) => (0.5 * dMm) / Math.cos(Math.PI / 16) + 0.02
    const invertedCavs = resolveInvertedCoaxialCavities(
      spec.order,
      refMatrix,
      cavityConfig.crossCouplingStyle,
    )
    const isBoxGridDfm = isBoxGridCoaxialAssembly(spec.order, refMatrix)
    const isCulDeSacDfm = isCulDeSacCoaxialAssembly(spec.order, refMatrix)
    const isFoldedDfm = !isBoxGridDfm && !isCulDeSacDfm && isFoldedCoaxialAssembly(spec.order, refMatrix)
    const halfDfm = Math.floor(spec.order / 2)
    const isEvenFoldedDfm = isFoldedDfm && spec.order % 2 === 0
    const isOddFoldedDfm = isFoldedDfm && spec.order % 2 === 1
    if (
      (isBoxGridDfm || isCulDeSacDfm) &&
      cavityConfig.crossCouplingStyle === 'reversed_post' &&
      matrixTargets.allPairs.some((p) => p.mVal < -1e-5)
    ) {
      items.push({
        id: 'dfm_rf_02_reversed_post_grid',
        level: 'warn',
        text: 'DFM-RF-02: 盒型/交错三排网格若采用反向起杆，多环路极性易冲突，建议切换 PTFE 电容飞杆',
        fixLabel: '切换电容飞杆',
        onFix: () => {
          setCavityConfig({ crossCouplingStyle: 'capacitive_probe' })
          notify('success', '已切换负耦合结构为 PTFE 电容飞杆（独立极性互不冲突）')
        },
      })
    }
    let worstLigament = Infinity
    let worstLigPair = ''
    let worstClearancePair = ''
    let worstClearanceIdx = -1
    let worstClearanceRecD = 1.2
    let minEvaluatedPitch = Infinity
    const boxMidT =
      (perIrisThicknesses && Number.isFinite(perIrisThicknesses[0])
        ? perIrisThicknesses[0]
        : effectiveIrisThicknesses[0]) ?? cavityConfig.irisThicknessMm
    const resolveRawIrisT = (idx: number): number =>
      (perIrisThicknesses && Number.isFinite(perIrisThicknesses[idx])
        ? perIrisThicknesses[idx]
        : effectiveIrisThicknesses[idx]) ?? cavityConfig.irisThicknessMm

    // Build exact 2D cavity coordinates for odd-order centered-apex folded layout (N=5, 7, ...)
    const oddFoldedTMid = cavityConfig.irisThicknessMm
    const oddFoldedCenters: Array<{ x: number; y: number }> = []
    if (isOddFoldedDfm) {
      const colX: number[] = [0]
      for (let c = 0; c < halfDfm; c += 1) {
        const mIdx = spec.order - 2 - c
        const tCol =
          mIdx >= 0 && mIdx < matrixTargets.mainPairs.length
            ? 0.5 * (resolveRawIrisT(c) + resolveRawIrisT(mIdx))
            : resolveRawIrisT(c)
        colX.push(colX[c] + cavWVal + tCol)
      }
      const pitchY = cavWVal + oddFoldedTMid
      for (let i = 0; i < halfDfm; i += 1) {
        oddFoldedCenters.push({ x: colX[i], y: -0.5 * pitchY })
      }
      oddFoldedCenters.push({ x: colX[halfDfm], y: 0 })
      for (let j = 0; j < halfDfm; j += 1) {
        oddFoldedCenters.push({ x: colX[halfDfm - 1 - j], y: 0.5 * pitchY })
      }
    }

    const oddTurnDrilledEffDias: { up: number | null; lo: number | null } = { up: null, lo: null }
    for (let k = 0; k < matrixTargets.mainPairs.length; k += 1) {
      const mp = matrixTargets.mainPairs[k]
      if (Math.abs(mp.mVal) <= 1e-5) continue
      const depthK =
        (perIrisScrewDepths && Number.isFinite(perIrisScrewDepths[k])
          ? perIrisScrewDepths[k]
          : effectiveIrisScrewDepths[k]) ?? 0
      // Backend CAD/BOM omits top-lid coupling screw hole when depth <= 0.05mm
      if (depthK <= 0.05) continue
      const rawTK = isBoxGridDfm ? boxMidT : resolveRawIrisT(k)
      let tIrisK = rawTK
      if (isFoldedDfm && !(isEvenFoldedDfm && k === halfDfm - 1)) {
        const mirrorK = spec.order - 2 - k
        if (mirrorK >= 0 && mirrorK < matrixTargets.mainPairs.length) {
          tIrisK = 0.5 * (rawTK + resolveRawIrisT(mirrorK))
        }
      }
      const rawWIrisK =
        (perIrisWidths && Number.isFinite(perIrisWidths[k])
          ? perIrisWidths[k]
          : effectiveIrisWidths[k]) ?? cavWVal * 0.5
      if (rawWIrisK <= 1e-5) continue
      const isOddTurnaround = isOddFoldedDfm && (k === halfDfm - 1 || k === halfDfm)
      const wIrisK = isOddTurnaround
        ? Math.min(
            rawWIrisK,
            Math.max(0.0, Math.max(0.2, 0.5 * cavWVal - 0.5 * oddFoldedTMid) - 2.0 * (isMmWave ? 0.15 : 0.35)),
          )
        : rawWIrisK
      if (wIrisK <= 1e-5) continue
      const dIr = effectiveIrisScrewDiameters[k] ?? cavityConfig.tuningScrewDiameterMm
      const dLeft = effectiveTuningScrewDiameters[mp.i - 1] ?? cavityConfig.tuningScrewDiameterMm
      const dRight = effectiveTuningScrewDiameters[mp.j - 1] ?? cavityConfig.tuningScrewDiameterMm
      const pitch =
        isOddFoldedDfm && oddFoldedCenters[mp.i - 1] && oddFoldedCenters[mp.j - 1]
          ? 0.5 *
            Math.hypot(
              oddFoldedCenters[mp.j - 1].x - oddFoldedCenters[mp.i - 1].x,
              oddFoldedCenters[mp.j - 1].y - oddFoldedCenters[mp.i - 1].y,
            )
          : 0.5 * (cavWVal + tIrisK)
      if (pitch < minEvaluatedPitch) minEvaluatedPitch = pitch
      const effIrDia = Math.min(dIr, Math.max(0.44, 0.76 * wIrisK))
      if (isOddFoldedDfm && k === halfDfm - 1) oddTurnDrilledEffDias.up = effIrDia
      if (isOddFoldedDfm && k === halfDfm) oddTurnDrilledEffDias.lo = effIrDia
      const leftDepth =
        (perScrewDepths && Number.isFinite(perScrewDepths[mp.i - 1])
          ? perScrewDepths[mp.i - 1]
          : cavityConfig.tuningScrewDepthMm) ?? 0
      const rightDepth =
        (perScrewDepths && Number.isFinite(perScrewDepths[mp.j - 1])
          ? perScrewDepths[mp.j - 1]
          : cavityConfig.tuningScrewDepthMm) ?? 0
      const ligCandidates: number[] = []
      if (!invertedCavs.has(mp.i) && leftDepth > 0.005) {
        ligCandidates.push(pitch - lidBoreRadius(dLeft) - lidBoreRadius(effIrDia))
      }
      if (!invertedCavs.has(mp.j) && rightDepth > 0.005) {
        ligCandidates.push(pitch - lidBoreRadius(dRight) - lidBoreRadius(effIrDia))
      }
      const ligament =
        ligCandidates.length > 0 ? Math.min(...ligCandidates) : pitch - lidBoreRadius(effIrDia)
      if (ligament < worstLigament) {
        worstLigament = ligament
        worstLigPair = `${mp.i}-${mp.j}`
      }
      if (dIr > 0.72 * wIrisK && !worstClearancePair) {
        worstClearancePair = `${mp.i}-${mp.j}`
        worstClearanceIdx = k
        const fit = [...METRIC_SCREW_PRESETS].reverse().find((p) => p.d <= 0.72 * wIrisK + 1e-6)
        worstClearanceRecD = fit ? fit.d : isMmWave ? 0.8 : 1.2
      }
    }
    // Check ligament between the two adjacent odd-folded turnaround coupling screws flanking the apex cavity
    if (isOddFoldedDfm && oddTurnDrilledEffDias.up !== null && oddTurnDrilledEffDias.lo !== null) {
      const turnPairDist = 0.5 * (cavWVal + oddFoldedTMid)
      if (turnPairDist < minEvaluatedPitch) minEvaluatedPitch = turnPairDist
      const turnPairLig =
        turnPairDist -
        lidBoreRadius(oddTurnDrilledEffDias.up) -
        lidBoreRadius(oddTurnDrilledEffDias.lo)
      if (turnPairLig < worstLigament) {
        worstLigament = turnPairLig
        worstLigPair = `${halfDfm}-${halfDfm + 1}/${halfDfm + 1}-${halfDfm + 2}`
      }
    }
    // Also evaluate orthogonal cross-iris windows on box_grid / cul_de_sac and folded coupling-screw windows
    if (
      isBoxGridDfm ||
      isCulDeSacDfm ||
      (isFoldedDfm && cavityConfig.crossCouplingStyle === 'coupling_screw_window')
    ) {
      const defIrD = cavityConfig.irisScrewDiameterMm ?? cavityConfig.tuningScrewDiameterMm
      const crossT = isEvenFoldedDfm
        ? resolveRawIrisT(halfDfm - 1)
        : cavityConfig.irisThicknessMm
      for (const cp of matrixTargets.crossPairs) {
        if (Math.abs(cp.mVal) <= 1e-5) continue
        if (isFoldedDfm && cp.i + cp.j !== spec.order + 1) continue
        const isNegCap = cp.isNegative && cavityConfig.crossCouplingStyle === 'capacitive_probe'
        const crossDepth =
          cavityConfig.crossCouplingStyle === 'coupling_screw_window' && (isFoldedDfm || cp.isNegative)
            ? Math.max(2.5, cavityConfig.irisCouplingScrewDepthMm)
            : isNegCap
              ? 0
              : cavityConfig.irisCouplingScrewDepthMm
        if (crossDepth <= 0.05) continue
        const cpKey = `${cp.i}-${cp.j}`
        const wCross =
          effectiveCrossDims[cp.indexInGroup] ??
          cavityConfig.irisWidthsByPair?.[cpKey] ??
          cavWVal * 0.45
        if (wCross <= 1e-5) continue
        const dLeft = effectiveTuningScrewDiameters[cp.i - 1] ?? cavityConfig.tuningScrewDiameterMm
        const dRight = effectiveTuningScrewDiameters[cp.j - 1] ?? cavityConfig.tuningScrewDiameterMm
        const pitch =
          isOddFoldedDfm && oddFoldedCenters[cp.i - 1] && oddFoldedCenters[cp.j - 1]
            ? 0.5 *
              Math.hypot(
                oddFoldedCenters[cp.j - 1].x - oddFoldedCenters[cp.i - 1].x,
                oddFoldedCenters[cp.j - 1].y - oddFoldedCenters[cp.i - 1].y,
              )
            : 0.5 * (cavWVal + crossT)
        if (pitch < minEvaluatedPitch) minEvaluatedPitch = pitch
        const effIrDia = Math.min(defIrD, Math.max(0.44, 0.76 * wCross))
        const leftDepth =
          (perScrewDepths && Number.isFinite(perScrewDepths[cp.i - 1])
            ? perScrewDepths[cp.i - 1]
            : cavityConfig.tuningScrewDepthMm) ?? 0
        const rightDepth =
          (perScrewDepths && Number.isFinite(perScrewDepths[cp.j - 1])
            ? perScrewDepths[cp.j - 1]
            : cavityConfig.tuningScrewDepthMm) ?? 0
        const ligCandidates: number[] = []
        if (!invertedCavs.has(cp.i) && leftDepth > 0.005) {
          ligCandidates.push(pitch - lidBoreRadius(dLeft) - lidBoreRadius(effIrDia))
        }
        if (!invertedCavs.has(cp.j) && rightDepth > 0.005) {
          ligCandidates.push(pitch - lidBoreRadius(dRight) - lidBoreRadius(effIrDia))
        }
        const ligament =
          ligCandidates.length > 0 ? Math.min(...ligCandidates) : pitch - lidBoreRadius(effIrDia)
        if (ligament < worstLigament) {
          worstLigament = ligament
          worstLigPair = cpKey
        }
      }
    }
    const minLigThresh = isMmWave ? 0.35 : 0.85
    const recMinScrew = isMmWave ? 0.8 : 1.2
    const recMinTag = formatMetricScrewTag(recMinScrew)
    if (worstLigament < minLigThresh) {
      const baseMinPitch =
        0.5 *
        (cavWVal +
          Math.min(
            cavityConfig.irisThicknessMm,
            ...(effectiveIrisThicknesses.length > 0 ? effectiveIrisThicknesses : [cavityConfig.irisThicknessMm]),
          ))
      const minPitch = Number.isFinite(minEvaluatedPitch)
        ? Math.min(baseMinPitch, minEvaluatedPitch)
        : baseMinPitch
      const curMaxCavD = Math.max(...effectiveTuningScrewDiameters, cavityConfig.tuningScrewDiameterMm)
      const onlyIrisFixOk = minPitch - lidBoreRadius(curMaxCavD) - lidBoreRadius(recMinScrew) >= minLigThresh
      const mix1612Ok = !isMmWave && minPitch - lidBoreRadius(1.6) - lidBoreRadius(1.2) >= 0.85
      items.push({
        id: 'screw_breakthrough_risk',
        level: 'warn',
        text: `高频破孔风险: 窗 ${worstLigPair} 相邻螺孔壁厚仅 ${worstLigament.toFixed(2)} mm (<${minLigThresh.toFixed(2)}mm)`,
        fixLabel: onlyIrisFixOk
          ? `耦合螺钉降为 ${recMinTag}`
          : mix1612Ok
            ? '一键配 M1.6+M1.2'
            : `一键全降 ${recMinTag}`,
        onFix: () => {
          if (onlyIrisFixOk) {
            setCavityConfig({ irisScrewDiameterMm: recMinScrew, irisScrewDiametersByPair: {} })
            notify('success', `已将耦合螺钉降为 ${recMinTag} (Ø${recMinScrew}mm) 防止顶盖破孔`)
          } else if (mix1612Ok) {
            setCavityConfig({
              tuningScrewDiameterMm: 1.6,
              tuningScrewDiametersByCavity: {},
              irisScrewDiameterMm: 1.2,
              irisScrewDiametersByPair: {},
            })
            notify('success', '已设为「调谐 M1.6 + 耦合 M1.2」防破孔组合')
          } else {
            setCavityConfig({
              tuningScrewDiameterMm: recMinScrew,
              tuningScrewDiametersByCavity: {},
              irisScrewDiameterMm: recMinScrew,
              irisScrewDiametersByPair: {},
            })
            notify('success', `已将全部螺钉降为 ${recMinTag} (Ø${recMinScrew}mm) 防止顶盖破孔`)
          }
        },
      })
    }
    if (worstClearancePair && worstClearanceIdx >= 0) {
      items.push({
        id: 'iris_screw_narrow_window',
        level: 'warn',
        text: `窗 ${worstClearancePair} 耦合螺钉直径超过窗口宽度的 72%`,
        fixLabel: `窗 ${worstClearancePair} 改 ${formatMetricScrewTag(worstClearanceRecD)}`,
        onFix: () => {
          updateIrisScrewDiameter(worstClearanceIdx, worstClearanceRecD)
          notify('success', `已将窗 ${worstClearancePair} 耦合螺钉降为 ${formatMetricScrewTag(worstClearanceRecD)}`)
        },
      })
    }
    // Wire-EDM >= 0.40 mm prohibited clearance check (DFM-EDM-01)
    const postXSpanDfm =
      cavityConfig.postStyle === 'top_hat_disk' ||
      cavityConfig.postStyle === 'stepped_sir'
        ? Math.max(cavityConfig.rodDiameterMm, cavityConfig.topHatDiameterMm)
        : cavityConfig.rodDiameterMm
    const postYSpanDfm =
      cavityConfig.postStyle === 'top_hat_disk' ||
      cavityConfig.postStyle === 'stepped_sir' ||
      cavityConfig.postStyle === 't_shaped_sir'
        ? Math.max(cavityConfig.rodDiameterMm, cavityConfig.topHatDiameterMm)
        : cavityConfig.rodDiameterMm
    const sideEdmGap = 0.5 * (cavityConfig.cavityWidthMm - postYSpanDfm)
    const endEdmGap = isOpenChannel
      ? (cavityConfig.endWallClearanceMm || 0.5 * cavityConfig.cavityWidthMm) - 0.5 * postXSpanDfm
      : 0.5 * (cavityConfig.cavityWidthMm - postXSpanDfm)
    const tapEdmGap =
      cavityConfig.portFace !== 'bottom_floor' &&
      cavityConfig.tapStyle === 'direct_tap' &&
      cavityConfig.tapConnectionStyle === 'integral_arm'
        ? cavityConfig.tapWallClearanceMm
        : 1.0
    const activeIrisWidths = effectiveIrisWidths.filter((w) => w > 1e-5)
    const minPitchEdmGap = isOpenChannel
      ? Math.min(...effectivePostSpacings.map((s) => s - postXSpanDfm))
      : Math.min(...activeIrisWidths, 0.5 * (cavityConfig.cavityWidthMm - postXSpanDfm))
    const worstEdmGap = Math.min(sideEdmGap, endEdmGap, tapEdmGap, minPitchEdmGap)
    if (worstEdmGap < 0.4 - 1e-4) {
      const fixTap = tapEdmGap < 0.4
      const fixSide = sideEdmGap < 0.4
      const fixEnd = endEdmGap < 0.4
      items.push({
        id: 'dfm_edm_01_prohibited',
        level: 'warn',
        text: `DFM-EDM-01 禁用: 最小线切割加工间隙 ${worstEdmGap.toFixed(2)} mm (<0.40 mm 红线)`,
        fixLabel: fixTap ? '放宽抽头间隙 ≥0.42mm' : '自动扩腔/收杆 ≥0.42mm',
        onFix: () => {
          const patch: Partial<CavityDesignConfig> = {}
          if (fixTap) {
            const nextTapClr = Math.max(0.42, cavityConfig.tapWallClearanceMm)
            patch.tapWallClearanceMm = nextTapClr
            patch.feedthroughPinProtrusionMm = Number(
              Math.max(cavityConfig.feedthroughPinProtrusionMm, nextTapClr + 0.55).toFixed(2),
            )
          }
          if (fixEnd && isOpenChannel) {
            patch.endWallClearanceMm = Math.max(
              Number((0.5 * postXSpanDfm + 0.45).toFixed(2)),
              cavityConfig.endWallClearanceMm ?? 0,
            )
          }
          if (fixSide || (!fixTap && !fixEnd)) {
            const minSafeCavW = Number((Math.max(postXSpanDfm, postYSpanDfm) + 0.9).toFixed(2))
            if (cavityConfig.cavityWidthMm < minSafeCavW) {
              patch.cavityWidthMm = minSafeCavW
            } else if (
              cavityConfig.postStyle === 'top_hat_disk' ||
              cavityConfig.postStyle === 'stepped_sir' ||
              cavityConfig.postStyle === 't_shaped_sir'
            ) {
              patch.topHatDiameterMm = Number(
                Math.max(cavityConfig.rodDiameterMm, cavityConfig.cavityWidthMm - 0.9).toFixed(2),
              )
            }
          }
          setCavityConfig(patch)
          notify('success', '已自动放宽最小线切割间隙至 Wire-EDM ≥ 0.42 mm 安全红线以上')
        },
      })
    }
    // Phase 1 Top-End Dielectric Loading DFM Rules (P1-10)
    if (
      cavityConfig.topDielEnabled &&
      cavityConfig.postStyle === 'straight_rod' &&
      cavityConfig.postCrossSection === 'circular'
    ) {
      const maxScrewDia = Math.max(
        cavityConfig.tuningScrewDiameterMm,
        ...effectiveTuningScrewDiameters,
      )
      const maxScrewDepth = Math.max(
        cavityConfig.tuningScrewDepthMm,
        ...(perScrewDepths ?? []),
      )
      const resolvedRodLens =
        perRodLengths && perRodLengths.length > 0
          ? perRodLengths.filter((v) => Number.isFinite(v) && v > 0)
          : effectiveRodLengths.length > 0
            ? effectiveRodLengths.filter((v) => Number.isFinite(v) && v > 0)
            : [cavityConfig.rodLengthMm]
      const maxRodLen =
        resolvedRodLens.length > 0
          ? Math.max(...resolvedRodLens)
          : cavityConfig.rodLengthMm
      const effDiel = resolveEffectiveTopDielectricDims({
        cfg: cavityConfig,
        cavityWidthMm: cavityConfig.cavityWidthMm,
        cavityHeightMm: cavityConfig.cavityHeightMm,
        rodDiameterMm: cavityConfig.rodDiameterMm,
        rodLengthMm: maxRodLen,
        tuningScrewDiameterMm: maxScrewDia,
        tuningScrewDepthMm: maxScrewDepth,
      })
      const isMmW = cavityConfig.cavityWidthMm < 5.0 || cavityConfig.cavityHeightMm < 5.0
      const minGapWarn = isMmW ? 0.12 : 0.3
      const rawTopGap = Math.max(0.05, cavityConfig.cavityHeightMm - maxRodLen)
      const trueAirGap = rawTopGap - effDiel.thicknessMm
      if (trueAirGap < minGapWarn - 1e-4) {
        const recT = Number(Math.max(0.2, rawTopGap - (isMmW ? 0.2 : 0.45)).toFixed(2))
        items.push({
          id: 'top_diel_tight_air_gap',
          level: 'warn',
          text: `顶端陶瓷环残余气隙仅 ${Math.max(0, trueAirGap).toFixed(2)} mm (<${minGapWarn.toFixed(2)} mm 高场击穿风险)`,
          fixLabel: `陶瓷减薄至 ${recT}mm`,
          onFix: () => {
            setCavityConfig({ topDielThicknessMm: recT })
            notify('success', `已将顶端陶瓷厚度调整为 ${recT} mm 以保留安全顶隙`)
          },
        })
      }
      const minBore = minPassThroughBoreMm(maxScrewDia, isMmW)
      const screwBlocked =
        effDiel.idMm <= 0.05
          ? maxScrewDepth > Math.max(0, trueAirGap - (isMmW ? 0.08 : 0.15)) + 1e-4
          : (maxScrewDepth > 0.05 ||
              maxScrewDepth > Math.max(0, trueAirGap - (isMmW ? 0.08 : 0.15)) + 1e-4) &&
            isTopDielectricScrewBlocked(effDiel.idMm, maxScrewDia, isMmW)
      if (screwBlocked) {
        const targetId = Number(
          Math.min(
            Math.max(0, effDiel.odMm - (isMmW ? 0.5 : 1.0)),
            Math.max(minBore, maxScrewDia + (isMmW ? 0.2 : 0.5)),
          ).toFixed(2),
        )
        const canWidenBore = targetId >= minBore - 1e-6
        items.push({
          id: 'top_diel_screw_interference',
          level: 'warn',
          text:
            effDiel.idMm <= 0.05
              ? `实心陶瓷片与调谐螺钉 (s=${maxScrewDepth.toFixed(2)}mm) 存在轴向干涉风险`
              : `陶瓷内孔 ID=${effDiel.idMm.toFixed(2)}mm 与调谐螺钉 Ø${maxScrewDia.toFixed(1)}mm 径向余量不足`,
          fixLabel: canWidenBore ? `扩内孔至 ${targetId}mm` : '螺钉置 0',
          onFix: () => {
            if (canWidenBore) {
              setCavityConfig({ topDielIdMm: targetId })
              notify('success', `已将陶瓷穿钉内孔扩至 ${targetId} mm`)
            } else {
              setCavityConfig({ tuningScrewDepthMm: 0 })
              setEmLiveTuneOverrides({ perScrewDepths: null })
              notify('success', '已将调谐螺钉归零以避免顶撞实心陶瓷片')
            }
          },
        })
      }
      if (effDiel.idMm > 0.05 && 0.5 * (effDiel.odMm - effDiel.idMm) < (isMmW ? 0.25 : 0.5)) {
        const minWallNeed = isMmW ? 0.35 : 0.65
        const recOd = Number(
          Math.min(cavityConfig.cavityWidthMm - (isMmW ? 0.5 : 1.1), effDiel.idMm + 2.0 * minWallNeed).toFixed(2),
        )
        items.push({
          id: 'top_diel_thin_ring_wall',
          level: 'warn',
          text: `陶瓷环径向壁厚仅 ${(0.5 * (effDiel.odMm - effDiel.idMm)).toFixed(2)} mm (烧结/装配易碎)`,
          fixLabel: recOd > effDiel.odMm ? `扩外径至 ${recOd}mm` : '增大腔宽+1mm',
          onFix: () => {
            if (recOd > effDiel.odMm) {
              setCavityConfig({ topDielOdMm: recOd })
              notify('success', `已将陶瓷环外径调至 ${recOd} mm 以满足径向壁厚强度`)
            } else {
              setCavityConfig({ cavityWidthMm: Number((cavityConfig.cavityWidthMm + 1.0).toFixed(2)) })
              notify('success', '已将腔宽增大 1.0 mm 为陶瓷环留出壁厚空间')
            }
          },
        })
      }
      const odWallClr = 0.5 * (cavityConfig.cavityWidthMm - effDiel.odMm)
      if (odWallClr < (isMmW ? 0.2 : 0.5)) {
        const recOd = Number(
          Math.max(effDiel.idMm + (isMmW ? 0.6 : 1.2), cavityConfig.cavityWidthMm - (isMmW ? 0.5 : 1.2)).toFixed(2),
        )
        items.push({
          id: 'top_diel_wall_clearance',
          level: 'warn',
          text: `陶瓷环外径距腔壁间隙仅 ${odWallClr.toFixed(2)} mm (装配过近)`,
          fixLabel: recOd < effDiel.odMm ? `缩外径至 ${recOd}mm` : '增大腔宽+1mm',
          onFix: () => {
            if (recOd < effDiel.odMm) {
              setCavityConfig({ topDielOdMm: recOd })
              notify('success', `已将陶瓷环外径收窄至 ${recOd} mm，确保装配安全侧隙`)
            } else {
              setCavityConfig({ cavityWidthMm: Number((cavityConfig.cavityWidthMm + 1.0).toFixed(2)) })
              notify('success', '已将腔宽增大 1.0 mm，确保陶瓷环装配侧隙')
            }
          },
        })
      }
    }
    return items
}
