import { useMemo } from 'react'
import type { EChartsOption } from 'echarts'
import { computeCoaxialDfmLint } from '../../lib/dfm/coaxialDfmLint'
import type { CouplingPairItem, MatrixTargets } from '../../lib/payloads/coaxialPayload'
import { resolveEffectiveTopDielectricDims } from '../../lib/payloads/coaxDielectric'
import type {
  CavityDesignConfig,
  EmLiveTuneOverrides,
} from '../../store/useFilterStore'
import type { FilterSpec, FrequencyResponse } from '../../types/filter'
import type { ResonatorUnit3DSpec } from '../ResonatorUnit3DViewer'
import type { DfmLintItem } from './DfmLintBar'
import {
  buildAutoAsmChartOption,
  buildAutoAsmConvOption,
  buildSmChartOption,
  buildStep1UnitChart,
  buildStep2QeChart,
  buildStep3CouplingChart,
} from './emCharts'
import type {
  AutoAsmJobStatus,
  CalibrationWizardData,
  SingleUnitSimData,
  SpaceMappingData,
  TapQeSweepData,
} from './emTypes'

export interface UseEmDerivedViewModelsArgs {
  spec: FilterSpec
  filterKind: CavityDesignConfig['filterKind']
  cavityConfig: CavityDesignConfig
  refMatrix: number[][] | null
  response: FrequencyResponse | null
  unitSim: SingleUnitSimData | null
  tapSweep: TapQeSweepData | null
  calData: CalibrationWizardData | null
  smData: SpaceMappingData | null
  autoAsmJob: AutoAsmJobStatus | null
  autoAsmTargetRl: number
  targetRl: number
  matrixTargets: MatrixTargets
  activeStep3Pair: CouplingPairItem | null
  step2PreviewPort: 'in' | 'out'
  isBoxGridLayout: boolean
  isCulDeSacLayout: boolean
  isCascadedTripletLayout: boolean
  isFoldedLayout: boolean
  isOpenChannel: boolean
  effectivePostSpacings: number[]
  effectiveIrisWidths: number[]
  effectiveIrisThicknesses: number[]
  effectiveIrisScrewDepths: number[]
  effectiveCrossDims: number[]
  effectiveCrossPens: number[]
  effectiveTuningScrewDiameters: number[]
  effectiveIrisScrewDiameters: number[]
  perScrewDepths: number[] | null
  perRodLengths: number[] | null
  perIrisWidths: number[] | null
  perIrisThicknesses: number[] | null
  perIrisScrewDepths: number[] | null
  overrideTapHeights: [number, number] | null
  perCrossPens: Record<string, number> | null | undefined
  perCrossWidths: Record<string, number> | null | undefined
  updateIrisScrewDiameter: (pairIdx0: number, nextDiam: number | null) => void
  setCavityConfig: (patch: Partial<CavityDesignConfig>) => void
  setEmLiveTuneOverrides: (patch: Partial<EmLiveTuneOverrides>) => void
  notify: (kind: 'info' | 'success' | 'warning' | 'error', title: string, detail?: string) => void
}

/**
 * Pure memoized view-models for the EM workbench:
 * - Step 1/2/3/SM/Auto-ASM/Target ECharts options
 * - Step 1/2/3 interactive 3D resonator unit specs
 * - Real-time coaxial DFM lint rules
 */
export function useEmDerivedViewModels(args: UseEmDerivedViewModelsArgs) {
  const {
    spec,
    filterKind,
    cavityConfig,
    refMatrix,
    response,
    unitSim,
    tapSweep,
    calData,
    smData,
    autoAsmJob,
    autoAsmTargetRl,
    targetRl,
    matrixTargets,
    activeStep3Pair,
    step2PreviewPort,
    isBoxGridLayout,
    isCulDeSacLayout,
    isCascadedTripletLayout,
    isFoldedLayout,
    isOpenChannel,
    effectivePostSpacings,
    effectiveIrisWidths,
    effectiveIrisThicknesses,
    effectiveIrisScrewDepths,
    effectiveCrossDims,
    effectiveCrossPens,
    effectiveTuningScrewDiameters,
    effectiveIrisScrewDiameters,
    perScrewDepths,
    perRodLengths,
    perIrisWidths,
    perIrisThicknesses,
    perIrisScrewDepths,
    overrideTapHeights,
    perCrossPens,
    perCrossWidths,
    updateIrisScrewDiameter,
    setCavityConfig,
    setEmLiveTuneOverrides,
    notify,
  } = args

  const step1UnitChart = useMemo(
    () => buildStep1UnitChart(unitSim, spec.center_freq_mhz),
    [unitSim, spec.center_freq_mhz],
  )

  const step2QeChart = useMemo(() => {
    const currentX =
      cavityConfig.tapStyle === 'direct_tap'
        ? cavityConfig.tapHeightInMm
        : cavityConfig.tapStyle === 'capacitive_probe'
          ? cavityConfig.probeGapMm
          : cavityConfig.loopAreaMm2
    return buildStep2QeChart(tapSweep, currentX)
  }, [
    tapSweep,
    cavityConfig.tapStyle,
    cavityConfig.tapHeightInMm,
    cavityConfig.probeGapMm,
    cavityConfig.loopAreaMm2,
  ])

  const activePairUsesCrossStyle = Boolean(
    activeStep3Pair &&
      (isBoxGridLayout || isCulDeSacLayout || isCascadedTripletLayout
        ? activeStep3Pair.isNegative
        : activeStep3Pair.isCross),
  )

  const step3CouplingChart = useMemo(
    () =>
      buildStep3CouplingChart(
        calData,
        cavityConfig.cavityWidthMm,
        activeStep3Pair,
        isOpenChannel ? 'open_channel' : 'iris_septum',
        activePairUsesCrossStyle ||
          cavityConfig.crossCouplingStyle === 'interdigital_inline' ||
          cavityConfig.crossCouplingStyle === 'coupling_screw_window'
          ? cavityConfig.crossCouplingStyle
          : 'inductive_iris',
      ),
    [
      calData,
      cavityConfig.cavityWidthMm,
      activeStep3Pair,
      activePairUsesCrossStyle,
      isOpenChannel,
      cavityConfig.crossCouplingStyle,
    ],
  )

  const smChartOption = useMemo(() => buildSmChartOption(smData), [smData])

  const autoAsmChartOption = useMemo(
    () => buildAutoAsmChartOption(autoAsmJob),
    [autoAsmJob],
  )

  const autoAsmConvOption = useMemo(
    () => buildAutoAsmConvOption(autoAsmJob, autoAsmTargetRl, smData, targetRl),
    [autoAsmJob, autoAsmTargetRl, smData, targetRl],
  )

  const step1Unit3DSpec = useMemo<ResonatorUnit3DSpec>(() => {
    const isMmwUnit = cavityConfig.cavityWidthMm < 5 || cavityConfig.cavityHeightMm < 5
    const baseGap = Math.max(isMmwUnit ? 0.12 : 0.3, cavityConfig.cavityHeightMm - cavityConfig.rodLengthMm)
    const effUnitXs = isOpenChannel ? 'square' : cavityConfig.crossSection
    const tdEff = resolveEffectiveTopDielectricDims({
      cfg: cavityConfig,
      cavityWidthMm: cavityConfig.cavityWidthMm,
      cavityHeightMm: cavityConfig.cavityHeightMm,
      rodDiameterMm: cavityConfig.rodDiameterMm,
      rodLengthMm: cavityConfig.rodLengthMm,
      tuningScrewDiameterMm: cavityConfig.tuningScrewDiameterMm,
      tuningScrewDepthMm: cavityConfig.tuningScrewDepthMm,
    })
    const topDielActive =
      tdEff.enabled &&
      cavityConfig.postStyle === 'straight_rod' &&
      cavityConfig.postCrossSection === 'circular'
    return {
      kind: 'coaxial',
      material: cavityConfig.material,
      resonator_material: cavityConfig.resonatorMaterial,
      screw_material: cavityConfig.screwMaterial,
      cross_section: effUnitXs,
      cavity_corner_radius_mm: effUnitXs === 'square' ? cavityConfig.cavityCornerRadiusMm : 0.0,
      post_cross_section:
        cavityConfig.postStyle === 't_shaped_sir' ? 'square' : cavityConfig.postCrossSection,
      post_style: cavityConfig.postStyle,
      outer_diameter_mm: cavityConfig.cavityWidthMm,
      inner_diameter_mm: cavityConfig.rodDiameterMm,
      rod_length_mm: cavityConfig.rodLengthMm,
      cavity_height_mm: Math.max(
        cavityConfig.cavityHeightMm,
        cavityConfig.rodLengthMm + (isMmwUnit ? 0.15 : 0.4),
      ),
      wallThicknessMm: cavityConfig.wallThicknessMm,
      coverThicknessMm: cavityConfig.coverThicknessMm ?? undefined,
      sideWallThicknessMm: cavityConfig.sideWallThicknessMm ?? undefined,
      portWallThicknessMm: cavityConfig.portWallThicknessMm ?? undefined,
      tuning_gap_mm: Math.max(isMmwUnit ? 0.1 : 0.15, baseGap - cavityConfig.tuningScrewDepthMm),
      tuning_screw_depth_mm: Math.max(0, cavityConfig.tuningScrewDepthMm),
      tuning_screw_diameter_mm: cavityConfig.tuningScrewDiameterMm,
      top_hat_diameter_mm: cavityConfig.topHatDiameterMm,
      top_hat_thickness_mm: cavityConfig.topHatThicknessMm,
      hollow_bore_diameter_mm: cavityConfig.hollowBoreDiameterMm,
      hollow_bore_depth_mm: cavityConfig.hollowBoreDepthMm,
      top_diel_enabled: topDielActive,
      top_diel_od_mm: topDielActive ? tdEff.odMm : undefined,
      top_diel_id_mm: topDielActive ? tdEff.idMm : undefined,
      top_diel_thickness_mm: topDielActive ? tdEff.thicknessMm : undefined,
      top_diel_er: topDielActive ? tdEff.er : undefined,
      f_res_mhz: unitSim?.f_res_mhz,
      unloaded_q: unitSim?.unloaded_q,
      mode_label: unitSim?.mode_label,
    }
  }, [cavityConfig, isOpenChannel, unitSim])

  const step2Unit3DSpec = useMemo<ResonatorUnit3DSpec>(() => {
    const activeTapH =
      step2PreviewPort === 'out'
        ? (overrideTapHeights?.[1] ?? cavityConfig.tapHeightOutMm)
        : (overrideTapHeights?.[0] ?? cavityConfig.tapHeightInMm)
    const activePortH =
      step2PreviewPort === 'out' ? cavityConfig.portHeightOutMm : cavityConfig.portHeightInMm
    const portResIdx =
      step2PreviewPort === 'out' ? Math.max(0, matrixTargets.order - 1) : 0
    const portRodLen =
      perRodLengths && Number.isFinite(perRodLengths[portResIdx])
        ? perRodLengths[portResIdx]
        : step1Unit3DSpec.rod_length_mm
    const portScrewDepth =
      perScrewDepths && Number.isFinite(perScrewDepths[portResIdx])
        ? perScrewDepths[portResIdx]
        : step1Unit3DSpec.tuning_screw_depth_mm
    return {
      ...step1Unit3DSpec,
      rod_length_mm: portRodLen,
      tuning_screw_depth_mm: portScrewDepth,
      tap_style: cavityConfig.tapStyle,
      port_face: cavityConfig.portFace,
      tap_height_mm: activeTapH,
      port_height_mm: cavityConfig.portFace === 'bottom_floor' ? undefined : activePortH,
      probe_gap_mm: cavityConfig.probeGapMm,
      loop_area_mm2: cavityConfig.loopAreaMm2,
      wallThicknessMm: cavityConfig.wallThicknessMm,
      coverThicknessMm: cavityConfig.coverThicknessMm ?? undefined,
      sideWallThicknessMm: cavityConfig.sideWallThicknessMm ?? undefined,
      portWallThicknessMm: cavityConfig.portWallThicknessMm ?? undefined,
      feedthroughPreset: cavityConfig.feedthroughPreset,
      feedthroughPinDiameterMm: cavityConfig.feedthroughPinDiameterMm,
      feedthroughDielDiameterMm: cavityConfig.feedthroughDielDiameterMm,
      feedthroughSleeveDiameterMm: cavityConfig.feedthroughSleeveDiameterMm,
      feedthroughDielectric: cavityConfig.feedthroughDielectric,
      feedthroughPinProtrusionMm: cavityConfig.feedthroughPinProtrusionMm,
      tapConnectionStyle: cavityConfig.tapConnectionStyle,
      tapArmWidthMm: cavityConfig.tapArmWidthMm,
      tapArmThicknessMm: cavityConfig.tapArmThicknessMm,
      tapWallClearanceMm: cavityConfig.tapWallClearanceMm,
    }
  }, [
    step1Unit3DSpec,
    step2PreviewPort,
    overrideTapHeights,
    perRodLengths,
    perScrewDepths,
    matrixTargets.order,
    cavityConfig.tapStyle,
    cavityConfig.portFace,
    cavityConfig.tapHeightInMm,
    cavityConfig.tapHeightOutMm,
    cavityConfig.portHeightInMm,
    cavityConfig.portHeightOutMm,
    cavityConfig.probeGapMm,
    cavityConfig.loopAreaMm2,
    cavityConfig.wallThicknessMm,
    cavityConfig.coverThicknessMm,
    cavityConfig.sideWallThicknessMm,
    cavityConfig.portWallThicknessMm,
    cavityConfig.feedthroughPreset,
    cavityConfig.feedthroughPinDiameterMm,
    cavityConfig.feedthroughDielDiameterMm,
    cavityConfig.feedthroughSleeveDiameterMm,
    cavityConfig.feedthroughDielectric,
    cavityConfig.feedthroughPinProtrusionMm,
    cavityConfig.tapConnectionStyle,
    cavityConfig.tapArmWidthMm,
    cavityConfig.tapArmThicknessMm,
    cavityConfig.tapWallClearanceMm,
  ])

  const activeStep3PairKey = activeStep3Pair ? `${activeStep3Pair.i}-${activeStep3Pair.j}` : ''

  const activeStep3IrisW = activeStep3Pair
    ? activeStep3Pair.isCross
      ? (perCrossWidths && Number.isFinite(perCrossWidths[activeStep3PairKey])
          ? perCrossWidths[activeStep3PairKey]
          : effectiveCrossDims[activeStep3Pair.indexInGroup] ?? 5.0)
      : (!isOpenChannel &&
          perIrisWidths &&
          Number.isFinite(perIrisWidths[activeStep3Pair.indexInGroup])
          ? perIrisWidths[activeStep3Pair.indexInGroup]
          : effectiveIrisWidths[activeStep3Pair.indexInGroup] ?? 9.0)
    : 9.0

  const activeStep3IrisScrewDepth = activeStep3Pair
    ? activePairUsesCrossStyle
      ? cavityConfig.crossCouplingStyle === 'coupling_screw_window'
        ? Math.max(1.5, cavityConfig.irisCouplingScrewDepthMm)
        : 0.0
      : activeStep3Pair.isCross
        ? cavityConfig.irisCouplingScrewDepthMm
        : (perIrisScrewDepths &&
            Number.isFinite(perIrisScrewDepths[activeStep3Pair.indexInGroup])
            ? perIrisScrewDepths[activeStep3Pair.indexInGroup]
            : effectiveIrisScrewDepths[activeStep3Pair.indexInGroup] ??
              cavityConfig.irisCouplingScrewDepthMm)
    : cavityConfig.irisCouplingScrewDepthMm

  const activeStep3IrisT = activeStep3Pair
    ? activeStep3Pair.isCross
      ? isBoxGridLayout || isCulDeSacLayout || isCascadedTripletLayout
        ? cavityConfig.irisThicknessMm
        : isFoldedLayout
          ? (perIrisThicknesses?.[Math.floor(matrixTargets.order / 2) - 1] ??
              effectiveIrisThicknesses[Math.floor(matrixTargets.order / 2) - 1] ??
              cavityConfig.irisThicknessMm)
          : cavityConfig.irisThicknessMm
      : isBoxGridLayout
        ? (perIrisThicknesses?.[0] ?? effectiveIrisThicknesses[0] ?? cavityConfig.irisThicknessMm)
        : (perIrisThicknesses?.[activeStep3Pair.indexInGroup] ??
            effectiveIrisThicknesses[activeStep3Pair.indexInGroup] ??
            cavityConfig.irisThicknessMm)
    : cavityConfig.irisThicknessMm

  const activeStep3CrossPen =
    activeStep3Pair && activePairUsesCrossStyle
      ? (perCrossPens && Number.isFinite(perCrossPens[activeStep3PairKey])
          ? perCrossPens[activeStep3PairKey]
          : activeStep3Pair.isCross
            ? effectiveCrossPens[activeStep3Pair.indexInGroup] ?? 2.8
            : cavityConfig.crossProbePensByPair?.[activeStep3PairKey] ?? 2.8)
      : undefined

  const dfmLintItems = useMemo<DfmLintItem[]>(
    () =>
      computeCoaxialDfmLint({
        filterKind,
        cavityConfig,
        isOpenChannel,
        effectivePostSpacings,
        effectiveIrisWidths,
        effectiveIrisThicknesses,
        effectiveIrisScrewDepths,
        effectiveCrossDims,
        effectiveTuningScrewDiameters,
        effectiveIrisScrewDiameters,
        perScrewDepths,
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
      }),
    [
      filterKind,
      cavityConfig,
      isOpenChannel,
      effectivePostSpacings,
      effectiveIrisWidths,
      effectiveIrisThicknesses,
      effectiveIrisScrewDepths,
      effectiveCrossDims,
      effectiveTuningScrewDiameters,
      effectiveIrisScrewDiameters,
      perScrewDepths,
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
    ],
  )

  const step3Dual3DSpec = useMemo<ResonatorUnit3DSpec>(() => {
    const rPost =
      cavityConfig.postStyle === 'top_hat_disk' || cavityConfig.postStyle === 'stepped_sir'
        ? Math.max(0.5 * cavityConfig.rodDiameterMm, 0.5 * cavityConfig.topHatDiameterMm)
        : 0.5 * cavityConfig.rodDiameterMm
    const derivedFlyGap =
      activeStep3CrossPen !== undefined
        ? Math.max(0.35, 0.5 * cavityConfig.cavityWidthMm - rPost - activeStep3CrossPen)
        : cavityConfig.probeGapMm
    const activeStep3IrisScrewDia =
      activeStep3Pair && !activeStep3Pair.isCross
        ? effectiveIrisScrewDiameters[activeStep3Pair.indexInGroup] ??
          cavityConfig.irisScrewDiameterMm ??
          cavityConfig.tuningScrewDiameterMm
        : cavityConfig.irisScrewDiameterMm ?? cavityConfig.tuningScrewDiameterMm
    const activeStep3PostSpacing =
      activeStep3Pair && !activeStep3Pair.isCross
        ? (isOpenChannel &&
            perIrisWidths &&
            Number.isFinite(perIrisWidths[activeStep3Pair.indexInGroup])
            ? perIrisWidths[activeStep3Pair.indexInGroup]
            : effectivePostSpacings[activeStep3Pair.indexInGroup] ??
              cavityConfig.cavityWidthMm * 1.05)
        : cavityConfig.cavityWidthMm * 1.05
    const idxLeft = activeStep3Pair ? Math.max(0, activeStep3Pair.i - 1) : 0
    const idxRight = activeStep3Pair ? Math.max(0, activeStep3Pair.j - 1) : 1
    const leftRodLen =
      perRodLengths && Number.isFinite(perRodLengths[idxLeft])
        ? perRodLengths[idxLeft]
        : step1Unit3DSpec.rod_length_mm
    const rightRodLen =
      perRodLengths && Number.isFinite(perRodLengths[idxRight])
        ? perRodLengths[idxRight]
        : step1Unit3DSpec.rod_length_mm
    const leftScrewD =
      perScrewDepths && Number.isFinite(perScrewDepths[idxLeft])
        ? perScrewDepths[idxLeft]
        : step1Unit3DSpec.tuning_screw_depth_mm
    const rightScrewD =
      perScrewDepths && Number.isFinite(perScrewDepths[idxRight])
        ? perScrewDepths[idxRight]
        : step1Unit3DSpec.tuning_screw_depth_mm
    return {
      ...step1Unit3DSpec,
      kind: 'coaxial_dual_iris',
      rod_length_mm: leftRodLen,
      right_rod_length_mm: rightRodLen,
      tuning_screw_depth_mm: leftScrewD,
      right_tuning_screw_depth_mm: rightScrewD,
      channel_mode: isOpenChannel ? 'open_channel' : 'iris_septum',
      post_spacing_mm: activeStep3PostSpacing,
      wallThicknessMm: cavityConfig.wallThicknessMm,
      coverThicknessMm: cavityConfig.coverThicknessMm ?? undefined,
      sideWallThicknessMm: cavityConfig.sideWallThicknessMm ?? undefined,
      portWallThicknessMm: cavityConfig.portWallThicknessMm ?? undefined,
      feedthroughPreset: cavityConfig.feedthroughPreset,
      feedthroughPinDiameterMm: cavityConfig.feedthroughPinDiameterMm,
      feedthroughDielDiameterMm: cavityConfig.feedthroughDielDiameterMm,
      iris_width_mm: activeStep3IrisW,
      iris_thickness_mm: isOpenChannel ? 0 : activeStep3IrisT,
      iris_screw_diameter_mm: activeStep3IrisScrewDia,
      iris_coupling_screw_depth_mm: isOpenChannel ? 0 : activeStep3IrisScrewDepth,
      probe_gap_mm: derivedFlyGap,
      cross_pen_mm: activeStep3CrossPen,
      cross_coupling_style:
        activePairUsesCrossStyle ||
        cavityConfig.crossCouplingStyle === 'interdigital_inline' ||
        cavityConfig.crossCouplingStyle === 'coupling_screw_window'
          ? cavityConfig.crossCouplingStyle
          : 'inductive_iris',
      coupling_label: activeStep3Pair
        ? `M[${activeStep3Pair.i},${activeStep3Pair.j}] · k=${activeStep3Pair.kVal.toFixed(4)} (${activeStep3Pair.bwMhz.toFixed(1)} MHz)`
        : '主耦合窗口',
    }
  }, [
    step1Unit3DSpec,
    isOpenChannel,
    perIrisWidths,
    perRodLengths,
    perScrewDepths,
    effectivePostSpacings,
    activeStep3IrisW,
    activeStep3IrisScrewDepth,
    activeStep3IrisT,
    activeStep3CrossPen,
    cavityConfig.wallThicknessMm,
    cavityConfig.coverThicknessMm,
    cavityConfig.sideWallThicknessMm,
    cavityConfig.portWallThicknessMm,
    cavityConfig.feedthroughPreset,
    cavityConfig.feedthroughPinDiameterMm,
    cavityConfig.feedthroughDielDiameterMm,
    cavityConfig.cavityWidthMm,
    cavityConfig.rodDiameterMm,
    cavityConfig.topHatDiameterMm,
    cavityConfig.postStyle,
    cavityConfig.probeGapMm,
    cavityConfig.crossCouplingStyle,
    cavityConfig.irisScrewDiameterMm,
    cavityConfig.tuningScrewDiameterMm,
    effectiveIrisScrewDiameters,
    activeStep3Pair,
    activePairUsesCrossStyle,
  ])

  const fullFilterTargetChartOption = useMemo<EChartsOption | null>(() => {
    if (!response || !response.freq_mhz?.length) return null
    const f = response.freq_mhz
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
      },
      legend: {
        top: 2,
        textStyle: { color: '#94a3b8', fontSize: 10 },
      },
      grid: { left: 46, right: 16, top: 26, bottom: 28 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        nameLocation: 'middle',
        nameGap: 18,
        nameTextStyle: { color: '#94a3b8', fontSize: 10 },
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        min: -70,
        max: 2,
        name: 'dB',
        nameGap: 8,
        nameTextStyle: { color: '#94a3b8', fontSize: 10 },
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        {
          name: '理想目标 S11 (dB)',
          type: 'line',
          showSymbol: false,
          data: f.map((x, i) => [x, response.s11_db[i]]),
          lineStyle: { color: '#38bdf8', width: 1.6, type: 'dashed' },
          itemStyle: { color: '#38bdf8' },
        },
        {
          name: '理想目标 S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: f.map((x, i) => [x, response.s21_db[i]]),
          lineStyle: { color: '#34d399', width: 1.8 },
          itemStyle: { color: '#34d399' },
        },
      ],
    }
  }, [response])

  return {
    step1UnitChart,
    step2QeChart,
    step3CouplingChart,
    smChartOption,
    autoAsmChartOption,
    autoAsmConvOption,
    step1Unit3DSpec,
    step2Unit3DSpec,
    step3Dual3DSpec,
    dfmLintItems,
    fullFilterTargetChartOption,
  }
}
