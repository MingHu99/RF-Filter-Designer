import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { computeMaxSafeScrewDepth, isMirrorSymmetricMatrix } from '../../lib/cavityTelemetry'
import { computeCoaxialDfmLint } from '../../lib/dfm/coaxialDfmLint'
import { computeCavityPreviewSignature } from '../../lib/emPreviewSignature'
import {
  resolveEffectiveTopDielectricDims,
  serializeTopDielectricPayload,
} from '../../lib/payloads/coaxDielectric'
import {
  buildCoaxialGeometryPayload,
  computeMatrixTargets,
  deriveCoaxialEffectiveParams,
} from '../../lib/payloads/coaxialPayload'
import {
  buildPlanarOrWaveguideExportPayload,
  isPlanarLpfKind,
} from '../../lib/payloads/planarAndWaveguidePayload'
import {
  type CavityDesignConfig,
  computeDesignFingerprint,
  isOriginSigFresh,
  useFilterStore,
} from '../../store/useFilterStore'
import type { Filter3DSceneData } from '../Filter3DViewer'
import type { DfmLintItem } from './DfmLintBar'
import {
  type CalibrationWizardData,
  type CncTolResult,
  type LiveTuneState,
  type SingleUnitSimData,
  type SpaceMappingData,
  type SpaceMappingIter,
  type TapQeSweepData,
} from './emTypes'
import { useContainerWidth, useResizablePane } from '../ui/SplitResizer'
import { useEmDerivedViewModels } from './useEmDerivedViewModels'
import { useEmHfssAndExportActions } from './useEmHfssAndExportActions'
import { useEmStageCalibration } from './useEmStageCalibration'

interface LiveCouplingBaselineSnapshot {
  irisWidthsByPair: Record<string, number>
  postSpacingsByPair: Record<string, number>
  irisThicknessesByPair: Record<string, number>
  irisHeightsByPair: Record<string, number>
  irisScrewDepthsByPair: Record<string, number>
  irisCouplingScrewDepthMm: number
  crossProbePensByPair: Record<string, number>
}

function cloneCouplingMaps(cfg: CavityDesignConfig): LiveCouplingBaselineSnapshot {
  return {
    irisWidthsByPair: { ...(cfg.irisWidthsByPair ?? {}) },
    postSpacingsByPair: { ...(cfg.postSpacingsByPair ?? {}) },
    irisThicknessesByPair: { ...(cfg.irisThicknessesByPair ?? {}) },
    irisHeightsByPair: { ...(cfg.irisHeightsByPair ?? {}) },
    irisScrewDepthsByPair: { ...(cfg.irisScrewDepthsByPair ?? {}) },
    irisCouplingScrewDepthMm: cfg.irisCouplingScrewDepthMm,
    crossProbePensByPair: { ...(cfg.crossProbePensByPair ?? {}) },
  }
}

export function useEmWorkbenchController(isActiveVisible: boolean) {
  const {
    spec,
    activeStage,
    setActiveStage,
    setActiveTab,
    setReliabilitySubMode,
    physViewportMode,
    setPhysViewportMode,
    exportProjectJson,
    exportTouchstone,
    goldenResult,
    response,
    activeMatrix,
    cavityConfig,
    setCavityConfig,
    resetCavityConfigFromSpec,
    wizardStep,
    setWizardStep,
    targetRl,
    setTargetRl,
    maxIters,
    setMaxIters,
    emUnitSim,
    setEmUnitSim,
    emTapSweep,
    setEmTapSweep,
    emCalData,
    setEmCalData,
    emSmData,
    emSmDataOriginSig,
    setEmSmData,
    planarAsmConverged,
    planarAsmConvergedOriginSig,
    emSceneData,
    setEmSceneData,
    emCncTolData,
    setEmCncTolData,
    emLiveTuneOverrides,
    emLiveTuneOverridesOriginSig,
    setEmLiveTuneOverrides,
    clearEmLiveTuneOverrides,
    symTuneLock,
    setSymTuneLock,
    hfssHalfSymmetry,
    setHfssHalfSymmetry,
    cmeAppliedIndices,
    cmeRecommendedDepths,
    setHoveredResonatorIdx,
    coTuneSplitOpen,
    tuningTimeline,
    activeTimelineId,
    recordTuningRound,
    restoreTuningRound,
    pendingExportAction,
    clearPendingExportAction,
    pendingHfssAction,
    clearPendingHfssAction,
    hfssDrawerOpen,
    setHfssDrawerOpen,
    setHfssPillStatus,
    clearStageStale,
    projectImportNonce,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      activeStage: s.activeStage,
      setActiveStage: s.setActiveStage,
      setActiveTab: s.setActiveTab,
      setReliabilitySubMode: s.setReliabilitySubMode,
      physViewportMode: s.physViewportMode,
      setPhysViewportMode: s.setPhysViewportMode,
      exportProjectJson: s.exportProjectJson,
      exportTouchstone: s.exportTouchstone,
      goldenResult: s.goldenResult,
      // Gate 60fps WS response updates while the EM workbench keep-alive tab is hidden
      response: isActiveVisible ? s.response : null,
      activeMatrix: s.activeMatrix,
      cavityConfig: s.cavityConfig,
      setCavityConfig: s.setCavityConfig,
      resetCavityConfigFromSpec: s.resetCavityConfigFromSpec,
      wizardStep: s.emWizardStep,
      setWizardStep: s.setEmWizardStep,
      targetRl: s.emTargetRl,
      setTargetRl: s.setEmTargetRl,
      maxIters: s.emMaxIters,
      setMaxIters: s.setEmMaxIters,
      emUnitSim: s.emUnitSim,
      setEmUnitSim: s.setEmUnitSim,
      emTapSweep: s.emTapSweep,
      setEmTapSweep: s.setEmTapSweep,
      emCalData: s.emCalData,
      setEmCalData: s.setEmCalData,
      emSmData: s.emSmData,
      emSmDataOriginSig: s.emSmDataOriginSig,
      setEmSmData: s.setEmSmData,
      planarAsmConverged: s.planarAsmConverged,
      planarAsmConvergedOriginSig: s.planarAsmConvergedOriginSig,
      emSceneData: s.emSceneData,
      setEmSceneData: s.setEmSceneData,
      emCncTolData: s.emCncTolData,
      setEmCncTolData: s.setEmCncTolData,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      emLiveTuneOverridesOriginSig: s.emLiveTuneOverridesOriginSig,
      setEmLiveTuneOverrides: s.setEmLiveTuneOverrides,
      clearEmLiveTuneOverrides: s.clearEmLiveTuneOverrides,
      symTuneLock: s.symTuneLock,
      setSymTuneLock: s.setSymTuneLock,
      hfssHalfSymmetry: s.hfssHalfSymmetry,
      setHfssHalfSymmetry: s.setHfssHalfSymmetry,
      cmeAppliedIndices: s.cmeAppliedIndices,
      cmeRecommendedDepths: s.cmeRecommendedDepths,
      setHoveredResonatorIdx: s.setHoveredResonatorIdx,
      coTuneSplitOpen: s.coTuneSplitOpen,
      tuningTimeline: s.tuningTimeline,
      activeTimelineId: s.activeTimelineId,
      recordTuningRound: s.recordTuningRound,
      restoreTuningRound: s.restoreTuningRound,
      pendingExportAction: s.pendingExportAction,
      clearPendingExportAction: s.clearPendingExportAction,
      pendingHfssAction: s.pendingHfssAction,
      clearPendingHfssAction: s.clearPendingHfssAction,
      hfssDrawerOpen: s.hfssDrawerOpen,
      setHfssDrawerOpen: s.setHfssDrawerOpen,
      setHfssPillStatus: s.setHfssPillStatus,
      clearStageStale: s.clearStageStale,
      projectImportNonce: s.projectImportNonce,
      notify: s.notify,
    })),
  )

  const unitSim = emUnitSim as SingleUnitSimData | null
  const setUnitSim = useCallback(
    (d: SingleUnitSimData | null) => setEmUnitSim(d as unknown as Record<string, unknown> | null),
    [setEmUnitSim],
  )
  const tapSweep = emTapSweep as TapQeSweepData | null
  const setTapSweep = useCallback(
    (d: TapQeSweepData | null) => setEmTapSweep(d as unknown as Record<string, unknown> | null),
    [setEmTapSweep],
  )
  const calData = emCalData as CalibrationWizardData | null
  const setCalData = useCallback(
    (d: CalibrationWizardData | null) => setEmCalData(d as unknown as Record<string, unknown> | null),
    [setEmCalData],
  )
  const currentDesignFingerprint = useMemo(
    () => computeDesignFingerprint(spec, activeMatrix),
    [spec, activeMatrix],
  )
  const freshEmSmData = useMemo(
    () =>
      isOriginSigFresh(emSmDataOriginSig, currentDesignFingerprint) ? emSmData : null,
    [emSmData, emSmDataOriginSig, currentDesignFingerprint],
  )
  const freshPlanarAsmConverged = useMemo(
    () =>
      isOriginSigFresh(planarAsmConvergedOriginSig, currentDesignFingerprint)
        ? planarAsmConverged
        : null,
    [planarAsmConverged, planarAsmConvergedOriginSig, currentDesignFingerprint],
  )
  const freshEmLiveTuneOverrides = useMemo(
    () =>
      isOriginSigFresh(emLiveTuneOverridesOriginSig, currentDesignFingerprint)
        ? emLiveTuneOverrides
        : {
            perScrewDepths: null,
            perRodLengths: null,
            perIrisWidths: null,
            perIrisHeights: null,
            perIrisThicknesses: null,
            perIrisScrewDepths: null,
            overrideTapHeights: null,
            perCrossPens: null,
            perCrossWidths: null,
          },
    [emLiveTuneOverrides, emLiveTuneOverridesOriginSig, currentDesignFingerprint],
  )
  const smData = freshEmSmData as SpaceMappingData | null
  const setSmData = useCallback(
    (d: SpaceMappingData | null) => setEmSmData(d as unknown as Record<string, unknown> | null),
    [setEmSmData],
  )
  const sceneData = emSceneData as Filter3DSceneData | null
  const setSceneData = useCallback(
    (d: Filter3DSceneData | null) => setEmSceneData(d as unknown as Record<string, unknown> | null),
    [setEmSceneData],
  )

  const [step2PreviewPort, setStep2PreviewPort] = useState<'in' | 'out'>('in')
  const [step2VpMode, setStep2VpMode] = useState<'2d' | '3d'>('2d')
  const [rackTab, setRackTab] = useState<'freq' | 'iris' | 'geom'>('freq')

  const refMatrix = goldenResult?.matrix ?? activeMatrix
  const filterKind = cavityConfig.filterKind

  const [bridgeStatus, setBridgeStatus] = useState<{ reachable: boolean; solvers: string[] }>({
    reachable: false,
    solvers: ['surrogate_em'],
  })

  const [selectedPairKey, setSelectedPairKey] = useState<string | null>(null)
  const pendingRollbackRefreshRef = useRef<boolean>(false)

  // Step 4-5 live per-cavity tuning rack overrides (persisted in useFilterStore so CME & 3D stay 100% synced)
  const {
    perScrewDepths,
    perRodLengths,
    perIrisWidths,
    perIrisThicknesses,
    perIrisScrewDepths,
    overrideTapHeights,
    perCrossPens,
    perCrossWidths,
  } = freshEmLiveTuneOverrides
  const setPerScrewDepths = (v: number[] | null) => setEmLiveTuneOverrides({ perScrewDepths: v })
  const setPerRodLengths = (v: number[] | null) => setEmLiveTuneOverrides({ perRodLengths: v })
  const setPerIrisWidths = (v: number[] | null) => setEmLiveTuneOverrides({ perIrisWidths: v })
  const setPerIrisScrewDepths = (v: number[] | null) =>
    setEmLiveTuneOverrides({ perIrisScrewDepths: v })
  const setPerCrossPens = (v: Record<string, number> | null) =>
    setEmLiveTuneOverrides({ perCrossPens: v })
  const setPerCrossWidths = (v: Record<string, number> | null) =>
    setEmLiveTuneOverrides({ perCrossWidths: v })
  const setOverrideTapHeights = (v: [number, number] | null) =>
    setEmLiveTuneOverrides({ overrideTapHeights: v })
  const [pairedScrewView, setPairedScrewView] = useState<boolean>(true)
  const [timelineExpanded, setTimelineExpanded] = useState<boolean>(false)

  // Stage ② / ③ layout tabs & transient busy states
  const [hfssManualPipeOpen, setHfssManualPipeOpen] = useState<boolean>(false)
  const [hfssRightView, setHfssRightView] = useState<'convergence' | 'assembly_3d'>('convergence')
  const [stage2CalTab, setStage2CalTab] = useState<'unit' | 'qe' | 'coupling'>('coupling')
  const [stage2Tab3Sub, setStage2Tab3Sub] = useState<'screws' | 'iris'>('screws')
  const cncTolResult = emCncTolData as CncTolResult | null
  const setCncTolResult = useCallback(
    (d: CncTolResult | null) => setEmCncTolData(d as unknown as Record<string, unknown> | null),
    [setEmCncTolData],
  )
  const [bottomChartMode, setBottomChartMode] = useState<'auto' | 'asm'>('auto')
  const tuneDebounceRef = useRef<number | null>(null)
  const previewAbortRef = useRef<AbortController | null>(null)
  const smAbortRef = useRef<AbortController | null>(null)
  const smEpochRef = useRef<number>(0)
  const [previewBusy, setPreviewBusy] = useState<boolean>(false)
  const [asmBusy, setAsmBusy] = useState<boolean>(false)
  const loading = previewBusy || asmBusy
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    return () => {
      if (tuneDebounceRef.current !== null) window.clearTimeout(tuneDebounceRef.current)
      previewAbortRef.current?.abort()
      smAbortRef.current?.abort()
    }
  }, [])

  // Invalidate any in-flight Space Mapping request when order / matrix / filter family / project changes
  useEffect(() => {
    smEpochRef.current += 1
    smAbortRef.current?.abort()
    smAbortRef.current = null
    setAsmBusy(false)
  }, [refMatrix, filterKind, spec.order, projectImportNonce])

  useEffect(() => {
    void fetch('/api/v1/em/health')
      .then((r) => r.json())
      .then((env) => {
        if (env.ok && env.data) {
          const solversObj = (env.data.bridge_health?.solvers ?? env.data.local_solvers ?? {}) as Record<
            string,
            { available?: boolean }
          >
          const avail = Object.entries(solversObj)
            .filter(([, v]) => v?.available)
            .map(([k]) => k)
          setBridgeStatus({ reachable: Boolean(env.data.bridge_reachable), solvers: avail })
        }
      })
      .catch(() => {})
  }, [])

  // Keep left 3-step inspector tabs (①/②/③) and right calibration tabs (单腔/Qe/双腔) strictly in sync
  useEffect(() => {
    const nextTab: 'unit' | 'qe' | 'coupling' =
      wizardStep === 1 ? 'unit' : wizardStep === 2 ? 'qe' : 'coupling'
    setStage2CalTab((cur) => (cur === nextTab ? cur : nextTab))
  }, [wizardStep])

  const s2HostRef = useRef<HTMLDivElement | null>(null)
  const s2RightRef = useRef<HTMLDivElement | null>(null)
  const s3HostRef = useRef<HTMLDivElement | null>(null)
  const kcalRowRef = useRef<HTMLDivElement | null>(null)
  const kcalRowWidth = useContainerWidth(kcalRowRef, 760)
  const [kcal3dOpen, setKcal3dOpen] = useState<boolean>(true)
  const [emInspW, adjustEmInspW, resetEmInspW] = useResizablePane(
    'stage3_insp',
    356,
    300,
    520,
    {
      containerRef: s2HostRef,
      axis: 'width',
      minSiblingPx: 400,
      otherPanePx: 6,
    },
  )
  const [emChartH, adjustEmChartH, resetEmChartH] = useResizablePane(
    'stage3_chart_h',
    210,
    140,
    640,
    {
      containerRef: s2RightRef,
      axis: 'height',
      minSiblingPx: 230,
      otherPanePx: 20,
    },
  )
  const [stage3HfssW, adjustStage3HfssW, resetStage3HfssW] = useResizablePane(
    'stage3_hfss_w',
    380,
    310,
    680,
    {
      containerRef: s3HostRef,
      axis: 'width',
      minSiblingPx: 440,
      otherPanePx: 8,
    },
  )
  const [kcal3dW, adjustKcal3dW, resetKcal3dW] = useResizablePane(
    'stage2_kcal_3d_w',
    320,
    180,
    960,
    {
      containerRef: kcalRowRef,
      axis: 'width',
      minSiblingPx: 260,
      otherPanePx: 36,
    },
  )
  const [hfssDrawerW, adjustHfssDrawerW, resetHfssDrawerW] = useResizablePane(
    'hfss_drawer_w',
    400,
    330,
    760,
  )
  const [step5StageH, adjustStep5StageH, resetStep5StageH] = useResizablePane('stage3_step5_h', 370, 210, 680)
  const [step5LeftPct, setStep5LeftPct] = useState<number>(() => {
    try {
      const raw = window.localStorage.getItem('rf_pane_stage3_step5_pct')
      if (raw !== null) {
        const parsed = Number(raw)
        if (Number.isFinite(parsed) && parsed >= 24 && parsed <= 76) return parsed
      }
    } catch {
      // Ignore storage access errors
    }
    return 50
  })
  const step5RowRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    try {
      window.localStorage.setItem('rf_pane_stage3_step5_pct', String(step5LeftPct))
    } catch {
      // Ignore storage write errors
    }
  }, [step5LeftPct])

  // Extract target Qe and all active coupling pairs from current coupling matrix
  const matrixTargets = useMemo(
    () => computeMatrixTargets(refMatrix, spec),
    [refMatrix, spec.order, spec.center_freq_mhz, spec.bandwidth_mhz],
  )

  // Resolve selected coupling pair by explicit "${i}-${j}" key so topology/matrix swaps with
  // equal pair count never leave a stale selection pointing at an unrelated or inactive (M=0) pair (#L1)
  const activeCouplingPairs = useMemo(
    () => matrixTargets.allPairs.filter((p) => Math.abs(p.mVal) > 1e-5),
    [matrixTargets.allPairs],
  )
  const activeStep3Pair = useMemo(() => {
    const pool = activeCouplingPairs.length > 0 ? activeCouplingPairs : matrixTargets.allPairs
    if (selectedPairKey) {
      const matched = pool.find((p) => `${p.i}-${p.j}` === selectedPairKey)
      if (matched) return matched
    }
    return pool[0]
  }, [activeCouplingPairs, matrixTargets.allPairs, selectedPairKey])

  useEffect(() => {
    const pool = activeCouplingPairs.length > 0 ? activeCouplingPairs : matrixTargets.allPairs
    const firstKey = pool[0] ? `${pool[0].i}-${pool[0].j}` : null
    if (!selectedPairKey || !pool.some((p) => `${p.i}-${p.j}` === selectedPairKey)) {
      if (selectedPairKey !== firstKey) setSelectedPairKey(firstKey)
    }
  }, [activeCouplingPairs, matrixTargets.allPairs, selectedPairKey])

  const derivedCoax = useMemo(
    () => deriveCoaxialEffectiveParams(cavityConfig, matrixTargets),
    [cavityConfig, matrixTargets],
  )
  const {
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
    effectiveIrisThicknesses,
    effectiveCrossDims,
    effectiveCrossPens,
    feedthroughMetrics,
    maxScrewDepth,
  } = derivedCoax

  const isMatrixSymmetric = useMemo(
    () =>
      isMirrorSymmetricMatrix(refMatrix) &&
      (activeMatrix ? isMirrorSymmetricMatrix(activeMatrix) : true),
    [refMatrix, activeMatrix],
  )
  const isOddFoldedLayout = isFoldedLayout && matrixTargets.order % 2 === 1
  const effectiveSymTuneLock = symTuneLock && isMatrixSymmetric
  const effectiveHalfSymmetry =
    filterKind === 'coaxial_cavity' &&
    !isBoxGridLayout &&
    !isCulDeSacLayout &&
    !isCascadedTripletLayout &&
    !isOddFoldedLayout &&
    isMatrixSymmetric
      ? hfssHalfSymmetry
      : false

  const updateCavityScrewDiameter = useCallback(
    (cavIdx0: number, nextDiam: number | null) => {
      const n = matrixTargets.order
      const nextMap: Record<number, number> = { ...(cavityConfig.tuningScrewDiametersByCavity ?? {}) }
      const cav1 = cavIdx0 + 1
      const mirror1 = n - cavIdx0
      if (nextDiam === null) {
        delete nextMap[cav1]
        if (effectiveSymTuneLock && mirror1 !== cav1) delete nextMap[mirror1]
      } else {
        const dVal = Number(nextDiam.toFixed(2))
        nextMap[cav1] = dVal
        if (effectiveSymTuneLock && mirror1 !== cav1) nextMap[mirror1] = dVal
      }
      setCavityConfig({ tuningScrewDiametersByCavity: nextMap })
    },
    [matrixTargets.order, cavityConfig.tuningScrewDiametersByCavity, effectiveSymTuneLock, setCavityConfig],
  )

  const updateIrisScrewDiameter = useCallback(
    (pairIdx0: number, nextDiam: number | null) => {
      const mp = matrixTargets.mainPairs[pairIdx0]
      if (!mp) return
      const key = `${mp.i}-${mp.j}`
      const mirrorIdx = matrixTargets.mainPairs.length - 1 - pairIdx0
      const mirrorMp = mirrorIdx !== pairIdx0 ? matrixTargets.mainPairs[mirrorIdx] : undefined
      const mirrorActive = Boolean(mirrorMp && Math.abs(mirrorMp.mVal) > 1e-5)
      const nextMap: Record<string, number> = { ...(cavityConfig.irisScrewDiametersByPair ?? {}) }
      if (nextDiam === null) {
        delete nextMap[key]
        if (effectiveSymTuneLock && mirrorActive && mirrorMp) delete nextMap[`${mirrorMp.i}-${mirrorMp.j}`]
      } else {
        const dVal = Number(nextDiam.toFixed(2))
        nextMap[key] = dVal
        if (effectiveSymTuneLock && mirrorActive && mirrorMp) nextMap[`${mirrorMp.i}-${mirrorMp.j}`] = dVal
      }
      setCavityConfig({ irisScrewDiametersByPair: nextMap })
    },
    [matrixTargets.mainPairs, cavityConfig.irisScrewDiametersByPair, effectiveSymTuneLock, setCavityConfig],
  )

  // Stage ② calibration domain hook (Step 1 eigenmode, Step 2 Qe sweep, Step 3 k_ij wizard)
  const {
    unitSimBusy,
    unitSimErr,
    retryUnitSim,
    tapSweepErr,
    retryTapSweep,
    solvingRod,
    miniaturizeSummary,
    calBusy,
    solveRodLengthToTarget,
    runCalibrationWizard,
    scheduleCalibrationOnStep3Change,
  } = useEmStageCalibration({
    isActiveVisible,
    spec,
    filterKind,
    cavityConfig,
    refMatrix,
    wizardStep,
    physViewportMode,
    stage2CalTab,
    matrixTargets,
    isOpenChannel,
    isFoldedLayout,
    isBoxGridLayout,
    isCulDeSacLayout,
    isCascadedTripletLayout,
    maxScrewDepth,
    calData,
    setUnitSim,
    setTapSweep,
    setCalData,
    setSmData,
    setCavityConfig,
    setErr,
  })

  const buildGeometryPayload = useCallback(
    (
      overrideDesign?: SpaceMappingIter['design'],
      fmt: 'step' | 'dxf' = 'step',
      ignoreLiveOverrides = false,
    ) => {
      if (filterKind === 'coaxial_cavity') {
        return buildCoaxialGeometryPayload({
          cavityConfig,
          spec,
          refMatrix,
          matrixTargets,
          derived: derivedCoax,
          overrideDesign,
          liveOverrides: {
            perScrewDepths,
            perRodLengths,
            perIrisWidths,
            perIrisScrewDepths,
            perIrisThicknesses,
            overrideTapHeights,
            perCrossPens,
            perCrossWidths,
          },
          ignoreLiveOverrides,
          fmt,
        })
      }
      if (overrideDesign) {
        const isSteppedLpf = isPlanarLpfKind(filterKind)
        const order = isSteppedLpf
          ? Math.max(2, Math.min(16, spec.order))
          : refMatrix
            ? refMatrix.length - 2
            : spec.order
        return {
          filter_kind: filterKind,
          order,
          matrix: isSteppedLpf ? null : refMatrix,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          fmt,
          substrate_er: overrideDesign.substrate_er,
          substrate_height_mm: overrideDesign.substrate_height_mm,
          feed_width_mm: overrideDesign.strip_width_mm,
          strip_lengths_mm: overrideDesign.resonator_lengths_mm,
          gaps_mm: overrideDesign.coupling_dims_mm,
        }
      }
      return buildPlanarOrWaveguideExportPayload({
        cavityConfig,
        spec,
        refMatrix,
        filterKindOverride: filterKind,
        fmt,
        planarAsmConverged: freshPlanarAsmConverged,
      }).payload
    },
    [
      filterKind,
      refMatrix,
      spec,
      cavityConfig,
      matrixTargets,
      derivedCoax,
      perScrewDepths,
      perRodLengths,
      perIrisWidths,
      perIrisScrewDepths,
      perIrisThicknesses,
      overrideTapHeights,
      perCrossPens,
      perCrossWidths,
      freshPlanarAsmConverged,
    ],
  )

  const refresh3DPreview = useCallback(
    async (
      overrideDesign?: SpaceMappingIter['design'],
      opts?: { silent?: boolean; ignoreLiveOverrides?: boolean },
    ) => {
      if (!refMatrix && !isPlanarLpfKind(filterKind)) {
        if (!opts?.silent) setErr('请先综合生成耦合矩阵')
        return
      }
      previewAbortRef.current?.abort()
      const ctrl = new AbortController()
      previewAbortRef.current = ctrl
      if (!opts?.silent) setPreviewBusy(true)
      setErr(null)
      try {
        const res = await fetch('/api/v1/em/geometry/preview', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            ...buildGeometryPayload(overrideDesign, 'step', Boolean(opts?.ignoreLiveOverrides)),
            mesh_encoding: 'f32_b64',
          }),
          signal: ctrl.signal,
        })
        const env = await res.json()
        if (ctrl.signal.aborted) return
        if (!res.ok || !env.ok) throw new Error(typeof env.detail === 'string' ? env.detail : JSON.stringify(env.detail))
        setSceneData(env.data as Filter3DSceneData)
      } catch (e) {
        if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
        setErr(e instanceof Error ? e.message : '生成 3D 模型失败')
      } finally {
        if (previewAbortRef.current === ctrl) setPreviewBusy(false)
      }
    },
    [refMatrix, filterKind, buildGeometryPayload, setSceneData],
  )

  const refresh3DPreviewRef = useRef(refresh3DPreview)
  refresh3DPreviewRef.current = refresh3DPreview

  const isActiveVisibleRef = useRef(isActiveVisible)
  isActiveVisibleRef.current = isActiveVisible

  const cancelLive3DRefresh = useCallback(() => {
    if (tuneDebounceRef.current !== null) {
      window.clearTimeout(tuneDebounceRef.current)
      tuneDebounceRef.current = null
    }
  }, [])

  // Single deduplicated trailing scheduler shared by config-driven auto refresh AND
  // interactive live-tuning handlers: iris width edits touch both stores and now produce
  // exactly one `/geometry/preview` request instead of two flickering rebuilds.
  const scheduleLive3DRefresh = useCallback(
    (opts?: { delayMs?: number; requireVisible?: boolean; silent?: boolean }) => {
      if (opts?.requireVisible && !isActiveVisibleRef.current) return
      cancelLive3DRefresh()
      const delayMs = opts?.delayMs ?? 220
      const silent = opts?.silent ?? true
      tuneDebounceRef.current = window.setTimeout(() => {
        tuneDebounceRef.current = null
        if (opts?.requireVisible && !isActiveVisibleRef.current) return
        const st = useFilterStore.getState()
        const latestFp = computeDesignFingerprint(st.spec, st.activeMatrix)
        const latestSm = isOriginSigFresh(st.emSmDataOriginSig, latestFp)
          ? (st.emSmData as SpaceMappingData | null)
          : null
        void refresh3DPreviewRef.current(
          st.cavityConfig.filterKind === 'coaxial_cavity' ? latestSm?.final_design : undefined,
          { silent },
        )
      }, delayMs)
    },
    [cancelLive3DRefresh],
  )

  // Auto-generate & live-sync full 3D assembly whenever cavityConfig / matrix / order / ASM design changes.
  // Screw-depth-only cavity fields are excluded so client-side syncLiveScrewTranslations handles them at 60fps.
  const cavityPreviewSig = useMemo(
    () => computeCavityPreviewSignature(cavityConfig),
    [cavityConfig],
  )
  useEffect(() => {
    if (!isActiveVisible) return
    const isSteppedLpf = isPlanarLpfKind(filterKind)
    if (!refMatrix && !isSteppedLpf) {
      cancelLive3DRefresh()
      return
    }
    const expectedOrder = isSteppedLpf
      ? Math.max(2, Math.min(16, spec.order))
      : refMatrix
        ? refMatrix.length - 2
        : spec.order
    const { hydratedCaches, emSceneData: cachedScene } = useFilterStore.getState()
    if (
      hydratedCaches.sceneData &&
      cachedScene &&
      cachedScene.filter_kind === filterKind &&
      cachedScene.order === expectedOrder
    ) {
      cancelLive3DRefresh()
      return
    }
    scheduleLive3DRefresh({
      delayMs: cachedScene ? 220 : 20,
      requireVisible: true,
      silent: Boolean(cachedScene),
    })
  }, [
    isActiveVisible,
    filterKind,
    refMatrix,
    spec.order,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.return_loss_db,
    spec.filter_type,
    cavityPreviewSig,
    smData?.final_design,
    planarAsmConverged?.updatedAt,
    projectImportNonce,
    scheduleLive3DRefresh,
    cancelLive3DRefresh,
  ])

  // Debounced live 3D refresh when adjusting tuning screws / dimensions inside Tab ③ or Co-Tune Split
  const hasLiveTuneOverrides =
    perScrewDepths !== null ||
    perRodLengths !== null ||
    perIrisWidths !== null ||
    perIrisScrewDepths !== null ||
    perIrisThicknesses !== null ||
    overrideTapHeights !== null ||
    (perCrossPens != null && Object.keys(perCrossPens).length > 0) ||
    (perCrossWidths != null && Object.keys(perCrossWidths).length > 0)

  // Snapshot clean cavityConfig coupling maps before live overrides so resetLiveTune cleanly reverts ALL iris/cross tweaks
  const lastCleanCouplingMapsRef = useRef<LiveCouplingBaselineSnapshot>(cloneCouplingMaps(cavityConfig))
  const liveBaselineMapsRef = useRef<LiveCouplingBaselineSnapshot | null>(null)

  useEffect(() => {
    if (!hasLiveTuneOverrides) {
      lastCleanCouplingMapsRef.current = cloneCouplingMaps(cavityConfig)
      liveBaselineMapsRef.current = null
    } else if (liveBaselineMapsRef.current === null) {
      liveBaselineMapsRef.current = lastCleanCouplingMapsRef.current
    }
  }, [hasLiveTuneOverrides, cavityConfig])

  useEffect(() => {
    liveBaselineMapsRef.current = null
  }, [refMatrix, filterKind, projectImportNonce])

  const ensureLiveBaselineCaptured = useCallback(() => {
    if (liveBaselineMapsRef.current === null) {
      liveBaselineMapsRef.current = cloneCouplingMaps(useFilterStore.getState().cavityConfig)
    }
  }, [])

  const setPerCrossWidthsSynced = (v: Record<string, number> | null) => {
    if (v && Object.keys(v).length > 0) {
      ensureLiveBaselineCaptured()
    }
    setPerCrossWidths(v)
  }

  const liveTuneState = useMemo<LiveTuneState | null>(() => {
    if (filterKind !== 'coaxial_cavity' || !refMatrix) return null
    const payload = buildGeometryPayload(smData?.final_design)
    const cavW = Number(payload.cavity_width_mm ?? cavityConfig.cavityWidthMm)
    const cavH = Number(payload.cavity_height_mm ?? cavityConfig.cavityHeightMm)
    const rodLengths = ((payload.rod_lengths_mm as number[] | undefined) ?? []).map(Number)
    const screwDepths = ((payload.tuning_screw_depths_mm as number[] | undefined) ?? []).map(Number)
    const irisWidths = ((payload.iris_widths_mm as number[] | undefined) ?? []).map(Number)
    const postSpacings = ((payload.post_spacings_mm as number[] | undefined) ?? effectivePostSpacings).map(Number)
    const irisScrewDepths = ((payload.iris_screw_depths_mm as number[] | undefined) ?? []).map(
      Number,
    )
    const irisThicknesses = ((payload.iris_thicknesses_mm as number[] | undefined) ?? []).map(
      Number,
    )
    const tapHeights = ((payload.tap_heights_mm as number[] | undefined) ?? [
      cavityConfig.tapHeightInMm,
      cavityConfig.tapHeightOutMm,
    ]).map(Number)
    const crossPensRaw =
      (payload.cross_probe_pens_mm as [number, number, number][] | undefined) ?? []
    const crossPens: Record<string, number> = {}
    for (const [ci, cj, pen] of crossPensRaw) {
      crossPens[`${ci + 1}-${cj + 1}`] = Number(pen)
    }
    const isMmWL = cavW < 5.0 || cavH < 5.0
    const maxScrewDepths = rodLengths.map((rl, i) => {
      const screwDia =
        cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? cavityConfig.tuningScrewDiameterMm
      return computeMaxSafeScrewDepth(cavityConfig, cavH, rl, screwDia)
    })
    const minTapL = isMmWL ? 0.1 : 0.5
    const maxTapH = Number(
      Math.max(
        minTapL,
        Math.min(cavH - (isMmWL ? 0.12 : 0.5), (rodLengths.length ? Math.min(...rodLengths) : cavH * 0.7) * 0.92),
      ).toFixed(3),
    )
    const maxIrisScrew = Number(Math.max(0.0, cavH - (isMmWL ? 0.25 : 1.5)).toFixed(2))
    const maxCrossPen = Number(Math.max(0.25, 0.5 * cavW - (isMmWL ? 0.15 : 0.55)).toFixed(2))
    return {
      cavW,
      cavH,
      channelMode: isOpenChannel ? 'open_channel' : 'iris_septum',
      rodLengths,
      screwDepths,
      maxScrewDepths,
      irisWidths,
      postSpacings,
      irisScrewDepths,
      maxIrisScrewDepth: maxIrisScrew,
      irisThicknesses,
      crossPens,
      maxCrossPen,
      tapHeights: [tapHeights[0] ?? 4.0, tapHeights[1] ?? 4.0] as [number, number],
      maxTapH,
    }
  }, [filterKind, refMatrix, buildGeometryPayload, smData?.final_design, cavityConfig, isOpenChannel, effectivePostSpacings])

  const updateScrewDepth = (idx: number, rawVal: number) => {
    if (!liveTuneState) return
    const n = liveTuneState.screwDepths.length
    const next = [...liveTuneState.screwDepths]
    const clampS = (i: number, v: number) =>
      Number(Math.max(0.0, Math.min(liveTuneState.maxScrewDepths[i] ?? 2.0, v)).toFixed(3))
    next[idx] = clampS(idx, rawVal)
    if (effectiveSymTuneLock) {
      const mIdx = n - 1 - idx
      if (mIdx !== idx && mIdx >= 0 && mIdx < n) {
        next[mIdx] = clampS(mIdx, rawVal)
      }
    }
    setPerScrewDepths(next)
  }

  const nudgeAllScrews = (delta: number) => {
    if (!liveTuneState) return
    const next = liveTuneState.screwDepths.map((v, i) =>
      Number(Math.max(0.0, Math.min(liveTuneState.maxScrewDepths[i] ?? 2.0, v + delta)).toFixed(3)),
    )
    setPerScrewDepths(next)
  }

  const updateRodLengthLive = (idx: number, rawVal: number) => {
    if (!liveTuneState) return
    const n = liveTuneState.rodLengths.length
    const next = [...liveTuneState.rodLengths]
    const isMmW = liveTuneState.cavH < 5.0
    const minL = isMmW ? 0.25 : 1.0
    const topDielCompat = Boolean(
      cavityConfig.topDielEnabled &&
        cavityConfig.postStyle === 'straight_rod' &&
        cavityConfig.postCrossSection === 'circular',
    )
    const effDiel = topDielCompat
      ? resolveEffectiveTopDielectricDims({
          cfg: cavityConfig,
          cavityWidthMm: liveTuneState.cavW,
          cavityHeightMm: liveTuneState.cavH,
          rodDiameterMm: cavityConfig.rodDiameterMm,
          rodLengthMm: liveTuneState.rodLengths[idx] ?? cavityConfig.rodLengthMm,
          tuningScrewDiameterMm:
            cavityConfig.tuningScrewDiametersByCavity?.[idx + 1] ??
            cavityConfig.tuningScrewDiameterMm,
          tuningScrewDepthMm: liveTuneState.screwDepths[idx] ?? cavityConfig.tuningScrewDepthMm,
        })
      : null
    const dielReserve = effDiel?.enabled ? effDiel.thicknessMm : 0
    const maxL = Math.max(minL, liveTuneState.cavH - dielReserve - (isMmW ? 0.12 : 0.5))
    const val = Number(Math.max(minL, Math.min(maxL, rawVal)).toFixed(isMmW ? 4 : 2))
    next[idx] = val
    if (effectiveSymTuneLock) {
      const mIdx = n - 1 - idx
      if (mIdx !== idx && mIdx >= 0 && mIdx < n) next[mIdx] = val
    }
    setPerRodLengths(next)
    scheduleLive3DRefresh()
  }

  const updateIrisWidthLive = (idx: number, rawVal: number) => {
    if (!liveTuneState) return
    ensureLiveBaselineCaptured()
    const isOpenCh = liveTuneState.channelMode === 'open_channel'
    const baseArr = isOpenCh ? liveTuneState.postSpacings : liveTuneState.irisWidths
    const m = baseArr.length
    const next = [...baseArr]
    const isMmW = liveTuneState.cavW < 5.0
    const postSpanMax =
      cavityConfig.postStyle === 'top_hat_disk' ||
      cavityConfig.postStyle === 'stepped_sir'
        ? Math.max(cavityConfig.rodDiameterMm, cavityConfig.topHatDiameterMm)
        : cavityConfig.rodDiameterMm
    const minW = isOpenCh ? postSpanMax + 0.15 : isMmW ? 0.25 : 1.2
    const maxW = Number(
      (liveTuneState.cavW * (isOpenCh ? 2.4 : isMmW ? 0.92 : 0.85)).toFixed(isMmW ? 4 : 2),
    )
    const val = Number(Math.max(minW, Math.min(maxW, rawVal)).toFixed(isMmW ? 4 : 2))
    next[idx] = val
    if (effectiveSymTuneLock) {
      const mIdx = m - 1 - idx
      if (
        mIdx !== idx &&
        mIdx >= 0 &&
        mIdx < m &&
        (isOpenCh || Math.abs(matrixTargets.mainPairs[mIdx]?.mVal ?? 0) > 1e-5)
      ) {
        next[mIdx] = val
      }
    }
    setPerIrisWidths(next)
    if (isOpenCh) {
      const nextMap: Record<string, number> = { ...cavityConfig.postSpacingsByPair }
      matrixTargets.mainPairs.forEach((mp, i) => {
        if (Number.isFinite(next[i])) nextMap[`${mp.i}-${mp.j}`] = next[i]
      })
      setCavityConfig({ postSpacingsByPair: nextMap }, { preserveEmState: true })
    } else {
      const nextMap: Record<string, number> = { ...cavityConfig.irisWidthsByPair }
      matrixTargets.mainPairs.forEach((mp, i) => {
        if (Number.isFinite(next[i])) nextMap[`${mp.i}-${mp.j}`] = next[i]
      })
      setCavityConfig({ irisWidthsByPair: nextMap }, { preserveEmState: true })
    }
    scheduleLive3DRefresh()
  }

  const updateIrisScrewDepthLive = (idx: number, rawVal: number) => {
    if (!liveTuneState) return
    ensureLiveBaselineCaptured()
    const m = liveTuneState.irisScrewDepths.length
    const next = [...liveTuneState.irisScrewDepths]
    const val = Number(
      Math.max(0.0, Math.min(liveTuneState.maxIrisScrewDepth, rawVal)).toFixed(2),
    )
    next[idx] = val
    if (effectiveSymTuneLock) {
      const mIdx = m - 1 - idx
      if (
        mIdx !== idx &&
        mIdx >= 0 &&
        mIdx < m &&
        Math.abs(matrixTargets.mainPairs[mIdx]?.mVal ?? 0) > 1e-5
      ) {
        next[mIdx] = val
      }
    }
    setPerIrisScrewDepths(next)
    const nextMap: Record<string, number> = { ...cavityConfig.irisScrewDepthsByPair }
    matrixTargets.mainPairs.forEach((mp, i) => {
      if (Number.isFinite(next[i])) nextMap[`${mp.i}-${mp.j}`] = next[i]
    })
    setCavityConfig({ irisScrewDepthsByPair: nextMap }, { preserveEmState: true })
  }

  const applyPresetIrisScrewsLive = (presetVal: number) => {
    if (!liveTuneState) return
    ensureLiveBaselineCaptured()
    const val = Number(
      Math.max(0.0, Math.min(liveTuneState.maxIrisScrewDepth, presetVal)).toFixed(2),
    )
    const next = liveTuneState.irisScrewDepths.map((_, idx) =>
      (liveTuneState.irisWidths[idx] ?? 0) <= 1e-5 ? 0 : val,
    )
    setPerIrisScrewDepths(next)
    const nextMap: Record<string, number> = {}
    matrixTargets.mainPairs.forEach((mp, i) => {
      nextMap[`${mp.i}-${mp.j}`] = next[i] ?? 0
    })
    setCavityConfig(
      { irisCouplingScrewDepthMm: val, irisScrewDepthsByPair: nextMap },
      { preserveEmState: true },
    )
  }

  const updateCrossPenLive = (pairKey: string, rawVal: number) => {
    if (!liveTuneState) return
    ensureLiveBaselineCaptured()
    const val = Number(Math.max(0.15, Math.min(liveTuneState.maxCrossPen, rawVal)).toFixed(2))
    const next: Record<string, number> = {
      ...liveTuneState.crossPens,
      [pairKey]: val,
    }
    if (effectiveSymTuneLock) {
      const parts = pairKey.split('-').map(Number)
      const n = liveTuneState.rodLengths.length
      if (parts.length === 2 && parts.every((p) => Number.isInteger(p) && p >= 1 && p <= n)) {
        const mA = n + 1 - parts[1]
        const mB = n + 1 - parts[0]
        const mirrorKey = `${Math.min(mA, mB)}-${Math.max(mA, mB)}`
        if (mirrorKey !== pairKey && mirrorKey in liveTuneState.crossPens) {
          next[mirrorKey] = val
        }
      }
    }
    setPerCrossPens(next)
    setCavityConfig({ crossProbePensByPair: next }, { preserveEmState: true })
    scheduleLive3DRefresh()
  }

  const runCalibrationWizardSynced = async () => {
    await runCalibrationWizard()
    liveBaselineMapsRef.current = null
    setEmLiveTuneOverrides({ perIrisWidths: null, perCrossWidths: null })
  }

  const updateTapHeightLive = (side: 0 | 1, rawVal: number) => {
    if (!liveTuneState) return
    const isMmW = liveTuneState.cavH < 5.0
    const minTap = isMmW ? 0.1 : 0.5
    const val = Number(Math.max(minTap, Math.min(liveTuneState.maxTapH, rawVal)).toFixed(isMmW ? 4 : 2))
    const next: [number, number] = [...liveTuneState.tapHeights]
    next[side] = val
    if (effectiveSymTuneLock) {
      next[side === 0 ? 1 : 0] = val
    }
    setOverrideTapHeights(next)
    scheduleLive3DRefresh()
  }

  const resetLiveTune = () => {
    const snap = liveBaselineMapsRef.current
    liveBaselineMapsRef.current = null
    clearEmLiveTuneOverrides()
    if (snap) {
      setCavityConfig(
        {
          irisWidthsByPair: { ...snap.irisWidthsByPair },
          postSpacingsByPair: { ...snap.postSpacingsByPair },
          irisThicknessesByPair: { ...snap.irisThicknessesByPair },
          irisHeightsByPair: { ...snap.irisHeightsByPair },
          irisScrewDepthsByPair: { ...snap.irisScrewDepthsByPair },
          irisCouplingScrewDepthMm: snap.irisCouplingScrewDepthMm,
          crossProbePensByPair: { ...snap.crossProbePensByPair },
        },
        { preserveEmState: true },
      )
    }
    cancelLive3DRefresh()
    void refresh3DPreviewRef.current(
      filterKind === 'coaxial_cavity' ? smData?.final_design : undefined,
      {
        silent: true,
        ignoreLiveOverrides: true,
      },
    )
  }

  const runSpaceMapping = async () => {
    if (!refMatrix) {
      setErr('请先综合生成耦合矩阵')
      return
    }
    smAbortRef.current?.abort()
    const ctrl = new AbortController()
    smAbortRef.current = ctrl
    const reqEpoch = ++smEpochRef.current
    setAsmBusy(true)
    setErr(null)
    try {
      const payload: Record<string, unknown> = {
        matrix: refMatrix,
        topology: goldenResult?.topology ?? spec.topology,
        center_freq_mhz: spec.center_freq_mhz,
        bandwidth_mhz: spec.bandwidth_mhz,
        filter_kind: filterKind,
        target_rl_db: targetRl,
        max_iterations: maxIters,
        cavity_width_mm: cavityConfig.cavityWidthMm,
      }
      if (filterKind === 'coaxial_cavity') {
        const order = refMatrix.length - 2
        const cw = Math.max(1.0, cavityConfig.cavityWidthMm)
        const isMmW = cw < 5.0 || cavityConfig.cavityHeightMm < 5.0
        const minRodL = isMmW ? 0.25 : 1.0
        const rodTopClr = isMmW ? 0.12 : 0.5
        const minIrisW = isMmW ? 0.25 : 1.5
        const maxIrisW = cw * (isMmW ? 0.92 : 0.85)
        const minTap = isMmW ? 0.1 : 0.5
        const minCrossW = isMmW ? 0.25 : 1.5
        const fbw = spec.bandwidth_mhz / Math.max(spec.center_freq_mhz, 1)
        const rodLengths = Array.from({ length: order }, (_, idx) => {
          const mii = refMatrix[idx + 1]?.[idx + 1] ?? 0
          return Number(Math.max(minRodL, cavityConfig.rodLengthMm * (1.0 + 0.5 * fbw * mii)).toFixed(4))
        })
        const topDielPayload = serializeTopDielectricPayload(cavityConfig)
        const effDiel = resolveEffectiveTopDielectricDims({
          cfg: cavityConfig,
          cavityWidthMm: cw,
          cavityHeightMm: cavityConfig.cavityHeightMm,
          rodDiameterMm: cavityConfig.rodDiameterMm,
          rodLengthMm: cavityConfig.rodLengthMm,
          tuningScrewDiameterMm: cavityConfig.tuningScrewDiameterMm,
          tuningScrewDepthMm: cavityConfig.tuningScrewDepthMm,
        })
        const topDielActive = Boolean(topDielPayload.top_diel_enabled && effDiel.enabled)
        const cavH = Number(
          Math.max(
            cavityConfig.cavityHeightMm,
            Math.max(...rodLengths) + (topDielActive ? effDiel.thicknessMm : 0) + (isMmW ? 0.15 : 0.8),
          ).toFixed(4),
        )
        const safeRodDia = Number(Math.min(cavityConfig.rodDiameterMm, cw * 0.8).toFixed(4))
        const maxTapH = Math.max(minTap, Math.min(cavH - rodTopClr, Math.min(...rodLengths) * 0.92))
        payload.cavity_height_mm = cavH
        payload.rod_diameter_mm = safeRodDia
        payload.rod_lengths_mm = rodLengths
        Object.assign(payload, topDielPayload)
        const smCavXs = isOpenChannel ? 'square' : cavityConfig.crossSection
        payload.cross_section = smCavXs
        payload.cavity_corner_radius_mm =
          smCavXs === 'square' ? cavityConfig.cavityCornerRadiusMm : 0.0
        payload.post_style = cavityConfig.postStyle
        payload.post_cross_section =
          cavityConfig.postStyle === 't_shaped_sir' ? 'square' : cavityConfig.postCrossSection
        payload.top_hat_diameter_mm = cavityConfig.topHatDiameterMm
        payload.top_hat_thickness_mm = cavityConfig.topHatThicknessMm
        payload.hollow_bore_diameter_mm =
          cavityConfig.postStyle === 'hollow_post' ? cavityConfig.hollowBoreDiameterMm : null
        payload.hollow_bore_depth_mm =
          cavityConfig.postStyle === 'hollow_post' ? cavityConfig.hollowBoreDepthMm : null
        payload.housing_material = cavityConfig.material
        payload.resonator_material = cavityConfig.resonatorMaterial
        payload.cross_coupling_style = cavityConfig.crossCouplingStyle
        payload.channel_mode = isOpenChannel ? 'open_channel' : 'iris_septum'
        if (isOpenChannel) {
          const endClr = cavityConfig.endWallClearanceMm ?? Number((0.5 * cw).toFixed(4))
          payload.iris_thickness_mm = 0.0
          payload.post_spacings_mm = effectivePostSpacings
          payload.end_wall_clearances_mm = [endClr, endClr]
        } else {
          payload.iris_thickness_mm = cavityConfig.irisThicknessMm
          payload.iris_widths_mm = effectiveIrisWidths.map((w, idx) =>
            Math.abs(matrixTargets.mainPairs[idx]?.mVal ?? 1) <= 1e-5 || w <= 1e-5
              ? 0.0
              : Number(Math.max(minIrisW, Math.min(maxIrisW, w)).toFixed(4)),
          )
        }
        payload.tap_heights_mm = [
          Number(Math.max(minTap, Math.min(maxTapH, cavityConfig.tapHeightInMm)).toFixed(4)),
          Number(Math.max(minTap, Math.min(maxTapH, cavityConfig.tapHeightOutMm)).toFixed(4)),
        ]
        if (matrixTargets.crossPairs.length > 0) {
          payload.cross_dims_mm = matrixTargets.crossPairs.map((cp, idx) => {
            const capCross =
              cw *
              ((isBoxGridLayout || isCulDeSacLayout || isCascadedTripletLayout) && !cp.isNegative
                ? 0.85
                : 0.75)
            return Number(Math.max(minCrossW, Math.min(capCross, effectiveCrossDims[idx] ?? 5.0)).toFixed(4))
          })
        }
      }
      const res = await fetch('/api/v1/em/space-mapping', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      })
      const env = await res.json()
      if (ctrl.signal.aborted || reqEpoch !== smEpochRef.current) return
      if (!res.ok || !env.ok) throw new Error(typeof env.detail === 'string' ? env.detail : JSON.stringify(env.detail))
      const data = env.data as SpaceMappingData
      const hadManualScrews = Boolean(perScrewDepths && perScrewDepths.length > 0)
      // Record the true pre-optimization #0 baseline before recording the post-ASM round
      if (useFilterStore.getState().tuningTimeline.length === 0 && liveTuneState) {
        recordTuningRound({
          label: '初始基准',
          source: 'manual',
          screwDepths: [...liveTuneState.screwDepths],
          rodLengths: [...liveTuneState.rodLengths],
          irisWidths: [...liveTuneState.irisWidths],
          irisScrewDepths: [...liveTuneState.irisScrewDepths],
          irisThicknesses: [...liveTuneState.irisThicknesses],
          tapHeights: [liveTuneState.tapHeights[0], liveTuneState.tapHeights[1]],
          crossPens: { ...liveTuneState.crossPens },
          crossWidths: { ...cavityConfig.irisWidthsByPair },
          rlDb: Number.isFinite(data.initial_rl_db) ? data.initial_rl_db : null,
          pinned: true,
        })
      }
      // Preserve user's manual per-cavity screw depths instead of silently wiping them;
      // only clear rod/iris/tap overrides so ASM's newly converged rod/iris/tap take effect.
      liveBaselineMapsRef.current = null
      setEmLiveTuneOverrides({
        perRodLengths: null,
        perIrisWidths: null,
        overrideTapHeights: null,
        perCrossWidths: null,
      })
      // Sync converged cross-coupling iris widths back into cavityConfig so Tab ③ dual subtabs stay 100% aligned
      let syncedIrisWidthsByPair: Record<string, number> = { ...cavityConfig.irisWidthsByPair }
      const finalCrossPairs = Array.isArray(data.final_design?.cross_pairs)
        ? data.final_design.cross_pairs
        : []
      const finalCrossDims = Array.isArray(data.final_design?.cross_dims_mm)
        ? data.final_design.cross_dims_mm
        : []
      if (filterKind === 'coaxial_cavity' && finalCrossPairs.length > 0 && finalCrossDims.length > 0) {
        const prec = (data.final_design.cavity_width_mm ?? cavityConfig.cavityWidthMm) < 5.0 ? 4 : 2
        const nextByPair: Record<string, number> = { ...cavityConfig.irisWidthsByPair }
        let crossUpdated = false
        finalCrossPairs.forEach(([ci, cj], idx) => {
          const w = finalCrossDims[idx]
          if (Number.isFinite(w) && w > 0) {
            nextByPair[`${ci}-${cj}`] = Number(w.toFixed(prec))
            crossUpdated = true
          }
        })
        if (crossUpdated) {
          syncedIrisWidthsByPair = nextByPair
          setCavityConfig({ irisWidthsByPair: nextByPair }, { preserveEmState: true })
        }
      }
      setSmData(data)
      setBottomChartMode('asm')
      const nextRods = Array.isArray(data.final_design?.resonator_lengths_mm)
        ? (data.final_design.resonator_lengths_mm as number[])
        : null
      const recordedScrews =
        hadManualScrews && perScrewDepths
          ? [...perScrewDepths]
          : Array.from(
              { length: nextRods?.length ?? spec.order },
              () => Math.max(0.0, cavityConfig.tuningScrewDepthMm),
            )
      recordTuningRound({
        label: `ASM ${data.iterations_used}轮`,
        source: 'asm',
        screwDepths: recordedScrews,
        rodLengths: nextRods ? [...nextRods] : null,
        irisWidths: Array.isArray(data.final_design?.coupling_dims_mm)
          ? [...data.final_design.coupling_dims_mm]
          : null,
        irisScrewDepths: liveTuneState ? [...liveTuneState.irisScrewDepths] : null,
        irisThicknesses: liveTuneState ? [...liveTuneState.irisThicknesses] : null,
        tapHeights: Array.isArray(data.final_design?.port_dims_mm)
          ? [data.final_design.port_dims_mm[0], data.final_design.port_dims_mm[1]]
          : null,
        crossPens: liveTuneState ? { ...liveTuneState.crossPens } : null,
        crossWidths: syncedIrisWidthsByPair,
        rlDb: data.final_rl_db,
        converged: data.converged,
      })
      if (ctrl.signal.aborted || reqEpoch !== smEpochRef.current) return
      await refresh3DPreview(
        filterKind === 'coaxial_cavity' ? data.final_design : undefined,
        { ignoreLiveOverrides: !hadManualScrews },
      )
      if (ctrl.signal.aborted || reqEpoch !== smEpochRef.current) return
      if (hadManualScrews) {
        notify('info', 'ASM 优化已完成，已保留您的手动螺钉微调深度', '如需恢复默认螺钉，请点击活调面板右侧「重置」')
      }
    } catch (e) {
      if (
        ctrl.signal.aborted ||
        reqEpoch !== smEpochRef.current ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      const msg = e instanceof Error ? e.message : 'Space Mapping 优化失败'
      setErr(msg)
      notify('error', 'Space Mapping 优化失败', msg)
    } finally {
      if (smAbortRef.current === ctrl) {
        smAbortRef.current = null
        setAsmBusy(false)
      }
    }
  }

  // Stage ③ HFSS automation, Auto-ASM jobs, CNC tolerance & CAD/BOM/script exports
  const {
    scriptText,
    setScriptText,
    scriptTitle,
    scriptFilename,
    scriptCopied,
    hfssInstalls,
    selectedHfssVer,
    setSelectedHfssVer,
    customHfssExe,
    setCustomHfssExe,
    hfssRunSim,
    setHfssRunSim,
    hfssLaunching,
    hfssJob,
    setHfssJob,
    hfssScanning,
    autoAsmMode,
    setAutoAsmMode,
    autoAsmTargetRl,
    setAutoAsmTargetRl,
    autoAsmMaxIters,
    setAutoAsmMaxIters,
    autoAsmNominalIrisScrew,
    setAutoAsmNominalIrisScrew,
    autoAsmCoarseToFine,
    setAutoAsmCoarseToFine,
    autoAsmVerifyFull,
    setAutoAsmVerifyFull,
    autoAsmShowGui,
    setAutoAsmShowGui,
    autoAsmFixedScrew,
    setAutoAsmFixedScrew,
    autoAsmBusy,
    autoAsmJob,
    setAutoAsmJob,
    hfssCancelling,
    autoAsmS2pBusy,
    autoAsmWritebackBusy,
    cncTolBusy,
    refreshHfssInstallations,
    exportCad,
    exportMachiningBom,
    generateSolverScript,
    downloadScriptFile,
    copyScriptText,
    launchLocalHfss,
    cancelLocalHfssJob,
    syncHfssVariables,
    startHfssAutoAsm,
    stopHfssAutoAsm,
    resumeHfssAutoAsm,
    sendAutoAsmS2pToCme,
    writebackAutoAsmToWorkspace,
    exportAutoAsmReport,
    runCncToleranceCheck,
    applyAutoAsmBestTo3DAndTimeline,
  } = useEmHfssAndExportActions({
    spec,
    goldenResult,
    refMatrix,
    filterKind,
    cavityConfig,
    unitSim,
    smData,
    liveTuneState,
    hasLiveTuneOverrides,
    isOpenChannel,
    effectiveHalfSymmetry,
    effectiveIrisWidths,
    effectivePostSpacings,
    effectiveTuningScrewDiameters,
    pendingRollbackRefreshRef,
    buildGeometryPayload,
    setCavityConfig,
    setEmLiveTuneOverrides,
    setCncTolResult,
    clearStageStale,
    setHfssPillStatus,
    recordTuningRound,
    notify,
    setErr,
  })

  // Consume 1-click closed-loop write-back actions triggered from CME panel
  const syncHfssRef = useRef(syncHfssVariables)
  syncHfssRef.current = syncHfssVariables
  const refresh3DRef = useRef(refresh3DPreview)
  refresh3DRef.current = refresh3DPreview
  const exportCadRef = useRef(exportCad)
  exportCadRef.current = exportCad
  const generateScriptRef = useRef(generateSolverScript)
  generateScriptRef.current = generateSolverScript
  const exportBomRef = useRef(exportMachiningBom)
  exportBomRef.current = exportMachiningBom
  const exportAsmReportRef = useRef(exportAutoAsmReport)
  exportAsmReportRef.current = exportAutoAsmReport
  const handledHfssNonceRef = useRef<number | null>(null)
  const handledExportNonceRef = useRef<number | null>(null)

  useEffect(() => {
    if (!pendingHfssAction) return
    if (handledHfssNonceRef.current === pendingHfssAction.nonce) return
    handledHfssNonceRef.current = pendingHfssAction.nonce
    const action = pendingHfssAction
    clearPendingHfssAction()
    if (coTuneSplitOpen) {
      setHfssDrawerOpen(true)
    } else {
      setActiveStage('hfss')
    }
    void refresh3DRef.current(filterKind === 'coaxial_cavity' ? smData?.final_design : undefined)
    void syncHfssRef.current(action.mode === 'solve')
  }, [pendingHfssAction, clearPendingHfssAction, filterKind, smData?.final_design, coTuneSplitOpen, setHfssDrawerOpen, setActiveStage])

  useEffect(() => {
    if (!pendingExportAction) return
    if (handledExportNonceRef.current === pendingExportAction.nonce) return
    handledExportNonceRef.current = pendingExportAction.nonce
    const action = pendingExportAction
    clearPendingExportAction()
    if (action.kind === 'pyaedt') {
      void generateScriptRef.current('pyaedt')
    } else if (action.kind === 'bom_md') {
      void exportBomRef.current('markdown')
    } else if (action.kind === 'bom_csv') {
      void exportBomRef.current('csv')
    } else if (action.kind === 'asm_report_html') {
      void exportAsmReportRef.current('html')
    } else if (action.kind === 'asm_report_md') {
      void exportAsmReportRef.current('md')
    } else {
      void exportCadRef.current(action.kind)
    }
  }, [pendingExportAction, clearPendingExportAction])

  useEffect(() => {
    if (!pendingRollbackRefreshRef.current) return
    pendingRollbackRefreshRef.current = false
    void refresh3DRef.current(
      filterKind === 'coaxial_cavity' ? smData?.final_design : undefined,
      { silent: true },
    )
  }, [freshEmLiveTuneOverrides, filterKind, smData?.final_design])

  useEffect(() => {
    if (cmeAppliedIndices.length > 0 && (wizardStep === 5 || coTuneSplitOpen)) {
      void refresh3DRef.current(filterKind === 'coaxial_cavity' ? smData?.final_design : undefined)
    }
  }, [cmeAppliedIndices, wizardStep, coTuneSplitOpen, filterKind, smData?.final_design])

  // Derived charts and 3D unit specs view-models
  const {
    step1UnitChart,
    step2QeChart,
    step3CouplingChart,
    smChartOption,
    autoAsmChartOption,
    autoAsmConvOption,
    step1Unit3DSpec,
    step2Unit3DSpec,
    step3Dual3DSpec,
    fullFilterTargetChartOption,
  } = useEmDerivedViewModels({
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
  })

  // Real-time coaxial DFM lint with effective per-cavity rod lengths from liveTuneState (P2-8)
  const effectiveRodLengths = liveTuneState?.rodLengths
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
        perRodLengths,
        effectiveRodLengths,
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
      perRodLengths,
      effectiveRodLengths,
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

  const isHfssStage = activeStage === 'hfss' && !coTuneSplitOpen
  const isCoaxHfssStage = isHfssStage && filterKind === 'coaxial_cavity'

  const autoAsmStateStr = String(
    autoAsmJob?.stage ?? autoAsmJob?.state ?? autoAsmJob?.status ?? '',
  ).toLowerCase()
  const isAutoAsmActive =
    Boolean(autoAsmJob) &&
    !['completed', 'converged', 'stopped', 'cancelled', 'failed', 'error', ''].includes(
      autoAsmStateStr,
    )
  const autoAsmHist = autoAsmJob?.history ?? autoAsmJob?.iterations ?? []

  const liveIrisScrewDepthsMap = useMemo<Record<string, number> | null>(() => {
    if (!liveTuneState || liveTuneState.irisScrewDepths.length === 0) return null
    const map: Record<string, number> = {}
    liveTuneState.irisScrewDepths.forEach((depth, i) => {
      if (Number.isFinite(depth)) {
        map[`${i + 1}-${i + 2}`] = depth
      }
    })
    return map
  }, [liveTuneState])

  return {
    activeStep3Pair,
    activeTimelineId,
    adjustEmChartH,
    adjustEmInspW,
    adjustHfssDrawerW,
    adjustKcal3dW,
    adjustStage3HfssW,
    adjustStep5StageH,
    applyAutoAsmBestTo3DAndTimeline,
    applyPresetIrisScrewsLive,
    asmBusy,
    autoAsmBusy,
    autoAsmChartOption,
    autoAsmCoarseToFine,
    autoAsmConvOption,
    autoAsmFixedScrew,
    autoAsmHist,
    autoAsmJob,
    autoAsmMaxIters,
    autoAsmMode,
    autoAsmNominalIrisScrew,
    autoAsmS2pBusy,
    autoAsmShowGui,
    autoAsmTargetRl,
    autoAsmVerifyFull,
    autoAsmWritebackBusy,
    bottomChartMode,
    bridgeStatus,
    buildGeometryPayload,
    calBusy,
    calData,
    cancelLocalHfssJob,
    cavityConfig,
    cmeAppliedIndices,
    cmeRecommendedDepths,
    cncTolBusy,
    cncTolResult,
    coTuneSplitOpen,
    copyScriptText,
    customHfssExe,
    dfmLintItems,
    downloadScriptFile,
    effectiveCrossDims,
    effectiveCrossPens,
    effectiveIrisScrewDepths,
    effectiveIrisScrewDiameters,
    effectiveIrisThicknesses,
    effectiveIrisWidths,
    effectivePostSpacings,
    effectiveTuningScrewDiameters,
    emChartH,
    emInspW,
    emLiveTuneOverrides: freshEmLiveTuneOverrides,
    emSmData: freshEmSmData,
    ensureLiveBaselineCaptured,
    err,
    exportAutoAsmReport,
    exportCad,
    exportMachiningBom,
    exportProjectJson,
    exportTouchstone,
    feedthroughMetrics,
    filterKind,
    fullFilterTargetChartOption,
    generateSolverScript,
    hasLiveTuneOverrides,
    hfssCancelling,
    hfssDrawerOpen,
    hfssDrawerW,
    hfssHalfSymmetry,
    hfssInstalls,
    hfssJob,
    hfssLaunching,
    hfssManualPipeOpen,
    hfssRightView,
    hfssRunSim,
    hfssScanning,
    isAutoAsmActive,
    isBoxGridLayout,
    isCascadedTripletLayout,
    isCoaxHfssStage,
    isCulDeSacLayout,
    isFoldedLayout,
    isHfssStage,
    isMatrixSymmetric,
    isOpenChannel,
    effectiveHalfSymmetry,
    effectiveSymTuneLock,
    setPerCrossWidths: setPerCrossWidthsSynced,
    kcal3dOpen,
    kcal3dW,
    kcalRowRef,
    kcalRowWidth,
    launchLocalHfss,
    liveIrisScrewDepthsMap,
    liveTuneState,
    loading,
    matrixTargets,
    maxIrisScrewDepth,
    maxIters,
    notify,
    nudgeAllScrews,
    pairedScrewView,
    pendingRollbackRefreshRef,
    perIrisScrewDepths,
    perScrewDepths,
    physViewportMode,
    previewBusy,
    rackTab,
    recordTuningRound,
    refMatrix,
    refresh3DPreview,
    refreshHfssInstallations,
    resetCavityConfigFromSpec,
    resetEmChartH,
    resetEmInspW,
    resetHfssDrawerW,
    resetKcal3dW,
    resetLiveTune,
    resetStage3HfssW,
    resetStep5StageH,
    restoreTuningRound,
    resumeHfssAutoAsm,
    retryTapSweep,
    retryUnitSim,
    runCalibrationWizard: runCalibrationWizardSynced,
    runCncToleranceCheck,
    runSpaceMapping,
    s2HostRef,
    s2RightRef,
    s3HostRef,
    sceneData,
    scheduleCalibrationOnStep3Change,
    scheduleLive3DRefresh,
    scriptCopied,
    scriptFilename,
    scriptText,
    scriptTitle,
    selectedHfssVer,
    sendAutoAsmS2pToCme,
    setActiveStage,
    setActiveTab,
    setAutoAsmCoarseToFine,
    setAutoAsmFixedScrew,
    setAutoAsmJob,
    setAutoAsmMaxIters,
    setAutoAsmMode,
    setAutoAsmNominalIrisScrew,
    setAutoAsmShowGui,
    setAutoAsmTargetRl,
    setAutoAsmVerifyFull,
    setBottomChartMode,
    setCalData,
    setCavityConfig,
    setCustomHfssExe,
    setHfssDrawerOpen,
    setHfssHalfSymmetry,
    setHfssJob,
    setHfssManualPipeOpen,
    setHfssRightView,
    setHfssRunSim,
    setHoveredResonatorIdx,
    setKcal3dOpen,
    setMaxIters,
    setPairedScrewView,
    setPhysViewportMode,
    setRackTab,
    setReliabilitySubMode,
    setScriptText,
    setSelectedHfssVer,
    setSelectedPairKey,
    setStage2CalTab,
    setStage2Tab3Sub,
    setStep2PreviewPort,
    setStep2VpMode,
    setStep5LeftPct,
    setSymTuneLock,
    setTargetRl,
    setTimelineExpanded,
    setWizardStep,
    smChartOption,
    smData,
    solveRodLengthToTarget,
    solvingRod,
    miniaturizeSummary,
    spec,
    stage2CalTab,
    stage2Tab3Sub,
    stage3HfssW,
    startHfssAutoAsm,
    step1Unit3DSpec,
    step1UnitChart,
    step2PreviewPort,
    step2QeChart,
    step2Unit3DSpec,
    step2VpMode,
    step3CouplingChart,
    step3Dual3DSpec,
    step5LeftPct,
    step5RowRef,
    step5StageH,
    stopHfssAutoAsm,
    symTuneLock,
    syncHfssVariables,
    tapSweep,
    tapSweepErr,
    targetRl,
    timelineExpanded,
    tuningTimeline,
    unitSim,
    unitSimBusy,
    unitSimErr,
    updateCavityScrewDiameter,
    updateCrossPenLive,
    updateIrisScrewDepthLive,
    updateIrisScrewDiameter,
    updateIrisWidthLive,
    updateRodLengthLive,
    updateScrewDepth,
    updateTapHeightLive,
    wizardStep,
    writebackAutoAsmToWorkspace,
  }
}

export type EmWorkbenchController = ReturnType<typeof useEmWorkbenchController>
