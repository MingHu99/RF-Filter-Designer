import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { Loader2, Play, X } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope } from '../lib/apiClient'
import { computeCavityClearances } from '../lib/cavityTelemetry'
import {
  isPcbOrSiwFilterKind,
  isPlanarLpfKind,
} from '../lib/payloads/planarAndWaveguidePayload'
import { useFilterStore } from '../store/useFilterStore'
import type { CavityThermalMaterial } from '../types/filter'
import { METAL_BY_ID, formatDualMaterialLabel } from './em/MaterialDualSwatch'
import { PcbReliabilitySection } from './reliability/PcbReliabilitySection'
import {
  McChartBody,
  McInspectorSection,
  McSummaryStrip,
} from './reliability/McSubMode'
import {
  PowerChartBody,
  PowerInspectorSection,
  PowerSummaryStrip,
} from './reliability/PowerSubMode'
import {
  ReliabilityMatrixlessBanner,
  ReliabilityResultPanel,
} from './reliability/ReliabilityShared'
import {
  TdrChartBody,
  TdrInspectorSection,
  TdrSummaryStrip,
} from './reliability/TdrSubMode'
import {
  ThermalChartBody,
  ThermalInspectorSection,
  ThermalSummaryStrip,
} from './reliability/ThermalSubMode'
import {
  FALLBACK_THERMAL_MATERIALS,
  buildPowerHandlingOpts as buildPowerHandlingOptsPure,
  computeLiveBreakdownPower,
  computeMaxStoredEnergy,
  computeReliabilityDesignSig,
  resolveCavityThermalPresetId,
  resolveReliabilityTitle,
  resolveThermalDisplayMaterial,
  resolveTopDielClearanceMeta,
  resolveWaveguidePowerDims,
} from './reliability/reliabilityHelpers'
import {
  buildMonteCarloOption,
  buildPowerHandlingOption,
  buildTdrOption,
  buildThermalDriftOption,
} from './reliability/reliabilityCharts'
import { SensitivitySweepSection } from './reliability/SensitivitySweepSection'
import { useReliabilityAnalysis } from './reliability/useReliabilityAnalysis'
import { WidebandSpuriousSection } from './reliability/WidebandSpuriousSection'
import { SplitResizer, useResizablePane } from './ui/SplitResizer'

export function ReliabilityPanel() {
  const {
    spec,
    numPoints,
    spanFactor,
    masks,
    goldenResult,
    activeMatrix,
    activeStage,
    activeTab,
    coTuneSplitOpen,
    cavityConfig,
    emSmData,
    emSceneData,
    planarAsmConverged,
    wave3FamilyData,
    emLiveTuneOverrides,
    cavityMaterial,
    resonatorMaterial,
    timeDomain,
    monteCarlo,
    powerHandling,
    thermalDrift,
    specUnloadedQ,
    subMode,
    recentTasks,
    isAnalyzing,
    setReliabilitySubMode,
    setCavityConfig,
    setSpec,
    synthesize,
    clearStageStale,
    loadRecentTasks,
    restoreTask,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      numPoints: s.numPoints,
      spanFactor: s.spanFactor,
      masks: s.masks,
      goldenResult: s.goldenResult,
      activeMatrix: s.activeMatrix,
      activeStage: s.activeStage,
      activeTab: s.activeTab,
      coTuneSplitOpen: s.coTuneSplitOpen,
      cavityConfig: s.cavityConfig,
      emSmData: s.emSmData,
      emSceneData: s.emSceneData,
      planarAsmConverged: s.planarAsmConverged,
      wave3FamilyData: s.wave3FamilyData,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      cavityMaterial: s.cavityConfig.material,
      resonatorMaterial: s.cavityConfig.resonatorMaterial,
      timeDomain: s.timeDomain,
      monteCarlo: s.monteCarlo,
      powerHandling: s.powerHandling,
      thermalDrift: s.thermalDrift,
      specUnloadedQ: s.spec.unloaded_q,
      subMode: s.reliabilitySubMode,
      recentTasks: s.recentTasks,
      isAnalyzing: s.isAnalyzing,
      setReliabilitySubMode: s.setReliabilitySubMode,
      setCavityConfig: s.setCavityConfig,
      setSpec: s.setSpec,
      synthesize: s.synthesize,
      clearStageStale: s.clearStageStale,
      loadRecentTasks: s.loadRecentTasks,
      restoreTask: s.restoreTask,
      notify: s.notify,
    })),
  )
  const hasActiveMatrix = activeMatrix !== null
  const isCoaxial = cavityConfig.filterKind === 'coaxial_cavity'
  const isWaveguide = cavityConfig.filterKind === 'waveguide_iris'
  const isPcbOrSiw = isPcbOrSiwFilterKind(cavityConfig.filterKind)
  const isPlanarSteppedLpf = isPlanarLpfKind(cavityConfig.filterKind)
  const isMatrixlessLpf = !hasActiveMatrix && isPlanarSteppedLpf
  const isReliabilityVisible =
    activeStage === 'analysis' && activeTab === 'reliability' && !coTuneSplitOpen
  const isTdrVisible = isReliabilityVisible && subMode === 'tdr'

  const lpfAutoSwitchKeyRef = useRef<string | null>(null)
  const liveDesignSig = useMemo(
    () => computeReliabilityDesignSig({ spec, cavityConfig, activeMatrix }),
    [
      spec.filter_type,
      spec.order,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.return_loss_db,
      spec.topology,
      spec.unloaded_q,
      cavityConfig.filterKind,
      activeMatrix,
    ],
  )

  const [tdWindow, setTdWindow] = useState<'hann' | 'blackman' | 'rect'>('hann')
  const [tdrComputedWindow, setTdrComputedWindow] = useState<'hann' | 'blackman' | 'rect'>('hann')
  const tdrAutoTriedSigRef = useRef<string | null>(null)
  const [mcPerturbMode, setMcPerturbMode] = useState<'cnc002' | 'matrix_gauss'>(
    isCoaxial ? 'cnc002' : 'matrix_gauss',
  )
  const effectiveMcMode: 'cnc002' | 'matrix_gauss' = isCoaxial ? mcPerturbMode : 'matrix_gauss'
  const [gasPressureKpa, setGasPressureKpa] = useState<number>(101.3)
  const [numSamples, setNumSamples] = useState(500)
  const [freqTolMhz, setFreqTolMhz] = useState(0.8)
  const [couplingTolPct, setCouplingTolPct] = useState(1.2)
  const [seed, setSeed] = useState(42)

  const {
    analysisEpochRef,
    cncTolBusy,
    cncTolData,
    clearCncToleranceData,
    cancelActiveAnalysis,
    runTimeDomainCancellable,
    runMonteCarloCancellable,
    runPowerHandlingCancellable,
    runThermalDriftCancellable,
    runPhysicalCncTolerance,
  } = useReliabilityAnalysis({
    activeMatrix,
    isMatrixlessLpf,
    spec,
    numPoints,
    spanFactor,
    masks,
    loadRecentTasks,
    notify,
    liveDesignSig,
    isCoaxial,
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
    goldenResult,
    specUnloadedQ,
    clearStageStale,
  })

  // P0-07: Force Monte Carlo to matrix_gauss and purge stale coax CNC data on non-coaxial filters
  useEffect(() => {
    if (!isCoaxial) {
      setMcPerturbMode('matrix_gauss')
      clearCncToleranceData()
    }
  }, [isCoaxial])

  // P1-06: Auto-prefer wideband spurious / PCB reliability view when entering Stage ⑤ for matrix-less planar LPF
  useEffect(() => {
    if (!isMatrixlessLpf) {
      lpfAutoSwitchKeyRef.current = null
      return
    }
    if (!isReliabilityVisible) return
    const key = `${cavityConfig.filterKind}|${spec.filter_type}`
    if (lpfAutoSwitchKeyRef.current === key) return
    lpfAutoSwitchKeyRef.current = key
    if (subMode !== 'spurious') {
      setReliabilitySubMode('spurious')
    }
  }, [isMatrixlessLpf, isReliabilityVisible, cavityConfig.filterKind, spec.filter_type, subMode, setReliabilitySubMode])

  const tdrSig = useMemo(
    () =>
      activeMatrix
        ? `${tdWindow}|${spec.center_freq_mhz}|${spec.bandwidth_mhz}|${spec.order}|${activeMatrix
            .map((r) => r.map((v) => v.toFixed(4)).join(','))
            .join(';')}`
        : null,
    [tdWindow, spec.center_freq_mhz, spec.bandwidth_mhz, spec.order, activeMatrix],
  )

  useEffect(() => {
    if (!isTdrVisible || !hasActiveMatrix || isMatrixlessLpf || !tdrSig || timeDomain !== null || isAnalyzing) return
    if (tdrAutoTriedSigRef.current === tdrSig) return
    tdrAutoTriedSigRef.current = tdrSig
    setTdrComputedWindow(tdWindow)
    void runTimeDomainCancellable(tdWindow)
  }, [isTdrVisible, hasActiveMatrix, isMatrixlessLpf, tdrSig, timeDomain, isAnalyzing, runTimeDomainCancellable, tdWindow])

  const liveClearanceSummary = useMemo(() => {
    const order = activeMatrix ? Math.max(1, activeMatrix.length - 2) : Math.max(1, spec.order)
    return computeCavityClearances(cavityConfig, emSmData, emLiveTuneOverrides, order)
  }, [activeMatrix, spec.order, emSmData, emLiveTuneOverrides, cavityConfig])

  const liveMinScrewGap = liveClearanceSummary.minClearanceMm

  const topDielClearanceMeta = useMemo(
    () =>
      resolveTopDielClearanceMeta({
        isCoaxial,
        cavityConfig,
        liveClearanceSummary,
        liveMinScrewGap,
      }),
    [isCoaxial, cavityConfig, liveClearanceSummary, liveMinScrewGap],
  )

  const waveguidePowerDims = useMemo(
    () =>
      resolveWaveguidePowerDims({
        centerFreqMhz: spec.center_freq_mhz,
        cavityWidthMm: cavityConfig.cavityWidthMm,
        cavityHeightMm: cavityConfig.cavityHeightMm,
        waveguideData: wave3FamilyData.waveguide,
        planarBestPayload:
          planarAsmConverged?.filterKind === 'waveguide_iris'
            ? (planarAsmConverged.bestPayload as Record<string, unknown> | null)
            : null,
        emSceneData,
      }),
    [
      spec.center_freq_mhz,
      cavityConfig.cavityWidthMm,
      cavityConfig.cavityHeightMm,
      wave3FamilyData.waveguide,
      planarAsmConverged,
      emSceneData,
    ],
  )

  const effectivePowerGapMm = useMemo(() => {
    if (isCoaxial) {
      return Math.min(100, Math.max(0.06, Number(liveMinScrewGap.toFixed(3))))
    }
    if (isWaveguide) {
      return Math.min(100, Math.max(0.06, Number(waveguidePowerDims.bMm.toFixed(3))))
    }
    return Math.min(100, Math.max(0.06, Number(cavityConfig.substrateHeightMm.toFixed(3))))
  }, [isCoaxial, isWaveguide, liveMinScrewGap, waveguidePowerDims.bMm, cavityConfig.substrateHeightMm])

  const effectivePowerZOhm = useMemo(() => {
    if (isCoaxial) return 75.0
    if (isWaveguide) return waveguidePowerDims.cavityZOhm
    const rawZ0 = Number.isFinite(cavityConfig.z0Ohm) && cavityConfig.z0Ohm > 0 ? cavityConfig.z0Ohm : 50.0
    return Number(Math.min(300, Math.max(10, rawZ0)).toFixed(2))
  }, [isCoaxial, isWaveguide, waveguidePowerDims.cavityZOhm, cavityConfig.z0Ohm])

  const buildPowerHandlingOpts = useCallback(
    () =>
      buildPowerHandlingOptsPure({
        gasPressureKpa,
        isCoaxial,
        isWaveguide,
        isPcbOrSiw,
        effectivePowerGapMm,
        effectivePowerZOhm,
        waveguidePowerDims,
        topDielClearanceMeta,
        waveguideData: (wave3FamilyData.waveguide ?? null) as Record<string, unknown> | null,
        cavityConfig,
      }),
    [
      gasPressureKpa,
      isCoaxial,
      isWaveguide,
      isPcbOrSiw,
      effectivePowerGapMm,
      effectivePowerZOhm,
      waveguidePowerDims,
      topDielClearanceMeta,
      wave3FamilyData.waveguide,
      cavityConfig.filterKind,
      cavityConfig.waveguideMode,
      cavityConfig.substrateEr,
    ],
  )
  const powerSyncSigRef = useRef<string | null>(null)
  const powerSyncSig = `${cavityConfig.filterKind}|${effectivePowerGapMm.toFixed(3)}|${effectivePowerZOhm.toFixed(1)}|${gasPressureKpa}`

  useEffect(() => {
    if (
      !isReliabilityVisible ||
      subMode !== 'power' ||
      !hasActiveMatrix ||
      isMatrixlessLpf ||
      powerHandling === null ||
      isAnalyzing
    ) {
      return
    }
    if (powerSyncSigRef.current === powerSyncSig) return
    const timer = window.setTimeout(() => {
      powerSyncSigRef.current = powerSyncSig
      void runPowerHandlingCancellable(buildPowerHandlingOpts())
    }, 200)
    return () => window.clearTimeout(timer)
  }, [
    isReliabilityVisible,
    subMode,
    hasActiveMatrix,
    isMatrixlessLpf,
    powerHandling,
    isAnalyzing,
    powerSyncSig,
    runPowerHandlingCancellable,
    buildPowerHandlingOpts,
  ])

  const [thermalMaterials, setThermalMaterials] = useState<CavityThermalMaterial[]>(
    FALLBACK_THERMAL_MATERIALS,
  )
  const [selectedMaterialId, setSelectedMaterialId] = useState<string>('aluminum_6061')
  const [cte, setCte] = useState(23.6)
  const [tcr, setTcr] = useState(0.0038)
  const [includeTcrLoss, setIncludeTcrLoss] = useState(true)
  const [deltaTemp, setDeltaTemp] = useState(50)
  const [isSyncedToCavity, setIsSyncedToCavity] = useState(true)
  const userOverrodeMaterialRef = useRef(false)

  // Keep thermal preset aligned with Stage ② housing & resonator dual materials unless user manually chose one
  const isMixedStage3 = cavityMaterial !== resonatorMaterial
  const stage2CompositeCte = useMemo(() => {
    const mH = METAL_BY_ID[cavityMaterial] ?? METAL_BY_ID.silver
    const mP = METAL_BY_ID[resonatorMaterial] ?? mH
    return Number((0.28 * mH.cte + 0.72 * mP.cte).toFixed(2))
  }, [cavityMaterial, resonatorMaterial])
  const stage2MaterialLabel = formatDualMaterialLabel(cavityMaterial, resonatorMaterial)

  const resyncMaterialToCavity = () => {
    userOverrodeMaterialRef.current = false
    setIsSyncedToCavity(true)
    if (isMixedStage3) {
      setSelectedMaterialId('stage2_mixed')
      setCte(stage2CompositeCte)
      setTcr(0.0038)
      return
    }
    const mappedId = resolveCavityThermalPresetId(cavityMaterial)
    const found = thermalMaterials.find((m) => m.id === mappedId)
    if (found) {
      setSelectedMaterialId(found.id)
      setCte(found.cte_ppm_per_c)
      setTcr(found.tcr_per_c)
    }
  }
  useEffect(() => {
    if (userOverrodeMaterialRef.current) return
    setIsSyncedToCavity(true)
    if (isMixedStage3) {
      setSelectedMaterialId('stage2_mixed')
      setCte(stage2CompositeCte)
      setTcr(0.0038)
      return
    }
    const mappedId = resolveCavityThermalPresetId(cavityMaterial)
    const found = thermalMaterials.find((m) => m.id === mappedId)
    if (found) {
      setSelectedMaterialId(found.id)
      setCte(found.cte_ppm_per_c)
      setTcr(found.tcr_per_c)
    }
  }, [cavityMaterial, resonatorMaterial, isMixedStage3, stage2CompositeCte, thermalMaterials])

  useEffect(() => {
    const controller = new AbortController()
    getJsonEnvelope<CavityThermalMaterial[]>('/api/v1/analyze/thermal/materials', {
      signal: controller.signal,
      timeoutMs: 15_000,
    })
      .then(({ data }) => {
        if (!controller.signal.aborted && Array.isArray(data) && data.length > 0) {
          setThermalMaterials(data)
        }
      })
      .catch(() => {
        // Keep handbook fallback presets if offline
      })
    return () => {
      controller.abort()
    }
  }, [])

  const selectedMaterial = useMemo(
    () => thermalMaterials.find((m) => m.id === selectedMaterialId) ?? null,
    [thermalMaterials, selectedMaterialId],
  )

  const displayMaterial = useMemo<CavityThermalMaterial>(
    () =>
      resolveThermalDisplayMaterial({
        selectedMaterial,
        selectedMaterialId,
        cavityMaterial,
        resonatorMaterial,
        thermalMaterials,
        stage2MaterialLabel,
        stage2CompositeCte,
        cte,
        tcr,
      }),
    [
      selectedMaterial,
      selectedMaterialId,
      cavityMaterial,
      resonatorMaterial,
      thermalMaterials,
      stage2MaterialLabel,
      stage2CompositeCte,
      cte,
      tcr,
    ],
  )

  const handleMaterialChange = (matId: string) => {
    userOverrodeMaterialRef.current = true
    setIsSyncedToCavity(false)
    setSelectedMaterialId(matId)
    const found = thermalMaterials.find((m) => m.id === matId)
    if (found) {
      setCte(found.cte_ppm_per_c)
      setTcr(found.tcr_per_c)
    }
  }

  const mcOption = useMemo<EChartsOption>(() => buildMonteCarloOption(monteCarlo), [monteCarlo])

  const powerOption = useMemo<EChartsOption>(
    () => buildPowerHandlingOption(powerHandling),
    [powerHandling],
  )

  const thermalOption = useMemo<EChartsOption>(
    () => buildThermalDriftOption(thermalDrift),
    [thermalDrift],
  )

  const tdrOption = useMemo<EChartsOption>(() => buildTdrOption(timeDomain), [timeDomain])

  const maxStoredEnergy = useMemo(() => computeMaxStoredEnergy(powerHandling), [powerHandling])

  const liveBreakdownPower = useMemo(
    () =>
      computeLiveBreakdownPower({
        effectivePowerGapMm,
        gasPressureKpa,
        maxStoredEnergy,
        powerHandling,
        bandwidthMhz: spec.bandwidth_mhz,
        centerFreqMhz: spec.center_freq_mhz,
      }),
    [effectivePowerGapMm, gasPressureKpa, maxStoredEnergy, powerHandling, spec.bandwidth_mhz, spec.center_freq_mhz],
  )

  const relHostRef = useRef<HTMLDivElement | null>(null)
  const [inspWidth, adjustInspWidth, resetInspWidth] = useResizablePane(
    'stage4_insp',
    276,
    228,
    440,
    {
      containerRef: relHostRef,
      axis: 'width',
      minSiblingPx: 420,
      otherPanePx: 6,
    },
  )

  const title = resolveReliabilityTitle(subMode)

  if (subMode === 'spurious') return <WidebandSpuriousSection isActiveVisible={isReliabilityVisible} />
  if (subMode === 'sensitivity') return <SensitivitySweepSection isActiveVisible={isReliabilityVisible} />

  return (
    <div
      ref={relHostRef}
      className="w-full h-full flex flex-col lg:flex-row overflow-hidden text-xs"
      style={{ background: 'var(--s0)' }}
    >
      {/* Draggable Left Parameter Inspector (.rf-insp) */}
      <aside
        className="rf-insp rf-split-lg max-h-[42vh] lg:max-h-none border-r-0"
        style={{ '--pane-w': `${inspWidth}px` } as React.CSSProperties}
      >
        <div className="rf-pnh">
          <b>{title}</b>
          <div className="flex-1" />
          <span className="rf-tag">参数</span>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto">
          {subMode === 'tdr' && (
            <TdrInspectorSection
              tdWindow={tdWindow}
              onWindowChange={(nextWin) => {
                setTdWindow(nextWin)
                if (hasActiveMatrix && !isMatrixlessLpf) {
                  tdrAutoTriedSigRef.current = null
                  setTdrComputedWindow(nextWin)
                  void runTimeDomainCancellable(nextWin)
                }
              }}
            />
          )}

          {subMode === 'mc' && (
            <McInspectorSection
              isCoaxial={isCoaxial}
              effectiveMcMode={effectiveMcMode}
              setMcPerturbMode={setMcPerturbMode}
              numSamples={numSamples}
              setNumSamples={setNumSamples}
              freqTolMhz={freqTolMhz}
              setFreqTolMhz={setFreqTolMhz}
              couplingTolPct={couplingTolPct}
              setCouplingTolPct={setCouplingTolPct}
              seed={seed}
              setSeed={setSeed}
              cavityConfig={cavityConfig}
              cncTolBusy={cncTolBusy}
              isAnalyzing={isAnalyzing}
              hasActiveMatrix={hasActiveMatrix}
              isMatrixlessLpf={isMatrixlessLpf}
              runPhysicalCncTolerance={runPhysicalCncTolerance}
              cncTolData={cncTolData}
              setCavityConfig={setCavityConfig}
              notify={notify}
              monteCarlo={monteCarlo}
              specReturnLossDb={spec.return_loss_db}
              setSpec={setSpec}
              synthesize={synthesize}
            />
          )}

          {subMode === 'power' && (
            <PowerInspectorSection
              specUnloadedQ={specUnloadedQ}
              gasPressureKpa={gasPressureKpa}
              setGasPressureKpa={setGasPressureKpa}
              isCoaxial={isCoaxial}
              isWaveguide={isWaveguide}
              liveMinScrewGap={liveMinScrewGap}
              topDielClearanceMeta={topDielClearanceMeta}
              cavityConfig={cavityConfig}
              powerHandling={powerHandling}
              waveguidePowerDims={waveguidePowerDims}
              effectivePowerZOhm={effectivePowerZOhm}
              setCavityConfig={setCavityConfig}
              notify={notify}
            />
          )}

          {subMode === 'thermal' && (
            <ThermalInspectorSection
              isMixedStage3={isMixedStage3}
              isSyncedToCavity={isSyncedToCavity}
              cavityMaterial={cavityMaterial}
              resonatorMaterial={resonatorMaterial}
              selectedMaterialId={selectedMaterialId}
              thermalMaterials={thermalMaterials}
              stage2MaterialLabel={stage2MaterialLabel}
              stage2CompositeCte={stage2CompositeCte}
              cte={cte}
              tcr={tcr}
              includeTcrLoss={includeTcrLoss}
              deltaTemp={deltaTemp}
              displayMaterial={displayMaterial}
              isCoaxial={isCoaxial}
              isWaveguide={isWaveguide}
              isAnalyzing={isAnalyzing}
              hasActiveMatrix={hasActiveMatrix}
              isMatrixlessLpf={isMatrixlessLpf}
              thermalDrift={thermalDrift}
              runThermalDriftCancellable={runThermalDriftCancellable}
              userOverrodeMaterialRef={userOverrodeMaterialRef}
              setIsSyncedToCavity={setIsSyncedToCavity}
              setSelectedMaterialId={setSelectedMaterialId}
              setCte={setCte}
              setTcr={setTcr}
              setDeltaTemp={setDeltaTemp}
              setIncludeTcrLoss={setIncludeTcrLoss}
              resyncMaterialToCavity={resyncMaterialToCavity}
              handleMaterialChange={handleMaterialChange}
              cavityConfig={cavityConfig}
              setCavityConfig={setCavityConfig}
              setSpec={setSpec}
              synthesize={synthesize}
              notify={notify}
              specCenterFreqMhz={spec.center_freq_mhz}
              specBandwidthMhz={spec.bandwidth_mhz}
            />
          )}
        </div>

        {/* Sticky Inspector Run CTA Footer (.rf-pnf) */}
        <div className="rf-pnf">
          <button
            type="button"
            disabled={isAnalyzing || cncTolBusy || !hasActiveMatrix || isMatrixlessLpf}
            title={
              isMatrixlessLpf
                ? '平面低通无带通耦合矩阵，请使用右侧 PCB 专属可靠性套件或切换至宽带寄生视图'
                : !hasActiveMatrix
                  ? '请先在 ① 综合与拓扑运行综合生成耦合矩阵'
                  : isAnalyzing || cncTolBusy
                    ? '分析任务正在运行中，可点击右侧「取消」中断'
                    : undefined
            }
            onClick={() => {
              if (isMatrixlessLpf) return
              if (subMode === 'tdr') {
                tdrAutoTriedSigRef.current = tdrSig
                setTdrComputedWindow(tdWindow)
                void runTimeDomainCancellable(tdWindow)
              } else if (subMode === 'mc') {
                if (effectiveMcMode === 'cnc002' && isCoaxial) {
                  const startEpoch = analysisEpochRef.current
                  const startSig = computeReliabilityDesignSig(useFilterStore.getState())
                  void runPhysicalCncTolerance().then((cnc) => {
                    if (
                      analysisEpochRef.current !== startEpoch ||
                      computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
                    ) {
                      return
                    }
                    const derivedSigmaF =
                      cnc && Number.isFinite(cnc.worst_3sigma_df_mhz) && cnc.worst_3sigma_df_mhz > 0
                        ? Number(Math.max(0.05, cnc.worst_3sigma_df_mhz / 3).toFixed(3))
                        : freqTolMhz
                    const derivedCoupPct =
                      cnc &&
                      typeof cnc.derived_coupling_tol_pct === 'number' &&
                      Number.isFinite(cnc.derived_coupling_tol_pct) &&
                      cnc.derived_coupling_tol_pct > 0
                        ? Number(Math.max(0.1, cnc.derived_coupling_tol_pct).toFixed(3))
                        : couplingTolPct
                    if (cnc) {
                      setFreqTolMhz(derivedSigmaF)
                      setCouplingTolPct(derivedCoupPct)
                    }
                    void runMonteCarloCancellable({
                      num_samples: numSamples,
                      freq_tol_mhz: derivedSigmaF,
                      coupling_tol_pct: derivedCoupPct,
                      seed,
                    })
                  })
                } else {
                  void runMonteCarloCancellable({
                    num_samples: numSamples,
                    freq_tol_mhz: freqTolMhz,
                    coupling_tol_pct: couplingTolPct,
                    seed,
                  })
                }
              } else if (subMode === 'power') {
                powerSyncSigRef.current = powerSyncSig
                void runPowerHandlingCancellable(buildPowerHandlingOpts())
              } else {
                void runThermalDriftCancellable(cte, deltaTemp, {
                  material_id:
                    selectedMaterialId === 'custom' || selectedMaterialId === 'stage2_mixed'
                      ? null
                      : selectedMaterialId,
                  tcr_per_c: includeTcrLoss ? tcr : 0.0,
                })
              }
            }}
            className="rf-btn acc flex-1"
          >
            {isAnalyzing || cncTolBusy ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Play className="w-3 h-3 fill-current" />
            )}
            {isAnalyzing || cncTolBusy
              ? '计算中...'
              : subMode === 'tdr'
                ? '刷新时域 TDR / IFFT'
                : subMode === 'mc'
                  ? '运行良率分析'
                  : subMode === 'power'
                    ? '计算峰值电压 / 储能'
                    : '运行温漂仿真'}
          </button>
          {(isAnalyzing || cncTolBusy) && (
            <button
              type="button"
              onClick={cancelActiveAnalysis}
              className="rf-btn danger shrink-0"
              title="立即中断当前正在运行的可靠性分析"
            >
              <X className="w-3 h-3" /> 取消
            </button>
          )}
        </div>
      </aside>
      <SplitResizer
        direction="horizontal"
        onResize={adjustInspWidth}
        onReset={resetInspWidth}
        className="hidden lg:flex"
      />

      {/* Right Results Stage: V4 .rf-kstrip + Full-Height .rf-panel EChart + History Strip */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-1.5 gap-1.5 overflow-y-auto">
        {isMatrixlessLpf && (
          <ReliabilityMatrixlessBanner
            title={title}
            onSwitchToSpurious={() => setReliabilitySubMode('spurious')}
          />
        )}

        {subMode === 'tdr' && !isMatrixlessLpf && (
          <TdrSummaryStrip timeDomain={timeDomain} tdrComputedWindow={tdrComputedWindow} />
        )}
        {subMode === 'mc' && !isMatrixlessLpf && (
          <McSummaryStrip
            monteCarlo={monteCarlo}
            isCoaxial={isCoaxial}
            effectiveMcMode={effectiveMcMode}
            cncTolData={cncTolData}
          />
        )}
        {subMode === 'power' && !isMatrixlessLpf && (
          <PowerSummaryStrip
            gasPressureKpa={gasPressureKpa}
            powerHandling={powerHandling}
            liveBreakdownPower={liveBreakdownPower}
            topDielClearanceMeta={topDielClearanceMeta}
            liveMinScrewGap={liveMinScrewGap}
            isCoaxial={isCoaxial}
            isWaveguide={isWaveguide}
            waveguidePowerDims={waveguidePowerDims}
            cavityConfig={cavityConfig}
            effectivePowerGapMm={effectivePowerGapMm}
            effectivePowerZOhm={effectivePowerZOhm}
            maxStoredEnergy={maxStoredEnergy}
          />
        )}
        {subMode === 'thermal' && !isMatrixlessLpf && (
          <ThermalSummaryStrip thermalDrift={thermalDrift} />
        )}

        {/* For PCB / SIW topologies, show the dedicated PCB/SIW Reliability Suite (auto-expanded for matrix-less LPF) */}
        {(subMode !== 'tdr' || isMatrixlessLpf) && isPcbOrSiw && (
          <PcbReliabilitySection defaultExpanded={isMatrixlessLpf} />
        )}

        <ReliabilityResultPanel
          title={title}
          hasActiveResult={Boolean(
            subMode === 'tdr'
              ? timeDomain
              : subMode === 'mc'
                ? monteCarlo
                : subMode === 'power'
                  ? powerHandling
                  : thermalDrift,
          )}
          recentTasks={recentTasks}
          restoreTask={restoreTask}
        >
          {isMatrixlessLpf ? (
            <div className="h-full flex flex-col items-center justify-center gap-2 px-4 text-center" style={{ color: 'var(--t3)' }}>
              <span>当前为无耦合矩阵平面低通 (LPF) 拓扑，带通矩阵{title}曲线已停用。</span>
              <button
                type="button"
                onClick={() => setReliabilitySubMode('spurious')}
                className="rf-btn sm pri"
              >
                前往宽带寄生分析 (LPF 原生支持)
              </button>
            </div>
          ) : subMode === 'tdr' ? (
            <TdrChartBody timeDomain={timeDomain} tdrOption={tdrOption} isAnalyzing={isAnalyzing} />
          ) : subMode === 'mc' ? (
            <McChartBody monteCarlo={monteCarlo} mcOption={mcOption} />
          ) : subMode === 'power' ? (
            <PowerChartBody powerHandling={powerHandling} powerOption={powerOption} />
          ) : (
            <ThermalChartBody thermalDrift={thermalDrift} thermalOption={thermalOption} />
          )}
        </ReliabilityResultPanel>
      </div>
    </div>
  )
}
