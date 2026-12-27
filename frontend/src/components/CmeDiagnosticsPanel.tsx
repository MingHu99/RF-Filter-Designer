import { useEffect, useMemo, useRef, useState } from 'react'
import { Zap } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import {
  clampCmeScrewDepth,
  computeCavityClearances,
  computeMaxSafeScrewDepth,
  isMirrorSymmetricMatrix,
} from '../lib/cavityTelemetry'
import { useFilterStore } from '../store/useFilterStore'
import type { CmeResponseData } from '../types/filter'
import { CmeBenchHeroCard } from './cme/CmeBenchHeroCard'
import { CmeConvergenceBanner, CmeDiagnosticsCharts } from './cme/CmeDiagnosticsCharts'
import { CmeScrewDiagnosticsTable } from './cme/CmeScrewDiagnosticsTable'
import { CmeSourceControls } from './cme/CmeSourceControls'
import {
  buildCmeChartOptions,
  computeCmeBenchHeroStats,
  computeCmeWriteBackPreview,
  resolveCmeFilterFamily,
} from './cme/cmeHelpers'
import { useCmeExtraction } from './cme/useCmeExtraction'
import { MultiTraceAndGatingCard } from './cme/MultiTraceAndGatingCard'
import { PlanarTrimRevisionCard } from './cme/PlanarTrimRevisionCard'
import { ScrewWriteBackModal } from './cme/ScrewWriteBackModal'
import { useContainerWidth, useResizablePane } from './ui/SplitResizer'

export function CmeDiagnosticsPanel() {
  const {
    currentProjectId,
    spec,
    goldenResult,
    activeMatrix,
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
    symTuneLock,
    hoveredResonatorIdx,
    coTuneSplitOpen,
    zenFocusMode,
    benchSource,
    theme,
    setBenchSource,
    pendingCmePull,
    replaceActiveMatrix,
    applyCmeScrewRecommendations,
    setHoveredResonatorIdx,
    setCmeRecommendedDepths,
    setCoTuneSplitOpen,
    clearStageStale,
    clearPendingCmePull,
    notify,
    cmeS2pText,
    cmeSourceLabel,
    cmeResultData,
    setCmeState,
  } = useFilterStore(
    useShallow((s) => ({
      currentProjectId: s.currentProjectId,
      spec: s.spec,
      goldenResult: s.goldenResult,
      activeMatrix: s.activeMatrix,
      cavityConfig: s.cavityConfig,
      emSmData: s.emSmData,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      symTuneLock: s.symTuneLock,
      hoveredResonatorIdx: s.hoveredResonatorIdx,
      coTuneSplitOpen: s.coTuneSplitOpen,
      zenFocusMode: s.zenFocusMode,
      benchSource: s.benchSource,
      theme: s.theme,
      setBenchSource: s.setBenchSource,
      pendingCmePull: s.pendingCmePull,
      replaceActiveMatrix: s.replaceActiveMatrix,
      applyCmeScrewRecommendations: s.applyCmeScrewRecommendations,
      setHoveredResonatorIdx: s.setHoveredResonatorIdx,
      setCmeRecommendedDepths: s.setCmeRecommendedDepths,
      setCoTuneSplitOpen: s.setCoTuneSplitOpen,
      clearStageStale: s.clearStageStale,
      clearPendingCmePull: s.clearPendingCmePull,
      notify: s.notify,
      cmeS2pText: s.cmeS2pText,
      cmeSourceLabel: s.cmeSourceLabel,
      cmeResultData: s.cmeResultData,
      setCmeState: s.setCmeState,
    })),
  )
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const synthTriggerRef = useRef<HTMLButtonElement | null>(null)
  const synthPopoverRef = useRef<HTMLDivElement | null>(null)
  const cmeBodyRef = useRef<HTMLDivElement | null>(null)
  const cmeTopRowRef = useRef<HTMLDivElement | null>(null)
  const [synthPos, setSynthPos] = useState<{ top: number; left: number } | null>(null)
  const filterFamily = resolveCmeFilterFamily(cavityConfig.filterKind, spec.filter_type)
  const isCoaxFamily = filterFamily === 'coaxial_cavity'
  const cmeBodyWidth = useContainerWidth(cmeBodyRef, 1180)
  const cmeTopRowWidth = useContainerWidth(cmeTopRowRef, 780)
  const isCmeWide = cmeBodyWidth >= 880
  const isCmeTopWide = cmeTopRowWidth >= 560
  const [cmeLeftW, adjustCmeLeftW, resetCmeLeftW] = useResizablePane(
    'cme_left_w',
    320,
    260,
    420,
    {
      containerRef: cmeBodyRef,
      axis: 'width',
      minSiblingPx: 460,
      otherPanePx: 6,
    },
  )
  const [cmeMapW, adjustCmeMapW, resetCmeMapW] = useResizablePane(
    'cme_minimap_w',
    240,
    190,
    380,
    {
      containerRef: cmeTopRowRef,
      axis: 'width',
      minSiblingPx: 280,
      otherPanePx: 6,
    },
  )
  const s2pText = cmeS2pText
  const sourceLabel = cmeSourceLabel
  const result = (cmeResultData as CmeResponseData | null) ?? null
  const [removePhase, setRemovePhase] = useState<boolean>(true)
  const [fitLoss, setFitLoss] = useState<'uniform' | 'nonuniform' | 'none'>('uniform')
  const [useGoldenGuide, setUseGoldenGuide] = useState<boolean>(true)
  const [allowCornerParasitics, setAllowCornerParasitics] = useState<boolean>(false)
  const [smoothWindow, setSmoothWindow] = useState<number>(0)
  const [autoExtractOnUpload, setAutoExtractOnUpload] = useState<boolean>(true)
  const [synthOpen, setSynthOpen] = useState<boolean>(false)
  const [detunePct, setDetunePct] = useState<number>(12)
  const [synthQu, setSynthQu] = useState<number>(2500)
  const [noiseDb, setNoiseDb] = useState<number>(-60)

  const referenceMatrix = goldenResult?.matrix ?? activeMatrix
  const isRefMatrixSymmetric = useMemo(
    () => isMirrorSymmetricMatrix(referenceMatrix),
    [referenceMatrix],
  )

  // Closed-loop screw write-back selection & modal state
  const [applyModalOpen, setApplyModalOpen] = useState<boolean>(false)
  const [applySymmetric, setApplySymmetric] = useState<boolean>(
    symTuneLock && isRefMatrixSymmetric,
  )
  const [applyPostAction, setApplyPostAction] = useState<'apply_only' | 'sync_hfss' | 'sync_and_solve'>('sync_hfss')
  const [showMiniMap, setShowMiniMap] = useState<boolean>(true)

  useEffect(() => {
    setApplySymmetric(symTuneLock && isRefMatrixSymmetric)
  }, [symTuneLock, isRefMatrixSymmetric])

  const {
    loading,
    pullingHfss,
    err,
    setErr,
    warnings,
    elapsedMs,
    recomputedForGeom,
    selectedCavities,
    setSelectedCavities,
    loadedSourceKind,
    handleFileUpload,
    handlePullFromHfss,
    handleGenerateSynthetic,
    cancelExtract,
    runExtract,
  } = useCmeExtraction({
    currentProjectId,
    spec,
    goldenResult,
    activeMatrix,
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
    s2pText,
    result,
    setBenchSource,
    setCmeRecommendedDepths,
    setCmeState,
    clearStageStale,
    notify,
    removePhase,
    fitLoss,
    useGoldenGuide,
    allowCornerParasitics,
    smoothWindow,
    autoExtractOnUpload,
    detunePct,
    synthQu,
    noiseDb,
    setApplyModalOpen,
  })

  useEffect(() => {
    if (!synthOpen) {
      setSynthPos(null)
      return
    }
    const updatePos = () => {
      const btn = synthTriggerRef.current
      if (!btn) return
      const rect = btn.getBoundingClientRect()
      const popW = 256
      const popH = 210
      const left = Math.max(8, Math.min(rect.left, window.innerWidth - popW - 8))
      const top =
        rect.bottom + 6 + popH > window.innerHeight - 8 && rect.top - popH - 6 > 8
          ? rect.top - popH - 6
          : rect.bottom + 6
      setSynthPos({ top, left })
    }
    updatePos()
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node
      if (
        synthPopoverRef.current?.contains(target) ||
        synthTriggerRef.current?.contains(target)
      ) {
        return
      }
      setSynthOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        setSynthOpen(false)
      }
    }
    window.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey)
    window.addEventListener('resize', updatePos)
    window.addEventListener('scroll', updatePos, true)
    return () => {
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('resize', updatePos)
      window.removeEventListener('scroll', updatePos, true)
    }
  }, [synthOpen])

  const handledPullNonceRef = useRef<number | null>(null)
  const pullHfssRef = useRef(handlePullFromHfss)
  pullHfssRef.current = handlePullFromHfss
  useEffect(() => {
    if (!pendingCmePull) return
    if (handledPullNonceRef.current === pendingCmePull.nonce) return
    handledPullNonceRef.current = pendingCmePull.nonce
    const mode = pendingCmePull.mode
    clearPendingCmePull()
    void pullHfssRef.current(mode)
  }, [pendingCmePull, clearPendingCmePull])

  const applyExtractedToWorkbench = () => {
    if (!result) return
    const status = replaceActiveMatrix(result.extracted_matrix.matrix)
    if (!status.ok && status.error) {
      setErr(status.error)
      notify('error', '矩阵回填失败', status.error)
    } else {
      setErr(null)
      notify('success', '已将提取矩阵回填至综合调谐器')
    }
  }

  // Compute preview rows for 1-click CME -> Step 5 / HFSS write-back modal
  const writeBackPreview = useMemo(
    () =>
      computeCmeWriteBackPreview({
        result,
        selectedCavities,
        applySymmetric,
        emSmData,
        emLiveTuneOverrides,
        cavityConfig,
      }),
    [result, selectedCavities, applySymmetric, emSmData, emLiveTuneOverrides, cavityConfig],
  )

  const handleConfirmApplyScrews = () => {
    if (!result || selectedCavities.length === 0) return
    const clr = computeCavityClearances(
      cavityConfig,
      emSmData,
      emLiveTuneOverrides,
      Math.max(spec.order, result.resonator_detunings.length),
    )
    const updates = result.resonator_detunings
      .filter((d) => selectedCavities.includes(d.index) && d.recommended_screw_depth_mm != null)
      .map((d) => {
        const idx = Math.max(0, d.index - 1)
        const rodLen = clr.rods[idx] ?? cavityConfig.rodLengthMm
        const screwD =
          cavityConfig.tuningScrewDiametersByCavity?.[d.index] ?? cavityConfig.tuningScrewDiameterMm
        const maxD = computeMaxSafeScrewDepth(cavityConfig, clr.cavH, rodLen, screwD)
        const safeDepth = clampCmeScrewDepth(cavityConfig, maxD, d.recommended_screw_depth_mm!)
        return { index: d.index, depthMm: safeDepth }
      })
    if (updates.length === 0) return
    applyCmeScrewRecommendations(updates, {
      symmetric: applySymmetric,
      postAction: applyPostAction,
    })
    setApplyModalOpen(false)
  }

  const { overlayOption, detuningBarOption, couplingBarOption } = useMemo(
    () => buildCmeChartOptions(result, theme),
    [result, theme],
  )

  const selectableIndices = useMemo(
    () =>
      (result?.resonator_detunings ?? [])
        .filter((d) => d.recommended_screw_depth_mm != null)
        .map((d) => d.index),
    [result],
  )
  const allSelectableChecked =
    selectableIndices.length > 0 && selectableIndices.every((idx) => selectedCavities.includes(idx))

  const benchHeroStats = useMemo(
    () =>
      computeCmeBenchHeroStats({
        result,
        spec,
        cavityConfig,
        emSmData,
        emLiveTuneOverrides,
      }),
    [
      result,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.return_loss_db,
      spec.order,
      cavityConfig,
      emSmData,
      emLiveTuneOverrides,
    ],
  )

  return (
    <div
      className="flex h-full flex-col overflow-hidden text-xs"
      style={{ background: 'var(--s0)' }}
    >
      <div className="flex-1 min-h-0 flex flex-col gap-1.5 overflow-y-auto p-1.5">
        <CmeSourceControls
          loading={loading}
          pullingHfss={pullingHfss}
          sourceLabel={sourceLabel}
          fileInputRef={fileInputRef}
          handleFileUpload={handleFileUpload}
          handlePullFromHfss={handlePullFromHfss}
          synthOpen={synthOpen}
          setSynthOpen={setSynthOpen}
          synthTriggerRef={synthTriggerRef}
          synthPopoverRef={synthPopoverRef}
          synthPos={synthPos}
          detunePct={detunePct}
          setDetunePct={setDetunePct}
          noiseDb={noiseDb}
          setNoiseDb={setNoiseDb}
          synthQu={synthQu}
          setSynthQu={setSynthQu}
          referenceMatrix={referenceMatrix}
          handleGenerateSynthetic={handleGenerateSynthetic}
          result={result}
          applyExtractedToWorkbench={applyExtractedToWorkbench}
          zenFocusMode={zenFocusMode}
          coTuneSplitOpen={coTuneSplitOpen}
          setCoTuneSplitOpen={setCoTuneSplitOpen}
          filterFamily={filterFamily}
          s2pText={s2pText}
          runExtract={runExtract}
          cancelExtract={cancelExtract}
          removePhase={removePhase}
          setRemovePhase={setRemovePhase}
          specOrder={spec.order}
          useGoldenGuide={useGoldenGuide}
          setUseGoldenGuide={setUseGoldenGuide}
          allowCornerParasitics={allowCornerParasitics}
          setAllowCornerParasitics={setAllowCornerParasitics}
          fitLoss={fitLoss}
          setFitLoss={setFitLoss}
          smoothWindow={smoothWindow}
          setSmoothWindow={setSmoothWindow}
          autoExtractOnUpload={autoExtractOnUpload}
          setAutoExtractOnUpload={setAutoExtractOnUpload}
          err={err}
          setErr={setErr}
          warnings={warnings}
          cavityConfig={cavityConfig}
        />

        {result && (
          <div className="flex flex-col gap-1.5">
            {/* V4/V6 Convergence Banner + Mini-Map Toggle */}
            <CmeConvergenceBanner
              result={result}
              elapsedMs={elapsedMs}
              recomputedForGeom={recomputedForGeom}
              showMiniMap={showMiniMap}
              setShowMiniMap={setShowMiniMap}
            />

            {/* V7 Container-Aware 3-Column Bench Workbench: Draggable Hero Card | Fit Chart | Draggable/Collapsible Mini-Map */}
            <div
              ref={cmeBodyRef}
              className={`flex gap-1.5 items-stretch ${isCmeWide ? 'flex-row' : 'flex-col'}`}
            >
              {/* LEFT COLUMN: ISO Metric Pitch-Turn Hero Card + Radial RL Gauge + Screw Priority Queue ([C2]) */}
              {benchHeroStats && (
                <CmeBenchHeroCard
                  benchHeroStats={benchHeroStats}
                  filterFamily={filterFamily}
                  isCoaxFamily={isCoaxFamily}
                  isCmeWide={isCmeWide}
                  cmeLeftW={cmeLeftW}
                  adjustCmeLeftW={adjustCmeLeftW}
                  resetCmeLeftW={resetCmeLeftW}
                  loadedSourceKind={loadedSourceKind}
                  benchSource={benchSource}
                  result={result}
                  handlePullFromHfss={handlePullFromHfss}
                  onFileClick={() => fileInputRef.current?.click()}
                  handleGenerateSynthetic={handleGenerateSynthetic}
                  cavityConfig={cavityConfig}
                  hoveredResonatorIdx={hoveredResonatorIdx}
                  setHoveredResonatorIdx={setHoveredResonatorIdx}
                  selectedCavities={selectedCavities}
                  setSelectedCavities={setSelectedCavities}
                  loading={loading}
                  pullingHfss={pullingHfss}
                  setApplyModalOpen={setApplyModalOpen}
                />
              )}

              {/* RIGHT COLUMN: Fit Chart + Draggable/Collapsible Embedded Folded Cavity Detuning Mini-Map + Bars + Write-Back Table */}
              <div className="flex-1 flex flex-col gap-1.5 min-w-0">
                <CmeDiagnosticsCharts
                  result={result}
                  isCoaxFamily={isCoaxFamily}
                  sourceLabel={sourceLabel}
                  overlayOption={overlayOption}
                  detuningBarOption={detuningBarOption}
                  couplingBarOption={couplingBarOption}
                  isCmeTopWide={isCmeTopWide}
                  cmeTopRowRef={cmeTopRowRef}
                  cmeMapW={cmeMapW}
                  adjustCmeMapW={adjustCmeMapW}
                  resetCmeMapW={resetCmeMapW}
                  showMiniMap={showMiniMap}
                  setShowMiniMap={setShowMiniMap}
                  goldenResultTopology={goldenResult?.topology}
                  specTopology={spec.topology}
                  hoveredResonatorIdx={hoveredResonatorIdx}
                  setHoveredResonatorIdx={setHoveredResonatorIdx}
                  selectedCavities={selectedCavities}
                  setSelectedCavities={setSelectedCavities}
                />
                <CmeScrewDiagnosticsTable
                  result={result}
                  filterFamily={filterFamily}
                  isCoaxFamily={isCoaxFamily}
                  selectedCavities={selectedCavities}
                  setSelectedCavities={setSelectedCavities}
                  selectableIndices={selectableIndices}
                  allSelectableChecked={allSelectableChecked}
                  hoveredResonatorIdx={hoveredResonatorIdx}
                  setHoveredResonatorIdx={setHoveredResonatorIdx}
                  cavityConfig={cavityConfig}
                />
              </div>
            </div>
          </div>
        )}

        {/* Multi-Trace S2P Compare Workbench & VNA Time-Domain Gating */}
        <MultiTraceAndGatingCard />
        {/* Wideband Dispersive CME + Planar/Waveguide Rev2 Trim Guidance + Batch S2P Overlay */}
        <PlanarTrimRevisionCard />
      </div>

      {/* Docked flex-none Write-Back Footer (outside overflow-y-auto so .rf-panel overflow:hidden never breaks stickiness) */}
      {result && isCoaxFamily && selectableIndices.length > 0 && (
        <div
          className="rf-pnf flex-none justify-between z-20"
          style={{
            background: 'var(--s2)',
            borderTop: '1px solid var(--ln2)',
          }}
        >
          <span className="text-[11px] min-w-0 truncate" style={{ color: 'var(--t2)' }}>
            已选 {selectedCavities.length}/{selectableIndices.length} 腔 · 回写至 ② 窗与螺钉后可直接同步 HFSS 求解
          </span>
          <button
            type="button"
            disabled={selectedCavities.length === 0}
            onClick={() => setApplyModalOpen(true)}
            className="rf-btn pri shrink-0"
            title={
              selectedCavities.length === 0
                ? '请先在诊断表或热力图中勾选至少 1 个需要回写的谐振腔'
                : '将勾选腔体的推荐螺钉深度一键回写至 ② 窗与螺钉 3D 模型并可选同步至 HFSS'
            }
          >
            <Zap className="h-3.5 w-3.5 fill-current" />
            一键回写并同步 ({selectedCavities.length})
          </button>
        </div>
      )}

      {/* 1-Click CME -> 3D / HFSS Write-Back Preview Modal (V7 Semantic Tokens) */}
      <ScrewWriteBackModal
        open={applyModalOpen}
        converged={Boolean(result?.converged)}
        isRefMatrixSymmetric={isRefMatrixSymmetric}
        applySymmetric={applySymmetric && isRefMatrixSymmetric}
        onApplySymmetricChange={(v) => setApplySymmetric(isRefMatrixSymmetric ? v : false)}
        applyPostAction={applyPostAction}
        onApplyPostActionChange={setApplyPostAction}
        rows={writeBackPreview}
        minSafeClearanceMm={cavityConfig.postStyle === 'hollow_post' ? 0.2 : 0.7}
        onClose={() => setApplyModalOpen(false)}
        onConfirm={handleConfirmApplyScrews}
      />
    </div>
  )
}
