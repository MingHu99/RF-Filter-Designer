import type React from 'react'
import { useCallback, useEffect, useRef } from 'react'
import {
  Lock,
  Play,
  Sparkles,
  Zap,
} from 'lucide-react'
import { EChartBox } from '../EChartBox'
import { SplitResizer } from '../ui/SplitResizer'
import { LazyFilter3DViewer, LazyResonatorUnit3DViewer } from './Lazy3DViewers'
import { Stage2CavityTab } from './Stage2CavityTab'
import { Stage2CouplingTab } from './Stage2CouplingTab'
import { Stage2PortTab } from './Stage2PortTab'
import { TopLidBoreSvg } from './TopLidBoreSvg'
import { ZTapBracketSchematic } from './ZTapBracketSchematic'
import { useFilterStore } from '../../store/useFilterStore'
import { useEmWorkbench } from './EmWorkbenchContext'

export function CoaxStage2Workbench() {
  const {
    activeStep3Pair,
    adjustEmChartH,
    adjustEmInspW,
    adjustKcal3dW,
    applyPresetIrisScrewsLive,
    asmBusy,
    bottomChartMode,
    bridgeStatus,
    calBusy,
    calData,
    cavityConfig,
    cmeAppliedIndices,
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
    emLiveTuneOverrides,
    emSmData,
    feedthroughMetrics,
    fullFilterTargetChartOption,
    hasLiveTuneOverrides,
    isBoxGridLayout,
    isCascadedTripletLayout,
    isCulDeSacLayout,
    isFoldedLayout,
    isMatrixSymmetric,
    isOpenChannel,
    kcal3dOpen,
    kcal3dW,
    kcalRowRef,
    kcalRowWidth,
    liveIrisScrewDepthsMap,
    liveTuneState,
    loading,
    matrixTargets,
    maxIrisScrewDepth,
    notify,
    nudgeAllScrews,
    perIrisScrewDepths,
    perScrewDepths,
    physViewportMode,
    previewBusy,
    refMatrix,
    refresh3DPreview,
    resetCavityConfigFromSpec,
    resetEmChartH,
    resetEmInspW,
    resetKcal3dW,
    resetLiveTune,
    retryTapSweep,
    retryUnitSim,
    runCalibrationWizard,
    runSpaceMapping,
    s2HostRef,
    s2RightRef,
    sceneData,
    scheduleCalibrationOnStep3Change,
    scheduleLive3DRefresh,
    setActiveStage,
    setBottomChartMode,
    setCalData,
    setCavityConfig,
    setHoveredResonatorIdx,
    setKcal3dOpen,
    setPhysViewportMode,
    setPerCrossWidths,
    setSelectedPairKey,
    setStage2CalTab,
    setStage2Tab3Sub,
    setStep2PreviewPort,
    setStep2VpMode,
    setSymTuneLock,
    setWizardStep,
    smChartOption,
    smData,
    solveRodLengthToTarget,
    solvingRod,
    miniaturizeSummary,
    spec,
    stage2CalTab,
    stage2Tab3Sub,
    step1Unit3DSpec,
    step1UnitChart,
    step2PreviewPort,
    step2QeChart,
    step2Unit3DSpec,
    step2VpMode,
    step3CouplingChart,
    step3Dual3DSpec,
    symTuneLock,
    tapSweep,
    tapSweepErr,
    unitSim,
    unitSimBusy,
    unitSimErr,
    updateIrisScrewDepthLive,
    updateIrisScrewDiameter,
    updateIrisWidthLive,
    updateRodLengthLive,
    updateScrewDepth,
    wizardStep,
  } = useEmWorkbench()
  // Isolated high-frequency hover subscription so pointer hover never re-renders the root EM controller
  const hoveredResonatorIdx = useFilterStore((s) => s.hoveredResonatorIdx)
  const hoveredCouplingPair = useFilterStore((s) => s.hoveredCouplingPair)
  const hoveredPortIdx = useFilterStore((s) => s.hoveredPortIdx)
  const setHoveredCouplingPair = useFilterStore((s) => s.setHoveredCouplingPair)
  const setHoveredPortIdx = useFilterStore((s) => s.setHoveredPortIdx)
  const linked3DFocusTarget = useFilterStore((s) => s.linked3DFocusTarget)
  const linked3DFocusSeq = useFilterStore((s) => s.linked3DFocusSeq)
  const clearLinked3DFocus = useFilterStore((s) => s.clearLinked3DFocus)
  const isKcalStacked = kcalRowWidth < 600
  const prevStackedRef = useRef<boolean>(isKcalStacked)
  useEffect(() => {
    if (isKcalStacked && !prevStackedRef.current) {
      setKcal3dOpen(false)
    }
    prevStackedRef.current = isKcalStacked
  }, [isKcalStacked, setKcal3dOpen])

  const navigateWizardStep = useCallback(
    (step: 1 | 2 | 3 | 4 | 5) => {
      setWizardStep(step)
      setStage2CalTab(step === 1 ? 'unit' : step === 2 ? 'qe' : 'coupling')
      setBottomChartMode('auto')
      if (step >= 3 && !calData && !calBusy && refMatrix) {
        void runCalibrationWizard()
      }
    },
    [
      setWizardStep,
      setStage2CalTab,
      setBottomChartMode,
      calData,
      calBusy,
      refMatrix,
      runCalibrationWizard,
    ],
  )

  return (
        <div ref={s2HostRef} className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
          {/* Left Permanent Resizable 3-Tab Inspector ([P2, P3, P4, P6]) */}
          <aside
            className="rf-insp rf-insp-lg shrink-0 flex flex-col overflow-hidden border-r-0 max-lg:max-h-[45vh]"
            style={{ '--pane-w': `${emInspW}px` } as React.CSSProperties}
          >
            {/* Sticky 3-Tab Header (Zero Page-Flipping — Synchronizes Right 3D/Section Viewport & Bottom Curve!) */}
            <div className="rf-ph gap-0 px-1 shrink-0">
              <button
                type="button"
                onClick={() => navigateWizardStep(1)}
                title="步骤 1：腔体、谐振杆与内腔圆角（同步切换标定曲线至单腔 f₀/Qu）"
                className={`rf-tab h-[27px] flex-1 min-w-0 px-1 justify-center ${wizardStep === 1 ? 'on' : ''}`}
              >
                <span className="truncate">1. 腔杆圆角</span>
              </button>
              <button
                type="button"
                onClick={() => navigateWizardStep(2)}
                title="步骤 2：玻珠穿墙与抽头外部 Qe（同步切换标定曲线至外部 Qe）"
                className={`rf-tab h-[27px] flex-1 min-w-0 px-1 justify-center ${wizardStep === 2 ? 'on' : ''}`}
              >
                <span className="truncate">2. 玻珠抽头</span>
              </button>
              <button
                type="button"
                onClick={() => navigateWizardStep(5)}
                title="步骤 3：耦合窗、异质螺钉与杆长矩阵（同步切换标定曲线至双腔 k_ij）"
                className={`rf-tab h-[27px] flex-1 min-w-0 px-1 justify-center ${wizardStep >= 3 ? 'on' : ''}`}
              >
                <span className="truncate">3. 窗与螺钉</span>
              </button>
            </div>

            {/* Scrollable Inspector Body */}
            <div className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-2.5">
              {wizardStep === 1 && (
                <Stage2CavityTab
                  spec={spec}
                  cavityConfig={cavityConfig}
                  setCavityConfig={setCavityConfig}
                  unitSim={unitSim}
                  solvingRod={solvingRod}
                  miniaturizeSummary={miniaturizeSummary}
                  solveRodLengthToTarget={solveRodLengthToTarget}
                  setWizardStep={navigateWizardStep}
                  onResetFromSpec={() => {
                    resetCavityConfigFromSpec()
                    setCalData(null)
                  }}
                  notify={notify}
                  isBoxGridLayout={isBoxGridLayout}
                  isCulDeSacLayout={isCulDeSacLayout}
                  isCascadedTripletLayout={isCascadedTripletLayout}
                  isFoldedLayout={isFoldedLayout}
                  isOpenChannel={isOpenChannel}
                  activeScrewSummary={(() => {
                    const activeDiams: number[] = []
                    const nOrd = refMatrix ? refMatrix.length - 2 : spec.order
                    for (let i = 0; i < nOrd; i += 1) {
                      const dVal =
                        perScrewDepths && Number.isFinite(perScrewDepths[i])
                          ? perScrewDepths[i]
                          : cavityConfig.tuningScrewDepthMm
                      if (dVal > 0.005) {
                        activeDiams.push(
                          effectiveTuningScrewDiameters[i] ?? cavityConfig.tuningScrewDiameterMm,
                        )
                      }
                    }
                    if (!isOpenChannel) {
                      const irisDepths = perIrisScrewDepths ?? effectiveIrisScrewDepths
                      for (let k = 0; k < irisDepths.length; k += 1) {
                        if ((irisDepths[k] ?? 0) > 0.05) {
                          activeDiams.push(
                            effectiveIrisScrewDiameters[k] ??
                              cavityConfig.irisScrewDiameterMm ??
                              cavityConfig.tuningScrewDiameterMm,
                          )
                        }
                      }
                    }
                    if (
                      cavityConfig.crossCouplingStyle === 'coupling_screw_window' &&
                      matrixTargets.crossPairs.length > 0
                    ) {
                      activeDiams.push(
                        cavityConfig.irisScrewDiameterMm ?? cavityConfig.tuningScrewDiameterMm,
                      )
                    }
                    return {
                      hasActive: activeDiams.length > 0,
                      maxDiameterMm:
                        activeDiams.length > 0
                          ? Math.max(...activeDiams)
                          : cavityConfig.tuningScrewDiameterMm,
                    }
                  })()}
                />
              )}

              {wizardStep === 2 && (
                <Stage2PortTab
                  cavityConfig={cavityConfig}
                  setCavityConfig={setCavityConfig}
                  matrixTargets={matrixTargets}
                  feedthroughMetrics={feedthroughMetrics}
                  tapSweep={tapSweep}
                  step2PreviewPort={step2PreviewPort}
                  setStep2PreviewPort={setStep2PreviewPort}
                  onViewPortSection={() => {
                    setPhysViewportMode('k_cal')
                    setStage2CalTab('qe')
                    setStep2VpMode('2d')
                    setKcal3dOpen(true)
                  }}
                  setWizardStep={navigateWizardStep}
                />
              )}

              {wizardStep >= 3 && (
                <Stage2CouplingTab
                  spec={spec}
                  refMatrix={refMatrix}
                  cavityConfig={cavityConfig}
                  setCavityConfig={setCavityConfig}
                  stage2Tab3Sub={stage2Tab3Sub}
                  setStage2Tab3Sub={setStage2Tab3Sub}
                  setStage2CalTab={setStage2CalTab}
                  setPhysViewportMode={setPhysViewportMode}
                  setActiveStage={setActiveStage}
                  setWizardStep={navigateWizardStep}
                  matrixTargets={matrixTargets}
                  setSelectedPairKey={setSelectedPairKey}
                  activeStep3Pair={activeStep3Pair}
                  isBoxGridLayout={isBoxGridLayout}
                  isCulDeSacLayout={isCulDeSacLayout}
                  isCascadedTripletLayout={isCascadedTripletLayout}
                  isFoldedLayout={isFoldedLayout}
                  isMatrixSymmetric={isMatrixSymmetric}
                  setPerCrossWidths={setPerCrossWidths}
                  effectiveIrisWidths={effectiveIrisWidths}
                  effectivePostSpacings={effectivePostSpacings}
                  effectiveIrisThicknesses={effectiveIrisThicknesses}
                  effectiveIrisScrewDepths={effectiveIrisScrewDepths}
                  effectiveCrossDims={effectiveCrossDims}
                  effectiveCrossPens={effectiveCrossPens}
                  maxIrisScrewDepth={maxIrisScrewDepth}
                  liveTuneState={liveTuneState}
                  hasLiveTuneOverrides={hasLiveTuneOverrides}
                  cmeAppliedIndices={cmeAppliedIndices}
                  hoveredResonatorIdx={hoveredResonatorIdx}
                  setHoveredResonatorIdx={setHoveredResonatorIdx}
                  symTuneLock={symTuneLock}
                  setSymTuneLock={setSymTuneLock}
                  loading={loading}
                  asmBusy={asmBusy}
                  calBusy={calBusy}
                  emSmData={emSmData}
                  emLiveTuneOverrides={emLiveTuneOverrides}
                  scheduleCalibrationOnStep3Change={scheduleCalibrationOnStep3Change}
                  runCalibrationWizard={runCalibrationWizard}
                  scheduleLive3DRefresh={scheduleLive3DRefresh}
                  runSpaceMapping={runSpaceMapping}
                  nudgeAllScrews={nudgeAllScrews}
                  resetLiveTune={resetLiveTune}
                  applyPresetIrisScrewsLive={applyPresetIrisScrewsLive}
                  updateScrewDepth={updateScrewDepth}
                  updateRodLengthLive={updateRodLengthLive}
                  updateIrisWidthLive={updateIrisWidthLive}
                  updateIrisScrewDepthLive={updateIrisScrewDepthLive}
                  updateIrisScrewDiameter={updateIrisScrewDiameter}
                />
              )}
            </div>
          </aside>

          <SplitResizer
            direction="horizontal"
            onResize={adjustEmInspW}
            onReset={resetEmInspW}
            className="hidden lg:flex"
          />

          {/* Right Permanent 4-Viewpoint CAD Stage + Synchronized Live Response Sub-Plot ([P5]) */}
          <div
            ref={s2RightRef}
            className="flex-1 min-w-0 min-h-0 flex flex-col p-1.5 gap-0 overflow-hidden"
          >
            {/* Top Main 4-Viewpoint CAD Panel */}
            <div className="rf-panel flex-1 min-h-[200px]">
              <div className="rf-ph gap-1.5">
                <b className="truncate">
                  {physViewportMode === 'assembly3d'
                    ? `${spec.order} 腔 ${spec.topology.toUpperCase()} 整机 3D 参数化装配`
                    : physViewportMode === 'lid_bore'
                      ? 'CNC 顶盖防破孔图'
                      : stage2CalTab === 'qe'
                        ? '外部 Qe · 玻珠与抽头'
                        : stage2CalTab === 'coupling'
                          ? step3Dual3DSpec.cross_coupling_style === 'capacitive_probe'
                            ? '双腔电容飞杆 k_ij 标定'
                            : step3Dual3DSpec.cross_coupling_style === 'reversed_post'
                              ? '双腔反向起杆 k_ij 标定'
                              : step3Dual3DSpec.cross_coupling_style === 'coupling_screw_window'
                                ? '双腔螺钉窗 k_ij 标定'
                                : step3Dual3DSpec.cross_coupling_style === 'interdigital_inline'
                                  ? isOpenChannel
                                    ? '双腔交指槽道 k_ij 标定'
                                    : '双腔交指窗 k_ij 标定'
                                  : '双腔耦合窗 k_ij 标定'
                          : '单腔本征模 f₀ / Qu 标定'}
                </b>
                <div className="flex-1" />
                {physViewportMode === 'k_cal' && (
                  <div className="flex items-center gap-1.5">
                    {stage2CalTab === 'qe' && (
                      <>
                        {cavityConfig.portFace !== 'bottom_floor' && (
                          <button
                            type="button"
                            onClick={() => setStep2VpMode(step2VpMode === '2d' ? '3d' : '2d')}
                            className="rf-btn sm ghost"
                            title="在右侧窗口切换端口 2D A–A 剖视图与 3D 剖切视口"
                          >
                            {step2VpMode === '2d' ? '切 3D 剖切' : '切 A–A 剖视'}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => setStep2PreviewPort(step2PreviewPort === 'in' ? 'out' : 'in')}
                          className="rf-btn sm ghost rf-mono"
                        >
                          {step2PreviewPort === 'in' ? 'Port 1' : 'Port 2'}
                        </button>
                      </>
                    )}
                    <div className="rf-seg">
                      <button
                        type="button"
                        onClick={() => navigateWizardStep(1)}
                        className={stage2CalTab === 'unit' ? 'on' : ''}
                      >
                        单腔 f₀/Qu
                      </button>
                      <button
                        type="button"
                        onClick={() => navigateWizardStep(2)}
                        className={stage2CalTab === 'qe' ? 'on' : ''}
                      >
                        外部 Qe
                      </button>
                      <button
                        type="button"
                        onClick={() => navigateWizardStep(5)}
                        className={stage2CalTab === 'coupling' ? 'on' : ''}
                      >
                        双腔 k_ij
                      </button>
                    </div>
                  </div>
                )}
                <span
                  className={`hidden 2xl:inline-flex rf-tag ${bridgeStatus.reachable ? 'em' : ''}`}
                  title={`EM Bridge: ${bridgeStatus.reachable ? '在线 (:8010)' : '本地内置'} · 求解器: ${bridgeStatus.solvers.join(', ')}`}
                >
                  {bridgeStatus.reachable ? '● Bridge' : '○ 内置'}
                </span>
                <label
                  className={`hidden xl:inline-flex items-center gap-1 text-[10.5px] ${
                    isMatrixSymmetric ? 'cursor-pointer' : 'opacity-50 cursor-not-allowed'
                  }`}
                  style={{ color: 'var(--t2)' }}
                  title={
                    isMatrixSymmetric
                      ? '同步镜像联动调整对称腔/耦合窗'
                      : '当前矩阵非镜像对称（如非对称 Box / 扩展盒型 / Cul-de-Sac），已自动禁用对称联动'
                  }
                >
                  <input
                    type="checkbox"
                    checked={isMatrixSymmetric ? symTuneLock : false}
                    disabled={!isMatrixSymmetric}
                    onChange={(e) => setSymTuneLock(e.target.checked)}
                    className="accent-cyan-400"
                  />
                  对称联动 (R1↔R{spec.order})
                </label>
                <button
                  type="button"
                  onClick={() => void refresh3DPreview()}
                  disabled={loading}
                  className="rf-btn sm ghost"
                  title="立即重新生成 3D 参数化整机装配"
                >
                  <Sparkles className="w-3 h-3" style={{ color: 'var(--ac)' }} />
                  {previewBusy ? '装配中...' : '刷新 3D'}
                </button>
              </div>

              <div className="flex-1 min-h-0 relative" style={{ background: 'var(--s0)' }}>
                {physViewportMode === 'assembly3d' && (
                  <LazyFilter3DViewer
                    sceneData={sceneData}
                    className="h-full w-full"
                    hoveredResonatorIdx={hoveredResonatorIdx}
                    hoveredCouplingPair={hoveredCouplingPair}
                    hoveredPortIdx={hoveredPortIdx}
                    focusTarget={linked3DFocusTarget}
                    focusRequestSeq={linked3DFocusSeq}
                    liveScrewDepthsMm={liveTuneState?.screwDepths ?? null}
                    liveIrisScrewDepthsMm={liveIrisScrewDepthsMap}
                    onHoverResonator={setHoveredResonatorIdx}
                    onHoverCouplingPair={setHoveredCouplingPair}
                    onHoverPort={setHoveredPortIdx}
                    onClearFocusTarget={clearLinked3DFocus}
                    onPickTarget={(target) => {
                      if (!target) return
                      if (target.kind === 'resonator') {
                        setHoveredResonatorIdx(target.index)
                      } else if (target.kind === 'coupling') {
                        setSelectedPairKey(`${target.pair[0]}-${target.pair[1]}`)
                        navigateWizardStep(5)
                      } else if (target.kind === 'port') {
                        setStep2PreviewPort(target.index === 2 ? 'out' : 'in')
                        navigateWizardStep(2)
                      }
                    }}
                  />
                )}
                {physViewportMode === 'lid_bore' && (
                  <TopLidBoreSvg
                    order={spec.order}
                    refMatrix={refMatrix}
                    cavityConfig={cavityConfig}
                    liveOverrides={emLiveTuneOverrides}
                    irisWidthsMm={isOpenChannel ? liveTuneState?.postSpacings : liveTuneState?.irisWidths}
                    irisScrewDepthsMm={liveTuneState?.irisScrewDepths}
                    irisThicknessesMm={liveTuneState?.irisThicknesses}
                    crossDimsMm={effectiveCrossDims}
                    hoveredResonatorIdx={hoveredResonatorIdx}
                    onHoverResonator={setHoveredResonatorIdx}
                  />
                )}
                {physViewportMode === 'k_cal' && (
                  <div
                    ref={kcalRowRef}
                    className={`w-full h-full p-2 flex gap-1.5 min-h-0 ${
                      !isKcalStacked ? 'flex-row overflow-hidden' : 'flex-col overflow-y-auto'
                    }`}
                  >
                    <div className={`flex-1 min-w-0 flex flex-col overflow-hidden ${isKcalStacked ? 'min-h-[160px]' : 'min-h-0'}`}>
                      <div className="flex items-center justify-end pb-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => setKcal3dOpen((v) => !v)}
                          className="rf-btn sm ghost"
                          title="展开或收起单腔/端口剖视/双腔 3D 对照视口"
                        >
                          {kcal3dOpen
                            ? stage2CalTab === 'qe' &&
                              step2VpMode === '2d' &&
                              cavityConfig.portFace !== 'bottom_floor'
                              ? isKcalStacked
                                ? '收起下方剖视图 ▾'
                                : '收起右剖视图 »'
                              : isKcalStacked
                                ? '收起下方 3D 单元 ▾'
                                : '收起右 3D 单元 »'
                            : stage2CalTab === 'qe' &&
                                step2VpMode === '2d' &&
                                cavityConfig.portFace !== 'bottom_floor'
                              ? isKcalStacked
                                ? '▸ 展开下方剖视图'
                                : '« 展开右剖视图'
                              : isKcalStacked
                                ? '▸ 展开下方 3D 单元'
                                : '« 展开右 3D 单元'}
                        </button>
                      </div>
                      <div className={`flex-1 overflow-hidden ${isKcalStacked ? 'min-h-[150px]' : 'min-h-0'}`}>
                        {stage2CalTab === 'unit' ? (
                          unitSimErr ? (
                            <div className="h-full flex flex-col items-center justify-center gap-2 text-xs px-4 text-center" style={{ color: 'var(--er-tx)' }}>
                              <span>{unitSimErr}</span>
                              <button type="button" onClick={retryUnitSim} className="rf-btn sm ghost">
                                重试单腔本征模
                              </button>
                            </div>
                          ) : unitSim ? (
                            <EChartBox key="kcal-unit" option={step1UnitChart} className="h-full w-full" />
                          ) : (
                            <div className="h-full flex items-center justify-center text-xs" style={{ color: 'var(--t3)' }}>
                              正在求解单腔本征模...
                            </div>
                          )
                        ) : stage2CalTab === 'qe' ? (
                          tapSweepErr ? (
                            <div className="h-full flex flex-col items-center justify-center gap-2 text-xs px-4 text-center" style={{ color: 'var(--er-tx)' }}>
                              <span>{tapSweepErr}</span>
                              <button type="button" onClick={retryTapSweep} className="rf-btn sm ghost">
                                重试外部 Qe 扫参
                              </button>
                            </div>
                          ) : tapSweep ? (
                            <EChartBox
                              key={`kcal-qe-${cavityConfig.tapStyle}`}
                              option={step2QeChart}
                              className="h-full w-full"
                            />
                          ) : (
                            <div className="h-full flex items-center justify-center text-xs" style={{ color: 'var(--t3)' }}>
                              正在生成 Qe 扫描曲线...
                            </div>
                          )
                        ) : (
                          <EChartBox
                            key={`kcal-coupling-${isOpenChannel ? 'open' : cavityConfig.crossCouplingStyle}`}
                            option={step3CouplingChart}
                            className="h-full w-full"
                          />
                        )}
                      </div>
                    </div>
                    {kcal3dOpen && (
                      <>
                        {kcalRowWidth >= 600 && (
                          <SplitResizer
                            direction="horizontal"
                            invert
                            onResize={adjustKcal3dW}
                            onReset={resetKcal3dW}
                            title="拖拽调整右侧对照视口宽度（双击重置）"
                          />
                        )}
                        <div
                          className="rounded-md overflow-hidden border shrink-0 min-h-[150px]"
                          style={{
                            borderColor: 'var(--ln)',
                            background: 'var(--s1)',
                            ...(!isKcalStacked
                              ? { width: `${kcal3dW}px` }
                              : { height: '185px' }),
                          }}
                        >
                          {stage2CalTab === 'qe' && step2VpMode === '2d' && cavityConfig.portFace !== 'bottom_floor' ? (
                            <ZTapBracketSchematic
                              cavityWidthMm={cavityConfig.cavityWidthMm}
                              cavityHeightMm={cavityConfig.cavityHeightMm}
                              wallThicknessMm={
                                cavityConfig.portWallThicknessMm ??
                                cavityConfig.sideWallThicknessMm ??
                                cavityConfig.wallThicknessMm
                              }
                              floorThicknessMm={cavityConfig.wallThicknessMm}
                              coverThicknessMm={cavityConfig.coverThicknessMm ?? cavityConfig.wallThicknessMm}
                              rodDiameterMm={cavityConfig.rodDiameterMm}
                              rodLengthMm={cavityConfig.rodLengthMm}
                              postCrossSection={cavityConfig.postCrossSection}
                              postStyle={cavityConfig.postStyle}
                              topHatDiameterMm={cavityConfig.topHatDiameterMm}
                              topHatThicknessMm={cavityConfig.topHatThicknessMm}
                              hollowBoreDiameterMm={cavityConfig.hollowBoreDiameterMm}
                              hollowBoreDepthMm={cavityConfig.hollowBoreDepthMm}
                              housingMaterial={cavityConfig.material}
                              resonatorMaterial={cavityConfig.resonatorMaterial}
                              tapStyle={cavityConfig.tapStyle}
                              tapConnectionStyle={cavityConfig.tapConnectionStyle}
                              tapHeightMm={
                                step2PreviewPort === 'out'
                                  ? cavityConfig.tapHeightOutMm
                                  : cavityConfig.tapHeightInMm
                              }
                              portHeightMm={
                                step2PreviewPort === 'out'
                                  ? cavityConfig.portHeightOutMm
                                  : cavityConfig.portHeightInMm
                              }
                              pinDiameterMm={cavityConfig.feedthroughPinDiameterMm}
                              dielDiameterMm={cavityConfig.feedthroughDielDiameterMm}
                              sleeveDiameterMm={cavityConfig.feedthroughSleeveDiameterMm}
                              pinProtrusionMm={cavityConfig.feedthroughPinProtrusionMm}
                              feedthroughEr={cavityConfig.feedthroughEr}
                              tapArmThicknessMm={cavityConfig.tapArmThicknessMm}
                              tapWallClearanceMm={cavityConfig.tapWallClearanceMm}
                              probeGapMm={cavityConfig.probeGapMm}
                              loopAreaMm2={cavityConfig.loopAreaMm2}
                              portFace={cavityConfig.portFace}
                              topDielEnabled={cavityConfig.topDielEnabled}
                              topDielEr={cavityConfig.topDielEr}
                              topDielOdMm={cavityConfig.topDielOdMm}
                              topDielIdMm={cavityConfig.topDielIdMm}
                              topDielThicknessMm={cavityConfig.topDielThicknessMm}
                              tuningScrewDiameterMm={cavityConfig.tuningScrewDiameterMm}
                              tuningScrewDepthMm={cavityConfig.tuningScrewDepthMm}
                            />
                          ) : (
                            <LazyResonatorUnit3DViewer
                              unit={
                                stage2CalTab === 'unit'
                                  ? step1Unit3DSpec
                                  : stage2CalTab === 'qe'
                                    ? step2Unit3DSpec
                                    : step3Dual3DSpec
                              }
                              className="h-full w-full"
                            />
                          )}
                        </div>
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>

            <SplitResizer
              direction="vertical"
              invert
              onResize={adjustEmChartH}
              onReset={resetEmChartH}
            />

            {/* Bottom Docked Live S-Parameter / ASM Response Panel */}
            <div
              className="rf-panel shrink-0"
              style={{ height: `${emChartH}px` }}
            >
              <div className="rf-ph gap-2">
                <b className="truncate">
                  {physViewportMode === 'k_cal'
                    ? smData
                      ? `整机解析 S 参数预览 (RL ${smData.final_rl_db.toFixed(1)} dB)`
                      : '整机目标 S11 / S21'
                    : smData && bottomChartMode === 'asm'
                      ? `整机解析 S 参数预览 (RL ${smData.final_rl_db.toFixed(1)} dB)`
                      : wizardStep === 2
                        ? `步骤 2 · 外部 Qe 标定${tapSweep ? ` (${tapSweep.param_name})` : ''}`
                        : wizardStep >= 3
                          ? isOpenChannel
                            ? '步骤 3 · 杆间距 k_ij 标定'
                            : '步骤 3 · 耦合窗 k_ij 标定'
                          : '步骤 1 · 单腔响应预览'}
                </b>
                {unitSim && (
                  <span className="rf-mono text-[10px] hidden xl:inline shrink-0" style={{ color: 'var(--t2)' }}>
                    f_res {unitSim.f_res_mhz.toFixed(1)} MHz · Qu {Math.round(unitSim.unloaded_q)}
                    {unitSimBusy ? ' · 更新中…' : ''}
                  </span>
                )}
                {smData && physViewportMode !== 'k_cal' && (
                  <div className="flex items-center gap-1.5 shrink-0">
                    {bottomChartMode === 'asm' && (
                      <span
                        className="rf-tag cy hidden sm:inline-flex items-center gap-1"
                        title="底部曲线当前锁定显示 ASM 整机响应；点击左侧 ①/②/③ 标签或切换「当前标定」即可联动标定曲线"
                      >
                        <Lock className="w-2.5 h-2.5" /> 锁定 ASM
                      </span>
                    )}
                    <div className="rf-seg shrink-0">
                      <button
                        type="button"
                        onClick={() => setBottomChartMode('auto')}
                        className={bottomChartMode === 'auto' ? 'on' : ''}
                      >
                        当前标定
                      </button>
                      <button
                        type="button"
                        onClick={() => setBottomChartMode('asm')}
                        className={bottomChartMode === 'asm' ? 'on' : ''}
                      >
                        ASM 整机
                      </button>
                    </div>
                  </div>
                )}
                <div className="flex-1" />
                <button
                  type="button"
                  onClick={() => void runSpaceMapping()}
                  disabled={loading}
                  title="纯内存解析代理模型秒级预估整机初值，不启动 HFSS 全波仿真"
                  className="rf-btn sm shrink-0"
                >
                  <Play className="w-3 h-3 fill-current" />
                  {asmBusy ? '预估中...' : '解析预估初值'}
                </button>
                <button
                  type="button"
                  onClick={() => setActiveStage('hfss')}
                  title="送入 ③ HFSS 全波仿真与 Auto-ASM 闭环优化"
                  className="rf-btn sm pri shrink-0"
                >
                  <Zap className="w-3 h-3" /> ③ 进入 HFSS
                </button>
              </div>
              <div className="flex-1 min-h-0 p-1.5" style={{ background: 'var(--s0)' }}>
                {physViewportMode === 'k_cal' ? (
                  smData ? (
                    <EChartBox key="bot-kcal-sm" option={smChartOption} className="h-full w-full" />
                  ) : fullFilterTargetChartOption ? (
                    <EChartBox key="bot-kcal-target" option={fullFilterTargetChartOption} className="h-full w-full" />
                  ) : (
                    <div className="h-full flex items-center justify-center text-xs" style={{ color: 'var(--t3)' }}>
                      点击右上角「解析预估初值」即可查看整机多腔解析 S11/S21 响应曲线
                    </div>
                  )
                ) : smData && bottomChartMode === 'asm' ? (
                  <EChartBox key={`bot-asm-${bottomChartMode}`} option={smChartOption} className="h-full w-full" />
                ) : wizardStep === 2 ? (
                  tapSweepErr ? (
                    <div className="h-full flex flex-col items-center justify-center gap-1.5 text-xs px-4 text-center" style={{ color: 'var(--er-tx)' }}>
                      <span>{tapSweepErr}</span>
                      <button type="button" onClick={retryTapSweep} className="rf-btn sm ghost">
                        重试外部 Qe 扫参
                      </button>
                    </div>
                  ) : tapSweep ? (
                    <EChartBox
                      key={`bot-step2-qe-${cavityConfig.tapStyle}`}
                      option={step2QeChart}
                      className="h-full w-full"
                    />
                  ) : (
                    <div className="h-full flex items-center justify-center text-xs" style={{ color: 'var(--t3)' }}>
                      正在生成外部 Qe 扫描曲线...
                    </div>
                  )
                ) : wizardStep >= 3 ? (
                  <EChartBox
                    key={`bot-step3-coupling-${isOpenChannel ? 'open' : cavityConfig.crossCouplingStyle}`}
                    option={step3CouplingChart}
                    className="h-full w-full"
                  />
                ) : unitSim ? (
                  <EChartBox key="bot-step1-unit" option={step1UnitChart} className="h-full w-full" />
                ) : (
                  <div className="h-full flex items-center justify-center text-xs" style={{ color: 'var(--t3)' }}>
                    点击右上角「解析预估初值」即可查看整机多腔解析 S11/S21 响应曲线
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
  )
}
