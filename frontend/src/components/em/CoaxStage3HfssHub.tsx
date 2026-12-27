import type React from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  Box,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  FolderSync,
  History,
  Info,
  Play,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Trophy,
  Zap,
} from 'lucide-react'
import { evaluateAutoAsmAdvice } from '../../lib/autoAsmAdvisor'
import { useFilterStore } from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'
import { SplitResizer } from '../ui/SplitResizer'
import { AutoAsmControlCard } from './AutoAsmControlCard'
import { LazyFilter3DViewer } from './Lazy3DViewers'
import { OpenSourceEmCard } from './OpenSourceEmCard'
import { Stage3DeliveryCards } from './Stage3DeliveryCards'
import { summarizeScrewTags } from './emTypes'
import { useEmWorkbench } from './EmWorkbenchContext'
import { computeCoaxSpecSig } from './useEmHfssAndExportActions'

export function CoaxStage3HfssHub() {
  const {
    activeTimelineId,
    adjustStage3HfssW,
    applyAutoAsmBestTo3DAndTimeline,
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
    buildGeometryPayload,
    cancelLocalHfssJob,
    cavityConfig,
    cncTolBusy,
    cncTolResult,
    copyScriptText,
    customHfssExe,
    dfmLintItems,
    downloadScriptFile,
    effectiveHalfSymmetry,
    effectiveIrisScrewDiameters,
    effectiveTuningScrewDiameters,
    exportAutoAsmReport,
    exportCad,
    exportMachiningBom,
    exportProjectJson,
    exportTouchstone,
    filterKind,
    generateSolverScript,
    hfssCancelling,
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
    isCulDeSacLayout,
    isFoldedLayout,
    isMatrixSymmetric,
    launchLocalHfss,
    liveIrisScrewDepthsMap,
    liveTuneState,
    loading,
    matrixTargets,
    pendingRollbackRefreshRef,
    refMatrix,
    refresh3DPreview,
    refreshHfssInstallations,
    resetStage3HfssW,
    restoreTuningRound,
    resumeHfssAutoAsm,
    runCncToleranceCheck,
    s3HostRef,
    sceneData,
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
    setCavityConfig,
    setCustomHfssExe,
    setHfssHalfSymmetry,
    setHfssJob,
    setHfssManualPipeOpen,
    setHfssRightView,
    setHfssRunSim,
    setHoveredResonatorIdx,
    setReliabilitySubMode,
    setScriptText,
    setSelectedHfssVer,
    smChartOption,
    smData,
    spec,
    stage3HfssW,
    startHfssAutoAsm,
    stopHfssAutoAsm,
    syncHfssVariables,
    tuningTimeline,
    writebackAutoAsmToWorkspace,
  } = useEmWorkbench()
  const hoveredResonatorIdx = useFilterStore((s) => s.hoveredResonatorIdx)
  const hoveredCouplingPair = useFilterStore((s) => s.hoveredCouplingPair)
  const hoveredPortIdx = useFilterStore((s) => s.hoveredPortIdx)
  const setHoveredCouplingPair = useFilterStore((s) => s.setHoveredCouplingPair)
  const setHoveredPortIdx = useFilterStore((s) => s.setHoveredPortIdx)
  const linked3DFocusTarget = useFilterStore((s) => s.linked3DFocusTarget)
  const linked3DFocusSeq = useFilterStore((s) => s.linked3DFocusSeq)
  const clearLinked3DFocus = useFilterStore((s) => s.clearLinked3DFocus)

  const asmAdvice = evaluateAutoAsmAdvice({
    job: autoAsmJob,
    history: autoAsmHist,
    isActive: isAutoAsmActive,
    mode: autoAsmMode,
    targetRlDb: autoAsmTargetRl,
    maxIters: autoAsmMaxIters,
    fixedScrewMm: autoAsmFixedScrew,
    centerFreqMhz: spec.center_freq_mhz,
    bandwidthMhz: spec.bandwidth_mhz,
    cavityWidthMm: cavityConfig.cavityWidthMm,
    cavityHeightMm: cavityConfig.cavityHeightMm,
  })

  const currentSpecSig = computeCoaxSpecSig(spec, cavityConfig)
  const isAutoAsmStale = Boolean(autoAsmJob?.originSig && autoAsmJob.originSig !== currentSpecSig)
  const isHfssJobStale = Boolean(hfssJob?.originSig && hfssJob.originSig !== currentSpecSig)
  const hfssJobStageLower = String(hfssJob?.stage ?? '').toLowerCase()
  const isHfssJobRunning =
    Boolean(hfssJob) &&
    !['ready', 'completed', 'failed', 'error', 'cancelled', 'stopped', ''].includes(
      hfssJobStageLower,
    )

  const staleAutoAsmTitle =
    '当前滤波器规格已变更，该 Auto-ASM 结果为历史快照，不可回写、续跑或签核；请重新运行全波优化'
  const manualPipeDisabledTitle = (actionDesc: string) =>
    !refMatrix
      ? '请先在阶段 ① 综合生成耦合矩阵后再操作本机 HFSS'
      : hfssLaunching
        ? '本机 HFSS 命令正在提交或同步中，请稍候…'
        : actionDesc

  const workflowSteps = [
    { num: 1 as const, label: '选模式', hint: '首步用纯结构设计' },
    { num: 2 as const, label: '全波闭环', hint: '粗网拉频→细网精修' },
    { num: 3 as const, label: '采纳 / 续跑', hint: '回写最优 3D 尺寸' },
    { num: 4 as const, label: '精修 / 交付', hint: '螺钉微调 · CME · 导出' },
  ]

  return (
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          <div ref={s3HostRef} className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
            {/* Left Primary HFSS / Auto-ASM Console ([E1] — V7 Resizable!) */}
            <aside
              className="rf-split-lg shrink-0 overflow-y-auto p-2.5 space-y-2.5 border-b lg:border-b-0 max-lg:max-h-[45vh]"
              style={
                {
                  '--pane-w': `${stage3HfssW}px`,
                  background: 'var(--s1)',
                  borderColor: 'var(--ln)',
                } as React.CSSProperties
              }
            >
              {/* Native AEDT Session & Symmetry */}
              <div
                className="rounded-lg p-2.5 space-y-2"
                style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold" style={{ color: 'var(--t0)' }}>
                    本机 Ansys AEDT 会话与对称设置
                  </span>
                  <div className="inline-flex items-center gap-1 shrink-0">
                    <span className="rf-tag cy rf-mono">
                      {hfssInstalls.find((i) => i.running)?.version ?? (hfssInstalls[0]?.version ?? 'AEDT')}
                    </span>
                    <button
                      type="button"
                      disabled={hfssScanning}
                      onClick={() => void refreshHfssInstallations()}
                      className="rf-btn sm ghost"
                      title="重新扫描本机已安装或运行中的 Ansys AEDT / HFSS"
                    >
                      <RefreshCw className={`w-3 h-3 ${hfssScanning ? 'animate-spin' : ''}`} />
                    </button>
                  </div>
                </div>
                <select
                  value={selectedHfssVer}
                  onChange={(e) => setSelectedHfssVer(e.target.value)}
                  className="rf-inp text-[11px] w-full"
                >
                  {hfssInstalls.length > 0 ? (
                    hfssInstalls.map((inst) => (
                      <option key={inst.exe_path} value={inst.version}>
                        {inst.version.toUpperCase().startsWith('HFSS') ? inst.version : `AEDT ${inst.version}`}{' '}
                        {inst.running ? '(运行中)' : ''}
                      </option>
                    ))
                  ) : (
                    <option value="auto">未自动扫描到 ansysedt.exe / hfss.exe</option>
                  )}
                  <option value="custom">手动指定 ansysedt.exe / hfss.exe 路径...</option>
                </select>
                {hfssInstalls.length === 0 && selectedHfssVer !== 'custom' && (
                  <div className="text-[10px] leading-snug" style={{ color: 'var(--t3)' }}>
                    未自动识别本机安装目录时：可先打开 HFSS 后点右上角刷新，或下拉选「手动指定路径」。
                  </div>
                )}
                {selectedHfssVer === 'custom' && (
                  <input
                    type="text"
                    value={customHfssExe}
                    onChange={(e) => setCustomHfssExe(e.target.value)}
                    placeholder="C:\Program Files\AnsysEM\...\ansysedt.exe 或 Ansoft\HFSS13.0\Win64\hfss.exe"
                    className="rf-inp rf-mono text-[11px] w-full"
                  />
                )}
                <div className="space-y-1.5 pt-0.5 text-[11px]">
                  {(() => {
                    const isOddFolded = isFoldedLayout && matrixTargets.order % 2 === 1
                    const isAsymMatrix = Boolean(refMatrix) && !isMatrixSymmetric
                    const forceFullModel =
                      isBoxGridLayout ||
                      isCulDeSacLayout ||
                      isCascadedTripletLayout ||
                      isOddFolded ||
                      isAsymMatrix
                    const hasFoldedCross = !forceFullModel && isFoldedLayout
                    const isInlineLongH =
                      !forceFullModel &&
                      !hasFoldedCross &&
                      (cavityConfig.portFace === 'end_wall' || cavityConfig.portFace === 'bottom_floor')
                    const symDetail = isBoxGridLayout
                      ? '2×M 盒型双排端口呈对角布置 (R1↔RN)，自动采用全模型 HFSS 求解'
                      : isCulDeSacLayout
                        ? '交错三排 Cul-de-Sac 腔体集群无单一奇偶对称面，自动采用全模型 HFSS 求解'
                        : isCascadedTripletLayout
                          ? '交错双排 CT 级联三元组（三角偏置顶腔）不具备 Y=0 镜像对称，自动采用全模型 HFSS 求解'
                          : isOddFolded
                            ? '奇阶折叠拐点腔体居中布置，不具备半模型对称面，自动采用全模型 HFSS 求解'
                            : isAsymMatrix
                              ? '当前耦合矩阵非镜像对称，自动采用全模型 HFSS 求解'
                              : isInlineLongH
                                ? '直条 Y=0 纵向磁壁对称加速（单次双端口求解）'
                                : '弯折/侧端口 Even/Odd 奇偶模对称加速'
                    return (
                      <label
                        className={`flex items-center justify-between gap-2 select-none min-w-0 ${
                          forceFullModel ? 'opacity-60 cursor-not-allowed' : 'cursor-pointer'
                        }`}
                        style={{ color: 'var(--t1)' }}
                        title={symDetail}
                      >
                        <span className="inline-flex items-center gap-2 min-w-0">
                          <input
                            type="checkbox"
                            checked={forceFullModel ? false : hfssHalfSymmetry}
                            disabled={forceFullModel}
                            onChange={(e) => setHfssHalfSymmetry(e.target.checked)}
                            className="accent-cyan-500 shrink-0"
                          />
                          <span className="truncate">
                            {isBoxGridLayout
                              ? '盒型对角端口 (全模型)'
                              : isCulDeSacLayout
                                ? '交错三排 Cul-de-Sac (全模型)'
                                : isCascadedTripletLayout
                                  ? 'CT 三元组交错布局 (全模型)'
                                  : isOddFolded
                                    ? '全模型 (奇阶折叠拐点)'
                                    : isAsymMatrix
                                      ? '非对称耦合矩阵 (全模型)'
                                      : isInlineLongH
                                        ? '半模型对称加速'
                                        : '半模型奇偶模加速'}
                          </span>
                        </span>
                        <span className="rf-mono text-[10px] shrink-0" style={{ color: 'var(--t3)' }}>
                          {forceFullModel ? 'Full' : isInlineLongH ? 'H-Sym' : 'E/O'}
                        </span>
                      </label>
                    )
                  })()}
                  <label
                    className="flex items-center justify-between gap-2 cursor-pointer select-none min-w-0"
                    style={{ color: 'var(--t1)' }}
                    title="启用 DoDeembed=True, DeembedDist=port_wall_t，将波端口参考面移至腔体内壁以对齐 CME 耦合矩阵相位"
                  >
                    <span className="inline-flex items-center gap-2 min-w-0">
                      <input
                        type="checkbox"
                        checked={cavityConfig.waveportDeembed}
                        onChange={(e) => setCavityConfig({ waveportDeembed: e.target.checked })}
                        className="accent-cyan-500 shrink-0"
                      />
                      <span className="truncate">WavePort 内壁去嵌入</span>
                    </span>
                    <span
                      className="rf-mono text-[10px] shrink-0"
                      style={{ color: cavityConfig.waveportDeembed ? 'var(--ok)' : 'var(--t3)' }}
                    >
                      {cavityConfig.waveportDeembed
                        ? `${(cavityConfig.portWallThicknessMm ?? cavityConfig.wallThicknessMm).toFixed(1)}mm`
                        : 'OFF'}
                    </span>
                  </label>
                </div>
              </div>

              {/* Primary Auto-ASM Autonomous Full-Wave Engine */}
              <AutoAsmControlCard
                variant="stage3"
                autoAsmMode={autoAsmMode}
                onModeChange={setAutoAsmMode}
                autoAsmTargetRl={autoAsmTargetRl}
                onTargetRlChange={setAutoAsmTargetRl}
                autoAsmMaxIters={autoAsmMaxIters}
                onMaxItersChange={setAutoAsmMaxIters}
                autoAsmFixedScrew={autoAsmFixedScrew}
                onFixedScrewChange={setAutoAsmFixedScrew}
                autoAsmNominalIrisScrew={autoAsmNominalIrisScrew}
                onNominalIrisScrewChange={setAutoAsmNominalIrisScrew}
                autoAsmCoarseToFine={autoAsmCoarseToFine}
                onCoarseToFineChange={setAutoAsmCoarseToFine}
                autoAsmVerifyFull={autoAsmVerifyFull}
                onVerifyFullChange={setAutoAsmVerifyFull}
                autoAsmShowGui={autoAsmShowGui}
                onShowGuiChange={setAutoAsmShowGui}
                effectiveTuningScrewDiameters={effectiveTuningScrewDiameters}
                effectiveIrisScrewDiameters={effectiveIrisScrewDiameters}
                cavitySummary={{
                  cavityWidthMm: cavityConfig.cavityWidthMm,
                  cavityHeightMm: cavityConfig.cavityHeightMm,
                  cavityCornerRadiusMm: cavityConfig.cavityCornerRadiusMm,
                  material: cavityConfig.material,
                  resonatorMaterial: cavityConfig.resonatorMaterial,
                }}
                autoAsmBusy={autoAsmBusy}
                isAutoAsmActive={isAutoAsmActive}
                stopping={Boolean(autoAsmJob?.stopping)}
                specMismatch={isAutoAsmStale}
                hasRefMatrix={Boolean(refMatrix)}
                autoAsmJob={autoAsmJob}
                autoAsmHist={autoAsmHist}
                onStart={() => void startHfssAutoAsm()}
                onStop={() => void stopHfssAutoAsm()}
                onApplyBest={applyAutoAsmBestTo3DAndTimeline}
                onResume={() => void resumeHfssAutoAsm()}
                onClearJob={() => setAutoAsmJob(null)}
              />

              {/* Collapsible Manual 4-Step AEDT COM Pipeline */}
              <div
                className="rounded-lg overflow-hidden"
                style={{ border: '1px solid var(--ln2)', background: 'var(--s0)' }}
              >
                <button
                  type="button"
                  onClick={() => setHfssManualPipeOpen((v) => !v)}
                  className="w-full px-2.5 py-2 flex items-center justify-between text-[11px] font-semibold cursor-pointer rf-hover-row"
                  style={{ color: 'var(--t1)' }}
                >
                  <span className="inline-flex items-center gap-1.5 truncate">
                    {hfssManualPipeOpen ? (
                      <ChevronDown className="w-3.5 h-3.5 shrink-0" />
                    ) : (
                      <ChevronRight className="w-3.5 h-3.5 shrink-0" />
                    )}
                    <span className="truncate">手动分步控制 (高级)</span>
                  </span>
                  <span className="rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
                    {hfssManualPipeOpen ? '收起' : '展开'}
                  </span>
                </button>
                {hfssManualPipeOpen && (
                  <div className="border-t" style={{ borderColor: 'var(--ln)' }}>
                    <div className="px-2.5 py-1.5 border-b" style={{ borderColor: 'var(--ln)' }}>
                      <label className="flex items-center gap-2 text-[10.5px] cursor-pointer select-none" style={{ color: 'var(--t2)' }}>
                        <input
                          type="checkbox"
                          checked={hfssRunSim}
                          onChange={(e) => setHfssRunSim(e.target.checked)}
                          className="accent-cyan-500"
                        />
                        步骤 ① 建模完成后立即运行仿真
                      </label>
                    </div>
                    <div className="grid grid-cols-[22px_1fr_auto] items-center gap-2 p-2 border-b" style={{ borderColor: 'var(--ln)' }}>
                      <span className="w-5 h-5 rounded-full flex items-center justify-center rf-mono text-[10px] font-semibold" style={{ background: 'var(--ac-s)', color: 'var(--ac)', border: '1px solid var(--ac-l)' }}>1</span>
                      <div>
                        <div className="font-semibold text-[11px]">建模 + 波端口</div>
                        <div className="text-[10px]" style={{ color: 'var(--t3)' }}>原生参数化 3D 腔体与波端口</div>
                      </div>
                      <button
                        type="button"
                        disabled={hfssLaunching || !refMatrix}
                        onClick={() => void launchLocalHfss()}
                        className="rf-btn sm pri"
                        title={manualPipeDisabledTitle('在本机 HFSS 中创建原生参数化 3D 腔体与波端口')}
                      >
                        <Play className="w-2.5 h-2.5 fill-current" /> 执行
                      </button>
                    </div>
                    <div className="grid grid-cols-[22px_1fr_auto] items-center gap-2 p-2 border-b" style={{ borderColor: 'var(--ln)' }}>
                      <span className="w-5 h-5 rounded-full flex items-center justify-center rf-mono text-[10px] font-semibold" style={{ border: '1px solid var(--ln3)', color: 'var(--t2)' }}>2</span>
                      <div>
                        <div className="font-semibold text-[11px]">仅同步变量</div>
                        <div className="text-[10px]" style={{ color: 'var(--t3)' }}>原地更新杆长/窗宽/螺钉，不重建</div>
                      </div>
                      <button
                        type="button"
                        disabled={hfssLaunching || !refMatrix}
                        onClick={() => void syncHfssVariables(false)}
                        className="rf-btn sm"
                        title={manualPipeDisabledTitle('将当前尺寸变量原地推送至已打开的 HFSS 工程')}
                      >
                        同步
                      </button>
                    </div>
                    <div className="grid grid-cols-[22px_1fr_auto] items-center gap-2 p-2 border-b" style={{ borderColor: 'var(--ln)' }}>
                      <span className="w-5 h-5 rounded-full flex items-center justify-center rf-mono text-[10px] font-semibold" style={{ border: '1px solid var(--ln3)', color: 'var(--t2)' }}>3</span>
                      <div>
                        <div className="font-semibold text-[11px]">同步并求解</div>
                        <div className="text-[10px]" style={{ color: 'var(--t3)' }}>原地更新变量并执行 Sweep 导出 S2P</div>
                      </div>
                      <button
                        type="button"
                        disabled={hfssLaunching || !refMatrix}
                        onClick={() => void syncHfssVariables(true)}
                        className="rf-btn sm acc"
                        title={manualPipeDisabledTitle('同步变量并触发 HFSS 扫频求解与 S2P 导出')}
                      >
                        求解
                      </button>
                    </div>
                    <div className="grid grid-cols-[22px_1fr_auto] items-center gap-2 p-2">
                      <span className="w-5 h-5 rounded-full flex items-center justify-center rf-mono text-[10px] font-semibold" style={{ background: 'var(--ok-s)', color: 'var(--ok)', border: '1px solid var(--ok-l)' }}>4</span>
                      <div>
                        <div className="font-semibold text-[11px]">拉取结果 → CME</div>
                        <div className="text-[10px]" style={{ color: 'var(--t3)' }}>直接导出当前 HFSS 已解 S2P 并在分屏诊断</div>
                      </div>
                      <button
                        type="button"
                        disabled={hfssLaunching}
                        onClick={() => useFilterStore.getState().triggerCmePullHfss('active_com', true)}
                        className="rf-btn sm acc"
                        title={
                          hfssLaunching
                            ? '本机 HFSS 命令执行中，请稍候…'
                            : '直接从当前 HFSS 窗口导出已解 S2P 并打开分屏 CME 诊断'
                        }
                      >
                        拉取
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* Active Manual HFSS Job Telemetry */}
              {hfssJob && (
                <div
                  className={`rf-banner rf-mono text-[10.5px] flex-col items-stretch ${
                    hfssJobStageLower === 'failed' || hfssJobStageLower === 'error'
                      ? 'bad'
                      : isHfssJobStale
                        ? 'warn'
                        : hfssJobStageLower === 'ready' || hfssJobStageLower === 'completed'
                          ? 'ok'
                          : 'info'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="inline-flex flex-wrap items-center gap-1">
                      <span>
                        [{hfssJob.aedt_version ?? 'HFSS'}] <b>{hfssJob.stage}</b>
                      </span>
                      {isHfssJobStale && (
                        <span className="rf-tag warn font-sans">历史快照（规格已变更）</span>
                      )}
                    </span>
                    <div className="flex items-center gap-1 font-sans">
                      {isHfssJobRunning && (
                        <button
                          type="button"
                          disabled={hfssCancelling}
                          onClick={() => void cancelLocalHfssJob()}
                          className="rf-btn sm danger"
                          title="向后端发送取消指令中止正在运行的本机 HFSS 任务"
                        >
                          <Square className="w-2.5 h-2.5" /> {hfssCancelling ? '取消中…' : '取消任务'}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setHfssJob(null)}
                        className="rf-btn sm ghost"
                        title={
                          isHfssJobRunning
                            ? '强制重置前端 HFSS 任务状态（用于后端重启或卡死时恢复）'
                            : '清除当前 HFSS 作业记录'
                        }
                      >
                        {isHfssJobRunning ? '强制重置' : '清除'}
                      </button>
                    </div>
                  </div>
                  <div className="font-sans text-[10.5px] break-words">{hfssJob.message}</div>
                  {(hfssJobStageLower === 'ready' ||
                    hfssJobStageLower === 'completed' ||
                    hfssJob.s2p_ready) && (
                    <button
                      type="button"
                      disabled={isHfssJobStale}
                      onClick={() =>
                        useFilterStore
                          .getState()
                          .triggerCmePullHfss(hfssJob.s2p_ready ? 'latest_job' : 'active_com', true)
                      }
                      className="rf-btn sm pri mt-1 font-sans"
                      title={
                        isHfssJobStale
                          ? '当前规格已变更，该历史 HFSS 结果不可送入当前规格的 CME 诊断，请重新建模求解'
                          : '将本次 HFSS 求解产出的 S2P 送入 Stage ④ CME 进行提取与联调'
                      }
                    >
                      ⚡ 送入 ④ CME 诊断联调
                    </button>
                  )}
                </div>
              )}
            </aside>

            <SplitResizer
              direction="horizontal"
              onResize={adjustStage3HfssW}
              onReset={resetStage3HfssW}
              className="hidden lg:flex"
              title="拖拽调整左侧 HFSS / Auto-ASM 控制台宽度（双击重置）"
            />

            {/* Right Full-Width Verification Canvas ([E2], [D1], [D2]) */}
            <div className="flex-1 min-w-0 min-h-0 flex flex-col p-2 gap-2 overflow-y-auto">
              {/* Top Horizontal Full-State Iteration Timeline Strip ([E2]) */}
              <div
                className="shrink-0 rounded-md px-2.5 py-1.5 flex items-center gap-2 text-[10.5px]"
                style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
              >
                <div className="flex-1 min-w-0 flex items-center gap-1.5 overflow-x-auto">
                  <span className="inline-flex items-center gap-1 shrink-0 font-semibold" style={{ color: 'var(--t1)' }}>
                    <History className="w-3 h-3" style={{ color: 'var(--ac)' }} /> 全状态演进时间轴:
                  </span>
                  {tuningTimeline.length > 0 ? (
                    tuningTimeline.slice(-10).map((r) => (
                      <button
                        key={r.id}
                        type="button"
                        onClick={() => {
                          restoreTuningRound(r.id)
                          pendingRollbackRefreshRef.current = true
                        }}
                        className={`rf-btn sm rf-mono shrink-0 ${activeTimelineId === r.id ? 'acc' : 'ghost'}`}
                      >
                        #{r.round} {r.label}
                        {r.rlDb != null ? ` · ${r.rlDb.toFixed(1)}dB` : ''}
                      </button>
                    ))
                  ) : (
                    <span className="text-[10.5px] whitespace-nowrap" style={{ color: 'var(--t3)' }}>
                      #0 基准已就绪 · 运行 Auto-ASM 或应用调谐后自动记录每轮快照与 🏆 Best RL
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    onClick={() => setHfssRightView('convergence')}
                    className={`rf-btn sm ${hfssRightView === 'convergence' ? 'on' : 'ghost'}`}
                  >
                    <Activity className="w-3 h-3" /> 双联曲线
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setHfssRightView('assembly_3d')
                      if (!sceneData) void refresh3DPreview()
                    }}
                    className={`rf-btn sm ${hfssRightView === 'assembly_3d' ? 'on' : 'ghost'}`}
                  >
                    <Box className="w-3 h-3" /> 3D 验证
                  </button>
                  <button
                    type="button"
                    disabled={hfssLaunching}
                    onClick={() => useFilterStore.getState().triggerCmePullHfss('active_com', false)}
                    className="rf-btn sm acc"
                    title={
                      hfssLaunching
                        ? '本机 HFSS 命令执行中，请稍候…'
                        : '拉取当前 HFSS 仿真 S2P 进入 ④ 实测与 CAT 诊断'
                    }
                  >
                    <Zap className="w-3 h-3" /> 拉取 → ④ CME
                  </button>
                </div>
              </div>

              {/* Compact 4-Step Full-Wave Simulation Workflow Strip (container-aware @container) */}
              <div className="shrink-0 @container">
                <div
                  className="rounded-md px-2.5 py-1.5 grid grid-cols-2 @[640px]:grid-cols-4 gap-1.5 text-[10.5px]"
                  style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
                >
                  {workflowSteps.map((step) => {
                    const isDone = step.num < asmAdvice.activeStep
                    const isCurrent = step.num === asmAdvice.activeStep
                    return (
                      <div
                        key={step.num}
                        className="rounded px-2 py-1 flex items-center gap-1.5 min-w-0"
                        style={{
                          background: isCurrent
                            ? 'var(--ac-s)'
                            : isDone
                              ? 'var(--ok-s)'
                              : 'var(--s0)',
                          border: `1px solid ${
                            isCurrent ? 'var(--pri-bg)' : isDone ? 'var(--ok-l)' : 'var(--ln)'
                          }`,
                        }}
                      >
                        <span
                          className="w-4 h-4 rounded-full flex items-center justify-center rf-mono text-[9.5px] font-semibold shrink-0"
                          style={{
                            background: isCurrent
                              ? 'var(--pri-bg)'
                              : isDone
                                ? 'var(--ok-s)'
                                : 'var(--s2)',
                            color: isCurrent
                              ? 'var(--pri-tx)'
                              : isDone
                                ? 'var(--ok-tx)'
                                : 'var(--t2)',
                            border: isDone ? '1px solid var(--ok-l)' : undefined,
                          }}
                        >
                          {isDone ? '✓' : step.num}
                        </span>
                        <div className="min-w-0 leading-tight">
                          <div
                            className="font-semibold truncate"
                            style={{
                              color: isCurrent
                                ? 'var(--ac-tx)'
                                : isDone
                                  ? 'var(--ok-tx)'
                                  : 'var(--t1)',
                            }}
                          >
                            {step.label}
                          </div>
                          <div
                            className="text-[9.5px] truncate"
                            style={{ color: isCurrent ? 'var(--t2)' : 'var(--t3)' }}
                          >
                            {step.hint}
                          </div>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>

              {/* Smart Post-Run / Mode Diagnosis & Next-Step Advisor Banner */}
              {(autoAsmJob || autoAsmMode === 'screw_tune') && (
                <div
                  className={`rf-banner text-[11px] shrink-0 flex-col items-stretch gap-1.5 ${
                    isAutoAsmStale ? 'warn' : asmAdvice.tone
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex items-start gap-1.5 min-w-0 flex-1">
                      {!isAutoAsmStale && asmAdvice.tone === 'ok' ? (
                        <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                      ) : isAutoAsmStale || asmAdvice.tone === 'warn' || asmAdvice.tone === 'bad' ? (
                        <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                      ) : (
                        <Info className="w-4 h-4 shrink-0 mt-0.5" />
                      )}
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex flex-wrap items-center gap-1.5 font-semibold">
                          <span>{asmAdvice.title}</span>
                          {isAutoAsmStale && (
                            <span className="rf-tag warn">历史快照（规格已变更）</span>
                          )}
                        </div>
                        <div className="text-[10.5px] leading-snug" style={{ color: 'var(--t1)' }}>
                          {isAutoAsmStale
                            ? '左侧滤波器规格或介质配置已变更，以下曲线与指标仅作历史快照参考；已禁用回写与签核，请重新运行当前规格的全波闭环。'
                            : asmAdvice.detail}
                        </div>
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                      {asmAdvice.primaryAction === 'switch_to_design_and_restart' && (
                        <button
                          type="button"
                          disabled={autoAsmBusy || isAutoAsmActive || !refMatrix}
                          onClick={() => {
                            if (autoAsmJob) {
                              void startHfssAutoAsm({
                                mode: 'design_screwless',
                                maxIters: asmAdvice.recommendedExtraIters ?? 10,
                              })
                            } else {
                              setAutoAsmMode('design_screwless')
                              if (autoAsmMaxIters < 10) setAutoAsmMaxIters(10)
                            }
                          }}
                          className="rf-btn sm pri"
                          title={
                            !refMatrix
                              ? '请先在阶段 ① 综合生成耦合矩阵'
                              : isAutoAsmActive
                                ? 'Auto-ASM 闭环任务正在运行中'
                                : autoAsmBusy
                                  ? '正在提交 Auto-ASM 任务…'
                                  : '切换为纯结构设计模式并启动全波闭环优化'
                          }
                        >
                          <Sparkles className="w-3 h-3" />
                          {autoAsmJob ? '切回纯结构设计 (10轮) 重跑' : '切回纯结构设计 (10轮)'}
                        </button>
                      )}
                      {asmAdvice.primaryAction === 'resume_more_iters' && autoAsmJob && !isAutoAsmActive && (
                        <button
                          type="button"
                          disabled={autoAsmBusy || isAutoAsmStale}
                          onClick={() =>
                            void resumeHfssAutoAsm({
                              maxIters: asmAdvice.recommendedExtraIters ?? Math.max(autoAsmMaxIters, 8),
                            })
                          }
                          className="rf-btn sm pri"
                          title={
                            isAutoAsmStale
                              ? staleAutoAsmTitle
                              : autoAsmBusy
                                ? '正在提交续跑任务…'
                                : '从本次最优物理尺寸继续热启动迭代'
                          }
                        >
                          <RotateCcw className="w-3 h-3" /> 断点续跑 ({asmAdvice.recommendedExtraIters ?? Math.max(autoAsmMaxIters, 8)}轮)
                        </button>
                      )}
                      {asmAdvice.primaryAction === 'apply_best' && autoAsmJob && (
                        <button
                          type="button"
                          disabled={isAutoAsmStale}
                          onClick={applyAutoAsmBestTo3DAndTimeline}
                          className="rf-btn sm pri"
                          title={
                            isAutoAsmStale
                              ? staleAutoAsmTitle
                              : '将本轮 Auto-ASM 最优尺寸应用到 3D 装配与调谐时间轴'
                          }
                        >
                          <Trophy className="w-3 h-3" /> 应用最优尺寸至 3D
                        </button>
                      )}
                      {asmAdvice.secondaryAction === 'apply_best' && autoAsmJob && (
                        <button
                          type="button"
                          disabled={isAutoAsmStale}
                          onClick={applyAutoAsmBestTo3DAndTimeline}
                          className="rf-btn sm acc"
                          title={
                            isAutoAsmStale
                              ? staleAutoAsmTitle
                              : '先将当前历史最优物理尺寸回写至 3D 装配'
                          }
                        >
                          <Trophy className="w-3 h-3" /> 先应用当前最优
                        </button>
                      )}
                      {asmAdvice.secondaryAction === 'resume_more_iters' && autoAsmJob && !isAutoAsmActive && (
                        <button
                          type="button"
                          disabled={autoAsmBusy || isAutoAsmStale}
                          onClick={() => void resumeHfssAutoAsm()}
                          className="rf-btn sm ghost"
                          title={
                            isAutoAsmStale
                              ? staleAutoAsmTitle
                              : autoAsmBusy
                                ? '正在提交续跑任务…'
                                : '从上次最优物理尺寸断点续跑'
                          }
                        >
                          <RotateCcw className="w-3 h-3" /> 断点续跑
                        </button>
                      )}
                      {asmAdvice.secondaryAction === 'pull_cme' && (
                        <button
                          type="button"
                          disabled={hfssLaunching || isAutoAsmStale}
                          onClick={() => useFilterStore.getState().triggerCmePullHfss('active_com', false)}
                          className="rf-btn sm acc"
                          title={
                            isAutoAsmStale
                              ? staleAutoAsmTitle
                              : hfssLaunching
                                ? '本机 HFSS 命令执行中，请稍候…'
                                : '拉取 HFSS 已解 S2P 进入 ④ CME 诊断'
                          }
                        >
                          <Zap className="w-3 h-3" /> 拉取 → ④ CME
                        </button>
                      )}
                      {asmAdvice.secondaryAction === 'back_to_stage2' && (
                        <button
                          type="button"
                          onClick={() => setActiveStage('em')}
                          className="rf-btn sm ghost"
                        >
                          <ArrowLeft className="w-3 h-3" /> 返回 ② 调腔体
                        </button>
                      )}
                      {autoAsmJob && !isAutoAsmActive && autoAsmHist.length > 0 && (
                        <>
                          <button
                            type="button"
                            disabled={autoAsmS2pBusy || isAutoAsmStale}
                            onClick={() => void sendAutoAsmS2pToCme()}
                            className="rf-btn sm acc"
                            title={
                              isAutoAsmStale
                                ? staleAutoAsmTitle
                                : '直接读取后台 Auto-ASM 产出的最优 .s2p 送入 Stage ④ CME 诊断（无需前台打开 HFSS 窗口）'
                            }
                          >
                            <Send className="w-3 h-3" /> {autoAsmS2pBusy ? '读取中…' : '最优 S2P → CME'}
                          </button>
                          <button
                            type="button"
                            disabled={autoAsmWritebackBusy || isAutoAsmStale}
                            onClick={() => void writebackAutoAsmToWorkspace()}
                            className="rf-btn sm ok"
                            title={
                              isAutoAsmStale
                                ? staleAutoAsmTitle
                                : '将本次 Auto-ASM 最优尺寸、S2P、STEP/DXF/BOM 与离线验收报告归档写回托管工程工作区'
                            }
                          >
                            <FolderSync className="w-3 h-3" /> {autoAsmWritebackBusy ? '归档中…' : '归档至工作区'}
                          </button>
                        </>
                      )}
                      {autoAsmJob && (
                        <button
                          type="button"
                          onClick={() => setAutoAsmJob(null)}
                          className="rf-btn sm ghost"
                          title={
                            isAutoAsmActive
                              ? '强制重置前端任务状态（用于后端重启或任务卡死时恢复）'
                              : '清除当前 Auto-ASM 任务记录'
                          }
                        >
                          {isAutoAsmActive ? '强制重置' : '清除'}
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              )}
              {autoAsmJob?.diagnostics_warnings && autoAsmJob.diagnostics_warnings.length > 0 && (
                <div className="rf-banner warn text-[10.5px] shrink-0 flex-col items-start gap-0.5">
                  {autoAsmJob.diagnostics_warnings.map((w, wi) => (
                    <div key={wi}>⚠️ {w}</div>
                  ))}
                </div>
              )}

              {/* Primary Verification Stage: Dual Side-by-Side Full-Wave Charts vs 3D Verification */}
              {hfssRightView === 'assembly_3d' ? (
                <div className="rf-panel flex-1 min-h-[260px]">
                  <div className="rf-ph">
                    <b>3D 整机验证视图（含 CNC 圆角与异质螺钉）</b>
                    <div className="flex-1" />
                    <span className="rf-tag cy">
                      {summarizeScrewTags(effectiveTuningScrewDiameters)} / {summarizeScrewTags(effectiveIrisScrewDiameters)}
                    </span>
                  </div>
                  <div className="flex-1 min-h-[240px]" style={{ background: 'var(--s0)' }}>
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
                    />
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-2 flex-1 min-h-[245px]">
                  {/* Left Chart: HFSS Full-Wave S11/S21 Evolution */}
                  <div className="rf-panel min-h-[240px]">
                    <div className="rf-ph">
                      <b>HFSS 全波 S11 / S21 演进对比</b>
                      <div className="flex-1" />
                      {isAutoAsmStale ? (
                        <span className="rf-tag warn">⚠ 历史快照（规格已变更）</span>
                      ) : (
                        <span className="rf-tag ok rf-mono">
                          RL{' '}
                          {autoAsmJob?.best_rl_db != null
                            ? `${autoAsmJob.best_rl_db.toFixed(1)} dB`
                            : smData
                              ? `${smData.final_rl_db.toFixed(1)} dB`
                              : '待求解'}
                        </span>
                      )}
                    </div>
                    <div className="flex-1 min-h-[190px] p-1.5" style={{ background: 'var(--s0)' }}>
                      {Object.keys(autoAsmChartOption).length > 0 ? (
                        <EChartBox option={autoAsmChartOption} className="h-full w-full" />
                      ) : smData ? (
                        <EChartBox option={smChartOption} className="h-full w-full" />
                      ) : (
                        <div
                          className="h-full flex flex-col items-center justify-center gap-2.5 px-4 py-3"
                          style={{ color: 'var(--t2)' }}
                        >
                          <div className="inline-flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--t0)' }}>
                            <Sparkles className="w-4 h-4" style={{ color: 'var(--ac)' }} />
                            <span>同轴腔体全波仿真推荐流程</span>
                          </div>
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 w-full max-w-md text-[10.5px] text-left">
                            <div className="rounded p-2 space-y-0.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                              <div className="font-semibold" style={{ color: 'var(--ac-tx)' }}>1. 首选「纯结构设计」</div>
                              <div style={{ color: 'var(--t3)' }}>自动调杆长 / 窗宽 / 抽头，把通带拉回目标中心并推高 RL（建议 10 轮）。</div>
                            </div>
                            <div className="rounded p-2 space-y-0.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                              <div className="font-semibold" style={{ color: 'var(--t1)' }}>2. 两阶段网格已自动加速</div>
                              <div style={{ color: 'var(--t3)' }}>先粗网 (0.025) 快搜，再切细网 (0.012) 精修，本机有 HFSS 时无需装开源求解器。</div>
                            </div>
                            <div className="rounded p-2 space-y-0.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                              <div className="font-semibold" style={{ color: 'var(--t1)' }}>3. 未达标可「断点续跑」</div>
                              <div style={{ color: 'var(--t3)' }}>跑满轮数后无需重头开始，支持热启动续跑或先点「应用最优尺寸至 3D」。</div>
                            </div>
                            <div className="rounded p-2 space-y-0.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                              <div className="font-semibold" style={{ color: 'var(--t1)' }}>4. 实物调机再用「螺钉精修」</div>
                              <div style={{ color: 'var(--t3)' }}>螺钉精修会锁死 CNC 尺寸，仅在结构收敛后做实物微调（预留螺钉 ≥ 1.5 mm）。</div>
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Right Chart: Stage-1 -> Stage-2 Escalation Convergence Trajectory */}
                  <div className="rf-panel min-h-[240px]">
                    <div className="rf-ph">
                      <b>Stage-1 → Stage-2 升阶收敛轨迹</b>
                      <div className="flex-1" />
                      <span className="rf-tag cy rf-mono">
                        {autoAsmHist.length > 0
                          ? `Iter ${autoAsmHist.length}/${autoAsmMaxIters}`
                          : smData
                            ? `ASM ${smData.iterations_used} 轮`
                            : `${effectiveHalfSymmetry ? '半模型' : '全模型'} · 目标 ${autoAsmTargetRl}dB`}
                      </span>
                    </div>
                    <div className="flex-1 min-h-[190px] p-1.5 flex flex-col gap-1.5" style={{ background: 'var(--s0)' }}>
                      {Object.keys(autoAsmConvOption).length > 0 ? (
                        <div className="flex-1 min-h-[140px]">
                          <EChartBox option={autoAsmConvOption} className="h-full w-full" />
                        </div>
                      ) : (
                        <div
                          className="flex-1 flex flex-col items-center justify-center gap-1.5 text-center px-4"
                          style={{ color: 'var(--t3)' }}
                        >
                          <Activity className="w-5 h-5 opacity-50" style={{ color: 'var(--ac)' }} />
                          <div className="text-[11px]" style={{ color: 'var(--t2)' }}>
                            启动 Auto-ASM 或运行 ASM 闭环优化后绘制 RL / ||Δx|| 升阶收敛轨迹
                          </div>
                        </div>
                      )}
                      {autoAsmHist.length > 0 && (
                        <div
                          className="max-h-24 overflow-y-auto rounded border shrink-0"
                          style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
                        >
                          <table className="rf-tbl">
                            <thead>
                              <tr>
                                <th>轮次</th>
                                <th>阶段</th>
                                <th className="n">RL (dB)</th>
                                <th className="n">||Δx||</th>
                              </tr>
                            </thead>
                            <tbody>
                              {autoAsmHist.map((h, i) => {
                                const iterNum = h.iteration ?? h.iter ?? i
                                const stageLbl = h.stage ?? h.mesh_stage ?? 'asm'
                                const rl = h.passband_rl_db ?? h.pb_rl_db ?? h.rl_db
                                const resNorm = h.parameter_error_norm ?? h.err_norm ?? h.residual_norm
                                return (
                                  <tr key={`hub-asm-it-${i}`}>
                                    <td className="rf-mono text-[var(--ac-tx)]">#{iterNum}</td>
                                    <td className="rf-mono" style={{ color: 'var(--t2)' }}>{stageLbl}</td>
                                    <td
                                      className="n rf-mono font-semibold"
                                      style={{
                                        color: rl != null && rl >= autoAsmTargetRl ? 'var(--ok)' : 'var(--wa)',
                                      }}
                                    >
                                      {rl != null ? rl.toFixed(2) : '—'}
                                    </td>
                                    <td className="n rf-mono" style={{ color: 'var(--t2)' }}>
                                      {resNorm != null ? resNorm.toFixed(4) : '—'}
                                    </td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* Script Preview Drawer (when pyAEDT / openEMS / Palace generated) */}
              {scriptText && (
                <div
                  className="shrink-0 rounded-lg border p-2 space-y-1.5"
                  style={{ borderColor: 'var(--ln2)', background: 'var(--s1)' }}
                >
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-mono text-[var(--ac-tx)]">{scriptTitle}</span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => void copyScriptText()}
                        className="rf-btn sm ghost"
                      >
                        <Copy className="w-3 h-3" /> {scriptCopied ? '已复制' : '复制'}
                      </button>
                      <button
                        type="button"
                        onClick={downloadScriptFile}
                        className="rf-btn sm acc"
                      >
                        <Download className="w-3 h-3" /> 下载 {scriptFilename}
                      </button>
                      <button type="button" onClick={() => setScriptText(null)} className="rf-btn sm ghost">
                        关闭
                      </button>
                    </div>
                  </div>
                  <pre className="max-h-36 overflow-auto rounded bg-[var(--s0)] p-2 font-mono text-[10px] text-[var(--ok-tx)]">
                    {scriptText}
                  </pre>
                </div>
              )}

              {/* Bottom Unified 5-Card Delivery Hub & ±0.02mm CNC Tolerance Sign-Off ([D1], [D2]) */}
              <div className="rf-panel shrink-0 p-2.5 gap-2">
                <Stage3DeliveryCards
                  order={spec.order}
                  dfmLintCount={dfmLintItems.filter((item) => item.level === 'warn').length}
                  cavityCornerRadiusMm={cavityConfig.cavityCornerRadiusMm}
                  effectiveTuningScrewDiameters={effectiveTuningScrewDiameters}
                  effectiveIrisScrewDiameters={effectiveIrisScrewDiameters}
                  autoAsmJob={autoAsmJob}
                  autoAsmStale={isAutoAsmStale}
                  smData={smData}
                  autoAsmTargetRl={autoAsmTargetRl}
                  cncTolResult={cncTolResult}
                  cncTolBusy={cncTolBusy}
                  hasRefMatrix={Boolean(refMatrix)}
                  loading={loading}
                  onRunCncToleranceCheck={() => void runCncToleranceCheck()}
                  onOpenReliabilityMc={() => {
                    setReliabilitySubMode('mc')
                    setActiveTab('reliability')
                    setActiveStage('analysis')
                  }}
                  onExportAutoAsmReport={(fmt) => void exportAutoAsmReport(fmt)}
                  onExportMachiningBom={(fmt) => void exportMachiningBom(fmt)}
                  onExportCad={(fmt) => void exportCad(fmt)}
                  onGenerateSolverScript={(target) => void generateSolverScript(target)}
                  onExportTouchstone={() => void exportTouchstone()}
                  onExportProjectJson={exportProjectJson}
                />
                <OpenSourceEmCard
                  filterKind={filterKind}
                  centerFreqMhz={spec.center_freq_mhz}
                  bandwidthMhz={spec.bandwidth_mhz}
                  buildGeometryPayload={() =>
                    refMatrix
                      ? buildGeometryPayload(
                          filterKind === 'coaxial_cavity' ? smData?.final_design : undefined,
                          'step',
                        )
                      : null
                  }
                />
              </div>
            </div>
          </div>
        </div>
  )
}
