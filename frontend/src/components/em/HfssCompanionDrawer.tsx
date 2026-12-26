import { useCallback, useRef } from 'react'
import {
  Play,
  RefreshCw,
  Square,
  X,
} from 'lucide-react'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import { useFilterStore } from '../../store/useFilterStore'
import { SplitResizer } from '../ui/SplitResizer'
import { AutoAsmControlCard } from './AutoAsmControlCard'
import { useEmWorkbench } from './EmWorkbenchContext'
import { computeCoaxSpecSig } from './useEmHfssAndExportActions'

export function HfssCompanionDrawer() {
  const zenFocusMode = useFilterStore((s) => s.zenFocusMode)
  const {
    adjustHfssDrawerW,
    applyAutoAsmBestTo3DAndTimeline,
    autoAsmBusy,
    autoAsmChartOption,
    autoAsmCoarseToFine,
    autoAsmFixedScrew,
    autoAsmHist,
    autoAsmJob,
    autoAsmMaxIters,
    autoAsmMode,
    autoAsmNominalIrisScrew,
    autoAsmShowGui,
    autoAsmTargetRl,
    autoAsmVerifyFull,
    cancelLocalHfssJob,
    cavityConfig,
    cncTolBusy,
    cncTolResult,
    customHfssExe,
    effectiveIrisScrewDiameters,
    effectiveTuningScrewDiameters,
    exportAutoAsmReport,
    hfssCancelling,
    hfssDrawerW,
    hfssHalfSymmetry,
    hfssInstalls,
    hfssJob,
    hfssLaunching,
    hfssRunSim,
    hfssScanning,
    isAutoAsmActive,
    isBoxGridLayout,
    isCascadedTripletLayout,
    isCulDeSacLayout,
    isFoldedLayout,
    isMatrixSymmetric,
    launchLocalHfss,
    matrixTargets,
    refMatrix,
    refreshHfssInstallations,
    resetHfssDrawerW,
    resumeHfssAutoAsm,
    runCncToleranceCheck,
    selectedHfssVer,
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
    setHfssDrawerOpen,
    setHfssHalfSymmetry,
    setHfssJob,
    setHfssRunSim,
    setSelectedHfssVer,
    spec,
    startHfssAutoAsm,
    stopHfssAutoAsm,
    syncHfssVariables,
  } = useEmWorkbench()

  const drawerRef = useRef<HTMLDivElement | null>(null)
  const handleCloseDrawer = useCallback(() => setHfssDrawerOpen(false), [setHfssDrawerOpen])
  useDialogFocusTrap(true, drawerRef, handleCloseDrawer)

  const currentSpecSig = computeCoaxSpecSig(spec, cavityConfig)
  const isAutoAsmStale = Boolean(autoAsmJob?.originSig && autoAsmJob.originSig !== currentSpecSig)
  const isHfssJobStale = Boolean(hfssJob?.originSig && hfssJob.originSig !== currentSpecSig)
  const hfssJobStageLower = String(hfssJob?.stage ?? '').toLowerCase()
  const isHfssJobRunning =
    Boolean(hfssJob) &&
    !['ready', 'completed', 'failed', 'error', 'cancelled', 'stopped', ''].includes(
      hfssJobStageLower,
    )
  const pipeActionTitle = (desc: string) =>
    !refMatrix
      ? '请先在阶段 ① 综合生成耦合矩阵后再操作本机 HFSS'
      : hfssLaunching
        ? '本机 HFSS 命令正在提交或同步中，请稍候…'
        : desc

  return (
    <>
      <div
        className="fixed inset-0 z-[39]"
        style={{ background: 'var(--s-backdrop)' }}
        aria-hidden="true"
        onClick={handleCloseDrawer}
      />
      <div
        ref={drawerRef}
        role="dialog"
        aria-modal="true"
        aria-label="HFSS 联动伴随抽屉"
        className={`rf-xd flex-row ${zenFocusMode ? 'top-[38px]' : 'top-[68px]'}`}
        style={{ width: `${hfssDrawerW}px` }}
      >
          <SplitResizer
            direction="horizontal"
            invert
            onResize={adjustHfssDrawerW}
            onReset={resetHfssDrawerW}
            title="拖拽调整 HFSS 伴随抽屉宽度（双击重置）"
          />
          <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
            <div className="rf-pnh">
              <b>HFSS 联动伴随</b>
              <span className="rf-tag cy rf-mono">
                {hfssInstalls.find((i) => i.running)?.version ?? (hfssInstalls[0]?.version ?? 'AEDT')}
              </span>
              <button
                type="button"
                disabled={hfssScanning}
                onClick={() => void refreshHfssInstallations()}
                className="rf-btn sm icon ghost"
                title={hfssScanning ? '正在扫描本机 AEDT / HFSS 安装路径…' : '重新扫描本机已安装或运行中的 Ansys AEDT / HFSS'}
              >
                <RefreshCw className={`w-3 h-3 ${hfssScanning ? 'animate-spin' : ''}`} />
              </button>
              <div className="flex-1" />
              <button
                type="button"
                onClick={() => setHfssDrawerOpen(false)}
                className="rf-btn sm icon ghost"
                title="关闭抽屉 (Esc)"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-3 space-y-3 text-xs">
              {/* AEDT Installation & Mode */}
              <div className="space-y-2">
                <div className="text-[10.5px] font-semibold" style={{ color: 'var(--t3)' }}>
                  本机 AEDT 会话与对称模式
                </div>
                <select
                  value={selectedHfssVer}
                  onChange={(e) => setSelectedHfssVer(e.target.value)}
                  className="rf-inp text-[11px] w-full"
                >
                  {hfssInstalls.length > 0 ? (
                    hfssInstalls.map((inst) => (
                      <option key={inst.exe_path} value={inst.version}>
                        {inst.version.toUpperCase().startsWith('HFSS')
                          ? inst.version
                          : `AEDT ${inst.version}`}{' '}
                        {inst.running ? '(运行中)' : ''}
                      </option>
                    ))
                  ) : (
                    <option value="auto">
                      {hfssScanning
                        ? '正在扫描本机 ansysedt.exe / hfss.exe…'
                        : '未自动扫描到 ansysedt.exe / hfss.exe'}
                    </option>
                  )}
                  <option value="custom">手动指定 ansysedt.exe / hfss.exe 路径...</option>
                </select>
                {selectedHfssVer === 'custom' && (
                  <input
                    type="text"
                    value={customHfssExe}
                    onChange={(e) => setCustomHfssExe(e.target.value)}
                    placeholder="C:\Program Files\AnsysEM\...\ansysedt.exe 或 hfss.exe"
                    className="rf-inp rf-mono text-[11px] w-full"
                  />
                )}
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
                      className={`flex items-center justify-between gap-2 text-[11px] select-none min-w-0 ${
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
                  className="flex items-center justify-between gap-2 text-[11px] cursor-pointer select-none"
                  style={{ color: 'var(--t1)' }}
                  title="启用 DoDeembed=True, DeembedDist=port_wall_t，将波端口参考面移至腔体内壁以对齐 CME 耦合矩阵相位"
                >
                  <span className="inline-flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={cavityConfig.waveportDeembed}
                      onChange={(e) => setCavityConfig({ waveportDeembed: e.target.checked })}
                      className="accent-cyan-500"
                    />
                    WavePort 内壁去嵌入 (Deembed = port_wall_t)
                  </span>
                  <span className="rf-mono text-[10px]" style={{ color: cavityConfig.waveportDeembed ? 'var(--ok)' : 'var(--t3)' }}>
                    {cavityConfig.waveportDeembed
                        ? `${(cavityConfig.portWallThicknessMm ?? cavityConfig.wallThicknessMm).toFixed(1)}mm`
                        : 'OFF'}
                  </span>
                </label>
                <label className="flex items-center gap-2 text-[11px] cursor-pointer select-none" style={{ color: 'var(--t2)' }}>
                  <input
                    type="checkbox"
                    checked={hfssRunSim}
                    onChange={(e) => setHfssRunSim(e.target.checked)}
                    className="accent-cyan-500"
                  />
                  步骤 ① 建模完成后立即运行仿真
                </label>
              </div>

              {/* 4-Step Vertical Pipeline (.pipe) */}
              <div className="space-y-1.5">
                <div className="text-[10.5px] font-semibold" style={{ color: 'var(--t3)' }}>
                  四步闭环管线
                </div>
                <div
                  className="rounded-lg overflow-hidden"
                  style={{ border: '1px solid var(--ln2)', background: 'var(--s0)' }}
                >
                  <div className="grid grid-cols-[24px_1fr_auto] items-center gap-2 p-2.5" style={{ borderBottom: '1px solid var(--ln)' }}>
                    <span className="w-5 h-5 rounded-full flex items-center justify-center rf-mono text-[10px] font-semibold" style={{ background: 'var(--ac-s)', color: 'var(--ac)', border: '1px solid var(--ac-l)' }}>
                      1
                    </span>
                    <div>
                      <div className="font-semibold text-[11.5px]">建模 + 波端口</div>
                      <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
                        原生参数化 3D 腔体与波端口
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={hfssLaunching || !refMatrix}
                      onClick={() => void launchLocalHfss()}
                      className="rf-btn sm pri"
                      title={pipeActionTitle('在本机 HFSS 中创建原生参数化 3D 腔体与波端口')}
                    >
                      <Play className="w-2.5 h-2.5 fill-current" /> 执行
                    </button>
                  </div>

                  <div className="grid grid-cols-[24px_1fr_auto] items-center gap-2 p-2.5" style={{ borderBottom: '1px solid var(--ln)' }}>
                    <span className="w-5 h-5 rounded-full flex items-center justify-center rf-mono text-[10px] font-semibold" style={{ border: '1px solid var(--ln3)', color: 'var(--t2)' }}>
                      2
                    </span>
                    <div>
                      <div className="font-semibold text-[11.5px]">仅同步变量</div>
                      <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
                        原地更新杆长/杆径/台高/螺钉/窗宽，不重建
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={hfssLaunching || !refMatrix}
                      onClick={() => void syncHfssVariables(false)}
                      className="rf-btn sm"
                      title={pipeActionTitle('原地将当前尺寸变量推送至已打开的 HFSS 窗口')}
                    >
                      同步
                    </button>
                  </div>

                  <div className="grid grid-cols-[24px_1fr_auto] items-center gap-2 p-2.5" style={{ borderBottom: '1px solid var(--ln)' }}>
                    <span className="w-5 h-5 rounded-full flex items-center justify-center rf-mono text-[10px] font-semibold" style={{ border: '1px solid var(--ln3)', color: 'var(--t2)' }}>
                      3
                    </span>
                    <div>
                      <div className="font-semibold text-[11.5px]">同步并求解</div>
                      <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
                        原地更新变量并执行 Sweep 导出 S2P
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={hfssLaunching || !refMatrix}
                      onClick={() => void syncHfssVariables(true)}
                      className="rf-btn sm acc"
                      title={pipeActionTitle('同步变量并执行 HFSS 扫频求解与 S2P 导出')}
                    >
                      求解
                    </button>
                  </div>

                  <div className="grid grid-cols-[24px_1fr_auto] items-center gap-2 p-2.5">
                    <span className="w-5 h-5 rounded-full flex items-center justify-center rf-mono text-[10px] font-semibold" style={{ background: 'var(--ok-s)', color: 'var(--ok)', border: '1px solid var(--ok-l)' }}>
                      4
                    </span>
                    <div>
                      <div className="font-semibold text-[11.5px]">拉取结果 → CME</div>
                      <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
                        直接导出当前 HFSS 已解 S2P 并在分屏诊断
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={hfssLaunching}
                      onClick={() => {
                        setHfssDrawerOpen(false)
                        useFilterStore.getState().triggerCmePullHfss('active_com', true)
                      }}
                      className="rf-btn sm acc"
                      title={
                        hfssLaunching
                          ? '本机 HFSS 命令执行中，请稍候…'
                          : '从当前 HFSS 窗口导出 S2P 并直接切入分屏 CME 诊断'
                      }
                    >
                      拉取
                    </button>
                  </div>
                </div>
              </div>

              {/* Live HFSS Job Telemetry Log */}
              {hfssJob && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[10.5px]" style={{ color: 'var(--t3)' }}>
                    <span className="inline-flex items-center gap-1.5">
                      <span>当前作业日志</span>
                      {isHfssJobStale && (
                        <span className="rf-tag warn">历史快照（规格已变更）</span>
                      )}
                    </span>
                    <div className="flex items-center gap-1">
                      {isHfssJobRunning && (
                        <button
                          type="button"
                          disabled={hfssCancelling}
                          onClick={() => void cancelLocalHfssJob()}
                          className="rf-btn sm danger"
                          title="向后端发送取消指令中止正在运行的本机 HFSS 任务"
                        >
                          <Square className="w-2.5 h-2.5" /> {hfssCancelling ? '取消中…' : '取消'}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setHfssJob(null)}
                        className="rf-btn sm ghost"
                        title={
                          isHfssJobRunning
                            ? '强制重置前端任务状态（用于后端重启或任务卡死时恢复）'
                            : '清除当前 HFSS 作业日志'
                        }
                      >
                        {isHfssJobRunning ? '强制重置' : '清除'}
                      </button>
                    </div>
                  </div>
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
                    <div className="break-words">
                      [{hfssJob.aedt_version ?? 'HFSS'}] <b>{hfssJob.stage}</b> — {hfssJob.message}
                    </div>
                    {hfssJob.job_dir && (
                      <div className="text-[10px] break-all opacity-80">
                        {hfssJob.job_dir}
                        {hfssJob.s2p_ready && hfssJob.s2p_path ? ` · S2P: ${hfssJob.s2p_path}` : ''}
                      </div>
                    )}
                    {(hfssJobStageLower === 'ready' ||
                      hfssJobStageLower === 'completed' ||
                      hfssJob.s2p_ready) && (
                      <button
                        type="button"
                        disabled={isHfssJobStale}
                        onClick={() => {
                          setHfssDrawerOpen(false)
                          useFilterStore
                            .getState()
                            .triggerCmePullHfss(hfssJob.s2p_ready ? 'latest_job' : 'active_com', true)
                        }}
                        className="rf-btn sm pri mt-1 font-sans"
                        title={
                          isHfssJobStale
                            ? '当前规格已变更，该历史 HFSS 结果不可送入当前规格的 CME 联调，请重新建模求解'
                            : '将本次 HFSS 求解产出的 S2P 送入 CME 联调分屏'
                        }
                      >
                        ⚡ 立即送入 CME 联调分屏
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* V5 One-Click Autonomous Full-Wave Optimization (Auto-ASM) */}
              <AutoAsmControlCard
                variant="drawer"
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
                autoAsmBusy={autoAsmBusy}
                isAutoAsmActive={isAutoAsmActive}
                stopping={Boolean(autoAsmJob?.stopping)}
                specMismatch={isAutoAsmStale}
                hasRefMatrix={Boolean(refMatrix)}
                autoAsmJob={autoAsmJob}
                autoAsmHist={autoAsmHist}
                autoAsmChartOption={autoAsmChartOption}
                cncTolBusy={cncTolBusy}
                cncTolResult={cncTolResult}
                onStart={() => void startHfssAutoAsm()}
                onStop={() => void stopHfssAutoAsm()}
                onApplyBest={applyAutoAsmBestTo3DAndTimeline}
                onResume={() => void resumeHfssAutoAsm()}
                onClearJob={() => setAutoAsmJob(null)}
                onExportReport={(fmt) => void exportAutoAsmReport(fmt)}
                onRunCncToleranceCheck={() => void runCncToleranceCheck()}
              />
            </div>
          </div>
        </div>
    </>
  )
}
