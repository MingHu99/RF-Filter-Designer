import type { EChartsOption } from 'echarts'
import { AlertTriangle, Info, Play, RotateCcw, Sparkles, Square, Trophy } from 'lucide-react'
import type { CavityMetalMaterial } from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'
import { NumericInput } from '../NumericInput'
import { formatDualMaterialLabel } from './MaterialDualSwatch'
import {
  type AutoAsmIterRecord,
  type AutoAsmJobStatus,
  type CncTolResult,
  summarizeScrewTags,
} from './emTypes'

export interface AutoAsmControlCardProps {
  variant: 'stage3' | 'drawer'
  autoAsmMode: 'design_screwless' | 'screw_tune'
  onModeChange: (mode: 'design_screwless' | 'screw_tune') => void
  autoAsmTargetRl: number
  onTargetRlChange: (v: number) => void
  autoAsmMaxIters: number
  onMaxItersChange: (v: number) => void
  autoAsmFixedScrew: number
  onFixedScrewChange: (v: number) => void
  autoAsmNominalIrisScrew: number
  onNominalIrisScrewChange: (v: number) => void
  autoAsmCoarseToFine: boolean
  onCoarseToFineChange: (v: boolean) => void
  autoAsmVerifyFull: boolean
  onVerifyFullChange: (v: boolean) => void
  autoAsmShowGui?: boolean
  onShowGuiChange?: (v: boolean) => void
  effectiveTuningScrewDiameters: number[]
  effectiveIrisScrewDiameters: number[]
  cavitySummary?: {
    cavityWidthMm: number
    cavityHeightMm: number
    cavityCornerRadiusMm: number
    material: CavityMetalMaterial
    resonatorMaterial: CavityMetalMaterial
  }
  autoAsmBusy: boolean
  isAutoAsmActive: boolean
  stopping?: boolean
  specMismatch?: boolean
  hasRefMatrix: boolean
  autoAsmJob: (AutoAsmJobStatus & { originSig?: string; stopping?: boolean }) | null
  autoAsmHist: AutoAsmIterRecord[]
  autoAsmChartOption?: EChartsOption
  cncTolBusy?: boolean
  cncTolResult?: CncTolResult | null
  onStart: () => void
  onStop: () => void
  onApplyBest: () => void
  onResume: () => void
  onClearJob?: () => void
  onExportReport?: (fmt: 'html' | 'md') => void
  onRunCncToleranceCheck?: () => void
}

export function AutoAsmControlCard({
  variant,
  autoAsmMode,
  onModeChange,
  autoAsmTargetRl,
  onTargetRlChange,
  autoAsmMaxIters,
  onMaxItersChange,
  autoAsmFixedScrew,
  onFixedScrewChange,
  autoAsmNominalIrisScrew,
  onNominalIrisScrewChange,
  autoAsmCoarseToFine,
  onCoarseToFineChange,
  autoAsmVerifyFull,
  onVerifyFullChange,
  autoAsmShowGui = false,
  onShowGuiChange,
  effectiveTuningScrewDiameters,
  effectiveIrisScrewDiameters,
  cavitySummary,
  autoAsmBusy,
  isAutoAsmActive,
  stopping = false,
  specMismatch = false,
  hasRefMatrix,
  autoAsmJob,
  autoAsmHist,
  autoAsmChartOption,
  cncTolBusy = false,
  cncTolResult = null,
  onStart,
  onStop,
  onApplyBest,
  onResume,
  onClearJob,
  onExportReport,
  onRunCncToleranceCheck,
}: AutoAsmControlCardProps) {
  const isStage3 = variant === 'stage3'
  const isStopping = Boolean(stopping || autoAsmJob?.stopping)
  const asmState = String(
    autoAsmJob?.stage ?? autoAsmJob?.state ?? autoAsmJob?.status ?? '',
  ).toLowerCase()
  const hasApplyableResult = Boolean(
    autoAsmJob &&
      (autoAsmJob.best_design || autoAsmJob.final_design || autoAsmHist.length > 0),
  )
  const startDisabledTitle = !hasRefMatrix
    ? '请先在阶段 ① 综合生成耦合矩阵后再启动 Auto-ASM'
    : isAutoAsmActive
      ? 'Auto-ASM 闭环正在运行中，请等待完成或先停止当前任务'
      : autoAsmBusy
        ? '正在向后端提交 Auto-ASM 任务…'
        : '启动本机 HFSS 全自动全波闭环优化'
  const staleActionTitle =
    '当前滤波器规格已变更，该 Auto-ASM 结果为历史快照，不可回写、续跑或签核；请重新启动全波闭环'

  return (
    <div
      className="rounded-lg p-2.5 space-y-2"
      style={{ border: '1px solid var(--ac-l)', background: 'var(--s0)' }}
    >
      <div className="flex items-center justify-between gap-2 min-w-0">
        <span
          className="inline-flex items-center gap-1 font-semibold text-[11.5px] text-[var(--ac-tx)] min-w-0 truncate"
          title="全自动全波闭环优化 (Auto-ASM)"
        >
          <Sparkles className="w-3.5 h-3.5 shrink-0" />
          <span className="truncate">Auto-ASM 全波闭环</span>
        </span>
        <span className={`rf-tag shrink-0 ${autoAsmShowGui ? 'wa' : 'cy'}`}>
          {autoAsmShowGui ? '前台可视' : '后台隔离'}
        </span>
      </div>

      <div className={isStage3 ? 'space-y-2 text-[11px]' : 'space-y-1.5 text-[11px]'}>
        <label className="block space-y-0.5">
          <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
            优化模式
          </span>
          <select
            value={autoAsmMode}
            onChange={(e) =>
              onModeChange(e.target.value as 'design_screwless' | 'screw_tune')
            }
            title={
              autoAsmMode === 'design_screwless'
                ? '调杆长 / 窗宽 / 抽头 / 飞杆，保持螺钉固定在预留位置'
                : '锁定 CNC 腔体尺寸，联合调谐频率螺钉与逐窗耦合螺钉'
            }
            className="rf-inp w-full"
          >
            <option value="design_screwless">纯结构设计 (调杆/窗/抽头) · 推荐首步</option>
            <option value="screw_tune">实物螺钉精修 (锁CNC尺寸 · 仅微调)</option>
          </select>
        </label>

        {autoAsmMode === 'screw_tune' ? (
          <div
            className="rounded px-2 py-1.5 text-[10px] leading-snug space-y-1"
            style={{
              background: 'var(--wa-s)',
              border: '1px solid var(--wa)',
              color: 'var(--wa-tx)',
            }}
          >
            <div className="flex items-start gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <div className="min-w-0 space-y-0.5">
                <div className="font-semibold">已锁死杆长 / 窗宽 / 抽头，仅拧螺钉</div>
                <div style={{ color: 'var(--t1)' }}>
                  仅适用于通带已基本对准（偏频 &lt; 50 MHz）的实物调谐；首次全波优化请先跑「纯结构设计」。
                </div>
                {autoAsmFixedScrew < 1.0 && (
                  <div style={{ color: 'var(--wa-tx)' }}>
                    当前预留螺钉仅 {autoAsmFixedScrew.toFixed(2)} mm，往高频退螺钉行程有限（建议 ≥ 1.5 mm）。
                  </div>
                )}
              </div>
            </div>
            <div className="flex items-center gap-1.5 pt-0.5">
              <button
                type="button"
                onClick={() => onModeChange('design_screwless')}
                className="rf-btn sm pri"
              >
                切回纯结构设计
              </button>
              {autoAsmFixedScrew < 1.5 && (
                <button
                  type="button"
                  onClick={() => onFixedScrewChange(1.5)}
                  className="rf-btn sm ghost"
                >
                  预留螺钉设 1.5mm
                </button>
              )}
            </div>
          </div>
        ) : (
          <div
            className="rounded px-2 py-1 text-[10px] leading-snug flex items-start justify-between gap-1.5"
            style={{
              background: 'var(--ac-s)',
              border: '1px solid var(--ac-l)',
              color: 'var(--t1)',
            }}
          >
            <span className="inline-flex items-start gap-1 min-w-0">
              <Info className="w-3 h-3 shrink-0 mt-0.5" style={{ color: 'var(--ac)' }} />
              <span>
                首步推荐：自动调杆长 / 窗宽 / 抽头把通带拉回中心并推高 RL。
              </span>
            </span>
            {autoAsmMaxIters < 8 && (
              <button
                type="button"
                onClick={() => onMaxItersChange(10)}
                className="rf-btn sm ghost shrink-0"
                title="首次优化建议设置 8~12 轮（含粗网格拉频 + 细网格精修）"
              >
                设为10轮
              </button>
            )}
          </div>
        )}

        <div className="grid grid-cols-3 gap-1.5 items-end font-mono text-[10px]">
          <label className="flex flex-col gap-0.5 min-w-0">
            <span className="font-sans truncate" style={{ color: 'var(--t3)' }}>
              目标 RL (dB)
            </span>
            <NumericInput
              min={10}
              max={40}
              step={0.5}
              precision={1}
              value={autoAsmTargetRl}
              onChange={onTargetRlChange}
              className="rf-inp sm w-full"
            />
          </label>
          <label className="flex flex-col gap-0.5 min-w-0">
            <span className="font-sans truncate" style={{ color: 'var(--t3)' }}>
              最大轮数
            </span>
            <NumericInput
              min={1}
              max={20}
              step={1}
              integer
              value={autoAsmMaxIters}
              onChange={onMaxItersChange}
              className="rf-inp sm w-full"
            />
          </label>
          <label className="flex flex-col gap-0.5 min-w-0">
            <span className="font-sans truncate" style={{ color: 'var(--t3)' }}>
              预留螺钉 (mm)
            </span>
            <NumericInput
              min={0}
              max={10}
              step={0.1}
              precision={2}
              value={autoAsmFixedScrew}
              onChange={onFixedScrewChange}
              className="rf-inp sm w-full"
            />
          </label>
        </div>

        {autoAsmMode === 'design_screwless' && (
          <div className="flex items-center justify-between gap-1.5 rounded border border-[var(--ln)] bg-[var(--s0)] px-2 py-1 font-mono text-[10px] min-w-0">
            <span className="font-sans truncate" style={{ color: 'var(--t2)' }}>
              耦合螺钉 (mm)
            </span>
            <div className="inline-flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => onNominalIrisScrewChange(0.0)}
                className={`rounded border px-1.5 py-0.5 cursor-pointer ${
                  autoAsmNominalIrisScrew <= 0.05
                    ? 'border-cyan-500/60 bg-cyan-500/20 text-[var(--ac-tx)] font-semibold'
                    : 'border-[var(--ln2)] bg-[var(--s2)] text-[var(--t2)] hover:text-[var(--t0)]'
                }`}
              >
                0
              </button>
              <button
                type="button"
                onClick={() => onNominalIrisScrewChange(1.5)}
                className={`rounded border px-1.5 py-0.5 cursor-pointer ${
                  Math.abs(autoAsmNominalIrisScrew - 1.5) < 0.05
                    ? 'border-amber-500/60 bg-amber-500/20 text-[var(--wa-tx)] font-semibold'
                    : 'border-[var(--ln2)] bg-[var(--s2)] text-[var(--t2)] hover:text-[var(--t0)]'
                }`}
              >
                1.5
              </button>
              <NumericInput
                min={0}
                max={10}
                step={0.1}
                precision={2}
                value={autoAsmNominalIrisScrew}
                onChange={onNominalIrisScrewChange}
                className="rf-inp sm w-14 text-right"
              />
            </div>
          </div>
        )}

        {/* Locked Stage ② Engineering Summary */}
        {isStage3 && cavitySummary ? (
          <div
            className="rounded border border-[var(--ln)] bg-[var(--s0)] px-2 py-1.5 text-[10px] font-mono space-y-0.5"
            title="自动沿用阶段 ② 的异质螺钉、腔体尺寸、圆角与双金属设置"
          >
            <div className="flex items-center justify-between gap-2 min-w-0">
              <span className="font-sans shrink-0" style={{ color: 'var(--t3)' }}>
                螺钉配置
              </span>
              <span className="text-[var(--ac-tx)] truncate">
                调谐 {summarizeScrewTags(effectiveTuningScrewDiameters)} · 耦合{' '}
                {summarizeScrewTags(effectiveIrisScrewDiameters)}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2 min-w-0">
              <span className="font-sans shrink-0" style={{ color: 'var(--t3)' }}>
                腔体参数
              </span>
              <span className="text-[var(--t1)] truncate">
                {cavitySummary.cavityWidthMm}×{cavitySummary.cavityHeightMm} · R
                {cavitySummary.cavityCornerRadiusMm.toFixed(1)} ·{' '}
                {formatDualMaterialLabel(
                  cavitySummary.material,
                  cavitySummary.resonatorMaterial,
                )}
              </span>
            </div>
          </div>
        ) : (
          <div className="rounded border border-[var(--ln)] bg-[var(--s0)] px-2 py-1 text-[10px] font-mono flex items-center justify-between gap-2 min-w-0">
            <span className="font-sans shrink-0" style={{ color: 'var(--t3)' }}>
              螺钉配置
            </span>
            <span className="text-[var(--ac-tx)] truncate">
              调谐 {summarizeScrewTags(effectiveTuningScrewDiameters)} · 耦合{' '}
              {summarizeScrewTags(effectiveIrisScrewDiameters)}
            </span>
          </div>
        )}

        <div className="space-y-1 pt-0.5 text-[10.5px]" style={{ color: 'var(--t2)' }}>
          <label
            className="flex items-center gap-1.5 cursor-pointer select-none min-w-0"
            title="先用粗网格 DeltaS=0.025 快速逼近，达标后切换细网格 DeltaS=0.012 精修"
          >
            <input
              type="checkbox"
              checked={autoAsmCoarseToFine}
              onChange={(e) => onCoarseToFineChange(e.target.checked)}
              className="accent-cyan-500 shrink-0"
            />
            <span className="truncate">两阶段网格加速 (0.025→0.012)</span>
          </label>
          <label
            className="flex items-center gap-1.5 cursor-pointer select-none min-w-0"
            title="半模型达标后自动拉起完整全模型验证 (_Verified_Full)"
          >
            <input
              type="checkbox"
              checked={autoAsmVerifyFull}
              onChange={(e) => onVerifyFullChange(e.target.checked)}
              className="accent-cyan-500 shrink-0"
            />
            <span className="truncate">达标后自动全模型终检</span>
          </label>
          {onShowGuiChange && (
            <label
              className="flex items-center gap-1.5 cursor-pointer select-none min-w-0"
              title="关闭时在后台静默隔离求解不抢焦点；开启后弹出 HFSS 窗口实时查看每轮建模与网格求解进度"
            >
              <input
                type="checkbox"
                checked={autoAsmShowGui}
                onChange={(e) => onShowGuiChange(e.target.checked)}
                className="accent-cyan-500 shrink-0"
              />
              <span className="truncate">前台显示 HFSS 窗口 (实时可视化)</span>
            </label>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5 pt-1">
          <button
            type="button"
            disabled={autoAsmBusy || isAutoAsmActive || !hasRefMatrix}
            onClick={onStart}
            title={startDisabledTitle}
            className={
              isStage3
                ? 'rf-btn pri flex-1 justify-center'
                : 'rf-btn sm pri flex-1 justify-center'
            }
          >
            <Play className={isStage3 ? 'w-3.5 h-3.5 fill-current' : 'w-3 h-3 fill-current'} />
            {isAutoAsmActive
              ? isStopping
                ? '正在停止当前扫频…'
                : isStage3
                  ? 'Auto-ASM 闭环运行中…'
                  : 'Auto-ASM 运行中…'
              : isStage3
                ? '启动全自动全波闭环'
                : '启动全自动闭环'}
          </button>
          {isAutoAsmActive && (
            <button
              type="button"
              disabled={isStopping}
              onClick={onStop}
              className={isStage3 ? 'rf-btn danger' : 'rf-btn sm danger'}
              title={
                isStopping
                  ? '已发送停止指令，正在等待当前扫频结束并回写历史最优解 x_best'
                  : '安全停止并回写历史最优解 x_best'
              }
            >
              <Square className="w-3 h-3 fill-current" />{' '}
              {isStopping ? '正在停止当前扫频…' : '停止'}
            </button>
          )}
          {isAutoAsmActive && onClearJob && (
            <button
              type="button"
              onClick={onClearJob}
              className="rf-btn sm ghost"
              title="强制重置前端任务状态（用于后端重启或任务卡死时恢复交互）"
            >
              强制重置
            </button>
          )}
        </div>

        {isStage3 && specMismatch && autoAsmJob && (
          <div
            className="rounded px-2 py-1 text-[10px] leading-snug flex items-center justify-between gap-1.5"
            style={{
              background: 'var(--wa-s)',
              border: '1px solid var(--wa-l)',
              color: 'var(--wa-tx)',
            }}
          >
            <span className="inline-flex items-center gap-1 font-semibold">
              <AlertTriangle className="w-3 h-3 shrink-0" />
              历史快照（规格已变更）— 不可回写或签核
            </span>
            {onClearJob && (
              <button
                type="button"
                onClick={onClearJob}
                className="rf-btn sm ghost shrink-0"
                title="清除该历史任务快照"
              >
                清除
              </button>
            )}
          </div>
        )}

        {isStage3 && hasApplyableResult && (
          <div className="flex items-center gap-1.5 pt-0.5">
            <button
              type="button"
              disabled={specMismatch}
              onClick={onApplyBest}
              className="rf-btn sm acc flex-1 justify-center"
              title={
                specMismatch
                  ? staleActionTitle
                  : '将本轮 Auto-ASM 最优物理尺寸应用到 3D 装配与演进时间轴'
              }
            >
              <Trophy className="w-3 h-3" /> 应用最优尺寸至 3D
            </button>
            {!isAutoAsmActive && (
              <button
                type="button"
                disabled={autoAsmBusy || specMismatch}
                onClick={onResume}
                className="rf-btn sm justify-center"
                title={
                  specMismatch
                    ? staleActionTitle
                    : autoAsmBusy
                      ? '正在提交续跑任务…'
                      : '直接从本次最优物理尺寸热启动续跑（无需重头开始）'
                }
              >
                <RotateCcw className="w-3 h-3" /> 断点续跑
              </button>
            )}
          </div>
        )}

        {!isStage3 && autoAsmJob && (
          <div className="mt-2 space-y-1.5 rounded border border-[var(--ln)] bg-[var(--s0)] p-2 font-mono text-[10px]">
            <div className="flex flex-wrap items-center justify-between gap-1">
              <div className="flex flex-wrap items-center gap-1">
                <span className="text-[var(--ac-tx)] font-semibold">
                  [{asmState || 'queued'}]{' '}
                  {autoAsmJob.best_rl_db != null
                    ? `Best RL ${autoAsmJob.best_rl_db.toFixed(2)} dB`
                    : ''}
                </span>
                {specMismatch && (
                  <span className="rf-tag warn font-sans">历史快照（规格已变更）</span>
                )}
                {isAutoAsmActive && isStopping && (
                  <span className="rf-tag warn font-sans">正在停止当前扫频…</span>
                )}
              </div>
              {onClearJob && (
                <button
                  type="button"
                  onClick={onClearJob}
                  className="text-[var(--t3)] hover:text-[var(--t0)] cursor-pointer font-sans"
                  title={
                    isAutoAsmActive
                      ? '强制重置前端任务状态（用于后端重启或任务卡死时恢复交互）'
                      : '清除当前任务记录'
                  }
                >
                  {isAutoAsmActive ? '强制重置' : '清除'}
                </button>
              )}
            </div>
            {autoAsmJob.message && (
              <div className="font-sans text-[var(--t1)] break-words">
                {autoAsmJob.message}
              </div>
            )}

            {autoAsmChartOption && Object.keys(autoAsmChartOption).length > 0 && (
              <div className="h-[135px] w-full">
                <EChartBox option={autoAsmChartOption} className="h-full w-full" />
              </div>
            )}

            {autoAsmHist.length > 0 && (
              <div className="max-h-32 overflow-y-auto border-t border-[var(--ln)] pt-1">
                <table className="w-full text-left tabular-nums">
                  <thead className="text-[var(--t3)]">
                    <tr>
                      <th className="py-0.5">轮</th>
                      <th className="py-0.5">阶段</th>
                      <th className="py-0.5">RL (dB)</th>
                      <th className="py-0.5">残差</th>
                    </tr>
                  </thead>
                  <tbody>
                    {autoAsmHist.map((h, i) => {
                      const iterNum = h.iteration ?? h.iter ?? i
                      const stageLbl = h.stage ?? h.mesh_stage ?? 'asm'
                      const rl = h.passband_rl_db ?? h.pb_rl_db ?? h.rl_db
                      const resNorm =
                        h.parameter_error_norm ?? h.err_norm ?? h.residual_norm
                      return (
                        <tr key={`asm-it-${i}`} className="border-t border-[var(--ln)]">
                          <td className="py-0.5 text-[var(--ac-tx)]">#{iterNum}</td>
                          <td className="py-0.5 text-[var(--t2)]">{stageLbl}</td>
                          <td
                            className={`py-0.5 font-semibold ${
                              rl != null && rl >= autoAsmTargetRl
                                ? 'text-[var(--ok-tx)]'
                                : 'text-[var(--wa-tx)]'
                            }`}
                          >
                            {rl != null ? rl.toFixed(2) : '—'}
                          </td>
                          <td className="py-0.5 text-[var(--t1)]">
                            {resNorm != null ? resNorm.toFixed(4) : '—'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {autoAsmJob.diagnostics_warnings &&
              autoAsmJob.diagnostics_warnings.length > 0 && (
                <div className="rounded border border-amber-500/40 bg-[var(--wa-s)] px-2 py-1.5 text-[10px] text-[var(--wa-tx)] space-y-0.5 font-sans">
                  {autoAsmJob.diagnostics_warnings.map((w, wi) => (
                    <div key={wi}>⚠️ {w}</div>
                  ))}
                </div>
              )}

            {hasApplyableResult && (
              <div className="space-y-1 pt-1">
                <button
                  type="button"
                  disabled={specMismatch}
                  onClick={onApplyBest}
                  className="rf-btn sm acc w-full justify-center font-sans"
                  title={
                    specMismatch
                      ? staleActionTitle
                      : '将本轮 Auto-ASM 最优尺寸应用到 3D 模型与演进时间轴'
                  }
                >
                  🏆 应用最优尺寸到 3D 与时间轴
                </button>
                <div className="flex flex-wrap items-center gap-1 font-sans">
                  {!isAutoAsmActive && (
                    <button
                      type="button"
                      disabled={autoAsmBusy || specMismatch}
                      onClick={onResume}
                      className="rf-btn sm ghost flex-1 justify-center"
                      title={
                        specMismatch
                          ? staleActionTitle
                          : autoAsmBusy
                            ? '正在提交续跑任务…'
                            : '直接从本次最优物理尺寸热启动续跑（无需重头开始）'
                      }
                    >
                      断点续跑
                    </button>
                  )}
                  {onExportReport && (
                    <>
                      <button
                        type="button"
                        disabled={specMismatch || !autoAsmJob?.job_id}
                        onClick={() => onExportReport('html')}
                        className="rf-btn sm ghost flex-1 justify-center"
                        title={
                          specMismatch
                            ? staleActionTitle
                            : !autoAsmJob?.job_id
                              ? '请先运行 Auto-ASM 闭环优化后再导出报告'
                              : '导出可打印离线 HTML 验收报告（含 SVG S11/S21 曲线与参数对比表）'
                        }
                      >
                        验收报告 .HTML
                      </button>
                      <button
                        type="button"
                        disabled={specMismatch || !autoAsmJob?.job_id}
                        onClick={() => onExportReport('md')}
                        className="rf-btn sm ghost"
                        title={
                          specMismatch
                            ? staleActionTitle
                            : !autoAsmJob?.job_id
                              ? '请先运行 Auto-ASM 闭环优化后再导出报告'
                              : '导出 Markdown 验收报告'
                        }
                      >
                        .MD
                      </button>
                    </>
                  )}
                  {onRunCncToleranceCheck && (
                    <button
                      type="button"
                      disabled={cncTolBusy || !hasRefMatrix}
                      onClick={onRunCncToleranceCheck}
                      className="rf-btn sm ghost flex-1 justify-center"
                      title={
                        !hasRefMatrix
                          ? '请先在阶段 ① 综合生成耦合矩阵后再核算加工公差良率'
                          : cncTolBusy
                            ? '正在执行 ±0.02mm 蒙特卡洛公差核算…'
                            : '用当前最优物理尺寸核算 ±0.02mm CNC 加工直通良率与螺钉调谐余量'
                      }
                    >
                      {cncTolBusy ? '核算中…' : '±0.02mm 良率'}
                    </button>
                  )}
                </div>
                {cncTolResult && (
                  <div
                    className="rounded border px-2 py-1.5 text-[10px] font-sans space-y-1"
                    style={{
                      borderColor: cncTolResult.tunable_margin_ok
                        ? 'rgba(16,185,129,0.45)'
                        : 'rgba(245,158,11,0.55)',
                      background: 'var(--s1)',
                    }}
                  >
                    <div className="flex items-center justify-between font-mono">
                      <span>
                        裸腔直通良率{' '}
                        <b style={{ color: 'var(--ac)' }}>
                          {cncTolResult.as_machined_yield_pct.toFixed(1)}%
                        </b>
                      </span>
                      <span>
                        3σ 频偏 ±{cncTolResult.worst_3sigma_df_mhz.toFixed(1)} MHz
                      </span>
                    </div>
                    <div style={{ color: 'var(--t2)' }}>{cncTolResult.summary}</div>
                    <div className="flex flex-wrap gap-1 font-mono text-[9.5px]">
                      {cncTolResult.per_cavity_margin.map((cm) => (
                        <span
                          key={cm.cavity}
                          className="rounded px-1.5 py-0.5"
                          style={{
                            background: cm.margin_ok
                              ? 'rgba(16,185,129,0.14)'
                              : 'rgba(245,158,11,0.18)',
                            color: cm.margin_ok ? 'var(--ok)' : 'var(--wa)',
                          }}
                        >
                          C{cm.cavity}({cm.screw_spec}): 需±{cm.req_turns.toFixed(2)}圈
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
