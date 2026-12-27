import { useState } from 'react'
import { CheckCircle2, Code2, Download, FileSpreadsheet, FileText } from 'lucide-react'
import { type AutoAsmJobStatus, type CncTolResult, type SpaceMappingData, summarizeScrewTags } from './emTypes'

export interface Stage3DeliveryCardsProps {
  order: number
  dfmLintCount: number
  cavityCornerRadiusMm: number
  effectiveTuningScrewDiameters: number[]
  effectiveIrisScrewDiameters: number[]
  autoAsmJob: (AutoAsmJobStatus & { originSig?: string; stopping?: boolean }) | null
  autoAsmStale?: boolean
  smData: SpaceMappingData | null
  autoAsmTargetRl: number
  cncTolResult: CncTolResult | null
  cncTolBusy: boolean
  hasRefMatrix: boolean
  loading: boolean
  onRunCncToleranceCheck: () => void
  onOpenReliabilityMc: () => void
  onExportAutoAsmReport: (fmt: 'html' | 'md') => void
  onExportMachiningBom: (fmt: 'markdown' | 'csv') => void
  onExportCad: (fmt: 'step' | 'dxf') => void
  onGenerateSolverScript: (target: 'pyaedt' | 'openems' | 'palace') => void
  onExportTouchstone: () => void
  onExportProjectJson: () => void
}

export function Stage3DeliveryCards({
  order,
  dfmLintCount,
  cavityCornerRadiusMm,
  effectiveTuningScrewDiameters,
  effectiveIrisScrewDiameters,
  autoAsmJob,
  autoAsmStale = false,
  smData,
  autoAsmTargetRl,
  cncTolResult,
  cncTolBusy,
  hasRefMatrix,
  loading,
  onRunCncToleranceCheck,
  onOpenReliabilityMc,
  onExportAutoAsmReport,
  onExportMachiningBom,
  onExportCad,
  onGenerateSolverScript,
  onExportTouchstone,
  onExportProjectJson,
}: Stage3DeliveryCardsProps) {
  const [showAllCavities, setShowAllCavities] = useState(false)

  const allCavityMargins = cncTolResult?.per_cavity_margin ?? []
  const outOfTolCount = allCavityMargins.filter((cm) => !cm.margin_ok).length
  const displayedCavityMargins = (() => {
    if (allCavityMargins.length === 0) return []
    if (showAllCavities) {
      return [...allCavityMargins].sort((a, b) => a.cavity - b.cavity)
    }
    const worstFirst = [...allCavityMargins].sort((a, b) => {
      if (a.margin_ok !== b.margin_ok) return a.margin_ok ? 1 : -1
      return b.req_turns - a.req_turns
    })
    return worstFirst.slice(0, Math.max(4, outOfTolCount))
  })()

  const reportDisabled = !autoAsmJob?.job_id || autoAsmStale
  const reportTitle = (fmtLabel: string) =>
    autoAsmStale
      ? '当前滤波器规格已变更，该 Auto-ASM 任务为历史快照，不可用于签核导出；请重新运行全波优化'
      : !autoAsmJob?.job_id
        ? '请先在左侧运行一次 Auto-ASM 全波闭环优化后再导出验收报告'
        : `导出离线 ${fmtLabel} 验收报告（含 S11/S21 曲线与指标签核）`

  const geomExportTitle = (label: string) =>
    !hasRefMatrix
      ? '请先在阶段 ① 完成耦合矩阵综合后再导出制造文件'
      : loading
        ? '3D 几何计算或 ASM 优化进行中，请稍候…'
        : label

  const cncCheckTitle = !hasRefMatrix
    ? '请先在阶段 ① 综合生成耦合矩阵后再核算 ±0.02mm 加工公差'
    : cncTolBusy
      ? '正在执行 ±0.02mm CNC 蒙特卡洛公差良率核算…'
      : '立即核算当前几何 ±0.02mm 裸腔直通良率与逐腔螺钉补偿圈数余量'

  return (
    <>
      {/* 5 Pre-Flight Sign-Off Badges */}
      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
        <b style={{ color: 'var(--t0)' }}>📦 工程签核与制造交付包</b>
        <span className="rf-tag ok">✓ 矩阵 N={order}</span>
        <span className={`rf-tag ${dfmLintCount > 0 ? 'warn' : 'ok'}`}>
          {dfmLintCount > 0 ? `⚠ DFM ${dfmLintCount} 项` : '✓ 防破孔净壁 PASS'}
        </span>
        <span className={`rf-tag ${cavityCornerRadiusMm > 0.01 ? 'cy' : 'warn'}`}>
          {cavityCornerRadiusMm > 0.01
            ? `✓ 立铣圆角 R${cavityCornerRadiusMm.toFixed(1)}mm`
            : '⚠ 无内腔圆角 (R0.0mm)'}
        </span>
        <span className="rf-tag cy">
          ✓ 螺钉 {summarizeScrewTags(effectiveTuningScrewDiameters)}/
          {summarizeScrewTags(effectiveIrisScrewDiameters)}
        </span>
        {autoAsmStale ? (
          <span
            className="rf-tag warn"
            title="当前滤波器规格已变更，此 Auto-ASM 全波结果属于历史快照，不可作为当前规格的终检签核"
          >
            ⚠ 历史快照（规格已变更）
          </span>
        ) : (() => {
          const bestRl = autoAsmJob?.best_rl_db ?? smData?.final_rl_db ?? null
          const rlPass = bestRl !== null && bestRl >= autoAsmTargetRl
          return (
            <span
              className={`rf-tag ${bestRl === null ? '' : rlPass ? 'ok' : 'warn'}`}
              title={
                bestRl === null
                  ? '尚未运行全波或 ASM 终检'
                  : rlPass
                    ? `已达到目标回波损耗 ≥ ${autoAsmTargetRl.toFixed(1)} dB`
                    : `低于目标回波损耗 (${autoAsmTargetRl.toFixed(1)} dB)，建议继续优化`
              }
            >
              {autoAsmJob?.best_rl_db != null
                ? `${rlPass ? '✓' : '⚠'} 全波 RL ${autoAsmJob.best_rl_db.toFixed(1)}dB`
                : smData
                  ? `${rlPass ? '✓' : '⚠'} ASM RL ${smData.final_rl_db.toFixed(1)}dB`
                  : '待全波终检'}
            </span>
          )
        })()}
      </div>

      {/* Inline ±0.02mm CNC Tolerance Yield Sign-Off Bar ([D2]) */}
      <div
        className="rounded-md border px-2.5 py-1.5 flex flex-wrap items-center justify-between gap-2 text-[10.5px]"
        style={{
          borderColor: cncTolResult
            ? cncTolResult.tunable_margin_ok
              ? 'var(--ok-l)'
              : 'var(--wa-l)'
            : 'var(--ln2)',
          background: 'var(--s0)',
        }}
      >
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <b style={{ color: 'var(--t0)' }}>±0.02mm CNC 加工公差签核:</b>
          {cncTolResult ? (
            <>
              <span className="rf-mono">
                裸腔直通良率{' '}
                <b style={{ color: 'var(--ac)' }}>
                  {cncTolResult.as_machined_yield_pct.toFixed(1)}%
                </b>
              </span>
              <span className="rf-mono">
                3σ 频偏{' '}
                <b style={{ color: 'var(--t1)' }}>
                  ±{cncTolResult.worst_3sigma_df_mhz.toFixed(1)} MHz
                </b>
              </span>
              {displayedCavityMargins.map((cm) => (
                <span
                  key={cm.cavity}
                  className={`rf-tag rf-mono ${cm.margin_ok ? 'ok' : 'warn'}`}
                  title={
                    cm.margin_ok
                      ? `第 ${cm.cavity} 腔 (${cm.screw_spec}) 需补偿行程 ±${cm.req_stroke_mm.toFixed(2)} mm，螺钉余量充足`
                      : `第 ${cm.cavity} 腔 (${cm.screw_spec}) 需补偿行程 ±${cm.req_stroke_mm.toFixed(2)} mm，超出单螺钉安全余量`
                  }
                >
                  {cm.margin_ok ? '' : '⚠ '}C{cm.cavity}({cm.screw_spec}): ±{cm.req_turns.toFixed(2)}圈
                </span>
              ))}
              {allCavityMargins.length > 4 && (
                <button
                  type="button"
                  onClick={() => setShowAllCavities((v) => !v)}
                  className="rf-btn sm ghost"
                  title={
                    showAllCavities
                      ? '收起至最严苛余量预览'
                      : `展开查看全部 ${allCavityMargins.length} 个谐振腔的螺钉补偿圈数余量`
                  }
                >
                  {showAllCavities
                    ? '收起腔体余量'
                    : `展开全部 ${allCavityMargins.length} 腔${outOfTolCount > 0 ? `（${outOfTolCount} 腔超差）` : ''}`}
                </button>
              )}
            </>
          ) : (
            <span style={{ color: 'var(--t3)' }}>
              点击右侧立即核算当前几何 ±0.02mm 裸腔直通良率与逐腔异质螺钉补偿圈数余量
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            disabled={cncTolBusy || !hasRefMatrix}
            onClick={onRunCncToleranceCheck}
            className="rf-btn sm acc"
            title={cncCheckTitle}
          >
            <CheckCircle2 className="w-3 h-3" />
            {cncTolBusy ? '核算中…' : '重新核算 ±0.02mm'}
          </button>
          <button
            type="button"
            onClick={onOpenReliabilityMc}
            className="rf-btn sm ghost"
            title="跳转至 ⑤ 工程可靠性查看 ±0.02mm 公差包络与蒙特卡洛分布"
          >
            查看公差包络图 →
          </button>
        </div>
      </div>

      {/* 5 Consolidated Delivery Cards (V7 Auto-Fit Container Grid — zero button clipping!) */}
      <div className="grid grid-cols-[repeat(auto-fit,minmax(168px,1fr))] gap-1.5">
        <div
          className="rounded-md border p-2 flex flex-col gap-1"
          style={{
            background: 'var(--s0)',
            borderColor: autoAsmStale ? 'var(--wa-l)' : 'var(--ln)',
          }}
        >
          <div className="flex items-center justify-between gap-1">
            <b className="text-[11px]" style={{ color: autoAsmStale ? 'var(--wa-tx)' : 'var(--ac)' }}>
              📄 离线验收报告
            </b>
            {autoAsmStale && <span className="rf-tag warn text-[9px]">历史快照</span>}
          </div>
          <span className="text-[10px]" style={{ color: autoAsmStale ? 'var(--wa-tx)' : 'var(--t3)' }}>
            {autoAsmStale ? '规格已变更，请重新求解后签核' : '含矢量曲线与指标签核'}
          </span>
          <div className="flex items-center gap-1 pt-0.5 mt-auto">
            <button
              type="button"
              disabled={reportDisabled}
              onClick={() => onExportAutoAsmReport('html')}
              className="rf-btn sm acc flex-1"
              title={reportTitle('HTML')}
            >
              <FileText className="w-3 h-3" /> .HTML
            </button>
            <button
              type="button"
              disabled={reportDisabled}
              onClick={() => onExportAutoAsmReport('md')}
              className="rf-btn sm ghost"
              title={reportTitle('Markdown')}
            >
              .MD
            </button>
          </div>
        </div>

        <div
          className="rounded-md border p-2 flex flex-col gap-1"
          style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
        >
          <b className="text-[11px]" style={{ color: 'var(--ok)' }}>
            🛠 CNC BOM + 孔位
          </b>
          <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
            杆长·R{cavityCornerRadiusMm.toFixed(1)}·异质攻牙XYZ
          </span>
          <div className="flex items-center gap-1 pt-0.5 mt-auto">
            <button
              type="button"
              disabled={!hasRefMatrix || loading}
              onClick={() => onExportMachiningBom('markdown')}
              className="rf-btn sm flex-1"
              title={geomExportTitle('导出 CNC 加工 BOM 与螺钉孔位坐标表 (.md)')}
            >
              BOM .MD
            </button>
            <button
              type="button"
              disabled={!hasRefMatrix || loading}
              onClick={() => onExportMachiningBom('csv')}
              className="rf-btn sm"
              title={geomExportTitle('导出 CNC 加工 BOM 与螺钉孔位坐标表 (.csv)')}
            >
              <FileSpreadsheet className="w-3 h-3" /> CSV
            </button>
          </div>
        </div>

        <div
          className="rounded-md border p-2 flex flex-col gap-1"
          style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
        >
          <b className="text-[11px]" style={{ color: 'var(--t0)' }}>
            🧊 3D STEP & 2D DXF
          </b>
          <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
            CNC 加工级实体与平面图
          </span>
          <div className="flex items-center gap-1 pt-0.5 mt-auto">
            <button
              type="button"
              disabled={!hasRefMatrix || loading}
              onClick={() => onExportCad('step')}
              className="rf-btn sm flex-1"
              title={geomExportTitle('导出 ISO 10303-21 3D 加工级实体模型 (.step)')}
            >
              <Download className="w-3 h-3" /> STEP
            </button>
            <button
              type="button"
              disabled={!hasRefMatrix || loading}
              onClick={() => onExportCad('dxf')}
              className="rf-btn sm flex-1"
              title={geomExportTitle('导出 AutoCAD 2D 工程图纸 (.dxf)')}
            >
              DXF
            </button>
          </div>
        </div>

        <div
          className="rounded-md border p-2 flex flex-col gap-1"
          style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
        >
          <b className="text-[11px]" style={{ color: 'var(--wa)' }}>
            🐍 全波求解器脚本
          </b>
          <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
            pyAEDT · openEMS · Palace
          </span>
          <div className="flex flex-wrap items-center gap-1 pt-0.5 mt-auto">
            <button
              type="button"
              disabled={!hasRefMatrix || loading}
              onClick={() => onGenerateSolverScript('pyaedt')}
              className="rf-btn sm flex-1"
              title={geomExportTitle('生成并导出 Ansys HFSS pyAEDT 全参数化建模与仿真脚本 (.py)')}
            >
              <Code2 className="w-3 h-3" /> pyAEDT
            </button>
            <button
              type="button"
              disabled={!hasRefMatrix || loading}
              onClick={() => onGenerateSolverScript('openems')}
              className="rf-btn sm ghost px-1.5"
              title={geomExportTitle('生成并导出 openEMS FDTD 开源电磁仿真脚本与网格 (.py)')}
            >
              openEMS
            </button>
            <button
              type="button"
              disabled={!hasRefMatrix || loading}
              onClick={() => onGenerateSolverScript('palace')}
              className="rf-btn sm ghost px-1.5"
              title={geomExportTitle('生成并导出 AWS Palace FEM 开源求解配置与 Gmsh 网格脚本')}
            >
              Palace
            </button>
          </div>
        </div>

        <div
          className="rounded-md border p-2 flex flex-col gap-1"
          style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
        >
          <b className="text-[11px]" style={{ color: 'var(--t1)' }}>
            📊 Touchstone & 归档
          </b>
          <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
            .s2p 曲线与全状态快照
          </span>
          <div className="flex items-center gap-1 pt-0.5 mt-auto">
            <button
              type="button"
              disabled={!hasRefMatrix}
              onClick={onExportTouchstone}
              className="rf-btn sm flex-1"
              title={
                !hasRefMatrix
                  ? '请先在阶段 ① 完成耦合矩阵综合后再导出 .s2p 曲线'
                  : '导出当前耦合矩阵 Touchstone 二端口 S 参数 (.s2p)'
              }
            >
              .s2p
            </button>
            <button
              type="button"
              onClick={onExportProjectJson}
              className="rf-btn sm ghost flex-1"
              title="保存包含指标、矩阵、腔体参数与仿真缓存的完整工程文件 (.rfproj)"
            >
              .rfproj
            </button>
          </div>
        </div>
      </div>
    </>
  )
}
