import type { Dispatch, RefObject, SetStateAction } from 'react'
import type { EChartsOption } from 'echarts'
import {
  AlertTriangle,
  CheckCircle2,
  PanelRightClose,
  PanelRightOpen,
} from 'lucide-react'
import type { CmeResponseData } from '../../types/filter'
import { EChartBox } from '../EChartBox'
import { SplitResizer } from '../ui/SplitResizer'
import { CavityDetuningMiniMap } from './CavityDetuningMiniMap'

export interface CmeConvergenceBannerProps {
  result: CmeResponseData
  elapsedMs: number | null
  recomputedForGeom: boolean
  showMiniMap: boolean
  setShowMiniMap: Dispatch<SetStateAction<boolean>>
}

/** V4/V6 convergence banner + mini-map toggle strip. */
export function CmeConvergenceBanner({
  result,
  elapsedMs,
  recomputedForGeom,
  showMiniMap,
  setShowMiniMap,
}: CmeConvergenceBannerProps) {
  return (
    <div className={`rf-banner ${result.converged ? 'ok' : 'warn'} justify-between flex-wrap gap-2`}>
      <div className="flex items-center gap-2 flex-wrap">
        {result.converged ? (
          <CheckCircle2 className="h-4 w-4 shrink-0" />
        ) : (
          <AlertTriangle className="h-4 w-4 shrink-0" />
        )}
        <span>
          <b>{result.converged ? 'CME 已紧收敛' : 'CME 未紧收敛'}</b> · RMSE{' '}
          {result.passband_rmse_db.toFixed(3)} dB
          {elapsedMs !== null ? ` · ${elapsedMs.toFixed(0)} ms` : ''}
          {!result.converged && ' — 推荐行已默认取消勾选以防误调'}
        </span>
        {recomputedForGeom && (
          <span
            className="rf-tag cy"
            title="提取期间检测到 3D 滑块或几何参数变化，已保留本次耦合矩阵拟合结果并按最新几何重算螺钉差值"
          >
            已按最新几何重算螺钉差值
          </span>
        )}
      </div>
      <div className="flex items-center gap-2">
        <label className="inline-flex items-center gap-1 text-[10.5px] cursor-pointer" style={{ color: 'var(--t1)' }}>
          <input
            type="checkbox"
            checked={showMiniMap}
            onChange={(e) => setShowMiniMap(e.target.checked)}
            className="accent-cyan-400"
          />
          内嵌腔体热力图
        </label>
        <span className="rf-tag cy rf-mono">
          Port去嵌 {result.port_phase.port1_phase_deg.toFixed(1)}° /{' '}
          {result.port_phase.port2_phase_deg.toFixed(1)}°
        </span>
      </div>
    </div>
  )
}

export interface CmeDiagnosticsChartsProps {
  result: CmeResponseData
  isCoaxFamily: boolean
  sourceLabel: string
  overlayOption: EChartsOption
  detuningBarOption: EChartsOption
  couplingBarOption: EChartsOption
  isCmeTopWide: boolean
  cmeTopRowRef: RefObject<HTMLDivElement | null>
  cmeMapW: number
  adjustCmeMapW: (deltaPx: number) => void
  resetCmeMapW: () => void
  showMiniMap: boolean
  setShowMiniMap: Dispatch<SetStateAction<boolean>>
  goldenResultTopology?: string
  specTopology: string
  hoveredResonatorIdx: number | null
  setHoveredResonatorIdx: (idx: number | null) => void
  selectedCavities: number[]
  setSelectedCavities: Dispatch<SetStateAction<number[]>>
}

/**
 * Fit-vs-measured overlay chart, draggable/collapsible cavity detuning mini-map,
 * Δf / ΔM diagnostic bar charts and coaxial physical coupling-error hints.
 */
export function CmeDiagnosticsCharts({
  result,
  isCoaxFamily,
  sourceLabel,
  overlayOption,
  detuningBarOption,
  couplingBarOption,
  isCmeTopWide,
  cmeTopRowRef,
  cmeMapW,
  adjustCmeMapW,
  resetCmeMapW,
  showMiniMap,
  setShowMiniMap,
  goldenResultTopology,
  specTopology,
  hoveredResonatorIdx,
  setHoveredResonatorIdx,
  selectedCavities,
  setSelectedCavities,
}: CmeDiagnosticsChartsProps) {
  return (
    <>
      {/* Top Row: Fit Chart + Draggable & Collapsible Embedded Cavity Detuning Mini-Map */}
      <div
        ref={cmeTopRowRef}
        className={`flex gap-1.5 items-stretch ${isCmeTopWide ? 'flex-row' : 'flex-col'}`}
      >
        <div className="rf-panel h-[230px] flex-1 min-w-0">
          <div className="rf-ph">
            <b>通带拟合 (实测 vs CME 重构)</b>
            <div className="flex-1" />
            <span className="rf-mono text-[10px] truncate" style={{ color: 'var(--t3)' }}>
              {sourceLabel}
            </span>
          </div>
          <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
            <EChartBox option={overlayOption} className="h-full w-full" />
          </div>
        </div>

        {showMiniMap ? (
          <>
            {isCmeTopWide && (
              <SplitResizer
                direction="horizontal"
                invert
                onResize={adjustCmeMapW}
                onReset={resetCmeMapW}
                title="拖拽调整最右侧腔体失谐热力图宽度（双击重置）"
              />
            )}
            <div
              className="rf-panel h-[230px] shrink-0"
              style={isCmeTopWide ? { width: `${cmeMapW}px` } : undefined}
            >
              <div className="rf-ph">
                <b className="truncate">腔体失谐热力图</b>
                <div className="flex-1" />
                <button
                  type="button"
                  onClick={() => setShowMiniMap(false)}
                  className="rf-btn sm icon ghost shrink-0"
                  title="收起腔体失谐热力图栏（收起后可随时从右边缘拉出）"
                  aria-label="收起腔体失谐热力图"
                >
                  <PanelRightClose className="w-3.5 h-3.5" />
                </button>
              </div>
            <div
              className="flex-1 min-h-0 flex items-center justify-center p-1.5"
              style={{ background: 'var(--s0)' }}
            >
              <CavityDetuningMiniMap
                detunings={result.resonator_detunings}
                topology={result.extracted_matrix?.topology || goldenResultTopology || specTopology}
                selectable={isCoaxFamily}
                hoveredResonatorIdx={hoveredResonatorIdx}
                selectedCavities={selectedCavities}
                onHoverResonator={setHoveredResonatorIdx}
                onToggleCavity={(idx) =>
                  setSelectedCavities((prev) =>
                    prev.includes(idx) ? prev.filter((k) => k !== idx) : [...prev, idx],
                  )
                }
              />
            </div>
          </div>
          </>
        ) : (
          isCmeTopWide && (
            <button
              type="button"
              onClick={() => setShowMiniMap(true)}
              className="rf-collapsed-rail h-[230px] rounded-[7px]"
              style={{ border: '1px solid var(--ln)' }}
              title="点击拉出最右侧腔体失谐热力图"
            >
              <PanelRightOpen className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
              <span className="vlabel">腔体热力图</span>
            </button>
          )
        )}
      </div>

      {/* Δf & ΔM Diagnostic Bar Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-1.5">
        <div className="rf-panel h-[155px]">
          <div className="rf-ph">
            <b>逐腔失谐 Δf (MHz)</b>
          </div>
          <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
            <EChartBox option={detuningBarOption} className="h-full w-full" />
          </div>
        </div>
        {result.coupling_errors.length > 0 && (
          <div className="rf-panel h-[155px]">
            <div className="rf-ph">
              <b>耦合系数相对误差 ΔM (%)</b>
            </div>
            <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
              <EChartBox option={couplingBarOption} className="h-full w-full" />
            </div>
          </div>
        )}
      </div>

      {/* Coaxial Physical Coupling Error Hints (Wave 2 tap_h / iris_w / post_spacing deltas) */}
      {isCoaxFamily &&
        result.coupling_errors.some((ce) => Boolean(ce.tuning_hint)) && (
          <div className="rf-panel">
            <div className="rf-ph">
              <b>耦合误差物理修寸建议 (窗口 / 抽头 / 杆距)</b>
              <div className="flex-1" />
              <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
                基于当前 3D 几何一阶灵敏度估算
              </span>
            </div>
            <div className="p-2 grid grid-cols-1 md:grid-cols-2 gap-1.5 text-[10.5px]">
              {result.coupling_errors
                .filter((ce) => Boolean(ce.tuning_hint))
                .map((ce) => {
                  const inTol =
                    ce.error_pct != null ? Math.abs(ce.error_pct) <= 3 : Math.abs(ce.delta_value) <= 0.01
                  return (
                    <div
                      key={`ce-hint-${ce.row}-${ce.col}`}
                      className="flex items-center justify-between gap-2 px-2 py-1 rounded"
                      style={{
                        background: 'var(--s0)',
                        border: `1px solid ${inTol ? 'var(--ok-l)' : 'var(--ln)'}`,
                      }}
                    >
                      <span className="rf-mono font-semibold shrink-0" style={{ color: 'var(--t0)' }}>
                        {ce.label}
                        {ce.physical_param ? (
                          <small className="ml-1 font-normal" style={{ color: 'var(--t3)' }}>
                            ({ce.physical_param})
                          </small>
                        ) : null}
                      </span>
                      <span
                        className="truncate"
                        style={{ color: inTol ? 'var(--ok)' : 'var(--ac-tx)' }}
                      >
                        {ce.tuning_hint}
                      </span>
                      <span className="rf-mono text-[10px] shrink-0" style={{ color: 'var(--t2)' }}>
                        {ce.error_pct != null
                          ? `${ce.error_pct >= 0 ? '+' : ''}${ce.error_pct.toFixed(1)}%`
                          : `${ce.delta_value >= 0 ? '+' : ''}${ce.delta_value.toFixed(3)}`}
                      </span>
                    </div>
                  )
                })}
            </div>
          </div>
        )}
    </>
  )
}
