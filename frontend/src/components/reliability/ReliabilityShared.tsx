import type { ReactNode } from 'react'
import { AlertTriangle, History } from 'lucide-react'
import type { FilterWorkbenchState } from '../../store/filterStore/types'
import type { TaskSummary } from '../../types/filter'

export interface ReliabilityMatrixlessBannerProps {
  title: string
  onSwitchToSpurious: () => void
}

/** Shared warning banner shown when a matrix-less planar LPF pauses matrix-based analyses. */
export function ReliabilityMatrixlessBanner({
  title,
  onSwitchToSpurious,
}: ReliabilityMatrixlessBannerProps) {
  return (
    <div className="rf-banner warn flex-wrap justify-between gap-2 shrink-0">
      <span className="inline-flex items-center gap-1.5">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
        当前为无耦合矩阵平面低通 (LPF) 拓扑，基于带通耦合矩阵的「{title}」已暂停（避免误用旧带通矩阵）。请使用下方「PCB / SIW 专属可靠性套件」或切换至「宽带寄生」视图。
      </span>
      <button
        type="button"
        onClick={onSwitchToSpurious}
        className="rf-btn sm pri shrink-0"
      >
        切换至宽带寄生视图
      </button>
    </div>
  )
}

export interface ReliabilityResultPanelProps {
  title: string
  hasActiveResult: boolean
  recentTasks: TaskSummary[]
  restoreTask: FilterWorkbenchState['restoreTask']
  children: ReactNode
}

/** Shared right-stage full-height chart panel + cached task history strip. */
export function ReliabilityResultPanel({
  title,
  hasActiveResult,
  recentTasks,
  restoreTask,
  children,
}: ReliabilityResultPanelProps) {
  return (
    <>
      {/* Full-Height L0 Chart Panel */}
      <div className="rf-panel flex-1 min-h-[220px]">
        <div className="rf-ph">
          <b>{title}</b>
          <div className="flex-1" />
          {hasActiveResult && <span className="rf-tag em">✓ 已运行</span>}
        </div>
        <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
          {children}
        </div>
      </div>

      {/* Cached Task History Strip */}
      {recentTasks.length > 0 && (
        <div
          className="shrink-0 min-w-0 max-w-full px-2 py-1 rounded flex items-center gap-2 text-[10px]"
          style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
        >
          <span
            className="inline-flex items-center gap-1 shrink-0 whitespace-nowrap"
            style={{ color: 'var(--t3)' }}
          >
            <History className="w-3 h-3" /> 历史分析记录:
          </span>
          <div className="flex-1 min-w-0 flex items-center gap-1.5 overflow-x-auto">
            {recentTasks.slice(0, 6).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => void restoreTask(t.id)}
                className="rf-btn sm ghost rf-mono shrink-0 max-w-[150px]"
                title={`点击恢复该次历史分析结果 (${t.id})`}
              >
                <span className="truncate">{t.id}</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </>
  )
}
