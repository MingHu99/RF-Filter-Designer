import { memo, useRef, useState } from 'react'
import { PanelRightClose } from 'lucide-react'
import { useFilterStore } from '../store/useFilterStore'
import { MatrixTuner } from './MatrixTuner'
import { SmithChart } from './SmithChart'
import { TopologyView } from './TopologyView'
import { SplitResizer, useResizablePane } from './ui/SplitResizer'

type RightTab = 'mtx_topo' | 'smith'

const RIGHT_TABS: { id: RightTab; label: string }[] = [
  { id: 'mtx_topo', label: '拓扑 & 耦合矩阵' },
  { id: 'smith', label: 'Smith 圆图' },
]

/**
 * Isolated subscriber so 60fps WS response frames NEVER re-render TopologyView or MatrixTuner
 * when the user is on the default `mtx_topo` tab.
 */
const SmithChartTabPane = memo(function SmithChartTabPane() {
  const response = useFilterStore((s) => s.response)
  return (
    <div className="flex-1 min-h-0 p-2 flex flex-col overflow-hidden">
      {response ? (
        <SmithChart response={response} />
      ) : (
        <div
          className="flex-1 flex items-center justify-center text-xs"
          style={{ color: 'var(--t3)' }}
        >
          请先运行综合生成 S11 轨迹
        </div>
      )}
    </div>
  )
})

export interface Stage1RightInspectorProps {
  onCollapseRight?: () => void
}

export const Stage1RightInspector = memo(function Stage1RightInspector({
  onCollapseRight,
}: Stage1RightInspectorProps) {
  const bodyRef = useRef<HTMLDivElement>(null)
  const [tab, setTab] = useState<RightTab>('mtx_topo')
  const [topoHeight, adjustTopoHeight, resetTopoHeight] = useResizablePane(
    'stage1_topo_h',
    210,
    130,
    420,
    {
      containerRef: bodyRef,
      axis: 'height',
      minSiblingPx: 230,
      otherPanePx: 6,
    },
  )

  return (
    <div className="rf-panel w-full h-full">
      {/* V7 2-Tab Unified Inspector Header: (Topology + Matrix stack) | Smith + Collapse Right */}
      <div className="rf-ph gap-1 px-1.5">
        <div className="flex items-stretch h-full min-w-0">
          {RIGHT_TABS.map((t) => {
            const active = tab === t.id
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`rf-tab h-[27px] ${active ? 'on' : ''}`}
              >
                {t.label}
              </button>
            )
          })}
        </div>
        <div className="flex-1" />
        {tab === 'mtx_topo' && (
          <span
            className="rf-tag cy shrink-0"
            title="右侧矩阵拓扑下拉仅做 Givens 正交相似消元，严格保持 S11/S21 响应不变；重新综合请使用左侧设计指标栏"
          >
            相似变换
          </span>
        )}
        {onCollapseRight && (
          <button
            type="button"
            onClick={onCollapseRight}
            className="rf-btn sm icon ghost shrink-0"
            title="收起右侧拓扑与耦合矩阵栏（收起后可随时从右边缘拉出）"
            aria-label="收起右侧栏"
          >
            <PanelRightClose className="w-3.5 h-3.5" />
          </button>
        )}
      </div>

      {/* Tab Body */}
      <div
        ref={bodyRef}
        className="flex-1 min-h-0 flex flex-col overflow-hidden"
        style={{ background: 'var(--s0)' }}
      >
        {tab === 'mtx_topo' && (
          <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
            <div
              className="shrink-0 flex flex-col overflow-hidden"
              style={{ height: `${topoHeight}px` }}
            >
              <TopologyView />
            </div>
            <SplitResizer
              direction="vertical"
              onResize={adjustTopoHeight}
              onReset={resetTopoHeight}
              title="拖拽调整拓扑图与耦合矩阵上下比例（矩阵区保底 230px · 双击重置）"
            />
            <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
              <MatrixTuner />
            </div>
          </div>
        )}

        {tab === 'smith' && <SmithChartTabPane />}
      </div>
    </div>
  )
})
