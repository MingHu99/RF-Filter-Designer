import { Box, Crosshair, Loader2, X } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import type { Semantic3DTarget } from '../lib/partIdSemantics'
import { sameCell } from '../lib/rfMetrics'
import { useFilterStore } from '../store/useFilterStore'
import type { LocalSensitivityItem } from '../types/filter'

function toSemantic3DTarget(item: LocalSensitivityItem): Semantic3DTarget {
  const t = item.target_3d
  if (t.kind === 'resonator' && typeof t.index === 'number') {
    return { kind: 'resonator', index: t.index }
  }
  if (t.kind === 'coupling' && Array.isArray(t.pair) && t.pair.length === 2) {
    return { kind: 'coupling', pair: [t.pair[0], t.pair[1]] }
  }
  if (t.kind === 'port' && typeof t.index === 'number') {
    return { kind: 'port', index: t.index }
  }
  if (item.row === item.col) return { kind: 'resonator', index: item.row }
  if (item.row === 0) return { kind: 'port', index: 1 }
  return { kind: 'coupling', pair: [Math.min(item.row, item.col), Math.max(item.row, item.col)] }
}

const KIND_BADGE: Record<LocalSensitivityItem['kind'], { text: string; tone: string }> = {
  resonator: { text: '谐振腔', tone: 'var(--ac)' },
  io_coupling: { text: '端口抽头', tone: 'var(--ok)' },
  main_coupling: { text: '主耦合', tone: 'var(--wa)' },
  cross_coupling: { text: '交叉耦合', tone: 'var(--er)' },
}

export function LocalSensitivityStrip() {
  const {
    localSensitivity,
    localSensitivityLoading,
    selectedCell,
    setSelectedCell,
    setHoveredCell,
    setHoveredResonatorIdx,
    setHoveredCouplingPair,
    setHoveredPortIdx,
    focus3DTarget,
    inspectLocalSensitivityAtFreq,
    clearLocalSensitivity,
  } = useFilterStore(
    useShallow((s) => ({
      localSensitivity: s.localSensitivity,
      localSensitivityLoading: s.localSensitivityLoading,
      selectedCell: s.selectedCell,
      setSelectedCell: s.setSelectedCell,
      setHoveredCell: s.setHoveredCell,
      setHoveredResonatorIdx: s.setHoveredResonatorIdx,
      setHoveredCouplingPair: s.setHoveredCouplingPair,
      setHoveredPortIdx: s.setHoveredPortIdx,
      focus3DTarget: s.focus3DTarget,
      inspectLocalSensitivityAtFreq: s.inspectLocalSensitivityAtFreq,
      clearLocalSensitivity: s.clearLocalSensitivity,
    })),
  )

  if (!localSensitivity && !localSensitivityLoading) return null

  const targetParam = localSensitivity?.target_param ?? 's11'
  const topItems = (localSensitivity?.items ?? []).slice(0, 6)

  const handleHoverEnter = (item: LocalSensitivityItem) => {
    setHoveredCell([item.row, item.col])
    const t = toSemantic3DTarget(item)
    if (t.kind === 'resonator') {
      setHoveredResonatorIdx(t.index)
      setHoveredCouplingPair(null)
      setHoveredPortIdx(null)
    } else if (t.kind === 'coupling') {
      setHoveredCouplingPair(t.pair)
      setHoveredResonatorIdx(null)
      setHoveredPortIdx(null)
    } else {
      setHoveredPortIdx(t.index)
      setHoveredResonatorIdx(null)
      setHoveredCouplingPair(null)
    }
  }

  const handleHoverLeave = () => {
    setHoveredCell(null)
    setHoveredResonatorIdx(null)
    setHoveredCouplingPair(null)
    setHoveredPortIdx(null)
  }

  return (
    <div
      className="shrink-0 flex flex-col border-t text-[11px]"
      style={{ background: 'var(--s1)', borderColor: 'var(--ln2)' }}
    >
      {/* Header bar */}
      <div
        className="flex flex-wrap items-center gap-1.5 px-2.5 py-1 border-b"
        style={{ background: 'var(--s2)', borderColor: 'var(--ln)' }}
      >
        <span className="inline-flex items-center gap-1 font-semibold" style={{ color: 'var(--t0)' }}>
          <Crosshair className="w-3.5 h-3.5" style={{ color: 'var(--wa)' }} />
          <span>局部频点灵敏度归因 (∂S/∂M)</span>
        </span>

        {localSensitivityLoading && (
          <span className="inline-flex items-center gap-1 text-[10.5px]" style={{ color: 'var(--ac-tx)' }}>
            <Loader2 className="w-3 h-3 animate-spin" /> 计算中…
          </span>
        )}

        {localSensitivity && (
          <>
            <span className="rf-tag wa rf-mono text-[10px]">
              f* = {localSensitivity.freq_mhz.toFixed(2)} MHz (Ω {localSensitivity.omega_norm >= 0 ? '+' : ''}
              {localSensitivity.omega_norm.toFixed(2)})
            </span>
            <span className="rf-mono text-[10px]" style={{ color: 'var(--t2)' }}>
              S11 {localSensitivity.s11_db.toFixed(2)} dB · S21 {localSensitivity.s21_db.toFixed(2)} dB
            </span>
            <div className="inline-flex items-center gap-0.5 ml-1">
              {(['s11', 's21'] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => void inspectLocalSensitivityAtFreq(localSensitivity.freq_mhz, p)}
                  className={`rf-btn sm rf-mono ${targetParam === p ? 'acc' : 'ghost'}`}
                  title={`按 ∂|${p.toUpperCase()}|/∂M 排序`}
                >
                  ∂{p.toUpperCase()}
                </button>
              ))}
            </div>
          </>
        )}

        <div className="flex-1" />

        <span className="hidden lg:inline text-[10px]" style={{ color: 'var(--t3)' }}>
          悬停高亮拓扑与矩阵 · 点击右侧按钮直达 3D 部件定位
        </span>
        <button
          type="button"
          onClick={clearLocalSensitivity}
          className="rf-btn sm icon ghost"
          title="关闭局部灵敏度归因面板"
          aria-label="关闭局部灵敏度归因面板"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Top sensitive parameters list */}
      {localSensitivity && topItems.length > 0 && (
        <div className="max-h-[168px] overflow-y-auto px-2 py-1.5 space-y-1">
          {topItems.map((item, idx) => {
            const isSel = sameCell(selectedCell, [item.row, item.col])
            const badge = KIND_BADGE[item.kind]
            const stepDb = targetParam === 's11' ? item.step_ds11_db : item.step_ds21_db
            const target3d = toSemantic3DTarget(item)
            return (
              <div
                key={item.param_key}
                onMouseEnter={() => handleHoverEnter(item)}
                onMouseLeave={handleHoverLeave}
                onClick={() => setSelectedCell([item.row, item.col])}
                className="flex flex-wrap items-center gap-2 px-2 py-1 rounded cursor-pointer transition-colors"
                style={{
                  background: isSel ? 'var(--ac-s)' : 'var(--s2)',
                  border: `1px solid ${isSel ? 'var(--ac)' : 'var(--ln)'}`,
                }}
              >
                <span
                  className="rf-mono font-bold text-[10px] w-4 text-center shrink-0"
                  style={{ color: idx === 0 ? 'var(--wa)' : 'var(--t3)' }}
                >
                  #{idx + 1}
                </span>

                <span
                  className="px-1.5 py-0.5 rounded text-[9.5px] font-semibold shrink-0"
                  style={{
                    color: badge.tone,
                    background: 'var(--s3)',
                    border: '1px solid var(--ln2)',
                  }}
                >
                  {badge.text}
                </span>

                <span className="rf-mono font-semibold text-[11px] shrink-0" style={{ color: 'var(--t0)' }}>
                  {item.label}
                </span>

                {/* Relative share progress bar */}
                <div className="flex items-center gap-1.5 w-24 shrink-0" title={`敏感度占比 ${item.share_pct.toFixed(1)}%`}>
                  <div
                    className="flex-1 h-1.5 rounded-full overflow-hidden"
                    style={{ background: 'var(--s0)' }}
                  >
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.max(4, Math.min(100, item.share_pct))}%`,
                        background: idx === 0 ? 'var(--wa)' : 'var(--ac)',
                      }}
                    />
                  </div>
                  <span className="rf-mono text-[10px] w-9 text-right" style={{ color: 'var(--t2)' }}>
                    {item.share_pct.toFixed(0)}%
                  </span>
                </div>

                <span
                  className="rf-mono text-[10px] shrink-0"
                  style={{ color: stepDb < 0 ? 'var(--ok)' : 'var(--wa)' }}
                  title={`微扰 ${item.step_desc} 引起 ${targetParam.toUpperCase()} 变化 ${stepDb >= 0 ? '+' : ''}${stepDb.toFixed(2)} dB`}
                >
                  {item.step_desc}: {stepDb >= 0 ? '+' : ''}
                  {stepDb.toFixed(2)} dB
                </span>

                <span className="text-[10.5px] truncate flex-1 min-w-[140px]" style={{ color: 'var(--t2)' }}>
                  {item.tuning_hint}
                </span>

                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    focus3DTarget(target3d, { jumpToEm: true })
                  }}
                  className="rf-btn sm acc shrink-0"
                  title={`跳转到阶段 ② 3D 结构并在视口中联动高亮定位「${item.label}」`}
                >
                  <Box className="w-3 h-3" /> 定位 3D
                </button>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
