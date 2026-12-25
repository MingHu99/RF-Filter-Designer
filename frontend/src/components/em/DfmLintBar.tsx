import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, Info, Wrench, X } from 'lucide-react'

export interface DfmLintItem {
  id: string
  level: 'warn' | 'info'
  text: string
  fixLabel?: string
  onFix?: () => void
}

export interface DfmLintBarProps {
  items: DfmLintItem[]
}

/**
 * Single-line docked DFM engineering lint bar (V5.1 + P1-16):
 * Replaces stacked warning banners with a compact bottom instrument strip + 1-click auto-fix pills,
 * plus an expandable portal drawer ("展开全部 N 项") when >1 item exists so every lint item stays reachable.
 */
export function DfmLintBar({ items }: DfmLintBarProps) {
  const [expanded, setExpanded] = useState(false)
  const [drawerPos, setDrawerPos] = useState<{ bottom: number; right: number; maxWidth: number } | null>(null)
  const barRef = useRef<HTMLDivElement | null>(null)
  const drawerRef = useRef<HTMLDivElement | null>(null)

  const warnCount = items.filter((it) => it.level === 'warn').length
  const infoCount = items.filter((it) => it.level === 'info').length

  useEffect(() => {
    if (items.length <= 1 && expanded) {
      setExpanded(false)
    }
  }, [items.length, expanded])

  useEffect(() => {
    if (!expanded) return
    const updatePos = () => {
      const rect = barRef.current?.getBoundingClientRect()
      if (!rect) return
      setDrawerPos({
        bottom: Math.max(8, window.innerHeight - rect.top + 6),
        right: Math.max(8, window.innerWidth - rect.right),
        maxWidth: Math.min(620, window.innerWidth - 16),
      })
    }
    updatePos()
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node
      if (barRef.current?.contains(target) || drawerRef.current?.contains(target)) return
      setExpanded(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        setExpanded(false)
      }
    }
    window.addEventListener('resize', updatePos)
    window.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey, true)
    return () => {
      window.removeEventListener('resize', updatePos)
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey, true)
    }
  }, [expanded])

  return (
    <div ref={barRef} className="rf-dfm">
      <div className="flex items-center gap-1.5 shrink-0">
        {warnCount > 0 ? (
          <>
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--wa)' }} />
            <span className="font-semibold text-[11px]" style={{ color: 'var(--wa-tx)' }}>
              DFM 提示 ({warnCount}{infoCount > 0 ? ` · ${infoCount} 建议` : ''})
            </span>
          </>
        ) : infoCount > 0 ? (
          <>
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ok)' }} />
            <span className="font-semibold text-[11px]" style={{ color: 'var(--ok-tx)' }}>
              DFM 通过
            </span>
            <span className="rf-tag cy text-[9.5px]">· {infoCount} 项建议</span>
          </>
        ) : (
          <>
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ok)' }} />
            <span className="font-semibold text-[11px]" style={{ color: 'var(--ok-tx)' }}>
              DFM 通过
            </span>
          </>
        )}
      </div>

      <div className="rf-vsep" />

      {items.length === 0 ? (
        <span className="text-[11px] truncate" style={{ color: 'var(--t2)' }}>
          3 轴 CNC 全高无倒扣窗口、壁厚、端口净空与耦合极性全部满足工程加工规范
        </span>
      ) : (
        <>
          <div className="flex items-center gap-2 overflow-x-auto min-w-0 flex-1 py-0.5">
            {items.map((item) => (
              <div
                key={item.id}
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded shrink-0 text-[10.5px]"
                style={{
                  background: item.level === 'warn' ? 'var(--wa-s)' : 'var(--s3)',
                  border: `1px solid ${item.level === 'warn' ? 'var(--wa-l)' : 'var(--ln2)'}`,
                  color: item.level === 'warn' ? 'var(--wa-tx)' : 'var(--t1)',
                }}
              >
                {item.level === 'info' && (
                  <Info className="w-3 h-3 shrink-0" style={{ color: 'var(--ac)' }} />
                )}
                <span className="whitespace-nowrap">{item.text}</span>
                {item.onFix && item.fixLabel && (
                  <button
                    type="button"
                    onClick={item.onFix}
                    className="inline-flex items-center gap-1 px-1.5 py-0.2 rounded text-[10px] font-medium cursor-pointer transition hover:brightness-110"
                    style={{
                      background: 'var(--ac-s)',
                      border: '1px solid var(--ac-l)',
                      color: 'var(--ac-tx)',
                    }}
                  >
                    <Wrench className="w-2.5 h-2.5" />
                    {item.fixLabel}
                  </button>
                )}
              </div>
            ))}
          </div>
          {items.length > 1 && (
            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              className="rf-btn sm ghost shrink-0"
              title="展开查看全部 DFM 加工检查项与一键修复"
            >
              {expanded ? <ChevronDown className="w-3 h-3" /> : <ChevronUp className="w-3 h-3" />}
              <span>{expanded ? '收起' : `展开全部 ${items.length} 项`}</span>
            </button>
          )}
        </>
      )}

      {expanded &&
        drawerPos &&
        items.length > 1 &&
        createPortal(
          <div
            ref={drawerRef}
            role="dialog"
            aria-label="全部 DFM 加工检查项"
            className="rf-glass-pop fixed z-50 rounded-lg shadow-2xl flex flex-col overflow-hidden text-[11px]"
            style={{
              bottom: `${drawerPos.bottom}px`,
              right: `${drawerPos.right}px`,
              width: `${drawerPos.maxWidth}px`,
              maxHeight: 'min(360px, 55vh)',
              background: 'var(--s2)',
              border: '1px solid var(--ln3)',
              color: 'var(--t0)',
            }}
          >
            <div
              className="px-3 py-1.5 flex items-center justify-between gap-2 border-b shrink-0"
              style={{ background: 'var(--s3)', borderColor: 'var(--ln)' }}
            >
              <span className="font-semibold">
                DFM 加工检查清单（共 {items.length} 项 · {warnCount} 项预警 / {infoCount} 项建议）
              </span>
              <button
                type="button"
                onClick={() => setExpanded(false)}
                className="rf-btn sm ghost icon"
                title="关闭 DFM 详情"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="flex-1 min-h-0 overflow-y-auto p-2 space-y-1.5">
              {items.map((item) => (
                <div
                  key={`pop-${item.id}`}
                  className="rounded px-2.5 py-1.5 flex items-start justify-between gap-2"
                  style={{
                    background: item.level === 'warn' ? 'var(--wa-s)' : 'var(--s1)',
                    border: `1px solid ${item.level === 'warn' ? 'var(--wa-l)' : 'var(--ln)'}`,
                    color: item.level === 'warn' ? 'var(--wa-tx)' : 'var(--t1)',
                  }}
                >
                  <div className="flex items-start gap-1.5 min-w-0">
                    {item.level === 'warn' ? (
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" style={{ color: 'var(--wa)' }} />
                    ) : (
                      <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" style={{ color: 'var(--ac)' }} />
                    )}
                    <span className="leading-snug break-words">{item.text}</span>
                  </div>
                  {item.onFix && item.fixLabel && (
                    <button
                      type="button"
                      onClick={() => {
                        item.onFix?.()
                      }}
                      className="rf-btn sm acc shrink-0"
                    >
                      <Wrench className="w-2.5 h-2.5" />
                      {item.fixLabel}
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>,
          document.body,
        )}
    </div>
  )
}
