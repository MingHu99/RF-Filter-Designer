import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { HardDrive, RefreshCw, ShieldCheck, Trash2 } from 'lucide-react'
import { getJsonEnvelope, postJsonEnvelope } from '../../lib/apiClient'
import { useFilterStore } from '../../store/useFilterStore'

interface StorageSummary {
  total_size_mb?: number
  reclaimable_mesh_mb?: number
  job_count?: number
  full_project_count?: number
  geom_only_count?: number
  var_pull_count?: number
  asm_session_count?: number
  locked_jobs?: string[]
  // Legacy fallback fields
  total_mb?: number
  total_bytes?: number
  mesh_mb?: number
  mesh_bytes?: number
  active_count?: number
  protected_count?: number
}

/**
 * ContextBar Lease-Safe HFSS Storage GC Pill + Portal Popover (V6).
 * Portals to document.body so 30px .rf-ctx overflow-y:hidden never clips the menu,
 * and matches GET /api/v1/em/hfss/storage & POST /api/v1/em/hfss/storage/prune strictly.
 */
export function HfssStoragePopover() {
  const notify = useFilterStore((s) => s.notify)
  const [open, setOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [pruning, setPruning] = useState(false)
  const [summary, setSummary] = useState<StorageSummary | null>(null)
  const [pos, setPos] = useState<{ top: number; left: number }>({ top: 72, left: 16 })
  const btnRef = useRef<HTMLButtonElement>(null)
  const popRef = useRef<HTMLDivElement>(null)
  const mountedRef = useRef(true)
  const fetchAbortRef = useRef<AbortController | null>(null)
  const pruneAbortRef = useRef<AbortController | null>(null)

  const updatePopoverPos = useCallback(() => {
    const btn = btnRef.current
    if (!btn) return
    const rect = btn.getBoundingClientRect()
    const popW = 296
    const popH = popRef.current?.offsetHeight || 276
    const left = Math.max(8, Math.min(window.innerWidth - popW - 8, rect.left))
    const belowTop = rect.bottom + 6
    const top =
      belowTop + popH > window.innerHeight - 8
        ? Math.max(8, Math.min(window.innerHeight - popH - 8, rect.top - popH - 6))
        : Math.max(8, belowTop)
    setPos({ top, left })
  }, [])

  const fetchSummary = useCallback(async () => {
    fetchAbortRef.current?.abort()
    const ctrl = new AbortController()
    fetchAbortRef.current = ctrl
    setLoading(true)
    try {
      const { data } = await getJsonEnvelope<StorageSummary>('/api/v1/em/hfss/storage', {
        signal: ctrl.signal,
        timeoutMs: 15_000,
      })
      if (!ctrl.signal.aborted && mountedRef.current && data) {
        setSummary(data)
      }
    } catch {
      // Backend offline or aborted — silently keep last known summary
    } finally {
      if (fetchAbortRef.current === ctrl) fetchAbortRef.current = null
      if (mountedRef.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    mountedRef.current = true
    void fetchSummary()
    return () => {
      mountedRef.current = false
      fetchAbortRef.current?.abort()
      pruneAbortRef.current?.abort()
    }
  }, [fetchSummary])

  useEffect(() => {
    if (!open) return
    updatePopoverPos()
    const rafId = window.requestAnimationFrame(() => updatePopoverPos())
    void fetchSummary()
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node
      if (btnRef.current?.contains(target) || popRef.current?.contains(target)) return
      setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        setOpen(false)
      }
    }
    const onReposition = () => updatePopoverPos()
    window.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey, true)
    window.addEventListener('resize', onReposition)
    window.addEventListener('scroll', onReposition, true)
    return () => {
      window.cancelAnimationFrame(rafId)
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey, true)
      window.removeEventListener('resize', onReposition)
      window.removeEventListener('scroll', onReposition, true)
    }
  }, [open, fetchSummary, updatePopoverPos])

  const runPrune = async (mode: 'mesh_only' | 'policy') => {
    if (pruning) return
    pruneAbortRef.current?.abort()
    const ctrl = new AbortController()
    pruneAbortRef.current = ctrl
    setPruning(true)
    try {
      const body = {
        mode,
        keep_full_projects: 3,
        keep_geom_only_projects: 2,
        keep_var_jobs: 5,
        keep_asm_sessions: 5,
      }
      const { data } = await postJsonEnvelope<{
        freed_mb?: number
        freed_bytes?: number
        skipped_locked?: string[]
      }>('/api/v1/em/hfss/storage/prune', body, {
        signal: ctrl.signal,
        fallbackError: 'HFSS 缓存清理未完成',
        timeoutMs: 30_000,
      })
      if (ctrl.signal.aborted || !mountedRef.current) return
      const rawFreed = Number(data?.freed_mb ?? (data?.freed_bytes ?? 0) / (1024 * 1024))
      const freedMb = Number.isFinite(rawFreed) ? rawFreed : 0
      const skipped = Array.isArray(data?.skipped_locked) ? data.skipped_locked.length : 0
      notify(
        'success',
        mode === 'mesh_only'
          ? `旧网格缓存剥离完成，释放 ${freedMb.toFixed(1)} MB`
          : `分层缓存清理完成，释放 ${freedMb.toFixed(1)} MB`,
        skipped > 0
          ? `已自动跳过 ${skipped} 个活跃租约工程，.s2p 仿真结果已完整保留`
          : '活跃租约锁工程与 .s2p 仿真结果已受保护保留',
      )
      await fetchSummary()
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (mountedRef.current) {
        notify('error', 'HFSS 缓存清理失败', e instanceof Error ? e.message : String(e))
      }
    } finally {
      if (pruneAbortRef.current === ctrl) pruneAbortRef.current = null
      if (mountedRef.current) setPruning(false)
    }
  }

  const rawTotalMb =
    summary?.total_size_mb ??
    summary?.total_mb ??
    (typeof summary?.total_bytes === 'number' ? summary.total_bytes / (1024 * 1024) : null)
  const totalMb = typeof rawTotalMb === 'number' && Number.isFinite(rawTotalMb) ? rawTotalMb : null
  const rawMeshMb =
    summary?.reclaimable_mesh_mb ??
    summary?.mesh_mb ??
    (typeof summary?.mesh_bytes === 'number' ? summary.mesh_bytes / (1024 * 1024) : null)
  const meshMb = typeof rawMeshMb === 'number' && Number.isFinite(rawMeshMb) ? rawMeshMb : null
  const jobCount =
    typeof summary?.job_count === 'number' && Number.isFinite(summary.job_count)
      ? summary.job_count
      : 0
  const rawActiveCount =
    summary?.locked_jobs?.length ?? summary?.active_count ?? summary?.protected_count ?? 0
  const activeCount = Number.isFinite(rawActiveCount) ? rawActiveCount : 0
  const isHeavy = (totalMb ?? 0) > 1200

  return (
    <div className="relative">
      <button
        ref={btnRef}
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={`rf-pill ${isHeavy ? 'warn' : ''}`}
        title="HFSS 租约安全分层缓存治理 (Lease-Safe GC)"
      >
        <HardDrive className="w-3 h-3" style={{ color: isHeavy ? 'var(--wa)' : 'var(--ac)' }} />
        <span className="rf-mono">
          缓存 {jobCount}
          {totalMb !== null
            ? ` · ${totalMb >= 1024 ? `${(totalMb / 1024).toFixed(1)}GB` : `${totalMb.toFixed(0)}MB`}`
            : ''}
        </span>
      </button>

      {open &&
        createPortal(
          <div
            ref={popRef}
            role="dialog"
            aria-label="HFSS 租约安全缓存治理"
            className="rf-glass-pop fixed w-[296px] rounded-lg shadow-2xl p-3 z-[60] text-xs space-y-2.5"
            style={{
              top: `${pos.top}px`,
              left: `${pos.left}px`,
              background: 'var(--s3)',
              border: '1px solid var(--ln3)',
            }}
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
                <HardDrive className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
                <span>HFSS 租约安全缓存治理</span>
              </div>
              <button
                type="button"
                onClick={() => void fetchSummary()}
                disabled={loading}
                className="rf-btn icon ghost"
                title="刷新占用统计"
              >
                <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
              </button>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              <div className="rf-kc">
                <span>总占用</span>
                <b>{totalMb !== null ? `${totalMb.toFixed(0)}` : '--'}</b>
                <small>MB</small>
              </div>
              <div className="rf-kc">
                <span>可释放网格</span>
                <b style={{ color: (meshMb ?? 0) > 500 ? 'var(--wa)' : 'var(--t0)' }}>
                  {meshMb !== null ? `${meshMb.toFixed(0)}` : '--'}
                </b>
                <small>MB</small>
              </div>
              <div className="rf-kc">
                <span>受保护租约</span>
                <b style={{ color: 'var(--ok)' }}>{activeCount}</b>
                <small>活跃</small>
              </div>
            </div>

            {summary && (
              <div className="text-[10px] rf-mono" style={{ color: 'var(--t3)' }}>
                带网格 {summary.full_project_count ?? 0} · 归档 {summary.geom_only_count ?? 0} · ASM{' '}
                {summary.asm_session_count ?? 0} · 活调 {summary.var_pull_count ?? 0}
              </div>
            )}

            <div
              className="flex items-start gap-1.5 rounded px-2 py-1.5 text-[10.5px]"
              style={{ background: 'var(--ok-s)', border: '1px solid var(--ok-l)', color: 'var(--ok-tx)' }}
            >
              <ShieldCheck className="w-3.5 h-3.5 shrink-0 mt-0.5" style={{ color: 'var(--ok)' }} />
              <span>
                严格校验 `.aedt.lock` 与进程 PID 租约，绝不触碰前台打开或正在求解的 HFSS 工程，且保留 `.s2p` 曲线。
              </span>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={pruning}
                onClick={() => void runPrune('mesh_only')}
                className="rf-btn sm acc justify-center"
                title="仅剥离非活跃旧工程的 .aedtresults 大体积网格缓存，完整保留 .aedt 与 .s2p"
              >
                <Trash2 className="w-3 h-3" />
                {pruning ? '清理中...' : '仅剥离旧网格'}
              </button>
              <button
                type="button"
                disabled={pruning}
                onClick={() => void runPrune('policy')}
                className="rf-btn sm justify-center"
                title="按分层策略留存：3 完整工程 + 2 归档工程 + 5 活调 + 5 ASM（自动跳过活跃锁）"
              >
                <Trash2 className="w-3 h-3" />
                按策略清理
              </button>
            </div>
          </div>,
          document.body,
        )}
    </div>
  )
}
