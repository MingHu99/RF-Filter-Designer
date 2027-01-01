import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, BookOpen, ChevronDown, Grid3x3, Loader2, Minus, Pin, PinOff, Plus, RotateCcw, Sparkles } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope } from '../lib/apiClient'
import { isMatrixModified, sameCell } from '../lib/rfMetrics'
import { useFilterStore, validateSynthSpecPreflight } from '../store/useFilterStore'
import type { FilterSpec, TopologyKind } from '../types/filter'
import { NumericInput } from './NumericInput'

interface TopologyLibraryEntry {
  id: string
  family: TopologyKind
  realized_topology: string
  order: number
  return_loss_db: number
  transmission_zeros: Array<{ real: number; imag: number }>
  graph_hash: string
}

const QUICK_TOPOS: { id: TopologyKind; label: string }[] = [
  { id: 'folded', label: 'Folded' },
  { id: 'cq', label: 'CQ' },
  { id: 'ct', label: 'CT' },
  { id: 'inline', label: 'Inline' },
  { id: 'box', label: 'Box' },
  { id: 'extended_box', label: 'Ext. Box' },
  { id: 'cul_de_sac', label: 'Cul-de-Sac' },
]

const KEYBOARD_SLIDER_KEYS = new Set([
  'ArrowLeft',
  'ArrowRight',
  'ArrowUp',
  'ArrowDown',
  'Home',
  'End',
  'PageUp',
  'PageDown',
])

function getCellKindLabel(rIdx: number, cIdx: number, n: number): string {
  const isPortR = rIdx === 0 || rIdx === n + 1
  const isPortC = cIdx === 0 || cIdx === n + 1
  if (rIdx === cIdx) {
    if (rIdx === 0) return '源端自电纳'
    if (rIdx === n + 1) return '负载自电纳'
    return '自耦合 (失谐)'
  }
  if (isPortR && isPortC) {
    return '源-负载直耦 (S-L)'
  }
  if (isPortR || isPortC) {
    const isMainIo =
      (rIdx === 0 && cIdx === 1) ||
      (rIdx === 1 && cIdx === 0) ||
      (rIdx === n && cIdx === n + 1) ||
      (rIdx === n + 1 && cIdx === n)
    return isMainIo ? 'I/O 外部耦合' : 'I/O 交叉耦合'
  }
  return Math.abs(rIdx - cIdx) === 1 ? '主耦合' : '交叉耦合'
}

function formatPhysicalNote(
  rIdx: number,
  cIdx: number,
  currentVal: number,
  n: number,
  spec: FilterSpec,
): string {
  const fbw = spec.bandwidth_mhz / Math.max(spec.center_freq_mhz, 1)
  const isPortR = rIdx === 0 || rIdx === n + 1
  const isPortC = cIdx === 0 || cIdx === n + 1

  // Port self-susceptance M[S,S] or M[L,L]
  if (rIdx === cIdx && isPortR) {
    const portName = rIdx === 0 ? 'S' : 'L'
    return `端口自电纳 jB_${portName} = ${currentVal >= 0 ? '+' : ''}${currentVal.toFixed(4)}（理想端接通常为 0）`
  }
  // Source-Load direct bypass coupling M[S,L] / M[L,S]
  if (isPortR && isPortC) {
    return `源-负载直通耦合 M[S,L] = ${currentVal.toFixed(4)}（用于生成第 N 个传输零点，非外部 Qe）`
  }
  if (spec.filter_type === 'lowpass') {
    if (rIdx === cIdx && rIdx >= 1 && rIdx <= n) {
      return `LP 自耦合 M[${rIdx},${rIdx}] = ${currentVal.toFixed(4)}`
    }
    if (isPortR || isPortC) {
      return `R = m² = ${(currentVal * currentVal).toFixed(4)}`
    }
    return `LP 耦合 M[${rIdx},${cIdx}]`
  }
  if (rIdx === cIdx && rIdx >= 1 && rIdx <= n) {
    const dfMhz = -0.5 * currentVal * spec.bandwidth_mhz
    return `f_${rIdx} = ${(spec.center_freq_mhz + dfMhz).toFixed(2)} MHz (Δf ${dfMhz >= 0 ? '+' : ''}${dfMhz.toFixed(2)})`
  }
  if (isPortR || isPortC) {
    const qe =
      Math.abs(currentVal) > 1e-6 && fbw > 0 ? 1.0 / (fbw * currentVal * currentVal) : Infinity
    return `External Qe = ${Number.isFinite(qe) ? qe.toFixed(2) : '∞'}`
  }
  const kVal = currentVal * fbw
  const kBwMhz = currentVal * spec.bandwidth_mhz
  return `k = ${kVal.toFixed(5)} · BW = ${kBwMhz.toFixed(2)} MHz`
}

export function MatrixTuner() {
  const {
    goldenResult,
    activeMatrix,
    spec,
    isSynthesizing,
    selectedCell,
    hoveredCell,
    pinnedCells,
    topologyMismatch,
    setSelectedCell,
    setHoveredCell,
    togglePinCell,
    updateMatrixCell,
    commitHistorySnapshot,
    resetToGolden,
    transformActiveTopology,
    synthesizeCustomTopology,
    setSpec,
    synthesize,
  } = useFilterStore(
    useShallow((s) => ({
      goldenResult: s.goldenResult,
      activeMatrix: s.activeMatrix,
      spec: s.spec,
      isSynthesizing: s.isSynthesizing,
      selectedCell: s.selectedCell,
      hoveredCell: s.hoveredCell,
      pinnedCells: s.pinnedCells,
      topologyMismatch: s.topologyMismatch,
      setSelectedCell: s.setSelectedCell,
      setHoveredCell: s.setHoveredCell,
      togglePinCell: s.togglePinCell,
      updateMatrixCell: s.updateMatrixCell,
      commitHistorySnapshot: s.commitHistorySnapshot,
      resetToGolden: s.resetToGolden,
      transformActiveTopology: s.transformActiveTopology,
      synthesizeCustomTopology: s.synthesizeCustomTopology,
      setSpec: s.setSpec,
      synthesize: s.synthesize,
    })),
  )

  const [pendingTopoConfirm, setPendingTopoConfirm] = useState<TopologyKind | null>(null)
  const [openTopoTransform, setOpenTopoTransform] = useState(false)
  const [openCustomMask, setOpenCustomMask] = useState(false)
  const [customMask, setCustomMask] = useState<boolean[][] | null>(null)
  const [libEntries, setLibEntries] = useState<TopologyLibraryEntry[] | null>(null)
  const [libLoading, setLibLoading] = useState(false)
  const [libErr, setLibErr] = useState<string | null>(null)
  const libAttemptedRef = useRef(false)
  const libAbortRef = useRef<AbortController | null>(null)
  const dragCleanupRef = useRef<(() => void) | null>(null)

  const initMaskFromMatrix = useCallback((mat: number[][] | null) => {
    if (!mat || mat.length < 3) return null
    return mat.map((row, r) =>
      row.map((v, c) => (r === c ? r >= 1 && r <= mat.length - 2 : Math.abs(v) > 1e-4)),
    )
  }, [])

  const loadTopologyLibrary = useCallback(() => {
    libAbortRef.current?.abort()
    const ctrl = new AbortController()
    libAbortRef.current = ctrl
    libAttemptedRef.current = true
    setLibLoading(true)
    setLibErr(null)
    void getJsonEnvelope<{ entries?: TopologyLibraryEntry[] }>('/api/v1/topology/library', {
      signal: ctrl.signal,
      timeoutMs: 15_000,
    })
      .then(({ data }) => {
        if (ctrl.signal.aborted) return
        if (Array.isArray(data?.entries)) {
          setLibEntries(data.entries)
        } else {
          setLibEntries([])
        }
      })
      .catch((e) => {
        if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
        setLibErr(e instanceof Error ? e.message : '加载拓扑库失败')
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLibLoading(false)
      })
  }, [])

  useEffect(() => {
    if (!openCustomMask) return
    setCustomMask((prev) =>
      prev && activeMatrix && prev.length === activeMatrix.length
        ? prev
        : initMaskFromMatrix(activeMatrix),
    )
    if (!libAttemptedRef.current && libEntries === null) {
      loadTopologyLibrary()
    }
  }, [openCustomMask, activeMatrix, initMaskFromMatrix, libEntries, loadTopologyLibrary])

  useEffect(() => () => libAbortRef.current?.abort(), [])

  const clearPendingDragListeners = useCallback(() => {
    if (dragCleanupRef.current) {
      dragCleanupRef.current()
      dragCleanupRef.current = null
    }
  }, [])

  useEffect(() => clearPendingDragListeners, [clearPendingDragListeners])

  const handleSliderPointerDown = useCallback(() => {
    clearPendingDragListeners()
    let settled = false
    const finalize = () => {
      if (settled) return
      settled = true
      clearPendingDragListeners()
      commitHistorySnapshot()
    }
    window.addEventListener('pointerup', finalize, { once: true })
    window.addEventListener('pointercancel', finalize, { once: true })
    dragCleanupRef.current = () => {
      window.removeEventListener('pointerup', finalize)
      window.removeEventListener('pointercancel', finalize)
    }
  }, [clearPendingDragListeners, commitHistorySnapshot])

  const matrixDirty = useMemo(
    () => isMatrixModified(activeMatrix, goldenResult?.matrix ?? null),
    [activeMatrix, goldenResult],
  )

  if (!goldenResult || !activeMatrix) {
    return (
      <div className="w-full flex-1 flex items-center justify-center p-4 text-xs" style={{ color: 'var(--t3)' }}>
        等待综合生成耦合矩阵...
      </div>
    )
  }

  const labels = goldenResult.node_labels
  const n = goldenResult.order
  const dim = activeMatrix.length

  const [selR, selC] = selectedCell ?? [1, Math.min(2, n)]
  const validSel = selR < dim && selC < dim
  const rIdx = validSel ? selR : 1
  const cIdx = validSel ? selC : Math.min(2, n)

  const validPinned = pinnedCells.filter(([pr, pc]) => pr < dim && pc < dim)
  const sliderCells: [number, number][] = [[rIdx, cIdx]]
  for (const pc of validPinned) {
    if (!sliderCells.some((existing) => sameCell(existing, pc))) {
      sliderCells.push(pc)
    }
  }

  const handleTopoClick = (target: TopologyKind) => {
    if (isSynthesizing) return
    const violation = validateSynthSpecPreflight({
      ...spec,
      order: n,
      topology: target,
    })
    if (violation) return
    if (matrixDirty && target !== goldenResult.topology) {
      setPendingTopoConfirm(target)
      return
    }
    setPendingTopoConfirm(null)
    void transformActiveTopology(target)
  }

  return (
    <div className="w-full flex-1 min-h-0 flex flex-col overflow-hidden" style={{ background: 'var(--s2)' }}>
      {/* V4 Top Section: Compact Centered Heatmap Matrix (S1-02) */}
      <div className="flex-1 min-h-0 overflow-auto p-2.5 flex flex-col gap-2">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-semibold" style={{ color: 'var(--t1)' }}>
            耦合矩阵 M ({n + 2}×{n + 2})
          </span>
          <div className="flex items-center gap-2">
            {matrixDirty && (
              <span className="rf-tag cy">已微调</span>
            )}
            <button
              type="button"
              disabled={!matrixDirty}
              onClick={resetToGolden}
              className="rf-btn sm ghost"
              title="还原到当前拓扑的黄金矩阵"
            >
              <RotateCcw className="w-3 h-3" /> 还原
            </button>
          </div>
        </div>

        <div
          className="overflow-x-auto py-1"
          onMouseLeave={() => setHoveredCell(null)}
        >
          <table className="mx-auto border-separate border-spacing-[2px] rf-mono text-[10px]">
            <thead>
              <tr>
                <th className="w-5 font-medium" style={{ color: 'var(--t3)' }} />
                {labels.map((lb, ci) => {
                  const colHi = hoveredCell !== null && (hoveredCell[0] === ci || hoveredCell[1] === ci)
                  return (
                    <th
                      key={lb}
                      className="w-[36px] font-medium pb-0.5 text-center"
                      style={{ color: colHi ? 'var(--ac)' : 'var(--t3)' }}
                    >
                      {lb}
                    </th>
                  )
                })}
              </tr>
            </thead>
            <tbody>
              {activeMatrix.map((row, ri) => {
                const rowHi = hoveredCell !== null && (hoveredCell[0] === ri || hoveredCell[1] === ri)
                return (
                  <tr key={ri}>
                    <th
                      className="font-medium pr-1 text-center"
                      style={{ color: rowHi ? 'var(--ac)' : 'var(--t3)' }}
                    >
                      {labels[ri]}
                    </th>
                    {row.map((val, ci) => {
                      const absV = Math.abs(val)
                      const gVal = goldenResult.matrix[ri]?.[ci] ?? 0
                      const edited = Math.abs(val - gVal) > 1e-5
                      const isSel = sameCell([rIdx, cIdx], [ri, ci])
                      const isHov = sameCell(hoveredCell, [ri, ci])
                      const alpha = Math.min(1, absV / 1.1)
                      const isNeg = val < -1e-6
                      const bg =
                        absV < 1e-6
                          ? 'transparent'
                          : val > 0
                            ? `rgba(56, 189, 248, ${(0.08 + alpha * 0.42).toFixed(2)})`
                            : `rgba(244, 63, 94, ${(0.1 + alpha * 0.36).toFixed(2)})`

                      return (
                        <td
                          key={ci}
                          onClick={() => setSelectedCell([ri, ci])}
                          onMouseEnter={() => setHoveredCell([ri, ci])}
                          style={{
                            backgroundColor: isSel ? (isNeg ? 'var(--er-s)' : 'var(--ac-m)') : bg,
                            color: isSel
                              ? isNeg
                                ? 'var(--er-tx)'
                                : 'var(--t0)'
                              : absV < 1e-6
                                ? 'var(--t4)'
                                : isNeg
                                  ? 'var(--er-tx)'
                                  : 'var(--t1)',
                            fontWeight: isSel ? 700 : undefined,
                            outline: isSel
                              ? isNeg
                                ? '2px solid var(--er)'
                                : '2px solid var(--ac)'
                              : isHov
                                ? '1px solid var(--ln3)'
                                : undefined,
                          }}
                          className="relative w-[36px] h-[23px] text-center rounded-[3px] cursor-pointer select-none"
                        >
                          {absV < 1e-5 ? '·' : val.toFixed(3)}
                          {edited && (
                            <span
                              className="absolute top-[2px] right-[2px] w-1 h-1 rounded-full"
                              style={{ background: 'var(--ac)' }}
                            />
                          )}
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <div className="text-center text-[10.5px]" style={{ color: 'var(--t3)' }}>
          点击单元格编辑 · 蓝=正耦合 · 红=负耦合 · 青点=相对 Golden 已修改
        </div>

        {/* Collapsible Matrix Similarity Transform (Distinct from SpecPanel Re-synthesis per S1-05) */}
        <div
          className="rounded overflow-hidden mt-1"
          style={{ border: '1px solid var(--ln)', background: 'var(--s1)' }}
        >
          <button
            type="button"
            onClick={() => setOpenTopoTransform((v) => !v)}
            className="w-full flex items-center justify-between px-2.5 py-1.5 text-[11px] font-medium cursor-pointer"
            style={{ color: 'var(--t2)' }}
          >
            <span>矩阵相似变换 & 符号翻转（不改响应）</span>
            <ChevronDown
              className={`w-3.5 h-3.5 transition-transform ${openTopoTransform ? '' : '-rotate-90'}`}
            />
          </button>

          {openTopoTransform && (
            <div className="px-2.5 pb-2.5 space-y-2">
              <div className="flex flex-wrap gap-1">
                {QUICK_TOPOS.map((t) => {
                  const active = goldenResult.topology === t.id
                  const violation = validateSynthSpecPreflight({
                    ...spec,
                    order: n,
                    topology: t.id,
                  })
                  const disabled = isSynthesizing || violation !== null
                  return (
                    <button
                      key={t.id}
                      type="button"
                      disabled={disabled}
                      onClick={() => handleTopoClick(t.id)}
                      title={
                        isSynthesizing
                          ? '正在执行综合或矩阵变换，请稍候...'
                          : violation
                            ? violation.message
                            : `将当前矩阵相似变换为 ${t.label} 拓扑（S 参数不变）`
                      }
                      className={`rf-btn sm ${active ? 'on' : ''}`}
                    >
                      {t.label}
                    </button>
                  )
                })}
              </div>
              {topologyMismatch && topologyMismatch.source === 'transform' && (
                <div className="rf-banner warn text-[10.5px] flex-col items-start gap-1">
                  <div className="flex items-start gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                    <span>
                      目标 {topologyMismatch.requestedTopology.toUpperCase()} 拓扑未实现，已回退{' '}
                      {topologyMismatch.realizedTopology.toUpperCase()}（实际矩阵拓扑以返回结果为准）
                    </span>
                  </div>
                  {topologyMismatch.warnings.map((w, idx) => (
                    <div key={idx} className="text-[10px]" style={{ color: 'var(--t2)' }}>
                      • {w}
                    </div>
                  ))}
                </div>
              )}

              <div className="pt-1.5 space-y-1" style={{ borderTop: '1px solid var(--ln)' }}>
                <div className="flex items-center justify-between text-[10px]" style={{ color: 'var(--t3)' }}>
                  <span>单腔符号翻转（等响应）</span>
                  {rIdx >= 1 && rIdx <= n && (
                    <button
                      type="button"
                      disabled={isSynthesizing}
                      onClick={() =>
                        void transformActiveTopology(
                          (goldenResult.topology as TopologyKind) || 'folded',
                          [rIdx],
                        )
                      }
                      className="rf-btn sm acc"
                      title={
                        isSynthesizing
                          ? '正在执行综合或矩阵变换，请稍候...'
                          : `对当前选中谐振腔 R${rIdx} 执行等响应符号翻转`
                      }
                    >
                      <Sparkles className="w-2.5 h-2.5" /> Sign(R{rIdx})
                    </button>
                  )}
                </div>
              <div className="flex flex-wrap gap-1">
                  {Array.from({ length: n }, (_, k) => k + 1).map((node) => (
                    <button
                      key={node}
                      type="button"
                      disabled={isSynthesizing}
                      onClick={() =>
                        void transformActiveTopology(
                          (goldenResult.topology as TopologyKind) || 'folded',
                          [node],
                        )
                      }
                      className={`rf-btn sm rf-mono ${rIdx === node ? 'on' : ''}`}
                      title={
                        isSynthesizing
                          ? '正在执行综合或矩阵变换，请稍候...'
                          : `翻转谐振腔 R${node} 符号（关联耦合全部反号，S 参数不变）`
                      }
                    >
                      ±R{node}
                    </button>
                  ))}
                </div>
              </div>

              {pendingTopoConfirm && (
                <div className="rf-banner warn text-[10.5px]">
                  <span className="flex-1">
                    将保留当前微调并相似变换为 <b>{pendingTopoConfirm.toUpperCase()}</b>？
                  </span>
                  <button
                    type="button"
                    disabled={isSynthesizing}
                    onClick={() => setPendingTopoConfirm(null)}
                    className="rf-btn sm ghost"
                  >
                    取消
                  </button>
                  <button
                    type="button"
                    disabled={isSynthesizing}
                    onClick={() => {
                      const target = pendingTopoConfirm
                      setPendingTopoConfirm(null)
                      void transformActiveTopology(target)
                    }}
                    className="rf-btn sm acc"
                  >
                    确认
                  </button>
                </div>
              )}

              {goldenResult.signature && (
                <div
                  className="pt-1.5 text-[10px] rf-mono flex items-center justify-between"
                  style={{ borderTop: '1px solid var(--ln)', color: 'var(--t3)' }}
                >
                  <span>1-WL: {goldenResult.signature.graph_hash}</span>
                  <span>
                    I/O: {goldenResult.signature.io_norm_sq.map((v) => v.toFixed(3)).join('/')}
                  </span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Custom Sparsity Mask Synthesis & Open Topology Library */}
        <div
          className="rounded-md overflow-hidden"
          style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
        >
          <button
            type="button"
            onClick={() => setOpenCustomMask((v) => !v)}
            className="w-full px-2.5 py-1.5 flex items-center gap-1.5 text-[11px] font-medium cursor-pointer"
            style={{ color: 'var(--t1)' }}
          >
            <Grid3x3 className="w-3 h-3" style={{ color: 'var(--ac)' }} />
            <span>自定义稀疏掩码 &amp; 开源拓扑库</span>
            <span className="rf-mono text-[10px] ml-auto" style={{ color: 'var(--t3)' }}>
              Custom Mask
            </span>
            <ChevronDown
              className={`w-3.5 h-3.5 transition-transform ${openCustomMask ? 'rotate-180' : ''}`}
              style={{ color: 'var(--t3)' }}
            />
          </button>

          {openCustomMask && (
            <div
              className="px-2.5 pb-2.5 pt-2 space-y-2.5"
              style={{ borderTop: '1px solid var(--ln)' }}
            >
              {customMask && customMask.length === dim && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-1 text-[10px]" style={{ color: 'var(--t3)' }}>
                    <span>点击非对角格开关耦合路径（自动对称）</span>
                    <button
                      type="button"
                      onClick={() => setCustomMask(initMaskFromMatrix(activeMatrix))}
                      className="rf-btn sm ghost"
                    >
                      重置掩码
                    </button>
                  </div>
                  <div className="overflow-x-auto">
                    <div
                      className="inline-grid gap-0.5"
                      style={{ gridTemplateColumns: `18px repeat(${dim}, 20px)` }}
                    >
                      <span />
                      {labels.map((lb) => (
                        <span
                          key={`mh-${lb}`}
                          className="text-center rf-mono text-[9px]"
                          style={{ color: 'var(--t3)' }}
                        >
                          {lb}
                        </span>
                      ))}
                      {customMask.map((row, ri) => (
                        <div key={`mr-${ri}`} className="contents">
                          <span
                            className="flex items-center justify-center rf-mono text-[9px]"
                            style={{ color: 'var(--t3)' }}
                          >
                            {labels[ri]}
                          </span>
                          {row.map((enabled, ci) => {
                            const isDiag = ri === ci
                            return (
                              <button
                                key={`mc-${ri}-${ci}`}
                                type="button"
                                disabled={isDiag || isSynthesizing}
                                onClick={() =>
                                  setCustomMask((prev) => {
                                    if (!prev) return prev
                                    const next = prev.map((r) => [...r])
                                    const val = !next[ri][ci]
                                    next[ri][ci] = val
                                    next[ci][ri] = val
                                    return next
                                  })
                                }
                                title={`${labels[ri]}-${labels[ci]}: ${enabled ? '允许耦合' : '置零隔离'}`}
                                className="h-5 w-5 rounded-[3px] text-[9px] rf-mono flex items-center justify-center transition cursor-pointer disabled:cursor-default"
                                style={{
                                  background: isDiag
                                    ? 'var(--s1)'
                                    : enabled
                                      ? 'var(--ac-s)'
                                      : 'var(--s0)',
                                  border: `1px solid ${
                                    isDiag ? 'var(--ln)' : enabled ? 'var(--ac)' : 'var(--ln)'
                                  }`,
                                  color: isDiag
                                    ? 'var(--t4)'
                                    : enabled
                                      ? 'var(--ac-tx)'
                                      : 'var(--t4)',
                                }}
                              >
                                {isDiag ? '·' : enabled ? '1' : '0'}
                              </button>
                            )
                })}
              </div>
                      ))}
                    </div>
                  </div>
                  {dim !== spec.order + 2 && (
                    <div className="text-[10px]" style={{ color: 'var(--wa)' }}>
                      当前规格阶数 (N={spec.order}) 与矩阵维度 ({dim - 2} 阶) 不一致，请先重新综合目标阶数后再编辑自定义掩码。
                    </div>
                  )}
                  <button
                    type="button"
                    disabled={isSynthesizing || dim !== spec.order + 2}
                    onClick={() => void synthesizeCustomTopology(customMask)}
                    className="rf-btn sm pri w-full"
                  >
                    {isSynthesizing ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <Sparkles className="w-3 h-3" />
                    )}
                    按自定义稀疏掩码重新综合
                  </button>
                </div>
              )}

              <div className="space-y-1 pt-1.5" style={{ borderTop: '1px solid var(--ln)' }}>
                <div className="flex items-center gap-1 text-[10px] font-medium" style={{ color: 'var(--t2)' }}>
                  <BookOpen className="w-3 h-3" style={{ color: 'var(--ac)' }} />
                  <span>开源拓扑标准参考库 ({libEntries?.length ?? 0})</span>
                </div>
                {libLoading ? (
                  <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
                    正在加载拓扑库...
                  </div>
                ) : libErr ? (
                  <div className="flex items-center justify-between gap-2 text-[10px]" style={{ color: 'var(--er-tx)' }}>
                    <span className="truncate">{libErr}</span>
                    <button
                      type="button"
                      onClick={loadTopologyLibrary}
                      className="rf-btn sm ghost shrink-0"
                    >
                      重试
                    </button>
                  </div>
                ) : libEntries && libEntries.length > 0 ? (
                  <div className="flex flex-wrap gap-1 max-h-24 overflow-y-auto">
                    {libEntries.map((ent) => (
                      <button
                        key={ent.id}
                        type="button"
                        disabled={isSynthesizing}
                        onClick={() => {
                          setSpec({
                            order: ent.order,
                            return_loss_db: ent.return_loss_db,
                            topology: ent.family,
                            transmission_zeros: ent.transmission_zeros,
                            ...(ent.transmission_zeros.length > 0
                              ? { prototype: 'generalized_chebyshev' as const }
                              : {}),
                          })
                          void synthesize()
                        }}
                        title={`加载 ${ent.id}: N=${ent.order}, RL=${ent.return_loss_db}dB, ${ent.transmission_zeros.length} TZs`}
                        className="rf-btn sm ghost rf-mono text-[9.5px]"
                      >
                        {ent.id}
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* V4 Sticky Bottom Live Slider Card (.slcard) */}
      <div
        className="shrink-0 p-2.5 space-y-2 max-h-[45%] overflow-y-auto"
        style={{ background: 'var(--s1)', borderTop: '1px solid var(--ln)' }}
      >
        {sliderCells.map(([cr, cc], idx) => {
          const isPrimary = idx === 0
          const isPinned = validPinned.some((p) => sameCell(p, [cr, cc]))
          const val = activeMatrix[cr][cc]
          const gVal = goldenResult.matrix[cr]?.[cc] ?? 0
          const delta = val - gVal
          const absVal = Number.isFinite(val) ? Math.abs(val) : 0
          const absGVal = Number.isFinite(gVal) ? Math.abs(gVal) : 0
          const bound = Math.max(2.0, absGVal * 2.5 + 1.0, absVal * 1.25)
          const phys = formatPhysicalNote(cr, cc, val, n, spec)
          const kindLabel = getCellKindLabel(cr, cc, n)

          return (
            <div
              key={`${cr}-${cc}`}
              onMouseEnter={() => setHoveredCell([cr, cc])}
              onMouseLeave={() => setHoveredCell(null)}
              className="space-y-1.5 pb-2 last:pb-0"
              style={idx > 0 ? { borderTop: '1px solid var(--ln)', paddingTop: '8px' } : undefined}
            >
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setSelectedCell([cr, cc])}
                  className="rf-mono font-semibold text-[11.5px] cursor-pointer"
                  style={{ color: isPrimary ? 'var(--t0)' : 'var(--t2)' }}
                >
                  M[{labels[cr]},{labels[cc]}]
                </button>
                <span className="text-[10.5px]" style={{ color: 'var(--t3)' }}>
                  {kindLabel}
                </span>
                <div className="flex-1" />
                <span className={`rf-tag ${Math.abs(delta) > 1e-5 ? 'cy' : ''} rf-mono`}>
                  {Math.abs(delta) > 1e-5
                    ? `Δ ${delta >= 0 ? '+' : ''}${delta.toFixed(3)}`
                    : '= Golden'}
                </span>
                <button
                  type="button"
                  onClick={() => togglePinCell([cr, cc])}
                  title={isPinned ? '取消常驻滑块' : '固定为常驻滑块（最多 3 个）'}
                  className="rf-btn sm icon ghost"
                  style={{ color: isPinned ? 'var(--ac)' : 'var(--t3)' }}
                >
                  {isPinned ? <Pin className="w-3 h-3" /> : <PinOff className="w-3 h-3" />}
                </button>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={val <= -bound + 1e-9}
                  onClick={() => {
                    const nextVal = Math.max(-bound, Math.min(bound, Number((val - 0.005).toFixed(5))))
                    updateMatrixCell(cr, cc, nextVal, true)
                  }}
                  title="微调 -0.005"
                  className="rf-btn sm icon"
                >
                  <Minus className="w-3 h-3" />
                </button>
                <input
                  type="range"
                  min={-bound}
                  max={bound}
                  step={0.001}
                  value={val}
                  onPointerDown={handleSliderPointerDown}
                  onChange={(e) => updateMatrixCell(cr, cc, Number(e.target.value), false)}
                  onPointerUp={commitHistorySnapshot}
                  onKeyUp={(e) => {
                    if (KEYBOARD_SLIDER_KEYS.has(e.key)) {
                      commitHistorySnapshot()
                    }
                  }}
                  className="flex-1 min-w-0"
                />
                <button
                  type="button"
                  disabled={val >= bound - 1e-9}
                  onClick={() => {
                    const nextVal = Math.max(-bound, Math.min(bound, Number((val + 0.005).toFixed(5))))
                    updateMatrixCell(cr, cc, nextVal, true)
                  }}
                  title="微调 +0.005"
                  className="rf-btn sm icon"
                >
                  <Plus className="w-3 h-3" />
                </button>
                <NumericInput
                  step={0.005}
                  min={-bound}
                  max={bound}
                  precision={4}
                  value={val}
                  onChange={(v) => updateMatrixCell(cr, cc, v, true)}
                  className="rf-inp sm w-[68px] text-right"
                />
              </div>

              <div className="rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
                {phys}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
