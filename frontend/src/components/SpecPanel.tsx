import { type RefObject, memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronLeft,
  Pencil,
  Pin,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Trash2,
  Wand2,
  X,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { evaluateMasks, mapNormalizedOmegaToMhz } from '../lib/rfMetrics'
import { useDialogFocusTrap } from '../lib/useDialogFocusTrap'
import {
  isValidTopologyKind,
  useFilterStore,
  validateSynthSpecPreflight,
} from '../store/useFilterStore'
import type { PrototypeKind, TopologyKind } from '../types/filter'
import { NumericInput, ScrubNumericField } from './NumericInput'
import { SpecOrderWizardModal } from './spec/SpecOrderWizardModal'
import { SplitResizer, useResizablePane } from './ui/SplitResizer'

export interface SpecPanelProps {
  containerRef?: RefObject<HTMLElement | null>
  rightPaneWidth?: number
}

function formatTopologyLabel(topology: string): string {
  switch (topology) {
    case 'folded':
      return 'Folded'
    case 'inline':
      return 'Inline'
    case 'extended_box':
      return 'Ext. Box'
    case 'cul_de_sac':
      return 'Cul-de-Sac'
    default:
      return topology.toUpperCase()
  }
}

/**
 * Isolated mask-evaluation subscribers so 60fps WS response frames only re-render tiny badge
 * spans instead of the entire 1,200-line SpecPanel sidebar.
 */
const SpecMaskRowBadge = memo(function SpecMaskRowBadge({ maskId }: { maskId: string }) {
  const { response, masks } = useFilterStore(
    useShallow((s) => ({
      response: s.response,
      masks: s.masks,
    })),
  )
  const ev = useMemo(
    () => evaluateMasks(response, masks)?.perMask[maskId],
    [response, masks, maskId],
  )
  const status = ev?.status ?? 'pass'
  const marginText =
    ev && ev.marginDb !== null
      ? `${ev.marginDb >= 0 ? '+' : ''}${ev.marginDb.toFixed(1)}`
      : status === 'uncovered'
        ? '?'
        : '--'
  return (
    <span
      className="rf-mono text-[10.5px] font-semibold whitespace-nowrap shrink-0"
      style={{
        color:
          status === 'pass' ? 'var(--ok)' : status === 'uncovered' ? 'var(--wa)' : 'var(--er)',
      }}
    >
      {marginText} {status === 'pass' ? '✓' : status === 'fail' ? '✕' : ''}
    </span>
  )
})

const SpecMaskFooterSummary = memo(function SpecMaskFooterSummary() {
  const { response, masks } = useFilterStore(
    useShallow((s) => ({ response: s.response, masks: s.masks })),
  )
  const maskEval = useMemo(() => evaluateMasks(response, masks), [response, masks])
  if (!maskEval) return null
  return (
    <span
      className="font-semibold"
      style={{
        color:
          maskEval.overall === 'fail'
            ? 'var(--er)'
            : maskEval.overall === 'uncovered'
              ? 'var(--wa)'
              : 'var(--ok)',
      }}
    >
      {maskEval.passCount}/{maskEval.totalCount} {maskEval.overall === 'fail' ? 'FAIL' : 'PASS'}
    </span>
  )
})

const SpecMaskRailBadge = memo(function SpecMaskRailBadge({
  onClick,
}: {
  onClick: () => void
}) {
  const { response, masks } = useFilterStore(
    useShallow((s) => ({ response: s.response, masks: s.masks })),
  )
  const maskEval = useMemo(() => evaluateMasks(response, masks), [response, masks])
  if (!maskEval) return null
  return (
    <>
      <div className="hidden lg:block w-7 h-px my-0.5" style={{ background: 'var(--ln)' }} />
      <button
        type="button"
        onClick={onClick}
        className="flex flex-col items-center px-1.5 py-1 rounded rf-hover-row cursor-pointer"
        title="点击浮层查看目标指标"
      >
        <span className="text-[9.5px] leading-tight" style={{ color: 'var(--t3)' }}>
          指标
        </span>
        <b
          className="rf-mono text-[10.5px] leading-tight"
          style={{
            color:
              maskEval.overall === 'fail'
                ? 'var(--er)'
                : maskEval.overall === 'uncovered'
                  ? 'var(--wa)'
                  : 'var(--ok)',
          }}
        >
          {maskEval.passCount}/{maskEval.totalCount}
        </b>
      </button>
    </>
  )
})

export const SpecPanel = memo(function SpecPanel({
  containerRef,
  rightPaneWidth = 0,
}: SpecPanelProps = {}) {
  const {
    spec,
    spanFactor,
    masks,
    benchmarks,
    diagnostics,
    topologyMismatch,
    specCollapsed,
    specPeekOpen,
    staleStages,
    predistortQu,
    isSynthesizing,
    error,
    setSpec,
    setPredistortQu,
    setSpanFactor,
    toggleSpecCollapsed,
    setSpecPeekOpen,
    clearError,
    addMask,
    updateMask,
    removeMask,
    rebuildDefaultMasks,
    loadBenchmark,
    synthesize,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      spanFactor: s.spanFactor,
      masks: s.masks,
      benchmarks: s.benchmarks,
      diagnostics: s.diagnostics,
      topologyMismatch: s.topologyMismatch,
      specCollapsed: s.specCollapsed,
      specPeekOpen: s.specPeekOpen,
      staleStages: s.staleStages,
      predistortQu: s.predistortQu,
      isSynthesizing: s.isSynthesizing,
      error: s.error,
      setSpec: s.setSpec,
      setPredistortQu: s.setPredistortQu,
      setSpanFactor: s.setSpanFactor,
      toggleSpecCollapsed: s.toggleSpecCollapsed,
      setSpecPeekOpen: s.setSpecPeekOpen,
      clearError: s.clearError,
      addMask: s.addMask,
      updateMask: s.updateMask,
      removeMask: s.removeMask,
      rebuildDefaultMasks: s.rebuildDefaultMasks,
      loadBenchmark: s.loadBenchmark,
      synthesize: s.synthesize,
      notify: s.notify,
    })),
  )

  const [specWidth, adjustSpecWidth, resetSpecWidth] = useResizablePane(
    'spec_sidebar',
    268,
    220,
    380,
    {
      containerRef,
      axis: 'width',
      minSiblingPx: 420,
      otherPanePx: rightPaneWidth + 12,
    },
  )
  const [openCore, setOpenCore] = useState(true)
  const [openAdv, setOpenAdv] = useState(false)
  const [openMasks, setOpenMasks] = useState(true)
  const [addingMask, setAddingMask] = useState(false)
  const [addingTz, setAddingTz] = useState(false)
  const [wizardOpen, setWizardOpen] = useState(false)

  const masksSectionRef = useRef<HTMLDivElement | null>(null)
  const peekDrawerRef = useRef<HTMLElement | null>(null)
  const lastAutoSynthKeyRef = useRef<string | null>(null)
  const [newTzReal, setNewTzReal] = useState(0)
  const [newTzImag, setNewTzImag] = useState(1.5)
  const [tzHint, setTzHint] = useState<string | null>(null)

  useEffect(() => {
    let scrollTimer: number | null = null
    const handleFocusMasks = () => {
      setOpenMasks(true)
      const st = useFilterStore.getState()
      if (st.specCollapsed) {
        st.setSpecPeekOpen(true)
      }
      if (scrollTimer !== null) window.clearTimeout(scrollTimer)
      scrollTimer = window.setTimeout(() => {
        scrollTimer = null
        const target = masksSectionRef.current ?? document.getElementById('spec-target-masks')
        target?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
      }, 45)
    }
    window.addEventListener('rf:focus-spec-masks', handleFocusMasks)
    return () => {
      window.removeEventListener('rf:focus-spec-masks', handleFocusMasks)
      if (scrollTimer !== null) window.clearTimeout(scrollTimer)
    }
  }, [])

  const [maskParam, setMaskParam] = useState<'s11' | 's21'>('s21')
  const [maskComp, setMaskComp] = useState<'le' | 'ge'>('le')
  const [maskStart, setMaskStart] = useState(() =>
    String(Math.round(mapNormalizedOmegaToMhz(spec, 1.45))),
  )
  const [maskStop, setMaskStop] = useState(() =>
    String(Math.round(mapNormalizedOmegaToMhz(spec, 4.5))),
  )
  const [maskLimit, setMaskLimit] = useState('-40')
  const [maskErr, setMaskErr] = useState<string | null>(null)

  const [editingMaskId, setEditingMaskId] = useState<string | null>(null)
  const [editFocusField, setEditFocusField] = useState<'param' | 'start' | 'limit'>('start')
  const [editParam, setEditParam] = useState<'s11' | 's21'>('s21')
  const [editComp, setEditComp] = useState<'le' | 'ge'>('le')
  const [editStart, setEditStart] = useState('')
  const [editStop, setEditStop] = useState('')
  const [editLimit, setEditLimit] = useState('')
  const [editErr, setEditErr] = useState<string | null>(null)

  const closePeekDrawer = useCallback(() => {
    if (editingMaskId !== null) {
      setEditingMaskId(null)
      setEditErr(null)
      return
    }
    setSpecPeekOpen(false)
  }, [editingMaskId, setSpecPeekOpen])
  useDialogFocusTrap(specCollapsed && specPeekOpen, peekDrawerRef, closePeekDrawer)

  useEffect(() => {
    if (specCollapsed && !specPeekOpen && editingMaskId !== null) {
      setEditingMaskId(null)
      setEditErr(null)
    }
  }, [specCollapsed, specPeekOpen, editingMaskId])

  useEffect(() => {
    setMaskStart(String(Math.round(mapNormalizedOmegaToMhz(spec, 1.45))))
    setMaskStop(
      String(
        Math.round(
          spec.filter_type === 'lowpass'
            ? spec.bandwidth_mhz * 2.8
            : mapNormalizedOmegaToMhz(spec, 4.5),
        ),
      ),
    )
  }, [spec.filter_type, spec.center_freq_mhz, spec.bandwidth_mhz])

  // Auto-synthesize whenever spec or pre-distortion becomes stale (order/topology/TZ/spec edits)
  // so the user immediately sees the new curve without clicking a confirmation banner.
  const synthAutoSpecKey = useMemo(
    () => JSON.stringify({ spec, predistortQu }),
    [spec, predistortQu],
  )
  useEffect(() => {
    if (!staleStages.synth) {
      lastAutoSynthKeyRef.current = null
      return
    }
    if (isSynthesizing) return
    if (spec.topology === 'custom') return
    if (validateSynthSpecPreflight(spec) !== null) return
    if (lastAutoSynthKeyRef.current === synthAutoSpecKey) return
    const timer = window.setTimeout(() => {
      const latest = useFilterStore.getState()
      if (
        !latest.isSynthesizing &&
        latest.staleStages.synth &&
        latest.spec.topology !== 'custom' &&
        validateSynthSpecPreflight(latest.spec) === null
      ) {
        lastAutoSynthKeyRef.current = synthAutoSpecKey
        void latest.synthesize()
      }
    }, 160)
    return () => window.clearTimeout(timer)
  }, [staleStages.synth, isSynthesizing, synthAutoSpecKey, spec])

  const startEditMask = (
    m: (typeof masks)[number],
    focusField: 'param' | 'start' | 'limit' = 'start',
  ) => {
    setEditingMaskId(m.id)
    setEditFocusField(focusField)
    setEditParam(m.parameter)
    setEditComp(m.comparator)
    setEditStart(String(m.f_start_mhz))
    setEditStop(String(m.f_stop_mhz))
    setEditLimit(String(m.limit_db))
    setEditErr(null)
  }

  const commitEditMask = () => {
    if (!editingMaskId) return
    const f1 = Number(editStart.trim())
    const f2 = Number(editStop.trim())
    const lim = Number(editLimit.trim())
    if (
      editStart.trim() === '' ||
      editStop.trim() === '' ||
      editLimit.trim() === '' ||
      !Number.isFinite(f1) ||
      !Number.isFinite(f2) ||
      !Number.isFinite(lim)
    ) {
      setEditErr('请填写有效的 f1 / f2 / 限值 (dB)')
      return
    }
    if (f1 < 0) {
      setEditErr('起始频率 f1 不能小于 0')
      return
    }
    if (f2 <= f1) {
      setEditErr('截止频率 f2 必须大于起始频率 f1')
      return
    }
    updateMask(editingMaskId, {
      parameter: editParam,
      comparator: editComp,
      f_start_mhz: f1,
      f_stop_mhz: f2,
      limit_db: lim,
    })
    setEditingMaskId(null)
    setEditErr(null)
  }

  const handleAddTz = () => {
    if (!Number.isFinite(newTzReal) || !Number.isFinite(newTzImag)) return
    if (Math.abs(newTzReal) < 1e-6 && Math.abs(newTzImag) < 1e-6) {
      const msg = '传输零点不能位于原点 (0, 0)，请输入非零的实部 σ 或虚部 jω'
      setTzHint(msg)
      notify('warning', '无效的传输零点', msg)
      return
    }
    const isDup = spec.transmission_zeros.some(
      (tz) =>
        Math.abs(tz.real - newTzReal) < 1e-6 && Math.abs(tz.imag - newTzImag) < 1e-6,
    )
    if (isDup) {
      const msg = '该传输零点已存在，请勿重复添加相同坐标'
      setTzHint(msg)
      notify('warning', '重复的传输零点', msg)
      return
    }
    if (spec.transmission_zeros.length >= spec.order) {
      setTzHint(`传输零点数量已达阶数上限 N=${spec.order}，请先移除已有零点或提高阶数`)
      return
    }
    const needsProtoSwitch =
      spec.prototype === 'chebyshev' || spec.prototype === 'butterworth'
    setSpec({
      ...(needsProtoSwitch ? { prototype: 'generalized_chebyshev' as const } : {}),
      transmission_zeros: [...spec.transmission_zeros, { real: newTzReal, imag: newTzImag }],
    })
    setTzHint(
      needsProtoSwitch ? '已自动切换原型为「广义切比雪夫」以支持有限传输零点' : null,
    )
  }

  const handleRemoveTz = (idx: number) => {
    setTzHint(null)
    setSpec({
      transmission_zeros: spec.transmission_zeros.filter((_, i) => i !== idx),
    })
  }

  const handleQuickTzPair = (real: number, imag: number) => {
    const pair =
      Math.abs(real) > 0
        ? [
            { real: -Math.abs(real), imag: 0 },
            { real: Math.abs(real), imag: 0 },
          ]
        : [
            { real: 0, imag: -Math.abs(imag) },
            { real: 0, imag: Math.abs(imag) },
          ]
    if (spec.transmission_zeros.length + pair.length > spec.order) {
      setTzHint(`添加成对零点需至少 2 个剩余配额（当前 ${spec.transmission_zeros.length}/${spec.order}）`)
      return
    }
    const needsProtoSwitch =
      spec.prototype === 'chebyshev' || spec.prototype === 'butterworth'
    setSpec({
      ...(needsProtoSwitch ? { prototype: 'generalized_chebyshev' as const } : {}),
      transmission_zeros: [...spec.transmission_zeros, ...pair],
    })
    setTzHint(
      needsProtoSwitch ? '已自动切换原型为「广义切比雪夫」以支持有限传输零点' : null,
    )
  }

  const isLossy = spec.unloaded_q !== null
  const qScalar = typeof spec.unloaded_q === 'number' ? spec.unloaded_q : 3000
  const isDirtySynth = Boolean(staleStages.synth)
  const tzRemaining = spec.order - spec.transmission_zeros.length
  const tzExceedsOrder = spec.transmission_zeros.length > spec.order
  const preflightViolation = validateSynthSpecPreflight(spec)
  const topoConstraint =
    preflightViolation && preflightViolation.code !== 'tz_exceeds_order'
      ? preflightViolation
      : null
  const topoFallbackRequested = topologyMismatch?.requestedTopology ?? spec.topology
  const topoFallbackRealized = topologyMismatch?.realizedTopology ?? ''
  const topoFallbackIsMismatch =
    Boolean(topologyMismatch) &&
    topoFallbackRealized.length > 0 &&
    topoFallbackRealized !== topoFallbackRequested
  const topoFallbackMessage = topologyMismatch
    ? topoFallbackIsMismatch
      ? `目标 ${formatTopologyLabel(topoFallbackRequested)} 未实现，已回退 ${formatTopologyLabel(topoFallbackRealized)}`
      : `目标 ${formatTopologyLabel(topoFallbackRequested)} 约束未满足${
          topologyMismatch.targetMet === false ? '（target_met=false）' : ''
        }`
    : null
  const canAdoptRealizedTopology =
    isValidTopologyKind(topoFallbackRealized) && topoFallbackRealized !== spec.topology
  // Exact geometric bandpass edges: f_high - f_low = BW and f_high * f_low = f0^2
  const halfBw = spec.bandwidth_mhz / 2
  const fGeoCenter = Math.sqrt(spec.center_freq_mhz * spec.center_freq_mhz + halfBw * halfBw)
  const fLow =
    spec.filter_type === 'bandpass'
      ? Math.max(0, Number((fGeoCenter - halfBw).toFixed(1)))
      : 0
  const fHigh =
    spec.filter_type === 'bandpass'
      ? Number((fGeoCenter + halfBw).toFixed(1))
      : Number(spec.bandwidth_mhz.toFixed(1))

  const coreSpecItemCount = spec.filter_type === 'bandpass' ? 8 : 7
  const panelBody = (
    <>
      {/* 30px V4 Panel Header (.rf-pnh) */}
      <div className="rf-pnh gap-1 min-w-0 max-w-full overflow-hidden">
        <b className="shrink-0">设计指标</b>
        {topologyMismatch && topoFallbackIsMismatch ? (
          <span
            className="rf-tag shrink-0 warn max-w-[110px] overflow-hidden text-ellipsis"
            title={`${topoFallbackMessage ?? ''}${
              topologyMismatch.warnings.length > 0
                ? ` · ${topologyMismatch.warnings.join('；')}`
                : ''
            }`}
          >
            ⚠ 拓扑回退
          </span>
        ) : topologyMismatch ? (
          <span className="rf-tag shrink-0 warn" title={topoFallbackMessage ?? ''}>
            ⚠ 未达目标
          </span>
        ) : (
          <span
            className={`rf-tag shrink-0 ${isDirtySynth ? 'am' : 'em'}`}
            title={
              isDirtySynth
                ? (staleStages.synth ?? '设计指标已变更，请重新综合')
                : '当前矩阵与指标同步'
            }
          >
            {isDirtySynth ? '待重算' : '✓ 已综合'}
          </span>
        )}
        <div className="flex-1 min-w-0" />
        {isDirtySynth && (
          <button
            type="button"
            disabled={isSynthesizing || topoConstraint !== null || tzExceedsOrder}
            onClick={() => void synthesize()}
            className="rf-btn sm warn shrink-0 px-1.5 text-[10px]"
            title={
              topoConstraint
                ? topoConstraint.message
                : tzExceedsOrder
                  ? `传输零点数 (${spec.transmission_zeros.length}) 超过阶数 N=${spec.order}`
                  : staleStages.synth
                    ? `${staleStages.synth} (Ctrl+↵)`
                    : '重新综合当前指标 (Ctrl+↵)'
            }
          >
            <RefreshCw className={`w-2.5 h-2.5 ${isSynthesizing ? 'animate-spin' : ''}`} />
            <span>{isSynthesizing ? '综合中…' : '重新综合'}</span>
          </button>
        )}
        {specCollapsed ? (
          <>
            <button
              type="button"
              onClick={toggleSpecCollapsed}
              title="固定展开到此阶段左侧"
              className="rf-btn icon ghost sm shrink-0"
            >
              <Pin className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => setSpecPeekOpen(false)}
              title="关闭浮层 (Esc)"
              className="rf-btn icon ghost sm shrink-0"
            >
              <X className="w-3 h-3" />
            </button>
          </>
        ) : (
          <button
            type="button"
            onClick={toggleSpecCollapsed}
            title="收起为 44px 摘要轨"
            className="rf-btn icon ghost sm shrink-0"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
          </button>
        )}
      </div>

      {/* Prominent topology fallback / target-not-met alert: never show a green "synthesized" badge on fallback */}
      {topologyMismatch && topoFallbackMessage && (
        <div className="shrink-0 px-2 py-1.5">
          <div
            role="alert"
            className="rf-banner warn flex flex-col flex-nowrap items-stretch gap-1.5 w-full min-w-0 max-w-full overflow-hidden text-[10.5px]"
          >
            <div className="flex items-start gap-1.5 w-full min-w-0">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <div className="flex-1 min-w-0 space-y-0.5">
                <span className="font-semibold block min-w-0 flex-1 break-words whitespace-normal leading-relaxed">
                  {topoFallbackMessage}
                </span>
                {typeof topologyMismatch.maxSError === 'number' && (
                  <div className="rf-mono text-[10px] break-words" style={{ color: 'var(--t2)' }}>
                    max |ΔS| = {topologyMismatch.maxSError.toExponential(2)}
                  </div>
                )}
                {topologyMismatch.warnings.length > 0 && (
                  <div className="space-y-0.5 min-w-0" style={{ color: 'var(--t1)' }}>
                    {topologyMismatch.warnings.map((w, idx) => (
                      <div
                        key={idx}
                        className="w-full min-w-0 break-words whitespace-normal leading-relaxed"
                      >
                        ⚠ {w}
                      </div>
                    ))}
                  </div>
                )}
                {diagnostics && diagnostics.warnings.length > 0 && topologyMismatch.warnings.length === 0 && (
                  <div className="space-y-0.5 min-w-0" style={{ color: 'var(--t1)' }}>
                    {diagnostics.warnings.map((w, idx) => (
                      <div
                        key={`diag-${idx}`}
                        className="w-full min-w-0 break-words whitespace-normal leading-relaxed"
                      >
                        ⚠ {w}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-1.5 w-full min-w-0">
              {topologyMismatch.source === 'synthesis' &&
                preflightViolation?.actions?.map((action) => (
                  <button
                    key={action.id}
                    type="button"
                    onClick={() => setSpec(action.patch)}
                    className="rf-btn sm warn max-w-full whitespace-normal text-left h-auto py-1 leading-tight"
                    title={`应用修复：${action.label}`}
                  >
                    {action.label}
                  </button>
                ))}
              {canAdoptRealizedTopology && (
                <button
                  type="button"
                  onClick={() =>
                    setSpec({ topology: topoFallbackRealized as TopologyKind })
                  }
                  className="rf-btn sm acc max-w-full whitespace-normal text-left h-auto py-1 leading-tight"
                  title={`将设计目标拓扑改为实际实现的 ${topoFallbackRealized.toUpperCase()} 并重新综合`}
                >
                  采用 {formatTopologyLabel(topoFallbackRealized)}
                </button>
              )}
              {isValidTopologyKind(topoFallbackRequested) &&
                topoFallbackRequested !== spec.topology && (
                  <button
                    type="button"
                    onClick={() => setSpec({ topology: topoFallbackRequested })}
                    className="rf-btn sm ghost max-w-full whitespace-normal text-left h-auto py-1 leading-tight"
                  >
                    切回 {formatTopologyLabel(topoFallbackRequested)}
                  </button>
                )}
            </div>
          </div>
        </div>
      )}

      {/* Always-Visible Global Synthesis Errors & Warnings (outside collapsible accordions) */}
      {(error || (diagnostics && diagnostics.warnings.length > 0)) && (
        <div
          className="shrink-0 px-2 py-1.5 space-y-1 max-h-32 overflow-y-auto"
          style={{ borderBottom: '1px solid var(--ln)', background: 'var(--s1)' }}
        >
          {error && (
            <div className="rf-banner bad text-[11px] flex flex-col flex-nowrap items-stretch gap-1 w-full min-w-0 max-w-full overflow-hidden">
              <div className="flex items-start gap-1.5 w-full min-w-0">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span className="min-w-0 flex-1 break-words whitespace-normal leading-relaxed">
                  {error}
                </span>
                <button
                  type="button"
                  onClick={clearError}
                  className="opacity-70 hover:opacity-100 cursor-pointer shrink-0"
                  aria-label="关闭错误提示"
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
            </div>
          )}
          {diagnostics && diagnostics.warnings.length > 0 && (
            <div className="rf-banner warn text-[10.5px] flex flex-col flex-nowrap items-stretch gap-1 w-full min-w-0 max-w-full overflow-hidden">
              {diagnostics.warnings.map((w, idx) => (
                <div
                  key={idx}
                  className="w-full min-w-0 break-words whitespace-normal leading-relaxed"
                >
                  ⚠ {w}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Scrollable V4 Accordions */}
      <div className="flex-1 min-h-0 overflow-y-auto">
        {/* Accordion 1: Core Specs (8 items in bandpass / 7 in lowpass) */}
        <div className="rf-acc">
          <button
            type="button"
            className="rf-acc-h"
            onClick={() => setOpenCore((v) => !v)}
          >
            <ChevronDown
              className={`w-3.5 h-3.5 transition-transform ${openCore ? '' : '-rotate-90'}`}
              style={{ color: 'var(--t3)' }}
            />
            <span>核心指标</span>
            {spec.filter_type === 'bandpass' && (
              <span
                role="button"
                tabIndex={0}
                onClick={(e) => {
                  e.stopPropagation()
                  setWizardOpen(true)
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    e.stopPropagation()
                    setWizardOpen(true)
                  }
                }}
                className="rf-tag cy ml-auto inline-flex items-center gap-1 cursor-pointer"
                title="从阻带抑制与群时延要求自动反推最小阶数、拓扑与零点"
              >
                <Wand2 className="w-2.5 h-2.5" /> 智能反推
              </span>
            )}
            <span className={`rf-tag ${spec.filter_type === 'bandpass' ? 'ml-1' : 'ml-auto'}`}>
              {coreSpecItemCount} 项
            </span>
          </button>

          {openCore && (
            <div className="rf-acc-b">
              <ScrubNumericField
                label="阶数 N"
                min={1}
                max={16}
                step={1}
                integer
                value={spec.order}
                onChange={(val) => setSpec({ order: val })}
                title="左右拖拽快速调整阶数；拖动经过 N≤2 再回到 N≥3 会自动恢复原拓扑与传输零点，避免误滑销毁设计"
              />
              {spec.order <= 2 && (
                <div
                  className="text-[10px] leading-snug px-2 py-1 rounded"
                  style={{ background: 'var(--wa-s)', border: '1px solid var(--wa-l)', color: 'var(--wa-tx)' }}
                >
                  N≤2 时暂以 Inline 直连运行；继续拖回 N≥3 将自动恢复此前的交叉耦合拓扑与传输零点。
                </div>
              )}

              {spec.filter_type === 'bandpass' && (
                <ScrubNumericField
                  label="中心频率 f₀"
                  unit="MHz"
                  step={10}
                  min={0.1}
                  max={300000}
                  precision={3}
                  value={spec.center_freq_mhz}
                  onChange={(val) => setSpec({ center_freq_mhz: val })}
                  inputWidthClass="w-[96px]"
                />
              )}

              <ScrubNumericField
                label={spec.filter_type === 'bandpass' ? '带宽 BW' : '截止 fc'}
                unit="MHz"
                step={5}
                min={0.01}
                max={100000}
                precision={3}
                value={spec.bandwidth_mhz}
                onChange={(val) => setSpec({ bandwidth_mhz: val })}
                inputWidthClass="w-[96px]"
              />

              <ScrubNumericField
                label="回波损耗 RL"
                unit="dB"
                step={0.5}
                min={3}
                max={50}
                precision={1}
                value={spec.return_loss_db}
                onChange={(val) => setSpec({ return_loss_db: val })}
              />

              <div className="rf-nf">
                <label className="lab cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={isLossy}
                    onChange={(e) => {
                      if (e.target.checked) {
                        setSpec({ unloaded_q: 3000 })
                      } else {
                        setSpec({ unloaded_q: null })
                        if (predistortQu !== null) setPredistortQu(null)
                      }
                    }}
                    className="accent-cyan-500"
                  />
                  <span>无载 Qu</span>
                </label>
                {isLossy ? (
                  <NumericInput
                    min={10}
                    max={1000000}
                    step={100}
                    integer
                    value={qScalar}
                    onChange={(val) => setSpec({ unloaded_q: val })}
                    className="rf-inp text-right"
                  />
                ) : (
                  <span className="text-right rf-mono text-[11px]" style={{ color: 'var(--t3)' }}>
                    ∞ (无损)
                  </span>
                )}
              </div>

              {/* Lossy Pre-distortion (Darlington / Cameron pole shift for passband edge flattening) */}
              <div
                className="rf-nf"
                title="启用有损极点预失真 (Pre-distortion)：预先左移综合极点以补偿有限 Qu 带来的通带边角圆化，点击「重新综合」生效"
              >
                <label className="lab cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={predistortQu !== null}
                    onChange={(e) => {
                      if (e.target.checked) {
                        const defaultQu = Math.max(200, Math.round(qScalar))
                        if (!isLossy) setSpec({ unloaded_q: defaultQu })
                        setPredistortQu(defaultQu)
                      } else {
                        setPredistortQu(null)
                      }
                    }}
                    className="accent-cyan-500"
                  />
                  <span>有损预失真</span>
                </label>
                {predistortQu !== null ? (
                  <NumericInput
                    min={55}
                    max={1000000}
                    step={100}
                    integer
                    value={predistortQu}
                    onChange={(val) => setPredistortQu(val)}
                    className="rf-inp text-right"
                  />
                ) : (
                  <span className="text-right rf-mono text-[10.5px]" style={{ color: 'var(--t3)' }}>
                    关闭
                  </span>
                )}
              </div>
              {predistortQu !== null && (
                <div
                  className="text-[10px] leading-relaxed px-2 py-1 rounded w-full min-w-0 max-w-full overflow-hidden break-words whitespace-normal"
                  style={{ background: 'var(--ac-s)', border: '1px solid var(--ac-l)', color: 'var(--ac-tx)' }}
                >
                  已开启 Darlington 预失真 (Q_pre={predistortQu})：可展平通带边缘滚降，点击顶部「重新综合」刷新矩阵。
                </div>
              )}

              <div className="rf-nf">
                <span className="lab">目标拓扑</span>
                <select
                  value={spec.topology}
                  onChange={(e) => setSpec({ topology: e.target.value as TopologyKind })}
                  className="rf-inp min-w-0 max-w-full"
                  title="折叠 Folded 为通用正则 U 型拓扑；CQ 四元组为级联交叉耦合模块（N≥4，N≥6/8 独立模块更易装配调试）"
                >
                  <option value="folded">折叠 Folded U 型</option>
                  <option value="cq">CQ 四元组 N≥4</option>
                  <option value="ct">CT 三元组</option>
                  <option value="inline">Inline 直连</option>
                  <option value="box">Box 盒型 偶阶≥4</option>
                  <option value="extended_box">Ext. Box 偶阶≥6</option>
                  <option value="cul_de_sac">Cul-de-Sac ≥4</option>
                  {spec.topology === 'custom' && (
                    <option value="custom">Custom 自定义拓扑</option>
                  )}
                </select>
              </div>
              <div
                className="text-[10px] leading-relaxed px-2 py-1 rounded w-full min-w-0 max-w-full overflow-hidden break-words whitespace-normal"
                style={{ background: 'var(--s2)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
              >
                <b style={{ color: 'var(--t1)' }}>CQ 四元组</b>：级联交叉耦合四腔模块（N≥4；N≥6/8 独立模块易调试）；
                <b style={{ color: 'var(--t1)' }}>Folded 折叠</b>：通用正则 U 型，任意 N≥3 可用、零点容量大。
              </div>
              {topoConstraint && (
                <div className="rf-banner warn text-[10.5px] flex flex-col flex-nowrap items-stretch gap-1.5 w-full min-w-0 max-w-full overflow-hidden">
                  <div className="flex items-start gap-1.5 w-full min-w-0">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                    <span className="min-w-0 flex-1 break-words whitespace-normal leading-relaxed">
                      {topoConstraint.message}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 w-full min-w-0">
                    {topoConstraint.actions && topoConstraint.actions.length > 0 ? (
                      topoConstraint.actions.map((action) => (
                        <button
                          key={action.id}
                          type="button"
                          onClick={() => setSpec(action.patch)}
                          className="rf-btn sm warn max-w-full whitespace-normal text-left h-auto py-1 leading-tight"
                          title={`应用修复：${action.label}`}
                        >
                          {action.label}
                        </button>
                      ))
                    ) : (
                      <>
                        {topoConstraint.suggestedOrder !== undefined && (
                          <button
                            type="button"
                            onClick={() => setSpec({ order: topoConstraint.suggestedOrder })}
                            className="rf-btn sm warn max-w-full whitespace-normal text-left h-auto py-1 leading-tight"
                          >
                            升至 N={topoConstraint.suggestedOrder}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => setSpec({ topology: 'folded' })}
                          className="rf-btn sm ghost max-w-full whitespace-normal text-left h-auto py-1 leading-tight"
                        >
                          切换 Folded
                        </button>
                      </>
                    )}
                  </div>
                </div>
              )}

              {/* Transmission Zeros compact inline row + collapsible editor */}
              <div className="space-y-1.5 pt-0.5">
                <div className="flex flex-wrap items-center justify-between gap-1 min-w-0">
                  <span
                    className="text-[11px]"
                    style={{ color: tzExceedsOrder ? 'var(--er-tx)' : 'var(--t2)' }}
                  >
                    传输零点 ({spec.transmission_zeros.length}/{spec.order})
                  </span>
                  <div className="flex flex-wrap items-center gap-1 min-w-0">
                    <button
                      type="button"
                      disabled={tzRemaining < 2}
                      onClick={() => handleQuickTzPair(0, 1.5)}
                      className="rf-btn sm ghost rf-mono text-[10px]"
                      title={
                        tzRemaining < 2
                          ? `需至少 2 个剩余零点配额（当前 ${spec.transmission_zeros.length}/${spec.order}）`
                          : '添加对称虚轴零点 ±j1.5'
                      }
                    >
                      +±j1.5
                    </button>
                    <button
                      type="button"
                      disabled={tzRemaining < 2}
                      onClick={() => handleQuickTzPair(1.4, 0)}
                      className="rf-btn sm ghost rf-mono text-[10px]"
                      title={
                        tzRemaining < 2
                          ? `需至少 2 个剩余零点配额（当前 ${spec.transmission_zeros.length}/${spec.order}）`
                          : '添加实轴群时延均衡零点 ±1.4'
                      }
                    >
                      +GD
                    </button>
                    <button
                      type="button"
                      disabled={!addingTz && tzRemaining < 1}
                      onClick={() => setAddingTz((v) => !v)}
                      className={`rf-btn sm icon ${addingTz ? 'acc' : 'ghost'}`}
                      title={
                        tzRemaining < 1
                          ? `传输零点数已达阶数上限 N=${spec.order}`
                          : '自定义添加传输零点'
                      }
                    >
                      <Plus className="w-3 h-3" />
                    </button>
                  </div>
                </div>

                {tzExceedsOrder && (
                  <div className="rf-banner bad text-[10.5px] flex flex-col flex-nowrap items-stretch gap-1 w-full min-w-0 max-w-full overflow-hidden">
                    <div className="w-full min-w-0">
                      <span className="min-w-0 flex-1 break-words whitespace-normal leading-relaxed">
                        零点数 ({spec.transmission_zeros.length}) 超过阶数 N={spec.order}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 w-full min-w-0">
                      <button
                        type="button"
                        onClick={() =>
                          setSpec({
                            transmission_zeros: spec.transmission_zeros.slice(0, spec.order),
                          })
                        }
                        className="rf-btn sm danger max-w-full whitespace-normal text-left h-auto py-1 leading-tight"
                      >
                        裁剪至 {spec.order} 个
                      </button>
                    </div>
                  </div>
                )}

                {tzHint && (
                  <div
                    className="flex items-start justify-between gap-1 w-full min-w-0 max-w-full overflow-hidden text-[10px] leading-relaxed px-2 py-1 rounded"
                    style={{
                      background: 'var(--ac-s)',
                      border: '1px solid var(--ac-l)',
                      color: 'var(--ac-tx)',
                    }}
                  >
                    <span className="min-w-0 flex-1 break-words whitespace-normal leading-relaxed">
                      {tzHint}
                    </span>
                    <button
                      type="button"
                      onClick={() => setTzHint(null)}
                      className="opacity-70 hover:opacity-100 cursor-pointer shrink-0"
                      aria-label="关闭零点提示"
                    >
                      <X className="w-2.5 h-2.5" />
                    </button>
                  </div>
                )}

                {spec.transmission_zeros.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {spec.transmission_zeros.map((tz, i) => (
                      <span
                        key={`${tz.real}-${tz.imag}-${i}`}
                        className="rf-tag cy rf-mono"
                      >
                        {tz.real !== 0 ? `${tz.real}` : ''}
                        {tz.imag !== 0
                          ? `${tz.imag > 0 && tz.real !== 0 ? '+' : ''}${tz.imag >= 0 && tz.real === 0 ? '+' : ''}j${tz.imag}`
                          : ''}
                        <button
                          type="button"
                          onClick={() => handleRemoveTz(i)}
                          className="ml-0.5 opacity-70 hover:opacity-100 cursor-pointer"
                          title="删除此传输零点"
                        >
                          ×
                        </button>
                      </span>
                    ))}
                  </div>
                )}

                {addingTz && (
                  <div className="space-y-1 pt-0.5">
                    {(spec.prototype === 'chebyshev' || spec.prototype === 'butterworth') && (
                      <div className="text-[10px]" style={{ color: 'var(--wa-tx)' }}>
                        当前为{spec.prototype === 'chebyshev' ? '切比雪夫' : '巴特沃斯'}原型，添加零点时将自动切换为广义切比雪夫。
                      </div>
                    )}
                    <div className="flex items-center gap-1">
                      <NumericInput
                        step={0.1}
                        min={-20}
                        max={20}
                        precision={3}
                        value={newTzReal}
                        onChange={setNewTzReal}
                        placeholder="σ"
                        title="零点实部 σ"
                        className="rf-inp sm w-14 text-right"
                      />
                      <NumericInput
                        step={0.1}
                        min={-20}
                        max={20}
                        precision={3}
                        value={newTzImag}
                        onChange={setNewTzImag}
                        placeholder="jω"
                        title="零点虚部 jω"
                        className="rf-inp sm flex-1 text-right"
                      />
                      <button
                        type="button"
                        disabled={tzRemaining < 1}
                        onClick={handleAddTz}
                        className="rf-btn sm acc shrink-0"
                        title={
                          tzRemaining < 1
                            ? `已达阶数上限 N=${spec.order}`
                            : '添加自定义传输零点'
                        }
                      >
                        添加
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Accordion 2: Advanced Synthesis Settings (collapsed by default) */}
        <div className="rf-acc">
          <button
            type="button"
            className="rf-acc-h"
            style={{ color: 'var(--t3)', fontWeight: 500 }}
            onClick={() => setOpenAdv((v) => !v)}
          >
            <ChevronDown
              className={`w-3.5 h-3.5 transition-transform ${openAdv ? '' : '-rotate-90'}`}
            />
            <span>高级综合与范例</span>
            <span className="rf-tag ml-auto">4</span>
          </button>

          {openAdv && (
            <div className="rf-acc-b">
              <div className="space-y-1">
                <label className="text-[10.5px]" style={{ color: 'var(--t3)' }}>
                  Cameron 黄金基准预设
                </label>
                <select
                  className="rf-inp"
                  value=""
                  onChange={(e) => {
                    const selectedId = e.target.value
                    if (selectedId) void loadBenchmark(selectedId)
                  }}
                >
                  <option value="" disabled>
                    选择经典论文算例...
                  </option>
                  {benchmarks.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.title}
                    </option>
                  ))}
                </select>
              </div>

              <div className="rf-nf">
                <span className="lab">近似原型</span>
                <select
                  value={spec.prototype}
                  onChange={(e) => {
                    const proto = e.target.value as PrototypeKind
                    setSpec({
                      prototype: proto,
                      transmission_zeros:
                        proto === 'butterworth' || proto === 'chebyshev'
                          ? []
                          : spec.transmission_zeros,
                    })
                  }}
                  className="rf-inp"
                >
                  <option value="generalized_chebyshev">广义切比雪夫</option>
                  <option value="chebyshev">切比雪夫</option>
                  <option value="butterworth">巴特沃斯</option>
                  <option value="elliptic">椭圆函数</option>
                </select>
              </div>

              <div className="rf-nf">
                <span className="lab">滤波器类型</span>
                <select
                  value={spec.filter_type}
                  onChange={(e) =>
                    setSpec({ filter_type: e.target.value as 'bandpass' | 'lowpass' })
                  }
                  className="rf-inp"
                >
                  <option value="bandpass">带通 (BP)</option>
                  <option value="lowpass">低通 (LP)</option>
                </select>
              </div>

              <div className="rf-nf">
                <span className="lab">扫频倍数 Span</span>
                <NumericInput
                  step={0.5}
                  min={1}
                  max={10}
                  precision={2}
                  value={spanFactor}
                  onChange={(val) => setSpanFactor(val)}
                  className="rf-inp text-right"
                />
              </div>
            </div>
          )}
        </div>

        {/* Accordion 3: Spec Masks with Live Margin + Full Inline Edit/Add/Delete */}
        <div id="spec-target-masks" ref={masksSectionRef} className="rf-acc border-b-0">
          <div className="rf-acc-h justify-between">
            <button
              type="button"
              onClick={() => setOpenMasks((v) => !v)}
              className="flex items-center gap-1.5 cursor-pointer"
            >
              <ChevronDown
                className={`w-3.5 h-3.5 transition-transform ${openMasks ? '' : '-rotate-90'}`}
                style={{ color: 'var(--t3)' }}
              />
              <span>目标指标 · 实时裕量</span>
            </button>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={rebuildDefaultMasks}
                title="按当前规格自动重建默认目标指标"
                className="rf-btn sm icon ghost"
              >
                <RefreshCw className="w-2.5 h-2.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setOpenMasks(true)
                  setAddingMask((v) => !v)
                }}
                title="新增目标指标"
                className={`rf-btn sm icon ${addingMask ? 'acc' : 'ghost'}`}
              >
                <Plus className="w-3 h-3" />
              </button>
            </div>
          </div>

          {openMasks && (
            <div className="rf-acc-b space-y-1">
              {masks.map((m) => {
                if (editingMaskId === m.id) {
                  return (
                    <div
                      key={m.id}
                      className="p-2 rounded space-y-1.5"
                      style={{
                        background: 'var(--s0)',
                        border: '1px solid var(--ac-l)',
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault()
                          commitEditMask()
                        } else if (e.key === 'Escape') {
                          e.preventDefault()
                          e.stopPropagation()
                          setEditingMaskId(null)
                          setEditErr(null)
                        }
                      }}
                    >
                      <div className="grid grid-cols-3 gap-1">
                        <label className="space-y-0.5 min-w-0">
                          <span className="block text-[9.5px]" style={{ color: 'var(--t3)' }}>
                            参数
                          </span>
                          <select
                            value={editParam}
                            onChange={(e) => setEditParam(e.target.value as 's11' | 's21')}
                            autoFocus={editFocusField === 'param'}
                            className="rf-inp sm min-w-0 w-full"
                          >
                            <option value="s11">S11</option>
                            <option value="s21">S21</option>
                          </select>
                        </label>
                        <label className="space-y-0.5 min-w-0">
                          <span className="block text-[9.5px]" style={{ color: 'var(--t3)' }}>
                            条件
                          </span>
                          <select
                            value={editComp}
                            onChange={(e) => setEditComp(e.target.value as 'le' | 'ge')}
                            className="rf-inp sm min-w-0 w-full"
                          >
                            <option value="le">≤</option>
                            <option value="ge">≥</option>
                          </select>
                        </label>
                        <label className="space-y-0.5 min-w-0">
                          <span className="block text-[9.5px]" style={{ color: 'var(--t3)' }}>
                            限值 (dB)
                          </span>
                          <input
                            type="text"
                            inputMode="decimal"
                            value={editLimit}
                            autoFocus={editFocusField === 'limit'}
                            onFocus={(e) => e.currentTarget.select()}
                            onChange={(e) => {
                              setEditLimit(e.target.value)
                              setEditErr(null)
                            }}
                            placeholder="-20"
                            className="rf-inp sm text-right min-w-0 w-full"
                          />
                        </label>
                      </div>
                      <div className="grid grid-cols-2 gap-1">
                        <label className="space-y-0.5 min-w-0">
                          <span className="block text-[9.5px]" style={{ color: 'var(--t3)' }}>
                            起始频率 f1 (MHz)
                          </span>
                          <input
                            type="text"
                            inputMode="decimal"
                            value={editStart}
                            autoFocus={editFocusField === 'start'}
                            onFocus={(e) => e.currentTarget.select()}
                            onChange={(e) => {
                              setEditStart(e.target.value)
                              setEditErr(null)
                            }}
                            placeholder="f1 (MHz)"
                            className="rf-inp sm text-right min-w-0 w-full"
                          />
                        </label>
                        <label className="space-y-0.5 min-w-0">
                          <span className="block text-[9.5px]" style={{ color: 'var(--t3)' }}>
                            截止频率 f2 (MHz)
                          </span>
                          <input
                            type="text"
                            inputMode="decimal"
                            value={editStop}
                            onFocus={(e) => e.currentTarget.select()}
                            onChange={(e) => {
                              setEditStop(e.target.value)
                              setEditErr(null)
                            }}
                            placeholder="f2 (MHz)"
                            className="rf-inp sm text-right min-w-0 w-full"
                          />
                        </label>
                      </div>
                      {editErr && (
                        <div className="text-[10px]" style={{ color: 'var(--er)' }}>
                          {editErr}
                        </div>
                      )}
                      <div className="flex justify-end gap-1">
                        <button
                          type="button"
                          onClick={() => {
                            setEditingMaskId(null)
                            setEditErr(null)
                          }}
                          className="rf-btn sm ghost"
                        >
                          取消
                        </button>
                        <button
                          type="button"
                          onClick={commitEditMask}
                          className="rf-btn sm pri"
                        >
                          <Check className="w-3 h-3" /> 保存
                        </button>
                      </div>
                    </div>
                  )
                }
                return (
                  <div
                    key={m.id}
                    onDoubleClick={() => startEditMask(m, 'start')}
                    title="点击频段、限值或编辑图标修改此目标指标"
                    className="group rf-hover-row rounded px-1.5 py-1 space-y-0.5"
                    style={{
                      background: 'var(--s0)',
                      border: '1px solid var(--ln)',
                    }}
                  >
                    {/* Row 1: Parameter tag + Frequency Range (left) | Margin + Pass/Fail (right, never wraps) */}
                    <div className="flex items-center justify-between gap-1.5 min-w-0">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <button
                          type="button"
                          onClick={() => startEditMask(m, 'param')}
                          title="点击修改参数类型 (S11/S21)"
                          className="rf-mono text-[10px] font-semibold px-1 py-0 rounded shrink-0 cursor-pointer hover:underline"
                          style={{
                            background: m.parameter === 's11' ? 'var(--ac-s)' : 'var(--s2)',
                            color: m.parameter === 's11' ? 'var(--ac-tx)' : 'var(--t1)',
                            border: '1px solid var(--ln2)',
                          }}
                        >
                          {m.parameter.toUpperCase()}
                        </button>
                        <button
                          type="button"
                          onClick={() => startEditMask(m, 'start')}
                          title="点击直接编辑频率范围 (f1–f2 MHz)"
                          className="rf-mono text-[10.5px] truncate cursor-pointer hover:underline text-left"
                          style={{ color: 'var(--t1)' }}
                        >
                          {m.f_start_mhz}–{m.f_stop_mhz}
                        </button>
                      </div>
                      <SpecMaskRowBadge maskId={m.id} />
                    </div>

                    {/* Row 2: Limit value (left) | Edit & Delete buttons (right) */}
                    <div className="flex items-center justify-between gap-1.5 min-w-0">
                      <button
                        type="button"
                        onClick={() => startEditMask(m, 'limit')}
                        title="点击直接编辑指标限值 (dB)"
                        className="rf-mono text-[10px] whitespace-nowrap cursor-pointer hover:underline"
                        style={{ color: 'var(--t3)' }}
                      >
                        限值 {m.comparator === 'le' ? '≤' : '≥'}
                        {m.limit_db} dB
                      </button>
                      <span className="inline-flex items-center gap-0.5 opacity-70 group-hover:opacity-100 shrink-0">
                        <button
                          type="button"
                          onClick={() => startEditMask(m, 'start')}
                          className="p-0.5 cursor-pointer rf-hover-row rounded"
                          style={{ color: 'var(--t2)' }}
                          title="编辑目标指标"
                        >
                          <Pencil className="w-2.5 h-2.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            if (editingMaskId === m.id) setEditingMaskId(null)
                            removeMask(m.id)
                          }}
                          className="p-0.5 hover:text-[var(--er)] cursor-pointer"
                          style={{ color: 'var(--t3)' }}
                          title="删除目标指标"
                        >
                          <Trash2 className="w-2.5 h-2.5" />
                        </button>
                      </span>
                    </div>
                  </div>
                )
              })}

              {/* Inline Add New Mask Drawer */}
              {addingMask && (
                <div
                  className="p-2 rounded space-y-1.5 mt-1"
                  style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
                >
                  <div className="grid grid-cols-3 gap-1">
                    <select
                      value={maskParam}
                      onChange={(e) => setMaskParam(e.target.value as 's11' | 's21')}
                      className="rf-inp sm"
                    >
                      <option value="s11">S11</option>
                      <option value="s21">S21</option>
                    </select>
                    <select
                      value={maskComp}
                      onChange={(e) => setMaskComp(e.target.value as 'le' | 'ge')}
                      className="rf-inp sm"
                    >
                      <option value="le">≤</option>
                      <option value="ge">≥</option>
                    </select>
                    <input
                      type="text"
                      inputMode="decimal"
                      value={maskLimit}
                      onChange={(e) => {
                        setMaskLimit(e.target.value)
                        setMaskErr(null)
                      }}
                      placeholder="-40"
                      className="rf-inp sm text-right"
                    />
                  </div>
                  <div className="flex items-center gap-1">
                    <input
                      type="text"
                      inputMode="decimal"
                      value={maskStart}
                      onChange={(e) => {
                        setMaskStart(e.target.value)
                        setMaskErr(null)
                      }}
                      placeholder="f1"
                      className="rf-inp sm flex-1 text-right"
                    />
                    <span className="text-[10px]" style={{ color: 'var(--t4)' }}>
                      –
                    </span>
                    <input
                      type="text"
                      inputMode="decimal"
                      value={maskStop}
                      onChange={(e) => {
                        setMaskStop(e.target.value)
                        setMaskErr(null)
                      }}
                      placeholder="f2"
                      className="rf-inp sm flex-1 text-right"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        const f1 = Number(maskStart.trim())
                        const f2 = Number(maskStop.trim())
                        const lim = Number(maskLimit.trim())
                        if (
                          maskStart.trim() === '' ||
                          maskStop.trim() === '' ||
                          maskLimit.trim() === '' ||
                          !Number.isFinite(f1) ||
                          !Number.isFinite(f2) ||
                          !Number.isFinite(lim)
                        ) {
                          setMaskErr('请填写有效的 f1 / f2 / 限值')
                          return
                        }
                        if (f1 < 0) {
                          setMaskErr('起始频率 f1 不能小于 0')
                          return
                        }
                        if (f2 <= f1) {
                          setMaskErr('f2 必须大于 f1')
                          return
                        }
                        setMaskErr(null)
                        addMask({
                          parameter: maskParam,
                          f_start_mhz: f1,
                          f_stop_mhz: f2,
                          limit_db: lim,
                          comparator: maskComp,
                        })
                        setAddingMask(false)
                      }}
                      className="rf-btn sm acc shrink-0"
                    >
                      添加
                    </button>
                  </div>
                  {maskErr && (
                    <div className="text-[10px]" style={{ color: 'var(--er)' }}>
                      {maskErr}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* V4 Compact Spec Footer Summary */}
      <div
        className="rf-pnf rf-mono text-[10.5px] justify-between"
        style={{ color: 'var(--t3)' }}
      >
        <span>
          N={spec.order} · {fLow}–{fHigh} MHz
        </span>
        <SpecMaskFooterSummary />
      </div>
    </>
  )

  // V4 44px Compact Summary Rail (Stages 2–4 default) + Non-Reflowing Floating Peek Drawer
  if (specCollapsed) {
    return (
      <>
        <aside
          className="w-full lg:w-[44px] shrink-0 flex lg:flex-col items-center justify-between lg:justify-start py-1.5 px-2 lg:px-0 lg:py-1.5 gap-1"
          style={{
            background: 'var(--s1)',
            borderRight: '1px solid var(--ln)',
            borderBottom: '1px solid var(--ln)',
          }}
        >
          <button
            type="button"
            onClick={() => setSpecPeekOpen(!specPeekOpen)}
            title="浮层预览设计指标 (Peek)"
            className="flex flex-col items-center justify-center py-1.5 px-1.5 rounded rf-hover-row cursor-pointer"
            style={{ color: specPeekOpen ? 'var(--ac)' : 'var(--t2)' }}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
          </button>

          <div className="hidden lg:block w-7 h-px my-0.5" style={{ background: 'var(--ln)' }} />

          <div className="flex lg:flex-col items-center gap-1">
            {[
              { k: 'N', v: String(spec.order) },
              {
                k: spec.filter_type === 'bandpass' ? 'f₀' : 'fc',
                v: String(
                  Math.round(
                    spec.filter_type === 'bandpass' ? spec.center_freq_mhz : spec.bandwidth_mhz,
                  ),
                ),
              },
              ...(spec.filter_type === 'bandpass'
                ? [{ k: 'BW', v: String(Math.round(spec.bandwidth_mhz)) }]
                : []),
              { k: 'RL', v: String(spec.return_loss_db) },
            ].map((item) => (
              <button
                key={item.k}
                type="button"
                onClick={() => setSpecPeekOpen(true)}
                className="flex flex-col items-center px-1.5 py-1 rounded rf-hover-row cursor-pointer"
                title="点击浮层查看/编辑设计指标"
              >
                <span className="text-[9.5px] leading-tight" style={{ color: 'var(--t3)' }}>
                  {item.k}
                </span>
                <b className="rf-mono text-[10.5px] leading-tight" style={{ color: 'var(--t1)' }}>
                  {item.v}
                </b>
              </button>
            ))}

            <SpecMaskRailBadge onClick={() => setSpecPeekOpen(true)} />
          </div>

          <button
            type="button"
            onClick={toggleSpecCollapsed}
            title="固定指标面板到当前阶段"
            className="lg:mt-auto flex flex-col items-center justify-center p-1.5 rounded rf-hover-row cursor-pointer"
            style={{ color: 'var(--t3)' }}
          >
            <Pin className="w-3.5 h-3.5" />
          </button>
        </aside>

        {specPeekOpen && (
          <div className="fixed inset-0 z-40 flex">
            <div
              className="fixed inset-0"
              style={{ background: 'var(--s-backdrop)' }}
              onClick={() => setSpecPeekOpen(false)}
            />
            <aside
              ref={peekDrawerRef}
              role="dialog"
              aria-modal="true"
              aria-label="设计指标快速预览"
              className="rf-glass-pop overflow-hidden relative z-10 lg:ml-[44px] w-[268px] max-w-[85vw] h-full flex flex-col shadow-2xl"
              style={{
                background: 'var(--s2)',
                borderRight: '1px solid var(--ac-l)',
              }}
            >
              {panelBody}
            </aside>
          </div>
        )}
        <SpecOrderWizardModal open={wizardOpen} onClose={() => setWizardOpen(false)} />
      </>
    )
  }

  return (
    <>
      <aside
        className="rf-spec-pane shrink-0 flex flex-col lg:overflow-hidden"
        style={
          {
            '--pane-w': `${specWidth}px`,
            background: 'var(--s2)',
            borderBottom: '1px solid var(--ln)',
          } as React.CSSProperties
        }
      >
        {panelBody}
      </aside>
      <SplitResizer
        direction="horizontal"
        onResize={adjustSpecWidth}
        onReset={resetSpecWidth}
        className="hidden lg:flex"
      />
      <SpecOrderWizardModal open={wizardOpen} onClose={() => setWizardOpen(false)} />
    </>
  )
})
