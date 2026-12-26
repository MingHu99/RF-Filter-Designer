import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { AlertTriangle, ArrowRight, BarChart3, Loader2, Play, SlidersHorizontal, X } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { postJsonEnvelope } from '../../lib/apiClient'
import { isPcbOrSiwFilterKind, isPlanarLpfKind } from '../../lib/payloads/planarAndWaveguidePayload'
import { computeMatrixSignature } from '../../lib/requestEpoch'
import { useFilterStore } from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'
import { NumericInput } from '../NumericInput'

interface SensitivityItem {
  param_key: string
  label: string
  kind: 'resonator' | 'io_coupling' | 'main_coupling' | 'cross_coupling'
  row: number
  col: number
  nominal_value: number
  perturbation_desc: string
  rl_plus_db: number
  rl_minus_db: number
  rl_delta_plus_db: number
  rl_delta_minus_db: number
  worst_rl_drop_db: number
  il_delta_max_db: number
  tier: 'high' | 'medium' | 'low'
  tolerance_advice: string
}

interface SensitivityTornadoData {
  nominal_rl_db: number
  nominal_il_db: number
  freq_tol_mhz: number
  coupling_tol_pct: number
  most_sensitive_label: string
  summary: string
  items: SensitivityItem[]
}

interface SweepTraceItem {
  step_index: number
  label: string
  param_value: number
  is_nominal: boolean
  s11_db: number[]
  s21_db: number[]
  passband_rl_db: number
  il_at_f0_db: number
}

interface ParametricSweepData {
  sweep_target: string
  param_label: string
  unit: string
  freq_mhz: number[]
  traces: SweepTraceItem[]
}

const SWEEP_PALETTE = [
  '#38bdf8',
  '#22d3ee',
  '#34d399',
  '#fbbf24',
  '#fb923c',
  '#fb7185',
  '#a78bfa',
  '#f472b6',
  '#60a5fa',
]

function computeSensitivityDesignSig(state: {
  spec: {
    filter_type: string
    order: number
    center_freq_mhz: number
    bandwidth_mhz: number
    return_loss_db: number
    topology: string
    unloaded_q: number | number[] | null
  }
  cavityConfig: { filterKind: string }
  activeMatrix: number[][] | null
}): string {
  const qSig = Array.isArray(state.spec.unloaded_q)
    ? state.spec.unloaded_q.map((v) => (Number.isFinite(v) ? v.toFixed(1) : 'NaN')).join(',')
    : String(state.spec.unloaded_q ?? 'inf')
  const matrixless =
    isPlanarLpfKind(state.cavityConfig.filterKind) ||
    (!state.activeMatrix && state.spec.filter_type === 'lowpass')
  return [
    state.cavityConfig.filterKind,
    matrixless ? '1' : '0',
    state.spec.filter_type,
    state.spec.order,
    state.spec.center_freq_mhz,
    state.spec.bandwidth_mhz,
    state.spec.return_loss_db,
    state.spec.topology,
    qSig,
    computeMatrixSignature(state.activeMatrix),
  ].join('|')
}

export function SensitivitySweepSection({ isActiveVisible = true }: { isActiveVisible?: boolean }) {
  const { activeMatrix, spec, cavityConfig, setReliabilitySubMode, clearStageStale } = useFilterStore(
    useShallow((s) => ({
      activeMatrix: s.activeMatrix,
      spec: s.spec,
      cavityConfig: s.cavityConfig,
      setReliabilitySubMode: s.setReliabilitySubMode,
      clearStageStale: s.clearStageStale,
    })),
  )
  const isPcbOrSiw = isPcbOrSiwFilterKind(cavityConfig.filterKind)
  const isMatrixlessLpf =
    isPlanarLpfKind(cavityConfig.filterKind) || (!activeMatrix && spec.filter_type === 'lowpass')

  // Tornado state
  const [freqTolMhz, setFreqTolMhz] = useState<number>(0.5)
  const [couplingTolPct, setCouplingTolPct] = useState<number>(1.5)
  const [tornadoBusy, setTornadoBusy] = useState<boolean>(false)
  const [tornadoErr, setTornadoErr] = useState<string | null>(null)
  const [tornado, setTornado] = useState<SensitivityTornadoData | null>(null)

  // Sweep state
  const [sweepMode, setSweepMode] = useState<'matrix_entry' | 'unloaded_q'>('matrix_entry')
  const [sweepRow, setSweepRow] = useState<number>(1)
  const [sweepCol, setSweepCol] = useState<number>(2)
  const [spanPct, setSpanPct] = useState<number>(10)
  const [freqSpanMhz, setFreqSpanMhz] = useState<number>(2.0)
  const [qMin, setQMin] = useState<number>(500)
  const [qMax, setQMax] = useState<number>(6000)
  const [numSteps, setNumSteps] = useState<number>(7)
  const [sweepPlotParam, setSweepPlotParam] = useState<'s11' | 's21'>('s11')
  const [sweepBusy, setSweepBusy] = useState<boolean>(false)
  const [sweepErr, setSweepErr] = useState<string | null>(null)
  const [sweepData, setSweepData] = useState<ParametricSweepData | null>(null)

  // Enumerate all active entries of activeMatrix for the parameter dropdown
  const matrixEntries = useMemo(() => {
    if (!activeMatrix) return []
    const size = activeMatrix.length
    const n = size - 2
    const nodeName = (i: number) => (i === 0 ? 'S' : i === n + 1 ? 'L' : `R${i}`)
    const list: { key: string; row: number; col: number; label: string }[] = []
    for (let i = 1; i <= n; i++) {
      list.push({ key: `${i},${i}`, row: i, col: i, label: `R${i} 谐振频偏 (M${i},${i})` })
    }
    for (let i = 0; i < size; i++) {
      const row = activeMatrix[i]
      if (!Array.isArray(row)) continue
      for (let j = i + 1; j < Math.min(size, row.length); j++) {
        const val = row[j]
        if (Number.isFinite(val) && Math.abs(val) > 1e-6) {
          list.push({
            key: `${i},${j}`,
            row: i,
            col: j,
            label: `${nodeName(i)}–${nodeName(j)} 耦合 (M${i},${j} = ${val.toFixed(4)})`,
          })
        }
      }
    }
    return list
  }, [activeMatrix])

  const tornadoAbortRef = useRef<AbortController | null>(null)
  const sweepAbortRef = useRef<AbortController | null>(null)
  const tornadoEpochRef = useRef(0)
  const sweepEpochRef = useRef(0)
  const liveDesignSig = useMemo(
    () => computeSensitivityDesignSig({ spec, cavityConfig, activeMatrix }),
    [
      spec.filter_type,
      spec.order,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.return_loss_db,
      spec.topology,
      spec.unloaded_q,
      cavityConfig.filterKind,
      activeMatrix,
    ],
  )
  const prevDesignSigRef = useRef<string>(liveDesignSig)

  useEffect(() => {
    return () => {
      tornadoEpochRef.current += 1
      sweepEpochRef.current += 1
      tornadoAbortRef.current?.abort()
      sweepAbortRef.current?.abort()
    }
  }, [])

  // Abort in-flight requests and clear stale Tornado/Sweep results whenever design/filterKind/LPF mode changes
  useEffect(() => {
    if (prevDesignSigRef.current === liveDesignSig) return
    prevDesignSigRef.current = liveDesignSig
    tornadoEpochRef.current += 1
    sweepEpochRef.current += 1
    tornadoAbortRef.current?.abort()
    tornadoAbortRef.current = null
    sweepAbortRef.current?.abort()
    sweepAbortRef.current = null
    setTornadoBusy(false)
    setSweepBusy(false)
    setTornado(null)
    setTornadoErr(null)
    setSweepData(null)
    setSweepErr(null)
  }, [liveDesignSig])

  // Keep sweepRow/sweepCol inside current matrix bounds when order shrinks
  useEffect(() => {
    if (matrixEntries.length === 0) return
    const valid = matrixEntries.some((e) => e.row === sweepRow && e.col === sweepCol)
    if (!valid) {
      const preferred = matrixEntries.find((e) => e.row !== e.col) ?? matrixEntries[0]
      setSweepRow(preferred.row)
      setSweepCol(preferred.col)
    }
  }, [matrixEntries, sweepRow, sweepCol])

  const tornadoValidationErr = useMemo(() => {
    if (!Number.isFinite(freqTolMhz) || freqTolMhz <= 0) {
      return '频率公差必须为大于 0 的有限数值'
    }
    if (!Number.isFinite(couplingTolPct) || couplingTolPct <= 0) {
      return '耦合公差必须为大于 0 的有限数值'
    }
    return null
  }, [freqTolMhz, couplingTolPct])

  const sweepValidationErr = useMemo(() => {
    if (sweepMode === 'unloaded_q') {
      if (!Number.isFinite(qMin) || !Number.isFinite(qMax)) {
        return '无载 Qu 下限与上限必须为有效有限正数'
      }
      if (qMin <= 50 || qMax <= 50) {
        return '无载 Qu 边界必须大于 50（后端有效范围 > 50）'
      }
      if (qMin >= qMax) {
        return `无载 Qu 下限 (${qMin}) 必须严格小于上限 (${qMax})`
      }
      return null
    }
    if (sweepRow === sweepCol) {
      if (!Number.isFinite(freqSpanMhz) || freqSpanMhz <= 0) {
        return '频率扫描跨度必须大于 0 MHz'
      }
    } else if (!Number.isFinite(spanPct) || spanPct <= 0) {
      return '耦合扫描跨度必须大于 0%'
    }
    return null
  }, [sweepMode, qMin, qMax, sweepRow, sweepCol, freqSpanMhz, spanPct])

  const cancelTornado = useCallback(() => {
    tornadoEpochRef.current += 1
    tornadoAbortRef.current?.abort()
    tornadoAbortRef.current = null
    setTornadoBusy(false)
  }, [])

  const cancelSweep = useCallback(() => {
    sweepEpochRef.current += 1
    sweepAbortRef.current?.abort()
    sweepAbortRef.current = null
    setSweepBusy(false)
  }, [])

  const runTornado = useCallback(async () => {
    if (!activeMatrix || isMatrixlessLpf) return
    if (tornadoValidationErr) {
      setTornadoErr(tornadoValidationErr)
      return
    }
    tornadoAbortRef.current?.abort()
    const controller = new AbortController()
    tornadoAbortRef.current = controller
    const reqEpoch = ++tornadoEpochRef.current
    const startSig = computeSensitivityDesignSig(useFilterStore.getState())
    setTornado(null)
    setTornadoBusy(true)
    setTornadoErr(null)
    try {
      const { data } = await postJsonEnvelope<SensitivityTornadoData>(
        '/api/v1/analyze/sensitivity',
        {
          matrix: activeMatrix,
          filter_type: spec.filter_type,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          freq_tol_mhz: freqTolMhz,
          coupling_tol_pct: couplingTolPct,
          unloaded_q: spec.unloaded_q,
        },
        { signal: controller.signal, fallbackError: '灵敏度计算失败', timeoutMs: 45_000 },
      )
      if (
        controller.signal.aborted ||
        reqEpoch !== tornadoEpochRef.current ||
        computeSensitivityDesignSig(useFilterStore.getState()) !== startSig
      ) {
        return
      }
      if (data) {
        setTornado(data)
        clearStageStale('analysis')
      }
    } catch (e) {
      if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (
        reqEpoch !== tornadoEpochRef.current ||
        computeSensitivityDesignSig(useFilterStore.getState()) !== startSig
      ) {
        return
      }
      setTornadoErr(e instanceof Error ? e.message : '灵敏度计算失败')
    } finally {
      if (tornadoAbortRef.current === controller) {
        tornadoAbortRef.current = null
      }
      if (reqEpoch === tornadoEpochRef.current) {
        setTornadoBusy(false)
      }
    }
  }, [
    activeMatrix,
    isMatrixlessLpf,
    tornadoValidationErr,
    spec.filter_type,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.unloaded_q,
    freqTolMhz,
    couplingTolPct,
    clearStageStale,
  ])

  const runSweep = useCallback(
    async (override?: { mode?: 'matrix_entry' | 'unloaded_q'; row?: number; col?: number }) => {
      if (!activeMatrix || isMatrixlessLpf) return
      const maxIdx = activeMatrix.length - 1
      const effMode = override?.mode ?? sweepMode
      let effRow = override?.row ?? sweepRow
      let effCol = override?.col ?? sweepCol
      if (effMode === 'matrix_entry' && (effRow > maxIdx || effCol > maxIdx)) {
        const fb = matrixEntries.find((e) => e.row !== e.col) ?? matrixEntries[0]
        if (!fb) return
        effRow = fb.row
        effCol = fb.col
      }
      if (effMode === 'unloaded_q') {
        if (!Number.isFinite(qMin) || !Number.isFinite(qMax) || qMin <= 50 || qMax <= 50 || qMin >= qMax) {
          setSweepErr(
            !Number.isFinite(qMin) || !Number.isFinite(qMax)
              ? '无载 Qu 下限与上限必须为有效有限正数'
              : qMin <= 50 || qMax <= 50
                ? '无载 Qu 边界必须大于 50（后端有效范围 > 50）'
                : `无载 Qu 下限 (${qMin}) 必须严格小于上限 (${qMax})`,
          )
          return
        }
      } else if (effRow === effCol) {
        if (!Number.isFinite(freqSpanMhz) || freqSpanMhz <= 0) {
          setSweepErr('频率扫描跨度必须大于 0 MHz')
          return
        }
      } else if (!Number.isFinite(spanPct) || spanPct <= 0) {
        setSweepErr('耦合扫描跨度必须大于 0%')
        return
      } else if (sweepValidationErr && !override) {
        setSweepErr(sweepValidationErr)
        return
      }
      sweepAbortRef.current?.abort()
      const controller = new AbortController()
      sweepAbortRef.current = controller
      const reqEpoch = ++sweepEpochRef.current
      const startSig = computeSensitivityDesignSig(useFilterStore.getState())
      setSweepData(null)
      setSweepBusy(true)
      setSweepErr(null)
      try {
        const { data } = await postJsonEnvelope<ParametricSweepData>(
          '/api/v1/analyze/sweep',
          {
            matrix: activeMatrix,
            filter_type: spec.filter_type,
            center_freq_mhz: spec.center_freq_mhz,
            bandwidth_mhz: spec.bandwidth_mhz,
            sweep_mode: effMode,
            row: effRow,
            col: effCol,
            span_pct: spanPct,
            freq_span_mhz: freqSpanMhz,
            q_min: qMin,
            q_max: qMax,
            num_steps: numSteps,
            unloaded_q: spec.unloaded_q,
            num_points: 301,
            span_factor: 2.5,
          },
          { signal: controller.signal, fallbackError: '参数扫描失败', timeoutMs: 45_000 },
        )
        if (
          controller.signal.aborted ||
          reqEpoch !== sweepEpochRef.current ||
          computeSensitivityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        if (data) {
          setSweepData(data)
          clearStageStale('analysis')
        }
      } catch (e) {
        if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
        if (
          reqEpoch !== sweepEpochRef.current ||
          computeSensitivityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        setSweepErr(e instanceof Error ? e.message : '参数扫描失败')
      } finally {
        if (sweepAbortRef.current === controller) {
          sweepAbortRef.current = null
        }
        if (reqEpoch === sweepEpochRef.current) {
          setSweepBusy(false)
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      sweepValidationErr,
      matrixEntries,
      spec.filter_type,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      sweepMode,
      sweepRow,
      sweepCol,
      spanPct,
      freqSpanMhz,
      qMin,
      qMax,
      numSteps,
    ],
  )

  useEffect(() => {
    cancelTornado()
    setTornado(null)
    setTornadoErr(null)
    if (!isActiveVisible || !activeMatrix || isMatrixlessLpf || tornadoValidationErr) return
    const timer = window.setTimeout(() => void runTornado(), 250)
    return () => window.clearTimeout(timer)
  }, [
    isActiveVisible,
    activeMatrix,
    isMatrixlessLpf,
    liveDesignSig,
    runTornado,
    cancelTornado,
    tornadoValidationErr,
  ])

  useEffect(() => {
    cancelSweep()
    setSweepData(null)
    setSweepErr(null)
    if (!isActiveVisible || !activeMatrix || isMatrixlessLpf || sweepValidationErr) return
    const timer = window.setTimeout(() => void runSweep(), 250)
    return () => window.clearTimeout(timer)
  }, [
    isActiveVisible,
    activeMatrix,
    isMatrixlessLpf,
    liveDesignSig,
    runSweep,
    cancelSweep,
    sweepValidationErr,
  ])

  const tornadoOption = useMemo<EChartsOption>(() => {
    if (!tornado || tornado.items.length === 0) return {}
    const topItems = tornado.items.slice(0, 12).reverse()
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 2, textStyle: { color: '#94a3b8', fontSize: 10.5 } },
      grid: { left: 130, right: 24, top: 30, bottom: 28 },
      xAxis: {
        type: 'value',
        name: 'ΔRL (dB)',
        nameLocation: 'middle',
        nameGap: 18,
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'category',
        data: topItems.map((it) => it.label),
        axisLabel: { color: '#cbd5e1', fontSize: 10 },
      },
      series: [
        {
          name: '+公差 ΔRL (dB)',
          type: 'bar',
          barMaxWidth: 12,
          itemStyle: { color: '#38bdf8', borderRadius: [2, 2, 2, 2] },
          data: topItems.map((it) => (Number.isFinite(it.rl_delta_plus_db) ? it.rl_delta_plus_db : 0)),
        },
        {
          name: '−公差 ΔRL (dB)',
          type: 'bar',
          barMaxWidth: 12,
          itemStyle: { color: '#fb923c', borderRadius: [2, 2, 2, 2] },
          data: topItems.map((it) => (Number.isFinite(it.rl_delta_minus_db) ? it.rl_delta_minus_db : 0)),
        },
      ],
    }
  }, [tornado])

  const sweepOption = useMemo<EChartsOption>(() => {
    if (!sweepData) return {}
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5, fontFamily: 'monospace' },
      },
      legend: { top: 2, type: 'scroll', textStyle: { color: '#94a3b8', fontSize: 10 } },
      grid: { left: 48, right: 16, top: 34, bottom: 30 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: sweepPlotParam === 's11' ? -50 : -80,
        max: 2,
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: sweepData.traces.map((tr, idx) => {
        const yArr = sweepPlotParam === 's11' ? tr.s11_db : tr.s21_db
        const col = tr.is_nominal ? '#34d399' : SWEEP_PALETTE[idx % SWEEP_PALETTE.length]
        const len = Math.min(
          Array.isArray(sweepData.freq_mhz) ? sweepData.freq_mhz.length : 0,
          Array.isArray(yArr) ? yArr.length : 0,
        )
        const pts: [number, number][] = []
        for (let i = 0; i < len; i++) {
          const f = sweepData.freq_mhz[i]
          const y = yArr[i]
          if (Number.isFinite(f) && Number.isFinite(y)) {
            pts.push([Number(f.toFixed(2)), Number(y.toFixed(2))])
          }
        }
        return {
          name: tr.label,
          type: 'line' as const,
          showSymbol: false,
          data: pts,
          lineStyle: {
            color: col,
            width: tr.is_nominal ? 2.6 : 1.4,
            type: tr.is_nominal ? ('solid' as const) : ('solid' as const),
          },
          z: tr.is_nominal ? 10 : 2,
        }
      }),
    }
  }, [sweepData, sweepPlotParam])

  return (
    <div className="w-full h-full overflow-y-auto p-2 space-y-2.5 text-xs">
      {isMatrixlessLpf && (
        <div className="rf-banner warn flex-wrap justify-between gap-2">
          <span className="inline-flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            {isPlanarLpfKind(cavityConfig.filterKind)
              ? '当前为无耦合矩阵平面低通 (LPF) 拓扑，基于带通耦合矩阵元的灵敏度/扫描分析已暂停（避免误跑旧带通矩阵）。请使用「宽带寄生」或「PCB 专属可靠性」套件评估低通公差。'
              : isPcbOrSiw
                ? '当前低通滤波尚无耦合矩阵，基于耦合矩阵元的灵敏度/扫描分析已暂停。请先完成阶段 ① 综合，或使用「宽带寄生」/「PCB 专属可靠性」套件评估。'
                : '当前低通滤波尚无耦合矩阵，基于耦合矩阵元的灵敏度/扫描分析已暂停。请先完成阶段 ① 综合，或切换至「宽带寄生」视图。'}
          </span>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setReliabilitySubMode('spurious')}
              className="rf-btn sm pri"
            >
              切换至宽带寄生
            </button>
            {isPcbOrSiw && (
              <button
                type="button"
                onClick={() => setReliabilitySubMode('mc')}
                className="rf-btn sm acc"
              >
                查看 PCB 专属可靠性
              </button>
            )}
          </div>
        </div>
      )}

      {/* Top Half: Sensitivity Tornado + CNC Tolerance Allocation Table */}
      <section className="rf-panel">
        <div className="rf-ph flex-wrap gap-2">
          <BarChart3 className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
          <b>公差灵敏度龙卷风图 (Sensitivity Tornado)</b>
          <div className="flex flex-wrap items-center gap-2 ml-auto text-[11px]">
            <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
              频偏 ±
              <NumericInput
                min={0.05}
                max={100}
                step={0.1}
                precision={2}
                value={freqTolMhz}
                onChange={setFreqTolMhz}
                className="rf-inp sm w-14 text-right rf-mono"
              />
              MHz
            </label>
            <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
              耦合 ±
              <NumericInput
                min={0.1}
                max={20}
                step={0.5}
                precision={1}
                value={couplingTolPct}
                onChange={setCouplingTolPct}
                className="rf-inp sm w-14 text-right rf-mono"
              />
              %
            </label>
            <button
              type="button"
              disabled={tornadoBusy || !activeMatrix || isMatrixlessLpf || Boolean(tornadoValidationErr)}
              title={
                isMatrixlessLpf
                  ? '平面低通不适用耦合矩阵灵敏度分析'
                  : tornadoValidationErr ?? undefined
              }
              onClick={() => void runTornado()}
              className="rf-btn sm pri"
            >
              {tornadoBusy ? (
                <Loader2 className="w-3 h-3 animate-spin" />
              ) : (
                <Play className="w-3 h-3 fill-current" />
              )}{' '}
              {tornadoBusy ? '计算中...' : '刷新灵敏度'}
            </button>
            {tornadoBusy && (
              <button
                type="button"
                onClick={cancelTornado}
                className="rf-btn sm danger"
                title="立即取消正在运行的灵敏度分析"
              >
                <X className="w-3 h-3" /> 取消
              </button>
            )}
          </div>
        </div>

        {tornadoValidationErr && <div className="rf-banner bad m-2">{tornadoValidationErr}</div>}
        {tornadoErr && tornadoErr !== tornadoValidationErr && (
          <div className="rf-banner bad m-2">{tornadoErr}</div>
        )}

        {tornado && (
          <div className="p-2 space-y-2">
            <div className="text-[11px]" style={{ color: 'var(--t2)' }}>
              {tornado.summary}
            </div>
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-2">
              <div
                className="h-[260px] rounded border p-1"
                style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
              >
                <EChartBox option={tornadoOption} className="w-full h-full" />
              </div>

              <div
                className="max-h-[260px] overflow-y-auto rounded border"
                style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
              >
                <table className="rf-tbl compact w-full">
                  <thead>
                    <tr>
                      <th>参数</th>
                      <th className="n">扰动</th>
                      <th className="n">最坏 RL 降</th>
                      <th>分级</th>
                      <th>加工公差建议</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {tornado.items.map((it) => (
                      <tr key={it.param_key}>
                        <td className="font-medium" style={{ color: 'var(--t0)' }}>{it.label}</td>
                        <td className="n rf-mono">{it.perturbation_desc}</td>
                        <td
                          className="n rf-mono font-semibold"
                          style={{
                            color:
                              it.tier === 'high' ? 'var(--er)' : it.tier === 'medium' ? 'var(--wa)' : 'var(--ok)',
                          }}
                        >
                          {Number.isFinite(it.worst_rl_drop_db)
                            ? `−${it.worst_rl_drop_db.toFixed(2)} dB`
                            : '—'}
                        </td>
                        <td>
                          <span className={`rf-tag ${it.tier === 'high' ? 'er' : it.tier === 'medium' ? 'am' : 'ok'}`}>
                            {it.tier === 'high' ? '高敏' : it.tier === 'medium' ? '中敏' : '宽松'}
                          </span>
                        </td>
                        <td className="wrap text-[10.5px]" style={{ color: 'var(--t2)' }}>
                          {it.tolerance_advice}
                        </td>
                        <td>
                          <button
                            type="button"
                            disabled={isMatrixlessLpf || sweepBusy || !activeMatrix}
                            onClick={() => {
                              setSweepMode('matrix_entry')
                              setSweepRow(it.row)
                              setSweepCol(it.col)
                              if (sweepMode === 'matrix_entry' && sweepRow === it.row && sweepCol === it.col) {
                                void runSweep({ mode: 'matrix_entry', row: it.row, col: it.col })
                              }
                            }}
                            className="rf-btn sm ghost"
                            title={
                              isMatrixlessLpf
                                ? '平面低通不适用耦合矩阵参数扫描'
                                : sweepBusy
                                  ? '参数扫描计算中，请稍候...'
                                  : '一键将此参数送入下方参数扫描曲线族'
                            }
                          >
                            扫描 <ArrowRight className="w-2.5 h-2.5" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Bottom Half: Interactive Parametric Sweep Family */}
      <section className="rf-panel">
        <div className="rf-ph flex-wrap gap-2">
          <SlidersHorizontal className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
          <b>参数扫描叠加 (Parametric Sweep)</b>

          <div className="rf-seg ml-1">
            <button
              type="button"
              onClick={() => setSweepMode('matrix_entry')}
              className={sweepMode === 'matrix_entry' ? 'on' : ''}
            >
              耦合矩阵元
            </button>
            <button
              type="button"
              onClick={() => setSweepMode('unloaded_q')}
              className={sweepMode === 'unloaded_q' ? 'on' : ''}
            >
              无载 Qu 扫描
            </button>
          </div>

          {sweepMode === 'matrix_entry' ? (
            <>
              <select
                value={`${sweepRow},${sweepCol}`}
                onChange={(e) => {
                  const [r, c] = e.target.value.split(',').map(Number)
                  setSweepRow(r)
                  setSweepCol(c)
                }}
                className="rf-inp sm max-w-[220px]"
              >
                {matrixEntries.map((ent) => (
                  <option key={ent.key} value={ent.key}>
                    {ent.label}
                  </option>
                ))}
              </select>
              {sweepRow === sweepCol ? (
                <label className="inline-flex items-center gap-1 text-[11px]" style={{ color: 'var(--t2)' }}>
                  ±
                  <NumericInput
                    min={0.1}
                    max={500}
                    step={0.5}
                    precision={2}
                    value={freqSpanMhz}
                    onChange={setFreqSpanMhz}
                    className="rf-inp sm w-14 text-right rf-mono"
                  />
                  MHz
                </label>
              ) : (
                <label className="inline-flex items-center gap-1 text-[11px]" style={{ color: 'var(--t2)' }}>
                  ±
                  <NumericInput
                    min={1}
                    max={50}
                    step={1}
                    precision={1}
                    value={spanPct}
                    onChange={setSpanPct}
                    className="rf-inp sm w-14 text-right rf-mono"
                  />
                  %
                </label>
              )}
            </>
          ) : (
            <div className="inline-flex items-center gap-1.5 text-[11px]" style={{ color: 'var(--t2)' }}>
              Qu:
              <NumericInput
                min={51}
                max={100000}
                step={100}
                integer
                value={qMin}
                onChange={setQMin}
                className="rf-inp sm w-16 text-right rf-mono"
              />
              ~
              <NumericInput
                min={52}
                max={100000}
                step={500}
                integer
                value={qMax}
                onChange={setQMax}
                className="rf-inp sm w-16 text-right rf-mono"
              />
            </div>
          )}

          <select
            value={numSteps}
            onChange={(e) => setNumSteps(Number(e.target.value))}
            className="rf-inp sm w-20"
          >
            <option value={5}>5 步</option>
            <option value={7}>7 步</option>
            <option value={9}>9 步</option>
          </select>

          <div className="rf-seg">
            <button type="button" onClick={() => setSweepPlotParam('s11')} className={sweepPlotParam === 's11' ? 'on' : ''}>
              S11
            </button>
            <button type="button" onClick={() => setSweepPlotParam('s21')} className={sweepPlotParam === 's21' ? 'on' : ''}>
              S21
            </button>
          </div>

          <button
            type="button"
            disabled={sweepBusy || !activeMatrix || isMatrixlessLpf || Boolean(sweepValidationErr)}
            title={
              isMatrixlessLpf
                ? '平面低通不适用耦合矩阵参数扫描'
                : sweepValidationErr ?? undefined
            }
            onClick={() => void runSweep()}
            className="rf-btn sm pri ml-auto"
          >
            {sweepBusy ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Play className="w-3 h-3 fill-current" />
            )}{' '}
            {sweepBusy ? '扫描中...' : '运行扫描'}
          </button>
          {sweepBusy && (
            <button
              type="button"
              onClick={cancelSweep}
              className="rf-btn sm danger"
              title="立即取消正在运行的参数扫描"
            >
              <X className="w-3 h-3" /> 取消
            </button>
          )}
        </div>

        {sweepValidationErr && <div className="rf-banner bad m-2">{sweepValidationErr}</div>}
        {sweepErr && sweepErr !== sweepValidationErr && (
          <div className="rf-banner bad m-2">{sweepErr}</div>
        )}

        <div className="p-2 space-y-2">
          <div className="h-[250px] rounded border p-1" style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}>
            {sweepData ? (
              <EChartBox option={sweepOption} className="w-full h-full" />
            ) : (
              <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
                点击「运行扫描」绘制多组参数叠加曲线族
              </div>
            )}
          </div>

          {sweepData && (
            <div className="overflow-x-auto">
              <table className="rf-tbl compact w-full">
                <thead>
                  <tr>
                    <th>扫描点 ({sweepData.param_label})</th>
                    <th className="n">通带最小 RL (dB)</th>
                    <th className="n">中心插损 IL (dB)</th>
                  </tr>
                </thead>
                <tbody>
                  {sweepData.traces.map((tr) => (
                    <tr key={tr.step_index} className={tr.is_nominal ? 'hl' : ''}>
                      <td className="rf-mono font-medium">
                        {tr.label} {tr.is_nominal && <span className="rf-tag ok ml-1">标称</span>}
                      </td>
                      <td
                        className="n rf-mono font-semibold"
                        style={{
                          color:
                            Number.isFinite(tr.passband_rl_db) &&
                            tr.passband_rl_db >= spec.return_loss_db - 0.5
                              ? 'var(--ok)'
                              : 'var(--wa)',
                        }}
                      >
                        {Number.isFinite(tr.passband_rl_db) ? `${tr.passband_rl_db.toFixed(2)} dB` : '—'}
                      </td>
                      <td className="n rf-mono">
                        {Number.isFinite(tr.il_at_f0_db) ? `${tr.il_at_f0_db.toFixed(3)} dB` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
