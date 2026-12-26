import { useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import {
  Activity,
  Check,
  ChevronDown,
  ChevronRight,
  Layers,
  Play,
  Plus,
  Scissors,
  Star,
  Trash2,
  Upload,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { postJsonEnvelope } from '../../lib/apiClient'
import { adaptTraceSwatchColor } from '../../lib/chartTheme'
import { evaluateMasks } from '../../lib/rfMetrics'
import { useFilterStore } from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'

interface TdGatePreviewData {
  freq_mhz: number[]
  raw_s11_db: number[]
  raw_s21_db: number[]
  gated_s11_db: number[]
  gated_s21_db: number[]
  time_ns: number[]
  h11_raw_db: number[]
  h21_raw_db: number[]
  h11_gated_db: number[]
  h21_gated_db: number[]
  gate_start_ns: number
  gate_stop_ns: number
  suggested_start_ns: number
  suggested_stop_ns: number
  time_resolution_ns: number
  max_unambiguous_ns: number
  gated_s2p_text: string
}

interface CompareTrace {
  id: string
  name: string
  color: string
  visible: boolean
  freqMhz: number[]
  s11Db: number[]
  s21Db: number[]
}

const COMPARE_COLORS = ['#38bdf8', '#fb923c', '#34d399', '#a78bfa', '#fb7185', '#fbbf24', '#2dd4bf']

function parseS2pQuick(text: string): { freqMhz: number[]; s11Db: number[]; s21Db: number[] } | null {
  let scaleMhz = 1000.0
  let fmt: 'DB' | 'MA' | 'RI' = 'RI'
  const nums: number[] = []
  for (const rawLine of text.split(/\r?\n/)) {
    const clean = rawLine.split('!')[0].trim()
    if (!clean) continue
    // Skip Touchstone v2.0 keyword metadata lines ([Version], [Number of Ports], [Network Data], etc.)
    if (clean.startsWith('[')) continue
    if (clean.startsWith('#')) {
      for (const tok of clean.slice(1).trim().toUpperCase().split(/\s+/)) {
        if (tok === 'HZ') scaleMhz = 1e-6
        else if (tok === 'KHZ') scaleMhz = 1e-3
        else if (tok === 'MHZ') scaleMhz = 1.0
        else if (tok === 'GHZ') scaleMhz = 1000.0
        else if (tok === 'DB' || tok === 'MA' || tok === 'RI') fmt = tok
      }
      continue
    }
    for (const part of clean.split(/\s+/)) {
      const n = Number(part)
      if (Number.isFinite(n)) nums.push(n)
    }
  }
  const toDb = (a: number, b: number) => {
    if (fmt === 'DB') return a
    if (fmt === 'MA') return 20 * Math.log10(Math.max(Math.abs(a), 1e-12))
    return 20 * Math.log10(Math.max(Math.hypot(a, b), 1e-12))
  }
  const freqMhz: number[] = []
  const s11Db: number[] = []
  const s21Db: number[] = []
  let prevFreq = -Infinity
  for (let i = 0; i + 9 <= nums.length; i += 9) {
    const fMhz = Number((nums[i] * scaleMhz).toFixed(4))
    // Stop at Touchstone v1 trailing noise-parameter block where frequency restarts lower
    if (freqMhz.length > 0 && fMhz < prevFreq) break
    prevFreq = fMhz
    freqMhz.push(fMhz)
    s11Db.push(Number(toDb(nums[i + 1], nums[i + 2]).toFixed(3)))
    s21Db.push(Number(toDb(nums[i + 3], nums[i + 4]).toFixed(3)))
  }
  return freqMhz.length >= 5 ? { freqMhz, s11Db, s21Db } : null
}

function interpArray(srcX: number[], srcY: number[], targetX: number[]): number[] {
  const out: number[] = new Array(targetX.length)
  const n = srcX.length
  let j = 0
  for (let i = 0; i < targetX.length; i++) {
    const x = targetX[i]
    if (x <= srcX[0]) {
      out[i] = srcY[0]
      continue
    }
    if (x >= srcX[n - 1]) {
      out[i] = srcY[n - 1]
      continue
    }
    while (j + 1 < n && srcX[j + 1] < x) j++
    const span = srcX[j + 1] - srcX[j]
    const t = span > 1e-12 ? (x - srcX[j]) / span : 0
    out[i] = srcY[j] + t * (srcY[j + 1] - srcY[j])
  }
  return out
}

export function MultiTraceAndGatingCard() {
  const { spec, response, masks, cmeS2pText, cmeSourceLabel, projectImportNonce, setCmeState, notify, theme } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      response: s.response,
      masks: s.masks,
      cmeS2pText: s.cmeS2pText,
      cmeSourceLabel: s.cmeSourceLabel,
      projectImportNonce: s.projectImportNonce,
      setCmeState: s.setCmeState,
      notify: s.notify,
      theme: s.theme,
    })),
  )

  const [expanded, setExpanded] = useState<boolean>(true)
  const [activeTool, setActiveTool] = useState<'gating' | 'compare'>('compare')

  // --- Time-Domain Gating state ---
  const [gateStartText, setGateStartText] = useState<string>('')
  const [gateStopText, setGateStopText] = useState<string>('')
  const [gateBusy, setGateBusy] = useState<boolean>(false)
  const [gateErr, setGateErr] = useState<string | null>(null)
  const [gateData, setGateData] = useState<TdGatePreviewData | null>(null)
  const gateAbortRef = useRef<AbortController | null>(null)
  const gateEpochRef = useRef<number>(0)
  const prevImportNonceRef = useRef<number>(projectImportNonce)

  useEffect(() => {
    if (projectImportNonce === prevImportNonceRef.current) return
    prevImportNonceRef.current = projectImportNonce
    setTraces([])
    setRefTraceId(null)
  }, [projectImportNonce])

  useEffect(() => {
    return () => {
      gateEpochRef.current += 1
      gateAbortRef.current?.abort()
    }
  }, [])

  // Clear stale gated S2P preview & custom window bounds whenever CME source S2P text changes
  useEffect(() => {
    gateAbortRef.current?.abort()
    gateAbortRef.current = null
    gateEpochRef.current += 1
    setGateBusy(false)
    setGateData(null)
    setGateErr(null)
    setGateStartText('')
    setGateStopText('')
  }, [cmeS2pText])

  const parsedGate = useMemo(() => {
    const sTrim = gateStartText.trim()
    const eTrim = gateStopText.trim()
    const startVal = sTrim === '' ? null : Number(sTrim)
    const stopVal = eTrim === '' ? null : Number(eTrim)
    let validationErr: string | null = null
    if (startVal !== null && !Number.isFinite(startVal)) {
      validationErr = '门控起点必须为有效数字'
    } else if (stopVal !== null && !Number.isFinite(stopVal)) {
      validationErr = '门控终点必须为有效数字'
    } else if ((startVal === null) !== (stopVal === null)) {
      validationErr = '请同时填写门控起点与终点，或均留空使用自动门控'
    } else if (startVal !== null && stopVal !== null) {
      if (startVal < -500 || startVal > 2000 || stopVal < -400 || stopVal > 5000) {
        validationErr = '门控窗口超出允许范围（起点 -500~2000 ns，终点 -400~5000 ns）'
      } else if (startVal >= stopVal) {
        validationErr = `门控起点 (${startVal} ns) 必须严格小于终点 (${stopVal} ns)`
      }
    }
    return { startVal, stopVal, validationErr, isAuto: startVal === null && stopVal === null }
  }, [gateStartText, gateStopText])

  // --- Multi-Trace Compare state ---
  const [traces, setTraces] = useState<CompareTrace[]>([])
  const [refTraceId, setRefTraceId] = useState<string | null>(null)
  const [compareParam, setCompareParam] = useState<'s11' | 's21'>('s11')
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const runGatePreview = async (useAuto = false) => {
    if (!cmeS2pText.trim()) {
      setGateErr('请先在上方加载或生成一段 .s2p 实测/仿真数据。')
      return
    }
    if (!useAuto && parsedGate.validationErr) {
      setGateErr(parsedGate.validationErr)
      return
    }
    gateAbortRef.current?.abort()
    const controller = new AbortController()
    gateAbortRef.current = controller
    const reqEpoch = ++gateEpochRef.current
    setGateBusy(true)
    setGateErr(null)
    try {
      const { data: d } = await postJsonEnvelope<TdGatePreviewData>(
        '/api/v1/extract/td-gate-preview',
        {
          s2p_text: cmeS2pText,
          gate_start_ns: useAuto ? null : parsedGate.startVal,
          gate_stop_ns: useAuto ? null : parsedGate.stopVal,
        },
        { signal: controller.signal, fallbackError: '时域门控预览失败', timeoutMs: 30_000 },
      )
      if (controller.signal.aborted || reqEpoch !== gateEpochRef.current) return
      setGateData(d)
      if (useAuto || parsedGate.isAuto) {
        setGateStartText(String(Number(d.gate_start_ns.toFixed(2))))
        setGateStopText(String(Number(d.gate_stop_ns.toFixed(2))))
      }
    } catch (e) {
      if (
        controller.signal.aborted ||
        reqEpoch !== gateEpochRef.current ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      setGateErr(e instanceof Error ? e.message : '时域门控预览失败')
    } finally {
      if (gateAbortRef.current === controller) {
        gateAbortRef.current = null
      }
      if (reqEpoch === gateEpochRef.current) {
        setGateBusy(false)
      }
    }
  }

  const handleApplyGatedToCme = () => {
    if (!gateData?.gated_s2p_text) return
    setCmeState({
      s2pText: gateData.gated_s2p_text,
      sourceLabel: `${cmeSourceLabel} [TD门控 ${gateData.gate_start_ns}~${gateData.gate_stop_ns}ns]`,
      result: null,
    })
    notify(
      'success',
      '已应用时域门控 S2P',
      `已剥离窗口外夹具反射 (${gateData.gate_start_ns} ~ ${gateData.gate_stop_ns} ns)，可直接点击上方运行 CME 提取`,
    )
  }

  const addTrace = (name: string, freqMhz: number[], s11Db: number[], s21Db: number[]) => {
    const id = `tr_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`
    setTraces((prev) => {
      const color = COMPARE_COLORS[prev.length % COMPARE_COLORS.length]
      return [...prev, { id, name, color, visible: true, freqMhz, s11Db, s21Db }]
    })
    setRefTraceId((cur) => cur ?? id)
  }

  const handlePinGolden = () => {
    if (!response) {
      notify('warning', '尚未生成理想综合曲线')
      return
    }
    addTrace(
      `理想综合 (${spec.name || 'Golden'})`,
      response.freq_mhz,
      response.s11_db,
      response.s21_db,
    )
  }

  const handlePinCurrentS2p = () => {
    if (!cmeS2pText.trim()) {
      notify('warning', '当前 Stage ④ 尚未加载 .s2p')
      return
    }
    const parsed = parseS2pQuick(cmeS2pText)
    if (!parsed) {
      notify('error', '无法解析当前 S2P 文本')
      return
    }
    addTrace(cmeSourceLabel || '当前 S2P', parsed.freqMhz, parsed.s11Db, parsed.s21Db)
  }

  const handleUploadFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    for (const f of Array.from(files)) {
      try {
        const txt = await f.text()
        const parsed = parseS2pQuick(txt)
        if (parsed) {
          addTrace(f.name, parsed.freqMhz, parsed.s11Db, parsed.s21Db)
        } else {
          notify('warning', `跳过无法解析的文件: ${f.name}`)
        }
      } catch (e) {
        notify('error', `读取文件失败: ${f.name}`, e instanceof Error ? e.message : String(e))
      }
    }
  }

  const activeRef = useMemo(
    () => traces.find((t) => t.id === refTraceId) ?? traces[0] ?? null,
    [traces, refTraceId],
  )

  const traceStats = useMemo(() => {
    const fLow =
      spec.filter_type === 'lowpass' ? 0 : spec.center_freq_mhz - spec.bandwidth_mhz * 0.48
    const fHigh =
      spec.filter_type === 'lowpass'
        ? spec.bandwidth_mhz * 0.96
        : spec.center_freq_mhz + spec.bandwidth_mhz * 0.48

    return traces.map((tr) => {
      let maxS11 = -Infinity
      let ilCenter: number | null = null
      let bestDist = Infinity
      const targetCenter = spec.filter_type === 'lowpass' ? 0 : spec.center_freq_mhz
      for (let i = 0; i < tr.freqMhz.length; i++) {
        const f = tr.freqMhz[i]
        if (f >= fLow && f <= fHigh && tr.s11Db[i] > maxS11) {
          maxS11 = tr.s11Db[i]
        }
        const d = Math.abs(f - targetCenter)
        if (d < bestDist) {
          bestDist = d
          ilCenter = -tr.s21Db[i]
        }
      }

      let rmsDeltaS11: number | null = null
      if (activeRef && activeRef.id !== tr.id) {
        const refS11OnTr = interpArray(activeRef.freqMhz, activeRef.s11Db, tr.freqMhz)
        let sq = 0
        let cnt = 0
        for (let i = 0; i < tr.freqMhz.length; i++) {
          if (tr.freqMhz[i] >= fLow && tr.freqMhz[i] <= fHigh) {
            const diff = tr.s11Db[i] - refS11OnTr[i]
            sq += diff * diff
            cnt++
          }
        }
        if (cnt > 0) rmsDeltaS11 = Math.sqrt(sq / cnt)
      }

      const maskRes = evaluateMasks(
        {
          freq_mhz: tr.freqMhz,
          omega_norm: tr.freqMhz.map(() => 0),
          s11_db: tr.s11Db,
          s21_db: tr.s21Db,
          s22_db: tr.s11Db,
          s11_re: [],
          s11_im: [],
          s21_re: [],
          s21_im: [],
          s11_phase_deg: [],
          s21_phase_deg: [],
          group_delay_ns: [],
        },
        masks,
      )

      return {
        id: tr.id,
        passbandRlDb: Number.isFinite(maxS11) && maxS11 > -200 ? -maxS11 : null,
        ilCenterDb: ilCenter !== null ? Math.max(0, ilCenter) : null,
        rmsDeltaS11,
        maskStatus: maskRes?.overall ?? null,
      }
    })
  }, [traces, activeRef, spec.filter_type, spec.center_freq_mhz, spec.bandwidth_mhz, masks])

  const tdImpulseOption = useMemo<EChartsOption>(() => {
    if (!gateData) return {}
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5, fontFamily: 'monospace' },
      },
      legend: { top: 0, textStyle: { color: '#94a3b8', fontSize: 10 } },
      grid: { left: 46, right: 14, top: 28, bottom: 26 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'ns',
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -90,
        max: 5,
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        {
          name: '原始 |h11(t)|',
          type: 'line',
          showSymbol: false,
          data: gateData.time_ns.map((t, i) => [Number(t.toFixed(2)), Number(gateData.h11_raw_db[i].toFixed(2))]),
          lineStyle: { color: '#94a3b8', width: 1.2, type: 'dashed' },
          markArea: {
            silent: true,
            data: [
              [
                {
                  name: `门控窗 ${gateData.gate_start_ns}~${gateData.gate_stop_ns}ns`,
                  xAxis: gateData.gate_start_ns,
                  itemStyle: { color: 'rgba(56, 189, 248, 0.12)' },
                  label: { color: '#38bdf8', fontSize: 9.5, position: 'insideTop' },
                },
                { xAxis: gateData.gate_stop_ns },
              ],
            ] as never,
          },
        },
        {
          name: '门控后 |h11(t)|',
          type: 'line',
          showSymbol: false,
          data: gateData.time_ns.map((t, i) => [Number(t.toFixed(2)), Number(gateData.h11_gated_db[i].toFixed(2))]),
          lineStyle: { color: '#38bdf8', width: 2 },
        },
        {
          name: '原始 |h21(t)|',
          type: 'line',
          showSymbol: false,
          data: gateData.time_ns.map((t, i) => [Number(t.toFixed(2)), Number(gateData.h21_raw_db[i].toFixed(2))]),
          lineStyle: { color: '#fbbf24', width: 1.4 },
        },
      ],
    }
  }, [gateData])

  const tdFreqOption = useMemo<EChartsOption>(() => {
    if (!gateData) return {}
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5, fontFamily: 'monospace' },
      },
      legend: { top: 0, textStyle: { color: '#94a3b8', fontSize: 10 } },
      grid: { left: 46, right: 14, top: 28, bottom: 26 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -60,
        max: 2,
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        {
          name: '原始 S11',
          type: 'line',
          showSymbol: false,
          data: gateData.freq_mhz.map((f, i) => [Number(f.toFixed(2)), Number(gateData.raw_s11_db[i].toFixed(2))]),
          lineStyle: { color: '#94a3b8', width: 1.3, type: 'dashed' },
        },
        {
          name: '门控 S11',
          type: 'line',
          showSymbol: false,
          data: gateData.freq_mhz.map((f, i) => [Number(f.toFixed(2)), Number(gateData.gated_s11_db[i].toFixed(2))]),
          lineStyle: { color: '#38bdf8', width: 2 },
        },
        {
          name: '门控 S21',
          type: 'line',
          showSymbol: false,
          data: gateData.freq_mhz.map((f, i) => [Number(f.toFixed(2)), Number(gateData.gated_s21_db[i].toFixed(2))]),
          lineStyle: { color: '#fb923c', width: 1.8 },
        },
      ],
    }
  }, [gateData])

  const compareOverlayOption = useMemo<EChartsOption>(() => {
    const visible = traces.filter((t) => t.visible)
    if (visible.length === 0) return {}
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5, fontFamily: 'monospace' },
      },
      legend: { top: 0, type: 'scroll', textStyle: { color: '#94a3b8', fontSize: 10 } },
      grid: { left: 46, right: 14, top: 28, bottom: 26 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: compareParam === 's11' ? -50 : -80,
        max: 2,
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: visible.map((tr) => {
        const yArr = compareParam === 's11' ? tr.s11Db : tr.s21Db
        const isRef = activeRef?.id === tr.id
        return {
          name: `${tr.name}${isRef ? ' [REF]' : ''}`,
          type: 'line' as const,
          showSymbol: false,
          data: tr.freqMhz.map((f, i) => [Number(f.toFixed(2)), Number(yArr[i].toFixed(2))]),
          lineStyle: {
            color: tr.color,
            width: isRef ? 2.4 : 1.7,
            type: isRef ? ('solid' as const) : ('solid' as const),
          },
        }
      }),
    }
  }, [traces, compareParam, activeRef])

  const compareResidualOption = useMemo<EChartsOption>(() => {
    if (!activeRef) return {}
    const others = traces.filter((t) => t.visible && t.id !== activeRef.id)
    if (others.length === 0) return {}
    const refY = compareParam === 's11' ? activeRef.s11Db : activeRef.s21Db
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5, fontFamily: 'monospace' },
      },
      legend: { top: 0, type: 'scroll', textStyle: { color: '#94a3b8', fontSize: 10 } },
      grid: { left: 46, right: 14, top: 28, bottom: 26 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: `Δ${compareParam.toUpperCase()} dB`,
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: others.map((tr) => {
        const yArr = compareParam === 's11' ? tr.s11Db : tr.s21Db
        const refOnTr = interpArray(activeRef.freqMhz, refY, tr.freqMhz)
        return {
          name: `${tr.name} − REF`,
          type: 'line' as const,
          showSymbol: false,
          data: tr.freqMhz.map((f, i) => [Number(f.toFixed(2)), Number((yArr[i] - refOnTr[i]).toFixed(2))]),
          lineStyle: { color: tr.color, width: 1.6 },
        }
      }),
    }
  }, [traces, activeRef, compareParam])

  return (
    <section
      className="rounded-lg border overflow-hidden text-xs"
      style={{ background: 'var(--s1)', borderColor: 'var(--ln2)' }}
    >
      <div
        className="flex flex-wrap items-center gap-2 px-3 py-2 border-b"
        style={{ background: 'var(--s2)', borderColor: 'var(--ln)' }}
      >
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="inline-flex items-center gap-1 font-semibold cursor-pointer"
          style={{ color: 'var(--t0)' }}
        >
          {expanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
          <Layers className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
          <span>多曲线叠加对比工作台 &amp; VNA 时域门控去夹具</span>
        </button>

        <div className="rf-seg ml-1">
          <button
            type="button"
            onClick={() => {
              setExpanded(true)
              setActiveTool('compare')
            }}
            className={activeTool === 'compare' ? 'on' : ''}
          >
            <Activity className="w-3 h-3" /> 多曲线对比 ({traces.length})
          </button>
          <button
            type="button"
            onClick={() => {
              setExpanded(true)
              setActiveTool('gating')
            }}
            className={activeTool === 'gating' ? 'on' : ''}
          >
            <Scissors className="w-3 h-3" /> 时域门控去夹具
          </button>
        </div>
      </div>

      {expanded && activeTool === 'gating' && (
        <div className="p-2.5 space-y-2.5">
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
              门控起点
              <input
                type="text"
                inputMode="decimal"
                value={gateStartText}
                onChange={(e) => setGateStartText(e.target.value)}
                placeholder="自动 (如 -10)"
                aria-label="门控起点 (ns)"
                className="rf-inp sm w-24 text-right rf-mono"
                style={parsedGate.validationErr ? { borderColor: 'var(--er)' } : undefined}
              />
              ns
            </label>
            <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
              门控终点
              <input
                type="text"
                inputMode="decimal"
                value={gateStopText}
                onChange={(e) => setGateStopText(e.target.value)}
                placeholder="自动 (如 80)"
                aria-label="门控终点 (ns)"
                className="rf-inp sm w-24 text-right rf-mono"
                style={parsedGate.validationErr ? { borderColor: 'var(--er)' } : undefined}
              />
              ns
            </label>
            {parsedGate.isAuto && (
              <span className="rf-tag cy text-[10px]" title="当前起止时间未指定，点击预览将按主脉冲自动估算">
                自动门控
              </span>
            )}
            {!parsedGate.isAuto && (
              <button
                type="button"
                onClick={() => {
                  setGateStartText('')
                  setGateStopText('')
                  setGateErr(null)
                }}
                className="rf-btn sm ghost"
                title="清空手动起止值，恢复自动估算门控窗"
              >
                重置自动
              </button>
            )}
            <button
              type="button"
              disabled={gateBusy || !cmeS2pText.trim()}
              onClick={() => void runGatePreview(true)}
              className="rf-btn sm ghost"
              title={!cmeS2pText.trim() ? '请先加载或生成 .s2p 数据' : '按滤波器主传输脉冲自动估算最佳门控窗口'}
            >
              自动推荐门控
            </button>
            <button
              type="button"
              disabled={gateBusy || !cmeS2pText.trim() || Boolean(parsedGate.validationErr)}
              onClick={() => void runGatePreview(false)}
              className="rf-btn sm pri"
              title={
                parsedGate.validationErr
                  ? parsedGate.validationErr
                  : !cmeS2pText.trim()
                    ? '请先加载或生成 .s2p 数据'
                    : undefined
              }
            >
              <Play className="w-3 h-3 fill-current" /> {gateBusy ? '计算中...' : '预览时域门控'}
            </button>
            {gateData && (
              <button
                type="button"
                onClick={handleApplyGatedToCme}
                className="rf-btn sm ok ml-auto"
                title="用去除夹具波纹后的门控 S2P 替换当前 CME 输入数据"
              >
                <Check className="w-3 h-3" /> 应用门控 S2P 到 CME 提取
              </button>
            )}
          </div>

          {parsedGate.validationErr && <div className="rf-banner bad">{parsedGate.validationErr}</div>}
          {gateErr && gateErr !== parsedGate.validationErr && <div className="rf-banner bad">{gateErr}</div>}

          {gateData ? (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-2">
              <div className="rf-panel">
                <div className="rf-ph">
                  <b>时域脉冲响应 |h11(t)| / |h21(t)|（高亮为保留门控窗）</b>
                  <span className="rf-tag cy rf-mono ml-auto">Δt={gateData.time_resolution_ns}ns</span>
                </div>
                <div className="h-[220px] p-1" style={{ background: 'var(--s0)' }}>
                  <EChartBox option={tdImpulseOption} className="w-full h-full" />
                </div>
              </div>
              <div className="rf-panel">
                <div className="rf-ph">
                  <b>频域效果对比（原始波纹 vs 门控净化后）</b>
                </div>
                <div className="h-[220px] p-1" style={{ background: 'var(--s0)' }}>
                  <EChartBox option={tdFreqOption} className="w-full h-full" />
                </div>
              </div>
            </div>
          ) : (
            <div className="text-[11px] py-3 text-center" style={{ color: 'var(--t3)' }}>
              点击「预览时域门控」查看当前 .s2p 的 IFFT 时域反射分布，可将窗口外的 SMA 接头与测试线缆反射干净切除后再做 CME 提取。
            </div>
          )}
        </div>
      )}

      {expanded && activeTool === 'compare' && (
        <div className="p-2.5 space-y-2.5">
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <button type="button" onClick={handlePinGolden} className="rf-btn sm acc">
              <Plus className="w-3 h-3" /> 钉入理想综合
            </button>
            <button
              type="button"
              disabled={!cmeS2pText.trim()}
              onClick={handlePinCurrentS2p}
              className="rf-btn sm ghost"
              title={!cmeS2pText.trim() ? '请先导入或同步 .s2p 数据' : '将当前 Stage ④ 加载的 .s2p 曲线钉入对比列表'}
            >
              <Plus className="w-3 h-3" /> 钉入当前 S2P
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="rf-btn sm pri"
            >
              <Upload className="w-3 h-3" /> 导入多条 .s2p 对比
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".s2p,.txt"
              multiple
              className="hidden"
              onChange={(e) => {
                void handleUploadFiles(e.target.files)
                e.target.value = ''
              }}
            />

            <div className="rf-seg ml-auto">
              <button
                type="button"
                onClick={() => setCompareParam('s11')}
                className={compareParam === 's11' ? 'on' : ''}
              >
                对比 S11
              </button>
              <button
                type="button"
                onClick={() => setCompareParam('s21')}
                className={compareParam === 's21' ? 'on' : ''}
              >
                对比 S21
              </button>
            </div>
            {traces.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setTraces([])
                  setRefTraceId(null)
                }}
                className="rf-btn sm ghost"
              >
                <Trash2 className="w-3 h-3" /> 清空
              </button>
            )}
          </div>

          {traces.length === 0 ? (
            <div
              className="rounded border border-dashed py-5 text-center text-[11px]"
              style={{ borderColor: 'var(--ln2)', color: 'var(--t3)' }}
            >
              支持同时叠加对比「理想综合 / HFSS 全波 / 实测初态 / 调谐终态 / 高低温测试」多条曲线，并自动生成相对 REF 的残差曲线与指标判分表。
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-2">
                <div className="rf-panel">
                  <div className="rf-ph">
                    <b>多曲线 {compareParam.toUpperCase()} 叠加对比</b>
                  </div>
                  <div className="h-[220px] p-1" style={{ background: 'var(--s0)' }}>
                    <EChartBox option={compareOverlayOption} className="w-full h-full" />
                  </div>
                </div>
                <div className="rf-panel">
                  <div className="rf-ph">
                    <b>相对基准 REF 的残差 Δ{compareParam.toUpperCase()} (dB)</b>
                    {activeRef && <span className="rf-tag cy ml-auto">REF: {activeRef.name}</span>}
                  </div>
                  <div className="h-[220px] p-1" style={{ background: 'var(--s0)' }}>
                    {traces.filter((t) => t.visible).length >= 2 ? (
                      <EChartBox option={compareResidualOption} className="w-full h-full" />
                    ) : (
                      <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
                        添加 ≥ 2 条可见曲线后自动绘制残差分布
                      </div>
                    )}
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="rf-tbl compact w-full">
                  <thead>
                    <tr>
                      <th className="w-8 text-center">REF</th>
                      <th className="w-8 text-center">显隐</th>
                      <th>曲线名称</th>
                      <th className="n">通带最差 RL</th>
                      <th className="n">中心 IL</th>
                      <th className="n">ΔS11 RMS (vs REF)</th>
                      <th>指标掩模</th>
                      <th className="w-8" />
                    </tr>
                  </thead>
                  <tbody>
                    {traces.map((tr, idx) => {
                      const st = traceStats[idx]
                      const isRef = activeRef?.id === tr.id
                      return (
                        <tr key={tr.id} className={isRef ? 'hl' : ''}>
                          <td className="text-center">
                            <button
                              type="button"
                              onClick={() => setRefTraceId(tr.id)}
                              className="cursor-pointer"
                              style={{ color: isRef ? 'var(--wa)' : 'var(--t4)' }}
                              title="设为残差对比基准 REF"
                            >
                              <Star className={`w-3 h-3 ${isRef ? 'fill-current' : ''}`} />
                            </button>
                          </td>
                          <td className="text-center">
                            <input
                              type="checkbox"
                              checked={tr.visible}
                              onChange={() =>
                                setTraces((prev) =>
                                  prev.map((x) => (x.id === tr.id ? { ...x, visible: !x.visible } : x)),
                                )
                              }
                              className="accent-cyan-500"
                            />
                          </td>
                          <td>
                            <span className="inline-flex items-center gap-1.5 font-medium" style={{ color: 'var(--t0)' }}>
                              <span
                                className="w-2.5 h-0.5 inline-block"
                                style={{ background: adaptTraceSwatchColor(tr.color, theme) }}
                              />
                              {tr.name}
                            </span>
                          </td>
                          <td className="n rf-mono">
                            {st?.passbandRlDb != null ? `${st.passbandRlDb.toFixed(2)} dB` : '—'}
                          </td>
                          <td className="n rf-mono">
                            {st?.ilCenterDb != null ? `${st.ilCenterDb.toFixed(2)} dB` : '—'}
                          </td>
                          <td className="n rf-mono">
                            {isRef ? 'REF' : st?.rmsDeltaS11 != null ? `${st.rmsDeltaS11.toFixed(2)} dB` : '—'}
                          </td>
                          <td>
                            {st?.maskStatus ? (
                              <span
                                className={`rf-tag ${
                                  st.maskStatus === 'pass' ? 'ok' : st.maskStatus === 'fail' ? 'er' : 'am'
                                }`}
                              >
                                {st.maskStatus === 'pass'
                                  ? '通过'
                                  : st.maskStatus === 'fail'
                                    ? '未通过'
                                    : '临界'}
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>
                          <td className="text-center">
                            <button
                              type="button"
                              onClick={() => setTraces((prev) => prev.filter((x) => x.id !== tr.id))}
                              className="opacity-65 hover:opacity-100 cursor-pointer"
                              title="移除此对比曲线"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}
    </section>
  )
}
