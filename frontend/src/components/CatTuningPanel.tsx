import { useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { AlertTriangle, Check, CheckCircle2, Download, FastForward, Loader2, Network, Play, RotateCcw, RotateCw, Save, Send, ShieldCheck, SlidersHorizontal, Square, StepForward, Undo2, Upload } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope, postJsonEnvelope } from '../lib/apiClient'
import { computeCatDesignSignature } from '../lib/catDesignSignature'
import { downloadTextBlob } from '../lib/download'
import { isPlanarLpfKind } from '../lib/payloads/planarAndWaveguidePayload'
import { useFilterStore } from '../store/useFilterStore'
import { EChartBox } from './EChartBox'
import { NumericInput } from './NumericInput'
import { SplitResizer, useContainerWidth, useResizablePane } from './ui/SplitResizer'

interface ScrewGuidance {
  screw_id: string
  kind: 'resonator' | 'coupling'
  label: string
  error_display: string
  recommended_turns: number
  recommended_mm?: number
  screw_spec?: string
  thread_pitch_mm?: number
  action_text?: string
  direction: 'cw' | 'ccw' | 'aligned'
  priority: number
  in_tolerance: boolean
  limit_hit?: 'min' | 'max' | null
}

interface CatHistoryItem {
  step: number
  passband_rl_db: number
  matrix_error_norm: number
  max_freq_error_mhz: number
  max_coupling_error_pct: number
  selected_group: string
  frame_latency_ms: number
  converged: boolean
}

interface VnaDialectInfo {
  vendor_id: string
  display_name: string
  supports_s22: boolean
}

interface CatSessionData {
  session_id: string
  device_resource?: string
  vna_dialect?: string
  is_virtual?: boolean
  supports_s22?: boolean
  can_undo?: boolean
  best_step?: number | null
  best_rl_db?: number | null
  tracked_screw_positions?: Record<string, number>
  reverse_turns?: Record<string, number>
  calibration_active?: boolean | null
  sweep_points?: number
  binary_real64?: boolean
  deembed_active?: boolean
  port1_delay_ps?: number
  port2_delay_ps?: number
  step: number
  strategy: 'grouped_benefit' | 'linear_slope'
  target_rl_db: number
  frame_latency_ms: number
  selected_group: string
  current_passband_rl_db: number
  predicted_next_rl_db: number
  matrix_error_norm: number
  max_freq_error_mhz: number
  max_coupling_error_pct: number
  converged: boolean
  freq_mhz: number[]
  measured_s11_db: number[]
  measured_s21_db: number[]
  ideal_s11_db: number[]
  ideal_s21_db: number[]
  guidance: ScrewGuidance[]
  history: CatHistoryItem[]
}

function RadialRlGauge({
  val,
  target,
  max = 28,
}: {
  val: number
  target: number
  max?: number
}) {
  const W = 224
  const H = 138
  const cx = 112
  const cy = 112
  const R = 86
  const clampVal = (v: number) => Math.max(0, Math.min(max, v))
  const ang = (v: number) => Math.PI + (clampVal(v) / max) * Math.PI
  const pt = (a: number, r: number): [number, number] => [cx + r * Math.cos(a), cy + r * Math.sin(a)]
  const arc = (v0: number, v1: number, r: number) => {
    const p0 = pt(ang(v0), r)
    const p1 = pt(ang(v1), r)
    return `M${p0[0].toFixed(1)},${p0[1].toFixed(1)}A${r},${r} 0 0 1 ${p1[0].toFixed(1)},${p1[1].toFixed(1)}`
  }
  const ok = val >= target
  const color = ok ? 'var(--ok)' : val >= target - 4 ? 'var(--wa)' : 'var(--er)'
  const tp = pt(ang(target), R + 8)
  const tq = pt(ang(target), R - 12)
  const ticks = [0, 5, 10, 15, 20, 25]

  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} className="mx-auto block">
      <path d={arc(0, max, R)} stroke="var(--ln2)" strokeWidth="11" fill="none" strokeLinecap="round" />
      {val > 0.1 && (
        <path d={arc(0, val, R)} stroke={color} strokeWidth="11" fill="none" strokeLinecap="round" />
      )}
      {ticks.map((v) => {
        const a = pt(ang(v), R - 15)
        const b = pt(ang(v), R - 20)
        const lp = pt(ang(v), R - 29)
        return (
          <g key={v}>
            <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="var(--ln3)" />
            <text
              x={lp[0]}
              y={lp[1] + 3}
              textAnchor="middle"
              fill="var(--t3)"
              fontSize="9"
              fontFamily="monospace"
            >
              {v}
            </text>
          </g>
        )
      })}
      <line x1={tp[0]} y1={tp[1]} x2={tq[0]} y2={tq[1]} stroke="var(--t0)" strokeWidth="2" />
      <text
        x={cx}
        y={cy - 18}
        textAnchor="middle"
        fill={color}
        fontSize="24"
        fontWeight="700"
        fontFamily="monospace"
      >
        {val.toFixed(1)}
      </text>
      <text x={cx} y={cy + 4} textAnchor="middle" fill="var(--t2)" fontSize="10.5">
        通带 RL (dB) · 目标 {target}
      </text>
    </svg>
  )
}

export function CatTuningPanel() {
  const {
    spec,
    cavityConfig,
    goldenResult,
    activeMatrix,
    activeStage,
    activeTab,
    coTuneSplitOpen,
    catSessionData,
    projectImportNonce,
    setCatSessionData,
    setCmeState,
    setActiveTab,
    clearStageStale,
    saveManagedProject,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      cavityConfig: s.cavityConfig,
      goldenResult: s.goldenResult,
      activeMatrix: s.activeMatrix,
      activeStage: s.activeStage,
      activeTab: s.activeTab,
      coTuneSplitOpen: s.coTuneSplitOpen,
      catSessionData: s.catSessionData,
      projectImportNonce: s.projectImportNonce,
      setCatSessionData: s.setCatSessionData,
      setCmeState: s.setCmeState,
      setActiveTab: s.setActiveTab,
      clearStageStale: s.clearStageStale,
      saveManagedProject: s.saveManagedProject,
      notify: s.notify,
    })),
  )
  const isCatVisible = activeStage === 'debug' && activeTab === 'cat' && !coTuneSplitOpen
  const isCatVisibleRef = useRef<boolean>(isCatVisible)
  isCatVisibleRef.current = isCatVisible
  const refMatrix = goldenResult?.matrix ?? activeMatrix
  const isCoaxial = cavityConfig.filterKind === 'coaxial_cavity'
  const isWaveguide = cavityConfig.filterKind === 'waveguide_iris'
  const isPlanarLpf = isPlanarLpfKind(cavityConfig.filterKind) || spec.filter_type === 'lowpass'

  const [devices, setDevices] = useState<Array<{ resource: string; model: string; kind?: string }>>([
    { resource: 'VIRTUAL::DETUNED_VNA::0', model: 'Virtual Physically-Detuned VNA', kind: 'virtual' },
  ])
  const [dialects, setDialects] = useState<VnaDialectInfo[]>([])
  const [selectedDevice, setSelectedDevice] = useState<string>('VIRTUAL::DETUNED_VNA::0')
  const [selectedDialect, setSelectedDialect] = useState<string>('')
  const [sweepPoints, setSweepPoints] = useState<number>(401)
  const [useBinaryReal64, setUseBinaryReal64] = useState<boolean>(true)
  const [showDeembed, setShowDeembed] = useState<boolean>(false)
  const [showTcpPanel, setShowTcpPanel] = useState<boolean>(false)
  const [tcpHost, setTcpHost] = useState<string>('192.168.1.100')
  const [tcpPort, setTcpPort] = useState<number>(5025)
  const [tcpBusy, setTcpBusy] = useState<boolean>(false)
  const [tcpProbeInfo, setTcpProbeInfo] = useState<{
    resource: string
    idn: string
    display_name: string
    vendor_id: string
    calibration_active: boolean | null
    latency_ms: number
  } | null>(null)
  const [port1DelayPs, setPort1DelayPs] = useState<number>(0)
  const [port2DelayPs, setPort2DelayPs] = useState<number>(0)
  const [fixtureLeftName, setFixtureLeftName] = useState<string | null>(null)
  const [fixtureRightName, setFixtureRightName] = useState<string | null>(null)
  const [fixtureLeftS2p, setFixtureLeftS2p] = useState<string | null>(null)
  const [fixtureRightS2p, setFixtureRightS2p] = useState<string | null>(null)
  const [strategy, setStrategy] = useState<'grouped_benefit' | 'linear_slope'>('grouped_benefit')
  const [severityPct, setSeverityPct] = useState<number>(24)
  const [targetRl, setTargetRl] = useState<number>(20)
  const [maxAutoSteps, setMaxAutoSteps] = useState<number>(10)
  const session = (catSessionData as CatSessionData | null) ?? null
  const setSession = (next: CatSessionData | null) =>
    setCatSessionData(next as unknown as Record<string, unknown> | null)
  const [connecting, setConnecting] = useState<boolean>(false)
  const [stepping, setStepping] = useState<boolean>(false)
  const [autoTuning, setAutoTuning] = useState<boolean>(false)
  const [aborting, setAborting] = useState<boolean>(false)
  const [undoBusy, setUndoBusy] = useState<boolean>(false)
  const [exportS2pBusy, setExportS2pBusy] = useState<'download' | 'cme' | null>(null)
  const [sessionExpired, setSessionExpired] = useState<boolean>(false)
  const [manualTurnsInput, setManualTurnsInput] = useState<string>('')
  const isBusy = connecting || stepping || autoTuning || aborting || undoBusy || tcpBusy
  const [err, setErr] = useState<string | null>(null)
  const sessionRef = useRef<CatSessionData | null>(session)
  sessionRef.current = session
  const activeSessionIdRef = useRef<string | null>(session?.session_id ?? null)
  activeSessionIdRef.current = session?.session_id ?? null
  const autoLoopCancelRef = useRef<boolean>(false)
  const stepAbortCtrlRef = useRef<AbortController | null>(null)
  const connectAbortCtrlRef = useRef<AbortController | null>(null)
  const auxAbortCtrlRef = useRef<AbortController | null>(null)
  const auxEpochRef = useRef<number>(0)
  const fixtureEpochRef = useRef<{ left: number; right: number }>({ left: 0, right: 0 })
  const mountedRef = useRef<boolean>(true)
  const catDesignSig = computeCatDesignSignature({
    spec,
    filterKind: cavityConfig.filterKind,
    refMatrix,
    tuningScrewDiametersByCavity: cavityConfig.tuningScrewDiametersByCavity,
    irisScrewDiametersByPair: cavityConfig.irisScrewDiametersByPair,
    tuningScrewDiameterMm: cavityConfig.tuningScrewDiameterMm,
    irisScrewDiameterMm: cavityConfig.irisScrewDiameterMm,
    projectImportNonce,
  })
  const sessionOriginSigRef = useRef<string | null>(session ? catDesignSig : null)
  const catBodyRef = useRef<HTMLDivElement | null>(null)
  const catBodyWidth = useContainerWidth(catBodyRef, 1180)
  const isCatWide = catBodyWidth >= 860
  const [catLeftW, adjustCatLeftW, resetCatLeftW] = useResizablePane(
    'cat_left_w',
    325,
    260,
    430,
    {
      containerRef: catBodyRef,
      axis: 'width',
      minSiblingPx: 420,
      otherPanePx: 6,
    },
  )

  useEffect(() => {
    activeSessionIdRef.current = session?.session_id ?? null
  }, [session?.session_id])

  // Probe restored CAT session liveness so reloaded project snapshots cleanly enter read-only mode if expired
  const probedSessionIdRef = useRef<string | null>(null)
  useEffect(() => {
    const sid = session?.session_id
    if (!sid) {
      setSessionExpired(false)
      probedSessionIdRef.current = null
      return
    }
    if (probedSessionIdRef.current === sid) return
    probedSessionIdRef.current = sid
    let settled = false
    const controller = new AbortController()
    void getJsonEnvelope<CatSessionData>(`/api/v1/cat/session/${encodeURIComponent(sid)}`, {
      signal: controller.signal,
      timeoutMs: 8_000,
    })
      .then(({ data }) => {
        settled = true
        if (!controller.signal.aborted && data) {
          setSessionExpired(false)
          if (sessionRef.current?.session_id === sid) {
            sessionRef.current = data
            setSession(data)
          }
        }
      })
      .catch(() => {
        settled = true
        if (!controller.signal.aborted && activeSessionIdRef.current === sid) {
          setSessionExpired(true)
        }
      })
    return () => {
      controller.abort()
      if (!settled && probedSessionIdRef.current === sid) {
        probedSessionIdRef.current = null
      }
    }
  }, [session?.session_id])

  // Mark active CAT session read-only & abort in-flight ops when core filter spec or project changes
  useEffect(() => {
    if (!sessionRef.current) {
      sessionOriginSigRef.current = null
      return
    }
    if (sessionOriginSigRef.current === null) {
      sessionOriginSigRef.current = catDesignSig
      return
    }
    if (sessionOriginSigRef.current !== catDesignSig) {
      autoLoopCancelRef.current = true
      stepAbortCtrlRef.current?.abort()
      auxAbortCtrlRef.current?.abort()
      auxEpochRef.current += 1
      setSessionExpired(true)
    }
  }, [catDesignSig])

  // P1-11: Automatically pause auto-tune & abort in-flight step requests whenever CAT leaves view
  useEffect(() => {
    if (isCatVisible) return
    autoLoopCancelRef.current = true
    if (stepAbortCtrlRef.current) {
      stepAbortCtrlRef.current.abort()
      stepAbortCtrlRef.current = null
    }
  }, [isCatVisible])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      autoLoopCancelRef.current = true
      auxEpochRef.current += 1
      stepAbortCtrlRef.current?.abort()
      connectAbortCtrlRef.current?.abort()
      auxAbortCtrlRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    void getJsonEnvelope<typeof devices>('/api/v1/cat/devices', {
      signal: controller.signal,
      timeoutMs: 15_000,
    })
      .then(({ data }) => {
        if (!controller.signal.aborted && Array.isArray(data)) setDevices(data)
      })
      .catch(() => {})
    void getJsonEnvelope<VnaDialectInfo[]>('/api/v1/cat/dialects', {
      signal: controller.signal,
      timeoutMs: 15_000,
    })
      .then(({ data }) => {
        if (!controller.signal.aborted && Array.isArray(data)) setDialects(data)
      })
      .catch(() => {})
    return () => {
      controller.abort()
    }
  }, [])

  const onFixtureUpload = (side: 'left' | 'right', file: File | null) => {
    const myEpoch = ++fixtureEpochRef.current[side]
    if (!file) {
      if (side === 'left') {
        setFixtureLeftName(null)
        setFixtureLeftS2p(null)
      } else {
        setFixtureRightName(null)
        setFixtureRightS2p(null)
      }
      return
    }
    void file
      .text()
      .then((txt) => {
        if (!mountedRef.current || fixtureEpochRef.current[side] !== myEpoch) return
        if (side === 'left') {
          setFixtureLeftName(file.name)
          setFixtureLeftS2p(txt)
        } else {
          setFixtureRightName(file.name)
          setFixtureRightS2p(txt)
        }
      })
      .catch((e) => {
        if (!mountedRef.current || fixtureEpochRef.current[side] !== myEpoch) return
        setErr(e instanceof Error ? e.message : `读取夹具文件 ${file.name} 失败`)
      })
  }

  const startSession = async () => {
    if (!refMatrix) {
      setErr('请先综合生成理想滤波器的耦合矩阵')
      return
    }
    if (isBusy) return
    connectAbortCtrlRef.current?.abort()
    const controller = new AbortController()
    connectAbortCtrlRef.current = controller
    autoLoopCancelRef.current = false
    setConnecting(true)
    setErr(null)
    try {
      const prevSid = activeSessionIdRef.current
      if (prevSid) {
        sessionRef.current = null
        activeSessionIdRef.current = null
        setSession(null)
        await postJsonEnvelope(`/api/v1/cat/session/${prevSid}/stop`, {}, { timeoutMs: 10_000 }).catch(() => {})
        if (controller.signal.aborted) return
      }
      const order = refMatrix.length - 2
      const cavCfg = useFilterStore.getState().cavityConfig
      const defTuneD = cavCfg.tuningScrewDiameterMm
      const defIrisD = cavCfg.irisScrewDiameterMm ?? defTuneD
      const tuneDiams = Array.from(
        { length: order },
        (_, i) => cavCfg.tuningScrewDiametersByCavity?.[i + 1] ?? defTuneD,
      )
      const irisDiams = Array.from(
        { length: Math.max(0, order - 1) },
        (_, i) => cavCfg.irisScrewDiametersByPair?.[`${i + 1}-${i + 2}`] ?? defIrisD,
      )
      const { data: startedSession } = await postJsonEnvelope<CatSessionData>(
        '/api/v1/cat/session/start',
        {
          matrix: refMatrix,
          topology: goldenResult?.topology ?? spec.topology,
          device_resource: selectedDevice,
          vendor_dialect: selectedDialect || null,
          sweep_points: sweepPoints,
          use_binary_real64: useBinaryReal64,
          port1_delay_ps: port1DelayPs,
          port2_delay_ps: port2DelayPs,
          fixture_left_s2p: fixtureLeftS2p,
          fixture_right_s2p: fixtureRightS2p,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          target_rl_db: targetRl,
          strategy,
          detune_severity_pct: severityPct,
          unloaded_q:
            typeof spec.unloaded_q === 'number' && spec.unloaded_q > 50
              ? spec.unloaded_q
              : Array.isArray(spec.unloaded_q) && spec.unloaded_q.length > 0
                ? spec.unloaded_q.reduce((a, b) => a + b, 0) / spec.unloaded_q.length
                : 4000,
          noise_db: -65,
          seed: Math.floor(Date.now() % 10000),
          tuning_screw_diameters_mm: tuneDiams,
          iris_screw_diameters_mm: irisDiams,
        },
        { signal: controller.signal, fallbackError: '启动 VNA 调试会话失败', timeoutMs: 30_000 },
      )
      if (!controller.signal.aborted) {
        probedSessionIdRef.current = startedSession.session_id
        sessionOriginSigRef.current = catDesignSig
        setSessionExpired(false)
        setManualTurnsInput('')
        sessionRef.current = startedSession
        activeSessionIdRef.current = startedSession.session_id
        setSession(startedSession)
        clearStageStale('debug')
      }
    } catch (e) {
      if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setErr(e instanceof Error ? e.message : '启动 VNA 调试会话失败')
    } finally {
      if (connectAbortCtrlRef.current === controller) {
        connectAbortCtrlRef.current = null
        setConnecting(false)
      }
    }
  }

  const runStep = async () => {
    if (!session || isBusy || sessionExpired || !isCatVisibleRef.current) return
    const sid = session.session_id
    autoLoopCancelRef.current = false
    stepAbortCtrlRef.current?.abort()
    const controller = new AbortController()
    stepAbortCtrlRef.current = controller
    setStepping(true)
    setAborting(false)
    setErr(null)
    try {
      const topTarget =
        session.guidance.find((g) => !g.in_tolerance) ?? session.guidance[0] ?? null
      const trimmedTurns = manualTurnsInput.trim()
      let parsedTurns: number | null = null
      if (trimmedTurns !== '') {
        parsedTurns = Number(trimmedTurns)
        if (!Number.isFinite(parsedTurns) || Math.abs(parsedTurns) > 10) {
          setErr('实旋圈数须为 [-10, +10] 之间的有效数字（正=旋入，负=旋出），请修正后再步进。')
          setStepping(false)
          return
        }
      }
      const bodyPayload =
        topTarget && parsedTurns !== null
          ? { manual_turns: { [topTarget.screw_id]: parsedTurns } }
          : {}
      const { data: steppedSession } = await postJsonEnvelope<CatSessionData>(
        `/api/v1/cat/session/${sid}/step`,
        bodyPayload,
        { signal: controller.signal, fallbackError: '单步调谐失败', timeoutMs: 30_000 },
      )
      if (!controller.signal.aborted && sessionRef.current?.session_id === sid) {
        sessionRef.current = steppedSession
        setSession(steppedSession)
        setManualTurnsInput('')
        clearStageStale('debug')
      }
    } catch (e) {
      if (
        controller.signal.aborted ||
        autoLoopCancelRef.current ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      setErr(e instanceof Error ? e.message : '单步调谐失败')
    } finally {
      if (stepAbortCtrlRef.current === controller) {
        stepAbortCtrlRef.current = null
      }
      setStepping(false)
      setAborting(false)
    }
  }

  const runUndoStep = async () => {
    if (!session || isBusy || sessionExpired || !session.can_undo) return
    const sid = session.session_id
    auxAbortCtrlRef.current?.abort()
    const ctrl = new AbortController()
    auxAbortCtrlRef.current = ctrl
    const myEpoch = ++auxEpochRef.current
    setUndoBusy(true)
    setErr(null)
    try {
      const { data: undone } = await postJsonEnvelope<CatSessionData>(
        `/api/v1/cat/session/${encodeURIComponent(sid)}/undo`,
        {},
        { signal: ctrl.signal, fallbackError: '撤销上一步调谐失败', timeoutMs: 15_000 },
      )
      if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== auxEpochRef.current) return
      if (sessionRef.current?.session_id === sid) {
        sessionRef.current = undone
        setSession(undone)
        setManualTurnsInput('')
        const revEntries = Object.entries(undone.reverse_turns ?? {}).filter(
          ([, v]) => Math.abs(v) > 1e-4,
        )
        const revText =
          undone.is_virtual === false && revEntries.length > 0
            ? `请手动反向旋回：${revEntries.map(([k, v]) => `${k} ${v >= 0 ? '+' : ''}${v.toFixed(2)} 圈`).join('，')}`
            : `已回退至第 #${undone.step} 步 · 通带 RL ${undone.current_passband_rl_db.toFixed(1)} dB`
        notify('info', '已撤销上一步 CAT 调谐', revText)
      }
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setErr(e instanceof Error ? e.message : '撤销上一步调谐失败')
    } finally {
      if (mountedRef.current && auxAbortCtrlRef.current === ctrl) {
        auxAbortCtrlRef.current = null
        setUndoBusy(false)
      }
    }
  }

  const exportCatS2p = async (target: 'download' | 'cme') => {
    if (!session || sessionExpired || exportS2pBusy !== null) return
    const sid = session.session_id
    auxAbortCtrlRef.current?.abort()
    const ctrl = new AbortController()
    auxAbortCtrlRef.current = ctrl
    const myEpoch = ++auxEpochRef.current
    setExportS2pBusy(target)
    setErr(null)
    try {
      const { data } = await getJsonEnvelope<{ filename: string; content: string }>(
        `/api/v1/cat/session/${encodeURIComponent(sid)}/export-s2p`,
        { signal: ctrl.signal, fallbackError: '导出 CAT 实测 .s2p 失败', timeoutMs: 15_000 },
      )
      if (
        !mountedRef.current ||
        ctrl.signal.aborted ||
        myEpoch !== auxEpochRef.current ||
        sessionRef.current?.session_id !== sid
      ) {
        return
      }
      if (!data?.content) throw new Error('导出的 .s2p 内容为空')
      if (target === 'download') {
        downloadTextBlob(data.filename || `cat_${sid}_step${session.step}.s2p`, data.content)
        notify('success', `已导出 ${data.filename || 'CAT .s2p'}`)
      } else {
        setCmeState({
          s2pText: data.content,
          sourceLabel: `CAT VNA Step #${session.step} (${session.vna_dialect ?? 'vna'})`,
          result: null,
        })
        setActiveTab('cme')
        notify('success', '已将当前 CAT 实测 S2P 送入 CME 诊断', `Step #${session.step} · RL ${session.current_passband_rl_db.toFixed(1)} dB`)
      }
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setErr(e instanceof Error ? e.message : '导出 CAT .s2p 失败')
    } finally {
      if (mountedRef.current && auxAbortCtrlRef.current === ctrl) {
        auxAbortCtrlRef.current = null
        setExportS2pBusy(null)
      }
    }
  }

  const runAutoTune = async () => {
    if (!session || isBusy || sessionExpired || !isCatVisibleRef.current) return
    if (session.is_virtual === false) {
      notify(
        'warning',
        '硬件 VNA 禁止无人值守自动连跑',
        '为防止螺钉机械过拧，实机矢网请按推荐圈数手动旋拧并点击「已完成，下一步」确认采集。',
      )
      return
    }
    autoLoopCancelRef.current = false
    setAutoTuning(true)
    setAborting(false)
    setErr(null)
    const maxSteps = Math.max(1, Math.min(30, Math.round(maxAutoSteps)))
    let current = session
    const sid = current.session_id
    let stepsCompleted = 0
    let pausedByHidden = false
    try {
      while (
        !current.converged &&
        stepsCompleted < maxSteps &&
        !autoLoopCancelRef.current &&
        isCatVisibleRef.current &&
        sessionRef.current?.session_id === sid
      ) {
        const controller = new AbortController()
        stepAbortCtrlRef.current = controller
        const { data: nextSession } = await postJsonEnvelope<CatSessionData>(
          `/api/v1/cat/session/${sid}/step`,
          {},
          { signal: controller.signal, fallbackError: '自动调谐单步失败', timeoutMs: 30_000 },
        )
        if (
          controller.signal.aborted ||
          autoLoopCancelRef.current ||
          !isCatVisibleRef.current ||
          sessionRef.current?.session_id !== sid
        ) {
          if (!isCatVisibleRef.current) pausedByHidden = true
          break
        }
        current = nextSession
        sessionRef.current = nextSession
        setSession(nextSession)
        stepsCompleted += 1
        if (
          current.converged ||
          stepsCompleted >= maxSteps ||
          autoLoopCancelRef.current ||
          !isCatVisibleRef.current
        ) {
          if (!isCatVisibleRef.current) pausedByHidden = true
          break
        }
        await new Promise<void>((resolve) => {
          window.setTimeout(resolve, 40)
        })
        if (
          autoLoopCancelRef.current ||
          !isCatVisibleRef.current ||
          sessionRef.current?.session_id !== sid
        ) {
          if (!isCatVisibleRef.current) pausedByHidden = true
          break
        }
      }
      if (pausedByHidden || !isCatVisibleRef.current) {
        notify('info', '离开 CAT 面板，已自动暂停 VNA 调谐', `停在第 ${current.step} 步 · RL ${current.current_passband_rl_db.toFixed(1)} dB`)
      } else if (autoLoopCancelRef.current) {
        if (sessionRef.current?.session_id === sid) {
          notify('info', '已暂停自动调谐', `停在第 ${current.step} 步 · RL ${current.current_passband_rl_db.toFixed(1)} dB，可继续手动步进或恢复自动`)
        }
      } else if (current.converged) {
        notify('success', '自动调谐已收敛达标', `共 ${stepsCompleted} 步 · RL ${current.current_passband_rl_db.toFixed(1)} dB`)
      }
    } catch (e) {
      if (autoLoopCancelRef.current || (e instanceof DOMException && e.name === 'AbortError')) {
        if (sessionRef.current?.session_id === sid) {
          notify(
            'info',
            !isCatVisibleRef.current ? '离开 CAT 面板，已自动暂停 VNA 调谐' : '已暂停自动调谐',
            `停在第 ${current.step} 步 · RL ${current.current_passband_rl_db.toFixed(1)} dB`,
          )
        }
      } else {
        setErr(e instanceof Error ? e.message : '自动调谐失败')
      }
    } finally {
      stepAbortCtrlRef.current = null
      setAutoTuning(false)
      setAborting(false)
    }
  }

  // Pause/cancel frontend auto-loop or in-flight step ONLY — keeps backend session alive for manual stepping / resume
  const stopAutoTune = () => {
    autoLoopCancelRef.current = true
    if (autoTuning || stepping) {
      setAborting(true)
    }
    stepAbortCtrlRef.current?.abort()
  }

  // Explicitly end the CAT session on both frontend (clearing session & badge) and backend
  const endSession = async () => {
    const sid = sessionRef.current?.session_id ?? activeSessionIdRef.current
    autoLoopCancelRef.current = true
    stepAbortCtrlRef.current?.abort()
    stepAbortCtrlRef.current = null
    auxAbortCtrlRef.current?.abort()
    auxAbortCtrlRef.current = null
    auxEpochRef.current += 1
    sessionOriginSigRef.current = null
    sessionRef.current = null
    activeSessionIdRef.current = null
    setSession(null)
    setErr(null)
    setAborting(false)
    if (sid) {
      await postJsonEnvelope(`/api/v1/cat/session/${sid}/stop`, {}, { timeoutMs: 5_000 }).catch(() => {})
    }
    notify('info', '已结束 CAT 调谐会话')
  }

  const probeTcpVna = async () => {
    const cleanHost = tcpHost.trim()
    if (!cleanHost) {
      setErr('请输入矢网 LAN IP 或主机名')
      return
    }
    auxAbortCtrlRef.current?.abort()
    const ctrl = new AbortController()
    auxAbortCtrlRef.current = ctrl
    const myEpoch = ++auxEpochRef.current
    setTcpBusy(true)
    setErr(null)
    try {
      const { data } = await postJsonEnvelope<{
        resource: string
        idn: string
        display_name: string
        vendor_id: string
        calibration_active: boolean | null
        latency_ms: number
      }>(
        '/api/v1/vna/scpi/probe',
        {
          host: cleanHost,
          port: tcpPort,
          timeout_s: 3.0,
          vendor_dialect: selectedDialect || null,
        },
        { signal: ctrl.signal, fallbackError: 'TCP SCPI 矢网探测失败', timeoutMs: 10_000 },
      )
      if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== auxEpochRef.current) return
      setTcpProbeInfo(data)
      setDevices((prev) =>
        prev.some((d) => d.resource === data.resource)
          ? prev
          : [...prev, { resource: data.resource, model: data.display_name, kind: 'tcp_scpi' }],
      )
      setSelectedDevice(data.resource)
      setSelectedDialect(data.vendor_id)
      notify('success', `已识别 LAN 矢网: ${data.display_name}`, `${data.resource} (${data.latency_ms} ms)`)
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setErr(e instanceof Error ? e.message : 'TCP SCPI 矢网探测失败')
    } finally {
      if (mountedRef.current && auxAbortCtrlRef.current === ctrl) {
        auxAbortCtrlRef.current = null
        setTcpBusy(false)
      }
    }
  }

  const captureTcpToCme = async () => {
    const cleanHost = tcpHost.trim()
    if (!cleanHost) {
      setErr('请输入矢网 LAN IP 或主机名')
      return
    }
    auxAbortCtrlRef.current?.abort()
    const ctrl = new AbortController()
    auxAbortCtrlRef.current = ctrl
    const myEpoch = ++auxEpochRef.current
    setTcpBusy(true)
    setErr(null)
    try {
      const fStart = Math.max(0.1, spec.center_freq_mhz - 3.0 * spec.bandwidth_mhz)
      const fStop = spec.center_freq_mhz + 3.0 * spec.bandwidth_mhz
      const { data } = await postJsonEnvelope<{
        resource: string
        display_name: string
        num_points: number
        s2p_text: string
        latency_ms: number
      }>(
        '/api/v1/vna/scpi/capture',
        {
          host: cleanHost,
          port: tcpPort,
          f_start_mhz: fStart,
          f_stop_mhz: fStop,
          num_points: sweepPoints,
          vendor_dialect: selectedDialect || null,
          timeout_s: 12.0,
        },
        { signal: ctrl.signal, fallbackError: 'LAN 矢网抓帧失败', timeoutMs: 20_000 },
      )
      if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== auxEpochRef.current) return
      setCmeState({
        s2pText: data.s2p_text,
        sourceLabel: `LAN SCPI (${data.display_name} · ${data.num_points} pts)`,
        result: null,
      })
      notify('success', `已抓取 ${data.num_points} 点 S 参数并导入 CME`, `${data.resource} (${data.latency_ms} ms)`)
      setActiveTab('cme')
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setErr(e instanceof Error ? e.message : 'LAN 矢网抓帧失败')
    } finally {
      if (mountedRef.current && auxAbortCtrlRef.current === ctrl) {
        auxAbortCtrlRef.current = null
        setTcpBusy(false)
      }
    }
  }

  const vnaOption = useMemo<EChartsOption>(() => {
    if (!session) return {}
    const zip = (y: number[]) => session.freq_mhz.map((f, i) => [f, Number(y[i].toFixed(3))])
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'cross' },
        backgroundColor: '#101726',
        borderColor: '#33415a',
        textStyle: { color: '#e6edf6', fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 4, textStyle: { color: '#8f9db2', fontSize: 10 } },
      grid: { left: 44, right: 14, top: 30, bottom: 26 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        axisLabel: { color: '#94a6be', fontSize: 10, fontFamily: 'monospace' },
        splitLine: { lineStyle: { color: '#111a2a' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -70,
        max: 2,
        axisLabel: { color: '#94a6be', fontSize: 10, fontFamily: 'monospace' },
        splitLine: { lineStyle: { color: '#111a2a' } },
      },
      series: [
        {
          name: '理想 S11',
          type: 'line',
          showSymbol: false,
          data: zip(session.ideal_s11_db),
          lineStyle: { color: '#475569', width: 1.2, type: 'dashed' },
        },
        {
          name: '实测 S21',
          type: 'line',
          showSymbol: false,
          data: zip(session.measured_s21_db),
          lineStyle: { color: '#fbbf24', width: 1.8 },
        },
        {
          name: '实测 S11',
          type: 'line',
          showSymbol: false,
          data: zip(session.measured_s11_db),
          lineStyle: { color: '#38bdf8', width: 2 },
        },
      ],
    }
  }, [session])

  const convergenceOption = useMemo<EChartsOption>(() => {
    if (!session || session.history.length === 0) return {}
    const steps = session.history.map((h) => `#${h.step}`)
    const rls = session.history.map((h) => Number(h.passband_rl_db.toFixed(2)))
    const errNorms = session.history.map((h) => Number(h.matrix_error_norm.toFixed(4)))
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#101726',
        borderColor: '#33415a',
        textStyle: { color: '#e6edf6', fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 4, textStyle: { color: '#8f9db2', fontSize: 10 } },
      grid: { left: 42, right: 42, top: 28, bottom: 24 },
      xAxis: {
        type: 'category',
        data: steps,
        axisLabel: { color: '#94a6be', fontSize: 10, fontFamily: 'monospace' },
      },
      yAxis: [
        {
          type: 'value',
          name: 'RL (dB)',
          nameTextStyle: { color: '#34d399', fontSize: 9 },
          min: 0,
          max: Math.max(session.target_rl_db + 6, ...rls, 26),
          axisLabel: { color: '#94a6be', fontSize: 10 },
          splitLine: { lineStyle: { color: '#111a2a' } },
        },
        {
          type: 'value',
          name: '||ΔM||',
          nameTextStyle: { color: '#fbbf24', fontSize: 9 },
          min: 0,
          axisLabel: { color: '#94a6be', fontSize: 9 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: '通带 RL (dB)',
          type: 'line',
          yAxisIndex: 0,
          data: rls,
          symbolSize: 6,
          lineStyle: { color: '#34d399', width: 2 },
          itemStyle: { color: '#34d399' },
          areaStyle: { color: 'rgba(52, 211, 153, 0.08)' },
          markLine: {
            silent: true,
            symbol: 'none',
            lineStyle: { color: 'rgba(52, 211, 153, 0.6)', type: 'dashed', width: 1.3 },
            label: {
              formatter: `目标 ${session.target_rl_db} dB`,
              color: '#6ee7b7',
              fontSize: 9,
              position: 'insideEndTop',
            },
            data: [{ yAxis: session.target_rl_db }],
          },
        },
        {
          name: '||ΔM||',
          type: 'line',
          yAxisIndex: 1,
          data: errNorms,
          symbolSize: 4,
          lineStyle: { color: '#fbbf24', width: 1.4, type: 'dashed' },
          itemStyle: { color: '#fbbf24' },
        },
      ],
    }
  }, [session])

  const isVirtual = !selectedDevice || selectedDevice.toLowerCase().includes('virtual')
  const isSerialVna =
    !isVirtual &&
    (/^(serial::|com\d+)/i.test(selectedDevice.trim()) ||
      selectedDevice.trim().startsWith('/dev/tty') ||
      selectedDevice.trim().startsWith('/dev/cu.'))
  const isTcpScpi =
    !isVirtual &&
    !isSerialVna &&
    /^(tcpip\d*::.+::\d+::socket|(?:tcp|scpi_tcp)::.+:\d+)$/i.test(selectedDevice.trim())
  const topScrew = session?.guidance.find((g) => !g.in_tolerance) ?? session?.guidance[0] ?? null

  return (
    <div
      className="flex h-full flex-col gap-1.5 overflow-y-auto p-1.5 text-xs"
      style={{ background: 'var(--s0)' }}
    >
      {/* V4 Compact VNA Connection & Strategy Bar */}
      <div
        className="flex flex-wrap items-center gap-2 rounded-[7px] px-2.5 py-1.5"
        style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
      >
        <span className="text-[11px]" style={{ color: 'var(--t3)' }}>
          矢网
        </span>
        <select
          value={selectedDevice}
          disabled={isBusy}
          onChange={(e) => setSelectedDevice(e.target.value)}
          className="rf-inp w-[200px] text-[11px]"
          title="选择 VNA 仪表（虚拟模拟器或 PyVISA SCPI 硬件）"
        >
          {devices.map((d) => (
            <option key={d.resource} value={d.resource}>
              {d.resource}
            </option>
          ))}
        </select>

        <span className={`rf-tag ${isVirtual ? 'am' : 'em'}`}>
          {isVirtual
            ? '● 虚拟 VNA'
            : isSerialVna
              ? '✓ USB-CDC 串口'
              : isTcpScpi
                ? '✓ LAN TCP (免VISA)'
                : '✓ 实机 SCPI'}
        </span>

        {session && (
          <>
            {session.vna_dialect && session.vna_dialect !== 'virtual' && (
              <span className="rf-tag rf-mono text-[10px]">{session.vna_dialect}</span>
            )}
            {session.supports_s22 === false && (
              <span className="rf-tag am text-[10px]" title="该仪表仅单向输出 S11/S21（如 NanoVNA），CME 自动跳过 S22 拟合">
                单向 S11/S21
              </span>
            )}
            {session.best_rl_db != null && (
              <span className="rf-tag em rf-mono text-[10px]" title="本次调谐会话历史最佳通带回波损耗">
                Best {session.best_rl_db.toFixed(1)}dB (#{session.best_step ?? 0})
              </span>
            )}
            {sessionExpired && (
              <span className="rf-tag warn text-[10px]" title="后端历史会话已超时或重启，当前为只读快照；请重新启动 VNA 开始新会话">
                只读快照 (已过期)
              </span>
            )}
            {session.calibration_active === true ? (
              <span className="rf-tag em inline-flex items-center gap-1" title="VNA 误差校准已激活 (CORR:STAT=ON)">
                <ShieldCheck className="w-3 h-3" /> SOLT ✓
              </span>
            ) : session.calibration_active === false ? (
              <span className="rf-tag bad inline-flex items-center gap-1" title="VNA 校准关闭，测量数据存在夹具/线缆误差">
                <AlertTriangle className="w-3 h-3" /> 校准 OFF
              </span>
            ) : session.calibration_active === null ? (
              <span className="rf-tag am" title="未能从仪表读取校准状态">
                校准未知
              </span>
            ) : null}
          </>
        )}

        <select
          value={strategy}
          disabled={isBusy}
          onChange={(e) => setStrategy(e.target.value as 'grouped_benefit' | 'linear_slope')}
          className="rf-inp w-[158px] text-[11px]"
          title="CAT 调谐引导策略"
        >
          <option value="grouped_benefit">分组收益打分 (AI)</option>
          <option value="linear_slope">线性斜率法</option>
        </select>

        {isVirtual && (
          <label className="inline-flex items-center gap-1 text-[11px] whitespace-nowrap shrink-0" style={{ color: 'var(--t3)' }} title="虚拟模拟器的初始随机失谐幅度（仅虚拟 VNA 生效）">
            <span className="whitespace-nowrap">失谐%</span>
            <NumericInput
              min={5}
              max={40}
              step={1}
              integer
              disabled={isBusy}
              value={severityPct}
              onChange={setSeverityPct}
              className="rf-inp sm w-12 text-right"
            />
          </label>
        )}
        <label className="inline-flex items-center gap-1 text-[11px] whitespace-nowrap shrink-0" style={{ color: 'var(--t3)' }}>
          <span className="whitespace-nowrap">目标 RL</span>
          <NumericInput
            min={12}
            max={30}
            step={0.5}
            precision={1}
            disabled={isBusy}
            value={targetRl}
            onChange={setTargetRl}
            className="rf-inp sm w-12 text-right"
          />
        </label>
        {isCoaxial && (
          <label
            className="inline-flex items-center gap-1 text-[11px] whitespace-nowrap shrink-0"
            style={{ color: 'var(--t3)' }}
            title="自动调谐循环最大迭代步数（每步实时刷新曲线且可随时中断）"
          >
            <span className="whitespace-nowrap">步数上限</span>
            <NumericInput
              min={1}
              max={30}
              step={1}
              integer
              disabled={isBusy}
              value={maxAutoSteps}
              onChange={setMaxAutoSteps}
              className="rf-inp sm w-11 text-right"
            />
          </label>
        )}

        <button
          type="button"
          onClick={() => setShowTcpPanel((v) => !v)}
          className={`rf-btn sm ${showTcpPanel || isTcpScpi ? 'acc' : 'ghost'}`}
          title="免 NI-VISA 直连局域网 SCPI 矢网 (TCP Port 5025：Keysight/R&S/思仪/鼎阳/安立/CMT)"
        >
          <Network className="w-3 h-3" /> LAN 直连
        </button>

        <button
          type="button"
          onClick={() => setShowDeembed((v) => !v)}
          className={`rf-btn sm ${
            showDeembed ||
            port1DelayPs !== 0 ||
            port2DelayPs !== 0 ||
            fixtureLeftS2p ||
            fixtureRightS2p ||
            sweepPoints !== 401 ||
            Boolean(selectedDialect)
              ? 'acc'
              : 'ghost'
          }`}
          title="展开/收起扫频采集参数（SCPI 方言 / 点数 / REAL64）与端口延伸、夹具 S2P 去嵌设置"
        >
          <SlidersHorizontal className="w-3 h-3" /> 采集 &amp; 去嵌
        </button>

        <div className="flex-1" />

        {session && (
          <span className="rf-mono text-[10.5px]" style={{ color: 'var(--t3)' }}>
            帧延迟 {session.frame_latency_ms.toFixed(0)} ms
          </span>
        )}

        <button
          type="button"
          onClick={() => void startSession()}
          disabled={isBusy}
          className="rf-btn pri"
        >
          {connecting ? (
            <Loader2 className="w-3 h-3 animate-spin" />
          ) : (
            <Play className="w-3 h-3 fill-current" />
          )}
          {connecting ? '连接中…' : isVirtual ? '启动虚拟 VNA' : '连接实机 VNA'}
        </button>

        {session && (autoTuning || stepping || aborting) && (
          <button
            type="button"
            disabled={aborting}
            onClick={stopAutoTune}
            className="rf-btn danger"
            title="暂停前端自动调谐或取消当前步进（保留 VNA 会话，可随时继续手动或自动调谐）"
          >
            <Square className="w-3 h-3" /> {aborting ? '正在暂停…' : autoTuning ? '暂停自动' : '取消步进'}
          </button>
        )}

        {session && !autoTuning && !stepping && !aborting && (
          <button
            type="button"
            disabled={connecting}
            onClick={() => void endSession()}
            className="rf-btn ghost"
            title="结束当前 CAT 调谐会话并清除前端会话状态"
          >
            <Square className="w-3 h-3" /> 结束会话
          </button>
        )}
      </div>

      {showTcpPanel && (
        <div
          className="flex flex-wrap items-center gap-2 rounded-[7px] px-2.5 py-1.5 text-[11px]"
          style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
        >
          <span className="font-medium" style={{ color: 'var(--t2)' }}>
            LAN TCP SCPI (免 NI-VISA)
          </span>
          <label className="inline-flex items-center gap-1 whitespace-nowrap" style={{ color: 'var(--t3)' }}>
            <span>IP/主机</span>
            <input
              type="text"
              disabled={isBusy || tcpBusy}
              value={tcpHost}
              onChange={(e) => setTcpHost(e.target.value)}
              placeholder="192.168.1.100"
              className="rf-inp sm w-[132px] rf-mono text-[11px]"
            />
          </label>
          <label className="inline-flex items-center gap-1 whitespace-nowrap" style={{ color: 'var(--t3)' }}>
            <span>端口</span>
            <NumericInput
              min={1}
              max={65535}
              step={1}
              integer
              disabled={isBusy || tcpBusy}
              value={tcpPort}
              onChange={setTcpPort}
              className="rf-inp sm w-16 text-right"
            />
          </label>
          <button
            type="button"
            disabled={isBusy || tcpBusy}
            onClick={() => void probeTcpVna()}
            className="rf-btn sm acc"
          >
            {tcpBusy ? '探测中...' : '探测 *IDN? 并绑定'}
          </button>
          <button
            type="button"
            disabled={isBusy || tcpBusy}
            onClick={() => void captureTcpToCme()}
            className="rf-btn sm ghost"
            title="直接通过 Port 5025 抓取 S11/S21/S22 生成 .s2p 并导入 CME 矩阵提取"
          >
            一键抓帧入 CME
          </button>
          {tcpProbeInfo && (
            <span className="rf-tag em rf-mono text-[10px]" title={tcpProbeInfo.idn}>
              {tcpProbeInfo.display_name} · {tcpProbeInfo.latency_ms}ms
            </span>
          )}
        </div>
      )}

      {showDeembed && (
        <div
          className="flex flex-wrap items-center gap-2 rounded-[7px] px-2.5 py-1.5 text-[11px]"
          style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
        >
          <span className="font-medium" style={{ color: 'var(--t2)' }}>
            采集配置
          </span>
          {!isVirtual && !isSerialVna && dialects.length > 0 && (
            <select
              value={selectedDialect}
              disabled={isBusy}
              onChange={(e) => setSelectedDialect(e.target.value)}
              className="rf-inp sm w-[155px] text-[11px]"
              title="SCPI 仪表方言（留空则按 *IDN? 自动识别）"
            >
              <option value="">自动识别 (*IDN?)</option>
              {dialects.map((d) => (
                <option key={d.vendor_id} value={d.vendor_id}>
                  {d.display_name}
                </option>
              ))}
            </select>
          )}
          <label className="inline-flex items-center gap-1 whitespace-nowrap" style={{ color: 'var(--t3)' }}>
            <span>点数</span>
            <select
              value={sweepPoints}
              disabled={isBusy}
              onChange={(e) => setSweepPoints(Number(e.target.value))}
              className="rf-inp sm w-[68px] text-[11px]"
              title="VNA 扫频点数（NanoVNA 原生 101 点，超过 101 点自动分段扫描；高阶窄带推荐 401/801 点）"
            >
              <option value={101}>101</option>
              <option value={161}>161</option>
              <option value={201}>201</option>
              <option value={401}>401</option>
              <option value={801}>801</option>
            </select>
          </label>
          {!isVirtual && !isSerialVna && (
            <label
              className={`inline-flex items-center gap-1 whitespace-nowrap ${isBusy ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}`}
              style={{ color: 'var(--t2)' }}
              title="启用 IEEE-754 REAL,64 二进制块传输（不支持时自动回退 ASCII）"
            >
              <input
                type="checkbox"
                disabled={isBusy}
                checked={useBinaryReal64}
                onChange={(e) => setUseBinaryReal64(e.target.checked)}
              />
              <span className="rf-mono">REAL64</span>
            </label>
          )}
          <div className="rf-vsep h-3.5" />
          <span className="font-medium" style={{ color: 'var(--t2)' }}>
            端口延伸 &amp; 夹具去嵌
          </span>
          <label className="inline-flex items-center gap-1 whitespace-nowrap" style={{ color: 'var(--t3)' }}>
            <span>P1 延迟(ps)</span>
            <NumericInput
              min={-5000}
              max={5000}
              step={1}
              precision={1}
              disabled={isBusy}
              value={port1DelayPs}
              onChange={setPort1DelayPs}
              className="rf-inp sm w-16 text-right"
            />
          </label>
          <label className="inline-flex items-center gap-1 whitespace-nowrap" style={{ color: 'var(--t3)' }}>
            <span>P2 延迟(ps)</span>
            <NumericInput
              min={-5000}
              max={5000}
              step={1}
              precision={1}
              disabled={isBusy}
              value={port2DelayPs}
              onChange={setPort2DelayPs}
              className="rf-inp sm w-16 text-right"
            />
          </label>
          <label
            className={`rf-btn sm ghost ${isBusy ? 'opacity-50 pointer-events-none' : 'cursor-pointer'}`}
            aria-disabled={isBusy || undefined}
          >
            <Upload className="w-3 h-3" />
            <span>{fixtureLeftName ? `左夹具: ${fixtureLeftName}` : '左夹具 .s2p'}</span>
            <input
              type="file"
              accept=".s2p"
              disabled={isBusy}
              className="hidden"
              onChange={(e) => {
                onFixtureUpload('left', e.target.files?.[0] ?? null)
                e.currentTarget.value = ''
              }}
            />
          </label>
          {fixtureLeftName && (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => onFixtureUpload('left', null)}
              className="rf-btn sm ghost"
            >
              清除
            </button>
          )}
          <label
            className={`rf-btn sm ghost ${isBusy ? 'opacity-50 pointer-events-none' : 'cursor-pointer'}`}
            aria-disabled={isBusy || undefined}
          >
            <Upload className="w-3 h-3" />
            <span>{fixtureRightName ? `右夹具: ${fixtureRightName}` : '右夹具 .s2p'}</span>
            <input
              type="file"
              accept=".s2p"
              disabled={isBusy}
              className="hidden"
              onChange={(e) => {
                onFixtureUpload('right', e.target.files?.[0] ?? null)
                e.currentTarget.value = ''
              }}
            />
          </label>
          {fixtureRightName && (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => onFixtureUpload('right', null)}
              className="rf-btn sm ghost"
            >
              清除
            </button>
          )}
          <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
            修改后点击「{isVirtual ? '启动虚拟 VNA' : '连接实机 VNA'}」生效
          </span>
        </div>
      )}

      {!isCoaxial && (
        <div className="rf-banner warn flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>
              当前为无螺钉平面/波导拓扑，CAT 螺钉引导仅适用于同轴腔体调谐；当前已切换为频率失谐与耦合误差监测模式。
            </span>
          </span>
          <button
            type="button"
            onClick={() => setActiveTab('cme')}
            className="rf-btn sm acc shrink-0"
          >
            转至 CME 失谐/改版诊断
          </button>
        </div>
      )}

      {session?.calibration_active === false && (
        <div className="rf-banner warn flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>
            检测到 VNA 误差校准关闭 (<code>CORR:STAT = OFF</code>)！当前相位与回波数据未做 SOLT/TRL 去嵌，建议先在矢网端激活校准再调螺钉。
          </span>
        </div>
      )}

      {session && sessionExpired && (
        <div className="rf-banner warn flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>
              当前显示的 CAT 曲线与历史为工程恢复快照，后端 VNA 会话已过期或服务已重启；点击右上角「{isVirtual ? '启动虚拟 VNA' : '连接实机 VNA'}」可重新开始实时调谐。
            </span>
          </span>
        </div>
      )}

      {err && <div className="rf-banner bad">{err}</div>}

      {!session ? (
        <div
          className="flex flex-1 items-center justify-center rounded-[7px] text-xs"
          style={{
            background: 'var(--s2)',
            border: '1px dashed var(--ln2)',
            color: 'var(--t3)',
          }}
        >
          点击「启动虚拟 VNA」或连接实机 PyVISA 仪表，开始实时引导调谐（单帧 &lt; 100 ms）。
        </div>
      ) : (
        /* V7 Container-Aware Draggable 2-Column Guided CAT Desk */
        <div
          ref={catBodyRef}
          className={`flex gap-1.5 flex-1 min-h-[380px] ${isCatWide ? 'flex-row' : 'flex-col'}`}
        >
          {/* Left Guided Card + Radial RL Gauge + Screw Queue */}
          <div
            className="rf-panel p-3 flex flex-col gap-3 shrink-0"
            style={isCatWide ? { width: `${catLeftW}px` } : undefined}
          >
            {session.converged ? (
              <div className="rf-banner ok">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>
                  <b>已达标</b> · 通带 RL {session.current_passband_rl_db.toFixed(1)} dB ≥{' '}
                  {session.target_rl_db} dB
                </span>
              </div>
            ) : topScrew && !isCoaxial ? (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-1 text-[11px]" style={{ color: 'var(--t3)' }}>
                  <span>频率失谐 / 耦合误差监测模式</span>
                  <span className="rf-tag am">无螺钉拓扑</span>
                </div>
                <div className="text-[16px] font-semibold tracking-tight" style={{ color: 'var(--t0)' }}>
                  最大失谐项：{topScrew.label} ({topScrew.error_display})
                </div>
                <div className="text-[11px] leading-snug" style={{ color: 'var(--t2)' }}>
                  {isWaveguide
                    ? '当前为矩形波导拓扑，无调谐螺钉；需通过调整波导腔长或感性膜片窗宽修正频偏与耦合。'
                    : isPlanarLpf
                      ? '当前为平面低通拓扑，无机械螺钉；请使用阶段 ③ 宽带 ASM 修正高低阻节/支节尺寸。'
                      : '当前为无螺钉平面微带 / SIW 拓扑，请前往 CME 提取面板生成 Rev2 物理修寸清单。'}
                </div>
              </div>
            ) : topScrew ? (
              <div className="space-y-1">
                <div className="text-[11px]" style={{ color: 'var(--t3)' }}>
                  第 {session.step + 1} 步 · 预计下步 RL {session.predicted_next_rl_db.toFixed(1)} dB
                </div>
                {topScrew.direction === 'aligned' ? (
                  <>
                    <div
                      className="text-[15px] font-semibold tracking-tight flex items-center gap-2"
                      style={{ color: 'var(--ok)' }}
                    >
                      <CheckCircle2 className="w-5 h-5 shrink-0" style={{ color: 'var(--ok)' }} />
                      <span>当前最敏感螺钉 ({topScrew.screw_id}) 已对齐</span>
                    </div>
                    <div className="text-[11px] leading-snug" style={{ color: 'var(--t2)' }}>
                      当前最敏感螺钉已对齐，可继续微调其余腔或点击下一步复测（{topScrew.screw_spec ?? 'M3×0.50'} · 误差 {topScrew.error_display}）
                    </div>
                  </>
                ) : (
                  <>
                    <div className="text-[19px] font-semibold tracking-tight flex items-center gap-2" style={{ color: 'var(--t0)' }}>
                      {topScrew.direction === 'cw' ? (
                        <RotateCw className="w-5 h-5 shrink-0" style={{ color: 'var(--ac)' }} />
                      ) : (
                        <RotateCcw className="w-5 h-5 shrink-0" style={{ color: 'var(--ac)' }} />
                      )}
                      <span>
                        {topScrew.direction === 'cw' ? '旋入' : '旋出'} {topScrew.screw_id}{' '}
                        {Math.abs(topScrew.recommended_turns).toFixed(2)} 圈
                      </span>
                    </div>
                    <div className="rf-mono text-[11px]" style={{ color: 'var(--t2)' }}>
                      ≈{' '}
                      {Math.abs(
                        topScrew.recommended_mm ??
                          topScrew.recommended_turns * (topScrew.thread_pitch_mm ?? 0.5),
                      ).toFixed(2)}{' '}
                      mm（{topScrew.screw_spec ?? 'M3×0.50'} 螺距 · 误差 {topScrew.error_display}）
                    </div>
                  </>
                )}
              </div>
            ) : null}

            {/* V4 Radial RL Gauge */}
            <RadialRlGauge
              val={session.current_passband_rl_db}
              target={session.target_rl_db}
              max={Math.max(25, Math.ceil(session.target_rl_db + 6))}
            />

            {/* Step / Undo / Auto Actions */}
            <div className="space-y-1.5">
              {isCoaxial && !session.converged && !sessionExpired && topScrew && (
                <div className="flex items-center gap-1.5 text-[10.5px]">
                  <span style={{ color: 'var(--t3)' }} className="whitespace-nowrap">
                    实旋圈数 ({topScrew.screw_id}):
                  </span>
                  <input
                    type="text"
                    inputMode="decimal"
                    disabled={isBusy}
                    value={manualTurnsInput}
                    onChange={(e) => setManualTurnsInput(e.target.value)}
                    placeholder={`默认 ${topScrew.recommended_turns >= 0 ? '+' : ''}${topScrew.recommended_turns.toFixed(2)}`}
                    title="留空则按推荐圈数步进；实机调谐时可输入技师实际旋拧圈数（正=旋入、负=旋出）以精确更新 Broyden 雅可比"
                    className="rf-inp sm flex-1 rf-mono text-[10.5px]"
                  />
                </div>
              )}
              <div className="flex items-center gap-1.5">
                {isCoaxial ? (
                  <>
                    <button
                      type="button"
                      disabled={isBusy || sessionExpired || session.converged}
                      onClick={() => void runStep()}
                      className="rf-btn acc flex-1"
                      title={
                        sessionExpired
                          ? '历史快照为只读，请重新启动 VNA'
                          : session.converged
                            ? '当前会话已达标收敛'
                            : '按推荐或实旋圈数执行单步调谐并刷新 VNA 帧'
                      }
                    >
                      {stepping ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Check className="w-3.5 h-3.5" />}
                      {stepping ? '步进中…' : '已完成，下一步'}
                    </button>
                    <button
                      type="button"
                      disabled={isBusy || sessionExpired || !session.can_undo}
                      onClick={() => void runUndoStep()}
                      className="rf-btn icon"
                      title={
                        !session.can_undo
                          ? '暂无可撤销的调谐步骤'
                          : session.is_virtual === false
                            ? '撤销上一步状态并提示技师反向旋回圈数'
                            : '撤销上一步调谐并恢复上一帧 VNA 状态'
                      }
                    >
                      {undoBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Undo2 className="w-3.5 h-3.5" />}
                    </button>
                    <button
                      type="button"
                      disabled={isBusy || sessionExpired || session.converged || session.is_virtual === false}
                      onClick={() => void runAutoTune()}
                      className="rf-btn"
                      title={
                        session.is_virtual === false
                          ? '实机硬件 VNA 安全锁：请手动旋拧螺钉后逐帧点击「已完成，下一步」'
                          : sessionExpired
                            ? '历史快照为只读，请重新启动 VNA'
                            : session.converged
                              ? '当前会话已达标收敛'
                              : `前端逐帧循环自动调谐（最多 ${maxAutoSteps} 步，随时可中断）`
                      }
                    >
                      {autoTuning ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <FastForward className="w-3.5 h-3.5" />
                      )}
                      {autoTuning ? (aborting ? '正在中断…' : `自动中 #${session.step}`) : '自动'}
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    onClick={() => setActiveTab('cme')}
                    className="rf-btn acc flex-1"
                    title="无螺钉平面/波导拓扑请前往 CME 面板查看失谐与物理改版建议"
                  >
                    前往 CME 物理诊断
                  </button>
                )}
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void startSession()}
                  className="rf-btn icon"
                  title={isVirtual ? '重新生成失谐样本' : '重新采集 VNA 基准帧'}
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={sessionExpired || exportS2pBusy !== null}
                  onClick={() => void exportCatS2p('cme')}
                  className="rf-btn sm ghost flex-1"
                  title="将当前 CAT 实测 VNA 帧导出为 .s2p 并直接送入 Stage ④ CME 深度诊断"
                >
                  <Send className="w-3 h-3" /> {exportS2pBusy === 'cme' ? '导入中…' : '送入 CME'}
                </button>
                <button
                  type="button"
                  disabled={sessionExpired || exportS2pBusy !== null}
                  onClick={() => void exportCatS2p('download')}
                  className="rf-btn sm ghost flex-1"
                  title="导出当前实测帧为标准 Touchstone .s2p 文件归档"
                >
                  <Download className="w-3 h-3" /> {exportS2pBusy === 'download' ? '导出中…' : '导出 .s2p'}
                </button>
                <button
                  type="button"
                  onClick={() => void saveManagedProject()}
                  className="rf-btn sm ghost"
                  title="将当前调谐会话与收敛记录保存至托管工程工作区 (Ctrl+S)"
                >
                  <Save className="w-3 h-3" /> 保存
                </button>
              </div>
            </div>

            {/* Priority Screw Queue / Detuning Monitor List */}
            <div className="space-y-1 flex-1 min-h-0 overflow-y-auto">
              <div className="text-[10.5px] font-medium mb-1" style={{ color: 'var(--t3)' }}>
                {isCoaxial ? '待调螺钉优先级队列' : '谐振器 / 耦合误差监测列表 (无螺钉模式)'}
              </div>
              {session.guidance.map((g) => {
                const absTurns = Math.abs(g.recommended_turns)
                return (
                  <div
                    key={g.screw_id}
                    className="flex items-center gap-2 px-2 py-1 rounded text-[11px]"
                    style={{
                      background: 'var(--s0)',
                      border: `1px solid ${g.in_tolerance ? 'var(--ok-l)' : 'var(--ln)'}`,
                    }}
                  >
                    <span className="rf-mono font-semibold" style={{ color: 'var(--t1)' }}>
                      {isCoaxial ? g.screw_id : g.label}
                    </span>
                    {isCoaxial && g.screw_spec && (
                      <span
                        className="rf-mono text-[9.5px] px-1 rounded"
                        style={{ background: 'var(--s1)', color: 'var(--t3)' }}
                      >
                        {g.screw_spec}
                      </span>
                    )}
                    <span style={{ color: g.in_tolerance ? 'var(--ok)' : 'var(--t2)' }}>
                      {!isCoaxial
                        ? g.in_tolerance
                          ? '✓ 容差内'
                          : g.kind === 'resonator'
                            ? '频偏待修正'
                            : '耦合待修正'
                        : g.direction === 'aligned'
                          ? '✓ 已对准'
                          : `${g.direction === 'cw' ? '旋入' : '旋出'} ${absTurns.toFixed(2)} 圈 (${Math.abs(g.recommended_mm ?? absTurns * (g.thread_pitch_mm ?? 0.5)).toFixed(2)}mm)`}
                    </span>
                    {g.limit_hit && (
                      <span
                        className="rf-tag bad text-[9px] px-1"
                        title={g.limit_hit === 'max' ? '螺钉已触及最大行程上限，需调整结构杆长' : '螺钉已退至下限，需调整结构杆长'}
                      >
                        {g.limit_hit === 'max' ? '⚠ 上限' : '⚠ 下限'}
                      </span>
                    )}
                    <div className="flex-1" />
                    <span className="rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
                      {g.error_display}
                    </span>
                  </div>
                )
              })}
            </div>
          </div>

          {isCatWide && (
            <SplitResizer
              direction="horizontal"
              onResize={adjustCatLeftW}
              onReset={resetCatLeftW}
              title="拖拽调整左侧 CAT 调谐引导卡宽度（双击重置）"
            />
          )}

          {/* Right Stacked Live VNA Plot + Convergence Plot */}
          <div className="flex-1 min-w-0 grid grid-rows-2 gap-1.5 min-h-[380px]">
            <div className="rf-panel min-h-0">
              <div className="rf-ph">
                <b>实时 VNA S 参数</b>
                <span className="rf-mono text-[10.5px]" style={{ color: 'var(--t3)' }}>
                  Step #{session.step} · {session.selected_group}
                </span>
                <div className="flex-1" />
                {isCoaxial && (
                  <button
                    type="button"
                    disabled={isBusy || sessionExpired || session.converged}
                    onClick={() => void runStep()}
                    className="rf-btn sm ghost"
                    title={sessionExpired ? '历史快照为只读' : session.converged ? '当前会话已达标收敛' : '执行单步调谐并刷新 VNA 帧'}
                  >
                    <StepForward className="w-3 h-3" /> 单步
                  </button>
                )}
              </div>
              <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
                <EChartBox option={vnaOption} className="h-full w-full" />
              </div>
            </div>

            <div className="rf-panel min-h-0">
              <div className="rf-ph">
                <b>收敛曲线 (RL & ||ΔM||)</b>
                <div className="flex-1" />
                <span className="rf-mono text-[10.5px]" style={{ color: 'var(--t3)' }}>
                  共 {session.history.length} 步
                </span>
              </div>
              <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
                <EChartBox option={convergenceOption} className="h-full w-full" />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
