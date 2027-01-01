import { parseTouchstonePreview } from '../../lib/touchstonePreview'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  Download,
  FolderDown,
  Play,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Terminal,
  Upload,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { ApiHttpError, fetchBlob, getJsonEnvelope, postJsonEnvelope } from '../../lib/apiClient'
import { downloadBinaryBlob, downloadTextBlob } from '../../lib/download'
import { getOpenEmsHighQAdvisory, parseOpenEmsProgress } from '../../lib/openemsProgress'
import type { OpenEmsPhase } from '../../lib/openemsProgress'
import { computeMatrixSignature, computePlanarConfigSignature } from '../../lib/requestEpoch'
import {
  type AsmCurrentDesign,
  computeCurrentAsmSessionFingerprint,
  computeRestoredAsmSessionFingerprint,
  matchesAsmSessionParams,
  matchesRestoredAsmSession,
} from '../../lib/externalAsmRecovery'
import { useFilterStore } from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'

interface OpenSourceCaps {
  openems: {
    available: boolean
    python_bindings: boolean
    binary: string | null
    mode?: 'python' | 'native_cli' | 'unavailable'
    octave_binary: string | null
  }
  palace: {
    available: boolean
    palace_binary: string | null
    palace_via_wsl?: boolean
    gmsh_available?: boolean
    gmsh_python?: boolean
    gmsh_binary: string | null
  }
}

interface OpenSourceJobStatus {
  job_id: string
  solver: 'openems' | 'palace'
  filter_kind: string
  status: 'queued' | 'running' | 'completed' | 'failed' | 'stopped' | 'cancelled'
  workdir: string
  files: string[]
  s2p_filename: string | null
  s2p_text: string | null
  em_quality?: {
    status: 'complete' | 'warning' | 'incomplete' | 'anomalous'
    usable_for_optimization: boolean
    port_count: number
    num_points: number
    max_singular_value: number
    max_reciprocity_error: number
    warnings: string[]
    errors: string[]
  } | null
  stdout_tail: string
  stderr_tail: string
  error: string | null
  elapsed_s?: number
  dry_run_export_only: boolean
  originSig?: string
}

const JOB_STATUS_LABELS: Record<string, string> = {
  queued: '排队中',
  running: '求解中',
  completed: '已完成',
  failed: '失败',
  cancelled: '已中止',
  stopped: '已中止',
}

const FDTD_PHASE_LABELS: Record<OpenEmsPhase, string> = {
  ramping: '激励爬坡中',
  decaying: '场能衰减中',
  converged: '已达收敛阈值',
  unknown: '等待遥测',
}

interface ExternalAsmSessionState {
  session_id: string
  originSig?: string
  restoredFromCheckpoint?: boolean
  filter_kind: string
  topology: string
  order: number
  center_freq_mhz: number
  bandwidth_mhz: number
  target_rl_db: number
  matrix_hash?: string
  design_signature?: string
  iteration_count: number
  converged: boolean
  convergence_reason?: string
  current_geometry_hash?: string
  last_rho?: number | null
  idempotent_replay?: boolean
  best_iter: number | null
  best_rl_db: number | null
  best_err_norm: number | null
  trust_radius: number
  lm_lambda: number
  current_vars_mm: Record<string, number>
  current_payload: Record<string, unknown>
  best_vars_mm: Record<string, number>
  best_payload: Record<string, unknown>
  history: Array<{
    iteration: number
    source: string
    passband_rl_db: number
    passband_il_db: number
    err_norm: number
    cme_rmse: number
    trust_region_rho?: number | null
    converged: boolean
    delta_vars_mm: Record<string, number>
    next_vars_mm: Record<string, number>
  }>
  latest_step?: {
    iteration: number
    source: string
    passband_rl_db: number
    passband_il_db: number
    err_norm: number
    cme_rmse: number
    trust_region_rho?: number | null
    converged: boolean
    convergence_reason?: string
    delta_vars_mm: Record<string, number>
    next_vars_mm: Record<string, number>
    freq_mhz?: number[]
    s11_db?: number[]
    s21_db?: number[]
  }
}

const EXTERNAL_ASM_SUPPORTED_KINDS = new Set([
  'coaxial_cavity',
  'siw_cavity',
  'waveguide_iris',
  'microstrip_coupled_line',
  'microstrip_hairpin',
  'microstrip_open_loop',
  'microstrip_interdigital',
  'microstrip_stub_lc',
])

export interface OpenSourceEmCardProps {
  filterKind: string
  centerFreqMhz: number
  bandwidthMhz: number
  buildGeometryPayload: () => Record<string, unknown> | null
  compact?: boolean
}

export function OpenSourceEmCard({
  filterKind,
  centerFreqMhz,
  bandwidthMhz,
  buildGeometryPayload,
  compact = false,
}: OpenSourceEmCardProps) {
  const {
    specOrder,
    specTopology,
    specReturnLossDb,
    activeMatrix,
    goldenMatrix,
    goldenTopology,
    cavityConfig,
    emLiveTuneOverrides,
    diplexerConfig,
    setCmeState,
    setActiveTab,
    setPlanarAsmConverged,
    setEmLiveTuneOverrides,
    recordTuningRound,
    clearStageStale,
    notify,
    hfssPillStatus,
  } = useFilterStore(
    useShallow((s) => ({
      specOrder: s.spec.order,
      specTopology: s.spec.topology,
      specReturnLossDb: s.spec.return_loss_db,
      activeMatrix: s.activeMatrix,
      goldenMatrix: s.goldenResult?.matrix ?? null,
      goldenTopology: s.goldenResult?.topology ?? null,
      cavityConfig: s.cavityConfig,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      diplexerConfig: s.diplexerConfig,
      setCmeState: s.setCmeState,
      setActiveTab: s.setActiveTab,
      setPlanarAsmConverged: s.setPlanarAsmConverged,
      setEmLiveTuneOverrides: s.setEmLiveTuneOverrides,
      recordTuningRound: s.recordTuningRound,
      clearStageStale: s.clearStageStale,
      notify: s.notify,
      hfssPillStatus: s.hfssPillStatus,
    })),
  )

  const [caps, setCaps] = useState<OpenSourceCaps | null>(null)
  const [solver, setSolver] = useState<'openems' | 'palace'>('openems')
  const [exportOnly, setExportOnly] = useState<boolean>(false)
  const [job, setJob] = useState<OpenSourceJobStatus | null>(null)
  const [busy, setBusy] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [zipBusy, setZipBusy] = useState(false)
  const [logsOpen, setLogsOpen] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [extAsmOpen, setExtAsmOpen] = useState(false)
  const [extAsmSession, setExtAsmSession] = useState<ExternalAsmSessionState | null>(null)
  const [extAsmBusy, setExtAsmBusy] = useState(false)
  const [extAsmErr, setExtAsmErr] = useState<string | null>(null)
  const [extAsmDamping, setExtAsmDamping] = useState<number>(1.0)
  const [extAsmMode, setExtAsmMode] = useState<'design_screwless' | 'screw_tune'>('design_screwless')
  const extAsmFileInputRef = useRef<HTMLInputElement | null>(null)
  const mountedRef = useRef(true)
  const capsAbortRef = useRef<AbortController | null>(null)
  const launchAbortRef = useRef<AbortController | null>(null)
  const zipAbortRef = useRef<AbortController | null>(null)
  const extAsmAbortRef = useRef<AbortController | null>(null)
  const extAsmEpochRef = useRef<number>(0)
  const currentDesignSigRef = useRef<string>('')

  const effectiveTopology = goldenTopology ?? specTopology
  const targetRefMatrix = goldenMatrix ?? activeMatrix

  const currentDesignSig = useMemo(
    () =>
      JSON.stringify([
        filterKind,
        Number(centerFreqMhz.toFixed(3)),
        Number(bandwidthMhz.toFixed(3)),
        specOrder,
        specReturnLossDb,
        effectiveTopology,
        computeMatrixSignature(activeMatrix),
        cavityConfig.filterKind,
        cavityConfig.waveguideMode,
        cavityConfig.circularDualMode,
        cavityConfig.material,
        cavityConfig.resonatorMaterial,
        cavityConfig.substratePreset,
        cavityConfig.substrateEr,
        cavityConfig.substrateHeightMm,
        cavityConfig.siwCavityShape,
        cavityConfig.cavityWidthMm,
        cavityConfig.cavityHeightMm,
        cavityConfig.rodLengthMm,
        cavityConfig.tuningScrewDepthMm,
        emLiveTuneOverrides,
        filterKind === 'diplexer_manifold' ? diplexerConfig : null,
      ]),
    [
      filterKind,
      centerFreqMhz,
      bandwidthMhz,
      specOrder,
      specReturnLossDb,
      effectiveTopology,
      activeMatrix,
      cavityConfig,
      emLiveTuneOverrides,
      diplexerConfig,
    ],
  )
  currentDesignSigRef.current = currentDesignSig
  const currentAsmDesign = useMemo<AsmCurrentDesign>(
    () => ({
      filterKind,
      order: specOrder,
      centerFreqMhz,
      bandwidthMhz,
      topology: effectiveTopology,
      returnLossDb: specReturnLossDb,
      matrix: targetRefMatrix,
    }),
    [
      filterKind,
      specOrder,
      centerFreqMhz,
      bandwidthMhz,
      effectiveTopology,
      specReturnLossDb,
      targetRefMatrix,
    ],
  )
  const currentAsmSessionSig = useMemo(
    () => computeCurrentAsmSessionFingerprint(currentAsmDesign),
    [currentAsmDesign],
  )
  const currentAsmSessionSigRef = useRef(currentAsmSessionSig)
  currentAsmSessionSigRef.current = currentAsmSessionSig
  const isJobStale = Boolean(job?.originSig && job.originSig !== currentDesignSig)
  const isExtAsmStale = Boolean(
    extAsmSession?.originSig && extAsmSession.originSig !== currentAsmSessionSig,
  )

  const extAsmSParamOption = useMemo<EChartsOption | null>(() => {
    const st = extAsmSession?.latest_step
    if (!st || !Array.isArray(st.freq_mhz) || st.freq_mhz.length < 2) return null
    const f = st.freq_mhz
    const s11 = st.s11_db ?? []
    const s21 = st.s21_db ?? []
    return {
      animation: false,
      backgroundColor: 'transparent',
      grid: { left: 42, right: 14, top: 26, bottom: 26 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5 },
      },
      legend: { top: 2, textStyle: { color: '#94a3b8', fontSize: 10 } },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        nameGap: 18,
        nameTextStyle: { color: '#94a3b8', fontSize: 9.5 },
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        axisLine: { lineStyle: { color: '#334155' } },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -60,
        max: 2,
        nameTextStyle: { color: '#94a3b8', fontSize: 9.5 },
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        axisLine: { lineStyle: { color: '#334155' } },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        { name: 'S11 (dB)', type: 'line', showSymbol: false, data: f.map((x, i) => [x, s11[i] ?? null]), lineStyle: { color: '#38bdf8', width: 1.8 } },
        { name: 'S21 (dB)', type: 'line', showSymbol: false, data: f.map((x, i) => [x, s21[i] ?? null]), lineStyle: { color: '#fb923c', width: 1.8 } },
      ],
    }
  }, [extAsmSession?.latest_step])

  const extAsmConvOption = useMemo<EChartsOption | null>(() => {
    const hist = extAsmSession?.history
    if (!hist || hist.length === 0) return null
    const iters = hist.map((h) => `#${h.iteration}`)
    return {
      animation: false,
      backgroundColor: 'transparent',
      grid: { left: 40, right: 44, top: 26, bottom: 24 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5 },
      },
      legend: { top: 2, textStyle: { color: '#94a3b8', fontSize: 10 } },
      xAxis: {
        type: 'category',
        data: iters,
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        axisLine: { lineStyle: { color: '#334155' } },
      },
      yAxis: [
        {
          type: 'value',
          name: 'RL (dB)',
          nameTextStyle: { color: '#94a3b8', fontSize: 9.5 },
          axisLabel: { color: '#94a3b8', fontSize: 9.5 },
          axisLine: { lineStyle: { color: '#334155' } },
          splitLine: { lineStyle: { color: '#1e293b' } },
        },
        {
          type: 'value',
          name: '||ΔM||',
          min: 0,
          nameTextStyle: { color: '#94a3b8', fontSize: 9.5 },
          axisLabel: { color: '#94a3b8', fontSize: 9.5 },
          axisLine: { lineStyle: { color: '#334155' } },
          splitLine: { show: false },
        },
      ],
      series: [
        { name: '通带 RL (dB)', type: 'line', yAxisIndex: 0, data: hist.map((h) => h.passband_rl_db), smooth: false, lineStyle: { color: '#34d399', width: 2 }, itemStyle: { color: '#34d399' } },
        { name: '||ΔM|| 残差', type: 'line', yAxisIndex: 1, data: hist.map((h) => h.err_norm), lineStyle: { color: '#fbbf24', type: 'dashed', width: 1.6 }, itemStyle: { color: '#fbbf24' } },
      ],
    }
  }, [extAsmSession?.history])

  const refreshCaps = async () => {
    capsAbortRef.current?.abort()
    const ctrl = new AbortController()
    capsAbortRef.current = ctrl
    try {
      const { data: c } = await getJsonEnvelope<OpenSourceCaps>(
        '/api/v1/em/opensource/capabilities',
        { signal: ctrl.signal, timeoutMs: 15_000 },
      )
      if (!ctrl.signal.aborted && mountedRef.current && c) {
        setCaps(c)
        if (!c.openems.available && c.palace.available) {
          setSolver('palace')
        }
        if (!c.openems.available && !c.palace.available) {
          setExportOnly(true)
        }
      }
    } catch {
      // Non-fatal: capability probe can be retried
    }
  }

  useEffect(() => {
    mountedRef.current = true
    void refreshCaps()
    return () => {
      mountedRef.current = false
      extAsmEpochRef.current += 1
      capsAbortRef.current?.abort()
      launchAbortRef.current?.abort()
      zipAbortRef.current?.abort()
      extAsmAbortRef.current?.abort()
    }
  }, [])

  const pollAbortRef = useRef<AbortController | null>(null)
  const isPolling = job?.status === 'queued' || job?.status === 'running'
  useEffect(() => {
    const activeJobId = job?.job_id
    if (!activeJobId || !isPolling) return
    let cancelled = false
    let timerId: number | null = null
    let consecutiveFailures = 0

    const failJob = (msg: string) => {
      if (cancelled || !mountedRef.current) return
      setStopping(false)
      setJob((prev) =>
        prev && prev.job_id === activeJobId
          ? {
              ...prev,
              status: 'failed',
              error: msg,
            }
          : prev,
      )
    }

    const pollOnce = async () => {
      if (cancelled || !mountedRef.current) return
      const controller = new AbortController()
      pollAbortRef.current = controller
      let lastStatus = 0
      try {
        const { data } = await getJsonEnvelope<OpenSourceJobStatus>(
          `/api/v1/em/opensource/jobs/${encodeURIComponent(activeJobId)}`,
          { signal: controller.signal, timeoutMs: 15_000, fallbackError: '轮询开源求解状态失败' },
        )
        if (!cancelled && mountedRef.current && data) {
          consecutiveFailures = 0
          setJob((prev) =>
            prev && prev.job_id !== activeJobId ? prev : { ...data, originSig: prev?.originSig },
          )
          if (data.status === 'queued' || data.status === 'running') {
            timerId = window.setTimeout(() => void pollOnce(), 2000)
          } else {
            setStopping(false)
            if (
              data.status === 'completed' &&
              job?.originSig &&
              job.originSig === currentDesignSigRef.current
            ) {
              clearStageStale('hfss')
            }
          }
          return
        }
        consecutiveFailures += 1
      } catch (e) {
        if (cancelled || !mountedRef.current) return
        if (e instanceof ApiHttpError && e.status === 404) {
          failJob('后端任务已丢失或服务已重启 (HTTP 404)，可点击重置')
          return
        }
        if (e instanceof ApiHttpError) lastStatus = e.status
        consecutiveFailures += 1
      }
      if (consecutiveFailures >= 3) {
        failJob(
          lastStatus
            ? `后端状态轮询连续失败 3 次 (HTTP ${lastStatus})，任务可能已中断，可点击重置`
            : '后端状态轮询连续失败 3 次（网络或服务连接中断），可点击重置',
        )
        return
      }
      if (!cancelled && mountedRef.current) {
        timerId = window.setTimeout(() => void pollOnce(), 2500)
      }
    }

    timerId = window.setTimeout(() => void pollOnce(), 2000)
    return () => {
      cancelled = true
      if (timerId !== null) window.clearTimeout(timerId)
      pollAbortRef.current?.abort()
    }
  }, [job?.job_id, isPolling])

  useEffect(() => {
    if (!isPolling) {
      setStopping(false)
    }
  }, [isPolling])

  const handleForceReset = () => {
    pollAbortRef.current?.abort()
    setStopping(false)
    setErr(null)
    setJob(null)
  }

  useEffect(() => {
    if (job?.status === 'failed') {
      setLogsOpen(true)
    }
  }, [job?.status])

  const selectedAvail = caps ? caps[solver].available : false
  const isHighQCavity =
    filterKind === 'coaxial_cavity' ||
    filterKind === 'waveguide_iris' ||
    filterKind === 'waveguide_circular' ||
    filterKind === 'dielectric_resonator' ||
    filterKind === 'diplexer_manifold'

  const handleLaunch = async () => {
    const geom = buildGeometryPayload()
    if (!geom) {
      setErr('请先完成耦合矩阵综合与 3D 几何装配。')
      return
    }
    pollAbortRef.current?.abort()
    launchAbortRef.current?.abort()
    const ctrl = new AbortController()
    launchAbortRef.current = ctrl
    const launchSig = currentDesignSig
    setBusy(true)
    setErr(null)
    try {
      const useExportOnly = exportOnly || !selectedAvail
      const { data: nextJob } = await postJsonEnvelope<OpenSourceJobStatus>(
        '/api/v1/em/opensource/launch',
        {
          solver,
          filter_kind: filterKind,
          center_freq_mhz: centerFreqMhz,
          bandwidth_mhz: bandwidthMhz,
          geometry_payload: geom,
          dry_run_export_only: useExportOnly,
        },
        { signal: ctrl.signal, fallbackError: '启动开源求解失败', timeoutMs: 60_000 },
      )
      if (ctrl.signal.aborted || !mountedRef.current) return
      setJob({ ...nextJob, originSig: launchSig })
      if (useExportOnly) {
        notify(
          'success',
          `已生成 ${solver.toUpperCase()} 全套求解包`,
          `共 ${nextJob.files.length} 个文件，输出目录: ${nextJob.workdir}`,
        )
      }
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (mountedRef.current) setErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (launchAbortRef.current === ctrl) launchAbortRef.current = null
      if (mountedRef.current) setBusy(false)
    }
  }

  const handleStop = async () => {
    if (!job?.job_id || stopping) return
    const targetJobId = job.job_id
    pollAbortRef.current?.abort()
    setStopping(true)
    setErr(null)
    try {
      const { data: stoppedJob } = await postJsonEnvelope<OpenSourceJobStatus>(
        `/api/v1/em/opensource/jobs/${encodeURIComponent(targetJobId)}/stop`,
        {},
        { fallbackError: '停止任务失败', timeoutMs: 20_000 },
      )
      if (mountedRef.current && stoppedJob) {
        setJob((prev) => ({ ...stoppedJob, originSig: prev?.originSig }))
        notify('warning', '已中止开源全波求解任务', `任务 ${targetJobId} 已终止`)
      }
    } catch (e) {
      if (mountedRef.current) {
        if (e instanceof ApiHttpError && e.status === 404) {
          setJob((prev) =>
            prev && prev.job_id === targetJobId
              ? {
                  ...prev,
                  status: 'failed',
                  error: '后端任务已丢失或服务已重启 (HTTP 404)，可点击重置',
                }
              : prev,
          )
        } else {
          setErr(e instanceof Error ? e.message : String(e))
        }
      }
    } finally {
      if (mountedRef.current) {
        setStopping(false)
      }
    }
  }

  const handleDownloadZip = async () => {
    if (!job?.job_id || zipBusy) return
    zipAbortRef.current?.abort()
    const ctrl = new AbortController()
    zipAbortRef.current = ctrl
    setZipBusy(true)
    setErr(null)
    try {
      const blob = await fetchBlob(
        `/api/v1/em/opensource/jobs/${encodeURIComponent(job.job_id)}/bundle.zip`,
        { signal: ctrl.signal, fallbackError: '下载求解包 ZIP 失败', timeoutMs: 60_000 },
      )
      if (ctrl.signal.aborted || !mountedRef.current) return
      downloadBinaryBlob(`${job.job_id}_bundle.zip`, blob)
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (mountedRef.current) setErr(e instanceof Error ? e.message : '下载求解包 ZIP 失败')
    } finally {
      if (zipAbortRef.current === ctrl) zipAbortRef.current = null
      if (mountedRef.current) setZipBusy(false)
    }
  }

  const handleCopyWorkdir = async () => {
    if (!job?.workdir) return
    try {
      await navigator.clipboard.writeText(job.workdir)
      notify('info', '已复制求解目录路径', job.workdir)
    } catch {
      notify('warning', '剪贴板复制失败', job.workdir)
    }
  }

  const isThreePortResult = Boolean(
    job?.s2p_filename?.toLowerCase().endsWith('.s3p') || filterKind === 'diplexer_manifold',
  )

  const handleDownloadS2p = () => {
    if (!job?.s2p_text) return
    const fallbackExt = isThreePortResult ? 's3p' : 's2p'
    downloadTextBlob(job.s2p_filename || `${job.job_id}.${fallbackExt}`, job.s2p_text)
  }

  const handleSendToCme = () => {
    if (!job?.s2p_text || isThreePortResult) return
    if (isJobStale) {
      notify(
        'warning',
        '当前设计已变更，历史开源求解结果不可直接送入 CME',
        '请针对当前指标与结构重新运行开源全波求解后再导入 CME 诊断',
      )
      return
    }
    setCmeState({
      s2pText: job.s2p_text,
      sourceLabel: `${job.solver.toUpperCase()} (${job.s2p_filename || 'result.s2p'})`,
      result: null,
    })
    setActiveTab('cme')
    notify('success', '已送入 Stage ④ CME 诊断', `来源: ${job.solver.toUpperCase()} / ${job.s2p_filename}`)
  }

  const supportsExternalAsm =
    EXTERNAL_ASM_SUPPORTED_KINDS.has(filterKind) &&
    !(filterKind === 'waveguide_iris' && cavityConfig.waveguideMode === 'circular')

  const isAsmSessionFingerprintFresh = (session: ExternalAsmSessionState | null): boolean => {
    if (!session?.originSig) return false
    const currentSig = currentAsmSessionSigRef.current
    if (session.originSig !== currentSig) return false
    if (session.restoredFromCheckpoint) {
      return computeRestoredAsmSessionFingerprint(session) === currentSig
    }
    return true
  }

  const handleStartExtAsm = async () => {
    if (!supportsExternalAsm) return
    const geom = buildGeometryPayload()
    if (!geom || !targetRefMatrix) {
      setExtAsmErr('请先在阶段 ① 完成耦合矩阵综合并在阶段 ② 生成基础几何。')
      return
    }
    extAsmAbortRef.current?.abort()
    const ctrl = new AbortController()
    extAsmAbortRef.current = ctrl
    const myEpoch = ++extAsmEpochRef.current
    const launchSig = currentAsmSessionSig
    setExtAsmBusy(true)
    setExtAsmErr(null)
    try {
      const { data } = await postJsonEnvelope<ExternalAsmSessionState>(
        '/api/v1/em/asm/session/start',
        {
          filter_kind: filterKind,
          matrix: targetRefMatrix,
          topology: effectiveTopology,
          center_freq_mhz: centerFreqMhz,
          bandwidth_mhz: bandwidthMhz,
          base_payload: geom,
          target_rl_db: Math.max(14, specReturnLossDb),
          snap_grid_mm: filterKind === 'coaxial_cavity' ? 0.01 : 0.005,
          symmetric: true,
          ...(filterKind === 'coaxial_cavity' ? { mode: extAsmMode } : {}),
        },
        { signal: ctrl.signal, fallbackError: '启动跨平台外部 ASM 会话失败', timeoutMs: 25_000 },
      )
      if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== extAsmEpochRef.current) return
      if (data) {
        setExtAsmSession({ ...data, originSig: launchSig, restoredFromCheckpoint: false })
        setExtAsmOpen(true)
        notify('success', '已建立交互式外部 S2P ASM 闭环会话', `会话 ${data.session_id} · 共 ${Object.keys(data.current_vars_mm).length} 个优化变量`)
      }
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setExtAsmErr(e instanceof Error ? e.message : String(e))
      setExtAsmOpen(true)
    } finally {
      if (mountedRef.current && extAsmAbortRef.current === ctrl) {
        extAsmAbortRef.current = null
        setExtAsmBusy(false)
      }
    }
  }

  const handleResumeLastExtAsm = async () => {
    if (extAsmBusy) return
    extAsmAbortRef.current?.abort()
    const ctrl = new AbortController()
    extAsmAbortRef.current = ctrl
    const myEpoch = ++extAsmEpochRef.current
    const designNow = currentAsmDesign
    setExtAsmBusy(true)
    setExtAsmErr(null)
    try {
      const qs = new URLSearchParams({ filter_kind: filterKind, limit: '10' })
      const { data: listData } = await getJsonEnvelope<
        Array<{
          session_id: string
          filter_kind?: string
          topology?: string
          order: number
          center_freq_mhz: number
          bandwidth_mhz: number
          target_rl_db?: number
          matrix_hash?: string
          design_signature?: string
          iteration_count: number
        }>
      >(`/api/v1/em/asm/sessions?${qs.toString()}`, {
        signal: ctrl.signal,
        fallbackError: '查询历史外部 ASM 会话失败',
        timeoutMs: 12_000,
      })
      if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== extAsmEpochRef.current) return
      const candidates = (listData || []).filter((item) =>
        matchesAsmSessionParams(item, designNow),
      )
      if (candidates.length === 0) {
        const msg = '未找到与当前设计匹配的检查点'
        setExtAsmErr(msg)
        notify(
          'warning',
          msg,
          `当前设计 (${filterKind} · N=${specOrder} · f0=${centerFreqMhz} MHz · BW=${bandwidthMhz} MHz · ${effectiveTopology.toUpperCase()}) 没有参数一致的持久化外部 ASM 会话，未载入任何旧设计。`,
        )
        return
      }
      for (const cand of candidates) {
        let restored: ExternalAsmSessionState | null = null
        try {
          const { data } = await getJsonEnvelope<ExternalAsmSessionState>(
            `/api/v1/em/asm/session/${encodeURIComponent(cand.session_id)}`,
            { signal: ctrl.signal, fallbackError: '恢复外部 ASM 会话失败', timeoutMs: 15_000 },
          )
          restored = data ?? null
        } catch (e) {
          if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
          restored = null
        }
        if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== extAsmEpochRef.current) return
        if (!restored || !matchesRestoredAsmSession(restored, designNow)) continue
        // Rebuild originSig strictly from the restored session's own params/payload, never from launchSig.
        const restoredOriginSig = computeRestoredAsmSessionFingerprint(restored)
        setExtAsmSession({
          ...restored,
          originSig: restoredOriginSig,
          restoredFromCheckpoint: true,
        })
        setExtAsmOpen(true)
        notify(
          'success',
          `已从磁盘检查点恢复外部 ASM 会话 ${restored.session_id}`,
          `已恢复 ${restored.iteration_count} 轮历史 · 几何签名 ${restored.current_geometry_hash ?? '--'}${restored.design_signature ? ` · 设计签名 ${restored.design_signature}` : ''}`,
        )
        return
      }
      const msg = '未找到与当前设计匹配的检查点'
      setExtAsmErr(msg)
      notify(
        'warning',
        msg,
        '历史外部 ASM 检查点的完整参数或矩阵指纹与当前设计不一致，已拒绝悄悄载入旧设计。',
      )
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setExtAsmErr(e instanceof Error ? e.message : String(e))
      setExtAsmOpen(true)
    } finally {
      if (mountedRef.current && extAsmAbortRef.current === ctrl) {
        extAsmAbortRef.current = null
        setExtAsmBusy(false)
      }
    }
  }

  const handleStepExtAsm = async (opts: { opensourceJobId?: string; s2pText?: string; label?: string }) => {
    if (!extAsmSession || extAsmBusy || isExtAsmStale) return
    if (!isAsmSessionFingerprintFresh(extAsmSession)) {
      notify(
        'warning',
        '当前设计与外部 ASM 会话指纹不一致，已禁止推进',
        '请基于当前设计重新启动 ASM 会话后再导入 .s2p',
      )
      return
    }
    extAsmAbortRef.current?.abort()
    const ctrl = new AbortController()
    extAsmAbortRef.current = ctrl
    const myEpoch = ++extAsmEpochRef.current
    const keptSig = extAsmSession.originSig
    setExtAsmBusy(true)
    setExtAsmErr(null)
    try {
      const { data } = await postJsonEnvelope<ExternalAsmSessionState>(
        `/api/v1/em/asm/session/${encodeURIComponent(extAsmSession.session_id)}/step`,
        {
          opensource_job_id: opts.opensourceJobId ?? null,
          s2p_text: opts.s2pText ?? null,
          damping_factor: extAsmDamping,
          expected_iteration: extAsmSession.iteration_count,
          expected_geometry_hash: extAsmSession.current_geometry_hash ?? null,
        },
        { signal: ctrl.signal, fallbackError: '外部 ASM 步进失败', timeoutMs: 90_000 },
      )
      if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== extAsmEpochRef.current) return
      if (data) {
        const nextSession: ExternalAsmSessionState = {
          ...data,
          originSig: keptSig,
          restoredFromCheckpoint: extAsmSession.restoredFromCheckpoint,
        }
        setExtAsmSession(nextSession)
        if (isAsmSessionFingerprintFresh(nextSession)) {
          clearStageStale('hfss')
        }
        const step = data.latest_step
        if (data.idempotent_replay) {
          notify('info', '检测到完全相同的 S2P 重复提交，已保持当前轮次状态不重复推进')
          return
        }
        const rhoTxt =
          typeof step?.trust_region_rho === 'number' ? ` · ρ=${step.trust_region_rho.toFixed(2)}` : ''
        notify(
          data.converged ? 'success' : 'info',
          data.converged
            ? `外部 ASM 已达标收敛 (RL ${step?.passband_rl_db.toFixed(1) ?? '--'} dB)`
            : `外部 ASM 步进 #${step?.iteration ?? data.iteration_count} 完成`,
          step
            ? `RL ${step.passband_rl_db.toFixed(1)} dB · ||ΔM|| ${step.err_norm.toFixed(4)}${rhoTxt} · 已保存检查点`
            : opts.label,
        )
      }
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setExtAsmErr(e instanceof Error ? e.message : String(e))
      setExtAsmOpen(true)
    } finally {
      if (mountedRef.current && extAsmAbortRef.current === ctrl) {
        extAsmAbortRef.current = null
        setExtAsmBusy(false)
      }
    }
  }

  const handleRollbackExtAsm = async () => {
    if (!extAsmSession || extAsmBusy || isExtAsmStale || extAsmSession.best_iter == null) return
    if (!isAsmSessionFingerprintFresh(extAsmSession)) {
      notify(
        'warning',
        '当前设计与外部 ASM 会话指纹不一致，已禁止回退写回',
        '请基于当前设计重新启动 ASM 会话',
      )
      return
    }
    extAsmAbortRef.current?.abort()
    const ctrl = new AbortController()
    extAsmAbortRef.current = ctrl
    const myEpoch = ++extAsmEpochRef.current
    const keptSig = extAsmSession.originSig
    setExtAsmBusy(true)
    setExtAsmErr(null)
    try {
      const { data } = await postJsonEnvelope<ExternalAsmSessionState>(
        `/api/v1/em/asm/session/${encodeURIComponent(extAsmSession.session_id)}/rollback`,
        { target_iteration: extAsmSession.best_iter },
        { signal: ctrl.signal, fallbackError: '外部 ASM 回退失败', timeoutMs: 15_000 },
      )
      if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== extAsmEpochRef.current) return
      if (data) {
        setExtAsmSession({
          ...data,
          originSig: keptSig,
          restoredFromCheckpoint: extAsmSession.restoredFromCheckpoint,
        })
        notify('info', `已回退外部 ASM 至历史最优轮次 #${extAsmSession.best_iter}`)
      }
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setExtAsmErr(e instanceof Error ? e.message : String(e))
      setExtAsmOpen(true)
    } finally {
      if (mountedRef.current && extAsmAbortRef.current === ctrl) {
        extAsmAbortRef.current = null
        setExtAsmBusy(false)
      }
    }
  }

  const handleApplyExtAsmToStage2 = (useBest = false) => {
    if (!extAsmSession) return
    const currentSig = currentAsmSessionSigRef.current
    const restoredOwnSig = extAsmSession.restoredFromCheckpoint
      ? computeRestoredAsmSessionFingerprint(extAsmSession)
      : extAsmSession.originSig
    if (
      isExtAsmStale ||
      !extAsmSession.originSig ||
      extAsmSession.originSig !== currentSig ||
      restoredOwnSig !== currentSig
    ) {
      notify(
        'warning',
        '当前设计与外部 ASM 会话指纹不一致，已禁止写回 Stage ②',
        '恢复的检查点必须与当前规格、拓扑及矩阵指纹完全匹配，请重新启动或重建 ASM 会话',
      )
      return
    }
    const payload = useBest && Object.keys(extAsmSession.best_payload || {}).length > 0
      ? extAsmSession.best_payload
      : extAsmSession.current_payload
    const vars = useBest && Object.keys(extAsmSession.best_vars_mm || {}).length > 0
      ? extAsmSession.best_vars_mm
      : extAsmSession.current_vars_mm
    if (!payload || Object.keys(payload).length === 0) return

    if (extAsmSession.filter_kind === 'coaxial_cavity') {
      const rods = Array.isArray(payload.rod_lengths_mm)
        ? (payload.rod_lengths_mm as number[]).map((v) => Number(Number(v).toFixed(4)))
        : null
      const isOpen = payload.channel_mode === 'open_channel'
      const rawSeq = isOpen ? payload.post_spacings_mm : payload.iris_widths_mm
      const seq = Array.isArray(rawSeq)
        ? (rawSeq as number[]).map((v) => Number(Number(v).toFixed(4)))
        : null
      const taps =
        Array.isArray(payload.tap_heights_mm) && payload.tap_heights_mm.length >= 2
          ? ([Number(Number(payload.tap_heights_mm[0]).toFixed(4)), Number(Number(payload.tap_heights_mm[1]).toFixed(4))] as [number, number])
          : null
      const payloadScrews = Array.isArray(payload.tuning_screw_depths_mm)
        ? (payload.tuning_screw_depths_mm as number[]).map((v) => Number(Number(v).toFixed(4)))
        : null
      const payloadIrisScrews = Array.isArray(payload.iris_screw_depths_mm)
        ? (payload.iris_screw_depths_mm as number[]).map((v) => Number(Number(v).toFixed(4)))
        : null
      const parseTripletRecord = (raw: unknown): Record<string, number> | null => {
        if (!Array.isArray(raw) || raw.length === 0) return null
        const outMap: Record<string, number> = {}
        for (const item of raw) {
          if (Array.isArray(item) && item.length === 3) {
            const ci = Number(item[0])
            const cj = Number(item[1])
            const val = Number(item[2])
            if (Number.isInteger(ci) && Number.isInteger(cj) && Number.isFinite(val)) {
              outMap[`${ci + 1}-${cj + 1}`] = Number(val.toFixed(4))
            }
          }
        }
        return Object.keys(outMap).length > 0 ? outMap : null
      }
      const crossPens = parseTripletRecord(payload.cross_probe_pens_mm)
      const crossWidths = parseTripletRecord(payload.cross_iris)
      const curScrews =
        payloadScrews && payloadScrews.length === extAsmSession.order
          ? payloadScrews
          : emLiveTuneOverrides.perScrewDepths && emLiveTuneOverrides.perScrewDepths.length === extAsmSession.order
            ? [...emLiveTuneOverrides.perScrewDepths]
            : Array.from({ length: extAsmSession.order }, () => cavityConfig.tuningScrewDepthMm)
      setEmLiveTuneOverrides({
        perRodLengths: rods,
        perIrisWidths: seq,
        overrideTapHeights: taps,
        ...(payloadScrews ? { perScrewDepths: payloadScrews } : {}),
        ...(payloadIrisScrews ? { perIrisScrewDepths: payloadIrisScrews } : {}),
        ...(crossPens ? { perCrossPens: crossPens } : {}),
        ...(crossWidths ? { perCrossWidths: crossWidths } : {}),
      })
      recordTuningRound({
        label: useBest ? '外部 ASM 最优' : `外部 ASM #${extAsmSession.iteration_count}`,
        source: 'asm',
        screwDepths: curScrews,
        rodLengths: rods,
        irisWidths: seq,
        tapHeights: taps,
        rlDb: useBest
          ? extAsmSession.best_rl_db
          : (extAsmSession.latest_step?.passband_rl_db ?? extAsmSession.best_rl_db),
        converged: extAsmSession.converged,
        pinned: useBest,
      })
      notify(
        'success',
        '已将外部 ASM 建议尺寸写回同轴 3D 活调状态',
        '可直接重新启动 openEMS / Palace 下一轮求解或导出 STEP/DXF/pyAEDT',
      )
      return
    }

    setPlanarAsmConverged({
      filterKind: extAsmSession.filter_kind,
      order: extAsmSession.order,
      centerFreqMhz: extAsmSession.center_freq_mhz,
      bandwidthMhz: extAsmSession.bandwidth_mhz,
      substratePreset: cavityConfig.substratePreset,
      configSig: computePlanarConfigSignature(cavityConfig, extAsmSession.filter_kind),
      matrixSig: computeMatrixSignature(targetRefMatrix),
      jobId: extAsmSession.session_id,
      status: extAsmSession.converged ? 'converged' : 'running',
      bestRlDb: extAsmSession.best_rl_db,
      bestIlDb: extAsmSession.latest_step?.passband_il_db ?? null,
      bestVarsMm: { ...vars },
      bestPayload: { ...payload },
      updatedAt: Date.now(),
    })
    notify(
      'success',
      '已将外部 ASM 建议尺寸写回 Stage ② 与工作区',
      '后续 openEMS / Palace 打包求解及 STEP / DXF / Gerber 交付将自动采用更新尺寸',
    )
  }

  const s2pPreview = useMemo(
    () => (job?.s2p_text ? parseTouchstonePreview(job.s2p_text, job.s2p_filename) : null),
    [job?.s2p_text, job?.s2p_filename],
  )

  const chartOption = useMemo<EChartsOption>(() => {
    if (!s2pPreview) return {}
    const series: EChartsOption['series'] =
      s2pPreview.numPorts === 3
        ? [
            {
              name: 'S11 Common (P1)',
              type: 'line',
              showSymbol: false,
              data: s2pPreview.freqMhz.map((f, i) => [f, s2pPreview.s11Db[i]]),
              lineStyle: { color: '#38bdf8', width: 1.8 },
            },
            {
              name: 'S21 Ch1 (P2)',
              type: 'line',
              showSymbol: false,
              data: s2pPreview.freqMhz.map((f, i) => [f, s2pPreview.s21Db[i]]),
              lineStyle: { color: '#fb923c', width: 2.0 },
            },
            {
              name: 'S31 Ch2 (P3)',
              type: 'line',
              showSymbol: false,
              data: s2pPreview.freqMhz.map((f, i) => [f, s2pPreview.s31Db?.[i] ?? -80]),
              lineStyle: { color: '#34d399', width: 2.0 },
            },
            ...(s2pPreview.s32Db && s2pPreview.s32Db.length > 0
              ? [
                  {
                    name: 'S32 Isolation',
                    type: 'line' as const,
                    showSymbol: false,
                    data: s2pPreview.freqMhz.map((f, i) => [f, s2pPreview.s32Db?.[i] ?? -80]),
                    lineStyle: { color: '#a78bfa', width: 1.5, type: 'dashed' as const },
                  },
                ]
              : []),
          ]
        : [
            {
              name: 'S11 (dB)',
              type: 'line',
              showSymbol: false,
              data: s2pPreview.freqMhz.map((f, i) => [f, s2pPreview.s11Db[i]]),
              lineStyle: { color: '#38bdf8', width: 1.8 },
            },
            {
              name: 'S21 (dB)',
              type: 'line',
              showSymbol: false,
              data: s2pPreview.freqMhz.map((f, i) => [f, s2pPreview.s21Db[i]]),
              lineStyle: { color: '#fbbf24', width: 2.0 },
            },
          ]
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5, fontFamily: 'monospace' },
      },
      legend: {
        type: 'scroll',
        top: 0,
        left: 42,
        right: 14,
        textStyle: { color: '#94a3b8', fontSize: 10 },
        pageIconColor: '#94a3b8',
        pageTextStyle: { color: '#94a3b8', fontSize: 9 },
      },
      grid: { left: 42, right: 14, top: 24, bottom: 24 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        nameTextStyle: { color: '#94a3b8', fontSize: 9.5 },
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        min: -60,
        max: 2,
        name: 'dB',
        nameTextStyle: { color: '#94a3b8', fontSize: 9.5 },
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series,
    }
  }, [s2pPreview])

  // Local Ansys HFSS readiness from the global top-bar pill (version is populated once AEDT is detected;
  // active stages `ready`/`completed`/`analyzing`/`updating` also imply a live local install).
  const hfssReady = Boolean(
    hfssPillStatus &&
      (hfssPillStatus.stage === 'ready' ||
        hfssPillStatus.stage === 'completed' ||
        hfssPillStatus.stage === 'analyzing' ||
        hfssPillStatus.stage === 'updating' ||
        hfssPillStatus.version.trim().length > 0),
  )

  const openemsAdvisory = useMemo(
    () =>
      getOpenEmsHighQAdvisory({
        solver,
        exportOnly: exportOnly || !selectedAvail,
        filterKind,
        centerFreqMhz,
        bandwidthMhz,
        openemsMode: caps?.openems.mode,
        palaceAvailable: Boolean(caps?.palace.available),
        hfssReady,
      }),
    [solver, exportOnly, selectedAvail, filterKind, centerFreqMhz, bandwidthMhz, caps, hfssReady],
  )

  const fdtdEndCriteriaDb = filterKind === 'waveguide_iris' ? -50 : -40
  const fdtdProgress = useMemo(
    () => parseOpenEmsProgress(job?.stdout_tail ?? '', job?.stderr_tail ?? '', fdtdEndCriteriaDb),
    [job?.stdout_tail, job?.stderr_tail, fdtdEndCriteriaDb],
  )

  const fdtdEnergyTxt =
    fdtdProgress.energyDb != null
      ? `${fdtdProgress.energyDb <= 0 ? '-' : '+'}${Math.abs(fdtdProgress.energyDb).toFixed(2)} dB`
      : '—'
  const fdtdTimestepTxt =
    fdtdProgress.timestep != null ? `#${fdtdProgress.timestep.toLocaleString('en-US')}` : '—'
  const fdtdSpeedTxt =
    fdtdProgress.speedMcs != null ? `${fdtdProgress.speedMcs.toFixed(1)} MC/s` : '—'
  const hasFdtdTelemetry =
    fdtdProgress.timestep !== null ||
    fdtdProgress.energyDb !== null ||
    fdtdProgress.hasGeometryWarning
  const isTerminalWithLogs =
    (job?.status === 'completed' ||
      job?.status === 'stopped' ||
      job?.status === 'cancelled' ||
      job?.status === 'failed') &&
    Boolean(job.stdout_tail?.trim() || job.stderr_tail?.trim())
  const showFdtdTelemetry =
    job?.solver === 'openems' &&
    !job.dry_run_export_only &&
    (job.status === 'running' || isTerminalWithLogs) &&
    hasFdtdTelemetry

  const hasLogs = Boolean(job && ((job.stdout_tail && job.stdout_tail.trim()) || (job.stderr_tail && job.stderr_tail.trim())))

  return (
    <div
      className="rounded-lg p-2.5 space-y-2 text-[11px]"
      style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
          <Cpu className="h-3.5 w-3.5" style={{ color: 'var(--ac)' }} />
          <span>开源全波求解器 (openEMS FDTD / AWS Palace FEM)</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={`rf-tag rf-mono text-[10px] ${caps?.openems.available ? 'ok' : ''}`}
            title={
              caps?.openems.available
                ? caps.openems.mode === 'native_cli'
                  ? `内置 openEMS 原生 FDTD 引擎已就绪 (${caps.openems.binary || 'openEMS.exe'})`
                  : 'Python CSXCAD + openEMS 已就绪'
                : '可选组件，未安装不影响本机 HFSS；仍可一键打包导出完整脚本与网格'
            }
          >
            openEMS {caps ? (caps.openems.available ? '✓ 就绪' : '未安装') : '...'}
          </span>
          <span
            className={`rf-tag rf-mono text-[10px] ${caps?.palace.gmsh_available ? 'ok' : ''}`}
            title={
              caps?.palace.gmsh_available
                ? '内置 Gmsh 3D 四面体网格剖分引擎已就绪（可直接生成 .msh 网格）'
                : '未检测到 Gmsh'
            }
          >
            Gmsh {caps ? (caps.palace.gmsh_available ? '✓ 就绪' : '未安装') : '...'}
          </span>
          <span
            className={`rf-tag rf-mono text-[10px] ${caps?.palace.available ? 'ok' : ''}`}
            title={
              caps?.palace.available
                ? caps.palace.palace_via_wsl
                  ? '已通过本机 WSL2 自动桥接 AWS Palace FEM 求解器'
                  : '本地 AWS Palace FEM 求解器已就绪'
                : 'AWS Palace 官方仅支持 Linux/WSL2；导出 ZIP 包内将附带 Gmsh 脚本与配置'
            }
          >
            Palace{' '}
            {caps
              ? caps.palace.available
                ? caps.palace.palace_via_wsl
                  ? '✓ 就绪(WSL2)'
                  : '✓ 就绪'
                : '需WSL2'
              : '...'}
          </span>
          <button
            type="button"
            onClick={() => void refreshCaps()}
            className="rf-btn sm ghost"
            title="重新探测本地开源求解器"
          >
            <RefreshCw className="h-3 w-3" />
          </button>
        </div>
      </div>

      {!compact && !openemsAdvisory && (
        <div
          className="rounded px-2 py-1 text-[10px] leading-snug"
          style={{ background: 'var(--s1)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
        >
          {isHighQCavity
            ? '选型建议：高 Q 金属腔体 / 波导 / DR 优先使用本机 HFSS 频域 FEM（FDTD 衰减周期较长）；无 HFSS 许可证时可选 AWS Palace FEM 或直接打包下载 ZIP 到外部工作站求解。'
            : '选型建议：微带 / SIW 平面结构适合先用 openEMS (FDTD) 或 Palace (FEM) 免费快算，再回 HFSS 精修；本机未安装时可直接导出完整 ZIP 求解包。'}
        </div>
      )}

      {openemsAdvisory && (
        <div
          className={`rf-banner ${openemsAdvisory.level === 'warn' ? 'warn' : 'info'} items-start text-[10.5px]`}
          role="status"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
          <div className="min-w-0 flex-1 space-y-0.5">
            <div className="font-semibold">{openemsAdvisory.title}</div>
            <div className="leading-snug">{openemsAdvisory.detail}</div>
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSolver('openems')}
            className={`rf-btn sm ${solver === 'openems' ? 'pri' : 'ghost'}`}
          >
            openEMS FDTD
          </button>
          <button
            type="button"
            onClick={() => setSolver('palace')}
            className={`rf-btn sm ${solver === 'palace' ? 'pri' : 'ghost'}`}
          >
            AWS Palace FEM
          </button>
          <label className="flex items-center gap-1 cursor-pointer select-none ml-1" style={{ color: 'var(--t2)' }}>
            <input
              type="checkbox"
              checked={exportOnly || !selectedAvail}
              disabled={!selectedAvail}
              onChange={(e) => setExportOnly(e.target.checked)}
            />
            <span>仅打包导出求解文件（本机不运行）</span>
          </label>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => void handleLaunch()}
            disabled={busy || isPolling}
            className="rf-btn sm pri"
            title={
              isPolling
                ? '开源全波求解器正在运行中，请等待完成或先点击停止/强制重置'
                : busy
                  ? '正在提交求解任务或打包求解文件…'
                  : exportOnly || !selectedAvail
                    ? `生成完整的 ${solver.toUpperCase()} 几何、网格与运行脚本压缩包`
                    : `使用本机 ${solver.toUpperCase()} 执行开源全波电磁仿真`
            }
          >
            {exportOnly || !selectedAvail ? (
              <>
                <FolderDown className="h-3 w-3" /> {busy ? '生成中...' : '生成完整求解包'}
              </>
            ) : (
              <>
                <Play className="h-3 w-3" /> {isPolling ? '本地求解中...' : `启动本地 ${solver.toUpperCase()}`}
              </>
            )}
          </button>
          {isPolling && (
            <button
              type="button"
              onClick={() => void handleStop()}
              disabled={stopping}
              className="rf-btn sm ghost"
              title={
                stopping
                  ? '正在向后端发送中止指令，请稍候…'
                  : '立即中止正在运行的开源全波求解进程'
              }
            >
              <Square className="h-3 w-3" /> {stopping ? '停止中...' : '停止求解'}
            </button>
          )}
          {job && (
            <button
              type="button"
              onClick={handleForceReset}
              className="rf-btn sm ghost"
              title={
                isPolling
                  ? '强制重置前端任务状态（用于后端重启或任务卡死时恢复交互）'
                  : '清除当前开源求解任务卡片'
              }
            >
              {isPolling ? '强制重置' : '清除'}
            </button>
          )}
          {job?.s2p_text && (
            <>
              <button type="button" onClick={handleDownloadS2p} className="rf-btn sm ghost">
                <Download className="h-3 w-3" /> 下载 {isThreePortResult ? '.s3p' : '.s2p'}
              </button>
              {!isThreePortResult && (
                <button
                  type="button"
                  disabled={isJobStale}
                  onClick={handleSendToCme}
                  className="rf-btn sm ok"
                  title={
                    isJobStale
                      ? '当前设计已变更，该历史开源求解结果已过期，请重新求解后再送入 CME 诊断'
                      : '将本次开源求解产出的 .s2p 曲线送入 Stage ④ CME 诊断'
                  }
                >
                  <Send className="h-3 w-3" /> 送入 CME 诊断
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {err && <div className="rf-banner bad text-[10.5px]">{err}</div>}

      {job && (
        <div
          className="rounded p-2 space-y-1.5 rf-mono text-[10px]"
          style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="flex flex-wrap items-center gap-1">
              {job.status === 'completed' && <CheckCircle2 className="h-3 w-3" style={{ color: 'var(--ok)' }} />}
              <b>{job.job_id}</b> · {job.solver.toUpperCase()} · 状态:{' '}
              <span
                style={{
                  color:
                    job.status === 'completed'
                      ? 'var(--ok)'
                      : job.status === 'failed'
                        ? 'var(--er)'
                        : job.status === 'stopped' || job.status === 'cancelled'
                          ? 'var(--wa)'
                          : 'var(--ac)',
                }}
              >
                {JOB_STATUS_LABELS[job.status] ?? job.status}
              </span>
              {job.elapsed_s != null ? ` (${job.elapsed_s.toFixed(1)}s)` : ''}
              {isJobStale && <span className="rf-tag warn font-sans">历史快照（设计已变更）</span>}
            </span>
            <div className="flex items-center gap-1 font-sans">
              <button
                type="button"
                disabled={zipBusy}
                onClick={() => void handleDownloadZip()}
                className="rf-btn sm ghost"
                title={
                  zipBusy
                    ? '正在打包下载求解包 (.zip)，请稍候…'
                    : '一键下载该任务目录下的全部几何、网格与求解脚本 (.zip)'
                }
              >
                <Download className="h-3 w-3" /> {zipBusy ? '打包下载中...' : '下载求解包 (.zip)'}
              </button>
              <button
                type="button"
                onClick={() => void handleCopyWorkdir()}
                className="rf-btn sm ghost"
                title="复制求解器工作目录的完整本地路径"
              >
                <Copy className="h-3 w-3" /> 复制路径
              </button>
              {hasLogs && (
                <button
                  type="button"
                  onClick={() => setLogsOpen((v) => !v)}
                  className="rf-btn sm ghost"
                >
                  {logsOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
                  <Terminal className="h-3 w-3" /> 日志
                </button>
              )}
            </div>
          </div>

          <div className="text-[10px] break-all" style={{ color: 'var(--t2)' }}>
            输出目录: <span style={{ color: 'var(--t0)' }}>{job.workdir}</span>
          </div>
          <div style={{ color: 'var(--t3)' }}>
            工件 ({job.files.filter((f) => f !== 'status.json').length}):{' '}
            {job.files.filter((f) => f !== 'status.json').join(', ')}
          </div>
          {job.dry_run_export_only && (
            <div className="font-sans text-[10px]" style={{ color: 'var(--t2)' }}>
              外部运行提示：解压 ZIP 或进入上述目录执行{' '}
              <code className="px-1 rounded" style={{ background: 'var(--s2)' }}>
                {job.solver === 'openems'
                  ? 'python run_openems.py  或  openEMS openems_sim.xml'
                  : 'gmsh -3 -format msh2 -o filter_mesh.msh gmsh_mesh.geo && palace palace_config.json'}
              </code>
            </div>
          )}

          {isJobStale && (
            <div className="rf-banner warn font-sans text-[10.5px]">
              当前滤波器指标或物理结构已变更，本求解任务属于历史快照；送入 Stage ④ CME 诊断前请针对当前设计重新求解。
            </div>
          )}
          {job.error && (
            <div className="rf-banner bad font-sans text-[10.5px]">
              <b>状态说明：</b>
              <span className="break-words">{job.error}</span>
            </div>
          )}
          {isThreePortResult && (
            <div
              className="flex flex-wrap items-center gap-1.5 font-sans text-[10.5px] px-2 py-1 rounded"
              style={{ background: 'var(--s2)', border: '1px solid var(--ln)', color: 'var(--t1)' }}
            >
              <span className="rf-tag cy rf-mono">3-Port 端口映射</span>
              <span>P1 公共端</span>
              <span style={{ color: 'var(--t4)' }}>·</span>
              <span>P2 Ch1 (低频支路)</span>
              <span style={{ color: 'var(--t4)' }}>·</span>
              <span>P3 Ch2 (高频支路)</span>
            </div>
          )}
          {job.s2p_filename && (
            <div style={{ color: 'var(--ok)' }}>
              ✓ 已产出 Touchstone: {job.s2p_filename}（下方可直接预览 S 参数曲线
              {isThreePortResult ? '，含 S32 支路隔离度' : '，或送入 Stage ④ CME 诊断'}）
            </div>
          )}
          {job.em_quality && job.em_quality.status !== 'complete' && (
            <div
              className={`rf-banner ${job.em_quality.status === 'anomalous' ? 'bad' : 'warn'} text-[11px]`}
            >
              <div className="font-semibold">
                EM 质检状态：{job.em_quality.status.toUpperCase()}
                {job.em_quality.max_singular_value > 1.0
                  ? ` · σ_max=${job.em_quality.max_singular_value.toFixed(4)}`
                  : ''}
                {!job.em_quality.usable_for_optimization ? '（不建议直接送入自动优化）' : ''}
              </div>
              {[...(job.em_quality.errors || []), ...(job.em_quality.warnings || [])].map((msg, i) => (
                <div key={i} className="mt-0.5">
                  • {msg}
                </div>
              ))}
            </div>
          )}

          {s2pPreview && (
            <div className="pt-1">
              <div className="h-[190px] w-full">
                <EChartBox option={chartOption} className="w-full h-full" />
              </div>
            </div>
          )}

          {showFdtdTelemetry && (
            <div
              className="rounded px-2 py-1.5 space-y-1.5 font-sans"
              style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
            >
              <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                <span className="inline-flex items-center gap-1 font-semibold" style={{ color: 'var(--t1)' }}>
                  <Activity className="h-3 w-3" style={{ color: 'var(--ac)' }} />
                  FDTD 实时遥测
                </span>
                {fdtdProgress.elapsedLabel && (
                  <span className="rf-tag rf-mono" title="openEMS 控制台已用时间 (elapsed)">
                    @ {fdtdProgress.elapsedLabel}
                  </span>
                )}
                <span className="rf-tag rf-mono" title="最新时间步 (Timestep)">
                  步 {fdtdTimestepTxt}
                </span>
                <span
                  className="rf-tag rf-mono"
                  title={
                    fdtdProgress.secPerTs != null
                      ? `网格推进速度 (${fdtdProgress.secPerTs.toExponential(3)} s/TS)`
                      : '网格推进速度 (Speed)'
                  }
                >
                  {fdtdSpeedTxt}
                </span>
                <span
                  className={`rf-tag rf-mono ${fdtdProgress.phase === 'converged' ? 'ok' : ''}`}
                  title="相对峰值能量的累计衰减 (Energy)"
                >
                  能量 {fdtdEnergyTxt}
                </span>
                <span
                  className={`rf-tag font-sans ${
                    fdtdProgress.phase === 'converged'
                      ? 'ok'
                      : fdtdProgress.phase === 'ramping'
                        ? 'cy'
                        : fdtdProgress.phase === 'decaying'
                          ? 'am'
                          : ''
                  }`}
                >
                  {FDTD_PHASE_LABELS[fdtdProgress.phase]}
                </span>
                {fdtdProgress.hasGeometryWarning && (
                  <span
                    className="rf-tag warn font-sans"
                    title={`stderr 检测到 ${fdtdProgress.geometryWarningCount} 行 CGAL/STL 几何告警（Polyhedron_Builder / invalid faces）：模型可能存在非封闭面或无效面片，请展开日志核查。`}
                  >
                    ⚠ STL 几何告警{fdtdProgress.geometryWarningCount > 1 ? ` ×${fdtdProgress.geometryWarningCount}` : ''}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2 text-[10px]">
                <div
                  className="h-1.5 flex-1 rounded-full overflow-hidden"
                  style={{ background: 'var(--s3)', border: '1px solid var(--ln)' }}
                  role="progressbar"
                  aria-label={`openEMS 能量衰减进度 (0 dB → ${fdtdEndCriteriaDb} dB)`}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(fdtdProgress.decayProgressPct)}
                >
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${Math.min(100, Math.max(0, fdtdProgress.decayProgressPct))}%`,
                      background: fdtdProgress.phase === 'converged' ? 'var(--ok)' : 'var(--ac)',
                      transition: 'width 0.25s ease',
                    }}
                  />
                </div>
                <span
                  className="rf-mono shrink-0"
                  style={{ color: fdtdProgress.phase === 'converged' ? 'var(--ok)' : 'var(--t2)' }}
                >
                  衰减进度 {Math.round(fdtdProgress.decayProgressPct)}% / {fdtdEndCriteriaDb} dB
                </span>
              </div>
            </div>
          )}

          {logsOpen && hasLogs && (
            <div
              className="rounded p-2 max-h-44 overflow-y-auto whitespace-pre-wrap break-words text-[10.5px] leading-relaxed"
              style={{ background: 'var(--s0)', border: '1px solid var(--ln)', color: 'var(--t1)' }}
            >
              {job.stdout_tail && <div>{job.stdout_tail}</div>}
              {job.stderr_tail && (
                <div style={{ color: 'var(--er)' }}>
                  {job.stdout_tail ? '\n--- stderr ---\n' : ''}
                  {job.stderr_tail}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Cross-Platform Solver-Agnostic External-S2P / openEMS / Palace Interactive ASM Loop */}
      {supportsExternalAsm && (
        <div
          className="rounded p-2 space-y-2 text-[10.5px]"
          style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setExtAsmOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 font-semibold cursor-pointer"
              style={{ color: 'var(--t0)' }}
            >
              {extAsmOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
              <Sparkles className="h-3 w-3" style={{ color: 'var(--ac)' }} />
              <span>跨平台交互式外部 S2P ASM 闭环 (openEMS / Palace / CST / ADS / 手动 HFSS)</span>
            </button>
            <div className="flex flex-wrap items-center gap-1.5">
              {filterKind === 'coaxial_cavity' && (
                <select
                  value={extAsmMode}
                  onChange={(e) => setExtAsmMode(e.target.value as 'design_screwless' | 'screw_tune')}
                  className="rf-inp sm text-[10px] w-[112px]"
                  title="选择外部 ASM 优化自由度：纯结构修寸（杆长/窗宽/抽头/跨耦合）或实物螺钉精修"
                >
                  <option value="design_screwless">纯结构修寸</option>
                  <option value="screw_tune">螺钉精修模式</option>
                </select>
              )}
              {extAsmSession && (
                <span
                  className={`rf-tag rf-mono text-[9.5px] ${isExtAsmStale ? 'am' : extAsmSession.converged ? 'ok' : 'cy'}`}
                  title={extAsmSession.convergence_reason || `几何签名 ${extAsmSession.current_geometry_hash ?? '--'}`}
                >
                  {isExtAsmStale ? '已过期' : `Iter #${extAsmSession.iteration_count}`}
                  {extAsmSession.best_rl_db != null ? ` · Best ${extAsmSession.best_rl_db.toFixed(1)}dB` : ''}
                  {typeof extAsmSession.last_rho === 'number' ? ` · ρ=${extAsmSession.last_rho.toFixed(2)}` : ''}
                </span>
              )}
              <button
                type="button"
                disabled={extAsmBusy}
                onClick={() => void handleResumeLastExtAsm()}
                className="rf-btn sm ghost"
                title="从磁盘检查点恢复最近一次保存的外部 ASM 优化会话（跨重启续跑）"
              >
                <RotateCcw className="h-2.5 w-2.5" />
                恢复会话
              </button>
              <button
                type="button"
                disabled={extAsmBusy || !targetRefMatrix}
                onClick={() => void handleStartExtAsm()}
                className="rf-btn sm pri"
                title="基于当前 3D 几何与耦合矩阵初始化 Broyden + Trust-Region LM 交互式空间映射会话（免 Ansys COM）"
              >
                <Play className="h-2.5 w-2.5 fill-current" />
                {extAsmSession ? '重建 ASM 会话' : '启动交互式 ASM'}
              </button>
            </div>
          </div>

          {extAsmErr && !extAsmOpen && <div className="rf-banner bad text-[10px]">{extAsmErr}</div>}

          {extAsmOpen && (
            <div className="space-y-2 pt-1 border-t" style={{ borderColor: 'var(--ln)' }}>
              {isExtAsmStale && (
                <div className="rf-banner warn text-[10px]">
                  当前设计规格、结构制式或耦合矩阵已变更，历史外部 ASM 会话已锁定写回；请点击上方「重建 ASM 会话」。
                </div>
              )}
              {extAsmErr && <div className="rf-banner bad text-[10px]">{extAsmErr}</div>}
              {!extAsmSession ? (
                <div style={{ color: 'var(--t2)' }}>
                  点击「启动交互式 ASM」后，每次可将 openEMS / Palace 求解结果或任意外部求解器 (CST / ADS / Sonnet / 手动 HFSS / VNA) 导出的 <code>.s2p</code> 喂入，自动执行稀疏 Broyden 雅可比更新并输出下一轮物理修寸尺寸。
                </div>
              ) : (
                <>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {job?.status === 'completed' && Boolean(job?.s2p_text) && !job?.dry_run_export_only && !isThreePortResult && !isJobStale && (
                      <button
                        type="button"
                        disabled={extAsmBusy || isExtAsmStale}
                        onClick={() =>
                          void handleStepExtAsm({
                            opensourceJobId: job.job_id,
                            label: `${job.solver.toUpperCase()} (${job.job_id})`,
                          })
                        }
                        className="rf-btn sm ok"
                        title="直接将上方刚完成的 openEMS / Palace 求解结果喂入 ASM 计算下一轮建议尺寸"
                      >
                        <Send className="h-3 w-3" /> 喂入本次 {job.solver.toUpperCase()} 结果
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={extAsmBusy || isExtAsmStale}
                      onClick={() => extAsmFileInputRef.current?.click()}
                      className="rf-btn sm acc"
                      title="导入外部仿真器或矢网导出的 .s2p 曲线执行一次 Broyden Space Mapping 步进"
                    >
                      <Upload className="h-3 w-3" /> {extAsmBusy ? 'ASM 步进中...' : '导入外部 .s2p 步进'}
                    </button>
                    <input
                      ref={extAsmFileInputRef}
                      type="file"
                      accept=".s2p,.S2P,.txt"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0]
                        if (f) {
                          void f
                            .text()
                            .then((txt) => handleStepExtAsm({ s2pText: txt, label: f.name }))
                            .catch((err) => {
                              if (mountedRef.current) {
                                setExtAsmErr(err instanceof Error ? err.message : '读取外部 .s2p 文件失败')
                                setExtAsmOpen(true)
                              }
                            })
                        }
                        e.currentTarget.value = ''
                      }}
                    />
                    <label className="inline-flex items-center gap-1 text-[10px] rf-mono" style={{ color: 'var(--t2)' }}>
                      <span>步长阻尼</span>
                      <select
                        value={String(extAsmDamping)}
                        onChange={(e) => setExtAsmDamping(Number(e.target.value))}
                        className="rf-inp sm w-[58px] text-[10px]"
                      >
                        <option value="0.5">0.5×</option>
                        <option value="0.75">0.75×</option>
                        <option value="1">1.0×</option>
                      </select>
                    </label>
                    <button
                      type="button"
                      disabled={extAsmBusy || isExtAsmStale || extAsmSession.iteration_count === 0 || !extAsmSession.best_iter || extAsmSession.best_iter <= 0}
                      onClick={() => void handleRollbackExtAsm()}
                      className="rf-btn sm ghost"
                      title="将 ASM 雅可比状态与建议几何回退至历史最优轮次"
                    >
                      <RotateCcw className="h-3 w-3" /> 回退最优
                    </button>
                    <button
                      type="button"
                      disabled={extAsmBusy || isExtAsmStale || extAsmSession.iteration_count === 0}
                      onClick={() => handleApplyExtAsmToStage2(false)}
                      className="rf-btn sm pri ml-auto"
                      title="将 ASM 建议的下一轮物理尺寸写回 Stage ②，随后可直接重跑 openEMS / Palace 或导出 CAD"
                    >
                      <Check className="h-3 w-3" /> 应用建议尺寸至 Stage ②
                    </button>
                    {extAsmSession.iteration_count > 0 && extAsmSession.best_iter != null && extAsmSession.best_iter > 0 && (
                      <button
                        type="button"
                        disabled={extAsmBusy || isExtAsmStale}
                        onClick={() => handleApplyExtAsmToStage2(true)}
                        className="rf-btn sm ghost"
                        title={`将历史最优轮次 #${extAsmSession.best_iter} (RL ${extAsmSession.best_rl_db?.toFixed(1) ?? '--'} dB) 写回 Stage ②`}
                      >
                        应用历史最优
                      </button>
                    )}
                  </div>

                  <div className="flex flex-wrap gap-2 rf-mono text-[10px]" style={{ color: 'var(--t2)' }}>
                    <span>会话: <b>{extAsmSession.session_id}</b></span>
                    <span>信赖域: {extAsmSession.trust_radius}</span>
                    <span>LM λ: {extAsmSession.lm_lambda}</span>
                    {extAsmSession.latest_step && (
                      <span style={{ color: extAsmSession.converged ? 'var(--ok)' : 'var(--ac-tx)' }}>
                        最新 RL: <b>{extAsmSession.latest_step.passband_rl_db.toFixed(1)} dB</b> · IL {extAsmSession.latest_step.passband_il_db.toFixed(2)} dB · ||ΔM|| {extAsmSession.latest_step.err_norm.toFixed(4)}
                      </span>
                    )}
                  </div>

                  {(extAsmSParamOption || extAsmConvOption) && (
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-2 pt-1">
                      {extAsmSParamOption && (
                        <div className="h-[180px] rounded p-1" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
                          <EChartBox option={extAsmSParamOption} className="w-full h-full" />
                        </div>
                      )}
                      {extAsmConvOption && (
                        <div className="h-[180px] rounded p-1" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
                          <EChartBox option={extAsmConvOption} className="w-full h-full" />
                        </div>
                      )}
                    </div>
                  )}

                  {Object.keys(extAsmSession.current_vars_mm).length > 0 && (
                    <div className="flex flex-wrap gap-1.5 rf-mono text-[10px]">
                      {Object.entries(extAsmSession.current_vars_mm).map(([k, v]) => {
                        const dv = extAsmSession.latest_step?.delta_vars_mm?.[k]
                        return (
                          <span
                            key={`ext-var-${k}`}
                            className="px-1.5 py-0.5 rounded"
                            style={{ background: 'var(--s2)', border: '1px solid var(--ln)', color: 'var(--t1)' }}
                          >
                            {k}=<b>{Number(v).toFixed(3)}</b>
                            {typeof dv === 'number' && Math.abs(dv) >= 0.001 ? (
                              <span style={{ color: dv > 0 ? 'var(--ok)' : 'var(--wa)' }}>
                                {' '}({dv > 0 ? '+' : ''}{dv.toFixed(3)})
                              </span>
                            ) : null}
                          </span>
                        )
                      })}
                    </div>
                  )}
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
