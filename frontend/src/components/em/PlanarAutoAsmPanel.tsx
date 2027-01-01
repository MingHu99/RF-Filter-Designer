import { type CSSProperties, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  FileCode2,
  FolderSync,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  Send,
  SlidersHorizontal,
  Square,
  Zap,
} from 'lucide-react'
import { extractApiError } from '../../lib/apiClient'
import { downloadBase64Blob, downloadTextBlob } from '../../lib/download'
import {
  buildPlanarOrWaveguideBasePayload,
  buildPlanarOrWaveguideExportPayload,
  isPlanarLpfKind,
  resolveEffectivePlanarFreqs,
} from '../../lib/payloads/planarAndWaveguidePayload'
import {
  computeMatrixSignature,
  computePlanarConfigSignature,
  matchesPlanarConverged,
} from '../../lib/requestEpoch'
import {
  computeDesignFingerprint,
  isOriginSigFresh,
  useFilterStore,
} from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'
import { NumericInput } from '../NumericInput'
import { SplitResizer, useResizablePane } from '../ui/SplitResizer'
import { OpenSourceEmCard } from './OpenSourceEmCard'

interface PlanarAsmHistoryRow {
  iteration: number
  stage: string
  variables_mm: Record<string, number>
  inband_rl_db: number
  inband_il_db: number
  cme_residual: number
  step_norm_mm: number
  elapsed_s: number
  accepted: boolean
  note: string
}

interface PlanarAsmStatus {
  job_id: string
  filter_kind: string
  order: number
  status: string
  stage: string
  message: string
  target_rl_db: number
  max_iterations: number
  two_stage_siw: boolean
  snap_grid_mm: number
  current_iter: number
  active_vars: string[]
  best_rl_db: number | null
  best_il_db: number | null
  best_residual: number | null
  best_vars_mm: Record<string, number>
  best_payload?: Record<string, unknown>
  best_s_params: { freq_mhz?: number[]; s11_db?: number[]; s21_db?: number[] }
  best_s2p_path?: string
  history: PlanarAsmHistoryRow[]
  tolerance_margin_report?: {
    worst_case_rl_db?: number
    estimated_yield_pct?: number
    cnc_tolerance_mm?: number
    margin_pass?: boolean
  } | null
  writeback_result?: { ok?: boolean; project_id?: string; revision_tag?: string; written_artifacts?: string[]; error?: string } | null
  elapsed_s: number
}

interface HfssInstallationOption {
  version: string
  exe_path: string
  running?: boolean
}

interface SingleHfssJobState {
  job_id: string
  status: string
  stage: string
  message: string
  s2p_text: string | null
  s2p_path?: string | null
  s2p_ready?: boolean
  aedt_version?: string | null
  job_dir?: string | null
  error: string | null
  run_simulation: boolean
  originSig: string
}

const SINGLE_HFSS_TERMINAL_STATES = new Set([
  'ready',
  'completed',
  'failed',
  'error',
  'cancelled',
  'stopped',
])

async function parseResponseJsonSafe(res: Response): Promise<Record<string, unknown> | null> {
  const raw = await res.text()
  if (!raw.trim()) return null
  try {
    return JSON.parse(raw) as Record<string, unknown>
  } catch {
    return null
  }
}

function escHtml(raw: unknown): string {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function parse2PortTouchstoneS2p(
  text: string,
): { freq_mhz: number[]; s11_db: number[]; s21_db: number[] } | null {
  let unitScaleMhz = 1000.0
  let fmt: 'DB' | 'MA' | 'RI' = 'RI'
  const tokens: number[] = []
  for (const rawLine of text.split(/\r?\n/)) {
    const clean = rawLine.split('!')[0].trim()
    if (!clean) continue
    if (clean.startsWith('#')) {
      const toks = clean.slice(1).trim().toUpperCase().split(/\s+/)
      for (const t of toks) {
        if (t === 'HZ') unitScaleMhz = 1e-6
        else if (t === 'KHZ') unitScaleMhz = 1e-3
        else if (t === 'MHZ') unitScaleMhz = 1.0
        else if (t === 'GHZ') unitScaleMhz = 1000.0
        else if (t === 'DB' || t === 'MA' || t === 'RI') fmt = t
      }
      continue
    }
    for (const part of clean.split(/\s+/)) {
      const n = Number(part)
      if (Number.isFinite(n)) tokens.push(n)
    }
  }
  const toDb = (a: number, b: number) => {
    if (fmt === 'DB') return a
    if (fmt === 'MA') return 20 * Math.log10(Math.max(Math.abs(a), 1e-12))
    return 20 * Math.log10(Math.max(Math.hypot(a, b), 1e-12))
  }
  const freq_mhz: number[] = []
  const s11_db: number[] = []
  const s21_db: number[] = []
  const stride = 9
  for (let i = 0; i + stride <= tokens.length; i += stride) {
    freq_mhz.push(Number((tokens[i] * unitScaleMhz).toFixed(4)))
    s11_db.push(Number(toDb(tokens[i + 1], tokens[i + 2]).toFixed(3)))
    s21_db.push(Number(toDb(tokens[i + 3], tokens[i + 4]).toFixed(3)))
  }
  return freq_mhz.length >= 2 ? { freq_mhz, s11_db, s21_db } : null
}

const FILTER_KIND_LABELS: Record<string, string> = {
  siw_cavity: '基片集成波导 (SIW)',
  waveguide_iris: '矩形波导感性膜片 (TE10)',
  microstrip_coupled_line: '微带平行耦合线',
  microstrip_hairpin: '微带发夹滤波器',
  microstrip_open_loop: '微带开环谐振器 (CQ)',
  microstrip_interdigital: '微带交指通孔滤波器',
  microstrip_stub_lc: '微带支节 LC 谐振器',
  microstrip_stepped_lpf: '微带阶跃阻抗低通 (LPF)',
  microstrip_radial_stub: '扇形支节电容低通 (Radial Stub)',
  microstrip_spiral_lc: '半集总 T 形支节 LC 低通',
}

export interface PlanarAutoAsmPanelProps {
  refMatrix: number[][] | null
  onBackToStage2: () => void
  isActiveOwner?: boolean
}

const downloadBlob = downloadTextBlob

export function PlanarAutoAsmPanel({
  refMatrix,
  onBackToStage2,
  isActiveOwner = true,
}: PlanarAutoAsmPanelProps) {
  const spec = useFilterStore((s) => s.spec)
  const cfg = useFilterStore((s) => s.cavityConfig)
  const currentProjectId = useFilterStore((s) => s.currentProjectId)
  const planarAsmConvergedRaw = useFilterStore((s) => s.planarAsmConverged)
  const planarAsmConvergedOriginSig = useFilterStore((s) => s.planarAsmConvergedOriginSig)
  const activeMatrixForFp = useFilterStore((s) => s.activeMatrix)
  const planarAsmConverged = useMemo(
    () =>
      isOriginSigFresh(
        planarAsmConvergedOriginSig,
        computeDesignFingerprint(spec, activeMatrixForFp),
      )
        ? planarAsmConvergedRaw
        : null,
    [planarAsmConvergedRaw, planarAsmConvergedOriginSig, spec, activeMatrixForFp],
  )
  const setPlanarAsmConverged = useFilterStore((s) => s.setPlanarAsmConverged)
  const setCmeState = useFilterStore((s) => s.setCmeState)
  const setActiveTab = useFilterStore((s) => s.setActiveTab)
  const clearStageStale = useFilterStore((s) => s.clearStageStale)
  const setHfssPillStatus = useFilterStore((s) => s.setHfssPillStatus)
  const notify = useFilterStore((s) => s.notify)

  const { centerFreqMhz: effFreqMhz, bandwidthMhz: effBwMhz } = resolveEffectivePlanarFreqs(
    spec,
    cfg.filterKind,
  )

  const [targetRl, setTargetRl] = useState(20.0)
  const [maxIters, setMaxIters] = useState(8)
  const [twoStageSiw, setTwoStageSiw] = useState(true)
  const [snapGridMm, setSnapGridMm] = useState(0.01)
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [enableMarginBarrier, setEnableMarginBarrier] = useState(true)
  const [enableDesignCentering, setEnableDesignCentering] = useState(false)
  const [useAdjointDerivatives, setUseAdjointDerivatives] = useState(false)
  const [cncToleranceMm, setCncToleranceMm] = useState(0.015)

  // Local AEDT discovery & version selection (mirrors Coaxial Stage ③)
  const [hfssInstalls, setHfssInstalls] = useState<HfssInstallationOption[]>([])
  const [selectedHfssVer, setSelectedHfssVer] = useState<string>('')
  const [customHfssExe, setCustomHfssExe] = useState<string>('')
  const [hfssScanning, setHfssScanning] = useState(false)
  const [singleLaunchBusy, setSingleLaunchBusy] = useState<'build' | 'solve' | null>(null)
  const [singleHfssJob, setSingleHfssJob] = useState<SingleHfssJobState | null>(null)
  const [singleHfssStopping, setSingleHfssStopping] = useState(false)
  const [singleHfssS2pBusy, setSingleHfssS2pBusy] = useState<'download' | 'cme' | null>(null)
  const [cmeSending, setCmeSending] = useState(false)
  const [asmStopping, setAsmStopping] = useState(false)
  const [exportBusy, setExportBusy] = useState<'step' | 'dxf' | 'gerber' | 'report' | null>(null)

  const refreshHfssInstallations = useCallback(async () => {
    setHfssScanning(true)
    try {
      const r = await fetch('/api/v1/em/hfss/installations')
      const env = await r.json()
      if (env?.ok && Array.isArray(env.data)) {
        const list = env.data as HfssInstallationOption[]
        setHfssInstalls(list)
        if (list.length > 0) {
          setSelectedHfssVer((cur) => (cur === 'custom' ? cur : cur || String(list[0].version)))
        }
      }
    } catch {
      // Non-fatal: user can retry or provide custom path
    } finally {
      setHfssScanning(false)
    }
  }, [])

  useEffect(() => {
    void refreshHfssInstallations()
  }, [refreshHfssInstallations])

  const aedtArgs = useMemo(
    () => ({
      aedt_version: selectedHfssVer && selectedHfssVer !== 'custom' ? selectedHfssVer : null,
      aedt_exe_path: selectedHfssVer === 'custom' && customHfssExe.trim() ? customHfssExe.trim() : null,
    }),
    [selectedHfssVer, customHfssExe],
  )

  const defaultAutoProjectId = useMemo(
    () =>
      `${cfg.filterKind}_N${spec.order}_${Math.round(effFreqMhz)}MHz`.replace(
        /[^a-zA-Z0-9_-]/g,
        '_',
      ),
    [cfg.filterKind, spec.order, effFreqMhz],
  )
  const [projectId, setProjectId] = useState(() => currentProjectId || defaultAutoProjectId)
  const prevAutoProjectIdRef = useRef(defaultAutoProjectId)

  useEffect(() => {
    if (currentProjectId) {
      setProjectId(currentProjectId)
      return
    }
    setProjectId((cur) =>
      cur === prevAutoProjectIdRef.current || !cur.trim() ? defaultAutoProjectId : cur,
    )
    prevAutoProjectIdRef.current = defaultAutoProjectId
  }, [currentProjectId, defaultAutoProjectId])
  const [autoWriteback, setAutoWriteback] = useState(true)
  const [showHfssGui, setShowHfssGui] = useState(false)
  const [job, setJob] = useState<PlanarAsmStatus | null>(null)
  const jobOriginRef = useRef<{
    jobId: string
    filterKind: string
    order: number
    centerFreqMhz: number
    bandwidthMhz: number
    substratePreset: string
    configSig: string
    matrixSig: string
  } | null>(null)
  const [leftW, adjustLeftW, resetLeftW] = useResizablePane('stage3_planar_insp', 340, 260, 480)
  const [busy, setBusy] = useState(false)
  const [wbBusy, setWbBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [infoMsg, setInfoMsg] = useState<string | null>(null)

  const isSiw = cfg.filterKind === 'siw_cavity'
  const isWaveguide = cfg.filterKind === 'waveguide_iris'
  const isSteppedLpf = isPlanarLpfKind(cfg.filterKind)
  const isRunning = job?.status === 'running' || job?.status === 'queued'
  const singleHfssStateLower = String(
    singleHfssJob?.stage || singleHfssJob?.status || '',
  ).toLowerCase()
  const isSingleHfssRunning =
    Boolean(singleHfssJob) &&
    singleHfssStateLower !== '' &&
    !SINGLE_HFSS_TERMINAL_STATES.has(singleHfssStateLower)
  const currentMatrixSig = useMemo(() => computeMatrixSignature(refMatrix), [refMatrix])
  const currentConfigSig = useMemo(
    () => computePlanarConfigSignature(cfg, cfg.filterKind),
    [cfg],
  )
  const currentPlanarSig = useMemo(
    () =>
      `${cfg.filterKind}|${spec.order}|${effFreqMhz.toFixed(3)}|${effBwMhz.toFixed(3)}|${cfg.substratePreset}|${currentConfigSig}|${isSteppedLpf ? '' : currentMatrixSig}`,
    [
      cfg.filterKind,
      spec.order,
      effFreqMhz,
      effBwMhz,
      cfg.substratePreset,
      currentConfigSig,
      isSteppedLpf,
      currentMatrixSig,
    ],
  )
  const isSingleHfssStale = Boolean(
    singleHfssJob?.originSig && singleHfssJob.originSig !== currentPlanarSig,
  )
  const jobMatchesCurrentDesign = useMemo(() => {
    const origin = jobOriginRef.current
    if (!job || !origin || origin.jobId !== job.job_id) return false
    if (origin.filterKind !== cfg.filterKind) return false
    if (origin.order !== spec.order) return false
    if (Math.abs(origin.centerFreqMhz - effFreqMhz) > 1e-3) return false
    if (Math.abs(origin.bandwidthMhz - effBwMhz) > 1e-3) return false
    if (!origin.substratePreset || origin.substratePreset !== cfg.substratePreset) return false
    if (origin.configSig && origin.configSig !== currentConfigSig) return false
    if (!isSteppedLpf && (!origin.matrixSig || origin.matrixSig !== currentMatrixSig)) return false
    return true
  }, [
    job,
    cfg.filterKind,
    cfg.substratePreset,
    currentConfigSig,
    spec.order,
    effFreqMhz,
    effBwMhz,
    isSteppedLpf,
    currentMatrixSig,
  ])

  const buildRequestBase = useCallback(
    () =>
      buildPlanarOrWaveguideBasePayload({
        cavityConfig: cfg,
        spec,
        refMatrix,
        includeTopology: true,
      }),
    [cfg, spec, refMatrix],
  )

  useEffect(() => {
    if (!isRunning) {
      setAsmStopping(false)
    }
  }, [isRunning])

  // Sync top-bar global HFSS status pill for non-coaxial Planar / SIW / Waveguide Stage ③ jobs
  useEffect(() => {
    if (!isActiveOwner) return
    const runningVer = hfssInstalls.find((i) => i.running)?.version ?? hfssInstalls[0]?.version ?? ''
    const stage = isRunning || isSingleHfssRunning
      ? 'analyzing'
      : job?.status === 'converged' || job?.status === 'completed' || singleHfssStateLower === 'ready' || singleHfssStateLower === 'completed'
        ? 'completed'
        : job?.status === 'failed' || singleHfssStateLower === 'failed'
          ? 'failed'
          : hfssInstalls.some((i) => i.running)
            ? 'ready'
            : 'idle'
    const label = isRunning
      ? `Planar ASM #${job?.current_iter ?? 0}`
      : isSingleHfssRunning
        ? 'HFSS 求解中…'
        : job?.status === 'converged'
          ? `RL ${job.best_rl_db != null ? job.best_rl_db.toFixed(1) : '--'}dB`
          : singleHfssJob?.s2p_ready
            ? 'S2P 就绪'
            : job?.status === 'failed' || singleHfssStateLower === 'failed'
              ? '执行失败'
              : hfssInstalls.some((i) => i.running)
                ? '已连接'
                : '就绪'
    setHfssPillStatus({ stage, version: runningVer, label })
  }, [isActiveOwner, hfssInstalls, isRunning, isSingleHfssRunning, job, singleHfssJob, singleHfssStateLower, setHfssPillStatus])

  // Reset global pill cleanly if PlanarAutoAsmPanel unmounts while owning status
  useEffect(() => {
    if (!isActiveOwner) return
    return () => {
      setHfssPillStatus({ stage: 'idle', version: '', label: '就绪' })
    }
  }, [isActiveOwner, setHfssPillStatus])

  const pollAbortRef = useRef<AbortController | null>(null)
  useEffect(() => {
    const activeJobId = job?.job_id
    if (!activeJobId || !isRunning) return
    let cancelled = false
    let timerId: number | null = null
    let consecutiveFailures = 0

    const failPlanarJob = (msg: string) => {
      if (cancelled) return
      setAsmStopping(false)
      setJob((prev) =>
        prev && prev.job_id === activeJobId
          ? {
              ...prev,
              status: 'failed',
              stage: 'failed',
              message: msg,
            }
          : prev,
      )
    }

    const pollOnce = async () => {
      if (cancelled) return
      const controller = new AbortController()
      pollAbortRef.current = controller
      let lastStatus = 0
      try {
        const res = await fetch(`/api/v1/em/hfss/auto-asm/${encodeURIComponent(activeJobId)}`, {
          signal: controller.signal,
        })
        lastStatus = res.status
        if (res.status === 404) {
          failPlanarJob('后端任务已丢失或服务已重启 (HTTP 404)，可点击重置')
          return
        }
        const env = await parseResponseJsonSafe(res)
        if (!cancelled && res.ok && env?.ok && env.data) {
          consecutiveFailures = 0
          const next = env.data as PlanarAsmStatus
          setJob((prev) => (prev && prev.job_id !== activeJobId ? prev : next))
          if (next.status === 'running' || next.status === 'queued') {
            timerId = window.setTimeout(() => void pollOnce(), 2500)
          } else {
            setAsmStopping(false)
            if (next.status === 'converged' || next.status === 'completed') {
              clearStageStale('hfss')
            }
          }
          return
        }
        consecutiveFailures += 1
      } catch (e) {
        if (
          cancelled ||
          controller.signal.aborted ||
          (e instanceof DOMException && e.name === 'AbortError')
        ) {
          return
        }
        consecutiveFailures += 1
      }
      if (consecutiveFailures >= 3) {
        failPlanarJob(
          lastStatus
            ? `后端状态轮询连续失败 3 次 (HTTP ${lastStatus})，任务可能已中断，可点击重置`
            : '后端状态轮询连续失败 3 次（网络或服务连接中断），可点击重置',
        )
        return
      }
      if (!cancelled) {
        timerId = window.setTimeout(() => void pollOnce(), 3000)
      }
    }

    timerId = window.setTimeout(() => void pollOnce(), 2500)
    return () => {
      cancelled = true
      if (timerId !== null) window.clearTimeout(timerId)
      pollAbortRef.current?.abort()
    }
  }, [job?.job_id, isRunning])

  const singlePollAbortRef = useRef<AbortController | null>(null)
  useEffect(() => {
    const activeSingleJobId = singleHfssJob?.job_id
    if (!activeSingleJobId || !isSingleHfssRunning) return
    let cancelled = false
    let timerId: number | null = null
    let consecutiveFailures = 0

    const failSingleJob = (msg: string) => {
      if (cancelled) return
      setSingleHfssStopping(false)
      setSingleHfssJob((prev) =>
        prev && prev.job_id === activeSingleJobId
          ? {
              ...prev,
              status: 'failed',
              stage: 'failed',
              message: msg,
              error: msg,
            }
          : prev,
      )
    }

    const pollOnce = async () => {
      if (cancelled) return
      const controller = new AbortController()
      singlePollAbortRef.current = controller
      let lastStatus = 0
      try {
        const res = await fetch(`/api/v1/em/hfss/jobs/${encodeURIComponent(activeSingleJobId)}`, {
          signal: controller.signal,
        })
        lastStatus = res.status
        if (res.status === 404) {
          failSingleJob('后端任务已丢失或服务已重启 (HTTP 404)，可点击重置')
          return
        }
        const env = await parseResponseJsonSafe(res)
        if (!cancelled && res.ok && env?.ok && env.data && typeof env.data === 'object') {
          consecutiveFailures = 0
          const d = env.data as Record<string, unknown>
          const nextStage = String(d.stage ?? d.status ?? 'running')
          const nextStatus = String(d.status ?? nextStage)
          const nextStageLower = nextStage.toLowerCase()
          const nextStatusLower = nextStatus.toLowerCase()
          const isTerminal =
            SINGLE_HFSS_TERMINAL_STATES.has(nextStageLower) ||
            SINGLE_HFSS_TERMINAL_STATES.has(nextStatusLower)
          const isFailed =
            nextStageLower === 'failed' ||
            nextStageLower === 'error' ||
            nextStatusLower === 'failed' ||
            nextStatusLower === 'error'
          const nextMsg = String(d.message ?? '')
          const nextErr =
            typeof d.error === 'string' && d.error.trim()
              ? d.error
              : isFailed
                ? nextMsg || 'AEDT 建模或求解执行失败'
                : null
          const nextS2pReady = Boolean(d.s2p_ready)
          const nextS2pText = typeof d.s2p_text === 'string' && d.s2p_text.trim() ? d.s2p_text : null

          setSingleHfssJob((prev) => {
            if (!prev || prev.job_id !== activeSingleJobId) return prev
            return {
              ...prev,
              status: nextStatus,
              stage: nextStage,
              message: nextMsg || prev.message,
              s2p_text: nextS2pText ?? prev.s2p_text,
              s2p_path: typeof d.s2p_path === 'string' ? d.s2p_path : prev.s2p_path,
              s2p_ready: nextS2pReady || Boolean(nextS2pText) || prev.s2p_ready,
              aedt_version: typeof d.aedt_version === 'string' ? d.aedt_version : prev.aedt_version,
              job_dir: typeof d.job_dir === 'string' ? d.job_dir : prev.job_dir,
              error: nextErr,
            }
          })

          if (isTerminal) {
            setSingleHfssStopping(false)
            if (!isFailed) {
              clearStageStale('hfss')
            }
            // If backend wrote S2P to disk without embedding s2p_text in status JSON, prefetch matching S2P
            if (!isFailed && nextS2pReady && !nextS2pText) {
              try {
                const s2pRes = await fetch('/api/v1/em/hfss/latest-s2p', {
                  signal: controller.signal,
                })
                const s2pEnv = await parseResponseJsonSafe(s2pRes)
                const s2pData =
                  s2pEnv?.ok && s2pEnv.data && typeof s2pEnv.data === 'object'
                    ? (s2pEnv.data as Record<string, unknown>)
                    : null
                if (
                  !cancelled &&
                  s2pRes.ok &&
                  s2pData &&
                  typeof s2pData.s2p_text === 'string' &&
                  s2pData.s2p_text.trim() &&
                  typeof s2pData.job_id === 'string' &&
                  s2pData.job_id === activeSingleJobId
                ) {
                  setSingleHfssJob((prev) =>
                    prev && prev.job_id === activeSingleJobId
                      ? { ...prev, s2p_text: String(s2pData.s2p_text), s2p_ready: true }
                      : prev,
                  )
                }
              } catch {
                // Non-fatal: user can still fetch via button click
              }
            }
            return
          }
          timerId = window.setTimeout(() => void pollOnce(), 2500)
          return
        }
        consecutiveFailures += 1
      } catch (e) {
        if (
          cancelled ||
          controller.signal.aborted ||
          (e instanceof DOMException && e.name === 'AbortError')
        ) {
          return
        }
        consecutiveFailures += 1
      }
      if (consecutiveFailures >= 3) {
        failSingleJob(
          lastStatus
            ? `后端状态轮询连续失败 3 次 (HTTP ${lastStatus})，任务可能已中断，可点击重置`
            : '后端状态轮询连续失败 3 次（网络或服务连接中断），可点击重置',
        )
        return
      }
      if (!cancelled) {
        timerId = window.setTimeout(() => void pollOnce(), 3000)
      }
    }

    timerId = window.setTimeout(() => void pollOnce(), 2000)
    return () => {
      cancelled = true
      if (timerId !== null) window.clearTimeout(timerId)
      singlePollAbortRef.current?.abort()
    }
  }, [singleHfssJob?.job_id, isSingleHfssRunning])

  const handleResetPlanarAsmJob = () => {
    pollAbortRef.current?.abort()
    jobOriginRef.current = null
    setAsmStopping(false)
    setJob(null)
  }

  const handleResetSingleHfssJob = () => {
    singlePollAbortRef.current?.abort()
    setSingleHfssStopping(false)
    setSingleHfssJob(null)
  }

  const handleStart = async () => {
    if (!isSteppedLpf && !refMatrix) {
      setErr('请先在阶段 ① 完成耦合矩阵综合。')
      return
    }
    if (isSingleHfssRunning) {
      setErr('已有单次 HFSS 任务正在运行，请先等待其完成或停止后再启动 Auto-ASM。')
      return
    }
    setErr(null)
    setInfoMsg(null)
    setBusy(true)
    setAsmStopping(false)
    const originSnapshot = {
      filterKind: cfg.filterKind,
      order: spec.order,
      centerFreqMhz: effFreqMhz,
      bandwidthMhz: effBwMhz,
      substratePreset: cfg.substratePreset,
      configSig: currentConfigSig,
      matrixSig: isSteppedLpf ? '' : computeMatrixSignature(refMatrix),
    }
    try {
      const res = await fetch('/api/v1/em/hfss/auto-asm/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...buildRequestBase(),
          ...aedtArgs,
          target_rl_db: targetRl,
          max_iterations: maxIters,
          two_stage_siw: isSiw ? twoStageSiw : false,
          snap_grid_mm: snapGridMm,
          auto_writeback_project_id: autoWriteback && projectId.trim() ? projectId.trim() : null,
          show_hfss_gui: showHfssGui,
          use_adjoint_derivatives: useAdjointDerivatives,
          enable_margin_barrier: enableMarginBarrier,
          enable_design_centering: enableDesignCentering,
          cnc_tolerance_mm: cncToleranceMm,
        }),
      })
      const env = await parseResponseJsonSafe(res)
      if (!res.ok || !env?.ok || !env.data) {
        throw new Error(extractApiError(env, `启动平面/SIW Auto-ASM 失败 (HTTP ${res.status})`))
      }
      const started = env.data as PlanarAsmStatus
      jobOriginRef.current = { ...originSnapshot, jobId: started.job_id }
      setJob(started)
      clearStageStale('hfss')
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const handleResume = async () => {
    if (!job?.job_id) return
    if (!jobMatchesCurrentDesign) {
      setErr('当前规格/基材/矩阵已变更，历史 Auto-ASM 快照不可断点续跑，请重新启动优化。')
      return
    }
    setErr(null)
    setInfoMsg(null)
    setBusy(true)
    setAsmStopping(false)
    const originSnapshot = {
      filterKind: cfg.filterKind,
      order: spec.order,
      centerFreqMhz: effFreqMhz,
      bandwidthMhz: effBwMhz,
      substratePreset: cfg.substratePreset,
      configSig: currentConfigSig,
      matrixSig: isSteppedLpf ? '' : computeMatrixSignature(refMatrix),
    }
    try {
      const res = await fetch(`/api/v1/em/hfss/auto-asm/${encodeURIComponent(job.job_id)}/resume`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          max_iterations: maxIters,
          target_rl_db: targetRl,
        }),
      })
      const env = await parseResponseJsonSafe(res)
      if (!res.ok || !env?.ok || !env.data) {
        throw new Error(extractApiError(env, `断点续跑失败 (HTTP ${res.status})`))
      }
      const resumed = env.data as PlanarAsmStatus
      jobOriginRef.current = { ...originSnapshot, jobId: resumed.job_id }
      setJob(resumed)
      setInfoMsg(`已基于历史最优尺寸热启动续跑任务 ${resumed.job_id}`)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const handleSingleHfssLaunch = async (runSimulation: boolean) => {
    if (!isSteppedLpf && !refMatrix) {
      setErr('请先在阶段 ① 完成耦合矩阵综合。')
      return
    }
    if (isSingleHfssRunning || singleLaunchBusy !== null || isRunning) {
      return
    }
    setSingleLaunchBusy(runSimulation ? 'solve' : 'build')
    setSingleHfssStopping(false)
    setErr(null)
    setInfoMsg(null)
    const launchOriginSig = currentPlanarSig
    try {
      const res = await fetch('/api/v1/em/hfss/launch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...buildRequestBase(),
          ...aedtArgs,
          run_simulation: runSimulation,
          non_graphical: !showHfssGui,
        }),
      })
      const env = await parseResponseJsonSafe(res)
      if (!res.ok || !env?.ok || !env.data || typeof env.data !== 'object') {
        throw new Error(extractApiError(env, `启动本地 HFSS 单次任务失败 (HTTP ${res.status})`))
      }
      const d = env.data as Record<string, unknown>
      const jobId = String(d.job_id ?? '')
      if (!jobId) {
        throw new Error('后端未返回有效的 HFSS 任务 ID (job_id)')
      }
      const stageVal = String(d.stage ?? d.status ?? 'launched')
      const statusVal = String(d.status ?? stageVal)
      setSingleHfssJob({
        job_id: jobId,
        status: statusVal,
        stage: stageVal,
        message: String(
          d.message ??
            (runSimulation
              ? `已启动本地 HFSS 单次建模与求解（任务 ${jobId}）…`
              : `已启动本地 HFSS 生成原生 3D 模型（任务 ${jobId}）…`),
        ),
        s2p_text: typeof d.s2p_text === 'string' ? d.s2p_text : null,
        s2p_path: typeof d.s2p_path === 'string' ? d.s2p_path : null,
        s2p_ready: Boolean(d.s2p_ready),
        aedt_version: typeof d.aedt_version === 'string' ? d.aedt_version : null,
        job_dir: typeof d.job_dir === 'string' ? d.job_dir : null,
        error: typeof d.error === 'string' ? d.error : null,
        run_simulation: runSimulation,
        originSig: launchOriginSig,
      })
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setSingleLaunchBusy(null)
    }
  }

  const handleCancelSingleHfss = async () => {
    if (!singleHfssJob?.job_id || singleHfssStopping) return
    const targetId = singleHfssJob.job_id
    setSingleHfssStopping(true)
    setErr(null)
    try {
      const res = await fetch(`/api/v1/em/hfss/jobs/${encodeURIComponent(targetId)}/cancel`, {
        method: 'POST',
      })
      const env = await parseResponseJsonSafe(res)
      singlePollAbortRef.current?.abort()
      if (res.ok && env?.ok && env.data && typeof env.data === 'object') {
        const d = env.data as Record<string, unknown>
        const nextStage = String(d.stage ?? d.status ?? 'cancelled')
        setSingleHfssJob((prev) =>
          prev && prev.job_id === targetId
            ? {
                ...prev,
                status: String(d.status ?? nextStage),
                stage: nextStage,
                message: String(d.message ?? '已取消单次 HFSS 任务'),
              }
            : prev,
        )
      } else {
        setSingleHfssJob((prev) =>
          prev && prev.job_id === targetId
            ? {
                ...prev,
                status: 'cancelled',
                stage: 'cancelled',
                message:
                  res.status === 404 || res.status === 405
                    ? '已停止前端轮询；若本机 AEDT 仍在后台求解，请在 HFSS 窗口中手动停止。'
                    : extractApiError(env, `已停止轮询 (HTTP ${res.status})`),
              }
            : prev,
        )
      }
      notify('warning', '已停止 HFSS 单次任务跟踪', `任务 ${targetId}`)
    } catch (e) {
      singlePollAbortRef.current?.abort()
      setSingleHfssJob((prev) =>
        prev && prev.job_id === targetId
          ? {
              ...prev,
              status: 'cancelled',
              stage: 'cancelled',
              message: `停止请求异常，已中止前端轮询：${e instanceof Error ? e.message : String(e)}`,
            }
          : prev,
      )
    } finally {
      setSingleHfssStopping(false)
    }
  }

  const resolveSingleHfssS2p = async (): Promise<{ s2pText: string; filename: string }> => {
    if (!singleHfssJob) {
      throw new Error('暂无单次 HFSS 求解记录')
    }
    const targetJobId = singleHfssJob.job_id
    if (singleHfssJob.s2p_text && singleHfssJob.s2p_text.trim()) {
      return {
        s2pText: singleHfssJob.s2p_text,
        filename: `${targetJobId}.s2p`,
      }
    }
    const res = await fetch('/api/v1/em/hfss/latest-s2p')
    const env = await parseResponseJsonSafe(res)
    const d = env?.ok && env.data && typeof env.data === 'object' ? (env.data as Record<string, unknown>) : null
    if (res.ok && d && typeof d.s2p_text === 'string' && d.s2p_text.trim()) {
      if (typeof d.job_id !== 'string' || d.job_id !== targetJobId) {
        throw new Error(
          `最新 S2P 属于其他任务 (${String(d.job_id ?? '未知')})，当前单次任务 (${targetJobId}) 尚未产出对应的 .s2p 文件`,
        )
      }
      const txt = d.s2p_text
      const fname = typeof d.filename === 'string' && d.filename.trim() ? d.filename : `${targetJobId}.s2p`
      setSingleHfssJob((prev) =>
        prev && prev.job_id === targetJobId ? { ...prev, s2p_text: txt, s2p_ready: true } : prev,
      )
      return { s2pText: txt, filename: fname }
    }
    throw new Error(extractApiError(env, '尚未读取到该次 HFSS 求解产出的 .s2p 文件'))
  }

  const handleDownloadSingleHfssS2p = async () => {
    if (!singleHfssJob || singleHfssS2pBusy !== null) return
    setSingleHfssS2pBusy('download')
    setErr(null)
    try {
      const { s2pText, filename } = await resolveSingleHfssS2p()
      downloadBlob(filename, s2pText)
      setInfoMsg(`已下载单次 HFSS 求解 S2P (${filename})`)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setSingleHfssS2pBusy(null)
    }
  }

  const handleSendSingleHfssToCme = async () => {
    if (!singleHfssJob || singleHfssS2pBusy !== null) return
    if (isSingleHfssStale) {
      setErr('当前规格/基材/矩阵已变更，该历史单次 HFSS 结果不可送入当前规格的 CME 诊断。')
      return
    }
    setSingleHfssS2pBusy('cme')
    setErr(null)
    try {
      const { s2pText, filename } = await resolveSingleHfssS2p()
      setCmeState({
        s2pText,
        sourceLabel: `HFSS 单次求解 (${cfg.filterKind} · ${filename})`,
        result: null,
      })
      setActiveTab('cme')
      notify('success', '已送入 Stage ④ CME 诊断', `来源: ${singleHfssJob.job_id} (${filename})`)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setSingleHfssS2pBusy(null)
    }
  }

  const handleSendBestToCme = async () => {
    if (!job?.job_id) return
    if (!jobMatchesCurrentDesign) {
      setErr('当前规格/基材/矩阵已变更，历史 Auto-ASM 的 S2P 快照不可送入当前规格的 CME 诊断。')
      return
    }
    setCmeSending(true)
    setErr(null)
    try {
      const res = await fetch(`/api/v1/em/hfss/auto-asm/${encodeURIComponent(job.job_id)}/s2p`)
      const env = await parseResponseJsonSafe(res)
      const dataObj =
        env?.data && typeof env.data === 'object' ? (env.data as Record<string, unknown>) : null
      if (!res.ok || !env?.ok || !dataObj?.s2p_text) {
        throw new Error(extractApiError(env, `读取最优 .s2p 失败 (HTTP ${res.status})`))
      }
      const fname = typeof dataObj.filename === 'string' && dataObj.filename ? dataObj.filename : 'final_hfss.s2p'
      setCmeState({
        s2pText: String(dataObj.s2p_text),
        sourceLabel: `HFSS Auto-ASM (${job.filter_kind} · ${fname})`,
        result: null,
      })
      setActiveTab('cme')
      notify('success', '已送入 Stage ④ CME 诊断', `来源: ${job.job_id} (${fname})`)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setCmeSending(false)
    }
  }

  const handleStop = async () => {
    if (!job?.job_id || asmStopping) return
    const targetId = job.job_id
    setAsmStopping(true)
    setErr(null)
    try {
      const res = await fetch(`/api/v1/em/hfss/auto-asm/${encodeURIComponent(targetId)}/stop`, {
        method: 'POST',
      })
      if (res.status === 404) {
        setAsmStopping(false)
        setJob((prev) =>
          prev && prev.job_id === targetId
            ? {
                ...prev,
                status: 'failed',
                stage: 'failed',
                message: '后端任务已丢失或服务已重启 (HTTP 404)，可点击重置',
              }
            : prev,
        )
        return
      }
      const env = await parseResponseJsonSafe(res)
      if (!res.ok || !env?.ok) {
        throw new Error(extractApiError(env, `停止 Auto-ASM 失败 (HTTP ${res.status})`))
      }
      if (env.data) {
        const next = env.data as PlanarAsmStatus
        setJob(next)
        if (next.status !== 'running' && next.status !== 'queued') {
          setAsmStopping(false)
        }
      }
    } catch (e) {
      setAsmStopping(false)
      setErr(e instanceof Error ? e.message : String(e))
    }
  }

  const handleWriteback = async () => {
    if (!job?.job_id || !projectId.trim()) return
    if (!jobMatchesCurrentDesign) {
      setErr('当前左侧规格/基材/矩阵已变更，该历史 Auto-ASM 任务不可回写到当前工程；请重新运行优化。')
      return
    }
    setWbBusy(true)
    setErr(null)
    try {
      const res = await fetch(`/api/v1/em/hfss/auto-asm/${encodeURIComponent(job.job_id)}/writeback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: projectId.trim(),
          center_freq_mhz: effFreqMhz,
          bandwidth_mhz: effBwMhz,
          matrix: refMatrix,
          topology: useFilterStore.getState().goldenResult?.topology ?? spec.topology,
        }),
      })
      const env = await parseResponseJsonSafe(res)
      if (!res.ok || !env?.ok || !env.data || typeof env.data !== 'object') {
        throw new Error(extractApiError(env, `工程回写失败 (HTTP ${res.status})`))
      }
      const d = env.data as Record<string, unknown>
      const written = Array.isArray(d.written_artifacts) ? d.written_artifacts.length : 0
      setInfoMsg(
        `已归档至 projects/${String(d.project_id ?? projectId.trim())} (版本 ${String(d.revision_tag ?? 'latest')}，共 ${written} 份文件)`,
      )
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setWbBusy(false)
    }
  }

  useEffect(() => {
    const origin = jobOriginRef.current
    if (!job?.best_payload || Object.keys(job.best_payload).length === 0 || !origin || origin.jobId !== job.job_id) {
      return
    }
    // Strictly preserve the frozen job-launch metadata & only sync if current design still matches origin!
    const candidate = {
      filterKind: origin.filterKind,
      order: origin.order,
      centerFreqMhz: origin.centerFreqMhz,
      bandwidthMhz: origin.bandwidthMhz,
      substratePreset: origin.substratePreset,
      configSig: origin.configSig,
      matrixSig: origin.matrixSig,
      jobId: job.job_id,
      status: job.status,
      bestRlDb: job.best_rl_db,
      bestIlDb: job.best_il_db,
      bestVarsMm: { ...(job.best_vars_mm || {}) },
      bestPayload: { ...job.best_payload },
      updatedAt: Date.now(),
    }
    const stillMatches = matchesPlanarConverged(candidate, {
      filterKind: cfg.filterKind,
      order: spec.order,
      centerFreqMhz: effFreqMhz,
      bandwidthMhz: effBwMhz,
      substratePreset: cfg.substratePreset,
      configSig: currentConfigSig,
      matrixSig: isSteppedLpf ? '' : computeMatrixSignature(refMatrix),
    })
    if (stillMatches) {
      setPlanarAsmConverged(candidate)
    }
  }, [
    job?.job_id,
    job?.status,
    job?.best_rl_db,
    job?.best_il_db,
    job?.best_payload,
    job?.best_vars_mm,
    cfg.filterKind,
    cfg.substratePreset,
    currentConfigSig,
    spec.order,
    effFreqMhz,
    effBwMhz,
    isSteppedLpf,
    refMatrix,
    setPlanarAsmConverged,
  ])

  const buildMergedExportPayload = useCallback(
    (fmt: 'dxf' | 'gerber' | 'gerber_zip' | 'step') => {
      const hasConverged = Boolean(
        jobMatchesCurrentDesign && job?.best_payload && Object.keys(job.best_payload).length > 0,
      )
      return buildPlanarOrWaveguideExportPayload({
        cavityConfig: cfg,
        spec,
        refMatrix,
        includeTopology: true,
        fmt,
        planarAsmConverged,
        explicitConvergedPayload: hasConverged ? job?.best_payload : null,
      }).payload
    },
    [cfg, spec, refMatrix, planarAsmConverged, job?.best_payload, jobMatchesCurrentDesign],
  )

  const handleDownloadStep = async () => {
    if (exportBusy !== null) return
    if (!isSteppedLpf && !refMatrix) {
      setErr('请先在阶段 ① 完成耦合矩阵综合后再导出 STEP。')
      return
    }
    setExportBusy('step')
    setErr(null)
    try {
      const merged = buildMergedExportPayload('step')
      const res = await fetch('/api/v1/em/geometry/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(merged),
      })
      const env = await parseResponseJsonSafe(res)
      const dataObj =
        env?.data && typeof env.data === 'object' ? (env.data as Record<string, unknown>) : null
      if (!res.ok || !env?.ok || typeof dataObj?.content !== 'string' || !dataObj.content) {
        throw new Error(extractApiError(env, `STEP 导出失败 (HTTP ${res.status})`))
      }
      downloadBlob(`${cfg.filterKind}_N${spec.order}_model.step`, dataObj.content)
      setInfoMsg('已导出 3D 实体模型 (.step)')
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setExportBusy(null)
    }
  }

  const handleDownloadDxf = async () => {
    if (exportBusy !== null) return
    if (!isSteppedLpf && !refMatrix) {
      setErr('请先在阶段 ① 完成耦合矩阵综合后再导出 DXF。')
      return
    }
    setExportBusy('dxf')
    setErr(null)
    try {
      const merged = buildMergedExportPayload('dxf')
      const res = await fetch('/api/v1/em/geometry/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(merged),
      })
      const env = await parseResponseJsonSafe(res)
      const dataObj =
        env?.data && typeof env.data === 'object' ? (env.data as Record<string, unknown>) : null
      if (!res.ok || !env?.ok || typeof dataObj?.content !== 'string' || !dataObj.content) {
        throw new Error(extractApiError(env, `DXF 导出失败 (HTTP ${res.status})`))
      }
      downloadBlob(
        isWaveguide ? `waveguide_iris_N${spec.order}_drawing.dxf` : `${cfg.filterKind}_N${spec.order}_pcb_drawing.dxf`,
        dataObj.content,
      )
      setInfoMsg('已导出工程图 (.dxf)')
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setExportBusy(null)
    }
  }

  const handleDownloadGerber = async () => {
    if (exportBusy !== null) return
    if (!isSteppedLpf && !refMatrix) {
      setErr('请先在阶段 ① 完成耦合矩阵综合后再导出 Gerber 制板包。')
      return
    }
    setExportBusy('gerber')
    setErr(null)
    try {
      const merged = buildMergedExportPayload('gerber_zip')
      const res = await fetch('/api/v1/em/geometry/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(merged),
      })
      const env = await parseResponseJsonSafe(res)
      const dataObj =
        env?.data && typeof env.data === 'object' ? (env.data as Record<string, unknown>) : null
      if (!res.ok || !env?.ok || typeof dataObj?.content_b64 !== 'string' || !dataObj.content_b64) {
        throw new Error(extractApiError(env, `Gerber 导出失败 (HTTP ${res.status})`))
      }
      downloadBase64Blob(
        String(dataObj.filename || `${cfg.filterKind}_N${spec.order}_gerber_pack.zip`),
        dataObj.content_b64,
        'application/zip',
      )
      const usedConverged = Boolean(
        jobMatchesCurrentDesign && job?.best_payload && Object.keys(job.best_payload).length > 0,
      )
      setInfoMsg(
        `已打包导出 Gerber 制板包 (.zip · 含 ${Number(dataObj.file_count ?? 9)} 个文件，${usedConverged ? '已锁定 ASM 收敛尺寸' : '解析初值'})`,
      )
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setExportBusy(null)
    }
  }

  const handleDownloadReport = async () => {
    if (!job?.job_id || exportBusy !== null) return
    setExportBusy('report')
    setErr(null)
    try {
      const res = await fetch(`/api/v1/em/hfss/auto-asm/${encodeURIComponent(job.job_id)}/report`)
      const env = await parseResponseJsonSafe(res)
      const dataObj =
        env?.data && typeof env.data === 'object' ? (env.data as Record<string, unknown>) : null
      if (!res.ok || !env?.ok || typeof dataObj?.html !== 'string' || !dataObj.html) {
        throw new Error(extractApiError(env, `下载离线 HFSS 收敛报告失败 (HTTP ${res.status})`))
      }
      downloadBlob(`${job.job_id}_report.html`, dataObj.html, 'text/html;charset=utf-8')
      setInfoMsg(`已导出离线 HFSS 收敛报告 (${job.job_id}_report.html)`)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setExportBusy(null)
    }
  }

  const singleHfssCurve = useMemo(
    () => (singleHfssJob?.s2p_text ? parse2PortTouchstoneS2p(singleHfssJob.s2p_text) : null),
    [singleHfssJob?.s2p_text],
  )

  // Auto-fetch matching S2P when a single-HFSS simulation completes without inline s2p_text
  useEffect(() => {
    const targetJobId = singleHfssJob?.job_id
    if (
      !targetJobId ||
      isSingleHfssRunning ||
      singleHfssJob.s2p_text ||
      !(
        singleHfssJob.s2p_ready ||
        (singleHfssJob.run_simulation &&
          (singleHfssStateLower === 'completed' || singleHfssStateLower === 'ready'))
      )
    ) {
      return
    }
    const controller = new AbortController()
    void fetch('/api/v1/em/hfss/latest-s2p', { signal: controller.signal })
      .then(async (res) => {
        const env = await parseResponseJsonSafe(res)
        if (controller.signal.aborted) return
        const d =
          env?.ok && env.data && typeof env.data === 'object'
            ? (env.data as Record<string, unknown>)
            : null
        if (
          res.ok &&
          d &&
          typeof d.s2p_text === 'string' &&
          d.s2p_text.trim() &&
          typeof d.job_id === 'string' &&
          d.job_id === targetJobId
        ) {
          setSingleHfssJob((prev) =>
            prev && prev.job_id === targetJobId
              ? { ...prev, s2p_text: String(d.s2p_text), s2p_ready: true }
              : prev,
          )
        }
      })
      .catch(() => {})
    return () => {
      controller.abort()
    }
  }, [
    singleHfssJob?.job_id,
    singleHfssJob?.s2p_text,
    singleHfssJob?.s2p_ready,
    singleHfssJob?.run_simulation,
    singleHfssStateLower,
    isSingleHfssRunning,
  ])

  const sParamOption = useMemo<EChartsOption>(() => {
    const freqs = job?.best_s_params?.freq_mhz || []
    const s11 = job?.best_s_params?.s11_db || []
    const s21 = job?.best_s_params?.s21_db || []
    const hasAsmCurve = freqs.length >= 2
    const s11Pts = freqs.map((f, i) => [Number(f.toFixed(2)), Number((s11[i] ?? -80).toFixed(3))])
    const s21Pts = freqs.map((f, i) => [Number(f.toFixed(2)), Number((s21[i] ?? -80).toFixed(3))])
    const series: NonNullable<EChartsOption['series']> = []
    if (hasAsmCurve || !singleHfssCurve) {
      series.push(
        {
          name: 'S11 (dB)',
          type: 'line',
          showSymbol: false,
          data: s11Pts,
          lineStyle: { color: '#38bdf8', width: 1.8 },
          itemStyle: { color: '#38bdf8' },
        },
        {
          name: 'S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: s21Pts,
          lineStyle: { color: '#fbbf24', width: 2.0 },
          itemStyle: { color: '#fbbf24' },
        },
      )
    }
    if (singleHfssCurve && singleHfssCurve.freq_mhz.length >= 2) {
      const shS11Pts = singleHfssCurve.freq_mhz.map((f, i) => [
        Number(f.toFixed(2)),
        Number((singleHfssCurve.s11_db[i] ?? -80).toFixed(3)),
      ])
      const shS21Pts = singleHfssCurve.freq_mhz.map((f, i) => [
        Number(f.toFixed(2)),
        Number((singleHfssCurve.s21_db[i] ?? -80).toFixed(3)),
      ])
      series.push(
        {
          name: '单次 HFSS S11 (dB)',
          type: 'line',
          showSymbol: false,
          data: shS11Pts,
          lineStyle: {
            color: hasAsmCurve ? '#a78bfa' : '#38bdf8',
            width: hasAsmCurve ? 1.6 : 1.8,
            type: hasAsmCurve ? 'dashed' : 'solid',
          },
          itemStyle: { color: hasAsmCurve ? '#a78bfa' : '#38bdf8' },
        },
        {
          name: '单次 HFSS S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: shS21Pts,
          lineStyle: {
            color: '#34d399',
            width: hasAsmCurve ? 1.8 : 2.0,
            type: hasAsmCurve ? 'dashed' : 'solid',
          },
          itemStyle: { color: '#34d399' },
        },
      )
    }
    return {
      animation: false,
      backgroundColor: 'transparent',
      grid: { left: 48, right: 20, top: 30, bottom: 34 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : [params]
          const lines: string[] = []
          let freqHeader = ''
          for (const rawItem of items) {
            if (!rawItem || typeof rawItem !== 'object') continue
            const item = rawItem as {
              seriesName?: string
              marker?: string
              value?: unknown
            }
            const valArr = Array.isArray(item.value) ? item.value : null
            const fMhz = valArr && typeof valArr[0] === 'number' ? valArr[0] : null
            const dbVal = valArr && typeof valArr[1] === 'number' ? valArr[1] : null
            if (!freqHeader && fMhz !== null) {
              freqHeader = `${fMhz.toFixed(2)} MHz`
            }
            if (item.seriesName && dbVal !== null) {
              lines.push(`${item.marker ?? ''}${escHtml(item.seriesName)}: ${dbVal.toFixed(2)} dB`)
            }
          }
          return freqHeader ? `${freqHeader}<br/>${lines.join('<br/>')}` : lines.join('<br/>')
        },
      },
      legend: {
        type: 'scroll',
        top: 2,
        left: 48,
        right: 20,
        textStyle: { color: '#94a3b8', fontSize: 11 },
        pageIconColor: '#94a3b8',
        pageTextStyle: { color: '#94a3b8', fontSize: 9 },
      },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        nameLocation: 'middle',
        nameGap: 20,
        nameTextStyle: { color: '#94a3b8', fontSize: 10 },
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        min: -80,
        max: 0,
        name: 'dB',
        nameGap: 10,
        nameTextStyle: { color: '#94a3b8', fontSize: 10 },
        axisLine: { lineStyle: { color: '#334155' } },
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series,
    }
  }, [job?.best_s_params, singleHfssCurve])

  const hasSingleHfssS2p = Boolean(
    singleHfssJob &&
      (singleHfssJob.s2p_text ||
        singleHfssJob.s2p_ready ||
        (singleHfssJob.run_simulation && singleHfssStateLower === 'completed')),
  )
  const isSingleHfssFailed =
    singleHfssStateLower === 'failed' ||
    singleHfssStateLower === 'error' ||
    Boolean(singleHfssJob?.error)
  const missingMatrix = !isSteppedLpf && !refMatrix

  const singleLaunchTitle = (mode: 'build' | 'solve') =>
    missingMatrix
      ? '请先在阶段 ① 完成耦合矩阵综合后再启动本机 HFSS'
      : isRunning
        ? '全波 Auto-ASM 正在运行中，请先等待完成或停止后再执行单次 HFSS 任务'
        : isSingleHfssRunning
          ? '已有单次 HFSS 任务运行中，请先等待完成、点击停止或强制重置'
          : singleLaunchBusy !== null
            ? '正在向本机 AEDT 提交单次任务…'
            : mode === 'solve'
              ? '在本机 HFSS 中建立原生参数化 3D 模型并立即执行单次全波扫频求解'
              : '仅在本机 HFSS 中建立原生参数化 3D 模型与波端口（不执行求解）'

  const startAsmTitle = missingMatrix
    ? '请先在阶段 ① 完成耦合矩阵综合后再启动 Auto-ASM'
    : isSingleHfssRunning
      ? '已有单次 HFSS 任务运行中，请先等待完成或停止后再启动全波闭环'
      : isRunning
        ? '全波 Auto-ASM 迭代任务正在运行中'
        : busy
          ? '正在提交 Auto-ASM 闭环任务…'
          : '启动本机 HFSS 原生全波 Auto-ASM 自动闭环优化'

  const geomExportTitle = (label: string) =>
    missingMatrix
      ? '请先在阶段 ① 完成耦合矩阵综合后再导出制造文件'
      : exportBusy !== null
        ? '当前已有导出任务正在执行，请稍候…'
        : label

  const writebackTitle = !job?.job_id
    ? '请先运行一次全波 Auto-ASM 任务后再定版回写至工程目录'
    : isRunning
      ? 'Auto-ASM 任务仍在运行中，请等待完成或停止后再归档回写'
      : !projectId.trim()
        ? '请先填写工程目录 ID (projects/<id>)'
        : !jobMatchesCurrentDesign
          ? '当前规格、基材或耦合矩阵已变更，该历史快照不可回写到当前工程；请重新运行优化'
          : wbBusy
            ? '正在归档回写至工程目录…'
            : '将本次收敛尺寸、S2P、CAD/Gerber/DXF 与报告归档写入 projects/ 工程目录'

  const reportTitle = !job?.job_id
    ? '请先运行一次全波 Auto-ASM 任务后再导出离线收敛报告'
    : exportBusy !== null
      ? '当前已有导出任务正在执行，请稍候…'
      : '下载离线 HTML HFSS 全波收敛与指标签核报告'

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
      {/* Left Control Column */}
      <aside
        className="rf-insp rf-insp-lg overflow-y-auto p-3 space-y-3 border-b lg:border-b-0"
        style={
          {
            '--pane-w': `${leftW}px`,
            background: 'var(--s1)',
            borderColor: 'var(--ln)',
          } as CSSProperties
        }
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 font-semibold text-xs" style={{ color: 'var(--t0)' }}>
            <Zap className="h-3.5 w-3.5" style={{ color: 'var(--ac)' }} />
            <span>
              {isWaveguide
                ? '矩形波导膜片 · 原生 HFSS 自动闭环 (Auto-ASM)'
                : '平面 / SIW 原生 HFSS 自动闭环 (Auto-ASM)'}
            </span>
          </div>
          <button type="button" onClick={onBackToStage2} className="rf-btn sm ghost">
            返回 3D
          </button>
        </div>

        <div className="rounded-lg p-2.5 space-y-2 text-[11px]" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
          <div className="flex items-center justify-between gap-1">
            <span style={{ color: 'var(--t2)' }}>当前仿真对象</span>
            <span className="rf-mono font-semibold text-right" style={{ color: 'var(--t0)' }}>
              {FILTER_KIND_LABELS[cfg.filterKind] ?? cfg.filterKind} · N={spec.order}
            </span>
          </div>
          <div className="flex items-center justify-between text-[10px] rf-mono" style={{ color: 'var(--t2)' }}>
            <span>
              {isSteppedLpf
                ? `截止 f_c=${effFreqMhz.toFixed(1)} MHz · RL≥${spec.return_loss_db} dB`
                : `f₀=${effFreqMhz.toFixed(1)} MHz · BW=${effBwMhz.toFixed(1)} MHz`}
            </span>
            {!isWaveguide && <span>Z₀={cfg.z0Ohm}Ω</span>}
          </div>

          {/* Local AEDT Version Selector */}
          <div className="pt-1.5 border-t space-y-1.5" style={{ borderColor: 'var(--ln)' }}>
            <div className="flex items-center justify-between">
              <span className="text-[10.5px] font-medium" style={{ color: 'var(--t2)' }}>
                本机 Ansys HFSS 版本
              </span>
              <div className="flex items-center gap-1">
                <span className={`rf-tag text-[9.5px] ${hfssInstalls.length > 0 ? 'ok' : 'am'}`}>
                  {hfssInstalls.length > 0 ? `已检测到 ${hfssInstalls.length} 个` : '未检测到 AEDT'}
                </span>
                <button
                  type="button"
                  onClick={() => void refreshHfssInstallations()}
                  disabled={hfssScanning}
                  className="rf-btn sm ghost"
                  title="重新扫描本机 Ansys Electronics Desktop 安装路径"
                >
                  <RefreshCw className={`h-3 w-3 ${hfssScanning ? 'animate-spin' : ''}`} />
                </button>
              </div>
            </div>
            <select
              value={selectedHfssVer}
              onChange={(e) => setSelectedHfssVer(e.target.value)}
              className="rf-inp w-full text-[11px]"
            >
              {hfssInstalls.map((inst) => (
                <option key={`${inst.version}-${inst.exe_path}`} value={inst.version}>
                  AEDT {inst.version} {inst.running ? '(运行中)' : ''}
                </option>
              ))}
              {hfssInstalls.length === 0 && <option value="">自动探测系统默认 AEDT</option>}
              <option value="custom">自定义 ansysedt.exe 路径...</option>
            </select>
            {selectedHfssVer === 'custom' && (
              <input
                type="text"
                value={customHfssExe}
                onChange={(e) => setCustomHfssExe(e.target.value)}
                placeholder="例如: C:\Program Files\AnsysEM\v241\Win64\ansysedt.exe"
                className="rf-inp w-full text-[10.5px] rf-mono"
              />
            )}
          </div>

          {/* Step 1: Single-run HFSS verification vs Step 2: Multi-iteration Auto-ASM */}
          <div className="pt-1.5 border-t space-y-1.5" style={{ borderColor: 'var(--ln)' }}>
            <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
              快速单次验证（不执行多轮迭代，适合检查初值模型与单次 S 参数）：
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => void handleSingleHfssLaunch(false)}
                disabled={singleLaunchBusy !== null || isSingleHfssRunning || isRunning || missingMatrix}
                className="rf-btn sm ghost justify-center"
                title={singleLaunchTitle('build')}
              >
                <Cpu className="h-3 w-3" /> {singleLaunchBusy === 'build' ? '建模中...' : 'HFSS 仅建模'}
              </button>
              <button
                type="button"
                onClick={() => void handleSingleHfssLaunch(true)}
                disabled={singleLaunchBusy !== null || isSingleHfssRunning || isRunning || missingMatrix}
                className="rf-btn sm acc justify-center"
                title={singleLaunchTitle('solve')}
              >
                <Zap className="h-3 w-3" /> {singleLaunchBusy === 'solve' ? '启动中...' : 'HFSS 单次求解'}
              </button>
            </div>

            {singleHfssJob && (
              <div
                className="rounded-md p-2 space-y-1.5 text-[10.5px]"
                style={{
                  background: 'var(--s1)',
                  border: `1px solid ${
                    isSingleHfssFailed
                      ? 'var(--er-l)'
                      : isSingleHfssStale
                        ? 'var(--wa-l)'
                        : singleHfssStateLower === 'completed' || singleHfssStateLower === 'ready'
                          ? 'var(--ok-l)'
                          : 'var(--ac-l)'
                  }`,
                }}
              >
                <div className="flex flex-wrap items-center justify-between gap-1">
                  <div className="flex flex-wrap items-center gap-1 min-w-0">
                    <span
                      className={`rf-tag rf-mono text-[9.5px] ${
                        isSingleHfssFailed
                          ? 'bad'
                          : isSingleHfssStale
                            ? 'warn'
                            : singleHfssStateLower === 'completed' || singleHfssStateLower === 'ready'
                              ? 'ok'
                              : 'cy'
                      }`}
                    >
                      {singleHfssJob.aedt_version ? `AEDT ${singleHfssJob.aedt_version} · ` : ''}
                      {singleHfssJob.stage || singleHfssJob.status}
                    </span>
                    <span className="text-[10px]" style={{ color: 'var(--t2)' }}>
                      {singleHfssJob.run_simulation ? '单次建模+求解' : '仅建模'}
                    </span>
                    {isSingleHfssStale && (
                      <span className="rf-tag warn text-[9.5px]">历史快照（规格已变更）</span>
                    )}
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {isSingleHfssRunning && (
                      <button
                        type="button"
                        onClick={() => void handleCancelSingleHfss()}
                        disabled={singleHfssStopping}
                        className="rf-btn sm danger"
                        title={
                          singleHfssStopping
                            ? '正在向后端发送取消指令…'
                            : '停止当前单次 HFSS 任务并中止状态轮询'
                        }
                      >
                        <Square className="h-2.5 w-2.5 fill-current" />{' '}
                        {singleHfssStopping ? '停止中…' : '停止'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={handleResetSingleHfssJob}
                      className="rf-btn sm ghost"
                      title={
                        isSingleHfssRunning
                          ? '强制重置前端单次任务状态（用于后端重启或卡死时恢复）'
                          : '清除当前单次 HFSS 任务状态卡片'
                      }
                    >
                      {isSingleHfssRunning ? '强制重置' : '清除'}
                    </button>
                  </div>
                </div>

                {isSingleHfssRunning && (
                  <div
                    className="h-1.5 w-full rounded-full overflow-hidden"
                    style={{ background: 'var(--s3)' }}
                  >
                    <div
                      className="h-full rounded-full animate-pulse transition-all"
                      style={{
                        width:
                          singleHfssStateLower === 'analyzing' || singleHfssStateLower === 'solving'
                            ? '75%'
                            : singleHfssStateLower === 'ports' || singleHfssStateLower === 'setup'
                              ? '45%'
                              : '25%',
                        background: 'var(--ac)',
                      }}
                    />
                  </div>
                )}

                <div className="text-[10.5px] leading-snug break-words" style={{ color: 'var(--t1)' }}>
                  {singleHfssJob.message}
                </div>
                <div
                  className="rf-mono text-[9.5px] truncate"
                  style={{ color: 'var(--t3)' }}
                  title={singleHfssJob.job_dir || singleHfssJob.job_id}
                >
                  ID: {singleHfssJob.job_id}
                </div>

                {isSingleHfssFailed && (singleHfssJob.error || singleHfssJob.message) && (
                  <div className="rf-banner bad text-[10px] break-words">
                    <b>AEDT 错误：</b>
                    <span>{singleHfssJob.error || singleHfssJob.message}</span>
                  </div>
                )}

                {!isSingleHfssRunning && !isSingleHfssFailed && hasSingleHfssS2p && (
                  <div className="grid grid-cols-2 gap-1.5 pt-0.5">
                    <button
                      type="button"
                      disabled={singleHfssS2pBusy !== null}
                      onClick={() => void handleDownloadSingleHfssS2p()}
                      className="rf-btn sm ghost justify-center"
                      title={
                        singleHfssS2pBusy !== null
                          ? '正在读取 S2P 文件…'
                          : '下载本次 HFSS 单次求解产出的 Touchstone (.s2p)'
                      }
                    >
                      <Download className="h-3 w-3" />{' '}
                      {singleHfssS2pBusy === 'download' ? '下载中…' : '下载 .s2p'}
                    </button>
                    <button
                      type="button"
                      disabled={singleHfssS2pBusy !== null || isSingleHfssStale}
                      onClick={() => void handleSendSingleHfssToCme()}
                      className="rf-btn sm ok justify-center"
                      title={
                        isSingleHfssStale
                          ? '当前规格已变更，历史单次 HFSS 结果不可送入当前规格的 CME 诊断'
                          : singleHfssS2pBusy !== null
                            ? '正在载入 S2P 到 CME…'
                            : '将本次 HFSS 单次求解 S2P 直接送入 Stage ④ CME 诊断'
                      }
                    >
                      <Send className="h-3 w-3" />{' '}
                      {singleHfssS2pBusy === 'cme' ? '载入中…' : '送入 ④ CME'}
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="pt-1.5 border-t grid grid-cols-2 gap-2 items-end" style={{ borderColor: 'var(--ln)' }}>
            <div>
              <label className="block text-[10px] mb-0.5" style={{ color: 'var(--t2)' }}>目标回波 RL (dB)</label>
              <NumericInput value={targetRl} onChange={setTargetRl} min={10} max={35} step={1} className="rf-inp w-full" />
            </div>
            <div>
              <label className="block text-[10px] mb-0.5" style={{ color: 'var(--t2)' }}>最大迭代轮次</label>
              <NumericInput value={maxIters} onChange={(v) => setMaxIters(Math.round(v))} min={1} max={16} step={1} className="rf-inp w-full" />
            </div>
            <div>
              <label className="block text-[10px] mb-0.5" style={{ color: 'var(--t2)' }}>
                {isWaveguide ? 'CNC 加工步进 (mm)' : 'PCB 网格步进 (mm)'}
              </label>
              <NumericInput value={snapGridMm} onChange={setSnapGridMm} min={0.005} max={0.1} step={0.005} className="rf-inp w-full" />
            </div>
            <div className="flex items-end pb-1">
              {isSiw && (
                <label className="flex items-center gap-1.5 cursor-pointer select-none" style={{ color: 'var(--t1)' }}>
                  <input type="checkbox" checked={twoStageSiw} onChange={(e) => setTwoStageSiw(e.target.checked)} />
                  <span>两阶段 SIW (等效壁→通孔)</span>
                </label>
              )}
            </div>
          </div>

          <div className="pt-1 border-t space-y-1.5 text-[10.5px]" style={{ borderColor: 'var(--ln)', color: 'var(--t2)' }}>
            <label
              className="flex items-center justify-between gap-1.5 cursor-pointer select-none"
              title="关闭时在后台静默隔离求解不抢焦点；开启后弹出 HFSS 窗口实时查看每轮建模与网格求解进度"
            >
              <span className="inline-flex items-center gap-1.5 min-w-0">
                <input
                  type="checkbox"
                  checked={showHfssGui}
                  onChange={(e) => setShowHfssGui(e.target.checked)}
                  className="accent-cyan-500 shrink-0"
                />
                <span className="truncate" style={{ color: 'var(--t1)' }}>
                  前台显示 HFSS 窗口 (实时可视化)
                </span>
              </span>
              <span className={`rf-tag shrink-0 ${showHfssGui ? 'wa' : 'cy'}`}>
                {showHfssGui ? '前台可视' : '后台隔离'}
              </span>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer select-none" style={{ color: 'var(--t1)' }}>
              <input
                type="checkbox"
                checked={autoWriteback}
                onChange={(e) => setAutoWriteback(e.target.checked)}
                className="accent-cyan-500 shrink-0"
              />
              <span>
                {isWaveguide
                  ? '收敛后自动定版回写至工程目录 (含 STEP/DXF/BOM)'
                  : '收敛后自动定版回写至工程目录 (含 Gerber/DXF/BOM)'}
              </span>
            </label>
            <input
              type="text"
              value={projectId}
              onChange={(e) => setProjectId(e.target.value)}
              placeholder="工程目录 ID（projects/<id>）"
              className="rf-inp w-full text-[11px]"
            />

            <button
              type="button"
              onClick={() => setAdvancedOpen((v) => !v)}
              className="flex items-center gap-1 text-[10.5px] pt-1"
              style={{ color: 'var(--t2)' }}
            >
              {advancedOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
              <SlidersHorizontal className="h-3 w-3" />
              <span>高级优化与制造良率选项</span>
            </button>
            {advancedOpen && (
              <div className="rounded p-2 space-y-1.5 text-[10.5px]" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                <label className="flex items-center gap-1.5 cursor-pointer select-none" style={{ color: 'var(--t1)' }}>
                  <input
                    type="checkbox"
                    checked={enableMarginBarrier}
                    onChange={(e) => setEnableMarginBarrier(e.target.checked)}
                    className="accent-cyan-500"
                  />
                  <span>安全裕量屏障（防止尺寸贴近蚀刻/CNC 极限）</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer select-none" style={{ color: 'var(--t1)' }}>
                  <input
                    type="checkbox"
                    checked={enableDesignCentering}
                    onChange={(e) => setEnableDesignCentering(e.target.checked)}
                    className="accent-cyan-500"
                  />
                  <span>达标后良率居中优化（提升最坏公差 RL）</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer select-none" style={{ color: 'var(--t1)' }}>
                  <input
                    type="checkbox"
                    checked={useAdjointDerivatives}
                    onChange={(e) => setUseAdjointDerivatives(e.target.checked)}
                    className="accent-cyan-500"
                  />
                  <span>启用 HFSS 伴随灵敏度加速雅可比</span>
                </label>
                <div className="flex items-center justify-between gap-2 pt-0.5">
                  <span style={{ color: 'var(--t2)' }}>评估制造公差 (±mm)</span>
                  <NumericInput
                    value={cncToleranceMm}
                    onChange={setCncToleranceMm}
                    min={0.002}
                    max={0.1}
                    step={0.005}
                    precision={3}
                    className="rf-inp sm w-20 text-right"
                  />
                </div>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5 pt-1">
            <button
              type="button"
              onClick={handleStart}
              disabled={busy || isRunning || isSingleHfssRunning || missingMatrix}
              className="rf-btn pri flex-1 justify-center"
              title={startAsmTitle}
            >
              <Play className="h-3.5 w-3.5" />
              {isRunning
                ? asmStopping
                  ? '正在停止当前扫频…'
                  : `迭代中 (${job?.current_iter}/${job?.max_iterations})`
                : '启动全波 Auto-ASM'}
            </button>
            {isRunning && (
              <button
                type="button"
                onClick={() => void handleStop()}
                disabled={asmStopping}
                className="rf-btn danger"
                title={
                  asmStopping
                    ? '已发送停止指令，正在等待当前扫频结束并保存历史最优解'
                    : '安全停止 Auto-ASM 并保留历史最优解'
                }
              >
                <Square className="h-3.5 w-3.5" /> {asmStopping ? '正在停止…' : '停止'}
              </button>
            )}
            {job && (
              <button
                type="button"
                onClick={handleResetPlanarAsmJob}
                className="rf-btn sm ghost"
                title={
                  isRunning
                    ? '强制重置前端 Auto-ASM 任务状态（用于后端重启或任务卡死时恢复交互）'
                    : '清除当前 Auto-ASM 任务快照'
                }
              >
                {isRunning ? '强制重置' : '清除'}
              </button>
            )}
            {!isRunning && job && ['stopped', 'completed'].includes(job.status) && (
              <button
                type="button"
                onClick={() => void handleResume()}
                disabled={busy || !jobMatchesCurrentDesign || isSingleHfssRunning}
                className="rf-btn acc"
                title={
                  !jobMatchesCurrentDesign
                    ? '当前规格、基材或耦合矩阵已变更，历史快照不可断点续跑；请重新启动优化'
                    : isSingleHfssRunning
                      ? '单次 HFSS 任务运行中，请等待完成或停止后再续跑'
                      : busy
                        ? '正在提交续跑请求…'
                        : '从上次收敛到的最优尺寸继续热启动迭代'
                }
              >
                <RotateCcw className="h-3.5 w-3.5" /> 续跑
              </button>
            )}
          </div>
          {!isRunning && job && (job.best_s2p_path || (job.best_s_params?.freq_mhz?.length ?? 0) > 0) && (
            <button
              type="button"
              onClick={() => void handleSendBestToCme()}
              disabled={cmeSending || !jobMatchesCurrentDesign}
              className="rf-btn sm ok justify-center w-full"
              title={
                !jobMatchesCurrentDesign
                  ? '当前规格、基材或耦合矩阵已变更，该历史快照的 S2P 不可送入当前规格 CME 诊断'
                  : cmeSending
                    ? '正在读取最优全波 .s2p 并送入 CME…'
                    : '将本次最优全波 .s2p 直接送入阶段 ④ 进行耦合矩阵提取与 Rev2 尺寸修调'
              }
            >
              <Send className="h-3 w-3" /> {cmeSending ? '载入中...' : '将最优全波 S2P 送入 ④ CME 诊断'}
            </button>
          )}
        </div>

        {err && <div className="rf-banner bad text-[11px]">{err}</div>}
        {infoMsg && <div className="rf-banner ok text-[11px]">{infoMsg}</div>}

        {/* Delivery & Writeback Actions */}
        <div className="rounded-lg p-2.5 space-y-2" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
          <div className="text-[11px] font-semibold flex items-center gap-1.5" style={{ color: 'var(--t0)' }}>
            <Layers className="h-3.5 w-3.5" style={{ color: 'var(--ac)' }} />
            <span>{isWaveguide ? '波导 CNC 加工交付 & 工程归档' : '制板工程交付 & 工程归档'}</span>
          </div>
          <div className="grid grid-cols-1 gap-1.5">
            {isWaveguide ? (
              <button
                type="button"
                onClick={() => void handleDownloadStep()}
                disabled={exportBusy !== null || missingMatrix}
                className="rf-btn sm pri justify-start"
                title={geomExportTitle('导出矩形波导 3D 实体模型 (.step)')}
              >
                <Download className="h-3.5 w-3.5" />{' '}
                {exportBusy === 'step' ? '正在导出 .step…' : '导出波导 3D 实体模型 (.step)'}
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void handleDownloadGerber()}
                disabled={exportBusy !== null || missingMatrix}
                className="rf-btn sm pri justify-start"
                title={geomExportTitle('打包导出制板 Gerber + 阻焊开窗与钻孔文件 (.zip)')}
              >
                <Download className="h-3.5 w-3.5" />{' '}
                {exportBusy === 'gerber'
                  ? '正在打包 Gerber…'
                  : '导出制板 Gerber + 钻孔 (.zip)'}
              </button>
            )}
            <button
              type="button"
              onClick={() => void handleDownloadDxf()}
              disabled={exportBusy !== null || missingMatrix}
              className="rf-btn sm ghost justify-start"
              title={geomExportTitle(
                isWaveguide
                  ? '导出波导腔体/膜片 2D 工程图 (.dxf)'
                  : '导出完整 PCB / SIW 2D 工程图 (.dxf 含叠层+钻孔表)',
              )}
            >
              <Download className="h-3.5 w-3.5" />{' '}
              {exportBusy === 'dxf'
                ? '正在导出 .dxf…'
                : isWaveguide
                  ? '导出波导工程图 (.dxf)'
                  : '导出 2D 工程图 (.dxf 含叠层)'}
            </button>
            <button
              type="button"
              onClick={() => void handleWriteback()}
              disabled={!job?.job_id || !jobMatchesCurrentDesign || wbBusy || isRunning || !projectId.trim()}
              className="rf-btn sm ghost justify-start"
              title={writebackTitle}
            >
              <FolderSync className="h-3.5 w-3.5" /> {wbBusy ? '正在归档...' : '定版回写至工程目录 (projects/)'}
            </button>
            <button
              type="button"
              onClick={() => void handleDownloadReport()}
              disabled={!job?.job_id || !jobMatchesCurrentDesign || exportBusy !== null}
              className="rf-btn sm ghost justify-start"
              title={!jobMatchesCurrentDesign ? '当前规格已变更，历史收敛报告已锁定' : reportTitle}
            >
              <FileCode2 className="h-3.5 w-3.5" />{' '}
              {exportBusy === 'report' ? '正在导出报告…' : '下载离线 HFSS 收敛报告 (.html)'}
            </button>
          </div>
        </div>

        {/* Converged Variables */}
        {job && Object.keys(job.best_vars_mm || {}).length > 0 && (
          <div className="rounded-lg p-2.5 space-y-1.5" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
            <div className="flex items-center justify-between text-[11px] font-semibold" style={{ color: 'var(--t0)' }}>
              <span>当前最优收敛尺寸 ({job.snap_grid_mm} mm 网格)</span>
              {job.tolerance_margin_report?.worst_case_rl_db != null && (
                <span className="rf-tag em rf-mono text-[9.5px]">
                  最坏公差 RL {job.tolerance_margin_report.worst_case_rl_db.toFixed(1)} dB
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-1 rf-mono text-[10.5px]">
              {Object.entries(job.best_vars_mm).map(([k, v]) => (
                <div key={k} className="flex justify-between px-1.5 py-0.5 rounded" style={{ background: 'var(--s1)' }}>
                  <span style={{ color: 'var(--t2)' }}>{k}</span>
                  <span style={{ color: 'var(--t0)' }}>{Number(v).toFixed(3)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </aside>
      <SplitResizer
        direction="horizontal"
        onResize={adjustLeftW}
        onReset={resetLeftW}
        className="hidden lg:flex"
      />

      {/* Right Live Telemetry & Convergence Area */}
      <div className="flex-1 min-w-0 overflow-y-auto p-3 space-y-3">
        {!job ? (
          <div className="space-y-3">
            <div
              className="rounded-xl flex items-start gap-2.5 p-3.5"
              style={{ background: 'var(--s1)', border: '1px dashed var(--ln2)' }}
            >
              <CheckCircle2 className="h-5 w-5 shrink-0 mt-0.5" style={{ color: 'var(--ac)' }} />
              <div className="min-w-0 space-y-1">
                <div className="text-xs font-semibold" style={{ color: 'var(--t0)' }}>
                  已就绪：{FILTER_KIND_LABELS[cfg.filterKind] ?? cfg.filterKind} ·{' '}
                  {selectedHfssVer && selectedHfssVer !== 'custom'
                    ? `Ansys HFSS ${selectedHfssVer}`
                    : 'Ansys HFSS'}{' '}
                  全波仿真中心
                </div>
                <p className="text-[11px] leading-relaxed" style={{ color: 'var(--t2)' }}>
                  可选左侧「HFSS 单次求解」快速验证初值 S 参数，或点击「启动全波 Auto-ASM」通过隔离 COM Worker 自动建立原生参数化 HFSS 模型并闭环迭代寻优；如本机未装 HFSS，可直接使用下方开源全波求解器 (openEMS / Palace) 或导出求解包。
                </p>
              </div>
            </div>
            {singleHfssCurve && singleHfssJob && (
              <div className="rounded-lg p-2.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-semibold mb-1.5" style={{ color: 'var(--t0)' }}>
                  <span>
                    HFSS 单次求解全波 S 参数响应 —{' '}
                    <span className="font-normal text-[11px] rf-mono" style={{ color: 'var(--t2)' }}>
                      {singleHfssJob.job_id}
                    </span>
                  </span>
                  {isSingleHfssStale && (
                    <span className="rf-tag warn text-[9.5px]">历史快照（规格已变更）</span>
                  )}
                </div>
                <div className="min-h-[260px] h-[36vh] max-h-[440px]">
                  <EChartBox
                    key={`single-hfss-${cfg.filterKind}`}
                    option={sParamOption}
                    className="w-full h-full"
                  />
                </div>
              </div>
            )}
          </div>
        ) : (
          <>
            {!jobMatchesCurrentDesign && (
              <div className="rf-banner warn text-[11px]">
                <b>历史快照（规格已变更）：</b>
                <span>
                  当前滤波器规格、基材或耦合矩阵已与本任务启动时不一致，回写与送入 CME 已锁定；请针对当前规格重新运行全波优化。
                </span>
              </div>
            )}

            {job.status === 'failed' && job.message && (
              <div className="rf-banner bad text-[11px]">
                <b>HFSS 求解失败：</b>
                <span className="break-words">{job.message}</span>
              </div>
            )}

            <div className="grid grid-cols-2 xl:grid-cols-4 gap-2">
              <div
                className="rounded-lg p-2.5"
                style={{
                  background: 'var(--s1)',
                  border: `1px solid ${
                    !jobMatchesCurrentDesign
                      ? 'var(--wa-l)'
                      : job.best_rl_db != null && job.best_rl_db >= job.target_rl_db
                        ? 'var(--ok-l)'
                        : 'var(--ln)'
                  }`,
                }}
              >
                <div className="flex items-center justify-between gap-1 text-[10.5px]" style={{ color: 'var(--t2)' }}>
                  <span>最优通带回波 RL</span>
                  <span className="rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
                    目标 ≥{job.target_rl_db}dB
                  </span>
                </div>
                <div
                  className="text-base font-bold rf-mono mt-0.5"
                  style={{
                    color: !jobMatchesCurrentDesign
                      ? 'var(--wa)'
                      : job.best_rl_db == null
                        ? 'var(--t3)'
                        : job.best_rl_db >= job.target_rl_db
                          ? 'var(--ok)'
                          : 'var(--wa)',
                  }}
                >
                  {job.best_rl_db != null ? `${job.best_rl_db.toFixed(2)} dB` : '--'}
                </div>
              </div>
              <div className="rounded-lg p-2.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                <div className="text-[10.5px]" style={{ color: 'var(--t2)' }}>任务状态 / 迭代</div>
                <div
                  className="text-xs font-semibold rf-mono mt-1 truncate"
                  style={{
                    color:
                      job.status === 'failed'
                        ? 'var(--er)'
                        : job.status === 'completed'
                          ? 'var(--ok)'
                          : 'var(--t0)',
                  }}
                  title={`${job.status} · ${job.stage}`}
                >
                  {job.status} · {job.stage}
                </div>
                {job.max_iterations > 0 && (
                  <div className="mt-1.5 flex items-center gap-1.5">
                    <div className="flex-1 h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--s3)' }}>
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${Math.min(100, Math.round((job.current_iter / Math.max(1, job.max_iterations)) * 100))}%`,
                          background: job.status === 'failed' ? 'var(--er)' : 'var(--ac)',
                        }}
                      />
                    </div>
                    <span className="rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
                      {job.current_iter}/{job.max_iterations}
                    </span>
                  </div>
                )}
              </div>
              <div className="rounded-lg p-2.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                <div className="text-[10.5px]" style={{ color: 'var(--t2)' }}>通带插损 IL</div>
                <div className="text-sm font-bold rf-mono mt-1" style={{ color: 'var(--t0)' }}>
                  {job.best_il_db != null ? `${job.best_il_db.toFixed(2)} dB` : '--'}
                </div>
              </div>
              <div className="rounded-lg p-2.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
                <div className="text-[10.5px]" style={{ color: 'var(--t2)' }}>已耗时 / 任务 ID</div>
                <div className="text-sm font-bold rf-mono mt-1" style={{ color: 'var(--t0)' }}>
                  {job.elapsed_s.toFixed(1)} s
                </div>
                <div className="rf-mono text-[10px] truncate" style={{ color: 'var(--t3)' }} title={job.job_id}>
                  {job.job_id}
                </div>
              </div>
            </div>

            <div className="rounded-lg p-2.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
              <div className="text-xs font-semibold mb-1.5" style={{ color: 'var(--t0)' }}>
                HFSS 全波最优 S 参数响应 — <span className="font-normal text-[11px]" style={{ color: 'var(--t2)' }}>{job.message}</span>
              </div>
              <div className="min-h-[280px] h-[38vh] max-h-[460px]">
                <EChartBox
                  key={`asm-hfss-${cfg.filterKind}`}
                  option={sParamOption}
                  className="w-full h-full"
                />
              </div>
            </div>

            <div className="rounded-lg p-2.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
              <div className="text-xs font-semibold mb-2" style={{ color: 'var(--t0)' }}>迭代收敛历史</div>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] rf-mono">
                  <thead>
                    <tr className="border-b" style={{ borderColor: 'var(--ln)', color: 'var(--t2)' }}>
                      <th className="py-1 text-left">Iter</th>
                      <th className="py-1 text-left">Stage</th>
                      <th className="py-1 text-right">RL (dB)</th>
                      <th className="py-1 text-right">IL (dB)</th>
                      <th className="py-1 text-right">矩阵残差</th>
                      <th className="py-1 text-right">Δx (mm)</th>
                      <th className="py-1 text-left pl-2">备注</th>
                    </tr>
                  </thead>
                  <tbody>
                    {job.history.map((row) => (
                      <tr key={`${row.iteration}-${row.stage}`} className="border-b" style={{ borderColor: 'var(--ln)' }}>
                        <td className="py-1">{row.iteration}</td>
                        <td className="py-1">{row.stage}</td>
                        <td className="py-1 text-right">{row.inband_rl_db.toFixed(2)}</td>
                        <td className="py-1 text-right">{row.inband_il_db.toFixed(2)}</td>
                        <td className="py-1 text-right">{row.cme_residual.toFixed(4)}</td>
                        <td className="py-1 text-right">{row.step_norm_mm.toFixed(3)}</td>
                        <td className="py-1 pl-2 font-sans" style={{ color: 'var(--t2)' }}>{row.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
        <div className="rounded-lg p-2.5" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
          <OpenSourceEmCard
            filterKind={cfg.filterKind}
            centerFreqMhz={effFreqMhz}
            bandwidthMhz={effBwMhz}
            buildGeometryPayload={() => (isSteppedLpf || refMatrix ? buildMergedExportPayload('dxf') : null)}
          />
        </div>
      </div>
    </div>
  )
}
