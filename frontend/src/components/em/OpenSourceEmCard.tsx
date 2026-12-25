import { parseTouchstonePreview } from '../../lib/touchstonePreview'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  Download,
  FolderDown,
  Play,
  RefreshCw,
  Send,
  Square,
  Terminal,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { extractApiError, fetchBlob, getJsonEnvelope, postJsonEnvelope } from '../../lib/apiClient'
import { downloadBinaryBlob, downloadTextBlob } from '../../lib/download'
import { computeMatrixSignature } from '../../lib/requestEpoch'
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
    activeMatrix,
    cavityConfig,
    emLiveTuneOverrides,
    diplexerConfig,
    setCmeState,
    setActiveTab,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      specOrder: s.spec.order,
      specTopology: s.spec.topology,
      activeMatrix: s.activeMatrix,
      cavityConfig: s.cavityConfig,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      diplexerConfig: s.diplexerConfig,
      setCmeState: s.setCmeState,
      setActiveTab: s.setActiveTab,
      notify: s.notify,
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
  const mountedRef = useRef(true)
  const capsAbortRef = useRef<AbortController | null>(null)
  const launchAbortRef = useRef<AbortController | null>(null)
  const zipAbortRef = useRef<AbortController | null>(null)

  const currentDesignSig = useMemo(
    () =>
      JSON.stringify([
        filterKind,
        Number(centerFreqMhz.toFixed(3)),
        Number(bandwidthMhz.toFixed(3)),
        specOrder,
        specTopology,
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
      specTopology,
      activeMatrix,
      cavityConfig,
      emLiveTuneOverrides,
      diplexerConfig,
    ],
  )
  const isJobStale = Boolean(job?.originSig && job.originSig !== currentDesignSig)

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
      capsAbortRef.current?.abort()
      launchAbortRef.current?.abort()
      zipAbortRef.current?.abort()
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
      const timeoutId = window.setTimeout(() => controller.abort(), 15_000)
      let lastStatus = 0
      try {
        const res = await fetch(
          `/api/v1/em/opensource/jobs/${encodeURIComponent(activeJobId)}`,
          { signal: controller.signal },
        )
        lastStatus = res.status
        if (res.status === 404) {
          failJob('后端任务已丢失或服务已重启 (HTTP 404)，可点击重置')
          return
        }
        const raw = await res.text()
        let parsed: { ok?: boolean; data?: OpenSourceJobStatus } | null = null
        try {
          parsed = raw ? (JSON.parse(raw) as { ok?: boolean; data?: OpenSourceJobStatus }) : null
        } catch {
          parsed = null
        }
        if (!cancelled && mountedRef.current && res.ok && parsed?.ok && parsed.data) {
          consecutiveFailures = 0
          const data = parsed.data
          setJob((prev) =>
            prev && prev.job_id !== activeJobId ? prev : { ...data, originSig: prev?.originSig },
          )
          if (data.status === 'queued' || data.status === 'running') {
            timerId = window.setTimeout(() => void pollOnce(), 2000)
          } else {
            setStopping(false)
          }
          return
        }
        consecutiveFailures += 1
      } catch (e) {
        if (cancelled || !mountedRef.current) return
        // Note: timeout aborts controller too, so count it as a failure unless cancelled
        void e
        consecutiveFailures += 1
      } finally {
        window.clearTimeout(timeoutId)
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
    const controller = new AbortController()
    const timeoutId = window.setTimeout(() => controller.abort(), 20_000)
    try {
      const res = await fetch(
        `/api/v1/em/opensource/jobs/${encodeURIComponent(targetJobId)}/stop`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: '{}',
          signal: controller.signal,
        },
      )
      if (res.status === 404) {
        if (mountedRef.current) {
          setStopping(false)
          setJob((prev) =>
            prev && prev.job_id === targetJobId
              ? {
                  ...prev,
                  status: 'failed',
                  error: '后端任务已丢失或服务已重启 (HTTP 404)，可点击重置',
                }
              : prev,
          )
        }
        return
      }
      const raw = await res.text()
      let parsed: {
        ok?: boolean
        data?: OpenSourceJobStatus
        detail?: unknown
        error?: unknown
      } | null = null
      try {
        parsed = raw
          ? (JSON.parse(raw) as {
              ok?: boolean
              data?: OpenSourceJobStatus
              detail?: unknown
              error?: unknown
            })
          : null
      } catch {
        parsed = null
      }
      if (!res.ok || !parsed?.ok || !parsed.data) {
        throw new Error(extractApiError(parsed, `停止任务失败 (HTTP ${res.status})`))
      }
      if (mountedRef.current) {
        setJob((prev) => ({ ...parsed.data!, originSig: prev?.originSig }))
        notify('warning', '已中止开源全波求解任务', `任务 ${targetJobId} 已终止`)
      }
    } catch (e) {
      if (mountedRef.current) {
        setErr(e instanceof Error ? e.message : String(e))
      }
    } finally {
      window.clearTimeout(timeoutId)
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

      {!compact && (
        <div
          className="rounded px-2 py-1 text-[10px] leading-snug"
          style={{ background: 'var(--s1)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
        >
          {isHighQCavity
            ? '选型建议：高 Q 金属腔体 / 波导 / DR 优先使用本机 HFSS 频域 FEM（FDTD 衰减周期较长）；无 HFSS 许可证时可选 AWS Palace FEM 或直接打包下载 ZIP 到外部工作站求解。'
            : '选型建议：微带 / SIW 平面结构适合先用 openEMS (FDTD) 或 Palace (FEM) 免费快算，再回 HFSS 精修；本机未安装时可直接导出完整 ZIP 求解包。'}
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

          {s2pPreview && (
            <div className="pt-1">
              <div className="h-[190px] w-full">
                <EChartBox option={chartOption} className="w-full h-full" />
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
    </div>
  )
}
