import { useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react'
import { extractApiError } from '../../lib/apiClient'
import { downloadTextBlob } from '../../lib/download'
import { buildHfssComVariables } from '../../lib/payloads/hfssSyncVars'
import { serializeTopDielectricPayload } from '../../lib/payloads/coaxDielectric'
import {
  isPlanarLpfKind,
  resolveEffectivePlanarFreqs,
} from '../../lib/payloads/planarAndWaveguidePayload'
import {
  type CavityDesignConfig,
  type EmLiveTuneOverrides,
  type TuningRoundSnapshot,
  type WorkflowStage,
  useFilterStore,
} from '../../store/useFilterStore'
import type { CouplingMatrixResult, FilterSpec } from '../../types/filter'
import type {
  AutoAsmIterRecord,
  AutoAsmJobStatus,
  CncTolResult,
  LiveTuneState,
  SingleUnitSimData,
  SpaceMappingData,
  SpaceMappingIter,
} from './emTypes'

export interface HfssInstallationInfo {
  version: string
  exe_path: string
  ng_exe_path?: string | null
  root_dir?: string
  source?: string
  running?: boolean
}

export function computeCoaxSpecSig(
  spec: Pick<FilterSpec, 'order' | 'center_freq_mhz' | 'bandwidth_mhz' | 'topology'>,
  cavityConfig: Pick<CavityDesignConfig, 'filterKind' | 'topDielEnabled' | 'topDielEr'>,
): string {
  return `${spec.order}|${spec.center_freq_mhz}|${spec.bandwidth_mhz}|${spec.topology}|${cavityConfig.filterKind}|${cavityConfig.topDielEnabled ? cavityConfig.topDielEr : 0}`
}

export interface CoaxAutoAsmJobState extends AutoAsmJobStatus {
  originSig?: string
  stopping?: boolean
}

export interface HfssJobState {
  job_id: string
  stage: string
  message: string
  originSig?: string
  aedt_version?: string
  design_name?: string
  odd_design_name?: string | null
  half_symmetry?: boolean
  symmetry_mode?: string
  job_dir?: string
  project_path?: string
  s2p_path?: string
  s2p_ready?: boolean
  ports_created?: string[]
  ports_planned?: string[]
}

export interface UseEmHfssAndExportActionsArgs {
  spec: FilterSpec
  goldenResult: CouplingMatrixResult | null
  refMatrix: number[][] | null
  filterKind: CavityDesignConfig['filterKind']
  cavityConfig: CavityDesignConfig
  unitSim: SingleUnitSimData | null
  smData: SpaceMappingData | null
  liveTuneState: LiveTuneState | null
  hasLiveTuneOverrides: boolean
  isOpenChannel: boolean
  effectiveHalfSymmetry: boolean
  effectiveIrisWidths: number[]
  effectivePostSpacings: number[]
  effectiveTuningScrewDiameters: number[]
  pendingRollbackRefreshRef: MutableRefObject<boolean>
  buildGeometryPayload: (
    overrideDesign?: SpaceMappingIter['design'],
    fmt?: 'step' | 'dxf',
    ignoreLiveOverrides?: boolean,
  ) => Record<string, unknown>
  setCavityConfig: (
    patch: Partial<CavityDesignConfig>,
    opts?: { preserveEmState?: boolean },
  ) => void
  setEmLiveTuneOverrides: (patch: Partial<EmLiveTuneOverrides>) => void
  setCncTolResult: (d: CncTolResult | null) => void
  clearStageStale: (stage: WorkflowStage) => void
  setHfssPillStatus: (st: { stage: string; version: string; label: string }) => void
  recordTuningRound: (entry: Omit<TuningRoundSnapshot, 'id' | 'round' | 'ts'>) => void
  notify: (kind: 'info' | 'success' | 'warning' | 'error', title: string, detail?: string) => void
  setErr: (msg: string | null) => void
}

/**
 * Domain hook for EM Stage ③ HFSS automation, Auto-ASM closed-loop jobs,
 * CNC tolerance verification, and CAD/BOM/script/report exports.
 */
export function useEmHfssAndExportActions(args: UseEmHfssAndExportActionsArgs) {
  const {
    spec,
    goldenResult,
    refMatrix,
    filterKind,
    cavityConfig,
    unitSim,
    smData,
    liveTuneState,
    hasLiveTuneOverrides,
    isOpenChannel,
    effectiveHalfSymmetry,
    effectiveIrisWidths,
    effectivePostSpacings,
    effectiveTuningScrewDiameters,
    pendingRollbackRefreshRef,
    buildGeometryPayload,
    setCavityConfig,
    setEmLiveTuneOverrides,
    setCncTolResult,
    clearStageStale,
    setHfssPillStatus,
    recordTuningRound,
    notify,
    setErr,
  } = args

  const activeStage = useFilterStore((s) => s.activeStage)
  const [scriptText, setScriptText] = useState<string | null>(null)
  const [scriptTitle, setScriptTitle] = useState<string>('')
  const [scriptFilename, setScriptFilename] = useState<string>('hfss_filter.py')
  const [scriptCopied, setScriptCopied] = useState<boolean>(false)

  useEffect(() => {
    setScriptText(null)
  }, [filterKind, spec.order, spec.center_freq_mhz, spec.bandwidth_mhz, activeStage])
  const [hfssInstalls, setHfssInstalls] = useState<HfssInstallationInfo[]>([])
  const [selectedHfssVer, setSelectedHfssVer] = useState<string>('auto')
  const [customHfssExe, setCustomHfssExe] = useState<string>('')
  const [hfssRunSim, setHfssRunSim] = useState<boolean>(false)
  const [hfssLaunching, setHfssLaunching] = useState<boolean>(false)
  const [hfssJob, setHfssJob] = useState<HfssJobState | null>(null)
  const [hfssScanning, setHfssScanning] = useState<boolean>(false)

  const [autoAsmMode, setAutoAsmMode] = useState<'design_screwless' | 'screw_tune'>(
    'design_screwless',
  )
  const [autoAsmTargetRl, setAutoAsmTargetRl] = useState<number>(20.0)
  const [autoAsmMaxIters, setAutoAsmMaxIters] = useState<number>(10)
  const [autoAsmNominalIrisScrew, setAutoAsmNominalIrisScrew] = useState<number>(0.0)
  const [autoAsmCoarseToFine, setAutoAsmCoarseToFine] = useState<boolean>(true)
  const [autoAsmVerifyFull, setAutoAsmVerifyFull] = useState<boolean>(true)
  const [autoAsmShowGui, setAutoAsmShowGui] = useState<boolean>(false)
  const [autoAsmFixedScrew, setAutoAsmFixedScrew] = useState<number>(0.5)
  const [autoAsmBusy, setAutoAsmBusy] = useState<boolean>(false)
  const [autoAsmStopping, setAutoAsmStopping] = useState<boolean>(false)
  const [autoAsmJob, setAutoAsmJob] = useState<CoaxAutoAsmJobState | null>(null)
  const [hfssCancelling, setHfssCancelling] = useState<boolean>(false)
  const [autoAsmS2pBusy, setAutoAsmS2pBusy] = useState<boolean>(false)
  const [autoAsmWritebackBusy, setAutoAsmWritebackBusy] = useState<boolean>(false)
  const [cncTolBusy, setCncTolBusy] = useState<boolean>(false)
  const cadExportBusyRef = useRef<boolean>(false)
  const bomExportBusyRef = useRef<boolean>(false)

  const currentSpecSig = useMemo(
    () => computeCoaxSpecSig(spec, cavityConfig),
    [
      spec.order,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.topology,
      cavityConfig.filterKind,
      cavityConfig.topDielEnabled,
      cavityConfig.topDielEr,
    ],
  )

  const refreshHfssInstallations = useCallback(async () => {
    setHfssScanning(true)
    try {
      const r = await fetch('/api/v1/em/hfss/installations')
      const env = await r.json()
      if (env.ok && Array.isArray(env.data)) {
        setHfssInstalls(env.data)
        if (env.data.length > 0) {
          setSelectedHfssVer((cur) => (cur === 'custom' ? cur : String(env.data[0].version)))
        }
      }
    } catch {
      // Non-fatal: user can retry or specify custom path
    } finally {
      setHfssScanning(false)
    }
  }, [])

  useEffect(() => {
    void refreshHfssInstallations()
  }, [refreshHfssInstallations])

  const hfssJobId = hfssJob?.job_id ?? null
  const hfssJobStage = String(hfssJob?.stage ?? '').toLowerCase()
  const hfssJobTerminal = ['ready', 'completed', 'failed', 'error', 'cancelled', 'stopped'].includes(
    hfssJobStage,
  )

  // Poll launched HFSS automation job progress until terminal, with 404 & consecutive failure protection
  useEffect(() => {
    if (!hfssJobId) return
    if (hfssJobStage === 'ready' || hfssJobStage === 'completed') {
      clearStageStale('hfss')
      return
    }
    if (hfssJobTerminal) {
      return
    }
    let cancelled = false
    let timerId: number | null = null
    let consecutiveFailures = 0
    const controller = new AbortController()
    const polledId = hfssJobId

    const failJob = (msg: string) => {
      if (cancelled) return
      setHfssJob((prev) =>
        prev?.job_id === polledId
          ? {
              ...prev,
              stage: 'failed',
              message: msg,
            }
          : prev,
      )
    }

    const pollOnce = async () => {
      if (cancelled || controller.signal.aborted) return
      let lastStatus = 0
      try {
        const r = await fetch(`/api/v1/em/hfss/jobs/${encodeURIComponent(polledId)}`, {
          signal: controller.signal,
        })
        lastStatus = r.status
        if (r.status === 404) {
          failJob('后端任务已丢失或服务已重启 (HTTP 404)，可点击重置')
          return
        }
        const raw = await r.text()
        let env: { ok?: boolean; data?: HfssJobState } | null = null
        try {
          env = raw ? (JSON.parse(raw) as { ok?: boolean; data?: HfssJobState }) : null
        } catch {
          env = null
        }
        if (!cancelled && r.ok && env?.ok && env.data) {
          consecutiveFailures = 0
          const next = env.data
          const nextStage = String(next.stage ?? '').toLowerCase()
          setHfssJob((prev) =>
            prev?.job_id === polledId ? { ...next, originSig: prev.originSig } : prev,
          )
          if (
            !['ready', 'completed', 'failed', 'error', 'cancelled', 'stopped'].includes(nextStage)
          ) {
            timerId = window.setTimeout(() => void pollOnce(), 2500)
          }
          return
        }
        consecutiveFailures += 1
      } catch (err) {
        if (
          cancelled ||
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === 'AbortError')
        ) {
          return
        }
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
      if (!cancelled) {
        timerId = window.setTimeout(() => void pollOnce(), 2500)
      }
    }

    timerId = window.setTimeout(() => void pollOnce(), 2500)
    return () => {
      cancelled = true
      if (timerId !== null) window.clearTimeout(timerId)
      controller.abort()
    }
  }, [hfssJobId, hfssJobStage, hfssJobTerminal, clearStageStale])

  const autoAsmJobId = autoAsmJob?.job_id ?? null
  const autoAsmCurState = String(
    autoAsmJob?.stage ?? autoAsmJob?.state ?? autoAsmJob?.status ?? '',
  ).toLowerCase()
  const autoAsmTerminal = ['completed', 'converged', 'stopped', 'cancelled', 'failed', 'error'].includes(
    autoAsmCurState,
  )

  useEffect(() => {
    if (!autoAsmJobId || autoAsmTerminal) {
      setAutoAsmStopping(false)
    }
  }, [autoAsmJobId, autoAsmTerminal])

  // Poll HFSS Auto-ASM closed-loop optimization job progress with 404 & consecutive failure protection
  useEffect(() => {
    if (!autoAsmJobId) return
    if (autoAsmCurState === 'completed' || autoAsmCurState === 'converged') {
      clearStageStale('hfss')
      return
    }
    if (autoAsmTerminal) {
      return
    }
    let cancelled = false
    let timerId: number | null = null
    let consecutiveFailures = 0
    const controller = new AbortController()
    const polledId = autoAsmJobId

    const failAutoAsm = (msg: string) => {
      if (cancelled) return
      setAutoAsmStopping(false)
      setAutoAsmJob((prev) =>
        prev?.job_id === polledId
          ? {
              ...prev,
              stage: 'failed',
              state: 'failed',
              status: 'failed',
              stopping: false,
              message: msg,
            }
          : prev,
      )
    }

    const pollOnce = async () => {
      if (cancelled || controller.signal.aborted) return
      let lastStatus = 0
      try {
        const r = await fetch(`/api/v1/em/hfss/auto-asm/${encodeURIComponent(polledId)}`, {
          signal: controller.signal,
        })
        lastStatus = r.status
        if (r.status === 404) {
          failAutoAsm('后端任务已丢失或服务已重启 (HTTP 404)，可点击重置')
          return
        }
        const raw = await r.text()
        let env: { ok?: boolean; data?: AutoAsmJobStatus } | null = null
        try {
          env = raw ? (JSON.parse(raw) as { ok?: boolean; data?: AutoAsmJobStatus }) : null
        } catch {
          env = null
        }
        if (!cancelled && r.ok && env?.ok && env.data) {
          consecutiveFailures = 0
          const next = env.data
          const nextState = String(next.stage ?? next.state ?? next.status ?? '').toLowerCase()
          const nextTerminal = [
            'completed',
            'converged',
            'stopped',
            'cancelled',
            'failed',
            'error',
          ].includes(nextState)
          if (nextTerminal) {
            setAutoAsmStopping(false)
          }
          setAutoAsmJob((prev) =>
            prev?.job_id === polledId
              ? {
                  ...next,
                  originSig: prev.originSig,
                  stopping: nextTerminal ? false : prev.stopping,
                }
              : prev,
          )
          if (!nextTerminal) {
            timerId = window.setTimeout(() => void pollOnce(), 2500)
          }
          return
        }
        consecutiveFailures += 1
      } catch (err) {
        if (
          cancelled ||
          controller.signal.aborted ||
          (err instanceof DOMException && err.name === 'AbortError')
        ) {
          return
        }
        consecutiveFailures += 1
      }
      if (consecutiveFailures >= 3) {
        failAutoAsm(
          lastStatus
            ? `后端状态轮询连续失败 3 次 (HTTP ${lastStatus})，任务可能已中断，可点击重置`
            : '后端状态轮询连续失败 3 次（网络或服务连接中断），可点击重置',
        )
        return
      }
      if (!cancelled) {
        timerId = window.setTimeout(() => void pollOnce(), 2500)
      }
    }

    timerId = window.setTimeout(() => void pollOnce(), 2500)
    return () => {
      cancelled = true
      if (timerId !== null) window.clearTimeout(timerId)
      controller.abort()
    }
  }, [autoAsmJobId, autoAsmCurState, autoAsmTerminal, clearStageStale])

  // Keep global top-bar HFSS status pill synchronized (owned exclusively by coaxial family)
  useEffect(() => {
    if (cavityConfig.filterKind !== 'coaxial_cavity') return
    const runningVer = hfssInstalls.find((i) => i.running)?.version ?? hfssInstalls[0]?.version ?? ''
    const asmState = String(
      autoAsmJob?.stage ?? autoAsmJob?.state ?? autoAsmJob?.status ?? '',
    ).toLowerCase()
    const asmRunning =
      Boolean(autoAsmJob) &&
      !['completed', 'converged', 'stopped', 'cancelled', 'failed', 'error', ''].includes(asmState)
    const stage = asmRunning
      ? 'analyzing'
      : hfssLaunching
        ? 'updating'
        : hfssJob?.stage ?? (hfssInstalls.some((i) => i.running) ? 'ready' : 'idle')
    const label = asmRunning
      ? `Auto-ASM #${autoAsmJob?.current_iteration ?? 0}`
      : hfssLaunching
        ? '同步中…'
        : hfssJob?.stage === 'analyzing'
          ? '求解中…'
          : hfssJob?.stage === 'completed' || hfssJob?.s2p_ready
            ? 'S2P 就绪'
            : hfssJob?.stage === 'failed'
              ? '执行失败'
              : hasLiveTuneOverrides
                ? '待同步'
                : hfssInstalls.some((i) => i.running)
                  ? '已连接'
                  : '就绪'
    setHfssPillStatus({ stage, version: runningVer, label })
  }, [cavityConfig.filterKind, hfssInstalls, hfssLaunching, hfssJob, autoAsmJob, hasLiveTuneOverrides, setHfssPillStatus])

  useEffect(() => {
    useFilterStore.getState().setCoaxAutoAsmSummary(
      autoAsmJob?.job_id
        ? { jobId: autoAsmJob.job_id, originSig: autoAsmJob.originSig ?? '' }
        : null,
    )
  }, [autoAsmJob?.job_id, autoAsmJob?.originSig])

  const exportCad = async (fmt: 'step' | 'dxf') => {
    const isLpfKind = isPlanarLpfKind(filterKind)
    if ((!refMatrix && !isLpfKind) || cadExportBusyRef.current) return
    cadExportBusyRef.current = true
    setErr(null)
    try {
      const res = await fetch('/api/v1/em/geometry/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(
          buildGeometryPayload(filterKind === 'coaxial_cavity' ? smData?.final_design : undefined, fmt),
        ),
      })
      const env = await res.json()
      if (!res.ok || !env.ok) throw new Error(extractApiError(env, `导出 .${fmt} 失败`))
      const filename = String(env.data?.filename || `${filterKind}.${fmt}`)
      const content = typeof env.data?.content === 'string' ? env.data.content : ''
      if (!content.trim()) throw new Error(`导出的 .${fmt} 文件内容为空`)
      downloadTextBlob(filename, content, 'text/plain;charset=utf-8')
      notify('success', `已导出 ${filename}`)
    } catch (e) {
      const msg = e instanceof Error ? e.message : `导出 .${fmt} 失败`
      setErr(msg)
      notify('error', `导出 .${fmt} 失败`, msg)
    } finally {
      cadExportBusyRef.current = false
    }
  }

  const exportMachiningBom = async (fmt: 'markdown' | 'csv' = 'markdown') => {
    const isLpfKind = isPlanarLpfKind(filterKind)
    if ((!refMatrix && !isLpfKind) || bomExportBusyRef.current) return
    bomExportBusyRef.current = true
    setErr(null)
    try {
      const res = await fetch('/api/v1/em/geometry/bom', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(
          buildGeometryPayload(filterKind === 'coaxial_cavity' ? smData?.final_design : undefined, 'step'),
        ),
      })
      const env = await res.json()
      if (!res.ok || !env.ok) throw new Error(extractApiError(env, '导出 CNC 加工 BOM 清单失败'))
      const content = typeof (fmt === 'csv' ? env.data?.csv : env.data?.markdown) === 'string'
        ? ((fmt === 'csv' ? env.data.csv : env.data.markdown) as string)
        : ''
      if (!content.trim()) throw new Error('导出的 CNC 加工 BOM 清单内容为空')
      const ext = fmt === 'csv' ? 'csv' : 'md'
      const order = isLpfKind ? spec.order : (refMatrix ? refMatrix.length - 2 : spec.order)
      const suffix =
        filterKind === 'coaxial_cavity'
          ? 'CNC_BOM'
          : filterKind === 'waveguide_iris'
            ? 'WG_CNC_BOM'
            : `${filterKind}_PCB_BOM`
      const filename = `RF_Filter_N${order}_${suffix}.${ext}`
      downloadTextBlob(
        filename,
        content,
        fmt === 'csv' ? 'text/csv;charset=utf-8' : 'text/markdown;charset=utf-8',
      )
      notify('success', `已导出 ${filename}`)
    } catch (e) {
      const msg = e instanceof Error ? e.message : '导出 CNC 加工 BOM 清单失败'
      setErr(msg)
      notify('error', '导出 CNC 加工 BOM 清单失败', msg)
    } finally {
      bomExportBusyRef.current = false
    }
  }

  const generateSolverScript = async (solver: 'pyaedt' | 'openems' | 'palace') => {
    setErr(null)
    setScriptCopied(false)
    try {
      const isLpfKind = isPlanarLpfKind(filterKind)
      const order = isLpfKind ? spec.order : (refMatrix ? refMatrix.length - 2 : spec.order)
      const { centerFreqMhz: effFreqMhz, bandwidthMhz: effBwMhz } = resolveEffectivePlanarFreqs(
        spec,
        filterKind,
      )
      let designObj: Record<string, unknown>
      if (filterKind !== 'coaxial_cavity') {
        designObj = buildGeometryPayload(undefined, 'step')
      } else {
        const geomPayload = buildGeometryPayload(smData?.final_design, 'step')
        designObj = {
          ...geomPayload,
          resonator_lengths_mm: geomPayload.rod_lengths_mm,
          coupling_dims_mm: geomPayload.iris_widths_mm,
          port_dims_mm: geomPayload.tap_heights_mm,
        }
      }
      const res = await fetch('/api/v1/em/scripts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          solver,
          filter_kind: filterKind,
          center_freq_mhz: effFreqMhz,
          bandwidth_mhz: effBwMhz,
          design: designObj,
        }),
      })
      const env = await res.json()
      if (!res.ok || !env.ok) throw new Error(extractApiError(env, '脚本生成失败'))
      let generatedName = ''
      let generatedBody = ''
      if (solver === 'pyaedt') {
        generatedName = `hfss_${filterKind}_order${order}.py`
        generatedBody = env.data.script as string
        setScriptTitle('pyAEDT 1.x (Ansys HFSS) 自动化脚本 — 建议下载后用 %run 运行')
        setScriptFilename(generatedName)
        setScriptText(generatedBody)
      } else {
        const art = env.data.artifacts as Record<string, string>
        generatedName =
          solver === 'palace'
            ? `${filterKind}_order${order}_palace.txt`
            : `${filterKind}_order${order}_openems.py`
        generatedBody = `=== Gmsh (.geo) ===\n${art.gmsh_geo}\n\n=== ${solver.toUpperCase()} ===\n${
          solver === 'palace' ? art.palace_json : art.openems_py
        }`
        setScriptTitle(solver === 'palace' ? 'AWS Palace + Gmsh 配置文件' : 'openEMS FDTD + Gmsh 脚本')
        setScriptFilename(generatedName)
        setScriptText(generatedBody)
      }
      if (generatedBody) {
        downloadTextBlob(generatedName, generatedBody, 'text/plain;charset=utf-8')
        notify(
          'success',
          `已导出 ${generatedName}`,
          filterKind === 'coaxial_cavity'
            ? `已触发 ${solver.toUpperCase()} 脚本下载并同步生成预览`
            : undefined,
        )
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : '脚本生成失败')
    }
  }

  const downloadScriptFile = () => {
    if (!scriptText) return
    downloadTextBlob(scriptFilename, scriptText, 'text/plain;charset=utf-8')
  }

  const copyScriptText = async () => {
    if (!scriptText) return
    try {
      await navigator.clipboard.writeText(scriptText)
      setScriptCopied(true)
      window.setTimeout(() => setScriptCopied(false), 1800)
    } catch {
      // Ignore clipboard failures in restricted webviews
    }
  }

  const launchLocalHfss = async (overrideRunSim?: boolean) => {
    const isLpfKind =
      filterKind === 'microstrip_stepped_lpf' ||
      filterKind === 'microstrip_radial_stub' ||
      filterKind === 'microstrip_spiral_lc'
    if (!refMatrix && !isLpfKind) {
      setErr('请先在阶段 ① 综合生成耦合矩阵')
      return
    }
    setHfssLaunching(true)
    setErr(null)
    try {
      const geomPayload = buildGeometryPayload(
        filterKind === 'coaxial_cavity' ? smData?.final_design : undefined,
        'step',
      )
      const res = await fetch('/api/v1/em/hfss/launch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...geomPayload,
          study_type: 'driven_modal',
          run_simulation: overrideRunSim ?? hfssRunSim,
          non_graphical: false,
          half_symmetry: effectiveHalfSymmetry,
          aedt_version:
            selectedHfssVer !== 'auto' && selectedHfssVer !== 'custom' ? selectedHfssVer : null,
          aedt_exe_path:
            selectedHfssVer === 'custom' && customHfssExe.trim() ? customHfssExe.trim() : null,
        }),
      })
      const env = await res.json()
      if (!res.ok || !env.ok) {
        throw new Error(extractApiError(env, '拉起本机 HFSS 失败'))
      }
      setHfssJob({ ...(env.data as HfssJobState), originSig: currentSpecSig })
      clearStageStale('hfss')
    } catch (e) {
      setErr(e instanceof Error ? e.message : '拉起本机 HFSS 失败')
    } finally {
      setHfssLaunching(false)
    }
  }

  const syncHfssVariables = async (runSimOverride?: boolean) => {
    if (!refMatrix) {
      setErr('请先在阶段 ① 综合生成耦合矩阵')
      return
    }
    setHfssLaunching(true)
    setErr(null)
    try {
      const geomPayload = buildGeometryPayload(
        filterKind === 'coaxial_cavity' ? smData?.final_design : undefined,
        'step',
      )
      const isHalfTarget =
        Boolean(hfssJob?.odd_design_name) ||
        (Boolean(hfssJob?.half_symmetry) && hfssJob?.symmetry_mode === 'even_odd')
      const vars = buildHfssComVariables({
        geomPayload,
        cavityConfig,
        isOpenChannel,
        effectivePostSpacings,
        isHalfTarget,
      })
      const res = await fetch('/api/v1/em/hfss/update-variables', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          variables: vars,
          design_name: hfssJob?.design_name ?? null,
          odd_design_name: hfssJob?.odd_design_name ?? null,
          run_simulation: runSimOverride ?? hfssRunSim,
          aedt_version:
            selectedHfssVer !== 'auto' && selectedHfssVer !== 'custom' ? selectedHfssVer : null,
          aedt_exe_path:
            selectedHfssVer === 'custom' && customHfssExe.trim() ? customHfssExe.trim() : null,
        }),
      })
      const env = await res.json()
      if (!res.ok || !env.ok) {
        throw new Error(extractApiError(env, '同步更新 HFSS 变量失败'))
      }
      setHfssJob({ ...(env.data as HfssJobState), originSig: currentSpecSig })
      clearStageStale('hfss')
      if (liveTuneState && liveTuneState.screwDepths.length > 0) {
        recordTuningRound({
          label: runSimOverride ? 'HFSS 同步求解' : 'HFSS 同步变量',
          source: 'hfss',
          screwDepths: [...liveTuneState.screwDepths],
          rodLengths: [...liveTuneState.rodLengths],
          irisWidths: [...liveTuneState.irisWidths],
          irisScrewDepths: [...liveTuneState.irisScrewDepths],
          irisThicknesses: [...liveTuneState.irisThicknesses],
          tapHeights: [liveTuneState.tapHeights[0], liveTuneState.tapHeights[1]],
          crossPens: { ...liveTuneState.crossPens },
        })
      }
      notify(
        'success',
        runSimOverride ? '已同步变量并启动 HFSS 仿真' : '已原地同步变量至当前 HFSS 窗口',
        env.data?.message,
      )
    } catch (e) {
      const msg = e instanceof Error ? e.message : '同步更新 HFSS 变量失败'
      setErr(msg)
      notify('error', '同步 HFSS 变量失败', msg)
    } finally {
      setHfssLaunching(false)
    }
  }

  const startHfssAutoAsm = async (overrides?: {
    mode?: 'design_screwless' | 'screw_tune'
    maxIters?: number
  }) => {
    if (!refMatrix) {
      setErr('请先在阶段 ① 综合生成耦合矩阵')
      return
    }
    const effMode = overrides?.mode ?? autoAsmMode
    const effMaxIters = overrides?.maxIters ?? autoAsmMaxIters
    if (overrides?.mode && overrides.mode !== autoAsmMode) {
      setAutoAsmMode(overrides.mode)
    }
    if (overrides?.maxIters != null && overrides.maxIters !== autoAsmMaxIters) {
      setAutoAsmMaxIters(overrides.maxIters)
    }
    setAutoAsmBusy(true)
    setAutoAsmStopping(false)
    setErr(null)
    const launchSig = currentSpecSig
    try {
      const geomPayload = buildGeometryPayload(
        filterKind === 'coaxial_cavity' ? smData?.final_design : undefined,
        'step',
      )
      const res = await fetch('/api/v1/em/hfss/auto-asm/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...geomPayload,
          study_type: 'driven_modal',
          run_simulation: true,
          non_graphical: true,
          half_symmetry: effectiveHalfSymmetry,
          aedt_version:
            selectedHfssVer !== 'auto' && selectedHfssVer !== 'custom' ? selectedHfssVer : null,
          aedt_exe_path:
            selectedHfssVer === 'custom' && customHfssExe.trim() ? customHfssExe.trim() : null,
          topology: goldenResult?.topology ?? spec.topology,
          mode: effMode,
          target_rl_db: autoAsmTargetRl,
          max_iterations: effMaxIters,
          nominal_iris_screw_depth_mm: autoAsmNominalIrisScrew,
          coarse_to_fine: autoAsmCoarseToFine,
          verify_full_model: autoAsmVerifyFull,
          fixed_screw_depth_mm: autoAsmFixedScrew,
          show_hfss_gui: autoAsmShowGui,
        }),
      })
      const env = await res.json()
      if (!res.ok || !env.ok) {
        throw new Error(extractApiError(env, '启动 Auto-ASM 失败'))
      }
      setAutoAsmJob({
        ...(env.data as AutoAsmJobStatus),
        originSig: launchSig,
        stopping: false,
      })
      clearStageStale('hfss')
      notify(
        'info',
        autoAsmShowGui
          ? '已启动前台可视 HFSS Auto-ASM 闭环优化'
          : '已启动后台隔离 HFSS Auto-ASM 闭环优化',
        effMode === 'design_screwless'
          ? autoAsmNominalIrisScrew > 0.05
            ? `模式：结构设计（预留 ${autoAsmNominalIrisScrew.toFixed(2)} mm 耦合螺钉双向余量）`
            : '模式：纯结构无螺钉耦合设计（不触碰前台 AEDT 工程）'
          : '模式：实物螺钉联合精修（频率螺钉 + 逐窗耦合螺钉）',
      )
    } catch (e) {
      const msg = e instanceof Error ? e.message : '启动 Auto-ASM 失败'
      setErr(msg)
      notify('error', '启动 Auto-ASM 失败', msg)
    } finally {
      setAutoAsmBusy(false)
    }
  }

  const stopHfssAutoAsm = async () => {
    if (!autoAsmJob?.job_id || autoAsmStopping || autoAsmJob.stopping) return
    const targetJobId = autoAsmJob.job_id
    setAutoAsmStopping(true)
    setAutoAsmJob((prev) =>
      prev && prev.job_id === targetJobId ? { ...prev, stopping: true } : prev,
    )
    try {
      const res = await fetch(
        `/api/v1/em/hfss/auto-asm/${encodeURIComponent(targetJobId)}/stop`,
        { method: 'POST' },
      )
      if (res.status === 404) {
        setAutoAsmStopping(false)
        setAutoAsmJob((prev) =>
          prev && prev.job_id === targetJobId
            ? {
                ...prev,
                stage: 'failed',
                state: 'failed',
                status: 'failed',
                stopping: false,
                message: '后端任务已丢失或服务已重启 (HTTP 404)，可点击重置',
              }
            : prev,
        )
        notify('warning', '后端任务已丢失 (HTTP 404)', '请点击重置按钮清理当前任务状态')
        return
      }
      const raw = await res.text()
      const env = raw
        ? (JSON.parse(raw) as { ok?: boolean; data?: Partial<AutoAsmJobStatus>; detail?: unknown; error?: string })
        : null
      if (!res.ok || !env?.ok) {
        throw new Error(extractApiError(env, `停止 Auto-ASM 失败 (HTTP ${res.status})`))
      }
      if (env.data) {
        const nextState = String(
          env.data.stage ?? env.data.state ?? env.data.status ?? '',
        ).toLowerCase()
        const isDone = [
          'completed',
          'converged',
          'stopped',
          'cancelled',
          'failed',
          'error',
        ].includes(nextState)
        if (isDone) {
          setAutoAsmStopping(false)
        }
        setAutoAsmJob((prev) =>
          prev && prev.job_id === targetJobId
            ? {
                ...prev,
                ...env.data,
                originSig: prev.originSig,
                stopping: isDone ? false : true,
              }
            : prev,
        )
      }
      notify('warning', '已发送 Auto-ASM 停止指令', '后台完成当前扫频后将自动回写历史最优解 x_best')
    } catch (e) {
      setAutoAsmStopping(false)
      setAutoAsmJob((prev) =>
        prev && prev.job_id === targetJobId ? { ...prev, stopping: false } : prev,
      )
      notify('error', '停止 Auto-ASM 失败', e instanceof Error ? e.message : undefined)
    }
  }

  const resumeHfssAutoAsm = async (overrides?: {
    mode?: 'design_screwless' | 'screw_tune'
    maxIters?: number
  }) => {
    if (!autoAsmJob?.job_id) return
    if (autoAsmJob.originSig && autoAsmJob.originSig !== currentSpecSig) {
      const msg = '当前滤波器规格已变更，历史 Auto-ASM 快照不可断点续跑；请针对当前规格重新启动全波闭环。'
      setErr(msg)
      notify('warning', '历史快照不可续跑', msg)
      return
    }
    const effMode = overrides?.mode ?? autoAsmMode
    const effMaxIters = overrides?.maxIters ?? autoAsmMaxIters
    if (overrides?.mode && overrides.mode !== autoAsmMode) {
      setAutoAsmMode(overrides.mode)
    }
    if (overrides?.maxIters != null && overrides.maxIters !== autoAsmMaxIters) {
      setAutoAsmMaxIters(overrides.maxIters)
    }
    setAutoAsmBusy(true)
    setAutoAsmStopping(false)
    setErr(null)
    const launchSig = currentSpecSig
    try {
      const res = await fetch(
        `/api/v1/em/hfss/auto-asm/${encodeURIComponent(autoAsmJob.job_id)}/resume`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            max_iterations: effMaxIters,
            mode: effMode,
            target_rl_db: autoAsmTargetRl,
          }),
        },
      )
      const env = await res.json()
      if (!res.ok || !env.ok) {
        throw new Error(extractApiError(env, 'Auto-ASM 断点续跑失败'))
      }
      setAutoAsmJob({
        ...(env.data as AutoAsmJobStatus),
        originSig: launchSig,
        stopping: false,
      })
      clearStageStale('hfss')
      notify('success', `已从 ${autoAsmJob.job_id} 最优尺寸热启动断点续跑 (${env.data.job_id})`)
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Auto-ASM 断点续跑失败')
    } finally {
      setAutoAsmBusy(false)
    }
  }

  const exportAutoAsmReport = async (fmt: 'html' | 'md') => {
    if (!autoAsmJob?.job_id) {
      notify('warning', '暂无可导出的 Auto-ASM 验收报告', '请先在 ③ HFSS 全波运行一次 Auto-ASM 闭环优化')
      return
    }
    if (autoAsmJob.originSig && autoAsmJob.originSig !== currentSpecSig) {
      const msg = '当前滤波器规格已变更，该 Auto-ASM 报告属于历史快照，不可用于当前规格签核。'
      setErr(msg)
      notify('warning', '历史快照不可签核导出', msg)
      return
    }
    setErr(null)
    try {
      const res = await fetch(
        `/api/v1/em/hfss/auto-asm/${encodeURIComponent(autoAsmJob.job_id)}/report`,
      )
      const env = await res.json()
      if (!res.ok || !env.ok) {
        throw new Error(extractApiError(env, '导出 Auto-ASM 验收报告失败'))
      }
      const content = (fmt === 'html' ? env.data.html : env.data.markdown) as string
      const filename = (fmt === 'html' ? env.data.filename_html : env.data.filename_md) as string
      const mime = fmt === 'html' ? 'text/html;charset=utf-8' : 'text/markdown;charset=utf-8'
      downloadTextBlob(content, filename, mime)
    } catch (e) {
      setErr(e instanceof Error ? e.message : '导出 Auto-ASM 验收报告失败')
    }
  }

  const runCncToleranceCheck = async () => {
    if (!refMatrix) return
    setCncTolBusy(true)
    setErr(null)
    try {
      const order = refMatrix.length - 2
      const currentSpecSig = computeCoaxSpecSig(spec, cavityConfig)
      const validAutoAsm = autoAsmJob?.originSig === currentSpecSig
      const bd = validAutoAsm ? (autoAsmJob?.best_design as Record<string, unknown> | undefined) : undefined
      const smDesign = smData?.final_design as Record<string, unknown> | undefined
      const bdRods = Array.isArray(bd?.rod_lengths_mm) ? (bd.rod_lengths_mm as number[]) : null
      const bdScrews = Array.isArray(bd?.screw_depths_mm) ? (bd.screw_depths_mm as number[]) : null
      const bdIris = Array.isArray(bd?.iris_widths_mm) ? (bd.iris_widths_mm as number[]) : null
      const bdSpacings = Array.isArray(bd?.post_spacings_mm) ? (bd.post_spacings_mm as number[]) : null
      const smRods = Array.isArray(smDesign?.resonator_lengths_mm)
        ? (smDesign.resonator_lengths_mm as number[])
        : null
      const smIrises = Array.isArray(smDesign?.coupling_dims_mm)
        ? (smDesign.coupling_dims_mm as number[])
        : null
      const cavH =
        typeof smDesign?.cavity_height_mm === 'number' && Number.isFinite(smDesign.cavity_height_mm)
          ? smDesign.cavity_height_mm
          : cavityConfig.cavityHeightMm
      const rodLens =
        bdRods && bdRods.length === order
          ? bdRods
          : liveTuneState && liveTuneState.rodLengths.length === order
            ? liveTuneState.rodLengths
            : smRods && smRods.length === order
              ? smRods
              : Array.from({ length: order }, () => cavityConfig.rodLengthMm)
      const scDepths =
        bdScrews && bdScrews.length === order
          ? bdScrews
          : liveTuneState && liveTuneState.screwDepths.length === order
            ? liveTuneState.screwDepths
            : Array.from({ length: order }, () => cavityConfig.tuningScrewDepthMm)
      const irisWs =
        bdIris && bdIris.length === order - 1
          ? bdIris
          : liveTuneState && liveTuneState.irisWidths.length === order - 1
            ? liveTuneState.irisWidths
            : smIrises && smIrises.length === order - 1
              ? smIrises
              : effectiveIrisWidths
      const scalarSpecQu =
        typeof spec.unloaded_q === 'number' && Number.isFinite(spec.unloaded_q)
          ? spec.unloaded_q
          : Array.isArray(spec.unloaded_q) && spec.unloaded_q.length > 0
            ? (() => {
                const pos = spec.unloaded_q.filter((q) => typeof q === 'number' && Number.isFinite(q) && q > 0)
                return pos.length > 0 ? pos.length / pos.reduce((acc, q) => acc + 1 / q, 0) : null
              })()
            : null
      const res = await fetch('/api/v1/analyze/cnc-tolerance', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          matrix: refMatrix,
          topology: goldenResult?.topology ?? spec.topology,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          rod_lengths_mm: rodLens,
          rod_diameter_mm: cavityConfig.rodDiameterMm,
          cavity_height_mm: cavH,
          tuning_screw_diameters_mm: effectiveTuningScrewDiameters,
          tuning_screw_depths_mm: scDepths,
          iris_widths_mm: isOpenChannel
            ? bdSpacings && bdSpacings.length === order - 1
              ? bdSpacings
              : liveTuneState?.postSpacings ?? effectivePostSpacings
            : irisWs,
          channel_mode: isOpenChannel ? 'open_channel' : 'iris_septum',
          cavity_width_mm: cavityConfig.cavityWidthMm,
          ...serializeTopDielectricPayload(cavityConfig),
          rod_tol_mm: cavityConfig.cavityWidthMm < 5 ? 0.005 : 0.02,
          iris_tol_mm: cavityConfig.cavityWidthMm < 5 ? 0.005 : 0.02,
          target_rl_db: Math.max(12, spec.return_loss_db - 2),
          num_samples: 300,
          unloaded_q: unitSim?.unloaded_q ?? scalarSpecQu ?? 4000,
        }),
      })
      const env = await res.json()
      if (!res.ok || !env.ok) {
        throw new Error(extractApiError(env, 'CNC 公差良率校核失败'))
      }
      setCncTolResult(env.data)
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'CNC 公差良率校核失败')
    } finally {
      setCncTolBusy(false)
    }
  }

  const applyAutoAsmBestTo3DAndTimeline = () => {
    if (!autoAsmJob) return
    if (autoAsmJob.originSig && autoAsmJob.originSig !== currentSpecSig) {
      notify(
        'warning',
        '历史快照不可回写',
        '当前滤波器规格已变更，请重新针对当前规格运行 Auto-ASM 后再回写 3D 与时间轴。',
      )
      return
    }
    const hist = autoAsmJob.history ?? autoAsmJob.iterations ?? []
    let bestHistItem: AutoAsmIterRecord | null = null
    let bestHistRl = -Infinity
    for (const h of hist) {
      const rl = Number(h.passband_rl_db ?? h.pb_rl_db ?? h.rl_db ?? NaN)
      if (Number.isFinite(rl) && rl > bestHistRl) {
        bestHistRl = rl
        bestHistItem = h
      }
    }
    const d = (autoAsmJob.best_design ??
      autoAsmJob.final_design ??
      bestHistItem?.design ??
      autoAsmJob.current_design ??
      null) as Record<string, unknown> | null
    if (!d) {
      notify('warning', '当前 Auto-ASM 作业暂无可应用的尺寸快照')
      return
    }
    const nOrder = refMatrix ? refMatrix.length - 2 : spec.order
    const asNumArr = (v: unknown, expectedLen?: number): number[] | null => {
      if (!Array.isArray(v) || !v.every((x) => typeof x === 'number' && Number.isFinite(x))) {
        return null
      }
      if (expectedLen !== undefined && v.length !== expectedLen) return null
      return (v as number[]).map((x) => Number(x.toFixed(4)))
    }

    const nextRods =
      asNumArr(d.rod_lengths_mm, nOrder) ??
      asNumArr(d.resonator_lengths_mm, nOrder) ??
      (liveTuneState ? [...liveTuneState.rodLengths] : null)
    const nextScrews =
      asNumArr(d.tuning_screw_depths_mm, nOrder) ??
      asNumArr(d.screw_depths_mm, nOrder) ??
      (liveTuneState
        ? [...liveTuneState.screwDepths]
        : Array.from({ length: nOrder }, () => Math.max(0.2, autoAsmFixedScrew)))
    const nextIrisW =
      (isOpenChannel || d.channel_mode === 'open_channel'
        ? asNumArr(d.post_spacings_mm, nOrder - 1)
        : null) ??
      asNumArr(d.iris_widths_mm, nOrder - 1) ??
      asNumArr(d.coupling_dims_mm, nOrder - 1) ??
      (liveTuneState
        ? [...(isOpenChannel ? liveTuneState.postSpacings : liveTuneState.irisWidths)]
        : null)
    const nextIrisScrews =
      asNumArr(d.iris_screw_depths_mm, nOrder - 1) ??
      (liveTuneState ? [...liveTuneState.irisScrewDepths] : null)
    const rawTap = asNumArr(d.tap_heights_mm, 2) ?? asNumArr(d.port_dims_mm, 2)
    const nextTap: [number, number] | null = rawTap
      ? [rawTap[0], rawTap[1]]
      : liveTuneState
        ? [liveTuneState.tapHeights[0], liveTuneState.tapHeights[1]]
        : null

    let nextCrossPens: Record<string, number> | null = liveTuneState
      ? { ...liveTuneState.crossPens }
      : null
    if (Array.isArray(d.cross_probe_pens_mm)) {
      const penMap: Record<string, number> = { ...(nextCrossPens ?? {}) }
      for (const item of d.cross_probe_pens_mm) {
        if (Array.isArray(item) && item.length === 3) {
          const ci = Number(item[0])
          const cj = Number(item[1])
          const pv = Number(item[2])
          if (Number.isFinite(ci) && Number.isFinite(cj) && Number.isFinite(pv)) {
            const oneBased = ci >= 1 && cj >= 1 && Math.max(ci, cj) === nOrder
            const a = oneBased ? ci : ci + 1
            const b = oneBased ? cj : cj + 1
            penMap[`${Math.min(a, b)}-${Math.max(a, b)}`] = Number(pv.toFixed(3))
          }
        }
      }
      if (Object.keys(penMap).length > 0) nextCrossPens = penMap
    } else if (
      d.cross_probe_pens_mm &&
      typeof d.cross_probe_pens_mm === 'object' &&
      !Array.isArray(d.cross_probe_pens_mm)
    ) {
      const penMap: Record<string, number> = { ...(nextCrossPens ?? {}) }
      for (const [k, rawV] of Object.entries(d.cross_probe_pens_mm as Record<string, unknown>)) {
        const pv = Number(rawV)
        if (Number.isFinite(pv) && pv > 0) {
          penMap[k] = Number(pv.toFixed(3))
        }
      }
      if (Object.keys(penMap).length > 0) nextCrossPens = penMap
    }

    let nextCrossWidths: Record<string, number> | null =
      Object.keys(cavityConfig.irisWidthsByPair).length > 0
        ? { ...cavityConfig.irisWidthsByPair }
        : null
    if (
      d.cross_widths_mm &&
      typeof d.cross_widths_mm === 'object' &&
      !Array.isArray(d.cross_widths_mm)
    ) {
      const cwMap: Record<string, number> = { ...(nextCrossWidths ?? {}) }
      for (const [k, rawV] of Object.entries(d.cross_widths_mm as Record<string, unknown>)) {
        const cw = Number(rawV)
        if (Number.isFinite(cw) && cw > 0) {
          cwMap[k] = Number(cw.toFixed(3))
        }
      }
      if (Object.keys(cwMap).length > 0) {
        nextCrossWidths = cwMap
        setCavityConfig({ irisWidthsByPair: cwMap }, { preserveEmState: true })
      }
    }

    if (useFilterStore.getState().tuningTimeline.length === 0 && liveTuneState) {
      recordTuningRound({
        label: '初始基准',
        source: 'manual',
        screwDepths: [...liveTuneState.screwDepths],
        rodLengths: [...liveTuneState.rodLengths],
        irisWidths: [...liveTuneState.irisWidths],
        irisScrewDepths: [...liveTuneState.irisScrewDepths],
        irisThicknesses: [...liveTuneState.irisThicknesses],
        tapHeights: [liveTuneState.tapHeights[0], liveTuneState.tapHeights[1]],
        crossPens: { ...liveTuneState.crossPens },
        crossWidths: { ...cavityConfig.irisWidthsByPair },
        pinned: true,
      })
    }

    setEmLiveTuneOverrides({
      perScrewDepths: nextScrews,
      perRodLengths: nextRods,
      perIrisWidths: nextIrisW,
      perIrisScrewDepths: nextIrisScrews,
      overrideTapHeights: nextTap,
      perCrossPens: nextCrossPens,
      perCrossWidths: nextCrossWidths,
    })

    const bestRl = Number(
      autoAsmJob.best_rl_db ?? autoAsmJob.final_rl_db ?? (Number.isFinite(bestHistRl) ? bestHistRl : NaN),
    )
    recordTuningRound({
      label: `Auto-ASM 最优`,
      source: 'hfss',
      screwDepths: nextScrews,
      rodLengths: nextRods,
      irisWidths: nextIrisW,
      irisScrewDepths: nextIrisScrews,
      irisThicknesses: liveTuneState ? [...liveTuneState.irisThicknesses] : null,
      tapHeights: nextTap,
      crossPens: nextCrossPens,
      crossWidths: nextCrossWidths,
      rlDb: Number.isFinite(bestRl) ? bestRl : null,
      converged: Boolean(autoAsmJob.converged),
      pinned: true,
    })
    pendingRollbackRefreshRef.current = true
    notify(
      'success',
      '已将 Auto-ASM 最优尺寸应用到 3D 装配与调谐时间轴',
      Number.isFinite(bestRl) ? `最优通带回波 RL = ${bestRl.toFixed(2)} dB` : undefined,
    )
  }

  const cancelLocalHfssJob = async () => {
    if (!hfssJob?.job_id || hfssCancelling) return
    const targetId = hfssJob.job_id
    setHfssCancelling(true)
    setErr(null)
    try {
      const res = await fetch(`/api/v1/em/hfss/jobs/${encodeURIComponent(targetId)}/cancel`, {
        method: 'POST',
      })
      const raw = await res.text()
      let env: { ok?: boolean; data?: Partial<HfssJobState>; detail?: unknown } | null = null
      try {
        env = raw ? (JSON.parse(raw) as { ok?: boolean; data?: Partial<HfssJobState>; detail?: unknown }) : null
      } catch {
        env = null
      }
      setHfssJob((prev) =>
        prev?.job_id === targetId
          ? {
              ...prev,
              ...(env?.data ?? {}),
              stage: String(env?.data?.stage ?? 'cancelled'),
              message: String(env?.data?.message ?? '已发送取消指令中止本机 HFSS 任务'),
              originSig: prev.originSig,
            }
          : prev,
      )
      notify('warning', '已中止本机 HFSS 作业', `任务 ${targetId}`)
    } catch (e) {
      setErr(e instanceof Error ? e.message : '取消本机 HFSS 任务失败')
    } finally {
      setHfssCancelling(false)
    }
  }

  const sendAutoAsmS2pToCme = async () => {
    if (!autoAsmJob?.job_id || autoAsmS2pBusy) return
    if (autoAsmJob.originSig && autoAsmJob.originSig !== currentSpecSig) {
      const msg = '当前规格已变更，历史 Auto-ASM 产出的 .s2p 不可直接送入当前规格 CME 诊断。'
      setErr(msg)
      notify('warning', '历史快照不可送入 CME', msg)
      return
    }
    setAutoAsmS2pBusy(true)
    setErr(null)
    try {
      const res = await fetch(`/api/v1/em/hfss/auto-asm/${encodeURIComponent(autoAsmJob.job_id)}/s2p`)
      const env = await res.json()
      if (!res.ok || !env?.ok || typeof env.data?.s2p_text !== 'string' || !env.data.s2p_text.trim()) {
        throw new Error(extractApiError(env, '读取 Auto-ASM 最优 .s2p 失败'))
      }
      const fname = String(env.data.filename || 'final_hfss.s2p')
      useFilterStore.getState().setCmeState({
        s2pText: String(env.data.s2p_text),
        sourceLabel: `HFSS Auto-ASM (${autoAsmJob.job_id} · ${fname})`,
        result: null,
      })
      useFilterStore.getState().setActiveTab('cme')
      notify('success', '已将 Auto-ASM 最优 S2P 送入 Stage ④ CME', `${autoAsmJob.job_id} (${fname})`)
    } catch (e) {
      const msg = e instanceof Error ? e.message : '读取 Auto-ASM 最优 .s2p 失败'
      setErr(msg)
      notify('error', '读取 Auto-ASM S2P 失败', msg)
    } finally {
      setAutoAsmS2pBusy(false)
    }
  }

  const writebackAutoAsmToWorkspace = async () => {
    if (!autoAsmJob?.job_id || autoAsmWritebackBusy) return
    if (autoAsmJob.originSig && autoAsmJob.originSig !== currentSpecSig) {
      const msg = '当前规格已变更，历史 Auto-ASM 快照不可归档回写到当前工作区。'
      setErr(msg)
      notify('warning', '历史快照不可归档', msg)
      return
    }
    const storeState = useFilterStore.getState()
    const targetProjectId =
      storeState.currentProjectId ||
      `coax_N${spec.order}_${Math.round(spec.center_freq_mhz)}MHz`.replace(/[^a-zA-Z0-9_-]/g, '_')
    setAutoAsmWritebackBusy(true)
    setErr(null)
    try {
      const res = await fetch(
        `/api/v1/em/hfss/auto-asm/${encodeURIComponent(autoAsmJob.job_id)}/writeback`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            project_id: targetProjectId,
            center_freq_mhz: spec.center_freq_mhz,
            bandwidth_mhz: spec.bandwidth_mhz,
            matrix: refMatrix,
            topology: goldenResult?.topology ?? spec.topology,
          }),
        },
      )
      const env = await res.json()
      if (!res.ok || !env?.ok || !env.data) {
        throw new Error(extractApiError(env, 'Auto-ASM 工程归档回写失败'))
      }
      const writtenCount = Array.isArray(env.data.written_artifacts)
        ? env.data.written_artifacts.length
        : 0
      void storeState.fetchManagedProjects()
      notify(
        'success',
        `已归档 Auto-ASM 交付版本至 projects/${String(env.data.project_id ?? targetProjectId)}`,
        `版本 ${String(env.data.revision_tag ?? 'latest')} · 共写入 ${writtenCount} 份工程文件`,
      )
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Auto-ASM 工程归档回写失败'
      setErr(msg)
      notify('error', 'Auto-ASM 工程归档回写失败', msg)
    } finally {
      setAutoAsmWritebackBusy(false)
    }
  }

  return {
    scriptText,
    setScriptText,
    scriptTitle,
    scriptFilename,
    scriptCopied,
    hfssInstalls,
    selectedHfssVer,
    setSelectedHfssVer,
    customHfssExe,
    setCustomHfssExe,
    hfssRunSim,
    setHfssRunSim,
    hfssLaunching,
    hfssJob,
    setHfssJob,
    hfssScanning,
    autoAsmMode,
    setAutoAsmMode,
    autoAsmTargetRl,
    setAutoAsmTargetRl,
    autoAsmMaxIters,
    setAutoAsmMaxIters,
    autoAsmNominalIrisScrew,
    setAutoAsmNominalIrisScrew,
    autoAsmCoarseToFine,
    setAutoAsmCoarseToFine,
    autoAsmVerifyFull,
    setAutoAsmVerifyFull,
    autoAsmShowGui,
    setAutoAsmShowGui,
    autoAsmFixedScrew,
    setAutoAsmFixedScrew,
    autoAsmBusy,
    autoAsmStopping,
    autoAsmJob,
    setAutoAsmJob,
    hfssCancelling,
    autoAsmS2pBusy,
    autoAsmWritebackBusy,
    currentSpecSig,
    cncTolBusy,
    refreshHfssInstallations,
    exportCad,
    exportMachiningBom,
    generateSolverScript,
    downloadScriptFile,
    copyScriptText,
    launchLocalHfss,
    cancelLocalHfssJob,
    syncHfssVariables,
    startHfssAutoAsm,
    stopHfssAutoAsm,
    resumeHfssAutoAsm,
    sendAutoAsmS2pToCme,
    writebackAutoAsmToWorkspace,
    exportAutoAsmReport,
    runCncToleranceCheck,
    applyAutoAsmBestTo3DAndTimeline,
  }
}
