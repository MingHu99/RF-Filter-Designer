import { useCallback, useEffect, useRef, useState } from 'react'
import { postJsonEnvelope } from '../../lib/apiClient'
import { useFilterStore } from '../../store/useFilterStore'
import type {
  CavityDesignConfig,
  EmLiveTuneOverrides,
  FilterWorkbenchState,
} from '../../store/filterStore/types'
import type {
  CouplingMatrixResult,
  FilterSpec,
  MonteCarloData,
  PowerHandlingData,
  SpecMaskRule,
  ThermalDriftData,
  TimeDomainData,
} from '../../types/filter'
import {
  buildCncTolerancePayload,
  computeReliabilityDesignSig,
  type CncToleranceData,
  type PowerHandlingRequestOpts,
} from './reliabilityHelpers'

export interface UseReliabilityAnalysisParams {
  activeMatrix: number[][] | null
  isMatrixlessLpf: boolean
  spec: FilterSpec
  numPoints: number
  spanFactor: number
  masks: SpecMaskRule[]
  loadRecentTasks: FilterWorkbenchState['loadRecentTasks']
  notify: FilterWorkbenchState['notify']
  liveDesignSig: string
  isCoaxial: boolean
  cavityConfig: CavityDesignConfig
  emSmData: Record<string, unknown> | null
  emLiveTuneOverrides: EmLiveTuneOverrides
  goldenResult: CouplingMatrixResult | null
  specUnloadedQ: number | number[] | null
  clearStageStale: FilterWorkbenchState['clearStageStale']
}

export interface UseReliabilityAnalysisResult {
  analysisEpochRef: { current: number }
  cncTolBusy: boolean
  cncTolData: CncToleranceData | null
  clearCncToleranceData: () => void
  cancelActiveAnalysis: () => void
  runTimeDomainCancellable: (windowKind?: 'hann' | 'blackman' | 'rect') => Promise<void>
  runMonteCarloCancellable: (params: {
    num_samples: number
    freq_tol_mhz: number
    coupling_tol_pct: number
    seed: number
  }) => Promise<void>
  runPowerHandlingCancellable: (opts?: PowerHandlingRequestOpts) => Promise<void>
  runThermalDriftCancellable: (
    cteVal: number,
    deltaTVal: number,
    opts?: { material_id?: string | null; tcr_per_c?: number },
  ) => Promise<void>
  runPhysicalCncTolerance: () => Promise<CncToleranceData | null>
}

/**
 * Abortable reliability analysis runners (time-domain, Monte Carlo, power handling,
 * thermal drift and CNC ±0.02mm tolerance) shared by the reliability sub-modes.
 */
export function useReliabilityAnalysis(params: UseReliabilityAnalysisParams): UseReliabilityAnalysisResult {
  const {
    activeMatrix,
    isMatrixlessLpf,
    spec,
    numPoints,
    spanFactor,
    masks,
    loadRecentTasks,
    notify,
    liveDesignSig,
    isCoaxial,
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
    goldenResult,
    specUnloadedQ,
    clearStageStale,
  } = params

  const analysisAbortRef = useRef<AbortController | null>(null)
  const cncAbortRef = useRef<AbortController | null>(null)
  const analysisEpochRef = useRef(0)
  const cncEpochRef = useRef(0)
  const [cncTolBusy, setCncTolBusy] = useState(false)
  const [cncTolData, setCncTolData] = useState<CncToleranceData | null>(null)
  const prevDesignSigRef = useRef<string>(liveDesignSig)

  useEffect(() => {
    return () => {
      analysisEpochRef.current += 1
      cncEpochRef.current += 1
      analysisAbortRef.current?.abort()
      cncAbortRef.current?.abort()
    }
  }, [])

  // Abort & invalidate in-flight reliability requests whenever core filter spec or active matrix changes
  useEffect(() => {
    if (prevDesignSigRef.current === liveDesignSig) return
    prevDesignSigRef.current = liveDesignSig
    const hadLocalAnalysis = analysisAbortRef.current !== null
    analysisEpochRef.current += 1
    cncEpochRef.current += 1
    analysisAbortRef.current?.abort()
    analysisAbortRef.current = null
    cncAbortRef.current?.abort()
    cncAbortRef.current = null
    setCncTolBusy(false)
    setCncTolData(null)
    if (hadLocalAnalysis) {
      useFilterStore.setState({ isAnalyzing: false })
    }
  }, [liveDesignSig])

  const clearCncToleranceData = useCallback(() => {
    setCncTolData(null)
  }, [])

  const cancelActiveAnalysis = useCallback(() => {
    analysisEpochRef.current += 1
    cncEpochRef.current += 1
    analysisAbortRef.current?.abort()
    analysisAbortRef.current = null
    cncAbortRef.current?.abort()
    cncAbortRef.current = null
    setCncTolBusy(false)
    useFilterStore.setState({ isAnalyzing: false })
    notify('info', '已取消正在运行的可靠性分析')
  }, [notify])

  const runTimeDomainCancellable = useCallback(
    async (windowKind: 'hann' | 'blackman' | 'rect' = 'hann') => {
      if (!activeMatrix || isMatrixlessLpf) {
        if (!activeMatrix) notify('warning', '请先运行综合生成耦合矩阵后再计算时域响应')
        return
      }
      analysisAbortRef.current?.abort()
      const controller = new AbortController()
      analysisAbortRef.current = controller
      const reqEpoch = ++analysisEpochRef.current
      const startSig = computeReliabilityDesignSig(useFilterStore.getState())
      useFilterStore.setState({ isAnalyzing: true, error: null })
      try {
        const { data } = await postJsonEnvelope<TimeDomainData>(
          '/api/v1/analyze/time-domain',
          {
            matrix: activeMatrix,
            filter_type: spec.filter_type,
            center_freq_mhz: spec.center_freq_mhz,
            bandwidth_mhz: spec.bandwidth_mhz,
            num_points: numPoints,
            span_factor: spanFactor,
            unloaded_q: spec.unloaded_q,
            window: windowKind,
            zero_pad_factor: 4,
          },
          { signal: controller.signal, fallbackError: '时域仿真失败', timeoutMs: 45_000 },
        )
        if (!data) throw new Error('时域仿真失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        useFilterStore.setState((s) => {
          if (computeReliabilityDesignSig(s) !== startSig) return s
          return {
            timeDomain: data,
            isAnalyzing: false,
            staleStages: { ...s.staleStages, analysis: null },
            dismissedStaleStages: { ...s.dismissedStaleStages, analysis: false },
          }
        })
        void loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        if (
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '时域仿真失败'
        useFilterStore.setState({ isAnalyzing: false, error: msg })
        notify('error', '时域仿真失败', msg)
      } finally {
        if (analysisAbortRef.current === controller) {
          analysisAbortRef.current = null
        }
        if (reqEpoch === analysisEpochRef.current) {
          useFilterStore.setState({ isAnalyzing: false })
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      spec.filter_type,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      numPoints,
      spanFactor,
      loadRecentTasks,
      notify,
    ],
  )

  const runMonteCarloCancellable = useCallback(
    async (mcParams: { num_samples: number; freq_tol_mhz: number; coupling_tol_pct: number; seed: number }) => {
      if (!activeMatrix || isMatrixlessLpf) {
        if (!activeMatrix) notify('warning', '尚未生成耦合矩阵', '请先运行综合再执行蒙特卡洛良率分析')
        return
      }
      analysisAbortRef.current?.abort()
      const controller = new AbortController()
      analysisAbortRef.current = controller
      const reqEpoch = ++analysisEpochRef.current
      const startSig = computeReliabilityDesignSig(useFilterStore.getState())
      useFilterStore.setState({ isAnalyzing: true, error: null })
      try {
        const { data } = await postJsonEnvelope<MonteCarloData>(
          '/api/v1/analyze/monte-carlo',
          {
            matrix: activeMatrix,
            filter_type: spec.filter_type,
            center_freq_mhz: spec.center_freq_mhz,
            bandwidth_mhz: spec.bandwidth_mhz,
            num_points: 151,
            span_factor: spanFactor,
            unloaded_q: spec.unloaded_q,
            masks: masks.map(({ parameter, f_start_mhz, f_stop_mhz, limit_db, comparator }) => ({
              parameter,
              f_start_mhz,
              f_stop_mhz,
              limit_db,
              comparator,
            })),
            ...mcParams,
          },
          { signal: controller.signal, fallbackError: '蒙特卡洛分析失败', timeoutMs: 120_000 },
        )
        if (!data) throw new Error('蒙特卡洛分析失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        useFilterStore.setState((s) => {
          if (computeReliabilityDesignSig(s) !== startSig) return s
          return {
            monteCarlo: data,
            isAnalyzing: false,
            staleStages: { ...s.staleStages, analysis: null },
            dismissedStaleStages: { ...s.dismissedStaleStages, analysis: false },
          }
        })
        void loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        if (
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '蒙特卡洛分析失败'
        useFilterStore.setState({ isAnalyzing: false, error: msg })
        notify('error', '蒙特卡洛分析失败', msg)
      } finally {
        if (analysisAbortRef.current === controller) {
          analysisAbortRef.current = null
        }
        if (reqEpoch === analysisEpochRef.current) {
          useFilterStore.setState({ isAnalyzing: false })
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      spec.filter_type,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      spanFactor,
      masks,
      loadRecentTasks,
      notify,
    ],
  )

  const runPowerHandlingCancellable = useCallback(
    async (opts?: PowerHandlingRequestOpts) => {
      if (!activeMatrix || isMatrixlessLpf) {
        if (!activeMatrix) notify('warning', '尚未生成耦合矩阵', '请先运行综合再执行功率容量分析')
        return
      }
      analysisAbortRef.current?.abort()
      const controller = new AbortController()
      analysisAbortRef.current = controller
      const reqEpoch = ++analysisEpochRef.current
      const startSig = computeReliabilityDesignSig(useFilterStore.getState())
      useFilterStore.setState({ isAnalyzing: true, error: null })
      try {
        const payload: Record<string, unknown> = {
          matrix: activeMatrix,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          unloaded_q: spec.unloaded_q,
          num_points: 201,
          span_factor: 1.8,
        }
        if (
          typeof opts?.resonator_gap_mm === 'number' &&
          Number.isFinite(opts.resonator_gap_mm) &&
          opts.resonator_gap_mm > 0.05
        ) {
          payload.resonator_gap_mm = Math.min(100, opts.resonator_gap_mm)
        }
        if (
          typeof opts?.cavity_impedance_ohm === 'number' &&
          Number.isFinite(opts.cavity_impedance_ohm) &&
          opts.cavity_impedance_ohm >= 10.0
        ) {
          payload.cavity_impedance_ohm = Math.min(300, opts.cavity_impedance_ohm)
        }
        if (
          typeof opts?.ambient_pressure_torr === 'number' &&
          Number.isFinite(opts.ambient_pressure_torr) &&
          opts.ambient_pressure_torr >= 0.0
        ) {
          payload.ambient_pressure_torr = Math.min(3800, Math.max(0.0, opts.ambient_pressure_torr))
        }
        if (opts?.filter_kind) payload.filter_kind = opts.filter_kind
        if (typeof opts?.waveguide_a_mm === 'number' && Number.isFinite(opts.waveguide_a_mm)) {
          payload.waveguide_a_mm = opts.waveguide_a_mm
        }
        if (typeof opts?.waveguide_b_mm === 'number' && Number.isFinite(opts.waveguide_b_mm)) {
          payload.waveguide_b_mm = opts.waveguide_b_mm
        }
        if (typeof opts?.radius_mm === 'number' && Number.isFinite(opts.radius_mm)) {
          payload.radius_mm = opts.radius_mm
        }
        if (typeof opts?.top_diel_thickness_mm === 'number' && opts.top_diel_thickness_mm > 0) {
          payload.top_diel_thickness_mm = opts.top_diel_thickness_mm
          payload.top_diel_er = opts.top_diel_er ?? 1.0
        }
        if (typeof opts?.substrate_er === 'number' && opts.substrate_er > 1.0) {
          payload.substrate_er = opts.substrate_er
        }
        const { data } = await postJsonEnvelope<PowerHandlingData>(
          '/api/v1/analyze/power',
          payload,
          { signal: controller.signal, fallbackError: '功率容量分析失败', timeoutMs: 45_000 },
        )
        if (!data) throw new Error('功率容量分析失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        useFilterStore.setState((s) => {
          if (computeReliabilityDesignSig(s) !== startSig) return s
          return {
            powerHandling: data,
            isAnalyzing: false,
            staleStages: { ...s.staleStages, analysis: null },
            dismissedStaleStages: { ...s.dismissedStaleStages, analysis: false },
          }
        })
        void loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        if (
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '功率容量分析失败'
        useFilterStore.setState({ isAnalyzing: false, error: msg })
        notify('error', '功率容量分析失败', msg)
      } finally {
        if (analysisAbortRef.current === controller) {
          analysisAbortRef.current = null
        }
        if (reqEpoch === analysisEpochRef.current) {
          useFilterStore.setState({ isAnalyzing: false })
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      loadRecentTasks,
      notify,
    ],
  )

  const runThermalDriftCancellable = useCallback(
    async (
      cteVal: number,
      deltaTVal: number,
      opts?: { material_id?: string | null; tcr_per_c?: number },
    ) => {
      if (!activeMatrix || isMatrixlessLpf) {
        if (!activeMatrix) notify('warning', '尚未生成耦合矩阵', '请先运行综合再执行温漂分析')
        return
      }
      analysisAbortRef.current?.abort()
      const controller = new AbortController()
      analysisAbortRef.current = controller
      const reqEpoch = ++analysisEpochRef.current
      const startSig = computeReliabilityDesignSig(useFilterStore.getState())
      useFilterStore.setState({ isAnalyzing: true, error: null })
      try {
        const { data } = await postJsonEnvelope<ThermalDriftData>(
          '/api/v1/analyze/thermal',
          {
            matrix: activeMatrix,
            center_freq_mhz: spec.center_freq_mhz,
            bandwidth_mhz: spec.bandwidth_mhz,
            unloaded_q: spec.unloaded_q,
            num_points: 251,
            span_factor: spanFactor,
            material_id: opts?.material_id ?? null,
            cte_ppm_per_c: cteVal,
            tcr_per_c: opts?.tcr_per_c ?? 0.0,
            delta_temp_c: deltaTVal,
            filter_kind: cavityConfig.filterKind,
            top_diel_enabled: isCoaxial && cavityConfig.topDielEnabled,
          },
          { signal: controller.signal, fallbackError: '热漂移分析失败', timeoutMs: 45_000 },
        )
        if (!data) throw new Error('热漂移分析失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        useFilterStore.setState((s) => {
          if (computeReliabilityDesignSig(s) !== startSig) return s
          return {
            thermalDrift: data,
            isAnalyzing: false,
            staleStages: { ...s.staleStages, analysis: null },
            dismissedStaleStages: { ...s.dismissedStaleStages, analysis: false },
          }
        })
        void loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        if (
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '热漂移分析失败'
        useFilterStore.setState({ isAnalyzing: false, error: msg })
        notify('error', '热漂移分析失败', msg)
      } finally {
        if (analysisAbortRef.current === controller) {
          analysisAbortRef.current = null
        }
        if (reqEpoch === analysisEpochRef.current) {
          useFilterStore.setState({ isAnalyzing: false })
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      spanFactor,
      loadRecentTasks,
      notify,
    ],
  )

  const runPhysicalCncTolerance = async () => {
    if (!activeMatrix || !isCoaxial || isMatrixlessLpf) return null
    cncAbortRef.current?.abort()
    const controller = new AbortController()
    cncAbortRef.current = controller
    const cncEpoch = ++cncEpochRef.current
    const startSig = computeReliabilityDesignSig(useFilterStore.getState())
    setCncTolBusy(true)
    try {
      const payload = buildCncTolerancePayload({
        activeMatrix,
        spec,
        goldenTopology: goldenResult?.topology,
        emSmData,
        emLiveTuneOverrides,
        cavityConfig,
        specUnloadedQ,
      })
      const { data } = await postJsonEnvelope<CncToleranceData>(
        '/api/v1/analyze/cnc-tolerance',
        payload,
        { signal: controller.signal, fallbackError: 'CNC 物理公差核算失败' },
      )
      if (
        controller.signal.aborted ||
        cncEpoch !== cncEpochRef.current ||
        computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
      ) {
        return null
      }
      setCncTolData(data)
      clearStageStale('analysis')
      return data
    } catch (e) {
      if (
        controller.signal.aborted ||
        cncEpoch !== cncEpochRef.current ||
        computeReliabilityDesignSig(useFilterStore.getState()) !== startSig ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return null
      }
      notify('error', 'CNC ±0.02mm 公差核算失败', e instanceof Error ? e.message : String(e))
      return null
    } finally {
      if (cncAbortRef.current === controller) {
        cncAbortRef.current = null
      }
      if (cncEpoch === cncEpochRef.current) {
        setCncTolBusy(false)
      }
    }
  }

  return {
    analysisEpochRef,
    cncTolBusy,
    cncTolData,
    clearCncToleranceData,
    cancelActiveAnalysis,
    runTimeDomainCancellable,
    runMonteCarloCancellable,
    runPowerHandlingCancellable,
    runThermalDriftCancellable,
    runPhysicalCncTolerance,
  }
}
