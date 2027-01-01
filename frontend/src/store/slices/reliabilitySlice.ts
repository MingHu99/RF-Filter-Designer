/**
 * Reliability & Task History Zustand Slice (TDR, Monte Carlo, Power Handling, Thermal Drift, SQLite Tasks).
 */

import { getJsonEnvelope, postJsonEnvelope } from '../../lib/apiClient'
import type {
  MonteCarloData,
  PowerHandlingData,
  TaskSummary,
  ThermalDriftData,
  TimeDomainData,
} from '../../types/filter'
import type { FilterWorkbenchState } from '../useFilterStore'

export interface ReliabilitySliceDeps {
  getTimeDomainSig: () => string
  getTimeDomainInvalidationId: () => number
  nextTimeDomainFetchId: () => number
  isTimeDomainFetchActive: (id: number) => boolean
  registerInvalidator?: (fn: () => void) => void
}

export function createReliabilitySlice(
  set: (partial: Partial<FilterWorkbenchState> | ((s: FilterWorkbenchState) => Partial<FilterWorkbenchState>)) => void,
  get: () => FilterWorkbenchState,
  deps: ReliabilitySliceDeps,
): Pick<
  FilterWorkbenchState,
  'runTimeDomain' | 'runMonteCarlo' | 'runPowerHandling' | 'runThermalDrift' | 'loadRecentTasks' | 'restoreTask'
> {
  let tdAbort: AbortController | null = null
  let mcAbort: AbortController | null = null
  let mcEpoch = 0
  let pwrAbort: AbortController | null = null
  let pwrEpoch = 0
  let thAbort: AbortController | null = null
  let thEpoch = 0
  let restoreAbort: AbortController | null = null
  let restoreEpoch = 0
  let activeAnalysisCount = 0

  deps.registerInvalidator?.(() => {
    tdAbort?.abort()
    mcAbort?.abort()
    pwrAbort?.abort()
    thAbort?.abort()
    restoreAbort?.abort()
    mcEpoch += 1
    pwrEpoch += 1
    thEpoch += 1
    restoreEpoch += 1
  })

  const isAbortErr = (err: unknown): boolean =>
    err instanceof DOMException && err.name === 'AbortError'

  return {
    runTimeDomain: async (windowKind = 'hann') => {
      const { activeMatrix, spec, numPoints, spanFactor } = get()
      if (!activeMatrix) {
        get().notify('warning', '请先运行综合生成耦合矩阵后再计算时域响应')
        return
      }
      tdAbort?.abort()
      const controller = new AbortController()
      tdAbort = controller
      const fetchId = deps.nextTimeDomainFetchId()
      const invalidationAtStart = deps.getTimeDomainInvalidationId()
      const startSig = deps.getTimeDomainSig()
      activeAnalysisCount += 1
      set({ isAnalyzing: true, error: null })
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
          !deps.isTimeDomainFetchActive(fetchId) ||
          invalidationAtStart !== deps.getTimeDomainInvalidationId() ||
          deps.getTimeDomainSig() !== startSig
        ) {
          return
        }
        set((s) => ({
          timeDomain: data,
          staleStages: { ...s.staleStages, analysis: null },
          dismissedStaleStages: { ...s.dismissedStaleStages, analysis: false },
        }))
        void get().loadRecentTasks()
      } catch (err) {
        if (
          controller.signal.aborted ||
          isAbortErr(err) ||
          !deps.isTimeDomainFetchActive(fetchId) ||
          invalidationAtStart !== deps.getTimeDomainInvalidationId()
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '时域仿真失败'
        set({ error: msg })
        get().notify('error', '时域仿真失败', msg)
      } finally {
        activeAnalysisCount = Math.max(0, activeAnalysisCount - 1)
        if (activeAnalysisCount === 0) {
          set({ isAnalyzing: false })
        }
      }
    },

    runMonteCarlo: async (params) => {
      const { activeMatrix, spec, spanFactor, masks } = get()
      if (!activeMatrix) {
        get().notify('warning', '尚未生成耦合矩阵', '请先点击顶部「运行综合」再执行蒙特卡洛良率分析')
        return
      }
      mcAbort?.abort()
      const controller = new AbortController()
      mcAbort = controller
      const reqEpoch = ++mcEpoch
      const invalidationAtStart = deps.getTimeDomainInvalidationId()
      const startSig = deps.getTimeDomainSig()
      activeAnalysisCount += 1
      set({ isAnalyzing: true, error: null })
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
            ...params,
          },
          { signal: controller.signal, fallbackError: '蒙特卡洛分析失败', timeoutMs: 120_000 },
        )
        if (!data) throw new Error('蒙特卡洛分析失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== mcEpoch ||
          invalidationAtStart !== deps.getTimeDomainInvalidationId() ||
          deps.getTimeDomainSig() !== startSig
        ) {
          return
        }
        set((s) => ({
          monteCarlo: data,
          staleStages: { ...s.staleStages, analysis: null },
          dismissedStaleStages: { ...s.dismissedStaleStages, analysis: false },
        }))
        void get().loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || isAbortErr(err) || reqEpoch !== mcEpoch) return
        const msg = err instanceof Error ? err.message : '蒙特卡洛分析失败'
        set({ error: msg })
        get().notify('error', '蒙特卡洛分析失败', msg)
      } finally {
        activeAnalysisCount = Math.max(0, activeAnalysisCount - 1)
        if (activeAnalysisCount === 0) {
          set({ isAnalyzing: false })
        }
      }
    },

    runPowerHandling: async (opts) => {
      const { activeMatrix, spec } = get()
      if (!activeMatrix) {
        get().notify('warning', '尚未生成耦合矩阵', '请先运行综合再执行功率容量分析')
        return
      }
      pwrAbort?.abort()
      const controller = new AbortController()
      pwrAbort = controller
      const reqEpoch = ++pwrEpoch
      const invalidationAtStart = deps.getTimeDomainInvalidationId()
      const startSig = deps.getTimeDomainSig()
      activeAnalysisCount += 1
      set({ isAnalyzing: true, error: null })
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
          typeof opts?.ambient_pressure_torr === 'number' &&
          Number.isFinite(opts.ambient_pressure_torr) &&
          opts.ambient_pressure_torr >= 0.0
        ) {
          payload.ambient_pressure_torr = Math.min(3800, Math.max(0.0, opts.ambient_pressure_torr))
        }
        if (
          typeof opts?.cavity_impedance_ohm === 'number' &&
          Number.isFinite(opts.cavity_impedance_ohm) &&
          opts.cavity_impedance_ohm >= 10.0
        ) {
          payload.cavity_impedance_ohm = Math.min(300, opts.cavity_impedance_ohm)
        }
        const { data } = await postJsonEnvelope<PowerHandlingData>(
          '/api/v1/analyze/power',
          payload,
          { signal: controller.signal, fallbackError: '功率容量分析失败', timeoutMs: 45_000 },
        )
        if (!data) throw new Error('功率容量分析失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== pwrEpoch ||
          invalidationAtStart !== deps.getTimeDomainInvalidationId() ||
          deps.getTimeDomainSig() !== startSig
        ) {
          return
        }
        set((s) => ({
          powerHandling: data,
          staleStages: { ...s.staleStages, analysis: null },
          dismissedStaleStages: { ...s.dismissedStaleStages, analysis: false },
        }))
        void get().loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || isAbortErr(err) || reqEpoch !== pwrEpoch) return
        const msg = err instanceof Error ? err.message : '功率容量分析失败'
        set({ error: msg })
        get().notify('error', '功率容量分析失败', msg)
      } finally {
        activeAnalysisCount = Math.max(0, activeAnalysisCount - 1)
        if (activeAnalysisCount === 0) {
          set({ isAnalyzing: false })
        }
      }
    },

    runThermalDrift: async (cte_ppm_per_c, delta_temp_c, opts) => {
      const { activeMatrix, spec, spanFactor } = get()
      if (!activeMatrix) {
        get().notify('warning', '尚未生成耦合矩阵', '请先运行综合再执行温漂分析')
        return
      }
      thAbort?.abort()
      const controller = new AbortController()
      thAbort = controller
      const reqEpoch = ++thEpoch
      const invalidationAtStart = deps.getTimeDomainInvalidationId()
      const startSig = deps.getTimeDomainSig()
      activeAnalysisCount += 1
      set({ isAnalyzing: true, error: null })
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
            cte_ppm_per_c,
            tcr_per_c: opts?.tcr_per_c ?? 0.0,
            delta_temp_c,
          },
          { signal: controller.signal, fallbackError: '热漂移分析失败', timeoutMs: 45_000 },
        )
        if (!data) throw new Error('热漂移分析失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== thEpoch ||
          invalidationAtStart !== deps.getTimeDomainInvalidationId() ||
          deps.getTimeDomainSig() !== startSig
        ) {
          return
        }
        set((s) => ({
          thermalDrift: data,
          staleStages: { ...s.staleStages, analysis: null },
          dismissedStaleStages: { ...s.dismissedStaleStages, analysis: false },
        }))
        void get().loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || isAbortErr(err) || reqEpoch !== thEpoch) return
        const msg = err instanceof Error ? err.message : '热漂移分析失败'
        set({ error: msg })
        get().notify('error', '热漂移分析失败', msg)
      } finally {
        activeAnalysisCount = Math.max(0, activeAnalysisCount - 1)
        if (activeAnalysisCount === 0) {
          set({ isAnalyzing: false })
        }
      }
    },

    loadRecentTasks: async () => {
      try {
        const { data } = await getJsonEnvelope<TaskSummary[]>('/api/v1/tasks?limit=12', {
          timeoutMs: 15_000,
        })
        if (data) set({ recentTasks: data })
      } catch {
        // Ignore
      }
    },

    restoreTask: async (taskId) => {
      restoreAbort?.abort()
      const controller = new AbortController()
      restoreAbort = controller
      const myEpoch = ++restoreEpoch
      const invalidationAtStart = deps.getTimeDomainInvalidationId()
      try {
        const { data: rec } = await getJsonEnvelope<{ id: string; kind: string; result: Record<string, unknown> }>(
          `/api/v1/tasks/${encodeURIComponent(taskId)}`,
          { signal: controller.signal, timeoutMs: 15_000 },
        )
        if (
          controller.signal.aborted ||
          myEpoch !== restoreEpoch ||
          invalidationAtStart !== deps.getTimeDomainInvalidationId() ||
          !rec
        ) {
          return
        }
        if (rec.kind === 'monte_carlo') {
          set((s) => ({
            monteCarlo: { task_id: rec.id, ...rec.result } as unknown as MonteCarloData,
            reliabilitySubMode: 'mc',
            activeStage: 'analysis',
            activeTab: 'reliability',
            lastTabByStage: { ...s.lastTabByStage, analysis: 'reliability' },
            coTuneSplitOpen: false,
            specCollapsed: s.specModeByStage.analysis === 'rail',
          }))
        } else if (rec.kind === 'power_handling') {
          set((s) => ({
            powerHandling: { task_id: rec.id, ...rec.result } as unknown as PowerHandlingData,
            reliabilitySubMode: 'power',
            activeStage: 'analysis',
            activeTab: 'reliability',
            lastTabByStage: { ...s.lastTabByStage, analysis: 'reliability' },
            coTuneSplitOpen: false,
            specCollapsed: s.specModeByStage.analysis === 'rail',
          }))
        } else if (rec.kind === 'thermal_drift') {
          set((s) => ({
            thermalDrift: { task_id: rec.id, ...rec.result } as unknown as ThermalDriftData,
            reliabilitySubMode: 'thermal',
            activeStage: 'analysis',
            activeTab: 'reliability',
            lastTabByStage: { ...s.lastTabByStage, analysis: 'reliability' },
            coTuneSplitOpen: false,
            specCollapsed: s.specModeByStage.analysis === 'rail',
          }))
        } else if (rec.kind === 'time_domain') {
          set((s) => ({
            timeDomain: { task_id: rec.id, ...rec.result } as unknown as TimeDomainData,
            reliabilitySubMode: 'tdr',
            activeStage: 'analysis',
            activeTab: 'reliability',
            lastTabByStage: { ...s.lastTabByStage, analysis: 'reliability' },
            coTuneSplitOpen: false,
            specCollapsed: s.specModeByStage.analysis === 'rail',
          }))
        }
      } catch (err) {
        if (controller.signal.aborted || isAbortErr(err) || myEpoch !== restoreEpoch) return
        get().notify(
          'error',
          '恢复历史分析任务失败',
          err instanceof Error ? err.message : String(err),
        )
      }
    },
  }
}
