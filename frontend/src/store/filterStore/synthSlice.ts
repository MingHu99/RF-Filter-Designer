/**
 * Stage 1 synthesis, coupling-matrix live tuning, topology transforms,
 * masks, and undo/redo history slice.
 */

import { postJsonEnvelope } from '../../lib/apiClient'
import {
  deriveDefaultMasks,
  isMatrixModified,
  normalizeCell,
  reconcilePinsAndSelection,
  sameCell,
} from '../../lib/rfMetrics'
import { EMPTY_WAVE3_FAMILY_DATA } from '../../lib/wave3FamilyPersistence'
import { EMPTY_LIVE_TUNE_OVERRIDES } from '../cavityInvariants'
import {
  DEFAULT_MASKS,
  DEFAULT_SPEC,
  EMPTY_DISMISSED_STALE_STAGES,
  EMPTY_STALE_STAGES,
  appendHistoryEntry,
  cloneMatrix,
  computeSynthRequestKey,
  isValidTopologyKind,
  mergeDismissedStaleStages,
  mergeStaleStages,
  normalizeSpecPatchWithOrderMemory,
  reuseEqualStaleStages,
  validateSynthSpecPreflight,
} from './helpers'
import type {
  ActivePlotTab,
  ApiEnvelope,
  CouplingMatrixResult,
  Diagnostics,
  FilterSpec,
  FilterStoreGet,
  FilterStoreRuntime,
  FilterStoreSet,
  FilterWorkbenchState,
  FrequencyResponse,
  LocalSensitivityData,
  PhysViewportMode,
  PolynomialSummary,
  SynthesizeResponseData,
  TopologyMismatchState,
  WorkflowStage,
} from './types'

export function createSynthSlice(
  set: FilterStoreSet,
  get: FilterStoreGet,
  runtime: FilterStoreRuntime,
): Pick<
  FilterWorkbenchState,
  | 'spec'
  | 'orderExcursionMemory'
  | 'numPoints'
  | 'spanFactor'
  | 'masks'
  | 'masksCustomized'
  | 'synthesizedBaseline'
  | 'goldenResult'
  | 'activeMatrix'
  | 'customTopologyMask'
  | 'polynomials'
  | 'response'
  | 'diagnostics'
  | 'topologyMismatch'
  | 'selectedCell'
  | 'hoveredCell'
  | 'pinnedCells'
  | 'topologyNodePositions'
  | 'hoveredResonatorIdx'
  | 'hoveredCouplingPair'
  | 'hoveredPortIdx'
  | 'linked3DFocusTarget'
  | 'linked3DFocusSeq'
  | 'localSensitivity'
  | 'localSensitivityLoading'
  | 'history'
  | 'historyIndex'
  | 'wsConnected'
  | 'wsLatencyMs'
  | 'lastSimMs'
  | 'isSynthesizing'
  | 'predistortQu'
  | 'setSpec'
  | 'clearTopologyMismatch'
  | 'setPredistortQu'
  | 'setSpanFactor'
  | 'setSelectedCell'
  | 'setHoveredCell'
  | 'togglePinCell'
  | 'setTopologyNodePositions'
  | 'clearTopologyNodePositions'
  | 'setHoveredResonatorIdx'
  | 'setHoveredCouplingPair'
  | 'setHoveredPortIdx'
  | 'focus3DTarget'
  | 'clearLinked3DFocus'
  | 'inspectLocalSensitivityAtFreq'
  | 'clearLocalSensitivity'
  | 'addMask'
  | 'updateMask'
  | 'removeMask'
  | 'rebuildDefaultMasks'
  | 'loadBenchmark'
  | 'synthesize'
  | 'synthesizeCustomTopology'
  | 'transformActiveTopology'
  | 'updateMatrixCell'
  | 'replaceActiveMatrix'
  | 'commitHistorySnapshot'
  | 'resetToGolden'
  | 'undo'
  | 'redo'
> {
  let inFlightSynth: {
    key: string
    epoch: number
    promise: Promise<boolean>
  } | null = null
  let sensitivityAbort: AbortController | null = null
  let sensitivityReqSeq = 0

  const invalidateLocalSensitivity = () => {
    sensitivityAbort?.abort()
    sensitivityAbort = null
    sensitivityReqSeq += 1
  }

  return {
    spec: DEFAULT_SPEC,
    orderExcursionMemory: null,
    numPoints: 401,
    spanFactor: 3.0,
    masks: DEFAULT_MASKS,
    masksCustomized: false,

    synthesizedBaseline: null,
    goldenResult: null,
    activeMatrix: null,
    customTopologyMask: null,
    polynomials: null,
    response: null,
    diagnostics: null,
    topologyMismatch: null,

    selectedCell: [1, 4],
    hoveredCell: null,
    pinnedCells: [],
    topologyNodePositions: {},
    hoveredResonatorIdx: null,
    hoveredCouplingPair: null,
    hoveredPortIdx: null,
    linked3DFocusTarget: null,
    linked3DFocusSeq: 0,
    localSensitivity: null,
    localSensitivityLoading: false,
    history: [],
    historyIndex: -1,
    wsConnected: false,
    wsLatencyMs: null,
    lastSimMs: null,
    isSynthesizing: false,
    predistortQu: null,

    setSpec: (patch) => {
      runtime.synthEpoch.invalidate()
      runtime.invalidateReliabilityAnalyses()
      invalidateLocalSensitivity()
      set((s) => {
        const { spec: nextSpec, memory: nextOrderExcursionMemory } =
          normalizeSpecPatchWithOrderMemory(s.spec, patch, s.orderExcursionMemory)
        const orderChanged = nextSpec.order !== s.spec.order
        return {
          isSynthesizing: false,
          spec: nextSpec,
          orderExcursionMemory: nextOrderExcursionMemory,
          topologyMismatch: null,
          localSensitivity: null,
          localSensitivityLoading: false,
          staleStages: mergeStaleStages(s.staleStages, {
            synth: '设计指标已变更，请重新综合',
            em: '设计指标已更新',
            hfss: '设计指标已更新',
            debug: '设计指标已更新',
            analysis: '设计指标已更新',
          }),
          dismissedStaleStages: { ...EMPTY_DISMISSED_STALE_STAGES },
          ...(orderChanged
            ? {
                emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
                emLiveTuneOverridesOriginSig: null,
                cmeAppliedIndices: [],
                cmeRecommendedDepths: {},
                tuningTimeline: [],
                activeTimelineId: null,
              }
            : {}),
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
        }
      })
    },
    clearTopologyMismatch: () => set({ topologyMismatch: null }),
    setPredistortQu: (qu) => {
      runtime.synthEpoch.invalidate()
      invalidateLocalSensitivity()
      set((s) => ({
        isSynthesizing: false,
        topologyMismatch: null,
        localSensitivity: null,
        localSensitivityLoading: false,
        predistortQu:
          typeof qu === 'number' && Number.isFinite(qu) && qu > 50
            ? Math.min(1e7, Math.round(qu))
            : null,
        staleStages: mergeStaleStages(s.staleStages, {
          synth: '有损预失真配置已变更',
          em: '有损预失真配置已变更',
          hfss: '有损预失真配置已变更',
          debug: '有损预失真配置已变更',
          analysis: '有损预失真配置已变更',
        }),
        dismissedStaleStages: { ...EMPTY_DISMISSED_STALE_STAGES },
      }))
    },
    setSpanFactor: (sf) => {
      set({ spanFactor: sf })
      const st = get()
      if (st.activeMatrix) {
        runtime.triggerLiveSim(st.activeMatrix)
      } else {
        set((s) => ({
          staleStages: mergeStaleStages(s.staleStages, { synth: '扫频倍数 Span 已调整' }),
          dismissedStaleStages: { ...s.dismissedStaleStages, synth: false },
        }))
      }
    },

    setSelectedCell: (cell) => set({ selectedCell: cell }),
    setHoveredCell: (cell) =>
      set((s) => {
        if (cell === null && s.hoveredCell === null) return s
        if (cell !== null && s.hoveredCell !== null && sameCell(s.hoveredCell, cell)) return s
        return { hoveredCell: cell }
      }),
    togglePinCell: (cell) =>
      set((s) => {
        const norm = normalizeCell(cell)
        const exists = s.pinnedCells.some((c) => sameCell(c, norm))
        if (exists) {
          return { pinnedCells: s.pinnedCells.filter((c) => !sameCell(c, norm)) }
        }
        const next = [...s.pinnedCells, norm]
        if (next.length > 3) next.shift()
        return { pinnedCells: next }
      }),
    setTopologyNodePositions: (layoutKey, updates) =>
      set((s) => ({
        topologyNodePositions: {
          ...s.topologyNodePositions,
          [layoutKey]: {
            ...(s.topologyNodePositions[layoutKey] ?? {}),
            ...updates,
          },
        },
      })),
    clearTopologyNodePositions: (layoutKey) =>
      set((s) => {
        const next = { ...s.topologyNodePositions }
        delete next[layoutKey]
        return { topologyNodePositions: next }
      }),

    setHoveredResonatorIdx: (idx) => set({ hoveredResonatorIdx: idx }),
    setHoveredCouplingPair: (pair) => set({ hoveredCouplingPair: pair }),
    setHoveredPortIdx: (idx) => set({ hoveredPortIdx: idx }),
    focus3DTarget: (target, opts) => {
      if (!target) {
        set({
          linked3DFocusTarget: null,
          hoveredResonatorIdx: null,
          hoveredCouplingPair: null,
          hoveredPortIdx: null,
        })
        return
      }
      set((s) => {
        const n = s.goldenResult?.order ?? s.spec.order
        let nextCell: [number, number] | null = s.selectedCell
        let nextRes: number | null = null
        let nextPair: [number, number] | null = null
        let nextPort: number | null = null
        if (target.kind === 'resonator') {
          nextCell = [target.index, target.index]
          nextRes = target.index
        } else if (target.kind === 'coupling') {
          const a = Math.min(target.pair[0], target.pair[1])
          const b = Math.max(target.pair[0], target.pair[1])
          nextCell = [a, b]
          nextPair = [a, b]
        } else if (target.kind === 'port') {
          nextCell = target.index === 1 ? [0, Math.min(1, n)] : [Math.max(1, n), n + 1]
          nextPort = target.index
        }
        const jumpPatch = opts?.jumpToEm
          ? {
              activeStage: 'em' as WorkflowStage,
              activeTab: 'em_3d' as ActivePlotTab,
              lastTabByStage: { ...s.lastTabByStage, em: 'em_3d' as ActivePlotTab },
              physViewportMode: 'assembly3d' as PhysViewportMode,
              emWizardStep: 5 as const,
              coTuneSplitOpen: false,
              specCollapsed: s.specModeByStage.em === 'rail',
              specPeekOpen: false,
            }
          : {}
        return {
          ...jumpPatch,
          selectedCell: nextCell,
          hoveredResonatorIdx: nextRes,
          hoveredCouplingPair: nextPair,
          hoveredPortIdx: nextPort,
          linked3DFocusTarget: target,
          linked3DFocusSeq: s.linked3DFocusSeq + 1,
        }
      })
    },
    clearLinked3DFocus: () =>
      set({
        linked3DFocusTarget: null,
        hoveredResonatorIdx: null,
        hoveredCouplingPair: null,
        hoveredPortIdx: null,
      }),

    inspectLocalSensitivityAtFreq: async (freqMhz, targetParam) => {
      const s = get()
      const mat = s.activeMatrix ?? s.goldenResult?.matrix
      if (!mat || !Number.isFinite(freqMhz)) return
      const param = targetParam ?? s.localSensitivity?.target_param ?? 's11'
      sensitivityAbort?.abort()
      const controller = new AbortController()
      sensitivityAbort = controller
      const reqSeq = ++sensitivityReqSeq
      set({ localSensitivityLoading: true })
      try {
        const { data } = await postJsonEnvelope<LocalSensitivityData>(
          '/api/v1/analyze/local-sensitivity',
          {
            matrix: mat,
            freq_mhz: freqMhz,
            filter_type: s.spec.filter_type,
            center_freq_mhz: s.spec.center_freq_mhz,
            bandwidth_mhz: s.spec.bandwidth_mhz,
            unloaded_q: s.spec.unloaded_q,
            target_param: param,
          },
          {
            signal: controller.signal,
            fallbackError: '局部频点灵敏度计算失败',
            timeoutMs: 12_000,
          },
        )
        if (controller.signal.aborted || reqSeq !== sensitivityReqSeq) return
        set({ localSensitivity: data, localSensitivityLoading: false })
        const top = data.items?.[0]
        if (top) {
          set({ selectedCell: [top.row, top.col] })
        }
      } catch (err) {
        if (
          controller.signal.aborted ||
          reqSeq !== sensitivityReqSeq ||
          (err instanceof DOMException && err.name === 'AbortError')
        ) {
          return
        }
        set({ localSensitivityLoading: false })
        get().notify(
          'warning',
          '局部频点灵敏度计算失败',
          err instanceof Error ? err.message : String(err),
        )
      } finally {
        if (sensitivityAbort === controller) sensitivityAbort = null
      }
    },
    clearLocalSensitivity: () => {
      invalidateLocalSensitivity()
      set({ localSensitivity: null, localSensitivityLoading: false })
    },

    addMask: (rule) => {
      runtime.invalidateReliabilityAnalyses()
      set((s) => ({
        masks: [...s.masks, { ...rule, id: `mask-${Date.now()}` }],
        masksCustomized: true,
      }))
    },

    updateMask: (id, rule) => {
      runtime.invalidateReliabilityAnalyses()
      set((s) => ({
        masks: s.masks.map((m) => (m.id === id ? { ...rule, id } : m)),
        masksCustomized: true,
      }))
    },

    removeMask: (id) => {
      runtime.invalidateReliabilityAnalyses()
      set((s) => ({
        masks: s.masks.filter((m) => m.id !== id),
        masksCustomized: true,
      }))
    },

    rebuildDefaultMasks: () => {
      runtime.invalidateReliabilityAnalyses()
      set((s) => ({
        masks: deriveDefaultMasks(s.spec),
        masksCustomized: false,
      }))
    },

    loadBenchmark: async (id) => {
      const found = get().benchmarks.find((b) => b.id === id)
      if (!found) return
      runtime.invalidateReliabilityAnalyses()
      invalidateLocalSensitivity()
      const nextSpec: FilterSpec = {
        ...DEFAULT_SPEC,
        ...found.spec,
        prototype: found.spec.prototype ?? 'generalized_chebyshev',
        stopband_attenuation_db: found.spec.stopband_attenuation_db ?? 60.0,
      }
      set((s) => ({
        currentProjectId: null,
        customTopologyMask: null,
        spec: nextSpec,
        orderExcursionMemory: null,
        masks: deriveDefaultMasks(nextSpec),
        masksCustomized: false,
        emCalData: null,
        emUnitSim: null,
        emTapSweep: null,
        emSmData: null,
        planarAsmConverged: null,
        coaxAutoAsmSummary: null,
        emSceneData: null,
        emCncTolData: null,
        emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
        catSessionData: null,
        catSessionBadge: null,
        cmeResultData: null,
        cmeS2pText: '',
        cmeSourceLabel: '未加载 .s2p',
        cmeAppliedIndices: [],
        cmeRecommendedDepths: {},
        hoveredResonatorIdx: null,
        hoveredCouplingPair: null,
        hoveredPortIdx: null,
        linked3DFocusTarget: null,
        localSensitivity: null,
        localSensitivityLoading: false,
        tuningTimeline: [],
        activeTimelineId: null,
        coTuneSplitOpen: false,
        predistortQu: null,
        timeDomain: null,
        monteCarlo: null,
        powerHandling: null,
        thermalDrift: null,
        plotMarkers: [],
        snapshots: [],
        wave3FamilyData: { ...EMPTY_WAVE3_FAMILY_DATA },
        hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
        staleStages: reuseEqualStaleStages(s.staleStages, EMPTY_STALE_STAGES),
        dismissedStaleStages: { ...EMPTY_DISMISSED_STALE_STAGES },
        topologyMismatch: null,
        emSmDataOriginSig: null,
        planarAsmConvergedOriginSig: null,
        emLiveTuneOverridesOriginSig: null,
        cmeResultDataOriginSig: null,
        catSessionDataOriginSig: null,
      }))
      await get().synthesize()
    },

    synthesize: () => {
      const st0 = get()
      if (st0.spec.topology === 'custom') {
        const expectedDim = st0.spec.order + 2
        if (st0.customTopologyMask && st0.customTopologyMask.length === expectedDim) {
          return st0.synthesizeCustomTopology(st0.customTopologyMask)
        }
        const msg = '当前为自定义稀疏拓扑，请先在右侧「自定义稀疏掩码」按新阶数生成掩码，或切换标准拓扑后再重新综合。'
        set({ error: msg, isSynthesizing: false })
        st0.notify('warning', '无法执行综合：缺少匹配阶数的自定义掩码', msg)
        return Promise.resolve(false)
      }
      const preflight = validateSynthSpecPreflight(st0.spec)
      if (preflight) {
        set({ error: preflight.message, isSynthesizing: false })
        get().notify('error', '无法执行综合：指标与拓扑约束冲突', preflight.message)
        return Promise.resolve(false)
      }
      const requestKey = computeSynthRequestKey(
        st0.spec,
        st0.predistortQu,
        st0.numPoints,
        st0.spanFactor,
      )
      if (
        inFlightSynth &&
        inFlightSynth.key === requestKey &&
        runtime.synthEpoch.isCurrent(inFlightSynth.epoch)
      ) {
        return inFlightSynth.promise
      }
      const reqEpoch = runtime.synthEpoch.next()
      runtime.simEpoch.invalidate()
      runtime.clearPendingHttpSim()
      invalidateLocalSensitivity()
      const {
        spec,
        predistortQu,
        numPoints,
        spanFactor,
        masksCustomized,
        pinnedCells,
        selectedCell,
        goldenResult,
      } = st0
      set({
        isSynthesizing: true,
        error: null,
        topologyMismatch: null,
        localSensitivity: null,
        localSensitivityLoading: false,
      })
      let entry: { key: string; epoch: number; promise: Promise<boolean> } | null = null
      const run = async (): Promise<boolean> => {
        try {
          const { data, envelope } = await postJsonEnvelope<SynthesizeResponseData>(
            '/api/v1/synth/matrix',
            {
              spec,
              num_points: numPoints,
              span_factor: spanFactor,
              ...(predistortQu !== null ? { predistort_qu: predistortQu } : {}),
            },
            { timeoutMs: 30_000, fallbackError: '耦合矩阵综合失败' },
          )
          if (!runtime.synthEpoch.isCurrent(reqEpoch)) return false
          if (!data) throw new Error(envelope.error ?? 'Synthesis failed')

          const envDiag: Diagnostics = {
            iterations: envelope.diagnostics?.iterations ?? 0,
            residual: envelope.diagnostics?.residual ?? 0,
            elapsed_ms: envelope.diagnostics?.elapsed_ms ?? 0,
            warnings: envelope.diagnostics?.warnings ?? [],
          }
          const realizedTopology =
            data.realized_topology ?? data.matrix?.topology ?? spec.topology
          const targetMet =
            typeof data.target_met === 'boolean' ? data.target_met : null
          const rawGolden = data.matrix
          const golden: CouplingMatrixResult =
            data.realized_topology && rawGolden.topology !== data.realized_topology
              ? { ...rawGolden, topology: data.realized_topology }
              : rawGolden
          const mat = cloneMatrix(golden.matrix)
          const sameShape =
            goldenResult !== null &&
            goldenResult.order === golden.order &&
            goldenResult.topology === golden.topology
          const topologyMismatch: TopologyMismatchState | null =
            spec.topology !== 'custom' &&
            (realizedTopology !== spec.topology || targetMet === false)
              ? {
                  requestedTopology: spec.topology,
                  realizedTopology,
                  targetMet,
                  warnings: [...envDiag.warnings],
                  maxSError:
                    typeof data.max_s_error === 'number' ? data.max_s_error : null,
                  source: 'synthesis',
                }
              : null

          const reconciled = reconcilePinsAndSelection(
            mat,
            golden.order,
            pinnedCells,
            selectedCell,
            sameShape ? 'preserve_user' : 'topology_change',
          )

          runtime.bumpTimeDomainInvalidation()
          runtime.simEpoch.invalidate()
          set((s) => ({
            synthesizedBaseline: golden,
            goldenResult: golden,
            activeMatrix: mat,
            polynomials: data.polynomials,
            response: data.response,
            timeDomain: null,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            diagnostics: envDiag,
            topologyMismatch,
            lastSimMs: envDiag.elapsed_ms,
            history: [{ matrix: cloneMatrix(mat), golden }],
            historyIndex: 0,
            selectedCell: reconciled.selectedCell,
            pinnedCells: reconciled.pinnedCells,
            ...(masksCustomized ? {} : { masks: deriveDefaultMasks(spec) }),
            planarAsmConverged: null,
            planarAsmConvergedOriginSig: null,
            ...(!sameShape
              ? {
                  emSmData: null,
                  emSmDataOriginSig: null,
                  emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
                  emLiveTuneOverridesOriginSig: null,
                  catSessionBadge: null,
                  cmeAppliedIndices: [],
                  cmeRecommendedDepths: {},
                  hoveredResonatorIdx: null,
                  tuningTimeline: [],
                  activeTimelineId: null,
                }
              : {}),
            hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
            ...(s.staleStages.synth
              ? {
                  staleStages: mergeStaleStages(s.staleStages, { synth: null }),
                  dismissedStaleStages: { ...s.dismissedStaleStages, synth: false },
                }
              : {}),
            localSensitivity: null,
            localSensitivityLoading: false,
            toasts: s.toasts.filter((t) => t.message !== '耦合矩阵综合失败'),
            error: null,
            isSynthesizing: false,
          }))
          return true
        } catch (err) {
          if (!runtime.synthEpoch.isCurrent(reqEpoch)) return false
          const msg = err instanceof Error ? err.message : '综合失败'
          set({
            isSynthesizing: false,
            error: msg,
          })
          get().notify('error', '耦合矩阵综合失败', msg)
          return false
        }
      }
      const promise = run()
      entry = { key: requestKey, epoch: reqEpoch, promise }
      inFlightSynth = entry
      void promise.finally(() => {
        if (inFlightSynth === entry) inFlightSynth = null
      })
      return promise
    },

    synthesizeCustomTopology: async (mask) => {
      const { spec, numPoints, spanFactor, predistortQu, pinnedCells, selectedCell } = get()
      const preflight = validateSynthSpecPreflight(spec)
      if (preflight) {
        set({ error: preflight.message })
        get().notify('warning', '规格校验未通过', preflight.message)
        return false
      }
      const reqEpoch = runtime.synthEpoch.next()
      runtime.simEpoch.invalidate()
      runtime.clearPendingHttpSim()
      invalidateLocalSensitivity()
      set({ isSynthesizing: true, error: null, localSensitivity: null, localSensitivityLoading: false })
      try {
        const { data, envelope } = await postJsonEnvelope<{
          matrix: CouplingMatrixResult
          polynomials: PolynomialSummary
          response: FrequencyResponse
        }>(
          '/api/v1/synth/custom-topology',
          {
            spec,
            mask,
            num_points: numPoints,
            span_factor: spanFactor,
            predistort_qu: predistortQu,
          },
          { timeoutMs: 45_000, fallbackError: '自定义稀疏拓扑综合失败' },
        )
        if (!runtime.synthEpoch.isCurrent(reqEpoch) || !data?.matrix) return false
        const mat = cloneMatrix(data.matrix.matrix)
        const reconciled = reconcilePinsAndSelection(
          mat,
          data.matrix.order,
          pinnedCells,
          selectedCell,
          'topology_change',
        )
        const diag: Diagnostics = {
          iterations: envelope.diagnostics?.iterations ?? 0,
          residual: envelope.diagnostics?.residual ?? 0,
          elapsed_ms: envelope.diagnostics?.elapsed_ms ?? 0,
          warnings: envelope.diagnostics?.warnings ?? [],
        }
        set((s) => ({
          spec: { ...s.spec, topology: 'custom' },
          customTopologyMask: mask.map((row) => [...row]),
          synthesizedBaseline: data.matrix,
          goldenResult: data.matrix,
          activeMatrix: mat,
          polynomials: data.polynomials,
          response: data.response,
          diagnostics: diag,
          topologyMismatch: null,
          selectedCell: reconciled.selectedCell,
          pinnedCells: reconciled.pinnedCells,
          history: [{ matrix: cloneMatrix(mat), golden: data.matrix }],
          historyIndex: 0,
          timeDomain: null,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emUnitSim: null,
          emTapSweep: null,
          emCalData: null,
          emSmData: null,
          emSceneData: null,
          emCncTolData: null,
          planarAsmConverged: null,
          planarAsmConvergedOriginSig: null,
          coaxAutoAsmSummary: null,
          emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
          emLiveTuneOverridesOriginSig: null,
          emSmDataOriginSig: null,
          cmeAppliedIndices: [],
          cmeRecommendedDepths: {},
          hoveredResonatorIdx: null,
          tuningTimeline: [],
          activeTimelineId: null,
          hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
          localSensitivity: null,
          localSensitivityLoading: false,
          staleStages: reuseEqualStaleStages(s.staleStages, {
            synth: null,
            em: '已按自定义稀疏掩码重新综合，请刷新 3D 装配',
            hfss: '已按自定义稀疏掩码重新综合，请重新求解',
            debug: '已按自定义稀疏掩码重新综合，请重新核对诊断',
            analysis: '已按自定义稀疏掩码重新综合，请重新评估可靠性',
          }),
          dismissedStaleStages: {
            ...EMPTY_DISMISSED_STALE_STAGES,
          },
          error: null,
          isSynthesizing: false,
        }))
        get().notify(
          'success',
          '自定义稀疏耦合拓扑综合完成',
          `阶数 N=${data.matrix.order} · 残差 ${diag.residual.toExponential(2)}`,
        )
        return true
      } catch (err) {
        if (!runtime.synthEpoch.isCurrent(reqEpoch)) return false
        const msg = err instanceof Error ? err.message : '自定义稀疏拓扑综合失败'
        set({ isSynthesizing: false, error: msg })
        get().notify('error', '自定义稀疏拓扑综合失败', msg)
        return false
      }
    },

    transformActiveTopology: async (target, signNodes = []) => {
      const { activeMatrix, goldenResult, pinnedCells, selectedCell } = get()
      if (!activeMatrix || !goldenResult) return
      const reqEpoch = runtime.synthEpoch.next()
      runtime.simEpoch.invalidate()
      runtime.clearPendingHttpSim()
      invalidateLocalSensitivity()
      set({ isSynthesizing: true, error: null, localSensitivity: null, localSensitivityLoading: false })
      try {
        const currentTopo = goldenResult.topology ?? 'folded'
        const isDirty = isMatrixModified(activeMatrix, goldenResult.matrix)

        const postTransform = async (matrix: number[][]): Promise<ApiEnvelope<CouplingMatrixResult>> => {
          const { data, envelope } = await postJsonEnvelope<CouplingMatrixResult>(
            '/api/v1/synth/topology',
            {
              matrix,
              current_topology: currentTopo,
              target_topology: target,
              sign_change_nodes: signNodes,
            },
            { timeoutMs: 30_000, fallbackError: 'Topology transform failed' },
          )
          if (!data) throw new Error(envelope.error ?? 'Topology transform failed')
          return {
            ok: true,
            data,
            error: null,
            diagnostics: {
              iterations: envelope.diagnostics?.iterations ?? 0,
              residual: envelope.diagnostics?.residual ?? 0,
              elapsed_ms: envelope.diagnostics?.elapsed_ms ?? 0,
              warnings: envelope.diagnostics?.warnings ?? [],
            },
          }
        }

        // Transform golden and tuned active matrices separately so manual deltas survive (#M2)
        const [goldenEnv, activeEnv] = isDirty
          ? await Promise.all([postTransform(goldenResult.matrix), postTransform(activeMatrix)])
          : [await postTransform(activeMatrix), null]

        if (!runtime.synthEpoch.isCurrent(reqEpoch)) return

        const nextGolden = goldenEnv.data!
        const nextActiveMat = cloneMatrix((activeEnv?.data ?? nextGolden).matrix)
        const mergedWarnings = Array.from(
          new Set([
            ...(activeEnv?.diagnostics.warnings ?? []),
            ...(goldenEnv.diagnostics?.warnings ?? []),
          ]),
        )
        const activeDiag = (activeEnv ?? goldenEnv).diagnostics
        const mergedDiag = { ...activeDiag, warnings: mergedWarnings }
        const fallbackTopology = nextGolden.topology !== target
        const mismatchState: TopologyMismatchState | null = fallbackTopology
          ? {
              requestedTopology: target,
              realizedTopology: nextGolden.topology,
              targetMet: false,
              warnings: mergedWarnings,
              source: 'transform',
            }
          : null
        const reconciled = reconcilePinsAndSelection(
          nextActiveMat,
          nextGolden.order,
          pinnedCells,
          selectedCell,
          'topology_change',
        )

        set((s) => {
          const histPatch = appendHistoryEntry(s.history, s.historyIndex, {
            matrix: cloneMatrix(nextActiveMat),
            golden: nextGolden,
          })
          const nextSpecTopology = isValidTopologyKind(nextGolden.topology)
            ? nextGolden.topology
            : null
        return {
          ...(nextSpecTopology && s.spec.topology !== nextSpecTopology
            ? { spec: { ...s.spec, topology: nextSpecTopology } }
            : {}),
          orderExcursionMemory: null,
          goldenResult: nextGolden,
            activeMatrix: nextActiveMat,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            diagnostics: mergedDiag,
            topologyMismatch: mismatchState,
            selectedCell: reconciled.selectedCell,
            pinnedCells: reconciled.pinnedCells,
            ...histPatch,
            ...(nextGolden.topology !== currentTopo
              ? {
                  emSmData: null,
                  planarAsmConverged: null,
                  emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
                  cmeAppliedIndices: [],
                  cmeRecommendedDepths: {},
                  hoveredResonatorIdx: null,
                  tuningTimeline: [],
                  activeTimelineId: null,
                  staleStages: mergeStaleStages(s.staleStages, {
                    em: '滤波器拓扑已变换',
                    hfss: '滤波器拓扑已变换',
                    debug: '滤波器拓扑已变换',
                    analysis: '滤波器拓扑已变换',
                  }),
                  dismissedStaleStages: {
                    ...s.dismissedStaleStages,
                    em: false,
                    hfss: false,
                    debug: false,
                    analysis: false,
                  },
                }
              : {}),
            hydratedCaches: { ...s.hydratedCaches, tapSweep: false, sceneData: false },
            isSynthesizing: false,
          }
        })
        if (fallbackTopology) {
          const warningText = mergedWarnings.join('；')
          get().notify(
            'warning',
            `目标 ${target.toUpperCase()} 拓扑未实现，已回退 ${nextGolden.topology.toUpperCase()}`,
            warningText || '后端返回了等响应 Folded 矩阵，请检查零点数量或阶数约束',
          )
        } else if (mergedWarnings.length > 0) {
          get().notify(
            'info',
            `拓扑已变换为 ${nextGolden.topology.toUpperCase()}`,
            mergedWarnings.join('；'),
          )
        }
        runtime.triggerLiveSim(nextActiveMat)
      } catch (err) {
        if (!runtime.synthEpoch.isCurrent(reqEpoch)) return
        const msg = err instanceof Error ? err.message : '拓扑变换失败'
        set({
          isSynthesizing: false,
          error: msg,
        })
        get().notify('error', '拓扑变换失败', msg)
      }
    },

    updateMatrixCell: (row, col, value, pushHistory = false) => {
      const { activeMatrix, goldenResult } = get()
      if (!activeMatrix || !goldenResult || !Number.isFinite(value)) return
      runtime.synthEpoch.invalidate()
      invalidateLocalSensitivity()
      const next = cloneMatrix(activeMatrix)
      next[row][col] = value
      next[col][row] = value
      set((s) => {
        const nextHydrated = { ...s.hydratedCaches, tapSweep: false, sceneData: false }
        const nextStale = mergeStaleStages(s.staleStages, {
          em: '耦合矩阵已微调',
          hfss: '耦合矩阵已微调',
          debug: '耦合矩阵已微调',
          analysis: '耦合矩阵已微调',
        })
        const nextDismissed = mergeDismissedStaleStages(s.dismissedStaleStages, {
          em: false,
          hfss: false,
          debug: false,
          analysis: false,
        })
        if (!pushHistory) {
          return {
            activeMatrix: next,
            isSynthesizing: false,
            localSensitivity: null,
            localSensitivityLoading: false,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            planarAsmConverged: null,
            hydratedCaches: nextHydrated,
            staleStages: nextStale,
            dismissedStaleStages: nextDismissed,
          }
        }
        const lastEntry = s.history[s.historyIndex]
        if (lastEntry && !isMatrixModified(next, lastEntry.matrix)) {
          return {
            activeMatrix: next,
            isSynthesizing: false,
            localSensitivity: null,
            localSensitivityLoading: false,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            planarAsmConverged: null,
            hydratedCaches: nextHydrated,
            staleStages: nextStale,
            dismissedStaleStages: nextDismissed,
          }
        }
        const histPatch = appendHistoryEntry(s.history, s.historyIndex, {
          matrix: cloneMatrix(next),
          golden: goldenResult,
        })
        return {
          activeMatrix: next,
          isSynthesizing: false,
          localSensitivity: null,
          localSensitivityLoading: false,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          ...histPatch,
          hydratedCaches: nextHydrated,
          staleStages: nextStale,
          dismissedStaleStages: nextDismissed,
        }
      })
      runtime.triggerLiveSim(next)
    },

    replaceActiveMatrix: (matrix) => {
      const { activeMatrix, goldenResult } = get()
      if (!activeMatrix || !goldenResult) {
        return { ok: false, error: '尚未综合生成基准耦合矩阵，无法回填' }
      }
      if (
        matrix.length !== activeMatrix.length ||
        matrix.some((row) => row.length !== activeMatrix.length)
      ) {
        return {
          ok: false,
          error: `提取矩阵维度 (${matrix.length}×${matrix.length}) 与当前工作区矩阵 (${activeMatrix.length}×${activeMatrix.length}) 不一致，请先重新综合对应阶数`,
        }
      }
      const next = cloneMatrix(matrix)
      // Enforce symmetry and finite values
      for (let i = 0; i < next.length; i++) {
        for (let j = i; j < next.length; j++) {
          const v = 0.5 * (next[i][j] + next[j][i])
          if (!Number.isFinite(v)) {
            return { ok: false, error: '提取矩阵包含非有限数值 (NaN/Inf)' }
          }
          next[i][j] = v
          next[j][i] = v
        }
      }
      runtime.synthEpoch.invalidate()
      invalidateLocalSensitivity()
      set((s) => {
        const nextHydrated = { ...s.hydratedCaches, tapSweep: false, sceneData: false }
        const nextStale = mergeStaleStages(s.staleStages, {
          em: '耦合矩阵已变更',
          hfss: '耦合矩阵已变更',
          debug: '耦合矩阵已变更',
          analysis: '耦合矩阵已变更',
        })
        const nextDismissed = mergeDismissedStaleStages(s.dismissedStaleStages, {
          em: false,
          hfss: false,
          debug: false,
          analysis: false,
        })
        const lastEntry = s.history[s.historyIndex]
        if (lastEntry && !isMatrixModified(next, lastEntry.matrix)) {
          return {
            activeMatrix: next,
            isSynthesizing: false,
            localSensitivity: null,
            localSensitivityLoading: false,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            planarAsmConverged: null,
            hydratedCaches: nextHydrated,
            staleStages: nextStale,
            dismissedStaleStages: nextDismissed,
          }
        }
        const histPatch = appendHistoryEntry(s.history, s.historyIndex, {
          matrix: cloneMatrix(next),
          golden: goldenResult,
        })
        return {
          activeMatrix: next,
          isSynthesizing: false,
          localSensitivity: null,
          localSensitivityLoading: false,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          ...histPatch,
          hydratedCaches: nextHydrated,
          staleStages: nextStale,
          dismissedStaleStages: nextDismissed,
        }
      })
      runtime.triggerLiveSim(next)
      return { ok: true }
    },

    commitHistorySnapshot: () => {
      const { activeMatrix, goldenResult, history, historyIndex } = get()
      if (!activeMatrix || !goldenResult) return
      const prev = history[historyIndex]
      // Avoid duplicate no-op undo entries (#L6)
      if (prev && !isMatrixModified(activeMatrix, prev.matrix)) return
      const histPatch = appendHistoryEntry(history, historyIndex, {
        matrix: cloneMatrix(activeMatrix),
        golden: goldenResult,
      })
      set(histPatch)
    },

    resetToGolden: () => {
      const { goldenResult, activeMatrix } = get()
      if (!goldenResult) return
      const mat = cloneMatrix(goldenResult.matrix)
      if (activeMatrix && !isMatrixModified(activeMatrix, mat)) return
      runtime.synthEpoch.invalidate()
      invalidateLocalSensitivity()
      set((s) => {
        const histPatch = appendHistoryEntry(s.history, s.historyIndex, {
          matrix: cloneMatrix(mat),
          golden: goldenResult,
        })
        return {
          activeMatrix: mat,
          isSynthesizing: false,
          localSensitivity: null,
          localSensitivityLoading: false,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          ...histPatch,
          hydratedCaches: { ...s.hydratedCaches, tapSweep: false, sceneData: false },
          staleStages: mergeStaleStages(s.staleStages, {
            em: '耦合矩阵已变更',
            hfss: '耦合矩阵已变更',
            debug: '耦合矩阵已变更',
            analysis: '耦合矩阵已变更',
          }),
          dismissedStaleStages: {
            ...s.dismissedStaleStages,
            em: false,
            hfss: false,
            debug: false,
            analysis: false,
          },
        }
      })
      runtime.triggerLiveSim(mat)
    },

    undo: () => {
      const { history, historyIndex, goldenResult, pinnedCells, selectedCell } = get()
      if (historyIndex <= 0) return
      runtime.synthEpoch.invalidate()
      invalidateLocalSensitivity()
      const nextIdx = historyIndex - 1
      const entry = history[nextIdx]
      const mat = cloneMatrix(entry.matrix)
      const topoChanged =
        goldenResult?.topology !== entry.golden.topology ||
        goldenResult?.order !== entry.golden.order

      const pinPatch = topoChanged
        ? reconcilePinsAndSelection(
            mat,
            entry.golden.order,
            pinnedCells,
            selectedCell,
            'topology_change',
          )
        : {}

      set((s) => {
        const nextSpecPatch: Partial<FilterSpec> = {}
        if (
          topoChanged &&
          isValidTopologyKind(entry.golden.topology) &&
          s.spec.topology !== entry.golden.topology
        ) {
          nextSpecPatch.topology = entry.golden.topology
        }
        if (s.spec.order !== entry.golden.order) {
          nextSpecPatch.order = entry.golden.order
        }
        runtime.invalidateReliabilityAnalyses()
        return {
          ...(Object.keys(nextSpecPatch).length > 0 ? { spec: { ...s.spec, ...nextSpecPatch } } : {}),
          orderExcursionMemory: null,
          activeMatrix: mat,
          isSynthesizing: false,
          localSensitivity: null,
          localSensitivityLoading: false,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          goldenResult: entry.golden,
          historyIndex: nextIdx,
          hydratedCaches: {
            ...s.hydratedCaches,
            unitSim: topoChanged ? false : s.hydratedCaches.unitSim,
            tapSweep: false,
            sceneData: false,
          },
          ...(topoChanged
            ? {
                emSmData: null,
                emSmDataOriginSig: null,
                emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
                emLiveTuneOverridesOriginSig: null,
                cmeAppliedIndices: [],
                cmeRecommendedDepths: {},
                hoveredResonatorIdx: null,
                tuningTimeline: [],
                activeTimelineId: null,
              }
            : {}),
          topologyMismatch: null,
          staleStages: mergeStaleStages(s.staleStages, {
            em: '耦合矩阵已变更',
            hfss: '耦合矩阵已变更',
            debug: '耦合矩阵已变更',
            analysis: '耦合矩阵已变更',
          }),
          dismissedStaleStages: {
            ...s.dismissedStaleStages,
            em: false,
            hfss: false,
            debug: false,
            analysis: false,
          },
          ...pinPatch,
        }
      })
      runtime.triggerLiveSim(mat)
    },

    redo: () => {
      const { history, historyIndex, goldenResult, pinnedCells, selectedCell } = get()
      if (historyIndex >= history.length - 1) return
      runtime.synthEpoch.invalidate()
      invalidateLocalSensitivity()
      const nextIdx = historyIndex + 1
      const entry = history[nextIdx]
      const mat = cloneMatrix(entry.matrix)
      const topoChanged =
        goldenResult?.topology !== entry.golden.topology ||
        goldenResult?.order !== entry.golden.order

      const pinPatch = topoChanged
        ? reconcilePinsAndSelection(
            mat,
            entry.golden.order,
            pinnedCells,
            selectedCell,
            'topology_change',
          )
        : {}

      set((s) => {
        const nextSpecPatch: Partial<FilterSpec> = {}
        if (
          topoChanged &&
          isValidTopologyKind(entry.golden.topology) &&
          s.spec.topology !== entry.golden.topology
        ) {
          nextSpecPatch.topology = entry.golden.topology
        }
        if (s.spec.order !== entry.golden.order) {
          nextSpecPatch.order = entry.golden.order
        }
        runtime.invalidateReliabilityAnalyses()
        return {
          ...(Object.keys(nextSpecPatch).length > 0 ? { spec: { ...s.spec, ...nextSpecPatch } } : {}),
          orderExcursionMemory: null,
          activeMatrix: mat,
          isSynthesizing: false,
          localSensitivity: null,
          localSensitivityLoading: false,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          goldenResult: entry.golden,
          historyIndex: nextIdx,
          hydratedCaches: {
            ...s.hydratedCaches,
            unitSim: topoChanged ? false : s.hydratedCaches.unitSim,
            tapSweep: false,
            sceneData: false,
          },
          ...(topoChanged
            ? {
                emSmData: null,
                emSmDataOriginSig: null,
                emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
                emLiveTuneOverridesOriginSig: null,
                cmeAppliedIndices: [],
                cmeRecommendedDepths: {},
                hoveredResonatorIdx: null,
                tuningTimeline: [],
                activeTimelineId: null,
              }
            : {}),
          topologyMismatch: null,
          staleStages: mergeStaleStages(s.staleStages, {
            em: '耦合矩阵已变更',
            hfss: '耦合矩阵已变更',
            debug: '耦合矩阵已变更',
            analysis: '耦合矩阵已变更',
          }),
          dismissedStaleStages: {
            ...s.dismissedStaleStages,
            em: false,
            hfss: false,
            debug: false,
            analysis: false,
          },
          ...pinPatch,
        }
      })
      runtime.triggerLiveSim(mat)
    },
  }
}
