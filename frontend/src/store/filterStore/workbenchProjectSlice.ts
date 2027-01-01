/**
 * Stage 4/5 CME/CAT/reliability/delivery, UI navigation/theme,
 * stale-stage tracking, design snapshots, and project lifecycle slice.
 */

import { isTauriRuntime, refreshTauriBackendConfig } from '../../lib/apiBase'
import { postJsonEnvelope } from '../../lib/apiClient'
import { waitForBackendHealth } from '../../lib/backendRetry'
import { downloadTextBlob } from '../../lib/download'
import {
  buildCircularWaveguidePayload,
  buildPlanarOrWaveguideBasePayload,
  buildPlanarOrWaveguideExportPayload,
  isPlanarLpfKind,
} from '../../lib/payloads/planarAndWaveguidePayload'
import { tuneWsClient } from '../../lib/wsClient'
import {
  DEFAULT_SPEC_MODE_BY_STAGE,
  EMPTY_DISMISSED_STALE_STAGES,
  EMPTY_STALE_STAGES,
  MAX_SNAPSHOTS,
  createCatSessionBadge,
  createSnapshotCurve,
  computeDesignFingerprint,
  currentExportMatrix,
  formatSnapshotMetaShort,
  isOriginSigFresh,
} from './helpers'
import {
  STAGE_DEFAULT_TAB,
  TAB_TO_STAGE,
  type ActivePlotTab,
  type BenchSignalSource,
  type BenchmarkCase,
  type FilterStoreGet,
  type FilterStoreRuntime,
  type FilterStoreSet,
  type FilterWorkbenchState,
  type HealthResponse,
  type SpecPanelMode,
  type ToastItem,
  type UiSurface,
  type UiTheme,
  type WorkflowStage,
} from './types'

function readInitialUiTheme(): UiTheme {
  try {
    const saved = window.localStorage.getItem('rf_ui_theme')
    return saved === 'light' ? 'light' : 'dark'
  } catch {
    return 'dark'
  }
}

function readInitialUiSurface(): UiSurface {
  try {
    const saved = window.localStorage.getItem('rf_ui_surface')
    return saved === 'classic' ? 'classic' : 'liquid-glass'
  } catch {
    return 'liquid-glass'
  }
}

async function downloadCircularFile(
  kind: 'step' | 'dxf' | 'bom_md' | 'bom_csv',
  state: FilterWorkbenchState,
) {
  const { spec, cavityConfig, activeMatrix } = state
  const request = buildCircularWaveguidePayload(spec, activeMatrix, cavityConfig)
  const base = 'circular_wg_te111_N' + request.order
  if (kind === 'step' || kind === 'dxf') {
    const { data } = await postJsonEnvelope<{ export_content: string }>(
      '/api/v1/dimension/waveguide',
      { ...request, export_fmt: kind },
      { timeoutMs: 45_000, fallbackError: '圆波导图纸导出失败' },
    )
    if (!data.export_content?.trim()) throw new Error('圆波导图纸为空')
    const filename = base + '.' + kind
    downloadTextBlob(filename, data.export_content, 'application/' + kind + ';charset=utf-8')
    state.notify('success', `已导出 ${filename}`)
    return
  }
  const { mode: _mode, material, ...geometry } = request
  const { data } = await postJsonEnvelope<{ markdown: string; csv: string }>(
    '/api/v1/em/geometry/bom',
    { ...geometry, filter_kind: 'waveguide_circular', housing_material: material },
    { timeoutMs: 45_000, fallbackError: '圆波导加工清单生成失败' },
  )
  const csv = kind === 'bom_csv'
  const content = csv ? data.csv : data.markdown
  if (!content?.trim()) throw new Error('圆波导加工清单为空')
  const filename = base + (csv ? '_dimensions.csv' : '_bom.md')
  downloadTextBlob(
    filename,
    content,
    csv ? 'text/csv;charset=utf-8' : 'text/markdown;charset=utf-8',
  )
  state.notify('success', `已导出 ${filename}`)
}

async function downloadRectangularWgFile(
  kind: 'step' | 'dxf' | 'bom_md' | 'bom_csv',
  state: FilterWorkbenchState,
) {
  const { spec, cavityConfig, activeMatrix, planarAsmConverged } = state
  const freshPlanarAsmConverged = isOriginSigFresh(
    state.planarAsmConvergedOriginSig,
    computeDesignFingerprint(spec, activeMatrix),
  )
    ? planarAsmConverged
    : null
  const { payload } = buildPlanarOrWaveguideExportPayload({
    cavityConfig,
    spec,
    refMatrix: activeMatrix,
    planarAsmConverged: freshPlanarAsmConverged,
    fmt: kind === 'step' || kind === 'dxf' ? kind : 'step',
  })
  const order = activeMatrix && activeMatrix.length >= 3 ? activeMatrix.length - 2 : spec.order
  if (kind === 'step' || kind === 'dxf') {
    const { data } = await postJsonEnvelope<{ filename?: string; content?: string }>(
      '/api/v1/em/geometry/export',
      payload,
      { timeoutMs: 45_000, fallbackError: `矩形波导 .${kind} 导出失败` },
    )
    if (!data.content?.trim()) throw new Error(`矩形波导 .${kind} 返回内容为空`)
    const filename = data.filename || `waveguide_iris_N${order}.${kind}`
    downloadTextBlob(filename, data.content, 'text/plain;charset=utf-8')
    state.notify('success', `已导出 ${filename}`)
    return
  }
  const { data } = await postJsonEnvelope<{ markdown?: string; csv?: string }>(
    '/api/v1/em/geometry/bom',
    payload,
    { timeoutMs: 45_000, fallbackError: '矩形波导加工清单生成失败' },
  )
  const csv = kind === 'bom_csv'
  const content = csv ? data.csv : data.markdown
  if (!content?.trim()) throw new Error('矩形波导加工清单为空')
  const filename = `RF_Filter_N${order}_WG_CNC_BOM.${csv ? 'csv' : 'md'}`
  downloadTextBlob(
    filename,
    content,
    csv ? 'text/csv;charset=utf-8' : 'text/markdown;charset=utf-8',
  )
  state.notify('success', `已导出 ${filename}`)
}

export function createWorkbenchProjectSlice(
  set: FilterStoreSet,
  get: FilterStoreGet,
  runtime: FilterStoreRuntime,
): Pick<
  FilterWorkbenchState,
  | 'circularExportBusy'
  | 'wgExportBusy'
  | 'health'
  | 'benchmarks'
  | 'activeStage'
  | 'activeTab'
  | 'lastTabByStage'
  | 'specCollapsed'
  | 'specModeByStage'
  | 'specPeekOpen'
  | 'catSessionBadge'
  | 'plotMarkers'
  | 'benchSource'
  | 'theme'
  | 'uiSurface'
  | 'catSessionData'
  | 'catSessionDataOriginSig'
  | 'cmeS2pText'
  | 'cmeSourceLabel'
  | 'cmeResultData'
  | 'cmeResultDataOriginSig'
  | 'currentProjectId'
  | 'managedProjects'
  | 'cmeAppliedIndices'
  | 'cmeRecommendedDepths'
  | 'coTuneSplitOpen'
  | 'zenFocusMode'
  | 'commandPaletteOpen'
  | 'exportCenterOpen'
  | 'pendingExportAction'
  | 'tuningTimeline'
  | 'activeTimelineId'
  | 'staleStages'
  | 'dismissedStaleStages'
  | 'hfssDrawerOpen'
  | 'hfssPillStatus'
  | 'pendingHfssAction'
  | 'pendingCmePull'
  | 'toasts'
  | 'notifications'
  | 'notifSeq'
  | 'lastSeenNotifSeq'
  | 'projectImportNonce'
  | 'snapshots'
  | 'timeDomain'
  | 'monteCarlo'
  | 'powerHandling'
  | 'thermalDrift'
  | 'reliabilitySubMode'
  | 'recentTasks'
  | 'isAnalyzing'
  | 'error'
  | 'init'
  | 'reconnectBackend'
  | 'setActiveStage'
  | 'setActiveTab'
  | 'toggleSpecCollapsed'
  | 'setSpecPeekOpen'
  | 'notify'
  | 'dismissToast'
  | 'clearNotifications'
  | 'markNotificationsSeen'
  | 'clearError'
  | 'clearCmeAppliedIndices'
  | 'setCmeRecommendedDepths'
  | 'setCoTuneSplitOpen'
  | 'toggleZenFocusMode'
  | 'setZenFocusMode'
  | 'setCommandPaletteOpen'
  | 'setExportCenterOpen'
  | 'triggerEmExport'
  | 'clearPendingExportAction'
  | 'setCatSessionBadge'
  | 'setPlotMarkers'
  | 'setBenchSource'
  | 'toggleTheme'
  | 'setUiSurface'
  | 'toggleUiSurface'
  | 'setReliabilitySubMode'
  | 'addSnapshot'
  | 'removeSnapshot'
  | 'clearSnapshots'
  | 'exportTouchstone'
  | 'setCatSessionData'
  | 'setCmeState'
> {
  return {
    circularExportBusy: false,
    wgExportBusy: false,
    health: null,
    benchmarks: [],
    activeStage: 'synth',
    activeTab: 'sparam',
    lastTabByStage: { ...STAGE_DEFAULT_TAB },
    specCollapsed: false,
    specModeByStage: { ...DEFAULT_SPEC_MODE_BY_STAGE },
    specPeekOpen: false,
    catSessionBadge: null,
    plotMarkers: [],
    benchSource: 'hfss_com',
    theme: readInitialUiTheme(),
    uiSurface: readInitialUiSurface(),
    catSessionData: null,
    catSessionDataOriginSig: null,
    cmeS2pText: '',
    cmeSourceLabel: '未加载 .s2p',
    cmeResultData: null,
    cmeResultDataOriginSig: null,
    currentProjectId: null,
    managedProjects: [],
    cmeAppliedIndices: [],
    cmeRecommendedDepths: {},
    coTuneSplitOpen: false,
    zenFocusMode: false,
    commandPaletteOpen: false,
    exportCenterOpen: false,
    pendingExportAction: null,
    tuningTimeline: [],
    activeTimelineId: null,
    staleStages: { ...EMPTY_STALE_STAGES },
    dismissedStaleStages: { ...EMPTY_DISMISSED_STALE_STAGES },
    hfssDrawerOpen: false,
    hfssPillStatus: null,
    pendingHfssAction: null,
    pendingCmePull: null,
    toasts: [],
    notifications: [],
    notifSeq: 0,
    lastSeenNotifSeq: 0,
    projectImportNonce: 0,
    snapshots: [],
    timeDomain: null,
    monteCarlo: null,
    powerHandling: null,
    thermalDrift: null,
    reliabilitySubMode: 'mc',
    recentTasks: [],
    isAnalyzing: false,
    error: null,

    init: async (opts) => {
      const tauriMode = isTauriRuntime()
      try {
        if (tauriMode) {
          await refreshTauriBackendConfig()
        }
        const { health, benchmarks } = await waitForBackendHealth(fetch, {
          maxAttempts: tauriMode ? 24 : 8,
          initialDelayMs: 250,
          maxDelayMs: 1500,
        })
        if (health) set({ health: health as HealthResponse, error: null })
        if (benchmarks) set({ benchmarks: benchmarks as BenchmarkCase[] })
      } catch {
        const msg = '无法连接后端引擎 (127.0.0.1:8000)，请点击底部状态栏「重连后端」或检查本地服务。'
        set({ error: msg })
        get().notify('error', msg)
        return
      }

      // Connect real-time tuning WS AFTER backend health handshake succeeds (avoids cold-start socket races)
      tuneWsClient.connect({
        onStatus: (connected) => set({ wsConnected: connected }),
        onPong: (rttMs) => set({ wsLatencyMs: rttMs }),
        onResponse: (resp, elapsedMs, rttMs, reqEpoch) => {
          if (reqEpoch !== undefined && !runtime.simEpoch.isCurrent(reqEpoch)) {
            return
          }
          set({ response: resp, lastSimMs: elapsedMs, wsLatencyMs: rttMs })
        },
        onError: (detail, reqEpoch) => {
          if (reqEpoch !== undefined && !runtime.simEpoch.isCurrent(reqEpoch)) {
            return
          }
          set({ error: detail })
          get().notify('error', detail)
        },
        onSendDropped: (droppedReq) => {
          if (droppedReq.req_epoch !== undefined && !runtime.simEpoch.isCurrent(droppedReq.req_epoch)) {
            return
          }
          runtime.scheduleHttpFallbackSim(droppedReq.req_epoch ?? runtime.simEpoch.next(), {
            matrix: droppedReq.matrix,
            filter_type: droppedReq.filter_type,
            center_freq_mhz: droppedReq.center_freq_mhz,
            bandwidth_mhz: droppedReq.bandwidth_mhz,
            num_points: droppedReq.num_points,
            span_factor: droppedReq.span_factor,
            unloaded_q: droppedReq.unloaded_q,
          })
        },
      })

      const preserveState = Boolean(
        opts?.preserveExistingState &&
          (get().activeMatrix !== null || isPlanarLpfKind(get().cavityConfig.filterKind)),
      )
      if (preserveState) {
        await Promise.all([get().loadRecentTasks(), get().fetchManagedProjects()])
        const mat = get().activeMatrix
        if (mat) {
          runtime.triggerLiveSim(mat)
        }
      } else {
        await Promise.all([
          get().synthesize(),
          get().loadRecentTasks(),
          get().fetchManagedProjects(),
        ])
      }
    },

    reconnectBackend: async () => {
      set({ error: null })
      tuneWsClient.disconnect()
      await refreshTauriBackendConfig()
      await get().init({ preserveExistingState: true })
    },

    setActiveStage: (stage) =>
      set((s) => ({
        activeStage: stage,
        activeTab:
          stage === 'hfss'
            ? 'em_3d'
            : stage === 'em'
              ? s.cavityConfig.filterKind === 'waveguide_iris'
                ? 'dimension'
                : 'em_3d'
              : (s.lastTabByStage[stage] ?? STAGE_DEFAULT_TAB[stage]),
        specCollapsed: s.specModeByStage[stage] === 'rail',
        specPeekOpen: false,
        coTuneSplitOpen: false,
        ...(stage === 'hfss' ? { hfssDrawerOpen: false } : {}),
      })),
    setActiveTab: (tab) =>
      set((s) => {
        if (tab === 'time_domain') {
          return {
            activeStage: 'analysis',
            activeTab: 'reliability',
            reliabilitySubMode: 'tdr',
            lastTabByStage: { ...s.lastTabByStage, analysis: 'reliability' },
            specCollapsed: s.specModeByStage.analysis === 'rail',
            specPeekOpen: false,
            coTuneSplitOpen: false,
          }
        }
        const normalizedTab: ActivePlotTab = tab === 'smith' ? 'sparam' : tab
        const stage = TAB_TO_STAGE[normalizedTab]
        const nextBenchSource: BenchSignalSource =
          normalizedTab === 'cat'
            ? 'vna_cat'
            : normalizedTab === 'cme' && s.benchSource === 'vna_cat'
              ? 'hfss_com'
              : s.benchSource
        return {
          activeStage: stage,
          activeTab: normalizedTab,
          benchSource: nextBenchSource,
          lastTabByStage: { ...s.lastTabByStage, [stage]: normalizedTab },
          specCollapsed: s.specModeByStage[stage] === 'rail',
          specPeekOpen: false,
          coTuneSplitOpen: false,
        }
      }),
    toggleSpecCollapsed: () =>
      set((s) => {
        const nextCollapsed = !s.specCollapsed
        const nextMode: SpecPanelMode = nextCollapsed ? 'rail' : 'pinned'
        return {
          specCollapsed: nextCollapsed,
          specPeekOpen: false,
          specModeByStage: {
            ...s.specModeByStage,
            [s.activeStage]: nextMode,
          },
        }
      }),
    setSpecPeekOpen: (open) => set({ specPeekOpen: open }),
    notify: (level, message, detail) => {
      const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
      const item: ToastItem = { id, level, message, detail, ts: Date.now() }
      set((s) => ({
        notifSeq: s.notifSeq + 1,
        toasts: [...s.toasts.slice(-4), item],
        notifications: [...s.notifications.slice(-29), item],
      }))
      const timeoutMs = level === 'error' ? 9500 : level === 'warning' ? 6500 : 4200
      globalThis.setTimeout(() => {
        set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }))
      }, timeoutMs)
    },
    dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
    clearNotifications: () =>
      set((s) => ({
        notifications: [],
        toasts: [],
        lastSeenNotifSeq: s.notifSeq,
      })),
    markNotificationsSeen: () =>
      set((s) => (s.lastSeenNotifSeq === s.notifSeq ? s : { lastSeenNotifSeq: s.notifSeq })),
    clearError: () => set({ error: null }),

    clearCmeAppliedIndices: () => set({ cmeAppliedIndices: [] }),
    setCmeRecommendedDepths: (depths) => set({ cmeRecommendedDepths: depths }),

    setCoTuneSplitOpen: (open) => {
      const cur = get()
      if (
        open &&
        cur.cavityConfig.filterKind === 'waveguide_iris' &&
        cur.cavityConfig.waveguideMode === 'circular'
      ) {
        set({ coTuneSplitOpen: false })
        cur.notify('info', '圆波导 TE111 暂不支持分屏联调', '请直接在阶段 ④ 实测/CAT 全屏界面进行诊断')
        return
      }
      set((s) => ({
        coTuneSplitOpen: open,
        ...(open
          ? {
              activeStage: 'em' as WorkflowStage,
              activeTab: 'em_3d' as ActivePlotTab,
              lastTabByStage: { ...s.lastTabByStage, em: 'em_3d' as ActivePlotTab },
              emWizardStep: 5 as const,
              specCollapsed: true,
              specPeekOpen: false,
            }
          : {
              hfssDrawerOpen: false,
            }),
      }))
    },
    toggleZenFocusMode: () => set((s) => ({ zenFocusMode: !s.zenFocusMode, specPeekOpen: false })),
    setZenFocusMode: (enabled) => set({ zenFocusMode: enabled, specPeekOpen: false }),
    setCommandPaletteOpen: (open) => set({ commandPaletteOpen: open }),
    setExportCenterOpen: (open) => set({ exportCenterOpen: open }),
    triggerEmExport: (kind) => {
      const state = get()
      const { filterKind, waveguideMode } = state.cavityConfig
      if (!isPlanarLpfKind(filterKind) && !currentExportMatrix(state)) {
        state.notify('error', '请先综合当前指标的耦合矩阵')
        return
      }
      const asmReport = kind === 'asm_report_html' || kind === 'asm_report_md'
      if (asmReport && filterKind !== 'coaxial_cavity') {
        state.notify('error', 'Auto-ASM 验收报告适用于同轴腔体，请在导出中心选择设计评审报告')
        return
      }
      if (!asmReport && filterKind === 'waveguide_iris' && waveguideMode === 'circular') {
        if (kind === 'pyaedt') {
          state.notify('error', '圆波导请使用阶段③的 openEMS 或 Palace 仿真入口')
          return
        }
        if (state.circularExportBusy) return
        set({ circularExportBusy: true, pendingExportAction: null })
        void downloadCircularFile(kind, state)
          .catch((error) =>
            state.notify('error', '圆波导导出失败', error instanceof Error ? error.message : String(error)),
          )
          .finally(() => set({ circularExportBusy: false }))
        return
      }
      if (!asmReport && filterKind === 'waveguide_iris' && kind !== 'pyaedt') {
        if (state.wgExportBusy) return
        set({ wgExportBusy: true, pendingExportAction: null })
        void downloadRectangularWgFile(kind, state)
          .catch((error) =>
            state.notify('error', '矩形波导导出失败', error instanceof Error ? error.message : String(error)),
          )
          .finally(() => set({ wgExportBusy: false }))
        return
      }
      set((s) => {
        const needsHfssOrTab3 = kind === 'pyaedt' || asmReport
        const nextStage: WorkflowStage =
          needsHfssOrTab3 ? 'hfss' : s.activeStage === 'em' ? 'em' : 'hfss'
        const emStageTab: ActivePlotTab =
          s.cavityConfig.filterKind === 'waveguide_iris' ? 'dimension' : 'em_3d'
        return {
          exportCenterOpen: false,
          activeStage: nextStage,
          activeTab: 'em_3d',
          lastTabByStage: { ...s.lastTabByStage, em: emStageTab, hfss: 'em_3d' },
          specCollapsed: s.specModeByStage[nextStage] === 'rail',
          specPeekOpen: false,
          coTuneSplitOpen: false,
          hfssDrawerOpen: false,
          emWizardStep:
            s.emWizardStep < 3 || s.emWizardStep === 4 || (needsHfssOrTab3 && s.emWizardStep === 3)
              ? 5
              : s.emWizardStep,
          pendingExportAction: { kind, nonce: Date.now() },
        }
      })
    },
    clearPendingExportAction: () => set({ pendingExportAction: null }),
    setCatSessionBadge: (badge) => set({ catSessionBadge: badge }),
    setPlotMarkers: (markers) =>
      set((s) => ({
        plotMarkers: typeof markers === 'function' ? markers(s.plotMarkers) : markers,
      })),

    setBenchSource: (src) =>
      set((s) => {
        // Preserve Co-Tune Split Desk when CME loads data inside the right pane
        if (s.coTuneSplitOpen && src !== 'vna_cat') {
          return { benchSource: src }
        }
        const nextTab: ActivePlotTab = src === 'vna_cat' ? 'cat' : 'cme'
        return {
          benchSource: src,
          activeStage: 'debug',
          activeTab: nextTab,
          lastTabByStage: { ...s.lastTabByStage, debug: nextTab },
          specCollapsed: s.specModeByStage.debug === 'rail',
          specPeekOpen: false,
          coTuneSplitOpen: false,
        }
      }),
    toggleTheme: () =>
      set((s) => {
        const next: UiTheme = s.theme === 'dark' ? 'light' : 'dark'
        try {
          window.localStorage.setItem('rf_ui_theme', next)
        } catch {
          // Ignore storage errors
        }
        return { theme: next }
      }),
    setUiSurface: (surface) =>
      set(() => {
        try {
          window.localStorage.setItem('rf_ui_surface', surface)
        } catch {
          // Ignore storage errors
        }
        return { uiSurface: surface }
      }),
    toggleUiSurface: () =>
      set((s) => {
        const next: UiSurface = s.uiSurface === 'liquid-glass' ? 'classic' : 'liquid-glass'
        try {
          window.localStorage.setItem('rf_ui_surface', next)
        } catch {
          // Ignore storage errors
        }
        return { uiSurface: next }
      }),

    setReliabilitySubMode: (mode) => set({ reliabilitySubMode: mode }),

    addSnapshot: (label) => {
      const { response, snapshots, spec, isSynthesizing, staleStages, notify } = get()
      if (isSynthesizing) {
        notify(
          'warning',
          '正在综合中，暂不能保存曲线快照',
          '请等待综合完成并确认曲线为当前设计结果后再打快照',
        )
        return
      }
      if (staleStages.synth) {
        notify(
          'warning',
          '当前综合结果已过期，无法保存曲线快照',
          `${staleStages.synth}；请先重新综合生成最新曲线`,
        )
        return
      }
      if (!response) {
        notify('info', '尚无可快照的频响曲线', '请先运行综合生成 S11/S21 曲线')
        return
      }
      if (snapshots.length >= MAX_SNAPSHOTS) {
        notify(
          'warning',
          `快照已达上限 (${MAX_SNAPSHOTS})`,
          '请在「快照管理」中删除旧快照或一键清空后再保存新快照',
        )
        return
      }
      const idx = snapshots.length
      const snap = createSnapshotCurve(response, spec, idx, label)
      set({ snapshots: [...snapshots, snap] })
      notify(
        'success',
        `已保存曲线快照: ${snap.label}`,
        snap.specMeta ? formatSnapshotMetaShort(snap.specMeta) : undefined,
      )
    },

    removeSnapshot: (id) =>
      set((s) => ({ snapshots: s.snapshots.filter((sn) => sn.id !== id) })),

    clearSnapshots: () => set({ snapshots: [] }),

    exportTouchstone: async () => {
      const state = get()
      const { spec, numPoints, spanFactor, cavityConfig } = state
      const activeMatrix = currentExportMatrix(state)
      try {
        if (isPlanarLpfKind(cavityConfig.filterKind)) {
          const geometry = buildPlanarOrWaveguideBasePayload({ spec, cavityConfig, refMatrix: null })
          const { data } = await postJsonEnvelope<{ filename: string; content: string }>(
            '/api/v1/export/planar-lpf-s2p?name=' + encodeURIComponent(spec.name || 'filter'),
            geometry,
            { timeoutMs: 30_000, fallbackError: '低通 Touchstone 导出失败' },
          )
          downloadTextBlob(data.filename, data.content)
          return true
        }
        if (!activeMatrix) {
          state.notify('error', '请先综合当前指标的耦合矩阵')
          return false
        }
        const { data } = await postJsonEnvelope<{ filename: string; content: string }>(
          '/api/v1/export/touchstone',
          {
            matrix: activeMatrix,
            filter_type: spec.filter_type,
            center_freq_mhz: spec.center_freq_mhz,
            bandwidth_mhz: spec.bandwidth_mhz,
            num_points: numPoints,
            span_factor: spanFactor,
            unloaded_q: spec.unloaded_q,
            name: spec.name,
            fmt: 'ri',
          },
          { timeoutMs: 30_000, fallbackError: 'Touchstone 导出失败' },
        )
        if (!data) return false
        downloadTextBlob(data.filename, data.content, 'text/plain;charset=utf-8')
        return true
      } catch (err) {
        get().notify('error', 'Touchstone 导出失败', err instanceof Error ? err.message : String(err))
        return false
      }
    },

    setCatSessionData: (data) =>
      set((s) => ({
        catSessionData: data,
        catSessionBadge: createCatSessionBadge(data),
        catSessionDataOriginSig: data
          ? computeDesignFingerprint(s.spec, s.activeMatrix)
          : null,
      })),

    setCmeState: (patch) =>
      set((s) => ({
        cmeS2pText: patch.s2pText !== undefined ? patch.s2pText : s.cmeS2pText,
        cmeSourceLabel: patch.sourceLabel !== undefined ? patch.sourceLabel : s.cmeSourceLabel,
        cmeResultData: patch.result !== undefined ? patch.result : s.cmeResultData,
        ...(patch.result !== undefined
          ? {
              cmeResultDataOriginSig: patch.result
                ? computeDesignFingerprint(s.spec, s.activeMatrix)
                : null,
            }
          : {}),
      })),
  }
}
