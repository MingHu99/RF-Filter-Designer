/**
 * Central Zustand workbench store managing specs, live tuned matrix,
 * snapshots, undo/redo history (with topology context), analysis results,
 * and backend sync.
 */

import { create } from 'zustand'
import {
  deriveDefaultMasks,
  isMatrixModified,
  normalizeCell,
  reconcilePinsAndSelection,
  sameCell,
} from '../lib/rfMetrics'
import {
  EpochGuard,
  SingleFlightCoalescer,
  type PlanarAsmConvergedState,
} from '../lib/requestEpoch'
import { isTauriRuntime, refreshTauriBackendConfig } from '../lib/apiBase'
import { postJsonEnvelope } from '../lib/apiClient'
import { waitForBackendHealth } from '../lib/backendRetry'
import { downloadTextBlob } from '../lib/download'
import {
  buildCircularWaveguidePayload,
  buildPlanarOrWaveguideBasePayload,
  buildPlanarOrWaveguideExportPayload,
  isPlanarLpfKind,
} from '../lib/payloads/planarAndWaveguidePayload'
import {
  EMPTY_WAVE3_FAMILY_DATA,
  type Wave3FamilyData,
} from '../lib/wave3FamilyPersistence'
import { tuneWsClient } from '../lib/wsClient'
import type {
  ApiEnvelope,
  BenchmarkCase,
  CouplingMatrixResult,
  Diagnostics,
  DiplexerConfig,
  FilterSpec,
  FrequencyResponse,
  HealthResponse,
  ManagedProjectSummary,
  MonteCarloData,
  PlotMarker,
  PolynomialSummary,
  PowerHandlingData,
  SnapshotCurve,
  SpecMaskRule,
  SynthesizeResponseData,
  TaskSummary,
  ThermalDriftData,
  TimeDomainData,
  TopologyKind,
} from '../types/filter'

import {
  type CavityConfig,
  type CavityCrossSection,
  type CavityDesignConfig,
  type CavityMetalMaterial,
  type ChannelMode,
  type CrossCouplingStyle,
  DEFAULT_CAVITY_CONFIG,
  EMPTY_LIVE_TUNE_OVERRIDES,
  type EmLiveTuneOverrides,
  type FeedthroughDielectric,
  type FeedthroughPreset,
  type FilterKindOption,
  type MicrostripFeedModeOption,
  type PcbProcessTierOption,
  type PortMountFace,
  type PortTapStyle,
  type PostCrossSection,
  type ResonatorPostStyle,
  type ScrewMetalMaterial,
  type SiwCavityShapeOption,
  type SiwFeedTypeOption,
  type SpecPanelMode,
  type TapConnectionStyle,
  type ToastItem,
  type ToastLevel,
  type TopDielectricPreset,
  type TuningRoundSnapshot,
  buildResetCavityConfigFromSpec,
  clampCavityConfig,
} from './cavityInvariants'
import { createProjectPersistenceSlice } from './slices/projectPersistenceSlice'
import { createReliabilitySlice } from './slices/reliabilitySlice'
import { createTuningTimelineSlice } from './slices/tuningTimelineSlice'

export type {
  CavityConfig,
  CavityCrossSection,
  CavityDesignConfig,
  CavityMetalMaterial,
  ChannelMode,
  CrossCouplingStyle,
  EmLiveTuneOverrides,
  FeedthroughDielectric,
  FeedthroughPreset,
  FilterKindOption,
  MicrostripFeedModeOption,
  PcbProcessTierOption,
  PortMountFace,
  PortTapStyle,
  PostCrossSection,
  ResonatorPostStyle,
  ScrewMetalMaterial,
  SiwCavityShapeOption,
  SiwFeedTypeOption,
  SpecPanelMode,
  TapConnectionStyle,
  ToastItem,
  ToastLevel,
  TopDielectricPreset,
  TuningRoundSnapshot,
}

const MAX_HISTORY_ENTRIES = 60

function appendHistoryEntry(
  history: MatrixHistoryEntry[],
  historyIndex: number,
  entry: MatrixHistoryEntry,
): { history: MatrixHistoryEntry[]; historyIndex: number } {
  const next = history.slice(0, historyIndex + 1)
  next.push(entry)
  if (next.length > MAX_HISTORY_ENTRIES) {
    next.splice(0, next.length - MAX_HISTORY_ENTRIES)
  }
  return { history: next, historyIndex: next.length - 1 }
}

const SNAPSHOT_COLORS = ['#f472b6', '#a78bfa', '#34d399', '#fbbf24', '#fb7185']

const DEFAULT_SPEC: FilterSpec = {
  name: '4-2 Symmetric CQ Filter',
  filter_type: 'bandpass',
  prototype: 'generalized_chebyshev',
  order: 4,
  return_loss_db: 20.0,
  stopband_attenuation_db: 60.0,
  center_freq_mhz: 2400.0,
  bandwidth_mhz: 100.0,
  unloaded_q: null,
  transmission_zeros: [
    { real: 0.0, imag: -1.5 },
    { real: 0.0, imag: 1.5 },
  ],
  topology: 'cq',
}

const DEFAULT_MASKS: SpecMaskRule[] = deriveDefaultMasks(DEFAULT_SPEC)

function cloneMatrix(m: number[][]): number[][] {
  return m.map((row) => [...row])
}

const VALID_TOPOLOGY_KINDS = new Set<TopologyKind>([
  'folded',
  'inline',
  'ct',
  'cq',
  'box',
  'extended_box',
  'cul_de_sac',
  'custom',
])

export function isValidTopologyKind(val: string | undefined | null): val is TopologyKind {
  return typeof val === 'string' && VALID_TOPOLOGY_KINDS.has(val as TopologyKind)
}

export interface SynthTopologyConstraint {
  code: 'tz_exceeds_order' | 'box_order' | 'extended_box_order' | 'cq_order' | 'cul_de_sac_order'
  label: string
  minOrder?: number
  evenOnly?: boolean
  suggestedOrder?: number
  message: string
}

export function validateSynthSpecPreflight(spec: FilterSpec): SynthTopologyConstraint | null {
  if (spec.topology === 'box' && (spec.order < 4 || spec.order % 2 !== 0)) {
    const suggestedOrder = Math.min(
      16,
      Math.max(4, spec.order % 2 === 0 ? spec.order : spec.order + 1),
    )
    return {
      code: 'box_order',
      label: 'Box 盒型',
      minOrder: 4,
      evenOnly: true,
      suggestedOrder,
      message: `Box 盒型拓扑要求偶数阶 N ≥ 4（当前 N=${spec.order} 不支持）`,
    }
  }
  if (spec.topology === 'extended_box' && (spec.order < 6 || spec.order % 2 !== 0)) {
    const suggestedOrder = Math.min(
      16,
      Math.max(6, spec.order % 2 === 0 ? spec.order : spec.order + 1),
    )
    return {
      code: 'extended_box_order',
      label: 'Ext. Box',
      minOrder: 6,
      evenOnly: true,
      suggestedOrder,
      message: `Ext. Box 拓扑要求偶数阶 N ≥ 6（当前 N=${spec.order} 不支持）`,
    }
  }
  if (spec.topology === 'cq' && spec.order < 4) {
    return {
      code: 'cq_order',
      label: 'CQ 四元组',
      minOrder: 4,
      evenOnly: false,
      suggestedOrder: 4,
      message: `CQ 四元组拓扑要求阶数 N ≥ 4（当前 N=${spec.order} 不支持）`,
    }
  }
  if (spec.topology === 'cul_de_sac' && (spec.order < 4 || spec.order % 2 !== 0)) {
    const suggestedOrder = Math.min(
      16,
      Math.max(4, spec.order % 2 === 0 ? spec.order : spec.order + 1),
    )
    return {
      code: 'cul_de_sac_order',
      label: 'Cul-de-Sac',
      minOrder: 4,
      evenOnly: true,
      suggestedOrder,
      message: `Cul-de-Sac 拓扑要求偶数阶 N ≥ 4（当前 N=${spec.order} 不支持）`,
    }
  }
  if (spec.transmission_zeros.length > spec.order) {
    return {
      code: 'tz_exceeds_order',
      label: '传输零点超限',
      message: `传输零点数 (${spec.transmission_zeros.length}) 超过滤波器阶数 N=${spec.order}，请移除多余零点或提高阶数`,
    }
  }
  return null
}


export type WorkflowStage = 'synth' | 'em' | 'hfss' | 'debug' | 'analysis'

export type ReliabilitySubMode = 'tdr' | 'mc' | 'sensitivity' | 'spurious' | 'power' | 'thermal'

export type NonCoaxialDimMode = 'microstrip' | 'lpf' | 'waveguide'

export type PhysViewportMode = 'assembly3d' | 'lid_bore' | 'k_cal'

export type BenchSignalSource = 'vna_cat' | 'hfss_com' | 's2p_file' | 'synth_noise'

export type UiTheme = 'dark' | 'light'

export type UiSurface = 'liquid-glass' | 'classic'

export type EmExportActionKind =
  | 'step'
  | 'dxf'
  | 'pyaedt'
  | 'bom_md'
  | 'bom_csv'
  | 'asm_report_html'
  | 'asm_report_md'

export type ActivePlotTab =
  | 'sparam'
  | 'gd_phase'
  | 'smith'
  | 'pole_zero'
  | 'time_domain'
  | 'reliability'
  | 'dimension'
  | 'diplexer'
  | 'cme'
  | 'em_3d'
  | 'cat'

export const TAB_TO_STAGE: Record<ActivePlotTab, WorkflowStage> = {
  sparam: 'synth',
  gd_phase: 'synth',
  smith: 'synth',
  pole_zero: 'synth',
  diplexer: 'synth',
  dimension: 'em',
  em_3d: 'em',
  cme: 'debug',
  cat: 'debug',
  time_domain: 'analysis',
  reliability: 'analysis',
}

export const STAGE_DEFAULT_TAB: Record<WorkflowStage, ActivePlotTab> = {
  synth: 'sparam',
  em: 'em_3d',
  hfss: 'em_3d',
  debug: 'cme',
  analysis: 'reliability',
}

export interface CatSessionBadge {
  sessionId: string
  step: number
  converged: boolean
  rlDb: number
}

export interface MatrixHistoryEntry {
  matrix: number[][]
  golden: CouplingMatrixResult
}


const EMPTY_STALE_STAGES: Record<WorkflowStage, string | null> = {
  synth: null,
  em: null,
  hfss: null,
  debug: null,
  analysis: null,
}

const DEFAULT_SPEC_MODE_BY_STAGE: Record<WorkflowStage, SpecPanelMode> = {
  synth: 'pinned',
  em: 'rail',
  hfss: 'rail',
  debug: 'rail',
  analysis: 'rail',
}


export function currentExportMatrix(state: FilterWorkbenchState) {
  if (state.staleStages.synth || state.isSynthesizing) return null
  return state.activeMatrix?.length === state.spec.order + 2 ? state.activeMatrix : null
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
  const { payload } = buildPlanarOrWaveguideExportPayload({
    cavityConfig,
    spec,
    refMatrix: activeMatrix,
    planarAsmConverged,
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

export interface FilterWorkbenchState {
  circularExportBusy: boolean
  wgExportBusy: boolean
  coaxAutoAsmSummary: { jobId: string; originSig: string } | null
  health: HealthResponse | null
  benchmarks: BenchmarkCase[]
  spec: FilterSpec
  numPoints: number
  spanFactor: number
  masks: SpecMaskRule[]
  masksCustomized: boolean

  synthesizedBaseline: CouplingMatrixResult | null
  goldenResult: CouplingMatrixResult | null
  activeMatrix: number[][] | null
  customTopologyMask: boolean[][] | null
  polynomials: PolynomialSummary | null
  response: FrequencyResponse | null
  diagnostics: Diagnostics | null

  selectedCell: [number, number] | null
  hoveredCell: [number, number] | null
  pinnedCells: [number, number][]
  topologyNodePositions: Record<string, Record<string, { x: number; y: number }>>
  activeStage: WorkflowStage
  activeTab: ActivePlotTab
  lastTabByStage: Record<WorkflowStage, ActivePlotTab>
  specCollapsed: boolean
  specModeByStage: Record<WorkflowStage, SpecPanelMode>
  specPeekOpen: boolean
  catSessionBadge: CatSessionBadge | null
  cavityConfig: CavityDesignConfig
  diplexerConfig: DiplexerConfig
  plotMarkers: PlotMarker[]
  emWizardStep: 1 | 2 | 3 | 4 | 5
  dimensionFormat: NonCoaxialDimMode
  physViewportMode: PhysViewportMode
  benchSource: BenchSignalSource
  theme: UiTheme
  uiSurface: UiSurface
  emTargetRl: number
  emMaxIters: number
  emUnitSim: Record<string, unknown> | null
  emTapSweep: Record<string, unknown> | null
  emCalData: Record<string, unknown> | null
  emSmData: Record<string, unknown> | null
  planarAsmConverged: PlanarAsmConvergedState | null
  emSceneData: Record<string, unknown> | null
  emCncTolData: Record<string, unknown> | null
  wave3FamilyData: Wave3FamilyData
  catSessionData: Record<string, unknown> | null
  cmeS2pText: string
  cmeSourceLabel: string
  cmeResultData: Record<string, unknown> | null
  currentProjectId: string | null
  managedProjects: ManagedProjectSummary[]
  emLiveTuneOverrides: EmLiveTuneOverrides
  symTuneLock: boolean
  hfssHalfSymmetry: boolean
  cmeAppliedIndices: number[]
  cmeRecommendedDepths: Record<number, number>
  hoveredResonatorIdx: number | null
  coTuneSplitOpen: boolean
  zenFocusMode: boolean
  commandPaletteOpen: boolean
  exportCenterOpen: boolean
  pendingExportAction: { kind: EmExportActionKind; nonce: number } | null
  tuningTimeline: TuningRoundSnapshot[]
  activeTimelineId: string | null
  staleStages: Record<WorkflowStage, string | null>
  hfssDrawerOpen: boolean
  hfssPillStatus: { stage: string; version: string; label: string } | null
  pendingHfssAction: { mode: 'sync' | 'solve'; nonce: number } | null
  pendingCmePull: { mode: 'active_com' | 'latest_job'; nonce: number } | null
  toasts: ToastItem[]
  notifications: ToastItem[]
  notifSeq: number
  lastSeenNotifSeq: number
  hydratedCaches: { unitSim: boolean; tapSweep: boolean; sceneData: boolean }
  projectImportNonce: number
  snapshots: SnapshotCurve[]
  history: MatrixHistoryEntry[]
  historyIndex: number

  timeDomain: TimeDomainData | null
  monteCarlo: MonteCarloData | null
  powerHandling: PowerHandlingData | null
  thermalDrift: ThermalDriftData | null
  reliabilitySubMode: ReliabilitySubMode
  recentTasks: TaskSummary[]

  wsConnected: boolean
  wsLatencyMs: number | null
  lastSimMs: number | null
  isSynthesizing: boolean
  isAnalyzing: boolean
  predistortQu: number | null
  error: string | null

  // Lifecycle & setters
  init: (opts?: { preserveExistingState?: boolean }) => Promise<void>
  reconnectBackend: () => Promise<void>
  setSpec: (patch: Partial<FilterSpec>) => void
  setPredistortQu: (qu: number | null) => void
  setSpanFactor: (sf: number) => void
  setActiveStage: (stage: WorkflowStage) => void
  setActiveTab: (tab: ActivePlotTab) => void
  toggleSpecCollapsed: () => void
  setSpecPeekOpen: (open: boolean) => void
  notify: (level: ToastLevel, message: string, detail?: string) => void
  dismissToast: (id: string) => void
  clearNotifications: () => void
  markNotificationsSeen: () => void
  clearError: () => void
  setSymTuneLock: (locked: boolean) => void
  setHfssHalfSymmetry: (enabled: boolean) => void
  clearCmeAppliedIndices: () => void
  setCmeRecommendedDepths: (depths: Record<number, number>) => void
  setHoveredResonatorIdx: (idx: number | null) => void
  setCoTuneSplitOpen: (open: boolean) => void
  toggleZenFocusMode: () => void
  setZenFocusMode: (enabled: boolean) => void
  setCommandPaletteOpen: (open: boolean) => void
  setExportCenterOpen: (open: boolean) => void
  triggerEmExport: (kind: EmExportActionKind) => void
  clearPendingExportAction: () => void
  recordTuningRound: (entry: Omit<TuningRoundSnapshot, 'id' | 'round' | 'ts'>) => void
  restoreTuningRound: (id: string) => void
  clearTuningTimeline: () => void
  markDownstreamStale: (fromStage: WorkflowStage, reason: string) => void
  clearStageStale: (stage: WorkflowStage) => void
  setHfssDrawerOpen: (open: boolean) => void
  setHfssPillStatus: (status: { stage: string; version: string; label: string } | null) => void
  clearPendingHfssAction: () => void
  triggerCmePullHfss: (mode: 'active_com' | 'latest_job', openSplit?: boolean) => void
  clearPendingCmePull: () => void
  applyCmeScrewRecommendations: (
    updates: { index: number; depthMm: number }[],
    opts: {
      symmetric: boolean
      postAction: 'apply_only' | 'sync_hfss' | 'sync_and_solve'
    },
  ) => { appliedCount: number; minClearanceMm: number }
  setSelectedCell: (cell: [number, number] | null) => void
  setHoveredCell: (cell: [number, number] | null) => void
  togglePinCell: (cell: [number, number]) => void
  setTopologyNodePositions: (
    layoutKey: string,
    updates: Record<string, { x: number; y: number }>,
  ) => void
  clearTopologyNodePositions: (layoutKey: string) => void
  setCatSessionBadge: (badge: CatSessionBadge | null) => void
  setCavityConfig: (
    patch: Partial<CavityDesignConfig>,
    opts?: { preserveEmState?: boolean },
  ) => void
  resetCavityConfigFromSpec: () => void
  setDiplexerConfig: (patch: Partial<DiplexerConfig>) => void
  setPlotMarkers: (markers: PlotMarker[] | ((prev: PlotMarker[]) => PlotMarker[])) => void
  setEmWizardStep: (step: 1 | 2 | 3 | 4 | 5) => void
  setDimensionFormat: (fmt: NonCoaxialDimMode) => void
  setPhysViewportMode: (mode: PhysViewportMode) => void
  setBenchSource: (src: BenchSignalSource) => void
  toggleTheme: () => void
  setUiSurface: (surface: UiSurface) => void
  toggleUiSurface: () => void
  setEmTargetRl: (rl: number) => void
  setEmMaxIters: (iters: number) => void
  setEmUnitSim: (data: Record<string, unknown> | null) => void
  setEmTapSweep: (data: Record<string, unknown> | null) => void
  setEmCalData: (data: Record<string, unknown> | null) => void
  setEmSmData: (data: Record<string, unknown> | null) => void
  setPlanarAsmConverged: (data: PlanarAsmConvergedState | null) => void
  setCoaxAutoAsmSummary: (summary: { jobId: string; originSig: string } | null) => void
  setEmSceneData: (data: Record<string, unknown> | null) => void
  setEmLiveTuneOverrides: (patch: Partial<EmLiveTuneOverrides>) => void
  clearEmLiveTuneOverrides: () => void
  consumeHydratedCache: (key: 'unitSim' | 'tapSweep' | 'sceneData') => void
  addMask: (rule: Omit<SpecMaskRule, 'id'>) => void
  updateMask: (id: string, rule: Omit<SpecMaskRule, 'id'>) => void
  removeMask: (id: string) => void
  rebuildDefaultMasks: () => void
  loadBenchmark: (id: string) => Promise<void>

  // Core synthesis & live tuning
  synthesize: () => Promise<boolean>
  synthesizeCustomTopology: (mask: boolean[][]) => Promise<boolean>
  transformActiveTopology: (target: TopologyKind, signNodes?: number[]) => Promise<void>
  updateMatrixCell: (row: number, col: number, value: number, pushHistory?: boolean) => void
  replaceActiveMatrix: (matrix: number[][]) => { ok: boolean; error?: string }
  commitHistorySnapshot: () => void
  resetToGolden: () => void
  undo: () => void
  redo: () => void
  setReliabilitySubMode: (mode: ReliabilitySubMode) => void

  // Snapshots & project I/O
  addSnapshot: (label?: string) => void
  removeSnapshot: (id: string) => void
  exportTouchstone: () => Promise<boolean>
  exportProjectJson: () => void
  importProjectJson: (jsonText: string) => Promise<boolean>
  setEmCncTolData: (data: Record<string, unknown> | null) => void
  setWave3FamilyData: (patch: Partial<Wave3FamilyData>) => void
  setCatSessionData: (data: Record<string, unknown> | null) => void
  setCmeState: (patch: {
    s2pText?: string
    sourceLabel?: string
    result?: Record<string, unknown> | null
  }) => void
  fetchManagedProjects: () => Promise<void>
  saveManagedProject: (projectId?: string) => Promise<string | null>
  openManagedProject: (projectId: string) => Promise<void>
  deleteManagedProject: (projectId: string) => Promise<void>

  // Phase 2 reliability analyses + SQLite task cache
  runTimeDomain: (window?: 'hann' | 'blackman' | 'rect') => Promise<void>
  runMonteCarlo: (params: {
    num_samples: number
    freq_tol_mhz: number
    coupling_tol_pct: number
    seed: number
  }) => Promise<void>
  runPowerHandling: (opts?: {
    resonator_gap_mm?: number
    ambient_pressure_torr?: number
    cavity_impedance_ohm?: number
  }) => Promise<void>
  runThermalDrift: (
    cte_ppm_per_c: number,
    delta_temp_c: number,
    opts?: { material_id?: string | null; tcr_per_c?: number },
  ) => Promise<void>
  loadRecentTasks: () => Promise<void>
  restoreTask: (taskId: string) => Promise<void>
}

function createFilterStore() {
  return create<FilterWorkbenchState>((set, get) => {
  let activeTimeDomainFetchId = 0
  let timeDomainInvalidationId = 0
  const synthEpoch = new EpochGuard()
  const simEpoch = new EpochGuard()

  interface HttpFallbackSimTask {
    epoch: number
    body: {
      matrix: number[][]
      filter_type: FilterSpec['filter_type']
      center_freq_mhz: number
      bandwidth_mhz: number
      num_points: number
      span_factor: number
      unloaded_q: number | number[] | null
    }
  }

  const httpFallbackSimCoalescer = new SingleFlightCoalescer<HttpFallbackSimTask>(async (task) => {
    if (!simEpoch.isCurrent(task.epoch)) return
    try {
      const { data, envelope } = await postJsonEnvelope<FrequencyResponse>(
        '/api/v1/response/matrix2s',
        task.body,
        { timeoutMs: 20_000, fallbackError: '频响仿真请求失败' },
      )
      if (!simEpoch.isCurrent(task.epoch)) return
      if (data) {
        set({ response: data, lastSimMs: envelope.diagnostics?.elapsed_ms ?? 0 })
      }
    } catch {
      // Transient HTTP fallback failure; next edit or WS reconnect will refresh
    }
  })

  let reliabilityInvalidator: (() => void) | null = null
  const invalidateReliabilityAnalyses = () => {
    timeDomainInvalidationId += 1
    reliabilityInvalidator?.()
  }

  const getTimeDomainSig = () => {
    const s = get()
    return JSON.stringify([
      s.activeMatrix,
      s.spec.filter_type,
      s.spec.center_freq_mhz,
      s.spec.bandwidth_mhz,
      s.spec.unloaded_q,
      s.numPoints,
      s.spanFactor,
      s.projectImportNonce,
      s.cavityConfig.filterKind,
      s.cavityConfig.material,
      s.cavityConfig.resonatorMaterial,
      s.cavityConfig.cavityWidthMm,
      s.cavityConfig.cavityHeightMm,
      s.cavityConfig.rodDiameterMm,
      s.cavityConfig.substratePreset,
      s.cavityConfig.substrateEr,
      s.cavityConfig.substrateHeightMm,
      s.masks.map((m) => [m.parameter, m.f_start_mhz, m.f_stop_mhz, m.limit_db, m.comparator]),
    ])
  }

  const triggerLiveSim = (mat: number[][]) => {
    timeDomainInvalidationId += 1
    if (get().timeDomain !== null) {
      set({ timeDomain: null })
    }
    const reqEpoch = simEpoch.next()
    const { spec, numPoints, spanFactor, wsConnected } = get()
    const cappedPoints = Math.min(numPoints, 401)
    if (wsConnected) {
      httpFallbackSimCoalescer.clearPending()
      tuneWsClient.scheduleSimulate({
        matrix: mat,
        center_freq_mhz: spec.center_freq_mhz,
        bandwidth_mhz: spec.bandwidth_mhz,
        num_points: cappedPoints,
        span_factor: spanFactor,
        unloaded_q: spec.unloaded_q,
        filter_type: spec.filter_type,
        req_epoch: reqEpoch,
      })
    } else {
      // Single-flight latest-wins HTTP fallback when WebSocket is reconnecting
      httpFallbackSimCoalescer.schedule({
        epoch: reqEpoch,
        body: {
          matrix: mat,
          filter_type: spec.filter_type,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          num_points: cappedPoints,
          span_factor: spanFactor,
          unloaded_q: spec.unloaded_q,
        },
      })
    }
  }

  return {
    health: null,
    benchmarks: [],
    spec: DEFAULT_SPEC,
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

    selectedCell: [1, 4],
    hoveredCell: null,
    pinnedCells: [],
    topologyNodePositions: {},
    activeStage: 'synth',
    activeTab: 'sparam',
    lastTabByStage: { ...STAGE_DEFAULT_TAB },
    specCollapsed: false,
    specModeByStage: { ...DEFAULT_SPEC_MODE_BY_STAGE },
    specPeekOpen: false,
    catSessionBadge: null,
    cavityConfig: { ...DEFAULT_CAVITY_CONFIG },
    diplexerConfig: {
      ch1F0Mhz: 1950,
      ch1BwMhz: 60,
      ch2F0Mhz: 2140,
      ch2BwMhz: 60,
      order: 4,
      optJunction: true,
    },
    plotMarkers: [],
    emWizardStep: 5,
    dimensionFormat: 'microstrip',
    physViewportMode: 'k_cal',
    benchSource: 'hfss_com',
    theme: (() => {
      try {
        const saved = window.localStorage.getItem('rf_ui_theme')
        return saved === 'light' ? 'light' : 'dark'
      } catch {
        return 'dark'
      }
    })(),
    uiSurface: (() => {
      try {
        const saved = window.localStorage.getItem('rf_ui_surface')
        return saved === 'classic' ? 'classic' : 'liquid-glass'
      } catch {
        return 'liquid-glass'
      }
    })(),
    emTargetRl: 18.5,
    emMaxIters: 6,
    emUnitSim: null,
    emTapSweep: null,
    emCalData: null,
    emSmData: null,
    planarAsmConverged: null,
    emSceneData: null,
    emCncTolData: null,
    wave3FamilyData: { ...EMPTY_WAVE3_FAMILY_DATA },
    catSessionData: null,
    cmeS2pText: '',
    cmeSourceLabel: '未加载 .s2p',
    cmeResultData: null,
    currentProjectId: null,
    managedProjects: [],
    emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
    symTuneLock: true,
    hfssHalfSymmetry: false,
    cmeAppliedIndices: [],
    cmeRecommendedDepths: {},
    hoveredResonatorIdx: null,
    coTuneSplitOpen: false,
    zenFocusMode: false,
    commandPaletteOpen: false,
    exportCenterOpen: false,
    pendingExportAction: null,
    circularExportBusy: false,
    wgExportBusy: false,
    coaxAutoAsmSummary: null,
    tuningTimeline: [],
    activeTimelineId: null,
    staleStages: { ...EMPTY_STALE_STAGES },
    hfssDrawerOpen: false,
    hfssPillStatus: null,
    pendingHfssAction: null,
    pendingCmePull: null,
    toasts: [],
    notifications: [],
    notifSeq: 0,
    lastSeenNotifSeq: 0,
    hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
    projectImportNonce: 0,
    snapshots: [],
    history: [],
    historyIndex: -1,

    timeDomain: null,
    monteCarlo: null,
    powerHandling: null,
    thermalDrift: null,
    reliabilitySubMode: 'mc',
    recentTasks: [],

    wsConnected: false,
    wsLatencyMs: null,
    lastSimMs: null,
    isSynthesizing: false,
    isAnalyzing: false,
    predistortQu: null,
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
          if (reqEpoch !== undefined && !simEpoch.isCurrent(reqEpoch)) {
            return
          }
          set({ response: resp, lastSimMs: elapsedMs, wsLatencyMs: rttMs })
        },
        onError: (detail, reqEpoch) => {
          if (reqEpoch !== undefined && !simEpoch.isCurrent(reqEpoch)) {
            return
          }
          set({ error: detail })
          get().notify('error', detail)
        },
        onSendDropped: (droppedReq) => {
          if (droppedReq.req_epoch !== undefined && !simEpoch.isCurrent(droppedReq.req_epoch)) {
            return
          }
          httpFallbackSimCoalescer.schedule({
            epoch: droppedReq.req_epoch ?? simEpoch.next(),
            body: {
              matrix: droppedReq.matrix,
              filter_type: droppedReq.filter_type,
              center_freq_mhz: droppedReq.center_freq_mhz,
              bandwidth_mhz: droppedReq.bandwidth_mhz,
              num_points: droppedReq.num_points,
              span_factor: droppedReq.span_factor,
              unloaded_q: droppedReq.unloaded_q,
            },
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
          triggerLiveSim(mat)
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

    setSpec: (patch) => {
      synthEpoch.invalidate()
      invalidateReliabilityAnalyses()
      set((s) => ({
        isSynthesizing: false,
        spec: { ...s.spec, ...patch },
        staleStages: {
          ...s.staleStages,
          synth: '设计指标已变更，请重新综合',
          em: '设计指标已更新',
          hfss: '设计指标已更新',
          debug: '设计指标已更新',
          analysis: '设计指标已更新',
        },
        ...(patch.order !== undefined && patch.order !== s.spec.order
          ? {
              emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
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
      }))
    },
    setPredistortQu: (qu) => {
      synthEpoch.invalidate()
      set((s) => ({
        isSynthesizing: false,
        predistortQu:
          typeof qu === 'number' && Number.isFinite(qu) && qu > 50
            ? Math.min(1e7, Math.round(qu))
            : null,
        staleStages: {
          ...s.staleStages,
          synth: '有损预失真配置已变更',
          em: '有损预失真配置已变更',
          hfss: '有损预失真配置已变更',
          debug: '有损预失真配置已变更',
          analysis: '有损预失真配置已变更',
        },
      }))
    },
    setSpanFactor: (sf) => {
      set({ spanFactor: sf })
      const st = get()
      if (st.activeMatrix) {
        triggerLiveSim(st.activeMatrix)
      } else {
        set((s) => ({
          staleStages: { ...s.staleStages, synth: '扫频倍数 Span 已调整' },
        }))
      }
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
    setSymTuneLock: (locked) =>
      set((s) => ({
        symTuneLock: locked,
        hfssHalfSymmetry: locked ? s.hfssHalfSymmetry : false,
      })),
    setHfssHalfSymmetry: (enabled) =>
      set((s) => ({
        hfssHalfSymmetry: enabled,
        symTuneLock: enabled ? true : s.symTuneLock,
      })),
    clearCmeAppliedIndices: () => set({ cmeAppliedIndices: [] }),
    setCmeRecommendedDepths: (depths) => set({ cmeRecommendedDepths: depths }),
    setHoveredResonatorIdx: (idx) => set({ hoveredResonatorIdx: idx }),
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
    ...createTuningTimelineSlice(set, get),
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
    setCatSessionBadge: (badge) => set({ catSessionBadge: badge }),

    setCavityConfig: (patch, opts) => {
      const prevTopDiel = get().cavityConfig.topDielEnabled
      let autoDisabledTopDiel = false
      set((s) => {
        const { next, changedKeys, destructiveChange } = clampCavityConfig(s.cavityConfig, patch)
        if (prevTopDiel && !next.topDielEnabled && patch.topDielEnabled === undefined) {
          autoDisabledTopDiel = true
        }
        const changed = changedKeys.length > 0
        const effDestructive = Boolean(destructiveChange && !opts?.preserveEmState)
        if (effDestructive) {
          invalidateReliabilityAnalyses()
        }
        return {
          cavityConfig: next,
          ...(changed && !opts?.preserveEmState ? { emCncTolData: null } : {}),
          ...(effDestructive
            ? {
                emCalData: null,
                emSmData: null,
                monteCarlo: null,
                powerHandling: null,
                thermalDrift: null,
                planarAsmConverged: null,
                emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
                cmeAppliedIndices: [],
                cmeRecommendedDepths: {},
                tuningTimeline: [],
                activeTimelineId: null,
                staleStages: {
                  ...s.staleStages,
                  em: '腔体几何/材料已修改',
                  hfss: '腔体几何/材料已修改',
                  debug: '腔体几何/材料已修改',
                  analysis: '腔体几何/材料已修改',
                },
              }
            : changed && !opts?.preserveEmState
              ? {
                  staleStages: {
                    ...s.staleStages,
                    hfss: '螺钉规格/窗口微调/去嵌入设置已修改',
                  },
                }
              : {}),
          hydratedCaches: effDestructive
            ? { unitSim: false, tapSweep: false, sceneData: false }
            : changed && !opts?.preserveEmState
              ? { ...s.hydratedCaches, sceneData: false }
              : s.hydratedCaches,
        }
      })
      if (autoDisabledTopDiel && !opts?.preserveEmState) {
        get().notify(
          'info',
          '已自动关闭顶端介质加载',
          '当前谐振柱样式不支持柱顶陶瓷环（仅支持圆形光杆直柱），请检查腔高与杆长重新标定谐振频率。',
        )
      }
    },
    resetCavityConfigFromSpec: () =>
      set((s) => ({
        cavityConfig: buildResetCavityConfigFromSpec(s.cavityConfig, s.spec),
        emCalData: null,
        emSmData: null,
        emCncTolData: null,
        monteCarlo: null,
        powerHandling: null,
        thermalDrift: null,
        planarAsmConverged: null,
        coaxAutoAsmSummary: null,
        emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
        cmeAppliedIndices: [],
        cmeRecommendedDepths: {},
        tuningTimeline: [],
        activeTimelineId: null,
        hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
      })),

    setDiplexerConfig: (patch) =>
      set((s) => ({ diplexerConfig: { ...s.diplexerConfig, ...patch } })),
    setPlotMarkers: (markers) =>
      set((s) => ({
        plotMarkers: typeof markers === 'function' ? markers(s.plotMarkers) : markers,
      })),
    setEmWizardStep: (step) => set({ emWizardStep: step === 4 ? 5 : step }),
    setDimensionFormat: (fmt) =>
      set((s) => {
        const curKind = s.cavityConfig.filterKind
        const isMsBp =
          curKind === 'microstrip_coupled_line' ||
          curKind === 'microstrip_hairpin' ||
          curKind === 'microstrip_open_loop' ||
          curKind === 'microstrip_interdigital' ||
          curKind === 'microstrip_stub_lc'
        const isMsLpf =
          curKind === 'microstrip_stepped_lpf' ||
          curKind === 'microstrip_radial_stub' ||
          curKind === 'microstrip_spiral_lc'
        const nextKind: FilterKindOption =
          fmt === 'lpf'
            ? isMsLpf
              ? curKind
              : 'microstrip_stepped_lpf'
            : fmt === 'waveguide'
              ? curKind === 'siw_cavity' || curKind === 'waveguide_iris'
                ? curKind
                : 'waveguide_iris'
              : isMsBp
                ? curKind
                : 'microstrip_coupled_line'
        const clamped =
          nextKind === curKind
            ? null
            : clampCavityConfig(s.cavityConfig, { filterKind: nextKind })
        const nextTab: ActivePlotTab = nextKind === 'waveguide_iris' ? 'dimension' : 'em_3d'
        return {
          dimensionFormat: fmt,
          ...(clamped
            ? {
                cavityConfig: clamped.next,
                planarAsmConverged: null,
                emSceneData: null,
                hydratedCaches: { ...s.hydratedCaches, sceneData: false },
                staleStages: {
                  ...s.staleStages,
                  em: '工艺结构族已切换',
                  hfss: '工艺结构族已切换',
                  analysis: '工艺结构族已切换',
                },
              }
            : {}),
          activeStage: 'em',
          activeTab: nextTab,
          lastTabByStage: { ...s.lastTabByStage, em: nextTab },
          specCollapsed: s.specModeByStage.em === 'rail',
          specPeekOpen: false,
          coTuneSplitOpen: false,
        }
      }),
    setPhysViewportMode: (mode) => set({ physViewportMode: mode }),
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
    setEmTargetRl: (rl) => set({ emTargetRl: rl }),
    setEmMaxIters: (iters) => set({ emMaxIters: iters }),
    setEmUnitSim: (data) => set({ emUnitSim: data }),
    setEmTapSweep: (data) => set({ emTapSweep: data }),
    setEmCalData: (data) => set({ emCalData: data }),
    setEmSmData: (data) =>
      set((s) => ({
        emSmData: data,
        hydratedCaches: data ? { ...s.hydratedCaches, sceneData: false } : s.hydratedCaches,
        ...(data ? { staleStages: { ...s.staleStages, em: null } } : {}),
      })),
    setPlanarAsmConverged: (data) =>
      set((s) => ({
        planarAsmConverged: data,
        hydratedCaches: data ? { ...s.hydratedCaches, sceneData: false } : s.hydratedCaches,
        ...(data
          ? {
              staleStages: { ...s.staleStages, em: null, hfss: null },
            }
          : {}),
      })),
    setCoaxAutoAsmSummary: (summary) => set({ coaxAutoAsmSummary: summary }),
    setEmSceneData: (data) =>
      set((s) => ({
        emSceneData: data,
        ...(data ? { staleStages: { ...s.staleStages, em: null } } : {}),
      })),
    setEmLiveTuneOverrides: (patch) =>
      set((s) => ({
        emLiveTuneOverrides: { ...s.emLiveTuneOverrides, ...patch },
        staleStages: {
          ...s.staleStages,
          hfss: '活调参数已修改，待同步 HFSS',
          debug: '活调参数已修改，待重新求解 S2P',
        },
      })),
    clearEmLiveTuneOverrides: () =>
      set((s) => ({
        emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
        cmeAppliedIndices: [],
        cmeRecommendedDepths: {},
        staleStages: {
          ...s.staleStages,
          hfss: '活调覆盖已重置，待同步 HFSS',
          debug: '活调覆盖已重置，待重新求解 S2P',
        },
      })),
    consumeHydratedCache: (key) =>
      set((s) => ({
        hydratedCaches: { ...s.hydratedCaches, [key]: false },
      })),

    addMask: (rule) => {
      invalidateReliabilityAnalyses()
      set((s) => ({
        masks: [...s.masks, { ...rule, id: `mask-${Date.now()}` }],
        masksCustomized: true,
      }))
    },

    updateMask: (id, rule) => {
      invalidateReliabilityAnalyses()
      set((s) => ({
        masks: s.masks.map((m) => (m.id === id ? { ...rule, id } : m)),
        masksCustomized: true,
      }))
    },

    removeMask: (id) => {
      invalidateReliabilityAnalyses()
      set((s) => ({
        masks: s.masks.filter((m) => m.id !== id),
        masksCustomized: true,
      }))
    },

    rebuildDefaultMasks: () => {
      invalidateReliabilityAnalyses()
      set((s) => ({
        masks: deriveDefaultMasks(s.spec),
        masksCustomized: false,
      }))
    },

    loadBenchmark: async (id) => {
      const found = get().benchmarks.find((b) => b.id === id)
      if (!found) return
      invalidateReliabilityAnalyses()
      const nextSpec: FilterSpec = {
        ...DEFAULT_SPEC,
        ...found.spec,
        prototype: found.spec.prototype ?? 'generalized_chebyshev',
        stopband_attenuation_db: found.spec.stopband_attenuation_db ?? 60.0,
      }
      set({
        currentProjectId: null,
        customTopologyMask: null,
        spec: nextSpec,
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
        tuningTimeline: [],
        activeTimelineId: null,
        coTuneSplitOpen: false,
        predistortQu: null,
        timeDomain: null,
        monteCarlo: null,
        powerHandling: null,
        thermalDrift: null,
        plotMarkers: [],
        wave3FamilyData: { ...EMPTY_WAVE3_FAMILY_DATA },
        hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
        staleStages: { ...EMPTY_STALE_STAGES },
      })
      await get().synthesize()
    },

    synthesize: async () => {
      const st0 = get()
      if (st0.spec.topology === 'custom') {
        const expectedDim = st0.spec.order + 2
        if (st0.customTopologyMask && st0.customTopologyMask.length === expectedDim) {
          return st0.synthesizeCustomTopology(st0.customTopologyMask)
        }
        const msg = '当前为自定义稀疏拓扑，请先在右侧「自定义稀疏掩码」按新阶数生成掩码，或切换标准拓扑后再重新综合。'
        set({ error: msg, isSynthesizing: false })
        st0.notify('warning', '无法执行综合：缺少匹配阶数的自定义掩码', msg)
        return false
      }
      const preflight = validateSynthSpecPreflight(st0.spec)
      if (preflight) {
        set({ error: preflight.message, isSynthesizing: false })
        get().notify('error', '无法执行综合：指标与拓扑约束冲突', preflight.message)
        return false
      }
      const reqEpoch = synthEpoch.next()
      simEpoch.invalidate()
      httpFallbackSimCoalescer.clearPending()
      const {
        spec,
        predistortQu,
        numPoints,
        spanFactor,
        masksCustomized,
        pinnedCells,
        selectedCell,
        goldenResult,
      } = get()
      set({ isSynthesizing: true, error: null })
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
        if (!synthEpoch.isCurrent(reqEpoch)) return false
        if (!data) throw new Error(envelope.error ?? 'Synthesis failed')

        const envDiag: Diagnostics = {
          iterations: envelope.diagnostics?.iterations ?? 0,
          residual: envelope.diagnostics?.residual ?? 0,
          elapsed_ms: envelope.diagnostics?.elapsed_ms ?? 0,
          warnings: envelope.diagnostics?.warnings ?? [],
        }
        const golden = data.matrix
        const mat = cloneMatrix(golden.matrix)
        const sameShape =
          goldenResult !== null &&
          goldenResult.order === golden.order &&
          goldenResult.topology === golden.topology

        const reconciled = reconcilePinsAndSelection(
          mat,
          golden.order,
          pinnedCells,
          selectedCell,
          sameShape ? 'preserve_user' : 'topology_change',
        )

        timeDomainInvalidationId += 1
        simEpoch.invalidate()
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
          lastSimMs: envDiag.elapsed_ms,
          history: [{ matrix: cloneMatrix(mat), golden }],
          historyIndex: 0,
          selectedCell: reconciled.selectedCell,
          pinnedCells: reconciled.pinnedCells,
          ...(masksCustomized ? {} : { masks: deriveDefaultMasks(spec) }),
          planarAsmConverged: null,
          ...(!sameShape
            ? {
                emSmData: null,
                emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
                catSessionBadge: null,
                cmeAppliedIndices: [],
                cmeRecommendedDepths: {},
                hoveredResonatorIdx: null,
                tuningTimeline: [],
                activeTimelineId: null,
              }
            : {}),
          hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
          staleStages: s.staleStages.synth ? { ...s.staleStages, synth: null } : s.staleStages,
          toasts: s.toasts.filter((t) => t.message !== '耦合矩阵综合失败'),
          error: null,
          isSynthesizing: false,
        }))
        return true
      } catch (err) {
        if (!synthEpoch.isCurrent(reqEpoch)) return false
        const msg = err instanceof Error ? err.message : '综合失败'
        set({
          isSynthesizing: false,
          error: msg,
        })
        get().notify('error', '耦合矩阵综合失败', msg)
        return false
      }
    },

    synthesizeCustomTopology: async (mask) => {
      const { spec, numPoints, spanFactor, predistortQu, pinnedCells, selectedCell } = get()
      const preflight = validateSynthSpecPreflight(spec)
      if (preflight) {
        set({ error: preflight.message })
        get().notify('warning', '规格校验未通过', preflight.message)
        return false
      }
      const reqEpoch = synthEpoch.next()
      simEpoch.invalidate()
      httpFallbackSimCoalescer.clearPending()
      set({ isSynthesizing: true, error: null })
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
        if (!synthEpoch.isCurrent(reqEpoch) || !data?.matrix) return false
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
          coaxAutoAsmSummary: null,
          emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
          cmeAppliedIndices: [],
          cmeRecommendedDepths: {},
          hoveredResonatorIdx: null,
          tuningTimeline: [],
          activeTimelineId: null,
          hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
          staleStages: {
            synth: null,
            em: '已按自定义稀疏掩码重新综合，请刷新 3D 装配',
            hfss: '已按自定义稀疏掩码重新综合，请重新求解',
            debug: '已按自定义稀疏掩码重新综合，请重新核对诊断',
            analysis: '已按自定义稀疏掩码重新综合，请重新评估可靠性',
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
        if (!synthEpoch.isCurrent(reqEpoch)) return false
        const msg = err instanceof Error ? err.message : '自定义稀疏拓扑综合失败'
        set({ isSynthesizing: false, error: msg })
        get().notify('error', '自定义稀疏拓扑综合失败', msg)
        return false
      }
    },

    transformActiveTopology: async (target, signNodes = []) => {
      const { activeMatrix, goldenResult, pinnedCells, selectedCell } = get()
      if (!activeMatrix || !goldenResult) return
      const reqEpoch = synthEpoch.next()
      simEpoch.invalidate()
      httpFallbackSimCoalescer.clearPending()
      set({ isSynthesizing: true, error: null })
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

        if (!synthEpoch.isCurrent(reqEpoch)) return

        const nextGolden = goldenEnv.data!
        const nextActiveMat = cloneMatrix((activeEnv?.data ?? nextGolden).matrix)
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
            goldenResult: nextGolden,
            activeMatrix: nextActiveMat,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            diagnostics: (activeEnv ?? goldenEnv).diagnostics,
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
                  staleStages: {
                    ...s.staleStages,
                    em: '滤波器拓扑已变换',
                    hfss: '滤波器拓扑已变换',
                    debug: '滤波器拓扑已变换',
                    analysis: '滤波器拓扑已变换',
                  },
                }
              : {}),
            hydratedCaches: { ...s.hydratedCaches, tapSweep: false, sceneData: false },
            isSynthesizing: false,
          }
        })
        triggerLiveSim(nextActiveMat)
      } catch (err) {
        if (!synthEpoch.isCurrent(reqEpoch)) return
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
      synthEpoch.invalidate()
      const next = cloneMatrix(activeMatrix)
      next[row][col] = value
      next[col][row] = value
      set((s) => {
        const nextHydrated = { ...s.hydratedCaches, tapSweep: false, sceneData: false }
        const nextStale = {
          ...s.staleStages,
          em: '耦合矩阵已微调',
          hfss: '耦合矩阵已微调',
          debug: '耦合矩阵已微调',
          analysis: '耦合矩阵已微调',
        }
        if (!pushHistory) {
          return {
            activeMatrix: next,
            isSynthesizing: false,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            planarAsmConverged: null,
            hydratedCaches: nextHydrated,
            staleStages: nextStale,
          }
        }
        const lastEntry = s.history[s.historyIndex]
        if (lastEntry && !isMatrixModified(next, lastEntry.matrix)) {
          return {
            activeMatrix: next,
            isSynthesizing: false,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            planarAsmConverged: null,
            hydratedCaches: nextHydrated,
            staleStages: nextStale,
          }
        }
        const histPatch = appendHistoryEntry(s.history, s.historyIndex, {
          matrix: cloneMatrix(next),
          golden: goldenResult,
        })
        return {
          activeMatrix: next,
          isSynthesizing: false,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          ...histPatch,
          hydratedCaches: nextHydrated,
          staleStages: nextStale,
        }
      })
      triggerLiveSim(next)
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
      synthEpoch.invalidate()
      set((s) => {
        const nextHydrated = { ...s.hydratedCaches, tapSweep: false, sceneData: false }
        const nextStale = {
          ...s.staleStages,
          em: '耦合矩阵已变更',
          hfss: '耦合矩阵已变更',
          debug: '耦合矩阵已变更',
          analysis: '耦合矩阵已变更',
        }
        const lastEntry = s.history[s.historyIndex]
        if (lastEntry && !isMatrixModified(next, lastEntry.matrix)) {
          return {
            activeMatrix: next,
            isSynthesizing: false,
            monteCarlo: null,
            powerHandling: null,
            thermalDrift: null,
            emCncTolData: null,
            planarAsmConverged: null,
            hydratedCaches: nextHydrated,
            staleStages: nextStale,
          }
        }
        const histPatch = appendHistoryEntry(s.history, s.historyIndex, {
          matrix: cloneMatrix(next),
          golden: goldenResult,
        })
        return {
          activeMatrix: next,
          isSynthesizing: false,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          ...histPatch,
          hydratedCaches: nextHydrated,
          staleStages: nextStale,
        }
      })
      triggerLiveSim(next)
      return { ok: true }
    },

    setReliabilitySubMode: (mode) => set({ reliabilitySubMode: mode }),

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
      synthEpoch.invalidate()
      set((s) => {
        const histPatch = appendHistoryEntry(s.history, s.historyIndex, {
          matrix: cloneMatrix(mat),
          golden: goldenResult,
        })
        return {
          activeMatrix: mat,
          isSynthesizing: false,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emCncTolData: null,
          planarAsmConverged: null,
          ...histPatch,
          hydratedCaches: { ...s.hydratedCaches, tapSweep: false, sceneData: false },
          staleStages: {
            ...s.staleStages,
            em: '耦合矩阵已变更',
            hfss: '耦合矩阵已变更',
            debug: '耦合矩阵已变更',
            analysis: '耦合矩阵已变更',
          },
        }
      })
      triggerLiveSim(mat)
    },

    undo: () => {
      const { history, historyIndex, goldenResult, pinnedCells, selectedCell } = get()
      if (historyIndex <= 0) return
      synthEpoch.invalidate()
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
        invalidateReliabilityAnalyses()
        return {
        ...(Object.keys(nextSpecPatch).length > 0 ? { spec: { ...s.spec, ...nextSpecPatch } } : {}),
        activeMatrix: mat,
        isSynthesizing: false,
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
              emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
              cmeAppliedIndices: [],
              cmeRecommendedDepths: {},
              hoveredResonatorIdx: null,
              tuningTimeline: [],
              activeTimelineId: null,
            }
          : {}),
        staleStages: {
          ...s.staleStages,
          em: '耦合矩阵已变更',
          hfss: '耦合矩阵已变更',
          debug: '耦合矩阵已变更',
          analysis: '耦合矩阵已变更',
        },
        ...pinPatch,
        }
      })
      triggerLiveSim(mat)
    },

    redo: () => {
      const { history, historyIndex, goldenResult, pinnedCells, selectedCell } = get()
      if (historyIndex >= history.length - 1) return
      synthEpoch.invalidate()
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
        invalidateReliabilityAnalyses()
        return {
        ...(Object.keys(nextSpecPatch).length > 0 ? { spec: { ...s.spec, ...nextSpecPatch } } : {}),
        activeMatrix: mat,
        isSynthesizing: false,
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
              emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
              cmeAppliedIndices: [],
              cmeRecommendedDepths: {},
              hoveredResonatorIdx: null,
              tuningTimeline: [],
              activeTimelineId: null,
            }
          : {}),
        staleStages: {
          ...s.staleStages,
          em: '耦合矩阵已变更',
          hfss: '耦合矩阵已变更',
          debug: '耦合矩阵已变更',
          analysis: '耦合矩阵已变更',
        },
        ...pinPatch,
        }
      })
      triggerLiveSim(mat)
    },

    addSnapshot: (label) => {
      const { response, snapshots, spec } = get()
      if (!response) return
      const idx = snapshots.length
      const snap: SnapshotCurve = {
        id: `snap-${Date.now()}`,
        label: label ?? `${spec.name} #${idx + 1}`,
        color: SNAPSHOT_COLORS[idx % SNAPSHOT_COLORS.length],
        freq_mhz: [...response.freq_mhz],
        s11_db: [...response.s11_db],
        s21_db: [...response.s21_db],
        group_delay_ns: [...response.group_delay_ns],
      }
      set({ snapshots: [...snapshots, snap] })
    },

    removeSnapshot: (id) =>
      set((s) => ({ snapshots: s.snapshots.filter((sn) => sn.id !== id) })),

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

    setEmCncTolData: (data) => set({ emCncTolData: data }),
    setWave3FamilyData: (patch) =>
      set((s) => ({
        wave3FamilyData: { ...s.wave3FamilyData, ...patch },
      })),

    setCatSessionData: (data) =>
      set({
        catSessionData: data,
        catSessionBadge:
          data && typeof data.session_id === 'string'
            ? {
                sessionId: data.session_id,
                step: Number(data.step ?? 0),
                converged: Boolean(data.converged),
                rlDb: Number(data.current_passband_rl_db ?? 0),
              }
            : null,
      }),

    setCmeState: (patch) =>
      set((s) => ({
        cmeS2pText: patch.s2pText !== undefined ? patch.s2pText : s.cmeS2pText,
        cmeSourceLabel: patch.sourceLabel !== undefined ? patch.sourceLabel : s.cmeSourceLabel,
        cmeResultData: patch.result !== undefined ? patch.result : s.cmeResultData,
      })),


    ...createProjectPersistenceSlice(set, get, {
      defaultSpec: DEFAULT_SPEC,
      emptyStaleStages: EMPTY_STALE_STAGES,
      synthEpoch,
      simEpoch,
      cloneMatrix,
      triggerLiveSim,
      invalidateTimeDomain: () => {
        invalidateReliabilityAnalyses()
      },
      clearPendingHttpSim: () => httpFallbackSimCoalescer.clearPending(),
    }),

    ...createReliabilitySlice(set, get, {
      getTimeDomainSig,
      getTimeDomainInvalidationId: () => timeDomainInvalidationId,
      nextTimeDomainFetchId: () => ++activeTimeDomainFetchId,
      isTimeDomainFetchActive: (id) => id === activeTimeDomainFetchId,
      registerInvalidator: (fn) => {
        reliabilityInvalidator = fn
      },
    }),
  }
  })
}

type FilterStoreHook = ReturnType<typeof createFilterStore>
const DEV_STORE_SINGLETON_KEY = '__RF_FILTER_DESIGNER_STORE__'

export const useFilterStore: FilterStoreHook = (() => {
  if (import.meta.hot) {
    const g = globalThis as Record<string, unknown>
    const existing = g[DEV_STORE_SINGLETON_KEY] as FilterStoreHook | undefined
    if (existing) return existing
    const created = createFilterStore()
    g[DEV_STORE_SINGLETON_KEY] = created
    return created
  }
  return createFilterStore()
})()

// Prevent Vite HMR from creating a split-brain second Zustand store instance when
// eager shell components hot-refresh while lazy-loaded stage panels keep the old store.
if (import.meta.hot) {
  import.meta.hot.accept(() => {
    window.location.reload()
  })
}
