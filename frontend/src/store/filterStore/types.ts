/**
 * Shared types, unions, interfaces, and static stage/tab maps for the filter workbench store.
 */

import type { EpochGuard, PlanarAsmConvergedState } from '../../lib/requestEpoch'
import type { Semantic3DTarget } from '../../lib/partIdSemantics'
import type { Wave3FamilyData } from '../../lib/wave3FamilyPersistence'
import type {
  ApiEnvelope,
  BenchmarkCase,
  CouplingMatrixResult,
  Diagnostics,
  DiplexerConfig,
  FilterSpec,
  FrequencyResponse,
  HealthResponse,
  LocalSensitivityData,
  ManagedProjectSummary,
  MonteCarloData,
  PlotMarker,
  PolynomialSummary,
  PowerHandlingData,
  SnapshotCurve,
  SnapshotSpecMeta,
  SpecMaskRule,
  SynthesizeResponseData,
  TaskSummary,
  ThermalDriftData,
  TimeDomainData,
  TopologyKind,
} from '../../types/filter'
import type {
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
} from '../cavityInvariants'

export type {
  ApiEnvelope,
  BenchmarkCase,
  CouplingMatrixResult,
  Diagnostics,
  DiplexerConfig,
  FilterSpec,
  FrequencyResponse,
  HealthResponse,
  LocalSensitivityData,
  ManagedProjectSummary,
  MonteCarloData,
  PlotMarker,
  PolynomialSummary,
  PowerHandlingData,
  SnapshotCurve,
  SnapshotSpecMeta,
  SpecMaskRule,
  SynthesizeResponseData,
  TaskSummary,
  ThermalDriftData,
  TimeDomainData,
  TopologyKind,
}

export type { PlanarAsmConvergedState, Semantic3DTarget, Wave3FamilyData }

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

export interface OrderExcursionMemory {
  topology: TopologyKind
  transmission_zeros: FilterSpec['transmission_zeros']
}

export interface SynthTopologyConstraint {
  code:
    | 'tz_exceeds_order'
    | 'inline_tz'
    | 'ct_order'
    | 'cq_order'
    | 'box_order'
    | 'extended_box_order'
    | 'cul_de_sac_order'
    | 'ct_tz_capacity'
    | 'cq_tz_capacity'
    | 'box_tz_capacity'
    | 'extended_box_tz_capacity'
    | 'cul_de_sac_tz_capacity'
  label: string
  minOrder?: number
  evenOnly?: boolean
  suggestedOrder?: number
  maxTz?: number
  tzCount?: number
  message: string
  /** One-click structured remediation patches applied via setSpec(action.patch). */
  actions?: SynthFixAction[]
}

export interface SynthFixAction {
  id: string
  label: string
  patch: Partial<FilterSpec>
}

export interface TopologyMismatchState {
  requestedTopology: string
  realizedTopology: string
  targetMet: boolean | null
  warnings: string[]
  maxSError?: number | null
  source: 'synthesis' | 'transform'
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
  /** Set when the requested topology was not realized exactly (silent backend fallback detection). */
  topologyMismatch: TopologyMismatchState | null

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
  emSmDataOriginSig: string | null
  planarAsmConverged: PlanarAsmConvergedState | null
  planarAsmConvergedOriginSig: string | null
  emSceneData: Record<string, unknown> | null
  emCncTolData: Record<string, unknown> | null
  wave3FamilyData: Wave3FamilyData
  catSessionData: Record<string, unknown> | null
  catSessionDataOriginSig: string | null
  cmeS2pText: string
  cmeSourceLabel: string
  cmeResultData: Record<string, unknown> | null
  cmeResultDataOriginSig: string | null
  currentProjectId: string | null
  managedProjects: ManagedProjectSummary[]
  emLiveTuneOverrides: EmLiveTuneOverrides
  emLiveTuneOverridesOriginSig: string | null
  symTuneLock: boolean
  hfssHalfSymmetry: boolean
  cmeAppliedIndices: number[]
  cmeRecommendedDepths: Record<number, number>
  hoveredResonatorIdx: number | null
  hoveredCouplingPair: [number, number] | null
  hoveredPortIdx: number | null
  linked3DFocusTarget: Semantic3DTarget | null
  linked3DFocusSeq: number
  localSensitivity: LocalSensitivityData | null
  localSensitivityLoading: boolean
  coTuneSplitOpen: boolean
  zenFocusMode: boolean
  commandPaletteOpen: boolean
  exportCenterOpen: boolean
  pendingExportAction: { kind: EmExportActionKind; nonce: number } | null
  tuningTimeline: TuningRoundSnapshot[]
  activeTimelineId: string | null
  staleStages: Record<WorkflowStage, string | null>
  /** UI-only dismissal flags: hiding the banner NEVER clears staleStages truth. */
  dismissedStaleStages: Record<WorkflowStage, boolean>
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
  /** Remembers user topology/TZs while the order slider transiently dips to N<=2. */
  orderExcursionMemory: OrderExcursionMemory | null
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
  setHoveredCouplingPair: (pair: [number, number] | null) => void
  setHoveredPortIdx: (idx: number | null) => void
  focus3DTarget: (target: Semantic3DTarget | null, opts?: { jumpToEm?: boolean }) => void
  clearLinked3DFocus: () => void
  inspectLocalSensitivityAtFreq: (freqMhz: number, targetParam?: 's11' | 's21') => Promise<void>
  clearLocalSensitivity: () => void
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
  dismissStageStale: (stage: WorkflowStage) => void
  clearTopologyMismatch: () => void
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
  clearSnapshots: () => void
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

export type FilterStoreSet = (
  partial:
    | Partial<FilterWorkbenchState>
    | ((state: FilterWorkbenchState) => Partial<FilterWorkbenchState>),
) => void

export type FilterStoreGet = () => FilterWorkbenchState

export interface HttpFallbackSimBody {
  matrix: number[][]
  filter_type: FilterSpec['filter_type']
  center_freq_mhz: number
  bandwidth_mhz: number
  num_points: number
  span_factor: number
  unloaded_q: number | number[] | null
}

export interface FilterStoreRuntime {
  synthEpoch: EpochGuard
  simEpoch: EpochGuard
  triggerLiveSim: (mat: number[][]) => void
  clearPendingHttpSim: () => void
  scheduleHttpFallbackSim: (epoch: number, body: HttpFallbackSimBody) => void
  invalidateReliabilityAnalyses: () => void
  bumpTimeDomainInvalidation: () => void
  getTimeDomainSig: () => string
  getTimeDomainInvalidationId: () => number
  nextTimeDomainFetchId: () => number
  isTimeDomainFetchActive: (id: number) => boolean
  registerReliabilityInvalidator: (fn: () => void) => void
}
