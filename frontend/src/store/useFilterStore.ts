/**
 * Central Zustand workbench store managing specs, live tuned matrix,
 * snapshots, undo/redo history (with topology context), analysis results,
 * and backend sync.
 *
 * Thin composition layer: types live in ./filterStore/types, pure helpers in
 * ./filterStore/helpers, shared runtime in ./filterStore/runtime, and actions in
 * cohesive slices under ./filterStore/ and ./slices/.
 */

import { create } from 'zustand'
import { createDimensionEmSlice } from './filterStore/dimensionEmSlice'
import { cloneMatrix, DEFAULT_SPEC, EMPTY_STALE_STAGES } from './filterStore/helpers'
import { createFilterStoreRuntime } from './filterStore/runtime'
import { createSynthSlice } from './filterStore/synthSlice'
import type { FilterWorkbenchState } from './filterStore/types'
import { createWorkbenchProjectSlice } from './filterStore/workbenchProjectSlice'
import { createProjectPersistenceSlice } from './slices/projectPersistenceSlice'
import { createReliabilitySlice } from './slices/reliabilitySlice'
import { createTuningTimelineSlice } from './slices/tuningTimelineSlice'

export type {
  ActivePlotTab,
  BenchSignalSource,
  CatSessionBadge,
  CavityConfig,
  CavityCrossSection,
  CavityDesignConfig,
  CavityMetalMaterial,
  ChannelMode,
  CrossCouplingStyle,
  EmExportActionKind,
  EmLiveTuneOverrides,
  FeedthroughDielectric,
  FeedthroughPreset,
  FilterKindOption,
  FilterWorkbenchState,
  MatrixHistoryEntry,
  MicrostripFeedModeOption,
  NonCoaxialDimMode,
  PcbProcessTierOption,
  PhysViewportMode,
  PortMountFace,
  PortTapStyle,
  PostCrossSection,
  ReliabilitySubMode,
  ResonatorPostStyle,
  ScrewMetalMaterial,
  SiwCavityShapeOption,
  SiwFeedTypeOption,
  SpecPanelMode,
  SynthTopologyConstraint,
  TapConnectionStyle,
  ToastItem,
  ToastLevel,
  TopDielectricPreset,
  TuningRoundSnapshot,
  UiSurface,
  UiTheme,
  WorkflowStage,
} from './filterStore/types'
export { STAGE_DEFAULT_TAB, TAB_TO_STAGE } from './filterStore/types'
export {
  EMPTY_DISMISSED_STALE_STAGES,
  computeDesignFingerprint,
  computeSynthRequestKey,
  currentExportMatrix,
  getTopologyTzCapacity,
  isOriginSigFresh,
  isValidTopologyKind,
  normalizeSpecPatch,
  selectFreshDesignData,
  validateSynthSpecPreflight,
} from './filterStore/helpers'

function createFilterStore() {
  return create<FilterWorkbenchState>((set, get) => {
    const runtime = createFilterStoreRuntime(set, get)
    return {
      ...createSynthSlice(set, get, runtime),
      ...createDimensionEmSlice(set, get, runtime),
      ...createWorkbenchProjectSlice(set, get, runtime),
      ...createTuningTimelineSlice(set, get),
      ...createProjectPersistenceSlice(set, get, {
        defaultSpec: DEFAULT_SPEC,
        emptyStaleStages: EMPTY_STALE_STAGES,
        synthEpoch: runtime.synthEpoch,
        simEpoch: runtime.simEpoch,
        cloneMatrix,
        triggerLiveSim: runtime.triggerLiveSim,
        invalidateTimeDomain: () => {
          runtime.invalidateReliabilityAnalyses()
        },
        clearPendingHttpSim: () => runtime.clearPendingHttpSim(),
      }),
      ...createReliabilitySlice(set, get, {
        getTimeDomainSig: runtime.getTimeDomainSig,
        getTimeDomainInvalidationId: runtime.getTimeDomainInvalidationId,
        nextTimeDomainFetchId: runtime.nextTimeDomainFetchId,
        isTimeDomainFetchActive: runtime.isTimeDomainFetchActive,
        registerInvalidator: (fn) => {
          runtime.registerReliabilityInvalidator(fn)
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
