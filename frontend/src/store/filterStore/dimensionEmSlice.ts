/**
 * Stage 2/3 physical dimensioning, coaxial/planar/SIW/waveguide configuration,
 * 3D preview, and EM/HFSS job state slice.
 */

import { EMPTY_WAVE3_FAMILY_DATA } from '../../lib/wave3FamilyPersistence'
import {
  computeDesignFingerprint,
  mergeDismissedStaleStages,
  mergeStaleStages,
} from './helpers'
import {
  DEFAULT_CAVITY_CONFIG,
  EMPTY_LIVE_TUNE_OVERRIDES,
  type FilterKindOption,
  buildResetCavityConfigFromSpec,
  clampCavityConfig,
} from '../cavityInvariants'
import type {
  ActivePlotTab,
  FilterStoreGet,
  FilterStoreRuntime,
  FilterStoreSet,
  FilterWorkbenchState,
} from './types'

export function createDimensionEmSlice(
  set: FilterStoreSet,
  get: FilterStoreGet,
  runtime: FilterStoreRuntime,
): Pick<
  FilterWorkbenchState,
  | 'cavityConfig'
  | 'diplexerConfig'
  | 'emWizardStep'
  | 'dimensionFormat'
  | 'physViewportMode'
  | 'emTargetRl'
  | 'emMaxIters'
  | 'emUnitSim'
  | 'emTapSweep'
  | 'emCalData'
  | 'emSmData'
  | 'emSmDataOriginSig'
  | 'planarAsmConverged'
  | 'planarAsmConvergedOriginSig'
  | 'emSceneData'
  | 'emCncTolData'
  | 'wave3FamilyData'
  | 'emLiveTuneOverrides'
  | 'emLiveTuneOverridesOriginSig'
  | 'symTuneLock'
  | 'hfssHalfSymmetry'
  | 'coaxAutoAsmSummary'
  | 'hydratedCaches'
  | 'setCavityConfig'
  | 'resetCavityConfigFromSpec'
  | 'setDiplexerConfig'
  | 'setEmWizardStep'
  | 'setDimensionFormat'
  | 'setPhysViewportMode'
  | 'setEmTargetRl'
  | 'setEmMaxIters'
  | 'setEmUnitSim'
  | 'setEmTapSweep'
  | 'setEmCalData'
  | 'setEmSmData'
  | 'setPlanarAsmConverged'
  | 'setCoaxAutoAsmSummary'
  | 'setEmSceneData'
  | 'setEmLiveTuneOverrides'
  | 'clearEmLiveTuneOverrides'
  | 'consumeHydratedCache'
  | 'setSymTuneLock'
  | 'setHfssHalfSymmetry'
  | 'setEmCncTolData'
  | 'setWave3FamilyData'
> {
  return {
    cavityConfig: { ...DEFAULT_CAVITY_CONFIG },
    diplexerConfig: {
      ch1F0Mhz: 1950,
      ch1BwMhz: 60,
      ch2F0Mhz: 2140,
      ch2BwMhz: 60,
      order: 4,
      optJunction: true,
    },
    emWizardStep: 5,
    dimensionFormat: 'microstrip',
    physViewportMode: 'k_cal',
    emTargetRl: 18.5,
    emMaxIters: 6,
    emUnitSim: null,
    emTapSweep: null,
    emCalData: null,
    emSmData: null,
    emSmDataOriginSig: null,
    planarAsmConverged: null,
    planarAsmConvergedOriginSig: null,
    emSceneData: null,
    emCncTolData: null,
    wave3FamilyData: { ...EMPTY_WAVE3_FAMILY_DATA },
    emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
    emLiveTuneOverridesOriginSig: null,
    symTuneLock: true,
    hfssHalfSymmetry: false,
    coaxAutoAsmSummary: null,
    hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },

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
          runtime.invalidateReliabilityAnalyses()
        }
        return {
          cavityConfig: next,
          ...(changed && !opts?.preserveEmState ? { emCncTolData: null } : {}),
          ...(effDestructive
            ? {
                emCalData: null,
                emSmData: null,
                emSmDataOriginSig: null,
                monteCarlo: null,
                powerHandling: null,
                thermalDrift: null,
                planarAsmConverged: null,
                planarAsmConvergedOriginSig: null,
                emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
                emLiveTuneOverridesOriginSig: null,
                cmeAppliedIndices: [],
                cmeRecommendedDepths: {},
                tuningTimeline: [],
                activeTimelineId: null,
                staleStages: mergeStaleStages(s.staleStages, {
                  em: '腔体几何/材料已修改',
                  hfss: '腔体几何/材料已修改',
                  debug: '腔体几何/材料已修改',
                  analysis: '腔体几何/材料已修改',
                }),
                dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, {
                  em: false,
                  hfss: false,
                  debug: false,
                  analysis: false,
                }),
              }
            : changed && !opts?.preserveEmState
              ? {
                  staleStages: mergeStaleStages(s.staleStages, {
                    hfss: '螺钉规格/窗口微调/去嵌入设置已修改',
                  }),
                  dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, {
                    hfss: false,
                  }),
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
        emSmDataOriginSig: null,
        emCncTolData: null,
        monteCarlo: null,
        powerHandling: null,
        thermalDrift: null,
        planarAsmConverged: null,
        planarAsmConvergedOriginSig: null,
        coaxAutoAsmSummary: null,
        emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
        emLiveTuneOverridesOriginSig: null,
        cmeAppliedIndices: [],
        cmeRecommendedDepths: {},
        tuningTimeline: [],
        activeTimelineId: null,
        hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
      })),

    setDiplexerConfig: (patch) =>
      set((s) => ({ diplexerConfig: { ...s.diplexerConfig, ...patch } })),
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
              ? 'waveguide_iris'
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
                planarAsmConvergedOriginSig: null,
                emSceneData: null,
                hydratedCaches: { ...s.hydratedCaches, sceneData: false },
                staleStages: mergeStaleStages(s.staleStages, {
                  em: '工艺结构族已切换',
                  hfss: '工艺结构族已切换',
                  analysis: '工艺结构族已切换',
                }),
                dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, {
                  em: false,
                  hfss: false,
                  analysis: false,
                }),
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

    setEmTargetRl: (rl) => set({ emTargetRl: rl }),
    setEmMaxIters: (iters) => set({ emMaxIters: iters }),
    setEmUnitSim: (data) => set({ emUnitSim: data }),
    setEmTapSweep: (data) => set({ emTapSweep: data }),
    setEmCalData: (data) => set({ emCalData: data }),
    setEmSmData: (data) =>
      set((s) => ({
        emSmData: data,
        emSmDataOriginSig: data ? computeDesignFingerprint(s.spec, s.activeMatrix) : null,
        hydratedCaches: data ? { ...s.hydratedCaches, sceneData: false } : s.hydratedCaches,
        ...(data
          ? {
              staleStages: mergeStaleStages(s.staleStages, { em: null }),
              dismissedStaleStages: { ...s.dismissedStaleStages, em: false },
            }
          : {}),
      })),
    setPlanarAsmConverged: (data) =>
      set((s) => ({
        planarAsmConverged: data,
        planarAsmConvergedOriginSig: data
          ? computeDesignFingerprint(s.spec, s.activeMatrix)
          : null,
        hydratedCaches: data ? { ...s.hydratedCaches, sceneData: false } : s.hydratedCaches,
        ...(data
          ? {
              staleStages: mergeStaleStages(s.staleStages, { em: null, hfss: null }),
              dismissedStaleStages: { ...s.dismissedStaleStages, em: false, hfss: false },
            }
          : {}),
      })),
    setCoaxAutoAsmSummary: (summary) => set({ coaxAutoAsmSummary: summary }),
    setEmSceneData: (data) =>
      set((s) => ({
        emSceneData: data,
        ...(data
          ? {
              staleStages: mergeStaleStages(s.staleStages, { em: null }),
              dismissedStaleStages: { ...s.dismissedStaleStages, em: false },
            }
          : {}),
      })),
    setEmLiveTuneOverrides: (patch) =>
      set((s) => ({
        emLiveTuneOverrides: { ...s.emLiveTuneOverrides, ...patch },
        emLiveTuneOverridesOriginSig: computeDesignFingerprint(s.spec, s.activeMatrix),
        staleStages: mergeStaleStages(s.staleStages, {
          hfss: '活调参数已修改，待同步 HFSS',
          debug: '活调参数已修改，待重新求解 S2P',
        }),
        dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, {
          hfss: false,
          debug: false,
        }),
      })),
    clearEmLiveTuneOverrides: () =>
      set((s) => ({
        emLiveTuneOverrides: { ...EMPTY_LIVE_TUNE_OVERRIDES },
        emLiveTuneOverridesOriginSig: null,
        cmeAppliedIndices: [],
        cmeRecommendedDepths: {},
        staleStages: mergeStaleStages(s.staleStages, {
          hfss: '活调覆盖已重置，待同步 HFSS',
          debug: '活调覆盖已重置，待重新求解 S2P',
        }),
        dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, {
          hfss: false,
          debug: false,
        }),
      })),
    consumeHydratedCache: (key) =>
      set((s) => ({
        hydratedCaches: { ...s.hydratedCaches, [key]: false },
      })),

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

    setEmCncTolData: (data) => set({ emCncTolData: data }),
    setWave3FamilyData: (patch) =>
      set((s) => ({
        wave3FamilyData: { ...s.wave3FamilyData, ...patch },
      })),
  }
}
