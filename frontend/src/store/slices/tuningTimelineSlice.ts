/**
 * Closed-Loop Tuning Timeline, CME Screw Writeback & HFSS Companion Coordination Slice.
 */

import {
  clampCmeScrewDepth,
  computeMaxSafeScrewDepth,
  computeSingleCavityClearance,
} from '../../lib/cavityTelemetry'
import type { TuningRoundSnapshot } from '../cavityInvariants'
import {
  computeDesignFingerprint,
  mergeDismissedStaleStages,
  mergeStaleStages,
} from '../filterStore/helpers'
import { trimTimelineWithPins } from '../projectValidation'
import type {
  ActivePlotTab,
  BenchSignalSource,
  FilterWorkbenchState,
  WorkflowStage,
} from '../useFilterStore'

export function createTuningTimelineSlice(
  set: (
    partial:
      | Partial<FilterWorkbenchState>
      | ((s: FilterWorkbenchState) => Partial<FilterWorkbenchState>),
  ) => void,
  get: () => FilterWorkbenchState,
): Pick<
  FilterWorkbenchState,
  | 'recordTuningRound'
  | 'restoreTuningRound'
  | 'clearTuningTimeline'
  | 'markDownstreamStale'
  | 'clearStageStale'
  | 'dismissStageStale'
  | 'setHfssDrawerOpen'
  | 'setHfssPillStatus'
  | 'clearPendingHfssAction'
  | 'triggerCmePullHfss'
  | 'clearPendingCmePull'
  | 'applyCmeScrewRecommendations'
> {
  return {
    recordTuningRound: (entry) =>
      set((s) => {
        const curOv = s.emLiveTuneOverrides
        const normArr = (v: number[] | null | undefined, fb: number[] | null): number[] | null =>
          v !== undefined ? (v ? [...v] : null) : fb ? [...fb] : null
        const resolvedIrisWidths = normArr(entry.irisWidths, curOv.perIrisWidths)
        const resolvedIrisHeights = normArr(entry.irisHeights, curOv.perIrisHeights)
        const resolvedIrisThicknesses = normArr(entry.irisThicknesses, curOv.perIrisThicknesses)
        const resolvedIrisScrewDepths = normArr(entry.irisScrewDepths, curOv.perIrisScrewDepths)
        const resolvedTapHeights: [number, number] | null =
          entry.tapHeights !== undefined
            ? entry.tapHeights
              ? [entry.tapHeights[0], entry.tapHeights[1]]
              : null
            : curOv.overrideTapHeights
              ? [curOv.overrideTapHeights[0], curOv.overrideTapHeights[1]]
              : null
        const resolvedCrossPens: Record<string, number> | null =
          entry.crossPens !== undefined
            ? entry.crossPens
              ? { ...entry.crossPens }
              : null
            : curOv.perCrossPens
              ? { ...curOv.perCrossPens }
              : null
        const resolvedCrossWidths: Record<string, number> | null =
          entry.crossWidths !== undefined
            ? entry.crossWidths
              ? { ...entry.crossWidths }
              : null
            : curOv.perCrossWidths && Object.keys(curOv.perCrossWidths).length > 0
              ? { ...curOv.perCrossWidths }
              : Object.keys(s.cavityConfig.irisWidthsByPair).length > 0
                ? { ...s.cavityConfig.irisWidthsByPair }
                : null

        const sameNumArr = (a: number[] | null | undefined, b: number[] | null | undefined) => {
          const na = a ?? null
          const nb = b ?? null
          if (na === null && nb === null) return true
          if (na === null || nb === null || na.length !== nb.length) return false
          return na.every((v, i) => Math.abs(v - nb[i]) < 1e-3)
        }
        const sameRec = (
          a: Record<string, number> | null | undefined,
          b: Record<string, number> | null | undefined,
        ) => {
          const ka = Object.keys(a ?? {}).sort()
          const kb = Object.keys(b ?? {}).sort()
          if (ka.length !== kb.length) return false
          return ka.every(
            (k, i) => k === kb[i] && Math.abs((a ?? {})[k] - (b ?? {})[k]) < 1e-3,
          )
        }

        const prev = s.tuningTimeline[s.tuningTimeline.length - 1]
        const canMergePrev =
          Boolean(prev) &&
          prev.round > 0 &&
          prev.source === entry.source &&
          sameNumArr(prev.screwDepths, entry.screwDepths) &&
          sameNumArr(prev.rodLengths, entry.rodLengths) &&
          sameNumArr(prev.irisWidths, resolvedIrisWidths) &&
          sameNumArr(prev.irisHeights, resolvedIrisHeights) &&
          sameNumArr(prev.irisThicknesses, resolvedIrisThicknesses) &&
          sameNumArr(prev.irisScrewDepths, resolvedIrisScrewDepths) &&
          sameNumArr(prev.tapHeights, resolvedTapHeights) &&
          sameRec(prev.crossPens, resolvedCrossPens) &&
          sameRec(prev.crossWidths, resolvedCrossWidths)

        if (canMergePrev && prev) {
          const updated: TuningRoundSnapshot = {
            ...prev,
            ...entry,
            screwDepths: [...entry.screwDepths],
            rodLengths: entry.rodLengths ? [...entry.rodLengths] : null,
            irisWidths: resolvedIrisWidths,
            irisHeights: resolvedIrisHeights,
            irisThicknesses: resolvedIrisThicknesses,
            irisScrewDepths: resolvedIrisScrewDepths,
            tapHeights: resolvedTapHeights,
            crossPens: resolvedCrossPens,
            crossWidths: resolvedCrossWidths,
            pinned: Boolean(prev.pinned || entry.pinned || entry.source === 'manual'),
            ts: Date.now(),
          }
          const replaced = trimTimelineWithPins([...s.tuningTimeline.slice(0, -1), updated], 24)
          return {
            tuningTimeline: replaced,
            activeTimelineId: updated.id,
          }
        }

        const maxPrevRound = s.tuningTimeline.reduce((acc, r) => Math.max(acc, r.round), -1)
        const nextRound = maxPrevRound + 1
        const id = `round-${Date.now()}-${nextRound}`
        const item: TuningRoundSnapshot = {
          id,
          round: nextRound,
          ts: Date.now(),
          ...entry,
          screwDepths: [...entry.screwDepths],
          rodLengths: entry.rodLengths ? [...entry.rodLengths] : null,
          irisWidths: resolvedIrisWidths,
          irisHeights: resolvedIrisHeights,
          irisThicknesses: resolvedIrisThicknesses,
          irisScrewDepths: resolvedIrisScrewDepths,
          tapHeights: resolvedTapHeights,
          crossPens: resolvedCrossPens,
          crossWidths: resolvedCrossWidths,
          pinned: Boolean(entry.pinned || nextRound === 0 || entry.source === 'manual'),
        }
        return {
          tuningTimeline: trimTimelineWithPins([...s.tuningTimeline, item], 24),
          activeTimelineId: id,
        }
      }),

    restoreTuningRound: (id) => {
      const s = get()
      const found = s.tuningTimeline.find((r) => r.id === id)
      if (!found) return
      const nextCavityConfig = {
        ...s.cavityConfig,
        irisWidthsByPair:
          found.crossWidths !== undefined
            ? { ...(found.crossWidths ?? {}) }
            : s.cavityConfig.irisWidthsByPair,
      }
      set({
        cavityConfig: nextCavityConfig,
        emLiveTuneOverridesOriginSig: computeDesignFingerprint(s.spec, s.activeMatrix),
        staleStages: mergeStaleStages(s.staleStages, {
          hfss: '已回退调谐轮次，请重新同步全波仿真',
          debug: '已回退调谐轮次，请重新核对实测诊断',
          analysis: '已回退调谐轮次，请重新核对可靠性分析',
        }),
        dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, {
          hfss: false,
          debug: false,
          analysis: false,
        }),
        emLiveTuneOverrides: {
          perScrewDepths: [...found.screwDepths],
          perRodLengths:
            found.rodLengths !== undefined
              ? found.rodLengths
                ? [...found.rodLengths]
                : null
              : s.emLiveTuneOverrides.perRodLengths,
          perIrisWidths:
            found.irisWidths !== undefined
              ? found.irisWidths
                ? [...found.irisWidths]
                : null
              : s.emLiveTuneOverrides.perIrisWidths,
          perIrisHeights:
            found.irisHeights !== undefined
              ? found.irisHeights
                ? [...found.irisHeights]
                : null
              : s.emLiveTuneOverrides.perIrisHeights,
          perIrisThicknesses:
            found.irisThicknesses !== undefined
              ? found.irisThicknesses
                ? [...found.irisThicknesses]
                : null
              : s.emLiveTuneOverrides.perIrisThicknesses,
          perIrisScrewDepths:
            found.irisScrewDepths !== undefined
              ? found.irisScrewDepths
                ? [...found.irisScrewDepths]
                : null
              : s.emLiveTuneOverrides.perIrisScrewDepths,
          overrideTapHeights:
            found.tapHeights !== undefined
              ? found.tapHeights
                ? [found.tapHeights[0], found.tapHeights[1]]
                : null
              : s.emLiveTuneOverrides.overrideTapHeights,
          perCrossPens:
            found.crossPens !== undefined
              ? found.crossPens
                ? { ...found.crossPens }
                : null
              : s.emLiveTuneOverrides.perCrossPens,
          perCrossWidths:
            found.crossWidths !== undefined
              ? found.crossWidths
                ? { ...found.crossWidths }
                : null
              : s.emLiveTuneOverrides.perCrossWidths ?? null,
        },
        activeTimelineId: found.id,
        cmeAppliedIndices: [],
      })
      get().notify(
        'info',
        `已回退至调谐轮次 #${found.round} (${found.label})`,
        '完整几何活调快照已恢复，可点击「② 同步变量」下发至 HFSS',
      )
    },

    clearTuningTimeline: () => set({ tuningTimeline: [], activeTimelineId: null }),

    markDownstreamStale: (fromStage, reason) =>
      set((s) => {
        const stalePatch: Partial<Record<WorkflowStage, string | null>> = {}
        const dismissedPatch: Partial<Record<WorkflowStage, boolean>> = {}
        if (fromStage === 'synth') {
          stalePatch.em = reason
          stalePatch.hfss = reason
          stalePatch.debug = reason
          stalePatch.analysis = reason
          dismissedPatch.em = false
          dismissedPatch.hfss = false
          dismissedPatch.debug = false
          dismissedPatch.analysis = false
        } else if (fromStage === 'em') {
          stalePatch.hfss = reason
          stalePatch.debug = reason
          stalePatch.analysis = reason
          dismissedPatch.hfss = false
          dismissedPatch.debug = false
          dismissedPatch.analysis = false
        } else if (fromStage === 'hfss') {
          stalePatch.debug = reason
          dismissedPatch.debug = false
        }
        return {
          staleStages: mergeStaleStages(s.staleStages, stalePatch),
          dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, dismissedPatch),
        }
      }),

    clearStageStale: (stage) =>
      set((s) =>
        s.staleStages[stage] || s.dismissedStaleStages[stage]
          ? {
              staleStages: mergeStaleStages(s.staleStages, { [stage]: null }),
              dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, {
                [stage]: false,
              }),
            }
          : {},
      ),

    dismissStageStale: (stage) =>
      set((s) =>
        s.staleStages[stage]
          ? {
              dismissedStaleStages: mergeDismissedStaleStages(s.dismissedStaleStages, {
                [stage]: true,
              }),
            }
          : {},
      ),

    setHfssDrawerOpen: (open) => set({ hfssDrawerOpen: open }),
    setHfssPillStatus: (status) => set({ hfssPillStatus: status }),
    clearPendingHfssAction: () => set({ pendingHfssAction: null }),

    triggerCmePullHfss: (mode, openSplit = true) =>
      set((s) => {
        const isCircularWg =
          s.cavityConfig.filterKind === 'waveguide_iris' &&
          s.cavityConfig.waveguideMode === 'circular'
        const effSplit = openSplit && !isCircularWg
        return {
          ...(effSplit
            ? {
                coTuneSplitOpen: true,
                activeStage: 'em' as WorkflowStage,
                activeTab: 'em_3d' as ActivePlotTab,
                benchSource: 'hfss_com' as BenchSignalSource,
                lastTabByStage: { ...s.lastTabByStage, em: 'em_3d' as ActivePlotTab },
                emWizardStep: 5 as const,
                specCollapsed: true,
                specPeekOpen: false,
              }
            : {
                coTuneSplitOpen: false,
                activeStage: 'debug' as WorkflowStage,
                activeTab: 'cme' as ActivePlotTab,
                benchSource: 'hfss_com' as BenchSignalSource,
                lastTabByStage: { ...s.lastTabByStage, debug: 'cme' as ActivePlotTab },
                specCollapsed: s.specModeByStage.debug === 'rail',
                specPeekOpen: false,
              }),
          pendingCmePull: { mode, nonce: Date.now() },
        }
      }),

    clearPendingCmePull: () => set({ pendingCmePull: null }),

    applyCmeScrewRecommendations: (updates, opts) => {
      const s = get()
      const n = Math.max(1, s.spec.order)
      const cav = s.cavityConfig
      const smDesign = (s.emSmData?.final_design ?? null) as Record<string, unknown> | null
      const smRods = Array.isArray(smDesign?.resonator_lengths_mm)
        ? (smDesign.resonator_lengths_mm as number[])
        : null
      const baseRods =
        s.emLiveTuneOverrides.perRodLengths && s.emLiveTuneOverrides.perRodLengths.length === n
          ? s.emLiveTuneOverrides.perRodLengths
          : smRods && smRods.length === n
            ? smRods
            : Array.from({ length: n }, () => cav.rodLengthMm)
      const nextDepths =
        s.emLiveTuneOverrides.perScrewDepths && s.emLiveTuneOverrides.perScrewDepths.length === n
          ? [...s.emLiveTuneOverrides.perScrewDepths]
          : Array.from({ length: n }, () => cav.tuningScrewDepthMm)

      const isMmW = cav.cavityWidthMm < 5.0 || cav.cavityHeightMm < 5.0
      const effCavH =
        typeof smDesign?.cavity_height_mm === 'number' && Number.isFinite(smDesign.cavity_height_mm)
          ? smDesign.cavity_height_mm
          : Math.max(cav.cavityHeightMm, Math.max(...baseRods) + (isMmW ? 0.15 : 0.8))

      const clampDepthForIdx = (idx: number, rawDepth: number) => {
        const rodLen = baseRods[idx] ?? cav.rodLengthMm
        const screwD = cav.tuningScrewDiametersByCavity?.[idx + 1] ?? cav.tuningScrewDiameterMm
        const maxD = computeMaxSafeScrewDepth(cav, effCavH, rodLen, screwD)
        return clampCmeScrewDepth(cav, maxD, rawDepth)
      }

      const updateMap = new Map<number, number>()
      for (const u of updates) {
        if (u.index >= 1 && u.index <= n && Number.isFinite(u.depthMm)) {
          updateMap.set(u.index - 1, u.depthMm)
        }
      }

      const appliedIndices = new Set<number>()
      if (opts.symmetric) {
        for (const [idx, val] of updateMap.entries()) {
          const mirror = n - 1 - idx
          const pairVal = updateMap.has(mirror) ? 0.5 * (val + (updateMap.get(mirror) ?? val)) : val
          nextDepths[idx] = clampDepthForIdx(idx, pairVal)
          nextDepths[mirror] = clampDepthForIdx(mirror, pairVal)
          appliedIndices.add(idx + 1)
          appliedIndices.add(mirror + 1)
        }
      } else {
        for (const [idx, val] of updateMap.entries()) {
          nextDepths[idx] = clampDepthForIdx(idx, val)
          appliedIndices.add(idx + 1)
        }
      }

      let minClearanceMm = Infinity
      for (let i = 0; i < n; i++) {
        const rodLen = baseRods[i] ?? cav.rodLengthMm
        const screwD = cav.tuningScrewDiametersByCavity?.[i + 1] ?? cav.tuningScrewDiameterMm
        const clr = computeSingleCavityClearance(cav, effCavH, rodLen, nextDepths[i], screwD)
        if (clr < minClearanceMm) minClearanceMm = clr
      }
      if (!Number.isFinite(minClearanceMm)) minClearanceMm = 0

      set((prev) => ({
        emLiveTuneOverridesOriginSig: computeDesignFingerprint(prev.spec, prev.activeMatrix),
        emLiveTuneOverrides: {
          ...prev.emLiveTuneOverrides,
          perScrewDepths: nextDepths,
        },
        symTuneLock: opts.symmetric,
        cmeAppliedIndices: Array.from(appliedIndices).sort((a, b) => a - b),
        activeStage: 'em',
        activeTab: 'em_3d',
        lastTabByStage: { ...prev.lastTabByStage, em: 'em_3d' },
        specCollapsed: prev.coTuneSplitOpen ? true : prev.specModeByStage.em === 'rail',
        specPeekOpen: false,
        emWizardStep: 5,
        staleStages: mergeStaleStages(prev.staleStages, {
          em: null,
          hfss: opts.postAction === 'apply_only' ? '螺钉已更新，待同步 HFSS' : null,
          debug: '螺钉已更新，待重新求解 S2P',
        }),
        dismissedStaleStages: mergeDismissedStaleStages(prev.dismissedStaleStages, {
          em: false,
          hfss: false,
          debug: false,
        }),
        pendingHfssAction:
          opts.postAction === 'sync_hfss'
            ? { mode: 'sync', nonce: Date.now() }
            : opts.postAction === 'sync_and_solve'
              ? { mode: 'solve', nonce: Date.now() }
              : null,
      }))

      get().recordTuningRound({
        label: opts.symmetric ? 'CME 回写 (对称)' : 'CME 回写',
        source: 'cme',
        screwDepths: [...nextDepths],
        rodLengths: [...baseRods],
      })

      const actionDesc =
        opts.postAction === 'sync_and_solve'
          ? '并触发 HFSS 变量同步与求解'
          : opts.postAction === 'sync_hfss'
            ? '并同步至当前 HFSS 窗口'
            : '（已切换至 ② Tab 3 活调螺钉架）'
      get().notify(
        minClearanceMm < 0.5 && cav.postStyle !== 'hollow_post' ? 'warning' : 'success',
        `已回写 ${appliedIndices.size} 个腔体螺钉建议值 ${actionDesc}`,
        `最小螺钉间隙 ${minClearanceMm.toFixed(2)} mm${opts.symmetric ? ' · 已按对称对取均值' : ''}`,
      )

      return { appliedCount: appliedIndices.size, minClearanceMm }
    },
  }
}
