/**
 * Project Workspace Persistence & .rfproj.json v2-v5 Import/Export Slice.
 */

import { deleteJsonEnvelope, getJsonEnvelope, postJsonEnvelope } from '../../lib/apiClient'
import { downloadTextBlob } from '../../lib/download'
import { EpochGuard } from '../../lib/requestEpoch'
import { deriveDefaultMasks } from '../../lib/rfMetrics'
import { EMPTY_WAVE3_FAMILY_DATA, sanitizeWave3FamilyData } from '../../lib/wave3FamilyPersistence'
import { sanitizeTopDielectricPreset } from '../../lib/payloads/coaxDielectric'
import type {
  FilterSpec,
  ManagedProjectSummary,
  ProjectFile,
} from '../../types/filter'
import {
  type CavityDesignConfig,
  DEFAULT_CAVITY_CONFIG,
  EMPTY_LIVE_TUNE_OVERRIDES,
  type EmLiveTuneOverrides,
  type TuningRoundSnapshot,
  sanitizeCavityMaterial,
  sanitizeScrewMaterial,
} from '../cavityInvariants'
import {
  CURRENT_GEOMETRY_BUILDER_VERSION,
  sanitizeNonNegativePairNumberMap,
  sanitizePairNumberMap,
  validateProjectFile,
} from '../projectValidation'
import {
  EMPTY_DISMISSED_STALE_STAGES,
  computeDesignFingerprint,
  selectFreshDesignData,
} from '../filterStore/helpers'
import {
  type ActivePlotTab,
  type BenchSignalSource,
  type FilterWorkbenchState,
  type NonCoaxialDimMode,
  type ReliabilitySubMode,
  STAGE_DEFAULT_TAB,
  TAB_TO_STAGE,
  type WorkflowStage,
} from '../useFilterStore'

export interface ProjectPersistenceSliceDeps {
  defaultSpec: FilterSpec
  emptyStaleStages: Record<WorkflowStage, string | null>
  synthEpoch: EpochGuard
  simEpoch: EpochGuard
  cloneMatrix: (m: number[][]) => number[][]
  triggerLiveSim: (mat: number[][]) => void
  invalidateTimeDomain: () => void
  clearPendingHttpSim: () => void
}

export function createProjectPersistenceSlice(
  set: (partial: Partial<FilterWorkbenchState> | ((s: FilterWorkbenchState) => Partial<FilterWorkbenchState>)) => void,
  get: () => FilterWorkbenchState,
  deps: ProjectPersistenceSliceDeps,
): Pick<
  FilterWorkbenchState,
  | 'fetchManagedProjects'
  | 'saveManagedProject'
  | 'openManagedProject'
  | 'deleteManagedProject'
  | 'exportProjectJson'
  | 'importProjectJson'
> {
  const {
    defaultSpec: DEFAULT_SPEC,
    emptyStaleStages: EMPTY_STALE_STAGES,
    synthEpoch,
    simEpoch,
    cloneMatrix,
    triggerLiveSim,
    invalidateTimeDomain,
    clearPendingHttpSim,
  } = deps
  void deriveDefaultMasks
  void EMPTY_WAVE3_FAMILY_DATA
  const openProjectEpoch = new EpochGuard()
  const importProjectEpoch = new EpochGuard()
  return {
    fetchManagedProjects: async () => {
      try {
        const { data } = await getJsonEnvelope<ManagedProjectSummary[]>('/api/v1/projects', {
          timeoutMs: 15_000,
        })
        if (Array.isArray(data)) {
          set({ managedProjects: data })
        }
      } catch {
        // Offline or backend starting
      }
    },

    saveManagedProject: async (explicitId) => {
      const s = get()
      const startImportNonce = s.projectImportNonce
      const startOpenEpoch = openProjectEpoch.current()
      const startImportEpoch = importProjectEpoch.current()
      const slugBase =
        explicitId?.trim() ||
        s.currentProjectId ||
        s.spec.name
          .toLowerCase()
          .replace(/[^a-z0-9_-]+/g, '_')
          .replace(/^_+|_+$/g, '')
          .slice(0, 64) ||
        'rf_filter_project'
      const freshDesign = selectFreshDesignData(s)
      const bundle = {
        schema_version: 5 as const,
        project_id: slugBase,
        name: s.spec.name,
        saved_at: new Date().toISOString(),
        structure: {
          geometry_builder_version: CURRENT_GEOMETRY_BUILDER_VERSION,
          spec: s.spec,
          span_factor: s.spanFactor,
          num_points: s.numPoints,
          synthesis_stale: Boolean(s.staleStages.synth),
          active_matrix:
            s.activeMatrix && s.activeMatrix.length === s.spec.order + 2 ? s.activeMatrix : null,
          masks: s.masks,
          cavity_config: s.cavityConfig as unknown as Record<string, unknown>,
          topology_node_positions: s.topologyNodePositions,
          active_stage: s.activeStage,
          active_tab: s.activeTab,
          reliability_sub_mode: s.reliabilitySubMode,
          predistort_qu: s.predistortQu,
          em_wizard_step: s.emWizardStep,
          em_target_rl: s.emTargetRl,
          em_max_iters: s.emMaxIters,
          em_live_tune_overrides: freshDesign.emLiveTuneOverrides,
          sym_tune_lock: s.symTuneLock,
          hfss_half_symmetry: s.hfssHalfSymmetry,
          tuning_timeline: s.tuningTimeline,
          active_timeline_id: s.activeTimelineId,
          diplexer_config: s.diplexerConfig,
        },
        data: {
          synthesized_baseline: s.synthesizedBaseline,
          golden_result: s.goldenResult,
          polynomials: s.polynomials,
          response: s.response,
          diagnostics: s.diagnostics,
          snapshots: s.snapshots,
          plot_markers: s.plotMarkers,
          time_domain: s.timeDomain,
          monte_carlo: s.monteCarlo,
          power_handling: s.powerHandling,
          thermal_drift: s.thermalDrift,
          em_unit_sim: s.emUnitSim,
          em_tap_sweep: s.emTapSweep,
          em_calibration: s.emCalData,
          em_space_mapping: freshDesign.emSmData,
          em_space_mapping_origin_sig: s.emSmDataOriginSig,
          coax_auto_asm_summary: s.coaxAutoAsmSummary as unknown as Record<string, unknown> | null,
          planar_asm_converged: freshDesign.planarAsmConverged as unknown as Record<string, unknown> | null,
          planar_asm_converged_origin_sig: s.planarAsmConvergedOriginSig,
          em_live_tune_overrides_origin_sig: s.emLiveTuneOverridesOriginSig,
          // Omit raw 3D mesh triangle arrays (300KB-2MB) from saved project files:
          // geometry is deterministically rebuilt from cavity_config in ~15 ms on demand.
          em_scene_data: null,
          em_cnc_tol: s.emCncTolData,
          wave3_family_data: s.wave3FamilyData,
          cat_session: freshDesign.catSessionData,
          cat_session_origin_sig: s.catSessionDataOriginSig,
          cme_s2p_text: s.cmeS2pText || null,
          cme_source_label: s.cmeSourceLabel || null,
          cme_result: freshDesign.cmeResultData,
          cme_result_origin_sig: s.cmeResultDataOriginSig,
          cme_applied_indices: s.cmeAppliedIndices,
          cme_recommended_depths: s.cmeRecommendedDepths,
        },
      }
      try {
        const { data: savedSummary } = await postJsonEnvelope<ManagedProjectSummary>(
          `/api/v1/projects/${encodeURIComponent(slugBase)}/save`,
          bundle,
          { fallbackError: '保存工程到工作区失败', timeoutMs: 30_000 },
        )
        if (!savedSummary) {
          throw new Error('保存工程到工作区失败')
        }
        // Guard against concurrent openManagedProject / importProjectJson superseding currentProjectId
        if (
          get().projectImportNonce === startImportNonce &&
          openProjectEpoch.isCurrent(startOpenEpoch) &&
          importProjectEpoch.isCurrent(startImportEpoch)
        ) {
          set({ currentProjectId: savedSummary.project_id })
        }
        await get().fetchManagedProjects()
        let savedLoc = ''
        try {
          const { data: wsData } = await getJsonEnvelope<{ projects_dir?: string }>(
            '/api/v1/projects/workspace',
            { timeoutMs: 10_000 },
          )
          if (wsData?.projects_dir) {
            savedLoc = ` · 位置: ${wsData.projects_dir}\\${savedSummary.project_id}`
          }
        } catch {
          // Non-fatal
        }
        get().notify(
          'success',
          `工程已保存至工作区 (${savedSummary.project_id})`,
          `结构 ${savedSummary.structure_files.length} 个 · 数据 ${savedSummary.data_files.length} 个${savedLoc}`,
        )
        return savedSummary.project_id
      } catch (e) {
        get().notify('error', '保存工作区工程失败', e instanceof Error ? e.message : String(e))
        return null
      }
    },

    openManagedProject: async (projectId) => {
      const myEpoch = openProjectEpoch.next()
      const importEpochAtStart = importProjectEpoch.current()
      try {
        const { data: projData } = await getJsonEnvelope<Record<string, unknown>>(
          `/api/v1/projects/${encodeURIComponent(projectId)}`,
          { fallbackError: '加载工作区工程失败', timeoutMs: 30_000 },
        )
        if (!openProjectEpoch.isCurrent(myEpoch) || !importProjectEpoch.isCurrent(importEpochAtStart)) {
          return
        }
        if (!projData) {
          throw new Error('加载工作区工程失败')
        }
        const expectedImportEpoch = importProjectEpoch.current() + 1
        const ok = await get().importProjectJson(JSON.stringify(projData))
        if (
          !openProjectEpoch.isCurrent(myEpoch) ||
          !importProjectEpoch.isCurrent(expectedImportEpoch) ||
          !ok
        ) {
          return
        }
        set({ currentProjectId: projectId })
        get().notify('success', `已加载工作区工程：${String(projData.name ?? projectId)}`, '结构与全部仿真/CAT/CME 数据已同步恢复')
      } catch (e) {
        if (!openProjectEpoch.isCurrent(myEpoch)) return
        get().notify('error', '打开工作区工程失败', e instanceof Error ? e.message : String(e))
      }
    },

    deleteManagedProject: async (projectId) => {
      try {
        await deleteJsonEnvelope(`/api/v1/projects/${encodeURIComponent(projectId)}`, {
          fallbackError: '删除工程失败',
          timeoutMs: 20_000,
        })
        set((s) => ({
          currentProjectId: s.currentProjectId === projectId ? null : s.currentProjectId,
        }))
        await get().fetchManagedProjects()
        get().notify('info', `已移除工作区工程 ${projectId}`)
      } catch (e) {
        get().notify('error', '删除工作区工程失败', e instanceof Error ? e.message : String(e))
      }
    },

  exportProjectJson: () => {
      const s = get()
      const freshDesign = selectFreshDesignData(s)
      const dataBundle = {
        synthesized_baseline: s.synthesizedBaseline,
        golden_result: s.goldenResult,
        polynomials: s.polynomials,
        response: s.response,
        diagnostics: s.diagnostics,
        time_domain: s.timeDomain,
        monte_carlo: s.monteCarlo,
        power_handling: s.powerHandling,
        thermal_drift: s.thermalDrift,
        em_unit_sim: s.emUnitSim,
        em_tap_sweep: s.emTapSweep,
        em_calibration: s.emCalData,
        em_space_mapping: freshDesign.emSmData,
        em_space_mapping_origin_sig: s.emSmDataOriginSig,
        coax_auto_asm_summary: s.coaxAutoAsmSummary as unknown as Record<string, unknown> | null,
        planar_asm_converged: freshDesign.planarAsmConverged as unknown as Record<string, unknown> | null,
        planar_asm_converged_origin_sig: s.planarAsmConvergedOriginSig,
        em_live_tune_overrides_origin_sig: s.emLiveTuneOverridesOriginSig,
        // Omit raw 3D mesh triangle arrays from exported .rfproj.json (re-hydrated on open).
        em_scene_data: null,
        em_cnc_tol: s.emCncTolData,
        wave3_family_data: s.wave3FamilyData,
        cat_session: freshDesign.catSessionData,
        cat_session_origin_sig: s.catSessionDataOriginSig,
        cme_s2p_text: s.cmeS2pText || null,
        cme_source_label: s.cmeSourceLabel || null,
        cme_result: freshDesign.cmeResultData,
        cme_result_origin_sig: s.cmeResultDataOriginSig,
        cme_applied_indices: s.cmeAppliedIndices,
        cme_recommended_depths: s.cmeRecommendedDepths,
      }
      const overridesClone = {
        perScrewDepths: freshDesign.emLiveTuneOverrides.perScrewDepths
          ? [...freshDesign.emLiveTuneOverrides.perScrewDepths]
          : null,
        perRodLengths: freshDesign.emLiveTuneOverrides.perRodLengths
          ? [...freshDesign.emLiveTuneOverrides.perRodLengths]
          : null,
        perIrisWidths: freshDesign.emLiveTuneOverrides.perIrisWidths
          ? [...freshDesign.emLiveTuneOverrides.perIrisWidths]
          : null,
        perIrisHeights: freshDesign.emLiveTuneOverrides.perIrisHeights
          ? [...freshDesign.emLiveTuneOverrides.perIrisHeights]
          : null,
        perIrisThicknesses: freshDesign.emLiveTuneOverrides.perIrisThicknesses
          ? [...freshDesign.emLiveTuneOverrides.perIrisThicknesses]
          : null,
        perIrisScrewDepths: freshDesign.emLiveTuneOverrides.perIrisScrewDepths
          ? [...freshDesign.emLiveTuneOverrides.perIrisScrewDepths]
          : null,
        overrideTapHeights: freshDesign.emLiveTuneOverrides.overrideTapHeights
          ? [
              freshDesign.emLiveTuneOverrides.overrideTapHeights[0],
              freshDesign.emLiveTuneOverrides.overrideTapHeights[1],
            ]
          : null,
        perCrossPens: freshDesign.emLiveTuneOverrides.perCrossPens
          ? { ...freshDesign.emLiveTuneOverrides.perCrossPens }
          : null,
        perCrossWidths: freshDesign.emLiveTuneOverrides.perCrossWidths
          ? { ...freshDesign.emLiveTuneOverrides.perCrossWidths }
          : null,
      } as ProjectFile['em_live_tune_overrides']
      const exportActiveMatrix =
        s.activeMatrix && s.activeMatrix.length === s.spec.order + 2 ? s.activeMatrix : null
      const project: ProjectFile = {
        schema_version: 5,
        project_id: s.currentProjectId ?? undefined,
        geometry_builder_version: CURRENT_GEOMETRY_BUILDER_VERSION,
        saved_at: new Date().toISOString(),
        structure: {
          spec: s.spec,
          span_factor: s.spanFactor,
          num_points: s.numPoints,
          synthesis_stale: Boolean(s.staleStages.synth),
          active_matrix: exportActiveMatrix,
          masks: s.masks,
          cavity_config: s.cavityConfig as unknown as Record<string, unknown>,
          topology_node_positions: s.topologyNodePositions,
          em_live_tune_overrides: overridesClone,
          sym_tune_lock: s.symTuneLock,
          hfss_half_symmetry: s.hfssHalfSymmetry,
          tuning_timeline: s.tuningTimeline,
          active_timeline_id: s.activeTimelineId,
          diplexer_config: s.diplexerConfig,
        },
        data: dataBundle,
        spec: s.spec,
        span_factor: s.spanFactor,
        num_points: s.numPoints,
        synthesis_stale: Boolean(s.staleStages.synth),
        active_matrix: exportActiveMatrix,
        masks: s.masks,
        snapshots: s.snapshots,
        cavity_config: s.cavityConfig as unknown as Record<string, unknown>,
        topology_node_positions: s.topologyNodePositions,
        active_stage: s.activeStage,
        active_tab: s.activeTab,
        reliability_sub_mode: s.reliabilitySubMode,
        predistort_qu: s.predistortQu,
        em_wizard_step: s.emWizardStep,
        em_target_rl: s.emTargetRl,
        em_max_iters: s.emMaxIters,
        em_live_tune_overrides: overridesClone,
        sym_tune_lock: s.symTuneLock,
        hfss_half_symmetry: s.hfssHalfSymmetry,
        tuning_timeline: s.tuningTimeline as ProjectFile['tuning_timeline'],
        active_timeline_id: s.activeTimelineId,
        plot_markers: s.plotMarkers,
        diplexer_config: s.diplexerConfig,
        cached_results: dataBundle,
      }
      downloadTextBlob(
        `${s.spec.name.replace(/[^a-zA-Z0-9_-]+/g, '_') || 'filter'}.rfproj.json`,
        JSON.stringify(project, null, 2),
        'application/json;charset=utf-8',
      )
    },

    importProjectJson: async (jsonText) => {
      const myImportEpoch = importProjectEpoch.next()
      try {
        const parsed = validateProjectFile(JSON.parse(jsonText))
        // A pending design may have been saved again after its obsolete response was cleared.
        // Keep independent measurements, but never restore derived results for the old spec.
        const saved = parsed.cached_results
        const cached: ProjectFile['cached_results'] = parsed.synthesis_stale
          ? {
              cme_s2p_text: saved?.cme_s2p_text,
              cme_source_label: saved?.cme_source_label,
              cat_session: saved?.cat_session,
              cat_session_origin_sig: saved?.cat_session_origin_sig,
              wave3_family_data: saved?.wave3_family_data,
              cme_result: saved?.cme_result,
              cme_result_origin_sig: saved?.cme_result_origin_sig,
            }
          : saved
        const rawCav = (parsed.cavity_config ?? {}) as Record<string, unknown>
        // Backwards-compat guard: merge older .rfproj.json safely with defaults and NEVER
        // reinterpret irisWidthsByPair["2-5"] (window width) as crossProbePensByPair["2-5"]!
        const mergedMaterial = sanitizeCavityMaterial(rawCav.material, DEFAULT_CAVITY_CONFIG.material)
        const mergedResonatorMaterial = sanitizeCavityMaterial(
          rawCav.resonatorMaterial ?? rawCav.resonator_material,
          mergedMaterial,
        )
        const mergedScrewMaterial = sanitizeScrewMaterial(
          rawCav.screwMaterial ?? rawCav.screw_material,
          DEFAULT_CAVITY_CONFIG.screwMaterial,
        )
        const mergedWaveportDeembed =
          typeof rawCav.waveportDeembed === 'boolean'
            ? rawCav.waveportDeembed
            : typeof rawCav.waveport_deembed === 'boolean'
              ? rawCav.waveport_deembed
              : DEFAULT_CAVITY_CONFIG.waveportDeembed
        const mergedIrisScrewDiam =
          typeof rawCav.irisScrewDiameterMm === 'number' && Number.isFinite(rawCav.irisScrewDiameterMm)
            ? Number(Math.max(0.6, Math.min(12.0, rawCav.irisScrewDiameterMm)).toFixed(2))
            : null
        const mergedTuningDiamByCav: Record<number, number> = {}
        if (
          rawCav.tuningScrewDiametersByCavity &&
          typeof rawCav.tuningScrewDiametersByCavity === 'object' &&
          !Array.isArray(rawCav.tuningScrewDiametersByCavity)
        ) {
          for (const [k, v] of Object.entries(rawCav.tuningScrewDiametersByCavity as Record<string, unknown>)) {
            const ci = Number(k)
            const dv = Number(v)
            if (Number.isInteger(ci) && ci >= 1 && ci <= 20 && Number.isFinite(dv) && dv >= 0.6 && dv <= 12.0) {
              mergedTuningDiamByCav[ci] = Number(dv.toFixed(2))
            }
          }
        }
        const sanitizeOptWall = (camelVal: unknown, snakeVal: unknown): number | null => {
          const raw = camelVal !== undefined && camelVal !== null ? camelVal : snakeVal
          if (typeof raw === 'number' && Number.isFinite(raw)) {
            return Number(Math.max(0.4, Math.min(30.0, raw)).toFixed(2))
          }
          return null
        }
        const rawTdEnabled = Boolean(
          (rawCav.topDielEnabled ?? rawCav.top_diel_enabled) === true &&
            (rawCav.postStyle ?? 'straight_rod') === 'straight_rod' &&
            (rawCav.postCrossSection ?? 'circular') === 'circular',
        )
        const sanitizeOptPos = (camelVal: unknown, snakeVal: unknown, minV: number, maxV: number): number | null => {
          const raw = camelVal !== undefined && camelVal !== null ? camelVal : snakeVal
          if (typeof raw === 'number' && Number.isFinite(raw)) {
            return Number(Math.max(minV, Math.min(maxV, raw)).toFixed(3))
          }
          return null
        }
        const mergedTopDielEr = (() => {
          const raw = rawCav.topDielEr ?? rawCav.top_diel_er
          return typeof raw === 'number' && Number.isFinite(raw)
            ? Number(Math.max(1.0, Math.min(200.0, raw)).toFixed(4))
            : DEFAULT_CAVITY_CONFIG.topDielEr
        })()
        const mergedTopDielTanD = (() => {
          const raw = rawCav.topDielTanD ?? rawCav.top_diel_tan_d
          return typeof raw === 'number' && Number.isFinite(raw)
            ? Number(Math.max(0.0, Math.min(0.2, raw)).toFixed(6))
            : DEFAULT_CAVITY_CONFIG.topDielTanD
        })()
        const mergedTopDielThickness = (() => {
          const raw = rawCav.topDielThicknessMm ?? rawCav.top_diel_thickness_mm
          return typeof raw === 'number' && Number.isFinite(raw)
            ? Number(Math.max(0.05, Math.min(100.0, raw)).toFixed(3))
            : DEFAULT_CAVITY_CONFIG.topDielThicknessMm
        })()
        const mergedTopDielAirGap = (() => {
          const raw = rawCav.topDielTargetAirGapMm ?? rawCav.top_diel_target_air_gap_mm
          return typeof raw === 'number' && Number.isFinite(raw)
            ? Number(Math.max(0.08, Math.min(20.0, raw)).toFixed(3))
            : DEFAULT_CAVITY_CONFIG.topDielTargetAirGapMm
        })()
        const mergedCavity: CavityDesignConfig = {
          ...DEFAULT_CAVITY_CONFIG,
          ...(rawCav as Partial<CavityDesignConfig>),
          waveguideMode: rawCav.waveguideMode === 'circular' ? 'circular' : 'rect',
          circularDualMode: rawCav.circularDualMode === true,
          material: mergedMaterial,
          resonatorMaterial: mergedResonatorMaterial,
          screwMaterial: mergedScrewMaterial,
          waveportDeembed: mergedWaveportDeembed,
          coverThicknessMm: sanitizeOptWall(rawCav.coverThicknessMm, rawCav.cover_thickness_mm),
          sideWallThicknessMm: sanitizeOptWall(rawCav.sideWallThicknessMm, rawCav.side_wall_thickness_mm),
          portWallThicknessMm: sanitizeOptWall(rawCav.portWallThicknessMm, rawCav.port_wall_thickness_mm),
          irisScrewDiameterMm: mergedIrisScrewDiam,
          tuningScrewDiametersByCavity: mergedTuningDiamByCav,
          irisScrewDiametersByPair: sanitizePairNumberMap(rawCav.irisScrewDiametersByPair),
          irisScrewDepthsByPair: sanitizeNonNegativePairNumberMap(rawCav.irisScrewDepthsByPair),
          irisWidthsByPair: sanitizePairNumberMap(rawCav.irisWidthsByPair),
          postSpacingsByPair: sanitizePairNumberMap(rawCav.postSpacingsByPair),
          channelMode:
            rawCav.channelMode === 'open_channel' ||
            (rawCav.crossCouplingStyle === 'interdigital_inline' &&
              typeof rawCav.irisThicknessMm === 'number' &&
              rawCav.irisThicknessMm <= 1e-6)
              ? 'open_channel'
              : 'iris_septum',
          endWallClearanceMm:
            typeof rawCav.endWallClearanceMm === 'number' &&
            Number.isFinite(rawCav.endWallClearanceMm) &&
            rawCav.endWallClearanceMm > 0.2
              ? rawCav.endWallClearanceMm
              : null,
          irisHeightsByPair: {},
          irisThicknessesByPair: sanitizePairNumberMap(rawCav.irisThicknessesByPair),
          crossProbePensByPair: sanitizePairNumberMap(rawCav.crossProbePensByPair),
          topDielEnabled: rawTdEnabled,
          topDielPreset: sanitizeTopDielectricPreset(rawCav.topDielPreset ?? rawCav.top_diel_preset),
          topDielEr: mergedTopDielEr,
          topDielTanD: mergedTopDielTanD,
          topDielOdMm: sanitizeOptPos(rawCav.topDielOdMm, rawCav.top_diel_od_mm, 0.4, 450.0),
          topDielIdMm: sanitizeOptPos(rawCav.topDielIdMm, rawCav.top_diel_id_mm, 0.0, 400.0),
          topDielThicknessMm: mergedTopDielThickness,
          topDielTargetAirGapMm: mergedTopDielAirGap,
        }
        const restoredOverrides: EmLiveTuneOverrides = parsed.em_live_tune_overrides
          ? {
              perScrewDepths: parsed.em_live_tune_overrides.perScrewDepths
                ? [...parsed.em_live_tune_overrides.perScrewDepths]
                : null,
              perRodLengths: parsed.em_live_tune_overrides.perRodLengths
                ? [...parsed.em_live_tune_overrides.perRodLengths]
                : null,
              perIrisWidths: parsed.em_live_tune_overrides.perIrisWidths
                ? [...parsed.em_live_tune_overrides.perIrisWidths]
                : null,
              perIrisHeights: null,
              perIrisThicknesses: parsed.em_live_tune_overrides.perIrisThicknesses
                ? [...parsed.em_live_tune_overrides.perIrisThicknesses]
                : null,
              perIrisScrewDepths: parsed.em_live_tune_overrides.perIrisScrewDepths
                ? [...parsed.em_live_tune_overrides.perIrisScrewDepths]
                : null,
              overrideTapHeights: parsed.em_live_tune_overrides.overrideTapHeights
                ? [
                    parsed.em_live_tune_overrides.overrideTapHeights[0],
                    parsed.em_live_tune_overrides.overrideTapHeights[1],
                  ]
                : null,
              perCrossPens: parsed.em_live_tune_overrides.perCrossPens
                ? { ...parsed.em_live_tune_overrides.perCrossPens }
                : null,
              perCrossWidths: parsed.em_live_tune_overrides.perCrossWidths
                ? { ...parsed.em_live_tune_overrides.perCrossWidths }
                : null,
            }
          : { ...EMPTY_LIVE_TUNE_OVERRIDES }
        const restoredTimeline: TuningRoundSnapshot[] = parsed.tuning_timeline
          ? [...parsed.tuning_timeline]
          : []
        const restoredActiveTimelineId = parsed.active_timeline_id ?? null
        const sceneCacheFresh = Boolean(
          cached?.em_scene_data &&
            parsed.geometry_builder_version === CURRENT_GEOMETRY_BUILDER_VERSION,
        )
        const cachedUnitObj =
          cached?.em_unit_sim && typeof cached.em_unit_sim === 'object'
            ? (cached.em_unit_sim as Record<string, unknown>)
            : null
        const unitSimCacheFresh = Boolean(
          cachedUnitObj &&
            (!mergedCavity.topDielEnabled || typeof cachedUnitObj.dielectric_pe === 'number'),
        )
        const rawRestoredTab =
          parsed.active_tab && parsed.active_tab in TAB_TO_STAGE
            ? (parsed.active_tab as ActivePlotTab)
            : undefined
        const restoredTab: ActivePlotTab | undefined =
          rawRestoredTab === 'time_domain'
            ? 'reliability'
            : rawRestoredTab === 'smith'
              ? 'sparam'
              : rawRestoredTab
        const restoredReliabilitySub: ReliabilitySubMode | undefined =
          rawRestoredTab === 'time_domain' ? 'tdr' : parsed.reliability_sub_mode
        const restoredStage: WorkflowStage | undefined =
          parsed.active_stage === 'hfss'
            ? 'hfss'
            : restoredTab
              ? TAB_TO_STAGE[restoredTab]
              : parsed.active_stage
        const effectiveRestoredTab: ActivePlotTab | undefined =
          restoredTab ?? (restoredStage ? STAGE_DEFAULT_TAB[restoredStage] : undefined)
        const restoredWizardStep: 1 | 2 | 3 | 4 | 5 =
          parsed.em_wizard_step === 4 ? 5 : (parsed.em_wizard_step ?? 1)
        const restoredDimensionFormat: NonCoaxialDimMode =
          mergedCavity.filterKind === 'waveguide_iris'
            ? 'waveguide'
            : mergedCavity.filterKind === 'microstrip_stepped_lpf' ||
                mergedCavity.filterKind === 'microstrip_radial_stub' ||
                mergedCavity.filterKind === 'microstrip_spiral_lc' ||
                parsed.spec?.filter_type === 'lowpass'
              ? 'lpf'
              : 'microstrip'
        const restoredBenchSource: BenchSignalSource = (() => {
          if (effectiveRestoredTab === 'cat') return 'vna_cat'
          if (cached?.cme_s2p_text) {
            const label = cached.cme_source_label ?? ''
            if (/hfss/i.test(label)) return 'hfss_com'
            if (label.includes('合成') || label.includes('噪声') || /synth/i.test(label)) {
              return 'synth_noise'
            }
            return 's2p_file'
          }
          return 'hfss_com'
        })()

        // If v3/v4/v5 project contains saved simulation results, hydrate directly
        // (including matrix-less planar LPF projects where active_matrix is null — P1-16!)
        const isMatrixlessLpf =
          parsed.spec?.filter_type === 'lowpass' ||
          mergedCavity.filterKind === 'microstrip_stepped_lpf' ||
          mergedCavity.filterKind === 'microstrip_radial_stub' ||
          mergedCavity.filterKind === 'microstrip_spiral_lc'
        const hasCachedSynth = Boolean(
          cached &&
            cached.response &&
            ((cached.golden_result && parsed.active_matrix) || isMatrixlessLpf),
        )

        if ((parsed.synthesis_stale || hasCachedSynth) && cached) {
          invalidateTimeDomain()
          synthEpoch.invalidate()
          simEpoch.invalidate()
          clearPendingHttpSim()
          const mat = parsed.active_matrix ? cloneMatrix(parsed.active_matrix) : null
          const golden = cached.golden_result ?? null
          const restoredSpec: FilterSpec = { ...DEFAULT_SPEC, ...parsed.spec }
          const restoredFingerprint = computeDesignFingerprint(
            restoredSpec,
            mat ?? golden?.matrix ?? null,
          )
          const bindOriginSig = (
            stored: string | null | undefined,
            hasData: boolean,
          ): string | null => {
            if (!hasData || parsed.synthesis_stale) return null
            if (typeof stored === 'string' && stored.length > 0) return stored
            if (stored === undefined) return restoredFingerprint
            return null
          }
          set((s) => ({
            spec: restoredSpec,
            orderExcursionMemory: null,
            spanFactor: parsed.span_factor ?? s.spanFactor,
            numPoints: parsed.num_points ?? s.numPoints,
            masks: parsed.masks,
            masksCustomized: true,
            snapshots: parsed.snapshots,
            topologyNodePositions: parsed.topology_node_positions ?? {},
            cavityConfig: mergedCavity,
            diplexerConfig: parsed.diplexer_config ?? s.diplexerConfig,
            plotMarkers: parsed.plot_markers ?? [],
            activeStage: restoredStage ?? s.activeStage,
            activeTab: effectiveRestoredTab ?? s.activeTab,
            dimensionFormat: restoredDimensionFormat,
            benchSource: restoredBenchSource,
            lastTabByStage:
              restoredStage && effectiveRestoredTab
                ? { ...s.lastTabByStage, [restoredStage]: effectiveRestoredTab }
                : s.lastTabByStage,
            reliabilitySubMode: restoredReliabilitySub ?? s.reliabilitySubMode,
            predistortQu: parsed.predistort_qu ?? null,
            emWizardStep: restoredWizardStep,
            emTargetRl: parsed.em_target_rl ?? s.emTargetRl,
            emMaxIters: parsed.em_max_iters ?? s.emMaxIters,
            synthesizedBaseline: cached.synthesized_baseline ?? golden,
            goldenResult: golden,
            activeMatrix: mat,
            customTopologyMask:
              parsed.spec.topology === 'custom' &&
              mat !== null &&
              mat.length === parsed.spec.order + 2
                ? mat.map((row, ri) =>
                    row.map((val, ci) => ri === ci || Math.abs(val) > 1e-6),
                  )
                : null,
            polynomials: cached.polynomials ?? null,
            response: cached.response ?? null,
            diagnostics: cached.diagnostics ?? null,
            timeDomain: cached.time_domain ?? null,
            monteCarlo: cached.monte_carlo ?? null,
            powerHandling: cached.power_handling ?? null,
            thermalDrift: cached.thermal_drift ?? null,
            emUnitSim: unitSimCacheFresh ? (cached.em_unit_sim ?? null) : null,
            emTapSweep: cached.em_tap_sweep ?? null,
            emCalData: cached.em_calibration ?? null,
            emSmData: cached.em_space_mapping ?? null,
            emSmDataOriginSig: bindOriginSig(
              cached.em_space_mapping_origin_sig,
              Boolean(cached.em_space_mapping),
            ),
            coaxAutoAsmSummary:
              (cached.coax_auto_asm_summary as FilterWorkbenchState['coaxAutoAsmSummary']) ?? null,
            planarAsmConverged: (cached.planar_asm_converged as FilterWorkbenchState['planarAsmConverged']) ?? null,
            planarAsmConvergedOriginSig: bindOriginSig(
              cached.planar_asm_converged_origin_sig,
              Boolean(cached.planar_asm_converged),
            ),
            emSceneData: sceneCacheFresh ? (cached.em_scene_data ?? null) : null,
            emCncTolData: cached.em_cnc_tol ?? null,
            wave3FamilyData: sanitizeWave3FamilyData(cached.wave3_family_data),
            catSessionData: cached.cat_session ?? null,
            catSessionDataOriginSig: bindOriginSig(
              cached.cat_session_origin_sig,
              Boolean(cached.cat_session),
            ),
            catSessionBadge:
              cached.cat_session && typeof cached.cat_session.session_id === 'string'
                ? {
                    sessionId: cached.cat_session.session_id,
                    step: Number(cached.cat_session.step ?? 0),
                    converged: Boolean(cached.cat_session.converged),
                    rlDb: Number(cached.cat_session.current_passband_rl_db ?? 0),
                  }
                : null,
            cmeS2pText: cached.cme_s2p_text ?? '',
            cmeSourceLabel:
              cached.cme_source_label ?? (cached.cme_s2p_text ? '工程已保存 .s2p' : '未加载 .s2p'),
            cmeResultData: cached.cme_result ?? null,
            cmeResultDataOriginSig: bindOriginSig(
              cached.cme_result_origin_sig,
              Boolean(cached.cme_result),
            ),
            currentProjectId: parsed.project_id ?? null,
            emLiveTuneOverrides: restoredOverrides,
            emLiveTuneOverridesOriginSig: bindOriginSig(
              cached.em_live_tune_overrides_origin_sig,
              true,
            ),
            symTuneLock: parsed.sym_tune_lock ?? s.symTuneLock,
            hfssHalfSymmetry: parsed.hfss_half_symmetry ?? s.hfssHalfSymmetry,
            cmeAppliedIndices: Array.isArray(cached.cme_applied_indices)
              ? cached.cme_applied_indices.filter((n): n is number => typeof n === 'number' && Number.isInteger(n))
              : [],
            cmeRecommendedDepths:
              cached.cme_recommended_depths && typeof cached.cme_recommended_depths === 'object'
                ? Object.fromEntries(
                    Object.entries(cached.cme_recommended_depths).filter(
                      ([, v]) => typeof v === 'number' && Number.isFinite(v),
                    ),
                  )
                : {},
            hoveredResonatorIdx: null,
            localSensitivity: null,
            localSensitivityLoading: false,
            tuningTimeline: restoredTimeline,
            activeTimelineId: restoredActiveTimelineId,
            coTuneSplitOpen: false,
            staleStages: parsed.synthesis_stale
              ? { ...EMPTY_STALE_STAGES, synth: '工程保存时指标已更改，请重新综合', em: '待重新综合' }
              : { ...EMPTY_STALE_STAGES },
            dismissedStaleStages: { ...EMPTY_DISMISSED_STALE_STAGES },
            topologyMismatch: null,
            pendingHfssAction: null,
            pendingExportAction: null,
            specCollapsed: s.specModeByStage[restoredStage ?? s.activeStage] === 'rail',
            specPeekOpen: false,
            history: mat && golden ? [{ matrix: cloneMatrix(mat), golden }] : [],
            historyIndex: mat && golden ? 0 : -1,
            hydratedCaches: {
              unitSim: unitSimCacheFresh,
              tapSweep: Boolean(cached.em_tap_sweep),
              sceneData: sceneCacheFresh,
            },
            projectImportNonce: s.projectImportNonce + 1,
            isSynthesizing: false,
            error: null,
          }))
          // Run clamp invariants once on restored cavityConfig without wiping restored EM caches
          get().setCavityConfig({}, { preserveEmState: true })
          return true
        }

        // Backwards-compatible path for legacy v2 projects (or v3/v4 without valid cached synthesis):
        // ALWAYS clear stale caches from any previously open project!
        synthEpoch.invalidate()
        simEpoch.invalidate()
        clearPendingHttpSim()
        const restoredCmeApplied = Array.isArray(cached?.cme_applied_indices)
          ? cached.cme_applied_indices.filter((n): n is number => typeof n === 'number' && Number.isInteger(n))
          : []
        const restoredCmeDepths =
          cached?.cme_recommended_depths && typeof cached.cme_recommended_depths === 'object'
            ? Object.fromEntries(
                Object.entries(cached.cme_recommended_depths).filter(
                  ([, v]) => typeof v === 'number' && Number.isFinite(v),
                ),
              )
            : {}
        const restoredCustomMask =
          parsed.spec.topology === 'custom' &&
          parsed.active_matrix &&
          parsed.active_matrix.length === parsed.spec.order + 2
            ? parsed.active_matrix.map((row, ri) =>
                row.map((val, ci) => ri === ci || Math.abs(val) > 1e-6),
              )
            : null
        set((s) => ({
          spec: { ...DEFAULT_SPEC, ...parsed.spec },
          orderExcursionMemory: null,
          spanFactor: parsed.span_factor ?? s.spanFactor,
          numPoints: parsed.num_points ?? s.numPoints,
          masks: parsed.masks,
          masksCustomized: true,
          snapshots: parsed.snapshots,
          topologyNodePositions: parsed.topology_node_positions ?? {},
          cavityConfig: mergedCavity,
          diplexerConfig: parsed.diplexer_config ?? s.diplexerConfig,
          plotMarkers: parsed.plot_markers ?? [],
          activeStage: restoredStage ?? s.activeStage,
          activeTab: effectiveRestoredTab ?? s.activeTab,
          dimensionFormat: restoredDimensionFormat,
          benchSource: restoredBenchSource,
          lastTabByStage:
            restoredStage && effectiveRestoredTab
              ? { ...s.lastTabByStage, [restoredStage]: effectiveRestoredTab }
              : s.lastTabByStage,
          reliabilitySubMode: restoredReliabilitySub ?? s.reliabilitySubMode,
          predistortQu: parsed.predistort_qu ?? null,
          emWizardStep: restoredWizardStep,
          emTargetRl: parsed.em_target_rl ?? s.emTargetRl,
          emMaxIters: parsed.em_max_iters ?? s.emMaxIters,
          synthesizedBaseline: null,
          goldenResult: null,
          activeMatrix: null,
          customTopologyMask: restoredCustomMask,
          polynomials: null,
          response: null,
          diagnostics: null,
          history: [],
          historyIndex: -1,
          timeDomain: null,
          monteCarlo: null,
          powerHandling: null,
          thermalDrift: null,
          emUnitSim: null,
          emTapSweep: null,
          emCalData: null,
          emSmData: cached?.em_space_mapping ?? null,
          emSmDataOriginSig: null,
          coaxAutoAsmSummary:
            (cached?.coax_auto_asm_summary as FilterWorkbenchState['coaxAutoAsmSummary']) ?? null,
          planarAsmConverged: (cached?.planar_asm_converged as FilterWorkbenchState['planarAsmConverged']) ?? null,
          planarAsmConvergedOriginSig: null,
          isSynthesizing: false,
          emSceneData: null,
          emCncTolData: null,
          wave3FamilyData: sanitizeWave3FamilyData(cached?.wave3_family_data),
          catSessionData: null,
          catSessionDataOriginSig: null,
          catSessionBadge: null,
          cmeS2pText: cached?.cme_s2p_text ?? '',
          cmeSourceLabel: cached?.cme_source_label ?? '未加载 .s2p',
          cmeResultData: null,
          cmeResultDataOriginSig: null,
          currentProjectId: parsed.project_id ?? null,
          emLiveTuneOverrides: restoredOverrides,
          emLiveTuneOverridesOriginSig: null,
          symTuneLock: parsed.sym_tune_lock ?? s.symTuneLock,
          hfssHalfSymmetry: parsed.hfss_half_symmetry ?? s.hfssHalfSymmetry,
          cmeAppliedIndices: restoredCmeApplied,
          cmeRecommendedDepths: restoredCmeDepths,
          hoveredResonatorIdx: null,
          localSensitivity: null,
          localSensitivityLoading: false,
          tuningTimeline: restoredTimeline,
          activeTimelineId: restoredActiveTimelineId,
          coTuneSplitOpen: false,
          staleStages: { ...EMPTY_STALE_STAGES },
          dismissedStaleStages: { ...EMPTY_DISMISSED_STALE_STAGES },
          topologyMismatch: null,
          pendingHfssAction: null,
          pendingExportAction: null,
          specCollapsed: s.specModeByStage[restoredStage ?? s.activeStage] === 'rail',
          specPeekOpen: false,
          hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
          projectImportNonce: s.projectImportNonce + 1,
          error: null,
        }))
        get().setCavityConfig({}, { preserveEmState: true })
        const synthOk = await get().synthesize()
        if (!importProjectEpoch.isCurrent(myImportEpoch)) return false
        const currentGolden = get().goldenResult
        const restoredPlanarConv =
          (cached?.planar_asm_converged as FilterWorkbenchState['planarAsmConverged']) ?? null
        if (
          synthOk &&
          parsed.active_matrix &&
          currentGolden &&
          parsed.active_matrix.length === currentGolden.matrix.length
        ) {
          const mat = cloneMatrix(parsed.active_matrix)
          set((s) => {
            const hist = s.history.slice(0, s.historyIndex + 1)
            hist.push({ matrix: cloneMatrix(mat), golden: currentGolden })
            return {
              activeMatrix: mat,
              history: hist,
              historyIndex: hist.length - 1,
              emSmData: cached?.em_space_mapping ?? null,
              emSmDataOriginSig: null,
              planarAsmConverged: restoredPlanarConv,
              planarAsmConvergedOriginSig: null,
              emLiveTuneOverrides: restoredOverrides,
              emLiveTuneOverridesOriginSig: null,
              cmeAppliedIndices: restoredCmeApplied,
              cmeRecommendedDepths: restoredCmeDepths,
              tuningTimeline: restoredTimeline,
              activeTimelineId: restoredActiveTimelineId,
              projectImportNonce: s.projectImportNonce + 1,
            }
          })
          triggerLiveSim(mat)
        } else {
          set((s) => ({
            emSmData: cached?.em_space_mapping ?? null,
            emSmDataOriginSig: null,
            planarAsmConverged: restoredPlanarConv,
            planarAsmConvergedOriginSig: null,
            emLiveTuneOverrides: restoredOverrides,
            emLiveTuneOverridesOriginSig: null,
            cmeAppliedIndices: restoredCmeApplied,
            cmeRecommendedDepths: restoredCmeDepths,
            tuningTimeline: restoredTimeline,
            activeTimelineId: restoredActiveTimelineId,
            projectImportNonce: s.projectImportNonce + 1,
          }))
        }
        return true
      } catch (err) {
        const msg = err instanceof Error ? err.message : '导入工程失败'
        set({ error: msg })
        get().notify('error', '导入工程失败', msg)
        return false
      }
    },

  }
}
