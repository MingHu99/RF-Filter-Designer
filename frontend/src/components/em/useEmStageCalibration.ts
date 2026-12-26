import { useEffect, useRef, useState } from 'react'
import type { MatrixTargets } from '../../lib/payloads/coaxialPayload'
import { serializeTopDielectricPayload } from '../../lib/payloads/coaxDielectric'
import {
  type CavityDesignConfig,
  type ChannelMode,
  type CrossCouplingStyle,
  useFilterStore,
} from '../../store/useFilterStore'
import type { FilterSpec } from '../../types/filter'
import type {
  CalibrationWizardData,
  MiniaturizeSolveSummary,
  SingleUnitSimData,
  SpaceMappingData,
  TapQeSweepData,
} from './emTypes'

export interface UseEmStageCalibrationArgs {
  isActiveVisible: boolean
  spec: FilterSpec
  filterKind: CavityDesignConfig['filterKind']
  cavityConfig: CavityDesignConfig
  refMatrix: number[][] | null
  wizardStep: number
  physViewportMode: string
  stage2CalTab: 'unit' | 'qe' | 'coupling'
  matrixTargets: MatrixTargets
  isOpenChannel: boolean
  isFoldedLayout: boolean
  isBoxGridLayout: boolean
  isCulDeSacLayout: boolean
  isCascadedTripletLayout: boolean
  maxScrewDepth: number
  calData: CalibrationWizardData | null
  setUnitSim: (d: SingleUnitSimData | null) => void
  setTapSweep: (d: TapQeSweepData | null) => void
  setCalData: (d: CalibrationWizardData | null) => void
  setSmData?: (d: SpaceMappingData | null) => void
  setCavityConfig: (
    patch: Partial<CavityDesignConfig>,
    opts?: { preserveEmState?: boolean },
  ) => void
  setErr: (msg: string | null) => void
}

/**
 * Domain hook for EM Stage ② physical calibration workflows:
 * - Step 1: debounced single-cavity eigenmode simulation
 * - Step 2: debounced I/O tap external Qe sweep
 * - Step 3: k_ij / Qe calibration wizard with abort & stale-response protection
 */
export function useEmStageCalibration(args: UseEmStageCalibrationArgs) {
  const {
    isActiveVisible,
    spec,
    filterKind,
    cavityConfig,
    refMatrix,
    wizardStep,
    physViewportMode,
    stage2CalTab,
    matrixTargets,
    isOpenChannel,
    isFoldedLayout,
    isBoxGridLayout,
    isCulDeSacLayout,
    isCascadedTripletLayout,
    maxScrewDepth,
    calData,
    setUnitSim,
    setTapSweep,
    setCalData,
    setSmData,
    setCavityConfig,
    setErr,
  } = args

  const [unitSimBusy, setUnitSimBusy] = useState(false)
  const [unitSimErr, setUnitSimErr] = useState<string | null>(null)
  const [unitSimRetryNonce, setUnitSimRetryNonce] = useState(0)
  const [tapSweepErr, setTapSweepErr] = useState<string | null>(null)
  const [tapSweepRetryNonce, setTapSweepRetryNonce] = useState(0)
  const [solvingRod, setSolvingRod] = useState(false)
  const [miniaturizeSummary, setMiniaturizeSummary] = useState<MiniaturizeSolveSummary | null>(null)
  const [calBusy, setCalBusy] = useState(false)
  const calAbortRef = useRef<AbortController | null>(null)
  const calDebounceRef = useRef<number | null>(null)

  const retryUnitSim = () => {
    setUnitSimErr(null)
    setUnitSimRetryNonce((n) => n + 1)
  }

  const retryTapSweep = () => {
    setTapSweepErr(null)
    setTapSweepRetryNonce((n) => n + 1)
  }

  useEffect(() => {
    return () => {
      if (calDebounceRef.current !== null) window.clearTimeout(calDebounceRef.current)
      calAbortRef.current?.abort()
    }
  }, [])

  // Cancel any pending/in-flight calibration when matrix, spec, filter kind, or cavity/post geometry changes
  useEffect(() => {
    if (calDebounceRef.current !== null) {
      window.clearTimeout(calDebounceRef.current)
      calDebounceRef.current = null
    }
    if (calAbortRef.current) {
      calAbortRef.current.abort()
      calAbortRef.current = null
      setCalBusy(false)
    }
  }, [
    refMatrix,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.order,
    filterKind,
    cavityConfig.cavityWidthMm,
    cavityConfig.cavityHeightMm,
    cavityConfig.rodDiameterMm,
    cavityConfig.crossSection,
    cavityConfig.cavityCornerRadiusMm,
    cavityConfig.postCrossSection,
    cavityConfig.postStyle,
    cavityConfig.topHatDiameterMm,
    cavityConfig.topHatThicknessMm,
    cavityConfig.hollowBoreDiameterMm,
    cavityConfig.hollowBoreDepthMm,
    cavityConfig.material,
    cavityConfig.resonatorMaterial,
    cavityConfig.portFace,
    cavityConfig.topDielEnabled,
    cavityConfig.topDielPreset,
    cavityConfig.topDielEr,
    cavityConfig.topDielTanD,
    cavityConfig.topDielOdMm,
    cavityConfig.topDielIdMm,
    cavityConfig.topDielThicknessMm,
  ])

  // Step 1: Debounced single-cavity Eigenmode simulation (paused while keep-alive tab is hidden)
  useEffect(() => {
    if (!isActiveVisible) return
    if (filterKind !== 'coaxial_cavity') return
    const { hydratedCaches, emUnitSim: cachedUnit } = useFilterStore.getState()
    if (hydratedCaches.unitSim && cachedUnit) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setUnitSimBusy(true)
      setUnitSimErr(null)
      const safeCavH = Math.max(cavityConfig.cavityHeightMm, cavityConfig.rodLengthMm + 0.35)
      const safeScrew = Math.min(cavityConfig.tuningScrewDepthMm, maxScrewDepth)
      void fetch('/api/v1/dimension/unit-sim', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          kind: 'coaxial',
          material: cavityConfig.material,
          resonator_material: cavityConfig.resonatorMaterial,
          screw_material: cavityConfig.screwMaterial,
          er: 1.0,
          outer_diameter_mm: cavityConfig.cavityWidthMm,
          inner_diameter_mm: cavityConfig.rodDiameterMm,
          rod_length_mm: cavityConfig.rodLengthMm,
          cavity_height_mm: safeCavH,
          tuning_screw_depth_mm: safeScrew,
          cross_section: isOpenChannel ? 'square' : cavityConfig.crossSection,
          cavity_corner_radius_mm:
            (isOpenChannel || cavityConfig.crossSection === 'square')
              ? cavityConfig.cavityCornerRadiusMm
              : 0.0,
          post_cross_section:
            cavityConfig.postStyle === 't_shaped_sir' ? 'square' : cavityConfig.postCrossSection,
          post_style: cavityConfig.postStyle,
          top_hat_diameter_mm: cavityConfig.topHatDiameterMm,
          top_hat_thickness_mm: cavityConfig.topHatThicknessMm,
          hollow_bore_diameter_mm:
            cavityConfig.postStyle === 'hollow_post' ? cavityConfig.hollowBoreDiameterMm : null,
          hollow_bore_depth_mm:
            cavityConfig.postStyle === 'hollow_post' ? cavityConfig.hollowBoreDepthMm : null,
          tuning_screw_diameter_mm: cavityConfig.tuningScrewDiameterMm,
          ...serializeTopDielectricPayload(cavityConfig),
        }),
        signal: controller.signal,
      })
        .then(async (r) => {
          const json = await r.json().catch(() => null)
          if (r.ok && json?.ok) {
            setUnitSim(json.data as SingleUnitSimData)
            setUnitSimErr(null)
          } else if (!controller.signal.aborted) {
            const detail =
              typeof json?.detail === 'string'
                ? json.detail
                : typeof json?.error === 'string'
                  ? json.error
                  : `单腔本征模仿真失败 (HTTP ${r.status})`
            setUnitSimErr(detail)
          }
        })
        .catch((e: unknown) => {
          if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
          setUnitSimErr(e instanceof Error ? e.message : '单腔本征模仿真请求失败')
        })
        .finally(() => {
          if (!controller.signal.aborted) setUnitSimBusy(false)
        })
    }, 80)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [
    isActiveVisible,
    filterKind,
    isOpenChannel,
    maxScrewDepth,
    unitSimRetryNonce,
    cavityConfig.material,
    cavityConfig.resonatorMaterial,
    cavityConfig.screwMaterial,
    cavityConfig.cavityWidthMm,
    cavityConfig.cavityHeightMm,
    cavityConfig.rodDiameterMm,
    cavityConfig.rodLengthMm,
    cavityConfig.tuningScrewDepthMm,
    cavityConfig.crossSection,
    cavityConfig.cavityCornerRadiusMm,
    cavityConfig.postCrossSection,
    cavityConfig.postStyle,
    cavityConfig.topHatDiameterMm,
    cavityConfig.topHatThicknessMm,
    cavityConfig.hollowBoreDiameterMm,
    cavityConfig.hollowBoreDepthMm,
    cavityConfig.tuningScrewDiameterMm,
    cavityConfig.topDielEnabled,
    cavityConfig.topDielPreset,
    cavityConfig.topDielEr,
    cavityConfig.topDielTanD,
    cavityConfig.topDielOdMm,
    cavityConfig.topDielIdMm,
    cavityConfig.topDielThicknessMm,
    setUnitSim,
  ])

  // Step 2: Debounced I/O tap external Qe sweep (active in Tab ② OR k_cal Qe sub-tab, paused while hidden)
  useEffect(() => {
    if (!isActiveVisible) return
    const needQe = wizardStep === 2 || (physViewportMode === 'k_cal' && stage2CalTab === 'qe')
    if (filterKind !== 'coaxial_cavity' || !needQe) return
    const { hydratedCaches, emTapSweep: cachedTap } = useFilterStore.getState()
    if (hydratedCaches.tapSweep && cachedTap) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setTapSweepErr(null)
      const isBeadOnly =
        cavityConfig.feedthroughPreset === 'conn_185_ptfe_030' ||
        cavityConfig.feedthroughPreset === 'bead_020_mmwave'
      const flangeHalfH = isBeadOnly
        ? Number(Math.max(0.35, 0.5 * cavityConfig.feedthroughSleeveDiameterMm).toFixed(3))
        : 6.35
      void fetch('/api/v1/dimension/tap-qe-sweep', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          tap_style: cavityConfig.tapStyle,
          port_face: cavityConfig.portFace,
          center_freq_mhz: spec.center_freq_mhz,
          outer_diameter_mm: cavityConfig.cavityWidthMm,
          inner_diameter_mm: cavityConfig.rodDiameterMm,
          cross_section: isOpenChannel ? 'square' : cavityConfig.crossSection,
          cavity_corner_radius_mm:
            (isOpenChannel || cavityConfig.crossSection === 'square')
              ? cavityConfig.cavityCornerRadiusMm
              : 0.0,
          post_cross_section:
            cavityConfig.postStyle === 't_shaped_sir' ? 'square' : cavityConfig.postCrossSection,
          post_style: cavityConfig.postStyle,
          top_hat_diameter_mm: cavityConfig.topHatDiameterMm,
          top_hat_thickness_mm: cavityConfig.topHatThicknessMm,
          rod_length_mm: cavityConfig.rodLengthMm,
          cavity_height_mm: cavityConfig.cavityHeightMm,
          port_height_in_mm:
            cavityConfig.portFace === 'bottom_floor' ? null : cavityConfig.portHeightInMm,
          port_height_out_mm:
            cavityConfig.portFace === 'bottom_floor' ? null : cavityConfig.portHeightOutMm,
          insulator_radius_mm: Number((0.5 * cavityConfig.feedthroughDielDiameterMm).toFixed(4)),
          flange_half_height_mm: flangeHalfH,
          tap_connection_style: cavityConfig.tapConnectionStyle,
          tap_arm_width_mm: cavityConfig.tapArmWidthMm,
          tap_arm_thickness_mm: cavityConfig.tapArmThicknessMm,
          tap_wall_clearance_mm: cavityConfig.tapWallClearanceMm,
          target_qe_in: matrixTargets.qeIn,
          target_qe_out: matrixTargets.qeOut,
        }),
        signal: controller.signal,
      })
        .then(async (r) => {
          const json = await r.json().catch(() => null)
          if (r.ok && json?.ok) {
            setTapSweep(json.data as TapQeSweepData)
            setTapSweepErr(null)
          } else if (!controller.signal.aborted) {
            const detail =
              typeof json?.detail === 'string'
                ? json.detail
                : typeof json?.error === 'string'
                  ? json.error
                  : `外部 Qe 扫参失败 (HTTP ${r.status})`
            setTapSweepErr(detail)
          }
        })
        .catch((e: unknown) => {
          if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
          setTapSweepErr(e instanceof Error ? e.message : '外部 Qe 扫参请求失败')
        })
    }, 60)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [
    isActiveVisible,
    filterKind,
    wizardStep,
    physViewportMode,
    stage2CalTab,
    tapSweepRetryNonce,
    cavityConfig.tapStyle,
    cavityConfig.portFace,
    cavityConfig.cavityWidthMm,
    cavityConfig.cavityHeightMm,
    cavityConfig.rodDiameterMm,
    cavityConfig.crossSection,
    cavityConfig.cavityCornerRadiusMm,
    cavityConfig.postCrossSection,
    cavityConfig.postStyle,
    cavityConfig.topHatDiameterMm,
    cavityConfig.topHatThicknessMm,
    cavityConfig.rodLengthMm,
    isOpenChannel,
    cavityConfig.portHeightInMm,
    cavityConfig.portHeightOutMm,
    cavityConfig.feedthroughPreset,
    cavityConfig.feedthroughDielDiameterMm,
    cavityConfig.feedthroughSleeveDiameterMm,
    cavityConfig.tapConnectionStyle,
    cavityConfig.tapArmWidthMm,
    cavityConfig.tapArmThicknessMm,
    cavityConfig.tapWallClearanceMm,
    spec.center_freq_mhz,
    matrixTargets.qeIn,
    matrixTargets.qeOut,
    setTapSweep,
  ])

  // Auto-solve resonator rod length (or joint rod length + miniaturized cavity height) to hit spec.center_freq_mhz
  const solveRodLengthToTarget = async (
    solveMode: 'fixed_height' | 'fixed_gap_miniaturize' = 'fixed_height',
    targetResidualAirGapMm?: number,
  ): Promise<MiniaturizeSolveSummary | null> => {
    setSolvingRod(true)
    setErr(null)
    try {
      const tdPayload = serializeTopDielectricPayload(cavityConfig)
      const res = await fetch('/api/v1/dimension/solve-rod', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_f0_mhz: spec.center_freq_mhz,
          outer_diameter_mm: cavityConfig.cavityWidthMm,
          inner_diameter_mm: cavityConfig.rodDiameterMm,
          cavity_height_mm: cavityConfig.cavityHeightMm,
          cross_section: cavityConfig.crossSection,
          cavity_corner_radius_mm:
            cavityConfig.crossSection === 'square' ? cavityConfig.cavityCornerRadiusMm : 0.0,
          post_cross_section: cavityConfig.postCrossSection,
          post_style: cavityConfig.postStyle,
          top_hat_diameter_mm: cavityConfig.topHatDiameterMm,
          top_hat_thickness_mm: cavityConfig.topHatThicknessMm,
          hollow_bore_diameter_mm:
            cavityConfig.postStyle === 'hollow_post' ? cavityConfig.hollowBoreDiameterMm : null,
          hollow_bore_depth_mm:
            cavityConfig.postStyle === 'hollow_post' ? cavityConfig.hollowBoreDepthMm : null,
          tuning_screw_diameter_mm: cavityConfig.tuningScrewDiameterMm,
          tuning_screw_depth_mm: cavityConfig.tuningScrewDepthMm,
          ...tdPayload,
          solve_mode: solveMode,
          target_residual_air_gap_mm:
            solveMode === 'fixed_gap_miniaturize'
              ? (targetResidualAirGapMm ?? cavityConfig.topDielTargetAirGapMm)
              : null,
        }),
      })
      const env = await res.json()
      if (!res.ok || !env.ok) throw new Error(typeof env.detail === 'string' ? env.detail : '求解杆长失败')
      const solvedRod = Number(env.data.rod_length_mm)
      const solvedH = Number(env.data.cavity_height_mm ?? cavityConfig.cavityHeightMm)
      if (Number.isFinite(solvedRod)) {
        const prec = Math.min(cavityConfig.cavityHeightMm, solvedH) < 5 ? 4 : 2
        const nextPatch: Partial<CavityDesignConfig> = {
          rodLengthMm: Number(solvedRod.toFixed(prec)),
        }
        if (solveMode === 'fixed_gap_miniaturize' && Number.isFinite(solvedH)) {
          nextPatch.cavityHeightMm = Number(solvedH.toFixed(prec))
        }
        setCavityConfig(nextPatch)
        const summary: MiniaturizeSolveSummary = {
          solveMode: env.data.solve_mode === 'fixed_gap_miniaturize' ? 'fixed_gap_miniaturize' : 'fixed_height',
          rodLengthMm: Number(solvedRod),
          cavityHeightMm: Number(solvedH),
          topGapMm: Number(env.data.top_gap_mm ?? Math.max(0.12, solvedH - solvedRod)),
          residualAirGapMm: Number(env.data.residual_air_gap_mm ?? Math.max(0.12, solvedH - solvedRod)),
          baselineAirRodLengthMm: Number(env.data.baseline_air_rod_length_mm ?? solvedRod),
          baselineAirCavityHeightMm: Number(env.data.baseline_air_cavity_height_mm ?? solvedH),
          rodReductionMm: Number(env.data.rod_reduction_mm ?? 0),
          rodReductionPct: Number(env.data.rod_reduction_pct ?? 0),
          heightReductionMm: Number(env.data.height_reduction_mm ?? 0),
          heightReductionPct: Number(env.data.height_reduction_pct ?? 0),
          volumeReductionPct: Number(env.data.volume_reduction_pct ?? 0),
          warnings: Array.isArray(env.data.warnings) ? (env.data.warnings as string[]) : [],
        }
        setMiniaturizeSummary(summary)
        return summary
      }
      return null
    } catch (e) {
      setErr(e instanceof Error ? e.message : '自动对准杆长失败')
      return null
    } finally {
      setSolvingRod(false)
    }
  }

  // Step 3: Run backend EM k_ij / Qe calibration wizard
  const runCalibrationWizard = async (overrides?: {
    irisThicknessMm?: number
    irisCouplingScrewDepthMm?: number
    crossCouplingStyle?: CrossCouplingStyle
    channelMode?: ChannelMode
    endWallClearanceMm?: number
  }) => {
    if (!refMatrix) {
      setErr('请先在阶段 ① 综合生成耦合矩阵')
      return
    }
    if (calDebounceRef.current !== null) {
      window.clearTimeout(calDebounceRef.current)
      calDebounceRef.current = null
    }
    calAbortRef.current?.abort()
    const controller = new AbortController()
    calAbortRef.current = controller

    const st0 = useFilterStore.getState()
    const reqMatrix = st0.goldenResult?.matrix ?? st0.activeMatrix
    if (!reqMatrix) {
      setErr('请先在阶段 ① 综合生成耦合矩阵')
      return
    }
    const reqOrder = st0.spec.order
    const reqF0 = st0.spec.center_freq_mhz
    const reqBw = st0.spec.bandwidth_mhz
    const latestCfg = st0.cavityConfig
    const reqFilterKind = latestCfg.filterKind
    const reqCavW = latestCfg.cavityWidthMm
    const reqCavH = latestCfg.cavityHeightMm
    const reqRodD = latestCfg.rodDiameterMm
    const reqPostStyle = latestCfg.postStyle
    const reqPostXs =
      reqPostStyle === 't_shaped_sir' ? 'square' : latestCfg.postCrossSection
    const reqHatD = latestCfg.topHatDiameterMm
    const reqHatT = latestCfg.topHatThicknessMm
    const reqBoreD = reqPostStyle === 'hollow_post' ? latestCfg.hollowBoreDiameterMm : null
    const reqBoreDepth = reqPostStyle === 'hollow_post' ? latestCfg.hollowBoreDepthMm : null
    const reqMat = latestCfg.material
    const reqResMat = latestCfg.resonatorMaterial
    const reqPortFace = latestCfg.portFace
    const irisThick = overrides?.irisThicknessMm ?? latestCfg.irisThicknessMm
    const irisScrew = overrides?.irisCouplingScrewDepthMm ?? latestCfg.irisCouplingScrewDepthMm
    const crossStyle = overrides?.crossCouplingStyle ?? latestCfg.crossCouplingStyle
    const chMode: ChannelMode =
      !isFoldedLayout &&
      !isBoxGridLayout &&
      !isCulDeSacLayout &&
      !isCascadedTripletLayout &&
      matrixTargets.crossPairs.length === 0 &&
      crossStyle === 'interdigital_inline'
        ? (overrides?.channelMode ?? latestCfg.channelMode)
        : 'iris_septum'
    const reqCavXs = chMode === 'open_channel' ? 'square' : latestCfg.crossSection
    const reqCornerR = reqCavXs === 'square' ? latestCfg.cavityCornerRadiusMm : 0.0
    const reqTopDiel = serializeTopDielectricPayload(latestCfg)
    const reqTopDielSig = JSON.stringify(reqTopDiel)
    const endWallClr =
      overrides?.endWallClearanceMm ??
      latestCfg.endWallClearanceMm ??
      Number((0.5 * reqCavW).toFixed(4))
    setCalBusy(true)
    setErr(null)
    try {
      const res = await fetch('/api/v1/em/calibration', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          matrix: reqMatrix,
          center_freq_mhz: reqF0,
          bandwidth_mhz: reqBw,
          filter_kind: reqFilterKind,
          cavity_width_mm: reqCavW,
          cavity_height_mm: reqCavH,
          rod_diameter_mm: reqRodD,
          cross_section: reqCavXs,
          cavity_corner_radius_mm: reqCornerR,
          post_style: reqPostStyle,
          post_cross_section: reqPostXs,
          top_hat_diameter_mm: reqHatD,
          top_hat_thickness_mm: reqHatT,
          hollow_bore_diameter_mm: reqBoreD,
          hollow_bore_depth_mm: reqBoreDepth,
          housing_material: reqMat,
          resonator_material: reqResMat,
          port_face: reqPortFace,
          iris_thickness_mm: chMode === 'open_channel' ? 0.0 : irisThick,
          iris_coupling_screw_depth_mm: chMode === 'open_channel' ? 0.0 : irisScrew,
          cross_coupling_style: crossStyle,
          channel_mode: chMode,
          end_wall_clearances_mm: chMode === 'open_channel' ? [endWallClr, endWallClr] : null,
          ...reqTopDiel,
        }),
        signal: controller.signal,
      })
      const env = await res.json()
      if (controller.signal.aborted || calAbortRef.current !== controller) return
      const stNow = useFilterStore.getState()
      const curMatrix = stNow.goldenResult?.matrix ?? stNow.activeMatrix
      const curCfg = stNow.cavityConfig
      const curChMode: ChannelMode =
        !isFoldedLayout &&
        !isBoxGridLayout &&
        !isCulDeSacLayout &&
        !isCascadedTripletLayout &&
        matrixTargets.crossPairs.length === 0 &&
        curCfg.crossCouplingStyle === 'interdigital_inline'
          ? curCfg.channelMode
          : 'iris_septum'
      const curCavXs = curChMode === 'open_channel' ? 'square' : curCfg.crossSection
      const curCornerR = curCavXs === 'square' ? curCfg.cavityCornerRadiusMm : 0.0
      const curPostXs =
        curCfg.postStyle === 't_shaped_sir' ? 'square' : curCfg.postCrossSection
      if (
        curMatrix !== reqMatrix ||
        stNow.spec.order !== reqOrder ||
        stNow.spec.center_freq_mhz !== reqF0 ||
        stNow.spec.bandwidth_mhz !== reqBw ||
        curCfg.filterKind !== reqFilterKind ||
        curCfg.cavityWidthMm !== reqCavW ||
        curCfg.cavityHeightMm !== reqCavH ||
        curCfg.rodDiameterMm !== reqRodD ||
        curCavXs !== reqCavXs ||
        curCornerR !== reqCornerR ||
        curCfg.postStyle !== reqPostStyle ||
        curPostXs !== reqPostXs ||
        curCfg.topHatDiameterMm !== reqHatD ||
        curCfg.topHatThicknessMm !== reqHatT ||
        curCfg.material !== reqMat ||
        curCfg.resonatorMaterial !== reqResMat ||
        curCfg.portFace !== reqPortFace ||
        curCfg.crossCouplingStyle !== crossStyle ||
        curChMode !== chMode ||
        JSON.stringify(serializeTopDielectricPayload(curCfg)) !== reqTopDielSig
      ) {
        return
      }
      if (!res.ok || !env.ok) throw new Error(typeof env.detail === 'string' ? env.detail : JSON.stringify(env.detail))
      const data = env.data as CalibrationWizardData
      setCalData(data)
      const initDims = data.initial_dimensions
      if (initDims) {
        const prec = reqCavW < 5.0 ? 4 : 2
        if (data.channel_mode === 'open_channel' && Array.isArray(initDims.post_spacings_mm)) {
          const nextSpacings: Record<string, number> = { ...curCfg.postSpacingsByPair }
          matrixTargets.mainPairs.forEach((p, idx) => {
            const sp = initDims.post_spacings_mm?.[idx]
            if (typeof sp === 'number' && Number.isFinite(sp)) {
              nextSpacings[`${p.i}-${p.j}`] = Number(sp.toFixed(prec))
            }
          })
          setCavityConfig({ postSpacingsByPair: nextSpacings }, { preserveEmState: true })
          if (setSmData) setSmData(null)
          else useFilterStore.getState().setEmSmData(null)
        } else {
          const nextByPair: Record<string, number> = { ...curCfg.irisWidthsByPair }
          const mainDims = Array.isArray(initDims.coupling_dims_mm) ? initDims.coupling_dims_mm : []
          matrixTargets.mainPairs.forEach((p, idx) => {
            if (Math.abs(p.mVal) <= 1e-5) {
              nextByPair[`${p.i}-${p.j}`] = 0
              return
            }
            const w = mainDims[idx]
            if (Number.isFinite(w)) nextByPair[`${p.i}-${p.j}`] = Number(w.toFixed(prec))
          })
          const cPairs = initDims.cross_pairs ?? []
          const cDims = initDims.cross_dims_mm ?? []
          const assignedCross = new Set<string>()
          cPairs.forEach(([ci, cj], idx) => {
            const w = cDims[idx]
            if (Number.isFinite(w)) {
              const key = `${ci}-${cj}`
              nextByPair[key] = Number(w.toFixed(prec))
              assignedCross.add(key)
            }
          })
          const curveDims = data.coupling_k_curve?.dims ?? []
          const curveK = data.coupling_k_curve?.params ?? []
          const curveIncreasing =
            typeof data.coupling_k_curve?.increasing === 'boolean'
              ? data.coupling_k_curve.increasing
              : curveK.length >= 2 && curveK[curveK.length - 1] >= curveK[0]
          const cw = curCfg.cavityWidthMm
          const minCrossW = cw < 5.0 ? 0.25 : 1.5
          matrixTargets.crossPairs.forEach((p) => {
            const maxCrossW = Math.max(
              minCrossW,
              cw *
                ((isBoxGridLayout || isCulDeSacLayout || isCascadedTripletLayout) && !p.isNegative
                  ? 0.85
                  : 0.72),
            )
            const key = `${p.i}-${p.j}`
            if (assignedCross.has(key)) return
            let estW: number | null = null
            if (curveDims.length >= 2 && curveDims.length === curveK.length) {
              const targetK = p.kVal
              const firstK = curveK[0]
              const lastK = curveK[curveK.length - 1]
              if (curveIncreasing) {
                if (targetK <= firstK) {
                  const scale = firstK > 1e-9 ? Math.pow(Math.max(1e-5, targetK) / firstK, 1 / 3) : 1
                  estW = curveDims[0] * scale
                } else if (targetK >= lastK) {
                  estW = curveDims[curveDims.length - 1]
                }
              } else {
                if (targetK >= firstK) {
                  estW = curveDims[0]
                } else if (targetK <= lastK) {
                  estW = curveDims[curveDims.length - 1]
                }
              }
              if (estW === null) {
                for (let i = 0; i < curveK.length - 1; i++) {
                  const k0 = curveK[i]
                  const k1 = curveK[i + 1]
                  if ((targetK >= k0 && targetK <= k1) || (targetK <= k0 && targetK >= k1)) {
                    const t = Math.abs(k1 - k0) > 1e-12 ? (targetK - k0) / (k1 - k0) : 0
                    estW = curveDims[i] + t * (curveDims[i + 1] - curveDims[i])
                    break
                  }
                }
              }
            }
            if (estW !== null && Number.isFinite(estW)) {
              nextByPair[key] = Number(Math.max(minCrossW, Math.min(maxCrossW, estW)).toFixed(prec))
            }
          })
          setCavityConfig({ irisWidthsByPair: nextByPair }, { preserveEmState: true })
          if (setSmData) setSmData(null)
          else useFilterStore.getState().setEmSmData(null)
        }
      }
    } catch (e) {
      if (controller.signal.aborted) return
      setErr(e instanceof Error ? e.message : '耦合标定失败')
    } finally {
      if (calAbortRef.current === controller) {
        setCalBusy(false)
      }
    }
  }

  const runCalibrationWizardRef = useRef(runCalibrationWizard)
  runCalibrationWizardRef.current = runCalibrationWizard
  const calAutoSigRef = useRef<string | null>(null)
  useEffect(() => {
    if (
      filterKind !== 'coaxial_cavity' ||
      physViewportMode !== 'k_cal' ||
      stage2CalTab !== 'coupling' ||
      !refMatrix ||
      calData ||
      calBusy
    ) {
      return
    }
    const sig = [
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      cavityConfig.cavityWidthMm,
      cavityConfig.cavityHeightMm,
      cavityConfig.rodDiameterMm,
      cavityConfig.crossSection,
      cavityConfig.cavityCornerRadiusMm,
      cavityConfig.postStyle,
      cavityConfig.postCrossSection,
      cavityConfig.topHatDiameterMm,
      cavityConfig.topHatThicknessMm,
      cavityConfig.hollowBoreDiameterMm,
      cavityConfig.hollowBoreDepthMm,
      cavityConfig.irisThicknessMm,
      cavityConfig.irisCouplingScrewDepthMm,
      cavityConfig.crossCouplingStyle,
      cavityConfig.channelMode,
      cavityConfig.material,
      cavityConfig.resonatorMaterial,
      cavityConfig.portFace,
      cavityConfig.topDielEnabled,
      cavityConfig.topDielPreset,
      cavityConfig.topDielEr,
      cavityConfig.topDielTanD,
      cavityConfig.topDielOdMm ?? 'auto',
      cavityConfig.topDielIdMm ?? 'auto',
      cavityConfig.topDielThicknessMm,
    ].join('|')
    if (calAutoSigRef.current === sig) return
    calAutoSigRef.current = sig
    void runCalibrationWizardRef.current()
  }, [
    filterKind,
    physViewportMode,
    stage2CalTab,
    refMatrix,
    calData,
    calBusy,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    cavityConfig.cavityWidthMm,
    cavityConfig.cavityHeightMm,
    cavityConfig.rodDiameterMm,
    cavityConfig.crossSection,
    cavityConfig.cavityCornerRadiusMm,
    cavityConfig.postStyle,
    cavityConfig.postCrossSection,
    cavityConfig.topHatDiameterMm,
    cavityConfig.topHatThicknessMm,
    cavityConfig.hollowBoreDiameterMm,
    cavityConfig.hollowBoreDepthMm,
    cavityConfig.irisThicknessMm,
    cavityConfig.irisCouplingScrewDepthMm,
    cavityConfig.crossCouplingStyle,
    cavityConfig.channelMode,
    cavityConfig.material,
    cavityConfig.resonatorMaterial,
    cavityConfig.portFace,
    cavityConfig.topDielEnabled,
    cavityConfig.topDielPreset,
    cavityConfig.topDielEr,
    cavityConfig.topDielTanD,
    cavityConfig.topDielOdMm,
    cavityConfig.topDielIdMm,
    cavityConfig.topDielThicknessMm,
  ])

  const scheduleCalibrationOnStep3Change = (patch: {
    irisThicknessMm?: number
    irisCouplingScrewDepthMm?: number
    irisScrewDepthsByPair?: Record<string, number>
    crossCouplingStyle?: CrossCouplingStyle
    channelMode?: ChannelMode
    endWallClearanceMm?: number
  }) => {
    setCavityConfig(patch)
    const st = useFilterStore.getState()
    if (!(st.goldenResult?.matrix ?? st.activeMatrix)) return
    if (calDebounceRef.current !== null) window.clearTimeout(calDebounceRef.current)
    calDebounceRef.current = window.setTimeout(() => {
      calDebounceRef.current = null
      void runCalibrationWizardRef.current()
    }, 150)
  }

  return {
    unitSimBusy,
    unitSimErr,
    retryUnitSim,
    tapSweepErr,
    retryTapSweep,
    solvingRod,
    miniaturizeSummary,
    calBusy,
    solveRodLengthToTarget,
    runCalibrationWizard,
    scheduleCalibrationOnStep3Change,
  }
}
