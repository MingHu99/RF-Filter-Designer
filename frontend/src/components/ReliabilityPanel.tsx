import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { AlertTriangle, History, Loader2, Play, X } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope, postJsonEnvelope } from '../lib/apiClient'
import { computeCavityClearances } from '../lib/cavityTelemetry'
import {
  resolveEffectiveTopDielectricDims,
  serializeTopDielectricPayload,
} from '../lib/payloads/coaxDielectric'
import { computeMatrixTargets, deriveCoaxialEffectiveParams } from '../lib/payloads/coaxialPayload'
import {
  isPcbOrSiwFilterKind,
  isPlanarLpfKind,
} from '../lib/payloads/planarAndWaveguidePayload'
import { computeMatrixSignature } from '../lib/requestEpoch'
import { type CavityDesignConfig, useFilterStore } from '../store/useFilterStore'
import type {
  CavityThermalMaterial,
  MonteCarloData,
  PowerHandlingData,
  ThermalDriftData,
  TimeDomainData,
} from '../types/filter'
import { EChartBox } from './EChartBox'
import { NumericInput, ScrubNumericField } from './NumericInput'
import { METAL_BY_ID, formatDualMaterialLabel } from './em/MaterialDualSwatch'
import { PcbReliabilitySection } from './reliability/PcbReliabilitySection'
import {
  buildMonteCarloOption,
  buildPowerHandlingOption,
  buildTdrOption,
  buildThermalDriftOption,
} from './reliability/reliabilityCharts'
import { SensitivitySweepSection } from './reliability/SensitivitySweepSection'
import { WidebandSpuriousSection } from './reliability/WidebandSpuriousSection'
import { SplitResizer, useResizablePane } from './ui/SplitResizer'

const STANDARD_WR_BANDS_POWER: ReadonlyArray<{
  band: string
  fMinGhz: number
  fMaxGhz: number
  aMm: number
  bMm: number
}> = [
  { band: 'WR-430', fMinGhz: 1.7, fMaxGhz: 2.6, aMm: 109.22, bMm: 54.61 },
  { band: 'WR-340', fMinGhz: 2.2, fMaxGhz: 3.3, aMm: 86.36, bMm: 43.18 },
  { band: 'WR-284', fMinGhz: 2.6, fMaxGhz: 3.95, aMm: 72.14, bMm: 34.04 },
  { band: 'WR-229', fMinGhz: 3.3, fMaxGhz: 4.9, aMm: 58.17, bMm: 29.08 },
  { band: 'WR-187', fMinGhz: 3.95, fMaxGhz: 5.85, aMm: 47.55, bMm: 22.15 },
  { band: 'WR-137', fMinGhz: 5.85, fMaxGhz: 8.2, aMm: 34.85, bMm: 15.8 },
  { band: 'WR-112', fMinGhz: 7.05, fMaxGhz: 10.0, aMm: 28.5, bMm: 12.62 },
  { band: 'WR-90', fMinGhz: 8.2, fMaxGhz: 12.4, aMm: 22.86, bMm: 10.16 },
  { band: 'WR-75', fMinGhz: 10.0, fMaxGhz: 15.0, aMm: 19.05, bMm: 9.53 },
  { band: 'WR-62', fMinGhz: 12.4, fMaxGhz: 18.0, aMm: 15.8, bMm: 7.9 },
  { band: 'WR-42', fMinGhz: 18.0, fMaxGhz: 26.5, aMm: 10.67, bMm: 4.32 },
  { band: 'WR-28', fMinGhz: 26.5, fMaxGhz: 40.0, aMm: 7.11, bMm: 3.56 },
  { band: 'WR-19', fMinGhz: 40.0, fMaxGhz: 60.0, aMm: 4.78, bMm: 2.39 },
  { band: 'WR-12', fMinGhz: 60.0, fMaxGhz: 90.0, aMm: 3.1, bMm: 1.55 },
]

function resolveWaveguidePowerDims(params: {
  centerFreqMhz: number
  cavityWidthMm: number
  cavityHeightMm: number
  waveguideData: Record<string, unknown> | null
  planarBestPayload: Record<string, unknown> | null
  emSceneData: Record<string, unknown> | null
}): {
  bandLabel: string
  aMm: number
  bMm: number
  zTe10Ohm: number
  cavityZOhm: number
} {
  const { centerFreqMhz, cavityWidthMm, cavityHeightMm, waveguideData, planarBestPayload, emSceneData } =
    params
  const sceneMeta =
    emSceneData && typeof emSceneData.metadata === 'object' && emSceneData.metadata !== null
      ? (emSceneData.metadata as Record<string, unknown>)
      : null
  const pickPos = (key: string): number | null => {
    for (const src of [waveguideData, planarBestPayload, sceneMeta]) {
      const v = src?.[key]
      if (typeof v === 'number' && Number.isFinite(v) && v > 0.1) return v
    }
    return null
  }
  const pickBand = (): string | null => {
    for (const src of [waveguideData, planarBestPayload, sceneMeta]) {
      const v = src?.band_name ?? src?.band
      if (typeof v === 'string' && v.trim()) return v.trim()
    }
    return null
  }
  const fGhz = Math.max(0.5, centerFreqMhz / 1000)
  const matched =
    STANDARD_WR_BANDS_POWER.find((b) => fGhz >= b.fMinGhz && fGhz <= b.fMaxGhz) ??
    STANDARD_WR_BANDS_POWER.reduce((best, cur) => {
      const curMid = 0.5 * (cur.fMinGhz + cur.fMaxGhz)
      const bestMid = 0.5 * (best.fMinGhz + best.fMaxGhz)
      return Math.abs(curMid - fGhz) < Math.abs(bestMid - fGhz) ? cur : best
    }, STANDARD_WR_BANDS_POWER[7])

  const aMm = pickPos('a_mm') ?? (matched ? matched.aMm : Math.max(2.0, cavityWidthMm))
  const bMm = pickPos('b_mm') ?? (matched ? matched.bMm : Math.max(1.0, cavityHeightMm))
  const fc10Mhz = 299792.458 / (2 * Math.max(0.5, aMm))
  const ratio = fc10Mhz / Math.max(fc10Mhz * 1.05, centerFreqMhz)
  const zTe10Ohm = Number((376.7303 / Math.sqrt(Math.max(0.08, 1 - ratio * ratio))).toFixed(1))
  // Equivalent TE10 voltage-power cavity impedance Z_eq = (b/a) * Z_TE10 clamped to backend schema [10, 300]
  const cavityZOhm = Number(
    Math.min(300, Math.max(10, (bMm / Math.max(0.5, aMm)) * zTe10Ohm)).toFixed(2),
  )
  return {
    bandLabel: pickBand() ?? matched.band,
    aMm: Number(aMm.toFixed(3)),
    bMm: Number(bMm.toFixed(3)),
    zTe10Ohm,
    cavityZOhm,
  }
}

const FALLBACK_THERMAL_MATERIALS: CavityThermalMaterial[] = [
  {
    id: 'aluminum_6061',
    name: '铝合金 6061-T6 (镀银)',
    grade: 'Al 6061-T6 (Ag-plated)',
    cte_ppm_per_c: 23.6,
    thermal_conductivity_w_mk: 167.0,
    bulk_conductivity_s_m: 2.5e7,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 2.7,
    silver_plated: true,
    notes: '机加工腔体主力材料，轻质低成本，内腔镀银提升 Q_u（ASM 20-100°C）',
  },
  {
    id: 'aluminum_pure',
    name: '纯铝 1060 / 1100 (裸铝)',
    grade: 'Al 1060 / 1100',
    cte_ppm_per_c: 23.1,
    thermal_conductivity_w_mk: 234.0,
    bulk_conductivity_s_m: 3.54e7,
    surface_conductivity_s_m: 3.54e7,
    tcr_per_c: 0.00429,
    density_g_cm3: 2.7,
    silver_plated: false,
    notes: '高导热纯铝基体，常用于裸铝测试腔体或高散热外壳（NIST 20°C）',
  },
  {
    id: 'aluminum_diecast',
    name: '压铸铝 ADC12 / A380 (镀银)',
    grade: 'ADC12 / A380 (Ag-plated)',
    cte_ppm_per_c: 21.0,
    thermal_conductivity_w_mk: 96.2,
    bulk_conductivity_s_m: 1.8e7,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 2.74,
    silver_plated: true,
    notes: '5G/基站大批量压铸腔体主力材料，CTE 略低于 6061，内壁镀银',
  },
  {
    id: 'red_copper',
    name: '紫铜 T2 / 无氧铜 C10100',
    grade: 'C10100 OFHC / T2 Cu',
    cte_ppm_per_c: 16.5,
    thermal_conductivity_w_mk: 391.0,
    bulk_conductivity_s_m: 5.8e7,
    surface_conductivity_s_m: 5.8e7,
    tcr_per_c: 0.00393,
    density_g_cm3: 8.94,
    silver_plated: false,
    notes: '高 Q_u 紫铜/无氧铜谐振杆与腔体，导热导电极佳，频漂比铝低约 30%（IEC/NIST）',
  },
  {
    id: 'brass',
    name: '黄铜 H62 / C26000 (铜合金)',
    grade: 'H62 / C26000 Brass',
    cte_ppm_per_c: 19.9,
    thermal_conductivity_w_mk: 120.0,
    bulk_conductivity_s_m: 1.59e7,
    surface_conductivity_s_m: 1.59e7,
    tcr_per_c: 0.0015,
    density_g_cm3: 8.53,
    silver_plated: false,
    notes: '易切削铜锌合金，常用于腔体原型、调谐螺钉与连接器基体（实用常镀银）',
  },
  {
    id: 'invar_36',
    name: '因瓦合金 Invar 36 (镀银)',
    grade: 'Invar 36 Fe-36Ni (Ag-plated)',
    cte_ppm_per_c: 1.2,
    thermal_conductivity_w_mk: 10.5,
    bulk_conductivity_s_m: 1.22e6,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 8.05,
    silver_plated: true,
    notes: '星载/窄带超稳频腔体标杆材料，温漂比铝低约 20 倍，需内壁镀银',
  },
  {
    id: 'titanium_ti6al4v',
    name: '钛合金 Ti-6Al-4V (镀银)',
    grade: 'Ti-6Al-4V Gr.5 (Ag-plated)',
    cte_ppm_per_c: 8.6,
    thermal_conductivity_w_mk: 6.7,
    bulk_conductivity_s_m: 5.8e5,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 4.43,
    silver_plated: true,
    notes: '航空航天轻质中低膨胀腔体，密度约因瓦一半，需内壁镀银',
  },
  {
    id: 'stainless_304',
    name: '不锈钢 304 (镀银)',
    grade: 'SUS304 (Ag-plated)',
    cte_ppm_per_c: 17.3,
    thermal_conductivity_w_mk: 16.2,
    bulk_conductivity_s_m: 1.39e6,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 8.0,
    silver_plated: true,
    notes: '高刚性壳体或调谐螺杆基体，CTE 接近紫铜，内壁需镀银降损',
  },
  {
    id: 'al_invar_comp',
    name: '铝腔 + 因瓦杆 (估算温补组合)',
    grade: 'Composite Estimate (6061 Housing + Invar Rod)',
    cte_ppm_per_c: 3.5,
    thermal_conductivity_w_mk: 167.0,
    bulk_conductivity_s_m: 2.5e7,
    surface_conductivity_s_m: 6.3e7,
    tcr_per_c: 0.0038,
    density_g_cm3: 2.7,
    silver_plated: true,
    notes:
      '工程估算组合（非单一手册材料）：等效 CTE 3.5 ppm/°C 为典型双金属补偿假设值，导热/密度按 6061 壳体参考，表面电导率按镀银层参考，实际值取决于腔杆结构比例',
    is_composite_estimate: true,
  },
]

function computeReliabilityDesignSig(state: {
  spec: {
    filter_type: string
    order: number
    center_freq_mhz: number
    bandwidth_mhz: number
    return_loss_db: number
    topology: string
    unloaded_q: number | number[] | null
  }
  cavityConfig: { filterKind: string }
  activeMatrix: number[][] | null
}): string {
  const qSig = Array.isArray(state.spec.unloaded_q)
    ? state.spec.unloaded_q.map((v) => (Number.isFinite(v) ? v.toFixed(1) : 'NaN')).join(',')
    : String(state.spec.unloaded_q ?? 'inf')
  return [
    state.cavityConfig.filterKind,
    state.spec.filter_type,
    state.spec.order,
    state.spec.center_freq_mhz,
    state.spec.bandwidth_mhz,
    state.spec.return_loss_db,
    state.spec.topology,
    qSig,
    computeMatrixSignature(state.activeMatrix),
  ].join('|')
}

export function ReliabilityPanel() {
  const {
    spec,
    numPoints,
    spanFactor,
    masks,
    goldenResult,
    activeMatrix,
    activeStage,
    activeTab,
    coTuneSplitOpen,
    cavityConfig,
    emSmData,
    emSceneData,
    planarAsmConverged,
    wave3FamilyData,
    emLiveTuneOverrides,
    cavityMaterial,
    resonatorMaterial,
    timeDomain,
    monteCarlo,
    powerHandling,
    thermalDrift,
    specUnloadedQ,
    subMode,
    recentTasks,
    isAnalyzing,
    setReliabilitySubMode,
    setCavityConfig,
    setSpec,
    synthesize,
    clearStageStale,
    loadRecentTasks,
    restoreTask,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      numPoints: s.numPoints,
      spanFactor: s.spanFactor,
      masks: s.masks,
      goldenResult: s.goldenResult,
      activeMatrix: s.activeMatrix,
      activeStage: s.activeStage,
      activeTab: s.activeTab,
      coTuneSplitOpen: s.coTuneSplitOpen,
      cavityConfig: s.cavityConfig,
      emSmData: s.emSmData,
      emSceneData: s.emSceneData,
      planarAsmConverged: s.planarAsmConverged,
      wave3FamilyData: s.wave3FamilyData,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      cavityMaterial: s.cavityConfig.material,
      resonatorMaterial: s.cavityConfig.resonatorMaterial,
      timeDomain: s.timeDomain,
      monteCarlo: s.monteCarlo,
      powerHandling: s.powerHandling,
      thermalDrift: s.thermalDrift,
      specUnloadedQ: s.spec.unloaded_q,
      subMode: s.reliabilitySubMode,
      recentTasks: s.recentTasks,
      isAnalyzing: s.isAnalyzing,
      setReliabilitySubMode: s.setReliabilitySubMode,
      setCavityConfig: s.setCavityConfig,
      setSpec: s.setSpec,
      synthesize: s.synthesize,
      clearStageStale: s.clearStageStale,
      loadRecentTasks: s.loadRecentTasks,
      restoreTask: s.restoreTask,
      notify: s.notify,
    })),
  )
  const hasActiveMatrix = activeMatrix !== null
  const isCoaxial = cavityConfig.filterKind === 'coaxial_cavity'
  const isWaveguide = cavityConfig.filterKind === 'waveguide_iris'
  const isPcbOrSiw = isPcbOrSiwFilterKind(cavityConfig.filterKind)
  const isPlanarSteppedLpf = isPlanarLpfKind(cavityConfig.filterKind)
  const isMatrixlessLpf = !hasActiveMatrix && isPlanarSteppedLpf
  const isReliabilityVisible =
    activeStage === 'analysis' && activeTab === 'reliability' && !coTuneSplitOpen
  const isTdrVisible = isReliabilityVisible && subMode === 'tdr'

  const analysisAbortRef = useRef<AbortController | null>(null)
  const cncAbortRef = useRef<AbortController | null>(null)
  const analysisEpochRef = useRef(0)
  const cncEpochRef = useRef(0)
  const lpfAutoSwitchKeyRef = useRef<string | null>(null)
  const liveDesignSig = useMemo(
    () => computeReliabilityDesignSig({ spec, cavityConfig, activeMatrix }),
    [
      spec.filter_type,
      spec.order,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.return_loss_db,
      spec.topology,
      spec.unloaded_q,
      cavityConfig.filterKind,
      activeMatrix,
    ],
  )
  const prevDesignSigRef = useRef<string>(liveDesignSig)

  const [tdWindow, setTdWindow] = useState<'hann' | 'blackman' | 'rect'>('hann')
  const [tdrComputedWindow, setTdrComputedWindow] = useState<'hann' | 'blackman' | 'rect'>('hann')
  const tdrAutoTriedSigRef = useRef<string | null>(null)
  const [mcPerturbMode, setMcPerturbMode] = useState<'cnc002' | 'matrix_gauss'>(
    isCoaxial ? 'cnc002' : 'matrix_gauss',
  )
  const effectiveMcMode: 'cnc002' | 'matrix_gauss' = isCoaxial ? mcPerturbMode : 'matrix_gauss'
  const [gasPressureKpa, setGasPressureKpa] = useState<number>(101.3)
  const [numSamples, setNumSamples] = useState(500)
  const [freqTolMhz, setFreqTolMhz] = useState(0.8)
  const [couplingTolPct, setCouplingTolPct] = useState(1.2)
  const [seed, setSeed] = useState(42)
  const [cncTolBusy, setCncTolBusy] = useState(false)
  const [cncTolData, setCncTolData] = useState<{
    as_machined_yield_pct: number
    derived_freq_tol_mhz?: number
    derived_coupling_tol_pct?: number
    worst_3sigma_df_mhz: number
    tunable_margin_ok: boolean
    summary: string
    per_cavity_margin: { cavity: number; screw_spec: string; req_turns: number; margin_ok: boolean }[]
  } | null>(null)

  useEffect(() => {
    return () => {
      analysisEpochRef.current += 1
      cncEpochRef.current += 1
      analysisAbortRef.current?.abort()
      cncAbortRef.current?.abort()
    }
  }, [])

  // Abort & invalidate in-flight reliability requests whenever core filter spec or active matrix changes
  useEffect(() => {
    if (prevDesignSigRef.current === liveDesignSig) return
    prevDesignSigRef.current = liveDesignSig
    const hadLocalAnalysis = analysisAbortRef.current !== null
    analysisEpochRef.current += 1
    cncEpochRef.current += 1
    analysisAbortRef.current?.abort()
    analysisAbortRef.current = null
    cncAbortRef.current?.abort()
    cncAbortRef.current = null
    setCncTolBusy(false)
    setCncTolData(null)
    if (hadLocalAnalysis) {
      useFilterStore.setState({ isAnalyzing: false })
    }
  }, [liveDesignSig])

  // P0-07: Force Monte Carlo to matrix_gauss and purge stale coax CNC data on non-coaxial filters
  useEffect(() => {
    if (!isCoaxial) {
      setMcPerturbMode('matrix_gauss')
      setCncTolData(null)
    }
  }, [isCoaxial])

  // P1-06: Auto-prefer wideband spurious / PCB reliability view when entering Stage ⑤ for matrix-less planar LPF
  useEffect(() => {
    if (!isMatrixlessLpf) {
      lpfAutoSwitchKeyRef.current = null
      return
    }
    if (!isReliabilityVisible) return
    const key = `${cavityConfig.filterKind}|${spec.filter_type}`
    if (lpfAutoSwitchKeyRef.current === key) return
    lpfAutoSwitchKeyRef.current = key
    if (subMode !== 'spurious') {
      setReliabilitySubMode('spurious')
    }
  }, [isMatrixlessLpf, isReliabilityVisible, cavityConfig.filterKind, spec.filter_type, subMode, setReliabilitySubMode])

  const cancelActiveAnalysis = useCallback(() => {
    analysisEpochRef.current += 1
    cncEpochRef.current += 1
    analysisAbortRef.current?.abort()
    analysisAbortRef.current = null
    cncAbortRef.current?.abort()
    cncAbortRef.current = null
    setCncTolBusy(false)
    useFilterStore.setState({ isAnalyzing: false })
    notify('info', '已取消正在运行的可靠性分析')
  }, [notify])

  const runTimeDomainCancellable = useCallback(
    async (windowKind: 'hann' | 'blackman' | 'rect' = 'hann') => {
      if (!activeMatrix || isMatrixlessLpf) {
        if (!activeMatrix) notify('warning', '请先运行综合生成耦合矩阵后再计算时域响应')
        return
      }
      analysisAbortRef.current?.abort()
      const controller = new AbortController()
      analysisAbortRef.current = controller
      const reqEpoch = ++analysisEpochRef.current
      const startSig = computeReliabilityDesignSig(useFilterStore.getState())
      useFilterStore.setState({ isAnalyzing: true, error: null })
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
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        useFilterStore.setState((s) => {
          if (computeReliabilityDesignSig(s) !== startSig) return s
          return {
            timeDomain: data,
            isAnalyzing: false,
            staleStages: { ...s.staleStages, analysis: null },
          }
        })
        void loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        if (
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '时域仿真失败'
        useFilterStore.setState({ isAnalyzing: false, error: msg })
        notify('error', '时域仿真失败', msg)
      } finally {
        if (analysisAbortRef.current === controller) {
          analysisAbortRef.current = null
        }
        if (reqEpoch === analysisEpochRef.current) {
          useFilterStore.setState({ isAnalyzing: false })
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      spec.filter_type,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      numPoints,
      spanFactor,
      loadRecentTasks,
      notify,
    ],
  )

  const runMonteCarloCancellable = useCallback(
    async (params: { num_samples: number; freq_tol_mhz: number; coupling_tol_pct: number; seed: number }) => {
      if (!activeMatrix || isMatrixlessLpf) {
        if (!activeMatrix) notify('warning', '尚未生成耦合矩阵', '请先运行综合再执行蒙特卡洛良率分析')
        return
      }
      analysisAbortRef.current?.abort()
      const controller = new AbortController()
      analysisAbortRef.current = controller
      const reqEpoch = ++analysisEpochRef.current
      const startSig = computeReliabilityDesignSig(useFilterStore.getState())
      useFilterStore.setState({ isAnalyzing: true, error: null })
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
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        useFilterStore.setState((s) => {
          if (computeReliabilityDesignSig(s) !== startSig) return s
          return {
            monteCarlo: data,
            isAnalyzing: false,
            staleStages: { ...s.staleStages, analysis: null },
          }
        })
        void loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        if (
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '蒙特卡洛分析失败'
        useFilterStore.setState({ isAnalyzing: false, error: msg })
        notify('error', '蒙特卡洛分析失败', msg)
      } finally {
        if (analysisAbortRef.current === controller) {
          analysisAbortRef.current = null
        }
        if (reqEpoch === analysisEpochRef.current) {
          useFilterStore.setState({ isAnalyzing: false })
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      spec.filter_type,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      spanFactor,
      masks,
      loadRecentTasks,
      notify,
    ],
  )

  const runPowerHandlingCancellable = useCallback(
    async (opts?: {
      resonator_gap_mm?: number
      cavity_impedance_ohm?: number
      ambient_pressure_torr?: number
      filter_kind?: string
      waveguide_a_mm?: number
      waveguide_b_mm?: number
      radius_mm?: number
      top_diel_thickness_mm?: number
      top_diel_er?: number
      substrate_er?: number
    }) => {
      if (!activeMatrix || isMatrixlessLpf) {
        if (!activeMatrix) notify('warning', '尚未生成耦合矩阵', '请先运行综合再执行功率容量分析')
        return
      }
      analysisAbortRef.current?.abort()
      const controller = new AbortController()
      analysisAbortRef.current = controller
      const reqEpoch = ++analysisEpochRef.current
      const startSig = computeReliabilityDesignSig(useFilterStore.getState())
      useFilterStore.setState({ isAnalyzing: true, error: null })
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
          typeof opts?.cavity_impedance_ohm === 'number' &&
          Number.isFinite(opts.cavity_impedance_ohm) &&
          opts.cavity_impedance_ohm >= 10.0
        ) {
          payload.cavity_impedance_ohm = Math.min(300, opts.cavity_impedance_ohm)
        }
        if (
          typeof opts?.ambient_pressure_torr === 'number' &&
          Number.isFinite(opts.ambient_pressure_torr) &&
          opts.ambient_pressure_torr >= 0.0
        ) {
          payload.ambient_pressure_torr = Math.min(3800, Math.max(0.0, opts.ambient_pressure_torr))
        }
        if (opts?.filter_kind) payload.filter_kind = opts.filter_kind
        if (typeof opts?.waveguide_a_mm === 'number' && Number.isFinite(opts.waveguide_a_mm)) {
          payload.waveguide_a_mm = opts.waveguide_a_mm
        }
        if (typeof opts?.waveguide_b_mm === 'number' && Number.isFinite(opts.waveguide_b_mm)) {
          payload.waveguide_b_mm = opts.waveguide_b_mm
        }
        if (typeof opts?.radius_mm === 'number' && Number.isFinite(opts.radius_mm)) {
          payload.radius_mm = opts.radius_mm
        }
        if (typeof opts?.top_diel_thickness_mm === 'number' && opts.top_diel_thickness_mm > 0) {
          payload.top_diel_thickness_mm = opts.top_diel_thickness_mm
          payload.top_diel_er = opts.top_diel_er ?? 1.0
        }
        if (typeof opts?.substrate_er === 'number' && opts.substrate_er > 1.0) {
          payload.substrate_er = opts.substrate_er
        }
        const { data } = await postJsonEnvelope<PowerHandlingData>(
          '/api/v1/analyze/power',
          payload,
          { signal: controller.signal, fallbackError: '功率容量分析失败', timeoutMs: 45_000 },
        )
        if (!data) throw new Error('功率容量分析失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        useFilterStore.setState((s) => {
          if (computeReliabilityDesignSig(s) !== startSig) return s
          return {
            powerHandling: data,
            isAnalyzing: false,
            staleStages: { ...s.staleStages, analysis: null },
          }
        })
        void loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        if (
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '功率容量分析失败'
        useFilterStore.setState({ isAnalyzing: false, error: msg })
        notify('error', '功率容量分析失败', msg)
      } finally {
        if (analysisAbortRef.current === controller) {
          analysisAbortRef.current = null
        }
        if (reqEpoch === analysisEpochRef.current) {
          useFilterStore.setState({ isAnalyzing: false })
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      loadRecentTasks,
      notify,
    ],
  )

  const runThermalDriftCancellable = useCallback(
    async (
      cteVal: number,
      deltaTVal: number,
      opts?: { material_id?: string | null; tcr_per_c?: number },
    ) => {
      if (!activeMatrix || isMatrixlessLpf) {
        if (!activeMatrix) notify('warning', '尚未生成耦合矩阵', '请先运行综合再执行温漂分析')
        return
      }
      analysisAbortRef.current?.abort()
      const controller = new AbortController()
      analysisAbortRef.current = controller
      const reqEpoch = ++analysisEpochRef.current
      const startSig = computeReliabilityDesignSig(useFilterStore.getState())
      useFilterStore.setState({ isAnalyzing: true, error: null })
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
            cte_ppm_per_c: cteVal,
            tcr_per_c: opts?.tcr_per_c ?? 0.0,
            delta_temp_c: deltaTVal,
            filter_kind: cavityConfig.filterKind,
            top_diel_enabled: isCoaxial && cavityConfig.topDielEnabled,
          },
          { signal: controller.signal, fallbackError: '热漂移分析失败', timeoutMs: 45_000 },
        )
        if (!data) throw new Error('热漂移分析失败')
        if (
          controller.signal.aborted ||
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        useFilterStore.setState((s) => {
          if (computeReliabilityDesignSig(s) !== startSig) return s
          return {
            thermalDrift: data,
            isAnalyzing: false,
            staleStages: { ...s.staleStages, analysis: null },
          }
        })
        void loadRecentTasks()
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return
        if (
          reqEpoch !== analysisEpochRef.current ||
          computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
        ) {
          return
        }
        const msg = err instanceof Error ? err.message : '热漂移分析失败'
        useFilterStore.setState({ isAnalyzing: false, error: msg })
        notify('error', '热漂移分析失败', msg)
      } finally {
        if (analysisAbortRef.current === controller) {
          analysisAbortRef.current = null
        }
        if (reqEpoch === analysisEpochRef.current) {
          useFilterStore.setState({ isAnalyzing: false })
        }
      }
    },
    [
      activeMatrix,
      isMatrixlessLpf,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      spec.unloaded_q,
      spanFactor,
      loadRecentTasks,
      notify,
    ],
  )

  const tdrSig = useMemo(
    () =>
      activeMatrix
        ? `${tdWindow}|${spec.center_freq_mhz}|${spec.bandwidth_mhz}|${spec.order}|${activeMatrix
            .map((r) => r.map((v) => v.toFixed(4)).join(','))
            .join(';')}`
        : null,
    [tdWindow, spec.center_freq_mhz, spec.bandwidth_mhz, spec.order, activeMatrix],
  )

  useEffect(() => {
    if (!isTdrVisible || !hasActiveMatrix || isMatrixlessLpf || !tdrSig || timeDomain !== null || isAnalyzing) return
    if (tdrAutoTriedSigRef.current === tdrSig) return
    tdrAutoTriedSigRef.current = tdrSig
    setTdrComputedWindow(tdWindow)
    void runTimeDomainCancellable(tdWindow)
  }, [isTdrVisible, hasActiveMatrix, isMatrixlessLpf, tdrSig, timeDomain, isAnalyzing, runTimeDomainCancellable, tdWindow])

  const liveClearanceSummary = useMemo(() => {
    const order = activeMatrix ? Math.max(1, activeMatrix.length - 2) : Math.max(1, spec.order)
    return computeCavityClearances(cavityConfig, emSmData, emLiveTuneOverrides, order)
  }, [activeMatrix, spec.order, emSmData, emLiveTuneOverrides, cavityConfig])

  const liveMinScrewGap = liveClearanceSummary.minClearanceMm

  const topDielClearanceMeta = useMemo(() => {
    const active =
      isCoaxial &&
      cavityConfig.topDielEnabled &&
      cavityConfig.postStyle === 'straight_rod' &&
      cavityConfig.postCrossSection === 'circular'
    if (!active) return null
    let minResidualAirMm = Infinity
    let maxThicknessMm = 0
    for (let i = 0; i < liveClearanceSummary.rods.length; i++) {
      const screwD =
        cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? cavityConfig.tuningScrewDiameterMm
      const eff = resolveEffectiveTopDielectricDims({
        cfg: cavityConfig,
        cavityWidthMm: cavityConfig.cavityWidthMm,
        cavityHeightMm: liveClearanceSummary.cavH,
        rodDiameterMm: cavityConfig.rodDiameterMm,
        rodLengthMm: liveClearanceSummary.rods[i],
        tuningScrewDiameterMm: screwD,
        tuningScrewDepthMm: liveClearanceSummary.screws[i] ?? cavityConfig.tuningScrewDepthMm,
      })
      if (eff.enabled) {
        minResidualAirMm = Math.min(minResidualAirMm, eff.residualAirGapMm)
        maxThicknessMm = Math.max(maxThicknessMm, eff.thicknessMm)
      }
    }
    if (!Number.isFinite(minResidualAirMm)) return null
    return {
      residualAirGapMm: Number(Math.min(minResidualAirMm, liveMinScrewGap).toFixed(3)),
      thicknessMm: Number(maxThicknessMm.toFixed(3)),
      er: cavityConfig.topDielEr,
    }
  }, [isCoaxial, cavityConfig, liveClearanceSummary, liveMinScrewGap])

  const waveguidePowerDims = useMemo(
    () =>
      resolveWaveguidePowerDims({
        centerFreqMhz: spec.center_freq_mhz,
        cavityWidthMm: cavityConfig.cavityWidthMm,
        cavityHeightMm: cavityConfig.cavityHeightMm,
        waveguideData: wave3FamilyData.waveguide,
        planarBestPayload:
          planarAsmConverged?.filterKind === 'waveguide_iris'
            ? (planarAsmConverged.bestPayload as Record<string, unknown> | null)
            : null,
        emSceneData,
      }),
    [
      spec.center_freq_mhz,
      cavityConfig.cavityWidthMm,
      cavityConfig.cavityHeightMm,
      wave3FamilyData.waveguide,
      planarAsmConverged,
      emSceneData,
    ],
  )

  const effectivePowerGapMm = useMemo(() => {
    if (isCoaxial) {
      return Math.min(100, Math.max(0.06, Number(liveMinScrewGap.toFixed(3))))
    }
    if (isWaveguide) {
      return Math.min(100, Math.max(0.06, Number(waveguidePowerDims.bMm.toFixed(3))))
    }
    return Math.min(100, Math.max(0.06, Number(cavityConfig.substrateHeightMm.toFixed(3))))
  }, [isCoaxial, isWaveguide, liveMinScrewGap, waveguidePowerDims.bMm, cavityConfig.substrateHeightMm])

  const effectivePowerZOhm = useMemo(() => {
    if (isCoaxial) return 75.0
    if (isWaveguide) return waveguidePowerDims.cavityZOhm
    const rawZ0 = Number.isFinite(cavityConfig.z0Ohm) && cavityConfig.z0Ohm > 0 ? cavityConfig.z0Ohm : 50.0
    return Number(Math.min(300, Math.max(10, rawZ0)).toFixed(2))
  }, [isCoaxial, isWaveguide, waveguidePowerDims.cavityZOhm, cavityConfig.z0Ohm])

  const buildPowerHandlingOpts = useCallback(() => {
    const ambientPressureTorr =
      gasPressureKpa <= 0
        ? 1e-5
        : Math.min(3800, Math.max(0.01, Number((gasPressureKpa * 7.50062).toFixed(4))))
    if (isCoaxial) {
      return {
        resonator_gap_mm: effectivePowerGapMm,
        cavity_impedance_ohm: 75.0,
        ambient_pressure_torr: ambientPressureTorr,
        filter_kind: 'coaxial_cavity',
        top_diel_thickness_mm: topDielClearanceMeta?.thicknessMm ?? 0,
        top_diel_er: topDielClearanceMeta?.er ?? 1.0,
      }
    }
    if (isWaveguide) {
      const isCirc = cavityConfig.waveguideMode === 'circular'
      const wgDataObj = (wave3FamilyData.waveguide ?? null) as Record<string, unknown> | null
      const circRadius =
        isCirc && typeof wgDataObj?.diameter_mm === 'number' && wgDataObj.diameter_mm > 1
          ? Number((wgDataObj.diameter_mm / 2).toFixed(3))
          : undefined
      return {
        resonator_gap_mm: effectivePowerGapMm,
        cavity_impedance_ohm: waveguidePowerDims.cavityZOhm,
        ambient_pressure_torr: ambientPressureTorr,
        filter_kind: isCirc ? 'waveguide_circular' : 'waveguide_iris',
        waveguide_a_mm: waveguidePowerDims.aMm,
        waveguide_b_mm: waveguidePowerDims.bMm,
        radius_mm: circRadius,
      }
    }
    return {
      resonator_gap_mm: effectivePowerGapMm,
      cavity_impedance_ohm: effectivePowerZOhm,
      ambient_pressure_torr: ambientPressureTorr,
      filter_kind: cavityConfig.filterKind,
      substrate_er: isPcbOrSiw ? cavityConfig.substrateEr : 1.0,
    }
  }, [
    gasPressureKpa,
    isCoaxial,
    isWaveguide,
    isPcbOrSiw,
    effectivePowerGapMm,
    effectivePowerZOhm,
    waveguidePowerDims,
    topDielClearanceMeta,
    wave3FamilyData.waveguide,
    cavityConfig.filterKind,
    cavityConfig.waveguideMode,
    cavityConfig.substrateEr,
  ])
  const powerSyncSigRef = useRef<string | null>(null)
  const powerSyncSig = `${cavityConfig.filterKind}|${effectivePowerGapMm.toFixed(3)}|${effectivePowerZOhm.toFixed(1)}|${gasPressureKpa}`

  useEffect(() => {
    if (
      !isReliabilityVisible ||
      subMode !== 'power' ||
      !hasActiveMatrix ||
      isMatrixlessLpf ||
      powerHandling === null ||
      isAnalyzing
    ) {
      return
    }
    if (powerSyncSigRef.current === powerSyncSig) return
    const timer = window.setTimeout(() => {
      powerSyncSigRef.current = powerSyncSig
      void runPowerHandlingCancellable(buildPowerHandlingOpts())
    }, 200)
    return () => window.clearTimeout(timer)
  }, [
    isReliabilityVisible,
    subMode,
    hasActiveMatrix,
    isMatrixlessLpf,
    powerHandling,
    isAnalyzing,
    powerSyncSig,
    runPowerHandlingCancellable,
    buildPowerHandlingOpts,
  ])

  const runPhysicalCncTolerance = async () => {
    if (!activeMatrix || !isCoaxial || isMatrixlessLpf) return null
    cncAbortRef.current?.abort()
    const controller = new AbortController()
    cncAbortRef.current = controller
    const cncEpoch = ++cncEpochRef.current
    const startSig = computeReliabilityDesignSig(useFilterStore.getState())
    setCncTolBusy(true)
    try {
      const order = Math.max(2, activeMatrix.length - 2)
      const smDesign = (emSmData?.final_design ?? null) as Record<string, unknown> | null
      const smRods = Array.isArray(smDesign?.resonator_lengths_mm)
        ? (smDesign.resonator_lengths_mm as number[])
        : null
      const smIrises = Array.isArray(smDesign?.coupling_dims_mm)
        ? (smDesign.coupling_dims_mm as number[])
        : null
      const cavH =
        typeof smDesign?.cavity_height_mm === 'number' && Number.isFinite(smDesign.cavity_height_mm)
          ? smDesign.cavity_height_mm
          : cavityConfig.cavityHeightMm
      const rods =
        emLiveTuneOverrides.perRodLengths && emLiveTuneOverrides.perRodLengths.length === order
          ? emLiveTuneOverrides.perRodLengths
          : smRods && smRods.length === order
            ? smRods
            : Array.from({ length: order }, () => cavityConfig.rodLengthMm)
      const derivedFallbackIrises = (() => {
        const targets = computeMatrixTargets(activeMatrix, spec)
        return deriveCoaxialEffectiveParams(cavityConfig, targets).effectiveIrisWidths
      })()
      const irises =
        emLiveTuneOverrides.perIrisWidths && emLiveTuneOverrides.perIrisWidths.length === order - 1
          ? emLiveTuneOverrides.perIrisWidths
          : smIrises && smIrises.length === order - 1
            ? smIrises
            : derivedFallbackIrises.length === order - 1
              ? derivedFallbackIrises
              : Array.from({ length: order - 1 }, (_, idx) =>
                  Math.abs(activeMatrix[idx + 1]?.[idx + 2] ?? 1) <= 1e-5
                    ? 0
                    : Math.max(2.0, cavityConfig.cavityWidthMm * 0.45),
                )
      const screwDiams = Array.from({ length: order }, (_, i) => {
        const ov = cavityConfig.tuningScrewDiametersByCavity?.[i + 1]
        return typeof ov === 'number' && Number.isFinite(ov) && ov >= 0.8
          ? ov
          : cavityConfig.tuningScrewDiameterMm
      })
      const screwDepths =
        emLiveTuneOverrides.perScrewDepths && emLiveTuneOverrides.perScrewDepths.length === order
          ? emLiveTuneOverrides.perScrewDepths
          : Array.from({ length: order }, () => cavityConfig.tuningScrewDepthMm)
      const { data } = await postJsonEnvelope<{
        as_machined_yield_pct: number
        derived_freq_tol_mhz?: number
        derived_coupling_tol_pct?: number
        worst_3sigma_df_mhz: number
        tunable_margin_ok: boolean
        summary: string
        per_cavity_margin: { cavity: number; screw_spec: string; req_turns: number; margin_ok: boolean }[]
      }>(
        '/api/v1/analyze/cnc-tolerance',
        {
          matrix: activeMatrix,
          topology: goldenResult?.topology ?? spec.topology,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          rod_lengths_mm: rods,
          cavity_height_mm: cavH,
          cavity_width_mm:
            cavityConfig.cavityWidthMm > 0.8
              ? Math.min(500, cavityConfig.cavityWidthMm)
              : undefined,
          channel_mode: cavityConfig.channelMode,
          rod_diameter_mm: cavityConfig.rodDiameterMm,
          post_style: cavityConfig.postStyle,
          post_cross_section: cavityConfig.postCrossSection,
          tuning_screw_diameters_mm: screwDiams,
          tuning_screw_depths_mm: screwDepths,
          iris_widths_mm: irises,
          rod_tol_mm: 0.02,
          iris_tol_mm: 0.02,
          target_rl_db: Math.max(12, spec.return_loss_db - 2),
          num_samples: 300,
          unloaded_q:
            typeof specUnloadedQ === 'number' ||
            (Array.isArray(specUnloadedQ) && specUnloadedQ.length > 0)
              ? specUnloadedQ
              : 4000,
          ...serializeTopDielectricPayload(cavityConfig),
        },
        { signal: controller.signal, fallbackError: 'CNC 物理公差核算失败' },
      )
      if (
        controller.signal.aborted ||
        cncEpoch !== cncEpochRef.current ||
        computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
      ) {
        return null
      }
      setCncTolData(data)
      clearStageStale('analysis')
      return data
    } catch (e) {
      if (
        controller.signal.aborted ||
        cncEpoch !== cncEpochRef.current ||
        computeReliabilityDesignSig(useFilterStore.getState()) !== startSig ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return null
      }
      notify('error', 'CNC ±0.02mm 公差核算失败', e instanceof Error ? e.message : String(e))
      return null
    } finally {
      if (cncAbortRef.current === controller) {
        cncAbortRef.current = null
      }
      if (cncEpoch === cncEpochRef.current) {
        setCncTolBusy(false)
      }
    }
  }

  const [thermalMaterials, setThermalMaterials] = useState<CavityThermalMaterial[]>(
    FALLBACK_THERMAL_MATERIALS,
  )
  const [selectedMaterialId, setSelectedMaterialId] = useState<string>('aluminum_6061')
  const [cte, setCte] = useState(23.6)
  const [tcr, setTcr] = useState(0.0038)
  const [includeTcrLoss, setIncludeTcrLoss] = useState(true)
  const [deltaTemp, setDeltaTemp] = useState(50)
  const [isSyncedToCavity, setIsSyncedToCavity] = useState(true)
  const userOverrodeMaterialRef = useRef(false)

  // Keep thermal preset aligned with Stage ② housing & resonator dual materials unless user manually chose one
  const isMixedStage3 = cavityMaterial !== resonatorMaterial
  const stage2CompositeCte = useMemo(() => {
    const mH = METAL_BY_ID[cavityMaterial] ?? METAL_BY_ID.silver
    const mP = METAL_BY_ID[resonatorMaterial] ?? mH
    return Number((0.28 * mH.cte + 0.72 * mP.cte).toFixed(2))
  }, [cavityMaterial, resonatorMaterial])
  const stage2MaterialLabel = formatDualMaterialLabel(cavityMaterial, resonatorMaterial)

  const resyncMaterialToCavity = () => {
    userOverrodeMaterialRef.current = false
    setIsSyncedToCavity(true)
    if (isMixedStage3) {
      setSelectedMaterialId('stage2_mixed')
      setCte(stage2CompositeCte)
      setTcr(0.0038)
      return
    }
    const mappedId =
      cavityMaterial === 'copper'
        ? 'red_copper'
        : cavityMaterial === 'aluminum'
          ? 'aluminum_pure'
          : cavityMaterial === 'brass' || cavityMaterial === 'gold'
            ? 'brass'
            : 'aluminum_6061'
    const found = thermalMaterials.find((m) => m.id === mappedId)
    if (found) {
      setSelectedMaterialId(found.id)
      setCte(found.cte_ppm_per_c)
      setTcr(found.tcr_per_c)
    }
  }
  useEffect(() => {
    if (userOverrodeMaterialRef.current) return
    setIsSyncedToCavity(true)
    if (isMixedStage3) {
      setSelectedMaterialId('stage2_mixed')
      setCte(stage2CompositeCte)
      setTcr(0.0038)
      return
    }
    const mappedId =
      cavityMaterial === 'copper'
        ? 'red_copper'
        : cavityMaterial === 'aluminum'
          ? 'aluminum_pure'
          : cavityMaterial === 'brass' || cavityMaterial === 'gold'
            ? 'brass'
            : 'aluminum_6061'
    const found = thermalMaterials.find((m) => m.id === mappedId)
    if (found) {
      setSelectedMaterialId(found.id)
      setCte(found.cte_ppm_per_c)
      setTcr(found.tcr_per_c)
    }
  }, [cavityMaterial, resonatorMaterial, isMixedStage3, stage2CompositeCte, thermalMaterials])

  useEffect(() => {
    const controller = new AbortController()
    getJsonEnvelope<CavityThermalMaterial[]>('/api/v1/analyze/thermal/materials', {
      signal: controller.signal,
      timeoutMs: 15_000,
    })
      .then(({ data }) => {
        if (!controller.signal.aborted && Array.isArray(data) && data.length > 0) {
          setThermalMaterials(data)
        }
      })
      .catch(() => {
        // Keep handbook fallback presets if offline
      })
    return () => {
      controller.abort()
    }
  }, [])

  const selectedMaterial = useMemo(
    () => thermalMaterials.find((m) => m.id === selectedMaterialId) ?? null,
    [thermalMaterials, selectedMaterialId],
  )

  const displayMaterial = useMemo<CavityThermalMaterial>(() => {
    if (selectedMaterial) return selectedMaterial
    if (selectedMaterialId === 'stage2_mixed') {
      const housingPresetId =
        cavityMaterial === 'copper'
          ? 'red_copper'
          : cavityMaterial === 'aluminum'
            ? 'aluminum_pure'
            : cavityMaterial === 'brass' || cavityMaterial === 'gold'
              ? 'brass'
              : 'aluminum_6061'
      const housingMat =
        thermalMaterials.find((m) => m.id === housingPresetId) ?? thermalMaterials[0]
      const mP = METAL_BY_ID[resonatorMaterial] ?? METAL_BY_ID.silver
      return {
        id: 'stage2_mixed',
        name: `双金属组合：${stage2MaterialLabel}`,
        grade: stage2MaterialLabel,
        cte_ppm_per_c: stage2CompositeCte,
        thermal_conductivity_w_mk: housingMat?.thermal_conductivity_w_mk ?? 167.0,
        bulk_conductivity_s_m: housingMat?.bulk_conductivity_s_m ?? 2.5e7,
        surface_conductivity_s_m: mP.sigma,
        tcr_per_c: tcr,
        density_g_cm3: housingMat?.density_g_cm3 ?? 2.7,
        silver_plated: cavityMaterial === 'silver' || resonatorMaterial === 'silver',
        is_composite_estimate: true,
        notes: `联动阶段 ② 异质双金属（0.28·CTE壳 + 0.72·CTE杆 = ${stage2CompositeCte} ppm/°C），表面电导按谐振杆取均值`,
      }
    }
    return {
      id: 'custom',
      name: '自定义材料',
      grade: '自定义热膨胀参数 (Custom)',
      cte_ppm_per_c: cte,
      thermal_conductivity_w_mk: 167.0,
      bulk_conductivity_s_m: 2.5e7,
      surface_conductivity_s_m: 6.1e7,
      tcr_per_c: tcr,
      density_g_cm3: 2.7,
      silver_plated: true,
      is_composite_estimate: true,
      notes: `手动设定的热膨胀 CTE = ${cte.toFixed(2)} ppm/°C 与电阻温漂系数 α_R`,
    }
  }, [
    selectedMaterial,
    selectedMaterialId,
    cavityMaterial,
    resonatorMaterial,
    thermalMaterials,
    stage2MaterialLabel,
    stage2CompositeCte,
    cte,
    tcr,
  ])

  const handleMaterialChange = (matId: string) => {
    userOverrodeMaterialRef.current = true
    setIsSyncedToCavity(false)
    setSelectedMaterialId(matId)
    const found = thermalMaterials.find((m) => m.id === matId)
    if (found) {
      setCte(found.cte_ppm_per_c)
      setTcr(found.tcr_per_c)
    }
  }

  const mcOption = useMemo<EChartsOption>(() => buildMonteCarloOption(monteCarlo), [monteCarlo])

  const powerOption = useMemo<EChartsOption>(
    () => buildPowerHandlingOption(powerHandling),
    [powerHandling],
  )

  const thermalOption = useMemo<EChartsOption>(
    () => buildThermalDriftOption(thermalDrift),
    [thermalDrift],
  )

  const tdrOption = useMemo<EChartsOption>(() => buildTdrOption(timeDomain), [timeDomain])

  const maxStoredEnergy = useMemo(() => {
    if (!powerHandling || powerHandling.peak_energy_nj_per_w.length === 0) return null
    const finiteEnergies = powerHandling.peak_energy_nj_per_w.filter((v) => Number.isFinite(v))
    return finiteEnergies.length > 0 ? Math.max(...finiteEnergies) : null
  }, [powerHandling])

  const liveBreakdownPower = useMemo(() => {
    const effGapMm = Math.max(0.15, effectivePowerGapMm)
    const pRatio = Math.max(0.08, gasPressureKpa / 101.3)
    // Bandwidth-aware energy scaling: physical V_gap^2 / P_in scales with stored energy (nJ/W) ~ 1 / BW
    // Ref baseline: 4.5 nJ/W @ 1.4mm gap, 101.3 kPa -> ~490 W CW
    const fbw = Math.max(0.002, spec.bandwidth_mhz / Math.max(10, spec.center_freq_mhz))
    const energyScale =
      maxStoredEnergy !== null && maxStoredEnergy > 0
        ? 4.5 / maxStoredEnergy
        : (fbw / 0.04) * Math.pow(3.2 / (powerHandling ? Math.max(0.5, powerHandling.max_voltage_norm) : 3.2), 2)
    const cwWatts = Math.round(
      490 * Math.pow(effGapMm / 1.4, 1.7) * Math.pow(pRatio, 1.5) * energyScale,
    )
    const pulseKw = (cwWatts * 7.6) / 1000
    return { cwWatts: Math.max(1, cwWatts), pulseKw: Math.max(0.01, pulseKw), effGapMm }
  }, [effectivePowerGapMm, gasPressureKpa, maxStoredEnergy, powerHandling, spec.bandwidth_mhz, spec.center_freq_mhz])

  const relHostRef = useRef<HTMLDivElement | null>(null)
  const [inspWidth, adjustInspWidth, resetInspWidth] = useResizablePane(
    'stage4_insp',
    276,
    228,
    440,
    {
      containerRef: relHostRef,
      axis: 'width',
      minSiblingPx: 420,
      otherPanePx: 6,
    },
  )

  const title =
    subMode === 'tdr'
      ? '时域冲激与反射 TDR'
      : subMode === 'mc'
        ? '蒙特卡洛与 CNC 公差良率'
        : subMode === 'power'
          ? '功率与储能容量'
          : '双金属温漂分析 (CTE)'

  if (subMode === 'spurious') return <WidebandSpuriousSection isActiveVisible={isReliabilityVisible} />
  if (subMode === 'sensitivity') return <SensitivitySweepSection isActiveVisible={isReliabilityVisible} />

  return (
    <div
      ref={relHostRef}
      className="w-full h-full flex flex-col lg:flex-row overflow-hidden text-xs"
      style={{ background: 'var(--s0)' }}
    >
      {/* Draggable Left Parameter Inspector (.rf-insp) */}
      <aside
        className="rf-insp rf-split-lg max-h-[42vh] lg:max-h-none border-r-0"
        style={{ '--pane-w': `${inspWidth}px` } as React.CSSProperties}
      >
        <div className="rf-pnh">
          <b>{title}</b>
          <div className="flex-1" />
          <span className="rf-tag">参数</span>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto">
          {subMode === 'tdr' && (
            <div className="rf-acc border-b-0">
              <div className="rf-acc-h" style={{ cursor: 'default' }}>
                <span>频域→时域 IFFT / TDR 参数</span>
              </div>
              <div className="rf-acc-b space-y-2">
                <div className="space-y-1">
                  <label className="text-[10.5px]" style={{ color: 'var(--t3)' }}>
                    加窗函数 (旁瓣抑制)
                  </label>
                  <select
                    value={tdWindow}
                    onChange={(e) => {
                      const nextWin = e.target.value as 'hann' | 'blackman' | 'rect'
                      setTdWindow(nextWin)
                      if (hasActiveMatrix && !isMatrixlessLpf) {
                        tdrAutoTriedSigRef.current = null
                        setTdrComputedWindow(nextWin)
                        void runTimeDomainCancellable(nextWin)
                      }
                    }}
                    className="rf-inp w-full"
                  >
                    <option value="hann">Hann 窗（均衡分辨率/旁瓣）</option>
                    <option value="blackman">Blackman 窗（高动态低旁瓣）</option>
                    <option value="rect">矩形窗（最窄主瓣）</option>
                  </select>
                </div>
                <div className="text-[10.5px] leading-relaxed pt-1" style={{ color: 'var(--t3)' }}>
                  对当前二端口 S11/S21 执行 4× 补零 IFFT，直观识别反射时延峰（端口/抽头失配位置）与群时延包络振铃。
                </div>
              </div>
            </div>
          )}

          {subMode === 'mc' && (
            <div className="rf-acc border-b-0">
              <div className="rf-acc-h" style={{ cursor: 'default' }}>
                <span>{isCoaxial ? '蒙特卡洛与 ±0.02mm CNC 公差合一' : '蒙特卡洛矩阵公差统计'}</span>
              </div>
              <div className="rf-acc-b">
                <div className="space-y-1">
                  <label className="text-[10.5px]" style={{ color: 'var(--t3)' }}>
                    扰动源模式
                  </label>
                  <select
                    value={effectiveMcMode}
                    disabled={!isCoaxial}
                    title={
                      !isCoaxial
                        ? '非同轴拓扑仅使用耦合矩阵高斯公差模式（PCB/SIW 物理蚀刻与钻偏良率请见右侧专属套件）'
                        : undefined
                    }
                    onChange={(e) => setMcPerturbMode(e.target.value as 'cnc002' | 'matrix_gauss')}
                    className="rf-inp w-full"
                  >
                    {isCoaxial && <option value="cnc002">±0.02mm CNC 尺寸公差 + 统计包络</option>}
                    <option value="matrix_gauss">仅耦合矩阵高斯公差 (σf / σk)</option>
                  </select>
                </div>
                <div className="rf-nf">
                  <span className="lab">样本数 N</span>
                  <NumericInput
                    min={50}
                    max={2000}
                    step={100}
                    integer
                    value={numSamples}
                    onChange={setNumSamples}
                    className="rf-inp text-right"
                  />
                </div>
                <ScrubNumericField
                  label="频率公差 σf"
                  step={0.1}
                  min={0}
                  max={100}
                  precision={3}
                  value={freqTolMhz}
                  onChange={setFreqTolMhz}
                  unit="MHz"
                  inputWidthClass="w-[78px]"
                />
                <ScrubNumericField
                  label="耦合公差 σk"
                  step={0.2}
                  min={0}
                  max={50}
                  precision={2}
                  value={couplingTolPct}
                  onChange={setCouplingTolPct}
                  unit="%"
                  inputWidthClass="w-[78px]"
                />
                <div className="rf-nf">
                  <span className="lab">随机种子 Seed</span>
                  <NumericInput
                    min={0}
                    max={999999}
                    step={1}
                    integer
                    value={seed}
                    onChange={setSeed}
                    className="rf-inp text-right"
                  />
                </div>
                <div className="text-[10.5px] leading-relaxed pt-1" style={{ color: 'var(--t3)' }}>
                  以当前耦合矩阵为标称值施加独立高斯扰动，统计 P05/P50/P95 包络与带内通带良率。
                </div>

                {/* V6 Cross-Link to ② Physical CNC ±0.02mm Tolerance Yield ([A2]) — Coaxial only */}
                {effectiveMcMode === 'cnc002' && isCoaxial && (
                  <div
                    className="mt-2 rounded p-2 space-y-1.5"
                    style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
                  >
                    <div className="flex items-center justify-between text-[10.5px]">
                      <span className="font-semibold" style={{ color: 'var(--t1)' }}>
                        🔗 物理 ±0.02mm CNC 联动
                      </span>
                      <span className="rf-tag cy rf-mono">
                        {cavityConfig.cavityWidthMm}×{cavityConfig.cavityHeightMm}mm
                      </span>
                    </div>
                    <button
                      type="button"
                      disabled={cncTolBusy || isAnalyzing || !hasActiveMatrix || isMatrixlessLpf}
                      onClick={() => void runPhysicalCncTolerance()}
                      className="rf-btn sm acc w-full justify-center"
                    >
                      {cncTolBusy ? '核算中…' : '核算 ±0.02mm 直通良率与螺钉余量'}
                    </button>
                    {cncTolData && (
                      <div className="space-y-1 text-[10px] rf-mono pt-0.5">
                        <div className="flex items-center justify-between">
                          <span style={{ color: 'var(--t2)' }}>裸腔直通良率</span>
                          <b style={{ color: 'var(--ac)' }}>{cncTolData.as_machined_yield_pct.toFixed(1)}%</b>
                        </div>
                        <div className="flex items-center justify-between">
                          <span style={{ color: 'var(--t2)' }}>3σ 频偏</span>
                          <b style={{ color: 'var(--wa)' }}>±{cncTolData.worst_3sigma_df_mhz.toFixed(1)} MHz</b>
                        </div>
                        <div className="font-sans leading-snug" style={{ color: 'var(--t3)' }}>
                          {cncTolData.summary}
                        </div>
                        {!cncTolData.tunable_margin_ok && (
                          <button
                            type="button"
                            onClick={() => {
                              const topGap = Math.max(
                                0.6,
                                cavityConfig.cavityHeightMm - cavityConfig.rodLengthMm,
                              )
                              const recDepth = Number(
                                Math.max(0.3, Math.min(topGap - 0.6, topGap * 0.38)).toFixed(2),
                              )
                              setCavityConfig({ tuningScrewDepthMm: recDepth })
                              notify(
                                'success',
                                `已将标称螺钉预留深度居中设为 ${recDepth} mm`,
                                '正反调谐余量已同步回写阶段 ②，可重新核算 ±0.02mm 行程裕量',
                              )
                            }}
                            className="rf-btn sm pri w-full justify-center mt-1"
                            title="将调谐螺钉标称深度设为顶隙的 38%，兼顾旋出与旋入双向余量"
                          >
                            一键居中螺钉预留深度至阶段②
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                )}
                {monteCarlo && monteCarlo.yield_pct < 85 && (
                  <button
                    type="button"
                    onClick={() => {
                      const nextRl = Number(Math.min(26, spec.return_loss_db + 2).toFixed(1))
                      setSpec({ return_loss_db: nextRl })
                      void synthesize()
                      notify(
                        'success',
                        `已将目标 RL 提升至 ${nextRl} dB 并重新综合`,
                        '通过留出更高回损设计裕量改善公差量产直通率',
                      )
                    }}
                    className="rf-btn sm acc w-full justify-center mt-2"
                    title="提升目标回损设计裕量 +2 dB 并回写阶段 ① 重新综合"
                  >
                    ↑ 良率偏低：提升目标 RL (+2 dB) 至阶段①
                  </button>
                )}
              </div>
            </div>
          )}

          {subMode === 'power' && (
            <div className="rf-acc border-b-0">
              <div className="rf-acc-h justify-between" style={{ cursor: 'default' }}>
                <span>腔体群时延储能分析</span>
                <span className="rf-tag cy">🔗 ② 腔体</span>
              </div>
              <div className="rf-acc-b">
                <div className="rf-nf">
                  <span className="lab">基准无载 Q_u</span>
                  <span className="rf-mono text-right" style={{ color: 'var(--ac)' }}>
                    {specUnloadedQ !== null ? specUnloadedQ : '∞ (无损)'}
                  </span>
                </div>
                <div className="rf-nf">
                  <span className="lab">参考输入功率</span>
                  <span className="rf-mono text-right" style={{ color: 'var(--t1)' }}>
                    1.0 W (Norm)
                  </span>
                </div>
                <div className="space-y-1 pt-1">
                  <label className="text-[10.5px]" style={{ color: 'var(--t3)' }}>
                    环境气压 (Paschen 击穿 / 真空微放电)
                  </label>
                  <select
                    value={gasPressureKpa}
                    onChange={(e) => setGasPressureKpa(Number(e.target.value))}
                    className="rf-inp w-full"
                  >
                    <option value={101.3}>地面常压 (101.3 kPa / 760 Torr)</option>
                    <option value={30}>万米高空低气压 (30 kPa / 225 Torr)</option>
                    <option value={10}>平流层高空 (10 kPa / 75 Torr)</option>
                    <option value={0}>宇航高真空 (10⁻⁵ Torr · Multipactor)</option>
                  </select>
                </div>
                {isCoaxial ? (
                  <div
                    className="mt-2 rounded p-2 space-y-1.5 text-[10.5px]"
                    style={{
                      background: 'var(--s0)',
                      border:
                        liveMinScrewGap < 0.7
                          ? '1px solid var(--er-l)'
                          : '1px solid var(--ln2)',
                    }}
                  >
                    <div className="flex items-center justify-between">
                      <span style={{ color: 'var(--t2)' }}>
                        {topDielClearanceMeta ? '有效残余空气间隙' : '当前最小螺钉间隙'}
                      </span>
                      <b
                        className="rf-mono"
                        style={{
                          color: liveMinScrewGap >= 0.7 ? 'var(--ok)' : 'var(--er)',
                        }}
                      >
                        {liveMinScrewGap.toFixed(2)} mm
                        {cavityConfig.postStyle === 'hollow_post' ? ' (孔壁/孔底)' : ''}
                      </b>
                    </div>
                    {topDielClearanceMeta && (
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="rf-tag am rf-mono">
                          陶瓷加载残余气隙 {topDielClearanceMeta.residualAirGapMm.toFixed(2)} mm
                        </span>
                        <span className="text-[10px] rf-mono" style={{ color: 'var(--t3)' }}>
                          已扣陶瓷环厚 {topDielClearanceMeta.thicknessMm.toFixed(2)} mm (εr={topDielClearanceMeta.er})
                        </span>
                      </div>
                    )}
                    <div className="text-[10px] leading-snug" style={{ color: 'var(--t3)' }}>
                      常压空气击穿阈值 ≈ 3 kV/mm（降额 1.5 kV/mm）；
                      {liveMinScrewGap < 0.7
                        ? '⚠ 当前有效空气间隙 < 0.70 mm，高功率易放电击穿。'
                        : '当前机械间隙安全，建议结合右侧峰值电压 |V_k| 评估高功率裕度。'}
                    </div>
                    {(liveMinScrewGap < 0.9 ||
                      (powerHandling?.estimated_air_breakdown_power_w != null &&
                        powerHandling.estimated_air_breakdown_power_w * 0.25 < 150)) && (
                      <button
                        type="button"
                        onClick={() => {
                          const nextH = Number((cavityConfig.cavityHeightMm + 2.0).toFixed(2))
                          setCavityConfig({ cavityHeightMm: nextH })
                          notify(
                            'success',
                            `已将腔体高度增至 ${nextH} mm (+2.0 mm)`,
                            '顶端空气间隙已增大并回写阶段 ②，功率击穿裕量将自动刷新',
                          )
                        }}
                        className="rf-btn sm pri w-full justify-center"
                        title="增大同轴腔高 +2.0 mm 拉大顶端高场空气间隙以提升击穿功率"
                      >
                        ↑ 增大腔高 +2.0 mm 提升击穿裕量至阶段②
                      </button>
                    )}
                  </div>
                ) : isWaveguide ? (
                  <div
                    className="mt-2 rounded p-2 space-y-1 text-[10.5px]"
                    style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
                  >
                    <div className="flex items-center justify-between">
                      <span style={{ color: 'var(--t2)' }}>波导高度 b / TE₁₀ 波阻抗</span>
                      <b className="rf-mono" style={{ color: 'var(--ac)' }}>
                        b={waveguidePowerDims.bMm.toFixed(2)} mm · {waveguidePowerDims.zTe10Ohm.toFixed(0)} Ω
                      </b>
                    </div>
                    <div className="text-[10px] leading-snug" style={{ color: 'var(--t3)' }}>
                      已按 {waveguidePowerDims.bandLabel} ({waveguidePowerDims.aMm.toFixed(2)}×{waveguidePowerDims.bMm.toFixed(2)} mm) 窄边高度 b 与 TE₁₀ 等效腔阻抗核算峰值场强；高功率瓶颈主要受膜片窗口边缘场强集中与窄边高度限制。
                    </div>
                  </div>
                ) : (
                  <div
                    className="mt-2 rounded p-2 space-y-1 text-[10.5px]"
                    style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
                  >
                    <div className="flex items-center justify-between">
                      <span style={{ color: 'var(--t2)' }}>PCB 基板厚 h / 参考 Z₀</span>
                      <b className="rf-mono" style={{ color: 'var(--ac)' }}>
                        h={cavityConfig.substrateHeightMm} mm · {effectivePowerZOhm.toFixed(0)} Ω
                      </b>
                    </div>
                    <div className="text-[10px] leading-snug" style={{ color: 'var(--t3)' }}>
                      微带 / SIW 无同轴螺钉间隙；此处按基板厚度 h 与特征阻抗 Z₀ 核算谐振储能，表面缝隙击穿与温升请结合右侧「PCB / SIW 专属可靠性套件」的功率与热评估卡片。
                    </div>
                  </div>
                )}
                <div className="text-[10.5px] leading-relaxed pt-1" style={{ color: 'var(--t3)' }}>
                  沿通带扫频提取各腔归一化峰值节点电压 |V_k| 与峰值储能 (nJ/W)，识别高功率击穿瓶颈腔体。
                </div>
              </div>
            </div>
          )}

          {subMode === 'thermal' && (
            <div className="rf-acc border-b-0">
              <div className="rf-acc-h justify-between gap-1.5" style={{ cursor: 'default' }}>
                <span className="whitespace-nowrap">材料与温漂参数</span>
              </div>
              <div className="rf-acc-b">
                <select
                  value={selectedMaterialId}
                  onChange={(e) => {
                    if (e.target.value === '__sync_cavity__' || e.target.value === 'stage2_mixed') {
                      resyncMaterialToCavity()
                    } else {
                      handleMaterialChange(e.target.value)
                    }
                  }}
                  title="选择温漂分析材料，或在手动切换后恢复沿用阶段 ② 腔体材质"
                  className="rf-inp"
                >
                  {isMixedStage3 && (
                    <option value="stage2_mixed">
                      ② 双金属组合：{stage2MaterialLabel} ({stage2CompositeCte} ppm/°C)
                    </option>
                  )}
                  {!isMixedStage3 && !isSyncedToCavity && (
                    <option value="__sync_cavity__">
                      ↻ 沿用 ② 腔体材质 ({stage2MaterialLabel})
                    </option>
                  )}
                  {thermalMaterials.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.cte_ppm_per_c} ppm/°C)
                    </option>
                  ))}
                  <option value="custom">自定义材料 (Custom)</option>
                </select>

                {isMixedStage3 && isSyncedToCavity && (
                  <div
                    className="rounded px-2 py-1.5 text-[10.5px] leading-relaxed"
                    style={{
                      background: 'var(--ac-s)',
                      border: '1px solid var(--ac-l)',
                      color: 'var(--ac-tx)',
                    }}
                  >
                    已自动联动 ② 腔体异质双金属组合（{formatDualMaterialLabel(cavityMaterial, resonatorMaterial)}），按
                    <span className="rf-mono font-semibold"> 0.28·CTE壳 + 0.72·CTE杆 </span>
                    解算等效 CTE = <span className="rf-mono font-semibold">{cte.toFixed(2)} ppm/°C</span>。
                  </div>
                )}

                {(isCoaxial || isWaveguide) ? (
                  <>
                    <button
                      type="button"
                      disabled={isAnalyzing || !hasActiveMatrix || isMatrixlessLpf}
                      onClick={() => {
                        const comp = thermalMaterials.find((m) => m.id === 'al_invar_comp')
                        const targetCte = comp?.cte_ppm_per_c ?? 3.5
                        const targetTcr = comp?.tcr_per_c ?? 0.0038
                        userOverrodeMaterialRef.current = true
                        setIsSyncedToCavity(false)
                        setSelectedMaterialId('al_invar_comp')
                        setCte(targetCte)
                        setTcr(targetTcr)
                        void runThermalDriftCancellable(targetCte, deltaTemp, {
                          material_id: 'al_invar_comp',
                          tcr_per_c: includeTcrLoss ? targetTcr : 0.0,
                        })
                      }}
                      className="rf-btn sm acc w-full justify-center"
                      title="一键加载 6061 铝腔 + 因瓦镀银杆双金属温补组合 (CTE 3.5 ppm/°C) 并运行温漂对比"
                    >
                      ✨ 尝试「铝壳 + 因瓦镀银杆」温补组合
                    </button>

                    {selectedMaterialId !== 'stage2_mixed' && selectedMaterialId !== 'custom' && (
                      <button
                        type="button"
                        onClick={() => {
                          const matMap: Record<string, Partial<CavityDesignConfig>> = {
                            aluminum_6061: { material: 'aluminum', resonatorMaterial: 'aluminum', screwMaterial: 'silver' },
                            aluminum_pure: { material: 'aluminum', resonatorMaterial: 'aluminum' },
                            aluminum_diecast: { material: 'aluminum', resonatorMaterial: 'aluminum', screwMaterial: 'silver' },
                            red_copper: { material: 'copper', resonatorMaterial: 'copper', screwMaterial: 'copper' },
                            brass: { material: 'brass', resonatorMaterial: 'brass', screwMaterial: 'brass' },
                            invar_36: { material: 'silver', resonatorMaterial: 'silver', screwMaterial: 'invar_silver' },
                            titanium_ti6al4v: { material: 'silver', resonatorMaterial: 'silver', screwMaterial: 'invar_silver' },
                            stainless_304: { material: 'silver', resonatorMaterial: 'silver', screwMaterial: 'stainless_steel' },
                            al_invar_comp: { material: 'aluminum', resonatorMaterial: 'silver', screwMaterial: 'invar_silver' },
                          }
                          const target = matMap[selectedMaterialId]
                          if (!target) return
                          setCavityConfig(target)
                          setIsSyncedToCavity(true)
                          notify(
                            'success',
                            `已将推荐材料方案写回阶段 ② (${formatDualMaterialLabel(target.material ?? cavityConfig.material, target.resonatorMaterial ?? cavityConfig.resonatorMaterial)})`,
                          )
                        }}
                        className="rf-btn sm pri w-full justify-center"
                        title="将当前选中的腔体/谐振杆/螺钉材料方案写回阶段 ② 物理结构"
                      >
                        ✓ 应用当前材料组合至阶段②
                      </button>
                    )}
                  </>
                ) : (
                  <div
                    className="rounded px-2 py-1.5 text-[10px] leading-snug"
                    style={{
                      background: 'var(--s0)',
                      border: '1px solid var(--ln)',
                      color: 'var(--t3)',
                    }}
                  >
                    当前为 PCB / SIW / 介质滤波器；如需调整板材 TCDk / CTE 温补方案，请直接在右侧「PCB / SIW 专属可靠性套件」中切换低漂移基材。
                  </div>
                )}

                {thermalDrift && Math.abs(thermalDrift.freq_shift_mhz) >= 0.25 && (
                  <button
                    type="button"
                    onClick={() => {
                      const shift = thermalDrift.freq_shift_mhz
                      const nextF0 = Number((spec.center_freq_mhz - 0.5 * shift).toFixed(2))
                      const nextBw = Number((spec.bandwidth_mhz + Math.abs(shift)).toFixed(2))
                      setSpec({ center_freq_mhz: nextF0, bandwidth_mhz: nextBw })
                      void synthesize()
                      notify(
                        'success',
                        `已按温漂 (${shift >= 0 ? '+' : ''}${shift.toFixed(2)} MHz) 预补偿阶段 ① 指标`,
                        `f₀ → ${nextF0} MHz，BW → ${nextBw} MHz 并已触发重新综合`,
                      )
                    }}
                    className="rf-btn sm ghost w-full justify-center"
                    title="将中心频率反偏 0.5·Δf 并将通带展宽 |Δf| 回写阶段 ①，确保高低温下通带仍覆盖指标"
                  >
                    ⇄ 按温漂预偏置 f₀ / 展宽 BW 至阶段①
                  </button>
                )}

                <ScrubNumericField
                  label="热膨胀 CTE"
                  step={0.5}
                  min={-100}
                  max={200}
                  precision={2}
                  value={cte}
                  onChange={(v) => {
                    setCte(v)
                    userOverrodeMaterialRef.current = true
                    setSelectedMaterialId('custom')
                  }}
                  unit="ppm/°C"
                  inputWidthClass="w-[96px]"
                />

                <ScrubNumericField
                  label="温升 ΔT"
                  title="相对 20°C 基准温差；有效区间 -85°C ~ +150°C"
                  step={5}
                  min={-85}
                  max={150}
                  precision={1}
                  value={deltaTemp}
                  onChange={setDeltaTemp}
                  unit="°C"
                  inputWidthClass="w-[78px]"
                />

                <label
                  className="flex items-center gap-1.5 text-[11px] cursor-pointer select-none pt-0.5"
                  style={{ color: 'var(--t1)' }}
                  title="按表面电阻 Rs ∝ √(1 + α_R·ΔT) 同步计算高温下无载 Q_u 衰减与插损恶化"
                >
                  <input
                    type="checkbox"
                    checked={includeTcrLoss}
                    onChange={(e) => setIncludeTcrLoss(e.target.checked)}
                    className="accent-cyan-500"
                  />
                  计入电阻温漂 (Q_u 衰减)
                </label>

                {selectedMaterialId === 'custom' && includeTcrLoss && (
                  <ScrubNumericField
                    label="自定义 α_R"
                    title="金属表面电阻温度系数 (单位 ×10⁻³ /°C)"
                    step={0.1}
                    min={-10}
                    max={50}
                    precision={2}
                    value={Number((tcr * 1e3).toFixed(2))}
                    onChange={(v) => setTcr(v * 1e-3)}
                    unit="×10⁻³/°C"
                    inputWidthClass="w-[104px]"
                  />
                )}

                <div
                  className="rounded p-2 space-y-1 text-[10px] mt-1"
                  style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-semibold truncate" style={{ color: 'var(--t0)' }}>
                      {displayMaterial.grade}
                    </span>
                    {selectedMaterialId === 'stage2_mixed' ? (
                      <span className="rf-tag cy">双金属联动</span>
                    ) : displayMaterial.is_composite_estimate ? (
                      <span className="rf-tag am">估算</span>
                    ) : null}
                  </div>
                  <div className="grid grid-cols-1 gap-y-0.5 rf-mono text-[9.5px]" style={{ color: 'var(--t2)' }}>
                    <div className="flex justify-between gap-2">
                      <span>热导率 k: {displayMaterial.thermal_conductivity_w_mk.toFixed(1)} W/(m·K)</span>
                      <span>密度 ρ: {displayMaterial.density_g_cm3.toFixed(2)} g/cm³</span>
                    </div>
                    <div className="flex justify-between gap-2">
                      <span>电导率 σ: {(displayMaterial.surface_conductivity_s_m / 1e7).toFixed(2)}×10⁷ S/m</span>
                      <span>α_R: {(displayMaterial.tcr_per_c * 1e3).toFixed(2)}×10⁻³ /°C</span>
                    </div>
                  </div>
                  <div className="leading-snug" style={{ color: 'var(--t3)' }}>
                    {displayMaterial.notes}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Sticky Inspector Run CTA Footer (.rf-pnf) */}
        <div className="rf-pnf">
          <button
            type="button"
            disabled={isAnalyzing || cncTolBusy || !hasActiveMatrix || isMatrixlessLpf}
            title={
              isMatrixlessLpf
                ? '平面低通无带通耦合矩阵，请使用右侧 PCB 专属可靠性套件或切换至宽带寄生视图'
                : !hasActiveMatrix
                  ? '请先在 ① 综合与拓扑运行综合生成耦合矩阵'
                  : isAnalyzing || cncTolBusy
                    ? '分析任务正在运行中，可点击右侧「取消」中断'
                    : undefined
            }
            onClick={() => {
              if (isMatrixlessLpf) return
              if (subMode === 'tdr') {
                tdrAutoTriedSigRef.current = tdrSig
                setTdrComputedWindow(tdWindow)
                void runTimeDomainCancellable(tdWindow)
              } else if (subMode === 'mc') {
                if (effectiveMcMode === 'cnc002' && isCoaxial) {
                  const startEpoch = analysisEpochRef.current
                  const startSig = computeReliabilityDesignSig(useFilterStore.getState())
                  void runPhysicalCncTolerance().then((cnc) => {
                    if (
                      analysisEpochRef.current !== startEpoch ||
                      computeReliabilityDesignSig(useFilterStore.getState()) !== startSig
                    ) {
                      return
                    }
                    const derivedSigmaF =
                      cnc && Number.isFinite(cnc.worst_3sigma_df_mhz) && cnc.worst_3sigma_df_mhz > 0
                        ? Number(Math.max(0.05, cnc.worst_3sigma_df_mhz / 3).toFixed(3))
                        : freqTolMhz
                    const derivedCoupPct =
                      cnc &&
                      typeof cnc.derived_coupling_tol_pct === 'number' &&
                      Number.isFinite(cnc.derived_coupling_tol_pct) &&
                      cnc.derived_coupling_tol_pct > 0
                        ? Number(Math.max(0.1, cnc.derived_coupling_tol_pct).toFixed(3))
                        : couplingTolPct
                    if (cnc) {
                      setFreqTolMhz(derivedSigmaF)
                      setCouplingTolPct(derivedCoupPct)
                    }
                    void runMonteCarloCancellable({
                      num_samples: numSamples,
                      freq_tol_mhz: derivedSigmaF,
                      coupling_tol_pct: derivedCoupPct,
                      seed,
                    })
                  })
                } else {
                  void runMonteCarloCancellable({
                    num_samples: numSamples,
                    freq_tol_mhz: freqTolMhz,
                    coupling_tol_pct: couplingTolPct,
                    seed,
                  })
                }
              } else if (subMode === 'power') {
                powerSyncSigRef.current = powerSyncSig
                void runPowerHandlingCancellable(buildPowerHandlingOpts())
              } else {
                void runThermalDriftCancellable(cte, deltaTemp, {
                  material_id:
                    selectedMaterialId === 'custom' || selectedMaterialId === 'stage2_mixed'
                      ? null
                      : selectedMaterialId,
                  tcr_per_c: includeTcrLoss ? tcr : 0.0,
                })
              }
            }}
            className="rf-btn acc flex-1"
          >
            {isAnalyzing || cncTolBusy ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Play className="w-3 h-3 fill-current" />
            )}
            {isAnalyzing || cncTolBusy
              ? '计算中...'
              : subMode === 'tdr'
                ? '刷新时域 TDR / IFFT'
                : subMode === 'mc'
                  ? '运行良率分析'
                  : subMode === 'power'
                    ? '计算峰值电压 / 储能'
                    : '运行温漂仿真'}
          </button>
          {(isAnalyzing || cncTolBusy) && (
            <button
              type="button"
              onClick={cancelActiveAnalysis}
              className="rf-btn danger shrink-0"
              title="立即中断当前正在运行的可靠性分析"
            >
              <X className="w-3 h-3" /> 取消
            </button>
          )}
        </div>
      </aside>
      <SplitResizer
        direction="horizontal"
        onResize={adjustInspWidth}
        onReset={resetInspWidth}
        className="hidden lg:flex"
      />

      {/* Right Results Stage: V4 .rf-kstrip + Full-Height .rf-panel EChart + History Strip */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-1.5 gap-1.5 overflow-y-auto">
        {isMatrixlessLpf && (
          <div className="rf-banner warn flex-wrap justify-between gap-2 shrink-0">
            <span className="inline-flex items-center gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              当前为无耦合矩阵平面低通 (LPF) 拓扑，基于带通耦合矩阵的「{title}」已暂停（避免误用旧带通矩阵）。请使用下方「PCB / SIW 专属可靠性套件」或切换至「宽带寄生」视图。
            </span>
            <button
              type="button"
              onClick={() => setReliabilitySubMode('spurious')}
              className="rf-btn sm pri shrink-0"
            >
              切换至宽带寄生视图
            </button>
          </div>
        )}

        {subMode === 'tdr' && timeDomain && !isMatrixlessLpf && (
          <div className="rf-kstrip shrink-0">
            <div className="rf-kc">
              <span>峰值群时延 Peak Delay</span>
              <b style={{ color: 'var(--wa)' }}>{timeDomain.peak_delay_ns.toFixed(2)}</b>
              <small>ns</small>
            </div>
            <div className="rf-kc">
              <span>时间分辨率 Δt_res</span>
              <b style={{ color: 'var(--ac)' }}>{timeDomain.time_resolution_ns.toFixed(2)}</b>
              <small>ns</small>
            </div>
            <div className="rf-kc">
              <span>无模糊视窗 T_max</span>
              <b>{timeDomain.max_unambiguous_ns.toFixed(1)}</b>
              <small>ns</small>
            </div>
            <div className="rf-kc">
              <span>窗函数</span>
              <b>
                {tdrComputedWindow === 'hann'
                  ? 'Hann 窗'
                  : tdrComputedWindow === 'blackman'
                    ? 'Blackman 窗'
                    : '矩形窗'}
              </b>
            </div>
          </div>
        )}
        {subMode === 'mc' &&
          !isMatrixlessLpf &&
          (monteCarlo || (isCoaxial && effectiveMcMode === 'cnc002' && cncTolData)) && (
          <div className="rf-kstrip shrink-0">
            {isCoaxial && effectiveMcMode === 'cnc002' && cncTolData && (
              <div className="rf-kc">
                <span>±0.02mm 裸腔直通</span>
                <b style={{ color: 'var(--ac)' }}>{cncTolData.as_machined_yield_pct.toFixed(1)}</b>
                <small>%</small>
              </div>
            )}
            {monteCarlo && (
              <div className="rf-kc">
                <span>统计良率 ({monteCarlo.passed_count}/{monteCarlo.num_samples})</span>
                <b style={{ color: monteCarlo.yield_pct >= 90 ? 'var(--ok)' : 'var(--wa)' }}>
                  {monteCarlo.yield_pct.toFixed(1)}
                </b>
                <small>%</small>
              </div>
            )}
            {isCoaxial && effectiveMcMode === 'cnc002' && cncTolData && (
              <div className="rf-kc">
                <span>3σ 最大频偏</span>
                <b style={{ color: 'var(--wa)' }}>±{cncTolData.worst_3sigma_df_mhz.toFixed(1)}</b>
                <small>MHz</small>
              </div>
            )}
            {isCoaxial && effectiveMcMode === 'cnc002' && cncTolData && cncTolData.per_cavity_margin.length > 0 ? (
              <div className="rf-kc">
                <span>最大螺钉补偿</span>
                <b style={{ color: cncTolData.tunable_margin_ok ? 'var(--ok)' : 'var(--er)' }}>
                  ±{(() => {
                    const turns = cncTolData.per_cavity_margin
                      .map((c) => c.req_turns)
                      .filter((v) => Number.isFinite(v))
                    return (turns.length > 0 ? Math.max(...turns) : 0).toFixed(2)
                  })()} 圈
                </b>
              </div>
            ) : (
              monteCarlo && (
                <div className="rf-kc">
                  <span>分析记录</span>
                  <b className="text-[11px]" style={{ color: 'var(--ac)' }}>
                    {monteCarlo.task_id}
                  </b>
                </div>
              )
            )}
          </div>
        )}

        {subMode === 'power' && !isMatrixlessLpf && (() => {
          const isVacuum = gasPressureKpa <= 0
          const pressureLabel = isVacuum ? '高真空 10⁻⁵ Torr' : `${gasPressureKpa}kPa`
          const hasPaschen =
            powerHandling && typeof powerHandling.estimated_air_breakdown_power_w === 'number'
          const paschenW = hasPaschen ? powerHandling.estimated_air_breakdown_power_w! : null
          const mpW =
            powerHandling &&
            powerHandling.multipactor_susceptible &&
            typeof powerHandling.estimated_multipactor_power_w === 'number' &&
            powerHandling.estimated_multipactor_power_w > 0
              ? powerHandling.estimated_multipactor_power_w
              : null
          const governingLimitW =
            isVacuum && mpW !== null
              ? paschenW !== null
                ? Math.min(paschenW, mpW)
                : mpW
              : paschenW
          // Authoritative safe CW applies 2x E-field (4x power, 6 dB) derating over governing limit
          const safeCwWatts =
            governingLimitW !== null ? Math.max(1, Math.round(governingLimitW * 0.25)) : liveBreakdownPower.cwWatts
          const pulseKw =
            governingLimitW !== null ? Math.max(0.01, (governingLimitW * 1.9) / 1000) : liveBreakdownPower.pulseKw
          const isMultipactorGoverning = Boolean(
            isVacuum && mpW !== null && (paschenW === null || mpW <= paschenW),
          )
          const isPaschenGoverning = Boolean(hasPaschen && paschenW !== null && !isMultipactorGoverning)
          const governingLabel = isMultipactorGoverning
            ? 'Multipactor 主导'
            : isPaschenGoverning
              ? isVacuum
                ? '场致击穿主导'
                : 'Paschen 主导'
              : '估算'
          const safeCwLabel =
            safeCwWatts >= 1000 ? `${(safeCwWatts / 1000).toFixed(2)} kW` : `${safeCwWatts} W`
          return (
          <div className="rf-kstrip shrink-0">
            <div
              className="rf-kc"
              style={{
                borderColor: safeCwWatts < 150 ? 'var(--er-l)' : 'var(--ok-l)',
                background: safeCwWatts < 150 ? 'var(--er-s)' : 'var(--s2)',
              }}
            >
              <div className="flex items-center justify-between gap-1">
                <span>安全连续波功率 (CW)</span>
                <span className={`rf-tag ${isMultipactorGoverning || !hasPaschen ? 'am' : 'ok'}`}>
                  {governingLabel}
                </span>
              </div>
              <b style={{ color: safeCwWatts < 150 ? 'var(--er)' : 'var(--ok)' }}>
                {safeCwLabel}
              </b>
              <small>
                {hasPaschen
                  ? `建议工作点 ≤ ${safeCwLabel} · 6 dB 裕度 @ ${pressureLabel}`
                  : `快速估算 @ ${pressureLabel}`}
                {topDielClearanceMeta
                  ? ` · 陶瓷加载残余气隙 ${topDielClearanceMeta.residualAirGapMm.toFixed(2)} mm`
                  : ''}
              </small>
            </div>
            {hasPaschen && paschenW !== null && (
              <div
                className="rf-kc"
                style={isPaschenGoverning ? { borderColor: 'var(--ac-l)' } : undefined}
              >
                <div className="flex items-center justify-between gap-1">
                  <span>{isVacuum ? '真空场致击穿上限' : '大气击穿极限 (Paschen)'}</span>
                  {isPaschenGoverning && <span className="rf-tag cy">主导限制</span>}
                </div>
                <b style={{ color: 'var(--ac)' }}>
                  {paschenW >= 1000
                    ? `${(paschenW / 1000).toFixed(2)} kW`
                    : `${paschenW.toFixed(0)} W`}
                </b>
                <small>
                  gap {(powerHandling.resonator_gap_mm ?? effectivePowerGapMm).toFixed(2)} mm ·{' '}
                  {((powerHandling.peak_efield_v_per_m_at_1w ?? 0) / 1e3).toFixed(1)} kV/m@1W
                </small>
              </div>
            )}
            <div className="rf-kc">
              <span>脉冲峰值击穿阈值</span>
              <b style={{ color: 'var(--ac)' }}>{pulseKw.toFixed(2)}</b>
              <small>kW</small>
            </div>
            <div className="rf-kc">
              <div className="flex items-center justify-between gap-1">
                <span>
                  {isCoaxial
                    ? topDielClearanceMeta
                      ? '陶瓷加载残余气隙'
                      : '同步最小螺钉间隙'
                    : isWaveguide
                      ? '波导窄边高度 b / TE₁₀'
                      : 'PCB 基板厚度 / 参考 Z₀'}
                </span>
                {topDielClearanceMeta && (
                  <span className="rf-tag am rf-mono">
                    陶瓷加载残余气隙 {topDielClearanceMeta.residualAirGapMm.toFixed(2)} mm
                  </span>
                )}
              </div>
              <b style={isCoaxial && liveMinScrewGap < 0.7 ? { color: 'var(--er)' } : undefined}>
                {isCoaxial
                  ? liveMinScrewGap.toFixed(2)
                  : isWaveguide
                    ? `${waveguidePowerDims.bMm.toFixed(2)} mm`
                    : `${cavityConfig.substrateHeightMm} mm / ${effectivePowerZOhm.toFixed(0)} Ω`}
              </b>
              <small>
                {topDielClearanceMeta
                  ? `mm · 已扣陶瓷厚 ${topDielClearanceMeta.thicknessMm.toFixed(2)} mm`
                  : isCoaxial
                    ? `mm · 安全间隙 ≥${cavityConfig.postStyle === 'hollow_post' ? '0.20' : '0.70'} mm`
                    : isWaveguide
                      ? `${waveguidePowerDims.bandLabel} · Z_TE10≈${waveguidePowerDims.zTe10Ohm.toFixed(0)} Ω`
                      : `极限线距 ≥${(cavityConfig.pcbMinGapMm ?? 0.08).toFixed(2)} mm`}
              </small>
            </div>
            <div className="rf-kc">
              <span>高场强瓶颈腔</span>
              <b style={{ color: powerHandling ? 'var(--wa)' : 'var(--t3)' }}>
                {powerHandling
                  ? `${powerHandling.bottleneck_resonator} (${maxStoredEnergy !== null ? `${maxStoredEnergy.toFixed(1)} nJ/W` : `|V|=${powerHandling.max_voltage_norm.toFixed(2)}`})`
                  : '点击计算'}
              </b>
            </div>
            {powerHandling && typeof powerHandling.estimated_multipactor_power_w === 'number' && (
              <div
                className="rf-kc"
                style={isMultipactorGoverning ? { borderColor: 'var(--wa-l)' } : undefined}
              >
                <div className="flex items-center justify-between gap-1">
                  <span>真空微放电 (Multipactor)</span>
                  {isMultipactorGoverning && <span className="rf-tag am">主导限制</span>}
                </div>
                <b style={{ color: powerHandling.multipactor_susceptible ? 'var(--wa)' : 'var(--ok)' }}>
                  {powerHandling.multipactor_susceptible
                    ? `${powerHandling.estimated_multipactor_power_w.toFixed(0)} W ⚠`
                    : '安全区'}
                </b>
                <small>f·d = {(powerHandling.multipactor_fd_ghz_mm ?? 0).toFixed(2)} GHz·mm</small>
              </div>
            )}
          </div>
          )
        })()}

        {subMode === 'thermal' && thermalDrift && !isMatrixlessLpf && (
          <div className="rf-kstrip shrink-0">
            <div className="rf-kc">
              <span>热频偏 Δf</span>
              <b style={{ color: Math.abs(thermalDrift.freq_shift_mhz) > 2 ? 'var(--wa)' : 'var(--ok)' }}>
                {thermalDrift.freq_shift_mhz >= 0 ? '+' : ''}
                {thermalDrift.freq_shift_mhz.toFixed(3)}
              </b>
              <small>MHz</small>
            </div>
            <div className="rf-kc">
              <span>通带 RL</span>
              <b>
                {thermalDrift.nominal_passband_rl_db.toFixed(1)} → {thermalDrift.shifted_passband_rl_db.toFixed(1)}
              </b>
              <small>dB</small>
            </div>
            <div className="rf-kc">
              <span>最差 IL</span>
              <b>
                {typeof thermalDrift.nominal_passband_il_db === 'number' &&
                typeof thermalDrift.shifted_passband_il_db === 'number'
                  ? `${thermalDrift.nominal_passband_il_db.toFixed(2)} → ${thermalDrift.shifted_passband_il_db.toFixed(2)}`
                  : '--'}
              </b>
              <small>dB</small>
            </div>
            <div className="rf-kc">
              <span>Q_u 温漂系数</span>
              <b>
                {typeof thermalDrift.q_scale_factor === 'number'
                  ? `×${thermalDrift.q_scale_factor.toFixed(3)}`
                  : '×1.000'}
              </b>
            </div>
          </div>
        )}

        {/* For PCB / SIW topologies, show the dedicated PCB/SIW Reliability Suite (auto-expanded for matrix-less LPF) */}
        {(subMode !== 'tdr' || isMatrixlessLpf) && isPcbOrSiw && (
          <PcbReliabilitySection defaultExpanded={isMatrixlessLpf} />
        )}

        {/* Full-Height L0 Chart Panel */}
        <div className="rf-panel flex-1 min-h-[220px]">
          <div className="rf-ph">
            <b>{title}</b>
            <div className="flex-1" />
            {(subMode === 'tdr'
              ? timeDomain
              : subMode === 'mc'
                ? monteCarlo
                : subMode === 'power'
                  ? powerHandling
                  : thermalDrift) && <span className="rf-tag em">✓ 已运行</span>}
          </div>
          <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
            {isMatrixlessLpf ? (
              <div className="h-full flex flex-col items-center justify-center gap-2 px-4 text-center" style={{ color: 'var(--t3)' }}>
                <span>当前为无耦合矩阵平面低通 (LPF) 拓扑，带通矩阵{title}曲线已停用。</span>
                <button
                  type="button"
                  onClick={() => setReliabilitySubMode('spurious')}
                  className="rf-btn sm pri"
                >
                  前往宽带寄生分析 (LPF 原生支持)
                </button>
              </div>
            ) : subMode === 'tdr' ? (
              timeDomain ? (
                <EChartBox key={subMode} option={tdrOption} />
              ) : (
                <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
                  {isAnalyzing
                    ? '正在计算时域脉冲响应 (IFFT)...'
                    : '点击左侧「刷新时域 TDR / IFFT」计算 |h21(t)| 与 |h11(t)| 反射响应'}
                </div>
              )
            ) : subMode === 'mc' ? (
              monteCarlo ? (
                <EChartBox key={subMode} option={mcOption} />
              ) : (
                <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
                  在左侧配置公差并点击「运行良率分析」计算 P05/P50/P95 包络与制造良率
                </div>
              )
            ) : subMode === 'power' ? (
              powerHandling ? (
                <EChartBox key={subMode} option={powerOption} />
              ) : (
                <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
                  点击左侧「计算峰值电压 / 储能」识别高功率击穿瓶颈腔体
                </div>
              )
            ) : thermalDrift ? (
              <EChartBox key={subMode} option={thermalOption} />
            ) : (
              <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
                在左侧选择材料与 ΔT 并点击「运行温漂仿真」评估 CTE 热漂移对回波损耗的影响
              </div>
            )}
          </div>
        </div>

        {/* Cached Task History Strip */}
        {recentTasks.length > 0 && (
          <div
            className="shrink-0 min-w-0 max-w-full px-2 py-1 rounded flex items-center gap-2 text-[10px]"
            style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
          >
            <span
              className="inline-flex items-center gap-1 shrink-0 whitespace-nowrap"
              style={{ color: 'var(--t3)' }}
            >
              <History className="w-3 h-3" /> 历史分析记录:
            </span>
            <div className="flex-1 min-w-0 flex items-center gap-1.5 overflow-x-auto">
              {recentTasks.slice(0, 6).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => void restoreTask(t.id)}
                  className="rf-btn sm ghost rf-mono shrink-0 max-w-[150px]"
                  title={`点击恢复该次历史分析结果 (${t.id})`}
                >
                  <span className="truncate">{t.id}</span>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
