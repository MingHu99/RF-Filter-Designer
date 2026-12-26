import { useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { Activity, ArrowRight, Box, Download, FileCode2, Play, RotateCcw, Sliders } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope, postJsonEnvelope } from '../lib/apiClient'
import { downloadBase64Blob, downloadTextBlob } from '../lib/download'
import {
  buildCircularWaveguidePayload,
  buildPlanarOrWaveguideExportPayload,
  buildRectangularWaveguidePayload,
  buildSiwDimensionPayload,
} from '../lib/payloads/planarAndWaveguidePayload'
import { useFilterStore } from '../store/useFilterStore'
import { EChartBox } from './EChartBox'
import { ScrubNumericField } from './NumericInput'
import { METAL_BY_ID } from './em/MaterialDualSwatch'
import { Planar2DBlueprintViewer } from './em/Planar2DBlueprintViewer'
import type { SubstrateCatalogPayload } from './em/emTypes'
import { SplitResizer, useResizablePane } from './ui/SplitResizer'
import { LazyFilter3DViewer, LazyResonatorUnit3DViewer } from './em/Lazy3DViewers'
import type { Filter3DSceneData } from './Filter3DViewer'
import { P2FamiliesExtensionCard } from './dimension/P2FamiliesExtensionCard'
import type {
  ResonatorUnit3DSpec,
  ResonatorUnitKind,
} from './ResonatorUnit3DViewer'

const DIMENSION_FIELD_LABELS: Record<string, { label: string; unit?: string }> = {
  filter_kind: { label: '滤波器物理结构' },
  order: { label: '滤波器阶数 N' },
  center_freq_mhz: { label: '中心频率 f₀', unit: 'MHz' },
  bandwidth_mhz: { label: '通带带宽 BW', unit: 'MHz' },
  cutoff_freq_mhz: { label: '截止频率 f_c', unit: 'MHz' },
  return_loss_db: { label: '目标回波损耗 RL', unit: 'dB' },
  z0_ohm: { label: '系统阻抗 Z₀', unit: 'Ω' },
  z_high_ohm: { label: '高阻感性线 Z_high', unit: 'Ω' },
  z_low_ohm: { label: '低阻容性线 Z_low', unit: 'Ω' },
  substrate_preset: { label: '射频板材型号' },
  process_tier: { label: 'PCB 制程等级' },
  er: { label: '基片介电常数 εr' },
  er_eff: { label: '等效介电常数 ε_eff' },
  tan_d: { label: '介质损耗角正切 tanδ' },
  height_mm: { label: '基片厚度 h', unit: 'mm' },
  copper_thickness_mm: { label: '铜箔厚度', unit: 'mm' },
  roughness_rq_um: { label: '铜箔粗糙度 Rq', unit: 'μm' },
  min_gap_mm: { label: '最小蚀刻缝宽', unit: 'mm' },
  feed_width_mm: { label: '50Ω 馈线宽度 W_feed', unit: 'mm' },
  feed_length_mm: { label: '50Ω 馈线长度 L_feed', unit: 'mm' },
  resonator_width_mm: { label: '谐振器线宽 W_res', unit: 'mm' },
  resonator_lengths_mm: { label: '各级谐振器长度 L_res', unit: 'mm' },
  coupling_gaps_mm: { label: '级间耦合缝宽 g', unit: 'mm' },
  feed_mode: { label: '馈电方式' },
  feed_type: { label: 'SIW 馈电过渡方式' },
  feed_auto_switched: { label: '工艺极限自动保护' },
  feed_switch_reason: { label: '馈电/工艺说明' },
  tap_offset_mm: { label: '抽头偏置距离 t', unit: 'mm' },
  tap_offset_in_mm: { label: '输入抽头偏置 t_in', unit: 'mm' },
  tap_offset_out_mm: { label: '输出抽头偏置 t_out', unit: 'mm' },
  io_coupled_gap_in_mm: { label: '输入端耦间隙 g_in', unit: 'mm' },
  io_coupled_gap_out_mm: { label: '输出端耦间隙 g_out', unit: 'mm' },
  open_loop_side_mm: { label: '开环谐振器边长', unit: 'mm' },
  open_loop_gap_mm: { label: '开环开口缝隙', unit: 'mm' },
  hairpin_arm_gap_mm: { label: '发夹臂内间距', unit: 'mm' },
  hairpin_bend_radius_mm: { label: '发夹折弯半径', unit: 'mm' },
  ground_via_diameter_mm: { label: '接地过孔直径', unit: 'mm' },
  board_length_mm: { label: 'PCB 板长', unit: 'mm' },
  board_width_mm: { label: 'PCB 板宽', unit: 'mm' },
  cross_coupling_count: { label: '交叉耦合对数' },
  equivalent_wall_mode: { label: '等效金属墙模式' },
  outer_diameter_mm: { label: '腔体内径 / 边宽 b', unit: 'mm' },
  inner_diameter_mm: { label: '谐振柱直径 a', unit: 'mm' },
  diameter_ratio_b_a: { label: '内外径比 b/a' },
  z0_tem_ohm: { label: 'TEM 特征阻抗 Z₀', unit: 'Ω' },
  rod_length_mm: { label: '谐振柱长度 L', unit: 'mm' },
  cavity_height_mm: { label: '腔体总高度 H', unit: 'mm' },
  tuning_gap_mm: { label: '顶部调谐间隙 g', unit: 'mm' },
  unloaded_q: { label: '空载品质因数 Qu' },
  surface_resistance_ohm: { label: '表面电阻 Rs', unit: 'Ω' },
  material: { label: '腔体壳体材料' },
  resonator_material: { label: '内部谐振杆材料' },
  external_qe_input: { label: '输入端外部 Qe (S)' },
  external_qe_output: { label: '输出端外部 Qe (L)' },
  couplings: { label: '各级耦合目标 (k / BW)' },
  sections: { label: '微带/阶跃段尺寸列表' },
  irises: { label: '波导膜片开窗清单' },
  mode: { label: '波导模式类型' },
  a_mm: { label: '宽边尺寸 a', unit: 'mm' },
  b_mm: { label: '窄边尺寸 b', unit: 'mm' },
  diameter_mm: { label: '圆波导直径', unit: 'mm' },
  estimated_il_db: { label: '预计插入损耗', unit: 'dB' },
  iris_diameters_mm: { label: '膜片孔径', unit: 'mm' },
  cavity_lengths_mm: { label: '各腔长度', unit: 'mm' },
  iris_thickness_mm: { label: '膜片厚度', unit: 'mm' },
  wall_thickness_mm: { label: '腔壁厚度', unit: 'mm' },
  port_stub_length_mm: { label: '端口延伸长度', unit: 'mm' },
  dual_mode: { label: '正交双模' },
  housing_material: { label: '壳体材料' },
  radius_mm: { label: '圆波导半径 R', unit: 'mm' },
  cutoff_te10_mhz: { label: 'TE₁₀ 截止频率', unit: 'MHz' },
  cutoff_next_mode_mhz: { label: '高次模截止频率', unit: 'MHz' },
  lambda_g_mm: { label: '波导波长 λg', unit: 'mm' },
  unloaded_q_te101: { label: 'TE₁₀₁ 理论 Qu' },
  cutoff_te11_mhz: { label: 'TE₁₁ 截止频率', unit: 'MHz' },
  cutoff_tm01_mhz: { label: 'TM₀₁ 截止频率', unit: 'MHz' },
  cutoff_te21_mhz: { label: 'TE₂₁ 截止频率', unit: 'MHz' },
  cutoff_te01_mhz: { label: 'TE₀₁ 截止频率', unit: 'MHz' },
  lambda_g_te11_mm: { label: 'TE₁₁ 波导波长 λg', unit: 'mm' },
  unloaded_q_te111: { label: 'TE₁₁₁ 理论 Qu' },
  a_eff_mm: { label: 'SIW 等效宽边 a_eff', unit: 'mm' },
  band: { label: '标准波导型号' },
  flange_style: { label: '法兰规格' },
  fc10_ghz: { label: 'TE₁₀ 截止频率', unit: 'GHz' },
  fc20_ghz: { label: 'TE₂₀ 截止频率', unit: 'GHz' },
  estimated_unloaded_q: { label: '估算空载品质因数' },
  iris_corner_radius_mm: { label: '膜片内角半径', unit: 'mm' },
  iris_phases_deg: { label: '膜片相位', unit: '°' },
  iris_model: { label: '膜片模型' },
  total_length_mm: { label: '总长度', unit: 'mm' },
  total_width_mm: { label: '总宽度', unit: 'mm' },
  warnings: { label: '工艺提示' },
  layout: { label: '腔体布局' },
  cavity_shape: { label: '腔体形状' },
  via_diameter_mm: { label: '过孔直径', unit: 'mm' },
  via_pitch_mm: { label: '过孔节距', unit: 'mm' },
  cutoff_dominant_mhz: { label: '主模截止频率', unit: 'MHz' },
  spurious_mode_mhz: { label: '寄生模频率', unit: 'MHz' },
  spurious_ratio: { label: '寄生模频率比' },
  lambda_d_mm: { label: '介质波长', unit: 'mm' },
  a_siw_mm: { label: 'SIW 通孔中心距 a_siw', unit: 'mm' },
  drc_ok: { label: 'SIW 制造 DRC 检查' },
  drc_warnings: { label: 'SIW DRC 告警' },
}

const FLAT_TABLE_EXCLUDED_KEYS = new Set<string>([
  'dfm',
  'substrate',
  'cavities',
  'apertures',
  'feed',
  'shield_enclosure_mm',
  'cross_coupling_pairs',
  'sections',
  'stages',
  'irises',
  'couplings',
  'mesh_3d',
  'lpf_response',
  'export_content',
  'hfss_script',
  'cad_metadata',
  'freq_mhz',
  's11_db',
  's21_db',
  'iris_widths_mm',
  'k_inverters',
])

const DIMENSION_ENUM_LABELS: Record<string, Record<string, string>> = {
  mode: {
    rect: '矩形波导 TE₁₀',
    circular: '圆波导 TE₁₁₁',
    siw: 'SIW 基片集成波导',
  },
  filter_kind: {
    coaxial_cavity: '同轴腔体',
    waveguide_iris: '矩形波导膜片',
    waveguide_circular: '圆波导 TE₁₁₁',
    siw_cavity: 'SIW 基片集成波导',
    microstrip_coupled_line: '微带平行耦合线',
    microstrip_hairpin: '微带发夹线',
    microstrip_open_loop: '微带开环谐振器',
    microstrip_interdigital: '微带交指线',
    microstrip_stub_lc: '微带支节 LC',
    microstrip_stepped_lpf: '阶跃阻抗低通',
    microstrip_radial_stub: '扇形支节低通',
    microstrip_spiral_lc: '半集总 T 形支节低通',
  },
  feed_mode: {
    auto: '自动防细缝',
    tapped: '50Ω 抽头馈电',
    coupled: '端耦臂馈电',
  },
  feed_type: {
    microstrip_taper: '微带渐变过渡',
    gcpw_taper: 'GCPW 渐变过渡',
    coax_probe: '底部同轴探针',
  },
  cavity_shape: {
    rectangular: '矩形腔 (TE₁₀₁)',
    circular: '圆形腔 (TM₀₁₀)',
    hexagonal: '六边形腔',
  },
  layout: {
    inline: '直排单列',
    folded_cq: '折叠 CQ 双排',
    triplet_ct: '级联三元组 CT',
    box_grid: '盒型 2×M 网格',
    cul_de_sac: '交错三排 Cul-de-Sac',
  },
  process_tier: {
    standard_pcb: '常规 PCB',
    rf_precision_pcb: '精密射频 PCB',
    thin_film: '薄膜工艺',
  },
}

function formatDimensionValue(key: string, val: unknown): string {
  if (val === null || val === undefined) return '—'
  const enumMap = DIMENSION_ENUM_LABELS[key]
  if (enumMap && typeof val === 'string' && enumMap[val]) {
    return enumMap[val]
  }
  if (key === 'housing_material' || key === 'material' || key === 'resonator_material') {
    const m = METAL_BY_ID[String(val) as keyof typeof METAL_BY_ID]
    return m ? `${m.name} (${m.short})` : String(val)
  }
  if (key === 'drc_ok') return val ? '✓ 通过' : '⚠ 存在告警'
  if (typeof val === 'boolean') return val ? '是' : '否'
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) return '—'
    if (
      key === 'unloaded_q' ||
      key === 'unloaded_q_te101' ||
      key === 'unloaded_q_te111' ||
      key === 'estimated_unloaded_q'
    ) {
      return Math.round(val).toString()
    }
    if (key === 'surface_resistance_ohm') return `${(val * 1e3).toFixed(2)} mΩ`
    return Number(val.toFixed(4)).toString()
  }
  if (Array.isArray(val)) {
    if (val.length === 0) return '—'
    if (key === 'couplings') {
      return val
        .map((c: Record<string, unknown>) => {
          const pair = String(c.pair ?? '')
          const k = typeof c.k === 'number' ? c.k.toFixed(4) : ''
          const bw = typeof c.bandwidth_mhz === 'number' ? `${c.bandwidth_mhz.toFixed(1)} MHz` : ''
          return `${pair}: k=${k} (${bw})`
        })
        .join('  ·  ')
    }
    return val
      .map((x) => (typeof x === 'number' ? Number(x.toFixed(3)) : String(x)))
      .join(' · ')
  }
  if (typeof val === 'object') return '—'
  return String(val)
}

type DimMode = 'microstrip' | 'lpf' | 'waveguide'

interface SingleUnitSimData {
  kind: ResonatorUnitKind
  mode_label: string
  f_res_mhz: number
  f_spurious_mhz: number
  spurious_ratio: number
  unloaded_q: number
  loaded_q: number
  bw_3db_mhz: number
  insertion_loss_db: number
  tuning_sensitivity_mhz_per_mm: number | null
  effective_gap_mm: number | null
  freq_mhz: number[]
  s11_db: number[]
  s21_db: number[]
}

const C0_MM_MHZ = 299_792.458

export function DimensionPanel({ isActiveVisible = true }: { isActiveVisible?: boolean }) {
  const {
    activeMatrix,
    spec,
    isSynthesizing,
    synthesisStale,
    cavityConfig,
    dimensionFormat,
    planarAsmConverged,
    setSpec,
    synthesize,
    setCavityConfig,
    setActiveTab,
    setActiveStage,
    clearStageStale,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      activeMatrix: s.activeMatrix,
      spec: s.spec,
      isSynthesizing: s.isSynthesizing,
      synthesisStale: Boolean(s.staleStages.synth),
      cavityConfig: s.cavityConfig,
      dimensionFormat: s.dimensionFormat,
      planarAsmConverged: s.planarAsmConverged,
      setSpec: s.setSpec,
      synthesize: s.synthesize,
      setCavityConfig: s.setCavityConfig,
      setActiveTab: s.setActiveTab,
      setActiveStage: s.setActiveStage,
      clearStageStale: s.clearStageStale,
      notify: s.notify,
    })),
  )
  const [dimInspW, adjustDimInspW, resetDimInspW] = useResizablePane('stage2_insp', 276, 228, 460)
  // Derive mode strictly from canonical filterKind so imported projects or 3D-Cavity toggles never show stale microstrip UI for waveguide
  const mode: DimMode =
    cavityConfig.filterKind === 'waveguide_iris' || cavityConfig.filterKind === 'siw_cavity'
      ? 'waveguide'
      : cavityConfig.filterKind === 'microstrip_stepped_lpf' ||
          cavityConfig.filterKind === 'microstrip_radial_stub' ||
          cavityConfig.filterKind === 'microstrip_spiral_lc'
        ? 'lpf'
        : cavityConfig.filterKind.startsWith('microstrip_')
          ? 'microstrip'
          : dimensionFormat
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [result, setResult] = useState<Record<string, unknown> | null>(null)
  const [resultSig, setResultSig] = useState<string | null>(null)

  useEffect(() => {
    dimAbortRef.current?.abort()
    setResult(null)
    setResultSig(null)
    setErr(null)
    setLengthDeltaMm(0)
  }, [mode, cavityConfig.filterKind, cavityConfig.waveguideMode])

  const material = cavityConfig.material
  const er = cavityConfig.substrateEr > 1 ? cavityConfig.substrateEr : 3.66
  const heightMm = cavityConfig.substrateHeightMm > 0.05 ? cavityConfig.substrateHeightMm : 0.508
  const [substrateCatalog, setSubstrateCatalog] = useState<SubstrateCatalogPayload | null>(null)
  const wgMode = cavityConfig.filterKind === 'siw_cavity' ? 'siw' : cavityConfig.waveguideMode ?? 'rect'
  const circDualMode = cavityConfig.circularDualMode === true

  // Single source of truth for LPF cutoff: synced with Stage ① spec
  const lpfCutoffMhz =
    spec.filter_type === 'lowpass'
      ? Math.max(10, spec.bandwidth_mhz || 2000)
      : Math.max(10, spec.center_freq_mhz || 2000)
  const handleLpfCutoffChange = (v: number) => {
    if (spec.filter_type === 'lowpass') {
      handleSpecEdit({ bandwidth_mhz: v })
    } else {
      handleSpecEdit({ center_freq_mhz: v })
    }
  }
  const specDirty = mode !== 'lpf' && synthesisStale
  const matrixReady = mode === 'lpf' || (!specDirty && !isSynthesizing && activeMatrix?.length === spec.order + 2)
  const [customThicknessMode, setCustomThicknessMode] = useState(false)
  const [view3dMode, setView3dMode] = useState<'assembly' | 'blueprint' | 'unit'>('assembly')
  const [assemblyScene, setAssemblyScene] = useState<Filter3DSceneData | null>(null)
  const [assemblyBusy, setAssemblyBusy] = useState(false)
  const [assemblyErr, setAssemblyErr] = useState<string | null>(null)
  const [quickExportBusy, setQuickExportBusy] = useState<string | null>(null)
  const quickExportAbortRef = useRef<AbortController | null>(null)
  useEffect(() => {
    return () => {
      quickExportAbortRef.current?.abort()
      quickExportAbortRef.current = null
    }
  }, [])
  useEffect(() => {
    quickExportAbortRef.current?.abort()
    quickExportAbortRef.current = null
    setQuickExportBusy(null)
  }, [mode, wgMode, cavityConfig.filterKind])

  const microstripKind =
    cavityConfig.filterKind === 'microstrip_coupled_line' ||
    cavityConfig.filterKind === 'microstrip_hairpin' ||
    cavityConfig.filterKind === 'microstrip_open_loop' ||
    cavityConfig.filterKind === 'microstrip_interdigital' ||
    cavityConfig.filterKind === 'microstrip_stub_lc'
      ? cavityConfig.filterKind
      : 'microstrip_coupled_line'
  const lpfKind =
    cavityConfig.filterKind === 'microstrip_stepped_lpf' ||
    cavityConfig.filterKind === 'microstrip_radial_stub' ||
    cavityConfig.filterKind === 'microstrip_spiral_lc'
      ? cavityConfig.filterKind
      : 'microstrip_stepped_lpf'
  const planarKind = mode === 'lpf' ? lpfKind : mode === 'waveguide' ? 'siw_cavity' : microstripKind
  const planarGeometry = useMemo(() => {
    if (!matrixReady || (mode === 'waveguide' && wgMode !== 'siw')) return null
    return buildPlanarOrWaveguideExportPayload({
      cavityConfig,
      spec,
      refMatrix: activeMatrix,
      filterKindOverride: planarKind,
      substrateErOverride: er,
      substrateHeightOverride: heightMm,
      planarAsmConverged,
    }).payload
  }, [matrixReady, mode, wgMode, cavityConfig, spec, activeMatrix, planarKind, er, heightMm, planarAsmConverged])
  const supportsFullAssembly =
    mode === 'microstrip' ||
    mode === 'lpf' ||
    (mode === 'waveguide' && (wgMode === 'siw' || wgMode === 'rect' || wgMode === 'circular'))
  const supportsPlanarBlueprint =
    mode === 'microstrip' || mode === 'lpf' || (mode === 'waveguide' && wgMode === 'siw')
  const effectiveView3dMode = !supportsFullAssembly
    ? 'unit'
    : view3dMode === 'blueprint' && !supportsPlanarBlueprint
      ? 'assembly'
      : view3dMode

  useEffect(() => {
    const controller = new AbortController()
    void getJsonEnvelope<SubstrateCatalogPayload>('/api/v1/substrates', {
      signal: controller.signal,
      timeoutMs: 15_000,
    })
      .then(({ data }) => {
        if (!controller.signal.aborted && data) {
          setSubstrateCatalog(data)
        }
      })
      .catch(() => {})
    return () => {
      controller.abort()
    }
  }, [])

  const activeSubstratePreset = substrateCatalog?.substrates.find(
    (item) => item.id === cavityConfig.substratePreset,
  )

  const handleSubstratePresetChange = (presetId: string) => {
    const p = substrateCatalog?.substrates.find((item) => item.id === presetId)
    if (p) {
      const rProf = substrateCatalog?.roughness_profiles.find((r) => r.id === p.default_roughness_id)
      setCustomThicknessMode(false)
      setCavityConfig({
        substratePreset: p.id,
        substrateEr: p.er,
        substrateTanD: p.tan_d,
        substrateHeightMm: p.default_thickness_mm,
        copperThicknessMm: Number((p.default_copper_oz * 0.035).toFixed(4)),
        roughnessId: p.default_roughness_id,
        roughnessRqUm: rProf?.rq_um ?? cavityConfig.roughnessRqUm,
      })
    } else {
      setCavityConfig({ substratePreset: presetId })
    }
  }

  // Live single-unit 3D & resonance micro-tuning controls
  const [lengthDeltaMm, setLengthDeltaMm] = useState(0.0)
  const [unitSim, setUnitSim] = useState<SingleUnitSimData | null>(null)
  const [unitSimBusy, setUnitSimBusy] = useState(false)
  const [unitSimErr, setUnitSimErr] = useState<string | null>(null)
  const [showRawJson, setShowRawJson] = useState(false)

  const handleSpecEdit = (patch: Partial<typeof spec>) => {
    setSpec(patch)
  }

  const applySpecAndSynth = async (): Promise<number[][] | null> => {
    const ok = await synthesize()
    return ok ? useFilterStore.getState().activeMatrix : null
  }

  const dimAbortRef = useRef<AbortController | null>(null)
  const dimEpochRef = useRef(0)

  useEffect(() => {
    return () => {
      dimAbortRef.current?.abort()
    }
  }, [])

  const dimensionSignature = (matrix: number[][] | null) =>
    JSON.stringify([mode, spec, cavityConfig, mode === 'lpf' ? null : matrix])
  const currentSpecSig = dimensionSignature(activeMatrix)
  const resultIsStale = Boolean(result && (resultSig !== currentSpecSig || specDirty))

  const runDimension = async () => {
    dimAbortRef.current?.abort()
    const controller = new AbortController()
    dimAbortRef.current = controller
    const reqEpoch = ++dimEpochRef.current
    setLoading(true)
    setErr(null)
    try {
      const mat = matrixReady ? activeMatrix : await applySpecAndSynth()
      if (controller.signal.aborted || reqEpoch !== dimEpochRef.current) return
      if (mode !== 'lpf' && (!mat || mat.length !== spec.order + 2)) {
        throw new Error('当前指标综合失败，请检查指标后重新计算。')
      }
      const curSpec = spec
      const nextSig = dimensionSignature(mat)
      let url = '/api/v1/dimension/microstrip'
      let body: Record<string, unknown> = {}

      if (mode === 'microstrip') {
        if (!mat) throw new Error('请先综合生成耦合矩阵')
        if (microstripKind === 'microstrip_coupled_line') {
          url = '/api/v1/dimension/microstrip'
          body = {
            matrix: mat,
            center_freq_mhz: curSpec.center_freq_mhz,
            bandwidth_mhz: curSpec.bandwidth_mhz,
            er,
            height_mm: heightMm,
            feed_mode: cavityConfig.microstripFeedMode,
            min_gap_mm: cavityConfig.pcbMinGapMm,
          }
        } else {
          url = '/api/v1/dimension/planar'
          body = {
            matrix: mat,
            filter_kind: microstripKind,
            center_freq_mhz: curSpec.center_freq_mhz,
            bandwidth_mhz: curSpec.bandwidth_mhz,
            substrate_preset: cavityConfig.substratePreset,
            er,
            height_mm: heightMm,
            z0_ohm: cavityConfig.z0Ohm,
            process_tier: cavityConfig.pcbProcessTier,
            feed_mode: cavityConfig.microstripFeedMode,
            min_gap_mm: cavityConfig.pcbMinGapMm,
            stub_ind_z_ohm: cavityConfig.stubIndZOhm,
            stub_cap_z_ohm: cavityConfig.stubCapZOhm,
          }
        }
      } else if (mode === 'lpf') {
        if (lpfKind === 'microstrip_stepped_lpf') {
          url = '/api/v1/dimension/lpf'
          body = {
            order: Math.max(2, Math.min(16, curSpec.order)),
            cutoff_freq_mhz: Math.max(10, lpfCutoffMhz),
            return_loss_db: curSpec.return_loss_db,
            er,
            height_mm: heightMm,
            z_high_ohm: cavityConfig.lpfZHighOhm,
            z_low_ohm: cavityConfig.lpfZLowOhm,
            min_gap_mm: cavityConfig.pcbMinGapMm,
          }
        } else {
          url = '/api/v1/dimension/planar'
          body = {
            matrix: null,
            order: Math.max(2, Math.min(16, curSpec.order)),
            filter_kind: lpfKind,
            center_freq_mhz: Math.max(10, lpfCutoffMhz),
            bandwidth_mhz: Math.max(10, lpfCutoffMhz * 0.2),
            return_loss_db: curSpec.return_loss_db,
            substrate_preset: cavityConfig.substratePreset,
            er,
            tan_d: cavityConfig.substrateTanD,
            height_mm: heightMm,
            copper_thickness_mm: cavityConfig.copperThicknessMm,
            roughness_rq_um: cavityConfig.roughnessRqUm,
            z0_ohm: cavityConfig.z0Ohm,
            shield_enabled: cavityConfig.shieldEnabled,
            shield_air_height_mm: cavityConfig.shieldAirHeightMm,
            process_tier: cavityConfig.pcbProcessTier,
            min_gap_mm: cavityConfig.pcbMinGapMm,
            lpf_z_high_ohm: cavityConfig.lpfZHighOhm,
            lpf_z_low_ohm: cavityConfig.lpfZLowOhm,
            radial_angle_deg: cavityConfig.radialAngleDeg,
            radial_butterfly: cavityConfig.radialButterfly,
            spiral_shape: cavityConfig.spiralShape,
            ...(cavityConfig.planarRejectionGoals?.length
              ? {
                  rejection_goals: cavityConfig.planarRejectionGoals.map((g) => ({
                    freq_mhz: g.freqMhz,
                    freq_end_mhz: g.freqEndMhz && g.freqEndMhz > g.freqMhz ? g.freqEndMhz : null,
                    min_rejection_db: g.minRejectionDb,
                  })),
                }
              : {}),
          }
        }
      } else if (wgMode === 'siw') {
        if (!mat) throw new Error('请先综合生成耦合矩阵')
        url = '/api/v1/dimension/siw'
        body = buildSiwDimensionPayload(curSpec, mat, cavityConfig)
      } else if (wgMode === 'circular') {
        url = '/api/v1/dimension/waveguide'
        body = buildCircularWaveguidePayload(curSpec, mat, cavityConfig)
      } else {
        url = '/api/v1/dimension/waveguide-iris'
        body = buildRectangularWaveguidePayload(curSpec, mat, cavityConfig)
      }

      const { data } = await postJsonEnvelope<Record<string, unknown>>(url, body, {
        signal: controller.signal,
        timeoutMs: 45_000,
        fallbackError: '尺寸计算失败',
      })
      if (controller.signal.aborted || reqEpoch !== dimEpochRef.current) return
      if (Array.isArray(data.iris_widths_mm)) {
        const lengths = data.cavity_lengths_mm as number[]
        const inverters = data.k_inverters as number[]
        data.irises = data.iris_widths_mm.map((width, index) => ({
          index: index + 1,
          aperture_width_mm: width,
          cavity_length_mm: lengths[index] ?? null,
          k_over_z0: inverters[index],
        }))
      }
      setResult(data)
      setResultSig(nextSig)
      setLengthDeltaMm(0)
      clearStageStale('em')
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return
      if (reqEpoch !== dimEpochRef.current) return
      setErr(e instanceof Error ? e.message : '尺寸计算失败')
    } finally {
      if (reqEpoch === dimEpochRef.current) {
        setLoading(false)
      }
    }
  }

  // Derive live parametric 3D unit geometry + backend /api/v1/dimension/unit-sim payload
  const currentResult = resultIsStale ? null : result
  const { unitBaseSpec, unitSimPayload } = useMemo(() => {
    const result = currentResult
    const f0 = Math.max(spec.center_freq_mhz || 2400, 50)

    if (mode === 'microstrip') {
      const resLengths =
        result && Array.isArray(result.resonator_lengths_mm)
          ? (result.resonator_lengths_mm as number[]).filter(
              (v) => typeof v === 'number' && Number.isFinite(v) && v > 0,
            )
          : []
      const coupGaps =
        result && Array.isArray(result.coupling_gaps_mm)
          ? (result.coupling_gaps_mm as number[]).filter(
              (v) => typeof v === 'number' && Number.isFinite(v) && v > 0,
            )
          : []
      const resWidth =
        result &&
        typeof result.resonator_width_mm === 'number' &&
        Number.isFinite(result.resonator_width_mm) &&
        result.resonator_width_mm > 0
          ? result.resonator_width_mm
          : undefined
      const secs =
        result && Array.isArray(result.sections)
          ? (result.sections as Array<Record<string, number>>)
          : []
      const midSec = secs[Math.floor(secs.length / 2)]
      const midResLen =
        resLengths.length > 0 ? resLengths[Math.floor(resLengths.length / 2)] : undefined
      const midGap =
        coupGaps.length > 0 ? coupGaps[Math.floor(coupGaps.length / 2)] : undefined
      const erEffApprox = 0.5 * (er + 1) + 0.5 * (er - 1) * 0.82
      const isQuarterWaveTopology =
        microstripKind === 'microstrip_coupled_line' ||
        microstripKind === 'microstrip_interdigital'
      const baseHalfWave =
        midResLen !== undefined
          ? Math.max(0.35, isQuarterWaveTopology ? midResLen * 2.0 : midResLen)
          : midSec
            ? Math.max(0.35, midSec.length_mm * 2.0)
            : Math.max(0.35, C0_MM_MHZ / (2 * f0 * Math.sqrt(erEffApprox)))
      const wMm =
        resWidth ??
        (midSec ? midSec.width_mm : Math.max(0.08, heightMm * (er > 6 ? 0.92 : 1.85)))
      const gMm =
        midGap ?? (midSec ? midSec.gap_mm : Math.max(0.05, heightMm * 0.28))
      const feedW =
        result && typeof result.feed_width_mm === 'number' ? result.feed_width_mm : wMm * 1.05
      const tunedLen = Math.max(0.35, baseHalfWave + lengthDeltaMm)

      return {
        maxScrewDepth: 2.0,
        unitBaseSpec: {
          kind: 'microstrip' as ResonatorUnitKind,
          material: 'copper',
          width_mm: wMm,
          gap_mm: gMm,
          length_mm: tunedLen,
          height_mm: heightMm,
          er,
          feed_width_mm: feedW,
        },
        unitSimPayload: {
          kind: 'microstrip',
          material: 'copper',
          er,
          width_mm: wMm,
          length_mm: tunedLen,
          height_mm: heightMm,
        },
      }
    }

    if (mode === 'lpf') {
      const fc = Math.max(10, lpfCutoffMhz)
      const secs =
        result && Array.isArray(result.sections)
          ? (result.sections as Array<Record<string, unknown>>)
          : result && Array.isArray(result.stages)
            ? (result.stages as Array<Record<string, unknown>>)
            : []
      const hiSec = secs.find((s) => s.role === 'inductor' || s.role === 'loop_inductor')
      const loSec = secs.find(
        (s) => s.role === 'capacitor' || s.role === 'radial_capacitor' || s.role === 't_stub_capacitor',
      )
      const wHi = Number(hiSec?.width_mm ?? 0.45)
      const lHi = Math.max(1.0, Number(hiSec?.length_mm ?? 7.5) + lengthDeltaMm)
      const wLo = Number(loSec?.w_patch_mm ?? loSec?.width_mm ?? 9.2)
      const lLo = Math.max(1.0, Number(loSec?.l_patch_mm ?? loSec?.r_outer_mm ?? loSec?.length_mm ?? 6.2))

      return {
        maxScrewDepth: 2.0,
        unitBaseSpec: {
          kind: 'lpf' as ResonatorUnitKind,
          material: 'copper',
          er,
          height_mm: heightMm,
          w_high_mm: wHi,
          l_high_mm: lHi,
          w_low_mm: wLo,
          l_low_mm: lLo,
        },
        unitSimPayload: {
          kind: 'lpf',
          material: 'copper',
          er,
          height_mm: heightMm,
          cutoff_freq_mhz: fc,
          w_high_mm: wHi,
          l_high_mm: lHi,
          w_low_mm: wLo,
          l_low_mm: lLo,
        },
      }
    }

    // Waveguide / SIW
    const fWg = Math.max(spec.center_freq_mhz || 10000, 100)
    if (wgMode === 'rect') {
      const autoA = fWg >= 7000 && fWg <= 12500 ? 22.86 : C0_MM_MHZ / (2 * fWg * 0.66)
      const aMm = result && typeof result.a_mm === 'number' ? result.a_mm : autoA
      const bMm = result && typeof result.b_mm === 'number' ? result.b_mm : aMm * (10.16 / 22.86)
      const fc10 = C0_MM_MHZ / (2 * aMm)
      const lambdaG =
        result && typeof result.lambda_g_mm === 'number'
          ? result.lambda_g_mm
          : (C0_MM_MHZ / fWg) / Math.sqrt(Math.max(0.08, 1 - (fc10 / Math.max(fWg, fc10 * 1.05)) ** 2))
      const irises =
        result && Array.isArray(result.irises)
          ? (result.irises as Array<{ aperture_width_mm: number; cavity_length_mm: number | null }>)
          : []
      const baseCavL = irises[0]?.cavity_length_mm ?? 0.5 * lambdaG
      const irisW = irises[0]?.aperture_width_mm ?? aMm * 0.44
      const cavL = Math.max(0.3, baseCavL + lengthDeltaMm)

      return {
        maxScrewDepth: 2.0,
        unitBaseSpec: {
          kind: 'waveguide_rect' as ResonatorUnitKind,
          material,
          a_mm: aMm,
          b_mm: bMm,
          cavity_length_mm: cavL,
          iris_width_mm: irisW,
        },
        unitSimPayload: {
          kind: 'waveguide_rect',
          material,
          a_mm: aMm,
          b_mm: bMm,
          cavity_length_mm: cavL,
        },
      }
    }

    if (wgMode === 'circular') {
      const autoR = fWg >= 8000 && fWg <= 12500 ? 11.5 : (C0_MM_MHZ * 1.8412) / (2 * Math.PI * fWg * 0.72)
      const rMm = result && typeof result.radius_mm === 'number' ? result.radius_mm : autoR
      const fc11 = (C0_MM_MHZ * 1.8412) / (2 * Math.PI * rMm)
      const lambdaG =
        result && typeof result.lambda_g_te11_mm === 'number'
          ? result.lambda_g_te11_mm
          : (C0_MM_MHZ / fWg) / Math.sqrt(Math.max(0.08, 1 - (fc11 / Math.max(fWg, fc11 * 1.05)) ** 2))
      const cavLens =
        result && Array.isArray(result.cavity_lengths_mm)
          ? (result.cavity_lengths_mm as number[])
          : []
      const irisDiams =
        result && Array.isArray(result.iris_diameters_mm)
          ? (result.iris_diameters_mm as number[])
          : []
      const baseCavL =
        typeof cavLens[0] === 'number' && Number.isFinite(cavLens[0]) && cavLens[0] > 0
          ? cavLens[0]
          : 0.5 * lambdaG
      const cavL = Math.max(0.35, baseCavL + lengthDeltaMm)
      const dualMode =
        result && typeof result.dual_mode === 'boolean' ? result.dual_mode : circDualMode
      const irisDiam0 =
        typeof irisDiams[0] === 'number' && Number.isFinite(irisDiams[0]) && irisDiams[0] > 0
          ? irisDiams[0]
          : undefined

      return {
        maxScrewDepth: 2.0,
        unitBaseSpec: {
          kind: 'waveguide_circular' as ResonatorUnitKind,
          material,
          radius_mm: rMm,
          cavity_length_mm: cavL,
          dual_mode: dualMode,
          iris_width_mm: irisDiam0,
        },
        unitSimPayload: {
          kind: 'waveguide_circular',
          material,
          radius_mm: rMm,
          cavity_length_mm: cavL,
        },
      }
    }

    // SIW
    const siwEr = Math.max(1.5, er)
    const siwH = Math.max(0.04, heightMm)
    const viaD = typeof result?.via_diameter_mm === 'number' ? result.via_diameter_mm : cavityConfig.siwViaDiameterMm ?? 0.4
    const viaP = typeof result?.via_pitch_mm === 'number' ? result.via_pitch_mm : cavityConfig.siwViaPitchMm ?? Math.max(0.75, viaD + 0.12)
    const firstCavity = Array.isArray(result?.cavities) ? result.cavities[0] : null
    const aEff = C0_MM_MHZ / (2 * fWg * 0.72 * Math.sqrt(siwEr))
    const aSiw =
      typeof firstCavity?.width_siw_mm === 'number'
        ? firstCavity.width_siw_mm
        : aEff + (viaD * viaD) / (0.95 * viaP)
    const lambdaG =
      result && typeof result.lambda_g_mm === 'number'
        ? result.lambda_g_mm
        : (C0_MM_MHZ / (fWg * Math.sqrt(siwEr))) / Math.sqrt(1 - 0.72 * 0.72)
    const cavL = Math.max(0.35, (firstCavity?.length_siw_mm ?? 0.5 * lambdaG) + lengthDeltaMm)

    return {
      maxScrewDepth: 2.0,
      unitBaseSpec: {
        kind: 'waveguide_siw' as ResonatorUnitKind,
        material: 'copper',
        er: siwEr,
        height_mm: siwH,
        a_siw_mm: aSiw,
        cavity_length_mm: cavL,
        via_diameter_mm: viaD,
        via_pitch_mm: viaP,
      },
      unitSimPayload: {
        kind: 'waveguide_siw',
        material: 'copper',
        er: siwEr,
        height_mm: siwH,
        a_siw_mm: aSiw,
        cavity_length_mm: cavL,
        via_diameter_mm: viaD,
        via_pitch_mm: viaP,
      },
    }
  }, [mode, microstripKind, wgMode, circDualMode, currentResult, cavityConfig.siwViaDiameterMm, cavityConfig.siwViaPitchMm, spec.center_freq_mhz, spec.bandwidth_mhz, material, er, heightMm, lpfCutoffMhz, lengthDeltaMm])

  // Auto-resynthesize matrix when order/spec is edited (with per-signature guard against retry storms on failure)
  const lastAutoSynthSigRef = useRef<string | null>(null)
  useEffect(() => {
    if (!isActiveVisible || mode === 'lpf' || isSynthesizing || loading) return
    const matrixMismatch = !activeMatrix || activeMatrix.length !== spec.order + 2
    if (!specDirty && !matrixMismatch) {
      lastAutoSynthSigRef.current = null
      return
    }
    const sig = `${spec.order}|${spec.topology}|${spec.center_freq_mhz}|${spec.bandwidth_mhz}|${spec.return_loss_db}`
    if (lastAutoSynthSigRef.current === sig) return
    const timer = window.setTimeout(() => {
      lastAutoSynthSigRef.current = sig
      void synthesize()
    }, 320)
    return () => window.clearTimeout(timer)
  }, [isActiveVisible, mode, spec.order, spec.topology, spec.center_freq_mhz, spec.bandwidth_mhz, spec.return_loss_db, specDirty, activeMatrix, isSynthesizing, loading, synthesize])

  // Live full N-order 3D assembly preview for Microstrip, Stepped-Z LPF, SIW, and Rectangular Waveguide
  useEffect(() => {
    setAssemblyScene(null)
    setAssemblyErr(null)
    setAssemblyBusy(false)
    if (!isActiveVisible || effectiveView3dMode !== 'assembly' || !matrixReady) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setAssemblyBusy(true)
      setAssemblyErr(null)
      const fetchAssembly = async () => {
        if (mode === 'waveguide' && wgMode === 'rect') {
          const { data } = await postJsonEnvelope<{ mesh_3d?: Filter3DSceneData | null }>(
            '/api/v1/dimension/waveguide-iris',
            {
              ...buildRectangularWaveguidePayload(spec, activeMatrix, cavityConfig),
              include_3d_mesh: true,
            },
            { signal: controller.signal, timeoutMs: 45_000, fallbackError: '波导 3D 装配生成失败' },
          )
          return (data?.mesh_3d ?? null) as Filter3DSceneData | null
        }

        if (mode === 'waveguide' && wgMode === 'circular') {
          const { data } = await postJsonEnvelope<{ mesh_3d?: Filter3DSceneData | null }>(
            '/api/v1/dimension/waveguide',
            {
              ...buildCircularWaveguidePayload(spec, activeMatrix, cavityConfig),
              include_3d_mesh: true,
            },
            { signal: controller.signal, timeoutMs: 45_000, fallbackError: '圆波导 3D 装配生成失败' },
          )
          return (data?.mesh_3d ?? null) as Filter3DSceneData | null
        }

        if (!planarGeometry) return null
        const { data } = await postJsonEnvelope<Filter3DSceneData>(
          '/api/v1/em/geometry/preview',
          { ...planarGeometry, mesh_encoding: 'f32_b64' },
          { signal: controller.signal, timeoutMs: 45_000, fallbackError: '整机 3D 生成失败' },
        )
        return data
      }

      void fetchAssembly()
        .then((scene) => {
          if (!controller.signal.aborted) {
            setAssemblyScene(scene)
            setAssemblyErr(null)
          }
        })
        .catch((e) => {
          if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
          setAssemblyErr(e instanceof Error ? e.message : '整机 3D 生成失败')
        })
        .finally(() => {
          if (!controller.signal.aborted) setAssemblyBusy(false)
        })
    }, 180)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [
    isActiveVisible,
    effectiveView3dMode,
    matrixReady,
    planarGeometry,
    mode,
    wgMode,
    activeMatrix,
    spec,
    cavityConfig,
  ])

  // Debounced live single-resonator eigenmode & S21/S11 simulation
  useEffect(() => {
    setUnitSim(null)
    setUnitSimBusy(false)
    setUnitSimErr(null)
    if (!isActiveVisible) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setUnitSimBusy(true)
      setUnitSimErr(null)
      void postJsonEnvelope<SingleUnitSimData>('/api/v1/dimension/unit-sim', unitSimPayload, {
        signal: controller.signal,
        timeoutMs: 30_000,
        fallbackError: '单元仿真失败',
      })
        .then(({ data }) => {
          if (!controller.signal.aborted && data) {
            setUnitSim(data)
          }
        })
        .catch((e: unknown) => {
          if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
          setUnitSimErr(e instanceof Error ? e.message : '单元仿真失败')
        })
        .finally(() => {
          if (!controller.signal.aborted) setUnitSimBusy(false)
        })
    }, 70)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [isActiveVisible, unitSimPayload])

  const unit3DSpec = useMemo<ResonatorUnit3DSpec>(
    () => ({
      ...unitBaseSpec,
      f_res_mhz: unitSim?.f_res_mhz,
      unloaded_q: unitSim?.unloaded_q,
      mode_label: unitSim?.mode_label,
    }),
    [unitBaseSpec, unitSim],
  )

  const unitSimChartOption = useMemo<EChartsOption>(() => {
    if (!unitSim) return {}
    const zip = (y: number[]) => unitSim.freq_mhz.map((f, i) => [Number(f.toFixed(3)), Number(y[i].toFixed(3))])
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'cross', lineStyle: { color: '#475569' } },
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 2, textStyle: { color: '#94a3b8', fontSize: 10 } },
      grid: { left: 46, right: 16, top: 28, bottom: 28 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        nameTextStyle: { color: '#64748b', fontSize: 10 },
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -50,
        max: 2,
        nameTextStyle: { color: '#64748b', fontSize: 10 },
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        {
          name: 'Unit S11 (dB)',
          type: 'line',
          showSymbol: false,
          data: zip(unitSim.s11_db),
          lineStyle: { color: '#22d3ee', width: 1.8 },
        },
        {
          name: 'Unit S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: zip(unitSim.s21_db),
          lineStyle: { color: '#fb923c', width: 2.1 },
          markLine: {
            silent: true,
            symbol: 'none',
            lineStyle: { color: 'rgba(52, 211, 153, 0.55)', type: 'dashed', width: 1.2 },
            label: {
              color: '#6ee7b7',
              fontSize: 10,
              fontFamily: 'monospace',
              position: 'insideEndTop',
              formatter: () => `f_res ${unitSim.f_res_mhz.toFixed(1)}`,
            },
            data: [{ xAxis: Number(unitSim.f_res_mhz.toFixed(3)) }],
          },
        },
      ],
    }
  }, [unitSim])

  const lpfChartOption = useMemo<EChartsOption | null>(() => {
    const result = currentResult
    if (mode !== 'lpf' || !result) return null
    const lpfObj =
      Array.isArray(result.freq_mhz)
        ? result
        : result.lpf_response && typeof result.lpf_response === 'object'
          ? (result.lpf_response as Record<string, unknown>)
          : null
    if (!lpfObj || !Array.isArray(lpfObj.freq_mhz) || lpfObj.freq_mhz.length < 2) return null
    const f = lpfObj.freq_mhz as number[]
    const s11 = Array.isArray(lpfObj.s11_db) ? (lpfObj.s11_db as number[]) : []
    const s21 = Array.isArray(lpfObj.s21_db) ? (lpfObj.s21_db as number[]) : []
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', backgroundColor: '#0f172a', borderColor: '#334155', textStyle: { color: '#e2e8f0', fontSize: 11 } },
      legend: { top: 2, textStyle: { color: '#94a3b8', fontSize: 10 } },
      grid: { left: 46, right: 16, top: 28, bottom: 26 },
      xAxis: { type: 'value', scale: true, min: 'dataMin', max: 'dataMax', name: 'MHz', axisLabel: { color: '#94a3b8', fontSize: 10 }, splitLine: { lineStyle: { color: '#1e293b' } } },
      yAxis: { type: 'value', name: 'dB', min: -60, max: 2, axisLabel: { color: '#94a3b8', fontSize: 10 }, splitLine: { lineStyle: { color: '#1e293b' } } },
      series: [
        { name: 'ABCD S11', type: 'line', showSymbol: false, data: f.map((x, i) => [x, s11[i]]), lineStyle: { color: '#22d3ee', width: 1.8 } },
        { name: 'ABCD S21', type: 'line', showSymbol: false, data: f.map((x, i) => [x, s21[i]]), lineStyle: { color: '#fb923c', width: 2 } },
      ],
    }
  }, [mode, currentResult])

  return (
    <div className="w-full h-full flex flex-col lg:flex-row min-h-0 overflow-hidden text-xs">
      {/* Left 276px V5.1 Instrument Inspector (.rf-insp) */}
      <aside
        className="rf-insp rf-insp-lg shrink-0 overflow-y-auto p-2.5 space-y-2.5 border-r-0"
        style={{ '--pane-w': `${dimInspW}px` } as React.CSSProperties}
      >
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[10.5px] font-semibold uppercase tracking-wide" style={{ color: 'var(--t3)' }}>
              电气目标与阶数
            </span>
            {specDirty && (
              <span className="rf-tag am text-[9.5px]">待综合</span>
            )}
          </div>
          <ScrubNumericField
            label="滤波器阶数 N"
            min={2}
            max={16}
            step={1}
            integer
            value={spec.order}
            onChange={(v) => handleSpecEdit({ order: Math.round(v) })}
            inputWidthClass="w-[72px]"
            className="rf-inp"
          />
          {mode === 'lpf' ? (
            <ScrubNumericField
              label="截止频率 f_c"
              unit="MHz"
              min={10}
              max={100000}
              step={50}
              precision={1}
              value={lpfCutoffMhz}
              onChange={handleLpfCutoffChange}
              inputWidthClass="w-[76px]"
              className="rf-inp"
            />
          ) : (
            <>
              <ScrubNumericField
                label="中心频率 f₀"
                unit="MHz"
                min={50}
                max={300000}
                step={100}
                precision={1}
                value={spec.center_freq_mhz}
                onChange={(v) => handleSpecEdit({ center_freq_mhz: v })}
                inputWidthClass="w-[76px]"
                className="rf-inp"
              />
              <ScrubNumericField
                label="通带带宽 BW"
                unit="MHz"
                min={1}
                max={100000}
                step={10}
                precision={1}
                value={spec.bandwidth_mhz}
                onChange={(v) => handleSpecEdit({ bandwidth_mhz: v })}
                inputWidthClass="w-[76px]"
                className="rf-inp"
              />
            </>
          )}
          <ScrubNumericField
            label="回波损耗 RL"
            unit="dB"
            min={8}
            max={40}
            step={1}
            precision={1}
            value={spec.return_loss_db}
            onChange={(v) => handleSpecEdit({ return_loss_db: v })}
            inputWidthClass="w-[72px]"
            className="rf-inp"
          />
          {specDirty && (
            <button
              type="button"
              disabled={isSynthesizing}
              onClick={() => void applySpecAndSynth()}
              className="rf-btn sm acc justify-center w-full"
            >
              {isSynthesizing ? '综合矩阵中...' : '应用指标并更新耦合矩阵'}
            </button>
          )}
        </div>

        <div className="border-t pt-2.5 space-y-2" style={{ borderColor: 'var(--ln)' }}>
          <div className="text-[10.5px] font-semibold uppercase tracking-wide" style={{ color: 'var(--t3)' }}>
            关键物理参数
          </div>

          {mode === 'microstrip' && (
            <div className="space-y-2">
              <label className="block space-y-1">
                <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                  微带物理拓扑
                </span>
                <select
                  value={microstripKind}
                  onChange={(e) => {
                    setCavityConfig({ filterKind: e.target.value as typeof cavityConfig.filterKind })
                    setResult(null)
                  }}
                  className="rf-inp w-full"
                >
                  <option value="microstrip_coupled_line">平行耦合线 (Coupled-Line)</option>
                  <option value="microstrip_hairpin">发夹滤波器 (Hairpin)</option>
                  <option value="microstrip_open_loop">微带开环谐振器 (Open-Loop)</option>
                  <option value="microstrip_interdigital">交指通孔滤波器 (Interdigital)</option>
                  <option value="microstrip_stub_lc">支节 LC 谐振器 (Stub-LC)</option>
                </select>
              </label>
              {microstripKind === 'microstrip_stub_lc' && (
                <div className="grid grid-cols-1 gap-1.5">
                  <ScrubNumericField
                    label="感性支节 Z_L"
                    unit="Ω"
                    min={40}
                    max={120}
                    step={5}
                    precision={0}
                    value={cavityConfig.stubIndZOhm}
                    onChange={(v) => setCavityConfig({ stubIndZOhm: v })}
                    inputWidthClass="w-[72px]"
                    className="rf-inp"
                  />
                  <ScrubNumericField
                    label="容性头 Z_C"
                    unit="Ω"
                    min={15}
                    max={60}
                    step={2}
                    precision={0}
                    value={cavityConfig.stubCapZOhm}
                    onChange={(v) => setCavityConfig({ stubCapZOhm: v })}
                    inputWidthClass="w-[72px]"
                    className="rf-inp"
                  />
                </div>
              )}
              {(microstripKind === 'microstrip_coupled_line' || microstripKind === 'microstrip_hairpin') && (
                <label className="block space-y-1">
                  <span
                    className="text-[11px]"
                    style={{ color: 'var(--t2)' }}
                    title="当端耦间隙低于印制板蚀刻极限（如 0.08 mm）时，自动改用 50Ω 抽头馈电消除首尾细缝"
                  >
                    馈电方式 (防细缝)
                  </span>
                  <select
                    value={cavityConfig.microstripFeedMode}
                    onChange={(e) => {
                      setCavityConfig({
                        microstripFeedMode: e.target.value as typeof cavityConfig.microstripFeedMode,
                      })
                      setResult(null)
                    }}
                    className="rf-inp w-full"
                  >
                    <option value="auto">自动防细缝 (&lt; 极限自动转抽头)</option>
                    <option value="tapped">50Ω 抽头馈电 (Tapped-Line)</option>
                    <option value="coupled">端耦臂馈电 (Edge-Coupled)</option>
                  </select>
                </label>
              )}
            </div>
          )}

          {mode === 'lpf' && (
            <div className="space-y-2">
              <label className="block space-y-1">
                <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                  低通平面拓扑 (工程模型)
                </span>
                <select
                  value={lpfKind}
                  onChange={(e) => {
                    const nextKind = e.target.value as typeof cavityConfig.filterKind
                    setCavityConfig(
                      nextKind === 'microstrip_spiral_lc'
                        ? { filterKind: nextKind, spiralShape: 't_stub' }
                        : { filterKind: nextKind },
                    )
                    setResult(null)
                  }}
                  className="rf-inp w-full"
                >
                  <option value="microstrip_stepped_lpf">高低阻抗阶跃 LPF (Stepped-Z)</option>
                  <option value="microstrip_radial_stub">扇形/蝴蝶支节电容 LPF (Radial Stub)</option>
                  <option value="microstrip_spiral_lc">半集总 T 形支节 LC LPF (Semi-Lumped T-Stub)</option>
                </select>
              </label>
              {lpfKind === 'microstrip_radial_stub' && (
                <div className="space-y-1.5">
                  <ScrubNumericField
                    label="扇形张角 α"
                    unit="°"
                    min={35}
                    max={115}
                    step={5}
                    precision={0}
                    value={cavityConfig.radialAngleDeg}
                    onChange={(v) => setCavityConfig({ radialAngleDeg: v })}
                    inputWidthClass="w-[64px]"
                    className="rf-inp"
                  />
                  <label className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer" style={{ color: 'var(--t1)' }}>
                    <input
                      type="checkbox"
                      checked={cavityConfig.radialButterfly}
                      onChange={(e) => setCavityConfig({ radialButterfly: e.target.checked })}
                    />
                    <span>蝴蝶双扇对称 (高次模抑制)</span>
                  </label>
                </div>
              )}
              <div className="grid grid-cols-1 gap-1.5">
                <ScrubNumericField
                  label="感性线 Z_H"
                  unit="Ω"
                  min={65}
                  max={160}
                  step={5}
                  precision={0}
                  value={cavityConfig.lpfZHighOhm}
                  onChange={(v) => setCavityConfig({ lpfZHighOhm: v })}
                  inputWidthClass="w-[72px]"
                  className="rf-inp"
                />
                {lpfKind !== 'microstrip_radial_stub' && (
                  <ScrubNumericField
                    label="容性线 Z_L"
                    unit="Ω"
                    min={12}
                    max={40}
                    step={2}
                    precision={0}
                    value={cavityConfig.lpfZLowOhm}
                    onChange={(v) => setCavityConfig({ lpfZLowOhm: v })}
                    inputWidthClass="w-[72px]"
                    className="rf-inp"
                  />
                )}
              </div>
            </div>
          )}

          {(mode === 'microstrip' || mode === 'lpf' || (mode === 'waveguide' && wgMode === 'siw')) && (
            <ScrubNumericField
              label="PCB 极限线距"
              title="印制板极限蚀刻线宽/缝宽能力（常规精密射频 PCB 约 0.08 mm）；超限时自动切换抽头或放宽 LPF 高阻线宽"
              unit="mm"
              min={0.025}
              max={0.5}
              step={0.01}
              precision={3}
              value={cavityConfig.pcbMinGapMm}
              onChange={(v) => setCavityConfig({ pcbMinGapMm: v })}
              inputWidthClass="w-[74px]"
              className="rf-inp"
            />
          )}

          {mode === 'waveguide' && (
            <div className="space-y-1.5">
              <label className="block space-y-1">
                <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                  波导结构类型
                </span>
                <select
                  value={wgMode}
                  onChange={(e) => {
                    const nextWg = e.target.value as 'rect' | 'circular' | 'siw'
                    setResult(null)
                    setResultSig(null)
                    if (nextWg === 'siw') {
                      setCavityConfig({ filterKind: 'siw_cavity' })
                    } else {
                      setCavityConfig({ filterKind: 'waveguide_iris', waveguideMode: nextWg })
                    }
                  }}
                  className="rf-inp w-full"
                >
                  <option value="rect">标准矩形波导感性膜片 (TE₁₀)</option>
                  <option value="circular">圆波导直连膜片腔 (TE₁₁₁)</option>
                  <option value="siw">SIW 基片集成波导 (TE₁₀₁)</option>
                </select>
              </label>
              {wgMode === 'circular' && (
                <label
                  className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer"
                  style={{ color: 'var(--t1)' }}
                  title="启用正交双模 TE₁₁₁ 极化调谐螺钉（0°/90°），用于紧凑双模椭圆响应圆波导腔"
                >
                  <input
                    type="checkbox"
                    checked={circDualMode}
                    onChange={(e) => setCavityConfig({ circularDualMode: e.target.checked })}
                  />
                  <span>正交双模 TE₁₁₁ 调谐螺钉 (Dual-Mode)</span>
                </label>
              )}
            </div>
          )}

          {(mode === 'microstrip' || mode === 'lpf' || (mode === 'waveguide' && wgMode === 'siw')) && (
            <div className="space-y-2">
              <label className="block space-y-1">
                <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                  商业射频板材 (Substrate)
                </span>
                <select
                  value={cavityConfig.substratePreset}
                  onChange={(e) => handleSubstratePresetChange(e.target.value)}
                  className="rf-inp w-full"
                >
                  {(substrateCatalog?.substrates ?? []).map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name} (εr={s.er}, tanδ={s.tan_d})
                    </option>
                  ))}
                  <option value="custom">自定义介质 (Custom)</option>
                </select>
              </label>

              <ScrubNumericField
                label="介电常数 εr"
                min={1}
                max={100}
                step={0.05}
                precision={2}
                value={er}
                onChange={(v) => setCavityConfig({ substratePreset: 'custom', substrateEr: v })}
              />

              {activeSubstratePreset && activeSubstratePreset.standard_thicknesses_mm.length > 0 ? (() => {
                const stdList = activeSubstratePreset.standard_thicknesses_mm
                const matchedStd = stdList.find((th) => Math.abs(heightMm - th) < 1e-3)
                const isCustomH = customThicknessMode || matchedStd === undefined
                return (
                  <div className="space-y-1.5">
                    <div className="rf-nf">
                      <span className="lab">基片厚度 h</span>
                      <select
                        value={isCustomH ? 'custom' : String(matchedStd)}
                        onChange={(e) => {
                          const raw = e.target.value
                          if (raw === 'custom') {
                            setCustomThicknessMode(true)
                          } else {
                            setCustomThicknessMode(false)
                            setCavityConfig({ substrateHeightMm: Number(raw) })
                          }
                        }}
                        className="rf-inp w-full"
                      >
                        {stdList.map((th) => (
                          <option key={th} value={String(th)}>
                            {th} mm
                          </option>
                        ))}
                        <option value="custom">自定义...</option>
                      </select>
                    </div>
                    {isCustomH && (
                      <ScrubNumericField
                        label="自定义厚度 h"
                        unit="mm"
                        min={0.05}
                        max={20}
                        step={0.05}
                        precision={3}
                        value={heightMm}
                        onChange={(v) => setCavityConfig({ substrateHeightMm: v })}
                      />
                    )}
                  </div>
                )
              })() : (
                <ScrubNumericField
                  label="基片厚度 h"
                  unit="mm"
                  min={0.05}
                  max={20}
                  step={0.05}
                  precision={3}
                  value={heightMm}
                  onChange={(v) => setCavityConfig({ substrateHeightMm: v })}
                />
              )}
            </div>
          )}

          <div className="pt-1 flex flex-col gap-1.5">
            <button
              type="button"
              disabled={loading || (mode !== 'lpf' && isSynthesizing)}
              onClick={() => void runDimension()}
              className="rf-btn pri justify-center w-full"
            >
              <Play className="w-3 h-3 fill-current" />
              {loading ? '计算尺寸中...' : '生成完整加工尺寸表'}
            </button>
            {mode === 'waveguide' && wgMode === 'rect' ? (
              <button
                type="button"
                onClick={() => {
                  setCavityConfig({ filterKind: 'waveguide_iris' })
                  setActiveStage('hfss')
                }}
                className="rf-btn sm acc justify-between w-full"
                title="带着当前矩形波导膜片参数进入阶段 ③ 启动 HFSS 全波 Auto-ASM 或 openEMS/Palace 仿真"
              >
                <span>进入 ③ 矩形波导全波仿真中心</span>
                <ArrowRight className="w-3 h-3" />
              </button>
            ) : mode === 'waveguide' && wgMode === 'circular' ? (
              <div className="space-y-1.5">
                <button
                  type="button"
                  disabled={quickExportBusy !== null || !matrixReady}
                  onClick={async () => {
                    quickExportAbortRef.current?.abort()
                    const ctrl = new AbortController()
                    quickExportAbortRef.current = ctrl
                    setQuickExportBusy('step')
                    setErr(null)
                    try {
                      const { data } = await postJsonEnvelope<{ export_content?: string }>(
                        '/api/v1/dimension/waveguide',
                        {
                          ...buildCircularWaveguidePayload(spec, activeMatrix, cavityConfig),
                          export_fmt: 'step',
                        },
                        { signal: ctrl.signal, fallbackError: '圆波导 STEP 导出失败', timeoutMs: 45_000 },
                      )
                      if (ctrl.signal.aborted) return
                      if (!data?.export_content?.trim()) {
                        throw new Error('后端返回的圆波导 STEP 内容为空')
                      }
                      const filename = `circular_wg_te111_N${spec.order}.step`
                      downloadTextBlob(filename, data.export_content, 'application/step;charset=utf-8')
                      notify('success', `已导出 ${filename}`)
                    } catch (e) {
                      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
                      const msg = e instanceof Error ? e.message : '圆波导 STEP 导出失败'
                      setErr(msg)
                      notify('error', '圆波导 STEP 导出失败', msg)
                    } finally {
                      if (quickExportAbortRef.current === ctrl) {
                        quickExportAbortRef.current = null
                        setQuickExportBusy(null)
                      }
                    }
                  }}
                  className="rf-btn sm acc justify-center w-full"
                >
                  <Download className="w-3 h-3" />
                  <span>{quickExportBusy === 'step' ? '生成 STEP...' : '导出圆波导整机 3D STEP'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setActiveStage('hfss')}
                  className="rf-btn sm ghost justify-between w-full"
                >
                  <span>③ 圆波导仿真与工程交付</span>
                  <ArrowRight className="w-3 h-3" />
                </button>
              </div>
            ) : (
              <div className="space-y-1.5">
                <button
                  type="button"
                  onClick={() => {
                    const targetKind =
                      mode === 'lpf'
                        ? lpfKind
                        : mode === 'waveguide' && wgMode === 'siw'
                          ? 'siw_cavity'
                          : microstripKind
                    setCavityConfig({
                      filterKind: targetKind,
                      substrateEr: er,
                      substrateHeightMm: heightMm,
                    })
                    setActiveTab('em_3d')
                  }}
                  className="rf-btn sm acc justify-between w-full"
                  title="进入完整 3D 装配、2D 制板工程图、Gerber/DXF/STEP 导出与单次 HFSS/开源 EM 工作台"
                >
                  <span>
                    {mode === 'lpf'
                      ? '进入 LPF 3D / 2D出图 / 全波工作台'
                      : mode === 'waveguide'
                        ? '进入 SIW 3D / 2D出图 / 全波工作台'
                        : '进入微带 3D / 2D出图 / 全波工作台'}
                  </span>
                  <ArrowRight className="w-3 h-3" />
                </button>
                {supportsPlanarBlueprint && (
                  <div className="grid grid-cols-3 gap-1">
                    {(
                      [
                        ['gerber_zip', 'Gerber.zip'],
                        ['dxf', '2D .DXF'],
                        ['step', '3D .STEP'],
                      ] as const
                    ).map(([fmt, lbl]) => (
                      <button
                        key={fmt}
                        type="button"
                        disabled={quickExportBusy !== null || !matrixReady}
                        onClick={async () => {
                          quickExportAbortRef.current?.abort()
                          const ctrl = new AbortController()
                          quickExportAbortRef.current = ctrl
                          setQuickExportBusy(fmt)
                          setErr(null)
                          try {
                            const { payload, usedConverged } = buildPlanarOrWaveguideExportPayload({
                              cavityConfig,
                              spec,
                              refMatrix: activeMatrix,
                              filterKindOverride: planarKind,
                              substrateErOverride: er,
                              substrateHeightOverride: heightMm,
                              planarAsmConverged,
                              fmt,
                            })
                            const { data } = await postJsonEnvelope<{
                              filename?: string
                              content?: string
                              content_b64?: string
                            }>('/api/v1/em/geometry/export', payload, {
                              signal: ctrl.signal,
                              timeoutMs: 45_000,
                              fallbackError: `${lbl} 导出失败`,
                            })
                            if (ctrl.signal.aborted) return
                            if (fmt === 'gerber_zip') {
                              if (!data?.content_b64?.trim()) {
                                throw new Error('后端返回的 Gerber 制板包内容为空')
                              }
                              const filename = data.filename || `${planarKind}_N${spec.order}_gerber_pack.zip`
                              downloadBase64Blob(filename, data.content_b64, 'application/zip')
                              notify(
                                'success',
                                `已导出 ${filename}`,
                                usedConverged ? '已锁定 Auto-ASM 收敛尺寸' : undefined,
                              )
                            } else {
                              if (!data?.content?.trim()) {
                                throw new Error(`后端返回的 ${lbl} 内容为空`)
                              }
                              const filename = data.filename || `${planarKind}.${fmt}`
                              downloadTextBlob(filename, data.content)
                              notify(
                                'success',
                                `已导出 ${filename}`,
                                usedConverged ? '已锁定 Auto-ASM 收敛尺寸' : undefined,
                              )
                            }
                          } catch (e) {
                            if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
                            const msg = e instanceof Error ? e.message : `${lbl} 导出失败`
                            setErr(msg)
                            notify('error', `${lbl} 导出失败`, msg)
                          } finally {
                            if (quickExportAbortRef.current === ctrl) {
                              quickExportAbortRef.current = null
                              setQuickExportBusy(null)
                            }
                          }
                        }}
                        className="rf-btn sm ghost justify-center text-[10px] px-1"
                        title={`一键导出 ${lbl}`}
                      >
                        <Download className="w-3 h-3 shrink-0" />
                        {quickExportBusy === fmt ? '...' : lbl}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {err && <div className="rf-banner bad">{err}</div>}
      </aside>
      <SplitResizer
        direction="horizontal"
        onResize={adjustDimInspW}
        onReset={resetDimInspW}
        className="hidden lg:flex"
      />

      {/* Right Workspace: 3D Unit + Eigenmode S21 + Chinese Physical Dimension Table */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-2.5 gap-2.5 overflow-y-auto">
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-2.5 shrink-0">
          {/* Interactive 3D Full N-Order Assembly / Single-Unit Eigenmode Viewport */}
          <div
            className="rounded-lg flex flex-col overflow-hidden"
            style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
          >
            <div
              className="px-2.5 py-1 border-b flex flex-wrap items-center justify-between gap-1.5"
              style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
            >
              <div className="flex items-center gap-1.5 font-semibold text-[11px]" style={{ color: 'var(--t0)' }}>
                <Box className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
                <span>
                  {effectiveView3dMode === 'assembly'
                    ? `整机 N=${assemblyScene?.order ?? spec.order} 阶 3D`
                    : effectiveView3dMode === 'blueprint'
                      ? '2D 制板工程蓝图 (Fit-to-Sheet)'
                      : '单谐振单元 3D 场图'}
                </span>
                {effectiveView3dMode === 'assembly' && mode === 'microstrip' && microstripKind === 'microstrip_coupled_line' && (
                  assemblyScene?.parts.some((p) => p.id === 'tap_riser_in') ? (
                    <span
                      className="rf-tag em"
                      title="已采用 Wong 50Ω 抽头馈电消除首尾超极限细缝，仅保留内部 N-1 级宽间隙"
                    >
                      抽头馈电 (规避 &lt;{cavityConfig.pcbMinGapMm}mm 细缝)
                    </span>
                  ) : (
                    <span
                      className="rf-tag cy"
                      title="平行耦合线滤波器物理上含 N 根紫铜谐振条 + 两端金色输入/输出耦合臂（共 N+1 耦合段）"
                    >
                      {assemblyScene?.order ?? spec.order} 谐振条 + 2 耦合臂
                    </span>
                  )
                )}
              </div>
              {supportsFullAssembly && (
                <div className="rf-seg">
                  <button
                    type="button"
                    onClick={() => setView3dMode('assembly')}
                    className={effectiveView3dMode === 'assembly' ? 'on' : ''}
                  >
                    整机 N 阶
                  </button>
                  {supportsPlanarBlueprint && (
                    <button
                      type="button"
                      onClick={() => setView3dMode('blueprint')}
                      className={effectiveView3dMode === 'blueprint' ? 'on' : ''}
                    >
                      <FileCode2 className="w-3 h-3 inline mr-0.5" />
                      2D 蓝图
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setView3dMode('unit')}
                    className={effectiveView3dMode === 'unit' ? 'on' : ''}
                  >
                    单单元场图
                  </button>
                </div>
              )}
            </div>

            <div className="min-h-[256px] h-[34vh] max-h-[420px] w-full relative">
              {effectiveView3dMode === 'blueprint' ? (
                <Planar2DBlueprintViewer
                  payload={planarGeometry ? { ...planarGeometry, fmt: 'svg' } : null}
                  filenameBase={planarKind + '_N' + spec.order}
                  className="h-full w-full"
                />
              ) : effectiveView3dMode === 'assembly' ? (
                assemblyErr ? (
                  <div className="h-full flex flex-col items-center justify-center gap-2 px-4 text-center text-[11px]" style={{ color: 'var(--er)' }}>
                    <span>{assemblyErr}</span>
                    {mode === 'microstrip' && microstripKind === 'microstrip_coupled_line' && (
                      <button
                        type="button"
                        onClick={() => setCavityConfig({ filterKind: 'microstrip_hairpin' })}
                        className="rf-btn sm acc"
                      >
                        切换至微带发夹 (Hairpin) 3D
                      </button>
                    )}
                  </div>
                ) : assemblyScene ? (
                  <LazyFilter3DViewer sceneData={assemblyScene} className="h-full w-full" />
                ) : (
                  <div className="h-full flex items-center justify-center text-[11px]" style={{ color: 'var(--t3)' }}>
                    {assemblyBusy || isSynthesizing ? `正在生成 N=${spec.order} 阶 3D 整机装配...` : '等待生成整机 3D 模型'}
                  </div>
                )
              ) : (
                <LazyResonatorUnit3DViewer unit={unit3DSpec} className="h-full w-full" />
              )}
            </div>

            {effectiveView3dMode === 'unit' ? (
              <div
                className="px-2.5 py-1.5 border-t flex items-center gap-2 text-[11px] rf-mono"
                style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
              >
                <Sliders className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
                <span className="font-sans shrink-0" style={{ color: 'var(--t1)' }}>
                  {mode === 'microstrip' ? '微带长 ΔL' : mode === 'lpf' ? '感性段 ΔL' : '腔长 Δd'}
                </span>
                <input
                  type="range"
                  min={spec.center_freq_mhz > 15000 ? -0.4 : -2.0}
                  max={spec.center_freq_mhz > 15000 ? 0.4 : 2.0}
                  step={spec.center_freq_mhz > 15000 ? 0.01 : 0.05}
                  value={lengthDeltaMm}
                  onChange={(e) => setLengthDeltaMm(Number(e.target.value))}
                  className="flex-1 min-w-0 cursor-pointer"
                />
                <span className="w-16 text-right shrink-0" style={{ color: 'var(--ac)' }}>
                  {lengthDeltaMm >= 0 ? '+' : ''}
                  {lengthDeltaMm.toFixed(2)} mm
                </span>
                {Math.abs(lengthDeltaMm) > 1e-4 && (
                  <button
                    type="button"
                    onClick={() => setLengthDeltaMm(0)}
                    title="重置长度微调"
                    className="rf-btn icon ghost"
                  >
                    <RotateCcw className="w-3 h-3" />
                  </button>
                )}
              </div>
            ) : (
              <div
                className="px-2.5 py-1.5 border-t flex items-center justify-between gap-2 text-[10.5px] rf-mono"
                style={{ borderColor: 'var(--ln)', background: 'var(--s1)', color: 'var(--t2)' }}
              >
                <span>
                  当前阶数 <b style={{ color: 'var(--t0)' }}>N={assemblyScene?.order ?? spec.order}</b>
                  {assemblyScene ? ` · ${assemblyScene.parts.length} 个 3D 零件` : ''}
                </span>
                {assemblyBusy && <span style={{ color: 'var(--ac)' }}>更新 3D 中…</span>}
              </div>
            )}
          </div>

          {/* Single Resonator Eigenmode & Weakly-Coupled S21/S11 Chart */}
          <div
            className="rounded-lg flex flex-col overflow-hidden"
            style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
          >
            <div
              className="px-2.5 py-1.5 border-b flex flex-wrap items-center justify-between gap-2"
              style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
                <Activity className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
                <span>单谐振单元本征模与 S21 仿真</span>
                {unitSim && <span className="rf-tag cy">{unitSim.mode_label}</span>}
              </div>
              {unitSimBusy && (
                <span className="text-[10px] rf-mono" style={{ color: 'var(--t3)' }}>
                  计算中...
                </span>
              )}
            </div>

            {unitSim && (
              <div
                className="px-2.5 py-1.5 border-b flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[11px] rf-mono"
                style={{ borderColor: 'var(--ln)' }}
              >
                <span>
                  <span className="font-sans" style={{ color: 'var(--t3)' }}>f_res </span>
                  <span className="font-semibold" style={{ color: 'var(--ok)' }}>
                    {unitSim.f_res_mhz.toFixed(2)} MHz
                  </span>
                </span>
                <span>
                  <span className="font-sans" style={{ color: 'var(--t3)' }}>Qu </span>
                  <span className="font-semibold" style={{ color: 'var(--ac)' }}>
                    {Math.round(unitSim.unloaded_q)}
                  </span>
                </span>
                <span>
                  <span className="font-sans" style={{ color: 'var(--t3)' }}>杂散 f₂ </span>
                  <span style={{ color: 'var(--wa)' }}>
                    {unitSim.f_spurious_mhz.toFixed(0)} MHz ({unitSim.spurious_ratio.toFixed(2)}×)
                  </span>
                </span>
                <span>
                  <span className="font-sans" style={{ color: 'var(--t3)' }}>BW₃dB </span>
                  <span style={{ color: 'var(--t1)' }}>{unitSim.bw_3db_mhz.toFixed(2)} MHz</span>
                </span>
                {unitSim.tuning_sensitivity_mhz_per_mm !== null && (
                  <span>
                    <span className="font-sans" style={{ color: 'var(--t3)' }}>灵敏度 </span>
                    <span style={{ color: 'var(--ac2)' }}>
                      {unitSim.tuning_sensitivity_mhz_per_mm.toFixed(1)} MHz/mm
                    </span>
                  </span>
                )}
              </div>
            )}

            <div className="min-h-[228px] h-[30vh] max-h-[380px] w-full p-1">
              {unitSimErr ? (
                <div className="h-full flex items-center justify-center px-3 text-center" style={{ color: 'var(--er)' }}>
                  {unitSimErr}
                </div>
              ) : unitSim ? (
                <EChartBox option={unitSimChartOption} className="h-full w-full" />
              ) : (
                <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
                  正在计算单谐振单元本征模响应...
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Full Multi-Resonator Physical Dimension Output */}
        {!result ? (
          <div
            className="rounded-lg border border-dashed px-3 py-5 text-center"
            style={{ borderColor: 'var(--ln2)', background: 'var(--s1)', color: 'var(--t3)' }}
          >
            上方已实时预览单个谐振单元的 3D 结构与混合材料本征模响应；点击左侧「生成完整加工尺寸表」即可输出整机物理尺寸。
          </div>
        ) : (
          <div className="flex-1 min-h-[180px] flex flex-col gap-2">
            {mode === 'lpf' && lpfChartOption && (
              <div
                className="h-44 shrink-0 rounded-lg p-1"
                style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
              >
                <EChartBox option={lpfChartOption} />
              </div>
            )}
            <div className="flex flex-wrap items-center justify-between gap-2 px-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold" style={{ color: 'var(--t0)' }}>
                  整机物理加工尺寸表
                </span>
                {resultIsStale && (
                  <span className="rf-tag am text-[10px]">
                    ⚠ 规格已变更，结果已过期 · 请重算
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2">
                {resultIsStale && (
                  <button
                    type="button"
                    disabled={loading || (mode !== 'lpf' && isSynthesizing)}
                    onClick={() => void runDimension()}
                    className="rf-btn sm acc"
                  >
                    {loading ? '重算中...' : '立即重算'}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setShowRawJson((v) => !v)}
                  className="rf-btn sm ghost"
                >
                  {showRawJson ? '隐藏原始 JSON' : '查看原始 JSON'}
                </button>
              </div>
            </div>

            {/* Structured Chinese RF Engineering Dimension Table (Scalars Only — Never Blown Out by JSON Arrays) */}
            <div
              className="rounded-lg overflow-x-auto"
              style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
            >
              <table className="rf-tbl table-fixed w-full">
                <thead>
                  <tr>
                    <th className="w-[46%]">工程参数项</th>
                    <th className="n w-[54%]">计算结果</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(result)
                    .filter(
                      ([k, value]) =>
                        !FLAT_TABLE_EXCLUDED_KEYS.has(k) &&
                        (value === null ||
                          (Array.isArray(value)
                            ? value.every((item) => item === null || typeof item !== 'object')
                            : typeof value !== 'object')),
                    )
                    .map(([k, v]) => {
                      const meta = DIMENSION_FIELD_LABELS[k]
                      return (
                        <tr key={k}>
                          <td className="wrap" style={{ color: 'var(--t1)' }}>
                            {meta ? meta.label : k}
                            {meta?.unit && (
                              <span className="ml-1.5 rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
                                ({meta.unit})
                              </span>
                            )}
                          </td>
                          <td className="n wrap" style={{ color: 'var(--ac-tx)' }}>
                            {formatDimensionValue(k, v)}
                          </td>
                        </tr>
                      )
                    })}
                </tbody>
              </table>
            </div>

            {Array.isArray(result.cavities) && result.cavities.length > 0 && (
              <div className="rounded-lg overflow-x-auto" style={{ border: '1px solid var(--ln)' }}>
                <table className="rf-tbl w-full">
                  <caption className="text-left px-2 py-1.5 font-semibold">SIW 腔体尺寸与中心坐标（mm）</caption>
                  <thead>
                    <tr>
                      <th>腔号</th>
                      <th className="n">中心 X</th>
                      <th className="n">中心 Y</th>
                      <th className="n">宽度</th>
                      <th className="n">长度</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.cavities.map((cavity) => (
                      <tr key={cavity.index}>
                        <td>{cavity.index}</td>
                        <td className="n">{cavity.center_x_mm}</td>
                        <td className="n">{cavity.center_y_mm}</td>
                        <td className="n">{cavity.width_siw_mm}</td>
                        <td className="n">{cavity.length_siw_mm}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {Array.isArray(result.apertures) && result.apertures.length > 0 && (
              <div className="rounded-lg overflow-x-auto" style={{ border: '1px solid var(--ln)' }}>
                <table className="rf-tbl w-full">
                  <caption className="text-left px-2 py-1.5 font-semibold">SIW 耦合窗口与开槽（mm）</caption>
                  <thead>
                    <tr>
                      <th>连接</th>
                      <th className="n">耦合系数</th>
                      <th className="n">窗口宽度</th>
                      <th className="n">槽长</th>
                      <th className="n">槽宽</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.apertures.map((aperture) => (
                      <tr key={[aperture.i, aperture.j, aperture.kind].join('-')}>
                        <td>{aperture.i || 'S'}–{aperture.j === Number(result.order) + 1 ? 'L' : aperture.j}</td>
                        <td className="n">{aperture.m_ij}</td>
                        <td className="n">{aperture.aperture_width_mm || '—'}</td>
                        <td className="n">{aperture.slot_length_mm || '—'}</td>
                        <td className="n">{aperture.slot_width_mm || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Structured Sub-Table: Planar Stages (Stub-LC / Radial-Stub / Loop-LC) */}
            {Array.isArray(result.stages) && result.stages.length > 0 && (
              <div
                className="rounded-lg overflow-x-auto"
                style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
              >
                <div
                  className="px-2.5 py-1.5 text-[11px] font-semibold border-b"
                  style={{ color: 'var(--t0)', borderColor: 'var(--ln)', background: 'var(--s1)' }}
                >
                  平面结构逐单元尺寸与等效 LC 清单（共 {result.stages.length} 单元）
                </div>
                <table className="rf-tbl w-full text-[11px] rf-mono">
                  <thead>
                    <tr>
                      <th>单元</th>
                      <th>类型</th>
                      <th className="n">宽 / 内径 (mm)</th>
                      <th className="n">长 / 外径 (mm)</th>
                      <th>等效 LC / 特征参数</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(result.stages as Array<Record<string, unknown>>).map((st, idx) => {
                      const role = String(st.role ?? 'section')
                      const num = Number(st.index ?? idx + 1)
                      if (role === 'stub_lc_resonator') {
                        return (
                          <tr key={idx}>
                            <td>R{num}</td>
                            <td>支节 LC 谐振器</td>
                            <td className="n">
                              W_L={Number(st.w_ind_mm ?? 0).toFixed(3)} / W_C={Number(st.w_cap_mm ?? 0).toFixed(2)}
                            </td>
                            <td className="n">
                              L_L={Number(st.l_ind_mm ?? 0).toFixed(2)} + L_C={Number(st.l_cap_mm ?? 0).toFixed(2)}
                            </td>
                            <td>
                              L={Number(st.l_eq_nh ?? 0).toFixed(2)} nH · C={Number(st.c_eq_pf ?? 0).toFixed(2)} pF · 孔 Ø
                              {Number(st.via_d_mm ?? 0).toFixed(2)}
                            </td>
                          </tr>
                        )
                      }
                      if (role === 'radial_capacitor') {
                        return (
                          <tr key={idx}>
                            <td>C{num}</td>
                            <td>{st.butterfly === false ? '单侧扇形电容' : '蝴蝶双扇形电容'}</td>
                            <td className="n">r_i={Number(st.r_inner_mm ?? 0).toFixed(3)}</td>
                            <td className="n">r_o={Number(st.r_outer_mm ?? 0).toFixed(3)}</td>
                            <td>
                              α={Number(st.angle_deg ?? 60).toFixed(1)}° · C={Number(st.c_eq_pf ?? 0).toFixed(2)} pF · f_tz≈
                              {Number(st.f_tz_mhz ?? 0).toFixed(0)} MHz
                            </td>
                          </tr>
                        )
                      }
                      if (role === 't_stub_capacitor') {
                        return (
                          <tr key={idx}>
                            <td>C{num}</td>
                            <td>T 形支节电容</td>
                            <td className="n">
                              W_n={Number(st.w_neck_mm ?? 0).toFixed(3)} / W_p={Number(st.w_patch_mm ?? st.width_mm ?? 0).toFixed(2)}
                            </td>
                            <td className="n">
                              L_n={Number(st.l_neck_mm ?? 0).toFixed(2)} + L_p={Number(st.l_patch_mm ?? st.length_mm ?? 0).toFixed(2)}
                            </td>
                            <td>
                              Z={Number(st.z_ohm ?? 0).toFixed(1)} Ω · C={Number(st.c_eq_pf ?? 0).toFixed(2)} pF
                              {st.f_tz_mhz != null ? ` · f_tz≈${Number(st.f_tz_mhz).toFixed(0)} MHz` : ''}
                            </td>
                          </tr>
                        )
                      }
                      if (role === 'loop_inductor') {
                        return (
                          <tr key={idx}>
                            <td>L{num}</td>
                            <td>{st.shape === 'square' ? '方形环形电感' : '八角环形电感'}</td>
                            <td className="n">W={Number(st.width_mm ?? 0).toFixed(3)}</td>
                            <td className="n">D_out={Number(st.d_out_mm ?? 0).toFixed(3)}</td>
                            <td>
                              L={Number(st.l_eq_nh ?? 0).toFixed(2)} nH · f_SRF≈{Number(st.f_srf_mhz ?? 0).toFixed(0)} MHz
                            </td>
                          </tr>
                        )
                      }
                      return (
                        <tr key={idx}>
                          <td>{role === 'inductor' ? `L${num}` : role === 'capacitor' ? `C${num}` : `S${num}`}</td>
                          <td>{role === 'inductor' ? '高阻感性线' : role === 'capacitor' ? '低阻容性贴片' : '微带节段'}</td>
                          <td className="n">{Number(st.width_mm ?? 0).toFixed(3)}</td>
                          <td className="n">{Number(st.length_mm ?? 0).toFixed(3)}</td>
                          <td>
                            {st.z_ohm != null ? `Z=${Number(st.z_ohm).toFixed(1)} Ω` : ''}
                            {st.l_eq_nh != null ? ` · L=${Number(st.l_eq_nh).toFixed(2)} nH` : ''}
                            {st.c_eq_pf != null ? ` · C=${Number(st.c_eq_pf).toFixed(2)} pF` : ''}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {/* Structured Sub-Table: Microstrip Parallel Coupled-Line Sections */}
            {Array.isArray(result.sections) &&
              result.sections.length > 0 &&
              typeof (result.sections[0] as Record<string, unknown>).section_index === 'number' && (
                <div
                  className="rounded-lg overflow-x-auto"
                  style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
                >
                  <div
                    className="px-2.5 py-1.5 text-[11px] font-semibold border-b"
                    style={{ color: 'var(--t0)', borderColor: 'var(--ln)', background: 'var(--s1)' }}
                  >
                    微带平行耦合段尺寸清单（共 {result.sections.length} 段）
                  </div>
                  <table className="rf-tbl w-full">
                    <thead>
                      <tr>
                        <th>耦合段</th>
                        <th className="n">J 逆变器</th>
                        <th className="n">Z₀e (Ω)</th>
                        <th className="n">Z₀o (Ω)</th>
                        <th className="n">线宽 W (mm)</th>
                        <th className="n">缝隙 S (mm)</th>
                        <th className="n">节长 L (mm)</th>
                        <th className="n">ε_eff (偶 / 奇)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(result.sections as Array<Record<string, number>>).map((sec, idx) => (
                        <tr key={sec.section_index ?? idx}>
                          <td className="rf-mono" style={{ color: 'var(--t1)' }}>
                            S{sec.section_index ?? idx + 1}
                          </td>
                          <td className="n">{sec.j_inverter?.toFixed(4)}</td>
                          <td className="n">{sec.z0e_ohm?.toFixed(2)}</td>
                          <td className="n">{sec.z0o_ohm?.toFixed(2)}</td>
                          <td className="n font-semibold" style={{ color: 'var(--ac-tx)' }}>
                            {sec.width_mm?.toFixed(4)}
                          </td>
                          <td className="n font-semibold" style={{ color: 'var(--ok)' }}>
                            {sec.gap_mm?.toFixed(4)}
                          </td>
                          <td className="n font-semibold" style={{ color: 'var(--ac-tx)' }}>
                            {sec.length_mm?.toFixed(4)}
                          </td>
                          <td className="n" style={{ color: 'var(--t2)' }}>
                            {sec.er_eff_even?.toFixed(3)} / {sec.er_eff_odd?.toFixed(3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

            {/* Structured Sub-Table: Stepped-Impedance LPF Sections */}
            {Array.isArray(result.sections) &&
              result.sections.length > 0 &&
              typeof (result.sections[0] as Record<string, unknown>).role === 'string' && (
                <div
                  className="rounded-lg overflow-x-auto"
                  style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
                >
                  <div
                    className="px-2.5 py-1.5 text-[11px] font-semibold border-b"
                    style={{ color: 'var(--t0)', borderColor: 'var(--ln)', background: 'var(--s1)' }}
                  >
                    阶跃阻抗低通各段尺寸清单（共 {result.sections.length} 段）
                  </div>
                  <table className="rf-tbl w-full">
                    <thead>
                      <tr>
                        <th>段号</th>
                        <th>元件类型</th>
                        <th className="n">原型 g 值</th>
                        <th className="n">阻抗 Z (Ω)</th>
                        <th className="n">线宽 W (mm)</th>
                        <th className="n">节长 L (mm)</th>
                        <th className="n">ε_eff</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(result.sections as Array<{ index: number; role: string; g_value: number; z_ohm: number; width_mm: number; length_mm: number; er_eff: number }>).map(
                        (sec, idx) => (
                          <tr key={sec.index ?? idx}>
                            <td className="rf-mono" style={{ color: 'var(--t1)' }}>
                              #{sec.index ?? idx + 1}
                            </td>
                            <td style={{ color: sec.role === 'inductor' ? 'var(--wa)' : 'var(--ac)' }}>
                              {sec.role === 'inductor' ? '高阻感性段 (L)' : '低阻容性段 (C)'}
                            </td>
                            <td className="n">{sec.g_value?.toFixed(4)}</td>
                            <td className="n">{sec.z_ohm?.toFixed(1)}</td>
                            <td className="n font-semibold" style={{ color: 'var(--ac-tx)' }}>
                              {sec.width_mm?.toFixed(4)}
                            </td>
                            <td className="n font-semibold" style={{ color: 'var(--ac-tx)' }}>
                              {sec.length_mm?.toFixed(4)}
                            </td>
                            <td className="n" style={{ color: 'var(--t2)' }}>
                              {sec.er_eff?.toFixed(3)}
                            </td>
                          </tr>
                        ),
                      )}
                    </tbody>
                  </table>
                </div>
              )}

            {/* Structured Sub-Table: Waveguide Iris & Cavity List */}
            {Array.isArray(result.irises) && result.irises.length > 0 && (
              <div
                className="rounded-lg overflow-x-auto"
                style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
              >
                <div
                  className="px-2.5 py-1.5 text-[11px] font-semibold border-b"
                  style={{ color: 'var(--t0)', borderColor: 'var(--ln)', background: 'var(--s1)' }}
                >
                  波导膜片开窗与腔长清单（共 {result.irises.length} 处膜片）
                </div>
                <table className="rf-tbl w-full">
                  <thead>
                    <tr>
                      <th>膜片序号</th>
                      <th className="n">K / Z₀</th>
                      <th className="n">开窗宽度 W (mm)</th>
                      <th className="n">后接腔长 L (mm)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(result.irises as Array<{ index: number; k_over_z0: number; aperture_width_mm: number; cavity_length_mm: number | null }>).map(
                      (ir, idx) => (
                        <tr key={ir.index ?? idx}>
                          <td className="rf-mono" style={{ color: 'var(--t1)' }}>
                            Iris #{ir.index ?? idx + 1}
                          </td>
                          <td className="n">{ir.k_over_z0?.toFixed(5)}</td>
                          <td className="n font-semibold" style={{ color: 'var(--ac-tx)' }}>
                            {ir.aperture_width_mm?.toFixed(4)}
                          </td>
                          <td className="n" style={{ color: 'var(--ok)' }}>
                            {typeof ir.cavity_length_mm === 'number' ? ir.cavity_length_mm.toFixed(4) : '—'}
                          </td>
                        </tr>
                      ),
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {showRawJson && (
              <pre
                className="max-h-[300px] overflow-auto rounded-lg p-3 rf-mono text-[11px]"
                style={{ background: 'var(--s0)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
              >
                {JSON.stringify(
                  Object.fromEntries(
                    Object.entries(result).map(([k, v]) => {
                      if (k === 'mesh_3d' && v && typeof v === 'object') {
                        const parts = (v as Record<string, unknown>).parts
                        const count = Array.isArray(parts) ? parts.length : 0
                        return [k, `[3D mesh: ${count} parts]`]
                      }
                      if (k === 'freq_mhz' && Array.isArray(v)) {
                        return [k, `[${v.length} pts]`]
                      }
                      if ((k === 's11_db' || k === 's21_db') && Array.isArray(v)) {
                        return [k, '[...]']
                      }
                      if (k === 'lpf_response' && v && typeof v === 'object') {
                        const lr = v as Record<string, unknown>
                        return [
                          k,
                          {
                            freq_mhz: `[${Array.isArray(lr.freq_mhz) ? lr.freq_mhz.length : 0} pts]`,
                            s11_db: '[...]',
                            s21_db: '[...]',
                          },
                        ]
                      }
                      if (
                        (k === 'export_content' || k === 'hfss_script') &&
                        typeof v === 'string' &&
                        v.length > 400
                      ) {
                        return [k, `${v.slice(0, 400)}\n... [truncated, ${v.length} chars total]`]
                      }
                      if (typeof v === 'string' && v.length > 2000) {
                        return [k, `${v.slice(0, 400)}... [truncated, ${v.length} chars total]`]
                      }
                      return [k, v]
                    }),
                  ),
                  null,
                  2,
                )}
              </pre>
            )}
          </div>
        )}
        <details
          className="rounded-lg border"
          style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
        >
          <summary
            className="cursor-pointer select-none px-3 py-1.5 text-[11px] font-medium"
            style={{ color: 'var(--t2)' }}
          >
            扩展特种工艺族（TE₀₁δ 介质谐振器 · 带阻/陷波综合 · 自定义波导）
          </summary>
          <div className="p-2 pt-0">
            <P2FamiliesExtensionCard />
          </div>
        </details>
      </div>
    </div>
  )
}


export { DiplexerPanel } from './DiplexerPanel'
