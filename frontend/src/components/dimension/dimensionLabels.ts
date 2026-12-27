import type { EChartsOption } from 'echarts'
import type { FilterKindOption, NonCoaxialDimMode } from '../../store/useFilterStore'
import { METAL_BY_ID } from '../em/MaterialDualSwatch'
import type { ResonatorUnitKind } from '../ResonatorUnit3DViewer'

export const DIMENSION_FIELD_LABELS: Record<string, { label: string; unit?: string }> = {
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

export const FLAT_TABLE_EXCLUDED_KEYS = new Set<string>([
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

export const DIMENSION_ENUM_LABELS: Record<string, Record<string, string>> = {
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

export function formatDimensionValue(key: string, val: unknown): string {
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

export type DimMode = 'microstrip' | 'lpf' | 'waveguide'

export type MicrostripFilterKind =
  | 'microstrip_coupled_line'
  | 'microstrip_hairpin'
  | 'microstrip_open_loop'
  | 'microstrip_interdigital'
  | 'microstrip_stub_lc'

export type LpfFilterKind =
  | 'microstrip_stepped_lpf'
  | 'microstrip_radial_stub'
  | 'microstrip_spiral_lc'

export type WaveguideModeOption = 'rect' | 'circular'

export type DimensionView3dMode = 'assembly' | 'blueprint' | 'unit'

export interface SingleUnitSimData {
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

export const C0_MM_MHZ = 299_792.458

export function deriveDimMode(
  filterKind: FilterKindOption,
  dimensionFormat: NonCoaxialDimMode,
): DimMode {
  return filterKind === 'waveguide_iris'
    ? 'waveguide'
    : filterKind === 'microstrip_stepped_lpf' ||
        filterKind === 'microstrip_radial_stub' ||
        filterKind === 'microstrip_spiral_lc'
      ? 'lpf'
      : filterKind.startsWith('microstrip_')
        ? 'microstrip'
        : dimensionFormat
}

export function deriveMicrostripKind(filterKind: FilterKindOption): MicrostripFilterKind {
  return filterKind === 'microstrip_coupled_line' ||
    filterKind === 'microstrip_hairpin' ||
    filterKind === 'microstrip_open_loop' ||
    filterKind === 'microstrip_interdigital' ||
    filterKind === 'microstrip_stub_lc'
    ? filterKind
    : 'microstrip_coupled_line'
}

export function deriveLpfKind(filterKind: FilterKindOption): LpfFilterKind {
  return filterKind === 'microstrip_stepped_lpf' ||
    filterKind === 'microstrip_radial_stub' ||
    filterKind === 'microstrip_spiral_lc'
    ? filterKind
    : 'microstrip_stepped_lpf'
}

export function buildUnitSimChartOption(unitSim: SingleUnitSimData | null): EChartsOption {
  if (!unitSim) return {}
  const zip = (y: number[]) =>
    unitSim.freq_mhz.map((f, i) => [Number(f.toFixed(3)), Number(y[i].toFixed(3))])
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
      max: 4,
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
            show: false,
          },
          data: [{ xAxis: Number(unitSim.f_res_mhz.toFixed(3)) }],
        },
      },
    ],
  }
}

export function buildLpfChartOption(
  mode: DimMode,
  result: Record<string, unknown> | null,
): EChartsOption | null {
  if (mode !== 'lpf' || !result) return null
  const lpfObj = Array.isArray(result.freq_mhz)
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
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11 },
    },
    legend: { top: 2, textStyle: { color: '#94a3b8', fontSize: 10 } },
    grid: { left: 46, right: 16, top: 28, bottom: 26 },
    xAxis: {
      type: 'value',
      scale: true,
      min: 'dataMin',
      max: 'dataMax',
      name: 'MHz',
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      name: 'dB',
      min: -60,
      max: 2,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series: [
      {
        name: 'ABCD S11',
        type: 'line',
        showSymbol: false,
        data: f.map((x, i) => [x, s11[i]]),
        lineStyle: { color: '#22d3ee', width: 1.8 },
      },
      {
        name: 'ABCD S21',
        type: 'line',
        showSymbol: false,
        data: f.map((x, i) => [x, s21[i]]),
        lineStyle: { color: '#fb923c', width: 2 },
      },
    ],
  }
}

export function formatDimensionRawJson(result: Record<string, unknown>): string {
  return JSON.stringify(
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
  )
}
