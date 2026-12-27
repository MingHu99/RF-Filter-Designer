import type { FilterKindOption } from '../store/cavityInvariants'

export type WaveguideModeLabelOption = 'rect' | 'circular'

export const INTEGRAL_TAP_BRACKET_LABEL = 'Z字一体支架'

const FILTER_FAMILY_SHORT_LABELS: Record<FilterKindOption, string> = {
  coaxial_cavity: '同轴腔体',
  waveguide_iris: '矩形波导膜片',
  siw_cavity: '基片集成波导 (SIW)',
  microstrip_coupled_line: '微带耦合线',
  microstrip_hairpin: '微带发夹',
  microstrip_open_loop: '微带开环',
  microstrip_interdigital: '微带交指',
  microstrip_stub_lc: '微带支节 LC',
  microstrip_stepped_lpf: '微带阶跃阻抗 LPF',
  microstrip_radial_stub: '扇形支节 LPF',
  microstrip_spiral_lc: '半集总 T 形支节 LC 低通',
}

const FILTER_FAMILY_FULL_LABELS: Record<FilterKindOption, string> = {
  coaxial_cavity: '同轴腔体滤波器 (Coaxial Cavity)',
  waveguide_iris: '矩形波导感性膜片滤波器 (TE₁₀)',
  siw_cavity: '基片集成波导滤波器 (SIW Cavity)',
  microstrip_coupled_line: '微带平行耦合滤波器 (Coupled-Line)',
  microstrip_hairpin: '微带发夹滤波器 (Hairpin)',
  microstrip_open_loop: '微带开环谐振器 (Open-Loop)',
  microstrip_interdigital: '微带交指通孔滤波器 (Interdigital)',
  microstrip_stub_lc: '微带支节 LC 谐振器 (Stub-LC)',
  microstrip_stepped_lpf: '微带高低阻低通 (Stepped-Z LPF)',
  microstrip_radial_stub: '扇形/蝴蝶支节电容低通 (Radial Stub)',
  microstrip_spiral_lc: '半集总 T 形支节 LC 低通 (Semi-Lumped T-Stub)',
}

export function getFilterFamilyLabel(
  kind: string | null | undefined,
  opts?: { waveguideMode?: WaveguideModeLabelOption; full?: boolean },
): string {
  if (!kind) return '同轴腔体'
  if (kind === 'waveguide_iris' && opts?.waveguideMode === 'circular') {
    return opts.full ? '圆波导直连膜片腔 (TE₁₁₁)' : '圆波导 TE₁₁₁'
  }
  const table = opts?.full ? FILTER_FAMILY_FULL_LABELS : FILTER_FAMILY_SHORT_LABELS
  return table[kind as FilterKindOption] ?? kind
}

export function isPlanarCircuitFamily(kind: string | null | undefined): boolean {
  return Boolean(kind && kind !== 'coaxial_cavity' && kind !== 'waveguide_iris')
}
