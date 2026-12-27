import type { EChartsOption } from 'echarts'
import { EChartBox } from '../EChartBox'
import {
  DIMENSION_FIELD_LABELS,
  FLAT_TABLE_EXCLUDED_KEYS,
  formatDimensionRawJson,
  formatDimensionValue,
  type DimensionView3dMode,
  type DimMode,
} from './dimensionLabels'

export interface DimensionResultTablesSectionProps {
  mode: DimMode
  effectiveView3dMode: DimensionView3dMode
  specOrder: number
  result: Record<string, unknown> | null
  resultIsStale: boolean
  loading: boolean
  isSynthesizing: boolean
  lpfChartOption: EChartsOption | null
  showRawJson: boolean
  onToggleRawJson: () => void
  onRunDimension: () => void
}

export function DimensionResultTablesSection({
  mode,
  effectiveView3dMode,
  specOrder,
  result,
  resultIsStale,
  loading,
  isSynthesizing,
  lpfChartOption,
  showRawJson,
  onToggleRawJson,
  onRunDimension,
}: DimensionResultTablesSectionProps) {
  if (!result) {
    return (
      <div
        className="rounded-lg border border-dashed px-3 py-5 text-center"
        style={{ borderColor: 'var(--ln2)', background: 'var(--s1)', color: 'var(--t3)' }}
      >
        {effectiveView3dMode === 'assembly'
          ? `上方已实时预览整机 N=${specOrder} 阶 3D 结构与右侧单谐振单元本征模响应；点击左侧「生成完整加工尺寸表」即可输出逐级物理加工参数。`
          : effectiveView3dMode === 'blueprint'
            ? '上方已实时预览 2D 制板工程蓝图与右侧本征模响应；点击左侧「生成完整加工尺寸表」即可输出完整尺寸表。'
            : '上方已实时预览单个谐振单元的 3D 结构与混合材料本征模响应；点击左侧「生成完整加工尺寸表」即可输出整机物理尺寸。'}
      </div>
    )
  }

  return (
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
              onClick={onRunDimension}
              className="rf-btn sm acc"
            >
              {loading ? '重算中...' : '立即重算'}
            </button>
          )}
          <button type="button" onClick={onToggleRawJson} className="rf-btn sm ghost">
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
                        <span
                          className="ml-1.5 rf-mono text-[10px]"
                          style={{ color: 'var(--t3)' }}
                        >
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
            <caption className="text-left px-2 py-1.5 font-semibold">
              SIW 腔体尺寸与中心坐标（mm）
            </caption>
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
            <caption className="text-left px-2 py-1.5 font-semibold">
              SIW 耦合窗口与开槽（mm）
            </caption>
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
                  <td>
                    {aperture.i || 'S'}–{aperture.j === Number(result.order) + 1 ? 'L' : aperture.j}
                  </td>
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
                        W_L={Number(st.w_ind_mm ?? 0).toFixed(3)} / W_C=
                        {Number(st.w_cap_mm ?? 0).toFixed(2)}
                      </td>
                      <td className="n">
                        L_L={Number(st.l_ind_mm ?? 0).toFixed(2)} + L_C=
                        {Number(st.l_cap_mm ?? 0).toFixed(2)}
                      </td>
                      <td>
                        L={Number(st.l_eq_nh ?? 0).toFixed(2)} nH · C=
                        {Number(st.c_eq_pf ?? 0).toFixed(2)} pF · 孔 Ø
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
                        α={Number(st.angle_deg ?? 60).toFixed(1)}° · C=
                        {Number(st.c_eq_pf ?? 0).toFixed(2)} pF · f_tz≈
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
                        W_n={Number(st.w_neck_mm ?? 0).toFixed(3)} / W_p=
                        {Number(st.w_patch_mm ?? st.width_mm ?? 0).toFixed(2)}
                      </td>
                      <td className="n">
                        L_n={Number(st.l_neck_mm ?? 0).toFixed(2)} + L_p=
                        {Number(st.l_patch_mm ?? st.length_mm ?? 0).toFixed(2)}
                      </td>
                      <td>
                        Z={Number(st.z_ohm ?? 0).toFixed(1)} Ω · C=
                        {Number(st.c_eq_pf ?? 0).toFixed(2)} pF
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
                        L={Number(st.l_eq_nh ?? 0).toFixed(2)} nH · f_SRF≈
                        {Number(st.f_srf_mhz ?? 0).toFixed(0)} MHz
                      </td>
                    </tr>
                  )
                }
                return (
                  <tr key={idx}>
                    <td>
                      {role === 'inductor' ? `L${num}` : role === 'capacitor' ? `C${num}` : `S${num}`}
                    </td>
                    <td>
                      {role === 'inductor'
                        ? '高阻感性线'
                        : role === 'capacitor'
                          ? '低阻容性贴片'
                          : '微带节段'}
                    </td>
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
                {(
                  result.sections as Array<{
                    index: number
                    role: string
                    g_value: number
                    z_ohm: number
                    width_mm: number
                    length_mm: number
                    er_eff: number
                  }>
                ).map((sec, idx) => (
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
                ))}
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
              {(
                result.irises as Array<{
                  index: number
                  k_over_z0: number
                  aperture_width_mm: number
                  cavity_length_mm: number | null
                }>
              ).map((ir, idx) => (
                <tr key={ir.index ?? idx}>
                  <td className="rf-mono" style={{ color: 'var(--t1)' }}>
                    Iris #{ir.index ?? idx + 1}
                  </td>
                  <td className="n">{ir.k_over_z0?.toFixed(5)}</td>
                  <td className="n font-semibold" style={{ color: 'var(--ac-tx)' }}>
                    {ir.aperture_width_mm?.toFixed(4)}
                  </td>
                  <td className="n" style={{ color: 'var(--ok)' }}>
                    {typeof ir.cavity_length_mm === 'number'
                      ? ir.cavity_length_mm.toFixed(4)
                      : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {showRawJson && (
        <pre
          className="max-h-[300px] overflow-auto rounded-lg p-3 rf-mono text-[11px]"
          style={{ background: 'var(--s0)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
        >
          {formatDimensionRawJson(result)}
        </pre>
      )}
    </div>
  )
}
