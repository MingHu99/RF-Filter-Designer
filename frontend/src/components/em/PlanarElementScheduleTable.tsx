import { memo } from 'react'
import type { PlanarSiwSynthTelemetry } from './PlanarSiwStudioCard'

export interface PlanarElementScheduleTableProps {
  synthData: PlanarSiwSynthTelemetry | null
  className?: string
}

function fmtNum(val: unknown, digits = 3, fallback = '—'): string {
  if (val === null || val === undefined || val === '') return fallback
  const n = Number(val)
  return Number.isFinite(n) ? n.toFixed(digits) : fallback
}

function isFinitePositive(val: unknown): boolean {
  if (val === null || val === undefined || val === '') return false
  const n = Number(val)
  return Number.isFinite(n) && n > 0
}

function isFiniteVal(val: unknown): boolean {
  if (val === null || val === undefined || val === '') return false
  return Number.isFinite(Number(val))
}

/**
 * Scrollable single-source physical dimensions & equivalent LC element schedule table.
 * Mounted inside the Stage ② Planar left viewport tab (`3D 实体 | 2D 工程图 | 尺寸表`)
 * so it consumes zero vertical budget above the 3D/chart stage.
 */
export const PlanarElementScheduleTable = memo(function PlanarElementScheduleTable({
  synthData,
  className = 'h-full w-full',
}: PlanarElementScheduleTableProps) {
  const hasStages = Boolean(synthData?.stages && synthData.stages.length > 0)
  const hasResonators = Boolean(
    synthData?.resonator_lengths_mm && synthData.resonator_lengths_mm.length > 0,
  )
  const hasSiwCavities = Boolean(synthData?.cavities && synthData.cavities.length > 0)

  if (!synthData || (!hasStages && !hasResonators && !hasSiwCavities)) {
    return (
      <div
        className={`flex items-center justify-center p-4 text-xs rf-mono ${className}`}
        style={{ color: 'var(--t3)' }}
      >
        请先完成物理综合以生成单元尺寸与等效 LC 明细表
      </div>
    )
  }

  return (
    <div className={`overflow-auto p-2 ${className}`} style={{ background: 'var(--s0)' }}>
      <table className="rf-tbl w-full text-[10.5px] rf-mono">
        <thead>
          <tr>
            <th className="text-left">单元</th>
            <th className="text-left">结构类型</th>
            <th className="text-right">宽 / 内径 (mm)</th>
            <th className="text-right">长 / 外径 (mm)</th>
            <th className="text-left">等效 LC / 耦合与特征参数</th>
          </tr>
        </thead>
        <tbody>
          {hasSiwCavities ? (
            <>
              {synthData.feed && (
                <tr>
                  <td>Feed</td>
                  <td>
                    {synthData.feed.feed_type === 'gcpw_taper'
                      ? 'SIW GCPW 渐变过渡'
                      : synthData.feed.feed_type === 'coax_probe'
                        ? 'SIW 底部同轴探针'
                        : 'SIW 微带渐变过渡'}
                  </td>
                  <td className="text-right">
                    {synthData.feed.feed_type === 'coax_probe'
                      ? `Øp=${fmtNum(synthData.feed.probe_diameter_mm, 3)} / Øa=${fmtNum(synthData.feed.antipad_diameter_mm, 2)}`
                      : `W50=${fmtNum(synthData.feed.feed_width_mm, 3)} / Wt=${fmtNum(synthData.feed.taper_width_mm, 3)}`}
                  </td>
                  <td className="text-right">
                    {synthData.feed.feed_type === 'coax_probe'
                      ? `inset=${fmtNum(synthData.feed.probe_inset_mm, 3)}`
                      : `L50=${fmtNum(synthData.feed.feed_length_mm, 2)} / Lt=${fmtNum(synthData.feed.taper_length_mm, 2)}`}
                  </td>
                  <td>
                    Z0={fmtNum(synthData.feed.z0_ohm ?? 50, 1)} Ω · 金属化过孔 Ø
                    {fmtNum(synthData.via_diameter_mm, 2)} mm / 节距 p=
                    {fmtNum(synthData.via_pitch_mm, 2)} mm
                    {isFinitePositive(synthData.feed.cpw_gap_mm)
                      ? ` · CPW 缝 ${fmtNum(synthData.feed.cpw_gap_mm, 3)} mm`
                      : ''}
                  </td>
                </tr>
              )}
              {(synthData.cavities ?? []).map((cav) => {
                const shapeLabel =
                  synthData.cavity_shape === 'circular'
                    ? 'SIW 圆形腔 (TM010)'
                    : synthData.cavity_shape === 'hexagonal'
                      ? 'SIW 六边形腔'
                      : 'SIW 矩形腔 (TE101)'
                return (
                  <tr key={`siw-cav-${cav.index}`}>
                    <td>C{cav.index}</td>
                    <td>{shapeLabel}</td>
                    <td className="text-right">W_siw={fmtNum(cav.width_siw_mm, 3)}</td>
                    <td className="text-right">L_siw={fmtNum(cav.length_siw_mm, 3)}</td>
                    <td>
                      等效口径 {fmtNum(cav.effective_dim_mm, 3)} mm · 孔墙偏置{' '}
                      {fmtNum(cav.via_wall_offset_mm, 3)} mm · 孔 Ø
                      {fmtNum(synthData.via_diameter_mm, 2)} / p=
                      {fmtNum(synthData.via_pitch_mm, 2)} mm
                    </td>
                  </tr>
                )
              })}
              {(synthData.apertures ?? []).map((ap, idx) => {
                const cavCount = synthData.cavities?.length ?? 0
                const pairTag =
                  ap.i === 0
                    ? `S-${ap.j}`
                    : ap.j > cavCount
                      ? `${ap.i}-L`
                      : `W${ap.i}${ap.j}`
                const kindLabel =
                  ap.kind === 'io_iris'
                    ? '输入/输出膜片窗'
                    : ap.kind === 'cross_slot'
                      ? '负交叉耦合缝'
                      : ap.kind === 'cross_iris'
                        ? '交叉耦合窗'
                        : '级间感性耦合窗'
                const isSlot = ap.kind === 'cross_slot'
                return (
                  <tr key={`siw-ap-${idx}`}>
                    <td>{pairTag}</td>
                    <td>{kindLabel}</td>
                    <td className="text-right">
                      {isSlot
                        ? `Ws=${fmtNum(ap.slot_width_mm, 3)}`
                        : `W_iris=${fmtNum(ap.aperture_width_mm, 3)}`}
                    </td>
                    <td className="text-right">
                      {isSlot ? `Ls=${fmtNum(ap.slot_length_mm, 3)}` : '—'}
                    </td>
                    <td>
                      M[{ap.i},{ap.j}]={fmtNum(ap.m_ij, 4)}
                      {isFinitePositive(synthData.lambda_g_mm)
                        ? ` · λg=${fmtNum(synthData.lambda_g_mm, 2)} mm`
                        : ''}
                    </td>
                  </tr>
                )
              })}
            </>
          ) : hasStages
            ? synthData.stages!.map((st, idx) => {
                const role = String(st.role ?? 'section')
                const rawNum = Number(st.index)
                const num = Number.isFinite(rawNum) ? rawNum : idx + 1
                if (role === 'stub_lc_resonator') {
                  return (
                    <tr key={idx}>
                      <td>R{num}</td>
                      <td>支节 LC 谐振器</td>
                      <td className="text-right">
                        W_L={fmtNum(st.w_ind_mm, 3)} / W_C={fmtNum(st.w_cap_mm, 2)}
                      </td>
                      <td className="text-right">
                        L_L={fmtNum(st.l_ind_mm, 2)} + L_C={fmtNum(st.l_cap_mm, 2)}
                      </td>
                      <td>
                        L={fmtNum(st.l_eq_nh, 2)} nH · C={fmtNum(st.c_eq_pf, 2)} pF · 孔 Ø
                        {fmtNum(st.via_d_mm, 2)}
                        {isFiniteVal(st.gap_next_mm) ? ` · g=${fmtNum(st.gap_next_mm, 3)} mm` : ''}
                      </td>
                    </tr>
                  )
                }
                if (role === 'radial_capacitor') {
                  return (
                    <tr key={idx}>
                      <td>C{num}</td>
                      <td>{st.butterfly === false ? '单侧扇形电容' : '蝴蝶双扇形电容'}</td>
                      <td className="text-right">r_i={fmtNum(st.r_inner_mm, 3)}</td>
                      <td className="text-right">r_o={fmtNum(st.r_outer_mm, 3)}</td>
                      <td>
                        α={fmtNum(st.angle_deg ?? 60, 1)}° · C={fmtNum(st.c_eq_pf, 2)} pF · 阻带零点 f_tz≈
                        {fmtNum(st.f_tz_mhz, 0)} MHz
                      </td>
                    </tr>
                  )
                }
                if (role === 't_stub_capacitor') {
                  return (
                    <tr key={idx}>
                      <td>C{num}</td>
                      <td>T 形支节电容</td>
                      <td className="text-right">
                        Wn={fmtNum(st.w_neck_mm, 2)} / Wp={fmtNum(st.w_patch_mm, 2)}
                      </td>
                      <td className="text-right">
                        Ln={fmtNum(st.l_neck_mm, 2)} / Lp={fmtNum(st.l_patch_mm, 2)}
                      </td>
                      <td>
                        Z_p={fmtNum(st.z_ohm ?? 22, 1)} Ω · C={fmtNum(st.c_eq_pf, 2)} pF · 阻带零点 f_tz≈
                        {fmtNum(st.f_tz_mhz, 0)} MHz
                      </td>
                    </tr>
                  )
                }
                if (role === 'loop_inductor') {
                  return (
                    <tr key={idx}>
                      <td>L{num}</td>
                      <td>{st.shape === 'square' ? '方形环形电感' : '八角环形电感'}</td>
                      <td className="text-right">W={fmtNum(st.width_mm, 3)}</td>
                      <td className="text-right">D_out={fmtNum(st.d_out_mm, 3)}</td>
                      <td>
                        D_in={fmtNum(st.d_in_mm, 2)} mm · L={fmtNum(st.l_eq_nh, 2)} nH · f_SRF≈
                        {fmtNum(st.f_srf_mhz, 0)} MHz
                      </td>
                    </tr>
                  )
                }
                return (
                  <tr key={idx}>
                    <td>{role === 'inductor' ? `L${num}` : role === 'capacitor' ? `C${num}` : `S${num}`}</td>
                    <td>{role === 'inductor' ? '高阻感性线' : role === 'capacitor' ? '低阻容性贴片' : '平行耦合节'}</td>
                    <td className="text-right">{fmtNum(st.width_mm, 3)}</td>
                    <td className="text-right">{fmtNum(st.length_mm, 3)}</td>
                    <td>
                      {[
                        isFiniteVal(st.z_ohm) ? `Z=${fmtNum(st.z_ohm, 1)} Ω` : null,
                        isFiniteVal(st.l_eq_nh) ? `L=${fmtNum(st.l_eq_nh, 2)} nH` : null,
                        isFiniteVal(st.c_eq_pf) ? `C=${fmtNum(st.c_eq_pf, 2)} pF` : null,
                        isFiniteVal(st.gap_mm) ? `耦合缝 g=${fmtNum(st.gap_mm, 3)} mm` : null,
                      ]
                        .filter(Boolean)
                        .join(' · ') || '—'}
                    </td>
                  </tr>
                )
              })
            : (synthData.resonator_lengths_mm ?? []).map((len, idx) => (
                <tr key={idx}>
                  <td>R{idx + 1}</td>
                  <td>微带谐振单元</td>
                  <td className="text-right">
                    {fmtNum(synthData.resonator_width_mm ?? synthData.feed_width_mm, 3)}
                  </td>
                  <td className="text-right">{fmtNum(len, 3)}</td>
                  <td>
                    {synthData.coupling_gaps_mm && idx < synthData.coupling_gaps_mm.length
                      ? `级间耦合缝 g${idx + 1}${idx + 2}=${fmtNum(synthData.coupling_gaps_mm[idx], 3)} mm`
                      : isFinitePositive(synthData.ground_via_diameter_mm)
                        ? `接地过孔 Ø${fmtNum(synthData.ground_via_diameter_mm, 2)} mm`
                        : synthData.feed_mode === 'coupled'
                          ? isFinitePositive(synthData.io_coupled_gap_out_mm)
                            ? `末级端耦臂输出 g_out=${fmtNum(synthData.io_coupled_gap_out_mm, 3)} mm`
                            : '末级端耦臂输出'
                          : '末级抽头输出'}
                  </td>
                </tr>
              ))}
        </tbody>
      </table>
    </div>
  )
})
