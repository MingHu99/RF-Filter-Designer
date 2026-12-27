import type { Dispatch, SetStateAction } from 'react'
import type { CmeResponseData } from '../../types/filter'
import type { CavityDesignConfig } from '../../store/filterStore/types'
import {
  type CmeFilterFamily,
  formatSignedNumber,
  resolveIsoPitchMm,
} from './cmeHelpers'

export interface CmeScrewDiagnosticsTableProps {
  result: CmeResponseData
  filterFamily: CmeFilterFamily
  isCoaxFamily: boolean
  selectedCavities: number[]
  setSelectedCavities: Dispatch<SetStateAction<number[]>>
  selectableIndices: number[]
  allSelectableChecked: boolean
  hoveredResonatorIdx: number | null
  setHoveredResonatorIdx: (idx: number | null) => void
  cavityConfig: CavityDesignConfig
}

/** V4/V6 diagnostic table: per-cavity detuning, extracted/ideal Mii and screw-turn guidance. */
export function CmeScrewDiagnosticsTable({
  result,
  filterFamily,
  isCoaxFamily,
  selectedCavities,
  setSelectedCavities,
  selectableIndices,
  allSelectableChecked,
  hoveredResonatorIdx,
  setHoveredResonatorIdx,
  cavityConfig,
}: CmeScrewDiagnosticsTableProps) {
  return (
    <div className="rf-panel">
      <div className="rf-ph">
        <b>
          {filterFamily === 'coaxial_cavity'
            ? '诊断表 · 当前螺钉 → 推荐螺钉（含公制圈数换算）'
            : filterFamily === 'waveguide_iris'
              ? '诊断表 · 波导腔体失谐 Δf 与腔长/膜片修正建议'
              : filterFamily === 'siw_cavity'
                ? '诊断表 · SIW 腔体频偏 Δf 与无螺钉改版修寸建议'
                : filterFamily === 'planar_lpf'
                  ? '诊断表 · 平面低通频偏参考（非谐振结构）'
                  : '诊断表 · 微带谐振器频偏 Δf 与无螺钉改版修寸建议'}
        </b>
        <span className="text-[10.5px]" style={{ color: 'var(--t3)' }}>
          {filterFamily === 'coaxial_cavity'
            ? '悬停行 ⇄ 3D 腔体 ⇄ 螺钉刻度'
            : filterFamily === 'waveguide_iris'
              ? '结合各腔 Δf 与耦合误差 ΔM 调整波导腔长及膜片窗宽'
              : filterFamily === 'planar_lpf'
                ? '请使用阶段 ③ 宽带 ASM 修正低通高低阻节/支节尺寸'
                : '请结合下方 Rev2 平面/SIW 改版修寸卡生成精确 µm 级修改量'}
        </span>
        <div className="flex-1" />
        {filterFamily === 'coaxial_cavity' &&
          result.resonator_detunings[0]?.screw_sensitivity_mhz_per_mm != null && (
            <span className="rf-tag cy rf-mono">
              ≈ {result.resonator_detunings[0].screw_sensitivity_mhz_per_mm.toFixed(1)} MHz/mm
            </span>
          )}
      </div>

      <div className="overflow-x-auto">
        <table className={`rf-tbl ${isCoaxFamily ? 'min-w-[780px]' : 'min-w-[560px]'}`}>
          <thead>
            <tr>
              {isCoaxFamily && (
                <th className="w-7">
                  <input
                    type="checkbox"
                    checked={allSelectableChecked}
                    onChange={(e) =>
                      setSelectedCavities(e.target.checked ? selectableIndices : [])
                    }
                    className="accent-cyan-500 cursor-pointer"
                    title="全选 / 取消全选可回写腔体"
                  />
                </th>
              )}
              <th>{isCoaxFamily || filterFamily === 'waveguide_iris' || filterFamily === 'siw_cavity' ? '腔' : '谐振器'}</th>
              <th className="n">理想 Mii</th>
              <th className="n">提取 Mii</th>
              <th className="n">Δf (MHz)</th>
              <th className="n">Qu</th>
              {isCoaxFamily && (
                <>
                  <th className="n">当前 (mm)</th>
                  <th className="n">推荐 (mm)</th>
                </>
              )}
              <th>
                {filterFamily === 'coaxial_cavity'
                  ? '调谐建议（公制圈数 + mm）'
                  : filterFamily === 'waveguide_iris'
                    ? '波导腔长 / 膜片修正方向'
                    : '无螺钉物理改版方向'}
              </th>
            </tr>
          </thead>
          <tbody>
            {result.resonator_detunings.map((d) => {
              const isCoax = isCoaxFamily
              const ok = Math.abs(d.delta_freq_mhz) <= 0.5
              const hasMm = d.recommended_screw_delta_mm != null && d.recommended_screw_depth_mm != null
              const deltaMm = d.recommended_screw_delta_mm ?? 0
              const targetMm = d.recommended_screw_depth_mm ?? 0
              const curMm = d.current_screw_depth_mm
              const checked = selectedCavities.includes(d.index)
              const isHovered = hoveredResonatorIdx === d.index
              const cavDiamMm =
                cavityConfig.tuningScrewDiametersByCavity?.[d.index] ??
                cavityConfig.tuningScrewDiameterMm
              const iso = resolveIsoPitchMm(cavDiamMm)
              const absTurns = Math.abs(deltaMm) / iso.pitchMm
              return (
                <tr
                  key={d.label}
                  onMouseEnter={() => setHoveredResonatorIdx(d.index)}
                  onMouseLeave={() => setHoveredResonatorIdx(null)}
                  className={`${isHovered ? 'hl' : ''} ${isCoax && !checked && hasMm ? 'opacity-65' : ''}`}
                >
                  {isCoax && (
                    <td>
                      <input
                        type="checkbox"
                        disabled={!hasMm}
                        checked={checked}
                        title={!hasMm ? '当前腔体无可用螺钉深度建议' : '勾选/取消勾选参与回写'}
                        onChange={(e) => {
                          setSelectedCavities((prev) =>
                            e.target.checked
                              ? [...prev, d.index]
                              : prev.filter((x) => x !== d.index),
                          )
                        }}
                        className="accent-cyan-500 cursor-pointer disabled:opacity-30"
                      />
                    </td>
                  )}
                  <td className="font-semibold" style={{ color: 'var(--t0)' }}>
                    {d.label}
                  </td>
                  <td className="n" style={{ color: 'var(--t3)' }}>
                    {d.ideal_mii.toFixed(4)}
                  </td>
                  <td className="n" style={{ color: 'var(--t1)' }}>
                    {d.extracted_mii.toFixed(4)}
                  </td>
                  <td
                    className="n font-semibold"
                    style={{
                      color: ok ? 'var(--ok)' : Math.abs(d.delta_freq_mhz) <= 5 ? 'var(--wa)' : 'var(--er)',
                    }}
                  >
                    {formatSignedNumber(d.delta_freq_mhz, 2)}
                  </td>
                  <td className="n" style={{ color: 'var(--t2)' }}>
                    {d.estimated_qu ? d.estimated_qu.toFixed(0) : '∞'}
                  </td>
                  {isCoax && (
                    <>
                      <td className="n" style={{ color: 'var(--t2)' }}>
                        {curMm != null ? curMm.toFixed(3) : '—'}
                      </td>
                      <td className="n font-semibold" style={{ color: 'var(--ac-tx)' }}>
                        {!hasMm
                          ? '—'
                          : ok
                            ? `${targetMm.toFixed(3)}`
                            : `${targetMm.toFixed(3)} (${formatSignedNumber(deltaMm, 2)})`}
                      </td>
                    </>
                  )}
                  <td className="text-[11px] rf-mono">
                    {ok ? (
                      <span className="font-sans" style={{ color: 'var(--ok)' }}>✓ 已对准</span>
                    ) : !isCoax ? (
                      <span className="font-sans" style={{ color: d.delta_freq_mhz > 0 ? 'var(--ac)' : 'var(--wa)' }}>
                        {filterFamily === 'waveguide_iris'
                          ? d.delta_freq_mhz > 0
                            ? '频偏偏高 → 加长波导腔体长度 / 调整膜片窗口'
                            : '频偏偏低 → 缩短波导腔体长度 / 调整膜片窗口'
                          : filterFamily === 'siw_cavity'
                            ? d.delta_freq_mhz > 0
                              ? '频偏偏高 → 加大 SIW 腔体尺寸'
                              : '频偏偏低 → 缩小 SIW 腔体尺寸'
                            : filterFamily === 'planar_lpf'
                              ? '平面低通非谐振结构 → 请通过阶段 ③ 宽带 ASM 修正节长/支节'
                              : d.delta_freq_mhz > 0
                                ? '频偏偏高 → 加长微带谐振线'
                                : '频偏偏低 → 缩短微带谐振线'}
                      </span>
                    ) : d.screw_limit_hit === 'max_depth' ? (
                      <span className="font-sans" style={{ color: 'var(--er)' }}>
                        达最大行程（偏高 {Math.abs(d.remaining_freq_mhz ?? 0).toFixed(0)} MHz，需加长杆）
                      </span>
                    ) : d.screw_limit_hit === 'min_depth' ? (
                      <span className="font-sans" style={{ color: 'var(--wa)' }}>
                        退至下限（偏低 {Math.abs(d.remaining_freq_mhz ?? 0).toFixed(0)} MHz，需缩短杆）
                      </span>
                    ) : hasMm && Math.abs(deltaMm) < 0.005 ? (
                      <span className="font-sans" style={{ color: 'var(--t2)' }}>
                        已接近目标（微调 &lt;0.01 mm · {iso.label}）
                      </span>
                    ) : (hasMm ? deltaMm >= 0 : d.delta_freq_mhz > 0) ? (
                      <span style={{ color: 'var(--t1)' }}>
                        顺时针旋入{' '}
                        <b style={{ color: 'var(--ac)' }}>
                          {hasMm ? `${absTurns.toFixed(2)} 圈` : '螺钉'}
                        </b>
                        {hasMm ? ` (${Math.abs(deltaMm).toFixed(2)} mm · ${iso.label})` : ''}
                      </span>
                    ) : (
                      <span style={{ color: 'var(--t1)' }}>
                        逆时针旋出{' '}
                        <b style={{ color: 'var(--wa)' }}>
                          {hasMm ? `${absTurns.toFixed(2)} 圈` : '螺钉'}
                        </b>
                        {hasMm ? ` (${Math.abs(deltaMm).toFixed(2)} mm · ${iso.label})` : ''}
                      </span>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
