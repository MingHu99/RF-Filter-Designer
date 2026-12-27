import type { EChartsOption } from 'echarts'
import type { PowerHandlingData } from '../../types/filter'
import type {
  CavityDesignConfig,
  FilterWorkbenchState,
} from '../../store/filterStore/types'
import { EChartBox } from '../EChartBox'
import type { TopDielClearanceMeta, WaveguidePowerDims } from './reliabilityHelpers'

export interface PowerInspectorSectionProps {
  specUnloadedQ: number | number[] | null
  gasPressureKpa: number
  setGasPressureKpa: (kpa: number) => void
  isCoaxial: boolean
  isWaveguide: boolean
  liveMinScrewGap: number
  topDielClearanceMeta: TopDielClearanceMeta | null
  cavityConfig: CavityDesignConfig
  powerHandling: PowerHandlingData | null
  waveguidePowerDims: WaveguidePowerDims
  effectivePowerZOhm: number
  setCavityConfig: FilterWorkbenchState['setCavityConfig']
  notify: FilterWorkbenchState['notify']
}

/** Left inspector section for power handling / stored-energy analysis. */
export function PowerInspectorSection({
  specUnloadedQ,
  gasPressureKpa,
  setGasPressureKpa,
  isCoaxial,
  isWaveguide,
  liveMinScrewGap,
  topDielClearanceMeta,
  cavityConfig,
  powerHandling,
  waveguidePowerDims,
  effectivePowerZOhm,
  setCavityConfig,
  notify,
}: PowerInspectorSectionProps) {
  return (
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
  )
}

export interface PowerSummaryStripProps {
  gasPressureKpa: number
  powerHandling: PowerHandlingData | null
  liveBreakdownPower: { cwWatts: number; pulseKw: number; effGapMm: number }
  topDielClearanceMeta: TopDielClearanceMeta | null
  liveMinScrewGap: number
  isCoaxial: boolean
  isWaveguide: boolean
  waveguidePowerDims: WaveguidePowerDims
  cavityConfig: CavityDesignConfig
  effectivePowerGapMm: number
  effectivePowerZOhm: number
  maxStoredEnergy: number | null
}

/** Right-stage KPI strip for the power-handling sub-mode. */
export function PowerSummaryStrip({
  gasPressureKpa,
  powerHandling,
  liveBreakdownPower,
  topDielClearanceMeta,
  liveMinScrewGap,
  isCoaxial,
  isWaveguide,
  waveguidePowerDims,
  cavityConfig,
  effectivePowerGapMm,
  effectivePowerZOhm,
  maxStoredEnergy,
}: PowerSummaryStripProps) {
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
}

export interface PowerChartBodyProps {
  powerHandling: PowerHandlingData | null
  powerOption: EChartsOption
}

/** Right-stage chart/placeholder body for the power-handling sub-mode. */
export function PowerChartBody({ powerHandling, powerOption }: PowerChartBodyProps) {
  return powerHandling ? (
    <EChartBox key="power" option={powerOption} />
  ) : (
    <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
      点击左侧「计算峰值电压 / 储能」识别高功率击穿瓶颈腔体
    </div>
  )
}
