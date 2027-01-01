import type { EChartsOption } from 'echarts'
import type { CavityThermalMaterial, ThermalDriftData } from '../../types/filter'
import type {
  CavityDesignConfig,
  FilterWorkbenchState,
} from '../../store/filterStore/types'
import { EChartBox } from '../EChartBox'
import { ScrubNumericField } from '../NumericInput'
import { formatDualMaterialLabel } from '../em/MaterialDualSwatch'

export interface ThermalInspectorSectionProps {
  isMixedStage3: boolean
  isSyncedToCavity: boolean
  cavityMaterial: CavityDesignConfig['material']
  resonatorMaterial: CavityDesignConfig['material']
  selectedMaterialId: string
  thermalMaterials: CavityThermalMaterial[]
  stage2MaterialLabel: string
  stage2CompositeCte: number
  cte: number
  tcr: number
  includeTcrLoss: boolean
  deltaTemp: number
  displayMaterial: CavityThermalMaterial
  isCoaxial: boolean
  isWaveguide: boolean
  isAnalyzing: boolean
  hasActiveMatrix: boolean
  isMatrixlessLpf: boolean
  thermalDrift: ThermalDriftData | null
  runThermalDriftCancellable: (
    cteVal: number,
    deltaTVal: number,
    opts?: { material_id?: string | null; tcr_per_c?: number },
  ) => Promise<void>
  userOverrodeMaterialRef: { current: boolean }
  setIsSyncedToCavity: (v: boolean) => void
  setSelectedMaterialId: (id: string) => void
  setCte: (v: number) => void
  setTcr: (v: number) => void
  setDeltaTemp: (v: number) => void
  setIncludeTcrLoss: (v: boolean) => void
  resyncMaterialToCavity: () => void
  handleMaterialChange: (matId: string) => void
  cavityConfig: CavityDesignConfig
  setCavityConfig: FilterWorkbenchState['setCavityConfig']
  setSpec: FilterWorkbenchState['setSpec']
  synthesize: FilterWorkbenchState['synthesize']
  notify: FilterWorkbenchState['notify']
  specCenterFreqMhz: number
  specBandwidthMhz: number
}

/** Left inspector section for thermal drift (CTE) material & temperature parameters. */
export function ThermalInspectorSection({
  isMixedStage3,
  isSyncedToCavity,
  cavityMaterial,
  resonatorMaterial,
  selectedMaterialId,
  thermalMaterials,
  stage2MaterialLabel,
  stage2CompositeCte,
  cte,
  tcr,
  includeTcrLoss,
  deltaTemp,
  displayMaterial,
  isCoaxial,
  isWaveguide,
  isAnalyzing,
  hasActiveMatrix,
  isMatrixlessLpf,
  thermalDrift,
  runThermalDriftCancellable,
  userOverrodeMaterialRef,
  setIsSyncedToCavity,
  setSelectedMaterialId,
  setCte,
  setTcr,
  setDeltaTemp,
  setIncludeTcrLoss,
  resyncMaterialToCavity,
  handleMaterialChange,
  cavityConfig,
  setCavityConfig,
  setSpec,
  synthesize,
  notify,
  specCenterFreqMhz,
  specBandwidthMhz,
}: ThermalInspectorSectionProps) {
  return (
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
            {isCoaxial && (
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
            )}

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
                  const nextPatch = isWaveguide
                    ? { material: target.material ?? cavityConfig.material }
                    : target
                  setCavityConfig(nextPatch)
                  setIsSyncedToCavity(true)
                  notify(
                    'success',
                    isWaveguide
                      ? `已将波导腔体材料写回阶段 ② (${nextPatch.material})`
                      : `已将推荐材料方案写回阶段 ② (${formatDualMaterialLabel(target.material ?? cavityConfig.material, target.resonatorMaterial ?? cavityConfig.resonatorMaterial)})`,
                  )
                }}
                className="rf-btn sm pri w-full justify-center"
                title={
                  isWaveguide
                    ? '将当前选中的波导腔体金属材料写回阶段 ②'
                    : '将当前选中的腔体/谐振杆/螺钉材料方案写回阶段 ② 物理结构'
                }
              >
                {isWaveguide ? '✓ 应用波导腔体材料至阶段 ②' : '✓ 应用当前材料组合至阶段 ②'}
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
            当前为 PCB / SIW 平面滤波器；如需调整板材 TCDk / CTE 温补方案，请直接在右侧「PCB / SIW 专属可靠性套件」中切换低漂移基材。
          </div>
        )}

        {thermalDrift && Math.abs(thermalDrift.freq_shift_mhz) >= 0.25 && (
          <button
            type="button"
            onClick={() => {
              const shift = thermalDrift.freq_shift_mhz
              const nextF0 = Number((specCenterFreqMhz - 0.5 * shift).toFixed(2))
              const nextBw = Number((specBandwidthMhz + Math.abs(shift)).toFixed(2))
              setSpec({ center_freq_mhz: nextF0, bandwidth_mhz: nextBw })
              void synthesize().then((ok) => {
                if (!ok) return
                notify(
                  'success',
                  `已按温漂 (${shift >= 0 ? '+' : ''}${shift.toFixed(2)} MHz) 预补偿阶段 ① 指标`,
                  `f₀ → ${nextF0} MHz，BW → ${nextBw} MHz 并已触发重新综合`,
                )
              })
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
  )
}

export interface ThermalSummaryStripProps {
  thermalDrift: ThermalDriftData | null
}

/** Right-stage KPI strip for the thermal-drift sub-mode. */
export function ThermalSummaryStrip({ thermalDrift }: ThermalSummaryStripProps) {
  if (!thermalDrift) return null
  return (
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
  )
}

export interface ThermalChartBodyProps {
  thermalDrift: ThermalDriftData | null
  thermalOption: EChartsOption
}

/** Right-stage chart/placeholder body for the thermal-drift sub-mode. */
export function ThermalChartBody({ thermalDrift, thermalOption }: ThermalChartBodyProps) {
  return thermalDrift ? (
    <EChartBox key="thermal" option={thermalOption} />
  ) : (
    <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
      在左侧选择材料与 ΔT 并点击「运行温漂仿真」评估 CTE 热漂移对回波损耗的影响
    </div>
  )
}
