import type { EChartsOption } from 'echarts'
import type { MonteCarloData } from '../../types/filter'
import type {
  CavityDesignConfig,
  FilterWorkbenchState,
} from '../../store/filterStore/types'
import { EChartBox } from '../EChartBox'
import { NumericInput, ScrubNumericField } from '../NumericInput'
import type { CncToleranceData } from './reliabilityHelpers'

export interface McInspectorSectionProps {
  isCoaxial: boolean
  effectiveMcMode: 'cnc002' | 'matrix_gauss'
  setMcPerturbMode: (mode: 'cnc002' | 'matrix_gauss') => void
  numSamples: number
  setNumSamples: (n: number) => void
  freqTolMhz: number
  setFreqTolMhz: (n: number) => void
  couplingTolPct: number
  setCouplingTolPct: (n: number) => void
  seed: number
  setSeed: (n: number) => void
  cavityConfig: CavityDesignConfig
  cncTolBusy: boolean
  isAnalyzing: boolean
  hasActiveMatrix: boolean
  isMatrixlessLpf: boolean
  runPhysicalCncTolerance: () => Promise<CncToleranceData | null>
  cncTolData: CncToleranceData | null
  setCavityConfig: FilterWorkbenchState['setCavityConfig']
  notify: FilterWorkbenchState['notify']
  monteCarlo: MonteCarloData | null
  specReturnLossDb: number
  setSpec: FilterWorkbenchState['setSpec']
  synthesize: FilterWorkbenchState['synthesize']
}

/** Left inspector section for Monte Carlo yield + coaxial CNC ±0.02mm cross-link. */
export function McInspectorSection({
  isCoaxial,
  effectiveMcMode,
  setMcPerturbMode,
  numSamples,
  setNumSamples,
  freqTolMhz,
  setFreqTolMhz,
  couplingTolPct,
  setCouplingTolPct,
  seed,
  setSeed,
  cavityConfig,
  cncTolBusy,
  isAnalyzing,
  hasActiveMatrix,
  isMatrixlessLpf,
  runPhysicalCncTolerance,
  cncTolData,
  setCavityConfig,
  notify,
  monteCarlo,
  specReturnLossDb,
  setSpec,
  synthesize,
}: McInspectorSectionProps) {
  return (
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
              const nextRl = Number(Math.min(26, specReturnLossDb + 2).toFixed(1))
              setSpec({ return_loss_db: nextRl })
              void synthesize().then((ok) => {
                if (!ok) return
                notify(
                  'success',
                  `已将目标 RL 提升至 ${nextRl} dB 并重新综合`,
                  '通过留出更高回损设计裕量改善公差量产直通率',
                )
              })
            }}
            className="rf-btn sm acc w-full justify-center mt-2"
            title="提升目标回损设计裕量 +2 dB 并回写阶段 ① 重新综合"
          >
            ↑ 良率偏低：提升目标 RL (+2 dB) 至阶段①
          </button>
        )}
      </div>
    </div>
  )
}

export interface McSummaryStripProps {
  monteCarlo: MonteCarloData | null
  isCoaxial: boolean
  effectiveMcMode: 'cnc002' | 'matrix_gauss'
  cncTolData: CncToleranceData | null
}

/** Right-stage KPI strip for the Monte Carlo / CNC tolerance sub-mode. */
export function McSummaryStrip({
  monteCarlo,
  isCoaxial,
  effectiveMcMode,
  cncTolData,
}: McSummaryStripProps) {
  if (!(monteCarlo || (isCoaxial && effectiveMcMode === 'cnc002' && cncTolData))) return null
  return (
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
  )
}

export interface McChartBodyProps {
  monteCarlo: MonteCarloData | null
  mcOption: EChartsOption
}

/** Right-stage chart/placeholder body for the Monte Carlo sub-mode. */
export function McChartBody({ monteCarlo, mcOption }: McChartBodyProps) {
  return monteCarlo ? (
    <EChartBox key="mc" option={mcOption} />
  ) : (
    <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
      在左侧配置公差并点击「运行良率分析」计算 P05/P50/P95 包络与制造良率
    </div>
  )
}
