import { useEffect, useRef, useState } from 'react'
import { ChevronDown, ChevronRight, Flame, Loader2, Play, ShieldAlert, Thermometer, X } from 'lucide-react'
import { postJsonEnvelope } from '../../lib/apiClient'
import {
  isPcbOrSiwFilterKind,
  isPlanarLpfKind,
  resolveEffectivePlanarFreqs,
} from '../../lib/payloads/planarAndWaveguidePayload'
import { useFilterStore } from '../../store/useFilterStore'
import { NumericInput } from '../NumericInput'

interface PcbRelData {
  thermal_drift: {
    substrate_name: string
    tcdk_ppm_per_c: number
    cte_xy_ppm_per_c: number
    total_freq_coeff_ppm_per_c: number
    total_drift_span_mhz: number
    cte_only_span_mhz: number
    drift_pct_of_bw: number
    status: string
    alternatives: Array<{
      preset_id: string
      name: string
      er: number
      tan_d?: number
      tcdk_ppm_per_c: number
      total_drift_mhz: number
      drift_pct_of_bw: number
    }>
  }
  process_yield: {
    yield_pct: number
    rl_p05_db: number
    rl_p50_db: number
    il_p95_db: number
    variance_attribution_pct: Record<string, number>
    dominant_killer: string
    recommendation: string
  }
  power_handling: {
    peak_voltage_v: number
    peak_e_field_v_per_mm: number
    e_field_limit_v_per_mm: number
    e_safety_factor: number
    max_safe_cw_power_w: number
    limiting_mechanism: string
    estimated_temp_rise_c: number
    status: string
  }
}

function formatPcbStatus(raw: string): { label: string; tagClass: string } {
  const norm = raw.trim().toLowerCase()
  if (norm === 'ok' || norm === 'pass' || norm === 'passed' || norm === 'safe' || norm === 'good') {
    return { label: '通过', tagClass: 'ok' }
  }
  if (norm === 'marginal') return { label: '临界', tagClass: 'am' }
  if (norm === 'warn' || norm === 'warning' || norm === 'caution') return { label: '告警', tagClass: 'am' }
  if (norm === 'critical') return { label: '严重超限', tagClass: 'er' }
  if (norm === 'fail' || norm === 'failed' || norm === 'error' || norm === 'danger') {
    return { label: '未通过', tagClass: 'er' }
  }
  return { label: raw, tagClass: 'cy' }
}

export function PcbReliabilitySection({ defaultExpanded = false }: { defaultExpanded?: boolean } = {}) {
  const spec = useFilterStore((s) => s.spec)
  const cfg = useFilterStore((s) => s.cavityConfig)
  const activeMatrix = useFilterStore((s) => s.activeMatrix)
  const goldenResult = useFilterStore((s) => s.goldenResult)
  const setCavityConfig = useFilterStore((s) => s.setCavityConfig)
  const clearStageStale = useFilterStore((s) => s.clearStageStale)
  const notify = useFilterStore((s) => s.notify)

  const [etchTolUm, setEtchTolUm] = useState(15)
  const [drillTolUm, setDrillTolUm] = useState(25)
  const [hTolPct, setHTolPct] = useState(5)
  const [inputPowerW, setInputPowerW] = useState(10)
  const [targetRlDb, setTargetRlDb] = useState(16)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [data, setData] = useState<PcbRelData | null>(null)
  const [lastRunTolSig, setLastRunTolSig] = useState<string | null>(null)
  const [expanded, setExpanded] = useState(defaultExpanded)
  const abortRef = useRef<AbortController | null>(null)
  const epochRef = useRef(0)

  useEffect(() => {
    if (defaultExpanded) setExpanded(true)
  }, [defaultExpanded])

  const mat = activeMatrix || goldenResult?.matrix || null
  const isLpf = isPlanarLpfKind(cfg.filterKind)
  const goalsSig = JSON.stringify(cfg.planarRejectionGoals ?? [])
  const unloadedQSig = Array.isArray(spec.unloaded_q)
    ? spec.unloaded_q.map((v) => (Number.isFinite(v) ? v.toFixed(1) : 'NaN')).join(',')
    : String(spec.unloaded_q ?? 'inf')
  const tolSig = `${etchTolUm}|${drillTolUm}|${hTolPct}|${targetRlDb}|${inputPowerW}`
  const isTolStale = Boolean(data && lastRunTolSig !== null && lastRunTolSig !== tolSig)

  const rangeValidationErr =
    !Number.isFinite(spec.order) || spec.order < 2 || spec.order > 16
      ? `PCB / SIW 可靠性评估要求滤波器阶数 2 ≤ N ≤ 16（当前 N=${spec.order}）`
      : !Number.isFinite(spec.return_loss_db) ||
          spec.return_loss_db <= 5 ||
          spec.return_loss_db > 45
        ? `PCB / SIW 可靠性评估要求回波损耗 5 < RL ≤ 45 dB（当前 ${spec.return_loss_db} dB）`
        : null

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  // Invalidate stale reliability outputs whenever the physical filter or laminate changes
  useEffect(() => {
    abortRef.current?.abort()
    epochRef.current += 1
    setBusy(false)
    setData(null)
    setLastRunTolSig(null)
    setErr(null)
  }, [
    cfg.filterKind,
    cfg.substratePreset,
    cfg.substrateEr,
    cfg.substrateTanD,
    cfg.substrateHeightMm,
    cfg.copperThicknessMm,
    cfg.pcbMinGapMm,
    cfg.z0Ohm,
    cfg.roughnessRqUm,
    cfg.lpfZHighOhm,
    cfg.lpfZLowOhm,
    cfg.radialAngleDeg,
    cfg.radialButterfly,
    cfg.spiralShape,
    spec.filter_type,
    spec.order,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.return_loss_db,
    unloadedQSig,
    goalsSig,
    mat,
  ])

  if (!isPcbOrSiwFilterKind(cfg.filterKind)) return null

  const { centerFreqMhz: effFreqMhz, bandwidthMhz: effBwMhz } = resolveEffectivePlanarFreqs(
    spec,
    cfg.filterKind,
  )

  const runAnalysis = async () => {
    setExpanded(true)
    if (rangeValidationErr) {
      setErr(rangeValidationErr)
      return
    }
    if (!mat && !isLpf) {
      setErr('请先完成阶段 ① 耦合矩阵综合。')
      return
    }
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    const reqEpoch = ++epochRef.current
    const runTolSig = tolSig
    setBusy(true)
    setErr(null)
    try {
      const { data: resData } = await postJsonEnvelope<PcbRelData>(
        '/api/v1/analyze/pcb-reliability',
        {
          filter_kind: cfg.filterKind,
          matrix: isLpf ? undefined : mat,
          order: spec.order,
          return_loss_db: spec.return_loss_db,
          lpf_z_high_ohm: cfg.lpfZHighOhm,
          lpf_z_low_ohm: cfg.lpfZLowOhm,
          radial_angle_deg: cfg.radialAngleDeg,
          radial_butterfly: cfg.radialButterfly,
          spiral_shape: cfg.spiralShape,
          center_freq_mhz: effFreqMhz,
          bandwidth_mhz: effBwMhz,
          substrate_preset: cfg.substratePreset,
          er: cfg.substrateEr,
          tan_d: cfg.substrateTanD,
          height_mm: cfg.substrateHeightMm,
          copper_thickness_mm: cfg.copperThicknessMm,
          roughness_rq_um: cfg.roughnessRqUm,
          min_gap_mm: cfg.pcbMinGapMm,
          unloaded_q: (() => {
            const q = spec.unloaded_q
            if (typeof q === 'number' && q > 10) return q
            if (Array.isArray(q) && q.length > 0) {
              const vals = q.filter((v) => typeof v === 'number' && Number.isFinite(v) && v > 10)
              if (vals.length > 0) {
                // Harmonic mean: total resonator insertion loss sums 1/Q_i
                const invSum = vals.reduce((acc, v) => acc + 1 / v, 0)
                return vals.length / invSum
              }
            }
            return undefined
          })(),
          etch_tol_um: etchTolUm,
          h_tol_pct: hTolPct,
          drill_tol_um: drillTolUm,
          target_rl_db: targetRlDb,
          z0_ohm: cfg.z0Ohm,
          input_power_w: inputPowerW,
          ...(isLpf && cfg.planarRejectionGoals?.length
            ? {
                rejection_goals: cfg.planarRejectionGoals.map((g) => ({
                  freq_mhz: g.freqMhz,
                  freq_end_mhz: g.freqEndMhz && g.freqEndMhz > g.freqMhz ? g.freqEndMhz : null,
                  min_rejection_db: g.minRejectionDb,
                })),
              }
            : {}),
        },
        { signal: controller.signal, fallbackError: 'PCB/SIW 可靠性评估失败', timeoutMs: 60_000 },
      )
      if (controller.signal.aborted || reqEpoch !== epochRef.current) return
      setData(resData)
      setLastRunTolSig(runTolSig)
      clearStageStale('analysis')
    } catch (e) {
      if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (reqEpoch !== epochRef.current) return
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (reqEpoch === epochRef.current) {
        setBusy(false)
      }
    }
  }

  return (
    <div
      className="rounded-lg p-2.5 space-y-2 text-[11px] shrink-0"
      style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="font-semibold flex items-center gap-1.5 cursor-pointer text-left"
          style={{ color: 'var(--t0)' }}
          aria-expanded={expanded}
        >
          {expanded ? (
            <ChevronDown className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t2)' }} />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t2)' }} />
          )}
          <Thermometer className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
          <span>PCB / SIW 专属可靠性套件：板材 TCDk 温漂 + 蚀刻/Δεr/钻偏直通率 + 击穿功率</span>
          {data && !expanded && (
            <span className={`rf-tag ${isTolStale ? 'am' : 'ok'} rf-mono ml-1`}>
              直通 {data.process_yield.yield_pct.toFixed(0)}% · CW {data.power_handling.max_safe_cw_power_w}W
            </span>
          )}
          {isTolStale && (
            <span
              className="rf-tag am ml-1"
              title="公差、目标 RL 或输入功率已调整，当前结果为上次计算快照，请重新运行刷新"
            >
              公差已变更 · 待重算
            </span>
          )}
        </button>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="rf-btn sm ghost"
          >
            {expanded ? '收起' : '参数'}
          </button>
          <button
            type="button"
            onClick={runAnalysis}
            disabled={busy || Boolean(rangeValidationErr)}
            title={rangeValidationErr ?? '运行 PCB / SIW 板材温漂、工艺良率与击穿功率评估'}
            className="rf-btn sm pri"
          >
            {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
            {busy ? '评估中...' : '运行 PCB / SIW 可靠性'}
          </button>
          {busy && (
            <button
              type="button"
              onClick={() => {
                epochRef.current += 1
                abortRef.current?.abort()
                abortRef.current = null
                setBusy(false)
              }}
              className="rf-btn sm danger"
              title="取消正在运行的 PCB / SIW 可靠性计算"
            >
              <X className="w-3 h-3" /> 取消
            </button>
          )}
        </div>
      </div>

      {expanded && (
        <>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-2 items-end">
        <div className="space-y-0.5">
          <label className="block text-[10px]" style={{ color: 'var(--t2)' }}>侧蚀公差 ±µm</label>
          <NumericInput value={etchTolUm} onChange={setEtchTolUm} min={1} max={80} step={1} className="rf-inp w-full" />
        </div>
        <div className="space-y-0.5">
          <label className="block text-[10px]" style={{ color: 'var(--t2)' }}>钻偏公差 ±µm</label>
          <NumericInput value={drillTolUm} onChange={setDrillTolUm} min={2} max={100} step={5} className="rf-inp w-full" />
        </div>
        <div className="space-y-0.5">
          <label className="block text-[10px]" style={{ color: 'var(--t2)' }}>板厚公差 ±%</label>
          <NumericInput value={hTolPct} onChange={setHTolPct} min={1} max={15} step={1} className="rf-inp w-full" />
        </div>
        <div className="space-y-0.5">
          <label className="block text-[10px]" style={{ color: 'var(--t2)' }}>目标直通 RL (dB)</label>
          <NumericInput value={targetRlDb} onChange={setTargetRlDb} min={10} max={28} step={1} className="rf-inp w-full" />
        </div>
        <div className="space-y-0.5">
          <label className="block text-[10px]" style={{ color: 'var(--t2)' }}>输入功率 (W)</label>
          <NumericInput value={inputPowerW} onChange={setInputPowerW} min={0.1} max={500} step={1} className="rf-inp w-full" />
        </div>
      </div>

      {rangeValidationErr && <div className="rf-banner warn">{rangeValidationErr}</div>}
      {err && err !== rangeValidationErr && <div className="rf-banner bad">{err}</div>}

      {data && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-2.5 pt-1">
          {/* Thermal TCDk */}
          <div className="rounded p-2.5 space-y-1.5" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
            <div className="font-semibold flex items-center justify-between">
              <span className="flex items-center gap-1"><Thermometer className="w-3 h-3" /> TCDk + CTE 温漂 (-40~+85°C)</span>
              {(() => {
                const st = formatPcbStatus(data.thermal_drift.status)
                return <span className={`rf-tag ${st.tagClass}`}>{st.label}</span>
              })()}
            </div>
            <div className="rf-mono text-[10.5px] space-y-0.5" style={{ color: 'var(--t1)' }}>
              <div>总频漂: <b>{data.thermal_drift.total_drift_span_mhz} MHz</b> ({data.thermal_drift.drift_pct_of_bw}% BW)</div>
              <div style={{ color: 'var(--t2)' }}>
                仅算金属 CTE: {data.thermal_drift.cte_only_span_mhz} MHz · TCDk={data.thermal_drift.tcdk_ppm_per_c} ppm/°C
              </div>
            </div>
            {data.thermal_drift.alternatives.length > 0 && (
              <div
                className="text-[10px] pt-1.5 border-t flex flex-wrap items-center justify-between gap-1.5"
                style={{ borderColor: 'var(--ln)', color: 'var(--t2)' }}
              >
                <span>
                  低漂移推荐板材: <b style={{ color: 'var(--t0)' }}>{data.thermal_drift.alternatives[0].name}</b> (
                  {data.thermal_drift.alternatives[0].total_drift_mhz} MHz)
                </span>
                <button
                  type="button"
                  onClick={() => {
                    const alt = data.thermal_drift.alternatives[0]
                    setCavityConfig({
                      substratePreset: alt.preset_id,
                      substrateEr: alt.er,
                      ...(typeof alt.tan_d === 'number' && Number.isFinite(alt.tan_d) && alt.tan_d > 0
                        ? { substrateTanD: alt.tan_d }
                        : {}),
                    })
                    notify(
                      'success',
                      `已切换基板为 ${alt.name} (εr=${alt.er}${typeof alt.tan_d === 'number' ? `, tanδ=${alt.tan_d}` : ''})`,
                      '阶段 ② 物理尺寸与阶段 ⑤ 可靠性将自动同步该低漂移板材',
                    )
                  }}
                  className="rf-btn sm acc shrink-0"
                  title="一键将推荐低漂移高频板材写回阶段 ②"
                >
                  应用至阶段②
                </button>
              </div>
            )}
          </div>

          {/* Monte Carlo Process Yield */}
          <div className="rounded p-2.5 space-y-1.5" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
            <div className="font-semibold flex items-center justify-between">
              <span className="flex items-center gap-1"><ShieldAlert className="w-3 h-3" /> 无螺钉直通良率</span>
              <span
                className="rf-mono text-xs font-bold"
                style={{
                  color:
                    data.process_yield.yield_pct >= 90
                      ? 'var(--ok)'
                      : data.process_yield.yield_pct >= 70
                        ? 'var(--wa)'
                        : 'var(--er)',
                }}
              >
                {data.process_yield.yield_pct.toFixed(1)}%
              </span>
            </div>
            <div className="rf-mono text-[10.5px]" style={{ color: 'var(--t1)' }}>
              RL P5/P50: {data.process_yield.rl_p05_db} / {data.process_yield.rl_p50_db} dB · IL P95: {data.process_yield.il_p95_db} dB
            </div>
            <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
              方差归因: Δεr {data.process_yield.variance_attribution_pct.er_tol}% · 侧蚀 {data.process_yield.variance_attribution_pct.etch_tol}% · 板厚 {data.process_yield.variance_attribution_pct.thickness_tol}% · 钻偏 {data.process_yield.variance_attribution_pct.drill_tol}%
            </div>
            <div className="text-[10px] leading-snug" style={{ color: 'var(--t1)' }}>
              {data.process_yield.recommendation}
            </div>
          </div>

          {/* Power Handling */}
          <div className="rounded p-2.5 space-y-1.5" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
            <div className="font-semibold flex items-center justify-between">
              <span className="flex items-center gap-1"><Flame className="w-3 h-3" /> 击穿功率与温升</span>
              {(() => {
                const st = formatPcbStatus(data.power_handling.status)
                return <span className={`rf-tag ${st.tagClass}`}>{st.label}</span>
              })()}
            </div>
            <div className="rf-mono text-[10.5px] space-y-0.5" style={{ color: 'var(--t1)' }}>
              <div>最大安全 CW: <b>{data.power_handling.max_safe_cw_power_w} W</b> (裕度 {data.power_handling.e_safety_factor}×)</div>
              <div>峰值场强: {data.power_handling.peak_e_field_v_per_mm} / {data.power_handling.e_field_limit_v_per_mm} V/mm</div>
              <div>稳态温升: +{data.power_handling.estimated_temp_rise_c} °C</div>
            </div>
            <div className="text-[10px]" style={{ color: 'var(--t2)' }}>{data.power_handling.limiting_mechanism}</div>
          </div>
        </div>
      )}
        </>
      )}
    </div>
  )
}
