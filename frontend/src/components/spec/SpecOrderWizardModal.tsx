import { useCallback, useEffect, useRef, useState } from 'react'
import { CheckCircle2, Plus, Sparkles, Trash2, Wand2, X } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { postJsonEnvelope } from '../../lib/apiClient'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import { useFilterStore } from '../../store/useFilterStore'
import type { TopologyKind } from '../../types/filter'
import { NumericInput } from '../NumericInput'

interface StopbandRow {
  freq_mhz: number
  freq_end_mhz?: number | null
  min_atten_db: number
}

interface WizardCandidate {
  order: number
  topology: string
  transmission_zeros: Array<{ real: number; imag: number }>
  all_specs_met: boolean
  stopband_met: boolean
  rl_met?: boolean
  gd_met: boolean
  worst_stopband_margin_db: number
  inband_rl_db: number
  inband_il_db: number
  passband_gd_variation_ns: number
  stopband_checks: Array<{
    freq_mhz: number
    freq_end_mhz?: number | null
    omega_norm: number
    required_atten_db: number
    achieved_atten_db: number
    margin_db: number
    passed: boolean
  }>
  rationale: string
}

interface WizardResponse {
  center_freq_mhz: number
  bandwidth_mhz: number
  return_loss_db: number
  chebyshev_baseline_order: number
  cavities_saved_vs_chebyshev: number
  all_specs_met: boolean
  recommended: WizardCandidate
  candidates: WizardCandidate[]
}

const VALID_TOPOLOGIES = new Set<string>([
  'inline',
  'folded',
  'ct',
  'cq',
  'box',
  'extended_box',
  'cul_de_sac',
  'custom',
])

function buildDefaultStopbandRows(f0: number, bw: number): StopbandRow[] {
  const safeF0 = Number.isFinite(f0) && f0 > 0 ? f0 : 2400
  const safeBw = Number.isFinite(bw) && bw > 0 ? bw : 100
  const lo = Number(Math.max(0.05, safeF0 - 1.2 * safeBw).toFixed(3))
  const hi = Number((safeF0 + 1.2 * safeBw).toFixed(3))
  return [
    { freq_mhz: lo, min_atten_db: 40 },
    { freq_mhz: hi, min_atten_db: 40 },
  ]
}

interface SpecOrderWizardModalProps {
  open: boolean
  onClose: () => void
}

export function SpecOrderWizardModal({ open, onClose }: SpecOrderWizardModalProps) {
  const { spec, setSpec, synthesize, notify } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      setSpec: s.setSpec,
      synthesize: s.synthesize,
      notify: s.notify,
    })),
  )

  const [f0, setF0] = useState(spec.center_freq_mhz)
  const [bw, setBw] = useState(spec.bandwidth_mhz)
  const [rl, setRl] = useState(spec.return_loss_db)
  const [maxOrder, setMaxOrder] = useState(10)
  const [allowTz, setAllowTz] = useState(true)
  const [useGdLimit, setUseGdLimit] = useState(false)
  const [maxGdNs, setMaxGdNs] = useState(6.0)
  const [rows, setRows] = useState<StopbandRow[]>(() =>
    buildDefaultStopbandRows(spec.center_freq_mhz, spec.bandwidth_mhz),
  )
  const [busy, setBusy] = useState(false)
  const [applying, setApplying] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [result, setResult] = useState<WizardResponse | null>(null)

  const prevOpenRef = useRef(false)
  const reqEpochRef = useRef(0)
  const reqAbortRef = useRef<AbortController | null>(null)
  const dialogRef = useRef<HTMLDivElement | null>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose
  const handleStableClose = useCallback(() => {
    onCloseRef.current()
  }, [])

  // Reset form & stale result ONLY on false -> true open transition (never on parent re-render!)
  useEffect(() => {
    if (open && !prevOpenRef.current) {
      reqAbortRef.current?.abort()
      reqEpochRef.current += 1
      setF0(spec.center_freq_mhz)
      setBw(spec.bandwidth_mhz)
      setRl(Math.max(6.5, Math.min(40, spec.return_loss_db)))
      setRows(buildDefaultStopbandRows(spec.center_freq_mhz, spec.bandwidth_mhz))
      setResult(null)
      setErr(null)
      setBusy(false)
    } else if (!open && prevOpenRef.current) {
      reqAbortRef.current?.abort()
      reqEpochRef.current += 1
    }
    prevOpenRef.current = open
  }, [open, spec.center_freq_mhz, spec.bandwidth_mhz, spec.return_loss_db])

  useEffect(() => () => reqAbortRef.current?.abort(), [])

  useDialogFocusTrap(open, dialogRef, handleStableClose)

  if (!open) return null

  const validPassband = Number.isFinite(f0) && f0 > 1.0 && Number.isFinite(bw) && bw > 0.1
  const validRl = Number.isFinite(rl) && rl > 6.0 && rl <= 40.0
  const lowpassOmega = (freq: number): number =>
    (f0 / Math.max(1e-9, bw)) * (freq / Math.max(1e-9, f0) - f0 / Math.max(1e-9, freq))
  const stopbandRowErrors = rows.map((r, idx) => {
    if (!Number.isFinite(r.freq_mhz) || r.freq_mhz <= 0) {
      return `阻带点 #${idx + 1} 频率必须为正数`
    }
    if (validPassband && Math.abs(lowpassOmega(r.freq_mhz)) <= 1.02) {
      return `阻带点 #${idx + 1} (${r.freq_mhz} MHz) 过近或落入通带内 (|Ω| ≤ 1.02)，请调整至通带外`
    }
    if (r.freq_end_mhz != null) {
      if (!Number.isFinite(r.freq_end_mhz) || r.freq_end_mhz <= r.freq_mhz) {
        return `阻带区间 #${idx + 1} 截止频率 f₂ 必须大于起始频率 f₁`
      }
      if (validPassband && Math.abs(lowpassOmega(r.freq_end_mhz)) <= 1.02) {
        return `阻带区间 #${idx + 1} 截止频率 (${r.freq_end_mhz} MHz) 落入通带内`
      }
      if (validPassband && r.freq_mhz < f0 && r.freq_end_mhz > f0) {
        return `阻带区间 #${idx + 1} 不可横跨中心通带，请拆分为低阻带与高阻带两条约束`
      }
    }
    if (!Number.isFinite(r.min_atten_db) || r.min_atten_db <= 0 || r.min_atten_db > 140) {
      return `阻带点 #${idx + 1} 抑制值必须在 (0, 140] dB 范围内`
    }
    return null
  })
  const firstStopbandError = stopbandRowErrors.find((e) => e !== null) ?? null

  const invalidateResult = () => {
    reqAbortRef.current?.abort()
    reqEpochRef.current += 1
    setBusy(false)
    if (result !== null) setResult(null)
  }

  const runRecommend = async () => {
    if (rows.length === 0) {
      setErr('请至少保留一条阻带抑制约束')
      return
    }
    if (!validPassband) {
      setErr('请输入有效的中心频率 f₀ (> 1 MHz) 与带宽 BW (> 0.1 MHz)')
      return
    }
    if (!validRl) {
      setErr('通带回波损耗 RL 必须在 (6, 40] dB 范围内')
      return
    }
    if (firstStopbandError) {
      setErr(firstStopbandError)
      return
    }
    reqAbortRef.current?.abort()
    const ctrl = new AbortController()
    reqAbortRef.current = ctrl
    const myEpoch = ++reqEpochRef.current
    setBusy(true)
    setErr(null)
    try {
      const safeMaxN = Number.isFinite(maxOrder) ? Math.max(2, Math.min(16, Math.round(maxOrder))) : 10
      const { data } = await postJsonEnvelope<WizardResponse>(
        '/api/v1/synth/recommend-spec',
        {
          center_freq_mhz: f0,
          bandwidth_mhz: bw,
          return_loss_db: rl,
          stopband_specs: rows.map((r) => ({
            freq_mhz: r.freq_mhz,
            ...(r.freq_end_mhz != null && r.freq_end_mhz > r.freq_mhz
              ? { freq_end_mhz: r.freq_end_mhz }
              : {}),
            min_atten_db: r.min_atten_db,
          })),
          max_gd_variation_ns: useGdLimit && Number.isFinite(maxGdNs) ? maxGdNs : null,
          unloaded_q: spec.unloaded_q ?? null,
          max_order: safeMaxN,
          allow_transmission_zeros: allowTz,
        },
        { signal: ctrl.signal, fallbackError: '指标反推计算失败', timeoutMs: 45_000 },
      )
      if (ctrl.signal.aborted || reqEpochRef.current !== myEpoch) return
      setResult(data)
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (reqEpochRef.current === myEpoch) {
        setErr(e instanceof Error ? e.message : String(e))
      }
    } finally {
      if (reqEpochRef.current === myEpoch) {
        setBusy(false)
      }
    }
  }

  const applyCandidate = async (cand: WizardCandidate) => {
    if (!result) return
    setApplying(true)
    setErr(null)
    try {
      const topo: TopologyKind = VALID_TOPOLOGIES.has(cand.topology)
        ? (cand.topology as TopologyKind)
        : 'folded'
      setSpec({
        filter_type: 'bandpass',
        order: cand.order,
        center_freq_mhz: result.center_freq_mhz,
        bandwidth_mhz: result.bandwidth_mhz,
        return_loss_db: result.return_loss_db,
        topology: topo,
        transmission_zeros: cand.transmission_zeros,
        prototype: 'generalized_chebyshev',
      })
      const ok = await synthesize()
      if (!ok) {
        const storeErr = useFilterStore.getState().error
        setErr(storeErr || '综合应用失败，请检查后端引擎连接或参数范围')
        return
      }
      const mismatch = useFilterStore.getState().topologyMismatch
      if (mismatch) {
        const realized = mismatch.realizedTopology.toUpperCase()
        notify(
          'warning',
          `已综合但目标 ${mismatch.requestedTopology.toUpperCase()} 未实现，已回退 ${realized}`,
          mismatch.warnings.join('；') || '请检查零点数量/阶数约束或采用回退拓扑',
        )
        onClose()
        return
      }
      notify(
        'success',
        `已应用推荐方案：N=${cand.order} ${topo.toUpperCase()} (${cand.transmission_zeros.length} TZs)`,
      )
      onClose()
    } finally {
      setApplying(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div
        className="fixed inset-0 backdrop-blur-[2px]"
        style={{ background: 'var(--s-backdrop)' }}
        onClick={onClose}
      />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label="指标智能反推阶数与群时延均衡向导"
        className="rf-glass-pop relative z-10 w-full max-w-3xl max-h-[85vh] rounded-xl overflow-hidden flex flex-col text-xs"
        style={{
          background: 'var(--s2)',
          border: '1px solid var(--ln3)',
          boxShadow: 'var(--shadow-lg)',
          color: 'var(--t0)',
        }}
      >
        <div
          className="px-4 py-2.5 flex items-center justify-between shrink-0"
          style={{ background: 'var(--s3)', borderBottom: '1px solid var(--ln)' }}
        >
          <div className="flex items-center gap-2 font-semibold">
            <Wand2 className="w-4 h-4" style={{ color: 'var(--ac)' }} />
            <span>指标反推阶数 · 传输零点与群时延均衡向导 (Spec-to-Order)</span>
          </div>
          <button type="button" onClick={onClose} className="rf-btn icon sm ghost" aria-label="关闭向导">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3 overflow-y-auto flex-1 min-h-0">
          {/* Passband & options */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <label className="space-y-1">
              <span className="text-[10.5px]" style={{ color: 'var(--t2)' }}>中心频率 f₀ (MHz)</span>
              <NumericInput
                min={0.1}
                max={300000}
                step={10}
                precision={3}
                value={f0}
                onChange={(v) => {
                  setF0(v)
                  invalidateResult()
                }}
                className="rf-inp w-full"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10.5px]" style={{ color: 'var(--t2)' }}>通带带宽 BW (MHz)</span>
              <NumericInput
                min={0.01}
                max={100000}
                step={5}
                precision={3}
                value={bw}
                onChange={(v) => {
                  setBw(v)
                  invalidateResult()
                }}
                className="rf-inp w-full"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10.5px]" style={{ color: 'var(--t2)' }}>通带回损 RL (dB)</span>
              <NumericInput
                min={6.5}
                max={40}
                step={0.5}
                precision={1}
                value={rl}
                onChange={(v) => {
                  setRl(v)
                  invalidateResult()
                }}
                className="rf-inp w-full"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[10.5px]" style={{ color: 'var(--t2)' }}>最大搜索阶数 N_max</span>
              <NumericInput
                min={2}
                max={16}
                step={1}
                integer
                value={maxOrder}
                onChange={(v) => {
                  setMaxOrder(v)
                  invalidateResult()
                }}
                className="rf-inp w-full"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={allowTz}
                onChange={(e) => {
                  setAllowTz(e.target.checked)
                  invalidateResult()
                }}
              />
              <span>允许交叉耦合传输零点 (CT/CQ/Folded)</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={useGdLimit}
                onChange={(e) => {
                  setUseGdLimit(e.target.checked)
                  invalidateResult()
                }}
              />
              <span>约束通带内 70% 群时延波动 ≤</span>
            </label>
            {useGdLimit && (
              <div className="inline-flex items-center gap-1">
                <NumericInput
                  step={0.5}
                  min={0.1}
                  max={10000}
                  precision={2}
                  value={maxGdNs}
                  onChange={(v) => {
                    setMaxGdNs(v)
                    invalidateResult()
                  }}
                  className="rf-inp sm w-20"
                />
                <span style={{ color: 'var(--t2)' }}>ns</span>
              </div>
            )}
          </div>

          {/* Stopband constraints table */}
          <div className="rounded-lg p-2.5 space-y-2" style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}>
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[11px]" style={{ color: 'var(--t1)' }}>
                阻带抑制约束点 (频率 MHz / 最小抑制 dB)
              </span>
              <button
                type="button"
                onClick={() => {
                  setRows((prev) => [
                    ...prev,
                    { freq_mhz: Number((f0 + 1.8 * bw).toFixed(3)), min_atten_db: 50 },
                  ])
                  invalidateResult()
                }}
                className="rf-btn sm ghost"
              >
                <Plus className="w-3 h-3" /> 添加约束点
              </button>
            </div>
            <div className="space-y-1.5">
              {rows.map((r, idx) => {
                const rowErr = stopbandRowErrors[idx]
                return (
                  <div key={idx} className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rf-mono text-[10px] w-7" style={{ color: rowErr ? 'var(--er)' : 'var(--t3)' }}>
                        #{idx + 1}
                      </span>
                      <NumericInput
                        min={0.01}
                        max={300000}
                        step={10}
                        precision={3}
                        value={r.freq_mhz}
                        onChange={(v) => {
                          setRows((prev) =>
                            prev.map((item, i) => (i === idx ? { ...item, freq_mhz: v } : item)),
                          )
                          invalidateResult()
                        }}
                        className="rf-inp sm w-24"
                      />
                      {r.freq_end_mhz != null ? (
                        <>
                          <span style={{ color: 'var(--t3)' }}>~</span>
                          <NumericInput
                            min={0.01}
                            max={300000}
                            step={10}
                            precision={3}
                            value={r.freq_end_mhz}
                            onChange={(v) => {
                              setRows((prev) =>
                                prev.map((item, i) =>
                                  i === idx ? { ...item, freq_end_mhz: v } : item,
                                ),
                              )
                              invalidateResult()
                            }}
                            className="rf-inp sm w-24"
                          />
                          <button
                            type="button"
                            onClick={() => {
                              setRows((prev) =>
                                prev.map((item, i) =>
                                  i === idx ? { ...item, freq_end_mhz: null } : item,
                                ),
                              )
                              invalidateResult()
                            }}
                            className="rf-btn sm ghost text-[10px]"
                            title="切换回单频点约束"
                          >
                            单点
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          onClick={() => {
                            const suggestedEnd =
                              r.freq_mhz < f0
                                ? Number(Math.max(r.freq_mhz + 10, f0 - 1.05 * bw).toFixed(2))
                                : Number((r.freq_mhz + Math.max(50, bw)).toFixed(2))
                            setRows((prev) =>
                              prev.map((item, i) =>
                                i === idx ? { ...item, freq_end_mhz: suggestedEnd } : item,
                              ),
                            )
                            invalidateResult()
                          }}
                          className="rf-btn sm ghost text-[10px]"
                          title="扩展为阻带频段区间 [f₁, f₂]，自动 11 点密扫排查传输零点回弹旁瓣"
                        >
                          +区间 f₂
                        </button>
                      )}
                      <span style={{ color: 'var(--t2)' }}>MHz · 抑制 ≥</span>
                      <NumericInput
                        min={1}
                        max={140}
                        step={5}
                        precision={1}
                        value={r.min_atten_db}
                        onChange={(v) => {
                          setRows((prev) =>
                            prev.map((item, i) =>
                              i === idx ? { ...item, min_atten_db: v } : item,
                            ),
                          )
                          invalidateResult()
                        }}
                        className="rf-inp sm w-20"
                      />
                      <span style={{ color: 'var(--t2)' }}>dB</span>
                      <button
                        type="button"
                        disabled={rows.length <= 1}
                        onClick={() => {
                          setRows((prev) => prev.filter((_, i) => i !== idx))
                          invalidateResult()
                        }}
                        className="rf-btn icon sm ghost ml-auto"
                        title="移除"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                    {rowErr && (
                      <div className="pl-10 text-[10.5px]" style={{ color: 'var(--er-tx)' }}>
                        {rowErr}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>

          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => void runRecommend()}
              disabled={busy || applying || firstStopbandError !== null}
              className="rf-btn pri"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {busy ? '正在搜索最优阶数与拓扑...' : '反推最优阶数与零点'}
            </button>
          </div>

          {err && <div className="rf-banner bad">{err}</div>}

          {result && (
            <div className="space-y-2.5">
              <div
                className="rounded-lg p-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]"
                style={{ background: 'var(--ac-s)', border: '1px solid var(--ac-l)' }}
              >
                <div>
                  纯切比雪夫理论阶数: <b>N={result.chebyshev_baseline_order}</b> ·
                  推荐方案: <b>N={result.recommended.order} ({result.recommended.topology.toUpperCase()})</b>
                  {result.all_specs_met && result.cavities_saved_vs_chebyshev > 0 && (
                    <span className="ml-2 font-semibold" style={{ color: 'var(--ok)' }}>
                      节省 {result.cavities_saved_vs_chebyshev} 节谐振腔！
                    </span>
                  )}
                </div>
                <span className="rf-mono text-[10.5px]" style={{ color: result.all_specs_met ? 'var(--ok)' : 'var(--wa)' }}>
                  {result.all_specs_met ? '全部指标达标' : '在 N_max 内给出最接近方案'}
                </span>
              </div>

              <div className="space-y-2">
                {result.candidates.map((cand, idx) => (
                  <div
                    key={`${cand.order}-${cand.topology}-${idx}`}
                    className="rounded-lg p-2.5 space-y-1.5"
                    style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 font-semibold">
                        <CheckCircle2
                          className="w-3.5 h-3.5"
                          style={{ color: cand.all_specs_met ? 'var(--ok)' : 'var(--wa)' }}
                        />
                        <span>
                          方案 {idx + 1}: N={cand.order} · {cand.topology.toUpperCase()}
                        </span>
                        {idx === 0 && <span className="rf-tag cy">推荐</span>}
                      </div>
                      <button
                        type="button"
                        disabled={applying || busy}
                        onClick={() => void applyCandidate(cand)}
                        className="rf-btn sm pri"
                      >
                        {applying ? '应用中...' : '一键应用并综合'}
                      </button>
                    </div>
                    <div className="text-[10.5px]" style={{ color: 'var(--t2)' }}>
                      {cand.rationale}
                    </div>
                    <div className="rf-mono text-[10.5px] flex flex-wrap gap-3">
                      <span>回损 RL: <b>{cand.inband_rl_db} dB</b></span>
                      <span>插损 IL: <b>{cand.inband_il_db} dB</b></span>
                      <span>70% 群时延波动: <b>{cand.passband_gd_variation_ns} ns</b></span>
                      <span>
                        最紧阻带余量:{' '}
                        <b style={{ color: cand.worst_stopband_margin_db >= 0 ? 'var(--ok)' : 'var(--wa)' }}>
                          {cand.worst_stopband_margin_db >= 0 ? '+' : ''}
                          {cand.worst_stopband_margin_db} dB
                        </b>
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
