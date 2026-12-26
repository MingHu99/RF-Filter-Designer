import { useEffect, useRef, useState } from 'react'
import { Plus, Sparkles, Square, Target, X } from 'lucide-react'
import { extractApiError } from '../../lib/apiClient'
import {
  isPlanarLpfKind,
  resolveEffectivePlanarFreqs,
} from '../../lib/payloads/planarAndWaveguidePayload'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import type { PlanarRejectionGoal } from '../../store/cavityInvariants'
import { useFilterStore } from '../../store/useFilterStore'
import type { TopologyKind } from '../../types/filter'
import { NumericInput } from '../NumericInput'
import type { PlanarGoalOptOverlay } from './PlanarSiwStudioCard'

export interface PlanarGoalOptDrawerProps {
  open: boolean
  onClose: () => void
  refMatrix: number[][] | null
  optResult: PlanarGoalOptOverlay | null
  onOptResult: (res: PlanarGoalOptOverlay | null) => void
}

function buildDefaultGoals(isLpf: boolean, effFreqMhz: number, effBwMhz: number): PlanarRejectionGoal[] {
  if (isLpf) {
    return [
      {
        id: 'g_h2',
        freqMhz: Math.max(10, Math.round(effFreqMhz * 2)),
        freqEndMhz: null,
        minRejectionDb: 45,
      },
    ]
  }
  return [
    {
      id: 'g_lo',
      freqMhz: Math.max(10, Math.round(effFreqMhz - 1.5 * effBwMhz)),
      freqEndMhz: null,
      minRejectionDb: 45,
    },
    {
      id: 'g_hi',
      freqMhz: Math.max(10, Math.round(effFreqMhz + 1.5 * effBwMhz)),
      freqEndMhz: null,
      minRejectionDb: 45,
    },
  ]
}

/**
 * Right-docked slide-over drawer inside the Stage ② Planar response chart pane.
 * Zero vertical compression of the 3D/chart stage, with AbortController + request epoch
 * race protection, prototype='generalized_chebyshev' auto-sync for finite TZs, and RL gate display.
 */
export function PlanarGoalOptDrawer({
  open,
  onClose,
  refMatrix,
  optResult,
  onOptResult,
}: PlanarGoalOptDrawerProps) {
  const spec = useFilterStore((s) => s.spec)
  const setSpec = useFilterStore((s) => s.setSpec)
  const synthesize = useFilterStore((s) => s.synthesize)
  const cfg = useFilterStore((s) => s.cavityConfig)
  const setCavityConfig = useFilterStore((s) => s.setCavityConfig)

  const isLpfKind = isPlanarLpfKind(cfg.filterKind)
  const { centerFreqMhz: effFreqMhz, bandwidthMhz: effBwMhz } = resolveEffectivePlanarFreqs(
    spec,
    cfg.filterKind,
  )

  const [draftGoals, setDraftGoals] = useState<PlanarRejectionGoal[]>(() =>
    isLpfKind && cfg.planarRejectionGoals?.length
      ? cfg.planarRejectionGoals
      : buildDefaultGoals(isLpfKind, effFreqMhz, effBwMhz),
  )
  const [optBusy, setOptBusy] = useState(false)
  const [optErr, setOptErr] = useState<string | null>(null)
  const [limitNotice, setLimitNotice] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const drawerRef = useRef<HTMLDivElement | null>(null)
  const epochRef = useRef(0)
  const prevKindRef = useRef(cfg.filterKind)
  const preOptSpecRef = useRef<{
    order: number
    topology: TopologyKind
    transmission_zeros: typeof spec.transmission_zeros
    prototype: typeof spec.prototype
  } | null>(null)
  const storedGoalsSig = JSON.stringify(cfg.planarRejectionGoals ?? [])
  const lastSyncedGoalsSigRef = useRef(storedGoalsSig)
  const designSig = [
    cfg.filterKind,
    spec.order,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.return_loss_db,
    cfg.substratePreset,
    cfg.substrateEr,
    cfg.substrateHeightMm,
  ].join('|')
  const prevDesignSigRef = useRef(designSig)

  useDialogFocusTrap(open, drawerRef, onClose)

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  // Sync draftGoals whenever persisted LPF goals change externally (e.g. project import or clear)
  useEffect(() => {
    if (lastSyncedGoalsSigRef.current === storedGoalsSig) return
    lastSyncedGoalsSigRef.current = storedGoalsSig
    if (isLpfKind && cfg.planarRejectionGoals?.length) {
      setDraftGoals(cfg.planarRejectionGoals)
    }
  }, [storedGoalsSig, isLpfKind, cfg.planarRejectionGoals])

  // Cancel any in-flight optimization & clear stale overlay whenever filterKind, spec, or substrate changes
  useEffect(() => {
    if (prevDesignSigRef.current === designSig) return
    const prevWasLpf = isPlanarLpfKind(prevKindRef.current)
    const kindChanged = prevKindRef.current !== cfg.filterKind
    prevKindRef.current = cfg.filterKind
    prevDesignSigRef.current = designSig
    preOptSpecRef.current = null
    abortRef.current?.abort()
    epochRef.current += 1
    setOptBusy(false)
    setOptErr(null)
    onOptResult(null)
    if (kindChanged && prevWasLpf !== isLpfKind) {
      setDraftGoals(
        isLpfKind && cfg.planarRejectionGoals?.length
          ? cfg.planarRejectionGoals
          : buildDefaultGoals(isLpfKind, effFreqMhz, effBwMhz),
      )
    }
  }, [designSig, cfg.filterKind, cfg.planarRejectionGoals, isLpfKind, effFreqMhz, effBwMhz, onOptResult])

  const addPresetGoal = (freqMhz: number, minRejectionDb: number) => {
    if (draftGoals.length >= 6) {
      setLimitNotice('最多支持 6 个阻带抑制目标，请先删除已有目标再添加。')
      return
    }
    setLimitNotice(null)
    const cleanF = Math.max(1, Math.round(freqMhz))
    setDraftGoals((prev) => [
      ...prev,
      {
        id: `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        freqMhz: cleanF,
        freqEndMhz: null,
        minRejectionDb,
      },
    ])
  }

  const hasInvalidBandRange = draftGoals.some(
    (g) => g.freqEndMhz != null && Number.isFinite(g.freqEndMhz) && g.freqEndMhz <= g.freqMhz,
  )

  const cancelGoalOptimize = () => {
    abortRef.current?.abort()
    abortRef.current = null
    epochRef.current += 1
    setOptBusy(false)
    setOptErr('已取消当前阻带目标优化任务')
  }

  const runGoalOptimize = async (orderOverride?: number) => {
    if (hasInvalidBandRange) {
      setOptErr('存在无效阻带区间：截止频点 f₂ 必须严格大于起始频点 f₁（留空表示单点陷波）')
      return
    }
    const validGoals = draftGoals.filter(
      (g) => Number.isFinite(g.freqMhz) && g.freqMhz > 0 && g.minRejectionDb > 0,
    )
    if (validGoals.length === 0) {
      setOptErr('请先添加至少 1 个阻带抑制频点或频段目标')
      return
    }
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    const reqEpoch = ++epochRef.current
    const reqKind = cfg.filterKind
    const targetOrder = orderOverride ?? spec.order
    setOptBusy(true)
    setOptErr(null)
    try {
      const payload = {
        filter_kind: reqKind,
        order: targetOrder,
        center_freq_mhz: effFreqMhz,
        bandwidth_mhz: isLpfKind ? Math.max(10, effFreqMhz * 0.2) : effBwMhz,
        return_loss_db: spec.return_loss_db,
        rejection_goals: validGoals.map((g) => ({
          freq_mhz: g.freqMhz,
          freq_end_mhz: g.freqEndMhz && g.freqEndMhz > g.freqMhz ? g.freqEndMhz : null,
          min_rejection_db: g.minRejectionDb,
        })),
        matrix: isLpfKind ? null : refMatrix,
        substrate_preset: cfg.substratePreset,
        er: cfg.substrateEr,
        tan_d: cfg.substrateTanD,
        height_mm: cfg.substrateHeightMm,
        copper_thickness_mm: cfg.copperThicknessMm,
        roughness_rq_um: cfg.roughnessRqUm,
        z0_ohm: cfg.z0Ohm,
        shield_enabled: cfg.shieldEnabled,
        shield_air_height_mm: cfg.shieldAirHeightMm,
        process_tier: cfg.pcbProcessTier,
        feed_mode: cfg.microstripFeedMode,
        min_gap_mm: cfg.pcbMinGapMm,
        lpf_z_high_ohm: cfg.lpfZHighOhm,
        lpf_z_low_ohm: cfg.lpfZLowOhm,
        radial_angle_deg: cfg.radialAngleDeg,
        radial_butterfly: cfg.radialButterfly,
        spiral_shape: cfg.spiralShape,
        stub_ind_z_ohm: cfg.stubIndZOhm,
        stub_cap_z_ohm: cfg.stubCapZOhm,
        ...(reqKind === 'siw_cavity'
          ? {
              siw_cavity_shape: cfg.siwCavityShape,
              siw_feed_type: cfg.siwFeedType,
              ...(cfg.siwViaDiameterMm !== null ? { via_diameter_mm: cfg.siwViaDiameterMm } : {}),
              ...(cfg.siwViaPitchMm !== null ? { via_pitch_mm: cfg.siwViaPitchMm } : {}),
            }
          : {}),
      }
      const res = await fetch('/api/v1/dimension/planar/optimize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      })
      const rawText = await res.text()
      if (controller.signal.aborted || reqEpoch !== epochRef.current) return
      let env: { ok?: boolean; data?: PlanarGoalOptOverlay; detail?: unknown; error?: unknown } | null = null
      try {
        env = rawText
          ? (JSON.parse(rawText) as {
              ok?: boolean
              data?: PlanarGoalOptOverlay
              detail?: unknown
              error?: unknown
            })
          : null
      } catch {
        env = null
      }
      if (!res.ok || !env?.ok || !env.data) {
        throw new Error(extractApiError(env, `目标优化失败 (HTTP ${res.status})`))
      }
      const data = env.data as PlanarGoalOptOverlay
      onOptResult(data)

      if (data.mode === 'lpf') {
        if (orderOverride && orderOverride !== spec.order) {
          if (preOptSpecRef.current === null) {
            preOptSpecRef.current = {
              order: spec.order,
              topology: spec.topology,
              transmission_zeros: spec.transmission_zeros.map((z) => ({ ...z })),
              prototype: spec.prototype,
            }
          }
          setSpec({ order: orderOverride })
        }
        // Only persist goals onto live CAD when passband RL stays healthy (never corrupt CAD with unusable 1dB RL)
        if (data.passband_rl_met !== false) {
          setCavityConfig({ planarRejectionGoals: validGoals })
        }
      } else {
        if (preOptSpecRef.current === null) {
          preOptSpecRef.current = {
            order: spec.order,
            topology: spec.topology,
            transmission_zeros: spec.transmission_zeros.map((z) => ({ ...z })),
            prototype: spec.prototype,
          }
        }
        const nextSpecPatch: Partial<typeof spec> = {}
        if (data.recommended_order && data.recommended_order !== spec.order) {
          nextSpecPatch.order = data.recommended_order
        }
        if (data.recommended_topology) {
          nextSpecPatch.topology = data.recommended_topology as TopologyKind
        }
        if (Array.isArray(data.recommended_tz_norm)) {
          nextSpecPatch.transmission_zeros = data.recommended_tz_norm
          // Finite transmission zeros require generalized_chebyshev (prevents 422 on chebyshev/butterworth)
          if (data.recommended_tz_norm.length > 0 && spec.prototype !== 'generalized_chebyshev') {
            nextSpecPatch.prototype = 'generalized_chebyshev'
          }
        }
        setSpec(nextSpecPatch)
        void synthesize()
      }
    } catch (e) {
      if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (reqEpoch !== epochRef.current) return
      setOptErr(e instanceof Error ? e.message : '目标抑制优化请求失败')
    } finally {
      if (reqEpoch === epochRef.current) setOptBusy(false)
    }
  }

  const clearGoalOptimization = () => {
    abortRef.current?.abort()
    epochRef.current += 1
    setOptBusy(false)
    setDraftGoals(buildDefaultGoals(isLpfKind, effFreqMhz, effBwMhz))
    setLimitNotice(null)
    setOptErr(null)
    onOptResult(null)
    if (cfg.planarRejectionGoals?.length) {
      setCavityConfig({ planarRejectionGoals: [] })
    }
    if (preOptSpecRef.current) {
      const prevSpec = preOptSpecRef.current
      preOptSpecRef.current = null
      setSpec({
        order: prevSpec.order,
        topology: prevSpec.topology,
        transmission_zeros: prevSpec.transmission_zeros.map((z) => ({ ...z })),
        prototype: prevSpec.prototype,
      })
      if (!isLpfKind) {
        void synthesize()
      }
    }
  }

  if (!open) return null

  return (
    <div
      ref={drawerRef}
      role="dialog"
      aria-modal="true"
      aria-label={isLpfKind ? '低通阻带抑制目标优化' : '带通阻带抑制目标优化'}
      className="rf-glass-pop absolute inset-y-0 right-0 z-20 w-full sm:w-[356px] max-w-full flex flex-col shadow-xl border-l"
      style={{ background: 'var(--s1)', borderColor: 'var(--ln2)' }}
    >
      <div
        className="flex items-center justify-between gap-2 px-2.5 py-1.5 border-b shrink-0"
        style={{ background: 'var(--s2)', borderColor: 'var(--ln)' }}
      >
        <div className="flex items-center gap-1.5 text-[11px] font-semibold" style={{ color: 'var(--t0)' }}>
          <Target className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
          <span>{isLpfKind ? '低通阻带抑制目标优化' : '带通阻带抑制目标优化'}</span>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rf-btn sm ghost icon"
          title="收起目标优化抽屉"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-2.5 text-[11px]">
        <div className="text-[10.5px] leading-relaxed" style={{ color: 'var(--t2)' }}>
          {isLpfKind
            ? '指定谐波或阻带抑制点，自动交错调谐支节零点与段长并同步 3D / 2D / Gerber。'
            : '指定阻带抑制点或区间，自动配置物理传输零点（SIW）或最小阶数 N 并同步耦合矩阵。'}
        </div>

        {/* Quick presets */}
        <div className="flex flex-wrap items-center gap-1">
          {isLpfKind ? (
            <>
              <button
                type="button"
                onClick={() => addPresetGoal(effFreqMhz * 2, 45)}
                className="rf-btn sm ghost"
              >
                + 2次谐波 ({Math.round(effFreqMhz * 2)}MHz)
              </button>
              <button
                type="button"
                onClick={() => addPresetGoal(effFreqMhz * 3, 40)}
                className="rf-btn sm ghost"
              >
                + 3次谐波 ({Math.round(effFreqMhz * 3)}MHz)
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                onClick={() => addPresetGoal(Math.max(10, effFreqMhz - 1.5 * effBwMhz), 45)}
                className="rf-btn sm ghost"
              >
                + 下阻带 ({Math.round(Math.max(10, effFreqMhz - 1.5 * effBwMhz))}MHz)
              </button>
              <button
                type="button"
                onClick={() => addPresetGoal(effFreqMhz + 1.5 * effBwMhz, 45)}
                className="rf-btn sm ghost"
              >
                + 上阻带 ({Math.round(effFreqMhz + 1.5 * effBwMhz)}MHz)
              </button>
            </>
          )}
          <button
            type="button"
            onClick={() =>
              addPresetGoal(isLpfKind ? effFreqMhz * 2.2 : effFreqMhz + 2.0 * effBwMhz, 40)
            }
            className="rf-btn sm"
          >
            <Plus className="h-3 w-3" /> 添加
          </button>
        </div>

        {/* Goal rows */}
        {limitNotice && <div className="rf-banner warn text-[10px]">{limitNotice}</div>}
        <div className="space-y-1.5">
          {draftGoals.map((g, idx) => {
            const invalidRange =
              g.freqEndMhz != null && Number.isFinite(g.freqEndMhz) && g.freqEndMhz <= g.freqMhz
            return (
              <div
                key={g.id}
                className="rounded p-1.5 space-y-1"
                style={{
                  background: 'var(--s0)',
                  border: `1px solid ${invalidRange ? 'var(--er)' : 'var(--ln)'}`,
                }}
              >
                <div className="flex items-center justify-between gap-1 text-[10px]">
                  <span className="rf-mono font-semibold" style={{ color: 'var(--t2)' }}>
                    目标 #{idx + 1} ({draftGoals.length}/6)
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setLimitNotice(null)
                      setDraftGoals((prev) => prev.filter((it) => it.id !== g.id))
                    }}
                    className="rf-btn sm ghost icon"
                    title="删除该抑制目标"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
                <div className="flex flex-wrap items-center gap-1.5 text-[10.5px]">
                  <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
                    f₁
                    <NumericInput
                      min={1}
                      max={300000}
                      step={50}
                      precision={1}
                      value={g.freqMhz}
                      onChange={(v) =>
                        setDraftGoals((prev) =>
                          prev.map((it) => (it.id === g.id ? { ...it, freqMhz: v } : it)),
                        )
                      }
                      className="rf-inp sm w-[70px] text-right rf-mono"
                    />
                  </label>
                  <label
                    className="inline-flex items-center gap-1"
                    style={{ color: invalidRange ? 'var(--er-tx)' : 'var(--t2)' }}
                    title="单点陷波无需 f₂；启用 f₂ 并填大于 f₁ 的频率表示整段阻带抑制"
                  >
                    ~ f₂
                    {g.freqEndMhz != null ? (
                      <span className="inline-flex items-center gap-0.5">
                        <NumericInput
                          min={1}
                          max={300000}
                          step={50}
                          precision={1}
                          placeholder="单点"
                          value={g.freqEndMhz}
                          onChange={(num) =>
                            setDraftGoals((prev) =>
                              prev.map((it) =>
                                it.id === g.id ? { ...it, freqEndMhz: num } : it,
                              ),
                            )
                          }
                          className={`rf-inp sm w-[68px] text-right rf-mono ${
                            invalidRange ? 'border-[var(--er)]' : ''
                          }`}
                        />
                        <button
                          type="button"
                          onClick={() =>
                            setDraftGoals((prev) =>
                              prev.map((it) =>
                                it.id === g.id ? { ...it, freqEndMhz: null } : it,
                              ),
                            )
                          }
                          className="rf-btn sm ghost icon"
                          title="清除 f₂ 切回单点陷波"
                        >
                          <X className="h-2.5 w-2.5" />
                        </button>
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() =>
                          setDraftGoals((prev) =>
                            prev.map((it) =>
                              it.id === g.id
                                ? {
                                    ...it,
                                    freqEndMhz: Math.min(
                                      300000,
                                      Math.round(it.freqMhz + Math.max(100, effBwMhz)),
                                    ),
                                  }
                                : it,
                            ),
                          )
                        }
                        className="rf-btn sm ghost h-[22px] px-1.5 text-[10px] rf-mono"
                        title="点击启用截止频点 f₂（切换为整段阻带抑制）"
                      >
                        单点 +f₂
                      </button>
                    )}
                  </label>
                  <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
                    ≥
                    <NumericInput
                      min={5}
                      max={100}
                      step={5}
                      precision={1}
                      value={g.minRejectionDb}
                      onChange={(v) =>
                        setDraftGoals((prev) =>
                          prev.map((it) => (it.id === g.id ? { ...it, minRejectionDb: v } : it)),
                        )
                      }
                      className="rf-inp sm w-[54px] text-right rf-mono"
                    />
                    <span>dB</span>
                  </label>
                </div>
                {invalidRange && (
                  <div className="text-[10px]" style={{ color: 'var(--er-tx)' }}>
                    ⚠ 截止频点 f₂ ({g.freqEndMhz} MHz) 必须大于起始频点 f₁ ({g.freqMhz} MHz)，否则请留空表示单点
                  </div>
                )}
              </div>
            )
          })}
        </div>

        {/* Actions */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            disabled={optBusy || draftGoals.length === 0 || hasInvalidBandRange}
            onClick={() => void runGoalOptimize()}
            className="rf-btn sm pri flex-1 justify-center"
          >
            <Sparkles className="h-3 w-3" />
            {optBusy ? '正在优化物理参数…' : '一键目标优化并应用'}
          </button>
          {optBusy ? (
            <button
              type="button"
              onClick={cancelGoalOptimize}
              className="rf-btn sm danger"
              title="中止当前正在运行的阻带目标优化请求"
            >
              <Square className="h-3 w-3 fill-current" /> 取消优化
            </button>
          ) : (
            <button
              type="button"
              onClick={clearGoalOptimization}
              className="rf-btn sm ghost"
            >
              重置
            </button>
          )}
        </div>

        {optErr && <div className="rf-banner bad text-[10.5px]">{optErr}</div>}

        {optResult && optResult.filter_kind === cfg.filterKind && (
          <div
            className="rounded p-2 space-y-1.5 text-[10.5px]"
            style={{
              background: 'var(--s0)',
              border: `1px solid ${optResult.all_goals_met ? 'var(--ok)' : 'var(--wa)'}`,
            }}
          >
            <div
              style={{ color: optResult.all_goals_met ? 'var(--ok-tx)' : 'var(--wa-tx)' }}
              className="font-medium leading-relaxed"
            >
              {optResult.summary}
            </div>
            <div className="flex flex-wrap items-center gap-1 rf-mono">
              <span
                className="px-1.5 py-0.5 rounded"
                style={{
                  background: optResult.passband_rl_met === false ? 'var(--er-s)' : 'var(--s2)',
                  color: optResult.passband_rl_met === false ? 'var(--er-tx)' : 'var(--t1)',
                }}
              >
                {optResult.passband_rl_met === false ? '✕ ' : '✓ '}
                通带RL: {optResult.before_inband_rl_db.toFixed(1)} → {optResult.after_inband_rl_db.toFixed(1)} dB
              </span>
              {optResult.goal_evals.map((ge, i) => (
                <span
                  key={i}
                  className="px-1.5 py-0.5 rounded"
                  style={{
                    background: ge.passed ? 'var(--ok-s)' : 'var(--wa-s)',
                    color: ge.passed ? 'var(--ok-tx)' : 'var(--wa-tx)',
                  }}
                >
                  {ge.passed ? '✓' : '⚠'}{' '}
                  {ge.freq_end_mhz
                    ? `${ge.freq_mhz.toFixed(0)}–${ge.freq_end_mhz.toFixed(0)}`
                    : ge.freq_mhz.toFixed(0)}{' '}
                  MHz: {ge.before_rejection_db.toFixed(1)} → {ge.after_rejection_db.toFixed(1)} dB
                </span>
              ))}
            </div>
            {optResult.suggested_order && !optResult.all_goals_met && (
              <button
                type="button"
                disabled={optBusy}
                onClick={() => void runGoalOptimize(optResult.suggested_order ?? undefined)}
                className="rf-btn sm acc w-full justify-center"
              >
                升至 N={optResult.suggested_order} 阶并重算
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
