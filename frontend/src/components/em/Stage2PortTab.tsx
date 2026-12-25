import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, Lock, Unlock, Wand2 } from 'lucide-react'
import {
  type CavityDesignConfig,
  type FeedthroughPreset,
  type PortMountFace,
  type TapConnectionStyle,
  useFilterStore,
} from '../../store/useFilterStore'
import { NumericInput } from '../NumericInput'
import {
  FEEDTHROUGH_PRESETS,
  type FeedthroughMetrics,
  type MatrixTargetsSummary,
  TAP_STYLES,
  type TapQeSweepData,
} from './emTypes'

/** Module-level persistence so portSyncLock survives Tab ①/②/③ unmounts per topology & order. */
const portSyncLockCache = new Map<string, boolean>()

export interface Stage2PortTabProps {
  cavityConfig: CavityDesignConfig
  setCavityConfig: (patch: Partial<CavityDesignConfig>) => void
  matrixTargets: MatrixTargetsSummary
  feedthroughMetrics: FeedthroughMetrics
  tapSweep: TapQeSweepData | null
  step2PreviewPort?: 'in' | 'out'
  setStep2PreviewPort: (port: 'in' | 'out') => void
  onViewPortSection: () => void
  setWizardStep: (step: 1 | 2 | 3 | 4 | 5) => void
}

export function Stage2PortTab({
  cavityConfig,
  setCavityConfig,
  matrixTargets,
  feedthroughMetrics,
  tapSweep,
  step2PreviewPort = 'in',
  setStep2PreviewPort,
  onViewPortSection,
  setWizardStep,
}: Stage2PortTabProps) {
  const specTopology = useFilterStore((s) => s.spec.topology)
  const specOrder = useFilterStore((s) => s.spec.order)
  const overrideTapHeights = useFilterStore((s) => s.emLiveTuneOverrides.overrideTapHeights)
  const setEmLiveTuneOverrides = useFilterStore((s) => s.setEmLiveTuneOverrides)

  const isSymmetricQe = Math.abs(matrixTargets.qeIn - matrixTargets.qeOut) < 1e-2
  const syncCacheKey = `${specTopology}|${specOrder}|${isSymmetricQe ? 'sym' : 'asym'}`
  const [portSyncLock, setPortSyncLockState] = useState<boolean>(
    () => portSyncLockCache.get(syncCacheKey) ?? isSymmetricQe,
  )
  const setPortSyncLock = (next: boolean | ((prev: boolean) => boolean)) => {
    setPortSyncLockState((prev) => {
      const resolved = typeof next === 'function' ? next(prev) : next
      portSyncLockCache.set(syncCacheKey, resolved)
      return resolved
    })
  }
  useEffect(() => {
    setPortSyncLockState(portSyncLockCache.get(syncCacheKey) ?? isSymmetricQe)
  }, [syncCacheKey, isSymmetricQe])

  const effTapInMm = overrideTapHeights?.[0] ?? cavityConfig.tapHeightInMm
  const effTapOutMm = overrideTapHeights?.[1] ?? cavityConfig.tapHeightOutMm

  const applyTapHeights = (nextIn: number | null, nextOut: number | null) => {
    const patch: Partial<CavityDesignConfig> = {}
    if (nextIn !== null) patch.tapHeightInMm = nextIn
    else if (overrideTapHeights !== null) patch.tapHeightInMm = effTapInMm
    if (nextOut !== null) patch.tapHeightOutMm = nextOut
    else if (overrideTapHeights !== null) patch.tapHeightOutMm = effTapOutMm
    setCavityConfig(patch)
    if (overrideTapHeights !== null) {
      setEmLiveTuneOverrides({ overrideTapHeights: null })
    }
  }

  // Shared [min, max, step] ranges for all 4 paired slider + NumericInput groups (P1-11)
  const isMmW = cavityConfig.cavityHeightMm < 5 || cavityConfig.cavityWidthMm < 5
  const isMmWTap = cavityConfig.rodLengthMm < 2.5 || cavityConfig.cavityHeightMm < 5
  const isBeadOnly =
    cavityConfig.feedthroughPreset === 'conn_185_ptfe_030' ||
    cavityConfig.feedthroughPreset === 'bead_020_mmwave'

  const minPortH = isMmW ? 0.2 : 1.0
  const maxPortH = Number(Math.max(minPortH + 0.2, cavityConfig.cavityHeightMm - minPortH).toFixed(2))
  const portHRange = {
    min: minPortH,
    max: maxPortH,
    step: isMmW ? 0.05 : 0.2,
  }

  const minTapH = isMmWTap ? 0.1 : 0.5
  const maxTapH = Math.max(minTapH + 0.05, Number((cavityConfig.rodLengthMm * 0.9).toFixed(3)))
  const tapHRange = {
    min: minTapH,
    max: maxTapH,
    step: isMmWTap ? 0.02 : 0.1,
  }

  const probeGapRange = {
    min: isMmW ? 0.1 : 0.2,
    max: Number(Math.max(1.0, Math.min(10.0, cavityConfig.cavityWidthMm * 0.45)).toFixed(2)),
    step: 0.05,
  }

  const loopAreaRange = {
    min: isMmW ? 0.25 : 4.0,
    max: isMmW ? 12.0 : 80.0,
    step: isMmW ? 0.1 : 0.5,
  }

  const activePortVal = step2PreviewPort === 'out' ? cavityConfig.portHeightOutMm : cavityConfig.portHeightInMm
  const activeTapVal = step2PreviewPort === 'out' ? effTapOutMm : effTapInMm

  const hasAsymRec =
    tapSweep != null && Math.abs(tapSweep.recommended_in - tapSweep.recommended_out) > 1e-2

  return (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="font-semibold" style={{ color: 'var(--t0)' }}>
                      ② 端口与抽头
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setPortSyncLock((v) => !v)}
                        className={`rf-btn sm ${portSyncLock ? 'acc' : 'ghost'} px-1.5`}
                        title={
                          portSyncLock
                            ? '进出端已同步锁定：拖动滑块或修改任一端将同步更新进出端（点击解锁独立调谐）'
                            : '进出端已解锁：拖动滑块仅调整当前选中的输入/输出端，避免覆盖另一端'
                        }
                      >
                        {portSyncLock ? <Lock className="h-2.5 w-2.5" /> : <Unlock className="h-2.5 w-2.5" />}
                        <span>{portSyncLock ? '进出同步' : '独立调端'}</span>
                      </button>
                      <span className="rf-tag em">
                        Qe {matrixTargets.qeIn.toFixed(1)} / {matrixTargets.qeOut.toFixed(1)}
                      </span>
                    </div>
                  </div>

            {/* Tap Structure Cards */}
            <div className="space-y-1.5">
              <span className="text-[var(--t2)] text-[10.5px]">抽头形式</span>
              <div className="grid grid-cols-1 gap-1">
                {TAP_STYLES.map((ts) => {
                  const sel = cavityConfig.tapStyle === ts.id
                  return (
                    <button
                      key={ts.id}
                      type="button"
                      onClick={() => setCavityConfig({ tapStyle: ts.id })}
                      title={ts.desc}
                      className={`w-full rounded-md border px-2 py-1.5 text-left transition cursor-pointer min-w-0 ${
                        sel
                          ? 'border-[var(--ac)] bg-[var(--ac-s)] text-[var(--ac-tx)]'
                          : 'border-[var(--ln)] bg-[var(--s2)] text-[var(--t1)] hover:border-[var(--ln3)]'
                      }`}
                    >
                      <div className="font-semibold text-[11px] truncate">{ts.title}</div>
                    </button>
                  )
                })}
              </div>
            </div>

            <label className="flex flex-col gap-1 min-w-0">
              <span className="text-[var(--t2)] text-[10.5px] truncate" title="SMA / 烧结玻珠端口安装面">
                端口安装面
              </span>
              <select
                value={cavityConfig.portFace}
                onChange={(e) => setCavityConfig({ portFace: e.target.value as PortMountFace })}
                className="rf-inp w-full"
              >
                <option value="end_wall">端壁直通馈电</option>
                <option value="side_wall">侧壁馈电</option>
                <option value="bottom_floor">底面馈电</option>
              </select>
            </label>

            {/* V5 50-Ohm Sintered Glass Bead / Coaxial Feedthrough Specification */}
            <div
              className="space-y-2 rounded-md p-2 rf-mono"
              style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
            >
              <div className="flex flex-wrap items-center justify-between gap-1.5 font-sans">
                <span
                  className="text-[11px] font-semibold"
                  style={{ color: 'var(--t0)' }}
                  title="外部 50Ω 带壳烧结玻珠标准件参数"
                >
                  50Ω 烧结玻珠
                </span>
                <label className="inline-flex items-center gap-1 text-[10px] text-[var(--ac-tx)] cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={cavityConfig.feedthroughLock50Ohm}
                    onChange={(e) => {
                      const locked = e.target.checked
                      if (locked) {
                        const d50 = Number(
                          (
                            cavityConfig.feedthroughPinDiameterMm *
                            Math.exp(0.83391 * Math.sqrt(Math.max(1.0, cavityConfig.feedthroughEr)))
                          ).toFixed(2),
                        )
                        setCavityConfig({
                          feedthroughLock50Ohm: true,
                          ...(cavityConfig.feedthroughPreset === 'custom'
                            ? {
                                feedthroughDielDiameterMm: d50,
                                feedthroughSleeveDiameterMm: Math.max(
                                  d50,
                                  cavityConfig.feedthroughSleeveDiameterMm,
                                ),
                              }
                            : {}),
                        })
                      } else {
                        setCavityConfig({ feedthroughLock50Ohm: false })
                      }
                    }}
                    className="accent-cyan-400"
                  />
                  50Ω 锁定
                </label>
              </div>

              <select
                value={cavityConfig.feedthroughPreset}
                onChange={(e) => {
                  const presetId = e.target.value as FeedthroughPreset
                  const found = FEEDTHROUGH_PRESETS.find((p) => p.id === presetId)
                  if (found && presetId !== 'custom') {
                    setCavityConfig({
                      feedthroughPreset: found.id,
                      feedthroughDielectric: found.dielectric,
                      feedthroughEr: found.er,
                      feedthroughTand: found.tand,
                      feedthroughPinDiameterMm: found.dPin,
                      feedthroughDielDiameterMm: found.dDiel,
                      feedthroughSleeveDiameterMm: found.dSleeve,
                      feedthroughPinProtrusionMm: found.pinIn,
                      portWallThicknessMm: found.beadLen,
                    })
                  } else {
                    setCavityConfig({ feedthroughPreset: 'custom', feedthroughDielectric: 'custom' })
                  }
                }}
                className="rf-inp w-full"
              >
                {FEEDTHROUGH_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>

              <div className="grid grid-cols-3 gap-1.5 items-end text-[10px]">
                <label className="flex flex-col gap-0.5 min-w-0">
                  <span className="text-[var(--t2)] font-sans truncate">内针 Ød_pin (mm)</span>
                  <NumericInput
                    min={0.12}
                    max={2.5}
                    step={0.02}
                    precision={3}
                    value={cavityConfig.feedthroughPinDiameterMm}
                    onChange={(v) => {
                      const nextDiel = cavityConfig.feedthroughLock50Ohm
                        ? Number(
                            (
                              v *
                              Math.exp(
                                0.83391 * Math.sqrt(Math.max(1.0, cavityConfig.feedthroughEr)),
                              )
                            ).toFixed(2),
                          )
                        : cavityConfig.feedthroughDielDiameterMm
                      setCavityConfig({
                        feedthroughPreset: 'custom',
                        feedthroughPinDiameterMm: v,
                        feedthroughDielDiameterMm: nextDiel,
                        feedthroughSleeveDiameterMm: Math.max(
                          nextDiel,
                          cavityConfig.feedthroughSleeveDiameterMm,
                        ),
                      })
                    }}
                    className="rf-inp w-full"
                  />
                </label>
                <label className="flex flex-col gap-0.5 min-w-0">
                  <span className="text-[var(--t2)] font-sans truncate">介质 ØD_diel (mm)</span>
                  <NumericInput
                    min={0.35}
                    max={12.0}
                    step={0.05}
                    precision={2}
                    value={cavityConfig.feedthroughDielDiameterMm}
                    onChange={(v) =>
                      setCavityConfig({
                        feedthroughPreset: 'custom',
                        feedthroughLock50Ohm: false,
                        feedthroughDielDiameterMm: v,
                        feedthroughSleeveDiameterMm: Math.max(
                          v,
                          cavityConfig.feedthroughSleeveDiameterMm,
                        ),
                      })
                    }
                    className="rf-inp w-full"
                  />
                </label>
                <label className="flex flex-col gap-0.5 min-w-0">
                  <span className="text-[var(--t2)] font-sans truncate">外壳 ØD_slv (mm)</span>
                  <NumericInput
                    min={cavityConfig.feedthroughDielDiameterMm}
                    max={15.0}
                    step={0.1}
                    precision={2}
                    value={cavityConfig.feedthroughSleeveDiameterMm}
                    onChange={(v) =>
                      setCavityConfig({
                        feedthroughPreset: 'custom',
                        feedthroughSleeveDiameterMm: v,
                      })
                    }
                    className="rf-inp w-full"
                  />
                </label>
              </div>

              <div className="grid grid-cols-2 gap-1.5 items-end text-[10px]">
                <label className="flex flex-col gap-0.5 min-w-0">
                  <span className="text-[var(--t2)] font-sans truncate" title="玻璃/PTFE 介电常数 εr">介质 εr</span>
                  <NumericInput
                    min={1.0}
                    max={30.0}
                    step={0.1}
                    precision={2}
                    value={cavityConfig.feedthroughEr}
                    onChange={(v) => {
                      const nextDiel = cavityConfig.feedthroughLock50Ohm
                        ? Number(
                            (
                              cavityConfig.feedthroughPinDiameterMm *
                              Math.exp(0.83391 * Math.sqrt(Math.max(1.0, v)))
                            ).toFixed(2),
                          )
                        : cavityConfig.feedthroughDielDiameterMm
                      setCavityConfig({
                        feedthroughPreset: 'custom',
                        feedthroughDielectric: Math.abs(v - 2.1) < 0.15 ? 'ptfe' : 'custom',
                        feedthroughEr: v,
                        feedthroughDielDiameterMm: nextDiel,
                        feedthroughSleeveDiameterMm: Math.max(
                          nextDiel,
                          cavityConfig.feedthroughSleeveDiameterMm,
                        ),
                      })
                    }}
                    className="rf-inp w-full"
                  />
                </label>
                <label className="flex flex-col gap-0.5 min-w-0">
                  <span className="text-[var(--t2)] font-sans truncate" title="直针伸入腔内长度 (mm)">内针伸入 (mm)</span>
                  <NumericInput
                    min={0.15}
                    max={8.0}
                    step={0.05}
                    precision={2}
                    value={cavityConfig.feedthroughPinProtrusionMm}
                    onChange={(v) => setCavityConfig({ feedthroughPinProtrusionMm: v })}
                    className="rf-inp w-full"
                  />
                </label>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-[var(--ln)] bg-[var(--s2)] px-2 py-1 text-[10px]">
                <span
                  className={
                    Math.abs(feedthroughMetrics.z0Ohm - 50.0) <= 2.2
                      ? 'text-[var(--ok-tx)] font-semibold'
                      : 'text-[var(--wa-tx)] font-semibold'
                  }
                >
                  实算 Z₀ = {feedthroughMetrics.z0Ohm.toFixed(1)} Ω
                </span>
                <span className="text-[var(--ac-tx)]">
                  TE₁₁ 截止 = {feedthroughMetrics.te11Ghz.toFixed(1)} GHz
                </span>
                <span className="text-[var(--t2)] font-sans">
                  端口穿墙 {(cavityConfig.portWallThicknessMm ?? cavityConfig.wallThicknessMm).toFixed(1)} mm
                </span>
              </div>

              <label
                className="flex items-center justify-between gap-2 rounded border border-[var(--ln)] bg-[var(--s0)] px-2 py-1 font-sans text-[10px] text-[var(--t0)] cursor-pointer select-none"
                title="在 HFSS AssignWavePort 中启用 DoDeembed=True、DeembedDist=wall_t，将端口参考面精准去嵌入至腔体内壁，消除外腔壁厚带来的端口相移（显著提升 CME 耦合矩阵提取精度）"
              >
                <span className="inline-flex items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={cavityConfig.waveportDeembed}
                    onChange={(e) => setCavityConfig({ waveportDeembed: e.target.checked })}
                    className="accent-cyan-400"
                  />
                  WavePort 去嵌入
                </span>
                <span className="rf-mono text-[9.5px]" style={{ color: cavityConfig.waveportDeembed ? 'var(--ok)' : 'var(--t3)' }}>
                  {cavityConfig.waveportDeembed
                    ? `Deembed = ${(cavityConfig.portWallThicknessMm ?? cavityConfig.wallThicknessMm).toFixed(1)}mm`
                    : '关闭 (外壁参考面)'}
                </span>
              </label>
            </div>

            {/* Direct Tap Connection Style Toggle: Z-Shaped Rigid Tap Bracket vs Silver-Plated Strap / Bent Pin */}
            {cavityConfig.tapStyle === 'direct_tap' && (
              <div
                className="space-y-2 rounded-md p-2 rf-mono"
                style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 font-sans">
                  <span className="text-[11px] font-semibold" style={{ color: 'var(--t0)' }}>
                    抽头连接结构
                  </span>
                  <div
                    className="inline-flex flex-wrap rounded p-0.5 text-[10px]"
                    style={{ background: 'var(--s2)', border: '1px solid var(--ln2)' }}
                  >
                    <button
                      type="button"
                      onClick={() =>
                        setCavityConfig({ tapConnectionStyle: 'integral_arm' as TapConnectionStyle })
                      }
                      className={`px-2 py-0.5 rounded cursor-pointer transition ${
                        cavityConfig.tapConnectionStyle === 'integral_arm'
                          ? 'bg-[var(--ac-s)] text-[var(--ac-tx)] font-semibold'
                          : 'text-[var(--t2)] hover:text-[var(--t0)]'
                      }`}
                    >
                      Z字一体支架
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setCavityConfig({ tapConnectionStyle: 'bent_pin' as TapConnectionStyle })
                      }
                      className={`px-2 py-0.5 rounded cursor-pointer transition ${
                        cavityConfig.tapConnectionStyle === 'bent_pin'
                          ? 'bg-[var(--ac-s)] text-[var(--ac-tx)] font-semibold'
                          : 'text-[var(--t2)] hover:text-[var(--t0)]'
                      }`}
                    >
                      铜带 / 弯针搭焊
                    </button>
                  </div>
                </div>
                {cavityConfig.tapConnectionStyle === 'integral_arm' && (
                  <>
                    <div className="grid grid-cols-3 gap-1.5 text-[10px]">
                      <label className="space-y-0.5">
                        <span className="text-[var(--t2)] font-sans">支架宽 w (mm)</span>
                        <NumericInput
                          min={0.15}
                          max={Math.max(1.0, cavityConfig.rodDiameterMm * 1.4)}
                          step={0.05}
                          precision={2}
                          value={cavityConfig.tapArmWidthMm}
                          onChange={(v) => setCavityConfig({ tapArmWidthMm: v })}
                          className="w-full rf-inp"
                        />
                      </label>
                      <label className="space-y-0.5">
                        <span className="text-[var(--t2)] font-sans">支架厚 t (mm)</span>
                        <NumericInput
                          min={0.15}
                          max={8.0}
                          step={0.05}
                          precision={2}
                          value={cavityConfig.tapArmThicknessMm}
                          onChange={(v) => setCavityConfig({ tapArmThicknessMm: v })}
                          className="w-full rf-inp"
                        />
                      </label>
                      <label className="space-y-0.5">
                        <span
                          className="font-sans"
                          style={{
                            color:
                              cavityConfig.tapWallClearanceMm < (cavityConfig.cavityWidthMm < 5 ? 0.2 : 1.0)
                                ? 'var(--wa)'
                                : 'var(--ok)',
                          }}
                        >
                          距腔壁 g (mm)
                        </span>
                        <NumericInput
                          min={0.15}
                          max={6.0}
                          step={0.05}
                          precision={2}
                          value={cavityConfig.tapWallClearanceMm}
                          onChange={(v) => setCavityConfig({ tapWallClearanceMm: v })}
                          className="w-full rf-inp"
                        />
                      </label>
                    </div>
                    {cavityConfig.portFace !== 'bottom_floor' && (() => {
                      const minWallGap = cavityConfig.cavityWidthMm < 5 ? 0.2 : 1.0
                      const minPinLap = cavityConfig.cavityWidthMm < 5 ? 0.12 : 0.35
                      const wallGapShort = cavityConfig.tapWallClearanceMm < minWallGap
                      const pinLapShort =
                        cavityConfig.feedthroughPinProtrusionMm <
                        cavityConfig.tapWallClearanceMm + minPinLap
                      const warnGap = wallGapShort || pinLapShort
                      return (
                        <div
                          className="flex flex-wrap items-center justify-between gap-1 text-[10px] px-2 py-1 rounded"
                          style={{
                            background: warnGap ? 'var(--wa-s)' : 'var(--ok-s)',
                            border: `1px solid ${warnGap ? 'var(--wa-l)' : 'var(--ok-l)'}`,
                            color: 'var(--t1)',
                          }}
                        >
                          <span>
                            防短路距壁{' '}
                            <b className="rf-mono">
                              {cavityConfig.tapWallClearanceMm.toFixed(2)} mm
                            </b>{' '}
                            · 针搭焊余量{' '}
                            <b className="rf-mono">
                              {Math.max(
                                0,
                                cavityConfig.feedthroughPinProtrusionMm -
                                  cavityConfig.tapWallClearanceMm,
                              ).toFixed(2)}{' '}
                              mm
                            </b>
                          </span>
                          <span
                            className="rf-mono text-[9.5px]"
                            style={{
                              color: warnGap ? 'var(--wa-tx)' : 'var(--ok-tx)',
                            }}
                          >
                            {wallGapShort && pinLapShort
                              ? `距壁<${minWallGap.toFixed(1)}mm · 搭焊<${minPinLap.toFixed(2)}mm`
                              : wallGapShort
                                ? `建议 ≥${minWallGap.toFixed(1)}mm 防短路`
                                : pinLapShort
                                  ? `针搭焊不足 (建议 ≥${minPinLap.toFixed(2)}mm)`
                                  : '装配间隙安全'}
                          </span>
                        </div>
                      )
                    })()}
                    {cavityConfig.portFace !== 'bottom_floor' &&
                      (Math.abs(cavityConfig.portHeightInMm - effTapInMm) > 0.05 ||
                        Math.abs(cavityConfig.portHeightOutMm - effTapOutMm) > 0.05) && (
                        <div
                          className="flex flex-wrap items-center justify-between gap-1.5 rounded px-2 py-1 font-sans text-[10px]"
                          style={{
                            background: 'var(--wa-s)',
                            border: '1px solid var(--wa-l)',
                            color: 'var(--wa-tx)',
                          }}
                        >
                          <span>
                            当前 port_z ≠ tap_z（Z字型支架竖折连接）；拉平后可简化为无折弯水平直支架
                          </span>
                          <button
                            type="button"
                            onClick={() => {
                              if (portSyncLock) {
                                setCavityConfig({
                                  portHeightInMm: effTapInMm,
                                  portHeightOutMm: effTapOutMm,
                                })
                              } else if (step2PreviewPort === 'out') {
                                setCavityConfig({ portHeightOutMm: effTapOutMm })
                              } else {
                                setCavityConfig({ portHeightInMm: effTapInMm })
                              }
                            }}
                            className="rf-btn sm acc shrink-0"
                          >
                            {portSyncLock
                              ? '一键对齐 port_z = tap_z'
                              : `对齐${step2PreviewPort === 'out' ? '输出' : '输入'}口 port_z = tap_z`}
                          </button>
                        </div>
                      )}
                  </>
                )}
              </div>
            )}

            {/* External SMA Connector / Feedthrough Insulator Height (independent from internal tap!) */}
            {cavityConfig.portFace !== 'bottom_floor' && (
              <div className="space-y-2 rounded border border-[var(--ln)] bg-[var(--s0)] p-2 font-mono tabular-nums">
                <div className="flex items-center justify-between gap-2 font-sans">
                  <span
                    className="text-[11px] font-semibold text-[var(--wa-tx)]"
                    title="外部接头 / 绝缘子安装高度（需避开底板与上盖法兰干涉区）"
                  >
                    外端口安装高度
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      const recH = Number(
                        (tapSweep?.recommended_port_height_mm ?? cavityConfig.cavityHeightMm * 0.5).toFixed(2),
                      )
                      if (portSyncLock) {
                        setCavityConfig({ portHeightInMm: recH, portHeightOutMm: recH })
                      } else if (step2PreviewPort === 'out') {
                        setCavityConfig({ portHeightOutMm: recH })
                      } else {
                        setCavityConfig({ portHeightInMm: recH })
                      }
                    }}
                    className="rf-btn sm warn shrink-0"
                    title={
                      portSyncLock
                        ? '将进出端外部 SMA 接头与穿墙绝缘子居中放置，避开上下法兰干涉区'
                        : `仅将${step2PreviewPort === 'out' ? '输出' : '输入'}端外端口居中放置（独立调端模式）`
                    }
                  >
                    {portSyncLock ? '居中' : `居中${step2PreviewPort === 'out' ? '出' : '进'}`} (
                    {(tapSweep?.recommended_port_height_mm ?? cavityConfig.cavityHeightMm * 0.5).toFixed(1)} mm)
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-2 items-end">
                  <label className="flex flex-col gap-1 min-w-0">
                    <span className="text-[var(--t2)] font-sans text-[10.5px] truncate" title="输入外端口安装高度 h_port_in (mm)">输入口高 h_in (mm)</span>
                    <NumericInput
                      min={portHRange.min}
                      max={portHRange.max}
                      step={portHRange.step}
                      precision={2}
                      value={cavityConfig.portHeightInMm}
                      onChange={(v) => {
                        setStep2PreviewPort('in')
                        setCavityConfig(
                          portSyncLock ? { portHeightInMm: v, portHeightOutMm: v } : { portHeightInMm: v },
                        )
                      }}
                      className="rf-inp w-full"
                    />
                  </label>
                  <label className="flex flex-col gap-1 min-w-0">
                    <span className="text-[var(--t2)] font-sans text-[10.5px] truncate" title="输出外端口安装高度 h_port_out (mm)">输出口高 h_out (mm)</span>
                    <NumericInput
                      min={portHRange.min}
                      max={portHRange.max}
                      step={portHRange.step}
                      precision={2}
                      value={cavityConfig.portHeightOutMm}
                      onChange={(v) => {
                        setStep2PreviewPort('out')
                        setCavityConfig(
                          portSyncLock ? { portHeightInMm: v, portHeightOutMm: v } : { portHeightOutMm: v },
                        )
                      }}
                      className="rf-inp w-full"
                    />
                  </label>
                </div>
                <div className="space-y-0.5">
                  {!portSyncLock && (
                    <div className="flex items-center justify-between font-sans text-[9.5px]" style={{ color: 'var(--t3)' }}>
                      <span>滑块目标：{step2PreviewPort === 'out' ? '输出口 h_out' : '输入口 h_in'}</span>
                      <button
                        type="button"
                        onClick={() => setStep2PreviewPort(step2PreviewPort === 'in' ? 'out' : 'in')}
                        className="underline cursor-pointer"
                        style={{ color: 'var(--ac-tx)' }}
                      >
                        切换至{step2PreviewPort === 'in' ? '输出口' : '输入口'}
                      </button>
                    </div>
                  )}
                  <input
                    type="range"
                    min={portHRange.min}
                    max={portHRange.max}
                    step={portHRange.step}
                    value={portSyncLock ? cavityConfig.portHeightInMm : activePortVal}
                    onChange={(e) => {
                      const v = Number(e.target.value)
                      if (portSyncLock) {
                        setCavityConfig({ portHeightInMm: v, portHeightOutMm: v })
                      } else if (step2PreviewPort === 'out') {
                        setCavityConfig({ portHeightOutMm: v })
                      } else {
                        setCavityConfig({ portHeightInMm: v })
                      }
                    }}
                    className="w-full accent-[var(--wa)] cursor-pointer"
                  />
                </div>
                {tapSweep && (
                  <div className="space-y-1 font-sans text-[10px]">
                    {tapSweep.clearance_warnings && tapSweep.clearance_warnings.length > 0 ? (
                      <div
                        className="rounded px-2 py-1 space-y-0.5"
                        style={{
                          background: 'var(--er-s)',
                          border: '1px solid var(--er-l)',
                          color: 'var(--er-tx)',
                        }}
                      >
                        {tapSweep.clearance_warnings.map((w, idx) => (
                          <div key={idx}>⚠ {w}</div>
                        ))}
                      </div>
                    ) : (
                      <div
                        className="flex flex-wrap items-center justify-between gap-1 rounded px-2 py-1"
                        style={{
                          background: 'var(--ok-s)',
                          border: '1px solid var(--ok-l)',
                          color: 'var(--ok-tx)',
                        }}
                      >
                        <span>
                          ✓ {isBeadOnly ? '穿墙微玻珠边距安全' : 'SMA 法兰与绝缘子边距安全'}（推荐区{' '}
                          {(tapSweep.min_safe_port_height_mm ?? portHRange.min).toFixed(2)} ~{' '}
                          {(tapSweep.max_safe_port_height_mm ?? portHRange.max).toFixed(2)} mm）
                        </span>
                        {cavityConfig.tapStyle === 'direct_tap' && (
                          <span className="font-mono text-[var(--ac-tx)]">
                            内折落差 Δh=
                            {Math.abs(
                              (step2PreviewPort === 'out'
                                ? cavityConfig.portHeightOutMm - effTapOutMm
                                : cavityConfig.portHeightInMm - effTapInMm),
                            ).toFixed(2)}{' '}
                            mm
                            {typeof tapSweep.jog_inductance_nh_in === 'number' && tapSweep.jog_inductance_nh_in > 0.01
                              ? ` · L_jog≈${tapSweep.jog_inductance_nh_in.toFixed(2)} nH`
                              : ''}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Active Tap Parameter Controls */}
            {cavityConfig.tapStyle === 'direct_tap' && (
              <div className="space-y-2 rounded border border-[var(--ln)] bg-[var(--s0)] p-2 font-mono tabular-nums">
                <div
                  className="font-sans text-[11px] font-semibold text-[var(--ac-tx)]"
                  title="内部谐振柱焊接抽头高度（决定外部品质因数 Qe）"
                >
                  抽头高度 (决定 Qe)
                </div>
                <div className="grid grid-cols-2 gap-2 items-end">
                  <label className="flex flex-col gap-1 min-w-0">
                    <span className="text-[var(--t2)] font-sans text-[10.5px] truncate" title="输入谐振柱抽头高度 h_tap_in (mm)">输入抽头 h_in (mm)</span>
                    <NumericInput
                      min={tapHRange.min}
                      max={tapHRange.max}
                      step={tapHRange.step}
                      precision={isMmWTap ? 3 : 2}
                      value={effTapInMm}
                      onChange={(v) => {
                        setStep2PreviewPort('in')
                        applyTapHeights(v, portSyncLock ? v : null)
                      }}
                      className="rf-inp w-full"
                    />
                  </label>
                  <label className="flex flex-col gap-1 min-w-0">
                    <span className="text-[var(--t2)] font-sans text-[10.5px] truncate" title="输出谐振柱抽头高度 h_tap_out (mm)">输出抽头 h_out (mm)</span>
                    <NumericInput
                      min={tapHRange.min}
                      max={tapHRange.max}
                      step={tapHRange.step}
                      precision={isMmWTap ? 3 : 2}
                      value={effTapOutMm}
                      onChange={(v) => {
                        setStep2PreviewPort('out')
                        applyTapHeights(portSyncLock ? v : null, v)
                      }}
                      className="rf-inp w-full"
                    />
                  </label>
                </div>
                <div className="space-y-0.5">
                  {!portSyncLock && (
                    <div className="flex items-center justify-between font-sans text-[9.5px]" style={{ color: 'var(--t3)' }}>
                      <span>滑块目标：{step2PreviewPort === 'out' ? '输出抽头 h_out' : '输入抽头 h_in'}</span>
                      <button
                        type="button"
                        onClick={() => setStep2PreviewPort(step2PreviewPort === 'in' ? 'out' : 'in')}
                        className="underline cursor-pointer"
                        style={{ color: 'var(--ac-tx)' }}
                      >
                        切换至{step2PreviewPort === 'in' ? '输出端' : '输入端'}
                      </button>
                    </div>
                  )}
                  <input
                    type="range"
                    min={tapHRange.min}
                    max={tapHRange.max}
                    step={tapHRange.step}
                    value={portSyncLock ? effTapInMm : activeTapVal}
                    onChange={(e) => {
                      const v = Number(e.target.value)
                      if (portSyncLock) {
                        applyTapHeights(v, v)
                      } else if (step2PreviewPort === 'out') {
                        applyTapHeights(null, v)
                      } else {
                        applyTapHeights(v, null)
                      }
                    }}
                    className="w-full accent-[var(--ac)] cursor-pointer"
                  />
                </div>
              </div>
            )}

            {cavityConfig.tapStyle === 'capacitive_probe' && (
              <div className="space-y-1.5 font-mono tabular-nums">
                <label className="space-y-1 block">
                  <span className="text-[var(--t2)] font-sans">探针圆盘耦合间隙 g_probe (mm)</span>
                  <NumericInput
                    min={probeGapRange.min}
                    max={probeGapRange.max}
                    step={probeGapRange.step}
                    precision={2}
                    value={cavityConfig.probeGapMm}
                    onChange={(v) => setCavityConfig({ probeGapMm: v })}
                    className="rf-inp w-full"
                  />
                </label>
                <input
                  type="range"
                  min={probeGapRange.min}
                  max={probeGapRange.max}
                  step={probeGapRange.step}
                  value={cavityConfig.probeGapMm}
                  onChange={(e) => setCavityConfig({ probeGapMm: Number(e.target.value) })}
                  className="w-full accent-[var(--ac)] cursor-pointer"
                />
              </div>
            )}

            {cavityConfig.tapStyle === 'inductive_loop' && (
              <div
                className="space-y-2 rounded-md p-2 rf-mono tabular-nums"
                style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
              >
                <div
                  className="font-sans text-[11px] font-semibold text-[var(--ac-tx)]"
                  title="落地 CNC 感性耦合支架与环面积（零折弯直针搭焊）"
                >
                  感性耦合环
                </div>
                <label className="space-y-1 block">
                  <span className="text-[var(--t2)] font-sans text-[10.5px]">耦合环等效面积 A_loop (mm²)</span>
                  <NumericInput
                    min={loopAreaRange.min}
                    max={loopAreaRange.max}
                    step={loopAreaRange.step}
                    precision={isMmW ? 2 : 1}
                    value={cavityConfig.loopAreaMm2}
                    onChange={(v) => setCavityConfig({ loopAreaMm2: v })}
                    className="w-full rf-inp"
                  />
                </label>
                <input
                  type="range"
                  min={loopAreaRange.min}
                  max={loopAreaRange.max}
                  step={loopAreaRange.step}
                  value={cavityConfig.loopAreaMm2}
                  onChange={(e) => setCavityConfig({ loopAreaMm2: Number(e.target.value) })}
                  className="w-full accent-[var(--ac)] cursor-pointer"
                />
                <div className="grid grid-cols-3 gap-1.5 text-[10px]">
                  <label className="space-y-0.5">
                    <span className="text-[var(--t2)] font-sans">支架宽 w (mm)</span>
                    <NumericInput
                      min={cavityConfig.cavityWidthMm < 5 || cavityConfig.cavityHeightMm < 5 ? 0.15 : 0.6}
                      max={Math.max(
                        cavityConfig.cavityWidthMm < 5 ? 1.5 : 2.0,
                        cavityConfig.rodDiameterMm * 1.4,
                      )}
                      step={cavityConfig.cavityWidthMm < 5 || cavityConfig.cavityHeightMm < 5 ? 0.05 : 0.1}
                      precision={2}
                      value={cavityConfig.tapArmWidthMm}
                      onChange={(v) => setCavityConfig({ tapArmWidthMm: v })}
                      className="w-full rf-inp"
                    />
                  </label>
                  <label className="space-y-0.5">
                    <span className="text-[var(--t2)] font-sans">支架厚 t (mm)</span>
                    <NumericInput
                      min={cavityConfig.cavityWidthMm < 5 || cavityConfig.cavityHeightMm < 5 ? 0.15 : 0.6}
                      max={cavityConfig.cavityHeightMm < 5 ? 2.0 : 8.0}
                      step={cavityConfig.cavityWidthMm < 5 || cavityConfig.cavityHeightMm < 5 ? 0.05 : 0.1}
                      precision={2}
                      value={cavityConfig.tapArmThicknessMm}
                      onChange={(v) => setCavityConfig({ tapArmThicknessMm: v })}
                      className="w-full rf-inp"
                    />
                  </label>
                  <label className="space-y-0.5">
                    <span
                      className="font-sans"
                      style={{
                        color:
                          cavityConfig.tapWallClearanceMm <
                          (cavityConfig.cavityWidthMm < 5 ? 0.25 : 1.0)
                            ? 'var(--wa)'
                            : 'var(--ok)',
                      }}
                    >
                      距腔壁 g (mm)
                    </span>
                    <NumericInput
                      min={cavityConfig.cavityWidthMm < 5 || cavityConfig.cavityHeightMm < 5 ? 0.15 : 0.5}
                      max={cavityConfig.cavityWidthMm < 5 ? 2.0 : 6.0}
                      step={cavityConfig.cavityWidthMm < 5 || cavityConfig.cavityHeightMm < 5 ? 0.05 : 0.1}
                      precision={2}
                      value={cavityConfig.tapWallClearanceMm}
                      onChange={(v) => setCavityConfig({ tapWallClearanceMm: v })}
                      className="w-full rf-inp"
                    />
                  </label>
                </div>
                {cavityConfig.portFace !== 'bottom_floor' && (() => {
                  const minLoopGap = cavityConfig.cavityWidthMm < 5 ? 0.25 : 1.0
                  const minLoopLap = cavityConfig.cavityWidthMm < 5 ? 0.12 : 0.35
                  const wallGapShort = cavityConfig.tapWallClearanceMm < minLoopGap
                  const pinLapShort =
                    cavityConfig.feedthroughPinProtrusionMm <
                    cavityConfig.tapWallClearanceMm + minLoopLap
                  const warnLoop = wallGapShort || pinLapShort
                  return (
                  <div
                    className="flex flex-wrap items-center justify-between gap-1 text-[10px] px-2 py-1 rounded"
                    style={{
                      background: warnLoop ? 'var(--wa-s)' : 'var(--ok-s)',
                      border: `1px solid ${warnLoop ? 'var(--wa-l)' : 'var(--ok-l)'}`,
                      color: 'var(--t1)',
                    }}
                  >
                    <span>
                      防短路距壁{' '}
                      <b className="rf-mono">
                        {cavityConfig.tapWallClearanceMm.toFixed(2)} mm
                      </b>{' '}
                      · 针搭焊余量{' '}
                      <b className="rf-mono">
                        {Math.max(
                          0,
                          cavityConfig.feedthroughPinProtrusionMm -
                            cavityConfig.tapWallClearanceMm,
                        ).toFixed(2)}{' '}
                        mm
                      </b>
                    </span>
                    <span
                      className="rf-mono text-[9.5px]"
                      style={{
                        color: warnLoop ? 'var(--wa-tx)' : 'var(--ok-tx)',
                      }}
                    >
                      {wallGapShort && pinLapShort
                        ? `距壁<${minLoopGap.toFixed(1)}mm · 搭焊<${minLoopLap.toFixed(2)}mm`
                        : wallGapShort
                          ? `建议 ≥${minLoopGap.toFixed(1)}mm 防短路`
                          : pinLapShort
                            ? `针搭焊不足 (建议 ≥${minLoopLap.toFixed(2)}mm)`
                            : '装配间隙安全'}
                    </span>
                  </div>
                  )
                })()}
              </div>
            )}

            {tapSweep && (
              <button
                type="button"
                onClick={() => {
                  if (cavityConfig.tapStyle === 'direct_tap') {
                    const prec = isMmWTap ? 3 : 2
                    const recIn = Number(tapSweep.recommended_in.toFixed(prec))
                    const recOut = Number(tapSweep.recommended_out.toFixed(prec))
                    if (portSyncLock) {
                      applyTapHeights(recIn, hasAsymRec ? recOut : recIn)
                    } else if (step2PreviewPort === 'out') {
                      applyTapHeights(null, recOut)
                    } else {
                      applyTapHeights(recIn, null)
                    }
                  } else if (cavityConfig.tapStyle === 'capacitive_probe') {
                    const targetGap = hasAsymRec
                      ? 0.5 * (tapSweep.recommended_in + tapSweep.recommended_out)
                      : tapSweep.recommended_in
                    setCavityConfig({ probeGapMm: Number(targetGap.toFixed(2)) })
                  } else {
                    const targetArea = hasAsymRec
                      ? 0.5 * (tapSweep.recommended_in + tapSweep.recommended_out)
                      : tapSweep.recommended_in
                    setCavityConfig({ loopAreaMm2: Number(targetArea.toFixed(1)) })
                  }
                }}
                title={
                  cavityConfig.tapStyle === 'direct_tap' && !portSyncLock
                    ? `独立调端模式：仅反查并写入${step2PreviewPort === 'out' ? `输出端 ${tapSweep.recommended_out.toFixed(2)}` : `输入端 ${tapSweep.recommended_in.toFixed(2)}`} ${tapSweep.param_unit}`
                    : hasAsymRec
                      ? `输入端反查 ${tapSweep.recommended_in.toFixed(2)} ${tapSweep.param_unit} / 输出端反查 ${tapSweep.recommended_out.toFixed(2)} ${tapSweep.param_unit}`
                      : `反查目标 Qe 推荐值 ${tapSweep.recommended_in.toFixed(2)} ${tapSweep.param_unit}`
                }
                className="rf-btn sm ok w-full justify-center"
              >
                <Wand2 className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">
                  {cavityConfig.tapStyle === 'direct_tap' && !portSyncLock
                    ? `反查目标 Qe (${step2PreviewPort === 'out' ? '仅出端' : '仅入端'})：${(step2PreviewPort === 'out' ? tapSweep.recommended_out : tapSweep.recommended_in).toFixed(2)} ${tapSweep.param_unit}`
                    : hasAsymRec
                      ? `反查目标 Qe：进 ${tapSweep.recommended_in.toFixed(2)} / 出 ${tapSweep.recommended_out.toFixed(2)} ${tapSweep.param_unit}${cavityConfig.tapStyle === 'direct_tap' ? '' : ' (均值写入)'}`
                      : `反查目标 Qe：${tapSweep.recommended_in.toFixed(2)} ${tapSweep.param_unit}`}
                </span>
              </button>
            )}

            <div className="flex items-center justify-between gap-2 pt-2 border-t border-[var(--ln)]">
              <button
                type="button"
                onClick={() => setWizardStep(1)}
                className="rf-btn sm"
              >
                <ArrowLeft className="h-3 w-3" /> 上一步
              </button>
              {cavityConfig.portFace !== 'bottom_floor' && (
                <button
                  type="button"
                  onClick={onViewPortSection}
                  className="rf-btn sm acc"
                  title="在右侧标定视口切至端口 50Ω 玻珠 + Z 字抽头 2D A–A 剖视图"
                >
                  A–A 剖视
                </button>
              )}
              <button
                type="button"
                onClick={() => setWizardStep(5)}
                className="rf-btn sm pri"
              >
                ③ 窗与螺钉 <ArrowRight className="h-3 w-3" />
              </button>
            </div>
                </>
  )
}
