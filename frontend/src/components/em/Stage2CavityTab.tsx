import { useRef, useState } from 'react'
import { ArrowRight, ChevronDown, ChevronRight, Layers, RotateCcw, Sparkles, Wand2 } from 'lucide-react'
import {
  buildFullRecommendedCavityPatch,
  computeCavityRecommendations,
} from '../../lib/cavityRecommendation'
import {
  TOP_DIELECTRIC_PRESETS,
  type TopDielectricPreset,
  getTopDielectricPresetInfo,
  recommendTopDielectricRingDims,
  resolveEffectiveTopDielectricDims,
} from '../../lib/payloads/coaxDielectric'
import type {
  CavityCrossSection,
  CavityDesignConfig,
  PostCrossSection,
  ScrewMetalMaterial,
} from '../../store/useFilterStore'
import { NumericInput } from '../NumericInput'
import { MaterialDualSwatch } from './MaterialDualSwatch'
import {
  METRIC_SCREW_PRESETS,
  type MiniaturizeSolveSummary,
  POST_STYLES,
  type SingleUnitSimData,
  formatMetricScrewTag,
  recommendMetricScrewByFreq,
  recommendWallThicknesses,
} from './emTypes'

function RecChip({
  label,
  title,
  warn = false,
  onApply,
}: {
  label: string
  title: string
  warn?: boolean
  onApply: () => void
}) {
  return (
    <button
      type="button"
      onClick={(e) => {
        e.preventDefault()
        e.stopPropagation()
        onApply()
      }}
      title={`${title}（点击一键填入推荐值）`}
      className="rounded px-1 py-0 text-[9.5px] leading-[15px] font-mono cursor-pointer whitespace-nowrap shrink-0 transition"
      style={{
        background: warn ? 'var(--wa-s)' : 'var(--ac-s)',
        color: warn ? 'var(--wa-tx)' : 'var(--ac-tx)',
        border: `1px solid ${warn ? 'var(--wa)' : 'var(--ac-l)'}`,
      }}
    >
      {label}
    </button>
  )
}

export interface Stage2CavityTabProps {
  spec: { center_freq_mhz: number; order: number }
  cavityConfig: CavityDesignConfig
  setCavityConfig: (patch: Partial<CavityDesignConfig>) => void
  unitSim: SingleUnitSimData | null
  solvingRod: boolean
  miniaturizeSummary?: MiniaturizeSolveSummary | null
  solveRodLengthToTarget: (
    solveMode?: 'fixed_height' | 'fixed_gap_miniaturize',
    targetResidualAirGapMm?: number,
  ) => Promise<MiniaturizeSolveSummary | null>
  setWizardStep: (step: 1 | 2 | 3 | 4 | 5) => void
  onResetFromSpec?: () => void
  notify: (kind: 'info' | 'success' | 'warning' | 'error', msg: string) => void
  isBoxGridLayout?: boolean
  isCulDeSacLayout?: boolean
  isCascadedTripletLayout?: boolean
  isFoldedLayout?: boolean
  isOpenChannel?: boolean
  activeScrewSummary?: { hasActive: boolean; maxDiameterMm: number }
}

export function Stage2CavityTab({
  spec,
  cavityConfig,
  setCavityConfig,
  unitSim,
  solvingRod,
  miniaturizeSummary = null,
  solveRodLengthToTarget,
  setWizardStep,
  onResetFromSpec,
  notify,
  isBoxGridLayout = false,
  isCulDeSacLayout = false,
  isCascadedTripletLayout = false,
  isFoldedLayout = false,
  isOpenChannel,
  activeScrewSummary,
}: Stage2CavityTabProps) {
  const effOpenChannel =
    isOpenChannel ??
    (!isFoldedLayout &&
      !isBoxGridLayout &&
      !isCulDeSacLayout &&
      !isCascadedTripletLayout &&
      cavityConfig.crossCouplingStyle === 'interdigital_inline' &&
      cavityConfig.channelMode === 'open_channel')
  const isZxSplit =
    !isFoldedLayout &&
    !isBoxGridLayout &&
    !isCulDeSacLayout &&
    !isCascadedTripletLayout &&
    (effOpenChannel ||
      cavityConfig.postStyle === 't_shaped_sir' ||
      cavityConfig.crossCouplingStyle === 'interdigital_inline')
  const hasActiveScrews =
    activeScrewSummary?.hasActive ?? cavityConfig.tuningScrewDepthMm > 0.005
  const wallOpts = {
    splitPlane: (isZxSplit ? 'ZX' : 'XY') as 'ZX' | 'XY',
    hasActiveTuningScrews: hasActiveScrews,
  }
  const rec = computeCavityRecommendations(spec.center_freq_mhz, cavityConfig, wallOpts)
  const [mechAdvancedOpen, setMechAdvancedOpen] = useState(false)

  const currentMiniSig = [
    spec.center_freq_mhz,
    cavityConfig.cavityWidthMm,
    cavityConfig.cavityHeightMm,
    cavityConfig.rodDiameterMm,
    cavityConfig.rodLengthMm,
    cavityConfig.topDielEnabled,
    cavityConfig.topDielEr,
    cavityConfig.topDielOdMm ?? 'auto',
    cavityConfig.topDielIdMm ?? 'auto',
    cavityConfig.topDielThicknessMm,
    cavityConfig.topDielTargetAirGapMm,
    cavityConfig.tuningScrewDiameterMm,
    cavityConfig.tuningScrewDepthMm,
  ].join('|')
  const lastMiniRef = useRef<{ summary: MiniaturizeSolveSummary | null; sig: string }>({
    summary: null,
    sig: '',
  })
  if (miniaturizeSummary !== lastMiniRef.current.summary) {
    lastMiniRef.current = { summary: miniaturizeSummary, sig: currentMiniSig }
  }
  const activeMiniSummary =
    miniaturizeSummary && lastMiniRef.current.sig === currentMiniSig
      ? miniaturizeSummary
      : null

  const outOfRange = (val: number, minV: number, maxV: number) =>
    Number.isFinite(val) && (val < minV - 1e-4 || val > maxV + 1e-4)

  const isRoundStraight =
    cavityConfig.postStyle === 'straight_rod' &&
    cavityConfig.postCrossSection === 'circular'
  const topGapNow = Math.max(0.12, cavityConfig.cavityHeightMm - cavityConfig.rodLengthMm)
  const dielRec = recommendTopDielectricRingDims({
    cavityWidthMm: cavityConfig.cavityWidthMm,
    rodDiameterMm: cavityConfig.rodDiameterMm,
    topGapMm: topGapNow,
    tuningScrewDiameterMm: cavityConfig.tuningScrewDiameterMm,
    tuningScrewDepthMm: cavityConfig.tuningScrewDepthMm,
  })
  const dielEff = resolveEffectiveTopDielectricDims({
    cfg: cavityConfig,
    cavityWidthMm: cavityConfig.cavityWidthMm,
    cavityHeightMm: cavityConfig.cavityHeightMm,
    rodDiameterMm: cavityConfig.rodDiameterMm,
    rodLengthMm: cavityConfig.rodLengthMm,
    tuningScrewDiameterMm: cavityConfig.tuningScrewDiameterMm,
    tuningScrewDepthMm: cavityConfig.tuningScrewDepthMm,
  })
  const rodMinAirGap = cavityConfig.cavityHeightMm < 5 ? 0.15 : 0.3
  const rodDielReserve = isRoundStraight && dielEff.enabled ? dielEff.thicknessMm : 0
  const maxRodLengthMm = Number(
    Math.max(0.25, cavityConfig.cavityHeightMm - rodDielReserve - rodMinAirGap).toFixed(3),
  )

  const handleApplyFullRecommended = () => {
    const hadTopDiel = cavityConfig.topDielEnabled
    const patch = buildFullRecommendedCavityPatch(spec.center_freq_mhz, cavityConfig, wallOpts)
    setCavityConfig(hadTopDiel ? { ...patch, topDielEnabled: false } : patch)
    notify(
      'success',
      `已按 f₀=${spec.center_freq_mhz} MHz 套用纯空气 λ₀/4 推荐单腔与可加工 Z 字支架 (b=${patch.cavityWidthMm}×H=${patch.cavityHeightMm}, a=${patch.rodDiameterMm}, L=${patch.rodLengthMm}, 臂厚=${patch.tapArmThicknessMm}, 距壁=${patch.tapWallClearanceMm} mm)${
        hadTopDiel ? '；已自动关闭顶端陶瓷加载以避免过载尺寸失配' : ''
      }`,
    )
  }

  return (
                <>
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="font-semibold truncate" style={{ color: 'var(--t0)' }}>
                      ① 单腔与谐振柱
                    </span>
                    <div className="flex items-center gap-1 shrink-0">
                      <span className="rf-tag cy">f₀ {spec.center_freq_mhz}</span>
                      {onResetFromSpec && (
                        <button
                          type="button"
                          onClick={onResetFromSpec}
                          className="rf-btn sm ghost px-1.5"
                          title="根据当前阶段 ① 综合指标重新初始化腔体尺寸"
                        >
                          <RotateCcw className="h-3 w-3" /> 重置
                        </button>
                      )}
                    </div>
                  </div>

            {/* Cross section & V5.1 Dual Metallic Swatches */}
            <div className="space-y-2.5">
              <label className="block space-y-1">
                <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                  腔体截面形状
                </span>
                <select
                  value={effOpenChannel ? 'square' : cavityConfig.crossSection}
                  onChange={(e) => {
                    const nextCs = e.target.value as CavityCrossSection
                    if (
                      nextCs === 'circular' &&
                      !effOpenChannel &&
                      cavityConfig.channelMode === 'open_channel'
                    ) {
                      setCavityConfig({ crossSection: nextCs, channelMode: 'iris_septum' })
                    } else {
                      setCavityConfig({ crossSection: nextCs })
                    }
                  }}
                  className="rf-inp w-full"
                >
                  <option value="square">方形腔体 (Square)</option>
                  <option value="circular" disabled={effOpenChannel}>
                    {effOpenChannel
                      ? '圆形腔体 (无隔墙直通腔仅限矩形槽)'
                      : '圆形腔体 (Circular)'}
                  </option>
                </select>
              </label>

              {(effOpenChannel || cavityConfig.crossSection === 'square') && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-[10.5px]">
                    <span
                      className="truncate"
                      style={{ color: 'var(--t2)' }}
                      title="内腔倒角/圆弧 R（默认 0 为直角内腔，设置后同步至全腔 3D CAD / STEP / DXF 与 HFSS）"
                    >
                      内腔圆角 R
                    </span>
                    <div className="inline-flex items-center gap-1 shrink-0">
                      {[0, 2, 3].map((rOpt) => (
                        <button
                          key={rOpt}
                          type="button"
                          onClick={() => setCavityConfig({ cavityCornerRadiusMm: rOpt })}
                          className="px-1.5 py-0.5 rounded text-[9.5px] font-mono cursor-pointer transition"
                          style={{
                            background:
                              Math.abs(cavityConfig.cavityCornerRadiusMm - rOpt) < 0.05
                                ? 'var(--ac-s)'
                                : 'var(--s2)',
                            color:
                              Math.abs(cavityConfig.cavityCornerRadiusMm - rOpt) < 0.05
                                ? 'var(--ac)'
                                : 'var(--t2)',
                            border: `1px solid ${
                              Math.abs(cavityConfig.cavityCornerRadiusMm - rOpt) < 0.05
                                ? 'var(--ac-l)'
                                : 'var(--ln2)'
                            }`,
                          }}
                        >
                          {rOpt === 0 ? '直角 0' : `R${rOpt}`}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <NumericInput
                      min={0}
                      max={Number(Math.max(0, cavityConfig.cavityWidthMm * 0.22).toFixed(1))}
                      step={0.5}
                      precision={1}
                      value={cavityConfig.cavityCornerRadiusMm}
                      onChange={(v) => setCavityConfig({ cavityCornerRadiusMm: v })}
                      className="rf-inp w-20"
                    />
                    <span
                      className="text-[10px] truncate"
                      style={{ color: 'var(--t3)' }}
                      title="0 为 90° 直角内腔；大于 0 时自动同步至 3D CAD / STEP / DXF 与 HFSS 真空腔圆角"
                    >
                      mm
                    </span>
                  </div>
                </div>
              )}

              <MaterialDualSwatch
                housingMaterial={cavityConfig.material}
                resonatorMaterial={cavityConfig.resonatorMaterial}
                onChangeHousing={(mat) => setCavityConfig({ material: mat })}
                onChangeResonator={(mat) => setCavityConfig({ resonatorMaterial: mat })}
                centerFreqMhz={spec.center_freq_mhz}
                outerDiaMm={cavityConfig.cavityWidthMm}
                innerDiaMm={cavityConfig.rodDiameterMm}
                unloadedQ={unitSim?.unloaded_q}
              />
            </div>

            {/* Resonator Post Cross-Section & Structure Cards */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--t2)]">谐振柱样式</span>
                <div className="inline-flex rounded border border-[var(--ln2)] bg-[var(--s2)] p-0.5 text-[10px]">
                  <button
                    type="button"
                    disabled={cavityConfig.postStyle === 't_shaped_sir'}
                    onClick={() => {
                      if (cavityConfig.postStyle !== 't_shaped_sir') {
                        setCavityConfig({ postCrossSection: 'circular' as PostCrossSection })
                      }
                    }}
                    title={
                      cavityConfig.postStyle === 't_shaped_sir'
                        ? '2.5D T 字型 SIR 线切割柱固有为矩形截面（根部 a×a，顶翼 a×d_hat），不支持圆柱体切换'
                        : '将谐振柱整体切换为圆柱形截面 (Øa)'
                    }
                    className={`px-2 py-0.5 rounded transition ${
                      cavityConfig.postStyle === 't_shaped_sir'
                        ? 'opacity-40 cursor-not-allowed text-[var(--t3)]'
                        : cavityConfig.postCrossSection === 'circular'
                          ? 'bg-[var(--ac-s)] text-[var(--ac-tx)] font-semibold cursor-pointer'
                          : 'text-[var(--t2)] hover:text-[var(--t0)] cursor-pointer'
                    }`}
                  >
                    圆形柱
                  </button>
                  <button
                    type="button"
                    onClick={() => setCavityConfig({ postCrossSection: 'square' as PostCrossSection })}
                    title={
                      cavityConfig.postStyle === 't_shaped_sir'
                        ? '2.5D T 字型 SIR 固定采用矩形截面（根部 a×a，顶翼 a×d_hat）'
                        : '将谐振柱整体切换为方形/矩形柱截面 (□a)'
                    }
                    className={`px-2 py-0.5 rounded cursor-pointer transition ${
                      cavityConfig.postCrossSection === 'square' ||
                      cavityConfig.postStyle === 't_shaped_sir'
                        ? 'bg-[var(--ac-s)] text-[var(--ac-tx)] font-semibold'
                        : 'text-[var(--t2)] hover:text-[var(--t0)]'
                    }`}
                  >
                    {cavityConfig.postStyle === 't_shaped_sir' ? '矩形柱 (T-SIR)' : '方形柱'}
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {POST_STYLES.map((ps) => {
                  const sel = cavityConfig.postStyle === ps.id
                  return (
                    <button
                      key={ps.id}
                      type="button"
                      onClick={() =>
                        setCavityConfig(
                          ps.id === 't_shaped_sir'
                            ? { postStyle: ps.id, postCrossSection: 'square' }
                            : { postStyle: ps.id },
                        )
                      }
                      title={ps.desc}
                      className={`rounded-md border px-2 py-1.5 text-left transition cursor-pointer min-w-0 ${
                        sel
                          ? 'border-[var(--ac)] bg-[var(--ac-s)] text-[var(--ac-tx)]'
                          : 'border-[var(--ln)] bg-[var(--s2)] text-[var(--t1)] hover:border-[var(--ln3)]'
                      }`}
                    >
                      <div className="font-semibold text-[11px] truncate">{ps.title}</div>
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Frequency-Aware Dimension Recommendation Banner */}
            <div
              className="rounded-md px-2 py-1.5 space-y-1 text-[10px]"
              style={{
                background: 'var(--ac-s)',
                border: '1px solid var(--ac-l)',
                color: 'var(--t1)',
              }}
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="font-semibold truncate" style={{ color: 'var(--ac-tx)' }}>
                  f₀={spec.center_freq_mhz} MHz 尺寸参考 (λ₀/4≈{rec.quarterWaveMm.toFixed(1)}mm)
                </span>
                <button
                  type="button"
                  onClick={handleApplyFullRecommended}
                  className="rf-btn sm pri shrink-0"
                  title="根据当前中心频率 f₀ 与谐振柱样式，一键套用推荐的腔宽、腔高、杆径、杆长、螺钉与四面壁厚"
                >
                  <Sparkles className="w-3 h-3" /> 一键推荐全腔
                </button>
              </div>
              <div className="rf-mono text-[9.5px] flex flex-wrap gap-x-2 gap-y-0.5" style={{ color: 'var(--t2)' }}>
                <span>腔宽 {rec.cavityWidthMm.min}~{rec.cavityWidthMm.max}</span>
                <span>腔高 {rec.cavityHeightMm.min}~{rec.cavityHeightMm.max}</span>
                <span
                  style={{
                    color: rec.baStatus === 'optimal' ? 'var(--ok-tx)' : 'var(--wa-tx)',
                  }}
                  title="同轴腔体最大无载 Qu 黄金比 b/a ≈ 3.3~3.6"
                >
                  b/a={rec.currentBaRatio.toFixed(2)}
                  {rec.baStatus === 'narrow' ? '(杆偏粗)' : rec.baStatus === 'wide' ? '(杆偏细)' : '(佳)'}
                </span>
              </div>
            </div>

            {/* Key Dimensions */}
            <div className="grid grid-cols-2 gap-2 items-end font-mono tabular-nums">
              <label className="flex flex-col gap-1 min-w-0">
                <div className="flex items-center justify-between gap-1 min-w-0">
                  <span className="text-[var(--t2)] font-sans text-[10.5px] truncate">
                    {cavityConfig.crossSection === 'circular' ? '腔体内径 b (mm)' : '腔宽 b (mm)'}
                  </span>
                  <RecChip
                    label={`荐 ${rec.cavityWidthMm.value}`}
                    title={rec.cavityWidthMm.hint}
                    warn={outOfRange(cavityConfig.cavityWidthMm, rec.cavityWidthMm.min, rec.cavityWidthMm.max)}
                    onApply={() => setCavityConfig({ cavityWidthMm: rec.cavityWidthMm.value })}
                  />
                </div>
                <NumericInput
                  min={1}
                  max={200}
                  step={0.2}
                  precision={2}
                  value={cavityConfig.cavityWidthMm}
                  onChange={(v) => setCavityConfig({ cavityWidthMm: v })}
                  className="rf-inp w-full"
                />
              </label>
              <label className="flex flex-col gap-1 min-w-0">
                <div className="flex items-center justify-between gap-1 min-w-0">
                  <span className="text-[var(--t2)] font-sans text-[10.5px] truncate">腔高 H (mm)</span>
                  <RecChip
                    label={`荐 ${rec.cavityHeightMm.value}`}
                    title={
                      cavityConfig.topDielEnabled
                        ? `当前已启用顶端陶瓷加载，${rec.cavityHeightMm.hint}（纯空气腔参考；请使用下方联合小型化求解）`
                        : rec.cavityHeightMm.hint
                    }
                    warn={
                      cavityConfig.topDielEnabled
                        ? false
                        : outOfRange(cavityConfig.cavityHeightMm, rec.cavityHeightMm.min, rec.cavityHeightMm.max)
                    }
                    onApply={() => setCavityConfig({ cavityHeightMm: rec.cavityHeightMm.value })}
                  />
                </div>
                <NumericInput
                  min={0.8}
                  max={300}
                  step={0.2}
                  precision={2}
                  value={cavityConfig.cavityHeightMm}
                  onChange={(v) => setCavityConfig({ cavityHeightMm: v })}
                  className="rf-inp w-full"
                />
              </label>
              <label className="flex flex-col gap-1 min-w-0">
                <div className="flex items-center justify-between gap-1 min-w-0">
                  <span className="text-[var(--t2)] font-sans text-[10.5px] truncate">
                    {cavityConfig.postCrossSection === 'square' ||
                    cavityConfig.postStyle === 't_shaped_sir'
                      ? '方柱边宽 a (mm)'
                      : '谐振柱径 a (mm)'}
                  </span>
                  <RecChip
                    label={`荐 ${rec.rodDiameterMm.value}`}
                    title={rec.rodDiameterMm.hint}
                    warn={rec.baStatus !== 'optimal'}
                    onApply={() => setCavityConfig({ rodDiameterMm: rec.rodDiameterMm.value })}
                  />
                </div>
                <NumericInput
                  min={0.25}
                  max={Math.max(0.5, cavityConfig.cavityWidthMm - (cavityConfig.cavityWidthMm < 5 ? 0.25 : 1))}
                  step={0.05}
                  precision={2}
                  value={cavityConfig.rodDiameterMm}
                  onChange={(v) => setCavityConfig({ rodDiameterMm: v })}
                  className="rf-inp w-full"
                />
              </label>
              <label className="flex flex-col gap-1 min-w-0">
                <div className="flex items-center justify-between gap-1 min-w-0">
                  <span className="text-[var(--t2)] font-sans text-[10.5px] truncate">谐振柱长 L (mm)</span>
                  <RecChip
                    label={`荐 ${rec.rodLengthMm.value}`}
                    title={
                      cavityConfig.topDielEnabled
                        ? `当前已启用顶端陶瓷加载，${rec.rodLengthMm.hint}（纯空气腔参考；请使用下方联合小型化求解）`
                        : rec.rodLengthMm.hint
                    }
                    warn={
                      cavityConfig.topDielEnabled
                        ? false
                        : outOfRange(cavityConfig.rodLengthMm, rec.rodLengthMm.min, rec.rodLengthMm.max)
                    }
                    onApply={() => setCavityConfig({ rodLengthMm: rec.rodLengthMm.value })}
                  />
                </div>
                <NumericInput
                  min={0.25}
                  max={maxRodLengthMm}
                  step={0.05}
                  precision={3}
                  value={cavityConfig.rodLengthMm}
                  onChange={(v) => setCavityConfig({ rodLengthMm: v })}
                  className="rf-inp w-full"
                />
              </label>

              {(cavityConfig.postStyle === 'top_hat_disk' ||
                cavityConfig.postStyle === 'stepped_sir' ||
                cavityConfig.postStyle === 't_shaped_sir') && (
                <>
                  <label className="flex flex-col gap-1 min-w-0">
                    <div className="flex items-center justify-between gap-1 min-w-0">
                      <span className="text-[var(--t2)] font-sans text-[10.5px] truncate">
                        {cavityConfig.postStyle === 'top_hat_disk'
                          ? '顶台盘直径 (mm)'
                          : cavityConfig.postStyle === 't_shaped_sir'
                            ? 'T型头横向宽 Y (mm)'
                            : '阶梯上段直径 (mm)'}
                      </span>
                      <RecChip
                        label={`荐 ${rec.topHatDiameterMm.value}`}
                        title={rec.topHatDiameterMm.hint}
                        warn={outOfRange(
                          cavityConfig.topHatDiameterMm,
                          rec.topHatDiameterMm.min,
                          rec.topHatDiameterMm.max,
                        )}
                        onApply={() => setCavityConfig({ topHatDiameterMm: rec.topHatDiameterMm.value })}
                      />
                    </div>
                    <NumericInput
                      min={cavityConfig.rodDiameterMm + (cavityConfig.cavityWidthMm < 5 ? 0.1 : 0.5)}
                      max={cavityConfig.cavityWidthMm * 0.85}
                      step={0.05}
                      precision={2}
                      value={cavityConfig.topHatDiameterMm}
                      onChange={(v) => setCavityConfig({ topHatDiameterMm: v })}
                      className="rf-inp w-full"
                    />
                  </label>
                  <label className="flex flex-col gap-1 min-w-0">
                    <div className="flex items-center justify-between gap-1 min-w-0">
                      <span className="text-[var(--t2)] font-sans text-[10.5px] truncate">
                        {cavityConfig.postStyle === 'top_hat_disk' ? '台盘厚度 (mm)' : '阶梯上段高 (mm)'}
                      </span>
                      <RecChip
                        label={`荐 ${rec.topHatThicknessMm.value}`}
                        title={rec.topHatThicknessMm.hint}
                        warn={outOfRange(
                          cavityConfig.topHatThicknessMm,
                          rec.topHatThicknessMm.min,
                          rec.topHatThicknessMm.max,
                        )}
                        onApply={() => setCavityConfig({ topHatThicknessMm: rec.topHatThicknessMm.value })}
                      />
                    </div>
                    <NumericInput
                      min={cavityConfig.rodLengthMm < 2.5 ? 0.12 : 0.5}
                      max={
                        cavityConfig.postStyle === 'stepped_sir' ||
                        cavityConfig.postStyle === 't_shaped_sir'
                          ? Math.max(
                              cavityConfig.rodLengthMm < 2.5 ? 0.12 : 0.5,
                              Number(
                                (cavityConfig.rodLengthMm - (cavityConfig.rodLengthMm < 2.5 ? 0.15 : 0.8)).toFixed(2),
                              ),
                            )
                          : Math.max(
                              cavityConfig.rodLengthMm < 2.5 ? 0.12 : 0.5,
                              Number((cavityConfig.rodLengthMm * 0.48).toFixed(2)),
                            )
                      }
                      step={0.05}
                      precision={2}
                      value={cavityConfig.topHatThicknessMm}
                      onChange={(v) => setCavityConfig({ topHatThicknessMm: v })}
                      className="rf-inp w-full"
                    />
                  </label>
                </>
              )}

              {cavityConfig.postStyle === 'hollow_post' && (
                <>
                  <label className="flex flex-col gap-1 min-w-0">
                    <div className="flex items-center justify-between gap-1 min-w-0">
                      <span className="text-[var(--t2)] font-sans text-[10.5px] truncate">顶部挖空内孔径 (mm)</span>
                      <RecChip
                        label={`荐 ${rec.hollowBoreDiameterMm.value}`}
                        title={rec.hollowBoreDiameterMm.hint}
                        warn={outOfRange(
                          cavityConfig.hollowBoreDiameterMm,
                          rec.hollowBoreDiameterMm.min,
                          rec.hollowBoreDiameterMm.max,
                        )}
                        onApply={() => setCavityConfig({ hollowBoreDiameterMm: rec.hollowBoreDiameterMm.value })}
                      />
                    </div>
                    <NumericInput
                      min={cavityConfig.cavityWidthMm < 5 ? 0.15 : 1.5}
                      max={Math.max(
                        cavityConfig.cavityWidthMm < 5 ? 0.25 : 2,
                        Number((cavityConfig.rodDiameterMm - (cavityConfig.cavityWidthMm < 5 ? 0.15 : 0.6)).toFixed(2)),
                      )}
                      step={cavityConfig.cavityWidthMm < 5 ? 0.05 : 0.2}
                      precision={2}
                      value={cavityConfig.hollowBoreDiameterMm}
                      onChange={(v) => setCavityConfig({ hollowBoreDiameterMm: v })}
                      className="rf-inp w-full"
                    />
                  </label>
                  <label className="flex flex-col gap-1 min-w-0">
                    <div className="flex items-center justify-between gap-1 min-w-0">
                      <span className="text-[var(--t2)] font-sans text-[10.5px] truncate">
                        挖空深度 (mm) · 底实 {Math.max(0.15, cavityConfig.rodLengthMm - cavityConfig.hollowBoreDepthMm).toFixed(1)}
                      </span>
                      <RecChip
                        label={`荐 ${rec.hollowBoreDepthMm.value}`}
                        title={rec.hollowBoreDepthMm.hint}
                        warn={outOfRange(
                          cavityConfig.hollowBoreDepthMm,
                          rec.hollowBoreDepthMm.min,
                          rec.hollowBoreDepthMm.max,
                        )}
                        onApply={() => setCavityConfig({ hollowBoreDepthMm: rec.hollowBoreDepthMm.value })}
                      />
                    </div>
                    <NumericInput
                      min={cavityConfig.rodLengthMm < 2.5 ? 0.15 : 1.0}
                      max={Math.max(
                        cavityConfig.rodLengthMm < 2.5 ? 0.25 : 1.5,
                        Number((cavityConfig.rodLengthMm - (cavityConfig.rodLengthMm < 2.5 ? 0.15 : 1.2)).toFixed(2)),
                      )}
                      step={cavityConfig.rodLengthMm < 2.5 ? 0.05 : 0.5}
                      precision={2}
                      value={cavityConfig.hollowBoreDepthMm}
                      onChange={(v) => setCavityConfig({ hollowBoreDepthMm: v })}
                      className="rf-inp w-full"
                    />
                  </label>
                </>
              )}
            </div>

            {/* Collapsible Mechanical Wall Thickness & Global Screw Benchmark (P1-16 / P2-02 / P2-12) */}
            <div
              className="rounded-md border overflow-hidden"
              style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
            >
              <button
                type="button"
                onClick={() => setMechAdvancedOpen((v) => !v)}
                className="w-full px-2 py-1.5 flex items-center justify-between gap-2 text-left cursor-pointer hover:brightness-105 transition"
                style={{ background: 'var(--s2)', color: 'var(--t1)' }}
              >
                <span className="inline-flex items-center gap-1 text-[11px] font-medium min-w-0 truncate">
                  {mechAdvancedOpen ? (
                    <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--t3)]" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--t3)]" />
                  )}
                  <span className="truncate">分面壁厚与螺钉基准（高级）</span>
                </span>
                <span className="rf-mono text-[9.5px] shrink-0" style={{ color: 'var(--t3)' }}>
                  底{cavityConfig.wallThicknessMm}/盖{cavityConfig.coverThicknessMm ?? cavityConfig.wallThicknessMm}mm ·{' '}
                  {formatMetricScrewTag(cavityConfig.tuningScrewDiameterMm)}
                </span>
              </button>

              {mechAdvancedOpen && (
                <div
                  className="p-2 space-y-2 border-t font-mono tabular-nums"
                  style={{ borderColor: 'var(--ln)' }}
                >
                  <div className="flex items-center justify-between gap-2 text-[10px] font-sans">
                    <span style={{ color: 'var(--t3)' }}>
                      逐腔/逐窗异质规格与旋深微调请前往 Tab ③
                    </span>
                    <button
                      type="button"
                      onClick={() => setWizardStep(5)}
                      className="rf-btn sm ghost px-1.5 shrink-0"
                    >
                      去 ③ 窗与螺钉 →
                    </button>
                  </div>

                  <div className="grid grid-cols-2 gap-2 items-end">
                    <div className="flex flex-col gap-1 min-w-0">
                      <div className="flex items-center justify-between gap-1 min-w-0">
                        <span
                          className="text-[var(--t2)] font-sans text-[10.5px] truncate"
                          title="统一调谐螺钉规格"
                        >
                          调谐螺钉规格
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            const screwRec = recommendMetricScrewByFreq(
                              spec.center_freq_mhz,
                              cavityConfig.cavityWidthMm,
                              cavityConfig.rodDiameterMm,
                            )
                            setCavityConfig({ tuningScrewDiameterMm: screwRec.d })
                            notify('info', `已按中心频率 ${spec.center_freq_mhz} MHz 建议设为 ${screwRec.label} (Ø${screwRec.d}mm)`)
                          }}
                          className="rounded border border-[var(--ac-l)] bg-[var(--ac-s)] hover:bg-[var(--ac-m)] px-1 py-0 text-[9.5px] leading-[15px] font-mono text-[var(--ac-tx)] cursor-pointer whitespace-nowrap shrink-0"
                          title={`按当前中心频率 ${spec.center_freq_mhz} MHz 建议调谐螺钉 ${rec.tuningScrew.label} (Ø${rec.tuningScrew.d}mm)`}
                        >
                          荐 {rec.tuningScrew.label}
                        </button>
                      </div>
                      {(() => {
                        const matchedPreset = METRIC_SCREW_PRESETS.find(
                          (p) => Math.abs(p.d - cavityConfig.tuningScrewDiameterMm) <= 0.03,
                        )
                        const selectVal = matchedPreset ? String(matchedPreset.d) : 'custom'
                        return (
                          <div className="space-y-1">
                            <select
                              value={selectVal}
                              onChange={(e) => {
                                const raw = e.target.value
                                if (raw === 'custom') {
                                  const customD = matchedPreset
                                    ? Number(Math.max(0.6, matchedPreset.d + 0.05).toFixed(2))
                                    : cavityConfig.tuningScrewDiameterMm
                                  setCavityConfig({ tuningScrewDiameterMm: customD })
                                } else {
                                  setCavityConfig({ tuningScrewDiameterMm: Number(raw) })
                                }
                              }}
                              className="rf-inp w-full"
                            >
                              {METRIC_SCREW_PRESETS.map((p) => (
                                <option key={`tune-def-${p.label}`} value={String(p.d)}>
                                  {p.label} (Ø{p.d.toFixed(1)} mm)
                                </option>
                              ))}
                              <option value="custom">
                                自定义直径 (Ø{cavityConfig.tuningScrewDiameterMm.toFixed(2)} mm)
                              </option>
                            </select>
                            {selectVal === 'custom' && (
                              <NumericInput
                                min={0.6}
                                max={12}
                                step={0.05}
                                precision={2}
                                value={cavityConfig.tuningScrewDiameterMm}
                                onChange={(v) => setCavityConfig({ tuningScrewDiameterMm: v })}
                                className="rf-inp w-full"
                              />
                            )}
                          </div>
                        )
                      })()}
                    </div>

                    {!effOpenChannel && (
                      <label className="flex flex-col gap-1 min-w-0">
                        <div className="flex items-center justify-between gap-1 min-w-0">
                          <span
                            className="text-[var(--t2)] font-sans text-[10.5px] truncate"
                            title="默认沿用单腔统一调谐螺钉规格；高频防破孔时可单独设耦合螺钉更小（如 M1.6 调谐 + M1.2 耦合），单腔/单窗可在 Step 3/5 覆盖"
                          >
                            耦合螺钉规格
                          </span>
                          <RecChip
                            label={`荐 ${rec.irisScrew.label}`}
                            title={`按当前频段与窗口尺寸推荐耦合螺钉 ${rec.irisScrew.label} (Ø${rec.irisScrew.d}mm)`}
                            onApply={() =>
                              setCavityConfig({
                                irisScrewDiameterMm:
                                  Math.abs(rec.irisScrew.d - cavityConfig.tuningScrewDiameterMm) <= 0.03
                                    ? null
                                    : rec.irisScrew.d,
                              })
                            }
                          />
                        </div>
                        <select
                          value={cavityConfig.irisScrewDiameterMm === null ? 'inherit' : String(cavityConfig.irisScrewDiameterMm)}
                          onChange={(e) => {
                            const val = e.target.value
                            setCavityConfig({
                              irisScrewDiameterMm: val === 'inherit' ? null : Number(val),
                            })
                          }}
                          className="rf-inp w-full"
                        >
                          <option value="inherit">
                            同调谐 ({formatMetricScrewTag(cavityConfig.tuningScrewDiameterMm)})
                          </option>
                          {METRIC_SCREW_PRESETS.map((p) => (
                            <option key={`ir-def-${p.label}`} value={String(p.d)}>
                              {p.label} (Ø{p.d.toFixed(1)} mm)
                            </option>
                          ))}
                        </select>
                      </label>
                    )}

                    <label className="flex flex-col gap-1 min-w-0">
                      <div className="flex items-center justify-between gap-1 min-w-0">
                        <span
                          className="text-[var(--t2)] font-sans text-[10.5px] truncate"
                          title="应用于全机谐振调谐螺钉与耦合螺钉的 3D/STEP/HFSS 表面导体材质"
                        >
                          螺钉材质
                        </span>
                        <RecChip
                          label={rec.screwMaterial.id === 'invar_silver' ? '荐 殷钢' : '荐 镀银'}
                          title={`推荐 ${rec.screwMaterial.label}：${rec.screwMaterial.reason}`}
                          onApply={() => setCavityConfig({ screwMaterial: rec.screwMaterial.id })}
                        />
                      </div>
                      <select
                        value={cavityConfig.screwMaterial}
                        onChange={(e) =>
                          setCavityConfig({ screwMaterial: e.target.value as ScrewMetalMaterial })
                        }
                        className="rf-inp w-full"
                      >
                        <option value="silver">镀银黄铜</option>
                        <option value="invar_silver">殷钢镀银 (Invar36)</option>
                        <option value="copper">无氧紫铜</option>
                        <option value="brass">裸黄铜 (C360)</option>
                        <option value="stainless_steel">304 不锈钢</option>
                      </select>
                    </label>

                    <label className="flex flex-col gap-1 min-w-0">
                      <div className="flex items-center justify-between gap-1 min-w-0">
                        <span
                          className="text-[var(--t2)] font-sans text-[10.5px] truncate"
                          title="谐振柱支撑底壁厚（高频夹具测试 ~2.0 mm 即可，低频大腔 3.5-4.0 mm 提供机械强度）"
                        >
                          底壁厚 t_wall (mm)
                        </span>
                        <RecChip
                          label={`荐 ${rec.walls.wallThicknessMm}`}
                          title={`按当前腔宽 ${cavityConfig.cavityWidthMm}mm 与螺钉规格推荐 t_wall = ${rec.walls.wallThicknessMm} mm`}
                          onApply={() => setCavityConfig({ wallThicknessMm: rec.walls.wallThicknessMm })}
                        />
                      </div>
                      <NumericInput
                        min={0.5}
                        max={30}
                        step={0.2}
                        precision={2}
                        value={cavityConfig.wallThicknessMm}
                        onChange={(v) => setCavityConfig({ wallThicknessMm: v })}
                        className="rf-inp w-full"
                      />
                    </label>
                    <label className="flex flex-col gap-1 min-w-0">
                      <div className="flex items-center justify-between gap-1 min-w-0">
                        <span
                          className="text-[var(--t2)] font-sans text-[10.5px] truncate"
                          title="常规光滑盖板厚度（一般 1.0 - 1.5 mm 即可，留空则沿用 t_wall）"
                        >
                          盖板 t_cover (mm)
                        </span>
                        <RecChip
                          label={`荐 ${rec.walls.coverThicknessMm}`}
                          title={`光滑盖板推荐厚度 t_cover = ${rec.walls.coverThicknessMm} mm`}
                          onApply={() => setCavityConfig({ coverThicknessMm: rec.walls.coverThicknessMm })}
                        />
                      </div>
                      <NumericInput
                        min={0.4}
                        max={10}
                        step={0.1}
                        precision={2}
                        value={cavityConfig.coverThicknessMm ?? cavityConfig.wallThicknessMm}
                        onChange={(v) => setCavityConfig({ coverThicknessMm: v })}
                        className="rf-inp w-full"
                      />
                    </label>
                    <label className="flex flex-col gap-1 min-w-0">
                      <div className="flex items-center justify-between gap-1 min-w-0">
                        <span
                          className="text-[var(--t2)] font-sans text-[10.5px] truncate"
                          title="非端口固定侧壁厚（高频测试夹具 ~1.5 mm，低频大腔 3-4 mm）"
                        >
                          侧壁 t_side (mm)
                        </span>
                        <RecChip
                          label={`荐 ${rec.walls.sideWallThicknessMm}`}
                          title={`非端口侧壁推荐厚度 t_side = ${rec.walls.sideWallThicknessMm} mm`}
                          onApply={() => setCavityConfig({ sideWallThicknessMm: rec.walls.sideWallThicknessMm })}
                        />
                      </div>
                      <NumericInput
                        min={0.4}
                        max={30}
                        step={0.1}
                        precision={2}
                        value={cavityConfig.sideWallThicknessMm ?? cavityConfig.wallThicknessMm}
                        onChange={(v) => setCavityConfig({ sideWallThicknessMm: v })}
                        className="rf-inp w-full"
                      />
                    </label>
                    <label className="flex flex-col gap-1 min-w-0">
                      <div className="flex items-center justify-between gap-1 min-w-0">
                        <span
                          className="text-[var(--t2)] font-sans text-[10.5px] truncate"
                          title="绝缘子穿墙壁厚（按玻珠/PTFE绝缘子长度自动匹配，同步作为 HFSS WavePort 去嵌入距离）"
                        >
                          穿墙壁 t_port (mm)
                        </span>
                        <RecChip
                          label={`荐 ${rec.walls.portWallThicknessMm}`}
                          title={`按当前玻珠/绝缘子长度自动推荐穿墙壁厚 t_port = ${rec.walls.portWallThicknessMm} mm`}
                          onApply={() => setCavityConfig({ portWallThicknessMm: rec.walls.portWallThicknessMm })}
                        />
                      </div>
                      <NumericInput
                        min={0.4}
                        max={30}
                        step={0.1}
                        precision={2}
                        value={cavityConfig.portWallThicknessMm ?? cavityConfig.wallThicknessMm}
                        onChange={(v) => setCavityConfig({ portWallThicknessMm: v })}
                        className="rf-inp w-full"
                      />
                    </label>
                    <div className="flex items-end">
                      <button
                        type="button"
                        onClick={() => {
                          const screwDia =
                            activeScrewSummary?.maxDiameterMm ?? cavityConfig.tuningScrewDiameterMm
                          setCavityConfig(
                            recommendWallThicknesses(
                              cavityConfig.cavityWidthMm,
                              cavityConfig.feedthroughPreset,
                              cavityConfig.feedthroughSleeveDiameterMm,
                              {
                                splitPlane: isZxSplit ? 'ZX' : 'XY',
                                tuningScrewDiameterMm: screwDia,
                                hasActiveTuningScrews: hasActiveScrews,
                              },
                            ),
                          )
                        }}
                        className="rf-btn sm w-full justify-center h-[24px] font-sans"
                        title="按腔体频段（盖板 1.2-1.5 mm / 高频夹具 2.0 mm / 低频加强）与当前绝缘子属性一键推荐分面壁厚"
                      >
                        推荐分面壁厚
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Phase 1 Coaxial Top-End Localized Dielectric Ring Loading Card */}
            {(() => {
              const handleToggleTopDiel = (enabled: boolean) => {
                if (enabled) {
                  const recInit = recommendTopDielectricRingDims({
                    cavityWidthMm: cavityConfig.cavityWidthMm,
                    rodDiameterMm: cavityConfig.rodDiameterMm,
                    topGapMm: topGapNow,
                    tuningScrewDiameterMm: cavityConfig.tuningScrewDiameterMm,
                    tuningScrewDepthMm: cavityConfig.tuningScrewDepthMm,
                  })
                  const patch: Partial<CavityDesignConfig> = {
                    topDielEnabled: true,
                    postStyle: 'straight_rod',
                    postCrossSection: 'circular',
                    topDielOdMm: cavityConfig.topDielOdMm ?? null,
                    topDielIdMm: cavityConfig.topDielIdMm ?? null,
                    topDielThicknessMm: Math.min(
                      Math.max(0.1, topGapNow - (cavityConfig.cavityWidthMm < 5 ? 0.1 : 0.15)),
                      cavityConfig.topDielThicknessMm || recInit.thicknessMm,
                    ),
                    topDielTargetAirGapMm: cavityConfig.topDielTargetAirGapMm || recInit.targetAirGapMm,
                  }
                  setCavityConfig(patch)
                  if (!isRoundStraight) {
                    notify(
                      'info',
                      '已切换为圆形直柱并启用顶端陶瓷环加载（一期 MVP 面向圆直柱 + 贴柱顶陶瓷环）。',
                    )
                  }
                } else {
                  setCavityConfig({ topDielEnabled: false })
                }
              }
              const handleMiniaturizeSolve = async () => {
                const res = await solveRodLengthToTarget(
                  'fixed_gap_miniaturize',
                  cavityConfig.topDielTargetAirGapMm,
                )
                if (res) {
                  notify(
                    'success',
                    `固定气隙联合小型化完成：杆长 ${res.rodLengthMm.toFixed(2)} mm（-${res.rodReductionPct.toFixed(1)}%），腔高 ${res.cavityHeightMm.toFixed(2)} mm（-${res.heightReductionPct.toFixed(1)}%）。`,
                  )
                }
              }
              return (
                <div
                  className="rounded-md border p-2 space-y-2"
                  style={{
                    background: cavityConfig.topDielEnabled ? 'var(--s2)' : 'var(--s1)',
                    borderColor: cavityConfig.topDielEnabled ? 'var(--ac-l)' : 'var(--ln)',
                  }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <label className="flex items-center gap-1.5 cursor-pointer min-w-0">
                      <input
                        type="checkbox"
                        checked={cavityConfig.topDielEnabled}
                        onChange={(e) => handleToggleTopDiel(e.target.checked)}
                        className="accent-[var(--ac)] cursor-pointer"
                      />
                      <Layers className="h-3.5 w-3.5 shrink-0 text-[var(--ac-tx)]" />
                      <span className="text-[11px] font-medium text-[var(--t1)] truncate">
                        顶端介质加载（陶瓷环小型化）
                      </span>
                    </label>
                    <span
                      className="rounded px-1.5 py-0.5 text-[9.5px] font-mono shrink-0"
                      style={{
                        background: cavityConfig.topDielEnabled ? 'var(--ac-s)' : 'var(--s2)',
                        color: cavityConfig.topDielEnabled ? 'var(--ac-tx)' : 'var(--t3)',
                        border: `1px solid ${cavityConfig.topDielEnabled ? 'var(--ac-l)' : 'var(--ln)'}`,
                      }}
                    >
                      {cavityConfig.topDielEnabled
                        ? `εr=${cavityConfig.topDielEr.toFixed(2)}`
                        : '圆直柱可用'}
                    </span>
                  </div>

                  {cavityConfig.topDielEnabled && (
                    <div className="space-y-2 pt-1 border-t" style={{ borderColor: 'var(--ln)' }}>
                      {/* Material preset + er / tan_d */}
                      <div className="grid grid-cols-2 gap-1.5">
                        <label className="flex flex-col gap-1 col-span-2 min-w-0">
                          <span className="text-[10px] text-[var(--t2)]">陶瓷材质预设</span>
                          <select
                            value={cavityConfig.topDielPreset}
                            onChange={(e) => {
                              const presetId = e.target.value as TopDielectricPreset
                              if (presetId === 'custom') {
                                setCavityConfig({ topDielPreset: 'custom' })
                              } else {
                                const info = getTopDielectricPresetInfo(presetId)
                                setCavityConfig({
                                  topDielPreset: info.id,
                                  topDielEr: info.er,
                                  topDielTanD: info.tanD,
                                })
                              }
                            }}
                            className="rf-inp w-full"
                          >
                            {TOP_DIELECTRIC_PRESETS.map((p) => (
                              <option key={p.id} value={p.id}>
                                {p.label}
                              </option>
                            ))}
                          </select>
                        </label>
                        <label className="flex flex-col gap-1 min-w-0">
                          <span className="text-[10px] text-[var(--t2)]">介电常数 εr</span>
                          <NumericInput
                            min={1.0}
                            max={200.0}
                            step={0.2}
                            precision={2}
                            value={cavityConfig.topDielEr}
                            onChange={(v) =>
                              setCavityConfig({ topDielPreset: 'custom', topDielEr: v })
                            }
                            className="rf-inp w-full"
                          />
                        </label>
                        <label className="flex flex-col gap-1 min-w-0">
                          <span className="text-[10px] text-[var(--t2)]">损耗角正切 tanδ</span>
                          <NumericInput
                            min={0.0}
                            max={0.2}
                            step={0.0001}
                            precision={5}
                            value={cavityConfig.topDielTanD}
                            onChange={(v) =>
                              setCavityConfig({ topDielPreset: 'custom', topDielTanD: v })
                            }
                            className="rf-inp w-full"
                          />
                        </label>
                      </div>

                      {/* Ceramic ring dimensions */}
                      <div className="grid grid-cols-2 gap-1.5">
                        <label className="flex flex-col gap-1 min-w-0">
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-[10px] text-[var(--t2)] truncate">陶瓷外径 OD (mm)</span>
                            <RecChip
                              label={`荐 ${dielRec.odMm}`}
                              title={`恢复自适应匹配柱径 OD = ${dielRec.odMm} mm`}
                              onApply={() => setCavityConfig({ topDielOdMm: null })}
                            />
                          </div>
                          <NumericInput
                            min={0.4}
                            max={Math.max(0.6, cavityConfig.cavityWidthMm - 0.6)}
                            step={0.1}
                            precision={2}
                            value={dielEff.odMm}
                            onChange={(v) => setCavityConfig({ topDielOdMm: v })}
                            className="rf-inp w-full"
                          />
                        </label>
                        <label className="flex flex-col gap-1 min-w-0">
                          <div className="flex items-center justify-between gap-1">
                            <span
                              className="text-[10px] text-[var(--t2)] truncate"
                              title="中心通孔直径，需大于调谐螺钉外径留出防碰撞裕量"
                            >
                              穿钉内孔 ID (mm)
                            </span>
                            <RecChip
                              label={`荐 ${dielRec.idMm}`}
                              title={`恢复自适应按调谐螺钉自动留足穿孔间隙 ID = ${dielRec.idMm} mm`}
                              onApply={() => setCavityConfig({ topDielIdMm: null })}
                            />
                          </div>
                          <NumericInput
                            min={0.0}
                            max={Math.max(0.0, dielEff.odMm - 0.4)}
                            step={0.1}
                            precision={2}
                            value={dielEff.idMm}
                            onChange={(v) => setCavityConfig({ topDielIdMm: v })}
                            className="rf-inp w-full"
                          />
                        </label>
                        <label className="flex flex-col gap-1 min-w-0">
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-[10px] text-[var(--t2)] truncate">陶瓷厚度 t_d (mm)</span>
                            <RecChip
                              label={`荐 ${dielRec.thicknessMm}`}
                              title={`按当前顶隙推荐陶瓷厚度 t_d = ${dielRec.thicknessMm} mm`}
                              onApply={() =>
                                setCavityConfig({ topDielThicknessMm: dielRec.thicknessMm })
                              }
                            />
                          </div>
                          <NumericInput
                            min={0.05}
                            max={Math.max(0.1, topGapNow - 0.12)}
                            step={0.1}
                            precision={2}
                            value={dielEff.thicknessMm}
                            onChange={(v) => setCavityConfig({ topDielThicknessMm: v })}
                            className="rf-inp w-full"
                          />
                        </label>
                        <label className="flex flex-col gap-1 min-w-0">
                          <div className="flex items-center justify-between gap-1">
                            <span
                              className="text-[10px] text-[var(--t2)] truncate"
                              title="联合小型化时保留的顶部残余空气隙 g_air = H - L - t_d"
                            >
                              目标残余气隙 (mm)
                            </span>
                            <RecChip
                              label={`荐 ${dielRec.targetAirGapMm}`}
                              title={`联合小型化推荐残余气隙 ${dielRec.targetAirGapMm} mm`}
                              onApply={() =>
                                setCavityConfig({ topDielTargetAirGapMm: dielRec.targetAirGapMm })
                              }
                            />
                          </div>
                          <NumericInput
                            min={cavityConfig.cavityWidthMm < 5 ? 0.08 : 0.15}
                            max={12.0}
                            step={0.05}
                            precision={2}
                            value={cavityConfig.topDielTargetAirGapMm}
                            onChange={(v) => setCavityConfig({ topDielTargetAirGapMm: v })}
                            className="rf-inp w-full"
                          />
                        </label>
                      </div>

                      {/* Live Q_c / Q_d / Q_u / p_e / air-gap tolerance readout */}
                      {unitSim && (
                        <div
                          className="rounded border px-2 py-1.5 text-[10px] font-mono space-y-1"
                          style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
                        >
                          <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[var(--t2)]">
                            <span>
                              Qc <b className="text-[var(--t1)]">{Math.round(unitSim.q_conductor ?? unitSim.unloaded_q)}</b>
                            </span>
                            <span>
                              Qd{' '}
                              <b className="text-[var(--t1)]">
                                {unitSim.q_dielectric ? Math.round(unitSim.q_dielectric) : '∞'}
                              </b>
                            </span>
                            <span>
                              Qu <b className="text-[var(--ac-tx)]">{Math.round(unitSim.unloaded_q)}</b>
                            </span>
                            <span>
                              pe{' '}
                              <b className="text-[var(--t1)]">
                                {((unitSim.dielectric_pe ?? 0) * 100).toFixed(1)}%
                              </b>
                            </span>
                          </div>
                          <div className="flex flex-wrap items-center justify-between gap-x-2 text-[var(--t3)]">
                            <span>
                              残余气隙 {(unitSim.residual_air_gap_mm ?? dielEff.residualAirGapMm).toFixed(2)} mm
                            </span>
                            {typeof unitSim.air_gap_sensitivity_mhz_per_0p02mm === 'number' && (
                              <span>
                                ±0.02mm 频漂 ≈ ±{unitSim.air_gap_sensitivity_mhz_per_0p02mm.toFixed(1)} MHz
                              </span>
                            )}
                          </div>
                        </div>
                      )}

                      {unitSim?.top_diel_warnings && unitSim.top_diel_warnings.length > 0 && (
                        <div
                          className="rounded border px-2 py-1 text-[10px] leading-snug space-y-0.5"
                          style={{
                            background: 'var(--wa-s)',
                            borderColor: 'var(--wa)',
                            color: 'var(--wa-tx)',
                          }}
                        >
                          {unitSim.top_diel_warnings.map((w, wi) => (
                            <div key={`td-w-${wi}`}>• {w}</div>
                          ))}
                        </div>
                      )}

                      {/* Joint fixed-gap miniaturization action */}
                      <button
                        type="button"
                        disabled={solvingRod}
                        onClick={() => void handleMiniaturizeSolve()}
                        className="rf-btn sm pri w-full justify-center min-w-0"
                        title={`固定残余气隙 ${cavityConfig.topDielTargetAirGapMm.toFixed(2)} mm，联合反算谐振杆长 L 与最小腔高 H 以真正缩小腔体体积（降杆+降腔高 → ${spec.center_freq_mhz} MHz）`}
                      >
                        <Sparkles className="h-3 w-3 shrink-0" />
                        <span className="truncate">
                          {solvingRod
                            ? '联合求解中...'
                            : `固定气隙联合小型化（降杆+降腔高 → ${spec.center_freq_mhz} MHz）`}
                        </span>
                      </button>

                      {activeMiniSummary && activeMiniSummary.solveMode === 'fixed_gap_miniaturize' && (
                        <div className="space-y-1">
                          <div
                            className="rounded border px-2 py-1 text-[10px] font-mono flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5"
                            style={{
                              background: 'var(--ok-s)',
                              borderColor: 'var(--ok)',
                              color: 'var(--ok-tx)',
                            }}
                          >
                            <span>
                              杆长 -{activeMiniSummary.rodReductionPct.toFixed(1)}% (
                              {activeMiniSummary.baselineAirRodLengthMm.toFixed(2)}→
                              {activeMiniSummary.rodLengthMm.toFixed(2)})
                            </span>
                            <span>
                              腔高/体积 -{activeMiniSummary.heightReductionPct.toFixed(1)}% (
                              {activeMiniSummary.baselineAirCavityHeightMm.toFixed(2)}→
                              {activeMiniSummary.cavityHeightMm.toFixed(2)}mm)
                            </span>
                          </div>
                          {activeMiniSummary.warnings && activeMiniSummary.warnings.length > 0 && (
                            <div
                              className="rounded border px-2 py-1 text-[10px] leading-snug space-y-0.5"
                              style={{
                                background: 'var(--wa-s)',
                                borderColor: 'var(--wa)',
                                color: 'var(--wa-tx)',
                              }}
                            >
                              {activeMiniSummary.warnings.map((w, wi) => (
                                <div key={`mini-w-${wi}`}>⚠ {w}</div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )
            })()}

            {/* Auto-tune rod length + Next Step */}
            <div
              className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t"
              style={{ borderColor: 'var(--ln)' }}
            >
              <button
                type="button"
                disabled={solvingRod}
                onClick={() => void solveRodLengthToTarget('fixed_height')}
                className="rf-btn sm acc"
                title={`保持当前腔高 H=${cavityConfig.cavityHeightMm} mm，自动反算谐振柱长 L 以对准中心频率 ${spec.center_freq_mhz} MHz`}
              >
                <Wand2 className="h-3 w-3" />
                {solvingRod ? '求解中...' : `固定腔高对准 ${spec.center_freq_mhz} MHz`}
              </button>
              <button
                type="button"
                onClick={() => setWizardStep(2)}
                className="rf-btn sm pri"
              >
                ② 玻珠抽头 <ArrowRight className="h-3 w-3" />
              </button>
            </div>
                </>
  )
}
