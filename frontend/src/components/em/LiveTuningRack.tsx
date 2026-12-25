import { Play, RotateCcw, Sliders } from 'lucide-react'
import { computeSingleCavityClearance } from '../../lib/cavityTelemetry'
import { resolveEffectiveTopDielectricDims } from '../../lib/payloads/coaxDielectric'
import {
  type CavityDesignConfig,
  type CrossCouplingStyle,
  type ResonatorPostStyle,
  useFilterStore,
} from '../../store/useFilterStore'
import { NumericInput } from '../NumericInput'
import {
  type CouplingPairItem,
  type LiveTuneState,
  METRIC_SCREW_PRESETS,
  formatMetricScrewTag,
} from './emTypes'

export interface LiveTuningRackProps {
  liveTuneState: LiveTuneState
  cavityConfig?: CavityDesignConfig
  rackTab: 'freq' | 'iris' | 'geom'
  onRackTabChange: (tab: 'freq' | 'iris' | 'geom') => void
  hasLiveTuneOverrides: boolean
  cmeAppliedIndices: number[]
  cmeRecommendedDepths: Record<number, number>
  hoveredResonatorIdx: number | null
  onHoverResonator: (idx: number | null) => void
  symTuneLock: boolean
  isMatrixSymmetric?: boolean
  isBoxGridLayout?: boolean
  isCulDeSacLayout?: boolean
  onSymTuneLockChange: (v: boolean) => void
  pairedScrewView: boolean
  onPairedScrewViewChange: (v: boolean) => void
  coTuneSplitOpen: boolean
  hfssLaunching: boolean
  hasRefMatrix: boolean
  postStyle: ResonatorPostStyle
  crossCouplingStyle: CrossCouplingStyle
  crossPairs: CouplingPairItem[]
  tuningScrewDiameterMm: number
  tuningScrewDiametersByCavity?: Record<number, number>
  irisScrewDiameterMm?: number | null
  irisScrewDiametersByPair?: Record<string, number>
  onNudgeAllScrews: (delta: number) => void
  onResetLiveTune: () => void
  onSyncHfssVariables: (runSolve: boolean) => void
  onUpdateScrewDepth: (idx: number, val: number) => void
  onUpdateCavityScrewDiameter: (idx: number, val: number | null) => void
  onApplyPresetIrisScrews: (val: number) => void
  onUpdateIrisScrewDepth: (idx: number, val: number) => void
  onUpdateIrisScrewDiameter: (idx: number, val: number | null) => void
  onUpdateRodLength: (idx: number, val: number) => void
  onUpdateIrisWidth: (idx: number, val: number) => void
  onUpdateTapHeight: (side: 0 | 1, val: number) => void
  onUpdateCrossPen: (pairKey: string, val: number) => void
}

export function LiveTuningRack({
  liveTuneState,
  cavityConfig,
  rackTab,
  onRackTabChange,
  hasLiveTuneOverrides,
  cmeAppliedIndices,
  cmeRecommendedDepths,
  hoveredResonatorIdx,
  onHoverResonator,
  symTuneLock,
  isMatrixSymmetric = true,
  isBoxGridLayout = false,
  isCulDeSacLayout = false,
  onSymTuneLockChange,
  pairedScrewView,
  onPairedScrewViewChange,
  coTuneSplitOpen,
  hfssLaunching,
  hasRefMatrix,
  postStyle,
  crossCouplingStyle,
  crossPairs,
  tuningScrewDiameterMm,
  tuningScrewDiametersByCavity,
  irisScrewDiameterMm,
  irisScrewDiametersByPair,
  onNudgeAllScrews,
  onResetLiveTune,
  onSyncHfssVariables,
  onUpdateScrewDepth,
  onUpdateCavityScrewDiameter,
  onApplyPresetIrisScrews,
  onUpdateIrisScrewDepth,
  onUpdateIrisScrewDiameter,
  onUpdateRodLength,
  onUpdateIrisWidth,
  onUpdateTapHeight,
  onUpdateCrossPen,
}: LiveTuningRackProps) {
  const storeCavityConfig = useFilterStore((s) => s.cavityConfig)
  const effCavityConfig = cavityConfig ?? storeCavityConfig
  const effSymLock = symTuneLock && isMatrixSymmetric
  const isOrthoMultiRow = isBoxGridLayout || isCulDeSacLayout
  return (
    <div
      className="rounded-lg p-2.5 space-y-2 shrink-0"
      style={{ background: 'var(--s2)', border: '1px solid var(--ln2)' }}
    >
      <div className="flex flex-wrap items-center gap-2 text-[11px]">
        <span
          className="inline-flex items-center gap-1.5 font-semibold"
          style={{ color: 'var(--t0)' }}
        >
          <Sliders className="h-3.5 w-3.5" style={{ color: 'var(--ac)' }} />
          在模联合调谐架
        </span>

        {/* V5.1 3-Tab Segmented Switcher (Freq Screws / Iris Coupling Screws / Rod & Iris Dims) */}
        <div className="rf-rseg w-full max-w-[288px] shrink-0">
          <button
            type="button"
            onClick={() => onRackTabChange('freq')}
            className={rackTab === 'freq' ? 'on' : ''}
          >
            频率螺钉 ({liveTuneState.screwDepths.length})
          </button>
          <button
            type="button"
            onClick={() => onRackTabChange('iris')}
            className={rackTab === 'iris' ? 'on' : ''}
          >
            逐窗螺钉 ({liveTuneState.irisScrewDepths.length})
          </button>
          <button
            type="button"
            onClick={() => onRackTabChange('geom')}
            className={rackTab === 'geom' ? 'on' : ''}
          >
            杆长·窗宽·抽头
          </button>
        </div>

        {hasLiveTuneOverrides && <span className="rf-tag am">已微调</span>}
        {cmeAppliedIndices.length > 0 && (
          <span className="rf-tag em">
            CME✓ {cmeAppliedIndices.map((i) => `R${i}`).join(',')}
          </span>
        )}
        <label
          className={`inline-flex items-center gap-1 text-[10.5px] select-none ${
            isMatrixSymmetric ? 'cursor-pointer' : 'opacity-50 cursor-not-allowed'
          }`}
          style={{ color: 'var(--t1)' }}
          title={isMatrixSymmetric ? undefined : '当前耦合矩阵非镜像对称，已自动禁用对称联动'}
        >
          <input
            type="checkbox"
            checked={effSymLock}
            disabled={!isMatrixSymmetric}
            onChange={(e) => onSymTuneLockChange(e.target.checked)}
            className="accent-cyan-400"
          />
          对称联动
        </label>
        {effSymLock && liveTuneState.screwDepths.length >= 4 && (
          <label
            className="inline-flex items-center gap-1 text-[10.5px] cursor-pointer select-none"
            style={{ color: 'var(--t2)' }}
          >
            <input
              type="checkbox"
              checked={pairedScrewView}
              onChange={(e) => onPairedScrewViewChange(e.target.checked)}
              className="accent-cyan-400"
            />
            镜像合并
          </label>
        )}
        {rackTab === 'freq' && (
          <div className="inline-flex items-center gap-1 rf-mono text-[10px]">
            <span style={{ color: 'var(--t3)' }}>全体调频:</span>
            <button
              type="button"
              onClick={() => onNudgeAllScrews(-0.2)}
              className="rf-btn sm ghost px-1.5"
              title="所有螺钉整体退浅 0.2 mm（中心频率升高）"
            >
              -0.2
            </button>
            <button
              type="button"
              onClick={() => onNudgeAllScrews(0.2)}
              className="rf-btn sm ghost px-1.5"
              title="所有螺钉整体旋深 0.2 mm（中心频率降低）"
            >
              +0.2
            </button>
            <button
              type="button"
              onClick={() => onNudgeAllScrews(0.5)}
              className="rf-btn sm ghost px-1.5"
              title="所有螺钉整体旋深 0.5 mm（大幅拉低中心频率）"
            >
              +0.5mm
            </button>
          </div>
        )}
        <div className="ml-auto flex items-center gap-1.5">
          <button
            type="button"
            disabled={!hasLiveTuneOverrides}
            onClick={onResetLiveTune}
            className="rf-btn sm ghost"
            title={
              !hasLiveTuneOverrides
                ? '当前尚无活调微调参数，无需重置'
                : '清空所有在模活调微调项并恢复基准尺寸'
            }
          >
            <RotateCcw className="h-3 w-3" /> 重置
          </button>
          <button
            type="button"
            disabled={hfssLaunching || !hasRefMatrix}
            onClick={() => onSyncHfssVariables(false)}
            className="rf-btn sm acc"
            title={
              !hasRefMatrix
                ? '请先在阶段 ① 完成耦合矩阵综合后再同步 HFSS 变量'
                : hfssLaunching
                  ? '本机 HFSS 命令正在提交或同步中，请稍候…'
                  : '原地将当前调谐变量同步至已打开的 HFSS 工程窗口（不重建模型）'
            }
          >
            ② 同步变量
          </button>
          <button
            type="button"
            disabled={hfssLaunching || !hasRefMatrix}
            onClick={() => onSyncHfssVariables(true)}
            className="rf-btn sm pri"
            title={
              !hasRefMatrix
                ? '请先在阶段 ① 完成耦合矩阵综合后再同步并求解 HFSS'
                : hfssLaunching
                  ? '本机 HFSS 命令正在提交或求解中，请稍候…'
                  : '同步当前调谐变量至 HFSS 并立即触发全波扫频求解'
            }
          >
            <Play className="h-2.5 w-2.5 fill-current" /> ③ 同步并求解
          </button>
        </div>
      </div>

      {/* Tab 1: Per-cavity or Symmetric-Pair frequency tuning screw sliders */}
      {rackTab === 'freq' &&
        (() => {
          const n = liveTuneState.screwDepths.length
          const usePaired = effSymLock && pairedScrewView && n >= 4
          const indices = usePaired
            ? Array.from({ length: Math.ceil(n / 2) }, (_, i) => i)
            : Array.from({ length: n }, (_, i) => i)
          return (
            <div
              className={`grid gap-2 ${
                usePaired
                  ? 'grid-cols-1 sm:grid-cols-3'
                  : coTuneSplitOpen
                    ? 'grid-cols-2 sm:grid-cols-3'
                    : 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-6'
              }`}
            >
              {indices.map((idx) => {
                const depth = liveTuneState.screwDepths[idx]
                const mirrorIdx = n - 1 - idx
                const isPairCard = usePaired && mirrorIdx !== idx
                const maxD = liveTuneState.maxScrewDepths[idx] ?? 2.0
                const rl = liveTuneState.rodLengths[idx] ?? liveTuneState.cavH * 0.7
                const cavScrewD =
                  tuningScrewDiametersByCavity?.[idx + 1] ?? tuningScrewDiameterMm
                const clearance = computeSingleCavityClearance(
                  effCavityConfig,
                  liveTuneState.cavH,
                  rl,
                  depth,
                  cavScrewD,
                )
                const tight = postStyle !== 'hollow_post' && clearance < 0.7
                const fromCme =
                  cmeAppliedIndices.includes(idx + 1) ||
                  (isPairCard && cmeAppliedIndices.includes(mirrorIdx + 1))
                const isCrossHovered =
                  hoveredResonatorIdx === idx + 1 ||
                  (isPairCard && hoveredResonatorIdx === mirrorIdx + 1)
                const cmeTarget =
                  cmeRecommendedDepths[idx + 1] != null
                    ? isPairCard && cmeRecommendedDepths[mirrorIdx + 1] != null
                      ? 0.5 *
                        (cmeRecommendedDepths[idx + 1] +
                          cmeRecommendedDepths[mirrorIdx + 1])
                      : cmeRecommendedDepths[idx + 1]
                    : null
                const travelPct =
                  maxD > 0 ? Math.min(100, Math.max(0, (depth / maxD) * 100)) : 0
                const targetPct =
                  cmeTarget != null && maxD > 0
                    ? Math.min(100, Math.max(0, (cmeTarget / maxD) * 100))
                    : null
                return (
                  <div
                    key={`screw-${idx}`}
                    onMouseEnter={() => onHoverResonator(idx + 1)}
                    onMouseLeave={() => onHoverResonator(null)}
                    className={`rounded border px-2 py-1.5 space-y-1 transition ${
                      isCrossHovered
                        ? 'border-[var(--ac)] bg-[var(--ac-s)] ring-1 ring-[var(--ac-l)]'
                        : fromCme
                          ? 'border-[var(--ok-l)] bg-[var(--ok-s)]'
                          : 'border-[var(--ln)] bg-[var(--s2)]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1 text-[10px] font-mono">
                      <span className="font-semibold text-[var(--wa-tx)] inline-flex items-center gap-1">
                        {isPairCard ? `腔 ${idx + 1} & ${mirrorIdx + 1}` : `腔 ${idx + 1}`}
                        {!isPairCard && effSymLock && mirrorIdx !== idx && idx < mirrorIdx ? (
                          <span className="text-[var(--t2)]">↔{mirrorIdx + 1}</span>
                        ) : null}
                        {fromCme && <span className="text-[var(--ok-tx)]">CME✓</span>}
                      </span>
                      <div className="inline-flex items-center gap-1">
                        {(() => {
                          const rawCavD = tuningScrewDiametersByCavity?.[idx + 1]
                          const isCustom =
                            typeof rawCavD === 'number' && Number.isFinite(rawCavD)
                          return (
                            <select
                              value={isCustom ? String(rawCavD) : 'inherit'}
                              onChange={(e) =>
                                onUpdateCavityScrewDiameter(
                                  idx,
                                  e.target.value === 'inherit' ? null : Number(e.target.value),
                                )
                              }
                              title="该谐振腔调谐螺钉规格（默认沿用统一规格，高频防破孔时可单独修改）"
                              className={`rounded border px-1 py-0 text-[9px] font-mono cursor-pointer ${
                                isCustom
                                  ? 'border-cyan-400/70 bg-[var(--ac-s)] text-[var(--ac-tx)] font-semibold'
                                  : 'border-[var(--ln2)] bg-[var(--s0)] text-[var(--t2)]'
                              }`}
                            >
                              <option value="inherit">
                                {formatMetricScrewTag(tuningScrewDiameterMm)}
                              </option>
                              {METRIC_SCREW_PRESETS.map((p) => (
                                <option key={`cav-${idx}-${p.label}`} value={String(p.d)}>
                                  {p.label}
                                </option>
                              ))}
                            </select>
                          )
                        })()}
                        <span
                          className={
                            tight ? 'text-[var(--er-tx)] font-semibold' : 'text-[var(--t2)]'
                          }
                        >
                          隙 {clearance.toFixed(2)}
                        </span>
                      </div>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={maxD}
                      step={0.05}
                      value={depth}
                      onChange={(e) => onUpdateScrewDepth(idx, Number(e.target.value))}
                      className="w-full h-1.5 accent-[var(--wa)] cursor-pointer"
                    />
                    <div className="relative h-1.5 w-full rounded-full bg-[var(--s3)]">
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${travelPct}%`,
                          background: tight ? 'var(--er)' : 'var(--wa)',
                        }}
                      />
                      {targetPct != null && (
                        <div
                          className="absolute top-[-2px] bottom-[-2px] w-[2px]"
                          style={{
                            left: `${targetPct}%`,
                            background: 'var(--ac)',
                            boxShadow: '0 0 6px var(--ac)',
                          }}
                          title={`CME 建议目标深度: ${cmeTarget!.toFixed(2)} mm`}
                        />
                      )}
                    </div>
                    <div className="flex items-center justify-between gap-1 font-mono text-[10px]">
                      <NumericInput
                        min={0}
                        max={maxD}
                        step={0.05}
                        precision={2}
                        value={depth}
                        onChange={(v) => onUpdateScrewDepth(idx, v)}
                        className="w-16 rounded border border-[var(--ln2)] bg-[var(--s0)] px-1 py-0.5 text-[10px] text-[var(--wa-tx)]"
                      />
                      {cmeTarget != null ? (
                        <span
                          className="text-[var(--ac-tx)] truncate"
                          title={`CME 推荐目标深度 ${cmeTarget.toFixed(2)} mm`}
                        >
                          🎯{cmeTarget.toFixed(2)}
                        </span>
                      ) : (
                        <span className="text-[var(--t3)]">/ {maxD.toFixed(2)}mm</span>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )
        })()}

      {/* Tab 2: Per-Iris Coupling Screw Sliders (iris_screw_1_2..N, synced with symTuneLock) */}
      {rackTab === 'iris' &&
        liveTuneState.irisScrewDepths.length > 0 &&
        (() => {
          const m = liveTuneState.irisScrewDepths.length
          const canPairAllIrises = Array.from({ length: Math.ceil(m / 2) }, (_, i) => i).every(
            (i) => ((liveTuneState.irisWidths[i] ?? 0) <= 1e-5) === ((liveTuneState.irisWidths[m - 1 - i] ?? 0) <= 1e-5),
          )
          const usePairedIris = effSymLock && pairedScrewView && m >= 3 && canPairAllIrises
          const irisIndices = usePairedIris
            ? Array.from({ length: Math.ceil(m / 2) }, (_, i) => i)
            : Array.from({ length: m }, (_, i) => i)
          const activeIrisDepths = liveTuneState.irisScrewDepths.filter(
            (_, i) => (liveTuneState.irisWidths[i] ?? 1) > 1e-5,
          )
          const safeMaxIrisScrewDepth = Math.max(0.2, liveTuneState.maxIrisScrewDepth)
          return (
            <div className="border-t border-[var(--ln)] pt-2 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[10.5px]">
                <span className="font-semibold text-[var(--ac-tx)]">
                  逐窗耦合调谐螺钉 iris_screw (mm)
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onApplyPresetIrisScrews(0)}
                    className={`rf-btn sm text-[10px] ${
                      activeIrisDepths.every((d) => d <= 0.05)
                        ? 'on font-semibold'
                        : ''
                    }`}
                  >
                    一键置零(无螺钉)
                  </button>
                  <button
                    type="button"
                    onClick={() => onApplyPresetIrisScrews(1.5)}
                    className={`rf-btn sm text-[10px] ${
                      activeIrisDepths.length > 0 &&
                      activeIrisDepths.every((d) => Math.abs(d - 1.5) < 0.05)
                        ? 'warn font-semibold'
                        : ''
                    }`}
                  >
                    预置 1.5mm 调谐余量
                  </button>
                </div>
              </div>
              <div
                className={`grid gap-2 ${
                  usePairedIris
                    ? 'grid-cols-1 sm:grid-cols-3'
                    : coTuneSplitOpen
                      ? 'grid-cols-2 sm:grid-cols-3'
                      : 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-5'
                }`}
              >
                {irisIndices.map((idx) => {
                  if ((liveTuneState.irisWidths[idx] ?? 1) <= 1e-5) {
                    return (
                      <div
                        key={`iscrew-${idx}`}
                        className="rounded border border-[var(--ln)] bg-[var(--s2)] px-2 py-1.5 font-mono text-[10px] opacity-60 flex items-center justify-between"
                      >
                        <span className="text-[var(--t3)]">窗 {idx + 1}-{idx + 2}</span>
                        <span className="text-[var(--t3)]">实心隔墙 (M=0)</span>
                      </div>
                    )
                  }
                  const depth = liveTuneState.irisScrewDepths[idx] ?? 0
                  const itemSliderMax = Number(
                    Math.max(
                      0.2,
                      Math.min(safeMaxIrisScrewDepth, Math.max(4.0, depth + 2.0)),
                    ).toFixed(2),
                  )
                  const mIdx = m - 1 - idx
                  const isPair = usePairedIris && mIdx !== idx
                  return (
                    <div
                      key={`iscrew-${idx}`}
                      className="rounded border border-[var(--ln)] bg-[var(--s2)] px-2 py-1.5 space-y-1 font-mono text-[10px]"
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-semibold text-[var(--ac-tx)]">
                          {isPair
                            ? `窗 ${idx + 1}-${idx + 2} & ${mIdx + 1}-${mIdx + 2}`
                            : `窗 ${idx + 1}-${idx + 2}`}
                          {!isPair &&
                          effSymLock &&
                          mIdx !== idx &&
                          idx < mIdx &&
                          (liveTuneState.irisWidths[mIdx] ?? 0) > 1e-5 ? (
                            <span className="ml-1 text-[var(--t2)]">
                              ↔{mIdx + 1}-{mIdx + 2}
                            </span>
                          ) : null}
                        </span>
                        <div className="inline-flex items-center gap-1">
                          {(() => {
                            const pairKeyIr = `${idx + 1}-${idx + 2}`
                            const rawIrD = irisScrewDiametersByPair?.[pairKeyIr]
                            const isCustom =
                              typeof rawIrD === 'number' && Number.isFinite(rawIrD)
                            const defTag = formatMetricScrewTag(
                              irisScrewDiameterMm ?? tuningScrewDiameterMm,
                            )
                            return (
                              <select
                                value={isCustom ? String(rawIrD) : 'inherit'}
                                onChange={(e) =>
                                  onUpdateIrisScrewDiameter(
                                    idx,
                                    e.target.value === 'inherit' ? null : Number(e.target.value),
                                  )
                                }
                                title="该耦合窗螺钉规格（默认沿用统一规格，高频防破孔时可单窗覆盖）"
                                className={`rounded border px-1 py-0 text-[9px] font-mono cursor-pointer ${
                                  isCustom
                                    ? 'border-cyan-400/70 bg-[var(--ac-s)] text-[var(--ac-tx)] font-semibold'
                                    : 'border-[var(--ln2)] bg-[var(--s0)] text-[var(--t2)]'
                                }`}
                              >
                                <option value="inherit">{defTag}</option>
                                {METRIC_SCREW_PRESETS.map((p) => (
                                  <option key={`ir5-${idx}-${p.label}`} value={String(p.d)}>
                                    {p.label}
                                  </option>
                                ))}
                              </select>
                            )
                          })()}
                          <span className="text-[var(--t3)]">
                            {depth > 0.05 ? `${depth.toFixed(2)}mm` : '无螺钉'}
                          </span>
                        </div>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={itemSliderMax}
                        step={0.05}
                        value={Math.min(itemSliderMax, depth)}
                        onChange={(e) => onUpdateIrisScrewDepth(idx, Number(e.target.value))}
                        className="w-full h-1.5 accent-sky-400 cursor-pointer"
                      />
                      <div className="flex items-center justify-between gap-1">
                        <NumericInput
                          min={0}
                          max={safeMaxIrisScrewDepth}
                          step={0.05}
                          precision={2}
                          value={depth}
                          onChange={(v) => onUpdateIrisScrewDepth(idx, v)}
                          className="w-16 rounded border border-[var(--ln2)] bg-[var(--s0)] px-1 py-0.5 text-[10px] text-[var(--ac-tx)]"
                        />
                        <span className="text-[var(--t3)]">
                          / {safeMaxIrisScrewDepth.toFixed(1)}mm
                        </span>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )
        })()}

      {/* Tab 3: Rod / iris_w / cross_pen / tap fine tuning */}
      {rackTab === 'geom' && (() => {
        const isMmW = liveTuneState.cavW < 5.0 || liveTuneState.cavH < 5.0
        const isOpenCh = liveTuneState.channelMode === 'open_channel'
        const dimsArr = isOpenCh ? liveTuneState.postSpacings : liveTuneState.irisWidths
        const topDielCompat = Boolean(
          effCavityConfig.topDielEnabled &&
            effCavityConfig.postStyle === 'straight_rod' &&
            effCavityConfig.postCrossSection === 'circular',
        )
        const minRodL = isMmW ? 0.25 : 1.0
        return (
        <div className="border-t border-[var(--ln)] pt-2 grid grid-cols-1 gap-2 lg:grid-cols-3 text-[10px] font-mono">
          <div className="rounded border border-[var(--ln)] bg-[var(--s2)] p-2 space-y-1.5">
            <div className="font-sans font-medium text-[var(--ac-tx)]">
              谐振柱长 rod_L1..{liveTuneState.rodLengths.length} (mm)
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {liveTuneState.rodLengths.map((rl, idx) => {
                const cavScrewD =
                  tuningScrewDiametersByCavity?.[idx + 1] ?? tuningScrewDiameterMm
                const cavScrewDepth =
                  liveTuneState.screwDepths[idx] ?? effCavityConfig.tuningScrewDepthMm
                const effDiel = topDielCompat
                  ? resolveEffectiveTopDielectricDims({
                      cfg: effCavityConfig,
                      cavityWidthMm: liveTuneState.cavW,
                      cavityHeightMm: liveTuneState.cavH,
                      rodDiameterMm: effCavityConfig.rodDiameterMm,
                      rodLengthMm: rl,
                      tuningScrewDiameterMm: cavScrewD,
                      tuningScrewDepthMm: cavScrewDepth,
                    })
                  : null
                const dielReserve = effDiel?.enabled ? effDiel.thicknessMm : 0
                const maxRodL = Number(
                  Math.max(
                    minRodL,
                    liveTuneState.cavH - dielReserve - (isMmW ? 0.12 : 0.5),
                  ).toFixed(isMmW ? 4 : 2),
                )
                return (
                <label key={`rl-${idx}`} className="flex items-center justify-between gap-1">
                  <span className="text-[var(--t2)]">L{idx + 1}</span>
                  <NumericInput
                    min={minRodL}
                    max={maxRodL}
                    step={isMmW ? 0.01 : 0.05}
                    precision={isMmW ? 4 : 2}
                    value={rl}
                    onChange={(v) => onUpdateRodLength(idx, v)}
                    className="w-16 rounded border border-[var(--ln2)] bg-[var(--s0)] px-1 py-0.5 text-[10px] text-[var(--ac-tx)]"
                  />
                </label>
                )
              })}
            </div>
          </div>

          <div className="rounded border border-[var(--ln)] bg-[var(--s2)] p-2 space-y-1.5">
            <div className="font-sans font-medium text-[var(--ok-tx)]">
              {isOpenCh ? '贯通槽道杆中心距 pitch (mm)' : '主耦合窗宽 iris_w (mm)'}
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              {dimsArr.map((iw, idx) =>
                !isOpenCh && iw <= 1e-5 ? (
                  <div
                    key={`iw-${idx}`}
                    className="flex items-center justify-between gap-1 opacity-60"
                  >
                    <span className="text-[var(--t3)]">W{idx + 1}-{idx + 2}</span>
                    <span className="text-[9.5px] text-[var(--t3)]">实心隔墙</span>
                  </div>
                ) : (
                  <label key={`iw-${idx}`} className="flex items-center justify-between gap-1">
                    <span className="text-[var(--t2)]">
                      {isOpenCh ? `S${idx + 1}-${idx + 2}` : `W${idx + 1}-${idx + 2}`}
                    </span>
                    <NumericInput
                      min={isOpenCh ? Number((liveTuneState.cavW * 0.45).toFixed(2)) : isMmW ? 0.25 : 1.2}
                      max={Number((liveTuneState.cavW * (isOpenCh ? 2.4 : isMmW ? 0.92 : 0.85)).toFixed(2))}
                      step={isMmW ? 0.02 : 0.1}
                      precision={isMmW ? 4 : 2}
                      value={iw}
                      onChange={(v) => onUpdateIrisWidth(idx, v)}
                      className="w-16 rounded border border-[var(--ln2)] bg-[var(--s0)] px-1 py-0.5 text-[10px] text-[var(--ok-tx)]"
                    />
                  </label>
                ),
              )}
            </div>
          </div>

          <div className="rounded border border-[var(--ln)] bg-[var(--s2)] p-2 space-y-1.5">
            <div className="font-sans font-medium text-[var(--wa-tx)]">
              内抽头 tap_h & 飞杆插深 (mm)
            </div>
            <div className="space-y-1.5">
              {(['Port1 tap_h_in', 'Port2 tap_h_out'] as const).map((label, side) => (
                <label key={label} className="flex items-center justify-between gap-2">
                  <span className="text-[var(--t2)]">{label}</span>
                  <NumericInput
                    min={isMmW ? 0.1 : 0.5}
                    max={liveTuneState.maxTapH}
                    step={isMmW ? 0.02 : 0.1}
                    precision={isMmW ? 4 : 2}
                    value={liveTuneState.tapHeights[side as 0 | 1]}
                    onChange={(v) => onUpdateTapHeight(side as 0 | 1, v)}
                    className="w-16 rounded border border-[var(--ln2)] bg-[var(--s0)] px-1 py-0.5 text-[10px] text-[var(--wa-tx)]"
                  />
                </label>
              ))}
              {crossCouplingStyle === 'capacitive_probe' &&
                crossPairs
                  .filter((cp) => (isOrthoMultiRow ? cp.isNegative : true))
                  .map((cp) => {
                  const key = `${cp.i}-${cp.j}`
                  const penVal = liveTuneState.crossPens[key] ?? 2.8
                  return (
                    <label
                      key={`cpen-${key}`}
                      className="flex items-center justify-between gap-2"
                    >
                      <span style={{ color: 'var(--er)' }}>
                        cross_pen_{cp.i}_{cp.j}
                      </span>
                      <NumericInput
                        min={isMmW ? 0.15 : 0.4}
                        max={liveTuneState.maxCrossPen}
                        step={0.1}
                        precision={2}
                        value={penVal}
                        onChange={(v) => onUpdateCrossPen(key, v)}
                        className="w-16 rf-inp text-[10px]"
                      />
                    </label>
                  )
                })}
            </div>
          </div>
        </div>
        )
      })()}
    </div>
  )
}
