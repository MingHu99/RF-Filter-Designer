import { ArrowRight, Play, RotateCcw } from 'lucide-react'
import {
  computeCavityClearances,
  computeMaxSafeScrewDepth,
  computeSingleCavityClearance,
  resolveInvertedCoaxialCavities,
} from '../../lib/cavityTelemetry'
import { resolveEffectiveTopDielectricDims } from '../../lib/payloads/coaxDielectric'
import {
  type CavityDesignConfig,
  type CrossCouplingStyle,
  type EmLiveTuneOverrides,
  type PhysViewportMode,
  type ScrewMetalMaterial,
  type WorkflowStage,
  useFilterStore,
} from '../../store/useFilterStore'
import { NumericInput } from '../NumericInput'
import {
  type CouplingPairItem,
  type LiveTuneState,
  METRIC_SCREW_PRESETS,
  type MatrixTargetsSummary,
} from './emTypes'
import { useEmWorkbench } from './EmWorkbenchContext'

export interface Stage2CouplingScrewsSubTabProps {
  spec: { order: number }
  refMatrix: number[][] | null
  cavityConfig: CavityDesignConfig
  setCavityConfig: (patch: Partial<CavityDesignConfig>) => void
  setPhysViewportMode: (mode: PhysViewportMode) => void
  setActiveStage: (stage: WorkflowStage) => void
  matrixTargets: MatrixTargetsSummary
  setSelectedPairKey: (key: string) => void
  activeStep3Pair: CouplingPairItem | null
  isBoxGridLayout: boolean
  isOrthoMultiRow: boolean
  isFoldedLayout?: boolean
  isOpenChannel: boolean
  isMmW: boolean
  postMaxSpan: number
  isMatrixSymmetric: boolean
  effSymLock: boolean
  setSymTuneLock: (v: boolean) => void
  setPerCrossWidths?: (v: Record<string, number> | null) => void
  effectiveCrossDims: number[]
  effectiveCrossPens: number[]
  liveTuneState: LiveTuneState | null
  hasLiveTuneOverrides: boolean
  cmeAppliedIndices: number[]
  hoveredResonatorIdx: number | null
  setHoveredResonatorIdx: (idx: number | null) => void
  loading: boolean
  asmBusy: boolean
  emSmData: Record<string, unknown> | null
  emLiveTuneOverrides: EmLiveTuneOverrides
  scheduleLive3DRefresh: () => void
  runSpaceMapping: () => Promise<void>
  handleCrossCouplingStyleChange: (style: CrossCouplingStyle) => void
  nudgeAllScrews: (delta: number) => void
  resetLiveTune: () => void
  applyPresetIrisScrewsLive: (val: number) => void
  updateScrewDepth: (idx: number, val: number) => void
  updateRodLengthLive: (idx: number, val: number) => void
  updateIrisWidthLive: (idx: number, val: number) => void
  updateIrisScrewDepthLive: (idx: number, val: number) => void
}

function computeIrisBoreLigament(
  k: number,
  iw: number,
  curD: number,
  liveTuneState: LiveTuneState,
  cavityConfig: CavityDesignConfig,
  isBoxGridLayout: boolean,
  invertedCavs: Set<number>,
): { effIrD: number; lig: number } {
  const tIr = isBoxGridLayout
    ? liveTuneState.irisThicknesses[0] ?? cavityConfig.irisThicknessMm
    : liveTuneState.irisThicknesses[k] ?? cavityConfig.irisThicknessMm
  const dCavL =
    cavityConfig.tuningScrewDiametersByCavity?.[k + 1] ?? cavityConfig.tuningScrewDiameterMm
  const dCavR =
    cavityConfig.tuningScrewDiametersByCavity?.[k + 2] ?? cavityConfig.tuningScrewDiameterMm
  const effIrD = Math.min(curD, 0.76 * iw)
  const boreR = (d: number) => (0.5 * d) / Math.cos(Math.PI / 16) + 0.02
  const pitch = 0.5 * (liveTuneState.cavW + tIr)
  const ligCands: number[] = []
  if (!invertedCavs.has(k + 1)) ligCands.push(pitch - boreR(dCavL) - boreR(effIrD))
  if (!invertedCavs.has(k + 2)) ligCands.push(pitch - boreR(dCavR) - boreR(effIrD))
  const lig = ligCands.length > 0 ? Math.min(...ligCands) : pitch - boreR(effIrD)
  return { effIrD, lig }
}

function CavityScrewsTable(props: Stage2CouplingScrewsSubTabProps & { liveTuneState: LiveTuneState }) {
  const {
    cavityConfig,
    setCavityConfig,
    effSymLock,
    liveTuneState,
    hasLiveTuneOverrides,
    cmeAppliedIndices,
    hoveredResonatorIdx,
    setHoveredResonatorIdx,
    emSmData,
    emLiveTuneOverrides,
    scheduleLive3DRefresh,
    nudgeAllScrews,
    resetLiveTune,
    updateScrewDepth,
    updateRodLengthLive,
  } = props

  const clrSummary = computeCavityClearances(
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
    liveTuneState.screwDepths.length,
  )
  const safeMaxScrewDepths = liveTuneState.rodLengths.map((rl, i) => {
    const screwD =
      cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? cavityConfig.tuningScrewDiameterMm
    return computeMaxSafeScrewDepth(cavityConfig, clrSummary.cavH, rl, screwD)
  })
  const isMmWCav = clrSummary.cavH < 5.0 || cavityConfig.cavityWidthMm < 5.0
  const minRodL = isMmWCav ? 0.25 : 1.0
  const topDielCompat = Boolean(
    cavityConfig.topDielEnabled &&
      cavityConfig.postStyle === 'straight_rod' &&
      cavityConfig.postCrossSection === 'circular',
  )
  const rodAirReserve = isMmWCav ? 0.12 : 0.5
  const fallbackMaxRodL = Math.max(
    minRodL,
    Number((clrSummary.cavH - rodAirReserve).toFixed(isMmWCav ? 3 : 2)),
  )
  const perCavityMaxRodL = liveTuneState.rodLengths.map((rl, i) => {
    const screwD =
      cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? cavityConfig.tuningScrewDiameterMm
    const sd = liveTuneState.screwDepths[i] ?? cavityConfig.tuningScrewDepthMm
    const effDiel = topDielCompat
      ? resolveEffectiveTopDielectricDims({
          cfg: cavityConfig,
          cavityWidthMm: cavityConfig.cavityWidthMm,
          cavityHeightMm: clrSummary.cavH,
          rodDiameterMm: cavityConfig.rodDiameterMm,
          rodLengthMm: rl,
          tuningScrewDiameterMm: screwD,
          tuningScrewDepthMm: sd,
        })
      : null
    const dielReserve = effDiel?.enabled ? effDiel.thicknessMm : 0
    return Math.max(
      minRodL,
      Number((clrSummary.cavH - dielReserve - rodAirReserve).toFixed(isMmWCav ? 3 : 2)),
    )
  })
  const inheritLabel =
    METRIC_SCREW_PRESETS.find((p) => Math.abs(p.d - cavityConfig.tuningScrewDiameterMm) < 0.01)
      ?.label ?? `Ø${cavityConfig.tuningScrewDiameterMm}`

  return (
    <div
      className="rounded-md border overflow-x-auto"
      style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
    >
      <div
        className="px-2 py-1 border-b flex items-center justify-between text-[10.5px]"
        style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
      >
        <span className="font-semibold" style={{ color: 'var(--t1)' }}>
          谐振腔调整
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => nudgeAllScrews(-0.1)}
            className="rf-btn sm ghost px-1"
            title="全腔螺钉旋出 0.10mm"
          >
            -0.1
          </button>
          <button
            type="button"
            onClick={() => nudgeAllScrews(0.1)}
            className="rf-btn sm ghost px-1"
            title="全腔螺钉旋入 0.10mm"
          >
            +0.1
          </button>
          {hasLiveTuneOverrides && (
            <button
              type="button"
              onClick={resetLiveTune}
              className="rf-btn sm ghost px-1"
              title="重置所有微调覆盖"
            >
              <RotateCcw className="w-2.5 h-2.5" />
            </button>
          )}
        </div>
      </div>
      <table className="rf-tbl compact w-full">
        <thead>
          <tr>
            <th>腔</th>
            <th>规格</th>
            <th className="n">杆长L (mm)</th>
            <th className="n">螺深s (mm)</th>
            <th className="n">顶隙 (mm)</th>
          </tr>
        </thead>
        <tbody>
          {liveTuneState.screwDepths.map((sd, i) => {
            const cavId = i + 1
            const rl = liveTuneState.rodLengths[i] ?? cavityConfig.rodLengthMm
            const hasOverride = cavityConfig.tuningScrewDiametersByCavity?.[cavId] !== undefined
            const curD =
              cavityConfig.tuningScrewDiametersByCavity?.[cavId] ??
              cavityConfig.tuningScrewDiameterMm
            const clr = computeSingleCavityClearance(cavityConfig, clrSummary.cavH, rl, sd, curD)
            const tight = clr < 0.7
            const isHov = hoveredResonatorIdx === cavId
            const isCmeApplied = cmeAppliedIndices.includes(cavId)
            return (
              <tr
                key={`s2-cav-${i}`}
                onMouseEnter={() => setHoveredResonatorIdx(cavId)}
                onMouseLeave={() => setHoveredResonatorIdx(null)}
                style={{ background: isHov ? 'var(--ac-s)' : undefined }}
              >
                <td className="rf-mono font-semibold" style={{ color: 'var(--t0)' }}>
                  R{cavId}
                  {isCmeApplied && (
                    <span className="ml-0.5 text-[9px]" style={{ color: 'var(--ok)' }}>
                      ✓
                    </span>
                  )}
                </td>
                <td>
                  <select
                    value={hasOverride ? String(curD) : 'inherit'}
                    onChange={(e) => {
                      const raw = e.target.value
                      const nextMap = { ...cavityConfig.tuningScrewDiametersByCavity }
                      const mId = liveTuneState.screwDepths.length - i
                      if (raw === 'inherit') {
                        delete nextMap[cavId]
                        if (effSymLock && mId !== cavId) delete nextMap[mId]
                      } else {
                        const dVal = Number(raw)
                        nextMap[cavId] = dVal
                        if (effSymLock) nextMap[mId] = dVal
                      }
                      setCavityConfig({ tuningScrewDiametersByCavity: nextMap })
                      scheduleLive3DRefresh()
                    }}
                    className="rf-inp h-[20px] px-0.5 text-[10px] w-[54px]"
                  >
                    <option value="inherit">{inheritLabel}*</option>
                    {hasOverride &&
                      !METRIC_SCREW_PRESETS.some((p) => Math.abs(p.d - curD) < 0.01) && (
                        <option value={String(curD)}>Ø{curD.toFixed(1)}</option>
                      )}
                    {METRIC_SCREW_PRESETS.map((p) => (
                      <option key={p.label} value={String(p.d)}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </td>
                <td className="n">
                  <NumericInput
                    min={minRodL}
                    max={perCavityMaxRodL[i] ?? fallbackMaxRodL}
                    step={isMmWCav ? 0.01 : 0.05}
                    precision={isMmWCav ? 3 : 2}
                    value={rl}
                    onChange={(v) => updateRodLengthLive(i, v)}
                    className="rf-inp h-[20px] px-1 text-[10px] text-right w-[52px]"
                  />
                </td>
                <td className="n">
                  <NumericInput
                    min={0}
                    max={safeMaxScrewDepths[i] ?? liveTuneState.maxScrewDepths[i] ?? 4.5}
                    step={0.05}
                    precision={2}
                    value={sd}
                    onChange={(v) => updateScrewDepth(i, v)}
                    title={
                      cavityConfig.topDielEnabled
                        ? `安全上限 ${(safeMaxScrewDepths[i] ?? 0).toFixed(2)} mm（已计入顶端陶瓷环防碰撞约束）`
                        : `安全上限 ${(safeMaxScrewDepths[i] ?? 0).toFixed(2)} mm`
                    }
                    className="rf-inp h-[20px] px-1 text-[10px] text-right w-[46px]"
                  />
                </td>
                <td
                  className="n rf-mono font-semibold"
                  style={{ color: tight ? 'var(--er)' : 'var(--ok)' }}
                >
                  {clr.toFixed(2)}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function IrisWindowsTable(props: Stage2CouplingScrewsSubTabProps & { liveTuneState: LiveTuneState }) {
  const { ensureLiveBaselineCaptured } = useEmWorkbench()
  const {
    spec,
    refMatrix,
    cavityConfig,
    setCavityConfig,
    setPhysViewportMode,
    matrixTargets,
    setSelectedPairKey,
    activeStep3Pair,
    isBoxGridLayout,
    isOrthoMultiRow,
    isFoldedLayout = false,
    isOpenChannel,
    isMmW,
    postMaxSpan,
    effSymLock,
    setPerCrossWidths,
    effectiveCrossDims,
    effectiveCrossPens,
    liveTuneState,
    emLiveTuneOverrides,
    scheduleLive3DRefresh,
    updateIrisWidthLive,
    updateIrisScrewDepthLive,
  } = props

  const invertedCavs = resolveInvertedCoaxialCavities(
    spec.order,
    refMatrix,
    cavityConfig.crossCouplingStyle,
  )
  const defIrD = cavityConfig.irisScrewDiameterMm ?? cavityConfig.tuningScrewDiameterMm
  const defIrLabel =
    METRIC_SCREW_PRESETS.find((p) => Math.abs(p.d - defIrD) < 0.01)?.label ?? `Ø${defIrD}`

  return (
    <div
      className="rounded-md border overflow-x-auto"
      style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
    >
      <div
        className="px-2 py-1 border-b flex items-center justify-between text-[10.5px]"
        style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
      >
        <span className="font-semibold" style={{ color: 'var(--t1)' }}>
          {isOpenChannel ? '贯通槽道杆间距' : '全高耦合窗'}
        </span>
        <button
          type="button"
          onClick={() => setPhysViewportMode('lid_bore')}
          className="rf-btn sm ghost px-1.5"
          title="在右侧画布查看 CNC 顶盖俯视图"
        >
          {isOpenChannel ? '俯视槽道图' : '防破孔图'}
        </button>
      </div>
      {isOpenChannel ? (
        <table className="rf-tbl">
          <thead>
            <tr>
              <th>节距</th>
              <th className="n">中心距 s (mm)</th>
              <th className="n">SIR 净空 g</th>
            </tr>
          </thead>
          <tbody>
            {liveTuneState.postSpacings.map((sp, k) => {
              const gapMm = Math.max(0, sp - postMaxSpan)
              return (
                <tr key={`s2-sp-${k}`}>
                  <td className="rf-mono" style={{ color: 'var(--t0)' }}>
                    S{k + 1}
                    {k + 2}
                  </td>
                  <td className="n">
                    <NumericInput
                      min={Number((postMaxSpan + 0.15).toFixed(2))}
                      max={Number((liveTuneState.cavW * 2.4).toFixed(2))}
                      step={isMmW ? 0.02 : 0.1}
                      precision={isMmW ? 3 : 2}
                      value={sp}
                      onChange={(v) => updateIrisWidthLive(k, v)}
                      className="rf-inp h-[20px] px-1 text-[10px] text-right w-[62px]"
                    />
                  </td>
                  <td
                    className="n rf-mono font-semibold"
                    style={{ color: gapMm < 0.35 ? 'var(--wa)' : 'var(--ok)' }}
                  >
                    {gapMm.toFixed(2)} mm
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      ) : (
        <table className="rf-tbl compact w-full">
          <thead>
            <tr>
              <th>窗口</th>
              <th>螺钉</th>
              <th className="n">窗宽w (mm)</th>
              <th className="n">螺深sc (mm)</th>
              <th className="n">净壁 (mm)</th>
            </tr>
          </thead>
          <tbody>
            {liveTuneState.irisWidths.map((iw, k) => {
              const pairKey = `${k + 1}-${k + 2}`
              const mp = matrixTargets.mainPairs[k]
              if (mp && Math.abs(mp.mVal) <= 1e-5) {
                return (
                  <tr key={`s2-ir-${k}`} style={{ opacity: 0.58 }}>
                    <td className="rf-mono" style={{ color: 'var(--t3)' }}>
                      W{k + 1}
                      {k + 2}
                    </td>
                    <td colSpan={4} className="text-[10px]" style={{ color: 'var(--t3)' }}>
                      实心隔墙 (M[{k + 1},{k + 2}]=0)
                    </td>
                  </tr>
                )
              }
              const hasOverride = cavityConfig.irisScrewDiametersByPair?.[pairKey] !== undefined
              const curD = cavityConfig.irisScrewDiametersByPair?.[pairKey] ?? defIrD
              const scD = liveTuneState.irisScrewDepths[k] ?? 0
              const hasDrilledScrew = scD > 0.05
              const { effIrD, lig } = computeIrisBoreLigament(
                k,
                iw,
                curD,
                liveTuneState,
                cavityConfig,
                isBoxGridLayout,
                invertedCavs,
              )
              return (
                <tr key={`s2-ir-${k}`}>
                  <td className="rf-mono" style={{ color: 'var(--t0)' }}>
                    W{k + 1}
                    {k + 2}
                  </td>
                  <td>
                    <select
                      value={hasOverride ? String(curD) : 'inherit'}
                      onChange={(e) => {
                        const raw = e.target.value
                        const nextMap = { ...cavityConfig.irisScrewDiametersByPair }
                        const mk = liveTuneState.irisWidths.length - 1 - k
                        const mPair = `${mk + 1}-${mk + 2}`
                        const mActive = (liveTuneState.irisWidths[mk] ?? 0) > 1e-5
                        if (raw === 'inherit') {
                          delete nextMap[pairKey]
                          if (effSymLock && mActive && mPair !== pairKey) delete nextMap[mPair]
                        } else {
                          const dVal = Number(raw)
                          nextMap[pairKey] = dVal
                          if (effSymLock && mActive) nextMap[mPair] = dVal
                        }
                        setCavityConfig({ irisScrewDiametersByPair: nextMap })
                        scheduleLive3DRefresh()
                      }}
                      className="rf-inp h-[20px] px-0.5 text-[10px] w-[54px]"
                    >
                      <option value="inherit">{defIrLabel}*</option>
                      {hasOverride &&
                        !METRIC_SCREW_PRESETS.some((p) => Math.abs(p.d - curD) < 0.01) && (
                          <option value={String(curD)}>Ø{curD.toFixed(1)}</option>
                        )}
                      {METRIC_SCREW_PRESETS.map((p) => (
                        <option key={p.label} value={String(p.d)}>
                          {p.label}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="n">
                    <NumericInput
                      min={isMmW ? 0.25 : 1.2}
                      max={Number((liveTuneState.cavW * (isMmW ? 0.92 : 0.85)).toFixed(isMmW ? 3 : 2))}
                      step={isMmW ? 0.02 : 0.1}
                      precision={isMmW ? 3 : 2}
                      value={iw}
                      onChange={(v) => updateIrisWidthLive(k, v)}
                      className="rf-inp h-[20px] px-1 text-[10px] text-right w-[52px]"
                    />
                  </td>
                  <td className="n">
                    <NumericInput
                      min={0}
                      max={liveTuneState.maxIrisScrewDepth}
                      step={0.1}
                      precision={2}
                      value={scD}
                      onChange={(v) => updateIrisScrewDepthLive(k, v)}
                      className="rf-inp h-[20px] px-1 text-[10px] text-right w-[46px]"
                    />
                  </td>
                  <td
                    className="n rf-mono font-semibold"
                    style={{
                      color: !hasDrilledScrew
                        ? 'var(--t3)'
                        : lig < 0.7
                          ? 'var(--er)'
                          : lig < 0.85
                            ? 'var(--wa)'
                            : 'var(--ok)',
                    }}
                    title={
                      hasDrilledScrew
                        ? `按实际攻牙孔径 Ø${effIrD.toFixed(2)}mm 计算相邻净壁厚`
                        : '窗螺钉深 ≤ 0.05mm，顶盖不开此耦合螺孔'
                    }
                  >
                    {hasDrilledScrew ? lig.toFixed(2) : '—'}
                  </td>
                </tr>
              )
            })}
            {(isFoldedLayout || isOrthoMultiRow || matrixTargets.crossPairs.length > 0) &&
              matrixTargets.crossPairs.map((cp) => {
                const cpKey = `${cp.i}-${cp.j}`
                const isNegCap =
                  (isOrthoMultiRow ? cp.isNegative : true) &&
                  cavityConfig.crossCouplingStyle === 'capacitive_probe'
                const curVal = isNegCap
                  ? emLiveTuneOverrides.perCrossPens?.[cpKey] ??
                    effectiveCrossPens[cp.indexInGroup] ??
                    2.8
                  : emLiveTuneOverrides.perCrossWidths?.[cpKey] ??
                    effectiveCrossDims[cp.indexInGroup] ??
                    5.0
                const sel =
                  activeStep3Pair !== null &&
                  `${activeStep3Pair.i}-${activeStep3Pair.j}` === cpKey
                return (
                  <tr
                    key={`s2-box-rail-${cpKey}`}
                    onClick={() => setSelectedPairKey(cpKey)}
                    className="cursor-pointer"
                    style={{ background: sel ? 'var(--ac-s)' : undefined }}
                  >
                    <td
                      className="rf-mono font-semibold"
                      style={{ color: cp.isNegative ? 'var(--er)' : 'var(--ac)' }}
                    >
                      W{cp.i}
                      {cp.j}
                    </td>
                    <td className="text-[9.5px]" style={{ color: 'var(--t2)' }}>
                      {isNegCap ? '飞杆' : cp.isNegative ? '负跨窗' : isOrthoMultiRow ? '纵窗' : '跨窗'}
                    </td>
                    <td className="n" onClick={(e) => e.stopPropagation()}>
                      <NumericInput
                        min={isNegCap ? (isMmW ? 0.15 : 0.4) : (isMmW ? 0.25 : 1.5)}
                        max={
                          isNegCap
                            ? liveTuneState.maxCrossPen
                            : Number(
                                (
                                  liveTuneState.cavW *
                                  (isOrthoMultiRow && !cp.isNegative ? 0.85 : 0.72)
                                ).toFixed(isMmW ? 3 : 2),
                              )
                        }
                        step={isMmW ? 0.02 : 0.1}
                        precision={isMmW ? 3 : 2}
                        value={curVal}
                        onChange={(v) => {
                          ensureLiveBaselineCaptured()
                          const nOrder = matrixTargets.order
                          const mA = nOrder + 1 - cp.j
                          const mB = nOrder + 1 - cp.i
                          const mKey = `${Math.min(mA, mB)}-${Math.max(mA, mB)}`
                          const symCrossPair =
                            mKey !== cpKey
                              ? matrixTargets.crossPairs.find((other) => {
                                  if (`${other.i}-${other.j}` !== mKey || Math.abs(other.mVal) <= 1e-5) {
                                    return false
                                  }
                                  const otherNegCap =
                                    (isOrthoMultiRow ? other.isNegative : true) &&
                                    cavityConfig.crossCouplingStyle === 'capacitive_probe'
                                  return otherNegCap === isNegCap
                                })
                              : undefined
                          const symKey =
                            effSymLock && symCrossPair
                              ? `${symCrossPair.i}-${symCrossPair.j}`
                              : null
                          if (isNegCap) {
                            const nextPens: Record<string, number> = {
                              ...cavityConfig.crossProbePensByPair,
                              ...(emLiveTuneOverrides.perCrossPens ?? {}),
                              [cpKey]: v,
                            }
                            if (symKey) nextPens[symKey] = v
                            setCavityConfig({ crossProbePensByPair: nextPens })
                            useFilterStore.getState().setEmLiveTuneOverrides({ perCrossPens: nextPens })
                          } else {
                            const nextIrisMap: Record<string, number> = {
                              ...cavityConfig.irisWidthsByPair,
                              [cpKey]: v,
                            }
                            if (symKey) nextIrisMap[symKey] = v
                            setCavityConfig({ irisWidthsByPair: nextIrisMap })
                            if (setPerCrossWidths) {
                              const nextCrossW: Record<string, number> = {
                                ...(emLiveTuneOverrides.perCrossWidths ?? {}),
                                [cpKey]: v,
                              }
                              if (symKey) nextCrossW[symKey] = v
                              setPerCrossWidths(nextCrossW)
                            }
                          }
                          scheduleLive3DRefresh()
                        }}
                        className="rf-inp h-[20px] px-1 text-[10px] text-right w-[52px]"
                      />
                    </td>
                    <td className="n text-[10px]" style={{ color: 'var(--t3)' }}>
                      {isNegCap ? 'pen' : '—'}
                    </td>
                    <td className="n text-[10px]" style={{ color: 'var(--t3)' }}>
                      —
                    </td>
                  </tr>
                )
              })}
          </tbody>
        </table>
      )}
    </div>
  )
}

export function Stage2CouplingScrewsSubTab(props: Stage2CouplingScrewsSubTabProps) {
  const {
    cavityConfig,
    setCavityConfig,
    setActiveStage,
    matrixTargets,
    isOpenChannel,
    isMatrixSymmetric,
    effSymLock,
    setSymTuneLock,
    liveTuneState,
    loading,
    asmBusy,
    scheduleLive3DRefresh,
    runSpaceMapping,
    handleCrossCouplingStyleChange,
    applyPresetIrisScrewsLive,
  } = props

  const hasWindowTable =
    liveTuneState !== null &&
    (isOpenChannel
      ? liveTuneState.postSpacings.length > 0
      : liveTuneState.irisWidths.length > 0)

  return (
    <div className="space-y-2.5">
      <div
        className="rounded-md border p-2 space-y-2"
        style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
      >
        <div className="flex items-center justify-between gap-1">
          <b className="text-[11px]" style={{ color: 'var(--t0)' }}>
            全局螺钉基准
          </b>
          <label
            className={`inline-flex items-center gap-1 text-[10px] ${
              isMatrixSymmetric ? 'cursor-pointer' : 'opacity-50 cursor-not-allowed'
            }`}
            style={{ color: 'var(--t2)' }}
            title={isMatrixSymmetric ? undefined : '非对称耦合矩阵已自动禁用镜像联动'}
          >
            <input
              type="checkbox"
              checked={effSymLock}
              disabled={!isMatrixSymmetric}
              onChange={(e) => setSymTuneLock(e.target.checked)}
              className="accent-cyan-400"
            />
            对称联动
          </label>
        </div>
        <div className="grid grid-cols-2 gap-1.5 text-[10.5px]">
          <label className="space-y-0.5">
            <span style={{ color: 'var(--t3)' }}>默认调谐螺钉</span>
            <select
              value={cavityConfig.tuningScrewDiameterMm}
              onChange={(e) => {
                setCavityConfig({
                  tuningScrewDiameterMm: Number(e.target.value),
                  tuningScrewDiametersByCavity: {},
                })
                scheduleLive3DRefresh()
              }}
              className="rf-inp w-full"
            >
              {!METRIC_SCREW_PRESETS.some(
                (p) => Math.abs(p.d - cavityConfig.tuningScrewDiameterMm) < 0.01,
              ) && (
                <option value={cavityConfig.tuningScrewDiameterMm}>
                  自定义 Ø{cavityConfig.tuningScrewDiameterMm.toFixed(2)}
                </option>
              )}
              {METRIC_SCREW_PRESETS.map((p) => (
                <option key={p.label} value={p.d}>
                  {p.label} (Ø{p.d.toFixed(1)})
                </option>
              ))}
            </select>
          </label>
          {!isOpenChannel && (
            <label className="space-y-0.5">
              <span style={{ color: 'var(--t3)' }}>默认耦合螺钉</span>
              <select
                value={
                  cavityConfig.irisScrewDiameterMm === null
                    ? 'inherit'
                    : String(cavityConfig.irisScrewDiameterMm)
                }
                onChange={(e) => {
                  const raw = e.target.value
                  setCavityConfig({
                    irisScrewDiameterMm: raw === 'inherit' ? null : Number(raw),
                    irisScrewDiametersByPair: {},
                  })
                  scheduleLive3DRefresh()
                }}
                className="rf-inp w-full"
              >
                <option value="inherit">
                  同调谐 (Ø{cavityConfig.tuningScrewDiameterMm.toFixed(1)})
                </option>
                {cavityConfig.irisScrewDiameterMm !== null &&
                  !METRIC_SCREW_PRESETS.some(
                    (p) => Math.abs(p.d - cavityConfig.irisScrewDiameterMm!) < 0.01,
                  ) && (
                    <option value={String(cavityConfig.irisScrewDiameterMm)}>
                      自定义 Ø{cavityConfig.irisScrewDiameterMm.toFixed(2)}
                    </option>
                  )}
                {METRIC_SCREW_PRESETS.map((p) => (
                  <option key={p.label} value={String(p.d)}>
                    {p.label} (Ø{p.d.toFixed(1)})
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-1.5 text-[10.5px]">
          <select
            value={cavityConfig.screwMaterial}
            onChange={(e) =>
              setCavityConfig({ screwMaterial: e.target.value as ScrewMetalMaterial })
            }
            className="rf-inp flex-1 min-w-[110px]"
            title="调谐与耦合螺钉材质"
          >
            <option value="silver">镀银黄铜</option>
            <option value="invar_silver">殷钢镀银 (Invar36)</option>
            <option value="copper">无氧紫铜</option>
            <option value="brass">裸黄铜 (C360)</option>
            <option value="stainless_steel">304 不锈钢</option>
          </select>
          {!isOpenChannel && (
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => applyPresetIrisScrewsLive(0)}
                className="rf-btn sm ghost"
              >
                窗螺钉置0
              </button>
              <button
                type="button"
                onClick={() => applyPresetIrisScrewsLive(1.5)}
                className="rf-btn sm acc"
              >
                预置1.5mm
              </button>
            </div>
          )}
        </div>
      </div>

      {liveTuneState && liveTuneState.screwDepths.length > 0 && (
        <CavityScrewsTable {...props} liveTuneState={liveTuneState} />
      )}

      {hasWindowTable && liveTuneState && (
        <IrisWindowsTable {...props} liveTuneState={liveTuneState} />
      )}

      <div
        className="rounded-md border p-2 space-y-1.5"
        style={{ background: 'var(--s0)', borderColor: 'var(--ln)' }}
      >
        <div className="flex items-center justify-between gap-2 text-[10.5px]">
          <span style={{ color: 'var(--t2)' }}>交叉/交指形式</span>
          <select
            value={cavityConfig.crossCouplingStyle}
            onChange={(e) =>
              handleCrossCouplingStyleChange(e.target.value as CrossCouplingStyle)
            }
            className="rf-inp flex-1"
          >
            <option value="interdigital_inline">直条交指起杆</option>
            <option value="capacitive_probe">电容飞杆探针</option>
            <option value="reversed_post">反向起杆 (负耦合)</option>
            <option value="coupling_screw_window">窗口 + 耦合螺钉</option>
            <option value="inductive_iris">感性开窗 (正耦合)</option>
          </select>
        </div>
        {matrixTargets.crossPairs.length === 0 &&
          (cavityConfig.crossCouplingStyle === 'reversed_post' ||
            cavityConfig.crossCouplingStyle === 'capacitive_probe') && (
            <div className="rf-banner warn text-[10px] justify-between gap-1.5">
              <span>
                {cavityConfig.crossCouplingStyle === 'reversed_post'
                  ? '直排拓扑无跨耦合对，反向起杆不生效；如需交替倒置请改用直条交指。'
                  : '直排拓扑无跨耦合对，电容飞杆探针仅在含跨耦合拓扑中生效。'}
              </span>
              {cavityConfig.crossCouplingStyle === 'reversed_post' && (
                <button
                  type="button"
                  onClick={() => handleCrossCouplingStyleChange('interdigital_inline')}
                  className="rf-btn sm acc shrink-0"
                >
                  切直条交指
                </button>
              )}
            </div>
          )}
        <div className="flex flex-col gap-1.5 pt-0.5">
          <button
            type="button"
            onClick={() => void runSpaceMapping()}
            disabled={loading}
            title="纯内存解析代理模型秒级预估整机初值，不启动 HFSS 全波仿真"
            className="rf-btn sm w-full justify-center"
          >
            <Play className="w-3 h-3 fill-current shrink-0" />
            <span className="truncate">{asmBusy ? '预估中...' : '快速解析预估初值'}</span>
          </button>
          <button
            type="button"
            onClick={() => setActiveStage('hfss')}
            title="送入 ③ HFSS 全波仿真与 Auto-ASM 闭环优化"
            className="rf-btn sm pri w-full justify-center"
          >
            <span className="truncate">③ 进入 HFSS 全波仿真</span>
            <ArrowRight className="w-3 h-3 shrink-0" />
          </button>
        </div>
      </div>
    </div>
  )
}
