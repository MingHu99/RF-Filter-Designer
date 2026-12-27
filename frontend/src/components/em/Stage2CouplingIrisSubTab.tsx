import { ArrowLeft, ArrowRight, Wand2 } from 'lucide-react'
import {
  type CavityDesignConfig,
  type ChannelMode,
  type CrossCouplingStyle,
  type EmLiveTuneOverrides,
  type PhysViewportMode,
  useFilterStore,
} from '../../store/useFilterStore'
import { NumericInput } from '../NumericInput'
import {
  type CouplingPairItem,
  type LiveTuneState,
  METRIC_SCREW_PRESETS,
  type MatrixTargetsSummary,
  formatMetricScrewTag,
} from './emTypes'
import { useEmWorkbench } from './EmWorkbenchContext'

export interface Stage2CouplingIrisSubTabProps {
  refMatrix: number[][] | null
  cavityConfig: CavityDesignConfig
  setCavityConfig: (patch: Partial<CavityDesignConfig>) => void
  setStage2Tab3Sub: (sub: 'screws' | 'iris') => void
  setStage2CalTab: (tab: 'unit' | 'qe' | 'coupling') => void
  setPhysViewportMode: (mode: PhysViewportMode) => void
  setWizardStep: (step: 1 | 2 | 3 | 4 | 5) => void
  matrixTargets: MatrixTargetsSummary
  setSelectedPairKey: (key: string) => void
  activeStep3Pair: CouplingPairItem | null
  isBoxGridLayout: boolean
  isCulDeSacLayout: boolean
  isOrthoMultiRow: boolean
  isFoldedLayout: boolean
  isOpenChannel: boolean
  isMmW: boolean
  postMaxSpan: number
  isMatrixSymmetric: boolean
  effSymLock: boolean
  setSymTuneLock: (v: boolean) => void
  setPerCrossWidths?: (v: Record<string, number> | null) => void
  effectiveIrisWidths: number[]
  effectivePostSpacings: number[]
  effectiveIrisThicknesses: number[]
  effectiveIrisScrewDepths: number[]
  effectiveCrossDims: number[]
  effectiveCrossPens: number[]
  maxIrisScrewDepth: number
  liveTuneState?: LiveTuneState | null
  calBusy: boolean
  emLiveTuneOverrides: EmLiveTuneOverrides
  scheduleCalibrationOnStep3Change: (patch: {
    irisThicknessMm?: number
    irisCouplingScrewDepthMm?: number
    irisScrewDepthsByPair?: Record<string, number>
    crossCouplingStyle?: CrossCouplingStyle
    channelMode?: ChannelMode
    endWallClearanceMm?: number
  }) => void
  runCalibrationWizard: () => Promise<void>
  scheduleLive3DRefresh: () => void
  handleCrossCouplingStyleChange: (style: CrossCouplingStyle) => void
  applyPresetIrisScrewsLive?: (val: number) => void
  updateIrisWidthLive?: (idx: number, val: number) => void
  updateIrisScrewDepthLive?: (idx: number, val: number) => void
  updateIrisScrewDiameter: (idx: number, val: number | null) => void
}

function isPreset15Active(
  mainPairs: CouplingPairItem[],
  effectiveIrisScrewDepths: number[],
): boolean {
  const activeDepths = mainPairs
    .map((mp, idx) => ({
      active: Math.abs(mp.mVal) > 1e-5,
      d: effectiveIrisScrewDepths[idx] ?? 0,
    }))
    .filter((item) => item.active)
  return (
    activeDepths.length > 0 &&
    activeDepths.every((item) => Math.abs(item.d - 1.5) < 0.05)
  )
}

interface IrisScrewControlProps {
  pair: CouplingPairItem
  pairKey: string
  screwVal: number
  maxIrisScrewDepth: number
  cavityConfig: CavityDesignConfig
  setCavityConfig: (patch: Partial<CavityDesignConfig>) => void
  matrixTargets: MatrixTargetsSummary
  displayIrisScrewDepths: number[]
  effSymLock: boolean
  symScrewPair?: CouplingPairItem
  updateIrisScrewDepthLive?: (idx: number, val: number) => void
  updateIrisScrewDiameter: (idx: number, val: number | null) => void
}

function IrisScrewControl({
  pair,
  pairKey,
  screwVal,
  maxIrisScrewDepth,
  cavityConfig,
  setCavityConfig,
  matrixTargets,
  displayIrisScrewDepths,
  effSymLock,
  symScrewPair,
  updateIrisScrewDepthLive,
  updateIrisScrewDiameter,
}: IrisScrewControlProps) {
  const rawPairDia = cavityConfig.irisScrewDiametersByPair?.[pairKey]
  const isCustomDia = typeof rawPairDia === 'number' && Number.isFinite(rawPairDia)
  const inheritTag = formatMetricScrewTag(
    cavityConfig.irisScrewDiameterMm ?? cavityConfig.tuningScrewDiameterMm,
  )

  return (
    <div className="inline-flex items-center justify-end gap-1">
      <NumericInput
        min={0}
        max={maxIrisScrewDepth}
        step={0.1}
        precision={2}
        value={screwVal}
        onChange={(nextS) => {
          if (updateIrisScrewDepthLive) {
            updateIrisScrewDepthLive(pair.indexInGroup, nextS)
            return
          }
          const nextMap: Record<string, number> = {}
          matrixTargets.mainPairs.forEach((mp, idx) => {
            nextMap[`${mp.i}-${mp.j}`] =
              displayIrisScrewDepths[idx] ?? cavityConfig.irisCouplingScrewDepthMm
          })
          nextMap[pairKey] = nextS
          if (effSymLock && symScrewPair) {
            nextMap[`${symScrewPair.i}-${symScrewPair.j}`] = nextS
          }
          setCavityConfig({ irisScrewDepthsByPair: nextMap })
        }}
        className="rf-inp sm w-12 text-right"
      />
      <select
        value={isCustomDia ? String(rawPairDia) : 'inherit'}
        onChange={(e) =>
          updateIrisScrewDiameter(
            pair.indexInGroup,
            e.target.value === 'inherit' ? null : Number(e.target.value),
          )
        }
        title="该耦合窗螺钉规格（高频防破孔可单窗改 M1.2 / M1.6；默认继承统一规格）"
        className="rf-inp sm w-auto px-1 text-[9.5px]"
        style={
          isCustomDia
            ? {
                borderColor: 'var(--ac)',
                background: 'var(--ac-s)',
                color: 'var(--ac-tx)',
                fontWeight: 600,
              }
            : { color: 'var(--t2)' }
        }
      >
        <option value="inherit">{inheritTag}</option>
        {METRIC_SCREW_PRESETS.map((p) => (
          <option key={`p-${pairKey}-${p.label}`} value={String(p.d)}>
            {p.label}
          </option>
        ))}
      </select>
    </div>
  )
}

interface CouplingPairRowProps {
  pair: CouplingPairItem
  props: Stage2CouplingIrisSubTabProps
}

function CouplingPairRow({ pair, props }: CouplingPairRowProps) {
  const { ensureLiveBaselineCaptured } = useEmWorkbench()
  const {
    cavityConfig,
    setCavityConfig,
    matrixTargets,
    setSelectedPairKey,
    activeStep3Pair,
    isBoxGridLayout,
    isOrthoMultiRow,
    isFoldedLayout,
    isOpenChannel,
    isMmW,
    postMaxSpan,
    effSymLock,
    setPerCrossWidths,
    effectiveIrisWidths,
    effectivePostSpacings,
    effectiveIrisThicknesses,
    effectiveIrisScrewDepths,
    effectiveCrossDims,
    effectiveCrossPens,
    maxIrisScrewDepth,
    liveTuneState,
    emLiveTuneOverrides,
    scheduleLive3DRefresh,
    updateIrisWidthLive,
    updateIrisScrewDepthLive,
    updateIrisScrewDiameter,
  } = props

  const pairKey = `${pair.i}-${pair.j}`
  const sel = activeStep3Pair ? `${activeStep3Pair.i}-${activeStep3Pair.j}` === pairKey : false
  const isPositiveBoxRail = isOrthoMultiRow && pair.isCross && !pair.isNegative
  const isCapCross =
    (isOrthoMultiRow ? pair.isNegative : pair.isCross) &&
    cavityConfig.crossCouplingStyle === 'capacitive_probe'

  const displayIrisWidths = liveTuneState?.irisWidths ?? effectiveIrisWidths
  const displayPostSpacings = liveTuneState?.postSpacings ?? effectivePostSpacings
  const displayIrisScrewDepths = liveTuneState?.irisScrewDepths ?? effectiveIrisScrewDepths

  const wOrPenVal =
    isOpenChannel && !pair.isCross
      ? displayPostSpacings[pair.indexInGroup] ?? cavityConfig.cavityWidthMm * 1.05
      : pair.isCross
        ? isCapCross
          ? liveTuneState?.crossPens[pairKey] ??
            emLiveTuneOverrides.perCrossPens?.[pairKey] ??
            effectiveCrossPens[pair.indexInGroup] ??
            2.8
          : emLiveTuneOverrides.perCrossWidths?.[pairKey] ??
            effectiveCrossDims[pair.indexInGroup] ??
            5.0
        : isCapCross
          ? liveTuneState?.crossPens[pairKey] ??
            emLiveTuneOverrides.perCrossPens?.[pairKey] ??
            cavityConfig.crossProbePensByPair?.[pairKey] ??
            2.8
          : displayIrisWidths[pair.indexInGroup] ?? 9.0

  const pitchGapMm =
    isOpenChannel && !pair.isCross ? Math.max(0, wOrPenVal - postMaxSpan) : 0
  const screwVal = !pair.isCross
    ? displayIrisScrewDepths[pair.indexInGroup] ?? cavityConfig.irisCouplingScrewDepthMm
    : 0.0
  const isEvenFolded = isFoldedLayout && matrixTargets.order % 2 === 0
  const isOddFolded = isFoldedLayout && matrixTargets.order % 2 === 1
  const tVal = !pair.isCross
    ? isBoxGridLayout
      ? effectiveIrisThicknesses[0] ?? cavityConfig.irisThicknessMm
      : effectiveIrisThicknesses[pair.indexInGroup] ?? cavityConfig.irisThicknessMm
    : isOrthoMultiRow
      ? cavityConfig.irisThicknessMm
      : isEvenFolded
        ? effectiveIrisThicknesses[Math.floor(matrixTargets.order / 2) - 1] ??
          cavityConfig.irisThicknessMm
        : cavityConfig.irisThicknessMm

  const nCols = Math.floor(matrixTargets.order / 2)
  const mirrorMainIdx =
    !pair.isCross &&
    isFoldedLayout &&
    !isOrthoMultiRow &&
    !(isEvenFolded && pair.indexInGroup === nCols - 1)
      ? matrixTargets.order - 2 - pair.indexInGroup
      : -1
  const mirrorPair = mirrorMainIdx >= 0 ? matrixTargets.mainPairs[mirrorMainIdx] : undefined
  const symScrewIdx = !pair.isCross
    ? matrixTargets.mainPairs.length - 1 - pair.indexInGroup
    : -1
  const symScrewPair =
    symScrewIdx >= 0 &&
    symScrewIdx !== pair.indexInGroup &&
    Math.abs(matrixTargets.mainPairs[symScrewIdx]?.mVal ?? 0) > 1e-5
      ? matrixTargets.mainPairs[symScrewIdx]
      : undefined
  const symCrossPair = (() => {
    if (!pair.isCross) return undefined
    const nOrder = matrixTargets.order
    const mA = nOrder + 1 - pair.j
    const mB = nOrder + 1 - pair.i
    const mKey = `${Math.min(mA, mB)}-${Math.max(mA, mB)}`
    if (mKey === pairKey) return undefined
    const cand = matrixTargets.crossPairs.find(
      (cp) => `${cp.i}-${cp.j}` === mKey && Math.abs(cp.mVal) > 1e-5,
    )
    if (!cand) return undefined
    const candIsCap =
      (isOrthoMultiRow ? cand.isNegative : true) &&
      cavityConfig.crossCouplingStyle === 'capacitive_probe'
    return candIsCap === isCapCross ? cand : undefined
  })()
  const symPairKey = pair.isCross
    ? symCrossPair
      ? `${symCrossPair.i}-${symCrossPair.j}`
      : null
    : symScrewPair
      ? `${symScrewPair.i}-${symScrewPair.j}`
      : null

  const dimMin =
    isOpenChannel && !pair.isCross
      ? Number((postMaxSpan + 0.15).toFixed(2))
      : isCapCross
        ? isMmW
          ? 0.15
          : 0.4
        : isMmW
          ? 0.25
          : 1.5
  const dimMax =
    isOpenChannel && !pair.isCross
      ? Number((cavityConfig.cavityWidthMm * 2.4).toFixed(2))
      : isCapCross
        ? Number((0.5 * cavityConfig.cavityWidthMm - (isMmW ? 0.15 : 0.55)).toFixed(2))
        : Number(
            (
              cavityConfig.cavityWidthMm *
              (pair.isCross && !isPositiveBoxRail ? 0.72 : isMmW ? 0.92 : 0.85)
            ).toFixed(2),
          )

  const handleDimChange = (nextVal: number) => {
    if (isCapCross) {
      ensureLiveBaselineCaptured()
      const nextPens: Record<string, number> = {
        ...cavityConfig.crossProbePensByPair,
        ...(emLiveTuneOverrides.perCrossPens ?? {}),
        [pairKey]: nextVal,
      }
      if (effSymLock && symPairKey) {
        nextPens[symPairKey] = nextVal
      }
      setCavityConfig({ crossProbePensByPair: nextPens })
      useFilterStore.getState().setEmLiveTuneOverrides({ perCrossPens: nextPens })
      scheduleLive3DRefresh()
      return
    }
    if (!pair.isCross && updateIrisWidthLive) {
      updateIrisWidthLive(pair.indexInGroup, nextVal)
      return
    }
    if (isOpenChannel && !pair.isCross) {
      const nextMap: Record<string, number> = {
        ...cavityConfig.postSpacingsByPair,
        [pairKey]: nextVal,
      }
      if (effSymLock && symScrewPair) {
        nextMap[`${symScrewPair.i}-${symScrewPair.j}`] = nextVal
      }
      setCavityConfig({ postSpacingsByPair: nextMap })
      return
    }
    if (pair.isCross) {
      ensureLiveBaselineCaptured()
    }
    const nextIrisMap: Record<string, number> = {
      ...cavityConfig.irisWidthsByPair,
      [pairKey]: nextVal,
    }
    if (effSymLock && symPairKey) {
      nextIrisMap[symPairKey] = nextVal
    }
    setCavityConfig({ irisWidthsByPair: nextIrisMap })
    if (pair.isCross && setPerCrossWidths) {
      const nextCrossW: Record<string, number> = {
        ...(emLiveTuneOverrides.perCrossWidths ?? {}),
        [pairKey]: nextVal,
      }
      if (effSymLock && symPairKey) {
        nextCrossW[symPairKey] = nextVal
      }
      setPerCrossWidths(nextCrossW)
      scheduleLive3DRefresh()
    }
  }

  return (
    <tr
      onClick={() => setSelectedPairKey(pairKey)}
      className={`border-b border-[var(--ln)] cursor-pointer ${
        sel ? 'bg-[var(--ac-s)]' : 'hover:bg-[var(--s4)]'
      }`}
    >
      <td className="px-1.5 py-1.5">
        <span
          className="font-semibold"
          style={{ color: pair.isNegative ? 'var(--er)' : 'var(--ac)' }}
        >
          M[{pair.i},{pair.j}]
        </span>
        {pair.isCross ? (
          <span className={`ml-1 rf-tag text-[9px] px-1 ${isPositiveBoxRail ? 'ac' : 'ro'}`}>
            {isPositiveBoxRail ? '纵窗' : isCapCross ? '飞杆' : '跨窗'}
          </span>
        ) : mirrorPair || (effSymLock && symScrewPair) ? (
          <span
            className="ml-1 text-[9px] text-[var(--t3)]"
            title={`对称对 ${(mirrorPair ?? symScrewPair)!.i}-${(mirrorPair ?? symScrewPair)!.j}`}
          >
            ↔{(mirrorPair ?? symScrewPair)!.i}-{(mirrorPair ?? symScrewPair)!.j}
          </span>
        ) : null}
      </td>
      <td className="px-1.5 py-1.5 text-[var(--t0)]">
        {pair.mVal < 0 ? '-' : '+'}
        {pair.kVal.toFixed(4)}
      </td>
      <td className="px-1.5 py-1 text-right" onClick={(e) => e.stopPropagation()}>
        <div className="inline-flex items-center gap-0.5">
          {isCapCross && <span className="text-[9px] text-[var(--wa-tx)]">pen</span>}
          <NumericInput
            min={dimMin}
            max={dimMax}
            step={isMmW ? 0.02 : 0.1}
            precision={isMmW ? 3 : 2}
            value={wOrPenVal}
            onChange={handleDimChange}
            className={`rf-inp sm w-16 text-right ${
              isCapCross ? 'border-[var(--wa)] text-[var(--wa-tx)]' : ''
            }`}
          />
        </div>
      </td>
      {isOpenChannel ? (
        <td
          className="px-1.5 py-1 text-right rf-mono font-semibold"
          style={{ color: pitchGapMm < 0.35 ? 'var(--wa)' : 'var(--ok)' }}
        >
          {!pair.isCross ? `${pitchGapMm.toFixed(2)} mm` : '—'}
        </td>
      ) : (
        <>
          <td className="px-1.5 py-1 text-right" onClick={(e) => e.stopPropagation()}>
            {!pair.isCross ? (
              <IrisScrewControl
                pair={pair}
                pairKey={pairKey}
                screwVal={screwVal}
                maxIrisScrewDepth={maxIrisScrewDepth}
                cavityConfig={cavityConfig}
                setCavityConfig={setCavityConfig}
                matrixTargets={matrixTargets}
                displayIrisScrewDepths={displayIrisScrewDepths}
                effSymLock={effSymLock}
                symScrewPair={symScrewPair}
                updateIrisScrewDepthLive={updateIrisScrewDepthLive}
                updateIrisScrewDiameter={updateIrisScrewDiameter}
              />
            ) : (
              <span className="text-[var(--t3)]">—</span>
            )}
          </td>
          <td className="px-1.5 py-1 text-right" onClick={(e) => e.stopPropagation()}>
            {!pair.isCross ? (
              <NumericInput
                min={isMmW ? 0.25 : 0.5}
                max={20.0}
                step={isMmW ? 0.05 : 0.2}
                precision={2}
                value={tVal}
                onChange={(nextT) => {
                  const nextMap: Record<string, number> = {
                    ...cavityConfig.irisThicknessesByPair,
                    [pairKey]: nextT,
                  }
                  if (mirrorPair) {
                    nextMap[`${mirrorPair.i}-${mirrorPair.j}`] = nextT
                  }
                  setCavityConfig({ irisThicknessesByPair: nextMap })
                  useFilterStore.getState().setEmLiveTuneOverrides({ perIrisThicknesses: null })
                  scheduleLive3DRefresh()
                }}
                className="rf-inp sm w-13 text-right"
              />
            ) : (
              <span
                className="text-[var(--t3)]"
                title={
                  isOddFolded
                    ? '奇阶折叠中央隔墙厚度 t_mid（采用基础隔墙厚度，独立于拐点窗壁厚）'
                    : isEvenFolded
                      ? '折叠中央回转墙与对面跨耦合墙共用同一厚度 t_mid'
                      : '跨耦合隔墙厚度'
                }
              >
                {tVal.toFixed(2)}
              </span>
            )}
          </td>
        </>
      )}
    </tr>
  )
}

export function Stage2CouplingIrisSubTab(props: Stage2CouplingIrisSubTabProps) {
  const {
    refMatrix,
    cavityConfig,
    setCavityConfig,
    setStage2Tab3Sub,
    setStage2CalTab,
    setPhysViewportMode,
    setWizardStep,
    matrixTargets,
    isBoxGridLayout,
    isCulDeSacLayout,
    isOrthoMultiRow,
    isFoldedLayout,
    isOpenChannel,
    isMmW,
    postMaxSpan,
    isMatrixSymmetric,
    effSymLock,
    setSymTuneLock,
    effectiveIrisScrewDepths,
    maxIrisScrewDepth,
    liveTuneState,
    calBusy,
    scheduleCalibrationOnStep3Change,
    runCalibrationWizard,
    handleCrossCouplingStyleChange,
    applyPresetIrisScrewsLive,
  } = props

  const showOpenChannelSwitch =
    cavityConfig.crossCouplingStyle === 'interdigital_inline' &&
    !isFoldedLayout &&
    !isOrthoMultiRow &&
    matrixTargets.crossPairs.length === 0
  const displayIrisScrewDepths = liveTuneState?.irisScrewDepths ?? effectiveIrisScrewDepths
  const preset15Active = isPreset15Active(matrixTargets.mainPairs, displayIrisScrewDepths)
  const activePairs = matrixTargets.allPairs.filter((pair) => Math.abs(pair.mVal) > 1e-5)

  return (
    <>
      <div className="flex items-center justify-between gap-1.5">
        <span className="font-semibold" style={{ color: 'var(--t0)' }}>
          耦合窗与跨耦合
        </span>
        <button
          type="button"
          onClick={() => {
            setStage2CalTab('coupling')
            setPhysViewportMode('k_cal')
          }}
          className="rf-btn sm ghost"
        >
          k 标定曲线
        </button>
      </div>

      <button
        type="button"
        disabled={calBusy || !refMatrix}
        onClick={() => void runCalibrationWizard()}
        className="rf-btn sm acc w-full justify-center"
      >
        <Wand2 className="h-3 w-3" />{' '}
        {calBusy ? '标定中...' : isOpenChannel ? '自动标定杆间距' : '自动标定全部窗口'}
      </button>

      {showOpenChannelSwitch && (
        <div className="rounded border border-[var(--ln)] bg-[var(--s0)] p-1.5 space-y-1">
          <div className="flex items-center justify-between text-[10px]" style={{ color: 'var(--t2)' }}>
            <span>交指直排腔体结构</span>
            <span className="rf-mono text-[9.5px]" style={{ color: 'var(--ac-tx)' }}>
              {isOpenChannel ? '0 隔墙 · 连续槽道' : '带隔墙耦合窗'}
            </span>
          </div>
          <div className="rf-seg w-full flex">
            <button
              type="button"
              onClick={() =>
                scheduleCalibrationOnStep3Change({
                  channelMode: 'open_channel',
                  irisThicknessMm: 0,
                  irisCouplingScrewDepthMm: 0,
                  irisScrewDepthsByPair: {},
                })
              }
              className={`flex-1 justify-center ${isOpenChannel ? 'on' : ''}`}
            >
              无隔墙贯通槽道 (推荐)
            </button>
            <button
              type="button"
              onClick={() =>
                scheduleCalibrationOnStep3Change({
                  channelMode: 'iris_septum',
                  irisThicknessMm:
                    cavityConfig.irisThicknessMm > 0.2
                      ? cavityConfig.irisThicknessMm
                      : isMmW
                        ? 0.6
                        : 2.0,
                })
              }
              className={`flex-1 justify-center ${!isOpenChannel ? 'on' : ''}`}
            >
              带隔墙耦合窗
            </button>
          </div>
        </div>
      )}

      <div className="grid grid-cols-3 gap-2 items-end">
        {isOpenChannel ? (
          <label className="flex flex-col gap-1 min-w-0">
            <span className="text-[var(--t2)] text-[10.5px] truncate" title="首尾谐振杆中心到端壁的净距 s_end (mm)">
              端壁净距 (mm)
            </span>
            <NumericInput
              min={Number(Math.max(0.35, 0.5 * postMaxSpan + 0.15).toFixed(2))}
              max={Number(Math.max(2.0, cavityConfig.cavityWidthMm * 1.5).toFixed(2))}
              step={isMmW ? 0.05 : 0.2}
              precision={2}
              value={cavityConfig.endWallClearanceMm ?? Number((0.5 * cavityConfig.cavityWidthMm).toFixed(2))}
              onChange={(v) => scheduleCalibrationOnStep3Change({ endWallClearanceMm: v })}
              className="rf-inp w-full"
            />
          </label>
        ) : (
          <label className="flex flex-col gap-1 min-w-0">
            <span className="text-[var(--t2)] text-[10.5px] truncate" title="内部腔间默认耦合壁厚度（可在下表按窗独立分组设定）">
              耦合壁厚 (mm)
            </span>
            <NumericInput
              min={0.25}
              max={15}
              step={0.1}
              precision={2}
              value={cavityConfig.irisThicknessMm}
              onChange={(v) => scheduleCalibrationOnStep3Change({ irisThicknessMm: v })}
              className="rf-inp w-full"
            />
          </label>
        )}
        <label className="flex flex-col gap-1 min-w-0">
          <span className="text-[var(--t2)] text-[10.5px] truncate" title="独立外腔壳体壁厚（容纳烧结玻珠与接头法兰）">
            外腔壁厚 (mm)
          </span>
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
          <span className="text-[var(--t2)] text-[10.5px] truncate" title="交叉 / 特殊耦合实现形式">
            交叉耦合
          </span>
          <select
            value={cavityConfig.crossCouplingStyle}
            onChange={(e) => handleCrossCouplingStyleChange(e.target.value as CrossCouplingStyle)}
            className="rf-inp w-full"
          >
            <option value="interdigital_inline">直条交指起杆</option>
            <option value="capacitive_probe">电容飞杆探针</option>
            <option value="reversed_post">反向起杆 (负耦合)</option>
            <option value="coupling_screw_window">窗口 + 耦合螺钉</option>
            <option value="inductive_iris">感性开窗 (正耦合)</option>
          </select>
        </label>
      </div>

      {matrixTargets.crossPairs.length === 0 &&
        (cavityConfig.crossCouplingStyle === 'reversed_post' ||
          cavityConfig.crossCouplingStyle === 'capacitive_probe') && (
          <div className="rf-banner warn text-[10.5px] justify-between gap-2">
            <span>
              {cavityConfig.crossCouplingStyle === 'reversed_post'
                ? '当前直排拓扑无非相邻交叉耦合对，「反向起杆」不改变主路正装谐振杆；如需整机交替倒置起杆请选「直条交指起杆」。'
                : '当前直排拓扑无非相邻交叉耦合对，「电容飞杆探针」仅在 CQ / CT / Box 等跨耦合拓扑中生效。'}
            </span>
            {cavityConfig.crossCouplingStyle === 'reversed_post' && (
              <button
                type="button"
                onClick={() => handleCrossCouplingStyleChange('interdigital_inline')}
                className="rf-btn sm pri shrink-0"
              >
                切换直条交指
              </button>
            )}
          </div>
        )}

      {matrixTargets.crossPairs.some((p) => p.mVal < -1e-4) &&
        cavityConfig.crossCouplingStyle === 'inductive_iris' && (
          <div className="rf-banner warn text-[11px] justify-between">
            <span>
              目标交叉耦合为负值（容性），全高感性开窗会产生同号正耦合导致带外零点消失；建议改用「电容飞杆探针」。
            </span>
            <button
              type="button"
              onClick={() =>
                scheduleCalibrationOnStep3Change({ crossCouplingStyle: 'capacitive_probe' })
              }
              className="rf-btn sm pri shrink-0"
            >
              一键切换为飞杆探针
            </button>
          </div>
        )}

      {!isOpenChannel && (
        <div className="rounded border border-[var(--ln)] bg-[var(--s2)] p-2 space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span
              className="text-[var(--t1)] font-medium"
              title={`全高三轴 CNC 通槽耦合调谐螺钉深度（0..${cavityConfig.cavityHeightMm.toFixed(1)} mm）`}
            >
              逐窗耦合螺钉
            </span>
            <label
              className={`inline-flex items-center gap-1 text-[10px] text-[var(--ac-tx)] select-none ${
                isMatrixSymmetric ? 'cursor-pointer' : 'opacity-50 cursor-not-allowed'
              }`}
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
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  if (applyPresetIrisScrewsLive) {
                    applyPresetIrisScrewsLive(0)
                  } else {
                    scheduleCalibrationOnStep3Change({
                      irisCouplingScrewDepthMm: 0,
                      irisScrewDepthsByPair: {},
                    })
                  }
                }}
                className={`rf-btn sm text-[10px] ${
                  displayIrisScrewDepths.every((d) => d <= 0.05)
                    ? 'on font-semibold'
                    : ''
                }`}
              >
                螺钉置 0
              </button>
              <button
                type="button"
                onClick={() => {
                  if (applyPresetIrisScrewsLive) {
                    applyPresetIrisScrewsLive(1.5)
                  } else {
                    const preset = Number(Math.min(maxIrisScrewDepth, 1.5).toFixed(2))
                    const nextMap: Record<string, number> = {}
                    for (const mp of matrixTargets.mainPairs) {
                      nextMap[`${mp.i}-${mp.j}`] = Math.abs(mp.mVal) <= 1e-5 ? 0 : preset
                    }
                    scheduleCalibrationOnStep3Change({
                      irisCouplingScrewDepthMm: preset,
                      irisScrewDepthsByPair: nextMap,
                    })
                  }
                }}
                className={`rf-btn sm text-[10px] ${preset15Active ? 'warn font-semibold' : ''}`}
              >
                预置 1.5mm
              </button>
            </div>
            <span className="font-mono text-[10px] text-[var(--t2)]">
              [{displayIrisScrewDepths.map((v) => v.toFixed(2)).join(', ')}] mm
            </span>
          </div>
        </div>
      )}

      <div className="space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-1 text-[var(--t2)] text-[10.5px]">
          <span
            title={
              isOpenChannel
                ? '无隔墙贯通槽道：直接由相邻杆中心距 s_ij 控制倏逝耦合 k_ij（0 隔墙 · CNC 一刀铣通）'
                : `点击耦合对实时预览 3D 全高通槽/耦合螺钉/U型槽飞杆${
                    isBoxGridLayout
                      ? '（2×M 盒型双排：正耦合纵窗/横窗与负耦合飞杆自动分流）'
                      : isCulDeSacLayout
                        ? '（交错三排 Cul-de-Sac：正交共享隔墙，零斜向跨越）'
                        : isFoldedLayout
                          ? '（折叠拓扑已自动镜像对称列壁厚）'
                          : ''
                  }`
            }
          >
            {isOpenChannel ? '贯通槽道杆间距（点击预览双腔 3D）' : '耦合窗参数（点击预览双腔 3D）'}
          </span>
        </div>
        <div className="max-h-[250px] overflow-auto rounded border border-[var(--ln)] bg-[var(--s2)]">
          <table className="w-full min-w-[300px] text-left font-mono text-[10px] tabular-nums">
            <thead className="border-b border-[var(--ln)] bg-[var(--s2)] text-[var(--t2)]">
              <tr>
                <th className="px-1.5 py-1">耦合对</th>
                <th className="px-1.5 py-1">目标 k</th>
                <th className="px-1.5 py-1 text-right">
                  {isOpenChannel ? '杆中心距 s_ij (mm)' : '窗宽/插深 (mm)'}
                </th>
                {isOpenChannel ? (
                  <th className="px-1.5 py-1 text-right">净空 g_ij</th>
                ) : (
                  <>
                    <th className="px-1.5 py-1 text-right">耦合螺钉 s_c (mm)</th>
                    <th className="px-1.5 py-1 text-right">壁厚 t (mm)</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {activePairs.map((pair) => (
                <CouplingPairRow key={`${pair.i}-${pair.j}`} pair={pair} props={props} />
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 pt-2 border-t border-[var(--ln)]">
        <button type="button" onClick={() => setWizardStep(2)} className="rf-btn sm">
          <ArrowLeft className="h-3 w-3" /> 上一步
        </button>
        <button
          type="button"
          onClick={() => setStage2Tab3Sub('screws')}
          className="rf-btn sm acc"
        >
          螺钉与杆长 <ArrowRight className="h-3 w-3" />
        </button>
      </div>
    </>
  )
}
