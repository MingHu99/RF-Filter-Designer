import type {
  CavityDesignConfig,
  ChannelMode,
  CrossCouplingStyle,
  EmLiveTuneOverrides,
  PhysViewportMode,
  WorkflowStage,
} from '../../store/useFilterStore'
import { Stage2CouplingIrisSubTab } from './Stage2CouplingIrisSubTab'
import { Stage2CouplingScrewsSubTab } from './Stage2CouplingScrewsSubTab'
import type {
  CouplingPairItem,
  LiveTuneState,
  MatrixTargetsSummary,
} from './emTypes'

export interface Stage2CouplingTabProps {
  spec: { order: number }
  refMatrix: number[][] | null
  cavityConfig: CavityDesignConfig
  setCavityConfig: (patch: Partial<CavityDesignConfig>) => void
  stage2Tab3Sub: 'screws' | 'iris'
  setStage2Tab3Sub: (sub: 'screws' | 'iris') => void
  setStage2CalTab: (tab: 'unit' | 'qe' | 'coupling') => void
  setPhysViewportMode: (mode: PhysViewportMode) => void
  setActiveStage: (stage: WorkflowStage) => void
  setWizardStep: (step: 1 | 2 | 3 | 4 | 5) => void
  matrixTargets: MatrixTargetsSummary
  setSelectedPairKey: (key: string) => void
  activeStep3Pair: CouplingPairItem | null
  isBoxGridLayout?: boolean
  isCulDeSacLayout?: boolean
  isCascadedTripletLayout?: boolean
  isFoldedLayout: boolean
  isMatrixSymmetric?: boolean
  setPerCrossWidths?: (v: Record<string, number> | null) => void
  effectiveIrisWidths: number[]
  effectivePostSpacings: number[]
  effectiveIrisThicknesses: number[]
  effectiveIrisScrewDepths: number[]
  effectiveCrossDims: number[]
  effectiveCrossPens: number[]
  maxIrisScrewDepth: number
  liveTuneState: LiveTuneState | null
  hasLiveTuneOverrides: boolean
  cmeAppliedIndices: number[]
  hoveredResonatorIdx: number | null
  setHoveredResonatorIdx: (idx: number | null) => void
  symTuneLock: boolean
  setSymTuneLock: (v: boolean) => void
  loading: boolean
  asmBusy?: boolean
  calBusy: boolean
  emSmData: Record<string, unknown> | null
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
  runSpaceMapping: () => Promise<void>
  nudgeAllScrews: (delta: number) => void
  resetLiveTune: () => void
  applyPresetIrisScrewsLive: (val: number) => void
  updateScrewDepth: (idx: number, val: number) => void
  updateRodLengthLive: (idx: number, val: number) => void
  updateIrisWidthLive: (idx: number, val: number) => void
  updateIrisScrewDepthLive: (idx: number, val: number) => void
  updateIrisScrewDiameter: (idx: number, val: number | null) => void
}

export function Stage2CouplingTab(props: Stage2CouplingTabProps) {
  const {
    cavityConfig,
    stage2Tab3Sub,
    setStage2Tab3Sub,
    matrixTargets,
    setSelectedPairKey,
    isBoxGridLayout = false,
    isCulDeSacLayout = false,
    isCascadedTripletLayout = false,
    isFoldedLayout,
    isMatrixSymmetric = true,
    symTuneLock,
    asmBusy = false,
    scheduleCalibrationOnStep3Change,
    scheduleLive3DRefresh,
  } = props

  const isOrthoMultiRow = isBoxGridLayout || isCulDeSacLayout || isCascadedTripletLayout
  const effSymLock = symTuneLock && isMatrixSymmetric
  const isOpenChannel =
    !isFoldedLayout &&
    !isOrthoMultiRow &&
    matrixTargets.crossPairs.length === 0 &&
    matrixTargets.mainPairs.every((p) => Math.abs(p.mVal) > 1e-5) &&
    cavityConfig.crossCouplingStyle === 'interdigital_inline' &&
    cavityConfig.channelMode === 'open_channel'
  const isMmW = cavityConfig.cavityWidthMm < 5.0 || cavityConfig.cavityHeightMm < 5.0
  const postMaxSpan =
    cavityConfig.postStyle === 'top_hat_disk' || cavityConfig.postStyle === 'stepped_sir'
      ? Math.max(cavityConfig.rodDiameterMm, cavityConfig.topHatDiameterMm)
      : cavityConfig.rodDiameterMm

  const handleCrossCouplingStyleChange = (style: CrossCouplingStyle) => {
    const defaultIrisThickness =
      cavityConfig.irisThicknessMm > 0.2 ? cavityConfig.irisThicknessMm : isMmW ? 0.6 : 2.0

    if (style === 'interdigital_inline') {
      if (matrixTargets.mainPairs.length > 0) {
        const firstMain = matrixTargets.mainPairs[0]
        setSelectedPairKey(`${firstMain.i}-${firstMain.j}`)
      }
      if (!isFoldedLayout && !isOrthoMultiRow && matrixTargets.crossPairs.length === 0) {
        scheduleCalibrationOnStep3Change({
          crossCouplingStyle: style,
          channelMode: 'open_channel',
          irisThicknessMm: 0,
          irisCouplingScrewDepthMm: 0,
          irisScrewDepthsByPair: {},
        })
      } else {
        scheduleCalibrationOnStep3Change({
          crossCouplingStyle: style,
          channelMode: 'iris_septum',
          irisThicknessMm: defaultIrisThickness,
        })
      }
    } else {
      if (matrixTargets.crossPairs.length > 0) {
        const firstCross = matrixTargets.crossPairs[0]
        setSelectedPairKey(`${firstCross.i}-${firstCross.j}`)
      }
      scheduleCalibrationOnStep3Change({
        crossCouplingStyle: style,
        channelMode: 'iris_septum',
        irisThicknessMm: defaultIrisThickness,
      })
    }
    scheduleLive3DRefresh()
  }

  return (
    <>
      <div className="rf-seg w-full flex">
        <button
          type="button"
          onClick={() => setStage2Tab3Sub('screws')}
          className={`flex-1 justify-center ${stage2Tab3Sub === 'screws' ? 'on' : ''}`}
        >
          螺钉与杆长
        </button>
        <button
          type="button"
          onClick={() => setStage2Tab3Sub('iris')}
          className={`flex-1 justify-center ${stage2Tab3Sub === 'iris' ? 'on' : ''}`}
        >
          窗宽与跨耦合
        </button>
      </div>

      {stage2Tab3Sub === 'iris' ? (
        <Stage2CouplingIrisSubTab
          {...props}
          isBoxGridLayout={isBoxGridLayout}
          isCulDeSacLayout={isCulDeSacLayout}
          isOrthoMultiRow={isOrthoMultiRow}
          isOpenChannel={isOpenChannel}
          isMmW={isMmW}
          postMaxSpan={postMaxSpan}
          isMatrixSymmetric={isMatrixSymmetric}
          effSymLock={effSymLock}
          handleCrossCouplingStyleChange={handleCrossCouplingStyleChange}
        />
      ) : (
        <Stage2CouplingScrewsSubTab
          {...props}
          isBoxGridLayout={isBoxGridLayout}
          isOrthoMultiRow={isOrthoMultiRow}
          isOpenChannel={isOpenChannel}
          isMmW={isMmW}
          postMaxSpan={postMaxSpan}
          isMatrixSymmetric={isMatrixSymmetric}
          effSymLock={effSymLock}
          asmBusy={asmBusy}
          handleCrossCouplingStyleChange={handleCrossCouplingStyleChange}
        />
      )}
    </>
  )
}
