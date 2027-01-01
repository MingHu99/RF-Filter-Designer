import type React from 'react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  Activity,
  AlertTriangle,
  Box,
  CheckCircle2,
  Code2,
  Copy,
  Download,
  FileCode2,
  History,
  Play,
  Plus,
  Sparkles,
  Table2,
  Target,
  Trophy,
  X,
} from 'lucide-react'
import { postJsonEnvelope } from '../../lib/apiClient'
import {
  buildPlanarOrWaveguideExportPayload,
  isPlanarLpfKind,
} from '../../lib/payloads/planarAndWaveguidePayload'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import {
  computeDesignFingerprint,
  isOriginSigFresh,
  useFilterStore,
} from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'
import { NumericInput } from '../NumericInput'
import { SplitResizer } from '../ui/SplitResizer'
import type { EChartsOption } from 'echarts'
import { getChartTheme } from '../../lib/chartTheme'
import { LazyFilter3DViewer } from './Lazy3DViewers'
import { LiveTuningRack } from './LiveTuningRack'
import { formatDualMaterialLabel } from './MaterialDualSwatch'
import { Planar2DBlueprintViewer } from './Planar2DBlueprintViewer'
import { PlanarElementScheduleTable } from './PlanarElementScheduleTable'
import { PlanarGoalOptDrawer } from './PlanarGoalOptDrawer'
import {
  PlanarSiwStudioCard,
  type PlanarGoalOptOverlay,
  type PlanarLpfResponseOverlay,
  type PlanarSiwSynthTelemetry,
} from './PlanarSiwStudioCard'
import { TAP_STYLES } from './emTypes'
import { useEmWorkbench } from './EmWorkbenchContext'

const C0_MM_MHZ = 299_792.458

interface PlanarUnitSimData {
  mode_label: string
  f_res_mhz: number
  f_spurious_mhz: number
  spurious_ratio: number
  unloaded_q: number
  bw_3db_mhz: number
  tuning_sensitivity_mhz_per_mm: number | null
  freq_mhz: number[]
  s11_db: number[]
  s21_db: number[]
}

export function PlanarAndCoTuneDesk() {
  const {
    activeTimelineId,
    adjustStep5StageH,
    applyPresetIrisScrewsLive,
    asmBusy,
    cavityConfig,
    cmeAppliedIndices,
    cmeRecommendedDepths,
    coTuneSplitOpen,
    copyScriptText,
    downloadScriptFile,
    effectiveIrisScrewDepths,
    effectiveIrisWidths,
    effectivePostSpacings,
    exportCad,
    exportMachiningBom,
    filterKind,
    fullFilterTargetChartOption,
    generateSolverScript,
    hasLiveTuneOverrides,
    hfssDrawerOpen,
    hfssJob,
    hfssLaunching,
    isBoxGridLayout,
    isCulDeSacLayout,
    isMatrixSymmetric,
    isOpenChannel,
    liveIrisScrewDepthsMap,
    liveTuneState,
    loading,
    matrixTargets,
    maxIters,
    notify,
    nudgeAllScrews,
    pairedScrewView,
    pendingRollbackRefreshRef,
    previewBusy,
    rackTab,
    recordTuningRound,
    refMatrix,
    refresh3DPreview,
    resetLiveTune,
    resetStep5StageH,
    restoreTuningRound,
    runSpaceMapping,
    sceneData,
    scriptCopied,
    scriptFilename,
    scriptText,
    scriptTitle,
    setActiveStage,
    setHfssDrawerOpen,
    setHfssJob,
    setHoveredResonatorIdx,
    setMaxIters,
    setPairedScrewView,
    setRackTab,
    setScriptText,
    setStep5LeftPct,
    setSymTuneLock,
    setTargetRl,
    setTimelineExpanded,
    smChartOption,
    smData,
    step5LeftPct,
    step5RowRef,
    step5StageH,
    symTuneLock,
    syncHfssVariables,
    targetRl,
    timelineExpanded,
    tuningTimeline,
    updateCavityScrewDiameter,
    updateCrossPenLive,
    updateIrisScrewDepthLive,
    updateIrisScrewDiameter,
    updateIrisWidthLive,
    updateRodLengthLive,
    updateScrewDepth,
    updateTapHeightLive,
  } = useEmWorkbench()
  // Isolated high-frequency hover subscription so pointer hover never re-renders the root EM controller
  const hoveredResonatorIdx = useFilterStore((s) => s.hoveredResonatorIdx)
  const hoveredCouplingPair = useFilterStore((s) => s.hoveredCouplingPair)
  const hoveredPortIdx = useFilterStore((s) => s.hoveredPortIdx)
  const setHoveredCouplingPair = useFilterStore((s) => s.setHoveredCouplingPair)
  const setHoveredPortIdx = useFilterStore((s) => s.setHoveredPortIdx)
  const linked3DFocusTarget = useFilterStore((s) => s.linked3DFocusTarget)
  const linked3DFocusSeq = useFilterStore((s) => s.linked3DFocusSeq)
  const clearLinked3DFocus = useFilterStore((s) => s.clearLinked3DFocus)
  const spec = useFilterStore((s) => s.spec)
  const theme = useFilterStore((s) => s.theme)
  const planarAsmConvergedRaw = useFilterStore((s) => s.planarAsmConverged)
  const planarAsmConvergedOriginSig = useFilterStore((s) => s.planarAsmConvergedOriginSig)
  const activeMatrixForFp = useFilterStore((s) => s.activeMatrix)
  const planarAsmConverged = useMemo(
    () =>
      isOriginSigFresh(
        planarAsmConvergedOriginSig,
        computeDesignFingerprint(spec, activeMatrixForFp),
      )
        ? planarAsmConvergedRaw
        : null,
    [planarAsmConvergedRaw, planarAsmConvergedOriginSig, spec, activeMatrixForFp],
  )
  const [planarViewTab, setPlanarViewTab] = useState<'3d' | '2d_blueprint' | 'schedule'>('3d')
  const [planarChartTab, setPlanarChartTab] = useState<'system' | 'unit_sim'>('system')
  const [goalDrawerOpen, setGoalDrawerOpen] = useState(false)
  const [planarLpfResp, setPlanarLpfResp] = useState<PlanarLpfResponseOverlay | null>(null)
  const [goalOptOverlay, setGoalOptOverlay] = useState<PlanarGoalOptOverlay | null>(null)
  const [planarSynthTel, setPlanarSynthTel] = useState<PlanarSiwSynthTelemetry | null>(null)
  const [unitSim, setUnitSim] = useState<PlanarUnitSimData | null>(null)
  const [unitSimBusy, setUnitSimBusy] = useState(false)
  const [unitSimErr, setUnitSimErr] = useState<string | null>(null)
  const [showSmView, setShowSmView] = useState(true)
  const scriptModalRef = useRef<HTMLDivElement | null>(null)
  const closeScriptModal = useCallback(() => setScriptText(null), [setScriptText])
  useDialogFocusTrap(Boolean(scriptText), scriptModalRef, closeScriptModal)
  const isCoax = filterKind === 'coaxial_cavity'
  const isLpfNow = isPlanarLpfKind(filterKind)
  const isPlanarBpfOrSiw =
    !isCoax && filterKind !== 'waveguide_iris' && !isLpfNow
  const activePlanarSynthTel =
    planarSynthTel && planarSynthTel.filter_kind === filterKind ? planarSynthTel : null
  const scheduleRowCount =
    activePlanarSynthTel?.stages?.length ||
    (activePlanarSynthTel?.cavities?.length
      ? activePlanarSynthTel.cavities.length +
        (activePlanarSynthTel.apertures?.length ?? 0) +
        (activePlanarSynthTel.feed ? 1 : 0)
      : 0) ||
    activePlanarSynthTel?.resonator_lengths_mm?.length ||
    0

  useEffect(() => {
    setPlanarSynthTel((prev) => (prev && prev.filter_kind === filterKind ? prev : null))
    setUnitSim(null)
    setUnitSimErr(null)
    if (!isLpfNow) {
      setPlanarLpfResp(null)
    }
  }, [filterKind, isLpfNow])

  useEffect(() => {
    if (smData && smData.filter_kind === filterKind) {
      setShowSmView(true)
    }
  }, [smData, filterKind])

  useEffect(() => {
    if (!isPlanarBpfOrSiw) {
      setPlanarChartTab('system')
    }
  }, [isPlanarBpfOrSiw])

  useEffect(() => {
    if (!isPlanarBpfOrSiw || planarChartTab !== 'unit_sim') return
    const controller = new AbortController()
    const telForKind = planarSynthTel?.filter_kind === filterKind ? planarSynthTel : null
    const f0 = Math.max(50, spec.center_freq_mhz || 2400)
    const er = Math.max(1.0, cavityConfig.substrateEr || 3.66)
    const hMm = Math.max(0.05, cavityConfig.substrateHeightMm || 0.508)
    let payload: Record<string, unknown>
    if (filterKind === 'siw_cavity') {
      const viaD = cavityConfig.siwViaDiameterMm ?? Number(telForKind?.via_diameter_mm ?? 0.4)
      const viaP = cavityConfig.siwViaPitchMm ?? Number(telForKind?.via_pitch_mm ?? 0.75)
      const aEff = C0_MM_MHZ / (2 * f0 * 0.72 * Math.sqrt(er))
      const aSiw = Number(
        telForKind?.a_siw_mm ??
          telForKind?.cavities?.[0]?.width_siw_mm ??
          aEff + (viaD * viaD) / (0.95 * Math.max(0.1, viaP)),
      )
      const lamG = (C0_MM_MHZ / (f0 * Math.sqrt(er))) / Math.sqrt(1 - 0.72 * 0.72)
      const cavL = Number(
        telForKind?.cavity_lengths_mm?.[0] ??
          telForKind?.cavities?.[0]?.length_siw_mm ??
          0.5 * lamG,
      )
      payload = {
        kind: 'waveguide_siw',
        material: 'copper',
        er,
        height_mm: hMm,
        a_siw_mm: aSiw,
        cavity_length_mm: Math.max(0.5, cavL),
        via_diameter_mm: viaD,
        via_pitch_mm: viaP,
      }
    } else {
      const erEffApprox = 0.5 * (er + 1) + 0.5 * (er - 1) * 0.82
      const halfWave = C0_MM_MHZ / (2 * f0 * Math.sqrt(erEffApprox))
      const lens = telForKind?.resonator_lengths_mm ?? []
      const midLen = lens.length > 0 ? Number(lens[Math.floor(lens.length / 2)]) : halfWave
      // Interdigital & coupled-line stage lengths are ~λ/4; stub-LC is heavily loaded (< λ/4).
      // Unit-sim microstrip models a straight open-ended λ/2 resonator at f0.
      const effLen =
        filterKind === 'microstrip_stub_lc'
          ? Math.max(0.4, halfWave)
          : filterKind === 'microstrip_interdigital' || filterKind === 'microstrip_coupled_line'
            ? Math.max(0.4, midLen * 2.0)
            : Math.max(0.4, midLen)
      const wMm = Number(
        telForKind?.resonator_width_mm ??
          telForKind?.feed_width_mm ??
          Math.max(0.15, hMm * (er > 6 ? 0.92 : 1.85)),
      )
      payload = {
        kind: 'microstrip',
        material: 'copper',
        er,
        width_mm: Math.max(0.05, wMm),
        length_mm: effLen,
        height_mm: hMm,
      }
    }
    const timer = window.setTimeout(() => {
      setUnitSimBusy(true)
      setUnitSimErr(null)
      void postJsonEnvelope<PlanarUnitSimData>('/api/v1/dimension/unit-sim', payload, {
        signal: controller.signal,
        timeoutMs: 25_000,
        fallbackError: '单单元本征模仿真失败',
      })
        .then(({ data }) => {
          if (!controller.signal.aborted && data) setUnitSim(data)
        })
        .catch((e: unknown) => {
          if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
          setUnitSimErr(e instanceof Error ? e.message : '单单元本征模仿真失败')
        })
        .finally(() => {
          if (!controller.signal.aborted) setUnitSimBusy(false)
        })
    }, 240)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [
    isPlanarBpfOrSiw,
    planarChartTab,
    filterKind,
    spec.center_freq_mhz,
    cavityConfig.substrateEr,
    cavityConfig.substrateHeightMm,
    cavityConfig.siwViaDiameterMm,
    cavityConfig.siwViaPitchMm,
    planarSynthTel,
  ])

  const unitSimChartOption = useMemo<EChartsOption | null>(() => {
    if (!unitSim || unitSim.freq_mhz.length < 2) return null
    const ct = getChartTheme(theme)
    const zip = (y: number[]) =>
      unitSim.freq_mhz.map((f, i) => [Number(f.toFixed(2)), Number(Math.max(-55, y[i] ?? 0).toFixed(2))])
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: ct.tooltipBg,
        borderColor: ct.tooltipBorder,
        textStyle: { color: ct.tooltipText, fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 4, textStyle: { color: ct.legendText, fontSize: 11 } },
      grid: { left: 46, right: 16, top: 32, bottom: 32 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        nameLocation: 'middle',
        nameGap: 20,
        axisLabel: { color: ct.axisLabel, fontSize: 10 },
        nameTextStyle: { color: ct.axisName, fontSize: 10 },
        splitLine: { lineStyle: { color: ct.splitLine, type: 'dashed' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -55,
        max: 2,
        axisLabel: { color: ct.axisLabel, fontSize: 10 },
        nameTextStyle: { color: ct.axisName, fontSize: 10 },
        splitLine: { lineStyle: { color: ct.splitLine } },
      },
      series: [
        {
          name: 'Unit S11 (dB)',
          type: 'line',
          showSymbol: false,
          data: zip(unitSim.s11_db),
          lineStyle: { color: '#38bdf8', width: 1.8, type: 'dashed' },
          itemStyle: { color: '#38bdf8' },
        },
        {
          name: 'Unit S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: zip(unitSim.s21_db),
          lineStyle: { color: '#fb923c', width: 2.2 },
          itemStyle: { color: '#fb923c' },
          markLine: {
            silent: true,
            symbol: 'none',
            lineStyle: { color: '#34d399', type: 'dashed', width: 1.4 },
            label: {
              show: false,
            },
            data: [{ xAxis: Number(unitSim.f_res_mhz.toFixed(2)) }],
          },
        },
      ],
    }
  }, [unitSim, theme])

  const goalOptChartOption = useMemo<EChartsOption | null>(() => {
    if (!goalOptOverlay || goalOptOverlay.filter_kind !== filterKind) return null
    const aft = goalOptOverlay.after_response
    const bef = goalOptOverlay.before_response
    if (!aft?.freq_mhz?.length || aft.freq_mhz.length < 2) return null
    const ct = getChartTheme(theme)
    const zipArr = (fx: number[], yx: number[]) =>
      fx.map((f, i) => [Number(f.toFixed(1)), Number(Math.max(-85, yx[i] ?? 0).toFixed(2))])
    const goalPts = goalOptOverlay.goal_evals.map((g) => ({
      value: [
        Number((g.freq_end_mhz ? 0.5 * (g.freq_mhz + g.freq_end_mhz) : g.freq_mhz).toFixed(1)),
        Number((-g.target_rejection_db).toFixed(2)),
      ],
      itemStyle: { color: g.passed ? '#34d399' : '#f43f5e' },
    }))
    const markLines: Array<Record<string, unknown>> = goalOptOverlay.goal_evals.map((g) => ({
      xAxis: Number(g.freq_mhz.toFixed(1)),
      lineStyle: { color: g.passed ? '#34d399' : '#f43f5e', type: 'dotted', width: 1.4 },
      label: {
        color: g.passed ? '#34d399' : '#f43f5e',
        fontSize: 9.5,
        position: 'insideEndTop',
        formatter: () => `${g.freq_mhz.toFixed(0)} (-${g.target_rejection_db.toFixed(0)}dB)`,
      },
    }))
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: ct.tooltipBg,
        borderColor: ct.tooltipBorder,
        textStyle: { color: ct.tooltipText, fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 4, textStyle: { color: ct.legendText, fontSize: 10.5 } },
      grid: { left: 46, right: 16, top: 34, bottom: 32 },
      xAxis: {
        type: 'value',
        name: 'MHz',
        nameLocation: 'middle',
        nameGap: 20,
        min: goalOptOverlay.mode === 'lpf' ? 0 : Math.floor(aft.freq_mhz[0]),
        max: Math.ceil(aft.freq_mhz[aft.freq_mhz.length - 1]),
        axisLabel: { color: ct.axisLabel, fontSize: 10 },
        nameTextStyle: { color: ct.axisName, fontSize: 10 },
        splitLine: { lineStyle: { color: ct.splitLine, type: 'dashed' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -85,
        max: 5,
        axisLabel: { color: ct.axisLabel, fontSize: 10 },
        nameTextStyle: { color: ct.axisName, fontSize: 10 },
        splitLine: { lineStyle: { color: ct.splitLine } },
      },
      series: [
        {
          name: '优化前 S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: zipArr(bef.freq_mhz, bef.s21_db),
          lineStyle: { color: '#94a3b8', width: 1.5, type: 'dashed' },
          itemStyle: { color: '#94a3b8' },
        },
        {
          name: '优化后 S11 (dB)',
          type: 'line',
          showSymbol: false,
          data: zipArr(aft.freq_mhz, aft.s11_db),
          lineStyle: { color: '#38bdf8', width: 1.7, type: 'dashed' },
          itemStyle: { color: '#38bdf8' },
        },
        {
          name: '优化后 S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: zipArr(aft.freq_mhz, aft.s21_db),
          lineStyle: { color: '#34d399', width: 2.3 },
          itemStyle: { color: '#34d399' },
          markLine: { silent: true, symbol: 'none', data: markLines },
        },
        {
          name: '抑制目标点',
          type: 'scatter',
          symbol: 'diamond',
          symbolSize: 9,
          data: goalPts,
          z: 6,
        },
      ],
    }
  }, [goalOptOverlay, filterKind, theme])
  const lpfTargetChartOption = useMemo<EChartsOption | null>(() => {
    if (!isLpfNow || !planarLpfResp || planarLpfResp.freq_mhz.length < 2) return null
    const ct = getChartTheme(theme)
    const s11Pts = planarLpfResp.freq_mhz.map((f, i) => [
      Number(f.toFixed(1)),
      Number(Math.max(-70, planarLpfResp.s11_db[i] ?? 0).toFixed(2)),
    ])
    const s21Pts = planarLpfResp.freq_mhz.map((f, i) => [
      Number(f.toFixed(1)),
      Number(Math.max(-70, planarLpfResp.s21_db[i] ?? 0).toFixed(2)),
    ])
    const fMax = planarLpfResp.freq_mhz[planarLpfResp.freq_mhz.length - 1]
    const markLines: Array<Record<string, unknown>> = [
      {
        xAxis: Number(planarLpfResp.cutoff_mhz.toFixed(1)),
        lineStyle: { color: '#34d399', type: 'dashed', width: 1.5 },
        label: {
          color: '#34d399',
          fontSize: 10,
          formatter: () => `fc=${planarLpfResp.cutoff_mhz.toFixed(0)}`,
        },
      },
      ...planarLpfResp.tz_mhz
        .filter((f) => f > planarLpfResp.cutoff_mhz && f <= fMax)
        .slice(0, 3)
        .map((fTz) => ({
          xAxis: Number(fTz.toFixed(1)),
          lineStyle: { color: '#38bdf8', type: 'dotted', width: 1.3 },
          label: {
            color: '#38bdf8',
            fontSize: 9.5,
            position: 'insideEndTop',
            formatter: () => `tz ${fTz.toFixed(0)}`,
          },
        })),
    ]
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: ct.tooltipBg,
        borderColor: ct.tooltipBorder,
        textStyle: { color: ct.tooltipText, fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 4, textStyle: { color: ct.legendText, fontSize: 11 } },
      grid: { left: 46, right: 16, top: 32, bottom: 32 },
      xAxis: {
        type: 'value',
        name: 'MHz',
        nameLocation: 'middle',
        nameGap: 20,
        min: 0,
        max: Math.ceil(fMax),
        axisLabel: { color: ct.axisLabel, fontSize: 10 },
        nameTextStyle: { color: ct.axisName, fontSize: 10 },
        splitLine: { lineStyle: { color: ct.splitLine, type: 'dashed' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -70,
        max: 5,
        axisLabel: { color: ct.axisLabel, fontSize: 10 },
        nameTextStyle: { color: ct.axisName, fontSize: 10 },
        splitLine: { lineStyle: { color: ct.splitLine } },
      },
      series: [
        {
          name: '物理 LPF S11 (dB)',
          type: 'line',
          showSymbol: false,
          data: s11Pts,
          lineStyle: { color: '#38bdf8', width: 1.8, type: 'dashed' },
          itemStyle: { color: '#38bdf8' },
        },
        {
          name: '物理 LPF S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: s21Pts,
          lineStyle: { color: '#34d399', width: 2.2 },
          itemStyle: { color: '#34d399' },
          markLine: { silent: true, symbol: 'none', data: markLines },
        },
      ],
    }
  }, [isLpfNow, planarLpfResp, theme])
  const supportsPlanarBlueprint =
    filterKind !== 'coaxial_cavity' && filterKind !== 'waveguide_iris'
  const blueprintPayload = useMemo(() => {
    if (!supportsPlanarBlueprint || planarViewTab !== '2d_blueprint') return null
    if (!isPlanarLpfKind(filterKind) && !refMatrix) return null
    return buildPlanarOrWaveguideExportPayload({
      cavityConfig,
      spec,
      refMatrix,
      filterKindOverride: filterKind,
      fmt: 'svg',
      planarAsmConverged,
    }).payload
  }, [supportsPlanarBlueprint, planarViewTab, filterKind, refMatrix, cavityConfig, spec, planarAsmConverged])

  return (
        <div
          className="flex-1 min-h-0 flex flex-col gap-2 p-2 overflow-y-auto"
        >
          {supportsPlanarBlueprint && (
            <div className="shrink-0">
              <PlanarSiwStudioCard
                refMatrix={refMatrix}
                onRefresh3D={() => void refresh3DPreview()}
                onLpfResponse={setPlanarLpfResp}
                onSynthTelemetry={setPlanarSynthTel}
                previewBusy={previewBusy}
                loading={loading}
              />
            </div>
          )}
          {filterKind === 'waveguide_iris' && (
            <div
              className="flex flex-wrap items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[11px] shrink-0"
              style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
            >
              <button
                type="button"
                onClick={() => void refresh3DPreview()}
                disabled={loading}
                className="rf-btn sm"
              >
                <Sparkles className="h-3 w-3" style={{ color: 'var(--ac)' }} />
                {previewBusy ? '装配中...' : '刷新波导 3D'}
              </button>
              <button
                type="button"
                onClick={() => {
                  const st = useFilterStore.getState()
                  st.setDimensionFormat('waveguide')
                  st.setActiveTab('dimension')
                }}
                className="rf-btn sm ghost"
              >
                返回波导尺寸表
              </button>
            </div>
          )}
          {/* V6 Compact Tab 3 Action Toolbar (Coaxial only; Planar/SIW owns its controls inside PlanarSiwStudioCard) */}
          {filterKind === 'coaxial_cavity' && (
          <div
            className="flex flex-wrap items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[11px] shrink-0"
            style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
          >
            <button
              type="button"
              onClick={() => void refresh3DPreview()}
              disabled={loading}
              className="rf-btn sm"
            >
              <Sparkles className="h-3 w-3" style={{ color: 'var(--ac)' }} />
              {previewBusy ? '装配中...' : '刷新 3D 装配'}
            </button>

            {filterKind === 'coaxial_cavity' && (
              <button
                type="button"
                onClick={() => void runSpaceMapping()}
                disabled={loading}
                className="rf-btn sm pri"
                title="毫秒级解析代理模型空间映射优化（非全波 HFSS，适合快速校准腔体初值尺寸）"
              >
                <Play className="h-3 w-3 fill-current" />
                {asmBusy ? '快速校准中...' : '解析代理快速校准'}
              </button>
            )}

            {filterKind === 'coaxial_cavity' && (
              <>
                {coTuneSplitOpen && (
                  <button
                    type="button"
                    onClick={() => setHfssDrawerOpen(!hfssDrawerOpen)}
                    className={`rf-btn sm ${hfssDrawerOpen ? 'on' : 'acc'}`}
                    title="展开/收起联调分屏下的 HFSS 伴随抽屉"
                  >
                    HFSS 伴随抽屉
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => useFilterStore.getState().triggerCmePullHfss('active_com', true)}
                  disabled={hfssLaunching}
                  className="rf-btn sm ghost"
                  title="一键从当前 HFSS 窗口拉取已求解的 S2P 并在联调分屏中运行 CME"
                >
                  ④ 拉取结果→CME
                </button>
              </>
            )}

            <div className="flex items-center gap-1.5 ml-auto flex-wrap">
              <>
                <label className="inline-flex items-center gap-1 text-[10.5px] whitespace-nowrap shrink-0" style={{ color: 'var(--t2)' }}>
                  目标RL:
                  <NumericInput
                    min={10}
                    max={35}
                    step={0.5}
                    precision={1}
                    value={targetRl}
                    onChange={setTargetRl}
                    className="w-12 rf-inp"
                  />
                </label>
                <label className="inline-flex items-center gap-1 text-[10.5px] whitespace-nowrap shrink-0" style={{ color: 'var(--t2)' }}>
                  轮数:
                  <NumericInput
                    min={2}
                    max={12}
                    step={1}
                    integer
                    value={maxIters}
                    onChange={setMaxIters}
                    className="w-10 rf-inp"
                  />
                </label>
              </>
              <button
                type="button"
                onClick={() => void exportCad('step')}
                disabled={!refMatrix || loading}
                className="rf-btn sm"
              >
                <Download className="h-3 w-3" style={{ color: 'var(--ok)' }} /> .STEP
              </button>
              <button
                type="button"
                onClick={() => void exportCad('dxf')}
                disabled={!refMatrix || loading}
                className="rf-btn sm"
              >
                <Download className="h-3 w-3" style={{ color: 'var(--ac)' }} /> .DXF
              </button>
              {filterKind === 'coaxial_cavity' && (
                <>
                  <button
                    type="button"
                    onClick={() => void exportMachiningBom('markdown')}
                    disabled={!refMatrix || loading}
                    className="rf-btn sm"
                    title="导出逐腔杆长、立铣刀R角、公制攻牙孔坐标与防破孔净壁厚 CNC 加工交付清单 (Markdown)"
                  >
                    <Download className="h-3 w-3" style={{ color: 'var(--wa)' }} /> 加工BOM
                  </button>
                  <button
                    type="button"
                    onClick={() => void exportMachiningBom('csv')}
                    disabled={!refMatrix || loading}
                    className="rf-btn sm ghost"
                    title="导出 CNC 孔位与特征坐标表 (CSV，可直接导入 Excel/CAM)"
                  >
                    孔位CSV
                  </button>
                </>
              )}
              <Code2 className="h-3 w-3 ml-0.5" style={{ color: 'var(--t3)' }} />
              <button
                type="button"
                onClick={() => void generateSolverScript('pyaedt')}
                className="rf-btn sm ghost"
              >
                pyAEDT
              </button>
              <button
                type="button"
                onClick={() => void generateSolverScript('openems')}
                className="rf-btn sm ghost"
              >
                openEMS
              </button>
              <button
                type="button"
                onClick={() => void generateSolverScript('palace')}
                className="rf-btn sm ghost"
              >
                Palace
              </button>
            </div>
          </div>
          )}

          {/* Concise Configuration Telemetry Line */}
          {filterKind === 'coaxial_cavity' && (
            <div
              className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded px-2.5 py-1 rf-mono text-[10.5px] shrink-0"
              style={{ background: 'var(--s1)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
            >
              <span>
                <span className="font-sans" style={{ color: 'var(--t3)' }}>腔体 </span>
                <span style={{ color: 'var(--t0)' }}>
                  {cavityConfig.crossSection === 'square' ? '方腔' : '圆腔'} {cavityConfig.cavityWidthMm}×{cavityConfig.cavityHeightMm} mm
                </span>{' '}
                (外壁{cavityConfig.wallThicknessMm}/隔墙{cavityConfig.irisThicknessMm} ·{' '}
                {formatDualMaterialLabel(cavityConfig.material, cavityConfig.resonatorMaterial)})
              </span>
              <span>
                <span className="font-sans" style={{ color: 'var(--t3)' }}>玻珠/抽头 </span>
                <span style={{ color: 'var(--ac)' }}>
                  Ø{cavityConfig.feedthroughPinDiameterMm}/Ø{cavityConfig.feedthroughDielDiameterMm}
                </span>{' '}
                ·{' '}
                <span style={{ color: 'var(--t0)' }}>
                  {cavityConfig.tapStyle === 'direct_tap' && cavityConfig.tapConnectionStyle === 'integral_arm'
                    ? cavityConfig.postStyle === 't_shaped_sir'
                      ? '无夹缝一体阶梯抽头台'
                      : 'Z字型一体抽头支架'
                    : TAP_STYLES.find((t) => t.id === cavityConfig.tapStyle)?.title}
                </span>{' '}
                (内h={cavityConfig.tapHeightInMm}/{cavityConfig.tapHeightOutMm} · 外端口={cavityConfig.portHeightInMm}/{cavityConfig.portHeightOutMm} mm)
              </span>
              <span>
                <span className="font-sans" style={{ color: 'var(--t3)' }}>
                  {isOpenChannel ? '节距 ' : '窗宽 '}
                </span>
                [{(isOpenChannel ? effectivePostSpacings : effectiveIrisWidths).join(', ')}] mm
                {!isOpenChannel && effectiveIrisScrewDepths.some((v) => v > 0.05)
                  ? ` · 耦合螺钉[${effectiveIrisScrewDepths.join(', ')}]`
                  : ''}
              </span>
              {(() => {
                const dfm = sceneData?.metadata?.dfm_summary as
                  | {
                      status?: string
                      prohibited_count?: number
                      restricted_count?: number
                      min_edm_gap_mm?: number
                      split_plane?: string
                    }
                  | undefined
                if (!dfm) return null
                const prohib = Number(dfm.prohibited_count ?? 0)
                const restr = Number(dfm.restricted_count ?? 0)
                const minGap = Number(dfm.min_edm_gap_mm ?? 0)
                const badgeColor =
                  prohib > 0 ? 'var(--er-tx)' : restr > 0 ? 'var(--wa-tx)' : 'var(--ok-tx)'
                return (
                  <span>
                    <span className="font-sans" style={{ color: 'var(--t3)' }}>工艺DFM </span>
                    <span style={{ color: badgeColor, fontWeight: 600 }}>
                      {dfm.split_plane ?? 'ZX'}面切分盖板 · EDM净隙 {minGap.toFixed(2)}mm ·{' '}
                      {prohib > 0
                        ? `禁用 ${prohib} 项`
                        : restr > 0
                          ? `0禁用/${restr}限用`
                          : '全部通过'}
                    </span>
                  </span>
                )
              })()}
            </div>
          )}

          {/* Compact Active HFSS Job Strip (only when a job is active and split drawer is closed) */}
          {filterKind === 'coaxial_cavity' && hfssJob && !(coTuneSplitOpen && hfssDrawerOpen) && (
            <div
              className={`rf-banner rf-mono text-[10.5px] ${
                hfssJob.stage === 'failed'
                  ? 'bad'
                  : hfssJob.stage === 'ready' || hfssJob.stage === 'completed'
                    ? 'ok'
                    : 'info'
              }`}
            >
              <span className="flex-1 min-w-0 truncate">
                [HFSS {hfssJob.aedt_version ?? ''}] <b>{hfssJob.stage}</b> — {hfssJob.message}
              </span>
              {(hfssJob.stage === 'ready' || hfssJob.stage === 'completed' || hfssJob.s2p_ready) && (
                <button
                  type="button"
                  onClick={() =>
                    useFilterStore
                      .getState()
                      .triggerCmePullHfss(hfssJob.s2p_ready ? 'latest_job' : 'active_com', true)
                  }
                  className="rf-btn sm acc"
                >
                  ⚡ 同步 S2P 到 CME
                </button>
              )}
              <button
                type="button"
                onClick={() => (coTuneSplitOpen ? setHfssDrawerOpen(true) : setActiveStage('hfss'))}
                className="rf-btn sm ghost"
              >
                详情
              </button>
              <button
                type="button"
                onClick={() => setHfssJob(null)}
                className="rf-btn sm icon ghost"
                title="关闭状态条"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          )}

          {/* V6 Unified Tab 3: Full 3D Assembly + 2D Blueprint/Schedule + Response Chart / Goal Drawer */}
          <div
            ref={step5RowRef}
                className={
                  isCoax
                    ? 'rf-step5-row shrink-0 flex flex-col lg:flex-row gap-2.5 lg:gap-0 min-h-0'
                    : 'flex-1 min-h-[340px] flex flex-col lg:flex-row gap-2 lg:gap-0 overflow-hidden'
                }
                style={isCoax ? ({ '--stage-h': `${step5StageH}px` } as React.CSSProperties) : undefined}
              >
                <div
                  className={`rf-split-lg ${isCoax ? 'h-[300px] lg:h-full' : 'min-h-[220px] lg:h-full'} overflow-hidden rounded-lg border border-[var(--ln)] bg-[var(--s0)] flex flex-col`}
                  style={{ '--pane-w': `${step5LeftPct}%` } as React.CSSProperties}
                >
                  {supportsPlanarBlueprint && (
                    <div
                      className="flex items-center justify-between gap-2 px-2 py-1 border-b shrink-0"
                      style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
                    >
                      <div className="rf-seg">
                        <button
                          type="button"
                          onClick={() => setPlanarViewTab('3d')}
                          className={planarViewTab === '3d' ? 'on' : ''}
                        >
                          <Box className="w-3 h-3 inline mr-1" />
                          3D 实体
                        </button>
                        <button
                          type="button"
                          onClick={() => setPlanarViewTab('2d_blueprint')}
                          className={planarViewTab === '2d_blueprint' ? 'on' : ''}
                        >
                          <FileCode2 className="w-3 h-3 inline mr-1" />
                          2D 工程图
                        </button>
                        <button
                          type="button"
                          onClick={() => setPlanarViewTab('schedule')}
                          className={planarViewTab === 'schedule' ? 'on' : ''}
                          title="查看逐单元物理尺寸与等效 LC / 耦合明细表"
                        >
                          <Table2 className="w-3 h-3 inline mr-1" />
                          尺寸表{scheduleRowCount > 0 ? ` (${scheduleRowCount})` : ''}
                        </button>
                      </div>
                    </div>
                  )}
                  <div className="flex-1 min-h-0">
                    {supportsPlanarBlueprint && planarViewTab === '2d_blueprint' ? (
                      <Planar2DBlueprintViewer
                        payload={blueprintPayload}
                        filenameBase={`${filterKind}_N${spec.order}`}
                        className="h-full w-full"
                        compact
                      />
                    ) : supportsPlanarBlueprint && planarViewTab === 'schedule' ? (
                      <PlanarElementScheduleTable
                        synthData={activePlanarSynthTel}
                        className="h-full w-full"
                      />
                    ) : (
                      <LazyFilter3DViewer
                        sceneData={sceneData}
                        className="h-full w-full"
                        hoveredResonatorIdx={hoveredResonatorIdx}
                        hoveredCouplingPair={hoveredCouplingPair}
                        hoveredPortIdx={hoveredPortIdx}
                        focusTarget={linked3DFocusTarget}
                        focusRequestSeq={linked3DFocusSeq}
                        liveScrewDepthsMm={isCoax ? (liveTuneState?.screwDepths ?? null) : null}
                        liveIrisScrewDepthsMm={isCoax ? liveIrisScrewDepthsMap : null}
                        onHoverResonator={setHoveredResonatorIdx}
                        onHoverCouplingPair={setHoveredCouplingPair}
                        onHoverPort={setHoveredPortIdx}
                        onClearFocusTarget={clearLinked3DFocus}
                        onPickTarget={(target) => {
                          if (!target) return
                          if (isCoax) {
                            if (target.kind === 'resonator') {
                              setHoveredResonatorIdx(target.index)
                              setRackTab('freq')
                            } else if (target.kind === 'coupling') {
                              setRackTab('iris')
                            } else if (target.kind === 'port') {
                              setRackTab('geom')
                            }
                            return
                          }
                          if (target.kind === 'resonator') {
                            setHoveredResonatorIdx(target.index)
                          }
                          if (supportsPlanarBlueprint) {
                            setPlanarViewTab('schedule')
                          }
                          const targetLabel =
                            target.kind === 'resonator'
                              ? `谐振器 R${target.index}`
                              : target.kind === 'coupling'
                                ? `耦合 ${target.pair[0]}-${target.pair[1]}`
                                : `端口 P${target.index}`
                          notify('info', `已选中 3D 部件：${targetLabel}`)
                        }}
                      />
                    )}
                  </div>
                </div>

                <SplitResizer
                  direction="horizontal"
                  onResize={(dx) => {
                    const w = step5RowRef.current?.clientWidth || 1000
                    const dPct = (dx / w) * 100
                    setStep5LeftPct((p) => Number(Math.max(24, Math.min(76, p + dPct)).toFixed(2)))
                  }}
                  onReset={() => setStep5LeftPct(50)}
                  className="hidden lg:flex mx-1"
                  title="左右拖拽调整 3D 视口 与 频响曲线 宽度比例 · 双击重置为 50/50"
                />

                <div
                  className={`relative flex-1 min-w-0 flex ${
                    isCoax ? 'h-[300px] lg:h-full' : 'min-h-[220px] lg:h-full'
                  } flex-col rounded-lg border border-[var(--ln)] bg-[var(--s0)] p-2.5 overflow-hidden`}
                >
                  {smData && smData.filter_kind === filterKind && (isCoax || showSmView) ? (
                    <>
                      <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                        <div className="flex flex-wrap items-center gap-3">
                          <span
                            className={`flex items-center gap-1 font-semibold ${
                              smData.converged ? 'text-[var(--ok-tx)]' : 'text-[var(--wa-tx)]'
                            }`}
                          >
                            {smData.converged ? (
                              <CheckCircle2 className="h-3.5 w-3.5" />
                            ) : (
                              <AlertTriangle className="h-3.5 w-3.5" />
                            )}
                            {smData.converged ? '已收敛' : '未完全收敛'} ({smData.iterations_used} 轮)
                          </span>
                          <span className="text-[var(--t2)]">
                            初值误差: f0 {smData.initial_f0_error_pct.toFixed(2)}% / BW {smData.initial_bw_error_pct.toFixed(1)}%
                          </span>
                          <span className="text-[var(--ac-tx)] font-semibold">
                            RL: {smData.initial_rl_db.toFixed(1)} → {smData.final_rl_db.toFixed(2)} dB
                          </span>
                        </div>
                        {!isCoax && (
                          <button
                            type="button"
                            onClick={() => setShowSmView(false)}
                            className="rf-btn sm ghost font-sans"
                            title="返回整机频响 / 单单元本征模与目标抑制抽屉"
                          >
                            返回整机 / 目标抑制
                          </button>
                        )}
                      </div>
                      <div className="min-h-0 flex-1">
                        <EChartBox key={`desk-sm-${filterKind}`} option={smChartOption} className="h-full w-full" />
                      </div>
                    </>
                  ) : !isCoax ? (
                    <>
                      <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5 text-[11px] shrink-0">
                        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                          {isPlanarBpfOrSiw ? (
                            <div className="rf-seg">
                              <button
                                type="button"
                                onClick={() => setPlanarChartTab('system')}
                                className={planarChartTab === 'system' ? 'on' : ''}
                              >
                                {goalOptOverlay && goalOptOverlay.filter_kind === filterKind
                                  ? '优化对比'
                                  : '整机频响'}
                              </button>
                              <button
                                type="button"
                                onClick={() => setPlanarChartTab('unit_sim')}
                                className={planarChartTab === 'unit_sim' ? 'on' : ''}
                                title="单谐振单元 Quasi-TEM / SIW 本征模谐振与寄生模分析"
                              >
                                <Activity className="w-3 h-3 inline mr-1" />
                                单单元本征模
                              </button>
                            </div>
                          ) : (
                            <span className="font-semibold text-[var(--t0)] truncate">
                              {filterKind === 'waveguide_iris'
                                ? '矩形波导感性膜片 · 理想目标 S11 / S21'
                                : goalOptOverlay && goalOptOverlay.filter_kind === filterKind
                                  ? `低通目标优化对比 (fc=${planarLpfResp ? planarLpfResp.cutoff_mhz.toFixed(0) : spec.center_freq_mhz.toFixed(0)} MHz)`
                                  : `微带低通 · 物理 ABCD 频响${planarLpfResp ? ` (fc=${planarLpfResp.cutoff_mhz.toFixed(0)} MHz)` : ''}`}
                            </span>
                          )}
                          {goalOptOverlay && goalOptOverlay.filter_kind === filterKind && planarChartTab === 'system' && (
                            <>
                              <span
                                className="rf-mono text-[10px] px-1.5 py-0.5 rounded"
                                style={{
                                  background: goalOptOverlay.all_goals_met ? 'var(--ok-s)' : 'var(--wa-s)',
                                  color: goalOptOverlay.all_goals_met ? 'var(--ok-tx)' : 'var(--wa-tx)',
                                }}
                              >
                                {goalOptOverlay.all_goals_met ? '✓ 全部达标' : '⚠ 部分未达标'} · RL {goalOptOverlay.after_inband_rl_db.toFixed(1)}dB
                              </span>
                              <button
                                type="button"
                                onClick={() => setGoalOptOverlay(null)}
                                className="rf-btn sm ghost icon"
                                title="退出优化前后曲线叠加对比"
                              >
                                <X className="h-3 w-3" />
                              </button>
                            </>
                          )}
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          {smData && smData.filter_kind === filterKind && (
                            <button
                              type="button"
                              onClick={() => setShowSmView(true)}
                              className="rf-btn sm ghost"
                              title="切换查看刚才完成的代理 ASM 收敛曲线"
                            >
                              ASM 曲线
                            </button>
                          )}
                          {filterKind === 'microstrip_hairpin' && (
                            <button
                              type="button"
                              onClick={() => void runSpaceMapping()}
                              disabled={loading || !refMatrix}
                              className="rf-btn sm ghost"
                              title="使用内置发夹代理模型执行快速 ASM 预优化（无机械螺钉）"
                            >
                              <Play className="h-3 w-3" />
                              {asmBusy ? '预优化中…' : '代理 ASM'}
                            </button>
                          )}
                          {supportsPlanarBlueprint && (
                            <button
                              type="button"
                              onClick={() => setGoalDrawerOpen((v) => !v)}
                              className={`rf-btn sm ${
                                goalDrawerOpen ||
                                (goalOptOverlay && goalOptOverlay.filter_kind === filterKind) ||
                                (isLpfNow && cavityConfig.planarRejectionGoals?.length)
                                  ? 'acc'
                                  : ''
                              }`}
                              title="展开/收起阻带目标抑制优化抽屉（不挤压主视图）"
                            >
                              <Target className="h-3 w-3" />
                              目标抑制
                              {(isLpfNow ? cavityConfig.planarRejectionGoals?.length : goalOptOverlay?.goal_evals?.length)
                                ? ` (${isLpfNow ? cavityConfig.planarRejectionGoals.length : goalOptOverlay?.goal_evals.length})`
                                : ''}
                            </button>
                          )}
                        </div>
                      </div>
                      {isPlanarBpfOrSiw && planarChartTab === 'unit_sim' && unitSim && (
                        <div className="mb-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 rf-mono text-[10.5px] text-[var(--t2)] shrink-0">
                          <span className="text-[var(--ac-tx)] font-semibold">
                            f_res {unitSim.f_res_mhz.toFixed(2)} MHz
                          </span>
                          <span>Qu {Math.round(unitSim.unloaded_q)}</span>
                          <span>
                            杂散 f₂ {unitSim.f_spurious_mhz.toFixed(0)} MHz ({unitSim.spurious_ratio.toFixed(2)}×)
                          </span>
                          <span>BW₃dB {unitSim.bw_3db_mhz.toFixed(1)} MHz</span>
                          {unitSim.tuning_sensitivity_mhz_per_mm != null && (
                            <span>灵敏度 {unitSim.tuning_sensitivity_mhz_per_mm.toFixed(1)} MHz/mm</span>
                          )}
                        </div>
                      )}
                      <div className="min-h-0 flex-1">
                        {isPlanarBpfOrSiw && planarChartTab === 'unit_sim' ? (
                          unitSimErr ? (
                            <div className="flex h-full items-center justify-center text-xs text-[var(--er-tx)]">
                              {unitSimErr}
                            </div>
                          ) : unitSimChartOption ? (
                            <EChartBox
                              key={`desk-unit-${filterKind}`}
                              option={unitSimChartOption}
                              className="h-full w-full"
                            />
                          ) : (
                            <div className="flex h-full items-center justify-center text-xs rf-mono text-[var(--t3)]">
                              {unitSimBusy ? '正在计算单谐振单元本征模响应…' : '等待单单元本征模数据'}
                            </div>
                          )
                        ) : goalOptChartOption ? (
                          <EChartBox
                            key={`desk-goalopt-${filterKind}-${goalOptOverlay?.mode ?? ''}`}
                            option={goalOptChartOption}
                            className="h-full w-full"
                          />
                        ) : (isLpfNow ? lpfTargetChartOption : fullFilterTargetChartOption) ? (
                          <EChartBox
                            key={`desk-sys-${isLpfNow ? 'lpf' : 'bpf'}-${filterKind}`}
                            option={(isLpfNow ? lpfTargetChartOption : fullFilterTargetChartOption)!}
                            className="h-full w-full"
                          />
                        ) : (
                          <div className="flex h-full flex-col items-center justify-center gap-2 text-center text-[var(--t2)] px-6">
                            <div className="text-sm font-semibold text-[var(--t0)]">
                              {filterKind === 'waveguide_iris'
                                ? '波导膜片参数化 3D 工作台'
                                : '平面 / SIW 无螺钉参数化 3D 工作台'}
                            </div>
                            <div className="text-xs leading-relaxed max-w-sm">
                              {filterKind === 'waveguide_iris'
                                ? '矩形/圆波导通过膜片窗宽与腔长调节谐振与耦合；点击上方「返回波导尺寸表」调整波导口径或送入阶段 ③ 执行全波优化。'
                                : '微带与 SIW 滤波器通过走线长度、耦合缝隙、抽头位置或膜片窗宽调谐，无需机械调谐螺钉。请在上方调整基材与 0.08 mm 极限线距，或点击右上角「目标抑制」精准调谐阻带零点。'}
                            </div>
                          </div>
                        )}
                      </div>
                      {supportsPlanarBlueprint && (
                        <PlanarGoalOptDrawer
                          open={goalDrawerOpen}
                          onClose={() => setGoalDrawerOpen(false)}
                          refMatrix={refMatrix}
                          optResult={goalOptOverlay}
                          onOptResult={setGoalOptOverlay}
                        />
                      )}
                    </>
                  ) : (
                    <div className="flex h-full flex-col items-center justify-center gap-3 text-center text-[var(--t2)] px-6">
                      <div className="text-sm font-semibold text-[var(--t0)]">ASM 代理快速校准与异质螺钉联调</div>
                      <div className="text-xs text-[var(--t2)] leading-relaxed max-w-sm">
                        点击上方「解析代理快速校准」启动 Broyden Space Mapping 自动迭代，或直接在下方螺钉架实时拖动微调并与 ③ HFSS / ④ CME 闭环联调。
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {filterKind === 'coaxial_cavity' && (
                <SplitResizer
                  direction="vertical"
                  onResize={adjustStep5StageH}
                  onReset={resetStep5StageH}
                  className="hidden lg:flex -my-1"
                  title="上下拖拽调整 3D/收敛图 与 下方联合调谐架 高度 · 双击重置默认"
                />
              )}

          {/* V5 Tuning Iteration Timeline Strip (pinned #0 baseline + Best RL + recent 5 rounds with expand toggle) */}
          {filterKind === 'coaxial_cavity' && liveTuneState && liveTuneState.screwDepths.length > 0 && (
            <div className="rounded-lg border border-[var(--ln)] bg-[var(--s0)] px-2.5 py-1.5 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
              <span className="inline-flex items-center gap-1 text-[var(--t2)] font-sans font-medium mr-1">
                <History className="h-3 w-3" style={{ color: 'var(--ac)' }} />
                调谐迭代轴:
              </span>
              {tuningTimeline.length === 0 ? (
                <span className="text-[var(--t3)] font-sans">
                  每次 ASM / CME 回写 / HFSS 同步将自动记录完整快照（永久钉住 #0 基准与 🏆 Best RL）
                </span>
              ) : (
                (() => {
                  const firstId = tuningTimeline[0]?.id ?? null
                  let bestRlId: string | null = null
                  let bestRlVal = -Infinity
                  for (const it of tuningTimeline) {
                    if (it.rlDb != null && Number.isFinite(it.rlDb) && it.rlDb > bestRlVal) {
                      bestRlVal = it.rlDb
                      bestRlId = it.id
                    }
                  }
                  const recentIds = new Set(tuningTimeline.slice(-5).map((t) => t.id))
                  const visibleItems = timelineExpanded
                    ? tuningTimeline
                    : tuningTimeline.filter(
                        (it) =>
                          it.id === firstId ||
                          it.id === bestRlId ||
                          it.id === activeTimelineId ||
                          it.source === 'manual' ||
                          Boolean(it.pinned) ||
                          recentIds.has(it.id),
                      )
                  const hiddenCount = tuningTimeline.length - visibleItems.length
                  return (
                    <>
                      {visibleItems.map((item) => {
                        const isActive = item.id === activeTimelineId
                        const isBaseline = item.id === firstId
                        const isBestRl = item.id === bestRlId && bestRlVal > -Infinity
                        return (
                          <button
                            key={item.id}
                            type="button"
                            onClick={() => {
                              pendingRollbackRefreshRef.current = true
                              restoreTuningRound(item.id)
                            }}
                            title={`点击回退完整几何至 #${item.round} (${item.label}) · 螺钉 [${item.screwDepths.map((v) => v.toFixed(2)).join(', ')}] mm`}
                            className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 border transition cursor-pointer ${
                              isActive
                                ? 'border-cyan-500/60 bg-cyan-500/15 text-[var(--ac-tx)]'
                                : isBestRl
                                  ? 'border-emerald-500/50 bg-emerald-500/10 text-[var(--ok-tx)] hover:border-emerald-400'
                                  : 'border-[var(--ln)] bg-[var(--s2)] text-[var(--t1)] hover:border-amber-500/50 hover:text-[var(--wa-tx)]'
                            }`}
                          >
                            <span className="font-semibold">
                              #{item.round}
                              {isBaseline ? ' 基准' : ''}
                            </span>
                            {isBestRl && (
                              <span className="inline-flex items-center gap-0.5 text-[var(--wa-tx)] font-semibold">
                                <Trophy className="h-2.5 w-2.5" /> Best RL
                              </span>
                            )}
                            <span className="font-sans">{item.label}</span>
                            {item.rlDb != null && (
                              <span className={item.converged ? 'text-[var(--ok-tx)]' : 'text-[var(--wa-tx)]'}>
                                {item.rlDb.toFixed(1)}dB
                              </span>
                            )}
                          </button>
                        )
                      })}
                      {(hiddenCount > 0 || timelineExpanded) && tuningTimeline.length > 6 && (
                        <button
                          type="button"
                          onClick={() => setTimelineExpanded((v) => !v)}
                          className="rf-btn sm text-[10px]"
                        >
                          {timelineExpanded ? '收起历史' : `展开全部 ${tuningTimeline.length} 轮`}
                        </button>
                      )}
                    </>
                  )
                })()
              )}
              <button
                type="button"
                onClick={() => {
                  recordTuningRound({
                    label: '手动快照',
                    source: 'manual',
                    screwDepths: [...liveTuneState.screwDepths],
                    rodLengths: [...liveTuneState.rodLengths],
                    irisWidths: [...liveTuneState.irisWidths],
                    irisScrewDepths: [...liveTuneState.irisScrewDepths],
                    irisThicknesses: [...liveTuneState.irisThicknesses],
                    tapHeights: [liveTuneState.tapHeights[0], liveTuneState.tapHeights[1]],
                    crossPens: { ...liveTuneState.crossPens },
                    pinned: true,
                  })
                  notify('success', '已钉住当前完整几何快照到调谐迭代轴')
                }}
                className="ml-auto rf-btn sm text-[10px]"
                title="保存当前完整几何状态为永久受保护节点以便随时回退"
              >
                <Plus className="h-3 w-3" style={{ color: 'var(--ac)' }} /> 保存轮次
              </button>
            </div>
          )}

          {/* Interactive In-Model Tuning Screw & Key Dimension Rack (V5.1 3-Tab Grouped Rack) */}
          {filterKind === 'coaxial_cavity' && liveTuneState && liveTuneState.screwDepths.length > 0 && (
            <LiveTuningRack
              liveTuneState={liveTuneState}
              cavityConfig={cavityConfig}
              rackTab={rackTab}
              onRackTabChange={setRackTab}
              hasLiveTuneOverrides={hasLiveTuneOverrides}
              cmeAppliedIndices={cmeAppliedIndices}
              cmeRecommendedDepths={cmeRecommendedDepths}
              hoveredResonatorIdx={hoveredResonatorIdx}
              onHoverResonator={setHoveredResonatorIdx}
              symTuneLock={symTuneLock}
              isMatrixSymmetric={isMatrixSymmetric}
              isBoxGridLayout={isBoxGridLayout}
              isCulDeSacLayout={isCulDeSacLayout}
              onSymTuneLockChange={setSymTuneLock}
              pairedScrewView={pairedScrewView}
              onPairedScrewViewChange={setPairedScrewView}
              coTuneSplitOpen={coTuneSplitOpen}
              hfssLaunching={hfssLaunching}
              hasRefMatrix={Boolean(refMatrix)}
              postStyle={cavityConfig.postStyle}
              crossCouplingStyle={cavityConfig.crossCouplingStyle}
              crossPairs={matrixTargets.crossPairs}
              tuningScrewDiameterMm={cavityConfig.tuningScrewDiameterMm}
              tuningScrewDiametersByCavity={cavityConfig.tuningScrewDiametersByCavity}
              irisScrewDiameterMm={cavityConfig.irisScrewDiameterMm}
              irisScrewDiametersByPair={cavityConfig.irisScrewDiametersByPair}
              onNudgeAllScrews={nudgeAllScrews}
              onResetLiveTune={resetLiveTune}
              onSyncHfssVariables={(runSolve) => void syncHfssVariables(runSolve)}
              onUpdateScrewDepth={updateScrewDepth}
              onUpdateCavityScrewDiameter={updateCavityScrewDiameter}
              onApplyPresetIrisScrews={applyPresetIrisScrewsLive}
              onUpdateIrisScrewDepth={updateIrisScrewDepthLive}
              onUpdateIrisScrewDiameter={updateIrisScrewDiameter}
              onUpdateRodLength={updateRodLengthLive}
              onUpdateIrisWidth={updateIrisWidthLive}
              onUpdateTapHeight={updateTapHeightLive}
              onUpdateCrossPen={updateCrossPenLive}
            />
          )}

          {/* Iteration history table */}
          {smData && smData.filter_kind === filterKind && (
            <div className="rounded border border-[var(--ln)] bg-[var(--s0)] p-2">
              <div className="mb-1 font-medium text-[var(--t1)]">Space Mapping 迭代收敛记录</div>
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="border-b border-[var(--ln)] text-[var(--t2)]">
                  <tr>
                    <th className="py-1">轮次</th>
                    <th className="py-1">通带回波 RL (dB)</th>
                    <th className="py-1">CME 残差 ||Δx_c||</th>
                    <th className="py-1">实测 f0 (MHz)</th>
                    <th className="py-1">谐振柱/微带长 (mm)</th>
                    <th className="py-1">窗宽/间距 (mm)</th>
                  </tr>
                </thead>
                <tbody>
                  {smData.history.map((h) => (
                    <tr key={h.iteration} className="border-b border-[var(--ln)]">
                      <td className="py-1 text-[var(--ac-tx)]">Iter {h.iteration}</td>
                      <td className={`py-1 font-semibold ${h.passband_rl_db >= smData.target_rl_db ? 'text-[var(--ok-tx)]' : 'text-[var(--wa-tx)]'}`}>
                        {h.passband_rl_db.toFixed(2)} dB
                      </td>
                      <td className="py-1 text-[var(--t1)]">{h.parameter_error_norm.toFixed(4)}</td>
                      <td className="py-1 text-[var(--t1)]">{h.measured_f0_mhz.toFixed(2)}</td>
                      <td className="py-1 text-[var(--t2)]">
                        [{h.design.resonator_lengths_mm.map((v) => v.toFixed(2)).join(', ')}]
                      </td>
                      <td className="py-1 text-[var(--t2)]">
                        [{h.design.coupling_dims_mm.map((v) => v.toFixed(2)).join(', ')}]
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* Script preview portal modal (immediately visible on screen without scrolling off bottom) */}
          {scriptText &&
            createPortal(
              <div
                className="fixed inset-0 z-50 flex items-center justify-center p-4"
                style={{ background: 'var(--s-backdrop, rgba(15, 23, 42, 0.72))', backdropFilter: 'blur(4px)' }}
                onClick={() => setScriptText(null)}
              >
                <div
                  ref={scriptModalRef}
                  role="dialog"
                  aria-modal="true"
                  aria-label={scriptTitle || '求解器脚本预览'}
                  className="rf-glass-pop relative w-full max-w-3xl max-h-[80vh] flex flex-col rounded-lg border shadow-2xl overflow-hidden"
                  style={{ background: 'var(--s1)', borderColor: 'var(--ln2)' }}
                  onClick={(e) => e.stopPropagation()}
                >
                  <div
                    className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b text-xs"
                    style={{ background: 'var(--s2)', borderColor: 'var(--ln)', color: 'var(--t0)' }}
                  >
                    <span className="font-semibold">{scriptTitle}</span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={downloadScriptFile}
                        className="rf-btn sm ok"
                      >
                        <Download className="h-3 w-3" /> 下载 {scriptFilename}
                      </button>
                      <button
                        type="button"
                        onClick={() => void copyScriptText()}
                        className="rf-btn sm"
                      >
                        <Copy className="h-3 w-3" /> {scriptCopied ? '已复制' : '复制'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setScriptText(null)}
                        className="rf-btn sm ghost icon"
                        title="关闭脚本预览"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <pre
                    className="flex-1 min-h-0 overflow-auto p-3 font-mono text-[11px] leading-relaxed"
                    style={{ background: 'var(--s0)', color: 'var(--ok-tx)' }}
                  >
                    {scriptText}
                  </pre>
                </div>
              </div>,
              document.body,
            )}
        </div>
  )
}
