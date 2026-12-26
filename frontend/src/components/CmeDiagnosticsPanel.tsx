import { useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import type { EChartsOption } from 'echarts'
import {
  AlertTriangle,
  ArrowDownToLine,
  CheckCircle2,
  ChevronDown,
  Columns2,
  FlaskConical,
  History,
  Loader2,
  PanelRightClose,
  PanelRightOpen,
  Play,
  RefreshCw,
  Sparkles,
  Upload,
  X,
  Zap,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope, postJsonEnvelope } from '../lib/apiClient'
import {
  clampCmeScrewDepth,
  computeCavityClearances,
  computeMaxSafeScrewDepth,
  computeSingleCavityClearance,
  isMirrorSymmetricMatrix,
} from '../lib/cavityTelemetry'
import { serializeTopDielectricPayload } from '../lib/payloads/coaxDielectric'
import { isPlanarLpfKind } from '../lib/payloads/planarAndWaveguidePayload'
import { computeMatrixSignature } from '../lib/requestEpoch'
import { useFilterStore } from '../store/useFilterStore'
import type { CmeResponseData } from '../types/filter'
import { EChartBox } from './EChartBox'
import { NumericInput } from './NumericInput'
import {
  buildCmeCouplingBarOption,
  buildCmeDetuningBarOption,
  buildCmeOverlayOption,
} from './cme/cmeCharts'
import { CavityDetuningMiniMap } from './cme/CavityDetuningMiniMap'
import { CmeRlGaugeSvg } from './cme/CmeRlGaugeSvg'
import { MultiTraceAndGatingCard } from './cme/MultiTraceAndGatingCard'
import { PlanarTrimRevisionCard } from './cme/PlanarTrimRevisionCard'
import { ScrewWriteBackModal } from './cme/ScrewWriteBackModal'
import { SplitResizer, useContainerWidth, useResizablePane } from './ui/SplitResizer'

const ISO_METRIC_PITCH_TABLE: [number, string, number][] = [
  [1.2, 'M1.2', 0.25],
  [1.4, 'M1.4', 0.3],
  [1.6, 'M1.6', 0.35],
  [2.0, 'M2', 0.4],
  [2.5, 'M2.5', 0.45],
  [3.0, 'M3', 0.5],
  [4.0, 'M4', 0.7],
  [5.0, 'M5', 0.8],
  [6.0, 'M6', 1.0],
]

function resolveIsoPitchMm(diamMm: number): { label: string; pitchMm: number } {
  const d = Number.isFinite(diamMm) && diamMm > 0 ? diamMm : 3.0
  let best = ISO_METRIC_PITCH_TABLE[5]
  let bestDist = Infinity
  for (const row of ISO_METRIC_PITCH_TABLE) {
    const dist = Math.abs(row[0] - d)
    if (dist < bestDist) {
      bestDist = dist
      best = row
    }
  }
  if (bestDist <= 0.12) {
    return { label: `${best[1]}×${best[2].toFixed(2)}`, pitchMm: best[2] }
  }
  const pitchMm = Number(Math.max(0.2, Math.min(1.25, 0.155 * d + 0.06)).toFixed(2))
  const dStr = Number(d.toFixed(2)).toString()
  return { label: `M${dStr}×${pitchMm.toFixed(2)}`, pitchMm }
}

type CmeFilterFamily =
  | 'coaxial_cavity'
  | 'waveguide_iris'
  | 'siw_cavity'
  | 'planar_bpf'
  | 'planar_lpf'

function resolveCmeFilterFamily(filterKind: string, filterType: string): CmeFilterFamily {
  if (filterKind === 'coaxial_cavity') return 'coaxial_cavity'
  if (filterKind === 'waveguide_iris') return 'waveguide_iris'
  if (filterKind === 'siw_cavity') return 'siw_cavity'
  if (isPlanarLpfKind(filterKind) || filterType === 'lowpass') return 'planar_lpf'
  return 'planar_bpf'
}

function matricesNearlyEqual(
  a: number[][] | null | undefined,
  b: number[][] | null | undefined,
  tol = 1e-4,
): boolean {
  if (!a || !b || a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    const ra = a[i]
    const rb = b[i]
    if (!ra || !rb || ra.length !== rb.length) return false
    for (let j = 0; j < ra.length; j++) {
      if (Math.abs((ra[j] ?? 0) - (rb[j] ?? 0)) > tol) return false
    }
  }
  return true
}

interface RecomputeCmeOptions {
  preserveCurrentScrew?: boolean
  targetMatrixOverride?: number[][] | null
}

function recomputeCmeDeltasForLatestGeometry(
  raw: CmeResponseData,
  state: ReturnType<typeof useFilterStore.getState>,
  opts?: RecomputeCmeOptions,
): CmeResponseData {
  const cfg = state.cavityConfig
  const nRes = raw.resonator_detunings.length
  if (nRes === 0) return raw

  const targetMat =
    opts?.targetMatrixOverride &&
    opts.targetMatrixOverride.length === nRes + 2 &&
    raw.delta_matrix !== null
      ? opts.targetMatrixOverride
      : null
  const extMat = raw.extracted_matrix?.matrix ?? null
  const bwMhz = Math.max(1e-6, state.spec.bandwidth_mhz)
  const isCoax = cfg.filterKind === 'coaxial_cavity'
  const order = Math.max(state.spec.order, nRes)
  const clr = isCoax
    ? computeCavityClearances(cfg, state.emSmData, state.emLiveTuneOverrides, order)
    : null

  const updatedDetunings = raw.resonator_detunings.map((d) => {
    let nextIdealMii = d.ideal_mii
    let nextDeltaMii = d.delta_mii
    let nextDeltaFreqMhz = d.delta_freq_mhz
    if (targetMat && targetMat[d.index]) {
      const mIdeal = targetMat[d.index][d.index]
      if (typeof mIdeal === 'number' && Number.isFinite(mIdeal)) {
        nextIdealMii = mIdeal
        nextDeltaMii = d.extracted_mii - nextIdealMii
        nextDeltaFreqMhz = Number((-0.5 * bwMhz * nextDeltaMii).toFixed(3))
      }
    }

    if (!isCoax || !clr || d.recommended_screw_depth_mm == null) {
      return {
        ...d,
        ideal_mii: nextIdealMii,
        delta_mii: nextDeltaMii,
        delta_freq_mhz: nextDeltaFreqMhz,
      }
    }

    const idx = Math.max(0, d.index - 1)
    const latestCur =
      opts?.preserveCurrentScrew && d.current_screw_depth_mm != null
        ? d.current_screw_depth_mm
        : (clr.screws[idx] ?? cfg.tuningScrewDepthMm)
    const rodLen = clr.rods[idx] ?? cfg.rodLengthMm
    const screwD = cfg.tuningScrewDiametersByCavity?.[d.index] ?? cfg.tuningScrewDiameterMm
    const maxDepth = computeMaxSafeScrewDepth(cfg, clr.cavH, rodLen, screwD)
    const isMmW = cfg.cavityWidthMm < 5.0 || cfg.cavityHeightMm < 5.0
    const minDepth = Math.min(maxDepth, isMmW ? 0.05 : 0.2)
    const sens = Math.abs(d.screw_sensitivity_mhz_per_mm ?? 0)
    const dfShift = nextDeltaFreqMhz - d.delta_freq_mhz
    const desiredTarget =
      Math.abs(dfShift) > 1e-4 && sens > 1e-6
        ? d.recommended_screw_depth_mm + dfShift / sens
        : d.recommended_screw_depth_mm
    const clampedTarget = clampCmeScrewDepth(cfg, maxDepth, desiredTarget)
    const nextDelta = Number((clampedTarget - latestCur).toFixed(3))
    const limitHit: 'max_depth' | 'min_depth' | null =
      desiredTarget > maxDepth + 1e-4
        ? 'max_depth'
        : desiredTarget < -1e-4
          ? 'min_depth'
          : d.screw_limit_hit === 'max_depth' && clampedTarget >= maxDepth - 1e-4
            ? 'max_depth'
            : d.screw_limit_hit === 'min_depth' && clampedTarget <= minDepth + 1e-4
              ? 'min_depth'
              : null
    const remFreq =
      limitHit && sens > 1e-6
        ? desiredTarget > maxDepth + 1e-4 || desiredTarget < minDepth - 1e-4
          ? Number((Math.abs(desiredTarget - clampedTarget) * sens).toFixed(2))
          : (d.remaining_freq_mhz ?? 0)
        : 0
    return {
      ...d,
      ideal_mii: nextIdealMii,
      delta_mii: nextDeltaMii,
      delta_freq_mhz: nextDeltaFreqMhz,
      current_screw_depth_mm: Number(latestCur.toFixed(3)),
      recommended_screw_depth_mm: clampedTarget,
      recommended_screw_delta_mm: nextDelta,
      screw_limit_hit: limitHit,
      remaining_freq_mhz: remFreq,
    }
  })

  let updatedDeltaMatrix = raw.delta_matrix
  let updatedCouplingErrors = raw.coupling_errors
  if (targetMat && extMat && extMat.length === targetMat.length) {
    updatedDeltaMatrix = extMat.map((row, r) =>
      row.map((val, c) => val - (targetMat[r]?.[c] ?? 0)),
    )
    updatedCouplingErrors = raw.coupling_errors.map((ce) => {
      const idealVal = targetMat[ce.row]?.[ce.col]
      if (typeof idealVal !== 'number' || !Number.isFinite(idealVal)) return ce
      const deltaVal = ce.extracted_value - idealVal
      const errPct = Math.abs(idealVal) > 1e-6 ? (100 * deltaVal) / Math.abs(idealVal) : null
      return {
        ...ce,
        ideal_value: idealVal,
        delta_value: deltaVal,
        error_pct: errPct,
      }
    })
  }

  return {
    ...raw,
    delta_matrix: updatedDeltaMatrix,
    resonator_detunings: updatedDetunings,
    coupling_errors: updatedCouplingErrors,
  }
}

export function CmeDiagnosticsPanel() {
  const {
    currentProjectId,
    spec,
    goldenResult,
    activeMatrix,
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
    symTuneLock,
    hoveredResonatorIdx,
    coTuneSplitOpen,
    zenFocusMode,
    benchSource,
    theme,
    setBenchSource,
    pendingCmePull,
    replaceActiveMatrix,
    applyCmeScrewRecommendations,
    setHoveredResonatorIdx,
    setCmeRecommendedDepths,
    setCoTuneSplitOpen,
    clearStageStale,
    clearPendingCmePull,
    notify,
    cmeS2pText,
    cmeSourceLabel,
    cmeResultData,
    setCmeState,
  } = useFilterStore(
    useShallow((s) => ({
      currentProjectId: s.currentProjectId,
      spec: s.spec,
      goldenResult: s.goldenResult,
      activeMatrix: s.activeMatrix,
      cavityConfig: s.cavityConfig,
      emSmData: s.emSmData,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      symTuneLock: s.symTuneLock,
      hoveredResonatorIdx: s.hoveredResonatorIdx,
      coTuneSplitOpen: s.coTuneSplitOpen,
      zenFocusMode: s.zenFocusMode,
      benchSource: s.benchSource,
      theme: s.theme,
      setBenchSource: s.setBenchSource,
      pendingCmePull: s.pendingCmePull,
      replaceActiveMatrix: s.replaceActiveMatrix,
      applyCmeScrewRecommendations: s.applyCmeScrewRecommendations,
      setHoveredResonatorIdx: s.setHoveredResonatorIdx,
      setCmeRecommendedDepths: s.setCmeRecommendedDepths,
      setCoTuneSplitOpen: s.setCoTuneSplitOpen,
      clearStageStale: s.clearStageStale,
      clearPendingCmePull: s.clearPendingCmePull,
      notify: s.notify,
      cmeS2pText: s.cmeS2pText,
      cmeSourceLabel: s.cmeSourceLabel,
      cmeResultData: s.cmeResultData,
      setCmeState: s.setCmeState,
    })),
  )
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const synthTriggerRef = useRef<HTMLButtonElement | null>(null)
  const synthPopoverRef = useRef<HTMLDivElement | null>(null)
  const extractAbortRef = useRef<AbortController | null>(null)
  const hfssPullAbortRef = useRef<AbortController | null>(null)
  const synthAbortRef = useRef<AbortController | null>(null)
  const cmeBodyRef = useRef<HTMLDivElement | null>(null)
  const cmeTopRowRef = useRef<HTMLDivElement | null>(null)
  const [synthPos, setSynthPos] = useState<{ top: number; left: number } | null>(null)
  const [recomputedForGeom, setRecomputedForGeom] = useState<boolean>(false)
  const filterFamily = resolveCmeFilterFamily(cavityConfig.filterKind, spec.filter_type)
  const isCoaxFamily = filterFamily === 'coaxial_cavity'
  const cmeBodyWidth = useContainerWidth(cmeBodyRef, 1180)
  const cmeTopRowWidth = useContainerWidth(cmeTopRowRef, 780)
  const isCmeWide = cmeBodyWidth >= 880
  const isCmeTopWide = cmeTopRowWidth >= 560
  const [cmeLeftW, adjustCmeLeftW, resetCmeLeftW] = useResizablePane(
    'cme_left_w',
    320,
    260,
    420,
    {
      containerRef: cmeBodyRef,
      axis: 'width',
      minSiblingPx: 460,
      otherPanePx: 6,
    },
  )
  const [cmeMapW, adjustCmeMapW, resetCmeMapW] = useResizablePane(
    'cme_minimap_w',
    240,
    190,
    380,
    {
      containerRef: cmeTopRowRef,
      axis: 'width',
      minSiblingPx: 280,
      otherPanePx: 6,
    },
  )
  const extractReqIdRef = useRef<number>(0)
  const hfssPullEpochRef = useRef<number>(0)
  const synthEpochRef = useRef<number>(0)
  const projectSpecSig = [
    currentProjectId ?? '',
    cavityConfig.filterKind,
    spec.filter_type,
    spec.order,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.topology,
  ].join('|')
  const latestProjectSpecSigRef = useRef<string>(projectSpecSig)
  latestProjectSpecSigRef.current = projectSpecSig
  const prevProjectSpecSigRef = useRef<string>(projectSpecSig)
  const geomSig = [
    spec.order,
    cavityConfig.filterKind,
    cavityConfig.cavityWidthMm,
    cavityConfig.cavityHeightMm,
    cavityConfig.rodDiameterMm,
    cavityConfig.rodLengthMm,
    cavityConfig.postStyle,
    cavityConfig.postCrossSection,
    cavityConfig.hollowBoreDiameterMm,
    cavityConfig.hollowBoreDepthMm,
    cavityConfig.tuningScrewDiameterMm,
    cavityConfig.tuningScrewDepthMm,
    cavityConfig.material,
    cavityConfig.topDielEnabled ? 1 : 0,
    cavityConfig.topDielThicknessMm,
    cavityConfig.topDielIdMm ?? 'auto',
    cavityConfig.topDielOdMm ?? 'auto',
    cavityConfig.topDielEr,
    JSON.stringify(cavityConfig.tuningScrewDiametersByCavity ?? {}),
    JSON.stringify(emLiveTuneOverrides.perScrewDepths),
    JSON.stringify(emLiveTuneOverrides.perRodLengths),
  ].join('|')
  const latestGeomSigRef = useRef<string>(geomSig)
  latestGeomSigRef.current = geomSig

  const referenceMatrix = goldenResult?.matrix ?? activeMatrix
  const refMatSig = useMemo(() => computeMatrixSignature(referenceMatrix), [referenceMatrix])
  const activeMatSig = useMemo(() => computeMatrixSignature(activeMatrix), [activeMatrix])
  const matrixSig = `${refMatSig}|${activeMatSig}|${spec.bandwidth_mhz}`
  const latestMatrixSigRef = useRef<string>(matrixSig)
  latestMatrixSigRef.current = matrixSig

  const rawExtractedResultRef = useRef<CmeResponseData | null>(null)
  const rawRefMatSigRef = useRef<string>('')
  const rawActiveMatSigRef = useRef<string>('')
  const appliedLiveSigRef = useRef<string>('')

  const s2pText = cmeS2pText
  const setS2pText = (next: string) => setCmeState({ s2pText: next })
  const sourceLabel = cmeSourceLabel
  const setSourceLabel = (next: string) => setCmeState({ sourceLabel: next })
  const [removePhase, setRemovePhase] = useState<boolean>(true)
  const [fitLoss, setFitLoss] = useState<'uniform' | 'nonuniform' | 'none'>('uniform')
  const [useGoldenGuide, setUseGoldenGuide] = useState<boolean>(true)
  const [allowCornerParasitics, setAllowCornerParasitics] = useState<boolean>(false)
  const [smoothWindow, setSmoothWindow] = useState<number>(0)
  const [autoExtractOnUpload, setAutoExtractOnUpload] = useState<boolean>(true)
  const [synthOpen, setSynthOpen] = useState<boolean>(false)
  const [detunePct, setDetunePct] = useState<number>(12)
  const [synthQu, setSynthQu] = useState<number>(2500)
  const [noiseDb, setNoiseDb] = useState<number>(-60)

  const [loading, setLoading] = useState<boolean>(false)
  const [pullingHfss, setPullingHfss] = useState<boolean>(false)
  const [err, setErr] = useState<string | null>(null)
  const handledPullNonceRef = useRef<number | null>(null)
  const [warnings, setWarnings] = useState<string[]>([])
  const [elapsedMs, setElapsedMs] = useState<number | null>(null)
  const result = (cmeResultData as CmeResponseData | null) ?? null
  const setResult = (next: CmeResponseData | null) =>
    setCmeState({ result: next as unknown as Record<string, unknown> | null })

  const isRefMatrixSymmetric = useMemo(
    () => isMirrorSymmetricMatrix(referenceMatrix),
    [referenceMatrix],
  )

  // Closed-loop screw write-back selection & modal state
  const [selectedCavities, setSelectedCavities] = useState<number[]>([])
  const [applyModalOpen, setApplyModalOpen] = useState<boolean>(false)
  const [applySymmetric, setApplySymmetric] = useState<boolean>(
    symTuneLock && isRefMatrixSymmetric,
  )
  const [applyPostAction, setApplyPostAction] = useState<'apply_only' | 'sync_hfss' | 'sync_and_solve'>('sync_hfss')
  const [showMiniMap, setShowMiniMap] = useState<boolean>(true)
  const [loadedSourceKind, setLoadedSourceKind] = useState<'hfss_com' | 's2p_file' | 'synth_noise' | null>(null)

  useEffect(() => {
    setApplySymmetric(symTuneLock && isRefMatrixSymmetric)
  }, [symTuneLock, isRefMatrixSymmetric])

  // P1-7: Live-recompute CME screw deltas, turns, ceramic limits & detunings when sliders or matrix change
  const currentResultTaskId = result?.task_id ?? null
  useEffect(() => {
    const latestState = useFilterStore.getState()
    const currentResult = (latestState.cmeResultData as CmeResponseData | null) ?? null
    if (!currentResult) {
      rawExtractedResultRef.current = null
      appliedLiveSigRef.current = ''
      return
    }
    if (loading) return
    const liveSig = `${geomSig}##${matrixSig}`
    if (
      !rawExtractedResultRef.current ||
      rawExtractedResultRef.current.task_id !== currentResult.task_id
    ) {
      rawExtractedResultRef.current = currentResult
      rawRefMatSigRef.current = refMatSig
      rawActiveMatSigRef.current = activeMatSig
      appliedLiveSigRef.current = liveSig
      return
    }
    if (appliedLiveSigRef.current === liveSig) return
    appliedLiveSigRef.current = liveSig

    const raw = rawExtractedResultRef.current
    const extMat = raw.extracted_matrix?.matrix ?? null
    let targetMatrixOverride: number[][] | null = null
    if (refMatSig !== rawRefMatSigRef.current && latestState.goldenResult?.matrix) {
      targetMatrixOverride = latestState.goldenResult.matrix
    } else if (
      activeMatSig !== rawActiveMatSigRef.current &&
      latestState.activeMatrix &&
      !matricesNearlyEqual(latestState.activeMatrix, extMat)
    ) {
      targetMatrixOverride = latestState.activeMatrix
    }

    const recomputed = recomputeCmeDeltasForLatestGeometry(raw, latestState, {
      targetMatrixOverride,
    })
    setCmeState({ result: recomputed as unknown as Record<string, unknown> })
    setRecomputedForGeom(
      latestState.cavityConfig.filterKind === 'coaxial_cavity' || targetMatrixOverride !== null,
    )
    const recMap: Record<number, number> = {}
    for (const d of recomputed.resonator_detunings) {
      if (d.recommended_screw_depth_mm != null) {
        recMap[d.index] = d.recommended_screw_depth_mm
      }
    }
    setCmeRecommendedDepths(recMap)
  }, [
    geomSig,
    matrixSig,
    refMatSig,
    activeMatSig,
    emSmData,
    loading,
    currentResultTaskId,
    setCmeState,
    setCmeRecommendedDepths,
  ])

  // Abort in-flight HFSS pull / synthetic-s2p / CME extraction whenever project or core spec changes
  useEffect(() => {
    if (prevProjectSpecSigRef.current === projectSpecSig) return
    prevProjectSpecSigRef.current = projectSpecSig
    extractReqIdRef.current += 1
    hfssPullEpochRef.current += 1
    synthEpochRef.current += 1
    extractAbortRef.current?.abort()
    extractAbortRef.current = null
    hfssPullAbortRef.current?.abort()
    hfssPullAbortRef.current = null
    synthAbortRef.current?.abort()
    synthAbortRef.current = null
    setLoading(false)
    setPullingHfss(false)
    setSelectedCavities([])
    setApplyModalOpen(false)
    setCmeRecommendedDepths({})
    setCmeState({ result: null })
  }, [projectSpecSig, setCmeRecommendedDepths, setCmeState])

  useEffect(() => {
    return () => {
      extractReqIdRef.current += 1
      hfssPullEpochRef.current += 1
      synthEpochRef.current += 1
      extractAbortRef.current?.abort()
      hfssPullAbortRef.current?.abort()
      synthAbortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    if (!synthOpen) {
      setSynthPos(null)
      return
    }
    const updatePos = () => {
      const btn = synthTriggerRef.current
      if (!btn) return
      const rect = btn.getBoundingClientRect()
      const popW = 256
      const popH = 210
      const left = Math.max(8, Math.min(rect.left, window.innerWidth - popW - 8))
      const top =
        rect.bottom + 6 + popH > window.innerHeight - 8 && rect.top - popH - 6 > 8
          ? rect.top - popH - 6
          : rect.bottom + 6
      setSynthPos({ top, left })
    }
    updatePos()
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node
      if (
        synthPopoverRef.current?.contains(target) ||
        synthTriggerRef.current?.contains(target)
      ) {
        return
      }
      setSynthOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        setSynthOpen(false)
      }
    }
    window.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey)
    window.addEventListener('resize', updatePos)
    window.addEventListener('scroll', updatePos, true)
    return () => {
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('resize', updatePos)
      window.removeEventListener('scroll', updatePos, true)
    }
  }, [synthOpen])

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const content = typeof reader.result === 'string' ? reader.result : ''
      setS2pText(content)
      setSourceLabel(`${file.name} (${(content.length / 1024).toFixed(1)} KB)`)
      setLoadedSourceKind('s2p_file')
      setBenchSource('s2p_file')
      setResult(null)
      setSelectedCavities([])
      setElapsedMs(null)
      setWarnings([])
      setErr(null)
      if (content.trim() && autoExtractOnUpload) {
        void runExtract(content)
      } else if (content.trim()) {
        notify('info', `已加载 ${file.name}`, '确认提取选项后点击「运行 CME」开始诊断')
      }
    }
    reader.readAsText(file)
    e.target.value = ''
  }

  const handlePullFromHfss = async (mode: 'active_com' | 'latest_job') => {
    hfssPullAbortRef.current?.abort()
    const controller = new AbortController()
    hfssPullAbortRef.current = controller
    const pullEpoch = ++hfssPullEpochRef.current
    const startProjectSpecSig = latestProjectSpecSigRef.current
    setPullingHfss(true)
    setErr(null)
    try {
      const { data: hfssData } =
        mode === 'active_com'
          ? await postJsonEnvelope<{
              s2p_text: string
              filename: string
              design_name?: string
              setup_sweep?: string
              half_symmetry?: boolean
              job_id?: string
              modified_at?: string
            }>(
              '/api/v1/em/hfss/pull-s2p',
              {},
              { signal: controller.signal, fallbackError: '同步 HFSS 仿真结果失败', timeoutMs: 120_000 },
            )
          : await getJsonEnvelope<{
              s2p_text: string
              filename: string
              design_name?: string
              setup_sweep?: string
              half_symmetry?: boolean
              job_id?: string
              modified_at?: string
            }>('/api/v1/em/hfss/latest-s2p', {
              signal: controller.signal,
              fallbackError: '同步 HFSS 仿真结果失败',
            })
      if (
        controller.signal.aborted ||
        pullEpoch !== hfssPullEpochRef.current ||
        latestProjectSpecSigRef.current !== startProjectSpecSig
      ) {
        return
      }
      if (!hfssData?.s2p_text) {
        throw new Error('同步 HFSS 仿真结果失败')
      }
      const text = hfssData.s2p_text
      const label =
        mode === 'active_com'
          ? `HFSS COM · ${hfssData.design_name ?? 'Active'} (${hfssData.setup_sweep ?? 'Sweep1'}${hfssData.half_symmetry ? ' · 奇偶模' : ''})`
          : `最近 HFSS · ${hfssData.job_id ?? hfssData.filename}`
      setS2pText(text)
      setSourceLabel(label)
      setLoadedSourceKind('hfss_com')
      setBenchSource('hfss_com')
      setResult(null)
      setSelectedCavities([])
      setWarnings([])
      notify('success', mode === 'active_com' ? '已从当前 HFSS 窗口拉取 S2P 结果' : '已加载最近本地 HFSS 作业 S2P', label)
      if (hfssPullAbortRef.current === controller) {
        hfssPullAbortRef.current = null
      }
      if (pullEpoch === hfssPullEpochRef.current) {
        setPullingHfss(false)
      }
      await runExtract(text)
    } catch (e) {
      if (
        controller.signal.aborted ||
        pullEpoch !== hfssPullEpochRef.current ||
        latestProjectSpecSigRef.current !== startProjectSpecSig ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      const msg = e instanceof Error ? e.message : '同步 HFSS 结果失败'
      setErr(msg)
      notify('error', '同步 HFSS 结果失败', msg)
    } finally {
      if (hfssPullAbortRef.current === controller) {
        hfssPullAbortRef.current = null
      }
      if (pullEpoch === hfssPullEpochRef.current) {
        setPullingHfss(false)
      }
    }
  }

  const pullHfssRef = useRef(handlePullFromHfss)
  pullHfssRef.current = handlePullFromHfss
  useEffect(() => {
    if (!pendingCmePull) return
    if (handledPullNonceRef.current === pendingCmePull.nonce) return
    handledPullNonceRef.current = pendingCmePull.nonce
    const mode = pendingCmePull.mode
    clearPendingCmePull()
    void pullHfssRef.current(mode)
  }, [pendingCmePull, clearPendingCmePull])

  const handleGenerateSynthetic = async () => {
    if (!referenceMatrix) {
      setErr('请先综合生成理想滤波器的耦合矩阵')
      return
    }
    synthAbortRef.current?.abort()
    const controller = new AbortController()
    synthAbortRef.current = controller
    const synthEpoch = ++synthEpochRef.current
    const startProjectSpecSig = latestProjectSpecSigRef.current
    setLoading(true)
    setErr(null)
    let handedOffToExtract = false
    try {
      const { data: synthS2p } = await postJsonEnvelope<{ s2p_text: string }>(
        '/api/v1/extract/synthetic-s2p',
        {
          matrix: referenceMatrix,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          detune_pct: detunePct,
          unloaded_q: synthQu,
          noise_db: noiseDb,
          port1_phase_deg: 68,
          port2_phase_deg: -132,
          seed: Math.floor(Date.now() % 10000),
        },
        { signal: controller.signal, fallbackError: '生成测试 .s2p 失败' },
      )
      if (
        controller.signal.aborted ||
        synthEpoch !== synthEpochRef.current ||
        latestProjectSpecSigRef.current !== startProjectSpecSig
      ) {
        return
      }
      const text = synthS2p?.s2p_text ?? ''
      if (!text.trim()) {
        throw new Error('生成测试 .s2p 失败')
      }
      setS2pText(text)
      setSourceLabel(`合成失谐测试 (±${detunePct}%, Qu=${synthQu}, ${noiseDb} dB)`)
      setLoadedSourceKind('synth_noise')
      setBenchSource('synth_noise')
      setResult(null)
      setSelectedCavities([])
      setWarnings([])
      handedOffToExtract = true
      await runExtract(text)
    } catch (e) {
      if (
        controller.signal.aborted ||
        synthEpoch !== synthEpochRef.current ||
        latestProjectSpecSigRef.current !== startProjectSpecSig ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      setErr(e instanceof Error ? e.message : '生成测试 .s2p 失败')
    } finally {
      if (synthAbortRef.current === controller) {
        synthAbortRef.current = null
      }
      if (!handedOffToExtract && synthEpoch === synthEpochRef.current) {
        setLoading(false)
      }
    }
  }

  const cancelExtract = () => {
    const wasPullingOnly = pullingHfss && !loading
    extractReqIdRef.current += 1
    synthEpochRef.current += 1
    hfssPullEpochRef.current += 1
    extractAbortRef.current?.abort()
    extractAbortRef.current = null
    synthAbortRef.current?.abort()
    synthAbortRef.current = null
    hfssPullAbortRef.current?.abort()
    hfssPullAbortRef.current = null
    setLoading(false)
    setPullingHfss(false)
    notify('info', wasPullingOnly ? '已取消 HFSS 结果拉取' : '已取消 CME 矩阵提取')
  }

  const runExtract = async (overrideText?: string) => {
    const payloadText = overrideText ?? s2pText
    if (!payloadText.trim()) {
      setErr('请先上传 .s2p 文件或点击“生成测试 .s2p”')
      return
    }
    extractAbortRef.current?.abort()
    const controller = new AbortController()
    extractAbortRef.current = controller
    const reqId = ++extractReqIdRef.current
    const reqProjectSpecSig = latestProjectSpecSigRef.current
    const reqGeomSig = latestGeomSigRef.current
    const reqMatrixSig = latestMatrixSigRef.current
    const reqRefMatSig = refMatSig
    const reqActiveMatSig = activeMatSig
    setLoading(true)
    setRecomputedForGeom(false)
    setErr(null)
    setWarnings([])
    try {
      const extractOrder =
        useGoldenGuide && referenceMatrix
          ? referenceMatrix.length - 2
          : (goldenResult?.order ?? spec.order)
      let cavityGeometry: Record<string, unknown> | null = null
      if (cavityConfig.filterKind === 'coaxial_cavity') {
        const smFinal = (emSmData as { final_design?: Record<string, unknown> } | null)?.final_design
        const smRods = Array.isArray(smFinal?.resonator_lengths_mm)
          ? (smFinal.resonator_lengths_mm as number[]).map(Number)
          : null
        const cavW =
          typeof smFinal?.cavity_width_mm === 'number'
            ? smFinal.cavity_width_mm
            : cavityConfig.cavityWidthMm
        const rodDia =
          typeof smFinal?.rod_diameter_mm === 'number'
            ? smFinal.rod_diameter_mm
            : cavityConfig.rodDiameterMm
        const fbw = spec.bandwidth_mhz / Math.max(spec.center_freq_mhz, 1)
        const fallbackRods = Array.from({ length: extractOrder }, (_, idx) => {
          const mii = referenceMatrix?.[idx + 1]?.[idx + 1] ?? 0
          return Number(Math.max(1.0, cavityConfig.rodLengthMm * (1.0 + 0.5 * fbw * mii)).toFixed(3))
        })
        const baseRods =
          smRods && smRods.length === extractOrder ? smRods : fallbackRods
        const cavH =
          typeof smFinal?.cavity_height_mm === 'number'
            ? smFinal.cavity_height_mm
            : Number(Math.max(cavityConfig.cavityHeightMm, Math.max(...baseRods) + 0.8).toFixed(3))
        const activeRods =
          emLiveTuneOverrides.perRodLengths && emLiveTuneOverrides.perRodLengths.length === extractOrder
            ? emLiveTuneOverrides.perRodLengths.map((v) =>
                Number(Math.max(1.0, Math.min(cavH - 0.5, v)).toFixed(3)),
              )
            : baseRods
        const minRod = Math.min(...activeRods)
        const safeBoreDepth = Number(
          Math.min(Math.max(0.8, minRod - 1.0), Math.max(0.8, cavityConfig.hollowBoreDepthMm)).toFixed(3),
        )
        const activeScrewDiams = Array.from({ length: extractOrder }, (_, idx) => {
          const ov = cavityConfig.tuningScrewDiametersByCavity?.[idx + 1]
          return typeof ov === 'number' && Number.isFinite(ov) && ov >= 0.8
            ? Number(Math.min(12.0, ov).toFixed(2))
            : cavityConfig.tuningScrewDiameterMm
        })
        const activeScrews = activeRods.map((rl, idx) => {
          const screwD = activeScrewDiams[idx] ?? cavityConfig.tuningScrewDiameterMm
          const maxD = computeMaxSafeScrewDepth(cavityConfig, cavH, rl, screwD)
          const hasLive =
            emLiveTuneOverrides.perScrewDepths !== null &&
            emLiveTuneOverrides.perScrewDepths.length === extractOrder
          const desired = hasLive
            ? Number(emLiveTuneOverrides.perScrewDepths![idx])
            : cavityConfig.tuningScrewDepthMm
          return Number(Math.max(0.0, Math.min(maxD, desired)).toFixed(3))
        })
        const smCouplingDims = Array.isArray(smFinal?.coupling_dims_mm)
          ? (smFinal.coupling_dims_mm as number[]).map(Number)
          : null
        const smPortDims = Array.isArray(smFinal?.port_dims_mm)
          ? (smFinal.port_dims_mm as number[]).map(Number)
          : null
        const nAdj = Math.max(0, extractOrder - 1)
        const isOpenCh = cavityConfig.channelMode === 'open_channel'
        const activeIrisWidths = isOpenCh
          ? undefined
          : Array.from({ length: nAdj }, (_, idx) => {
              const live = emLiveTuneOverrides.perIrisWidths?.[idx]
              if (typeof live === 'number' && Number.isFinite(live)) return Number(live.toFixed(3))
              const sm = smCouplingDims?.[idx]
              if (typeof sm === 'number' && Number.isFinite(sm)) return Number(sm.toFixed(3))
              const byPair = cavityConfig.irisWidthsByPair?.[`${idx + 1}-${idx + 2}`]
              if (typeof byPair === 'number' && Number.isFinite(byPair)) return Number(byPair.toFixed(3))
              return Number((cavW * 0.45).toFixed(3))
            })
        const activePostSpacings = isOpenCh
          ? Array.from({ length: nAdj }, (_, idx) => {
              const live = emLiveTuneOverrides.perIrisWidths?.[idx]
              if (typeof live === 'number' && Number.isFinite(live)) return Number(live.toFixed(3))
              const byPair = cavityConfig.postSpacingsByPair?.[`${idx + 1}-${idx + 2}`]
              if (typeof byPair === 'number' && Number.isFinite(byPair)) return Number(byPair.toFixed(3))
              return Number((cavW * 0.9).toFixed(3))
            })
          : undefined
        const activeTapHeights: [number, number] = emLiveTuneOverrides.overrideTapHeights
          ? [
              Number(emLiveTuneOverrides.overrideTapHeights[0].toFixed(3)),
              Number(emLiveTuneOverrides.overrideTapHeights[1].toFixed(3)),
            ]
          : smPortDims && smPortDims.length >= 2
            ? [Number(smPortDims[0].toFixed(3)), Number(smPortDims[1].toFixed(3))]
            : [Number(cavityConfig.tapHeightInMm.toFixed(3)), Number(cavityConfig.tapHeightOutMm.toFixed(3))]
        cavityGeometry = {
          cavity_width_mm: cavW,
          cavity_height_mm: cavH,
          rod_diameter_mm: rodDia,
          rod_length_mm: activeRods[0] ?? cavityConfig.rodLengthMm,
          rod_lengths_mm: activeRods,
          tuning_screw_diameter_mm: cavityConfig.tuningScrewDiameterMm,
          ...(activeScrewDiams.some((d) => Math.abs(d - cavityConfig.tuningScrewDiameterMm) > 1e-3)
            ? { tuning_screw_diameters_mm: activeScrewDiams }
            : {}),
          tuning_screw_depth_mm: activeScrews[0] ?? cavityConfig.tuningScrewDepthMm,
          tuning_screw_depths_mm: activeScrews,
          channel_mode: cavityConfig.channelMode,
          ...(activeIrisWidths && activeIrisWidths.length > 0 ? { iris_widths_mm: activeIrisWidths } : {}),
          ...(activePostSpacings && activePostSpacings.length > 0
            ? { post_spacings_mm: activePostSpacings }
            : {}),
          tap_heights_mm: activeTapHeights,
          cross_section: cavityConfig.crossSection,
          post_cross_section: cavityConfig.postCrossSection,
          post_style: cavityConfig.postStyle,
          top_hat_diameter_mm: cavityConfig.topHatDiameterMm,
          top_hat_thickness_mm: cavityConfig.topHatThicknessMm,
          hollow_bore_diameter_mm:
            cavityConfig.postStyle === 'hollow_post' ? cavityConfig.hollowBoreDiameterMm : null,
          hollow_bore_depth_mm: cavityConfig.postStyle === 'hollow_post' ? safeBoreDepth : null,
          cavity_corner_radius_mm: cavityConfig.cavityCornerRadiusMm,
          material: cavityConfig.material,
          ...serializeTopDielectricPayload(cavityConfig),
        }
      }
      const { data: rawCmeData, envelope: env } = await postJsonEnvelope<CmeResponseData>(
        '/api/v1/extract/matrix',
        {
          s2p_text: payloadText,
          order: extractOrder,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          target_topology: goldenResult?.topology ?? spec.topology,
          target_matrix: useGoldenGuide && referenceMatrix ? referenceMatrix : null,
          remove_port_phase: removePhase,
          fit_loss: fitLoss,
          smooth_window: smoothWindow,
          allow_corner_parasitics: allowCornerParasitics,
          cavity_geometry: cavityGeometry,
        },
        { signal: controller.signal, fallbackError: 'CME 提取失败', timeoutMs: 240_000 },
      )
      if (
        reqId !== extractReqIdRef.current ||
        controller.signal.aborted ||
        latestProjectSpecSigRef.current !== reqProjectSpecSig
      ) {
        return
      }
      const latestState = useFilterStore.getState()
      const geomChanged =
        latestGeomSigRef.current !== reqGeomSig || latestMatrixSigRef.current !== reqMatrixSig
      const latestRefMat = latestState.goldenResult?.matrix ?? latestState.activeMatrix
      const latestRefSig = computeMatrixSignature(latestRefMat)
      const latestActiveSig = computeMatrixSignature(latestState.activeMatrix)
      let targetMatrixOverride: number[][] | null = null
      if (latestRefSig !== reqRefMatSig && latestState.goldenResult?.matrix) {
        targetMatrixOverride = latestState.goldenResult.matrix
      } else if (
        latestActiveSig !== reqActiveMatSig &&
        latestState.activeMatrix &&
        !matricesNearlyEqual(latestState.activeMatrix, rawCmeData.extracted_matrix?.matrix)
      ) {
        targetMatrixOverride = latestState.activeMatrix
      }
      rawExtractedResultRef.current = rawCmeData
      rawRefMatSigRef.current = reqRefMatSig
      rawActiveMatSigRef.current = reqActiveMatSig
      appliedLiveSigRef.current = `${latestGeomSigRef.current}##${latestMatrixSigRef.current}`
      const cmeData = recomputeCmeDeltasForLatestGeometry(rawCmeData, latestState, {
        preserveCurrentScrew: !geomChanged,
        targetMatrixOverride,
      })
      setRecomputedForGeom(geomChanged && latestState.cavityConfig.filterKind === 'coaxial_cavity')
      setResult(cmeData)
      setElapsedMs(env.diagnostics?.elapsed_ms ?? 0)
      setWarnings(env.diagnostics?.warnings ?? [])
      clearStageStale('debug')
      const recMap: Record<number, number> = {}
      for (const d of cmeData.resonator_detunings) {
        if (d.recommended_screw_depth_mm != null) {
          recMap[d.index] = d.recommended_screw_depth_mm
        }
      }
      setCmeRecommendedDepths(recMap)
      // Convergence-gated default selection: auto-select non-aligned rows only when tightly converged
      if (cmeData.converged) {
        setSelectedCavities(
          cmeData.resonator_detunings
            .filter(
              (d) =>
                d.recommended_screw_depth_mm != null && Math.abs(d.delta_freq_mhz) > 0.5,
            )
            .map((d) => d.index),
        )
      } else {
        setSelectedCavities([])
      }
    } catch (e) {
      if (
        reqId !== extractReqIdRef.current ||
        controller.signal.aborted ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      const msg = e instanceof Error ? e.message : 'CME 提取失败'
      setErr(msg)
      notify('error', 'CME 提取失败', msg)
    } finally {
      if (extractAbortRef.current === controller) {
        extractAbortRef.current = null
      }
      if (reqId === extractReqIdRef.current) {
        setLoading(false)
      }
    }
  }

  const applyExtractedToWorkbench = () => {
    if (!result) return
    const status = replaceActiveMatrix(result.extracted_matrix.matrix)
    if (!status.ok && status.error) {
      setErr(status.error)
      notify('error', '矩阵回填失败', status.error)
    } else {
      setErr(null)
      notify('success', '已将提取矩阵回填至综合调谐器')
    }
  }

  // Compute preview rows for 1-click CME -> Step 5 / HFSS write-back modal
  const writeBackPreview = useMemo(() => {
    if (!result || selectedCavities.length === 0) return []
    const n = result.resonator_detunings.length
    const smDesign = (emSmData?.final_design ?? null) as Record<string, unknown> | null
    const smRods = Array.isArray(smDesign?.resonator_lengths_mm)
      ? (smDesign.resonator_lengths_mm as number[])
      : null
    const baseRods =
      emLiveTuneOverrides.perRodLengths && emLiveTuneOverrides.perRodLengths.length === n
        ? emLiveTuneOverrides.perRodLengths
        : smRods && smRods.length === n
          ? smRods
          : Array.from({ length: n }, () => cavityConfig.rodLengthMm)

    const selSet = new Set(selectedCavities)
    const targetByIdx = new Map<number, number>()
    for (const d of result.resonator_detunings) {
      if (selSet.has(d.index) && d.recommended_screw_depth_mm != null) {
        targetByIdx.set(d.index - 1, d.recommended_screw_depth_mm)
      }
    }

    const rows: {
      index: number
      label: string
      curMm: number
      nextMm: number
      deltaMm: number
      clearanceMm: number
      tight: boolean
      pairedWith?: number
    }[] = []

    for (let i = 0; i < n; i++) {
      const mirror = n - 1 - i
      const hasDirect = targetByIdx.has(i)
      const hasMirror = applySymmetric && targetByIdx.has(mirror)
      if (!hasDirect && !hasMirror) continue
      const d = result.resonator_detunings[i]
      const curMm =
        d.current_screw_depth_mm ??
        emLiveTuneOverrides.perScrewDepths?.[i] ??
        cavityConfig.tuningScrewDepthMm
      const rawTarget =
        applySymmetric && hasDirect && hasMirror
          ? 0.5 * ((targetByIdx.get(i) ?? curMm) + (targetByIdx.get(mirror) ?? curMm))
          : hasDirect
            ? (targetByIdx.get(i) ?? curMm)
            : (targetByIdx.get(mirror) ?? curMm)
      const effCavH =
        typeof smDesign?.cavity_height_mm === 'number' && Number.isFinite(smDesign.cavity_height_mm)
          ? smDesign.cavity_height_mm
          : Math.max(cavityConfig.cavityHeightMm, Math.max(...baseRods) + 0.8)
      const rodLen = baseRods[i] ?? cavityConfig.rodLengthMm
      const screwD =
        cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? cavityConfig.tuningScrewDiameterMm
      const maxD = computeMaxSafeScrewDepth(cavityConfig, effCavH, rodLen, screwD)
      const nextMm = clampCmeScrewDepth(cavityConfig, maxD, rawTarget)
      const clearanceMm = computeSingleCavityClearance(cavityConfig, effCavH, rodLen, nextMm, screwD)
      const minSafeClearance = cavityConfig.postStyle === 'hollow_post' ? 0.2 : 0.7
      rows.push({
        index: i + 1,
        label: d.label,
        curMm,
        nextMm,
        deltaMm: nextMm - curMm,
        clearanceMm,
        tight: clearanceMm < minSafeClearance,
        pairedWith: applySymmetric && mirror !== i ? mirror + 1 : undefined,
      })
    }
    return rows
  }, [result, selectedCavities, applySymmetric, emSmData, emLiveTuneOverrides, cavityConfig])

  const handleConfirmApplyScrews = () => {
    if (!result || selectedCavities.length === 0) return
    const clr = computeCavityClearances(
      cavityConfig,
      emSmData,
      emLiveTuneOverrides,
      Math.max(spec.order, result.resonator_detunings.length),
    )
    const updates = result.resonator_detunings
      .filter((d) => selectedCavities.includes(d.index) && d.recommended_screw_depth_mm != null)
      .map((d) => {
        const idx = Math.max(0, d.index - 1)
        const rodLen = clr.rods[idx] ?? cavityConfig.rodLengthMm
        const screwD =
          cavityConfig.tuningScrewDiametersByCavity?.[d.index] ?? cavityConfig.tuningScrewDiameterMm
        const maxD = computeMaxSafeScrewDepth(cavityConfig, clr.cavH, rodLen, screwD)
        const safeDepth = clampCmeScrewDepth(cavityConfig, maxD, d.recommended_screw_depth_mm!)
        return { index: d.index, depthMm: safeDepth }
      })
    if (updates.length === 0) return
    applyCmeScrewRecommendations(updates, {
      symmetric: applySymmetric,
      postAction: applyPostAction,
    })
    setApplyModalOpen(false)
  }

  const overlayOption = useMemo<EChartsOption>(
    () => buildCmeOverlayOption(result, theme),
    [result, theme],
  )

  const detuningBarOption = useMemo<EChartsOption>(
    () => buildCmeDetuningBarOption(result, theme),
    [result, theme],
  )

  const couplingBarOption = useMemo<EChartsOption>(
    () => buildCmeCouplingBarOption(result, theme),
    [result, theme],
  )

  const selectableIndices = useMemo(
    () =>
      (result?.resonator_detunings ?? [])
        .filter((d) => d.recommended_screw_depth_mm != null)
        .map((d) => d.index),
    [result],
  )
  const allSelectableChecked =
    selectableIndices.length > 0 && selectableIndices.every((idx) => selectedCavities.includes(idx))

  const benchHeroStats = useMemo(() => {
    if (!result) return null
    const f0 = Math.max(1e-6, spec.center_freq_mhz)
    const bw = Math.max(1e-6, spec.bandwidth_mhz)
    // Exact backend passband definition: |Omega| <= 1, Omega = (f0/BW) * (f/f0 - f0/f)
    let worstPbRl = Infinity
    for (let i = 0; i < result.freq_mhz.length; i++) {
      const f = result.freq_mhz[i]
      if (!Number.isFinite(f) || f <= 0) continue
      const omega = (f0 / bw) * (f / f0 - f0 / f)
      if (Math.abs(omega) <= 1.0) {
        const rl = -result.measured_s11_db[i]
        if (Number.isFinite(rl) && rl < worstPbRl) worstPbRl = rl
      }
    }
    const measuredRlDb = Number.isFinite(worstPbRl) ? Math.max(0, worstPbRl) : null
    const targetRl = spec.return_loss_db

    const sorted = [...result.resonator_detunings].sort(
      (a, b) => Math.abs(b.delta_freq_mhz) - Math.abs(a.delta_freq_mhz),
    )
    const top = sorted[0] ?? null
    const allAligned = sorted.every((d) => Math.abs(d.delta_freq_mhz) <= 0.5)
    const isConverged =
      allAligned && measuredRlDb !== null && measuredRlDb >= targetRl - 0.5

    const clrSummary = computeCavityClearances(
      cavityConfig,
      emSmData,
      emLiveTuneOverrides,
      Math.max(spec.order, result.resonator_detunings.length),
    )
    const buildItem = (d: CmeResponseData['resonator_detunings'][number]) => {
      const diamMm =
        cavityConfig.tuningScrewDiametersByCavity?.[d.index] ?? cavityConfig.tuningScrewDiameterMm
      const iso = resolveIsoPitchMm(diamMm)
      const deltaMm = d.recommended_screw_delta_mm
      const turns = deltaMm != null ? Math.abs(deltaMm) / iso.pitchMm : null
      const rodL = clrSummary.rods[d.index - 1] ?? cavityConfig.rodLengthMm
      const recDepth = d.recommended_screw_depth_mm
      const postClr =
        recDepth != null
          ? computeSingleCavityClearance(cavityConfig, clrSummary.cavH, rodL, recDepth, diamMm)
          : null
      return {
        ...d,
        iso,
        deltaMm,
        turns,
        postClr,
        ok: Math.abs(d.delta_freq_mhz) <= 0.5,
      }
    }

    const queue = sorted.map(buildItem)
    const hero = top ? buildItem(top) : null
    const topCoupling =
      result.coupling_errors.length > 0
        ? [...result.coupling_errors].sort(
            (a, b) => Math.abs(b.error_pct ?? 0) - Math.abs(a.error_pct ?? 0),
          )[0]
        : null

    return {
      measuredRlDb,
      targetRl,
      isConverged,
      hero,
      queue,
      topCoupling,
    }
  }, [
    result,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.return_loss_db,
    spec.order,
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
  ])

  return (
    <div
      className="flex h-full flex-col overflow-hidden text-xs"
      style={{ background: 'var(--s0)' }}
    >
      <div className="flex-1 min-h-0 flex flex-col gap-1.5 overflow-y-auto p-1.5">
      {/* V4 Compact Data Source & Action Bar (.cbar, 90/8/2 color discipline) */}
      <div
        className="flex flex-wrap items-center gap-1.5 rounded-[7px] px-2.5 py-1.5 shrink-0"
        style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
      >
        <span className="text-[11px]" style={{ color: 'var(--t3)' }}>
          数据源
        </span>
        <span
          className="inline-flex items-center h-[24px] px-2 rounded rf-mono text-[11px] max-w-[190px] truncate"
          style={{
            background: 'var(--s0)',
            border: '1px solid var(--ac-l)',
            color: 'var(--t0)',
          }}
          title={sourceLabel}
        >
          {sourceLabel}
        </span>

        <input
          ref={fileInputRef}
          type="file"
          accept=".s2p,.txt"
          className="hidden"
          onChange={handleFileUpload}
        />

        <button
          type="button"
          disabled={loading || pullingHfss}
          onClick={() => void handlePullFromHfss('active_com')}
          className="rf-btn acc"
          title={
            loading
              ? '正在执行 CME 提取，请等待完成或先点击「取消提取」'
              : pullingHfss
                ? '正在通过 COM 从 HFSS 拉取 S2P...'
                : '通过 COM 直接从当前打开的 Ansys HFSS 窗口导出已求解的 S2P 曲线并立即运行 CME 诊断'
          }
        >
          <RefreshCw className={`h-3 w-3 ${pullingHfss ? 'animate-spin' : ''}`} />
          {pullingHfss ? '拉取 HFSS 中...' : '一键同步 HFSS 结果'}
        </button>

        <button
          type="button"
          disabled={loading || pullingHfss}
          onClick={() => void handlePullFromHfss('latest_job')}
          className="rf-btn ghost"
          title={
            loading || pullingHfss
              ? '当前已有提取或拉取任务正在执行'
              : '直接读取本地 exports/hfss_jobs 目录中最近一次导出的 .s2p 结果'
          }
        >
          <History className="h-3 w-3" />
          最近 HFSS
        </button>

        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="rf-btn ghost"
          title="从本地导入矢网实测或 EM 仿真的 Touchstone (.s2p) 文件"
        >
          <Upload className="h-3 w-3" />
          导入 .s2p
        </button>

        {/* Collapsible Synthetic Noise Generator Popover (Portal-mounted so ancestor overflow never clips) */}
        <div className="relative">
          <button
            ref={synthTriggerRef}
            type="button"
            onClick={() => setSynthOpen((v) => !v)}
            className={`rf-btn ${synthOpen ? 'on' : 'ghost'}`}
            title="生成带失谐与噪声的合成 S2P 进行算法验证"
            aria-expanded={synthOpen}
          >
            <FlaskConical className="h-3 w-3" />
            <span>合成测试</span>
            <ChevronDown className="h-3 w-3" />
          </button>

          {synthOpen &&
            synthPos &&
            typeof document !== 'undefined' &&
            createPortal(
              <div
                ref={synthPopoverRef}
                className="fixed w-64 rounded-lg p-3 space-y-2.5 text-[11px]"
                style={{
                  top: `${synthPos.top}px`,
                  left: `${synthPos.left}px`,
                  zIndex: 60,
                  background: 'var(--s3)',
                  border: '1px solid var(--ln3)',
                  boxShadow: 'var(--shadow-lg)',
                  color: 'var(--t0)',
                }}
              >
                <div className="font-semibold flex items-center justify-between" style={{ color: 'var(--t0)' }}>
                  <span>合成失谐噪声测试</span>
                  <button
                    type="button"
                    onClick={() => setSynthOpen(false)}
                    className="rf-btn sm icon ghost"
                    aria-label="关闭合成测试菜单"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <label className="space-y-1">
                    <span className="text-[10px]" style={{ color: 'var(--t3)' }}>失谐幅度 (%)</span>
                    <NumericInput
                      min={0}
                      max={30}
                      step={1}
                      precision={1}
                      value={detunePct}
                      onChange={setDetunePct}
                      className="rf-inp sm text-right"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[10px]" style={{ color: 'var(--t3)' }}>底噪 (dB)</span>
                    <NumericInput
                      min={-100}
                      max={-20}
                      step={1}
                      precision={1}
                      value={noiseDb}
                      onChange={setNoiseDb}
                      className="rf-inp sm text-right"
                    />
                  </label>
                  <label className="col-span-2 space-y-1">
                    <span className="text-[10px]" style={{ color: 'var(--t3)' }}>模拟无载 Qu</span>
                    <NumericInput
                      min={100}
                      max={50000}
                      step={100}
                      integer
                      value={synthQu}
                      onChange={setSynthQu}
                      className="rf-inp sm text-right"
                    />
                  </label>
                </div>
                <button
                  type="button"
                  disabled={loading || !referenceMatrix}
                  title={
                    loading
                      ? '当前正在执行 CME 提取，请稍候'
                      : !referenceMatrix
                        ? '请先在 ① 综合与拓扑生成目标耦合矩阵'
                        : '生成合成失谐 .s2p 并立即运行 CME 提取'
                  }
                  onClick={() => {
                    setSynthOpen(false)
                    void handleGenerateSynthetic()
                  }}
                  className="rf-btn acc w-full"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  生成失谐噪声 .s2p 并提取
                </button>
              </div>,
              document.body,
            )}
        </div>

        <div className="flex-1" />

        {result && (
          <button
            type="button"
            onClick={applyExtractedToWorkbench}
            className="rf-btn ghost"
            title="将提取到的耦合矩阵回填至 Stage 1 调谐器"
          >
            <ArrowDownToLine className="h-3 w-3" />
            回填矩阵
          </button>
        )}

        {(zenFocusMode || coTuneSplitOpen) && (
          <button
            type="button"
            onClick={() => setCoTuneSplitOpen(!coTuneSplitOpen)}
            className={`rf-btn ${coTuneSplitOpen ? 'on' : ''}`}
            title="开启 EM↔CME 联调分屏 (Shift+L)"
          >
            <Columns2 className="h-3 w-3" />
            <span>{coTuneSplitOpen ? '联调中' : '联调分屏'}</span>
          </button>
        )}

        <button
          type="button"
          onClick={() => void runExtract()}
          disabled={loading || !s2pText}
          title={
            loading
              ? '正在执行耦合矩阵提取，可点击右侧「取消提取」中断'
              : !s2pText
                ? '请先导入 .s2p 文件、同步 HFSS 结果或生成合成测试曲线'
                : '基于当前 .s2p 曲线运行耦合矩阵提取与失谐诊断'
          }
          className="rf-btn pri"
        >
          {loading ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            <Play className="h-3 w-3 fill-current" />
          )}
          {loading ? '提取中...' : '运行 CME'}
        </button>

        {(loading || pullingHfss) && (
          <button
            type="button"
            onClick={cancelExtract}
            className="rf-btn danger"
            title={
              pullingHfss && !loading
                ? '立即取消正在进行的 HFSS 结果拉取请求'
                : '立即取消正在运行的 CME 矩阵提取或合成测试请求'
            }
          >
            <X className="h-3 w-3" />
            {pullingHfss && !loading ? '取消拉取' : '取消提取'}
          </button>
        )}
      </div>

      {/* Extraction Options Strip (Real Measurement Options Only) */}
      <div
        className="flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-[7px] px-2.5 py-1.5 text-[11px]"
        style={{ background: 'var(--s1)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
      >
        <label className="inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap shrink-0">
          <input
            type="checkbox"
            checked={removePhase}
            onChange={(e) => setRemovePhase(e.target.checked)}
            className="accent-cyan-500"
          />
          <span>端口相位去嵌</span>
        </label>
        <label className="inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap shrink-0">
          <input
            type="checkbox"
            checked={useGoldenGuide}
            onChange={(e) => setUseGoldenGuide(e.target.checked)}
            className="accent-cyan-500"
          />
          <span>理想矩阵引导 (ΔM)</span>
        </label>
        {spec.order >= 4 && (
          <label
            className="inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap shrink-0"
            title="放开折叠拐角对角寄生项（如 N=6 的 M24、M35、M16），防止未建模拐角寄生误差污染第 4 腔自频与主耦合"
          >
            <input
              type="checkbox"
              checked={allowCornerParasitics}
              onChange={(e) => setAllowCornerParasitics(e.target.checked)}
              className="accent-amber-500"
            />
            <span>拐角寄生诊断 (M24/M35)</span>
          </label>
        )}
        <label className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0">
          <span className="whitespace-nowrap shrink-0" style={{ color: 'var(--t3)' }}>损耗拟合</span>
          <select
            value={fitLoss}
            onChange={(e) => setFitLoss(e.target.value as 'uniform' | 'nonuniform' | 'none')}
            className="rf-inp sm w-24 shrink-0"
          >
            <option value="uniform">均匀 Qu</option>
            <option value="nonuniform">分腔 Qu</option>
            <option value="none">无耗</option>
          </select>
        </label>
        <label className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0">
          <span className="whitespace-nowrap shrink-0" style={{ color: 'var(--t3)' }}>平滑</span>
          <select
            value={smoothWindow}
            onChange={(e) => setSmoothWindow(Number(e.target.value))}
            className="rf-inp sm w-20 shrink-0"
          >
            <option value={0}>关闭</option>
            <option value={5}>SG-5</option>
            <option value={7}>SG-7</option>
          </select>
        </label>
        <label
          className="ml-auto inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap shrink-0"
          style={{ color: 'var(--t3)' }}
          title="关闭后导入文件仅加载不立即运行，便于先调整选项"
        >
          <input
            type="checkbox"
            checked={autoExtractOnUpload}
            onChange={(e) => setAutoExtractOnUpload(e.target.checked)}
            className="accent-cyan-500"
          />
          <span>导入后自动提取</span>
        </label>
      </div>

      {err && (
        <div className="rf-banner bad justify-between">
          <span>{err}</span>
          <button type="button" onClick={() => setErr(null)} className="rf-btn sm icon ghost">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
      {warnings.length > 0 && (
        <div className="rf-banner warn text-[11px]">{warnings.join(' | ')}</div>
      )}
      {referenceMatrix &&
        cavityConfig.filterKind === 'coaxial_cavity' &&
        cavityConfig.crossCouplingStyle === 'inductive_iris' &&
        (() => {
          const nOrd = referenceMatrix.length - 2
          for (let i = 1; i <= nOrd; i++) {
            for (let j = i + 2; j <= nOrd; j++) {
              if (referenceMatrix[i][j] < -1e-4) return true
            }
          }
          return false
        })() && (
          <div className="rf-banner warn text-[11px]">
            <span>
              极性提示：目标矩阵含负交叉耦合（如 M25 &lt; 0），但当前 ② 物理与3D 为「感性开窗」（产生正耦合），可能导致传输零点消失及拐角腔提取失真；建议切为「电容飞杆探针」。
            </span>
          </div>
        )}

      {filterFamily === 'planar_lpf' && (
        <div className="rf-banner warn text-[11px]">
          <span>
            拓扑提示：当前为平面低通 (LPF) 非谐振分布参数结构，带通耦合矩阵提取与机械螺钉调谐不适用；可使用下方多曲线叠加与时域门控核验实测 S2P，或在阶段 ③ 运行宽带 ASM 自动优化。
          </span>
        </div>
      )}

      {!result ? (
        <div
          className="flex flex-1 items-center justify-center rounded-[7px] p-6"
          style={{ background: 'var(--s2)', border: '1px dashed var(--ln2)' }}
        >
          <div className="max-w-md text-center space-y-3">
            <div className="text-sm font-semibold" style={{ color: 'var(--t0)' }}>
              {filterFamily === 'coaxial_cavity'
                ? '耦合矩阵提取与物理螺钉反演诊断'
                : filterFamily === 'waveguide_iris'
                  ? '矩形波导耦合矩阵提取与腔长/膜片修正诊断'
                  : filterFamily === 'siw_cavity'
                    ? 'SIW 耦合矩阵提取与腔体/窗宽改版修寸诊断'
                    : filterFamily === 'planar_lpf'
                      ? '平面低通实测 S2P 核验与时域去夹具诊断'
                      : '平面微带耦合矩阵提取与 Rev2 走线/缝隙改版诊断'}
            </div>
            <p className="text-xs leading-relaxed" style={{ color: 'var(--t2)' }}>
              {filterFamily === 'coaxial_cavity'
                ? '直接从当前打开的 Ansys HFSS 窗口拉取 S2P 或导入矢网实测文件，自动执行端口相位去嵌与失谐矩阵反演，并结合 ② 窗与螺钉 当前腔体给出每腔精确螺钉建议与一键回写。'
                : filterFamily === 'waveguide_iris'
                  ? '拉取 Ansys HFSS S2P 或导入矢网实测文件，执行端口相位去嵌与耦合矩阵反演，精准定位各波导谐振腔频偏 Δf 与感性膜片耦合误差 ΔM。'
                  : filterFamily === 'planar_lpf'
                    ? '平面低通采用高低阻节/支节分布实现，无谐振腔调谐螺钉；可加载 HFSS/实测 .s2p 并在下方工作台执行多曲线对比与时域门控去夹具。'
                    : '直接从当前打开的 Ansys HFSS 窗口拉取 S2P 或导入矢网实测文件，自动执行端口相位去嵌与耦合矩阵提取，并在下方生成 Rev2 走线/缝隙/腔体物理修寸清单与 DXF/Gerber 改版文件。'}
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
              <button
                type="button"
                disabled={loading || pullingHfss}
                title={loading || pullingHfss ? '当前已有拉取或提取任务正在运行' : '从当前打开的 HFSS 窗口导出 S2P 并立即执行诊断'}
                onClick={() => void handlePullFromHfss('active_com')}
                className="rf-btn pri"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${pullingHfss ? 'animate-spin' : ''}`} />
                {pullingHfss ? '正在拉取 HFSS...' : '⚡ 一键同步当前 HFSS 结果'}
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="rf-btn acc"
                title="导入本地 .s2p 测量或仿真文件"
              >
                <Upload className="h-3.5 w-3.5" /> 导入本地 .s2p
              </button>
              <button
                type="button"
                disabled={loading || pullingHfss}
                title={loading || pullingHfss ? '当前已有拉取或提取任务正在运行' : '加载本地最近一次 HFSS 导出作业的 .s2p'}
                onClick={() => void handlePullFromHfss('latest_job')}
                className="rf-btn"
              >
                <History className="h-3.5 w-3.5" /> 最近 HFSS 作业
              </button>
              <button
                type="button"
                disabled={loading || !referenceMatrix}
                title={
                  loading
                    ? '当前正在执行提取，请稍候'
                    : !referenceMatrix
                      ? '请先在 ① 综合与拓扑生成理想耦合矩阵'
                      : '基于目标耦合矩阵生成合成失谐样本体验 CME 提取'
                }
                onClick={() => void handleGenerateSynthetic()}
                className="rf-btn ghost"
              >
                <Sparkles className="h-3.5 w-3.5" /> 合成样本体验
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex flex-col gap-1.5">
          {/* V4/V6 Convergence Banner + Mini-Map Toggle */}
          <div className={`rf-banner ${result.converged ? 'ok' : 'warn'} justify-between flex-wrap gap-2`}>
            <div className="flex items-center gap-2 flex-wrap">
              {result.converged ? (
                <CheckCircle2 className="h-4 w-4 shrink-0" />
              ) : (
                <AlertTriangle className="h-4 w-4 shrink-0" />
              )}
              <span>
                <b>{result.converged ? 'CME 已紧收敛' : 'CME 未紧收敛'}</b> · RMSE{' '}
                {result.passband_rmse_db.toFixed(3)} dB
                {elapsedMs !== null ? ` · ${elapsedMs.toFixed(0)} ms` : ''}
                {!result.converged && ' — 推荐行已默认取消勾选以防误调'}
              </span>
              {recomputedForGeom && (
                <span
                  className="rf-tag cy"
                  title="提取期间检测到 3D 滑块或几何参数变化，已保留本次耦合矩阵拟合结果并按最新几何重算螺钉差值"
                >
                  已按最新几何重算螺钉差值
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              <label className="inline-flex items-center gap-1 text-[10.5px] cursor-pointer" style={{ color: 'var(--t1)' }}>
                <input
                  type="checkbox"
                  checked={showMiniMap}
                  onChange={(e) => setShowMiniMap(e.target.checked)}
                  className="accent-cyan-400"
                />
                内嵌腔体热力图
              </label>
              <span className="rf-tag cy rf-mono">
                Port去嵌 {result.port_phase.port1_phase_deg.toFixed(1)}° /{' '}
                {result.port_phase.port2_phase_deg.toFixed(1)}°
              </span>
            </div>
          </div>

          {/* V7 Container-Aware 3-Column Bench Workbench: Draggable Hero Card | Fit Chart | Draggable/Collapsible Mini-Map */}
          <div
            ref={cmeBodyRef}
            className={`flex gap-1.5 items-stretch ${isCmeWide ? 'flex-row' : 'flex-col'}`}
          >
            {/* LEFT COLUMN: ISO Metric Pitch-Turn Hero Card + Radial RL Gauge + Screw Priority Queue ([C2]) */}
            {benchHeroStats && (
              <>
                <div
                  className="rf-panel p-2.5 gap-2 shrink-0"
                  style={isCmeWide ? { width: `${cmeLeftW}px` } : undefined}
                >
                <div className="flex items-center justify-between gap-2">
                  <b className="text-[11.5px]" style={{ color: 'var(--t0)' }}>
                    {filterFamily === 'coaxial_cavity'
                      ? '公制螺距「圈数 + mm」引导卡'
                      : filterFamily === 'waveguide_iris'
                        ? '波导腔长 / 膜片失谐诊断卡'
                        : filterFamily === 'siw_cavity'
                          ? 'SIW 腔体失谐与改版诊断卡'
                          : filterFamily === 'planar_lpf'
                            ? '平面低通失谐监测卡'
                            : '微带谐振线失谐诊断卡'}
                  </b>
                  <span className={`rf-tag rf-mono ${benchHeroStats.isConverged ? 'ok' : 'cy'}`}>
                    {loadedSourceKind === 'hfss_com'
                      ? 'HFSS 实时'
                      : loadedSourceKind === 's2p_file'
                        ? '实测 .s2p'
                        : loadedSourceKind === 'synth_noise'
                          ? '合成测试'
                          : '已加载 S2P'}{' '}
                    · RMSE {result.passband_rmse_db.toFixed(2)}dB
                  </span>
                </div>

                {benchSource !== 'vna_cat' && loadedSourceKind && benchSource !== loadedSourceKind && (
                  <div className="rf-banner info text-[10.5px] justify-between py-1">
                    <span>
                      已切换顶栏源为{' '}
                      <b>
                        {benchSource === 'hfss_com'
                          ? 'HFSS 实时拉取'
                          : benchSource === 's2p_file'
                            ? '本地 .s2p'
                            : '合成失谐测试'}
                      </b>
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        if (benchSource === 'hfss_com') void handlePullFromHfss('active_com')
                        else if (benchSource === 's2p_file') fileInputRef.current?.click()
                        else void handleGenerateSynthetic()
                      }}
                      className="rf-btn sm acc"
                    >
                      立即加载
                    </button>
                  </div>
                )}

                {/* Large-Font Hero Action Card */}
                <div
                  className="rounded-md border p-2.5 space-y-1"
                  style={{
                    borderColor: benchHeroStats.isConverged ? 'var(--ok-l)' : 'var(--ac-l)',
                    background: benchHeroStats.isConverged ? 'var(--ok-s)' : 'var(--ac-s)',
                  }}
                >
                  {benchHeroStats.isConverged || !benchHeroStats.hero ? (
                    <>
                      <div className="text-[14px] font-bold" style={{ color: 'var(--ok)' }}>
                        ✓ 全腔已达标收敛 (RL{' '}
                        {benchHeroStats.measuredRlDb !== null
                          ? benchHeroStats.measuredRlDb.toFixed(1)
                          : '--'}{' '}
                        dB ≥ {benchHeroStats.targetRl} dB)
                      </div>
                      <div className="rf-mono text-[10.5px]" style={{ color: 'var(--t1)' }}>
                        所有谐振腔失谐 |Δf| ≤ 0.50 MHz · 平均 Qu{' '}
                        {result.mean_unloaded_q ? result.mean_unloaded_q.toFixed(0) : '∞'}
                      </div>
                    </>
                  ) : (
                    (() => {
                      const h = benchHeroStats.hero
                      const dMm = h.deltaMm
                      const isLimit =
                        isCoaxFamily &&
                        (h.screw_limit_hit === 'max_depth' || h.screw_limit_hit === 'min_depth')
                      const isTiny = isCoaxFamily && dMm != null && Math.abs(dMm) < 0.005
                      const dfSigned = `${h.delta_freq_mhz >= 0 ? '+' : ''}${h.delta_freq_mhz.toFixed(1)} MHz`
                      const nonCoaxHint =
                        filterFamily === 'waveguide_iris'
                          ? h.delta_freq_mhz > 0
                            ? '频偏偏高 → 加长波导谐振腔长 / 微调膜片窗口'
                            : '频偏偏低 → 缩短波导谐振腔长 / 微调膜片窗口'
                          : filterFamily === 'siw_cavity'
                            ? h.delta_freq_mhz > 0
                              ? '频偏偏高 → 加大 SIW 腔体尺寸'
                              : '频偏偏低 → 缩小 SIW 腔体尺寸'
                            : filterFamily === 'planar_lpf'
                              ? '非谐振低通拓扑 → 建议在阶段 ③ 宽带 ASM 修正节长/支节'
                              : h.delta_freq_mhz > 0
                                ? '频偏偏高 → 加长微带谐振线 / 调整耦合缝隙'
                                : '频偏偏低 → 缩短微带谐振线 / 调整耦合缝隙'
                      return (
                        <>
                          <div className="text-[10.5px]" style={{ color: 'var(--t2)' }}>
                            {isCoaxFamily ? '最高优先级动作' : '最大频偏诊断项'} · 目标 RL ≥{' '}
                            <b>{benchHeroStats.targetRl} dB</b>
                          </div>
                          <div className="text-[16px] font-bold leading-snug" style={{ color: 'var(--t0)' }}>
                            {!isCoaxFamily ? (
                              <span>
                                {h.label} 失谐{' '}
                                <span style={{ color: h.delta_freq_mhz >= 0 ? 'var(--ac)' : 'var(--wa)' }}>
                                  Δf = {dfSigned}
                                </span>
                              </span>
                            ) : isLimit ? (
                              <span style={{ color: 'var(--er)' }}>
                                ⚠ {h.label}{' '}
                                {h.screw_limit_hit === 'max_depth' ? '已触及行程上限' : '已退至行程下限'}
                              </span>
                            ) : dMm == null || h.turns == null ? (
                              <span>
                                {h.label} 失谐 Δf = {dfSigned}
                              </span>
                            ) : isTiny ? (
                              <span>
                                {h.label} 微调 (&lt;0.01mm)
                              </span>
                            ) : (
                              <>
                                {dMm >= 0 ? '↻ 顺时针旋入' : '↺ 逆时针旋出'} {h.label}{' '}
                                <span style={{ color: 'var(--ac)' }}>{h.turns.toFixed(2)} 圈</span>
                              </>
                            )}
                          </div>
                          {isCoaxFamily ? (
                            <div className="rf-mono text-[10.5px]" style={{ color: 'var(--t1)' }}>
                              {dMm != null && (
                                <>
                                  ≈ <b>{dMm >= 0 ? '+' : ''}{dMm.toFixed(2)} mm</b> ·{' '}
                                </>
                              )}
                              规格 {h.iso.label} · 失谐 {h.delta_freq_mhz >= 0 ? '+' : ''}
                              {h.delta_freq_mhz.toFixed(2)} MHz
                            </div>
                          ) : (
                            <div className="text-[10.5px] leading-snug" style={{ color: 'var(--t1)' }}>
                              {nonCoaxHint}
                            </div>
                          )}
                          {isCoaxFamily &&
                            h.current_screw_depth_mm != null &&
                            h.recommended_screw_depth_mm != null && (
                              <div
                                className="rf-mono text-[10px]"
                                style={{
                                  color: h.postClr != null && h.postClr < 0.7 ? 'var(--er)' : 'var(--ok)',
                                }}
                              >
                                深度 {h.current_screw_depth_mm.toFixed(2)} →{' '}
                                {h.recommended_screw_depth_mm.toFixed(2)} mm
                                {h.postClr != null
                                  ? ` · 写后顶隙 ${h.postClr.toFixed(2)} mm (${h.postClr < 0.7 ? '⚠ <0.70' : '✓ 安全'})`
                                  : ''}
                              </div>
                            )}
                        </>
                      )
                    })()
                  )}
                </div>

                {/* Radial Semicircle RL Gauge SVG */}
                <CmeRlGaugeSvg
                  measuredRlDb={benchHeroStats.measuredRlDb}
                  targetRl={benchHeroStats.targetRl}
                />

                {/* Quick Actions */}
                <div className="flex items-center gap-1.5">
                  {isCoaxFamily && (
                    <button
                      type="button"
                      disabled={selectedCavities.length === 0}
                      title={
                        selectedCavities.length === 0
                          ? '请先在右侧诊断表或热力图中勾选至少 1 个需要回写的谐振腔'
                          : `打开预览弹窗，将选中的 ${selectedCavities.length} 个腔体推荐螺钉深度回写至 ② 窗与螺钉`
                      }
                      onClick={() => setApplyModalOpen(true)}
                      className="rf-btn sm pri flex-1"
                    >
                      <ArrowDownToLine className="w-3 h-3" />
                      回写勾选 ({selectedCavities.length} 腔)
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={loading || pullingHfss}
                    onClick={() => void handlePullFromHfss('active_com')}
                    className={`rf-btn sm acc ${!isCoaxFamily ? 'flex-1' : ''}`}
                    title={
                      loading || pullingHfss
                        ? '当前已有提取或拉取任务正在执行'
                        : '从当前打开的 HFSS 重新拉取最新 S2P'
                    }
                  >
                    <RefreshCw className={`w-3 h-3 ${pullingHfss ? 'animate-spin' : ''}`} />
                    重拉 HFSS
                  </button>
                </div>

                {/* Heterogeneous Screw / Resonator Detuning Priority Queue */}
                <div className="text-[10.5px] font-semibold" style={{ color: 'var(--t2)' }}>
                  {filterFamily === 'coaxial_cavity'
                    ? '异质螺钉待调优先级队列 (按 |Δf| 排序)'
                    : filterFamily === 'waveguide_iris'
                      ? '波导谐振腔失谐优先级队列 (按 |Δf| 排序 · 腔长/膜片修正)'
                      : filterFamily === 'siw_cavity'
                        ? 'SIW 腔体失谐优先级队列 (按 |Δf| 排序 · 无螺钉修寸)'
                        : filterFamily === 'planar_lpf'
                          ? '低通频响失谐监测队列 (非谐振拓扑)'
                          : '微带谐振线失谐优先级队列 (按 |Δf| 排序 · 无螺钉修寸)'}
                </div>
                <div className="space-y-1">
                  {benchHeroStats.queue.map((item) => {
                    const isHov = hoveredResonatorIdx === item.index
                    const dMm = item.deltaMm
                    const isCoax = cavityConfig.filterKind === 'coaxial_cavity'
                    return (
                      <button
                        key={`prio-${item.index}`}
                        type="button"
                        onMouseEnter={() => setHoveredResonatorIdx(item.index)}
                        onMouseLeave={() => setHoveredResonatorIdx(null)}
                        onClick={() => {
                          if (!isCoax || item.recommended_screw_depth_mm == null) return
                          setSelectedCavities((prev) =>
                            prev.includes(item.index)
                              ? prev.filter((x) => x !== item.index)
                              : [...prev, item.index],
                          )
                        }}
                        className="w-full flex items-center justify-between px-2 py-1 rounded rf-mono text-[10px] transition cursor-pointer"
                        style={{
                          background: 'var(--s0)',
                          border: `1px solid ${
                            isHov ? 'var(--ac)' : item.ok ? 'var(--ok-l)' : 'var(--ln)'
                          }`,
                        }}
                      >
                        <span>
                          <b style={{ color: 'var(--t0)' }}>{item.label}</b>{' '}
                          {isCoax && <small style={{ color: 'var(--t3)' }}>({item.iso.label})</small>}
                        </span>
                        <span style={{ color: item.ok ? 'var(--ok)' : 'var(--t1)' }}>
                          {item.ok ? (
                            '✓ 已对准'
                          ) : !isCoax ? (
                            `${item.delta_freq_mhz >= 0 ? '+' : ''}${item.delta_freq_mhz.toFixed(1)}MHz`
                          ) : item.screw_limit_hit === 'max_depth' ? (
                            <span style={{ color: 'var(--er)' }}>⚠ 行程上限</span>
                          ) : item.screw_limit_hit === 'min_depth' ? (
                            <span style={{ color: 'var(--wa)' }}>⚠ 行程下限</span>
                          ) : dMm != null && item.turns != null ? (
                            Math.abs(dMm) < 0.005 ? (
                              '微调 <0.01mm'
                            ) : (
                              `${dMm >= 0 ? '↻旋入' : '↺旋出'} ${item.turns.toFixed(2)}圈 (${dMm >= 0 ? '+' : ''}${dMm.toFixed(2)}mm)`
                            )
                          ) : (
                            `${item.delta_freq_mhz >= 0 ? '+' : ''}${item.delta_freq_mhz.toFixed(1)}MHz`
                          )}
                        </span>
                      </button>
                    )
                  })}
                  {benchHeroStats.topCoupling && (
                    <div
                      className="flex flex-col gap-0.5 px-2 py-1 rounded rf-mono text-[10px]"
                      style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span>
                          <b style={{ color: 'var(--t0)' }}>最大耦合误差 {benchHeroStats.topCoupling.label}</b>
                        </span>
                        <span
                          style={{
                            color:
                              benchHeroStats.topCoupling.error_pct != null &&
                              Math.abs(benchHeroStats.topCoupling.error_pct) <= 3
                                ? 'var(--ok)'
                                : 'var(--wa)',
                          }}
                        >
                          {benchHeroStats.topCoupling.error_pct != null
                            ? `${benchHeroStats.topCoupling.error_pct >= 0 ? '+' : ''}${benchHeroStats.topCoupling.error_pct.toFixed(1)}%`
                            : `${benchHeroStats.topCoupling.delta_value >= 0 ? '+' : ''}${benchHeroStats.topCoupling.delta_value.toFixed(4)}`}
                        </span>
                      </div>
                      {benchHeroStats.topCoupling.tuning_hint && (
                        <div className="font-sans text-[10px]" style={{ color: 'var(--ac-tx)' }}>
                          {benchHeroStats.topCoupling.physical_param
                            ? `[${benchHeroStats.topCoupling.physical_param}] `
                            : ''}
                          {benchHeroStats.topCoupling.tuning_hint}
                        </div>
                      )}
                    </div>
                  )}
                </div>
                </div>
                {isCmeWide && (
                  <SplitResizer
                    direction="horizontal"
                    onResize={adjustCmeLeftW}
                    onReset={resetCmeLeftW}
                    title="拖拽调整左侧引导卡宽度（双击重置）"
                  />
                )}
              </>
            )}

            {/* RIGHT COLUMN: Fit Chart + Draggable/Collapsible Embedded Folded Cavity Detuning Mini-Map + Bars + Write-Back Table */}
            <div className="flex-1 flex flex-col gap-1.5 min-w-0">
              {/* Top Row: Fit Chart + Draggable & Collapsible Embedded Cavity Detuning Mini-Map */}
              <div
                ref={cmeTopRowRef}
                className={`flex gap-1.5 items-stretch ${isCmeTopWide ? 'flex-row' : 'flex-col'}`}
              >
                <div className="rf-panel h-[230px] flex-1 min-w-0">
                  <div className="rf-ph">
                    <b>通带拟合 (实测 vs CME 重构)</b>
                    <div className="flex-1" />
                    <span className="rf-mono text-[10px] truncate" style={{ color: 'var(--t3)' }}>
                      {sourceLabel}
                    </span>
                  </div>
                  <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
                    <EChartBox option={overlayOption} className="h-full w-full" />
                  </div>
                </div>

                {showMiniMap ? (
                  <>
                    {isCmeTopWide && (
                      <SplitResizer
                        direction="horizontal"
                        invert
                        onResize={adjustCmeMapW}
                        onReset={resetCmeMapW}
                        title="拖拽调整最右侧腔体失谐热力图宽度（双击重置）"
                      />
                    )}
                    <div
                      className="rf-panel h-[230px] shrink-0"
                      style={isCmeTopWide ? { width: `${cmeMapW}px` } : undefined}
                    >
                      <div className="rf-ph">
                        <b className="truncate">腔体失谐热力图</b>
                        <div className="flex-1" />
                        <button
                          type="button"
                          onClick={() => setShowMiniMap(false)}
                          className="rf-btn sm icon ghost shrink-0"
                          title="收起腔体失谐热力图栏（收起后可随时从右边缘拉出）"
                          aria-label="收起腔体失谐热力图"
                        >
                          <PanelRightClose className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    <div
                      className="flex-1 min-h-0 flex items-center justify-center p-1.5"
                      style={{ background: 'var(--s0)' }}
                    >
                      <CavityDetuningMiniMap
                        detunings={result.resonator_detunings}
                        topology={result.extracted_matrix?.topology || goldenResult?.topology || spec.topology}
                        selectable={isCoaxFamily}
                        hoveredResonatorIdx={hoveredResonatorIdx}
                        selectedCavities={selectedCavities}
                        onHoverResonator={setHoveredResonatorIdx}
                        onToggleCavity={(idx) =>
                          setSelectedCavities((prev) =>
                            prev.includes(idx) ? prev.filter((k) => k !== idx) : [...prev, idx],
                          )
                        }
                      />
                    </div>
                  </div>
                  </>
                ) : (
                  isCmeTopWide && (
                    <button
                      type="button"
                      onClick={() => setShowMiniMap(true)}
                      className="rf-collapsed-rail h-[230px] rounded-[7px]"
                      style={{ border: '1px solid var(--ln)' }}
                      title="点击拉出最右侧腔体失谐热力图"
                    >
                      <PanelRightOpen className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
                      <span className="vlabel">腔体热力图</span>
                    </button>
                  )
                )}
              </div>

              {/* Δf & ΔM Diagnostic Bar Charts */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-1.5">
                <div className="rf-panel h-[155px]">
                  <div className="rf-ph">
                    <b>逐腔失谐 Δf (MHz)</b>
                  </div>
                  <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
                    <EChartBox option={detuningBarOption} className="h-full w-full" />
                  </div>
                </div>
                {result.coupling_errors.length > 0 && (
                  <div className="rf-panel h-[155px]">
                    <div className="rf-ph">
                      <b>耦合系数相对误差 ΔM (%)</b>
                    </div>
                    <div className="flex-1 min-h-0 p-1" style={{ background: 'var(--s0)' }}>
                      <EChartBox option={couplingBarOption} className="h-full w-full" />
                    </div>
                  </div>
                )}
              </div>

              {/* Coaxial Physical Coupling Error Hints (Wave 2 tap_h / iris_w / post_spacing deltas) */}
              {isCoaxFamily &&
                result.coupling_errors.some((ce) => Boolean(ce.tuning_hint)) && (
                  <div className="rf-panel">
                    <div className="rf-ph">
                      <b>耦合误差物理修寸建议 (窗口 / 抽头 / 杆距)</b>
                      <div className="flex-1" />
                      <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
                        基于当前 3D 几何一阶灵敏度估算
                      </span>
                    </div>
                    <div className="p-2 grid grid-cols-1 md:grid-cols-2 gap-1.5 text-[10.5px]">
                      {result.coupling_errors
                        .filter((ce) => Boolean(ce.tuning_hint))
                        .map((ce) => {
                          const inTol =
                            ce.error_pct != null ? Math.abs(ce.error_pct) <= 3 : Math.abs(ce.delta_value) <= 0.01
                          return (
                            <div
                              key={`ce-hint-${ce.row}-${ce.col}`}
                              className="flex items-center justify-between gap-2 px-2 py-1 rounded"
                              style={{
                                background: 'var(--s0)',
                                border: `1px solid ${inTol ? 'var(--ok-l)' : 'var(--ln)'}`,
                              }}
                            >
                              <span className="rf-mono font-semibold shrink-0" style={{ color: 'var(--t0)' }}>
                                {ce.label}
                                {ce.physical_param ? (
                                  <small className="ml-1 font-normal" style={{ color: 'var(--t3)' }}>
                                    ({ce.physical_param})
                                  </small>
                                ) : null}
                              </span>
                              <span
                                className="truncate"
                                style={{ color: inTol ? 'var(--ok)' : 'var(--ac-tx)' }}
                              >
                                {ce.tuning_hint}
                              </span>
                              <span className="rf-mono text-[10px] shrink-0" style={{ color: 'var(--t2)' }}>
                                {ce.error_pct != null
                                  ? `${ce.error_pct >= 0 ? '+' : ''}${ce.error_pct.toFixed(1)}%`
                                  : `${ce.delta_value >= 0 ? '+' : ''}${ce.delta_value.toFixed(3)}`}
                              </span>
                            </div>
                          )
                        })}
                    </div>
                  </div>
                )}

              {/* V4/V6 Diagnostic Table Panel (.rf-panel + .rf-tbl) */}
              <div className="rf-panel">
            <div className="rf-ph">
              <b>
                {filterFamily === 'coaxial_cavity'
                  ? '诊断表 · 当前螺钉 → 推荐螺钉（含公制圈数换算）'
                  : filterFamily === 'waveguide_iris'
                    ? '诊断表 · 波导腔体失谐 Δf 与腔长/膜片修正建议'
                    : filterFamily === 'siw_cavity'
                      ? '诊断表 · SIW 腔体频偏 Δf 与无螺钉改版修寸建议'
                      : filterFamily === 'planar_lpf'
                        ? '诊断表 · 平面低通频偏参考（非谐振结构）'
                        : '诊断表 · 微带谐振器频偏 Δf 与无螺钉改版修寸建议'}
              </b>
              <span className="text-[10.5px]" style={{ color: 'var(--t3)' }}>
                {filterFamily === 'coaxial_cavity'
                  ? '悬停行 ⇄ 3D 腔体 ⇄ 螺钉刻度'
                  : filterFamily === 'waveguide_iris'
                    ? '结合各腔 Δf 与耦合误差 ΔM 调整波导腔长及膜片窗宽'
                    : filterFamily === 'planar_lpf'
                      ? '请使用阶段 ③ 宽带 ASM 修正低通高低阻节/支节尺寸'
                      : '请结合下方 Rev2 平面/SIW 改版修寸卡生成精确 µm 级修改量'}
              </span>
              <div className="flex-1" />
              {filterFamily === 'coaxial_cavity' &&
                result.resonator_detunings[0]?.screw_sensitivity_mhz_per_mm != null && (
                  <span className="rf-tag cy rf-mono">
                    ≈ {result.resonator_detunings[0].screw_sensitivity_mhz_per_mm.toFixed(1)} MHz/mm
                  </span>
                )}
            </div>

            <div className="overflow-x-auto">
              <table className={`rf-tbl ${isCoaxFamily ? 'min-w-[780px]' : 'min-w-[560px]'}`}>
                <thead>
                  <tr>
                    {isCoaxFamily && (
                      <th className="w-7">
                        <input
                          type="checkbox"
                          checked={allSelectableChecked}
                          onChange={(e) =>
                            setSelectedCavities(e.target.checked ? selectableIndices : [])
                          }
                          className="accent-cyan-500 cursor-pointer"
                          title="全选 / 取消全选可回写腔体"
                        />
                      </th>
                    )}
                    <th>{isCoaxFamily || filterFamily === 'waveguide_iris' || filterFamily === 'siw_cavity' ? '腔' : '谐振器'}</th>
                    <th className="n">理想 Mii</th>
                    <th className="n">提取 Mii</th>
                    <th className="n">Δf (MHz)</th>
                    <th className="n">Qu</th>
                    {isCoaxFamily && (
                      <>
                        <th className="n">当前 (mm)</th>
                        <th className="n">推荐 (mm)</th>
                      </>
                    )}
                    <th>
                      {filterFamily === 'coaxial_cavity'
                        ? '调谐建议（公制圈数 + mm）'
                        : filterFamily === 'waveguide_iris'
                          ? '波导腔长 / 膜片修正方向'
                          : '无螺钉物理改版方向'}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {result.resonator_detunings.map((d) => {
                    const isCoax = isCoaxFamily
                    const ok = Math.abs(d.delta_freq_mhz) <= 0.5
                    const hasMm = d.recommended_screw_delta_mm != null && d.recommended_screw_depth_mm != null
                    const deltaMm = d.recommended_screw_delta_mm ?? 0
                    const targetMm = d.recommended_screw_depth_mm ?? 0
                    const curMm = d.current_screw_depth_mm
                    const checked = selectedCavities.includes(d.index)
                    const isHovered = hoveredResonatorIdx === d.index
                    const cavDiamMm =
                      cavityConfig.tuningScrewDiametersByCavity?.[d.index] ??
                      cavityConfig.tuningScrewDiameterMm
                    const iso = resolveIsoPitchMm(cavDiamMm)
                    const absTurns = Math.abs(deltaMm) / iso.pitchMm
                    return (
                      <tr
                        key={d.label}
                        onMouseEnter={() => setHoveredResonatorIdx(d.index)}
                        onMouseLeave={() => setHoveredResonatorIdx(null)}
                        className={`${isHovered ? 'hl' : ''} ${isCoax && !checked && hasMm ? 'opacity-65' : ''}`}
                      >
                        {isCoax && (
                          <td>
                            <input
                              type="checkbox"
                              disabled={!hasMm}
                              checked={checked}
                              title={!hasMm ? '当前腔体无可用螺钉深度建议' : '勾选/取消勾选参与回写'}
                              onChange={(e) => {
                                setSelectedCavities((prev) =>
                                  e.target.checked
                                    ? [...prev, d.index]
                                    : prev.filter((x) => x !== d.index),
                                )
                              }}
                              className="accent-cyan-500 cursor-pointer disabled:opacity-30"
                            />
                          </td>
                        )}
                        <td className="font-semibold" style={{ color: 'var(--t0)' }}>
                          {d.label}
                        </td>
                        <td className="n" style={{ color: 'var(--t3)' }}>
                          {d.ideal_mii.toFixed(4)}
                        </td>
                        <td className="n" style={{ color: 'var(--t1)' }}>
                          {d.extracted_mii.toFixed(4)}
                        </td>
                        <td
                          className="n font-semibold"
                          style={{
                            color: ok ? 'var(--ok)' : Math.abs(d.delta_freq_mhz) <= 5 ? 'var(--wa)' : 'var(--er)',
                          }}
                        >
                          {d.delta_freq_mhz >= 0 ? '+' : ''}
                          {d.delta_freq_mhz.toFixed(2)}
                        </td>
                        <td className="n" style={{ color: 'var(--t2)' }}>
                          {d.estimated_qu ? d.estimated_qu.toFixed(0) : '∞'}
                        </td>
                        {isCoax && (
                          <>
                            <td className="n" style={{ color: 'var(--t2)' }}>
                              {curMm != null ? curMm.toFixed(3) : '—'}
                            </td>
                            <td className="n font-semibold" style={{ color: 'var(--ac-tx)' }}>
                              {!hasMm
                                ? '—'
                                : ok
                                  ? `${targetMm.toFixed(3)}`
                                  : `${targetMm.toFixed(3)} (${deltaMm >= 0 ? '+' : ''}${deltaMm.toFixed(2)})`}
                            </td>
                          </>
                        )}
                        <td className="text-[11px] rf-mono">
                          {ok ? (
                            <span className="font-sans" style={{ color: 'var(--ok)' }}>✓ 已对准</span>
                          ) : !isCoax ? (
                            <span className="font-sans" style={{ color: d.delta_freq_mhz > 0 ? 'var(--ac)' : 'var(--wa)' }}>
                              {filterFamily === 'waveguide_iris'
                                ? d.delta_freq_mhz > 0
                                  ? '频偏偏高 → 加长波导腔体长度 / 调整膜片窗口'
                                  : '频偏偏低 → 缩短波导腔体长度 / 调整膜片窗口'
                                : filterFamily === 'siw_cavity'
                                  ? d.delta_freq_mhz > 0
                                    ? '频偏偏高 → 加大 SIW 腔体尺寸'
                                    : '频偏偏低 → 缩小 SIW 腔体尺寸'
                                  : filterFamily === 'planar_lpf'
                                    ? '平面低通非谐振结构 → 请通过阶段 ③ 宽带 ASM 修正节长/支节'
                                    : d.delta_freq_mhz > 0
                                      ? '频偏偏高 → 加长微带谐振线'
                                      : '频偏偏低 → 缩短微带谐振线'}
                            </span>
                          ) : d.screw_limit_hit === 'max_depth' ? (
                            <span className="font-sans" style={{ color: 'var(--er)' }}>
                              达最大行程（偏高 {Math.abs(d.remaining_freq_mhz ?? 0).toFixed(0)} MHz，需加长杆）
                            </span>
                          ) : d.screw_limit_hit === 'min_depth' ? (
                            <span className="font-sans" style={{ color: 'var(--wa)' }}>
                              退至下限（偏低 {Math.abs(d.remaining_freq_mhz ?? 0).toFixed(0)} MHz，需缩短杆）
                            </span>
                          ) : hasMm && Math.abs(deltaMm) < 0.005 ? (
                            <span className="font-sans" style={{ color: 'var(--t2)' }}>
                              已接近目标（微调 &lt;0.01 mm · {iso.label}）
                            </span>
                          ) : (hasMm ? deltaMm >= 0 : d.delta_freq_mhz > 0) ? (
                            <span style={{ color: 'var(--t1)' }}>
                              顺时针旋入{' '}
                              <b style={{ color: 'var(--ac)' }}>
                                {hasMm ? `${absTurns.toFixed(2)} 圈` : '螺钉'}
                              </b>
                              {hasMm ? ` (${Math.abs(deltaMm).toFixed(2)} mm · ${iso.label})` : ''}
                            </span>
                          ) : (
                            <span style={{ color: 'var(--t1)' }}>
                              逆时针旋出{' '}
                              <b style={{ color: 'var(--wa)' }}>
                                {hasMm ? `${absTurns.toFixed(2)} 圈` : '螺钉'}
                              </b>
                              {hasMm ? ` (${Math.abs(deltaMm).toFixed(2)} mm · ${iso.label})` : ''}
                            </span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
            </div>
          </div>
        </div>
      )}

      {/* Multi-Trace S2P Compare Workbench & VNA Time-Domain Gating */}
      <MultiTraceAndGatingCard />
      {/* Wideband Dispersive CME + Planar/Waveguide Rev2 Trim Guidance + Batch S2P Overlay */}
      <PlanarTrimRevisionCard />
      </div>

      {/* Docked flex-none Write-Back Footer (outside overflow-y-auto so .rf-panel overflow:hidden never breaks stickiness) */}
      {result && isCoaxFamily && selectableIndices.length > 0 && (
        <div
          className="rf-pnf flex-none justify-between z-20"
          style={{
            background: 'var(--s2)',
            borderTop: '1px solid var(--ln2)',
          }}
        >
          <span className="text-[11px] min-w-0 truncate" style={{ color: 'var(--t2)' }}>
            已选 {selectedCavities.length}/{selectableIndices.length} 腔 · 回写至 ② 窗与螺钉后可直接同步 HFSS 求解
          </span>
          <button
            type="button"
            disabled={selectedCavities.length === 0}
            onClick={() => setApplyModalOpen(true)}
            className="rf-btn pri shrink-0"
            title={
              selectedCavities.length === 0
                ? '请先在诊断表或热力图中勾选至少 1 个需要回写的谐振腔'
                : '将勾选腔体的推荐螺钉深度一键回写至 ② 窗与螺钉 3D 模型并可选同步至 HFSS'
            }
          >
            <Zap className="h-3.5 w-3.5 fill-current" />
            一键回写并同步 ({selectedCavities.length})
          </button>
        </div>
      )}

      {/* 1-Click CME -> 3D / HFSS Write-Back Preview Modal (V7 Semantic Tokens) */}
      <ScrewWriteBackModal
        open={applyModalOpen}
        converged={Boolean(result?.converged)}
        isRefMatrixSymmetric={isRefMatrixSymmetric}
        applySymmetric={applySymmetric && isRefMatrixSymmetric}
        onApplySymmetricChange={(v) => setApplySymmetric(isRefMatrixSymmetric ? v : false)}
        applyPostAction={applyPostAction}
        onApplyPostActionChange={setApplyPostAction}
        rows={writeBackPreview}
        minSafeClearanceMm={cavityConfig.postStyle === 'hollow_post' ? 0.2 : 0.7}
        onClose={() => setApplyModalOpen(false)}
        onConfirm={handleConfirmApplyScrews}
      />
    </div>
  )
}
