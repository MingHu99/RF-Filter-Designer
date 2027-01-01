import {
  type Dispatch,
  type SetStateAction,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react'
import { getJsonEnvelope, postJsonEnvelope } from '../../lib/apiClient'
import { computeMatrixSignature } from '../../lib/requestEpoch'
import { useFilterStore } from '../../store/useFilterStore'
import type {
  CavityDesignConfig,
  EmLiveTuneOverrides,
  FilterWorkbenchState,
} from '../../store/filterStore/types'
import type {
  CmeResponseData,
  CouplingMatrixResult,
  FilterSpec,
} from '../../types/filter'
import {
  buildCmeCavityGeometry,
  matricesNearlyEqual,
  recomputeCmeDeltasForLatestGeometry,
} from './cmeHelpers'

export interface UseCmeExtractionParams {
  currentProjectId: string | null
  spec: FilterSpec
  goldenResult: CouplingMatrixResult | null
  activeMatrix: number[][] | null
  cavityConfig: CavityDesignConfig
  emSmData: Record<string, unknown> | null
  emLiveTuneOverrides: EmLiveTuneOverrides
  s2pText: string
  result: CmeResponseData | null
  setBenchSource: FilterWorkbenchState['setBenchSource']
  setCmeRecommendedDepths: FilterWorkbenchState['setCmeRecommendedDepths']
  setCmeState: FilterWorkbenchState['setCmeState']
  clearStageStale: FilterWorkbenchState['clearStageStale']
  notify: FilterWorkbenchState['notify']
  removePhase: boolean
  fitLoss: 'uniform' | 'nonuniform' | 'none'
  useGoldenGuide: boolean
  allowCornerParasitics: boolean
  smoothWindow: number
  autoExtractOnUpload: boolean
  detunePct: number
  synthQu: number
  noiseDb: number
  setApplyModalOpen: (open: boolean) => void
}

export interface UseCmeExtractionResult {
  loading: boolean
  pullingHfss: boolean
  err: string | null
  setErr: Dispatch<SetStateAction<string | null>>
  warnings: string[]
  elapsedMs: number | null
  recomputedForGeom: boolean
  selectedCavities: number[]
  setSelectedCavities: Dispatch<SetStateAction<number[]>>
  loadedSourceKind: 'hfss_com' | 's2p_file' | 'synth_noise' | null
  handleFileUpload: (e: React.ChangeEvent<HTMLInputElement>) => void
  handlePullFromHfss: (mode: 'active_com' | 'latest_job') => Promise<void>
  handleGenerateSynthetic: () => Promise<void>
  cancelExtract: () => void
  runExtract: (overrideText?: string) => Promise<void>
}

/**
 * Stateful S2P extraction workflow for the CME diagnostics panel:
 * upload / HFSS pull / synthetic test source loading, abortable extraction requests,
 * live geometry re-computation and derived screw recommendation propagation.
 */
export function useCmeExtraction(params: UseCmeExtractionParams): UseCmeExtractionResult {
  const {
    currentProjectId,
    spec,
    goldenResult,
    activeMatrix,
    cavityConfig,
    emSmData,
    emLiveTuneOverrides,
    s2pText,
    result,
    setBenchSource,
    setCmeRecommendedDepths,
    setCmeState,
    clearStageStale,
    notify,
    removePhase,
    fitLoss,
    useGoldenGuide,
    allowCornerParasitics,
    smoothWindow,
    autoExtractOnUpload,
    detunePct,
    synthQu,
    noiseDb,
    setApplyModalOpen,
  } = params

  const extractAbortRef = useRef<AbortController | null>(null)
  const hfssPullAbortRef = useRef<AbortController | null>(null)
  const synthAbortRef = useRef<AbortController | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [pullingHfss, setPullingHfss] = useState<boolean>(false)
  const [err, setErr] = useState<string | null>(null)
  const [warnings, setWarnings] = useState<string[]>([])
  const [elapsedMs, setElapsedMs] = useState<number | null>(null)
  const [recomputedForGeom, setRecomputedForGeom] = useState<boolean>(false)
  const [selectedCavities, setSelectedCavities] = useState<number[]>([])
  const [loadedSourceKind, setLoadedSourceKind] = useState<
    'hfss_com' | 's2p_file' | 'synth_noise' | null
  >(null)
  const extractReqIdRef = useRef<number>(0)
  const hfssPullEpochRef = useRef<number>(0)
  const synthEpochRef = useRef<number>(0)
  const readEpochRef = useRef<number>(0)
  const fileReaderRef = useRef<FileReader | null>(null)
  const isCmeVisible = useFilterStore((s) => s.activeTab === 'cme' || s.coTuneSplitOpen)

  const cancelPendingFileRead = () => {
    readEpochRef.current += 1
    const reader = fileReaderRef.current
    fileReaderRef.current = null
    if (reader) {
      reader.onload = null
      reader.onerror = null
      try {
        reader.abort()
      } catch {
        // FileReader may already be DONE; epoch invalidation above still guards late callbacks.
      }
    }
  }

  const abortSourceRequests = () => {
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
  }

  const setS2pText = (next: string) => setCmeState({ s2pText: next })
  const setSourceLabel = (next: string) => setCmeState({ sourceLabel: next })
  const setResult = (next: CmeResponseData | null) =>
    setCmeState({ result: next as unknown as Record<string, unknown> | null })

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

  // P1-7: Live-recompute CME screw deltas, turns, ceramic limits & detunings when sliders or matrix change
  const currentResultTaskId = result?.task_id ?? null
  useEffect(() => {
    if (!isCmeVisible) return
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
    // 100ms trailing debounce: coalesce slider drag ticks and read the latest store state at fire time.
    const timer = window.setTimeout(() => {
      const raw = rawExtractedResultRef.current
      if (!raw || !isCmeVisible) return
      const fireState = useFilterStore.getState()
      const fireResult = (fireState.cmeResultData as CmeResponseData | null) ?? null
      if (!fireResult || fireResult.task_id !== raw.task_id) return
      if (appliedLiveSigRef.current === liveSig) return
      appliedLiveSigRef.current = liveSig
      const extMat = raw.extracted_matrix?.matrix ?? null
      let targetMatrixOverride: number[][] | null = null
      if (refMatSig !== rawRefMatSigRef.current && fireState.goldenResult?.matrix) {
        targetMatrixOverride = fireState.goldenResult.matrix
      } else if (
        activeMatSig !== rawActiveMatSigRef.current &&
        fireState.activeMatrix &&
        !matricesNearlyEqual(fireState.activeMatrix, extMat)
      ) {
        targetMatrixOverride = fireState.activeMatrix
      }
      const recomputed = recomputeCmeDeltasForLatestGeometry(raw, fireState, {
        targetMatrixOverride,
      })
      setCmeState({ result: recomputed as unknown as Record<string, unknown> })
      setRecomputedForGeom(
        fireState.cavityConfig.filterKind === 'coaxial_cavity' || targetMatrixOverride !== null,
      )
      const recMap: Record<number, number> = {}
      for (const d of recomputed.resonator_detunings) {
        if (d.recommended_screw_depth_mm != null) {
          recMap[d.index] = d.recommended_screw_depth_mm
        }
      }
      setCmeRecommendedDepths(recMap)
    }, 100)
    return () => window.clearTimeout(timer)
  }, [
    geomSig,
    matrixSig,
    refMatSig,
    activeMatSig,
    emSmData,
    loading,
    currentResultTaskId,
    isCmeVisible,
    setCmeState,
    setCmeRecommendedDepths,
  ])

  // Abort in-flight HFSS pull / synthetic-s2p / CME extraction whenever project or core spec changes
  useEffect(() => {
    if (prevProjectSpecSigRef.current === projectSpecSig) return
    prevProjectSpecSigRef.current = projectSpecSig
    cancelPendingFileRead()
    abortSourceRequests()
    setSelectedCavities([])
    setApplyModalOpen(false)
    setCmeRecommendedDepths({})
    setCmeState({ result: null })
  }, [projectSpecSig, setCmeRecommendedDepths, setCmeState])

  useEffect(() => {
    return () => {
      cancelPendingFileRead()
      abortSourceRequests()
    }
  }, [])

  // Closing / leaving the CME panel cancels pending file reads and in-flight extraction requests.
  useEffect(() => {
    if (isCmeVisible) return
    cancelPendingFileRead()
    abortSourceRequests()
  }, [isCmeVisible])

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    e.target.value = ''
    // Immediately abort in-flight extraction/pull/synthetic requests and invalidate late callbacks,
    // so a large first file can never overwrite a smaller later upload (or stale extraction results).
    abortSourceRequests()
    cancelPendingFileRead()
    const readEpoch = readEpochRef.current
    const reader = new FileReader()
    fileReaderRef.current = reader
    reader.onload = () => {
      if (readEpoch !== readEpochRef.current) return
      if (fileReaderRef.current === reader) fileReaderRef.current = null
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
    reader.onerror = () => {
      if (readEpoch !== readEpochRef.current) return
      if (fileReaderRef.current === reader) fileReaderRef.current = null
      const msg = `读取 .s2p 文件失败: ${file.name}`
      setErr(msg)
      notify('error', '读取 .s2p 文件失败', file.name)
    }
    reader.readAsText(file)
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
      const cavityGeometry = buildCmeCavityGeometry({
        cavityConfig,
        spec,
        extractOrder,
        referenceMatrix,
        emSmData,
        emLiveTuneOverrides,
      })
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

  return {
    loading,
    pullingHfss,
    err,
    setErr,
    warnings,
    elapsedMs,
    recomputedForGeom,
    selectedCavities,
    setSelectedCavities,
    loadedSourceKind,
    handleFileUpload,
    handlePullFromHfss,
    handleGenerateSynthetic,
    cancelExtract,
    runExtract,
  }
}
