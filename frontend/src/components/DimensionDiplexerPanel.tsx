import { useEffect, useMemo, useRef, useState } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope, postJsonEnvelope } from '../lib/apiClient'
import {
  buildCircularWaveguidePayload,
  buildPlanarOrWaveguideExportPayload,
  buildRectangularWaveguidePayload,
} from '../lib/payloads/planarAndWaveguidePayload'
import {
  computeDesignFingerprint,
  isOriginSigFresh,
  useFilterStore,
} from '../store/useFilterStore'
import type { Filter3DSceneData } from './Filter3DViewer'
import type { ResonatorUnit3DSpec } from './ResonatorUnit3DViewer'
import { DimensionInspectorSidebar } from './dimension/DimensionInspectorSidebar'
import { DimensionPreviewSection } from './dimension/DimensionPreviewSection'
import { DimensionResultTablesSection } from './dimension/DimensionResultTablesSection'
import { P2FamiliesExtensionCard } from './dimension/P2FamiliesExtensionCard'
import {
  buildLpfChartOption,
  buildUnitSimChartOption,
  deriveDimMode,
  deriveLpfKind,
  deriveMicrostripKind,
  type DimensionView3dMode,
  type SingleUnitSimData,
  type WaveguideModeOption,
} from './dimension/dimensionLabels'
import {
  buildDimensionRunRequest,
  deriveUnitGeometryAndSimPayload,
  normalizeDimensionResponse,
} from './dimension/dimensionPayloads'
import type { SubstrateCatalogPayload } from './em/emTypes'
import { SplitResizer, useResizablePane } from './ui/SplitResizer'

export function DimensionPanel({ isActiveVisible = true }: { isActiveVisible?: boolean }) {
  const {
    activeMatrix,
    spec,
    isSynthesizing,
    synthesisStale,
    cavityConfig,
    dimensionFormat,
    planarAsmConverged,
    planarAsmConvergedOriginSig,
    setSpec,
    synthesize,
    setCavityConfig,
    setActiveTab,
    setActiveStage,
    clearStageStale,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      activeMatrix: s.activeMatrix,
      spec: s.spec,
      isSynthesizing: s.isSynthesizing,
      synthesisStale: Boolean(s.staleStages.synth),
      cavityConfig: s.cavityConfig,
      dimensionFormat: s.dimensionFormat,
      planarAsmConverged: s.planarAsmConverged,
      planarAsmConvergedOriginSig: s.planarAsmConvergedOriginSig,
      setSpec: s.setSpec,
      synthesize: s.synthesize,
      setCavityConfig: s.setCavityConfig,
      setActiveTab: s.setActiveTab,
      setActiveStage: s.setActiveStage,
      clearStageStale: s.clearStageStale,
      notify: s.notify,
    })),
  )

  const [dimInspW, adjustDimInspW, resetDimInspW] = useResizablePane('stage2_insp', 276, 228, 460)
  // Derive mode strictly from canonical filterKind so imported projects or 3D-Cavity toggles never show stale microstrip UI for waveguide
  const mode = deriveDimMode(cavityConfig.filterKind, dimensionFormat)

  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [result, setResult] = useState<Record<string, unknown> | null>(null)
  const [resultSig, setResultSig] = useState<string | null>(null)
  const [p2Expanded, setP2Expanded] = useState(false)
  const p2DetailsRef = useRef<HTMLDetailsElement | null>(null)

  const [substrateCatalog, setSubstrateCatalog] = useState<SubstrateCatalogPayload | null>(null)
  const [customThicknessMode, setCustomThicknessMode] = useState(false)
  const [view3dMode, setView3dMode] = useState<DimensionView3dMode>('assembly')
  const [assemblyScene, setAssemblyScene] = useState<Filter3DSceneData | null>(null)
  const [assemblyBusy, setAssemblyBusy] = useState(false)
  const [assemblyErr, setAssemblyErr] = useState<string | null>(null)

  // Live single-unit 3D & resonance micro-tuning controls
  const [lengthDeltaMm, setLengthDeltaMm] = useState(0.0)
  const [unitSim, setUnitSim] = useState<SingleUnitSimData | null>(null)
  const [unitSimBusy, setUnitSimBusy] = useState(false)
  const [unitSimErr, setUnitSimErr] = useState<string | null>(null)
  const [showRawJson, setShowRawJson] = useState(false)

  const dimAbortRef = useRef<AbortController | null>(null)
  const dimEpochRef = useRef(0)

  useEffect(() => {
    const onOpenP2 = () => {
      setP2Expanded(true)
      requestAnimationFrame(() => {
        p2DetailsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
      })
    }
    window.addEventListener('rf-open-p2-families', onOpenP2)
    return () => window.removeEventListener('rf-open-p2-families', onOpenP2)
  }, [])

  useEffect(() => {
    dimAbortRef.current?.abort()
    setResult(null)
    setResultSig(null)
    setErr(null)
    setLengthDeltaMm(0)
  }, [mode, cavityConfig.filterKind, cavityConfig.waveguideMode])

  useEffect(() => {
    return () => {
      dimAbortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    void getJsonEnvelope<SubstrateCatalogPayload>('/api/v1/substrates', {
      signal: controller.signal,
      timeoutMs: 15_000,
    })
      .then(({ data }) => {
        if (!controller.signal.aborted && data) {
          setSubstrateCatalog(data)
        }
      })
      .catch(() => {})
    return () => {
      controller.abort()
    }
  }, [])

  const material = cavityConfig.material
  const er = cavityConfig.substrateEr > 1 ? cavityConfig.substrateEr : 3.66
  const heightMm = cavityConfig.substrateHeightMm > 0.05 ? cavityConfig.substrateHeightMm : 0.508
  const wgMode: WaveguideModeOption =
    cavityConfig.waveguideMode === 'circular' ? 'circular' : 'rect'
  const circDualMode = cavityConfig.circularDualMode === true

  // Single source of truth for LPF cutoff: synced with Stage ① spec
  const lpfCutoffMhz =
    spec.filter_type === 'lowpass'
      ? Math.max(10, spec.bandwidth_mhz || 2000)
      : Math.max(10, spec.center_freq_mhz || 2000)

  const handleSpecEdit = (patch: Partial<typeof spec>) => {
    setSpec(patch)
  }

  const handleLpfCutoffChange = (v: number) => {
    if (spec.filter_type === 'lowpass') {
      handleSpecEdit({ bandwidth_mhz: v })
    } else {
      handleSpecEdit({ center_freq_mhz: v })
    }
  }

  const specDirty = mode !== 'lpf' && synthesisStale
  const matrixReady =
    mode === 'lpf' || (!specDirty && !isSynthesizing && activeMatrix?.length === spec.order + 2)

  const microstripKind = deriveMicrostripKind(cavityConfig.filterKind)
  const lpfKind = deriveLpfKind(cavityConfig.filterKind)
  const planarKind = mode === 'lpf' ? lpfKind : microstripKind
  const freshPlanarAsmConverged = useMemo(
    () =>
      isOriginSigFresh(
        planarAsmConvergedOriginSig,
        computeDesignFingerprint(spec, activeMatrix),
      )
        ? planarAsmConverged
        : null,
    [planarAsmConverged, planarAsmConvergedOriginSig, spec, activeMatrix],
  )

  const planarGeometry = useMemo(() => {
    if (!matrixReady || mode === 'waveguide') return null
    return buildPlanarOrWaveguideExportPayload({
      cavityConfig,
      spec,
      refMatrix: activeMatrix,
      filterKindOverride: planarKind,
      substrateErOverride: er,
      substrateHeightOverride: heightMm,
      planarAsmConverged: freshPlanarAsmConverged,
    }).payload
  }, [
    matrixReady,
    mode,
    cavityConfig,
    spec,
    activeMatrix,
    planarKind,
    er,
    heightMm,
    freshPlanarAsmConverged,
  ])

  const supportsFullAssembly =
    mode === 'microstrip' ||
    mode === 'lpf' ||
    (mode === 'waveguide' && (wgMode === 'rect' || wgMode === 'circular'))
  const supportsPlanarBlueprint = mode === 'microstrip' || mode === 'lpf'
  const effectiveView3dMode: DimensionView3dMode = !supportsFullAssembly
    ? 'unit'
    : view3dMode === 'blueprint' && !supportsPlanarBlueprint
      ? 'assembly'
      : view3dMode

  const activeSubstratePreset = substrateCatalog?.substrates.find(
    (item) => item.id === cavityConfig.substratePreset,
  )

  const handleSubstratePresetChange = (presetId: string) => {
    const p = substrateCatalog?.substrates.find((item) => item.id === presetId)
    if (p) {
      const rProf = substrateCatalog?.roughness_profiles.find(
        (r) => r.id === p.default_roughness_id,
      )
      setCustomThicknessMode(false)
      setCavityConfig({
        substratePreset: p.id,
        substrateEr: p.er,
        substrateTanD: p.tan_d,
        substrateHeightMm: p.default_thickness_mm,
        copperThicknessMm: Number((p.default_copper_oz * 0.035).toFixed(4)),
        roughnessId: p.default_roughness_id,
        roughnessRqUm: rProf?.rq_um ?? cavityConfig.roughnessRqUm,
      })
    } else {
      setCavityConfig({ substratePreset: presetId })
    }
  }

  const applySpecAndSynth = async (): Promise<number[][] | null> => {
    const ok = await synthesize()
    return ok ? useFilterStore.getState().activeMatrix : null
  }

  const dimensionSignature = (matrix: number[][] | null) =>
    JSON.stringify([mode, spec, cavityConfig, mode === 'lpf' ? null : matrix])
  const currentSpecSig = dimensionSignature(activeMatrix)
  const resultIsStale = Boolean(result && (resultSig !== currentSpecSig || specDirty))

  const runDimension = async () => {
    dimAbortRef.current?.abort()
    const controller = new AbortController()
    dimAbortRef.current = controller
    const reqEpoch = ++dimEpochRef.current
    setLoading(true)
    setErr(null)
    try {
      const mat = matrixReady ? activeMatrix : await applySpecAndSynth()
      if (controller.signal.aborted || reqEpoch !== dimEpochRef.current) return
      if (mode !== 'lpf' && (!mat || mat.length !== spec.order + 2)) {
        throw new Error('当前指标综合失败，请检查指标后重新计算。')
      }
      const nextSig = dimensionSignature(mat)
      const { url, body } = buildDimensionRunRequest({
        mode,
        microstripKind,
        lpfKind,
        wgMode,
        spec,
        matrix: mat,
        cavityConfig,
        er,
        heightMm,
        lpfCutoffMhz,
      })

      const { data } = await postJsonEnvelope<Record<string, unknown>>(url, body, {
        signal: controller.signal,
        timeoutMs: 45_000,
        fallbackError: '尺寸计算失败',
      })
      if (controller.signal.aborted || reqEpoch !== dimEpochRef.current) return
      setResult(normalizeDimensionResponse(data))
      setResultSig(nextSig)
      setLengthDeltaMm(0)
      clearStageStale('em')
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return
      if (reqEpoch !== dimEpochRef.current) return
      setErr(e instanceof Error ? e.message : '尺寸计算失败')
    } finally {
      if (reqEpoch === dimEpochRef.current) {
        setLoading(false)
      }
    }
  }

  // Derive live parametric 3D unit geometry + backend /api/v1/dimension/unit-sim payload
  const currentResult = resultIsStale ? null : result
  const { unitBaseSpec, unitSimPayload } = useMemo(
    () =>
      deriveUnitGeometryAndSimPayload({
        mode,
        microstripKind,
        wgMode,
        circDualMode,
        currentResult,
        siwViaDiameterMm: cavityConfig.siwViaDiameterMm ?? undefined,
        siwViaPitchMm: cavityConfig.siwViaPitchMm ?? undefined,
        centerFreqMhz: spec.center_freq_mhz,
        material,
        er,
        heightMm,
        lpfCutoffMhz,
        lengthDeltaMm,
      }),
    [
      mode,
      microstripKind,
      wgMode,
      circDualMode,
      currentResult,
      cavityConfig.siwViaDiameterMm,
      cavityConfig.siwViaPitchMm,
      spec.center_freq_mhz,
      spec.bandwidth_mhz,
      material,
      er,
      heightMm,
      lpfCutoffMhz,
      lengthDeltaMm,
    ],
  )

  // Auto-resynthesize matrix when order/spec is edited (with per-signature guard against retry storms on failure)
  const lastAutoSynthSigRef = useRef<string | null>(null)
  useEffect(() => {
    if (!isActiveVisible || mode === 'lpf' || isSynthesizing || loading) return
    const matrixMismatch = !activeMatrix || activeMatrix.length !== spec.order + 2
    if (!specDirty && !matrixMismatch) {
      lastAutoSynthSigRef.current = null
      return
    }
    const sig = `${spec.order}|${spec.topology}|${spec.center_freq_mhz}|${spec.bandwidth_mhz}|${spec.return_loss_db}`
    if (lastAutoSynthSigRef.current === sig) return
    const timer = window.setTimeout(() => {
      lastAutoSynthSigRef.current = sig
      void synthesize()
    }, 320)
    return () => window.clearTimeout(timer)
  }, [
    isActiveVisible,
    mode,
    spec.order,
    spec.topology,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.return_loss_db,
    specDirty,
    activeMatrix,
    isSynthesizing,
    loading,
    synthesize,
  ])

  // Live full N-order 3D assembly preview for Microstrip, Stepped-Z LPF, SIW, and Rectangular Waveguide
  useEffect(() => {
    setAssemblyScene(null)
    setAssemblyErr(null)
    setAssemblyBusy(false)
    if (!isActiveVisible || effectiveView3dMode !== 'assembly' || !matrixReady) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setAssemblyBusy(true)
      setAssemblyErr(null)
      const fetchAssembly = async () => {
        if (mode === 'waveguide' && wgMode === 'rect') {
          const { data } = await postJsonEnvelope<{ mesh_3d?: Filter3DSceneData | null }>(
            '/api/v1/dimension/waveguide-iris',
            {
              ...buildRectangularWaveguidePayload(spec, activeMatrix, cavityConfig),
              include_3d_mesh: true,
            },
            { signal: controller.signal, timeoutMs: 45_000, fallbackError: '波导 3D 装配生成失败' },
          )
          return (data?.mesh_3d ?? null) as Filter3DSceneData | null
        }

        if (mode === 'waveguide' && wgMode === 'circular') {
          const { data } = await postJsonEnvelope<{ mesh_3d?: Filter3DSceneData | null }>(
            '/api/v1/dimension/waveguide',
            {
              ...buildCircularWaveguidePayload(spec, activeMatrix, cavityConfig),
              include_3d_mesh: true,
            },
            {
              signal: controller.signal,
              timeoutMs: 45_000,
              fallbackError: '圆波导 3D 装配生成失败',
            },
          )
          return (data?.mesh_3d ?? null) as Filter3DSceneData | null
        }

        if (!planarGeometry) return null
        const { data } = await postJsonEnvelope<Filter3DSceneData>(
          '/api/v1/em/geometry/preview',
          { ...planarGeometry, mesh_encoding: 'f32_b64' },
          { signal: controller.signal, timeoutMs: 45_000, fallbackError: '整机 3D 生成失败' },
        )
        return data
      }

      void fetchAssembly()
        .then((scene) => {
          if (!controller.signal.aborted) {
            setAssemblyScene(scene)
            setAssemblyErr(null)
          }
        })
        .catch((e) => {
          if (
            controller.signal.aborted ||
            (e instanceof DOMException && e.name === 'AbortError')
          ) {
            return
          }
          setAssemblyErr(e instanceof Error ? e.message : '整机 3D 生成失败')
        })
        .finally(() => {
          if (!controller.signal.aborted) setAssemblyBusy(false)
        })
    }, 180)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [
    isActiveVisible,
    effectiveView3dMode,
    matrixReady,
    planarGeometry,
    mode,
    wgMode,
    activeMatrix,
    spec,
    cavityConfig,
  ])

  // Debounced live single-resonator eigenmode & S21/S11 simulation
  useEffect(() => {
    setUnitSim(null)
    setUnitSimBusy(false)
    setUnitSimErr(null)
    if (!isActiveVisible) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setUnitSimBusy(true)
      setUnitSimErr(null)
      void postJsonEnvelope<SingleUnitSimData>('/api/v1/dimension/unit-sim', unitSimPayload, {
        signal: controller.signal,
        timeoutMs: 30_000,
        fallbackError: '单元仿真失败',
      })
        .then(({ data }) => {
          if (!controller.signal.aborted && data) {
            setUnitSim(data)
          }
        })
        .catch((e: unknown) => {
          if (
            controller.signal.aborted ||
            (e instanceof DOMException && e.name === 'AbortError')
          ) {
            return
          }
          setUnitSimErr(e instanceof Error ? e.message : '单元仿真失败')
        })
        .finally(() => {
          if (!controller.signal.aborted) setUnitSimBusy(false)
        })
    }, 70)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [isActiveVisible, unitSimPayload])

  const unit3DSpec = useMemo<ResonatorUnit3DSpec>(
    () => ({
      ...unitBaseSpec,
      f_res_mhz: unitSim?.f_res_mhz,
      unloaded_q: unitSim?.unloaded_q,
      mode_label: unitSim?.mode_label,
    }),
    [unitBaseSpec, unitSim],
  )

  const unitSimChartOption = useMemo(() => buildUnitSimChartOption(unitSim), [unitSim])
  const lpfChartOption = useMemo(
    () => buildLpfChartOption(mode, currentResult),
    [mode, currentResult],
  )

  return (
    <div className="w-full h-full flex flex-col lg:flex-row min-h-0 overflow-hidden text-xs">
      <DimensionInspectorSidebar
        dimInspW={dimInspW}
        mode={mode}
        wgMode={wgMode}
        circDualMode={circDualMode}
        microstripKind={microstripKind}
        lpfKind={lpfKind}
        planarKind={planarKind}
        supportsPlanarBlueprint={supportsPlanarBlueprint}
        spec={spec}
        lpfCutoffMhz={lpfCutoffMhz}
        specDirty={specDirty}
        isSynthesizing={isSynthesizing}
        loading={loading}
        matrixReady={matrixReady}
        activeMatrix={activeMatrix}
        cavityConfig={cavityConfig}
        er={er}
        heightMm={heightMm}
        substrateCatalog={substrateCatalog}
        activeSubstratePreset={activeSubstratePreset}
        customThicknessMode={customThicknessMode}
        planarAsmConverged={freshPlanarAsmConverged}
        err={err}
        onSpecEdit={handleSpecEdit}
        onLpfCutoffChange={handleLpfCutoffChange}
        onApplySpecAndSynth={() => void applySpecAndSynth()}
        onSubstratePresetChange={handleSubstratePresetChange}
        onCustomThicknessModeChange={setCustomThicknessMode}
        onClearResult={() => setResult(null)}
        onClearResultAndSig={() => {
          setResult(null)
          setResultSig(null)
        }}
        onRunDimension={() => void runDimension()}
        setCavityConfig={setCavityConfig}
        setActiveStage={setActiveStage}
        setActiveTab={setActiveTab}
        onError={setErr}
        notify={notify}
      />
      <SplitResizer
        direction="horizontal"
        onResize={adjustDimInspW}
        onReset={resetDimInspW}
        className="hidden lg:flex"
      />

      {/* Right Workspace: 3D Unit + Eigenmode S21 + Chinese Physical Dimension Table */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-2.5 gap-2.5 overflow-y-auto">
        <DimensionPreviewSection
          mode={mode}
          microstripKind={microstripKind}
          planarKind={planarKind}
          effectiveView3dMode={effectiveView3dMode}
          supportsFullAssembly={supportsFullAssembly}
          supportsPlanarBlueprint={supportsPlanarBlueprint}
          spec={spec}
          cavityConfig={cavityConfig}
          planarGeometry={planarGeometry}
          assemblyScene={assemblyScene}
          assemblyBusy={assemblyBusy}
          assemblyErr={assemblyErr}
          isSynthesizing={isSynthesizing}
          unit3DSpec={unit3DSpec}
          lengthDeltaMm={lengthDeltaMm}
          unitSim={unitSim}
          unitSimBusy={unitSimBusy}
          unitSimErr={unitSimErr}
          unitSimChartOption={unitSimChartOption}
          onView3dModeChange={setView3dMode}
          onLengthDeltaMmChange={setLengthDeltaMm}
          setCavityConfig={setCavityConfig}
        />

        <DimensionResultTablesSection
          mode={mode}
          effectiveView3dMode={effectiveView3dMode}
          specOrder={spec.order}
          result={result}
          resultIsStale={resultIsStale}
          loading={loading}
          isSynthesizing={isSynthesizing}
          lpfChartOption={lpfChartOption}
          showRawJson={showRawJson}
          onToggleRawJson={() => setShowRawJson((v) => !v)}
          onRunDimension={() => void runDimension()}
        />

        {mode === 'waveguide' && (
          <details
            ref={p2DetailsRef}
            open={p2Expanded}
            onToggle={(e) => setP2Expanded(e.currentTarget.open)}
            className="rounded-lg border"
            style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
          >
            <summary
              className="cursor-pointer select-none px-3 py-1.5 text-[11px] font-medium"
              style={{ color: 'var(--t2)' }}
            >
              扩展特种工艺族（TE₀₁δ 介质谐振器 · 带阻/陷波综合）
            </summary>
            <div className="p-2 pt-0">
              <P2FamiliesExtensionCard embedded />
            </div>
          </details>
        )}
      </div>
    </div>
  )
}

export { DiplexerPanel } from './DiplexerPanel'
