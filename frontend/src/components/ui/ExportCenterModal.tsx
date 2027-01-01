import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  Archive,
  Bug,
  CheckCircle2,
  Code2,
  Download,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Info,
  Loader2,
  PackageCheck,
  Save,
  X,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope, postForBlob, postJsonEnvelope } from '../../lib/apiClient'
import { computeCavityClearances } from '../../lib/cavityTelemetry'
import { downloadBase64Blob, downloadBinaryBlob, downloadTextBlob } from '../../lib/download'
import { buildCoaxialGeometryPayload } from '../../lib/payloads/coaxialPayload'
import {
  buildCircularWaveguidePayload,
  buildPlanarOrWaveguideExportPayload,
  isPlanarLpfKind,
  resolveEffectivePlanarFreqs,
} from '../../lib/payloads/planarAndWaveguidePayload'
import { computeMatrixSignature, computePlanarConfigSignature, matchesPlanarConverged } from '../../lib/requestEpoch'
import { computeLiveKpis } from '../../lib/rfMetrics'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import {
  type CavityMetalMaterial,
  currentExportMatrix,
  selectFreshDesignData,
  useFilterStore,
} from '../../store/useFilterStore'
import { METAL_BY_ID, formatDualMaterialLabel } from '../em/MaterialDualSwatch'
import type { SpaceMappingIter } from '../em/emTypes'
import { computeCoaxSpecSig } from '../em/useEmHfssAndExportActions'

type ExportFilterFamily =
  | 'coaxial_cavity'
  | 'waveguide_iris'
  | 'siw_cavity'
  | 'planar_lpf'
  | 'planar_bpf'

function classifyExportFamily(filterKind: string): ExportFilterFamily {
  if (filterKind === 'coaxial_cavity') return 'coaxial_cavity'
  if (filterKind === 'waveguide_iris') return 'waveguide_iris'
  if (filterKind === 'siw_cavity') return 'siw_cavity'
  if (isPlanarLpfKind(filterKind)) return 'planar_lpf'
  return 'planar_bpf'
}

const STANDARD_WR_BANDS: ReadonlyArray<{
  band: string
  fMinGhz: number
  fMaxGhz: number
  aMm: number
  bMm: number
}> = [
  { band: 'WR-430', fMinGhz: 1.7, fMaxGhz: 2.6, aMm: 109.22, bMm: 54.61 },
  { band: 'WR-340', fMinGhz: 2.2, fMaxGhz: 3.3, aMm: 86.36, bMm: 43.18 },
  { band: 'WR-284', fMinGhz: 2.6, fMaxGhz: 3.95, aMm: 72.14, bMm: 34.04 },
  { band: 'WR-229', fMinGhz: 3.3, fMaxGhz: 4.9, aMm: 58.17, bMm: 29.08 },
  { band: 'WR-187', fMinGhz: 3.95, fMaxGhz: 5.85, aMm: 47.55, bMm: 22.15 },
  { band: 'WR-137', fMinGhz: 5.85, fMaxGhz: 8.2, aMm: 34.85, bMm: 15.8 },
  { band: 'WR-112', fMinGhz: 7.05, fMaxGhz: 10.0, aMm: 28.5, bMm: 12.62 },
  { band: 'WR-90', fMinGhz: 8.2, fMaxGhz: 12.4, aMm: 22.86, bMm: 10.16 },
  { band: 'WR-75', fMinGhz: 10.0, fMaxGhz: 15.0, aMm: 19.05, bMm: 9.53 },
  { band: 'WR-62', fMinGhz: 12.4, fMaxGhz: 18.0, aMm: 15.8, bMm: 7.9 },
  { band: 'WR-42', fMinGhz: 18.0, fMaxGhz: 26.5, aMm: 10.67, bMm: 4.32 },
  { band: 'WR-28', fMinGhz: 26.5, fMaxGhz: 40.0, aMm: 7.11, bMm: 3.56 },
  { band: 'WR-19', fMinGhz: 40.0, fMaxGhz: 60.0, aMm: 4.78, bMm: 2.39 },
  { band: 'WR-12', fMinGhz: 60.0, fMaxGhz: 90.0, aMm: 3.1, bMm: 1.55 },
]

function resolveWaveguideExportSpecs(params: {
  centerFreqMhz: number
  material: CavityMetalMaterial
  smConv: Record<string, unknown> | null
  emSceneData: Record<string, unknown> | null
}): { bandLabel: string; aMm: number; bMm: number; metalLabel: string } {
  const { centerFreqMhz, material, smConv, emSceneData } = params
  const sceneMeta =
    emSceneData && typeof emSceneData.metadata === 'object' && emSceneData.metadata !== null
      ? (emSceneData.metadata as Record<string, unknown>)
      : null
  const pickStr = (k1: string, k2: string): string | null => {
    for (const src of [sceneMeta, smConv]) {
      const v = src?.[k1] ?? src?.[k2]
      if (typeof v === 'string' && v.trim()) return v.trim()
    }
    return null
  }
  const pickPosNum = (k: string): number | null => {
    for (const src of [sceneMeta, smConv]) {
      const v = src?.[k]
      if (typeof v === 'number' && Number.isFinite(v) && v > 0) return v
    }
    return null
  }

  const fGhz = Math.max(0.5, centerFreqMhz / 1000)
  const matched =
    STANDARD_WR_BANDS.find((b) => fGhz >= b.fMinGhz && fGhz <= b.fMaxGhz) ??
    STANDARD_WR_BANDS.reduce((best, cur) => {
      const curMid = 0.5 * (cur.fMinGhz + cur.fMaxGhz)
      const bestMid = 0.5 * (best.fMinGhz + best.fMaxGhz)
      return Math.abs(curMid - fGhz) < Math.abs(bestMid - fGhz) ? cur : best
    }, STANDARD_WR_BANDS[7])

  const bandLabel = pickStr('band_name', 'band') ?? matched.band
  const aMm = pickPosNum('a_mm') ?? matched.aMm
  const bMm = pickPosNum('b_mm') ?? matched.bMm
  const metalLabel = METAL_BY_ID[material]?.name ?? material
  return { bandLabel, aMm, bMm, metalLabel }
}

function formatExportFilterKindLabel(filterKind: string): string {
  const labels: Record<string, string> = {
    coaxial_cavity: '同轴腔体 (coaxial_cavity)',
    waveguide_iris: '矩形波导膜片 (waveguide_iris)',
    siw_cavity: 'SIW 基片集成波导 (siw_cavity)',
    microstrip_coupled_line: '微带平行耦合线 (microstrip_coupled_line)',
    microstrip_hairpin: '微带发夹线 (microstrip_hairpin)',
    microstrip_open_loop: '微带开环谐振器 (microstrip_open_loop)',
    microstrip_interdigital: '微带交指线 (microstrip_interdigital)',
    microstrip_stub_lc: '微带支节 LC (microstrip_stub_lc)',
    microstrip_stepped_lpf: '微带阶跃阻抗低通 (microstrip_stepped_lpf)',
    microstrip_radial_stub: '扇形支节低通 (microstrip_radial_stub)',
    microstrip_spiral_lc: '半集总 T 形支节低通 (microstrip_spiral_lc)',
  }
  return labels[filterKind] ?? filterKind
}

function formatExportFilterKindShortLabel(filterKind: string): string {
  const labels: Record<string, string> = {
    coaxial_cavity: '同轴腔体',
    waveguide_iris: '矩形波导膜片',
    siw_cavity: 'SIW 腔体',
    microstrip_coupled_line: '微带平行耦合线',
    microstrip_hairpin: '微带发夹线',
    microstrip_open_loop: '微带开环谐振器',
    microstrip_interdigital: '微带交指线',
    microstrip_stub_lc: '微带支节 LC',
    microstrip_stepped_lpf: '阶跃阻抗低通',
    microstrip_radial_stub: '扇形支节低通',
    microstrip_spiral_lc: '半集总 T 形低通',
  }
  return labels[filterKind] ?? filterKind
}

function formatSiwShapeLabel(shape: string): string {
  const labels: Record<string, string> = {
    rectangular: '矩形腔',
    circular: '圆形腔',
    hexagonal: '六边形腔',
  }
  return labels[shape] ?? shape
}

function formatPcbProcessTierLabel(tier: string): string {
  const labels: Record<string, string> = {
    standard_pcb: '常规 PCB',
    rf_precision_pcb: '精密射频 PCB',
    thin_film: '薄膜微带工艺',
  }
  return labels[tier] ?? tier
}

/**
 * Lightweight shell that only subscribes to the boolean open flag.
 * The heavy modal body (hot store fields, geometry preview, computeLiveKpis)
 * is mounted strictly while `open === true` so closed state costs nothing per tick.
 */
export function ExportCenterModal() {
  const open = useFilterStore((s) => s.exportCenterOpen)
  if (!open) return null
  return <ExportCenterModalBody />
}

function ExportCenterModalBody() {
  const {
    open,
    setOpen,
    activeTab,
    setActiveTab,
    spec,
    response,
    polynomials,
    masks,
    activeMatrix,
    goldenTopology,
    cavityConfig,
    emSmData,
    emSmDataOriginSig,
    planarAsmConverged,
    planarAsmConvergedOriginSig,
    coaxAutoAsmSummary,
    wave3FamilyData,
    emLiveTuneOverrides,
    emLiveTuneOverridesOriginSig,
    staleSynthReason,
    powerHandling,
    thermalDrift,
    monteCarlo,
    cmeResultData,
    cmeResultDataOriginSig,
    catSessionData,
    catSessionDataOriginSig,
    synthesize,
    exportTouchstone,
    exportProjectJson,
    triggerEmExport,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      open: s.exportCenterOpen,
      setOpen: s.setExportCenterOpen,
      activeTab: s.activeTab,
      setActiveTab: s.setActiveTab,
      spec: s.spec,
      response: s.response,
      polynomials: s.polynomials,
      masks: s.masks,
      activeMatrix: currentExportMatrix(s),
      goldenTopology: s.goldenResult?.topology ?? null,
      cavityConfig: s.cavityConfig,
      emSmData: s.emSmData,
      emSmDataOriginSig: s.emSmDataOriginSig,
      planarAsmConverged: s.planarAsmConverged,
      planarAsmConvergedOriginSig: s.planarAsmConvergedOriginSig,
      coaxAutoAsmSummary: s.coaxAutoAsmSummary,
      wave3FamilyData: s.wave3FamilyData,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      emLiveTuneOverridesOriginSig: s.emLiveTuneOverridesOriginSig,
      staleSynthReason: s.staleStages.synth,
      powerHandling: s.powerHandling,
      thermalDrift: s.thermalDrift,
      monteCarlo: s.monteCarlo,
      cmeResultData: s.cmeResultData,
      cmeResultDataOriginSig: s.cmeResultDataOriginSig,
      catSessionData: s.catSessionData,
      catSessionDataOriginSig: s.catSessionDataOriginSig,
      synthesize: s.synthesize,
      exportTouchstone: s.exportTouchstone,
      exportProjectJson: s.exportProjectJson,
      triggerEmExport: s.triggerEmExport,
      notify: s.notify,
    })),
  )

  const dialogRef = useRef<HTMLDivElement | null>(null)
  const actionAbortRef = useRef<AbortController | null>(null)
  const mountedRef = useRef(true)
  const handleClose = useCallback(() => setOpen(false), [setOpen])
  useDialogFocusTrap(open, dialogRef, handleClose)

  const [packBusy, setPackBusy] = useState(false)
  const [packErr, setPackErr] = useState<string | null>(null)
  const [reportBusy, setReportBusy] = useState(false)
  const [diagBusy, setDiagBusy] = useState(false)
  const [gerberBusy, setGerberBusy] = useState(false)
  const [touchstoneBusy, setTouchstoneBusy] = useState(false)
  const [confirmDraftPack, setConfirmDraftPack] = useState(false)

  const freshDesignData = useMemo(
    () =>
      selectFreshDesignData({
        spec,
        activeMatrix,
        emSmData,
        emSmDataOriginSig,
        planarAsmConverged,
        planarAsmConvergedOriginSig,
        emLiveTuneOverrides,
        emLiveTuneOverridesOriginSig,
        cmeResultData,
        cmeResultDataOriginSig,
        catSessionData,
        catSessionDataOriginSig,
      }),
    [
      spec,
      activeMatrix,
      emSmData,
      emSmDataOriginSig,
      planarAsmConverged,
      planarAsmConvergedOriginSig,
      emLiveTuneOverrides,
      emLiveTuneOverridesOriginSig,
      cmeResultData,
      cmeResultDataOriginSig,
      catSessionData,
      catSessionDataOriginSig,
    ],
  )
  const freshEmSmData = freshDesignData.emSmData
  const freshPlanarAsmConverged = freshDesignData.planarAsmConverged
  const freshEmLiveTuneOverrides = freshDesignData.emLiveTuneOverrides
  const freshCmeResultData = freshDesignData.cmeResultData
  const freshCatSessionData = freshDesignData.catSessionData

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      actionAbortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    if (!open) {
      actionAbortRef.current?.abort()
      actionAbortRef.current = null
      setPackBusy(false)
      setReportBusy(false)
      setDiagBusy(false)
      setGerberBusy(false)
      setTouchstoneBusy(false)
      setConfirmDraftPack(false)
    }
  }, [open])

  const kpis = useMemo(
    () => computeLiveKpis(response, spec, polynomials, masks),
    [response, spec, polynomials, masks],
  )

  const circular = cavityConfig.filterKind === 'waveguide_iris' && cavityConfig.waveguideMode === 'circular'
  const drawingBusy = useFilterStore((s) => s.circularExportBusy || s.wgExportBusy)
  const geometry = useMemo<Record<string, unknown> | null>(() => {
    if (!open || (!activeMatrix && !isPlanarLpfKind(cavityConfig.filterKind))) return null
    if (circular) return buildCircularWaveguidePayload(spec, activeMatrix, cavityConfig)
    if (cavityConfig.filterKind === 'coaxial_cavity') {
      return buildCoaxialGeometryPayload({
        cavityConfig,
        spec,
        refMatrix: activeMatrix,
        overrideDesign: freshEmSmData?.final_design as SpaceMappingIter['design'] | undefined,
        liveOverrides: freshEmLiveTuneOverrides,
      })
    }
    return buildPlanarOrWaveguideExportPayload({
      cavityConfig, spec, refMatrix: activeMatrix, planarAsmConverged: freshPlanarAsmConverged,
    }).payload
  }, [
    open,
    circular,
    cavityConfig,
    spec,
    activeMatrix,
    freshEmSmData,
    freshEmLiveTuneOverrides,
    freshPlanarAsmConverged,
  ])

  const [preview, setPreview] = useState<{
    source: typeof geometry
    data: Record<string, unknown> | null
    error?: string
  } | null>(null)
  const emSceneData = preview?.source === geometry ? preview.data : null
  useEffect(() => {
    setPackErr(null)
    setPreview(null)
    if (!geometry) return
    const controller = new AbortController()
    void postJsonEnvelope<Record<string, unknown>>(
      circular ? '/api/v1/dimension/waveguide' : '/api/v1/em/geometry/preview',
      circular
        ? { ...geometry, include_3d_mesh: true }
        : { ...geometry, verify_watertight: false, mesh_encoding: 'f32_b64' },
      { signal: controller.signal, timeoutMs: 45_000, fallbackError: '几何预检失败' },
    ).then(({ data }) => {
      if (!controller.signal.aborted) setPreview({ source: geometry, data })
    }).catch((error) => {
      if (!controller.signal.aborted) {
        setPreview({ source: geometry, data: null, error: String(error) })
      }
    })
    return () => controller.abort()
  }, [geometry, circular])

  const readiness = useMemo(() => {
    const family = classifyExportFamily(cavityConfig.filterKind)
    const isLpfKind = family === 'planar_lpf'
    const order = isLpfKind
      ? Math.max(2, Math.min(16, spec.order))
      : activeMatrix
        ? Math.max(1, activeMatrix.length - 2)
        : Math.max(1, spec.order)
    const effPlanarFreqs = resolveEffectivePlanarFreqs(spec, cavityConfig.filterKind)
    const canonicalCoax = family === 'coaxial_cavity' ? geometry : null

    const clrSummary = computeCavityClearances(
      cavityConfig,
      freshEmSmData,
      freshEmLiveTuneOverrides,
      order,
    )
    const cavW = Number(canonicalCoax?.cavity_width_mm ?? Math.max(4.0, cavityConfig.cavityWidthMm))
    const cavH = Number(canonicalCoax?.cavity_height_mm ?? clrSummary.cavH)
    const rodDia = Number(
      canonicalCoax?.rod_diameter_mm ?? Number(Math.min(cavityConfig.rodDiameterMm, cavW * 0.8).toFixed(3)),
    )
    const rods = Array.isArray(canonicalCoax?.rod_lengths_mm)
      ? (canonicalCoax.rod_lengths_mm as number[])
      : clrSummary.rods
    const screws = Array.isArray(canonicalCoax?.tuning_screw_depths_mm)
      ? (canonicalCoax.tuning_screw_depths_mm as number[])
      : clrSummary.screws

    const minClr = clrSummary.minClearanceMm
    const hasTopCeramic =
      cavityConfig.topDielEnabled &&
      cavityConfig.postStyle === 'straight_rod' &&
      cavityConfig.postCrossSection === 'circular'
    const clrOk = cavityConfig.postStyle === 'hollow_post' ? minClr >= 0.2 : minClr >= 0.7
    const maskOk = kpis.maskEval?.overall === 'pass'
    const planarConvMatched = matchesPlanarConverged(freshPlanarAsmConverged, {
      filterKind: cavityConfig.filterKind,
      order,
      centerFreqMhz: effPlanarFreqs.centerFreqMhz,
      bandwidthMhz: effPlanarFreqs.bandwidthMhz,
      substratePreset: cavityConfig.substratePreset,
      configSig: computePlanarConfigSignature(cavityConfig, cavityConfig.filterKind),
      matrixSig: isLpfKind ? '' : computeMatrixSignature(activeMatrix),
    })
    const smConverged =
      (family === 'coaxial_cavity' &&
        Boolean((freshEmSmData as { converged?: boolean } | null)?.converged)) ||
      (planarConvMatched &&
        (freshPlanarAsmConverged?.status === 'completed' ||
          freshPlanarAsmConverged?.status === 'converged'))

    const wgSpecs = resolveWaveguideExportSpecs({
      centerFreqMhz: spec.center_freq_mhz,
      material: cavityConfig.material,
      smConv: planarConvMatched ? freshPlanarAsmConverged?.bestPayload ?? null : null,
      emSceneData,
    })

    const geometryCheck = (() => {
      if (circular) {
        return {
          label: '圆波导 TE₁₁₁ 整机装配',
          ok: Boolean(emSceneData?.mesh_3d),
          detail: emSceneData ? '直径 ' + emSceneData.diameter_mm + ' mm · ' + wgSpecs.metalLabel : '待装配',
        }
      }
      switch (family) {
        case 'coaxial_cavity':
          return {
            label: '3D 同轴腔体已装配',
            ok: Boolean(emSceneData),
            detail: emSceneData
              ? `${cavW.toFixed(1)}×${cavH.toFixed(1)} mm · ${formatDualMaterialLabel(cavityConfig.material, cavityConfig.resonatorMaterial)}`
              : '待装配',
          }
        case 'waveguide_iris':
          return {
            label: '3D 波导膜片腔已装配',
            ok: Boolean(emSceneData),
            detail: emSceneData
              ? `${wgSpecs.bandLabel} (${wgSpecs.aMm.toFixed(2)}×${wgSpecs.bMm.toFixed(2)} mm) · ${wgSpecs.metalLabel}`
              : '待装配',
          }
        case 'siw_cavity':
          return {
            label: 'SIW 3D 腔体几何已就绪',
            ok: Boolean(emSceneData),
            detail: emSceneData
              ? `SIW (${formatSiwShapeLabel(cavityConfig.siwCavityShape)}) · εr=${cavityConfig.substrateEr}, h=${cavityConfig.substrateHeightMm}mm`
              : '待装配',
          }
        case 'planar_lpf':
          return {
            label: '平面低通 3D 几何已就绪',
            ok: Boolean(emSceneData),
            detail: emSceneData
              ? `${formatExportFilterKindShortLabel(cavityConfig.filterKind)} · εr=${cavityConfig.substrateEr}, h=${cavityConfig.substrateHeightMm}mm`
              : '待装配',
          }
        default:
          return {
            label: '微带平面 3D 几何已就绪',
            ok: Boolean(emSceneData),
            detail: emSceneData
              ? `${formatExportFilterKindShortLabel(cavityConfig.filterKind)} · εr=${cavityConfig.substrateEr}, h=${cavityConfig.substrateHeightMm}mm`
              : '待装配',
          }
      }
    })()

    const manufacturingCheck = (() => {
      switch (family) {
        case 'coaxial_cavity':
          return {
            label:
              cavityConfig.postStyle === 'hollow_post'
                ? '中空柱螺钉入孔间隙 ≥ 0.20 mm'
                : '最小螺钉击穿间隙 ≥ 0.70 mm',
            ok: clrOk,
            detail:
              cavityConfig.postStyle === 'hollow_post'
                ? `中空柱入孔 · 最小间隙 ${minClr.toFixed(2)} mm`
                : hasTopCeramic
                  ? `含陶瓷残余气隙 ${minClr.toFixed(2)} mm`
                  : `当前最小间隙 ${minClr.toFixed(2)} mm`,
          }
        case 'waveguide_iris':
          return {
            label: '波导法兰规格与金属腔体材质',
            ok: wgSpecs.aMm > 0 && wgSpecs.bMm > 0,
            detail: `${wgSpecs.bandLabel} · ${wgSpecs.aMm.toFixed(2)}×${wgSpecs.bMm.toFixed(2)} mm · ${wgSpecs.metalLabel}`,
          }
        case 'siw_cavity':
          return {
            label: 'SIW 基材与金属化通孔制程',
            ok: cavityConfig.substrateEr > 1 && cavityConfig.substrateHeightMm > 0,
            detail: `${cavityConfig.substratePreset} (εr=${cavityConfig.substrateEr}) · ${formatPcbProcessTierLabel(cavityConfig.pcbProcessTier)}`,
          }
        case 'planar_lpf':
        default:
          return {
            label: 'PCB 基材与制程等级',
            ok: cavityConfig.substrateEr > 1 && cavityConfig.substrateHeightMm > 0,
            detail: `${cavityConfig.substratePreset} (εr=${cavityConfig.substrateEr}) · ${formatPcbProcessTierLabel(cavityConfig.pcbProcessTier)}`,
          }
      }
    })()

    const asmCheckLabel =
      family === 'coaxial_cavity'
        ? '同轴 ASM Space Mapping 收敛'
        : family === 'waveguide_iris'
          ? '波导膜片 ASM 收敛'
          : family === 'siw_cavity'
            ? 'SIW 腔体 ASM 收敛'
            : family === 'planar_lpf'
              ? '平面 LPF 优化收敛'
              : '微带平面 ASM 收敛'

    const checks = [
      isLpfKind
        ? {
            label: '平面 LPF 原型参数就绪',
            ok: true,
            detail: `N=${order} · fc=${effPlanarFreqs.centerFreqMhz} MHz`,
          }
        : {
            label: '耦合矩阵已综合',
            ok: Boolean(activeMatrix),
            detail: activeMatrix
              ? `N=${order} · ${(goldenTopology ?? spec.topology).toUpperCase()}`
              : '尚未综合',
          },
      {
        label: '目标指标校验',
        ok: maskOk && (isLpfKind || Boolean(activeMatrix)),
        detail: kpis.maskEval && (isLpfKind || activeMatrix)
          ? `${kpis.maskEval.passCount}/${kpis.maskEval.totalCount} (${kpis.maskEval.overall.toUpperCase()})`
          : '无响应数据',
      },
      geometryCheck,
    ]
    if (!circular) {
      checks.push(manufacturingCheck, {
        label: asmCheckLabel,
        ok: smConverged,
        detail: smConverged
          ? planarConvMatched
            ? `ASM 已收敛 (RL ${freshPlanarAsmConverged?.bestRlDb?.toFixed(1) ?? '--'} dB)`
            : '已收敛'
          : freshEmSmData || planarConvMatched
            ? '已保存最优尺寸（未完全达标）'
            : '尚未运行 ASM',
      })
    }
    return {
      family,
      wgSpecs,
      checks,
      rods,
      screws,
      minClr,
      cavW,
      cavH,
      rodDia,
      planarConvMatched,
      effPlanarFreqs,
    }
  }, [
    spec,
    activeMatrix,
    kpis,
    emSceneData,
    freshEmSmData,
    freshPlanarAsmConverged,
    geometry,
    circular,
    cavityConfig,
    freshEmLiveTuneOverrides,
    goldenTopology,
  ])

  const reportReliabilitySummary = useMemo<Record<string, string> | undefined>(() => {
    const out: Record<string, string> = {}
    if (monteCarlo) {
      out['蒙特卡洛统计良率'] = `${monteCarlo.yield_pct.toFixed(1)}% (${monteCarlo.passed_count}/${monteCarlo.num_samples})`
    }
    if (powerHandling && typeof powerHandling.estimated_air_breakdown_power_w === 'number') {
      const safeCw = Math.max(1, Math.round(powerHandling.estimated_air_breakdown_power_w * 0.25))
      out['安全连续波功率 (CW, 6dB 降额)'] = `${safeCw} W（瓶颈腔 ${powerHandling.bottleneck_resonator}）`
    }
    if (thermalDrift) {
      out['温漂频偏 / 通带 RL'] = `${thermalDrift.freq_shift_mhz >= 0 ? '+' : ''}${thermalDrift.freq_shift_mhz.toFixed(2)} MHz (ΔT=${thermalDrift.delta_temp_c}°C) · RL ${thermalDrift.shifted_passband_rl_db.toFixed(1)} dB`
    }
    return Object.keys(out).length > 0 ? out : undefined
  }, [monteCarlo, powerHandling, thermalDrift])

  const reportBenchSummary = useMemo<Record<string, string> | undefined>(() => {
    const out: Record<string, string> = {}
    if (freshCmeResultData && typeof freshCmeResultData.complex_rmse === 'number') {
      out['CME 复数拟合 RMSE'] = `${Number(freshCmeResultData.complex_rmse).toFixed(4)}${freshCmeResultData.converged ? ' (已收敛)' : ''}`
    }
    if (freshCatSessionData && typeof freshCatSessionData.current_passband_rl_db === 'number') {
      out['CAT 调谐步数 / 当前 RL'] = `Step ${Number(freshCatSessionData.step ?? 0)} · ${Number(freshCatSessionData.current_passband_rl_db).toFixed(2)} dB`
    }
    return Object.keys(out).length > 0 ? out : undefined
  }, [freshCmeResultData, freshCatSessionData])

  if (!open) return null

  const passCount = readiness.checks.filter((c) => c.ok).length
  const hasFailedChecks = readiness.checks.some((c) => !c.ok)
  const failedCheckLabels = readiness.checks.filter((c) => !c.ok).map((c) => c.label)
  const family = readiness.family
  const isCoax = family === 'coaxial_cavity'
  const isWaveguide = family === 'waveguide_iris'
  const isSiw = family === 'siw_cavity'
  const isLpfKind = family === 'planar_lpf'
  const isMetallicCavity = isCoax || isWaveguide
  const exportKind = circular ? 'waveguide_circular' : cavityConfig.filterKind
  const hasExportSource = Boolean(geometry)
  const deliveryGeometry = circular && geometry
    ? {
        filter_kind: exportKind,
        order: geometry.order,
        matrix: geometry.matrix,
        center_freq_mhz: geometry.center_freq_mhz,
        bandwidth_mhz: geometry.bandwidth_mhz,
        dual_mode: geometry.dual_mode,
        housing_material: geometry.material,
      }
    : geometry
  const openedFromDiplexer = activeTab === 'diplexer'
  const hasDrDesign = Boolean(wave3FamilyData.dr)
  const hasBandstopDesign = Boolean(wave3FamilyData.bandstop)
  const hasSpecialtyFamilyDesign = hasDrDesign || hasBandstopDesign
  const mainFamilyLabel = circular ? '圆波导 TE₁₁₁' : formatExportFilterKindLabel(cavityConfig.filterKind)

  const specialtyFamilyNames = [
    hasDrDesign ? '介质谐振器 DR (TE₀₁δ)' : null,
    hasBandstopDesign ? '支节带阻 (Bandstop)' : null,
  ].filter((v): v is string => Boolean(v))

  const anyDirectBusy = packBusy || reportBusy || gerberBusy || diagBusy || touchstoneBusy
  const currentCoaxSig = computeCoaxSpecSig(spec, cavityConfig)
  const hasValidCoaxAsm = Boolean(
    coaxAutoAsmSummary?.jobId && coaxAutoAsmSummary.originSig === currentCoaxSig,
  )
  const isCoaxAsmStale = Boolean(
    coaxAutoAsmSummary?.jobId && coaxAutoAsmSummary.originSig !== currentCoaxSig,
  )

  const beginActionController = (): AbortController => {
    actionAbortRef.current?.abort()
    const ctrl = new AbortController()
    actionAbortRef.current = ctrl
    return ctrl
  }

  const handleDownloadReleasePack = async () => {
    if (!hasExportSource || anyDirectBusy) return
    if (hasFailedChecks && !confirmDraftPack) {
      setPackErr('预检存在未通过项：请先勾选确认“生成带风险警示的草稿包”，或修复预检问题后再下载正式签核包。')
      return
    }
    const ctrl = beginActionController()
    setPackBusy(true)
    setPackErr(null)
    try {
      const effectiveSpec = isLpfKind
        ? {
            ...spec,
            filter_type: 'lowpass' as const,
            center_freq_mhz: readiness.effPlanarFreqs.centerFreqMhz,
          }
        : spec
      const blob = await postForBlob(
        '/api/v1/projects/release-pack',
        {
          project_name: spec.name || `${exportKind}_N${spec.order}`,
          filter_kind: exportKind,
          spec: effectiveSpec,
          matrix: isLpfKind ? null : activeMatrix,
          geometry_payload: deliveryGeometry,
          freq_mhz: isLpfKind ? undefined : (response?.freq_mhz ?? undefined),
          s11_db: isLpfKind ? undefined : (response?.s11_db ?? undefined),
          s21_db: isLpfKind ? undefined : (response?.s21_db ?? undefined),
          extra_checks: readiness.checks,
          reliability_summary: reportReliabilitySummary,
          bench_summary: reportBenchSummary,
          response_mode: 'zip',
        },
        { signal: ctrl.signal, timeoutMs: 90_000, fallbackError: 'Release Pack 打包失败' },
      )
      if (ctrl.signal.aborted || !mountedRef.current) return
      const rawSafe = (spec.name || '').replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '')
      const safeName = rawSafe || `${exportKind}_N${spec.order}`
      downloadBinaryBlob(`${safeName}_release_pack.zip`, blob)
      notify('success', `已生成统一工程交付包 (${safeName}_release_pack.zip)`)
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (mountedRef.current) setPackErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (actionAbortRef.current === ctrl) actionAbortRef.current = null
      if (mountedRef.current) setPackBusy(false)
    }
  }

  const handleDownloadDesignReviewHtml = async () => {
    if (!hasExportSource || anyDirectBusy) return
    const ctrl = beginActionController()
    setReportBusy(true)
    setPackErr(null)
    try {
      const effectiveSpec = isLpfKind
        ? {
            ...spec,
            filter_type: 'lowpass' as const,
            center_freq_mhz: readiness.effPlanarFreqs.centerFreqMhz,
          }
        : spec
      const { data } = await postJsonEnvelope<{ filename: string; html: string }>(
        '/api/v1/report/design-review',
        {
          project_name: spec.name || `${exportKind}_N${spec.order}`,
          filter_kind: exportKind,
          spec: effectiveSpec,
          matrix: isLpfKind ? null : activeMatrix,
          freq_mhz: isLpfKind ? undefined : (response?.freq_mhz ?? undefined),
          s11_db: isLpfKind ? undefined : (response?.s11_db ?? undefined),
          s21_db: isLpfKind ? undefined : (response?.s21_db ?? undefined),
          group_delay_ns: isLpfKind ? undefined : (response?.group_delay_ns ?? undefined),
          readiness_checks: readiness.checks,
          reliability_summary: reportReliabilitySummary,
          bench_summary: reportBenchSummary,
          geometry_payload: deliveryGeometry ?? undefined,
          geometry_summary: circular
            ? {
                material: cavityConfig.material,
                mode: cavityConfig.circularDualMode ? 'TE111 正交双模' : 'TE111 单模',
                diameter_mm: emSceneData?.diameter_mm,
                wall_thickness_mm: emSceneData?.wall_thickness_mm,
              }
            : isWaveguide
              ? {
                  material: cavityConfig.material,
                  waveguide_band: readiness.wgSpecs.bandLabel,
                  waveguide_a_mm: readiness.wgSpecs.aMm,
                  waveguide_b_mm: readiness.wgSpecs.bMm,
                }
              : isCoax
                ? {
                    material: cavityConfig.material,
                    resonator_material: cavityConfig.resonatorMaterial,
                    cavity_width_mm: readiness.cavW,
                    cavity_height_mm: readiness.cavH,
                    min_clearance_mm: Number.isFinite(readiness.minClr) ? readiness.minClr : null,
                  }
                : {
                    material: cavityConfig.material,
                    substrate_preset: cavityConfig.substratePreset,
                    substrate_er: cavityConfig.substrateEr,
                    substrate_height_mm: cavityConfig.substrateHeightMm,
                  },
        },
        { signal: ctrl.signal, timeoutMs: 45_000, fallbackError: '设计评审报告生成失败' },
      )
      if (ctrl.signal.aborted || !mountedRef.current) return
      downloadTextBlob(data.filename, data.html, 'text/html;charset=utf-8')
      notify('success', `已生成工程评审报告 (${data.filename})`, '支持浏览器离线打印 / 另存为 PDF')
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (mountedRef.current) setPackErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (actionAbortRef.current === ctrl) actionAbortRef.current = null
      if (mountedRef.current) setReportBusy(false)
    }
  }

  const handleDownloadDiagnosticsBundle = async () => {
    if (anyDirectBusy) return
    const ctrl = beginActionController()
    setDiagBusy(true)
    setPackErr(null)
    try {
      const { data: backendDiag } = await getJsonEnvelope<Record<string, unknown>>(
        '/api/v1/diagnostics/bundle',
        { signal: ctrl.signal, timeoutMs: 15_000, fallbackError: '获取后端诊断信息失败' },
      )
      if (ctrl.signal.aborted || !mountedRef.current) return
      const bundle = {
        exported_at: new Date().toISOString(),
        backend: backendDiag,
        frontend: {
          user_agent: navigator.userAgent,
          viewport: { width: window.innerWidth, height: window.innerHeight },
          filter_kind: exportKind,
          spec,
          has_active_matrix: Boolean(activeMatrix),
          has_em_scene: Boolean(emSceneData),
          readiness_checks: readiness.checks,
        },
      }
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
      const fname = `rf_diagnostics_${stamp}.json`
      downloadTextBlob(fname, JSON.stringify(bundle, null, 2), 'application/json;charset=utf-8')
      notify('success', `已导出故障诊断包 (${fname})`, '已自动脱敏临时认证令牌')
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      if (mountedRef.current) setPackErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (actionAbortRef.current === ctrl) actionAbortRef.current = null
      if (mountedRef.current) setDiagBusy(false)
    }
  }

  const handleDownloadGerberZip = async () => {
    if (!hasExportSource || isMetallicCavity || !geometry || anyDirectBusy) return
    const ctrl = beginActionController()
    setGerberBusy(true)
    setPackErr(null)
    const payload = { ...geometry, fmt: 'gerber_zip' }
    const convMatched = readiness.planarConvMatched
    try {
      const { data } = await postJsonEnvelope<{
        filename?: string
        content_b64?: string
        file_count?: number
      }>('/api/v1/em/geometry/export', payload, {
        signal: ctrl.signal,
        timeoutMs: 45_000,
        fallbackError: 'Gerber 导出失败',
      })
      if (ctrl.signal.aborted || !mountedRef.current) return
      if (!data?.content_b64?.trim()) {
        throw new Error('后端返回的 Gerber 制板包内容为空')
      }
      downloadBase64Blob(
        data.filename || [cavityConfig.filterKind, 'N' + spec.order, 'gerber_pack.zip'].join('_'),
        data.content_b64,
        'application/zip',
      )
      notify(
        'success',
        'Gerber 制板包 (.zip) 已导出',
        `打包 ${data.file_count ?? 9} 个文件（${convMatched ? '已锁定 ASM 收敛尺寸' : '解析初值'}，含 7 层 Gerber/Excellon + BOM/CSV）`,
      )
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      const msg = e instanceof Error ? e.message : 'Gerber 导出失败'
      if (mountedRef.current) setPackErr(msg)
      notify('error', 'Gerber 制板包导出失败', msg)
    } finally {
      if (actionAbortRef.current === ctrl) actionAbortRef.current = null
      if (mountedRef.current) setGerberBusy(false)
    }
  }

  const handleDownloadTouchstone = async () => {
    if (!hasExportSource || anyDirectBusy) return
    setTouchstoneBusy(true)
    setPackErr(null)
    try {
      const ok = await exportTouchstone()
      if (ok && mountedRef.current) {
        setOpen(false)
      }
    } finally {
      if (mountedRef.current) setTouchstoneBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div
        className="fixed inset-0 backdrop-blur-[2px]"
        style={{ background: 'var(--s-backdrop)' }}
        onClick={() => setOpen(false)}
      />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label="工程交付导出中心"
        className="rf-glass-pop relative z-10 w-full max-w-2xl max-h-[90vh] flex flex-col rounded-xl overflow-hidden text-xs"
        style={{
          background: 'var(--s2)',
          border: '1px solid var(--ln3)',
          boxShadow: 'var(--shadow-lg)',
          color: 'var(--t0)',
        }}
      >
        <div
          className="px-4 py-3 flex items-center justify-between shrink-0"
          style={{ background: 'var(--s3)', borderBottom: '1px solid var(--ln)' }}
        >
          <div className="flex items-center gap-2 font-semibold" style={{ color: 'var(--t0)' }}>
            <PackageCheck className="w-4 h-4" style={{ color: 'var(--ac)' }} />
            <span>工程交付导出中心 (V7 Handoff Pack)</span>
            <span
              className="text-[10px] font-mono px-1.5 py-0.5 rounded"
              style={{
                background: 'var(--ac-s)',
                border: '1px solid var(--ac-l)',
                color: 'var(--ac-tx)',
              }}
            >
              预检 {passCount}/{readiness.checks.length}
            </span>
          </div>
          <button
            type="button"
            onClick={() => setOpen(false)}
            className="rf-btn icon sm ghost"
            aria-label="关闭导出中心"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-4 overflow-y-auto">
          {(openedFromDiplexer || hasSpecialtyFamilyDesign) && (
            <div className="rf-banner warn flex-wrap items-start justify-between gap-2">
              <div className="flex items-start gap-2 min-w-0 flex-1">
                <Info className="w-4 h-4 shrink-0 mt-0.5" />
                <div className="space-y-1 text-[11px] leading-snug">
                  <div className="font-semibold">
                    导出范围说明：本导出中心与一键交付包面向主滤波器结构族 — {mainFamilyLabel}
                  </div>
                  {openedFromDiplexer && (
                    <div>
                      当前是从「星形结双工器 (3-Port)」工作台打开：双工器三端口{' '}
                      <code className="rf-mono">.s3p</code> 与 3D <code className="rf-mono">.STEP</code>{' '}
                      请直接在双工器页面顶栏点击「导出 .s3p / 导出 3D STEP」导出。
                    </div>
                  )}
                  {hasSpecialtyFamilyDesign && (
                    <div>
                      检测到已生成的扩展结构族（{specialtyFamilyNames.join(' / ')}）：
                      其独立 3D STEP 模型与开源全波 EM 求解包请在「② 物理与3D结构 → 波导/介质/带阻」底部扩展特种工艺族卡片中单独导出。
                    </div>
                  )}
                </div>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                {openedFromDiplexer && (
                  <button
                    type="button"
                    onClick={() => setOpen(false)}
                    className="rf-btn sm ghost"
                  >
                    返回双工器导出
                  </button>
                )}
                {hasSpecialtyFamilyDesign && (
                  <button
                    type="button"
                    onClick={() => {
                      setOpen(false)
                      const st = useFilterStore.getState()
                      st.setDimensionFormat('waveguide')
                      st.setActiveTab('dimension')
                      st.setActiveStage('em')
                      setTimeout(() => window.dispatchEvent(new CustomEvent('rf-open-p2-families')), 60)
                    }}
                    className="rf-btn sm acc"
                  >
                    前往扩展族卡片
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Unified One-Click Release Pack ZIP Banner */}
          <div
            className="rounded-lg p-3 flex flex-wrap items-center justify-between gap-2"
            style={{ background: 'var(--ac-s)', border: '1px solid var(--ac-l)' }}
          >
            <div className="space-y-0.5 min-w-0">
              <div className="font-semibold flex items-center gap-1.5" style={{ color: 'var(--ac-tx)' }}>
                <Archive className="w-4 h-4 shrink-0" style={{ color: 'var(--ac)' }} />
                <span>一键打包标准工程交付包 (Release Pack .zip)</span>
              </div>
              <div className="text-[10.5px]" style={{ color: 'var(--t2)' }}>
                自动汇总正式签核报告 HTML + 3D STEP/2D DXF +{' '}
                {isCoax
                  ? 'CNC BOM/CSV'
                  : isWaveguide
                    ? '波导 CNC 工艺单/膜片尺寸表'
                    : isSiw
                      ? 'SIW Gerber/Excellon/通孔 BOM'
                      : 'Gerber/Excellon/PCB BOM'}{' '}
                + Touchstone .s2p + SHA-256 清单
              </div>
              {hasFailedChecks && (
                <div className="text-[10.5px] font-semibold" style={{ color: 'var(--er-tx)' }}>
                  ⚠ 预检未通过项：{failedCheckLabels.join('、')} — 默认阻止生成正式签核包
                </div>
              )}
            </div>
            <button
              type="button"
              disabled={!hasExportSource || anyDirectBusy || (hasFailedChecks && !confirmDraftPack)}
              onClick={() => void handleDownloadReleasePack()}
              className="rf-btn pri shrink-0"
              title={
                !hasExportSource
                  ? '请先在阶段 ① 完成当前指标的耦合矩阵综合后再打包交付'
                  : anyDirectBusy
                    ? '已有导出任务正在执行中，请稍候…'
                    : hasFailedChecks && !confirmDraftPack
                      ? '预检存在未通过项：请先勾选下方风险确认，或修复预检项后再生成正式签核包'
                      : hasFailedChecks
                        ? '生成带“含未通过预检项（草稿/风险包）”警示的草稿交付包 (.zip)'
                        : '一键打包评审报告、3D STEP/2D DXF、工艺单、Touchstone 与校验清单 (.zip)'
              }
            >
              {packBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Archive className="w-3.5 h-3.5" />}
              {packBusy
                ? '打包归档中...'
                : hasFailedChecks
                  ? '生成草稿/风险包 .ZIP'
                  : '一键打包 .ZIP'}
            </button>
          </div>
          {hasFailedChecks && (
            <label
              className="flex items-start gap-2 rounded px-2.5 py-2 text-[10.5px] leading-snug cursor-pointer select-none"
              style={{
                background: 'var(--er-s)',
                border: '1px solid var(--er-l)',
                color: 'var(--er-tx)',
              }}
            >
              <input
                type="checkbox"
                checked={confirmDraftPack}
                onChange={(e) => setConfirmDraftPack(e.target.checked)}
                className="mt-0.5 accent-red-500"
              />
              <span>
                我已知晓存在未通过预检项，仍生成带风险警示的草稿包
                <span style={{ color: 'var(--t2)' }}>
                  （报告顶部与 manifest.json 将标注 failed_checks 与 gate_ok=false，不得作为正式签核放行）
                </span>
              </span>
            </label>
          )}
          {circular && (
            <div className="rf-banner info flex flex-wrap items-center justify-between gap-2">
              <span>
                当前结构：圆波导 TE₁₁₁（{cavityConfig.circularDualMode ? '正交双模' : '单模'}）— 支持直接导出圆波导 STEP/DXF/工艺单、设计评审报告与统一交付包；openEMS/Palace 仿真位于阶段 ③。
              </span>
              {activeTab !== 'dimension' && (
                <button
                  type="button"
                  onClick={() => {
                    setOpen(false)
                    setActiveTab('dimension')
                  }}
                  className="rf-btn sm ghost shrink-0"
                >
                  前往圆波导尺寸工作台
                </button>
              )}
            </div>
          )}
          {!hasExportSource && (
            <div className="rf-banner flex flex-wrap items-center justify-between gap-2">
              <span>
                {staleSynthReason
                  ? `当前指标已变更（${staleSynthReason}），请重新综合后再导出图纸和交付包。`
                  : '请先综合当前指标的耦合矩阵，再导出图纸和交付包。'}
              </span>
              <button
                type="button"
                onClick={() => void synthesize()}
                className="rf-btn sm pri shrink-0"
              >
                立即重新综合
              </button>
            </div>
          )}
          {preview?.source === geometry && preview.error && <div className="rf-banner bad">{preview.error}</div>}
          {packErr && <div className="rf-banner bad">{packErr}</div>}

          {/* 5-Item Pre-Flight Checklist */}
          <div
            className="rounded-lg p-3 space-y-2"
            style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
          >
            <div className="text-[11px] font-semibold" style={{ color: 'var(--t1)' }}>
              交付前工程预检清单
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
              {readiness.checks.map((c) => (
                <div
                  key={c.label}
                  className="flex items-center justify-between gap-2 rounded px-2.5 py-1.5"
                  style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
                >
                  <div className="flex items-center gap-1.5 min-w-0">
                    {c.ok ? (
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ok)' }} />
                    ) : (
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--wa)' }} />
                    )}
                    <span className="truncate" style={{ color: 'var(--t0)' }}>
                      {c.label}
                    </span>
                  </div>
                  <span className="font-mono text-[10px] shrink-0" style={{ color: 'var(--t2)' }}>
                    {c.detail}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* 8 Unified Real-Backend Delivery Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <button
              type="button"
              disabled={!hasExportSource || anyDirectBusy}
              onClick={() => void handleDownloadTouchstone()}
              className="rf-card-btn p-2.5 text-left space-y-1"
              title={
                !hasExportSource
                  ? '请先在阶段 ① 完成耦合矩阵综合后再导出 .s2p 曲线'
                  : anyDirectBusy
                    ? '已有导出任务正在执行中，请稍候…'
                    : '导出二端口 Touchstone S 参数文件 (.s2p)'
              }
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--ac-tx)' }}>
                {touchstoneBusy ? (
                  <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" style={{ color: 'var(--ac)' }} />
                ) : (
                  <Download className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
                )}{' '}
                {touchstoneBusy ? '导出 .s2p 中...' : 'Touchstone .s2p'}
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                {isLpfKind ? '平面低通物理模型二端口 S 参数' : '当前调谐矩阵二端口 S 参数'}
              </div>
            </button>

            <button
              type="button"
              onClick={() => {
                exportProjectJson()
                setOpen(false)
              }}
              className="rf-card-btn p-2.5 text-left space-y-1"
              title="保存包含指标、矩阵、物理结构与缓存状态的完整工程文件 (.rfproj)"
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--ok-tx)' }}>
                <Save className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ok)' }} /> 工程 .rfproj
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                指标/矩阵/腔体/全部缓存
              </div>
            </button>

            <button
              type="button"
              disabled={!hasExportSource || drawingBusy}
              onClick={() => triggerEmExport('bom_md')}
              className="rf-card-btn p-2.5 text-left space-y-1"
              title={
                !hasExportSource
                  ? '请先在阶段 ① 完成耦合矩阵综合后再导出工艺清单'
                  : drawingBusy
                    ? '正在生成波导制造图纸或工艺清单，请稍候…'
                    : '导出 Markdown 格式加工工艺单与尺寸清单 (.md)'
              }
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--wa-tx)' }}>
                {drawingBusy ? (
                  <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" style={{ color: 'var(--wa)' }} />
                ) : (
                  <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--wa)' }} />
                )}{' '}
                {drawingBusy
                  ? '生成清单中...'
                  : isCoax
                    ? 'CNC BOM .MD'
                    : isWaveguide
                      ? '波导 CNC BOM .MD'
                      : isSiw
                        ? 'SIW 工艺单 .MD'
                        : isLpfKind
                          ? '低通 PCB 工艺单 .MD'
                          : 'PCB 工艺单 .MD'}
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                {isCoax
                  ? '异质公制攻牙底孔、R角与防破壁'
                  : isWaveguide
                    ? circular
                      ? '圆波导内径、壁厚、调谐螺钉及膜片孔径'
                      : `${readiness.wgSpecs.bandLabel} 标准法兰孔位、膜片窗宽与内角 R 规范`
                    : isSiw
                      ? '基片叠层、金属化通孔围栏 Pitch 与镀覆规范'
                      : isLpfKind
                        ? '低通阻抗段/支节尺寸、板材叠层与蚀刻公差'
                        : '板材叠层、耦合缝隙尺寸与钻孔汇总'}
              </div>
            </button>

            <button
              type="button"
              disabled={!hasExportSource || drawingBusy}
              onClick={() => triggerEmExport('bom_csv')}
              className="rf-card-btn p-2.5 text-left space-y-1"
              title={
                !hasExportSource
                  ? '请先在阶段 ① 完成耦合矩阵综合后再导出尺寸/孔位表'
                  : drawingBusy
                    ? '正在生成波导制造图纸或工艺清单，请稍候…'
                    : '导出 CSV 格式精确尺寸与孔位坐标表 (.csv)'
              }
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--wa-tx)' }}>
                {drawingBusy ? (
                  <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" style={{ color: 'var(--wa)' }} />
                ) : (
                  <FileSpreadsheet className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--wa)' }} />
                )}{' '}
                {drawingBusy
                  ? '生成表格中...'
                  : isCoax
                    ? '孔位表 .CSV'
                    : isWaveguide
                      ? '波导尺寸表 .CSV'
                      : isSiw
                        ? 'SIW 孔位/尺寸 .CSV'
                        : '尺寸/钻孔 .CSV'}
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                {isCoax
                  ? 'CAM/Excel 精确 XY 钻孔坐标表'
                  : isWaveguide
                    ? circular
                      ? '各腔长度、膜片孔径、厚度与轴向位置'
                      : '波导腔长、膜片开窗与法兰安装孔参数表'
                    : isSiw
                      ? 'SIW 通孔阵列 XY 坐标与谐振腔尺寸表'
                      : 'Excel/CAM 元件参数与钻孔刀具表'}
              </div>
            </button>

            <button
              type="button"
              disabled={!hasExportSource || drawingBusy}
              onClick={() => triggerEmExport('step')}
              className="rf-card-btn p-2.5 text-left space-y-1"
              title={
                !hasExportSource
                  ? '请先在阶段 ① 完成耦合矩阵综合后再导出 3D STEP 模型'
                  : drawingBusy
                    ? '正在生成波导制造图纸或工艺清单，请稍候…'
                    : '导出 ISO 10303-21 3D 加工级实体模型 (.step)'
              }
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
                {drawingBusy ? (
                  <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" style={{ color: 'var(--ok)' }} />
                ) : (
                  <FileCode2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ok)' }} />
                )}{' '}
                {drawingBusy ? '生成 STEP 中...' : '3D 实体 .STEP'}
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                {isCoax
                  ? '含 CNC R角解析曲面加工实体'
                  : isWaveguide
                    ? '金属波导腔体、膜片与标准法兰 3D 实体'
                    : isSiw
                      ? 'SIW 金属化通孔阵列与基片 3D 装配体'
                      : isLpfKind
                        ? '平面低通电路水密 3D PCB 装配体'
                        : '微带耦合电路水密 3D PCB 装配体'}
              </div>
            </button>

            <button
              type="button"
              disabled={!hasExportSource || drawingBusy}
              onClick={() => triggerEmExport('dxf')}
              className="rf-card-btn p-2.5 text-left space-y-1"
              title={
                !hasExportSource
                  ? '请先在阶段 ① 完成耦合矩阵综合后再导出 2D DXF 图纸'
                  : drawingBusy
                    ? '正在生成波导制造图纸或工艺清单，请稍候…'
                    : '导出 1:1 比例 2D 工程图纸 (.dxf)'
              }
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
                {drawingBusy ? (
                  <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" style={{ color: 'var(--wa)' }} />
                ) : (
                  <FileCode2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--wa)' }} />
                )}{' '}
                {drawingBusy ? '生成 DXF 中...' : '2D 图纸 .DXF'}
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                {isCoax
                  ? '腔体/圆角/窗口/谐振台轮廓'
                  : isWaveguide
                    ? '波导腔截面、膜片窗口与法兰机械工程图'
                    : isSiw
                      ? '1:1 SIW 通孔围栏、馈电过渡与钻孔工程图'
                      : isLpfKind
                        ? '1:1 低通蚀刻图形、叠层与尺寸标注图'
                        : '1:1 制板工程图+叠层+钻孔与尺寸表'}
              </div>
            </button>

            {!circular && (
              <>
                <button
                  type="button"
                  disabled={!hasExportSource}
                  onClick={() => triggerEmExport('pyaedt')}
                  className="rf-card-btn p-2.5 text-left space-y-1"
                  title={
                    !hasExportSource
                      ? '请先在阶段 ① 完成耦合矩阵综合后再生成 HFSS 脚本'
                      : '生成全参数化 Ansys HFSS pyAEDT 建模与仿真脚本 (.py)'
                  }
                >
                  <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
                    <Code2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} /> HFSS pyAEDT
                  </div>
                  <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                    全参数化 Ansys HFSS 脚本
                  </div>
                </button>

                <button
                  type="button"
                  disabled={!hasExportSource || isMetallicCavity || anyDirectBusy}
                  onClick={() => void handleDownloadGerberZip()}
                  className="rf-card-btn p-2.5 text-left space-y-1"
                  title={
                    isWaveguide
                      ? '金属波导结构无需 PCB Gerber 制板包，请导出 3D STEP 或 2D DXF'
                      : isCoax
                        ? '金属同轴腔体无需 PCB Gerber 制板包，请导出 3D STEP 或 2D DXF'
                        : !hasExportSource
                          ? '请先在阶段 ① 完成耦合矩阵综合后再导出 Gerber 制板包'
                          : anyDirectBusy
                            ? '已有导出任务正在执行中，请稍候…'
                            : '一键导出 7 层 Gerber RS-274X + Excellon 钻孔与 PCB 工艺单 (.zip)'
                  }
                >
                  <div className="flex items-center justify-between gap-1.5 font-semibold" style={{ color: 'var(--ok-tx)' }}>
                    <span className="flex items-center gap-1.5">
                      {gerberBusy ? (
                        <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" style={{ color: 'var(--ok)' }} />
                      ) : (
                        <FileCode2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ok)' }} />
                      )}{' '}
                      {gerberBusy ? '打包 Gerber 中...' : 'Gerber 制板包 (.zip)'}
                    </span>
                    {!isMetallicCavity && readiness.planarConvMatched && !gerberBusy && (
                      <span className="text-[9px] px-1.5 py-0.5 rounded rf-mono" style={{ background: 'var(--ok-s)', color: 'var(--ok)' }}>
                        ASM收敛
                      </span>
                    )}
                  </div>
                  <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                    {isWaveguide
                      ? '金属波导结构无需 PCB Gerber（请使用 STEP/DXF）'
                      : isCoax
                        ? '金属同轴腔体无需 PCB Gerber（请使用 STEP/DXF）'
                        : '一键打包 7 层 RS-274X + Excellon + 工艺单'}
                  </div>
                </button>

                <button
                  type="button"
                  disabled={!activeMatrix || !isCoax || !hasValidCoaxAsm}
                  onClick={() => triggerEmExport('asm_report_html')}
                  className="rf-card-btn p-2.5 text-left space-y-1"
                  title={
                    !isCoax
                      ? 'Auto-ASM 验收报告仅适用于同轴腔体，当前结构请使用右侧「设计评审报告 .HTML」'
                      : !activeMatrix
                        ? '请先在阶段 ① 完成耦合矩阵综合'
                        : isCoaxAsmStale
                          ? '当前规格已变更，历史同轴 Auto-ASM 快照不可签核，请重新运行 Auto-ASM'
                          : !hasValidCoaxAsm
                            ? '尚未运行同轴 Auto-ASM 闭环优化，请先在 ③ HFSS 全波运行一次 Auto-ASM 后再导出'
                            : '导出同轴 Auto-ASM 迭代验收单 (.html)'
                  }
                >
                  <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--ac-tx)' }}>
                    <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} /> ASM 验收报告
                  </div>
                  <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                    {!isCoax
                      ? '仅适用于同轴腔体 Auto-ASM'
                      : isCoaxAsmStale
                        ? '规格已变更，请重新运行 Auto-ASM'
                        : !hasValidCoaxAsm
                          ? '需先在 ③ HFSS 运行 Auto-ASM'
                          : '同轴 Auto-ASM 迭代验收单'}
                  </div>
                </button>
              </>
            )}

            <button
              type="button"
              disabled={!hasExportSource || anyDirectBusy}
              onClick={() => void handleDownloadDesignReviewHtml()}
              className="rf-card-btn p-2.5 text-left space-y-1"
              title={
                !hasExportSource
                  ? '请先在阶段 ① 完成耦合矩阵综合后再生成设计评审报告'
                  : anyDirectBusy
                    ? '已有导出任务正在执行中，请稍候…'
                    : '生成包含矢量响应曲线与尺寸清单的离线可打印工程设计评审报告 (.html)'
              }
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--ok-tx)' }}>
                {reportBusy ? (
                  <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" style={{ color: 'var(--ok)' }} />
                ) : (
                  <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ok)' }} />
                )}{' '}
                {reportBusy ? '生成评审中...' : '设计评审报告 .HTML'}
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                全结构通用 · SVG 曲线 + A4 离线打印
              </div>
            </button>

            <button
              type="button"
              disabled={anyDirectBusy}
              onClick={() => void handleDownloadDiagnosticsBundle()}
              className="rf-card-btn p-2.5 text-left space-y-1"
              title={
                anyDirectBusy
                  ? '已有导出任务正在执行中，请稍候…'
                  : '采集前后端运行环境、工程状态与脱敏诊断日志 (.json)'
              }
            >
              <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t1)' }}>
                {diagBusy ? (
                  <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" style={{ color: 'var(--t2)' }} />
                ) : (
                  <Bug className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t2)' }} />
                )}{' '}
                {diagBusy ? '采集日志中...' : '故障诊断包 .JSON'}
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t2)' }}>
                运行环境 + 脱敏日志 + 工程状态
              </div>
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
