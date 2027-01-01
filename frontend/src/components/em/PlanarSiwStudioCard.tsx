import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  CheckCircle2,
  ChevronDown,
  Download,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Layers,
  Shield,
  Sparkles,
  TriangleAlert,
} from 'lucide-react'
import { extractApiError } from '../../lib/apiClient'
import { downloadBase64Blob, downloadTextBlob } from '../../lib/download'
import {
  buildPlanarOrWaveguideExportPayload,
  isPlanarLpfKind,
  resolveEffectivePlanarFreqs,
} from '../../lib/payloads/planarAndWaveguidePayload'
import {
  computeDesignFingerprint,
  isOriginSigFresh,
  useFilterStore,
} from '../../store/useFilterStore'
import type {
  MicrostripFeedMode,
  PcbProcessTier,
  SiwCavityShape,
  SiwFeedType,
  SubstrateCatalogPayload,
} from './emTypes'
import { NumericInput } from '../NumericInput'

export interface PlanarLpfResponseOverlay {
  freq_mhz: number[]
  s11_db: number[]
  s21_db: number[]
  cutoff_mhz: number
  tz_mhz: number[]
}

export interface PlanarGoalEvalItem {
  freq_mhz: number
  freq_end_mhz?: number | null
  target_rejection_db: number
  before_rejection_db: number
  after_rejection_db: number
  margin_db: number
  passed: boolean
}

export interface PlanarGoalOptOverlay {
  mode: 'lpf' | 'bpf'
  filter_kind: string
  all_goals_met: boolean
  passband_rl_met?: boolean
  supports_tz: boolean
  before_inband_rl_db: number
  after_inband_rl_db: number
  recommended_order: number
  suggested_order?: number | null
  recommended_topology?: string
  recommended_tz_norm?: Array<{ real: number; imag: number }>
  optimized_tz_mhz: number[]
  goal_evals: PlanarGoalEvalItem[]
  before_response: { freq_mhz: number[]; s11_db: number[]; s21_db: number[] }
  after_response: { freq_mhz: number[]; s11_db: number[]; s21_db: number[] }
  summary: string
}

export interface PlanarSiwStudioCardProps {
  refMatrix: number[][] | null
  onRefresh3D: () => void
  onLpfResponse?: (resp: PlanarLpfResponseOverlay | null) => void
  onSynthTelemetry?: (tel: PlanarSiwSynthTelemetry | null) => void
  previewBusy?: boolean
  loading: boolean
}

export interface PlanarSiwSynthTelemetry {
  filter_kind?: string
  cavity_shape?: 'rectangular' | 'circular' | 'hexagonal' | string
  layout?: 'inline' | 'folded_cq' | 'triplet_ct' | 'box_grid' | 'cul_de_sac' | string
  cutoff_dominant_mhz?: number
  lambda_g_mm?: number
  unloaded_q?: number
  estimated_il_db?: number
  spurious_mode_mhz?: number
  via_diameter_mm?: number
  via_pitch_mm?: number
  feed_width_mm?: number
  resonator_width_mm?: number
  a_siw_mm?: number
  cavity_lengths_mm?: number[]
  cavities?: Array<{
    index: number
    center_x_mm: number
    center_y_mm: number
    width_siw_mm: number
    length_siw_mm: number
    effective_dim_mm: number
    via_wall_offset_mm: number
  }>
  apertures?: Array<{
    i: number
    j: number
    m_ij: number
    kind: string
    aperture_width_mm: number
    slot_length_mm?: number
    slot_width_mm?: number
  }>
  feed_mode?: 'tapped' | 'coupled' | string
  feed_auto_switched?: boolean
  feed_switch_reason?: string | null
  tap_offset_mm?: number | null
  io_coupled_gap_in_mm?: number | null
  io_coupled_gap_out_mm?: number | null
  ground_via_diameter_mm?: number | null
  resonator_lengths_mm?: number[]
  coupling_gaps_mm?: number[]
  stages?: Array<Record<string, unknown>>
  lpf_response?: {
    freq_mhz: number[]
    s11_db: number[]
    s21_db: number[]
  }
  feed?: {
    feed_type?: string
    z0_ohm?: number
    feed_width_mm?: number
    feed_length_mm?: number
    taper_width_mm?: number
    taper_length_mm?: number
    cpw_gap_mm?: number
    probe_diameter_mm?: number
    antipad_diameter_mm?: number
    probe_inset_mm?: number
  }
  dfm?: {
    status: string
    rules?: Array<{ rule_id: string; severity: string; title: string; recommendation?: string }>
  }
}

export function PlanarSiwStudioCard({
  refMatrix,
  onRefresh3D,
  onLpfResponse,
  onSynthTelemetry,
  previewBusy = false,
  loading,
}: PlanarSiwStudioCardProps) {
  const spec = useFilterStore((s) => s.spec)
  const setSpec = useFilterStore((s) => s.setSpec)
  const synthesize = useFilterStore((s) => s.synthesize)
  const isSynthesizing = useFilterStore((s) => s.isSynthesizing)
  const cfg = useFilterStore((s) => s.cavityConfig)
  const setCavityConfig = useFilterStore((s) => s.setCavityConfig)

  const [catalog, setCatalog] = useState<SubstrateCatalogPayload | null>(null)
  const [synthData, setSynthData] = useState<PlanarSiwSynthTelemetry | null>(null)
  const [synthErr, setSynthErr] = useState<string | null>(null)
  const [synthBusy, setSynthBusy] = useState(false)
  const [exportBusy, setExportBusy] = useState<string | null>(null)
  const [exportMenuOpen, setExportMenuOpen] = useState(false)
  const [exportMenuPos, setExportMenuPos] = useState<{ top: number; left: number } | null>(null)
  const [statusMsg, setStatusMsg] = useState<{ text: string; isError?: boolean } | null>(null)
  const exportBtnRef = useRef<HTMLButtonElement | null>(null)
  const exportPopupRef = useRef<HTMLDivElement | null>(null)

  const isSiw = cfg.filterKind === 'siw_cavity'
  const isLpfKind = isPlanarLpfKind(cfg.filterKind)
  const isSteppedLpf = isLpfKind
  const { centerFreqMhz: effFreqMhz, bandwidthMhz: effBwMhz } = resolveEffectivePlanarFreqs(
    spec,
    cfg.filterKind,
  )
  const hasRequiredSource = isSteppedLpf || Boolean(refMatrix)
  const synthAbortRef = useRef<AbortController | null>(null)
  const synthEpochRef = useRef(0)
  const onLpfResponseRef = useRef(onLpfResponse)
  onLpfResponseRef.current = onLpfResponse
  const onSynthTelemetryRef = useRef(onSynthTelemetry)
  onSynthTelemetryRef.current = onSynthTelemetry

  useEffect(() => {
    setSynthErr(null)
    setStatusMsg(null)
  }, [cfg.filterKind])

  useEffect(() => {
    if (!exportMenuOpen) return
    const updateMenuPos = () => {
      const rect = exportBtnRef.current?.getBoundingClientRect()
      if (!rect) return
      const menuW = 184
      const menuH = 148
      const left = Math.max(8, Math.min(window.innerWidth - menuW - 8, rect.right - menuW))
      const top =
        rect.bottom + 4 + menuH > window.innerHeight - 8
          ? Math.max(8, rect.top - menuH - 4)
          : rect.bottom + 4
      setExportMenuPos({ top, left })
    }
    updateMenuPos()
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node
      if (exportBtnRef.current?.contains(target) || exportPopupRef.current?.contains(target)) {
        return
      }
      setExportMenuOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        setExportMenuOpen(false)
      }
    }
    window.addEventListener('resize', updateMenuPos)
    window.addEventListener('scroll', updateMenuPos, true)
    window.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey, true)
    return () => {
      window.removeEventListener('resize', updateMenuPos)
      window.removeEventListener('scroll', updateMenuPos, true)
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey, true)
    }
  }, [exportMenuOpen])

  useEffect(() => {
    return () => {
      synthAbortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    let alive = true
    fetch('/api/v1/substrates')
      .then((r) => r.json())
      .then((env) => {
        if (alive && env?.ok && env.data) setCatalog(env.data as SubstrateCatalogPayload)
      })
      .catch(() => {})
    return () => {
      alive = false
    }
  }, [])

  const runLiveSynth = useCallback(async () => {
    if (cfg.filterKind === 'coaxial_cavity' || cfg.filterKind === 'waveguide_iris') return
    if (!isSteppedLpf && !refMatrix) return
    synthAbortRef.current?.abort()
    const controller = new AbortController()
    synthAbortRef.current = controller
    const reqEpoch = ++synthEpochRef.current
    setSynthBusy(true)
    try {
      const endpoint = isSiw ? '/api/v1/dimension/siw' : '/api/v1/dimension/planar'
      const body = isSiw
        ? {
            matrix: refMatrix,
            center_freq_mhz: spec.center_freq_mhz,
            bandwidth_mhz: spec.bandwidth_mhz,
            cavity_shape: cfg.siwCavityShape,
            substrate_preset: cfg.substratePreset,
            er: cfg.substrateEr,
            tan_d: cfg.substrateTanD,
            height_mm: cfg.substrateHeightMm,
            copper_thickness_mm: cfg.copperThicknessMm,
            roughness_rq_um: cfg.roughnessRqUm,
            z0_ohm: cfg.z0Ohm,
            via_diameter_mm: cfg.siwViaDiameterMm,
            via_pitch_mm: cfg.siwViaPitchMm,
            feed_type: cfg.siwFeedType,
            process_tier: cfg.pcbProcessTier,
            min_gap_mm: cfg.pcbMinGapMm,
          }
        : {
            matrix: isSteppedLpf ? null : refMatrix,
            order: spec.order,
            filter_kind: cfg.filterKind,
            center_freq_mhz: effFreqMhz,
            bandwidth_mhz: effBwMhz,
            return_loss_db: spec.return_loss_db,
            substrate_preset: cfg.substratePreset,
            er: cfg.substrateEr,
            tan_d: cfg.substrateTanD,
            height_mm: cfg.substrateHeightMm,
            copper_thickness_mm: cfg.copperThicknessMm,
            roughness_rq_um: cfg.roughnessRqUm,
            z0_ohm: cfg.z0Ohm,
            shield_enabled: cfg.shieldEnabled,
            shield_air_height_mm: cfg.shieldAirHeightMm,
            process_tier: cfg.pcbProcessTier,
            feed_mode: cfg.microstripFeedMode,
            min_gap_mm: cfg.pcbMinGapMm,
            lpf_z_high_ohm: cfg.lpfZHighOhm,
            lpf_z_low_ohm: cfg.lpfZLowOhm,
            radial_angle_deg: cfg.radialAngleDeg,
            radial_butterfly: cfg.radialButterfly,
            spiral_shape: cfg.spiralShape,
            stub_ind_z_ohm: cfg.stubIndZOhm,
            stub_cap_z_ohm: cfg.stubCapZOhm,
            ...(isSteppedLpf && cfg.planarRejectionGoals?.length
              ? {
                  rejection_goals: cfg.planarRejectionGoals.map((g) => ({
                    freq_mhz: g.freqMhz,
                    freq_end_mhz: g.freqEndMhz && g.freqEndMhz > g.freqMhz ? g.freqEndMhz : null,
                    min_rejection_db: g.minRejectionDb,
                  })),
                }
              : {}),
          }
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: controller.signal,
      })
      const rawText = await res.text()
      if (reqEpoch !== synthEpochRef.current) return
      let env: { ok?: boolean; data?: PlanarSiwSynthTelemetry; detail?: unknown } | null = null
      try {
        env = rawText ? (JSON.parse(rawText) as { ok?: boolean; data?: PlanarSiwSynthTelemetry; detail?: unknown }) : null
      } catch {
        env = null
      }
      if (res.ok && env?.ok && env.data) {
        const taggedData: PlanarSiwSynthTelemetry = { ...env.data, filter_kind: cfg.filterKind }
        setSynthData(taggedData)
        onSynthTelemetryRef.current?.(taggedData)
        setSynthErr(null)
        if (isSteppedLpf && env.data.lpf_response && env.data.lpf_response.freq_mhz.length >= 2) {
          const tzs = (env.data.stages ?? [])
            .map((st) => Number(st.f_tz_mhz))
            .filter((v) => Number.isFinite(v) && v > effFreqMhz)
          onLpfResponseRef.current?.({
            freq_mhz: env.data.lpf_response.freq_mhz,
            s11_db: env.data.lpf_response.s11_db,
            s21_db: env.data.lpf_response.s21_db,
            cutoff_mhz: effFreqMhz,
            tz_mhz: tzs,
          })
        } else {
          onLpfResponseRef.current?.(null)
        }
      } else {
        const detail = extractApiError(env, `物理综合失败 (HTTP ${res.status})`)
        setSynthData(null)
        onSynthTelemetryRef.current?.(null)
        onLpfResponseRef.current?.(null)
        setSynthErr(detail)
      }
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return
      if (reqEpoch !== synthEpochRef.current) return
      setSynthData(null)
      onSynthTelemetryRef.current?.(null)
      onLpfResponseRef.current?.(null)
      setSynthErr(e instanceof Error ? e.message : '物理综合请求失败')
    } finally {
      if (reqEpoch === synthEpochRef.current) {
        setSynthBusy(false)
      }
    }
  }, [
    refMatrix,
    isSteppedLpf,
    spec.order,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
    spec.return_loss_db,
    effFreqMhz,
    effBwMhz,
    isSiw,
    cfg.filterKind,
    cfg.siwCavityShape,
    cfg.siwFeedType,
    cfg.siwViaDiameterMm,
    cfg.siwViaPitchMm,
    cfg.substratePreset,
    cfg.substrateEr,
    cfg.substrateTanD,
    cfg.substrateHeightMm,
    cfg.copperThicknessMm,
    cfg.roughnessRqUm,
    cfg.z0Ohm,
    cfg.shieldEnabled,
    cfg.shieldAirHeightMm,
    cfg.pcbProcessTier,
    cfg.microstripFeedMode,
    cfg.pcbMinGapMm,
    cfg.lpfZHighOhm,
    cfg.lpfZLowOhm,
    cfg.radialAngleDeg,
    cfg.radialButterfly,
    cfg.spiralShape,
    cfg.stubIndZOhm,
    cfg.stubCapZOhm,
    cfg.planarRejectionGoals,
  ])

  useEffect(() => {
    setSynthData((prev) => (prev && prev.filter_kind === cfg.filterKind ? prev : null))
    onSynthTelemetryRef.current?.(null)
    if (!isSteppedLpf) {
      onLpfResponseRef.current?.(null)
    }
  }, [cfg.filterKind, isSteppedLpf])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void runLiveSynth()
    }, 180)
    return () => window.clearTimeout(timer)
  }, [runLiveSynth])

  const handleExport = async (fmt: 'gerber_zip' | 'step' | 'dxf' | 'svg' | 'bom' | 'bom_csv') => {
    if (!hasRequiredSource) return
    setExportBusy(fmt)
    setStatusMsg(null)
    try {
      const st = useFilterStore.getState()
      const { payload, usedConverged: convMatched } = buildPlanarOrWaveguideExportPayload({
        cavityConfig: cfg,
        spec,
        refMatrix,
        fmt: fmt === 'bom' || fmt === 'bom_csv' ? undefined : fmt,
        planarAsmConverged: isOriginSigFresh(
          st.planarAsmConvergedOriginSig,
          computeDesignFingerprint(st.spec, st.activeMatrix),
        )
          ? st.planarAsmConverged
          : null,
      })
      if (fmt === 'bom' || fmt === 'bom_csv') {
        const res = await fetch('/api/v1/em/geometry/bom', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        })
        const env = await res.json().catch(() => null)
        if (!res.ok || !env?.ok) {
          throw new Error(extractApiError(env, `BOM 生成失败 (HTTP ${res.status})`))
        }
        if (fmt === 'bom_csv') {
          downloadTextBlob(
            `${cfg.filterKind}_N${spec.order}_dimensions_drill.csv`,
            String(env.data?.csv || ''),
            'text/csv;charset=utf-8',
          )
          setStatusMsg({
            text: `已导出 PCB 尺寸与钻孔明细表 (.csv${convMatched ? '，ASM 收敛尺寸' : ''})`,
          })
        } else {
          downloadTextBlob(
            `${cfg.filterKind}_N${spec.order}_pcb_bom.md`,
            String(env.data?.markdown || ''),
            'text/markdown;charset=utf-8',
          )
          setStatusMsg({
            text: `已导出 PCB 制板工艺单与钻孔表 (.md${convMatched ? '，ASM 收敛尺寸' : ''})`,
          })
        }
      } else {
        const res = await fetch('/api/v1/em/geometry/export', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        })
        const env = await res.json().catch(() => null)
        if (!res.ok || !env?.ok) {
          throw new Error(extractApiError(env, `${fmt.toUpperCase()} 导出失败 (HTTP ${res.status})`))
        }
        if (fmt === 'gerber_zip' && env.data?.content_b64) {
          downloadBase64Blob(
            String(env.data?.filename || `${cfg.filterKind}_N${spec.order}_gerber_pack.zip`),
            String(env.data.content_b64),
            'application/zip',
          )
          setStatusMsg({
            text: `已打包导出 Gerber 制板包 (.zip · 含 ${env.data?.file_count ?? 9} 个文件：7层 Gerber/钻孔 + BOM + CSV，${convMatched ? 'ASM 收敛尺寸' : '解析初值'})`,
          })
        } else {
          downloadTextBlob(
            String(env.data?.filename || `${cfg.filterKind}.${fmt}`),
            String(env.data?.content || ''),
            fmt === 'svg' ? 'image/svg+xml;charset=utf-8' : 'text/plain;charset=utf-8',
          )
          setStatusMsg({
            text: `已导出 ${String(env.data?.filename || fmt.toUpperCase())}`,
          })
        }
      }
    } catch (e) {
      setStatusMsg({
        text: e instanceof Error ? e.message : '导出失败',
        isError: true,
      })
    } finally {
      setExportBusy(null)
    }
  }

  const matrixOrder = refMatrix ? refMatrix.length - 2 : null
  const orderMismatch = !isSteppedLpf && matrixOrder !== null && matrixOrder !== spec.order
  const lastAutoSynthSigRef = useRef<string | null>(null)

  // Automatically re-synthesize coupling matrix when inline spec.order changes (bounded to 1 attempt per spec signature)
  useEffect(() => {
    if (!orderMismatch) {
      lastAutoSynthSigRef.current = null
      return
    }
    if (isSynthesizing) return
    const sig = `${spec.order}|${spec.topology}|${spec.center_freq_mhz}|${spec.bandwidth_mhz}|${spec.return_loss_db}`
    if (lastAutoSynthSigRef.current === sig) return
    const timer = window.setTimeout(() => {
      lastAutoSynthSigRef.current = sig
      void synthesize().then((ok) => {
        if (ok) onRefresh3D()
      })
    }, 320)
    return () => window.clearTimeout(timer)
  }, [orderMismatch, spec.order, spec.topology, spec.center_freq_mhz, spec.bandwidth_mhz, spec.return_loss_db, isSynthesizing, synthesize, onRefresh3D])

  const activePreset = catalog?.substrates.find((s) => s.id === cfg.substratePreset)
  const activeSynthData =
    synthData && synthData.filter_kind === cfg.filterKind ? synthData : null
  const dfm = activeSynthData?.dfm as
    | { status: string; rules?: Array<{ rule_id: string; severity: string; title: string; message: string }> }
    | undefined
  const siwLayoutLabels: Record<string, string> = {
    inline: '直列 Inline',
    folded_cq: 'U形折叠 CQ',
    triplet_ct: '级联三元组 CT',
    box_grid: '盒型 Box',
    cul_de_sac: '盲端 Cul-de-Sac',
  }

  return (
    <div
      className="rounded-lg p-2.5 space-y-2.5 text-[11px]"
      style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
    >
      {/* Header + Topology Switcher + 1-click actions */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
          <Layers className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
          <select
            className="rf-inp w-auto font-semibold text-[11px]"
            value={cfg.filterKind}
            onChange={(e) => {
              const nextKind = e.target.value as typeof cfg.filterKind
              setCavityConfig(
                nextKind === 'microstrip_spiral_lc'
                  ? { filterKind: nextKind, spiralShape: 't_stub' }
                  : { filterKind: nextKind },
              )
            }}
            title="切换工程常用平面微带 / SIW 模型（仅保留实战高频拓扑）"
          >
            <optgroup label="微带带通滤波器 (BPF)">
              <option value="microstrip_hairpin">微带发夹滤波器 (Hairpin)</option>
              <option value="microstrip_coupled_line">微带平行耦合滤波器 (Coupled-Line)</option>
              <option value="microstrip_open_loop">微带开环谐振器 (Open-Loop)</option>
              <option value="microstrip_interdigital">微带交指通孔滤波器 (Interdigital)</option>
              <option value="microstrip_stub_lc">微带支节 LC 谐振器 (Stub-LC)</option>
            </optgroup>
            <optgroup label="微带低通滤波器 (LPF · 无需矩阵)">
              <option value="microstrip_stepped_lpf">微带高低阻低通 (Stepped-Z LPF)</option>
              <option value="microstrip_radial_stub">扇形/蝴蝶支节电容低通 (Radial Stub)</option>
              <option value="microstrip_spiral_lc">半集总 T 形支节 LC 低通 (Semi-Lumped T-Stub)</option>
            </optgroup>
            <optgroup label="基片集成波导 (SIW)">
              <option value="siw_cavity">基片集成波导 (SIW Cavity)</option>
            </optgroup>
          </select>
          <span className="hidden 2xl:inline text-[10px] font-normal" style={{ color: 'var(--t3)' }}>
            步骤 1 指标选型 → 2 板材与拓扑微调 → 3 尺寸表与 3D/2D 校验 → ③ 全波仿真与制板出图
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={onRefresh3D}
            disabled={loading || previewBusy}
            className="rf-btn sm"
            title="根据当前参数立即重新生成 3D / 2D 实体几何"
          >
            <Sparkles className="h-3 w-3" style={{ color: 'var(--ac)' }} />
            {previewBusy ? '装配中…' : '刷新 3D'}
          </button>
          <button
            type="button"
            onClick={() => void handleExport('gerber_zip')}
            disabled={exportBusy !== null || !hasRequiredSource}
            className="rf-btn sm pri"
            title="一键打包导出 7 层 Gerber RS-274X + Excellon 2 钻孔 + PCB 制板工艺单与尺寸表 (.zip)"
          >
            <Download className="h-3 w-3" />
            {exportBusy === 'gerber_zip' ? '打包中…' : 'Gerber 制板包'}
          </button>
          <div className="relative">
            <button
              ref={exportBtnRef}
              type="button"
              onClick={() => setExportMenuOpen((v) => !v)}
              disabled={exportBusy !== null || !hasRequiredSource}
              className="rf-btn sm"
              aria-expanded={exportMenuOpen}
              aria-haspopup="menu"
              title="导出 DXF / STEP / 工艺单 / CSV 等制板文件（矢量 SVG 与打印在 2D 工程图页签）"
            >
              <span>{exportBusy && exportBusy !== 'gerber_zip' ? '导出中…' : '更多导出'}</span>
              <ChevronDown className="h-3 w-3" />
            </button>
            {exportMenuOpen &&
              exportMenuPos &&
              createPortal(
                <div
                  ref={exportPopupRef}
                  role="menu"
                  className="rf-glass-pop fixed w-46 rounded-lg shadow-xl py-1 z-50 text-[11px]"
                  style={{
                    top: `${exportMenuPos.top}px`,
                    left: `${exportMenuPos.left}px`,
                    background: 'var(--s3)',
                    border: '1px solid var(--ln3)',
                  }}
                >
                  {(
                    [
                      ['dxf', '.DXF 2D 工程图纸', FileCode2],
                      ['step', '.STEP 3D CAD 实体', FileCode2],
                      ['bom', 'PCB 制板工艺单 (.md)', FileText],
                      ['bom_csv', '尺寸与钻孔表 (.csv)', FileSpreadsheet],
                    ] as const
                  ).map(([fmt, label, Icon]) => (
                    <button
                      key={fmt}
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setExportMenuOpen(false)
                        void handleExport(fmt)
                      }}
                      className="w-full px-2.5 py-1.5 text-left rf-hover-row flex items-center gap-2 cursor-pointer"
                      style={{ color: 'var(--t1)' }}
                    >
                      <Icon className="h-3.5 w-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
                      <span>{label}</span>
                    </button>
                  ))}
                </div>,
                document.body,
              )}
          </div>
        </div>
      </div>

      {synthErr && (
        <div className="rf-banner bad flex items-center gap-1.5">
          <TriangleAlert className="h-3.5 w-3.5 shrink-0" />
          <span>当前板材/频率综合受限：{synthErr}（请调宽带宽、换薄基板或调整极限线距）</span>
        </div>
      )}

      {/* Inline Electrical Target & Order Bar (synced with Stage ① global spec) */}
      <div
        className="flex flex-wrap items-center gap-2 rounded px-2 py-1.5"
        style={{ background: 'var(--s0)', border: '1px solid var(--ln2)' }}
      >
        <span className="text-[10.5px] font-semibold shrink-0" style={{ color: 'var(--t2)' }}>
          电气目标
        </span>
        <label className="inline-flex items-center gap-1 text-[10.5px]" style={{ color: 'var(--t2)' }}>
          <span>阶数 N</span>
          <NumericInput
            min={2}
            max={16}
            step={1}
            integer
            value={spec.order}
            onChange={(v) => setSpec({ order: Math.round(v) })}
            className="rf-inp sm w-12 text-right"
          />
        </label>
        {isSteppedLpf ? (
          <label className="inline-flex items-center gap-1 text-[10.5px]" style={{ color: 'var(--t2)' }}>
            <span>截止 f_c (MHz)</span>
            <NumericInput
              min={10}
              max={100000}
              step={50}
              precision={1}
              value={effFreqMhz}
              onChange={(v) =>
                setSpec(spec.filter_type === 'lowpass' ? { bandwidth_mhz: v } : { center_freq_mhz: v })
              }
              className="rf-inp sm w-20 text-right"
            />
          </label>
        ) : (
          <>
            <label className="inline-flex items-center gap-1 text-[10.5px]" style={{ color: 'var(--t2)' }}>
              <span>f₀ (MHz)</span>
              <NumericInput
                min={50}
                max={300000}
                step={100}
                precision={1}
                value={spec.center_freq_mhz}
                onChange={(v) => setSpec({ center_freq_mhz: v })}
                className="rf-inp sm w-20 text-right"
              />
            </label>
            <label className="inline-flex items-center gap-1 text-[10.5px]" style={{ color: 'var(--t2)' }}>
              <span>BW (MHz)</span>
              <NumericInput
                min={1}
                max={100000}
                step={10}
                precision={1}
                value={spec.bandwidth_mhz}
                onChange={(v) => setSpec({ bandwidth_mhz: v })}
                className="rf-inp sm w-18 text-right"
              />
            </label>
          </>
        )}
        <label className="inline-flex items-center gap-1 text-[10.5px]" style={{ color: 'var(--t2)' }}>
          <span>RL (dB)</span>
          <NumericInput
            min={8}
            max={40}
            step={1}
            precision={1}
            value={spec.return_loss_db}
            onChange={(v) => setSpec({ return_loss_db: v })}
            className="rf-inp sm w-14 text-right"
          />
        </label>
        <span
          className={`rf-tag ${orderMismatch ? 'am' : 'em'}`}
          title={
            cfg.filterKind === 'microstrip_coupled_line'
              ? '平行耦合线 3D 含 N 根紫铜谐振条 + 2 根金色输入/输出耦合臂'
              : '3D 装配阶数与当前设置实时对齐'
          }
        >
          {orderMismatch
            ? `同步 N=${spec.order} 阶中…`
            : `3D: N=${isSteppedLpf ? spec.order : (matrixOrder ?? spec.order)} 阶`}
        </span>
        <button
          type="button"
          disabled={isSynthesizing}
          onClick={() => {
            if (isSteppedLpf) {
              onRefresh3D()
            } else {
              void synthesize().then(() => onRefresh3D())
            }
          }}
          className="rf-btn sm acc ml-auto"
          title={
            isSteppedLpf
              ? '按当前低通阶数、截止频率与回波损耗刷新物理 ABCD 与 3D/2D 尺寸'
              : '按当前阶数、频率、带宽与回波损耗重新综合耦合矩阵并更新 3D 微带/SIW 尺寸'
          }
        >
          {isSynthesizing ? '综合中...' : '应用指标并重算'}
        </button>
      </div>

      {/* Row 1: Commercial Substrate + Thickness + Z0 + Copper/Roughness */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-2">
        <label className="flex flex-col gap-1">
          <span style={{ color: 'var(--t2)' }}>商业射频板材 (Substrate)</span>
          <select
            className="rf-inp"
            value={cfg.substratePreset}
            onChange={(e) => {
              const pid = e.target.value
              const p = catalog?.substrates.find((item) => item.id === pid)
              if (p) {
                const rProf = catalog?.roughness_profiles.find((r) => r.id === p.default_roughness_id)
                setCavityConfig({
                  substratePreset: p.id,
                  substrateEr: p.er,
                  substrateTanD: p.tan_d,
                  substrateHeightMm: p.default_thickness_mm,
                  copperThicknessMm: Number((p.default_copper_oz * 0.035).toFixed(4)),
                  roughnessId: p.default_roughness_id,
                  roughnessRqUm: rProf?.rq_um ?? cfg.roughnessRqUm,
                })
              } else {
                setCavityConfig({ substratePreset: pid })
              }
            }}
          >
            {(catalog?.substrates ?? []).map((s) => (
              <option key={s.id} value={s.id}>
                {s.name} (εr={s.er}, tanδ={s.tan_d})
              </option>
            ))}
            <option value="custom">自定义介质 (Custom)</option>
          </select>
        </label>

        <div className="flex flex-col gap-1">
          <span style={{ color: 'var(--t2)' }}>板厚 h (mm) / εr / tanδ</span>
          <div className="flex flex-wrap items-center gap-1">
            <span className="text-[9.5px] shrink-0" style={{ color: 'var(--t3)' }}>h</span>
            <NumericInput
              min={0.05}
              max={10}
              step={0.05}
              precision={3}
              value={cfg.substrateHeightMm}
              onChange={(v) => setCavityConfig({ substrateHeightMm: v })}
              title="基片厚度 h (mm)"
              className="rf-inp w-14"
            />
            <span className="text-[9.5px] shrink-0" style={{ color: 'var(--t3)' }}>εr</span>
            <NumericInput
              min={1.0}
              max={50}
              step={0.05}
              precision={2}
              value={cfg.substrateEr}
              onChange={(v) => setCavityConfig({ substrateEr: v, substratePreset: 'custom' })}
              title="相对介电常数 εr"
              className="rf-inp w-14"
            />
            <span className="text-[9.5px] shrink-0" style={{ color: 'var(--t3)' }}>tanδ</span>
            <NumericInput
              min={0}
              max={0.2}
              step={0.0005}
              precision={4}
              value={cfg.substrateTanD}
              onChange={(v) => setCavityConfig({ substrateTanD: v, substratePreset: 'custom' })}
              title="介质损耗角正切 tanδ"
              className="rf-inp w-16"
            />
          </div>
          {activePreset && (
            <div className="flex flex-wrap gap-1 pt-0.5">
              {activePreset.standard_thicknesses_mm.slice(0, 5).map((th) => (
                <button
                  key={th}
                  type="button"
                  onClick={() => setCavityConfig({ substrateHeightMm: th })}
                  className={`px-1.5 py-0.5 rounded text-[9.5px] rf-mono ${
                    Math.abs(cfg.substrateHeightMm - th) < 1e-3 ? 'font-semibold' : ''
                  }`}
                  style={{
                    background:
                      Math.abs(cfg.substrateHeightMm - th) < 1e-3 ? 'var(--ac-s)' : 'var(--s2)',
                    color: Math.abs(cfg.substrateHeightMm - th) < 1e-3 ? 'var(--ac)' : 'var(--t2)',
                    border: '1px solid var(--ln2)',
                  }}
                >
                  {th} mm
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="flex flex-col gap-1">
          <span style={{ color: 'var(--t2)' }}>系统特征阻抗 Z0 (Ω)</span>
          <div className="flex items-center gap-1">
            {[50, 75].map((z) => (
              <button
                key={z}
                type="button"
                onClick={() => setCavityConfig({ z0Ohm: z })}
                className={`rf-btn sm ${Math.abs(cfg.z0Ohm - z) < 0.1 ? 'on' : ''}`}
              >
                {z} Ω
              </button>
            ))}
            <NumericInput
              min={15}
              max={150}
              step={1}
              precision={1}
              value={cfg.z0Ohm}
              onChange={(v) => setCavityConfig({ z0Ohm: v })}
              className="rf-inp w-16"
            />
          </div>
        </div>

        <label className="flex flex-col gap-1">
          <span style={{ color: 'var(--t2)' }}>铜箔粗糙度 (Groiss Rq, µm)</span>
          <select
            className="rf-inp"
            value={cfg.roughnessId}
            onChange={(e) => {
              const rid = e.target.value
              const prof = catalog?.roughness_profiles.find((r) => r.id === rid)
              setCavityConfig({
                roughnessId: rid,
                roughnessRqUm: prof?.rq_um ?? cfg.roughnessRqUm,
              })
            }}
          >
            {(catalog?.roughness_profiles ?? [
              { id: 'smooth', label: 'Smooth Thin-Film (0.05 µm)', rq_um: 0.05 },
              { id: 'hvlp', label: 'HVLP Foil (0.35 µm)', rq_um: 0.35 },
              { id: 'vlp', label: 'VLP Foil (0.60 µm)', rq_um: 0.6 },
              { id: 'rtf', label: 'RTF Foil (1.10 µm)', rq_um: 1.1 },
              { id: 'ed', label: 'ED Foil (1.80 µm)', rq_um: 1.8 },
            ]).map((r) => (
              <option key={r.id} value={r.id}>
                {r.label}
              </option>
            ))}
          </select>
          <span className="rf-mono text-[9.5px] truncate" style={{ color: 'var(--t3)' }}>
            Cu {(cfg.copperThicknessMm * 1000).toFixed(1)} µm ({cfg.copperThicknessMm.toFixed(4)} mm) · σ=5.8×10⁷ S/m · k≈391 W/(m·K)
          </span>
        </label>
      </div>

      {/* Row 2: SIW-specific OR Microstrip-specific Controls */}
      {isSiw ? (
        <div
          className="grid grid-cols-1 md:grid-cols-4 gap-2 rounded-md p-2"
          style={{ background: 'var(--s2)', border: '1px solid var(--ln2)' }}
        >
          <div className="flex flex-col gap-1">
            <span style={{ color: 'var(--t2)' }}>SIW 谐振腔形状</span>
            <div className="flex flex-wrap items-center gap-1">
              {(
                [
                  ['rectangular', '矩形 TE101'],
                  ['circular', '圆形 TM010'],
                  ['hexagonal', '六边形'],
                ] as Array<[SiwCavityShape, string]>
              ).map(([sh, lbl]) => (
                <button
                  key={sh}
                  type="button"
                  onClick={() => setCavityConfig({ siwCavityShape: sh })}
                  className={`rf-btn sm ${cfg.siwCavityShape === sh ? 'on' : ''}`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <span style={{ color: 'var(--t2)' }}>端口馈电过渡</span>
            <select
              className="rf-inp"
              value={cfg.siwFeedType}
              onChange={(e) => setCavityConfig({ siwFeedType: e.target.value as SiwFeedType })}
            >
              <option value="microstrip_taper">微带线性渐变 (Microstrip Taper)</option>
              <option value="gcpw_taper">接地共面波导 (GCPW Taper)</option>
              <option value="coax_probe">底部垂直同轴探针 (Coax Probe)</option>
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <span style={{ color: 'var(--t2)' }}>金属化通孔 d / 节距 p (mm)</span>
            <div className="flex flex-wrap items-center gap-1">
              <NumericInput
                min={0.1}
                max={2.0}
                step={0.05}
                precision={2}
                value={cfg.siwViaDiameterMm ?? Number(activeSynthData?.via_diameter_mm ?? 0.3)}
                onChange={(v) => setCavityConfig({ siwViaDiameterMm: v })}
                className="rf-inp w-16"
              />
              <span style={{ color: 'var(--t3)' }}>/</span>
              <NumericInput
                min={0.2}
                max={4.0}
                step={0.05}
                precision={2}
                value={cfg.siwViaPitchMm ?? Number(activeSynthData?.via_pitch_mm ?? 0.55)}
                onChange={(v) => setCavityConfig({ siwViaPitchMm: v })}
                className="rf-inp w-16"
              />
              <button
                type="button"
                onClick={() => setCavityConfig({ siwViaDiameterMm: null, siwViaPitchMm: null })}
                className="rf-btn sm ghost"
                title="恢复按频率/板厚自动推荐通孔直径与节距"
              >
                自动
              </button>
            </div>
          </div>

          <div className="flex flex-col justify-center gap-1">
            <label className="inline-flex items-center gap-1.5 cursor-pointer" style={{ color: 'var(--t1)' }}>
              <input
                type="checkbox"
                checked={cfg.siwEquivalentWallMode}
                onChange={(e) => setCavityConfig({ siwEquivalentWallMode: e.target.checked })}
              />
              <span>Stage-1 等效实心壁模式（HFSS 4-6× 粗网格加速）</span>
            </label>
            <div className="flex flex-wrap items-center gap-2">
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
                工艺等级:
                <select
                  className="rf-inp sm w-auto"
                  value={cfg.pcbProcessTier}
                  onChange={(e) => {
                    const tier = e.target.value as PcbProcessTier
                    const defaultGap = tier === 'standard_pcb' ? 0.1 : tier === 'thin_film' ? 0.025 : 0.08
                    setCavityConfig({ pcbProcessTier: tier, pcbMinGapMm: defaultGap })
                  }}
                >
                  <option value="standard_pcb">常规 PCB (≥ 0.10 mm)</option>
                  <option value="rf_precision_pcb">精密射频 PCB (≥ 0.08 mm)</option>
                  <option value="thin_film">薄膜陶瓷工艺 (≥ 0.025 mm)</option>
                </select>
              </label>
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }} title="PCB 极限线宽/缝宽下限 (mm)">
                极限缝宽:
                <NumericInput
                  min={0.025}
                  max={0.5}
                  step={0.01}
                  precision={3}
                  value={cfg.pcbMinGapMm}
                  onChange={(v) => setCavityConfig({ pcbMinGapMm: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>mm</span>
              </label>
            </div>
          </div>
        </div>
      ) : (
        <div
          className="flex flex-wrap items-center gap-3 rounded-md p-2"
          style={{ background: 'var(--s2)', border: '1px solid var(--ln2)' }}
        >
          <label className="inline-flex items-center gap-1.5 cursor-pointer" style={{ color: 'var(--t1)' }}>
            <input
              type="checkbox"
              checked={cfg.shieldEnabled}
              onChange={(e) => setCavityConfig({ shieldEnabled: e.target.checked })}
            />
            <Shield className="h-3.5 w-3.5" style={{ color: 'var(--ac)' }} />
            <span>金属屏蔽盒 (Shield Enclosure)</span>
          </label>
          {cfg.shieldEnabled && (
            <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
              盖板净空 H_air (mm):
              <NumericInput
                min={1.0}
                max={40.0}
                step={0.5}
                precision={2}
                value={cfg.shieldAirHeightMm}
                onChange={(v) => setCavityConfig({ shieldAirHeightMm: v })}
                className="rf-inp sm w-16"
              />
            </label>
          )}
          {(cfg.filterKind === 'microstrip_coupled_line' || cfg.filterKind === 'microstrip_hairpin') && (
            <label
              className="inline-flex items-center gap-1.5"
              style={{ color: 'var(--t2)' }}
              title="当首尾端耦缝宽低于 PCB 极限蚀刻能力（如 0.08 mm）时，自动改用 50Ω 抽头馈电"
            >
              馈电方式:
              <select
                className="rf-inp sm w-auto"
                value={cfg.microstripFeedMode}
                onChange={(e) =>
                  setCavityConfig({ microstripFeedMode: e.target.value as MicrostripFeedMode })
                }
              >
                <option value="auto">自动防细缝 (&lt; 极限转抽头)</option>
                <option value="tapped">50Ω 抽头馈电</option>
                <option value="coupled">端耦臂馈电</option>
              </select>
            </label>
          )}
          {cfg.filterKind === 'microstrip_stub_lc' && (
            <div className="flex flex-wrap items-center gap-2">
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }} title="接地短路感性支节特征阻抗 Z_L (Ω)">
                感性支节 Z_L:
                <NumericInput
                  min={40}
                  max={120}
                  step={5}
                  precision={0}
                  value={cfg.stubIndZOhm}
                  onChange={(v) => setCavityConfig({ stubIndZOhm: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>Ω</span>
              </label>
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }} title="开路加载容性贴片特征阻抗 Z_C (Ω)">
                容性加载 Z_C:
                <NumericInput
                  min={15}
                  max={60}
                  step={2}
                  precision={0}
                  value={cfg.stubCapZOhm}
                  onChange={(v) => setCavityConfig({ stubCapZOhm: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>Ω</span>
              </label>
            </div>
          )}
          {cfg.filterKind === 'microstrip_radial_stub' && (
            <div className="flex flex-wrap items-center gap-2">
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }} title="扇形电容支节张角 α (Giannini/Atwater 径向传输线模型)">
                扇形张角 α:
                <NumericInput
                  min={35}
                  max={115}
                  step={5}
                  precision={0}
                  value={cfg.radialAngleDeg}
                  onChange={(v) => setCavityConfig({ radialAngleDeg: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>°</span>
              </label>
              <label className="inline-flex items-center gap-1 cursor-pointer" style={{ color: 'var(--t1)' }}>
                <input
                  type="checkbox"
                  checked={cfg.radialButterfly}
                  onChange={(e) => setCavityConfig({ radialButterfly: e.target.checked })}
                />
                <span>蝴蝶双扇对称</span>
              </label>
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }} title="串联高阻感性微带阻抗 Z_high (Ω)">
                感性线 Z_H:
                <NumericInput
                  min={65}
                  max={150}
                  step={5}
                  precision={0}
                  value={cfg.lpfZHighOhm}
                  onChange={(v) => setCavityConfig({ lpfZHighOhm: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>Ω</span>
              </label>
            </div>
          )}
          {cfg.filterKind === 'microstrip_spiral_lc' && (
            <div className="flex flex-wrap items-center gap-2">
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }} title="串联高阻主线与支节颈特征阻抗 Z_H (Ω)">
                主线/颈部 Z_H:
                <NumericInput
                  min={65}
                  max={150}
                  step={5}
                  precision={0}
                  value={cfg.lpfZHighOhm}
                  onChange={(v) => setCavityConfig({ lpfZHighOhm: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>Ω</span>
              </label>
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }} title="并联低阻矩形电容贴片特征阻抗 Z_L (Ω)">
                电容贴片 Z_L:
                <NumericInput
                  min={12}
                  max={40}
                  step={2}
                  precision={0}
                  value={cfg.lpfZLowOhm}
                  onChange={(v) => setCavityConfig({ lpfZLowOhm: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>Ω</span>
              </label>
            </div>
          )}
          {cfg.filterKind === 'microstrip_stepped_lpf' && (
            <div className="flex flex-wrap items-center gap-2">
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
                高阻 Z_H:
                <NumericInput
                  min={65}
                  max={160}
                  step={5}
                  precision={0}
                  value={cfg.lpfZHighOhm}
                  onChange={(v) => setCavityConfig({ lpfZHighOhm: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>Ω</span>
              </label>
              <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }}>
                低阻 Z_L:
                <NumericInput
                  min={12}
                  max={40}
                  step={2}
                  precision={0}
                  value={cfg.lpfZLowOhm}
                  onChange={(v) => setCavityConfig({ lpfZLowOhm: v })}
                  className="rf-inp sm w-14 text-right"
                />
                <span>Ω</span>
              </label>
            </div>
          )}
          <div className="flex flex-wrap items-center gap-2 ml-auto">
            <label className="inline-flex items-center gap-1" style={{ color: 'var(--t2)' }} title="PCB 极限蚀刻线宽/缝宽能力 (mm)">
              极限线距:
              <NumericInput
                min={0.025}
                max={0.5}
                step={0.01}
                precision={3}
                value={cfg.pcbMinGapMm}
                onChange={(v) => setCavityConfig({ pcbMinGapMm: v })}
                className="rf-inp sm w-14 text-right"
              />
              <span>mm</span>
            </label>
            <label className="inline-flex items-center gap-1.5" style={{ color: 'var(--t2)' }}>
              PCB 工艺等级:
              <select
                className="rf-inp sm w-auto"
                value={cfg.pcbProcessTier}
                onChange={(e) => {
                  const tier = e.target.value as PcbProcessTier
                  const defaultGap = tier === 'standard_pcb' ? 0.1 : tier === 'thin_film' ? 0.025 : 0.08
                  setCavityConfig({ pcbProcessTier: tier, pcbMinGapMm: defaultGap })
                }}
              >
                <option value="standard_pcb">常规 PCB (≥ 0.10 mm)</option>
                <option value="rf_precision_pcb">精密射频 PCB (≥ 0.08 mm)</option>
                <option value="thin_film">薄膜陶瓷工艺 (≥ 0.025 mm)</option>
              </select>
            </label>
          </div>
        </div>
      )}

      {/* Row 3: Live Synthesis KPIs + PCB/SIW DFM Summary + Production Delivery Downloads */}
      <div className="flex flex-wrap items-center gap-2 pt-0.5">
        {activeSynthData && (
          <div className="flex flex-wrap items-center gap-2 text-[10.5px] rf-mono">
            {isSiw && activeSynthData.layout && (
              <span
                className="rf-tag cy font-sans"
                title={`SIW 物理谐振腔排布: ${siwLayoutLabels[activeSynthData.layout] ?? activeSynthData.layout}`}
              >
                {siwLayoutLabels[activeSynthData.layout] ?? activeSynthData.layout}
              </span>
            )}
            <span className="px-2 py-0.5 rounded" style={{ background: 'var(--s2)', color: 'var(--t0)' }}>
              Qu={Number(activeSynthData.unloaded_q ?? 0).toFixed(0)}
            </span>
            <span className="px-2 py-0.5 rounded" style={{ background: 'var(--s2)', color: 'var(--t0)' }}>
              预估IL={Number(activeSynthData.estimated_il_db ?? 0).toFixed(2)} dB
            </span>
            {typeof activeSynthData.feed_switch_reason === 'string' && activeSynthData.feed_switch_reason && (
              <span
                className={`rf-tag ${activeSynthData.feed_auto_switched ? 'em' : 'cy'}`}
                title={activeSynthData.feed_switch_reason}
              >
                {activeSynthData.feed_auto_switched
                  ? '✓ 极限工艺保护已生效'
                  : isLpfKind
                    ? `截止 fc=${effFreqMhz.toFixed(0)} MHz`
                    : activeSynthData.feed_mode === 'tapped' && Number(activeSynthData.tap_offset_mm ?? 0) > 0
                      ? `抽头 t=${Number(activeSynthData.tap_offset_mm ?? 0).toFixed(2)}mm`
                      : '端耦馈电'}
              </span>
            )}
            {isSiw && activeSynthData.spurious_mode_mhz && (
              <span className="px-2 py-0.5 rounded" style={{ background: 'var(--s2)', color: 'var(--t0)' }}>
                寄生模={(Number(activeSynthData.spurious_mode_mhz) / 1000).toFixed(2)} GHz
              </span>
            )}
            <span className="px-2 py-0.5 rounded" style={{ background: 'var(--s2)', color: 'var(--t1)' }}>
              馈线W={Number((isSiw ? activeSynthData.feed?.feed_width_mm : activeSynthData.feed_width_mm) ?? 0).toFixed(3)} mm
            </span>
            {dfm && (
              <span
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded font-sans font-medium"
                style={{
                  background: dfm.status === 'pass' ? 'var(--ok-s)' : 'var(--wa-s)',
                  color: dfm.status === 'pass' ? 'var(--ok-tx)' : 'var(--wa-tx)',
                }}
              >
                {dfm.status === 'pass' ? (
                  <CheckCircle2 className="h-3 w-3" />
                ) : (
                  <TriangleAlert className="h-3 w-3" />
                )}
                DFM: {dfm.status.toUpperCase()}
              </span>
            )}
            {synthBusy && <span style={{ color: 'var(--t3)' }}>计算中...</span>}
          </div>
        )}
      </div>

      {statusMsg && (
        <div
          className="rounded px-2 py-1 text-[10.5px]"
          style={{
            background: statusMsg.isError ? 'var(--er-s)' : 'var(--ok-s)',
            color: statusMsg.isError ? 'var(--er-tx)' : 'var(--ok-tx)',
            border: `1px solid ${statusMsg.isError ? 'var(--er-l)' : 'var(--ok-l)'}`,
          }}
        >
          {statusMsg.text}
        </div>
      )}
    </div>
  )
}
