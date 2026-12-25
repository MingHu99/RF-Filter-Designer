import { useEffect, useRef, useState } from 'react'
import { Download, Layers, Loader2, Sparkles, Upload, Wrench } from 'lucide-react'
import { postJsonEnvelope } from '../../lib/apiClient'
import { downloadBase64Blob, downloadTextBlob } from '../../lib/download'
import {
  buildPlanarOrWaveguideBasePayload,
  isPlanarLpfKind,
} from '../../lib/payloads/planarAndWaveguidePayload'
import {
  computeMatrixSignature,
  matchesPlanarConverged,
  sanitizePlanarExportPayload,
} from '../../lib/requestEpoch'
import { useFilterStore } from '../../store/useFilterStore'
import { BatchS2pEnvelopeChart } from './BatchS2pEnvelopeChart'

interface DispersiveResult {
  fbw_pct: number
  standard_rmse: number
  dispersive_rmse: number
  rmse_improvement_pct: number
  estimated_unloaded_q: number | null
  dispersion_edges: Array<{ edge: string; m0: number; m_slope: number; dispersion_pct_per_unit_omega: number }>
}

interface TrimGuidanceResult {
  filter_kind: string
  snap_grid_mm: number
  significant_change_count: number
  actions: Array<{
    variable: string
    kind: string
    baseline_mm: number
    rev2_mm: number
    delta_mm: number
    delta_um: number
    delta_m: number
    direction: string
    action_zh: string
    significant: boolean
  }>
  rev2_vars_mm: Record<string, number>
  rev2_payload: Record<string, unknown>
}

interface BatchOverlayResult {
  unit_count: number
  pass_count: number
  batch_yield_pct: number
  target_rl_db: number
  f0_mean_mhz: number
  f0_std_mhz: number
  freq_mhz?: number[]
  envelope?: {
    s11_best_db: number[]
    s11_median_db: number[]
    s11_worst_db: number[]
    s21_best_db: number[]
    s21_median_db: number[]
    s21_worst_db: number[]
  }
  units: Array<{
    name: string
    inband_rl_db: number
    inband_il_db: number
    measured_f0_mhz: number
    f0_offset_mhz: number
    passed: boolean
  }>
}

export function PlanarTrimRevisionCard() {
  const spec = useFilterStore((s) => s.spec)
  const cfg = useFilterStore((s) => s.cavityConfig)
  const activeMatrix = useFilterStore((s) => s.activeMatrix)
  const goldenResult = useFilterStore((s) => s.goldenResult)
  const cmeS2pText = useFilterStore((s) => s.cmeS2pText)
  const cmeResultData = useFilterStore((s) => s.cmeResultData)
  const planarAsmConverged = useFilterStore((s) => s.planarAsmConverged)

  const [dispBusy, setDispBusy] = useState(false)
  const [dispData, setDispData] = useState<DispersiveResult | null>(null)
  const [trimBusy, setTrimBusy] = useState(false)
  const [trimData, setTrimData] = useState<TrimGuidanceResult | null>(null)
  const [trimUsedConverged, setTrimUsedConverged] = useState(false)
  const [exportBusy, setExportBusy] = useState<'dxf' | 'gerber' | null>(null)
  const [batchBusy, setBatchBusy] = useState(false)
  const [batchData, setBatchData] = useState<BatchOverlayResult | null>(null)
  const [err, setErr] = useState<string | null>(null)

  const dispAbortRef = useRef<AbortController | null>(null)
  const trimAbortRef = useRef<AbortController | null>(null)
  const dispEpochRef = useRef<number>(0)
  const trimEpochRef = useRef<number>(0)

  const targetMat = activeMatrix || goldenResult?.matrix || null
  const isPlanar = cfg.filterKind !== 'coaxial_cavity' && cfg.filterKind !== 'waveguide_iris'
  const isSteppedLpf = isPlanarLpfKind(cfg.filterKind)
  const hasS2p = Boolean(cmeS2pText.trim())
  const extractedMat =
    (cmeResultData as { extracted_matrix?: { matrix?: number[][] } } | null)?.extracted_matrix
      ?.matrix ?? null
  const canRunDispersive = hasS2p && Boolean(targetMat)
  const canRunTrim = hasS2p && Boolean(cmeResultData) && Boolean(extractedMat) && Boolean(targetMat)

  useEffect(() => {
    return () => {
      dispEpochRef.current += 1
      trimEpochRef.current += 1
      dispAbortRef.current?.abort()
      trimAbortRef.current?.abort()
    }
  }, [])

  // Clear stale revision guidance whenever active filter kind or core electrical spec changes
  useEffect(() => {
    dispEpochRef.current += 1
    trimEpochRef.current += 1
    dispAbortRef.current?.abort()
    dispAbortRef.current = null
    trimAbortRef.current?.abort()
    trimAbortRef.current = null
    setDispBusy(false)
    setTrimBusy(false)
    setTrimData(null)
    setTrimUsedConverged(false)
    setDispData(null)
    setErr(null)
  }, [cfg.filterKind, spec.order, spec.center_freq_mhz, spec.bandwidth_mhz, targetMat])

  // Clear stale dispersive/trim outputs whenever the loaded S2P text changes
  useEffect(() => {
    dispEpochRef.current += 1
    trimEpochRef.current += 1
    dispAbortRef.current?.abort()
    dispAbortRef.current = null
    trimAbortRef.current?.abort()
    trimAbortRef.current = null
    setDispBusy(false)
    setTrimBusy(false)
    setDispData(null)
    setTrimData(null)
    setTrimUsedConverged(false)
  }, [cmeS2pText])
  const hasConvergedBaseline = matchesPlanarConverged(planarAsmConverged, {
    filterKind: cfg.filterKind,
    order: spec.order,
    centerFreqMhz: spec.center_freq_mhz,
    bandwidthMhz: spec.bandwidth_mhz,
    substratePreset: cfg.substratePreset,
    matrixSig: computeMatrixSignature(targetMat),
  })

  const runDispersiveCme = async () => {
    if (!hasS2p || !targetMat) {
      setErr('请先加载实测/HFSS .s2p 曲线并具备阶段 ① 目标矩阵。')
      return
    }
    dispAbortRef.current?.abort()
    const controller = new AbortController()
    dispAbortRef.current = controller
    const epoch = ++dispEpochRef.current
    setDispBusy(true)
    setErr(null)
    try {
      const { data } = await postJsonEnvelope<DispersiveResult>(
        '/api/v1/cme/extract-dispersive',
        {
          s2p_text: cmeS2pText,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          order: spec.order,
          target_topology: spec.topology,
          target_matrix: targetMat,
        },
        { signal: controller.signal, fallbackError: '宽带色散 CME 提取失败', timeoutMs: 60_000 },
      )
      if (controller.signal.aborted || epoch !== dispEpochRef.current) return
      setDispData(data)
    } catch (e) {
      if (
        controller.signal.aborted ||
        epoch !== dispEpochRef.current ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (dispAbortRef.current === controller) {
        dispAbortRef.current = null
      }
      if (epoch === dispEpochRef.current) {
        setDispBusy(false)
      }
    }
  }

  const runPlanarTrim = async () => {
    if (isSteppedLpf) {
      setErr('阶跃阻抗低通属于非谐振拓扑，不适用带通 CME 改版修寸；请使用阶段 ③ 宽带 ASM 自动优化。')
      return
    }
    if (!isPlanar || !hasS2p || !targetMat || !extractedMat) {
      setErr('请先针对平面/SIW 带通滤波器导入 .s2p 并运行一次 CME 矩阵提取。')
      return
    }
    trimAbortRef.current?.abort()
    const controller = new AbortController()
    trimAbortRef.current = controller
    const epoch = ++trimEpochRef.current
    setTrimBusy(true)
    setErr(null)
    try {
      // Prefer converged Planar/SIW Auto-ASM geometry payload when available so Rev2 trims
      // apply on top of the EM-optimized board instead of falling back to analytical dimensions!
      const baseConfigPayload: Record<string, unknown> = {
        ...buildPlanarOrWaveguideBasePayload({
          cavityConfig: cfg,
          spec,
          refMatrix: targetMat,
        }),
        ...(hasConvergedBaseline ? planarAsmConverged!.bestPayload : {}),
      }

      const { data } = await postJsonEnvelope<TrimGuidanceResult>(
        '/api/v1/cme/planar-trim-guidance',
        {
          target_matrix: targetMat,
          extracted_matrix: extractedMat,
          base_payload: baseConfigPayload,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
        },
        { signal: controller.signal, fallbackError: '生成改版修寸失败', timeoutMs: 45_000 },
      )
      if (controller.signal.aborted || epoch !== trimEpochRef.current) return
      setTrimUsedConverged(hasConvergedBaseline)
      setTrimData(data)
    } catch (e) {
      if (
        controller.signal.aborted ||
        epoch !== trimEpochRef.current ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (trimAbortRef.current === controller) {
        trimAbortRef.current = null
      }
      if (epoch === trimEpochRef.current) {
        setTrimBusy(false)
      }
    }
  }

  const handleExportRev2Dxf = async () => {
    if (!trimData?.rev2_payload || exportBusy !== null) return
    setExportBusy('dxf')
    setErr(null)
    try {
      const payload = sanitizePlanarExportPayload({ ...trimData.rev2_payload, matrix: null, fmt: 'dxf' })
      const { data } = await postJsonEnvelope<{ content?: string }>(
        '/api/v1/em/geometry/export',
        payload,
        { fallbackError: '导出 Rev2 DXF 失败', timeoutMs: 45_000 },
      )
      if (!data?.content) throw new Error('导出 Rev2 DXF 失败')
      downloadTextBlob(`${cfg.filterKind}_N${spec.order}_Rev2_trimmed.dxf`, data.content)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setExportBusy(null)
    }
  }

  const handleExportRev2Gerber = async () => {
    if (!trimData?.rev2_payload || exportBusy !== null) return
    setExportBusy('gerber')
    setErr(null)
    try {
      const payload = sanitizePlanarExportPayload({ ...trimData.rev2_payload, matrix: null, fmt: 'gerber_zip' })
      const { data } = await postJsonEnvelope<{ filename?: string; content_b64?: string }>(
        '/api/v1/em/geometry/export',
        payload,
        { fallbackError: '导出 Rev2 Gerber 失败', timeoutMs: 45_000 },
      )
      if (!data?.content_b64) throw new Error('导出 Rev2 Gerber 失败')
      downloadBase64Blob(
        `${cfg.filterKind}_N${spec.order}_Rev2_gerber_pack.zip`,
        data.content_b64,
        'application/zip',
      )
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setExportBusy(null)
    }
  }

  const handleBatchUpload = async (files: FileList | null) => {
    if (!files || files.length === 0 || batchBusy) return
    setBatchBusy(true)
    setErr(null)
    try {
      const units: Array<{ name: string; s2p_text: string }> = []
      for (const f of Array.from(files)) {
        units.push({ name: f.name.replace(/\.s2p$/i, ''), s2p_text: await f.text() })
      }
      const { data } = await postJsonEnvelope<BatchOverlayResult>(
        '/api/v1/cme/batch-overlay',
        {
          units,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          target_rl_db: Math.max(14, spec.return_loss_db - 2),
        },
        { fallbackError: '批量 S2P 叠加失败', timeoutMs: 60_000 },
      )
      setBatchData(data)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBatchBusy(false)
    }
  }

  const batchYieldColor =
    batchData && batchData.batch_yield_pct >= 90
      ? 'var(--ok)'
      : batchData && batchData.batch_yield_pct >= 70
        ? 'var(--wa)'
        : 'var(--er)'

  if (cfg.filterKind === 'coaxial_cavity') return null

  return (
    <div
      className="mx-2 mb-2 rounded-lg p-2.5 space-y-2 text-[11px]"
      style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="font-semibold flex items-center gap-1.5" style={{ color: 'var(--t0)' }}>
          <Sparkles className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
          <span>宽带色散 CME (M0+M&apos;·ω) · 无螺钉改版修寸 · 批量 S2P 统计</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => void runDispersiveCme()}
            disabled={dispBusy || !canRunDispersive}
            title={
              dispBusy
                ? '正在执行宽带色散 CME 提取...'
                : !hasS2p
                  ? '请先导入或同步 .s2p 实测/仿真数据'
                  : !targetMat
                    ? '请先在阶段 ① 完成理想耦合矩阵综合'
                    : '基于当前 .s2p 提取含频率斜率的宽带色散耦合矩阵 (M0 + M\'·ω)'
            }
            className="rf-btn sm ghost"
          >
            {dispBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Layers className="w-3 h-3" />}{' '}
            {dispBusy ? '色散拟合中...' : '宽带色散 CME'}
          </button>
          {isPlanar && !isSteppedLpf && (
            <button
              type="button"
              onClick={() => void runPlanarTrim()}
              disabled={trimBusy || !canRunTrim}
              title={
                trimBusy
                  ? '正在计算 Rev2 物理修寸清单...'
                  : !hasS2p
                    ? '请先导入或同步 .s2p 曲线并运行 CME 提取'
                    : !cmeResultData || !extractedMat
                      ? '请先运行一次 CME 矩阵提取，再生成 Rev2 物理修寸清单'
                      : !targetMat
                        ? '请先在阶段 ① 完成理想耦合矩阵综合'
                        : '根据 CME 提取矩阵与目标矩阵偏差生成 PCB/SIW Rev2 修寸清单'
              }
              className="rf-btn sm pri"
            >
              {trimBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Wrench className="w-3 h-3" />}{' '}
              {trimBusy ? '计算修寸...' : '生成 Rev2 修寸清单'}
            </button>
          )}
          <label
            className={`rf-btn sm ghost ${batchBusy ? 'opacity-50 pointer-events-none' : 'cursor-pointer'}`}
            aria-disabled={batchBusy || undefined}
            title={batchBusy ? '正在汇总批量 S2P 数据，请稍候' : '选择多条 .s2p 实测文件统计批量良率与最差包络'}
          >
            {batchBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Upload className="w-3 h-3" />}{' '}
            {batchBusy ? '批量统计中...' : '批量导入 .s2p'}
            <input
              type="file"
              multiple
              disabled={batchBusy}
              accept=".s2p,.S2P"
              className="hidden"
              onChange={(e) => {
                void handleBatchUpload(e.target.files)
                e.currentTarget.value = ''
              }}
            />
          </label>
        </div>
      </div>

      {err && <div className="rf-banner bad">{err}</div>}

      {dispData && (
        <div className="rounded p-2 space-y-1.5" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
          <div className="rf-mono flex flex-wrap gap-3 text-[10.5px]">
            <span>FBW: <b>{dispData.fbw_pct}%</b></span>
            <span>标准 RMSE: {dispData.standard_rmse.toFixed(5)}</span>
            <span style={{ color: 'var(--ok)' }}>
              色散 RMSE: <b>{dispData.dispersive_rmse.toFixed(5)}</b> (改善 {dispData.rmse_improvement_pct}%)
            </span>
            {dispData.estimated_unloaded_q && <span>估算 Qu: {dispData.estimated_unloaded_q}</span>}
          </div>
          {dispData.dispersion_edges.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-1 border-t" style={{ borderColor: 'var(--ln)' }}>
              {dispData.dispersion_edges.slice(0, 8).map((ed) => (
                <span
                  key={ed.edge}
                  className="rf-mono text-[10px] px-1.5 py-0.5 rounded"
                  style={{ background: 'var(--s1)', color: 'var(--t1)' }}
                >
                  {ed.edge}: M0={ed.m0.toFixed(3)}, M&apos;={ed.m_slope >= 0 ? '+' : ''}{ed.m_slope.toFixed(3)} ({ed.dispersion_pct_per_unit_omega >= 0 ? '+' : ''}{ed.dispersion_pct_per_unit_omega}%)
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {trimData && (
        <div className="rounded p-2 space-y-1.5" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5">
              <span className="font-semibold">PCB / SIW Rev2 物理修寸建议 ({trimData.significant_change_count} 项显著修改)</span>
              <span
                className="text-[9.5px] px-1.5 py-0.5 rounded rf-mono"
                style={{
                  background: trimUsedConverged ? 'var(--ok-s)' : 'var(--s1)',
                  color: trimUsedConverged ? 'var(--ok)' : 'var(--t2)',
                }}
              >
                {trimUsedConverged ? '基线: Auto-ASM 收敛版' : '基线: 解析初值'}
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => void handleExportRev2Gerber()}
                className="rf-btn sm pri"
                title={exportBusy !== null ? '正在导出文件，请稍候' : '按 Rev2 修寸尺寸生成并下载 Gerber 制板压缩包'}
              >
                {exportBusy === 'gerber' ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Download className="w-3 h-3" />
                )}{' '}
                {exportBusy === 'gerber' ? '导出 Gerber 中...' : '一键重出 Rev2 Gerber'}
              </button>
              <button
                type="button"
                disabled={exportBusy !== null}
                onClick={() => void handleExportRev2Dxf()}
                className="rf-btn sm ghost"
                title={exportBusy !== null ? '正在导出文件，请稍候' : '按 Rev2 修寸尺寸生成并下载 2D DXF 版图'}
              >
                {exportBusy === 'dxf' ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <Download className="w-3 h-3" />
                )}{' '}
                {exportBusy === 'dxf' ? '导出 DXF 中...' : '一键重出 Rev2 DXF'}
              </button>
            </div>
          </div>
          <div className="space-y-0.5 rf-mono text-[10.5px]">
            {trimData.actions.slice(0, 8).map((a) => (
              <div key={a.variable} className="flex justify-between gap-2">
                <span>{a.action_zh}</span>
                <span style={{ color: 'var(--t2)' }}>
                  {a.baseline_mm.toFixed(3)} → {a.rev2_mm.toFixed(3)} mm (ΔM={a.delta_m >= 0 ? '+' : ''}{a.delta_m.toFixed(4)})
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {batchData && (
        <div className="rounded p-2 space-y-1.5" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
          <div className="rf-mono flex flex-wrap items-center gap-3 text-[10.5px]">
            <span>
              批量实测良率: <b style={{ color: batchYieldColor }}>{batchData.batch_yield_pct}%</b> ({batchData.pass_count}/{batchData.unit_count})
            </span>
            <span>中心频率: {batchData.f0_mean_mhz} ± {batchData.f0_std_mhz} MHz</span>
            {batchData.envelope && (
              <span style={{ color: 'var(--t2)' }}>
                包络最差 RL: {(-Math.max(...batchData.envelope.s11_worst_db)).toFixed(1)} dB · 最差 IL: {(-Math.min(...batchData.envelope.s21_worst_db)).toFixed(2)} dB
              </span>
            )}
          </div>
          {batchData.freq_mhz && batchData.envelope && (
            <BatchS2pEnvelopeChart
              freqMhz={batchData.freq_mhz}
              envelope={batchData.envelope}
              targetRlDb={batchData.target_rl_db}
            />
          )}
          {batchData.units.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-1 pt-1 border-t rf-mono text-[10px]" style={{ borderColor: 'var(--ln)' }}>
              {batchData.units.slice(0, 10).map((u) => (
                <div
                  key={u.name}
                  className="flex items-center justify-between px-1.5 py-0.5 rounded"
                  style={{ background: 'var(--s1)' }}
                >
                  <span className="truncate font-medium" style={{ color: 'var(--t0)' }}>{u.name}</span>
                  <span style={{ color: 'var(--t2)' }}>
                    RL {u.inband_rl_db.toFixed(1)} dB · IL {u.inband_il_db.toFixed(2)} dB · Δf0 {u.f0_offset_mhz >= 0 ? '+' : ''}{u.f0_offset_mhz.toFixed(1)} MHz
                  </span>
                  <span className="font-bold" style={{ color: u.passed ? 'var(--ok)' : 'var(--er)' }}>
                    {u.passed ? '通过' : '未通过'}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
