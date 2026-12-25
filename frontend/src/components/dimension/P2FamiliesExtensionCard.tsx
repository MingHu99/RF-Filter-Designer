import { useEffect, useMemo, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { Box, Cpu, Download, Eye, Radio, Waves } from 'lucide-react'
import { postJsonEnvelope } from '../../lib/apiClient'
import { computeMatrixSignature } from '../../lib/requestEpoch'
import { useFilterStore } from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'
import type { Filter3DSceneData } from '../Filter3DViewer'
import { OpenSourceEmCard } from '../em/OpenSourceEmCard'
import { Family3DPreviewModal } from './Family3DPreviewModal'

interface WaveguideResult {
  band: string
  layout?: string
  a_mm: number
  b_mm: number
  flange_style: string
  fc10_ghz: number
  fc20_ghz: number
  lambda_g_mm: number
  iris_widths_mm: number[]
  cavity_lengths_mm: number[]
  iris_thickness_mm?: number
  cross_iris?: [number, number, number][]
  negative_cross_pairs?: [number, number][]
  estimated_unloaded_q: number
  estimated_il_db: number
  mesh_3d?: Filter3DSceneData
  hfss_script?: string
  export_content?: string
  _specSig?: string
}

interface DrResult {
  order?: number
  ceramic_preset?: string
  ceramic_name: string
  layout?: string
  er: number
  ceramic_tan_d?: number
  tan_d?: number
  puck_diameter_mm: number
  puck_height_mm: number
  support_diameter_mm?: number
  support_height_mm?: number
  cavity_width_mm: number
  cavity_height_mm: number
  iris_widths_mm?: number[]
  cross_iris?: [number, number, number][]
  negative_cross_pairs?: [number, number][]
  estimated_unloaded_q: number
  estimated_il_db: number
  first_spurious_ghz: number
  mesh_3d?: Filter3DSceneData
  export_content?: string
  _ceramicPreset?: CeramicPresetOption
  _specSig?: string
}

type CeramicPresetOption = 'auto' | 'zst_36' | 'bmt_24' | 'alumina_98'
type BandstopStyleOption = 'coax_notch' | 'microstrip_stub'

const VALID_CERAMIC_PRESETS = new Set<string>(['auto', 'zst_36', 'bmt_24', 'alumina_98'])

function resolvePersistedCeramicPreset(dr: DrResult | null): CeramicPresetOption {
  if (dr?._ceramicPreset && VALID_CERAMIC_PRESETS.has(dr._ceramicPreset)) {
    return dr._ceramicPreset
  }
  const sigTail = dr?._specSig?.split('|').pop()
  if (sigTail && VALID_CERAMIC_PRESETS.has(sigTail)) {
    return sigTail as CeramicPresetOption
  }
  if (dr?.ceramic_preset && VALID_CERAMIC_PRESETS.has(dr.ceramic_preset)) {
    return dr.ceramic_preset as CeramicPresetOption
  }
  return 'auto'
}

function resolvePersistedBsStyle(bs: BandstopResult | null): BandstopStyleOption {
  if (bs?.implementation_style === 'microstrip_stub' || bs?.implementation_style === 'coax_notch') {
    return bs.implementation_style
  }
  const sigStyle = bs?._specSig?.split('|')[4]
  if (sigStyle === 'microstrip_stub' || sigStyle === 'coax_notch') {
    return sigStyle
  }
  return 'coax_notch'
}

interface BandstopResult {
  order: number
  notch_depth_db: number
  bw_3db_mhz: number
  outer_passband_il_db: number
  outer_passband_rl_db: number
  quarter_wave_length_mm: number
  implementation_style?: 'coax_notch' | 'microstrip_stub'
  prototype_g_values?: number[]
  freq_mhz?: number[]
  s11_db?: number[]
  s21_db?: number[]
  mesh_3d?: Filter3DSceneData
  export_content?: string
  _specSig?: string
}

function downloadText(filename: string, text: string) {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, Number.isFinite(v) ? v : lo))

export function P2FamiliesExtensionCard() {
  const spec = useFilterStore((s) => s.spec)
  const activeMatrix = useFilterStore((s) => s.activeMatrix)
  const cavityConfig = useFilterStore((s) => s.cavityConfig)
  const wave3FamilyData = useFilterStore((s) => s.wave3FamilyData)
  const setWave3FamilyData = useFilterStore((s) => s.setWave3FamilyData)
  const projectImportNonce = useFilterStore((s) => s.projectImportNonce)
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [ceramicPreset, setCeramicPreset] = useState<CeramicPresetOption>(() =>
    resolvePersistedCeramicPreset((wave3FamilyData.dr as DrResult | null) ?? null),
  )
  const [bsStyle, setBsStyle] = useState<BandstopStyleOption>(() =>
    resolvePersistedBsStyle((wave3FamilyData.bandstop as BandstopResult | null) ?? null),
  )
  const [clampNote, setClampNote] = useState<string | null>(null)
  const [openEmFamily, setOpenEmFamily] = useState<'wg' | 'dr' | 'bs' | null>(null)
  const wgRes = (wave3FamilyData.waveguide as WaveguideResult | null) ?? null
  const drRes = (wave3FamilyData.dr as DrResult | null) ?? null
  const bsRes = (wave3FamilyData.bandstop as BandstopResult | null) ?? null
  const setWgRes = (next: WaveguideResult | null) =>
    setWave3FamilyData({ waveguide: next as unknown as Record<string, unknown> | null })
  const setDrRes = (next: DrResult | null) =>
    setWave3FamilyData({ dr: next as unknown as Record<string, unknown> | null })
  const setBsRes = (next: BandstopResult | null) =>
    setWave3FamilyData({ bandstop: next as unknown as Record<string, unknown> | null })

  useEffect(() => {
    if (projectImportNonce === 0) return
    const latest = useFilterStore.getState().wave3FamilyData
    setCeramicPreset(resolvePersistedCeramicPreset((latest.dr as DrResult | null) ?? null))
    setBsStyle(resolvePersistedBsStyle((latest.bandstop as BandstopResult | null) ?? null))
    setOpenEmFamily(null)
  }, [projectImportNonce])

  const tzSig = useMemo(
    () =>
      (spec.transmission_zeros ?? [])
        .map((z) => `${Number(z.real).toFixed(4)},${Number(z.imag).toFixed(4)}`)
        .join(';'),
    [spec.transmission_zeros],
  )
  const matrixSig = useMemo(() => computeMatrixSignature(activeMatrix), [activeMatrix])
  const baseSpecSig = `${spec.order}|${spec.center_freq_mhz}|${spec.bandwidth_mhz}|${spec.return_loss_db}`
  const currentSpecSig = `${baseSpecSig}|${spec.topology}|${tzSig}|${matrixSig}`
  const currentDrSig = `${currentSpecSig}|${ceramicPreset}`
  const bsErEff = cavityConfig.substrateEr > 1 ? cavityConfig.substrateEr : 3.55
  const bsHEff = cavityConfig.substrateHeightMm > 0.05 ? cavityConfig.substrateHeightMm : 0.508
  const currentBsSig = `${baseSpecSig}|${bsStyle}|${bsErEff.toFixed(3)}|${bsHEff.toFixed(4)}|${cavityConfig.material}`
  const wgStale = Boolean(wgRes && wgRes._specSig && wgRes._specSig !== currentSpecSig)
  const drStale = Boolean(drRes && drRes._specSig && drRes._specSig !== currentDrSig)
  const bsStale = Boolean(bsRes && bsRes._specSig && bsRes._specSig !== currentBsSig)
  const staleBtnTooltip = '参数已变更，请先重新综合'

  useEffect(() => {
    if (
      (openEmFamily === 'wg' && wgStale) ||
      (openEmFamily === 'dr' && drStale) ||
      (openEmFamily === 'bs' && bsStale)
    ) {
      setOpenEmFamily(null)
    }
  }, [openEmFamily, wgStale, drStale, bsStale])
  const [preview3D, setPreview3D] = useState<{
    title: string
    subtitle: string
    sceneData: Filter3DSceneData
  } | null>(null)

  const bsChartOption = useMemo<EChartsOption>(() => {
    if (!bsRes?.freq_mhz || !bsRes.s21_db || !bsRes.s11_db) return {}
    const zip = (y: number[]) =>
      bsRes.freq_mhz!.slice(0, y.length).map((f, i) => [Number(f.toFixed(2)), Number(y[i].toFixed(2))])
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10 },
      },
      legend: { top: 0, textStyle: { color: '#94a3b8', fontSize: 9.5 } },
      grid: { left: 38, right: 10, top: 22, bottom: 20 },
      xAxis: {
        type: 'value',
        scale: true,
        axisLabel: { color: '#94a3b8', fontSize: 9 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        min: -60,
        max: 2,
        axisLabel: { color: '#94a3b8', fontSize: 9 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        { name: 'S21 陷波', type: 'line', showSymbol: false, data: zip(bsRes.s21_db), lineStyle: { color: '#38bdf8', width: 2 } },
        { name: 'S11 反射', type: 'line', showSymbol: false, data: zip(bsRes.s11_db), lineStyle: { color: '#fb923c', width: 1.6 } },
      ],
    }
  }, [bsRes])

  const runWaveguide = async () => {
    setBusy('wg')
    setErr(null)
    setClampNote(null)
    try {
      const f0 = clamp(spec.center_freq_mhz, 1200, 250000)
      const bw = clamp(spec.bandwidth_mhz, Math.max(20, 0.01 * f0), 0.15 * f0)
      const rl = clamp(spec.return_loss_db, 10, 40)
      const notes: string[] = []
      if (Math.abs(f0 - spec.center_freq_mhz) > 1e-3) notes.push(`f₀ 已钳位至 ${f0} MHz`)
      if (Math.abs(bw - spec.bandwidth_mhz) > 1e-3) notes.push(`BW 已按波导相对带宽范围 [1%, 15%] 调整为 ${bw.toFixed(1)} MHz`)
      if (notes.length > 0) setClampNote(`矩形波导提示：${notes.join('；')}`)
      const useMatrix = activeMatrix && activeMatrix.length === spec.order + 2 ? activeMatrix : undefined
      const { data } = await postJsonEnvelope<WaveguideResult>(
        '/api/v1/dimension/waveguide-iris',
        {
          ...(useMatrix ? { matrix: useMatrix } : {}),
          order: clamp(Math.round(spec.order), 2, 16),
          return_loss_db: rl,
          center_freq_mhz: f0,
          bandwidth_mhz: bw,
          include_3d_mesh: true,
          include_hfss_script: true,
          export_fmt: 'step',
        },
        { fallbackError: '矩形波导综合失败', timeoutMs: 45_000 },
      )
      setWgRes({ ...data, _specSig: currentSpecSig })
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const runDr = async () => {
    setBusy('dr')
    setErr(null)
    setClampNote(null)
    try {
      const f0 = clamp(spec.center_freq_mhz, 500, 60000)
      const bw = clamp(spec.bandwidth_mhz, Math.max(5, 0.005 * f0), 0.12 * f0)
      const rl = clamp(spec.return_loss_db, 10, 40)
      const notes: string[] = []
      if (Math.abs(f0 - spec.center_freq_mhz) > 1e-3) notes.push(`f₀ 已钳位至 ${f0} MHz`)
      if (Math.abs(bw - spec.bandwidth_mhz) > 1e-3) notes.push(`BW 已按介质谐振器范围 [0.5%, 12%] 调整为 ${bw.toFixed(1)} MHz`)
      if (notes.length > 0) setClampNote(`介质谐振器提示：${notes.join('；')}`)
      const resolvedPreset =
        ceramicPreset !== 'auto'
          ? ceramicPreset
          : f0 > 25000
            ? 'alumina_98'
            : f0 > 10000
              ? 'bmt_24'
              : 'zst_36'
      const useMatrix = activeMatrix && activeMatrix.length === spec.order + 2 ? activeMatrix : undefined
      const { data } = await postJsonEnvelope<DrResult>(
        '/api/v1/dimension/dielectric-resonator',
        {
          ...(useMatrix ? { matrix: useMatrix } : {}),
          order: clamp(Math.round(spec.order), 2, 16),
          return_loss_db: rl,
          center_freq_mhz: f0,
          bandwidth_mhz: bw,
          ceramic_preset: resolvedPreset,
          include_3d_mesh: true,
          export_fmt: 'step',
        },
        { fallbackError: '介质谐振器综合失败', timeoutMs: 45_000 },
      )
      setDrRes({ ...data, _ceramicPreset: ceramicPreset, _specSig: currentDrSig })
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const runBandstop = async () => {
    setBusy('bs')
    setErr(null)
    try {
      const f0 = clamp(spec.center_freq_mhz, 10, 180000)
      const bw = clamp(spec.bandwidth_mhz, 0.5, Math.min(45000, 0.45 * f0))
      const rl = clamp(spec.return_loss_db, 10, 38)
      const { data } = await postJsonEnvelope<BandstopResult>(
        '/api/v1/synthesize/bandstop',
        {
          order: clamp(Math.round(spec.order), 2, 16),
          center_freq_mhz: f0,
          stopband_bw_mhz: bw,
          passband_rl_db: rl,
          implementation_style: bsStyle,
          substrate_er: cavityConfig.substrateEr > 1 ? cavityConfig.substrateEr : 3.55,
          substrate_height_mm: cavityConfig.substrateHeightMm > 0.05 ? cavityConfig.substrateHeightMm : 0.508,
          housing_material: cavityConfig.material,
          include_3d_mesh: true,
          export_fmt: 'step',
        },
        { fallbackError: '带阻/陷波综合失败', timeoutMs: 45_000 },
      )
      setBsRes({ ...data, _specSig: currentBsSig })
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  return (
    <div
      className="rounded-lg p-2.5 space-y-2 text-[11px] shrink-0"
      style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="font-semibold flex items-center gap-1.5" style={{ color: 'var(--t0)' }}>
          <Waves className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
          <span>特种工艺族：矩形波导膜片 · TE01δ 介质谐振器 · 带阻/陷波综合</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <select
            value={ceramicPreset}
            onChange={(e) => {
              setCeramicPreset(e.target.value as CeramicPresetOption)
              setOpenEmFamily((cur) => (cur === 'dr' ? null : cur))
            }}
            className="rf-inp sm w-auto text-[10.5px]"
            title="选择 TE01δ 介质谐振器陶瓷材料"
          >
            <option value="auto">DR 陶瓷: 自动选型</option>
            <option value="zst_36">ZST (εr=36)</option>
            <option value="bmt_24">BMT (εr=24)</option>
            <option value="alumina_98">Alumina (εr=9.8)</option>
          </select>
          <button type="button" onClick={runWaveguide} disabled={busy !== null} className="rf-btn sm ghost">
            <Box className="w-3 h-3" /> {busy === 'wg' ? '计算中...' : '矩形波导综合'}
          </button>
          <button type="button" onClick={runDr} disabled={busy !== null} className="rf-btn sm ghost">
            <Cpu className="w-3 h-3" /> {busy === 'dr' ? '计算中...' : '介质谐振器 TE01δ'}
          </button>
          <select
            value={bsStyle}
            onChange={(e) => {
              setBsStyle(e.target.value as BandstopStyleOption)
              setOpenEmFamily((cur) => (cur === 'bs' ? null : cur))
            }}
            className="rf-inp sm w-auto text-[10.5px]"
            title="选择带阻/陷波滤波器 3D 硬件形态"
          >
            <option value="coax_notch">带阻 3D: 同轴侧耦陷波腔</option>
            <option value="microstrip_stub">带阻 3D: 微带 λ/4 支节</option>
          </select>
          <button type="button" onClick={runBandstop} disabled={busy !== null} className="rf-btn sm ghost">
            <Radio className="w-3 h-3" /> {busy === 'bs' ? '计算中...' : '带阻/陷波综合'}
          </button>
        </div>
      </div>

      {err && <div className="rf-banner bad">{err}</div>}
      {clampNote && <div className="rf-banner warn">{clampNote}</div>}

      {(wgRes || drRes || bsRes) && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-2">
          {wgRes && (
            <div className="rounded p-2 space-y-1 rf-mono text-[10.5px] min-w-0" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
              <div className="font-semibold font-sans flex flex-wrap items-center justify-between gap-1.5">
                <div className="flex flex-wrap items-center gap-1 min-w-0">
                  <span>矩形波导 {wgRes.band} ({wgRes.flange_style})</span>
                  {wgStale && (
                    <span className="rf-tag am text-[9.5px]">规格已变更，结果已过期 · 请重算</span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-1">
                  {wgRes.mesh_3d && (
                    <button
                      type="button"
                      disabled={wgStale}
                      title={wgStale ? staleBtnTooltip : '查看矩形波导膜片滤波器 3D 模型'}
                      className="rf-btn sm pri"
                      onClick={() =>
                        setPreview3D({
                          title: `矩形波导膜片滤波器 3D 预览 (${wgRes.band})`,
                          subtitle: `${wgRes.a_mm}×${wgRes.b_mm} mm · ${wgRes.flange_style} · Qu≈${wgRes.estimated_unloaded_q}`,
                          sceneData: wgRes.mesh_3d!,
                        })
                      }
                    >
                      <Eye className="w-3 h-3" /> 3D
                    </button>
                  )}
                  {wgRes.export_content && (
                    <button
                      type="button"
                      disabled={wgStale}
                      title={wgStale ? staleBtnTooltip : '下载矩形波导 3D STEP 模型'}
                      className="rf-btn sm ghost"
                      onClick={() => downloadText(`${wgRes.band}_iris_cavity.step`, wgRes.export_content || '')}
                    >
                      <Download className="w-3 h-3" /> STEP
                    </button>
                  )}
                  {wgRes.hfss_script && (
                    <button
                      type="button"
                      disabled={wgStale}
                      title={wgStale ? staleBtnTooltip : '下载矩形波导 HFSS 脚本'}
                      className="rf-btn sm ghost"
                      onClick={() => downloadText(`${wgRes.band}_iris_hfss.py`, wgRes.hfss_script || '')}
                    >
                      HFSS
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={wgStale}
                    className={`rf-btn sm ${openEmFamily === 'wg' && !wgStale ? 'pri' : 'ghost'}`}
                    title={
                      wgStale
                        ? staleBtnTooltip
                        : '使用开源全波求解器 (openEMS / AWS Palace) 仿真或导出波导求解包'
                    }
                    onClick={() => setOpenEmFamily((cur) => (cur === 'wg' ? null : 'wg'))}
                  >
                    开源 EM
                  </button>
                  <button
                    type="button"
                    className="rf-btn sm acc"
                    title="送入阶段 ③ 启动矩形波导感性膜片 HFSS 全波 Auto-ASM 自动闭环优化"
                    onClick={() => {
                      const st = useFilterStore.getState()
                      st.setCavityConfig({ filterKind: 'waveguide_iris' })
                      st.setActiveStage('hfss')
                    }}
                  >
                    ③ Auto-ASM
                  </button>
                </div>
              </div>
              <div>口径: {wgRes.a_mm}×{wgRes.b_mm} mm · λg={wgRes.lambda_g_mm} mm</div>
              <div>TE10/TE20: {wgRes.fc10_ghz}/{wgRes.fc20_ghz} GHz · Qu≈{wgRes.estimated_unloaded_q}</div>
              <div>膜片窗宽: [{wgRes.iris_widths_mm.map((v) => v.toFixed(2)).join(', ')}] mm</div>
            </div>
          )}
          {drRes && (
            <div className="rounded p-2 space-y-1 rf-mono text-[10.5px] min-w-0" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
              <div className="font-semibold font-sans flex flex-wrap items-center justify-between gap-1.5">
                <div className="flex flex-wrap items-center gap-1 min-w-0">
                  <span>TE01δ 介质谐振器 (εr={drRes.er})</span>
                  {drStale && (
                    <span className="rf-tag am text-[9.5px]">规格已变更，结果已过期 · 请重算</span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-1">
                  {drRes.mesh_3d && (
                    <button
                      type="button"
                      disabled={drStale}
                      title={drStale ? staleBtnTooltip : '查看 TE01δ 介质谐振器 3D 模型'}
                      className="rf-btn sm pri"
                      onClick={() =>
                        setPreview3D({
                          title: `TE01δ 介质谐振器 3D 预览 (${drRes.ceramic_name})`,
                          subtitle: `Ø${drRes.puck_diameter_mm}×H${drRes.puck_height_mm} mm · εr=${drRes.er} · Qu≈${drRes.estimated_unloaded_q}`,
                          sceneData: drRes.mesh_3d!,
                        })
                      }
                    >
                      <Eye className="w-3 h-3" /> 3D
                    </button>
                  )}
                  {drRes.export_content && (
                    <button
                      type="button"
                      disabled={drStale}
                      title={drStale ? staleBtnTooltip : '下载 TE01δ 介质谐振器 3D STEP 模型'}
                      className="rf-btn sm ghost"
                      onClick={() => downloadText('dr_te01d_cavity.step', drRes.export_content || '')}
                    >
                      <Download className="w-3 h-3" /> STEP
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={drStale}
                    className={`rf-btn sm ${openEmFamily === 'dr' && !drStale ? 'pri' : 'acc'}`}
                    title={
                      drStale
                        ? staleBtnTooltip
                        : '使用开源全波求解器 (openEMS / AWS Palace) 仿真或导出 TE01δ 介质谐振器求解包'
                    }
                    onClick={() => setOpenEmFamily((cur) => (cur === 'dr' ? null : 'dr'))}
                  >
                    开源 EM
                  </button>
                </div>
              </div>
              <div>陶瓷柱: Ø{drRes.puck_diameter_mm}×H{drRes.puck_height_mm} mm</div>
              <div>屏蔽腔: {drRes.cavity_width_mm}×H{drRes.cavity_height_mm} mm</div>
              <div>Qu≈{drRes.estimated_unloaded_q} · 估测 IL {drRes.estimated_il_db} dB · 杂散 {drRes.first_spurious_ghz} GHz</div>
            </div>
          )}
          {bsRes && (
            <div className="rounded p-2 space-y-1 rf-mono text-[10.5px] min-w-0" style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}>
              <div className="font-semibold font-sans flex flex-wrap items-center justify-between gap-1.5">
                <div className="flex flex-wrap items-center gap-1 min-w-0">
                  <span>
                    N={bsRes.order} 切比雪夫带阻 ({bsRes.implementation_style === 'microstrip_stub' ? '微带支节' : '同轴陷波腔'})
                  </span>
                  {bsStale && (
                    <span className="rf-tag am text-[9.5px]">规格已变更，结果已过期 · 请重算</span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-1">
                  {bsRes.mesh_3d && (
                    <button
                      type="button"
                      disabled={bsStale}
                      title={bsStale ? staleBtnTooltip : '查看带阻 / 陷波滤波器 3D 模型'}
                      className="rf-btn sm pri"
                      onClick={() =>
                        setPreview3D({
                          title: `带阻 / 陷波滤波器 3D 预览 (N=${bsRes.order})`,
                          subtitle: `${bsRes.implementation_style === 'microstrip_stub' ? '50Ω 微带 λg/4 开路支节' : '50Ω 矩形同轴母线 + 交替侧耦 λ/4 陷波腔'} · 陷波深度 ${bsRes.notch_depth_db} dB`,
                          sceneData: bsRes.mesh_3d!,
                        })
                      }
                    >
                      <Eye className="w-3 h-3" /> 3D
                    </button>
                  )}
                  {bsRes.export_content && (
                    <button
                      type="button"
                      disabled={bsStale}
                      title={bsStale ? staleBtnTooltip : '下载带阻 / 陷波滤波器 3D STEP 模型'}
                      className="rf-btn sm ghost"
                      onClick={() =>
                        downloadText(
                          `bandstop_${bsRes.implementation_style ?? bsStyle}_N${bsRes.order}.step`,
                          bsRes.export_content || '',
                        )
                      }
                    >
                      <Download className="w-3 h-3" /> STEP
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={bsStale}
                    className={`rf-btn sm ${openEmFamily === 'bs' && !bsStale ? 'pri' : 'acc'}`}
                    title={
                      bsStale
                        ? staleBtnTooltip
                        : '使用开源全波求解器 (openEMS / AWS Palace) 仿真或导出带阻/陷波求解包'
                    }
                    onClick={() => setOpenEmFamily((cur) => (cur === 'bs' ? null : 'bs'))}
                  >
                    开源 EM
                  </button>
                </div>
              </div>
              <div>陷波深度: <b style={{ color: 'var(--ok)' }}>{bsRes.notch_depth_db} dB</b> · BW₃dB={bsRes.bw_3db_mhz} MHz</div>
              <div>通带外插损: {bsRes.outer_passband_il_db} dB · 回损: {bsRes.outer_passband_rl_db} dB</div>
              <div>λ/4 谐振器基准长: {bsRes.quarter_wave_length_mm} mm</div>
              {bsRes.freq_mhz && bsRes.freq_mhz.length > 2 && (
                <div className="h-[130px] w-full pt-1">
                  <EChartBox option={bsChartOption} className="w-full h-full" />
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {openEmFamily === 'wg' && wgRes && !wgStale && (
        <OpenSourceEmCard
          compact
          filterKind="waveguide_iris"
          centerFreqMhz={clamp(spec.center_freq_mhz, 1200, 250000)}
          bandwidthMhz={clamp(
            spec.bandwidth_mhz,
            Math.max(20, 0.01 * clamp(spec.center_freq_mhz, 1200, 250000)),
            0.15 * clamp(spec.center_freq_mhz, 1200, 250000),
          )}
          buildGeometryPayload={() => ({
            filter_kind: 'waveguide_iris',
            order: wgRes.cavity_lengths_mm.length,
            band_name: wgRes.band,
            flange_style: wgRes.flange_style,
            a_mm: wgRes.a_mm,
            b_mm: wgRes.b_mm,
            cavity_lengths_mm: wgRes.cavity_lengths_mm,
            iris_widths_mm: wgRes.iris_widths_mm,
            iris_thickness_mm: wgRes.iris_thickness_mm ?? 1.5,
            ...(wgRes.cross_iris?.length ? { cross_iris: wgRes.cross_iris } : {}),
            ...(wgRes.negative_cross_pairs?.length ? { negative_cross_pairs: wgRes.negative_cross_pairs } : {}),
          })}
        />
      )}

      {openEmFamily === 'dr' && drRes && !drStale && (
        <OpenSourceEmCard
          compact
          filterKind="dielectric_resonator"
          centerFreqMhz={clamp(spec.center_freq_mhz, 500, 60000)}
          bandwidthMhz={clamp(
            spec.bandwidth_mhz,
            Math.max(5, 0.005 * clamp(spec.center_freq_mhz, 500, 60000)),
            0.12 * clamp(spec.center_freq_mhz, 500, 60000),
          )}
          buildGeometryPayload={() => ({
            filter_kind: 'dielectric_resonator',
            order: clamp(Math.round(drRes.order ?? spec.order), 2, 16),
            puck_diameter_mm: drRes.puck_diameter_mm,
            puck_height_mm: drRes.puck_height_mm,
            support_diameter_mm: drRes.support_diameter_mm ?? Number((0.55 * drRes.puck_diameter_mm).toFixed(3)),
            support_height_mm: drRes.support_height_mm ?? Number((0.55 * drRes.puck_height_mm).toFixed(3)),
            cavity_width_mm: drRes.cavity_width_mm,
            cavity_height_mm: drRes.cavity_height_mm,
            iris_widths_mm: drRes.iris_widths_mm,
            ...(drRes.cross_iris?.length ? { cross_iris: drRes.cross_iris } : {}),
            ...(drRes.negative_cross_pairs?.length ? { negative_cross_pairs: drRes.negative_cross_pairs } : {}),
            ceramic_er: drRes.er,
            ceramic_tan_d: drRes.ceramic_tan_d ?? drRes.tan_d ?? 1e-4,
            ceramic_name: drRes.ceramic_name,
          })}
        />
      )}

      {openEmFamily === 'bs' && bsRes && !bsStale && (
        <OpenSourceEmCard
          compact
          filterKind="bandstop_notch"
          centerFreqMhz={clamp(spec.center_freq_mhz, 10, 180000)}
          bandwidthMhz={clamp(
            spec.bandwidth_mhz,
            0.5,
            Math.min(45000, 0.45 * clamp(spec.center_freq_mhz, 10, 180000)),
          )}
          buildGeometryPayload={() => ({
            filter_kind: 'bandstop_notch',
            order: bsRes.order,
            implementation_style: bsRes.implementation_style ?? bsStyle,
            center_freq_mhz: clamp(spec.center_freq_mhz, 10, 180000),
            stopband_bw_mhz: clamp(
              spec.bandwidth_mhz,
              0.5,
              Math.min(45000, 0.45 * clamp(spec.center_freq_mhz, 10, 180000)),
            ),
            prototype_g_values: bsRes.prototype_g_values ?? [],
            housing_material: cavityConfig.material,
            substrate_er: cavityConfig.substrateEr > 1 ? cavityConfig.substrateEr : 3.55,
            substrate_height_mm: cavityConfig.substrateHeightMm > 0.05 ? cavityConfig.substrateHeightMm : 0.508,
          })}
        />
      )}

      <Family3DPreviewModal
        open={preview3D !== null}
        title={preview3D?.title ?? ''}
        subtitle={preview3D?.subtitle}
        sceneData={preview3D?.sceneData ?? null}
        onClose={() => setPreview3D(null)}
      />
    </div>
  )
}
