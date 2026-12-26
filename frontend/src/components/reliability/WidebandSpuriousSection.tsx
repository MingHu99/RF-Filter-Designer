import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { Loader2, Play, Radio, ShieldAlert, X } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { postJsonEnvelope } from '../../lib/apiClient'
import {
  isPlanarLpfKind,
  resolveEffectivePlanarFreqs,
} from '../../lib/payloads/planarAndWaveguidePayload'
import { getChartTheme } from '../../lib/chartTheme'
import { useFilterStore } from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'
import { NumericInput } from '../NumericInput'
import { PcbReliabilitySection } from './PcbReliabilitySection'

interface SpuriousModeItem {
  mode_name: string
  freq_mhz: number
  ratio_to_f0: number
  peak_s21_db: number
  severity: 'critical' | 'warning' | 'info'
  mitigation_tip: string
}

interface WidebandSpuriousData {
  filter_kind: string
  fundamental_mhz: number
  max_freq_mhz: number
  freq_mhz: number[]
  s21_db: number[]
  s11_db: number[]
  spurious_modes: SpuriousModeItem[]
  first_spurious_mhz: number | null
  spurious_free_window_mhz: number
  spurious_free_ratio: number
  electrical_length_deg: number | null
  summary: string
}

const FILTER_KIND_LABELS: Record<string, string> = {
  coaxial_cavity: '同轴金属腔体 (Combline)',
  microstrip_hairpin: '微带发夹 (Hairpin)',
  microstrip_coupled_line: '微带平行耦合线',
  microstrip_open_loop: '微带开环 (Open-Loop)',
  microstrip_interdigital: '微带交指 (λ/4)',
  microstrip_stub_lc: '微带支节 LC 谐振器',
  microstrip_stepped_lpf: '微带阶跃阻抗 LPF',
  microstrip_radial_stub: '扇形/蝴蝶支节电容 LPF',
  microstrip_spiral_lc: '半集总 T 形支节 LC LPF',
  waveguide_iris: '矩形波导感性膜片',
  waveguide_circular: '圆波导 TE111 腔体',
  siw_cavity: 'SIW 介质集成波导',
  dielectric_resonator: '介质谐振器 (TE01δ)',
  bandstop_notch: '带阻 / 陷波滤波器',
  diplexer_manifold: '星形结双工器 (3-Port)',
}

export function WidebandSpuriousSection({ isActiveVisible = true }: { isActiveVisible?: boolean }) {
  const { activeMatrix, spec, cavityConfig, emSmData, wave3FamilyData, diplexerConfig, theme, clearStageStale } =
    useFilterStore(
      useShallow((s) => ({
        activeMatrix: s.activeMatrix,
        spec: s.spec,
        cavityConfig: s.cavityConfig,
        emSmData: s.emSmData,
        wave3FamilyData: s.wave3FamilyData,
        diplexerConfig: s.diplexerConfig,
        theme: s.theme,
        clearStageStale: s.clearStageStale,
      })),
    )

  const isLpfKind = isPlanarLpfKind(cavityConfig.filterKind)
  const showFcLabel = isLpfKind || spec.filter_type === 'lowpass'
  const { centerFreqMhz: effF0Nominal, bandwidthMhz: effBwNominal } = resolveEffectivePlanarFreqs(
    spec,
    cavityConfig.filterKind,
  )
  const effectiveBaseFreqMhz = isLpfKind ? effF0Nominal : spec.center_freq_mhz

  const [maxMult, setMaxMult] = useState<number>(4.5)
  const [fStartMhz, setFStartMhz] = useState<number>(() =>
    Number(Math.max(0.1, (showFcLabel ? 0.03 : 0.15) * effectiveBaseFreqMhz).toFixed(1)),
  )
  const [fStopMhz, setFStopMhz] = useState<number>(() =>
    Number(Math.max(1, effectiveBaseFreqMhz * 4.5).toFixed(1)),
  )
  const [rodLenOverride, setRodLenOverride] = useState<number | null>(null)
  const [showS11, setShowS11] = useState<boolean>(false)
  const [loading, setLoading] = useState<boolean>(false)
  const [err, setErr] = useState<string | null>(null)
  const [data, setData] = useState<WidebandSpuriousData | null>(null)

  useEffect(() => {
    const startDefault = Number(
      Math.max(0.1, (showFcLabel ? 0.03 : 0.15) * effectiveBaseFreqMhz).toFixed(1),
    )
    const stopDefault = Number(Math.max(startDefault + 1, effectiveBaseFreqMhz * maxMult).toFixed(1))
    setFStartMhz(startDefault)
    setFStopMhz(stopDefault)
    // Only reset default bounds when active base frequency or filter mode changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectiveBaseFreqMhz, showFcLabel])

  const rangeValidationErr = useMemo(() => {
    if (!Number.isFinite(effectiveBaseFreqMhz) || effectiveBaseFreqMhz <= 0) {
      return '基准频率 f₀/fc 必须大于 0 MHz'
    }
    if (!Number.isFinite(fStartMhz) || !Number.isFinite(fStopMhz)) {
      return '扫描起始与截止频率必须为有效有限数值'
    }
    if (fStartMhz <= 0) {
      return `起始频率 fStart (${fStartMhz} MHz) 必须大于 0 MHz`
    }
    const maxAllowedFreq = effectiveBaseFreqMhz * 6.0
    if (fStartMhz >= maxAllowedFreq) {
      return `起始频率 fStart (${fStartMhz} MHz) 须小于后端最大扫描上限 ${maxAllowedFreq.toFixed(1)} MHz (6×基准频率)`
    }
    if (fStopMhz <= fStartMhz) {
      return `截止频率 fStop (${fStopMhz} MHz) 必须严格大于起始频率 fStart (${fStartMhz} MHz)`
    }
    if (!Number.isFinite(maxMult) || maxMult < 2.2 || maxMult > 6.0) {
      return '扫描上限倍率须在 2.2× ~ 6.0× 之间'
    }
    if (
      cavityConfig.filterKind === 'coaxial_cavity' &&
      rodLenOverride !== null &&
      (!Number.isFinite(rodLenOverride) || rodLenOverride <= 0.2)
    ) {
      return '谐振杆长必须大于 0.2 mm'
    }
    return null
  }, [
    effectiveBaseFreqMhz,
    fStartMhz,
    fStopMhz,
    maxMult,
    cavityConfig.filterKind,
    rodLenOverride,
  ])

  const rodBaselineKey = `${cavityConfig.filterKind}|${spec.center_freq_mhz}|${cavityConfig.rodLengthMm}`
  const prevRodBaselineKeyRef = useRef<string>(rodBaselineKey)

  useEffect(() => {
    if (prevRodBaselineKeyRef.current === rodBaselineKey) return
    prevRodBaselineKeyRef.current = rodBaselineKey
    setRodLenOverride(null)
  }, [rodBaselineKey])

  // Extract derived coaxial rod length from Stage ② EM result (resonator_lengths_mm -> rod_lengths_mm -> cavityConfig.rodLengthMm)
  const derivedRodMm = useMemo(() => {
    if (cavityConfig.filterKind !== 'coaxial_cavity') return null
    const fd = (
      emSmData as {
        final_design?: { resonator_lengths_mm?: number[]; rod_lengths_mm?: number[] }
      } | null
    )?.final_design
    const lengths =
      Array.isArray(fd?.resonator_lengths_mm) && fd.resonator_lengths_mm.length > 0
        ? fd.resonator_lengths_mm
        : Array.isArray(fd?.rod_lengths_mm) && fd.rod_lengths_mm.length > 0
          ? fd.rod_lengths_mm
          : null
    if (lengths) {
      const finite = lengths.filter((v) => typeof v === 'number' && Number.isFinite(v) && v > 0.2)
      if (finite.length > 0) {
        const avg = finite.reduce((a, b) => a + b, 0) / finite.length
        if (Number.isFinite(avg) && avg > 0.2) return Number(avg.toFixed(2))
      }
    }
    if (Number.isFinite(cavityConfig.rodLengthMm) && cavityConfig.rodLengthMm > 0.2) {
      return Number(cavityConfig.rodLengthMm.toFixed(2))
    }
    return null
  }, [emSmData, cavityConfig.filterKind, cavityConfig.rodLengthMm])

  const abortRef = useRef<AbortController | null>(null)
  useEffect(() => () => abortRef.current?.abort(), [])

  const canRunSpurious = Boolean(activeMatrix) || isLpfKind

  const cancelAnalysis = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setLoading(false)
  }, [])

  const runAnalysis = useCallback(async () => {
    if (!canRunSpurious) return
    if (rangeValidationErr) {
      setErr(rangeValidationErr)
      return
    }
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    setLoading(true)
    setErr(null)
    try {
      const reqMaxMult = Number(
        Math.max(2.2, Math.min(6.0, Math.max(maxMult, fStopMhz / Math.max(1e-6, effectiveBaseFreqMhz)))).toFixed(3),
      )
      const effectiveFilterKind: string =
        cavityConfig.filterKind === 'waveguide_iris' && cavityConfig.waveguideMode === 'circular'
          ? 'waveguide_circular'
          : cavityConfig.filterKind
      const drObj = (wave3FamilyData.dr ?? null) as Record<string, unknown> | null
      const wgObj = (wave3FamilyData.waveguide ?? null) as Record<string, unknown> | null
      const { data: resData } = await postJsonEnvelope<WidebandSpuriousData>(
        '/api/v1/analyze/spurious',
        {
          matrix: isLpfKind ? undefined : activeMatrix,
          order: spec.order,
          filter_kind: effectiveFilterKind,
          filter_type:
            effectiveFilterKind === 'bandstop_notch'
              ? 'bandstop'
              : isLpfKind
                ? 'lowpass'
                : spec.filter_type,
          center_freq_mhz: isLpfKind ? effF0Nominal : spec.center_freq_mhz,
          bandwidth_mhz: isLpfKind ? effF0Nominal : effBwNominal,
          return_loss_db: spec.return_loss_db,
          unloaded_q: spec.unloaded_q,
          cavity_width_mm: cavityConfig.cavityWidthMm,
          cavity_height_mm: cavityConfig.cavityHeightMm,
          rod_length_mm:
            effectiveFilterKind === 'coaxial_cavity' ? (rodLenOverride ?? derivedRodMm) : null,
          radius_mm:
            effectiveFilterKind === 'waveguide_circular' &&
            typeof wgObj?.diameter_mm === 'number' &&
            wgObj.diameter_mm > 1
              ? Number((wgObj.diameter_mm / 2).toFixed(3))
              : undefined,
          puck_diameter_mm:
            effectiveFilterKind === 'dielectric_resonator' &&
            typeof drObj?.puck_diameter_mm === 'number'
              ? drObj.puck_diameter_mm
              : undefined,
          puck_height_mm:
            effectiveFilterKind === 'dielectric_resonator' &&
            typeof drObj?.puck_height_mm === 'number'
              ? drObj.puck_height_mm
              : undefined,
          ch2_center_freq_mhz:
            effectiveFilterKind === 'diplexer_manifold' ? diplexerConfig.ch2F0Mhz : undefined,
          ch2_bandwidth_mhz:
            effectiveFilterKind === 'diplexer_manifold' ? diplexerConfig.ch2BwMhz : undefined,
          substrate_er: cavityConfig.substrateEr,
          substrate_h_mm: cavityConfig.substrateHeightMm,
          z0_ohm: cavityConfig.z0Ohm,
          lpf_z_high_ohm: cavityConfig.lpfZHighOhm,
          lpf_z_low_ohm: cavityConfig.lpfZLowOhm,
          radial_angle_deg: cavityConfig.radialAngleDeg,
          radial_butterfly: cavityConfig.radialButterfly,
          spiral_shape: cavityConfig.spiralShape,
          stub_ind_z_ohm: cavityConfig.stubIndZOhm,
          stub_cap_z_ohm: cavityConfig.stubCapZOhm,
          ...(isLpfKind && cavityConfig.planarRejectionGoals?.length
            ? {
                rejection_goals: cavityConfig.planarRejectionGoals.map((g) => ({
                  freq_mhz: g.freqMhz,
                  freq_end_mhz: g.freqEndMhz && g.freqEndMhz > g.freqMhz ? g.freqEndMhz : null,
                  min_rejection_db: g.minRejectionDb,
                })),
              }
            : {}),
          max_freq_mult: reqMaxMult,
          num_points: 601,
        },
        { signal: controller.signal, fallbackError: '宽带寄生分析失败', timeoutMs: 45_000 },
      )
      if (!controller.signal.aborted && resData) {
        setData(resData)
        clearStageStale('analysis')
      }
    } catch (e) {
      if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setErr(e instanceof Error ? e.message : '宽带寄生分析失败')
    } finally {
      if (abortRef.current === controller) {
        setLoading(false)
      }
    }
  }, [
    canRunSpurious,
    rangeValidationErr,
    isLpfKind,
    activeMatrix,
    cavityConfig.filterKind,
    cavityConfig.waveguideMode,
    cavityConfig.cavityWidthMm,
    cavityConfig.cavityHeightMm,
    cavityConfig.substrateEr,
    cavityConfig.substrateHeightMm,
    cavityConfig.z0Ohm,
    cavityConfig.lpfZHighOhm,
    cavityConfig.lpfZLowOhm,
    cavityConfig.radialAngleDeg,
    cavityConfig.radialButterfly,
    cavityConfig.spiralShape,
    cavityConfig.stubIndZOhm,
    cavityConfig.stubCapZOhm,
    cavityConfig.planarRejectionGoals,
    wave3FamilyData.dr,
    wave3FamilyData.waveguide,
    diplexerConfig.ch2F0Mhz,
    diplexerConfig.ch2BwMhz,
    clearStageStale,
    spec,
    effF0Nominal,
    effBwNominal,
    effectiveBaseFreqMhz,
    rodLenOverride,
    derivedRodMm,
    maxMult,
    fStopMhz,
  ])

  const spuriousOriginSig = [
    cavityConfig.filterKind,
    cavityConfig.waveguideMode,
    spec.order,
    spec.center_freq_mhz,
    spec.bandwidth_mhz,
  ].join('|')
  const prevSpuriousSigRef = useRef(spuriousOriginSig)
  useEffect(() => {
    if (prevSpuriousSigRef.current === spuriousOriginSig) return
    prevSpuriousSigRef.current = spuriousOriginSig
    setData(null)
    setErr(null)
  }, [spuriousOriginSig])

  useEffect(() => {
    if (!isActiveVisible || !canRunSpurious || Boolean(rangeValidationErr)) return
    const timer = window.setTimeout(() => {
      void runAnalysis()
    }, 250)
    return () => window.clearTimeout(timer)
  }, [isActiveVisible, runAnalysis, canRunSpurious, rangeValidationErr])

  const chartOption = useMemo<EChartsOption>(() => {
    if (!data) return {}
    const ct = getChartTheme(theme)
    const safeZip = (xs: number[], ys: number[]) => {
      const n = Math.min(xs.length, ys.length)
      const pts: [number, number][] = []
      for (let i = 0; i < n; i += 1) {
        if (Number.isFinite(xs[i]) && Number.isFinite(ys[i])) {
          pts.push([Number(xs[i].toFixed(1)), Number(ys[i].toFixed(2))])
        }
      }
      return pts
    }
    const s21Pts = safeZip(data.freq_mhz, data.s21_db)
    const s11Pts = safeZip(data.freq_mhz, data.s11_db)
    const markLines = [
      {
        xAxis: Number(data.fundamental_mhz.toFixed(1)),
        lineStyle: { color: '#34d399', type: 'dashed' as const, width: 1.5 },
        label: {
          color: '#34d399',
          fontSize: 10,
          formatter: () => `${showFcLabel ? 'fc' : 'f₀'} ${data.fundamental_mhz.toFixed(0)}`,
        },
      },
      ...data.spurious_modes.map((m) => ({
        xAxis: m.freq_mhz,
        lineStyle: {
          color: m.severity === 'critical' ? '#fb7185' : m.severity === 'warning' ? '#fbbf24' : '#38bdf8',
          type: 'dotted' as const,
          width: 1.6,
        },
        label: {
          color: m.severity === 'critical' ? '#fb7185' : m.severity === 'warning' ? '#fbbf24' : '#38bdf8',
          fontSize: 9.5,
          position: 'insideEndTop' as const,
          formatter: () => `${m.ratio_to_f0.toFixed(2)}× (${m.freq_mhz.toFixed(0)})`,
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
      grid: { left: 50, right: 20, top: 36, bottom: 42 },
      dataZoom: [
        { type: 'inside' },
        {
          type: 'slider',
          height: 14,
          bottom: 4,
          backgroundColor: ct.dataZoomBg,
          borderColor: ct.dataZoomBorder,
          fillerColor: ct.dataZoomFill,
          textStyle: { color: ct.dataZoomText, fontSize: 10 },
        },
      ],
      xAxis: {
        type: 'value',
        scale: true,
        ...(() => {
          if (rangeValidationErr !== null) return {}
          const xMax = Math.min(fStopMhz, data.max_freq_mhz)
          return fStartMhz < xMax ? { min: fStartMhz, max: xMax } : {}
        })(),
        name: 'MHz',
        axisLabel: { color: ct.axisLabel, fontSize: 10 },
        splitLine: { lineStyle: { color: ct.splitLine } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -95,
        max: 2,
        axisLabel: { color: ct.axisLabel, fontSize: 10 },
        splitLine: { lineStyle: { color: ct.splitLine } },
      },
      series: [
        {
          name: '宽带 S21 (dB)',
          type: 'line',
          showSymbol: false,
          data: s21Pts,
          lineStyle: { color: '#fb923c', width: 2 },
          markLine: { silent: true, symbol: 'none', data: markLines as never },
        },
        ...(showS11
          ? [
              {
                name: '宽带 S11 (dB)',
                type: 'line' as const,
                showSymbol: false,
                data: s11Pts,
                lineStyle: { color: '#38bdf8', width: 1.4, type: 'dashed' as const },
              },
            ]
          : []),
      ],
    }
  }, [data, showS11, showFcLabel, theme, rangeValidationErr, fStartMhz, fStopMhz])

  return (
    <div className="w-full h-full flex flex-col lg:flex-row overflow-hidden text-xs">
      {/* Left Control Column */}
      <aside
        className="w-full lg:w-[270px] shrink-0 overflow-y-auto p-2.5 space-y-2.5 border-b lg:border-b-0 lg:border-r"
        style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
      >
        <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
          <Radio className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
          <span>宽带寄生与高次模分析</span>
        </div>

        <div
          className="rounded-lg p-2.5 space-y-2"
          style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
        >
          <div className="flex items-center justify-between text-[11px]">
            <span style={{ color: 'var(--t2)' }}>联动物理制式</span>
            <span className="rf-tag cy">
              {(() => {
                const effKind =
                  cavityConfig.filterKind === 'waveguide_iris' &&
                  cavityConfig.waveguideMode === 'circular'
                    ? 'waveguide_circular'
                    : cavityConfig.filterKind
                return FILTER_KIND_LABELS[effKind] ?? effKind
              })()}
            </span>
          </div>
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span style={{ color: 'var(--t2)' }}>扫描上限倍率</span>
            <div className="inline-flex items-center gap-1">
              <NumericInput
                min={2.2}
                max={6.0}
                step={0.5}
                precision={1}
                value={maxMult}
                onChange={(v) => {
                  setMaxMult(v)
                  if (effectiveBaseFreqMhz > 0) {
                    setFStopMhz(Number((effectiveBaseFreqMhz * v).toFixed(1)))
                  }
                }}
                className="rf-inp sm w-16 text-right rf-mono"
              />
              <span className="rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
                ×{showFcLabel ? 'fc' : 'f₀'}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5 pt-1 border-t text-[10.5px]" style={{ borderColor: 'var(--ln)' }}>
            <label className="space-y-0.5">
              <span style={{ color: 'var(--t3)' }}>起始 fStart (MHz)</span>
              <NumericInput
                min={0}
                max={500000}
                step={50}
                precision={1}
                value={fStartMhz}
                onChange={setFStartMhz}
                className="rf-inp sm w-full text-right rf-mono"
              />
            </label>
            <label className="space-y-0.5">
              <span style={{ color: 'var(--t3)' }}>截止 fStop (MHz)</span>
              <NumericInput
                min={0}
                max={500000}
                step={100}
                precision={1}
                value={fStopMhz}
                onChange={(v) => {
                  setFStopMhz(v)
                  if (effectiveBaseFreqMhz > 0 && Number.isFinite(v) && v > 0) {
                    setMaxMult(Number(Math.max(2.2, Math.min(6.0, v / effectiveBaseFreqMhz)).toFixed(1)))
                  }
                }}
                className="rf-inp sm w-full text-right rf-mono"
              />
            </label>
          </div>
          {rangeValidationErr && (
            <div className="rf-banner bad text-[10.5px] py-1">{rangeValidationErr}</div>
          )}

          {cavityConfig.filterKind === 'coaxial_cavity' && (
            <div className="space-y-1 pt-1 border-t" style={{ borderColor: 'var(--ln)' }}>
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span style={{ color: 'var(--t2)' }}>谐振杆长 (mm)</span>
                <NumericInput
                  min={1}
                  max={300}
                  step={0.5}
                  precision={2}
                  value={rodLenOverride ?? derivedRodMm ?? Number(((299792.458 / spec.center_freq_mhz) * 0.175).toFixed(2))}
                  onChange={setRodLenOverride}
                  className="rf-inp sm w-20 text-right rf-mono"
                />
              </div>
              <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
                腔体截面联动 Stage ②：{cavityConfig.cavityWidthMm}×{cavityConfig.cavityHeightMm} mm
              </div>
            </div>
          )}

          {cavityConfig.filterKind !== 'coaxial_cavity' && cavityConfig.filterKind !== 'waveguide_iris' && (
            <div className="text-[10.5px] pt-1 border-t rf-mono" style={{ borderColor: 'var(--ln)', color: 'var(--t2)' }}>
              基板联动：εr = {cavityConfig.substrateEr.toFixed(2)} · h = {cavityConfig.substrateHeightMm} mm
            </div>
          )}

          <label className="flex items-center gap-1.5 text-[11px] cursor-pointer select-none pt-1" style={{ color: 'var(--t1)' }}>
            <input
              type="checkbox"
              checked={showS11}
              onChange={(e) => setShowS11(e.target.checked)}
              className="accent-cyan-500"
            />
            <span>叠加宽带 S11 反射曲线</span>
          </label>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={loading || !canRunSpurious || Boolean(rangeValidationErr)}
              title={rangeValidationErr ?? undefined}
              onClick={() => void runAnalysis()}
              className="rf-btn pri flex-1 justify-center"
            >
              {loading ? (
                <Loader2 className="w-3 h-3 animate-spin" />
              ) : (
                <Play className="w-3 h-3 fill-current" />
              )}
              {loading ? '扫描计算中...' : '运行宽带寄生扫描'}
            </button>
            {loading && (
              <button
                type="button"
                onClick={cancelAnalysis}
                className="rf-btn danger shrink-0"
                title="立即取消当前宽带寄生扫描"
              >
                <X className="w-3 h-3" /> 取消
              </button>
            )}
          </div>
        </div>

        {data && (
          <div
            className="rounded-lg p-2.5 text-[10.5px] leading-relaxed"
            style={{ background: 'var(--s2)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
          >
            {data.summary}
          </div>
        )}
      </aside>

      {/* Right Wideband Chart + Spurious Mode Table */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-2 gap-2 overflow-y-auto">
        {err && err !== rangeValidationErr && <div className="rf-banner bad">{err}</div>}
        {isLpfKind && <PcbReliabilitySection />}

        {data && (
          <div className="rf-kstrip shrink-0">
            <div className="rf-kc" style={{ borderColor: data.spurious_free_ratio < 2.2 ? 'var(--wa-l)' : 'var(--ok-l)' }}>
              <span>无寄生窗口比 (SFW)</span>
              <b style={{ color: data.spurious_free_ratio < 2.2 ? 'var(--wa)' : 'var(--ok)' }}>
                {data.spurious_free_ratio.toFixed(2)}×
              </b>
              <small>{data.spurious_free_window_mhz.toFixed(0)} MHz</small>
            </div>
            <div className="rf-kc">
              <span>首个寄生模频点</span>
              <b style={{ color: data.first_spurious_mhz ? 'var(--er)' : 'var(--ok)' }}>
                {data.first_spurious_mhz ? `${data.first_spurious_mhz.toFixed(0)}` : '无'}
              </b>
              <small>{data.first_spurious_mhz ? 'MHz' : `≤${maxMult}×`}</small>
            </div>
            {data.electrical_length_deg !== null && (
              <div className="rf-kc">
                <span>谐振器电长度 θ₀</span>
                <b style={{ color: 'var(--ac)' }}>{data.electrical_length_deg.toFixed(1)}°</b>
                <small>{data.electrical_length_deg < 60 ? '宽阻带' : '常规'}</small>
              </div>
            )}
            <div className="rf-kc">
              <span>检出寄生/高次模</span>
              <b>{data.spurious_modes.length}</b>
              <small>个</small>
            </div>
          </div>
        )}

        <div className="rf-panel flex-1 min-h-[240px]">
          <div className="rf-ph">
            <b>宽带频率响应 ({showFcLabel ? '0.03' : '0.15'} ~ {maxMult.toFixed(1)}× {showFcLabel ? 'fc' : 'f₀'})</b>
            <div className="flex-1" />
            {data && <span className="rf-tag cy rf-mono">最高 {data.max_freq_mhz.toFixed(0)} MHz</span>}
          </div>
          <div className="flex-1 min-h-[200px] p-1" style={{ background: 'var(--s0)' }}>
            {data ? (
              <EChartBox option={chartOption} className="w-full h-full" />
            ) : (
              <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
                {loading ? '正在计算宽带谐波与高次模分布...' : '点击左侧「运行宽带寄生扫描」'}
              </div>
            )}
          </div>
        </div>

        {/* Spurious Modes & Engineering Mitigation Table */}
        {data && data.spurious_modes.length > 0 && (
          <div className="rf-panel shrink-0">
            <div className="rf-ph">
              <ShieldAlert className="w-3.5 h-3.5" style={{ color: 'var(--wa)' }} />
              <b>检出寄生通带 / 高次模与工程抑制建议</b>
            </div>
            <div className="overflow-x-auto max-h-[200px] overflow-y-auto">
              <table className="rf-tbl compact w-full">
                <thead>
                  <tr>
                    <th>寄生/高次模式</th>
                    <th className="n">频率 (MHz)</th>
                    <th className="n">倍频比</th>
                    <th className="n">峰值 S21</th>
                    <th>风险等级</th>
                    <th>工程抑制建议</th>
                  </tr>
                </thead>
                <tbody>
                  {data.spurious_modes.map((m, idx) => (
                    <tr key={`${m.mode_name}-${idx}`}>
                      <td className="font-medium" style={{ color: 'var(--t0)' }}>{m.mode_name}</td>
                      <td className="n rf-mono">{m.freq_mhz.toFixed(1)}</td>
                      <td className="n rf-mono">{m.ratio_to_f0.toFixed(2)}×</td>
                      <td className="n rf-mono" style={{ color: m.peak_s21_db > -15 ? 'var(--er)' : 'var(--wa)' }}>
                        {m.peak_s21_db.toFixed(1)} dB
                      </td>
                      <td>
                        <span className={`rf-tag ${m.severity === 'critical' ? 'er' : m.severity === 'warning' ? 'am' : 'cy'}`}>
                          {m.severity === 'critical' ? '高风险' : m.severity === 'warning' ? '关注' : '参考'}
                        </span>
                      </td>
                      <td className="wrap" style={{ color: 'var(--t2)' }}>{m.mitigation_tip}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
