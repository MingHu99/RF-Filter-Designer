import { Fragment, Suspense, lazy, memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { Camera, Crosshair, MapPin, Play, Table2, Trash2, Zap } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { adaptTraceSwatchColor } from '../lib/chartTheme'
import { evaluateMasks, mapNormalizedOmegaToMhz, mapTzToPhysicalMhz } from '../lib/rfMetrics'
import {
  MAX_SNAPSHOTS,
  formatSnapshotLegendLabel,
  formatSnapshotMetaShort,
} from '../store/filterStore/helpers'
import { type ActivePlotTab, useFilterStore } from '../store/useFilterStore'
import { EChartBox } from './EChartBox'
import { LocalSensitivityStrip } from './LocalSensitivityStrip'
import { MarkerTable } from './MarkerTable'
import { ErrorBoundary } from './ui/ErrorBoundary'
import { SplitResizer } from './ui/SplitResizer'

const CatTuningPanel = memo(
  lazy(() => import('./CatTuningPanel').then((m) => ({ default: m.CatTuningPanel }))),
)
const CmeDiagnosticsPanel = memo(
  lazy(() => import('./CmeDiagnosticsPanel').then((m) => ({ default: m.CmeDiagnosticsPanel }))),
)
const DimensionPanel = memo(
  lazy(() => import('./DimensionDiplexerPanel').then((m) => ({ default: m.DimensionPanel }))),
)
const DiplexerPanel = memo(
  lazy(() => import('./DiplexerPanel').then((m) => ({ default: m.DiplexerPanel }))),
)
const EmOptimizationPanel = memo(
  lazy(() => import('./EmOptimizationPanel').then((m) => ({ default: m.EmOptimizationPanel }))),
)
const ReliabilityPanel = memo(
  lazy(() => import('./ReliabilityPanel').then((m) => ({ default: m.ReliabilityPanel }))),
)

function StagePanelFallback() {
  return (
    <div
      className="h-full w-full flex items-center justify-center text-xs font-mono"
      style={{ color: 'var(--t2)', background: 'var(--s1)' }}
    >
      正在按需加载工作台模块…
    </div>
  )
}

const MARKER_COLORS = [
  '#f43f5e',
  '#fbbf24',
  '#a78bfa',
  '#38bdf8',
  '#34d399',
  '#fb923c',
  '#e879f9',
  '#facc15',
]

function escapeHtml(raw: unknown): string {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

const SAFE_CSS_COLOR_RE =
  /^(?:#[0-9a-f]{3,8}|(?:rgb|rgba|hsl|hsla)\(\s*[0-9.%\s,/+-]+\s*\)|var\(\s*--[a-z0-9_-]+\s*\))$/i

function sanitizeCssColor(raw: unknown, fallback = 'var(--ac)'): string {
  if (typeof raw !== 'string') return fallback
  const trimmed = raw.trim()
  return SAFE_CSS_COLOR_RE.test(trimmed) ? trimmed : fallback
}

function interpolateAtFreq(freqs: number[], values: number[], targetMhz: number): number | null {
  const n = Math.min(freqs.length, values.length)
  if (n === 0 || !Number.isFinite(targetMhz)) return null
  if (targetMhz < freqs[0] || targetMhz > freqs[n - 1]) return null
  if (targetMhz === freqs[0]) return Number.isFinite(values[0]) ? values[0] : null
  if (targetMhz === freqs[n - 1]) return Number.isFinite(values[n - 1]) ? values[n - 1] : null
  let lo = 0
  let hi = n - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (freqs[mid] <= targetMhz) lo = mid
    else hi = mid
  }
  const f0 = freqs[lo]
  const f1 = freqs[hi]
  const span = f1 - f0
  if (span <= 1e-12) return Number.isFinite(values[lo]) ? values[lo] : null
  const t = (targetMhz - f0) / span
  const interp = values[lo] + t * (values[hi] - values[lo])
  return Number.isFinite(interp) ? interp : null
}

const KEEP_ALIVE_TABS: ActivePlotTab[] = [
  'reliability',
  'dimension',
  'diplexer',
  'em_3d',
  'cme',
  'cat',
]

function EmptySynthState({
  title,
  description,
  onSynthesize,
  busy,
}: {
  title: string
  description: string
  onSynthesize: () => void
  busy: boolean
}) {
  return (
    <div className="h-full w-full flex flex-col items-center justify-center p-6 text-center">
      <div
        className="max-w-sm rounded-xl border border-dashed p-6 space-y-3"
        style={{ borderColor: 'var(--ln2)', background: 'var(--s2)' }}
      >
        <div className="text-sm font-semibold" style={{ color: 'var(--t0)' }}>
          {title}
        </div>
        <p className="text-xs leading-relaxed" style={{ color: 'var(--t2)' }}>
          {description}
        </p>
        <button
          type="button"
          disabled={busy}
          onClick={onSynthesize}
          className="rf-btn pri px-3.5 h-7 text-xs"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          {busy ? '综合计算中...' : '立即运行综合 (Ctrl+↵)'}
        </button>
      </div>
    </div>
  )
}

export const ResponsePlots = memo(function ResponsePlots() {
  const {
    spec,
    response,
    polynomials,
    masks,
    snapshots,
    activeStage,
    activeTab,
    theme,
    coTuneSplitOpen,
    plotMarkers,
    isSynthesizing,
    localSensitivity,
    localSensitivityLoading,
    setPlotMarkers,
    removeSnapshot,
    clearSnapshots,
    synthesize,
    inspectLocalSensitivityAtFreq,
  } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      response: s.response,
      polynomials: s.polynomials,
      masks: s.masks,
      snapshots: s.snapshots,
      activeStage: s.activeStage,
      activeTab: s.activeTab,
      theme: s.theme,
      coTuneSplitOpen: s.coTuneSplitOpen,
      plotMarkers: s.plotMarkers,
      isSynthesizing: s.isSynthesizing,
      localSensitivity: s.localSensitivity,
      localSensitivityLoading: s.localSensitivityLoading,
      setPlotMarkers: s.setPlotMarkers,
      removeSnapshot: s.removeSnapshot,
      clearSnapshots: s.clearSnapshots,
      synthesize: s.synthesize,
      inspectLocalSensitivityAtFreq: s.inspectLocalSensitivityAtFreq,
    })),
  )

  const [clickDropMarker, setClickDropMarker] = useState<boolean>(true)
  const [sensitivityProbeMode, setSensitivityProbeMode] = useState<boolean>(false)
  const [snapshotManagerOpen, setSnapshotManagerOpen] = useState<boolean>(false)
  const [markerTableOpen, setMarkerTableOpen] = useState<boolean>(() => plotMarkers.length > 0)
  const [refMarkerId, setRefMarkerId] = useState<number | null>(null)
  const prevMarkerCountRef = useRef<number>(plotMarkers.length)
  useEffect(() => {
    if (plotMarkers.length > prevMarkerCountRef.current) {
      setMarkerTableOpen(true)
    }
    prevMarkerCountRef.current = plotMarkers.length
  }, [plotMarkers.length])
  const [traceVis, setTraceVis] = useState({
    s11: true,
    s21: true,
    s22: false,
    masks: true,
    snapshots: true,
  })
  const [coTuneLeftPct, setCoTuneLeftPct] = useState<number>(() => {
    try {
      const raw = window.localStorage.getItem('rf_pane_cotune_pct')
      if (raw !== null) {
        const parsed = Number(raw)
        if (Number.isFinite(parsed) && parsed >= 28 && parsed <= 72) return parsed
      }
    } catch {
      // Ignore storage access errors
    }
    return 52
  })
  const splitContainerRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        window.localStorage.setItem('rf_pane_cotune_pct', String(coTuneLeftPct))
      } catch {
        // Ignore storage write errors
      }
    }, 200)
    return () => window.clearTimeout(timer)
  }, [coTuneLeftPct])

  const addMarkerAtFreq = useCallback(
    (rawFreq: number) => {
      if (!response || !Number.isFinite(rawFreq)) return
      const fMin = response.freq_mhz[0] ?? 0
      const fMax = response.freq_mhz[response.freq_mhz.length - 1] ?? rawFreq
      const clamped = Number(Math.max(fMin, Math.min(fMax, rawFreq)).toFixed(3))
      setPlotMarkers((prev) => {
        const nextId = prev.reduce((acc, m) => Math.max(acc, m.id), 0) + 1
        return prev.length >= 8
          ? [...prev.slice(1), { id: nextId, freqMhz: clamped }]
          : [...prev, { id: nextId, freqMhz: clamped }]
      })
    },
    [response, setPlotMarkers],
  )

  const updateMarkerFreq = useCallback(
    (id: number, rawFreq: number) => {
      if (!response || !Number.isFinite(rawFreq)) return
      const fMin = response.freq_mhz[0] ?? 0
      const fMax = response.freq_mhz[response.freq_mhz.length - 1] ?? rawFreq
      const clamped = Number(Math.max(fMin, Math.min(fMax, rawFreq)).toFixed(3))
      setPlotMarkers((prev) => prev.map((m) => (m.id === id ? { ...m, freqMhz: clamped } : m)))
    },
    [response, setPlotMarkers],
  )

  const removeMarker = useCallback(
    (id: number) => {
      setPlotMarkers((prev) => prev.filter((m) => m.id !== id))
    },
    [setPlotMarkers],
  )

  const handlePlotClick = useCallback(
    (xFreqMhz: number) => {
      if (sensitivityProbeMode) {
        void inspectLocalSensitivityAtFreq(xFreqMhz)
        return
      }
      if (!clickDropMarker) return
      addMarkerAtFreq(xFreqMhz)
    },
    [sensitivityProbeMode, inspectLocalSensitivityAtFreq, clickDropMarker, addMarkerAtFreq],
  )

  const handleInspectWorstPassbandS11 = useCallback(() => {
    if (!response || response.freq_mhz.length === 0) return
    const pbLo = spec.filter_type === 'lowpass' ? 0 : mapNormalizedOmegaToMhz(spec, -1)
    const pbHi = spec.filter_type === 'lowpass' ? spec.bandwidth_mhz : mapNormalizedOmegaToMhz(spec, 1)
    let worstIdx = -1
    let worstS11 = -Infinity
    for (let i = 0; i < response.freq_mhz.length; i += 1) {
      const f = response.freq_mhz[i]
      if (f >= pbLo && f <= pbHi && response.s11_db[i] > worstS11) {
        worstS11 = response.s11_db[i]
        worstIdx = i
      }
    }
    const targetF =
      worstIdx >= 0
        ? response.freq_mhz[worstIdx]
        : spec.filter_type === 'lowpass'
          ? spec.bandwidth_mhz * 0.5
          : spec.center_freq_mhz
    void inspectLocalSensitivityAtFreq(targetF, 's11')
  }, [response, spec, inspectLocalSensitivityAtFreq])

  const markerReadouts = useMemo(() => {
    if (!response) return []
    return plotMarkers.map((m, idx) => ({
      ...m,
      label: `M${idx + 1}`,
      color: MARKER_COLORS[idx % MARKER_COLORS.length],
      s11Db: interpolateAtFreq(response.freq_mhz, response.s11_db, m.freqMhz),
      s21Db: interpolateAtFreq(response.freq_mhz, response.s21_db, m.freqMhz),
      s22Db: interpolateAtFreq(response.freq_mhz, response.s22_db, m.freqMhz),
      gdNs: interpolateAtFreq(response.freq_mhz, response.group_delay_ns, m.freqMhz),
      phaseDeg: interpolateAtFreq(response.freq_mhz, response.s21_phase_deg, m.freqMhz),
    }))
  }, [response, plotMarkers])

  // Lazy-mount + CSS hidden keep-alive for heavy stateful panels (#8, #L4)
  const [visitedTabs, setVisitedTabs] = useState<Set<ActivePlotTab>>(() => new Set([activeTab]))

  useEffect(() => {
    setVisitedTabs((prev) => {
      const needEm = coTuneSplitOpen && !prev.has('em_3d')
      const needCme = coTuneSplitOpen && !prev.has('cme')
      if (prev.has(activeTab) && !needEm && !needCme) return prev
      const next = new Set(prev)
      next.add(activeTab)
      if (coTuneSplitOpen) {
        next.add('em_3d')
        next.add('cme')
      }
      return next
    })
  }, [activeTab, coTuneSplitOpen])

  const maskEval = useMemo(() => evaluateMasks(response, masks), [response, masks])
  const tzMhzList = useMemo(() => mapTzToPhysicalMhz(spec, polynomials), [spec, polynomials])

  const sparamOption = useMemo<EChartsOption>(() => {
    // Gate expensive 401-point zip/ECharts option builds to the visible tab only
    if (!response || coTuneSplitOpen || activeTab !== 'sparam') return {}
    const zip = (y: number[]) => response.freq_mhz.map((f, i) => [f, Number(y[i].toFixed(3))])

    const buildMaskArea = (m: (typeof masks)[number]) => {
      const status = maskEval?.perMask[m.id]?.status ?? 'pass'
      const isFail = status === 'fail'
      const isUncovered = status === 'uncovered' || status === 'partial'
      const statusSuffix = isFail ? ' ✗' : status === 'partial' ? ' (部分覆盖)' : status === 'uncovered' ? ' (未覆盖)' : ''
      return [
        {
          name: `[${m.parameter.toUpperCase()}] ${m.comparator === 'le' ? '≤' : '≥'} ${m.limit_db}dB${statusSuffix}`,
          xAxis: m.f_start_mhz,
          yAxis: m.comparator === 'le' ? m.limit_db : -80,
          itemStyle: isFail
            ? {
                color: 'rgba(244, 63, 94, 0.16)',
                borderColor: 'rgba(244, 63, 94, 0.75)',
                borderWidth: 1.2,
                borderType: 'dashed' as const,
              }
            : isUncovered
              ? {
                  color: 'rgba(245, 158, 11, 0.09)',
                  borderColor: 'rgba(245, 158, 11, 0.45)',
                  borderWidth: 1,
                  borderType: 'dashed' as const,
                }
              : {
                  color: 'rgba(148, 163, 184, 0.07)',
                  borderColor: 'rgba(148, 163, 184, 0.34)',
                  borderWidth: 1,
                  borderType: 'dashed' as const,
                },
          label: {
            color: isFail ? '#fda4af' : isUncovered ? '#fcd34d' : '#94a3b8',
            fontSize: 10,
            position: 'insideTop' as const,
          },
        },
        {
          xAxis: m.f_stop_mhz,
          yAxis: m.comparator === 'le' ? 5 : m.limit_db,
        },
      ]
    }

    const s11MaskAreas = traceVis.masks ? masks.filter((m) => m.parameter === 's11').map(buildMaskArea) : []
    const s21MaskAreas = traceVis.masks ? masks.filter((m) => m.parameter === 's21').map(buildMaskArea) : []

    // V4 Passband green zone tint (exact geometric edges for bandpass, [0, fc] for lowpass)
    const pbStartMhz =
      spec.filter_type === 'lowpass' ? 0 : mapNormalizedOmegaToMhz(spec, -1)
    const pbStopMhz =
      spec.filter_type === 'lowpass' ? spec.bandwidth_mhz : mapNormalizedOmegaToMhz(spec, 1)
    const fmtEdge = (v: number) =>
      Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1)
    const passbandZone =
      Number.isFinite(pbStartMhz) && Number.isFinite(pbStopMhz) && pbStopMhz > pbStartMhz
        ? [
            [
              {
                name: `通带 ${fmtEdge(pbStartMhz)}–${fmtEdge(pbStopMhz)}`,
                xAxis: Number(pbStartMhz.toFixed(3)),
                yAxis: -80,
                itemStyle: { color: 'rgba(52, 211, 153, 0.04)' },
                label: {
                  color: 'rgba(52, 211, 153, 0.55)',
                  fontSize: 9.5,
                  fontFamily: 'monospace',
                  position: 'insideBottom' as const,
                },
              },
              {
                xAxis: Number(pbStopMhz.toFixed(3)),
                yAxis: 2,
              },
            ],
          ]
        : []

    const fMin = response.freq_mhz[0] ?? 0
    const fMax = response.freq_mhz[response.freq_mhz.length - 1] ?? 0
    const visibleTzs = tzMhzList.filter((f) => f >= fMin && f <= fMax)
    const visibleMarkers = markerReadouts.filter((mk) => mk.freqMhz >= fMin && mk.freqMhz <= fMax)

    const sparamMarkLines = [
      ...visibleTzs.map((f) => ({
        xAxis: Number(f.toFixed(2)),
        lineStyle: { color: 'rgba(251, 191, 36, 0.45)', type: 'dotted' as const, width: 1.2 },
        label: {
          color: '#fbbf24',
          fontSize: 10,
          fontFamily: 'monospace',
          position: 'insideEndTop' as const,
          formatter: () => `TZ ${f.toFixed(1)}`,
        },
      })),
      ...visibleMarkers.map((mk) => ({
        xAxis: mk.freqMhz,
        lineStyle: { color: mk.color, type: 'dashed' as const, width: 1.5 },
        label: {
          color: '#0f172a',
          backgroundColor: mk.color,
          padding: [2, 4],
          borderRadius: 3,
          fontSize: 10,
          fontWeight: 'bold' as const,
          fontFamily: 'monospace',
          position: 'insideEndTop' as const,
          formatter: () => `${mk.label} ${mk.freqMhz.toFixed(1)}`,
        },
      })),
      ...(localSensitivity &&
      localSensitivity.freq_mhz >= fMin &&
      localSensitivity.freq_mhz <= fMax
        ? [
            {
              xAxis: localSensitivity.freq_mhz,
              lineStyle: { color: '#f59e0b', type: 'solid' as const, width: 2 },
              label: {
                color: '#0f172a',
                backgroundColor: '#f59e0b',
                padding: [2, 5],
                borderRadius: 3,
                fontSize: 10,
                fontWeight: 'bold' as const,
                fontFamily: 'monospace',
                position: 'insideStartTop' as const,
                formatter: () => `∂S 探针 ${localSensitivity.freq_mhz.toFixed(1)}`,
              },
            },
          ]
        : []),
    ]

    const s11MarkerPoints = visibleMarkers
      .filter((mk) => mk.s11Db !== null)
      .map((mk) => ({
        name: mk.label,
        coord: [mk.freqMhz, Number((mk.s11Db as number).toFixed(3))],
        symbol: 'diamond',
        symbolSize: 9,
        itemStyle: { color: mk.color, borderColor: '#0f172a', borderWidth: 1.2 },
        label: { show: false },
      }))

    const s21MarkerPoints = visibleMarkers
      .filter((mk) => mk.s21Db !== null)
      .map((mk) => ({
        name: mk.label,
        coord: [mk.freqMhz, Number((mk.s21Db as number).toFixed(3))],
        symbol: 'circle',
        symbolSize: 8,
        itemStyle: { color: mk.color, borderColor: '#0f172a', borderWidth: 1.2 },
        label: {
          show: true,
          formatter: mk.label,
          position: 'top' as const,
          color: mk.color,
          fontSize: 10,
          fontWeight: 'bold' as const,
          fontFamily: 'monospace',
        },
      }))

    const series: EChartsOption['series'] = []
    if (traceVis.s11) {
      series.push({
        name: 'S11 (dB)',
        type: 'line',
        showSymbol: false,
        data: zip(response.s11_db),
        lineStyle: { color: '#38bdf8', width: 1.8 },
        markPoint: s11MarkerPoints.length > 0 ? { silent: true, data: s11MarkerPoints as never } : undefined,
        markArea:
          s11MaskAreas.length > 0 || (!traceVis.s21 && passbandZone.length > 0)
            ? {
                silent: true,
                data: [...s11MaskAreas, ...(!traceVis.s21 ? passbandZone : [])] as never,
              }
            : undefined,
        markLine:
          !traceVis.s21 && sparamMarkLines.length > 0
            ? {
                silent: true,
                symbol: 'none',
                data: sparamMarkLines as never,
              }
            : undefined,
      })
    }
    if (traceVis.s21) {
      series.push({
        name: 'S21 (dB)',
        type: 'line',
        showSymbol: false,
        data: zip(response.s21_db),
        lineStyle: { color: '#fbbf24', width: 1.9 },
        markPoint: s21MarkerPoints.length > 0 ? { silent: true, data: s21MarkerPoints as never } : undefined,
        markArea:
          s21MaskAreas.length > 0 || passbandZone.length > 0
            ? {
                silent: true,
                data: [...passbandZone, ...s21MaskAreas] as never,
              }
            : undefined,
        markLine:
          sparamMarkLines.length > 0
            ? {
                silent: true,
                symbol: 'none',
                data: sparamMarkLines as never,
              }
            : undefined,
      })
    }
    if (traceVis.s22) {
      series.push({
        name: 'S22 (dB)',
        type: 'line',
        showSymbol: false,
        data: zip(response.s22_db),
        lineStyle: { color: '#64748b', width: 1.2, type: 'dashed', opacity: 0.75 },
      })
    }

    if (!traceVis.s11 && !traceVis.s21 && (passbandZone.length > 0 || sparamMarkLines.length > 0)) {
      series.push({
        name: '__overlay_anchors__',
        type: 'line',
        silent: true,
        showSymbol: false,
        lineStyle: { opacity: 0, width: 0 },
        data: [],
        markArea: passbandZone.length > 0 ? { silent: true, data: passbandZone as never } : undefined,
        markLine: sparamMarkLines.length > 0 ? { silent: true, symbol: 'none', data: sparamMarkLines as never } : undefined,
      })
    }

    if (traceVis.snapshots) {
      for (const snap of snapshots) {
        const safeZip = (xs: number[], ys: number[]) => {
          const n = Math.min(xs.length, ys.length)
          const pts: [number, number][] = []
          for (let i = 0; i < n; i += 1) {
            if (Number.isFinite(xs[i]) && Number.isFinite(ys[i])) {
              pts.push([xs[i], Number(ys[i].toFixed(3))])
            }
          }
          return pts
        }
        series.push(
          {
            name: `${formatSnapshotLegendLabel(snap)} S11`,
            type: 'line',
            showSymbol: false,
            data: safeZip(snap.freq_mhz, snap.s11_db),
            lineStyle: { color: snap.color, width: 1.2, type: 'dashed', opacity: 0.75 },
          },
          {
            name: `${formatSnapshotLegendLabel(snap)} S21`,
            type: 'line',
            showSymbol: false,
            data: safeZip(snap.freq_mhz, snap.s21_db),
            lineStyle: { color: snap.color, width: 1.2, type: 'dotted', opacity: 0.75 },
          },
        )
      }
    }

    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'cross',
          lineStyle: { color: 'rgba(230,237,246,0.45)', width: 1 },
          crossStyle: { color: 'rgba(230,237,246,0.22)', type: 'dashed' },
          label: { backgroundColor: '#162033', borderColor: '#33415a', borderWidth: 1, color: '#e6edf6', fontFamily: 'monospace', fontSize: 10 },
        },
        backgroundColor: 'rgba(16, 23, 38, 0.96)',
        borderColor: '#33415a',
        borderWidth: 1,
        textStyle: { color: '#e6edf6', fontSize: 11, fontFamily: 'monospace' },
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : []
          if (items.length === 0) return ''
          const fVal = Number((items[0] as { value?: [number, number] }).value?.[0] ?? 0)
          let s11v: number | null = null
          let s21v: number | null = null
          const rows = items
            .map((it) => {
              const p = it as { seriesName?: unknown; color?: unknown; value?: [number, number] }
              const v = Number(p.value?.[1] ?? 0)
              const rawName = typeof p.seriesName === 'string' ? p.seriesName : ''
              if (rawName.startsWith('S11')) s11v = v
              if (rawName.startsWith('S21')) s21v = v
              const safeName = escapeHtml(rawName)
              const safeColor = sanitizeCssColor(p.color, 'var(--ac)')
              return `<div style="display:flex;justify-content:space-between;gap:12px"><span><span style="display:inline-block;width:8px;height:2px;background:${safeColor};vertical-align:middle;margin-right:5px"></span>${safeName}</span><b>${v.toFixed(2)} dB</b></div>`
            })
            .join('')
          // Live mask margin readout at hovered frequency (report all overlapping masks)
          const activeMasks = masks.filter((m) => fVal >= m.f_start_mhz && fVal <= m.f_stop_mhz)
          const marginLines = activeMasks
            .map((activeMask) => {
              const meas = activeMask.parameter === 's11' ? s11v : s21v
              if (meas === null) return ''
              const margin =
                activeMask.comparator === 'le'
                  ? activeMask.limit_db - meas
                  : meas - activeMask.limit_db
              const ok = margin >= 0
              const safeParam = escapeHtml(activeMask.parameter.toUpperCase())
              const cmp = activeMask.comparator === 'le' ? '≤' : '≥'
              return `<div style="color:${ok ? 'var(--ok-tx)' : 'var(--er-tx)'}">${safeParam} (${cmp}${activeMask.limit_db}dB) 裕量 ${margin >= 0 ? '+' : ''}${margin.toFixed(2)} dB ${ok ? '✓ PASS' : '✕ FAIL'}</div>`
            })
            .filter(Boolean)
          const marginRow =
            marginLines.length > 0
              ? `<div style="margin-top:4px;padding-top:3px;border-top:1px solid var(--ln2)">${marginLines.join('')}</div>`
              : ''
          return `<div style="min-width:165px"><div style="color:var(--ac-tx);font-weight:700;border-bottom:1px solid var(--ln2);padding-bottom:2px;margin-bottom:4px">${fVal.toFixed(2)} MHz</div>${rows}${marginRow}</div>`
        },
      },
      grid: { left: 48, right: 18, top: 30, bottom: 44 },
      dataZoom: [
        { type: 'inside', xAxisIndex: 0 },
        { type: 'slider', xAxisIndex: 0, height: 12, bottom: 6, borderColor: '#1a2335', backgroundColor: '#0b101b', fillerColor: 'rgba(56,189,248,0.14)' },
      ],
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        nameTextStyle: { color: '#94a6be', fontSize: 10 },
        axisLabel: { color: '#94a6be', fontSize: 10, fontFamily: 'monospace' },
        splitLine: { lineStyle: { color: '#111a2a' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -80,
        max: 4,
        nameTextStyle: { color: '#94a6be', fontSize: 10 },
        axisLabel: { color: '#94a6be', fontSize: 10, fontFamily: 'monospace' },
        splitLine: { lineStyle: { color: '#111a2a' } },
      },
      series,
    }
  }, [
    response,
    masks,
    maskEval,
    snapshots,
    tzMhzList,
    markerReadouts,
    traceVis,
    spec,
    localSensitivity,
    coTuneSplitOpen,
    activeTab,
  ])

  const gdPhaseOption = useMemo<EChartsOption>(() => {
    // Gate expensive group-delay / phase zip builds to the visible tab only
    if (!response || coTuneSplitOpen || activeTab !== 'gd_phase') return {}
    const fMin = response.freq_mhz[0] ?? 0
    const fMax = response.freq_mhz[response.freq_mhz.length - 1] ?? 0
    const visibleMarkers = markerReadouts.filter((mk) => mk.freqMhz >= fMin && mk.freqMhz <= fMax)
    const zip = (y: number[]) => {
      const n = Math.min(response.freq_mhz.length, y.length)
      const pts: [number, number][] = []
      for (let i = 0; i < n; i += 1) {
        if (Number.isFinite(response.freq_mhz[i]) && Number.isFinite(y[i])) {
          pts.push([response.freq_mhz[i], Number(y[i].toFixed(3))])
        }
      }
      return pts
    }
    const gdMarkLines = visibleMarkers.map((mk) => ({
      xAxis: mk.freqMhz,
      lineStyle: { color: mk.color, type: 'dashed' as const, width: 1.5 },
      label: {
        color: '#0f172a',
        backgroundColor: mk.color,
        padding: [2, 4],
        borderRadius: 3,
        fontSize: 10,
        fontWeight: 'bold' as const,
        fontFamily: 'monospace',
        position: 'insideEndTop' as const,
        formatter: () => `${mk.label} ${mk.freqMhz.toFixed(1)}`,
      },
    }))
    const gdMarkerPoints = visibleMarkers
      .filter((mk) => mk.gdNs !== null)
      .map((mk) => ({
        name: mk.label,
        coord: [mk.freqMhz, Number((mk.gdNs as number).toFixed(3))],
        symbol: 'circle',
        symbolSize: 9,
        itemStyle: { color: mk.color, borderColor: '#0f172a', borderWidth: 1.2 },
        label: {
          show: true,
          formatter: mk.label,
          position: 'top' as const,
          color: mk.color,
          fontSize: 10,
          fontWeight: 'bold' as const,
          fontFamily: 'monospace',
        },
      }))
    const phaseMarkerPoints = visibleMarkers
      .filter((mk) => mk.phaseDeg !== null)
      .map((mk) => ({
        name: mk.label,
        coord: [mk.freqMhz, Number((mk.phaseDeg as number).toFixed(3))],
        symbol: 'diamond',
        symbolSize: 8,
        itemStyle: { color: mk.color, borderColor: '#0f172a', borderWidth: 1.2 },
        label: { show: false },
      }))
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'cross' },
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 4, textStyle: { color: '#94a3b8', fontSize: 11 } },
      grid: { left: 52, right: 54, top: 36, bottom: 34 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        axisLabel: { color: '#94a3b8', fontSize: 11 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: [
        {
          type: 'value',
          name: 'GD (ns)',
          nameTextStyle: { color: '#34d399', fontSize: 11 },
          axisLabel: { color: '#94a3b8', fontSize: 11 },
          splitLine: { lineStyle: { color: '#1e293b' } },
        },
        {
          type: 'value',
          name: 'Phase (°)',
          min: -180,
          max: 180,
          nameTextStyle: { color: '#818cf8', fontSize: 11 },
          axisLabel: { color: '#94a3b8', fontSize: 11 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'Group Delay (ns)',
          type: 'line',
          yAxisIndex: 0,
          showSymbol: false,
          data: zip(response.group_delay_ns),
          lineStyle: { color: '#34d399', width: 2.2 },
          markPoint: gdMarkerPoints.length > 0 ? { silent: true, data: gdMarkerPoints as never } : undefined,
          markLine: gdMarkLines.length > 0 ? { silent: true, symbol: 'none', data: gdMarkLines as never } : undefined,
        },
        {
          name: 'S21 Phase (°)',
          type: 'line',
          yAxisIndex: 1,
          showSymbol: false,
          data: zip(response.s21_phase_deg),
          lineStyle: { color: '#818cf8', width: 1.5, opacity: 0.85 },
          markPoint: phaseMarkerPoints.length > 0 ? { silent: true, data: phaseMarkerPoints as never } : undefined,
        },
      ],
    }
  }, [response, markerReadouts, coTuneSplitOpen, activeTab])

  const poleZeroOption = useMemo<EChartsOption>(() => {
    if (!polynomials) return {}
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'item',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
      },
      legend: { top: 4, textStyle: { color: '#94a3b8', fontSize: 11 } },
      grid: { left: 52, right: 24, top: 36, bottom: 36 },
      xAxis: {
        type: 'value',
        name: 'Re(s) = σ',
        nameLocation: 'middle',
        nameGap: 22,
        axisLabel: { color: '#94a3b8', fontSize: 11 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'Im(s) = jω',
        axisLabel: { color: '#94a3b8', fontSize: 11 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        {
          name: 'Passband [-j, +j]',
          type: 'line',
          data: [
            [0, -1],
            [0, 1],
          ],
          lineStyle: { color: '#22d3ee', width: 4, opacity: 0.45 },
          symbol: 'none',
        },
        {
          name: 'Hurwitz Poles (E)',
          type: 'scatter',
          symbol: 'path://M-5,-5 L5,5 M5,-5 L-5,5',
          symbolSize: 11,
          itemStyle: { color: '#f43f5e', borderColor: '#f43f5e', borderWidth: 2 },
          data: polynomials.poles.map((p) => [Number(p.real.toFixed(4)), Number(p.imag.toFixed(4))]),
        },
        {
          name: 'Reflection Zeros (F)',
          type: 'scatter',
          symbol: 'emptyCircle',
          symbolSize: 9,
          itemStyle: { color: '#22d3ee', borderWidth: 2 },
          data: polynomials.reflection_zeros.map((z) => [
            Number(z.real.toFixed(4)),
            Number(z.imag.toFixed(4)),
          ]),
        },
        {
          name: 'Transmission Zeros (P)',
          type: 'scatter',
          symbol: 'diamond',
          symbolSize: 12,
          itemStyle: { color: '#fbbf24' },
          data: polynomials.transmission_zeros.map((z) => [
            Number(z.real.toFixed(4)),
            Number(z.imag.toFixed(4)),
          ]),
        },
      ],
    }
  }, [polynomials])

  return (
    <div className="flex-1 min-h-0 flex flex-col">
      {/* Stage 1 V6 Instrument Chart Panel Header (Hidden on Diplexer & Co-Tune Split) */}
      {!coTuneSplitOpen && activeStage === 'synth' && activeTab !== 'diplexer' && (
        <div className="@container p-1.5 pb-0 shrink-0 relative">
          <div
            className="rf-ph rounded-t-[7px]"
            style={{ border: '1px solid var(--ln)', borderBottom: '1px solid var(--ln)' }}
          >
            <b>
              {activeTab === 'sparam'
                ? 'S 参数'
                : activeTab === 'gd_phase'
                  ? '群时延 & 相位'
                  : '复频域极零点'}
            </b>

            {/* V4 Trace Toggles */}
            {activeTab === 'sparam' && (
              <div className="rf-trc">
                {(
                  [
                    ['s11', 'S11', '#38bdf8'],
                    ['s21', 'S21', '#fbbf24'],
                    ['s22', 'S22', '#64748b'],
                    ['masks', '目标指标', '#fb7185'],
                  ] as [keyof typeof traceVis, string, string][]
                ).map(([key, lbl, col]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setTraceVis((v) => ({ ...v, [key]: !v[key] }))}
                    className={traceVis[key] ? 'on' : ''}
                  >
                    <u
                      className="inline-block w-2.5 h-0.5 no-underline"
                      style={{
                        background: adaptTraceSwatchColor(col, theme),
                        opacity: traceVis[key] ? 1 : 0.3,
                      }}
                    />
                    {lbl}
                  </button>
                ))}
                {snapshots.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setTraceVis((v) => ({ ...v, snapshots: !v.snapshots }))}
                    className={traceVis.snapshots ? 'on' : ''}
                  >
                    <u
                      className="inline-block w-2.5 h-0.5 no-underline"
                      style={{
                        background: adaptTraceSwatchColor(snapshots[0].color, theme),
                        opacity: traceVis.snapshots ? 1 : 0.3,
                      }}
                    />
                    快照({snapshots.length})
                  </button>
                )}
              </div>
            )}

            <div className="flex-1" />

            {/* Single-Row Inline Marker Pills + Docked Marker Table Toggle */}
            {response && (activeTab === 'sparam' || activeTab === 'gd_phase') && (
              <div className="flex items-center gap-1 min-w-0 overflow-hidden">
                {markerReadouts.slice(0, 3).map((mk) => (
                  <span
                    key={mk.id}
                    className="inline-flex items-center gap-1 h-[19px] px-1.5 rounded text-[10.5px] rf-mono whitespace-nowrap"
                    style={{ background: 'var(--s3)', border: '1px solid var(--ln2)', color: 'var(--t1)' }}
                    title={`${mk.label} @ ${mk.freqMhz.toFixed(2)} MHz · S11=${mk.s11Db?.toFixed(2) ?? '--'} dB · S21=${mk.s21Db?.toFixed(2) ?? '--'} dB · GD=${mk.gdNs?.toFixed(2) ?? '--'} ns`}
                  >
                    <i
                      className="not-italic font-bold"
                      style={{ color: adaptTraceSwatchColor(mk.color, theme) }}
                    >
                      {mk.label}
                    </i>
                    <span>{mk.freqMhz.toFixed(1)}</span>
                    <span style={{ color: 'var(--t3)' }}>·</span>
                    <span>
                      {activeTab === 'sparam'
                        ? `${mk.s11Db?.toFixed(1) ?? '--'} dB`
                        : `${mk.gdNs?.toFixed(1) ?? '--'} ns`}
                    </span>
                    <button
                      type="button"
                      onClick={() => removeMarker(mk.id)}
                      className="opacity-60 hover:opacity-100 cursor-pointer ml-0.5"
                      title={`删除 ${mk.label}`}
                    >
                      ×
                    </button>
                  </span>
                ))}
                {markerReadouts.length > 3 && (
                  <button
                    type="button"
                    onClick={() => setMarkerTableOpen((v) => !v)}
                    className={`rf-btn sm rf-mono ${markerTableOpen ? 'on' : 'acc'}`}
                    title={`展开底部频标表 (Markers) 查看全部 ${markerReadouts.length} 个读数`}
                  >
                    +{markerReadouts.length - 3}
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => {
                    setSensitivityProbeMode((v) => !v)
                  }}
                  className={`rf-btn sm ${sensitivityProbeMode ? 'warn' : 'ghost'}`}
                  title="开启后点击曲线任意频点即可分析 ∂S/∂M 灵敏度排序，并反向联动高亮拓扑图与 3D 部件"
                >
                  <Crosshair className="w-3 h-3" />
                  <span className="hidden @2xl:inline">
                    {sensitivityProbeMode ? '灵敏度探针开' : '灵敏度探针'}
                  </span>
                </button>
                {activeTab === 'sparam' && (
                  <button
                    type="button"
                    disabled={localSensitivityLoading}
                    onClick={handleInspectWorstPassbandS11}
                    className="rf-btn sm ghost"
                    title="一键定位通带最差 S11 失配频点，计算最敏感腔体/耦合窗并联动高亮 3D 部件"
                  >
                    <Zap className="w-3 h-3" style={{ color: 'var(--wa)' }} />
                    <span className="hidden @3xl:inline">最差失配归因</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setSensitivityProbeMode(false)
                    setClickDropMarker((v) => !v)
                  }}
                  className={`rf-btn sm ${!sensitivityProbeMode && clickDropMarker ? 'on' : 'ghost'}`}
                  title="点击曲线直接落 Marker"
                >
                  <MapPin className="w-3 h-3" />
                  <span className="hidden @3xl:inline">
                    {!sensitivityProbeMode && clickDropMarker ? '落标开' : '落标关'}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => setMarkerTableOpen((v) => !v)}
                  className={`rf-btn sm ${markerTableOpen ? 'on' : 'ghost'}`}
                  title="展开/收起底部频标表 (Markers)（含 Δ 参考与预设落标）"
                >
                  <Table2 className="w-3 h-3" />
                  <span>
                    频标表
                    <span className="hidden @3xl:inline"> (Markers)</span>
                    {markerReadouts.length > 0 ? ` (${markerReadouts.length})` : ''}
                  </span>
                </button>
                {markerReadouts.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setPlotMarkers([])}
                    className="rf-btn sm icon ghost"
                    title="清空所有 Marker"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                )}
              </div>
            )}

            {/* Snapshot quick-remove pills + full manager entry (all snapshots deletable) */}
            {snapshots.length > 0 && activeTab === 'sparam' && (
              <div className="flex items-center gap-1 shrink-0">
                <div className="hidden @4xl:flex items-center gap-1">
                  {snapshots.slice(-2).map((sn) => (
                    <span
                      key={sn.id}
                      className="rf-tag rf-mono"
                      title={
                        sn.specMeta
                          ? `${sn.label} · ${formatSnapshotMetaShort(sn.specMeta)}`
                          : sn.label
                      }
                    >
                      <span
                        className="w-1.5 h-1.5 rounded-full"
                        style={{ backgroundColor: adaptTraceSwatchColor(sn.color, theme) }}
                      />
                      {sn.label}
                      <button
                        type="button"
                        onClick={() => removeSnapshot(sn.id)}
                        className="opacity-65 hover:opacity-100 cursor-pointer"
                        title={`删除快照 ${sn.label}`}
                      >
                        ×
                      </button>
                    </span>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => setSnapshotManagerOpen((v) => !v)}
                  className={`rf-btn sm ${snapshotManagerOpen ? 'on' : 'ghost'}`}
                  title={`管理全部快照 (${snapshots.length}/${MAX_SNAPSHOTS})：查看 N / f0 / BW / 拓扑 / 时间戳元数据，删除任意旧快照或一键清空`}
                  aria-expanded={snapshotManagerOpen}
                >
                  <Camera className="w-3 h-3" />
                  <span>快照管理 ({snapshots.length})</span>
                </button>
              </div>
            )}
          </div>
          {snapshots.length > 0 && activeTab === 'sparam' && snapshotManagerOpen && (
            <div
              role="dialog"
              aria-label="曲线快照管理"
              className="absolute right-1.5 top-full mt-1 z-40 w-[360px] max-w-[calc(100%-12px)] rounded-lg p-2 space-y-1.5"
              style={{
                background: 'var(--s2)',
                border: '1px solid var(--ln3)',
                boxShadow: 'var(--shadow-lg)',
                color: 'var(--t0)',
              }}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold">
                  全部曲线快照 ({snapshots.length}/{MAX_SNAPSHOTS})
                </span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => {
                      clearSnapshots()
                      setSnapshotManagerOpen(false)
                    }}
                    className="rf-btn sm danger"
                    title="一键清空所有曲线快照与图例"
                  >
                    <Trash2 className="w-3 h-3" /> 清空全部
                  </button>
                  <button
                    type="button"
                    onClick={() => setSnapshotManagerOpen(false)}
                    className="rf-btn sm icon ghost"
                    aria-label="关闭快照管理"
                    title="关闭快照管理"
                  >
                    ×
                  </button>
                </div>
              </div>
              <div className="max-h-[230px] overflow-y-auto space-y-1">
                {snapshots.map((sn) => (
                  <div
                    key={sn.id}
                    className="flex items-center gap-1.5 px-1.5 py-1 rounded text-[10.5px]"
                    style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
                  >
                    <span
                      className="w-2 h-2 rounded-full shrink-0"
                      style={{ backgroundColor: adaptTraceSwatchColor(sn.color, theme) }}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-semibold" title={sn.label}>
                        {sn.label}
                      </div>
                      <div className="truncate rf-mono text-[9.5px]" style={{ color: 'var(--t3)' }}>
                        {sn.specMeta
                          ? `${formatSnapshotMetaShort(sn.specMeta)} · ${new Date(sn.specMeta.createdAt).toLocaleTimeString('zh-CN', { hour12: false })}`
                          : '旧快照（无指标元数据）'}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => removeSnapshot(sn.id)}
                      className="rf-btn sm icon ghost shrink-0"
                      title={`删除快照 ${sn.label}`}
                      aria-label={`删除快照 ${sn.label}`}
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Active Plot / Tool Viewport (supports Keep-Alive Split-View for EM <-> CME Co-Tuning!) */}
      <div
        ref={splitContainerRef}
        className={`flex-1 min-h-[340px] lg:min-h-0 relative overflow-hidden ${
          coTuneSplitOpen
            ? 'flex flex-col lg:flex-row'
            : activeStage === 'synth' && activeTab !== 'diplexer'
              ? 'mx-1.5 mb-1.5 rounded-b-[7px]'
              : ''
        }`}
        style={
          !coTuneSplitOpen && activeStage === 'synth' && activeTab !== 'diplexer'
            ? {
                background: 'var(--s0)',
                borderLeft: '1px solid var(--ln)',
                borderRight: '1px solid var(--ln)',
                borderBottom: '1px solid var(--ln)',
              }
            : { background: 'var(--s0)' }
        }
      >
        {/* Stage 1: Synthesis & Live Plots */}
        {!coTuneSplitOpen && activeTab === 'sparam' &&
          (response ? (
            <div className="w-full h-full flex flex-col min-h-0">
              <div className="flex-1 min-h-[220px] relative">
                <EChartBox
                  option={sparamOption}
                  onPlotClick={handlePlotClick}
                  className={`w-full h-full ${sensitivityProbeMode || clickDropMarker ? 'cursor-crosshair' : ''}`}
                />
              </div>
              <LocalSensitivityStrip />
              {markerTableOpen && (
                <MarkerTable
                  spec={spec}
                  response={response}
                  theme={theme}
                  markers={markerReadouts}
                  refMarkerId={refMarkerId}
                  onSelectRef={setRefMarkerId}
                  onAddFreq={addMarkerAtFreq}
                  onUpdateFreq={updateMarkerFreq}
                  onRemove={removeMarker}
                  onInspectSensitivity={(f) => void inspectLocalSensitivityAtFreq(f, 's11')}
                  onClearAll={() => setPlotMarkers([])}
                  onCollapse={() => setMarkerTableOpen(false)}
                />
              )}
            </div>
          ) : (
            <EmptySynthState
              title="尚未生成滤波器频率响应"
              description="在左侧设置阶数、回波损耗、中心频率和传输零点后，运行综合即可实时绘制 S11/S21 曲线与目标指标。"
              onSynthesize={() => void synthesize()}
              busy={isSynthesizing}
            />
          ))}

        {!coTuneSplitOpen && activeTab === 'gd_phase' &&
          (response ? (
            <div className="w-full h-full flex flex-col min-h-0">
              <div className="flex-1 min-h-[220px] relative">
                <EChartBox
                  option={gdPhaseOption}
                  onPlotClick={handlePlotClick}
                  className={`w-full h-full ${clickDropMarker ? 'cursor-crosshair' : ''}`}
                />
              </div>
              {markerTableOpen && (
                <MarkerTable
                  spec={spec}
                  response={response}
                  theme={theme}
                  markers={markerReadouts}
                  refMarkerId={refMarkerId}
                  onSelectRef={setRefMarkerId}
                  onAddFreq={addMarkerAtFreq}
                  onUpdateFreq={updateMarkerFreq}
                  onRemove={removeMarker}
                  onClearAll={() => setPlotMarkers([])}
                  onCollapse={() => setMarkerTableOpen(false)}
                />
              )}
            </div>
          ) : (
            <EmptySynthState
              title="等待群时延与相位数据"
              description="综合完成后自动计算通带群时延（ns）与 S21 相位响应曲线。"
              onSynthesize={() => void synthesize()}
              busy={isSynthesizing}
            />
          ))}

        {!coTuneSplitOpen && activeTab === 'pole_zero' &&
          (polynomials ? (
            <EChartBox option={poleZeroOption} />
          ) : (
            <EmptySynthState
              title="等待多项式极零点分布"
              description="综合完成后展示复频域 Hurwitz 极点 (E)、反射零点 (F) 与传输零点 (P)。"
              onSynthesize={() => void synthesize()}
              busy={isSynthesizing}
            />
          ))}

        {/* Stages 1–5: Lazy-Mounted Keep-Alive Panels (zero remount across Stage ② ↔ ③ & EM↔CME Split!) */}
        {KEEP_ALIVE_TABS.map((tabId) => {
          const isSplitEm = coTuneSplitOpen && tabId === 'em_3d'
          const isSplitCme = coTuneSplitOpen && tabId === 'cme'
          const isVisible = coTuneSplitOpen ? isSplitEm || isSplitCme : activeTab === tabId
          if (!visitedTabs.has(tabId) && !isVisible) return null
          return (
            <Fragment key={tabId}>
              <div
                className={
                  !isVisible
                    ? 'hidden'
                    : isSplitEm
                      ? 'rf-split-lg h-1/2 lg:h-full overflow-hidden border-b lg:border-b-0 border-[var(--ln)]'
                      : isSplitCme
                        ? 'flex-1 min-w-0 h-1/2 lg:h-full overflow-hidden'
                        : 'h-full w-full'
                }
                style={
                  isSplitEm
                    ? ({ '--pane-w': `${coTuneLeftPct}%` } as React.CSSProperties)
                    : undefined
                }
              >
                <ErrorBoundary
                  sectionName={
                    tabId === 'reliability'
                      ? '工程可靠性工作台'
                      : tabId === 'dimension'
                        ? '非同轴物理尺寸工作台'
                        : tabId === 'diplexer'
                          ? '三端口双工器工作台'
                          : tabId === 'em_3d'
                            ? '3D 物理结构与 EM 全波工作台'
                            : tabId === 'cme'
                              ? 'CME 耦合矩阵诊断工作台'
                              : 'CAT 矢网引导调谐工作台'
                  }
                >
                  <Suspense fallback={<StagePanelFallback />}>
                    {tabId === 'reliability' && <ReliabilityPanel />}
                    {tabId === 'dimension' && <DimensionPanel isActiveVisible={isVisible} />}
                    {tabId === 'diplexer' && <DiplexerPanel />}
                    {tabId === 'em_3d' && <EmOptimizationPanel isActiveVisible={isVisible} />}
                    {tabId === 'cme' && <CmeDiagnosticsPanel />}
                    {tabId === 'cat' && <CatTuningPanel />}
                  </Suspense>
                </ErrorBoundary>
              </div>
              {isSplitEm && (
                <SplitResizer
                  direction="horizontal"
                  onResize={(dx) => {
                    const w = splitContainerRef.current?.clientWidth || 1200
                    const dPct = (dx / w) * 100
                    setCoTuneLeftPct((p) => Number(Math.max(28, Math.min(72, p + dPct)).toFixed(2)))
                  }}
                  onReset={() => setCoTuneLeftPct(52)}
                  className="hidden lg:flex"
                  title="左右拖拽调整 EM 与 CME 分屏比例 · 双击重置为 52/48"
                />
              )}
            </Fragment>
          )
        })}
      </div>
    </div>
  )
})
