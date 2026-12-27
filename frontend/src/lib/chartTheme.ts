import type { EChartsOption } from 'echarts'
import type { UiTheme } from '../store/useFilterStore'

/** Canonical trace color tokens shared across all RF S-parameter & calibration charts. */
export const TRACE_COLORS = {
  s11: '#38bdf8',
  s21: '#fb923c',
  target: '#34d399',
  highlight: '#f59e0b',
} as const

export interface ChartThemePalette {
  titleText: string
  axisLabel: string
  axisName: string
  axisLine: string
  splitLine: string
  legendText: string
  tooltipBg: string
  tooltipBorder: string
  tooltipText: string
  dataZoomBg: string
  dataZoomBorder: string
  dataZoomFill: string
  dataZoomText: string
}

export function getChartTheme(theme: UiTheme): ChartThemePalette {
  if (theme === 'light') {
    return {
      titleText: '#0f172a',
      axisLabel: '#475569',
      axisName: '#334155',
      axisLine: '#b2c2d6',
      splitLine: '#dbe4f0',
      legendText: '#334155',
      tooltipBg: 'rgba(255, 255, 255, 0.96)',
      tooltipBorder: '#b2c2d6',
      tooltipText: '#0f172a',
      dataZoomBg: '#e4ebf4',
      dataZoomBorder: '#b2c2d6',
      dataZoomFill: 'rgba(2, 132, 199, 0.16)',
      dataZoomText: '#334155',
    }
  }
  return {
    titleText: '#ebf1f8',
    axisLabel: '#94a6be',
    axisName: '#6c809c',
    axisLine: '#263652',
    splitLine: '#141f33',
    legendText: '#94a6be',
    tooltipBg: 'rgba(15, 22, 37, 0.95)',
    tooltipBorder: '#395075',
    tooltipText: '#ebf1f8',
    dataZoomBg: '#0b101b',
    dataZoomBorder: '#1b263b',
    dataZoomFill: 'rgba(56, 189, 248, 0.14)',
    dataZoomText: '#8c9db5',
  }
}

const LIGHT_COLOR_MAP: Record<string, string> = {
  '#0f172a': '#ffffff',
  '#0a0f1a': '#f8fafd',
  '#0b101b': '#e4ebf4',
  '#111a2a': '#dbe4f0',
  '#1e293b': '#dbe4f0',
  '#1b263b': '#cfd9e6',
  '#334155': '#b2c2d6',
  '#e2e8f0': '#0f172a',
  '#ebf1f8': '#0f172a',
  '#cbd5e1': '#334155',
  '#94a3b8': '#475569',
  '#94a6be': '#475569',
  '#64748b': '#475569',
  '#7dd3fc': '#0369a1',
  '#38bdf8': '#0284c7',
  '#22d3ee': '#0369a1',
  '#60a5fa': '#1d4ed8',
  '#818cf8': '#4338ca',
  '#2dd4bf': '#0f766e',
  '#6ee7b7': '#047857',
  '#34d399': '#047857',
  '#10b981': '#047857',
  '#fcd34d': '#92400e',
  '#facc15': '#a16207',
  '#fbbf24': '#b45309',
  '#f59e0b': '#b45309',
  '#fdba74': '#c2410c',
  '#fb923c': '#c2410c',
  '#fda4af': '#9f1239',
  '#fb7185': '#be123c',
  '#f43f5e': '#be123c',
  '#f472b6': '#be185d',
  '#f5d0fe': '#7e22ce',
  '#e879f9': '#a21caf',
  '#c4b5fd': '#6d28d9',
  '#c084fc': '#7e22ce',
  '#a78bfa': '#6d28d9',
}

const LIGHT_RGBA_RGB_MAP: Record<string, [number, number, number]> = {
  '52,211,153': [4, 120, 87],
  '56,189,248': [2, 132, 199],
  '34,211,238': [3, 105, 161],
  '251,191,36': [180, 83, 9],
  '245,158,11': [180, 83, 9],
  '251,146,60': [194, 65, 12],
  '251,113,133': [190, 18, 60],
  '244,63,94': [190, 18, 60],
  '167,139,250': [109, 40, 217],
  '148,163,184': [71, 85, 105],
}

const RGBA_RE = /^rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)$/i

function mapLightColor(val: unknown, preserveAlpha = false): unknown {
  if (typeof val !== 'string') return val
  const key = val.trim().toLowerCase()
  if (LIGHT_COLOR_MAP[key]) return LIGHT_COLOR_MAP[key]
  const m = RGBA_RE.exec(key)
  if (m) {
    const rgbKey = `${m[1]},${m[2]},${m[3]}`
    const alpha = Number(m[4])
    const mappedRgb = LIGHT_RGBA_RGB_MAP[rgbKey]
    if (mappedRgb) {
      if (preserveAlpha) {
        // Preserve translucency for fills/areas (slightly boost faint tints on white canvas)
        const nextAlpha = alpha < 0.08 ? Number((alpha * 1.75).toFixed(3)) : alpha
        return `rgba(${mappedRgb[0]}, ${mappedRgb[1]}, ${mappedRgb[2]}, ${Math.min(1, nextAlpha)})`
      }
      // For labels/strokes with translucent green/amber/cyan, use crisp readable text/line
      if (rgbKey === '52,211,153') return '#065f46'
      return `rgba(${mappedRgb[0]}, ${mappedRgb[1]}, ${mappedRgb[2]}, ${Math.max(alpha, 0.72)})`
    }
  }
  return val
}

/**
 * Maps a dark-mode trace hex color to its Cleanroom Light counterpart so
 * React legend toggles and swatches stay 100% consistent with ECharts traces.
 */
export function adaptTraceSwatchColor(color: string, theme: UiTheme): string {
  if (theme !== 'light') return color
  const mapped = mapLightColor(color, false)
  return typeof mapped === 'string' ? mapped : color
}

function adaptAxis(axis: unknown, pal: ChartThemePalette): unknown {
  if (!axis || typeof axis !== 'object') return axis
  if (Array.isArray(axis)) return axis.map((a) => adaptAxis(a, pal))
  const obj = axis as Record<string, unknown>
  const existingNameStyle =
    typeof obj.nameTextStyle === 'object' && obj.nameTextStyle
      ? (obj.nameTextStyle as Record<string, unknown>)
      : {}
  const mappedNameColor =
    typeof existingNameStyle.color === 'string' && existingNameStyle.color.trim()
      ? (mapLightColor(existingNameStyle.color, false) as string)
      : pal.axisName
  return {
    ...obj,
    nameTextStyle: {
      ...existingNameStyle,
      color: mappedNameColor,
    },
    axisLabel: {
      ...(typeof obj.axisLabel === 'object' && obj.axisLabel ? (obj.axisLabel as Record<string, unknown>) : {}),
      color: pal.axisLabel,
    },
    axisLine: {
      ...(typeof obj.axisLine === 'object' && obj.axisLine ? (obj.axisLine as Record<string, unknown>) : {}),
      lineStyle: {
        ...(typeof (obj.axisLine as Record<string, unknown> | undefined)?.lineStyle === 'object'
          ? ((obj.axisLine as Record<string, unknown>).lineStyle as Record<string, unknown>)
          : {}),
        color: pal.axisLine,
      },
    },
    splitLine:
      obj.splitLine && typeof obj.splitLine === 'object' && (obj.splitLine as Record<string, unknown>).show === false
        ? obj.splitLine
        : {
            ...(typeof obj.splitLine === 'object' && obj.splitLine ? (obj.splitLine as Record<string, unknown>) : {}),
            lineStyle: {
              ...(typeof (obj.splitLine as Record<string, unknown> | undefined)?.lineStyle === 'object'
                ? ((obj.splitLine as Record<string, unknown>).lineStyle as Record<string, unknown>)
                : {}),
              color: pal.splitLine,
            },
          },
  }
}

function hexLuminance(hex: string): number | null {
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim())
  if (!m) return null
  const n = parseInt(m[1], 16)
  const toLin = (c: number) => {
    const s = c / 255
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  }
  const r = toLin((n >> 16) & 255)
  const g = toLin((n >> 8) & 255)
  const b = toLin(n & 255)
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}

function adaptLabelNode(label: unknown): unknown {
  if (!label || typeof label !== 'object' || Array.isArray(label)) return label
  const lbl = label as Record<string, unknown>
  // Sync solid badge pill background with light-mode palette and pick high-contrast ink
  const hasSolidBadgeBg =
    typeof lbl.backgroundColor === 'string' &&
    lbl.backgroundColor.trim() !== '' &&
    lbl.backgroundColor.trim().toLowerCase() !== 'transparent'
  if (hasSolidBadgeBg) {
    const mappedBg = mapLightColor(lbl.backgroundColor, false)
    const bgStr = typeof mappedBg === 'string' ? mappedBg : String(lbl.backgroundColor)
    const lum = hexLuminance(bgStr)
    const inkColor = lum !== null ? (lum <= 0.35 ? '#ffffff' : '#0f172a') : lbl.color
    return {
      ...lbl,
      backgroundColor: bgStr,
      ...(inkColor !== undefined ? { color: inkColor } : {}),
    }
  }
  return { ...lbl, color: mapLightColor(lbl.color, false) }
}

function adaptLegendNode(
  legend: unknown,
  pal: ChartThemePalette,
  isMultiSeries: boolean,
  isLight: boolean,
): { value: unknown; changed: boolean } {
  if (!legend || typeof legend !== 'object') return { value: legend, changed: false }
  if (Array.isArray(legend)) {
    let anyChanged = false
    const mapped = legend.map((item) => {
      const res = adaptLegendNode(item, pal, isMultiSeries, isLight)
      if (res.changed) anyChanged = true
      return res.value
    })
    return { value: anyChanged ? mapped : legend, changed: anyChanged }
  }
  const lg = legend as Record<string, unknown>
  if (lg.show === false) {
    return { value: legend, changed: false }
  }
  const needsScroll = isMultiSeries && lg.type === undefined
  if (!needsScroll && !isLight) {
    return { value: legend, changed: false }
  }
  const next: Record<string, unknown> = { ...lg }
  if (needsScroll) {
    next.type = 'scroll'
    if (next.pageIconColor === undefined) next.pageIconColor = pal.axisName
    if (next.pageIconInactiveColor === undefined) next.pageIconInactiveColor = pal.axisLine
    if (next.pageTextStyle === undefined) next.pageTextStyle = { color: pal.legendText, fontSize: 10 }
  }
  if (isLight) {
    next.textStyle = {
      ...(typeof lg.textStyle === 'object' && lg.textStyle ? (lg.textStyle as Record<string, unknown>) : {}),
      color: pal.legendText,
    }
  }
  return { value: next, changed: true }
}

function adaptTitleNode(
  title: unknown,
  theme: UiTheme,
  pal: ChartThemePalette,
): { value: unknown; changed: boolean } {
  if (!title || typeof title !== 'object') return { value: title, changed: false }
  if (Array.isArray(title)) {
    let anyChanged = false
    const mapped = title.map((item) => {
      const res = adaptTitleNode(item, theme, pal)
      if (res.changed) anyChanged = true
      return res.value
    })
    return { value: anyChanged ? mapped : title, changed: anyChanged }
  }
  const t = title as Record<string, unknown>
  const ts =
    t.textStyle && typeof t.textStyle === 'object' && !Array.isArray(t.textStyle)
      ? (t.textStyle as Record<string, unknown>)
      : {}
  const sts =
    t.subtextStyle && typeof t.subtextStyle === 'object' && !Array.isArray(t.subtextStyle)
      ? (t.subtextStyle as Record<string, unknown>)
      : undefined

  const rawColor = typeof ts.color === 'string' ? ts.color.trim() : ''
  let nextTitleColor: string
  if (theme === 'light') {
    if (!rawColor || /^#(?:fff|ffffff|f8fafc|f1f5f9|ebf1f8|e2e8f0)$/i.test(rawColor)) {
      nextTitleColor = pal.titleText
    } else {
      const mapped = mapLightColor(rawColor, false)
      nextTitleColor = typeof mapped === 'string' ? mapped : pal.titleText
    }
  } else {
    if (!rawColor || /^#(?:000|000000|0f172a|1e293b|334155)$/i.test(rawColor)) {
      nextTitleColor = pal.titleText
    } else {
      nextTitleColor = rawColor
    }
  }

  const next: Record<string, unknown> = {
    ...t,
    textStyle: {
      ...ts,
      color: nextTitleColor,
    },
  }

  if (sts || t.subtext !== undefined) {
    const rawSubColor = typeof sts?.color === 'string' ? sts.color.trim() : ''
    let nextSubColor: string
    if (theme === 'light') {
      if (!rawSubColor || /^#(?:fff|ffffff|f8fafc|f1f5f9|ebf1f8|e2e8f0)$/i.test(rawSubColor)) {
        nextSubColor = pal.axisLabel
      } else {
        const mapped = mapLightColor(rawSubColor, false)
        nextSubColor = typeof mapped === 'string' ? mapped : pal.axisLabel
      }
    } else {
      if (!rawSubColor || /^#(?:000|000000|0f172a|1e293b|334155)$/i.test(rawSubColor)) {
        nextSubColor = pal.axisLabel
      } else {
        nextSubColor = rawSubColor
      }
    }
    next.subtextStyle = {
      ...(sts ?? {}),
      color: nextSubColor,
    }
  }

  return { value: next, changed: true }
}

function adaptItemStyle(itemStyle: unknown, preserveFillAlpha: boolean): unknown {
  if (!itemStyle || typeof itemStyle !== 'object' || Array.isArray(itemStyle)) return itemStyle
  const is = itemStyle as Record<string, unknown>
  return {
    ...is,
    ...(is.color !== undefined ? { color: mapLightColor(is.color, preserveFillAlpha) } : {}),
    ...(is.borderColor !== undefined ? { borderColor: mapLightColor(is.borderColor, false) } : {}),
  }
}

function adaptMarkNode(node: unknown, preserveItemAlpha = false): unknown {
  if (!node || typeof node !== 'object') return node
  if (Array.isArray(node)) return node.map((item) => adaptMarkNode(item, preserveItemAlpha))
  const obj = node as Record<string, unknown>
  const next: Record<string, unknown> = { ...obj }
  if (obj.label && typeof obj.label === 'object') {
    next.label = adaptLabelNode(obj.label)
  }
  if (obj.lineStyle && typeof obj.lineStyle === 'object') {
    const ls = obj.lineStyle as Record<string, unknown>
    next.lineStyle = { ...ls, color: mapLightColor(ls.color, false) }
  }
  if (obj.itemStyle && typeof obj.itemStyle === 'object') {
    next.itemStyle = adaptItemStyle(obj.itemStyle, preserveItemAlpha)
  }
  if (Array.isArray(obj.data)) {
    next.data = obj.data.map((item) => adaptMarkNode(item, preserveItemAlpha))
  }
  return next
}

function normalizeAxisNameLayout(axis: unknown): { value: unknown; hasCenteredName: boolean; hasAnyName: boolean } {
  if (!axis || typeof axis !== 'object') {
    return { value: axis, hasCenteredName: false, hasAnyName: false }
  }
  if (Array.isArray(axis)) {
    let anyCentered = false
    let anyName = false
    const mapped = axis.map((item) => {
      const r = normalizeAxisNameLayout(item)
      if (r.hasCenteredName) anyCentered = true
      if (r.hasAnyName) anyName = true
      return r.value
    })
    return { value: mapped, hasCenteredName: anyCentered, hasAnyName: anyName }
  }
  const obj = axis as Record<string, unknown>
  const hasName = typeof obj.name === 'string' && obj.name.trim().length > 0
  if (!hasName) {
    return { value: axis, hasCenteredName: false, hasAnyName: false }
  }
  if (obj.nameLocation === undefined || obj.nameLocation === 'end') {
    return {
      value: {
        ...obj,
        nameLocation: 'middle',
        nameGap: typeof obj.nameGap === 'number' ? Math.max(obj.nameGap, 20) : 20,
      },
      hasCenteredName: true,
      hasAnyName: true,
    }
  }
  return { value: axis, hasCenteredName: obj.nameLocation === 'middle', hasAnyName: true }
}

function hasNamedAxis(axis: unknown): boolean {
  if (!axis || typeof axis !== 'object') return false
  if (Array.isArray(axis)) return axis.some((a) => hasNamedAxis(a))
  const obj = axis as Record<string, unknown>
  return typeof obj.name === 'string' && obj.name.trim().length > 0
}

function hasTopLegend(legend: unknown): boolean {
  if (!legend || typeof legend !== 'object') return false
  const leg = Array.isArray(legend) ? legend[0] : legend
  if (!leg || typeof leg !== 'object') return false
  const obj = leg as Record<string, unknown>
  if (obj.show === false) return false
  if (obj.bottom !== undefined && obj.top === undefined) return false
  return true
}

function normalizeGridSpacing(
  rawGrid: unknown,
  opts: { centeredXName: boolean; hasYName: boolean; hasTopLegend: boolean; hasDataZoomSlider: boolean },
): unknown {
  if (!rawGrid || typeof rawGrid !== 'object' || Array.isArray(rawGrid)) return rawGrid
  const g = rawGrid as Record<string, unknown>
  let changed = false
  const next: Record<string, unknown> = { ...g }

  if (opts.centeredXName && typeof g.bottom === 'number') {
    const minBottom = opts.hasDataZoomSlider ? Math.max(g.bottom, 42) : Math.max(g.bottom, 34)
    if (minBottom !== g.bottom) {
      next.bottom = minBottom
      changed = true
    }
  }
  if (opts.hasYName && opts.hasTopLegend && typeof g.top === 'number' && g.top < 36) {
    next.top = 36
    changed = true
  } else if (opts.hasYName && typeof g.top === 'number' && g.top < 26) {
    next.top = 26
    changed = true
  }
  return changed ? next : rawGrid
}

/**
 * Non-mutating theme normalizer for ECharts options so ALL charts across the
 * workbench achieve crisp Cleanroom Light readability and non-overlapping axis/legend
 * geometry without hardcoding theme branches into every chart definition.
 */
export function adaptEChartsOptionForTheme(option: EChartsOption, theme: UiTheme): EChartsOption {
  if (!option || Object.keys(option).length === 0) {
    return option
  }
  const pal = getChartTheme(theme)
  const raw = option as Record<string, unknown>
  const isMultiSeries = Array.isArray(raw.series) && raw.series.length > 1
  const xNorm = raw.xAxis ? normalizeAxisNameLayout(raw.xAxis) : { value: raw.xAxis, hasCenteredName: false, hasAnyName: false }
  const yHasName = hasNamedAxis(raw.yAxis)
  const topLegend = hasTopLegend(raw.legend)
  const hasDataZoomSlider =
    Array.isArray(raw.dataZoom) &&
    raw.dataZoom.some((dz) => dz && typeof dz === 'object' && (dz as Record<string, unknown>).type === 'slider')
  const normalizedGrid = raw.grid
    ? normalizeGridSpacing(raw.grid, {
        centeredXName: xNorm.hasCenteredName,
        hasYName: yHasName,
        hasTopLegend: topLegend,
        hasDataZoomSlider,
      })
    : raw.grid

  if (theme !== 'light') {
    const titleRes = raw.title ? adaptTitleNode(raw.title, theme, pal) : { value: raw.title, changed: false }
    const legendRes = raw.legend
      ? adaptLegendNode(raw.legend, pal, isMultiSeries, false)
      : { value: raw.legend, changed: false }
    const layoutChanged = xNorm.value !== raw.xAxis || normalizedGrid !== raw.grid
    if (!titleRes.changed && !legendRes.changed && !layoutChanged) {
      return option
    }
    return {
      ...raw,
      ...(titleRes.changed ? { title: titleRes.value } : {}),
      ...(legendRes.changed ? { legend: legendRes.value } : {}),
      ...(xNorm.value !== raw.xAxis ? { xAxis: xNorm.value } : {}),
      ...(normalizedGrid !== raw.grid ? { grid: normalizedGrid } : {}),
    } as EChartsOption
  }

  const out: Record<string, unknown> = {
    ...raw,
    ...(normalizedGrid !== raw.grid ? { grid: normalizedGrid } : {}),
  }

  if (raw.title) {
    const titleRes = adaptTitleNode(raw.title, theme, pal)
    if (titleRes.changed) out.title = titleRes.value
  }

  if (raw.tooltip && typeof raw.tooltip === 'object' && !Array.isArray(raw.tooltip)) {
    const tt = raw.tooltip as Record<string, unknown>
    const ap =
      tt.axisPointer && typeof tt.axisPointer === 'object' && !Array.isArray(tt.axisPointer)
        ? (tt.axisPointer as Record<string, unknown>)
        : null
    out.tooltip = {
      ...tt,
      backgroundColor: pal.tooltipBg,
      borderColor: pal.tooltipBorder,
      textStyle: {
        ...(typeof tt.textStyle === 'object' && tt.textStyle ? (tt.textStyle as Record<string, unknown>) : {}),
        color: pal.tooltipText,
      },
      ...(ap
        ? {
            axisPointer: {
              ...ap,
              lineStyle: {
                ...(typeof ap.lineStyle === 'object' && ap.lineStyle
                  ? (ap.lineStyle as Record<string, unknown>)
                  : {}),
                color: 'rgba(15, 23, 42, 0.45)',
              },
              crossStyle: {
                ...(typeof ap.crossStyle === 'object' && ap.crossStyle
                  ? (ap.crossStyle as Record<string, unknown>)
                  : {}),
                color: 'rgba(15, 23, 42, 0.25)',
              },
              label: {
                ...(typeof ap.label === 'object' && ap.label ? (ap.label as Record<string, unknown>) : {}),
                backgroundColor: '#f8fafd',
                borderColor: '#b2c2d6',
                color: '#0f172a',
              },
            },
          }
        : {}),
    }
  }

  if (raw.legend) {
    const legendRes = adaptLegendNode(raw.legend, pal, isMultiSeries, true)
    if (legendRes.changed) out.legend = legendRes.value
  }

  if (raw.xAxis) out.xAxis = adaptAxis(xNorm.value, pal)
  if (raw.yAxis) out.yAxis = adaptAxis(raw.yAxis, pal)

  if (Array.isArray(raw.dataZoom)) {
    out.dataZoom = raw.dataZoom.map((dz) => {
      if (!dz || typeof dz !== 'object') return dz
      const d = dz as Record<string, unknown>
      if (d.type === 'slider') {
        return {
          ...d,
          backgroundColor: pal.dataZoomBg,
          borderColor: pal.dataZoomBorder,
          fillerColor: pal.dataZoomFill,
          textStyle: { color: pal.dataZoomText, fontSize: 10 },
        }
      }
      return d
    })
  }

  if (Array.isArray(raw.series)) {
    out.series = raw.series.map((s) => {
      if (!s || typeof s !== 'object') return s
      const sr = s as Record<string, unknown>
      const next: Record<string, unknown> = { ...sr }

      let mappedLineColor: string | undefined
      if (typeof sr.color === 'string') {
        next.color = mapLightColor(sr.color, false)
      }
      if (sr.lineStyle && typeof sr.lineStyle === 'object' && !Array.isArray(sr.lineStyle)) {
        const ls = sr.lineStyle as Record<string, unknown>
        const nextCol = ls.color !== undefined ? mapLightColor(ls.color, false) : ls.color
        if (typeof nextCol === 'string') mappedLineColor = nextCol
        next.lineStyle = { ...ls, ...(ls.color !== undefined ? { color: nextCol } : {}) }
      }
      if (sr.itemStyle && typeof sr.itemStyle === 'object' && !Array.isArray(sr.itemStyle)) {
        next.itemStyle = adaptItemStyle(sr.itemStyle, true)
      } else if (sr.type === 'line' && mappedLineColor) {
        // Keep ECharts legend swatch synced with the light-adapted line color
        next.itemStyle = { color: mappedLineColor }
      }
      if (Array.isArray(sr.data)) {
        let dataChanged = false
        const adaptedData = sr.data.map((datum) => {
          if (!datum || typeof datum !== 'object' || Array.isArray(datum)) return datum
          const d = datum as Record<string, unknown>
          const hasItemStyle =
            d.itemStyle && typeof d.itemStyle === 'object' && !Array.isArray(d.itemStyle)
          const hasLabel = d.label && typeof d.label === 'object' && !Array.isArray(d.label)
          if (!hasItemStyle && !hasLabel) return datum
          dataChanged = true
          return {
            ...d,
            ...(hasItemStyle ? { itemStyle: adaptItemStyle(d.itemStyle, true) } : {}),
            ...(hasLabel ? { label: adaptLabelNode(d.label) } : {}),
          }
        })
        if (dataChanged) next.data = adaptedData
      }
      if (sr.areaStyle && typeof sr.areaStyle === 'object' && !Array.isArray(sr.areaStyle)) {
        const as = sr.areaStyle as Record<string, unknown>
        next.areaStyle = {
          ...as,
          ...(as.color !== undefined ? { color: mapLightColor(as.color, true) } : {}),
        }
      }
      if (sr.label && typeof sr.label === 'object') {
        next.label = adaptLabelNode(sr.label)
      }
      if (sr.endLabel && typeof sr.endLabel === 'object') {
        next.endLabel = adaptLabelNode(sr.endLabel)
      }
      if (sr.markLine) next.markLine = adaptMarkNode(sr.markLine, false)
      if (sr.markArea) next.markArea = adaptMarkNode(sr.markArea, true)
      if (sr.markPoint) next.markPoint = adaptMarkNode(sr.markPoint, false)
      return next
    })
  }

  return out as EChartsOption
}
