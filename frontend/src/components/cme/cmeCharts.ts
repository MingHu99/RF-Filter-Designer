import type { EChartsOption } from 'echarts'
import type { CmeResponseData } from '../../types/filter'

export function buildCmeOverlayOption(
  result: CmeResponseData | null,
  theme: 'dark' | 'light',
): EChartsOption {
  if (!result) return {}
  const isLight = theme === 'light'
  const axisCol = isLight ? '#334155' : '#94a3b8'
  const gridCol = isLight ? '#cbd5e1' : '#1e293b'
  const zip = (y: number[]) => {
    const n = Math.min(result.freq_mhz.length, y.length)
    const pts: [number, number][] = []
    for (let i = 0; i < n; i += 1) {
      if (Number.isFinite(result.freq_mhz[i]) && Number.isFinite(y[i])) {
        pts.push([result.freq_mhz[i], Number(y[i].toFixed(3))])
      }
    }
    return pts
  }
  return {
    animation: false,
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' },
      backgroundColor: isLight ? '#ffffff' : '#0f172a',
      borderColor: isLight ? '#b2c2d6' : '#334155',
      textStyle: { color: isLight ? '#0f172a' : '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
    },
    legend: {
      top: 4,
      type: 'scroll',
      pageIconSize: 10,
      pageTextStyle: { color: axisCol, fontSize: 9.5 },
      textStyle: { color: axisCol, fontSize: 10 },
    },
    grid: { left: 48, right: 16, top: 38, bottom: 32 },
    xAxis: {
      type: 'value',
      scale: true,
      name: 'MHz',
      nameTextStyle: { color: axisCol, fontSize: 10 },
      axisLabel: { color: axisCol, fontSize: 10 },
      splitLine: { lineStyle: { color: gridCol } },
    },
    yAxis: {
      type: 'value',
      name: 'dB',
      nameGap: 8,
      nameTextStyle: { color: axisCol, fontSize: 10 },
      min: -80,
      max: 2,
      axisLabel: { color: axisCol, fontSize: 10 },
      splitLine: { lineStyle: { color: gridCol } },
    },
    series: [
      {
        name: '实测 S11',
        type: 'line',
        showSymbol: false,
        data: zip(result.measured_s11_db),
        lineStyle: { color: isLight ? '#0369a1' : '#22d3ee', width: 2 },
      },
      {
        name: '重构 S11',
        type: 'line',
        showSymbol: false,
        data: zip(result.reconstructed_s11_db),
        lineStyle: { color: isLight ? '#be123c' : '#f43f5e', width: 1.6, type: 'dashed' },
      },
      {
        name: '实测 S21',
        type: 'line',
        showSymbol: false,
        data: zip(result.measured_s21_db),
        lineStyle: { color: isLight ? '#c2410c' : '#fb923c', width: 2 },
      },
      {
        name: '重构 S21',
        type: 'line',
        showSymbol: false,
        data: zip(result.reconstructed_s21_db),
        lineStyle: { color: isLight ? '#047857' : '#34d399', width: 1.6, type: 'dashed' },
      },
    ],
  }
}

export function buildCmeDetuningBarOption(
  result: CmeResponseData | null,
  theme: 'dark' | 'light',
): EChartsOption {
  if (!result) return {}
  const isLight = theme === 'light'
  const titleCol = isLight ? '#1e293b' : '#cbd5e1'
  const axisCol = isLight ? '#334155' : '#94a3b8'
  const gridCol = isLight ? '#cbd5e1' : '#1e293b'
  const labels = result.resonator_detunings.map((d) => d.label)
  const vals = result.resonator_detunings.map((d) => {
    const df = Number.isFinite(d.delta_freq_mhz) ? d.delta_freq_mhz : 0
    return {
      value: Number(df.toFixed(3)),
      itemStyle: {
        color:
          Math.abs(df) <= 0.5
            ? '#10b981'
            : df > 0
              ? '#f43f5e'
              : '#f59e0b',
      },
    }
  })
  return {
    animation: false,
    backgroundColor: 'transparent',
    title: {
      text: '各腔频率失谐 Δf (MHz)',
      right: 10,
      top: 2,
      textStyle: { color: titleCol, fontSize: 11, fontWeight: 500 },
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      backgroundColor: isLight ? '#ffffff' : '#0f172a',
      borderColor: isLight ? '#b2c2d6' : '#334155',
      textStyle: { color: isLight ? '#0f172a' : '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
    },
    grid: { left: 48, right: 12, top: 40, bottom: 26 },
    xAxis: {
      type: 'category',
      data: labels,
      axisLabel: { color: axisCol, fontSize: 10 },
    },
    yAxis: {
      type: 'value',
      name: 'MHz',
      nameGap: 8,
      nameTextStyle: { color: axisCol, fontSize: 10 },
      axisLabel: { color: axisCol, fontSize: 10 },
      splitLine: { lineStyle: { color: gridCol } },
    },
    series: [{ type: 'bar', data: vals, barMaxWidth: 26 }],
  }
}

export function buildCmeCouplingBarOption(
  result: CmeResponseData | null,
  theme: 'dark' | 'light',
): EChartsOption {
  if (!result || result.coupling_errors.length === 0) return {}
  const isLight = theme === 'light'
  const titleCol = isLight ? '#1e293b' : '#cbd5e1'
  const axisCol = isLight ? '#334155' : '#94a3b8'
  const gridCol = isLight ? '#cbd5e1' : '#1e293b'
  const labels = result.coupling_errors.map((c) => c.label.replace(/^M/, ''))
  const vals = result.coupling_errors.map((c) => {
    const rawPct = c.error_pct ?? 0
    const pct = Number.isFinite(rawPct) ? rawPct : 0
    return {
      value: Number(pct.toFixed(2)),
      itemStyle: {
        color: Math.abs(pct) <= 2.0 ? '#10b981' : '#f43f5e',
      },
    }
  })
  return {
    animation: false,
    backgroundColor: 'transparent',
    title: {
      text: '耦合系数误差 ΔM (%)',
      right: 10,
      top: 2,
      textStyle: { color: titleCol, fontSize: 11, fontWeight: 500 },
    },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      backgroundColor: isLight ? '#ffffff' : '#0f172a',
      borderColor: isLight ? '#b2c2d6' : '#334155',
      textStyle: { color: isLight ? '#0f172a' : '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
    },
    grid: { left: 44, right: 12, top: 40, bottom: 38 },
    xAxis: {
      type: 'category',
      data: labels,
      axisLabel: { color: axisCol, fontSize: 9, rotate: 28 },
    },
    yAxis: {
      type: 'value',
      name: '%',
      nameGap: 8,
      nameTextStyle: { color: axisCol, fontSize: 10 },
      axisLabel: { color: axisCol, fontSize: 10 },
      splitLine: { lineStyle: { color: gridCol } },
    },
    series: [{ type: 'bar', data: vals, barMaxWidth: 22 }],
  }
}
