import type { EChartsOption } from 'echarts'
import type {
  MonteCarloData,
  PowerHandlingData,
  ThermalDriftData,
  TimeDomainData,
} from '../../types/filter'

export function buildMonteCarloOption(monteCarlo: MonteCarloData | null): EChartsOption {
  if (!monteCarlo) return {}
  const zip = (y: number[]) => monteCarlo.freq_mhz.map((f, i) => [f, y[i]])
  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11 },
    },
    legend: { top: 4, textStyle: { color: '#94a3b8', fontSize: 11 } },
    grid: { left: 48, right: 20, top: 36, bottom: 32 },
    xAxis: {
      type: 'value',
      scale: true,
      min: 'dataMin',
      max: 'dataMax',
      name: 'MHz',
      nameTextStyle: { color: '#64748b', fontSize: 10 },
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      name: 'dB',
      min: -60,
      max: 2,
      nameTextStyle: { color: '#64748b', fontSize: 10 },
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series: [
      {
        name: 'S11 Worst',
        type: 'line',
        showSymbol: false,
        data: zip(monteCarlo.s11_worst_db),
        lineStyle: { color: '#f43f5e', width: 1.5, type: 'dashed' },
      },
      {
        name: 'S11 P95',
        type: 'line',
        showSymbol: false,
        data: zip(monteCarlo.s11_p95_db),
        lineStyle: { color: '#38bdf8', width: 1.8 },
      },
      {
        name: 'S11 P50',
        type: 'line',
        showSymbol: false,
        data: zip(monteCarlo.s11_p50_db),
        lineStyle: { color: '#22d3ee', width: 1.2, opacity: 0.7 },
      },
      {
        name: 'S21 P05',
        type: 'line',
        showSymbol: false,
        data: zip(monteCarlo.s21_p05_db),
        lineStyle: { color: '#fb923c', width: 1.8 },
      },
      {
        name: 'S21 P50',
        type: 'line',
        showSymbol: false,
        data: zip(monteCarlo.s21_p50_db),
        lineStyle: { color: '#34d399', width: 1.4 },
      },
    ],
  }
}

export function buildPowerHandlingOption(powerHandling: PowerHandlingData | null): EChartsOption {
  if (!powerHandling) return {}
  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11 },
    },
    legend: { top: 4, textStyle: { color: '#94a3b8', fontSize: 11 } },
    grid: { left: 52, right: 52, top: 36, bottom: 32 },
    xAxis: {
      type: 'category',
      data: powerHandling.resonator_labels,
      axisLabel: { color: '#cbd5e1', fontSize: 11 },
    },
    yAxis: [
      {
        type: 'value',
        name: 'Peak |V| norm',
        nameTextStyle: { color: '#38bdf8', fontSize: 10 },
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      {
        type: 'value',
        name: 'Energy (nJ/W)',
        nameTextStyle: { color: '#fbbf24', fontSize: 10 },
        axisLabel: { color: '#94a3b8', fontSize: 10 },
        splitLine: { show: false },
      },
    ],
    series: [
      {
        name: 'Peak Voltage (Norm)',
        type: 'bar',
        yAxisIndex: 0,
        data: powerHandling.peak_voltage_norm.map((v) => (Number.isFinite(v) ? Number(v.toFixed(3)) : 0)),
        itemStyle: { color: '#22d3ee', borderRadius: [4, 4, 0, 0] },
      },
      {
        name: 'Peak Stored Energy (nJ/W)',
        type: 'line',
        yAxisIndex: 1,
        data: powerHandling.peak_energy_nj_per_w.map((v) => (Number.isFinite(v) ? Number(v.toFixed(3)) : 0)),
        lineStyle: { color: '#fbbf24', width: 2 },
        itemStyle: { color: '#fbbf24' },
      },
    ],
  }
}

export function buildThermalDriftOption(thermalDrift: ThermalDriftData | null): EChartsOption {
  if (!thermalDrift) return {}
  const zip = (f: number[], y: number[]) => {
    const n = Math.min(f.length, y.length)
    const pts: [number, number][] = []
    for (let i = 0; i < n; i += 1) {
      if (Number.isFinite(f[i]) && Number.isFinite(y[i])) pts.push([f[i], y[i]])
    }
    return pts
  }
  return {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11 },
    },
    legend: { top: 4, textStyle: { color: '#94a3b8', fontSize: 11 } },
    grid: { left: 48, right: 20, top: 36, bottom: 32 },
    xAxis: {
      type: 'value',
      scale: true,
      min: 'dataMin',
      max: 'dataMax',
      name: 'MHz',
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      name: 'dB',
      min: -60,
      max: 2,
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series: [
      {
        name: 'Nominal S11',
        type: 'line',
        showSymbol: false,
        data: zip(thermalDrift.nominal.freq_mhz, thermalDrift.nominal.s11_db),
        lineStyle: { color: '#22d3ee', width: 1.5, type: 'dashed' },
      },
      {
        name: 'Shifted S11',
        type: 'line',
        showSymbol: false,
        data: zip(thermalDrift.shifted.freq_mhz, thermalDrift.shifted.s11_db),
        lineStyle: { color: '#f43f5e', width: 2 },
      },
      {
        name: 'Nominal S21',
        type: 'line',
        showSymbol: false,
        data: zip(thermalDrift.nominal.freq_mhz, thermalDrift.nominal.s21_db),
        lineStyle: { color: '#34d399', width: 1.5, type: 'dashed' },
      },
      {
        name: 'Shifted S21',
        type: 'line',
        showSymbol: false,
        data: zip(thermalDrift.shifted.freq_mhz, thermalDrift.shifted.s21_db),
        lineStyle: { color: '#fb923c', width: 2 },
      },
    ],
  }
}

export function buildTdrOption(timeDomain: TimeDomainData | null): EChartsOption {
  if (!timeDomain) return {}
  const zip = (y: number[]) => {
    const n = Math.min(timeDomain.time_ns.length, y.length)
    const pts: [number, number][] = []
    for (let i = 0; i < n; i += 1) {
      if (Number.isFinite(timeDomain.time_ns[i]) && Number.isFinite(y[i])) {
        pts.push([Number(timeDomain.time_ns[i].toFixed(2)), Number(y[i].toFixed(2))])
      }
    }
    return pts
  }
  return {
    animation: false,
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11, fontFamily: 'monospace' },
    },
    legend: { top: 4, textStyle: { color: '#94a3b8', fontSize: 11 } },
    grid: { left: 52, right: 20, top: 36, bottom: 34 },
    xAxis: {
      type: 'value',
      name: 'Time (ns)',
      nameTextStyle: { color: '#64748b', fontSize: 10 },
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    yAxis: {
      type: 'value',
      name: 'dB',
      min: -90,
      max: 5,
      nameTextStyle: { color: '#64748b', fontSize: 10 },
      axisLabel: { color: '#94a3b8', fontSize: 10 },
      splitLine: { lineStyle: { color: '#1e293b' } },
    },
    series: [
      {
        name: '|h21(t)| 传输冲激 (dB)',
        type: 'line',
        showSymbol: false,
        data: zip(timeDomain.h21_db),
        lineStyle: { color: '#fb923c', width: 2 },
      },
      {
        name: '|h11(t)| 反射 TDR (dB)',
        type: 'line',
        showSymbol: false,
        data: zip(timeDomain.h11_db),
        lineStyle: { color: '#22d3ee', width: 1.8 },
      },
    ],
  }
}
