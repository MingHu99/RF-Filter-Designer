import { useMemo } from 'react'
import type { EChartsOption } from 'echarts'
import { EChartBox } from '../EChartBox'

export interface BatchEnvelopeData {
  s11_best_db: number[]
  s11_median_db: number[]
  s11_worst_db: number[]
  s21_best_db: number[]
  s21_median_db: number[]
  s21_worst_db: number[]
}

interface BatchS2pEnvelopeChartProps {
  freqMhz: number[]
  envelope: BatchEnvelopeData
  targetRlDb: number
}

export function BatchS2pEnvelopeChart({
  freqMhz,
  envelope,
  targetRlDb,
}: BatchS2pEnvelopeChartProps) {
  const option = useMemo<EChartsOption>(() => {
    const n = Math.min(
      freqMhz.length,
      envelope.s11_best_db.length,
      envelope.s11_median_db.length,
      envelope.s11_worst_db.length,
      envelope.s21_best_db.length,
      envelope.s21_median_db.length,
      envelope.s21_worst_db.length,
    )
    if (n < 2) return {}

    const freqs = freqMhz.slice(0, n).map((f) => Number(f.toFixed(3)))
    const s21Lo = envelope.s21_worst_db.slice(0, n)
    const s21Hi = envelope.s21_best_db.slice(0, n)
    const s21Med = envelope.s21_median_db.slice(0, n)

    const s11Lo = envelope.s11_best_db.slice(0, n)
    const s11Hi = envelope.s11_worst_db.slice(0, n)
    const s11Med = envelope.s11_median_db.slice(0, n)

    // Value xAxis with stackStrategy: 'all' ensures positive band heights stack cleanly upward
    // from negative dB baselines (overriding ECharts' default 'samesign' behavior!).
    const s21BasePts = freqs.map((f, i) => [f, Number(s21Lo[i].toFixed(2))])
    const s21BandPts = freqs.map((f, i) => [f, Number(Math.max(0, s21Hi[i] - s21Lo[i]).toFixed(2))])
    const s21MedPts = freqs.map((f, i) => [f, Number(s21Med[i].toFixed(2))])

    const s11BasePts = freqs.map((f, i) => [f, Number(s11Lo[i].toFixed(2))])
    const s11BandPts = freqs.map((f, i) => [f, Number(Math.max(0, s11Hi[i] - s11Lo[i]).toFixed(2))])
    const s11MedPts = freqs.map((f, i) => [f, Number(s11Med[i].toFixed(2))])

    const rlTarget = -Math.abs(targetRlDb)
    const rlPts = [
      [freqs[0], rlTarget],
      [freqs[n - 1], rlTarget],
    ]

    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5 },
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : []
          if (!items.length) return ''
          const primary =
            items.find((it) => (it as { seriesName?: string }).seriesName !== '目标回损线') ?? items[0]
          const pRec = primary as { dataIndex?: number; seriesName?: string; value?: unknown }
          let idx = -1
          if (pRec.seriesName !== '目标回损线' && typeof pRec.dataIndex === 'number') {
            idx = pRec.dataIndex
          } else {
            const xVal = Array.isArray(pRec.value) ? Number(pRec.value[0]) : Number.NaN
            if (Number.isFinite(xVal)) {
              let bestDist = Infinity
              for (let k = 0; k < n; k++) {
                const d = Math.abs(freqs[k] - xVal)
                if (d < bestDist) {
                  bestDist = d
                  idx = k
                }
              }
            }
          }
          if (idx < 0 || idx >= n) return ''
          return [
            `<b>${freqs[idx]} MHz</b>`,
            `S21 中位: ${s21Med[idx].toFixed(2)} dB (包络 ${s21Lo[idx].toFixed(2)} ~ ${s21Hi[idx].toFixed(2)} dB)`,
            `S11 中位: ${s11Med[idx].toFixed(2)} dB (包络 ${s11Lo[idx].toFixed(2)} ~ ${s11Hi[idx].toFixed(2)} dB)`,
          ].join('<br/>')
        },
      },
      legend: {
        top: 2,
        textStyle: { color: '#94a3b8', fontSize: 10 },
        data: ['S21 中位数', 'S21 包络带', 'S11 中位数', 'S11 包络带', '目标回损线'],
      },
      grid: { left: 44, right: 14, top: 28, bottom: 26 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        nameTextStyle: { color: '#94a3b8', fontSize: 9.5 },
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        axisLine: { lineStyle: { color: '#334155' } },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -60,
        max: 2,
        nameTextStyle: { color: '#94a3b8', fontSize: 9.5 },
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        {
          name: '_s21_base',
          type: 'line',
          stack: 's21_env',
          stackStrategy: 'all',
          symbol: 'none',
          lineStyle: { opacity: 0 },
          silent: true,
          data: s21BasePts,
        },
        {
          name: 'S21 包络带',
          type: 'line',
          stack: 's21_env',
          stackStrategy: 'all',
          symbol: 'none',
          lineStyle: { opacity: 0 },
          areaStyle: { color: 'rgba(56, 189, 248, 0.24)' },
          silent: true,
          data: s21BandPts,
        },
        {
          name: 'S21 中位数',
          type: 'line',
          symbol: 'none',
          lineStyle: { color: '#38bdf8', width: 2 },
          data: s21MedPts,
        },
        {
          name: '_s11_base',
          type: 'line',
          stack: 's11_env',
          stackStrategy: 'all',
          symbol: 'none',
          lineStyle: { opacity: 0 },
          silent: true,
          data: s11BasePts,
        },
        {
          name: 'S11 包络带',
          type: 'line',
          stack: 's11_env',
          stackStrategy: 'all',
          symbol: 'none',
          lineStyle: { opacity: 0 },
          areaStyle: { color: 'rgba(251, 146, 60, 0.24)' },
          silent: true,
          data: s11BandPts,
        },
        {
          name: 'S11 中位数',
          type: 'line',
          symbol: 'none',
          lineStyle: { color: '#fb923c', width: 1.8 },
          data: s11MedPts,
        },
        {
          name: '目标回损线',
          type: 'line',
          symbol: 'none',
          lineStyle: { color: '#ef4444', width: 1.2, type: 'dashed' },
          data: rlPts,
        },
      ],
    }
  }, [freqMhz, envelope, targetRlDb])

  if (freqMhz.length < 2) return null

  return (
    <div
      className="h-[210px] w-full rounded p-1"
      style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
    >
      <EChartBox option={option} className="w-full h-full" />
    </div>
  )
}
