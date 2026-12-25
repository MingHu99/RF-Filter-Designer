import { describe, expect, it } from 'vitest'
import type { EChartsOption } from 'echarts'
import { adaptEChartsOptionForTheme, adaptTraceSwatchColor } from '../lib/chartTheme'

describe('chartTheme light-mode normalization', () => {
  it('passes through unchanged in dark theme', () => {
    const opt: EChartsOption = {
      series: [{ name: 'S11', type: 'line', lineStyle: { color: '#22d3ee', width: 2 }, data: [] }],
    }
    expect(adaptEChartsOptionForTheme(opt, 'dark')).toBe(opt)
    expect(adaptTraceSwatchColor('#38bdf8', 'dark')).toBe('#38bdf8')
  })

  it('remaps dark neon series lineStyle, itemStyle, and syncs line legend color in light mode', () => {
    const opt: EChartsOption = {
      series: [
        { name: 'S11', type: 'line', lineStyle: { color: '#22d3ee', width: 2 }, data: [] },
        { name: 'S21', type: 'line', lineStyle: { color: '#fb923c', width: 2 }, data: [] },
        { name: 'S31', type: 'line', lineStyle: { color: '#34d399', width: 2 }, data: [] },
        { name: 'S32', type: 'line', lineStyle: { color: '#a78bfa', width: 1.5 }, data: [] },
        { name: 'Bar', type: 'bar', itemStyle: { color: '#22d3ee' }, data: [1] },
      ],
    }
    const adapted = adaptEChartsOptionForTheme(opt, 'light')
    const series = adapted.series as Array<Record<string, any>>

    expect(series[0].lineStyle.color).toBe('#0369a1')
    expect(series[0].itemStyle.color).toBe('#0369a1')
    expect(series[1].lineStyle.color).toBe('#c2410c')
    expect(series[1].itemStyle.color).toBe('#c2410c')
    expect(series[2].lineStyle.color).toBe('#047857')
    expect(series[3].lineStyle.color).toBe('#6d28d9')
    expect(series[4].itemStyle.color).toBe('#0369a1')

    expect(adaptTraceSwatchColor('#38bdf8', 'light')).toBe('#0284c7')
    expect(adaptTraceSwatchColor('#fbbf24', 'light')).toBe('#b45309')
  })

  it('preserves translucency on markArea/areaStyle fills and preserves solid badge pill labels', () => {
    const opt: EChartsOption = {
      series: [
        {
          name: 'S21',
          type: 'line',
          lineStyle: { color: '#fbbf24', width: 2 },
          areaStyle: { color: 'rgba(56, 189, 248, 0.12)' },
          markArea: {
            data: [
              [
                {
                  xAxis: 2350,
                  yAxis: -80,
                  itemStyle: { color: 'rgba(52, 211, 153, 0.04)' },
                  label: { color: 'rgba(52, 211, 153, 0.55)' },
                },
                { xAxis: 2450, yAxis: 2 },
              ],
            ],
          },
          markLine: {
            data: [
              {
                xAxis: 2400,
                lineStyle: { color: '#38bdf8' },
                label: { color: '#0f172a', backgroundColor: '#38bdf8' },
              },
            ],
          },
          markPoint: {
            data: [
              {
                name: 'M1',
                coord: [2400, -20],
                itemStyle: { color: '#38bdf8', borderColor: '#0f172a' },
              },
            ],
          },
        } as any,
      ],
    }

    const adapted = adaptEChartsOptionForTheme(opt, 'light')
    const s0 = (adapted.series as Array<Record<string, any>>)[0]

    // Area fill MUST stay translucent rgba, never solid opaque hex
    expect(s0.areaStyle.color).toBe('rgba(2, 132, 199, 0.12)')
    expect(s0.markArea.data[0][0].itemStyle.color).toBe('rgba(4, 120, 87, 0.07)')
    // MarkArea label text remains crisp opaque green
    expect(s0.markArea.data[0][0].label.color).toBe('#065f46')
    // P1-13: Solid pill badge syncs background to light-mode deep blue (#0284c7) with WCAG-contrast white ink
    expect(s0.markLine.data[0].label.backgroundColor).toBe('#0284c7')
    expect(s0.markLine.data[0].label.color).toBe('#ffffff')
    expect(s0.markLine.data[0].lineStyle.color).toBe('#0284c7')
    // MarkPoint border flips from dark slate to crisp white on light canvas
    expect(s0.markPoint.data[0].itemStyle.color).toBe('#0284c7')
    expect(s0.markPoint.data[0].itemStyle.borderColor).toBe('#ffffff')
  })
})
