import { memo, useEffect, useMemo, useRef } from 'react'
import * as echarts from 'echarts/core'
import type { ECharts } from 'echarts/core'
import { BarChart, LineChart, ScatterChart } from 'echarts/charts'
import {
  AxisPointerComponent,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  MarkPointComponent,
  TitleComponent,
  TooltipComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { EChartsOption } from 'echarts'
import { adaptEChartsOptionForTheme } from '../lib/chartTheme'
import { useFilterStore } from '../store/useFilterStore'

echarts.use([
  LineChart,
  BarChart,
  ScatterChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  TitleComponent,
  DataZoomComponent,
  MarkLineComponent,
  MarkAreaComponent,
  MarkPointComponent,
  AxisPointerComponent,
  CanvasRenderer,
])

interface EChartBoxProps {
  option: EChartsOption
  className?: string
  notMerge?: boolean
  onPlotClick?: (xValue: number, yValue: number) => void
}

function computeAxisSchemaSig(opt: EChartsOption): string {
  const rec = opt as Record<string, unknown>
  const normAxes = (raw: unknown): string => {
    if (!raw) return 'none'
    const arr = Array.isArray(raw) ? raw : [raw]
    return arr
      .map((ax) => {
        if (!ax || typeof ax !== 'object') return '?'
        const a = ax as Record<string, unknown>
        const t = typeof a.type === 'string' ? a.type : 'value'
        const n = typeof a.name === 'string' ? a.name : ''
        const hasFixedMin = typeof a.min === 'number' ? '1' : '0'
        const hasFixedMax = typeof a.max === 'number' ? '1' : '0'
        return `${t}:${n}:${hasFixedMin}:${hasFixedMax}`
      })
      .join('|')
  }
  const hasDz = Array.isArray(rec.dataZoom) ? String(rec.dataZoom.length) : rec.dataZoom ? '1' : '0'
  return `x[${normAxes(rec.xAxis)}]::y[${normAxes(rec.yAxis)}]::dz[${hasDz}]`
}

export const EChartBox = memo(function EChartBox({
  option,
  className = 'w-full h-full',
  notMerge = false,
  onPlotClick,
}: EChartBoxProps) {
  const theme = useFilterStore((s) => s.theme)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const chartRef = useRef<ECharts | null>(null)
  const zoomRangeRef = useRef<{ start: number; end: number } | null>(null)
  const prevSchemaSigRef = useRef<string | null>(null)
  const onPlotClickRef = useRef(onPlotClick)
  onPlotClickRef.current = onPlotClick

  const themedOption = useMemo(() => {
    const adapted = adaptEChartsOptionForTheme(option, theme)
    if (
      adapted &&
      typeof adapted === 'object' &&
      adapted.tooltip &&
      typeof adapted.tooltip === 'object' &&
      !Array.isArray(adapted.tooltip) &&
      (adapted.tooltip as { confine?: boolean }).confine === undefined
    ) {
      return {
        ...adapted,
        tooltip: {
          ...adapted.tooltip,
          confine: true,
        },
      }
    }
    return adapted
  }, [option, theme])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const chart = echarts.init(el, undefined, { renderer: 'canvas' })
    chartRef.current = chart

    const handleZrClick = (evt: { offsetX: number; offsetY: number }) => {
      const cb = onPlotClickRef.current
      if (!cb) return
      const pt = [evt.offsetX, evt.offsetY]
      if (!chart.containPixel('grid', pt)) return
      const dataCoord = chart.convertFromPixel({ xAxisIndex: 0, yAxisIndex: 0 }, pt)
      if (
        Array.isArray(dataCoord) &&
        dataCoord.length >= 2 &&
        Number.isFinite(dataCoord[0]) &&
        Number.isFinite(dataCoord[1])
      ) {
        cb(Number(dataCoord[0]), Number(dataCoord[1]))
      }
    }
    chart.getZr().on('click', handleZrClick)

    const handleDataZoom = (evt: unknown) => {
      if (!evt || typeof evt !== 'object') return
      const payload = evt as {
        start?: number
        end?: number
        batch?: Array<{ start?: number; end?: number }>
      }
      const item =
        Array.isArray(payload.batch) && payload.batch.length > 0 ? payload.batch[0] : payload
      if (
        item &&
        typeof item.start === 'number' &&
        typeof item.end === 'number' &&
        Number.isFinite(item.start) &&
        Number.isFinite(item.end)
      ) {
        if (item.start <= 0.01 && item.end >= 99.99) {
          zoomRangeRef.current = null
        } else {
          zoomRangeRef.current = { start: item.start, end: item.end }
        }
      }
    }
    chart.on('datazoom', handleDataZoom)

    let resizeRaf = 0
    const ro = new ResizeObserver(() => {
      // Coalesce resize bursts to one rAF and guard zero-size hidden keep-alive tabs
      if (resizeRaf !== 0) return
      resizeRaf = window.requestAnimationFrame(() => {
        resizeRaf = 0
        if (el.clientWidth > 0 && el.clientHeight > 0) {
          chart.resize()
        }
      })
    })
    ro.observe(el)

    return () => {
      if (resizeRaf !== 0) window.cancelAnimationFrame(resizeRaf)
      chart.off('datazoom', handleDataZoom)
      chart.getZr().off('click', handleZrClick)
      ro.disconnect()
      chart.dispose()
      chartRef.current = null
    }
  }, [])

  useEffect(() => {
    const chart = chartRef.current
    if (!chart) return
    if (!themedOption || Object.keys(themedOption).length === 0) {
      zoomRangeRef.current = null
      prevSchemaSigRef.current = null
      chart.clear()
      return
    }
    const nextSig = computeAxisSchemaSig(themedOption)
    const schemaChanged = prevSchemaSigRef.current !== null && prevSchemaSigRef.current !== nextSig
    prevSchemaSigRef.current = nextSig

    if (notMerge || schemaChanged) {
      zoomRangeRef.current = null
      chart.setOption(themedOption, { notMerge: true, lazyUpdate: true })
      return
    }
    const savedZoom = zoomRangeRef.current
    let nextOption = themedOption
    if (savedZoom && Array.isArray(themedOption.dataZoom)) {
      nextOption = {
        ...themedOption,
        dataZoom: themedOption.dataZoom.map((dz) => {
          if (!dz || typeof dz !== 'object') return dz
          const d = dz as Record<string, unknown>
          if (
            d.start !== undefined ||
            d.end !== undefined ||
            d.startValue !== undefined ||
            d.endValue !== undefined
          ) {
            return dz
          }
          return { ...d, start: savedZoom.start, end: savedZoom.end }
        }),
      } as EChartsOption
    }
    chart.setOption(nextOption, {
      replaceMerge: ['series', 'xAxis', 'yAxis', 'legend'],
      lazyUpdate: true,
    })
  }, [themedOption, notMerge])

  return <div ref={containerRef} className={className} />
})
