import { describe, expect, it } from 'vitest'
import type { EChartsOption } from 'echarts'
import { adaptEChartsOptionForTheme } from '../lib/chartTheme'
import { getFilterFamilyLabel, isPlanarCircuitFamily } from '../lib/familyLabels'
import { useFilterStore } from '../store/useFilterStore'

describe('Track B UI/IA & Chart Layout invariants', () => {
  it('classifies SIW under planar circuits with canonical naming', () => {
    expect(isPlanarCircuitFamily('siw_cavity')).toBe(true)
    expect(isPlanarCircuitFamily('microstrip_hairpin')).toBe(true)
    expect(isPlanarCircuitFamily('coaxial_cavity')).toBe(false)
    expect(isPlanarCircuitFamily('waveguide_iris')).toBe(false)
    expect(getFilterFamilyLabel('siw_cavity')).toBe('基片集成波导 (SIW)')
    expect(getFilterFamilyLabel('waveguide_iris', { waveguideMode: 'circular' })).toBe('圆波导 TE₁₁₁')
  })

  it('setDimensionFormat("waveguide") never retains siw_cavity', () => {
    const store = useFilterStore.getState()
    store.setCavityConfig({ filterKind: 'siw_cavity' })
    expect(useFilterStore.getState().cavityConfig.filterKind).toBe('siw_cavity')

    useFilterStore.getState().setDimensionFormat('waveguide')
    const after = useFilterStore.getState()
    expect(after.cavityConfig.filterKind).toBe('waveguide_iris')
    expect(after.activeTab).toBe('dimension')
  })

  it('centers xAxis name and reserves grid.top for legend + yAxis name in both dark and light themes', () => {
    const base: EChartsOption = {
      legend: { top: 0 },
      grid: { left: 42, right: 16, top: 20, bottom: 24 },
      xAxis: { type: 'value', name: 'MHz' },
      yAxis: { type: 'value', name: 'dB' },
      series: [
        { name: 'S11', type: 'line', data: [[2400, -20]] },
        { name: 'S21', type: 'line', data: [[2400, -0.5]] },
      ],
    }

    for (const theme of ['dark', 'light'] as const) {
      const adapted = adaptEChartsOptionForTheme(base, theme) as Record<string, unknown>
      const xAxis = adapted.xAxis as Record<string, unknown>
      const grid = adapted.grid as Record<string, unknown>
      expect(xAxis.nameLocation).toBe('middle')
      expect(Number(xAxis.nameGap)).toBeGreaterThanOrEqual(20)
      expect(Number(grid.top)).toBeGreaterThanOrEqual(36)
      expect(Number(grid.bottom)).toBeGreaterThanOrEqual(34)
    }
  })
})
