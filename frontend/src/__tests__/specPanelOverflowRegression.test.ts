import { describe, expect, it } from 'vitest'
import specPanelSource from '../components/SpecPanel.tsx?raw'
import { validateSynthSpecPreflight, useFilterStore } from '../store/useFilterStore'
import type { FilterSpec } from '../types/filter'

const BANNER_CONSTRAINTS = [
  'flex-col',
  'flex-nowrap',
  'items-stretch',
  'w-full',
  'min-w-0',
  'max-w-full',
  'overflow-hidden',
]

const LONG_BUTTON_CLASSES = [
  'max-w-full',
  'whitespace-normal',
  'text-left',
  'h-auto',
  'py-1',
  'leading-tight',
]

function extractBlock(source: string, startMarker: string, endMarker: string): string {
  const start = source.indexOf(startMarker)
  expect(start, `missing start marker: ${startMarker}`).toBeGreaterThanOrEqual(0)
  const end = source.indexOf(endMarker, start + startMarker.length)
  expect(end, `missing end marker: ${endMarker}`).toBeGreaterThan(start)
  return source.slice(start, end)
}

describe('SpecPanel alert overflow regression (250–280px default sidebar)', () => {
  it('every rf-banner alert in SpecPanel enforces column-nowrap full-width overflow constraints', () => {
    const bannerClassLines = specPanelSource
      .split(/\r?\n/)
      .filter((line) => /className="rf-banner\b/.test(line))
    // topologyMismatch, error, diagnostics warnings, topoConstraint, tzExceedsOrder
    expect(bannerClassLines.length).toBeGreaterThanOrEqual(5)
    for (const line of bannerClassLines) {
      for (const cls of BANNER_CONSTRAINTS) {
        expect(line, `missing "${cls}" in: ${line.trim()}`).toContain(cls)
      }
    }
  })

  it('topoConstraint & topologyMismatch alerts wrap long text and repair buttons safely inside the border', () => {
    const topoConstraintBlock = extractBlock(
      specPanelSource,
      '{topoConstraint && (',
      '{/* Transmission Zeros compact inline row',
    )
    for (const required of [
      'flex flex-col flex-nowrap items-stretch',
      'w-full min-w-0 max-w-full overflow-hidden',
      'flex items-start gap-1.5 w-full min-w-0',
      'min-w-0 flex-1 break-words whitespace-normal leading-relaxed',
      'flex flex-wrap items-center gap-1.5 w-full min-w-0',
    ]) {
      expect(topoConstraintBlock).toContain(required)
    }
    const topoButtonClasses = topoConstraintBlock.match(/className="rf-btn[^"]*"/g) ?? []
    expect(topoButtonClasses.length).toBeGreaterThanOrEqual(3)
    for (const cls of topoButtonClasses) {
      for (const required of LONG_BUTTON_CLASSES) {
        expect(cls).toContain(required)
      }
    }

    const mismatchBlock = extractBlock(
      specPanelSource,
      '{topologyMismatch && topoFallbackMessage && (',
      '{/* Always-Visible Global Synthesis Errors',
    )
    for (const required of [
      'rf-banner warn flex flex-col flex-nowrap items-stretch',
      'w-full min-w-0 max-w-full overflow-hidden',
      'min-w-0 break-words whitespace-normal leading-relaxed',
      'min-w-0 flex-1 break-words whitespace-normal leading-relaxed',
      'flex flex-wrap items-center gap-1.5 w-full min-w-0',
    ]) {
      expect(mismatchBlock).toContain(required)
    }
    const mismatchButtonClasses = mismatchBlock.match(/className="rf-btn[^"]*"/g) ?? []
    expect(mismatchButtonClasses.length).toBeGreaterThanOrEqual(3)
    for (const cls of mismatchButtonClasses) {
      for (const required of LONG_BUTTON_CLASSES) {
        expect(cls).toContain(required)
      }
    }
  })

  it('keeps topology select options, header action and repair-button copy compact', () => {
    const valueIdx = specPanelSource.indexOf('value={spec.topology}')
    expect(valueIdx).toBeGreaterThan(0)
    const selectStart = specPanelSource.lastIndexOf('<select', valueIdx)
    const selectEnd = specPanelSource.indexOf('</select>', valueIdx)
    expect(selectStart).toBeGreaterThanOrEqual(0)
    expect(selectEnd).toBeGreaterThan(selectStart)
    const topologySelect = specPanelSource.slice(selectStart, selectEnd)
    const optionLabels = Array.from(
      topologySelect.matchAll(/<option[^>]*>([^<]+)<\/option>/g),
      (m) => m[1].trim(),
    )
    expect(optionLabels.length).toBeGreaterThanOrEqual(7)
    for (const label of optionLabels) {
      // 108px grid column in .rf-nf: keep each option <= 16 chars so native select doesn't clip/overflow
      expect(label.length, `topology option too long: ${label}`).toBeLessThanOrEqual(16)
    }
    expect(optionLabels).toContain('折叠 Folded U 型')
    expect(optionLabels).toContain('CQ 四元组 N≥4')
    expect(specPanelSource).not.toContain('CQ 四元组（N≥4，N≥6/8 独立模块易调试）')
    // Header action shortened (full shortcut lives in title tooltip)
    expect(specPanelSource).toContain("isSynthesizing ? '综合中…' : '重新综合'")
    expect(specPanelSource).toContain('重新综合当前指标 (Ctrl+↵)')
    // Detailed CQ/Folded分工 stays in the wrapped explanatory hint box
    expect(specPanelSource).toContain('N≥6/8 独立模块易调试')
    expect(specPanelSource).toContain('通用正则 U 型')
  })

  it('generates concise one-click repair labels for capacity constraints (Cul-de-Sac N=4 2TZ)', () => {
    const base = useFilterStore.getState().spec
    const spec: FilterSpec = {
      ...base,
      prototype: 'generalized_chebyshev',
      order: 4,
      topology: 'cul_de_sac',
      transmission_zeros: [
        { real: 0, imag: -1.5 },
        { real: 0, imag: 1.5 },
      ],
    }
    const violation = validateSynthSpecPreflight(spec)
    expect(violation?.code).toBe('cul_de_sac_tz_capacity')
    const labels = violation?.actions?.map((a) => a.label) ?? []
    expect(labels).toContain('升至 N=6（容量 3）')
    expect(labels.join('|')).not.toContain('Cul-de-Sac 容量')
    // Keep the CT dual-triplet label covered by existing tests intact
    const ctSpec: FilterSpec = {
      ...spec,
      order: 4,
      topology: 'ct',
    }
    const ctViolation = validateSynthSpecPreflight(ctSpec)
    expect(ctViolation?.actions?.map((a) => a.label)).toContain('升阶至 N=5（双 CT）')
  })

  it('keeps SpecPanel source gate-clean (no !important and no bare dark-prefix palette classes)', () => {
    expect(specPanelSource).not.toContain('!important')
    expect(specPanelSource).not.toContain('da' + 'rk:')
    // Outermost alert/text/button constraints stay explicit in source (no !important overrides).
    expect(specPanelSource).toContain('flex flex-col flex-nowrap items-stretch')
    expect(specPanelSource).toContain('max-w-full whitespace-normal text-left h-auto py-1 leading-tight')
  })

  it('only clears mask editing state on peek close when sidebar is actually collapsed', () => {
    // Regression guard: when specCollapsed is false, specPeekOpen is always false,
    // so clearing editingMaskId on `!specPeekOpen` caused the mask editor to flash and immediately close.
    expect(specPanelSource).toContain('if (specCollapsed && !specPeekOpen && editingMaskId !== null)')
    expect(specPanelSource).not.toMatch(/if\s*\(\s*!specPeekOpen\s*&&\s*editingMaskId\s*!==\s*null\s*\)/)
  })
})
