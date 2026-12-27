import { beforeEach, describe, expect, it } from 'vitest'
import { normalizeSpecPatch, useFilterStore, validateSynthSpecPreflight } from '../store/useFilterStore'

describe('Spec auto-normalization for order, topology & transmission zeros', () => {
  beforeEach(() => {
    useFilterStore.getState().setSpec({
      order: 4,
      topology: 'cq',
      prototype: 'generalized_chebyshev',
      transmission_zeros: [
        { real: 0, imag: -1.5 },
        { real: 0, imag: 1.5 },
      ],
    })
  })

  it('clears transmission zeros automatically when switching from TZ topology to inline', () => {
    useFilterStore.getState().setSpec({ topology: 'inline' })
    const spec = useFilterStore.getState().spec
    expect(spec.topology).toBe('inline')
    expect(spec.transmission_zeros).toEqual([])
    expect(validateSynthSpecPreflight(spec)).toBeNull()
  })

  it('adds two symmetric TZs automatically when switching from inline (0 TZs) to a TZ-capable topology', () => {
    useFilterStore.getState().setSpec({ topology: 'inline' })
    expect(useFilterStore.getState().spec.transmission_zeros).toHaveLength(0)

    useFilterStore.getState().setSpec({ topology: 'cq' })
    const cqSpec = useFilterStore.getState().spec
    expect(cqSpec.topology).toBe('cq')
    expect(cqSpec.transmission_zeros).toEqual([
      { real: 0, imag: -1.5 },
      { real: 0, imag: 1.5 },
    ])
    expect(cqSpec.prototype).toBe('generalized_chebyshev')
    expect(validateSynthSpecPreflight(cqSpec)).toBeNull()
  })

  it('bumps order automatically when switching from inline N=3 to extended_box (even N>=6) and adds 2 TZs', () => {
    useFilterStore.getState().setSpec({ order: 3, topology: 'inline', transmission_zeros: [] })
    useFilterStore.getState().setSpec({ topology: 'extended_box' })
    const spec = useFilterStore.getState().spec
    expect(spec.order).toBe(6)
    expect(spec.transmission_zeros).toHaveLength(2)
    expect(validateSynthSpecPreflight(spec)).toBeNull()
  })

  it('adapts topology and trims TZs cleanly when order decreases on cq', () => {
    useFilterStore.getState().setSpec({ order: 3 })
    const n3 = useFilterStore.getState().spec
    expect(n3.order).toBe(3)
    expect(n3.topology).toBe('folded')
    expect(n3.transmission_zeros).toHaveLength(2)
    expect(validateSynthSpecPreflight(n3)).toBeNull()

    useFilterStore.getState().setSpec({ order: 2 })
    const n2 = useFilterStore.getState().spec
    expect(n2.order).toBe(2)
    expect(n2.topology).toBe('inline')
    expect(n2.transmission_zeros).toEqual([])
    expect(validateSynthSpecPreflight(n2)).toBeNull()
  })

  it('preserves explicit transmission_zeros when caller passes them alongside topology', () => {
    const base = useFilterStore.getState().spec
    const customTzs = [{ real: 0, imag: 2.2 }]
    const next = normalizeSpecPatch(
      { ...base, topology: 'inline', transmission_zeros: [] },
      { topology: 'ct', order: 3, transmission_zeros: customTzs },
    )
    expect(next.transmission_zeros).toEqual(customTzs)
  })
})
