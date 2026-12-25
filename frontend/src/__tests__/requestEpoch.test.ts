import { describe, expect, it } from 'vitest'
import {
  EpochGuard,
  SingleFlightCoalescer,
  computeMatrixSignature,
  matchesPlanarConverged,
  sanitizePlanarExportPayload,
  type PlanarAsmConvergedState,
} from '../lib/requestEpoch'

describe('EpochGuard', () => {
  it('monotonically advances and rejects stale epochs after newer starts or invalidations', () => {
    const g = new EpochGuard()
    const e1 = g.next()
    expect(g.isCurrent(e1)).toBe(true)
    const e2 = g.next()
    expect(e2).toBeGreaterThan(e1)
    expect(g.isCurrent(e1)).toBe(false)
    expect(g.isCurrent(e2)).toBe(true)
    g.invalidate()
    expect(g.isCurrent(e2)).toBe(false)
  })
})

describe('SingleFlightCoalescer', () => {
  it('coalesces rapid bursts into single in-flight + single trailing latest-wins execution', async () => {
    const started: number[] = []
    const resolvers: Array<() => void> = []

    const coalescer = new SingleFlightCoalescer<number>(
      (val) =>
        new Promise<void>((resolve) => {
          started.push(val)
          resolvers.push(resolve)
        }),
    )

    coalescer.schedule(1)
    coalescer.schedule(2)
    coalescer.schedule(3)
    coalescer.schedule(4)
    coalescer.schedule(5)

    // Only request 1 should be running; 2..4 overwritten by latest pending 5
    expect(started).toEqual([1])
    resolvers[0]()
    await Promise.resolve()
    await Promise.resolve()

    expect(started).toEqual([1, 5])
    resolvers[1]()
    await Promise.resolve()
  })

  it('drops queued trailing item when clearPending is called', async () => {
    const started: number[] = []
    let releaseFirst!: () => void

    const coalescer = new SingleFlightCoalescer<number>(
      (val) =>
        new Promise<void>((resolve) => {
          started.push(val)
          releaseFirst = resolve
        }),
    )

    coalescer.schedule(10)
    coalescer.schedule(20)
    coalescer.clearPending()
    releaseFirst()
    await Promise.resolve()
    await Promise.resolve()

    expect(started).toEqual([10])
  })
})

describe('Planar ASM converged payload helpers', () => {
  const matA = [
    [0, 1.0, 0],
    [1.0, 0, 1.0],
    [0, 1.0, 0],
  ]
  const matB = [
    [0, 1.05, 0],
    [1.05, 0.1, 1.05],
    [0, 1.05, 0],
  ]
  const sigA = computeMatrixSignature(matA)
  const sigB = computeMatrixSignature(matB)

  const sampleConv: PlanarAsmConvergedState = {
    filterKind: 'microstrip_hairpin',
    order: 4,
    centerFreqMhz: 10000,
    bandwidthMhz: 600,
    substratePreset: 'rogers_4350b',
    matrixSig: sigA,
    jobId: 'asm_001',
    status: 'completed',
    bestRlDb: 21.4,
    bestIlDb: 1.35,
    bestVarsMm: { L1: 8.12 },
    bestPayload: { strip_lengths_mm: [8.12, 8.08, 8.08, 8.12], cpw_gap_mm: 0 },
    updatedAt: 1700000000000,
  }

  it('matches only when filterKind, order, frequency, bandwidth, substrate preset, and matrixSig all strictly agree', () => {
    expect(
      matchesPlanarConverged(sampleConv, {
        filterKind: 'microstrip_hairpin',
        order: 4,
        centerFreqMhz: 10000,
        bandwidthMhz: 600,
        substratePreset: 'rogers_4350b',
        matrixSig: sigA,
      }),
    ).toBe(true)

    expect(
      matchesPlanarConverged(sampleConv, {
        filterKind: 'siw_cavity',
        order: 4,
        centerFreqMhz: 10000,
        bandwidthMhz: 600,
        substratePreset: 'rogers_4350b',
        matrixSig: sigA,
      }),
    ).toBe(false)

    expect(
      matchesPlanarConverged(sampleConv, {
        filterKind: 'microstrip_hairpin',
        order: 5,
        centerFreqMhz: 10000,
        bandwidthMhz: 600,
        substratePreset: 'rogers_4350b',
        matrixSig: sigA,
      }),
    ).toBe(false)

    expect(
      matchesPlanarConverged(sampleConv, {
        filterKind: 'microstrip_hairpin',
        order: 4,
        centerFreqMhz: 10500,
        bandwidthMhz: 600,
        substratePreset: 'rogers_4350b',
        matrixSig: sigA,
      }),
    ).toBe(false)

    expect(
      matchesPlanarConverged(sampleConv, {
        filterKind: 'microstrip_hairpin',
        order: 4,
        centerFreqMhz: 10000,
        bandwidthMhz: 600,
        substratePreset: 'rogers_5880',
        matrixSig: sigA,
      }),
    ).toBe(false)

    // Editing matrix / RL / TZ changes matrixSig -> must NOT match stale converged payload!
    expect(
      matchesPlanarConverged(sampleConv, {
        filterKind: 'microstrip_hairpin',
        order: 4,
        centerFreqMhz: 10000,
        bandwidthMhz: 600,
        substratePreset: 'rogers_4350b',
        matrixSig: sigB,
      }),
    ).toBe(false)

    // Missing substratePreset or matrixSig must NEVER wildcard-match!
    expect(
      matchesPlanarConverged(
        { ...sampleConv, substratePreset: '' },
        {
          filterKind: 'microstrip_hairpin',
          order: 4,
          centerFreqMhz: 10000,
          bandwidthMhz: 600,
          substratePreset: 'rogers_4350b',
          matrixSig: sigA,
        },
      ),
    ).toBe(false)
  })

  it('sanitizes non-positive optional feed keys while keeping positive dimensions and null open_loop_side_mm', () => {
    const clean = sanitizePlanarExportPayload({
      strip_lengths_mm: [8.1, 8.2],
      open_loop_side_mm: null,
      feed_width_mm: 1.08,
      cpw_gap_mm: 0,
      probe_diameter_mm: -0.1,
      taper_width_mm: 1.6,
    })
    expect(clean.feed_width_mm).toBe(1.08)
    expect(clean.taper_width_mm).toBe(1.6)
    expect(clean.open_loop_side_mm).toBeNull()
    expect('cpw_gap_mm' in clean).toBe(false)
    expect('probe_diameter_mm' in clean).toBe(false)
  })
})
