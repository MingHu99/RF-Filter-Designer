import { describe, expect, it } from 'vitest'
import {
  deriveDefaultMasks,
  isMatrixModified,
  normalizeCell,
  reconcilePinsAndSelection,
  sameCell,
} from '../lib/rfMetrics'
import { EpochGuard, SingleFlightCoalescer } from '../lib/requestEpoch'

describe('rfMetrics & requestEpoch edge invariants (Wave E3 test expansion)', () => {
  it('normalizes symmetric cell coordinates to upper triangle [row <= col]', () => {
    expect(normalizeCell([4, 1])).toEqual([1, 4])
    expect(normalizeCell([2, 2])).toEqual([2, 2])
    expect(sameCell([3, 1], [1, 3])).toBe(true)
    expect(sameCell([1, 2], null)).toBe(false)
  })

  it('detects matrix modifications accurately above tolerance and ignores floating-point noise', () => {
    const a = [
      [0, 1.0, 0],
      [1.0, 0, 1.0],
      [0, 1.0, 0],
    ]
    const almostSame = [
      [0, 1.0 + 1e-8, 0],
      [1.0 + 1e-8, 0, 1.0],
      [0, 1.0, 0],
    ]
    const edited = [
      [0, 1.05, 0],
      [1.05, 0, 1.0],
      [0, 1.0, 0],
    ]
    expect(isMatrixModified(a, almostSame)).toBe(false)
    expect(isMatrixModified(a, edited)).toBe(true)
    expect(isMatrixModified(a, null)).toBe(false)
  })

  it('reconciles pinned cells and selection cleanly when matrix order shrinks', () => {
    const mat4 = Array.from({ length: 6 }, () => Array(6).fill(0))
    mat4[0][1] = mat4[1][0] = 1.0
    mat4[1][2] = mat4[2][1] = 0.85
    const out = reconcilePinsAndSelection(
      mat4,
      4,
      [
        [0, 1],
        [7, 8],
        [2, 1],
      ],
      [9, 9],
      'preserve_user',
    )
    expect(out.pinnedCells).toEqual([
      [0, 1],
      [1, 2],
    ])
    expect(out.selectedCell).toEqual([0, 1])
  })

  it('derives passband and stopband default masks inside positive frequency domain', () => {
    const masks = deriveDefaultMasks({
      name: 'Test 4-Pole BPF',
      order: 4,
      center_freq_mhz: 2400,
      bandwidth_mhz: 100,
      return_loss_db: 20,
      topology: 'folded',
      prototype: 'generalized_chebyshev',
      filter_type: 'bandpass',
      transmission_zeros: [],
      stopband_attenuation_db: 60,
      unloaded_q: null,
    })
    expect(masks.length).toBeGreaterThanOrEqual(2)
    for (const m of masks) {
      expect(m.f_start_mhz).toBeGreaterThan(0)
      expect(m.f_stop_mhz).toBeGreaterThan(m.f_start_mhz)
    }
  })

  it('coalesces burst async updates without dropping the latest payload', async () => {
    const seen: number[] = []
    let releaseFirst!: () => void
    const firstGate = new Promise<void>((r) => {
      releaseFirst = r
    })
    const coalescer = new SingleFlightCoalescer<number>(async (val) => {
      if (val === 1) await firstGate
      seen.push(val)
    })

    const p1 = coalescer.schedule(1)
    coalescer.schedule(2)
    coalescer.schedule(3)
    const pLast = coalescer.schedule(4)
    releaseFirst()
    await Promise.all([p1, pLast])
    expect(seen).toEqual([1, 4])
  })

  it('invalidates prior request epochs monotonically via EpochGuard', () => {
    const guard = new EpochGuard()
    const e1 = guard.next()
    expect(guard.isCurrent(e1)).toBe(true)
    guard.invalidate()
    expect(guard.isCurrent(e1)).toBe(false)
    const e2 = guard.next()
    expect(e2).toBeGreaterThan(e1)
    expect(guard.isCurrent(e2)).toBe(true)
  })
})
