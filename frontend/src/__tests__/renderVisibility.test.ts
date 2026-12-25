import { afterEach, describe, expect, it, vi } from 'vitest'
import { computePartDimensionsMm, createVisibilityRenderLoop } from '../lib/renderVisibility'

class FakeIntersectionObserver {
  static lastCallback: ((entries: Array<{ isIntersecting: boolean }>) => void) | null = null
  static disconnected = false
  constructor(cb: (entries: Array<{ isIntersecting: boolean }>) => void) {
    FakeIntersectionObserver.lastCallback = cb
    FakeIntersectionObserver.disconnected = false
  }
  observe() {}
  disconnect() {
    FakeIntersectionObserver.disconnected = true
  }
}

describe('renderVisibility (Wave E3 zero-wake 3D RAF pause & part bounds)', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('pauses RAF immediately when IntersectionObserver marks element off-screen and resumes on return', () => {
    let nextRafId = 1
    const rafQueue = new Map<number, FrameRequestCallback>()
    const cancelled: number[] = []
    const listeners = new Map<string, Set<() => void>>()
    let docHidden = false

    vi.stubGlobal('window', {
      requestAnimationFrame: (cb: FrameRequestCallback) => {
        const id = nextRafId++
        rafQueue.set(id, cb)
        return id
      },
      cancelAnimationFrame: (id: number) => {
        cancelled.push(id)
        rafQueue.delete(id)
      },
    })
    vi.stubGlobal('document', {
      get hidden() {
        return docHidden
      },
      addEventListener: (evt: string, fn: () => void) => {
        if (!listeners.has(evt)) listeners.set(evt, new Set())
        listeners.get(evt)!.add(fn)
      },
      removeEventListener: (evt: string, fn: () => void) => {
        listeners.get(evt)?.delete(fn)
      },
    })
    vi.stubGlobal('IntersectionObserver', FakeIntersectionObserver)
    vi.stubGlobal('ResizeObserver', undefined)

    const el = { clientWidth: 640, clientHeight: 480 } as unknown as HTMLElement
    let frames = 0
    const handle = createVisibilityRenderLoop({
      element: el,
      onFrame: () => {
        frames += 1
      },
    })

    expect(handle.isActive()).toBe(true)
    // Run one RAF frame
    const [firstId, firstCb] = [...rafQueue.entries()][0]
    rafQueue.delete(firstId)
    firstCb(16)
    expect(frames).toBe(1)

    // Scroll/switch off-screen -> RAF cancelled cleanly (zero background wakeups)
    FakeIntersectionObserver.lastCallback?.([{ isIntersecting: false }])
    expect(handle.isActive()).toBe(false)
    expect(cancelled.length).toBeGreaterThanOrEqual(1)
    expect(rafQueue.size).toBe(0)

    // Return into view -> resumes RAF
    FakeIntersectionObserver.lastCallback?.([{ isIntersecting: true }])
    expect(handle.isActive()).toBe(true)

    // Hide browser tab -> pauses RAF
    docHidden = true
    listeners.get('visibilitychange')?.forEach((fn) => fn())
    expect(handle.isActive()).toBe(false)

    // Unhide browser tab -> resumes RAF
    docHidden = false
    listeners.get('visibilitychange')?.forEach((fn) => fn())
    expect(handle.isActive()).toBe(true)

    handle.dispose()
    expect(handle.isActive()).toBe(false)
    expect(FakeIntersectionObserver.disconnected).toBe(true)
  })

  it('stays paused when container has zero width or height', () => {
    vi.stubGlobal('window', {
      requestAnimationFrame: vi.fn(() => 1),
      cancelAnimationFrame: vi.fn(),
    })
    vi.stubGlobal('document', {
      hidden: false,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })
    vi.stubGlobal('IntersectionObserver', undefined)
    vi.stubGlobal('ResizeObserver', undefined)

    const handle = createVisibilityRenderLoop({
      element: { clientWidth: 0, clientHeight: 300 } as unknown as HTMLElement,
      onFrame: vi.fn(),
    })
    expect(handle.isActive()).toBe(false)
    handle.dispose()
  })

  it('stops RAF when idle in onDemand mode and wakes on requestRender / damping', () => {
    let nextRafId = 1
    const rafQueue = new Map<number, FrameRequestCallback>()
    vi.stubGlobal('window', {
      requestAnimationFrame: (cb: FrameRequestCallback) => {
        const id = nextRafId++
        rafQueue.set(id, cb)
        return id
      },
      cancelAnimationFrame: (id: number) => {
        rafQueue.delete(id)
      },
    })
    vi.stubGlobal('document', {
      hidden: false,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })
    vi.stubGlobal('IntersectionObserver', undefined)
    vi.stubGlobal('ResizeObserver', undefined)

    const el = { clientWidth: 400, clientHeight: 300 } as unknown as HTMLElement
    let dampingSteps = 1
    let frames = 0
    const handle = createVisibilityRenderLoop({
      element: el,
      onDemand: true,
      onFrame: () => {
        frames += 1
        if (dampingSteps > 0) {
          dampingSteps -= 1
          return true
        }
        return false
      },
    })

    // Initial frame scheduled on mount
    expect(handle.isActive()).toBe(true)
    const runNext = () => {
      const first = [...rafQueue.entries()][0]
      if (!first) return false
      rafQueue.delete(first[0])
      first[1](16)
      return true
    }

    // Frame 1 returns true (damping still moving) -> schedules frame 2
    expect(runNext()).toBe(true)
    expect(frames).toBe(1)
    expect(handle.isActive()).toBe(true)

    // Frame 2 returns false (settled) -> stops RAF completely (0% idle GPU!)
    expect(runNext()).toBe(true)
    expect(frames).toBe(2)
    expect(handle.isActive()).toBe(false)
    expect(rafQueue.size).toBe(0)

    // Explicit requestRender schedules exactly one frame (coalesced if called twice)
    handle.requestRender()
    handle.requestRender()
    expect(rafQueue.size).toBe(1)
    expect(runNext()).toBe(true)
    expect(frames).toBe(3)
    expect(handle.isActive()).toBe(false)

    // setContinuous(true) switches back to continuous animation until turned off
    handle.setContinuous(true)
    expect(handle.isActive()).toBe(true)
    expect(runNext()).toBe(true)
    expect(handle.isActive()).toBe(true)
    handle.setContinuous(false)
    expect(runNext()).toBe(true)
    expect(handle.isActive()).toBe(false)

    handle.dispose()
  })

  it('computes exact 3D bounding dimensions in mm from vertex buffers', () => {
    expect(computePartDimensionsMm([])).toEqual([0, 0, 0])
    expect(
      computePartDimensionsMm([-10.5, -4.0, 0.0, 12.25, 4.0, 28.5, 0.0, 1.0, 14.0]),
    ).toEqual([22.75, 8, 28.5])
  })

  it('handles degenerate single-point and non-multiple-of-3 buffers safely', () => {
    expect(computePartDimensionsMm([5.0, 5.0, 5.0, 99.0])).toEqual([0, 0, 0])
  })
})
