/**
 * Zero-wake visibility-gated requestAnimationFrame controller and 3D part-picking geometry helpers.
 * Automatically cancels RAF callbacks when the tab is hidden or the viewport is scrolled/switched off-screen.
 */

export interface VisibilityLoopOptions {
  element: HTMLElement
  /** Return `true` in on-demand mode to schedule another frame (e.g. while OrbitControls damping settles). */
  onFrame: (timestampMs: number) => boolean | void
  onVisibilityChange?: (active: boolean) => void
  /** When true, only renders when visible AND triggered via requestRender() or while onFrame returns true. */
  onDemand?: boolean
}

export interface VisibilityLoopHandle {
  isActive: () => boolean
  requestRender: () => void
  setContinuous: (enabled: boolean) => void
  dispose: () => void
}

export function createVisibilityRenderLoop(opts: VisibilityLoopOptions): VisibilityLoopHandle {
  const { element, onFrame, onVisibilityChange } = opts
  let continuous = !opts.onDemand
  let disposed = false
  let intersecting = true
  let dirty = true
  let rafId = 0

  const shouldRun = () =>
    !disposed &&
    intersecting &&
    !document.hidden &&
    element.clientWidth > 0 &&
    element.clientHeight > 0

  const stop = () => {
    if (rafId !== 0) {
      window.cancelAnimationFrame(rafId)
      rafId = 0
      onVisibilityChange?.(false)
    }
  }

  const scheduleFrame = () => {
    if (!shouldRun()) {
      dirty = true
      return
    }
    if (rafId === 0) {
      onVisibilityChange?.(true)
      rafId = window.requestAnimationFrame(tick)
    }
  }

  const tick = (ts: number) => {
    rafId = 0
    if (!shouldRun()) {
      dirty = true
      onVisibilityChange?.(false)
      return
    }
    dirty = false
    const keepGoing = onFrame(ts)
    if (!disposed && shouldRun() && (continuous || keepGoing === true || dirty)) {
      rafId = window.requestAnimationFrame(tick)
    } else {
      onVisibilityChange?.(false)
    }
  }

  const sync = () => {
    if (shouldRun()) {
      if (continuous || dirty) {
        scheduleFrame()
      }
    } else {
      stop()
    }
  }

  const handleDocVis = () => {
    if (!document.hidden) dirty = true
    sync()
  }
  document.addEventListener('visibilitychange', handleDocVis)

  let io: IntersectionObserver | null = null
  if (typeof IntersectionObserver !== 'undefined') {
    io = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1]
        if (!entry) return
        const wasVisible = intersecting
        intersecting = entry.isIntersecting
        if (intersecting && !wasVisible) dirty = true
        sync()
      },
      { threshold: 0.01 },
    )
    io.observe(element)
  }

  let ro: ResizeObserver | null = null
  if (typeof ResizeObserver !== 'undefined') {
    ro = new ResizeObserver(() => {
      dirty = true
      sync()
    })
    ro.observe(element)
  }

  sync()

  return {
    isActive: () => rafId !== 0,
    requestRender: () => {
      dirty = true
      scheduleFrame()
    },
    setContinuous: (enabled: boolean) => {
      continuous = enabled
      if (enabled) {
        dirty = true
        scheduleFrame()
      }
    },
    dispose: () => {
      disposed = true
      stop()
      document.removeEventListener('visibilitychange', handleDocVis)
      io?.disconnect()
      ro?.disconnect()
    },
  }
}

/**
 * Compute exact [dx, dy, dz] bounding dimensions (mm) from a flat [x,y,z,...] vertex buffer.
 */
export function computePartDimensionsMm(positions: ArrayLike<number>): [number, number, number] {
  if (positions.length < 3) return [0, 0, 0]
  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  for (let i = 0; i + 2 < positions.length; i += 3) {
    const x = positions[i]
    const y = positions[i + 1]
    const z = positions[i + 2]
    if (x < minX) minX = x
    if (x > maxX) maxX = x
    if (y < minY) minY = y
    if (y > maxY) maxY = y
    if (z < minZ) minZ = z
    if (z > maxZ) maxZ = z
  }
  if (!Number.isFinite(minX)) return [0, 0, 0]
  return [
    Math.max(0, Number((maxX - minX).toFixed(3))),
    Math.max(0, Number((maxY - minY).toFixed(3))),
    Math.max(0, Number((maxZ - minZ).toFixed(3))),
  ]
}
