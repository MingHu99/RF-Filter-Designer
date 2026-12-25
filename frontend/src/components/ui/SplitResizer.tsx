import { type RefObject, useCallback, useEffect, useRef, useState } from 'react'

export interface ResizablePaneOptions {
  /** Container ref observed via ResizeObserver to enforce dynamic sibling budget */
  containerRef?: RefObject<HTMLElement | null>
  /** Axis along which the container bounds this pane */
  axis?: 'width' | 'height'
  /** Minimum size guaranteed for sibling main content so it can never be crushed or hidden */
  minSiblingPx?: number
  /** Known size occupied by another sibling pane + splitters (e.g. left sidebar + 12px) */
  otherPanePx?: number
}

/**
 * Tracks a container element's live inline width via ResizeObserver so split-view panels
 * can react to their own container width instead of window breakpoints (lg:/xl:).
 */
export function useContainerWidth(ref: RefObject<HTMLElement | null>, fallback = 1200): number {
  const [width, setWidth] = useState<number>(fallback)
  const observedElRef = useRef<HTMLElement | null>(null)
  const roRef = useRef<ResizeObserver | null>(null)

  // Re-check ref.current after renders so conditionally mounted containers always attach ResizeObserver
  useEffect(() => {
    const el = ref.current
    if (el === observedElRef.current) return
    roRef.current?.disconnect()
    roRef.current = null
    observedElRef.current = el
    if (!el) return
    const update = () => {
      const w = el.clientWidth
      if (w > 0) setWidth(w)
    }
    update()
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(update)
      ro.observe(el)
      roRef.current = ro
    }
  })

  useEffect(() => {
    return () => {
      roRef.current?.disconnect()
      roRef.current = null
      observedElRef.current = null
    }
  }, [])

  return width
}

/**
 * V7 Container-Aware Persistent Resizable Split-Pane Hook:
 * - Remembers the user's preferred size in localStorage without losing it on temporary window shrinks.
 * - Dynamically clamps effective size against parent container via ResizeObserver (including late /
 *   conditionally mounted containers) so sibling plots/matrices/3D viewports can NEVER be crushed.
 */
export function useResizablePane(
  storageKey: string,
  defaultPx: number,
  minPx: number,
  maxPx: number,
  options?: ResizablePaneOptions,
): [number, (deltaPx: number) => void, () => void] {
  const containerRef = options?.containerRef
  const axis = options?.axis ?? 'width'
  const minSiblingPx = options?.minSiblingPx ?? 0
  const otherPanePx = options?.otherPanePx ?? 0

  const [containerSize, setContainerSize] = useState<number | null>(null)
  const [viewportSize, setViewportSize] = useState<number>(() => {
    if (typeof window === 'undefined') return maxPx * 2
    return axis === 'width' ? window.innerWidth : window.innerHeight
  })
  const observedElRef = useRef<HTMLElement | null>(null)
  const observedAxisRef = useRef<'width' | 'height'>(axis)
  const roRef = useRef<ResizeObserver | null>(null)

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onWindowResize = () => {
      const next = axis === 'width' ? window.innerWidth : window.innerHeight
      if (next > 0) setViewportSize(next)
    }
    onWindowResize()
    window.addEventListener('resize', onWindowResize)
    return () => window.removeEventListener('resize', onWindowResize)
  }, [axis])

  useEffect(() => {
    const el = containerRef?.current ?? null
    if (el === observedElRef.current && axis === observedAxisRef.current) return
    roRef.current?.disconnect()
    roRef.current = null
    observedElRef.current = el
    observedAxisRef.current = axis
    if (!el) {
      setContainerSize(null)
      return
    }
    const measure = () => {
      const next = axis === 'width' ? el.clientWidth : el.clientHeight
      if (next > 0) setContainerSize(next)
    }
    measure()
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(measure)
      ro.observe(el)
      roRef.current = ro
    }
  })

  useEffect(() => {
    return () => {
      roRef.current?.disconnect()
      roRef.current = null
      observedElRef.current = null
    }
  }, [])

  // Clamp against container AND live viewport even when containerRef is omitted (P1-07)
  const viewportFallbackMax =
    axis === 'width'
      ? Math.min(viewportSize - otherPanePx - 360, Math.round(viewportSize * 0.52))
      : Math.min(viewportSize - otherPanePx - 240, Math.round(viewportSize * 0.58))
  const viewportHardCeiling = viewportSize - otherPanePx - (axis === 'width' ? 320 : 200)
  const containerBoundMax =
    containerSize !== null && minSiblingPx > 0
      ? containerSize - minSiblingPx - otherPanePx
      : minSiblingPx > 0
        ? viewportSize - minSiblingPx - otherPanePx
        : viewportFallbackMax
  const effectiveMax = Math.max(
    minPx,
    Math.min(maxPx, containerBoundMax, Math.max(minPx, viewportHardCeiling)),
  )

  const clampStatic = useCallback(
    (v: number) => Math.round(Math.max(minPx, Math.min(maxPx, v))),
    [minPx, maxPx],
  )

  const clampEffective = useCallback(
    (v: number) => Math.round(Math.max(minPx, Math.min(effectiveMax, v))),
    [minPx, effectiveMax],
  )

  const [prefSize, setPrefSize] = useState<number>(() => {
    try {
      const raw = window.localStorage.getItem(`rf_pane_${storageKey}`)
      if (raw !== null) {
        const parsed = Number(raw)
        if (Number.isFinite(parsed)) return clampStatic(parsed)
      }
    } catch {
      // Ignore storage access restrictions
    }
    return clampStatic(defaultPx)
  })

  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        window.localStorage.setItem(`rf_pane_${storageKey}`, String(prefSize))
      } catch {
        // Ignore storage write restrictions
      }
    }, 200)
    return () => window.clearTimeout(timer)
  }, [storageKey, prefSize])

  const size = clampEffective(prefSize)

  const adjust = useCallback(
    (deltaPx: number) => {
      setPrefSize((prev) => {
        const cur = clampEffective(prev)
        return clampEffective(cur + deltaPx)
      })
    },
    [clampEffective],
  )

  const reset = useCallback(() => {
    setPrefSize(clampStatic(defaultPx))
    window.dispatchEvent(new Event('resize'))
  }, [clampStatic, defaultPx])

  return [size, adjust, reset]
}

export interface SplitResizerProps {
  /** 'horizontal' = vertical drag bar separating Left/Right panes; 'vertical' = horizontal bar separating Top/Bottom panes */
  direction: 'horizontal' | 'vertical'
  /** Invert delta when resizing a right-anchored or bottom-anchored pane */
  invert?: boolean
  onResize: (deltaPx: number) => void
  onReset?: () => void
  /** Optional current pane size & bounds (px) for ARIA separator semantics (P1-14) */
  valueNow?: number
  valueMin?: number
  valueMax?: number
  className?: string
  title?: string
}

/**
 * V7 Unified Instrument-Grade Draggable Split-Pane Divider (replaces legacy ResizeHandle):
 * - Zero-layout-shift 6px hit target with crisp 1px rail that illuminates cyan on hover/drag.
 * - Full pointerup / pointercancel / window blur / unmount cleanup.
 * - Keyboard accessible (Arrow keys step 12px, Shift+Arrow step 48px, Enter resets).
 * - Emits throttled window resize events so ECharts & Three.js WebGL viewports adapt smoothly.
 */
export function SplitResizer({
  direction,
  invert = false,
  onResize,
  onReset,
  valueNow,
  valueMin,
  valueMax,
  className = '',
  title,
}: SplitResizerProps) {
  const [dragging, setDragging] = useState(false)
  const [measuredPct, setMeasuredPct] = useState(50)
  const sepRef = useRef<HTMLDivElement | null>(null)
  const cleanupRef = useRef<(() => void) | null>(null)
  const rafRef = useRef<number | null>(null)
  const onResizeRef = useRef(onResize)
  const invertRef = useRef(invert)
  const directionRef = useRef(direction)
  onResizeRef.current = onResize
  invertRef.current = invert
  directionRef.current = direction

  const updateMeasuredPct = useCallback(() => {
    if (valueNow !== undefined) return
    const sep = sepRef.current
    const parent = sep?.parentElement
    if (!sep || !parent) return
    const rect = sep.getBoundingClientRect()
    const pRect = parent.getBoundingClientRect()
    let pct: number | null = null
    if (directionRef.current === 'horizontal' && pRect.width > 0) {
      const raw = ((rect.left - pRect.left) / pRect.width) * 100
      pct = Math.round(Math.max(0, Math.min(100, invertRef.current ? 100 - raw : raw)))
    } else if (directionRef.current === 'vertical' && pRect.height > 0) {
      const raw = ((rect.top - pRect.top) / pRect.height) * 100
      pct = Math.round(Math.max(0, Math.min(100, invertRef.current ? 100 - raw : raw)))
    }
    if (pct !== null) {
      setMeasuredPct((prev) => (prev === pct ? prev : pct))
    }
  }, [valueNow])

  useEffect(() => {
    updateMeasuredPct()
    window.addEventListener('resize', updateMeasuredPct)
    return () => {
      window.removeEventListener('resize', updateMeasuredPct)
      cleanupRef.current?.()
      if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current)
    }
  }, [updateMeasuredPct])

  const scheduleWindowResize = useCallback(() => {
    if (rafRef.current !== null) return
    rafRef.current = window.requestAnimationFrame(() => {
      rafRef.current = null
      updateMeasuredPct()
      window.dispatchEvent(new Event('resize'))
    })
  }, [updateMeasuredPct])

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return
    e.preventDefault()
    e.stopPropagation()
    cleanupRef.current?.()

    const targetEl = e.currentTarget
    const pointerId = e.pointerId
    try {
      targetEl.setPointerCapture(pointerId)
    } catch {
      // Ignore synthetic events without active pointer
    }

    let lastCoord = directionRef.current === 'horizontal' ? e.clientX : e.clientY
    setDragging(true)
    const prevUserSelect = document.body.style.userSelect
    const prevCursor = document.body.style.cursor
    document.body.style.userSelect = 'none'
    document.body.style.cursor = directionRef.current === 'horizontal' ? 'col-resize' : 'row-resize'

    const onMove = (ev: PointerEvent) => {
      const nextCoord = directionRef.current === 'horizontal' ? ev.clientX : ev.clientY
      const delta = nextCoord - lastCoord
      if (delta === 0) return
      lastCoord = nextCoord
      onResizeRef.current(invertRef.current ? -delta : delta)
      scheduleWindowResize()
    }

    const cleanup = () => {
      try {
        if (targetEl.hasPointerCapture(pointerId)) {
          targetEl.releasePointerCapture(pointerId)
        }
      } catch {
        // Ignore if element unmounted or pointer already released
      }
      setDragging(false)
      document.body.style.userSelect = prevUserSelect
      document.body.style.cursor = prevCursor
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', cleanup)
      window.removeEventListener('pointercancel', cleanup)
      window.removeEventListener('blur', cleanup)
      cleanupRef.current = null
      window.dispatchEvent(new Event('resize'))
    }

    cleanupRef.current = cleanup
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', cleanup)
    window.addEventListener('pointercancel', cleanup)
    window.addEventListener('blur', cleanup)
  }

  const isH = direction === 'horizontal'

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 48 : 12
    if (e.key === 'Enter' && onReset) {
      e.preventDefault()
      onReset()
      return
    }
    if (isH && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      e.preventDefault()
      const raw = e.key === 'ArrowRight' ? step : -step
      onResize(invert ? -raw : raw)
      scheduleWindowResize()
    } else if (!isH && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
      e.preventDefault()
      const raw = e.key === 'ArrowDown' ? step : -step
      onResize(invert ? -raw : raw)
      scheduleWindowResize()
    }
  }

  const ariaNow = valueNow !== undefined ? Math.round(valueNow) : measuredPct
  const ariaMin = valueMin !== undefined ? Math.round(valueMin) : 0
  const ariaMax = valueMax !== undefined ? Math.round(valueMax) : 100

  return (
    <div
      ref={sepRef}
      role="separator"
      tabIndex={0}
      aria-orientation={isH ? 'vertical' : 'horizontal'}
      aria-valuenow={ariaNow}
      aria-valuemin={ariaMin}
      aria-valuemax={ariaMax}
      aria-label={title ?? (isH ? '调整左右面板宽度' : '调整上下视口高度')}
      onPointerDown={handlePointerDown}
      onKeyDown={handleKeyDown}
      onDoubleClick={onReset}
      title={
        title ??
        (isH ? '左右拖拽调整面板宽度 · 双击或 Enter 重置默认' : '上下拖拽调整视口高度 · 双击或 Enter 重置默认')
      }
      className={`rf-splitter ${isH ? 'rf-splitter-h' : 'rf-splitter-v'} ${dragging ? 'dragging' : ''} ${className}`}
    >
      <div className="rf-splitter-grip" />
    </div>
  )
}
