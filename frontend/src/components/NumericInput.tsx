import { useEffect, useRef, useState } from 'react'

export interface NumericInputProps {
  value: number
  onChange: (nextValue: number) => void
  min?: number
  max?: number
  step?: number
  integer?: boolean
  precision?: number
  placeholder?: string
  title?: string
  disabled?: boolean
  className?: string
  /** Render borderless/transparent inside composite wrappers like ScrubNumericField (.rf-snf-box) */
  bare?: boolean
  /** Optional alignment override; defaults to left unless className includes text-right */
  selectAllOnFocus?: boolean
  /** Keep draft synced with external `value` even while focused (e.g., label scrubbing) */
  syncWhileFocused?: boolean
}

function inferStepPrecision(step: number): number {
  if (!Number.isFinite(step) || step <= 0) return 2
  const s = String(step).toLowerCase()
  const expMatch = s.match(/e-(\d+)$/)
  if (expMatch) {
    const mantissaDec = (s.split('e')[0].split('.')[1] ?? '').length
    return Math.min(8, Number(expMatch[1]) + mantissaDec)
  }
  const dec = s.split('.')[1]?.length ?? 0
  return Math.min(8, Math.max(2, dec))
}

function resolveSnfWidth(inputWidthClass?: string): string | undefined {
  if (!inputWidthClass) return undefined
  const arb = inputWidthClass.match(/\bw-\[([^\]]+)\]/)
  if (arb) return arb[1]
  const scale = inputWidthClass.match(/\bw-(\d+(?:\.\d+)?)\b/)
  if (scale) return `${Number(scale[1]) * 4}px`
  return undefined
}

function formatNum(v: number, integer?: boolean, precision?: number): string {
  if (!Number.isFinite(v)) return ''
  if (integer) return String(Math.round(v))
  if (precision !== undefined) return String(Number(v.toFixed(precision)))
  return String(v)
}

function clampAndRound(
  raw: number,
  min?: number,
  max?: number,
  integer?: boolean,
  precision?: number,
): number {
  let out = raw
  if (min !== undefined && out < min) out = min
  if (max !== undefined && out > max) out = max
  if (integer) out = Math.round(out)
  else if (precision !== undefined) out = Number(out.toFixed(precision))
  return out
}

/**
 * Clearable draft-based numeric input:
 * - Can be completely cleared while typing without snapping back or leaving a stuck leading digit.
 * - Commits on Enter or blur with clamping; empty/invalid input safely reverts on blur.
 * - Escape always reverts without committing (guarded against immediate blur race).
 * - ArrowUp / ArrowDown step the value (Shift x10, Alt x0.1).
 */
export function NumericInput({
  value,
  onChange,
  min,
  max,
  step = 1,
  integer = false,
  precision,
  placeholder,
  title,
  disabled = false,
  className = '',
  bare = false,
  selectAllOnFocus = false,
  syncWhileFocused = false,
}: NumericInputProps) {
  const formatted = formatNum(value, integer, precision)
  const [draft, setDraft] = useState<string>(formatted)
  const [focused, setFocused] = useState(false)
  const skipBlurCommitRef = useRef(false)

  useEffect(() => {
    if (!focused || disabled || syncWhileFocused) {
      setDraft(formatted)
      if (disabled && focused) setFocused(false)
    }
  }, [formatted, focused, disabled, syncWhileFocused])

  const commitDraft = (text: string) => {
    const trimmed = text.trim()
    if (trimmed === '') {
      setDraft(formatted)
      return
    }
    const parsed = Number(trimmed)
    if (!Number.isFinite(parsed)) {
      setDraft(formatted)
      return
    }
    const nextVal = clampAndRound(parsed, min, max, integer, precision)
    setDraft(formatNum(nextVal, integer, precision))
    if (Math.abs(nextVal - value) > 1e-12) {
      onChange(nextVal)
    }
  }

  // Compute live validation border accent while focused (V7 semantic tokens)
  const trimmed = draft.trim()
  const isIntermediateNumericDraft =
    trimmed === '-' ||
    trimmed === '+' ||
    trimmed === '.' ||
    trimmed === '-.' ||
    trimmed === '+.' ||
    /^[+-]?(?:\d+\.?\d*|\.\d+)[eE][+-]?$/.test(trimmed)
  let focusBorder: string | undefined
  let focusDashed = false
  let validityState: 'ok' | 'warn' | 'error' = 'ok'
  if (focused) {
    if (trimmed === '') {
      focusBorder = 'var(--ln3)'
      focusDashed = true
    } else if (isIntermediateNumericDraft) {
      focusBorder = 'var(--ac)'
    } else {
      const parsed = Number(trimmed)
      if (!Number.isFinite(parsed)) {
        focusBorder = 'var(--er)'
        validityState = 'error'
      } else if (
        (min !== undefined && parsed < min) ||
        (max !== undefined && parsed > max)
      ) {
        focusBorder = 'var(--wa)'
        validityState = 'warn'
      } else {
        focusBorder = 'var(--ac)'
      }
    }
  }

  const hasRfInp = /\brf-inp\b/.test(className)
  const hasCustomSurface = bare || hasRfInp || /\bbg-/.test(className)
  const defaultClasses = bare
    ? 'tabular-nums focus:outline-none border-0 bg-transparent shadow-none'
    : hasRfInp
      ? 'tabular-nums focus:outline-none transition-[border-color,box-shadow]'
      : [
          /\bh-|\bpy-/.test(className) ? '' : 'h-[24px]',
          /\brounded/.test(className) ? '' : 'rounded-[5px]',
          /\bborder\b/.test(className) ? '' : 'border',
          /\bpx-/.test(className) ? '' : 'px-1.5',
          /\bfont-/.test(className) ? '' : 'font-mono',
          /\btext-(?:\[|xs|sm|base)/.test(className) ? '' : 'text-[11px]',
          'tabular-nums focus:outline-none transition-[border-color,box-shadow]',
        ]
          .filter(Boolean)
          .join(' ')

  const isDirtyDraft = focused && draft !== formatted

  return (
    <input
      type="text"
      inputMode="decimal"
      data-numeric-input="true"
      data-numeric-dirty={isDirtyDraft ? 'true' : 'false'}
      data-validity={validityState}
      disabled={disabled}
      placeholder={placeholder}
      title={title}
      value={draft}
      style={
        bare
          ? undefined
          : {
              ...(hasCustomSurface
                ? {}
                : {
                    background: 'var(--s0)',
                    borderColor: 'var(--ln2)',
                    color: 'var(--t0)',
                  }),
              ...(focusBorder
                ? {
                    borderColor: focusBorder,
                    borderStyle: focusDashed ? 'dashed' : 'solid',
                    boxShadow: '0 0 0 2px var(--ac-s)',
                  }
                : {}),
            }
      }
      onFocus={(e) => {
        setFocused(true)
        if (selectAllOnFocus) {
          e.currentTarget.select()
        }
      }}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => {
        setFocused(false)
        if (skipBlurCommitRef.current) {
          skipBlurCommitRef.current = false
          return
        }
        commitDraft(draft)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') {
          e.preventDefault()
          commitDraft(draft)
          skipBlurCommitRef.current = true
          e.currentTarget.blur()
          return
        }
        if (e.key === 'Escape') {
          e.preventDefault()
          e.stopPropagation()
          skipBlurCommitRef.current = true
          setFocused(false)
          setDraft(formatted)
          e.currentTarget.blur()
          return
        }
        if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
          e.preventDefault()
          const dir = e.key === 'ArrowUp' ? 1 : -1
          const mult = e.shiftKey ? 10 : e.altKey ? 0.1 : 1
          const parsed = trimmed === '' ? value : Number(trimmed)
          const base = Number.isFinite(parsed) ? parsed : value
          const delta = step * mult * dir
          const nextRaw = base + delta
          const nextPrecision =
            precision ?? (integer ? 0 : Math.min(8, inferStepPrecision(step) + (e.altKey ? 1 : 0)))
          const nextVal = clampAndRound(nextRaw, min, max, integer, nextPrecision)
          setDraft(formatNum(nextVal, integer, nextPrecision))
          if (Math.abs(nextVal - value) > 1e-12) {
            onChange(nextVal)
          }
        }
      }}
      className={`${defaultClasses} ${className}`}
    />
  )
}

export interface ScrubNumericFieldProps extends NumericInputProps {
  label: string
  unit?: string
  baseline?: number
  inputWidthClass?: string
}

/**
 * V5.1 Scrubbable Precision Field:
 * - Drag label horizontally (ew-resize) to continuously scrub value (Shift x5, Alt x0.1).
 * - Displays automatic cyan Δ badge whenever current value deviates from baseline.
 */
export function ScrubNumericField({
  label,
  unit,
  baseline,
  inputWidthClass = 'w-20',
  value,
  onChange,
  min,
  max,
  step = 0.1,
  integer = false,
  precision = 2,
  disabled = false,
  className = '',
  title,
  ...rest
}: ScrubNumericFieldProps) {
  const [dragging, setDragging] = useState(false)
  const fieldRef = useRef<HTMLDivElement | null>(null)
  const cleanupRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    return () => {
      cleanupRef.current?.()
    }
  }, [])

  const handleLabelPointerDown = (e: React.PointerEvent<HTMLSpanElement>) => {
    if (disabled || e.button !== 0) return

    // Flush and blur any focused input inside this scrub field BEFORE preventDefault(),
    // so an older draft can never stay focused and revert the scrubbed value on later blur.
    let initialVal = value
    const activeEl = typeof document !== 'undefined' ? document.activeElement : null
    if (activeEl instanceof HTMLInputElement && fieldRef.current?.contains(activeEl)) {
      const trimmedInput = activeEl.value.trim()
      if (trimmedInput !== '') {
        const parsedInput = Number(trimmedInput)
        if (Number.isFinite(parsedInput)) {
          initialVal = clampAndRound(parsedInput, min, max, integer, precision)
        }
      }
      activeEl.blur()
    } else if (activeEl instanceof HTMLElement && fieldRef.current?.contains(activeEl)) {
      activeEl.blur()
    }

    e.preventDefault()
    cleanupRef.current?.()
    const PIXELS_PER_TICK = 4
    let lastTickX = e.clientX
    let lastVal = initialVal
    setDragging(true)

    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - lastTickX
      const deltaTicks = Math.trunc(dx / PIXELS_PER_TICK)
      if (deltaTicks === 0) return
      lastTickX += deltaTicks * PIXELS_PER_TICK
      const mult = ev.shiftKey ? 5 : ev.altKey && !integer ? 0.1 : 1
      const effPrec = integer
        ? 0
        : Math.min(6, Math.max(precision, ev.altKey ? precision + 1 : precision))
      const next = clampAndRound(lastVal + deltaTicks * step * mult, min, max, integer, effPrec)
      if (Math.abs(next - lastVal) > 1e-12) {
        lastVal = next
        onChange(next)
      }
    }
    const cleanup = () => {
      setDragging(false)
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', cleanup)
      window.removeEventListener('pointercancel', cleanup)
      window.removeEventListener('blur', cleanup)
      cleanupRef.current = null
    }
    cleanupRef.current = cleanup
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', cleanup)
    window.addEventListener('pointercancel', cleanup)
    window.addEventListener('blur', cleanup)
  }

  const delta = baseline !== undefined && Number.isFinite(baseline) ? value - baseline : 0
  const showDelta = baseline !== undefined && Math.abs(delta) > Math.max(1e-4, step * 0.05)
  const deltaHint = showDelta
    ? ` · 相对基准 ${baseline} 偏移 ${delta > 0 ? '+' : ''}${formatNum(delta, integer, Math.min(precision, 2))}`
    : ''
  const snfWidth = resolveSnfWidth(inputWidthClass)
  const snfStyle = snfWidth
    ? ({ '--snf-inp-w': snfWidth } as React.CSSProperties)
    : undefined
  // Prevent double-nested input borders/heights if callers pass input utility classes to ScrubNumericField
  const FORBIDDEN_SNF_CLASS_RE =
    /^(?:rf-inp|rf-input|border(?:-[a-z0-9[\]-]+)?|rounded(?:-[a-z0-9[\]-]+)?|bg-(?:[a-z0-9[\]/-]+)|h-\[?[0-9a-z.]+\]?)$/
  const wrapperClass = className
    .split(/\s+/)
    .filter((tok) => tok && !FORBIDDEN_SNF_CLASS_RE.test(tok))
    .join(' ')

  return (
    <div
      ref={fieldRef}
      className={`rf-snf ${wrapperClass}`.trim()}
      style={snfStyle}
      title={`${title ?? `左右拖拽「${label}」连续微调 (Shift×5 · Alt×0.1)`}${deltaHint}`}
    >
      <span
        onPointerDown={handleLabelPointerDown}
        className={`rf-nf-lab ${dragging ? 'dragging' : ''}`}
      >
        <span className="truncate">{label}</span>
        <span className="text-[9px] opacity-40 shrink-0">⇔</span>
      </span>
      <div className={`rf-snf-box ${disabled ? 'is-disabled' : ''}`}>
        <NumericInput
          {...rest}
          value={value}
          onChange={onChange}
          min={min}
          max={max}
          step={step}
          integer={integer}
          precision={precision}
          disabled={disabled}
          bare
          syncWhileFocused={dragging}
          className="text-right"
        />
        {unit && <span className="rf-snf-unit">{unit}</span>}
      </div>
    </div>
  )
}

