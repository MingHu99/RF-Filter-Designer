import { useEffect, useRef, type RefObject } from 'react'

/**
 * Shared LIFO modal Escape stack + Tab focus trap for desktop dialogs/drawers (P1-08 & P1-14).
 * Uses stable refs so parent re-renders never steal input focus or scramble the LIFO stack,
 * respects IME composition, and lets dirty NumericInputs consume the first Escape to revert.
 */
const modalEscapeStack: Array<{ id: symbol; getOnClose: () => (() => void) | undefined }> = []
let globalListenerAttached = false

function handleStackKeyDown(e: KeyboardEvent) {
  if (e.key !== 'Escape' || modalEscapeStack.length === 0) return
  if (e.isComposing || e.keyCode === 229) return
  const active = typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null
  if (active && active.getAttribute('data-numeric-dirty') === 'true') {
    // Let NumericInput handle the first Escape to revert draft text; second Escape closes modal.
    return
  }
  const top = modalEscapeStack[modalEscapeStack.length - 1]
  const closeFn = top?.getOnClose()
  if (!closeFn) return
  e.preventDefault()
  e.stopPropagation()
  e.stopImmediatePropagation()
  closeFn()
}

function ensureGlobalEscapeListener() {
  if (globalListenerAttached || typeof window === 'undefined') return
  window.addEventListener('keydown', handleStackKeyDown, true)
  globalListenerAttached = true
}

const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(', ')

export function hasOpenModalInStack(): boolean {
  return modalEscapeStack.length > 0
}

export function useDialogFocusTrap(
  open: boolean,
  containerRef: RefObject<HTMLElement | null>,
  onClose?: () => void,
  opts?: { initialFocusSelector?: string; closeOnEscape?: boolean },
) {
  const closeOnEscape = opts?.closeOnEscape ?? true
  const initialFocusSelector = opts?.initialFocusSelector
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose
  const hasOnClose = Boolean(onClose)

  useEffect(() => {
    if (!open) return
    const prevFocused =
      typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null
    const id = Symbol('modal')

    if (closeOnEscape && hasOnClose) {
      ensureGlobalEscapeListener()
      modalEscapeStack.push({ id, getOnClose: () => onCloseRef.current })
    }

    const focusTimer = window.setTimeout(() => {
      const root = containerRef.current
      if (!root) return
      if (root.contains(document.activeElement)) return
      const preferred = initialFocusSelector
        ? root.querySelector<HTMLElement>(initialFocusSelector)
        : null
      if (preferred && typeof preferred.focus === 'function') {
        preferred.focus()
        return
      }
      const focusables = Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
        (el) => el.offsetParent !== null || el === document.activeElement,
      )
      if (focusables[0]) {
        focusables[0].focus()
      } else {
        if (!root.hasAttribute('tabindex')) root.setAttribute('tabindex', '-1')
        root.focus()
      }
    }, 0)

    const onKeyDownTrap = (e: KeyboardEvent) => {
      if (e.key !== 'Tab') return
      const root = containerRef.current
      if (!root) return
      const focusables = Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
        (el) => el.offsetParent !== null,
      )
      if (focusables.length === 0) {
        e.preventDefault()
        return
      }
      const first = focusables[0]
      const last = focusables[focusables.length - 1]
      const active = document.activeElement as HTMLElement | null
      if (e.shiftKey) {
        if (!active || active === first || !root.contains(active)) {
          e.preventDefault()
          last.focus()
        }
      } else if (!active || active === last || !root.contains(active)) {
        e.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', onKeyDownTrap)
    return () => {
      window.clearTimeout(focusTimer)
      document.removeEventListener('keydown', onKeyDownTrap)
      const idx = modalEscapeStack.findIndex((entry) => entry.id === id)
      if (idx >= 0) modalEscapeStack.splice(idx, 1)
      if (prevFocused && typeof prevFocused.focus === 'function' && document.contains(prevFocused)) {
        prevFocused.focus()
      }
    }
  }, [open, containerRef, hasOnClose, closeOnEscape, initialFocusSelector])
}
