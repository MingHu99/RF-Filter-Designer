import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  AlertTriangle,
  Bell,
  CheckCircle2,
  Info,
  ShieldAlert,
  Trash2,
  X,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import { type ToastItem, type ToastLevel, useFilterStore } from '../../store/useFilterStore'

function levelStyle(level: ToastLevel): {
  borderColor: string
  accentColor: string
  textColor: string
  Icon: typeof Info
} {
  switch (level) {
    case 'success':
      return {
        borderColor: 'var(--ok-l)',
        accentColor: 'var(--ok)',
        textColor: 'var(--ok-tx)',
        Icon: CheckCircle2,
      }
    case 'warning':
      return {
        borderColor: 'var(--wa-l)',
        accentColor: 'var(--wa)',
        textColor: 'var(--wa-tx)',
        Icon: AlertTriangle,
      }
    case 'error':
      return {
        borderColor: 'var(--er-l)',
        accentColor: 'var(--er)',
        textColor: 'var(--er-tx)',
        Icon: ShieldAlert,
      }
    default:
      return {
        borderColor: 'var(--ac-l)',
        accentColor: 'var(--ac)',
        textColor: 'var(--ac-tx)',
        Icon: Info,
      }
  }
}

function defaultToastDurationMs(level: ToastLevel): number {
  return level === 'error' ? 9500 : level === 'warning' ? 6500 : 4200
}

function formatTime(ts: number): string {
  const d = new Date(ts)
  return d.toTimeString().slice(0, 8)
}

interface ManagedToastTimer {
  remainingMs: number
  startedAt: number | null
  timerId: number | null
  hovered: boolean
  focused: boolean
  paused: boolean
  wasPausedEver: boolean
}

export function ToastStack() {
  const { toasts, notificationsCount, dismissToast } = useFilterStore(
    useShallow((s) => ({
      toasts: s.toasts,
      notificationsCount: s.notifications.length,
      dismissToast: s.dismissToast,
    })),
  )

  const [visibleToasts, setVisibleToasts] = useState<ToastItem[]>([])
  const timersRef = useRef<Map<string, ManagedToastTimer>>(new Map())
  const seenIdsRef = useRef<Set<string>>(new Set())

  const removeToastLocally = useCallback(
    (id: string) => {
      const entry = timersRef.current.get(id)
      if (entry?.timerId !== null && entry?.timerId !== undefined) {
        window.clearTimeout(entry.timerId)
      }
      timersRef.current.delete(id)
      setVisibleToasts((prev) => prev.filter((t) => t.id !== id))
      dismissToast(id)
    },
    [dismissToast],
  )

  const scheduleToastRemoval = useCallback(
    (id: string, delayMs: number) => {
      const entry = timersRef.current.get(id)
      if (!entry) return
      if (entry.timerId !== null) {
        window.clearTimeout(entry.timerId)
      }
      const safeDelay = Math.max(400, delayMs)
      entry.remainingMs = safeDelay
      entry.startedAt = Date.now()
      entry.paused = false
      entry.timerId = window.setTimeout(() => {
        removeToastLocally(id)
      }, safeDelay)
    },
    [removeToastLocally],
  )

  // Clear all held toasts when notification history is explicitly wiped
  useEffect(() => {
    if (notificationsCount === 0 && toasts.length === 0) {
      for (const entry of timersRef.current.values()) {
        if (entry.timerId !== null) window.clearTimeout(entry.timerId)
      }
      timersRef.current.clear()
      setVisibleToasts([])
    }
  }, [notificationsCount, toasts.length])

  // Sync incoming store toasts while preserving hover-paused toasts even if store timeout fires
  useEffect(() => {
    const storeIds = new Set(toasts.map((t) => t.id))
    const newItems: ToastItem[] = []
    for (const item of toasts) {
      if (!seenIdsRef.current.has(item.id)) {
        seenIdsRef.current.add(item.id)
        newItems.push(item)
        const duration = defaultToastDurationMs(item.level)
        timersRef.current.set(item.id, {
          remainingMs: duration,
          startedAt: null,
          timerId: null,
          hovered: false,
          focused: false,
          paused: false,
          wasPausedEver: false,
        })
        scheduleToastRemoval(item.id, duration)
      }
    }

    setVisibleToasts((prev) => {
      const kept = prev.filter((t) => {
        if (storeIds.has(t.id)) return true
        const timer = timersRef.current.get(t.id)
        // Keep hovered or hover-extended toast alive until its resumed local countdown expires
        if (timer && (timer.paused || timer.wasPausedEver)) return true
        if (timer?.timerId !== null && timer?.timerId !== undefined) {
          window.clearTimeout(timer.timerId)
        }
        timersRef.current.delete(t.id)
        return false
      })
      if (newItems.length === 0 && kept.length === prev.length) return prev
      const merged = [...kept, ...newItems]
      return merged.slice(-4)
    })
  }, [toasts, scheduleToastRemoval])

  useEffect(() => {
    return () => {
      for (const entry of timersRef.current.values()) {
        if (entry.timerId !== null) window.clearTimeout(entry.timerId)
      }
      timersRef.current.clear()
    }
  }, [])

  const setToastHoldState = useCallback(
    (id: string, kind: 'hovered' | 'focused', active: boolean) => {
      const entry = timersRef.current.get(id)
      if (!entry) return
      entry[kind] = active
      const shouldPause = entry.hovered || entry.focused
      if (shouldPause && !entry.paused) {
        if (entry.timerId !== null) {
          window.clearTimeout(entry.timerId)
          entry.timerId = null
        }
        if (entry.startedAt !== null) {
          const elapsed = Date.now() - entry.startedAt
          entry.remainingMs = Math.max(1800, entry.remainingMs - elapsed)
          entry.startedAt = null
        }
        entry.paused = true
        entry.wasPausedEver = true
      } else if (!shouldPause && entry.paused) {
        scheduleToastRemoval(id, Math.max(1800, entry.remainingMs))
      }
    },
    [scheduleToastRemoval],
  )

  if (visibleToasts.length === 0) return null

  return (
    <div
      aria-live="polite"
      className="fixed bottom-14 right-3 z-[80] flex flex-col gap-2 w-[340px] max-w-[calc(100vw-24px)] pointer-events-none"
    >
      {visibleToasts.slice(-4).map((t) => {
        const st = levelStyle(t.level)
        const Icon = st.Icon
        return (
          <div
            key={t.id}
            onMouseEnter={() => setToastHoldState(t.id, 'hovered', true)}
            onMouseLeave={() => setToastHoldState(t.id, 'hovered', false)}
            onFocus={() => setToastHoldState(t.id, 'focused', true)}
            onBlur={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                setToastHoldState(t.id, 'focused', false)
              }
            }}
            className="pointer-events-auto rounded-lg px-3 py-2 backdrop-blur-sm flex items-start gap-2 text-xs"
            style={{
              background: 'var(--s3)',
              border: `1px solid ${st.borderColor}`,
              borderLeft: `3px solid ${st.accentColor}`,
              boxShadow: 'var(--shadow-lg)',
            }}
          >
            <Icon className="w-4 h-4 shrink-0 mt-0.5" style={{ color: st.accentColor }} />
            <div className="flex-1 min-w-0">
              <div className="font-medium leading-snug break-words" style={{ color: st.textColor }}>
                {t.message}
              </div>
              {t.detail && (
                <div className="mt-0.5 text-[11px] leading-snug break-words" style={{ color: 'var(--t2)' }}>
                  {t.detail}
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={() => removeToastLocally(t.id)}
              className="rf-btn icon sm ghost shrink-0"
              aria-label="关闭提示"
              title="关闭提示"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )
      })}
    </div>
  )
}

export function NotificationBell() {
  const {
    notifications,
    notifSeq,
    lastSeenNotifSeq,
    error,
    clearNotifications,
    markNotificationsSeen,
    clearError,
  } = useFilterStore(
    useShallow((s) => ({
      notifications: s.notifications,
      notifSeq: s.notifSeq,
      lastSeenNotifSeq: s.lastSeenNotifSeq,
      error: s.error,
      clearNotifications: s.clearNotifications,
      markNotificationsSeen: s.markNotificationsSeen,
      clearError: s.clearError,
    })),
  )
  const [open, setOpen] = useState(false)
  const [pos, setPos] = useState<{ top: number; right: number } | null>(null)
  const triggerRef = useRef<HTMLButtonElement | null>(null)
  const dropdownRef = useRef<HTMLDivElement | null>(null)

  const handleClose = useCallback(() => setOpen(false), [])
  useDialogFocusTrap(open, dropdownRef, handleClose)

  const unread = Math.max(0, notifSeq - lastSeenNotifSeq)
  const unreadItems =
    unread > 0 ? notifications.slice(-Math.min(unread, notifications.length)) : []
  const hasError = Boolean(error) || unreadItems.some((n) => n.level === 'error')

  const updatePosition = useCallback(() => {
    const el = triggerRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    setPos({
      top: Math.round(rect.bottom + 6),
      right: Math.max(8, Math.round(window.innerWidth - rect.right)),
    })
  }, [])

  useEffect(() => {
    if (!open) return
    markNotificationsSeen()
    updatePosition()
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node
      if (
        (triggerRef.current && triggerRef.current.contains(target)) ||
        (dropdownRef.current && dropdownRef.current.contains(target))
      ) {
        return
      }
      setOpen(false)
    }
    window.addEventListener('mousedown', onDown)
    window.addEventListener('resize', updatePosition)
    window.addEventListener('scroll', updatePosition, true)
    return () => {
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('resize', updatePosition)
      window.removeEventListener('scroll', updatePosition, true)
    }
  }, [open, notifSeq, markNotificationsSeen, updatePosition])

  return (
    <div className="relative">
      <button
        ref={triggerRef}
        type="button"
        onClick={() => {
          if (!open) updatePosition()
          setOpen((v) => !v)
        }}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label="通知中心"
        title="通知中心（全局错误、警告与同步记录）"
        className={`rf-btn icon relative ${hasError && unread > 0 ? 'danger' : ''}`}
        style={
          hasError && unread > 0
            ? { background: 'var(--er-s)', borderColor: 'var(--er-l)', color: 'var(--er-tx)' }
            : undefined
        }
      >
        <Bell className="w-3.5 h-3.5" />
        {unread > 0 && (
          <span
            className="absolute -top-1 -right-1 min-w-[14px] h-[14px] px-0.5 rounded-full text-[9px] font-mono font-bold flex items-center justify-center"
            style={{
              background: hasError ? 'var(--er)' : 'var(--ac)',
              color: 'var(--pri-tx)',
            }}
          >
            {unread > 9 ? '9+' : unread}
          </span>
        )}
      </button>

      {open &&
        pos &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={dropdownRef}
            role="dialog"
            aria-label="通知中心"
            className="rf-glass-pop fixed w-[340px] max-w-[calc(100vw-16px)] rounded-lg z-[60] overflow-hidden text-xs"
            style={{
              top: pos.top,
              right: pos.right,
              background: 'var(--s2)',
              border: '1px solid var(--ln3)',
              boxShadow: 'var(--shadow-lg)',
            }}
          >
            <div
              className="px-3 py-2 flex items-center justify-between"
              style={{ background: 'var(--s3)', borderBottom: '1px solid var(--ln)' }}
            >
              <span className="font-semibold" style={{ color: 'var(--t0)' }}>
                通知中心 ({notifications.length})
              </span>
              <div className="flex items-center gap-2">
                {error && (
                  <button
                    type="button"
                    onClick={clearError}
                    className="text-[11px] cursor-pointer hover:underline"
                    style={{ color: 'var(--er-tx)' }}
                  >
                    清除错误
                  </button>
                )}
                {notifications.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      clearNotifications()
                    }}
                    className="inline-flex items-center gap-1 text-[11px] cursor-pointer hover:underline"
                    style={{ color: 'var(--t2)' }}
                  >
                    <Trash2 className="w-3 h-3" /> 清空
                  </button>
                )}
              </div>
            </div>

            <div className="max-h-[300px] overflow-y-auto">
              {notifications.length === 0 ? (
                <div className="px-4 py-6 text-center text-[11px]" style={{ color: 'var(--t3)' }}>
                  暂无系统通知与异常记录
                </div>
              ) : (
                [...notifications].reverse().map((item: ToastItem) => {
                  const st = levelStyle(item.level)
                  const Icon = st.Icon
                  return (
                    <div
                      key={item.id}
                      className="px-3 py-2 flex items-start gap-2 rf-hover-row"
                      style={{ borderBottom: '1px solid var(--ln)' }}
                    >
                      <Icon className="w-3.5 h-3.5 shrink-0 mt-0.5" style={{ color: st.accentColor }} />
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium break-words" style={{ color: st.textColor }}>
                            {item.message}
                          </span>
                          <span className="text-[10px] font-mono shrink-0" style={{ color: 'var(--t3)' }}>
                            {formatTime(item.ts)}
                          </span>
                        </div>
                        {item.detail && (
                          <div className="text-[11px] mt-0.5 break-words" style={{ color: 'var(--t2)' }}>
                            {item.detail}
                          </div>
                        )}
                      </div>
                    </div>
                  )
                })
              )}
            </div>
          </div>,
          document.body,
        )}
    </div>
  )
}
