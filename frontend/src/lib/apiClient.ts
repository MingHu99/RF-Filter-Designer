/** Unified ApiEnvelope fetch client with safe JSON parsing, timeout, and AbortSignal composition. */

export class ApiHttpError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiHttpError'
    this.status = status
  }
}

export interface ApiEnvelopeResponse<T = unknown> {
  ok?: boolean
  data?: T
  detail?: unknown
  error?: string
  diagnostics?: {
    iterations?: number
    residual?: number
    elapsed_ms?: number
    warnings?: string[]
  }
}

export interface ApiRequestOptions {
  signal?: AbortSignal
  timeoutMs?: number
  fallbackError?: string
}

const DEFAULT_TIMEOUT_MS = 60_000

/** Format FastAPI/Pydantic 422 arrays, structured error objects, or strings into concise readable text. */
export function formatErrorDetail(raw: unknown, fallback: string = '请求失败'): string {
  if (typeof raw === 'string') {
    const trimmed = raw.trim()
    return trimmed || fallback
  }
  if (Array.isArray(raw)) {
    const parts = raw
      .map((item) => {
        if (typeof item === 'string') return item.trim()
        if (item && typeof item === 'object') {
          const r = item as Record<string, unknown>
          const locArr = Array.isArray(r.loc)
            ? r.loc.filter((seg) => seg !== 'body' && seg !== 'query' && seg !== 'path').map(String)
            : []
          const msg =
            typeof r.msg === 'string'
              ? r.msg
              : typeof r.message === 'string'
                ? r.message
                : typeof r.detail === 'string'
                  ? r.detail
                  : ''
          if (locArr.length > 0 && msg) return `${locArr.join('.')}: ${msg}`
          if (msg) return msg
        }
        return ''
      })
      .filter(Boolean)
    if (parts.length > 0) return parts.slice(0, 4).join('；')
  }
  if (raw && typeof raw === 'object') {
    const rec = raw as Record<string, unknown>
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message.trim()
    if (typeof rec.msg === 'string' && rec.msg.trim()) return rec.msg.trim()
    if (rec.detail !== undefined && rec.detail !== null && rec.detail !== raw) {
      return formatErrorDetail(rec.detail, fallback)
    }
    if (typeof rec.error === 'string' && rec.error.trim()) return rec.error.trim()
  }
  return fallback
}

export function extractApiError(env: unknown, fallback: string): string {
  if (env && typeof env === 'object') {
    const rec = env as Record<string, unknown>
    if (rec.detail !== undefined && rec.detail !== null) {
      return formatErrorDetail(rec.detail, fallback)
    }
    if (typeof rec.error === 'string' && rec.error.trim()) return rec.error.trim()
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message.trim()
  } else if (typeof env === 'string' && env.trim()) {
    return env.trim()
  }
  return fallback
}

function createTimedSignal(
  externalSignal?: AbortSignal,
  timeoutMs: number = DEFAULT_TIMEOUT_MS,
): { signal: AbortSignal; cleanup: () => void; didTimeout: () => boolean } {
  const controller = new AbortController()
  let timedOut = false

  const onExternalAbort = () => {
    controller.abort(externalSignal?.reason)
  }

  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort(externalSignal.reason)
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true })
    }
  }

  const timer =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true
          controller.abort(new Error(`请求超时 (${Math.round(timeoutMs / 1000)}s)`))
        }, timeoutMs)
      : null

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      if (timer !== null) clearTimeout(timer)
      if (externalSignal) {
        externalSignal.removeEventListener('abort', onExternalAbort)
      }
    },
  }
}

async function parseJsonSafe<T>(res: Response): Promise<{ parsed: T | null; rawText: string }> {
  const rawText = await res.text()
  if (!rawText.trim()) return { parsed: null, rawText }
  try {
    return { parsed: JSON.parse(rawText) as T, rawText }
  } catch {
    return { parsed: null, rawText }
  }
}

async function requestJsonEnvelope<T = unknown>(
  url: string,
  init: RequestInit,
  opts?: ApiRequestOptions,
): Promise<{ data: T; envelope: ApiEnvelopeResponse<T> }> {
  const timed = createTimedSignal(opts?.signal, opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS)
  try {
    const res = await fetch(url, { ...init, signal: timed.signal })
    const { parsed, rawText } = await parseJsonSafe<ApiEnvelopeResponse<T>>(res)
    if (!parsed) {
      const snippet = rawText.replace(/\s+/g, ' ').trim().slice(0, 160)
      const fallback = opts?.fallbackError ?? `Request failed (HTTP ${res.status})`
      throw new ApiHttpError(
        snippet ? `${fallback}: ${snippet}` : `${fallback} (HTTP ${res.status})`,
        res.status,
      )
    }
    if (!res.ok || !parsed.ok) {
      throw new ApiHttpError(
        extractApiError(parsed, opts?.fallbackError ?? `Request failed (HTTP ${res.status})`),
        res.status,
      )
    }
    return { data: parsed.data as T, envelope: parsed }
  } catch (err) {
    if (timed.didTimeout()) {
      const secs = Math.round((opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS) / 1000)
      throw new Error(`${opts?.fallbackError ?? '请求'}超时 (${secs}s)`)
    }
    throw err
  } finally {
    timed.cleanup()
  }
}

export async function postJsonEnvelope<T = unknown>(
  url: string,
  body: unknown,
  opts?: ApiRequestOptions,
): Promise<{ data: T; envelope: ApiEnvelopeResponse<T> }> {
  return requestJsonEnvelope<T>(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
    opts,
  )
}

export async function getJsonEnvelope<T = unknown>(
  url: string,
  opts?: ApiRequestOptions,
): Promise<{ data: T; envelope: ApiEnvelopeResponse<T> }> {
  return requestJsonEnvelope<T>(url, { method: 'GET' }, opts)
}

export async function deleteJsonEnvelope<T = unknown>(
  url: string,
  opts?: ApiRequestOptions,
): Promise<{ data: T; envelope: ApiEnvelopeResponse<T> }> {
  return requestJsonEnvelope<T>(url, { method: 'DELETE' }, opts)
}

export async function fetchBlob(
  url: string,
  opts?: ApiRequestOptions,
): Promise<Blob> {
  const timed = createTimedSignal(opts?.signal, opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS)
  try {
    const res = await fetch(url, { method: 'GET', signal: timed.signal })
    if (!res.ok) {
      const { parsed, rawText } = await parseJsonSafe<ApiEnvelopeResponse<unknown>>(res)
      const fallback = opts?.fallbackError ?? `下载失败 (HTTP ${res.status})`
      if (parsed) {
        throw new Error(extractApiError(parsed, fallback))
      }
      const snippet = rawText.replace(/\s+/g, ' ').trim().slice(0, 160)
      throw new Error(snippet ? `${fallback}: ${snippet}` : fallback)
    }
    return await res.blob()
  } catch (err) {
    if (timed.didTimeout()) {
      const secs = Math.round((opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS) / 1000)
      throw new Error(`${opts?.fallbackError ?? '下载'}超时 (${secs}s)`)
    }
    throw err
  } finally {
    timed.cleanup()
  }
}

export async function postForBlob(
  url: string,
  body: unknown,
  opts?: ApiRequestOptions,
): Promise<Blob> {
  const timed = createTimedSignal(opts?.signal, opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS)
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: timed.signal,
    })
    if (!res.ok) {
      const { parsed, rawText } = await parseJsonSafe<ApiEnvelopeResponse<unknown>>(res)
      const fallback = opts?.fallbackError ?? `打包导出失败 (HTTP ${res.status})`
      if (parsed) {
        throw new Error(extractApiError(parsed, fallback))
      }
      const snippet = rawText.replace(/\s+/g, ' ').trim().slice(0, 160)
      throw new Error(snippet ? `${fallback}: ${snippet}` : fallback)
    }
    return await res.blob()
  } catch (err) {
    if (timed.didTimeout()) {
      const secs = Math.round((opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS) / 1000)
      throw new Error(`${opts?.fallbackError ?? '打包导出'}超时 (${secs}s)`)
    }
    throw err
  } finally {
    timed.cleanup()
  }
}

export async function postForText(
  url: string,
  body: unknown,
  opts?: ApiRequestOptions,
): Promise<string> {
  const timed = createTimedSignal(opts?.signal, opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS)
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: timed.signal,
    })
    const text = await res.text()
    if (!res.ok) {
      let msg = opts?.fallbackError ?? `Request failed (HTTP ${res.status})`
      try {
        msg = extractApiError(JSON.parse(text), msg)
      } catch {
        if (text.trim()) msg = `${msg}: ${text.trim().slice(0, 160)}`
      }
      throw new Error(msg)
    }
    return text
  } catch (err) {
    if (timed.didTimeout()) {
      const secs = Math.round((opts?.timeoutMs ?? DEFAULT_TIMEOUT_MS) / 1000)
      throw new Error(`${opts?.fallbackError ?? '导出'}超时 (${secs}s)`)
    }
    throw err
  } finally {
    timed.cleanup()
  }
}
