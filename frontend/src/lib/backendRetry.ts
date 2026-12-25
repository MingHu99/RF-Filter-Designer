/**
 * Bounded exponential-backoff retry for initial backend health + benchmark handshake.
 * Prevents cold-start race conditions in Tauri desktop or slow uvicorn startups.
 */

export interface BackendRetryOptions {
  maxAttempts?: number
  initialDelayMs?: number
  maxDelayMs?: number
  sleep?: (ms: number) => Promise<void>
}

export interface BackendHandshakeResult {
  health: unknown | null
  benchmarks: unknown | null
  attempts: number
}

const defaultSleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms))

export async function waitForBackendHealth(
  fetchImpl: typeof fetch = fetch,
  opts: BackendRetryOptions = {},
): Promise<BackendHandshakeResult> {
  const maxAttempts = Math.max(1, opts.maxAttempts ?? 8)
  const initialDelayMs = Math.max(10, opts.initialDelayMs ?? 250)
  const maxDelayMs = Math.max(initialDelayMs, opts.maxDelayMs ?? 1500)
  const sleep = opts.sleep ?? defaultSleep

  let lastErr: unknown = null
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      const hRes = await fetchImpl('/api/health')
      if (hRes.ok) {
        const health = await hRes.json()
        let benchmarks: unknown | null = null
        try {
          const bRes = await fetchImpl('/api/benchmarks')
          if (bRes.ok) {
            benchmarks = await bRes.json()
          }
        } catch {
          benchmarks = null
        }
        return { health, benchmarks, attempts: attempt }
      }
      lastErr = new Error(`/api/health returned HTTP ${hRes.status}`)
    } catch (err) {
      lastErr = err
    }

    if (attempt < maxAttempts) {
      const delayMs = Math.min(maxDelayMs, Math.round(initialDelayMs * 1.6 ** (attempt - 1)))
      await sleep(delayMs)
    }
  }

  throw lastErr instanceof Error
    ? lastErr
    : new Error('Backend health probe failed after maximum retry attempts')
}
