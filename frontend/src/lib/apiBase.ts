/**
 * Runtime API/WebSocket base URL resolver for Vite dev vs bundled Tauri v2 desktop app.
 *
 * - In Vite dev (`http://localhost:5173`), relative `/api/...` uses the Vite proxy.
 * - In Tauri production (`tauri://localhost` or `https://tauri.localhost`), routes
 *   `/api/...` and `/ws/...` directly to the supervised local Python backend `127.0.0.1:8000`.
 */

const DEFAULT_LOCAL_BACKEND_HTTP = 'http://127.0.0.1:8000'
const DEFAULT_LOCAL_BACKEND_WS = 'ws://127.0.0.1:8000'

let runtimeTauriBaseUrl: string | null = null
let runtimeTauriApiToken: string | null = null
let tauriConfigPromise: Promise<{ baseUrl: string; apiToken: string | null }> | null = null

export function isTauriRuntime(): boolean {
  if (typeof window === 'undefined') return false
  return (
    '__TAURI_INTERNALS__' in window ||
    window.location.protocol === 'tauri:' ||
    window.location.hostname === 'tauri.localhost'
  )
}

export function getApiBaseUrl(): string {
  const env = (import.meta as unknown as { env?: Record<string, string | undefined> }).env
  const configured = env?.VITE_API_BASE_URL
  if (configured && configured.trim()) {
    return configured.trim().replace(/\/+$/, '')
  }
  if (!isTauriRuntime()) return ''
  return runtimeTauriBaseUrl ?? DEFAULT_LOCAL_BACKEND_HTTP
}

export function getApiAuthToken(): string | null {
  return runtimeTauriApiToken
}

export function getWsBaseUrl(): string {
  const apiBase = getApiBaseUrl()
  if (apiBase) {
    return apiBase.replace(/^http/i, 'ws')
  }
  if (typeof window === 'undefined') return DEFAULT_LOCAL_BACKEND_WS
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}`
}

export function getWsTuneUrl(): string {
  const base = `${getWsBaseUrl()}/ws/tune`
  if (runtimeTauriApiToken) {
    return `${base}?token=${encodeURIComponent(runtimeTauriApiToken)}`
  }
  return base
}

export function invalidateTauriBackendConfig(): void {
  runtimeTauriBaseUrl = null
  runtimeTauriApiToken = null
  tauriConfigPromise = null
}

export async function refreshTauriBackendConfig(): Promise<{ baseUrl: string; apiToken: string | null }> {
  invalidateTauriBackendConfig()
  return ensureTauriApiReady()
}

export async function ensureTauriApiReady(): Promise<{ baseUrl: string; apiToken: string | null }> {
  if (!isTauriRuntime()) {
    return { baseUrl: getApiBaseUrl(), apiToken: null }
  }
  if (runtimeTauriBaseUrl) {
    return { baseUrl: runtimeTauriBaseUrl, apiToken: runtimeTauriApiToken }
  }
  if (!tauriConfigPromise) {
    tauriConfigPromise = fetchTauriBackendStatus()
      .then((status) => {
        if (!status?.base_url) {
          tauriConfigPromise = null
          return { baseUrl: DEFAULT_LOCAL_BACKEND_HTTP, apiToken: null }
        }
        runtimeTauriBaseUrl = status.base_url.replace(/\/+$/, '')
        runtimeTauriApiToken = status.api_token ?? null
        return { baseUrl: runtimeTauriBaseUrl, apiToken: runtimeTauriApiToken }
      })
      .catch(() => {
        tauriConfigPromise = null
        return { baseUrl: DEFAULT_LOCAL_BACKEND_HTTP, apiToken: null }
      })
  }
  return tauriConfigPromise
}

let interceptorInstalled = false

export function installApiFetchInterceptor(): void {
  if (interceptorInstalled || typeof window === 'undefined') return
  interceptorInstalled = true
  const initialBase = getApiBaseUrl()
  if (!initialBase) return

  const nativeFetch = window.fetch.bind(window)
  const useDynamicTauri = isTauriRuntime()
  if (useDynamicTauri) {
    void ensureTauriApiReady()
  }

  window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
    const rewriteWithCfg = (baseUrl: string, apiToken: string | null) => {
      let nextInit = init
      if (apiToken) {
        const headers = new Headers(init?.headers)
        if (!headers.has('X-RF-Auth')) {
          headers.set('X-RF-Auth', apiToken)
        }
        nextInit = { ...init, headers }
      }
      if (typeof input === 'string' && input.startsWith('/api/')) {
        return nativeFetch(`${baseUrl}${input}`, nextInit)
      }
      if (input instanceof URL && input.pathname.startsWith('/api/') && input.origin === window.location.origin) {
        return nativeFetch(`${baseUrl}${input.pathname}${input.search}`, nextInit)
      }
      return nativeFetch(input, init)
    }

    const isApiReq =
      (typeof input === 'string' && input.startsWith('/api/')) ||
      (input instanceof URL && input.pathname.startsWith('/api/') && input.origin === window.location.origin)

    if (useDynamicTauri && isApiReq && !runtimeTauriBaseUrl) {
      return ensureTauriApiReady().then((cfg) => rewriteWithCfg(cfg.baseUrl, cfg.apiToken))
    }
    if (isApiReq) {
      const reqPromise = rewriteWithCfg(getApiBaseUrl() || initialBase, runtimeTauriApiToken)
      if (!useDynamicTauri) return reqPromise
      return reqPromise.catch((err) => {
        // Invalidate cached Tauri sidecar port/token on network failure so next retry picks up restarted sidecar
        if (err instanceof TypeError) {
          invalidateTauriBackendConfig()
        }
        throw err
      })
    }
    return nativeFetch(input, init)
  }
}

export interface TauriBackendStatus {
  running: boolean
  base_url: string
  startup_error: string | null
  external_backend?: boolean
  log_path?: string | null
  data_dir?: string | null
  projects_dir?: string | null
  api_token?: string | null
}

function getTauriInvoke():
  | ((cmd: string, args?: Record<string, unknown>) => Promise<unknown>)
  | null {
  if (!isTauriRuntime() || typeof window === 'undefined') return null
  const tauriInternals = (
    window as unknown as {
      __TAURI_INTERNALS__?: {
        invoke?: (cmd: string, args?: Record<string, unknown>) => Promise<unknown>
      }
    }
  ).__TAURI_INTERNALS__
  return tauriInternals?.invoke ?? null
}

export async function fetchTauriBackendStatus(): Promise<TauriBackendStatus | null> {
  const invoke = getTauriInvoke()
  if (!invoke) return null
  try {
    return (await invoke('backend_status')) as TauriBackendStatus
  } catch {
    return null
  }
}

export async function openProjectsDirDesktop(path?: string): Promise<string | null> {
  const invoke = getTauriInvoke()
  if (!invoke) return null
  return (await invoke('open_projects_dir', path ? { path } : {})) as string
}

export async function pickProjectsDirDesktop(initialDir?: string): Promise<string | null> {
  const invoke = getTauriInvoke()
  if (!invoke) return null
  return (await invoke('pick_projects_dir', initialDir ? { initialDir } : {})) as string | null
}
