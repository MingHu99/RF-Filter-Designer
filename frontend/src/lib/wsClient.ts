/**
 * Persistent WebSocket client for low-latency (>=30 fps) real-time matrix tuning.
 */

import { formatErrorDetail } from './apiClient'
import type { FrequencyResponse } from '../types/filter'
import {
  ensureTauriApiReady,
  getWsTuneUrl,
  isTauriRuntime,
  refreshTauriBackendConfig,
} from './apiBase'

export interface TuneSimRequest {
  matrix: number[][]
  center_freq_mhz: number
  bandwidth_mhz: number
  num_points: number
  span_factor: number
  unloaded_q: number | number[] | null
  filter_type: 'bandpass' | 'lowpass'
  req_epoch?: number
}

interface WsCallbacks {
  onStatus: (connected: boolean) => void
  onPong: (rttMs: number) => void
  onResponse: (resp: FrequencyResponse, elapsedMs: number, rttMs: number, reqEpoch?: number) => void
  onError: (detail: string, reqEpoch?: number) => void
  onSendDropped?: (req: TuneSimRequest) => void
}

export class TuneWebSocketClient {
  private ws: WebSocket | null = null
  private callbacks: WsCallbacks | null = null
  private reconnectTimer: number | null = null
  private pendingSim: TuneSimRequest | null = null
  private rafScheduled = false
  private closedManually = false
  private consecutiveCloses = 0

  connect(callbacks: WsCallbacks): void {
    this.callbacks = callbacks
    this.closedManually = false
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }
    this.openSocket()
  }

  disconnect(): void {
    this.closedManually = true
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }
    this.ws?.close()
    this.ws = null
  }

  private openSocket(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return
    }
    if (isTauriRuntime()) {
      const cfgPromise =
        this.consecutiveCloses >= 2 ? refreshTauriBackendConfig() : ensureTauriApiReady()
      void cfgPromise.then(() => {
        if (!this.closedManually) this.createWebSocket()
      })
      return
    }
    this.createWebSocket()
  }

  private createWebSocket(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return
    }
    const ws = new WebSocket(getWsTuneUrl())
    this.ws = ws

    ws.onopen = () => {
      if (this.ws !== ws) return
      this.consecutiveCloses = 0
      this.callbacks?.onStatus(true)
      this.ping()
    }

    ws.onmessage = (event) => {
      if (this.ws !== ws) return
      try {
        const msg = JSON.parse(event.data)
        const now = performance.now()
        const rtt = typeof msg.client_ts === 'number' ? Number((now - msg.client_ts).toFixed(2)) : 0
        if (msg.type === 'pong') {
          this.callbacks?.onPong(rtt)
        } else if (msg.type === 'response' && msg.data) {
          const ep = typeof msg.req_epoch === 'number' ? msg.req_epoch : undefined
          this.callbacks?.onResponse(msg.data as FrequencyResponse, Number(msg.elapsed_ms ?? 0), rtt, ep)
        } else if (msg.type === 'error') {
          const ep = typeof msg.req_epoch === 'number' ? msg.req_epoch : undefined
          this.callbacks?.onError(formatErrorDetail(msg.detail, 'Simulation error'), ep)
        }
      } catch {
        // Ignore malformed frame
      }
    }

    ws.onclose = () => {
      if (this.ws !== ws) return
      this.consecutiveCloses += 1
      this.callbacks?.onStatus(false)
      if (!this.closedManually) {
        const delayMs = Math.min(5000, 1500 + this.consecutiveCloses * 500)
        this.reconnectTimer = window.setTimeout(() => this.openSocket(), delayMs)
      }
    }

    ws.onerror = () => {
      if (this.ws !== ws) return
      this.callbacks?.onStatus(false)
    }
  }

  ping(): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'ping', client_ts: performance.now() }))
    }
  }

  /** Coalesce rapid slider drags onto animation frames for smooth 60fps updates. */
  scheduleSimulate(req: TuneSimRequest): void {
    this.pendingSim = req
    if (this.rafScheduled) return
    this.rafScheduled = true
    window.requestAnimationFrame(() => {
      this.rafScheduled = false
      const payload = this.pendingSim
      this.pendingSim = null
      if (!payload) return
      if (this.ws?.readyState === WebSocket.OPEN) {
        try {
          this.ws.send(
            JSON.stringify({
              type: 'simulate',
              client_ts: performance.now(),
              ...payload,
            }),
          )
        } catch {
          this.callbacks?.onSendDropped?.(payload)
        }
      } else {
        this.callbacks?.onSendDropped?.(payload)
      }
    })
  }
}

export const tuneWsClient = new TuneWebSocketClient()
