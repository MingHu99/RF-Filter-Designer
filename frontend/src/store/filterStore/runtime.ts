/**
 * Shared per-store runtime: request epochs, live-simulation coalescer,
 * reliability invalidation bridge, and time-domain request guards.
 */

import { postJsonEnvelope } from '../../lib/apiClient'
import { EpochGuard, SingleFlightCoalescer } from '../../lib/requestEpoch'
import { tuneWsClient } from '../../lib/wsClient'
import type { FrequencyResponse } from './types'
import type {
  FilterStoreGet,
  FilterStoreRuntime,
  FilterStoreSet,
  HttpFallbackSimBody,
} from './types'

interface HttpFallbackSimTask {
  epoch: number
  body: HttpFallbackSimBody
}

export function createFilterStoreRuntime(
  set: FilterStoreSet,
  get: FilterStoreGet,
): FilterStoreRuntime {
  let activeTimeDomainFetchId = 0
  let timeDomainInvalidationId = 0
  const synthEpoch = new EpochGuard()
  const simEpoch = new EpochGuard()

  const httpFallbackSimCoalescer = new SingleFlightCoalescer<HttpFallbackSimTask>(async (task) => {
    if (!simEpoch.isCurrent(task.epoch)) return
    try {
      const { data, envelope } = await postJsonEnvelope<FrequencyResponse>(
        '/api/v1/response/matrix2s',
        task.body,
        { timeoutMs: 20_000, fallbackError: '频响仿真请求失败' },
      )
      if (!simEpoch.isCurrent(task.epoch)) return
      if (data) {
        set({ response: data, lastSimMs: envelope.diagnostics?.elapsed_ms ?? 0 })
      }
    } catch {
      // Transient HTTP fallback failure; next edit or WS reconnect will refresh
    }
  })

  let reliabilityInvalidator: (() => void) | null = null
  const invalidateReliabilityAnalyses = () => {
    timeDomainInvalidationId += 1
    reliabilityInvalidator?.()
  }

  const getTimeDomainSig = () => {
    const s = get()
    return JSON.stringify([
      s.activeMatrix,
      s.spec.filter_type,
      s.spec.center_freq_mhz,
      s.spec.bandwidth_mhz,
      s.spec.unloaded_q,
      s.numPoints,
      s.spanFactor,
      s.projectImportNonce,
      s.cavityConfig.filterKind,
      s.cavityConfig.material,
      s.cavityConfig.resonatorMaterial,
      s.cavityConfig.cavityWidthMm,
      s.cavityConfig.cavityHeightMm,
      s.cavityConfig.rodDiameterMm,
      s.cavityConfig.substratePreset,
      s.cavityConfig.substrateEr,
      s.cavityConfig.substrateHeightMm,
      s.masks.map((m) => [m.parameter, m.f_start_mhz, m.f_stop_mhz, m.limit_db, m.comparator]),
    ])
  }

  const triggerLiveSim = (mat: number[][]) => {
    timeDomainInvalidationId += 1
    if (get().timeDomain !== null) {
      set({ timeDomain: null })
    }
    const reqEpoch = simEpoch.next()
    const { spec, numPoints, spanFactor, wsConnected } = get()
    const cappedPoints = Math.min(numPoints, 401)
    if (wsConnected) {
      httpFallbackSimCoalescer.clearPending()
      tuneWsClient.scheduleSimulate({
        matrix: mat,
        center_freq_mhz: spec.center_freq_mhz,
        bandwidth_mhz: spec.bandwidth_mhz,
        num_points: cappedPoints,
        span_factor: spanFactor,
        unloaded_q: spec.unloaded_q,
        filter_type: spec.filter_type,
        req_epoch: reqEpoch,
      })
    } else {
      // Single-flight latest-wins HTTP fallback when WebSocket is reconnecting
      httpFallbackSimCoalescer.schedule({
        epoch: reqEpoch,
        body: {
          matrix: mat,
          filter_type: spec.filter_type,
          center_freq_mhz: spec.center_freq_mhz,
          bandwidth_mhz: spec.bandwidth_mhz,
          num_points: cappedPoints,
          span_factor: spanFactor,
          unloaded_q: spec.unloaded_q,
        },
      })
    }
  }

  return {
    synthEpoch,
    simEpoch,
    triggerLiveSim,
    clearPendingHttpSim: () => httpFallbackSimCoalescer.clearPending(),
    scheduleHttpFallbackSim: (epoch, body) => httpFallbackSimCoalescer.schedule({ epoch, body }),
    invalidateReliabilityAnalyses,
    bumpTimeDomainInvalidation: () => {
      timeDomainInvalidationId += 1
    },
    getTimeDomainSig,
    getTimeDomainInvalidationId: () => timeDomainInvalidationId,
    nextTimeDomainFetchId: () => ++activeTimeDomainFetchId,
    isTimeDomainFetchActive: (id) => id === activeTimeDomainFetchId,
    registerReliabilityInvalidator: (fn) => {
      reliabilityInvalidator = fn
    },
  }
}
