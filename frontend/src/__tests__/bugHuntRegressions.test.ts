import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  buildPlanarOrWaveguideExportPayload,
} from '../lib/payloads/planarAndWaveguidePayload'
import {
  matchesPlanarConverged,
  type PlanarAsmConvergedState,
} from '../lib/requestEpoch'
import { TuneWebSocketClient } from '../lib/wsClient'
import { DEFAULT_CAVITY_CONFIG } from '../store/cavityInvariants'
import { validateProjectFile } from '../store/projectValidation'
import { useFilterStore } from '../store/useFilterStore'

const INITIAL_SNAPSHOT = useFilterStore.getState()
const HAD_WINDOW = typeof globalThis.window !== 'undefined'
const ORIG_WINDOW = globalThis.window

describe('Bug-hunt frontend regressions (F1-F15)', () => {
  beforeAll(() => {
    if (!HAD_WINDOW) {
      ;(
        globalThis as unknown as {
          window: {
            location: { protocol: string; hostname: string; host: string }
            setTimeout: typeof setTimeout
            clearTimeout: typeof clearTimeout
            requestAnimationFrame: (cb: () => void) => number
          }
        }
      ).window = {
        location: { protocol: 'http:', hostname: 'localhost', host: 'localhost:5173' },
        setTimeout: globalThis.setTimeout.bind(globalThis),
        clearTimeout: globalThis.clearTimeout.bind(globalThis),
        requestAnimationFrame: (cb) => {
          cb()
          return 1
        },
      }
    }
  })

  afterAll(() => {
    if (!HAD_WINDOW) {
      delete (globalThis as unknown as { window?: unknown }).window
    } else {
      ;(globalThis as unknown as { window: Window & typeof globalThis }).window = ORIG_WINDOW
    }
  })

  beforeEach(() => {
    useFilterStore.setState(INITIAL_SNAPSHOT, true)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('F3: matchesPlanarConverged matches matrix-less Planar LPFs while keeping BPF strict', () => {
    const lpfConv: PlanarAsmConvergedState = {
      filterKind: 'microstrip_radial_stub',
      order: 5,
      centerFreqMhz: 2000,
      bandwidthMhz: 400,
      substratePreset: 'rogers_4350b',
      matrixSig: '',
      jobId: 'asm_lpf_1',
      status: 'completed',
      bestRlDb: 22.1,
      bestIlDb: 0.35,
      bestVarsMm: { sec_len_1: 6.12 },
      bestPayload: { strip_lengths_mm: [6.12, 8.4, 7.1, 8.4, 6.12] },
      updatedAt: 1700000000000,
    }

    expect(
      matchesPlanarConverged(lpfConv, {
        filterKind: 'microstrip_radial_stub',
        order: 5,
        centerFreqMhz: 2000,
        bandwidthMhz: 400,
        substratePreset: 'rogers_4350b',
        matrixSig: '',
      }),
    ).toBe(true)

    const exportBuilt = buildPlanarOrWaveguideExportPayload({
      cavityConfig: {
        ...DEFAULT_CAVITY_CONFIG,
        filterKind: 'microstrip_radial_stub',
        substratePreset: 'rogers_4350b',
      },
      spec: {
        order: 5,
        center_freq_mhz: 2000,
        bandwidth_mhz: 100,
        filter_type: 'bandpass',
      },
      refMatrix: null,
      planarAsmConverged: lpfConv,
    })
    expect(exportBuilt.usedConverged).toBe(true)
    expect(exportBuilt.payload.strip_lengths_mm).toEqual([6.12, 8.4, 7.1, 8.4, 6.12])

    // BPF with empty matrixSig must still return false
    const bpfConv: PlanarAsmConvergedState = {
      ...lpfConv,
      filterKind: 'microstrip_hairpin',
    }
    expect(
      matchesPlanarConverged(bpfConv, {
        filterKind: 'microstrip_hairpin',
        order: 5,
        centerFreqMhz: 2000,
        bandwidthMhz: 400,
        substratePreset: 'rogers_4350b',
        matrixSig: '',
      }),
    ).toBe(false)
  })

  it('F2: importProjectJson preserves restored EM caches without setCavityConfig wiping them', async () => {
    const mat4 = [
      [0, 1.03, 0, 0, 0, 0],
      [1.03, 0, 0.91, 0, 0, 0],
      [0, 0.91, 0, 0.7, 0, 0],
      [0, 0, 0.7, 0, 0.91, 0],
      [0, 0, 0, 0.91, 0, 1.03],
      [0, 0, 0, 0, 1.03, 0],
    ]
    const projectJson = JSON.stringify({
      schema_version: 5,
      spec: {
        name: 'Preserve_EM_Cache_Test',
        filter_type: 'bandpass',
        prototype: 'chebyshev',
        order: 4,
        return_loss_db: 20,
        center_freq_mhz: 10000,
        bandwidth_mhz: 400,
        topology: 'inline',
        transmission_zeros: [],
        unloaded_q: 600,
      },
      active_matrix: mat4,
      cavity_config: {
        filterKind: 'microstrip_hairpin',
        substratePreset: 'rogers_4350b',
        substrateEr: 3.66,
        substrateHeightMm: 0.508,
        // Intentionally trigger clampCavityConfig destructiveChange on import
        cavityWidthMm: 12,
        rodDiameterMm: 11,
      },
      cached_results: {
        golden_result: {
          order: 4,
          topology: 'inline',
          node_labels: ['S', '1', '2', '3', '4', 'L'],
          matrix: mat4,
          provenance: ['test'],
        },
        polynomials: {
          prototype: 'chebyshev',
          eps: 0.1,
          eps_r: 1.0,
          reflection_zeros: [],
          transmission_zeros: [],
          poles: [],
        },
        response: {
          freq_mhz: [9600, 10000, 10400],
          omega_norm: [-2, 0, 2],
          s11_db: [-1, -24, -1],
          s21_db: [-30, -0.5, -30],
          s22_db: [-1, -24, -1],
          s11_re: [0.9, 0.05, 0.9],
          s11_im: [0.1, 0.02, -0.1],
          s21_re: [0.03, 0.94, 0.03],
          s21_im: [0.01, 0.0, -0.01],
          s11_phase_deg: [10, 20, -10],
          s21_phase_deg: [0, -90, -180],
          group_delay_ns: [1, 2, 1],
        },
        em_space_mapping: {
          converged: true,
          final_rl_db: 22.8,
          final_il_db: 0.65,
          freq_mhz: [9800, 10000, 10200],
          history: [{ iter: 1, rl_db: 22.8, s11_db: [-22.8, -26, -22.8], s21_db: [-0.65, -0.5, -0.65] }],
          final_design: { resonator_lengths_mm: [8.1, 8.2, 8.2, 8.1] },
        },
        planar_asm_converged: {
          filterKind: 'microstrip_hairpin',
          order: 4,
          centerFreqMhz: 10000,
          bandwidthMhz: 400,
          substratePreset: 'rogers_4350b',
          matrixSig: 'sig_test',
          jobId: 'job_keep',
          status: 'completed',
          bestRlDb: 22.8,
          bestIlDb: 0.65,
          bestVarsMm: { L1: 8.1 },
          bestPayload: { strip_lengths_mm: [8.1, 8.2, 8.2, 8.1] },
          updatedAt: 1700000000000,
        },
      },
    })

    await useFilterStore.getState().importProjectJson(projectJson)
    const st = useFilterStore.getState()
    expect(st.emSmData).not.toBeNull()
    expect(st.planarAsmConverged?.jobId).toBe('job_keep')
  })

  it('F4: validateProjectFile tolerates stale mismatched active_matrix on Planar LPF projects only', () => {
    const mat4 = Array.from({ length: 6 }, () => Array(6).fill(0))
    const lpfParsed = validateProjectFile({
      schema_version: 5,
      spec: {
        name: 'LPF_Order7',
        filter_type: 'bandpass',
        prototype: 'chebyshev',
        order: 7,
        return_loss_db: 20,
        center_freq_mhz: 2000,
        bandwidth_mhz: 100,
        topology: 'inline',
        transmission_zeros: [],
      },
      cavity_config: { filterKind: 'microstrip_radial_stub' },
      active_matrix: mat4,
    })
    expect(lpfParsed.active_matrix).toBeNull()

    expect(() =>
      validateProjectFile({
        schema_version: 5,
        spec: {
          name: 'BPF_Order7_Bad',
          filter_type: 'bandpass',
          prototype: 'chebyshev',
          order: 7,
          return_loss_db: 20,
          center_freq_mhz: 2000,
          bandwidth_mhz: 100,
          topology: 'inline',
          transmission_zeros: [],
        },
        cavity_config: { filterKind: 'microstrip_hairpin' },
        active_matrix: mat4,
      }),
    ).toThrow(/维度与阶数不匹配/)
  })

  it('F14: TuneWebSocketClient ignores late events from superseded WebSocket instances', () => {
    const sockets: Array<{
      readyState: number
      onopen?: () => void
      onclose?: () => void
      onerror?: () => void
      onmessage?: (ev: { data: string }) => void
      send: ReturnType<typeof vi.fn>
      close: ReturnType<typeof vi.fn>
    }> = []

    class FakeWebSocket {
      static CONNECTING = 0
      static OPEN = 1
      static CLOSED = 3
      readyState = 0
      onopen?: () => void
      onclose?: () => void
      onerror?: () => void
      onmessage?: (ev: { data: string }) => void
      send = vi.fn()
      close = vi.fn(() => {
        this.readyState = 3
      })
      constructor() {
        sockets.push(this)
      }
    }

    vi.stubGlobal('WebSocket', FakeWebSocket)
    const statuses: boolean[] = []
    const client = new TuneWebSocketClient()
    client.connect({
      onResponse: vi.fn(),
      onError: vi.fn(),
      onPong: vi.fn(),
      onStatus: (connected) => statuses.push(connected),
    })
    const first = sockets[0]
    first.readyState = 1
    first.onopen?.()
    expect(statuses).toEqual([true])

    // Disconnect and reconnect -> spawns a second socket
    client.disconnect()
    client.connect({
      onResponse: vi.fn(),
      onError: vi.fn(),
      onPong: vi.fn(),
      onStatus: (connected) => statuses.push(connected),
    })
    const second = sockets[1]
    second.readyState = 1
    second.onopen?.()
    expect(statuses).toEqual([true, true])

    // Late onclose from the first (dead) socket must be ignored!
    first.onclose?.()
    first.onerror?.()
    expect(statuses).toEqual([true, true])

    client.disconnect()
  })
})
