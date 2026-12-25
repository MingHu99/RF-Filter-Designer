import { describe, expect, it, vi } from 'vitest'
import { waitForBackendHealth } from '../lib/backendRetry'

describe('waitForBackendHealth (Wave D4 cold-start retry)', () => {
  it('recovers after transient cold-start connection failures with bounded exponential backoff', async () => {
    const delays: number[] = []
    let healthCalls = 0
    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === '/api/health') {
        healthCalls += 1
        if (healthCalls < 3) {
          throw new Error('ECONNREFUSED')
        }
        return new Response(JSON.stringify({ status: 'ok', version: '1.0' }), { status: 200 })
      }
      if (url === '/api/benchmarks') {
        return new Response(JSON.stringify([{ id: 'b1' }]), { status: 200 })
      }
      return new Response('not found', { status: 404 })
    }) as unknown as typeof fetch

    const res = await waitForBackendHealth(mockFetch, {
      maxAttempts: 6,
      initialDelayMs: 100,
      maxDelayMs: 500,
      sleep: async (ms) => {
        delays.push(ms)
      },
    })

    expect(res.attempts).toBe(3)
    expect(res.health).toEqual({ status: 'ok', version: '1.0' })
    expect(res.benchmarks).toEqual([{ id: 'b1' }])
    expect(delays).toEqual([100, 160])
  })

  it('throws cleanly after exhausting maxAttempts on persistent 503', async () => {
    const delays: number[] = []
    const mockFetch = vi.fn(async () => new Response('starting', { status: 503 })) as unknown as typeof fetch

    await expect(
      waitForBackendHealth(mockFetch, {
        maxAttempts: 4,
        initialDelayMs: 50,
        maxDelayMs: 120,
        sleep: async (ms) => {
          delays.push(ms)
        },
      }),
    ).rejects.toThrow('HTTP 503')

    expect(delays).toEqual([50, 80, 120])
  })
})
