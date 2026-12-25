import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ErrorBoundary } from '../components/ui/ErrorBoundary'
import {
  deleteJsonEnvelope,
  extractApiError,
  fetchBlob,
  getJsonEnvelope,
  postForBlob,
  postForText,
  postJsonEnvelope,
} from '../lib/apiClient'
import { adaptTraceSwatchColor } from '../lib/chartTheme'
import { useFilterStore } from '../store/useFilterStore'

describe('apiClient unified fetch hardening', () => {
  const originalFetch = globalThis.fetch

  afterEach(() => {
    globalThis.fetch = originalFetch
    vi.restoreAllMocks()
  })

  it('extracts structured FastAPI detail and fallback errors cleanly', () => {
    expect(extractApiError({ detail: 'Matrix singular' }, 'fallback')).toBe('Matrix singular')
    expect(extractApiError({ error: 'Synthesis failed' }, 'fallback')).toBe('Synthesis failed')
    expect(extractApiError({ detail: [{ msg: 'bad field' }] }, 'fallback')).toContain('bad field')
    expect(extractApiError(null, 'fallback')).toBe('fallback')
  })

  it('parses valid ApiEnvelope JSON responses on GET and POST', async () => {
    globalThis.fetch = vi.fn(async () =>
      new Response(
        JSON.stringify({
          ok: true,
          data: { status: 'ready', count: 4 },
          diagnostics: { elapsed_ms: 1.5, warnings: [] },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    ) as unknown as typeof fetch

    const getRes = await getJsonEnvelope<{ status: string; count: number }>('/api/v1/health')
    expect(getRes.data.status).toBe('ready')
    expect(getRes.envelope.diagnostics?.elapsed_ms).toBe(1.5)

    const postRes = await postJsonEnvelope<{ status: string }>('/api/v1/synth/matrix', { order: 4 })
    expect(postRes.data.status).toBe('ready')
  })

  it('surfaces clean error message on non-JSON 502 HTML gateway responses instead of SyntaxError', async () => {
    globalThis.fetch = vi.fn(async () =>
      new Response('<html><body>502 Bad Gateway</body></html>', {
        status: 502,
        headers: { 'Content-Type': 'text/html' },
      }),
    ) as unknown as typeof fetch

    await expect(
      postJsonEnvelope('/api/v1/synth/matrix', {}, { fallbackError: '综合接口异常' }),
    ).rejects.toThrow(/综合接口异常.*502 Bad Gateway/)
  })

  it('aborts cleanly on timeout with user-friendly message', async () => {
    globalThis.fetch = vi.fn((_url, init) => {
      return new Promise<Response>((_resolve, reject) => {
        const sig = init?.signal
        if (sig) {
          sig.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'))
          })
        }
      })
    }) as unknown as typeof fetch

    await expect(
      getJsonEnvelope('/api/v1/slow', { timeoutMs: 25, fallbackError: '慢接口' }),
    ).rejects.toThrow(/慢接口超时/)
  })

  it('propagates external AbortSignal cancellation cleanly', async () => {
    const controller = new AbortController()
    globalThis.fetch = vi.fn((_url, init) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          reject(new DOMException('Aborted', 'AbortError'))
        })
      })
    }) as unknown as typeof fetch

    const p = postForText('/api/v1/export', {}, { signal: controller.signal, timeoutMs: 5000 })
    controller.abort()
    await expect(p).rejects.toThrow(/Aborted/)
  })

  it('supports deleteJsonEnvelope, fetchBlob, and postForBlob with non-JSON error handling', async () => {
    globalThis.fetch = vi.fn(async (input, init) => {
      const url = String(input)
      if (init?.method === 'DELETE') {
        return new Response(JSON.stringify({ ok: true, data: { deleted: true } }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }
      if (url.includes('/good-zip')) {
        return new Response(new Uint8Array([0x50, 0x4b, 0x03, 0x04]), {
          status: 200,
          headers: { 'Content-Type': 'application/zip' },
        })
      }
      return new Response('Upstream binary error', {
        status: 502,
        headers: { 'Content-Type': 'text/plain' },
      })
    }) as unknown as typeof fetch

    const delRes = await deleteJsonEnvelope<{ deleted: boolean }>('/api/v1/projects/p1')
    expect(delRes.data.deleted).toBe(true)

    const getBlob = await fetchBlob('/api/v1/good-zip')
    expect(getBlob.size).toBe(4)

    const postBlob = await postForBlob('/api/v1/good-zip', { format: 'zip' })
    expect(postBlob.size).toBe(4)

    await expect(
      postForBlob('/api/v1/bad-zip', {}, { fallbackError: '导出失败' }),
    ).rejects.toThrow(/导出失败.*Upstream binary error/)
  })
})

describe('Theme contrast and calibration EM state preservation', () => {
  it('adapts bright yellow/orange trace swatches for light mode legibility', () => {
    expect(adaptTraceSwatchColor('#facc15', 'dark')).toBe('#facc15')
    expect(adaptTraceSwatchColor('#facc15', 'light')).not.toBe('#facc15')
    expect(adaptTraceSwatchColor('#fdba74', 'light')).not.toBe('#fdba74')
  })

  it('preserves emCalData and tuningTimeline when setCavityConfig passes preserveEmState', () => {
    const store = useFilterStore.getState()
    const fakeCal = {
      method: 'asm',
      s21_em_db: [-1],
      s11_em_db: [-20],
      freq_mhz: [2400],
      extracted_matrix: [[0]],
      target_matrix: [[0]],
    } as unknown as NonNullable<ReturnType<typeof useFilterStore.getState>['emCalData']>
    const fakeTimeline = [
      {
        iteration: 1,
        timestamp: '2026-12-12T00:00:00Z',
        source: 'manual',
        label: 'iter 1',
        rmsd: 0.02,
      },
    ] as unknown as ReturnType<typeof useFilterStore.getState>['tuningTimeline']

    useFilterStore.setState({ emCalData: fakeCal, tuningTimeline: fakeTimeline })
    // P0-04: Per-pair iris window tweaks are non-destructive and preserve live tuning & timeline
    store.setCavityConfig({ irisWidthsByPair: { '1-2': 5.2 } })
    expect(useFilterStore.getState().emCalData).toBe(fakeCal)
    expect(useFilterStore.getState().tuningTimeline).toHaveLength(1)

    // Destructive base cavity geometry changes respect preserveEmState
    const baseW = useFilterStore.getState().cavityConfig.cavityWidthMm
    store.setCavityConfig({ cavityWidthMm: baseW + 1 }, { preserveEmState: true })
    expect(useFilterStore.getState().emCalData).toBe(fakeCal)
    expect(useFilterStore.getState().tuningTimeline).toHaveLength(1)

    store.setCavityConfig({ cavityWidthMm: baseW + 2 })
    expect(useFilterStore.getState().emCalData).toBeNull()
    expect(useFilterStore.getState().tuningTimeline).toHaveLength(0)
  })
})

describe('ErrorBoundary panel isolation', () => {
  it('renders healthy children transparently', () => {
    const html = renderToStaticMarkup(
      React.createElement(ErrorBoundary, {
        sectionName: 'EM 仿真面板',
        children: React.createElement('div', null, 'Healthy Child Content'),
      }),
    )
    expect(html).toContain('Healthy Child Content')
    expect(html).not.toContain('渲染发生异常')
  })

  it('derives error state and renders Chinese recovery fallback UI', () => {
    const derived = ErrorBoundary.getDerivedStateFromError(new Error('WebGL shader crashed'))
    expect(derived).toMatchObject({
      hasError: true,
      errorMessage: 'WebGL shader crashed',
    })
    expect(derived.errorStack).toContain('WebGL shader crashed')

    const boundary = new ErrorBoundary({
      sectionName: '3D 装配视图',
      children: React.createElement('div', null, 'Child'),
    })
    boundary.state = derived
    const fallbackEl = boundary.render() as React.ReactElement
    const html = renderToStaticMarkup(fallbackEl)
    expect(html).toContain('3D 装配视图 渲染发生异常')
    expect(html).toContain('WebGL shader crashed')
    expect(html).toContain('重置该面板')
  })
})
