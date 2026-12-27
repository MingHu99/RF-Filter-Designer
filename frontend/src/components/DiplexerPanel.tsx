import { useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import { AlertTriangle, ArrowLeftRight, Box, Cpu, Download, Eye, Play, Split } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { EChartBox } from './EChartBox'
import type { Filter3DSceneData } from './Filter3DViewer'
import { NumericInput } from './NumericInput'
import { Family3DPreviewModal } from './dimension/Family3DPreviewModal'
import { OpenSourceEmCard } from './em/OpenSourceEmCard'
import { postJsonEnvelope } from '../lib/apiClient'
import { downloadTextBlob } from '../lib/download'
import { useFilterStore } from '../store/useFilterStore'

export function DiplexerPanel() {
  const { diplexerConfig, projectImportNonce, setDiplexerConfig, setSpec, synthesize, setActiveTab, notify } = useFilterStore(
    useShallow((s) => ({
      diplexerConfig: s.diplexerConfig,
      projectImportNonce: s.projectImportNonce,
      setDiplexerConfig: s.setDiplexerConfig,
      setSpec: s.setSpec,
      synthesize: s.synthesize,
      setActiveTab: s.setActiveTab,
      notify: s.notify,
    })),
  )
  const {
    ch1F0Mhz: ch1F0,
    ch1BwMhz: ch1Bw,
    ch2F0Mhz: ch2F0,
    ch2BwMhz: ch2Bw,
    order,
    optJunction,
  } = diplexerConfig
  const [loading, setLoading] = useState(false)
  const [actionBusy, setActionBusy] = useState<'3d' | 's3p' | 'step' | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [dip3DScene, setDip3DScene] = useState<Filter3DSceneData | null>(null)
  const [dip3DOpen, setDip3DOpen] = useState(false)
  const [showOpenEm, setShowOpenEm] = useState(false)
  const [data, setData] = useState<{
    freq_mhz: number[]
    s11_db: number[]
    s21_db: number[]
    s31_db: number[]
    s32_db: number[]
    s22_db?: number[]
    s33_db?: number[]
    ch1_passband_rl_db: number
    ch2_passband_rl_db: number
    p2_port_rl_db?: number | null
    p3_port_rl_db?: number | null
    min_isolation_db: number
    max_unitarity_error: number
  } | null>(null)
  const [lastSynthMeta, setLastSynthMeta] = useState<{
    sig: string
    lowF0: number
    highF0: number
  } | null>(null)
  const synthAbortRef = useRef<AbortController | null>(null)
  const actionAbortRef = useRef<AbortController | null>(null)
  const opEpochRef = useRef<number>(0)
  const mountedRef = useRef<boolean>(true)
  const prevImportNonceRef = useRef<number>(projectImportNonce)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      opEpochRef.current += 1
      synthAbortRef.current?.abort()
      actionAbortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    if (projectImportNonce === prevImportNonceRef.current) return
    prevImportNonceRef.current = projectImportNonce
    opEpochRef.current += 1
    synthAbortRef.current?.abort()
    actionAbortRef.current?.abort()
    setLoading(false)
    setActionBusy(null)
    setData(null)
    setLastSynthMeta(null)
    setDip3DScene(null)
    setDip3DOpen(false)
    setErr(null)
  }, [projectImportNonce])

  const ch1Lo = ch1F0 - ch1Bw / 2
  const ch1Hi = ch1F0 + ch1Bw / 2
  const ch2Lo = ch2F0 - ch2Bw / 2
  const ch2Hi = ch2F0 + ch2Bw / 2
  const isReversedOrder = ch1F0 > ch2F0
  const lowF0 = isReversedOrder ? ch2F0 : ch1F0
  const lowBw = isReversedOrder ? ch2Bw : ch1Bw
  const highF0 = isReversedOrder ? ch1F0 : ch2F0
  const highBw = isReversedOrder ? ch1Bw : ch2Bw
  const guardGapMhz = (highF0 - highBw / 2) - (lowF0 + lowBw / 2)
  const bandsOverlap =
    !Number.isFinite(ch1F0) ||
    !Number.isFinite(ch2F0) ||
    !Number.isFinite(ch1Bw) ||
    !Number.isFinite(ch2Bw) ||
    ch1Bw <= 0 ||
    ch2Bw <= 0 ||
    ch1F0 === ch2F0 ||
    guardGapMhz <= 0

  const overlapMessage = bandsOverlap
    ? `Ch1 通带 [${ch1Lo.toFixed(1)}–${ch1Hi.toFixed(1)} MHz] 与 Ch2 通带 [${ch2Lo.toFixed(1)}–${ch2Hi.toFixed(1)} MHz] 重叠或无保护带（间隔 ${guardGapMhz.toFixed(1)} MHz），请分离两通道频段后再综合或导出。`
    : null
  const currentDipSig = `${lowF0}|${lowBw}|${highF0}|${highBw}|${order}|${optJunction ? 1 : 0}`
  const isResultStale = Boolean(data && lastSynthMeta && lastSynthMeta.sig !== currentDipSig)

  const runDiplexer = async () => {
    if (overlapMessage) {
      setErr(overlapMessage)
      return
    }
    synthAbortRef.current?.abort()
    const ctrl = new AbortController()
    synthAbortRef.current = ctrl
    const myEpoch = ++opEpochRef.current
    const reqSig = currentDipSig
    const reqLowF0 = lowF0
    const reqHighF0 = highF0
    setLoading(true)
    setErr(null)
    try {
      const { data: synthData } = await postJsonEnvelope<NonNullable<typeof data>>(
        '/api/v1/diplexer/synthesize',
        {
          ch1: { order, center_freq_mhz: lowF0, bandwidth_mhz: lowBw, return_loss_db: 20 },
          ch2: { order, center_freq_mhz: highF0, bandwidth_mhz: highBw, return_loss_db: 20 },
          optimize_junction: optJunction,
          num_points: 401,
        },
        { signal: ctrl.signal, fallbackError: '双工器综合失败' },
      )
      if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== opEpochRef.current) return
      setData(synthData)
      setLastSynthMeta({ sig: reqSig, lowF0: reqLowF0, highF0: reqHighF0 })
    } catch (e) {
      if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setErr(e instanceof Error ? e.message : '双工器综合失败')
    } finally {
      if (mountedRef.current && synthAbortRef.current === ctrl) {
        synthAbortRef.current = null
        setLoading(false)
      }
    }
  }

  const chartOption = useMemo<EChartsOption>(() => {
    if (!data) return {}
    const zip = (y: number[]) => data.freq_mhz.map((f, i) => [f, Number(y[i].toFixed(2))])
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', backgroundColor: '#0f172a', borderColor: '#334155', textStyle: { color: '#e2e8f0', fontSize: 11 } },
      legend: { top: 4, textStyle: { color: '#94a3b8', fontSize: 11 } },
      grid: { left: 50, right: 20, top: 34, bottom: 32 },
      xAxis: { type: 'value', scale: true, name: 'MHz', axisLabel: { color: '#94a3b8', fontSize: 10 }, splitLine: { lineStyle: { color: '#1e293b' } } },
      yAxis: { type: 'value', name: 'dB', min: -80, max: 2, axisLabel: { color: '#94a3b8', fontSize: 10 }, splitLine: { lineStyle: { color: '#1e293b' } } },
      series: [
        { name: 'S11 Common (P1)', type: 'line', showSymbol: false, data: zip(data.s11_db), lineStyle: { color: '#22d3ee', width: 2 } },
        { name: 'S21 Low (P1→P2)', type: 'line', showSymbol: false, data: zip(data.s21_db), lineStyle: { color: '#fb923c', width: 2.2 } },
        { name: 'S31 High (P1→P3)', type: 'line', showSymbol: false, data: zip(data.s31_db), lineStyle: { color: '#34d399', width: 2.2 } },
        ...(data.s22_db && data.s22_db.length === data.freq_mhz.length
          ? [{ name: 'S22 Low Port (P2)', type: 'line' as const, showSymbol: false, data: zip(data.s22_db), lineStyle: { color: '#f59e0b', width: 1.4, type: 'dotted' as const } }]
          : []),
        ...(data.s33_db && data.s33_db.length === data.freq_mhz.length
          ? [{ name: 'S33 High Port (P3)', type: 'line' as const, showSymbol: false, data: zip(data.s33_db), lineStyle: { color: '#10b981', width: 1.4, type: 'dotted' as const } }]
          : []),
        { name: 'S32 Isolation', type: 'line', showSymbol: false, data: zip(data.s32_db), lineStyle: { color: '#a78bfa', width: 1.5, type: 'dashed' } },
      ],
    }
  }, [data])

  return (
    <div className="w-full h-full flex flex-col p-2.5 gap-2 text-xs overflow-hidden">
      <div
        className="flex flex-wrap items-center justify-between gap-2 pb-2 font-mono tabular-nums"
        style={{ borderBottom: '1px solid var(--ln)' }}
      >
        <div className="flex flex-wrap items-center gap-2">
          <span
            className="inline-flex items-center gap-1 font-sans font-semibold"
            style={{ color: 'var(--ac-tx)' }}
          >
            <Split className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} /> 星形结双工器
          </span>
          <label className="inline-flex items-center gap-1 whitespace-nowrap shrink-0" style={{ color: 'var(--t2)' }}>
            Ch1:
            <NumericInput
              min={1}
              max={300000}
              step={10}
              precision={2}
              value={ch1F0}
              onChange={(v) => setDiplexerConfig({ ch1F0Mhz: v })}
              title="Ch1 中心频率 (MHz)"
              className="rf-inp sm w-16"
            />
            <span className="text-[10px]" style={{ color: 'var(--t3)' }}>MHz / BW</span>
            <NumericInput
              min={0.1}
              max={100000}
              step={5}
              precision={2}
              value={ch1Bw}
              onChange={(v) => setDiplexerConfig({ ch1BwMhz: v })}
              title="Ch1 带宽 (MHz)"
              className="rf-inp sm w-12"
            />
            <span className="text-[10px]" style={{ color: 'var(--t3)' }}>MHz</span>
          </label>
          <label className="inline-flex items-center gap-1 whitespace-nowrap shrink-0" style={{ color: 'var(--t2)' }}>
            Ch2:
            <NumericInput
              min={1}
              max={300000}
              step={10}
              precision={2}
              value={ch2F0}
              onChange={(v) => setDiplexerConfig({ ch2F0Mhz: v })}
              title="Ch2 中心频率 (MHz)"
              className="rf-inp sm w-16"
            />
            <span className="text-[10px]" style={{ color: 'var(--t3)' }}>MHz / BW</span>
            <NumericInput
              min={0.1}
              max={100000}
              step={5}
              precision={2}
              value={ch2Bw}
              onChange={(v) => setDiplexerConfig({ ch2BwMhz: v })}
              title="Ch2 带宽 (MHz)"
              className="rf-inp sm w-12"
            />
            <span className="text-[10px]" style={{ color: 'var(--t3)' }}>MHz</span>
          </label>
          <label className="inline-flex items-center gap-1 whitespace-nowrap shrink-0" style={{ color: 'var(--t2)' }}>
            N:
            <NumericInput
              min={2}
              max={16}
              step={1}
              integer
              value={order}
              onChange={(v) => setDiplexerConfig({ order: v })}
              className="rf-inp sm w-11"
            />
          </label>
          <label
            className="inline-flex items-center gap-1 font-sans cursor-pointer whitespace-nowrap shrink-0"
            style={{ color: 'var(--t1)' }}
          >
            <input
              type="checkbox"
              checked={optJunction}
              onChange={(e) => setDiplexerConfig({ optJunction: e.target.checked })}
              className="accent-cyan-500"
            />
            公共结补偿
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            disabled={loading || actionBusy !== null || bandsOverlap}
            onClick={() => void runDiplexer()}
            className="rf-btn pri font-sans"
          >
            <Play className="w-3 h-3 fill-current" /> 综合双工器
          </button>
          <button
            type="button"
            disabled={loading || actionBusy !== null}
            onClick={async () => {
              setSpec({
                name: `Diplexer_Ch1_${Math.round(lowF0)}MHz`,
                filter_type: 'bandpass',
                topology: 'folded',
                transmission_zeros: [],
                order,
                center_freq_mhz: lowF0,
                bandwidth_mhz: lowBw,
                return_loss_db: 20,
              })
              setActiveTab('sparam')
              const ok = await synthesize()
              if (ok) {
                notify('success', `已将低频通道 P2 (${lowF0}±${(lowBw / 2).toFixed(1)} MHz, N=${order}) 载入单通道全流程工作台`)
              }
            }}
            className="rf-btn ghost font-sans"
            title={`将低频通道 P2 (${lowF0} MHz) 指标载入单通道全流程工作台（用于独立 3D / HFSS / CAT / 可靠性设计）`}
          >
            载入低频 P2 →
          </button>
          <button
            type="button"
            disabled={loading || actionBusy !== null}
            onClick={async () => {
              setSpec({
                name: `Diplexer_HighP3_${Math.round(highF0)}MHz`,
                filter_type: 'bandpass',
                topology: 'folded',
                transmission_zeros: [],
                order,
                center_freq_mhz: highF0,
                bandwidth_mhz: highBw,
                return_loss_db: 20,
              })
              setActiveTab('sparam')
              const ok = await synthesize()
              if (ok) {
                notify('success', `已将高频通道 P3 (${highF0}±${(highBw / 2).toFixed(1)} MHz, N=${order}) 载入单通道全流程工作台`)
              }
            }}
            className="rf-btn ghost font-sans"
            title={`将高频通道 P3 (${highF0} MHz) 指标载入单通道全流程工作台（用于独立 3D / HFSS / CAT / 可靠性设计）`}
          >
            载入高频 P3 →
          </button>
          <button
            type="button"
            disabled={loading || actionBusy !== null || bandsOverlap}
            onClick={async () => {
              if (overlapMessage) {
                setErr(overlapMessage)
                return
              }
              actionAbortRef.current?.abort()
              const ctrl = new AbortController()
              actionAbortRef.current = ctrl
              const myEpoch = ++opEpochRef.current
              setActionBusy('3d')
              setErr(null)
              try {
                const { data: previewData } = await postJsonEnvelope<{ mesh_3d?: Filter3DSceneData }>(
                  '/api/v1/em/diplexer/3d-preview',
                  {
                    low_order: order,
                    high_order: order,
                    low_freq_mhz: lowF0,
                    high_freq_mhz: highF0,
                    low_bw_mhz: lowBw,
                    high_bw_mhz: highBw,
                    export_fmt: 'mesh',
                  },
                  { signal: ctrl.signal, fallbackError: '生成 3 端口双工器 3D 预览失败', timeoutMs: 90_000 },
                )
                if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== opEpochRef.current) return
                if (!previewData?.mesh_3d) {
                  throw new Error('生成 3 端口双工器 3D 预览失败')
                }
                setDip3DScene(previewData.mesh_3d)
                setDip3DOpen(true)
              } catch (e) {
                if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
                setErr(e instanceof Error ? e.message : String(e))
              } finally {
                if (mountedRef.current && actionAbortRef.current === ctrl) {
                  actionAbortRef.current = null
                  setActionBusy(null)
                }
              }
            }}
            className="rf-btn ghost font-sans"
          >
            <Eye className="w-3 h-3" /> {actionBusy === '3d' ? '生成 3D...' : '3D 剖视预览'}
          </button>
          <button
            type="button"
            disabled={loading || actionBusy !== null || bandsOverlap}
            onClick={async () => {
              if (overlapMessage) {
                setErr(overlapMessage)
                return
              }
              actionAbortRef.current?.abort()
              const ctrl = new AbortController()
              actionAbortRef.current = ctrl
              const myEpoch = ++opEpochRef.current
              setActionBusy('s3p')
              setErr(null)
              try {
                const { data: s3pData } = await postJsonEnvelope<{ content?: string; filename?: string }>(
                  '/api/v1/export/diplexer-s3p',
                  {
                    ch1_order: order,
                    ch1_center_freq_mhz: lowF0,
                    ch1_bandwidth_mhz: lowBw,
                    ch1_return_loss_db: 20,
                    ch2_order: order,
                    ch2_center_freq_mhz: highF0,
                    ch2_bandwidth_mhz: highBw,
                    ch2_return_loss_db: 20,
                    optimize_junction: optJunction,
                    fmt: 'ri',
                  },
                  { signal: ctrl.signal, fallbackError: '导出 3 端口 .s3p 失败' },
                )
                if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== opEpochRef.current) return
                if (!s3pData?.content) {
                  throw new Error('导出 3 端口 .s3p 失败')
                }
                downloadTextBlob(
                  s3pData.content,
                  s3pData.filename || `diplexer_${Math.round(lowF0)}_${Math.round(highF0)}MHz.s3p`,
                  'text/plain;charset=utf-8',
                )
              } catch (e) {
                if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
                setErr(e instanceof Error ? e.message : String(e))
              } finally {
                if (mountedRef.current && actionAbortRef.current === ctrl) {
                  actionAbortRef.current = null
                  setActionBusy(null)
                }
              }
            }}
            className="rf-btn ghost font-sans"
          >
            <Download className="w-3 h-3" /> {actionBusy === 's3p' ? '导出中...' : '导出 .s3p'}
          </button>
          <button
            type="button"
            disabled={loading || actionBusy !== null || bandsOverlap}
            onClick={async () => {
              if (overlapMessage) {
                setErr(overlapMessage)
                return
              }
              actionAbortRef.current?.abort()
              const ctrl = new AbortController()
              actionAbortRef.current = ctrl
              const myEpoch = ++opEpochRef.current
              setActionBusy('step')
              setErr(null)
              try {
                const { data: stepData } = await postJsonEnvelope<{ content?: string }>(
                  '/api/v1/em/diplexer/3d-preview',
                  {
                    low_order: order,
                    high_order: order,
                    low_freq_mhz: lowF0,
                    high_freq_mhz: highF0,
                    low_bw_mhz: lowBw,
                    high_bw_mhz: highBw,
                    export_fmt: 'step',
                  },
                  { signal: ctrl.signal, fallbackError: '导出 3 端口双工器 STEP 失败', timeoutMs: 90_000 },
                )
                if (!mountedRef.current || ctrl.signal.aborted || myEpoch !== opEpochRef.current) return
                if (!stepData?.content) {
                  throw new Error('导出 3 端口双工器 STEP 失败')
                }
                downloadTextBlob(
                  stepData.content,
                  `diplexer_${Math.round(lowF0)}_${Math.round(highF0)}MHz_N${order}.step`,
                  'text/plain;charset=utf-8',
                )
              } catch (e) {
                if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
                setErr(e instanceof Error ? e.message : String(e))
              } finally {
                if (mountedRef.current && actionAbortRef.current === ctrl) {
                  actionAbortRef.current = null
                  setActionBusy(null)
                }
              }
            }}
            className="rf-btn ghost font-sans"
          >
            <Box className="w-3 h-3" /> {actionBusy === 'step' ? '导出中...' : '导出 3D STEP'}
          </button>
          <button
            type="button"
            disabled={bandsOverlap}
            onClick={() => setShowOpenEm((v) => !v)}
            className={`rf-btn font-sans ${showOpenEm ? 'pri' : 'acc'}`}
            title="打开 3 端口双工器开源全波求解器 (openEMS / AWS Palace)"
          >
            <Cpu className="w-3 h-3" /> 开源 EM
          </button>
        </div>
      </div>

      {overlapMessage && (
        <div className="rf-banner bad text-[11px]">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          <span>{overlapMessage}</span>
        </div>
      )}

      {!bandsOverlap && isReversedOrder && (
        <div className="rf-banner warn text-[11px] justify-between">
          <div className="flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>
              Ch1 ({ch1F0} MHz) 高于 Ch2 ({ch2F0} MHz)：综合、.s3p 与 3D/STEP 已统一按低频→高频映射端口（P2={lowF0} MHz，P3={highF0} MHz），确保端口顺序一致。
            </span>
          </div>
          <button
            type="button"
            onClick={() =>
              setDiplexerConfig({
                ch1F0Mhz: ch2F0,
                ch1BwMhz: ch2Bw,
                ch2F0Mhz: ch1F0,
                ch2BwMhz: ch1Bw,
              })
            }
            className="rf-btn sm warn shrink-0"
          >
            <ArrowLeftRight className="w-3 h-3" /> 互换 Ch1 ↔ Ch2
          </button>
        </div>
      )}

      {showOpenEm && !bandsOverlap && (
        <OpenSourceEmCard
          compact
          filterKind="diplexer_manifold"
          centerFreqMhz={0.5 * (lowF0 + highF0)}
          bandwidthMhz={Math.max(20, highF0 - lowF0 + 0.5 * (lowBw + highBw))}
          buildGeometryPayload={() => ({
            filter_kind: 'diplexer_manifold',
            low_order: order,
            high_order: order,
            low_freq_mhz: lowF0,
            high_freq_mhz: highF0,
            low_bw_mhz: lowBw,
            high_bw_mhz: highBw,
          })}
        />
      )}

      {err && (
        <div
          className="p-2 rounded"
          style={{ background: 'var(--er-s)', border: '1px solid var(--er-l)', color: 'var(--er-tx)' }}
        >
          {err}
        </div>
      )}

      {data && (
        <div
          className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] font-mono tabular-nums px-2 py-1.5 rounded"
          style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
        >
          <span className="rf-tag cy font-sans">
            P1 公共端 · P2 低频 ({lastSynthMeta?.lowF0 ?? lowF0} MHz) · P3 高频 (
            {lastSynthMeta?.highF0 ?? highF0} MHz)
          </span>
          {isResultStale && (
            <span
              className="rf-tag am font-sans"
              title="双工器通道频率、带宽、阶数或公共结设置已变更，当前曲线为上次综合结果，请重新综合"
            >
              参数已变更 · 待重算
            </span>
          )}
          <span
            style={{ color: 'var(--wa-tx)' }}
            title="公共端口 P1 (S11) 在低频通道通带内的最差回波损耗"
          >
            P1(S11) 低频 RL: {data.ch1_passband_rl_db.toFixed(2)} dB
          </span>
          <span
            style={{ color: 'var(--ok-tx)' }}
            title="公共端口 P1 (S11) 在高频通道通带内的最差回波损耗"
          >
            P1(S11) 高频 RL: {data.ch2_passband_rl_db.toFixed(2)} dB
          </span>
          {typeof data.p2_port_rl_db === 'number' && (
            <span
              style={{ color: 'var(--t1)' }}
              title="低频分支端口 P2 (S22) 在低频通带内的自身端口回波损耗"
            >
              P2(S22) RL: {data.p2_port_rl_db.toFixed(2)} dB
            </span>
          )}
          {typeof data.p3_port_rl_db === 'number' && (
            <span
              style={{ color: 'var(--t1)' }}
              title="高频分支端口 P3 (S33) 在高频通带内的自身端口回波损耗"
            >
              P3(S33) RL: {data.p3_port_rl_db.toFixed(2)} dB
            </span>
          )}
          <span style={{ color: 'var(--ac-tx)' }}>S32 Isolation: {data.min_isolation_db.toFixed(1)} dB</span>
          <span style={{ color: 'var(--t2)' }}>Unitarity Err: {data.max_unitarity_error.toExponential(1)}</span>
        </div>
      )}

      <div className="flex-1 min-h-0">
        {data ? (
          <EChartBox option={chartOption} />
        ) : (
          <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
            点击「综合双工器」运行 3 端口星形结联合综合与互载补偿优化
          </div>
        )}
      </div>

      <Family3DPreviewModal
        open={dip3DOpen}
        title={`3 端口同轴双工器 3D 装配 (${lowF0} / ${highF0} MHz)`}
        subtitle={`P2 Low N=${order} (${lowF0} MHz) · P3 High N=${order} (${highF0} MHz)`}
        sceneData={dip3DScene}
        onClose={() => setDip3DOpen(false)}
      />
    </div>
  )
}
