import { useState } from 'react'
import { ChevronDown, Crosshair, Download, Plus, Star, Table2, Trash2, X } from 'lucide-react'
import { adaptTraceSwatchColor } from '../lib/chartTheme'
import { downloadTextBlob } from '../lib/download'
import type { FilterSpec, FrequencyResponse } from '../types/filter'
import { type UiTheme, useFilterStore } from '../store/useFilterStore'
import { NumericInput } from './NumericInput'

export interface MarkerReadoutRow {
  id: number
  label: string
  color: string
  freqMhz: number
  s11Db: number | null
  s21Db: number | null
  s22Db: number | null
  gdNs: number | null
  phaseDeg: number | null
}

export interface MarkerTableProps {
  spec: FilterSpec
  response: FrequencyResponse
  theme: UiTheme
  markers: MarkerReadoutRow[]
  refMarkerId: number | null
  onSelectRef: (id: number) => void
  onAddFreq: (freqMhz: number) => void
  onUpdateFreq: (id: number, freqMhz: number) => void
  onRemove: (id: number) => void
  onInspectSensitivity?: (freqMhz: number) => void
  onClearAll: () => void
  onCollapse: () => void
}

function find3DbBandwidthFreqs(response: FrequencyResponse, spec: FilterSpec): number[] {
  const freqs = response.freq_mhz
  const s21 = response.s21_db
  if (freqs.length < 3 || s21.length !== freqs.length) return []

  let peakIdx = 0
  let peakVal = -Infinity
  for (let i = 0; i < s21.length; i++) {
    if (s21[i] > peakVal) {
      peakVal = s21[i]
      peakIdx = i
    }
  }
  const thresh = peakVal - 3.0
  const found: number[] = []

  if (spec.filter_type === 'bandpass') {
    // Low-side 3 dB crossing
    for (let i = peakIdx; i > 0; i--) {
      if (s21[i] >= thresh && s21[i - 1] < thresh) {
        const span = s21[i] - s21[i - 1]
        const t = span > 1e-12 ? (thresh - s21[i - 1]) / span : 0.5
        found.push(freqs[i - 1] + t * (freqs[i] - freqs[i - 1]))
        break
      }
    }
  }
  // High-side 3 dB crossing
  for (let i = peakIdx; i < s21.length - 1; i++) {
    if (s21[i] >= thresh && s21[i + 1] < thresh) {
      const span = s21[i] - s21[i + 1]
      const t = span > 1e-12 ? (s21[i] - thresh) / span : 0.5
      found.push(freqs[i] + t * (freqs[i + 1] - freqs[i]))
      break
    }
  }
  return found
}

export function MarkerTable({
  spec,
  response,
  theme,
  markers,
  refMarkerId,
  onSelectRef,
  onAddFreq,
  onUpdateFreq,
  onRemove,
  onInspectSensitivity,
  onClearAll,
  onCollapse,
}: MarkerTableProps) {
  const [freqInput, setFreqInput] = useState('')
  const fMin = response.freq_mhz[0] ?? 0
  const fMax = response.freq_mhz[response.freq_mhz.length - 1] ?? 1e9

  const activeRef =
    markers.find((m) => m.id === refMarkerId) ?? (markers.length > 0 ? markers[0] : null)

  const handleDropBandEdges = () => {
    if (spec.filter_type === 'lowpass') {
      onAddFreq(spec.bandwidth_mhz)
      return
    }
    const halfBw = spec.bandwidth_mhz / 2
    const fGeo = Math.sqrt(spec.center_freq_mhz * spec.center_freq_mhz + halfBw * halfBw)
    const lo = Math.max(fMin, fGeo - halfBw)
    const hi = Math.min(fMax, fGeo + halfBw)
    // Back-to-back calls safely chain via functional setPlotMarkers((prev) => ...)
    onAddFreq(lo)
    if (Math.abs(hi - lo) > 1e-6) {
      onAddFreq(hi)
    }
  }

  const handleDrop3Db = () => {
    const pts = find3DbBandwidthFreqs(response, spec)
    if (pts.length === 0) {
      useFilterStore
        .getState()
        .notify(
          'warning',
          '未找到 −3 dB 带宽频点',
          '当前扫频范围内 S21 曲线相对峰值未穿越 −3 dB（可能严重失谐或扫频跨度不足）',
        )
      return
    }
    // Back-to-back calls safely chain via functional setPlotMarkers((prev) => ...)
    for (const f of pts) onAddFreq(f)
  }

  const handleExportCsv = () => {
    if (markers.length === 0) return
    const header = 'Marker,Ref,Freq_MHz,S11_dB,S21_dB,S22_dB,GD_ns,Phase_S21_deg,Delta_Freq_MHz,Delta_S21_dB'
    const lines = markers.map((mk) => {
      const isRef = activeRef?.id === mk.id
      const df = activeRef ? mk.freqMhz - activeRef.freqMhz : null
      const ds21 =
        activeRef && mk.s21Db !== null && activeRef.s21Db !== null
          ? mk.s21Db - activeRef.s21Db
          : null
      return [
        mk.label,
        isRef ? 'REF' : '',
        mk.freqMhz.toFixed(4),
        mk.s11Db?.toFixed(3) ?? '',
        mk.s21Db?.toFixed(3) ?? '',
        mk.s22Db?.toFixed(3) ?? '',
        mk.gdNs?.toFixed(3) ?? '',
        mk.phaseDeg?.toFixed(2) ?? '',
        df !== null ? df.toFixed(4) : '',
        ds21 !== null ? ds21.toFixed(3) : '',
      ].join(',')
    })
    downloadTextBlob(`${spec.name || 'filter'}_markers.csv`, `${header}\n${lines.join('\n')}\n`, 'text/csv;charset=utf-8')
  }

  const fmtDb = (v: number | null) => (v !== null ? v.toFixed(2) : '—')

  return (
    <div
      className="@container shrink-0 flex flex-col border-t"
      style={{ background: 'var(--s1)', borderColor: 'var(--ln2)' }}
    >
      {/* Compact Marker Table Toolbar */}
      <div
        className="flex flex-wrap items-center gap-1.5 px-2.5 py-1 border-b text-[11px]"
        style={{ background: 'var(--s2)', borderColor: 'var(--ln)' }}
      >
        <span className="inline-flex items-center gap-1 font-semibold" style={{ color: 'var(--t0)' }}>
          <Table2 className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
          <span>频标表 (Markers)</span>
          <span className="rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
            ({markers.length}/8)
          </span>
        </span>

        {activeRef && (
          <span className="rf-tag cy rf-mono text-[10px]" title="点击表格第一列星标切换 Δ 基准 Marker">
            REF = {activeRef.label} ({activeRef.freqMhz.toFixed(1)} MHz)
          </span>
        )}

        <div className="rf-vsep" />

        {/* Quick VNA preset drops */}
        <button
          type="button"
          onClick={() =>
            onAddFreq(spec.filter_type === 'lowpass' ? spec.bandwidth_mhz : spec.center_freq_mhz)
          }
          className="rf-btn sm ghost rf-mono"
          title={spec.filter_type === 'lowpass' ? '在截止频率 fc 处落标' : '在中心频率 f₀ 处落标'}
        >
          + {spec.filter_type === 'lowpass' ? 'fc' : 'f₀'}
        </button>
        {spec.filter_type === 'bandpass' && (
          <button
            type="button"
            onClick={handleDropBandEdges}
            className="rf-btn sm ghost rf-mono"
            title="一键在几何通带上下边频落标"
          >
            + 通带边
          </button>
        )}
        <button
          type="button"
          onClick={handleDrop3Db}
          className="rf-btn sm ghost rf-mono"
          title="自动搜索相对通带峰值的 −3 dB 带宽频点并落标"
        >
          + 3dB点
        </button>

        <form
          className="inline-flex items-center gap-1 ml-0.5"
          onSubmit={(e) => {
            e.preventDefault()
            const trimmed = freqInput.trim()
            if (!trimmed) return
            const val = Number(trimmed)
            if (Number.isFinite(val)) {
              onAddFreq(val)
              setFreqInput('')
            }
          }}
        >
          <input
            type="text"
            inputMode="decimal"
            value={freqInput}
            onChange={(e) => setFreqInput(e.target.value)}
            placeholder={`${spec.filter_type === 'lowpass' ? spec.bandwidth_mhz : spec.center_freq_mhz} MHz`}
            className="rf-inp sm w-24 rf-mono"
          />
          <button type="submit" className="rf-btn sm acc">
            <Plus className="w-3 h-3" /> 添加
          </button>
        </form>

        <div className="flex-1" />

        {markers.length > 0 && (
          <>
            <button
              type="button"
              onClick={handleExportCsv}
              className="rf-btn sm ghost"
              title="导出当前频标表 (Markers) 为 CSV 文件"
            >
              <Download className="w-3 h-3" /> CSV
            </button>
            <button
              type="button"
              onClick={onClearAll}
              className="rf-btn sm ghost"
              title="清空全部 Marker"
            >
              <Trash2 className="w-3 h-3" /> 清空
            </button>
          </>
        )}
        <button
          type="button"
          onClick={onCollapse}
          className="rf-btn sm icon ghost"
          title="收起频标表 (Markers)"
        >
          <ChevronDown className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Scrollable Tabular Readout Grid */}
      {markers.length === 0 ? (
        <div className="px-3 py-2 text-[11px] flex items-center gap-2" style={{ color: 'var(--t3)' }}>
          <span>尚未放置 Marker：直接点击上方频率曲线，或使用「+ f₀ / + 通带边 / + 3dB点」快速落标。</span>
        </div>
      ) : (
        <div className="max-h-[156px] overflow-y-auto overflow-x-auto">
          <table className="rf-tbl compact w-full">
            <thead>
              <tr>
                <th className="w-8 text-center" title="设为 Δ 差值参考基准">REF</th>
                <th>标识</th>
                <th className="n">频率 (MHz)</th>
                <th className="n">S11 (dB)</th>
                <th className="n">S21 (dB)</th>
                <th className="n hidden @2xl:table-cell">S22 (dB)</th>
                <th className="n hidden @lg:table-cell">群时延 (ns)</th>
                <th className="n hidden @3xl:table-cell">∠S21 (°)</th>
                <th className="n">Δf (MHz)</th>
                <th className="n">ΔS21 (dB)</th>
                {onInspectSensitivity && <th className="w-12 text-center">归因</th>}
                <th className="w-7 text-center" />
              </tr>
            </thead>
            <tbody>
              {markers.map((mk) => {
                const isRef = activeRef?.id === mk.id
                const swatch = adaptTraceSwatchColor(mk.color, theme)
                const df = activeRef ? mk.freqMhz - activeRef.freqMhz : null
                const ds21 =
                  activeRef && mk.s21Db !== null && activeRef.s21Db !== null
                    ? mk.s21Db - activeRef.s21Db
                    : null
                return (
                  <tr key={mk.id} className={isRef ? 'hl' : ''}>
                    <td className="text-center">
                      <button
                        type="button"
                        onClick={() => onSelectRef(mk.id)}
                        className="inline-flex items-center justify-center cursor-pointer"
                        title={isRef ? '当前 Δ 参考基准' : `设 ${mk.label} 为 Δ 参考基准`}
                        style={{ color: isRef ? 'var(--wa)' : 'var(--t4)' }}
                      >
                        <Star className={`w-3 h-3 ${isRef ? 'fill-current' : ''}`} />
                      </button>
                    </td>
                    <td>
                      <span className="inline-flex items-center gap-1.5 rf-mono font-semibold">
                        <span className="w-2 h-2 rounded-full shrink-0" style={{ background: swatch }} />
                        <span style={{ color: swatch }}>{mk.label}</span>
                      </span>
                    </td>
                    <td className="n">
                      <NumericInput
                        step={1}
                        min={fMin}
                        max={fMax}
                        precision={2}
                        value={mk.freqMhz}
                        onChange={(v) => onUpdateFreq(mk.id, v)}
                        className="rf-inp sm w-[74px] text-right rf-mono"
                      />
                    </td>
                    <td
                      className="n rf-mono font-medium"
                      style={{
                        color:
                          mk.s11Db !== null && mk.s11Db <= -spec.return_loss_db + 0.5
                            ? 'var(--ok)'
                            : 'var(--t0)',
                      }}
                    >
                      {fmtDb(mk.s11Db)}
                    </td>
                    <td className="n rf-mono" style={{ color: 'var(--t0)' }}>
                      {fmtDb(mk.s21Db)}
                    </td>
                    <td className="n rf-mono hidden @2xl:table-cell" style={{ color: 'var(--t2)' }}>
                      {fmtDb(mk.s22Db)}
                    </td>
                    <td className="n rf-mono hidden @lg:table-cell" style={{ color: 'var(--ac-tx)' }}>
                      {mk.gdNs !== null ? mk.gdNs.toFixed(2) : '—'}
                    </td>
                    <td className="n rf-mono hidden @3xl:table-cell" style={{ color: 'var(--t2)' }}>
                      {mk.phaseDeg !== null ? mk.phaseDeg.toFixed(1) : '—'}
                    </td>
                    <td className="n rf-mono" style={{ color: isRef ? 'var(--wa)' : 'var(--t1)' }}>
                      {isRef ? 'REF' : df !== null ? `${df >= 0 ? '+' : ''}${df.toFixed(2)}` : '—'}
                    </td>
                    <td className="n rf-mono" style={{ color: isRef ? 'var(--wa)' : 'var(--t1)' }}>
                      {isRef ? '0.00' : ds21 !== null ? `${ds21 >= 0 ? '+' : ''}${ds21.toFixed(2)}` : '—'}
                    </td>
                    {onInspectSensitivity && (
                      <td className="text-center">
                        <button
                          type="button"
                          onClick={() => onInspectSensitivity(mk.freqMhz)}
                          className="rf-btn sm ghost px-1"
                          title={`分析 ${mk.label} (${mk.freqMhz.toFixed(2)} MHz) 处各腔体/耦合对 S11 的局部灵敏度`}
                        >
                          <Crosshair className="w-3 h-3" style={{ color: 'var(--wa)' }} />
                        </button>
                      </td>
                    )}
                    <td className="text-center">
                      <button
                        type="button"
                        onClick={() => onRemove(mk.id)}
                        className="opacity-65 hover:opacity-100 cursor-pointer"
                        title={`删除 ${mk.label}`}
                        style={{ color: 'var(--t2)' }}
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
