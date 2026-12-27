import type { EChartsOption } from 'echarts'
import type { TimeDomainData } from '../../types/filter'
import { EChartBox } from '../EChartBox'

export type TdrWindowKind = 'hann' | 'blackman' | 'rect'

export interface TdrInspectorSectionProps {
  tdWindow: TdrWindowKind
  onWindowChange: (nextWin: TdrWindowKind) => void
}

/** Left inspector section: window function selector for frequency -> time IFFT / TDR. */
export function TdrInspectorSection({ tdWindow, onWindowChange }: TdrInspectorSectionProps) {
  return (
    <div className="rf-acc border-b-0">
      <div className="rf-acc-h" style={{ cursor: 'default' }}>
        <span>频域→时域 IFFT / TDR 参数</span>
      </div>
      <div className="rf-acc-b space-y-2">
        <div className="space-y-1">
          <label className="text-[10.5px]" style={{ color: 'var(--t3)' }}>
            加窗函数 (旁瓣抑制)
          </label>
          <select
            value={tdWindow}
            onChange={(e) => onWindowChange(e.target.value as TdrWindowKind)}
            className="rf-inp w-full"
          >
            <option value="hann">Hann 窗（均衡分辨率/旁瓣）</option>
            <option value="blackman">Blackman 窗（高动态低旁瓣）</option>
            <option value="rect">矩形窗（最窄主瓣）</option>
          </select>
        </div>
        <div className="text-[10.5px] leading-relaxed pt-1" style={{ color: 'var(--t3)' }}>
          对当前二端口 S11/S21 执行 4× 补零 IFFT，直观识别反射时延峰（端口/抽头失配位置）与群时延包络振铃。
        </div>
      </div>
    </div>
  )
}

export interface TdrSummaryStripProps {
  timeDomain: TimeDomainData | null
  tdrComputedWindow: TdrWindowKind
}

/** Right-stage KPI strip for the time-domain sub-mode. */
export function TdrSummaryStrip({ timeDomain, tdrComputedWindow }: TdrSummaryStripProps) {
  if (!timeDomain) return null
  return (
    <div className="rf-kstrip shrink-0">
      <div className="rf-kc">
        <span>峰值群时延 Peak Delay</span>
        <b style={{ color: 'var(--wa)' }}>{timeDomain.peak_delay_ns.toFixed(2)}</b>
        <small>ns</small>
      </div>
      <div className="rf-kc">
        <span>时间分辨率 Δt_res</span>
        <b style={{ color: 'var(--ac)' }}>{timeDomain.time_resolution_ns.toFixed(2)}</b>
        <small>ns</small>
      </div>
      <div className="rf-kc">
        <span>无模糊视窗 T_max</span>
        <b>{timeDomain.max_unambiguous_ns.toFixed(1)}</b>
        <small>ns</small>
      </div>
      <div className="rf-kc">
        <span>窗函数</span>
        <b>
          {tdrComputedWindow === 'hann'
            ? 'Hann 窗'
            : tdrComputedWindow === 'blackman'
              ? 'Blackman 窗'
              : '矩形窗'}
        </b>
      </div>
    </div>
  )
}

export interface TdrChartBodyProps {
  timeDomain: TimeDomainData | null
  tdrOption: EChartsOption
  isAnalyzing: boolean
}

/** Right-stage chart/placeholder body for the time-domain sub-mode. */
export function TdrChartBody({ timeDomain, tdrOption, isAnalyzing }: TdrChartBodyProps) {
  return timeDomain ? (
    <EChartBox key="tdr" option={tdrOption} />
  ) : (
    <div className="h-full flex items-center justify-center" style={{ color: 'var(--t3)' }}>
      {isAnalyzing
        ? '正在计算时域脉冲响应 (IFFT)...'
        : '点击左侧「刷新时域 TDR / IFFT」计算 |h21(t)| 与 |h11(t)| 反射响应'}
    </div>
  )
}
