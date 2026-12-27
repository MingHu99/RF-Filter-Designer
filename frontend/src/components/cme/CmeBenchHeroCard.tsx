import type { Dispatch, SetStateAction } from 'react'
import { ArrowDownToLine, RefreshCw } from 'lucide-react'
import type { CmeResponseData } from '../../types/filter'
import type {
  BenchSignalSource,
  CavityDesignConfig,
} from '../../store/filterStore/types'
import { SplitResizer } from '../ui/SplitResizer'
import { CmeRlGaugeSvg } from './CmeRlGaugeSvg'
import {
  type CmeBenchHeroStats,
  type CmeFilterFamily,
  formatSignedNumber,
} from './cmeHelpers'

export interface CmeBenchHeroCardProps {
  benchHeroStats: CmeBenchHeroStats
  filterFamily: CmeFilterFamily
  isCoaxFamily: boolean
  isCmeWide: boolean
  cmeLeftW: number
  adjustCmeLeftW: (deltaPx: number) => void
  resetCmeLeftW: () => void
  loadedSourceKind: 'hfss_com' | 's2p_file' | 'synth_noise' | null
  benchSource: BenchSignalSource
  result: CmeResponseData
  handlePullFromHfss: (mode: 'active_com' | 'latest_job') => Promise<void>
  onFileClick: () => void
  handleGenerateSynthetic: () => Promise<void>
  cavityConfig: CavityDesignConfig
  hoveredResonatorIdx: number | null
  setHoveredResonatorIdx: (idx: number | null) => void
  selectedCavities: number[]
  setSelectedCavities: Dispatch<SetStateAction<number[]>>
  loading: boolean
  pullingHfss: boolean
  setApplyModalOpen: Dispatch<SetStateAction<boolean>>
}

/** Left-column ISO pitch-turn hero card, RL gauge, quick actions & detuning priority queue. */
export function CmeBenchHeroCard({
  benchHeroStats,
  filterFamily,
  isCoaxFamily,
  isCmeWide,
  cmeLeftW,
  adjustCmeLeftW,
  resetCmeLeftW,
  loadedSourceKind,
  benchSource,
  result,
  handlePullFromHfss,
  onFileClick,
  handleGenerateSynthetic,
  cavityConfig,
  hoveredResonatorIdx,
  setHoveredResonatorIdx,
  selectedCavities,
  setSelectedCavities,
  loading,
  pullingHfss,
  setApplyModalOpen,
}: CmeBenchHeroCardProps) {
  return (
    <>
      <div
        className="rf-panel p-2.5 gap-2 shrink-0"
        style={isCmeWide ? { width: `${cmeLeftW}px` } : undefined}
      >
      <div className="flex items-center justify-between gap-2">
        <b className="text-[11.5px]" style={{ color: 'var(--t0)' }}>
          {filterFamily === 'coaxial_cavity'
            ? '公制螺距「圈数 + mm」引导卡'
            : filterFamily === 'waveguide_iris'
              ? '波导腔长 / 膜片失谐诊断卡'
              : filterFamily === 'siw_cavity'
                ? 'SIW 腔体失谐与改版诊断卡'
                : filterFamily === 'planar_lpf'
                  ? '平面低通失谐监测卡'
                  : '微带谐振线失谐诊断卡'}
        </b>
        <span className={`rf-tag rf-mono ${benchHeroStats.isConverged ? 'ok' : 'cy'}`}>
          {loadedSourceKind === 'hfss_com'
            ? 'HFSS 实时'
            : loadedSourceKind === 's2p_file'
              ? '实测 .s2p'
              : loadedSourceKind === 'synth_noise'
                ? '合成测试'
                : '已加载 S2P'}{' '}
          · RMSE {result.passband_rmse_db.toFixed(2)}dB
        </span>
      </div>

      {benchSource !== 'vna_cat' && loadedSourceKind && benchSource !== loadedSourceKind && (
        <div className="rf-banner info text-[10.5px] justify-between py-1">
          <span>
            已切换顶栏源为{' '}
            <b>
              {benchSource === 'hfss_com'
                ? 'HFSS 实时拉取'
                : benchSource === 's2p_file'
                  ? '本地 .s2p'
                  : '合成失谐测试'}
            </b>
          </span>
          <button
            type="button"
            onClick={() => {
              if (benchSource === 'hfss_com') void handlePullFromHfss('active_com')
              else if (benchSource === 's2p_file') onFileClick()
              else void handleGenerateSynthetic()
            }}
            className="rf-btn sm acc"
          >
            立即加载
          </button>
        </div>
      )}

      {/* Large-Font Hero Action Card */}
      <div
        className="rounded-md border p-2.5 space-y-1"
        style={{
          borderColor: benchHeroStats.isConverged ? 'var(--ok-l)' : 'var(--ac-l)',
          background: benchHeroStats.isConverged ? 'var(--ok-s)' : 'var(--ac-s)',
        }}
      >
        {benchHeroStats.isConverged || !benchHeroStats.hero ? (
          <>
            <div className="text-[14px] font-bold" style={{ color: 'var(--ok)' }}>
              ✓ 全腔已达标收敛 (RL{' '}
              {benchHeroStats.measuredRlDb !== null
                ? benchHeroStats.measuredRlDb.toFixed(1)
                : '--'}{' '}
              dB ≥ {benchHeroStats.targetRl} dB)
            </div>
            <div className="rf-mono text-[10.5px]" style={{ color: 'var(--t1)' }}>
              所有谐振腔失谐 |Δf| ≤ 0.50 MHz · 平均 Qu{' '}
              {result.mean_unloaded_q ? result.mean_unloaded_q.toFixed(0) : '∞'}
            </div>
          </>
        ) : (
          (() => {
            const h = benchHeroStats.hero
            const dMm = h.deltaMm
            const isLimit =
              isCoaxFamily &&
              (h.screw_limit_hit === 'max_depth' || h.screw_limit_hit === 'min_depth')
            const isTiny = isCoaxFamily && dMm != null && Math.abs(dMm) < 0.005
            const dfSigned = `${formatSignedNumber(h.delta_freq_mhz, 1)} MHz`
            const nonCoaxHint =
              filterFamily === 'waveguide_iris'
                ? h.delta_freq_mhz > 0
                  ? '频偏偏高 → 加长波导谐振腔长 / 微调膜片窗口'
                  : '频偏偏低 → 缩短波导谐振腔长 / 微调膜片窗口'
                : filterFamily === 'siw_cavity'
                  ? h.delta_freq_mhz > 0
                    ? '频偏偏高 → 加大 SIW 腔体尺寸'
                    : '频偏偏低 → 缩小 SIW 腔体尺寸'
                  : filterFamily === 'planar_lpf'
                    ? '非谐振低通拓扑 → 建议在阶段 ③ 宽带 ASM 修正节长/支节'
                    : h.delta_freq_mhz > 0
                      ? '频偏偏高 → 加长微带谐振线 / 调整耦合缝隙'
                      : '频偏偏低 → 缩短微带谐振线 / 调整耦合缝隙'
            return (
              <>
                <div className="text-[10.5px]" style={{ color: 'var(--t2)' }}>
                  {isCoaxFamily ? '最高优先级动作' : '最大频偏诊断项'} · 目标 RL ≥{' '}
                  <b>{benchHeroStats.targetRl} dB</b>
                </div>
                <div className="text-[16px] font-bold leading-snug" style={{ color: 'var(--t0)' }}>
                  {!isCoaxFamily ? (
                    <span>
                      {h.label} 失谐{' '}
                      <span style={{ color: h.delta_freq_mhz >= 0 ? 'var(--ac)' : 'var(--wa)' }}>
                        Δf = {dfSigned}
                      </span>
                    </span>
                  ) : isLimit ? (
                    <span style={{ color: 'var(--er)' }}>
                      ⚠ {h.label}{' '}
                      {h.screw_limit_hit === 'max_depth' ? '已触及行程上限' : '已退至行程下限'}
                    </span>
                  ) : dMm == null || h.turns == null ? (
                    <span>
                      {h.label} 失谐 Δf = {dfSigned}
                    </span>
                  ) : isTiny ? (
                    <span>
                      {h.label} 微调 (&lt;0.01mm)
                    </span>
                  ) : (
                    <>
                      {dMm >= 0 ? '↻ 顺时针旋入' : '↺ 逆时针旋出'} {h.label}{' '}
                      <span style={{ color: 'var(--ac)' }}>{h.turns.toFixed(2)} 圈</span>
                    </>
                  )}
                </div>
                {isCoaxFamily ? (
                  <div className="rf-mono text-[10.5px]" style={{ color: 'var(--t1)' }}>
                    {dMm != null && (
                      <>
                        ≈ <b>{formatSignedNumber(dMm, 2)} mm</b> ·{' '}
                      </>
                    )}
                    规格 {h.iso.label} · 失谐 {formatSignedNumber(h.delta_freq_mhz, 2)} MHz
                  </div>
                ) : (
                  <div className="text-[10.5px] leading-snug" style={{ color: 'var(--t1)' }}>
                    {nonCoaxHint}
                  </div>
                )}
                {isCoaxFamily &&
                  h.current_screw_depth_mm != null &&
                  h.recommended_screw_depth_mm != null && (
                    <div
                      className="rf-mono text-[10px]"
                      style={{
                        color: h.postClr != null && h.postClr < 0.7 ? 'var(--er)' : 'var(--ok)',
                      }}
                    >
                      深度 {h.current_screw_depth_mm.toFixed(2)} →{' '}
                      {h.recommended_screw_depth_mm.toFixed(2)} mm
                      {h.postClr != null
                        ? ` · 写后顶隙 ${h.postClr.toFixed(2)} mm (${h.postClr < 0.7 ? '⚠ <0.70' : '✓ 安全'})`
                        : ''}
                    </div>
                  )}
              </>
            )
          })()
        )}
      </div>

      {/* Radial Semicircle RL Gauge SVG */}
      <CmeRlGaugeSvg
        measuredRlDb={benchHeroStats.measuredRlDb}
        targetRl={benchHeroStats.targetRl}
      />

      {/* Quick Actions */}
      <div className="flex items-center gap-1.5">
        {isCoaxFamily && (
          <button
            type="button"
            disabled={selectedCavities.length === 0}
            title={
              selectedCavities.length === 0
                ? '请先在右侧诊断表或热力图中勾选至少 1 个需要回写的谐振腔'
                : `打开预览弹窗，将选中的 ${selectedCavities.length} 个腔体推荐螺钉深度回写至 ② 窗与螺钉`
            }
            onClick={() => setApplyModalOpen(true)}
            className="rf-btn sm pri flex-1"
          >
            <ArrowDownToLine className="w-3 h-3" />
            回写勾选 ({selectedCavities.length} 腔)
          </button>
        )}
        <button
          type="button"
          disabled={loading || pullingHfss}
          onClick={() => void handlePullFromHfss('active_com')}
          className={`rf-btn sm acc ${!isCoaxFamily ? 'flex-1' : ''}`}
          title={
            loading || pullingHfss
              ? '当前已有提取或拉取任务正在执行'
              : '从当前打开的 HFSS 重新拉取最新 S2P'
          }
        >
          <RefreshCw className={`w-3 h-3 ${pullingHfss ? 'animate-spin' : ''}`} />
          重拉 HFSS
        </button>
      </div>

      {/* Heterogeneous Screw / Resonator Detuning Priority Queue */}
      <div className="text-[10.5px] font-semibold" style={{ color: 'var(--t2)' }}>
        {filterFamily === 'coaxial_cavity'
          ? '异质螺钉待调优先级队列 (按 |Δf| 排序)'
          : filterFamily === 'waveguide_iris'
            ? '波导谐振腔失谐优先级队列 (按 |Δf| 排序 · 腔长/膜片修正)'
            : filterFamily === 'siw_cavity'
              ? 'SIW 腔体失谐优先级队列 (按 |Δf| 排序 · 无螺钉修寸)'
              : filterFamily === 'planar_lpf'
                ? '低通频响失谐监测队列 (非谐振拓扑)'
                : '微带谐振线失谐优先级队列 (按 |Δf| 排序 · 无螺钉修寸)'}
      </div>
      <div className="space-y-1">
        {benchHeroStats.queue.map((item) => {
          const isHov = hoveredResonatorIdx === item.index
          const dMm = item.deltaMm
          const isCoax = cavityConfig.filterKind === 'coaxial_cavity'
          return (
            <button
              key={`prio-${item.index}`}
              type="button"
              onMouseEnter={() => setHoveredResonatorIdx(item.index)}
              onMouseLeave={() => setHoveredResonatorIdx(null)}
              onClick={() => {
                if (!isCoax || item.recommended_screw_depth_mm == null) return
                setSelectedCavities((prev) =>
                  prev.includes(item.index)
                    ? prev.filter((x) => x !== item.index)
                    : [...prev, item.index],
                )
              }}
              className="w-full flex items-center justify-between px-2 py-1 rounded rf-mono text-[10px] transition cursor-pointer"
              style={{
                background: 'var(--s0)',
                border: `1px solid ${
                  isHov ? 'var(--ac)' : item.ok ? 'var(--ok-l)' : 'var(--ln)'
                }`,
              }}
            >
              <span>
                <b style={{ color: 'var(--t0)' }}>{item.label}</b>{' '}
                {isCoax && <small style={{ color: 'var(--t3)' }}>({item.iso.label})</small>}
              </span>
              <span style={{ color: item.ok ? 'var(--ok)' : 'var(--t1)' }}>
                {item.ok ? (
                  '✓ 已对准'
                ) : !isCoax ? (
                  `${formatSignedNumber(item.delta_freq_mhz, 1)}MHz`
                ) : item.screw_limit_hit === 'max_depth' ? (
                  <span style={{ color: 'var(--er)' }}>⚠ 行程上限</span>
                ) : item.screw_limit_hit === 'min_depth' ? (
                  <span style={{ color: 'var(--wa)' }}>⚠ 行程下限</span>
                ) : dMm != null && item.turns != null ? (
                  Math.abs(dMm) < 0.005 ? (
                    '微调 <0.01mm'
                  ) : (
                    `${dMm >= 0 ? '↻旋入' : '↺旋出'} ${item.turns.toFixed(2)}圈 (${formatSignedNumber(dMm, 2)}mm)`
                  )
                ) : (
                  `${formatSignedNumber(item.delta_freq_mhz, 1)}MHz`
                )}
              </span>
            </button>
          )
        })}
        {benchHeroStats.topCoupling && (
          <div
            className="flex flex-col gap-0.5 px-2 py-1 rounded rf-mono text-[10px]"
            style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
          >
            <div className="flex items-center justify-between gap-2">
              <span>
                <b style={{ color: 'var(--t0)' }}>最大耦合误差 {benchHeroStats.topCoupling.label}</b>
              </span>
              <span
                style={{
                  color:
                    benchHeroStats.topCoupling.error_pct != null &&
                    Math.abs(benchHeroStats.topCoupling.error_pct) <= 3
                      ? 'var(--ok)'
                      : 'var(--wa)',
                }}
              >
                {benchHeroStats.topCoupling.error_pct != null
                  ? `${formatSignedNumber(benchHeroStats.topCoupling.error_pct, 1)}%`
                  : formatSignedNumber(benchHeroStats.topCoupling.delta_value, 4)}
              </span>
            </div>
            {benchHeroStats.topCoupling.tuning_hint && (
              <div className="font-sans text-[10px]" style={{ color: 'var(--ac-tx)' }}>
                {benchHeroStats.topCoupling.physical_param
                  ? `[${benchHeroStats.topCoupling.physical_param}] `
                  : ''}
                {benchHeroStats.topCoupling.tuning_hint}
              </div>
            )}
          </div>
        )}
      </div>
      </div>
      {isCmeWide && (
        <SplitResizer
          direction="horizontal"
          onResize={adjustCmeLeftW}
          onReset={resetCmeLeftW}
          title="拖拽调整左侧引导卡宽度（双击重置）"
        />
      )}
    </>
  )
}
