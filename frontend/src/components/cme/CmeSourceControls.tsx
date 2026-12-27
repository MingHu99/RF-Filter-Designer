import { type ChangeEvent, type Dispatch, type RefObject, type SetStateAction } from 'react'
import { createPortal } from 'react-dom'
import {
  ArrowDownToLine,
  ChevronDown,
  Columns2,
  FlaskConical,
  History,
  Loader2,
  Play,
  RefreshCw,
  Sparkles,
  Upload,
  X,
} from 'lucide-react'
import type { CmeResponseData } from '../../types/filter'
import type { CavityDesignConfig } from '../../store/filterStore/types'
import { NumericInput } from '../NumericInput'
import type { CmeFilterFamily } from './cmeHelpers'

export interface CmeSourceControlsProps {
  loading: boolean
  pullingHfss: boolean
  sourceLabel: string
  fileInputRef: RefObject<HTMLInputElement | null>
  handleFileUpload: (e: ChangeEvent<HTMLInputElement>) => void
  handlePullFromHfss: (mode: 'active_com' | 'latest_job') => Promise<void>
  synthOpen: boolean
  setSynthOpen: Dispatch<SetStateAction<boolean>>
  synthTriggerRef: RefObject<HTMLButtonElement | null>
  synthPopoverRef: RefObject<HTMLDivElement | null>
  synthPos: { top: number; left: number } | null
  detunePct: number
  setDetunePct: Dispatch<SetStateAction<number>>
  noiseDb: number
  setNoiseDb: Dispatch<SetStateAction<number>>
  synthQu: number
  setSynthQu: Dispatch<SetStateAction<number>>
  referenceMatrix: number[][] | null
  handleGenerateSynthetic: () => Promise<void>
  result: CmeResponseData | null
  applyExtractedToWorkbench: () => void
  zenFocusMode: boolean
  coTuneSplitOpen: boolean
  setCoTuneSplitOpen: (open: boolean) => void
  filterFamily: CmeFilterFamily
  s2pText: string
  runExtract: () => Promise<void>
  cancelExtract: () => void
  removePhase: boolean
  setRemovePhase: Dispatch<SetStateAction<boolean>>
  specOrder: number
  useGoldenGuide: boolean
  setUseGoldenGuide: Dispatch<SetStateAction<boolean>>
  allowCornerParasitics: boolean
  setAllowCornerParasitics: Dispatch<SetStateAction<boolean>>
  fitLoss: 'uniform' | 'nonuniform' | 'none'
  setFitLoss: Dispatch<SetStateAction<'uniform' | 'nonuniform' | 'none'>>
  smoothWindow: number
  setSmoothWindow: Dispatch<SetStateAction<number>>
  autoExtractOnUpload: boolean
  setAutoExtractOnUpload: Dispatch<SetStateAction<boolean>>
  err: string | null
  setErr: Dispatch<SetStateAction<string | null>>
  warnings: string[]
  cavityConfig: CavityDesignConfig
}

/** Data source / S2P upload / extraction options / empty-state section of the CME panel. */
export function CmeSourceControls({
  loading,
  pullingHfss,
  sourceLabel,
  fileInputRef,
  handleFileUpload,
  handlePullFromHfss,
  synthOpen,
  setSynthOpen,
  synthTriggerRef,
  synthPopoverRef,
  synthPos,
  detunePct,
  setDetunePct,
  noiseDb,
  setNoiseDb,
  synthQu,
  setSynthQu,
  referenceMatrix,
  handleGenerateSynthetic,
  result,
  applyExtractedToWorkbench,
  zenFocusMode,
  coTuneSplitOpen,
  setCoTuneSplitOpen,
  filterFamily,
  s2pText,
  runExtract,
  cancelExtract,
  removePhase,
  setRemovePhase,
  specOrder,
  useGoldenGuide,
  setUseGoldenGuide,
  allowCornerParasitics,
  setAllowCornerParasitics,
  fitLoss,
  setFitLoss,
  smoothWindow,
  setSmoothWindow,
  autoExtractOnUpload,
  setAutoExtractOnUpload,
  err,
  setErr,
  warnings,
  cavityConfig,
}: CmeSourceControlsProps) {
  return (
    <>
      {/* V4 Compact Data Source & Action Bar (.cbar, 90/8/2 color discipline) */}
      <div
        className="flex flex-wrap items-center gap-1.5 rounded-[7px] px-2.5 py-1.5 shrink-0"
        style={{ background: 'var(--s2)', border: '1px solid var(--ln)' }}
      >
        <span className="text-[11px]" style={{ color: 'var(--t3)' }}>
          数据源
        </span>
        <span
          className="inline-flex items-center h-[24px] px-2 rounded rf-mono text-[11px] max-w-[190px] truncate"
          style={{
            background: 'var(--s0)',
            border: '1px solid var(--ac-l)',
            color: 'var(--t0)',
          }}
          title={sourceLabel}
        >
          {sourceLabel}
        </span>

        <input
          ref={fileInputRef}
          type="file"
          accept=".s2p,.txt"
          className="hidden"
          onChange={handleFileUpload}
        />

        <button
          type="button"
          disabled={loading || pullingHfss}
          onClick={() => void handlePullFromHfss('active_com')}
          className="rf-btn acc"
          title={
            loading
              ? '正在执行 CME 提取，请等待完成或先点击「取消提取」'
              : pullingHfss
                ? '正在通过 COM 从 HFSS 拉取 S2P...'
                : '通过 COM 直接从当前打开的 Ansys HFSS 窗口导出已求解的 S2P 曲线并立即运行 CME 诊断'
          }
        >
          <RefreshCw className={`h-3 w-3 ${pullingHfss ? 'animate-spin' : ''}`} />
          {pullingHfss ? '拉取 HFSS 中...' : '一键同步 HFSS 结果'}
        </button>

        <button
          type="button"
          disabled={loading || pullingHfss}
          onClick={() => void handlePullFromHfss('latest_job')}
          className="rf-btn ghost"
          title={
            loading || pullingHfss
              ? '当前已有提取或拉取任务正在执行'
              : '直接读取本地 exports/hfss_jobs 目录中最近一次导出的 .s2p 结果'
          }
        >
          <History className="h-3 w-3" />
          最近 HFSS
        </button>

        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="rf-btn ghost"
          title="从本地导入矢网实测或 EM 仿真的 Touchstone (.s2p) 文件"
        >
          <Upload className="h-3 w-3" />
          导入 .s2p
        </button>

        {/* Collapsible Synthetic Noise Generator Popover (Portal-mounted so ancestor overflow never clips) */}
        <div className="relative">
          <button
            ref={synthTriggerRef}
            type="button"
            onClick={() => setSynthOpen((v) => !v)}
            className={`rf-btn ${synthOpen ? 'on' : 'ghost'}`}
            title="生成带失谐与噪声的合成 S2P 进行算法验证"
            aria-expanded={synthOpen}
          >
            <FlaskConical className="h-3 w-3" />
            <span>合成测试</span>
            <ChevronDown className="h-3 w-3" />
          </button>

          {synthOpen &&
            synthPos &&
            typeof document !== 'undefined' &&
            createPortal(
              <div
                ref={synthPopoverRef}
                className="fixed w-64 rounded-lg p-3 space-y-2.5 text-[11px]"
                style={{
                  top: `${synthPos.top}px`,
                  left: `${synthPos.left}px`,
                  zIndex: 60,
                  background: 'var(--s3)',
                  border: '1px solid var(--ln3)',
                  boxShadow: 'var(--shadow-lg)',
                  color: 'var(--t0)',
                }}
              >
                <div className="font-semibold flex items-center justify-between" style={{ color: 'var(--t0)' }}>
                  <span>合成失谐噪声测试</span>
                  <button
                    type="button"
                    onClick={() => setSynthOpen(false)}
                    className="rf-btn sm icon ghost"
                    aria-label="关闭合成测试菜单"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <label className="space-y-1">
                    <span className="text-[10px]" style={{ color: 'var(--t3)' }}>失谐幅度 (%)</span>
                    <NumericInput
                      min={0}
                      max={30}
                      step={1}
                      precision={1}
                      value={detunePct}
                      onChange={setDetunePct}
                      className="rf-inp sm text-right"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[10px]" style={{ color: 'var(--t3)' }}>底噪 (dB)</span>
                    <NumericInput
                      min={-100}
                      max={-20}
                      step={1}
                      precision={1}
                      value={noiseDb}
                      onChange={setNoiseDb}
                      className="rf-inp sm text-right"
                    />
                  </label>
                  <label className="col-span-2 space-y-1">
                    <span className="text-[10px]" style={{ color: 'var(--t3)' }}>模拟无载 Qu</span>
                    <NumericInput
                      min={100}
                      max={50000}
                      step={100}
                      integer
                      value={synthQu}
                      onChange={setSynthQu}
                      className="rf-inp sm text-right"
                    />
                  </label>
                </div>
                <button
                  type="button"
                  disabled={loading || !referenceMatrix}
                  title={
                    loading
                      ? '当前正在执行 CME 提取，请稍候'
                      : !referenceMatrix
                        ? '请先在 ① 综合与拓扑生成目标耦合矩阵'
                        : '生成合成失谐 .s2p 并立即运行 CME 提取'
                  }
                  onClick={() => {
                    setSynthOpen(false)
                    void handleGenerateSynthetic()
                  }}
                  className="rf-btn acc w-full"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  生成失谐噪声 .s2p 并提取
                </button>
              </div>,
              document.body,
            )}
        </div>

        <div className="flex-1" />

        {result && (
          <button
            type="button"
            onClick={applyExtractedToWorkbench}
            className="rf-btn ghost"
            title="将提取到的耦合矩阵回填至 Stage 1 调谐器"
          >
            <ArrowDownToLine className="h-3 w-3" />
            回填矩阵
          </button>
        )}

        {(zenFocusMode || coTuneSplitOpen) && (
          <button
            type="button"
            onClick={() => setCoTuneSplitOpen(!coTuneSplitOpen)}
            className={`rf-btn ${coTuneSplitOpen ? 'on' : ''}`}
            title="开启 EM↔CME 联调分屏 (Shift+L)"
          >
            <Columns2 className="h-3 w-3" />
            <span>{coTuneSplitOpen ? '联调中' : '联调分屏'}</span>
          </button>
        )}

        <button
          type="button"
          onClick={() => void runExtract()}
          disabled={loading || !s2pText || filterFamily === 'planar_lpf'}
          title={
            filterFamily === 'planar_lpf'
              ? '当前为平面低通 (LPF) 分布参数结构，带通耦合矩阵提取不适用；请使用下方多曲线叠加与时域门控核验 S2P'
              : loading
                ? '正在执行耦合矩阵提取，可点击右侧「取消提取」中断'
                : !s2pText
                  ? '请先导入 .s2p 文件、同步 HFSS 结果或生成合成测试曲线'
                  : '基于当前 .s2p 曲线运行耦合矩阵提取与失谐诊断'
          }
          className="rf-btn pri"
        >
          {loading ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            <Play className="h-3 w-3 fill-current" />
          )}
          {loading ? '提取中...' : '运行 CME'}
        </button>

        {(loading || pullingHfss) && (
          <button
            type="button"
            onClick={cancelExtract}
            className="rf-btn danger"
            title={
              pullingHfss && !loading
                ? '立即取消正在进行的 HFSS 结果拉取请求'
                : '立即取消正在运行的 CME 矩阵提取或合成测试请求'
            }
          >
            <X className="h-3 w-3" />
            {pullingHfss && !loading ? '取消拉取' : '取消提取'}
          </button>
        )}
      </div>

      {/* Extraction Options Strip (Real Measurement Options Only) */}
      <div
        className="flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-[7px] px-2.5 py-1.5 text-[11px]"
        style={{ background: 'var(--s1)', border: '1px solid var(--ln)', color: 'var(--t2)' }}
      >
        <label className="inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap shrink-0">
          <input
            type="checkbox"
            checked={removePhase}
            onChange={(e) => setRemovePhase(e.target.checked)}
            className="accent-cyan-500"
          />
          <span>端口相位去嵌</span>
        </label>
        <label className="inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap shrink-0">
          <input
            type="checkbox"
            checked={useGoldenGuide}
            onChange={(e) => setUseGoldenGuide(e.target.checked)}
            className="accent-cyan-500"
          />
          <span>理想矩阵引导 (ΔM)</span>
        </label>
        {specOrder >= 4 && (
          <label
            className="inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap shrink-0"
            title="放开折叠拐角对角寄生项（如 N=6 的 M24、M35、M16），防止未建模拐角寄生误差污染第 4 腔自频与主耦合"
          >
            <input
              type="checkbox"
              checked={allowCornerParasitics}
              onChange={(e) => setAllowCornerParasitics(e.target.checked)}
              className="accent-amber-500"
            />
            <span>拐角寄生诊断 (M24/M35)</span>
          </label>
        )}
        <label className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0">
          <span className="whitespace-nowrap shrink-0" style={{ color: 'var(--t3)' }}>损耗拟合</span>
          <select
            value={fitLoss}
            onChange={(e) => setFitLoss(e.target.value as 'uniform' | 'nonuniform' | 'none')}
            className="rf-inp sm w-24 shrink-0"
          >
            <option value="uniform">均匀 Qu</option>
            <option value="nonuniform">分腔 Qu</option>
            <option value="none">无耗</option>
          </select>
        </label>
        <label className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0">
          <span className="whitespace-nowrap shrink-0" style={{ color: 'var(--t3)' }}>平滑</span>
          <select
            value={smoothWindow}
            onChange={(e) => setSmoothWindow(Number(e.target.value))}
            className="rf-inp sm w-20 shrink-0"
          >
            <option value={0}>关闭</option>
            <option value={5}>SG-5</option>
            <option value={7}>SG-7</option>
          </select>
        </label>
        <label
          className="ml-auto inline-flex items-center gap-1.5 cursor-pointer select-none whitespace-nowrap shrink-0"
          style={{ color: 'var(--t3)' }}
          title="关闭后导入文件仅加载不立即运行，便于先调整选项"
        >
          <input
            type="checkbox"
            checked={autoExtractOnUpload}
            onChange={(e) => setAutoExtractOnUpload(e.target.checked)}
            className="accent-cyan-500"
          />
          <span>导入后自动提取</span>
        </label>
      </div>

      {err && (
        <div className="rf-banner bad justify-between">
          <span>{err}</span>
          <button type="button" onClick={() => setErr(null)} className="rf-btn sm icon ghost">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
      {warnings.length > 0 && (
        <div className="rf-banner warn text-[11px]">{warnings.join(' | ')}</div>
      )}
      {referenceMatrix &&
        cavityConfig.filterKind === 'coaxial_cavity' &&
        cavityConfig.crossCouplingStyle === 'inductive_iris' &&
        (() => {
          const nOrd = referenceMatrix.length - 2
          for (let i = 1; i <= nOrd; i++) {
            for (let j = i + 2; j <= nOrd; j++) {
              if (referenceMatrix[i][j] < -1e-4) return true
            }
          }
          return false
        })() && (
          <div className="rf-banner warn text-[11px]">
            <span>
              极性提示：目标矩阵含负交叉耦合（如 M25 &lt; 0），但当前 ② 物理与3D 为「感性开窗」（产生正耦合），可能导致传输零点消失及拐角腔提取失真；建议切为「电容飞杆探针」。
            </span>
          </div>
        )}

      {filterFamily === 'planar_lpf' && (
        <div className="rf-banner warn text-[11px]">
          <span>
            拓扑提示：当前为平面低通 (LPF) 非谐振分布参数结构，带通耦合矩阵提取与机械螺钉调谐不适用；可使用下方多曲线叠加与时域门控核验实测 S2P，或在阶段 ③ 运行宽带 ASM 自动优化。
          </span>
        </div>
      )}

      {!result && (
        <div
          className="flex flex-1 items-center justify-center rounded-[7px] p-6"
          style={{ background: 'var(--s2)', border: '1px dashed var(--ln2)' }}
        >
          <div className="max-w-md text-center space-y-3">
            <div className="text-sm font-semibold" style={{ color: 'var(--t0)' }}>
              {filterFamily === 'coaxial_cavity'
                ? '耦合矩阵提取与物理螺钉反演诊断'
                : filterFamily === 'waveguide_iris'
                  ? '矩形波导耦合矩阵提取与腔长/膜片修正诊断'
                  : filterFamily === 'siw_cavity'
                    ? 'SIW 耦合矩阵提取与腔体/窗宽改版修寸诊断'
                    : filterFamily === 'planar_lpf'
                      ? '平面低通实测 S2P 核验与时域去夹具诊断'
                      : '平面微带耦合矩阵提取与 Rev2 走线/缝隙改版诊断'}
            </div>
            <p className="text-xs leading-relaxed" style={{ color: 'var(--t2)' }}>
              {filterFamily === 'coaxial_cavity'
                ? '直接从当前打开的 Ansys HFSS 窗口拉取 S2P 或导入矢网实测文件，自动执行端口相位去嵌与失谐矩阵反演，并结合 ② 窗与螺钉 当前腔体给出每腔精确螺钉建议与一键回写。'
                : filterFamily === 'waveguide_iris'
                  ? '拉取 Ansys HFSS S2P 或导入矢网实测文件，执行端口相位去嵌与耦合矩阵反演，精准定位各波导谐振腔频偏 Δf 与感性膜片耦合误差 ΔM。'
                  : filterFamily === 'planar_lpf'
                    ? '平面低通采用高低阻节/支节分布实现，无谐振腔调谐螺钉；可加载 HFSS/实测 .s2p 并在下方工作台执行多曲线对比与时域门控去夹具。'
                    : '直接从当前打开的 Ansys HFSS 窗口拉取 S2P 或导入矢网实测文件，自动执行端口相位去嵌与耦合矩阵提取，并在下方生成 Rev2 走线/缝隙/腔体物理修寸清单与 DXF/Gerber 改版文件。'}
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
              <button
                type="button"
                disabled={loading || pullingHfss}
                title={loading || pullingHfss ? '当前已有拉取或提取任务正在运行' : '从当前打开的 HFSS 窗口导出 S2P 并立即执行诊断'}
                onClick={() => void handlePullFromHfss('active_com')}
                className="rf-btn pri"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${pullingHfss ? 'animate-spin' : ''}`} />
                {pullingHfss ? '正在拉取 HFSS...' : '⚡ 一键同步当前 HFSS 结果'}
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="rf-btn acc"
                title="导入本地 .s2p 测量或仿真文件"
              >
                <Upload className="h-3.5 w-3.5" /> 导入本地 .s2p
              </button>
              <button
                type="button"
                disabled={loading || pullingHfss}
                title={loading || pullingHfss ? '当前已有拉取或提取任务正在运行' : '加载本地最近一次 HFSS 导出作业的 .s2p'}
                onClick={() => void handlePullFromHfss('latest_job')}
                className="rf-btn"
              >
                <History className="h-3.5 w-3.5" /> 最近 HFSS 作业
              </button>
              <button
                type="button"
                disabled={loading || !referenceMatrix}
                title={
                  loading
                    ? '当前正在执行提取，请稍候'
                    : !referenceMatrix
                      ? '请先在 ① 综合与拓扑生成理想耦合矩阵'
                      : '基于目标耦合矩阵生成合成失谐样本体验 CME 提取'
                }
                onClick={() => void handleGenerateSynthetic()}
                className="rf-btn ghost"
              >
                <Sparkles className="h-3.5 w-3.5" /> 合成样本体验
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  )
}
