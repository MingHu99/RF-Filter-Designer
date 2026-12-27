import type { CSSProperties } from 'react'
import type {
  CavityDesignConfig,
  FilterSpec,
  FilterWorkbenchState,
  PlanarAsmConvergedState,
} from '../../store/filterStore/types'
import { ScrubNumericField } from '../NumericInput'
import type { SubstrateCatalogPayload, SubstratePresetItem } from '../em/emTypes'
import { DimensionExportFooterActions } from './DimensionExportFooterActions'
import type {
  DimMode,
  LpfFilterKind,
  MicrostripFilterKind,
  WaveguideModeOption,
} from './dimensionLabels'

export interface DimensionInspectorSidebarProps {
  dimInspW: number
  mode: DimMode
  wgMode: WaveguideModeOption
  circDualMode: boolean
  microstripKind: MicrostripFilterKind
  lpfKind: LpfFilterKind
  planarKind: MicrostripFilterKind | LpfFilterKind
  supportsPlanarBlueprint: boolean
  spec: FilterSpec
  lpfCutoffMhz: number
  specDirty: boolean
  isSynthesizing: boolean
  loading: boolean
  matrixReady: boolean
  activeMatrix: number[][] | null
  cavityConfig: CavityDesignConfig
  er: number
  heightMm: number
  substrateCatalog: SubstrateCatalogPayload | null
  activeSubstratePreset: SubstratePresetItem | undefined
  customThicknessMode: boolean
  planarAsmConverged: PlanarAsmConvergedState | null
  err: string | null
  onSpecEdit: (patch: Partial<FilterSpec>) => void
  onLpfCutoffChange: (v: number) => void
  onApplySpecAndSynth: () => void
  onSubstratePresetChange: (presetId: string) => void
  onCustomThicknessModeChange: (custom: boolean) => void
  onClearResult: () => void
  onClearResultAndSig: () => void
  onRunDimension: () => void
  setCavityConfig: FilterWorkbenchState['setCavityConfig']
  setActiveStage: FilterWorkbenchState['setActiveStage']
  setActiveTab: FilterWorkbenchState['setActiveTab']
  onError: (msg: string | null) => void
  notify: FilterWorkbenchState['notify']
}

export function DimensionInspectorSidebar({
  dimInspW,
  mode,
  wgMode,
  circDualMode,
  microstripKind,
  lpfKind,
  planarKind,
  supportsPlanarBlueprint,
  spec,
  lpfCutoffMhz,
  specDirty,
  isSynthesizing,
  loading,
  matrixReady,
  activeMatrix,
  cavityConfig,
  er,
  heightMm,
  substrateCatalog,
  activeSubstratePreset,
  customThicknessMode,
  planarAsmConverged,
  err,
  onSpecEdit,
  onLpfCutoffChange,
  onApplySpecAndSynth,
  onSubstratePresetChange,
  onCustomThicknessModeChange,
  onClearResult,
  onClearResultAndSig,
  onRunDimension,
  setCavityConfig,
  setActiveStage,
  setActiveTab,
  onError,
  notify,
}: DimensionInspectorSidebarProps) {
  return (
    <aside
      className="rf-insp rf-insp-lg shrink-0 overflow-y-auto p-2.5 space-y-2.5 border-r-0"
      style={{ '--pane-w': `${dimInspW}px` } as CSSProperties}
    >
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <span
            className="text-[10.5px] font-semibold uppercase tracking-wide"
            style={{ color: 'var(--t3)' }}
          >
            电气目标与阶数
          </span>
          {specDirty && <span className="rf-tag am text-[9.5px]">待综合</span>}
        </div>
        <ScrubNumericField
          label="滤波器阶数 N"
          min={2}
          max={16}
          step={1}
          integer
          value={spec.order}
          onChange={(v) => onSpecEdit({ order: Math.round(v) })}
          inputWidthClass="w-[84px]"
        />
        {mode === 'lpf' ? (
          <ScrubNumericField
            label="截止频率 f_c"
            unit="MHz"
            min={10}
            max={100000}
            step={50}
            precision={1}
            value={lpfCutoffMhz}
            onChange={onLpfCutoffChange}
            inputWidthClass="w-[96px]"
          />
        ) : (
          <>
            <ScrubNumericField
              label="中心频率 f₀"
              unit="MHz"
              min={50}
              max={300000}
              step={100}
              precision={1}
              value={spec.center_freq_mhz}
              onChange={(v) => onSpecEdit({ center_freq_mhz: v })}
              inputWidthClass="w-[96px]"
            />
            <ScrubNumericField
              label="通带带宽 BW"
              unit="MHz"
              min={1}
              max={100000}
              step={10}
              precision={1}
              value={spec.bandwidth_mhz}
              onChange={(v) => onSpecEdit({ bandwidth_mhz: v })}
              inputWidthClass="w-[96px]"
            />
          </>
        )}
        <ScrubNumericField
          label="回波损耗 RL"
          unit="dB"
          min={8}
          max={40}
          step={1}
          precision={1}
          value={spec.return_loss_db}
          onChange={(v) => onSpecEdit({ return_loss_db: v })}
          inputWidthClass="w-[84px]"
        />
        {specDirty && (
          <button
            type="button"
            disabled={isSynthesizing}
            onClick={onApplySpecAndSynth}
            className="rf-btn sm acc justify-center w-full"
          >
            {isSynthesizing ? '综合矩阵中...' : '应用指标并更新耦合矩阵'}
          </button>
        )}
      </div>

      <div className="border-t pt-2.5 space-y-2" style={{ borderColor: 'var(--ln)' }}>
        <div
          className="text-[10.5px] font-semibold uppercase tracking-wide"
          style={{ color: 'var(--t3)' }}
        >
          关键物理参数
        </div>

        {mode === 'microstrip' && (
          <div className="space-y-2">
            <label className="block space-y-1">
              <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                微带物理拓扑
              </span>
              <select
                value={microstripKind}
                onChange={(e) => {
                  setCavityConfig({ filterKind: e.target.value as typeof cavityConfig.filterKind })
                  onClearResult()
                }}
                className="rf-inp w-full"
              >
                <option value="microstrip_coupled_line">平行耦合线 (Coupled-Line)</option>
                <option value="microstrip_hairpin">发夹滤波器 (Hairpin)</option>
                <option value="microstrip_open_loop">微带开环谐振器 (Open-Loop)</option>
                <option value="microstrip_interdigital">交指通孔滤波器 (Interdigital)</option>
                <option value="microstrip_stub_lc">支节 LC 谐振器 (Stub-LC)</option>
              </select>
            </label>
            {microstripKind === 'microstrip_stub_lc' && (
              <div className="grid grid-cols-1 gap-1.5">
                <ScrubNumericField
                  label="感性支节 Z_L"
                  unit="Ω"
                  min={40}
                  max={120}
                  step={5}
                  precision={0}
                  value={cavityConfig.stubIndZOhm}
                  onChange={(v) => setCavityConfig({ stubIndZOhm: v })}
                  inputWidthClass="w-[82px]"
                />
                <ScrubNumericField
                  label="容性头 Z_C"
                  unit="Ω"
                  min={15}
                  max={60}
                  step={2}
                  precision={0}
                  value={cavityConfig.stubCapZOhm}
                  onChange={(v) => setCavityConfig({ stubCapZOhm: v })}
                  inputWidthClass="w-[82px]"
                />
              </div>
            )}
            {(microstripKind === 'microstrip_coupled_line' ||
              microstripKind === 'microstrip_hairpin') && (
              <label className="block space-y-1">
                <span
                  className="text-[11px]"
                  style={{ color: 'var(--t2)' }}
                  title="当端耦间隙低于印制板蚀刻极限（如 0.08 mm）时，自动改用 50Ω 抽头馈电消除首尾细缝"
                >
                  馈电方式 (防细缝)
                </span>
                <select
                  value={cavityConfig.microstripFeedMode}
                  onChange={(e) => {
                    setCavityConfig({
                      microstripFeedMode: e.target.value as typeof cavityConfig.microstripFeedMode,
                    })
                    onClearResult()
                  }}
                  className="rf-inp w-full"
                >
                  <option value="auto">自动防细缝 (&lt; 极限自动转抽头)</option>
                  <option value="tapped">50Ω 抽头馈电 (Tapped-Line)</option>
                  <option value="coupled">端耦臂馈电 (Edge-Coupled)</option>
                </select>
              </label>
            )}
          </div>
        )}

        {mode === 'lpf' && (
          <div className="space-y-2">
            <label className="block space-y-1">
              <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                低通平面拓扑 (工程模型)
              </span>
              <select
                value={lpfKind}
                onChange={(e) => {
                  const nextKind = e.target.value as typeof cavityConfig.filterKind
                  setCavityConfig(
                    nextKind === 'microstrip_spiral_lc'
                      ? { filterKind: nextKind, spiralShape: 't_stub' }
                      : { filterKind: nextKind },
                  )
                  onClearResult()
                }}
                className="rf-inp w-full"
              >
                <option value="microstrip_stepped_lpf">高低阻抗阶跃 LPF (Stepped-Z)</option>
                <option value="microstrip_radial_stub">扇形/蝴蝶支节电容 LPF (Radial Stub)</option>
                <option value="microstrip_spiral_lc">半集总 T 形支节 LC LPF (Semi-Lumped T-Stub)</option>
              </select>
            </label>
            {lpfKind === 'microstrip_radial_stub' && (
              <div className="space-y-1.5">
                <ScrubNumericField
                  label="扇形张角 α"
                  unit="°"
                  min={35}
                  max={115}
                  step={5}
                  precision={0}
                  value={cavityConfig.radialAngleDeg}
                  onChange={(v) => setCavityConfig({ radialAngleDeg: v })}
                  inputWidthClass="w-[76px]"
                />
                <label
                  className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer"
                  style={{ color: 'var(--t1)' }}
                >
                  <input
                    type="checkbox"
                    checked={cavityConfig.radialButterfly}
                    onChange={(e) => setCavityConfig({ radialButterfly: e.target.checked })}
                  />
                  <span>蝴蝶双扇对称 (高次模抑制)</span>
                </label>
              </div>
            )}
            <div className="grid grid-cols-1 gap-1.5">
              <ScrubNumericField
                label="感性线 Z_H"
                unit="Ω"
                min={65}
                max={160}
                step={5}
                precision={0}
                value={cavityConfig.lpfZHighOhm}
                onChange={(v) => setCavityConfig({ lpfZHighOhm: v })}
                inputWidthClass="w-[82px]"
              />
              {lpfKind !== 'microstrip_radial_stub' && (
                <ScrubNumericField
                  label="容性线 Z_L"
                  unit="Ω"
                  min={12}
                  max={40}
                  step={2}
                  precision={0}
                  value={cavityConfig.lpfZLowOhm}
                  onChange={(v) => setCavityConfig({ lpfZLowOhm: v })}
                  inputWidthClass="w-[82px]"
                />
              )}
            </div>
          </div>
        )}

        {(mode === 'microstrip' || mode === 'lpf') && (
          <ScrubNumericField
            label="PCB 极限线距"
            title="印制板极限蚀刻线宽/缝宽能力（常规精密射频 PCB 约 0.08 mm）；超限时自动切换抽头或放宽 LPF 高阻线宽"
            unit="mm"
            min={0.025}
            max={0.5}
            step={0.01}
            precision={3}
            value={cavityConfig.pcbMinGapMm}
            onChange={(v) => setCavityConfig({ pcbMinGapMm: v })}
            inputWidthClass="w-[88px]"
          />
        )}

        {mode === 'waveguide' && (
          <div className="space-y-1.5">
            <label className="block space-y-1">
              <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                波导结构类型
              </span>
              <select
                value={wgMode}
                onChange={(e) => {
                  const nextWg = e.target.value as 'rect' | 'circular'
                  onClearResultAndSig()
                  setCavityConfig({ filterKind: 'waveguide_iris', waveguideMode: nextWg })
                }}
                className="rf-inp w-full"
              >
                <option value="rect">标准矩形波导感性膜片 (TE₁₀)</option>
                <option value="circular">圆波导直连膜片腔 (TE₁₁₁)</option>
              </select>
            </label>
            <div
              className="flex items-center justify-between text-[10px] px-0.5"
              style={{ color: 'var(--t3)' }}
            >
              <span>基片集成波导 (SIW) 已归属平面 PCB 族</span>
              <button
                type="button"
                onClick={() => {
                  setCavityConfig({ filterKind: 'siw_cavity' })
                  setActiveTab('em_3d')
                }}
                className="underline cursor-pointer"
                style={{ color: 'var(--ac)' }}
              >
                前往平面 SIW →
              </button>
            </div>
            {wgMode === 'circular' && (
              <label
                className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer"
                style={{ color: 'var(--t1)' }}
                title="启用正交双模 TE₁₁₁ 极化调谐螺钉（0°/90°），用于紧凑双模椭圆响应圆波导腔"
              >
                <input
                  type="checkbox"
                  checked={circDualMode}
                  onChange={(e) => setCavityConfig({ circularDualMode: e.target.checked })}
                />
                <span>正交双模 TE₁₁₁ 调谐螺钉 (Dual-Mode)</span>
              </label>
            )}
          </div>
        )}

        {(mode === 'microstrip' || mode === 'lpf') && (
          <div className="space-y-2">
            <label className="block space-y-1">
              <span className="text-[11px]" style={{ color: 'var(--t2)' }}>
                商业射频板材 (Substrate)
              </span>
              <select
                value={cavityConfig.substratePreset}
                onChange={(e) => onSubstratePresetChange(e.target.value)}
                className="rf-inp w-full"
              >
                {(substrateCatalog?.substrates ?? []).map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name} (εr={s.er}, tanδ={s.tan_d})
                  </option>
                ))}
                <option value="custom">自定义介质 (Custom)</option>
              </select>
            </label>

            <ScrubNumericField
              label="介电常数 εr"
              min={1}
              max={100}
              step={0.05}
              precision={2}
              value={er}
              onChange={(v) => setCavityConfig({ substratePreset: 'custom', substrateEr: v })}
            />

            {activeSubstratePreset && activeSubstratePreset.standard_thicknesses_mm.length > 0 ? (
              (() => {
                const stdList = activeSubstratePreset.standard_thicknesses_mm
                const matchedStd = stdList.find((th) => Math.abs(heightMm - th) < 1e-3)
                const isCustomH = customThicknessMode || matchedStd === undefined
                return (
                  <div className="space-y-1.5">
                    <div className="rf-nf">
                      <span className="lab">基片厚度 h</span>
                      <select
                        value={isCustomH ? 'custom' : String(matchedStd)}
                        onChange={(e) => {
                          const raw = e.target.value
                          if (raw === 'custom') {
                            onCustomThicknessModeChange(true)
                          } else {
                            onCustomThicknessModeChange(false)
                            setCavityConfig({ substrateHeightMm: Number(raw) })
                          }
                        }}
                        className="rf-inp w-full"
                      >
                        {stdList.map((th) => (
                          <option key={th} value={String(th)}>
                            {th} mm
                          </option>
                        ))}
                        <option value="custom">自定义...</option>
                      </select>
                    </div>
                    {isCustomH && (
                      <ScrubNumericField
                        label="自定义厚度 h"
                        unit="mm"
                        min={0.05}
                        max={20}
                        step={0.05}
                        precision={3}
                        value={heightMm}
                        onChange={(v) => setCavityConfig({ substrateHeightMm: v })}
                      />
                    )}
                  </div>
                )
              })()
            ) : (
              <ScrubNumericField
                label="基片厚度 h"
                unit="mm"
                min={0.05}
                max={20}
                step={0.05}
                precision={3}
                value={heightMm}
                onChange={(v) => setCavityConfig({ substrateHeightMm: v })}
              />
            )}
          </div>
        )}

        <DimensionExportFooterActions
          mode={mode}
          wgMode={wgMode}
          microstripKind={microstripKind}
          lpfKind={lpfKind}
          planarKind={planarKind}
          supportsPlanarBlueprint={supportsPlanarBlueprint}
          loading={loading}
          isSynthesizing={isSynthesizing}
          matrixReady={matrixReady}
          spec={spec}
          activeMatrix={activeMatrix}
          cavityConfig={cavityConfig}
          er={er}
          heightMm={heightMm}
          planarAsmConverged={planarAsmConverged}
          onRunDimension={onRunDimension}
          setCavityConfig={setCavityConfig}
          setActiveStage={setActiveStage}
          setActiveTab={setActiveTab}
          onError={onError}
          notify={notify}
        />
      </div>

      {err && <div className="rf-banner bad">{err}</div>}
    </aside>
  )
}
