import type { EChartsOption } from 'echarts'
import { Activity, Box, FileCode2, RotateCcw, Sliders } from 'lucide-react'
import type {
  CavityDesignConfig,
  FilterSpec,
  FilterWorkbenchState,
} from '../../store/filterStore/types'
import { EChartBox } from '../EChartBox'
import type { Filter3DSceneData } from '../Filter3DViewer'
import type { ResonatorUnit3DSpec } from '../ResonatorUnit3DViewer'
import { LazyFilter3DViewer, LazyResonatorUnit3DViewer } from '../em/Lazy3DViewers'
import { Planar2DBlueprintViewer } from '../em/Planar2DBlueprintViewer'
import type {
  DimensionView3dMode,
  DimMode,
  LpfFilterKind,
  MicrostripFilterKind,
  SingleUnitSimData,
} from './dimensionLabels'

export interface DimensionPreviewSectionProps {
  mode: DimMode
  microstripKind: MicrostripFilterKind
  planarKind: MicrostripFilterKind | LpfFilterKind
  effectiveView3dMode: DimensionView3dMode
  supportsFullAssembly: boolean
  supportsPlanarBlueprint: boolean
  spec: FilterSpec
  cavityConfig: CavityDesignConfig
  planarGeometry: Record<string, unknown> | null
  assemblyScene: Filter3DSceneData | null
  assemblyBusy: boolean
  assemblyErr: string | null
  isSynthesizing: boolean
  unit3DSpec: ResonatorUnit3DSpec
  lengthDeltaMm: number
  unitSim: SingleUnitSimData | null
  unitSimBusy: boolean
  unitSimErr: string | null
  unitSimChartOption: EChartsOption
  onView3dModeChange: (mode: DimensionView3dMode) => void
  onLengthDeltaMmChange: (deltaMm: number) => void
  setCavityConfig: FilterWorkbenchState['setCavityConfig']
}

export function DimensionPreviewSection({
  mode,
  microstripKind,
  planarKind,
  effectiveView3dMode,
  supportsFullAssembly,
  supportsPlanarBlueprint,
  spec,
  cavityConfig,
  planarGeometry,
  assemblyScene,
  assemblyBusy,
  assemblyErr,
  isSynthesizing,
  unit3DSpec,
  lengthDeltaMm,
  unitSim,
  unitSimBusy,
  unitSimErr,
  unitSimChartOption,
  onView3dModeChange,
  onLengthDeltaMmChange,
  setCavityConfig,
}: DimensionPreviewSectionProps) {
  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-2.5 shrink-0">
      {/* Interactive 3D Full N-Order Assembly / Single-Unit Eigenmode Viewport */}
      <div
        className="rounded-lg flex flex-col overflow-hidden"
        style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
      >
        <div
          className="px-2.5 py-1 border-b flex flex-wrap items-center justify-between gap-1.5"
          style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
        >
          <div
            className="flex items-center gap-1.5 font-semibold text-[11px]"
            style={{ color: 'var(--t0)' }}
          >
            <Box className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
            <span>
              {effectiveView3dMode === 'assembly'
                ? `整机 N=${assemblyScene?.order ?? spec.order} 阶 3D`
                : effectiveView3dMode === 'blueprint'
                  ? '2D 制板工程蓝图 (Fit-to-Sheet)'
                  : '单谐振单元 3D 场图'}
            </span>
            {effectiveView3dMode === 'assembly' &&
              mode === 'microstrip' &&
              microstripKind === 'microstrip_coupled_line' &&
              (assemblyScene?.parts.some((p) => p.id === 'tap_riser_in') ? (
                <span
                  className="rf-tag em"
                  title="已采用 Wong 50Ω 抽头馈电消除首尾超极限细缝，仅保留内部 N-1 级宽间隙"
                >
                  抽头馈电 (规避 &lt;{cavityConfig.pcbMinGapMm}mm 细缝)
                </span>
              ) : (
                <span
                  className="rf-tag cy"
                  title="平行耦合线滤波器物理上含 N 根紫铜谐振条 + 两端金色输入/输出耦合臂（共 N+1 耦合段）"
                >
                  {assemblyScene?.order ?? spec.order} 谐振条 + 2 耦合臂
                </span>
              ))}
          </div>
          {supportsFullAssembly && (
            <div className="rf-seg">
              <button
                type="button"
                onClick={() => onView3dModeChange('assembly')}
                className={effectiveView3dMode === 'assembly' ? 'on' : ''}
              >
                整机 N 阶
              </button>
              {supportsPlanarBlueprint && (
                <button
                  type="button"
                  onClick={() => onView3dModeChange('blueprint')}
                  className={effectiveView3dMode === 'blueprint' ? 'on' : ''}
                >
                  <FileCode2 className="w-3 h-3 inline mr-0.5" />
                  2D 蓝图
                </button>
              )}
              <button
                type="button"
                onClick={() => onView3dModeChange('unit')}
                className={effectiveView3dMode === 'unit' ? 'on' : ''}
              >
                单单元场图
              </button>
            </div>
          )}
        </div>

        <div className="min-h-[256px] h-[34vh] max-h-[420px] w-full relative">
          {effectiveView3dMode === 'blueprint' ? (
            <Planar2DBlueprintViewer
              payload={planarGeometry ? { ...planarGeometry, fmt: 'svg' } : null}
              filenameBase={planarKind + '_N' + spec.order}
              className="h-full w-full"
            />
          ) : effectiveView3dMode === 'assembly' ? (
            assemblyErr ? (
              <div
                className="h-full flex flex-col items-center justify-center gap-2 px-4 text-center text-[11px]"
                style={{ color: 'var(--er)' }}
              >
                <span>{assemblyErr}</span>
                {mode === 'microstrip' && microstripKind === 'microstrip_coupled_line' && (
                  <button
                    type="button"
                    onClick={() => setCavityConfig({ filterKind: 'microstrip_hairpin' })}
                    className="rf-btn sm acc"
                  >
                    切换至微带发夹 (Hairpin) 3D
                  </button>
                )}
              </div>
            ) : assemblyScene ? (
              <LazyFilter3DViewer sceneData={assemblyScene} className="h-full w-full" />
            ) : (
              <div
                className="h-full flex items-center justify-center text-[11px]"
                style={{ color: 'var(--t3)' }}
              >
                {assemblyBusy || isSynthesizing
                  ? `正在生成 N=${spec.order} 阶 3D 整机装配...`
                  : '等待生成整机 3D 模型'}
              </div>
            )
          ) : (
            <LazyResonatorUnit3DViewer unit={unit3DSpec} className="h-full w-full" />
          )}
        </div>

        {effectiveView3dMode === 'unit' ? (
          <div
            className="px-2.5 py-1.5 border-t flex items-center gap-2 text-[11px] rf-mono"
            style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
          >
            <Sliders className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
            <span className="font-sans shrink-0" style={{ color: 'var(--t1)' }}>
              {mode === 'microstrip' ? '微带长 ΔL' : mode === 'lpf' ? '感性段 ΔL' : '腔长 Δd'}
            </span>
            <input
              type="range"
              min={spec.center_freq_mhz > 15000 ? -0.4 : -2.0}
              max={spec.center_freq_mhz > 15000 ? 0.4 : 2.0}
              step={spec.center_freq_mhz > 15000 ? 0.01 : 0.05}
              value={lengthDeltaMm}
              onChange={(e) => onLengthDeltaMmChange(Number(e.target.value))}
              className="flex-1 min-w-0 cursor-pointer"
            />
            <span className="w-16 text-right shrink-0" style={{ color: 'var(--ac)' }}>
              {lengthDeltaMm >= 0 ? '+' : ''}
              {lengthDeltaMm.toFixed(2)} mm
            </span>
            {Math.abs(lengthDeltaMm) > 1e-4 && (
              <button
                type="button"
                onClick={() => onLengthDeltaMmChange(0)}
                title="重置长度微调"
                className="rf-btn icon ghost"
              >
                <RotateCcw className="w-3 h-3" />
              </button>
            )}
          </div>
        ) : (
          <div
            className="px-2.5 py-1.5 border-t flex items-center justify-between gap-2 text-[10.5px] rf-mono"
            style={{ borderColor: 'var(--ln)', background: 'var(--s1)', color: 'var(--t2)' }}
          >
            <span>
              当前阶数 <b style={{ color: 'var(--t0)' }}>N={assemblyScene?.order ?? spec.order}</b>
              {assemblyScene ? ` · ${assemblyScene.parts.length} 个 3D 零件` : ''}
            </span>
            {assemblyBusy && <span style={{ color: 'var(--ac)' }}>更新 3D 中…</span>}
          </div>
        )}
      </div>

      {/* Single Resonator Eigenmode & Weakly-Coupled S21/S11 Chart */}
      <div
        className="rounded-lg flex flex-col overflow-hidden"
        style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
      >
        <div
          className="px-2.5 py-1.5 border-b flex flex-wrap items-center justify-between gap-2"
          style={{ borderColor: 'var(--ln)', background: 'var(--s1)' }}
        >
          <div className="flex items-center gap-1.5 font-semibold" style={{ color: 'var(--t0)' }}>
            <Activity className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
            <span>单谐振单元本征模与 S21 仿真</span>
            {unitSim && <span className="rf-tag cy">{unitSim.mode_label}</span>}
          </div>
          {unitSimBusy && (
            <span className="text-[10px] rf-mono" style={{ color: 'var(--t3)' }}>
              计算中...
            </span>
          )}
        </div>

        {unitSim && (
          <div
            className="px-2.5 py-1.5 border-b flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[11px] rf-mono"
            style={{ borderColor: 'var(--ln)' }}
          >
            <span>
              <span className="font-sans" style={{ color: 'var(--t3)' }}>
                f_res{' '}
              </span>
              <span className="font-semibold" style={{ color: 'var(--ok)' }}>
                {unitSim.f_res_mhz.toFixed(2)} MHz
              </span>
            </span>
            <span>
              <span className="font-sans" style={{ color: 'var(--t3)' }}>
                Qu{' '}
              </span>
              <span className="font-semibold" style={{ color: 'var(--ac)' }}>
                {Math.round(unitSim.unloaded_q)}
              </span>
            </span>
            <span>
              <span className="font-sans" style={{ color: 'var(--t3)' }}>
                杂散 f₂{' '}
              </span>
              <span style={{ color: 'var(--wa)' }}>
                {unitSim.f_spurious_mhz.toFixed(0)} MHz ({unitSim.spurious_ratio.toFixed(2)}×)
              </span>
            </span>
            <span>
              <span className="font-sans" style={{ color: 'var(--t3)' }}>
                BW₃dB{' '}
              </span>
              <span style={{ color: 'var(--t1)' }}>{unitSim.bw_3db_mhz.toFixed(2)} MHz</span>
            </span>
            {unitSim.tuning_sensitivity_mhz_per_mm !== null && (
              <span>
                <span className="font-sans" style={{ color: 'var(--t3)' }}>
                  灵敏度{' '}
                </span>
                <span style={{ color: 'var(--ac2)' }}>
                  {unitSim.tuning_sensitivity_mhz_per_mm.toFixed(1)} MHz/mm
                </span>
              </span>
            )}
          </div>
        )}

        <div className="min-h-[228px] h-[30vh] max-h-[380px] w-full p-1">
          {unitSimErr ? (
            <div
              className="h-full flex items-center justify-center px-3 text-center"
              style={{ color: 'var(--er)' }}
            >
              {unitSimErr}
            </div>
          ) : unitSim ? (
            <EChartBox option={unitSimChartOption} className="h-full w-full" />
          ) : (
            <div
              className="h-full flex items-center justify-center"
              style={{ color: 'var(--t3)' }}
            >
              正在计算单谐振单元本征模响应...
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
