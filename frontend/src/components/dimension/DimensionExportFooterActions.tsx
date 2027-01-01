import { useEffect, useRef, useState } from 'react'
import { ArrowRight, Download, Play } from 'lucide-react'
import { postJsonEnvelope } from '../../lib/apiClient'
import { downloadBase64Blob, downloadTextBlob } from '../../lib/download'
import {
  buildCircularWaveguidePayload,
  buildPlanarOrWaveguideExportPayload,
} from '../../lib/payloads/planarAndWaveguidePayload'
import {
  computeDesignFingerprint,
  isOriginSigFresh,
  useFilterStore,
} from '../../store/useFilterStore'
import type {
  CavityDesignConfig,
  FilterSpec,
  FilterWorkbenchState,
  PlanarAsmConvergedState,
} from '../../store/filterStore/types'
import type {
  DimMode,
  LpfFilterKind,
  MicrostripFilterKind,
  WaveguideModeOption,
} from './dimensionLabels'

export interface DimensionExportFooterActionsProps {
  mode: DimMode
  wgMode: WaveguideModeOption
  microstripKind: MicrostripFilterKind
  lpfKind: LpfFilterKind
  planarKind: MicrostripFilterKind | LpfFilterKind
  supportsPlanarBlueprint: boolean
  loading: boolean
  isSynthesizing: boolean
  matrixReady: boolean
  spec: FilterSpec
  activeMatrix: number[][] | null
  cavityConfig: CavityDesignConfig
  er: number
  heightMm: number
  planarAsmConverged: PlanarAsmConvergedState | null
  onRunDimension: () => void
  setCavityConfig: FilterWorkbenchState['setCavityConfig']
  setActiveStage: FilterWorkbenchState['setActiveStage']
  setActiveTab: FilterWorkbenchState['setActiveTab']
  onError: (msg: string | null) => void
  notify: FilterWorkbenchState['notify']
}

export function DimensionExportFooterActions({
  mode,
  wgMode,
  microstripKind,
  lpfKind,
  planarKind,
  supportsPlanarBlueprint,
  loading,
  isSynthesizing,
  matrixReady,
  spec,
  activeMatrix,
  cavityConfig,
  er,
  heightMm,
  planarAsmConverged,
  onRunDimension,
  setCavityConfig,
  setActiveStage,
  setActiveTab,
  onError,
  notify,
}: DimensionExportFooterActionsProps) {
  const [quickExportBusy, setQuickExportBusy] = useState<string | null>(null)
  const quickExportAbortRef = useRef<AbortController | null>(null)
  const planarAsmConvergedOriginSig = useFilterStore((s) => s.planarAsmConvergedOriginSig)
  const activeMatrixForFp = useFilterStore((s) => s.activeMatrix)
  const freshPlanarAsmConverged = isOriginSigFresh(
    planarAsmConvergedOriginSig,
    computeDesignFingerprint(spec, activeMatrixForFp),
  )
    ? planarAsmConverged
    : null

  useEffect(() => {
    return () => {
      quickExportAbortRef.current?.abort()
      quickExportAbortRef.current = null
    }
  }, [])

  useEffect(() => {
    quickExportAbortRef.current?.abort()
    quickExportAbortRef.current = null
    setQuickExportBusy(null)
  }, [mode, wgMode, cavityConfig.filterKind])

  return (
    <div className="pt-1 flex flex-col gap-1.5">
      <button
        type="button"
        disabled={loading || (mode !== 'lpf' && isSynthesizing)}
        onClick={onRunDimension}
        className="rf-btn pri justify-center w-full"
      >
        <Play className="w-3 h-3 fill-current" />
        {loading ? '计算尺寸中...' : '生成完整加工尺寸表'}
      </button>
      {mode === 'waveguide' && wgMode === 'rect' ? (
        <button
          type="button"
          onClick={() => {
            setCavityConfig({ filterKind: 'waveguide_iris' })
            setActiveStage('hfss')
          }}
          className="rf-btn sm acc justify-between w-full"
          title="带着当前矩形波导膜片参数进入阶段 ③ 启动 HFSS 全波 Auto-ASM 或 openEMS/Palace 仿真"
        >
          <span>进入 ③ 矩形波导全波仿真中心</span>
          <ArrowRight className="w-3 h-3" />
        </button>
      ) : mode === 'waveguide' && wgMode === 'circular' ? (
        <div className="space-y-1.5">
          <button
            type="button"
            disabled={quickExportBusy !== null || !matrixReady}
            onClick={async () => {
              quickExportAbortRef.current?.abort()
              const ctrl = new AbortController()
              quickExportAbortRef.current = ctrl
              setQuickExportBusy('step')
              onError(null)
              try {
                const { data } = await postJsonEnvelope<{ export_content?: string }>(
                  '/api/v1/dimension/waveguide',
                  {
                    ...buildCircularWaveguidePayload(spec, activeMatrix, cavityConfig),
                    export_fmt: 'step',
                  },
                  { signal: ctrl.signal, fallbackError: '圆波导 STEP 导出失败', timeoutMs: 45_000 },
                )
                if (ctrl.signal.aborted) return
                if (!data?.export_content?.trim()) {
                  throw new Error('后端返回的圆波导 STEP 内容为空')
                }
                const filename = `circular_wg_te111_N${spec.order}.step`
                downloadTextBlob(filename, data.export_content, 'application/step;charset=utf-8')
                notify('success', `已导出 ${filename}`)
              } catch (e) {
                if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
                const msg = e instanceof Error ? e.message : '圆波导 STEP 导出失败'
                onError(msg)
                notify('error', '圆波导 STEP 导出失败', msg)
              } finally {
                if (quickExportAbortRef.current === ctrl) {
                  quickExportAbortRef.current = null
                  setQuickExportBusy(null)
                }
              }
            }}
            className="rf-btn sm acc justify-center w-full"
          >
            <Download className="w-3 h-3" />
            <span>{quickExportBusy === 'step' ? '生成 STEP...' : '导出圆波导整机 3D STEP'}</span>
          </button>
          <button
            type="button"
            onClick={() => setActiveStage('hfss')}
            className="rf-btn sm ghost justify-between w-full"
          >
            <span>③ 圆波导仿真与工程交付</span>
            <ArrowRight className="w-3 h-3" />
          </button>
        </div>
      ) : (
        <div className="space-y-1.5">
          <button
            type="button"
            onClick={() => {
              const targetKind = mode === 'lpf' ? lpfKind : microstripKind
              setCavityConfig({
                filterKind: targetKind,
                substrateEr: er,
                substrateHeightMm: heightMm,
              })
              setActiveTab('em_3d')
            }}
            className="rf-btn sm acc justify-between w-full"
            title="进入完整 3D 装配、2D 制板工程图、Gerber/DXF/STEP 导出与单次 HFSS/开源 EM 工作台"
          >
            <span>
              {mode === 'lpf'
                ? '进入 LPF 3D / 2D出图 / 全波工作台'
                : '进入微带 3D / 2D出图 / 全波工作台'}
            </span>
            <ArrowRight className="w-3 h-3" />
          </button>
          {supportsPlanarBlueprint && (
            <div className="grid grid-cols-3 gap-1">
              {(
                [
                  ['gerber_zip', 'Gerber.zip'],
                  ['dxf', '2D .DXF'],
                  ['step', '3D .STEP'],
                ] as const
              ).map(([fmt, lbl]) => (
                <button
                  key={fmt}
                  type="button"
                  disabled={quickExportBusy !== null || !matrixReady}
                  onClick={async () => {
                    quickExportAbortRef.current?.abort()
                    const ctrl = new AbortController()
                    quickExportAbortRef.current = ctrl
                    setQuickExportBusy(fmt)
                    onError(null)
                    try {
                      const { payload, usedConverged } = buildPlanarOrWaveguideExportPayload({
                        cavityConfig,
                        spec,
                        refMatrix: activeMatrix,
                        filterKindOverride: planarKind,
                        substrateErOverride: er,
                        substrateHeightOverride: heightMm,
                        planarAsmConverged: freshPlanarAsmConverged,
                        fmt,
                      })
                      const { data } = await postJsonEnvelope<{
                        filename?: string
                        content?: string
                        content_b64?: string
                      }>('/api/v1/em/geometry/export', payload, {
                        signal: ctrl.signal,
                        timeoutMs: 45_000,
                        fallbackError: `${lbl} 导出失败`,
                      })
                      if (ctrl.signal.aborted) return
                      if (fmt === 'gerber_zip') {
                        if (!data?.content_b64?.trim()) {
                          throw new Error('后端返回的 Gerber 制板包内容为空')
                        }
                        const filename = data.filename || `${planarKind}_N${spec.order}_gerber_pack.zip`
                        downloadBase64Blob(filename, data.content_b64, 'application/zip')
                        notify(
                          'success',
                          `已导出 ${filename}`,
                          usedConverged ? '已锁定 Auto-ASM 收敛尺寸' : undefined,
                        )
                      } else {
                        if (!data?.content?.trim()) {
                          throw new Error(`后端返回的 ${lbl} 内容为空`)
                        }
                        const filename = data.filename || `${planarKind}.${fmt}`
                        downloadTextBlob(filename, data.content)
                        notify(
                          'success',
                          `已导出 ${filename}`,
                          usedConverged ? '已锁定 Auto-ASM 收敛尺寸' : undefined,
                        )
                      }
                    } catch (e) {
                      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
                      const msg = e instanceof Error ? e.message : `${lbl} 导出失败`
                      onError(msg)
                      notify('error', `${lbl} 导出失败`, msg)
                    } finally {
                      if (quickExportAbortRef.current === ctrl) {
                        quickExportAbortRef.current = null
                        setQuickExportBusy(null)
                      }
                    }
                  }}
                  className="rf-btn sm ghost justify-center text-[10px] px-1"
                  title={`一键导出 ${lbl}`}
                >
                  <Download className="w-3 h-3 shrink-0" />
                  {quickExportBusy === fmt ? '...' : lbl}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
