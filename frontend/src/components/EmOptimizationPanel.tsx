import { useEffect, useMemo, useRef, useState } from 'react'
import { buildCircularWaveguidePayload } from '../lib/payloads/planarAndWaveguidePayload'
import { OpenSourceEmCard } from './em/OpenSourceEmCard'
import { X } from 'lucide-react'
import { useFilterStore } from '../store/useFilterStore'
import { CoaxStage2Workbench } from './em/CoaxStage2Workbench'
import { CoaxStage3HfssHub } from './em/CoaxStage3HfssHub'
import { DfmLintBar } from './em/DfmLintBar'
import { EmWorkbenchProvider } from './em/EmWorkbenchContext'
import { HfssCompanionDrawer } from './em/HfssCompanionDrawer'
import { PlanarAndCoTuneDesk } from './em/PlanarAndCoTuneDesk'
import { PlanarAutoAsmPanel } from './em/PlanarAutoAsmPanel'
import { useEmWorkbenchController } from './em/useEmWorkbenchController'

export function EmOptimizationPanel({ isActiveVisible = true }: { isActiveVisible?: boolean }) {
  const circular = useFilterStore((s) =>
    s.cavityConfig.filterKind === 'waveguide_iris' && s.cavityConfig.waveguideMode === 'circular',
  )
  if (circular) return <CircularWaveguideDelivery isActiveVisible={isActiveVisible} />
  return <EmWorkbench isActiveVisible={isActiveVisible} />
}

function CircularWaveguideDelivery({ isActiveVisible }: { isActiveVisible: boolean }) {
  const spec = useFilterStore((s) => s.spec)
  const config = useFilterStore((s) => s.cavityConfig)
  const setActiveStage = useFilterStore((s) => s.setActiveStage)
  const setExportCenterOpen = useFilterStore((s) => s.setExportCenterOpen)
  const ready = useFilterStore((s) =>
    !s.staleStages.synth && !s.isSynthesizing && s.activeMatrix?.length === s.spec.order + 2,
  )

  return (
    <div className={isActiveVisible ? 'h-full overflow-auto p-3 space-y-3' : 'hidden'}>
      <div className="flex items-center flex-wrap gap-2">
        <h2 className="font-semibold mr-auto">
          圆波导 TE₁₁₁ · {config.circularDualMode ? '正交双模' : '单模'} · {spec.order} 阶
        </h2>
        <button className="rf-btn sm" onClick={() => setActiveStage('em')}>返回尺寸与 3D</button>
        <button className="rf-btn sm pri" onClick={() => setExportCenterOpen(true)}>工程交付包</button>
      </div>
      <p className="text-xs" style={{ color: 'var(--t2)' }}>
        圆波导支持 openEMS 和 Palace。HFSS Auto-ASM 适用于矩形波导。
      </p>
      {ready ? (
        <OpenSourceEmCard
          filterKind="waveguide_circular"
          centerFreqMhz={spec.center_freq_mhz}
          bandwidthMhz={spec.bandwidth_mhz}
          buildGeometryPayload={() => {
            const state = useFilterStore.getState()
            return buildCircularWaveguidePayload(state.spec, state.activeMatrix, state.cavityConfig)
          }}
        />
      ) : (
        <div className="rf-banner">请先综合当前设计指标，再生成仿真包。</div>
      )}
    </div>
  )
}

function EmWorkbench({ isActiveVisible }: { isActiveVisible: boolean }) {
  const ctx = useEmWorkbenchController(isActiveVisible)
  // Stabilize the Provider value: the controller returns a fresh object literal each render,
  // so reuse the previous reference whenever every top-level field is Object.is-equal.
  const ctxFieldValues = Object.values(ctx)
  const providerValue = useMemo(() => ctx, ctxFieldValues)
  const {
    err,
    isHfssStage,
    isCoaxHfssStage,
    refMatrix,
    filterKind,
    setActiveStage,
    dfmLintItems,
    coTuneSplitOpen,
    hfssDrawerOpen,
  } = ctx

  const [dismissedErr, setDismissedErr] = useState<string | null>(null)
  const prevErrRef = useRef<string | null>(err)
  const prevViewCtxRef = useRef({ filterKind, isHfssStage })

  useEffect(() => {
    if (err !== prevErrRef.current) {
      prevErrRef.current = err
      setDismissedErr(null)
    }
  }, [err])

  // Dismiss stale error banners ONLY on real view context transitions (never on initial mount!)
  useEffect(() => {
    const prev = prevViewCtxRef.current
    if (prev.filterKind !== filterKind || prev.isHfssStage !== isHfssStage) {
      prevViewCtxRef.current = { filterKind, isHfssStage }
      if (err) {
        setDismissedErr(err)
      }
    }
  }, [filterKind, isHfssStage, err])

  const visibleErr = err && err !== dismissedErr ? err : null

  return (
    <EmWorkbenchProvider value={providerValue}>
      <div
        className="relative flex h-full flex-col overflow-hidden text-xs"
        style={{ background: 'var(--s0)' }}
      >
        {visibleErr && (
          <div
            role="alert"
            className="rf-banner bad mx-2 mt-1.5 shrink-0 flex items-start justify-between gap-2"
          >
            <span className="min-w-0 break-words leading-snug">{visibleErr}</span>
            <button
              type="button"
              onClick={() => setDismissedErr(visibleErr)}
              className="rf-btn sm icon ghost shrink-0"
              title="关闭此错误提示"
              aria-label="关闭此错误提示"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Main Zero-Scroll EM Workspace Body */}
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          {filterKind !== 'coaxial_cavity' && (
            <div
              className={
                isHfssStage && !isCoaxHfssStage
                  ? 'flex-1 min-h-0 flex flex-col overflow-hidden'
                  : 'hidden'
              }
            >
              <PlanarAutoAsmPanel
                refMatrix={refMatrix}
                isActiveOwner
                onBackToStage2={() => {
                  const st = useFilterStore.getState()
                  if (filterKind === 'waveguide_iris') {
                    st.setDimensionFormat('waveguide')
                    st.setActiveTab('dimension')
                    st.setActiveStage('em')
                  } else {
                    st.setActiveTab('em_3d')
                    setActiveStage('em')
                  }
                }}
              />
            </div>
          )}

          {isCoaxHfssStage && <CoaxStage3HfssHub />}

          {!isHfssStage && filterKind === 'coaxial_cavity' && !coTuneSplitOpen && (
            <CoaxStage2Workbench />
          )}

          {!isHfssStage && (filterKind !== 'coaxial_cavity' || coTuneSplitOpen) && (
            <PlanarAndCoTuneDesk />
          )}
        </div>

        {/* V6 Always-Visible Single-Line Docked DFM Engineering Lint & 1-Click Auto-Fix Bar ([P7]) */}
        {filterKind === 'coaxial_cavity' && <DfmLintBar items={dfmLintItems} />}

        {/* V7 Co-Tune Split-View Right-Sliding HFSS Companion Drawer */}
        {filterKind === 'coaxial_cavity' && coTuneSplitOpen && hfssDrawerOpen && (
          <HfssCompanionDrawer />
        )}
      </div>
    </EmWorkbenchProvider>
  )
}
