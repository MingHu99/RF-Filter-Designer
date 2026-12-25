import { useMemo } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { computeLiveKpis } from '../../lib/rfMetrics'
import { useFilterStore } from '../../store/useFilterStore'

export interface TopKpiStripProps {
  mixedQu: number
  housingShort: string
  postShort: string
}

/**
 * Isolated high-frequency topbar KPI strip.
 * Subscribes directly to `response` so WebSocket tuning frames only re-render this small strip
 * instead of the entire 1,300-line App shell.
 */
export function TopKpiStrip({ mixedQu, housingShort, postShort }: TopKpiStripProps) {
  const {
    response,
    spec,
    polynomials,
    masks,
    activeStage,
    zenFocusMode,
    specCollapsed,
    setZenFocusMode,
    toggleSpecCollapsed,
    setSpecPeekOpen,
    filterKind,
  } = useFilterStore(
    useShallow((s) => ({
      response: s.response,
      spec: s.spec,
      polynomials: s.polynomials,
      masks: s.masks,
      activeStage: s.activeStage,
      zenFocusMode: s.zenFocusMode,
      specCollapsed: s.specCollapsed,
      setZenFocusMode: s.setZenFocusMode,
      toggleSpecCollapsed: s.toggleSpecCollapsed,
      setSpecPeekOpen: s.setSpecPeekOpen,
      filterKind: s.cavityConfig.filterKind,
    })),
  )

  const kpis = useMemo(
    () => computeLiveKpis(response, spec, polynomials, masks),
    [response, spec, polynomials, masks],
  )

  return (
    <div className="hidden lg:flex items-center min-w-0 shrink-0">
      <div className="rf-kpi">
        <span>RL</span>
        <b
          style={{
            color:
              kpis.passbandRlDb === null
                ? 'var(--t3)'
                : kpis.passbandRlDb >= spec.return_loss_db - 0.5
                  ? 'var(--ok)'
                  : 'var(--er)',
          }}
        >
          {kpis.passbandRlDb !== null ? `${kpis.passbandRlDb.toFixed(1)}` : '--'}
        </b>
      </div>

      <div className="rf-kpi hidden min-[1440px]:inline-flex">
        <span>{spec.filter_type === 'bandpass' ? 'IL' : 'DC'}</span>
        <b>{kpis.ilAtF0Db !== null ? kpis.ilAtF0Db.toFixed(2) : '--'}</b>
      </div>

      {filterKind === 'coaxial_cavity' && (
        <div
          className="rf-kpi hidden min-[1440px]:inline-flex"
          title={`壳:${housingShort} + 杆:${postShort} 混合本征 Q`}
        >
          <span>混合Qu</span>
          <b style={{ color: 'var(--ac)' }}>{mixedQu}</b>
        </div>
      )}

      <div className="rf-kpi hidden min-[1600px]:inline-flex">
        <span>{spec.filter_type === 'lowpass' ? 'fc' : 'f₀/BW'}</span>
        <b>
          {spec.filter_type === 'lowpass'
            ? `${spec.bandwidth_mhz} MHz`
            : `${spec.center_freq_mhz}/${spec.bandwidth_mhz}`}
        </b>
      </div>

      {kpis.maskEval && (
        <div className="rf-kpi">
          <button
            type="button"
            onClick={() => {
              const needsMount = zenFocusMode || specCollapsed
              if (zenFocusMode) setZenFocusMode(false)
              if (activeStage === 'synth') {
                if (specCollapsed) toggleSpecCollapsed()
              } else if (specCollapsed) {
                setSpecPeekOpen(true)
              }
              if (needsMount) {
                window.requestAnimationFrame(() => {
                  window.dispatchEvent(new CustomEvent('rf:focus-spec-masks'))
                })
              } else {
                window.dispatchEvent(new CustomEvent('rf:focus-spec-masks'))
              }
            }}
            title="点击定位并查看目标指标明细"
            className={`rf-mpill ${
              kpis.maskEval.overall === 'fail'
                ? 'bad'
                : kpis.maskEval.overall === 'uncovered'
                  ? 'warn'
                  : 'ok'
            }`}
          >
            {kpis.maskEval.passCount}/{kpis.maskEval.totalCount}{' '}
            {kpis.maskEval.overall === 'fail'
              ? 'FAIL'
              : kpis.maskEval.overall === 'uncovered'
                ? 'UNCOV'
                : 'PASS'}
          </button>
        </div>
      )}
    </div>
  )
}
