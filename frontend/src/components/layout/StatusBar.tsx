import { RefreshCw, Wifi } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { useFilterStore } from '../../store/useFilterStore'
import { formatDualMaterialLabel } from '../em/MaterialDualSwatch'

/**
 * Isolated 20px telemetry status bar.
 * Subscribes independently to high-frequency WS latency, simulation timing, and notifications
 * so the root App shell stays render-quiet during real-time tuning.
 */
export function StatusBar() {
  const {
    wsConnected,
    wsLatencyMs,
    lastSimMs,
    health,
    spec,
    cavityConfig,
    zenFocusMode,
    uiSurface,
    notifications,
    error,
    reconnectBackend,
  } = useFilterStore(
    useShallow((s) => ({
      wsConnected: s.wsConnected,
      wsLatencyMs: s.wsLatencyMs,
      lastSimMs: s.lastSimMs,
      health: s.health,
      spec: s.spec,
      cavityConfig: s.cavityConfig,
      zenFocusMode: s.zenFocusMode,
      uiSurface: s.uiSurface,
      notifications: s.notifications,
      error: s.error,
      reconnectBackend: s.reconnectBackend,
    })),
  )

  const latestNotif = notifications[notifications.length - 1]
  // Suppress stale synthesis-error banner once a later synthesis succeeds (error === null)
  const visibleNotif =
    latestNotif && !(error === null && latestNotif.level === 'error' && latestNotif.message === '耦合矩阵综合失败')
      ? latestNotif
      : null

  return (
    <footer className="rf-sb">
      <span style={{ color: wsConnected ? 'var(--ok)' : 'var(--er)' }}>
        ● {wsConnected ? '引擎就绪' : '离线'}
      </span>
      {!wsConnected && (
        <button
          type="button"
          onClick={() => void reconnectBackend()}
          className="inline-flex items-center gap-1 px-1.5 py-0 rounded cursor-pointer font-semibold"
          style={{
            background: 'var(--er-s)',
            border: '1px solid var(--er-l)',
            color: 'var(--er)',
          }}
          title="重新探测本地后端端口并重连实时 WebSocket 引擎"
        >
          <RefreshCw className="w-2.5 h-2.5" />
          重连后端
        </button>
      )}
      <span className="inline-flex items-center gap-1">
        <Wifi className="w-2.5 h-2.5" style={{ color: wsConnected ? 'var(--ok)' : 'var(--er)' }} />
        WS {wsLatencyMs !== null ? `${wsLatencyMs} ms` : wsConnected ? 'OK' : '--'}
      </span>
      {lastSimMs !== null && <span>Sim {lastSimMs.toFixed(1)} ms</span>}
      {health && <span className="hidden md:inline">Py {health.python_version}</span>}
      <span className="hidden lg:inline" style={{ color: 'var(--t2)' }}>
        {spec.name} · N{spec.order} {spec.topology.toUpperCase()} ·{' '}
        {spec.filter_type === 'lowpass'
          ? `fc ${spec.bandwidth_mhz} MHz`
          : `${spec.center_freq_mhz}±${(spec.bandwidth_mhz / 2).toFixed(0)} MHz`}{' '}
        · {formatDualMaterialLabel(cavityConfig.material, cavityConfig.resonatorMaterial)}
      </span>
      <span className="hidden xl:inline" style={{ color: 'var(--ac)' }}>
        框架 {zenFocusMode ? '58px' : '88px'} · {uiSurface === 'liquid-glass' ? '液态玻璃' : '经典极简'}
      </span>
      <div className="flex-1" />
      {error ? (
        <span
          className="truncate max-w-[340px] hidden sm:inline"
          style={{ color: 'var(--er)' }}
          title={error}
        >
          {error.startsWith('错误') ? error : `错误：${error}`}
        </span>
      ) : (
        visibleNotif && (
          <span
            className="truncate max-w-[320px] hidden sm:inline"
            style={{
              color:
                visibleNotif.level === 'error'
                  ? 'var(--er)'
                  : visibleNotif.level === 'warning'
                    ? 'var(--wa)'
                    : 'var(--ok)',
            }}
            title={
              visibleNotif.detail
                ? `${visibleNotif.message}：${visibleNotif.detail}`
                : visibleNotif.message
            }
          >
            {visibleNotif.message}
          </span>
        )
      )}
      <span className="hidden xl:inline" style={{ color: 'var(--t4)' }}>
        Ctrl+K 命令 · Shift+L 联调 · F 专注 · Ctrl+E 交付
      </span>
    </footer>
  )
}
