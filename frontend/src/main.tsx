import { Component, type ErrorInfo, type ReactNode, StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import { installApiFetchInterceptor } from './lib/apiBase'
import { useFilterStore } from './store/useFilterStore'

installApiFetchInterceptor()

interface BoundaryState {
  error: Error | null
}

class AppErrorBoundary extends Component<{ children: ReactNode }, BoundaryState> {
  state: BoundaryState = { error: null }

  static getDerivedStateFromError(error: Error): BoundaryState {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[AppErrorBoundary]', error, info.componentStack)
  }

  private handleRecover = () => {
    // Clear all potentially corrupted transient EM caches before re-rendering
    useFilterStore.setState({
      emUnitSim: null,
      emTapSweep: null,
      emCalData: null,
      emSmData: null,
      emSceneData: null,
      hydratedCaches: { unitSim: false, tapSweep: false, sceneData: false },
      error: this.state.error ? `界面已从渲染异常中恢复：${this.state.error.message}` : null,
    })
    this.setState({ error: null })
  }

  render() {
    if (this.state.error) {
      return (
        <div
          className="min-h-screen w-full flex items-center justify-center p-6"
          style={{ background: 'var(--s0)', color: 'var(--t0)' }}
        >
          <div
            className="max-w-lg w-full rounded-xl p-5 space-y-3"
            style={{
              background: 'var(--s2)',
              border: '1px solid var(--er-l)',
              boxShadow: 'var(--shadow-lg)',
            }}
          >
            <div className="text-sm font-semibold" style={{ color: 'var(--er-tx)' }}>
              界面渲染遇到意外错误
            </div>
            <pre
              className="rounded p-3 text-[11px] font-mono whitespace-pre-wrap break-all max-h-48 overflow-auto"
              style={{
                background: 'var(--s0)',
                border: '1px solid var(--ln)',
                color: 'var(--er-tx)',
              }}
            >
              {this.state.error.message}
            </pre>
            <div className="flex items-center gap-2 pt-1">
              <button
                type="button"
                onClick={this.handleRecover}
                className="rf-btn pri px-3 h-7 text-xs"
              >
                恢复工作区界面
              </button>
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="rf-btn px-3 h-7 text-xs"
              >
                重新加载页面
              </button>
            </div>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <AppErrorBoundary>
      <App />
    </AppErrorBoundary>
  </StrictMode>,
)
