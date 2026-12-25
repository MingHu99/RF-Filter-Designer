import { Component, type ErrorInfo, type ReactNode } from 'react'
import { AlertTriangle, RotateCcw } from 'lucide-react'

interface ErrorBoundaryProps {
  /** Human-readable panel name displayed in the fallback card */
  sectionName: string
  children: ReactNode
  /** Optional key change that auto-resets a prior error state when switching tabs/modes */
  resetKey?: string | number
}

interface ErrorBoundaryState {
  hasError: boolean
  errorMessage: string
  errorStack?: string
}

/**
 * Isolated panel-level React ErrorBoundary preventing a runtime error in a single
 * 3D viewport, chart, or diagnostics workbench from blanking out the entire SPA.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    errorMessage: '',
    errorStack: undefined,
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || String(error) || '未知渲染异常',
      errorStack: error?.stack,
    }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[ErrorBoundary:${this.props.sectionName}]`, error, info.componentStack)
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: '', errorStack: undefined })
    }
  }

  handleReset = () => {
    this.setState({ hasError: false, errorMessage: '', errorStack: undefined })
  }

  render() {
    if (!this.state.hasError) {
      return this.props.children
    }
    return (
      <div
        role="alert"
        className="w-full h-full min-h-[180px] flex items-center justify-center p-4"
        style={{ background: 'var(--s1)', color: 'var(--t0)' }}
      >
        <div
          className="max-w-lg w-full rounded-lg border p-4 space-y-3"
          style={{
            background: 'var(--s2)',
            borderColor: 'var(--er-l)',
          }}
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" style={{ color: 'var(--er)' }} />
            <div className="min-w-0 flex-1 space-y-1">
              <div className="text-[12.5px] font-semibold" style={{ color: 'var(--t1)' }}>
                {this.props.sectionName} 渲染发生异常（其余工作台与工程数据未受影响）
              </div>
              <div
                className="text-[11px] font-mono break-words px-2 py-1.5 rounded border"
                style={{
                  background: 'var(--er-s)',
                  borderColor: 'var(--er-l)',
                  color: 'var(--er-tx)',
                }}
              >
                {this.state.errorMessage}
              </div>
            </div>
          </div>
          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={this.handleReset}
              className="rf-btn sm pri"
            >
              <RotateCcw className="w-3 h-3" />
              <span>重置该面板</span>
            </button>
          </div>
        </div>
      </div>
    )
  }
}
