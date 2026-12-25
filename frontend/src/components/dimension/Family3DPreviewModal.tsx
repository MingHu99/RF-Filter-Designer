import { useRef } from 'react'
import { AlertTriangle, Box, CheckCircle2, X } from 'lucide-react'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import type { Filter3DSceneData } from '../Filter3DViewer'
import { LazyFilter3DViewer } from '../em/Lazy3DViewers'

interface Family3DPreviewModalProps {
  open: boolean
  title: string
  subtitle?: string
  sceneData: Filter3DSceneData | null
  onClose: () => void
}

export function Family3DPreviewModal({
  open,
  title,
  subtitle,
  sceneData,
  onClose,
}: Family3DPreviewModalProps) {
  const dialogRef = useRef<HTMLDivElement | null>(null)
  useDialogFocusTrap(open, dialogRef, onClose)

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div
        className="fixed inset-0 backdrop-blur-[2px]"
        style={{ background: 'var(--s-backdrop)' }}
        onClick={onClose}
      />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className="rf-glass-pop relative z-10 w-full max-w-4xl h-[78vh] rounded-xl overflow-hidden flex flex-col text-xs"
        style={{
          background: 'var(--s2)',
          border: '1px solid var(--ln3)',
          boxShadow: 'var(--shadow-lg)',
          color: 'var(--t0)',
        }}
      >
        <div
          className="px-4 py-2.5 flex items-center justify-between shrink-0"
          style={{ background: 'var(--s3)', borderBottom: '1px solid var(--ln)' }}
        >
          <div className="flex flex-wrap items-center gap-2">
            <Box className="w-4 h-4" style={{ color: 'var(--ac)' }} />
            <span className="font-semibold">{title}</span>
            {subtitle && (
              <span className="rf-mono text-[10.5px]" style={{ color: 'var(--t2)' }}>
                {subtitle}
              </span>
            )}
            {sceneData && (
              <span
                className="inline-flex items-center gap-1 rf-mono text-[10px] px-1.5 py-0.5 rounded"
                style={{
                  background: sceneData.watertight ? 'var(--ok-s)' : 'var(--wa-s)',
                  color: sceneData.watertight ? 'var(--ok-tx)' : 'var(--wa-tx)',
                }}
              >
                {sceneData.watertight ? (
                  <CheckCircle2 className="w-3 h-3" />
                ) : (
                  <AlertTriangle className="w-3 h-3" />
                )}
                {sceneData.watertight ? '水密实体' : '拓扑检查'} · {sceneData.parts?.length ?? 0} 零件
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rf-btn icon sm ghost"
            aria-label="关闭 3D 预览"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 min-h-0 p-2">
          <LazyFilter3DViewer sceneData={sceneData} className="w-full h-full rounded-lg" />
        </div>
      </div>
    </div>
  )
}
