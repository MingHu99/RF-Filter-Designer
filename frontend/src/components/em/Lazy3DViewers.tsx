import { Suspense, lazy } from 'react'
import { Box } from 'lucide-react'
import type { Filter3DSceneData } from '../Filter3DViewer'
import type { ResonatorUnit3DViewerProps } from '../ResonatorUnit3DViewer'

const Filter3DViewerLazy = lazy(() => import('../Filter3DViewer'))
const ResonatorUnit3DViewerLazy = lazy(() => import('../ResonatorUnit3DViewer'))

function Viewer3DFallback({
  label,
  className = 'h-full w-full',
}: {
  label: string
  className?: string
}) {
  return (
    <div
      className={`flex flex-col items-center justify-center gap-2 rounded-md border text-xs select-none ${className}`}
      style={{
        background: 'var(--s0)',
        borderColor: 'var(--ln)',
        color: 'var(--t2)',
      }}
    >
      <Box className="w-5 h-5 animate-pulse" style={{ color: 'var(--ac)' }} />
      <span className="font-mono text-[11px]">{label}</span>
    </div>
  )
}

export function LazyFilter3DViewer({
  sceneData,
  className = '',
}: {
  sceneData: Filter3DSceneData | null
  className?: string
}) {
  return (
    <Suspense fallback={<Viewer3DFallback label="正在按需加载 3D 整机装配引擎…" className={className} />}>
      <Filter3DViewerLazy sceneData={sceneData} className={className} />
    </Suspense>
  )
}

export function LazyResonatorUnit3DViewer({
  unit,
  className = '',
}: ResonatorUnit3DViewerProps) {
  return (
    <Suspense fallback={<Viewer3DFallback label="正在按需加载 3D 单腔结构引擎…" className={className} />}>
      <ResonatorUnit3DViewerLazy unit={unit} className={className} />
    </Suspense>
  )
}
