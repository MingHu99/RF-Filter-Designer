import { useMemo } from 'react'
import {
  ArrowLeftRight,
  Box,
  CheckCircle2,
  Crosshair,
  Eye,
  EyeOff,
  Grid3x3,
  Info,
  Layers,
  RotateCcw,
  Scissors,
  X,
} from 'lucide-react'
import {
  parsePartIdSemantics,
  type Semantic3DTarget,
  semanticTargetsEqual,
} from '../../lib/partIdSemantics'
import { formatSemanticFocusLabel, resolveCutawayButtonCopy } from './cameraAndFocus'
import { formatPartCategoryLabel, formatPartMaterialLabel } from './materials'
import { resolveParseContext } from './screwsAndSection'
import type {
  CameraPreset,
  Filter3DSceneData,
  PickedPartInfo,
  ScenePortSectionCenters,
  SectionClipAxis,
  ShellDisplayMode,
} from './types'

export interface ViewerHudOverlaysProps {
  sceneData: Filter3DSceneData | null
  webglError: string | null
  viewportSize: { width: number; height: number }
  hudVisible: boolean
  activePreset: CameraPreset
  shellMode: ShellDisplayMode
  hasCutawayParts: boolean
  wireframe: boolean
  sectionPopoverOpen: boolean
  sectionAxis: SectionClipAxis
  sectionPosMm: number
  sectionFlip: boolean
  portSectionCenters: ScenePortSectionCenters
  focusTarget: Semantic3DTarget | null | undefined
  pickedPart: PickedPartInfo | null
  onSelectPreset: (preset: CameraPreset) => void
  onSelectShellMode: (mode: ShellDisplayMode) => void
  onToggleSectionPopover: () => void
  onToggleWireframe: () => void
  onSetHudVisible: (visible: boolean) => void
  onSelectSectionAxis: (axis: SectionClipAxis) => void
  onToggleSectionFlip: () => void
  onChangeSectionPosMm: (posMm: number) => void
  onJumpSectionToPort: (portCenter: [number, number, number] | null) => void
  onDismissFocusTarget: () => void
  onClearPickedPart: () => void
}

export function ViewerHudOverlays({
  sceneData,
  webglError,
  viewportSize,
  hudVisible,
  activePreset,
  shellMode,
  hasCutawayParts,
  wireframe,
  sectionPopoverOpen,
  sectionAxis,
  sectionPosMm,
  sectionFlip,
  portSectionCenters,
  focusTarget,
  pickedPart,
  onSelectPreset,
  onSelectShellMode,
  onToggleSectionPopover,
  onToggleWireframe,
  onSetHudVisible,
  onSelectSectionAxis,
  onToggleSectionFlip,
  onChangeSectionPosMm,
  onJumpSectionToPort,
  onDismissFocusTarget,
  onClearPickedPart,
}: ViewerHudOverlaysProps) {
  const focusMatchedCount = useMemo(() => {
    if (!sceneData || !focusTarget) return 0
    const parseCtx = resolveParseContext(sceneData)
    let count = 0
    for (const part of sceneData.parts) {
      if (semanticTargetsEqual(parsePartIdSemantics(part.id, parseCtx), focusTarget)) {
        count += 1
      }
    }
    return count
  }, [sceneData, focusTarget])

  const focusHudLabel = useMemo(() => {
    if (!focusTarget) return null
    return formatSemanticFocusLabel(focusTarget, focusMatchedCount, sceneData?.filter_kind)
  }, [focusTarget, focusMatchedCount, sceneData?.filter_kind])
  const focusMatched = focusMatchedCount > 0

  const dimLabel = useMemo(() => {
    if (!sceneData) return ''
    const [lx, wy, hz] = sceneData.bounding_box_mm.size
    return `${lx.toFixed(2)} × ${wy.toFixed(2)} × ${hz.toFixed(2)} mm`
  }, [sceneData])

  const isCompact = viewportSize.width < 420 || viewportSize.height < 260
  const isSplitZx =
    (sceneData?.metadata?.dfm_summary as { split_plane?: string } | undefined)?.split_plane === 'ZX'
  const cutawayCopy = resolveCutawayButtonCopy(sceneData?.filter_kind, hasCutawayParts, isSplitZx)
  const fullBottomSummary = sceneData
    ? `${dimLabel} | ${sceneData.parts.length} 零件 | ${sceneData.total_triangles.toLocaleString()} 三角面`
    : ''
  const pickedCategoryLabel = pickedPart ? formatPartCategoryLabel(pickedPart.category) : ''
  const pickedMaterialLabel = pickedPart ? formatPartMaterialLabel(pickedPart.material) : ''
  const fullPickedSummary = pickedPart
    ? `${pickedPart.name} (${pickedCategoryLabel} · ${pickedMaterialLabel}) | ${pickedPart.dimsMm[0].toFixed(2)} × ${pickedPart.dimsMm[1].toFixed(2)} × ${pickedPart.dimsMm[2].toFixed(2)} mm`
    : ''

  return (
    <>
      {/* Empty / WebGL fallback overlay */}
      {(!sceneData || webglError) && (
        <div
          className="absolute inset-0 flex flex-col items-center justify-center gap-2 px-4 text-center"
          style={{ background: 'var(--s0)' }}
        >
          <Box className="w-8 h-8" style={{ color: 'var(--t4)' }} />
          {webglError ? (
            <p className="text-xs" style={{ color: 'var(--er-tx)' }}>
              WebGL 视图不可用: {webglError}
            </p>
          ) : (
            <p className="text-xs" style={{ color: 'var(--t2)' }}>
              暂无三维几何模型，请先生成滤波器尺寸或运行 3D 建模预览
            </p>
          )}
        </div>
      )}

      {/* Floating Top Toolbar: Camera Presets + Cutaway Lid + Wireframe + HUD Toggle (.rf-3d-hud) */}
      {sceneData && !webglError && (
        <div
          className={`absolute ${isCompact ? 'top-1.5 left-1.5 right-1.5 gap-1' : 'top-2.5 left-2.5 right-2.5 gap-1.5'} flex flex-wrap items-center justify-between pointer-events-none`}
        >
          {hudVisible ? (
            <>
              <div className="rf-3d-hud inline-flex items-center gap-1 rounded-md p-1 pointer-events-auto">
                {(
                  [
                    { id: 'iso', label: 'Iso' },
                    { id: 'top', label: 'Top' },
                    { id: 'front', label: 'Front' },
                    { id: 'side', label: 'Side' },
                    { id: 'bottom', label: isCompact ? 'Bot' : 'Bottom' },
                  ] as const
                ).map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => onSelectPreset(preset.id)}
                    className={`rf-3d-hud-btn ${activePreset === preset.id ? 'on' : ''}`}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <div className="rf-3d-hud inline-flex items-center gap-1 rounded-md p-1 pointer-events-auto">
                <div
                  className="inline-flex items-center gap-0.5"
                  role="group"
                  aria-label="壳体显示模式"
                >
                  {(
                    [
                      { id: 'closed', label: '封闭', icon: Eye },
                      { id: 'ghost', label: '半透', icon: Layers },
                      { id: 'cutaway', label: '剖切', icon: EyeOff },
                    ] as const
                  ).map((modeItem) => {
                    const Icon = modeItem.icon
                    const active = shellMode === modeItem.id
                    return (
                      <button
                        key={modeItem.id}
                        type="button"
                        disabled={!hasCutawayParts}
                        onClick={() => onSelectShellMode(modeItem.id)}
                        title={
                          !hasCutawayParts
                            ? cutawayCopy.title
                            : `${cutawayCopy.label} · ${modeItem.label}模式`
                        }
                        aria-pressed={active}
                        className={`rf-3d-hud-btn inline-flex items-center gap-0.5 ${
                          !hasCutawayParts
                            ? 'opacity-40 cursor-not-allowed'
                            : active
                              ? modeItem.id === 'cutaway'
                                ? 'warn-on'
                                : 'on'
                              : ''
                        }`}
                      >
                        {modeItem.id === 'cutaway' && <Icon className="w-3 h-3" />}
                        <span>{modeItem.label}</span>
                      </button>
                    )
                  })}
                </div>

                <button
                  type="button"
                  onClick={onToggleSectionPopover}
                  aria-expanded={sectionPopoverOpen}
                  title="开启或调整 X/Y/Z 实时交互剖切截面与端口截面定位"
                  className={`rf-3d-hud-btn inline-flex items-center gap-1 ${
                    sectionAxis !== 'off' ? 'warn-on' : sectionPopoverOpen ? 'on' : ''
                  }`}
                >
                  <Scissors className="w-3 h-3" />
                  {!isCompact &&
                    (sectionAxis !== 'off' ? `截面:${sectionAxis.toUpperCase()}` : '截面')}
                </button>

                <button
                  type="button"
                  onClick={onToggleWireframe}
                  title="切换网格线框渲染模式"
                  className={`rf-3d-hud-btn inline-flex items-center gap-1 ${wireframe ? 'on' : ''}`}
                >
                  <Grid3x3 className="w-3 h-3" />
                  {!isCompact && '线框'}
                </button>

                <button
                  type="button"
                  onClick={() => onSetHudVisible(false)}
                  aria-label="隐藏 3D 信息浮层 (HUD)"
                  aria-pressed={true}
                  title="隐藏 3D 信息浮层 (HUD) 以获得纯净视口"
                  className="rf-3d-hud-btn inline-flex items-center gap-1"
                >
                  <Info className="w-3 h-3" />
                  {!isCompact && 'HUD'}
                </button>
              </div>
            </>
          ) : (
            <div className="ml-auto rf-3d-hud inline-flex items-center rounded-md p-1 pointer-events-auto">
              <button
                type="button"
                onClick={() => onSetHudVisible(true)}
                aria-label="显示 3D 信息浮层 (HUD)"
                aria-pressed={false}
                title="显示 3D 工具栏与尺寸信息浮层 (HUD)"
                className="rf-3d-hud-btn inline-flex items-center gap-1"
              >
                <Info className="w-3 h-3" />
                <span>HUD</span>
              </button>
            </div>
          )}
        </div>
      )}

      {/* Collapsible Interactive X/Y/Z Section Clipping Plane Popover (.rf-glass-pop) */}
      {sceneData && !webglError && hudVisible && sectionPopoverOpen && (
        <div
          className={`rf-glass-pop absolute ${isCompact ? 'top-10 right-1.5 w-60 p-2' : 'top-11 right-2.5 w-68 p-2.5'} z-20 flex flex-col gap-2 rounded-lg border shadow-lg pointer-events-auto text-[11px]`}
          style={{
            background: 'var(--s1)',
            borderColor: 'var(--ln)',
            color: 'var(--t0)',
          }}
        >
          <div className="flex items-center justify-between gap-1.5">
            <span className="font-sans font-semibold text-[11px]" style={{ color: 'var(--t0)' }}>
              实时截面 (Section)
            </span>
            <div className="inline-flex items-center gap-1">
              {(
                [
                  { id: 'off', label: '关' },
                  { id: 'x', label: 'X' },
                  { id: 'y', label: 'Y' },
                  { id: 'z', label: 'Z' },
                ] as const
              ).map((ax) => {
                const active = sectionAxis === ax.id
                return (
                  <button
                    key={ax.id}
                    type="button"
                    onClick={() => onSelectSectionAxis(ax.id)}
                    aria-pressed={active}
                    className="rounded border px-1.5 py-0.5 text-[10.5px] font-mono font-semibold transition-colors"
                    style={
                      active
                        ? {
                            background: 'var(--ac-s)',
                            borderColor: 'var(--ac)',
                            color: 'var(--ac-tx)',
                          }
                        : {
                            background: 'transparent',
                            borderColor: 'var(--ln)',
                            color: 'var(--t1)',
                          }
                    }
                  >
                    {ax.label}
                  </button>
                )
              })}
              <button
                type="button"
                disabled={sectionAxis === 'off'}
                onClick={onToggleSectionFlip}
                title="翻转剖切保留侧方向 (⇄)"
                aria-label="翻转剖切方向"
                className={`inline-flex items-center gap-0.5 rounded border px-1.5 py-0.5 text-[10.5px] font-mono transition-colors ${
                  sectionAxis === 'off' ? 'opacity-40 cursor-not-allowed' : ''
                }`}
                style={
                  sectionFlip && sectionAxis !== 'off'
                    ? {
                        background: 'var(--ac-s)',
                        borderColor: 'var(--ac)',
                        color: 'var(--ac-tx)',
                      }
                    : {
                        background: 'transparent',
                        borderColor: 'var(--ln)',
                        color: 'var(--t1)',
                      }
                }
              >
                <ArrowLeftRight className="w-3 h-3" />
              </button>
            </div>
          </div>

          {sectionAxis !== 'off' &&
            (() => {
              const axIdx = sectionAxis === 'x' ? 0 : sectionAxis === 'y' ? 1 : 2
              const minMm = sceneData.bounding_box_mm.min[axIdx]
              const maxMm = sceneData.bounding_box_mm.max[axIdx]
              const spanMm = Math.max(0.01, maxMm - minMm)
              const stepMm = Math.max(0.005, Number((spanMm / 400).toPrecision(2)))
              const clampedVal = Math.min(maxMm, Math.max(minMm, sectionPosMm))
              return (
                <div className="flex flex-col gap-1">
                  <div className="flex items-center justify-between font-mono text-[10.5px] tabular-nums">
                    <span style={{ color: 'var(--t2)' }}>{minMm.toFixed(2)} mm</span>
                    <span className="font-semibold" style={{ color: 'var(--ac-tx)' }}>
                      {sectionAxis.toUpperCase()} = {clampedVal.toFixed(2)} mm
                    </span>
                    <span style={{ color: 'var(--t2)' }}>{maxMm.toFixed(2)} mm</span>
                  </div>
                  <input
                    type="range"
                    aria-label="截面位置 (mm)"
                    min={minMm}
                    max={maxMm}
                    step={stepMm}
                    value={clampedVal}
                    onChange={(e) => onChangeSectionPosMm(Number(e.target.value))}
                    className="w-full cursor-pointer"
                    style={{ accentColor: 'var(--ac)' }}
                  />
                </div>
              )
            })()}

          <div className="flex items-center justify-between gap-1.5 pt-0.5">
            <button
              type="button"
              disabled={!portSectionCenters.port1}
              onClick={() => onJumpSectionToPort(portSectionCenters.port1)}
              title="自动定位截面至 Port 1 馈电与抽头中心线"
              className={`flex-1 rounded border px-2 py-1 text-[10.5px] font-sans font-medium transition-colors ${
                !portSectionCenters.port1 ? 'opacity-40 cursor-not-allowed' : ''
              }`}
              style={{
                background: 'var(--s2, transparent)',
                borderColor: 'var(--ln)',
                color: 'var(--t0)',
              }}
            >
              剖至 Port 1
            </button>
            <button
              type="button"
              disabled={!portSectionCenters.port2}
              onClick={() => onJumpSectionToPort(portSectionCenters.port2)}
              title="自动定位截面至 Port 2 馈电与抽头中心线"
              className={`flex-1 rounded border px-2 py-1 text-[10.5px] font-sans font-medium transition-colors ${
                !portSectionCenters.port2 ? 'opacity-40 cursor-not-allowed' : ''
              }`}
              style={{
                background: 'var(--s2, transparent)',
                borderColor: 'var(--ln)',
                color: 'var(--t0)',
              }}
            >
              剖至 Port 2
            </button>
          </div>
        </div>
      )}

      {/* Bottom Engineering HUD Badge + Linked Focus Pill + Picked Part Inspector (.rf-3d-hud) */}
      {sceneData && !webglError && (hudVisible || focusHudLabel) && (
        <div
          className={`absolute ${isCompact ? 'bottom-1.5 left-1.5 right-1.5 gap-1 text-[10px]' : 'bottom-2.5 left-2.5 right-2.5 gap-1.5 text-[11px]'} flex flex-col pointer-events-none font-mono tabular-nums`}
        >
          {focusHudLabel && (
            <div
              title={focusHudLabel}
              className={`rf-3d-hud inline-flex ${isCompact ? 'flex-nowrap max-w-full' : 'flex-wrap'} items-center gap-1.5 self-start rounded-md px-2 py-1 pointer-events-auto text-[10.5px] min-w-0`}
              style={{
                borderColor: focusMatched ? 'var(--ac)' : 'var(--wa)',
                color: 'var(--t0)',
              }}
            >
              <Crosshair
                className="w-3.5 h-3.5 shrink-0"
                style={{ color: focusMatched ? 'var(--ac)' : 'var(--wa)' }}
              />
              <span className="font-sans font-semibold truncate min-w-0">{focusHudLabel}</span>
              <button
                type="button"
                onClick={() => onSelectPreset('iso')}
                className="rf-3d-hud-btn inline-flex items-center gap-1 px-1.5 py-0.5 text-[10px] font-sans shrink-0"
                title="重置为整机全局视角（保留联动部件高亮）"
              >
                <RotateCcw className="w-2.5 h-2.5" />
                <span>重置视角</span>
              </button>
              <button
                type="button"
                onClick={onDismissFocusTarget}
                aria-label="关闭联动定位"
                className="rf-3d-hud-btn p-0.5 shrink-0"
                title="清除 3D 联动定位高亮"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          )}
          {hudVisible && pickedPart && (
            <div
              title={fullPickedSummary}
              className={`rf-3d-hud inline-flex ${isCompact ? 'flex-nowrap max-w-full' : 'flex-wrap'} items-center gap-1.5 self-start rounded-md px-2 py-1 pointer-events-auto text-[10.5px] min-w-0`}
            >
              <Crosshair className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
              {isCompact ? (
                <span className="truncate min-w-0">{fullPickedSummary}</span>
              ) : (
                <>
                  <span className="font-sans font-semibold">{pickedPart.name}</span>
                  <span className="rf-3d-hud-muted font-sans">
                    ({pickedCategoryLabel} · {pickedMaterialLabel})
                  </span>
                  <span className="rf-3d-hud-muted">|</span>
                  <span>
                    {pickedPart.dimsMm[0].toFixed(2)} × {pickedPart.dimsMm[1].toFixed(2)} ×{' '}
                    {pickedPart.dimsMm[2].toFixed(2)} mm
                  </span>
                </>
              )}
              <button
                type="button"
                onClick={onClearPickedPart}
                className="rf-3d-hud-btn p-0.5 shrink-0"
                title="取消选中零件"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          )}
          {hudVisible && (
            <div
              className={`flex ${isCompact ? 'flex-nowrap gap-1.5' : 'flex-wrap gap-2'} items-center justify-between min-w-0`}
            >
              <div
                title={fullBottomSummary}
                className={`rf-3d-hud inline-flex ${isCompact ? 'flex-nowrap min-w-0 flex-1 overflow-hidden px-2 py-0.5' : 'flex-wrap gap-2 px-2.5 py-1'} items-center rounded-md`}
              >
                {isCompact ? (
                  <span className="truncate font-semibold">{fullBottomSummary}</span>
                ) : (
                  <>
                    <span className="font-semibold">{dimLabel}</span>
                    <span className="rf-3d-hud-muted">|</span>
                    <span className="rf-3d-hud-muted">{sceneData.parts.length} 零件</span>
                    <span className="rf-3d-hud-muted">|</span>
                    <span className="rf-3d-hud-muted">
                      {sceneData.total_triangles.toLocaleString()} 三角面
                    </span>
                  </>
                )}
              </div>

              <div
                title={
                  sceneData.watertight
                    ? '模型水密检查通过 (Watertight)'
                    : '模型存在非流形边 (Non-manifold)'
                }
                className={`rf-3d-hud inline-flex items-center gap-1 rounded-md shrink-0 font-sans font-semibold ${isCompact ? 'px-1.5 py-0.5' : 'px-2 py-1'}`}
                style={{
                  borderColor: sceneData.watertight ? 'var(--ok-l)' : 'var(--wa-l)',
                  color: sceneData.watertight ? 'var(--ok-tx)' : 'var(--wa-tx)',
                }}
              >
                <CheckCircle2
                  className="w-3.5 h-3.5 shrink-0"
                  style={{ color: sceneData.watertight ? 'var(--ok)' : 'var(--wa)' }}
                />
                {isCompact
                  ? sceneData.watertight
                    ? '水密'
                    : '警告'
                  : sceneData.watertight
                    ? '水密 ✓'
                    : '非流形'}
              </div>
            </div>
          )}
        </div>
      )}
    </>
  )
}
