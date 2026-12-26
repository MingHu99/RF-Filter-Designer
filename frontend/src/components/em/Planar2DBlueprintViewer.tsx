import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Download, Loader2, Maximize2, Minimize2, Printer, RefreshCw, X, ZoomIn, ZoomOut } from 'lucide-react'
import { postJsonEnvelope } from '../../lib/apiClient'
import { downloadTextBlob } from '../../lib/download'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import { useFilterStore } from '../../store/useFilterStore'

export interface Planar2DBlueprintViewerProps {
  payload: Record<string, unknown> | null
  filenameBase?: string
  className?: string
  /** Compact single-row icon toolbar when embedded inside a tabbed viewport header. */
  compact?: boolean
}

function escapeHtmlText(raw: string): string {
  return raw
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;')
}

/**
 * Interactive 2D PCB / SIW Engineering Blueprint Viewer (fit-to-sheet vector SVG).
 * Renders exact single-source polygons, vias, stackup cross-section, drill table,
 * full element schedule, and GB/T title block straight from bridge_em/pcb_svg_drawing.py.
 * Exact 1:1 physical metric fabrication uses DXF and Gerber RS-274X exports.
 */
export const Planar2DBlueprintViewer = memo(function Planar2DBlueprintViewer({
  payload,
  filenameBase = 'planar_filter_blueprint',
  className = 'w-full h-full',
  compact = false,
}: Planar2DBlueprintViewerProps) {
  const theme = useFilterStore((s) => s.theme)
  const [svgHtml, setSvgHtml] = useState<string | null>(null)
  const [svgBlobUrl, setSvgBlobUrl] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [printBusy, setPrintBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [retryNonce, setRetryNonce] = useState(0)
  const [fitMode, setFitMode] = useState<boolean>(true)
  const [zoom, setZoom] = useState<number>(1.0)
  const [fullscreenOpen, setFullscreenOpen] = useState<boolean>(false)
  const [fsFitMode, setFsFitMode] = useState<boolean>(true)
  const [fsZoom, setFsZoom] = useState<number>(1.0)
  const abortRef = useRef<AbortController | null>(null)
  const printAbortRef = useRef<AbortController | null>(null)
  const printIframeRef = useRef<HTMLIFrameElement | null>(null)
  const printTimerRef = useRef<number | null>(null)
  const mountedRef = useRef(true)
  const fsModalRef = useRef<HTMLDivElement | null>(null)
  const payloadRef = useRef<Record<string, unknown> | null>(payload)
  payloadRef.current = payload

  const cleanupPrintArtifacts = useCallback(() => {
    if (printTimerRef.current !== null) {
      window.clearTimeout(printTimerRef.current)
      printTimerRef.current = null
    }
    if (printIframeRef.current) {
      if (printIframeRef.current.parentNode) {
        printIframeRef.current.parentNode.removeChild(printIframeRef.current)
      }
      printIframeRef.current = null
    }
  }, [])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      printAbortRef.current?.abort()
      cleanupPrintArtifacts()
    }
  }, [cleanupPrintArtifacts])

  useEffect(() => {
    if (!payload) {
      setFullscreenOpen(false)
    }
  }, [payload])

  const closeFullscreen = useCallback(() => setFullscreenOpen(false), [])
  useDialogFocusTrap(Boolean(fullscreenOpen && svgBlobUrl), fsModalRef, closeFullscreen)

  const openFullscreen = () => {
    setFsFitMode(true)
    setFsZoom(1.0)
    setFullscreenOpen(true)
  }

  useEffect(() => {
    if (!svgHtml) {
      setSvgBlobUrl(null)
      return
    }
    const url = URL.createObjectURL(new Blob([svgHtml], { type: 'image/svg+xml;charset=utf-8' }))
    setSvgBlobUrl(url)
    return () => {
      URL.revokeObjectURL(url)
    }
  }, [svgHtml])

  const payloadSig = useMemo(
    () => (payload ? JSON.stringify({ ...payload, svg_dark_mode: theme === 'dark' }) : ''),
    [payload, theme],
  )

  useEffect(() => {
    const activePayload = payloadRef.current
    setSvgHtml(null)
    setSvgBlobUrl(null)
    setErr(null)
    setBusy(Boolean(activePayload && payloadSig))
    if (!activePayload || !payloadSig) return
    const timer = window.setTimeout(() => {
      abortRef.current?.abort()
      const ctrl = new AbortController()
      abortRef.current = ctrl
      setBusy(true)
      setErr(null)
      postJsonEnvelope<{ content?: unknown }>(
        '/api/v1/em/geometry/export',
        { ...activePayload, fmt: 'svg', svg_dark_mode: theme === 'dark' },
        {
          signal: ctrl.signal,
          timeoutMs: 30_000,
          fallbackError: '2D 工程蓝图生成失败',
        },
      )
        .then(({ data }) => {
          if (ctrl.signal.aborted) return
          if (typeof data?.content === 'string' && data.content.trim()) {
            setSvgHtml(data.content)
          } else {
            setSvgHtml(null)
            setErr('2D 工程蓝图返回内容为空')
          }
        })
        .catch((e) => {
          if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
          setSvgHtml(null)
          setErr(e instanceof Error ? e.message : '2D 工程蓝图请求失败')
        })
        .finally(() => {
          if (abortRef.current === ctrl) setBusy(false)
        })
    }, 140)

    return () => {
      window.clearTimeout(timer)
      abortRef.current?.abort()
    }
  }, [payloadSig, theme, retryNonce])

  const canExportFreshSvg = Boolean(svgHtml && !err && !busy)

  const handlePrintPdf = async () => {
    if (!canExportFreshSvg || !svgHtml || printBusy) return
    printAbortRef.current?.abort()
    cleanupPrintArtifacts()
    const printCtrl = new AbortController()
    printAbortRef.current = printCtrl
    setPrintBusy(true)
    try {
      const source = abortRef.current
      let printSvg = svgHtml
      if (theme === 'dark' && payloadRef.current) {
        try {
          const { data } = await postJsonEnvelope<{ content?: unknown }>(
            '/api/v1/em/geometry/export',
            { ...payloadRef.current, fmt: 'svg', svg_dark_mode: false },
            { signal: printCtrl.signal, timeoutMs: 25_000, fallbackError: '浅色打印蓝图生成失败' },
          )
          if (typeof data?.content === 'string' && data.content.trim()) {
            printSvg = data.content
          }
        } catch (e) {
          if (printCtrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) {
            return
          }
          // Fallback to currently rendered SVG if light re-fetch fails
        }
      }
      if (!mountedRef.current || printCtrl.signal.aborted || source?.signal.aborted) return
      const safeTitle = escapeHtmlText(filenameBase)
      // Print via a same-origin hidden iframe with inline SVG (avoids popup blockers and
      // about:blank blob-origin restrictions inside Tauri v2 WebView2).
      const iframe = document.createElement('iframe')
      iframe.setAttribute('aria-hidden', 'true')
      iframe.style.position = 'fixed'
      iframe.style.width = '0'
      iframe.style.height = '0'
      iframe.style.border = '0'
      iframe.style.visibility = 'hidden'
      printIframeRef.current = iframe
      const cleanup = () => {
        if (printIframeRef.current === iframe) {
          cleanupPrintArtifacts()
        } else if (iframe.parentNode) {
          iframe.parentNode.removeChild(iframe)
        }
      }
      iframe.onload = () => {
        const cw = iframe.contentWindow
        if (!cw || !mountedRef.current) {
          cleanup()
          return
        }
        cw.onafterprint = cleanup
        cw.focus()
        window.requestAnimationFrame(() => {
          if (!mountedRef.current) {
            cleanup()
            return
          }
          try {
            cw.print()
          } catch {
            cleanup()
          }
        })
        // Fallback cleanup in case onafterprint does not fire on some WebView builds
        printTimerRef.current = window.setTimeout(cleanup, 60000)
      }
      iframe.srcdoc =
        `<!doctype html><html><head><meta charset="utf-8"/><title>${safeTitle}</title>` +
        `<style>html,body{margin:0;padding:0;width:100%;height:100%;display:flex;justify-content:center;align-items:center;background:#fff;}` +
        `svg{max-width:100%;max-height:100%;height:auto;}@media print{@page{size:landscape;margin:6mm;}}</style></head>` +
        `<body>${printSvg}</body></html>`
      document.body.appendChild(iframe)
    } finally {
      if (printAbortRef.current === printCtrl) printAbortRef.current = null
      if (mountedRef.current) setPrintBusy(false)
    }
  }

  return (
    <div
      className={`flex flex-col overflow-hidden ${className}`}
      style={{ background: 'var(--s0)' }}
    >
      <div
        className={`flex flex-wrap items-center justify-between gap-1.5 border-b text-[11px] shrink-0 ${
          compact ? 'px-2 py-1' : 'px-2.5 py-1.5'
        }`}
        style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {!compact ? (
            <span className="font-semibold truncate" style={{ color: 'var(--t0)' }}>
              2D 制板工程蓝图 (Fit-to-Sheet 矢量预览 · 1:1 加工见 DXF/Gerber)
            </span>
          ) : (
            <span className="text-[10.5px] rf-mono truncate" style={{ color: 'var(--t3)' }}>
              Fit-to-Sheet 矢量预览
            </span>
          )}
          {busy && (
            <span className="inline-flex items-center gap-1 text-[10px] rf-mono shrink-0" style={{ color: 'var(--ac)' }}>
              <Loader2 className="w-3 h-3 animate-spin" />
              {!compact && '更新中…'}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => {
              setFitMode(true)
              setZoom(1.0)
            }}
            className={`rf-btn sm ${fitMode ? 'acc' : 'ghost'} ${compact ? 'icon' : ''}`}
            title="整页自适应完整显示（不裁切顶部/底部）"
          >
            <Minimize2 className="w-3 h-3" />
            {!compact && ' 整页'}
          </button>
          <button
            type="button"
            onClick={() => {
              setFitMode(false)
              setZoom((z) => Math.max(0.6, Number((z - 0.25).toFixed(2))))
            }}
            className="rf-btn sm ghost icon"
            title="缩小蓝图"
          >
            <ZoomOut className="w-3 h-3" />
          </button>
          <span className="rf-mono text-[10px] w-9 text-center" style={{ color: 'var(--t2)' }}>
            {fitMode ? 'FIT' : `${Math.round(zoom * 100)}%`}
          </span>
          <button
            type="button"
            onClick={() => {
              setFitMode(false)
              setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))
            }}
            className="rf-btn sm ghost icon"
            title="放大蓝图"
          >
            <ZoomIn className="w-3 h-3" />
          </button>
          <button
            type="button"
            disabled={!svgBlobUrl || !canExportFreshSvg}
            onClick={openFullscreen}
            className={`rf-btn sm ghost ${compact ? 'icon' : ''}`}
            title="全屏放大查看完整 2D 工程蓝图"
          >
            <Maximize2 className="w-3 h-3" />
            {!compact && ' 全屏'}
          </button>
          <button
            type="button"
            disabled={!canExportFreshSvg}
            onClick={() => {
              if (svgHtml && canExportFreshSvg) {
                downloadTextBlob(`${filenameBase}_2d.svg`, svgHtml, 'image/svg+xml;charset=utf-8')
              }
            }}
            className="rf-btn sm"
            title={canExportFreshSvg ? '下载矢量 2D 工程蓝图 (.svg)' : '等待 2D 蓝图生成完成且无错误后方可导出'}
          >
            <Download className="w-3 h-3" /> .SVG
          </button>
          <button
            type="button"
            disabled={!canExportFreshSvg || printBusy}
            onClick={() => void handlePrintPdf()}
            className={`rf-btn sm ghost ${compact ? 'icon' : ''}`}
            title={canExportFreshSvg ? '打印或另存为工程图纸 PDF' : '等待 2D 蓝图生成完成且无错误后方可打印'}
          >
            {printBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Printer className="w-3 h-3" />}
            {!compact && (printBusy ? ' 准备打印…' : ' 打印/PDF')}
          </button>
        </div>
      </div>

      <div
        className={
          fitMode
            ? 'flex-1 min-h-0 overflow-hidden p-2 flex items-center justify-center'
            : 'flex-1 min-h-0 overflow-auto p-2.5'
        }
      >
        {busy && !svgHtml ? (
          <div className="text-xs rf-mono text-center py-8" style={{ color: 'var(--t3)' }}>
            正在生成 2D 制板工程蓝图…
          </div>
        ) : err ? (
          <div className="rf-banner bad text-xs flex items-center gap-2">
            <span>{err}</span>
            <button
              type="button"
              onClick={() => setRetryNonce((n) => n + 1)}
              className="rf-btn sm ghost shrink-0"
            >
              <RefreshCw className="w-3 h-3" /> 重试
            </button>
          </div>
        ) : svgBlobUrl ? (
          fitMode ? (
            <img
              src={svgBlobUrl}
              alt={filenameBase}
              onDoubleClick={openFullscreen}
              title="双击可全屏放大查看工程图纸"
              className="max-w-full max-h-full w-auto h-auto object-contain block rounded cursor-zoom-in"
              style={{ boxShadow: '0 2px 10px rgba(15, 23, 42, 0.10)' }}
            />
          ) : (
            <img
              src={svgBlobUrl}
              alt={filenameBase}
              onDoubleClick={() => {
                setFitMode(true)
                setZoom(1.0)
              }}
              title="双击恢复整页自适应显示"
              className="block mx-auto rounded cursor-zoom-out"
              style={{
                width: `${Math.round(zoom * 100)}%`,
                maxWidth: 'none',
                height: 'auto',
              }}
            />
          )
        ) : (
          <div className="text-xs text-center py-8" style={{ color: 'var(--t3)' }}>
            请先完成综合与物理选型以生成 2D 工程蓝图
          </div>
        )}
      </div>

      {fullscreenOpen &&
        svgBlobUrl &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex flex-col p-4"
            style={{ background: 'var(--s-backdrop, rgba(15, 23, 42, 0.82))', backdropFilter: 'blur(6px)' }}
            onClick={closeFullscreen}
          >
            <div
              ref={fsModalRef}
              role="dialog"
              aria-modal="true"
              aria-label={`2D 制板工程蓝图全屏预览 — ${filenameBase}`}
              className="rf-glass-pop flex-1 min-h-0 flex flex-col rounded-lg overflow-hidden"
              style={{ border: '1px solid var(--ln3)', boxShadow: 'var(--shadow-lg)' }}
              onClick={(e) => e.stopPropagation()}
            >
            <div
              className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b shrink-0"
              style={{ background: 'var(--s1)', borderColor: 'var(--ln)' }}
            >
              <span className="font-semibold text-xs truncate" style={{ color: 'var(--t0)' }}>
                2D 制板工程蓝图全屏预览 — {filenameBase}
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setFsFitMode(true)
                    setFsZoom(1.0)
                  }}
                  className={`rf-btn sm ${fsFitMode ? 'acc' : 'ghost'}`}
                  title="整页自适应显示"
                >
                  <Minimize2 className="w-3 h-3" /> 整页
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setFsFitMode(false)
                    setFsZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))
                  }}
                  className="rf-btn sm ghost icon"
                  title="缩小"
                >
                  <ZoomOut className="w-3 h-3" />
                </button>
                <span className="rf-mono text-[10.5px] w-10 text-center" style={{ color: 'var(--t2)' }}>
                  {fsFitMode ? 'FIT' : `${Math.round(fsZoom * 100)}%`}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setFsFitMode(false)
                    setFsZoom((z) => Math.min(3.5, Number((z + 0.25).toFixed(2))))
                  }}
                  className="rf-btn sm ghost icon"
                  title="放大"
                >
                  <ZoomIn className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  disabled={!canExportFreshSvg}
                  onClick={() => {
                    if (svgHtml && canExportFreshSvg)
                      downloadTextBlob(`${filenameBase}_2d.svg`, svgHtml, 'image/svg+xml;charset=utf-8')
                  }}
                  className="rf-btn sm"
                >
                  <Download className="w-3 h-3" /> 下载 .SVG
                </button>
                <button
                  type="button"
                  disabled={!canExportFreshSvg || printBusy}
                  onClick={() => void handlePrintPdf()}
                  className="rf-btn sm ghost"
                >
                  {printBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Printer className="w-3 h-3" />}
                  {printBusy ? '准备打印…' : '打印/PDF'}
                </button>
                <button
                  type="button"
                  onClick={closeFullscreen}
                  className="rf-btn sm ghost icon"
                  title="关闭全屏 (Esc)"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
            <div
              className={
                fsFitMode
                  ? 'flex-1 min-h-0 overflow-hidden p-4 flex items-center justify-center'
                  : 'flex-1 min-h-0 overflow-auto p-4'
              }
              style={{ background: 'var(--s0)' }}
            >
              {fsFitMode ? (
                <img
                  src={svgBlobUrl}
                  alt={filenameBase}
                  onDoubleClick={(e) => {
                    e.stopPropagation()
                    setFsFitMode(false)
                    setFsZoom(1.6)
                  }}
                  title="双击放大至 160%"
                  className="max-w-full max-h-full w-auto h-auto object-contain block rounded cursor-zoom-in"
                />
              ) : (
                <img
                  src={svgBlobUrl}
                  alt={filenameBase}
                  onDoubleClick={(e) => {
                    e.stopPropagation()
                    setFsFitMode(true)
                    setFsZoom(1.0)
                  }}
                  title="双击恢复整页自适应"
                  className="block mx-auto rounded cursor-zoom-out"
                  style={{
                    width: `${Math.round(fsZoom * 100)}%`,
                    maxWidth: 'none',
                    height: 'auto',
                  }}
                />
              )}
            </div>
            </div>
          </div>,
          document.body,
        )}
    </div>
  )
})
