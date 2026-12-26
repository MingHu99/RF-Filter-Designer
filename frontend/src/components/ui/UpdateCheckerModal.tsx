import { useCallback, useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  CloudDownload,
  ExternalLink,
  FolderOpen,
  Play,
  RefreshCw,
  ShieldCheck,
  Tag,
  WifiOff,
  X,
} from 'lucide-react'
import { getJsonEnvelope, postJsonEnvelope } from '../../lib/apiClient'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import { useFilterStore } from '../../store/useFilterStore'

export interface ReleaseAssetInfo {
  name: string
  size_bytes: number
  download_url: string
  kind: 'nsis_exe' | 'msi' | 'portable_zip' | 'other'
  downloadable: boolean
  sha256?: string | null
}

export interface GitHubReleaseInfo {
  tag_name: string
  name: string
  published_at: string
  html_url: string
  prerelease: boolean
  body: string
  assets: ReleaseAssetInfo[]
  recommended_asset: ReleaseAssetInfo | null
}

export interface AppUpdateCheckResult {
  current_version: string
  install_flavor?: 'desktop_nsis' | 'desktop_msi' | 'portable' | 'dev'
  repo: string
  releases_url: string
  status: 'update_available' | 'up_to_date' | 'no_releases' | 'offline'
  source?: 'github_api' | 'github_web_fallback' | 'disk_cache' | 'offline'
  has_update: boolean
  include_prerelease: boolean
  latest_release: GitHubReleaseInfo | null
  checked_at: string
  cached: boolean
  stale_cache?: boolean
  error: string | null
}

interface DownloadJobState {
  download_id: string
  asset_name: string
  asset_url: string
  status: 'downloading' | 'downloaded' | 'failed'
  bytes_downloaded: number
  total_bytes: number
  percent: number
  saved_path: string
  sha256?: string | null
  expected_sha256?: string | null
  sha256_verified?: boolean
  error: string | null
}

export interface UpdateCheckerModalProps {
  open: boolean
  onClose: () => void
  initialResult?: AppUpdateCheckResult | null
  onCheckResult?: (res: AppUpdateCheckResult) => void
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '--'
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${bytes} B`
}

function formatAssetKindLabel(kind: ReleaseAssetInfo['kind']): string {
  switch (kind) {
    case 'nsis_exe':
      return 'Windows 安装包 (EXE)'
    case 'msi':
      return 'Windows 安装包 (MSI)'
    case 'portable_zip':
      return '便携压缩包 (ZIP)'
    default:
      return '附加文件'
  }
}

function formatInstallFlavor(flavor?: AppUpdateCheckResult['install_flavor']): string {
  switch (flavor) {
    case 'desktop_nsis':
      return '桌面安装版 (NSIS)'
    case 'desktop_msi':
      return '桌面安装版 (MSI)'
    case 'portable':
      return '绿色便携版'
    case 'dev':
      return '开发模式'
    default:
      return ''
  }
}

function formatSourceBadge(res: AppUpdateCheckResult | null): string | null {
  if (!res) return null
  if (res.stale_cache) return '离线缓存'
  if (res.source === 'github_web_fallback') return '网页降级通道'
  if (res.cached) return '本地缓存'
  return null
}

function formatReleaseDate(iso: string): string {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleDateString('zh-CN', { year: 'numeric', month: '2-digit', day: '2-digit' })
}

export function UpdateCheckerModal({
  open,
  onClose,
  initialResult = null,
  onCheckResult,
}: UpdateCheckerModalProps) {
  const notify = useFilterStore((s) => s.notify)
  const dialogRef = useRef<HTMLDivElement | null>(null)
  const mountedRef = useRef(true)
  const checkAbortRef = useRef<AbortController | null>(null)
  const pollAbortRef = useRef<AbortController | null>(null)
  const pollTimerRef = useRef<number | null>(null)

  const [includePrerelease, setIncludePrerelease] = useState(false)
  const [checking, setChecking] = useState(false)
  const [result, setResult] = useState<AppUpdateCheckResult | null>(initialResult)
  const [dlJob, setDlJob] = useState<DownloadJobState | null>(null)
  const [installing, setInstalling] = useState(false)
  const [actionErr, setActionErr] = useState<string | null>(null)

  useDialogFocusTrap(open, dialogRef, onClose)

  useEffect(() => {
    if (initialResult && !result) {
      setResult(initialResult)
    }
  }, [initialResult, result])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      checkAbortRef.current?.abort()
      pollAbortRef.current?.abort()
      if (pollTimerRef.current !== null) {
        window.clearTimeout(pollTimerRef.current)
        pollTimerRef.current = null
      }
    }
  }, [])

  const runCheck = useCallback(
    async (force: boolean, pre: boolean) => {
      checkAbortRef.current?.abort()
      const ctrl = new AbortController()
      checkAbortRef.current = ctrl
      setChecking(true)
      setActionErr(null)
      try {
        const qs = new URLSearchParams({
          force: force ? 'true' : 'false',
          include_prerelease: pre ? 'true' : 'false',
        })
        const { data } = await getJsonEnvelope<AppUpdateCheckResult>(
          `/api/v1/app/update/check?${qs.toString()}`,
          { signal: ctrl.signal, fallbackError: '检查远程更新失败', timeoutMs: 12_000 },
        )
        if (!mountedRef.current || ctrl.signal.aborted || !data) return
        setResult(data)
        onCheckResult?.(data)
      } catch (e) {
        if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) {
          return
        }
        setActionErr(e instanceof Error ? e.message : '检查远程更新失败')
      } finally {
        if (mountedRef.current && checkAbortRef.current === ctrl) {
          checkAbortRef.current = null
          setChecking(false)
        }
      }
    },
    [onCheckResult],
  )

  useEffect(() => {
    if (!open) return
    if (!result || result.include_prerelease !== includePrerelease) {
      void runCheck(false, includePrerelease)
    }
  }, [open, includePrerelease, result, runCheck])

  const pollDownload = useCallback(
    (downloadId: string) => {
      if (pollTimerRef.current !== null) {
        window.clearTimeout(pollTimerRef.current)
        pollTimerRef.current = null
      }
      const tick = async () => {
        pollAbortRef.current?.abort()
        const ctrl = new AbortController()
        pollAbortRef.current = ctrl
        try {
          const { data } = await getJsonEnvelope<DownloadJobState>(
            `/api/v1/app/update/download/${encodeURIComponent(downloadId)}`,
            { signal: ctrl.signal, timeoutMs: 10_000 },
          )
          if (!mountedRef.current || ctrl.signal.aborted || !data) return
          setDlJob(data)
          if (data.status === 'downloading') {
            pollTimerRef.current = window.setTimeout(() => void tick(), 450)
          } else if (data.status === 'downloaded') {
            notify('success', `更新包已下载完成：${data.asset_name}`, data.saved_path)
          } else if (data.status === 'failed') {
            setActionErr(data.error || '下载更新包失败')
          }
        } catch (e) {
          if (!mountedRef.current || ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) {
            return
          }
          setActionErr(e instanceof Error ? e.message : '轮询下载进度失败')
        }
      }
      void tick()
    },
    [notify],
  )

  const handleStartDownload = async (asset: ReleaseAssetInfo) => {
    setActionErr(null)
    try {
      const { data } = await postJsonEnvelope<DownloadJobState>(
        '/api/v1/app/update/download',
        {
          asset_url: asset.download_url,
          asset_name: asset.name,
          expected_sha256: asset.sha256 ?? null,
          expected_size_bytes: asset.size_bytes > 0 ? asset.size_bytes : null,
        },
        { fallbackError: '启动更新包下载失败', timeoutMs: 15_000 },
      )
      if (!mountedRef.current || !data) return
      setDlJob(data)
      pollDownload(data.download_id)
    } catch (e) {
      if (!mountedRef.current) return
      setActionErr(e instanceof Error ? e.message : '启动更新包下载失败')
    }
  }

  const handleInstall = async (revealOnly: boolean) => {
    if (!dlJob || dlJob.status !== 'downloaded' || installing) return
    setInstalling(true)
    setActionErr(null)
    try {
      const { data } = await postJsonEnvelope<{ message?: string }>(
        '/api/v1/app/update/install',
        { download_id: dlJob.download_id, reveal_only: revealOnly },
        { fallbackError: '启动安装程序失败', timeoutMs: 15_000 },
      )
      if (!mountedRef.current) return
      notify('success', revealOnly ? '已定位更新包目录' : '已启动更新安装向导', data?.message)
    } catch (e) {
      if (!mountedRef.current) return
      setActionErr(e instanceof Error ? e.message : '启动安装程序失败')
    } finally {
      if (mountedRef.current) setInstalling(false)
    }
  }

  if (!open) return null

  const rel = result?.latest_release ?? null
  const downloadableAssets = rel?.assets.filter((a) => a.downloadable) ?? []
  const buildAppVersion = typeof __APP_VERSION__ === 'string' && __APP_VERSION__ ? __APP_VERSION__ : '0.3.0'
  const flavorLabel = formatInstallFlavor(result?.install_flavor)
  const sourceBadge = formatSourceBadge(result)

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: 'rgba(2, 6, 16, 0.56)', backdropFilter: 'blur(4px)' }}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label="检查软件更新"
        className="rf-glass-pop w-full max-w-xl rounded-xl overflow-hidden flex flex-col max-h-[82vh]"
        style={{
          background: 'var(--s2)',
          border: '1px solid var(--ln3)',
          boxShadow: 'var(--shadow-lg)',
        }}
      >
        {/* Header */}
        <div
          className="px-4 py-3 flex items-center justify-between gap-2 border-b shrink-0"
          style={{ background: 'var(--s3)', borderColor: 'var(--ln)' }}
        >
          <div className="flex items-center gap-2 min-w-0">
            <CloudDownload className="w-4 h-4 shrink-0" style={{ color: 'var(--ac)' }} />
            <div className="min-w-0">
              <h2 className="text-xs font-semibold truncate" style={{ color: 'var(--t0)' }}>
                软件在线更新 · GitHub Releases
              </h2>
              <p className="text-[10.5px] rf-mono truncate" style={{ color: 'var(--t3)' }}>
                当前版本 v{result?.current_version ?? buildAppVersion}
                {flavorLabel ? ` · ${flavorLabel}` : ''} · {result?.repo ?? 'MingHu99/RF-Filter-Designer'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rf-btn icon sm ghost"
            aria-label="关闭更新窗口"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-4 space-y-3 overflow-y-auto text-xs">
          {/* Controls bar */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label
              className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer select-none"
              style={{ color: 'var(--t2)' }}
            >
              <input
                type="checkbox"
                checked={includePrerelease}
                onChange={(e) => {
                  const next = e.target.checked
                  setIncludePrerelease(next)
                  void runCheck(true, next)
                }}
              />
              <span>包含预发布版 (Beta / Pre-release)</span>
            </label>
            <div className="flex items-center gap-1.5">
              {result?.releases_url && (
                <a
                  href={result.releases_url}
                  target="_blank"
                  rel="noreferrer"
                  className="rf-btn sm ghost"
                  title="在浏览器打开 GitHub Releases 页面"
                >
                  <ExternalLink className="w-3 h-3" /> GitHub 发布页
                </a>
              )}
              <button
                type="button"
                disabled={checking}
                onClick={() => void runCheck(true, includePrerelease)}
                className="rf-btn sm acc"
              >
                <RefreshCw className={`w-3 h-3 ${checking ? 'animate-spin' : ''}`} />
                {checking ? '检查中...' : '立即检查'}
              </button>
            </div>
          </div>

          {/* Status Banner */}
          {checking && !result && (
            <div className="rf-banner">正在连接 GitHub Releases 查询最新版本...</div>
          )}

          {result?.status === 'offline' && (
            <div className="rf-banner warn flex items-start gap-2">
              <WifiOff className="w-4 h-4 shrink-0 mt-0.5" style={{ color: 'var(--wa)' }} />
              <div className="min-w-0">
                <div className="font-semibold">
                  暂时无法连接 GitHub 远程仓库{result.stale_cache ? '（下方展示上次缓存版本）' : ''}
                </div>
                <div className="text-[11px] mt-0.5 break-words" style={{ color: 'var(--t2)' }}>
                  {result.error || '当前处于离线环境或网络代理受限，本软件离线设计功能不受任何影响。'}
                </div>
              </div>
            </div>
          )}

          {result?.status !== 'offline' && result?.error && (
            <div className="rf-banner text-[11px]" style={{ color: 'var(--t2)' }}>
              {result.error}
            </div>
          )}

          {result?.status === 'up_to_date' && (
            <div className="rf-banner ok flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 shrink-0" style={{ color: 'var(--ok)' }} />
              <span>
                当前已是最新版本（本地 <b className="rf-mono">v{result.current_version}</b>
                {rel ? ` · 远程最新 ${rel.tag_name}` : ''}）
              </span>
            </div>
          )}

          {result?.status === 'update_available' && rel && (
            <div className="rf-banner ok flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Tag className="w-4 h-4 shrink-0" style={{ color: 'var(--ok)' }} />
                <span className="truncate">
                  发现新版本 <b className="rf-mono">{rel.tag_name}</b>
                  {rel.prerelease ? ' (Pre-release)' : ''}
                </span>
              </div>
              {rel.published_at && (
                <span className="text-[10.5px] rf-mono shrink-0" style={{ color: 'var(--t3)' }}>
                  {formatReleaseDate(rel.published_at)}
                </span>
              )}
            </div>
          )}

          {result?.status === 'no_releases' && (
            <div className="rf-banner">
              远程仓库暂未找到符合条件的发行版（尝试勾选「包含预发布版」后重新检查）。
            </div>
          )}

          {actionErr && (
            <div className="rf-banner bad text-[11px] break-words">{actionErr}</div>
          )}

          {/* Release Notes & Assets */}
          {rel && (
            <div
              className="rounded-lg p-3 space-y-2.5"
              style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="font-semibold truncate" style={{ color: 'var(--t0)' }}>
                    {rel.name || rel.tag_name}
                  </span>
                  <span className={`rf-tag ${rel.prerelease ? 'wa' : 'ok'}`}>
                    {rel.prerelease ? 'Pre-release' : 'Stable'}
                  </span>
                  {sourceBadge && <span className="rf-tag">{sourceBadge}</span>}
                </div>
                <a
                  href={rel.html_url}
                  target="_blank"
                  rel="noreferrer"
                  className="text-[11px] inline-flex items-center gap-1 hover:underline shrink-0"
                  style={{ color: 'var(--ac-tx)' }}
                >
                  查看完整说明 <ExternalLink className="w-3 h-3" />
                </a>
              </div>

              {rel.body.trim() && (
                <pre
                  className="text-[11px] leading-relaxed whitespace-pre-wrap break-words rounded p-2.5 max-h-44 overflow-y-auto font-sans"
                  style={{
                    background: 'var(--s0)',
                    border: '1px solid var(--ln)',
                    color: 'var(--t1)',
                  }}
                >
                  {rel.body.trim()}
                </pre>
              )}

              {/* Downloadable Installer Assets */}
              {downloadableAssets.length > 0 && (
                <div className="space-y-1.5 pt-1">
                  <div className="text-[11px] font-semibold" style={{ color: 'var(--t2)' }}>
                    可下载发行包（安全下载至本地 exports/updates 目录）
                  </div>
                  <div className="space-y-1.5">
                    {downloadableAssets.map((asset) => {
                      const isRec = rel.recommended_asset?.name === asset.name
                      const isThisDl = dlJob?.asset_name === asset.name
                      const isBusy = dlJob?.status === 'downloading'
                      return (
                        <div
                          key={asset.name}
                          className="rounded px-2.5 py-2 flex flex-wrap items-center justify-between gap-2"
                          style={{
                            background: 'var(--s2)',
                            border: `1px solid ${isRec ? 'var(--ac-l)' : 'var(--ln)'}`,
                          }}
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="rf-mono text-[11px] font-medium truncate" style={{ color: 'var(--t0)' }}>
                                {asset.name}
                              </span>
                              {isRec && <span className="rf-tag cy">推荐</span>}
                            </div>
                            <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
                              {formatAssetKindLabel(asset.kind)} · {formatBytes(asset.size_bytes)}
                              {asset.sha256 ? ` · SHA-256 ${asset.sha256.slice(0, 10)}…` : ''}
                            </div>
                          </div>
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => void handleStartDownload(asset)}
                            className={`rf-btn sm ${isRec ? 'pri' : 'ghost'}`}
                          >
                            <CloudDownload className="w-3 h-3" />
                            {isThisDl && isBusy ? `下载中 ${dlJob.percent.toFixed(0)}%` : '下载安装包'}
                          </button>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Active / Completed Download Progress Bar */}
          {dlJob && (
            <div
              className="rounded-lg p-3 space-y-2"
              style={{ background: 'var(--s1)', border: '1px solid var(--ln2)' }}
            >
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="font-medium truncate" style={{ color: 'var(--t0)' }}>
                  {dlJob.status === 'downloaded'
                    ? `已下载：${dlJob.asset_name}`
                    : dlJob.status === 'failed'
                      ? `下载失败：${dlJob.asset_name}`
                      : `正在下载：${dlJob.asset_name}`}
                </span>
                <span className="rf-mono shrink-0" style={{ color: 'var(--t2)' }}>
                  {dlJob.percent.toFixed(1)}% · {formatBytes(dlJob.bytes_downloaded)}
                  {dlJob.total_bytes > 0 ? ` / ${formatBytes(dlJob.total_bytes)}` : ''}
                </span>
              </div>
              <div
                className="h-1.5 w-full rounded-full overflow-hidden"
                style={{ background: 'var(--s3)' }}
              >
                <div
                  className="h-full transition-all"
                  style={{
                    width: `${Math.max(2, Math.min(100, dlJob.percent))}%`,
                    background:
                      dlJob.status === 'failed'
                        ? 'var(--er)'
                        : dlJob.status === 'downloaded'
                          ? 'var(--ok)'
                          : 'var(--ac)',
                  }}
                />
              </div>
              {dlJob.status === 'downloaded' && (
                <div className="space-y-1.5 pt-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      {dlJob.sha256_verified && (
                        <span
                          className="rf-tag ok inline-flex items-center gap-1 shrink-0"
                          title={`SHA-256: ${dlJob.sha256 ?? ''}`}
                        >
                          <ShieldCheck className="w-3 h-3" /> SHA-256 已校验
                        </span>
                      )}
                      <span
                        className="rf-mono text-[10px] truncate max-w-[260px]"
                        style={{ color: 'var(--t3)' }}
                        title={dlJob.saved_path}
                      >
                        {dlJob.saved_path}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={installing}
                        onClick={() => void handleInstall(true)}
                        className="rf-btn sm ghost"
                      >
                        <FolderOpen className="w-3 h-3" /> 打开目录
                      </button>
                      {!dlJob.asset_name.toLowerCase().endsWith('.zip') && (
                        <button
                          type="button"
                          disabled={installing}
                          onClick={() => void handleInstall(false)}
                          className="rf-btn sm pri"
                        >
                          <Play className="w-3 h-3" /> 启动安装向导
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="text-[10px]" style={{ color: 'var(--t3)' }}>
                    提示：覆盖安装前请先保存当前滤波器工程并停止运行中的 HFSS / 开源 EM 任务，用户工程目录不会受升级影响。
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
