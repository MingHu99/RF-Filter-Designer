import { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowRight,
  Box,
  Camera,
  ChevronDown,
  CloudDownload,
  Columns2,
  FileCode2,
  FolderCog,
  FolderOpen,
  History,
  Layers,
  Link2,
  Maximize2,
  Minimize2,
  Moon,
  PackageCheck,
  PanelRightOpen,
  Play,
  Radio,
  Redo2,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Sun,
  Undo2,
  X,
  Zap,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { ResponsePlots } from './components/ResponsePlots'
import { SpecPanel } from './components/SpecPanel'
import { Stage1RightInspector } from './components/Stage1RightInspector'
import { StatusBar } from './components/layout/StatusBar'
import { TopKpiStrip } from './components/layout/TopKpiStrip'
import { ErrorBoundary } from './components/ui/ErrorBoundary'
import { getFilterFamilyLabel } from './lib/familyLabels'
import { isPlanarLpfKind } from './lib/payloads/planarAndWaveguidePayload'
import { SplitResizer, useResizablePane } from './components/ui/SplitResizer'
import { NotificationBell, ToastStack } from './components/ui/ToastCenter'
import { computeMixedConductorLoss } from './components/em/MaterialDualSwatch'

const CommandPalette = lazy(() =>
  import('./components/ui/CommandPalette').then((m) => ({ default: m.CommandPalette })),
)
const ExportCenterModal = lazy(() =>
  import('./components/ui/ExportCenterModal').then((m) => ({ default: m.ExportCenterModal })),
)
const RevisionHistoryModal = lazy(() =>
  import('./components/ui/RevisionHistoryModal').then((m) => ({ default: m.RevisionHistoryModal })),
)
const UpdateCheckerModal = lazy(() =>
  import('./components/ui/UpdateCheckerModal').then((m) => ({ default: m.UpdateCheckerModal })),
)
import type { AppUpdateCheckResult } from './components/ui/UpdateCheckerModal'
const HfssStoragePopover = lazy(() =>
  import('./components/em/HfssStoragePopover').then((m) => ({ default: m.HfssStoragePopover })),
)
import { getJsonEnvelope, postJsonEnvelope } from './lib/apiClient'
import {
  fetchTauriBackendStatus,
  isTauriRuntime,
  openProjectsDirDesktop,
  pickProjectsDirDesktop,
} from './lib/apiBase'
import {
  computeCavityClearances,
  isBoxGridCoaxialAssembly,
  isCascadedTripletCoaxialAssembly,
  isCulDeSacCoaxialAssembly,
} from './lib/cavityTelemetry'
import { hasOpenModalInStack } from './lib/useDialogFocusTrap'
import {
  type ActivePlotTab,
  type PhysViewportMode,
  type ReliabilitySubMode,
  type WorkflowStage,
  useFilterStore,
  validateSynthSpecPreflight,
} from './store/useFilterStore'

const LINEAGE_STAGES: {
  id: WorkflowStage
  no: string
  label: string
  shortLabel: string
  shortcut: string
}[] = [
  { id: 'synth', no: '①', label: '综合与拓扑', shortLabel: '综合', shortcut: 'Alt+1' },
  { id: 'em', no: '②', label: '物理与3D结构', shortLabel: '物理3D', shortcut: 'Alt+2' },
  { id: 'hfss', no: '③', label: 'HFSS全波与交付', shortLabel: 'HFSS交付', shortcut: 'Alt+3' },
  { id: 'debug', no: '④', label: '实测诊断与CAT', shortLabel: '实测CAT', shortcut: 'Alt+4' },
  { id: 'analysis', no: '⑤', label: '工程可靠性', shortLabel: '可靠性', shortcut: 'Alt+5' },
]

const STAGE2_VIEWPORTS: { id: PhysViewportMode; label: string }[] = [
  { id: 'k_cal', label: '单腔/端口/双腔标定' },
  { id: 'assembly3d', label: '整机 3D 装配' },
  { id: 'lid_bore', label: '顶盖防破孔钻孔图' },
]

const STAGE4_MODES: { id: 'cme' | 'cat'; label: string }[] = [
  { id: 'cme', label: '🔬 离线/HFSS 矩阵诊断 (CME)' },
  { id: 'cat', label: '📡 在线矢网引导调谐 (CAT)' },
]

const NON_TEXT_INPUT_TYPES = new Set([
  'range',
  'checkbox',
  'radio',
  'button',
  'submit',
  'reset',
])

export default function App() {
  const {
    spec,
    hasResponse,
    snapshotsCount,
    hasActiveMatrix,
    refMatrix,
    activeStage,
    activeTab,
    reliabilitySubMode,
    physViewportMode,
    benchSource,
    theme,
    uiSurface,
    cavityConfig,
    emUnitSim,
    emSmData,
    emLiveTuneOverrides,
    hfssHalfSymmetry,
    hfssDrawerOpen,
    hfssPillStatus,
    specCollapsed,
    coTuneSplitOpen,
    zenFocusMode,
    staleStages,
    dismissedStaleStages,
    dismissStageStale,
    catSessionBadge,
    hasAnalysisResult,
    hasEmResult,
    isSynthesizing,
    canUndo,
    canRedo,
    init,
    synthesize,
    setActiveStage,
    setActiveTab,
    setReliabilitySubMode,
    setPhysViewportMode,
    setBenchSource,
    toggleTheme,
    toggleUiSurface,
    setDimensionFormat,
    setCavityConfig,
    setHfssDrawerOpen,
    setCoTuneSplitOpen,
    toggleZenFocusMode,
    setCommandPaletteOpen,
    setExportCenterOpen,
    undo,
    redo,
    addSnapshot,
    exportProjectJson,
    importProjectJson,
    currentProjectId,
    managedProjects,
    storeError,
    fetchManagedProjects,
    saveManagedProject,
    openManagedProject,
    deleteManagedProject,
  } = useFilterStore(
    useShallow((s) => ({
      spec: s.spec,
      hasResponse: s.response !== null,
      snapshotsCount: s.snapshots.length,
      hasActiveMatrix: s.activeMatrix !== null,
      refMatrix: s.goldenResult?.matrix ?? s.activeMatrix,
      activeStage: s.activeStage,
      activeTab: s.activeTab,
      reliabilitySubMode: s.reliabilitySubMode,
      physViewportMode: s.physViewportMode,
      benchSource: s.benchSource,
      theme: s.theme,
      uiSurface: s.uiSurface,
      cavityConfig: s.cavityConfig,
      emUnitSim: s.emUnitSim,
      emSmData: s.emSmData,
      emLiveTuneOverrides: s.emLiveTuneOverrides,
      hfssHalfSymmetry: s.hfssHalfSymmetry,
      hfssDrawerOpen: s.hfssDrawerOpen,
      hfssPillStatus: s.hfssPillStatus,
      specCollapsed: s.specCollapsed,
      coTuneSplitOpen: s.coTuneSplitOpen,
      zenFocusMode: s.zenFocusMode,
      staleStages: s.staleStages,
      dismissedStaleStages: s.dismissedStaleStages,
      dismissStageStale: s.dismissStageStale,
      catSessionBadge: s.catSessionBadge,
      hasAnalysisResult: Boolean(s.timeDomain || s.monteCarlo || s.powerHandling || s.thermalDrift),
      hasEmResult: Boolean(
        s.emSmData || s.emSceneData || s.emCalData || s.emUnitSim || s.planarAsmConverged,
      ),
      isSynthesizing: s.isSynthesizing,
      canUndo: s.historyIndex > 0,
      canRedo: s.historyIndex < s.history.length - 1,
      init: s.init,
      synthesize: s.synthesize,
      setActiveStage: s.setActiveStage,
      setActiveTab: s.setActiveTab,
      setReliabilitySubMode: s.setReliabilitySubMode,
      setPhysViewportMode: s.setPhysViewportMode,
      setBenchSource: s.setBenchSource,
      toggleTheme: s.toggleTheme,
      toggleUiSurface: s.toggleUiSurface,
      setDimensionFormat: s.setDimensionFormat,
      setCavityConfig: s.setCavityConfig,
      setHfssDrawerOpen: s.setHfssDrawerOpen,
      setCoTuneSplitOpen: s.setCoTuneSplitOpen,
      toggleZenFocusMode: s.toggleZenFocusMode,
      setCommandPaletteOpen: s.setCommandPaletteOpen,
      setExportCenterOpen: s.setExportCenterOpen,
      undo: s.undo,
      redo: s.redo,
      addSnapshot: s.addSnapshot,
      exportProjectJson: s.exportProjectJson,
      importProjectJson: s.importProjectJson,
      currentProjectId: s.currentProjectId,
      managedProjects: s.managedProjects,
      storeError: s.error,
      fetchManagedProjects: s.fetchManagedProjects,
      saveManagedProject: s.saveManagedProject,
      openManagedProject: s.openManagedProject,
      deleteManagedProject: s.deleteManagedProject,
    })),
  )

  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const fileMenuRef = useRef<HTMLDivElement | null>(null)
  const workbenchBodyRef = useRef<HTMLDivElement | null>(null)
  const [fileMenuOpen, setFileMenuOpen] = useState(false)
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)
  const [revisionModalOpen, setRevisionModalOpen] = useState(false)
  const [updateModalOpen, setUpdateModalOpen] = useState(false)
  const [updateCheckInfo, setUpdateCheckInfo] = useState<AppUpdateCheckResult | null>(null)
  const [desktopBackendError, setDesktopBackendError] = useState<string | null>(null)
  const [workspaceProjectsDir, setWorkspaceProjectsDir] = useState<string>('')
  const [workspaceDirBusy, setWorkspaceDirBusy] = useState(false)
  const [stage1RightCollapsed, setStage1RightCollapsed] = useState(false)
  const [matrixPaneWidth, adjustMatrixPaneWidth, resetMatrixPaneWidth] = useResizablePane(
    'stage1_right_w',
    380,
    280,
    560,
    {
      containerRef: workbenchBodyRef,
      axis: 'width',
      minSiblingPx: 420,
      otherPanePx: zenFocusMode ? 12 : specCollapsed ? 56 : 290,
    },
  )

  const refreshWorkspaceDir = async () => {
    try {
      const { data } = await getJsonEnvelope<{ projects_dir?: string }>('/api/v1/projects/workspace', {
        timeoutMs: 12_000,
      })
      if (data?.projects_dir) {
        setWorkspaceProjectsDir(String(data.projects_dir))
      }
    } catch {
      // Non-fatal
    }
  }

  const handleOpenWorkspaceDir = async () => {
    try {
      if (isTauriRuntime()) {
        await openProjectsDirDesktop(workspaceProjectsDir || undefined)
        return
      }
      if (workspaceProjectsDir && navigator.clipboard) {
        await navigator.clipboard.writeText(workspaceProjectsDir)
        useFilterStore
          .getState()
          .notify('info', '已复制工程目录路径', workspaceProjectsDir)
      }
    } catch (e) {
      useFilterStore
        .getState()
        .notify('error', '打开工程目录失败', e instanceof Error ? e.message : String(e))
    }
  }

  const handleChangeWorkspaceDir = async () => {
    setWorkspaceDirBusy(true)
    try {
      let chosen: string | null = null
      if (isTauriRuntime()) {
        chosen = await pickProjectsDirDesktop(workspaceProjectsDir || undefined)
      } else {
        const entered = window.prompt(
          '请输入新的工程默认保存文件夹路径（立即生效，以后保存的工程都将默认放在该目录下）：',
          workspaceProjectsDir,
        )
        chosen = entered && entered.trim() ? entered.trim() : null
      }
      if (!chosen) return
      const { data } = await postJsonEnvelope<{ projects_dir?: string }>(
        '/api/v1/projects/workspace',
        { projects_dir: chosen },
        { fallbackError: '切换工程目录失败', timeoutMs: 15_000 },
      )
      if (!data?.projects_dir) {
        throw new Error('切换工程目录失败')
      }
      setWorkspaceProjectsDir(String(data.projects_dir))
      await fetchManagedProjects()
      useFilterStore
        .getState()
        .notify('success', '已更改默认工程保存目录', String(data.projects_dir))
    } catch (e) {
      useFilterStore
        .getState()
        .notify('error', '更改工程目录失败', e instanceof Error ? e.message : String(e))
    } finally {
      setWorkspaceDirBusy(false)
    }
  }

  useEffect(() => {
    void init()
    void refreshWorkspaceDir()
    void fetchTauriBackendStatus().then((status) => {
      if (status?.projects_dir) {
        setWorkspaceProjectsDir(status.projects_dir)
      }
      if (status && status.startup_error) {
        setDesktopBackendError(status.startup_error)
      }
    })
  }, [init])

  // Re-query Tauri sidecar diagnostics if backend init fails so delayed startup crashes surface
  useEffect(() => {
    if (!storeError || !isTauriRuntime()) return
    void fetchTauriBackendStatus().then((status) => {
      if (status?.startup_error) {
        setDesktopBackendError(status.startup_error)
      }
    })
  }, [storeError])

  useEffect(() => {
    const onOpenUpdateChecker = () => setUpdateModalOpen(true)
    window.addEventListener('rf:open-update-checker', onOpenUpdateChecker)
    return () => window.removeEventListener('rf:open-update-checker', onOpenUpdateChecker)
  }, [])

  // Silent, non-blocking startup check for remote GitHub Releases (stable channel by default; never nags when offline)
  useEffect(() => {
    const ctrl = new AbortController()
    const timer = window.setTimeout(() => {
      void getJsonEnvelope<AppUpdateCheckResult>(
        '/api/v1/app/update/check?force=false&include_prerelease=false',
        { signal: ctrl.signal, timeoutMs: 8_000 },
      )
        .then(({ data }) => {
          if (!ctrl.signal.aborted && data) {
            setUpdateCheckInfo(data)
          }
        })
        .catch(() => {
          // Offline / network restricted — stay completely silent
        })
    }, 3000)
    return () => {
      window.clearTimeout(timer)
      ctrl.abort()
    }
  }, [])

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    document.documentElement.classList.toggle('dark', theme === 'dark')
  }, [theme])

  useEffect(() => {
    document.documentElement.setAttribute('data-surface', uiSurface)
  }, [uiSurface])

  useEffect(() => {
    if (!fileMenuOpen) {
      setConfirmDeleteId(null)
      return
    }
    const onPointerDown = (e: MouseEvent) => {
      if (fileMenuRef.current && !fileMenuRef.current.contains(e.target as Node)) {
        setFileMenuOpen(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        setFileMenuOpen(false)
      }
    }
    window.addEventListener('mousedown', onPointerDown)
    window.addEventListener('keydown', onKeyDown, true)
    return () => {
      window.removeEventListener('mousedown', onPointerDown)
      window.removeEventListener('keydown', onKeyDown, true)
    }
  }, [fileMenuOpen])

  // Global V4 EDA Keyboard Shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const isTextInput =
        target?.tagName === 'TEXTAREA' ||
        target?.tagName === 'SELECT' ||
        Boolean(target?.isContentEditable) ||
        (target?.tagName === 'INPUT' &&
          !NON_TEXT_INPUT_TYPES.has((target as HTMLInputElement).type))

      const stKey = useFilterStore.getState()
      const modalOpen =
        hasOpenModalInStack() ||
        revisionModalOpen ||
        stKey.commandPaletteOpen ||
        stKey.exportCenterOpen

      if (!modalOpen && (e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault()
        const activeEl = document.activeElement
        if (activeEl instanceof HTMLInputElement && activeEl.dataset.numericInput === 'true') {
          activeEl.blur()
        }
        const st = useFilterStore.getState()
        if (!e.repeat && !st.isSynthesizing) {
          void st.synthesize()
        }
        return
      }

      if (!modalOpen && e.altKey && !e.ctrlKey && !e.metaKey) {
        if (e.code === 'Digit1') {
          e.preventDefault()
          useFilterStore.getState().setActiveStage('synth')
          return
        }
        if (e.code === 'Digit2') {
          e.preventDefault()
          useFilterStore.getState().setActiveStage('em')
          return
        }
        if (e.code === 'Digit3') {
          e.preventDefault()
          useFilterStore.getState().setActiveStage('hfss')
          return
        }
        if (e.code === 'Digit4') {
          e.preventDefault()
          useFilterStore.getState().setActiveStage('debug')
          return
        }
        if (e.code === 'Digit5') {
          e.preventDefault()
          useFilterStore.getState().setActiveStage('analysis')
          return
        }
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        const st = useFilterStore.getState()
        if (hasOpenModalInStack() && !st.commandPaletteOpen && !st.exportCenterOpen && !revisionModalOpen) {
          return
        }
        e.preventDefault()
        const nextOpen = !st.commandPaletteOpen
        if (nextOpen) {
          if (st.exportCenterOpen) st.setExportCenterOpen(false)
          if (revisionModalOpen) setRevisionModalOpen(false)
        }
        st.setCommandPaletteOpen(nextOpen)
        return
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'e') {
        const st = useFilterStore.getState()
        if (hasOpenModalInStack() && !st.commandPaletteOpen && !st.exportCenterOpen && !revisionModalOpen) {
          return
        }
        e.preventDefault()
        const nextOpen = !st.exportCenterOpen
        if (nextOpen) {
          if (st.commandPaletteOpen) st.setCommandPaletteOpen(false)
          if (revisionModalOpen) setRevisionModalOpen(false)
        }
        st.setExportCenterOpen(nextOpen)
        return
      }

      if (e.key === 'Escape') {
        if (e.defaultPrevented || hasOpenModalInStack()) {
          return
        }
        const st = useFilterStore.getState()
        const isDirtyNumeric = target?.getAttribute('data-numeric-dirty') === 'true'
        if (st.specPeekOpen && !isDirtyNumeric) {
          e.preventDefault()
          st.setSpecPeekOpen(false)
          return
        }
        if (isTextInput) {
          return
        }
        if (revisionModalOpen) {
          e.preventDefault()
          setRevisionModalOpen(false)
          return
        }
        if (st.commandPaletteOpen) {
          e.preventDefault()
          st.setCommandPaletteOpen(false)
          return
        }
        if (st.exportCenterOpen) {
          e.preventDefault()
          st.setExportCenterOpen(false)
          return
        }
        if (st.hfssDrawerOpen) {
          e.preventDefault()
          st.setHfssDrawerOpen(false)
          return
        }
        if (st.zenFocusMode) {
          e.preventDefault()
          st.setZenFocusMode(false)
        }
        return
      }

      if (
        !modalOpen &&
        !isTextInput &&
        e.shiftKey &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        e.key.toLowerCase() === 'l'
      ) {
        e.preventDefault()
        const st = useFilterStore.getState()
        if (
          !st.coTuneSplitOpen &&
          st.cavityConfig.filterKind === 'waveguide_iris' &&
          st.cavityConfig.waveguideMode === 'circular'
        ) {
          st.notify('info', '圆波导 TE111 暂不支持分屏联调', '请在阶段 ③/④ 直接运行全波或 CME 诊断')
          return
        }
        st.setCoTuneSplitOpen(!st.coTuneSplitOpen)
        return
      }

      if (!modalOpen && (e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 's') {
        e.preventDefault()
        void useFilterStore.getState().saveManagedProject()
        return
      }

      if (
        !modalOpen &&
        !isTextInput &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        !e.shiftKey &&
        e.key.toLowerCase() === 'f'
      ) {
        e.preventDefault()
        useFilterStore.getState().toggleZenFocusMode()
        return
      }

      if (!modalOpen && !isTextInput && (e.ctrlKey || e.metaKey)) {
        if (e.key.toLowerCase() === 'z' && !e.shiftKey) {
          e.preventDefault()
          useFilterStore.getState().undo()
        } else if (
          (e.key.toLowerCase() === 'z' && e.shiftKey) ||
          e.key.toLowerCase() === 'y'
        ) {
          e.preventDefault()
          useFilterStore.getState().redo()
        }
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [revisionModalOpen])

  const livePhysTelemetry = useMemo(() => {
    const dual = computeMixedConductorLoss(
      cavityConfig.material,
      cavityConfig.resonatorMaterial,
      spec.center_freq_mhz,
      cavityConfig.cavityWidthMm,
      cavityConfig.rodDiameterMm,
    )
    const unitQu =
      emUnitSim && typeof (emUnitSim as { unloaded_q?: unknown }).unloaded_q === 'number'
        ? Math.round((emUnitSim as { unloaded_q: number }).unloaded_q)
        : null
    const effRsRatio =
      0.32 * Math.sqrt(5.8e7 / dual.mH.sigma) + 0.68 * Math.sqrt(5.8e7 / dual.mP.sigma)
    const estQu = Math.round(
      (5200 * (cavityConfig.cavityWidthMm / 24.0) * (cavityConfig.cavityHeightMm / 24.0)) /
        Math.max(0.4, effRsRatio * Math.sqrt(Math.max(0.2, spec.center_freq_mhz / 2000))),
    )
    const mixedQu = unitQu ?? estQu
    const clr = computeCavityClearances(cavityConfig, emSmData, emLiveTuneOverrides, spec.order)

    return {
      mixedQu,
      compositeCte: dual.compositeCte,
      housingShort: dual.mH.short,
      postShort: dual.mP.short,
      minGapMm: clr.minClearanceMm,
    }
  }, [cavityConfig, emUnitSim, emSmData, emLiveTuneOverrides, spec.center_freq_mhz, spec.order])

  const staleCount = useMemo(
    () => Object.values(staleStages).filter(Boolean).length,
    [staleStages],
  )

  const showSynthWorkspace =
    activeStage === 'synth' && activeTab !== 'diplexer' && !coTuneSplitOpen

  const renderLineageStatus = (stage: WorkflowStage) => {
    const stale = staleStages[stage]
    if (stale) {
      return (
        <span className="rf-lst stale" title={`待同步：${stale}`} aria-label={`待同步：${stale}`}>
          ⟳
        </span>
      )
    }
    if (stage === 'synth' && hasActiveMatrix && !staleStages.synth) {
      return <span className="rf-lst ok">✓</span>
    }
    if (stage === 'em' && hasEmResult) return <span className="rf-lst ok">✓</span>
    if (stage === 'hfss' && (hfssPillStatus?.stage === 'completed' || hfssPillStatus?.stage === 'ready')) {
      return <span className="rf-lst ok">✓</span>
    }
    if (stage === 'debug' && catSessionBadge?.converged) return <span className="rf-lst ok">✓</span>
    if (stage === 'analysis' && hasAnalysisResult) return <span className="rf-lst ok">✓</span>
    return null
  }

  const openHfssHubOrDrawer = () => {
    if (coTuneSplitOpen) {
      if (cavityConfig.filterKind === 'coaxial_cavity') {
        setHfssDrawerOpen(!hfssDrawerOpen)
      } else {
        setCoTuneSplitOpen(false)
        setActiveStage('hfss')
      }
      return
    }
    setActiveStage('hfss')
  }

  const hfssPillEl = (
    <button
      type="button"
      onClick={openHfssHubOrDrawer}
      className={`rf-pill ${
        hfssPillStatus?.stage === 'analyzing' || hfssPillStatus?.stage === 'updating'
          ? 'run'
          : staleStages.hfss || staleStages.em
            ? 'warn'
            : ''
      }`}
      title="进入 ③ HFSS 全波 Auto-ASM 与交付中心（联调分屏下展开伴随抽屉）"
    >
      <span
        className="w-1.5 h-1.5 rounded-full shrink-0"
        style={{
          background:
            hfssPillStatus?.stage === 'analyzing' || hfssPillStatus?.stage === 'updating'
              ? 'var(--ac)'
              : hfssPillStatus?.stage === 'failed'
                ? 'var(--er)'
                : staleStages.hfss || staleStages.em
                  ? 'var(--wa)'
                  : 'var(--ok)',
        }}
      />
      <span>HFSS{hfssPillStatus?.version ? ` ${hfssPillStatus.version}` : ''}</span>
      <span style={{ color: 'var(--t4)' }}>·</span>
      <span>
        {cavityConfig.filterKind === 'coaxial_cavity' &&
        !isBoxGridCoaxialAssembly(spec.order, refMatrix) &&
        !isCulDeSacCoaxialAssembly(spec.order, refMatrix) &&
        !isCascadedTripletCoaxialAssembly(spec.order, refMatrix) &&
        hfssHalfSymmetry
          ? '半模型'
          : '全模型'}
      </span>
      <span style={{ color: 'var(--t4)' }}>·</span>
      <span style={{ color: staleStages.hfss || staleStages.em ? 'var(--wa)' : 'var(--t2)' }}>
        {hfssPillStatus?.label ?? (staleStages.hfss || staleStages.em ? '待同步' : '就绪')}
      </span>
    </button>
  )

  const tuneStepLabel =
    cavityConfig.filterKind === 'coaxial_cavity' ? '活调螺钉' : '改版修寸'

  const loopChainEl = (
    <div className="rf-chain hidden xl:inline-flex">
      {[tuneStepLabel, '同步 HFSS', '求解 S2P', 'CME 提取', '回写'].map((lbl, idx) => (
        <span key={lbl} className="inline-flex items-center gap-1 border-0 p-0">
          {idx > 0 && <i className="not-italic" style={{ color: 'var(--t4)' }}>→</i>}
          <span className={coTuneSplitOpen && idx === 3 ? 'cur' : idx < 2 && hasEmResult ? 'on' : ''}>
            {lbl}
          </span>
        </span>
      ))}
    </div>
  )

  return (
    <div className="rf-shell relative min-h-screen lg:min-h-0 lg:h-full w-full lg:overflow-hidden flex flex-col">
      <div className="rf-glass-ambient" aria-hidden="true" />
      {desktopBackendError && (
        <div
          className="shrink-0 border-b px-3 py-1 text-xs flex items-center justify-between gap-2"
          style={{
            background: 'var(--er-s)',
            borderColor: 'var(--er-l)',
            color: 'var(--er-tx)',
          }}
        >
          <span>本地桌面后端启动失败：{desktopBackendError}</span>
          <button
            type="button"
            onClick={() => setDesktopBackendError(null)}
            className="underline cursor-pointer font-medium"
            style={{ color: 'var(--er-tx)' }}
          >
            关闭
          </button>
        </div>
      )}

      {/* ==================================================================
          L1 Chrome Row 1: 38px Top Bar (Exact V4 Layout)
          Brand · Lineage ①→②→③→④ · Inline KPIs · Ctrl+K · Co-Tune · Export · Undo/Redo · Bell
         ================================================================== */}
      <header className="rf-tb">
        {/* Brand */}
        <div className="flex items-center gap-1.5 shrink-0 whitespace-nowrap">
          <Radio className="w-[15px] h-[15px] shrink-0" style={{ color: 'var(--ac2)' }} />
          <b className="text-[12.5px] font-semibold tracking-tight" style={{ color: 'var(--t0)' }}>
            RF Filter Designer
          </b>
          <small
            className="hidden sm:inline max-w-[92px] truncate rf-mono text-[10px] px-1 rounded"
            style={{ color: 'var(--t3)', border: '1px solid var(--ln2)' }}
            title={`N${spec.order}_${spec.topology}`}
          >
            N{spec.order}_{spec.topology}
          </small>
        </div>

        <div className="rf-vsep" />

        {/* Data Lineage Pipeline: ① 综合与拓扑 · ② 物理与3D结构 · ③ HFSS全波与交付 · ④ 实测诊断与CAT · ⑤ 工程可靠性 */}
        <nav aria-label="工作流阶段" className="rf-wsnav">
          {LINEAGE_STAGES.map((st) => {
            const isActive = activeStage === st.id && !coTuneSplitOpen
            const staleReason = staleStages[st.id]
            return (
              <button
                key={st.id}
                type="button"
                onClick={() => {
                  if (coTuneSplitOpen) setCoTuneSplitOpen(false)
                  setActiveStage(st.id)
                }}
                title={
                  staleReason
                    ? `${st.label} (${st.shortcut}) · ⟳ 待同步：${staleReason}`
                    : `${st.label} (${st.shortcut})`
                }
                className={`rf-lnb ${isActive ? 'on' : ''}`}
              >
                <span className="no">{st.no}</span>
                <span className="hidden min-[1760px]:inline">{st.label}</span>
                <span className="min-[1760px]:hidden">{st.shortLabel}</span>
                {renderLineageStatus(st.id)}
              </button>
            )
          })}
        </nav>

        {/* Inline Live KPI Strip (isolated subscription so WS frames never re-render App shell) */}
        <TopKpiStrip
          mixedQu={livePhysTelemetry.mixedQu}
          housingShort={livePhysTelemetry.housingShort}
          postShort={livePhysTelemetry.postShort}
        />

        <div className="flex-1 min-w-0" />

        {/* Right Global Action Cluster */}
        <div className="flex items-center gap-1.5 shrink-0">
          {/* V7 Command Palette Search Pill */}
          <button
            type="button"
            onClick={() => setCommandPaletteOpen(true)}
            className="rf-kpill hidden md:inline-flex"
            title="打开全局命令面板 (Ctrl+K)"
          >
            <Search className="w-3 h-3 shrink-0" />
            <span className="text-[11px] hidden min-[1600px]:inline">命令跳转</span>
            <kbd>Ctrl K</kbd>
          </button>

          {/* Revision Timeline & Multi-Revision Comparison Modal */}
          <button
            type="button"
            onClick={() => setRevisionModalOpen(true)}
            className="rf-btn ghost px-1.5 2xl:px-[9px]"
            aria-label="版本对比"
            title="不可变工程版本快照 · 多方案横向对比 (2–4) 与安全回滚"
          >
            <History className="w-3.5 h-3.5" />
            <span className="hidden 2xl:inline">版本对比</span>
          </button>

          {/* Unified Export & Sign-Off Pack */}
          <button
            type="button"
            onClick={() => setExportCenterOpen(true)}
            className="rf-btn acc"
            title="统一工程签核与制造交付包 (Ctrl+E)"
          >
            <PackageCheck className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">交付签核包</span>
            {staleCount > 0 && (
              <span
                className="rf-mono text-[10px] font-semibold px-1 rounded"
                style={{ background: 'var(--wa-s)', color: 'var(--wa)' }}
              >
                {staleCount}
              </span>
            )}
          </button>

          {/* Surface Material Toggle: Layered Liquid Glass vs Classic V7 */}
          <button
            type="button"
            onClick={toggleUiSurface}
            className={`rf-btn sm ${uiSurface === 'liquid-glass' ? 'acc' : 'ghost'}`}
            aria-label={
              uiSurface === 'liquid-glass'
                ? '当前液态玻璃风格，点击切换经典极简'
                : '当前经典极简风格，点击切换液态玻璃'
            }
            title={
              uiSurface === 'liquid-glass'
                ? '当前：液态玻璃风格 (Liquid Glass) — 点击切回经典极简'
                : '当前：经典极简风格 (Classic V7) — 点击切换液态玻璃'
            }
          >
            <Sparkles className="w-3 h-3 shrink-0" />
            <span className="hidden 2xl:inline">
              {uiSurface === 'liquid-glass' ? '液态玻璃' : '经典极简'}
            </span>
          </button>

          {/* Dark / Light Theme Toggle */}
          <button
            type="button"
            onClick={toggleTheme}
            className="rf-btn icon ghost"
            title={theme === 'dark' ? '切换为洁净浅色主题 (Cleanroom Light)' : '切换为曜石深色主题 (Obsidian Dark)'}
          >
            {theme === 'dark' ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          </button>

          <div className="rf-vsep" />

          {/* Undo / Redo */}
          <div className="flex items-center gap-0.5">
            <button
              type="button"
              disabled={!canUndo}
              onClick={undo}
              className="rf-btn icon ghost"
              title="撤销 (Ctrl+Z)"
            >
              <Undo2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={!canRedo}
              onClick={redo}
              className="rf-btn icon ghost"
              title="重做 (Ctrl+Shift+Z)"
            >
              <Redo2 className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Managed Project Workspace Dropdown (Per-Project Structure/Data Separation + .rfproj.json) */}
          <div ref={fileMenuRef} className="relative">
            <button
              type="button"
              onClick={() => {
                const next = !fileMenuOpen
                setFileMenuOpen(next)
                if (next) {
                  void fetchManagedProjects()
                  void refreshWorkspaceDir()
                }
              }}
              className="rf-btn ghost px-1.5"
              title="工程文件管理（结构/数据分离工作区 & .rfproj.json）"
            >
              <FileCode2 className="w-3.5 h-3.5" />
              {currentProjectId && (
                <span
                  className="hidden 2xl:inline max-w-[88px] min-[1680px]:max-w-[116px] truncate text-[10.5px]"
                  style={{ color: 'var(--ac-tx)' }}
                >
                  {currentProjectId}
                </span>
              )}
              <ChevronDown className="w-3 h-3" />
            </button>

            {fileMenuOpen && (
              <div
                className="rf-glass-pop absolute right-0 mt-1.5 w-80 rounded-lg shadow-2xl py-1.5 z-50 text-xs"
                style={{ background: 'var(--s3)', border: '1px solid var(--ln3)' }}
              >
                <div className="px-3 py-1 flex items-center justify-between border-b" style={{ borderColor: 'var(--ln)' }}>
                  <span className="font-semibold text-[11px]" style={{ color: 'var(--t1)' }}>
                    工程工作区（结构 / 数据独立管理）
                  </span>
                  <span className="rf-mono text-[10px]" style={{ color: 'var(--t3)' }}>
                    {managedProjects.length} 个工程
                  </span>
                </div>
                <div
                  className="px-3 py-1.5 border-b space-y-1"
                  style={{ borderColor: 'var(--ln)', background: 'var(--s2)' }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] shrink-0" style={{ color: 'var(--t3)' }}>
                      默认保存位置
                    </span>
                    <div className="inline-flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() => void handleOpenWorkspaceDir()}
                        disabled={!workspaceProjectsDir}
                        className="rf-btn sm ghost"
                        title={isTauriRuntime() ? '在资源管理器中打开工程文件夹' : '复制当前工程文件夹路径'}
                      >
                        <FolderOpen className="w-3 h-3" /> {isTauriRuntime() ? '打开' : '复制'}
                      </button>
                      <button
                        type="button"
                        disabled={workspaceDirBusy}
                        onClick={() => void handleChangeWorkspaceDir()}
                        className="rf-btn sm acc"
                        title="更换工程默认保存文件夹（切换后立即生效，永久记住）"
                      >
                        <FolderCog className="w-3 h-3" /> {workspaceDirBusy ? '切换中…' : '更改目录'}
                      </button>
                    </div>
                  </div>
                  <div
                    className="rf-mono text-[9.5px] truncate rounded px-1.5 py-0.5"
                    style={{ background: 'var(--s0)', color: 'var(--t2)', border: '1px solid var(--ln)' }}
                    title={workspaceProjectsDir || '正在读取默认工程目录…'}
                  >
                    {workspaceProjectsDir || '正在读取默认工程目录…'}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false)
                    void saveManagedProject()
                  }}
                  className="w-full px-3 py-1.5 text-left rf-hover-row flex items-center gap-2 cursor-pointer"
                  style={{ color: 'var(--t1)' }}
                >
                  <Save className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ok)' }} />
                  <span className="truncate">
                    {currentProjectId ? `保存到工作区 (${currentProjectId})` : '保存到工作区 (structure/ + data/)'}
                  </span>
                </button>
                {managedProjects.length > 0 && (
                  <div className="max-h-52 overflow-y-auto border-y my-1 py-1" style={{ borderColor: 'var(--ln)' }}>
                    {managedProjects.map((proj) => {
                      const active = proj.project_id === currentProjectId
                      return (
                        <div
                          key={proj.project_id}
                          className="px-2.5 py-1.5 rf-hover-row flex items-start justify-between gap-2"
                          style={active ? { background: 'var(--ac-s)' } : undefined}
                        >
                          <button
                            type="button"
                            onClick={() => {
                              setFileMenuOpen(false)
                              void openManagedProject(proj.project_id)
                            }}
                            className="flex-1 min-w-0 text-left cursor-pointer"
                          >
                            <div className="font-medium truncate text-[11px]" style={{ color: active ? 'var(--ac-tx)' : 'var(--t0)' }}>
                              {proj.name}
                            </div>
                            <div className="rf-mono text-[9.5px] flex flex-wrap gap-x-2 gap-y-0.5 mt-0.5" style={{ color: 'var(--t3)' }}>
                              <span>结构 {proj.structure_files.length}</span>
                              <span>数据 {proj.data_files.length}</span>
                              {proj.summary.has_asm && proj.summary.asm_rl_db != null && (
                                <span style={{ color: 'var(--ok)' }}>ASM {Number(proj.summary.asm_rl_db).toFixed(1)}dB</span>
                              )}
                              {proj.summary.has_cat && (
                                <span style={{ color: 'var(--ac)' }}>CAT{proj.summary.cat_converged ? '✓' : ''}</span>
                              )}
                              {proj.summary.has_cme && <span style={{ color: 'var(--wa)' }}>CME✓</span>}
                            </div>
                          </button>
                          {confirmDeleteId === proj.project_id ? (
                            <div className="inline-flex items-center gap-1 shrink-0">
                              <button
                                type="button"
                                onClick={() => {
                                  setConfirmDeleteId(null)
                                  void deleteManagedProject(proj.project_id)
                                }}
                                className="rf-btn sm danger"
                                title={`确认永久删除工作区工程 ${proj.project_id}`}
                              >
                                确认删除?
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="rf-btn sm ghost"
                              >
                                取消
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(proj.project_id)}
                              className="rf-btn sm icon ghost shrink-0"
                              title={`删除工作区工程 ${proj.project_id}`}
                              aria-label={`删除工作区工程 ${proj.project_id}`}
                            >
                              <X className="w-3 h-3" />
                            </button>
                          )}
                        </div>
                      )
                    })}
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false)
                    exportProjectJson()
                  }}
                  className="w-full px-3 py-1.5 text-left rf-hover-row flex items-center gap-2 cursor-pointer"
                  style={{ color: 'var(--t1)' }}
                >
                  <Save className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ac)' }} />
                  <span>导出单文件工程 (.rfproj.json v5)</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false)
                    fileInputRef.current?.click()
                  }}
                  className="w-full px-3 py-1.5 text-left rf-hover-row flex items-center gap-2 cursor-pointer"
                  style={{ color: 'var(--t1)' }}
                >
                  <FolderOpen className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--t2)' }} />
                  <span>导入本地工程文件...</span>
                </button>
              </div>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept=".json,.rfproj.json"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (!file) return
                void file.text().then((txt) => importProjectJson(txt))
                e.target.value = ''
              }}
            />
          </div>

          <button
            type="button"
            onClick={() => setUpdateModalOpen(true)}
            className="rf-btn icon ghost relative"
            aria-label="检查软件更新"
            title={
              updateCheckInfo?.has_update && updateCheckInfo.latest_release
                ? `发现新版本 ${updateCheckInfo.latest_release.tag_name} — 点击查看更新日志与安装包`
                : '检查 GitHub Releases 远程软件更新'
            }
          >
            <CloudDownload className="w-3.5 h-3.5" />
            {updateCheckInfo?.has_update && (
              <span
                className="absolute top-1 right-1 w-1.5 h-1.5 rounded-full"
                style={{ background: 'var(--ok)' }}
                aria-hidden="true"
              />
            )}
          </button>

          <NotificationBell />

          {zenFocusMode && (
            <button
              type="button"
              onClick={toggleZenFocusMode}
              className="rf-btn sm acc"
              title="退出专注模式 (F / Esc)"
            >
              <Minimize2 className="w-3 h-3" /> 退出专注
            </button>
          )}
        </div>
      </header>

      {/* ==================================================================
          L1 Chrome Row 2: 30px Stage-Aware Context Bar (Hidden in Zen Mode)
          Replaces bulky per-panel sub-tab bars & EM stepper headers!
         ================================================================== */}
      {!zenFocusMode && (
        <div className="rf-ctx">
          {coTuneSplitOpen ? (
            <>
              <div className="flex items-stretch gap-0.5">
                <span className="rf-tab on">
                  <Columns2 className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
                  EM↔CME 联调分屏
                </span>
              </div>
              <div className="rf-vsep" />
              {loopChainEl}
              <div className="ml-auto flex items-center gap-1.5 shrink-0">
                {hfssPillEl}
                <button
                  type="button"
                  onClick={() => setCoTuneSplitOpen(false)}
                  className="rf-btn sm ghost"
                >
                  <X className="w-3 h-3" /> 退出联调 <kbd>Shift L</kbd>
                </button>
              </div>
            </>
          ) : activeStage === 'synth' ? (
            <>
              <div className="flex items-center gap-2">
                <div className="rf-seg">
                  <button
                    type="button"
                    onClick={() => {
                      if (activeTab === 'diplexer') setActiveTab('sparam')
                    }}
                    className={activeTab !== 'diplexer' ? 'on' : ''}
                  >
                    单通带滤波器
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab('diplexer')}
                    className={activeTab === 'diplexer' ? 'on' : ''}
                    title="三端口星形结双工器综合（与单通道滤波器同属综合与拓扑阶段）"
                  >
                    星形结双工器 (3-Port)
                  </button>
                </div>
                {activeTab !== 'diplexer' && (
                  <>
                    <div className="rf-vsep" />
                    <div className="flex items-stretch gap-0.5 self-stretch">
                      {(
                        [
                          ['sparam', 'S 参数与掩模'],
                          ['gd_phase', '群时延 & 相位'],
                          ['pole_zero', '复频域极零点'],
                        ] as [ActivePlotTab, string][]
                      ).map(([tabId, label]) => (
                        <button
                          key={tabId}
                          type="button"
                          onClick={() => setActiveTab(tabId)}
                          className={`rf-tab ${activeTab === tabId ? 'on' : ''}`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </>
                )}
              </div>
              <div className="ml-auto flex items-center gap-1.5 shrink-0">
                {activeTab !== 'diplexer' && (
                  <>
                    <button
                      type="button"
                      disabled={!hasResponse || isSynthesizing || Boolean(staleStages.synth)}
                      onClick={() => addSnapshot()}
                      className="rf-btn sm ghost"
                      title={
                        staleStages.synth
                          ? `当前综合结果已过期（${staleStages.synth}），请先重新综合再保存曲线快照`
                          : isSynthesizing
                            ? '正在综合中，请等待综合完成后再保存曲线快照'
                            : '冻结当前曲线快照用于叠加对比'
                      }
                    >
                      <Camera className="w-3 h-3" />
                      <span>快照{snapshotsCount > 0 ? ` (${snapshotsCount})` : ''}</span>
                    </button>
                    <button
                      type="button"
                      disabled={isSynthesizing}
                      onClick={() => void synthesize()}
                      className="rf-btn sm pri"
                      title="根据当前指标重新综合耦合矩阵 (Ctrl+Enter)"
                    >
                      <Play className="w-3 h-3 fill-current" />
                      <span>{isSynthesizing ? '综合中...' : '重新综合'}</span>
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={toggleZenFocusMode}
                  className="rf-btn sm ghost"
                  title="专注模式 (F)"
                >
                  <Maximize2 className="w-3 h-3" /> 专注 <kbd>F</kbd>
                </button>
              </div>
            </>
          ) : activeStage === 'em' ? (
            (() => {
              const isCavityFamily =
                cavityConfig.filterKind === 'coaxial_cavity' ||
                cavityConfig.filterKind === 'waveguide_iris'
              return (
                <>
                  <div className="flex items-center gap-2 overflow-x-auto">
                    <span
                      className="text-[10.5px] whitespace-nowrap"
                      style={{ color: 'var(--t4)' }}
                    >
                      3D 建模
                    </span>
                    <div className="rf-seg">
                      <button
                        type="button"
                        onClick={() => {
                          if (!isCavityFamily) {
                            setCavityConfig({ filterKind: 'coaxial_cavity' })
                            setActiveTab('em_3d')
                          } else if (cavityConfig.filterKind === 'waveguide_iris') {
                            setDimensionFormat('waveguide')
                          } else {
                            setActiveTab('em_3d')
                          }
                        }}
                        className={isCavityFamily ? 'on' : ''}
                        title="3D 金属立体腔体与特种结构（同轴腔体 / 波导 / 介质 DR / 带阻）"
                      >
                        <Box className="w-3 h-3 inline-block mr-1 -mt-0.5" />
                        3D 腔体
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          if (isCavityFamily) {
                            setCavityConfig({
                              filterKind:
                                spec.filter_type === 'lowpass'
                                  ? 'microstrip_radial_stub'
                                  : 'microstrip_hairpin',
                            })
                          }
                          setActiveTab('em_3d')
                        }}
                        className={!isCavityFamily ? 'on' : ''}
                        title="平面 PCB / 微带 / SIW 滤波器建模与 2D 制板出图"
                      >
                        <Layers className="w-3 h-3 inline-block mr-1 -mt-0.5" />
                        平面电路
                      </button>
                    </div>

                    {isCavityFamily ? (
                      <>
                        <div className="rf-vsep" />
                        <div className="flex items-stretch gap-0.5 self-stretch">
                          <button
                            type="button"
                            onClick={() => {
                              setCavityConfig({ filterKind: 'coaxial_cavity' })
                              setActiveTab('em_3d')
                            }}
                            className={`rf-tab ${cavityConfig.filterKind === 'coaxial_cavity' ? 'on' : ''}`}
                          >
                            同轴腔体
                          </button>
                          <button
                            type="button"
                            onClick={() => setDimensionFormat('waveguide')}
                            className={`rf-tab ${cavityConfig.filterKind === 'waveguide_iris' ? 'on' : ''}`}
                            title="矩形/圆波导膜片、TE01δ 介质谐振器 (DR) 与带阻滤波器综合"
                          >
                            波导/介质/带阻
                          </button>
                        </div>
                        {activeTab === 'em_3d' && cavityConfig.filterKind === 'coaxial_cavity' && (
                          <>
                            <div className="rf-vsep" />
                            <span
                              className="text-[10.5px] whitespace-nowrap hidden xl:inline"
                              style={{ color: 'var(--t4)' }}
                            >
                              主视窗
                            </span>
                            <div className="flex items-stretch gap-0.5 self-stretch">
                              {STAGE2_VIEWPORTS.map((vp) => (
                                <button
                                  key={vp.id}
                                  type="button"
                                  onClick={() => setPhysViewportMode(vp.id)}
                                  className={`rf-tab ${physViewportMode === vp.id ? 'on' : ''}`}
                                >
                                  {vp.label}
                                </button>
                              ))}
                            </div>
                          </>
                        )}
                      </>
                    ) : (
                      <>
                        <div className="rf-vsep" />
                        <div className="flex items-stretch gap-0.5 self-stretch">
                          <button
                            type="button"
                            onClick={() => {
                              const isCurBp =
                                cavityConfig.filterKind.startsWith('microstrip_') &&
                                !isPlanarLpfKind(cavityConfig.filterKind)
                              if (!isCurBp) {
                                setCavityConfig({ filterKind: 'microstrip_hairpin' })
                              }
                              setActiveTab('em_3d')
                            }}
                            className={`rf-tab ${
                              cavityConfig.filterKind.startsWith('microstrip_') &&
                              !isPlanarLpfKind(cavityConfig.filterKind)
                                ? 'on'
                                : ''
                            }`}
                            title="微带带通滤波器（发夹 / 平行耦合 / 开环 / 交指 / 支节 LC）"
                          >
                            微带带通
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              if (!isPlanarLpfKind(cavityConfig.filterKind)) {
                                setCavityConfig({ filterKind: 'microstrip_radial_stub' })
                              }
                              setActiveTab('em_3d')
                            }}
                            className={`rf-tab ${isPlanarLpfKind(cavityConfig.filterKind) ? 'on' : ''}`}
                            title="微带低通滤波器（高低阻 / 扇形支节 / 半集总 T 形支节）"
                          >
                            微带低通
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setCavityConfig({ filterKind: 'siw_cavity' })
                              setActiveTab('em_3d')
                            }}
                            className={`rf-tab ${cavityConfig.filterKind === 'siw_cavity' ? 'on' : ''}`}
                            title="基片集成波导 (SIW) 平面 PCB 滤波器建模、3D 装配与 Gerber 制板出图"
                          >
                            基片集成波导 (SIW)
                          </button>
                        </div>
                        <span className="rf-tag cy hidden 2xl:inline-flex">
                          {isPlanarLpfKind(cavityConfig.filterKind)
                            ? '低通物理 ABCD 综合 · 单源 3D / 2D / Gerber'
                            : '与阶段 ① 耦合矩阵实时同步 · 3D / 2D / 本征模合一'}
                        </span>
                      </>
                    )}
                  </div>
                  <div className="ml-auto flex items-center gap-1.5 shrink-0">
                    {activeTab === 'em_3d' ? (
                      <button
                        type="button"
                        onClick={() => setActiveStage('hfss')}
                        className="rf-btn sm acc"
                        title="携带当前物理结构参数直接进入 ③ HFSS 全波 Auto-ASM 与交付中心 (Alt+3)"
                      >
                        <Zap className="w-3 h-3" />
                        <span>送入 ③ HFSS Auto-ASM</span>
                        <ArrowRight className="w-3 h-3" />
                      </button>
                    ) : (
                      <span className="rf-tag cy hidden md:inline-flex">
                        已与阶段 ① 耦合矩阵实时同步
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={toggleZenFocusMode}
                      className="rf-btn sm ghost"
                      title="专注模式 (F)"
                    >
                      <Maximize2 className="w-3 h-3" /> 专注 <kbd>F</kbd>
                    </button>
                  </div>
                </>
              )
            })()
          ) : activeStage === 'hfss' ? (
            <>
              <div className="flex items-center gap-1.5 min-w-0">
                {hfssPillEl}
                <span className="rf-tag em hidden md:inline-flex rf-mono">
                  {(() => {
                    const kLabel = getFilterFamilyLabel(cavityConfig.filterKind, {
                      waveguideMode: cavityConfig.waveguideMode,
                    })
                    const fText =
                      isPlanarLpfKind(cavityConfig.filterKind) || spec.filter_type === 'lowpass'
                        ? `fc=${(spec.filter_type === 'lowpass' ? spec.bandwidth_mhz : spec.center_freq_mhz).toFixed(0)}MHz`
                        : `${spec.center_freq_mhz.toFixed(0)}±${(spec.bandwidth_mhz / 2).toFixed(0)}MHz`
                    return `${kLabel} · N=${spec.order} · ${fText}`
                  })()}
                </span>
                {cavityConfig.filterKind === 'coaxial_cavity' ? (
                  <span className="rf-tag cy hidden xl:inline-flex">
                    WavePort Deembed ={' '}
                    {cavityConfig.waveportDeembed
                      ? `${(cavityConfig.portWallThicknessMm ?? cavityConfig.wallThicknessMm).toFixed(1)}mm`
                      : 'OFF'}
                  </span>
                ) : cavityConfig.filterKind !== 'waveguide_iris' ? (
                  <span className="rf-tag cy hidden xl:inline-flex">
                    板材 εr={cavityConfig.substrateEr.toFixed(2)} · h={cavityConfig.substrateHeightMm}mm
                  </span>
                ) : null}
                <div className="rf-vsep" />
                <Suspense fallback={null}>
                  <HfssStoragePopover />
                </Suspense>
              </div>
              <div className="ml-auto flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() => setActiveStage('em')}
                  className="rf-btn sm ghost"
                  title="返回 ② 物理与 3D 结构修改腔体/抽头/螺钉 (Alt+2)"
                >
                  ← 返回 ② 结构
                </button>
                <button
                  type="button"
                  onClick={() => setActiveStage('debug')}
                  className="rf-btn sm pri"
                  title="进入 ④ 实测诊断与 CAT 调谐台 (Alt+4)"
                >
                  ④ 送入实测/CAT 对比 <ArrowRight className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  onClick={toggleZenFocusMode}
                  className="rf-btn sm ghost"
                  title="专注模式 (F)"
                >
                  <Maximize2 className="w-3 h-3" /> 专注 <kbd>F</kbd>
                </button>
              </div>
            </>
          ) : activeStage === 'debug' ? (
            <>
              <div className="flex items-center gap-2">
                <span
                  className="text-[10.5px] whitespace-nowrap"
                  style={{ color: 'var(--t4)' }}
                >
                  诊断模式
                </span>
                <div className="rf-seg">
                  {STAGE4_MODES.map((m) => {
                    const isOn = activeTab === m.id
                    return (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => {
                          if (m.id === 'cat') {
                            setBenchSource('vna_cat')
                            setActiveTab('cat')
                          } else {
                            if (benchSource === 'vna_cat') setBenchSource('hfss_com')
                            setActiveTab('cme')
                          }
                        }}
                        className={isOn ? 'on' : ''}
                      >
                        {m.label}
                      </button>
                    )
                  })}
                </div>
              </div>
              <div className="rf-vsep" />
              {loopChainEl}
              <div className="ml-auto flex items-center gap-1.5 shrink-0">
                {hfssPillEl}
                <button
                  type="button"
                  onClick={() => setCoTuneSplitOpen(true)}
                  className="rf-btn sm ghost"
                  title="开启 EM↔CME 联调分屏 (Shift+L)"
                >
                  <Columns2 className="w-3 h-3" /> 联调分屏
                </button>
                <button
                  type="button"
                  onClick={toggleZenFocusMode}
                  className="rf-btn sm ghost"
                  title="专注模式 (F)"
                >
                  <Maximize2 className="w-3 h-3" /> 专注 <kbd>F</kbd>
                </button>
              </div>
            </>
          ) : (
            <>
              <div className="flex items-stretch gap-0.5">
                <span
                  className="self-center text-[10.5px] pr-1.5 whitespace-nowrap"
                  style={{ color: 'var(--t4)' }}
                >
                  可靠性校验
                </span>
                {(
                  [
                    ['tdr', '⏱ 时域 TDR'],
                    ['mc', '🎯 蒙特卡洛良率'],
                    ['sensitivity', '📊 灵敏度与扫描'],
                    ['spurious', '📡 宽带寄生/高次模'],
                    ['power', '⚡ 功率/微放电'],
                    ['thermal', '🌡 温漂 CTE'],
                  ] as [ReliabilitySubMode, string][]
                ).map(([sub, label]) => {
                  const isOn = activeTab === 'reliability' && reliabilitySubMode === sub
                  return (
                    <button
                      key={sub}
                      type="button"
                      onClick={() => {
                        setActiveTab('reliability')
                        setReliabilitySubMode(sub)
                      }}
                      className={`rf-tab ${isOn ? 'on' : ''}`}
                    >
                      {label}
                    </button>
                  )
                })}
              </div>
              <div className="ml-auto flex items-center gap-2 shrink-0">
                {cavityConfig.filterKind === 'coaxial_cavity' ? (
                  <span className="rf-tag cy hidden md:inline-flex">
                    <Link2 className="w-2.5 h-2.5" />
                    已联动阶段② 最小顶隙 {livePhysTelemetry.minGapMm.toFixed(2)}mm ·{' '}
                    {livePhysTelemetry.housingShort}+{livePhysTelemetry.postShort} 复合CTE{' '}
                    {livePhysTelemetry.compositeCte.toFixed(1)} ppm/°C
                  </span>
                ) : (
                  <span className="rf-tag cy hidden md:inline-flex">
                    <Link2 className="w-2.5 h-2.5" />
                    {cavityConfig.filterKind === 'waveguide_iris'
                      ? `已联动阶段② 波导/介质/带阻 (${cavityConfig.material})`
                      : `已联动阶段② PCB/SIW · εr=${cavityConfig.substrateEr.toFixed(2)} · h=${cavityConfig.substrateHeightMm}mm`}
                  </span>
                )}
                <button
                  type="button"
                  onClick={toggleZenFocusMode}
                  className="rf-btn sm ghost"
                  title="专注模式 (F)"
                >
                  <Maximize2 className="w-3 h-3" /> 专注 <kbd>F</kbd>
                </button>
              </div>
            </>
          )}
        </div>
      )}

      {/* Stage-Aware Stale Sync Bar: zero vertical cost when clean; surfaces exact stale reason + action */}
      {!zenFocusMode &&
        !coTuneSplitOpen &&
        staleStages[activeStage] &&
        !dismissedStaleStages[activeStage] &&
        !(
          activeStage === 'synth' &&
          spec.topology !== 'custom' &&
          validateSynthSpecPreflight(spec) === null
        ) && (
        <div
          role="status"
          className="shrink-0 px-2.5 py-1 text-[11px] flex flex-wrap items-center gap-2 border-b"
          style={{
            background: 'var(--wa-s)',
            borderColor: 'var(--wa-l)',
            color: 'var(--wa-tx)',
          }}
        >
          <span className="inline-flex items-center gap-1.5 font-semibold shrink-0">
            <RefreshCw className="w-3 h-3 shrink-0" style={{ color: 'var(--wa)' }} />
            <span>
              {LINEAGE_STAGES.find((s) => s.id === activeStage)?.no}{' '}
              {LINEAGE_STAGES.find((s) => s.id === activeStage)?.shortLabel} 待同步
            </span>
          </span>
          <span className="min-w-0 truncate" style={{ color: 'var(--t1)' }}>
            变更来源：{staleStages[activeStage]}
            {activeStage === 'synth' ? '（当前画布仍为旧矩阵，点击右侧重新综合以应用新指标）' : ''}
            {activeStage === 'analysis' ? '（请点击左侧分析按钮重新计算以刷新曲线）' : ''}
            {activeStage === 'hfss' ? '（请重新求解或同步变量后再导出签核）' : ''}
          </span>
          <div className="ml-auto flex items-center gap-1.5 shrink-0">
            {activeStage === 'synth' ? (
              <button
                type="button"
                disabled={isSynthesizing}
                onClick={() => void synthesize()}
                className="rf-btn sm pri"
              >
                <Play className="w-3 h-3 fill-current" />
                <span>{isSynthesizing ? '综合中...' : '立即重新综合'}</span>
              </button>
            ) : staleStages.synth ? (
              <button
                type="button"
                disabled={isSynthesizing}
                onClick={() => {
                  setActiveStage('synth')
                  void synthesize()
                }}
                className="rf-btn sm pri"
              >
                <Play className="w-3 h-3 fill-current" />
                <span>先重新综合 ①</span>
              </button>
            ) : activeStage === 'hfss' ? (
              <button
                type="button"
                onClick={() => setActiveStage('em')}
                className="rf-btn sm ghost"
              >
                ← 返回 ② 核对结构
              </button>
            ) : activeStage === 'debug' ? (
              <button
                type="button"
                onClick={() => setActiveStage('hfss')}
                className="rf-btn sm ghost"
              >
                ← 返回 ③ 刷新全波
              </button>
            ) : activeStage === 'analysis' ? (
              <button
                type="button"
                onClick={() => setActiveStage('em')}
                className="rf-btn sm ghost"
              >
                ← 返回 ② 核对结构
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setActiveStage('synth')}
                className="rf-btn sm ghost"
              >
                ← 返回 ① 核对指标
              </button>
            )}
            <button
              type="button"
              onClick={() => dismissStageStale(activeStage)}
              className="rf-btn sm ghost"
              title="隐藏此阶段的待同步提示条（不会清除数据失效状态或放行旧数据导出）"
            >
              <X className="w-3 h-3" /> 忽略
            </button>
          </div>
        </div>
      )}

      {/* ==================================================================
          L0 Workbench Body: SpecPanel/Rail · Center Stage · Stage 1 Right Inspector
         ================================================================== */}
      <div
        ref={workbenchBodyRef}
        className="flex-1 min-h-0 flex flex-col lg:flex-row lg:overflow-hidden relative"
      >
        {!zenFocusMode && activeTab !== 'diplexer' && (
          <ErrorBoundary sectionName="左侧指标与控制栏" resetKey={activeStage}>
            <SpecPanel containerRef={workbenchBodyRef} rightPaneWidth={showSynthWorkspace ? (stage1RightCollapsed ? 36 : matrixPaneWidth) : 0} />
          </ErrorBoundary>
        )}

        <main className="flex-1 min-w-0 min-h-[540px] lg:min-h-0 flex flex-col lg:overflow-hidden">
          <ErrorBoundary sectionName="主响应与工作台画布" resetKey={`${activeStage}:${activeTab}`}>
            <ResponsePlots />
          </ErrorBoundary>
        </main>

        {showSynthWorkspace && !zenFocusMode && (
          stage1RightCollapsed ? (
            <button
              type="button"
              onClick={() => setStage1RightCollapsed(false)}
              className="hidden lg:flex rf-collapsed-rail"
              title="点击展开右侧拓扑与耦合矩阵栏"
            >
              <PanelRightOpen className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
              <span className="vlabel">拓扑 &amp; 矩阵</span>
            </button>
          ) : (
            <>
              <SplitResizer
                direction="horizontal"
                invert
                onResize={adjustMatrixPaneWidth}
                onReset={resetMatrixPaneWidth}
                valueNow={matrixPaneWidth}
                valueMin={280}
                valueMax={560}
                className="hidden lg:flex"
                title="拖拽调整右侧拓扑与耦合矩阵宽度（双击或 Enter 重置为 380px）"
              />
              <div
                className="w-full lg:w-[var(--matrix-w)] shrink-0 flex p-1.5 pl-0 min-h-0"
                style={{ ['--matrix-w' as string]: `${matrixPaneWidth}px` }}
              >
                <ErrorBoundary sectionName="右侧拓扑与耦合矩阵栏" resetKey={activeStage}>
                  <Stage1RightInspector onCollapseRight={() => setStage1RightCollapsed(true)} />
                </ErrorBoundary>
              </div>
            </>
          )
        )}
      </div>

      {/* L1 Chrome Row 3: 20px Telemetry Status Bar (isolated high-frequency subscription) */}
      <StatusBar />

      <Suspense fallback={null}>
        <CommandPalette />
        <ExportCenterModal />
        {revisionModalOpen && (
          <RevisionHistoryModal open={revisionModalOpen} onClose={() => setRevisionModalOpen(false)} />
        )}
        {updateModalOpen && (
          <UpdateCheckerModal
            open={updateModalOpen}
            onClose={() => setUpdateModalOpen(false)}
            initialResult={updateCheckInfo}
            onCheckResult={setUpdateCheckInfo}
          />
        )}
      </Suspense>
      <ToastStack />
    </div>
  )
}
