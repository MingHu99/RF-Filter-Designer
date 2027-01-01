import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { EChartsOption } from 'echarts'
import {
  CheckSquare,
  Download,
  GitCompare,
  History,
  Layers,
  Plus,
  RefreshCw,
  RotateCcw,
  Square,
  Star,
  X,
} from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import { getJsonEnvelope, postJsonEnvelope } from '../../lib/apiClient'
import { downloadTextBlob } from '../../lib/download'
import { useDialogFocusTrap } from '../../lib/useDialogFocusTrap'
import { useFilterStore } from '../../store/useFilterStore'
import { EChartBox } from '../EChartBox'

interface RevisionMeta {
  revision_tag: string
  created_at?: string
  note?: string
  structure_files?: string[]
}

interface RevisionDetail extends RevisionMeta {
  filter_kind: string
  topology?: string
  order?: number | null
  center_freq_mhz?: number | null
  bandwidth_mhz?: number | null
  converged: boolean
  final_rl_db: number | null
  final_il_db: number | null
  gd_ripple_ns?: number | null
  stopband_rej_db?: number | null
  envelope_size_mm?: number[] | null
  volume_cm3?: number | null
  min_feature_mm?: number | null
  yield_pct?: number | null
  em_iterations?: number | null
  freq_mhz: number[]
  s11_db: number[]
  s21_db: number[]
  geometry_vars_mm: Record<string, number>
}

interface RevisionDiffData {
  project_id: string
  rev_a: RevisionDetail
  rev_b: RevisionDetail
  delta_rl_db: number | null
  delta_il_db: number | null
  changed_count: number
  param_diffs: Array<{
    param: string
    rev_a: number | null
    rev_b: number | null
    delta: number | null
    changed: boolean
  }>
}

interface MultiRevisionCompareData {
  project_id: string
  revisions: RevisionDetail[]
  best_by_metric: Record<string, string | null>
  changed_count: number
  param_matrix: Array<{
    param: string
    values: Record<string, number | null>
    spread: number | null
    changed: boolean
  }>
}

type CompareViewMode = 'multi' | 'ab'
type CurveFilterMode = 'both' | 's21' | 's11'

const COMPARE_PALETTE = ['#38bdf8', '#fbbf24', '#34d399', '#f472b6'] as const

const FILTER_KIND_SHORT: Record<string, string> = {
  coaxial_cavity: '同轴腔体',
  siw_cavity: 'SIW 腔体',
  waveguide_iris: '波导膜片',
  dielectric_resonator: '介质谐振器',
  bandstop_notch: '带阻陷波',
  microstrip_hairpin: '发夹微带',
  microstrip_coupled_line: '平行耦合线',
  microstrip_interdigital: '交指微带',
  microstrip_combline: '梳状微带',
  microstrip_open_loop: '开环微带',
  microstrip_stepped_impedance: '阶梯阻抗 LPF',
  microstrip_radial_stub: '扇形枝节 LPF',
}

interface RevisionHistoryModalProps {
  open: boolean
  onClose: () => void
}

function zipFinite(f: number[], y: number[]): [number, number][] {
  const n = Math.min(f.length, y.length)
  const pts: [number, number][] = []
  for (let i = 0; i < n; i += 1) {
    if (Number.isFinite(f[i]) && Number.isFinite(y[i])) {
      pts.push([Number(f[i].toFixed(2)), Number(y[i].toFixed(2))])
    }
  }
  return pts
}

export function RevisionHistoryModal({ open, onClose }: RevisionHistoryModalProps) {
  const {
    currentProjectId,
    managedProjects,
    fetchManagedProjects,
    saveManagedProject,
    importProjectJson,
    notify,
  } = useFilterStore(
    useShallow((s) => ({
      currentProjectId: s.currentProjectId,
      managedProjects: s.managedProjects,
      fetchManagedProjects: s.fetchManagedProjects,
      saveManagedProject: s.saveManagedProject,
      importProjectJson: s.importProjectJson,
      notify: s.notify,
    })),
  )

  const [selectedProjectId, setSelectedProjectId] = useState<string>(currentProjectId || '')
  const [revisionsProjectId, setRevisionsProjectId] = useState<string>('')
  const [revisions, setRevisions] = useState<RevisionMeta[]>([])
  const [viewMode, setViewMode] = useState<CompareViewMode>('multi')
  const [curveFilter, setCurveFilter] = useState<CurveFilterMode>('both')
  const [selectedCompareTags, setSelectedCompareTags] = useState<string[]>([])
  const [multiData, setMultiData] = useState<MultiRevisionCompareData | null>(null)
  const [revA, setRevA] = useState<string>('')
  const [revB, setRevB] = useState<string>('')
  const [diffData, setDiffData] = useState<RevisionDiffData | null>(null)
  const [newTag, setNewTag] = useState('')
  const [newNote, setNewNote] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  const [diffBusy, setDiffBusy] = useState(false)
  const [multiBusy, setMultiBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [confirmRollbackTag, setConfirmRollbackTag] = useState<string | null>(null)
  const [showAllParams, setShowAllParams] = useState(false)
  const dialogRef = useRef<HTMLDivElement | null>(null)
  const listAbortRef = useRef<AbortController | null>(null)
  const diffAbortRef = useRef<AbortController | null>(null)
  const multiAbortRef = useRef<AbortController | null>(null)
  const diffEpochRef = useRef(0)
  const multiEpochRef = useRef(0)
  const viewModeRef = useRef<CompareViewMode>(viewMode)
  viewModeRef.current = viewMode

  useDialogFocusTrap(open, dialogRef, onClose)

  useEffect(() => {
    return () => {
      listAbortRef.current?.abort()
      diffAbortRef.current?.abort()
      multiAbortRef.current?.abort()
      diffEpochRef.current += 1
      multiEpochRef.current += 1
    }
  }, [])

  useEffect(() => {
    if (!open) {
      setConfirmRollbackTag(null)
      return
    }
    void fetchManagedProjects()
    if (currentProjectId) {
      setSelectedProjectId(currentProjectId)
    }
  }, [open, currentProjectId, fetchManagedProjects])

  useEffect(() => {
    const exists =
      selectedProjectId !== '' &&
      managedProjects.some((p) => p.project_id === selectedProjectId)
    if (!exists) {
      if (currentProjectId && managedProjects.some((p) => p.project_id === currentProjectId)) {
        setSelectedProjectId(currentProjectId)
      } else if (managedProjects.length > 0) {
        setSelectedProjectId(managedProjects[0].project_id)
      } else if (selectedProjectId !== '') {
        setSelectedProjectId('')
        setRevisionsProjectId('')
        setRevisions([])
        setRevA('')
        setRevB('')
        setSelectedCompareTags([])
        setDiffData(null)
        setMultiData(null)
      }
    }
  }, [managedProjects, selectedProjectId, currentProjectId])

  const loadRevisions = useCallback(async (pid: string) => {
    listAbortRef.current?.abort()
    diffAbortRef.current?.abort()
    multiAbortRef.current?.abort()
    diffEpochRef.current += 1
    multiEpochRef.current += 1
    setDiffBusy(false)
    setMultiBusy(false)
    setRevA('')
    setRevB('')
    setSelectedCompareTags([])
    setDiffData(null)
    setMultiData(null)
    setConfirmRollbackTag(null)
    setShowAllParams(false)
    if (!pid) {
      setRevisionsProjectId('')
      setRevisions([])
      return
    }
    const controller = new AbortController()
    listAbortRef.current = controller
    setBusy('list')
    setErr(null)
    try {
      const { data } = await getJsonEnvelope<RevisionMeta[]>(
        `/api/v1/projects/${encodeURIComponent(pid)}/revisions`,
        { signal: controller.signal, fallbackError: '读取版本快照失败', timeoutMs: 20_000 },
      )
      if (controller.signal.aborted) return
      const list = data ?? []
      setRevisionsProjectId(pid)
      setRevisions(list)
      if (list.length >= 2) {
        setRevB(list[0].revision_tag)
        setRevA(list[1].revision_tag)
        setSelectedCompareTags(list.slice(0, Math.min(4, list.length)).map((r) => r.revision_tag))
      } else if (list.length === 1) {
        setRevA(list[0].revision_tag)
        setRevB(list[0].revision_tag)
        setSelectedCompareTags([list[0].revision_tag])
      } else {
        setRevA('')
        setRevB('')
        setSelectedCompareTags([])
        setDiffData(null)
        setMultiData(null)
      }
    } catch (e) {
      if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (listAbortRef.current === controller) setBusy(null)
    }
  }, [])

  useEffect(() => {
    if (!open) {
      listAbortRef.current?.abort()
      diffAbortRef.current?.abort()
      multiAbortRef.current?.abort()
      diffEpochRef.current += 1
      multiEpochRef.current += 1
      setDiffBusy(false)
      setMultiBusy(false)
      setBusy(null)
      return
    }
    if (selectedProjectId) {
      void loadRevisions(selectedProjectId)
    }
  }, [open, selectedProjectId, loadRevisions])

  const runDiff = useCallback(async (pid: string, a: string, b: string) => {
    if (!pid || !a || !b) return
    diffAbortRef.current?.abort()
    const controller = new AbortController()
    diffAbortRef.current = controller
    const epoch = ++diffEpochRef.current
    setDiffBusy(true)
    setErr(null)
    try {
      const { data } = await getJsonEnvelope<RevisionDiffData>(
        `/api/v1/projects/${encodeURIComponent(pid)}/revisions/diff?rev_a=${encodeURIComponent(a)}&rev_b=${encodeURIComponent(b)}`,
        { signal: controller.signal, fallbackError: '版本对比失败', timeoutMs: 30_000 },
      )
      if (
        !controller.signal.aborted &&
        epoch === diffEpochRef.current &&
        viewModeRef.current === 'ab'
      ) {
        setDiffData(data)
        setShowAllParams(false)
      }
    } catch (e) {
      if (
        controller.signal.aborted ||
        epoch !== diffEpochRef.current ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (diffAbortRef.current === controller) diffAbortRef.current = null
      if (epoch === diffEpochRef.current) setDiffBusy(false)
    }
  }, [])

  const runMultiCompare = useCallback(async (pid: string, tags: string[]) => {
    if (!pid || tags.length < 2) {
      multiAbortRef.current?.abort()
      multiAbortRef.current = null
      multiEpochRef.current += 1
      setMultiBusy(false)
      setMultiData(null)
      return
    }
    multiAbortRef.current?.abort()
    const controller = new AbortController()
    multiAbortRef.current = controller
    const epoch = ++multiEpochRef.current
    setMultiBusy(true)
    setErr(null)
    try {
      const revsParam = tags.map((t) => encodeURIComponent(t)).join(',')
      const { data } = await getJsonEnvelope<MultiRevisionCompareData>(
        `/api/v1/projects/${encodeURIComponent(pid)}/revisions/compare?revs=${revsParam}`,
        { signal: controller.signal, fallbackError: '多方案横向对比失败', timeoutMs: 30_000 },
      )
      if (
        !controller.signal.aborted &&
        epoch === multiEpochRef.current &&
        viewModeRef.current === 'multi'
      ) {
        setMultiData(data)
        setShowAllParams(false)
      }
    } catch (e) {
      if (
        controller.signal.aborted ||
        epoch !== multiEpochRef.current ||
        (e instanceof DOMException && e.name === 'AbortError')
      ) {
        return
      }
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      if (multiAbortRef.current === controller) multiAbortRef.current = null
      if (epoch === multiEpochRef.current) setMultiBusy(false)
    }
  }, [])

  // Switching compare modes aborts the other mode's in-flight request and invalidates its epoch
  // so a late response can never write into the newly selected mode's state.
  useEffect(() => {
    if (viewMode === 'ab') {
      multiAbortRef.current?.abort()
      multiAbortRef.current = null
      multiEpochRef.current += 1
      setMultiBusy(false)
    } else {
      diffAbortRef.current?.abort()
      diffAbortRef.current = null
      diffEpochRef.current += 1
      setDiffBusy(false)
    }
  }, [viewMode])

  useEffect(() => {
    if (!open || !selectedProjectId || revisionsProjectId !== selectedProjectId) return
    if (viewMode === 'ab' && revA && revB) {
      void runDiff(selectedProjectId, revA, revB)
    } else if (viewMode === 'multi' && selectedCompareTags.length >= 2) {
      void runMultiCompare(selectedProjectId, selectedCompareTags)
    } else if (viewMode === 'multi') {
      setMultiData(null)
    }
  }, [
    open,
    viewMode,
    selectedProjectId,
    revisionsProjectId,
    revA,
    revB,
    selectedCompareTags,
    runDiff,
    runMultiCompare,
  ])

  const toggleCompareTag = (tag: string) => {
    setSelectedCompareTags((prev) => {
      if (prev.includes(tag)) {
        return prev.filter((t) => t !== tag)
      }
      if (prev.length >= 4) {
        notify('info', '多方案对比最多同时选择 4 个快照', '请先取消一个已选方案再添加新方案')
        return prev
      }
      return [...prev, tag]
    })
  }

  const canSnapshotSelected = Boolean(
    currentProjectId && selectedProjectId && selectedProjectId === currentProjectId,
  )

  const handleCreateSnapshot = async () => {
    if (!canSnapshotSelected) {
      setErr('当前工作区未保存至所选工程，请先保存工程到工作区后再创建快照')
      return
    }
    setBusy('snap')
    setErr(null)
    try {
      const savedId = await saveManagedProject()
      if (!savedId) throw new Error('同步保存当前工程失败，已中止创建快照以防归档旧数据')
      const pid = savedId
      const tag = newTag.trim() || `rev_${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '_')}`
      const { data } = await postJsonEnvelope<{ revision_tag: string }>(
        `/api/v1/projects/${encodeURIComponent(pid)}/revisions`,
        { revision_tag: tag, note: newNote.trim() },
        { fallbackError: '创建不可变快照失败', timeoutMs: 30_000 },
      )
      setNewTag('')
      setNewNote('')
      notify('success', `已创建不可变版本快照: ${data.revision_tag}`)
      await loadRevisions(pid)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const handleRollback = async (tag: string) => {
    if (!selectedProjectId || !tag) return
    setBusy(`rb:${tag}`)
    setErr(null)
    try {
      const { data } = await postJsonEnvelope<{
        backup_revision?: { revision_tag?: string }
        restored_bundle?: Record<string, unknown>
      }>(
        `/api/v1/projects/${encodeURIComponent(selectedProjectId)}/revisions/${encodeURIComponent(tag)}/rollback`,
        {},
        { fallbackError: '回滚快照失败', timeoutMs: 30_000 },
      )
      const backupTag = data?.backup_revision?.revision_tag
      const isActiveProject = Boolean(currentProjectId && selectedProjectId === currentProjectId)
      if (isActiveProject && data?.restored_bundle) {
        const hydratedOk = await importProjectJson(JSON.stringify(data.restored_bundle))
        const errAfter = useFilterStore.getState().error
        if (!hydratedOk || errAfter) {
          throw new Error(`磁盘已回滚至 ${tag}，但前端水合告警：${errAfter || '工程数据校验未通过'}`)
        }
        notify(
          'success',
          `当前工程已安全回滚至 ${tag}${backupTag ? `（回滚前已自动备份 ${backupTag}）` : ''}`,
        )
      } else {
        notify(
          'info',
          `工作区工程 ${selectedProjectId} 已在磁盘回滚至 ${tag}${backupTag ? `（已自动备份 ${backupTag}）` : ''}，未覆盖当前打开的工作台；可在顶部工程菜单重新打开`,
        )
      }
      await fetchManagedProjects()
      await loadRevisions(selectedProjectId)
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const handleExportMultiCsv = () => {
    if (!multiData || multiData.revisions.length === 0) return
    const tags = multiData.revisions.map((r) => r.revision_tag)
    const lines: string[] = []
    lines.push(['Metric / Param', ...tags, 'Best / Spread'].join(','))
    const kpiRows: Array<[string, (r: RevisionDetail) => string, string]> = [
      ['Filter Kind', (r) => r.filter_kind || '', ''],
      ['Topology', (r) => r.topology || '', ''],
      ['Passband RL (dB)', (r) => (r.final_rl_db !== null ? r.final_rl_db.toFixed(3) : ''), multiData.best_by_metric.final_rl_db || ''],
      ['Passband IL (dB)', (r) => (r.final_il_db !== null ? r.final_il_db.toFixed(3) : ''), multiData.best_by_metric.final_il_db || ''],
      ['GD Ripple (ns)', (r) => (r.gd_ripple_ns != null ? r.gd_ripple_ns.toFixed(3) : ''), multiData.best_by_metric.gd_ripple_ns || ''],
      ['Stopband Rej (dB)', (r) => (r.stopband_rej_db != null ? r.stopband_rej_db.toFixed(2) : ''), multiData.best_by_metric.stopband_rej_db || ''],
      ['Volume (cm3)', (r) => (r.volume_cm3 != null ? r.volume_cm3.toFixed(2) : ''), multiData.best_by_metric.volume_cm3 || ''],
      ['Min Feature (mm)', (r) => (r.min_feature_mm != null ? r.min_feature_mm.toFixed(3) : ''), multiData.best_by_metric.min_feature_mm || ''],
      ['Yield (%)', (r) => (r.yield_pct != null ? r.yield_pct.toFixed(2) : ''), multiData.best_by_metric.yield_pct || ''],
      ['EM Iterations', (r) => (r.em_iterations != null ? String(r.em_iterations) : ''), multiData.best_by_metric.em_iterations || ''],
    ]
    for (const [label, fn, bestTag] of kpiRows) {
      lines.push([label, ...multiData.revisions.map(fn), bestTag].join(','))
    }
    lines.push('')
    for (const row of multiData.param_matrix) {
      lines.push(
        [
          row.param,
          ...tags.map((t) => {
            const v = row.values[t]
            return v !== null && v !== undefined ? v.toFixed(4) : ''
          }),
          row.spread !== null ? row.spread.toFixed(4) : '',
        ].join(','),
      )
    }
    downloadTextBlob(
      `${multiData.project_id}_revision_compare.csv`,
      `${lines.join('\n')}\n`,
      'text/csv;charset=utf-8',
    )
    notify('success', `已导出 ${tags.length} 方案横向对比表 CSV`)
  }

  const diffChartOption = useMemo<EChartsOption>(() => {
    if (!diffData) return {}
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5 },
      },
      legend: {
        type: 'scroll',
        top: 2,
        left: 8,
        right: 8,
        textStyle: { color: '#94a3b8', fontSize: 10 },
        pageTextStyle: { color: '#94a3b8', fontSize: 10 },
      },
      grid: { left: 46, right: 16, top: 34, bottom: 28 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -60,
        max: 2,
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series: [
        {
          name: `${diffData.rev_a.revision_tag} S21`,
          type: 'line',
          showSymbol: false,
          lineStyle: { color: '#60a5fa', width: 1.6, type: 'dashed' },
          data: zipFinite(diffData.rev_a.freq_mhz, diffData.rev_a.s21_db),
        },
        {
          name: `${diffData.rev_b.revision_tag} S21`,
          type: 'line',
          showSymbol: false,
          lineStyle: { color: '#38bdf8', width: 2.2 },
          data: zipFinite(diffData.rev_b.freq_mhz, diffData.rev_b.s21_db),
        },
        {
          name: `${diffData.rev_a.revision_tag} S11`,
          type: 'line',
          showSymbol: false,
          lineStyle: { color: '#fdba74', width: 1.5, type: 'dashed' },
          data: zipFinite(diffData.rev_a.freq_mhz, diffData.rev_a.s11_db),
        },
        {
          name: `${diffData.rev_b.revision_tag} S11`,
          type: 'line',
          showSymbol: false,
          lineStyle: { color: '#f97316', width: 2.0 },
          data: zipFinite(diffData.rev_b.freq_mhz, diffData.rev_b.s11_db),
        },
      ],
    }
  }, [diffData])

  const multiChartOption = useMemo<EChartsOption>(() => {
    if (!multiData) return {}
    const series: NonNullable<EChartsOption['series']> = []
    multiData.revisions.forEach((rev, idx) => {
      const color = COMPARE_PALETTE[idx % COMPARE_PALETTE.length]
      if (curveFilter === 'both' || curveFilter === 's21') {
        series.push({
          name: `${rev.revision_tag} S21`,
          type: 'line',
          showSymbol: false,
          lineStyle: { color, width: 2.1 },
          data: zipFinite(rev.freq_mhz, rev.s21_db),
        })
      }
      if (curveFilter === 'both' || curveFilter === 's11') {
        series.push({
          name: `${rev.revision_tag} S11`,
          type: 'line',
          showSymbol: false,
          lineStyle: { color, width: 1.5, type: curveFilter === 's11' ? 'solid' : 'dashed', opacity: 0.85 },
          data: zipFinite(rev.freq_mhz, rev.s11_db),
        })
      }
    })
    return {
      animation: false,
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0f172a',
        borderColor: '#334155',
        textStyle: { color: '#e2e8f0', fontSize: 10.5 },
      },
      legend: {
        type: 'scroll',
        top: 2,
        left: 8,
        right: 8,
        textStyle: { color: '#94a3b8', fontSize: 10 },
        pageTextStyle: { color: '#94a3b8', fontSize: 10 },
      },
      grid: { left: 46, right: 16, top: 34, bottom: 28 },
      xAxis: {
        type: 'value',
        scale: true,
        name: 'MHz',
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      yAxis: {
        type: 'value',
        name: 'dB',
        min: -65,
        max: 2,
        axisLabel: { color: '#94a3b8', fontSize: 9.5 },
        splitLine: { lineStyle: { color: '#1e293b' } },
      },
      series,
    }
  }, [multiData, curveFilter])

  const sortedParamDiffs = useMemo(() => {
    if (!diffData) return []
    return [...diffData.param_diffs].sort((a, b) => {
      if (a.changed !== b.changed) return a.changed ? -1 : 1
      const da = a.delta !== null ? Math.abs(a.delta) : Infinity
      const db = b.delta !== null ? Math.abs(b.delta) : Infinity
      if (da !== db) return db - da
      return a.param.localeCompare(b.param)
    })
  }, [diffData])

  if (!open) return null

  const visibleParamDiffs = showAllParams ? sortedParamDiffs : sortedParamDiffs.slice(0, 20)
  const visibleMultiParams = multiData
    ? showAllParams
      ? multiData.param_matrix
      : multiData.param_matrix.slice(0, 18)
    : []

  const hasMultiCurves = Boolean(
    multiData && multiData.revisions.some((r) => r.freq_mhz.length > 1),
  )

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
        aria-label="工程版本快照与多方案横向对比"
        className="rf-glass-pop relative z-10 w-full max-w-6xl max-h-[88vh] rounded-xl overflow-hidden flex flex-col text-xs"
        style={{
          background: 'var(--s2)',
          border: '1px solid var(--ln3)',
          boxShadow: 'var(--shadow-lg)',
          color: 'var(--t0)',
        }}
      >
        {/* Header */}
        <div
          className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 shrink-0"
          style={{ background: 'var(--s3)', borderBottom: '1px solid var(--ln)' }}
        >
          <div className="flex items-center gap-2 font-semibold">
            <History className="w-4 h-4" style={{ color: 'var(--ac)' }} />
            <span>版本快照时间线 · 多方案横向对比工作台与安全回滚</span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setViewMode('multi')}
              className={`rf-btn sm ${viewMode === 'multi' ? 'pri' : 'ghost'}`}
            >
              <Layers className="w-3 h-3" /> 多方案横向对比 (2–4)
            </button>
            <button
              type="button"
              onClick={() => setViewMode('ab')}
              className={`rf-btn sm ${viewMode === 'ab' ? 'pri' : 'ghost'}`}
            >
              <GitCompare className="w-3 h-3" /> 双方案 Diff (A/B)
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rf-btn icon sm ghost ml-1"
              aria-label="关闭版本面板"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-3 space-y-3 overflow-y-auto flex-1 min-h-0">
          {/* Top toolbar: Project selector + New immutable snapshot */}
          <div
            className="rounded-lg p-2.5 flex flex-wrap items-center gap-2"
            style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
          >
            <label className="flex items-center gap-1.5">
              <span style={{ color: 'var(--t2)' }}>工程:</span>
              <select
                value={selectedProjectId}
                onChange={(e) => setSelectedProjectId(e.target.value)}
                className="rf-inp sm"
              >
                {managedProjects.length === 0 && <option value="">（尚未保存工作区工程）</option>}
                {managedProjects.map((p) => (
                  <option key={p.project_id} value={p.project_id}>
                    {p.name} ({p.project_id})
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              onClick={() => void loadRevisions(selectedProjectId)}
              disabled={!selectedProjectId || busy !== null || diffBusy || multiBusy}
              className="rf-btn sm ghost"
            >
              <RefreshCw className="w-3 h-3" /> 刷新
            </button>
            <div className="flex-1" />
            <input
              type="text"
              placeholder="快照标签 (如 rev_cq_v2)"
              value={newTag}
              onChange={(e) => setNewTag(e.target.value)}
              className="rf-inp sm w-36"
            />
            <input
              type="text"
              placeholder="备注说明..."
              value={newNote}
              onChange={(e) => setNewNote(e.target.value)}
              className="rf-inp sm w-40"
            />
            <button
              type="button"
              onClick={() => void handleCreateSnapshot()}
              disabled={busy !== null || !canSnapshotSelected}
              className="rf-btn sm pri"
              title={
                canSnapshotSelected
                  ? '同步保存当前工程并创建不可变快照'
                  : '当前工作区未保存至所选工程，请先保存工程到工作区后再创建快照'
              }
            >
              <Plus className="w-3 h-3" /> {busy === 'snap' ? '保存中...' : '保存不可变快照'}
            </button>
          </div>

          {!canSnapshotSelected && (
            <div className="rf-banner warn text-[11px] justify-between">
              <span>当前工作区未保存至所选工程，请先保存工程到工作区后再创建快照</span>
              {currentProjectId && managedProjects.some((p) => p.project_id === currentProjectId) ? (
                <button
                  type="button"
                  disabled={busy !== null}
                  onClick={() => setSelectedProjectId(currentProjectId)}
                  className="rf-btn sm warn shrink-0"
                >
                  切换到当前工程 ({currentProjectId})
                </button>
              ) : (
                <button
                  type="button"
                  disabled={busy !== null}
                  onClick={async () => {
                    setBusy('save')
                    setErr(null)
                    try {
                      const savedId = await saveManagedProject()
                      if (savedId) setSelectedProjectId(savedId)
                    } finally {
                      setBusy(null)
                    }
                  }}
                  className="rf-btn sm warn shrink-0"
                >
                  {busy === 'save' ? '保存中...' : '立即保存到工作区'}
                </button>
              )}
            </div>
          )}

          {err && <div className="rf-banner bad">{err}</div>}

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
            {/* Left timeline list */}
            <div
              className="lg:col-span-4 rounded-lg p-2.5 space-y-2 max-h-[540px] overflow-y-auto"
              style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[11px]" style={{ color: 'var(--t1)' }}>
                  历史快照 ({revisions.length})
                </span>
                <span className="text-[10px]" style={{ color: 'var(--t3)' }}>
                  {viewMode === 'multi'
                    ? `已选 ${selectedCompareTags.length}/4 项横向对比`
                    : '点击设为 A/B 对比或回滚'}
                </span>
              </div>
              {revisions.length === 0 ? (
                <div className="py-8 text-center text-[11px]" style={{ color: 'var(--t3)' }}>
                  当前工程暂无不可变快照，点击右上角「保存不可变快照」即可归档当前结构与仿真结果。
                </div>
              ) : (
                <div className="space-y-1.5">
                  {revisions.map((r) => {
                    const cmpIdx = selectedCompareTags.indexOf(r.revision_tag)
                    const isPicked = cmpIdx >= 0
                    const swatch = isPicked ? COMPARE_PALETTE[cmpIdx % COMPARE_PALETTE.length] : null
                    return (
                      <div
                        key={r.revision_tag}
                        className="rounded p-2 space-y-1"
                        style={{
                          background: 'var(--s2)',
                          border: `1px solid ${isPicked && viewMode === 'multi' && swatch ? swatch : 'var(--ln)'}`,
                        }}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span
                            className="font-mono font-semibold text-[11px] truncate flex items-center gap-1.5"
                            style={{ color: 'var(--t0)' }}
                          >
                            {swatch && viewMode === 'multi' && (
                              <span
                                className="w-2 h-2 rounded-full shrink-0"
                                style={{ backgroundColor: swatch }}
                              />
                            )}
                            {r.revision_tag}
                          </span>
                          <span className="rf-mono text-[9.5px] shrink-0" style={{ color: 'var(--t3)' }}>
                            {r.created_at ? r.created_at.replace('T', ' ').replace('Z', '') : ''}
                          </span>
                        </div>
                        {r.note && (
                          <div className="text-[10.5px] truncate" style={{ color: 'var(--t2)' }}>
                            {r.note}
                          </div>
                        )}
                        <div className="flex flex-wrap items-center gap-1 pt-0.5">
                          {viewMode === 'multi' ? (
                            <button
                              type="button"
                              onClick={() => toggleCompareTag(r.revision_tag)}
                              className={`rf-btn sm ${isPicked ? 'acc' : 'ghost'}`}
                            >
                              {isPicked ? (
                                <CheckSquare className="w-3 h-3" />
                              ) : (
                                <Square className="w-3 h-3" />
                              )}
                              {isPicked ? `方案 #${cmpIdx + 1}` : '加入对比'}
                            </button>
                          ) : (
                            <>
                              <button
                                type="button"
                                onClick={() => setRevA(r.revision_tag)}
                                className={`rf-btn sm ${revA === r.revision_tag ? 'acc' : 'ghost'}`}
                              >
                                设为基准 A
                              </button>
                              <button
                                type="button"
                                onClick={() => setRevB(r.revision_tag)}
                                className={`rf-btn sm ${revB === r.revision_tag ? 'pri' : 'ghost'}`}
                              >
                                设为对比 B
                              </button>
                            </>
                          )}
                          {confirmRollbackTag === r.revision_tag ? (
                            <div className="ml-auto inline-flex items-center gap-1">
                              <button
                                type="button"
                                disabled={busy !== null}
                                onClick={() => {
                                  setConfirmRollbackTag(null)
                                  void handleRollback(r.revision_tag)
                                }}
                                className="rf-btn sm danger"
                                title="确认覆盖当前状态并回滚至此快照（自动备份当前状态）"
                              >
                                <RotateCcw className="w-3 h-3" /> 确认？
                              </button>
                              <button
                                type="button"
                                disabled={busy !== null}
                                onClick={() => setConfirmRollbackTag(null)}
                                className="rf-btn sm ghost"
                              >
                                取消
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              disabled={busy !== null}
                              onClick={() => setConfirmRollbackTag(r.revision_tag)}
                              className="rf-btn sm ghost ml-auto"
                              title="自动备份当前状态为 pre_rollback_* 后恢复此快照"
                            >
                              <RotateCcw className="w-3 h-3" /> 回滚
                            </button>
                          )}
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>

            {/* Right Pane: Multi-Revision Comparison Workbench OR Classic A/B Diff */}
            <div
              className="lg:col-span-8 rounded-lg p-2.5 space-y-2.5"
              style={{ background: 'var(--s1)', border: '1px solid var(--ln)' }}
            >
              {viewMode === 'multi' ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-[11px] flex items-center gap-1.5" style={{ color: 'var(--t1)' }}>
                      <Layers className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
                      多方案 KPI 决策评分卡与频响叠加 ({selectedCompareTags.length}/4)
                    </span>
                    <div className="flex items-center gap-1">
                      {(['both', 's21', 's11'] as const).map((cf) => (
                        <button
                          key={cf}
                          type="button"
                          onClick={() => setCurveFilter(cf)}
                          className={`rf-btn sm rf-mono ${curveFilter === cf ? 'acc' : 'ghost'}`}
                        >
                          {cf === 'both' ? 'S11+S21' : cf.toUpperCase()}
                        </button>
                      ))}
                      {multiData && (
                        <button
                          type="button"
                          onClick={handleExportMultiCsv}
                          className="rf-btn sm ghost ml-1"
                          title="导出多方案 KPI 与几何参数对比 CSV"
                        >
                          <Download className="w-3 h-3" /> 导出 CSV
                        </button>
                      )}
                    </div>
                  </div>

                  {!multiData ? (
                    <div
                      className="h-[220px] rounded flex items-center justify-center text-[11px] px-4 text-center"
                      style={{ background: 'var(--s0)', border: '1px solid var(--ln)', color: 'var(--t3)' }}
                    >
                      {multiBusy
                        ? '多方案横向对比计算中…'
                        : revisions.length < 2
                          ? '至少保存 2 个不可变快照后即可开启多方案横向对比（支持 2–4 个方案同屏比对 RL、IL、群时延、阻带、体积、良率与 EM 迭代）。'
                          : '请在左侧勾选 2 至 4 个历史快照方案进行横向比对。'}
                    </div>
                  ) : (
                    <>
                      {/* 1. Multi-revision KPI scorecard table */}
                      <div className="overflow-x-auto rounded" style={{ border: '1px solid var(--ln)' }}>
                        <table className="rf-tbl compact text-[10.5px] w-full">
                          <thead>
                            <tr>
                              <th className="w-36">工程指标</th>
                              {multiData.revisions.map((rev, idx) => (
                                <th key={rev.revision_tag} className="n">
                                  <span className="inline-flex items-center gap-1.5 rf-mono">
                                    <span
                                      className="w-2 h-2 rounded-full"
                                      style={{ backgroundColor: COMPARE_PALETTE[idx % COMPARE_PALETTE.length] }}
                                    />
                                    {rev.revision_tag}
                                  </span>
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            <tr>
                              <td style={{ color: 'var(--t2)' }}>工艺 / 拓扑</td>
                              {multiData.revisions.map((r) => (
                                <td key={r.revision_tag} className="n rf-mono">
                                  {FILTER_KIND_SHORT[r.filter_kind] || r.filter_kind}
                                  {r.topology ? ` · ${r.topology.toUpperCase()}` : ''}
                                  {r.order ? ` (N=${r.order})` : ''}
                                </td>
                              ))}
                            </tr>
                            {(
                              [
                                {
                                  key: 'final_rl_db',
                                  label: '通带 RL (dB) ↑',
                                  fmt: (r: RevisionDetail) => (r.final_rl_db !== null ? `${r.final_rl_db.toFixed(2)} dB` : '—'),
                                },
                                {
                                  key: 'final_il_db',
                                  label: '通带 IL (dB) ↓',
                                  fmt: (r: RevisionDetail) => (r.final_il_db !== null ? `${r.final_il_db.toFixed(2)} dB` : '—'),
                                },
                                {
                                  key: 'gd_ripple_ns',
                                  label: '群时延波动 (ns) ↓',
                                  fmt: (r: RevisionDetail) => (r.gd_ripple_ns != null ? `${r.gd_ripple_ns.toFixed(2)} ns` : '—'),
                                },
                                {
                                  key: 'stopband_rej_db',
                                  label: '阻带抑制 (dB) ↑',
                                  fmt: (r: RevisionDetail) => (r.stopband_rej_db != null ? `${r.stopband_rej_db.toFixed(1)} dB` : '—'),
                                },
                                {
                                  key: 'volume_cm3',
                                  label: '3D 包络体积 (cm³) ↓',
                                  fmt: (r: RevisionDetail) =>
                                    r.volume_cm3 != null
                                      ? `${r.volume_cm3.toFixed(1)} cm³${
                                          r.envelope_size_mm ? ` (${r.envelope_size_mm.map((v) => Math.round(v)).join('×')})` : ''
                                        }`
                                      : '—',
                                },
                                {
                                  key: 'min_feature_mm',
                                  label: '最小加工特征 (mm) ↑',
                                  fmt: (r: RevisionDetail) => (r.min_feature_mm != null ? `${r.min_feature_mm.toFixed(2)} mm` : '—'),
                                },
                                {
                                  key: 'yield_pct',
                                  label: '公差良率 (%) ↑',
                                  fmt: (r: RevisionDetail) => (r.yield_pct != null ? `${r.yield_pct.toFixed(1)}%` : '—'),
                                },
                                {
                                  key: 'em_iterations',
                                  label: 'EM / ASM 迭代 ↓',
                                  fmt: (r: RevisionDetail) =>
                                    r.em_iterations != null
                                      ? `${r.em_iterations} 次${r.converged ? ' ✓' : ''}`
                                      : r.converged
                                        ? '已收敛 ✓'
                                        : '—',
                                },
                              ] as const
                            ).map((metric) => {
                              const winner = multiData.best_by_metric[metric.key]
                              return (
                                <tr key={metric.key}>
                                  <td style={{ color: 'var(--t2)' }}>{metric.label}</td>
                                  {multiData.revisions.map((r) => {
                                    const isBest = Boolean(winner && winner === r.revision_tag)
                                    return (
                                      <td
                                        key={r.revision_tag}
                                        className="n rf-mono"
                                        style={
                                          isBest
                                            ? {
                                                color: 'var(--ok)',
                                                fontWeight: 700,
                                                background: 'var(--ok-s)',
                                              }
                                            : undefined
                                        }
                                      >
                                        <span className="inline-flex items-center justify-end gap-1">
                                          {isBest && <Star className="w-2.5 h-2.5 fill-current" />}
                                          {metric.fmt(r)}
                                        </span>
                                      </td>
                                    )
                                  })}
                                </tr>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>

                      {/* 2. Multi-curve overlay chart */}
                      {hasMultiCurves && (
                        <div
                          className="h-[195px] w-full rounded p-1"
                          style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
                        >
                          <EChartBox option={multiChartOption} className="w-full h-full" />
                        </div>
                      )}

                      {/* 3. Multi-revision parameter matrix */}
                      {multiData.param_matrix.length > 0 && (
                        <div className="space-y-1">
                          <div className="max-h-[155px] overflow-auto rounded" style={{ border: '1px solid var(--ln)' }}>
                            <table className="rf-tbl compact text-[10.5px] w-full">
                              <thead>
                                <tr>
                                  <th>关键参数</th>
                                  {multiData.revisions.map((r) => (
                                    <th key={r.revision_tag} className="n rf-mono">
                                      {r.revision_tag}
                                    </th>
                                  ))}
                                  <th className="n">极差 Δ</th>
                                </tr>
                              </thead>
                              <tbody>
                                {visibleMultiParams.map((row) => (
                                  <tr
                                    key={row.param}
                                    style={row.changed ? { background: 'var(--ac-s)' } : undefined}
                                  >
                                    <td className="rf-mono">{row.param}</td>
                                    {multiData.revisions.map((r) => {
                                      const val = row.values[r.revision_tag]
                                      return (
                                        <td key={r.revision_tag} className="n rf-mono">
                                          {val !== null && val !== undefined ? val.toFixed(3) : '—'}
                                        </td>
                                      )
                                    })}
                                    <td
                                      className="n rf-mono font-semibold"
                                      style={{ color: row.changed ? 'var(--wa)' : 'var(--t3)' }}
                                    >
                                      {row.spread !== null ? row.spread.toFixed(3) : '缺失'}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                          {multiData.param_matrix.length > 18 && (
                            <div className="flex items-center justify-between text-[10.5px]" style={{ color: 'var(--t3)' }}>
                              <span>
                                已置顶 {multiData.changed_count} 项差异参数（共 {multiData.param_matrix.length} 项）
                              </span>
                              <button
                                type="button"
                                onClick={() => setShowAllParams((v) => !v)}
                                className="rf-btn sm ghost"
                              >
                                {showAllParams ? '收起至前 18 项' : `展开全部 (${multiData.param_matrix.length} 项)`}
                              </button>
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-[11px] flex items-center gap-1.5" style={{ color: 'var(--t1)' }}>
                      <GitCompare className="w-3.5 h-3.5" style={{ color: 'var(--ac)' }} />
                      S11 / S21 叠加与几何参数 Diff (A vs B)
                    </span>
                    {diffData && (
                      <div className="rf-mono text-[10.5px] flex flex-wrap gap-2">
                        <span>
                          变更项: <b>{diffData.changed_count}</b>
                        </span>
                        {diffData.delta_rl_db !== null && (
                          <span style={{ color: diffData.delta_rl_db >= 0 ? 'var(--ok)' : 'var(--wa)' }}>
                            ΔRL: {diffData.delta_rl_db >= 0 ? '+' : ''}
                            {diffData.delta_rl_db} dB
                          </span>
                        )}
                        {diffData.delta_il_db !== null && (
                          <span style={{ color: diffData.delta_il_db <= 0 ? 'var(--ok)' : 'var(--wa)' }}>
                            ΔIL: {diffData.delta_il_db >= 0 ? '+' : ''}
                            {diffData.delta_il_db} dB
                          </span>
                        )}
                      </div>
                    )}
                  </div>

                  {diffData && (diffData.rev_a.freq_mhz.length > 1 || diffData.rev_b.freq_mhz.length > 1) ? (
                    <div
                      className="h-[220px] w-full rounded p-1"
                      style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
                    >
                      <EChartBox option={diffChartOption} className="w-full h-full" />
                    </div>
                  ) : (
                    <div
                      className="h-[160px] rounded flex items-center justify-center text-[11px]"
                      style={{ background: 'var(--s0)', border: '1px solid var(--ln)', color: 'var(--t3)' }}
                    >
                      {diffBusy
                        ? 'A/B 版本对比计算中…'
                        : '选择左侧两个版本快照即可叠加对比 S11/S21 曲线与物理尺寸变更'}
                    </div>
                  )}

                  {diffData && sortedParamDiffs.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="max-h-[195px] overflow-y-auto rounded" style={{ border: '1px solid var(--ln)' }}>
                        <table className="rf-tbl text-[10.5px]">
                          <thead>
                            <tr>
                              <th>参数</th>
                              <th className="n">基准 A ({diffData.rev_a.revision_tag})</th>
                              <th className="n">对比 B ({diffData.rev_b.revision_tag})</th>
                              <th className="n">差值 Δ (mm)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {visibleParamDiffs.map((row) => (
                              <tr key={row.param} style={row.changed ? { background: 'var(--ac-s)' } : undefined}>
                                <td className="rf-mono">{row.param}</td>
                                <td className="n rf-mono">{row.rev_a !== null ? row.rev_a.toFixed(3) : '—'}</td>
                                <td className="n rf-mono">{row.rev_b !== null ? row.rev_b.toFixed(3) : '—'}</td>
                                <td
                                  className="n rf-mono font-semibold"
                                  style={{
                                    color: !row.changed
                                      ? 'var(--t3)'
                                      : (row.delta ?? 0) >= 0
                                        ? 'var(--ok)'
                                        : 'var(--wa)',
                                  }}
                                >
                                  {row.delta !== null
                                    ? `${row.delta >= 0 ? '+' : ''}${row.delta.toFixed(4)}`
                                    : '新增/移除'}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      {sortedParamDiffs.length > 20 && (
                        <div className="flex items-center justify-between text-[10.5px]" style={{ color: 'var(--t3)' }}>
                          <span>
                            已置顶 {diffData.changed_count} 项变更参数（共 {sortedParamDiffs.length} 项）
                          </span>
                          <button
                            type="button"
                            onClick={() => setShowAllParams((v) => !v)}
                            className="rf-btn sm ghost"
                          >
                            {showAllParams ? '收起至前 20 项' : `展开全部 (${sortedParamDiffs.length} 项)`}
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
