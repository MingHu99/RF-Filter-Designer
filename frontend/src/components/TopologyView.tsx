import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
  type OnNodesChange,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { Box, RotateCcw } from 'lucide-react'
import { useShallow } from 'zustand/react/shallow'
import type { Semantic3DTarget } from '../lib/partIdSemantics'
import { sameCell } from '../lib/rfMetrics'
import { useFilterStore } from '../store/useFilterStore'
import type { FilterSpec } from '../types/filter'

function computeDefaultPositions(
  topo: string,
  n: number,
): Map<number, { x: number; y: number }> {
  const coords = new Map<number, { x: number; y: number }>()

  if (topo === 'folded' || topo === 'cq' || topo === 'cul_de_sac') {
    const pairs = Math.floor(n / 2)
    coords.set(0, { x: 10, y: 18 })
    for (let i = 1; i <= pairs; i++) coords.set(i, { x: 10 + i * 116, y: 18 })
    if (n % 2 === 1) {
      coords.set(pairs + 1, { x: 10 + (pairs + 1) * 116, y: 69 })
    }
    for (let i = n - pairs + 1; i <= n; i++) {
      const col = n + 1 - i
      coords.set(i, { x: 10 + col * 116, y: 120 })
    }
    coords.set(n + 1, { x: 10, y: 120 })
    return coords
  }

  if (topo === 'box' || topo === 'extended_box') {
    const cols = Math.ceil(n / 2)
    coords.set(0, { x: 10, y: 70 })
    for (let i = 1; i <= n; i++) {
      const col = Math.floor((i - 1) / 2) + 1
      const isTop = i % 2 === 1
      coords.set(i, { x: 10 + col * 116, y: isTop ? 16 : 124 })
    }
    coords.set(n + 1, { x: 10 + (cols + 1) * 116, y: 70 })
    return coords
  }

  if (topo === 'ct') {
    // Staggered zigzag so triplet cross-couplings stay clear of main edges
    coords.set(0, { x: 10, y: 70 })
    for (let i = 1; i <= n; i++) {
      coords.set(i, { x: 10 + i * 108, y: i % 2 === 0 ? 18 : 114 })
    }
    coords.set(n + 1, { x: 10 + (n + 1) * 108, y: 70 })
    return coords
  }

  coords.set(0, { x: 10, y: 68 })
  for (let i = 1; i <= n; i++) coords.set(i, { x: 10 + i * 106, y: 68 })
  coords.set(n + 1, { x: 10 + (n + 1) * 106, y: 68 })
  return coords
}

function nodeToCell(idx: number, n: number): [number, number] {
  if (idx === 0) return [0, Math.min(1, n)]
  if (idx === n + 1) return [Math.max(1, n), n + 1]
  return [idx, idx]
}

function cellToSemantic3DTarget(cell: [number, number] | null, n: number): Semantic3DTarget | null {
  if (!cell) return null
  const [r, c] = cell
  if (r === 0 || c === 0) return { kind: 'port', index: 1 }
  if (r === n + 1 || c === n + 1) return { kind: 'port', index: 2 }
  if (r === c && r >= 1 && r <= n) return { kind: 'resonator', index: r }
  if (r >= 1 && c >= 1 && r <= n && c <= n && r !== c) {
    return { kind: 'coupling', pair: r < c ? [r, c] : [c, r] }
  }
  return null
}

function buildNodeVisuals(
  i: number,
  n: number,
  labels: string[],
  activeMatrix: number[][],
  spec: FilterSpec,
  selectedCell: [number, number] | null,
  hoveredCell: [number, number] | null,
): Pick<Node, 'data' | 'style'> {
  const isS = i === 0
  const isL = i === n + 1
  const cell = nodeToCell(i, n)
  const isSelected = sameCell(selectedCell, cell) || (!isS && !isL && sameCell(selectedCell, [i, i]))
  const isHovered = sameCell(hoveredCell, cell) || (!isS && !isL && sameCell(hoveredCell, [i, i]))
  const mii = activeMatrix[i]?.[i] ?? 0

  let nodeLabel = labels[i] ?? String(i)
  if (!isS && !isL) {
    if (spec.filter_type === 'bandpass') {
      const dfMhz = -0.5 * mii * spec.bandwidth_mhz
      const dfStr =
        Math.abs(dfMhz) < 0.05 ? 'Δf 0.0M' : `${dfMhz >= 0 ? '+' : ''}${dfMhz.toFixed(1)}M`
      nodeLabel = `R${i}\n${dfStr}`
    } else {
      nodeLabel = `R${i}\n${mii >= 0 ? '+' : ''}${mii.toFixed(3)}`
    }
  }

  return {
    data: { label: nodeLabel },
    style: {
      width: isS || isL ? 46 : 78,
      padding: '6px 4px',
      borderRadius: isS || isL ? 999 : 10,
      fontSize: 11,
      lineHeight: 1.25,
      fontFamily: 'ui-monospace, SFMono-Regular, monospace',
      textAlign: 'center',
      whiteSpace: 'pre-line',
      background: isS
        ? 'var(--ac-s)'
        : isL
          ? 'var(--ok-s)'
          : isHovered
            ? 'var(--s3)'
            : 'var(--s2)',
      color: isS ? 'var(--ac-tx)' : isL ? 'var(--ok-tx)' : 'var(--t0)',
      border: isSelected
        ? '2px solid var(--wa)'
        : isHovered
          ? '2px solid var(--ac)'
          : isS
            ? '1.5px solid var(--ac)'
            : isL
              ? '1.5px solid var(--ok)'
              : '1.5px solid var(--ln3)',
      boxShadow: isSelected
        ? '0 0 12px var(--wa-l)'
        : isHovered
          ? '0 0 10px var(--ac-l)'
          : 'none',
      cursor: 'pointer',
    },
  }
}

export function TopologyView() {
  const {
    goldenResult,
    activeMatrix,
    spec,
    synthStaleReason,
    selectedCell,
    hoveredCell,
    theme,
    topologyNodePositions,
    setSelectedCell,
    setHoveredCell,
    setHoveredResonatorIdx,
    setHoveredCouplingPair,
    setHoveredPortIdx,
    focus3DTarget,
    setTopologyNodePositions,
    clearTopologyNodePositions,
  } = useFilterStore(
    useShallow((s) => ({
      goldenResult: s.goldenResult,
      activeMatrix: s.activeMatrix,
      spec: s.spec,
      synthStaleReason: s.staleStages.synth,
      selectedCell: s.selectedCell,
      hoveredCell: s.hoveredCell,
      theme: s.theme,
      topologyNodePositions: s.topologyNodePositions,
      setSelectedCell: s.setSelectedCell,
      setHoveredCell: s.setHoveredCell,
      setHoveredResonatorIdx: s.setHoveredResonatorIdx,
      setHoveredCouplingPair: s.setHoveredCouplingPair,
      setHoveredPortIdx: s.setHoveredPortIdx,
      focus3DTarget: s.focus3DTarget,
      setTopologyNodePositions: s.setTopologyNodePositions,
      clearTopologyNodePositions: s.clearTopologyNodePositions,
    })),
  )

  const layoutKey = goldenResult ? `${goldenResult.topology}:${goldenResult.order}` : ''
  const savedPositions = layoutKey ? topologyNodePositions[layoutKey] : undefined
  const hasCustomLayout = Boolean(savedPositions && Object.keys(savedPositions).length > 0)

  // Keep React Flow nodes in state and apply full NodeChangeset so `measured` & `handleBounds`
  // are never stripped during hovers, slider ticks, or drags (#H2).
  const [rfNodes, setRfNodes] = useState<Node[]>([])
  const lastLayoutKeyRef = useRef<string>('')
  const lastPositionsRef = useRef<typeof topologyNodePositions | null>(null)

  useEffect(() => {
    if (!goldenResult || !activeMatrix) {
      lastLayoutKeyRef.current = ''
      lastPositionsRef.current = null
      setRfNodes([])
      return
    }

    const n = goldenResult.order
    const labels = goldenResult.node_labels
    const defaultCoords = computeDefaultPositions(goldenResult.topology, n)
    const saved = topologyNodePositions[layoutKey] ?? {}
    const positionsChanged = lastPositionsRef.current !== topologyNodePositions

    if (lastLayoutKeyRef.current !== layoutKey) {
      lastLayoutKeyRef.current = layoutKey
      lastPositionsRef.current = topologyNodePositions
      const freshNodes: Node[] = []
      for (let i = 0; i < n + 2; i++) {
        const pos = saved[String(i)] ?? defaultCoords.get(i) ?? { x: i * 90, y: 50 }
        freshNodes.push({
          id: String(i),
          position: pos,
          ...buildNodeVisuals(i, n, labels, activeMatrix, spec, selectedCell, hoveredCell),
        })
      }
      setRfNodes(freshNodes)
      return
    }

    lastPositionsRef.current = topologyNodePositions

    // Same layout: preserve React Flow `measured` while syncing `position` whenever
    // `topologyNodePositions` reference changes (e.g., loading a saved project with same order/topology).
    setRfNodes((prev) => {
      if (prev.length !== n + 2) {
        const rebuilt: Node[] = []
        for (let i = 0; i < n + 2; i++) {
          const pos = saved[String(i)] ?? defaultCoords.get(i) ?? { x: i * 90, y: 50 }
          rebuilt.push({
            id: String(i),
            position: pos,
            ...buildNodeVisuals(i, n, labels, activeMatrix, spec, selectedCell, hoveredCell),
          })
        }
        return rebuilt
      }
      return prev.map((node, i) => {
        const visuals = buildNodeVisuals(i, n, labels, activeMatrix, spec, selectedCell, hoveredCell)
        if (!positionsChanged) {
          return { ...node, ...visuals }
        }
        const targetPos = saved[String(i)] ?? defaultCoords.get(i) ?? node.position
        const posMoved =
          Math.abs(node.position.x - targetPos.x) > 1e-3 ||
          Math.abs(node.position.y - targetPos.y) > 1e-3
        return {
          ...node,
          ...(posMoved ? { position: targetPos } : {}),
          ...visuals,
        }
      })
    })
  }, [layoutKey, topologyNodePositions, goldenResult, activeMatrix, spec, selectedCell, hoveredCell])

  const handleNodesChange: OnNodesChange<Node> = useCallback((changes) => {
    setRfNodes((prev) => {
      const next = changes.applyTo(prev)
      return next.length < prev.length ? prev : next
    })
  }, [])

  const handleResetLayout = useCallback(() => {
    if (!goldenResult || !layoutKey) return
    clearTopologyNodePositions(layoutKey)
    const defaultCoords = computeDefaultPositions(goldenResult.topology, goldenResult.order)
    setRfNodes((prev) =>
      prev.map((node) => {
        const idx = Number(node.id)
        const pos = defaultCoords.get(idx)
        return pos ? { ...node, position: pos } : node
      }),
    )
  }, [goldenResult, layoutKey, clearTopologyNodePositions])

  const edges = useMemo<Edge[]>(() => {
    if (!goldenResult || !activeMatrix) return []
    const n = goldenResult.order
    const fbw = spec.bandwidth_mhz / Math.max(spec.center_freq_mhz, 1)
    const rfEdges: Edge[] = []

    for (let i = 0; i < n + 2; i++) {
      for (let j = i + 1; j < n + 2; j++) {
        const val = activeMatrix[i]?.[j] ?? 0
        if (Math.abs(val) < 1e-5) continue
        const isIo = i === 0 || j === n + 1
        const isCross = !isIo && j > i + 1
        const isNeg = val < 0
        const isSelected = sameCell(selectedCell, [i, j])
        const isHovered = sameCell(hoveredCell, [i, j])
        const kVal = val * fbw

        const isLight = theme === 'light'
        const stroke = isSelected
          ? isLight
            ? '#b45309'
            : '#fbbf24'
          : isHovered
            ? isLight
              ? '#0369a1'
              : '#22d3ee'
            : isIo
              ? isLight
                ? '#059669'
                : '#34d399'
              : isNeg
                ? isLight
                  ? '#e11d48'
                  : '#fb7185'
                : isLight
                  ? '#0284c7'
                  : '#38bdf8'

        rfEdges.push({
          id: `e-${i}-${j}`,
          source: String(i),
          target: String(j),
          label: `${val.toFixed(3)}`,
          animated: isSelected || isHovered,
          style: {
            stroke,
            strokeWidth: isSelected || isHovered ? 3 : isCross ? 2.2 : 1.8,
            strokeDasharray: isNeg ? '6 4' : undefined,
          },
          labelStyle: {
            fill: isSelected
              ? theme === 'light'
                ? '#92400e'
                : '#fde68a'
              : isHovered
                ? theme === 'light'
                  ? '#0369a1'
                  : '#bae6fd'
                : isNeg
                  ? theme === 'light'
                    ? '#be123c'
                    : '#fda4af'
                  : theme === 'light'
                    ? '#1e293b'
                    : '#cbd5e1',
            fontSize: 10,
            fontWeight: isSelected || isHovered ? 700 : 500,
            fontFamily: 'ui-monospace, SFMono-Regular, monospace',
          },
          labelBgStyle: {
            fill: theme === 'light' ? '#ffffff' : '#060911',
            fillOpacity: 0.92,
          },
          markerEnd: isIo
            ? { type: MarkerType.ArrowClosed, width: 12, height: 12, color: stroke }
            : undefined,
          data: { row: i, col: j, kVal },
        })
      }
    }
    return rfEdges
  }, [goldenResult, activeMatrix, spec, selectedCell, hoveredCell, theme])

  const sync3DHoverFromCell = useCallback(
    (cell: [number, number] | null) => {
      if (!cell || !goldenResult) {
        setHoveredResonatorIdx(null)
        setHoveredCouplingPair(null)
        setHoveredPortIdx(null)
        return
      }
      const target = cellToSemantic3DTarget(cell, goldenResult.order)
      if (!target) {
        setHoveredResonatorIdx(null)
        setHoveredCouplingPair(null)
        setHoveredPortIdx(null)
      } else if (target.kind === 'resonator') {
        setHoveredResonatorIdx(target.index)
        setHoveredCouplingPair(null)
        setHoveredPortIdx(null)
      } else if (target.kind === 'coupling') {
        setHoveredCouplingPair(target.pair)
        setHoveredResonatorIdx(null)
        setHoveredPortIdx(null)
      } else {
        setHoveredPortIdx(target.index)
        setHoveredResonatorIdx(null)
        setHoveredCouplingPair(null)
      }
    },
    [goldenResult, setHoveredResonatorIdx, setHoveredCouplingPair, setHoveredPortIdx],
  )

  const selected3DTarget = useMemo(
    () => (goldenResult ? cellToSemantic3DTarget(selectedCell, goldenResult.order) : null),
    [goldenResult, selectedCell],
  )

  return (
    <div className="h-full flex-1 min-h-0 flex flex-col" style={{ background: 'var(--s0)' }}>
      <div
        className="px-2.5 py-1.5 border-b flex flex-wrap items-center justify-between gap-1.5 text-xs"
        style={{ borderColor: 'var(--ln)' }}
      >
        <div className="flex items-center gap-2">
          <span className="font-semibold" style={{ color: 'var(--t0)' }}>耦合拓扑图</span>
          {goldenResult && (
            <span className="rf-tag cy uppercase">
              {goldenResult.topology}
            </span>
          )}
          {synthStaleReason && (
            <span
              className="rf-tag wa"
              title={`当前综合结果已过期：${synthStaleReason}。请先重新综合，再使用拓扑图定位 3D 部件。`}
            >
              综合已过期 · 定位已禁用
            </span>
          )}
          {selected3DTarget && (
            <button
              type="button"
              onClick={() => focus3DTarget(selected3DTarget, { jumpToEm: true })}
              disabled={Boolean(synthStaleReason)}
              className="rf-btn sm acc"
              title={
                synthStaleReason
                  ? `当前综合结果已过期（${synthStaleReason}），请先重新综合后再定位 3D，避免按旧拓扑错误跳转`
                  : '跳转到阶段 ② 3D 结构并在视口中联动高亮定位当前选中节点/耦合'
              }
            >
              <Box className="w-3 h-3" /> 定位 3D
            </button>
          )}
          {hasCustomLayout && (
            <button
              type="button"
              onClick={handleResetLayout}
              className="rf-btn sm"
              title="恢复拓扑默认排布"
            >
              <RotateCcw className="w-3 h-3" /> 重置
            </button>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2.5 text-[10px]" style={{ color: 'var(--t3)' }}>
          <span className="inline-flex items-center gap-1">
            <span className="w-3 h-0.5 inline-block" style={{ background: 'var(--ac)' }} /> 正
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-3 h-0.5 border-t-2 border-dashed inline-block" style={{ borderColor: 'var(--er)' }} /> 负
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-3 h-0.5 inline-block" style={{ background: 'var(--ok)' }} /> I/O
          </span>
        </div>
      </div>

      <div className="flex-1 min-h-0">
        <ReactFlow
          key={layoutKey}
          nodes={rfNodes}
          edges={edges}
          onNodesChange={handleNodesChange}
          deleteKeyCode={null}
          nodesConnectable={false}
          onNodeDragStop={(_e, node, draggedNodes) => {
            if (!layoutKey) return
            const moved = draggedNodes && draggedNodes.length > 0 ? draggedNodes : [node]
            const updates: Record<string, { x: number; y: number }> = {}
            for (const item of moved) {
              updates[item.id] = { x: item.position.x, y: item.position.y }
            }
            setTopologyNodePositions(layoutKey, updates)
          }}
          fitView
          fitViewOptions={{ padding: 0.22 }}
          proOptions={{ hideAttribution: true }}
          onNodeClick={(_e, node) => {
            const idx = Number(node.id)
            if (Number.isInteger(idx) && goldenResult) {
              setSelectedCell(nodeToCell(idx, goldenResult.order))
            }
          }}
          onNodeMouseEnter={(_e, node) => {
            const idx = Number(node.id)
            if (Number.isInteger(idx) && goldenResult) {
              const cell = nodeToCell(idx, goldenResult.order)
              setHoveredCell(cell)
              sync3DHoverFromCell(cell)
            }
          }}
          onNodeMouseLeave={() => {
            setHoveredCell(null)
            sync3DHoverFromCell(null)
          }}
          onEdgeClick={(_e, edge) => {
            const d = edge.data as { row?: number; col?: number } | undefined
            if (d?.row !== undefined && d?.col !== undefined) {
              setSelectedCell([d.row, d.col])
            }
          }}
          onEdgeMouseEnter={(_e, edge) => {
            const d = edge.data as { row?: number; col?: number } | undefined
            if (d?.row !== undefined && d?.col !== undefined) {
              const cell: [number, number] = [d.row, d.col]
              setHoveredCell(cell)
              sync3DHoverFromCell(cell)
            }
          }}
          onEdgeMouseLeave={() => {
            setHoveredCell(null)
            sync3DHoverFromCell(null)
          }}
        >
          <Background color={theme === 'light' ? '#cbd5e1' : '#1e293b'} gap={18} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
    </div>
  )
}
