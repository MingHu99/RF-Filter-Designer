import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Box, CheckCircle2, Crosshair, Eye, EyeOff, Grid3x3, Info, X } from 'lucide-react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { decodeMeshPartBuffers } from '../lib/meshBuffers'
import {
  isSplitBarrelScrewPart,
  matchesSemanticHover,
  type PartIdParseContext,
  parsePartIdSemantics,
  parseScrewPartBinding,
  type ScrewKinematicBinding,
  type Semantic3DTarget,
  semanticTargetsEqual,
} from '../lib/partIdSemantics'
import { computePartDimensionsMm, createVisibilityRenderLoop } from '../lib/renderVisibility'
import {
  applyThemeMaterialColor,
  createStudioBackground,
  getThreeStudioTheme,
} from '../lib/threeTheme'
import { type UiTheme, useFilterStore } from '../store/useFilterStore'

export type { Semantic3DTarget } from '../lib/partIdSemantics'

export interface Filter3DMeshPart {
  id: string
  name: string
  category:
    | 'housing'
    | 'lid'
    | 'fastener'
    | 'resonator'
    | 'tuning_screw'
    | 'iris_wall'
    | 'port'
    | 'substrate'
    | 'ground'
    | 'copper_trace'
    | string
  material: string
  color: string
  opacity: number
  cutaway_hide: boolean
  positions?: number[]
  normals?: number[]
  indices?: number[]
  positions_f32_b64?: string
  normals_f32_b64?: string
  indices_u16_b64?: string
  indices_u32_b64?: string
}

export interface Filter3DBoundingBox {
  min: [number, number, number]
  max: [number, number, number]
  size: [number, number, number]
}

export interface Filter3DSceneData {
  filter_kind: 'coaxial_cavity' | 'microstrip_coupled_line' | 'microstrip_hairpin' | string
  order: number
  bounding_box_mm: Filter3DBoundingBox
  total_triangles: number
  watertight: boolean
  metadata?: Record<string, unknown>
  parts: Filter3DMeshPart[]
}

export interface Filter3DViewerProps {
  sceneData: Filter3DSceneData | null
  className?: string
  hoveredResonatorIdx?: number | null
  hoveredCouplingPair?: [number, number] | null
  liveScrewDepthsMm?: number[] | null
  liveIrisScrewDepthsMm?: Record<string, number> | null
  onHoverResonator?: (idx: number | null) => void
  onHoverCouplingPair?: (pair: [number, number] | null) => void
  onPickTarget?: (target: Semantic3DTarget | null) => void
}

type CameraPreset = 'iso' | 'top' | 'front' | 'side' | 'bottom'

interface PartRenderHandle {
  part: Filter3DMeshPart
  positions: Float32Array
  baseEdgePositions?: Float32Array
  appliedScrewDelta?: number
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>
  sharedMaterial: THREE.MeshStandardMaterial
  edges: THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>
  semanticTarget: Semantic3DTarget | null
  screwBinding: ScrewKinematicBinding | null
}

interface ViewerRuntime {
  renderer: THREE.WebGLRenderer
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  hemiLight: THREE.HemisphereLight
  bgTexture: THREE.Texture | null
  modelGroup: THREE.Group
  helperGroup: THREE.Group
  gridSpec: { span: number; divisions: number; pos: [number, number, number] } | null
  partHandles: PartRenderHandle[]
  pickedHandle: PartRenderHandle | null
  highlightMaterial: THREE.MeshStandardMaterial | null
  hoverMaterialPool: Map<THREE.MeshStandardMaterial, THREE.MeshStandardMaterial>
  bbox: Filter3DBoundingBox | null
  prevFilterKind: string | null
  prevOrder: number | null
  prevTopologySig: string | null
  prevDiag: number | null
  activePreset: CameraPreset
  userOrbited: boolean
  prevAspect: number
  lastFitAspect: number
  requestRender: () => void
  disposables: Array<{ dispose: () => void }>
}

const PART_CATEGORY_LABELS: Record<string, string> = {
  housing: '腔体壳体',
  lid: '顶盖/盖板',
  fastener: '紧固件',
  resonator: '谐振器',
  tuning_screw: '调谐螺钉',
  iris_wall: '耦合隔墙/膜片',
  port: '射频端口',
  substrate: '介质基片',
  ground: '参考地平面',
  copper_trace: '微带走线',
  via: '金属化过孔',
  dielectric: '加载介质',
  flange: '波导法兰',
  shield: '金属屏蔽罩',
  probe: '耦合探针',
  bracket: '抽头支架',
}

const PART_MATERIAL_LABELS: Record<string, string> = {
  silver: '镀银',
  silver_plated: '镀银',
  silver_plated_al: '镀银铝',
  silver_plated_aluminum: '镀银铝',
  silver_plated_copper: '镀银铜',
  copper: '紫铜',
  gold: '镀金',
  gold_plated: '镀金',
  aluminum: '铝合金',
  aluminium: '铝合金',
  brass: '黄铜',
  invar_silver: '镀银殷钢',
  invar: '殷钢',
  stainless_steel: '不锈钢',
  steel: '不锈钢',
  ptfe: 'PTFE 聚四氟乙烯',
  ceramic: '陶瓷介质',
  alumina: '氧化铝陶瓷',
  glass: '玻璃绝缘子',
  corning_7070: 'Corning 7070 玻璃',
  sealing_glass_48: '封接玻璃',
  air: '空气腔',
}

function formatPartCategoryLabel(category: string): string {
  return PART_CATEGORY_LABELS[category.toLowerCase()] ?? category
}

function formatPartMaterialLabel(material: string): string {
  const key = material.toLowerCase().trim()
  if (PART_MATERIAL_LABELS[key]) return PART_MATERIAL_LABELS[key]
  if (key.includes('silver') && key.includes('invar')) return '镀银殷钢'
  if (key.includes('silver')) return '镀银金属'
  if (key.includes('copper')) return '紫铜'
  if (key.includes('gold')) return '镀金'
  if (key.includes('alumin')) return '铝合金'
  if (key.includes('brass')) return '黄铜'
  if (key.includes('steel')) return '不锈钢'
  if (key.includes('ptfe') || key.includes('teflon')) return 'PTFE 聚四氟乙烯'
  if (key.includes('ceramic') || key.includes('alumina')) return '陶瓷介质'
  if (key.includes('glass')) return '玻璃绝缘子'
  return material
}

function clearPickedHighlight(runtime: ViewerRuntime): void {
  if (runtime.pickedHandle) {
    runtime.pickedHandle.mesh.material = runtime.pickedHandle.sharedMaterial
    runtime.pickedHandle = null
  }
  if (runtime.highlightMaterial) {
    runtime.highlightMaterial.dispose()
    runtime.highlightMaterial = null
  }
}

function applyPickedHighlight(runtime: ViewerRuntime, handle: PartRenderHandle): void {
  clearPickedHighlight(runtime)
  const hlMat = handle.sharedMaterial.clone()
  hlMat.emissive.set('#0284c7')
  hlMat.emissiveIntensity = 0.35
  handle.mesh.material = hlMat
  runtime.highlightMaterial = hlMat
  runtime.pickedHandle = handle
}

function getHoverMaterial(
  runtime: ViewerRuntime,
  sharedMat: THREE.MeshStandardMaterial,
): THREE.MeshStandardMaterial {
  let hov = runtime.hoverMaterialPool.get(sharedMat)
  if (!hov) {
    hov = sharedMat.clone()
    hov.userData.baseColorHex = sharedMat.userData.baseColorHex
    hov.emissive.set('#f59e0b')
    hov.emissiveIntensity = 0.32
    runtime.hoverMaterialPool.set(sharedMat, hov)
  }
  return hov
}

function disposeHoverMaterialPool(runtime: ViewerRuntime): void {
  for (const hov of runtime.hoverMaterialPool.values()) {
    hov.dispose()
  }
  runtime.hoverMaterialPool.clear()
}

function syncHoverHighlights(
  runtime: ViewerRuntime,
  hoveredResonatorIdx: number | null | undefined,
  hoveredCouplingPair: [number, number] | null | undefined,
  hoveredPortIdx?: number | null | undefined,
): boolean {
  let changed = false
  for (const handle of runtime.partHandles) {
    if (handle === runtime.pickedHandle && runtime.highlightMaterial) {
      if (handle.mesh.material !== runtime.highlightMaterial) {
        handle.mesh.material = runtime.highlightMaterial
        changed = true
      }
      continue
    }
    const shouldHover = matchesSemanticHover(
      handle.semanticTarget,
      hoveredResonatorIdx,
      hoveredCouplingPair,
      hoveredPortIdx,
    )
    const desiredMat = shouldHover
      ? getHoverMaterial(runtime, handle.sharedMaterial)
      : handle.sharedMaterial
    if (handle.mesh.material !== desiredMat) {
      handle.mesh.material = desiredMat
      changed = true
    }
  }
  return changed
}

export function computeSceneTopologySignature(sceneData: Filter3DSceneData): string {
  const m = sceneData.metadata ?? {}
  const layout = typeof m.layout === 'string' ? m.layout : ''
  const style =
    typeof m.style === 'string'
      ? m.style
      : typeof m.implementation_style === 'string'
        ? m.implementation_style
        : ''
  const shape =
    typeof m.cavity_shape === 'string'
      ? m.cavity_shape
      : typeof m.cross_section === 'string'
        ? m.cross_section
        : ''
  const channelMode = typeof m.channel_mode === 'string' ? m.channel_mode : ''
  const feed =
    typeof m.feed_type === 'string'
      ? m.feed_type
      : typeof m.port_face === 'string'
        ? m.port_face
        : ''
  const dual = typeof m.dual_mode === 'boolean' ? String(m.dual_mode) : ''
  return `${sceneData.filter_kind}|${sceneData.order}|${layout}|${style}|${shape}|${channelMode}|${feed}|${dual}`
}

export function isPcbSubstratePart(part: Pick<Filter3DMeshPart, 'id' | 'category' | 'material'>): boolean {
  if (part.category !== 'substrate') return false
  const matKey = part.material.toLowerCase().trim()
  const idKey = part.id.toLowerCase().trim()
  if (
    matKey.includes('ptfe') ||
    matKey.includes('teflon') ||
    matKey.includes('quartz') ||
    matKey.includes('fused_silica') ||
    matKey.includes('alumina') ||
    matKey.includes('ceramic') ||
    matKey.includes('glass') ||
    matKey.includes('corning') ||
    matKey.includes('top_load') ||
    idKey.includes('ptfe') ||
    idKey.includes('insulator') ||
    idKey.includes('bushing') ||
    idKey.includes('support') ||
    idKey.includes('top_load')
  ) {
    return false
  }
  return true
}

export function isWhiteDielectricEdgePart(
  part: Pick<Filter3DMeshPart, 'id' | 'category' | 'material'>,
): boolean {
  const matKey = part.material.toLowerCase().trim()
  const idKey = part.id.toLowerCase().trim()
  if (part.category === 'substrate' || part.category === 'dielectric') {
    return !isPcbSubstratePart(part)
  }
  return (
    matKey.includes('ptfe') ||
    matKey.includes('teflon') ||
    matKey.includes('quartz') ||
    matKey.includes('alumina') ||
    idKey.includes('cross_bushing')
  )
}

function resolveParseContext(sceneData: Filter3DSceneData): PartIdParseContext {
  const meta = sceneData.metadata
  const lowOrder =
    typeof meta?.low_order === 'number' && Number.isInteger(meta.low_order)
      ? meta.low_order
      : undefined
  return {
    filterKind: sceneData.filter_kind,
    order: sceneData.order,
    lowOrder,
  }
}

export function lookupLiveCouplingScrewDepth(
  liveMap: Record<string, number> | null | undefined,
  pair: [number, number],
): number | undefined {
  if (!liveMap) return undefined
  const a = Math.min(pair[0], pair[1])
  const b = Math.max(pair[0], pair[1])
  const candidates = [`${a}-${b}`, `${a}_${b}`, `${a},${b}`]
  if (b === a + 1) {
    candidates.push(String(a - 1))
  }
  for (const key of candidates) {
    const val = liveMap[key]
    if (typeof val === 'number' && Number.isFinite(val)) {
      return val
    }
  }
  return undefined
}

export function lookupBaselineCouplingScrewDepth(
  metadata: Record<string, unknown> | undefined,
  pair: [number, number],
): number {
  if (!metadata) return 0
  const a = Math.min(pair[0], pair[1])
  const b = Math.max(pair[0], pair[1])
  const mapCandidate =
    (metadata.iris_screw_depths_by_pair as Record<string, unknown> | undefined) ??
    (metadata.iris_screw_depths_map as Record<string, unknown> | undefined)
  if (mapCandidate && typeof mapCandidate === 'object') {
    for (const key of [`${a}-${b}`, `${a}_${b}`, `${a},${b}`]) {
      const v = mapCandidate[key]
      if (typeof v === 'number' && Number.isFinite(v)) return v
    }
  }
  if (b === a + 1 && Array.isArray(metadata.iris_screw_depths_mm)) {
    const seqVal = metadata.iris_screw_depths_mm[a - 1]
    if (typeof seqVal === 'number' && Number.isFinite(seqVal)) {
      return seqVal
    }
  }
  if (
    typeof metadata.iris_coupling_screw_depth_mm === 'number' &&
    Number.isFinite(metadata.iris_coupling_screw_depth_mm)
  ) {
    return metadata.iris_coupling_screw_depth_mm
  }
  return 0
}

/**
 * Deform a split circular-waveguide vertical tuning screw (`[z_in_min, z_in_max] U [z_out_min, z_out_max]`)
 * in-place so the inner seat cap (`z_in_max`) and outer barrel cap (`z_out_min`) remain 100% pinned
 * against the barrel wall (zero floating air gap, zero stub driven into barrel) while the inner tip
 * (`z_in_min`) and outer top (`z_out_max`) translate consistently by `-deltaDepthMm`.
 */
export function deformSplitBarrelScrewPositions(
  basePositions: Float32Array,
  outPositions: Float32Array,
  deltaDepthMm: number,
  boundsOverride?: {
    zInMin: number
    zInMax: number
    zOutMin: number
    zOutMax: number
    zWallMid: number
  },
): {
  zInMin: number
  zInMax: number
  zOutMin: number
  zOutMax: number
  zWallMid: number
} | null {
  const n = Math.min(basePositions.length, outPositions.length)
  if (n < 9) return null

  let bounds = boundsOverride
  if (!bounds) {
    // Identify inner vs outer split cylinder Z intervals:
    // Two split CylinderPrimitive3D solids have 4 distinct Z-cap planes [zInMin, zInMax, zOutMin, zOutMax].
    const zs: number[] = []
    for (let i = 2; i < n; i += 3) {
      zs.push(basePositions[i])
    }
    zs.sort((a, b) => a - b)
    const clusters: number[] = [zs[0]]
    for (let i = 1; i < zs.length; i++) {
      if (zs[i] - clusters[clusters.length - 1] > 1e-3) {
        clusters.push(zs[i])
      }
    }
    if (clusters.length < 4) {
      return null
    }
    let zInMin: number
    let zInMax: number
    let zOutMin: number
    let zOutMax: number
    if (clusters.length === 4) {
      ;[zInMin, zInMax, zOutMin, zOutMax] = clusters
    } else {
      // Fallback when intermediate Z rings exist: split at largest interior Z gap
      let bestGap = 0
      let splitIdx = -1
      for (let i = 1; i < clusters.length - 2; i++) {
        const gap = clusters[i + 1] - clusters[i]
        if (gap > bestGap) {
          bestGap = gap
          splitIdx = i
        }
      }
      if (splitIdx < 1 || bestGap < 0.05) {
        return null
      }
      zInMin = clusters[0]
      zInMax = clusters[splitIdx]
      zOutMin = clusters[splitIdx + 1]
      zOutMax = clusters[clusters.length - 1]
    }
    if (zOutMin - zInMax < 0.02) {
      return null
    }
    bounds = {
      zInMin,
      zInMax,
      zOutMin,
      zOutMax,
      zWallMid: 0.5 * (zInMax + zOutMin),
    }
  }

  const { zInMin, zInMax, zOutMin, zOutMax, zWallMid } = bounds
  const inSpan = Math.max(1e-5, zInMax - zInMin)
  const outSpan = Math.max(1e-5, zOutMax - zOutMin)
  const minTipZ = Math.max(0.03, 0.16 * zInMax)
  const minInnerLen = Math.min(0.04, 0.35 * inSpan)
  const minOuterLen = Math.min(0.08, 0.35 * outSpan)
  const nextTipZ = Math.min(zInMax - minInnerLen, Math.max(minTipZ, zInMin - deltaDepthMm))
  const nextOuterTopZ = Math.max(zOutMin + minOuterLen, zOutMax - deltaDepthMm)

  for (let i = 0; i + 2 < n; i += 3) {
    outPositions[i] = basePositions[i]
    outPositions[i + 1] = basePositions[i + 1]
    const z0 = basePositions[i + 2]
    if (z0 <= zWallMid) {
      const t = (zInMax - z0) / inSpan
      outPositions[i + 2] = zInMax - t * (zInMax - nextTipZ)
    } else {
      const t = (z0 - zOutMin) / outSpan
      outPositions[i + 2] = zOutMin + t * (nextOuterTopZ - zOutMin)
    }
  }
  return bounds
}

function syncLiveScrewTranslations(
  runtime: ViewerRuntime,
  metadata: Record<string, unknown> | undefined,
  liveScrewDepthsMm: number[] | null | undefined,
  liveIrisScrewDepthsMm: Record<string, number> | null | undefined,
): boolean {
  const baseResArr = Array.isArray(metadata?.tuning_screw_depths_mm)
    ? metadata.tuning_screw_depths_mm
    : Array.isArray(metadata?.tuner_depths_mm)
      ? metadata.tuner_depths_mm
      : null
  const invertedSet = new Set<number>()
  if (Array.isArray(metadata?.inverted_posts)) {
    for (const idx of metadata.inverted_posts) {
      if (typeof idx === 'number' && Number.isInteger(idx)) {
        invertedSet.add(idx)
      }
    }
  }

  let changed = false
  for (const handle of runtime.partHandles) {
    const binding = handle.screwBinding
    if (!binding) continue

    let delta = 0
    let dz = 0
    if (binding.kind === 'resonator_screw') {
      const idx0 = binding.index - 1
      const liveVal = liveScrewDepthsMm?.[idx0]
      if (typeof liveVal === 'number' && Number.isFinite(liveVal)) {
        const rawBase = baseResArr?.[idx0]
        const baseVal =
          typeof rawBase === 'number' && Number.isFinite(rawBase) ? rawBase : 0
        delta = liveVal - baseVal
        dz = invertedSet.has(idx0) ? delta : -delta
      }
    } else {
      const liveVal = lookupLiveCouplingScrewDepth(liveIrisScrewDepthsMm, binding.pair)
      if (liveVal !== undefined) {
        const baseVal = lookupBaselineCouplingScrewDepth(metadata, binding.pair)
        delta = liveVal - baseVal
        dz = -delta
      }
    }

    if (isSplitBarrelScrewPart(handle.part.id)) {
      const prevDelta = handle.appliedScrewDelta ?? 0
      if (Math.abs(delta - prevDelta) > 1e-5 || Math.abs(handle.mesh.position.z) > 1e-5) {
        handle.mesh.position.z = 0
        handle.edges.position.z = 0
        const posAttr = handle.mesh.geometry.attributes.position as
          | THREE.BufferAttribute
          | undefined
        if (posAttr && posAttr.array instanceof Float32Array) {
          const splitBounds = deformSplitBarrelScrewPositions(
            handle.positions,
            posAttr.array,
            delta,
          )
          posAttr.needsUpdate = true
          handle.mesh.geometry.computeBoundingBox()
          handle.mesh.geometry.computeBoundingSphere()
          const edgeAttr = handle.edges.geometry.attributes.position as
            | THREE.BufferAttribute
            | undefined
          if (
            splitBounds &&
            handle.baseEdgePositions &&
            edgeAttr &&
            edgeAttr.array instanceof Float32Array
          ) {
            deformSplitBarrelScrewPositions(
              handle.baseEdgePositions,
              edgeAttr.array,
              delta,
              splitBounds,
            )
            edgeAttr.needsUpdate = true
            handle.edges.geometry.computeBoundingSphere()
          }
        }
        handle.appliedScrewDelta = delta
        changed = true
      }
      continue
    }

    if (Math.abs(handle.mesh.position.z - dz) > 1e-5) {
      handle.mesh.position.z = dz
      handle.edges.position.z = dz
      changed = true
    }
  }
  return changed
}

function resolveEffectivePartOpacity(part: Filter3DMeshPart): number {
  const raw =
    typeof part.opacity === 'number' && Number.isFinite(part.opacity) && part.opacity > 0
      ? Math.min(1, part.opacity)
      : 1
  if (part.category === 'lid') {
    return raw < 0.98 ? raw : 0.34
  }
  return raw
}

function resolvePartRenderOrder(effOpacity: number): number {
  if (effOpacity >= 0.98) return 1
  if (effOpacity >= 0.7) return 2
  if (effOpacity >= 0.4) return 3
  return 4
}

function isDielectricOrNonMetal(cat: string, matKey: string): {
  nonMetal: boolean
  metalness: number
  roughness: number
} {
  if (
    matKey === 'air' ||
    matKey === 'vacuum' ||
    matKey.startsWith('air_') ||
    matKey.includes('annotation')
  ) {
    return { nonMetal: true, metalness: 0.0, roughness: 0.85 }
  }
  if (
    matKey.includes('glass') ||
    matKey.includes('corning') ||
    matKey.includes('quartz') ||
    matKey.includes('fused_silica')
  ) {
    return { nonMetal: true, metalness: 0.04, roughness: 0.14 }
  }
  if (
    matKey.includes('ptfe') ||
    matKey.includes('teflon') ||
    matKey.includes('rexolite') ||
    matKey.includes('peek') ||
    matKey.includes('ultem')
  ) {
    return { nonMetal: true, metalness: 0.03, roughness: 0.42 }
  }
  if (
    cat === 'substrate' ||
    cat === 'dielectric' ||
    matKey.includes('ceramic') ||
    matKey.includes('alumina') ||
    matKey.includes('bmt') ||
    matKey.includes('bzt') ||
    matKey.includes('rogers') ||
    matKey.includes('duroid') ||
    matKey.includes('fr4') ||
    matKey.includes('fr-4') ||
    matKey.includes('taconic') ||
    matKey.includes('dielectric')
  ) {
    return {
      nonMetal: true,
      metalness: 0.04,
      roughness: cat === 'substrate' ? 0.62 : 0.34,
    }
  }
  return { nonMetal: false, metalness: 0, roughness: 0 }
}

export function disposeFilter3DObjectTree(group: THREE.Object3D): void {
  const disposedGeoms = new Set<THREE.BufferGeometry>()
  const disposedMats = new Set<THREE.Material>()
  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.LineSegments) {
      if (!disposedGeoms.has(obj.geometry)) {
        disposedGeoms.add(obj.geometry)
        obj.geometry.dispose()
      }
      if (Array.isArray(obj.material)) {
        for (const mat of obj.material) {
          if (!disposedMats.has(mat)) {
            disposedMats.add(mat)
            mat.dispose()
          }
        }
      } else if (!disposedMats.has(obj.material)) {
        disposedMats.add(obj.material)
        obj.material.dispose()
      }
    }
  })
  group.clear()
}

const disposeObjectTree = disposeFilter3DObjectTree

function partMaterialPoolKey(part: Filter3DMeshPart, wireframe: boolean): string {
  const matKey = part.material.toLowerCase().trim()
  const effOpacity = resolveEffectivePartOpacity(part)
  const op = Math.round(effOpacity * 1000)
  return `${part.category}|${matKey}|${part.color || '#94a3b8'}|${op}|${wireframe ? 1 : 0}`
}

export function createPartMaterial(
  part: Filter3DMeshPart,
  wireframe: boolean,
  theme: UiTheme,
): THREE.MeshStandardMaterial {
  const matKey = part.material.toLowerCase().trim()
  const cat = part.category.toLowerCase().trim()
  const baseColorHex = part.color || '#94a3b8'
  const baseColor = new THREE.Color(baseColorHex)
  const effOpacity = resolveEffectivePartOpacity(part)
  const isTranslucent = effOpacity < 0.98
  const isVia = cat === 'via'

  // Detect dielectric / ceramic / PTFE / glass / quartz / air materials BEFORE metallic branches
  // so DR pucks, PTFE bushings, and SMA glass beads render accurately as non-metals.
  const nonMetalCheck = isDielectricOrNonMetal(cat, matKey)
  let metalness: number
  let roughness: number

  if (nonMetalCheck.nonMetal) {
    metalness = nonMetalCheck.metalness
    roughness = nonMetalCheck.roughness
  } else if (cat === 'lid') {
    metalness = 0.78
    roughness = 0.28
  } else if (isVia) {
    metalness = 0.92
    roughness = 0.18
  } else if (
    cat === 'copper_trace' ||
    cat === 'ground' ||
    cat === 'port' ||
    cat === 'tuning_screw' ||
    matKey.includes('copper') ||
    matKey.includes('gold') ||
    matKey.includes('brass')
  ) {
    metalness = 0.88
    roughness = 0.22
  } else {
    metalness = cat === 'resonator' ? 0.85 : 0.82
    roughness = cat === 'resonator' ? 0.22 : 0.28
  }

  const mat = new THREE.MeshStandardMaterial({
    color: baseColor,
    metalness,
    roughness,
    transparent: isTranslucent,
    opacity: effOpacity,
    depthWrite: !isTranslucent,
    wireframe,
    side: isTranslucent ? THREE.DoubleSide : THREE.FrontSide,
    polygonOffset: isVia,
    polygonOffsetFactor: isVia ? -1 : 0,
    polygonOffsetUnits: isVia ? -1 : 0,
  })

  mat.userData.baseColorHex = baseColorHex
  applyThemeMaterialColor(mat, theme)
  return mat
}

export function selectPenetratingRaycastHandle<
  T extends { part: Filter3DMeshPart; semanticTarget: Semantic3DTarget | null },
>(orderedHits: readonly T[]): T | undefined {
  if (orderedHits.length === 0) return undefined
  for (const h of orderedHits) {
    const effOpacity = resolveEffectivePartOpacity(h.part)
    if (effOpacity < 0.5 && h.semanticTarget === null) {
      continue
    }
    return h
  }
  return orderedHits[0]
}

export function computePortraitOrbitScaleFactor(
  prevAspect: number,
  nextAspect: number,
): number | null {
  if (!Number.isFinite(prevAspect) || !Number.isFinite(nextAspect) || prevAspect <= 0 || nextAspect <= 0) {
    return null
  }
  const bothPortrait = nextAspect < 1 && prevAspect < 1
  const crossedPortrait = (prevAspect >= 1) !== (nextAspect >= 1)
  if (!bothPortrait && !crossedPortrait) return null
  const prevScale = Math.max(0.35, Math.min(1, prevAspect))
  const nextScale = Math.max(0.35, Math.min(1, nextAspect))
  if (Math.abs(nextScale - prevScale) <= 1e-4) return null
  return prevScale / nextScale
}

export function resolveCutawayButtonCopy(
  filterKind: string | undefined,
  hasCutawayParts: boolean,
  isSplitZx: boolean,
): { label: string; title: string } {
  const kind = (filterKind ?? '').trim().toLowerCase()
  const isPlanarOrSiw = kind.startsWith('microstrip_') || kind === 'siw_cavity'

  if (!hasCutawayParts) {
    if (isPlanarOrSiw) {
      return {
        label: '剖切屏蔽罩',
        title: '当前平面微带/SIW 结构未启用金属屏蔽罩盖板',
      }
    }
    if (kind === 'waveguide_circular') {
      return {
        label: '剖切腔壁',
        title: '当前圆波导结构无可剖切外筒部件',
      }
    }
    if (kind === 'waveguide_iris') {
      return {
        label: '剖切宽壁',
        title: '当前矩形波导结构无可剖切顶宽壁部件',
      }
    }
    return {
      label: '剖切顶盖',
      title: '当前三维结构无可剖切盖板或前视窗壁部件',
    }
  }

  if (kind === 'coaxial_cavity') {
    if (isSplitZx) {
      return {
        label: '剖切侧盖板',
        title: '隐藏或显示 ZX 面光滑平板侧盖板（谐振杆与固定腔体框一体保留）',
      }
    }
    return {
      label: '剖切顶盖',
      title: '隐藏或显示同轴腔体 XY 顶盖与前视窗壁',
    }
  }
  if (isPlanarOrSiw) {
    return {
      label: '剖切屏蔽罩',
      title: '隐藏或显示平面滤波器顶部金属屏蔽罩盖板与前侧壁',
    }
  }
  if (kind === 'waveguide_circular') {
    return {
      label: '剖切腔壁',
      title: '隐藏或显示圆波导外筒腔壁以观察内部耦合膜片与调谐螺钉',
    }
  }
  if (kind === 'waveguide_iris') {
    return {
      label: '剖切宽壁',
      title: '隐藏或显示矩形波导顶宽壁与前窄壁以观察内部膜片结构',
    }
  }
  if (kind === 'dielectric_resonator') {
    return {
      label: '剖切屏蔽盖',
      title: '隐藏或显示介质谐振器金属屏蔽腔顶盖与前侧壁',
    }
  }
  if (kind === 'diplexer_manifold') {
    return {
      label: '剖切顶盖',
      title: '隐藏或显示双工器公共汇流腔与分支通道顶盖及前侧壁',
    }
  }
  if (kind === 'bandstop_notch') {
    return {
      label: '剖切腔盖',
      title: '隐藏或显示带阻滤波器主母线及陷波谐振腔顶盖与前侧壁',
    }
  }
  return {
    label: '剖切顶盖',
    title: '隐藏或显示腔体顶盖与前视窗壁',
  }
}

export function computeDynamicCameraNear(camDist: number, diag: number): number {
  const safeDiag = Math.max(Number.isFinite(diag) ? diag : 1, 0.5)
  const safeDist = Math.max(Number.isFinite(camDist) ? camDist : safeDiag, 0.01)
  const maxNear = Math.max(0.005, safeDiag * 0.005)
  return Math.min(maxNear, Math.max(0.001, safeDist * 0.005))
}

export function syncDynamicCameraNear(
  camera: THREE.PerspectiveCamera,
  controls: Pick<OrbitControls, 'target'>,
  diag: number,
): boolean {
  const dist = camera.position.distanceTo(controls.target)
  const nextNear = computeDynamicCameraNear(dist, diag)
  if (Math.abs(camera.near - nextNear) / Math.max(camera.near, 1e-6) > 0.02) {
    camera.near = nextNear
    camera.updateProjectionMatrix()
    return true
  }
  return false
}

export function applyFilter3DCameraPreset(
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  bbox: Filter3DBoundingBox,
  preset: CameraPreset,
): void {
  const [x0, y0, z0] = bbox.min
  const [x1, y1, z1] = bbox.max
  const [dx, dy, dz] = bbox.size
  const cx = 0.5 * (x0 + x1)
  const cy = 0.5 * (y0 + y1)
  const cz = 0.5 * (z0 + z1)

  const diag = Math.max(Math.hypot(dx, dy, dz), 0.5)
  const halfFovRad = THREE.MathUtils.degToRad(camera.fov * 0.5)
  const aspectScale = Math.max(
    0.35,
    Math.min(1, Number.isFinite(camera.aspect) && camera.aspect > 0 ? camera.aspect : 1),
  )
  const dist = (((diag * 0.5) / Math.tan(halfFovRad)) * 1.18) / aspectScale

  controls.minDistance = Math.max(0.15, diag * 0.02)
  camera.near = Math.max(0.005, diag * 0.002)
  camera.far = Math.max(1000, diag * 30)
  camera.updateProjectionMatrix()

  controls.target.set(cx, cy, cz)
  if (preset === 'top') {
    camera.position.set(cx, cy - dist * 0.0015, cz + dist * 1.06)
  } else if (preset === 'bottom') {
    camera.position.set(cx, cy + dist * 0.0015, cz - dist * 1.06)
  } else if (preset === 'front') {
    camera.position.set(cx, cy - dist * 1.08, cz + dist * 0.06)
  } else if (preset === 'side') {
    camera.position.set(cx + dist * 1.08, cy - dist * 0.02, cz + dist * 0.06)
  } else {
    camera.position.set(cx + dist * 0.62, cy - dist * 0.74, cz + dist * 0.56)
  }
  controls.update()
}

const applyCameraPreset = applyFilter3DCameraPreset

export function Filter3DViewer({
  sceneData,
  className = '',
  hoveredResonatorIdx,
  hoveredCouplingPair,
  liveScrewDepthsMm,
  liveIrisScrewDepthsMm,
  onHoverResonator,
  onHoverCouplingPair,
  onPickTarget,
}: Filter3DViewerProps) {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const runtimeRef = useRef<ViewerRuntime | null>(null)
  const theme = useFilterStore((s) => s.theme)
  const uiSurface = useFilterStore((s) => s.uiSurface)
  const storeHoveredResonatorIdx = useFilterStore((s) => s.hoveredResonatorIdx)
  const storeSetHoveredResonatorIdx = useFilterStore((s) => s.setHoveredResonatorIdx)
  const themeRef = useRef(theme)
  themeRef.current = theme

  const [localHoveredTarget, setLocalHoveredTarget] = useState<Semantic3DTarget | null>(null)
  const externalHoveredResonatorIdx =
    hoveredResonatorIdx !== undefined ? hoveredResonatorIdx : storeHoveredResonatorIdx
  const effectiveHoveredResonatorIdx =
    externalHoveredResonatorIdx ??
    (localHoveredTarget?.kind === 'resonator' ? localHoveredTarget.index : null)
  const effectiveHoveredCouplingPair =
    hoveredCouplingPair ??
    (localHoveredTarget?.kind === 'coupling' ? localHoveredTarget.pair : null)
  const effectiveHoveredPortIdx =
    localHoveredTarget?.kind === 'port' ? localHoveredTarget.index : null

  const externalHoveredResRef = useRef<number | null>(externalHoveredResonatorIdx ?? null)
  const externalHoveredCoupRef = useRef<[number, number] | null>(hoveredCouplingPair ?? null)
  externalHoveredResRef.current = externalHoveredResonatorIdx ?? null
  externalHoveredCoupRef.current = hoveredCouplingPair ?? null

  const effectiveHoveredResRef = useRef<number | null>(effectiveHoveredResonatorIdx ?? null)
  const effectiveHoveredCoupRef = useRef<[number, number] | null>(effectiveHoveredCouplingPair)
  const effectiveHoveredPortRef = useRef<number | null>(effectiveHoveredPortIdx)
  effectiveHoveredResRef.current = effectiveHoveredResonatorIdx ?? null
  effectiveHoveredCoupRef.current = effectiveHoveredCouplingPair
  effectiveHoveredPortRef.current = effectiveHoveredPortIdx

  const hasHoveredResPropRef = useRef(hoveredResonatorIdx !== undefined)
  hasHoveredResPropRef.current = hoveredResonatorIdx !== undefined
  const onHoverResonatorRef = useRef(onHoverResonator)
  onHoverResonatorRef.current = onHoverResonator
  const onHoverCouplingPairRef = useRef(onHoverCouplingPair)
  onHoverCouplingPairRef.current = onHoverCouplingPair
  const onPickTargetRef = useRef(onPickTarget)
  onPickTargetRef.current = onPickTarget
  const storeSetHoveredResRef = useRef(storeSetHoveredResonatorIdx)
  storeSetHoveredResRef.current = storeSetHoveredResonatorIdx
  const liveScrewDepthsRef = useRef(liveScrewDepthsMm)
  liveScrewDepthsRef.current = liveScrewDepthsMm
  const liveIrisScrewDepthsRef = useRef(liveIrisScrewDepthsMm)
  liveIrisScrewDepthsRef.current = liveIrisScrewDepthsMm

  const [activePreset, setActivePreset] = useState<CameraPreset>('iso')
  const [cutaway, setCutaway] = useState<boolean>(true)
  const [wireframe, setWireframe] = useState<boolean>(false)
  const [hudVisible, setHudVisible] = useState<boolean>(true)
  const [viewportSize, setViewportSize] = useState<{ width: number; height: number }>({
    width: 640,
    height: 360,
  })
  const [webglError, setWebglError] = useState<string | null>(null)
  const [pickedPart, setPickedPart] = useState<{
    id: string
    name: string
    category: string
    material: string
    dimsMm: [number, number, number]
  } | null>(null)

  const hasCutawayParts = useMemo(
    () => Boolean(sceneData?.parts.some((p) => p.cutaway_hide)),
    [sceneData],
  )

  // Default Cutaway ON for coaxial cavity models & auto-enable when hasCutawayParts transitions false -> true
  const prevKindRef = useRef<string | null>(null)
  const prevHasCutawayRef = useRef<boolean>(false)
  useEffect(() => {
    if (!sceneData) {
      prevHasCutawayRef.current = false
      return
    }
    const kindChanged = prevKindRef.current !== sceneData.filter_kind
    const gainedCutaway = !prevHasCutawayRef.current && hasCutawayParts
    prevKindRef.current = sceneData.filter_kind
    prevHasCutawayRef.current = hasCutawayParts
    if (kindChanged) {
      setCutaway(sceneData.filter_kind === 'coaxial_cavity' || hasCutawayParts)
    } else if (gainedCutaway) {
      setCutaway(true)
    }
  }, [sceneData, hasCutawayParts])

  // Initialize Three.js WebGL viewport, studio lighting, OrbitControls, ResizeObserver, and render loop
  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
      })
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : 'WebGL 初始化失败')
      return
    }

    setWebglError(null)
    const initW = Math.max(container.clientWidth, 1)
    const initH = Math.max(container.clientHeight, 1)
    setViewportSize((prev) =>
      prev.width === initW && prev.height === initH ? prev : { width: initW, height: initH },
    )
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5))
    renderer.setSize(initW, initH)
    const initThemeCfg = getThreeStudioTheme(themeRef.current)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = initThemeCfg.exposure
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    container.appendChild(renderer.domElement)

    const scene = new THREE.Scene()
    const initBg = createStudioBackground(themeRef.current, container)
    scene.background = initBg

    const pmrem = new THREE.PMREMGenerator(renderer)
    const roomEnv = new RoomEnvironment()
    const envTarget = pmrem.fromScene(roomEnv, 0.04)
    scene.environment = envTarget.texture
    scene.environmentIntensity = initThemeCfg.envIntensity
    disposeObjectTree(roomEnv)
    pmrem.dispose()

    // Z-up CAD camera convention (XY horizontal layout plane, +Z vertical height)
    const camera = new THREE.PerspectiveCamera(40, initW / initH, 0.05, 5000)
    camera.up.set(0, 0, 1)
    camera.position.set(80, -95, 70)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.screenSpacePanning = true
    controls.minPolarAngle = 0.001
    controls.maxPolarAngle = Math.PI - 0.001

    // 3-point studio lighting + ambient hemisphere fill
    const hemiLight = new THREE.HemisphereLight(
      initThemeCfg.hemiSky,
      initThemeCfg.hemiGround,
      initThemeCfg.hemiIntensity,
    )
    hemiLight.position.set(0, 0, 200)
    scene.add(hemiLight)

    const keyLight = new THREE.DirectionalLight('#ffffff', 1.65)
    keyLight.position.set(120, -140, 180)
    scene.add(keyLight)

    const fillLight = new THREE.DirectionalLight('#bae6fd', 0.85)
    fillLight.position.set(-140, -80, 110)
    scene.add(fillLight)

    const rimLight = new THREE.DirectionalLight('#fde68a', 0.65)
    rimLight.position.set(-60, 160, 90)
    scene.add(rimLight)

    const helperGroup = new THREE.Group()
    const modelGroup = new THREE.Group()
    scene.add(helperGroup)
    scene.add(modelGroup)

    let visLoop: ReturnType<typeof createVisibilityRenderLoop> | null = null

    const initAspect = initW / initH
    const runtime: ViewerRuntime = {
      renderer,
      scene,
      camera,
      controls,
      hemiLight,
      bgTexture: initBg instanceof THREE.Texture ? initBg : null,
      modelGroup,
      helperGroup,
      gridSpec: null,
      partHandles: [],
      pickedHandle: null,
      highlightMaterial: null,
      hoverMaterialPool: new Map(),
      bbox: null,
      prevFilterKind: null,
      prevOrder: null,
      prevTopologySig: null,
      prevDiag: null,
      activePreset: 'iso',
      userOrbited: false,
      prevAspect: initAspect,
      lastFitAspect: initAspect,
      requestRender: () => {
        visLoop?.requestRender()
      },
      disposables: [envTarget],
    }
    runtimeRef.current = runtime

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0]
      if (!entry) return
      if (entry.contentRect.width <= 0 || entry.contentRect.height <= 0) return
      const w = Math.max(Math.floor(entry.contentRect.width), 1)
      const h = Math.max(Math.floor(entry.contentRect.height), 1)
      setViewportSize((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }))
      const nextAspect = w / h
      const prevAspect = runtime.prevAspect
      camera.aspect = nextAspect
      camera.updateProjectionMatrix()
      renderer.setSize(w, h, false)

      if (runtime.bbox) {
        const crossedPortrait = (prevAspect >= 1) !== (nextAspect >= 1)
        const portraitChangedSignificantly =
          nextAspect < 1 &&
          Math.abs(nextAspect - runtime.lastFitAspect) / Math.max(runtime.lastFitAspect, 0.1) > 0.05
        if (!runtime.userOrbited) {
          if (crossedPortrait || portraitChangedSignificantly) {
            applyCameraPreset(camera, controls, runtime.bbox, runtime.activePreset)
            runtime.lastFitAspect = nextAspect
          }
        } else {
          const orbitScale = computePortraitOrbitScaleFactor(prevAspect, nextAspect)
          if (orbitScale !== null) {
            const offset = camera.position.clone().sub(controls.target)
            offset.multiplyScalar(orbitScale)
            camera.position.copy(controls.target).add(offset)
            controls.update()
            runtime.lastFitAspect = nextAspect
          }
        }
      }
      runtime.prevAspect = nextAspect
      runtime.requestRender()
    })
    resizeObserver.observe(container)

    // On-demand WebGL render loop: renders while orbiting/damping or on explicit invalidation,
    // dropping idle GPU usage to ~0% when viewing static 3D geometry.
    visLoop = createVisibilityRenderLoop({
      element: container,
      onDemand: true,
      onFrame: () => {
        const moved = controls.update()
        renderer.render(scene, camera)
        return moved
      },
    })

    const onControlsChange = () => {
      syncDynamicCameraNear(camera, controls, runtime.prevDiag ?? 20)
      visLoop?.requestRender()
    }
    const onControlsStart = () => {
      runtime.userOrbited = true
      visLoop?.requestRender()
    }
    controls.addEventListener('change', onControlsChange)
    controls.addEventListener('start', onControlsStart)

    // 3D Raycaster click-to-inspect part picking & throttled bidirectional hover raycast
    const raycaster = new THREE.Raycaster()
    const pointerNdc = new THREE.Vector2()
    let downX = 0
    let downY = 0
    let pointerDownActive = false
    let lastHoverRaycastMs = 0
    let lastPointerSemantic: Semantic3DTarget | null = null

    const emitHoverTarget = (target: Semantic3DTarget | null) => {
      if (semanticTargetsEqual(lastPointerSemantic, target)) return
      lastPointerSemantic = target
      setLocalHoveredTarget(target)
      const nextRes =
        externalHoveredResRef.current ??
        (target?.kind === 'resonator' ? target.index : null)
      const nextCoup =
        externalHoveredCoupRef.current ??
        (target?.kind === 'coupling' ? target.pair : null)
      const nextPort = target?.kind === 'port' ? target.index : null
      effectiveHoveredResRef.current = nextRes
      effectiveHoveredCoupRef.current = nextCoup
      effectiveHoveredPortRef.current = nextPort
      if (syncHoverHighlights(runtime, nextRes, nextCoup, nextPort)) {
        runtime.requestRender()
      }
      const emitRes =
        onHoverResonatorRef.current ??
        (!hasHoveredResPropRef.current ? storeSetHoveredResRef.current : undefined)
      if (target?.kind === 'resonator') {
        emitRes?.(target.index)
        onHoverCouplingPairRef.current?.(null)
      } else if (target?.kind === 'coupling') {
        emitRes?.(null)
        onHoverCouplingPairRef.current?.(target.pair)
      } else {
        emitRes?.(null)
        onHoverCouplingPairRef.current?.(null)
      }
    }

    const raycastVisibleHandle = (clientX: number, clientY: number): PartRenderHandle | undefined => {
      const rect = renderer.domElement.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return undefined
      pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1
      pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(pointerNdc, camera)
      const handleByMesh = new Map<THREE.Object3D, PartRenderHandle>()
      const visibleMeshes: THREE.Mesh[] = []
      for (const h of runtime.partHandles) {
        if (h.mesh.visible) {
          visibleMeshes.push(h.mesh)
          handleByMesh.set(h.mesh, h)
        }
      }
      if (visibleMeshes.length === 0) return undefined
      const hits = raycaster.intersectObjects(visibleMeshes, false)
      const orderedHandles: PartRenderHandle[] = []
      for (const hit of hits) {
        const matchedHandle = handleByMesh.get(hit.object)
        if (matchedHandle) {
          orderedHandles.push(matchedHandle)
        }
      }
      return selectPenetratingRaycastHandle(orderedHandles)
    }

    const onPointerDown = (ev: PointerEvent) => {
      if (ev.button !== 0) return
      pointerDownActive = true
      downX = ev.clientX
      downY = ev.clientY
    }

    const onPointerMove = (ev: PointerEvent) => {
      if (pointerDownActive || ev.buttons !== 0) return
      const now = performance.now()
      if (now - lastHoverRaycastMs < 32) return
      lastHoverRaycastMs = now
      const matched = raycastVisibleHandle(ev.clientX, ev.clientY)
      renderer.domElement.style.cursor = matched ? 'pointer' : ''
      emitHoverTarget(matched?.semanticTarget ?? null)
    }

    const onPointerLeave = () => {
      pointerDownActive = false
      renderer.domElement.style.cursor = ''
      emitHoverTarget(null)
    }

    const onPointerUp = (ev: PointerEvent) => {
      if (ev.button !== 0) return
      pointerDownActive = false
      if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 5) return
      const matched = raycastVisibleHandle(ev.clientX, ev.clientY)

      clearPickedHighlight(runtime)
      if (matched) {
        applyPickedHighlight(runtime, matched)
        setPickedPart({
          id: matched.part.id,
          name: matched.part.name || matched.part.id,
          category: matched.part.category,
          material: matched.part.material,
          dimsMm: computePartDimensionsMm(matched.positions),
        })
        onPickTargetRef.current?.(matched.semanticTarget)
      } else {
        setPickedPart(null)
        onPickTargetRef.current?.(null)
      }
      syncHoverHighlights(
        runtime,
        effectiveHoveredResRef.current,
        effectiveHoveredCoupRef.current,
        effectiveHoveredPortRef.current,
      )
      runtime.requestRender()
    }
    const onContextLost = (evt: Event) => {
      evt.preventDefault()
      setWebglError('GPU WebGL 上下文临时丢失（例如 HFSS 占用显存或系统休眠），正在等待自动恢复...')
    }
    const onContextRestored = () => {
      try {
        const w = Math.max(container.clientWidth, 1)
        const h = Math.max(container.clientHeight, 1)
        renderer.setSize(w, h, false)
        camera.aspect = w / h
        camera.updateProjectionMatrix()
        const nextPmrem = new THREE.PMREMGenerator(renderer)
        const nextRoom = new RoomEnvironment()
        const nextEnv = nextPmrem.fromScene(nextRoom, 0.04)
        disposeObjectTree(nextRoom)
        nextPmrem.dispose()
        for (const d of runtime.disposables) d.dispose()
        runtime.disposables = [nextEnv]
        scene.environment = nextEnv.texture
        if (runtime.bgTexture) runtime.bgTexture.dispose()
        const nextBg = createStudioBackground(themeRef.current, container)
        runtime.bgTexture = nextBg instanceof THREE.Texture ? nextBg : null
        scene.background = nextBg
        setWebglError(null)
        runtime.requestRender()
      } catch (err) {
        setWebglError(
          err instanceof Error ? `WebGL 上下文恢复失败: ${err.message}` : 'WebGL 上下文恢复失败',
        )
      }
    }
    renderer.domElement.addEventListener('webglcontextlost', onContextLost, false)
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored, false)
    renderer.domElement.addEventListener('pointerdown', onPointerDown)
    renderer.domElement.addEventListener('pointermove', onPointerMove)
    renderer.domElement.addEventListener('pointerleave', onPointerLeave)
    renderer.domElement.addEventListener('pointerup', onPointerUp)

    return () => {
      if (lastPointerSemantic !== null) {
        lastPointerSemantic = null
        onHoverResonatorRef.current?.(null)
        if (!hasHoveredResPropRef.current) {
          storeSetHoveredResRef.current(null)
        }
        onHoverCouplingPairRef.current?.(null)
      }
      controls.removeEventListener('change', onControlsChange)
      controls.removeEventListener('start', onControlsStart)
      visLoop?.dispose()
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost, false)
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored, false)
      renderer.domElement.removeEventListener('pointerdown', onPointerDown)
      renderer.domElement.removeEventListener('pointermove', onPointerMove)
      renderer.domElement.removeEventListener('pointerleave', onPointerLeave)
      renderer.domElement.removeEventListener('pointerup', onPointerUp)
      resizeObserver.disconnect()
      clearPickedHighlight(runtime)
      for (const h of runtime.partHandles) {
        h.mesh.material = h.sharedMaterial
      }
      disposeHoverMaterialPool(runtime)
      disposeObjectTree(modelGroup)
      disposeObjectTree(helperGroup)
      if (runtime.bgTexture) runtime.bgTexture.dispose()
      for (const item of runtime.disposables) item.dispose()
      controls.dispose()
      renderer.dispose()
      renderer.forceContextLoss?.()
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
      runtimeRef.current = null
    }
  }, [])

  // Smoothly update WebGL studio background, grid, hemisphere light & CAD edges on theme/surface toggle
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return
    const cfg = getThreeStudioTheme(theme)
    const nextBg = createStudioBackground(theme, mountRef.current)
    const prevTex = rt.bgTexture
    rt.scene.background = nextBg
    rt.bgTexture = nextBg instanceof THREE.Texture ? nextBg : null
    if (prevTex) prevTex.dispose()

    rt.renderer.toneMappingExposure = cfg.exposure
    rt.scene.environmentIntensity = cfg.envIntensity
    rt.hemiLight.color.set(cfg.hemiSky)
    rt.hemiLight.groundColor.set(cfg.hemiGround)
    rt.hemiLight.intensity = cfg.hemiIntensity

    if (rt.gridSpec) {
      disposeObjectTree(rt.helperGroup)
      const grid = new THREE.GridHelper(
        rt.gridSpec.span,
        rt.gridSpec.divisions,
        cfg.gridMajor,
        cfg.gridMinor,
      )
      grid.rotation.x = Math.PI / 2
      grid.position.set(...rt.gridSpec.pos)
      rt.helperGroup.add(grid)
    }

    const updatedMats = new Set<THREE.MeshStandardMaterial>()
    const updatedEdgeMats = new Set<THREE.LineBasicMaterial>()
    for (const h of rt.partHandles) {
      if (!updatedMats.has(h.sharedMaterial)) {
        updatedMats.add(h.sharedMaterial)
        applyThemeMaterialColor(h.sharedMaterial, theme)
      }
      if (h.mesh.material !== h.sharedMaterial && !updatedMats.has(h.mesh.material)) {
        updatedMats.add(h.mesh.material)
        applyThemeMaterialColor(h.mesh.material, theme)
      }
      if (!updatedEdgeMats.has(h.edges.material)) {
        updatedEdgeMats.add(h.edges.material)
        const targetEdgeColor = isPcbSubstratePart(h.part)
          ? cfg.substrateEdgeColor
          : isWhiteDielectricEdgePart(h.part)
            ? cfg.dielectricEdgeColor
            : cfg.edgeColor
        h.edges.material.color.set(targetEdgeColor)
        h.edges.material.opacity = cfg.edgeOpacity
        h.edges.material.needsUpdate = true
      }
    }
    for (const hovMat of rt.hoverMaterialPool.values()) {
      if (!updatedMats.has(hovMat)) {
        updatedMats.add(hovMat)
        applyThemeMaterialColor(hovMat, theme)
      }
    }
    rt.requestRender()
  }, [theme, uiSurface])

  // Rebuild BufferGeometry meshes & floor grid whenever sceneData updates,
  // preserving camera orbit & re-binding pickedPart when filter_kind, order & scale stay coherent.
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return

    const prevPickedId = rt.pickedHandle?.part.id ?? null
    clearPickedHighlight(rt)
    for (const h of rt.partHandles) {
      h.mesh.material = h.sharedMaterial
    }
    disposeHoverMaterialPool(rt)
    disposeObjectTree(rt.modelGroup)
    disposeObjectTree(rt.helperGroup)
    rt.partHandles = []

    if (!sceneData || sceneData.parts.length === 0) {
      rt.bbox = null
      rt.prevFilterKind = null
      rt.prevOrder = null
      rt.prevTopologySig = null
      rt.prevDiag = null
      setPickedPart(null)
      setLocalHoveredTarget(null)
      rt.requestRender()
      return
    }

    const bbox = sceneData.bounding_box_mm
    const [x0, y0, z0] = bbox.min
    const [x1, y1] = bbox.max
    const [dx, dy, dz] = bbox.size
    const diag = Math.max(Math.hypot(dx, dy, dz), 0.5)
    const cx = 0.5 * (x0 + x1)
    const cy = 0.5 * (y0 + y1)
    const maxPlanar = Math.max(dx, dy, 20)
    const gridSpan = Math.ceil((maxPlanar * 1.9) / 10) * 10
    const gridDivisions = Math.min(48, Math.max(12, Math.round(gridSpan / 5)))

    const cfg = getThreeStudioTheme(themeRef.current)
    const gridPos: [number, number, number] = [cx, cy, z0 - Math.max(0.05, dz * 0.012)]
    rt.gridSpec = { span: gridSpan, divisions: gridDivisions, pos: gridPos }
    const grid = new THREE.GridHelper(gridSpan, gridDivisions, cfg.gridMajor, cfg.gridMinor)
    grid.rotation.x = Math.PI / 2
    grid.position.set(...gridPos)
    rt.helperGroup.add(grid)

    const parseCtx = resolveParseContext(sceneData)
    const metaViaCount =
      typeof sceneData.metadata?.via_count === 'number' &&
      Number.isFinite(sceneData.metadata.via_count)
        ? sceneData.metadata.via_count
        : 0
    let partViaCount = 0
    for (const p of sceneData.parts) {
      if (p.category === 'via') partViaCount += 1
    }
    const skipViaEdgesGlobal = metaViaCount > 100 || partViaCount > 100

    const materialPool = new Map<string, THREE.MeshStandardMaterial>()
    const defaultEdgeMat = new THREE.LineBasicMaterial({
      color: cfg.edgeColor,
      transparent: true,
      opacity: cfg.edgeOpacity,
    })
    let usedDefaultEdgeMat = false
    let substrateEdgeMat: THREE.LineBasicMaterial | null = null
    let dielectricEdgeMat: THREE.LineBasicMaterial | null = null

    for (const part of sceneData.parts) {
      const { positions, normals, indices } = decodeMeshPartBuffers(part)
      if (positions.length < 9 || indices.length < 3) continue

      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
      if (normals.length === positions.length) {
        geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3))
      } else {
        geometry.computeVertexNormals()
      }
      geometry.setIndex(new THREE.BufferAttribute(indices, 1))
      geometry.computeBoundingSphere()

      const effOpacity = resolveEffectivePartOpacity(part)
      const poolKey = partMaterialPoolKey(part, wireframe)
      let material = materialPool.get(poolKey)
      if (!material) {
        material = createPartMaterial(part, wireframe, themeRef.current)
        materialPool.set(poolKey, material)
      }
      const mesh = new THREE.Mesh(geometry, material)
      mesh.name = part.id
      mesh.renderOrder = resolvePartRenderOrder(effOpacity)

      const skipViaEdges =
        part.category === 'via' && (skipViaEdgesGlobal || indices.length / 3 > 2400)
      const edgeGeom = skipViaEdges
        ? (new THREE.BufferGeometry() as unknown as THREE.EdgesGeometry)
        : new THREE.EdgesGeometry(geometry, 36)
      let edgeMat: THREE.LineBasicMaterial
      if (isPcbSubstratePart(part)) {
        if (!substrateEdgeMat) {
          substrateEdgeMat = new THREE.LineBasicMaterial({
            color: cfg.substrateEdgeColor,
            transparent: true,
            opacity: cfg.edgeOpacity,
          })
        }
        edgeMat = substrateEdgeMat
      } else if (isWhiteDielectricEdgePart(part)) {
        if (!dielectricEdgeMat) {
          dielectricEdgeMat = new THREE.LineBasicMaterial({
            color: cfg.dielectricEdgeColor,
            transparent: true,
            opacity: cfg.edgeOpacity,
          })
        }
        edgeMat = dielectricEdgeMat
      } else {
        edgeMat = defaultEdgeMat
        usedDefaultEdgeMat = true
      }
      const edges = new THREE.LineSegments(edgeGeom, edgeMat)
      edges.renderOrder = 5

      const hiddenByCutaway = cutaway && part.cutaway_hide
      const hasEdges = !skipViaEdges && (edgeGeom.attributes.position?.count ?? 0) > 0
      mesh.visible = !hiddenByCutaway
      edges.visible = !hiddenByCutaway && !wireframe && hasEdges

      const baseEdgePositions =
        isSplitBarrelScrewPart(part.id) &&
        edgeGeom.attributes.position?.array instanceof Float32Array
          ? new Float32Array(edgeGeom.attributes.position.array)
          : undefined

      rt.modelGroup.add(mesh)
      rt.modelGroup.add(edges)
      rt.partHandles.push({
        part,
        positions,
        baseEdgePositions,
        appliedScrewDelta: 0,
        mesh,
        sharedMaterial: material,
        edges,
        semanticTarget: parsePartIdSemantics(part.id, parseCtx),
        screwBinding: parseScrewPartBinding(part.id, parseCtx),
      })
    }
    if (!usedDefaultEdgeMat) {
      defaultEdgeMat.dispose()
    }

    // Re-bind previously picked part by part.id across live updates if still present & visible
    if (prevPickedId) {
      const rebound = rt.partHandles.find(
        (h) => h.part.id === prevPickedId && !(cutaway && h.part.cutaway_hide),
      )
      if (rebound) {
        applyPickedHighlight(rt, rebound)
        setPickedPart({
          id: rebound.part.id,
          name: rebound.part.name || rebound.part.id,
          category: rebound.part.category,
          material: rebound.part.material,
          dimsMm: computePartDimensionsMm(rebound.positions),
        })
      } else {
        setPickedPart(null)
      }
    } else {
      setPickedPart(null)
    }

    // Apply in-place hover highlights & 60fps live screw offsets immediately on freshly built scene
    syncHoverHighlights(
      rt,
      effectiveHoveredResRef.current,
      effectiveHoveredCoupRef.current,
      effectiveHoveredPortRef.current,
    )
    syncLiveScrewTranslations(
      rt,
      sceneData.metadata,
      liveScrewDepthsRef.current,
      liveIrisScrewDepthsRef.current,
    )

    // Preserve camera position, orbit target & userOrbited when topology/layout/shape signature & scale stay coherent
    const nextTopologySig = computeSceneTopologySignature(sceneData)
    const diagRatio =
      rt.prevDiag !== null && rt.prevDiag > 1e-3 ? diag / rt.prevDiag : 0
    const preserveCamera =
      rt.prevTopologySig === nextTopologySig &&
      diagRatio >= 0.4 &&
      diagRatio <= 2.5

    rt.bbox = bbox
    rt.prevFilterKind = sceneData.filter_kind
    rt.prevOrder = sceneData.order
    rt.prevTopologySig = nextTopologySig
    rt.prevDiag = diag
    rt.controls.minDistance = Math.max(0.15, diag * 0.02)
    rt.camera.near = Math.max(0.005, diag * 0.002)
    rt.camera.far = Math.max(1000, diag * 30)
    rt.camera.updateProjectionMatrix()

    if (!preserveCamera) {
      const defaultPreset: CameraPreset = 'iso'
      setActivePreset(defaultPreset)
      rt.activePreset = defaultPreset
      rt.userOrbited = false
      rt.lastFitAspect = rt.camera.aspect
      applyCameraPreset(rt.camera, rt.controls, bbox, defaultPreset)
    } else {
      syncDynamicCameraNear(rt.camera, rt.controls, diag)
    }

    rt.requestRender()
    // Apply initial cutaway/wireframe visibility via current state values; dynamic toggles handled below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneData])

  // Non-destructive in-place secondary emissive highlight (#f59e0b) for hovered resonator / coupling pair / port
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt || rt.partHandles.length === 0) return
    if (
      syncHoverHighlights(
        rt,
        effectiveHoveredResonatorIdx,
        effectiveHoveredCouplingPair,
        effectiveHoveredPortIdx,
      )
    ) {
      rt.requestRender()
    }
  }, [effectiveHoveredResonatorIdx, effectiveHoveredCouplingPair, effectiveHoveredPortIdx])

  // 60fps client-side Z-translation for live tuning & iris coupling screw sliders without backend roundtrip
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt || rt.partHandles.length === 0) return
    if (
      syncLiveScrewTranslations(
        rt,
        sceneData?.metadata,
        liveScrewDepthsMm,
        liveIrisScrewDepthsMm,
      )
    ) {
      rt.requestRender()
    }
  }, [sceneData, liveScrewDepthsMm, liveIrisScrewDepthsMm])

  // Synchronize cutaway & wireframe toggles without rebuilding geometries
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return
    if (rt.pickedHandle && cutaway && rt.pickedHandle.part.cutaway_hide) {
      clearPickedHighlight(rt)
      setPickedPart(null)
      onPickTargetRef.current?.(null)
    }
    const updatedMats = new Set<THREE.MeshStandardMaterial>()
    for (const handle of rt.partHandles) {
      const hidePart = cutaway && handle.part.cutaway_hide
      handle.mesh.visible = !hidePart
      if (!updatedMats.has(handle.sharedMaterial)) {
        updatedMats.add(handle.sharedMaterial)
        handle.sharedMaterial.wireframe = wireframe
        handle.sharedMaterial.needsUpdate = true
      }
      if (
        handle.mesh.material !== handle.sharedMaterial &&
        !updatedMats.has(handle.mesh.material)
      ) {
        updatedMats.add(handle.mesh.material)
        handle.mesh.material.wireframe = wireframe
        handle.mesh.material.needsUpdate = true
      }
      const hasEdges = (handle.edges.geometry.attributes.position?.count ?? 0) > 0
      handle.edges.visible = !hidePart && !wireframe && hasEdges
    }
    for (const hovMat of rt.hoverMaterialPool.values()) {
      if (!updatedMats.has(hovMat)) {
        updatedMats.add(hovMat)
        hovMat.wireframe = wireframe
        hovMat.needsUpdate = true
      }
    }
    syncHoverHighlights(
      rt,
      effectiveHoveredResRef.current,
      effectiveHoveredCoupRef.current,
      effectiveHoveredPortRef.current,
    )
    rt.requestRender()
  }, [cutaway, wireframe])

  const handleSelectPreset = useCallback(
    (preset: CameraPreset) => {
      setActivePreset(preset)
      const rt = runtimeRef.current
      if (!rt || !sceneData) return
      rt.bbox = sceneData.bounding_box_mm
      rt.activePreset = preset
      rt.userOrbited = false
      rt.lastFitAspect = rt.camera.aspect
      applyCameraPreset(rt.camera, rt.controls, sceneData.bounding_box_mm, preset)
      rt.requestRender()
    },
    [sceneData],
  )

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
    <div
      className={`relative w-full h-full min-h-[200px] overflow-hidden rounded-lg border select-none ${className}`}
      style={{
        borderColor: 'var(--ln)',
        background: 'radial-gradient(circle at 50% 42%, var(--vp3d-bg-top), var(--vp3d-bg-bot))',
      }}
    >
      <div ref={mountRef} className="w-full h-full" />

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
                    onClick={() => handleSelectPreset(preset.id)}
                    className={`rf-3d-hud-btn ${activePreset === preset.id ? 'on' : ''}`}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <div className="rf-3d-hud inline-flex items-center gap-1 rounded-md p-1 pointer-events-auto">
                <button
                  type="button"
                  disabled={!hasCutawayParts}
                  onClick={() => setCutaway((prev) => !prev)}
                  title={cutawayCopy.title}
                  className={`rf-3d-hud-btn inline-flex items-center gap-1 ${
                    !hasCutawayParts ? 'opacity-40 cursor-not-allowed' : cutaway ? 'warn-on' : ''
                  }`}
                >
                  {cutaway ? <EyeOff className="w-3 h-3" /> : <Eye className="w-3 h-3" />}
                  {isCompact ? '剖切' : cutawayCopy.label}
                </button>

                <button
                  type="button"
                  onClick={() => setWireframe((prev) => !prev)}
                  title="切换网格线框渲染模式"
                  className={`rf-3d-hud-btn inline-flex items-center gap-1 ${wireframe ? 'on' : ''}`}
                >
                  <Grid3x3 className="w-3 h-3" />
                  {!isCompact && '线框'}
                </button>

                <button
                  type="button"
                  onClick={() => setHudVisible(false)}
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
                onClick={() => setHudVisible(true)}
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

      {/* Bottom Engineering HUD Badge + Picked Part Inspector (.rf-3d-hud) */}
      {sceneData && !webglError && hudVisible && (
        <div
          className={`absolute ${isCompact ? 'bottom-1.5 left-1.5 right-1.5 gap-1 text-[10px]' : 'bottom-2.5 left-2.5 right-2.5 gap-1.5 text-[11px]'} flex flex-col pointer-events-none font-mono tabular-nums`}
        >
          {pickedPart && (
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
                    {pickedPart.dimsMm[0].toFixed(2)} × {pickedPart.dimsMm[1].toFixed(2)} × {pickedPart.dimsMm[2].toFixed(2)} mm
                  </span>
                </>
              )}
              <button
                type="button"
                onClick={() => {
                  const rt = runtimeRef.current
                  if (rt) {
                    clearPickedHighlight(rt)
                    syncHoverHighlights(
                      rt,
                      effectiveHoveredResRef.current,
                      effectiveHoveredCoupRef.current,
                      effectiveHoveredPortRef.current,
                    )
                    rt.requestRender()
                  }
                  setPickedPart(null)
                  onPickTargetRef.current?.(null)
                }}
                className="rf-3d-hud-btn p-0.5 shrink-0"
                title="取消选中零件"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          )}
          <div className={`flex ${isCompact ? 'flex-nowrap gap-1.5' : 'flex-wrap gap-2'} items-center justify-between min-w-0`}>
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
                  <span className="rf-3d-hud-muted">{sceneData.total_triangles.toLocaleString()} 三角面</span>
                </>
              )}
            </div>

            <div
              title={sceneData.watertight ? '模型水密检查通过 (Watertight)' : '模型存在非流形边 (Non-manifold)'}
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
        </div>
      )}
    </div>
  )
}

export default Filter3DViewer
