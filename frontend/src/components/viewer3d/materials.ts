import * as THREE from 'three'
import { decodeMeshPartBuffers } from '../../lib/meshBuffers'
import {
  isSplitBarrelScrewPart,
  matchesSemanticHover,
  type PartIdParseContext,
  parsePartIdSemantics,
  parseScrewPartBinding,
  type Semantic3DTarget,
  semanticTargetsEqual,
} from '../../lib/partIdSemantics'
import {
  applyThemeMaterialColor,
  createStudioBackground,
  getThreeStudioTheme,
} from '../../lib/threeTheme'
import type { UiTheme } from '../../store/useFilterStore'
import type {
  Filter3DBoundingBox,
  Filter3DMeshPart,
  Filter3DSceneData,
  PartRenderHandle,
  ShellDisplayMode,
  ViewerRuntime,
} from './types'

export const PART_CATEGORY_LABELS: Record<string, string> = {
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

export const PART_MATERIAL_LABELS: Record<string, string> = {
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

export function formatPartCategoryLabel(category: string): string {
  return PART_CATEGORY_LABELS[category.toLowerCase()] ?? category
}

export function formatPartMaterialLabel(material: string): string {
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

export function clearPickedHighlight(runtime: ViewerRuntime): void {
  if (runtime.pickedHandle) {
    runtime.pickedHandle.mesh.material = runtime.pickedHandle.sharedMaterial
    runtime.pickedHandle = null
  }
  if (runtime.highlightMaterial) {
    runtime.highlightMaterial.dispose()
    runtime.highlightMaterial = null
  }
}

export function applyPickedHighlight(runtime: ViewerRuntime, handle: PartRenderHandle): void {
  clearPickedHighlight(runtime)
  const hlMat = handle.sharedMaterial.clone()
  hlMat.emissive.set('#0284c7')
  hlMat.emissiveIntensity = 0.35
  hlMat.clippingPlanes = runtime.clipActive ? [runtime.clipPlane] : null
  handle.mesh.material = hlMat
  runtime.highlightMaterial = hlMat
  runtime.pickedHandle = handle
}

export function getHoverMaterial(
  runtime: ViewerRuntime,
  sharedMat: THREE.MeshStandardMaterial,
): THREE.MeshStandardMaterial {
  let hov = runtime.hoverMaterialPool.get(sharedMat)
  if (!hov) {
    hov = sharedMat.clone()
    hov.userData.baseColorHex = sharedMat.userData.baseColorHex
    hov.emissive.set('#f59e0b')
    hov.emissiveIntensity = 0.32
    hov.clippingPlanes = runtime.clipActive ? [runtime.clipPlane] : null
    runtime.hoverMaterialPool.set(sharedMat, hov)
  }
  return hov
}

export function disposeHoverMaterialPool(runtime: ViewerRuntime): void {
  for (const hov of runtime.hoverMaterialPool.values()) {
    hov.dispose()
  }
  runtime.hoverMaterialPool.clear()
}

export function getFocusMaterial(
  runtime: ViewerRuntime,
  sharedMat: THREE.MeshStandardMaterial,
): THREE.MeshStandardMaterial {
  let foc = runtime.focusMaterialPool.get(sharedMat)
  if (!foc) {
    foc = sharedMat.clone()
    foc.userData.baseColorHex = sharedMat.userData.baseColorHex
    foc.emissive.set('#06b6d4')
    foc.emissiveIntensity = 0.48
    foc.clippingPlanes = runtime.clipActive ? [runtime.clipPlane] : null
    runtime.focusMaterialPool.set(sharedMat, foc)
  }
  return foc
}

export function disposeFocusMaterialPool(runtime: ViewerRuntime): void {
  for (const foc of runtime.focusMaterialPool.values()) {
    foc.dispose()
  }
  runtime.focusMaterialPool.clear()
}

export function syncHoverHighlights(
  runtime: ViewerRuntime,
  hoveredResonatorIdx: number | null | undefined,
  hoveredCouplingPair: [number, number] | null | undefined,
  hoveredPortIdx?: number | null | undefined,
  focusTarget?: Semantic3DTarget | null | undefined,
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
    const shouldFocus = Boolean(
      focusTarget && semanticTargetsEqual(handle.semanticTarget, focusTarget),
    )
    const shouldHover =
      !shouldFocus &&
      matchesSemanticHover(
        handle.semanticTarget,
        hoveredResonatorIdx,
        hoveredCouplingPair,
        hoveredPortIdx,
      )
    const desiredMat = shouldFocus
      ? getFocusMaterial(runtime, handle.sharedMaterial)
      : shouldHover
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

export function isPcbSubstratePart(
  part: Pick<Filter3DMeshPart, 'id' | 'category' | 'material'>,
): boolean {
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

export function resolveEffectivePartOpacity(part: Filter3DMeshPart): number {
  const raw =
    typeof part.opacity === 'number' && Number.isFinite(part.opacity) && part.opacity > 0
      ? Math.min(1, part.opacity)
      : 1
  if (part.category === 'lid') {
    return raw < 0.98 ? raw : 0.34
  }
  return raw
}

export function resolvePartRenderOrder(effOpacity: number): number {
  if (effOpacity >= 0.98) return 1
  if (effOpacity >= 0.7) return 2
  if (effOpacity >= 0.4) return 3
  return 4
}

export function isDielectricOrNonMetal(
  cat: string,
  matKey: string,
): {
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

export function clearRuntimeSceneResources(runtime: ViewerRuntime): void {
  clearPickedHighlight(runtime)
  for (const h of runtime.partHandles) {
    h.mesh.material = h.sharedMaterial
  }
  disposeHoverMaterialPool(runtime)
  disposeFocusMaterialPool(runtime)
  disposeFilter3DObjectTree(runtime.modelGroup)
  disposeFilter3DObjectTree(runtime.helperGroup)
  disposeFilter3DObjectTree(runtime.sectionGroup)
  runtime.partHandles = []
}

export function partMaterialPoolKey(part: Filter3DMeshPart, wireframe: boolean): string {
  const matKey = part.material.toLowerCase().trim()
  const effOpacity = resolveEffectivePartOpacity(part)
  const op = Math.round(effOpacity * 1000)
  return `${part.category}|${matKey}|${part.color || '#94a3b8'}|${op}|${part.cutaway_hide ? 1 : 0}|${wireframe ? 1 : 0}`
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
  } else if (cat === 'bracket') {
    metalness = 0.88
    roughness = 0.2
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

  const baseSide = isTranslucent ? THREE.DoubleSide : THREE.FrontSide
  const mat = new THREE.MeshStandardMaterial({
    color: baseColor,
    metalness,
    roughness,
    transparent: isTranslucent,
    opacity: effOpacity,
    depthWrite: !isTranslucent,
    wireframe,
    side: baseSide,
    polygonOffset: isVia,
    polygonOffsetFactor: isVia ? -1 : 0,
    polygonOffsetUnits: isVia ? -1 : 0,
  })

  mat.userData.baseColorHex = baseColorHex
  mat.userData.baseOpacity = effOpacity
  mat.userData.baseMetalness = metalness
  mat.userData.baseRoughness = roughness
  mat.userData.baseSide = baseSide
  applyThemeMaterialColor(mat, theme)
  return mat
}

export function syncRuntimeThemeMaterials(
  rt: ViewerRuntime,
  theme: UiTheme,
  container: HTMLElement | null,
  shellMode: ShellDisplayMode,
): void {
  const cfg = getThreeStudioTheme(theme)
  const nextBg = createStudioBackground(theme, container)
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
    disposeFilter3DObjectTree(rt.helperGroup)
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
      h.edges.material.opacity =
        shellMode === 'ghost' && h.part.cutaway_hide
          ? Math.min(cfg.edgeOpacity, 0.22)
          : cfg.edgeOpacity
      h.edges.material.needsUpdate = true
    }
  }
  for (const hovMat of rt.hoverMaterialPool.values()) {
    if (!updatedMats.has(hovMat)) {
      updatedMats.add(hovMat)
      applyThemeMaterialColor(hovMat, theme)
    }
  }
  for (const focMat of rt.focusMaterialPool.values()) {
    if (!updatedMats.has(focMat)) {
      updatedMats.add(focMat)
      applyThemeMaterialColor(focMat, theme)
    }
  }
  rt.requestRender()
}

export function populateRuntimeSceneMeshes(
  rt: ViewerRuntime,
  sceneData: Filter3DSceneData,
  parseCtx: PartIdParseContext,
  theme: UiTheme,
  curShellMode: ShellDisplayMode,
  curWire: boolean,
): { bbox: Filter3DBoundingBox; diag: number } {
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

  const cfg = getThreeStudioTheme(theme)
  const gridPos: [number, number, number] = [cx, cy, z0 - Math.max(0.05, dz * 0.012)]
  rt.gridSpec = { span: gridSpan, divisions: gridDivisions, pos: gridPos }
  const grid = new THREE.GridHelper(gridSpan, gridDivisions, cfg.gridMajor, cfg.gridMinor)
  grid.rotation.x = Math.PI / 2
  grid.position.set(...gridPos)
  rt.helperGroup.add(grid)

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
  let cutawayDefaultEdgeMat: THREE.LineBasicMaterial | null = null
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
    const poolKey = partMaterialPoolKey(part, curWire)
    let material = materialPool.get(poolKey)
    if (!material) {
      material = createPartMaterial(part, curWire, theme)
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
    } else if (part.cutaway_hide) {
      if (!cutawayDefaultEdgeMat) {
        cutawayDefaultEdgeMat = new THREE.LineBasicMaterial({
          color: cfg.edgeColor,
          transparent: true,
          opacity: cfg.edgeOpacity,
        })
      }
      edgeMat = cutawayDefaultEdgeMat
    } else {
      edgeMat = defaultEdgeMat
      usedDefaultEdgeMat = true
    }
    const edges = new THREE.LineSegments(edgeGeom, edgeMat)
    edges.renderOrder = 5

    const hiddenByCutaway = curShellMode === 'cutaway' && part.cutaway_hide
    const hasEdges = !skipViaEdges && (edgeGeom.attributes.position?.count ?? 0) > 0
    mesh.visible = !hiddenByCutaway
    edges.visible = !hiddenByCutaway && !curWire && hasEdges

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

  return { bbox, diag }
}
