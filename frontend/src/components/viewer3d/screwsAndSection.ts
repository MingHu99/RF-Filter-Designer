import * as THREE from 'three'
import { decodeMeshPartBuffers } from '../../lib/meshBuffers'
import {
  isSplitBarrelScrewPart,
  type PartIdParseContext,
  parsePartIdSemantics,
} from '../../lib/partIdSemantics'
import { getThreeStudioTheme } from '../../lib/threeTheme'
import type { UiTheme } from '../../store/useFilterStore'
import {
  applyPickedHighlight,
  clearPickedHighlight,
  disposeFilter3DObjectTree,
  disposeFocusMaterialPool,
  disposeHoverMaterialPool,
  resolveEffectivePartOpacity,
  resolvePartRenderOrder,
} from './materials'
import type {
  Filter3DBoundingBox,
  Filter3DMeshPart,
  Filter3DSceneData,
  ScenePortSectionCenters,
  SectionClipAxis,
  ShellDisplayMode,
  ViewerRuntime,
} from './types'

export function resolveParseContext(sceneData: Filter3DSceneData): PartIdParseContext {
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

export function syncLiveScrewTranslations(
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

export function computeSectionClippingPlane(
  axis: 'x' | 'y' | 'z',
  positionMm: number,
  flip = false,
): { normal: [number, number, number]; constant: number } {
  const pos = Number.isFinite(positionMm) ? positionMm : 0
  // Default normals keep the half opposite the canonical Iso camera (+X, -Y, +Z) so cross-sections face the viewer!
  let nx = 0
  let ny = 0
  let nz = 0
  let constant = 0
  if (axis === 'x') {
    nx = -1
    constant = pos
  } else if (axis === 'y') {
    ny = 1
    constant = -pos
  } else {
    nz = -1
    constant = pos
  }
  if (flip) {
    nx = -nx
    ny = -ny
    nz = -nz
    constant = -constant
  }
  return {
    normal: [nx || 0, ny || 0, nz || 0],
    constant: constant || 0,
  }
}

export function computeScenePortSectionCenters(
  sceneData: Filter3DSceneData | null | undefined,
): ScenePortSectionCenters {
  const portFace =
    typeof sceneData?.metadata?.port_face === 'string'
      ? sceneData.metadata.port_face.trim().toLowerCase()
      : ''
  const preferredAxis: 'x' | 'y' | 'z' = portFace === 'side_wall' ? 'x' : 'y'
  if (!sceneData || !Array.isArray(sceneData.parts) || sceneData.parts.length === 0) {
    return { port1: null, port2: null, preferredAxis }
  }
  const parseCtx = resolveParseContext(sceneData)

  const computeCenterForPort = (portIndex: number): [number, number, number] | null => {
    const primaryParts: Filter3DMeshPart[] = []
    const fallbackParts: Filter3DMeshPart[] = []
    for (const part of sceneData.parts) {
      const sem = parsePartIdSemantics(part.id, parseCtx)
      if (!sem || sem.kind !== 'port' || sem.index !== portIndex) continue
      fallbackParts.push(part)
      const idLow = part.id.toLowerCase()
      if (!idLow.includes('tap_') && !idLow.includes('loop_bracket')) {
        primaryParts.push(part)
      }
    }
    const chosen = primaryParts.length > 0 ? primaryParts : fallbackParts
    if (chosen.length === 0) return null
    let minX = Infinity
    let minY = Infinity
    let minZ = Infinity
    let maxX = -Infinity
    let maxY = -Infinity
    let maxZ = -Infinity
    let count = 0
    for (const part of chosen) {
      const { positions } = decodeMeshPartBuffers(part)
      for (let i = 0; i + 2 < positions.length; i += 3) {
        const x = positions[i]
        const y = positions[i + 1]
        const z = positions[i + 2]
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue
        if (x < minX) minX = x
        if (y < minY) minY = y
        if (z < minZ) minZ = z
        if (x > maxX) maxX = x
        if (y > maxY) maxY = y
        if (z > maxZ) maxZ = z
        count += 1
      }
    }
    if (count === 0) return null
    return [0.5 * (minX + maxX), 0.5 * (minY + maxY), 0.5 * (minZ + maxZ)]
  }

  return {
    port1: computeCenterForPort(1),
    port2: computeCenterForPort(2),
    preferredAxis,
  }
}

export function rebuildSectionPlaneIndicator(
  sectionGroup: THREE.Group,
  bbox: Filter3DBoundingBox | null,
  axis: SectionClipAxis,
  posMm: number,
): void {
  disposeFilter3DObjectTree(sectionGroup)
  if (!bbox || axis === 'off') return

  const [x0, y0, z0] = bbox.min
  const [x1, y1, z1] = bbox.max
  const [dx, dy, dz] = bbox.size
  const padX = Math.max(0.4, dx * 0.045)
  const padY = Math.max(0.4, dy * 0.045)
  const padZ = Math.max(0.4, dz * 0.045)
  const lx = dx + 2 * padX
  const ly = dy + 2 * padY
  const lz = dz + 2 * padZ
  const cx = 0.5 * (x0 + x1)
  const cy = 0.5 * (y0 + y1)
  const cz = 0.5 * (z0 + z1)

  let w = lx
  let h = ly
  if (axis === 'x') {
    w = ly
    h = lz
  } else if (axis === 'y') {
    w = lx
    h = lz
  }

  const planeGeom = new THREE.PlaneGeometry(Math.max(0.2, w), Math.max(0.2, h))
  if (axis === 'x') {
    planeGeom.rotateZ(Math.PI * 0.5)
    planeGeom.rotateY(Math.PI * 0.5)
    planeGeom.translate(posMm, cy, cz)
  } else if (axis === 'y') {
    planeGeom.rotateX(Math.PI * 0.5)
    planeGeom.translate(cx, posMm, cz)
  } else {
    planeGeom.translate(cx, cy, posMm)
  }

  const fillMat = new THREE.MeshBasicMaterial({
    color: '#06b6d4',
    transparent: true,
    opacity: 0.075,
    depthWrite: false,
    side: THREE.DoubleSide,
  })
  const quad = new THREE.Mesh(planeGeom, fillMat)
  quad.renderOrder = 6

  const borderGeom = new THREE.EdgesGeometry(planeGeom)
  const borderMat = new THREE.LineBasicMaterial({
    color: '#06b6d4',
    transparent: true,
    opacity: 0.62,
  })
  const border = new THREE.LineSegments(borderGeom, borderMat)
  border.renderOrder = 7

  sectionGroup.add(quad)
  sectionGroup.add(border)
}

export function syncShellAndClippingState(
  runtime: ViewerRuntime,
  shellMode: ShellDisplayMode,
  wireframe: boolean,
  theme: UiTheme,
  sectionAxis: SectionClipAxis,
  sectionPosMm: number,
  sectionFlip: boolean,
): void {
  const cfg = getThreeStudioTheme(theme)
  const clipActive = sectionAxis !== 'off'
  runtime.clipActive = clipActive
  if (clipActive) {
    const { normal, constant } = computeSectionClippingPlane(sectionAxis, sectionPosMm, sectionFlip)
    runtime.clipPlane.normal.set(normal[0], normal[1], normal[2])
    runtime.clipPlane.constant = constant
  }
  rebuildSectionPlaneIndicator(runtime.sectionGroup, runtime.bbox, sectionAxis, sectionPosMm)

  const activePlanes = clipActive ? [runtime.clipPlane] : null
  const prevPicked = runtime.pickedHandle
  if (prevPicked && shellMode === 'cutaway' && prevPicked.part.cutaway_hide) {
    clearPickedHighlight(runtime)
  }

  disposeHoverMaterialPool(runtime)
  disposeFocusMaterialPool(runtime)

  const updatedSharedMats = new Set<THREE.MeshStandardMaterial>()
  const updatedEdgeMats = new Set<THREE.LineBasicMaterial>()

  for (const handle of runtime.partHandles) {
    const isCutawayPart = Boolean(handle.part.cutaway_hide)
    const isHousingShell = isCutawayPart || handle.part.category.toLowerCase() === 'lid'
    const hidePart = shellMode === 'cutaway' && isCutawayPart
    handle.mesh.visible = !hidePart

    const mat = handle.sharedMaterial
    if (!updatedSharedMats.has(mat)) {
      updatedSharedMats.add(mat)
      const baseOpacity =
        typeof mat.userData.baseOpacity === 'number'
          ? mat.userData.baseOpacity
          : resolveEffectivePartOpacity(handle.part)
      const baseMetalness =
        typeof mat.userData.baseMetalness === 'number' ? mat.userData.baseMetalness : mat.metalness
      const baseRoughness =
        typeof mat.userData.baseRoughness === 'number' ? mat.userData.baseRoughness : mat.roughness
      const baseSide: THREE.Side =
        (mat.userData.baseSide as THREE.Side | undefined) ??
        (baseOpacity < 0.98 ? THREE.DoubleSide : THREE.FrontSide)

      mat.wireframe = wireframe
      mat.clippingPlanes = activePlanes
      mat.clipShadows = clipActive

      if (shellMode === 'ghost' && isCutawayPart) {
        mat.transparent = true
        mat.opacity = 0.14
        mat.depthWrite = false
        mat.metalness = Math.min(baseMetalness, 0.14)
        mat.roughness = Math.max(baseRoughness, 0.52)
        mat.side = THREE.DoubleSide
      } else if (shellMode === 'closed' && isHousingShell) {
        mat.transparent = false
        mat.opacity = 1.0
        mat.depthWrite = true
        mat.metalness = baseMetalness
        mat.roughness = baseRoughness
        mat.side = clipActive ? THREE.DoubleSide : THREE.FrontSide
      } else {
        const isTrans = baseOpacity < 0.98
        mat.transparent = isTrans
        mat.opacity = baseOpacity
        mat.depthWrite = !isTrans
        mat.metalness = baseMetalness
        mat.roughness = baseRoughness
        mat.side = clipActive ? THREE.DoubleSide : baseSide
      }
      mat.needsUpdate = true
    }

    if (shellMode === 'ghost' && isCutawayPart) {
      handle.mesh.renderOrder = 4
    } else if (shellMode === 'closed' && isHousingShell) {
      handle.mesh.renderOrder = 1
    } else {
      const baseOp =
        typeof mat.userData.baseOpacity === 'number'
          ? mat.userData.baseOpacity
          : resolveEffectivePartOpacity(handle.part)
      handle.mesh.renderOrder = resolvePartRenderOrder(baseOp)
    }

    const edgeMat = handle.edges.material
    if (!updatedEdgeMats.has(edgeMat)) {
      updatedEdgeMats.add(edgeMat)
      edgeMat.clippingPlanes = activePlanes
      edgeMat.opacity =
        shellMode === 'ghost' && isCutawayPart ? Math.min(cfg.edgeOpacity, 0.22) : cfg.edgeOpacity
      edgeMat.needsUpdate = true
    }
    const hasEdges = (handle.edges.geometry.attributes.position?.count ?? 0) > 0
    handle.edges.visible = !hidePart && !wireframe && hasEdges
  }

  if (runtime.pickedHandle && runtime.pickedHandle.mesh.visible) {
    applyPickedHighlight(runtime, runtime.pickedHandle)
  }
}
