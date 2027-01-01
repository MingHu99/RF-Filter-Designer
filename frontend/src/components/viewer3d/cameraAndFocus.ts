import * as THREE from 'three'
import type { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { type Semantic3DTarget, semanticTargetsEqual } from '../../lib/partIdSemantics'
import { resolveEffectivePartOpacity } from './materials'
import type {
  CameraPreset,
  Filter3DBoundingBox,
  Filter3DMeshPart,
  Filter3DSceneData,
  FocusCameraPlacement,
  FocusCameraPlacementInput,
  MatchedTargetCluster,
  PartRenderHandle,
  SemanticPartClusterCandidate,
  ShellDisplayMode,
  ViewerRuntime,
} from './types'

export function selectPenetratingRaycastHandle<
  T extends { part: Filter3DMeshPart; semanticTarget: Semantic3DTarget | null },
>(orderedHits: readonly T[], shellMode: ShellDisplayMode = 'cutaway'): T | undefined {
  if (orderedHits.length === 0) return undefined
  for (const h of orderedHits) {
    const effOpacity = resolveEffectivePartOpacity(h.part)
    if (effOpacity < 0.5 && h.semanticTarget === null) {
      continue
    }
    if (shellMode === 'ghost' && h.part.cutaway_hide && h.semanticTarget === null) {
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
  if (
    !Number.isFinite(prevAspect) ||
    !Number.isFinite(nextAspect) ||
    prevAspect <= 0 ||
    nextAspect <= 0
  ) {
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
  if (kind === 'siw_cavity') {
    return {
      label: '剖切顶铜',
      title: '切换 SIW 顶层铜箔封闭、半透或剖切显示以观察内部金属化过孔围栏',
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

export function computeMatchedTargetCluster(
  candidates: readonly SemanticPartClusterCandidate[],
  focusTarget: Semantic3DTarget | null | undefined,
  hasCutawayParts = false,
): MatchedTargetCluster | null {
  if (!focusTarget || candidates.length === 0) return null

  const matched: SemanticPartClusterCandidate[] = []
  let minX = Infinity
  let minY = Infinity
  let minZ = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  let maxZ = -Infinity
  let validVertexCount = 0

  for (const c of candidates) {
    if (!semanticTargetsEqual(c.semanticTarget, focusTarget)) continue
    matched.push(c)
    const pos = c.positions
    const dz = typeof c.zOffsetMm === 'number' && Number.isFinite(c.zOffsetMm) ? c.zOffsetMm : 0
    for (let i = 0; i + 2 < pos.length; i += 3) {
      const x = pos[i]
      const y = pos[i + 1]
      const z = pos[i + 2] + dz
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue
      if (x < minX) minX = x
      if (y < minY) minY = y
      if (z < minZ) minZ = z
      if (x > maxX) maxX = x
      if (y > maxY) maxY = y
      if (z > maxZ) maxZ = z
      validVertexCount += 1
    }
  }

  if (matched.length === 0 || validVertexCount === 0) {
    return null
  }

  const size: [number, number, number] = [
    Math.max(0, maxX - minX),
    Math.max(0, maxY - minY),
    Math.max(0, maxZ - minZ),
  ]
  const center: [number, number, number] = [
    0.5 * (minX + maxX),
    0.5 * (minY + maxY),
    0.5 * (minZ + maxZ),
  ]
  const isInteriorTarget =
    focusTarget.kind === 'resonator' ||
    focusTarget.kind === 'coupling' ||
    focusTarget.kind === 'port'
  const allHiddenByCutaway = matched.every((c) => Boolean(c.cutaway_hide))
  const requiresCutaway = Boolean(hasCutawayParts && isInteriorTarget && !allHiddenByCutaway)

  return {
    matchedPartIds: matched.map((c) => c.id),
    matchedCount: matched.length,
    bbox: {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      size,
    },
    center,
    requiresCutaway,
  }
}

export function resolveMatchedTargetClusterWithFallback(
  candidates: readonly SemanticPartClusterCandidate[],
  target: Semantic3DTarget,
  hasCutawayParts: boolean,
): MatchedTargetCluster | null {
  const direct = computeMatchedTargetCluster(candidates, target, hasCutawayParts)
  if (direct || target.kind !== 'coupling') return direct

  // Fallback camera anchor for open-channel / planar air-gap couplings where no dedicated iris solid exists
  const resA = computeMatchedTargetCluster(
    candidates,
    { kind: 'resonator', index: target.pair[0] },
    hasCutawayParts,
  )
  const resB = computeMatchedTargetCluster(
    candidates,
    { kind: 'resonator', index: target.pair[1] },
    hasCutawayParts,
  )
  if (!resA && !resB) return null

  const boxes = [resA?.bbox, resB?.bbox].filter(
    (b): b is Filter3DBoundingBox => b !== undefined,
  )
  const minX = Math.min(...boxes.map((b) => b.min[0]))
  const minY = Math.min(...boxes.map((b) => b.min[1]))
  const minZ = Math.min(...boxes.map((b) => b.min[2]))
  const maxX = Math.max(...boxes.map((b) => b.max[0]))
  const maxY = Math.max(...boxes.map((b) => b.max[1]))
  const maxZ = Math.max(...boxes.map((b) => b.max[2]))
  return {
    matchedPartIds: [],
    matchedCount: 0,
    bbox: {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      size: [maxX - minX, maxY - minY, maxZ - minZ],
    },
    center: [0.5 * (minX + maxX), 0.5 * (minY + maxY), 0.5 * (minZ + maxZ)],
    requiresCutaway: Boolean(hasCutawayParts),
  }
}

export function formatSemanticFocusLabel(
  target: Semantic3DTarget,
  matchedCount?: number,
  filterKind?: string,
): string {
  const countSuffix =
    typeof matchedCount === 'number' && matchedCount > 1 ? ` (${matchedCount} 部件)` : ''
  const kindNorm = filterKind ? filterKind.trim().toLowerCase() : ''
  const isPlanar = kindNorm.startsWith('microstrip_') || kindNorm === 'siw_cavity'
  let descriptor: string
  if (target.kind === 'resonator') {
    const noun = isPlanar ? '谐振器' : '谐振腔'
    descriptor = `R${target.index} ${noun}${countSuffix}`
  } else if (target.kind === 'coupling') {
    const lo = Math.min(target.pair[0], target.pair[1])
    const hi = Math.max(target.pair[0], target.pair[1])
    const isCross = hi - lo > 1
    const noun = isPlanar
      ? isCross
        ? '交叉耦合'
        : '耦合区'
      : isCross
        ? '交叉耦合'
        : '耦合窗'
    descriptor = `M${lo},${hi} ${noun}${countSuffix}`
  } else {
    descriptor = `Port ${target.index} 端口${countSuffix}`
  }
  // Never claim a linked 3D localization when the scene contains no matching part.
  if (typeof matchedCount === 'number' && matchedCount === 0) {
    return `未匹配到对应 3D 部件: ${descriptor}`
  }
  return `已联动定位: ${descriptor}`
}

const ISO_DIR_LEN = Math.hypot(0.62, -0.74, 0.56)
const CANONICAL_ISO_DIR: [number, number, number] = [
  0.62 / ISO_DIR_LEN,
  -0.74 / ISO_DIR_LEN,
  0.56 / ISO_DIR_LEN,
]
const PORT_POS_X_DIR_LEN = Math.hypot(-0.26, -0.83, 0.49)
const PORT_POS_X_DIR: [number, number, number] = [
  -0.26 / PORT_POS_X_DIR_LEN,
  -0.83 / PORT_POS_X_DIR_LEN,
  0.49 / PORT_POS_X_DIR_LEN,
]
const PORT_NEG_X_DIR_LEN = Math.hypot(0.26, -0.83, 0.49)
const PORT_NEG_X_DIR: [number, number, number] = [
  0.26 / PORT_NEG_X_DIR_LEN,
  -0.83 / PORT_NEG_X_DIR_LEN,
  0.49 / PORT_NEG_X_DIR_LEN,
]

export function computeFocusCameraPlacement(
  input: FocusCameraPlacementInput,
): FocusCameraPlacement {
  const {
    clusterBbox,
    sceneBbox,
    currentCameraPos,
    currentTarget,
    fovDeg,
    aspect,
    requiresCutaway = false,
    focusTarget = null,
  } = input

  const sceneCx = 0.5 * (sceneBbox.min[0] + sceneBbox.max[0])
  const sceneCy = 0.5 * (sceneBbox.min[1] + sceneBbox.max[1])
  const sceneCz = 0.5 * (sceneBbox.min[2] + sceneBbox.max[2])
  const rawTx = 0.5 * (clusterBbox.min[0] + clusterBbox.max[0])
  const rawTy = 0.5 * (clusterBbox.min[1] + clusterBbox.max[1])
  const rawTz = 0.5 * (clusterBbox.min[2] + clusterBbox.max[2])
  const target: [number, number, number] = [
    Number.isFinite(rawTx) ? rawTx : Number.isFinite(sceneCx) ? sceneCx : 0,
    Number.isFinite(rawTy) ? rawTy : Number.isFinite(sceneCy) ? sceneCy : 0,
    Number.isFinite(rawTz) ? rawTz : Number.isFinite(sceneCz) ? sceneCz : 0,
  ]

  const clusterDiagRaw = Math.hypot(
    clusterBbox.size[0],
    clusterBbox.size[1],
    clusterBbox.size[2],
  )
  const clusterDiag = Number.isFinite(clusterDiagRaw) ? Math.max(0, clusterDiagRaw) : 0
  const sceneDiagRaw = Math.hypot(sceneBbox.size[0], sceneBbox.size[1], sceneBbox.size[2])
  const sceneDiag =
    Number.isFinite(sceneDiagRaw) && sceneDiagRaw > 0.5 ? sceneDiagRaw : 20

  const rawDx = currentCameraPos[0] - currentTarget[0]
  const rawDy = currentCameraPos[1] - currentTarget[1]
  const rawDz = currentCameraPos[2] - currentTarget[2]
  const rawLen = Math.hypot(rawDx, rawDy, rawDz)

  let [ux, uy, uz] = CANONICAL_ISO_DIR
  if (Number.isFinite(rawLen) && rawLen > 1e-4) {
    ux = rawDx / rawLen
    uy = rawDy / rawLen
    uz = rawDz / rawLen
    if (requiresCutaway && (uz < 0.08 || (uz < 0.22 && uy > 0.25))) {
      ;[ux, uy, uz] = CANONICAL_ISO_DIR
    }
  }

  // When focusing a port on the +X end (e.g. Port 2), never approach from behind the opaque +X end wall!
  if (focusTarget?.kind === 'port') {
    const spanX = Number.isFinite(sceneBbox.size[0]) ? sceneBbox.size[0] : 0
    const spanY = Number.isFinite(sceneBbox.size[1]) ? sceneBbox.size[1] : 0
    if (spanX > 1e-3 && target[0] > sceneCx + 0.18 * spanX && ux > -0.08) {
      ;[ux, uy, uz] = PORT_POS_X_DIR
    } else if (spanX > 1e-3 && target[0] < sceneCx - 0.18 * spanX && ux < 0.08) {
      ;[ux, uy, uz] = PORT_NEG_X_DIR
    } else if (spanY > 1e-3 && target[1] > sceneCy + 0.18 * spanY && uz < 0.52) {
      const backLen = Math.hypot(ux, Math.min(uy, -0.58), 0.58)
      ux /= backLen
      uy = Math.min(uy, -0.58) / backLen
      uz = 0.58 / backLen
    }
  }

  const safeFov = Number.isFinite(fovDeg) && fovDeg > 1 && fovDeg < 179 ? fovDeg : 40
  const halfFovRad = THREE.MathUtils.degToRad(safeFov * 0.5)
  const safeAspect = Math.max(
    0.35,
    Math.min(1, Number.isFinite(aspect) && aspect > 0 ? aspect : 1),
  )
  const fullDist = (((sceneDiag * 0.5) / Math.tan(halfFovRad)) * 1.18) / safeAspect
  const effectiveSpan = Math.min(
    sceneDiag * 0.9,
    Math.max(clusterDiag * 2.1, sceneDiag * 0.4, 8),
  )
  const framedDist = (((effectiveSpan * 0.5) / Math.tan(halfFovRad)) * 1.18) / safeAspect

  // Slab ray-AABB exit check from `target` along `[ux, uy, uz]` so camera NEVER sits inside housing walls
  const unitDir: [number, number, number] = [ux, uy, uz]
  let tNear = -Infinity
  let tFar = Infinity
  let hitBox = true
  for (let k = 0; k < 3; k++) {
    const d = unitDir[k]
    const o = target[k]
    const bMin = sceneBbox.min[k]
    const bMax = sceneBbox.max[k]
    if (!Number.isFinite(bMin) || !Number.isFinite(bMax)) {
      hitBox = false
      break
    }
    if (Math.abs(d) > 1e-8) {
      const t1 = (bMin - o) / d
      const t2 = (bMax - o) / d
      tNear = Math.max(tNear, Math.min(t1, t2))
      tFar = Math.min(tFar, Math.max(t1, t2))
    } else if (o < bMin || o > bMax) {
      hitBox = false
    }
  }
  const tExit = hitBox && tFar > 0 && tNear <= tFar && Number.isFinite(tFar) ? tFar : 0
  const minExteriorDist = tExit + Math.max(sceneDiag * 0.16, clusterDiag * 0.65, 4)

  const cappedFramed = Math.min(framedDist, fullDist * 0.92)
  const distance = Math.max(cappedFramed, minExteriorDist, sceneDiag * 0.18, 2)

  return {
    target,
    position: [
      target[0] + ux * distance,
      target[1] + uy * distance,
      target[2] + uz * distance,
    ],
    distance,
  }
}

export function serializeSemanticTarget(target: Semantic3DTarget): string {
  if (target.kind === 'resonator') return `res:${target.index}`
  if (target.kind === 'port') return `port:${target.index}`
  const lo = Math.min(target.pair[0], target.pair[1])
  const hi = Math.max(target.pair[0], target.pair[1])
  return `coup:${lo}-${hi}`
}

export function syncRuntimeViewportResize(runtime: ViewerRuntime, w: number, h: number): void {
  const { camera, controls, renderer } = runtime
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
        applyFilter3DCameraPreset(camera, controls, runtime.bbox, runtime.activePreset)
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
}

export function raycastRuntimeVisibleHandle(
  runtime: ViewerRuntime,
  raycaster: THREE.Raycaster,
  pointerNdc: THREE.Vector2,
  clientX: number,
  clientY: number,
  shellMode: ShellDisplayMode,
): PartRenderHandle | undefined {
  const rect = runtime.renderer.domElement.getBoundingClientRect()
  if (rect.width <= 0 || rect.height <= 0) return undefined
  pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1
  pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointerNdc, runtime.camera)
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
    if (runtime.clipActive && runtime.clipPlane.distanceToPoint(hit.point) < -1e-4) {
      continue
    }
    const matchedHandle = handleByMesh.get(hit.object)
    if (matchedHandle) {
      orderedHandles.push(matchedHandle)
    }
  }
  return selectPenetratingRaycastHandle(orderedHandles, shellMode)
}

export interface FrameRuntimeSemanticTargetOptions {
  rt: ViewerRuntime
  sceneData: Filter3DSceneData
  target: Semantic3DTarget
  hasCutawayParts: boolean
  getShellMode: () => ShellDisplayMode
  applyAutoShellMode: (nextMode: ShellDisplayMode) => void
}

export function frameRuntimeSemanticTarget({
  rt,
  sceneData,
  target,
  hasCutawayParts,
  getShellMode,
  applyAutoShellMode,
}: FrameRuntimeSemanticTargetOptions): boolean {
  if (rt.partHandles.length === 0) return false

  const candidates: SemanticPartClusterCandidate[] = rt.partHandles.map((h) => {
    const posAttr = h.mesh.geometry.attributes.position as THREE.BufferAttribute | undefined
    return {
      id: h.part.id,
      cutaway_hide: h.part.cutaway_hide,
      semanticTarget: h.semanticTarget,
      positions:
        posAttr && posAttr.array instanceof Float32Array ? posAttr.array : h.positions,
      zOffsetMm: h.mesh.position.z,
    }
  })

  const cluster = resolveMatchedTargetClusterWithFallback(
    candidates,
    target,
    hasCutawayParts,
  )
  if (!cluster) return false

  const allMatchedHiddenInCutaway =
    cluster.matchedPartIds.length > 0 &&
    cluster.matchedPartIds.every((pid) =>
      Boolean(rt.partHandles.find((h) => h.part.id === pid)?.part.cutaway_hide),
    )
  if (allMatchedHiddenInCutaway && getShellMode() === 'cutaway') {
    applyAutoShellMode('ghost')
  } else if (cluster.requiresCutaway && getShellMode() === 'closed') {
    applyAutoShellMode('cutaway')
  }

  const placement = computeFocusCameraPlacement({
    clusterBbox: cluster.bbox,
    sceneBbox: sceneData.bounding_box_mm,
    currentCameraPos: [
      rt.camera.position.x,
      rt.camera.position.y,
      rt.camera.position.z,
    ],
    currentTarget: [rt.controls.target.x, rt.controls.target.y, rt.controls.target.z],
    fovDeg: rt.camera.fov,
    aspect: rt.camera.aspect,
    requiresCutaway: cluster.requiresCutaway || getShellMode() !== 'closed',
    focusTarget: target,
  })

  const toPos = new THREE.Vector3(...placement.position)
  const toTarget = new THREE.Vector3(...placement.target)
  if (
    !Number.isFinite(toPos.x) ||
    !Number.isFinite(toPos.y) ||
    !Number.isFinite(toPos.z) ||
    !Number.isFinite(toTarget.x) ||
    !Number.isFinite(toTarget.y) ||
    !Number.isFinite(toTarget.z) ||
    toPos.distanceTo(toTarget) <= 1e-3
  ) {
    return false
  }

  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches

  rt.userOrbited = true
  rt.userOrbitedSinceFocus = false
  if (prefersReducedMotion) {
    rt.cameraTween = null
    rt.camera.position.copy(toPos)
    rt.controls.target.copy(toTarget)
    syncDynamicCameraNear(rt.camera, rt.controls, rt.prevDiag ?? 20)
    rt.controls.update()
  } else {
    rt.cameraTween = {
      startMs: performance.now(),
      durationMs: 260,
      fromPos: rt.camera.position.clone(),
      toPos,
      fromTarget: rt.controls.target.clone(),
      toTarget,
    }
  }
  rt.requestRender()
  return true
}
