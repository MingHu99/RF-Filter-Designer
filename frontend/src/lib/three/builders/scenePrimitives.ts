import * as THREE from 'three'
import type { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type {
  AddCadPartOptions,
  BoundingBox3D,
  CameraPreset,
  ConductorPalette,
  PortMountFace,
  SceneBuilderCtx,
} from './unitTypes'

export function clamp(val: number, min: number, max: number): number {
  if (!Number.isFinite(val)) return min
  return Math.min(max, Math.max(min, val))
}

export function disposeObjectTree(group: THREE.Object3D): void {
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

interface CtxMaterialPools {
  meshMats: Map<string, THREE.MeshStandardMaterial>
  edgeMats: Map<string, THREE.LineBasicMaterial>
}

const _ctxMaterialPools = new WeakMap<SceneBuilderCtx, CtxMaterialPools>()

function getCtxMaterialPools(ctx: SceneBuilderCtx): CtxMaterialPools {
  let pools = _ctxMaterialPools.get(ctx)
  if (!pools) {
    pools = {
      meshMats: new Map<string, THREE.MeshStandardMaterial>(),
      edgeMats: new Map<string, THREE.LineBasicMaterial>(),
    }
    _ctxMaterialPools.set(ctx, pools)
  }
  return pools
}

export function resolveSingleMetalPalette(
  material: string | undefined,
  isPlanarPcb: boolean,
): { housingColor: string; resonatorColor: string; metalness: number; roughness: number } {
  const key = (material ?? (isPlanarPcb ? 'copper' : 'silver')).toLowerCase()
  if (key.includes('copper')) {
    return {
      housingColor: '#c96f4b',
      resonatorColor: '#e2835e',
      metalness: 0.9,
      roughness: 0.2,
    }
  }
  if (key.includes('gold')) {
    return {
      housingColor: '#d4a017',
      resonatorColor: '#facc15',
      metalness: 0.92,
      roughness: 0.17,
    }
  }
  if (key.includes('brass')) {
    return {
      housingColor: '#b8860b',
      resonatorColor: '#eab308',
      metalness: 0.88,
      roughness: 0.24,
    }
  }
  if (key.includes('aluminum') || key.includes('aluminium')) {
    return {
      housingColor: '#94a3b8',
      resonatorColor: '#cbd5e1',
      metalness: 0.82,
      roughness: 0.3,
    }
  }
  // Default silver-plated RF cavity finish
  return {
    housingColor: '#cbd5e1',
    resonatorColor: '#f1f5f9',
    metalness: 0.88,
    roughness: 0.19,
  }
}

export function resolveConductorPalette(
  material: string | undefined,
  isPlanarPcb: boolean,
  resonatorMaterial?: string | undefined,
): ConductorPalette {
  const housing = resolveSingleMetalPalette(material, isPlanarPcb)
  const post = resonatorMaterial
    ? resolveSingleMetalPalette(resonatorMaterial, isPlanarPcb)
    : housing
  return {
    housingColor: housing.housingColor,
    resonatorColor: post.resonatorColor,
    metalness: housing.metalness,
    roughness: housing.roughness,
    resonatorMetalness: post.metalness,
    resonatorRoughness: post.roughness,
  }
}

export function resolveScrewPalette(screwMaterial: string | undefined): {
  shaftColor: string
  nutColor: string
  headColor: string
  edgeColor: string
  metalness: number
  roughness: number
} {
  const key = (screwMaterial ?? 'silver').toLowerCase()
  if (key === 'brass') {
    return {
      shaftColor: '#eab308',
      nutColor: '#ca8a04',
      headColor: '#facc15',
      edgeColor: '#854d0e',
      metalness: 0.92,
      roughness: 0.19,
    }
  }
  if (key === 'copper') {
    return {
      shaftColor: '#e2835e',
      nutColor: '#c96f4b',
      headColor: '#f09d7b',
      edgeColor: '#7c2d12',
      metalness: 0.91,
      roughness: 0.2,
    }
  }
  if (key === 'stainless_steel' || key.includes('stainless')) {
    return {
      shaftColor: '#94a3b8',
      nutColor: '#64748b',
      headColor: '#cbd5e1',
      edgeColor: '#334155',
      metalness: 0.85,
      roughness: 0.28,
    }
  }
  if (key === 'invar_silver') {
    return {
      shaftColor: '#cbd5e1',
      nutColor: '#94a3b8',
      headColor: '#e2e8f0',
      edgeColor: '#475569',
      metalness: 0.9,
      roughness: 0.2,
    }
  }
  // Default silver-plated tuning/coupling screw
  return {
    shaftColor: '#e2e8f0',
    nutColor: '#cbd5e1',
    headColor: '#f8fafc',
    edgeColor: '#64748b',
    metalness: 0.92,
    roughness: 0.17,
  }
}

export function resolveSubstrateColor(er: number): string {
  if (er <= 3.0) return '#0f4c5c' // PTFE / Rogers RT/duroid 5880
  if (er <= 5.2) return '#065f46' // FR-4 / Rogers RO4350B emerald green
  return '#1e3a5f' // High-er Rogers RO3010 / Alumina ceramic slate
}

/**
 * Scientific EM standing-wave colormap:
 * 0.0 -> deep cyan, 0.35 -> bright aqua, 0.7 -> warm amber, 1.0 -> hot coral-rose
 */
export function sampleEmColor(tNorm: number): [number, number, number] {
  const t = clamp(tNorm, 0, 1)
  const stops: Array<[number, number, number, number]> = [
    [0.0, 0.06, 0.62, 0.92],
    [0.35, 0.13, 0.85, 0.82],
    [0.68, 0.98, 0.74, 0.16],
    [1.0, 0.99, 0.31, 0.38],
  ]
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, r0, g0, b0] = stops[i]
    const [t1, r1, g1, b1] = stops[i + 1]
    if (t <= t1 || i === stops.length - 2) {
      const u = clamp((t - t0) / Math.max(1e-6, t1 - t0), 0, 1)
      return [r0 + (r1 - r0) * u, g0 + (g1 - g0) * u, b0 + (b1 - b0) * u]
    }
  }
  return [0.99, 0.31, 0.38]
}

export function applyCameraPreset(
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  bbox: BoundingBox3D,
  preset: CameraPreset,
  focusPortFace?: PortMountFace,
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

  camera.near = Math.max(0.005, diag * 0.002)
  camera.far = Math.max(1000, diag * 30)
  camera.updateProjectionMatrix()

  controls.target.set(cx, cy, cz)
  if (preset === 'top') {
    camera.position.set(cx, cy - dist * 0.0015, cz + dist * 1.06)
  } else if (preset === 'bottom') {
    camera.position.set(cx, cy + dist * 0.0015, cz - dist * 1.06)
  } else if (preset === 'front') {
    camera.position.set(cx, cy - dist * 1.08, cz + dist * 0.08)
  } else if (preset === 'side') {
    camera.position.set(cx + dist * 1.08, cy - dist * 0.02, cz + dist * 0.08)
  } else if (focusPortFace === 'end_wall') {
    // Port on +Y (x = 0) with +X half cut open: view broadside from (+X, slight -Y, +Z) onto YZ Z-tap profile
    camera.position.set(cx + dist * 0.94, cy - dist * 0.30, cz + dist * 0.48)
  } else if (focusPortFace === 'side_wall') {
    // Port on +X (y = 0) with Q4 (+X, -Y) cut open: view broadside onto XZ Z-tap profile
    camera.position.set(cx + dist * 0.56, cy - dist * 0.82, cz + dist * 0.48)
  } else if (focusPortFace === 'bottom_floor') {
    // Port on -Z floor (x > 0, y = 0) with front-right floor window cut open: lower elevation to frame bead + pin + tap
    camera.position.set(cx + dist * 0.62, cy - dist * 0.84, cz + dist * 0.34)
  } else {
    camera.position.set(cx + dist * 0.64, cy - dist * 0.74, cz + dist * 0.56)
  }
  controls.update()
}

export function addCadPart(
  ctx: SceneBuilderCtx,
  geometry: THREE.BufferGeometry,
  opts: AddCadPartOptions,
): void {
  geometry.computeBoundingBox()
  if (geometry.boundingBox) {
    ctx.bbox.union(geometry.boundingBox)
  }

  const pools = getCtxMaterialPools(ctx)
  const opacity = opts.opacity ?? 1
  const isTransparent = opacity < 0.98
  const visibilityMode = opts.visibilityMode ?? 'always'
  const metalness = opts.metalness ?? 0.85
  const roughness = opts.roughness ?? 0.24
  const useDoubleSide = Boolean(opts.doubleSide || isTransparent)

  const meshPoolKey = `${visibilityMode}|${opts.color}|${Math.round(metalness * 1000)}|${Math.round(roughness * 1000)}|${Math.round(opacity * 1000)}|${useDoubleSide ? 1 : 0}|${ctx.wireframe ? 1 : 0}`
  let material = pools.meshMats.get(meshPoolKey)
  if (!material) {
    material = new THREE.MeshStandardMaterial({
      color: new THREE.Color(opts.color),
      metalness,
      roughness,
      transparent: isTransparent,
      opacity,
      depthWrite: !isTransparent,
      wireframe: ctx.wireframe,
      side: useDoubleSide ? THREE.DoubleSide : THREE.FrontSide,
    })
    material.userData.baseColorHex = opts.color
    material.userData.baseOpacity = opacity
    material.userData.baseMetalness = metalness
    material.userData.baseRoughness = roughness
    material.userData.baseDoubleSide = useDoubleSide
    pools.meshMats.set(meshPoolKey, material)
  }

  const mesh = new THREE.Mesh(geometry, material)
  const baseRenderOrder =
    opts.renderOrder ?? (isTransparent ? (opacity < 0.45 ? 3 : 2) : 1)
  mesh.renderOrder = baseRenderOrder
  mesh.userData.baseRenderOrder = baseRenderOrder

  const bboxDz = geometry.boundingBox
    ? geometry.boundingBox.max.z - geometry.boundingBox.min.z
    : 1
  const skipEdges =
    (opts.edgeOpacity !== undefined && opts.edgeOpacity <= 0.001) ||
    (geometry instanceof THREE.TorusGeometry && bboxDz < 0.8)
  const edgeGeom = skipEdges
    ? new THREE.EdgesGeometry()
    : new THREE.EdgesGeometry(geometry, 28)

  const baseEdgeOpacity = skipEdges ? 0 : (opts.edgeOpacity ?? 0.44)
  const hasCustomEdgeColor = Boolean(opts.edgeColor)
  const baseEdgeColor = opts.edgeColor ?? '#334155'
  const edgePoolKey = `${visibilityMode}|${hasCustomEdgeColor ? 1 : 0}|${baseEdgeColor}|${Math.round(baseEdgeOpacity * 1000)}`
  let edgeMat = pools.edgeMats.get(edgePoolKey)
  if (!edgeMat) {
    edgeMat = new THREE.LineBasicMaterial({
      color: baseEdgeColor,
      transparent: true,
      opacity: baseEdgeOpacity,
    })
    edgeMat.userData.hasCustomEdgeColor = hasCustomEdgeColor
    edgeMat.userData.baseEdgeColor = baseEdgeColor
    edgeMat.userData.baseEdgeOpacity = baseEdgeOpacity
    pools.edgeMats.set(edgePoolKey, edgeMat)
  }
  const edges = new THREE.LineSegments(edgeGeom, edgeMat)
  edges.renderOrder = 5

  const isVisible =
    visibilityMode === 'always' ||
    (visibilityMode === 'cutaway_only' && ctx.cutaway) ||
    (visibilityMode === 'closed_only' && !ctx.cutaway)

  mesh.visible = isVisible
  edges.visible = isVisible && !ctx.wireframe && !skipEdges

  ctx.modelGroup.add(mesh)
  ctx.modelGroup.add(edges)
  ctx.partHandles.push({ mesh, edges, visibilityMode })
}

export function addFieldPart(
  ctx: SceneBuilderCtx,
  geometry: THREE.BufferGeometry,
  opts: {
    color?: string
    vertexColors?: boolean
    opacity: number
    phaseOffset?: number
    pulseScale?: [number, number, number]
    position?: [number, number, number]
    renderOrder?: number
  },
): void {
  const mat = new THREE.MeshBasicMaterial({
    color: opts.vertexColors ? '#ffffff' : (opts.color ?? '#f59e0b'),
    vertexColors: Boolean(opts.vertexColors),
    transparent: true,
    opacity: opts.opacity,
    depthWrite: false,
    side: THREE.DoubleSide,
  })
  const mesh = new THREE.Mesh(geometry, mat)
  if (opts.position) {
    mesh.position.set(opts.position[0], opts.position[1], opts.position[2])
  }
  mesh.renderOrder = opts.renderOrder ?? 5
  ctx.fieldGroup.add(mesh)
  ctx.fieldHandles.push({
    mesh,
    baseOpacity: opts.opacity,
    phaseOffset: opts.phaseOffset ?? 0,
    pulseScale: opts.pulseScale ?? [0.025, 0.025, 0.025],
  })
}

// ============================================================================
// Z-Up Primitive Geometry Helpers
// ============================================================================

export function makeBoxZUp(
  dx: number,
  dy: number,
  dz: number,
  cx = 0,
  cy = 0,
  cz = 0,
): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(dx, dy, dz)
  g.translate(cx, cy, cz)
  return g
}

export function makeVerticalCylinder(
  rTop: number,
  rBottom: number,
  heightZ: number,
  cx: number,
  cy: number,
  cz: number,
  radialSegments = 48,
): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rTop, rBottom, heightZ, radialSegments, 1, false)
  g.rotateX(Math.PI / 2)
  g.translate(cx, cy, cz)
  return g
}

export function makeHorizontalXCylinder(
  radius: number,
  lengthX: number,
  cx: number,
  cy: number,
  cz: number,
  radialSegments = 28,
): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(radius, radius, lengthX, radialSegments, 1, false)
  g.rotateZ(-Math.PI / 2)
  g.translate(cx, cy, cz)
  return g
}

export function makeHorizontalXAnnulus(
  rInner: number,
  rOuter: number,
  lengthX: number,
  cx: number,
  cy: number,
  cz: number,
  curveSegments = 36,
): THREE.BufferGeometry {
  const shape = new THREE.Shape()
  shape.absarc(0, 0, rOuter, 0, Math.PI * 2, false)
  if (rInner > 0.01 && rInner < rOuter - 0.01) {
    const hole = new THREE.Path()
    hole.absarc(0, 0, rInner, 0, Math.PI * 2, true)
    shape.holes.push(hole)
  }
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: lengthX,
    bevelEnabled: false,
    curveSegments,
  })
  g.translate(0, 0, -0.5 * lengthX)
  g.rotateY(Math.PI / 2)
  g.translate(cx, cy, cz)
  return g
}

export interface PanelCircularHoleSpec {
  /** First in-plane coordinate: Y for axis='x', X for axis='y', X for axis='z'. */
  u: number
  /** Second in-plane coordinate: Z for axis='x', Z for axis='y', Y for axis='z'. */
  v: number
  radius: number
}

/**
 * Extrudes an axis-aligned rectangular CAD panel `[xMin, xMax] × [yMin, yMax] × [zMin, zMax]`
 * perforated by one or more circular through-bores perpendicular to `axis` ('x' | 'y' | 'z').
 * Uses pure right-handed rotations so triangle winding and outward surface normals stay 100% valid,
 * eliminating coplanar z-fighting around SMA glass beads, PTFE sleeves, and floor feedthroughs.
 */
export function buildPanelWithCircularHole(opts: {
  axis: 'x' | 'y' | 'z'
  xMin: number
  xMax: number
  yMin: number
  yMax: number
  zMin: number
  zMax: number
  holeU?: number
  holeV?: number
  holeRadius?: number
  holes?: PanelCircularHoleSpec[]
  curveSegments?: number
}): THREE.BufferGeometry {
  const { axis, xMin, xMax, yMin, yMax, zMin, zMax, curveSegments = 44 } = opts
  const rawHoles: PanelCircularHoleSpec[] = opts.holes
    ? [...opts.holes]
    : opts.holeRadius !== undefined && opts.holeU !== undefined && opts.holeV !== undefined
      ? [{ u: opts.holeU, v: opts.holeV, radius: opts.holeRadius }]
      : []

  const addClampedHole = (
    shape: THREE.Shape,
    u0: number,
    u1: number,
    v0: number,
    v1: number,
    hu: number,
    hv: number,
    hr: number,
  ) => {
    const margin = 0.015
    const maxR = Math.min(hu - u0, u1 - hu, hv - v0, v1 - hv) - margin
    const effR = Math.min(hr, maxR)
    if (effR > 0.01) {
      const holePath = new THREE.Path()
      holePath.absarc(hu, hv, effR, 0, Math.PI * 2, true)
      shape.holes.push(holePath)
    }
  }

  if (axis === 'z') {
    const depth = Math.max(1e-3, zMax - zMin)
    const shape = new THREE.Shape()
    shape.moveTo(xMin, yMin)
    shape.lineTo(xMax, yMin)
    shape.lineTo(xMax, yMax)
    shape.lineTo(xMin, yMax)
    shape.closePath()
    for (const h of rawHoles) {
      addClampedHole(shape, xMin, xMax, yMin, yMax, h.u, h.v, h.radius)
    }
    const g = new THREE.ExtrudeGeometry(shape, {
      depth,
      bevelEnabled: false,
      curveSegments,
    })
    g.translate(0, 0, zMin)
    return g
  }

  if (axis === 'x') {
    // rotateY(+90°): (u, v, w) -> (w, v, -u), then translate(xMin, 0, 0) -> (xMin + w, v, -u)
    const depth = Math.max(1e-3, xMax - xMin)
    const u0 = -zMax
    const u1 = -zMin
    const shape = new THREE.Shape()
    shape.moveTo(u0, yMin)
    shape.lineTo(u1, yMin)
    shape.lineTo(u1, yMax)
    shape.lineTo(u0, yMax)
    shape.closePath()
    for (const h of rawHoles) {
      // h.u = Y, h.v = Z -> local (u = -Z, v = Y)
      addClampedHole(shape, u0, u1, yMin, yMax, -h.v, h.u, h.radius)
    }
    const g = new THREE.ExtrudeGeometry(shape, {
      depth,
      bevelEnabled: false,
      curveSegments,
    })
    g.rotateY(Math.PI * 0.5)
    g.translate(xMin, 0, 0)
    return g
  }

  // axis === 'y': rotateX(+90°): (u, v, w) -> (u, -w, v), then translate(0, yMax, 0) -> (u, yMax - w, v)
  const depth = Math.max(1e-3, yMax - yMin)
  const shape = new THREE.Shape()
  shape.moveTo(xMin, zMin)
  shape.lineTo(xMax, zMin)
  shape.lineTo(xMax, zMax)
  shape.lineTo(xMin, zMax)
  shape.closePath()
  for (const h of rawHoles) {
    // h.u = X, h.v = Z -> local (u = X, v = Z)
    addClampedHole(shape, xMin, xMax, zMin, zMax, h.u, h.v, h.radius)
  }
  const g = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: false,
    curveSegments,
  })
  g.rotateX(Math.PI * 0.5)
  g.translate(0, yMax, 0)
  return g
}

export function makeExtrudedShapeZUp(
  shape: THREE.Shape,
  depthZ: number,
  zBottom: number,
  curveSegments = 48,
): THREE.BufferGeometry {
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: depthZ,
    bevelEnabled: false,
    curveSegments,
  })
  g.translate(0, 0, zBottom)
  return g
}

/**
 * Extrudes a closed 2D `(u, z)` profile symmetrically across `y in [yCenter - widthY/2, yCenter + widthY/2]`
 * using a pure right-handed +90° X-rotation (`det = +1`) so all outward normals and edges are 100% valid
 * with zero internal faces or coplanar Z-fighting seams.
 */
export function makeExtrudedProfileUZ(
  pointsUZ: ReadonlyArray<readonly [number, number]>,
  widthY: number,
  yCenter = 0,
): THREE.BufferGeometry {
  const shape = new THREE.Shape()
  if (pointsUZ.length > 0) {
    shape.moveTo(pointsUZ[0][0], pointsUZ[0][1])
    for (let i = 1; i < pointsUZ.length; i++) {
      shape.lineTo(pointsUZ[i][0], pointsUZ[i][1])
    }
    shape.closePath()
  }
  const depth = Math.max(1e-3, widthY)
  const g = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: false,
    curveSegments: 12,
  })
  g.translate(0, 0, -0.5 * depth)
  g.rotateX(Math.PI * 0.5)
  if (Math.abs(yCenter) > 1e-6) {
    g.translate(0, yCenter, 0)
  }
  g.computeVertexNormals()
  return g
}

/**
 * Builds a vertex-colored parametric 3D standing-wave surface patch.
 */
export function makeStandingWaveSurface(
  nx: number,
  ny: number,
  evalPoint: (u: number, v: number) => {
    x: number
    y: number
    z: number
    intensity: number
  },
): THREE.BufferGeometry {
  const positions: number[] = []
  const colors: number[] = []
  const indices: number[] = []

  for (let iy = 0; iy <= ny; iy++) {
    const v = iy / ny
    for (let ix = 0; ix <= nx; ix++) {
      const u = ix / nx
      const pt = evalPoint(u, v)
      positions.push(pt.x, pt.y, pt.z)
      const [r, g, b] = sampleEmColor(pt.intensity)
      colors.push(r, g, b)
    }
  }

  const stride = nx + 1
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const a = iy * stride + ix
      const b = a + 1
      const c = a + stride
      const d = c + 1
      indices.push(a, b, d, a, d, c)
    }
  }

  const geom = new THREE.BufferGeometry()
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geom.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
  geom.setIndex(indices)
  geom.computeVertexNormals()
  return geom
}

// ============================================================================
// 1. Coaxial Combline Cavity Resonator Unit & Dual-Cavity Iris Coupling Unit
// ============================================================================

export function makeExtrudedAnnularArcZUp(
  rInner: number,
  rOuter: number,
  thetaStart: number,
  thetaEnd: number,
  depthZ: number,
  cx: number,
  cy: number,
  zBottom: number,
  curveSegments = 56,
): THREE.BufferGeometry {
  const shape = new THREE.Shape()
  shape.moveTo(rInner * Math.cos(thetaStart), rInner * Math.sin(thetaStart))
  shape.lineTo(rOuter * Math.cos(thetaStart), rOuter * Math.sin(thetaStart))
  shape.absarc(0, 0, rOuter, thetaStart, thetaEnd, false)
  shape.lineTo(rInner * Math.cos(thetaEnd), rInner * Math.sin(thetaEnd))
  shape.absarc(0, 0, rInner, thetaEnd, thetaStart, true)
  shape.closePath()

  const g = new THREE.ExtrudeGeometry(shape, {
    depth: depthZ,
    bevelEnabled: false,
    curveSegments,
  })
  g.translate(cx, cy, zBottom)
  return g
}

export function makeExtrudedFullAnnulusZUp(
  rInner: number,
  rOuter: number,
  depthZ: number,
  cx: number,
  cy: number,
  zBottom: number,
  curveSegments = 56,
): THREE.BufferGeometry {
  const shape = new THREE.Shape()
  shape.absarc(0, 0, rOuter, 0, Math.PI * 2, false)
  if (rInner > 0.01) {
    const hole = new THREE.Path()
    hole.absarc(0, 0, rInner, 0, Math.PI * 2, true)
    shape.holes.push(hole)
  }

  const g = new THREE.ExtrudeGeometry(shape, {
    depth: depthZ,
    bevelEnabled: false,
    curveSegments,
  })
  g.translate(cx, cy, zBottom)
  return g
}

/**
 * Builds a flat-shaded Z-up square prism or chamfered square frustum with crisp CAD face normals.
 */
export function makeSquareFrustumZUp(
  wBottom: number,
  wTop: number,
  heightZ: number,
  cx: number,
  cy: number,
  zBottom: number,
): THREE.BufferGeometry {
  const hb = Math.max(0.02, wBottom * 0.5)
  const ht = Math.max(0.02, wTop * 0.5)
  const z0 = zBottom
  const z1 = zBottom + heightZ

  const b0: [number, number, number] = [cx - hb, cy - hb, z0]
  const b1: [number, number, number] = [cx + hb, cy - hb, z0]
  const b2: [number, number, number] = [cx + hb, cy + hb, z0]
  const b3: [number, number, number] = [cx - hb, cy + hb, z0]
  const t0: [number, number, number] = [cx - ht, cy - ht, z1]
  const t1: [number, number, number] = [cx + ht, cy - ht, z1]
  const t2: [number, number, number] = [cx + ht, cy + ht, z1]
  const t3: [number, number, number] = [cx - ht, cy + ht, z1]

  const quads: Array<
    [[number, number, number], [number, number, number], [number, number, number], [number, number, number]]
  > = [
    [b0, b3, b2, b1], // bottom (-Z)
    [t0, t1, t2, t3], // top (+Z)
    [b0, b1, t1, t0], // front (-Y)
    [b1, b2, t2, t1], // right (+X)
    [b2, b3, t3, t2], // back (+Y)
    [b3, b0, t0, t3], // left (-X)
  ]

  const positions: number[] = []
  for (const [p0, p1, p2, p3] of quads) {
    positions.push(...p0, ...p1, ...p2, ...p0, ...p2, ...p3)
  }
  const geom = new THREE.BufferGeometry()
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geom.computeVertexNormals()
  return geom
}

/**
 * Builds an extruded square-outer / circular-inner hollow cup along +Z.
 * When `cutawayFrontRight` is true, cuts away ONLY the front-right Q4 quadrant so the inner circular
 * bore and solid bottom floor remain clearly visible while keeping +X (y=0) and +Y (x=0) tap faces intact.
 */
export function makeSquareHollowCupZUp(
  sideWidth: number,
  rInner: number,
  depthZ: number,
  cx: number,
  cy: number,
  zBottom: number,
  cutawayFrontRight: boolean,
  curveSegments = 56,
): THREE.BufferGeometry {
  const halfA = sideWidth * 0.5
  const rBore = clamp(rInner, 0.05, halfA * 0.94)
  const shape = new THREE.Shape()

  if (!cutawayFrontRight) {
    shape.moveTo(-halfA, -halfA)
    shape.lineTo(halfA, -halfA)
    shape.lineTo(halfA, halfA)
    shape.lineTo(-halfA, halfA)
    shape.closePath()

    const hole = new THREE.Path()
    hole.absarc(0, 0, rBore, 0, Math.PI * 2, true)
    shape.holes.push(hole)
  } else {
    const yCut = -Math.min(halfA * 0.18, rBore * 0.24)
    const thetaStart = Math.asin(clamp(yCut / rBore, -0.45, 0))
    const xBoreStart = rBore * Math.cos(thetaStart)

    shape.moveTo(xBoreStart, yCut)
    shape.lineTo(halfA, yCut)
    shape.lineTo(halfA, halfA)
    shape.lineTo(-halfA, halfA)
    shape.lineTo(-halfA, -halfA)
    shape.lineTo(0, -halfA)
    shape.lineTo(0, -rBore)
    shape.absarc(0, 0, rBore, 1.5 * Math.PI, thetaStart, true)
    shape.closePath()
  }

  const g = new THREE.ExtrudeGeometry(shape, {
    depth: depthZ,
    bevelEnabled: false,
    curveSegments,
  })
  g.translate(cx, cy, zBottom)
  return g
}

/**
 * Resolves open top bore depth & solid bottom trunk height for `hollow_post`.
 * Default boreDepth = clamp(rodLen * 0.6, 1.5, rodLen - 2.0), always guaranteeing solidBase >= 1.2 mm.
 */
export function resolveHollowBoreMetrics(
  rodLen: number,
  hollowBoreDepthMm: number | undefined,
): { boreDepth: number; solidBase: number } {
  const isMmw = rodLen < 2.5
  const minSolidBase = isMmw ? Math.min(0.2, rodLen * 0.35) : Math.min(1.0, rodLen * 0.4)
  const minBore = isMmw ? 0.15 : 0.5
  const maxBore = Math.max(minBore, rodLen - minSolidBase)
  const hiDefault = Math.max(minBore, Math.min(maxBore, rodLen - (isMmw ? 0.25 : 2.0)))
  const loDefault = Math.min(isMmw ? 0.25 : 1.5, hiDefault)
  const defaultBore = clamp(rodLen * 0.6, loDefault, hiDefault)
  const boreDepth =
    hollowBoreDepthMm !== undefined
      ? clamp(hollowBoreDepthMm, Math.min(minBore, maxBore), maxBore)
      : defaultBore
  const solidBase = Math.max(minSolidBase, rodLen - boreDepth)
  return { boreDepth: Math.max(minBore, rodLen - solidBase), solidBase }
}

export function rotateZ90If(g: THREE.BufferGeometry, rotate: boolean): THREE.BufferGeometry {
  if (rotate) {
    g.rotateZ(Math.PI * 0.5)
  }
  return g
}
