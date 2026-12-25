import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Box, CheckCircle2, Crosshair, Eye, EyeOff, Grid3x3, Info, X } from 'lucide-react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { decodeMeshPartBuffers } from '../lib/meshBuffers'
import { computePartDimensionsMm, createVisibilityRenderLoop } from '../lib/renderVisibility'
import {
  applyThemeMaterialColor,
  createStudioBackground,
  getThreeStudioTheme,
} from '../lib/threeTheme'
import { type UiTheme, useFilterStore } from '../store/useFilterStore'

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

type CameraPreset = 'iso' | 'top' | 'front'

interface PartRenderHandle {
  part: Filter3DMeshPart
  positions: Float32Array
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>
  sharedMaterial: THREE.MeshStandardMaterial
  edges: THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>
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
  bbox: Filter3DBoundingBox | null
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

function disposeObjectTree(group: THREE.Object3D): void {
  const disposedMats = new Set<THREE.Material>()
  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.LineSegments) {
      obj.geometry.dispose()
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

function partMaterialPoolKey(part: Filter3DMeshPart, wireframe: boolean): string {
  const matKey = part.material.toLowerCase()
  const op = Math.round((part.opacity ?? 1) * 1000)
  return `${part.category}|${matKey}|${part.color || '#94a3b8'}|${op}|${wireframe ? 1 : 0}`
}

function createPartMaterial(
  part: Filter3DMeshPart,
  wireframe: boolean,
  theme: UiTheme,
): THREE.MeshStandardMaterial {
  const matKey = part.material.toLowerCase()
  const cat = part.category
  const baseColorHex = part.color || '#94a3b8'
  const baseColor = new THREE.Color(baseColorHex)
  let mat: THREE.MeshStandardMaterial

  if (cat === 'lid') {
    const lidOpacity = part.opacity > 0 && part.opacity < 1 ? part.opacity : 0.34
    mat = new THREE.MeshStandardMaterial({
      color: baseColor,
      metalness: 0.78,
      roughness: 0.28,
      transparent: true,
      opacity: lidOpacity,
      depthWrite: false,
      wireframe,
      side: THREE.DoubleSide,
    })
  } else if (cat === 'substrate' || matKey.includes('rogers') || matKey.includes('dielectric')) {
    mat = new THREE.MeshStandardMaterial({
      color: baseColor,
      metalness: 0.05,
      roughness: 0.65,
      transparent: part.opacity < 1,
      opacity: part.opacity,
      wireframe,
    })
  } else if (cat === 'via') {
    mat = new THREE.MeshStandardMaterial({
      color: baseColor,
      metalness: 0.92,
      roughness: 0.18,
      transparent: part.opacity < 1,
      opacity: part.opacity,
      wireframe,
    })
  } else if (
    cat === 'copper_trace' ||
    cat === 'ground' ||
    cat === 'port' ||
    cat === 'tuning_screw' ||
    matKey.includes('copper') ||
    matKey.includes('gold') ||
    matKey.includes('brass')
  ) {
    mat = new THREE.MeshStandardMaterial({
      color: baseColor,
      metalness: 0.88,
      roughness: 0.22,
      transparent: part.opacity < 1,
      opacity: part.opacity,
      wireframe,
    })
  } else {
    // Metallic brushed silver / aluminum cavity housing, iris walls, and resonator posts
    mat = new THREE.MeshStandardMaterial({
      color: baseColor,
      metalness: cat === 'resonator' ? 0.85 : 0.82,
      roughness: cat === 'resonator' ? 0.22 : 0.28,
      transparent: part.opacity < 1,
      opacity: part.opacity,
      wireframe,
    })
  }

  mat.userData.baseColorHex = baseColorHex
  applyThemeMaterialColor(mat, theme)
  return mat
}

function applyCameraPreset(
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

  const diag = Math.max(Math.hypot(dx, dy, dz), 4.0)
  const halfFovRad = THREE.MathUtils.degToRad(camera.fov * 0.5)
  const aspectScale = Math.max(
    0.35,
    Math.min(1, Number.isFinite(camera.aspect) && camera.aspect > 0 ? camera.aspect : 1),
  )
  const dist = (((diag * 0.5) / Math.tan(halfFovRad)) * 1.18) / aspectScale

  camera.near = Math.max(0.02, diag * 0.002)
  camera.far = Math.max(1000, diag * 30)
  camera.updateProjectionMatrix()

  controls.target.set(cx, cy, cz)
  if (preset === 'top') {
    camera.position.set(cx, cy - dist * 0.0015, cz + dist * 1.06)
  } else if (preset === 'front') {
    camera.position.set(cx, cy - dist * 1.08, cz + dist * 0.06)
  } else {
    camera.position.set(cx + dist * 0.62, cy - dist * 0.74, cz + dist * 0.56)
  }
  controls.update()
}

export function Filter3DViewer({
  sceneData,
  className = '',
}: {
  sceneData: Filter3DSceneData | null
  className?: string
}) {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const runtimeRef = useRef<ViewerRuntime | null>(null)
  const theme = useFilterStore((s) => s.theme)
  const themeRef = useRef(theme)
  themeRef.current = theme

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

  // Default Cutaway ON for coaxial cavity models so resonator posts & iris apertures are immediately visible
  const prevKindRef = useRef<string | null>(null)
  useEffect(() => {
    if (!sceneData) return
    if (prevKindRef.current !== sceneData.filter_kind) {
      prevKindRef.current = sceneData.filter_kind
      setCutaway(
        sceneData.filter_kind === 'coaxial_cavity' ||
          sceneData.parts.some((p) => p.cutaway_hide),
      )
    }
  }, [sceneData])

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
    const initBg = createStudioBackground(themeRef.current)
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
      bbox: null,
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
        if (crossedPortrait || (!runtime.userOrbited && portraitChangedSignificantly)) {
          if (!runtime.userOrbited) {
            applyCameraPreset(camera, controls, runtime.bbox, runtime.activePreset)
            runtime.lastFitAspect = nextAspect
          } else if (crossedPortrait) {
            const prevScale = Math.max(0.35, Math.min(1, runtime.lastFitAspect))
            const nextScale = Math.max(0.35, Math.min(1, nextAspect))
            if (Math.abs(nextScale - prevScale) > 1e-4) {
              const offset = camera.position.clone().sub(controls.target)
              offset.multiplyScalar(prevScale / nextScale)
              camera.position.copy(controls.target).add(offset)
              controls.update()
            }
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

    const onControlsChange = () => visLoop?.requestRender()
    const onControlsStart = () => {
      runtime.userOrbited = true
      visLoop?.requestRender()
    }
    controls.addEventListener('change', onControlsChange)
    controls.addEventListener('start', onControlsStart)

    // 3D Raycaster click-to-inspect part picking (ignores orbit drags > 5 px)
    const raycaster = new THREE.Raycaster()
    const pointerNdc = new THREE.Vector2()
    let downX = 0
    let downY = 0
    const onPointerDown = (ev: PointerEvent) => {
      if (ev.button !== 0) return
      downX = ev.clientX
      downY = ev.clientY
    }
    const onPointerUp = (ev: PointerEvent) => {
      if (ev.button !== 0) return
      if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 5) return
      const rect = renderer.domElement.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return
      pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1
      pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(pointerNdc, camera)
      const visibleMeshes = runtime.partHandles
        .filter((h) => h.mesh.visible)
        .map((h) => h.mesh)
      const hits = raycaster.intersectObjects(visibleMeshes, false)
      const hitMesh = hits[0]?.object
      const matched = hitMesh ? runtime.partHandles.find((h) => h.mesh === hitMesh) : undefined

      // Restore previous picked mesh to its shared pooled material before highlighting new selection
      clearPickedHighlight(runtime)
      if (matched) {
        const hlMat = matched.sharedMaterial.clone()
        hlMat.emissive.set('#0284c7')
        hlMat.emissiveIntensity = 0.35
        matched.mesh.material = hlMat
        runtime.highlightMaterial = hlMat
        runtime.pickedHandle = matched
        setPickedPart({
          id: matched.part.id,
          name: matched.part.name || matched.part.id,
          category: matched.part.category,
          material: matched.part.material,
          dimsMm: computePartDimensionsMm(matched.positions),
        })
      } else {
        setPickedPart(null)
      }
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
        const nextBg = createStudioBackground(themeRef.current)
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
    renderer.domElement.addEventListener('pointerup', onPointerUp)

    return () => {
      controls.removeEventListener('change', onControlsChange)
      controls.removeEventListener('start', onControlsStart)
      visLoop?.dispose()
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost, false)
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored, false)
      renderer.domElement.removeEventListener('pointerdown', onPointerDown)
      renderer.domElement.removeEventListener('pointerup', onPointerUp)
      resizeObserver.disconnect()
      if (runtime.pickedHandle) {
        runtime.pickedHandle.mesh.material = runtime.pickedHandle.sharedMaterial
        runtime.pickedHandle = null
      }
      if (runtime.highlightMaterial) {
        runtime.highlightMaterial.dispose()
        runtime.highlightMaterial = null
      }
      disposeObjectTree(modelGroup)
      disposeObjectTree(helperGroup)
      if (runtime.bgTexture) runtime.bgTexture.dispose()
      for (const item of runtime.disposables) item.dispose()
      controls.dispose()
      renderer.dispose()
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement)
      }
      runtimeRef.current = null
    }
  }, [])

  // Smoothly update WebGL studio background, grid, hemisphere light & CAD edges on theme toggle
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return
    const cfg = getThreeStudioTheme(theme)
    const nextBg = createStudioBackground(theme)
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
    for (const h of rt.partHandles) {
      if (!updatedMats.has(h.sharedMaterial)) {
        updatedMats.add(h.sharedMaterial)
        applyThemeMaterialColor(h.sharedMaterial, theme)
      }
      if (h.mesh.material !== h.sharedMaterial) {
        applyThemeMaterialColor(h.mesh.material, theme)
      }
      h.edges.material.color.set(
        h.part.category === 'substrate' ? cfg.substrateEdgeColor : cfg.edgeColor,
      )
      h.edges.material.opacity = cfg.edgeOpacity
      h.edges.material.needsUpdate = true
    }
    rt.requestRender()
  }, [theme])

  // Rebuild BufferGeometry meshes & floor grid whenever sceneData updates
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return

    if (rt.pickedHandle) {
      rt.pickedHandle.mesh.material = rt.pickedHandle.sharedMaterial
      rt.pickedHandle = null
    }
    if (rt.highlightMaterial) {
      rt.highlightMaterial.dispose()
      rt.highlightMaterial = null
    }
    disposeObjectTree(rt.modelGroup)
    disposeObjectTree(rt.helperGroup)
    rt.partHandles = []
    setPickedPart(null)

    if (!sceneData || sceneData.parts.length === 0) {
      rt.bbox = null
      rt.requestRender()
      return
    }

    const bbox = sceneData.bounding_box_mm
    const [x0, y0, z0] = bbox.min
    const [x1, y1] = bbox.max
    const [dx, dy, dz] = bbox.size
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

    const materialPool = new Map<string, THREE.MeshStandardMaterial>()
    const defaultEdgeMat = new THREE.LineBasicMaterial({
      color: cfg.edgeColor,
      transparent: true,
      opacity: cfg.edgeOpacity,
    })
    let usedDefaultEdgeMat = false
    let substrateEdgeMat: THREE.LineBasicMaterial | null = null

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

      const poolKey = partMaterialPoolKey(part, wireframe)
      let material = materialPool.get(poolKey)
      if (!material) {
        material = createPartMaterial(part, wireframe, themeRef.current)
        materialPool.set(poolKey, material)
      }
      const mesh = new THREE.Mesh(geometry, material)
      mesh.name = part.id
      mesh.renderOrder = part.category === 'lid' ? 2 : 1

      const edgeGeom = new THREE.EdgesGeometry(geometry, 28)
      let edgeMat: THREE.LineBasicMaterial
      if (part.category === 'substrate') {
        if (!substrateEdgeMat) {
          substrateEdgeMat = new THREE.LineBasicMaterial({
            color: cfg.substrateEdgeColor,
            transparent: true,
            opacity: cfg.edgeOpacity,
          })
        }
        edgeMat = substrateEdgeMat
      } else {
        edgeMat = defaultEdgeMat
        usedDefaultEdgeMat = true
      }
      const edges = new THREE.LineSegments(edgeGeom, edgeMat)
      edges.renderOrder = 3

      const hiddenByCutaway = cutaway && part.cutaway_hide
      mesh.visible = !hiddenByCutaway
      edges.visible = !hiddenByCutaway && !wireframe

      rt.modelGroup.add(mesh)
      rt.modelGroup.add(edges)
      rt.partHandles.push({ part, positions, mesh, sharedMaterial: material, edges })
    }
    if (!usedDefaultEdgeMat) {
      defaultEdgeMat.dispose()
    }

    const defaultPreset: CameraPreset = 'iso'
    setActivePreset(defaultPreset)
    rt.bbox = bbox
    rt.activePreset = defaultPreset
    rt.userOrbited = false
    rt.lastFitAspect = rt.camera.aspect
    applyCameraPreset(rt.camera, rt.controls, bbox, defaultPreset)
    rt.requestRender()
    // Apply initial cutaway/wireframe visibility via current state values; dynamic toggles handled below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneData])

  // Synchronize cutaway & wireframe toggles without rebuilding geometries
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return
    if (rt.pickedHandle && cutaway && rt.pickedHandle.part.cutaway_hide) {
      clearPickedHighlight(rt)
      setPickedPart(null)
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
      if (handle.mesh.material !== handle.sharedMaterial) {
        handle.mesh.material.wireframe = wireframe
        handle.mesh.material.needsUpdate = true
      }
      handle.edges.visible = !hidePart && !wireframe
    }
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
                  title={
                    !hasCutawayParts
                      ? '当前微带结构无盖板部件'
                      : isSplitZx
                        ? '隐藏或显示 ZX 面光滑平板侧盖板（谐振杆与固定腔体框一体保留）'
                        : '隐藏或显示同轴腔体 XY 顶盖与前视窗壁'
                  }
                  className={`rf-3d-hud-btn inline-flex items-center gap-1 ${
                    !hasCutawayParts ? 'opacity-40 cursor-not-allowed' : cutaway ? 'warn-on' : ''
                  }`}
                >
                  {cutaway ? <EyeOff className="w-3 h-3" /> : <Eye className="w-3 h-3" />}
                  {isCompact ? '剖切' : isSplitZx ? '剖切侧盖板' : '剖切顶盖'}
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
                    rt.requestRender()
                  }
                  setPickedPart(null)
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
