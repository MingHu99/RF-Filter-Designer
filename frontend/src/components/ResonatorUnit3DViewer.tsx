import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Activity, Box, Eye, EyeOff, Grid3x3, Info } from 'lucide-react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { buildCoaxialDualIrisUnit, buildCoaxialUnit } from '../lib/three/builders/coaxialUnitBuilders'
import {
  buildLpfUnit,
  buildMicrostripUnit,
  buildWaveguideCircularUnit,
  buildWaveguideRectUnit,
  buildWaveguideSiwUnit,
} from '../lib/three/builders/planarAndWaveguideBuilders'
import { applyCameraPreset, disposeObjectTree } from '../lib/three/builders/scenePrimitives'
import { buildUnitHudInfo } from '../lib/three/builders/unitHud'
import type {
  BoundingBox3D,
  CadPartHandle,
  CameraPreset,
  PortMountFace,
  ResonatorUnit3DViewerProps,
  ResonatorUnitKind,
  SceneBuilderCtx,
  UnitShellMode,
  ViewerRuntime,
} from '../lib/three/builders/unitTypes'
import {
  applyThemeMaterialColor,
  createStudioBackground,
  getThreeStudioTheme,
} from '../lib/threeTheme'
import { createVisibilityRenderLoop } from '../lib/renderVisibility'
import { useFilterStore } from '../store/useFilterStore'

export type {
  CavityCrossSection,
  CrossCouplingStyle,
  PortMountFace,
  PortTapStyle,
  PostCrossSection,
  ResonatorPostStyle,
  ResonatorUnit3DSpec,
  ResonatorUnit3DViewerProps,
  ResonatorUnitKind,
  UnitShellMode,
} from '../lib/three/builders/unitTypes'

function syncUnitShellModeHandles(
  handles: readonly CadPartHandle[],
  shellMode: UnitShellMode,
  wireframe: boolean,
  theme: 'light' | 'dark',
): void {
  const cfg = getThreeStudioTheme(theme)
  const isLight = theme === 'light'
  const seenMeshMats = new Set<THREE.MeshStandardMaterial>()
  const seenEdgeMats = new Set<THREE.LineBasicMaterial>()

  for (const handle of handles) {
    const mode = handle.visibilityMode
    const visible =
      mode === 'always' ||
      (mode === 'cutaway_only' && shellMode === 'cutaway') ||
      (mode === 'closed_only' && shellMode !== 'cutaway')

    handle.mesh.visible = visible
    const mat = handle.mesh.material
    if (!seenMeshMats.has(mat)) {
      seenMeshMats.add(mat)
      mat.wireframe = wireframe
      if (mode === 'closed_only') {
        const baseMetalness =
          typeof mat.userData.baseMetalness === 'number' ? mat.userData.baseMetalness : 0.85
        const baseRoughness =
          typeof mat.userData.baseRoughness === 'number' ? mat.userData.baseRoughness : 0.24
        const baseDoubleSide = Boolean(mat.userData.baseDoubleSide)
        if (shellMode === 'ghost') {
          mat.transparent = true
          mat.opacity = 0.14
          mat.depthWrite = false
          mat.metalness = Math.min(baseMetalness, 0.14)
          mat.roughness = Math.max(baseRoughness, 0.52)
          mat.side = THREE.DoubleSide
        } else {
          mat.transparent = false
          mat.opacity = 1.0
          mat.depthWrite = true
          mat.metalness = baseMetalness
          mat.roughness = baseRoughness
          mat.side = baseDoubleSide ? THREE.DoubleSide : THREE.FrontSide
        }
      }
      mat.needsUpdate = true
    }
    if (mode === 'closed_only') {
      handle.mesh.renderOrder = shellMode === 'ghost' ? 4 : 1
    }

    const edgeMat = handle.edges.material
    if (!seenEdgeMats.has(edgeMat)) {
      seenEdgeMats.add(edgeMat)
      const edgeData = edgeMat.userData as {
        hasCustomEdgeColor?: boolean
        baseEdgeColor?: string
        baseEdgeOpacity?: number
      }
      const normalOp =
        edgeData.hasCustomEdgeColor && typeof edgeData.baseEdgeOpacity === 'number'
          ? isLight
            ? Math.min(0.84, Math.max(edgeData.baseEdgeOpacity, cfg.edgeOpacity))
            : edgeData.baseEdgeOpacity
          : cfg.edgeOpacity
      edgeMat.opacity =
        mode === 'closed_only' && shellMode === 'ghost'
          ? Math.min(normalOp, 0.22)
          : normalOp
      edgeMat.needsUpdate = true
    }
    const hasEdges = (handle.edges.geometry.attributes.position?.count ?? 0) > 0
    handle.edges.visible = visible && !wireframe && hasEdges
  }
}

// ============================================================================
// Main Component
// ============================================================================

export function ResonatorUnit3DViewer({
  unit,
  className = '',
  defaultCutaway,
  defaultShellMode,
}: ResonatorUnit3DViewerProps) {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const runtimeRef = useRef<ViewerRuntime | null>(null)
  const theme = useFilterStore((s) => s.theme)
  const uiSurface = useFilterStore((s) => s.uiSurface)
  const themeRef = useRef(theme)
  themeRef.current = theme

  const [activePreset, setActivePreset] = useState<CameraPreset>('iso')
  const [shellMode, setShellMode] = useState<UnitShellMode>(
    () => defaultShellMode ?? (defaultCutaway === false ? 'closed' : 'cutaway'),
  )
  const [showField, setShowField] = useState<boolean>(true)
  const [wireframe, setWireframe] = useState<boolean>(false)
  const [hudVisible, setHudVisible] = useState<boolean>(true)
  const [viewportSize, setViewportSize] = useState<{ width: number; height: number }>({
    width: 640,
    height: 360,
  })
  const [webglError, setWebglError] = useState<string | null>(null)

  const focusPortFace: PortMountFace | undefined =
    unit.kind === 'coaxial' && unit.tap_style ? (unit.port_face ?? 'side_wall') : undefined
  const focusPortFaceRef = useRef<PortMountFace | undefined>(focusPortFace)
  focusPortFaceRef.current = focusPortFace

  // Live refs read inside requestAnimationFrame & rebuild effects without re-creating WebGL context
  const shellModeRef = useRef<UnitShellMode>(shellMode)
  const showFieldRef = useRef<boolean>(showField)
  const wireframeRef = useRef<boolean>(wireframe)
  shellModeRef.current = shellMode
  showFieldRef.current = showField
  wireframeRef.current = wireframe

  // Track unit.kind, topology signature, scale & cutaway support so ResizeObserver mirrors Filter3DViewer refit
  const prevKindRef = useRef<ResonatorUnitKind | null>(null)
  const prevUnitSigRef = useRef<string | null>(null)
  const prevDiagRef = useRef<number | null>(null)
  const latestBboxRef = useRef<BoundingBox3D>({
    min: [-15, -15, 0],
    max: [15, 15, 30],
    size: [30, 30, 30],
  })
  const activePresetRef = useRef<CameraPreset>('iso')
  const userOrbitedRef = useRef<boolean>(false)
  const prevAspectRef = useRef<number>(640 / 360)
  const lastFitAspectRef = useRef<number>(640 / 360)

  const supportsCutaway =
    unit.kind === 'coaxial' ||
    unit.kind === 'coaxial_dual_iris' ||
    unit.kind === 'waveguide_rect' ||
    unit.kind === 'waveguide_circular' ||
    unit.kind === 'waveguide_siw'

  const prevSupportsCutawayRef = useRef<boolean>(supportsCutaway)
  useEffect(() => {
    const gainedCutaway = !prevSupportsCutawayRef.current && supportsCutaway
    prevSupportsCutawayRef.current = supportsCutaway
    if (gainedCutaway && defaultShellMode === undefined && defaultCutaway !== false) {
      setShellMode('cutaway')
    }
  }, [supportsCutaway, defaultShellMode, defaultCutaway])

  // Initialize Three.js WebGL viewport, PBR RoomEnvironment, studio lights, OrbitControls & render loop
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
    camera.position.set(48, -58, 42)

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
    const fieldGroup = new THREE.Group()
    scene.add(helperGroup)
    scene.add(modelGroup)
    scene.add(fieldGroup)

    let visLoop: ReturnType<typeof createVisibilityRenderLoop> | null = null
    let forceNextRender = true
    let lastFieldRenderMs = 0

    const initAspect = initW / initH
    prevAspectRef.current = initAspect
    lastFitAspectRef.current = initAspect
    userOrbitedRef.current = false
    activePresetRef.current = 'iso'

    const runtime: ViewerRuntime = {
      renderer,
      scene,
      camera,
      controls,
      hemiLight,
      bgTexture: initBg instanceof THREE.Texture ? initBg : null,
      modelGroup,
      fieldGroup,
      helperGroup,
      gridSpec: null,
      partHandles: [],
      fieldHandles: [],
      requestRender: () => {
        forceNextRender = true
        visLoop?.requestRender()
      },
      setContinuous: (enabled: boolean) => {
        if (enabled) forceNextRender = true
        visLoop?.setContinuous(enabled)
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
      const prevAspect = prevAspectRef.current
      camera.aspect = nextAspect
      camera.updateProjectionMatrix()
      renderer.setSize(w, h, false)

      const bbox = latestBboxRef.current
      const crossedPortrait = (prevAspect >= 1) !== (nextAspect >= 1)
      const bothPortrait = nextAspect < 1 && prevAspect < 1
      const portraitChangedSignificantly =
        nextAspect < 1 &&
        Math.abs(nextAspect - lastFitAspectRef.current) / Math.max(lastFitAspectRef.current, 0.1) > 0.05
      if (!userOrbitedRef.current) {
        if (crossedPortrait || portraitChangedSignificantly) {
          applyCameraPreset(
            camera,
            controls,
            bbox,
            activePresetRef.current,
            focusPortFaceRef.current,
          )
          lastFitAspectRef.current = nextAspect
        }
      } else if (bothPortrait || crossedPortrait) {
        const prevScale = Math.max(0.35, Math.min(1, prevAspect))
        const nextScale = Math.max(0.35, Math.min(1, nextAspect))
        if (Math.abs(nextScale - prevScale) > 1e-4) {
          const offset = camera.position.clone().sub(controls.target)
          offset.multiplyScalar(prevScale / nextScale)
          camera.position.copy(controls.target).add(offset)
          controls.update()
          lastFitAspectRef.current = nextAspect
        }
      }
      prevAspectRef.current = nextAspect
      runtime.requestRender()
    })
    resizeObserver.observe(container)

    // Render at full 60fps during camera interaction / explicit redraws, while throttling the
    // stationary standing-wave field pulse to ~20fps (50ms) to slash idle WebGL GPU load;
    // when the field overlay is hidden, switch to pure on-demand rendering (0% idle GPU).
    visLoop = createVisibilityRenderLoop({
      element: container,
      onDemand: !showFieldRef.current,
      onFrame: (ts: number) => {
        const animActive = showFieldRef.current && runtime.fieldHandles.length > 0
        const moved = controls.update()
        if (!moved && !forceNextRender && animActive && ts - lastFieldRenderMs < 50) {
          return true
        }
        forceNextRender = false
        if (animActive) {
          lastFieldRenderMs = ts
          const t = ts * 0.0028
          const lightBoost = themeRef.current === 'light' ? 1.35 : 1.0
          for (const fh of runtime.fieldHandles) {
            const wave = Math.sin(t + fh.phaseOffset)
            fh.mesh.material.opacity = Math.min(0.88, fh.baseOpacity * lightBoost * (0.78 + 0.22 * wave))
            fh.mesh.scale.set(
              1 + fh.pulseScale[0] * wave,
              1 + fh.pulseScale[1] * wave,
              1 + fh.pulseScale[2] * wave,
            )
          }
        }

        renderer.render(scene, camera)
        return moved || animActive
      },
    })

    const onContextLost = (evt: Event) => {
      evt.preventDefault()
      setWebglError('GPU WebGL 上下文临时丢失，正在等待自动恢复...')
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
        visLoop?.requestRender()
      } catch (err) {
        setWebglError(
          err instanceof Error ? `WebGL 上下文恢复失败: ${err.message}` : 'WebGL 上下文恢复失败',
        )
      }
    }
    renderer.domElement.addEventListener('webglcontextlost', onContextLost, false)
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored, false)

    const onControlsChange = () => {
      const curDiag = prevDiagRef.current ?? 20
      const dist = camera.position.distanceTo(controls.target)
      const maxNear = Math.max(0.005, curDiag * 0.005)
      const nextNear = Math.min(maxNear, Math.max(0.001, dist * 0.005))
      if (Math.abs(camera.near - nextNear) / Math.max(camera.near, 1e-6) > 0.02) {
        camera.near = nextNear
        camera.updateProjectionMatrix()
      }
      visLoop?.requestRender()
    }
    const onControlsStart = () => {
      userOrbitedRef.current = true
      visLoop?.requestRender()
    }
    controls.addEventListener('change', onControlsChange)
    controls.addEventListener('start', onControlsStart)

    return () => {
      controls.removeEventListener('change', onControlsChange)
      controls.removeEventListener('start', onControlsStart)
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost, false)
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored, false)
      visLoop?.dispose()
      resizeObserver.disconnect()
      disposeObjectTree(modelGroup)
      disposeObjectTree(fieldGroup)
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
      prevKindRef.current = null
      prevUnitSigRef.current = null
      prevDiagRef.current = null
    }
  }, [])

  // Rebuild parametric geometry & EM field overlays when unit parameters change
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return

    disposeObjectTree(rt.modelGroup)
    disposeObjectTree(rt.fieldGroup)
    disposeObjectTree(rt.helperGroup)
    rt.partHandles = []
    rt.fieldHandles = []

    const ctx: SceneBuilderCtx = {
      modelGroup: rt.modelGroup,
      fieldGroup: rt.fieldGroup,
      partHandles: rt.partHandles,
      fieldHandles: rt.fieldHandles,
      wireframe: wireframeRef.current,
      cutaway: shellModeRef.current === 'cutaway',
      shellMode: shellModeRef.current,
      bbox: new THREE.Box3(),
    }

    switch (unit.kind) {
      case 'coaxial':
        buildCoaxialUnit(ctx, unit)
        break
      case 'coaxial_dual_iris':
        buildCoaxialDualIrisUnit(ctx, unit)
        break
      case 'microstrip':
        buildMicrostripUnit(ctx, unit)
        break
      case 'lpf':
        buildLpfUnit(ctx, unit)
        break
      case 'waveguide_rect':
        buildWaveguideRectUnit(ctx, unit)
        break
      case 'waveguide_circular':
        buildWaveguideCircularUnit(ctx, unit)
        break
      case 'waveguide_siw':
        buildWaveguideSiwUnit(ctx, unit)
        break
    }

    rt.fieldGroup.visible = showFieldRef.current

    if (ctx.bbox.isEmpty()) {
      ctx.bbox.set(new THREE.Vector3(-10, -10, 0), new THREE.Vector3(10, 10, 20))
    }

    const sizeVec = new THREE.Vector3()
    ctx.bbox.getSize(sizeVec)
    const bbox: BoundingBox3D = {
      min: [ctx.bbox.min.x, ctx.bbox.min.y, ctx.bbox.min.z],
      max: [ctx.bbox.max.x, ctx.bbox.max.y, ctx.bbox.max.z],
      size: [sizeVec.x, sizeVec.y, sizeVec.z],
    }
    latestBboxRef.current = bbox

    // Reference Z-up floor grid slightly below Z = 0
    const cx = 0.5 * (bbox.min[0] + bbox.max[0])
    const cy = 0.5 * (bbox.min[1] + bbox.max[1])
    const maxPlanar = Math.max(bbox.size[0], bbox.size[1], 18)
    const gridSpan = Math.ceil((maxPlanar * 1.9) / 10) * 10
    const gridDivisions = Math.min(48, Math.max(12, Math.round(gridSpan / 5)))

    const cfg = getThreeStudioTheme(themeRef.current)
    const gridPos: [number, number, number] = [cx, cy, bbox.min[2] - Math.max(0.05, bbox.size[2] * 0.015)]
    rt.gridSpec = { span: gridSpan, divisions: gridDivisions, pos: gridPos }
    const grid = new THREE.GridHelper(gridSpan, gridDivisions, cfg.gridMajor, cfg.gridMinor)
    grid.rotation.x = Math.PI / 2
    grid.position.set(...gridPos)
    rt.helperGroup.add(grid)

    // Keep clip planes healthy during live slider sweeps; reframe on kind/style/layout change or large un-orbited scale shifts
    const diag = Math.max(Math.hypot(bbox.size[0], bbox.size[1], bbox.size[2]), 0.5)
    rt.controls.minDistance = Math.max(0.15, diag * 0.02)
    rt.camera.near = Math.max(0.005, diag * 0.002)
    rt.camera.far = Math.max(1000, diag * 30)
    rt.camera.updateProjectionMatrix()

    const unitSig = `${unit.kind}|${unit.cross_section ?? ''}|${unit.post_style ?? ''}|${unit.post_cross_section ?? ''}|${unit.tap_style ?? ''}|${unit.port_face ?? ''}|${unit.cross_coupling_style ?? ''}|${unit.channel_mode ?? ''}`
    const diagRatio =
      prevDiagRef.current !== null && prevDiagRef.current > 1e-3
        ? diag / prevDiagRef.current
        : 1
    const sigChanged = prevUnitSigRef.current !== unitSig
    const scaleShifted = !userOrbitedRef.current && (diagRatio < 0.55 || diagRatio > 1.8)

    if (prevKindRef.current !== unit.kind) {
      prevKindRef.current = unit.kind
      prevUnitSigRef.current = unitSig
      prevDiagRef.current = diag
      setActivePreset('iso')
      activePresetRef.current = 'iso'
      userOrbitedRef.current = false
      lastFitAspectRef.current = rt.camera.aspect
      applyCameraPreset(rt.camera, rt.controls, bbox, 'iso', focusPortFaceRef.current)
    } else if (sigChanged || scaleShifted) {
      prevUnitSigRef.current = unitSig
      prevDiagRef.current = diag
      userOrbitedRef.current = false
      lastFitAspectRef.current = rt.camera.aspect
      applyCameraPreset(
        rt.camera,
        rt.controls,
        bbox,
        activePresetRef.current,
        focusPortFaceRef.current,
      )
    } else {
      prevDiagRef.current = diag
    }

    // Apply current theme blending, light-mode silver contrast & edge styling while preserving custom per-part edge colors (P1-04)
    const curTheme = themeRef.current
    const isLight = curTheme === 'light'
    const seenMeshMats = new Set<THREE.MeshStandardMaterial>()
    const seenEdgeMats = new Set<THREE.LineBasicMaterial>()
    for (const h of rt.partHandles) {
      if (!seenMeshMats.has(h.mesh.material)) {
        seenMeshMats.add(h.mesh.material)
        applyThemeMaterialColor(h.mesh.material, curTheme)
      }
      if (!seenEdgeMats.has(h.edges.material)) {
        seenEdgeMats.add(h.edges.material)
        const edgeData = h.edges.material.userData as {
          hasCustomEdgeColor?: boolean
          baseEdgeColor?: string
          baseEdgeOpacity?: number
        }
        if (edgeData.hasCustomEdgeColor && edgeData.baseEdgeColor) {
          h.edges.material.color.set(edgeData.baseEdgeColor)
          const baseOp = typeof edgeData.baseEdgeOpacity === 'number' ? edgeData.baseEdgeOpacity : 0.52
          h.edges.material.opacity = isLight ? Math.min(0.84, Math.max(baseOp, cfg.edgeOpacity)) : baseOp
        } else {
          h.edges.material.color.set(cfg.edgeColor)
          h.edges.material.opacity = cfg.edgeOpacity
        }
        h.edges.material.needsUpdate = true
      }
    }
    for (const fh of rt.fieldHandles) {
      fh.mesh.material.blending = isLight ? THREE.NormalBlending : THREE.AdditiveBlending
      fh.mesh.material.opacity = Math.min(0.88, fh.baseOpacity * (isLight ? 1.35 : 1.0))
      fh.mesh.material.needsUpdate = true
    }
    syncUnitShellModeHandles(rt.partHandles, shellModeRef.current, wireframeRef.current, curTheme)
    rt.setContinuous(showFieldRef.current && rt.fieldHandles.length > 0)
    rt.requestRender()
  }, [unit])

  // Smoothly update WebGL studio background, grid, hemisphere lighting, CAD edges & EM field blending on theme/surface toggle
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return
    const cfg = getThreeStudioTheme(theme)
    const isLight = theme === 'light'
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

    const seenMeshMats = new Set<THREE.MeshStandardMaterial>()
    const seenEdgeMats = new Set<THREE.LineBasicMaterial>()
    for (const h of rt.partHandles) {
      if (!seenMeshMats.has(h.mesh.material)) {
        seenMeshMats.add(h.mesh.material)
        applyThemeMaterialColor(h.mesh.material, theme)
      }
      if (!seenEdgeMats.has(h.edges.material)) {
        seenEdgeMats.add(h.edges.material)
        const edgeData = h.edges.material.userData as {
          hasCustomEdgeColor?: boolean
          baseEdgeColor?: string
          baseEdgeOpacity?: number
        }
        if (edgeData.hasCustomEdgeColor && edgeData.baseEdgeColor) {
          h.edges.material.color.set(edgeData.baseEdgeColor)
          const baseOp = typeof edgeData.baseEdgeOpacity === 'number' ? edgeData.baseEdgeOpacity : 0.52
          h.edges.material.opacity = isLight ? Math.min(0.84, Math.max(baseOp, cfg.edgeOpacity)) : baseOp
        } else {
          h.edges.material.color.set(cfg.edgeColor)
          h.edges.material.opacity = cfg.edgeOpacity
        }
        h.edges.material.needsUpdate = true
      }
    }
    for (const fh of rt.fieldHandles) {
      fh.mesh.material.blending = isLight ? THREE.NormalBlending : THREE.AdditiveBlending
      fh.mesh.material.opacity = Math.min(0.88, fh.baseOpacity * (isLight ? 1.35 : 1.0))
      fh.mesh.material.needsUpdate = true
    }
    syncUnitShellModeHandles(rt.partHandles, shellModeRef.current, wireframeRef.current, theme)
    rt.requestRender()
  }, [theme, uiSurface])

  // Instant toggle sync for 3-State Shell Mode (Closed / Ghost / Cutaway), EM Field, and Wireframe
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return

    rt.fieldGroup.visible = showField
    syncUnitShellModeHandles(rt.partHandles, shellMode, wireframe, themeRef.current)
    rt.setContinuous(showField && rt.fieldHandles.length > 0)
    rt.requestRender()
  }, [shellMode, showField, wireframe])

  const handleSelectPreset = useCallback((preset: CameraPreset) => {
    setActivePreset(preset)
    activePresetRef.current = preset
    userOrbitedRef.current = false
    const rt = runtimeRef.current
    if (!rt) return
    lastFitAspectRef.current = rt.camera.aspect
    applyCameraPreset(
      rt.camera,
      rt.controls,
      latestBboxRef.current,
      preset,
      focusPortFaceRef.current,
    )
    rt.requestRender()
  }, [])

  const hudInfo = useMemo(() => buildUnitHudInfo(unit), [unit])
  const modeBadge = unit.mode_label || hudInfo.defaultMode
  const isCompact = viewportSize.width < 420 || viewportSize.height < 260
  const leftHudFull = `${hudInfo.kindTitle} · ${hudInfo.dimSummary}`
  const freqLabel =
    unit.f_res_mhz !== undefined && Number.isFinite(unit.f_res_mhz)
      ? unit.f_res_mhz >= 10000
        ? `f₀=${(unit.f_res_mhz / 1000).toFixed(3)} GHz`
        : `f₀=${unit.f_res_mhz.toFixed(1)} MHz`
      : null
  const quLabel =
    unit.unloaded_q !== undefined && Number.isFinite(unit.unloaded_q)
      ? `Qᵤ=${Math.round(unit.unloaded_q).toLocaleString()}`
      : null
  const rightHudFull = [
    modeBadge,
    unit.coupling_label && unit.coupling_label !== modeBadge ? unit.coupling_label : null,
    freqLabel,
    quLabel,
  ]
    .filter(Boolean)
    .join(' | ')

  return (
    <div
      className={`relative w-full h-full min-h-[180px] overflow-hidden rounded-lg border select-none ${className}`}
      style={{
        borderColor: 'var(--ln)',
        background: 'radial-gradient(circle at 50% 42%, var(--vp3d-bg-top), var(--vp3d-bg-bot))',
      }}
    >
      <div ref={mountRef} className="w-full h-full" />

      {/* WebGL Fallback Overlay */}
      {webglError && (
        <div
          className="absolute inset-0 flex flex-col items-center justify-center gap-2 px-4 text-center"
          style={{ background: 'var(--s0)' }}
        >
          <Box className="w-8 h-8" style={{ color: 'var(--t4)' }} />
          <p className="text-xs" style={{ color: 'var(--er-tx)' }}>
            WebGL 视图不可用: {webglError}
          </p>
        </div>
      )}

      {/* Top Floating Toolbar: Camera Presets + Cutaway / EM Field / Wireframe + HUD Toggle (.rf-3d-hud) */}
      {!webglError && (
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
                <div
                  className="inline-flex items-center gap-0.5"
                  role="group"
                  aria-label="壳体显示模式"
                >
                  {(
                    [
                      { id: 'closed', label: '封闭', icon: Eye },
                      { id: 'ghost', label: '半透', icon: Eye },
                      { id: 'cutaway', label: '剖切', icon: EyeOff },
                    ] as const
                  ).map((m) => {
                    const Icon = m.icon
                    const active = shellMode === m.id
                    const modeTitle = !supportsCutaway
                      ? '当前平面微带结构无需腔体剖切'
                      : unit.kind === 'waveguide_siw'
                        ? `SIW 顶层铜箔: ${m.label}显示`
                        : `腔体壳体: ${m.label}模式`
                    return (
                      <button
                        key={m.id}
                        type="button"
                        disabled={!supportsCutaway}
                        onClick={() => setShellMode(m.id)}
                        title={modeTitle}
                        aria-pressed={active}
                        className={`rf-3d-hud-btn inline-flex items-center gap-0.5 ${
                          !supportsCutaway
                            ? 'opacity-40 cursor-not-allowed'
                            : active
                              ? m.id === 'cutaway'
                                ? 'warn-on'
                                : 'on'
                              : ''
                        }`}
                      >
                        {m.id === 'cutaway' && <Icon className="w-3 h-3" />}
                        <span>{m.label}</span>
                      </button>
                    )
                  })}
                </div>

                <button
                  type="button"
                  onClick={() => setShowField((prev) => !prev)}
                  title="显示或隐藏谐振驻波电场(暖色)与磁场(青色)分布"
                  className={`rf-3d-hud-btn inline-flex items-center gap-1 ${showField ? 'err-on' : ''}`}
                >
                  <Activity className="w-3 h-3" />
                  {!isCompact && '电磁场'}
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

      {/* Bottom Engineering HUD Readout (.rf-3d-hud) */}
      {!webglError && hudVisible && (
        <div
          className={`absolute ${isCompact ? 'bottom-1.5 left-1.5 right-1.5 flex-nowrap gap-1.5 text-[10px]' : 'bottom-2.5 left-2.5 right-2.5 flex-wrap gap-2 text-[11px]'} flex items-center justify-between pointer-events-none font-mono tabular-nums`}
        >
          <div
            title={leftHudFull}
            className={`rf-3d-hud inline-flex ${isCompact ? 'flex-nowrap min-w-0 flex-1 overflow-hidden px-2 py-0.5' : 'flex-wrap gap-1.5 px-2.5 py-1 max-w-full'} items-center rounded-md`}
          >
            {isCompact ? (
              <span className="truncate font-medium">
                <span className="font-sans font-semibold" style={{ color: 'var(--ac-tx)' }}>
                  {hudInfo.kindTitle}
                </span>
                <span className="rf-3d-hud-muted"> · </span>
                <span>{hudInfo.dimSummary}</span>
              </span>
            ) : (
              <>
                <span className="font-sans font-semibold" style={{ color: 'var(--ac-tx)' }}>
                  {hudInfo.kindTitle}
                </span>
                <span className="rf-3d-hud-muted">·</span>
                <span className="font-medium">{hudInfo.dimSummary}</span>
              </>
            )}
          </div>

          <div
            title={rightHudFull}
            className={`rf-3d-hud inline-flex ${isCompact ? 'flex-nowrap shrink-0 max-w-[46%] overflow-hidden px-2 py-0.5' : 'flex-wrap gap-1.5 px-2.5 py-1'} items-center rounded-md`}
          >
            {isCompact ? (
              <span className="truncate font-semibold" style={{ color: 'var(--wa-tx)' }}>
                {rightHudFull}
              </span>
            ) : (
              <>
                <span className="font-semibold" style={{ color: 'var(--wa-tx)' }}>
                  {modeBadge}
                </span>
                {unit.coupling_label && unit.coupling_label !== modeBadge && (
                  <>
                    <span className="rf-3d-hud-muted">|</span>
                    <span className="font-semibold" style={{ color: 'var(--ac-tx)' }}>
                      {unit.coupling_label}
                    </span>
                  </>
                )}
                {freqLabel && (
                  <>
                    <span className="rf-3d-hud-muted">|</span>
                    <span className="font-medium" style={{ color: 'var(--ac-tx)' }}>
                      {freqLabel}
                    </span>
                  </>
                )}
                {quLabel && (
                  <>
                    <span className="rf-3d-hud-muted">|</span>
                    <span className="font-semibold" style={{ color: 'var(--ok-tx)' }}>
                      {quLabel}
                    </span>
                  </>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

export default ResonatorUnit3DViewer
