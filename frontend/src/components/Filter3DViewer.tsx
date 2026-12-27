import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { type Semantic3DTarget, semanticTargetsEqual } from '../lib/partIdSemantics'
import { computePartDimensionsMm, createVisibilityRenderLoop } from '../lib/renderVisibility'
import { createStudioBackground, getThreeStudioTheme } from '../lib/threeTheme'
import { useFilterStore } from '../store/useFilterStore'
import {
  applyFilter3DCameraPreset,
  frameRuntimeSemanticTarget,
  raycastRuntimeVisibleHandle,
  serializeSemanticTarget,
  syncDynamicCameraNear,
  syncRuntimeViewportResize,
} from './viewer3d/cameraAndFocus'
import {
  applyPickedHighlight,
  clearPickedHighlight,
  clearRuntimeSceneResources,
  computeSceneTopologySignature,
  disposeFilter3DObjectTree,
  populateRuntimeSceneMeshes,
  syncHoverHighlights,
  syncRuntimeThemeMaterials,
} from './viewer3d/materials'
import {
  computeScenePortSectionCenters,
  resolveParseContext,
  syncLiveScrewTranslations,
  syncShellAndClippingState,
} from './viewer3d/screwsAndSection'
import type {
  CameraPreset,
  Filter3DViewerProps,
  PickedPartInfo,
  SectionClipAxis,
  ShellDisplayMode,
  ViewerRuntime,
} from './viewer3d/types'
import { ViewerHudOverlays } from './viewer3d/ViewerHudOverlays'

export * from './viewer3d/types'
export * from './viewer3d/materials'
export * from './viewer3d/screwsAndSection'
export * from './viewer3d/cameraAndFocus'
export * from './viewer3d/ViewerHudOverlays'

export function Filter3DViewer({
  sceneData,
  className = '',
  cutaway: controlledCutaway,
  defaultCutaway,
  defaultShellMode,
  onShellModeChange,
  hoveredResonatorIdx,
  hoveredCouplingPair,
  hoveredPortIdx,
  focusTarget,
  focusRequestSeq,
  liveScrewDepthsMm,
  liveIrisScrewDepthsMm,
  onHoverResonator,
  onHoverCouplingPair,
  onHoverPort,
  onClearFocusTarget,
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
    hoveredPortIdx ??
    (localHoveredTarget?.kind === 'port' ? localHoveredTarget.index : null)

  const externalHoveredResRef = useRef<number | null>(externalHoveredResonatorIdx ?? null)
  const externalHoveredCoupRef = useRef<[number, number] | null>(hoveredCouplingPair ?? null)
  const externalHoveredPortRef = useRef<number | null>(hoveredPortIdx ?? null)
  externalHoveredResRef.current = externalHoveredResonatorIdx ?? null
  externalHoveredCoupRef.current = hoveredCouplingPair ?? null
  externalHoveredPortRef.current = hoveredPortIdx ?? null

  const effectiveHoveredResRef = useRef<number | null>(effectiveHoveredResonatorIdx ?? null)
  const effectiveHoveredCoupRef = useRef<[number, number] | null>(effectiveHoveredCouplingPair)
  const effectiveHoveredPortRef = useRef<number | null>(effectiveHoveredPortIdx)
  effectiveHoveredResRef.current = effectiveHoveredResonatorIdx ?? null
  effectiveHoveredCoupRef.current = effectiveHoveredCouplingPair
  effectiveHoveredPortRef.current = effectiveHoveredPortIdx

  const focusTargetRef = useRef<Semantic3DTarget | null>(focusTarget ?? null)
  focusTargetRef.current = focusTarget ?? null

  const hasHoveredResPropRef = useRef(hoveredResonatorIdx !== undefined)
  hasHoveredResPropRef.current = hoveredResonatorIdx !== undefined
  const onHoverResonatorRef = useRef(onHoverResonator)
  onHoverResonatorRef.current = onHoverResonator
  const onHoverCouplingPairRef = useRef(onHoverCouplingPair)
  onHoverCouplingPairRef.current = onHoverCouplingPair
  const onHoverPortRef = useRef(onHoverPort)
  onHoverPortRef.current = onHoverPort
  const onClearFocusTargetRef = useRef(onClearFocusTarget)
  onClearFocusTargetRef.current = onClearFocusTarget
  const onPickTargetRef = useRef(onPickTarget)
  onPickTargetRef.current = onPickTarget
  const storeSetHoveredResRef = useRef(storeSetHoveredResonatorIdx)
  storeSetHoveredResRef.current = storeSetHoveredResonatorIdx
  const liveScrewDepthsRef = useRef(liveScrewDepthsMm)
  liveScrewDepthsRef.current = liveScrewDepthsMm
  const liveIrisScrewDepthsRef = useRef(liveIrisScrewDepthsMm)
  liveIrisScrewDepthsRef.current = liveIrisScrewDepthsMm

  const [activePreset, setActivePreset] = useState<CameraPreset>('iso')
  const [shellMode, setShellModeState] = useState<ShellDisplayMode>(() => {
    if (defaultShellMode) return defaultShellMode
    if (controlledCutaway !== undefined) return controlledCutaway ? 'cutaway' : 'closed'
    if (defaultCutaway !== undefined) return defaultCutaway ? 'cutaway' : 'closed'
    return 'cutaway'
  })
  const onShellModeChangeRef = useRef(onShellModeChange)
  onShellModeChangeRef.current = onShellModeChange
  const setShellMode = useCallback((next: ShellDisplayMode) => {
    setShellModeState(next)
    onShellModeChangeRef.current?.(next)
  }, [])

  useEffect(() => {
    if (controlledCutaway === undefined) return
    setShellModeState((prev) => {
      if (controlledCutaway) {
        return prev === 'closed' ? 'cutaway' : prev
      }
      return 'closed'
    })
  }, [controlledCutaway])

  const [wireframe, setWireframe] = useState<boolean>(false)
  const [sectionPopoverOpen, setSectionPopoverOpen] = useState<boolean>(false)
  const [sectionAxis, setSectionAxis] = useState<SectionClipAxis>('off')
  const [sectionPosMm, setSectionPosMm] = useState<number>(0)
  const [sectionFlip, setSectionFlip] = useState<boolean>(false)

  const shellModeRef = useRef<ShellDisplayMode>(shellMode)
  shellModeRef.current = shellMode
  const wireframeRef = useRef<boolean>(wireframe)
  wireframeRef.current = wireframe
  const sectionAxisRef = useRef<SectionClipAxis>(sectionAxis)
  sectionAxisRef.current = sectionAxis
  const sectionPosRef = useRef<number>(sectionPosMm)
  sectionPosRef.current = sectionPosMm
  const sectionFlipRef = useRef<boolean>(sectionFlip)
  sectionFlipRef.current = sectionFlip
  const lastAppliedFocusRef = useRef<{
    seq: number
    targetKey: string
    topologySig: string
  } | null>(null)
  const [hudVisible, setHudVisible] = useState<boolean>(true)
  const [viewportSize, setViewportSize] = useState<{ width: number; height: number }>({
    width: 640,
    height: 360,
  })
  const [webglError, setWebglError] = useState<string | null>(null)
  const [pickedPart, setPickedPart] = useState<PickedPartInfo | null>(null)

  const hasCutawayParts = useMemo(
    () => Boolean(sceneData?.parts.some((p) => p.cutaway_hide)),
    [sceneData],
  )
  const portSectionCenters = useMemo(
    () => computeScenePortSectionCenters(sceneData),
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
    if (
      controlledCutaway !== undefined ||
      defaultShellMode !== undefined ||
      defaultCutaway !== undefined
    ) {
      return
    }
    if (kindChanged) {
      setShellModeState(
        sceneData.filter_kind === 'coaxial_cavity' || hasCutawayParts ? 'cutaway' : 'closed',
      )
    } else if (gainedCutaway) {
      setShellModeState('cutaway')
    }
  }, [sceneData, hasCutawayParts, controlledCutaway, defaultShellMode, defaultCutaway])

  // Keep sectionPosMm clamped within current sceneData bounding box along active sectionAxis
  useEffect(() => {
    if (!sceneData || sectionAxis === 'off') return
    const axIdx = sectionAxis === 'x' ? 0 : sectionAxis === 'y' ? 1 : 2
    const lo = sceneData.bounding_box_mm.min[axIdx]
    const hi = sceneData.bounding_box_mm.max[axIdx]
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return
    setSectionPosMm((prev) => {
      if (!Number.isFinite(prev) || prev < lo || prev > hi) {
        return 0.5 * (lo + hi)
      }
      return prev
    })
  }, [sceneData, sectionAxis])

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
    renderer.localClippingEnabled = true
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
    disposeFilter3DObjectTree(roomEnv)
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
    const sectionGroup = new THREE.Group()
    scene.add(helperGroup)
    scene.add(modelGroup)
    scene.add(sectionGroup)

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
      sectionGroup,
      clipPlane: new THREE.Plane(new THREE.Vector3(0, 1, 0), 0),
      clipActive: false,
      gridSpec: null,
      partHandles: [],
      pickedHandle: null,
      highlightMaterial: null,
      hoverMaterialPool: new Map(),
      focusMaterialPool: new Map(),
      cameraTween: null,
      userOrbitedSinceFocus: false,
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
      setViewportSize((prev) =>
        prev.width === w && prev.height === h ? prev : { width: w, height: h },
      )
      syncRuntimeViewportResize(runtime, w, h)
    })
    resizeObserver.observe(container)

    // On-demand WebGL render loop: renders while orbiting/damping or on explicit invalidation,
    // dropping idle GPU usage to ~0% when viewing static 3D geometry.
    visLoop = createVisibilityRenderLoop({
      element: container,
      onDemand: true,
      onFrame: () => {
        let tweenActive = false
        if (runtime.cameraTween) {
          const tw = runtime.cameraTween
          const elapsed = Math.max(0, performance.now() - tw.startMs)
          const rawT = tw.durationMs > 0 ? Math.min(1, elapsed / tw.durationMs) : 1
          const easeT = 1 - Math.pow(1 - rawT, 3)
          camera.position.lerpVectors(tw.fromPos, tw.toPos, easeT)
          controls.target.lerpVectors(tw.fromTarget, tw.toTarget, easeT)
          syncDynamicCameraNear(camera, controls, runtime.prevDiag ?? 20)
          if (rawT >= 1) {
            runtime.cameraTween = null
          } else {
            tweenActive = true
          }
        }
        const moved = controls.update()
        renderer.render(scene, camera)
        return tweenActive || moved
      },
    })

    const onControlsChange = () => {
      syncDynamicCameraNear(camera, controls, runtime.prevDiag ?? 20)
      visLoop?.requestRender()
    }
    const onControlsStart = () => {
      runtime.cameraTween = null
      runtime.userOrbited = true
      runtime.userOrbitedSinceFocus = true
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
      const nextPort =
        externalHoveredPortRef.current ??
        (target?.kind === 'port' ? target.index : null)
      effectiveHoveredResRef.current = nextRes
      effectiveHoveredCoupRef.current = nextCoup
      effectiveHoveredPortRef.current = nextPort
      if (
        syncHoverHighlights(
          runtime,
          nextRes,
          nextCoup,
          nextPort,
          focusTargetRef.current,
        )
      ) {
        runtime.requestRender()
      }
      const emitRes =
        onHoverResonatorRef.current ??
        (!hasHoveredResPropRef.current ? storeSetHoveredResRef.current : undefined)
      if (target?.kind === 'resonator') {
        emitRes?.(target.index)
        onHoverCouplingPairRef.current?.(null)
        onHoverPortRef.current?.(null)
      } else if (target?.kind === 'coupling') {
        emitRes?.(null)
        onHoverCouplingPairRef.current?.(target.pair)
        onHoverPortRef.current?.(null)
      } else if (target?.kind === 'port') {
        emitRes?.(null)
        onHoverCouplingPairRef.current?.(null)
        onHoverPortRef.current?.(target.index)
      } else {
        emitRes?.(null)
        onHoverCouplingPairRef.current?.(null)
        onHoverPortRef.current?.(null)
      }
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
      const matched = raycastRuntimeVisibleHandle(
        runtime,
        raycaster,
        pointerNdc,
        ev.clientX,
        ev.clientY,
        shellModeRef.current,
      )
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
      const matched = raycastRuntimeVisibleHandle(
        runtime,
        raycaster,
        pointerNdc,
        ev.clientX,
        ev.clientY,
        shellModeRef.current,
      )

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
        focusTargetRef.current,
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
        disposeFilter3DObjectTree(nextRoom)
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
        onHoverPortRef.current?.(null)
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
      runtime.cameraTween = null
      clearRuntimeSceneResources(runtime)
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
    syncRuntimeThemeMaterials(rt, theme, mountRef.current, shellModeRef.current)
  }, [theme, uiSurface])

  // Rebuild BufferGeometry meshes & floor grid whenever sceneData updates,
  // preserving camera orbit & re-binding pickedPart when filter_kind, order & scale stay coherent.
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return

    const prevPickedId = rt.pickedHandle?.part.id ?? null
    clearRuntimeSceneResources(rt)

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

    const parseCtx = resolveParseContext(sceneData)
    const { bbox, diag } = populateRuntimeSceneMeshes(
      rt,
      sceneData,
      parseCtx,
      themeRef.current,
      shellModeRef.current,
      wireframeRef.current,
    )

    rt.bbox = bbox
    syncShellAndClippingState(
      rt,
      shellModeRef.current,
      wireframeRef.current,
      themeRef.current,
      sectionAxisRef.current,
      sectionPosRef.current,
      sectionFlipRef.current,
    )

    // Re-bind previously picked part by part.id across live updates if still present & visible
    if (prevPickedId) {
      const rebound = rt.partHandles.find(
        (h) => h.part.id === prevPickedId && h.mesh.visible,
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

    // Apply in-place hover/focus highlights & 60fps live screw offsets immediately on freshly built scene
    syncHoverHighlights(
      rt,
      effectiveHoveredResRef.current,
      effectiveHoveredCoupRef.current,
      effectiveHoveredPortRef.current,
      focusTargetRef.current,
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
      rt.cameraTween = null
      rt.userOrbitedSinceFocus = false
      const defaultPreset: CameraPreset = 'iso'
      setActivePreset(defaultPreset)
      rt.activePreset = defaultPreset
      rt.userOrbited = false
      rt.lastFitAspect = rt.camera.aspect
      applyFilter3DCameraPreset(rt.camera, rt.controls, bbox, defaultPreset)
    } else {
      syncDynamicCameraNear(rt.camera, rt.controls, diag)
    }

    rt.requestRender()
    // Apply initial cutaway/wireframe visibility via current state values; dynamic toggles handled below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneData])

  const executeFocusFraming = useCallback(
    (target: Semantic3DTarget) => {
      const rt = runtimeRef.current
      if (!rt || !sceneData) return false
      return frameRuntimeSemanticTarget({
        rt,
        sceneData,
        target,
        hasCutawayParts,
        getShellMode: () => shellModeRef.current,
        applyAutoShellMode: (nextMode) => {
          shellModeRef.current = nextMode
          syncShellAndClippingState(
            rt,
            nextMode,
            wireframeRef.current,
            themeRef.current,
            sectionAxisRef.current,
            sectionPosRef.current,
            sectionFlipRef.current,
          )
          syncHoverHighlights(
            rt,
            effectiveHoveredResRef.current,
            effectiveHoveredCoupRef.current,
            effectiveHoveredPortRef.current,
            target,
          )
          setShellMode(nextMode)
        },
      })
    },
    [sceneData, hasCutawayParts, setShellMode],
  )

  // Frame matched 3D part cluster & auto-cutaway lid whenever focusTarget/focusRequestSeq triggers or sceneData finishes building
  useEffect(() => {
    const rt = runtimeRef.current
    if (!focusTarget) {
      lastAppliedFocusRef.current = null
      if (rt) {
        rt.cameraTween = null
        rt.userOrbitedSinceFocus = false
      }
      return
    }
    if (!rt || !sceneData || rt.partHandles.length === 0) return

    const seq = focusRequestSeq ?? 0
    const targetKey = serializeSemanticTarget(focusTarget)
    const topologySig = computeSceneTopologySignature(sceneData)
    const prev = lastAppliedFocusRef.current
    const shouldFrame =
      !prev ||
      prev.seq !== seq ||
      prev.targetKey !== targetKey ||
      prev.topologySig !== topologySig ||
      !rt.userOrbitedSinceFocus

    if (!shouldFrame) return
    if (executeFocusFraming(focusTarget)) {
      lastAppliedFocusRef.current = { seq, targetKey, topologySig }
    }
  }, [focusTarget, focusRequestSeq, sceneData, executeFocusFraming])

  // Non-destructive in-place emissive highlight (#f59e0b hover / #06b6d4 linked focus) for resonator / coupling pair / port
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt || rt.partHandles.length === 0) return
    if (
      syncHoverHighlights(
        rt,
        effectiveHoveredResonatorIdx,
        effectiveHoveredCouplingPair,
        effectiveHoveredPortIdx,
        focusTarget,
      )
    ) {
      rt.requestRender()
    }
  }, [
    effectiveHoveredResonatorIdx,
    effectiveHoveredCouplingPair,
    effectiveHoveredPortIdx,
    focusTarget,
  ])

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

  // Synchronize 3-State Shell Mode (Closed / Ghost / Cutaway), Section Clipping Plane & Wireframe without rebuilding geometries
  useEffect(() => {
    const rt = runtimeRef.current
    if (!rt) return
    if (rt.pickedHandle && shellMode === 'cutaway' && rt.pickedHandle.part.cutaway_hide) {
      clearPickedHighlight(rt)
      setPickedPart(null)
      onPickTargetRef.current?.(null)
    }
    syncShellAndClippingState(
      rt,
      shellMode,
      wireframe,
      themeRef.current,
      sectionAxis,
      sectionPosMm,
      sectionFlip,
    )
    syncHoverHighlights(
      rt,
      effectiveHoveredResRef.current,
      effectiveHoveredCoupRef.current,
      effectiveHoveredPortRef.current,
      focusTargetRef.current,
    )
    rt.requestRender()
  }, [shellMode, wireframe, sectionAxis, sectionPosMm, sectionFlip])

  const handleSelectSectionAxis = useCallback(
    (nextAxis: SectionClipAxis) => {
      setSectionAxis(nextAxis)
      if (nextAxis !== 'off' && sceneData) {
        const axIdx = nextAxis === 'x' ? 0 : nextAxis === 'y' ? 1 : 2
        const lo = sceneData.bounding_box_mm.min[axIdx]
        const hi = sceneData.bounding_box_mm.max[axIdx]
        if (Number.isFinite(lo) && Number.isFinite(hi)) {
          setSectionPosMm(0.5 * (lo + hi))
        }
      }
    },
    [sceneData],
  )

  const handleJumpSectionToPort = useCallback(
    (portCenter: [number, number, number] | null) => {
      if (!portCenter || !sceneData) return
      const activeAxis: 'x' | 'y' | 'z' =
        sectionAxis === 'off' ? portSectionCenters.preferredAxis : sectionAxis
      if (sectionAxis === 'off') {
        setSectionAxis(activeAxis)
      }
      const axIdx = activeAxis === 'x' ? 0 : activeAxis === 'y' ? 1 : 2
      const lo = sceneData.bounding_box_mm.min[axIdx]
      const hi = sceneData.bounding_box_mm.max[axIdx]
      const clamped = Math.min(hi, Math.max(lo, portCenter[axIdx]))
      setSectionPosMm(clamped)
    },
    [sceneData, sectionAxis, portSectionCenters.preferredAxis],
  )

  const handleSelectPreset = useCallback(
    (preset: CameraPreset) => {
      setActivePreset(preset)
      const rt = runtimeRef.current
      if (!rt || !sceneData) return
      rt.cameraTween = null
      rt.bbox = sceneData.bounding_box_mm
      rt.activePreset = preset
      rt.userOrbited = false
      rt.userOrbitedSinceFocus = true
      rt.lastFitAspect = rt.camera.aspect
      applyFilter3DCameraPreset(rt.camera, rt.controls, sceneData.bounding_box_mm, preset)
      rt.requestRender()
    },
    [sceneData],
  )

  const handleToggleSectionPopover = useCallback(() => {
    setSectionPopoverOpen((prev) => !prev)
  }, [])

  const handleToggleWireframe = useCallback(() => {
    setWireframe((prev) => !prev)
  }, [])

  const handleToggleSectionFlip = useCallback(() => {
    setSectionFlip((prev) => !prev)
  }, [])

  const handleDismissFocusTarget = useCallback(() => {
    const rt = runtimeRef.current
    if (rt) {
      rt.cameraTween = null
    }
    onClearFocusTargetRef.current?.()
  }, [])

  const handleClearPickedPart = useCallback(() => {
    const rt = runtimeRef.current
    if (rt) {
      clearPickedHighlight(rt)
      syncHoverHighlights(
        rt,
        effectiveHoveredResRef.current,
        effectiveHoveredCoupRef.current,
        effectiveHoveredPortRef.current,
        focusTargetRef.current,
      )
      rt.requestRender()
    }
    setPickedPart(null)
    onPickTargetRef.current?.(null)
  }, [])

  return (
    <div
      className={`relative w-full h-full min-h-[200px] overflow-hidden rounded-lg border select-none ${className}`}
      style={{
        borderColor: 'var(--ln)',
        background: 'radial-gradient(circle at 50% 42%, var(--vp3d-bg-top), var(--vp3d-bg-bot))',
      }}
    >
      <div ref={mountRef} className="w-full h-full" />

      <ViewerHudOverlays
        sceneData={sceneData}
        webglError={webglError}
        viewportSize={viewportSize}
        hudVisible={hudVisible}
        activePreset={activePreset}
        shellMode={shellMode}
        hasCutawayParts={hasCutawayParts}
        wireframe={wireframe}
        sectionPopoverOpen={sectionPopoverOpen}
        sectionAxis={sectionAxis}
        sectionPosMm={sectionPosMm}
        sectionFlip={sectionFlip}
        portSectionCenters={portSectionCenters}
        focusTarget={focusTarget}
        pickedPart={pickedPart}
        onSelectPreset={handleSelectPreset}
        onSelectShellMode={setShellMode}
        onToggleSectionPopover={handleToggleSectionPopover}
        onToggleWireframe={handleToggleWireframe}
        onSetHudVisible={setHudVisible}
        onSelectSectionAxis={handleSelectSectionAxis}
        onToggleSectionFlip={handleToggleSectionFlip}
        onChangeSectionPosMm={setSectionPosMm}
        onJumpSectionToPort={handleJumpSectionToPort}
        onDismissFocusTarget={handleDismissFocusTarget}
        onClearPickedPart={handleClearPickedPart}
      />
    </div>
  )
}

export default Filter3DViewer
