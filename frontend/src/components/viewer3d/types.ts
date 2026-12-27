import type * as THREE from 'three'
import type { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { ScrewKinematicBinding, Semantic3DTarget } from '../../lib/partIdSemantics'

export type { Semantic3DTarget } from '../../lib/partIdSemantics'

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

export type ShellDisplayMode = 'closed' | 'ghost' | 'cutaway'
export type SectionClipAxis = 'off' | 'x' | 'y' | 'z'

export interface Filter3DViewerProps {
  sceneData: Filter3DSceneData | null
  className?: string
  cutaway?: boolean
  defaultCutaway?: boolean
  defaultShellMode?: ShellDisplayMode
  onShellModeChange?: (mode: ShellDisplayMode) => void
  hoveredResonatorIdx?: number | null
  hoveredCouplingPair?: [number, number] | null
  hoveredPortIdx?: number | null
  focusTarget?: Semantic3DTarget | null
  focusRequestSeq?: number
  liveScrewDepthsMm?: number[] | null
  liveIrisScrewDepthsMm?: Record<string, number> | null
  onHoverResonator?: (idx: number | null) => void
  onHoverCouplingPair?: (pair: [number, number] | null) => void
  onHoverPort?: (idx: number | null) => void
  onClearFocusTarget?: () => void
  onPickTarget?: (target: Semantic3DTarget | null) => void
}

export type CameraPreset = 'iso' | 'top' | 'front' | 'side' | 'bottom'

export interface PartRenderHandle {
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

export interface CameraFocusTween {
  startMs: number
  durationMs: number
  fromPos: THREE.Vector3
  toPos: THREE.Vector3
  fromTarget: THREE.Vector3
  toTarget: THREE.Vector3
}

export interface ViewerRuntime {
  renderer: THREE.WebGLRenderer
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  hemiLight: THREE.HemisphereLight
  bgTexture: THREE.Texture | null
  modelGroup: THREE.Group
  helperGroup: THREE.Group
  sectionGroup: THREE.Group
  clipPlane: THREE.Plane
  clipActive: boolean
  gridSpec: { span: number; divisions: number; pos: [number, number, number] } | null
  partHandles: PartRenderHandle[]
  pickedHandle: PartRenderHandle | null
  highlightMaterial: THREE.MeshStandardMaterial | null
  hoverMaterialPool: Map<THREE.MeshStandardMaterial, THREE.MeshStandardMaterial>
  focusMaterialPool: Map<THREE.MeshStandardMaterial, THREE.MeshStandardMaterial>
  cameraTween: CameraFocusTween | null
  userOrbitedSinceFocus: boolean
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

export interface SemanticPartClusterCandidate {
  id: string
  cutaway_hide?: boolean
  semanticTarget: Semantic3DTarget | null
  positions: ArrayLike<number>
  zOffsetMm?: number
}

export interface MatchedTargetCluster {
  matchedPartIds: string[]
  matchedCount: number
  bbox: Filter3DBoundingBox
  center: [number, number, number]
  requiresCutaway: boolean
}

export interface FocusCameraPlacementInput {
  clusterBbox: Filter3DBoundingBox
  sceneBbox: Filter3DBoundingBox
  currentCameraPos: [number, number, number]
  currentTarget: [number, number, number]
  fovDeg: number
  aspect: number
  requiresCutaway?: boolean
  focusTarget?: Semantic3DTarget | null
}

export interface FocusCameraPlacement {
  target: [number, number, number]
  position: [number, number, number]
  distance: number
}

export interface ScenePortSectionCenters {
  port1: [number, number, number] | null
  port2: [number, number, number] | null
  preferredAxis: 'x' | 'y' | 'z'
}

export interface PickedPartInfo {
  id: string
  name: string
  category: string
  material: string
  dimsMm: [number, number, number]
}
