import type * as THREE from 'three'
import type { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'

export type ResonatorUnitKind =
  | 'coaxial'
  | 'coaxial_dual_iris'
  | 'microstrip'
  | 'lpf'
  | 'waveguide_rect'
  | 'waveguide_circular'
  | 'waveguide_siw'

export type CavityCrossSection = 'square' | 'circular'
export type PostCrossSection = 'circular' | 'square'
export type ResonatorPostStyle =
  | 'straight_rod'
  | 'top_hat_disk'
  | 'hollow_post'
  | 'stepped_sir'
  | 't_shaped_sir'
export type PortTapStyle = 'direct_tap' | 'capacitive_probe' | 'inductive_loop'
export type PortMountFace = 'side_wall' | 'end_wall' | 'bottom_floor'
export type CrossCouplingStyle =
  | 'capacitive_probe'
  | 'reversed_post'
  | 'coupling_screw_window'
  | 'inductive_iris'
  | 'interdigital_inline'

export interface ResonatorUnit3DSpec {
  kind: ResonatorUnitKind
  material?: string // 'silver' | 'copper' | 'gold' | 'aluminum' | 'brass' (housing)
  resonator_material?: string // optional separate resonator post/rod material (defaults to housing material)
  screw_material?: string // 'silver' | 'invar_silver' | 'copper' | 'brass' | 'stainless_steel'
  // Coaxial combline unit
  outer_diameter_mm?: number
  inner_diameter_mm?: number
  rod_length_mm?: number
  cavity_height_mm?: number
  tuning_gap_mm?: number
  tuning_screw_depth_mm?: number
  // Coaxial cavity & resonator post structure (Calibration Step 1)
  cross_section?: CavityCrossSection // default 'square'
  cavity_corner_radius_mm?: number // optional square-cavity internal corner fillet (default 0 = sharp 90° right angle)
  post_cross_section?: PostCrossSection // default 'circular'
  post_style?: ResonatorPostStyle // default 'straight_rod'
  top_hat_diameter_mm?: number // for 'top_hat_disk', 'stepped_sir', & 't_shaped_sir'
  top_hat_thickness_mm?: number // for 'top_hat_disk', 'stepped_sir', & 't_shaped_sir'
  hollow_bore_diameter_mm?: number // for 'hollow_post'
  hollow_bore_depth_mm?: number // open bore depth from top of hollow_post (leaves solid base = rodLen - boreDepth at bottom)
  tuning_screw_diameter_mm?: number // default 3.0
  // Phase 1 coaxial top-end ceramic ring loading
  top_diel_enabled?: boolean
  top_diel_od_mm?: number
  top_diel_id_mm?: number
  top_diel_thickness_mm?: number
  top_diel_er?: number
  // Coaxial I/O Tap structure & position (Calibration Step 2)
  tap_style?: PortTapStyle // default undefined -> existing weak-coupling SMA probes; when set, render detailed feed structure!
  port_face?: PortMountFace // default 'side_wall'
  tap_height_mm?: number // height along resonator post for direct_tap / probe / loop
  port_height_mm?: number // External SMA bulkhead & wall insulator height above cavity floor (defaults to tap_height_mm when omitted)
  probe_gap_mm?: number // distance from resonator for capacitive_probe
  loop_area_mm2?: number // loop size for inductive_loop
  // V5 50-ohm Sintered Glass Bead + Integral CNC Tap Arm + Outer Wall Thickness
  wallThicknessMm?: number
  coverThicknessMm?: number
  sideWallThicknessMm?: number
  portWallThicknessMm?: number
  feedthroughPreset?: string
  feedthroughPinDiameterMm?: number
  feedthroughDielDiameterMm?: number
  feedthroughSleeveDiameterMm?: number
  feedthroughDielectric?: 'corning_7070' | 'sealing_glass_48' | 'ptfe' | 'custom'
  feedthroughPinProtrusionMm?: number
  tapConnectionStyle?: 'integral_arm' | 'bent_pin'
  tapArmWidthMm?: number
  tapArmThicknessMm?: number
  tapWallClearanceMm?: number
  cross_pen_mm?: number
  // Dual-cavity iris coupling unit (Calibration Step 3, kind === 'coaxial_dual_iris')
  cavity_width_mm?: number // optional dual-cavity pocket width (falls back to outer_diameter_mm)
  channel_mode?: 'iris_septum' | 'open_channel' // wall-less open-channel interdigital mode
  post_spacing_mm?: number // center-to-center spacing for open_channel dual preview
  right_rod_length_mm?: number // optional right-cavity rod length override in dual preview
  right_tuning_screw_depth_mm?: number // optional right-cavity screw depth override in dual preview
  iris_thickness_mm?: number // septum wall thickness (default 3.0)
  iris_height_mm?: number // optional septum iris window height
  iris_screw_diameter_mm?: number // optional coupling screw diameter override (defaults to tuning_screw_diameter_mm)
  iris_coupling_screw_depth_mm?: number // coupling tuning screw depth into iris window (default 0)
  cross_coupling_style?: CrossCouplingStyle // 'capacitive_probe' | 'reversed_post' | 'coupling_screw_window' | 'inductive_iris'
  coupling_label?: string // e.g. 'M[1,2] · k=0.034'
  // Microstrip coupled-line unit
  width_mm?: number
  gap_mm?: number
  length_mm?: number
  height_mm?: number
  er?: number
  feed_width_mm?: number
  // Stepped-impedance LPF unit cell (High-Z inductor + Low-Z capacitor)
  w_high_mm?: number
  l_high_mm?: number
  w_low_mm?: number
  l_low_mm?: number
  // Waveguide / SIW unit
  a_mm?: number
  b_mm?: number
  cavity_length_mm?: number
  iris_width_mm?: number
  radius_mm?: number
  dual_mode?: boolean
  a_siw_mm?: number
  via_diameter_mm?: number
  via_pitch_mm?: number
  // Live resonance metadata for subtle HUD readout
  f_res_mhz?: number
  unloaded_q?: number
  mode_label?: string
}

export type UnitShellMode = 'closed' | 'ghost' | 'cutaway'

export interface ResonatorUnit3DViewerProps {
  unit: ResonatorUnit3DSpec
  className?: string
  defaultCutaway?: boolean
  defaultShellMode?: UnitShellMode
}

export type CameraPreset = 'iso' | 'top' | 'front' | 'side' | 'bottom'
export type VisibilityMode = 'always' | 'cutaway_only' | 'closed_only'

export interface BoundingBox3D {
  min: [number, number, number]
  max: [number, number, number]
  size: [number, number, number]
}

export interface CadPartHandle {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>
  edges: THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>
  visibilityMode: VisibilityMode
}

export interface FieldAnimHandle {
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>
  baseOpacity: number
  phaseOffset: number
  pulseScale: [number, number, number]
}

export interface ViewerRuntime {
  renderer: THREE.WebGLRenderer
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  hemiLight: THREE.HemisphereLight
  bgTexture: THREE.Texture | null
  modelGroup: THREE.Group
  fieldGroup: THREE.Group
  helperGroup: THREE.Group
  gridSpec: { span: number; divisions: number; pos: [number, number, number] } | null
  partHandles: CadPartHandle[]
  fieldHandles: FieldAnimHandle[]
  requestRender: () => void
  setContinuous: (enabled: boolean) => void
  disposables: Array<{ dispose: () => void }>
}

export interface ConductorPalette {
  housingColor: string
  resonatorColor: string
  metalness: number
  roughness: number
  resonatorMetalness: number
  resonatorRoughness: number
}

export interface AddCadPartOptions {
  color: string
  metalness?: number
  roughness?: number
  opacity?: number
  edgeColor?: string
  edgeOpacity?: number
  visibilityMode?: VisibilityMode
  renderOrder?: number
  doubleSide?: boolean
}

export interface SceneBuilderCtx {
  modelGroup: THREE.Group
  fieldGroup: THREE.Group
  partHandles: CadPartHandle[]
  fieldHandles: FieldAnimHandle[]
  wireframe: boolean
  cutaway: boolean
  shellMode?: UnitShellMode
  bbox: THREE.Box3
}

export interface CoaxialPostAssemblyMetrics {
  isSquarePost: boolean
  hasScrew: boolean
  rPostBase: number
  rCapTop: number
  rScrew: number
  rScrewClear: number
  bossRadius: number
  bossHeight: number
  zPostTop: number
  zScrewTip: number
  liveGap: number
  radiusAtZ: (z: number) => number
}
