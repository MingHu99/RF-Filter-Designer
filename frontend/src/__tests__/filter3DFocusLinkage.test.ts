import * as THREE from 'three'
import type { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { describe, expect, it } from 'vitest'
import {
  computeFocusCameraPlacement,
  computeMatchedTargetCluster,
  computeScenePortSectionCenters,
  computeSectionClippingPlane,
  type Filter3DBoundingBox,
  type Filter3DSceneData,
  formatSemanticFocusLabel,
  resolveCutawayButtonCopy,
  selectPenetratingRaycastHandle,
  type SemanticPartClusterCandidate,
} from '../components/Filter3DViewer'
import {
  matchesSemanticHover,
  parsePartIdSemantics,
  semanticTargetsEqual,
} from '../lib/partIdSemantics'
import { buildCoaxialDualIrisUnit, buildCoaxialUnit } from '../lib/three/builders/coaxialUnitBuilders'
import { applyCameraPreset, disposeObjectTree } from '../lib/three/builders/scenePrimitives'
import { buildUnitHudInfo } from '../lib/three/builders/unitHud'
import type { SceneBuilderCtx } from '../lib/three/builders/unitTypes'

function makeBoxPositions(
  min: [number, number, number],
  max: [number, number, number],
): Float32Array {
  return new Float32Array([
    min[0], min[1], min[2],
    max[0], min[1], min[2],
    max[0], max[1], min[2],
    min[0], max[1], min[2],
    min[0], min[1], max[2],
    max[0], min[1], max[2],
    max[0], max[1], max[2],
    min[0], max[1], max[2],
  ])
}

describe('Filter3DViewer semantic target framing, cutaway, ghost shell & section clipping helpers', () => {
  const sampleParts: SemanticPartClusterCandidate[] = [
    {
      id: 'housing_outer',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('housing_outer'),
      positions: makeBoxPositions([0, -15, 0], [100, 15, 30]),
    },
    {
      id: 'housing_lid_top',
      cutaway_hide: true,
      semanticTarget: parsePartIdSemantics('housing_lid_top'),
      positions: makeBoxPositions([0, -15, 30], [100, 15, 33]),
    },
    {
      id: 'port_in',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('port_in'),
      positions: makeBoxPositions([-8, -3, 10], [0, 3, 16]),
    },
    {
      id: 'tap_riser_in',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('tap_riser_in'),
      positions: makeBoxPositions([0, -1, 8], [7, 1, 13]),
    },
    {
      id: 'port_out',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('port_out'),
      positions: makeBoxPositions([100, -3, 10], [108, 3, 16]),
    },
    {
      id: 'tap_riser_out',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('tap_riser_out'),
      positions: makeBoxPositions([93, -1, 8], [100, 1, 13]),
    },
    {
      id: 'resonator_2',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('resonator_2'),
      positions: makeBoxPositions([33, -4, 3], [41, 4, 23]),
    },
    {
      id: 'tuning_screw_2',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('tuning_screw_2'),
      positions: makeBoxPositions([35, -2, 25], [39, 2, 34]),
      zOffsetMm: -1.5,
    },
    {
      id: 'iris_wall_2',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('iris_wall_2'),
      positions: makeBoxPositions([49, -15, 3], [51, 15, 30]),
    },
    {
      id: 'iris_coupling_screw_2_3',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('iris_coupling_screw_2_3'),
      positions: makeBoxPositions([48.5, -1.5, 22], [51.5, 1.5, 34]),
    },
    {
      id: 'cross_probe_1_4',
      cutaway_hide: false,
      semanticTarget: parsePartIdSemantics('cross_probe_1_4'),
      positions: makeBoxPositions([15, -8, 18], [85, -6, 20]),
    },
  ]

  it('parses resonator, coupling, port, loop_bracket, and split circular-WG _cut part IDs', () => {
    expect(parsePartIdSemantics('resonator_2')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('tuning_screw_2')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('wg_circ_cav_2_barrel_cut')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('iris_wall_2')).toEqual({ kind: 'coupling', pair: [2, 3] })
    expect(parsePartIdSemantics('cross_probe_2_3')).toEqual({ kind: 'coupling', pair: [2, 3] })
    expect(parsePartIdSemantics('port_1')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('port_in_pin')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('port1_tap_arm_root')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('port2_loop_bracket_post')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('loop_bracket_in')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('loop_bracket_2')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('wg_circ_stub_2_cut')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('tap_riser_out')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('feedthrough_2')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('housing_lid_top')).toBeNull()
    expect(parsePartIdSemantics('housing_wall_port_pad_1')).toBeNull()

    expect(
      semanticTargetsEqual(
        { kind: 'coupling', pair: [2, 3] },
        { kind: 'coupling', pair: [3, 2] },
      ),
    ).toBe(true)
    expect(matchesSemanticHover({ kind: 'port', index: 2 }, null, null, 2)).toBe(true)
  })

  it('computes combined bounding box & auto-cutaway requirement for resonator cluster (rod + live screw offset)', () => {
    const cluster = computeMatchedTargetCluster(
      sampleParts,
      { kind: 'resonator', index: 2 },
      true,
    )
    expect(cluster).not.toBeNull()
    expect(cluster?.matchedPartIds).toEqual(['resonator_2', 'tuning_screw_2'])
    expect(cluster?.matchedCount).toBe(2)
    expect(cluster?.bbox.min).toEqual([33, -4, 3])
    expect(cluster?.bbox.max).toEqual([41, 4, 32.5])
    expect(cluster?.center).toEqual([37, 0, 17.75])
    expect(cluster?.requiresCutaway).toBe(true)
  })

  it('computes combined bounding box for coupling pair cluster (iris wall + coupling screw) even with reversed pair input', () => {
    const cluster = computeMatchedTargetCluster(
      sampleParts,
      { kind: 'coupling', pair: [3, 2] },
      true,
    )
    expect(cluster).not.toBeNull()
    expect(cluster?.matchedPartIds).toEqual(['iris_wall_2', 'iris_coupling_screw_2_3'])
    expect(cluster?.matchedCount).toBe(2)
    expect(cluster?.bbox.min).toEqual([48.5, -15, 3])
    expect(cluster?.bbox.max).toEqual([51.5, 15, 34])
    expect(cluster?.requiresCutaway).toBe(true)
  })

  it('enables interior cutaway automatically when focusing Port 1 or Port 2 so Z-tap brackets are exposed', () => {
    const cluster = computeMatchedTargetCluster(
      sampleParts,
      { kind: 'port', index: 1 },
      true,
    )
    expect(cluster).not.toBeNull()
    expect(cluster?.matchedPartIds).toEqual(['port_in', 'tap_riser_in'])
    expect(cluster?.matchedCount).toBe(2)
    expect(cluster?.bbox.min).toEqual([-8, -3, 8])
    expect(cluster?.bbox.max).toEqual([7, 3, 16])
    expect(cluster?.requiresCutaway).toBe(true)
  })

  it('handles empty-match and null target edge cases cleanly with null return', () => {
    expect(computeMatchedTargetCluster(sampleParts, null, true)).toBeNull()
    expect(
      computeMatchedTargetCluster(sampleParts, { kind: 'resonator', index: 99 }, true),
    ).toBeNull()
    expect(
      computeMatchedTargetCluster([], { kind: 'port', index: 1 }, false),
    ).toBeNull()
  })

  it('formats focus HUD labels & cutaway copy accurately for cavity, microstrip, and SIW families', () => {
    expect(
      formatSemanticFocusLabel({ kind: 'resonator', index: 2 }, 2, 'coaxial_cavity'),
    ).toBe('已联动定位: R2 谐振腔 (2 部件)')
    expect(
      formatSemanticFocusLabel({ kind: 'coupling', pair: [2, 3] }, 1, 'coaxial_cavity'),
    ).toBe('已联动定位: M2,3 耦合窗')
    expect(
      formatSemanticFocusLabel({ kind: 'coupling', pair: [1, 4] }, 2, 'coaxial_cavity'),
    ).toBe('已联动定位: M1,4 交叉耦合 (2 部件)')
    expect(
      formatSemanticFocusLabel({ kind: 'port', index: 1 }, 1, 'coaxial_cavity'),
    ).toBe('已联动定位: Port 1 端口')
    expect(
      formatSemanticFocusLabel({ kind: 'resonator', index: 3 }, 1, 'microstrip_hairpin'),
    ).toBe('已联动定位: R3 谐振器')
    expect(
      formatSemanticFocusLabel({ kind: 'resonator', index: 2 }, 1, 'siw_cavity'),
    ).toBe('已联动定位: R2 谐振器')
    expect(
      formatSemanticFocusLabel({ kind: 'coupling', pair: [1, 2] }, 1, 'siw_cavity'),
    ).toBe('已联动定位: M1,2 耦合区')
    expect(resolveCutawayButtonCopy('siw_cavity', true, false).label).toBe('剖切顶铜')
  })

  it('frames matched cluster closer than full-scene distance and frames Port 2 (+X) from unobstructed -X/-Y cutaway side', () => {
    const sceneBbox: Filter3DBoundingBox = {
      min: [0, -15, 0],
      max: [100, 15, 32],
      size: [100, 30, 32],
    }
    const r2Cluster = computeMatchedTargetCluster(
      sampleParts,
      { kind: 'resonator', index: 2 },
      true,
    )!
    const placement = computeFocusCameraPlacement({
      clusterBbox: r2Cluster.bbox,
      sceneBbox,
      currentCameraPos: [160, -180, 140],
      currentTarget: [50, 0, 16],
      fovDeg: 40,
      aspect: 1.5,
      requiresCutaway: true,
    })

    expect(placement.target).toEqual(r2Cluster.center)
    for (const v of [...placement.position, ...placement.target, placement.distance]) {
      expect(Number.isFinite(v)).toBe(true)
    }
    const initialDist = Math.hypot(160 - 50, -180 - 0, 140 - 16)
    expect(placement.distance).toBeLessThan(initialDist)

    // Port 2 at +X: camera MUST NOT sit behind opaque +X end wall (position[0] < target[0] and position[1] < sceneBbox.min[1])
    const p2Cluster = computeMatchedTargetCluster(
      sampleParts,
      { kind: 'port', index: 2 },
      true,
    )!
    const p2Placement = computeFocusCameraPlacement({
      clusterBbox: p2Cluster.bbox,
      sceneBbox,
      currentCameraPos: [160, -180, 140],
      currentTarget: [50, 0, 16],
      fovDeg: 40,
      aspect: 1.5,
      requiresCutaway: true,
      focusTarget: { kind: 'port', index: 2 },
    })
    expect(p2Placement.position[0]).toBeLessThan(p2Placement.target[0])
    expect(p2Placement.position[1]).toBeLessThan(sceneBbox.min[1])
    expect(p2Placement.position[2]).toBeGreaterThan(p2Placement.target[2])
  })

  it('penetrates cutaway_hide housing walls in ghost mode and computes X/Y/Z section planes + Port 1/2 section centers', () => {
    const opaqueCutawayFrontWall = {
      part: {
        id: 'housing_wall_front',
        name: 'Front Wall',
        category: 'housing',
        material: 'silver',
        color: '#94a3b8',
        opacity: 1.0,
        cutaway_hide: true,
      },
      semanticTarget: null,
    }
    const internalTapBracket = {
      part: {
        id: 'port1_tap_arm_root',
        name: 'Z-Tap Bracket',
        category: 'bracket',
        material: 'copper',
        color: '#e5b869',
        opacity: 1.0,
        cutaway_hide: false,
      },
      semanticTarget: { kind: 'port' as const, index: 1 },
    }
    expect(
      selectPenetratingRaycastHandle([opaqueCutawayFrontWall, internalTapBracket], 'ghost'),
    ).toBe(internalTapBracket)
    expect(
      selectPenetratingRaycastHandle([opaqueCutawayFrontWall, internalTapBracket], 'closed'),
    ).toBe(opaqueCutawayFrontWall)

    // Section clipping planes face canonical Iso camera (+X, -Y, +Z) by default and invert cleanly on flip
    const px = computeSectionClippingPlane('x', 12.5, false)
    expect(px).toEqual({ normal: [-1, 0, 0], constant: 12.5 })
    expect(computeSectionClippingPlane('x', 12.5, true)).toEqual({
      normal: [1, 0, 0],
      constant: -12.5,
    })
    expect(computeSectionClippingPlane('y', -3.0, false)).toEqual({
      normal: [0, 1, 0],
      constant: 3.0,
    })
    expect(computeSectionClippingPlane('z', 15.0, false)).toEqual({
      normal: [0, 0, -1],
      constant: 15.0,
    })

    const mockScene: Filter3DSceneData = {
      filter_kind: 'coaxial_cavity',
      order: 4,
      bounding_box_mm: { min: [-10, -25, -3], max: [90, 15, 25], size: [100, 40, 28] },
      total_triangles: 24,
      watertight: true,
      metadata: { port_face: 'side_wall' },
      parts: [
        {
          id: 'port1_feed',
          name: 'Port 1 Feed',
          category: 'port',
          material: 'gold',
          color: '#facc15',
          opacity: 1,
          cutaway_hide: false,
          positions: Array.from(makeBoxPositions([8, -25, 7], [12, -15, 11])),
          indices: [0, 1, 2],
        },
        {
          id: 'port2_feed',
          name: 'Port 2 Feed',
          category: 'port',
          material: 'gold',
          color: '#facc15',
          opacity: 1,
          cutaway_hide: false,
          positions: Array.from(makeBoxPositions([78, -25, 7], [82, -15, 11])),
          indices: [0, 1, 2],
        },
      ],
    }
    const centers = computeScenePortSectionCenters(mockScene)
    expect(centers.preferredAxis).toBe('x')
    expect(centers.port1).toEqual([10, -20, 9])
    expect(centers.port2).toEqual([80, -20, 9])
  })
})

describe('Stage ② ResonatorUnit3DViewer port-aware cutaway, monolithic Z-tap extrusion & HUD upgrades', () => {
  const mkCtx = (): SceneBuilderCtx => ({
    modelGroup: new THREE.Group(),
    fieldGroup: new THREE.Group(),
    partHandles: [],
    fieldHandles: [],
    wireframe: false,
    cutaway: true,
    bbox: new THREE.Box3(),
  })

  it('opens +X side on end_wall, scales mmWave side_wall stub, cuts bottom_floor window, and builds monolithic Z-bracket', () => {
    for (const crossSection of ['square', 'circular'] as const) {
      for (const portFace of ['end_wall', 'side_wall', 'bottom_floor'] as const) {
        const ctx = mkCtx()
        buildCoaxialUnit(ctx, {
          kind: 'coaxial',
          cross_section: crossSection,
          outer_diameter_mm: portFace === 'side_wall' ? 3.2 : 18.0,
          inner_diameter_mm: portFace === 'side_wall' ? 0.9 : 5.2,
          rod_length_mm: portFace === 'side_wall' ? 2.4 : 13.5,
          cavity_height_mm: portFace === 'side_wall' ? 3.0 : 18.0,
          post_style: 'top_hat_disk',
          top_hat_diameter_mm: portFace === 'side_wall' ? 1.45 : 8.4,
          top_hat_thickness_mm: portFace === 'side_wall' ? 0.45 : 2.2,
          tap_style: 'direct_tap',
          tapConnectionStyle: 'integral_arm',
          port_face: portFace,
          tap_height_mm: portFace === 'side_wall' ? 1.7 : 9.5,
          port_height_mm: portFace === 'side_wall' ? 1.0 : 5.5,
          feedthroughPreset: portFace === 'side_wall' ? 'bead_020_mmwave' : 'bead_038',
        })
        expect(ctx.partHandles.length).toBeGreaterThan(8)
        // Base 4 cyan H-field rings are suppressed when tap_style is active so Z-tap is unobstructed
        expect(ctx.fieldHandles.length).toBeLessThanOrEqual(4)
        // Warm champagne-bronze (#e5b869) monolithic Z-bracket is emitted on wall mounts
        if (portFace !== 'bottom_floor') {
          const hasChampagneZBracket = ctx.partHandles.some(
            (h) =>
              (h.mesh.material.userData as { baseColorHex?: string }).baseColorHex === '#e5b869',
          )
          expect(hasChampagneZBracket).toBe(true)
        } else {
          // Bottom-floor splits floor into closed_only full floor + cutaway_only windowed floor
          expect(ctx.partHandles.some((h) => h.visibilityMode === 'cutaway_only')).toBe(true)
          expect(ctx.partHandles.some((h) => h.visibilityMode === 'closed_only')).toBe(true)
        }
        disposeObjectTree(ctx.modelGroup)
        disposeObjectTree(ctx.fieldGroup)
      }
    }

    // Step 3 dual-cavity cutaway removes reflective top lid completely (zero cutaway_only lid at z >= 18!)
    const dualCtx = mkCtx()
    buildCoaxialDualIrisUnit(dualCtx, {
      kind: 'coaxial_dual_iris',
      cavity_width_mm: 18,
      inner_diameter_mm: 5.5,
      rod_length_mm: 13.5,
      cavity_height_mm: 18,
      iris_width_mm: 8.5,
    })
    const hasCutawayOnlyTopLid = dualCtx.partHandles.some((h) => {
      if (h.visibilityMode !== 'cutaway_only') return false
      h.mesh.geometry.computeBoundingBox()
      return (h.mesh.geometry.boundingBox?.min.z ?? 0) >= 17.5
    })
    expect(hasCutawayOnlyTopLid).toBe(false)
    disposeObjectTree(dualCtx.modelGroup)
    disposeObjectTree(dualCtx.fieldGroup)
  })

  it('uses Z字一体支架 & SIW h/εr HUD labels and supports Side/Bottom/end_wall camera presets', () => {
    const coaxHud = buildUnitHudInfo({
      kind: 'coaxial',
      tap_style: 'direct_tap',
      tapConnectionStyle: 'integral_arm',
      port_face: 'end_wall',
      tap_height_mm: 8.0,
      port_height_mm: 5.5,
    })
    expect(coaxHud.dimSummary).toContain('Z字一体支架')
    expect(coaxHud.dimSummary).not.toContain('落地抽头台')

    const siwHud = buildUnitHudInfo({
      kind: 'waveguide_siw',
      a_siw_mm: 12.4,
      cavity_length_mm: 13.5,
      height_mm: 0.508,
      er: 3.55,
      via_diameter_mm: 0.6,
      via_pitch_mm: 1.1,
    })
    expect(siwHud.dimSummary).toContain('h=0.508 mm (εr=3.55)')

    const cam = new THREE.PerspectiveCamera(40, 1.5, 0.05, 5000)
    const ctrl = {
      target: new THREE.Vector3(),
      update: () => true,
    } as unknown as OrbitControls
    const box = {
      min: [-10, -10, 0] as [number, number, number],
      max: [10, 14, 20] as [number, number, number],
      size: [20, 24, 20] as [number, number, number],
    }
    applyCameraPreset(cam, ctrl, box, 'side')
    expect(cam.position.x).toBeGreaterThan(ctrl.target.x + 20)
    applyCameraPreset(cam, ctrl, box, 'bottom')
    expect(cam.position.z).toBeLessThan(ctrl.target.z - 20)
    applyCameraPreset(cam, ctrl, box, 'iso', 'end_wall')
    expect(cam.position.x - ctrl.target.x).toBeGreaterThan(Math.abs(cam.position.y - ctrl.target.y) * 2)
  })
})
