import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { describe, expect, it } from 'vitest'
import {
  applyFilter3DCameraPreset,
  computeDynamicCameraNear,
  computePortraitOrbitScaleFactor,
  computeSceneTopologySignature,
  createPartMaterial,
  deformSplitBarrelScrewPositions,
  disposeFilter3DObjectTree,
  isPcbSubstratePart,
  isWhiteDielectricEdgePart,
  lookupBaselineCouplingScrewDepth,
  resolveCutawayButtonCopy,
  selectPenetratingRaycastHandle,
  syncDynamicCameraNear,
} from '../components/Filter3DViewer'
import {
  isSplitBarrelScrewPart,
  matchesSemanticHover,
  parsePartIdSemantics,
  parseScrewPartBinding,
  semanticTargetsEqual,
} from '../lib/partIdSemantics'
import {
  buildCoaxialDualIrisUnit,
  buildCoaxialUnit,
} from '../lib/three/builders/coaxialUnitBuilders'
import {
  buildMicrostripUnit,
  buildWaveguideCircularUnit,
  buildWaveguideRectUnit,
  buildWaveguideSiwUnit,
} from '../lib/three/builders/planarAndWaveguideBuilders'
import { buildUnitHudInfo } from '../lib/three/builders/unitHud'
import {
  addCadPart,
  applyCameraPreset,
  buildPanelWithCircularHole,
  disposeObjectTree,
  makeVerticalCylinder,
} from '../lib/three/builders/scenePrimitives'
import type { SceneBuilderCtx } from '../lib/three/builders/unitTypes'
import {
  getThreeStudioTheme,
  resolveStudioGradientStops,
  resolveThemedMaterialColor,
} from '../lib/threeTheme'

describe('partIdSemantics across all 15 RF filter families', () => {
  it('parses coaxial cavity resonators, SIR sub-parts, tuning screws, and top-load ceramics', () => {
    expect(parsePartIdSemantics('resonator_1')).toEqual({ kind: 'resonator', index: 1 })
    expect(parsePartIdSemantics('resonator_3_top_hat')).toEqual({ kind: 'resonator', index: 3 })
    expect(parsePartIdSemantics('resonator_4_sir_step')).toEqual({ kind: 'resonator', index: 4 })
    expect(parsePartIdSemantics('resonator_2_cup_ne')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('tuning_screw_5')).toEqual({ kind: 'resonator', index: 5 })
    expect(parsePartIdSemantics('top_load_ceramic_2')).toEqual({ kind: 'resonator', index: 2 })
  })

  it('parses coaxial inline, folded, box_grid, cul_de_sac, and CT couplings while skipping solid walls', () => {
    expect(parsePartIdSemantics('iris_wall_1_back')).toEqual({ kind: 'coupling', pair: [1, 2] })
    expect(parsePartIdSemantics('iris_wall_3_outer')).toEqual({ kind: 'coupling', pair: [3, 4] })
    expect(parsePartIdSemantics('iris_coupling_screw_2_3')).toEqual({ kind: 'coupling', pair: [2, 3] })
    expect(parsePartIdSemantics('cross_coupling_screw_4_1')).toEqual({ kind: 'coupling', pair: [1, 4] })
    expect(parsePartIdSemantics('cross_probe_1_4_col_1')).toEqual({ kind: 'coupling', pair: [1, 4] })
    expect(parsePartIdSemantics('cross_bushing_1_4_2')).toEqual({ kind: 'coupling', pair: [1, 4] })
    expect(parsePartIdSemantics('box_iris_1_3_hi')).toEqual({ kind: 'coupling', pair: [1, 3] })
    expect(parsePartIdSemantics('box_coupling_screw_2_4')).toEqual({ kind: 'coupling', pair: [2, 4] })
    expect(parsePartIdSemantics('cds_iris_y_2_4_left')).toEqual({ kind: 'coupling', pair: [2, 4] })
    expect(parsePartIdSemantics('cds_coupling_screw_1_3')).toEqual({ kind: 'coupling', pair: [1, 3] })
    expect(parsePartIdSemantics('ct_iris_x_1_3_hi')).toEqual({ kind: 'coupling', pair: [1, 3] })
    expect(parsePartIdSemantics('ct_coupling_screw_1_2')).toEqual({ kind: 'coupling', pair: [1, 2] })

    // Solid uncoupled walls & housing fillets must return null
    expect(parsePartIdSemantics('box_rail_wall_1_3_solid')).toBeNull()
    expect(parsePartIdSemantics('cds_wall_x_1_2_solid')).toBeNull()
    expect(parsePartIdSemantics('ct_wall_y_2_3_solid')).toBeNull()
    expect(parsePartIdSemantics('cavity_1_corner_ne')).toBeNull()
    expect(parsePartIdSemantics('cavity_2_fillet_sw')).toBeNull()
  })

  it('parses all 8 planar microstrip topologies (coupled_line, hairpin, open_loop, interdigital, stub_lc, stepped_lpf, radial_stub, spiral_lc)', () => {
    expect(parsePartIdSemantics('hairpin_2')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('open_loop_4')).toEqual({ kind: 'resonator', index: 4 })
    expect(parsePartIdSemantics('interdigital_3')).toEqual({ kind: 'resonator', index: 3 })
    expect(parsePartIdSemantics('stub_lc_resonator_1')).toEqual({ kind: 'resonator', index: 1 })
    expect(parsePartIdSemantics('ground_via_2')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('lpf_section_5')).toEqual({ kind: 'resonator', index: 5 })
    expect(parsePartIdSemantics('ind_line_1')).toEqual({ kind: 'resonator', index: 1 })
    expect(parsePartIdSemantics('radial_stub_2_top')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('radial_hub_2')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('t_stub_cap_4')).toEqual({ kind: 'resonator', index: 4 })
    expect(parsePartIdSemantics('loop_inductor_3')).toEqual({ kind: 'resonator', index: 3 })
    expect(parsePartIdSemantics('shunt_cap_pad_2')).toEqual({ kind: 'resonator', index: 2 })

    expect(parsePartIdSemantics('port_in')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('coupled_arm_in')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('tap_riser_out')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('port_2_tap_neck')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('dielectric_substrate')).toBeNull()
    expect(parsePartIdSemantics('shield_wall_front')).toBeNull()
  })

  it('parses SIW cavities, etched cross-coupling slots, and feed ports', () => {
    expect(parsePartIdSemantics('siw_cavity_top_1')).toEqual({ kind: 'resonator', index: 1 })
    expect(parsePartIdSemantics('siw_cavity_top_4_2')).toEqual({ kind: 'resonator', index: 4 })
    expect(parsePartIdSemantics('siw_cross_slot_1', { order: 4 })).toEqual({
      kind: 'coupling',
      pair: [1, 4],
    })
    expect(parsePartIdSemantics('siw_cross_slot_1', { order: 3 })).toEqual({
      kind: 'coupling',
      pair: [1, 3],
    })
    expect(parsePartIdSemantics('port1_taper')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('port2_coax_probe')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('siw_via_fence')).toBeNull()
  })

  it('parses rectangular & circular waveguide cavities, irises, tuners, and flanges', () => {
    expect(parsePartIdSemantics('wg_iris_1', { order: 4 })).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('wg_iris_3', { order: 4 })).toEqual({
      kind: 'coupling',
      pair: [2, 3],
    })
    expect(parsePartIdSemantics('wg_iris_5', { order: 4 })).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('wg_turnaround_iris_2_3')).toEqual({
      kind: 'coupling',
      pair: [2, 3],
    })
    expect(parsePartIdSemantics('wg_cross_iris_1_4')).toEqual({ kind: 'coupling', pair: [1, 4] })
    expect(parsePartIdSemantics('wg_cross_cap_probe_1_4')).toEqual({
      kind: 'coupling',
      pair: [1, 4],
    })
    expect(parsePartIdSemantics('wg_circ_cav_2_barrel')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('wg_circ_cav_2_tuner_v')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('wg_circ_cav_2_tuner_v_seat')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('wg_circ_cav_2_tuner_h')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('wg_circ_cav_2_tuner_45')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('wg_folded_flange_pos_y')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('wg_folded_flange_neg_y')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('wg_circ_iris_2', { order: 3 })).toEqual({
      kind: 'coupling',
      pair: [1, 2],
    })
    expect(parsePartIdSemantics('wg_circ_port2_flange')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('wg_circ_cradle_base')).toBeNull()
  })

  it('parses dielectric resonator, bandstop notch, and 3-port diplexer parts', () => {
    expect(parsePartIdSemantics('dr_puck_3')).toEqual({ kind: 'resonator', index: 3 })
    expect(parsePartIdSemantics('dr_support_3')).toEqual({ kind: 'resonator', index: 3 })
    expect(parsePartIdSemantics('dr_tuner_disc_3')).toEqual({ kind: 'resonator', index: 3 })
    expect(parsePartIdSemantics('dr_tuner_stem_3')).toEqual({ kind: 'resonator', index: 3 })
    expect(parsePartIdSemantics('dr_iris_2_3')).toEqual({ kind: 'coupling', pair: [2, 3] })
    expect(parsePartIdSemantics('dr_cross_probe_1_4')).toEqual({ kind: 'coupling', pair: [1, 4] })
    expect(parsePartIdSemantics('dr_port2_ptfe_insulator')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('dr_housing_lid_2')).toBeNull()

    expect(parsePartIdSemantics('bs_resonator_2')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('bs_tuning_screw_2')).toEqual({ kind: 'resonator', index: 2 })
    expect(parsePartIdSemantics('bs_ms_stub_4')).toEqual({ kind: 'resonator', index: 4 })
    expect(parsePartIdSemantics('bs_port1_barrel')).toEqual({ kind: 'port', index: 1 })
    expect(parsePartIdSemantics('bs_cav_1_lid_2')).toBeNull()

    expect(parsePartIdSemantics('diplexer_low_res_2', { lowOrder: 4 })).toEqual({
      kind: 'resonator',
      index: 2,
    })
    expect(parsePartIdSemantics('dip_low_tuning_screw_3', { lowOrder: 4 })).toEqual({
      kind: 'resonator',
      index: 3,
    })
    expect(parsePartIdSemantics('diplexer_high_res_2', { lowOrder: 4 })).toEqual({
      kind: 'resonator',
      index: 6,
    })
    expect(parsePartIdSemantics('dip_high_tuning_screw_1', { lowOrder: 4 })).toEqual({
      kind: 'resonator',
      index: 5,
    })
    expect(parsePartIdSemantics('diplexer_high_iris_1_2_pos', { lowOrder: 4 })).toEqual({
      kind: 'coupling',
      pair: [5, 6],
    })
    expect(parsePartIdSemantics('diplexer_port3_high_barrel')).toEqual({ kind: 'port', index: 3 })
    expect(parsePartIdSemantics('dip_housing_lid_3')).toBeNull()
    expect(parsePartIdSemantics('lid_bolt_4')).toBeNull()
  })

  it('parses Z-axis screw bindings and matches semantic hover targets accurately', () => {
    expect(parseScrewPartBinding('tuning_screw_2')).toEqual({
      kind: 'resonator_screw',
      index: 2,
    })
    expect(parseScrewPartBinding('dr_tuner_disc_1')).toEqual({
      kind: 'resonator_screw',
      index: 1,
    })
    expect(parseScrewPartBinding('dip_high_tuning_screw_2', { lowOrder: 3 })).toEqual({
      kind: 'resonator_screw',
      index: 5,
    })
    expect(parseScrewPartBinding('iris_coupling_screw_2_3')).toEqual({
      kind: 'coupling_screw',
      pair: [2, 3],
      pairKey: '2-3',
    })
    expect(parseScrewPartBinding('box_coupling_screw_3_1')).toEqual({
      kind: 'coupling_screw',
      pair: [1, 3],
      pairKey: '1-3',
    })
    expect(parseScrewPartBinding('resonator_1')).toBeNull()

    const r2 = parsePartIdSemantics('resonator_2')
    const c14 = parsePartIdSemantics('cross_probe_1_4_col_1')
    const p2 = parsePartIdSemantics('wg_folded_flange_neg_y')
    expect(matchesSemanticHover(r2, 2, null)).toBe(true)
    expect(matchesSemanticHover(r2, 1, null)).toBe(false)
    expect(matchesSemanticHover(c14, null, [4, 1])).toBe(true)
    expect(matchesSemanticHover(c14, null, [1, 2])).toBe(false)
    expect(matchesSemanticHover(p2, null, null, 2)).toBe(true)
    expect(matchesSemanticHover(p2, null, null, 1)).toBe(false)
    expect(semanticTargetsEqual(r2, { kind: 'resonator', index: 2 })).toBe(true)
    expect(semanticTargetsEqual(c14, { kind: 'coupling', pair: [1, 4] })).toBe(true)
  })
})

describe('Round 2 Track A 3D Viewer & Unit Builder Regressions', () => {
  it('resolves baseline coupling screw depths without double-shift and distinguishes PCB vs white dielectric edges', () => {
    const meta = {
      iris_coupling_screw_depth_mm: 0,
      iris_screw_depths_mm: [1.8, 2.4, 1.8],
      iris_screw_depths_by_pair: { '1-2': 1.8, '2-3': 2.4, '3-4': 1.8, '1-4': 2.5 },
    }
    expect(lookupBaselineCouplingScrewDepth(meta, [1, 2])).toBeCloseTo(1.8, 5)
    expect(lookupBaselineCouplingScrewDepth(meta, [4, 1])).toBeCloseTo(2.5, 5)

    expect(
      isPcbSubstratePart({ id: 'dielectric_substrate', category: 'substrate', material: 'rogers_4350b' }),
    ).toBe(true)
    expect(
      isPcbSubstratePart({ id: 'dr_support_1', category: 'substrate', material: 'quartz' }),
    ).toBe(false)
    expect(
      isWhiteDielectricEdgePart({ id: 'dr_port1_ptfe_insulator', category: 'substrate', material: 'ptfe' }),
    ).toBe(true)
    expect(getThreeStudioTheme('light').dielectricEdgeColor).toBe('#475569')
    expect(resolveThemedMaterialColor('#f8fafc', 0.03, 'light')).toBe('#d5dfec')
    expect(resolveThemedMaterialColor('#065f46', 0.04, 'light')).toBe('#065f46')

    const sigInline = computeSceneTopologySignature({
      filter_kind: 'siw_cavity',
      order: 4,
      bounding_box_mm: { min: [0, 0, 0], max: [10, 10, 1], size: [10, 10, 1] },
      total_triangles: 12,
      watertight: true,
      metadata: { layout: 'inline', cavity_shape: 'rectangular' },
      parts: [],
    })
    const sigFolded = computeSceneTopologySignature({
      filter_kind: 'siw_cavity',
      order: 4,
      bounding_box_mm: { min: [0, 0, 0], max: [10, 10, 1], size: [10, 10, 1] },
      total_triangles: 12,
      watertight: true,
      metadata: { layout: 'folded_cq', cavity_shape: 'hexagonal' },
      parts: [],
    })
    expect(sigInline).not.toBe(sigFolded)
  })

  it('builds suspended bottom_floor direct_tap arm, +X circular waveguide unit, and dual-iris lintel/cross_pen', () => {
    const mkCtx = (): SceneBuilderCtx => ({
      modelGroup: new THREE.Group(),
      fieldGroup: new THREE.Group(),
      partHandles: [],
      fieldHandles: [],
      wireframe: false,
      cutaway: true,
      bbox: new THREE.Box3(),
    })

    // 1. bottom_floor + direct_tap: tap arm is suspended around zTap (never grounded at zFloorTop)
    const ctxFloor = mkCtx()
    buildCoaxialUnit(ctxFloor, {
      kind: 'coaxial',
      outer_diameter_mm: 24,
      inner_diameter_mm: 6.6,
      rod_length_mm: 20,
      cavity_height_mm: 25,
      wallThicknessMm: 3,
      tap_style: 'direct_tap',
      port_face: 'bottom_floor',
      tapConnectionStyle: 'integral_arm',
      tap_height_mm: 7.0,
      tapArmThicknessMm: 1.8,
    })
    // Find horizontal tap arm mesh spanning outward from post radius (~3.3) with Z strictly above floorTop (3.0)
    const suspendedArms = ctxFloor.partHandles.filter((h) => {
      h.mesh.geometry.computeBoundingBox()
      const bb = h.mesh.geometry.boundingBox!
      return bb.min.x >= 3.2 && bb.max.x > 4.0 && bb.min.z > 3.5 && bb.max.z < 14.0
    })
    expect(suspendedArms.length).toBeGreaterThanOrEqual(1)
    disposeObjectTree(ctxFloor.modelGroup)
    disposeObjectTree(ctxFloor.fieldGroup)

    // 2. Circular waveguide unit oriented horizontally along +X (X span > Z span) with radial tuning screws
    const ctxCwg = mkCtx()
    buildWaveguideCircularUnit(ctxCwg, {
      kind: 'waveguide_circular',
      radius_mm: 11.5,
      cavity_length_mm: 30.0,
      iris_width_mm: 9.0,
    })
    const cwgSize = new THREE.Vector3()
    ctxCwg.bbox.getSize(cwgSize)
    expect(cwgSize.x).toBeGreaterThan(36.0)
    expect(ctxCwg.partHandles.length).toBeGreaterThanOrEqual(14)
    disposeObjectTree(ctxCwg.modelGroup)
    disposeObjectTree(ctxCwg.fieldGroup)

    // 3. Dual-iris unit honors iris_height_mm lintel and cross_pen_mm penetration
    const ctxFull = mkCtx()
    buildCoaxialDualIrisUnit(ctxFull, {
      kind: 'coaxial_dual_iris',
      cavity_width_mm: 20,
      inner_diameter_mm: 5.6,
      rod_length_mm: 17,
      cavity_height_mm: 22,
      iris_width_mm: 9,
      iris_height_mm: 22,
    })
    const ctxLintel = mkCtx()
    buildCoaxialDualIrisUnit(ctxLintel, {
      kind: 'coaxial_dual_iris',
      cavity_width_mm: 20,
      inner_diameter_mm: 5.6,
      rod_length_mm: 17,
      cavity_height_mm: 22,
      iris_width_mm: 9,
      iris_height_mm: 14,
    })
    expect(ctxLintel.partHandles.length).toBe(ctxFull.partHandles.length + 1)
    disposeObjectTree(ctxFull.modelGroup)
    disposeObjectTree(ctxFull.fieldGroup)
    disposeObjectTree(ctxLintel.modelGroup)
    disposeObjectTree(ctxLintel.fieldGroup)

    const ctxPenShort = mkCtx()
    buildCoaxialDualIrisUnit(ctxPenShort, {
      kind: 'coaxial_dual_iris',
      cavity_width_mm: 22,
      inner_diameter_mm: 5.6,
      rod_length_mm: 17,
      cavity_height_mm: 22,
      iris_thickness_mm: 3.0,
      cross_coupling_style: 'capacitive_probe',
      cross_pen_mm: 1.2,
    })
    const ctxPenLong = mkCtx()
    buildCoaxialDualIrisUnit(ctxPenLong, {
      kind: 'coaxial_dual_iris',
      cavity_width_mm: 22,
      inner_diameter_mm: 5.6,
      rod_length_mm: 17,
      cavity_height_mm: 22,
      iris_thickness_mm: 3.0,
      cross_coupling_style: 'capacitive_probe',
      cross_pen_mm: 3.8,
    })
    const maxSpanNearCenter = (ctx: SceneBuilderCtx) => {
      let best = 0
      for (const h of ctx.partHandles) {
        h.mesh.geometry.computeBoundingBox()
        const bb = h.mesh.geometry.boundingBox!
        if (Math.abs(bb.min.x + bb.max.x) < 0.05 && bb.max.y - bb.min.y < 3.0 && bb.min.z > 10) {
          best = Math.max(best, bb.max.x - bb.min.x)
        }
      }
      return best
    }
    expect(maxSpanNearCenter(ctxPenLong)).toBeGreaterThan(maxSpanNearCenter(ctxPenShort) + 3.0)
    disposeObjectTree(ctxPenShort.modelGroup)
    disposeObjectTree(ctxPenShort.fieldGroup)
    disposeObjectTree(ctxPenLong.modelGroup)
    disposeObjectTree(ctxPenLong.fieldGroup)
  })
})

describe('Deliverable 5 Three.js CAD builders, material pooling, and studio theme', () => {
  it('extrudes right-handed X/Y/Z panels with circular port holes and outward normals', () => {
    for (const axis of ['x', 'y', 'z'] as const) {
      const geom =
        axis === 'x'
          ? buildPanelWithCircularHole({
              axis: 'x',
              xMin: 10,
              xMax: 13,
              yMin: -12,
              yMax: 12,
              zMin: 2,
              zMax: 26,
              holeU: 0,
              holeV: 11,
              holeRadius: 1.25,
            })
          : axis === 'y'
            ? buildPanelWithCircularHole({
                axis: 'y',
                xMin: -12,
                xMax: 12,
                yMin: 10,
                yMax: 13,
                zMin: 2,
                zMax: 26,
                holeU: 0,
                holeV: 11,
                holeRadius: 1.25,
              })
            : buildPanelWithCircularHole({
                axis: 'z',
                xMin: -12,
                xMax: 12,
                yMin: -12,
                yMax: 12,
                zMin: 0,
                zMax: 3,
                holeU: 5,
                holeV: 0,
                holeRadius: 1.25,
              })

      geom.computeBoundingBox()
      const bb = geom.boundingBox!
      expect(bb).not.toBeNull()
      if (axis === 'x') {
        expect(bb.min.x).toBeCloseTo(10, 4)
        expect(bb.max.x).toBeCloseTo(13, 4)
        expect(bb.min.y).toBeCloseTo(-12, 4)
        expect(bb.max.y).toBeCloseTo(12, 4)
        expect(bb.min.z).toBeCloseTo(2, 4)
        expect(bb.max.z).toBeCloseTo(26, 4)
      } else if (axis === 'y') {
        expect(bb.min.x).toBeCloseTo(-12, 4)
        expect(bb.max.x).toBeCloseTo(12, 4)
        expect(bb.min.y).toBeCloseTo(10, 4)
        expect(bb.max.y).toBeCloseTo(13, 4)
        expect(bb.min.z).toBeCloseTo(2, 4)
        expect(bb.max.z).toBeCloseTo(26, 4)
      } else {
        expect(bb.min.z).toBeCloseTo(0, 4)
        expect(bb.max.z).toBeCloseTo(3, 4)
      }
      // Circular bore adds curved cylindrical inner-wall vertices (> 40 vertices vs 24 for a plain box)
      expect(geom.attributes.position.count).toBeGreaterThan(80)
      geom.dispose()
    }
  })

  it('pools MeshStandardMaterial & LineBasicMaterial per build and skips EdgesGeometry on sub-mm thread ridges', () => {
    const ctx: SceneBuilderCtx = {
      modelGroup: new THREE.Group(),
      fieldGroup: new THREE.Group(),
      partHandles: [],
      fieldHandles: [],
      wireframe: false,
      cutaway: true,
      bbox: new THREE.Box3(),
    }

    addCadPart(ctx, makeVerticalCylinder(2, 2, 10, 0, 0, 5, 16), {
      color: '#cbd5e1',
      metalness: 0.88,
      roughness: 0.19,
    })
    addCadPart(ctx, makeVerticalCylinder(2, 2, 10, 8, 0, 5, 16), {
      color: '#cbd5e1',
      metalness: 0.88,
      roughness: 0.19,
    })
    // Sub-mm thread ridge with edgeOpacity: 0 skips EdgesGeometry
    addCadPart(ctx, new THREE.TorusGeometry(1.5, 0.12, 8, 16), {
      color: '#eab308',
      metalness: 0.9,
      roughness: 0.2,
      edgeOpacity: 0,
    })

    expect(ctx.partHandles).toHaveLength(3)
    expect(ctx.partHandles[0].mesh.material).toBe(ctx.partHandles[1].mesh.material)
    expect(ctx.partHandles[0].edges.material).toBe(ctx.partHandles[1].edges.material)
    expect(ctx.partHandles[2].edges.geometry.attributes.position?.count ?? 0).toBe(0)
    expect(ctx.partHandles[2].edges.visible).toBe(false)

    // Verify coaxial single & dual-iris builders run cleanly with pooled materials & circular port bores
    buildCoaxialUnit(ctx, {
      kind: 'coaxial',
      outer_diameter_mm: 20,
      inner_diameter_mm: 5.6,
      rod_length_mm: 18,
      cavity_height_mm: 22,
      tap_style: 'direct_tap',
      port_face: 'side_wall',
    })
    buildCoaxialDualIrisUnit(ctx, {
      kind: 'coaxial_dual_iris',
      cavity_width_mm: 20,
      inner_diameter_mm: 5.6,
      rod_length_mm: 18,
      cavity_height_mm: 22,
      iris_width_mm: 8,
      cross_coupling_style: 'coupling_screw_window',
      iris_coupling_screw_depth_mm: 5,
    })
    const uniqueMeshMats = new Set(ctx.partHandles.map((h) => h.mesh.material))
    expect(uniqueMeshMats.size).toBeLessThan(ctx.partHandles.length)
    disposeObjectTree(ctx.modelGroup)
    disposeObjectTree(ctx.fieldGroup)
  })

  it('provides enhanced Obsidian Dark CAD edge contrast in threeTheme', () => {
    const darkCfg = getThreeStudioTheme('dark')
    expect(darkCfg.edgeColor).toBe('#64748b')
    expect(darkCfg.edgeOpacity).toBeCloseTo(0.54, 3)
    expect(darkCfg.hemiIntensity).toBeCloseTo(0.85, 3)
    const stops = resolveStudioGradientStops('dark', null)
    expect(stops.bgTop).toBeTruthy()
    expect(stops.bgBottom).toBeTruthy()
  })
})

describe('Round 3 Track A 3D Viewer, Semantics & mmWave Unit Builder Regressions', () => {
  it('P0-5 & P1-10: excludes circular waveguide tuner_v_seat from screw translation and parses SIW cross-slot pairs', () => {
    expect(parseScrewPartBinding('wg_circ_cav_2_tuner_v')).toEqual({
      kind: 'resonator_screw',
      index: 2,
    })
    expect(parseScrewPartBinding('wg_circ_cav_2_tuner_v_seat')).toBeNull()
    expect(parsePartIdSemantics('wg_circ_cav_2_tuner_v_seat')).toEqual({
      kind: 'resonator',
      index: 2,
    })

    // Direct pair encoding siw_cross_slot_{a}_{b} + legacy single-index fallback
    expect(parsePartIdSemantics('siw_cross_slot_1_4')).toEqual({
      kind: 'coupling',
      pair: [1, 4],
    })
    expect(parsePartIdSemantics('siw_cross_slot_2_5')).toEqual({
      kind: 'coupling',
      pair: [2, 5],
    })
    expect(parsePartIdSemantics('siw_cross_slot_1_3_2')).toEqual({
      kind: 'coupling',
      pair: [1, 3],
    })
    expect(parsePartIdSemantics('siw_cross_slot_1', { order: 4 })).toEqual({
      kind: 'coupling',
      pair: [1, 4],
    })

    // 3D CPWG launch ground pads, signal-pin tapers & stitching vias remain passive board features
    expect(parsePartIdSemantics('cpwg_gnd_pad_1')).toBeNull()
    expect(parsePartIdSemantics('cpwg_pin_taper_1')).toBeNull()
    expect(parsePartIdSemantics('cpwg_stitch_via_2')).toBeNull()
  })

  it('P1-4 & P1-10: applies polygonOffset to via materials and penetrates translucent non-semantic outer shells on raycast', () => {
    const viaMat = createPartMaterial(
      {
        id: 'ground_via_1',
        name: 'Via 1',
        category: 'via',
        material: 'copper',
        color: '#e5e7eb',
        opacity: 1,
        cutaway_hide: false,
      },
      false,
      'dark',
    )
    expect(viaMat.polygonOffset).toBe(true)
    expect(viaMat.polygonOffsetFactor).toBe(-1)
    expect(viaMat.polygonOffsetUnits).toBe(-1)
    viaMat.dispose()

    const traceMat = createPartMaterial(
      {
        id: 'resonator_1',
        name: 'Resonator 1',
        category: 'copper_trace',
        material: 'copper',
        color: '#d97706',
        opacity: 1,
        cutaway_hide: false,
      },
      false,
      'dark',
    )
    expect(traceMat.polygonOffset).toBe(false)
    traceMat.dispose()

    const outerLid = {
      id: 'lid',
      part: {
        id: 'housing_lid_top',
        name: 'Lid',
        category: 'lid',
        material: 'silver',
        color: '#94a3b8',
        opacity: 0.32,
        cutaway_hide: true,
      },
      semanticTarget: null,
    }
    const shieldWall = {
      id: 'shield',
      part: {
        id: 'shield_wall_front',
        name: 'Shield Front',
        category: 'housing',
        material: 'aluminum',
        color: '#64748b',
        opacity: 0.35,
        cutaway_hide: true,
      },
      semanticTarget: null,
    }
    const translucentSiwSlot = {
      id: 'slot',
      part: {
        id: 'siw_cross_slot_1_4',
        name: 'SIW Slot 1-4',
        category: 'iris_wall',
        material: 'air',
        color: '#38bdf8',
        opacity: 0.35,
        cutaway_hide: false,
      },
      semanticTarget: { kind: 'coupling' as const, pair: [1, 4] as [number, number] },
    }
    const innerRes = {
      id: 'res2',
      part: {
        id: 'resonator_2',
        name: 'Resonator 2',
        category: 'resonator',
        material: 'silver',
        color: '#f59e0b',
        opacity: 1.0,
        cutaway_hide: false,
      },
      semanticTarget: { kind: 'resonator' as const, index: 2 },
    }

    expect(selectPenetratingRaycastHandle([outerLid, shieldWall, innerRes])).toBe(innerRes)
    expect(selectPenetratingRaycastHandle([outerLid, translucentSiwSlot, innerRes])).toBe(
      translucentSiwSlot,
    )
    expect(selectPenetratingRaycastHandle([outerLid])).toBe(outerLid)
    expect(selectPenetratingRaycastHandle([])).toBeUndefined()
  })

  it('P1-9: builds sub-mm mmWave coaxial dual-iris units without inversion and confines SIW E-field inside [zGndTop, zSubTop]', () => {
    const mkCtx = (): SceneBuilderCtx => ({
      modelGroup: new THREE.Group(),
      fieldGroup: new THREE.Group(),
      partHandles: [],
      fieldHandles: [],
      wireframe: false,
      cutaway: true,
      bbox: new THREE.Box3(),
    })

    for (const style of [
      'inductive_iris',
      'capacitive_probe',
      'coupling_screw_window',
      'reversed_post',
    ] as const) {
      const ctxMmW = mkCtx()
      buildCoaxialDualIrisUnit(ctxMmW, {
        kind: 'coaxial_dual_iris',
        cavity_width_mm: 0.8,
        inner_diameter_mm: 0.22,
        rod_length_mm: 0.44,
        cavity_height_mm: 0.61,
        iris_thickness_mm: 0.12,
        iris_width_mm: 0.34,
        cross_coupling_style: style,
        feedthroughPreset: 'bead_020_mmwave',
      })
      const sz = new THREE.Vector3()
      ctxMmW.bbox.getSize(sz)
      expect(sz.x).toBeGreaterThan(1.4)
      expect(sz.x).toBeLessThan(3.0)
      expect(sz.y).toBeLessThan(2.0)
      expect(ctxMmW.partHandles.length).toBeGreaterThan(8)
      for (const h of ctxMmW.partHandles) {
        const posAttr = h.mesh.geometry.attributes.position
        for (let i = 0; i < posAttr.count; i++) {
          expect(Number.isFinite(posAttr.getX(i))).toBe(true)
          expect(Number.isFinite(posAttr.getY(i))).toBe(true)
          expect(Number.isFinite(posAttr.getZ(i))).toBe(true)
        }
      }
      disposeObjectTree(ctxMmW.modelGroup)
      disposeObjectTree(ctxMmW.fieldGroup)
    }

    // SIW E/H field overlay confinement strictly inside [zGndTop, zSubTop] below top copper cladding
    const subH = 0.254
    const tCu = Math.min(0.12, Math.max(0.045, subH * 0.08))
    const zGndTop = tCu
    const zSubTop = zGndTop + subH
    const ctxSiw = mkCtx()
    buildWaveguideSiwUnit(ctxSiw, {
      kind: 'waveguide_siw',
      height_mm: subH,
      a_siw_mm: 4.8,
      cavity_length_mm: 5.0,
      via_diameter_mm: 0.3,
      via_pitch_mm: 0.55,
      iris_width_mm: 2.0,
    })
    expect(ctxSiw.fieldHandles.length).toBeGreaterThanOrEqual(3)
    for (const fh of ctxSiw.fieldHandles) {
      fh.mesh.updateMatrixWorld(true)
      fh.mesh.geometry.computeBoundingBox()
      const worldBox = fh.mesh.geometry.boundingBox!.clone().applyMatrix4(fh.mesh.matrixWorld)
      expect(worldBox.min.z).toBeGreaterThanOrEqual(zGndTop - 1e-5)
      expect(worldBox.max.z).toBeLessThanOrEqual(zSubTop + 1e-5)
    }
    disposeObjectTree(ctxSiw.modelGroup)
    disposeObjectTree(ctxSiw.fieldGroup)
  })

  it('P2-2 & P2-3: uses 0.5 mm diag floor for mmWave framing, scales portrait orbit progressively, and derives cutaway labels per filter_kind', () => {
    const mkMockControls = (): OrbitControls =>
      ({
        target: new THREE.Vector3(),
        minDistance: 0,
        maxDistance: 1000,
        update: () => true,
      }) as unknown as OrbitControls
    const cam1 = new THREE.PerspectiveCamera(40, 1.4, 0.05, 5000)
    const ctrl1 = mkMockControls()
    const mmwBox = {
      min: [-0.4, -0.3, 0] as [number, number, number],
      max: [0.4, 0.3, 0.5] as [number, number, number],
      size: [0.8, 0.6, 0.5] as [number, number, number],
    }
    applyFilter3DCameraPreset(cam1, ctrl1, mmwBox, 'iso')
    const distMmw = cam1.position.distanceTo(ctrl1.target)
    expect(cam1.near).toBeCloseTo(0.005, 5)
    // With 0.5 mm diag floor (actual diag ~1.12 mm), camera frames tightly (< 3.5 mm) vs > 7 mm under old 4.0 floor
    expect(distMmw).toBeLessThan(3.5)

    const cam2 = new THREE.PerspectiveCamera(40, 1.4, 0.05, 5000)
    const ctrl2 = mkMockControls()
    applyCameraPreset(cam2, ctrl2, mmwBox, 'iso')
    expect(cam2.position.distanceTo(ctrl2.target)).toBeLessThan(3.5)

    // Progressive portrait aspect scaling when both prevAspect < 1 and nextAspect < 1
    expect(computePortraitOrbitScaleFactor(0.84, 0.56)).toBeCloseTo(0.84 / 0.56, 5)
    expect(computePortraitOrbitScaleFactor(1.25, 0.75)).toBeCloseTo(1.0 / 0.75, 5)
    expect(computePortraitOrbitScaleFactor(1.4, 1.2)).toBeNull()

    // Cutaway button copy derived from filter_kind
    expect(resolveCutawayButtonCopy('microstrip_hairpin', false, false).title).toContain('平面微带/SIW')
    expect(resolveCutawayButtonCopy('microstrip_hairpin', true, false).label).toBe('剖切屏蔽罩')
    expect(resolveCutawayButtonCopy('waveguide_circular', true, false).label).toBe('剖切腔壁')
    expect(resolveCutawayButtonCopy('waveguide_iris', true, false).label).toBe('剖切宽壁')
    expect(resolveCutawayButtonCopy('dielectric_resonator', true, false).label).toBe('剖切屏蔽盖')
    expect(resolveCutawayButtonCopy('bandstop_notch', true, false).label).toBe('剖切腔盖')
    expect(resolveCutawayButtonCopy('coaxial_cavity', true, true).label).toBe('剖切侧盖板')
    expect(resolveCutawayButtonCopy('coaxial_cavity', true, false).label).toBe('剖切顶盖')
  })
})

describe('Round 4 3D Unit Builders, WebGL Disposal, Split-Screw Kinematics & Close-Up Camera', () => {
  it('P1-1 & P1-2: unifies microstrip half-wave length (λg/2), gates dual-mode circular WG screws, and supports W/D/G-band sub-mm units', () => {
    const mkCtx = (): SceneBuilderCtx => ({
      modelGroup: new THREE.Group(),
      fieldGroup: new THREE.Group(),
      partHandles: [],
      fieldHandles: [],
      wireframe: false,
      cutaway: true,
      bbox: new THREE.Box3(),
    })

    // 1. Microstrip length_mm is half-wave resonator length (λg/2) in both 3D builder and HUD (no 2x doubling)
    const ctxMs = mkCtx()
    const msSpec = {
      kind: 'microstrip' as const,
      width_mm: 0.48,
      length_mm: 14.0,
      gap_mm: 0.22,
      height_mm: 0.508,
      er: 3.55,
    }
    buildMicrostripUnit(ctxMs, msSpec)
    // partHandles[2] is the central half-wave resonator strip
    ctxMs.partHandles[2].mesh.geometry.computeBoundingBox()
    const resStripBox = ctxMs.partHandles[2].mesh.geometry.boundingBox!
    expect(resStripBox.max.x - resStripBox.min.x).toBeCloseTo(14.0, 4)
    const msHud = buildUnitHudInfo(msSpec)
    expect(msHud.dimSummary).toContain('L=14.0')
    disposeObjectTree(ctxMs.modelGroup)
    disposeObjectTree(ctxMs.fieldGroup)

    // 2. Circular WG gates +Y and 45-deg tuning screws on dual_mode, terminates shafts cleanly at barrel wall, and caps penMm
    const rIn = 11.5
    const ctxSingle = mkCtx()
    buildWaveguideCircularUnit(ctxSingle, {
      kind: 'waveguide_circular',
      radius_mm: rIn,
      cavity_length_mm: 28.0,
      iris_width_mm: 8.6,
      dual_mode: false,
    })
    const ctxDual = mkCtx()
    buildWaveguideCircularUnit(ctxDual, {
      kind: 'waveguide_circular',
      radius_mm: rIn,
      cavity_length_mm: 28.0,
      iris_width_mm: 8.6,
      tuning_screw_depth_mm: 25.0, // Excessive requested depth must be safely capped before axis collision
      dual_mode: true,
    })
    // Dual-mode adds +Y (4 parts) and 45-deg (4 parts) = +8 parts
    expect(ctxDual.partHandles.length - ctxSingle.partHandles.length).toBe(8)
    expect(
      buildUnitHudInfo({ kind: 'waveguide_circular', radius_mm: rIn, dual_mode: false }).defaultMode,
    ).toBe('TE₁₁₁')
    expect(
      buildUnitHudInfo({ kind: 'waveguide_circular', radius_mm: rIn, dual_mode: true }).defaultMode,
    ).toBe('Dual-Mode TE₁₁₁')

    // Inner +Z screw tip in dual-mode (handle index 13, centered above cradle+rOut) stops well above axis zCenter despite requested 25 mm depth
    const tWall = Math.min(3.8, Math.max(Math.min(1.5, rIn * 0.18), rIn * 0.16))
    const rOut = rIn + tWall
    const cradleH = Math.max(Math.min(1.5, rOut * 0.25), rOut * 0.2)
    const zCenter = cradleH + rOut
    ctxDual.partHandles[13].mesh.updateMatrixWorld(true)
    ctxDual.partHandles[13].mesh.geometry.computeBoundingBox()
    const tipZBox = ctxDual.partHandles[13].mesh.geometry
      .boundingBox!.clone()
      .applyMatrix4(ctxDual.partHandles[13].mesh.matrixWorld)
    expect(tipZBox.min.z - zCenter).toBeGreaterThan(0.5)
    expect(tipZBox.max.z - zCenter).toBeLessThanOrEqual(rIn + 1e-4)
    disposeObjectTree(ctxSingle.modelGroup)
    disposeObjectTree(ctxSingle.fieldGroup)
    disposeObjectTree(ctxDual.modelGroup)
    disposeObjectTree(ctxDual.fieldGroup)

    // 3. W/D/G-band sub-mm waveguide & SIW units preserve sub-mm dimensions without multi-mm floor clamping
    const ctxRectMmw = mkCtx()
    const rectMmwSpec = {
      kind: 'waveguide_rect' as const,
      a_mm: 1.1,
      b_mm: 0.55,
      cavity_length_mm: 0.9,
      iris_width_mm: 0.48,
    }
    buildWaveguideRectUnit(ctxRectMmw, rectMmwSpec)
    const rectSz = new THREE.Vector3()
    ctxRectMmw.bbox.getSize(rectSz)
    expect(rectSz.y).toBeLessThan(3.5)
    expect(buildUnitHudInfo(rectMmwSpec).dimSummary).toContain('1.10×0.55 · d=0.90')
    disposeObjectTree(ctxRectMmw.modelGroup)
    disposeObjectTree(ctxRectMmw.fieldGroup)

    const ctxCircMmw = mkCtx()
    const circMmwSpec = {
      kind: 'waveguide_circular' as const,
      radius_mm: 0.5,
      cavity_length_mm: 0.8,
      iris_width_mm: 0.36,
      dual_mode: true,
    }
    buildWaveguideCircularUnit(ctxCircMmw, circMmwSpec)
    const circSz = new THREE.Vector3()
    ctxCircMmw.bbox.getSize(circSz)
    expect(circSz.x).toBeLessThan(3.0)
    expect(buildUnitHudInfo(circMmwSpec).dimSummary).toContain('R=0.50 (Ø1.00) · L=0.80')
    disposeObjectTree(ctxCircMmw.modelGroup)
    disposeObjectTree(ctxCircMmw.fieldGroup)

    const ctxSiwMmw = mkCtx()
    const siwMmwSpec = {
      kind: 'waveguide_siw' as const,
      height_mm: 0.127,
      a_siw_mm: 0.7,
      cavity_length_mm: 0.75,
      via_diameter_mm: 0.08,
      via_pitch_mm: 0.14,
      iris_width_mm: 0.32,
    }
    buildWaveguideSiwUnit(ctxSiwMmw, siwMmwSpec)
    expect(buildUnitHudInfo(siwMmwSpec).dimSummary).toContain('a=0.70 · L=0.75 · Via Ø0.08@0.14')
    disposeObjectTree(ctxSiwMmw.modelGroup)
    disposeObjectTree(ctxSiwMmw.fieldGroup)
  })

  it('P1-5 & P2-1: deduplicates geometry disposal, pins split circular-WG screw seats, and scales close-up camera near plane', () => {
    // 1. Diplexer Round-4 part semantics: PTFE T-junction support is passive null; output tap arms map to ports 2 & 3
    expect(parsePartIdSemantics('diplexer_t_junction_support')).toBeNull()
    expect(parsePartIdSemantics('diplexer_port2_low_tap_arm')).toEqual({ kind: 'port', index: 2 })
    expect(parsePartIdSemantics('diplexer_port3_high_tap_arm')).toEqual({ kind: 'port', index: 3 })

    // 2. disposeFilter3DObjectTree disposes shared BufferGeometry and Material instances once each
    const sharedGeom = new THREE.BoxGeometry(1, 1, 1)
    const sharedMat = new THREE.MeshStandardMaterial({ color: '#94a3b8' })
    let geomDisposed = 0
    let matDisposed = 0
    const origGeomDispose = sharedGeom.dispose.bind(sharedGeom)
    const origMatDispose = sharedMat.dispose.bind(sharedMat)
    sharedGeom.dispose = () => {
      geomDisposed += 1
      origGeomDispose()
    }
    sharedMat.dispose = () => {
      matDisposed += 1
      origMatDispose()
    }
    const group = new THREE.Group()
    group.add(new THREE.Mesh(sharedGeom, sharedMat))
    group.add(new THREE.Mesh(sharedGeom, sharedMat))
    disposeFilter3DObjectTree(group)
    expect(geomDisposed).toBe(1)
    expect(matDisposed).toBe(1)
    expect(group.children).toHaveLength(0)

    // 3. Wall-pinned split circular-WG screw kinematics (zero floating gap, zero barrel penetration)
    expect(isSplitBarrelScrewPart('wg_circ_cav_1_tuner_v')).toBe(true)
    expect(isSplitBarrelScrewPart('wg_circ_cav_1_tuner_v_seat')).toBe(false)
    expect(isSplitBarrelScrewPart('tuning_screw_1')).toBe(false)

    // Base split cylinder vertices: inner [8.5, 11.45], outer [13.5, 18.0]
    const basePos = new Float32Array([
      0, 0, 8.5,
      0.6, 0, 8.5,
      0, 0, 11.45,
      0.6, 0, 11.45,
      0, 0, 13.5,
      0.6, 0, 13.5,
      0, 0, 18.0,
      0.6, 0, 18.0,
    ])
    const outDeep = new Float32Array(basePos.length)
    const bounds = deformSplitBarrelScrewPositions(basePos, outDeep, 1.2)
    expect(bounds).not.toBeNull()
    expect(outDeep[2]).toBeCloseTo(7.3, 5) // Inner tip advances inward by 1.2 mm
    expect(outDeep[8]).toBeCloseTo(11.45, 5) // Inner seat cap stays 100% pinned at r_seat_0
    expect(outDeep[14]).toBeCloseTo(13.5, 5) // Outer barrel base stays 100% pinned at r_out
    expect(outDeep[20]).toBeCloseTo(16.8, 5) // Outer top descends consistently by 1.2 mm

    const outShallow = new Float32Array(basePos.length)
    deformSplitBarrelScrewPositions(basePos, outShallow, -0.8)
    expect(outShallow[2]).toBeCloseTo(9.3, 5) // Inner tip retracts by 0.8 mm
    expect(outShallow[8]).toBeCloseTo(11.45, 5) // Inner seat cap stays pinned (zero floating air gap!)
    expect(outShallow[14]).toBeCloseTo(13.5, 5) // Outer barrel base stays pinned
    expect(outShallow[20]).toBeCloseTo(18.8, 5) // Outer top rises by 0.8 mm

    // 4. Close-up minDistance & dynamic camera.near scaling on OrbitControls zoom
    const ctrl = {
      target: new THREE.Vector3(),
      minDistance: 0,
      maxDistance: 1000,
      update: () => true,
    } as unknown as OrbitControls
    const cam = new THREE.PerspectiveCamera(40, 1.5, 0.05, 5000)
    const box = {
      min: [-20, -10, 0] as [number, number, number],
      max: [20, 10, 20] as [number, number, number],
      size: [40, 20, 20] as [number, number, number],
    }
    const diag = Math.hypot(40, 20, 20)
    applyFilter3DCameraPreset(cam, ctrl, box, 'iso')
    expect(ctrl.minDistance).toBeCloseTo(Math.max(0.15, diag * 0.02), 5)
    const farNear = cam.near

    // Zoom camera to 0.25 mm from target to inspect a sub-mm feed pin / iris
    cam.position.copy(ctrl.target).add(new THREE.Vector3(0, 0, 0.25))
    expect(syncDynamicCameraNear(cam, ctrl, diag)).toBe(true)
    expect(cam.near).toBeCloseTo(computeDynamicCameraNear(0.25, diag), 6)
    expect(cam.near).toBeCloseTo(0.00125, 6)
    expect(cam.near).toBeLessThan(farNear * 0.02)
  })
})
