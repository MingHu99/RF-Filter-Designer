import * as THREE from 'three'
import { describe, expect, it } from 'vitest'
import { buildCoaxialGeometryPayload } from '../lib/payloads/coaxialPayload'
import {
  buildCoaxialDualIrisUnit,
  buildCoaxialUnit,
} from '../lib/three/builders/coaxialUnitBuilders'
import { buildUnitHudInfo } from '../lib/three/builders/unitHud'
import type {
  ResonatorPostStyle,
  ResonatorUnit3DSpec,
  SceneBuilderCtx,
} from '../lib/three/builders/unitTypes'
import { clampCavityConfig } from '../store/cavityInvariants'
import { useFilterStore } from '../store/useFilterStore'

function makeSceneCtx(cutaway = true): SceneBuilderCtx {
  return {
    modelGroup: new THREE.Group(),
    fieldGroup: new THREE.Group(),
    partHandles: [],
    fieldHandles: [],
    wireframe: false,
    cutaway,
    bbox: new THREE.Box3(),
  }
}

function summarizeSceneGeometry(ctx: SceneBuilderCtx): string {
  return ctx.partHandles
    .map((h) => {
      h.mesh.geometry.computeBoundingBox()
      const bb = h.mesh.geometry.boundingBox!
      const posCount = h.mesh.geometry.getAttribute('position')?.count ?? 0
      return [
        h.visibilityMode,
        posCount,
        bb.min.x.toFixed(3),
        bb.min.y.toFixed(3),
        bb.min.z.toFixed(3),
        bb.max.x.toFixed(3),
        bb.max.y.toFixed(3),
        bb.max.z.toFixed(3),
      ].join(':')
    })
    .join('|')
}

const CHEB4_INLINE: number[][] = [
  [0, 1.035, 0, 0, 0, 0],
  [1.035, 0, 0.9106, 0, 0, 0],
  [0, 0.9106, 0, 0.6999, 0, 0],
  [0, 0, 0.6999, 0, 0.9106, 0],
  [0, 0, 0, 0.9106, 0, 1.035],
  [0, 0, 0, 0, 1.035, 0],
]

describe('Stage 2 coaxial cavity modeling pipeline & postCrossSection parity', () => {
  it('switches the full 3D resonator body between circular and square for all 4 switchable post styles and locks t_shaped_sir to rectangular', () => {
    const switchableStyles: ResonatorPostStyle[] = [
      'straight_rod',
      'top_hat_disk',
      'hollow_post',
      'stepped_sir',
    ]

    for (const style of switchableStyles) {
      const baseSpec: ResonatorUnit3DSpec = {
        kind: 'coaxial',
        outer_diameter_mm: 22,
        inner_diameter_mm: 6.4,
        rod_length_mm: 18.5,
        cavity_height_mm: 22,
        post_style: style,
        top_hat_diameter_mm: 10.5,
        top_hat_thickness_mm: 3.2,
        hollow_bore_diameter_mm: 3.8,
        hollow_bore_depth_mm: 9.0,
        tuning_screw_depth_mm: 1.5,
      }
      const ctxCirc = makeSceneCtx()
      const ctxSq = makeSceneCtx()
      buildCoaxialUnit(ctxCirc, { ...baseSpec, post_cross_section: 'circular' })
      buildCoaxialUnit(ctxSq, { ...baseSpec, post_cross_section: 'square' })

      expect(summarizeSceneGeometry(ctxCirc)).not.toEqual(summarizeSceneGeometry(ctxSq))

      const hudCirc = buildUnitHudInfo({ ...baseSpec, post_cross_section: 'circular' })
      const hudSq = buildUnitHudInfo({ ...baseSpec, post_cross_section: 'square' })
      expect(hudCirc.dimSummary).toContain('/ Ø6.40')
      expect(hudSq.dimSummary).toContain('/ □6.40')
    }

    // t_shaped_sir is inherently rectangular (rod_d x rod_d stem + rod_d x hat_d Y-flare)
    const baseStoreCfg = useFilterStore.getState().cavityConfig
    const clampedTSir = clampCavityConfig(
      { ...baseStoreCfg, postStyle: 'straight_rod', postCrossSection: 'circular' },
      { postStyle: 't_shaped_sir' },
    )
    expect(clampedTSir.next.postCrossSection).toBe('square')
    expect(clampedTSir.changedKeys).toContain('postCrossSection')

    const hudTSir = buildUnitHudInfo({
      kind: 'coaxial',
      outer_diameter_mm: 1.9,
      inner_diameter_mm: 0.52,
      rod_length_mm: 1.12,
      cavity_height_mm: 1.8,
      post_style: 't_shaped_sir',
      post_cross_section: 'circular',
      top_hat_diameter_mm: 0.8,
      top_hat_thickness_mm: 0.4,
    })
    expect(hudTSir.dimSummary).toContain('□1.90 / □0.52')
    expect(hudTSir.dimSummary).toContain('矩形柱·T字型SIR')

    const plTSir = buildCoaxialGeometryPayload({
      cavityConfig: {
        ...baseStoreCfg,
        postStyle: 't_shaped_sir',
        postCrossSection: 'circular',
      },
      spec: { order: 4, center_freq_mhz: 2400, bandwidth_mhz: 100 },
      refMatrix: CHEB4_INLINE,
    })
    expect(plTSir.post_cross_section).toBe('square')
  })

  it('propagates independent per-face wall thicknesses (t_wall, t_cover, t_side, t_port) to single and dual 3D builders', () => {
    const baseUnit: ResonatorUnit3DSpec = {
      kind: 'coaxial',
      outer_diameter_mm: 20,
      inner_diameter_mm: 6,
      rod_length_mm: 16,
      cavity_height_mm: 20,
      tap_style: 'direct_tap',
      port_face: 'side_wall',
      wallThicknessMm: 3.0,
      coverThicknessMm: 2.0,
      sideWallThicknessMm: 2.5,
      portWallThicknessMm: 4.5,
    }

    const baseCtx = makeSceneCtx(false)
    const thickFloorCtx = makeSceneCtx(false)
    const thickCoverCtx = makeSceneCtx(false)
    const thickSideCtx = makeSceneCtx(false)
    const thickPortCtx = makeSceneCtx(false)

    buildCoaxialUnit(baseCtx, baseUnit)
    buildCoaxialUnit(thickFloorCtx, { ...baseUnit, wallThicknessMm: 5.5 })
    buildCoaxialUnit(thickCoverCtx, { ...baseUnit, coverThicknessMm: 5.0 })
    buildCoaxialUnit(thickSideCtx, { ...baseUnit, sideWallThicknessMm: 6.0 })
    buildCoaxialUnit(thickPortCtx, { ...baseUnit, portWallThicknessMm: 7.0 })

    const sigBase = summarizeSceneGeometry(baseCtx)
    expect(summarizeSceneGeometry(thickFloorCtx)).not.toEqual(sigBase)
    expect(summarizeSceneGeometry(thickCoverCtx)).not.toEqual(sigBase)
    expect(summarizeSceneGeometry(thickSideCtx)).not.toEqual(sigBase)
    expect(summarizeSceneGeometry(thickPortCtx)).not.toEqual(sigBase)

    // Dual-cavity iris unit also reflects floor (wallThicknessMm), lid (coverThicknessMm), side (sideWallThicknessMm), and asymmetric rod lengths
    const dualBase = makeSceneCtx(false)
    const dualAsym = makeSceneCtx(false)
    buildCoaxialDualIrisUnit(dualBase, {
      kind: 'coaxial_dual_iris',
      cavity_width_mm: 20,
      inner_diameter_mm: 6,
      rod_length_mm: 16,
      cavity_height_mm: 20,
      cross_section: 'circular',
      wallThicknessMm: 3.0,
      coverThicknessMm: 2.0,
      sideWallThicknessMm: 2.5,
    })
    buildCoaxialDualIrisUnit(dualAsym, {
      kind: 'coaxial_dual_iris',
      cavity_width_mm: 20,
      inner_diameter_mm: 6,
      rod_length_mm: 16,
      right_rod_length_mm: 14.2,
      right_tuning_screw_depth_mm: 2.4,
      cavity_height_mm: 20,
      cross_section: 'circular',
      wallThicknessMm: 4.5,
      coverThicknessMm: 3.5,
      sideWallThicknessMm: 4.0,
    })
    expect(summarizeSceneGeometry(dualAsym)).not.toEqual(summarizeSceneGeometry(dualBase))
  })

  it('unfreezes mmWave hollow_post, top_hat_disk thickness, and tapWallClearanceMm in 3D builders and store invariants', () => {
    // 1. mmWave hollow_post bore diameter & depth must respond smoothly without 0.9mm / 0.5mm floor freeze
    const mmwHollowA = makeSceneCtx()
    const mmwHollowB = makeSceneCtx()
    buildCoaxialUnit(mmwHollowA, {
      kind: 'coaxial',
      outer_diameter_mm: 1.9,
      inner_diameter_mm: 0.52,
      rod_length_mm: 1.15,
      cavity_height_mm: 1.8,
      post_style: 'hollow_post',
      post_cross_section: 'square',
      hollow_bore_diameter_mm: 0.18,
      hollow_bore_depth_mm: 0.25,
    })
    buildCoaxialUnit(mmwHollowB, {
      kind: 'coaxial',
      outer_diameter_mm: 1.9,
      inner_diameter_mm: 0.52,
      rod_length_mm: 1.15,
      cavity_height_mm: 1.8,
      post_style: 'hollow_post',
      post_cross_section: 'square',
      hollow_bore_diameter_mm: 0.32,
      hollow_bore_depth_mm: 0.65,
    })
    expect(summarizeSceneGeometry(mmwHollowA)).not.toEqual(summarizeSceneGeometry(mmwHollowB))

    // 2. mmWave top_hat_disk thickness in [0.15, 0.40] mm must respond in 3D
    const mmwHatThin = makeSceneCtx()
    const mmwHatThick = makeSceneCtx()
    buildCoaxialUnit(mmwHatThin, {
      kind: 'coaxial',
      outer_diameter_mm: 1.9,
      inner_diameter_mm: 0.52,
      rod_length_mm: 1.15,
      cavity_height_mm: 1.8,
      post_style: 'top_hat_disk',
      top_hat_diameter_mm: 0.85,
      top_hat_thickness_mm: 0.16,
    })
    buildCoaxialUnit(mmwHatThick, {
      kind: 'coaxial',
      outer_diameter_mm: 1.9,
      inner_diameter_mm: 0.52,
      rod_length_mm: 1.15,
      cavity_height_mm: 1.8,
      post_style: 'top_hat_disk',
      top_hat_diameter_mm: 0.85,
      top_hat_thickness_mm: 0.42,
    })
    expect(summarizeSceneGeometry(mmwHatThin)).not.toEqual(summarizeSceneGeometry(mmwHatThick))

    // 3. mmWave inductive_loop & direct_tap tapWallClearanceMm in [0.18, 0.42] mm must respond in 3D
    const mmwLoopClose = makeSceneCtx()
    const mmwLoopWide = makeSceneCtx()
    buildCoaxialUnit(mmwLoopClose, {
      kind: 'coaxial',
      outer_diameter_mm: 2.2,
      inner_diameter_mm: 0.55,
      rod_length_mm: 1.2,
      cavity_height_mm: 1.9,
      tap_style: 'inductive_loop',
      port_face: 'side_wall',
      loop_area_mm2: 0.6,
      tapArmWidthMm: 0.3,
      tapArmThicknessMm: 0.25,
      tapWallClearanceMm: 0.18,
    })
    buildCoaxialUnit(mmwLoopWide, {
      kind: 'coaxial',
      outer_diameter_mm: 2.2,
      inner_diameter_mm: 0.55,
      rod_length_mm: 1.2,
      cavity_height_mm: 1.9,
      tap_style: 'inductive_loop',
      port_face: 'side_wall',
      loop_area_mm2: 0.6,
      tapArmWidthMm: 0.3,
      tapArmThicknessMm: 0.25,
      tapWallClearanceMm: 0.42,
    })
    expect(summarizeSceneGeometry(mmwLoopClose)).not.toEqual(summarizeSceneGeometry(mmwLoopWide))

    // 4. Destructive geometry edits in useFilterStore invalidate stale emCalData
    useFilterStore.setState({ emCalData: { stale: true } })
    const curXs = useFilterStore.getState().cavityConfig.postCrossSection
    useFilterStore
      .getState()
      .setCavityConfig({ postCrossSection: curXs === 'square' ? 'circular' : 'square' })
    expect(useFilterStore.getState().emCalData).toBeNull()
  })
})
