import * as THREE from 'three'
import {
  addCadPart,
  addFieldPart,
  clamp,
  makeBoxZUp,
  makeExtrudedShapeZUp,
  makeHorizontalXCylinder,
  makeStandingWaveSurface,
  makeVerticalCylinder,
  resolveConductorPalette,
  resolveScrewPalette,
  resolveSubstrateColor,
} from './scenePrimitives'
import type { ResonatorUnit3DSpec, SceneBuilderCtx } from './unitTypes'

// ============================================================================
// 2. Half-Wave Coupled Microstrip Resonator Unit
// ============================================================================

export function buildMicrostripUnit(ctx: SceneBuilderCtx, unit: ResonatorUnit3DSpec): void {
  const palette = resolveConductorPalette(unit.material, true)
  const er = clamp(unit.er ?? 10.2, 1.0, 100)
  const h = clamp(unit.height_mm ?? 1.27, 0.05, 20)
  const w = clamp(unit.width_mm ?? 1.2, 0.04, 30)
  const gap = clamp(unit.gap_mm ?? 0.28, 0.02, 15)
  const lRes = clamp(unit.length_mm ?? 29.0, 0.35, 240) // Half-wave open-ended resonator strip (λg/2)
  const lQuarter = 0.5 * lRes // Quarter-wave parallel-coupled arm overlap (λg/4)
  const wFeed = clamp(unit.feed_width_mm ?? w * 1.05, 0.05, 25)

  const tCu = clamp(h * 0.065, Math.min(0.045, h * 0.12), 0.14)
  const lLead = Math.max(Math.min(3.5, lRes * 0.35), lQuarter * 0.35)
  const marginY = Math.max(Math.min(4.5, lRes * 0.3), (w + gap + wFeed) * 1.8, h * 2.8)
  const subLenX = lRes + lLead * 2
  const subWidY = w + 2 * (gap + wFeed) + marginY * 2

  const zGndTop = tCu
  const zSubTop = zGndTop + h
  const zTraceMid = zSubTop + tCu * 0.5

  // 1) Bottom Solid Copper Ground Plane (z in [0, tCu])
  addCadPart(ctx, makeBoxZUp(subLenX, subWidY, tCu, 0, 0, tCu * 0.5), {
    color: '#c96f4b',
    metalness: 0.88,
    roughness: 0.24,
  })

  // 2) Dielectric Substrate Block (z in [tCu, tCu + h])
  addCadPart(ctx, makeBoxZUp(subLenX, subWidY, h, 0, 0, zGndTop + h * 0.5), {
    color: resolveSubstrateColor(er),
    metalness: 0.06,
    roughness: 0.58,
    edgeColor: '#115e59',
  })

  // 3) Central Half-Wave Microstrip Resonator Strip
  addCadPart(ctx, makeBoxZUp(lRes, w, tCu, 0, 0, zTraceMid), {
    color: palette.resonatorColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
    edgeColor: '#7c2d12',
  })

  // 4) Symmetric Input (-X, -Y) & Output (+X, +Y) Parallel-Coupled Feed Lines + 50Ω Port Pads
  const yCoupleOffset = 0.5 * w + gap + 0.5 * wFeed
  const padLen = Math.min(lLead * 0.55, Math.max(Math.min(1.8, lLead * 0.45), wFeed * 1.6))
  const padWid = wFeed * 1.55

  // Port 1 coupled arm + feed lead (-X side, -Y offset)
  const xFeed1Start = -0.5 * subLenX
  const xFeed1End = -0.5 * lRes + lQuarter
  const feed1Len = xFeed1End - xFeed1Start
  addCadPart(
    ctx,
    makeBoxZUp(feed1Len, wFeed, tCu, 0.5 * (xFeed1Start + xFeed1End), -yCoupleOffset, zTraceMid),
    {
      color: palette.resonatorColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      edgeColor: '#7c2d12',
    },
  )
  addCadPart(
    ctx,
    makeBoxZUp(padLen, padWid, tCu * 1.25, xFeed1Start + padLen * 0.5, -yCoupleOffset, zTraceMid),
    {
      color: '#facc15',
      metalness: 0.93,
      roughness: 0.17,
    },
  )

  // Port 2 coupled arm + feed lead (+X side, +Y offset)
  const xFeed2Start = 0.5 * lRes - lQuarter
  const xFeed2End = 0.5 * subLenX
  const feed2Len = xFeed2End - xFeed2Start
  addCadPart(
    ctx,
    makeBoxZUp(feed2Len, wFeed, tCu, 0.5 * (xFeed2Start + xFeed2End), yCoupleOffset, zTraceMid),
    {
      color: palette.resonatorColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      edgeColor: '#7c2d12',
    },
  )
  addCadPart(
    ctx,
    makeBoxZUp(padLen, padWid, tCu * 1.25, xFeed2End - padLen * 0.5, yCoupleOffset, zTraceMid),
    {
      color: '#facc15',
      metalness: 0.93,
      roughness: 0.17,
    },
  )

  // Edge-launch port end-blocks on -X and +X board edges
  for (const [dir, yPort] of [
    [-1, -yCoupleOffset],
    [1, yCoupleOffset],
  ] as const) {
    const xEdge = dir * 0.5 * subLenX
    const blockThick = Math.max(Math.min(0.8, lLead * 0.35), h * 0.65)
    addCadPart(
      ctx,
      makeBoxZUp(
        blockThick,
        padWid * 1.5,
        h + tCu * 2,
        xEdge + dir * blockThick * 0.5,
        yPort,
        0.5 * (h + tCu * 2),
      ),
      {
        color: '#d4a017',
        metalness: 0.88,
        roughness: 0.24,
      },
    )
  }

  // 5) EM Standing-Wave Ribbon Overlay: |cos(pi * x' / L)| peaking at both open ends!
  const canopyBaseZ = zSubTop + tCu + Math.max(Math.min(0.06, h * 0.08), h * 0.05)
  const canopyPeakH = Math.max(h * 1.85, w * 1.4)
  const ribbonHalfW = 0.5 * w + gap + 0.35 * wFeed

  const ribbonGeom = makeStandingWaveSurface(64, 14, (u, v) => {
    const x = (u - 0.5) * lRes
    // u in [0, 1] => cos(pi * u): |1| at u=0 (-L/2), 0 at u=0.5 (center), |1| at u=1 (+L/2)
    const standingE = Math.abs(Math.cos(Math.PI * u))
    const transProfile = Math.cos((v - 0.5) * Math.PI * 0.88)
    const y = (v - 0.5) * 2 * ribbonHalfW
    const z = canopyBaseZ + canopyPeakH * (0.14 + 0.86 * standingE) * transProfile
    return {
      x,
      y,
      z,
      intensity: standingE,
    }
  })

  addFieldPart(ctx, ribbonGeom, {
    vertexColors: true,
    opacity: 0.52,
    phaseOffset: 0,
    pulseScale: [0.005, 0.025, 0.055],
  })

  // Dielectric E-field concentration pads under the two open-circuit resonator tips
  const tipLen = lRes * 0.16
  for (const signX of [-1, 1] as const) {
    const tipSlab = makeBoxZUp(
      tipLen,
      w * 1.7,
      h * 0.92,
      signX * (0.5 * lRes - tipLen * 0.5),
      0,
      zGndTop + h * 0.5,
    )
    addFieldPart(ctx, tipSlab, {
      color: '#fb7185',
      opacity: 0.32,
      phaseOffset: 0,
      pulseScale: [0.02, 0.04, 0.02],
    })
  }

  // Central current-peak H-field magnetic loop wrapping around x = 0
  const hLoopRadius = Math.max(w * 0.95, h * 0.85)
  const hTorus = new THREE.TorusGeometry(
    hLoopRadius,
    Math.max(Math.min(0.1, hLoopRadius * 0.16), hLoopRadius * 0.16),
    16,
    44,
  )
  hTorus.rotateY(Math.PI / 2) // Ring lies in YZ plane encircling the X-directed strip!
  addFieldPart(ctx, hTorus, {
    color: '#22d3ee',
    opacity: 0.42,
    phaseOffset: Math.PI * 0.5,
    pulseScale: [0.03, 0.045, 0.045],
    position: [0, 0, zSubTop + tCu * 0.5],
  })
}

// ============================================================================
// 3. Stepped-Impedance LPF Single L-C Unit Cell
// ============================================================================

export function buildLpfUnit(ctx: SceneBuilderCtx, unit: ResonatorUnit3DSpec): void {
  const palette = resolveConductorPalette(unit.material, true)
  const er = clamp(unit.er ?? 4.4, 1.0, 100)
  const h = clamp(unit.height_mm ?? 1.6, 0.1, 20)
  const wHigh = clamp(unit.w_high_mm ?? 0.45, 0.08, 12)
  const lHigh = clamp(unit.l_high_mm ?? 8.5, 0.5, 120)
  const wLow = clamp(unit.w_low_mm ?? 9.2, Math.max(1.0, wHigh * 1.8), 80)
  const lLow = clamp(unit.l_low_mm ?? 6.8, 0.5, 120)
  const w50 = clamp(unit.feed_width_mm ?? Math.sqrt(wHigh * wLow), 0.25, 25)

  const tCu = clamp(h * 0.065, 0.045, 0.14)
  const lStub = clamp((lHigh + lLow) * 0.26, 2.8, 12)
  const totalTraceX = lStub + lHigh + lLow + lStub
  const subWidY = Math.max(wLow * 1.75, w50 * 3.5, 14)

  const zGndTop = tCu
  const zSubTop = zGndTop + h
  const zTraceMid = zSubTop + tCu * 0.5

  // X layout centered around 0: [Stub1 | High-Z Inductor | Low-Z Capacitor | Stub2]
  const x0 = -0.5 * totalTraceX
  const x1 = x0 + lStub
  const x2 = x1 + lHigh
  const x3 = x2 + lLow
  const x4 = x3 + lStub

  // 1) Ground Plane + Substrate
  addCadPart(ctx, makeBoxZUp(totalTraceX, subWidY, tCu, 0, 0, tCu * 0.5), {
    color: '#c96f4b',
    metalness: 0.88,
    roughness: 0.24,
  })
  addCadPart(ctx, makeBoxZUp(totalTraceX, subWidY, h, 0, 0, zGndTop + h * 0.5), {
    color: resolveSubstrateColor(er),
    metalness: 0.06,
    roughness: 0.58,
    opacity: 0.86, // Slight translucency so parallel-plate E-field slab under Low-Z patch shines clearly
    edgeColor: '#115e59',
  })

  // 2) Stepped-Impedance Copper Trace Sections
  // 50Ω Input Stub
  addCadPart(ctx, makeBoxZUp(lStub, w50, tCu, 0.5 * (x0 + x1), 0, zTraceMid), {
    color: palette.resonatorColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
  })
  // Narrow High-Z Inductive Strip
  addCadPart(ctx, makeBoxZUp(lHigh, wHigh, tCu, 0.5 * (x1 + x2), 0, zTraceMid), {
    color: palette.resonatorColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
  })
  // Wide Low-Z Capacitive Patch
  addCadPart(ctx, makeBoxZUp(lLow, wLow, tCu, 0.5 * (x2 + x3), 0, zTraceMid), {
    color: palette.resonatorColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
  })
  // 50Ω Output Stub
  addCadPart(ctx, makeBoxZUp(lStub, w50, tCu, 0.5 * (x3 + x4), 0, zTraceMid), {
    color: palette.resonatorColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
  })

  // Input/Output edge launch port blocks
  const blockThick = Math.max(0.8, h * 0.6)
  for (const dir of [-1, 1] as const) {
    addCadPart(
      ctx,
      makeBoxZUp(
        blockThick,
        w50 * 1.9,
        h + tCu * 2,
        dir * (0.5 * totalTraceX + blockThick * 0.5),
        0,
        0.5 * (h + tCu * 2),
      ),
      {
        color: '#d4a017',
        metalness: 0.88,
        roughness: 0.24,
      },
    )
  }

  // 3) EM Field Overlay:
  // (a) Cyan H-field magnetic halo + flux rings around narrow High-Z inductive strip
  const xIndMid = 0.5 * (x1 + x2)
  const rHalo = Math.max(wHigh * 1.9, h * 0.8)
  const indTube = makeHorizontalXCylinder(rHalo, lHigh * 0.9, xIndMid, 0, 0, 32)
  addFieldPart(ctx, indTube, {
    color: '#06b6d4',
    opacity: 0.22,
    phaseOffset: Math.PI * 0.5,
    pulseScale: [0.01, 0.05, 0.05],
    position: [0, 0, zTraceMid],
  })

  for (const frac of [0.22, 0.5, 0.78]) {
    const ring = new THREE.TorusGeometry(
      rHalo * 1.18,
      Math.max(Math.min(0.09, rHalo * 0.14), rHalo * 0.14),
      16,
      40,
    )
    ring.rotateY(Math.PI / 2)
    addFieldPart(ctx, ring, {
      color: '#22d3ee',
      opacity: frac === 0.5 ? 0.46 : 0.34,
      phaseOffset: Math.PI * 0.5,
      pulseScale: [0.02, 0.045, 0.045],
      position: [x1 + lHigh * frac, 0, zTraceMid],
    })
  }

  // (b) Warm Amber/Rose Capacitive E-field slab under & fringing above the wide Low-Z patch
  const xCapMid = 0.5 * (x2 + x3)
  const underCapSlab = makeBoxZUp(lLow * 1.04, wLow * 1.05, h * 0.94, 0, 0, 0)
  addFieldPart(ctx, underCapSlab, {
    color: '#f59e0b',
    opacity: 0.44,
    phaseOffset: 0,
    pulseScale: [0.025, 0.025, 0.02],
    position: [xCapMid, 0, zGndTop + h * 0.5],
  })

  const topCapAura = makeStandingWaveSurface(24, 24, (u, v) => {
    const lx = (u - 0.5) * lLow * 1.12
    const ly = (v - 0.5) * wLow * 1.12
    const dome = Math.cos((u - 0.5) * Math.PI * 0.85) * Math.cos((v - 0.5) * Math.PI * 0.85)
    return {
      x: xCapMid + lx,
      y: ly,
      z: zSubTop + tCu + h * 0.55 * dome,
      intensity: 0.65 + 0.35 * dome,
    }
  })
  addFieldPart(ctx, topCapAura, {
    vertexColors: true,
    opacity: 0.38,
    phaseOffset: 0,
    pulseScale: [0.02, 0.02, 0.05],
  })
}

// ============================================================================
// 4. Rectangular Waveguide TE101 Cavity + Symmetric Inductive Irises
// ============================================================================

export function buildWaveguideRectUnit(ctx: SceneBuilderCtx, unit: ResonatorUnit3DSpec): void {
  const palette = resolveConductorPalette(unit.material, false)
  const a = clamp(unit.a_mm ?? 22.86, 0.35, 300) // Broad wall along Y
  const b = clamp(unit.b_mm ?? 10.16, 0.18, 200) // Narrow wall height along Z
  const d = clamp(unit.cavity_length_mm ?? 19.8, 0.3, 320) // Cavity length along X
  const wIris = clamp(unit.iris_width_mm ?? a * 0.42, a * 0.08, a * 0.92)

  const tWall = clamp(Math.min(a, b) * 0.14, Math.min(1.3, Math.min(a, b) * 0.18), 3.4)
  const tIris = clamp(d * 0.06, Math.min(0.9, d * 0.08), 2.2)
  const feedPortLen = clamp(d * 0.22, Math.min(3.2, d * 0.28), 8.5)
  const totalLenX = d + 2 * (tIris + feedPortLen)

  const zInnerBot = tWall
  const zInnerTop = tWall + b
  const zOuterTop = zInnerTop + tWall

  // 1) Bottom Broad Wall + Back (+Y) Narrow Wall (always visible)
  addCadPart(ctx, makeBoxZUp(totalLenX, a + 2 * tWall, tWall, 0, 0, tWall * 0.5), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
  })
  addCadPart(ctx, makeBoxZUp(totalLenX, tWall, b, 0, 0.5 * a + 0.5 * tWall, zInnerBot + 0.5 * b), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
  })

  // 2) Front (-Y) & Top (+Z) Walls:
  // Cutaway mode: keep outer waveguide collars intact, open panoramic window over the resonant cavity!
  const collarSpanX = feedPortLen + tIris
  for (const signX of [-1, 1] as const) {
    const cxCollar = signX * (0.5 * d + 0.5 * collarSpanX)
    addCadPart(
      ctx,
      makeBoxZUp(collarSpanX, tWall, b, cxCollar, -0.5 * a - 0.5 * tWall, zInnerBot + 0.5 * b),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness,
        visibilityMode: 'cutaway_only',
      },
    )
    addCadPart(
      ctx,
      makeBoxZUp(collarSpanX, a + 2 * tWall, tWall, cxCollar, 0, zInnerTop + 0.5 * tWall),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness,
        visibilityMode: 'cutaway_only',
      },
    )
  }
  // Narrow rear rim on top wall in cutaway mode so iris top contact is clear
  const rearRimY = a * 0.24
  addCadPart(
    ctx,
    makeBoxZUp(
      d,
      rearRimY + tWall,
      tWall,
      0,
      0.5 * a + tWall - 0.5 * (rearRimY + tWall),
      zInnerTop + 0.5 * tWall,
    ),
    {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      visibilityMode: 'cutaway_only',
    },
  )

  // Closed mode: full front wall + semi-transparent top wall
  addCadPart(ctx, makeBoxZUp(totalLenX, tWall, b, 0, -0.5 * a - 0.5 * tWall, zInnerBot + 0.5 * b), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
    visibilityMode: 'closed_only',
  })
  addCadPart(ctx, makeBoxZUp(totalLenX, a + 2 * tWall, tWall, 0, 0, zInnerTop + 0.5 * tWall), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
    opacity: 0.32,
    visibilityMode: 'closed_only',
    renderOrder: 2,
  })

  // 3) Symmetric Inductive Iris Walls at x = +/- (d/2 + tIris/2)
  const vaneWidY = 0.5 * (a - wIris)
  for (const signX of [-1, 1] as const) {
    const xIris = signX * (0.5 * d + 0.5 * tIris)
    for (const signY of [-1, 1] as const) {
      const yVane = signY * (0.5 * wIris + 0.5 * vaneWidY)
      addCadPart(ctx, makeBoxZUp(tIris, vaneWidY, b, xIris, yVane, zInnerBot + 0.5 * b), {
        color: palette.resonatorColor,
        metalness: Math.min(0.94, palette.metalness + 0.04),
        roughness: Math.max(0.15, palette.roughness - 0.04),
      })
    }
  }

  // 4) Input / Output Rectangular Waveguide Flange Collars (z >= 0)
  const flangeThick = clamp(tWall * 0.95, Math.min(1.4, tWall * 0.95), 3.0)
  const flangePadY = tWall * 1.4
  const flangeTopPadZ = tWall * 1.2
  for (const signX of [-1, 1] as const) {
    const xFlange = signX * (0.5 * totalLenX - 0.5 * flangeThick)
    const flangeShape = new THREE.Shape()
    const fy = 0.5 * a + tWall + flangePadY
    // Keep bottom flush at z = 0 so Z >= 0 strictly holds
    flangeShape.moveTo(-fy, 0)
    flangeShape.lineTo(fy, 0)
    flangeShape.lineTo(fy, zOuterTop + flangeTopPadZ)
    flangeShape.lineTo(-fy, zOuterTop + flangeTopPadZ)
    flangeShape.closePath()

    const aperture = new THREE.Path()
    aperture.moveTo(-0.5 * a, zInnerBot)
    aperture.lineTo(-0.5 * a, zInnerTop)
    aperture.lineTo(0.5 * a, zInnerTop)
    aperture.lineTo(0.5 * a, zInnerBot)
    aperture.closePath()
    flangeShape.holes.push(aperture)

    const flangeGeom = new THREE.ExtrudeGeometry(flangeShape, {
      depth: flangeThick,
      bevelEnabled: false,
    })
    // Map Shape (Y, Z) extruded along +Z' into world (X, Y, Z) with det = +1
    const basis = new THREE.Matrix4().set(
      0, 0, 1, xFlange - 0.5 * flangeThick,
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 0, 1,
    )
    flangeGeom.applyMatrix4(basis)
    flangeGeom.computeVertexNormals()

    addCadPart(ctx, flangeGeom, {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness + 0.03,
    })
  }

  // 5) EM Standing-Wave Field Overlay: TE101 Mode sin(pi*x'/d) * sin(pi*y'/a)
  const zMid = zInnerBot + 0.5 * b
  const te101Sheet = makeStandingWaveSurface(40, 40, (u, v) => {
    const x = (u - 0.5) * d * 0.94
    const y = (v - 0.5) * a * 0.94
    const env = Math.sin(Math.PI * u) * Math.sin(Math.PI * v)
    const z = zInnerBot + b * (0.16 + 0.68 * env)
    return { x, y, z, intensity: env }
  })
  addFieldPart(ctx, te101Sheet, {
    vertexColors: true,
    opacity: 0.48,
    phaseOffset: 0,
    pulseScale: [0.02, 0.02, 0.045],
  })

  // Nested central TE101 vertical E_z hot-spot ellipsoids
  const coreLobe = new THREE.SphereGeometry(1, 32, 24)
  coreLobe.scale(d * 0.26, a * 0.26, b * 0.42)
  addFieldPart(ctx, coreLobe, {
    color: '#fb7185',
    opacity: 0.36,
    phaseOffset: 0,
    pulseScale: [0.04, 0.04, 0.03],
    position: [0, 0, zMid],
  })

  // Circulating XY-plane H-field loop inside the TE101 cavity
  const hLoopR = Math.min(d, a) * 0.34
  const hLoop = new THREE.TorusGeometry(
    hLoopR,
    Math.max(Math.min(0.18, b * 0.055), b * 0.055),
    16,
    56,
  )
  hLoop.scale(d / Math.max(1e-3, Math.min(d, a)) * 0.85, a / Math.max(1e-3, Math.min(d, a)) * 0.85, 1)
  addFieldPart(ctx, hLoop, {
    color: '#22d3ee',
    opacity: 0.34,
    phaseOffset: Math.PI * 0.5,
    pulseScale: [0.03, 0.03, 0.03],
    position: [0, 0, zMid],
  })
}

// ============================================================================
// 5. Circular Waveguide TE111 Cylindrical Cavity Resonator (Oriented Along +X)
// ============================================================================

export function buildWaveguideCircularUnit(ctx: SceneBuilderCtx, unit: ResonatorUnit3DSpec): void {
  const palette = resolveConductorPalette(unit.material, false)
  const screwPal = resolveScrewPalette(unit.screw_material)
  const rIn = clamp(unit.radius_mm ?? 11.5, 0.25, 160)
  const cavLen = clamp(unit.cavity_length_mm ?? 26.0, 0.35, 360)
  const rIris = clamp(
    unit.iris_width_mm !== undefined ? unit.iris_width_mm * 0.5 : rIn * 0.36,
    rIn * 0.1,
    rIn * 0.88,
  )

  const tWall = clamp(rIn * 0.16, Math.min(1.5, rIn * 0.18), 3.8)
  const tIris = clamp(tWall * 0.85, Math.min(1.2, tWall * 0.85), 3.2)
  const rOut = rIn + tWall
  const stubLen = clamp(cavLen * 0.22, Math.min(3.0, cavLen * 0.25), 8.0)
  const flangeThick = clamp(tWall * 1.1, Math.min(1.8, tWall * 1.1), 3.8)
  const flangeR = rOut + Math.max(Math.min(3.0, rIn * 0.45), rIn * 0.34)
  const cradleH = Math.max(Math.min(1.5, rOut * 0.25), rOut * 0.2)
  const zCenter = cradleH + rOut

  // Helper: extrude a 2D (Y, Z-zCenter) THREE.Shape along +X from xStart to xStart + depth (det = +1)
  const extrudeAlongX = (shape: THREE.Shape, depth: number, xStart: number, curveSegments = 56) => {
    const geom = new THREE.ExtrudeGeometry(shape, {
      depth,
      bevelEnabled: false,
      curveSegments,
    })
    const basis = new THREE.Matrix4().set(
      0, 0, 1, xStart,
      1, 0, 0, 0,
      0, 1, 0, zCenter,
      0, 0, 0, 1,
    )
    geom.applyMatrix4(basis)
    geom.computeVertexNormals()
    return geom
  }

  const xCav0 = -0.5 * cavLen
  const xCav1 = 0.5 * cavLen
  const xIrisL0 = xCav0 - tIris
  const xIrisR0 = xCav1
  const xStubL0 = xIrisL0 - stubLen
  const xStubR0 = xCav1 + tIris
  const xFlangeL0 = xStubL0 - flangeThick
  const xFlangeR0 = xStubR0 + stubLen
  const bodySpanX = (xStubR0 + stubLen) - xStubL0

  // 1) Flat Machined Bench Mounting Cradle Rail seated at z in [0, cradleH]
  addCadPart(ctx, makeBoxZUp(bodySpanX, rOut * 1.12, cradleH, 0, 0, cradleH * 0.5), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness + 0.04,
  })

  // 2) Input (-X) & Output (+X) UG Circular Flanges + Port Stub Barrels + Inductive Iris Diaphragms
  const flangeShape = new THREE.Shape()
  flangeShape.absarc(0, 0, flangeR, 0, Math.PI * 2, false)
  const flangeHole = new THREE.Path()
  flangeHole.absarc(0, 0, rIn, 0, Math.PI * 2, true)
  flangeShape.holes.push(flangeHole)

  for (const [fIdx, xFl0] of [
    [0, xFlangeL0],
    [1, xFlangeR0],
  ] as const) {
    addCadPart(ctx, extrudeAlongX(flangeShape, flangeThick, xFl0, 48), {
      color: '#64748b',
      metalness: 0.86,
      roughness: 0.25,
    })
    // UG flange alignment dowels seated flush on outer flange face
    const rBolt = 0.5 * (rOut + flangeR)
    const boltLen = Math.min(0.6, flangeThick * 0.45)
    const boltR = Math.max(Math.min(0.35, (flangeR - rOut) * 0.12), Math.min(0.85, (flangeR - rOut) * 0.18))
    const xPinCenter = fIdx === 0 ? xFl0 - 0.5 * boltLen : xFl0 + flangeThick + 0.5 * boltLen
    for (const angDeg of [45, 225]) {
      const angRad = (angDeg * Math.PI) / 180
      addCadPart(
        ctx,
        makeHorizontalXCylinder(
          boltR,
          boltLen,
          xPinCenter,
          rBolt * Math.cos(angRad),
          zCenter + rBolt * Math.sin(angRad),
          12,
        ),
        {
          color: '#cbd5e1',
          metalness: 0.85,
          roughness: 0.28,
        },
      )
    }
  }

  const barrelFullShape = new THREE.Shape()
  barrelFullShape.absarc(0, 0, rOut, 0, Math.PI * 2, false)
  const barrelHole = new THREE.Path()
  barrelHole.absarc(0, 0, rIn, 0, Math.PI * 2, true)
  barrelFullShape.holes.push(barrelHole)

  for (const xSt0 of [xStubL0, xStubR0]) {
    addCadPart(ctx, extrudeAlongX(barrelFullShape, stubLen, xSt0, 52), {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
    })
  }

  const irisShape = new THREE.Shape()
  irisShape.absarc(0, 0, rOut, 0, Math.PI * 2, false)
  const irisHole = new THREE.Path()
  irisHole.absarc(0, 0, rIris, 0, Math.PI * 2, true)
  irisShape.holes.push(irisHole)

  for (const xIr0 of [xIrisL0, xIrisR0]) {
    addCadPart(ctx, extrudeAlongX(irisShape, tIris, xIr0, 56), {
      color: palette.resonatorColor,
      metalness: Math.min(0.94, palette.metalness + 0.04),
      roughness: Math.max(0.15, palette.roughness - 0.04),
    })
  }

  // 3a) Cutaway 270° Cylindrical Cavity Barrel along +X: opens front-top (-Y, +Z) quadrant [pi/2 .. pi]
  //     facing the Iso camera (+X, -Y, +Z) while preserving the top (+Z) ridge for the radial tuning screw!
  const cutStart = Math.PI
  const cutEnd = 2.5 * Math.PI
  const cutCylShape = new THREE.Shape()
  cutCylShape.moveTo(rIn * Math.cos(cutStart), rIn * Math.sin(cutStart))
  cutCylShape.lineTo(rOut * Math.cos(cutStart), rOut * Math.sin(cutStart))
  cutCylShape.absarc(0, 0, rOut, cutStart, cutEnd, false)
  cutCylShape.lineTo(rIn * Math.cos(cutEnd), rIn * Math.sin(cutEnd))
  cutCylShape.absarc(0, 0, rIn, cutEnd, cutStart, true)
  cutCylShape.closePath()

  addCadPart(ctx, extrudeAlongX(cutCylShape, cavLen, xCav0, 60), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
    visibilityMode: 'cutaway_only',
  })

  // 3b) Closed Semi-Transparent 360° Cylindrical Cavity Barrel along +X
  addCadPart(ctx, extrudeAlongX(barrelFullShape, cavLen, xCav0, 60), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
    opacity: 0.34,
    visibilityMode: 'closed_only',
    renderOrder: 2,
  })

  // 4) Grounded Radial Tuning Screws terminating cleanly at the barrel wall (zero interpenetration into [rIn, rOut]!)
  const isDualMode = Boolean(unit.dual_mode)
  const rScrew = clamp(
    (unit.tuning_screw_diameter_mm ?? rIn * 0.18) * 0.5,
    Math.min(0.35, rIn * 0.06),
    Math.min(2.0, rIn * 0.22),
  )
  const rInChord = Math.sqrt(Math.max(1e-5, (rIn * Math.cos(Math.PI / 60)) ** 2 - rScrew * rScrew))
  const tipClr = Math.max(0.015, rScrew * 0.16)
  const minTipRadius = isDualMode
    ? (rScrew + tipClr) / Math.sin(Math.PI / 8)
    : rScrew + tipClr
  const maxSafePen = Math.max(0.02, rIn - minTipRadius)
  const minPenFloor = Math.min(0.25, maxSafePen * 0.35)
  const screwPen = clamp(
    unit.tuning_screw_depth_mm !== undefined ? unit.tuning_screw_depth_mm : rIn * 0.24,
    minPenFloor,
    Math.min(rIn * 0.72, maxSafePen),
  )
  const bossR = rScrew * 1.85
  const bossH = clamp(tWall * 0.55, Math.min(0.8, tWall * 0.55), 2.0)
  const nutH = clamp(bossH * 0.75, Math.min(0.7, bossH * 0.75), 1.6)
  const headExt = clamp(rIn * 0.12, Math.min(0.9, rIn * 0.16), 2.4)

  // Helper to place a split radial grounded tuning screw assembly at angle phiRad in the YZ plane (0 = +Z, +pi/2 = +Y)
  const addRadialScrew = (phiRad: number, penMm: number, shaftColor: string, nutColor: string) => {
    const effPen = clamp(penMm, minPenFloor, maxSafePen)
    const rTip = Math.max(minTipRadius, rIn - effPen)
    const innerLen = Math.max(0.02, rInChord - rTip)
    const innerTipGeom = makeVerticalCylinder(
      rScrew,
      rScrew,
      innerLen,
      0,
      0,
      rTip + 0.5 * innerLen,
      24,
    )
    innerTipGeom.rotateX(-phiRad)
    innerTipGeom.translate(0, 0, zCenter)
    addCadPart(ctx, innerTipGeom, {
      color: shaftColor,
      metalness: screwPal.metalness,
      roughness: screwPal.roughness,
      edgeColor: screwPal.edgeColor,
    })

    const bossGeom = makeVerticalCylinder(bossR, bossR, bossH, 0, 0, rOut + 0.5 * bossH, 24)
    bossGeom.rotateX(-phiRad)
    bossGeom.translate(0, 0, zCenter)
    addCadPart(ctx, bossGeom, {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
    })

    const nutGeom = makeVerticalCylinder(
      rScrew * 1.65,
      rScrew * 1.65,
      nutH,
      0,
      0,
      rOut + bossH + 0.5 * nutH,
      6,
    )
    nutGeom.rotateX(-phiRad)
    nutGeom.translate(0, 0, zCenter)
    addCadPart(ctx, nutGeom, {
      color: nutColor,
      metalness: screwPal.metalness,
      roughness: Math.min(0.34, screwPal.roughness + 0.05),
      edgeColor: screwPal.edgeColor,
    })

    const outerBase = rOut + bossH + nutH
    const outerStubGeom = makeVerticalCylinder(
      rScrew,
      rScrew,
      headExt,
      0,
      0,
      outerBase + 0.5 * headExt,
      24,
    )
    outerStubGeom.rotateX(-phiRad)
    outerStubGeom.translate(0, 0, zCenter)
    addCadPart(ctx, outerStubGeom, {
      color: shaftColor,
      metalness: screwPal.metalness,
      roughness: screwPal.roughness,
      edgeColor: screwPal.edgeColor,
    })
  }

  // Primary vertical (+Z) TE11 frequency tuning screw
  addRadialScrew(0, screwPen, screwPal.shaftColor, screwPal.nutColor)
  // Orthogonal horizontal (+Y) TE11 polarization screw + 45° (+Y/+Z) inter-mode coupling screw (dual-mode only!)
  if (isDualMode) {
    addRadialScrew(0.5 * Math.PI, screwPen * 0.85, '#38bdf8', screwPal.nutColor)
    addRadialScrew(0.25 * Math.PI, screwPen * 0.72, '#f59e0b', screwPal.nutColor)
  }

  // 5) EM Standing-Wave Field Overlay: TE111 Cylindrical Standing-Wave Lobe along +X
  const te111Core = new THREE.SphereGeometry(1, 36, 28)
  te111Core.scale(cavLen * 0.28, rIn * 0.44, rIn * 0.52)
  addFieldPart(ctx, te111Core, {
    color: '#fb7185',
    opacity: 0.44,
    phaseOffset: 0,
    pulseScale: [0.03, 0.04, 0.04],
    position: [0, 0, zCenter],
  })

  const te111Mid = new THREE.SphereGeometry(1, 36, 26)
  te111Mid.scale(cavLen * 0.41, rIn * 0.72, rIn * 0.78)
  addFieldPart(ctx, te111Mid, {
    color: '#f59e0b',
    opacity: 0.25,
    phaseOffset: 0,
    pulseScale: [0.035, 0.045, 0.045],
    position: [0, 0, zCenter],
  })

  // Axial standing-wave meridian sheet across (-Y, +Z) cutaway plane along X in [-cavLen/2, +cavLen/2]
  const axialSheet = makeStandingWaveSurface(36, 28, (u, v) => {
    const x = xCav0 + u * cavLen
    const axialEnv = Math.sin(Math.PI * u)
    const radFrac = (v - 0.5) * 1.84
    const radialEnv = Math.cos(radFrac * Math.PI * 0.5)
    const rPos = radFrac * rIn * 0.92
    return {
      x,
      y: -rPos * 0.7071,
      z: zCenter + rPos * 0.7071,
      intensity: clamp(radialEnv * axialEnv, 0, 1),
    }
  })
  addFieldPart(ctx, axialSheet, {
    vertexColors: true,
    opacity: 0.38,
    phaseOffset: 0,
    pulseScale: [0.015, 0.02, 0.02],
  })

  // Dual axial H-field circulation loops on either side of the TE111 transverse E-field plane
  for (const sign of [-1, 1] as const) {
    const hLoop = new THREE.TorusGeometry(
      cavLen * 0.28,
      Math.max(Math.min(0.18, rIn * 0.055), rIn * 0.055),
      16,
      48,
    )
    hLoop.scale(1.0, 0.65, 1.0)
    addFieldPart(ctx, hLoop, {
      color: '#22d3ee',
      opacity: 0.34,
      phaseOffset: Math.PI * 0.5,
      pulseScale: [0.03, 0.03, 0.03],
      position: [0, sign * rIn * 0.42, zCenter],
    })
  }
}

// ============================================================================
// 6. Substrate Integrated Waveguide (SIW) Cavity Unit + Via Fence + Tapers
// ============================================================================

export function buildWaveguideSiwUnit(ctx: SceneBuilderCtx, unit: ResonatorUnit3DSpec): void {
  const palette = resolveConductorPalette(unit.material, true)
  const er = clamp(unit.er ?? 2.2, 1.0, 40)
  const h = clamp(unit.height_mm ?? 0.787, 0.04, 10)
  const aSiw = clamp(unit.a_siw_mm ?? 12.4, 0.35, 150)
  const cavLen = clamp(unit.cavity_length_mm ?? 13.5, 0.35, 200)
  const dVia = clamp(unit.via_diameter_mm ?? 0.8, 0.05, Math.min(5, aSiw * 0.25))
  const pVia = clamp(unit.via_pitch_mm ?? 1.5, dVia * 1.18, Math.max(dVia * 2, 15))
  const wIris = clamp(unit.iris_width_mm ?? aSiw * 0.44, dVia * 2.2, aSiw * 0.84)
  const w50 = clamp(
    unit.feed_width_mm ?? Math.max(Math.min(0.8, aSiw * 0.15), h * 2.4),
    Math.min(0.25, wIris * 0.35),
    wIris * 0.75,
  )

  const tCu = clamp(h * 0.08, Math.min(0.045, h * 0.12), 0.12)
  const lTaper = clamp(cavLen * 0.34, Math.min(3.0, cavLen * 0.38), 10.0)
  const lFeed = clamp(cavLen * 0.2, Math.min(2.2, cavLen * 0.24), 6.5)
  const wTaperWide = clamp(wIris * 0.82, w50 * 1.35, aSiw * 0.72)

  const siwMetalLenX = cavLen + dVia * 2.6
  const totalBoardLenX = siwMetalLenX + 2 * (lTaper + lFeed)
  const marginY = Math.max(Math.min(2.6, aSiw * 0.28), dVia * 3.2)
  const totalBoardWidY = aSiw + 2 * marginY

  const zGndTop = tCu
  const zSubTop = zGndTop + h
  const zTopCuTop = zSubTop + tCu

  // 1) Bottom Copper Ground Plane + Dielectric Substrate
  addCadPart(ctx, makeBoxZUp(totalBoardLenX, totalBoardWidY, tCu, 0, 0, tCu * 0.5), {
    color: '#c96f4b',
    metalness: 0.88,
    roughness: 0.24,
  })
  addCadPart(ctx, makeBoxZUp(totalBoardLenX, totalBoardWidY, h, 0, 0, zGndTop + h * 0.5), {
    color: resolveSubstrateColor(er),
    metalness: 0.06,
    roughness: 0.56,
    opacity: 0.74, // Reveals the plated via barrels cleanly inside the substrate
    edgeColor: '#115e59',
  })

  // 2) Top SIW Copper Cladding:
  // Cutaway mode: central inspection window cut out of top cladding so via fence + TE101 field shine
  const siwHalfX = 0.5 * siwMetalLenX
  const siwHalfY = 0.5 * aSiw + dVia * 1.35
  const minHalfSpan = Math.min(siwHalfX, siwHalfY)
  const rimWidth = Math.min(
    Math.max(dVia * 1.85, Math.min(1.35, minHalfSpan * 0.35)),
    minHalfSpan * 0.65,
  )

  const cutCladShape = new THREE.Shape()
  cutCladShape.moveTo(-siwHalfX, -siwHalfY)
  cutCladShape.lineTo(siwHalfX, -siwHalfY)
  cutCladShape.lineTo(siwHalfX, siwHalfY)
  cutCladShape.lineTo(-siwHalfX, siwHalfY)
  cutCladShape.closePath()

  const winHalfX = Math.max(0.04, siwHalfX - rimWidth)
  const winHalfY = Math.max(0.04, siwHalfY - rimWidth)
  const windowHole = new THREE.Path()
  windowHole.moveTo(-winHalfX, -winHalfY)
  windowHole.lineTo(-winHalfX, winHalfY)
  windowHole.lineTo(winHalfX, winHalfY)
  windowHole.lineTo(winHalfX, -winHalfY)
  windowHole.closePath()
  cutCladShape.holes.push(windowHole)

  addCadPart(ctx, makeExtrudedShapeZUp(cutCladShape, tCu, zSubTop, 12), {
    color: palette.resonatorColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
    visibilityMode: 'cutaway_only',
  })

  // Closed mode: full SIW top copper cladding
  addCadPart(
    ctx,
    makeBoxZUp(siwMetalLenX, siwHalfY * 2, tCu, 0, 0, zSubTop + tCu * 0.5),
    {
      color: palette.resonatorColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      opacity: 0.58,
      visibilityMode: 'closed_only',
      renderOrder: 2,
    },
  )

  // 3) Microstrip Tapered Transitions + 50Ω Port Feeds on -X and +X
  for (const dir of [-1, 1] as const) {
    const xInner = dir * siwHalfX
    const xTaperEnd = dir * (siwHalfX + lTaper)
    const xBoardEnd = dir * (0.5 * totalBoardLenX)

    const taperShape = new THREE.Shape()
    if (dir === 1) {
      taperShape.moveTo(xInner, -0.5 * wTaperWide)
      taperShape.lineTo(xTaperEnd, -0.5 * w50)
      taperShape.lineTo(xBoardEnd, -0.5 * w50)
      taperShape.lineTo(xBoardEnd, 0.5 * w50)
      taperShape.lineTo(xTaperEnd, 0.5 * w50)
      taperShape.lineTo(xInner, 0.5 * wTaperWide)
    } else {
      taperShape.moveTo(xBoardEnd, -0.5 * w50)
      taperShape.lineTo(xTaperEnd, -0.5 * w50)
      taperShape.lineTo(xInner, -0.5 * wTaperWide)
      taperShape.lineTo(xInner, 0.5 * wTaperWide)
      taperShape.lineTo(xTaperEnd, 0.5 * w50)
      taperShape.lineTo(xBoardEnd, 0.5 * w50)
    }
    taperShape.closePath()

    addCadPart(ctx, makeExtrudedShapeZUp(taperShape, tCu, zSubTop, 8), {
      color: palette.resonatorColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
    })

    // Edge port connector block
    const blockThick = Math.max(Math.min(0.7, lFeed * 0.35), h * 0.85)
    addCadPart(
      ctx,
      makeBoxZUp(
        blockThick,
        w50 * 2.0,
        zTopCuTop,
        xBoardEnd + dir * blockThick * 0.5,
        0,
        0.5 * zTopCuTop,
      ),
      {
        color: '#d4a017',
        metalness: 0.88,
        roughness: 0.24,
      },
    )
  }

  // 4) Two Parallel Plated Via-Fence Rows + Transverse Inductive Iris Via Walls
  const viaCoords: Array<[number, number]> = []
  const nSideVias = clamp(Math.round(cavLen / pVia) + 1, 3, 64)
  for (let i = 0; i < nSideVias; i++) {
    const x = nSideVias === 1 ? 0 : -0.5 * cavLen + (i / (nSideVias - 1)) * cavLen
    viaCoords.push([x, -0.5 * aSiw])
    viaCoords.push([x, 0.5 * aSiw])
  }

  // Transverse iris vias at x = +/- cavLen / 2 outside the central iris_width_mm window
  const irisSpanOneSide = 0.5 * (aSiw - wIris) - pVia * 0.65
  if (irisSpanOneSide > dVia * 0.4) {
    const nIrisSide = clamp(Math.max(1, Math.round(irisSpanOneSide / pVia)), 1, 16)
    for (const signX of [-1, 1] as const) {
      const xIris = signX * 0.5 * cavLen
      for (const signY of [-1, 1] as const) {
        for (let k = 1; k <= nIrisSide; k++) {
          const yVia = signY * (0.5 * aSiw - k * (irisSpanOneSide / nIrisSide))
          if (Math.abs(yVia) > 0.5 * wIris + dVia * 0.45) {
            viaCoords.push([xIris, yVia])
          }
        }
      }
    }
  }

  const rVia = 0.5 * dVia
  const rPad = rVia * 1.38
  const viaTotalH = zTopCuTop + 0.02
  for (const [vx, vy] of viaCoords) {
    // Plated copper/gold via barrel
    addCadPart(
      ctx,
      makeVerticalCylinder(rVia, rVia, viaTotalH, vx, vy, 0.5 * viaTotalH, 20),
      {
        color: '#facc15',
        metalness: 0.92,
        roughness: 0.2,
        edgeOpacity: 0.25,
      },
    )
    // Top annular via pad ring
    addCadPart(
      ctx,
      makeVerticalCylinder(rPad, rPad, tCu * 0.45, vx, vy, zTopCuTop + tCu * 0.22, 20),
      {
        color: '#eab308',
        metalness: 0.9,
        roughness: 0.22,
        edgeOpacity: 0.2,
      },
    )
  }

  // 5) EM Standing-Wave Field Overlay: Confined TE101 Mode Strictly Inside Substrate [zGndTop, zSubTop] & Via Fence
  const aEff = Math.max(dVia * 1.5, aSiw - (dVia * dVia) / (0.95 * pVia))
  const lEff = Math.max(dVia * 1.5, cavLen - (dVia * dVia) / (0.95 * pVia))

  const siwTe101Surface = makeStandingWaveSurface(36, 36, (u, v) => {
    const x = (u - 0.5) * (lEff - dVia * 0.7)
    const y = (v - 0.5) * (aEff - dVia * 0.7)
    const env = Math.sin(Math.PI * u) * Math.sin(Math.PI * v)
    // Local Z centered around substrate midplane: [-0.38*h, +0.38*h] -> world [zGndTop + 0.12*h, zGndTop + 0.88*h] < zSubTop
    const z = (-0.38 + 0.76 * env) * h
    return { x, y, z, intensity: env }
  })
  addFieldPart(ctx, siwTe101Surface, {
    vertexColors: true,
    opacity: 0.52,
    phaseOffset: 0,
    pulseScale: [0.02, 0.02, 0.04],
    position: [0, 0, zGndTop + h * 0.5],
  })

  // Confined internal dielectric core glow strictly inside [zGndTop, zSubTop]
  const siwCore = new THREE.SphereGeometry(1, 28, 20)
  siwCore.scale(lEff * 0.28, aEff * 0.28, h * 0.4)
  addFieldPart(ctx, siwCore, {
    color: '#fb7185',
    opacity: 0.36,
    phaseOffset: 0,
    pulseScale: [0.035, 0.035, 0.02],
    position: [0, 0, zGndTop + h * 0.5],
  })

  // Circulating H-field loop confined strictly inside via fence & dielectric substrate [zGndTop, zSubTop]
  const siwHLoopTube = Math.min(h * 0.22, Math.max(h * 0.08, h * 0.14))
  const siwHLoop = new THREE.TorusGeometry(Math.min(lEff, aEff) * 0.32, siwHLoopTube, 14, 48)
  siwHLoop.scale(
    (lEff / Math.max(1e-3, Math.min(lEff, aEff))) * 0.82,
    (aEff / Math.max(1e-3, Math.min(lEff, aEff))) * 0.82,
    1,
  )
  addFieldPart(ctx, siwHLoop, {
    color: '#22d3ee',
    opacity: 0.38,
    phaseOffset: Math.PI * 0.5,
    pulseScale: [0.03, 0.03, 0.02],
    position: [0, 0, zGndTop + h * 0.5],
  })
}
