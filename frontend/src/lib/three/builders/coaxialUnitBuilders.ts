import * as THREE from 'three'
import {
  buildCoaxialPortFeed,
  buildCoaxialPostAndScrew,
} from './coaxialPostAndFeed'
import {
  addCadPart,
  addFieldPart,
  clamp,
  makeBoxZUp,
  makeExtrudedAnnularArcZUp,
  makeExtrudedFullAnnulusZUp,
  makeExtrudedShapeZUp,
  makeHorizontalXCylinder,
  makeVerticalCylinder,
  resolveConductorPalette,
  resolveScrewPalette,
} from './scenePrimitives'
import type {
  AddCadPartOptions,
  CavityCrossSection,
  CrossCouplingStyle,
  ResonatorUnit3DSpec,
  SceneBuilderCtx,
} from './unitTypes'

export function buildCoaxialUnit(ctx: SceneBuilderCtx, unit: ResonatorUnit3DSpec): void {
  const palette = resolveConductorPalette(unit.material, false, unit.resonator_material)
  const crossSection: CavityCrossSection = unit.cross_section ?? 'square'
  const isCircular = crossSection === 'circular'

  const dOut = clamp(unit.outer_diameter_mm ?? unit.cavity_width_mm ?? 24.0, 1.0, 240)
  const dIn = clamp(unit.inner_diameter_mm ?? dOut / 3.59, 0.2, dOut * 0.85)
  const rBore = dOut * 0.5

  const rodLen = clamp(unit.rod_length_mm ?? 25.0, 0.25, 320)
  const nomGap = clamp(unit.tuning_gap_mm ?? Math.max(0.25, rodLen * 0.12), 0.12, 80)
  const cavHeight = clamp(unit.cavity_height_mm ?? rodLen + nomGap + 2.5, rodLen + 0.12, 380)

  const baseWallThick =
    unit.wallThicknessMm !== undefined && Number.isFinite(unit.wallThicknessMm)
      ? clamp(unit.wallThicknessMm, 0.4, 30.0)
      : isCircular
        ? Math.min(3.0, Math.max(0.8, dOut * 0.2))
        : clamp(dOut * 0.125, dOut < 5 ? 0.8 : 2.4, 5.2)
  const sideWallThick =
    unit.sideWallThicknessMm !== undefined && Number.isFinite(unit.sideWallThicknessMm)
      ? clamp(unit.sideWallThicknessMm, 0.4, 30.0)
      : baseWallThick
  const portWallThick =
    unit.portWallThicknessMm !== undefined && Number.isFinite(unit.portWallThicknessMm)
      ? clamp(unit.portWallThicknessMm, 0.4, 30.0)
      : sideWallThick
  const hasPortWallOverride = Boolean(unit.tap_style)
  const activePortFace = unit.port_face ?? 'side_wall'
  const floorThick =
    hasPortWallOverride && activePortFace === 'bottom_floor' ? portWallThick : baseWallThick
  const lidThick =
    unit.coverThicknessMm !== undefined && Number.isFinite(unit.coverThicknessMm)
      ? clamp(unit.coverThicknessMm, 0.4, 30.0)
      : isCircular
        ? Math.max(dOut < 5 ? 0.6 : 2.0, baseWallThick * 0.86)
        : clamp(baseWallThick * 0.78, dOut < 5 ? 0.6 : 1.8, 6.0)
  const wallThick =
    hasPortWallOverride && activePortFace !== 'bottom_floor' ? portWallThick : sideWallThick
  const xMinOut = -rBore - sideWallThick
  const xMaxOut =
    rBore + (hasPortWallOverride && activePortFace === 'side_wall' ? portWallThick : sideWallThick)
  const yMinOut = -rBore - sideWallThick
  const yMaxOut =
    rBore + (hasPortWallOverride && activePortFace === 'end_wall' ? portWallThick : sideWallThick)
  const halfOut = rBore + wallThick

  const zFloorTop = floorThick
  const zLidBot = zFloorTop + cavHeight
  const zLidTop = zLidBot + lidThick

  const smaFlangeHalf = clamp(dOut * 0.16, 2.0, 4.5)
  const hasPlusXPort = !unit.tap_style || (unit.port_face ?? 'side_wall') === 'side_wall'

  // 1) Central Resonator Post + Live Tuning Screw + Local E/H Standing-Wave Overlays
  const postMetrics = buildCoaxialPostAndScrew(ctx, unit, palette, {
    cx: 0,
    cy: 0,
    rBore,
    dOut,
    dIn,
    rodLen,
    cavHeight,
    zFloorTop,
    zLidBot,
    zLidTop,
    lidThick,
    includeBaseHField: true,
  })

  const { rScrewClear, bossRadius, bossHeight } = postMetrics

  // 2) Cavity Baseplate, Housing Wall & Top Lid ('square' vs 'circular' with 90° front-right cutaway)
  if (isCircular) {
    // Turned circular baseplate with slight machined rim
    addCadPart(
      ctx,
      makeVerticalCylinder(halfOut * 1.03, halfOut * 1.03, floorThick, 0, 0, floorThick * 0.5, 64),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness + 0.04,
      },
    )

    // Clean 90° front-right cylindrical cutaway (inset slightly below +X only if +X carries an SMA bulkhead)
    const thetaCutStart = hasPlusXPort
      ? Math.asin(clamp((-smaFlangeHalf * 1.12) / halfOut, -0.52, -0.16))
      : 0
    const thetaCutEnd = 1.5 * Math.PI

    addCadPart(
      ctx,
      makeExtrudedAnnularArcZUp(
        rBore,
        halfOut,
        thetaCutStart,
        thetaCutEnd,
        cavHeight,
        0,
        0,
        zFloorTop,
        64,
      ),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness,
        visibilityMode: 'cutaway_only',
      },
    )

    addCadPart(
      ctx,
      makeExtrudedFullAnnulusZUp(rBore, halfOut, cavHeight, 0, 0, zFloorTop, 64),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness,
        opacity: 0.34,
        visibilityMode: 'closed_only',
        renderOrder: 2,
      },
    )

    // Cutaway 270° circular lid + optional tuning boss (solid lid when screwless)
    if (postMetrics.hasScrew) {
      addCadPart(
        ctx,
        makeExtrudedAnnularArcZUp(
          rScrewClear,
          halfOut * 1.02,
          0,
          1.5 * Math.PI,
          lidThick,
          0,
          0,
          zLidBot,
          56,
        ),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness + 0.03,
          visibilityMode: 'cutaway_only',
        },
      )

      addCadPart(
        ctx,
        makeExtrudedAnnularArcZUp(
          rScrewClear,
          bossRadius,
          0,
          1.5 * Math.PI,
          bossHeight,
          0,
          0,
          zLidTop,
          44,
        ),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness,
          visibilityMode: 'cutaway_only',
        },
      )

      // Closed semi-transparent circular lid
      addCadPart(
        ctx,
        makeExtrudedFullAnnulusZUp(rScrewClear, halfOut * 1.02, lidThick, 0, 0, zLidBot, 56),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness,
          opacity: 0.3,
          visibilityMode: 'closed_only',
          renderOrder: 2,
        },
      )
    } else {
      const solidCutLid = new THREE.Shape()
      solidCutLid.moveTo(0, 0)
      solidCutLid.absarc(0, 0, halfOut * 1.02, 0, 1.5 * Math.PI, false)
      solidCutLid.closePath()
      addCadPart(ctx, makeExtrudedShapeZUp(solidCutLid, lidThick, zLidBot, 56), {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness + 0.03,
        visibilityMode: 'cutaway_only',
      })
      addCadPart(
        ctx,
        makeVerticalCylinder(halfOut * 1.02, halfOut * 1.02, lidThick, 0, 0, zLidBot + lidThick * 0.5, 56),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness,
          opacity: 0.3,
          visibilityMode: 'closed_only',
          renderOrder: 2,
        },
      )
    }
  } else {
    // Machined square cavity housing with 1/4 front-right cutaway.
    // Default cavity_corner_radius_mm = 0 -> sharp 90° right-angle inner pocket (matches Step 3 & Step 4 full assembly).
    // Optional inner corner arc fillet (rCorner > 0) when user explicitly enables corner rounding.
    const spanOutX = xMaxOut - xMinOut
    const spanOutY = yMaxOut - yMinOut
    const midOutX = 0.5 * (xMinOut + xMaxOut)
    const midOutY = 0.5 * (yMinOut + yMaxOut)
    addCadPart(ctx, makeBoxZUp(spanOutX, spanOutY, floorThick, midOutX, midOutY, floorThick * 0.5), {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness + 0.04,
    })

    const rCorner = clamp(unit.cavity_corner_radius_mm ?? 0, 0, Math.max(0, rBore * 0.44))
    const hasCornerFillet = rCorner > 0.02
    const yCutMaxNeg = Math.max(0.15, rBore - (hasCornerFillet ? rCorner + 0.05 : 0.1))
    const yCutRight = hasPlusXPort
      ? -clamp(
          Math.max(smaFlangeHalf * 1.12, rBore * 0.28),
          Math.min(yCutMaxNeg, rBore * 0.22),
          yCutMaxNeg,
        )
      : 0

    const cutHousingShape = new THREE.Shape()
    cutHousingShape.moveTo(rBore, yCutRight)
    cutHousingShape.lineTo(xMaxOut, yCutRight)
    cutHousingShape.lineTo(xMaxOut, yMaxOut)
    cutHousingShape.lineTo(xMinOut, yMaxOut)
    cutHousingShape.lineTo(xMinOut, yMinOut)
    cutHousingShape.lineTo(0, yMinOut)
    cutHousingShape.lineTo(0, -rBore)
    if (hasCornerFillet) {
      cutHousingShape.lineTo(-rBore + rCorner, -rBore)
      cutHousingShape.absarc(-rBore + rCorner, -rBore + rCorner, rCorner, 1.5 * Math.PI, Math.PI, true)
      cutHousingShape.lineTo(-rBore, rBore - rCorner)
      cutHousingShape.absarc(-rBore + rCorner, rBore - rCorner, rCorner, Math.PI, 0.5 * Math.PI, true)
      cutHousingShape.lineTo(rBore - rCorner, rBore)
      cutHousingShape.absarc(rBore - rCorner, rBore - rCorner, rCorner, 0.5 * Math.PI, 0, true)
      cutHousingShape.lineTo(rBore, yCutRight)
    } else {
      cutHousingShape.lineTo(-rBore, -rBore)
      cutHousingShape.lineTo(-rBore, rBore)
      cutHousingShape.lineTo(rBore, rBore)
      cutHousingShape.lineTo(rBore, yCutRight)
    }
    cutHousingShape.closePath()

    addCadPart(ctx, makeExtrudedShapeZUp(cutHousingShape, cavHeight, zFloorTop, hasCornerFillet ? 36 : 8), {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      visibilityMode: 'cutaway_only',
    })

    const fullHousingShape = new THREE.Shape()
    fullHousingShape.moveTo(xMinOut, yMinOut)
    fullHousingShape.lineTo(xMaxOut, yMinOut)
    fullHousingShape.lineTo(xMaxOut, yMaxOut)
    fullHousingShape.lineTo(xMinOut, yMaxOut)
    fullHousingShape.closePath()
    const boreHole = new THREE.Path()
    if (hasCornerFillet) {
      boreHole.moveTo(-rBore + rCorner, -rBore)
      boreHole.absarc(-rBore + rCorner, -rBore + rCorner, rCorner, 1.5 * Math.PI, Math.PI, true)
      boreHole.lineTo(-rBore, rBore - rCorner)
      boreHole.absarc(-rBore + rCorner, rBore - rCorner, rCorner, Math.PI, 0.5 * Math.PI, true)
      boreHole.lineTo(rBore - rCorner, rBore)
      boreHole.absarc(rBore - rCorner, rBore - rCorner, rCorner, 0.5 * Math.PI, 0, true)
      boreHole.lineTo(rBore, -rBore + rCorner)
      boreHole.absarc(rBore - rCorner, -rBore + rCorner, rCorner, 0, -0.5 * Math.PI, true)
    } else {
      boreHole.moveTo(-rBore, -rBore)
      boreHole.lineTo(-rBore, rBore)
      boreHole.lineTo(rBore, rBore)
      boreHole.lineTo(rBore, -rBore)
    }
    boreHole.closePath()
    fullHousingShape.holes.push(boreHole)

    addCadPart(ctx, makeExtrudedShapeZUp(fullHousingShape, cavHeight, zFloorTop, hasCornerFillet ? 36 : 8), {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      opacity: 0.34,
      visibilityMode: 'closed_only',
      renderOrder: 2,
    })

    const cutLidShape = new THREE.Shape()
    if (postMetrics.hasScrew) {
      cutLidShape.moveTo(rScrewClear, 0)
      cutLidShape.lineTo(xMaxOut, 0)
      cutLidShape.lineTo(xMaxOut, yMaxOut)
      cutLidShape.lineTo(xMinOut, yMaxOut)
      cutLidShape.lineTo(xMinOut, yMinOut)
      cutLidShape.lineTo(0, yMinOut)
      cutLidShape.lineTo(0, -rScrewClear)
      cutLidShape.absarc(0, 0, rScrewClear, 1.5 * Math.PI, 0, true)
    } else {
      cutLidShape.moveTo(0, 0)
      cutLidShape.lineTo(xMaxOut, 0)
      cutLidShape.lineTo(xMaxOut, yMaxOut)
      cutLidShape.lineTo(xMinOut, yMaxOut)
      cutLidShape.lineTo(xMinOut, yMinOut)
      cutLidShape.lineTo(0, yMinOut)
    }
    cutLidShape.closePath()

    addCadPart(ctx, makeExtrudedShapeZUp(cutLidShape, lidThick, zLidBot, 48), {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness + 0.03,
      visibilityMode: 'cutaway_only',
    })

    if (postMetrics.hasScrew) {
      addCadPart(
        ctx,
        makeExtrudedAnnularArcZUp(
          rScrewClear,
          bossRadius,
          0,
          1.5 * Math.PI,
          bossHeight,
          0,
          0,
          zLidTop,
          40,
        ),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness,
          visibilityMode: 'cutaway_only',
        },
      )
    }

    const fullLidShape = new THREE.Shape()
    fullLidShape.moveTo(xMinOut, yMinOut)
    fullLidShape.lineTo(xMaxOut, yMinOut)
    fullLidShape.lineTo(xMaxOut, yMaxOut)
    fullLidShape.lineTo(xMinOut, yMaxOut)
    fullLidShape.closePath()
    if (postMetrics.hasScrew) {
      const screwHole = new THREE.Path()
      screwHole.absarc(0, 0, rScrewClear, 0, Math.PI * 2, true)
      fullLidShape.holes.push(screwHole)
    }

    addCadPart(ctx, makeExtrudedShapeZUp(fullLidShape, lidThick, zLidBot, 48), {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      opacity: 0.3,
      visibilityMode: 'closed_only',
      renderOrder: 2,
    })
  }

  // 3) I/O Port Tap Structure (direct_tap / capacitive_probe / inductive_loop) or Default SMA Probes
  buildCoaxialPortFeed(ctx, unit, palette, postMetrics, {
    isCircularWall: isCircular,
    rBore,
    rOuterWall: halfOut,
    wallThick,
    floorThick,
    zFloorTop,
    cavHeight,
    rodLen,
    smaFlangeHalf,
  })
}

// ============================================================================
// 1b. Dual-Cavity Coaxial Coupling & Cross-Coupling Unit (Calibration Step 3)
// ============================================================================

export function resolveDualIrisCouplingScrewDepth(
  crossCoupling: CrossCouplingStyle,
  cavHeight: number,
  irisCouplingScrewDepthMm: number | undefined,
): number {
  const botClr = cavHeight < 5 ? 0.25 : 1.5
  const defCrossD = cavHeight < 5 ? 0.45 : 2.5
  if (irisCouplingScrewDepthMm !== undefined && Number.isFinite(irisCouplingScrewDepthMm)) {
    if (irisCouplingScrewDepthMm > 0.05) {
      return Math.max(0, Math.min(cavHeight - botClr, irisCouplingScrewDepthMm))
    }
    if (crossCoupling === 'coupling_screw_window') {
      return Math.max(0, Math.min(cavHeight - botClr, Math.max(defCrossD, cavHeight * 0.12)))
    }
    return 0
  }
  if (crossCoupling === 'coupling_screw_window') {
    return Math.max(0, Math.min(cavHeight - botClr, Math.max(defCrossD, cavHeight * 0.12)))
  }
  return 0
}

export function buildCoaxialDualIrisUnit(ctx: SceneBuilderCtx, unit: ResonatorUnit3DSpec): void {
  const palette = resolveConductorPalette(unit.material, false, unit.resonator_material)
  const crossCoupling: CrossCouplingStyle = unit.cross_coupling_style ?? 'inductive_iris'
  const isCapCrossProbe = crossCoupling === 'capacitive_probe'
  const isReversedPost = crossCoupling === 'reversed_post' || crossCoupling === 'interdigital_inline'
  const isCircular = (unit.cross_section ?? 'square') === 'circular'

  const cavW = clamp(unit.cavity_width_mm ?? unit.outer_diameter_mm ?? 24.0, 1.0, 240)
  const dIn = clamp(unit.inner_diameter_mm ?? cavW / 3.59, 0.2, cavW * 0.85)
  const rBore = cavW * 0.5

  const rodLen = clamp(unit.rod_length_mm ?? 25.0, 0.25, 320)
  const nomGap = clamp(unit.tuning_gap_mm ?? Math.max(0.25, rodLen * 0.12), 0.12, 80)
  const cavHeight = clamp(unit.cavity_height_mm ?? rodLen + nomGap + 2.5, rodLen + 0.12, 380)

  const isOpenChannel =
    unit.channel_mode === 'open_channel' && crossCoupling === 'interdigital_inline'
  const effCouplingScrewDepth = isOpenChannel
    ? 0
    : resolveDualIrisCouplingScrewDepth(
        crossCoupling,
        cavHeight,
        unit.iris_coupling_screw_depth_mm,
      )
  const hasCouplingScrew = effCouplingScrewDepth > 0.05

  const tSeptum = isOpenChannel ? 0 : clamp(unit.iris_thickness_mm ?? 3.0, 0.25, 24.0)
  const rawIrisW =
    unit.iris_width_mm !== undefined
      ? unit.iris_width_mm
      : isCapCrossProbe
        ? cavW * 0.3
        : cavW * 0.48
  const wIris = isOpenChannel
    ? cavW
    : rawIrisW <= 0.15
      ? 0
      : clamp(rawIrisW, cavW * 0.06, cavW * 0.94)

  const baseWallThick =
    unit.wallThicknessMm !== undefined && Number.isFinite(unit.wallThicknessMm)
      ? clamp(unit.wallThicknessMm, 0.4, 30.0)
      : clamp(cavW * 0.12, cavW < 5 ? 0.8 : 2.4, 5.0)
  const wallThick =
    unit.sideWallThicknessMm !== undefined && Number.isFinite(unit.sideWallThicknessMm)
      ? clamp(unit.sideWallThicknessMm, 0.4, 30.0)
      : baseWallThick
  const floorThick = baseWallThick
  const lidThick =
    unit.coverThicknessMm !== undefined && Number.isFinite(unit.coverThicknessMm)
      ? clamp(unit.coverThicknessMm, 0.4, 30.0)
      : clamp(baseWallThick * 0.78, cavW < 5 ? 0.6 : 1.8, 6.0)

  const rightRodLen =
    unit.right_rod_length_mm !== undefined && Number.isFinite(unit.right_rod_length_mm)
      ? clamp(unit.right_rod_length_mm, 0.25, Math.max(0.25, cavHeight - 0.12))
      : rodLen
  const rightUnit: ResonatorUnit3DSpec =
    unit.right_tuning_screw_depth_mm !== undefined && Number.isFinite(unit.right_tuning_screw_depth_mm)
      ? { ...unit, rod_length_mm: rightRodLen, tuning_screw_depth_mm: unit.right_tuning_screw_depth_mm }
      : unit.right_rod_length_mm !== undefined
        ? { ...unit, rod_length_mm: rightRodLen }
        : unit

  const zFloorTop = floorThick
  const zLidBot = zFloorTop + cavHeight
  const zLidTop = zLidBot + lidThick

  const openPitch = isOpenChannel
    ? clamp(unit.post_spacing_mm ?? cavW * 1.05, Math.max(dIn + 0.2, cavW * 0.4), cavW * 2.5)
    : cavW + tSeptum
  const xLeft = -0.5 * openPitch
  const xRight = 0.5 * openPitch
  const totalOuterX = (isOpenChannel ? openPitch + cavW : 2 * cavW + tSeptum) + 2 * wallThick
  const totalOuterY = cavW + 2 * wallThick
  const halfOuterX = 0.5 * totalOuterX
  const halfOuterY = 0.5 * totalOuterY

  // 1) Left & Right Coaxial Resonator Posts + Tuning Screws (Right inverted from top lid for 'reversed_post')
  const leftPost = buildCoaxialPostAndScrew(ctx, unit, palette, {
    cx: xLeft,
    cy: 0,
    rBore,
    dOut: cavW,
    dIn,
    rodLen,
    cavHeight,
    zFloorTop,
    zLidBot,
    zLidTop,
    lidThick,
    floorThick,
    inverted: false,
    includeBaseHField: false,
    fieldIntensityScale: 0.92,
  })
  const rightPost = buildCoaxialPostAndScrew(ctx, rightUnit, palette, {
    cx: xRight,
    cy: 0,
    rBore,
    dOut: cavW,
    dIn,
    rodLen: rightRodLen,
    cavHeight,
    zFloorTop,
    zLidBot,
    zLidTop,
    lidThick,
    floorThick,
    inverted: isReversedPost,
    includeBaseHField: false,
    fieldIntensityScale: 0.92,
  })

  // 2) Solid CNC Dual-Cavity Baseplate + Back (+Y) & End (-X/+X) Housing Walls
  if (isReversedPost && rightPost.hasScrew) {
    const floorShape = new THREE.Shape()
    floorShape.moveTo(-halfOuterX, -halfOuterY)
    floorShape.lineTo(halfOuterX, -halfOuterY)
    floorShape.lineTo(halfOuterX, halfOuterY)
    floorShape.lineTo(-halfOuterX, halfOuterY)
    floorShape.closePath()
    const botScrewHole = new THREE.Path()
    botScrewHole.absarc(xRight, 0, rightPost.rScrewClear, 0, Math.PI * 2, true)
    floorShape.holes.push(botScrewHole)
    addCadPart(ctx, makeExtrudedShapeZUp(floorShape, floorThick, 0, 48), {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness + 0.04,
    })
  } else {
    addCadPart(ctx, makeBoxZUp(totalOuterX, totalOuterY, floorThick, 0, 0, floorThick * 0.5), {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness + 0.04,
    })
  }

  // Back (+Y) continuous housing wall
  addCadPart(
    ctx,
    makeBoxZUp(
      totalOuterX,
      wallThick,
      cavHeight,
      0,
      0.5 * cavW + 0.5 * wallThick,
      zFloorTop + 0.5 * cavHeight,
    ),
    {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
    },
  )

  // Left (-X) & Right (+X) outer end walls
  for (const signX of [-1, 1] as const) {
    addCadPart(
      ctx,
      makeBoxZUp(
        wallThick,
        totalOuterY,
        cavHeight,
        signX * (halfOuterX - 0.5 * wallThick),
        0,
        zFloorTop + 0.5 * cavHeight,
      ),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness,
      },
    )
  }

  // Optional circular pocket corner fillets in the back (+Y) and closed front (-Y) corners when cross_section === 'circular'
  // or when user explicitly sets cavity_corner_radius_mm > 0 on a square cavity (default 0 = sharp 90° right angle)
  const dualCornerR = (!isOpenChannel && isCircular)
    ? rBore
    : clamp(unit.cavity_corner_radius_mm ?? 0, 0, Math.max(0, rBore * 0.44))
  if (dualCornerR > 0.02) {
    const innerMaxR = isOpenChannel
      ? 0
      : wIris > 0.01 && !isCapCrossProbe
        ? Math.min(dualCornerR, Math.max(0, 0.5 * (cavW - wIris)))
        : dualCornerR
    const xOuterLeft = isOpenChannel ? -0.5 * (openPitch + cavW) + rBore : xLeft
    const xOuterRight = isOpenChannel ? 0.5 * (openPitch + cavW) - rBore : xRight
    const cornerSpecs: Array<{
      xc: number
      sx: -1 | 1
      sy: -1 | 1
      rc: number
      vis: 'always' | 'closed_only'
    }> = [
      { xc: xOuterLeft, sx: -1, sy: 1, rc: dualCornerR, vis: 'always' },
      { xc: xOuterRight, sx: 1, sy: 1, rc: dualCornerR, vis: 'always' },
      { xc: xOuterLeft, sx: -1, sy: -1, rc: dualCornerR, vis: 'closed_only' },
      { xc: xOuterRight, sx: 1, sy: -1, rc: dualCornerR, vis: 'closed_only' },
    ]
    if (!isOpenChannel && innerMaxR > 0.02) {
      cornerSpecs.push(
        { xc: xLeft, sx: 1, sy: 1, rc: innerMaxR, vis: 'always' },
        { xc: xRight, sx: -1, sy: 1, rc: innerMaxR, vis: 'always' },
        { xc: xLeft, sx: 1, sy: -1, rc: innerMaxR, vis: 'closed_only' },
        { xc: xRight, sx: -1, sy: -1, rc: innerMaxR, vis: 'closed_only' },
      )
    }
    for (const { xc, sx, sy, rc, vis } of cornerSpecs) {
      const cornerShape = new THREE.Shape()
      if (sx === -1 && sy === 1) {
        cornerShape.moveTo(-rBore, rBore)
        cornerShape.lineTo(-rBore, rBore - rc)
        cornerShape.absarc(-rBore + rc, rBore - rc, rc, Math.PI, 0.5 * Math.PI, true)
      } else if (sx === 1 && sy === 1) {
        cornerShape.moveTo(rBore, rBore)
        cornerShape.lineTo(rBore - rc, rBore)
        cornerShape.absarc(rBore - rc, rBore - rc, rc, 0.5 * Math.PI, 0, true)
      } else if (sx === -1 && sy === -1) {
        cornerShape.moveTo(-rBore, -rBore)
        cornerShape.lineTo(-rBore + rc, -rBore)
        cornerShape.absarc(-rBore + rc, -rBore + rc, rc, 1.5 * Math.PI, Math.PI, true)
      } else {
        cornerShape.moveTo(rBore, -rBore)
        cornerShape.lineTo(rBore, -rBore + rc)
        cornerShape.absarc(rBore - rc, -rBore + rc, rc, 0, -0.5 * Math.PI, true)
      }
      cornerShape.closePath()
      addCadPart(
        ctx,
        makeExtrudedShapeZUp(cornerShape, cavHeight, zFloorTop, 28).translate(xc, 0, 0),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness,
          ...(vis === 'closed_only' ? { visibilityMode: 'closed_only' as const } : {}),
        },
      )
    }
  }

  // Cutaway mode: open panoramic front (-Y) window with machined end-corner pillars & low floor sill
  const pillarW = wallThick * 1.35
  const sillH = Math.min(2.2, cavHeight * 0.065)
  for (const signX of [-1, 1] as const) {
    addCadPart(
      ctx,
      makeBoxZUp(
        pillarW,
        wallThick,
        cavHeight,
        signX * (halfOuterX - 0.5 * pillarW),
        -0.5 * cavW - 0.5 * wallThick,
        zFloorTop + 0.5 * cavHeight,
      ),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness,
        visibilityMode: 'cutaway_only',
      },
    )
  }
  addCadPart(
    ctx,
    makeBoxZUp(
      totalOuterX - 2 * pillarW,
      wallThick,
      sillH,
      0,
      -0.5 * cavW - 0.5 * wallThick,
      zFloorTop + 0.5 * sillH,
    ),
    {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      visibilityMode: 'cutaway_only',
    },
  )

  // Closed mode: solid front (-Y) housing wall
  addCadPart(
    ctx,
    makeBoxZUp(
      totalOuterX,
      wallThick,
      cavHeight,
      0,
      -0.5 * cavW - 0.5 * wallThick,
      zFloorTop + 0.5 * cavHeight,
    ),
    {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      visibilityMode: 'closed_only',
    },
  )

  // Coupling screw sizing (centered at x = 0, y = 0; supports M1.2..M4 overrides)
  const rCScrew = clamp(
    (unit.iris_screw_diameter_mm ?? unit.tuning_screw_diameter_mm ?? 3.0) * 0.5,
    0.55,
    wIris > 0.6 ? Math.min(2.1, Math.max(0.6, wIris * 0.38)) : 1.5,
  )
  const rCScrewClear = rCScrew * 1.12
  const cBossRadius = clamp(rCScrew * 2.05, rCScrew + 1.0, Math.max(rCScrew + 1.1, cavW * 0.24))
  const cBossHeight = clamp(lidThick * 0.85, 1.4, 3.2)

  // 3) Central Machined Metallic Septum Wall:
  //    - V5.1 Main/Cross Iris Windows: ALWAYS full-height 3-axis CNC slots (0 .. cav_h), no upper lintel!
  //    - V5.1 Capacitive Flying Probe: Top-Open U-Slot milled from z_probe - r_bush up to cav_h!
  const zFlyProbe = clamp(
    zFloorTop + rodLen * 0.88,
    zFloorTop + cavHeight * 0.55,
    zLidBot - Math.max(2.0, cavHeight * 0.1),
  )
  const rBush = clamp(cavW * 0.095, 1.45, 3.2)
  const zSlotBot = Math.max(zFloorTop + cavHeight * 0.25, zFlyProbe - rBush)
  const uSlotHeight = Math.max(1.2, zLidBot - zSlotBot)

  const septumMat: AddCadPartOptions = {
    color: palette.housingColor,
    metalness: Math.min(0.93, palette.metalness + 0.03),
    roughness: Math.max(0.16, palette.roughness - 0.02),
    edgeColor: '#1e293b',
    edgeOpacity: 0.56,
  }

  if (isOpenChannel) {
    // Wall-less open-channel interdigital: zero central septum wall!
  } else if (isCapCrossProbe) {
    // Solid lower septum below Top-Open U-Slot (zFloorTop .. zSlotBot)
    const lowerH = Math.max(0.5, zSlotBot - zFloorTop)
    addCadPart(
      ctx,
      makeBoxZUp(tSeptum, cavW, lowerH, 0, 0, zFloorTop + 0.5 * lowerH),
      septumMat,
    )
    // Symmetric -Y and +Y septum cheeks flanking Top-Open U-Slot (zSlotBot .. zLidBot)
    const cheekWidY = Math.max(0.35, 0.5 * cavW - rBush)
    for (const signY of [-1, 1] as const) {
      addCadPart(
        ctx,
        makeBoxZUp(
          tSeptum,
          cheekWidY,
          uSlotHeight,
          0,
          signY * (rBush + 0.5 * cheekWidY),
          zSlotBot + 0.5 * uSlotHeight,
        ),
        septumMat,
      )
    }
  } else if (wIris <= 0.01) {
    if (hasCouplingScrew) {
      // Split around central M3 coupling screw bore so screw shaft remains cleanly visible
      const sideSpanY = Math.max(0.25, 0.5 * cavW - rCScrewClear * 1.15)
      for (const signY of [-1, 1] as const) {
        addCadPart(
          ctx,
          makeBoxZUp(
            tSeptum,
            sideSpanY,
            cavHeight,
            0,
            signY * (rCScrewClear * 1.15 + 0.5 * sideSpanY),
            zFloorTop + 0.5 * cavHeight,
          ),
          septumMat,
        )
      }
    } else {
      addCadPart(
        ctx,
        makeBoxZUp(tSeptum, cavW, cavHeight, 0, 0, zFloorTop + 0.5 * cavHeight),
        septumMat,
      )
    }
  } else {
    // Full-height (0 .. cav_h) symmetric -Y and +Y 3-axis CNC inductive iris septum vanes
    const vaneWidY = Math.max(0.25, 0.5 * (cavW - wIris))
    for (const signY of [-1, 1] as const) {
      const yVaneCenter = signY * (0.5 * wIris + 0.5 * vaneWidY)
      addCadPart(
        ctx,
        makeBoxZUp(tSeptum, vaneWidY, cavHeight, 0, yVaneCenter, zFloorTop + 0.5 * cavHeight),
        septumMat,
      )
    }
  }

  // 4) Translucent Lid + Top Tuning Bosses (left post, right post if upright, and central iris coupling screw if active)
  const lidShape = new THREE.Shape()
  lidShape.moveTo(-halfOuterX, -halfOuterY)
  lidShape.lineTo(halfOuterX, -halfOuterY)
  lidShape.lineTo(halfOuterX, halfOuterY)
  lidShape.lineTo(-halfOuterX, halfOuterY)
  lidShape.closePath()

  const topBossSpecs: Array<{ xc: number; rClear: number; rBoss: number; hBoss: number }> = []
  if (leftPost.hasScrew) {
    topBossSpecs.push({
      xc: xLeft,
      rClear: leftPost.rScrewClear,
      rBoss: leftPost.bossRadius,
      hBoss: leftPost.bossHeight,
    })
  }
  if (!isReversedPost && rightPost.hasScrew) {
    topBossSpecs.push({
      xc: xRight,
      rClear: rightPost.rScrewClear,
      rBoss: rightPost.bossRadius,
      hBoss: rightPost.bossHeight,
    })
  }
  if (hasCouplingScrew) {
    topBossSpecs.push({
      xc: 0,
      rClear: rCScrewClear,
      rBoss: cBossRadius,
      hBoss: cBossHeight,
    })
  }

  for (const spec of topBossSpecs) {
    const hole = new THREE.Path()
    hole.absarc(spec.xc, 0, spec.rClear, 0, Math.PI * 2, true)
    lidShape.holes.push(hole)
  }

  addCadPart(ctx, makeExtrudedShapeZUp(lidShape, lidThick, zLidBot, 48), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
    opacity: 0.18,
    visibilityMode: 'cutaway_only',
    renderOrder: 2,
  })
  addCadPart(ctx, makeExtrudedShapeZUp(lidShape, lidThick, zLidBot, 48), {
    color: palette.housingColor,
    metalness: palette.metalness,
    roughness: palette.roughness,
    opacity: 0.34,
    visibilityMode: 'closed_only',
    renderOrder: 2,
  })

  for (const spec of topBossSpecs) {
    addCadPart(
      ctx,
      makeExtrudedFullAnnulusZUp(
        spec.rClear,
        spec.rBoss,
        spec.hBoss,
        spec.xc,
        0,
        zLidTop,
        40,
      ),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness,
        visibilityMode: 'always',
      },
    )
  }

  // 4b) Brass M3 Iris Coupling Tuning Screw at (x = 0, y = 0) descending into septum iris window
  const zCScrewTip = zLidBot - effCouplingScrewDepth
  if (hasCouplingScrew) {
    const cNutH = clamp(cBossHeight * 0.58, 1.0, 2.2)
    const cExtAboveNut = clamp(cavHeight * 0.13, 2.0, 5.2)
    const zCHeadBot =
      zLidTop +
      cBossHeight +
      cNutH +
      Math.max(0.5, cExtAboveNut - Math.min(effCouplingScrewDepth, cavHeight * 0.45) * 0.18)
    const cTipChamfer = Math.min(0.45, effCouplingScrewDepth * 0.16, rCScrew * 0.35)
    const zShaftBot = zCScrewTip + cTipChamfer
    const cShaftLen = Math.max(1.0, zCHeadBot - zShaftBot)

    // Main M3 coupling screw shaft (material-matched, always visible in cutaway & closed modes)
    const cScrewPal = resolveScrewPalette(unit.screw_material)
    addCadPart(
      ctx,
      makeVerticalCylinder(rCScrew, rCScrew, cShaftLen, 0, 0, zShaftBot + cShaftLen * 0.5, 40),
      {
        color: cScrewPal.shaftColor,
        metalness: cScrewPal.metalness,
        roughness: cScrewPal.roughness,
        edgeColor: cScrewPal.edgeColor,
        visibilityMode: 'always',
      },
    )
    if (cTipChamfer > 0.04) {
      addCadPart(
        ctx,
        makeVerticalCylinder(
          rCScrew,
          rCScrew * 0.62,
          cTipChamfer,
          0,
          0,
          zCScrewTip + cTipChamfer * 0.5,
          36,
        ),
        {
          color: cScrewPal.headColor,
          metalness: cScrewPal.metalness,
          roughness: Math.max(0.14, cScrewPal.roughness - 0.02),
          visibilityMode: 'always',
        },
      )
    }

    // Machined M3 metric thread ridges along the submerged shaft inside the iris window
    const threadSpan = Math.max(0, effCouplingScrewDepth - cTipChamfer - 0.35)
    const threadPitch = 0.85
    const nThreads = clamp(Math.floor(threadSpan / threadPitch), 0, 14)
    for (let ti = 0; ti < nThreads; ti++) {
      const zThread = zShaftBot + 0.3 + ti * threadPitch
      if (zThread < zLidBot - 0.2) {
        addCadPart(
          ctx,
          makeVerticalCylinder(rCScrew * 1.1, rCScrew * 1.1, 0.28, 0, 0, zThread, 28),
          {
            color: cScrewPal.nutColor,
            metalness: Math.max(0.8, cScrewPal.metalness - 0.02),
            roughness: Math.min(0.35, cScrewPal.roughness + 0.05),
            edgeOpacity: 0.22,
            visibilityMode: 'always',
          },
        )
      }
    }

    // Hex locknut above lid boss (6-sided hexagon, always visible)
    addCadPart(
      ctx,
      makeVerticalCylinder(
        rCScrew * 1.72,
        rCScrew * 1.72,
        cNutH,
        0,
        0,
        zLidTop + cBossHeight + cNutH * 0.5,
        6,
      ),
      {
        color: cScrewPal.nutColor,
        metalness: Math.max(0.8, cScrewPal.metalness - 0.03),
        roughness: Math.min(0.35, cScrewPal.roughness + 0.05),
        edgeColor: cScrewPal.edgeColor,
        visibilityMode: 'always',
      },
    )

    // Slotted screw head protruding above hex locknut (base disk + split slotted crown halves)
    const cHeadR = rCScrew * 1.48
    const cHeadH = clamp(lidThick * 0.68, 1.3, 2.6)
    const slotDepth = cHeadH * 0.46
    const baseHeadH = cHeadH - slotDepth
    addCadPart(
      ctx,
      makeVerticalCylinder(cHeadR, cHeadR, baseHeadH, 0, 0, zCHeadBot + baseHeadH * 0.5, 32),
      {
        color: cScrewPal.headColor,
        metalness: cScrewPal.metalness,
        roughness: Math.max(0.14, cScrewPal.roughness - 0.02),
        visibilityMode: 'always',
      },
    )
    const halfSlotGap = Math.max(0.18, cHeadR * 0.16)
    const thetaSlot = Math.asin(clamp(halfSlotGap / cHeadR, 0.08, 0.42))
    for (const [a0, a1] of [
      [thetaSlot, Math.PI - thetaSlot],
      [Math.PI + thetaSlot, 2 * Math.PI - thetaSlot],
    ] as const) {
      const lobe = new THREE.Shape()
      lobe.moveTo(cHeadR * Math.cos(a0), cHeadR * Math.sin(a0))
      lobe.absarc(0, 0, cHeadR, a0, a1, false)
      lobe.closePath()
      addCadPart(ctx, makeExtrudedShapeZUp(lobe, slotDepth, zCHeadBot + baseHeadH, 20), {
        color: cScrewPal.headColor,
        metalness: cScrewPal.metalness,
        roughness: Math.max(0.14, cScrewPal.roughness - 0.03),
        edgeColor: cScrewPal.edgeColor,
        visibilityMode: 'always',
      })
    }

    // Local capacitive/inductive coupling perturbation glow around the M3 screw tip inside the iris aperture
    const tipGlow = new THREE.SphereGeometry(1, 28, 20)
    tipGlow.scale(rCScrew * 2.1, rCScrew * 2.1, Math.max(rCScrew * 1.4, effCouplingScrewDepth * 0.28))
    addFieldPart(ctx, tipGlow, {
      color: '#fbbf24',
      opacity: 0.34,
      phaseOffset: Math.PI * 0.25,
      pulseScale: [0.05, 0.05, 0.04],
      position: [0, 0, zCScrewTip + Math.min(1.2, effCouplingScrewDepth * 0.22)],
    })
  }

  // Outer weak-coupling test SMA connectors on far -X and +X walls
  const dualBeadOnly =
    unit.feedthroughPreset === 'conn_185_ptfe_030' || unit.feedthroughPreset === 'bead_020_mmwave'
  const smaFlangeHalf = clamp(cavW * 0.15, dualBeadOnly ? 0.5 : 1.9, 4.2)
  const zTestOffset = Math.min(cavHeight * 0.42, rodLen * 0.48)
  const barrelLen = dualBeadOnly ? 0 : clamp(wallThick * 1.25, 3.0, 5.8)
  const flangeThick = dualBeadOnly ? 0 : clamp(wallThick * 0.4, 0.9, 1.8)
  const rTeflon = dualBeadOnly
    ? Math.max(0.25, 0.5 * (unit.feedthroughDielDiameterMm ?? 0.99))
    : clamp(smaFlangeHalf * 0.42, 0.85, 1.9)
  const rPin = dualBeadOnly
    ? Math.max(0.08, 0.5 * (unit.feedthroughPinDiameterMm ?? 0.3))
    : clamp(rTeflon * 0.32, 0.28, 0.65)
  for (const dir of [-1, 1] as const) {
    const zTestPort =
      dir === 1 && isReversedPost ? zLidBot - zTestOffset : zFloorTop + zTestOffset
    const xOutWall = dir * halfOuterX
    const xInWall = dir * (halfOuterX - wallThick)
    if (!dualBeadOnly) {
      addCadPart(
        ctx,
        makeBoxZUp(
          flangeThick,
          smaFlangeHalf * 2,
          smaFlangeHalf * 2,
          xOutWall + dir * flangeThick * 0.5,
          0,
          zTestPort,
        ),
        {
          color: '#d4a017',
          metalness: 0.88,
          roughness: 0.24,
        },
      )
      addCadPart(
        ctx,
        makeHorizontalXCylinder(
          smaFlangeHalf * 0.65,
          barrelLen,
          xOutWall + dir * (flangeThick + barrelLen * 0.5),
          0,
          zTestPort,
        ),
        {
          color: '#ca8a04',
          metalness: 0.88,
          roughness: 0.24,
        },
      )
    }
    const tefLen = dualBeadOnly ? wallThick : wallThick + flangeThick + barrelLen * 0.6
    addCadPart(
      ctx,
      makeHorizontalXCylinder(rTeflon, tefLen, xInWall + dir * tefLen * 0.5, 0, zTestPort, 20),
      {
        color: '#f8fafc',
        metalness: 0.04,
        roughness: 0.45,
      },
    )
    const intrusion = clamp((rBore - leftPost.rPostBase) * 0.26, dualBeadOnly ? 0.15 : 0.5, 2.8)
    const pinLen = intrusion + tefLen + barrelLen * 0.35
    addCadPart(
      ctx,
      makeHorizontalXCylinder(
        rPin,
        pinLen,
        xInWall + dir * ((tefLen + barrelLen * 0.35 - intrusion) * 0.5),
        0,
        zTestPort,
        18,
      ),
      {
        color: '#fbbf24',
        metalness: 0.95,
        roughness: 0.15,
      },
    )
  }

  // 5) Optional Negative Cross-Coupling: Top-Open U-Slot Drop-In Square PTFE Block + Copper Flying Probe
  if (isOpenChannel) {
    // Wall-less open-channel interdigital: zero central septum wall!
  } else if (isCapCrossProbe) {
    const rCapCrown = leftPost.radiusAtZ(Math.min(zFlyProbe, leftPost.zPostTop))
    const innerClear = Math.max(1.2, rBore - rCapCrown)
    const flyGap = clamp(unit.probe_gap_mm ?? innerClear * 0.26, 0.35, innerClear * 0.68)
    const tFlyDisk = clamp(innerClear * 0.1, 0.45, 1.15)
    const rFlyDisk = clamp(Math.min(rCapCrown * 0.82, cavHeight * 0.1), 1.0, 4.8)
    const rFlyRod = clamp(rFlyDisk * 0.28, 0.45, 0.98)

    const xLeftCrownEdge = xLeft + rCapCrown
    const xRightCrownEdge = xRight - rCapCrown
    const xDiskLeft = xLeftCrownEdge + flyGap + tFlyDisk * 0.5
    const xDiskRight = xRightCrownEdge - flyGap - tFlyDisk * 0.5

    // Square/rectangular drop-in PTFE insulator block seated in Top-Open U-Slot (z_probe - r_bush .. cav_h)
    const ptfeLenX = tSeptum + 1.3
    const ptfeWidY = Math.max(1.0, 2.0 * rBush - 0.04)
    const ptfeHeightZ = Math.max(1.0, uSlotHeight - 0.02)
    addCadPart(
      ctx,
      makeBoxZUp(ptfeLenX, ptfeWidY, ptfeHeightZ, 0, 0, zSlotBot + 0.5 * ptfeHeightZ),
      {
        color: '#f8fafc',
        metalness: 0.03,
        roughness: 0.36,
        opacity: 0.9,
        edgeColor: '#64748b',
        edgeOpacity: 0.58,
      },
    )

    // Copper cross-coupling flying probe rod spanning between both cavities through the PTFE block
    const flyRodLen = Math.max(1.0, xDiskRight - xDiskLeft)
    addCadPart(
      ctx,
      makeHorizontalXCylinder(rFlyRod, flyRodLen, 0, 0, zFlyProbe, 28),
      {
        color: '#d97706',
        metalness: 0.94,
        roughness: 0.15,
        edgeColor: '#7c2d12',
      },
    )

    // Symmetric copper capacitive coupling disks hovering beside the tops of both resonators
    for (const xDisk of [xDiskLeft, xDiskRight]) {
      addCadPart(
        ctx,
        makeHorizontalXCylinder(rFlyDisk, tFlyDisk, xDisk, 0, zFlyProbe, 36),
        {
          color: '#ea580c',
          metalness: 0.95,
          roughness: 0.14,
          edgeColor: '#7c2d12',
        },
      )
    }

    // Warm rose/amber electric E-field cross-coupling bridge across the flying probe
    for (const [xEdge, xDiskFace] of [
      [xLeftCrownEdge, xDiskLeft - tFlyDisk * 0.5],
      [xDiskRight + tFlyDisk * 0.5, xRightCrownEdge],
    ] as const) {
      const span = Math.max(0.2, Math.abs(xDiskFace - xEdge))
      const xMid = 0.5 * (xEdge + xDiskFace)
      addFieldPart(ctx, makeHorizontalXCylinder(rFlyDisk * 1.08, span, 0, 0, 0, 32), {
        color: '#fb7185',
        opacity: 0.52,
        phaseOffset: 0,
        pulseScale: [0.03, 0.05, 0.05],
        position: [xMid, 0, zFlyProbe],
      })
      addFieldPart(ctx, makeHorizontalXCylinder(rFlyDisk * 1.42, span * 1.25, 0, 0, 0, 28), {
        color: '#f59e0b',
        opacity: 0.25,
        phaseOffset: 0,
        pulseScale: [0.04, 0.06, 0.06],
        position: [xMid, 0, zFlyProbe],
      })
    }

    // Continuous amber E-field energy sheath coupling along the copper flying rod
    addFieldPart(ctx, makeHorizontalXCylinder(rFlyRod * 2.6, flyRodLen * 0.96, 0, 0, 0, 28), {
      color: '#fbbf24',
      opacity: 0.28,
      phaseOffset: 0,
      pulseScale: [0.01, 0.06, 0.06],
      position: [0, 0, zFlyProbe],
    })
  }

  // 6) Coupled Magnetic H-Field Figure-8 Flux Loops Threading Through the Full-Height Inductive Iris Window
  if (!isCapCrossProbe && wIris > 0.15) {
    const xc = Math.abs(xRight)
    const rPost = leftPost.rPostBase
    const ry = clamp(rPost + 0.48 * (rBore - rPost), rPost * 1.32, rBore * 0.86)
    const xFar = Math.min(xc + ry, halfOuterX - wallThick - 0.6)
    const xShoulder = 0.5 * tSeptum + 0.24 * cavW
    const yPinch = Math.min(0.28 * wIris, ry * 0.46)
    const irisStrength = clamp(wIris / (cavW * 0.52), 0.55, 1.25)
    const rFluxTube = clamp(cavW * 0.022, 0.22, 0.72)
    const effFluxCeiling = hasCouplingScrew
      ? Math.max(zFloorTop + cavHeight * 0.35, zCScrewTip - rFluxTube * 1.8)
      : zFloorTop + cavHeight * 0.88
    const effFluxSpan = Math.max(1.5, effFluxCeiling - zFloorTop)

    const fig8Levels = isReversedPost
      ? [
          { zFrac: 0.28, opacity: 0.44, color: '#22d3ee', crossSign: 1 },
          { zFrac: 0.52, opacity: 0.38, color: '#a78bfa', crossSign: -1 },
          { zFrac: 0.74, opacity: 0.28, color: '#38bdf8', crossSign: 1 },
        ]
      : [
          { zFrac: 0.2, opacity: 0.46, color: '#22d3ee', crossSign: 1 },
          { zFrac: 0.42, opacity: 0.36, color: '#06b6d4', crossSign: -1 },
          { zFrac: 0.64, opacity: 0.24, color: '#38bdf8', crossSign: 1 },
        ]

    for (const spec of fig8Levels) {
      const s = spec.crossSign
      const dzCross = rFluxTube * 0.65 * s
      const pts = [
        new THREE.Vector3(xFar, 0, 0),
        new THREE.Vector3(xc, s * ry, 0),
        new THREE.Vector3(xShoulder, s * yPinch * 1.25, dzCross * 0.5),
        new THREE.Vector3(0, 0, dzCross),
        new THREE.Vector3(-xShoulder, -s * yPinch * 1.25, dzCross * 0.5),
        new THREE.Vector3(-xc, -s * ry, 0),
        new THREE.Vector3(-xFar, 0, 0),
        new THREE.Vector3(-xc, s * ry, 0),
        new THREE.Vector3(-xShoulder, s * yPinch * 1.25, -dzCross * 0.5),
        new THREE.Vector3(0, 0, -dzCross),
        new THREE.Vector3(xShoulder, -s * yPinch * 1.25, -dzCross * 0.5),
        new THREE.Vector3(xc, -s * ry, 0),
      ]
      const fig8Curve = new THREE.CatmullRomCurve3(pts, true, 'centripetal', 0.5)
      const fig8Geom = new THREE.TubeGeometry(fig8Curve, 112, rFluxTube, 14, true)
      addFieldPart(ctx, fig8Geom, {
        color: spec.color,
        opacity: clamp(spec.opacity * irisStrength, 0.14, 0.56),
        phaseOffset: Math.PI * 0.5,
        pulseScale: [0.02, 0.035, 0.02],
        position: [0, 0, zFloorTop + effFluxSpan * spec.zFrac],
      })
    }

    // Glowing magnetic aperture lens right inside the inductive iris window
    const irisLens = makeBoxZUp(
      Math.max(0.4, tSeptum * 0.88),
      wIris * 0.88,
      effFluxSpan * 0.74,
      0,
      0,
      0,
    )
    addFieldPart(ctx, irisLens, {
      color: isReversedPost ? '#818cf8' : '#06b6d4',
      opacity: clamp(0.18 * irisStrength, 0.08, 0.28),
      phaseOffset: Math.PI * 0.5,
      pulseScale: [0.04, 0.03, 0.02],
      position: [0, 0, zFloorTop + effFluxSpan * 0.46],
    })
  }
}
