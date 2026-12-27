import * as THREE from 'three'
import {
  buildCoaxialPortFeed,
  buildCoaxialPostAndScrew,
} from './coaxialPostAndFeed'
import {
  addCadPart,
  addFieldPart,
  buildPanelWithCircularHole,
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
  CoaxialPostAssemblyMetrics,
  CrossCouplingStyle,
  PortMountFace,
  ResonatorPostStyle,
  ResonatorUnit3DSpec,
  SceneBuilderCtx,
} from './unitTypes'

interface CoaxialUnitPortHole {
  face: 'legacy_both_x' | 'side_wall' | 'end_wall' | 'bottom_floor'
  zPort: number
  xFloor: number
  radius: number
}

function resolveCoaxialUnitPortHole(
  unit: ResonatorUnit3DSpec,
  postMetrics: CoaxialPostAssemblyMetrics,
  rBore: number,
  zFloorTop: number,
  cavHeight: number,
  rodLen: number,
  smaFlangeHalf: number,
): CoaxialUnitPortHole {
  if (!unit.tap_style) {
    return {
      face: 'legacy_both_x',
      zPort: zFloorTop + Math.min(cavHeight * 0.45, rodLen * 0.52),
      xFloor: 0,
      radius: clamp(smaFlangeHalf * 0.44, 0.9, 2.1),
    }
  }

  const portFace: PortMountFace = unit.port_face ?? 'side_wall'
  const isBottomFloor = portFace === 'bottom_floor'
  const ftPinR =
    unit.feedthroughPinDiameterMm !== undefined && Number.isFinite(unit.feedthroughPinDiameterMm)
      ? Math.max(0.075, 0.5 * unit.feedthroughPinDiameterMm)
      : 0.19
  const ftDielR =
    unit.feedthroughDielDiameterMm !== undefined && Number.isFinite(unit.feedthroughDielDiameterMm)
      ? Math.max(ftPinR + 0.12, 0.5 * unit.feedthroughDielDiameterMm)
      : 1.025
  const ftSleeveR =
    unit.feedthroughSleeveDiameterMm !== undefined &&
    Number.isFinite(unit.feedthroughSleeveDiameterMm)
      ? Math.max(ftDielR, 0.5 * unit.feedthroughSleeveDiameterMm)
      : 1.25
  const ftHoleR = Math.max(ftDielR, ftSleeveR)
  const isMmWavePort = rBore * 2 < 5.0 || cavHeight < 5.0
  const portMargin = isMmWavePort
    ? Math.max(0.15, ftHoleR + 0.12)
    : Math.max(0.5, ftHoleR + 0.35)
  const minSafePortH = Math.min(cavHeight * 0.5, portMargin)
  const maxSafePortH = Math.max(minSafePortH, cavHeight - portMargin)

  if (unit.tap_style === 'direct_tap') {
    const minTapZ = isMmWavePort ? 0.1 : 0.5
    const tapTopClr = isMmWavePort ? 0.1 : 0.3
    const hTap = clamp(
      unit.tap_height_mm ?? rodLen * 0.28,
      minTapZ,
      Math.max(minTapZ, rodLen - tapTopClr),
    )
    if (!isBottomFloor) {
      const hPort = clamp(unit.port_height_mm ?? hTap, minSafePortH, maxSafePortH)
      return {
        face: portFace,
        zPort: zFloorTop + hPort,
        xFloor: 0,
        radius: ftHoleR,
      }
    }
    const zTap = zFloorTop + hTap
    const rTarget = postMetrics.radiusAtZ(zTap)
    const postStyle: ResonatorPostStyle = unit.post_style ?? 'straight_rod'
    const hasOverhang = postStyle === 'top_hat_disk' || postStyle === 'stepped_sir'
    const rPostOuterMax = hasOverhang ? Math.max(rTarget, postMetrics.rCapTop) : rTarget
    const isIntegral = (unit.tapConnectionStyle ?? 'integral_arm') === 'integral_arm'
    const xFloor = isIntegral
      ? clamp(
          rTarget + (rBore - rTarget) * 0.58,
          Math.max(rTarget + 0.9, rPostOuterMax + 0.55),
          Math.max(rTarget + 1.0, rBore - ftHoleR - 0.38),
        )
      : clamp(
          rTarget + (rBore - rTarget) * 0.58,
          rTarget + 1.0,
          Math.max(rTarget + 1.1, rBore - ftHoleR - 0.38),
        )
    return {
      face: 'bottom_floor',
      zPort: zTap,
      xFloor,
      radius: ftHoleR,
    }
  }

  if (unit.tap_style === 'capacitive_probe') {
    const hasCustomPortH = !isBottomFloor && unit.port_height_mm !== undefined
    const tapH = clamp(
      unit.tap_height_mm ?? rodLen * 0.78,
      hasCustomPortH ? 0.5 : Math.max(1.2, rodLen * 0.16),
      hasCustomPortH
        ? Math.max(0.5, Math.min(cavHeight - 0.6, rodLen * 1.02))
        : Math.min(cavHeight - smaFlangeHalf * 0.9, rodLen * 1.02),
    )
    const zProbe = zFloorTop + tapH
    if (!isBottomFloor) {
      const hPort = hasCustomPortH
        ? clamp(unit.port_height_mm!, minSafePortH, maxSafePortH)
        : clamp(tapH, minSafePortH, maxSafePortH)
      return {
        face: portFace,
        zPort: zFloorTop + hPort,
        xFloor: 0,
        radius: ftHoleR,
      }
    }
    const rTarget = postMetrics.radiusAtZ(Math.min(zProbe, postMetrics.zPostTop))
    const radialClear = Math.max(1.0, rBore - rTarget)
    const probeGap = clamp(unit.probe_gap_mm ?? radialClear * 0.28, 0.06, radialClear * 0.82)
    const tDisk = clamp(radialClear * 0.1, 0.45, 1.25)
    const xDiskCenter = rTarget + probeGap + tDisk * 0.5
    const xFloor = clamp(
      Math.max(xDiskCenter + tDisk * 1.15, rTarget + radialClear * 0.68),
      xDiskCenter + tDisk * 0.6,
      Math.max(xDiskCenter + tDisk * 0.7, rBore - smaFlangeHalf * 0.8),
    )
    return {
      face: 'bottom_floor',
      zPort: zProbe,
      xFloor,
      radius: ftHoleR,
    }
  }

  // 'inductive_loop'
  if (!isBottomFloor) {
    const hPort = clamp(
      unit.port_height_mm ?? clamp(cavHeight * 0.32, minSafePortH, maxSafePortH),
      minSafePortH,
      maxSafePortH,
    )
    return {
      face: portFace,
      zPort: zFloorTop + hPort,
      xFloor: 0,
      radius: ftHoleR,
    }
  }
  const isMmwLoop = rBore * 2 < 5.0 || cavHeight < 5.0
  const rClear = postMetrics.rPostBase + (isMmwLoop ? 0.15 : 0.55)
  const availRad = Math.max(isMmwLoop ? 0.35 : 1.2, rBore - rClear)
  const xFloor = clamp(
    rBore - availRad * 0.16,
    rClear + 1.4,
    Math.max(rClear + 1.5, rBore - Math.max(ftHoleR + 0.4, smaFlangeHalf * 0.75)),
  )
  return {
    face: 'bottom_floor',
    zPort: zFloorTop,
    xFloor,
    radius: ftHoleR,
  }
}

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

  const beadOnly =
    unit.feedthroughPreset === 'conn_185_ptfe_030' || unit.feedthroughPreset === 'bead_020_mmwave'
  const minCavDim = Math.min(dOut, cavHeight)
  const smaFlangeHalf = beadOnly
    ? clamp(dOut * 0.14, Math.min(0.45, minCavDim * 0.16), 2.2)
    : clamp(dOut * 0.16, dOut < 8 ? Math.max(0.45, minCavDim * 0.22) : 2.0, 4.5)
  const hasPlusXPort = !unit.tap_style || (unit.port_face ?? 'side_wall') === 'side_wall'

  // 1) Central Resonator Post + Live Tuning Screw + Local E/H Standing-Wave Overlays
  //    Suppress the 4 base cyan H-field tori when port feed (tap_style) is active so they never bury the Z-tap bracket!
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
    includeBaseHField: !unit.tap_style,
  })

  const { rScrewClear, bossRadius, bossHeight } = postMetrics
  const portHole = resolveCoaxialUnitPortHole(
    unit,
    postMetrics,
    rBore,
    zFloorTop,
    cavHeight,
    rodLen,
    smaFlangeHalf,
  )
  const isEndWallCutaway = portHole.face === 'end_wall'
  const isBottomFloorCutaway = portHole.face === 'bottom_floor'
  const portCollarMargin = clamp(rBore * 0.06, 0.06, 0.35)

  // 2) Cavity Baseplate, Housing Wall & Top Lid ('square' vs 'circular' with dynamic port-aware cutaway)
  if (isCircular) {
    // Turned circular baseplate with slight machined rim (cutaway window on bottom_floor reveals glass bead & center pin!)
    const outerFloorR = halfOut * 1.03
    if (isBottomFloorCutaway) {
      const fullCircFloor = new THREE.Shape()
      fullCircFloor.absarc(0, 0, outerFloorR, 0, Math.PI * 2, false)
      const floorPortHole = new THREE.Path()
      floorPortHole.absarc(portHole.xFloor, 0, portHole.radius, 0, Math.PI * 2, true)
      fullCircFloor.holes.push(floorPortHole)
      addCadPart(ctx, makeExtrudedShapeZUp(fullCircFloor, floorThick, 0, 64), {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness + 0.04,
        visibilityMode: 'closed_only',
      })

      // Cutaway floor: slice open front-right floor window [xWin0 .. outerFloorR, y <= 0] right across the floor bore (xFloor, 0)
      const xWin0 = clamp(
        Math.min(postMetrics.rPostBase + 0.2, portHole.xFloor - portHole.radius - portCollarMargin * 1.5),
        0,
        Math.max(0.05, portHole.xFloor - portHole.radius - 0.05),
      )
      const thetaFloorWin = -Math.acos(clamp(xWin0 / outerFloorR, 0.02, 0.96))
      const rHole = portHole.radius
      const xHoleLo = Math.max(xWin0 + 0.02, portHole.xFloor - rHole)
      const xHoleHi = Math.min(outerFloorR - 0.02, portHole.xFloor + rHole)
      const cutCircFloor = new THREE.Shape()
      cutCircFloor.moveTo(xWin0, outerFloorR * Math.sin(thetaFloorWin))
      cutCircFloor.lineTo(xWin0, 0)
      if (xHoleHi > xHoleLo + 0.02) {
        cutCircFloor.lineTo(xHoleLo, 0)
        cutCircFloor.absarc(portHole.xFloor, 0, rHole, Math.PI, 0, true)
      }
      cutCircFloor.lineTo(outerFloorR, 0)
      cutCircFloor.absarc(0, 0, outerFloorR, 0, 2 * Math.PI + thetaFloorWin, false)
      cutCircFloor.closePath()
      addCadPart(ctx, makeExtrudedShapeZUp(cutCircFloor, floorThick, 0, 64), {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness + 0.04,
        visibilityMode: 'cutaway_only',
      })
    } else {
      addCadPart(
        ctx,
        makeVerticalCylinder(outerFloorR, outerFloorR, floorThick, 0, 0, floorThick * 0.5, 64),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness + 0.04,
        },
      )
    }

    // Dynamic cylindrical cutaway:
    // - end_wall (port on +Y): open +X half [-90° .. thetaEndWallStart] right up to +Y port collar so Z-tap on +Y is 100% exposed!
    // - side_wall / legacy_both_x (port on +X): open Q4 [-90° .. thetaSideStub] with compact collar (no 2.0 mm mmWave wall block!)
    const stubHalfCirc = Math.min(halfOut * 0.48, portHole.radius + portCollarMargin)
    const thetaCutStart = isEndWallCutaway
      ? Math.max(0.08 * Math.PI, 0.5 * Math.PI - Math.asin(clamp(stubHalfCirc / halfOut, 0.05, 0.48)))
      : hasPlusXPort
        ? -Math.asin(clamp(stubHalfCirc / halfOut, 0.04, 0.48))
        : 0
    const thetaCutEnd = 1.5 * Math.PI
    const lidArcStart = isEndWallCutaway ? 0.5 * Math.PI : 0
    const lidArcEnd = 1.5 * Math.PI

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

    // Cutaway circular lid + optional tuning boss (180° -X half on end_wall; 270° on side_wall/floor)
    if (postMetrics.hasScrew) {
      addCadPart(
        ctx,
        makeExtrudedAnnularArcZUp(
          rScrewClear,
          halfOut * 1.02,
          lidArcStart,
          lidArcEnd,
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
          lidArcStart,
          lidArcEnd,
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

      // Closed semi-transparent circular lid + full boss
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
      addCadPart(
        ctx,
        makeExtrudedFullAnnulusZUp(rScrewClear, bossRadius, bossHeight, 0, 0, zLidTop, 44),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness,
          opacity: 0.34,
          visibilityMode: 'closed_only',
          renderOrder: 2,
        },
      )
    } else {
      const solidCutLid = new THREE.Shape()
      solidCutLid.moveTo(0, 0)
      solidCutLid.absarc(0, 0, halfOut * 1.02, lidArcStart, lidArcEnd, false)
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
    // Machined square cavity housing with dynamic port-aware cutaway and real circular port bores
    // eliminating SMA glass-bead / PTFE z-fighting on side_wall (+X), end_wall (+Y), and bottom_floor (-Z).
    const spanOutX = xMaxOut - xMinOut
    const spanOutY = yMaxOut - yMinOut
    const midOutX = 0.5 * (xMinOut + xMaxOut)
    const midOutY = 0.5 * (yMinOut + yMaxOut)
    if (isBottomFloorCutaway) {
      // Closed mode: full 360° perforated floor
      addCadPart(
        ctx,
        buildPanelWithCircularHole({
          axis: 'z',
          xMin: xMinOut,
          xMax: xMaxOut,
          yMin: yMinOut,
          yMax: yMaxOut,
          zMin: 0,
          zMax: floorThick,
          holeU: portHole.xFloor,
          holeV: 0,
          holeRadius: portHole.radius,
        }),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness + 0.04,
          visibilityMode: 'closed_only',
        },
      )
      // Cutaway mode: front-right floor window [xWin0 .. xMaxOut, yMinOut .. 0] sliced across y = 0
      // revealing the bottom glass bead, Kovar sleeve, and vertical center pin inside the floor slab!
      const xWin0 = clamp(
        Math.min(postMetrics.rPostBase + 0.2, portHole.xFloor - portHole.radius - portCollarMargin * 1.5),
        0,
        Math.max(0.05, portHole.xFloor - portHole.radius - 0.05),
      )
      const rHole = portHole.radius
      const xHoleLo = Math.max(xWin0 + 0.02, portHole.xFloor - rHole)
      const xHoleHi = Math.min(xMaxOut - 0.02, portHole.xFloor + rHole)
      const cutFloorShape = new THREE.Shape()
      cutFloorShape.moveTo(xMinOut, yMinOut)
      cutFloorShape.lineTo(xWin0, yMinOut)
      cutFloorShape.lineTo(xWin0, 0)
      if (xHoleHi > xHoleLo + 0.02) {
        cutFloorShape.lineTo(xHoleLo, 0)
        cutFloorShape.absarc(portHole.xFloor, 0, rHole, Math.PI, 0, true)
      }
      cutFloorShape.lineTo(xMaxOut, 0)
      cutFloorShape.lineTo(xMaxOut, yMaxOut)
      cutFloorShape.lineTo(xMinOut, yMaxOut)
      cutFloorShape.closePath()
      addCadPart(ctx, makeExtrudedShapeZUp(cutFloorShape, floorThick, 0, 56), {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness + 0.04,
        visibilityMode: 'cutaway_only',
      })
    } else {
      addCadPart(ctx, makeBoxZUp(spanOutX, spanOutY, floorThick, midOutX, midOutY, floorThick * 0.5), {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness + 0.04,
      })
    }

    const rCorner = clamp(unit.cavity_corner_radius_mm ?? 0, 0, Math.max(0, rBore * 0.44))
    const hasCornerFillet = rCorner > 0.02
    const yCutMaxNeg = Math.max(0.15, rBore - (hasCornerFillet ? rCorner + 0.05 : 0.1))
    // Compact collar stub around +X bore (never blocks 75-95% of mmWave side_wall!)
    const yCutRight = hasPlusXPort
      ? -Math.min(yCutMaxNeg, portHole.radius + portCollarMargin)
      : 0
    // For end_wall (+Y port at x = 0): slice +Y back wall right beside the +Y port collar so SMA/bead stays supported
    // while +X, +Y quadrant & side view of bead -> center pin -> Z-tap -> post are 100% unobstructed!
    const xCutBackEndWall = Math.min(xMaxOut, portHole.radius + portCollarMargin)

    const cutWallOpts: AddCadPartOptions = {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      visibilityMode: 'cutaway_only',
    }
    const closedWallOpts: AddCadPartOptions = {
      color: palette.housingColor,
      metalness: palette.metalness,
      roughness: palette.roughness,
      opacity: 0.34,
      visibilityMode: 'closed_only',
      renderOrder: 2,
    }

    const makeBackYWall = (xMaxBack: number) =>
      portHole.face === 'end_wall'
        ? buildPanelWithCircularHole({
            axis: 'y',
            xMin: xMinOut,
            xMax: xMaxBack,
            yMin: rBore,
            yMax: yMaxOut,
            zMin: zFloorTop,
            zMax: zLidBot,
            holeU: 0,
            holeV: portHole.zPort,
            holeRadius: portHole.radius,
          })
        : makeBoxZUp(
            xMaxBack - xMinOut,
            yMaxOut - rBore,
            cavHeight,
            0.5 * (xMinOut + xMaxBack),
            0.5 * (rBore + yMaxOut),
            zFloorTop + 0.5 * cavHeight,
          )

    const makeLeftXWall = () =>
      portHole.face === 'legacy_both_x'
        ? buildPanelWithCircularHole({
            axis: 'x',
            xMin: xMinOut,
            xMax: -rBore,
            yMin: -rBore,
            yMax: rBore,
            zMin: zFloorTop,
            zMax: zLidBot,
            holeU: 0,
            holeV: portHole.zPort,
            holeRadius: portHole.radius,
          })
        : makeBoxZUp(
            -rBore - xMinOut,
            2 * rBore,
            cavHeight,
            0.5 * (xMinOut - rBore),
            0,
            zFloorTop + 0.5 * cavHeight,
          )

    const makeRightXWall = (y0: number) =>
      portHole.face === 'side_wall' || portHole.face === 'legacy_both_x'
        ? buildPanelWithCircularHole({
            axis: 'x',
            xMin: rBore,
            xMax: xMaxOut,
            yMin: y0,
            yMax: rBore,
            zMin: zFloorTop,
            zMax: zLidBot,
            holeU: 0,
            holeV: portHole.zPort,
            holeRadius: portHole.radius,
          })
        : makeBoxZUp(
            xMaxOut - rBore,
            rBore - y0,
            cavHeight,
            0.5 * (rBore + xMaxOut),
            0.5 * (y0 + rBore),
            zFloorTop + 0.5 * cavHeight,
          )

    // Cutaway opaque walls:
    // - end_wall: +Y back sliced at xCutBackEndWall, -X left full, -Y left-half front, +X right completely open!
    // - side_wall / bottom_floor: +Y back full, -X left full, -Y left-half front, +X back-to-yCutRight
    addCadPart(ctx, makeBackYWall(isEndWallCutaway ? xCutBackEndWall : xMaxOut), cutWallOpts)
    addCadPart(ctx, makeLeftXWall(), cutWallOpts)
    addCadPart(
      ctx,
      makeBoxZUp(
        -xMinOut,
        -rBore - yMinOut,
        cavHeight,
        0.5 * xMinOut,
        0.5 * (yMinOut - rBore),
        zFloorTop + 0.5 * cavHeight,
      ),
      cutWallOpts,
    )
    if (!isEndWallCutaway) {
      addCadPart(ctx, makeRightXWall(yCutRight), cutWallOpts)
    }

    // Closed semi-transparent 4-wall housing with identical circular port bore
    addCadPart(ctx, makeBackYWall(xMaxOut), closedWallOpts)
    addCadPart(ctx, makeLeftXWall(), closedWallOpts)
    addCadPart(
      ctx,
      makeBoxZUp(
        spanOutX,
        -rBore - yMinOut,
        cavHeight,
        midOutX,
        0.5 * (yMinOut - rBore),
        zFloorTop + 0.5 * cavHeight,
      ),
      closedWallOpts,
    )
    addCadPart(ctx, makeRightXWall(-rBore), closedWallOpts)

    if (hasCornerFillet) {
      const filletSpecs: Array<{ sx: -1 | 1; sy: -1 | 1; includeCutaway: boolean }> = [
        { sx: -1, sy: 1, includeCutaway: true },
        { sx: 1, sy: 1, includeCutaway: !isEndWallCutaway },
        { sx: -1, sy: -1, includeCutaway: true },
        { sx: 1, sy: -1, includeCutaway: false },
      ]
      for (const { sx, sy, includeCutaway } of filletSpecs) {
        const buildCornerGeom = () => {
          const cornerShape = new THREE.Shape()
          if (sx === -1 && sy === 1) {
            cornerShape.moveTo(-rBore, rBore)
            cornerShape.lineTo(-rBore, rBore - rCorner)
            cornerShape.absarc(-rBore + rCorner, rBore - rCorner, rCorner, Math.PI, 0.5 * Math.PI, true)
          } else if (sx === 1 && sy === 1) {
            cornerShape.moveTo(rBore, rBore)
            cornerShape.lineTo(rBore - rCorner, rBore)
            cornerShape.absarc(rBore - rCorner, rBore - rCorner, rCorner, 0.5 * Math.PI, 0, true)
          } else if (sx === -1 && sy === -1) {
            cornerShape.moveTo(-rBore, -rBore)
            cornerShape.lineTo(-rBore + rCorner, -rBore)
            cornerShape.absarc(-rBore + rCorner, -rBore + rCorner, rCorner, 1.5 * Math.PI, Math.PI, true)
          } else {
            cornerShape.moveTo(rBore, -rBore)
            cornerShape.lineTo(rBore, -rBore + rCorner)
            cornerShape.absarc(rBore - rCorner, -rBore + rCorner, rCorner, 0, -0.5 * Math.PI, true)
          }
          cornerShape.closePath()
          return makeExtrudedShapeZUp(cornerShape, cavHeight, zFloorTop, 24)
        }
        if (includeCutaway) {
          addCadPart(ctx, buildCornerGeom(), cutWallOpts)
        }
        addCadPart(ctx, buildCornerGeom(), closedWallOpts)
      }
    }

    const cutLidShape = new THREE.Shape()
    if (isEndWallCutaway) {
      // Cut open entire +X half (Q1 + Q4) of top lid so +Y Z-tap & post top are 100% unobstructed
      if (postMetrics.hasScrew) {
        cutLidShape.moveTo(0, rScrewClear)
        cutLidShape.lineTo(0, yMaxOut)
        cutLidShape.lineTo(xMinOut, yMaxOut)
        cutLidShape.lineTo(xMinOut, yMinOut)
        cutLidShape.lineTo(0, yMinOut)
        cutLidShape.lineTo(0, -rScrewClear)
        cutLidShape.absarc(0, 0, rScrewClear, 1.5 * Math.PI, 0.5 * Math.PI, true)
      } else {
        cutLidShape.moveTo(0, yMaxOut)
        cutLidShape.lineTo(xMinOut, yMaxOut)
        cutLidShape.lineTo(xMinOut, yMinOut)
        cutLidShape.lineTo(0, yMinOut)
      }
    } else if (postMetrics.hasScrew) {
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
          isEndWallCutaway ? 0.5 * Math.PI : 0,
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
      addCadPart(
        ctx,
        makeExtrudedFullAnnulusZUp(rScrewClear, bossRadius, bossHeight, 0, 0, zLidTop, 40),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness,
          opacity: 0.34,
          visibilityMode: 'closed_only',
          renderOrder: 2,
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
  const botClr = cavHeight < 5 ? Math.min(0.25, cavHeight * 0.18) : 1.5
  const defCrossD = cavHeight < 5 ? Math.min(0.45, cavHeight * 0.24) : 2.5
  const minActive = cavHeight < 5 ? Math.min(0.05, cavHeight * 0.03) : 0.05
  if (irisCouplingScrewDepthMm !== undefined && Number.isFinite(irisCouplingScrewDepthMm)) {
    if (irisCouplingScrewDepthMm > minActive) {
      return Math.max(0, Math.min(Math.max(0, cavHeight - botClr), irisCouplingScrewDepthMm))
    }
    if (crossCoupling === 'coupling_screw_window') {
      return Math.max(0, Math.min(Math.max(0, cavHeight - botClr), Math.max(defCrossD, cavHeight * 0.12)))
    }
    return 0
  }
  if (crossCoupling === 'coupling_screw_window') {
    return Math.max(0, Math.min(Math.max(0, cavHeight - botClr), Math.max(defCrossD, cavHeight * 0.12)))
  }
  return 0
}

export function buildCoaxialDualIrisUnit(ctx: SceneBuilderCtx, unit: ResonatorUnit3DSpec): void {
  const palette = resolveConductorPalette(unit.material, false, unit.resonator_material)
  const crossCoupling: CrossCouplingStyle = unit.cross_coupling_style ?? 'inductive_iris'
  const isCapCrossProbe = crossCoupling === 'capacitive_probe'
  const isReversedPost = crossCoupling === 'reversed_post' || crossCoupling === 'interdigital_inline'
  const isCircular = (unit.cross_section ?? 'square') === 'circular'

  const cavW = clamp(unit.cavity_width_mm ?? unit.outer_diameter_mm ?? 24.0, 0.5, 240)
  const minPostD = Math.min(0.2, cavW * 0.12)
  const dIn = clamp(unit.inner_diameter_mm ?? cavW / 3.59, minPostD, cavW * 0.85)
  const rBore = cavW * 0.5

  const minRodLen = Math.min(0.25, cavW * 0.15)
  const rodLen = clamp(unit.rod_length_mm ?? 25.0, minRodLen, 320)
  const nomGap = clamp(unit.tuning_gap_mm ?? Math.max(Math.min(0.25, rodLen * 0.12), rodLen * 0.12), 0.04, 80)
  const minTopClr = Math.min(0.12, rodLen * 0.15)
  const cavHeight = clamp(
    unit.cavity_height_mm ?? rodLen + nomGap + Math.min(2.5, rodLen * 0.15),
    rodLen + minTopClr,
    380,
  )
  const isMmW = cavW < 5 || cavHeight < 5
  const minCavDim = Math.min(cavW, cavHeight)

  const isOpenChannel =
    unit.channel_mode === 'open_channel' && crossCoupling === 'interdigital_inline'
  const effCouplingScrewDepth = isOpenChannel
    ? 0
    : resolveDualIrisCouplingScrewDepth(
        crossCoupling,
        cavHeight,
        unit.iris_coupling_screw_depth_mm,
      )
  const hasCouplingScrew = effCouplingScrewDepth > (isMmW ? Math.min(0.05, cavHeight * 0.03) : 0.05)

  const tSeptum = isOpenChannel
    ? 0
    : clamp(
        unit.iris_thickness_mm ?? (isMmW ? cavW * 0.14 : 3.0),
        isMmW ? Math.min(0.25, cavW * 0.06) : 0.25,
        24.0,
      )
  const rawIrisW =
    unit.iris_width_mm !== undefined
      ? unit.iris_width_mm
      : isCapCrossProbe
        ? cavW * 0.3
        : cavW * 0.48
  const irisZeroThresh = isMmW ? Math.min(0.15, cavW * 0.04) : 0.15
  const wIris = isOpenChannel
    ? cavW
    : rawIrisW <= irisZeroThresh
      ? 0
      : clamp(rawIrisW, cavW * 0.06, cavW * 0.94)

  const minWallT = isMmW ? Math.min(0.4, cavW * 0.12) : 0.4
  const baseWallThick =
    unit.wallThicknessMm !== undefined && Number.isFinite(unit.wallThicknessMm)
      ? clamp(unit.wallThicknessMm, minWallT, 30.0)
      : clamp(cavW * 0.12, isMmW ? Math.min(0.8, cavW * 0.14) : 2.4, 5.0)
  const wallThick =
    unit.sideWallThicknessMm !== undefined && Number.isFinite(unit.sideWallThicknessMm)
      ? clamp(unit.sideWallThicknessMm, minWallT, 30.0)
      : baseWallThick
  const floorThick = baseWallThick
  const lidThick =
    unit.coverThicknessMm !== undefined && Number.isFinite(unit.coverThicknessMm)
      ? clamp(unit.coverThicknessMm, minWallT, 30.0)
      : clamp(baseWallThick * 0.78, isMmW ? Math.min(0.6, cavW * 0.11) : 1.8, 6.0)

  const rightRodLen =
    unit.right_rod_length_mm !== undefined && Number.isFinite(unit.right_rod_length_mm)
      ? clamp(unit.right_rod_length_mm, minRodLen, Math.max(minRodLen, cavHeight - minTopClr))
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
    ? clamp(
        unit.post_spacing_mm ?? cavW * 1.05,
        Math.max(dIn + Math.min(0.2, cavW * 0.08), cavW * 0.4),
        cavW * 2.5,
      )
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

  // 2) Solid CNC Dual-Cavity Baseplate + Back (+Y) & Perforated End (-X/+X) Housing Walls
  const dualBeadOnly =
    unit.feedthroughPreset === 'conn_185_ptfe_030' || unit.feedthroughPreset === 'bead_020_mmwave'
  const smaFlangeHalf = clamp(
    cavW * 0.15,
    dualBeadOnly
      ? Math.min(0.5, minCavDim * 0.16)
      : isMmW
        ? Math.min(1.9, minCavDim * 0.22)
        : 1.9,
    4.2,
  )
  const zTestOffset = Math.min(cavHeight * 0.42, rodLen * 0.48)
  const maxSafeHoleR = Math.max(0.04, 0.34 * minCavDim)
  const rTeflon = Math.min(
    maxSafeHoleR,
    dualBeadOnly
      ? Math.max(
          isMmW ? Math.min(0.25, minCavDim * 0.08) : 0.25,
          0.5 * (unit.feedthroughDielDiameterMm ?? (isMmW ? minCavDim * 0.28 : 0.99)),
        )
      : clamp(smaFlangeHalf * 0.42, isMmW ? Math.min(0.85, minCavDim * 0.14) : 0.85, 1.9),
  )

  if (isReversedPost && rightPost.hasScrew) {
    addCadPart(
      ctx,
      buildPanelWithCircularHole({
        axis: 'z',
        xMin: -halfOuterX,
        xMax: halfOuterX,
        yMin: -halfOuterY,
        yMax: halfOuterY,
        zMin: 0,
        zMax: floorThick,
        holeU: xRight,
        holeV: 0,
        holeRadius: rightPost.rScrewClear,
        curveSegments: 48,
      }),
      {
        color: palette.housingColor,
        metalness: palette.metalness,
        roughness: palette.roughness + 0.04,
      },
    )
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

  // Left (-X) & Right (+X) outer end walls with circular test-port bores (eliminating PTFE/glass-bead z-fighting)
  for (const signX of [-1, 1] as const) {
    const zTestPort =
      signX === 1 && isReversedPost ? zLidBot - zTestOffset : zFloorTop + zTestOffset
    const x0 = signX < 0 ? -halfOuterX : halfOuterX - wallThick
    const x1 = signX < 0 ? -halfOuterX + wallThick : halfOuterX
    addCadPart(
      ctx,
      buildPanelWithCircularHole({
        axis: 'x',
        xMin: x0,
        xMax: x1,
        yMin: -halfOuterY,
        yMax: halfOuterY,
        zMin: zFloorTop,
        zMax: zLidBot,
        holeU: 0,
        holeV: zTestPort,
        holeRadius: rTeflon,
      }),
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

  // Coupling screw sizing (centered at x = 0, y = 0; supports mmWave & M1.2..M4 overrides)
  const defCScrewDia =
    unit.iris_screw_diameter_mm ?? unit.tuning_screw_diameter_mm ?? (isMmW ? cavW * 0.18 : 3.0)
  const minCScrewR = isMmW ? Math.min(0.55, cavW * 0.06) : 0.55
  const maxCScrewR =
    wIris > (isMmW ? cavW * 0.12 : 0.6)
      ? Math.min(2.1, Math.max(minCScrewR, wIris * 0.38))
      : Math.min(1.5, cavW * 0.22)
  const rCScrew = clamp(defCScrewDia * 0.5, minCScrewR, Math.max(minCScrewR, maxCScrewR))
  const rCScrewClear = rCScrew * 1.12
  const cBossPad = isMmW ? Math.min(1.0, cavW * 0.08) : 1.0
  const cBossRadius = clamp(
    rCScrew * 2.05,
    rCScrew + cBossPad,
    Math.max(rCScrew + cBossPad * 1.1, cavW * 0.24),
  )
  const cBossHeight = clamp(lidThick * 0.85, isMmW ? Math.min(1.4, lidThick * 0.6) : 1.4, 3.2)

  // 3) Central Machined Metallic Septum Wall:
  //    - V5.1 Main/Cross Iris Windows: ALWAYS full-height 3-axis CNC slots (0 .. cav_h), no upper lintel!
  //    - V5.1 Capacitive Flying Probe: Top-Open U-Slot milled from z_probe - r_bush up to cav_h!
  const rBush = clamp(
    cavW * 0.095,
    isMmW ? Math.min(1.45, minCavDim * 0.095) : 1.45,
    Math.max(0.05, Math.min(3.2, 0.30 * minCavDim)),
  )
  const topProbeMargin = Math.max(
    rBush + (isMmW ? cavHeight * 0.06 : 0.5),
    isMmW ? cavHeight * 0.14 : 2.0,
  )
  const zProbeLo =
    zFloorTop + Math.min(cavHeight * 0.55, Math.max(rBush + cavHeight * 0.08, cavHeight - topProbeMargin))
  const zProbeHi = Math.max(zProbeLo, zLidBot - topProbeMargin)
  const zFlyProbe = clamp(zFloorTop + rodLen * 0.88, zProbeLo, zProbeHi)
  const zSlotBot = Math.max(zFloorTop + cavHeight * 0.22, zFlyProbe - rBush)
  const uSlotHeight = Math.max(isMmW ? Math.min(1.2, cavHeight * 0.16) : 1.2, zLidBot - zSlotBot)

  const septumMat: AddCadPartOptions = {
    color: palette.housingColor,
    metalness: Math.min(0.93, palette.metalness + 0.03),
    roughness: Math.max(0.16, palette.roughness - 0.02),
    edgeColor: '#1e293b',
    edgeOpacity: 0.56,
  }
  const effIrisHeight =
    unit.iris_height_mm !== undefined && Number.isFinite(unit.iris_height_mm)
      ? clamp(unit.iris_height_mm, Math.min(0.5, cavHeight * 0.2), cavHeight)
      : cavHeight
  const lintelH = Math.max(0, cavHeight - effIrisHeight)

  if (isOpenChannel) {
    // Wall-less open-channel interdigital: zero central septum wall!
  } else if (isCapCrossProbe) {
    // Solid lower septum below Top-Open U-Slot (zFloorTop .. zSlotBot)
    const lowerH = Math.max(isMmW ? Math.min(0.5, cavHeight * 0.12) : 0.5, zSlotBot - zFloorTop)
    addCadPart(
      ctx,
      makeBoxZUp(tSeptum, cavW, lowerH, 0, 0, zFloorTop + 0.5 * lowerH),
      septumMat,
    )
    // Symmetric -Y and +Y septum cheeks flanking Top-Open U-Slot (zSlotBot .. zLidBot)
    const cheekWidY = Math.max(isMmW ? Math.min(0.35, cavW * 0.06) : 0.35, 0.5 * cavW - rBush)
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
      const sideSpanY = Math.max(isMmW ? Math.min(0.25, cavW * 0.05) : 0.25, 0.5 * cavW - rCScrewClear * 1.15)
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
    // Symmetric -Y and +Y 3-axis CNC inductive iris septum vanes + optional partial-height upper lintel
    const vaneWidY = Math.max(isMmW ? Math.min(0.25, cavW * 0.03) : 0.25, 0.5 * (cavW - wIris))
    for (const signY of [-1, 1] as const) {
      const yVaneCenter = signY * (0.5 * wIris + 0.5 * vaneWidY)
      addCadPart(
        ctx,
        makeBoxZUp(tSeptum, vaneWidY, cavHeight, 0, yVaneCenter, zFloorTop + 0.5 * cavHeight),
        septumMat,
      )
    }
    if (lintelH > 0.02) {
      const zLintelBot = zFloorTop + effIrisHeight
      if (hasCouplingScrew && wIris > 2.2 * rCScrewClear + 0.2) {
        addCadPart(
          ctx,
          buildPanelWithCircularHole({
            axis: 'z',
            xMin: -0.5 * tSeptum,
            xMax: 0.5 * tSeptum,
            yMin: -0.5 * wIris,
            yMax: 0.5 * wIris,
            zMin: zLintelBot,
            zMax: zLidBot,
            holeU: 0,
            holeV: 0,
            holeRadius: Math.min(rCScrewClear, 0.44 * Math.min(tSeptum, wIris)),
          }),
          septumMat,
        )
      } else {
        addCadPart(
          ctx,
          makeBoxZUp(tSeptum, wIris, lintelH, 0, 0, zLintelBot + 0.5 * lintelH),
          septumMat,
        )
      }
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

  // 4) Top Lid + Tuning Bosses: truly removed in cutaway mode (zero reflective glare over iris & posts),
  //    rendered cleanly in Closed / Ghost shell modes!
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
        visibilityMode: 'closed_only',
      },
    )
  }

  // 4b) Brass M3 Iris Coupling Tuning Screw at (x = 0, y = 0) descending into septum iris window
  const zCScrewTip = zLidBot - effCouplingScrewDepth
  if (hasCouplingScrew) {
    const cNutH = clamp(cBossHeight * 0.58, isMmW ? Math.min(1.0, cBossHeight * 0.45) : 1.0, 2.2)
    const cExtAboveNut = clamp(cavHeight * 0.13, isMmW ? Math.min(2.0, cavHeight * 0.13) : 2.0, 5.2)
    const zCHeadBot =
      zLidTop +
      cBossHeight +
      cNutH +
      Math.max(
        isMmW ? Math.min(0.5, cavHeight * 0.06) : 0.5,
        cExtAboveNut - Math.min(effCouplingScrewDepth, cavHeight * 0.45) * 0.18,
      )
    const cTipChamfer = Math.min(0.45, effCouplingScrewDepth * 0.16, rCScrew * 0.35)
    const zShaftBot = zCScrewTip + cTipChamfer
    const cShaftLen = Math.max(isMmW ? Math.min(1.0, cavHeight * 0.18) : 1.0, zCHeadBot - zShaftBot)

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
            edgeOpacity: 0,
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
    const cHeadH = clamp(lidThick * 0.68, isMmW ? Math.min(1.3, lidThick * 0.55) : 1.3, 2.6)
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
    const halfSlotGap = Math.max(isMmW ? Math.min(0.18, cHeadR * 0.14) : 0.18, cHeadR * 0.16)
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
  const barrelLen = dualBeadOnly
    ? 0
    : clamp(wallThick * 1.25, isMmW ? Math.min(3.0, cavW * 0.35) : 3.0, 5.8)
  const flangeThick = dualBeadOnly
    ? 0
    : clamp(wallThick * 0.4, isMmW ? Math.min(0.9, wallThick * 0.35) : 0.9, 1.8)
  const rPin = dualBeadOnly
    ? Math.min(
        rTeflon * 0.65,
        Math.max(
          isMmW ? 0.02 : 0.08,
          0.5 * (unit.feedthroughPinDiameterMm ?? (isMmW ? rTeflon * 0.6 : 0.3)),
        ),
      )
    : clamp(
        rTeflon * 0.32,
        isMmW ? Math.min(0.28, rTeflon * 0.28) : 0.28,
        Math.max(0.03, Math.min(0.65, rTeflon * 0.65)),
      )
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
    const radialCorridor = Math.max(0.05, rBore - leftPost.rPostBase)
    const intrusion = clamp(
      radialCorridor * 0.26,
      isMmW ? Math.min(0.15, radialCorridor * 0.18) : dualBeadOnly ? 0.15 : 0.5,
      Math.max(0.04, Math.min(2.8, radialCorridor * 0.72)),
    )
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
    const rawClear = Math.max(0.04, rBore - rCapCrown)
    const innerClear = Math.max(isMmW ? Math.min(1.2, rawClear * 0.85) : 1.2, rawClear)
    const flyGapFloor = isMmW ? Math.min(0.35, innerClear * 0.18) : 0.35
    const flyGap = clamp(
      unit.probe_gap_mm ?? innerClear * 0.26,
      flyGapFloor,
      Math.max(flyGapFloor, innerClear * 0.68),
    )
    const rawFlyDiskT = clamp(
      innerClear * 0.1,
      isMmW ? Math.min(0.45, innerClear * 0.08) : 0.45,
      1.15,
    )
    const rFlyDiskFloor = isMmW
      ? Math.min(1.0, Math.max(0.025, Math.min(rCapCrown * 0.55, rBush * 0.75)))
      : 1.0
    const rFlyDisk = clamp(
      Math.min(rCapCrown * 0.82, cavHeight * 0.1),
      rFlyDiskFloor,
      Math.max(rFlyDiskFloor, 4.8),
    )
    const rFlyRodFloor = isMmW
      ? Math.min(0.45, Math.max(0.012, Math.min(rFlyDisk * 0.28, rBush * 0.38)))
      : 0.45
    const rFlyRod = clamp(rFlyDisk * 0.28, rFlyRodFloor, Math.max(rFlyRodFloor, 0.98))

    const xLeftCrownEdge = xLeft + rCapCrown
    const xRightCrownEdge = xRight - rCapCrown
    const minPostClr = isMmW ? Math.min(0.12, innerClear * 0.15) : 0.3
    const maxSafeCrossPen = Math.max(
      isMmW ? Math.min(0.18, innerClear * 0.22) : 0.18,
      Math.min(
        -0.5 * tSeptum - xLeftCrownEdge - minPostClr,
        xRightCrownEdge - 0.5 * tSeptum - minPostClr,
      ),
    )
    const hasExplicitCrossPen =
      unit.cross_pen_mm !== undefined && Number.isFinite(unit.cross_pen_mm)
    const crossPenFloor = isMmW ? Math.min(0.15, maxSafeCrossPen * 0.5) : 0.15
    const effCrossPen = hasExplicitCrossPen
      ? clamp(unit.cross_pen_mm!, crossPenFloor, Math.max(crossPenFloor, maxSafeCrossPen))
      : null
    const tFlyDisk =
      effCrossPen !== null
        ? Math.min(
            rawFlyDiskT,
            Math.max(isMmW ? Math.min(0.16, effCrossPen * 0.4) : 0.16, effCrossPen * 0.65),
          )
        : rawFlyDiskT
    let xDiskLeft =
      effCrossPen !== null
        ? -0.5 * tSeptum - effCrossPen + tFlyDisk * 0.5
        : xLeftCrownEdge + flyGap + tFlyDisk * 0.5
    let xDiskRight =
      effCrossPen !== null
        ? 0.5 * tSeptum + effCrossPen - tFlyDisk * 0.5
        : xRightCrownEdge - flyGap - tFlyDisk * 0.5
    if (xDiskRight <= xDiskLeft + tFlyDisk) {
      const safePen = Math.max(tFlyDisk * 0.75, maxSafeCrossPen * 0.6)
      xDiskLeft = -0.5 * tSeptum - safePen + tFlyDisk * 0.5
      xDiskRight = 0.5 * tSeptum + safePen - tFlyDisk * 0.5
    }

    // Square/rectangular drop-in PTFE insulator block seated in Top-Open U-Slot (z_probe - r_bush .. cav_h)
    const ptfeLenX = tSeptum + (isMmW ? Math.min(1.3, cavW * 0.16) : 1.3)
    const ptfeWidY = Math.max(
      isMmW ? Math.min(1.0, 2.0 * rBush * 0.9) : 1.0,
      2.0 * rBush - (isMmW ? Math.min(0.04, rBush * 0.1) : 0.04),
    )
    const ptfeHeightZ = Math.max(
      isMmW ? Math.min(1.0, uSlotHeight * 0.9) : 1.0,
      uSlotHeight - (isMmW ? Math.min(0.02, uSlotHeight * 0.05) : 0.02),
    )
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
    const flyRodLen = Math.max(
      isMmW ? Math.min(1.0, tSeptum * 1.05) : 1.0,
      xDiskRight - xDiskLeft,
    )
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
      const span = Math.max(
        isMmW ? Math.min(0.2, innerClear * 0.12) : 0.2,
        Math.abs(xDiskFace - xEdge),
      )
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
  if (!isCapCrossProbe && wIris > irisZeroThresh) {
    const xc = Math.abs(xRight)
    const rPost = leftPost.rPostBase
    const ry = clamp(rPost + 0.48 * (rBore - rPost), rPost * 1.32, rBore * 0.86)
    const xFar = Math.max(
      0.5 * tSeptum + cavW * 0.15,
      Math.min(xc + ry, halfOuterX - wallThick - (isMmW ? cavW * 0.05 : 0.6)),
    )
    const xShoulder = 0.5 * tSeptum + 0.24 * cavW
    const yPinch = Math.min(0.28 * wIris, ry * 0.46)
    const irisStrength = clamp(wIris / (cavW * 0.52), 0.55, 1.25)
    const rFluxTube = clamp(cavW * 0.022, isMmW ? Math.min(0.22, cavW * 0.02) : 0.22, 0.72)
    const irisWindowCeiling = zFloorTop + effIrisHeight * 0.88
    const effFluxCeiling = hasCouplingScrew
      ? Math.min(
          irisWindowCeiling,
          Math.max(zFloorTop + effIrisHeight * 0.35, zCScrewTip - rFluxTube * 1.8),
        )
      : irisWindowCeiling
    const effFluxSpan = Math.max(
      isMmW ? Math.min(1.5, cavHeight * 0.22) : 1.5,
      effFluxCeiling - zFloorTop,
    )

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
      Math.max(isMmW ? Math.min(0.4, tSeptum * 0.8) : 0.4, tSeptum * 0.88),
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
