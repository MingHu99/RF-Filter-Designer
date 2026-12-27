import * as THREE from 'three'
import {
  addCadPart,
  addFieldPart,
  clamp,
  makeBoxZUp,
  makeExtrudedProfileUZ,
  makeHorizontalXCylinder,
  makeVerticalCylinder,
  rotateZ90If,
} from './scenePrimitives'
import type {
  AddCadPartOptions,
  CoaxialPostAssemblyMetrics,
  ConductorPalette,
  PortMountFace,
  PortTapStyle,
  ResonatorPostStyle,
  ResonatorUnit3DSpec,
  SceneBuilderCtx,
} from './unitTypes'

import { addSmaBulkheadMount } from './coaxialBulkheadMount'
export function buildCoaxialPortFeed(
  ctx: SceneBuilderCtx,
  unit: ResonatorUnit3DSpec,
  _palette: ConductorPalette,
  postMetrics: CoaxialPostAssemblyMetrics,
  geomInfo: {
    isCircularWall: boolean
    rBore: number
    rOuterWall: number
    wallThick: number
    floorThick: number
    zFloorTop: number
    cavHeight: number
    rodLen: number
    smaFlangeHalf: number
  },
): void {
  const {
    isCircularWall,
    rBore,
    rOuterWall,
    wallThick,
    floorThick,
    zFloorTop,
    cavHeight,
    rodLen,
    smaFlangeHalf,
  } = geomInfo

  if (!unit.tap_style) {
    // Legacy clean weak-coupling symmetric -X/+X SMA side test probes
    const zProbe = zFloorTop + Math.min(cavHeight * 0.45, rodLen * 0.52)
    const rTeflon = clamp(smaFlangeHalf * 0.44, 0.9, 2.1)
    const rPin = clamp(rTeflon * 0.32, 0.28, 0.7)
    const rAtProbe = postMetrics.radiusAtZ(zProbe)
    const probeIntrusion = clamp((rBore - rAtProbe) * 0.34, 0.5, 4.0)
    const barrelLen = clamp(wallThick * 1.35, 3.2, 6.5)
    const flangeThick = clamp(wallThick * 0.42, 1.0, 2.0)

    for (const dir of [-1, 1] as const) {
      const xOuterWall = dir * rOuterWall
      if (isCircularWall) {
        const padEmbed = Math.min(wallThick * 0.55, 1.6)
        addCadPart(
          ctx,
          makeBoxZUp(
            padEmbed,
            smaFlangeHalf * 2.04,
            smaFlangeHalf * 2.04,
            xOuterWall - dir * padEmbed * 0.5,
            0,
            zProbe,
          ),
          {
            color: '#b45309',
            metalness: 0.88,
            roughness: 0.25,
          },
        )
      }
      addCadPart(
        ctx,
        makeBoxZUp(
          flangeThick,
          smaFlangeHalf * 2,
          smaFlangeHalf * 2,
          xOuterWall + dir * flangeThick * 0.5,
          0,
          zProbe,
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
          smaFlangeHalf * 0.66,
          barrelLen,
          xOuterWall + dir * (flangeThick + barrelLen * 0.5),
          0,
          zProbe,
        ),
        {
          color: '#ca8a04',
          metalness: 0.88,
          roughness: 0.24,
        },
      )
      const teflonLen = wallThick + flangeThick + barrelLen * 0.65
      addCadPart(
        ctx,
        makeHorizontalXCylinder(rTeflon, teflonLen, dir * (rBore + teflonLen * 0.5), 0, zProbe, 24),
        {
          color: '#f8fafc',
          metalness: 0.04,
          roughness: 0.45,
          edgeColor: '#94a3b8',
        },
      )
      const pinTotalLen = probeIntrusion + teflonLen + barrelLen * 0.35
      const xPinInner = dir * (rBore - probeIntrusion)
      const xPinOuter = dir * (rBore + teflonLen + barrelLen * 0.35)
      addCadPart(
        ctx,
        makeHorizontalXCylinder(
          rPin,
          pinTotalLen,
          0.5 * (xPinInner + xPinOuter),
          0,
          zProbe,
          20,
        ),
        {
          color: '#fbbf24',
          metalness: 0.95,
          roughness: 0.15,
        },
      )
    }
    return
  }

  const tapStyle: PortTapStyle = unit.tap_style
  const portFace: PortMountFace = unit.port_face ?? 'side_wall'
  const isEndWall = portFace === 'end_wall'
  const isBottomFloor = portFace === 'bottom_floor'

  const copperGoldTapMat: AddCadPartOptions = {
    color: '#f59e0b',
    metalness: 0.95,
    roughness: 0.14,
    edgeColor: '#92400e',
  }
  const brightGoldJointMat: AddCadPartOptions = {
    color: '#fbbf24',
    metalness: 0.96,
    roughness: 0.12,
    edgeColor: '#78350f',
  }

  const zWallBot = zFloorTop
  const zWallTop = zFloorTop + cavHeight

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
  const isMmWavePort = rBore * 2 < 5.0 || cavHeight < 5.0
  const beadOnly =
    unit.feedthroughPreset === 'conn_185_ptfe_030' || unit.feedthroughPreset === 'bead_020_mmwave'
  const addPortMount = (mountOpts: Omit<Parameters<typeof addSmaBulkheadMount>[1], 'beadOnly'>) =>
    addSmaBulkheadMount(ctx, { ...mountOpts, beadOnly })
  const ftPinIn =
    unit.feedthroughPinProtrusionMm !== undefined && Number.isFinite(unit.feedthroughPinProtrusionMm)
      ? clamp(
          unit.feedthroughPinProtrusionMm,
          isMmWavePort ? 0.15 : 0.5,
          Math.max(isMmWavePort ? 0.25 : 0.8, rBore - postMetrics.rPostBase - (isMmWavePort ? 0.12 : 0.25)),
        )
      : isMmWavePort
        ? 0.38
        : 1.8
  const ftDielKind = unit.feedthroughDielectric ?? 'corning_7070'
  const ftHoleR = Math.max(ftDielR, ftSleeveR)
  const portMargin = isMmWavePort ? Math.max(0.15, ftHoleR + 0.12) : Math.max(0.5, ftHoleR + 0.35)
  const minSafePortH = Math.min(cavHeight * 0.5, portMargin)
  const maxSafePortH = Math.max(minSafePortH, cavHeight - portMargin)

  const addRotatedElbowSphere = (xRad: number, zHeight: number, radius: number): void => {
    const sphere = new THREE.SphereGeometry(radius, 24, 18)
    sphere.translate(xRad, 0, zHeight)
    addCadPart(ctx, rotateZ90If(sphere, isEndWall), brightGoldJointMat)
  }

  if (tapStyle === 'direct_tap') {
    const tapConnStyle = unit.tapConnectionStyle ?? 'integral_arm'
    const minTapZ = isMmWavePort ? 0.1 : 0.5
    const tapTopClr = isMmWavePort ? 0.1 : 0.3
    const hTap = clamp(
      unit.tap_height_mm ?? rodLen * 0.28,
      minTapZ,
      Math.max(minTapZ, rodLen - tapTopClr),
    )

    if (tapConnStyle === 'integral_arm') {
      // V5.1 Z-Shaped Rigid Tap Bracket: grows horizontally OUT of the resonator post at zTap
      // (leaving clear air gap above cavity floor), steps vertically to zPort - ftPinR, and
      // terminates in a horizontal solder landing shelf directly beneath the straight glass-bead pin.
      const minArmDim = isMmWavePort ? 0.15 : 0.5
      const wArm = clamp(unit.tapArmWidthMm ?? 2.0, minArmDim, Math.max(minArmDim, rBore * 0.9))
      const tArm = clamp(unit.tapArmThicknessMm ?? 1.8, minArmDim, Math.max(minArmDim, rodLen * 0.45))
      const hTapEff = clamp(hTap, minTapZ, Math.max(minTapZ, rodLen - tapTopClr))
      const zTap = zFloorTop + hTapEff
      const rTarget = postMetrics.radiusAtZ(zTap)
      const postStyleFeed: ResonatorPostStyle = unit.post_style ?? 'straight_rod'
      const hasFeedOverhang =
        (postStyleFeed === 'top_hat_disk' ||
          postStyleFeed === 'stepped_sir' ||
          (postStyleFeed === 't_shaped_sir' && !isEndWall && !isBottomFloor)) &&
        postMetrics.rCapTop > rTarget + 1e-4
      const rPostOuterMax = hasFeedOverhang ? Math.max(rTarget, postMetrics.rCapTop) : rTarget

      // High-contrast warm champagne-bronze metallic finish so the Z-tap profile pops unmistakably
      // against both the cool slate/silver housing and the bright resonator post (even on 2 mm brackets)
      const integralArmMat: AddCadPartOptions = {
        color: '#e5b869',
        metalness: 0.88,
        roughness: 0.2,
        edgeColor: '#78350f',
        edgeOpacity: 0.72,
      }

      let rMidTap = rTarget + (rBore - rTarget) * 0.45

      if (!isBottomFloor) {
        const hPort = clamp(unit.port_height_mm ?? hTapEff, minSafePortH, maxSafePortH)
        const zPort = zFloorTop + hPort

        const mountInfo = addPortMount({
          mount: 'wall',
          isEndWall,
          isCircularWall,
          rBore,
          rOuterWall,
          wallThick,
          floorThick,
          smaFlangeHalf,
          coordRadialOrZ: zPort,
          zWallMin: zWallBot,
          zWallMax: zWallTop,
          includeCenterPinStub: false,
          rPinMm: ftPinR,
          rDielMm: ftDielR,
          rSleeveMm: ftSleeveR,
          dielectricKind: ftDielKind,
        })

        const isMmwFeed = rBore * 2 < 5.0 || cavHeight < 5.0
        const minGWall = isMmwFeed ? 0.15 : 0.45
        const maxSafeWallGap = Math.max(
          minGWall + 0.05,
          rBore - postMetrics.rPostBase - (isMmwFeed ? 0.18 : 0.55),
        )
        const gWall = clamp(
          unit.tapWallClearanceMm ?? (isMmwFeed ? 0.35 : 1.2),
          minGWall,
          maxSafeWallGap,
        )
        const uArmEnd = Math.max(postMetrics.rPostBase + (isMmwFeed ? 0.12 : 0.3), rBore - gWall)
        rMidTap = 0.5 * (rTarget + uArmEnd)

        let xPinInner = Math.max(postMetrics.rPostBase + (isMmwFeed ? 0.1 : 0.25), rBore - ftPinIn)
        const xPinOuter = rOuterWall + mountInfo.flangeThick + mountInfo.barrelLen
        const availSpan3D = Math.max(0.2, uArmEnd - rTarget)
        const zClr3D = isMmwFeed ? 0.1 : 0.25
        const zShelfTopEst = Math.max(zFloorTop + zClr3D + 0.15, zPort - ftPinR)
        let tArmZ = tArm
        if (!isMmwFeed) {
          const tCapFloor = 2 * Math.max(0, zTap - (zFloorTop + zClr3D))
          const tCapSpan = 0.48 * availSpan3D
          let tCap = Math.min(tCapFloor, tCapSpan)
          if (Math.abs(zShelfTopEst - zTap) > 0.18) {
            const tCapZ =
              zShelfTopEst >= zTap
                ? (zShelfTopEst - zTap - 0.4) / 1.5
                : 2 * (zTap - zShelfTopEst - 2 * ftPinR - 0.4)
            tCap = Math.min(tCap, tCapZ)
          }
          tArmZ = Math.min(tArm, Math.max(0.42, tCap))
        }
        const halfArmZ = 0.5 * tArmZ
        const zRootBot3D = Math.max(zFloorTop + zClr3D, Math.min(zFloorTop + cavHeight - tArmZ - zClr3D, zTap - halfArmZ))
        const zRootTop3D = zRootBot3D + tArmZ
        const zShelfTop = Math.max(zFloorTop + tArmZ + zClr3D, Math.min(zFloorTop + cavHeight - zClr3D, zPort - ftPinR))
        const zShelfBot3D = zShelfTop - tArmZ
        const zShelfCenter = zShelfTop - halfArmZ
        const isAlignedPortTap = Math.abs(zShelfTop - zRootTop3D) <= 0.08
        const uRootStart = Math.max(0.06, rTarget - (isMmwFeed ? 0.12 : 0.25))

        const riserT3D = Math.min(tArmZ, Math.max(isMmwFeed ? 0.18 : 0.38, 0.34 * availSpan3D))
        const bendClr3D = isMmwFeed ? 0.12 : 0.25
        const padMin3D = isMmwFeed
          ? 0.12
          : zShelfTopEst < zTap
            ? Math.min(0.35, Math.max(0.2, availSpan3D - riserT3D - 0.42))
            : 0.2
        const minHatT3D = rodLen < 2.5 ? 0.12 : 0.5
        const minStemH3D = rodLen < 2.5 ? 0.15 : 0.8
        const hHead3D =
          postStyleFeed === 'top_hat_disk'
            ? clamp(
                unit.top_hat_thickness_mm ?? Math.max(minHatT3D, rodLen * 0.14),
                minHatT3D,
                Math.max(minHatT3D, rodLen * 0.48),
              )
            : postStyleFeed === 'stepped_sir' || postStyleFeed === 't_shaped_sir'
              ? clamp(
                  unit.top_hat_thickness_mm && unit.top_hat_thickness_mm > 0
                    ? unit.top_hat_thickness_mm
                    : rodLen * 0.42,
                  minHatT3D,
                  Math.max(minHatT3D, rodLen - minStemH3D),
                )
              : 0
        const hStemOv3D = Math.max(minHatT3D, rodLen - hHead3D)
        const zRiserHiCand3D = Math.max(zRootTop3D, zShelfTop)
        const entersHead3D = hasFeedOverhang && zRiserHiCand3D > zFloorTop + hStemOv3D - 0.05
        const pocketZ3D = zFloorTop + hStemOv3D - zRootTop3D

        // Anchor Z-riser outside overhanging top-hat / SIR head radius whenever radial clearance permits,
        // preventing premature collapse into a solid crevice-free block!
        const rOuterAnchor = hasFeedOverhang ? rPostOuterMax : rTarget
        const minAnchorClr = isMmwFeed ? bendClr3D : 0.44
        const uBend0Centered = 0.5 * (rOuterAnchor + uArmEnd) - 0.5 * riserT3D
        const uBend0Min = rTarget + bendClr3D
        const uBend0Max = Math.max(uBend0Min, uArmEnd - riserT3D - padMin3D)
        const uBend0 = clamp(
          Math.max(uBend0Centered, rOuterAnchor + minAnchorClr),
          uBend0Min,
          uBend0Max,
        )
        const uBend1 = Math.min(uArmEnd - 0.06, uBend0 + riserT3D)
        const creviceStem3D = uBend0 - rTarget
        const creviceHead3D = uBend0 - rPostOuterMax
        const minCreviceClr = isMmwFeed ? 0.12 : 0.4

        let uShelfStart = uRootStart
        const useCreviceFree3D =
          !isAlignedPortTap &&
          zShelfTop <= zFloorTop + rodLen + 1e-4 &&
          ((postStyleFeed === 't_shaped_sir' && isMmwFeed) ||
            (hasFeedOverhang &&
              (uArmEnd - rPostOuterMax < (isMmwFeed ? 0.55 : 1.0) ||
                creviceHead3D < minCreviceClr ||
                (entersHead3D && pocketZ3D < minCreviceClr))) ||
            (!hasFeedOverhang &&
              (availSpan3D < (isMmwFeed ? 0.65 : 0.9) || creviceStem3D < minCreviceClr)))
        if (isAlignedPortTap || (!useCreviceFree3D && uBend1 >= uArmEnd - 0.07)) {
          // Coplanar straight horizontal bracket from resonator post to under straight glass-bead pin
          const shelfLen = Math.max(0.25, uArmEnd - uRootStart)
          addCadPart(
            ctx,
            rotateZ90If(
              makeBoxZUp(shelfLen, wArm, tArmZ, uRootStart + 0.5 * shelfLen, 0, zShelfCenter),
              isEndWall,
            ),
            integralArmMat,
          )
        } else if (useCreviceFree3D) {
          // Crevice-free monolithic solid tap shoulder spanning [uRootStart, uShEnd] (never enters hollow_post bore!)
          const zBotSh = Math.min(zRootBot3D, zShelfBot3D)
          const zTopSh = Math.max(zShelfTop, zRootTop3D)
          const hSh = Math.max(tArmZ, zTopSh - zBotSh)
          const wArmSh = postStyleFeed === 't_shaped_sir' ? Math.min(wArm, postMetrics.rPostBase * 2) : wArm
          const uShEnd = Math.max(rPostOuterMax + 0.15, uArmEnd)
          const shLen = Math.max(0.25, uShEnd - uRootStart)
          uShelfStart = rPostOuterMax
          addCadPart(
            ctx,
            rotateZ90If(
              makeBoxZUp(shLen, wArmSh, hSh, uRootStart + 0.5 * shLen, 0, zBotSh + 0.5 * hSh),
              isEndWall,
            ),
            integralArmMat,
          )
          // When tap_z > port_z, shoulder extends above zShelfTop -> butt-join pin cleanly at outer face uShEnd
          if (zTopSh > zShelfTop + 1e-6) {
            xPinInner = Math.max(xPinInner, Math.min(rBore - 0.02, uShEnd))
          }
        } else {
          // Single monolithic closed 8-vertex 2D (u, z) extruded Z-bracket polygon:
          // ZERO coplanar Z-fighting and ZERO spurious internal seam lines!
          const zPointsUZ: Array<[number, number]> =
            zShelfTop >= zRootTop3D
              ? [
                  [uRootStart, zRootBot3D],
                  [uBend1, zRootBot3D],
                  [uBend1, zShelfBot3D],
                  [uArmEnd, zShelfBot3D],
                  [uArmEnd, zShelfTop],
                  [uBend0, zShelfTop],
                  [uBend0, zRootTop3D],
                  [uRootStart, zRootTop3D],
                ]
              : [
                  [uRootStart, zRootBot3D],
                  [uBend0, zRootBot3D],
                  [uBend0, zShelfBot3D],
                  [uArmEnd, zShelfBot3D],
                  [uArmEnd, zShelfTop],
                  [uBend1, zShelfTop],
                  [uBend1, zRootTop3D],
                  [uRootStart, zRootTop3D],
                ]
          addCadPart(
            ctx,
            rotateZ90If(makeExtrudedProfileUZ(zPointsUZ, wArm, 0), isEndWall),
            integralArmMat,
          )
          uShelfStart = zRootTop3D > zShelfTop + 1e-6 ? uBend1 : uBend0
          // When portZ < tapZ, vertical riser rises across pin elevation: stop pin outside uBend1!
          if (zRootTop3D > zShelfTop + 1e-6) {
            xPinInner = Math.max(xPinInner, Math.min(uArmEnd - 0.04, uBend1 + 0.02))
          }
        }

        // Solder fillet cleanly bonding straight glass-bead pin to Z-bracket landing shelf ONLY when they actually overlap
        if (xPinInner < uArmEnd - 0.05) {
          const uLap0 = Math.max(uShelfStart, xPinInner)
          const uLap1 = uArmEnd
          const lapLen = uLap1 - uLap0
          if (lapLen > 0.05) {
            const filletH = Math.max(0.16, ftPinR * 0.8)
            addCadPart(
              ctx,
              rotateZ90If(
                makeBoxZUp(
                  lapLen,
                  Math.min(wArm * 0.86, Math.max(0.8, wArm * 0.74)),
                  filletH,
                  0.5 * (uLap0 + uLap1),
                  0,
                  zShelfTop + 0.5 * filletH,
                ),
                isEndWall,
              ),
              brightGoldJointMat,
            )
          }
        }

        // 3. Straight unbent glass-bead center pin protruding into cavity lap zone at z = zPort
        addCadPart(
          ctx,
          rotateZ90If(
            makeHorizontalXCylinder(
              ftPinR,
              xPinOuter - xPinInner,
              0.5 * (xPinInner + xPinOuter),
              0,
              zPort,
              24,
            ),
            isEndWall,
          ),
          copperGoldTapMat,
        )
      } else {
        const xFloor = clamp(
          rTarget + (rBore - rTarget) * 0.58,
          Math.max(rTarget + 0.9, rPostOuterMax + 0.55),
          Math.max(rTarget + 1.0, rBore - ftHoleR - 0.38),
        )
        rMidTap = 0.5 * (rTarget + xFloor)
        const mountInfo = addPortMount({
          mount: 'floor',
          isEndWall: false,
          isCircularWall,
          rBore,
          rOuterWall,
          wallThick,
          floorThick,
          smaFlangeHalf,
          coordRadialOrZ: xFloor,
          includeCenterPinStub: false,
          rPinMm: ftPinR,
          rDielMm: ftDielR,
          rSleeveMm: ftSleeveR,
          dielectricKind: ftDielKind,
        })

        // Suspended horizontal tap arm emerging from resonator outer wall at zTap (ZERO floor short-circuit!)
        const minFloorClr = isMmWavePort ? 0.08 : 0.22
        const maxSafeArmT = Math.max(
          minArmDim,
          2 * Math.max(0.08, hTapEff - minFloorClr),
        )
        const tArmFloor = Math.min(tArm, maxSafeArmT)
        const uArmEndFloor = Math.max(
          rTarget + (isMmWavePort ? 0.2 : 0.35),
          Math.min(rBore - 0.35, Math.max(xFloor - ftHoleR - 0.25, xFloor - ftPinR * 1.2)),
        )
        const armSpanFloor = Math.max(0.15, uArmEndFloor - rTarget)
        addCadPart(
          ctx,
          makeBoxZUp(
            armSpanFloor,
            wArm,
            tArmFloor,
            0.5 * (rTarget + uArmEndFloor),
            0,
            zTap,
          ),
          integralArmMat,
        )

        // Short top solder bridge strap from suspended tap arm top (zTap + 0.5*tArmFloor) to vertical pin at xFloor
        const zArmTopFloor = zTap + 0.5 * tArmFloor
        const strapT = clamp(tArmFloor * 0.26, 0.22, 0.5)
        const uBridge0 = Math.max(rTarget + 0.05, Math.min(uArmEndFloor, xFloor) - 0.55)
        const uBridge1 = Math.min(rBore - 0.25, xFloor + ftPinR * 1.6)
        addCadPart(
          ctx,
          makeBoxZUp(
            Math.max(0.35, uBridge1 - uBridge0),
            Math.min(wArm * 0.85, Math.max(0.8, ftPinR * 3.4)),
            strapT,
            0.5 * (uBridge0 + uBridge1),
            0,
            zArmTopFloor + 0.5 * strapT,
          ),
          brightGoldJointMat,
        )

        // Straight vertical glass-bead center pin rising cleanly through floor insulator to suspended tap arm
        const zPinBot = -mountInfo.flangeThick - mountInfo.barrelLen
        const zPinTop = Math.min(zWallTop - 0.1, zArmTopFloor + strapT + ftPinR)
        addCadPart(
          ctx,
          makeVerticalCylinder(
            ftPinR,
            ftPinR,
            zPinTop - zPinBot,
            xFloor,
            0,
            0.5 * (zPinBot + zPinTop),
            24,
          ),
          copperGoldTapMat,
        )
      }

      // Subtle non-occluding local current-coupling halo (scaled down so 2 mm & sub-mm Z-brackets stay 100% crisp)
      const tapFluxRing = new THREE.TorusGeometry(
        Math.max(wArm, tArm) * 0.58,
        Math.max(isMmWavePort ? 0.018 : 0.045, ftPinR * 0.34),
        14,
        36,
      )
      tapFluxRing.rotateY(Math.PI * 0.5)
      rotateZ90If(tapFluxRing, isEndWall)
      addFieldPart(ctx, tapFluxRing, {
        color: '#fbbf24',
        opacity: 0.16,
        phaseOffset: Math.PI * 0.25,
        pulseScale: [0.03, 0.03, 0.03],
        position: isEndWall ? [0, rMidTap, zTap] : [rMidTap, 0, zTap],
      })
    } else {
      // Legacy 'bent_pin' fallback (still renders 50-ohm glass bead + sleeve on wall/floor)
      const zTap = zFloorTop + hTap
      const rTarget = postMetrics.radiusAtZ(zTap)
      const postStyleBent: ResonatorPostStyle = unit.post_style ?? 'straight_rod'
      const hasBentOverhang =
        postStyleBent === 'top_hat_disk' ||
        postStyleBent === 'stepped_sir' ||
        (postStyleBent === 't_shaped_sir' && !isEndWall && !isBottomFloor)
      const rPostOuterMax = hasBentOverhang ? Math.max(rTarget, postMetrics.rCapTop) : rTarget
      const radialCorridor = Math.max(0.6, rBore - rPostOuterMax)
      const rTapRod = clamp(
        Math.min(postMetrics.rPostBase * 0.26, radialCorridor * 0.28, Math.max(0.32, ftPinR * 1.35)),
        0.18,
        1.35,
      )
      let rMidTap = rTarget + (rBore - rTarget) * 0.42

      if (!isBottomFloor) {
        const hPort = clamp(unit.port_height_mm ?? hTap, minSafePortH, maxSafePortH)
        const zPort = zFloorTop + hPort

        addPortMount({
          mount: 'wall',
          isEndWall,
          isCircularWall,
          rBore,
          rOuterWall,
          wallThick,
          floorThick,
          smaFlangeHalf,
          coordRadialOrZ: zPort,
          zWallMin: zWallBot,
          zWallMax: zWallTop,
          rPinMm: ftPinR,
          rDielMm: ftDielR,
          rSleeveMm: ftSleeveR,
          dielectricKind: ftDielKind,
        })

        const xInnerStart = rTarget * 0.88
        const xOuterEnd = rBore + 0.25

        if (Math.abs(zPort - zTap) <= 0.15) {
          const rodSpan = Math.max(0.4, xOuterEnd - xInnerStart)
          addCadPart(
            ctx,
            rotateZ90If(
              makeHorizontalXCylinder(
                rTapRod,
                rodSpan,
                0.5 * (xInnerStart + xOuterEnd),
                0,
                zTap,
                28,
              ),
              isEndWall,
            ),
            copperGoldTapMat,
          )
        } else {
          const rJog = 0.5 * (rBore + rPostOuterMax)
          rMidTap = 0.5 * (rTarget + rJog)
          const outerStubLen = Math.max(0.25, xOuterEnd - rJog)
          addCadPart(
            ctx,
            rotateZ90If(
              makeHorizontalXCylinder(
                rTapRod,
                outerStubLen,
                0.5 * (rJog + xOuterEnd),
                0,
                zPort,
                28,
              ),
              isEndWall,
            ),
            copperGoldTapMat,
          )

          const rElbow = rTapRod * 1.18
          addRotatedElbowSphere(rJog, zPort, rElbow)
          addCadPart(
            ctx,
            rotateZ90If(
              makeVerticalCylinder(
                rTapRod,
                rTapRod,
                Math.abs(zPort - zTap),
                rJog,
                0,
                0.5 * (zPort + zTap),
                28,
              ),
              isEndWall,
            ),
            copperGoldTapMat,
          )
          addRotatedElbowSphere(rJog, zTap, rElbow)

          const innerArmLen = Math.max(0.3, rJog - xInnerStart)
          addCadPart(
            ctx,
            rotateZ90If(
              makeHorizontalXCylinder(
                rTapRod,
                innerArmLen,
                0.5 * (xInnerStart + rJog),
                0,
                zTap,
                28,
              ),
              isEndWall,
            ),
            copperGoldTapMat,
          )
        }
      } else {
        const xFloor = clamp(
          rTarget + (rBore - rTarget) * 0.58,
          rTarget + 1.0,
          Math.max(rTarget + 1.1, rBore - ftHoleR - 0.38),
        )
        rMidTap = 0.5 * (rTarget + xFloor)
        addPortMount({
          mount: 'floor',
          isEndWall: false,
          isCircularWall,
          rBore,
          rOuterWall,
          wallThick,
          floorThick,
          smaFlangeHalf,
          coordRadialOrZ: xFloor,
          rPinMm: ftPinR,
          rDielMm: ftDielR,
          rSleeveMm: ftSleeveR,
          dielectricKind: ftDielKind,
        })

        addCadPart(
          ctx,
          makeVerticalCylinder(rTapRod, rTapRod, hTap, xFloor, 0, zFloorTop + hTap * 0.5, 28),
          copperGoldTapMat,
        )
        const elbowSphere = new THREE.SphereGeometry(rTapRod * 1.18, 24, 18)
        elbowSphere.translate(xFloor, 0, zTap)
        addCadPart(ctx, elbowSphere, brightGoldJointMat)

        const xInnerStart = rTarget * 0.88
        const armLen = Math.max(0.3, xFloor - xInnerStart)
        addCadPart(
          ctx,
          makeHorizontalXCylinder(rTapRod, armLen, 0.5 * (xInnerStart + xFloor), 0, zTap, 28),
          copperGoldTapMat,
        )
      }

      const collarLen = rTapRod * 1.35
      if (postMetrics.isSquarePost) {
        const padThick = collarLen * 0.72
        const padSpan = Math.min(rTarget * 1.55, rTapRod * 3.1)
        addCadPart(
          ctx,
          rotateZ90If(
            makeBoxZUp(padThick, padSpan, padSpan, rTarget + padThick * 0.36, 0, zTap),
            isEndWall,
          ),
          brightGoldJointMat,
        )
      } else {
        addCadPart(
          ctx,
          rotateZ90If(
            makeHorizontalXCylinder(
              rTapRod * 1.58,
              collarLen,
              rTarget + collarLen * 0.32,
              0,
              zTap,
              28,
            ),
            isEndWall,
          ),
          brightGoldJointMat,
        )
      }

      const tapFluxRing = new THREE.TorusGeometry(
        rTapRod * 1.85,
        Math.max(isMmWavePort ? 0.018 : 0.045, rTapRod * 0.22),
        14,
        36,
      )
      tapFluxRing.rotateY(Math.PI * 0.5)
      rotateZ90If(tapFluxRing, isEndWall)
      addFieldPart(ctx, tapFluxRing, {
        color: '#fbbf24',
        opacity: 0.18,
        phaseOffset: Math.PI * 0.25,
        pulseScale: [0.03, 0.03, 0.03],
        position: isEndWall ? [0, rMidTap, zTap] : [rMidTap, 0, zTap],
      })
    }
  } else if (tapStyle === 'capacitive_probe') {
    const hasCustomPortH = !isBottomFloor && unit.port_height_mm !== undefined
    const tapH = clamp(
      unit.tap_height_mm ?? rodLen * 0.78,
      hasCustomPortH ? 0.5 : Math.max(1.2, rodLen * 0.16),
      hasCustomPortH
        ? Math.max(0.5, Math.min(cavHeight - 0.6, rodLen * 1.02))
        : Math.min(cavHeight - smaFlangeHalf * 0.9, rodLen * 1.02),
    )
    const zProbe = zFloorTop + tapH
    const rTarget = postMetrics.radiusAtZ(Math.min(zProbe, postMetrics.zPostTop))
    const radialClear = Math.max(1.0, rBore - rTarget)
    const probeGap = clamp(unit.probe_gap_mm ?? radialClear * 0.28, 0.06, radialClear * 0.82)

    const tDisk = clamp(radialClear * 0.1, 0.45, 1.25)
    const rDisk = clamp(
      Math.min(postMetrics.rCapTop * 0.85, cavHeight * 0.12, radialClear * 0.52),
      1.1,
      5.8,
    )
    const xDiskInner = rTarget + probeGap
    const xDiskCenter = xDiskInner + tDisk * 0.5
    const xDiskOuter = xDiskCenter + tDisk * 0.5
    const rStem = clamp(rDisk * 0.24, 0.38, 0.95)

    // Vertical circular capacitive coupling disk facing the resonator post
    addCadPart(
      ctx,
      rotateZ90If(makeHorizontalXCylinder(rDisk, tDisk, xDiskCenter, 0, zProbe, 40), isEndWall),
      brightGoldJointMat,
    )

    if (!isBottomFloor) {
      const hPort = hasCustomPortH
        ? clamp(unit.port_height_mm!, minSafePortH, maxSafePortH)
        : clamp(tapH, minSafePortH, maxSafePortH)
      const zPort = zFloorTop + hPort

      addPortMount({
        mount: 'wall',
        isEndWall,
        isCircularWall,
        rBore,
        rOuterWall,
        wallThick,
        floorThick,
        smaFlangeHalf,
        coordRadialOrZ: zPort,
        zWallMin: zWallBot,
        zWallMax: zWallTop,
        rPinMm: ftPinR,
        rDielMm: ftDielR,
        rSleeveMm: ftSleeveR,
        dielectricKind: ftDielKind,
      })

      const xStemStart = xDiskOuter
      const xStemEnd = rBore + 0.25
      if (Math.abs(zPort - zProbe) <= 0.15) {
        if (xStemEnd > xStemStart + 0.05) {
          addCadPart(
            ctx,
            rotateZ90If(
              makeHorizontalXCylinder(
                rStem,
                xStemEnd - xStemStart,
                0.5 * (xStemStart + xStemEnd),
                0,
                zProbe,
                24,
              ),
              isEndWall,
            ),
            copperGoldTapMat,
          )
        }
      } else {
        const hasProbeOverhang =
          (unit.post_style ?? 'straight_rod') === 'top_hat_disk' ||
          (unit.post_style ?? 'straight_rod') === 'stepped_sir' ||
          ((unit.post_style ?? 'straight_rod') === 't_shaped_sir' && !isEndWall && !isBottomFloor)
        const rInnerClear = Math.max(
          xDiskOuter,
          hasProbeOverhang ? postMetrics.rCapTop : postMetrics.rPostBase,
        )
        const rJog = clamp(
          0.5 * (rBore + rInnerClear),
          xDiskOuter + rStem * 1.1,
          Math.max(xDiskOuter + rStem * 1.1, rBore - rStem * 1.2),
        )
        const rElbow = rStem * 1.18

        // 1. Outer horizontal stub at zPort
        const outerStubLen = Math.max(0.2, xStemEnd - rJog)
        addCadPart(
          ctx,
          rotateZ90If(
            makeHorizontalXCylinder(
              rStem,
              outerStubLen,
              0.5 * (rJog + xStemEnd),
              0,
              zPort,
              24,
            ),
            isEndWall,
          ),
          copperGoldTapMat,
        )

        // 2. Vertical jog at rJog with elbow spheres
        addRotatedElbowSphere(rJog, zPort, rElbow)
        addCadPart(
          ctx,
          rotateZ90If(
            makeVerticalCylinder(
              rStem,
              rStem,
              Math.abs(zPort - zProbe),
              rJog,
              0,
              0.5 * (zPort + zProbe),
              24,
            ),
            isEndWall,
          ),
          copperGoldTapMat,
        )
        addRotatedElbowSphere(rJog, zProbe, rElbow)

        // 3. Inner horizontal arm to capacitive disk at zProbe
        const innerArmStart = xDiskCenter
        const innerArmLen = Math.max(0.2, rJog - innerArmStart)
        addCadPart(
          ctx,
          rotateZ90If(
            makeHorizontalXCylinder(
              rStem,
              innerArmLen,
              0.5 * (innerArmStart + rJog),
              0,
              zProbe,
              24,
            ),
            isEndWall,
          ),
          copperGoldTapMat,
        )
      }
    } else {
      const xFloor = clamp(
        Math.max(xDiskCenter + tDisk * 1.15, rTarget + radialClear * 0.68),
        xDiskCenter + tDisk * 0.6,
        Math.max(xDiskCenter + tDisk * 0.7, rBore - smaFlangeHalf * 0.8),
      )
      addPortMount({
        mount: 'floor',
        isEndWall: false,
        isCircularWall,
        rBore,
        rOuterWall,
        wallThick,
        floorThick,
        smaFlangeHalf,
        coordRadialOrZ: xFloor,
        rPinMm: ftPinR,
        rDielMm: ftDielR,
        rSleeveMm: ftSleeveR,
        dielectricKind: ftDielKind,
      })

      addCadPart(
        ctx,
        makeVerticalCylinder(rStem, rStem, tapH, xFloor, 0, zFloorTop + tapH * 0.5, 24),
        copperGoldTapMat,
      )
      const elbow = new THREE.SphereGeometry(rStem * 1.18, 20, 16)
      elbow.translate(xFloor, 0, zProbe)
      addCadPart(ctx, elbow, brightGoldJointMat)

      const armSpan = Math.max(0.2, xFloor - (xDiskCenter + tDisk * 0.5))
      addCadPart(
        ctx,
        makeHorizontalXCylinder(
          rStem,
          armSpan,
          0.5 * (xFloor + xDiskCenter + tDisk * 0.5),
          0,
          zProbe,
          24,
        ),
        copperGoldTapMat,
      )
    }

    // Glowing amber capacitive coupling E-field disc bridging probe disk & resonator post
    const fieldBridgeLen = Math.max(0.18, probeGap * 0.94)
    const rFieldMid = 0.5 * (rTarget + xDiskInner)
    const gapBoost = clamp(1.8 / Math.max(0.25, probeGap), 0.75, 1.45)

    const capCoreDisc = rotateZ90If(
      makeHorizontalXCylinder(rDisk * 0.98, fieldBridgeLen, 0, 0, 0, 36),
      isEndWall,
    )
    addFieldPart(ctx, capCoreDisc, {
      color: '#f59e0b',
      opacity: clamp(0.46 * gapBoost, 0.3, 0.68),
      phaseOffset: 0,
      pulseScale: [0.03, 0.045, 0.045],
      position: isEndWall ? [0, rFieldMid, zProbe] : [rFieldMid, 0, zProbe],
    })

    const capFringeHalo = rotateZ90If(
      makeHorizontalXCylinder(rDisk * 1.32, Math.max(0.28, probeGap * 1.12), 0, 0, 0, 32),
      isEndWall,
    )
    addFieldPart(ctx, capFringeHalo, {
      color: '#fbbf24',
      opacity: clamp(0.22 * gapBoost, 0.14, 0.34),
      phaseOffset: 0,
      pulseScale: [0.04, 0.06, 0.06],
      position: isEndWall ? [0, rFieldMid, zProbe] : [rFieldMid, 0, zProbe],
    })
  } else {
    // 'inductive_loop' — V5.1 Machined Floor-Grounded CNC Loop Bracket + Soldered Straight Glass-Bead Pin (ZERO extra wire bends!)
    const isMmwLoop = rBore * 2 < 5.0 || cavHeight < 5.0
    const minArmLp = isMmwLoop ? 0.15 : 0.45
    const wArm = clamp(
      unit.tapArmWidthMm ?? (isMmwLoop ? 0.4 : 2.0),
      minArmLp,
      Math.max(minArmLp + 0.1, rBore * 1.4),
    )
    const tArm = clamp(
      unit.tapArmThicknessMm ?? (isMmwLoop ? 0.35 : 1.8),
      minArmLp,
      Math.max(minArmLp + 0.1, cavHeight * 0.35),
    )
    const housingBracketMat: AddCadPartOptions = {
      color: '#d6a85a',
      metalness: 0.87,
      roughness: 0.22,
      edgeColor: '#78350f',
      edgeOpacity: 0.7,
    }

    const rBase = postMetrics.rPostBase
    const rClear = rBase + (isMmwLoop ? 0.15 : 0.55)
    const availRad = Math.max(isMmwLoop ? 0.35 : 1.2, rBore - rClear)
    const defaultArea = Math.pow(availRad * 0.56, 2) * 1.45
    const loopArea = clamp(unit.loop_area_mm2 ?? defaultArea, isMmwLoop ? 0.2 : 1.2, 420)

    let wLoopEff = availRad * 0.5
    let hLoopEff = cavHeight * 0.3
    let rLoopMid = rClear + availRad * 0.5
    let zLoopMid = zFloorTop + hLoopEff * 0.5
    const rFluxTube = clamp(tArm * 0.24, isMmwLoop ? 0.08 : 0.28, 0.65)

    if (!isBottomFloor) {
      const hPort = clamp(
        unit.port_height_mm ?? clamp(cavHeight * 0.32, minSafePortH, maxSafePortH),
        minSafePortH,
        maxSafePortH,
      )
      const zPort = zFloorTop + hPort

      const mountInfo = addPortMount({
        mount: 'wall',
        isEndWall,
        isCircularWall,
        rBore,
        rOuterWall,
        wallThick,
        floorThick,
        smaFlangeHalf,
        coordRadialOrZ: zPort,
        zWallMin: zWallBot,
        zWallMax: zWallTop,
        includeCenterPinStub: false,
        rPinMm: ftPinR,
        rDielMm: ftDielR,
        rSleeveMm: ftSleeveR,
        dielectricKind: ftDielKind,
      })

      const minGWallLp = isMmwLoop ? 0.15 : 0.45
      const maxSafeWallGap = Math.max(
        minGWallLp + 0.05,
        availRad - Math.max(isMmwLoop ? 0.25 : 0.6, tArm + (isMmwLoop ? 0.08 : 0.15)),
      )
      const gWall = clamp(
        unit.tapWallClearanceMm ?? (isMmwLoop ? 0.35 : 1.2),
        minGWallLp,
        maxSafeWallGap,
      )
      const uArmEnd = Math.max(rClear + (isMmwLoop ? 0.22 : 0.6), rBore - gWall)
      const minWLoop = Math.min(
        availRad,
        rBore - uArmEnd + Math.max(isMmwLoop ? 0.25 : 0.6, tArm + (isMmwLoop ? 0.08 : 0.15)),
      )
      const wLoop = clamp(loopArea / Math.max(isMmwLoop ? 0.4 : 1.5, hPort), minWLoop, availRad)
      const uLoopPost = clamp(
        rBore - wLoop,
        rClear,
        Math.max(rClear, uArmEnd - (isMmwLoop ? 0.18 : 0.55)),
      )
      const postT = Math.min(tArm, Math.max(isMmwLoop ? 0.12 : 0.35, 0.62 * (uArmEnd - uLoopPost)))
      const uPostOuter = uLoopPost + postT

      const zShelfTop = Math.max(zFloorTop + tArm + (isMmwLoop ? 0.08 : 0.2), zPort - ftPinR)

      wLoopEff = Math.max(isMmwLoop ? 0.25 : 1.0, rBore - uLoopPost)
      hLoopEff = Math.max(isMmwLoop ? 0.3 : 1.2, hPort)
      rLoopMid = 0.5 * (uLoopPost + rBore)
      zLoopMid = zFloorTop + 0.5 * hPort

      // 1 & 2. Single monolithic closed 6-vertex 2D (u, z) L-shaped CNC grounded loop bracket (zero internal seam!)
      const zShelfBotLp = Math.max(zFloorTop + (isMmwLoop ? 0.06 : 0.15), zShelfTop - tArm)
      const uShelfOuter = Math.max(uPostOuter + (isMmwLoop ? 0.08 : 0.2), uArmEnd)
      const loopLProfileUZ: Array<[number, number]> = [
        [uLoopPost, zFloorTop],
        [uPostOuter, zFloorTop],
        [uPostOuter, zShelfBotLp],
        [uShelfOuter, zShelfBotLp],
        [uShelfOuter, zShelfTop],
        [uLoopPost, zShelfTop],
      ]
      addCadPart(
        ctx,
        rotateZ90If(makeExtrudedProfileUZ(loopLProfileUZ, wArm, 0), isEndWall),
        housingBracketMat,
      )

      // 3. Straight unbent 50-ohm glass-bead center pin resting directly on top of CNC bracket shelf
      const xPinInner = Math.max(uLoopPost + 0.05, rBore - ftPinIn)
      const xPinOuter = rOuterWall + mountInfo.flangeThick + mountInfo.barrelLen
      addCadPart(
        ctx,
        rotateZ90If(
          makeHorizontalXCylinder(
            ftPinR,
            xPinOuter - xPinInner,
            0.5 * (xPinInner + xPinOuter),
            0,
            zPort,
            24,
          ),
          isEndWall,
        ),
        copperGoldTapMat,
      )

      // 4. Solder fillet bonding straight pin to CNC landing shelf ONLY when pin overlaps shelf
      if (xPinInner < uArmEnd - 0.05) {
        const uLap0 = Math.max(uLoopPost, xPinInner)
        const uLap1 = uArmEnd
        const lapLen = uLap1 - uLap0
        if (lapLen > 0.05) {
          const filletH = Math.max(0.16, ftPinR * 0.8)
          addCadPart(
            ctx,
            rotateZ90If(
              makeBoxZUp(
                lapLen,
                Math.min(wArm * 0.86, Math.max(0.8, wArm * 0.74)),
                filletH,
                0.5 * (uLap0 + uLap1),
                0,
                zShelfTop + 0.5 * filletH,
              ),
              isEndWall,
            ),
            brightGoldJointMat,
          )
        }
      }
    } else {
      // Clean bottom-floor mount: single straight vertical glass-bead pin + CNC floor-grounded L-bracket (zero wire bends!)
      const xOut = clamp(
        rBore - availRad * 0.16,
        rClear + 1.4,
        Math.max(rClear + 1.5, rBore - Math.max(ftHoleR + 0.4, smaFlangeHalf * 0.75)),
      )
      const mountInfo = addPortMount({
        mount: 'floor',
        isEndWall: false,
        isCircularWall,
        rBore,
        rOuterWall,
        wallThick,
        floorThick,
        smaFlangeHalf,
        coordRadialOrZ: xOut,
        includeCenterPinStub: false,
        rPinMm: ftPinR,
        rDielMm: ftDielR,
        rSleeveMm: ftSleeveR,
        dielectricKind: ftDielKind,
      })

      const uPadEnd = Math.max(rClear + 0.65, xOut - ftPinR)
      const uPostMax = Math.max(rClear + 0.45, Math.min(uPadEnd - 0.2, xOut - ftHoleR - 0.25))
      const maxSpanFl = Math.max(0.9, xOut - rClear)
      const wLoopFl = clamp(
        Math.sqrt(loopArea * 0.72),
        Math.min(maxSpanFl, Math.max(0.8, tArm + 0.4)),
        maxSpanFl,
      )
      const uLoopPost = clamp(xOut - wLoopFl, rClear, Math.max(rClear, uPostMax - 0.35))
      const postT = Math.min(tArm, Math.max(0.3, 0.62 * (uPadEnd - uLoopPost)))
      const uPostOuter = Math.min(
        uPadEnd - 0.15,
        Math.max(uLoopPost + 0.25, Math.min(uPostMax, uLoopPost + postT)),
      )
      const hLoopFl = clamp(
        loopArea / Math.max(0.8, xOut - uLoopPost),
        Math.max(tArm + 0.8, 2.2),
        cavHeight * 0.58,
      )
      const zShelfTop = zFloorTop + hLoopFl
      const zShelfBot = Math.max(zFloorTop + 0.5, zShelfTop - tArm)

      wLoopEff = Math.max(1.0, xOut - uLoopPost)
      hLoopEff = hLoopFl
      rLoopMid = 0.5 * (uLoopPost + xOut)
      zLoopMid = zFloorTop + 0.5 * hLoopFl

      // 1 & 2. Single monolithic closed 6-vertex 2D (u, z) floor-grounded L-bracket clear of floor coax bore (zero internal seam!)
      const uPadEndSafe = Math.max(uPostOuter + 0.15, uPadEnd)
      const floorLoopLProfileUZ: Array<[number, number]> = [
        [uLoopPost, zFloorTop],
        [uPostOuter, zFloorTop],
        [uPostOuter, zShelfBot],
        [uPadEndSafe, zShelfBot],
        [uPadEndSafe, zShelfTop],
        [uLoopPost, zShelfTop],
      ]
      addCadPart(ctx, makeExtrudedProfileUZ(floorLoopLProfileUZ, wArm, 0), housingBracketMat)

      // 3. Solder fillet bonding CNC L-bracket top shelf to straight vertical pin
      const filletH = Math.max(0.18, ftPinR * 0.85)
      addCadPart(
        ctx,
        makeBoxZUp(
          Math.max(0.35, ftPinR * 2.2),
          Math.min(wArm * 0.84, Math.max(0.75, ftPinR * 3.2)),
          filletH,
          uPadEnd,
          0,
          zShelfTop + 0.5 * filletH,
        ),
        brightGoldJointMat,
      )

      // 4. Single straight vertical glass-bead center pin (zero bends!)
      const zPinBot = -mountInfo.flangeThick - mountInfo.barrelLen
      const zPinTop = Math.min(zWallTop - 0.1, zShelfTop + ftPinR * 0.85)
      addCadPart(
        ctx,
        makeVerticalCylinder(
          ftPinR,
          ftPinR,
          zPinTop - zPinBot,
          xOut,
          0,
          0.5 * (zPinBot + zPinTop),
          24,
        ),
        copperGoldTapMat,
      )
    }

    // Glowing cyan H-field magnetic flux ring centered inside the CNC inductive loop!
    const primaryFluxTorus = new THREE.TorusGeometry(
      rLoopMid,
      Math.max(0.16, rFluxTube * 0.52),
      16,
      56,
    )
    addFieldPart(ctx, primaryFluxTorus, {
      color: '#22d3ee',
      opacity: 0.46,
      phaseOffset: Math.PI * 0.5,
      pulseScale: [0.03, 0.03, 0.03],
      position: [0, 0, zLoopMid],
    })

    const localFluxRing = new THREE.TorusGeometry(
      Math.max(0.65, Math.min(wLoopEff, hLoopEff) * 0.34),
      Math.max(0.11, rFluxTube * 0.4),
      14,
      36,
    )
    localFluxRing.rotateY(Math.PI * 0.5)
    rotateZ90If(localFluxRing, isEndWall)
    addFieldPart(ctx, localFluxRing, {
      color: '#67e8f9',
      opacity: 0.38,
      phaseOffset: Math.PI * 0.5,
      pulseScale: [0.04, 0.04, 0.04],
      position: isEndWall ? [0, rLoopMid, zLoopMid] : [rLoopMid, 0, zLoopMid],
    })
  }
}
