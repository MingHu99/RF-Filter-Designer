import {
  addCadPart,
  clamp,
  makeBoxZUp,
  makeExtrudedFullAnnulusZUp,
  makeHorizontalXAnnulus,
  makeHorizontalXCylinder,
  makeVerticalCylinder,
  rotateZ90If,
} from './scenePrimitives'
import type {
  AddCadPartOptions,
  SceneBuilderCtx,
} from './unitTypes'

export function addSmaBulkheadMount(
  ctx: SceneBuilderCtx,
  opts: {
    mount: 'wall' | 'floor'
    isEndWall: boolean
    isCircularWall: boolean
    rBore: number
    rOuterWall: number
    wallThick: number
    floorThick: number
    smaFlangeHalf: number
    coordRadialOrZ: number // zCenter for 'wall', xRadial for 'floor'
    zWallMin?: number
    zWallMax?: number
    includeCenterPinStub?: boolean
    rPinMm?: number
    rDielMm?: number
    rSleeveMm?: number
    dielectricKind?: 'corning_7070' | 'sealing_glass_48' | 'ptfe' | 'custom'
    beadOnly?: boolean
  },
): { rTeflon: number; rSleeve: number; rPin: number; barrelLen: number; flangeThick: number } {
  const {
    mount,
    isEndWall,
    isCircularWall,
    rBore,
    rOuterWall,
    wallThick,
    floorThick,
    smaFlangeHalf,
    coordRadialOrZ,
    zWallMin,
    zWallMax,
  } = opts

  const beadOnly = Boolean(opts.beadOnly)
  const rPin =
    opts.rPinMm !== undefined && Number.isFinite(opts.rPinMm)
      ? Math.max(0.075, opts.rPinMm)
      : clamp(smaFlangeHalf * 0.15, 0.18, 0.78)
  const rTeflon =
    opts.rDielMm !== undefined && Number.isFinite(opts.rDielMm)
      ? Math.max(rPin + 0.12, opts.rDielMm)
      : clamp(smaFlangeHalf * 0.44, 0.9, 2.1)
  const rSleeve =
    opts.rSleeveMm !== undefined && Number.isFinite(opts.rSleeveMm)
      ? Math.max(rTeflon, opts.rSleeveMm)
      : rTeflon
  const isGlassBead = (opts.dielectricKind ?? 'corning_7070') !== 'ptfe'
  const hasSleeve = rSleeve > rTeflon + 0.025
  const effFlangeHalf = Math.max(smaFlangeHalf, rSleeve + 0.9)
  const barrelRadius = Math.max(rSleeve + 0.35, effFlangeHalf * 0.66)
  const barrelLen = beadOnly ? 0 : clamp(wallThick * 1.35, 3.2, 6.5)
  const flangeThick = beadOnly ? 0 : clamp(wallThick * 0.42, 1.0, 2.0)

  const dielMatOpts: AddCadPartOptions = isGlassBead
    ? {
        color: '#bae6fd',
        metalness: 0.08,
        roughness: 0.16,
        opacity: 0.78,
        edgeColor: '#38bdf8',
      }
    : {
        color: '#f8fafc',
        metalness: 0.04,
        roughness: 0.45,
        edgeColor: '#94a3b8',
      }

  const sleeveMatOpts: AddCadPartOptions = {
    color: '#e2e8f0',
    metalness: 0.91,
    roughness: 0.21,
    edgeColor: '#475569',
  }

  if (mount === 'wall') {
    const zPort = coordRadialOrZ
    // Machined flat boss adapter when mounting square SMA flange onto curved cylindrical barrel
    if (!beadOnly && isCircularWall) {
      const padEmbed = Math.min(wallThick * 0.55, 1.6)
      const padHalfW = effFlangeHalf * 1.02
      const padZ0 = zWallMin !== undefined ? Math.max(zWallMin, zPort - padHalfW) : zPort - padHalfW
      const padZ1 = zWallMax !== undefined ? Math.min(zWallMax, zPort + padHalfW) : zPort + padHalfW
      const padHeightZ = Math.max(0.4, padZ1 - padZ0)
      addCadPart(
        ctx,
        rotateZ90If(
          makeBoxZUp(
            padEmbed,
            padHalfW * 2,
            padHeightZ,
            rOuterWall - padEmbed * 0.5,
            0,
            0.5 * (padZ0 + padZ1),
          ),
          isEndWall,
        ),
        {
          color: '#b45309',
          metalness: 0.88,
          roughness: 0.25,
        },
      )
    }

    if (!beadOnly) {
      // Brass square SMA flange (offset 0.015 mm off outer wall to prevent coplanar z-fighting)
      const xFlangeBase = rOuterWall + 0.015
      addCadPart(
        ctx,
        rotateZ90If(
          makeBoxZUp(
            flangeThick,
            effFlangeHalf * 2,
            effFlangeHalf * 2,
            xFlangeBase + flangeThick * 0.5,
            0,
            zPort,
          ),
          isEndWall,
        ),
        {
          color: '#d4a017',
          metalness: 0.9,
          roughness: 0.22,
        },
      )

      // Brass threaded SMA barrel
      addCadPart(
        ctx,
        rotateZ90If(
          makeHorizontalXCylinder(
            barrelRadius,
            barrelLen,
            xFlangeBase + flangeThick + barrelLen * 0.5,
            0,
            zPort,
          ),
          isEndWall,
        ),
        {
          color: '#ca8a04',
          metalness: 0.88,
          roughness: 0.24,
        },
      )
    }

    // Kovar/gold welding sleeve ring embedded inside outer cavity wall
    if (hasSleeve) {
      addCadPart(
        ctx,
        rotateZ90If(
          makeHorizontalXAnnulus(
            rTeflon,
            rSleeve,
            wallThick,
            rBore + wallThick * 0.5,
            0,
            zPort,
            36,
          ),
          isEndWall,
        ),
        sleeveMatOpts,
      )
    }

    // Sintered glass bead (within wallThick) or PTFE insulator passing cleanly through cavity wall
    const dielLen = beadOnly || isGlassBead ? wallThick : wallThick + flangeThick + barrelLen * 0.65
    addCadPart(
      ctx,
      rotateZ90If(
        makeHorizontalXAnnulus(rPin, rTeflon, dielLen, rBore + dielLen * 0.5, 0, zPort, 32),
        isEndWall,
      ),
      dielMatOpts,
    )

    if (opts.includeCenterPinStub !== false) {
      const extPinLen = wallThick + flangeThick + barrelLen
      addCadPart(
        ctx,
        rotateZ90If(
          makeHorizontalXCylinder(rPin, extPinLen, rBore + extPinLen * 0.5, 0, zPort, 20),
          isEndWall,
        ),
        {
          color: '#fbbf24',
          metalness: 0.95,
          roughness: 0.14,
        },
      )
    }
  } else {
    // Bottom floor vertical SMA bulkhead at (xFloor, 0, z <= 0)
    const xFloor = coordRadialOrZ
    if (!beadOnly) {
      addCadPart(
        ctx,
        makeBoxZUp(
          effFlangeHalf * 2,
          effFlangeHalf * 2,
          flangeThick,
          xFloor,
          0,
          -flangeThick * 0.5,
        ),
        {
          color: '#d4a017',
          metalness: 0.9,
          roughness: 0.22,
        },
      )
      addCadPart(
        ctx,
        makeVerticalCylinder(
          barrelRadius,
          barrelRadius,
          barrelLen,
          xFloor,
          0,
          -flangeThick - barrelLen * 0.5,
          28,
        ),
        {
          color: '#ca8a04',
          metalness: 0.88,
          roughness: 0.24,
        },
      )
    }
    if (hasSleeve) {
      addCadPart(
        ctx,
        makeExtrudedFullAnnulusZUp(rTeflon, rSleeve, floorThick, xFloor, 0, 0, 36),
        sleeveMatOpts,
      )
    }
    const dielLen = beadOnly || isGlassBead ? floorThick : floorThick + flangeThick + barrelLen * 0.65
    const zDielBot = beadOnly || isGlassBead ? 0 : -flangeThick - barrelLen * 0.65
    addCadPart(
      ctx,
      makeExtrudedFullAnnulusZUp(rPin, rTeflon, dielLen, xFloor, 0, zDielBot, 32),
      dielMatOpts,
    )
    if (opts.includeCenterPinStub !== false) {
      const extPinBot = -flangeThick - barrelLen
      const extPinLen = floorThick - extPinBot
      addCadPart(
        ctx,
        makeVerticalCylinder(rPin, rPin, extPinLen, xFloor, 0, extPinBot + extPinLen * 0.5, 20),
        {
          color: '#fbbf24',
          metalness: 0.95,
          roughness: 0.14,
        },
      )
    }
  }

  return { rTeflon, rSleeve, rPin, barrelLen, flangeThick }
}

/**
 * Builds Step 2 coaxial I/O port feed structures (direct_tap, capacitive_probe, inductive_loop)
 * or legacy symmetric weak-coupling SMA side probes when tap_style is omitted.
 */
