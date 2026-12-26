import * as THREE from 'three'
import {
  isTopDielectricScrewBlocked,
  resolveEffectiveTopDielectricDims,
} from '../../payloads/coaxDielectric'
import {
  addCadPart,
  addFieldPart,
  clamp,
  makeBoxZUp,
  makeExtrudedAnnularArcZUp,
  makeExtrudedFullAnnulusZUp,
  makeSquareHollowCupZUp,
  makeVerticalCylinder,
  resolveHollowBoreMetrics,
  resolveScrewPalette,
} from './scenePrimitives'
import type {
  AddCadPartOptions,
  CoaxialPostAssemblyMetrics,
  ConductorPalette,
  ResonatorPostStyle,
  ResonatorUnit3DSpec,
  SceneBuilderCtx,
} from './unitTypes'

/**
 * Shared builder for all 4 coaxial resonator post styles (circular & square)
 * + live top (or bottom-floor inverted) tuning screw + local E/H fields.
 */
export function buildCoaxialPostAndScrew(
  ctx: SceneBuilderCtx,
  unit: ResonatorUnit3DSpec,
  palette: ConductorPalette,
  params: {
    cx: number
    cy: number
    rBore: number
    dOut: number
    dIn: number
    rodLen: number
    cavHeight: number
    zFloorTop: number
    zLidBot: number
    zLidTop: number
    lidThick: number
    floorThick?: number
    inverted?: boolean
    includeBaseHField: boolean
    fieldIntensityScale?: number
  },
): CoaxialPostAssemblyMetrics {
  const {
    cx,
    cy,
    rBore,
    dOut,
    dIn,
    rodLen,
    cavHeight,
    zFloorTop,
    zLidBot,
    zLidTop,
    lidThick,
    includeBaseHField,
  } = params
  const inverted = Boolean(params.inverted)
  const floorThick = params.floorThick ?? lidThick
  const fieldScale = params.fieldIntensityScale ?? 1.0
  const postStyle: ResonatorPostStyle = unit.post_style ?? 'straight_rod'
  const isSquarePost =
    (unit.post_cross_section ?? 'circular') === 'square' || postStyle === 't_shaped_sir'
  const rPost = dIn * 0.5
  const zPostTop = inverted ? zLidBot : zFloorTop + rodLen
  const zPostOpenTip = inverted ? zLidBot - rodLen : zFloorTop + rodLen
  const isMmW = dOut < 5 || cavHeight < 5
  const minScrewD = isMmW ? Math.min(0.6, dOut * 0.12) : 0.6
  const rawScrewDia =
    unit.tuning_screw_diameter_mm !== undefined
      ? clamp(unit.tuning_screw_diameter_mm, minScrewD, Math.max(minScrewD, dOut * 0.62))
      : isMmW
        ? dIn * 0.52
        : unit.post_style !== undefined || unit.tap_style !== undefined || unit.kind === 'coaxial_dual_iris'
          ? 3.0
          : dIn * 0.52
  const effTopDiel =
    postStyle === 'straight_rod' && unit.top_diel_enabled && !isSquarePost
      ? resolveEffectiveTopDielectricDims({
          cfg: {
            topDielEnabled: true,
            topDielPreset: 'custom',
            topDielEr: unit.top_diel_er ?? 9.8,
            topDielTanD: 0.0002,
            topDielOdMm: unit.top_diel_od_mm ?? null,
            topDielIdMm: unit.top_diel_id_mm ?? null,
            topDielThicknessMm: unit.top_diel_thickness_mm ?? 0,
          },
          cavityWidthMm: dOut,
          cavityHeightMm: cavHeight,
          rodDiameterMm: dIn,
          rodLengthMm: rodLen,
          tuningScrewDiameterMm: rawScrewDia,
          tuningScrewDepthMm: unit.tuning_screw_depth_mm ?? 0,
        })
      : null

  const postMatOpts: AddCadPartOptions = {
    color: palette.resonatorColor,
    metalness: Math.min(0.95, palette.resonatorMetalness + 0.04),
    roughness: Math.max(0.14, palette.resonatorRoughness - 0.04),
  }

  let rCapTop = rPost
  let rHollow = 0
  let solidBaseHeight = 0
  let boreDepthHeight = 0
  let zStepOrDiskBot = zPostOpenTip

  if (postStyle === 'top_hat_disk') {
    const maxHatSpan =
      isSquarePost && (unit.cross_section ?? 'square') === 'circular'
        ? (dOut / Math.SQRT2) * 0.92
        : dOut * 0.86
    const dHat = clamp(unit.top_hat_diameter_mm ?? dIn * 1.85, dIn * 1.15, Math.max(dIn * 1.15, maxHatSpan))
    const rHat = dHat * 0.5
    const minHatT = rodLen < 2.5 ? 0.12 : 0.5
    const tHat = clamp(
      unit.top_hat_thickness_mm ?? Math.max(minHatT, rodLen * 0.14),
      minHatT,
      Math.max(minHatT, rodLen * 0.48),
    )

    rCapTop = rHat

    if (inverted) {
      const zDiskTop = zPostOpenTip + tHat
      const hStem = Math.max(minHatT, zLidBot - zDiskTop)
      zStepOrDiskBot = zDiskTop

      if (isSquarePost) {
        addCadPart(ctx, makeBoxZUp(dIn, dIn, hStem, cx, cy, zDiskTop + hStem * 0.5), postMatOpts)
        addCadPart(ctx, makeBoxZUp(dHat, dHat, tHat, cx, cy, zPostOpenTip + tHat * 0.5), {
          ...postMatOpts,
          edgeColor: '#1e293b',
          edgeOpacity: 0.58,
        })
      } else {
        addCadPart(
          ctx,
          makeVerticalCylinder(rPost, rPost, hStem, cx, cy, zDiskTop + hStem * 0.5, 52),
          postMatOpts,
        )
        addCadPart(
          ctx,
          makeVerticalCylinder(rHat, rHat, tHat, cx, cy, zPostOpenTip + tHat * 0.5, 56),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.58,
          },
        )
      }
    } else {
      const zDiskBot = zPostTop - tHat
      const hStem = Math.max(minHatT, zDiskBot - zFloorTop)
      zStepOrDiskBot = zDiskBot

      if (isSquarePost) {
        // Lower inductive square stem (a × a) + flush square capacitive top-hat plate (dHat × dHat)
        addCadPart(ctx, makeBoxZUp(dIn, dIn, hStem, cx, cy, zFloorTop + hStem * 0.5), postMatOpts)
        addCadPart(ctx, makeBoxZUp(dHat, dHat, tHat, cx, cy, zDiskBot + tHat * 0.5), {
          ...postMatOpts,
          edgeColor: '#1e293b',
          edgeOpacity: 0.58,
        })
      } else {
        // Lower inductive cylindrical stem + flush capacitive top-hat disk
        addCadPart(
          ctx,
          makeVerticalCylinder(rPost, rPost, hStem, cx, cy, zFloorTop + hStem * 0.5, 52),
          postMatOpts,
        )
        addCadPart(
          ctx,
          makeVerticalCylinder(rHat, rHat, tHat, cx, cy, zDiskBot + tHat * 0.5, 56),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.58,
          },
        )
      }
    }
  } else if (postStyle === 'stepped_sir') {
    const maxStepSpan =
      isSquarePost && (unit.cross_section ?? 'square') === 'circular'
        ? (dOut / Math.SQRT2) * 0.92
        : dOut * 0.86
    const dUpper = clamp(
      unit.top_hat_diameter_mm ?? dIn * 1.65,
      dIn * 1.15,
      Math.max(dIn * 1.15, maxStepSpan),
    )
    const rUpper = dUpper * 0.5
    // Honor explicit upper-step height directly (falls back to 42% rodLen only when unset/non-positive)
    const rawStepH =
      unit.top_hat_thickness_mm !== undefined && unit.top_hat_thickness_mm > 0
        ? unit.top_hat_thickness_mm
        : rodLen * 0.42
    const minStepH = rodLen < 2.5 ? 0.12 : 0.5
    const minStemH = rodLen < 2.5 ? 0.15 : 0.8
    const hUpper = clamp(rawStepH, minStepH, Math.max(minStepH, rodLen - minStemH))
    const hLower = Math.max(minStepH, rodLen - hUpper)

    rCapTop = rUpper

    if (inverted) {
      const zStep = zLidBot - hLower
      zStepOrDiskBot = zStep
      if (isSquarePost) {
        addCadPart(ctx, makeBoxZUp(dIn, dIn, hLower, cx, cy, zStep + hLower * 0.5), postMatOpts)
        addCadPart(ctx, makeBoxZUp(dUpper, dUpper, hUpper, cx, cy, zPostOpenTip + hUpper * 0.5), {
          ...postMatOpts,
          edgeColor: '#0f172a',
          edgeOpacity: 0.65,
        })
      } else {
        addCadPart(
          ctx,
          makeVerticalCylinder(rPost, rPost, hLower, cx, cy, zStep + hLower * 0.5, 52),
          postMatOpts,
        )
        addCadPart(
          ctx,
          makeVerticalCylinder(rUpper, rUpper, hUpper, cx, cy, zPostOpenTip + hUpper * 0.5, 56),
          {
            ...postMatOpts,
            edgeColor: '#0f172a',
            edgeOpacity: 0.65,
          },
        )
      }
    } else {
      const zStep = zFloorTop + hLower
      zStepOrDiskBot = zStep

      if (isSquarePost) {
        // Lower square stem (a × a) + upper wider square SIR block (dHat × dHat)
        addCadPart(ctx, makeBoxZUp(dIn, dIn, hLower, cx, cy, zFloorTop + hLower * 0.5), postMatOpts)
        addCadPart(ctx, makeBoxZUp(dUpper, dUpper, hUpper, cx, cy, zStep + hUpper * 0.5), {
          ...postMatOpts,
          edgeColor: '#0f172a',
          edgeOpacity: 0.65,
        })
      } else {
        // Narrower lower inductive section + wider upper capacitive section
        addCadPart(
          ctx,
          makeVerticalCylinder(rPost, rPost, hLower, cx, cy, zFloorTop + hLower * 0.5, 52),
          postMatOpts,
        )
        addCadPart(
          ctx,
          makeVerticalCylinder(rUpper, rUpper, hUpper, cx, cy, zStep + hUpper * 0.5, 56),
          {
            ...postMatOpts,
            edgeColor: '#0f172a',
            edgeOpacity: 0.65,
          },
        )
      }
    }
  } else if (postStyle === 't_shaped_sir') {
    const maxStepSpan =
      (unit.cross_section ?? 'square') === 'circular'
        ? Math.sqrt(Math.max(0.04, dOut * dOut - dIn * dIn)) * 0.94
        : dOut * 0.86
    const dUpper = clamp(
      unit.top_hat_diameter_mm ?? dIn * 1.48,
      dIn * 1.15,
      Math.max(dIn * 1.15, maxStepSpan),
    )
    const rUpper = dUpper * 0.5
    const rawStepH =
      unit.top_hat_thickness_mm !== undefined && unit.top_hat_thickness_mm > 0
        ? unit.top_hat_thickness_mm
        : rodLen * 0.42
    const minStepH = rodLen < 2.5 ? 0.12 : 0.5
    const minStemH = rodLen < 2.5 ? 0.15 : 0.8
    const hUpper = clamp(rawStepH, minStepH, Math.max(minStepH, rodLen - minStemH))
    const hLower = Math.max(minStepH, rodLen - hUpper)
    // T-shaped SIR head ALWAYS flares PERPENDICULAR to the channel propagation axis:
    // - Dual-cavity & cavity-only (tap_style === undefined) and 'bottom_floor' (xFloor along +X):
    //   channel runs along X -> flare perpendicular along Y (flareAlongY = true: headDx = dIn, headDy = dUpper).
    // - Wall port views ('end_wall' rotated +90° to +Y; 'side_wall' on +X):
    //   channel runs along Y -> flare perpendicular along X (flareAlongY = false: headDx = dUpper, headDy = dIn),
    //   giving zero overhang toward +Y end_wall and full Y-flare toward +X side_wall (matching geometry_3d.py).
    const isWallPortView =
      unit.kind === 'coaxial' &&
      unit.tap_style !== undefined &&
      (unit.port_face ?? 'side_wall') !== 'bottom_floor'
    const flareAlongY = !isWallPortView
    const headDx = flareAlongY ? dIn : dUpper
    const headDy = flareAlongY ? dUpper : dIn

    rCapTop = rUpper

    if (inverted) {
      const zStep = zLidBot - hLower
      zStepOrDiskBot = zStep
      addCadPart(ctx, makeBoxZUp(dIn, dIn, hLower, cx, cy, zStep + hLower * 0.5), postMatOpts)
      addCadPart(ctx, makeBoxZUp(headDx, headDy, hUpper, cx, cy, zPostOpenTip + hUpper * 0.5), {
        ...postMatOpts,
        edgeColor: '#0f172a',
        edgeOpacity: 0.65,
      })
    } else {
      const zStep = zFloorTop + hLower
      zStepOrDiskBot = zStep
      // Rectangular stem (rod_d × rod_d) + perpendicular-to-channel T-bar head (zero X-overhang!)
      addCadPart(ctx, makeBoxZUp(dIn, dIn, hLower, cx, cy, zFloorTop + hLower * 0.5), postMatOpts)
      addCadPart(ctx, makeBoxZUp(headDx, headDy, hUpper, cx, cy, zStep + hUpper * 0.5), {
        ...postMatOpts,
        edgeColor: '#0f172a',
        edgeOpacity: 0.65,
      })
    }
  } else if (postStyle === 'hollow_post') {
    const minHollowWall = dIn < 1.5 ? 0.16 : 0.45
    const minHollowDia = dIn < 1.5 ? 0.12 : 0.5
    const maxHollowDia = Math.max(minHollowDia, Math.min(dIn * 0.85, dIn - minHollowWall))
    const dHollow = clamp(
      unit.hollow_bore_diameter_mm ?? dIn * 0.62,
      minHollowDia,
      maxHollowDia,
    )
    rHollow = dHollow * 0.5
    const { boreDepth, solidBase } = resolveHollowBoreMetrics(rodLen, unit.hollow_bore_depth_mm)
    solidBaseHeight = solidBase
    boreDepthHeight = boreDepth

    if (inverted) {
      // Solid grounded base at top lid [zLidBot - solidBase, zLidBot] & open bore facing downward [zPostOpenTip, zLidBot - solidBase]
      const zBoreCeiling = zLidBot - solidBase
      if (isSquarePost) {
        addCadPart(ctx, makeBoxZUp(dIn, dIn, solidBase, cx, cy, zBoreCeiling + solidBase * 0.5), {
          ...postMatOpts,
          edgeColor: '#1e293b',
          edgeOpacity: 0.58,
        })
        addCadPart(
          ctx,
          makeSquareHollowCupZUp(dIn, rHollow, boreDepth, cx, cy, zPostOpenTip, true, 56),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.58,
            visibilityMode: 'cutaway_only',
          },
        )
        addCadPart(
          ctx,
          makeSquareHollowCupZUp(dIn, rHollow, boreDepth, cx, cy, zPostOpenTip, false, 56),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.5,
            visibilityMode: 'closed_only',
          },
        )
      } else {
        addCadPart(
          ctx,
          makeVerticalCylinder(rPost, rPost, solidBase, cx, cy, zBoreCeiling + solidBase * 0.5, 56),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.56,
          },
        )
        addCadPart(
          ctx,
          makeExtrudedAnnularArcZUp(
            rHollow,
            rPost,
            -0.05 * Math.PI,
            1.53 * Math.PI,
            boreDepth,
            cx,
            cy,
            zPostOpenTip,
            56,
          ),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.55,
            visibilityMode: 'cutaway_only',
          },
        )
        addCadPart(
          ctx,
          makeExtrudedFullAnnulusZUp(rHollow, rPost, boreDepth, cx, cy, zPostOpenTip, 56),
          {
            ...postMatOpts,
            visibilityMode: 'closed_only',
          },
        )
      }
    } else {
      const zBoreFloor = zFloorTop + solidBase

      if (isSquarePost) {
        // Solid square bottom trunk (a × a, height = rodLen - boreDepth >= 1.2 mm) — stays solid in cutaway mode!
        addCadPart(ctx, makeBoxZUp(dIn, dIn, solidBase, cx, cy, zFloorTop + solidBase * 0.5), {
          ...postMatOpts,
          edgeColor: '#1e293b',
          edgeOpacity: 0.58,
        })

        // Cutaway mode: cut away ONLY the front-right quadrant of the upper square hollow cup,
        // revealing solid metal trunk below + concentric cylindrical bore above!
        addCadPart(
          ctx,
          makeSquareHollowCupZUp(dIn, rHollow, boreDepth, cx, cy, zBoreFloor, true, 56),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.58,
            visibilityMode: 'cutaway_only',
          },
        )

        // Closed mode: full 360° open-top square cup with circular concentric tuning bore
        addCadPart(
          ctx,
          makeSquareHollowCupZUp(dIn, rHollow, boreDepth, cx, cy, zBoreFloor, false, 56),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.5,
            visibilityMode: 'closed_only',
          },
        )
      } else {
        // Distinct solid cylindrical bottom base (zFloorTop to zFloorTop + solidBase)
        addCadPart(
          ctx,
          makeVerticalCylinder(rPost, rPost, solidBase, cx, cy, zFloorTop + solidBase * 0.5, 56),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.56,
          },
        )

        // Cutaway mode: 284° machined tubular upper sleeve (open in front-right Q4 [-85°, -9°] revealing
        // the flat solid bore floor at zBoreFloor and screw inside bore, keeping +X/+Y tap surfaces solid!)
        addCadPart(
          ctx,
          makeExtrudedAnnularArcZUp(
            rHollow,
            rPost,
            -0.05 * Math.PI,
            1.53 * Math.PI,
            boreDepth,
            cx,
            cy,
            zBoreFloor,
            56,
          ),
          {
            ...postMatOpts,
            edgeColor: '#1e293b',
            edgeOpacity: 0.55,
            visibilityMode: 'cutaway_only',
          },
        )

        // Closed mode: full 360° open-top annular upper sleeve
        addCadPart(
          ctx,
          makeExtrudedFullAnnulusZUp(rHollow, rPost, boreDepth, cx, cy, zBoreFloor, 56),
          {
            ...postMatOpts,
            visibilityMode: 'closed_only',
          },
        )
      }
    }
  } else {
    // 'straight_rod' (default)
    if (inverted) {
      if (isSquarePost) {
        addCadPart(ctx, makeBoxZUp(dIn, dIn, rodLen, cx, cy, zLidBot - rodLen * 0.5), {
          ...postMatOpts,
          edgeColor: '#1e293b',
          edgeOpacity: 0.52,
        })
      } else {
        addCadPart(
          ctx,
          makeVerticalCylinder(rPost, rPost, rodLen, cx, cy, zLidBot - rodLen * 0.5, 56),
          postMatOpts,
        )
      }
    } else if (isSquarePost) {
      addCadPart(ctx, makeBoxZUp(dIn, dIn, rodLen, cx, cy, zFloorTop + rodLen * 0.5), {
        ...postMatOpts,
        edgeColor: '#1e293b',
        edgeOpacity: 0.52,
      })
    } else {
      addCadPart(
        ctx,
        makeVerticalCylinder(rPost, rPost, rodLen, cx, cy, zFloorTop + rodLen * 0.5, 56),
        postMatOpts,
      )
    }

    // Phase 1 top-end localized ceramic loading ring seated on circular straight_rod open end
    if (effTopDiel && effTopDiel.enabled && effTopDiel.thicknessMm > 0) {
      const tdThick = effTopDiel.thicknessMm
      const rOd = effTopDiel.odMm * 0.5
      const rId = effTopDiel.idMm * 0.5
      const zRingBase = inverted ? zPostOpenTip - tdThick : zPostOpenTip
      const ceramicOpts: AddCadPartOptions = {
        color: '#e8dcc8',
        metalness: 0.04,
        roughness: 0.36,
        opacity: 0.88,
        edgeColor: '#78716c',
        edgeOpacity: 0.58,
      }
      if (rId > 0.025) {
        addCadPart(
          ctx,
          makeExtrudedFullAnnulusZUp(rId, rOd, tdThick, cx, cy, zRingBase, 56),
          ceramicOpts,
        )
      } else {
        addCadPart(
          ctx,
          makeVerticalCylinder(rOd, rOd, tdThick, cx, cy, zRingBase + tdThick * 0.5, 56),
          ceramicOpts,
        )
      }
    }
  }

  // Tuning screw sizing & live vertical penetration (top-lid downward or bottom-floor upward when inverted)
  const rScrew =
    postStyle === 'hollow_post'
      ? clamp(
          rawScrewDia * 0.5,
          dOut < 5 ? Math.min(0.12, dOut * 0.05) : 0.4,
          Math.max(dOut < 5 ? Math.min(0.14, dOut * 0.06) : 0.35, rHollow * 0.84),
        )
      : clamp(
          rawScrewDia * 0.5,
          dOut < 5 ? Math.min(0.25, dOut * 0.06) : 0.6,
          Math.max(dOut < 5 ? Math.min(0.45, rBore * 0.42) : 1.1, rBore * 0.42),
        )

  const rScrewClear = rScrew * 1.08
  const bossMin = rScrewClear + (dOut < 5 ? Math.min(0.14, dOut * 0.04) : 1.2)
  const bossMax = Math.max(bossMin + (dOut < 5 ? 0.02 : 0.06), rBore * 0.65)
  const bossRadius = clamp(rScrew * 2.1, bossMin, bossMax)
  const bossHeight = clamp(lidThick * 0.9, dOut < 5 ? Math.min(0.4, lidThick * 0.6) : 1.5, 3.6)

  const screwBlockedByCeramic = Boolean(
    effTopDiel &&
      effTopDiel.enabled &&
      effTopDiel.thicknessMm > 0 &&
      isTopDielectricScrewBlocked(effTopDiel.idMm, rawScrewDia, isMmW),
  )

  let maxScrewDepth =
    postStyle === 'hollow_post'
      ? Math.max(0.2, cavHeight - solidBaseHeight - 0.35)
      : Math.max(0, cavHeight - rodLen - (isMmW ? 0.1 : 0.15))

  if (screwBlockedByCeramic && effTopDiel) {
    const minRadClrTd = isMmW ? 0.08 : 0.15
    maxScrewDepth = Math.max(0, cavHeight - rodLen - effTopDiel.thicknessMm - minRadClrTd)
  }

  const screwDepth =
    unit.tuning_screw_depth_mm !== undefined
      ? clamp(unit.tuning_screw_depth_mm, 0, maxScrewDepth)
      : postStyle === 'hollow_post'
        ? clamp(cavHeight - rodLen + boreDepthHeight * 0.42, 0, maxScrewDepth)
        : unit.tuning_gap_mm !== undefined
          ? clamp(cavHeight - rodLen - unit.tuning_gap_mm, 0, maxScrewDepth)
          : clamp((cavHeight - rodLen) * 0.35, 0, maxScrewDepth)

  const zScrewTip = inverted ? zFloorTop + screwDepth : zLidBot - screwDepth
  const rawAxialGap = inverted ? zPostOpenTip - zScrewTip : zScrewTip - zPostTop
  const liveGap =
    postStyle === 'hollow_post'
      ? (inverted ? zScrewTip > zPostOpenTip : zScrewTip < zPostTop)
        ? Math.max(0.15, rHollow - rScrew)
        : Math.max(0.15, rawAxialGap)
      : effTopDiel && effTopDiel.enabled && effTopDiel.thicknessMm > 0
        ? Math.max(
            0.05,
            screwBlockedByCeramic
              ? Math.min(effTopDiel.residualAirGapMm, rawAxialGap - effTopDiel.thicknessMm)
              : Math.min(effTopDiel.residualAirGapMm, rawAxialGap),
          )
        : Math.max(0.15, rawAxialGap)

  const externalShaftAboveBoss = clamp(cavHeight * 0.16, cavHeight < 5 ? 0.6 : 2.5, 7.0)
  const nutHeight = clamp(bossHeight * 0.55, cavHeight < 5 ? 0.35 : 0.9, 2.2)
  const headHeight = clamp(lidThick * 0.65, cavHeight < 5 ? 0.4 : 1.2, 2.8)
  const screwPal = resolveScrewPalette(unit.screw_material)

  if (screwDepth > 0.005) {
    if (inverted) {
      // Bottom-mounted upward tuning screw: rises from underside of floor (z <= 0) through floor up to zFloorTop + screwDepth
      const zFloorOuterBot = zFloorTop - floorThick
      const floorBossH = clamp(floorThick * 0.55, cavHeight < 5 ? 0.4 : 1.0, 2.2)
      const zScrewHeadTop =
        zFloorOuterBot -
        floorBossH -
        Math.max(0.4, externalShaftAboveBoss * 0.65 - Math.min(screwDepth, cavHeight * 0.45) * 0.16)
      const screwTotalShaftLen = Math.max(0.5, zScrewTip - zScrewHeadTop)

      addCadPart(
        ctx,
        makeExtrudedFullAnnulusZUp(
          rScrewClear,
          bossRadius,
          floorBossH,
          cx,
          cy,
          zFloorOuterBot - floorBossH,
          40,
        ),
        {
          color: palette.housingColor,
          metalness: palette.metalness,
          roughness: palette.roughness,
        },
      )

      addCadPart(
        ctx,
        makeVerticalCylinder(
          rScrew,
          rScrew,
          screwTotalShaftLen,
          cx,
          cy,
          zScrewHeadTop + screwTotalShaftLen * 0.5,
          40,
        ),
        {
          color: screwPal.shaftColor,
          metalness: screwPal.metalness,
          roughness: screwPal.roughness,
          edgeColor: screwPal.edgeColor,
        },
      )

      // Hex locknut on the underside of the floor
      addCadPart(
        ctx,
        makeVerticalCylinder(
          rScrew * 1.65,
          rScrew * 1.65,
          nutHeight,
          cx,
          cy,
          zFloorOuterBot - floorBossH - nutHeight * 0.5,
          6,
        ),
        {
          color: screwPal.nutColor,
          metalness: Math.max(0.8, screwPal.metalness - 0.04),
          roughness: Math.min(0.35, screwPal.roughness + 0.06),
        },
      )

      addCadPart(
        ctx,
        makeVerticalCylinder(
          rScrew * 1.45,
          rScrew * 1.45,
          headHeight,
          cx,
          cy,
          zScrewHeadTop - headHeight * 0.5,
          28,
        ),
        {
          color: screwPal.headColor,
          metalness: screwPal.metalness,
          roughness: Math.max(0.14, screwPal.roughness - 0.01),
        },
      )
    } else {
      const zScrewHeadBot =
        zLidTop + bossHeight + Math.max(0.4, externalShaftAboveBoss - Math.min(screwDepth, cavHeight * 0.45) * 0.22)
      const screwTotalShaftLen = Math.max(0.5, zScrewHeadBot - zScrewTip)

      addCadPart(
        ctx,
        makeVerticalCylinder(
          rScrew,
          rScrew,
          screwTotalShaftLen,
          cx,
          cy,
          zScrewTip + screwTotalShaftLen * 0.5,
          40,
        ),
        {
          color: screwPal.shaftColor,
          metalness: screwPal.metalness,
          roughness: screwPal.roughness,
          edgeColor: screwPal.edgeColor,
        },
      )

      addCadPart(
        ctx,
        makeVerticalCylinder(
          rScrew * 1.65,
          rScrew * 1.65,
          nutHeight,
          cx,
          cy,
          zLidTop + bossHeight + nutHeight * 0.5,
          6,
        ),
        {
          color: screwPal.nutColor,
          metalness: Math.max(0.8, screwPal.metalness - 0.04),
          roughness: Math.min(0.35, screwPal.roughness + 0.06),
        },
      )

      addCadPart(
        ctx,
        makeVerticalCylinder(
          rScrew * 1.45,
          rScrew * 1.45,
          headHeight,
          cx,
          cy,
          zScrewHeadBot + headHeight * 0.5,
          28,
        ),
        {
          color: screwPal.headColor,
          metalness: screwPal.metalness,
          roughness: Math.max(0.14, screwPal.roughness - 0.01),
        },
      )
    }
  }

  // Standing-wave Capacitive E-field & Base Inductive H-field overlays
  const ePhase = inverted ? Math.PI : 0
  const minTipClr = isMmW ? Math.min(0.15, cavHeight * 0.03) : 0.15
  const minOverlapE = isMmW ? Math.min(0.25, cavHeight * 0.05) : 0.25
  const minAxialGapE = isMmW ? Math.min(0.2, cavHeight * 0.03) : 0.2
  const refGapNum = isMmW ? Math.min(2.4, cavHeight * 0.12) : 2.4
  const refGapFloor = isMmW ? Math.min(0.35, cavHeight * 0.04) : 0.35
  if (inverted) {
    if (postStyle === 'hollow_post' && zScrewTip > zPostOpenTip) {
      const zBoreCeiling = zLidBot - solidBaseHeight
      const clampedTip = Math.min(zBoreCeiling - minTipClr, zScrewTip)
      const overlapLen = Math.max(minOverlapE, clampedTip - zPostOpenTip)
      const zOverlapMid = zPostOpenTip + overlapLen * 0.5
      const boreSleeve = makeExtrudedFullAnnulusZUp(
        rScrew * 1.04,
        rHollow * 0.96,
        overlapLen,
        0,
        0,
        -overlapLen * 0.5,
        40,
      )
      addFieldPart(ctx, boreSleeve, {
        color: '#fb7185',
        opacity: clamp(0.46 * fieldScale, 0.22, 0.62),
        phaseOffset: ePhase,
        pulseScale: [0.03, 0.03, 0.015],
        position: [cx, cy, zOverlapMid],
      })

      const crownHalo = new THREE.SphereGeometry(1, 32, 20)
      crownHalo.scale(rPost * 1.38, rPost * 1.38, Math.max(rPost * 0.65, overlapLen * 0.35))
      addFieldPart(ctx, crownHalo, {
        color: '#f59e0b',
        opacity: clamp(0.24 * fieldScale, 0.14, 0.36),
        phaseOffset: ePhase,
        pulseScale: [0.045, 0.045, 0.03],
        position: [cx, cy, zPostOpenTip],
      })
    } else {
      const axialGap = Math.max(minAxialGapE, zPostOpenTip - zScrewTip)
      const zGapMid = 0.5 * (zPostOpenTip + zScrewTip)
      const gapCompression = clamp(refGapNum / Math.max(refGapFloor, axialGap), 0.72, 1.38) * fieldScale

      const coreEGeom = makeVerticalCylinder(
        rCapTop * 0.92,
        rScrew * 1.25,
        Math.max(minAxialGapE, axialGap * 0.96),
        0,
        0,
        0,
        40,
      )
      addFieldPart(ctx, coreEGeom, {
        color: '#fb7185',
        opacity: clamp(0.46 * gapCompression, 0.28, 0.68),
        phaseOffset: ePhase,
        pulseScale: [0.045, 0.045, 0.02],
        position: [cx, cy, zGapMid],
      })

      const midEllipsoid = new THREE.SphereGeometry(1, 36, 24)
      midEllipsoid.scale(rCapTop * 1.35, rCapTop * 1.35, Math.max(axialGap * 0.95, rCapTop * 0.48))
      addFieldPart(ctx, midEllipsoid, {
        color: '#f59e0b',
        opacity: clamp(0.26 * gapCompression, 0.16, 0.42),
        phaseOffset: ePhase,
        pulseScale: [0.05, 0.05, 0.035],
        position: [cx, cy, zGapMid],
      })

      const outerCorona = new THREE.SphereGeometry(1, 32, 20)
      outerCorona.scale(rCapTop * 1.8, rCapTop * 1.8, Math.max(axialGap * 1.4, rCapTop * 0.75))
      addFieldPart(ctx, outerCorona, {
        color: '#fbbf24',
        opacity: 0.12 * fieldScale,
        phaseOffset: ePhase,
        pulseScale: [0.06, 0.06, 0.04],
        position: [cx, cy, zGapMid],
      })
    }
  } else if (postStyle === 'hollow_post' && zScrewTip < zPostTop) {
    const zBoreFloor = zFloorTop + solidBaseHeight
    const clampedTip = Math.max(zBoreFloor + minTipClr, zScrewTip)
    const overlapLen = Math.max(minOverlapE, zPostTop - clampedTip)
    const zOverlapMid = clampedTip + overlapLen * 0.5
    const boreSleeve = makeExtrudedFullAnnulusZUp(
      rScrew * 1.04,
      rHollow * 0.96,
      overlapLen,
      0,
      0,
      -overlapLen * 0.5,
      40,
    )
    addFieldPart(ctx, boreSleeve, {
      color: '#fb7185',
      opacity: clamp(0.46 * fieldScale, 0.22, 0.62),
      phaseOffset: 0,
      pulseScale: [0.03, 0.03, 0.015],
      position: [cx, cy, zOverlapMid],
    })

    const crownHalo = new THREE.SphereGeometry(1, 32, 20)
    crownHalo.scale(rPost * 1.38, rPost * 1.38, Math.max(rPost * 0.65, overlapLen * 0.35))
    addFieldPart(ctx, crownHalo, {
      color: '#f59e0b',
      opacity: clamp(0.24 * fieldScale, 0.14, 0.36),
      phaseOffset: 0,
      pulseScale: [0.045, 0.045, 0.03],
      position: [cx, cy, zPostTop],
    })
  } else {
    const axialGap = Math.max(minAxialGapE, zScrewTip - zPostTop)
    const zGapMid = 0.5 * (zPostTop + zScrewTip)
    const gapCompression = clamp(refGapNum / Math.max(refGapFloor, axialGap), 0.72, 1.38) * fieldScale

    const coreEGeom = makeVerticalCylinder(
      rScrew * 1.25,
      rCapTop * 0.92,
      Math.max(minAxialGapE, axialGap * 0.96),
      0,
      0,
      0,
      40,
    )
    addFieldPart(ctx, coreEGeom, {
      color: '#fb7185',
      opacity: clamp(0.46 * gapCompression, 0.28, 0.68),
      phaseOffset: 0,
      pulseScale: [0.045, 0.045, 0.02],
      position: [cx, cy, zGapMid],
    })

    const midEllipsoid = new THREE.SphereGeometry(1, 36, 24)
    midEllipsoid.scale(rCapTop * 1.35, rCapTop * 1.35, Math.max(axialGap * 0.95, rCapTop * 0.48))
    addFieldPart(ctx, midEllipsoid, {
      color: '#f59e0b',
      opacity: clamp(0.26 * gapCompression, 0.16, 0.42),
      phaseOffset: 0,
      pulseScale: [0.05, 0.05, 0.035],
      position: [cx, cy, zGapMid],
    })

    const outerCorona = new THREE.SphereGeometry(1, 32, 20)
    outerCorona.scale(rCapTop * 1.8, rCapTop * 1.8, Math.max(axialGap * 1.4, rCapTop * 0.75))
    addFieldPart(ctx, outerCorona, {
      color: '#fbbf24',
      opacity: 0.12 * fieldScale,
      phaseOffset: 0,
      pulseScale: [0.06, 0.06, 0.04],
      position: [cx, cy, zGapMid],
    })
  }

  if (includeBaseHField) {
    const hLevels = [
      { zFrac: 0.1, rFrac: 0.34, tube: 0.075, opacity: 0.44, color: '#22d3ee' },
      { zFrac: 0.24, rFrac: 0.42, tube: 0.065, opacity: 0.32, color: '#06b6d4' },
      { zFrac: 0.4, rFrac: 0.5, tube: 0.055, opacity: 0.2, color: '#38bdf8' },
      { zFrac: 0.14, rFrac: 0.64, tube: 0.05, opacity: 0.22, color: '#0ea5e9' },
    ]
    const minTubeR = isMmW ? Math.min(0.18, Math.max(0.012, (rBore - rPost) * 0.045)) : 0.18
    for (const hSpec of hLevels) {
      const rLoop = rPost + (rBore - rPost) * hSpec.rFrac
      const rTube = Math.max(minTubeR, (rBore - rPost) * hSpec.tube)
      const torus = new THREE.TorusGeometry(rLoop, rTube, 18, 56)
      addFieldPart(ctx, torus, {
        color: hSpec.color,
        opacity: hSpec.opacity * fieldScale,
        phaseOffset: Math.PI * 0.5,
        pulseScale: [0.035, 0.035, 0.035],
        position: [
          cx,
          cy,
          inverted ? zLidBot - rodLen * hSpec.zFrac : zFloorTop + rodLen * hSpec.zFrac,
        ],
      })
    }
  }

  const radiusAtZ = (z: number): number => {
    if (
      postStyle === 'top_hat_disk' ||
      postStyle === 'stepped_sir' ||
      (postStyle === 't_shaped_sir' &&
        unit.kind === 'coaxial' &&
        unit.tap_style !== undefined &&
        (unit.port_face ?? 'side_wall') === 'side_wall')
    ) {
      if (inverted ? z <= zStepOrDiskBot + 0.2 : z >= zStepOrDiskBot - 0.2) {
        return rCapTop
      }
    }
    return rPost
  }

  return {
    isSquarePost,
    hasScrew: screwDepth > 0.005,
    rPostBase: rPost,
    rCapTop,
    rScrew,
    rScrewClear,
    bossRadius,
    bossHeight,
    zPostTop: zPostOpenTip,
    zScrewTip,
    liveGap,
    radiusAtZ,
  }
}

/**
 * Renders external SMA bulkhead hardware on +X wall (rotated +90° to +Y wall when isEndWall) or bottom floor (Z=0).
 */
/**
 * Renders external SMA bulkhead + sintered 50-ohm glass bead (or PTFE) + Kovar/gold welding sleeve
 * on +X wall (rotated +90° to +Y wall when isEndWall) or bottom floor (Z=0).
 */
