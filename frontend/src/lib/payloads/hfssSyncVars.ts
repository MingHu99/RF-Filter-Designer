/**
 * Pure HFSS COM variable map builder for in-place coaxial cavity design synchronization
 * (supports both full models and half-symmetry even/odd models).
 */

import type { CavityDesignConfig } from '../../store/useFilterStore'
import { resolveEffectiveTopDielectricDims } from './coaxDielectric'

export interface BuildHfssComVariablesInput {
  geomPayload: Record<string, unknown>
  cavityConfig: CavityDesignConfig
  isOpenChannel: boolean
  effectivePostSpacings: number[]
  isHalfTarget: boolean
}

export function buildHfssComVariables(input: BuildHfssComVariablesInput): Record<string, string> {
  const { geomPayload, cavityConfig, isOpenChannel, effectivePostSpacings, isHalfTarget } = input
  const rodLens = (geomPayload.rod_lengths_mm as number[] | undefined) ?? []
  const screwDepths = (geomPayload.tuning_screw_depths_mm as number[] | undefined) ?? []
  const irisWidths = (geomPayload.iris_widths_mm as number[] | undefined) ?? []
  const tapHs = (geomPayload.tap_heights_mm as number[] | undefined) ?? []
  const portHs = (geomPayload.port_heights_mm as number[] | undefined) ?? []
  const cavW = Number(geomPayload.cavity_width_mm ?? cavityConfig.cavityWidthMm)
  const cavH = Number(geomPayload.cavity_height_mm ?? cavityConfig.cavityHeightMm)
  const rodD = Number(geomPayload.rod_diameter_mm ?? cavityConfig.rodDiameterMm)
  const irisT = Number(geomPayload.iris_thickness_mm ?? cavityConfig.irisThicknessMm)
  const screwDGlobal = Number(
    geomPayload.tuning_screw_diameter_mm ?? cavityConfig.tuningScrewDiameterMm,
  )
  const hatD = Number(geomPayload.top_hat_diameter_mm ?? cavityConfig.topHatDiameterMm)
  const hatT = Number(geomPayload.top_hat_thickness_mm ?? cavityConfig.topHatThicknessMm)
  const boreD = Number(geomPayload.hollow_bore_diameter_mm ?? cavityConfig.hollowBoreDiameterMm)
  const boreDepth = Number(geomPayload.hollow_bore_depth_mm ?? cavityConfig.hollowBoreDepthMm)
  const irisScrewD = Number(
    geomPayload.iris_coupling_screw_depth_mm ?? cavityConfig.irisCouplingScrewDepthMm,
  )

  const vars: Record<string, string> = {
    cav_w: `${cavW.toFixed(4)}mm`,
    cav_h: `${cavH.toFixed(4)}mm`,
    rod_d: `${rodD.toFixed(4)}mm`,
    screw_d: `${screwDGlobal.toFixed(4)}mm`,
    hat_d: `${hatD.toFixed(4)}mm`,
    hat_t: `${hatT.toFixed(4)}mm`,
  }
  if (!isOpenChannel && Number.isFinite(irisT) && irisT > 0.05) {
    vars.iris_t = `${irisT.toFixed(4)}mm`
  }
  if (cavityConfig.postStyle === 'hollow_post') {
    vars.bore_d = `${boreD.toFixed(4)}mm`
    vars.bore_depth = `${boreDepth.toFixed(4)}mm`
  }
  if (irisScrewD > 0.05) {
    vars.iris_screw_d = `${irisScrewD.toFixed(4)}mm`
  }
  const topDielEnabled = Boolean(geomPayload.top_diel_enabled ?? cavityConfig.topDielEnabled)
  if (
    topDielEnabled &&
    cavityConfig.postStyle === 'straight_rod' &&
    cavityConfig.postCrossSection === 'circular'
  ) {
    const cavW = Number(geomPayload.cavity_width_mm ?? cavityConfig.cavityWidthMm)
    const maxRodLen =
      rodLens.length > 0
        ? Math.max(...rodLens.map((v) => Number(v) || 0))
        : cavityConfig.rodLengthMm
    const screwDiamsRaw = geomPayload.tuning_screw_diameters_mm as number[] | undefined
    const maxScrewD =
      Array.isArray(screwDiamsRaw) && screwDiamsRaw.length > 0
        ? Math.max(...screwDiamsRaw.map((v) => Number(v) || 0))
        : Number(geomPayload.tuning_screw_diameter_mm ?? cavityConfig.tuningScrewDiameterMm)
    const maxScrewDepth =
      screwDepths.length > 0
        ? Math.max(...screwDepths.map((v) => Number(v) || 0))
        : cavityConfig.tuningScrewDepthMm
    const rawOd =
      typeof geomPayload.top_diel_od_mm === 'number' && Number.isFinite(geomPayload.top_diel_od_mm)
        ? geomPayload.top_diel_od_mm
        : cavityConfig.topDielOdMm
    const rawId =
      typeof geomPayload.top_diel_id_mm === 'number' && Number.isFinite(geomPayload.top_diel_id_mm)
        ? geomPayload.top_diel_id_mm
        : cavityConfig.topDielIdMm
    const rawT =
      typeof geomPayload.top_diel_thickness_mm === 'number' &&
      Number.isFinite(geomPayload.top_diel_thickness_mm)
        ? geomPayload.top_diel_thickness_mm
        : cavityConfig.topDielThicknessMm
    const eff = resolveEffectiveTopDielectricDims({
      cfg: {
        ...cavityConfig,
        topDielEnabled: true,
        topDielOdMm: rawOd ?? null,
        topDielIdMm: rawId ?? null,
        topDielThicknessMm: rawT ?? 1.5,
      },
      cavityWidthMm: cavW,
      cavityHeightMm: cavH,
      rodDiameterMm: rodD,
      rodLengthMm: maxRodLen,
      tuningScrewDiameterMm: maxScrewD,
      tuningScrewDepthMm: maxScrewDepth,
    })
    if (Number.isFinite(eff.odMm) && eff.odMm > 0.2) {
      vars.top_diel_od = `${eff.odMm.toFixed(4)}mm`
    }
    if (Number.isFinite(eff.thicknessMm) && eff.thicknessMm > 0.02) {
      vars.top_diel_t = `${eff.thicknessMm.toFixed(4)}mm`
    }
    // Only sync non-zero inner bore ID (> 0.05mm) to avoid zero-radius ACIS cylinder error on solid disks
    if (Number.isFinite(eff.idMm) && eff.idMm > 0.05) {
      vars.top_diel_id = `${eff.idMm.toFixed(4)}mm`
    }
  }

  const nOrder = rodLens.length
  const halfCount = isHalfTarget ? Math.ceil(nOrder / 2) : nOrder
  const halfIrisCount = isHalfTarget ? Math.floor(nOrder / 2) : irisWidths.length

  for (let i = 0; i < halfCount; i += 1) {
    const vRod = isHalfTarget
      ? 0.5 * (Number(rodLens[i]) + Number(rodLens[nOrder - 1 - i] ?? rodLens[i]))
      : Number(rodLens[i])
    vars[`rod_L${i + 1}`] = `${vRod.toFixed(4)}mm`
  }
  const screwDiamsRaw = geomPayload.tuning_screw_diameters_mm as number[] | undefined
  for (let i = 0; i < Math.min(halfCount, screwDepths.length); i += 1) {
    const vSd = isHalfTarget
      ? 0.5 * (Number(screwDepths[i]) + Number(screwDepths[nOrder - 1 - i] ?? screwDepths[i]))
      : Number(screwDepths[i])
    vars[`screw_depth_${i + 1}`] = `${vSd.toFixed(4)}mm`
    const dThis = Number(
      screwDiamsRaw?.[i] ?? cavityConfig.tuningScrewDiametersByCavity?.[i + 1] ?? screwDGlobal,
    )
    const dMir = Number(
      screwDiamsRaw?.[nOrder - 1 - i] ??
        cavityConfig.tuningScrewDiametersByCavity?.[nOrder - i] ??
        dThis,
    )
    const vDiam = isHalfTarget ? 0.5 * (dThis + dMir) : dThis
    if (Number.isFinite(vDiam) && vDiam > 0.2) {
      vars[`screw_d_${i + 1}`] = `${vDiam.toFixed(4)}mm`
    }
  }

  const crossIrisList = (geomPayload.cross_iris as [number, number, number][] | undefined) ?? []
  const crossPenList =
    (geomPayload.cross_probe_pens_mm as [number, number, number][] | undefined) ?? []
  const negPairsRaw = (geomPayload.negative_cross_pairs as [number, number][] | undefined) ?? []
  const negPairSet = new Set<string>(
    negPairsRaw.map(([a, b]) => `${Math.min(Number(a), Number(b))}-${Math.max(Number(a), Number(b))}`),
  )

  // Detect Box / Extended Box (2xM) and staggered 3-row Cul-de-Sac layouts directly from payload
  const isBoxGrid = (() => {
    if (isOpenChannel || nOrder < 4 || nOrder % 2 !== 0 || crossIrisList.length === 0) return false
    const nCols = Math.floor(nOrder / 2)
    for (let c = 0; c < nCols - 1; c += 1) {
      if (Number(irisWidths[2 * c + 1] ?? 0) > 1e-5) return false
    }
    return crossIrisList.every(([ci, cj]) => Math.abs(Number(cj) - Number(ci)) === 2)
  })()

  const isCulDeSac = (() => {
    if (isOpenChannel || isBoxGrid || nOrder < 4 || nOrder % 2 !== 0) return false
    const mid = Math.floor(nOrder / 2)
    if (Number(irisWidths[mid - 1] ?? 0) > 1e-5) return false
    const cL = mid - 2
    const pT = mid - 1
    const pB = mid
    const cR = mid + 1
    const allowed = new Set<string>([
      `${cL}-${pT}`,
      `${cL}-${pB}`,
      `${cL}-${cR}`,
      `${pT}-${cR}`,
      `${pB}-${cR}`,
    ])
    for (let k = 0; k < cL; k += 1) allowed.add(`${k}-${k + 1}`)
    for (let k = cR; k < nOrder - 1; k += 1) allowed.add(`${k}-${k + 1}`)
    let hasPocketCross = false
    for (let k = 0; k < irisWidths.length; k += 1) {
      if (Number(irisWidths[k] ?? 0) > 1e-5 && !allowed.has(`${k}-${k + 1}`)) return false
    }
    for (const [ci, cj, cw] of crossIrisList) {
      if (Number(cw) <= 1e-5) continue
      const lo = Math.min(Number(ci), Number(cj))
      const hi = Math.max(Number(ci), Number(cj))
      const key = `${lo}-${hi}`
      if (!allowed.has(key)) return false
      if (key === `${cL}-${pB}` || key === `${pT}-${cR}`) hasPocketCross = true
    }
    return hasPocketCross
  })()

  const isCascadedTriplet = (() => {
    if (isOpenChannel || isBoxGrid || isCulDeSac || nOrder < 3 || crossIrisList.length === 0) {
      return false
    }
    const activeCross = crossIrisList.filter(([, , cw]) => Number(cw) > 1e-5)
    if (activeCross.length === 0) return false
    if (!activeCross.every(([ci, cj]) => Math.abs(Number(cj) - Number(ci)) === 2)) return false
    const apexList = Array.from(
      new Set(activeCross.map(([ci, cj]) => Math.min(Number(ci), Number(cj)) + 1)),
    ).sort((a, b) => a - b)
    for (const m of apexList) {
      if (m < 1 || m > nOrder - 2) return false
      if (Number(irisWidths[m - 1] ?? 0) <= 1e-5 || Number(irisWidths[m] ?? 0) <= 1e-5) return false
    }
    for (let k = 0; k < apexList.length - 1; k += 1) {
      if (apexList[k + 1] - apexList[k] < 2) return false
    }
    return true
  })()

  const useOrthoNegativeProbe =
    (isBoxGrid || isCulDeSac || isCascadedTriplet) &&
    geomPayload.cross_coupling_style === 'capacitive_probe'

  if (isOpenChannel) {
    const spacings = (geomPayload.post_spacings_mm as number[] | undefined) ?? effectivePostSpacings
    const nPitchSync = isHalfTarget ? Math.floor(nOrder / 2) : Math.min(nOrder - 1, spacings.length)
    for (let i = 0; i < Math.min(nPitchSync, spacings.length); i += 1) {
      const mIdx = nOrder - 2 - i
      const vSp =
        isHalfTarget && mIdx !== i && mIdx >= 0 && mIdx < spacings.length
          ? 0.5 * (Number(spacings[i]) + Number(spacings[mIdx]))
          : Number(spacings[i])
      vars[`pitch_${i + 1}_${i + 2}`] = `${vSp.toFixed(4)}mm`
    }
    const endClrs = (geomPayload.end_wall_clearances_mm as [number, number] | undefined) ?? [
      cavityConfig.endWallClearanceMm ?? 0.5 * cavityConfig.cavityWidthMm,
      cavityConfig.endWallClearanceMm ?? 0.5 * cavityConfig.cavityWidthMm,
    ]
    vars.s_end_in = `${Number(endClrs[0]).toFixed(4)}mm`
    if (!isHalfTarget) {
      vars.s_end_out = `${Number(endClrs[1]).toFixed(4)}mm`
    }
  } else {
    for (let i = 0; i < Math.min(halfIrisCount, irisWidths.length); i += 1) {
      const mIdx = nOrder - 2 - i
      const vIw =
        isHalfTarget && mIdx !== i && mIdx >= 0 && mIdx < irisWidths.length
          ? 0.5 * (Number(irisWidths[i]) + Number(irisWidths[mIdx]))
          : Number(irisWidths[i])
      // Skip closed walls (M[i+1, i+2] == 0) and negative orthogonal rungs implemented as capacitive probes
      if (!Number.isFinite(vIw) || vIw <= 1e-5) continue
      if (useOrthoNegativeProbe && negPairSet.has(`${i}-${i + 1}`)) continue
      vars[`iris_w_${i + 1}_${i + 2}`] = `${vIw.toFixed(4)}mm`
    }
    const irisScrewDepths = (geomPayload.iris_screw_depths_mm as number[] | undefined) ?? []
    const irisScrewDiams = (geomPayload.iris_screw_diameters_mm as number[] | undefined) ?? []
    const defIrisScrewD = Number(
      geomPayload.iris_screw_diameter_mm ?? cavityConfig.irisScrewDiameterMm ?? screwDGlobal,
    )
    for (let i = 0; i < Math.min(halfIrisCount, irisScrewDepths.length); i += 1) {
      const mIdx = nOrder - 2 - i
      const vIw =
        isHalfTarget && mIdx !== i && mIdx >= 0 && mIdx < irisWidths.length
          ? 0.5 * (Number(irisWidths[i]) + Number(irisWidths[mIdx]))
          : Number(irisWidths[i])
      if (!Number.isFinite(vIw) || vIw <= 1e-5) continue
      if (useOrthoNegativeProbe && negPairSet.has(`${i}-${i + 1}`)) continue
      const depth =
        isHalfTarget && mIdx !== i && mIdx >= 0 && mIdx < irisScrewDepths.length
          ? 0.5 * (Number(irisScrewDepths[i]) + Number(irisScrewDepths[mIdx]))
          : Number(irisScrewDepths[i])
      vars[`iris_screw_${i + 1}_${i + 2}`] = `${depth.toFixed(4)}mm`
      const dThis = Number(
        irisScrewDiams[i] ??
          cavityConfig.irisScrewDiametersByPair?.[`${i + 1}-${i + 2}`] ??
          defIrisScrewD,
      )
      const dMir =
        isHalfTarget && mIdx !== i && mIdx >= 0
          ? Number(
              irisScrewDiams[mIdx] ??
                cavityConfig.irisScrewDiametersByPair?.[`${mIdx + 1}-${mIdx + 2}`] ??
                dThis,
            )
          : dThis
      const vIrisD = isHalfTarget ? 0.5 * (dThis + dMir) : dThis
      if (Number.isFinite(vIrisD) && vIrisD > 0.2) {
        vars[`iris_screw_d_${i + 1}_${i + 2}`] = `${vIrisD.toFixed(4)}mm`
      }
    }
  }

  if (geomPayload.cross_coupling_style === 'capacitive_probe') {
    if (isBoxGrid || isCulDeSac) {
      // Positive orthogonal cross walls are open iris windows (cross_w_*); negative walls are capacitive probes (cross_pen_*).
      crossIrisList.forEach(([ci, cj, cw]) => {
        const lo = Math.min(Number(ci), Number(cj))
        const hi = Math.max(Number(ci), Number(cj))
        const val = Number(cw)
        if (!negPairSet.has(`${lo}-${hi}`) && Number.isFinite(val) && val > 0.2) {
          vars[`cross_w_${lo + 1}_${hi + 1}`] = `${val.toFixed(4)}mm`
        }
      })
      crossPenList.forEach(([ci, cj, penVal]) => {
        const lo = Math.min(Number(ci), Number(cj))
        const hi = Math.max(Number(ci), Number(cj))
        const val = Number(penVal)
        if (negPairSet.has(`${lo}-${hi}`) && Number.isFinite(val) && val > 0.2) {
          vars[`cross_pen_${lo + 1}_${hi + 1}`] = `${val.toFixed(4)}mm`
        }
      })
    } else {
      crossPenList.forEach(([ci, cj, penVal]) => {
        const val = Number(penVal)
        if (Number.isFinite(val) && val > 0.2) {
          const lo = Math.min(ci, cj)
          const hi = Math.max(ci, cj)
          vars[`cross_pen_${lo + 1}_${hi + 1}`] = `${val.toFixed(4)}mm`
        }
      })
    }
  } else {
    crossIrisList.forEach(([ci, cj, cw]) => {
      const val = Number(cw)
      if (Number.isFinite(val) && val > 0.2) {
        const lo = Math.min(Number(ci), Number(cj))
        const hi = Math.max(Number(ci), Number(cj))
        vars[`cross_w_${lo + 1}_${hi + 1}`] = `${val.toFixed(4)}mm`
      }
    })
  }

  const invertedSet = new Set<number>()
  if (geomPayload.cross_coupling_style === 'interdigital_inline') {
    for (let k = 1; k < nOrder; k += 2) invertedSet.add(k)
  } else if (geomPayload.cross_coupling_style === 'reversed_post') {
    const portNodes = new Set<number>([0, nOrder - 1])
    crossIrisList.forEach(([ci, cj]) => {
      const lo = Math.min(Number(ci), Number(cj))
      const hi = Math.max(Number(ci), Number(cj))
      if ((isBoxGrid || isCulDeSac) && !negPairSet.has(`${lo}-${hi}`)) return
      if (!portNodes.has(hi)) invertedSet.add(hi)
      else if (!portNodes.has(lo)) invertedSet.add(lo)
      else invertedSet.add(hi)
    })
  }

  const clampVal = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))
  const tapZMin = cavH < 5 ? 0.1 : 0.25
  const tapTopClr = cavH < 5 ? 0.08 : 0.12
  const portZMin = cavH < 5 ? 0.15 : 0.5
  if (tapHs.length >= 2) {
    const rl0 = Number(rodLens[0] ?? cavH * 0.7)
    const rlN = Number(rodLens[rodLens.length - 1] ?? cavH * 0.7)
    const effTapIn = invertedSet.has(0)
      ? clampVal(cavH - Number(tapHs[0]), Math.max(tapZMin, cavH - rl0 + tapTopClr), cavH - tapZMin)
      : clampVal(Number(tapHs[0]), tapZMin, Math.max(tapZMin, rl0 - tapTopClr))
    const effTapOut = invertedSet.has(rodLens.length - 1)
      ? clampVal(cavH - Number(tapHs[1]), Math.max(tapZMin, cavH - rlN + tapTopClr), cavH - tapZMin)
      : clampVal(Number(tapHs[1]), tapZMin, Math.max(tapZMin, rlN - tapTopClr))
    if (isHalfTarget) {
      vars.tap_h_in = `${(0.5 * (effTapIn + effTapOut)).toFixed(4)}mm`
    } else {
      vars.tap_h_in = `${effTapIn.toFixed(4)}mm`
      vars.tap_h_out = `${effTapOut.toFixed(4)}mm`
    }
  }
  if (portHs.length >= 2) {
    const pIn = clampVal(Number(portHs[0]), portZMin, cavH - portZMin)
    const pOut = clampVal(Number(portHs[1]), portZMin, cavH - portZMin)
    if (isHalfTarget) {
      vars.port_h_in = `${(0.5 * (pIn + pOut)).toFixed(4)}mm`
    } else {
      vars.port_h_in = `${pIn.toFixed(4)}mm`
      vars.port_h_out = `${pOut.toFixed(4)}mm`
    }
  }

  return vars
}
