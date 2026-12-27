import {
  buildCircularWaveguidePayload,
  buildRectangularWaveguidePayload,
} from '../../lib/payloads/planarAndWaveguidePayload'
import type { CavityDesignConfig, FilterSpec } from '../../store/filterStore/types'
import type { ResonatorUnit3DSpec, ResonatorUnitKind } from '../ResonatorUnit3DViewer'
import {
  C0_MM_MHZ,
  type DimMode,
  type LpfFilterKind,
  type MicrostripFilterKind,
  type WaveguideModeOption,
} from './dimensionLabels'

export interface BuildDimensionRunRequestInput {
  mode: DimMode
  microstripKind: MicrostripFilterKind
  lpfKind: LpfFilterKind
  wgMode: WaveguideModeOption
  spec: FilterSpec
  matrix: number[][] | null
  cavityConfig: CavityDesignConfig
  er: number
  heightMm: number
  lpfCutoffMhz: number
}

export function buildDimensionRunRequest({
  mode,
  microstripKind,
  lpfKind,
  wgMode,
  spec: curSpec,
  matrix: mat,
  cavityConfig,
  er,
  heightMm,
  lpfCutoffMhz,
}: BuildDimensionRunRequestInput): { url: string; body: Record<string, unknown> } {
  if (mode === 'microstrip') {
    if (!mat) throw new Error('请先综合生成耦合矩阵')
    if (microstripKind === 'microstrip_coupled_line') {
      return {
        url: '/api/v1/dimension/microstrip',
        body: {
          matrix: mat,
          center_freq_mhz: curSpec.center_freq_mhz,
          bandwidth_mhz: curSpec.bandwidth_mhz,
          er,
          height_mm: heightMm,
          feed_mode: cavityConfig.microstripFeedMode,
          min_gap_mm: cavityConfig.pcbMinGapMm,
        },
      }
    }
    return {
      url: '/api/v1/dimension/planar',
      body: {
        matrix: mat,
        filter_kind: microstripKind,
        center_freq_mhz: curSpec.center_freq_mhz,
        bandwidth_mhz: curSpec.bandwidth_mhz,
        substrate_preset: cavityConfig.substratePreset,
        er,
        height_mm: heightMm,
        z0_ohm: cavityConfig.z0Ohm,
        process_tier: cavityConfig.pcbProcessTier,
        feed_mode: cavityConfig.microstripFeedMode,
        min_gap_mm: cavityConfig.pcbMinGapMm,
        stub_ind_z_ohm: cavityConfig.stubIndZOhm,
        stub_cap_z_ohm: cavityConfig.stubCapZOhm,
      },
    }
  }

  if (mode === 'lpf') {
    if (lpfKind === 'microstrip_stepped_lpf') {
      return {
        url: '/api/v1/dimension/lpf',
        body: {
          order: Math.max(2, Math.min(16, curSpec.order)),
          cutoff_freq_mhz: Math.max(10, lpfCutoffMhz),
          return_loss_db: curSpec.return_loss_db,
          er,
          height_mm: heightMm,
          z_high_ohm: cavityConfig.lpfZHighOhm,
          z_low_ohm: cavityConfig.lpfZLowOhm,
          min_gap_mm: cavityConfig.pcbMinGapMm,
        },
      }
    }
    return {
      url: '/api/v1/dimension/planar',
      body: {
        matrix: null,
        order: Math.max(2, Math.min(16, curSpec.order)),
        filter_kind: lpfKind,
        center_freq_mhz: Math.max(10, lpfCutoffMhz),
        bandwidth_mhz: Math.max(10, lpfCutoffMhz * 0.2),
        return_loss_db: curSpec.return_loss_db,
        substrate_preset: cavityConfig.substratePreset,
        er,
        tan_d: cavityConfig.substrateTanD,
        height_mm: heightMm,
        copper_thickness_mm: cavityConfig.copperThicknessMm,
        roughness_rq_um: cavityConfig.roughnessRqUm,
        z0_ohm: cavityConfig.z0Ohm,
        shield_enabled: cavityConfig.shieldEnabled,
        shield_air_height_mm: cavityConfig.shieldAirHeightMm,
        process_tier: cavityConfig.pcbProcessTier,
        min_gap_mm: cavityConfig.pcbMinGapMm,
        lpf_z_high_ohm: cavityConfig.lpfZHighOhm,
        lpf_z_low_ohm: cavityConfig.lpfZLowOhm,
        radial_angle_deg: cavityConfig.radialAngleDeg,
        radial_butterfly: cavityConfig.radialButterfly,
        spiral_shape: cavityConfig.spiralShape,
        ...(cavityConfig.planarRejectionGoals?.length
          ? {
              rejection_goals: cavityConfig.planarRejectionGoals.map((g) => ({
                freq_mhz: g.freqMhz,
                freq_end_mhz: g.freqEndMhz && g.freqEndMhz > g.freqMhz ? g.freqEndMhz : null,
                min_rejection_db: g.minRejectionDb,
              })),
            }
          : {}),
      },
    }
  }

  if (wgMode === 'circular') {
    return {
      url: '/api/v1/dimension/waveguide',
      body: buildCircularWaveguidePayload(curSpec, mat, cavityConfig),
    }
  }

  return {
    url: '/api/v1/dimension/waveguide-iris',
    body: buildRectangularWaveguidePayload(curSpec, mat, cavityConfig),
  }
}

export function normalizeDimensionResponse(data: Record<string, unknown>): Record<string, unknown> {
  if (Array.isArray(data.iris_widths_mm)) {
    const lengths = data.cavity_lengths_mm as number[]
    const inverters = data.k_inverters as number[]
    data.irises = data.iris_widths_mm.map((width, index) => ({
      index: index + 1,
      aperture_width_mm: width,
      cavity_length_mm: lengths[index] ?? null,
      k_over_z0: inverters[index],
    }))
  }
  return data
}

export interface DeriveUnitGeometryInput {
  mode: DimMode
  microstripKind: MicrostripFilterKind
  wgMode: WaveguideModeOption | 'siw'
  circDualMode: boolean
  currentResult: Record<string, unknown> | null
  siwViaDiameterMm: number | undefined
  siwViaPitchMm: number | undefined
  centerFreqMhz: number
  material: string
  er: number
  heightMm: number
  lpfCutoffMhz: number
  lengthDeltaMm: number
}

export function deriveUnitGeometryAndSimPayload({
  mode,
  microstripKind,
  wgMode,
  circDualMode,
  currentResult: result,
  siwViaDiameterMm,
  siwViaPitchMm,
  centerFreqMhz,
  material,
  er,
  heightMm,
  lpfCutoffMhz,
  lengthDeltaMm,
}: DeriveUnitGeometryInput): {
  maxScrewDepth: number
  unitBaseSpec: ResonatorUnit3DSpec
  unitSimPayload: Record<string, unknown>
} {
  const f0 = Math.max(centerFreqMhz || 2400, 50)

  if (mode === 'microstrip') {
    const resLengths =
      result && Array.isArray(result.resonator_lengths_mm)
        ? (result.resonator_lengths_mm as number[]).filter(
            (v) => typeof v === 'number' && Number.isFinite(v) && v > 0,
          )
        : []
    const coupGaps =
      result && Array.isArray(result.coupling_gaps_mm)
        ? (result.coupling_gaps_mm as number[]).filter(
            (v) => typeof v === 'number' && Number.isFinite(v) && v > 0,
          )
        : []
    const resWidth =
      result &&
      typeof result.resonator_width_mm === 'number' &&
      Number.isFinite(result.resonator_width_mm) &&
      result.resonator_width_mm > 0
        ? result.resonator_width_mm
        : undefined
    const secs =
      result && Array.isArray(result.sections)
        ? (result.sections as Array<Record<string, number>>)
        : []
    const midSec = secs[Math.floor(secs.length / 2)]
    const midResLen =
      resLengths.length > 0 ? resLengths[Math.floor(resLengths.length / 2)] : undefined
    const midGap =
      coupGaps.length > 0 ? coupGaps[Math.floor(coupGaps.length / 2)] : undefined
    const erEffApprox = 0.5 * (er + 1) + 0.5 * (er - 1) * 0.82
    const isQuarterWaveTopology =
      microstripKind === 'microstrip_coupled_line' ||
      microstripKind === 'microstrip_interdigital'
    const baseHalfWave =
      midResLen !== undefined
        ? Math.max(0.35, isQuarterWaveTopology ? midResLen * 2.0 : midResLen)
        : midSec
          ? Math.max(0.35, midSec.length_mm * 2.0)
          : Math.max(0.35, C0_MM_MHZ / (2 * f0 * Math.sqrt(erEffApprox)))
    const wMm =
      resWidth ??
      (midSec ? midSec.width_mm : Math.max(0.08, heightMm * (er > 6 ? 0.92 : 1.85)))
    const gMm =
      midGap ?? (midSec ? midSec.gap_mm : Math.max(0.05, heightMm * 0.28))
    const feedW =
      result && typeof result.feed_width_mm === 'number' ? result.feed_width_mm : wMm * 1.05
    const tunedLen = Math.max(0.35, baseHalfWave + lengthDeltaMm)

    return {
      maxScrewDepth: 2.0,
      unitBaseSpec: {
        kind: 'microstrip' as ResonatorUnitKind,
        material: 'copper',
        width_mm: wMm,
        gap_mm: gMm,
        length_mm: tunedLen,
        height_mm: heightMm,
        er,
        feed_width_mm: feedW,
      },
      unitSimPayload: {
        kind: 'microstrip',
        material: 'copper',
        er,
        width_mm: wMm,
        length_mm: tunedLen,
        height_mm: heightMm,
      },
    }
  }

  if (mode === 'lpf') {
    const fc = Math.max(10, lpfCutoffMhz)
    const secs =
      result && Array.isArray(result.sections)
        ? (result.sections as Array<Record<string, unknown>>)
        : result && Array.isArray(result.stages)
          ? (result.stages as Array<Record<string, unknown>>)
          : []
    const hiSec = secs.find((s) => s.role === 'inductor' || s.role === 'loop_inductor')
    const loSec = secs.find(
      (s) =>
        s.role === 'capacitor' || s.role === 'radial_capacitor' || s.role === 't_stub_capacitor',
    )
    const wHi = Number(hiSec?.width_mm ?? 0.45)
    const lHi = Math.max(1.0, Number(hiSec?.length_mm ?? 7.5) + lengthDeltaMm)
    const wLo = Number(loSec?.w_patch_mm ?? loSec?.width_mm ?? 9.2)
    const lLo = Math.max(
      1.0,
      Number(loSec?.l_patch_mm ?? loSec?.r_outer_mm ?? loSec?.length_mm ?? 6.2),
    )

    return {
      maxScrewDepth: 2.0,
      unitBaseSpec: {
        kind: 'lpf' as ResonatorUnitKind,
        material: 'copper',
        er,
        height_mm: heightMm,
        w_high_mm: wHi,
        l_high_mm: lHi,
        w_low_mm: wLo,
        l_low_mm: lLo,
      },
      unitSimPayload: {
        kind: 'lpf',
        material: 'copper',
        er,
        height_mm: heightMm,
        cutoff_freq_mhz: fc,
        w_high_mm: wHi,
        l_high_mm: lHi,
        w_low_mm: wLo,
        l_low_mm: lLo,
      },
    }
  }

  // Waveguide / SIW
  const fWg = Math.max(centerFreqMhz || 10000, 100)
  if (wgMode === 'rect') {
    const autoA = fWg >= 7000 && fWg <= 12500 ? 22.86 : C0_MM_MHZ / (2 * fWg * 0.66)
    const aMm = result && typeof result.a_mm === 'number' ? result.a_mm : autoA
    const bMm = result && typeof result.b_mm === 'number' ? result.b_mm : aMm * (10.16 / 22.86)
    const fc10 = C0_MM_MHZ / (2 * aMm)
    const lambdaG =
      result && typeof result.lambda_g_mm === 'number'
        ? result.lambda_g_mm
        : C0_MM_MHZ /
          fWg /
          Math.sqrt(Math.max(0.08, 1 - (fc10 / Math.max(fWg, fc10 * 1.05)) ** 2))
    const irises =
      result && Array.isArray(result.irises)
        ? (result.irises as Array<{ aperture_width_mm: number; cavity_length_mm: number | null }>)
        : []
    const baseCavL = irises[0]?.cavity_length_mm ?? 0.5 * lambdaG
    const irisW = irises[0]?.aperture_width_mm ?? aMm * 0.44
    const cavL = Math.max(0.3, baseCavL + lengthDeltaMm)

    return {
      maxScrewDepth: 2.0,
      unitBaseSpec: {
        kind: 'waveguide_rect' as ResonatorUnitKind,
        material,
        a_mm: aMm,
        b_mm: bMm,
        cavity_length_mm: cavL,
        iris_width_mm: irisW,
      },
      unitSimPayload: {
        kind: 'waveguide_rect',
        material,
        a_mm: aMm,
        b_mm: bMm,
        cavity_length_mm: cavL,
      },
    }
  }

  if (wgMode === 'circular') {
    const autoR =
      fWg >= 8000 && fWg <= 12500 ? 11.5 : (C0_MM_MHZ * 1.8412) / (2 * Math.PI * fWg * 0.72)
    const rMm = result && typeof result.radius_mm === 'number' ? result.radius_mm : autoR
    const fc11 = (C0_MM_MHZ * 1.8412) / (2 * Math.PI * rMm)
    const lambdaG =
      result && typeof result.lambda_g_te11_mm === 'number'
        ? result.lambda_g_te11_mm
        : C0_MM_MHZ /
          fWg /
          Math.sqrt(Math.max(0.08, 1 - (fc11 / Math.max(fWg, fc11 * 1.05)) ** 2))
    const cavLens =
      result && Array.isArray(result.cavity_lengths_mm)
        ? (result.cavity_lengths_mm as number[])
        : []
    const irisDiams =
      result && Array.isArray(result.iris_diameters_mm)
        ? (result.iris_diameters_mm as number[])
        : []
    const baseCavL =
      typeof cavLens[0] === 'number' && Number.isFinite(cavLens[0]) && cavLens[0] > 0
        ? cavLens[0]
        : 0.5 * lambdaG
    const cavL = Math.max(0.35, baseCavL + lengthDeltaMm)
    const dualMode =
      result && typeof result.dual_mode === 'boolean' ? result.dual_mode : circDualMode
    const irisDiam0 =
      typeof irisDiams[0] === 'number' && Number.isFinite(irisDiams[0]) && irisDiams[0] > 0
        ? irisDiams[0]
        : undefined

    return {
      maxScrewDepth: 2.0,
      unitBaseSpec: {
        kind: 'waveguide_circular' as ResonatorUnitKind,
        material,
        radius_mm: rMm,
        cavity_length_mm: cavL,
        dual_mode: dualMode,
        iris_width_mm: irisDiam0,
      },
      unitSimPayload: {
        kind: 'waveguide_circular',
        material,
        radius_mm: rMm,
        cavity_length_mm: cavL,
      },
    }
  }

  // SIW
  const siwEr = Math.max(1.5, er)
  const siwH = Math.max(0.04, heightMm)
  const viaD =
    typeof result?.via_diameter_mm === 'number'
      ? result.via_diameter_mm
      : siwViaDiameterMm ?? 0.4
  const viaP =
    typeof result?.via_pitch_mm === 'number'
      ? result.via_pitch_mm
      : siwViaPitchMm ?? Math.max(0.75, viaD + 0.12)
  const firstCavity = Array.isArray(result?.cavities)
    ? (result.cavities[0] as { width_siw_mm?: number; length_siw_mm?: number } | undefined)
    : null
  const aEff = C0_MM_MHZ / (2 * fWg * 0.72 * Math.sqrt(siwEr))
  const aSiw =
    typeof firstCavity?.width_siw_mm === 'number'
      ? firstCavity.width_siw_mm
      : aEff + (viaD * viaD) / (0.95 * viaP)
  const lambdaG =
    result && typeof result.lambda_g_mm === 'number'
      ? result.lambda_g_mm
      : C0_MM_MHZ / (fWg * Math.sqrt(siwEr)) / Math.sqrt(1 - 0.72 * 0.72)
  const cavL = Math.max(0.35, (firstCavity?.length_siw_mm ?? 0.5 * lambdaG) + lengthDeltaMm)

  return {
    maxScrewDepth: 2.0,
    unitBaseSpec: {
      kind: 'waveguide_siw' as ResonatorUnitKind,
      material: 'copper',
      er: siwEr,
      height_mm: siwH,
      a_siw_mm: aSiw,
      cavity_length_mm: cavL,
      via_diameter_mm: viaD,
      via_pitch_mm: viaP,
    },
    unitSimPayload: {
      kind: 'waveguide_siw',
      material: 'copper',
      er: siwEr,
      height_mm: siwH,
      a_siw_mm: aSiw,
      cavity_length_mm: cavL,
      via_diameter_mm: viaD,
      via_pitch_mm: viaP,
    },
  }
}
