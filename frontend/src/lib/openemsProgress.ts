/**
 * Pure helpers for openEMS FDTD live progress parsing and high-Q advisory copy.
 *
 * Kept framework-free so the telemetry strip and advisory banner in
 * `OpenSourceEmCard` stay easy to unit-test.
 */

export type OpenEmsPhase = 'ramping' | 'decaying' | 'converged' | 'unknown'

export interface OpenEmsProgress {
  timestep: number | null
  speedMcs: number | null
  secPerTs: number | null
  energyDb: number | null
  elapsedLabel: string | null
  phase: OpenEmsPhase
  /** 0..100 linear decay progress from 0 dB down to `endCriteriaDb`. */
  decayProgressPct: number
  hasGeometryWarning: boolean
  geometryWarningCount: number
}

export interface OpenEmsHighQAdvisoryParams {
  solver: 'openems' | 'palace'
  exportOnly: boolean
  filterKind: string
  centerFreqMhz: number
  bandwidthMhz: number
  openemsMode?: 'python' | 'native_cli' | 'unavailable'
  palaceAvailable?: boolean
  hfssReady?: boolean
}

export interface OpenEmsHighQAdvisory {
  level: 'warn' | 'info'
  title: string
  detail: string
  fbwPct: number
}

const TIMESTEP_RE = /Timestep:\s*(\d+)/i
const SPEED_RE = /Speed:\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)\s*MC\/s/i
const SEC_PER_TS_RE = /\(\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)\s*s\/TS\s*\)/i
// Handles both `(- 0.00dB)` (spaces after the sign) and `(-12.34dB)` / `(+1.20 dB)`.
const ENERGY_RE = /Energy:\s*[^()\r\n]*?\(\s*([+-]?)\s*([0-9]*\.?[0-9]+)\s*dB\s*\)/i
const ELAPSED_RE = /\[\s*@\s*([^\]\r\n]+?)\s*\]/
// CGAL / STL reader warnings observed from native openEMS.exe runs (incl. the `invalud faces` typo).
const GEOMETRY_WARNING_RE = /Polyhedron_Builder|invalid faces|invalud faces|not a closed surface/i

function splitLines(text: string): string[] {
  return text ? text.split(/\r\n|\n|\r/) : []
}

/**
 * Parse the tail of openEMS console output.
 *
 * Typical telemetry line:
 * `[@     1m36s] Timestep:         9375 || Speed:   60.8 MC/s (9.294e-03 s/TS) || Energy: ~3.39e-11 (- 0.00dB)`
 */
export function parseOpenEmsProgress(
  stdoutTail: string,
  stderrTail: string,
  endCriteriaDb = -40,
): OpenEmsProgress {
  const stdout = typeof stdoutTail === 'string' ? stdoutTail : ''
  const stderr = typeof stderrTail === 'string' ? stderrTail : ''

  let timestep: number | null = null
  let speedMcs: number | null = null
  let secPerTs: number | null = null
  let energyDb: number | null = null
  let elapsedLabel: string | null = null

  for (const line of splitLines(stdout)) {
    if (!line) continue

    const ts = TIMESTEP_RE.exec(line)
    if (ts) {
      const v = Number(ts[1])
      if (Number.isFinite(v)) timestep = v
    }

    const sp = SPEED_RE.exec(line)
    if (sp) {
      const v = Number(sp[1])
      if (Number.isFinite(v)) speedMcs = v
    }

    const st = SEC_PER_TS_RE.exec(line)
    if (st) {
      const v = Number(st[1])
      if (Number.isFinite(v)) secPerTs = v
    }

    const en = ENERGY_RE.exec(line)
    if (en) {
      const mag = Number(en[2])
      if (Number.isFinite(mag)) {
        const signed = en[1] === '-' ? -mag : mag
        // Normalize -0 to 0 so callers never see a negative zero.
        energyDb = signed === 0 ? 0 : signed
      }
    }

    const el = ELAPSED_RE.exec(line)
    if (el) {
      const label = el[1].trim()
      if (label) elapsedLabel = label
    }
  }

  let geometryWarningCount = 0
  for (const line of splitLines(stderr)) {
    if (line && GEOMETRY_WARNING_RE.test(line)) geometryWarningCount += 1
  }

  let phase: OpenEmsPhase = 'unknown'
  let decayProgressPct = 0
  if (energyDb !== null) {
    if (energyDb > -0.5) {
      phase = 'ramping'
    } else if (Number.isFinite(endCriteriaDb) && energyDb <= endCriteriaDb) {
      phase = 'converged'
    } else {
      phase = 'decaying'
    }

    if (Number.isFinite(endCriteriaDb) && endCriteriaDb < 0) {
      const raw = (energyDb / endCriteriaDb) * 100
      decayProgressPct = Math.min(100, Math.max(0, raw))
    } else if (Number.isFinite(endCriteriaDb) && energyDb <= endCriteriaDb) {
      decayProgressPct = 100
    }
  }

  return {
    timestep,
    speedMcs,
    secPerTs,
    energyDb,
    elapsedLabel,
    phase,
    decayProgressPct,
    hasGeometryWarning: geometryWarningCount > 0,
    geometryWarningCount,
  }
}

/** High-Q metallic cavity / waveguide / DR families whose time-domain FDTD ring-down is slow. */
const HIGH_Q_KINDS = new Set([
  'coaxial_cavity',
  'waveguide_iris',
  'waveguide_circular',
  'dielectric_resonator',
  'diplexer_manifold',
])

/** Metallic cavity/waveguide families that additionally get the advisory when narrowband (< 8% FBW). */
const NARROWBAND_METALLIC_KINDS = new Set([...HIGH_Q_KINDS, 'siw_cavity'])

const KIND_LABELS: Record<string, string> = {
  coaxial_cavity: '同轴腔体',
  waveguide_iris: '矩形波导膜片',
  waveguide_circular: '圆波导',
  dielectric_resonator: '介质谐振器 (DR)',
  diplexer_manifold: '双工器 manifold',
  siw_cavity: '基片集成波导 (SIW)',
}

const NARROWBAND_FBW_LIMIT_PCT = 8

/**
 * Build a non-blocking high-Q FDTD advisory for openEMS runs.
 * Returns `null` for Palace runs, export-only mode, and non-high-Q planar filters.
 */
export function getOpenEmsHighQAdvisory(
  params: OpenEmsHighQAdvisoryParams,
): OpenEmsHighQAdvisory | null {
  const {
    solver,
    exportOnly,
    filterKind,
    centerFreqMhz,
    bandwidthMhz,
    openemsMode,
    palaceAvailable = false,
    hfssReady = false,
  } = params

  if (solver !== 'openems' || exportOnly) return null

  const validInputs =
    Number.isFinite(centerFreqMhz) &&
    centerFreqMhz > 0 &&
    Number.isFinite(bandwidthMhz) &&
    bandwidthMhz > 0
  const fbwRaw = validInputs ? (bandwidthMhz / centerFreqMhz) * 100 : 0
  const fbwPct = Math.round(fbwRaw * 100) / 100

  const isHighQKind = HIGH_Q_KINDS.has(filterKind)
  const isNarrowbandMetallic =
    NARROWBAND_METALLIC_KINDS.has(filterKind) && fbwPct > 0 && fbwPct < NARROWBAND_FBW_LIMIT_PCT

  if (!isHighQKind && !isNarrowbandMetallic) return null

  const kindLabel = KIND_LABELS[filterKind] ?? filterKind
  const bandTxt = fbwPct > 0 ? `（FBW≈${fbwPct.toFixed(1)}%）` : ''
  const isNativeWaveguideIris = openemsMode === 'native_cli' && filterKind === 'waveguide_iris'

  const endTargetDb = filterKind === 'waveguide_iris' ? -50 : -40
  const title = isNativeWaveguideIris
    ? `高 Q 波导结构${bandTxt}：原生 XML TE10 模式探针（FDTD 衰减相对较慢）`
    : `高 Q 窄带${kindLabel}${bandTxt}：时域 FDTD 衰减较慢`

  const sentences: string[] = []
  sentences.push(
    `当前为高 Q 窄带${kindLabel}${bandTxt}，时域 FDTD 中谐振场能量衰减较慢：日志里的 Energy -0.00 dB 仅表示激励脉冲刚达峰值，并不代表已收敛；需持续运行至接近收敛判据（${endTargetDb} dB）。`,
  )

  if (isNativeWaveguideIris) {
    sentences.push(
      '当前 openEMS 运行在原生 XML 模态（CSXCAD 原生 Box + TE10 模式探针与色散波阻抗提取，替代 Python 版 AddRectWaveGuidePort），通常需 1–3 分钟完成双端口收敛。',
    )
  }

  const femOptions: string[] = []
  if (hfssReady) femOptions.push('本机 Ansys HFSS（频域 FEM）')
  if (palaceAvailable) femOptions.push('AWS Palace（频域 FEM）')
  if (femOptions.length > 0) {
    sentences.push(`建议优先改用${femOptions.join('或')}求解，窄带高 Q 结构收敛更快、精度更高。`)
  } else {
    sentences.push('本机未检测到可用的频域 FEM 求解器，可先选择「仅打包导出求解文件」到外部工作站求解。')
  }
  sentences.push('仍可直接启动 openEMS（不阻止运行），请预留充足时间并关注上方/任务卡内的能量衰减进度。')

  const hasFemAlternative = femOptions.length > 0
  const level: 'warn' | 'info' = isHighQKind || hasFemAlternative ? 'warn' : 'info'

  return {
    level,
    title,
    detail: sentences.join(''),
    fbwPct,
  }
}
