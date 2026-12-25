import { useMemo } from 'react'
import { type CavityMetalMaterial, type UiTheme, useFilterStore } from '../../store/useFilterStore'

export interface MetalSpec {
  id: CavityMetalMaterial
  name: string
  short: string
  sigma: number // S/m
  cte: number // ppm/°C
  chipGradient: string
  lightChipGradient: string
  hex: string
  lightHex: string
  lightStroke: string
}

export const CAVITY_METALS: readonly MetalSpec[] = [
  {
    id: 'silver',
    name: '镀银',
    short: 'Ag',
    sigma: 6.1e7,
    cte: 23.6,
    chipGradient: 'linear-gradient(135deg, #f8fafc 0%, #cbd5e1 55%, #94a3b8 100%)',
    lightChipGradient: 'linear-gradient(135deg, #cbd5e1 0%, #94a3b8 55%, #64748b 100%)',
    hex: '#e2e8f0',
    lightHex: '#64748b',
    lightStroke: '#334155',
  },
  {
    id: 'copper',
    name: '紫铜',
    short: 'Cu',
    sigma: 5.8e7,
    cte: 16.5,
    chipGradient: 'linear-gradient(135deg, #fdba74 0%, #c96f4b 55%, #9a3412 100%)',
    lightChipGradient: 'linear-gradient(135deg, #ea9160 0%, #b85c38 55%, #7c2d12 100%)',
    hex: '#e07a52',
    lightHex: '#c25e36',
    lightStroke: '#7c2d12',
  },
  {
    id: 'aluminum',
    name: '铝6061',
    short: 'Al',
    sigma: 3.54e7,
    cte: 23.1,
    chipGradient: 'linear-gradient(135deg, #cbd5e1 0%, #94a3b8 55%, #475569 100%)',
    lightChipGradient: 'linear-gradient(135deg, #94a3b8 0%, #64748b 55%, #334155 100%)',
    hex: '#94a3b8',
    lightHex: '#475569',
    lightStroke: '#1e293b',
  },
  {
    id: 'brass',
    name: '黄铜',
    short: 'Br',
    sigma: 1.59e7,
    cte: 19.9,
    chipGradient: 'linear-gradient(135deg, #fde047 0%, #ca8a04 55%, #854d0e 100%)',
    lightChipGradient: 'linear-gradient(135deg, #eab308 0%, #a16207 55%, #713f12 100%)',
    hex: '#d4a017',
    lightHex: '#b47b09',
    lightStroke: '#713f12',
  },
  {
    id: 'gold',
    name: '镀金',
    short: 'Au',
    sigma: 4.1e7,
    cte: 14.2,
    chipGradient: 'linear-gradient(135deg, #fef08a 0%, #eab308 55%, #a16207 100%)',
    lightChipGradient: 'linear-gradient(135deg, #facc15 0%, #ca8a04 55%, #854d0e 100%)',
    hex: '#facc15',
    lightHex: '#ca8a04',
    lightStroke: '#854d0e',
  },
] as const

export const METAL_BY_ID: Record<CavityMetalMaterial, MetalSpec> = {
  silver: CAVITY_METALS[0],
  copper: CAVITY_METALS[1],
  aluminum: CAVITY_METALS[2],
  brass: CAVITY_METALS[3],
  gold: CAVITY_METALS[4],
}

/** Theme-aware metallic fill/stroke/swatch colors for crisp Cleanroom Light contrast (P1-04). */
export function resolveMetalDisplayColor(
  mat: CavityMetalMaterial,
  theme: UiTheme,
): { fill: string; stroke: string; chipGradient: string } {
  const spec = METAL_BY_ID[mat] ?? METAL_BY_ID.silver
  if (theme === 'light') {
    return {
      fill: spec.lightHex,
      stroke: spec.lightStroke,
      chipGradient: spec.lightChipGradient,
    }
  }
  return {
    fill: spec.hex,
    stroke: spec.hex,
    chipGradient: spec.chipGradient,
  }
}

/** Format dual-material compact label (e.g. "铝6061 / 紫铜" or "镀银"). */
export function formatDualMaterialLabel(
  housing: CavityMetalMaterial,
  resonator: CavityMetalMaterial,
): string {
  const h = METAL_BY_ID[housing]?.name ?? housing
  const r = METAL_BY_ID[resonator]?.name ?? resonator
  return housing === resonator ? h : `壳:${h} / 杆:${r}`
}

/** Estimate combline surface resistance & housing/post conductor loss share at f0_mhz. */
export function computeMixedConductorLoss(
  housing: CavityMetalMaterial,
  resonator: CavityMetalMaterial,
  centerFreqMhz: number,
  outerDiaMm = 24,
  innerDiaMm = 6.68,
) {
  const mH = METAL_BY_ID[housing] ?? METAL_BY_ID.silver
  const mP = METAL_BY_ID[resonator] ?? mH
  const fHz = Math.max(1e6, centerFreqMhz * 1e6)
  const mu0 = 4 * Math.PI * 1e-7
  const rsHousing = Math.sqrt((Math.PI * fHz * mu0) / mH.sigma)
  const rsPost = Math.sqrt((Math.PI * fHz * mu0) / mP.sigma)
  const ratio = Math.max(1.2, outerDiaMm / Math.max(0.5, innerDiaMm))
  // Combline TEM loss weights: inner post ~ (1/a)*Rs_post, outer+end walls ~ (1/b + 2*ln(b/a)/L)*Rs_housing
  const wPost = ratio * rsPost
  const wHousing = (1.0 + 0.55 * Math.log(ratio)) * rsHousing
  const tot = Math.max(1e-12, wPost + wHousing)
  const postLossPct = Math.round((wPost / tot) * 100)
  const housingLossPct = 100 - postLossPct
  const compositeCte = 0.28 * mH.cte + 0.72 * mP.cte
  return {
    mH,
    mP,
    rsHousingMilliOhm: rsHousing * 1e3,
    rsPostMilliOhm: rsPost * 1e3,
    postLossPct,
    housingLossPct,
    compositeCte,
  }
}

export interface MaterialDualSwatchProps {
  housingMaterial: CavityMetalMaterial
  resonatorMaterial: CavityMetalMaterial
  onChangeHousing: (mat: CavityMetalMaterial) => void
  onChangeResonator: (mat: CavityMetalMaterial) => void
  centerFreqMhz: number
  outerDiaMm?: number
  innerDiaMm?: number
  unloadedQ?: number | null
  compact?: boolean
}

export function MaterialDualSwatch({
  housingMaterial,
  resonatorMaterial,
  onChangeHousing,
  onChangeResonator,
  centerFreqMhz,
  outerDiaMm = 24,
  innerDiaMm = 6.68,
  unloadedQ,
  compact = false,
}: MaterialDualSwatchProps) {
  const theme = useFilterStore((s) => s.theme)
  const stats = useMemo(
    () =>
      computeMixedConductorLoss(
        housingMaterial,
        resonatorMaterial,
        centerFreqMhz,
        outerDiaMm,
        innerDiaMm,
      ),
    [housingMaterial, resonatorMaterial, centerFreqMhz, outerDiaMm, innerDiaMm],
  )
  const isMixed = housingMaterial !== resonatorMaterial
  const hColor = resolveMetalDisplayColor(housingMaterial, theme)
  const pColor = resolveMetalDisplayColor(resonatorMaterial, theme)

  return (
    <div className="space-y-2">
      {/* Row 1: Cavity Housing Material */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-[10.5px]">
          <span style={{ color: 'var(--t2)' }}>腔体壳体材料</span>
          <span className="rf-mono" style={{ color: 'var(--t3)' }}>
            {stats.mH.name} · Rs {stats.rsHousingMilliOhm.toFixed(1)} mΩ
          </span>
        </div>
        <div className="grid grid-cols-5 gap-1">
          {CAVITY_METALS.map((m) => {
            const on = housingMaterial === m.id
            const mc = resolveMetalDisplayColor(m.id, theme)
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => onChangeHousing(m.id)}
                title={`${m.name} · σ=${(m.sigma / 1e7).toFixed(2)}×10⁷ S/m · CTE=${m.cte} ppm/°C`}
                className={`rf-msw ${on ? 'on' : ''}`}
              >
                <span
                  className="chip"
                  style={{
                    background: mc.chipGradient,
                    border: theme === 'light' ? `1px solid ${mc.stroke}` : undefined,
                  }}
                />
                <span>{compact ? m.short : m.name}</span>
              </button>
            )
          })}
        </div>
      </div>

      {/* Row 2: Resonator Post Material */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-[10.5px]">
          <span style={{ color: 'var(--t2)' }}>内部谐振杆/柱材料</span>
          <span className="rf-mono" style={{ color: isMixed ? 'var(--ac)' : 'var(--t3)' }}>
            {stats.mP.name} · Rs {stats.rsPostMilliOhm.toFixed(1)} mΩ
          </span>
        </div>
        <div className="grid grid-cols-5 gap-1">
          {CAVITY_METALS.map((m) => {
            const on = resonatorMaterial === m.id
            const mc = resolveMetalDisplayColor(m.id, theme)
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => onChangeResonator(m.id)}
                title={`${m.name} · σ=${(m.sigma / 1e7).toFixed(2)}×10⁷ S/m · CTE=${m.cte} ppm/°C`}
                className={`rf-msw ${on ? 'on' : ''}`}
              >
                <span
                  className="chip"
                  style={{
                    background: mc.chipGradient,
                    border: theme === 'light' ? `1px solid ${mc.stroke}` : undefined,
                  }}
                />
                <span>{compact ? m.short : m.name}</span>
              </button>
            )
          })}
        </div>
      </div>

      {/* Mixed-material loss share & Qu telemetry strip */}
      <div
        className="rounded-md px-2 py-1.5 space-y-1"
        style={{ background: 'var(--s0)', border: '1px solid var(--ln)' }}
      >
        <div className="flex items-center justify-between text-[10px]">
          <span style={{ color: 'var(--t3)' }}>
            {isMixed ? '异质混合导体损耗占比' : '同质导体损耗占比'}
          </span>
          <span className="rf-mono font-semibold" style={{ color: 'var(--t0)' }}>
            {unloadedQ && Number.isFinite(unloadedQ)
              ? `Qu ≈ ${Math.round(unloadedQ)}`
              : `CTE ≈ ${stats.compositeCte.toFixed(1)} ppm/°C`}
          </span>
        </div>
        <div
          className="flex h-2 w-full overflow-hidden rounded-full"
          style={{
            background: 'var(--s3)',
            border: theme === 'light' ? '1px solid var(--ln2)' : undefined,
          }}
        >
          <div
            style={{
              width: `${stats.housingLossPct}%`,
              background: hColor.fill,
              opacity: theme === 'light' ? 0.72 : 0.78,
              borderRight: '1px solid var(--s0)',
            }}
            title={`腔体壳壁损耗占比 ${stats.housingLossPct}%`}
          />
          <div
            style={{
              width: `${stats.postLossPct}%`,
              background: theme === 'light' ? pColor.stroke : pColor.fill,
            }}
            title={`谐振杆损耗占比 ${stats.postLossPct}%`}
          />
        </div>
        <div className="flex items-center justify-between text-[9.5px] rf-mono" style={{ color: 'var(--t3)' }}>
          <span>
            壳壁 {stats.mH.short} {stats.housingLossPct}%
          </span>
          <span>
            谐振杆 {stats.mP.short} {stats.postLossPct}%
          </span>
        </div>
      </div>
    </div>
  )
}
