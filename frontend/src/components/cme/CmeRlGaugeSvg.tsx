export interface CmeRlGaugeSvgProps {
  measuredRlDb: number | null
  targetRl: number
}

/** Radial semicircle return-loss gauge SVG used in the CME Diagnostics hero card. */
export function CmeRlGaugeSvg({ measuredRlDb, targetRl }: CmeRlGaugeSvgProps) {
  const maxRl = Math.max(28, targetRl + 8)
  const clampVal = (v: number) => Math.max(0.1, Math.min(maxRl, v))
  const ang = (v: number) => Math.PI + (clampVal(v) / maxRl) * Math.PI
  const pt = (a: number, r: number) => [110 + r * Math.cos(a), 96 + r * Math.sin(a)]
  const pEnd = measuredRlDb !== null ? pt(ang(measuredRlDb), 72) : null
  const pT1 = pt(ang(targetRl), 62)
  const pT2 = pt(ang(targetRl), 80)
  const gCol =
    measuredRlDb === null
      ? 'var(--t3)'
      : measuredRlDb >= targetRl
        ? 'var(--ok)'
        : measuredRlDb >= targetRl - 4
          ? 'var(--wa)'
          : 'var(--er)'
  const gTextCol =
    measuredRlDb === null
      ? 'var(--t3)'
      : measuredRlDb >= targetRl
        ? 'var(--ok-tx)'
        : measuredRlDb >= targetRl - 4
          ? 'var(--wa-tx)'
          : 'var(--er-tx)'

  return (
    <svg viewBox="0 0 220 110" className="w-[204px] h-[102px] mx-auto block select-none">
      <path
        d="M 38 96 A 72 72 0 0 1 182 96"
        fill="none"
        stroke="var(--ln2)"
        strokeWidth="11"
        strokeLinecap="round"
      />
      {pEnd && (
        <path
          d={`M 38 96 A 72 72 0 0 1 ${pEnd[0].toFixed(1)} ${pEnd[1].toFixed(1)}`}
          fill="none"
          stroke={gCol}
          strokeWidth="11"
          strokeLinecap="round"
        />
      )}
      <line
        x1={pT1[0].toFixed(1)}
        y1={pT1[1].toFixed(1)}
        x2={pT2[0].toFixed(1)}
        y2={pT2[1].toFixed(1)}
        stroke="var(--t0)"
        strokeWidth="2"
      />
      <text
        x="110"
        y="76"
        textAnchor="middle"
        fill={gTextCol}
        fontSize="21"
        fontWeight="700"
        fontFamily="var(--mono)"
      >
        {measuredRlDb !== null ? measuredRlDb.toFixed(1) : '--'}
      </text>
      <text x="110" y="94" textAnchor="middle" fill="var(--t2)" fontSize="10">
        {measuredRlDb !== null
          ? `实测通带 RL (dB) · 目标 ${targetRl}`
          : '通带 |Ω|≤1 无实测采样点'}
      </text>
    </svg>
  )
}
