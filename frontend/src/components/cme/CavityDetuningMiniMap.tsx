export interface CavityDetuningItem {
  index: number
  label: string
  delta_freq_mhz: number
  recommended_screw_depth_mm?: number | null
}

export interface CavityDetuningMiniMapProps {
  detunings: CavityDetuningItem[]
  topology: string
  hoveredResonatorIdx: number | null
  selectedCavities: number[]
  onHoverResonator: (idx: number | null) => void
  onToggleCavity: (idx: number) => void
}

/** Interactive SVG cavity detuning heatmap minimap (inline & folded topologies). */
export function CavityDetuningMiniMap({
  detunings,
  topology,
  hoveredResonatorIdx,
  selectedCavities,
  onHoverResonator,
  onToggleCavity,
}: CavityDetuningMiniMapProps) {
  const n = detunings.length
  const isBox = n >= 4 && n % 2 === 0 && (topology === 'box' || topology === 'extended_box')
  const isCulDeSac = n >= 4 && n % 2 === 0 && topology === 'cul_de_sac'
  const isFolded =
    !isBox &&
    !isCulDeSac &&
    n >= 4 &&
    ['folded', 'cq', 'ct'].includes(topology)
  const topCnt = isBox ? n / 2 : isCulDeSac ? Math.max(2, n - 2) : isFolded ? Math.ceil(n / 2) : n
  const stepX = Math.min(64, 210 / Math.max(1, topCnt))
  const startX = 115 - ((topCnt - 1) * stepX) / 2
  const boxW = Math.min(50, stepX - 8)
  const boxH = isCulDeSac ? 38 : isBox || isFolded ? 46 : 56
  const nodes = detunings.map((d, idx) => {
    if (isBox) {
      const col = Math.floor(idx / 2)
      const isTop = idx % 2 === 0
      return {
        d,
        x: startX + col * stepX,
        y: isTop ? 48 : 118,
      }
    }
    if (isCulDeSac) {
      const mHalf = Math.floor(n / 2)
      const cL = mHalf - 2
      const pT = mHalf - 1
      const pB = mHalf
      const cR = mHalf + 1
      if (idx <= cL) {
        return { d, x: 115 + (-0.5 - (cL - idx)) * stepX, y: 83 }
      }
      if (idx === pT) {
        return { d, x: 115, y: 34 }
      }
      if (idx === pB) {
        return { d, x: 115, y: 132 }
      }
      return { d, x: 115 + (0.5 + (idx - cR)) * stepX, y: 83 }
    }
    if (isFolded) {
      const isTop = idx < topCnt
      const col = isTop ? idx : topCnt - 1 - (idx - topCnt)
      return {
        d,
        x: startX + col * stepX,
        y: isTop ? 48 : 118,
      }
    }
    return { d, x: startX + idx * stepX, y: 84 }
  })

  return (
    <svg viewBox="0 0 230 166" className="w-full h-full block select-none">
      {isFolded && topCnt >= 2 && (
        <line
          x1={startX + (topCnt >= 3 ? stepX : 0)}
          y1="71"
          x2={startX + (topCnt >= 3 ? stepX : 0)}
          y2="95"
          stroke="var(--ac-l)"
          strokeDasharray="3 2"
          strokeWidth="1.8"
        />
      )}
      {nodes.map(({ d, x, y }) => {
        const ok = Math.abs(d.delta_freq_mhz) <= 0.5
        const mild = !ok && Math.abs(d.delta_freq_mhz) <= 5
        const strokeCol = ok ? 'var(--ok)' : mild ? 'var(--wa)' : 'var(--er)'
        const fillCol = ok ? 'var(--ok-s)' : mild ? 'var(--wa-s)' : 'var(--er-s)'
        const hov = hoveredResonatorIdx === d.index
        const sel = selectedCavities.includes(d.index)
        const canSelect = d.recommended_screw_depth_mm != null
        return (
          <g
            key={`mmap-${d.index}`}
            role={canSelect ? 'button' : 'group'}
            tabIndex={0}
            aria-label={`${d.label} 失谐 ${d.delta_freq_mhz >= 0 ? '+' : ''}${d.delta_freq_mhz.toFixed(1)} MHz${sel ? ' (已勾选)' : ''}`}
            aria-pressed={canSelect ? sel : undefined}
            onMouseEnter={() => onHoverResonator(d.index)}
            onMouseLeave={() => onHoverResonator(null)}
            onFocus={() => onHoverResonator(d.index)}
            onBlur={() => onHoverResonator(null)}
            onClick={() => {
              if (!canSelect) return
              onToggleCavity(d.index)
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                if (canSelect) onToggleCavity(d.index)
              }
            }}
            style={{ cursor: canSelect ? 'pointer' : 'default', outline: 'none' }}
          >
            <rect
              x={(x - boxW / 2).toFixed(1)}
              y={(y - boxH / 2).toFixed(1)}
              width={boxW.toFixed(1)}
              height={boxH.toFixed(1)}
              rx="6"
              fill={fillCol}
              stroke={hov ? 'var(--ac)' : strokeCol}
              strokeWidth={hov || sel ? '2.2' : '1.6'}
            />
            <text
              x={x.toFixed(1)}
              y={(y - 4).toFixed(1)}
              textAnchor="middle"
              fill="var(--t0)"
              fontSize="10.5"
              fontWeight="700"
              fontFamily="var(--mono)"
            >
              {d.label}
            </text>
            <text
              x={x.toFixed(1)}
              y={(y + 12).toFixed(1)}
              textAnchor="middle"
              fill={ok ? 'var(--ok-tx)' : mild ? 'var(--wa-tx)' : 'var(--er-tx)'}
              fontSize="9"
              fontWeight="600"
              fontFamily="var(--mono)"
            >
              {d.delta_freq_mhz >= 0 ? '+' : ''}
              {d.delta_freq_mhz.toFixed(1)}M
            </text>
          </g>
        )
      })}
    </svg>
  )
}
