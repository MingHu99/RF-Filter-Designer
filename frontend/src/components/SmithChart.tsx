import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Lock, Unlock } from 'lucide-react'
import { useFilterStore } from '../store/useFilterStore'
import type { FrequencyResponse } from '../types/filter'
import { useContainerWidth } from './ui/SplitResizer'

interface SmithChartProps {
  response: FrequencyResponse
}

const R_CIRCLES = [0, 0.2, 0.5, 1.0, 2.0, 5.0]
const X_ARCS = [0.2, 0.5, 1.0, 2.0, 5.0]

export function SmithChart({ response }: SmithChartProps) {
  const theme = useFilterStore((s) => s.theme)
  const rawClipId = useId()
  const clipId = `smith-unit-circle-${rawClipId.replace(/[^a-zA-Z0-9_-]/g, '')}`
  const hostRef = useRef<HTMLDivElement | null>(null)
  const hostW = useContainerWidth(hostRef, 360)
  const isWide = hostW >= 560
  const isLight = theme === 'light'
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)
  const [lockedIdx, setLockedIdx] = useState<number | null>(null)

  const freqGridSig = `${response.freq_mhz.length}:${response.freq_mhz[0] ?? ''}:${response.freq_mhz[response.freq_mhz.length - 1] ?? ''}`

  useEffect(() => {
    setLockedIdx(null)
    setHoverIdx(null)
  }, [freqGridSig])

  const points = useMemo(() => {
    const n = Math.min(response.s11_re.length, response.s11_im.length, response.freq_mhz.length)
    const out: {
      re: number
      im: number
      f: number
      omega: number
      s11Db: number
    }[] = []
    for (let i = 0; i < n; i++) {
      out.push({
        re: response.s11_re[i],
        im: response.s11_im[i],
        f: response.freq_mhz[i],
        omega: response.omega_norm[i],
        s11Db: response.s11_db[i],
      })
    }
    return out
  }, [response])

  const cx = 180
  const cy = 180
  const radius = 152

  const toSvg = (re: number, im: number): [number, number] => [cx + re * radius, cy - im * radius]

  const fullPath = useMemo(() => {
    if (points.length === 0) return ''
    return points
      .map((p, idx) => {
        const [x, y] = toSvg(p.re, p.im)
        return `${idx === 0 ? 'M' : 'L'}${x.toFixed(2)},${y.toFixed(2)}`
      })
      .join(' ')
  }, [points])

  const passbandPath = useMemo(() => {
    const pb = points.filter((p) => Math.abs(p.omega) <= 1.02)
    if (pb.length < 2) return ''
    return pb
      .map((p, idx) => {
        const [x, y] = toSvg(p.re, p.im)
        return `${idx === 0 ? 'M' : 'L'}${x.toFixed(2)},${y.toFixed(2)}`
      })
      .join(' ')
  }, [points])

  const clampedLockedIdx =
    lockedIdx !== null && points.length > 0
      ? Math.max(0, Math.min(points.length - 1, lockedIdx))
      : null
  const clampedHoverIdx =
    hoverIdx !== null && points.length > 0
      ? Math.max(0, Math.min(points.length - 1, hoverIdx))
      : null
  const activeIdx =
    clampedLockedIdx !== null
      ? clampedLockedIdx
      : clampedHoverIdx !== null
        ? clampedHoverIdx
        : Math.floor(points.length / 2)
  const activePt = points[activeIdx]
  const isLocked = clampedLockedIdx !== null

  const readout = useMemo(() => {
    if (!activePt) return null
    const { re, im, f, s11Db } = activePt
    const mag = Math.hypot(re, im)
    const angDeg = (Math.atan2(im, re) * 180) / Math.PI
    // Normalized impedance z = (1 + Gamma) / (1 - Gamma)
    const den = (1 - re) * (1 - re) + im * im
    const isOpenCircuit = den <= 1e-10
    const r = isOpenCircuit ? Infinity : (1 - re * re - im * im) / den
    const x = isOpenCircuit ? 0 : (2 * im) / den
    const vswr = mag < 0.999 ? (1 + mag) / (1 - mag) : Infinity
    return { f, mag, angDeg, s11Db, r, x, isOpenCircuit, vswr, re, im }
  }, [activePt])

  const findNearestPointIdx = (e: React.MouseEvent<SVGSVGElement>): number | null => {
    if (points.length === 0) return null
    const rect = e.currentTarget.getBoundingClientRect()
    if (rect.width <= 0 || rect.height <= 0) return null
    const sx = ((e.clientX - rect.left) / rect.width) * 360
    const sy = ((e.clientY - rect.top) / rect.height) * 360
    const targetRe = (sx - cx) / radius
    const targetIm = (cy - sy) / radius

    let best = 0
    let bestDist = Infinity
    for (let i = 0; i < points.length; i++) {
      const d = (points[i].re - targetRe) ** 2 + (points[i].im - targetIm) ** 2
      if (d < bestDist) {
        bestDist = d
        best = i
      }
    }
    return best
  }

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (isLocked) return
    const best = findNearestPointIdx(e)
    if (best !== null) setHoverIdx(best)
  }

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const best = findNearestPointIdx(e)
    if (best === null) return
    if (isLocked) {
      setLockedIdx(null)
      setHoverIdx(best)
    } else {
      setLockedIdx(best)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (points.length === 0) return
    const step = e.shiftKey ? 10 : 1
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault()
      setLockedIdx(Math.min(points.length - 1, activeIdx + step))
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault()
      setLockedIdx(Math.max(0, activeIdx - step))
    } else if (e.key === 'Home') {
      e.preventDefault()
      setLockedIdx(0)
    } else if (e.key === 'End') {
      e.preventDefault()
      setLockedIdx(points.length - 1)
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      if (isLocked) {
        setLockedIdx(null)
      } else {
        setLockedIdx(activeIdx)
      }
    } else if (e.key === 'Escape' && isLocked) {
      e.preventDefault()
      setLockedIdx(null)
    }
  }

  const discFill = isLight ? '#ffffff' : '#090f1d'
  const ringMajor = isLight ? '#94a3b8' : '#334155'
  const ringMinor = isLight ? '#dbe4f0' : '#1e293b'
  const fullLocus = isLight ? '#94a3b8' : '#475569'
  const passLocus = isLight ? '#0284c7' : '#22d3ee'
  const labelColor = isLight ? '#475569' : '#64748b'

  return (
    <div ref={hostRef} className="w-full h-full min-w-0 overflow-y-auto overflow-x-hidden">
      <div
        className={`min-h-full w-full min-w-0 flex ${
          isWide ? 'flex-row items-center justify-center' : 'flex-col items-center justify-center'
        } gap-3 p-1.5`}
      >
      <svg
        viewBox="0 0 360 360"
        tabIndex={0}
        role="slider"
        aria-label="S11 Smith 圆图频率游标，点击锁定或解锁，方向键微调频点"
        aria-valuemin={points[0]?.f ?? 0}
        aria-valuemax={points[points.length - 1]?.f ?? 0}
        aria-valuenow={readout?.f ?? 0}
        aria-valuetext={
          readout
            ? `${readout.f.toFixed(2)} MHz, S11 ${readout.s11Db.toFixed(2)} dB${isLocked ? ' (已锁定)' : ''}`
            : undefined
        }
        className={`${
          isWide ? 'flex-1 min-w-0 max-w-[300px]' : 'w-full max-w-[260px] shrink-0'
        } aspect-square select-none cursor-crosshair rounded-full focus-visible:outline-2 focus-visible:outline-[var(--ac)]`}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
        onClick={handleClick}
        onKeyDown={handleKeyDown}
      >
        <defs>
          <clipPath id={clipId}>
            <circle cx={cx} cy={cy} r={radius} />
          </clipPath>
        </defs>

        {/* Background disk */}
        <circle cx={cx} cy={cy} r={radius} fill={discFill} stroke={ringMajor} strokeWidth="1.5" />

        <g clipPath={`url(#${clipId})`}>
          {/* Real axis */}
          <line x1={cx - radius} y1={cy} x2={cx + radius} y2={cy} stroke={ringMinor} strokeWidth="1" />

          {/* Constant resistance circles: center (r/(r+1), 0), radius 1/(r+1) */}
          {R_CIRCLES.map((r) => {
            const cr = radius / (r + 1)
            const rx = cx + (r / (r + 1)) * radius
            return (
              <circle
                key={`r-${r}`}
                cx={rx}
                cy={cy}
                r={cr}
                fill="none"
                stroke={r === 1 ? ringMajor : ringMinor}
                strokeWidth={r === 1 ? '1.1' : '0.8'}
              />
            )
          })}

          {/* Constant reactance arcs: center (1, ±1/x), radius 1/x */}
          {X_ARCS.map((x) => {
            const xr = radius / x
            return (
              <g key={`x-${x}`}>
                <circle
                  cx={cx + radius}
                  cy={cy - xr}
                  r={xr}
                  fill="none"
                  stroke={ringMinor}
                  strokeWidth="0.8"
                />
                <circle
                  cx={cx + radius}
                  cy={cy + xr}
                  r={xr}
                  fill="none"
                  stroke={ringMinor}
                  strokeWidth="0.8"
                />
              </g>
            )
          })}

          {/* Full S11 locus */}
          <path d={fullPath} fill="none" stroke={fullLocus} strokeWidth="1.5" />

          {/* Passband (|Omega| <= 1) highlight */}
          {passbandPath && (
            <path d={passbandPath} fill="none" stroke={passLocus} strokeWidth="2.4" />
          )}

          {/* Active hover/locked marker */}
          {readout && (
            <g>
              {isLocked && (
                <circle
                  cx={toSvg(readout.re, readout.im)[0]}
                  cy={toSvg(readout.re, readout.im)[1]}
                  r={8.5}
                  fill="none"
                  stroke="var(--wa)"
                  strokeWidth="1.4"
                  strokeDasharray="3 2"
                />
              )}
              <circle
                cx={toSvg(readout.re, readout.im)[0]}
                cy={toSvg(readout.re, readout.im)[1]}
                r={4.5}
                fill="var(--wa)"
                stroke={discFill}
                strokeWidth="1.5"
              />
            </g>
          )}
        </g>

        {/* Unit circle labels */}
        <text x={cx - radius - 14} y={cy + 3} fill={labelColor} fontSize="9" fontFamily="monospace">
          0
        </text>
        <text x={cx + radius + 4} y={cy + 3} fill={labelColor} fontSize="9" fontFamily="monospace">
          ∞
        </text>
        <text x={cx - 6} y={cy - radius - 5} fill={labelColor} fontSize="9" fontFamily="monospace">
          +j1
        </text>
        <text x={cx - 8} y={cy + radius + 12} fill={labelColor} fontSize="9" fontFamily="monospace">
          -j1
        </text>
      </svg>

      {/* Impedance Readout Card (Container-Aware Semantic Surface) */}
      {readout && (
        <div
          className={`${
            isWide ? 'w-[216px] shrink-0' : 'w-full max-w-[300px] shrink-0'
          } min-w-0 rounded-lg p-2.5 text-xs space-y-1.5 tabular-nums`}
          style={{
            background: 'var(--s2)',
            border: '1px solid var(--ln)',
            color: 'var(--t0)',
          }}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold" style={{ color: 'var(--ac-tx)' }}>
              S11 Smith Marker
            </span>
            <button
              type="button"
              onClick={() => setLockedIdx(isLocked ? null : activeIdx)}
              className={`rf-tag cursor-pointer ${isLocked ? 'am' : ''}`}
              title={isLocked ? '点击解锁频率游标' : '点击锁定当前频率游标'}
            >
              {isLocked ? (
                <>
                  <Lock className="w-2.5 h-2.5" /> 已锁定
                </>
              ) : (
                <>
                  <Unlock className="w-2.5 h-2.5" /> 悬停
                </>
              )}
            </button>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="shrink-0" style={{ color: 'var(--t2)' }}>Frequency</span>
            <span className="font-mono truncate" style={{ color: 'var(--t0)' }}>
              {readout.f.toFixed(2)} MHz
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="shrink-0" style={{ color: 'var(--t2)' }}>|S11| (dB)</span>
            <span className="font-mono font-semibold truncate" style={{ color: 'var(--ac-tx)' }}>
              {readout.s11Db.toFixed(2)} dB
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="shrink-0" style={{ color: 'var(--t2)' }}>Γ Mag ∠ Phase</span>
            <span className="font-mono truncate" style={{ color: 'var(--t1)' }}>
              {readout.mag.toFixed(3)} ∠ {readout.angDeg.toFixed(1)}°
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="shrink-0" style={{ color: 'var(--t2)' }}>z = Z / Z₀</span>
            <span className="font-mono font-semibold truncate" style={{ color: 'var(--wa-tx)' }}>
              {readout.isOpenCircuit || !Number.isFinite(readout.r) || !Number.isFinite(readout.x)
                ? '∞'
                : `${readout.r.toFixed(2)} ${readout.x >= 0 ? '+' : '-'} j${Math.abs(readout.x).toFixed(2)}`}
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="shrink-0" style={{ color: 'var(--t2)' }}>VSWR</span>
            <span className="font-mono font-semibold truncate" style={{ color: 'var(--ok-tx)' }}>
              {!Number.isFinite(readout.vswr) || readout.vswr > 99 ? '>99' : readout.vswr.toFixed(2)} : 1
            </span>
          </div>
          <div
            className="pt-1.5 text-[10.5px]"
            style={{ borderTop: '1px solid var(--ln)', color: 'var(--t3)' }}
          >
            青色轨迹：通带 (|Ω| ≤ 1) · 点击锁定/解锁游标 · ←/→ 步进 (Shift×10)
          </div>
        </div>
      )}
      </div>
    </div>
  )
}
