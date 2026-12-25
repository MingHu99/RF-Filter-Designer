interface ParsedTouchstonePreview {
  numPorts: 2 | 3
  freqMhz: number[]
  s11Db: number[]
  s21Db: number[]
  s31Db?: number[]
  s32Db?: number[]
}

export function parseTouchstonePreview(
  text: string,
  filename?: string | null,
): ParsedTouchstonePreview | null {
  let unitScaleMhz = 1000.0
  let fmt: 'DB' | 'MA' | 'RI' = 'MA'
  let ports = Number(filename?.match(/\.s(\d+)p$/i)?.[1] ?? 2)
  let s21Index = 3
  let networkData = true
  let expectedRows: number | undefined
  const tokens: number[] = []

  for (const rawLine of text.split(/\r?\n/)) {
    const clean = rawLine.split('!')[0].trim()
    if (!clean) continue
    if (clean.startsWith('[')) {
      const keyword = clean.match(/^\[([^\]]+)\]\s*(.*)$/)
      if (!keyword) return null
      const key = keyword[1].toLowerCase()
      const value = keyword[2].toLowerCase()
      if (key === 'end' || key === 'noise data') break
      if (key === 'number of ports') ports = Number(value)
      if (key === 'number of frequencies') expectedRows = Number(value)
      if (key === 'two-port data order') s21Index = value === '12_21' ? 5 : 3
      if (key === 'matrix format' && value !== 'full') return null
      if (key === 'mixed-mode order') return null
      networkData = key === 'network data'
      continue
    }
    if (clean.startsWith('#')) {
      const toks = clean.slice(1).trim().toUpperCase().split(/\s+/)
      for (const t of toks) {
        if (t === 'HZ') unitScaleMhz = 1e-6
        else if (t === 'KHZ') unitScaleMhz = 1e-3
        else if (t === 'MHZ') unitScaleMhz = 1.0
        else if (t === 'GHZ') unitScaleMhz = 1000.0
        else if (t === 'DB' || t === 'MA' || t === 'RI') fmt = t
      }
      continue
    }
    if (!networkData) continue
    for (const part of clean.split(/\s+/)) {
      const n = Number(part)
      if (!Number.isFinite(n)) return null
      tokens.push(n)
    }
  }

  const toDb = (a: number, b: number) => {
    if (fmt === 'DB') return a
    if (fmt === 'MA') return 20 * Math.log10(Math.max(Math.abs(a), 1e-12))
    return 20 * Math.log10(Math.max(Math.hypot(a, b), 1e-12))
  }

  const freqMhz: number[] = []
  const s11Db: number[] = []
  const s21Db: number[] = []
  if (ports !== 2 && ports !== 3) return null
  const stride = 1 + 2 * ports * ports
  if (tokens.length % stride !== 0) return null
  if (expectedRows !== undefined && expectedRows * stride !== tokens.length) return null
  if (ports === 3) {
    // 3-port Touchstone: 1 freq + 9 complex pairs = 19 numbers per frequency
    // Order: f, S11, S12, S13, S21, S22, S23, S31, S32, S33
    const s31Db: number[] = []
    const s32Db: number[] = []
    for (let i = 0; i + stride <= tokens.length; i += stride) {
      freqMhz.push(Number((tokens[i] * unitScaleMhz).toFixed(4)))
      s11Db.push(Number(toDb(tokens[i + 1], tokens[i + 2]).toFixed(3)))
      s21Db.push(Number(toDb(tokens[i + 7], tokens[i + 8]).toFixed(3)))
      s31Db.push(Number(toDb(tokens[i + 13], tokens[i + 14]).toFixed(3)))
      s32Db.push(Number(toDb(tokens[i + 15], tokens[i + 16]).toFixed(3)))
    }
    return freqMhz.length >= 2 ? { numPorts: 3, freqMhz, s11Db, s21Db, s31Db, s32Db } : null
  }

  // 2-port Touchstone: 1 freq + 4 complex pairs = 9 numbers per frequency
  for (let i = 0; i + stride <= tokens.length; i += stride) {
    freqMhz.push(Number((tokens[i] * unitScaleMhz).toFixed(4)))
    s11Db.push(Number(toDb(tokens[i + 1], tokens[i + 2]).toFixed(3)))
    s21Db.push(Number(toDb(tokens[i + s21Index], tokens[i + s21Index + 1]).toFixed(3)))
  }
  return freqMhz.length >= 2 ? { numPorts: 2, freqMhz, s11Db, s21Db } : null
}
