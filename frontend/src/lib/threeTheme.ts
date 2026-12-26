import * as THREE from 'three'
import type { UiTheme } from '../store/useFilterStore'

export interface ThreeStudioTheme {
  bgTop: string
  bgBottom: string
  gridMajor: string
  gridMinor: string
  hemiSky: string
  hemiGround: string
  hemiIntensity: number
  envIntensity: number
  exposure: number
  edgeColor: string
  edgeOpacity: number
  substrateEdgeColor: string
  dielectricEdgeColor: string
  silverHousingColor: string
  silverPostColor: string
  lightDielectricColor: string
}

export function getThreeStudioTheme(theme: UiTheme): ThreeStudioTheme {
  if (theme === 'light') {
    return {
      bgTop: '#dce6f4',
      bgBottom: '#c3d2e6',
      gridMajor: '#7c8fa8',
      gridMinor: '#b0c1d6',
      hemiSky: '#f8fafc',
      hemiGround: '#94a3b8',
      hemiIntensity: 0.88,
      envIntensity: 0.72,
      exposure: 0.96,
      edgeColor: '#334155',
      edgeOpacity: 0.68,
      substrateEdgeColor: '#0f766e',
      dielectricEdgeColor: '#475569',
      silverHousingColor: '#8899ad',
      silverPostColor: '#94a3b8',
      lightDielectricColor: '#d5dfec',
    }
  }
  return {
    bgTop: '#09101d',
    bgBottom: '#05080f',
    gridMajor: '#1e293b',
    gridMinor: '#0f172a',
    hemiSky: '#e2e8f0',
    hemiGround: '#0f172a',
    hemiIntensity: 0.85,
    envIntensity: 0.58,
    exposure: 1.08,
    edgeColor: '#64748b',
    edgeOpacity: 0.54,
    substrateEdgeColor: '#115e59',
    dielectricEdgeColor: '#475569',
    silverHousingColor: '#cbd5e1',
    silverPostColor: '#f1f5f9',
    lightDielectricColor: '#f1f5f9',
  }
}

const _tmpColor = new THREE.Color()

/**
 * Adapts bright silver / white-metal PBR albedo for Cleanroom Light studio contrast (P1-04).
 * Deepens low-chroma high-luminance metallic parts (silver housing, posts, screws) to cool
 * steel-gray (`#8899ad` / `#94a3b8`) in light mode while leaving copper/gold/brass/dielectrics intact.
 */
export function resolveThemedMaterialColor(
  baseColorHex: string,
  metalness: number,
  theme: UiTheme,
): string {
  if (theme !== 'light') {
    return baseColorHex
  }
  _tmpColor.set(baseColorHex)
  const r = _tmpColor.r
  const g = _tmpColor.g
  const b = _tmpColor.b
  const maxC = Math.max(r, g, b)
  const minC = Math.min(r, g, b)
  const chroma = maxC - minC
  const lum = 0.5 * (maxC + minC)
  if (metalness >= 0.65) {
    // Match neutral/cool bright silver tones (linear sRGB equivalent: ~#cbd5e1..#ffffff)
    if (chroma <= 0.24 && lum >= 0.52) {
      const cfg = getThreeStudioTheme('light')
      return lum >= 0.76 ? cfg.silverPostColor : cfg.silverHousingColor
    }
    return baseColorHex
  }
  if (metalness <= 0.25 && chroma <= 0.16 && lum >= 0.78) {
    // Give bright white PTFE / Quartz / Alumina dielectrics subtle slate-ivory contrast in Cleanroom Light
    const cfg = getThreeStudioTheme('light')
    return lum >= 0.88 ? cfg.lightDielectricColor : '#cbd5e1'
  }
  return baseColorHex
}

/**
 * Applies theme-appropriate albedo to a Three.js MeshStandardMaterial using its stored baseColorHex.
 */
export function applyThemeMaterialColor(
  material: THREE.MeshStandardMaterial,
  theme: UiTheme,
): void {
  const baseHex =
    typeof material.userData?.baseColorHex === 'string'
      ? material.userData.baseColorHex
      : `#${material.color.getHexString()}`
  if (typeof material.userData?.baseColorHex !== 'string') {
    material.userData.baseColorHex = baseHex
  }
  const targetHex = resolveThemedMaterialColor(baseHex, material.metalness, theme)
  material.color.set(targetHex)
  material.needsUpdate = true
}

/**
 * Resolves live `--vp3d-bg-top` / `--vp3d-bg-bot` CSS custom properties when available
 * and aligned with the requested `theme`, falling back cleanly to `getThreeStudioTheme(theme)`.
 */
export function resolveStudioGradientStops(
  theme: UiTheme,
  container?: HTMLElement | null,
): { bgTop: string; bgBottom: string } {
  const cfg = getThreeStudioTheme(theme)
  if (typeof document === 'undefined' || typeof window === 'undefined') {
    return { bgTop: cfg.bgTop, bgBottom: cfg.bgBottom }
  }
  const rootEl = document.documentElement
  const domThemeAttr = rootEl?.getAttribute('data-theme')
  const domMatchesTheme =
    domThemeAttr === theme || (!domThemeAttr && theme === 'dark')
  if (!domMatchesTheme || typeof window.getComputedStyle !== 'function') {
    return { bgTop: cfg.bgTop, bgBottom: cfg.bgBottom }
  }
  const style = window.getComputedStyle(container ?? rootEl)
  const cssTop = style.getPropertyValue('--vp3d-bg-top').trim()
  const cssBot = style.getPropertyValue('--vp3d-bg-bot').trim()
  return {
    bgTop: cssTop || cfg.bgTop,
    bgBottom: cssBot || cfg.bgBottom,
  }
}

/**
 * Builds a studio radial-gradient CanvasTexture for Three.js scene.background,
 * synced with computed CSS `--vp3d-bg-top` / `--vp3d-bg-bot`.
 * Falls back to solid THREE.Color in headless environments without 2D canvas.
 */
export function createStudioBackground(
  theme: UiTheme,
  container?: HTMLElement | null,
): THREE.Texture | THREE.Color {
  const { bgTop, bgBottom } = resolveStudioGradientStops(theme, container)
  if (typeof document === 'undefined') {
    return new THREE.Color(bgBottom)
  }
  const canvas = document.createElement('canvas')
  canvas.width = 256
  canvas.height = 256
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    return new THREE.Color(bgBottom)
  }
  const grad = ctx.createRadialGradient(128, 108, 18, 128, 128, 185)
  grad.addColorStop(0, bgTop)
  grad.addColorStop(1, bgBottom)
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 256, 256)

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.needsUpdate = true
  return tex
}
