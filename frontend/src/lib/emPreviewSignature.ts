/**
 * Geometry-preview signature helpers for the EM workbench.
 *
 * Screw depth values (`irisScrewDepthsByPair`, `irisCouplingScrewDepthMm`) are applied
 * client-side in Filter3DViewer via `syncLiveScrewTranslations`, so they must not force
 * a full backend `/geometry/preview` rebuild + Three.js scene reconstruction.
 */

import type { CavityDesignConfig } from '../store/cavityInvariants'

export function computeCavityPreviewSignature(cavityConfig: CavityDesignConfig): string {
  const {
    irisScrewDepthsByPair: _irisScrewDepthsByPair,
    irisCouplingScrewDepthMm: _irisCouplingScrewDepthMm,
    ...previewGeometry
  } = cavityConfig
  return JSON.stringify(previewGeometry)
}
