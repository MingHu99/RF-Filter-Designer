/**
 * Unified 3D CAD Part-ID Semantic Parser & Live Screw Kinematic Binder.
 *
 * Maps `part.id` strings across all 15 parametric RF filter families
 * (coaxial inline/open-channel/folded/box-grid/cul-de-sac/CT, SIW, rectangular &
 * circular waveguide, dielectric resonator, bandstop coax/microstrip, 3-port diplexer,
 * and all 8 microstrip planar topologies) into normalized 1-based semantic targets.
 */

export type Semantic3DTarget =
  | { kind: 'resonator'; index: number }
  | { kind: 'coupling'; pair: [number, number] }
  | { kind: 'port'; index: number }

export interface PartIdParseContext {
  filterKind?: string
  order?: number
  lowOrder?: number
}

export type ScrewKinematicBinding =
  | { kind: 'resonator_screw'; index: number }
  | { kind: 'coupling_screw'; pair: [number, number]; pairKey: string }

function makeCouplingPair(a: number, b: number): Semantic3DTarget | null {
  if (!Number.isInteger(a) || !Number.isInteger(b) || a < 1 || b < 1 || a === b) {
    return null
  }
  return {
    kind: 'coupling',
    pair: a < b ? [a, b] : [b, a],
  }
}

function makeResonator(idx: number): Semantic3DTarget | null {
  if (!Number.isInteger(idx) || idx < 1) return null
  return { kind: 'resonator', index: idx }
}

function makePort(idx: number): Semantic3DTarget | null {
  if (!Number.isInteger(idx) || idx < 1) return null
  return { kind: 'port', index: idx }
}

const NON_SEMANTIC_PREFIXES = [
  'housing_',
  'dr_housing_',
  'dip_housing_lid',
  'diplexer_lid_top',
  'diplexer_floor',
  'diplexer_wall_',
  'diplexer_t_junction_support',
  'bs_bus_',
  'bs_through_bus_rod',
  'bs_ms_gnd',
  'bs_ms_substrate',
  'bs_ms_through_line',
  'ground_plane',
  'dielectric_substrate',
  'cpwg_',
  'shield_enclosure_lid',
  'shield_wall_',
  'siw_via_fence',
  'wg_floor',
  'wg_wall_',
  'wg_lid_top',
  'wg_center_stub_septum',
  'wg_center_pillar_',
  'wg_center_solid_',
  'wg_circ_cradle_base',
  'dr_center_pillar_',
  'dr_center_wall_',
  'center_pillar_',
  'center_wall_',
  'apex_filler_',
  'apex_septum_',
  'ct_filler_',
  'ct_pillar_',
  'cds_pillar_',
  'lid_bolt_',
] as const

/**
 * Parse a `PartMesh3D` identifier into a normalized 1-based `Semantic3DTarget`,
 * or `null` for passive structural parts (housing, lids, floor, substrate, fasteners).
 */
export function parsePartIdSemantics(
  partId: string,
  ctx?: PartIdParseContext,
): Semantic3DTarget | null {
  const id = (partId ?? '').trim().toLowerCase()
  if (!id) return null

  // Uncoupled solid partition walls & cavity corner fillets are structural housing
  if (id.endsWith('_solid')) return null
  if (/^cavity_\d+_(?:corner|fillet)_/.test(id)) return null
  if (/^bs_cav_\d+_(?:wall|floor|lid)/.test(id)) return null

  for (const prefix of NON_SEMANTIC_PREFIXES) {
    if (id === prefix || id.startsWith(prefix)) {
      return null
    }
  }

  // -------------------------------------------------------------------------
  // 1. Ports (1-based: Port 1, Port 2, and Diplexer Port 3)
  // -------------------------------------------------------------------------
  if (
    id === 'port_in' ||
    id.startsWith('port_in_') ||
    id === 'coupled_arm_in' ||
    id === 'tap_riser_in' ||
    id.startsWith('tap_riser_in_') ||
    id === 'tap_arm_in' ||
    id.startsWith('tap_arm_in_')
  ) {
    return makePort(1)
  }
  if (
    id === 'port_out' ||
    id.startsWith('port_out_') ||
    id === 'coupled_arm_out' ||
    id === 'tap_riser_out' ||
    id.startsWith('tap_riser_out_') ||
    id === 'tap_arm_out' ||
    id.startsWith('tap_arm_out_')
  ) {
    return makePort(2)
  }
  const mFeedInOut =
    /^(?:feedthrough|tap_probe|tap_loop|tap_bracket|loop_bracket|feed_line|feed_taper)_(in|out)(?:_|$)/.exec(
      id,
    )
  if (mFeedInOut) {
    return makePort(mFeedInOut[1] === 'in' ? 1 : 2)
  }
  if (id === 'wg_folded_flange_neg_y') {
    return makePort(2)
  }
  if (
    id === 'diplexer_t_junction_bar' ||
    id.startsWith('diplexer_manifold_branch_') ||
    id.startsWith('diplexer_low_entry_iris_') ||
    id.startsWith('diplexer_high_entry_iris_') ||
    id.startsWith('wg_folded_flange_')
  ) {
    return makePort(1)
  }

  const mDipPort = /^diplexer_port([1-9]\d*)(?:_|$)/.exec(id)
  if (mDipPort) {
    return makePort(Number(mDipPort[1]))
  }

  const mCircStub = /^wg_circ_stub_([1-9]\d*)(?:_cut)?$/.exec(id)
  if (mCircStub) {
    return makePort(Number(mCircStub[1]))
  }

  const mNumberedPort =
    /^(?:dr_|bs_|wg_circ_|wg_|siw_|ms_)?port_?([1-9]\d*)(?:_|$)/.exec(id)
  if (mNumberedPort) {
    return makePort(Number(mNumberedPort[1]))
  }

  const mNumberedFeed =
    /^(?:feedthrough|tap_riser|tap_arm|tap_probe|tap_loop|tap_bracket|loop_bracket|siw_feed|ms_feed|feed_line|feed_taper)_?([1-9]\d*)(?:_|$)/.exec(
      id,
    )
  if (mNumberedFeed) {
    return makePort(Number(mNumberedFeed[1]))
  }

  // -------------------------------------------------------------------------
  // 2. Inter-Resonator & Cross-Coupling Elements
  // -------------------------------------------------------------------------
  const mDipLoIris = /^diplexer_low_iris_(\d+)_(\d+)(?:_|$)/.exec(id)
  if (mDipLoIris) {
    return makeCouplingPair(Number(mDipLoIris[1]), Number(mDipLoIris[2]))
  }

  const mDipHiIris = /^diplexer_high_iris_(\d+)_(\d+)(?:_|$)/.exec(id)
  if (mDipHiIris) {
    const off = ctx?.lowOrder ?? 0
    return makeCouplingPair(off + Number(mDipHiIris[1]), off + Number(mDipHiIris[2]))
  }

  const mTwoIdxCoupling =
    /^(?:iris_coupling_screw|cross_coupling_screw|box_coupling_screw|cds_coupling_screw|ct_coupling_screw|cross_iris|cross_probe|cross_bushing|cross_bridge|box_iris|box_rail_wall|cds_iris_x|cds_iris_y|cds_wall_x|cds_wall_y|ct_iris_x|ct_iris_y|ct_wall_x|ct_wall_y|dr_iris|dr_cross_iris|dr_cross_probe|dr_cross_bushing|wg_turnaround_iris|wg_cross_iris|wg_cross_cap_probe|siw_iris|siw_cross_slot|iris_wall)_(\d+)_(\d+)(?:_|$)/.exec(
      id,
    )
  if (mTwoIdxCoupling) {
    return makeCouplingPair(Number(mTwoIdxCoupling[1]), Number(mTwoIdxCoupling[2]))
  }

  const mSeqCoaxIris = /^iris_wall_(\d+)(?:_[a-z]+)*$/.exec(id)
  if (mSeqCoaxIris) {
    const k = Number(mSeqCoaxIris[1])
    return makeCouplingPair(k, k + 1)
  }

  // Waveguide inductive irises: index 1 is input I/O iris, order+1 is output I/O iris, 2..order are [k-1, k]
  const mWgIris = /^(?:wg_iris(?:_back|_front)?|wg_circ_iris)_(\d+)$/.exec(id)
  if (mWgIris) {
    const k = Number(mWgIris[1])
    if (k === 1) return makePort(1)
    if (ctx?.order && ctx.order >= 2 && k === ctx.order + 1) return makePort(2)
    return makeCouplingPair(k - 1, k)
  }

  // SIW top-metal capacitive cross-coupling slots
  const mSiwSlot = /^siw_cross_slot_(\d+)$/.exec(id)
  if (mSiwSlot) {
    const k = Number(mSiwSlot[1])
    if (ctx?.order === 3) return makeCouplingPair(1, 3)
    if (ctx?.order && ctx.order >= 4) {
      const hi = ctx.order + 1 - k
      return hi > k ? makeCouplingPair(k, hi) : makeCouplingPair(1, ctx.order)
    }
    return makeCouplingPair(k, k + 3)
  }

  // -------------------------------------------------------------------------
  // 3. Resonators, Tuning Screws, & Reactive Filter Stages
  // -------------------------------------------------------------------------
  const mDipLoRes = /^(?:diplexer_low_res|dip_low_tuning_screw)_(\d+)$/.exec(id)
  if (mDipLoRes) {
    return makeResonator(Number(mDipLoRes[1]))
  }

  const mDipHiRes = /^(?:diplexer_high_res|dip_high_tuning_screw)_(\d+)$/.exec(id)
  if (mDipHiRes) {
    const off = ctx?.lowOrder ?? 0
    return makeResonator(off + Number(mDipHiRes[1]))
  }

  const mRes =
    /^(?:resonator|tuning_screw|top_load_ceramic|dr_puck|dr_support|dr_tuner_disc|dr_tuner_stem|bs_resonator|bs_tuning_screw|bs_ms_stub|bs_iris|siw_cavity_top|hairpin|open_loop|interdigital|stub_lc_resonator|ground_via|lpf_section|ind_line|radial_hub|radial_stub|t_stub_hub|t_stub_cap|loop_inductor|shunt_cap_pad)_(\d+)(?:_|$)/.exec(
      id,
    )
  if (mRes) {
    return makeResonator(Number(mRes[1]))
  }

  const mCircWgCav =
    /^wg_circ_cav_(\d+)_(?:barrel(?:_cut)?|tuner_v(?:_seat)?|tuner_h(?:_seat)?|tuner_45)$/.exec(
      id,
    )
  if (mCircWgCav) {
    return makeResonator(Number(mCircWgCav[1]))
  }

  return null
}

/**
 * Return true when `partId` is a circular-waveguide radial tuning screw split around
 * an un-bored barrel wall (requires wall-pinned split kinematics instead of rigid Z translation).
 */
export function isSplitBarrelScrewPart(partId: string): boolean {
  const id = (partId ?? '').trim().toLowerCase()
  return /^wg_circ_cav_\d+_tuner_v$/.test(id)
}

/**
 * Identify whether a 3D part represents a Z-axis movable tuning or coupling screw
 * for 60fps client-side slider kinematics.
 */
export function parseScrewPartBinding(
  partId: string,
  ctx?: PartIdParseContext,
): ScrewKinematicBinding | null {
  const id = (partId ?? '').trim().toLowerCase()
  if (!id) return null

  const mResScrew = /^(?:tuning_screw|dr_tuner_disc|dr_tuner_stem|bs_tuning_screw)_(\d+)$/.exec(id)
  if (mResScrew) {
    const index = Number(mResScrew[1])
    return index >= 1 ? { kind: 'resonator_screw', index } : null
  }

  const mCircV = /^wg_circ_cav_(\d+)_tuner_v$/.exec(id)
  if (mCircV) {
    const index = Number(mCircV[1])
    return index >= 1 ? { kind: 'resonator_screw', index } : null
  }

  const mDipLo = /^dip_low_tuning_screw_(\d+)$/.exec(id)
  if (mDipLo) {
    const index = Number(mDipLo[1])
    return index >= 1 ? { kind: 'resonator_screw', index } : null
  }

  const mDipHi = /^dip_high_tuning_screw_(\d+)$/.exec(id)
  if (mDipHi) {
    const off = ctx?.lowOrder ?? 0
    const index = off + Number(mDipHi[1])
    return index >= 1 ? { kind: 'resonator_screw', index } : null
  }

  const mCoupScrew =
    /^(?:iris_coupling_screw|cross_coupling_screw|box_coupling_screw|cds_coupling_screw|ct_coupling_screw|wg_cross_cap_probe)_(\d+)_(\d+)$/.exec(
      id,
    )
  if (mCoupScrew) {
    const a = Number(mCoupScrew[1])
    const b = Number(mCoupScrew[2])
    if (a >= 1 && b >= 1 && a !== b) {
      const pair: [number, number] = a < b ? [a, b] : [b, a]
      return {
        kind: 'coupling_screw',
        pair,
        pairKey: `${pair[0]}-${pair[1]}`,
      }
    }
  }

  return null
}

export function semanticTargetsEqual(
  a: Semantic3DTarget | null,
  b: Semantic3DTarget | null,
): boolean {
  if (a === b) return true
  if (!a || !b || a.kind !== b.kind) return false
  if (a.kind === 'resonator' && b.kind === 'resonator') return a.index === b.index
  if (a.kind === 'port' && b.kind === 'port') return a.index === b.index
  if (a.kind === 'coupling' && b.kind === 'coupling') {
    const aLo = Math.min(a.pair[0], a.pair[1])
    const aHi = Math.max(a.pair[0], a.pair[1])
    const bLo = Math.min(b.pair[0], b.pair[1])
    const bHi = Math.max(b.pair[0], b.pair[1])
    return aLo === bLo && aHi === bHi
  }
  return false
}

export function matchesSemanticHover(
  target: Semantic3DTarget | null,
  hoveredResonatorIdx: number | null | undefined,
  hoveredCouplingPair: [number, number] | null | undefined,
  hoveredPortIdx?: number | null | undefined,
): boolean {
  if (!target) return false
  if (
    target.kind === 'resonator' &&
    typeof hoveredResonatorIdx === 'number' &&
    target.index === hoveredResonatorIdx
  ) {
    return true
  }
  if (target.kind === 'coupling' && hoveredCouplingPair) {
    const lo = Math.min(hoveredCouplingPair[0], hoveredCouplingPair[1])
    const hi = Math.max(hoveredCouplingPair[0], hoveredCouplingPair[1])
    if (target.pair[0] === lo && target.pair[1] === hi) {
      return true
    }
  }
  if (
    target.kind === 'port' &&
    typeof hoveredPortIdx === 'number' &&
    target.index === hoveredPortIdx
  ) {
    return true
  }
  return false
}
