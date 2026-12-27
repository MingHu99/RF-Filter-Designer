"""Substrate Integrated Waveguide (SIW) Cavity Filter Synthesis Engine.

Supports three engineering SIW cavity geometries with exact electromagnetic mode physics,
Xu-Wu / Bozzi via-fence wall corrections, roughness-corrected unloaded Q_u, arbitrary system
impedance Z0 feed transitions (Microstrip Taper, GCPW, Coaxial Probe), inline/folded/triplet
topologies (including cross-coupling for transmission zeros), and integrated PCB DFM checks:

  1. ``rectangular`` — TE101 SIW cavity + Marcuvitz inductive iris windows
  2. ``circular``    — TM010 circular SIW cavity (highest planar Q_u, 1.59x spurious-free)
  3. ``hexagonal``   — Regular hexagonal honeycomb SIW cavity (compact CT/CQ multi-TZ packing)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

def brentq(*args: Any, **kwargs: Any) -> Any:
    from scipy.optimize import brentq as _brentq

    return _brentq(*args, **kwargs)

from app.core.dimension import microstrip_synthesize_width
from app.core.matrix import CouplingMatrix
from app.core.substrate_catalog import (
    effective_surface_resistance_ohm,
    resolve_substrate,
)
from app.core.dfm_pcb import ProcessTier, evaluate_siw_dfm_rules

C0 = 299_792_458.0
ETA0 = 376.730313668
P01_BESSEL = 2.4048255576957728  # TM010 circular cutoff (first zero of J_0)
P11_BESSEL = 3.8317059702075125  # TM110 next circular mode (first zero of J_1)
HEX_EQ_RADIUS_RATIO = 0.9094  # R_eff / a_hex for regular hexagon Dirichlet fundamental mode

SiwCavityShape = Literal["rectangular", "circular", "hexagonal"]
SiwFeedType = Literal["microstrip_taper", "gcpw_taper", "coax_probe"]
SiwLayoutType = Literal["inline", "folded_cq", "triplet_ct", "box_grid", "cul_de_sac"]


def _detect_siw_layout(
    m: Any,
    n: int,
    cross_pairs: list[tuple[int, int, float]],
) -> tuple[SiwLayoutType, tuple[list[int], list[tuple[int, int]]] | None]:
    """Classify coupling matrix into exact physical SIW multi-row layout."""
    if not cross_pairs:
        return "inline", None

    # 1. Box / Extended Box: even N >= 4, all cross pairs satisfy |j - i| == 2, inter-column M[2c, 2c+1] == 0
    if (
        n >= 4
        and (n % 2 == 0)
        and all(abs(j - i) == 2 for i, j, _ in cross_pairs)
        and all(abs(float(m[2 * c, 2 * c + 1])) <= 1e-4 for c in range(1, n // 2))
    ):
        return "box_grid", None

    # 2. Cul-de-Sac: even N >= 4, central pocket link M[m_half, m_half+1] == 0, edges inside staggered 3-row quartet
    if n >= 4 and (n % 2 == 0):
        m_half = n // 2
        c_l, p_t, p_b, c_r = m_half - 1, m_half, m_half + 1, m_half + 2
        if abs(float(m[p_t, p_b])) <= 1e-4:
            cds_allowed: set[tuple[int, int]] = {(c_l, p_t), (c_l, p_b), (c_l, c_r), (p_t, c_r), (p_b, c_r)}
            for k in range(1, c_l):
                cds_allowed.add((k, k + 1))
            for k in range(c_r, n):
                cds_allowed.add((k, k + 1))
            active_edges = {
                (i, j)
                for i in range(1, n + 1)
                for j in range(i + 1, n + 1)
                if abs(float(m[i, j])) > 1e-4
            }
            if active_edges <= cds_allowed and ((c_l, p_b) in active_edges or (p_t, c_r) in active_edges):
                return "cul_de_sac", None

    # 3. Cascaded Triplet (CT): N >= 3, all cross pairs have j - i == 2 with non-overlapping apexes
    if n >= 3 and all(j - i == 2 for i, j, _ in cross_pairs):
        apex_list = sorted({i for i, _, _ in cross_pairs})  # 0-based apex indices: (i-1)+1 = i
        ct_ok = True
        for ap in apex_list:
            if ap < 1 or ap > n - 2:
                ct_ok = False
                break
            if abs(float(m[ap, ap + 1])) <= 1e-4 or abs(float(m[ap + 1, ap + 2])) <= 1e-4:
                ct_ok = False
                break
        if ct_ok and all(apex_list[k + 1] - apex_list[k] >= 2 for k in range(len(apex_list) - 1)):
            apex_set = set(apex_list)
            base_order = [idx for idx in range(n) if idx not in apex_set]
            col_of = {res_i: col for col, res_i in enumerate(base_order)}
            apex_entries: list[tuple[int, int]] = []
            for ap in apex_list:
                c_left = col_of.get(ap - 1)
                c_right = col_of.get(ap + 1)
                if c_left is None or c_right is None or c_right != c_left + 1:
                    ct_ok = False
                    break
                apex_entries.append((ap, c_left))
            if ct_ok:
                return "triplet_ct", (base_order, apex_entries)

    # 4. Canonical Folded / CQ (even 2xK or odd centered-apex N >= 4)
    if n >= 4:
        return "folded_cq", None

    return "inline", None


@dataclass(frozen=True)
class SiwFeedTransition:
    """Synthesized external Z0-to-SIW feed transition dimensions."""

    feed_type: SiwFeedType
    z0_ohm: float
    feed_width_mm: float
    feed_length_mm: float
    taper_width_mm: float
    taper_length_mm: float
    cpw_gap_mm: float = 0.0
    probe_diameter_mm: float = 0.0
    antipad_diameter_mm: float = 0.0
    probe_inset_mm: float = 0.0
    target_z0_ohm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feed_type": self.feed_type,
            "z0_ohm": round(self.z0_ohm, 3),
            "target_z0_ohm": round(self.target_z0_ohm if self.target_z0_ohm is not None else self.z0_ohm, 3),
            "feed_width_mm": round(self.feed_width_mm, 4),
            "feed_length_mm": round(self.feed_length_mm, 4),
            "taper_width_mm": round(self.taper_width_mm, 4),
            "taper_length_mm": round(self.taper_length_mm, 4),
            "cpw_gap_mm": round(self.cpw_gap_mm, 4),
            "probe_diameter_mm": round(self.probe_diameter_mm, 4),
            "antipad_diameter_mm": round(self.antipad_diameter_mm, 4),
            "probe_inset_mm": round(self.probe_inset_mm, 4),
        }


@dataclass(frozen=True)
class SiwCavityUnit:
    """Physical dimensions and placement for one SIW resonator cavity."""

    index: int
    center_x_mm: float
    center_y_mm: float
    width_siw_mm: float  # Rect: W_siw; Circ: 2*R_siw; Hex: 2*r_in_siw (flat-to-flat)
    length_siw_mm: float  # Rect: L_siw; Circ: 2*R_siw; Hex: 2*a_hex_siw (vertex-to-vertex)
    effective_dim_mm: float  # Rect: a_eff; Circ: R_eff; Hex: a_hex_eff
    via_wall_offset_mm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "center_x_mm": round(self.center_x_mm, 4),
            "center_y_mm": round(self.center_y_mm, 4),
            "width_siw_mm": round(self.width_siw_mm, 4),
            "length_siw_mm": round(self.length_siw_mm, 4),
            "effective_dim_mm": round(self.effective_dim_mm, 4),
            "via_wall_offset_mm": round(self.via_wall_offset_mm, 4),
        }


@dataclass(frozen=True)
class SiwCouplingAperture:
    """Coupling window (inductive iris) or cross-coupling slot between two SIW cavities."""

    i: int  # 0 = Source, 1..N = cavity, N+1 = Load
    j: int
    m_ij: float
    kind: Literal["io_iris", "main_iris", "cross_iris", "cross_slot"]
    aperture_width_mm: float
    slot_length_mm: float = 0.0
    slot_width_mm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "i": self.i,
            "j": self.j,
            "m_ij": round(self.m_ij, 5),
            "kind": self.kind,
            "aperture_width_mm": round(self.aperture_width_mm, 4),
            "slot_length_mm": round(self.slot_length_mm, 4),
            "slot_width_mm": round(self.slot_width_mm, 4),
        }


@dataclass(frozen=True)
class SiwFilterSynthResult:
    """Complete parametric SIW bandpass filter synthesis result."""

    order: int
    cavity_shape: SiwCavityShape
    layout: SiwLayoutType
    center_freq_mhz: float
    bandwidth_mhz: float
    z0_ohm: float
    substrate: dict[str, Any]
    via_diameter_mm: float
    via_pitch_mm: float
    cutoff_dominant_mhz: float
    spurious_mode_mhz: float
    spurious_ratio: float
    lambda_d_mm: float
    lambda_g_mm: float
    unloaded_q: float
    estimated_il_db: float
    cavities: tuple[SiwCavityUnit, ...]
    apertures: tuple[SiwCouplingAperture, ...]
    feed: SiwFeedTransition
    dfm: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "cavity_shape": self.cavity_shape,
            "layout": self.layout,
            "center_freq_mhz": round(self.center_freq_mhz, 3),
            "bandwidth_mhz": round(self.bandwidth_mhz, 3),
            "z0_ohm": round(self.z0_ohm, 3),
            "substrate": dict(self.substrate),
            "via_diameter_mm": round(self.via_diameter_mm, 4),
            "via_pitch_mm": round(self.via_pitch_mm, 4),
            "cutoff_dominant_mhz": round(self.cutoff_dominant_mhz, 2),
            "spurious_mode_mhz": round(self.spurious_mode_mhz, 2),
            "spurious_ratio": round(self.spurious_ratio, 3),
            "lambda_d_mm": round(self.lambda_d_mm, 4),
            "lambda_g_mm": round(self.lambda_g_mm, 4),
            "unloaded_q": round(self.unloaded_q, 1),
            "estimated_il_db": round(self.estimated_il_db, 3),
            "cavities": [c.to_dict() for c in self.cavities],
            "apertures": [a.to_dict() for a in self.apertures],
            "feed": self.feed.to_dict(),
            "dfm": self.dfm,
        }


def recommend_siw_via_params(
    center_freq_mhz: float,
    er: float,
    height_mm: float,
    process_tier: ProcessTier = "rf_precision_pcb",
) -> tuple[float, float]:
    """Recommend DRC-clean PCB metalized via diameter d and center-to-center pitch p (mm)."""
    lambda_d_mm = (C0 / (max(center_freq_mhz, 100.0) * 1e6 * math.sqrt(max(er, 1.0)))) * 1e3
    min_d = {"standard_pcb": 0.25, "rf_precision_pcb": 0.20, "thin_film": 0.10}[process_tier]
    max_ar = {"standard_pcb": 7.5, "rf_precision_pcb": 9.0, "thin_film": 5.5}[process_tier]
    min_wall = {"standard_pcb": 0.22, "rf_precision_pcb": 0.20, "thin_film": 0.08}[process_tier]

    # Target d ~ 0.065 * lambda_d bounded by PCB drill & aspect ratio limits
    d_target = max(min_d, height_mm / max_ar, min(0.80, 0.065 * lambda_d_mm))
    # Snap to standard 0.05 mm PCB drill increment
    d = max(min_d, round(d_target * 20.0) / 20.0)
    # Pitch satisfies both p <= 1.85 * d (low EM leakage) and p - d >= min_wall (no drill breakout)
    p_lo = d + min_wall
    p_hi = max(p_lo, 1.85 * d)
    p_raw = max(p_lo, min(p_hi, 1.65 * d))
    p = max(p_lo, round(p_raw * 20.0) / 20.0)
    return round(d, 4), round(p, 4)


def _solve_marcuvitz_iris_width(k_over_z0: float, a_eff_mm: float, lambda_0_mm: float, lambda_g_mm: float) -> tuple[float, float]:
    """Invert Marcuvitz symmetric inductive iris reactance for aperture width w (mm) and phase loading phi (rad)."""
    k_clamped = max(1e-4, min(0.94, abs(k_over_z0)))
    x_z0 = k_clamped / (1.0 - k_clamped * k_clamped)
    phi_rad = -math.atan(2.0 * x_z0)

    def _err(w_mm: float) -> float:
        ang = math.pi * w_mm / (2.0 * a_eff_mm)
        t = math.tan(ang)
        x_calc = (a_eff_mm / lambda_g_mm) * (t * t) * (1.0 + (1.0 / 6.0) * (math.pi * w_mm / lambda_0_mm) ** 2)
        return x_calc - x_z0

    w_lo = 0.04 * a_eff_mm
    w_hi = 0.92 * a_eff_mm
    if _err(w_lo) >= 0.0:
        return w_lo, phi_rad
    if _err(w_hi) <= 0.0:
        return w_hi, phi_rad
    return float(brentq(_err, w_lo, w_hi, xtol=1e-6)), phi_rad


def _synthesize_siw_feed(
    *,
    feed_type: SiwFeedType,
    z0_ohm: float,
    er: float,
    height_mm: float,
    copper_thickness_mm: float,
    center_freq_mhz: float,
    a_eff_mm: float,
    lambda_d_mm: float,
    lambda_g_mm: float,
    q_ext: float,
    min_gap_mm: float | None = None,
) -> SiwFeedTransition:
    """Synthesize Z0-matched Microstrip Taper, GCPW Taper, or Coaxial Probe transition into SIW."""
    ms_z0 = microstrip_synthesize_width(z0_ohm, height_mm, er, center_freq_mhz, copper_thickness_mm)
    w_feed = ms_z0.width_mm
    l_feed = max(0.8, min(6.0, 0.35 * ms_z0.lambda_g_mm))

    # Deslandes-Wu SIW equivalent wave impedance Z_siw (Ohm) -> match via linear microstrip taper
    z_siw = (math.pi**2 / 8.0) * (height_mm / max(a_eff_mm, 1e-3)) * (ETA0 / math.sqrt(er)) * (lambda_g_mm / lambda_d_mm)
    z_mid = math.sqrt(max(10.0, z0_ohm * max(z_siw, 8.0)))
    try:
        ms_taper = microstrip_synthesize_width(z_mid, height_mm, er, center_freq_mhz, copper_thickness_mm)
        w_taper_raw = ms_taper.width_mm
    except Exception:
        w_taper_raw = 1.8 * w_feed
    w_taper = max(1.25 * w_feed, min(0.68 * a_eff_mm, w_taper_raw))
    l_taper = max(0.6, min(0.55 * lambda_g_mm, 0.40 * lambda_g_mm))

    if feed_type == "microstrip_taper":
        return SiwFeedTransition(
            feed_type="microstrip_taper",
            z0_ohm=z0_ohm,
            feed_width_mm=w_feed,
            feed_length_mm=l_feed,
            taper_width_mm=w_taper,
            taper_length_mm=l_taper,
        )
    if feed_type == "gcpw_taper":
        # Grounded CPW: narrower center strip + symmetric side gaps respecting PCB etching floor
        min_etch = max(0.025, float(min_gap_mm) if min_gap_mm is not None and min_gap_mm > 0.0 else 0.08)
        cpw_gap = max(min_etch, min(0.45, 0.35 * height_mm))
        w_cpw = max(min_etch, 0.88 * w_feed)
        return SiwFeedTransition(
            feed_type="gcpw_taper",
            z0_ohm=z0_ohm,
            feed_width_mm=w_cpw,
            feed_length_mm=l_feed,
            taper_width_mm=w_taper,
            taper_length_mm=0.85 * l_taper,
            cpw_gap_mm=cpw_gap,
        )
    # Coaxial probe feed through bottom ground with PTFE-insulated (er=2.1) launch barrel
    # and cavity-bounded anti-pad isolation ring so antipad never breaches the SIW via wall.
    er_coax = 2.1  # Standard SMA / 2.92mm / GPPO PTFE coaxial launch dielectric
    ba_ratio = math.exp(z0_ohm * math.sqrt(er_coax) / 60.0)
    pin_d = 0.30 if center_freq_mhz >= 25000.0 else (0.64 if center_freq_mhz >= 10000.0 else 1.27)
    # Probe inset from cavity wall scales inversely with sqrt(Q_ext) (closer to center = stronger coupling)
    inset_frac = max(0.18, min(0.42, 0.18 + 0.22 / math.sqrt(max(q_ext / 15.0, 0.4))))
    inset_mm = inset_frac * a_eff_mm
    max_antipad = max(0.35, min(0.42 * a_eff_mm, 1.50 * inset_mm))
    antipad_d = pin_d * ba_ratio
    if antipad_d > max_antipad:
        antipad_d = max_antipad
        pin_d = max(0.10, antipad_d / ba_ratio)
    actual_z0 = (60.0 / math.sqrt(er_coax)) * math.log(max(antipad_d / max(pin_d, 1e-6), 1.05))
    return SiwFeedTransition(
        feed_type="coax_probe",
        z0_ohm=actual_z0,
        target_z0_ohm=z0_ohm,
        feed_width_mm=pin_d,
        feed_length_mm=0.0,
        taper_width_mm=0.0,
        taper_length_mm=0.0,
        probe_diameter_mm=pin_d,
        antipad_diameter_mm=antipad_d,
        probe_inset_mm=inset_mm,
    )


def synthesize_siw_filter(
    cm: CouplingMatrix,
    *,
    center_freq_mhz: float = 28000.0,
    bandwidth_mhz: float = 1400.0,
    cavity_shape: SiwCavityShape = "rectangular",
    substrate_preset: str = "rogers_5880",
    er: float | None = None,
    tan_d: float | None = None,
    height_mm: float | None = None,
    copper_thickness_mm: float | None = None,
    roughness_id: str | None = None,
    roughness_rq_um: float | None = None,
    z0_ohm: float = 50.0,
    via_diameter_mm: float | None = None,
    via_pitch_mm: float | None = None,
    feed_type: SiwFeedType = "microstrip_taper",
    process_tier: ProcessTier = "rf_precision_pcb",
    min_gap_mm: float | None = None,
) -> SiwFilterSynthResult:
    """Synthesize a complete Rectangular, Circular, or Hexagonal SIW bandpass filter from a coupling matrix."""
    if center_freq_mhz <= 0.0 or bandwidth_mhz <= 0.0:
        raise ValueError("center_freq_mhz and bandwidth_mhz must be positive.")
    if not (15.0 <= z0_ohm <= 150.0):
        raise ValueError(f"System impedance z0_ohm must be in [15, 150] Ohm, got {z0_ohm}.")

    sub = resolve_substrate(
        substrate_preset,
        er=er,
        tan_d=tan_d,
        height_mm=height_mm,
        copper_thickness_mm=copper_thickness_mm,
        roughness_id=roughness_id,
        roughness_rq_um=roughness_rq_um,
    )
    eff_er = float(sub["er"])
    eff_tand = float(sub["tan_d"])
    eff_h = float(sub["height_mm"])
    eff_cu = float(sub["copper_thickness_mm"])
    sigma = float(sub["sigma_s_per_m"])
    rq_um = float(sub["roughness_rq_um"])

    rec_d, rec_p = recommend_siw_via_params(center_freq_mhz, eff_er, eff_h, process_tier=process_tier)
    d_via = float(via_diameter_mm) if via_diameter_mm is not None else rec_d
    p_via = float(via_pitch_mm) if via_pitch_mm is not None else max(d_via + 0.12, rec_p)
    if d_via <= 0.0 or p_via <= d_via:
        raise ValueError("Require via_pitch_mm > via_diameter_mm > 0.")

    n = cm.order
    m = cm.matrix
    fbw = bandwidth_mhz / center_freq_mhz
    f_hz = center_freq_mhz * 1e6
    lambda_0_mm = (C0 / f_hz) * 1e3
    lambda_d_mm = lambda_0_mm / math.sqrt(eff_er)
    rs_eff = effective_surface_resistance_ohm(center_freq_mhz, sigma, rq_um)
    eta_d = ETA0 / math.sqrt(eff_er)

    # Detect physical multi-row topology (inline / folded_cq / triplet_ct / box_grid / cul_de_sac)
    cross_pairs: list[tuple[int, int, float]] = []
    for i in range(1, n + 1):
        for j in range(i + 2, n + 1):
            val = float(m[i, j])
            if abs(val) > 1e-4:
                cross_pairs.append((i, j, val))

    layout, ct_layout_info = _detect_siw_layout(m, n, cross_pairs)

    # Bilateral & unilateral Xu-Wu / Bozzi via-wall corrections
    via_off_bilateral = 1.08 * (d_via * d_via) / p_via
    via_off_wall = 0.54 * (d_via * d_via) / p_via

    def _siw_detune_scale(m_ii: float) -> float:
        """Exact dimension scale f0 / f_i under Cameron's A(Omega) = M + Omega*U.

        Positive M_ii shifts cavity resonant frequency f_i lower, requiring a larger
        cavity dimension (length/radius) by factor 0.5*FBW*M_ii + sqrt(1 + (0.5*FBW*M_ii)^2).
        """
        hx = 0.5 * fbw * float(m_ii)
        return max(0.70, min(1.40, hx + math.sqrt(hx * hx + 1.0)))

    cavities: list[SiwCavityUnit] = []
    apertures: list[SiwCouplingAperture] = []

    if cavity_shape == "rectangular":
        # TE101 near-square cavity: w_eff = 0.72 * lambda_d -> fc_10 = 0.694 * f0, l_eff ~ 0.695 * lambda_d
        w_eff = 0.72 * lambda_d_mm
        fc_dom_mhz = (C0 / (2.0 * (w_eff * 1e-3) * math.sqrt(eff_er))) / 1e6
        lambda_g_mm = lambda_d_mm / math.sqrt(1.0 - (fc_dom_mhz / center_freq_mhz) ** 2)
        l_eff_nom = 0.5 * lambda_g_mm
        # Next mode TE102 / TE201
        f_te201 = (C0 / (2.0 * math.sqrt(eff_er))) * math.sqrt((2.0 / (w_eff * 1e-3)) ** 2 + (1.0 / (l_eff_nom * 1e-3)) ** 2) / 1e6
        f_te102 = (C0 / (2.0 * math.sqrt(eff_er))) * math.sqrt((1.0 / (w_eff * 1e-3)) ** 2 + (2.0 / (l_eff_nom * 1e-3)) ** 2) / 1e6
        spurious_mhz = min(f_te201, f_te102)

        # Unloaded Q_u for dielectric-filled TE101 rectangular cavity (Pozar Eq. 6.45 + tan_d)
        a_m, d_m, b_m = w_eff * 1e-3, l_eff_nom * 1e-3, eff_h * 1e-3
        k_res = math.pi * math.sqrt((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2)
        q_c = (
            ((k_res * a_m * d_m) ** 3 * b_m * eta_d)
            / (2.0 * (math.pi**2) * rs_eff * (2.0 * b_m * (a_m**3 + d_m**3) + a_m * d_m * (a_m**2 + d_m**2)))
        )
        q_u = 1.0 / (eff_tand + 1.0 / max(q_c, 1.0))

        # K-inverters & Marcuvitz inductive iris aperture widths (main chain 0-1, 1-2, ..., N-L)
        # Note: discrete via-fence aperture anchoring in siw_3d.py already aligns Stage-2 post
        # edges to w_ap - d/2 + Deslandes-Wu wall_offset (matching Stage-1 EqWall), so no
        # artificial shrinkage factor is applied here.
        w_scale = (lambda_g_mm / lambda_d_mm) ** 2 * fbw
        w_siw = w_eff + via_off_bilateral - 0.10 * (d_via * d_via) / max(w_eff, 1e-3)
        phis: list[float] = []
        for idx in range(n + 1):
            m_val = abs(float(m[0, 1])) if idx == 0 else (abs(float(m[n, n + 1])) if idx == n else abs(float(m[idx, idx + 1])))
            if idx not in (0, n) and m_val <= 1e-4:
                phis.append(0.0)
                continue
            if idx in (0, n):
                k_z0 = math.sqrt(0.5 * math.pi * w_scale) * m_val
                kind: Literal["io_iris", "main_iris", "cross_iris", "cross_slot"] = "io_iris"
                ii, jj = (0, 1) if idx == 0 else (n, n + 1)
            else:
                k_z0 = (0.5 * math.pi * w_scale) * m_val
                kind = "main_iris"
                ii, jj = idx, idx + 1
            w_ap_eff, phi_rad = _solve_marcuvitz_iris_width(k_z0, w_eff, lambda_d_mm, lambda_g_mm)
            phis.append(phi_rad)
            # Physical via-center aperture adds half a via diameter to offset discrete cylindrical post reactance
            w_ap_phys = min(w_siw - 1.5 * d_via, max(d_via + 0.20, w_ap_eff + 0.5 * d_via))
            apertures.append(SiwCouplingAperture(i=ii, j=jj, m_ij=m_val, kind=kind, aperture_width_mm=w_ap_phys))

        # Phase-loaded cavity lengths with per-cavity M_ii detuning (exact guided dispersion at f_i)
        l_siws: list[float] = []
        for i in range(n):
            m_ii = float(m[i + 1, i + 1])
            scale_i = _siw_detune_scale(m_ii)
            f_i_mhz = max(1.05 * fc_dom_mhz, center_freq_mhz / scale_i)
            lambda_d_i = (C0 / (f_i_mhz * 1e6)) * 1e3 / math.sqrt(eff_er)
            lambda_g_i = lambda_d_i / math.sqrt(max(0.05, 1.0 - (fc_dom_mhz / f_i_mhz) ** 2))
            l_eff_i = (lambda_g_i / (2.0 * math.pi)) * (math.pi + 0.5 * (phis[i] + phis[i + 1]))
            l_siw_i = max(0.35 * lambda_g_mm, l_eff_i + via_off_bilateral)
            l_siws.append(l_siw_i)

        if layout == "triplet_ct" and ct_layout_info is not None:
            base_order, apex_entries = ct_layout_info
            # Align base cavity lengths cleanly and place each apex directly above its base shared wall.
            # For single-triplet layouts (e.g., N=3 CT), anchor X=0 directly on the triplet T-junction wall
            # so asymmetric detuning keeps the (0, 0) T-junction via invariant.
            base_x_edges: list[tuple[float, float]] = []
            cur_x = 0.0
            for res_i in base_order:
                base_x_edges.append((cur_x, cur_x + l_siws[res_i]))
                cur_x += l_siws[res_i]
            x_mid = base_x_edges[apex_entries[0][1]][1] if len(apex_entries) == 1 else 0.5 * cur_x
            coords_ct: dict[int, tuple[float, float]] = {}
            for col_idx, res_i in enumerate(base_order):
                bx0, bx1 = base_x_edges[col_idx]
                coords_ct[res_i] = (0.5 * (bx0 + bx1) - x_mid, -0.5 * w_siw)
            half_wall_pairs: dict[tuple[int, int], tuple[int, int]] = {}
            for ap_res, c_left in apex_entries:
                x_wall = base_x_edges[c_left][1] - x_mid
                coords_ct[ap_res] = (x_wall, 0.5 * w_siw)
                # Map (1-based pair) -> (0-based base cavity index, 0-based apex cavity index)
                half_wall_pairs[(ap_res, ap_res + 1)] = (ap_res - 1, ap_res)
                half_wall_pairs[(ap_res + 1, ap_res + 2)] = (ap_res + 1, ap_res)
            # Clamp staggered half-wall apertures strictly inside half-cavity overlap so T-junction vias stay intact
            clamped_aps: list[SiwCouplingAperture] = []
            for ap in apertures:
                pair_info = half_wall_pairs.get((ap.i, ap.j))
                if pair_info is not None:
                    base_idx, apex_idx = pair_info
                    ov = min(l_siws[base_idx], 0.5 * l_siws[apex_idx])
                    w_max_hw = max(d_via + 0.20, ov - 1.8 * d_via)
                    clamped_aps.append(
                        SiwCouplingAperture(
                            i=ap.i,
                            j=ap.j,
                            m_ij=ap.m_ij,
                            kind=ap.kind,
                            aperture_width_mm=min(ap.aperture_width_mm, w_max_hw),
                            slot_length_mm=ap.slot_length_mm,
                            slot_width_mm=ap.slot_width_mm,
                        )
                    )
                else:
                    clamped_aps.append(ap)
            apertures = clamped_aps
            for i in range(n):
                cx, cy = coords_ct[i]
                cavities.append(
                    SiwCavityUnit(
                        index=i + 1,
                        center_x_mm=cx,
                        center_y_mm=cy,
                        width_siw_mm=w_siw,
                        length_siw_mm=l_siws[i],
                        effective_dim_mm=w_eff,
                        via_wall_offset_mm=via_off_wall,
                    )
                )
        elif layout == "box_grid":
            # 2 x (N/2) planar grid: even 0-based indices (R1,R3,...) on +Y; odd (R2,R4,...) on -Y
            n_cols = n // 2
            col_ls = [0.5 * (l_siws[2 * c] + l_siws[2 * c + 1]) for c in range(n_cols)]
            cur_x = 0.0
            col_xs: list[float] = []
            for lc in col_ls:
                col_xs.append(cur_x + 0.5 * lc)
                cur_x += lc
            x_mid = 0.5 * cur_x
            for i in range(n):
                col = i // 2
                cx = col_xs[col] - x_mid
                cy = (0.5 * w_siw) if (i % 2 == 0) else (-0.5 * w_siw)
                cavities.append(
                    SiwCavityUnit(
                        index=i + 1,
                        center_x_mm=cx,
                        center_y_mm=cy,
                        width_siw_mm=w_siw,
                        length_siw_mm=col_ls[col],
                        effective_dim_mm=w_eff,
                        via_wall_offset_mm=via_off_wall,
                    )
                )
        elif layout == "cul_de_sac":
            # Staggered 3-row Cul-de-Sac: center arms at Y=0, top/bottom pockets centered over X=0
            m_half = n // 2
            c_l, p_t, p_b, c_r = m_half - 2, m_half - 1, m_half, m_half + 1
            l_nom = sum(l_siws) / max(1, n)
            for i in range(n):
                if i <= c_l:
                    cx, cy = (-0.5 - (c_l - i)) * l_nom, 0.0
                elif i == p_t:
                    cx, cy = 0.0, w_siw
                elif i == p_b:
                    cx, cy = 0.0, -w_siw
                else:
                    cx, cy = (0.5 + (i - c_r)) * l_nom, 0.0
                cavities.append(
                    SiwCavityUnit(
                        index=i + 1,
                        center_x_mm=cx,
                        center_y_mm=cy,
                        width_siw_mm=w_siw,
                        length_siw_mm=l_nom,
                        effective_dim_mm=w_eff,
                        via_wall_offset_mm=via_off_wall,
                    )
                )
            # Clamp pocket half-wall apertures strictly inside 0.5*l_nom overlap
            w_max_cds = max(d_via + 0.20, 0.5 * l_nom - 1.8 * d_via)
            apertures = [
                SiwCouplingAperture(
                    i=ap.i,
                    j=ap.j,
                    m_ij=ap.m_ij,
                    kind=ap.kind,
                    aperture_width_mm=min(ap.aperture_width_mm, w_max_cds),
                    slot_length_mm=ap.slot_length_mm,
                    slot_width_mm=ap.slot_width_mm,
                )
                if (ap.i in (p_t + 1, p_b + 1) or ap.j in (p_t + 1, p_b + 1))
                else ap
                for ap in apertures
            ]
        elif layout == "folded_cq":
            is_odd = (n % 2 == 1)
            n_pairs = n // 2
            col_ls = [0.5 * (l_siws[c] + l_siws[n - 1 - c]) for c in range(n_pairs)]
            if is_odd:
                col_ls.append(l_siws[n_pairs])
            cur_x = 0.0
            col_xs = []
            for lc in col_ls:
                col_xs.append(cur_x + 0.5 * lc)
                cur_x += lc
            x_mid = 0.5 * cur_x
            for i in range(n):
                if i < n_pairs:
                    cx, cy = col_xs[i] - x_mid, 0.5 * w_siw
                    li_eff = col_ls[i]
                elif is_odd and i == n_pairs:
                    cx, cy = col_xs[n_pairs] - x_mid, 0.0
                    li_eff = col_ls[n_pairs]
                else:
                    col = n - 1 - i
                    cx, cy = col_xs[col] - x_mid, -0.5 * w_siw
                    li_eff = col_ls[col]
                cavities.append(
                    SiwCavityUnit(
                        index=i + 1,
                        center_x_mm=cx,
                        center_y_mm=cy,
                        width_siw_mm=w_siw,
                        length_siw_mm=li_eff,
                        effective_dim_mm=w_eff,
                        via_wall_offset_mm=via_off_wall,
                    )
                )
            if is_odd:
                w_max_apex = max(d_via + 0.20, 0.5 * w_siw - 1.8 * d_via)
                apertures = [
                    SiwCouplingAperture(
                        i=ap.i,
                        j=ap.j,
                        m_ij=ap.m_ij,
                        kind=ap.kind,
                        aperture_width_mm=min(ap.aperture_width_mm, w_max_apex),
                        slot_length_mm=ap.slot_length_mm,
                        slot_width_mm=ap.slot_width_mm,
                    )
                    if (ap.i == n_pairs + 1 or ap.j == n_pairs + 1)
                    else ap
                    for ap in apertures
                ]
        else:
            total_l = sum(l_siws)
            cur_x = -0.5 * total_l
            for i in range(n):
                cx = cur_x + 0.5 * l_siws[i]
                cur_x += l_siws[i]
                cavities.append(
                    SiwCavityUnit(
                        index=i + 1,
                        center_x_mm=cx,
                        center_y_mm=0.0,
                        width_siw_mm=w_siw,
                        length_siw_mm=l_siws[i],
                        effective_dim_mm=w_eff,
                        via_wall_offset_mm=via_off_wall,
                    )
                )
        a_eff_feed = w_eff
        span_for_dfm = w_siw

    elif cavity_shape == "circular":
        # TM010 circular SIW cavity: highest planar Q_u & 1.593x spurious-free distance!
        r_eff = (P01_BESSEL * C0) / (2.0 * math.pi * f_hz * math.sqrt(eff_er)) * 1e3
        # Mild iris-loading radius trim so aperture reactance doesn't pull TM010 center frequency low
        r_load_factor = max(0.92, 1.0 - 0.55 * fbw)
        r_siw = r_eff * r_load_factor + via_off_wall
        fc_dom_mhz = center_freq_mhz * 0.70  # Equivalent waveguide cutoff for feed taper matching
        spurious_mhz = center_freq_mhz * (P11_BESSEL / P01_BESSEL)
        lambda_g_mm = lambda_d_mm / math.sqrt(1.0 - 0.70**2)
        # Pozar Eq. 6.53: TM010 cylindrical cavity conductor Q_c
        q_c = (eta_d / (2.0 * rs_eff)) * (P01_BESSEL / (1.0 + r_eff / max(eff_h, 1e-4)))
        q_u = 1.0 / (eff_tand + 1.0 / max(q_c, 1.0))

        # Overlap distance between intersecting circular cavities to match synthesized coupling chord w_ap:
        # D_{i,i+1} = sqrt((2*R_siw)^2 - w_ap^2)
        def _circ_iris_w(m_abs: float, is_io: bool) -> float:
            k_eff = (fbw * m_abs * 1.35) if is_io else (fbw * m_abs)
            ratio = (max(k_eff, 1e-4) / 0.26) ** (1.0 / 2.6)
            return max(d_via + 0.25, min(1.25 * r_siw, ratio * 2.0 * r_eff + 0.35 * d_via))

        for idx in range(n + 1):
            m_val = abs(float(m[0, 1])) if idx == 0 else (abs(float(m[n, n + 1])) if idx == n else abs(float(m[idx, idx + 1])))
            if idx not in (0, n) and m_val <= 1e-4:
                continue
            ii, jj = (0, 1) if idx == 0 else ((n, n + 1) if idx == n else (idx, idx + 1))
            kind_c: Literal["io_iris", "main_iris", "cross_iris", "cross_slot"] = "io_iris" if idx in (0, n) else "main_iris"
            apertures.append(
                SiwCouplingAperture(i=ii, j=jj, m_ij=m_val, kind=kind_c, aperture_width_mm=_circ_iris_w(m_val, idx in (0, n)))
            )

        # Per-cavity TM010 radii with exact M_ii detuning (R_eff,i = R_eff * f0 / f_i)
        r_effs = [r_eff * _siw_detune_scale(float(m[i + 1, i + 1])) for i in range(n)]
        r_siws = [re_i * r_load_factor + via_off_wall for re_i in r_effs]

        # Compute exact circular cavity centers using circle-circle chord distance for per-cavity radii
        seg_dists: list[float] = []
        for idx_s in range(n - 1):
            r_a = r_siws[idx_s]
            r_b = r_siws[idx_s + 1]
            w_ap = next((a.aperture_width_mm for a in apertures if (a.i, a.j) == (idx_s + 1, idx_s + 2)), 0.45 * min(r_a, r_b))
            half_w = min(0.72 * min(r_a, r_b), 0.5 * w_ap)
            d_ab = math.sqrt(max(0.25 * r_a * r_a, r_a * r_a - half_w * half_w)) + math.sqrt(
                max(0.25 * r_b * r_b, r_b * r_b - half_w * half_w)
            )
            seg_dists.append(max(0.68 * (r_a + r_b), d_ab))
        pitch_nom = sum(seg_dists) / len(seg_dists) if seg_dists else (2.0 * r_siw * 0.94)
        if layout == "triplet_ct" and ct_layout_info is not None:
            base_order, apex_entries = ct_layout_info
            n_base = len(base_order)
            pts_map_c: dict[int, tuple[float, float]] = {}
            for col_idx, res_i in enumerate(base_order):
                pts_map_c[res_i] = ((col_idx - 0.5 * (n_base - 1)) * pitch_nom, -0.2887 * pitch_nom)
            for ap_res, c_left in apex_entries:
                pts_map_c[ap_res] = ((c_left + 0.5 - 0.5 * (n_base - 1)) * pitch_nom, 0.5774 * pitch_nom)
            pts = [pts_map_c[i] for i in range(n)]
        elif layout == "box_grid":
            n_cols = n // 2
            pts = [
                ((i // 2 - 0.5 * (n_cols - 1)) * pitch_nom, (0.5 * pitch_nom) if (i % 2 == 0) else (-0.5 * pitch_nom))
                for i in range(n)
            ]
        elif layout == "cul_de_sac":
            m_half = n // 2
            c_l, p_t, p_b, c_r = m_half - 2, m_half - 1, m_half, m_half + 1
            pts = []
            for i in range(n):
                if i <= c_l:
                    pts.append(((-0.5 - (c_l - i)) * pitch_nom, 0.0))
                elif i == p_t:
                    pts.append((0.0, 0.866 * pitch_nom))
                elif i == p_b:
                    pts.append((0.0, -0.866 * pitch_nom))
                else:
                    pts.append(((0.5 + (i - c_r)) * pitch_nom, 0.0))
        elif layout == "folded_cq":
            is_odd = (n % 2 == 1)
            n_pairs = n // 2
            n_cols = n_pairs + (1 if is_odd else 0)
            pts = []
            for i in range(n):
                if i < n_pairs:
                    pts.append(((i - 0.5 * (n_cols - 1)) * pitch_nom, 0.5 * pitch_nom))
                elif is_odd and i == n_pairs:
                    pts.append(((n_pairs - 0.5 * (n_cols - 1)) * pitch_nom, 0.0))
                else:
                    c_idx = n - 1 - i
                    pts.append(((c_idx - 0.5 * (n_cols - 1)) * pitch_nom, -0.5 * pitch_nom))
        else:
            xs_c = [0.0]
            for d_step in seg_dists:
                xs_c.append(xs_c[-1] + d_step)
            x_mid_c = 0.5 * (xs_c[0] + xs_c[-1])
            pts = [(x_val - x_mid_c, 0.0) for x_val in xs_c]

        for i, (cx, cy) in enumerate(pts):
            cavities.append(
                SiwCavityUnit(
                    index=i + 1,
                    center_x_mm=cx,
                    center_y_mm=cy,
                    width_siw_mm=2.0 * r_siws[i],
                    length_siw_mm=2.0 * r_siws[i],
                    effective_dim_mm=r_effs[i],
                    via_wall_offset_mm=via_off_wall,
                )
            )
        a_eff_feed = 1.65 * r_eff
        span_for_dfm = 2.0 * max(r_siws)

    else:
        # Regular hexagonal SIW cavity (honeycomb flat-to-flat tessellation!)
        r_eff = (P01_BESSEL * C0) / (2.0 * math.pi * f_hz * math.sqrt(eff_er)) * 1e3
        a_hex_eff = r_eff / HEX_EQ_RADIUS_RATIO  # circumradius = side length
        r_in_eff = 0.5 * math.sqrt(3.0) * a_hex_eff  # apothem (flat-to-flat half-width)
        r_in_siw = r_in_eff + via_off_wall
        a_hex_siw = (2.0 / math.sqrt(3.0)) * r_in_siw
        side_siw = a_hex_siw

        fc_dom_mhz = center_freq_mhz * 0.70
        spurious_mhz = center_freq_mhz * 1.56
        lambda_g_mm = lambda_d_mm / math.sqrt(1.0 - 0.70**2)
        q_c = 0.96 * (eta_d / (2.0 * rs_eff)) * (P01_BESSEL / (1.0 + r_eff / max(eff_h, 1e-4)))
        q_u = 1.0 / (eff_tand + 1.0 / max(q_c, 1.0))

        def _hex_iris_w(m_abs: float, is_io: bool) -> float:
            k_eff = (fbw * m_abs * 1.45) if is_io else (fbw * m_abs)
            ratio = (max(k_eff, 1e-4) / 0.24) ** (1.0 / 2.5)
            return max(d_via + 0.25, min(0.86 * side_siw, ratio * side_siw + 0.35 * d_via))

        for idx in range(n + 1):
            m_val = abs(float(m[0, 1])) if idx == 0 else (abs(float(m[n, n + 1])) if idx == n else abs(float(m[idx, idx + 1])))
            if idx not in (0, n) and m_val <= 1e-4:
                continue
            ii, jj = (0, 1) if idx == 0 else ((n, n + 1) if idx == n else (idx, idx + 1))
            kind_h: Literal["io_iris", "main_iris", "cross_iris", "cross_slot"] = "io_iris" if idx in (0, n) else "main_iris"
            apertures.append(
                SiwCouplingAperture(i=ii, j=jj, m_ij=m_val, kind=kind_h, aperture_width_mm=_hex_iris_w(m_val, idx in (0, n)))
            )

        # Per-cavity hexagonal dimensions with exact M_ii detuning
        a_hex_effs = [a_hex_eff * _siw_detune_scale(float(m[i + 1, i + 1])) for i in range(n)]
        r_in_siws = [0.5 * math.sqrt(3.0) * ae + via_off_wall for ae in a_hex_effs]
        a_hex_siws = [(2.0 / math.sqrt(3.0)) * ri for ri in r_in_siws]

        # Flat-top / pointy-top honeycomb centers:
        # Use pointy-top hexagons (vertical side edges at +/- r_in_siw) so inline step = r_in_i + r_in_{i+1} along X!
        dx_hex = 2.0 * r_in_siw
        dy_hex = 1.5 * a_hex_siw
        if layout == "triplet_ct" and ct_layout_info is not None:
            base_order, apex_entries = ct_layout_info
            n_base = len(base_order)
            pts_map_h: dict[int, tuple[float, float]] = {}
            for col_idx, res_i in enumerate(base_order):
                pts_map_h[res_i] = ((col_idx - 0.5 * (n_base - 1)) * dx_hex, -0.5 * dy_hex)
            for ap_res, c_left in apex_entries:
                pts_map_h[ap_res] = ((c_left + 0.5 - 0.5 * (n_base - 1)) * dx_hex, 0.5 * dy_hex)
            pts_h = [pts_map_h[i] for i in range(n)]
        elif layout == "box_grid":
            n_cols = n // 2
            pts_h = [
                (
                    (i // 2 - 0.5 * (n_cols - 1)) * dx_hex + (0.25 * dx_hex if (i % 2 == 0) else -0.25 * dx_hex),
                    (0.5 * dy_hex) if (i % 2 == 0) else (-0.5 * dy_hex),
                )
                for i in range(n)
            ]
        elif layout == "cul_de_sac":
            m_half = n // 2
            c_l, p_t, p_b, c_r = m_half - 2, m_half - 1, m_half, m_half + 1
            pts_h = []
            for i in range(n):
                if i <= c_l:
                    pts_h.append(((-0.5 - (c_l - i)) * dx_hex, 0.0))
                elif i == p_t:
                    pts_h.append((0.0, dy_hex))
                elif i == p_b:
                    pts_h.append((0.0, -dy_hex))
                else:
                    pts_h.append(((0.5 + (i - c_r)) * dx_hex, 0.0))
        elif layout == "folded_cq":
            is_odd = (n % 2 == 1)
            n_pairs = n // 2
            n_cols = n_pairs + (1 if is_odd else 0)
            pts_h = []
            for i in range(n):
                if i < n_pairs:
                    cx = (i - 0.5 * (n_cols - 1)) * dx_hex + (0.25 * dx_hex if not is_odd else 0.0)
                    pts_h.append((cx, 0.5 * dy_hex))
                elif is_odd and i == n_pairs:
                    pts_h.append(((n_pairs - 0.5 * (n_cols - 1)) * dx_hex, 0.0))
                else:
                    c_idx = n - 1 - i
                    cx = (c_idx - 0.5 * (n_cols - 1)) * dx_hex + (-0.25 * dx_hex if not is_odd else 0.0)
                    pts_h.append((cx, -0.5 * dy_hex))
        else:
            xs_h = [0.0]
            for i in range(n - 1):
                xs_h.append(xs_h[-1] + r_in_siws[i] + r_in_siws[i + 1])
            x_mid_h = 0.5 * (xs_h[0] + xs_h[-1])
            pts_h = [(xh - x_mid_h, 0.0) for xh in xs_h]

        for i, (cx, cy) in enumerate(pts_h):
            cavities.append(
                SiwCavityUnit(
                    index=i + 1,
                    center_x_mm=cx,
                    center_y_mm=cy,
                    width_siw_mm=2.0 * r_in_siws[i],
                    length_siw_mm=2.0 * a_hex_siws[i],
                    effective_dim_mm=a_hex_effs[i],
                    via_wall_offset_mm=via_off_wall,
                )
            )
        a_eff_feed = 1.60 * r_in_eff
        span_for_dfm = 2.0 * max(r_in_siws)

    # Cross-coupling apertures (inductive iris for positive M_ij, top-metal capacitive slot for negative M_ij!)
    for ci, cj, m_val in cross_pairs:
        if m_val < 0.0:
            # Negative (electric) cross-coupling via top-metal etched slot (honoring PCB etching floor)
            slot_floor = max(0.15, float(min_gap_mm) if min_gap_mm is not None and min_gap_mm > 0.0 else 0.08)
            slot_w = max(slot_floor, min(0.40, 0.04 * lambda_d_mm))
            slot_l = max(0.40, min(0.45 * lambda_d_mm, (0.16 + 0.65 * abs(m_val) * fbw * 10.0) * lambda_d_mm))
            apertures.append(
                SiwCouplingAperture(
                    i=ci,
                    j=cj,
                    m_ij=m_val,
                    kind="cross_slot",
                    aperture_width_mm=0.0,
                    slot_length_mm=slot_l,
                    slot_width_mm=slot_w,
                )
            )
        else:
            w_cross = max(d_via + 0.25, min(0.55 * span_for_dfm, 0.35 * span_for_dfm * (abs(m_val) ** 0.35)))
            apertures.append(
                SiwCouplingAperture(i=ci, j=cj, m_ij=m_val, kind="cross_iris", aperture_width_mm=w_cross)
            )

    # Synthesize external Z0-to-SIW feed transition
    m_s1 = max(abs(float(m[0, 1])), 1e-4)
    q_ext = 1.0 / max(fbw * (m_s1**2), 1e-6)
    feed = _synthesize_siw_feed(
        feed_type=feed_type,
        z0_ohm=z0_ohm,
        er=eff_er,
        height_mm=eff_h,
        copper_thickness_mm=eff_cu,
        center_freq_mhz=center_freq_mhz,
        a_eff_mm=a_eff_feed,
        lambda_d_mm=lambda_d_mm,
        lambda_g_mm=lambda_g_mm,
        q_ext=q_ext,
        min_gap_mm=min_gap_mm,
    )

    # Approximate midband insertion loss via Dishal/Cohn formula: IL_dB = 4.343 * (sum g_i) / (FBW * Q_u)
    # Approximate sum(g_i) ~ 1.15 * N for Chebyshev 20 dB prototype
    est_il_db = 4.3429448 * (1.15 * n) / max(fbw * q_u, 1e-6)

    # Run integrated PCB/SIW DFM verification
    iris_ws = [a.aperture_width_mm for a in apertures if a.aperture_width_mm > 0.0]
    min_trace_feat = min(
        [v for v in (feed.feed_width_mm, feed.cpw_gap_mm) if v > 0.0]
        + [a.slot_width_mm for a in apertures if a.slot_width_mm > 0.0],
        default=None,
    )
    dfm = evaluate_siw_dfm_rules(
        cavity_span_mm=span_for_dfm,
        via_diameter_mm=d_via,
        via_pitch_mm=p_via,
        substrate_height_mm=eff_h,
        er=eff_er,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        min_iris_window_mm=min(iris_ws) if iris_ws else None,
        min_trace_or_slot_mm=min_trace_feat,
        process_tier=process_tier,
        min_gap_mm_override=min_gap_mm,
        feed_target_z0_ohm=z0_ohm,
        feed_actual_z0_ohm=feed.z0_ohm,
    )

    return SiwFilterSynthResult(
        order=n,
        cavity_shape=cavity_shape,
        layout=layout,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        z0_ohm=z0_ohm,
        substrate=sub,
        via_diameter_mm=d_via,
        via_pitch_mm=p_via,
        cutoff_dominant_mhz=fc_dom_mhz,
        spurious_mode_mhz=spurious_mhz,
        spurious_ratio=spurious_mhz / center_freq_mhz,
        lambda_d_mm=lambda_d_mm,
        lambda_g_mm=lambda_g_mm,
        unloaded_q=q_u,
        estimated_il_db=est_il_db,
        cavities=tuple(cavities),
        apertures=tuple(apertures),
        feed=feed,
        dfm=dfm,
    )
