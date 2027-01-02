"""Enhanced Microstrip Filter Synthesis Engine (8 Topologies + Commercial Substrates + Arbitrary Z0).

Supports:
  1. ``microstrip_coupled_line`` — Parallel edge-coupled bandpass (Kirschning-Jansen + open-end dL)
  2. ``microstrip_hairpin``      — U-folded hairpin with Douville-James 45 deg mitered bends & tapped feed
  3. ``microstrip_open_loop``    — Open-loop resonators supporting CQ / CT cross-coupling (electric/magnetic/mixed)
  4. ``microstrip_interdigital`` — Quarter-wave grounded-via interdigital microstrip (wideband compact)
  5. ``microstrip_stub_lc``      — Stub-loaded semi-lumped LC resonator BPF (via-grounded L-stub + open C-patch)
  6. ``microstrip_stepped_lpf``  — Stepped-impedance lowpass filter with arbitrary Z0 / Z_high / Z_low
  7. ``microstrip_radial_stub``  — Butterfly / single radial-stub capacitive LPF (Giannini 1984 / Atwater 1985)
  8. ``microstrip_spiral_lc``    — Planar ring/loop inductor + capacitive patch semi-lumped LPF (Mohan 1999 + Grover)

All topologies share the commercial substrate & roughness catalog, arbitrary system impedance Z0
(50 / 75 / custom), roughness-corrected unloaded Q_u, optional metal shield box cutoff verification,
and PCB/thin-film DFM checks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from app.core.dimension import (
    dimension_microstrip_coupled_line,
    dimension_stepped_impedance_lpf,
    microstrip_analyze,
    microstrip_synthesize_width,
)
from app.core.dimension_planar import (
    _coupled_microstrip_z_even_odd,
    dimension_radial_stub_lpf,
    dimension_spiral_lc_lpf,
)
from app.core.matrix import CouplingMatrix
from app.core.substrate_catalog import (
    effective_surface_resistance_ohm,
    resolve_substrate,
)
from app.core.dfm_pcb import PROCESS_LIMITS, ProcessTier, evaluate_microstrip_dfm_rules

C0 = 299_792_458.0
MU0 = 4.0 * math.pi * 1e-7

MicrostripTopologyKind = Literal[
    "microstrip_coupled_line",
    "microstrip_hairpin",
    "microstrip_open_loop",
    "microstrip_interdigital",
    "microstrip_stub_lc",
    "microstrip_stepped_lpf",
    "microstrip_radial_stub",
    "microstrip_spiral_lc",
]

PLANAR_LPF_KINDS: frozenset[str] = frozenset(
    {
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
    }
)

MicrostripFeedMode = Literal["auto", "tapped", "coupled"]


def douville_james_miter_cut_mm(width_mm: float, height_mm: float) -> float:
    """Douville-James (1978) optimal 45 deg microstrip right-angle bend miter cut length (mm).

    Returns diagonal cutback M = W * (0.52 + 0.65 * exp(-1.35 * W / h)) clamped to [0.50*W, 0.85*W].
    """
    if width_mm <= 0.0 or height_mm <= 0.0:
        return 0.0
    ratio = 0.52 + 0.65 * math.exp(-1.35 * (width_mm / height_mm))
    return width_mm * max(0.50, min(0.85, ratio))


def estimate_microstrip_unloaded_q(
    *,
    width_mm: float,
    height_mm: float,
    er: float,
    tan_d: float,
    center_freq_mhz: float,
    copper_thickness_mm: float,
    sigma_s_per_m: float,
    rq_um: float,
) -> float:
    """Estimate roughness-corrected microstrip resonator unloaded Q_u (conductor + dielectric loss)."""
    line = microstrip_analyze(width_mm, height_mm, er, center_freq_mhz, copper_thickness_mm)
    rs_eff = effective_surface_resistance_ohm(center_freq_mhz, sigma_s_per_m, rq_um)
    # Conductor attenuation alpha_c (Np/m) ~ R_s_eff / (Z0 * W) * correction(1.15 for edge current crowding)
    alpha_c = 1.15 * rs_eff / max(line.z0_ohm * (width_mm * 1e-3), 1e-9)
    # Dielectric attenuation alpha_d (Np/m) = (pi / lambda_0) * (er / sqrt(er_eff)) * ((er_eff - 1)/(er - 1)) * tan_d
    lambda_0_m = C0 / (max(center_freq_mhz, 1.0) * 1e6)
    fill_factor = (line.er_eff - 1.0) / max(er - 1.0, 1e-6)
    alpha_d = (math.pi / lambda_0_m) * (er / math.sqrt(line.er_eff)) * fill_factor * tan_d
    beta = 2.0 * math.pi / (line.lambda_g_mm * 1e-3)
    alpha_tot = max(alpha_c + alpha_d, 1e-9)
    return float(beta / (2.0 * alpha_tot))


def solve_stub_lc_first_spurious_ratio(
    *,
    z_ind_ohm: float = 75.0,
    z_cap_ohm: float = 28.0,
    theta_l_rad: float = math.radians(42.0),
    theta_c_rad: float | None = None,
    x_via_f0_ohm: float = 0.0,
) -> float:
    """Solve exact first higher-order transverse resonance ratio r = f_spur1 / f0 > 1.25.

    Resonance condition: Y_in(r * f0) = 0 <=>
        Z_L * (r * X_via + Z_L * tan(r * theta_L)) / (Z_L - r * X_via * tan(r * theta_L))
        = Z_C * cot(r * theta_C)
    Equivalent zero-pole-free residual:
        (r * X_via + Z_L * tan(r * theta_L)) * sin(r * theta_C) * Z_L
        - Z_C * cos(r * theta_C) * (Z_L - r * X_via * tan(r * theta_L)) = 0
    written cleanly in cos/sin to avoid tan() singularities.
    """
    zl = max(10.0, float(z_ind_ohm))
    zc = max(5.0, float(z_cap_ohm))
    th_l = max(math.radians(12.0), min(math.radians(82.0), float(theta_l_rad)))
    xv = max(0.0, float(x_via_f0_ohm))
    if theta_c_rad is None:
        tan_l0 = math.tan(th_l)
        x_ind0 = zl * (xv + zl * tan_l0) / max(0.15 * zl, zl - xv * tan_l0)
        th_c = math.atan(zc / max(x_ind0, 1.0))
    else:
        th_c = max(math.radians(5.0), min(math.radians(85.0), float(theta_c_rad)))

    def _f(r: float) -> float:
        sl = math.sin(r * th_l)
        cl = math.cos(r * th_l)
        sc = math.sin(r * th_c)
        cc = math.cos(r * th_c)
        num_ind = r * xv * cl + zl * sl
        den_ind = zl * cl - r * xv * sl
        return zl * num_ind * sc - zc * cc * den_ind

    r_prev = 1.25
    f_prev = _f(r_prev)
    step = 0.02
    r_cur = r_prev + step
    while r_cur <= 6.5:
        f_cur = _f(r_cur)
        if f_prev == 0.0:
            return r_prev
        if f_prev * f_cur <= 0.0:
            lo, hi, flo = r_prev, r_cur, f_prev
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                fmid = _f(mid)
                if flo * fmid <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fmid
            return round(0.5 * (lo + hi), 3)
        r_prev, f_prev = r_cur, f_cur
        r_cur += step
    return 3.60


@dataclass(frozen=True)
class PlanarFilterSynthResult:
    """Unified synthesis payload for all 5 microstrip filter topologies."""

    filter_kind: MicrostripTopologyKind
    order: int
    center_freq_mhz: float
    bandwidth_mhz: float
    z0_ohm: float
    substrate: dict[str, Any]
    feed_width_mm: float
    feed_length_mm: float
    resonator_width_mm: float
    resonator_lengths_mm: tuple[float, ...]
    coupling_gaps_mm: tuple[float, ...]
    miter_cut_mm: float
    unloaded_q: float
    estimated_il_db: float
    tap_offset_mm: float | None = None
    tap_offset_in_mm: float | None = None
    tap_offset_out_mm: float | None = None
    feed_mode: Literal["tapped", "coupled"] = "tapped"
    feed_auto_switched: bool = False
    feed_switch_reason: str | None = None
    io_coupled_gap_in_mm: float | None = None
    io_coupled_gap_out_mm: float | None = None
    ground_via_diameter_mm: float | None = None
    open_loop_side_mm: float | None = None
    open_loop_gap_mm: float | None = None
    cross_coupling_pairs: tuple[dict[str, Any], ...] = ()
    shield_enclosure_mm: dict[str, float] | None = None
    stages: tuple[dict[str, Any], ...] = ()
    dfm: dict[str, Any] = None  # type: ignore[assignment]
    lpf_response: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "filter_kind": self.filter_kind,
            "order": self.order,
            "center_freq_mhz": round(self.center_freq_mhz, 3),
            "bandwidth_mhz": round(self.bandwidth_mhz, 3),
            "z0_ohm": round(self.z0_ohm, 3),
            "substrate": dict(self.substrate),
            "feed_width_mm": round(self.feed_width_mm, 4),
            "feed_length_mm": round(self.feed_length_mm, 4),
            "resonator_width_mm": round(self.resonator_width_mm, 4),
            "resonator_lengths_mm": [round(v, 4) for v in self.resonator_lengths_mm],
            "coupling_gaps_mm": [round(v, 4) for v in self.coupling_gaps_mm],
            "miter_cut_mm": round(self.miter_cut_mm, 4),
            "unloaded_q": round(self.unloaded_q, 1),
            "estimated_il_db": round(self.estimated_il_db, 3),
            "tap_offset_mm": round(self.tap_offset_mm, 4) if self.tap_offset_mm is not None else None,
            "tap_offset_in_mm": round(self.tap_offset_in_mm, 4) if self.tap_offset_in_mm is not None else None,
            "tap_offset_out_mm": round(self.tap_offset_out_mm, 4) if self.tap_offset_out_mm is not None else None,
            "feed_mode": self.feed_mode,
            "feed_auto_switched": bool(self.feed_auto_switched),
            "feed_switch_reason": self.feed_switch_reason,
            "io_coupled_gap_in_mm": round(self.io_coupled_gap_in_mm, 4) if self.io_coupled_gap_in_mm is not None else None,
            "io_coupled_gap_out_mm": round(self.io_coupled_gap_out_mm, 4) if self.io_coupled_gap_out_mm is not None else None,
            "ground_via_diameter_mm": round(self.ground_via_diameter_mm, 4) if self.ground_via_diameter_mm is not None else None,
            "open_loop_side_mm": round(self.open_loop_side_mm, 4) if self.open_loop_side_mm is not None else None,
            "open_loop_gap_mm": round(self.open_loop_gap_mm, 4) if self.open_loop_gap_mm is not None else None,
            "cross_coupling_pairs": list(self.cross_coupling_pairs),
            "shield_enclosure_mm": dict(self.shield_enclosure_mm) if self.shield_enclosure_mm else None,
            "stages": list(self.stages),
            "dfm": self.dfm,
            **(
                {
                    "lpf_response": {
                        "freq_mhz": [round(float(v), 3) for v in self.lpf_response["freq_mhz"]],
                        "s11_db": [round(float(v), 3) for v in self.lpf_response["s11_db"]],
                        "s21_db": [round(float(v), 3) for v in self.lpf_response["s21_db"]],
                    }
                }
                if self.lpf_response is not None
                else {}
            ),
        }


def _detune_length_scale(fbw: float, m_ii: float) -> float:
    """Exact resonator length scale L_i / L_0 = f0 / f_i under Cameron's A(Omega) = M + Omega*U.

    Resonance occurs at Omega_i = -M_ii, so positive M_ii shifts f_i lower and requires
    a LONGER resonator: f0 / f_i = 0.5*FBW*M_ii + sqrt(1 + (0.5*FBW*M_ii)^2) ~= 1 + 0.5*FBW*M_ii.
    """
    half_x = 0.5 * fbw * float(m_ii)
    return max(0.55, min(1.65, half_x + math.sqrt(half_x * half_x + 1.0)))


def _open_loop_four_bend_comp_mm(
    width_mm: float,
    miter_mm: float,
    l_half_mm: float,
    open_gap_mm: float,
) -> float:
    """Return 4-corner electrical path-shortening compensation (mm) for ``_open_loop_polygon``.

    ``_build_open_loop_microstrip`` maps resonator length ``L`` to outer square side via
    ``side = 0.25 * (L + open_gap) + W``, so ``L = 4 * (side - W) - open_gap`` equals the
    unmitered orthogonal corner-to-corner centerline perimeter (``1.0 * W`` per corner box).
    At each of the four 90-deg bends, ``_open_loop_polygon`` chamfers the outer corner by
    ``m_eff = min(miter, 0.75 * W, 0.35 * (side - 2 * W))`` (Douville-James miter canceling
    excess shunt corner capacitance), shortening the electrical path per corner via:
      1. Geometric mitered-corner midline reduction:
         ``W - 2 * hypot(0.5 * W - 0.25 * m_eff, 0.25 * m_eff)`` (~0.227 * W on 50-Ohm RO4350B),
      2. Quasi-TEM inner-corner current crowding (~0.10 * W per 90-deg re-entrant corner).
    """
    w = max(0.0, float(width_mm))
    if w <= 0.0:
        return 0.0
    side_est = max(3.2 * w, 0.25 * (max(0.5, float(l_half_mm)) + max(0.0, float(open_gap_mm))) + w)
    m_eff = max(0.0, min(max(0.0, float(miter_mm)), 0.75 * w, 0.35 * max(0.0, side_est - 2.0 * w)))
    geom_short = w - 2.0 * math.hypot(0.5 * w - 0.25 * m_eff, 0.25 * m_eff)
    crowd_short = 0.10 * w
    return 4.0 * (geom_short + crowd_short)


def _gap_from_coupling_k(
    k_val: float,
    height_mm: float,
    er: float,
    *,
    scale: float = 1.0,
    min_gap_mm: float = 0.08,
) -> float:
    """Calibrated exponential coupling inversion k(g) ~ k0 * exp(-alpha * g / h) (Hong & Lancaster Ch. 8 + HFSS)."""
    k_eff = max(1e-4, min(0.35, abs(k_val)))
    k0 = 0.165 * scale * (3.66 / max(er, 1.5)) ** 0.12
    alpha = 2.55
    g_over_h = -math.log(min(0.92, k_eff / max(k0, k_eff * 1.05))) / alpha
    return max(min_gap_mm, min(5.0 * height_mm, g_over_h * height_mm))


def _parallel_arm_gap(
    coupling: float, width: float, height: float, er: float, min_gap: float, participation: float,
) -> float:
    """Invert modal impedance contrast for the coupled part of a standing wave."""
    from scipy.optimize import brentq

    def error(gap: float) -> float:
        ze, zo, _, _ = _coupled_microstrip_z_even_odd(width / height, gap / height, er)
        return participation * (ze - zo) / (ze + zo) - abs(coupling)

    upper = max(min_gap, 10.0 * height)
    if error(min_gap) <= 0.0:
        return min_gap
    if error(upper) >= 0.0:
        return upper
    return float(brentq(error, min_gap, upper, xtol=1e-6))


def synthesize_microstrip_filter(
    cm: CouplingMatrix,
    *,
    filter_kind: MicrostripTopologyKind = "microstrip_hairpin",
    center_freq_mhz: float = 10000.0,
    bandwidth_mhz: float = 600.0,
    substrate_preset: str = "rogers_4350b",
    er: float | None = None,
    tan_d: float | None = None,
    height_mm: float | None = None,
    copper_thickness_mm: float | None = None,
    roughness_id: str | None = None,
    roughness_rq_um: float | None = None,
    z0_ohm: float = 50.0,
    resonator_z_ohm: float | None = None,
    shield_enabled: bool = False,
    shield_air_height_mm: float | None = None,
    process_tier: ProcessTier = "rf_precision_pcb",
    feed_mode: MicrostripFeedMode = "auto",
    min_gap_mm: float | None = None,
    lpf_z_high_ohm: float = 110.0,
    lpf_z_low_ohm: float = 20.0,
    return_loss_db: float = 20.0,
    radial_angle_deg: float = 60.0,
    radial_butterfly: bool = True,
    spiral_shape: Literal["t_stub", "square", "octagonal"] = "t_stub",
    stub_ind_z_ohm: float = 75.0,
    stub_cap_z_ohm: float = 28.0,
    rejection_goals: Sequence[dict[str, Any]] | None = None,
    lpf_max_freq_mult: float = 3.2,
) -> PlanarFilterSynthResult:
    """Synthesize any of the 8 microstrip filter topologies with substrate catalog, arbitrary Z0 & PCB DFM."""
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

    n = cm.order
    m = cm.matrix
    fbw = bandwidth_mhz / center_freq_mhz

    feed_line = microstrip_synthesize_width(z0_ohm, eff_h, eff_er, center_freq_mhz, eff_cu)
    res_z = float(resonator_z_ohm) if resonator_z_ohm is not None else z0_ohm
    res_line = microstrip_synthesize_width(res_z, eff_h, eff_er, center_freq_mhz, eff_cu)
    feed_l = max(1.0, min(8.0, 0.25 * feed_line.lambda_g_mm))
    miter = douville_james_miter_cut_mm(res_line.width_mm, eff_h)

    q_u = estimate_microstrip_unloaded_q(
        width_mm=res_line.width_mm,
        height_mm=eff_h,
        er=eff_er,
        tan_d=eff_tand,
        center_freq_mhz=center_freq_mhz,
        copper_thickness_mm=eff_cu,
        sigma_s_per_m=sigma,
        rq_um=rq_um,
    )
    est_il_db = 4.3429448 * (1.15 * n) / max(fbw * q_u, 1e-6)
    lpf_est_il_db = max(0.05, 4.3429448 * (0.45 * n) / max(q_u, 1.0))

    # Effective fabrication gap limit (default 0.08 mm precision PCB / 0.10 mm standard PCB / 0.025 mm thin-film)
    eff_min_gap = (
        float(min_gap_mm)
        if min_gap_mm is not None and float(min_gap_mm) > 0.0
        else PROCESS_LIMITS[process_tier].min_gap_mm
    )

    # Half-wave physical length & Wong (1979) / Hong-Lancaster Eq. (8.16) tapped-line feed quantities
    l_half = max(0.5, 0.5 * res_line.lambda_g_mm - 2.0 * res_line.delta_l_open_mm)
    m_s1 = max(abs(float(m[0, 1])), 1e-4)
    m_nl = max(abs(float(m[n, n + 1])), 1e-4)
    q_ext_in = 1.0 / max(fbw * (m_s1**2), 1e-6)
    q_ext_out = 1.0 / max(fbw * (m_nl**2), 1e-6)
    # Qe = (beta L / 2) (Z_load / Z_res) / sin²(beta t), t from the voltage node.
    beta_l = math.pi / 2 if filter_kind == "microstrip_interdigital" else math.pi
    sin_arg_in = math.sqrt(min(0.95, beta_l * z0_ohm / (2.0 * q_ext_in * res_z)))
    sin_arg_out = math.sqrt(min(0.95, beta_l * z0_ohm / (2.0 * q_ext_out * res_z)))

    # Shield enclosure dimensions (optional)
    shield_dict: dict[str, float] | None = None
    enc_w: float | None = None
    enc_h: float | None = None

    if filter_kind == "microstrip_coupled_line":
        resolved_feed: Literal["tapped", "coupled"] = "coupled"
        auto_switched = False
        switch_reason: str | None = None
        cl_full = None
        end_gap_min: float | None = None

        if feed_mode == "tapped":
            resolved_feed = "tapped"
            switch_reason = f"已手动启用 50Ω 抽头馈电，消除首尾高耦合窄缝（保留内部 {n - 1} 级宽耦合段）"
        elif feed_mode == "auto":
            try:
                cl_full = dimension_microstrip_coupled_line(
                    cm,
                    center_freq_mhz=center_freq_mhz,
                    bandwidth_mhz=bandwidth_mhz,
                    er=eff_er,
                    height_mm=eff_h,
                    thickness_mm=eff_cu,
                    z0_ohm=z0_ohm,
                    tapped_io=False,
                )
                end_gap_min = min(cl_full.sections[0].gap_mm, cl_full.sections[-1].gap_mm)
                # Reserve half a copper thickness of etch margin on long
                # narrow slots. For electrically large tees (>10% of the
                # quarter-wave arm), prefer realizable coupled launches.
                long_arm = min(cl_full.sections[0].length_mm, cl_full.sections[-1].length_mm) > 10 * feed_line.width_mm
                auto_gap = eff_min_gap + (0.5 * eff_cu if long_arm else 0.0)
                if n > 1 and end_gap_min < auto_gap:
                    resolved_feed = "tapped"
                    auto_switched = True
                    switch_reason = (
                        f"端耦首尾间隙 {end_gap_min:.3f} mm < 建议加工间隙 {auto_gap:.3f} mm，"
                        f"已自动切换为 50Ω 抽头馈电（仅保留内部 {n - 1} 级耦合缝）"
                    )
            except ValueError as exc:
                msg_low = str(exc).lower()
                # Only auto-fallback to tapped-line when end-section coupling is too tight for etching;
                # re-raise unrelated or too-loose/invalid-spec errors instead of misdiagnosing them.
                is_tight_io = any(
                    tok in msg_low
                    for tok in ("too tight", "z0e > z0o", "j01", "j*z0", "out of realizable", "end-coupled", "s/h=0.02")
                )
                if not is_tight_io:
                    raise
                # Wideband J_{0,1}*Z0 >= 0.85 cannot be realized by edge-coupled I/O -> fallback to tapped-line!
                resolved_feed = "tapped"
                auto_switched = True
                switch_reason = (
                    f"端耦首尾耦合过强无法蚀刻实现（{exc}），已自动切换为 50Ω 抽头馈电"
                )

        if resolved_feed == "tapped":
            if n < 2:
                raise ValueError("Tapped parallel-coupled lines require at least two resonators.")
            # The parallel leg of the L-feed also couples to the end
            # resonator. At h=0.508 mm, the untuned tapped network had
            # 270 MHz half-power width for a 200 MHz ripple band. Retain
            # the prototype skirt allowance and reduce the inverter slope.
            tapped_fbw_scale = 0.90
            cl = dimension_microstrip_coupled_line(
                cm,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz * tapped_fbw_scale,
                er=eff_er,
                height_mm=eff_h,
                thickness_mm=eff_cu,
                z0_ohm=z0_ohm,
                tapped_io=True,
            )
            # K-J sections already include open-end extension. Fit the
            # remaining tee/riser loading as excess electrical length,
            # bounded for electrically thick substrates. CAD repeats the
            # first/last section as the two outer uncoupled arms.
            lengths = tuple(
                s.length_mm - min(0.06 * s.length_mm, 0.60 * s.width_mm)
                for s in cl.sections
            )
            l_arm_in = lengths[0] * _detune_length_scale(fbw, float(m[1, 1]))
            l_arm_out = lengths[-1] * _detune_length_scale(fbw, float(m[n, n]))
            tap_t_in = (2.0 * l_arm_in / math.pi) * math.asin(sin_arg_in * math.sqrt(tapped_fbw_scale))
            tap_t_out = (2.0 * l_arm_out / math.pi) * math.asin(sin_arg_out * math.sqrt(tapped_fbw_scale))
            tap_t = 0.5 * (tap_t_in + tap_t_out)
            widths = [s.width_mm for s in cl.sections]
            gaps = tuple(s.gap_mm for s in cl.sections)
            stages = tuple(
                {
                    "stage": s.section_index,
                    "role": f"interior_{s.section_index}_{s.section_index + 1}",
                    "z0e_ohm": round(s.z0e_ohm, 3),
                    "z0o_ohm": round(s.z0o_ohm, 3),
                    "width_mm": round(s.width_mm, 4),
                    "gap_mm": round(s.gap_mm, 4),
                    "length_mm": round(length, 4),
                }
                for s, length in zip(cl.sections, lengths, strict=True)
            )
        else:
            cl = cl_full if cl_full is not None else dimension_microstrip_coupled_line(
                cm,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                er=eff_er,
                height_mm=eff_h,
                thickness_mm=eff_cu,
                z0_ohm=z0_ohm,
                tapped_io=False,
            )
            tap_t_in = None
            tap_t_out = None
            tap_t = None
            widths = [s.width_mm for s in cl.sections]
            lengths = tuple(s.length_mm for s in cl.sections)
            gaps = tuple(s.gap_mm for s in cl.sections)
            stages = tuple(
                {
                    "stage": idx_s,
                    "z0e_ohm": round(s.z0e_ohm, 3),
                    "z0o_ohm": round(s.z0o_ohm, 3),
                    "width_mm": round(s.width_mm, 4),
                    "gap_mm": round(s.gap_mm, 4),
                    "length_mm": round(s.length_mm, 4),
                }
                for idx_s, s in enumerate(cl.sections, start=1)
            )
        if shield_enabled:
            enc_w = max(4.0 * eff_h, sum(widths) + sum(gaps) + 4.0 * eff_h)
            enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
            shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
        dfm = evaluate_microstrip_dfm_rules(
            strip_widths_mm=[feed_line.width_mm] + widths,
            gaps_mm=gaps,
            substrate_height_mm=eff_h,
            er=eff_er,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            enclosure_width_mm=enc_w,
            enclosure_height_mm=enc_h,
            process_tier=process_tier,
            min_gap_mm_override=min_gap_mm,
        )
        return PlanarFilterSynthResult(
            filter_kind=filter_kind,
            order=n,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=z0_ohm,
            substrate=sub,
            feed_width_mm=feed_line.width_mm,
            feed_length_mm=feed_l,
            resonator_width_mm=sum(widths) / len(widths) if widths else res_line.width_mm,
            resonator_lengths_mm=lengths,
            coupling_gaps_mm=gaps,
            miter_cut_mm=0.0,
            unloaded_q=q_u,
            estimated_il_db=est_il_db,
            tap_offset_mm=tap_t,
            tap_offset_in_mm=tap_t_in,
            tap_offset_out_mm=tap_t_out,
            feed_mode=resolved_feed,
            feed_auto_switched=auto_switched,
            feed_switch_reason=switch_reason,
            shield_enclosure_mm=shield_dict,
            stages=stages,
            dfm=dfm,
        )

    if filter_kind == "microstrip_stepped_lpf":
        eff_z_high = float(lpf_z_high_ohm)
        lpf_auto_adj = False
        lpf_adj_reason: str | None = None
        if feed_mode == "auto":
            hi_probe = microstrip_synthesize_width(eff_z_high, eff_h, eff_er, center_freq_mhz, eff_cu)
            if hi_probe.width_mm < eff_min_gap - 1e-6:
                raw_w_hi = hi_probe.width_mm
                # Relax Z_high downward to highest PCB-manufacturable impedance with W >= eff_min_gap
                z_lo_search = max(z0_ohm * 1.15, 60.0)
                z_hi_search = eff_z_high
                for _ in range(24):
                    z_mid = 0.5 * (z_lo_search + z_hi_search)
                    w_mid = microstrip_synthesize_width(z_mid, eff_h, eff_er, center_freq_mhz, eff_cu).width_mm
                    if w_mid >= eff_min_gap:
                        z_lo_search = z_mid
                    else:
                        z_hi_search = z_mid
                cand_z = math.floor(z_lo_search * 10.0) / 10.0
                if cand_z < eff_z_high - 0.5:
                    try:
                        # Confirm relaxed Z_high still satisfies sin(beta*l) < 0.99 for all N sections
                        _ = dimension_stepped_impedance_lpf(
                            order=n,
                            cutoff_freq_mhz=center_freq_mhz,
                            return_loss_db=float(return_loss_db),
                            er=eff_er,
                            height_mm=eff_h,
                            thickness_mm=eff_cu,
                            z0_ohm=z0_ohm,
                            z_high_ohm=cand_z,
                            z_low_ohm=lpf_z_low_ohm,
                        )
                        eff_w_hi = microstrip_synthesize_width(cand_z, eff_h, eff_er, center_freq_mhz, eff_cu).width_mm
                        eff_z_high = cand_z
                        lpf_auto_adj = True
                        lpf_adj_reason = (
                            f"高阻感性线宽 {raw_w_hi:.3f} mm < 加工极限 {eff_min_gap:.3f} mm，"
                            f"已自动将 Z_high 由 {lpf_z_high_ohm:.0f}Ω 放宽至 {eff_z_high:.1f}Ω（线宽 {eff_w_hi:.3f} mm）"
                        )
                    except ValueError:
                        pass

        lpf = dimension_stepped_impedance_lpf(
            order=n,
            cutoff_freq_mhz=center_freq_mhz,
            return_loss_db=float(return_loss_db),
            er=eff_er,
            height_mm=eff_h,
            thickness_mm=eff_cu,
            z0_ohm=z0_ohm,
            z_high_ohm=eff_z_high,
            z_low_ohm=lpf_z_low_ohm,
            max_freq_mult=float(lpf_max_freq_mult),
            rejection_goals=rejection_goals,
        )
        widths = [s.width_mm for s in lpf.sections]
        lengths = tuple(s.length_mm for s in lpf.sections)
        stages = tuple(
            {
                "index": s.index,
                "role": s.role,
                "z_ohm": round(s.z_ohm, 2),
                "width_mm": round(s.width_mm, 4),
                "length_mm": round(s.length_mm, 4),
            }
            for s in lpf.sections
        )
        if shield_enabled:
            enc_w = max(widths) + 4.0 * eff_h
            enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
            shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
        dfm = evaluate_microstrip_dfm_rules(
            strip_widths_mm=[feed_line.width_mm] + widths,
            gaps_mm=[],
            substrate_height_mm=eff_h,
            er=eff_er,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=0.0,
            enclosure_width_mm=enc_w,
            enclosure_height_mm=enc_h,
            process_tier=process_tier,
            min_gap_mm_override=min_gap_mm,
        )
        return PlanarFilterSynthResult(
            filter_kind=filter_kind,
            order=n,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=z0_ohm,
            substrate=sub,
            feed_width_mm=feed_line.width_mm,
            feed_length_mm=feed_l,
            resonator_width_mm=res_line.width_mm,
            resonator_lengths_mm=lengths,
            coupling_gaps_mm=(),
            miter_cut_mm=0.0,
            unloaded_q=q_u,
            estimated_il_db=lpf_est_il_db,
            feed_mode="tapped",
            feed_auto_switched=lpf_auto_adj,
            feed_switch_reason=lpf_adj_reason,
            shield_enclosure_mm=shield_dict,
            stages=stages,
            dfm=dfm,
            lpf_response={
                "freq_mhz": lpf.freq_mhz,
                "s11_db": lpf.s11_db,
                "s21_db": lpf.s21_db,
                "s11": lpf.s11,
                "s21": lpf.s21,
                "s22": lpf.s22,
            },
        )

    if filter_kind == "microstrip_hairpin":
        # U-folded half-wave hairpin: return unwrapped l_half_i; 3D builder folds with slot_w = 1.4*W & bend comp
        slot_w = 1.4 * res_line.width_mm
        lengths = tuple(
            # The CAD fold adds 0.60 W to the centerline after the two bends.
            max(0.8, (l_half - 0.60 * res_line.width_mm) * _detune_length_scale(fbw, float(m[i + 1, i + 1])))
            for i in range(n)
        )
        l_arm_nom = max(1.8 * res_line.width_mm, 0.5 * (max(lengths) - slot_w + 0.60 * res_line.width_mm))
        gaps = tuple(
            # One of the two U arms participates. The measured 0.16/0.27 mm
            # gaps at h=0.508 give k / k_modal ~0.73/0.69 respectively.
            _parallel_arm_gap(fbw * float(m[i + 1, i + 2]), res_line.width_mm, eff_h, eff_er, eff_min_gap, 0.72)
            for i in range(n - 1)
        )
        # Estimate equivalent edge-coupled I/O gap for hairpin to inform DFM/auto-switch or coupled-arm mode
        io_k_in = math.sqrt(0.5 * math.pi * fbw) * m_s1
        io_k_out = math.sqrt(0.5 * math.pi * fbw) * m_nl
        io_gap_in_est = max(0.03, _gap_from_coupling_k(io_k_in * 0.42, eff_h, eff_er, scale=1.05, min_gap_mm=0.03))
        io_gap_out_est = max(0.03, _gap_from_coupling_k(io_k_out * 0.42, eff_h, eff_er, scale=1.05, min_gap_mm=0.03))
        min_io_gap_est = min(io_gap_in_est, io_gap_out_est)

        if feed_mode == "coupled":
            hp_feed: Literal["tapped", "coupled"] = "coupled"
            hp_auto = False
            hp_reason: str | None = (
                f"已选用端耦臂馈电 (s_io≈{min_io_gap_est:.3f} mm)"
                + (f"，注意低于加工极限 {eff_min_gap:.3f} mm" if min_io_gap_est < eff_min_gap else "")
            )
            tap_t_in: float | None = None
            tap_t_out: float | None = None
            tap_t: float | None = None
            io_gap_in: float | None = io_gap_in_est
            io_gap_out: float | None = io_gap_out_est
            dfm_gaps: tuple[float, ...] = (io_gap_in_est,) + gaps + (io_gap_out_est,)
        else:
            hp_feed = "tapped"
            hp_auto = feed_mode == "auto" and min_io_gap_est < eff_min_gap
            hp_reason = (
                f"发夹端耦等效间隙≈{min_io_gap_est:.3f} mm < 加工极限 {eff_min_gap:.3f} mm，"
                f"采用 50Ω 直接抽头馈电规避极限细缝"
                if hp_auto
                else "采用标准 50Ω 抽头馈电 (Wong / Hong-Lancaster Eq. 8.16)"
            )
            # CAD measures from the outer bend edge. The node is at the
            # midpoint of the horizontal bridge, half a slot farther along.
            tap_t_in = max(0.5 * feed_line.width_mm, lengths[0] / math.pi * math.asin(sin_arg_in) - 0.5 * slot_w)
            tap_t_out = max(0.5 * feed_line.width_mm, lengths[-1] / math.pi * math.asin(sin_arg_out) - 0.5 * slot_w)
            tap_t = 0.5 * (tap_t_in + tap_t_out)
            io_gap_in = None
            io_gap_out = None
            dfm_gaps = gaps

        if shield_enabled:
            enc_w = l_arm_nom + 2.0 * max(2.0, 3.5 * eff_h)
            enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
            shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
        dfm = evaluate_microstrip_dfm_rules(
            strip_widths_mm=[feed_line.width_mm, res_line.width_mm],
            gaps_mm=dfm_gaps,
            substrate_height_mm=eff_h,
            er=eff_er,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            enclosure_width_mm=enc_w,
            enclosure_height_mm=enc_h,
            process_tier=process_tier,
            min_gap_mm_override=min_gap_mm,
        )
        return PlanarFilterSynthResult(
            filter_kind=filter_kind,
            order=n,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=z0_ohm,
            substrate=sub,
            feed_width_mm=feed_line.width_mm,
            feed_length_mm=feed_l,
            resonator_width_mm=res_line.width_mm,
            resonator_lengths_mm=lengths,
            coupling_gaps_mm=gaps,
            miter_cut_mm=miter,
            unloaded_q=q_u,
            estimated_il_db=est_il_db,
            tap_offset_mm=tap_t,
            tap_offset_in_mm=tap_t_in,
            tap_offset_out_mm=tap_t_out,
            feed_mode=hp_feed,
            feed_auto_switched=hp_auto,
            feed_switch_reason=hp_reason,
            io_coupled_gap_in_mm=io_gap_in,
            io_coupled_gap_out_mm=io_gap_out,
            shield_enclosure_mm=shield_dict,
            dfm=dfm,
        )

    if filter_kind == "microstrip_open_loop":
        # Square open-loop half-wave resonator: `4 * (side - W) - open_gap` in `_open_loop_polygon`
        # measures the unmitered orthogonal corner-to-corner centerline perimeter, so add the 4-bend
        # Douville-James miter + inner-corner current-crowding electrical shortening compensation.
        open_gap = max(eff_min_gap, min(2.0 * res_line.width_mm, max(0.25, 0.85 * eff_h)))
        l_ol_base = l_half + _open_loop_four_bend_comp_mm(res_line.width_mm, miter, l_half, open_gap)
        lengths = tuple(
            max(0.5, l_ol_base * _detune_length_scale(fbw, float(m[i + 1, i + 1])))
            for i in range(n)
        )
        # Use mean detuned resonator length so uniformly detuned filters (M_11 == M_22 != 0) preserve M_ii in 3D CAD
        l_mean = sum(lengths) / max(1, len(lengths))
        side_nom = max(3.2 * res_line.width_mm, 0.25 * (l_mean + open_gap) + res_line.width_mm)
        side_in = max(3.2 * res_line.width_mm, 0.25 * (lengths[0] + open_gap) + res_line.width_mm)
        side_out = max(3.2 * res_line.width_mm, 0.25 * (lengths[-1] + open_gap) + res_line.width_mm)
        cross_list: list[dict[str, Any]] = []
        all_gaps = [open_gap]
        for i in range(1, n + 1):
            for j in range(i + 2, n + 1):
                mv = float(m[i, j])
                if abs(mv) > 1e-4:
                    # Negative M_ij -> electric coupling (open gaps facing); Positive -> magnetic (closed backs facing)
                    c_mode = "electric_open_face" if mv < 0.0 else "magnetic_closed_face"
                    g_cross = _parallel_arm_gap(
                        fbw * mv, res_line.width_mm, eff_h, eff_er, eff_min_gap, 0.38 if mv < 0.0 else 0.5,
                    )
                    all_gaps.append(g_cross)
                    cross_list.append(
                        {"i": i, "j": j, "m_ij": round(mv, 5), "coupling_mode": c_mode, "gap_mm": round(g_cross, 4)}
                    )
        folded = bool(cross_list) and n >= 4 and n % 2 == 0
        # Mixed coupling along one side of an open loop. For folded CQ
        # the central pair couples through the full closed back.
        gaps = tuple(
            _parallel_arm_gap(
                fbw * float(m[i, i + 1]), res_line.width_mm, eff_h, eff_er, eff_min_gap,
                0.50 if folded and i == n // 2 else 0.40,
            )
            for i in range(1, n)
        )
        all_gaps.extend(gaps)

        col_elec_0 = bool(float(m[1, n]) < 0.0) if folded else False

        def loop_tap(side: float, length: float, sin_arg: float) -> float:
            if not folded:
                return side * math.asin(sin_arg) / math.pi
            travel = max(0.0, 0.5 * (side - feed_line.width_mm) - 0.15 * res_line.width_mm - miter)
            t_node = length * math.asin(sin_arg) / math.pi
            if col_elec_0:
                # Continuous perimeter coordinate t >= 0 measured from the outer closed-back
                # symmetry plane / voltage node: [0, back_span] taps along the outer closed back
                # via a 50-Ohm L-riser; (back_span, back_span + 2*travel] wraps onto the outer
                # vertical side arm for ultra-wideband low-Qe designs. Factor 0.86 accounts for
                # finite tap strip width W_f and 3D L-junction reactive coupling.
                back_span = max(0.0, 0.5 * (side - feed_line.width_mm))
                return min(back_span + 2.0 * travel, max(0.15, 0.86 * t_node))
            # Magnetic column-0 cross-coupling (closed backs facing inward across cross_gap):
            # tap directly along the outer vertical side arm starting clear of the closed-bend miter.
            t_side_start = max(0.0, (side - res_line.width_mm) - travel)
            return min(2.0 * travel, max(0.15, t_node - t_side_start))

        tap_t_in = loop_tap(side_in, lengths[0], sin_arg_in)
        tap_t_out = loop_tap(side_out, lengths[-1], sin_arg_out)
        tap_t = 0.5 * (tap_t_in + tap_t_out)
        if shield_enabled:
            enc_w = (2.2 * side_nom if cross_list else side_nom) + 2.0 * max(2.0, 3.5 * eff_h)
            enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
            shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
        dfm = evaluate_microstrip_dfm_rules(
            strip_widths_mm=[feed_line.width_mm, res_line.width_mm],
            gaps_mm=all_gaps,
            substrate_height_mm=eff_h,
            er=eff_er,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            enclosure_width_mm=enc_w,
            enclosure_height_mm=enc_h,
            process_tier=process_tier,
            min_gap_mm_override=min_gap_mm,
        )
        return PlanarFilterSynthResult(
            filter_kind=filter_kind,
            order=n,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=z0_ohm,
            substrate=sub,
            feed_width_mm=feed_line.width_mm,
            feed_length_mm=feed_l,
            resonator_width_mm=res_line.width_mm,
            resonator_lengths_mm=lengths,
            coupling_gaps_mm=gaps,
            miter_cut_mm=miter,
            unloaded_q=q_u,
            estimated_il_db=est_il_db,
            tap_offset_mm=tap_t,
            tap_offset_in_mm=tap_t_in,
            tap_offset_out_mm=tap_t_out,
            feed_mode="tapped",
            feed_switch_reason=f"开环谐振器采用 50Ω 抽头馈电，耦合缝与开口缝下限遵循 {eff_min_gap:.3f} mm PCB 加工极限",
            open_loop_side_mm=side_nom,
            open_loop_gap_mm=open_gap,
            cross_coupling_pairs=tuple(cross_list),
            shield_enclosure_mm=shield_dict,
            dfm=dfm,
        )

    if filter_kind == "microstrip_radial_stub":
        rad = dimension_radial_stub_lpf(
            order=n,
            cutoff_freq_mhz=center_freq_mhz,
            return_loss_db=float(return_loss_db),
            z0_ohm=z0_ohm,
            z_high_ohm=float(lpf_z_high_ohm),
            angle_deg=float(radial_angle_deg),
            butterfly=bool(radial_butterfly),
            er=eff_er,
            height_mm=eff_h,
            thickness_mm=eff_cu,
            min_trace_mm=eff_min_gap if feed_mode == "auto" else None,
            max_freq_mult=float(lpf_max_freq_mult),
            rejection_goals=rejection_goals,
        )
        widths = [float(st["width_mm"]) for st in rad.stages]
        lengths = tuple(float(st["length_mm"]) for st in rad.stages)
        max_ro = max((float(st.get("r_outer_mm", 0.0)) for st in rad.stages), default=1.0)
        if shield_enabled:
            enc_w = (2.0 * max_ro if rad.butterfly else max_ro) + 4.0 * eff_h
            enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
            shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
        dfm = evaluate_microstrip_dfm_rules(
            strip_widths_mm=[feed_line.width_mm] + widths,
            gaps_mm=[],
            substrate_height_mm=eff_h,
            er=eff_er,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=0.0,
            enclosure_width_mm=enc_w,
            enclosure_height_mm=enc_h,
            process_tier=process_tier,
            min_gap_mm_override=min_gap_mm,
        )
        tz_list = [float(st["f_tz_mhz"]) for st in rad.stages if st.get("f_tz_mhz") is not None]
        tz_note = f"，首个扇形阻带零点 f_tz≈{min(tz_list):.0f} MHz" if tz_list else ""
        return PlanarFilterSynthResult(
            filter_kind=filter_kind,
            order=n,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=z0_ohm,
            substrate=sub,
            feed_width_mm=feed_line.width_mm,
            feed_length_mm=feed_l,
            resonator_width_mm=widths[0] if widths else res_line.width_mm,
            resonator_lengths_mm=lengths,
            coupling_gaps_mm=(),
            miter_cut_mm=0.0,
            unloaded_q=q_u,
            estimated_il_db=max(0.05, 0.90 * lpf_est_il_db),
            feed_mode="tapped",
            feed_auto_switched=(abs(rad.z_high_ohm - lpf_z_high_ohm) > 0.5),
            feed_switch_reason=(
                f"{'蝴蝶双扇形' if rad.butterfly else '单侧扇形'}电容低通 (张角 α={rad.angle_deg:.1f}°, "
                f"Z_high={rad.z_high_ohm:.1f}Ω{tz_note})"
            ),
            shield_enclosure_mm=shield_dict,
            stages=rad.stages,
            dfm=dfm,
            lpf_response={
                "freq_mhz": rad.freq_mhz,
                "s11_db": rad.s11_db,
                "s21_db": rad.s21_db,
                "s11": rad.s11,
                "s21": rad.s21,
                "s22": rad.s22,
            },
        )

    if filter_kind == "microstrip_spiral_lc":
        sp = dimension_spiral_lc_lpf(
            order=n,
            cutoff_freq_mhz=center_freq_mhz,
            return_loss_db=float(return_loss_db),
            z0_ohm=z0_ohm,
            z_high_ohm=float(lpf_z_high_ohm),
            z_low_ohm=float(lpf_z_low_ohm),
            shape=spiral_shape,
            er=eff_er,
            height_mm=eff_h,
            thickness_mm=eff_cu,
            min_trace_mm=eff_min_gap if feed_mode == "auto" else None,
            max_freq_mult=float(lpf_max_freq_mult),
            rejection_goals=rejection_goals,
        )
        widths = [float(st["width_mm"]) for st in sp.stages]
        lengths = tuple(float(st["length_mm"]) for st in sp.stages)
        if sp.shape == "t_stub":
            max_y_reach = max(
                (
                    float(st.get("l_neck_mm", 0.0)) + float(st.get("l_patch_mm", 0.0))
                    for st in sp.stages
                    if st.get("role") == "t_stub_capacitor"
                ),
                default=2.0,
            )
            if shield_enabled:
                enc_w = 2.0 * max_y_reach + 4.0 * eff_h
                enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
                shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
            dfm_widths = [feed_line.width_mm] + [
                float(st.get("w_neck_mm", st["width_mm"])) for st in sp.stages
            ]
            loop_gaps: list[float] = []
            tz_list = [float(st["f_tz_mhz"]) for st in sp.stages if st.get("f_tz_mhz") is not None]
            tz_note = f"，首个 T 形支节阻带零点 f_tz≈{min(tz_list):.0f} MHz" if tz_list else ""
            reason_txt = (
                f"半集总 T 形支节 LC 低通 (高阻主线 Z_L={sp.z_high_ohm:.1f}Ω + 上下交替窄颈宽贴片 Z_C={sp.z_low_ohm:.1f}Ω{tz_note})"
            )
        else:
            max_d = max((float(st.get("d_out_mm", 0.0)) for st in sp.stages), default=1.0)
            if shield_enabled:
                enc_w = 2.0 * max_d + 4.0 * eff_h
                enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
                shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
            dfm_widths = [feed_line.width_mm] + widths
            loop_gaps = [float(st["d_in_mm"]) for st in sp.stages if st["role"] == "loop_inductor"]
            srf_list = [float(st["f_srf_mhz"]) for st in sp.stages if st.get("f_srf_mhz") is not None]
            srf_note = f"，最低环形自谐振 f_SRF≈{min(srf_list):.0f} MHz" if srf_list else ""
            reason_txt = (
                f"单层{'八角' if sp.shape == 'octagonal' else '方形'}环形电感半集总 LC 低通 "
                f"(Mohan-Grover 镜像修正, Z_L={sp.z_high_ohm:.1f}Ω / Z_C={sp.z_low_ohm:.0f}Ω{srf_note})"
            )
        dfm = evaluate_microstrip_dfm_rules(
            strip_widths_mm=dfm_widths,
            gaps_mm=loop_gaps,
            substrate_height_mm=eff_h,
            er=eff_er,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=0.0,
            enclosure_width_mm=enc_w,
            enclosure_height_mm=enc_h,
            process_tier=process_tier,
            min_gap_mm_override=min_gap_mm,
        )
        return PlanarFilterSynthResult(
            filter_kind=filter_kind,
            order=n,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=z0_ohm,
            substrate=sub,
            feed_width_mm=feed_line.width_mm,
            feed_length_mm=feed_l,
            resonator_width_mm=widths[0] if widths else res_line.width_mm,
            resonator_lengths_mm=lengths,
            coupling_gaps_mm=(),
            miter_cut_mm=0.0,
            unloaded_q=q_u,
            estimated_il_db=max(0.06, 1.05 * lpf_est_il_db),
            feed_mode="tapped",
            feed_auto_switched=(abs(sp.z_high_ohm - lpf_z_high_ohm) > 0.5),
            feed_switch_reason=reason_txt,
            shield_enclosure_mm=shield_dict,
            stages=sp.stages,
            dfm=dfm,
            lpf_response={
                "freq_mhz": sp.freq_mhz,
                "s11_db": sp.s11_db,
                "s21_db": sp.s21_db,
                "s11": sp.s11,
                "s21": sp.s21,
                "s22": sp.s22,
            },
        )

    if filter_kind == "microstrip_stub_lc":
        # T-shaped Stub-Loaded LC Resonator BPF (Hong & Lancaster Ch. 5-6 / Matthaei Ch. 10):
        # Grounded narrow inductive stub (theta_L ~ 42 deg + via L_via) resonating with wide open capacitive patch.
        min_drill = PROCESS_LIMITS[process_tier].min_drill_mm
        via_floor = max(min_drill, 0.20 if process_tier != "thin_film" else min_drill)
        eff_z_ind = max(z0_ohm + 8.0, min(115.0, float(stub_ind_z_ohm)))
        ind_line = microstrip_synthesize_width(eff_z_ind, eff_h, eff_er, center_freq_mhz, eff_cu)
        if ind_line.width_mm < max(eff_min_gap, 1.35 * via_floor):
            z_lo_b, z_hi_b = max(35.0, z0_ohm * 0.8), eff_z_ind
            req_w = max(eff_min_gap, 1.35 * via_floor)
            for _ in range(20):
                z_mid = 0.5 * (z_lo_b + z_hi_b)
                if microstrip_synthesize_width(z_mid, eff_h, eff_er, center_freq_mhz, eff_cu).width_mm >= req_w:
                    z_lo_b = z_mid
                else:
                    z_hi_b = z_mid
            eff_z_ind = math.floor(z_lo_b * 10.0) / 10.0
            ind_line = microstrip_synthesize_width(eff_z_ind, eff_h, eff_er, center_freq_mhz, eff_cu)

        eff_z_cap = min(eff_z_ind - 12.0, max(15.0, float(stub_cap_z_ohm)))
        cap_line = microstrip_synthesize_width(eff_z_cap, eff_h, eff_er, center_freq_mhz, eff_cu)
        via_d = max(via_floor, min(0.65 * ind_line.width_mm, max(via_floor, eff_h / 3.5)))
        omega = 2.0 * math.pi * center_freq_mhz * 1e6
        l_via_h = (MU0 * (eff_h * 1e-3) / (2.0 * math.pi)) * math.log(max(1.5, 4.0 * eff_h / max(via_d, 0.05)))

        # Target compact inductive electrical length theta_L = 42 deg; reduce down to 18 deg at high f0
        # so the open capacitive T-head stays >= 0.35 mm and exact transverse resonance Y_in(w0) = 0 holds.
        x_via_f0 = omega * l_via_h

        def _loaded_ind_reactance(z_l: float, th_l: float, x_v: float) -> float:
            tan_l = math.tan(th_l)
            den_l = z_l - x_v * tan_l
            if den_l <= 0.15 * z_l:
                return z_l * tan_l + x_v / max(math.cos(th_l) ** 2, 0.15)
            return z_l * (x_v + z_l * tan_l) / den_l

        # Keep cap patch width <= 2.4 * ind_line.width_mm so adjacent capacitive heads stay compact
        w_cap_eff = min(cap_line.width_mm, max(ind_line.width_mm * 1.45, 2.4 * ind_line.width_mm))
        if abs(w_cap_eff - cap_line.width_mm) > 1e-3:
            cap_line = microstrip_analyze(w_cap_eff, eff_h, eff_er, center_freq_mhz, eff_cu)
            eff_z_cap = cap_line.z0_ohm

        theta_l_deg = 42.0
        while True:
            theta_l_nom = math.radians(theta_l_deg)
            x_ind_nom = _loaded_ind_reactance(eff_z_ind, theta_l_nom, x_via_f0)
            theta_c_eff = math.atan(eff_z_cap / max(x_ind_nom, 1.0))
            l_cap_raw = (theta_c_eff / (2.0 * math.pi)) * cap_line.lambda_g_mm - cap_line.delta_l_open_mm
            if l_cap_raw >= 0.35 or theta_l_deg <= 18.0:
                break
            theta_l_deg = max(18.0, theta_l_deg - 4.0)

        l_eq_nh_nom = (x_ind_nom / omega) * 1e9
        c_eq_pf_nom = (1.0 / (omega * x_ind_nom)) * 1e12
        l_ind_elec = max(0.35, (theta_l_nom / (2.0 * math.pi)) * ind_line.lambda_g_mm)
        v_eff_nom = min(via_d, max(0.10, 0.78 * ind_line.width_mm))
        vy_nom = max(0.55 * v_eff_nom, min(0.5 * ind_line.width_mm, 0.35 * l_ind_elec))
        # Physical stem includes grounded via-foot margin vy below the active inductive length l_ind_elec
        l_cap_nom = max(0.28, l_cap_raw)
        r_spur1 = solve_stub_lc_first_spurious_ratio(
            z_ind_ohm=eff_z_ind,
            z_cap_ohm=eff_z_cap,
            theta_l_rad=theta_l_nom,
            theta_c_rad=theta_c_eff,
            x_via_f0_ohm=x_via_f0,
        )

        gaps = tuple(
            _gap_from_coupling_k(fbw * float(m[i + 1, i + 2]), eff_h, eff_er, scale=1.20, min_gap_mm=eff_min_gap)
            for i in range(n - 1)
        )
        lengths_list: list[float] = []
        slr_stages: list[dict[str, Any]] = []
        for i in range(n):
            sc = _detune_length_scale(fbw, float(m[i + 1, i + 1]))
            li = max(0.35 + vy_nom, l_ind_elec * sc + vy_nom)
            lc = max(0.28, l_cap_nom * sc)
            lt = li + lc
            lengths_list.append(lt)
            slr_stages.append(
                {
                    "index": i + 1,
                    "role": "stub_lc_resonator",
                    "width_mm": round(ind_line.width_mm, 4),
                    "length_mm": round(lt, 4),
                    "l_ind_mm": round(li, 4),
                    "w_ind_mm": round(ind_line.width_mm, 4),
                    "l_cap_mm": round(lc, 4),
                    "w_cap_mm": round(cap_line.width_mm, 4),
                    "z_ind_ohm": round(eff_z_ind, 2),
                    "z_cap_ohm": round(eff_z_cap, 2),
                    "theta_l_deg": round(theta_l_deg, 1),
                    "theta_c_deg": round(math.degrees(theta_c_eff), 1),
                    "l_eq_nh": round(l_eq_nh_nom * sc, 4),
                    "c_eq_pf": round(c_eq_pf_nom * sc, 4),
                    "via_d_mm": round(via_d, 4),
                    "gap_next_mm": round(gaps[i], 4) if i < n - 1 else None,
                }
            )
        lengths = tuple(lengths_list)

        # Solve tapped feed position from via center vy using exact tap-node susceptance slope:
        # Q_ext(y) = (w0 * Z0 / 2) * dB_tap(w, y)/dw |_{w0}
        def _solve_stub_lc_tap(q_ext_target: float, l_ind_phys: float) -> float:
            l_elec = max(0.20, l_ind_phys - vy_nom)
            eps_r = 1e-4

            def _b_tap(r_freq: float, frac: float) -> float:
                th1 = theta_l_nom * frac * r_freq
                th2 = theta_l_nom * (1.0 - frac) * r_freq
                thc = theta_c_eff * r_freq
                xv = x_via_f0 * r_freq
                t1 = math.tan(th1)
                x_down = eff_z_ind * (xv + eff_z_ind * t1) / max(1e-6, eff_z_ind - xv * t1)
                x_cap = -eff_z_cap / max(1e-6, math.tan(thc))
                t2 = math.tan(th2)
                x_up = eff_z_ind * (x_cap + eff_z_ind * t2) / (eff_z_ind - x_cap * t2)
                b_d = -1.0 / (x_down if abs(x_down) > 1e-9 else 1e-9)
                b_u = -1.0 / (x_up if abs(x_up) > 1e-9 else 1e-9)
                return b_d + b_u

            def _q_at_frac(frac: float) -> float:
                db_dr = (_b_tap(1.0 + eps_r, frac) - _b_tap(1.0 - eps_r, frac)) / (2.0 * eps_r)
                return 0.5 * z0_ohm * abs(db_dr)

            f_lo, f_hi = 0.04, 0.96
            if _q_at_frac(f_hi) >= q_ext_target:
                f_sol = f_hi
            elif _q_at_frac(f_lo) <= q_ext_target:
                f_sol = f_lo
            else:
                for _ in range(26):
                    f_mid = 0.5 * (f_lo + f_hi)
                    if _q_at_frac(f_mid) > q_ext_target:
                        f_lo = f_mid
                    else:
                        f_hi = f_mid
                f_sol = 0.5 * (f_lo + f_hi)
            y_raw = vy_nom + f_sol * l_elec
            # Keep safely above via pad and strictly below capacitive T-head bottom edge
            y_lo = max(vy_nom + 0.55 * v_eff_nom + 0.06, 0.18)
            y_hi = max(y_lo, l_ind_phys - 0.06)
            return max(y_lo, min(y_hi, y_raw))

        l_ind_in = float(slr_stages[0]["l_ind_mm"])
        l_ind_out = float(slr_stages[-1]["l_ind_mm"])
        tap_t_in = _solve_stub_lc_tap(q_ext_in, l_ind_in)
        tap_t_out = _solve_stub_lc_tap(q_ext_out, l_ind_out)
        tap_t = 0.5 * (tap_t_in + tap_t_out)

        if shield_enabled:
            enc_w = max(lengths) + 4.0 * eff_h
            enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
            shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
        dfm = evaluate_microstrip_dfm_rules(
            strip_widths_mm=[feed_line.width_mm, ind_line.width_mm, cap_line.width_mm],
            gaps_mm=gaps,
            substrate_height_mm=eff_h,
            er=eff_er,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            ground_via_diameter_mm=via_d,
            enclosure_width_mm=enc_w,
            enclosure_height_mm=enc_h,
            process_tier=process_tier,
            min_gap_mm_override=min_gap_mm,
        )
        return PlanarFilterSynthResult(
            filter_kind=filter_kind,
            order=n,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=z0_ohm,
            substrate=sub,
            feed_width_mm=feed_line.width_mm,
            feed_length_mm=feed_l,
            resonator_width_mm=ind_line.width_mm,
            resonator_lengths_mm=lengths,
            coupling_gaps_mm=gaps,
            miter_cut_mm=0.0,
            unloaded_q=q_u * 0.96,
            estimated_il_db=est_il_db / 0.96,
            tap_offset_mm=tap_t,
            tap_offset_in_mm=tap_t_in,
            tap_offset_out_mm=tap_t_out,
            feed_mode="tapped",
            feed_switch_reason=(
                f"支节 LC 谐振器 (短路感性支节 θ_L={theta_l_deg:.0f}°/Z_L={eff_z_ind:.0f}Ω/L≈{l_eq_nh_nom:.2f}nH + "
                f"开路电容头 Z_C={eff_z_cap:.0f}Ω/C≈{c_eq_pf_nom:.2f}pF，过孔 Ø{via_d:.2f}mm，首个高阶谐波 ≈{r_spur1:.2f}f₀)"
            ),
            ground_via_diameter_mm=via_d,
            shield_enclosure_mm=shield_dict,
            stages=tuple(slr_stages),
            dfm=dfm,
        )

    if filter_kind == "microstrip_interdigital":
        # microstrip_interdigital: alternating quarter-wave resonators grounded via plated through-vias
        min_drill = PROCESS_LIMITS[process_tier].min_drill_mm
        via_floor = max(min_drill, 0.20 if process_tier != "thin_film" else min_drill)
        via_d = max(via_floor, min(0.60 * res_line.width_mm, max(via_floor, eff_h / 4.0)))
        # Grounded via inductance foreshortening: L_via ~ (MU0*h/(2*pi)) * ln(4*h/d) -> dL_via = (omega*L_via / Z_res) * lambda_g / (2*pi)
        l_via_h = (MU0 * (eff_h * 1e-3) / (2.0 * math.pi)) * math.log(max(1.5, 4.0 * eff_h / max(via_d, 0.05)))
        omega = 2.0 * math.pi * center_freq_mhz * 1e6
        dl_via_mm = (omega * l_via_h / max(res_z, 10.0)) * (res_line.lambda_g_mm / (2.0 * math.pi))
        l_qtr = max(0.35, 0.25 * res_line.lambda_g_mm - res_line.delta_l_open_mm - dl_via_mm)
        lengths = tuple(
            max(0.30, l_qtr * _detune_length_scale(fbw, float(m[i + 1, i + 1])))
            for i in range(n)
        )
        gaps = tuple(
            # Alternating short/open ends: the full quarter-wave overlap
            # contributes electric and magnetic terms (2/pi each).
            _parallel_arm_gap(fbw * float(m[i + 1, i + 2]), res_line.width_mm, eff_h, eff_er, eff_min_gap, 4.0 / math.pi)
            for i in range(n - 1)
        )
        tap_t_in = (2.0 * lengths[0] / math.pi) * math.asin(sin_arg_in)
        tap_t_out = (2.0 * lengths[-1] / math.pi) * math.asin(sin_arg_out)
        tap_t = 0.5 * (tap_t_in + tap_t_out)
        if shield_enabled:
            enc_w = max(lengths) + 4.0 * eff_h
            enc_h = float(shield_air_height_mm) if shield_air_height_mm else max(4.0 * eff_h, 2.5)
            shield_dict = {"width_mm": round(enc_w, 3), "air_height_mm": round(enc_h, 3)}
        dfm = evaluate_microstrip_dfm_rules(
            strip_widths_mm=[feed_line.width_mm, res_line.width_mm],
            gaps_mm=gaps,
            substrate_height_mm=eff_h,
            er=eff_er,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            ground_via_diameter_mm=via_d,
            enclosure_width_mm=enc_w,
            enclosure_height_mm=enc_h,
            process_tier=process_tier,
            min_gap_mm_override=min_gap_mm,
        )
        return PlanarFilterSynthResult(
            filter_kind=filter_kind,
            order=n,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            z0_ohm=z0_ohm,
            substrate=sub,
            feed_width_mm=feed_line.width_mm,
            feed_length_mm=feed_l,
            resonator_width_mm=res_line.width_mm,
            resonator_lengths_mm=lengths,
            coupling_gaps_mm=gaps,
            miter_cut_mm=0.0,
            unloaded_q=q_u,
            estimated_il_db=est_il_db,
            tap_offset_mm=tap_t,
            tap_offset_in_mm=tap_t_in,
            tap_offset_out_mm=tap_t_out,
            feed_mode="tapped",
            feed_switch_reason=f"交指滤波器采用 50Ω 抽头馈电，指间缝宽下限 {eff_min_gap:.3f} mm · 接地过孔 ≥ Ø{min_drill:.2f} mm",
            ground_via_diameter_mm=via_d,
            shield_enclosure_mm=shield_dict,
            dfm=dfm,
        )

    raise ValueError(f"Unsupported microstrip filter_kind: {filter_kind!r}")
