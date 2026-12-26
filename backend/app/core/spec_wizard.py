"""Stage ① Spec-to-Order, Topology & Group-Delay Equalization Wizard (Wave B1).

100% zero-IO pure-math module:
  * Converts physical stopband rejection specs `(freq_mhz, min_atten_db)` via exact
    bandpass-to-lowpass mapping `Omega(f) = (f0/BW) * (f/f0 - f0/f)`.
  * Evaluates passband RL, IL, and 70% group-delay variation on exact geometric bandpass
    edges `lowpass_to_bandpass_freq_mhz([-1, +1], f0, bw)`.
  * Computes exact all-pole Chebyshev minimal order as a baseline.
  * Searches candidate orders (`2..max_order`) across all-pole `inline`, single-TZ `ct`,
    dual-TZ `cq`/`folded`, and optional real-axis group-delay equalization pairs `±sigma`.
  * Synthesizes and simulates EVERY candidate through the real Cameron synthesis engine
    so returned margins, stopband attenuations, passband RL under finite Q_u, and
    group-delay variations are exact.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.response import (
    bandpass_to_lowpass_omega,
    lowpass_to_bandpass_freq_mhz,
    simulate_coupling_matrix,
)
from app.core.synth import synthesize_coupling_matrix


@dataclass(frozen=True)
class StopbandConstraint:
    """Single point or interval stopband rejection requirement in MHz / dB."""

    freq_mhz: float
    min_atten_db: float
    freq_end_mhz: float | None = None


def _validate_finite_pos(name: str, val: float) -> float:
    v = float(val)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive, got {val!r}.")
    return v


def _chebyshev_min_order_for_point(omega_abs: float, atten_db: float, return_loss_db: float) -> int:
    """Exact analytical Chebyshev order N for |Omega| > 1, stopband attenuation, and passband RL."""
    eps_sq = 1.0 / max(1e-12, (10.0 ** (return_loss_db / 10.0)) - 1.0)
    stop_ratio = max(1e-12, (10.0 ** (atten_db / 10.0)) - 1.0)
    if stop_ratio <= eps_sq:
        return 2
    num = math.acosh(math.sqrt(stop_ratio / eps_sq))
    den = math.acosh(max(1.0 + 1e-9, omega_abs))
    return max(2, int(math.ceil(num / den)))


def _evaluate_candidate(
    *,
    order: int,
    topology: str,
    tz_list: list[complex],
    center_freq_mhz: float,
    bandwidth_mhz: float,
    return_loss_db: float,
    constraints: list[tuple[StopbandConstraint, float]],
    max_gd_variation_ns: float | None,
    unloaded_q: float | None,
    rationale: str,
) -> dict[str, Any] | None:
    """Synthesize and simulate one candidate filter, verifying stopband, passband RL & GD specs."""
    try:
        synth = synthesize_coupling_matrix(
            order=order,
            return_loss_db=return_loss_db,
            transmission_zeros=tz_list,
            topology=topology,
            prototype="generalized_chebyshev",
        )
    except Exception:  # noqa: BLE001
        return None

    # Evaluate exact S21 at each requested stopband point or dense interval (catching rebound lobes)
    sample_freqs: list[float] = []
    slices: list[tuple[int, int]] = []
    for c, _ in constraints:
        start_i = len(sample_freqs)
        if c.freq_end_mhz is not None and c.freq_end_mhz > c.freq_mhz:
            sample_freqs.extend(np.linspace(c.freq_mhz, c.freq_end_mhz, 11, dtype=np.float64).tolist())
        else:
            sample_freqs.append(c.freq_mhz)
        slices.append((start_i, len(sample_freqs)))
    unique_stop_freqs, inv_idx = np.unique(np.asarray(sample_freqs, dtype=np.float64), return_inverse=True)
    sim_stop = simulate_coupling_matrix(
        synth.matrix,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=unique_stop_freqs,
        unloaded_q=unloaded_q,
    )
    stop_checks: list[dict[str, Any]] = []
    worst_margin_db = float("inf")
    stop_all_met = True
    for idx, ((c, omega_s), (s_i, e_i)) in enumerate(zip(constraints, slices, strict=True)):
        seg_s21 = sim_stop.s21_db[inv_idx[s_i:e_i]]
        achieved_atten = float(-np.max(seg_s21))
        margin = achieved_atten - c.min_atten_db
        # Strict floating-point tolerance only (no -0.15 dB slack that fabricates order savings)
        passed = margin >= -1e-3
        if not passed:
            stop_all_met = False
        if margin < worst_margin_db:
            worst_margin_db = margin
        check_row: dict[str, Any] = {
            "freq_mhz": round(c.freq_mhz, 3),
            "omega_norm": round(omega_s, 4),
            "required_atten_db": round(c.min_atten_db, 2),
            "achieved_atten_db": round(achieved_atten, 2),
            "margin_db": round(margin, 2),
            "passed": passed,
        }
        if c.freq_end_mhz is not None and c.freq_end_mhz > c.freq_mhz:
            check_row["freq_end_mhz"] = round(c.freq_end_mhz, 3)
        stop_checks.append(check_row)

    # Evaluate passband RL, IL, and group-delay variation on EXACT geometric bandpass edges Omega in [-1, +1]
    pb_omega = np.linspace(-1.0, 1.0, 121)
    pb_freqs = lowpass_to_bandpass_freq_mhz(pb_omega, center_freq_mhz, bandwidth_mhz)
    sim_pb = simulate_coupling_matrix(
        synth.matrix,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=pb_freqs,
        unloaded_q=unloaded_q,
    )
    inband_rl_db = float(-np.max(sim_pb.s11_db))
    inband_il_db = float(-np.min(sim_pb.s21_db))
    rl_met = inband_rl_db >= (return_loss_db - 0.15)

    inner_mask = np.abs(pb_omega) <= 0.70
    gd_inner = sim_pb.group_delay_ns[inner_mask] if np.any(inner_mask) else sim_pb.group_delay_ns
    gd_var_ns = float(np.max(gd_inner) - np.min(gd_inner)) if gd_inner.size >= 2 else 0.0
    gd_met = True if max_gd_variation_ns is None else (gd_var_ns <= max_gd_variation_ns + 1e-6)

    all_met = stop_all_met and rl_met and gd_met
    tz_serialized = [{"real": round(float(z.real), 4), "imag": round(float(z.imag), 4)} for z in tz_list]

    return {
        "order": order,
        "topology": synth.matrix.topology,
        "transmission_zeros": tz_serialized,
        "all_specs_met": all_met,
        "stopband_met": stop_all_met,
        "rl_met": rl_met,
        "gd_met": gd_met,
        "worst_stopband_margin_db": round(float(worst_margin_db), 2),
        "inband_rl_db": round(inband_rl_db, 2),
        "inband_il_db": round(inband_il_db, 3),
        "passband_gd_variation_ns": round(gd_var_ns, 3),
        "stopband_checks": stop_checks,
        "rationale": rationale,
        "matrix": synth.matrix.matrix.tolist(),
    }


def _place_j_tz(omega_s: float) -> float:
    """Place an imaginary-axis attenuation pole at/near the dominant stopband constraint.

    When `1.02 < |omega_s| <= 1.12`, place the pole directly at `omega_s` so the stopband
    constraint is never stranded on the pre-notch transition slope.
    """
    sign = 1.0 if omega_s >= 0.0 else -1.0
    mag = abs(omega_s)
    if mag <= 1.12:
        tz_mag = mag
    else:
        tz_mag = max(1.08, min(mag * 0.98, 1.06 + 0.92 * (mag - 1.0)))
    return round(sign * tz_mag, 3)


def recommend_filter_spec(
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    return_loss_db: float = 20.0,
    stopband_specs: Sequence[StopbandConstraint | dict[str, Any]],
    max_gd_variation_ns: float | None = None,
    unloaded_q: float | None = None,
    max_order: int = 10,
    allow_transmission_zeros: bool = True,
    deadline_s: float = 15.0,
) -> dict[str, Any]:
    """Recommend minimal-order topology, transmission zeros, and GD equalization from RF specs."""
    f0 = _validate_finite_pos("center_freq_mhz", center_freq_mhz)
    bw = _validate_finite_pos("bandwidth_mhz", bandwidth_mhz)
    if bw >= 1.8 * f0:
        raise ValueError(f"bandwidth_mhz ({bw}) must be < 1.8 * center_freq_mhz ({f0}).")
    rl = float(return_loss_db)
    if not math.isfinite(rl) or not (6.0 < rl <= 40.0):
        raise ValueError(f"return_loss_db must be in (6, 40], got {return_loss_db!r}.")
    if max_gd_variation_ns is not None:
        _validate_finite_pos("max_gd_variation_ns", max_gd_variation_ns)
    if unloaded_q is not None:
        _validate_finite_pos("unloaded_q", unloaded_q)
    max_n = int(max_order)
    if not (2 <= max_n <= 16):
        raise ValueError(f"max_order must be in [2, 16], got {max_order!r}.")
    if not stopband_specs:
        raise ValueError("At least one stopband constraint {freq_mhz, min_atten_db} is required.")

    parsed: list[tuple[StopbandConstraint, float]] = []
    for idx, item in enumerate(stopband_specs):
        if isinstance(item, StopbandConstraint):
            sc = item
        elif isinstance(item, dict):
            f_end_raw = item.get("freq_end_mhz")
            f_end = _validate_finite_pos(f"stopband_specs[{idx}].freq_end_mhz", f_end_raw) if f_end_raw is not None else None
            sc = StopbandConstraint(
                freq_mhz=_validate_finite_pos(f"stopband_specs[{idx}].freq_mhz", item["freq_mhz"]),
                min_atten_db=_validate_finite_pos(f"stopband_specs[{idx}].min_atten_db", item["min_atten_db"]),
                freq_end_mhz=f_end,
            )
        else:
            raise ValueError(f"Invalid stopband_specs[{idx}] entry: {item!r}")
        if sc.min_atten_db > 140.0:
            raise ValueError(f"stopband_specs[{idx}].min_atten_db ({sc.min_atten_db}) exceeds 140 dB limit.")
        omega_start = float(bandpass_to_lowpass_omega(np.array([sc.freq_mhz]), f0, bw)[0])
        if abs(omega_start) <= 1.02:
            raise ValueError(
                f"Stopband frequency {sc.freq_mhz} MHz (|Omega|={abs(omega_start):.3f}) lies inside the passband."
            )
        omega_s = omega_start
        if sc.freq_end_mhz is not None:
            if sc.freq_end_mhz <= sc.freq_mhz:
                raise ValueError(f"stopband_specs[{idx}].freq_end_mhz must exceed freq_mhz.")
            omega_end = float(bandpass_to_lowpass_omega(np.array([sc.freq_end_mhz]), f0, bw)[0])
            if abs(omega_end) <= 1.02 or (omega_start * omega_end <= 0.0):
                raise ValueError(
                    f"Stopband interval [{sc.freq_mhz}, {sc.freq_end_mhz}] MHz intersects the passband."
                )
            # Dominant edge of interval is the one closest to the passband
            omega_s = omega_start if abs(omega_start) <= abs(omega_end) else omega_end
        parsed.append((sc, omega_s))

    cheb_orders = [_chebyshev_min_order_for_point(abs(w), c.min_atten_db, rl) for c, w in parsed]
    cheb_min_order = max(2, max(cheb_orders))

    # Select order-driving stopband points (highest required Chebyshev order, breaking ties by closest |Omega|)
    def _severity_key(item: tuple[StopbandConstraint, float]) -> tuple[int, float]:
        sc, w = item
        return (_chebyshev_min_order_for_point(abs(w), sc.min_atten_db, rl), -abs(w))

    lower_pts = [(c, w) for c, w in parsed if w < 0.0]
    upper_pts = [(c, w) for c, w in parsed if w > 0.0]
    dominant_lo = max(lower_pts, key=_severity_key) if lower_pts else None
    dominant_hi = max(upper_pts, key=_severity_key) if upper_pts else None
    dominant_all = max(parsed, key=_severity_key)

    evaluated: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, tuple[tuple[float, float], ...]]] = set()
    t_deadline = time.monotonic() + max(1.0, float(deadline_s))

    def _try_add(order: int, topo: str, tzs: list[complex], rationale: str) -> None:
        if evaluated and time.monotonic() > t_deadline:
            return
        key = (order, topo, tuple((round(z.real, 3), round(z.imag, 3)) for z in tzs))
        if key in seen_keys:
            return
        seen_keys.add(key)
        cand = _evaluate_candidate(
            order=order,
            topology=topo,
            tz_list=tzs,
            center_freq_mhz=f0,
            bandwidth_mhz=bw,
            return_loss_db=rl,
            constraints=parsed,
            max_gd_variation_ns=max_gd_variation_ns,
            unloaded_q=unloaded_q,
            rationale=rationale,
        )
        if cand is not None:
            evaluated.append(cand)

    # Search orders 2..max_n systematically (with deadline guard against N=14..16 stalls)
    for n in range(2, max_n + 1):
        if evaluated and time.monotonic() > t_deadline:
            break
        # 1. Pure all-pole Chebyshev inline
        _try_add(n, "inline", [], f"N={n} 全极点切比雪夫直连（无交叉耦合，结构最简、易于装配调谐）")

        if not allow_transmission_zeros:
            continue

        # 2. Single finite attenuation pole (CT triplet) for asymmetric skirt
        if n >= 3:
            w_tz = _place_j_tz(dominant_all[1])
            _try_add(
                n,
                "ct",
                [1j * w_tz],
                f"N={n} 级联三元组 CT（在 Ω={w_tz:+.2f} 处引入单传输零点，陡化近带抑制度）",
            )

        # 3. Dual finite attenuation poles (CQ / folded) for symmetric or dual-sided skirts
        if n >= 4:
            if dominant_lo is not None and dominant_hi is not None:
                w_lo = _place_j_tz(dominant_lo[1])
                w_hi = _place_j_tz(dominant_hi[1])
                if abs(abs(w_lo) - abs(w_hi)) < 0.15:
                    w_sym = round(0.5 * (abs(w_lo) + abs(w_hi)), 3)
                    _try_add(
                        n,
                        "cq",
                        [-1j * w_sym, 1j * w_sym],
                        f"N={n} 级联四元组 CQ（对称零点 ±j{w_sym:.2f}，双边陡降，较纯切比雪夫可省腔体）",
                    )
                else:
                    _try_add(
                        n,
                        "folded",
                        [1j * w_lo, 1j * w_hi],
                        f"N={n} 折叠交叉耦合 Folded（非对称双零点 j{w_lo:+.2f}, j{w_hi:+.2f}）",
                    )
            else:
                w_sym = abs(_place_j_tz(dominant_all[1]))
                _try_add(
                    n,
                    "cq",
                    [-1j * w_sym, 1j * w_sym],
                    f"N={n} 级联四元组 CQ（对称双零点 ±j{w_sym:.2f}，大幅提升带外抑制斜率）",
                )

        # 3b. Quadruple attenuation poles (N >= 6) for wide/steep dual-sided stopband masks
        if n >= 6 and (dominant_lo is not None or dominant_hi is not None):
            w_inner = abs(_place_j_tz(dominant_all[1]))
            w_outer = round(min(4.5, max(w_inner + 0.35, w_inner * 1.42)), 3)
            _try_add(
                n,
                "folded",
                [-1j * w_outer, -1j * w_inner, 1j * w_inner, 1j * w_outer],
                f"N={n} 四零点折叠 Folded（±j{w_inner:.2f}, ±j{w_outer:.2f}，压制宽阻带反弹瓣）",
            )

        # 4. Real-axis group-delay equalization pair ±sigma (true linear-phase sweet spot ~1.0..1.55)
        if max_gd_variation_ns is not None and n >= 4:
            for sigma_gd in (1.05, 1.35, 1.55):
                _try_add(
                    n,
                    "cq",
                    [complex(-sigma_gd, 0.0), complex(sigma_gd, 0.0)],
                    f"N={n} 实轴群时延均衡 CQ（±{sigma_gd:.2f} 实轴零点，平坦化通带内 70% 群时延）",
                )
            if n >= 6:
                w_sym = abs(_place_j_tz(dominant_all[1]))
                for sigma_gd in (1.10, 1.35):
                    _try_add(
                        n,
                        "folded",
                        [complex(-sigma_gd, 0.0), complex(sigma_gd, 0.0), -1j * w_sym, 1j * w_sym],
                        f"N={n} 线性相位+阻带零点 Folded（±{sigma_gd:.2f} 群时延均衡 + ±j{w_sym:.2f} 阻带抑制）",
                    )

    if not evaluated:
        raise ValueError("Unable to synthesize any valid filter candidate for the supplied specification.")

    passing = [c for c in evaluated if c["all_specs_met"]]
    if passing:
        passing.sort(
            key=lambda c: (
                c["order"],
                len(c["transmission_zeros"]),
                c["passband_gd_variation_ns"] if max_gd_variation_ns is not None else 0.0,
                -c["worst_stopband_margin_db"],
            )
        )
        recommended = passing[0]
        candidates: list[dict[str, Any]] = [recommended]
        cheb_pass = [c for c in passing if len(c["transmission_zeros"]) == 0]
        if cheb_pass and cheb_pass[0] is not recommended:
            candidates.append(cheb_pass[0])
        gd_best = min(passing, key=lambda c: (c["passband_gd_variation_ns"], c["order"]))
        if gd_best not in candidates:
            candidates.append(gd_best)
    else:
        # None met every spec within max_order: pick closest (prefer rl_met, then stopband margin, then GD)
        evaluated.sort(
            key=lambda c: (
                not c["rl_met"],
                -c["worst_stopband_margin_db"],
                c["passband_gd_variation_ns"],
                c["order"],
            )
        )
        recommended = evaluated[0]
        candidates = evaluated[:3]

    cavities_saved = max(0, cheb_min_order - int(recommended["order"])) if recommended["all_specs_met"] else 0
    return {
        "center_freq_mhz": f0,
        "bandwidth_mhz": bw,
        "return_loss_db": rl,
        "max_gd_variation_ns": max_gd_variation_ns,
        "chebyshev_baseline_order": cheb_min_order,
        "cavities_saved_vs_chebyshev": cavities_saved,
        "all_specs_met": bool(recommended["all_specs_met"]),
        "recommended": recommended,
        "candidates": candidates,
    }
