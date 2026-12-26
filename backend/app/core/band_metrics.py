"""Unified wideband bandpass frequency mapping, safe auto-sweep planning, and metric evaluation.

Pure, zero-IO RF core module shared by synthesis, response simulation, ASM/External-ASM,
CAT tuning, diplexer evaluation, project revision comparison, and design sign-off reports.

Canonical passband convention:
- For bandpass filters, normalized lowpass frequency ``Omega = (1/FBW) * (f/f0 - f0/f)``
  maps ``Omega = ±1`` to the exact geometric passband edges:
      ``f_low  = 0.5 * (-BW + sqrt(BW^2 + 4 * f0^2))``
      ``f_high = 0.5 * (+BW + sqrt(BW^2 + 4 * f0^2))``
  Notice ``f_high - f_low == BW`` and ``sqrt(f_low * f_high) == f0`` identically for ALL FBW.
- For lowpass filters, ``Omega = f / BW`` maps ``[0, 1]`` to ``[0, BW]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from app.core.response import bandpass_to_lowpass_omega, lowpass_to_bandpass_freq_mhz

FilterType = Literal["bandpass", "lowpass"]
CoverageStatus = Literal["covered", "partial", "uncovered"]
MaskRuleStatus = Literal["pass", "fail", "partial", "uncovered"]


@dataclass(frozen=True)
class PassbandMetrics:
    """Unified passband return-loss, insertion-loss, and coverage metrics."""

    f_low_mhz: float
    f_high_mhz: float
    passband_rl_db: float | None
    max_il_db: float | None
    il_at_f0_db: float | None
    worst_rl_freq_mhz: float | None
    covered_points: int
    coverage_status: CoverageStatus
    pass_target: bool | None


def bandpass_edges_mhz(
    center_freq_mhz: float,
    bandwidth_mhz: float,
    *,
    edge_omega: float = 1.0,
    filter_type: FilterType = "bandpass",
) -> tuple[float, float]:
    """Return canonical ``(f_low_mhz, f_high_mhz)`` for the passband at ``|Omega| <= edge_omega``."""
    bw = float(bandwidth_mhz)
    if not math.isfinite(bw) or bw <= 0.0:
        raise ValueError(f"bandwidth_mhz must be positive and finite, got {bandwidth_mhz}")
    w_edge = float(edge_omega)
    if not math.isfinite(w_edge) or w_edge <= 0.0:
        raise ValueError(f"edge_omega must be positive and finite, got {edge_omega}")

    if filter_type == "lowpass":
        return 0.0, w_edge * bw

    f0 = float(center_freq_mhz)
    if not math.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"center_freq_mhz must be positive and finite, got {center_freq_mhz}")

    edges = lowpass_to_bandpass_freq_mhz(np.array([-w_edge, w_edge], dtype=np.float64), f0, bw)
    return float(edges[0]), float(edges[1])


def plan_auto_sweep_mhz(
    center_freq_mhz: float,
    bandwidth_mhz: float,
    *,
    span_factor: float = 3.0,
    num_points: int = 401,
    filter_type: FilterType = "bandpass",
    min_start_ratio: float = 0.05,
) -> np.ndarray:
    """Build a strictly increasing, uniform, strictly positive wideband-safe auto-sweep grid in MHz.

    Unlike naive ``f0 - span_factor * BW`` (which goes non-positive for ``FBW >= 1/span_factor``),
    this planner maps ``Omega = ±2*span_factor`` via the exact geometric bandpass inverse for
    wideband designs so FBW from 0.1% to 100%+ always yields a valid, uniform-step sweep
    (required by IFFT TDR and Savitzky-Golay smoothing) covering ``[f_low, f_high]``.
    """
    if not isinstance(num_points, int) or num_points < 2:
        raise ValueError(f"num_points must be an integer >= 2, got {num_points}")
    sf = float(span_factor)
    if not math.isfinite(sf) or sf <= 0.0:
        raise ValueError(f"span_factor must be positive and finite, got {span_factor}")
    bw = float(bandwidth_mhz)
    if not math.isfinite(bw) or bw <= 0.0:
        raise ValueError(f"bandwidth_mhz must be positive and finite, got {bandwidth_mhz}")

    if filter_type == "lowpass":
        return np.linspace(0.0, sf * bw, num_points, dtype=np.float64)

    f0 = float(center_freq_mhz)
    if not math.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"center_freq_mhz must be positive and finite, got {center_freq_mhz}")

    f_lo_pb, f_hi_pb = bandpass_edges_mhz(f0, bw, edge_omega=1.0, filter_type="bandpass")
    naive_start = f0 - sf * bw
    naive_stop = f0 + sf * bw

    if naive_start > max(1e-3, f0 * min_start_ratio):
        f_start = naive_start
        f_stop = max(naive_stop, f_hi_pb + 0.25 * bw)
    else:
        # Wideband regime (e.g. FBW >= 31% with span_factor=3.0):
        # use exact geometric mapping at Omega = ±(2 * span_factor) so f_start is always > 0
        # and the passband + stopband skirts stay balanced on both sides.
        geo_edges = lowpass_to_bandpass_freq_mhz(
            np.array([-2.0 * sf, 2.0 * sf], dtype=np.float64),
            f0,
            bw,
        )
        f_start = max(1e-3, min(float(geo_edges[0]), f_lo_pb * 0.85))
        f_stop = max(float(geo_edges[1]), f_hi_pb + 0.5 * bw, naive_stop)

    if f_stop <= f_start:
        f_stop = f_start + max(bw, 1.0)

    return np.linspace(f_start, f_stop, num_points, dtype=np.float64)


def passband_mask(
    freq_mhz: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    *,
    edge_omega: float = 1.0,
    filter_type: FilterType = "bandpass",
    eps_rel: float = 1e-9,
) -> np.ndarray:
    """Boolean mask selecting points inside the canonical passband ``|Omega| <= edge_omega``."""
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    if f_arr.size == 0:
        return np.zeros(0, dtype=bool)
    f_lo, f_hi = bandpass_edges_mhz(
        center_freq_mhz,
        bandwidth_mhz,
        edge_omega=edge_omega,
        filter_type=filter_type,
    )
    tol = max(1e-6, eps_rel * max(abs(f_hi), 1.0))
    return (f_arr >= f_lo - tol) & (f_arr <= f_hi + tol)


def evaluate_passband_metrics(
    freq_mhz: np.ndarray | list[float],
    s11_db: np.ndarray | list[float],
    s21_db: np.ndarray | list[float] | None,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    filter_type: FilterType = "bandpass",
    edge_omega: float = 1.0,
    target_rl_db: float | None = None,
) -> PassbandMetrics:
    """Compute canonical passband RL, max IL, center IL, and explicit coverage status."""
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    s11_arr = np.asarray(s11_db, dtype=np.float64)
    s21_arr = np.asarray(s21_db, dtype=np.float64) if s21_db is not None else None

    f_lo, f_hi = bandpass_edges_mhz(
        center_freq_mhz,
        bandwidth_mhz,
        edge_omega=edge_omega,
        filter_type=filter_type,
    )
    if f_arr.size == 0 or s11_arr.size != f_arr.size:
        return PassbandMetrics(
            f_low_mhz=f_lo,
            f_high_mhz=f_hi,
            passband_rl_db=None,
            max_il_db=None,
            il_at_f0_db=None,
            worst_rl_freq_mhz=None,
            covered_points=0,
            coverage_status="uncovered",
            pass_target=None,
        )

    mask = passband_mask(
        f_arr,
        center_freq_mhz,
        bandwidth_mhz,
        edge_omega=edge_omega,
        filter_type=filter_type,
    )
    valid_pb = mask & np.isfinite(s11_arr)
    covered_n = int(np.sum(valid_pb))
    if covered_n == 0:
        return PassbandMetrics(
            f_low_mhz=f_lo,
            f_high_mhz=f_hi,
            passband_rl_db=None,
            max_il_db=None,
            il_at_f0_db=None,
            worst_rl_freq_mhz=None,
            covered_points=0,
            coverage_status="uncovered",
            pass_target=None,
        )

    f_pb = f_arr[valid_pb]
    s11_pb = s11_arr[valid_pb]
    worst_idx = int(np.argmax(s11_pb))
    worst_s11 = float(s11_pb[worst_idx])
    passband_rl = -worst_s11
    worst_f = float(f_pb[worst_idx])

    # Determine whether the frequency sweep covers both edges of the passband within 1.5 grid steps
    f_min_data = float(np.min(f_arr))
    f_max_data = float(np.max(f_arr))
    step_est = (
        float(np.median(np.diff(np.sort(f_arr))))
        if f_arr.size >= 2
        else max(1e-3, 0.05 * bandwidth_mhz)
    )
    edge_tol = max(1e-3, 1.5 * step_est)
    fully_covered = (f_min_data <= f_lo + edge_tol) and (f_max_data >= f_hi - edge_tol)
    cov_status: CoverageStatus = "covered" if fully_covered else "partial"

    max_il: float | None = None
    il_f0: float | None = None
    if s21_arr is not None and s21_arr.size == f_arr.size:
        valid_s21 = mask & np.isfinite(s21_arr)
        if np.any(valid_s21):
            max_il = max(0.0, float(-np.min(s21_arr[valid_s21])))
        target_f0 = 0.0 if filter_type == "lowpass" else float(center_freq_mhz)
        fin_s21 = np.isfinite(s21_arr)
        if np.any(fin_s21):
            f_fin = f_arr[fin_s21]
            s21_fin = s21_arr[fin_s21]
            idx_c = int(np.argmin(np.abs(f_fin - target_f0)))
            il_f0 = max(0.0, float(-s21_fin[idx_c]))

    pass_target: bool | None = None
    if target_rl_db is not None:
        pass_target = bool(cov_status == "covered" and passband_rl >= float(target_rl_db) - 1e-6)

    return PassbandMetrics(
        f_low_mhz=round(f_lo, 6),
        f_high_mhz=round(f_hi, 6),
        passband_rl_db=round(passband_rl, 4),
        max_il_db=round(max_il, 4) if max_il is not None else None,
        il_at_f0_db=round(il_f0, 4) if il_f0 is not None else None,
        worst_rl_freq_mhz=round(worst_f, 4),
        covered_points=covered_n,
        coverage_status=cov_status,
        pass_target=pass_target,
    )


def evaluate_spec_masks_coverage(
    freq_mhz: np.ndarray | list[float],
    s11_db: np.ndarray | list[float],
    s21_db: np.ndarray | list[float],
    masks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate frequency-domain Spec Masks with explicit ``pass / fail / partial / uncovered`` states."""
    f_arr = np.asarray(freq_mhz, dtype=np.float64)
    s11_arr = np.asarray(s11_db, dtype=np.float64)
    s21_arr = np.asarray(s21_db, dtype=np.float64)
    step_est = float(np.median(np.diff(np.sort(f_arr)))) if f_arr.size >= 2 else 0.0
    edge_tol = max(1e-3, 1.5 * step_est)
    f_min_data = float(np.min(f_arr)) if f_arr.size > 0 else float("inf")
    f_max_data = float(np.max(f_arr)) if f_arr.size > 0 else float("-inf")

    per_mask: list[dict[str, Any]] = []
    pass_count = 0
    fail_count = 0
    partial_count = 0
    uncovered_count = 0
    worst_margin: float | None = None

    for idx, m in enumerate(masks):
        f_start = float(m.get("f_start_mhz", 0.0))
        f_stop = float(m.get("f_stop_mhz", 0.0))
        if f_stop < f_start:
            f_start, f_stop = f_stop, f_start
        param = str(m.get("param", "s11")).lower()
        op = str(m.get("op", "<="))
        limit_db = float(m.get("limit_db", -20.0))
        arr = s11_arr if param == "s11" else s21_arr

        sel = (f_arr >= f_start) & (f_arr <= f_stop) & np.isfinite(arr)
        covered_n = int(np.sum(sel))
        if covered_n == 0:
            uncovered_count += 1
            per_mask.append(
                {
                    "id": str(m.get("id", f"mask_{idx}")),
                    "status": "uncovered",
                    "margin_db": None,
                    "covered_points": 0,
                    "worst_freq_mhz": None,
                }
            )
            continue

        vals = arr[sel]
        fs = f_arr[sel]
        margins = (limit_db - vals) if op == "<=" else (vals - limit_db)
        min_idx = int(np.argmin(margins))
        min_margin = float(margins[min_idx])
        worst_f = float(fs[min_idx])
        fully_covered = (f_min_data <= f_start + edge_tol) and (f_max_data >= f_stop - edge_tol)

        if min_margin < 0.0:
            status: MaskRuleStatus = "fail"
            fail_count += 1
        elif not fully_covered:
            status = "partial"
            partial_count += 1
        else:
            status = "pass"
            pass_count += 1

        if worst_margin is None or min_margin < worst_margin:
            worst_margin = min_margin
        per_mask.append(
            {
                "id": str(m.get("id", f"mask_{idx}")),
                "status": status,
                "margin_db": round(min_margin, 4),
                "covered_points": covered_n,
                "worst_freq_mhz": round(worst_f, 4),
            }
        )

    if fail_count > 0:
        overall = "fail"
    elif uncovered_count > 0:
        overall = "uncovered"
    elif partial_count > 0:
        overall = "partial"
    else:
        overall = "pass"

    return {
        "overall": overall,
        "all_passed": overall == "pass",
        "pass_count": pass_count,
        "fail_count": fail_count,
        "partial_count": partial_count,
        "uncovered_count": uncovered_count,
        "total_count": len(masks),
        "worst_margin_db": round(worst_margin, 4) if worst_margin is not None else None,
        "per_mask": per_mask,
    }


__all__ = [
    "CoverageStatus",
    "FilterType",
    "MaskRuleStatus",
    "PassbandMetrics",
    "bandpass_edges_mhz",
    "bandpass_to_lowpass_omega",
    "evaluate_passband_metrics",
    "evaluate_spec_masks_coverage",
    "passband_mask",
    "plan_auto_sweep_mhz",
]
