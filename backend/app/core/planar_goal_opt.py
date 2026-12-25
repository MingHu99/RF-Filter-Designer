"""Planar Microstrip & SIW Target Suppression / Rejection Goal Optimizer.

Zero-IO pure-math module supporting BOTH:
  1. Lowpass Filters (`microstrip_radial_stub`, `microstrip_spiral_lc` [T-stub], `microstrip_stepped_lpf`):
     Directly optimizes physical dimensions (inductive line lengths, stagger-tuned radial outer radii,
     or T-stub neck & patch lengths) via bounded least-squares on the exact distributed ABCD network
     to steer physical transmission zeros onto user stopband suppression targets.
  2. Bandpass Filters & SIW (`microstrip_hairpin`, `siw_cavity`, `microstrip_coupled_line`,
     `microstrip_interdigital`, `microstrip_stub_lc`):
     Evaluates exact coupled-resonator S21 against user suppression points/bands, places exact
     finite transmission zeros (CQ / CT / Folded) on cross-coupling-capable topologies (`hairpin`,
     `siw_cavity`), and automatically determines minimum required order N when needed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from app.core.matrix import CouplingMatrix
from app.core.planar_synth import PLANAR_LPF_KINDS, synthesize_microstrip_filter
from app.core.response import (
    bandpass_to_lowpass_omega,
    lowpass_to_bandpass_freq_mhz,
    simulate_coupling_matrix,
)
from app.core.synth import synthesize_coupling_matrix

# Only planar topologies whose 3D/2D physical CAD models genuinely synthesize physical cross-coupling
# (SIW cross-coupling slots / open-loop electric-magnetic cross-coupling). Inline microstrip hairpin
# only synthesizes main-chain couplings m[i, i+1], so it uses order elevation unless switched to SIW.
TZ_CAPABLE_PLANAR_KINDS: frozenset[str] = frozenset(
    {
        "siw_cavity",
        "microstrip_open_loop",
    }
)


def _normalize_goals(
    rejection_goals: Sequence[dict[str, Any]],
) -> list[dict[str, float | None]]:
    out: list[dict[str, float | None]] = []
    for idx, item in enumerate(rejection_goals):
        f1 = float(item.get("freq_mhz", 0.0))
        f2_raw = item.get("freq_end_mhz")
        f2 = float(f2_raw) if f2_raw is not None else None
        attn = float(item.get("min_rejection_db", item.get("min_atten_db", 0.0)))
        if not math.isfinite(f1) or f1 <= 0.0:
            raise ValueError(f"rejection_goals[{idx}].freq_mhz must be finite and positive.")
        if not math.isfinite(attn) or not (1.0 <= attn <= 120.0):
            raise ValueError(f"rejection_goals[{idx}].min_rejection_db must be in [1, 120] dB.")
        if f2 is not None:
            if not math.isfinite(f2) or f2 <= f1:
                f2 = None
        out.append({"freq_mhz": f1, "freq_end_mhz": f2, "min_rejection_db": attn})
    if not out:
        raise ValueError("At least one rejection goal is required.")
    return out


def _eval_curve_at_goals(
    freq_mhz: np.ndarray,
    s21_db: np.ndarray,
    goals: Sequence[dict[str, float | None]],
) -> list[float]:
    """Return achieved positive rejection (dB) at each goal (worst-case across band if freq_end_mhz is set)."""
    rejs: list[float] = []
    for g in goals:
        f1 = float(g["freq_mhz"] or 0.0)
        f2 = g["freq_end_mhz"]
        if f2 is not None and f2 > f1:
            pts = np.linspace(f1, float(f2), 21, dtype=np.float64)
            s21_vals = np.interp(pts, freq_mhz, s21_db)
            rejs.append(float(-np.max(s21_vals)))
        else:
            s21_val = float(np.interp(f1, freq_mhz, s21_db))
            rejs.append(float(-s21_val))
    return rejs


def _merge_plot_freqs(base_grid: np.ndarray, exact_freqs: Sequence[float]) -> np.ndarray:
    """Insert exact goal/notch frequencies into plot grid so sharp attenuation poles render cleanly."""
    extra = [float(f) for f in exact_freqs if math.isfinite(f) and float(f) > 0.0]
    if not extra:
        return base_grid
    merged = np.unique(np.concatenate([base_grid, np.asarray(extra, dtype=np.float64)]))
    return merged


def _build_lpf_goal_opt(
    *,
    filter_kind: str,
    order: int,
    cutoff_freq_mhz: float,
    return_loss_db: float,
    goals: list[dict[str, float | None]],
    substrate_preset: str,
    er: float | None,
    tan_d: float | None,
    height_mm: float | None,
    copper_thickness_mm: float | None,
    roughness_rq_um: float | None,
    z0_ohm: float,
    shield_enabled: bool,
    shield_air_height_mm: float | None,
    process_tier: str,
    feed_mode: str,
    min_gap_mm: float | None,
    lpf_z_high_ohm: float,
    lpf_z_low_ohm: float,
    radial_angle_deg: float,
    radial_butterfly: bool,
    spiral_shape: str,
) -> dict[str, Any]:
    f_floor = 1.03 * cutoff_freq_mhz
    for g in goals:
        f_lo = float(g["freq_mhz"] or 0.0)
        if f_lo <= f_floor:
            raise ValueError(
                f"低通阻带抑制目标起点 {f_lo:.1f} MHz 位于截止频率 f_c={cutoff_freq_mhz:.1f} MHz 通带内，请设置大于 {(1.05 * cutoff_freq_mhz):.0f} MHz 的阻带频点。"
            )

    max_goal_f = max(
        float(g["freq_end_mhz"]) if g["freq_end_mhz"] is not None else float(g["freq_mhz"] or 0.0)
        for g in goals
    )
    eff_mult = max(3.2, min(25.0, (1.18 * max_goal_f) / max(cutoff_freq_mhz, 1e-3)))
    cm_dummy = CouplingMatrix.from_array(np.zeros((order + 2, order + 2), dtype=np.float64), "inline")

    common_kw: dict[str, Any] = {
        "filter_kind": filter_kind,
        "center_freq_mhz": cutoff_freq_mhz,
        "bandwidth_mhz": max(1.0, 0.2 * cutoff_freq_mhz),
        "substrate_preset": substrate_preset,
        "er": er,
        "tan_d": tan_d,
        "height_mm": height_mm,
        "copper_thickness_mm": copper_thickness_mm,
        "roughness_rq_um": roughness_rq_um,
        "z0_ohm": z0_ohm,
        "shield_enabled": shield_enabled,
        "shield_air_height_mm": shield_air_height_mm,
        "process_tier": process_tier,
        "feed_mode": feed_mode,
        "min_gap_mm": min_gap_mm,
        "lpf_z_high_ohm": lpf_z_high_ohm,
        "lpf_z_low_ohm": lpf_z_low_ohm,
        "return_loss_db": return_loss_db,
        "radial_angle_deg": radial_angle_deg,
        "radial_butterfly": radial_butterfly,
        "spiral_shape": spiral_shape,
        "lpf_max_freq_mult": eff_mult,
    }

    base_res = synthesize_microstrip_filter(cm_dummy, rejection_goals=None, **common_kw)
    opt_res = synthesize_microstrip_filter(cm_dummy, rejection_goals=goals, **common_kw)

    base_lr = base_res.lpf_response or {}
    opt_lr = opt_res.lpf_response or {}
    f_before = np.asarray(base_lr.get("freq_mhz", []), dtype=np.float64)
    s11_before = np.asarray(base_lr.get("s11_db", []), dtype=np.float64)
    s21_before = np.asarray(base_lr.get("s21_db", []), dtype=np.float64)
    f_after = np.asarray(opt_lr.get("freq_mhz", []), dtype=np.float64)
    s11_after = np.asarray(opt_lr.get("s11_db", []), dtype=np.float64)
    s21_after = np.asarray(opt_lr.get("s21_db", []), dtype=np.float64)

    before_rejs = _eval_curve_at_goals(f_before, s21_before, goals)
    after_rejs = _eval_curve_at_goals(f_after, s21_after, goals)

    pb_mask_b = (f_before >= 0.05 * cutoff_freq_mhz) & (f_before <= 0.98 * cutoff_freq_mhz)
    pb_mask_a = (f_after >= 0.05 * cutoff_freq_mhz) & (f_after <= 0.98 * cutoff_freq_mhz)
    before_rl = float(-np.max(s11_before[pb_mask_b])) if np.any(pb_mask_b) else float(return_loss_db)
    after_rl = float(-np.max(s11_after[pb_mask_a])) if np.any(pb_mask_a) else float(return_loss_db)
    after_pb_il = float(-np.min(s21_after[pb_mask_a])) if np.any(pb_mask_a) else 0.0
    rl_floor_db = max(10.0, float(return_loss_db) - 2.5)
    rl_ok = (after_rl >= rl_floor_db) and (after_pb_il <= 1.5)

    goal_evals: list[dict[str, Any]] = []
    stopband_met = True
    for g, b_db, a_db in zip(goals, before_rejs, after_rejs):
        target_db = float(g["min_rejection_db"] or 0.0)
        b_c = min(125.0, max(0.0, b_db))
        a_c = min(125.0, max(0.0, a_db))
        margin = a_db - target_db
        passed = margin >= -0.1
        if not passed:
            stopband_met = False
        goal_evals.append(
            {
                "freq_mhz": round(float(g["freq_mhz"] or 0.0), 2),
                "freq_end_mhz": round(float(g["freq_end_mhz"]), 2) if g["freq_end_mhz"] is not None else None,
                "target_rejection_db": round(target_db, 2),
                "before_rejection_db": round(b_c, 2),
                "after_rejection_db": round(a_c, 2),
                "margin_db": round(a_c - target_db, 2),
                "passed": passed,
            }
        )
    all_met = stopband_met and rl_ok

    opt_tzs = sorted(
        round(float(st["f_tz_mhz"]), 1)
        for st in (opt_res.stages or ())
        if isinstance(st, dict) and st.get("f_tz_mhz") is not None
    )

    suggested_order: int | None = None
    if not all_met and order < 11:
        for cand_n in (order + 1, order + 2, order + 3):
            if cand_n > 12:
                break
            try:
                cm_c = CouplingMatrix.from_array(np.zeros((cand_n + 2, cand_n + 2), dtype=np.float64), "inline")
                c_res = synthesize_microstrip_filter(cm_c, rejection_goals=goals, **common_kw)
                c_lr = c_res.lpf_response or {}
                c_f = np.asarray(c_lr.get("freq_mhz", []), dtype=np.float64)
                c_s11 = np.asarray(c_lr.get("s11_db", []), dtype=np.float64)
                c_s21 = np.asarray(c_lr.get("s21_db", []), dtype=np.float64)
                c_rejs = _eval_curve_at_goals(c_f, c_s21, goals)
                c_pb = (c_f >= 0.05 * cutoff_freq_mhz) & (c_f <= 0.98 * cutoff_freq_mhz)
                c_rl = float(-np.max(c_s11[c_pb])) if np.any(c_pb) else float(return_loss_db)
                c_il = float(-np.min(c_s21[c_pb])) if np.any(c_pb) else 0.0
                if (
                    c_rl >= rl_floor_db
                    and c_il <= 1.5
                    and all(r >= float(g["min_rejection_db"] or 0.0) - 0.1 for r, g in zip(c_rejs, goals))
                ):
                    suggested_order = cand_n
                    break
            except Exception:
                continue

    if all_met:
        tz_txt = f"（支节零点调谐至 {', '.join(f'{z:.0f}' for z in opt_tzs)} MHz）" if opt_tzs else ""
        summary = (
            f"低通物理 ABCD 优化已全部达标{tz_txt}：通带回波 RL={after_rl:.1f} dB，"
            f"3D 模型、2D 蓝图与 Gerber 已同步更新。"
        )
    elif stopband_met and not rl_ok:
        ord_hint = (
            f"建议升至 N={suggested_order} 阶以同时保住通带 RL 与阻带抑制。"
            if suggested_order is not None
            else "当前阻带过渡带过陡，建议增加阶数 N 或适当放宽阻带目标。"
        )
        summary = (
            f"⚠ 阻带抑制已达标，但通带回波损耗退化至 RL={after_rl:.1f} dB"
            f"（低于下限 {rl_floor_db:.1f} dB，通带失配不可用）。{ord_hint}"
        )
    else:
        worst = min(goal_evals, key=lambda x: x["margin_db"])
        rl_note = f"（通带 RL={after_rl:.1f} dB 亦已退化）" if not rl_ok else ""
        ord_hint = (
            f"建议升至 N={suggested_order} 阶即可全部达标。"
            if suggested_order is not None
            else (
                "阶跃阻抗低通无有限传输零点，建议切换为「扇形支节」或「T形支节」低通，或增加阶数 N。"
                if filter_kind == "microstrip_stepped_lpf"
                else "当前阶数已收敛至物理极限，建议适当增加阶数 N 或放宽过渡带指标。"
            )
        )
        summary = (
            f"已完成物理尺寸优化{rl_note}（最薄弱点 {worst['freq_mhz']:.0f} MHz: "
            f"{worst['before_rejection_db']:.1f} → {worst['after_rejection_db']:.1f} dB / 目标 {worst['target_rejection_db']:.0f} dB）。"
            f"{ord_hint}"
        )

    return {
        "mode": "lpf",
        "filter_kind": filter_kind,
        "all_goals_met": all_met,
        "passband_rl_met": rl_ok,
        "supports_tz": (filter_kind == "microstrip_radial_stub")
        or (filter_kind == "microstrip_spiral_lc" and spiral_shape == "t_stub"),
        "before_inband_rl_db": round(before_rl, 2),
        "after_inband_rl_db": round(after_rl, 2),
        "recommended_order": order,
        "suggested_order": suggested_order,
        "optimized_tz_mhz": opt_tzs,
        "goal_evals": goal_evals,
        "before_response": {
            "freq_mhz": [round(float(x), 2) for x in f_before],
            "s11_db": [round(float(max(-80.0, x)), 2) for x in s11_before],
            "s21_db": [round(float(max(-90.0, x)), 2) for x in s21_before],
        },
        "after_response": {
            "freq_mhz": [round(float(x), 2) for x in f_after],
            "s11_db": [round(float(max(-80.0, x)), 2) for x in s11_after],
            "s21_db": [round(float(max(-90.0, x)), 2) for x in s21_after],
        },
        "summary": summary,
    }


def _evaluate_bpf_candidate(
    *,
    order: int,
    topology: str,
    tz_list: list[complex],
    center_freq_mhz: float,
    bandwidth_mhz: float,
    return_loss_db: float,
    goals: list[dict[str, float | None]],
    unloaded_q: float | None,
) -> dict[str, Any] | None:
    try:
        synth = synthesize_coupling_matrix(
            order=order,
            return_loss_db=return_loss_db,
            transmission_zeros=tz_list,
            topology=topology,
            prototype="generalized_chebyshev",
        )
    except Exception:
        return None

    sample_freqs: list[float] = []
    goal_slices: list[tuple[int, int]] = []
    for g in goals:
        f1 = float(g["freq_mhz"] or 0.0)
        f2 = g["freq_end_mhz"]
        start = len(sample_freqs)
        if f2 is not None and f2 > f1:
            pts = np.linspace(f1, float(f2), 15, dtype=np.float64).tolist()
            sample_freqs.extend(pts)
        else:
            sample_freqs.append(f1)
        goal_slices.append((start, len(sample_freqs)))

    uniq_f, inv = np.unique(np.asarray(sample_freqs, dtype=np.float64), return_inverse=True)
    sim_g = simulate_coupling_matrix(
        synth.matrix,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=uniq_f,
        unloaded_q=unloaded_q,
    )
    rejs: list[float] = []
    worst_margin = float("inf")
    all_met = True
    for g, (s_i, e_i) in zip(goals, goal_slices):
        seg_s21 = sim_g.s21_db[inv[s_i:e_i]]
        rej_db = float(-np.max(seg_s21))
        margin = rej_db - float(g["min_rejection_db"] or 0.0)
        if margin < -0.05:
            all_met = False
        if margin < worst_margin:
            worst_margin = margin
        rejs.append(rej_db)

    pb_omega = np.linspace(-1.0, 1.0, 61)
    pb_freqs = lowpass_to_bandpass_freq_mhz(pb_omega, center_freq_mhz, bandwidth_mhz)
    sim_pb = simulate_coupling_matrix(
        synth.matrix,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=pb_freqs,
        unloaded_q=unloaded_q,
    )
    inband_rl = float(-np.max(sim_pb.s11_db))
    if unloaded_q is not None:
        sim_pb_lossless = simulate_coupling_matrix(
            synth.matrix,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            freq_mhz=pb_freqs,
            unloaded_q=None,
        )
        rl_gate_db = float(-np.max(sim_pb_lossless.s11_db))
    else:
        rl_gate_db = inband_rl
    rl_ok = rl_gate_db >= return_loss_db - 0.5

    return {
        "order": order,
        "topology": synth.matrix.topology,
        "tz_list": tz_list,
        "matrix": synth.matrix,
        "rejs": rejs,
        "worst_margin": worst_margin,
        "all_met": all_met and rl_ok,
        "inband_rl_db": inband_rl,
    }


def _build_bpf_goal_opt(
    *,
    filter_kind: str,
    order: int,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    return_loss_db: float,
    goals: list[dict[str, float | None]],
    matrix: list[list[float]] | None,
    unloaded_q: float | None,
) -> dict[str, Any]:
    # Verify every goal lies outside the passband (|Omega| > 1.02)
    goal_omegas: list[tuple[float, dict[str, float | None]]] = []
    all_goal_freqs: list[float] = []
    for g in goals:
        f1 = float(g["freq_mhz"] or 0.0)
        f2 = g["freq_end_mhz"]
        f_mid = 0.5 * (f1 + float(f2)) if (f2 is not None and f2 > f1) else f1
        check_fs = [f1, float(f2)] if (f2 is not None and f2 > f1) else [f1]
        check_oms: list[float] = []
        for cf in check_fs:
            om_c = float(bandpass_to_lowpass_omega(np.array([cf], dtype=np.float64), center_freq_mhz, bandwidth_mhz)[0])
            if abs(om_c) <= 1.02:
                raise ValueError(
                    f"带通阻带抑制目标 {cf:.1f} MHz 落入通带 {center_freq_mhz - 0.5 * bandwidth_mhz:.1f}–"
                    f"{center_freq_mhz + 0.5 * bandwidth_mhz:.1f} MHz 内，请设置在通带外侧。"
                )
            check_oms.append(om_c)
        if len(check_oms) == 2 and (check_oms[0] * check_oms[1] <= 0.0):
            raise ValueError(
                f"带通阻带抑制区间 [{f1:.1f}, {float(f2):.1f}] MHz 横跨通带中心 {center_freq_mhz:.1f} MHz，"
                "请拆分为下阻带与上阻带两条独立目标。"
            )
        om_mid = float(bandpass_to_lowpass_omega(np.array([f_mid], dtype=np.float64), center_freq_mhz, bandwidth_mhz)[0])
        goal_omegas.append((om_mid, g))
        all_goal_freqs.extend(check_fs)

    min_gf = min(all_goal_freqs)
    max_gf = max(all_goal_freqs)
    f_lo_floor = min(max(1e-3, 0.1 * center_freq_mhz), 0.5 * center_freq_mhz)
    f_lo_plot = max(f_lo_floor, min(center_freq_mhz - 1.8 * bandwidth_mhz, min_gf - 0.6 * bandwidth_mhz))
    f_hi_plot = max(center_freq_mhz + 1.8 * bandwidth_mhz, max_gf + 0.6 * bandwidth_mhz)
    base_grid = np.linspace(f_lo_plot, f_hi_plot, 241, dtype=np.float64)

    # Baseline matrix & response
    if matrix is not None and len(matrix) == order + 2:
        cm_before = CouplingMatrix.from_array(np.asarray(matrix, dtype=np.float64), "custom")
    else:
        cm_before = synthesize_coupling_matrix(
            order=order,
            return_loss_db=return_loss_db,
            transmission_zeros=[],
            topology="inline",
            prototype="generalized_chebyshev",
        ).matrix

    plot_freqs_b = _merge_plot_freqs(base_grid, all_goal_freqs)
    sim_before = simulate_coupling_matrix(
        cm_before,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=plot_freqs_b,
        unloaded_q=unloaded_q,
    )
    before_rejs = _eval_curve_at_goals(plot_freqs_b, sim_before.s21_db, goals)
    pb_omega = np.linspace(-1.0, 1.0, 61)
    pb_freqs = lowpass_to_bandpass_freq_mhz(pb_omega, center_freq_mhz, bandwidth_mhz)
    sim_pb_b = simulate_coupling_matrix(
        cm_before,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=pb_freqs,
        unloaded_q=unloaded_q,
    )
    before_rl = float(-np.max(sim_pb_b.s11_db))

    supports_tz = filter_kind in TZ_CAPABLE_PLANAR_KINDS
    max_order_search = min(16, max(order, min(12, max(order + 4, 10))))

    # Build ordered list of failing / critical goal normalized frequencies (closest to passband edge first)
    sorted_oms = sorted(
        [(om, g, b_r) for (om, g), b_r in zip(goal_omegas, before_rejs)],
        key=lambda t: (t[2] - float(t[1]["min_rejection_db"] or 0.0), abs(t[0])),
    )

    best_met: dict[str, Any] | None = None
    best_any: dict[str, Any] | None = None

    def _consider(cand: dict[str, Any] | None) -> None:
        nonlocal best_met, best_any
        if cand is None:
            return
        if best_any is None or cand["worst_margin"] > best_any["worst_margin"]:
            best_any = cand
        if cand["all_met"]:
            if best_met is None or cand["order"] < best_met["order"]:
                best_met = cand
            elif cand["order"] == best_met["order"]:
                if len(cand["tz_list"]) < len(best_met["tz_list"]) or (
                    len(cand["tz_list"]) == len(best_met["tz_list"])
                    and cand["worst_margin"] > best_met["worst_margin"]
                ):
                    best_met = cand

    for cand_n in range(order, max_order_search + 1):
        # 1. All-pole inline check at cand_n
        _consider(
            _evaluate_bpf_candidate(
                order=cand_n,
                topology="inline",
                tz_list=[],
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                return_loss_db=return_loss_db,
                goals=goals,
                unloaded_q=unloaded_q,
            )
        )

        # 2. Finite transmission zero placement on cross-coupling-capable topologies
        if supports_tz and cand_n >= 3:
            max_tz = max(1, cand_n - 2)
            # Deduplicate target omegas (within 0.05) so we never request coincident TZs
            uniq_oms: list[float] = []
            for om, _, _ in sorted_oms:
                if all(abs(om - prev) > 0.05 for prev in uniq_oms):
                    uniq_oms.append(round(om, 4))

            # Single-TZ CT & Folded
            if uniq_oms:
                tz1 = [complex(0.0, uniq_oms[0])]
                for topo in ("ct", "folded"):
                    _consider(
                        _evaluate_bpf_candidate(
                            order=cand_n,
                            topology=topo,
                            tz_list=tz1,
                            center_freq_mhz=center_freq_mhz,
                            bandwidth_mhz=bandwidth_mhz,
                            return_loss_db=return_loss_db,
                            goals=goals,
                            unloaded_q=unloaded_q,
                        )
                    )

            # Symmetric CQ pair (N >= 4) using closest goal omega
            if cand_n >= 4 and uniq_oms:
                om_mag = round(abs(uniq_oms[0]), 4)
                tz_sym = [complex(0.0, -om_mag), complex(0.0, om_mag)]
                _consider(
                    _evaluate_bpf_candidate(
                        order=cand_n,
                        topology="cq",
                        tz_list=tz_sym,
                        center_freq_mhz=center_freq_mhz,
                        bandwidth_mhz=bandwidth_mhz,
                        return_loss_db=return_loss_db,
                        goals=goals,
                        unloaded_q=unloaded_q,
                    )
                )

            # Multi-TZ exact placement on Folded / CQ for 2..min(max_tz, len(uniq_oms)) distinct goals
            if cand_n >= 4 and len(uniq_oms) >= 2:
                for k_tz in range(2, min(max_tz, len(uniq_oms), 4) + 1):
                    tz_k = [complex(0.0, om) for om in uniq_oms[:k_tz]]
                    topo_list = ("cq", "folded") if (k_tz == 2 and abs(uniq_oms[0] + uniq_oms[1]) < 0.06) else ("folded",)
                    for topo in topo_list:
                        _consider(
                            _evaluate_bpf_candidate(
                                order=cand_n,
                                topology=topo,
                                tz_list=tz_k,
                                center_freq_mhz=center_freq_mhz,
                                bandwidth_mhz=bandwidth_mhz,
                                return_loss_db=return_loss_db,
                                goals=goals,
                                unloaded_q=unloaded_q,
                            )
                        )

        if best_met is not None and best_met["order"] == cand_n:
            break

    winner = best_met or best_any
    if winner is None:
        raise ValueError(
            f"未能找到可行的平面带通候选方案 (filter_kind={filter_kind}, order={order})。"
        )

    tz_mhz_list = (
        [
            round(float(f), 2)
            for f in lowpass_to_bandpass_freq_mhz(
                np.asarray([z.imag for z in winner["tz_list"]], dtype=np.float64),
                center_freq_mhz,
                bandwidth_mhz,
            )
        ]
        if winner["tz_list"]
        else []
    )

    plot_freqs_a = _merge_plot_freqs(plot_freqs_b, tz_mhz_list)
    sim_after = simulate_coupling_matrix(
        winner["matrix"],
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=plot_freqs_a,
        unloaded_q=unloaded_q,
    )
    # Re-evaluate baseline on exact same plot_freqs_a so overlays share identical axis detail
    sim_before_aligned = simulate_coupling_matrix(
        cm_before,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=plot_freqs_a,
        unloaded_q=unloaded_q,
    )

    goal_evals = []
    for g, b_db, a_db in zip(goals, before_rejs, winner["rejs"]):
        target_db = float(g["min_rejection_db"] or 0.0)
        b_c = min(125.0, max(0.0, b_db))
        a_c = min(125.0, max(0.0, a_db))
        margin = a_db - target_db
        goal_evals.append(
            {
                "freq_mhz": round(float(g["freq_mhz"] or 0.0), 2),
                "freq_end_mhz": round(float(g["freq_end_mhz"]), 2) if g["freq_end_mhz"] is not None else None,
                "target_rejection_db": round(target_db, 2),
                "before_rejection_db": round(b_c, 2),
                "after_rejection_db": round(a_c, 2),
                "margin_db": round(a_c - target_db, 2),
                "passed": margin >= -0.05,
            }
        )

    tz_norm_ser = [{"real": round(float(z.real), 4), "imag": round(float(z.imag), 4)} for z in winner["tz_list"]]
    if winner["all_met"]:
        if tz_mhz_list:
            ord_note = f"保持 N={winner['order']} 阶" if winner["order"] == order else f"阶数调整为 N={winner['order']}"
            summary = (
                f"已全部达标：{ord_note}，并在 {', '.join(f'{f:.0f}' for f in tz_mhz_list)} MHz "
                f"精准配置 {len(tz_mhz_list)} 个有限传输零点 ({winner['topology'].upper()})，可直接一键应用同步 3D/2D 结构。"
            )
        elif winner["order"] == order:
            summary = f"当前 N={order} 阶响应已满足全部阻带抑制目标（通带 RL={winner['inband_rl_db']:.1f} dB）。"
        else:
            extra_tip = (
                ""
                if supports_tz
                else "（当前直排微带拓扑无物理交叉耦合；如需低阶精准陷波零点可切换为「SIW 基片集成波导」）"
            )
            summary = f"已全部达标：建议将阶数由 N={order} 升至 N={winner['order']} 阶{extra_tip}。"
    else:
        summary = (
            f"在 N≤{max_order_search} 范围内已求得最佳解（N={winner['order']}，拓扑 {winner['topology'].upper()}），"
            f"请检查是否需要放宽抑制指标或带宽。"
        )

    return {
        "mode": "bpf",
        "filter_kind": filter_kind,
        "all_goals_met": bool(winner["all_met"]),
        "passband_rl_met": bool(float(winner["inband_rl_db"]) >= return_loss_db - 0.5),
        "supports_tz": supports_tz,
        "before_inband_rl_db": round(before_rl, 2),
        "after_inband_rl_db": round(float(winner["inband_rl_db"]), 2),
        "recommended_order": int(winner["order"]),
        "recommended_topology": str(winner["topology"]),
        "recommended_tz_norm": tz_norm_ser,
        "optimized_tz_mhz": tz_mhz_list,
        "recommended_matrix": winner["matrix"].matrix.tolist(),
        "goal_evals": goal_evals,
        "before_response": {
            "freq_mhz": [round(float(x), 2) for x in plot_freqs_a],
            "s11_db": [round(float(max(-80.0, x)), 2) for x in sim_before_aligned.s11_db],
            "s21_db": [round(float(max(-90.0, x)), 2) for x in sim_before_aligned.s21_db],
        },
        "after_response": {
            "freq_mhz": [round(float(x), 2) for x in plot_freqs_a],
            "s11_db": [round(float(max(-80.0, x)), 2) for x in sim_after.s11_db],
            "s21_db": [round(float(max(-90.0, x)), 2) for x in sim_after.s21_db],
        },
        "summary": summary,
    }


def optimize_planar_rejection_goals(
    *,
    filter_kind: str,
    order: int,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    return_loss_db: float,
    rejection_goals: Sequence[dict[str, Any]],
    matrix: list[list[float]] | None = None,
    substrate_preset: str = "rogers_4350b",
    er: float | None = None,
    tan_d: float | None = None,
    height_mm: float | None = None,
    copper_thickness_mm: float | None = None,
    roughness_rq_um: float | None = None,
    z0_ohm: float = 50.0,
    shield_enabled: bool = False,
    shield_air_height_mm: float | None = None,
    process_tier: str = "rf_precision_pcb",
    feed_mode: str = "auto",
    min_gap_mm: float | None = None,
    lpf_z_high_ohm: float = 110.0,
    lpf_z_low_ohm: float = 20.0,
    radial_angle_deg: float = 60.0,
    radial_butterfly: bool = True,
    spiral_shape: str = "t_stub",
    unloaded_q: float | None = None,
) -> dict[str, Any]:
    """Optimize a planar LPF or BPF/SIW filter to meet user-defined stopband suppression targets."""
    goals = _normalize_goals(rejection_goals)
    if filter_kind in PLANAR_LPF_KINDS:
        return _build_lpf_goal_opt(
            filter_kind=filter_kind,
            order=order,
            cutoff_freq_mhz=center_freq_mhz,
            return_loss_db=return_loss_db,
            goals=goals,
            substrate_preset=substrate_preset,
            er=er,
            tan_d=tan_d,
            height_mm=height_mm,
            copper_thickness_mm=copper_thickness_mm,
            roughness_rq_um=roughness_rq_um,
            z0_ohm=z0_ohm,
            shield_enabled=shield_enabled,
            shield_air_height_mm=shield_air_height_mm,
            process_tier=process_tier,
            feed_mode=feed_mode,
            min_gap_mm=min_gap_mm,
            lpf_z_high_ohm=lpf_z_high_ohm,
            lpf_z_low_ohm=lpf_z_low_ohm,
            radial_angle_deg=radial_angle_deg,
            radial_butterfly=radial_butterfly,
            spiral_shape=spiral_shape,
        )
    return _build_bpf_goal_opt(
        filter_kind=filter_kind,
        order=order,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        return_loss_db=return_loss_db,
        goals=goals,
        matrix=matrix,
        unloaded_q=unloaded_q,
    )
