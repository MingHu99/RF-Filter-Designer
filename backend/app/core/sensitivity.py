"""Tolerance Sensitivity Tornado & Parametric Sweep Engine (Pure Math, Zero IO).

Provides two core engineering analyses standard in commercial RF filter CAD tools:
  1. ``compute_sensitivity_tornado``: Perturbs every active resonator self-coupling M[i,i]
     (by +/- freq_tol_mhz) and active inter-resonator / I/O coupling M[i,j] (by +/- coupling_tol_pct%),
     ranks all parameters by worst-case passband Return Loss degradation (dB), and outputs
     actionable CNC / PCB tolerance allocation tiers.
  2. ``compute_parametric_sweep``: Sweeps any single coupling-matrix element M[i,j] or
     unloaded Q_u across 3..9 steps and returns overlaid S11/S21 traces + passband KPIs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.core.matrix import CouplingMatrix
from app.core.response import lowpass_to_bandpass_freq_mhz, simulate_coupling_matrix


@dataclass(frozen=True)
class SensitivityItem:
    """Impact metrics for one active filter parameter under +/- tolerance perturbation."""

    param_key: str
    label: str
    kind: Literal["resonator", "io_coupling", "main_coupling", "cross_coupling"]
    row: int
    col: int
    nominal_value: float
    perturbation_desc: str
    rl_plus_db: float
    rl_minus_db: float
    rl_delta_plus_db: float
    rl_delta_minus_db: float
    worst_rl_drop_db: float
    il_delta_max_db: float
    tier: Literal["high", "medium", "low"]
    tolerance_advice: str


@dataclass(frozen=True)
class SensitivityTornadoResult:
    """Sorted tolerance sensitivity ranking for Tornado chart & CNC cost optimization."""

    nominal_rl_db: float
    nominal_il_db: float
    freq_tol_mhz: float
    coupling_tol_pct: float
    items: list[SensitivityItem]
    most_sensitive_label: str
    summary: str


@dataclass(frozen=True)
class SweepTraceItem:
    """Single step trace within a parametric sweep family."""

    step_index: int
    label: str
    param_value: float
    is_nominal: bool
    s11_db: np.ndarray
    s21_db: np.ndarray
    passband_rl_db: float
    il_at_f0_db: float


@dataclass(frozen=True)
class ParametricSweepResult:
    """Overlaid curve family from sweeping one coupling entry or unloaded Q."""

    sweep_target: str
    param_label: str
    unit: str
    freq_mhz: np.ndarray
    traces: list[SweepTraceItem]


def _passband_metrics(
    cm: CouplingMatrix,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    unloaded_q: float | list[float] | None,
    filter_type: str,
    pb_freqs: np.ndarray,
) -> tuple[float, float]:
    """Compute (min passband RL in dB, center/DC IL in dB) on precomputed passband grid."""
    sim = simulate_coupling_matrix(
        cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bandwidth_mhz,
        freq_mhz=pb_freqs,
        unloaded_q=unloaded_q,
        filter_type=filter_type,
    )
    # Use inner 94% passband for robust RL metric matching rfMetrics.ts
    k0 = max(1, int(0.03 * len(pb_freqs)))
    k1 = max(k0 + 1, len(pb_freqs) - k0)
    min_rl = float(-np.max(sim.s11_db[k0:k1]))
    mid_idx = 0 if filter_type == "lowpass" else len(pb_freqs) // 2
    il_center = float(max(0.0, -sim.s21_db[mid_idx]))
    return min_rl, il_center


def _node_name(idx: int, order: int) -> str:
    if idx == 0:
        return "S"
    if idx == order + 1:
        return "L"
    return f"R{idx}"


def compute_sensitivity_tornado(
    cm: CouplingMatrix,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    freq_tol_mhz: float = 0.5,
    coupling_tol_pct: float = 1.5,
    unloaded_q: float | list[float] | None = None,
    filter_type: str = "bandpass",
) -> SensitivityTornadoResult:
    """Rank every active coupling-matrix entry by worst-case passband RL drop under +/- tolerance."""
    n = cm.order
    base = np.asarray(cm.matrix, dtype=np.float64)
    bw = max(1e-3, float(bandwidth_mhz))
    df_tol = max(1e-4, float(freq_tol_mhz))
    dk_pct = max(0.05, float(coupling_tol_pct))

    if filter_type == "lowpass":
        pb_freqs = np.linspace(0.0, bw * 0.96, 81)
    else:
        pb_omega = np.linspace(-0.96, 0.96, 81)
        pb_freqs = lowpass_to_bandpass_freq_mhz(pb_omega, center_freq_mhz, bw)

    nom_rl, nom_il = _passband_metrics(
        cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bw,
        unloaded_q=unloaded_q,
        filter_type=filter_type,
        pb_freqs=pb_freqs,
    )

    items: list[SensitivityItem] = []

    # 1. Resonator self-couplings M[i, i] (i = 1..N) for bandpass; reactive scaling for lowpass
    is_lpf = str(filter_type or "").lower() == "lowpass"
    delta_mii = (2.0 * df_tol) / bw
    rel_lpf = df_tol / bw
    for i in range(1, n + 1):
        m_plus = base.copy()
        m_minus = base.copy()
        if is_lpf:
            # In a lowpass prototype, resonator capacitance/inductance tolerance scales adjacent couplings
            # by 1/sqrt(1 ± df/fc) rather than injecting non-physical DC reactance at f=0.
            s_plus = 1.0 / math.sqrt(max(0.1, 1.0 - rel_lpf))
            s_minus = 1.0 / math.sqrt(max(0.1, 1.0 + rel_lpf))
            m_plus[i, :] *= s_plus
            m_plus[:, i] *= s_plus
            m_minus[i, :] *= s_minus
            m_minus[:, i] *= s_minus
        else:
            m_plus[i, i] -= delta_mii  # +df corresponds to -delta_mii
            m_minus[i, i] += delta_mii
        rl_p, il_p = _passband_metrics(
            CouplingMatrix.from_array(m_plus, cm.topology),
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bw,
            unloaded_q=unloaded_q,
            filter_type=filter_type,
            pb_freqs=pb_freqs,
        )
        rl_m, il_m = _passband_metrics(
            CouplingMatrix.from_array(m_minus, cm.topology),
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bw,
            unloaded_q=unloaded_q,
            filter_type=filter_type,
            pb_freqs=pb_freqs,
        )
        d_plus = rl_p - nom_rl
        d_minus = rl_m - nom_rl
        worst_drop = max(0.0, nom_rl - min(rl_p, rl_m))
        il_delta = max(0.0, max(il_p, il_m) - nom_il)
        tier: Literal["high", "medium", "low"] = (
            "high" if worst_drop >= 2.0 else "medium" if worst_drop >= 0.7 else "low"
        )
        advice = (
            "高敏感谐振腔：建议杆长/线长精控 ±0.01mm，或保证调谐螺钉覆盖裕量"
            if tier == "high"
            else "中敏感谐振腔：常规 CNC ±0.02mm 配合螺钉微调即可收敛"
            if tier == "medium"
            else "低敏感谐振腔：公差裕量充足，可维持标准 ±0.03~0.05mm"
        )
        items.append(
            SensitivityItem(
                param_key=f"M_{i}_{i}",
                label=f"R{i} 谐振频偏 (M{i},{i})",
                kind="resonator",
                row=i,
                col=i,
                nominal_value=round(float(base[i, i]), 5),
                perturbation_desc=f"±{df_tol:.2f} MHz",
                rl_plus_db=round(rl_p, 2),
                rl_minus_db=round(rl_m, 2),
                rl_delta_plus_db=round(d_plus, 2),
                rl_delta_minus_db=round(d_minus, 2),
                worst_rl_drop_db=round(worst_drop, 2),
                il_delta_max_db=round(il_delta, 3),
                tier=tier,
                tolerance_advice=advice,
            )
        )

    # 2. Active symmetric couplings M[i, j] (i < j)
    size = n + 2
    for i in range(size):
        for j in range(i + 1, size):
            val = float(base[i, j])
            if abs(val) < 1e-6:
                continue
            delta = val * (dk_pct / 100.0)
            m_plus = base.copy()
            m_plus[i, j] = m_plus[j, i] = val + delta
            rl_p, il_p = _passband_metrics(
                CouplingMatrix.from_array(m_plus, cm.topology),
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bw,
                unloaded_q=unloaded_q,
                filter_type=filter_type,
                pb_freqs=pb_freqs,
            )
            m_minus = base.copy()
            m_minus[i, j] = m_minus[j, i] = val - delta
            rl_m, il_m = _passband_metrics(
                CouplingMatrix.from_array(m_minus, cm.topology),
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bw,
                unloaded_q=unloaded_q,
                filter_type=filter_type,
                pb_freqs=pb_freqs,
            )
            d_plus = rl_p - nom_rl
            d_minus = rl_m - nom_rl
            worst_drop = max(0.0, nom_rl - min(rl_p, rl_m))
            il_delta = max(0.0, max(il_p, il_m) - nom_il)
            tier = "high" if worst_drop >= 2.0 else "medium" if worst_drop >= 0.7 else "low"

            is_io = i == 0 or j == n + 1
            is_main = (not is_io) and (j == i + 1)
            kind: Literal["io_coupling", "main_coupling", "cross_coupling"] = (
                "io_coupling" if is_io else "main_coupling" if is_main else "cross_coupling"
            )
            kind_cn = "端口抽头" if is_io else "主耦合窗" if is_main else "交叉耦合"
            n_i = _node_name(i, n)
            n_j = _node_name(j, n)
            advice = (
                f"高敏感{kind_cn}：建议重点管控加工/装配公差（±0.01~0.015mm）"
                if tier == "high"
                else f"中敏感{kind_cn}：标准 ±0.02mm 公差即可满足"
                if tier == "medium"
                else f"低敏感{kind_cn}：可适当放宽公差至 ±0.05mm 以降低加工成本"
            )
            items.append(
                SensitivityItem(
                    param_key=f"M_{i}_{j}",
                    label=f"{n_i}–{n_j} {kind_cn}",
                    kind=kind,
                    row=i,
                    col=j,
                    nominal_value=round(val, 5),
                    perturbation_desc=f"±{dk_pct:.1f}%",
                    rl_plus_db=round(rl_p, 2),
                    rl_minus_db=round(rl_m, 2),
                    rl_delta_plus_db=round(d_plus, 2),
                    rl_delta_minus_db=round(d_minus, 2),
                    worst_rl_drop_db=round(worst_drop, 2),
                    il_delta_max_db=round(il_delta, 3),
                    tier=tier,
                    tolerance_advice=advice,
                )
            )

    items.sort(key=lambda it: (-it.worst_rl_drop_db, -it.il_delta_max_db, it.param_key))
    top_label = items[0].label if items else "—"
    high_cnt = sum(1 for it in items if it.tier == "high")
    summary = (
        f"标称通带 RL={nom_rl:.2f} dB / IL={nom_il:.2f} dB；共评估 {len(items)} 个关键参数"
        f"（频偏 ±{df_tol:.2f} MHz / 耦合 ±{dk_pct:.1f}%）。最敏感项为「{top_label}」"
        + (f"（RL 恶化 {items[0].worst_rl_drop_db:.2f} dB），高敏感项共 {high_cnt} 个。" if items else "。")
    )
    return SensitivityTornadoResult(
        nominal_rl_db=round(nom_rl, 2),
        nominal_il_db=round(nom_il, 3),
        freq_tol_mhz=df_tol,
        coupling_tol_pct=dk_pct,
        items=items,
        most_sensitive_label=top_label,
        summary=summary,
    )


def compute_parametric_sweep(
    cm: CouplingMatrix,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    sweep_mode: Literal["matrix_entry", "unloaded_q"] = "matrix_entry",
    row: int = 1,
    col: int = 1,
    span_pct: float = 10.0,
    freq_span_mhz: float = 2.0,
    q_min: float = 500.0,
    q_max: float = 6000.0,
    num_steps: int = 7,
    unloaded_q: float | list[float] | None = None,
    num_points: int = 301,
    span_factor: float = 2.5,
    filter_type: str = "bandpass",
) -> ParametricSweepResult:
    """Sweep one coupling-matrix element or unloaded Q across num_steps values."""
    n = cm.order
    base = np.asarray(cm.matrix, dtype=np.float64)
    steps = max(3, min(9, int(num_steps)))
    bw = max(1e-3, float(bandwidth_mhz))
    npts = max(101, min(601, int(num_points)))

    # Shared frequency axis from nominal simulation
    sim_nom = simulate_coupling_matrix(
        cm,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=bw,
        num_points=npts,
        span_factor=span_factor,
        unloaded_q=unloaded_q,
        filter_type=filter_type,
    )
    freq_mhz = sim_nom.freq_mhz

    if filter_type == "lowpass":
        pb_mask = freq_mhz <= bw * 0.96
    else:
        pb_edges = lowpass_to_bandpass_freq_mhz(np.array([-0.96, 0.96]), center_freq_mhz, bw)
        pb_mask = (freq_mhz >= pb_edges[0]) & (freq_mhz <= pb_edges[1])
    if not np.any(pb_mask):
        pb_mask = np.ones_like(freq_mhz, dtype=bool)
    f0_idx = 0 if filter_type == "lowpass" else int(np.argmin(np.abs(freq_mhz - center_freq_mhz)))

    traces: list[SweepTraceItem] = []

    if sweep_mode == "unloaded_q":
        q_lo = float(q_min)
        q_hi = float(q_max)
        if not (math.isfinite(q_lo) and math.isfinite(q_hi) and q_lo >= 50.0 and q_hi > q_lo):
            raise ValueError(f"Invalid unloaded_q sweep bounds: require 50 <= q_min < q_max (got {q_min}, {q_max}).")
        q_vals = np.geomspace(q_lo, q_hi, steps)
        mid_step = steps // 2
        for idx, qv in enumerate(q_vals):
            sim = simulate_coupling_matrix(
                cm,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bw,
                freq_mhz=freq_mhz,
                unloaded_q=float(qv),
                filter_type=filter_type,
            )
            pb_rl = float(-np.max(sim.s11_db[pb_mask]))
            il0 = float(max(0.0, -sim.s21_db[f0_idx]))
            traces.append(
                SweepTraceItem(
                    step_index=idx,
                    label=f"Qu={qv:.0f}",
                    param_value=round(float(qv), 1),
                    is_nominal=idx == mid_step,
                    s11_db=sim.s11_db,
                    s21_db=sim.s21_db,
                    passband_rl_db=round(pb_rl, 2),
                    il_at_f0_db=round(il0, 3),
                )
            )
        return ParametricSweepResult(
            sweep_target="unloaded_q",
            param_label="无载品质因数 Qu",
            unit="",
            freq_mhz=freq_mhz,
            traces=traces,
        )

    size = n + 2
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"Invalid matrix indices ({row}, {col}) for order N={n}.")

    is_diag = row == col
    if is_diag and row in (0, n + 1):
        raise ValueError(
            f"Port diagonal M[{row},{col}] (Source/Load) is not a physical resonator; select 1..{n} or an off-diagonal coupling."
        )
    nom_val = float(base[row, col])
    is_lpf = str(filter_type or "").lower() == "lowpass"

    if is_diag:
        # Sweep resonator frequency detuning by +/- freq_span_mhz
        df_vals = np.linspace(-abs(freq_span_mhz), abs(freq_span_mhz), steps)
        for idx, df in enumerate(df_vals):
            m_cur = base.copy()
            if is_lpf:
                scale = 1.0 / math.sqrt(max(0.1, 1.0 - float(df) / bw))
                m_cur[row, :] *= scale
                m_cur[:, row] *= scale
            else:
                m_cur[row, row] = nom_val - (2.0 * float(df)) / bw
            sim = simulate_coupling_matrix(
                CouplingMatrix.from_array(m_cur, cm.topology),
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bw,
                freq_mhz=freq_mhz,
                unloaded_q=unloaded_q,
                filter_type=filter_type,
            )
            pb_rl = float(-np.max(sim.s11_db[pb_mask]))
            il0 = float(max(0.0, -sim.s21_db[f0_idx]))
            is_nom = bool(abs(float(df)) < 1e-9)
            traces.append(
                SweepTraceItem(
                    step_index=idx,
                    label=f"Δf={df:+.2f} MHz" if not is_nom else "标称 (0 MHz)",
                    param_value=round(float(df), 3),
                    is_nominal=is_nom,
                    s11_db=sim.s11_db,
                    s21_db=sim.s21_db,
                    passband_rl_db=round(pb_rl, 2),
                    il_at_f0_db=round(il0, 3),
                )
            )
        return ParametricSweepResult(
            sweep_target=f"M_{row}_{col}",
            param_label=f"R{row} 谐振频偏 Δf",
            unit="MHz",
            freq_mhz=freq_mhz,
            traces=traces,
        )

    # Off-diagonal coupling sweep by +/- span_pct%
    pct_vals = np.linspace(-abs(span_pct), abs(span_pct), steps)
    n_i = _node_name(row, n)
    n_j = _node_name(col, n)
    for idx, pct in enumerate(pct_vals):
        m_cur = base.copy()
        new_val = nom_val * (1.0 + float(pct) / 100.0) if abs(nom_val) > 1e-6 else float(pct) * 0.005
        m_cur[row, col] = m_cur[col, row] = new_val
        sim = simulate_coupling_matrix(
            CouplingMatrix.from_array(m_cur, cm.topology),
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bw,
            freq_mhz=freq_mhz,
            unloaded_q=unloaded_q,
            filter_type=filter_type,
        )
        pb_rl = float(-np.max(sim.s11_db[pb_mask]))
        il0 = float(max(0.0, -sim.s21_db[f0_idx]))
        is_nom = bool(abs(float(pct)) < 1e-9)
        traces.append(
            SweepTraceItem(
                step_index=idx,
                label=f"{pct:+.1f}% ({new_val:.4f})" if not is_nom else f"标称 ({nom_val:.4f})",
                param_value=round(new_val, 5),
                is_nominal=is_nom,
                s11_db=sim.s11_db,
                s21_db=sim.s21_db,
                passband_rl_db=round(pb_rl, 2),
                il_at_f0_db=round(il0, 3),
            )
        )
    return ParametricSweepResult(
        sweep_target=f"M_{row}_{col}",
        param_label=f"耦合 {n_i}–{n_j} (M{row},{col})",
        unit="%",
        freq_mhz=freq_mhz,
        traces=traces,
    )
