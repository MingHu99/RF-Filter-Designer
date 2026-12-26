"""Unified full-wave EM Touchstone (.s2p / .s3p) completeness and credibility auditor.

Evaluates solver outputs (HFSS, openEMS, AWS Palace, external CST/VNA) across a shared rubric:
- Port count, sample count, monotonic frequency grid, and reference impedance.
- Non-finite (NaN / Inf) guard.
- Passivity via full-matrix spectral norm ``max_f sigma_max(S(f)) <= 1 + tol``.
- Reciprocity residual ``max_{f, i<j} |S_ij(f) - S_ji(f)|``.
- Explicit provenance for missing probes, legacy single-port assumptions, inferred/substituted
  matrix entries, and pre-clamp magnitude excursions.

Produces a 4-tier verdict:
- ``"complete"``   : physically valid, all excitations present -> safe for CME / ASM / delivery.
- ``"warning"``    : minor passivity/reciprocity/clamping deviation -> usable with warning.
- ``"incomplete"`` : missing probes, missing excitations, or inferred/zero-filled components.
- ``"anomalous"``  : NaN/Inf, non-monotonic grid, <2 points, or severe passivity explosion.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

EmQualityStatus = Literal["complete", "warning", "incomplete", "anomalous"]

_FREQ_SCALE_TO_MHZ: dict[str, float] = {
    "hz": 1e-6,
    "khz": 1e-3,
    "mhz": 1.0,
    "ghz": 1e3,
}


def _pair_to_complex(a: float, b: float, fmt: str) -> complex:
    if fmt == "ri":
        return complex(a, b)
    if fmt == "ma":
        rad = math.radians(b)
        return complex(a * math.cos(rad), a * math.sin(rad))
    if fmt == "db":
        mag = 10.0 ** (a / 20.0)
        rad = math.radians(b)
        return complex(mag * math.cos(rad), mag * math.sin(rad))
    raise ValueError(f"Unsupported Touchstone data format: {fmt!r}")


def _parse_touchstone_matrix(
    text: str,
    *,
    expected_ports: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float, int, bool]:
    """Parse 2-port or 3-port Touchstone text into ``(freq_mhz, s_mat, z0, n_ports, has_non_finite)``."""
    freq_scale = 1e3  # Touchstone default is GHz
    fmt = "ma"
    z0 = 50.0
    numeric_tokens: list[float] = []
    has_non_finite = False
    first_data_row_len: int | None = None

    for raw_line in (text or "").splitlines():
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line[1:].strip().lower().split()
            i = 0
            while i < len(parts):
                tok = parts[i]
                if tok in _FREQ_SCALE_TO_MHZ:
                    freq_scale = _FREQ_SCALE_TO_MHZ[tok]
                elif tok in ("ri", "ma", "db"):
                    fmt = tok
                elif tok == "r" and i + 1 < len(parts):
                    try:
                        z0 = float(parts[i + 1])
                    except ValueError:
                        pass
                    i += 1
                i += 1
            continue
        if line.startswith("["):
            # Skip Touchstone v2 metadata keywords
            continue
        row_vals: list[float] = []
        for tok in line.split():
            try:
                val = float(tok)
            except ValueError:
                has_non_finite = True
                val = float("nan")
            if not math.isfinite(val):
                has_non_finite = True
            row_vals.append(val)
        if row_vals:
            if first_data_row_len is None:
                first_data_row_len = len(row_vals)
            numeric_tokens.extend(row_vals)

    if expected_ports in (2, 3):
        n_ports = expected_ports
    elif first_data_row_len == 7 and len(numeric_tokens) % 19 == 0:
        n_ports = 3
    elif len(numeric_tokens) % 19 == 0 and len(numeric_tokens) % 9 != 0:
        n_ports = 3
    else:
        n_ports = 2

    stride = 1 + 2 * n_ports * n_ports
    n_rows = len(numeric_tokens) // stride
    if n_rows == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, n_ports, n_ports), dtype=np.complex128),
            z0,
            n_ports,
            has_non_finite,
        )

    arr = np.asarray(numeric_tokens[: n_rows * stride], dtype=np.float64).reshape(n_rows, stride)
    if not np.all(np.isfinite(arr)):
        has_non_finite = True
    freqs = arr[:, 0] * freq_scale
    s_mat = np.zeros((n_rows, n_ports, n_ports), dtype=np.complex128)

    if n_ports == 2:
        # Touchstone 2-port column order: S11, S21, S12, S22
        idx_map = ((0, 0, 1), (1, 0, 3), (0, 1, 5), (1, 1, 7))
        for k in range(n_rows):
            for r, c, col in idx_map:
                a_v, b_v = float(arr[k, col]), float(arr[k, col + 1])
                s_mat[k, r, c] = (
                    _pair_to_complex(a_v, b_v, fmt)
                    if (math.isfinite(a_v) and math.isfinite(b_v))
                    else complex(float("nan"), float("nan"))
                )
    else:
        # Touchstone 3-port row-major order: S11,S12,S13, S21,S22,S23, S31,S32,S33
        for k in range(n_rows):
            col = 1
            for r in range(3):
                for c in range(3):
                    a_v, b_v = float(arr[k, col]), float(arr[k, col + 1])
                    s_mat[k, r, c] = (
                        _pair_to_complex(a_v, b_v, fmt)
                        if (math.isfinite(a_v) and math.isfinite(b_v))
                        else complex(float("nan"), float("nan"))
                    )
                    col += 2

    return freqs, s_mat, z0, n_ports, has_non_finite


def audit_touchstone_text(
    text: str,
    *,
    expected_ports: int | None = None,
    solver: str = "unknown",
    missing_probes: list[str] | tuple[str, ...] | None = None,
    inferred_entries: list[str] | tuple[str, ...] | None = None,
    clipped_count: int = 0,
    raw_max_abs_s: float | None = None,
    passivity_tol: float = 0.015,
    severe_passivity_tol: float = 0.15,
    reciprocity_tol: float = 0.03,
) -> dict[str, Any]:
    """Audit Touchstone text and return structured completeness & physical credibility metadata."""
    missing = [str(x) for x in (missing_probes or ()) if str(x).strip()]
    inferred = [str(x) for x in (inferred_entries or ()) if str(x).strip()]
    warnings: list[str] = []
    errors: list[str] = []

    freqs, s_mat, z0, n_ports, has_non_finite = _parse_touchstone_matrix(
        text, expected_ports=expected_ports
    )
    num_points = int(freqs.size)
    monotonic_freq = bool(num_points >= 2 and np.all(np.diff(freqs) > 0.0))

    if num_points < 2:
        errors.append(f"有效频点不足（仅 {num_points} 点，至少需要 2 点）。")
    if has_non_finite:
        errors.append("Touchstone 数据包含 NaN 或 Inf 非有限数值。")
    if num_points >= 2 and not monotonic_freq:
        errors.append("频率轴未严格单调递增（存在重复或乱序频点）。")

    max_recip_err = 0.0
    max_sv = 0.0
    passivity_viol = 0.0
    if num_points > 0 and not has_non_finite:
        for r in range(n_ports):
            for c in range(r + 1, n_ports):
                err_rc = float(np.max(np.abs(s_mat[:, r, c] - s_mat[:, c, r])))
                if err_rc > max_recip_err:
                    max_recip_err = err_rc
        svs = np.linalg.svd(s_mat, compute_uv=False)
        max_sv = float(np.max(svs)) if svs.size else 0.0
        passivity_viol = max(0.0, max_sv - 1.0)

    if passivity_viol > severe_passivity_tol:
        errors.append(
            f"严重违背无源性：最大奇异值 σ_max(S) = {max_sv:.4f}（超出 1.0 达 {passivity_viol:.4f}），可能存在网格发散或端口配置错误。"
        )
    elif passivity_viol > passivity_tol:
        warnings.append(
            f"轻微无源性越界：σ_max(S) = {max_sv:.4f}（建议加密网格或延长 FDTD 能量衰减时间）。"
        )

    if raw_max_abs_s is not None and math.isfinite(raw_max_abs_s) and raw_max_abs_s > 1.25:
        errors.append(
            f"原始求解输出出现严重幅度越界（max|S|_raw = {raw_max_abs_s:.4f} > 1.25），求解可能未收敛或端口激励异常。"
        )
    elif clipped_count > 0:
        warnings.append(
            f"检测到 {clipped_count} 处原始 |S| > 1.0 的数值毛刺"
            + (f"（raw max|S| = {raw_max_abs_s:.4f}）" if raw_max_abs_s is not None else "")
            + "，请核对求解收敛度。"
        )

    if max_recip_err > reciprocity_tol:
        warnings.append(
            f"互易性残差偏大（max|S_ij - S_ji| = {max_recip_err:.4f} > {reciprocity_tol:g}），请检查端口对称性与收敛精度。"
        )

    if expected_ports is not None and n_ports != expected_ports:
        warnings.append(f"端口数不匹配：期望 {expected_ports} 端口，实得 {n_ports} 端口。")
    if missing:
        warnings.append(f"缺失端口探针/激励输出：{', '.join(missing)}。")
    if inferred:
        warnings.append(f"包含非直接求解的推断/回退分量：{'; '.join(inferred)}。")

    if errors:
        status: EmQualityStatus = "anomalous"
    elif missing or inferred or (expected_ports is not None and n_ports != expected_ports):
        status = "incomplete"
    elif warnings:
        status = "warning"
    else:
        status = "complete"

    return {
        "solver": solver,
        "status": status,
        "usable_for_optimization": status in ("complete", "warning"),
        "port_count": n_ports,
        "expected_ports": expected_ports,
        "num_points": num_points,
        "freq_min_mhz": round(float(np.min(freqs)), 6) if num_points > 0 and not has_non_finite else None,
        "freq_max_mhz": round(float(np.max(freqs)), 6) if num_points > 0 and not has_non_finite else None,
        "reference_z0_ohm": round(float(z0), 4) if math.isfinite(z0) else None,
        "monotonic_freq": monotonic_freq,
        "has_non_finite": has_non_finite,
        "max_reciprocity_error": round(max_recip_err, 6),
        "max_singular_value": round(max_sv, 6),
        "passivity_violation": round(passivity_viol, 6),
        "missing_probes": missing,
        "inferred_entries": inferred,
        "clipped_count": int(clipped_count),
        "raw_max_abs_s": round(float(raw_max_abs_s), 6) if raw_max_abs_s is not None else None,
        "warnings": warnings,
        "errors": errors,
    }


__all__ = ["EmQualityStatus", "audit_touchstone_text"]
