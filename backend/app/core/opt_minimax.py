"""Bounded Minimax / Levenberg-Marquardt optimizer (extracted from ``app.core.opt``).

Zero-IO pure-function module with lazy SciPy import. Re-exported by ``app.core.opt``
for 100% backward compatibility.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


def least_squares(*args: Any, **kwargs: Any) -> Any:
    from scipy.optimize import least_squares as _least_squares

    return _least_squares(*args, **kwargs)


# ---------------------------------------------------------------------------
# 1. Generic Bounded Minimax / Levenberg-Marquardt Optimizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinimaxLmResult:
    """Result of bounded Minimax or Levenberg-Marquardt optimization."""

    x_opt: np.ndarray
    cost: float
    max_abs_residual: float
    nfev: int
    converged: bool
    message: str


def optimize_minimax_lm(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lower_bounds: np.ndarray | None = None,
    upper_bounds: np.ndarray | None = None,
    mode: Literal["lm", "minimax"] = "lm",
    max_nfev: int = 200,
    tol: float = 1e-8,
) -> MinimaxLmResult:
    """Generic bounded least-squares (TRF/LM) or smooth-p-norm Minimax optimizer.

    In `minimax` mode, progressively sharpens an Lp-norm homotopy (p = 2 -> 6 -> 16)
    around the residual vector to minimize max_i |r_i(x)| while staying differentiable.
    """
    x_init = np.asarray(x0, dtype=np.float64)
    if x_init.ndim != 1 or not np.all(np.isfinite(x_init)):
        raise ValueError("x0 must be a finite 1D array.")
    n = len(x_init)

    lb = np.full(n, -np.inf, dtype=np.float64) if lower_bounds is None else np.asarray(lower_bounds, dtype=np.float64)
    ub = np.full(n, np.inf, dtype=np.float64) if upper_bounds is None else np.asarray(upper_bounds, dtype=np.float64)
    if lb.shape != (n,) or ub.shape != (n,) or np.any(lb >= ub):
        raise ValueError("Bounds must match x0 shape and satisfy lower_bounds < upper_bounds.")

    x_cur = np.clip(x_init, lb, ub)
    r_init = np.asarray(residual_fn(x_cur), dtype=np.float64)
    if r_init.ndim != 1 or r_init.size == 0 or not np.all(np.isfinite(r_init)):
        raise ValueError("residual_fn must return a non-empty finite 1D residual vector.")

    total_nfev = 0
    last_msg = ""
    success = False

    if mode == "lm":
        res = least_squares(
            residual_fn,
            x_cur,
            bounds=(lb, ub),
            method="trf",
            ftol=tol,
            xtol=tol,
            gtol=tol,
            max_nfev=max_nfev,
        )
        x_cur = res.x
        total_nfev = int(res.nfev)
        last_msg = str(res.message)
        success = bool(res.success)
    elif mode == "minimax":
        # Homotopy Lp minimax with fixed per-stage normalization s0 so gradient is exact d(||r||_p^p)/dx
        stages = (2.0, 6.0, 16.0, 32.0)
        per_stage = max(25, max_nfev // len(stages))
        for p_exp in stages:
            half_p = 0.5 * p_exp
            r_stage = np.asarray(residual_fn(x_cur), dtype=np.float64)
            s0 = max(float(np.max(np.abs(r_stage))), 1e-12)

            def _lp_res(x: np.ndarray, hp: float = half_p, scale0: float = s0) -> np.ndarray:
                r = np.asarray(residual_fn(x), dtype=np.float64)
                rn = r / scale0
                return np.sign(rn) * (np.abs(rn) ** hp) * scale0

            res = least_squares(
                _lp_res,
                x_cur,
                bounds=(lb, ub),
                method="trf",
                ftol=tol,
                xtol=tol,
                gtol=tol,
                max_nfev=per_stage,
            )
            x_cur = res.x
            total_nfev += int(res.nfev)
            last_msg = str(res.message)
            success = bool(res.success)
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'lm' or 'minimax'.")

    final_r = np.asarray(residual_fn(x_cur), dtype=np.float64)
    return MinimaxLmResult(
        x_opt=x_cur,
        cost=float(0.5 * np.dot(final_r, final_r)),
        max_abs_residual=float(np.max(np.abs(final_r))) if len(final_r) else 0.0,
        nfev=total_nfev,
        converged=success,
        message=last_msg,
    )
