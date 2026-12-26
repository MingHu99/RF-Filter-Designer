"""Pure-function characteristic polynomial synthesis (E, F, P) for RF filters.

Supports Butterworth, Chebyshev, Elliptic (Cauer), and Generalized Chebyshev
(Cameron recursive algorithm with arbitrary finite transmission zeros).
Uses high-precision arithmetic (mpmath) internally to guarantee numerical
stability even for high-order (N >= 10) filters.

Zero-IO module: no web, file, or database dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import mpmath
import numpy as np

PrototypeKind = Literal[
    "generalized_chebyshev",
    "chebyshev",
    "butterworth",
    "elliptic",
]


@dataclass(frozen=True)
class CharacteristicPolynomials:
    """Characteristic polynomials S11 = -F / (eps_r * E), S21 = +P / (eps * E)."""

    order: int
    return_loss_db: float
    prototype: PrototypeKind
    e_coeffs: np.ndarray  # descending powers of s, monic, length N+1
    f_coeffs: np.ndarray  # descending powers of s, monic, length N+1
    p_coeffs: np.ndarray  # descending powers of s, Cameron j-parity applied
    eps: float
    eps_r: float
    transmission_zeros: tuple[complex, ...]
    reflection_zeros: tuple[complex, ...]
    poles: tuple[complex, ...]
    # Preserved high-precision mpmath state to avoid float64 truncation before
    # partial-fraction expansion in high-order synthesis (e.g., Butterworth N>=10).
    _mp_state: tuple[
        tuple[mpmath.mpc, ...],
        tuple[mpmath.mpc, ...],
        tuple[mpmath.mpc, ...],
        mpmath.mpf,
        mpmath.mpf,
        int,
    ] | None = None


def _mp_poly_mul(a: list[mpmath.mpc], b: list[mpmath.mpc]) -> list[mpmath.mpc]:
    """Multiply two polynomials in descending-power coefficient order."""
    out = [mpmath.mpc(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def _mp_poly_add(a: list[mpmath.mpc], b: list[mpmath.mpc]) -> list[mpmath.mpc]:
    """Add two polynomials in descending-power coefficient order."""
    n = max(len(a), len(b))
    pa = [mpmath.mpc(0)] * (n - len(a)) + list(a)
    pb = [mpmath.mpc(0)] * (n - len(b)) + list(b)
    return [x + y for x, y in zip(pa, pb, strict=True)]


def _mp_poly_from_roots(roots: Sequence[mpmath.mpc]) -> list[mpmath.mpc]:
    """Construct monic polynomial prod_k (x - r_k) in descending powers."""
    poly = [mpmath.mpc(1)]
    for r in roots:
        poly = _mp_poly_mul(poly, [mpmath.mpc(1), -mpmath.mpc(r)])
    return poly


def _mp_poly_eval(coeffs: Sequence[mpmath.mpc], x: mpmath.mpc) -> mpmath.mpc:
    """Evaluate descending-power polynomial at x using Horner's method."""
    acc = mpmath.mpc(0)
    for c in coeffs:
        acc = acc * x + c
    return acc


def _mp_poly_eval_and_deriv(
    coeffs: Sequence[mpmath.mpc], x: mpmath.mpc
) -> tuple[mpmath.mpc, mpmath.mpc]:
    """Evaluate descending-power polynomial and its first derivative via Horner's method."""
    p = mpmath.mpc(0)
    dp = mpmath.mpc(0)
    for c in coeffs:
        dp = dp * x + p
        p = p * x + c
    return p, dp


def _fast_mp_polyroots(
    coeffs_desc: Sequence[mpmath.mpc],
    dps: int,
) -> list[mpmath.mpc]:
    """Find roots of a descending-power polynomial to full mpmath precision.

    Uses LAPACK companion-matrix eigenvalues (`np.roots`) as warm-start guesses
    followed by mpmath Newton-Raphson polishing (quadratic convergence: ~20x
    faster than pure-Python Durand-Kerner), falling back automatically to
    `mpmath.polyroots` whenever roots are clustered or fail residual verification.
    """
    deg = len(coeffs_desc) - 1
    if deg <= 0:
        return []
    if deg == 1:
        return [-coeffs_desc[1] / coeffs_desc[0]]

    with mpmath.workdps(dps):
        lead = coeffs_desc[0]
        norm_mp = [c / lead for c in coeffs_desc]
        tol = mpmath.power(10, -(dps - 8))

        # Warm-start with float64 LAPACK companion solver
        try:
            coeffs_np = np.array([complex(c) for c in norm_mp], dtype=np.complex128)
            if not np.all(np.isfinite(coeffs_np)):
                raise ValueError("Non-finite float64 coefficients")
            init_roots = np.roots(coeffs_np)
        except (ValueError, np.linalg.LinAlgError):
            return list(mpmath.polyroots(norm_mp[::-1], asc=True, maxsteps=1200, extraprec=60))

        polished: list[mpmath.mpc] = []
        ok = True
        for r0 in init_roots:
            z = mpmath.mpc(float(r0.real), float(r0.imag))
            converged = False
            for _ in range(25):
                p_val, dp_val = _mp_poly_eval_and_deriv(norm_mp, z)
                if abs(p_val) <= tol:
                    converged = True
                    break
                if abs(dp_val) < mpmath.mpf("1e-30"):
                    break
                step = p_val / dp_val
                z -= step
                if abs(step) <= tol * max(mpmath.mpf(1), abs(z)):
                    p_check = _mp_poly_eval(norm_mp, z)
                    if abs(p_check) <= tol * mpmath.mpf("1e4"):
                        converged = True
                        break
            if not converged:
                ok = False
                break
            polished.append(z)

        # Ensure roots are distinct (no collapsed duplicate roots from Newton)
        if ok:
            min_sep = mpmath.power(10, -(dps // 4))
            for i in range(len(polished)):
                for j in range(i + 1, len(polished)):
                    if abs(polished[i] - polished[j]) < min_sep:
                        ok = False
                        break
                if not ok:
                    break

        if ok:
            return polished

        return list(mpmath.polyroots(norm_mp[::-1], asc=True, maxsteps=1200, extraprec=60))


def _mp_paraconjugate(coeffs: Sequence[mpmath.mpc]) -> list[mpmath.mpc]:
    """Return paraconjugate A_*(s) = A^*(-s) for descending powers of s."""
    deg = len(coeffs) - 1
    out: list[mpmath.mpc] = []
    for idx, c in enumerate(coeffs):
        power = deg - idx
        sign = -1 if (power % 2 == 1) else 1
        out.append(mpmath.conj(c) * sign)
    return out


def _validate_transmission_zeros(order: int, tzs: Sequence[complex]) -> list[complex]:
    """Validate TZ count, finiteness, non-passband placement, and para-symmetry."""
    if len(tzs) > order:
        raise ValueError(
            f"Number of finite transmission zeros ({len(tzs)}) cannot exceed filter order ({order})."
        )
    _IMAG_TOL = 1e-9
    cleaned = [complex(z) for z in tzs]
    for z in cleaned:
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            raise ValueError(f"Transmission zero {z} must have finite real and imaginary parts.")
        if abs(z.real) < _IMAG_TOL and abs(z.imag) <= 1.0 + 1e-9:
            raise ValueError(
                f"Imaginary-axis transmission zero {z} lies inside or on passband [-j, +j]."
            )

    # Non-imaginary TZs must occur in para-conjugate pairs (s, -s^*) so P(s)
    # preserves para-symmetry and yields a real passive coupling matrix.
    non_imag = [z for z in cleaned if abs(z.real) >= _IMAG_TOL]
    used = [False] * len(non_imag)
    for i, zi in enumerate(non_imag):
        if used[i]:
            continue
        partner = complex(-zi.real, zi.imag)
        matched = False
        for j in range(i + 1, len(non_imag)):
            if not used[j] and abs(non_imag[j] - partner) < 1e-7:
                used[i] = used[j] = True
                matched = True
                break
        if not matched:
            raise ValueError(
                f"Complex/real-axis transmission zero {zi} must be paired with "
                f"its para-conjugate {partner} for physical realizability."
            )
    return cleaned


def _elliptic_transmission_zeros(
    order: int,
    return_loss_db: float,
    stopband_attenuation_db: float = 60.0,
) -> list[complex]:
    """Compute exact Cauer/Elliptic finite transmission zeros in the s-plane."""
    if order < 2:
        return []
    # Passband ripple in dB corresponding to given return loss RL:
    # |S21_min|^2 = 1 - 10^(-RL/10) => rp_db = -10 * log10(1 - 10^(-RL/10))
    rp_db = -10.0 * np.log10(1.0 - 10.0 ** (-return_loss_db / 10.0))
    if stopband_attenuation_db <= rp_db + 1.0:
        raise ValueError("Stopband attenuation must exceed passband ripple.")
    from scipy import signal

    zeros, _poles, _gain = signal.ellipap(order, rp_db, stopband_attenuation_db)
    # Sort by imaginary part for deterministic ordering
    tzs = sorted((complex(0.0, float(z.imag)) for z in zeros), key=lambda z: z.imag)
    return tzs


def _cameron_recursive_f_roots(
    order: int,
    tzs_s: Sequence[complex],
    dps: int,
) -> list[mpmath.mpc]:
    """Compute reflection zeros (in s-plane) using Cameron's exact recursion."""
    with mpmath.workdps(dps):
        # Map s-plane TZs to omega-plane: s = j*omega => omega = -j*s
        inv_z: list[mpmath.mpc] = []
        for s_tz in tzs_s:
            z_w = -mpmath.j * mpmath.mpc(s_tz.real, s_tz.imag)
            inv_z.append(mpmath.mpc(1) / z_w)
        # Pad remaining (N - n_fz) transmission zeros at infinity (1/z = 0)
        while len(inv_z) < order:
            inv_z.append(mpmath.mpc(0))

        # Initialize n = 1: U_1(w) = w - a_1, V_1(w) = b_1 (coeff of sqrt(w^2 - 1))
        a1 = inv_z[0]
        b1 = mpmath.sqrt(mpmath.mpc(1) - a1 * a1)
        u_poly: list[mpmath.mpc] = [mpmath.mpc(1), -a1]
        v_poly: list[mpmath.mpc] = [b1]

        # (w^2 - 1) factor
        w2_minus_1 = [mpmath.mpc(1), mpmath.mpc(0), mpmath.mpc(-1)]

        for k in range(1, order):
            ak = inv_z[k]
            bk = mpmath.sqrt(mpmath.mpc(1) - ak * ak)
            w_minus_a = [mpmath.mpc(1), -ak]

            u_next = _mp_poly_add(
                _mp_poly_mul(w_minus_a, u_poly),
                _mp_poly_mul([bk], _mp_poly_mul(w2_minus_1, v_poly)),
            )
            v_next = _mp_poly_add(
                _mp_poly_mul(w_minus_a, v_poly),
                _mp_poly_mul([bk], u_poly),
            )
            u_poly, v_poly = u_next, v_next

        # Strip tiny imaginary numerical noise from real coefficients of U_N(w)
        u_clean = [mpmath.mpf(mpmath.re(c)) for c in u_poly]
        # Normalize leading coefficient to 1
        lead = u_clean[0]
        u_clean = [c / lead for c in u_clean]

        # Roots of U_N(w) are real reflection zeros in (-1, 1)
        w_roots = _fast_mp_polyroots([mpmath.mpc(c) for c in u_clean], dps)
        w_real = sorted(mpmath.re(r) for r in w_roots)
        return [mpmath.j * w for w in w_real]


def synthesize_polynomials(
    order: int,
    return_loss_db: float = 20.0,
    transmission_zeros: Sequence[complex] = (),
    prototype: PrototypeKind = "generalized_chebyshev",
    stopband_attenuation_db: float = 60.0,
    high_precision_dps: int = 36,
) -> CharacteristicPolynomials:
    """Synthesize characteristic polynomials E(s), F(s), P(s), eps, eps_r.

    Follows Cameron's normalized lowpass prototype convention under the N+2
    coupling-matrix port reference plane (A = M + Omega*U - j*R,
    S11 = 1 + 2j*[A^-1]_{0,0}, S21 = -2j*[A^-1]_{N+1,0}):
        S11(s) = -F(s) / (eps_r * E(s))   (note S11(inf) = -1 for n_fz < N)
        S21(s) = +P(s) / (eps * E(s))
    with P(s) carrying the Cameron j-parity factor when (N - n_fz) is even so
    that P_*(s) = (-1)^(N+1) P(s) and the resulting N+2 coupling matrix is real.
    """
    if order < 1 or order > 20:
        raise ValueError(f"Filter order must be between 1 and 20, got {order}.")
    if not (math.isfinite(return_loss_db) and 0.0 < return_loss_db < 80.0):
        raise ValueError(f"Return loss must be finite and in (0, 80) dB, got {return_loss_db}.")
    if not (math.isfinite(stopband_attenuation_db) and 0.0 < stopband_attenuation_db < 200.0):
        raise ValueError(
            f"stopband_attenuation_db must be finite and in (0, 200) dB, got {stopband_attenuation_db}."
        )

    if prototype == "butterworth":
        if len(transmission_zeros) > 0:
            raise ValueError("Butterworth prototype does not accept finite transmission zeros.")
        tzs_s: list[complex] = []
    elif prototype == "chebyshev":
        if len(transmission_zeros) > 0:
            raise ValueError(
                "Standard Chebyshev prototype has no finite transmission zeros; "
                "use prototype='generalized_chebyshev' when specifying transmission_zeros."
            )
        tzs_s = []
    elif prototype == "elliptic":
        tzs_s = (
            _validate_transmission_zeros(order, transmission_zeros)
            if len(transmission_zeros) > 0
            else _elliptic_transmission_zeros(order, return_loss_db, stopband_attenuation_db)
        )
    elif prototype == "generalized_chebyshev":
        tzs_s = _validate_transmission_zeros(order, transmission_zeros)
    else:
        raise ValueError(f"Unsupported prototype: {prototype}")

    n_fz = len(tzs_s)
    dps = max(high_precision_dps, 28 + 2 * order)

    with mpmath.workdps(dps):
        # 1. Build monic F(s) and its reflection zeros
        if prototype == "butterworth":
            f_roots_mp = [mpmath.mpc(0)] * order
            f_poly_mp = [mpmath.mpc(1)] + [mpmath.mpc(0)] * order
        else:
            f_roots_mp = _cameron_recursive_f_roots(order, tzs_s, dps)
            f_poly_mp = _mp_poly_from_roots(f_roots_mp)

        # 2. Build P(s) with Cameron j-parity factor: P_*(s) = (-1)^(N+1) P(s)
        tzs_mp = [mpmath.mpc(z.real, z.imag) for z in tzs_s]
        p_monic_mp = _mp_poly_from_roots(tzs_mp)
        if (order - n_fz) % 2 == 0:
            p_poly_mp = [mpmath.j * c for c in p_monic_mp]
        else:
            p_poly_mp = p_monic_mp

        # 3. Compute ripple constants eps and eps_r
        rl_mp = mpmath.mpf(return_loss_db)
        denom = mpmath.sqrt(mpmath.power(10, rl_mp / 10) - 1)
        ratio_at_j = abs(_mp_poly_eval(p_poly_mp, mpmath.j) / _mp_poly_eval(f_poly_mp, mpmath.j))

        if n_fz == order:
            # Fully canonical (n_fz == N): |S21(j)|/|S11(j)| = (eps_r/eps)*|P(j)/F(j)| = denom
            # with eps_r = eps / sqrt(eps^2 - 1) => sqrt(eps^2 - 1) = ratio_at_j / denom
            base_eps = ratio_at_j / denom
            eps_mp = mpmath.sqrt(mpmath.mpf(1) + base_eps * base_eps)
            eps_r_mp = eps_mp / base_eps
        else:
            eps_mp = ratio_at_j / denom
            eps_r_mp = mpmath.mpf(1)

        # 4. Solve Feldtkeller equation for Hurwitz E(s) via Cameron's degree-N
        #    alternating-pole factorization:
        #    Since F_*(s) = (-1)^N F(s) and P_*(s) = (-1)^(N+1) P(s), the degree-N polynomial
        #        Q(s) = F(s)/eps_r + P(s)/eps
        #    satisfies Q(s) Q_*(s) = (-1)^N (F^2/eps_r^2 - P^2/eps^2)
        #                         = F(s)F_*(s)/eps_r^2 + P(s)P_*(s)/eps^2 = E(s)E_*(s).
        #    Every root r of Q(s) has Re(r) != 0 and maps uniquely to the Hurwitz pole
        #    -|Re(r)| + j*Im(r) of E(s), avoiding degree-2N polynomial squaring & root clustering.
        if prototype == "butterworth":
            # Exact closed-form Hurwitz Butterworth poles (avoids multiplicity-N root issues)
            radius = mpmath.power(eps_mp, -mpmath.mpf(1) / order)
            hurwitz_roots = [
                radius * mpmath.exp(mpmath.j * mpmath.pi * (order + 2 * k + 1) / (2 * order))
                for k in range(order)
            ]
        else:
            q_poly = _mp_poly_add(
                [c / eps_r_mp for c in f_poly_mp],
                [c / eps_mp for c in p_poly_mp],
            )
            q_lead = q_poly[0]
            q_norm = [c / q_lead for c in q_poly]
            q_roots = _fast_mp_polyroots(q_norm, dps)

            if len(q_roots) == order and all(abs(mpmath.re(r)) > mpmath.mpf("1e-18") for r in q_roots):
                hurwitz_roots = [mpmath.mpc(-abs(mpmath.re(r)), mpmath.im(r)) for r in q_roots]
            else:
                # Defensive fallback to direct degree-2N Feldtkeller factorization
                f_para = _mp_paraconjugate(f_poly_mp)
                p_para = _mp_paraconjugate(p_poly_mp)
                term_f = [c / (eps_r_mp * eps_r_mp) for c in _mp_poly_mul(f_poly_mp, f_para)]
                term_p = [c / (eps_mp * eps_mp) for c in _mp_poly_mul(p_poly_mp, p_para)]
                ee_star = _mp_poly_add(term_f, term_p)
                ee_lead = ee_star[0]
                ee_norm = [c / ee_lead for c in ee_star]
                all_roots = _fast_mp_polyroots(ee_norm, dps)
                hurwitz_roots = [r for r in all_roots if mpmath.re(r) < 0]
                if len(hurwitz_roots) != order:
                    raise RuntimeError(
                        f"Feldtkeller factorization failed: expected {order} Hurwitz poles, "
                        f"found {len(hurwitz_roots)}."
                    )

        hurwitz_roots.sort(key=lambda r: (float(mpmath.im(r)), float(mpmath.re(r))))
        e_poly_mp = _mp_poly_from_roots(hurwitz_roots)

        e_arr = np.array([complex(c) for c in e_poly_mp], dtype=np.complex128)
        f_arr = np.array([complex(c) for c in f_poly_mp], dtype=np.complex128)
        p_arr = np.array([complex(c) for c in p_poly_mp], dtype=np.complex128)

        return CharacteristicPolynomials(
            order=order,
            return_loss_db=float(return_loss_db),
            prototype=prototype,
            e_coeffs=e_arr,
            f_coeffs=f_arr,
            p_coeffs=p_arr,
            eps=float(eps_mp),
            eps_r=float(eps_r_mp),
            transmission_zeros=tuple(tzs_s),
            reflection_zeros=tuple(complex(0.0, float(mpmath.im(r))) for r in f_roots_mp),
            poles=tuple(complex(r) for r in hurwitz_roots),
            _mp_state=(
                tuple(e_poly_mp),
                tuple(f_poly_mp),
                tuple(p_poly_mp),
                eps_mp,
                eps_r_mp,
                dps,
            ),
        )


def predistort_polynomials(
    poly: CharacteristicPolynomials,
    *,
    unloaded_q: float,
    center_freq_mhz: float = 2400.0,
    bandwidth_mhz: float = 100.0,
) -> tuple[CharacteristicPolynomials, list[str]]:
    """Apply Darlington / Cameron lossy pole predistortion to flatten finite-Q_u passband rounding.

    Shifts the s-plane poles of E(s) rightward by ``delta = f0 / (BW * Q_u)`` (clamped to
    ``0.85 * min_k |Re(p_k)|`` for strict Hurwitz stability), rescales ``eps`` to preserve
    lossless passivity ``|S21_pre(jw)| <= 1``, and solves the Feldtkeller equation for the
    minimum-phase predistorted reflection polynomial ``F_pre(s)``.
    """
    if not (math.isfinite(unloaded_q) and unloaded_q > 50.0):
        raise ValueError(f"predistort_qu must be finite and > 50, got {unloaded_q}.")
    if not (math.isfinite(center_freq_mhz) and center_freq_mhz > 0.0):
        raise ValueError(f"center_freq_mhz must be positive, got {center_freq_mhz}.")
    if not (math.isfinite(bandwidth_mhz) and bandwidth_mhz > 0.0):
        raise ValueError(f"bandwidth_mhz must be positive, got {bandwidth_mhz}.")

    n = poly.order
    warnings: list[str] = []
    fbw = float(bandwidth_mhz) / float(center_freq_mhz)
    delta_req = 1.0 / max(1e-9, float(unloaded_q) * fbw)

    state_dps = poly._mp_state[5] if poly._mp_state is not None else 0
    dps = max(40, state_dps, 28 + 2 * n)

    with mpmath.workdps(dps):
        if poly._mp_state is not None:
            e_orig, _f_orig, p_mp, eps_orig, _eps_r_orig, _ = poly._mp_state
            p_poly_mp = list(p_mp)
            poles_mp = _fast_mp_polyroots(list(e_orig), dps)
        else:
            p_poly_mp = [mpmath.mpc(c.real, c.imag) for c in poly.p_coeffs]
            poles_mp = [mpmath.mpc(p.real, p.imag) for p in poly.poles]
            eps_orig = mpmath.mpf(poly.eps)

        min_neg_re = min(float(-mpmath.re(r)) for r in poles_mp)
        if min_neg_re <= 1e-6:
            raise ValueError("Original poles are too close to the jw-axis for predistortion.")

        max_safe_delta = 0.85 * min_neg_re
        if delta_req > max_safe_delta:
            delta_eff = max_safe_delta
            warnings.append(
                f"预失真损耗因子 δ={delta_req:.4f} 超过极点稳定裕度 ({min_neg_re:.4f})，"
                f"已自动钳位至 δ_eff={delta_eff:.4f} 以保持 Hurwitz 稳定性。"
            )
        else:
            delta_eff = delta_req

        delta_mp = mpmath.mpf(delta_eff)
        shifted_poles = [r + delta_mp for r in poles_mp]
        shifted_poles.sort(key=lambda r: (float(mpmath.im(r)), float(mpmath.re(r))))
        e_pre_mp = _mp_poly_from_roots(shifted_poles)

        # Enforce strict lossless passivity on jw: max_w |P(jw) / (eps_pre * E_pre(jw))| < 1
        # Sample broadly AND densely around every shifted pole (narrow peaks when |Re(p)| ~ 1e-3)
        pole_grids: list[np.ndarray] = [
            np.linspace(-2.5, 2.5, 401),
            np.linspace(-1.15, 1.15, 301),
            np.linspace(-12.0, 12.0, 121),
        ]
        min_sigma = float("inf")
        for r in shifted_poles:
            w0 = float(mpmath.im(r))
            sig = max(1e-5, abs(float(mpmath.re(r))))
            min_sigma = min(min_sigma, sig)
            pole_grids.append(w0 + np.linspace(-5.0, 5.0, 81) * sig)
            pole_grids.append(w0 + np.linspace(-1.5, 1.5, 61) * sig)
        w_grid = np.unique(np.concatenate(pole_grids))

        max_ratio = mpmath.mpf(0)
        w_best = 0.0
        for wv in w_grid:
            jw = mpmath.mpc(0, float(wv))
            num_v = abs(_mp_poly_eval(p_poly_mp, jw))
            den_v = abs(_mp_poly_eval(e_pre_mp, jw))
            if den_v > 0:
                rat = num_v / den_v
                if rat > max_ratio:
                    max_ratio = rat
                    w_best = float(wv)

        # Secondary fine zoom right around the sharpest observed peak
        zoom_half = max(1e-5, min(0.05, 2.0 * min_sigma))
        for wv in np.linspace(w_best - zoom_half, w_best + zoom_half, 41):
            jw = mpmath.mpc(0, float(wv))
            num_v = abs(_mp_poly_eval(p_poly_mp, jw))
            den_v = abs(_mp_poly_eval(e_pre_mp, jw))
            if den_v > 0:
                rat = num_v / den_v
                if rat > max_ratio:
                    max_ratio = rat

        eps_pre = max(eps_orig, max_ratio * mpmath.mpf("1.005"))
        n_fz = len(poly.transmission_zeros)

        # Spectral factorization for predistorted F_pre(s):
        # F_pre(s) * F_pre_*(s) = eps_r_pre^2 * (E_pre(s)*E_pre_*(s) - P(s)*P_*(s) / eps_pre^2)
        # Retry with slightly larger eps_pre if any Feldtkeller root lands on/near jw-axis.
        e_pre_para = _mp_paraconjugate(e_pre_mp)
        p_para = _mp_paraconjugate(p_poly_mp)
        ee_pre = _mp_poly_mul(e_pre_mp, e_pre_para)
        pp_base = _mp_poly_mul(p_poly_mp, p_para)

        eps_r_pre = mpmath.mpf(1)
        lhp_roots: list[mpmath.mpc] = []
        last_lhp_count = 0
        for _attempt in range(8):
            if n_fz == n:
                if eps_pre <= mpmath.mpf("1.0001"):
                    eps_pre = mpmath.mpf("1.005")
                eps_r_pre = eps_pre / mpmath.sqrt(eps_pre * eps_pre - mpmath.mpf(1))
            else:
                eps_r_pre = mpmath.mpf(1)

            pp_scaled = [c / (eps_pre * eps_pre) for c in pp_base]
            ff_star = [(eps_r_pre * eps_r_pre) * c for c in _mp_poly_add(ee_pre, [-x for x in pp_scaled])]
            ff_lead = ff_star[0]
            ff_norm = [c / ff_lead for c in ff_star]
            ff_roots = _fast_mp_polyroots(ff_norm, dps)

            strict_lhp = [r for r in ff_roots if mpmath.re(r) < mpmath.mpf("-1e-12")]
            last_lhp_count = len(strict_lhp)
            if last_lhp_count == n:
                lhp_roots = strict_lhp
                break
            eps_pre *= mpmath.mpf("1.02")
        else:
            raise ValueError(
                f"Predistorted Feldtkeller spectral factorization failed to find {n} strictly LHP roots "
                f"(found {last_lhp_count})."
            )

        lhp_roots.sort(key=lambda r: (float(mpmath.im(r)), float(mpmath.re(r))))
        f_pre_mp = _mp_poly_from_roots(lhp_roots)

        e_arr = np.array([complex(c) for c in e_pre_mp], dtype=np.complex128)
        f_arr = np.array([complex(c) for c in f_pre_mp], dtype=np.complex128)
        p_arr = np.array([complex(c) for c in p_poly_mp], dtype=np.complex128)

        return (
            CharacteristicPolynomials(
                order=n,
                return_loss_db=poly.return_loss_db,
                prototype=poly.prototype,
                e_coeffs=e_arr,
                f_coeffs=f_arr,
                p_coeffs=p_arr,
                eps=float(eps_pre),
                eps_r=float(eps_r_pre),
                transmission_zeros=poly.transmission_zeros,
                reflection_zeros=tuple(complex(r) for r in lhp_roots),
                poles=tuple(complex(r) for r in shifted_poles),
                _mp_state=(
                    tuple(e_pre_mp),
                    tuple(f_pre_mp),
                    tuple(p_poly_mp),
                    eps_pre,
                    eps_r_pre,
                    dps,
                ),
            ),
            warnings,
        )
