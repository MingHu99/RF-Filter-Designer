"""Cameron N+2 coupling matrix synthesis and Givens topology reductions.

Zero-IO pure-function module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import mpmath
import numpy as np

from app.core.matrix import (
    CouplingMatrix,
    annihilate_element,
    canonicalize_signs,
    givens_rotate,
)
from app.core.polynomials import (
    CharacteristicPolynomials,
    PrototypeKind,
    _fast_mp_polyroots,
    _mp_paraconjugate,
    _mp_poly_add,
    _mp_poly_eval,
    predistort_polynomials,
    synthesize_polynomials,
)


@dataclass(frozen=True)
class SynthesisOutput:
    """Result bundle from full filter synthesis."""

    polynomials: CharacteristicPolynomials
    transversal: CouplingMatrix
    matrix: CouplingMatrix
    warnings: tuple[str, ...] = ()


def _mp_poly_deriv(coeffs: Sequence[mpmath.mpc]) -> list[mpmath.mpc]:
    """Derivative of descending-power polynomial."""
    deg = len(coeffs) - 1
    if deg <= 0:
        return [mpmath.mpc(0)]
    return [c * (deg - idx) for idx, c in enumerate(coeffs[:-1])]


def _has_single_io_ports(m: np.ndarray, tol: float = 1e-6) -> bool:
    """Verify active S-1 and N-L couplings, no other I/O links, and M_SL == 0."""
    n = m.shape[0] - 2
    if abs(float(m[0, 1])) <= tol or abs(float(m[n, n + 1])) <= tol:
        return False
    if abs(float(m[0, n + 1])) > tol:
        return False
    if any(abs(float(m[0, j])) > tol for j in range(2, n + 1)):
        return False
    return all(abs(float(m[i, n + 1])) <= tol for i in range(1, n))


def _has_main_chain(m: np.ndarray, tol: float = 1e-6) -> bool:
    """Verify every sequential backbone coupling M[i, i+1] (i=1..N-1) is active."""
    n = m.shape[0] - 2
    return all(abs(float(m[i, i + 1])) > tol for i in range(1, n))


def _nonzero_cross_edges(m: np.ndarray, tol: float = 1e-6) -> list[tuple[int, int]]:
    """Return all interior non-adjacent resonator couplings (i, j) with j >= i + 2."""
    n = m.shape[0] - 2
    edges: list[tuple[int, int]] = []
    for i in range(1, n + 1):
        for j in range(i + 2, n + 1):
            if abs(float(m[i, j])) > tol:
                edges.append((i, j))
    return edges


def is_inline_topology(cm: CouplingMatrix, tol: float = 1e-6) -> bool:
    """True iff matrix is strictly inline (active S-1-2-...-N-L with no cross-couplings)."""
    return (
        _has_single_io_ports(cm.matrix, tol)
        and _has_main_chain(cm.matrix, tol)
        and len(_nonzero_cross_edges(cm.matrix, tol)) == 0
    )


def is_ct_topology(cm: CouplingMatrix, tol: float = 1e-6) -> bool:
    """True iff matrix is a connected Cascaded Triplet topology (cross-couplings all span 2)."""
    if not (_has_single_io_ports(cm.matrix, tol) and _has_main_chain(cm.matrix, tol)):
        return False
    cross = _nonzero_cross_edges(cm.matrix, tol)
    if not cross:
        return False
    return all(j - i == 2 for i, j in cross)


def is_cq_topology(cm: CouplingMatrix, tol: float = 1e-6) -> bool:
    """True iff matrix is a connected Cascaded Quadruplet topology (cross-couplings all span 3)."""
    if not (_has_single_io_ports(cm.matrix, tol) and _has_main_chain(cm.matrix, tol)):
        return False
    cross = _nonzero_cross_edges(cm.matrix, tol)
    if not cross:
        return False
    return all(j - i == 3 for i, j in cross)


def is_cul_de_sac_topology(cm: CouplingMatrix, tol: float = 1e-6) -> bool:
    """True iff matrix has active I/O branches feeding decoupled central dead-end resonators."""
    n = cm.order
    if n < 4 or n % 2 != 0:
        return False
    m = cm.matrix
    if not _has_single_io_ports(m, tol):
        return False
    half = n // 2
    # Central pair (half, half+1) must be decoupled
    if abs(float(m[half, half + 1])) > tol:
        return False
    # Both dead-end branch resonators must have active couplings to their neighboring sections
    left_branch_active = any(
        abs(float(m[k, half])) > tol for k in range(1, n + 1) if k not in (half, half + 1)
    )
    right_branch_active = any(
        abs(float(m[k, half + 1])) > tol for k in range(1, n + 1) if k not in (half, half + 1)
    )
    return left_branch_active and right_branch_active


def synthesize_transversal(
    poly: CharacteristicPolynomials,
    high_precision_dps: int = 36,
) -> CouplingMatrix:
    """Construct the exact (N+2)x(N+2) Cameron transversal coupling matrix.

    Uses the exact lossless two-port short-circuit admittance decomposition:
        y_d(s)   = E(s) + (-1)^N E_*(s) + 2 F(s) / eps_r
        y_22n(s) = E(s) - (-1)^N E_*(s)
        y_21n(s) = -2 P(s) / eps

    Under the N+2 matrix convention A = M + Omega*U - j*R with
    S11 = 1 + 2j*[A^-1]_{0,0} and S21 = -2j*[A^-1]_{N+1,0}, the resulting
    transversal matrix satisfies exactly:
        S11(j*omega) = -F(j*omega) / (eps_r * E(j*omega))
        S21(j*omega) = +P(j*omega) / (eps * E(j*omega))
    """
    n = poly.order
    state_dps = poly._mp_state[5] if poly._mp_state is not None else 0
    dps = max(high_precision_dps, state_dps, 28 + 2 * n)

    with mpmath.workdps(dps):
        if poly._mp_state is not None:
            e_t, f_t, p_t, eps, eps_r, _ = poly._mp_state
            e_mp = list(e_t)
            f_mp = list(f_t)
            p_mp = list(p_t)
        else:
            e_mp = [mpmath.mpc(c.real, c.imag) for c in poly.e_coeffs]
            f_mp = [mpmath.mpc(c.real, c.imag) for c in poly.f_coeffs]
            p_mp = [mpmath.mpc(c.real, c.imag) for c in poly.p_coeffs]
            eps = mpmath.mpf(poly.eps)
            eps_r = mpmath.mpf(poly.eps_r)

        sign_n = -1 if (n % 2 == 1) else 1
        e_para_signed = [sign_n * c for c in _mp_paraconjugate(e_mp)]
        f_para_signed = [sign_n * c for c in _mp_paraconjugate(f_mp)]

        # General Cameron N+2 admittance decomposition (handles both symmetric jw-axis F(s)
        # AND asymmetric / predistorted F(s) where F_*(s) != (-1)^N F(s)!):
        #   y_d(s)   = E(s) + (-1)^N E_*(s) + [F(s) + (-1)^N F_*(s)] / eps_r
        #   y_11n(s) = E(s) - (-1)^N E_*(s) - [F(s) - (-1)^N F_*(s)] / eps_r
        #   y_22n(s) = E(s) - (-1)^N E_*(s) + [F(s) - (-1)^N F_*(s)] / eps_r
        #   y_21n(s) = -2 P(s) / eps
        f_sum = _mp_poly_add(f_mp, f_para_signed)
        f_diff = _mp_poly_add(f_mp, [-c for c in f_para_signed])
        e_diff = _mp_poly_add(e_mp, [-c for c in e_para_signed])

        y_d = _mp_poly_add(
            _mp_poly_add(e_mp, e_para_signed),
            [c / eps_r for c in f_sum],
        )
        y_11n = _mp_poly_add(
            e_diff,
            [-c / eps_r for c in f_diff],
        )
        y_22n = _mp_poly_add(
            e_diff,
            [c / eps_r for c in f_diff],
        )
        y_21n = [(-mpmath.mpf(2) / eps) * c for c in p_mp]

        lead_yd = y_d[0]
        y_d = [c / lead_yd for c in y_d]
        y_11n = [c / lead_yd for c in y_11n]
        y_22n = [c / lead_yd for c in y_22n]
        y_21n = [c / lead_yd for c in y_21n]

        # Extract direct Source-Load coupling m_SL when fully canonical (n_fz == N)
        m_sl = mpmath.mpf(0)
        if len(y_21n) == len(y_d):
            j_msl = y_21n[0]
            m_sl = mpmath.im(j_msl)
            y_21n = _mp_poly_add(y_21n, [-j_msl * c for c in y_d])

        poles_s = _fast_mp_polyroots(y_d, dps)
        poles_s.sort(key=lambda r: float(-mpmath.im(r)))

        yd_prime = _mp_poly_deriv(y_d)

        mat = np.zeros((n + 2, n + 2), dtype=np.float64)
        mat[0, n + 1] = mat[n + 1, 0] = float(m_sl)

        for k, sk in enumerate(poles_s):
            sk_imag = mpmath.mpc(0, mpmath.im(sk))
            bk = -mpmath.im(sk_imag)
            denom = _mp_poly_eval(yd_prime, sk_imag)
            r11 = mpmath.re(_mp_poly_eval(y_11n, sk_imag) / denom)
            r22 = mpmath.re(_mp_poly_eval(y_22n, sk_imag) / denom)
            r21 = mpmath.re(_mp_poly_eval(y_21n, sk_imag) / denom)

            if r11 < -1e-10 or r22 < -1e-10:
                raise RuntimeError(
                    f"Non-passive negative residue (r11={float(r11)}, r22={float(r22)}) at pole {complex(sk_imag)}."
                )
            r11_pos = max(mpmath.mpf(0), r11)
            r22_pos = max(mpmath.mpf(0), r22)
            # Pivot on max(r11, r22) to avoid catastrophic cancellation when r22 << r11
            # (asymmetric / predistorted filters), while preserving the classic Cameron
            # convention m_lk >= 0 so transversal -> folded sign parity stays deterministic.
            if r11_pos > mpmath.mpf(10) * r22_pos and r11_pos > 0:
                m_sk_mag = mpmath.sqrt(r11_pos)
                sgn = mpmath.mpf(-1) if r21 < 0 else mpmath.mpf(1)
                m_sk = sgn * m_sk_mag
                m_lk = abs(r21) / m_sk_mag
            else:
                m_lk = mpmath.sqrt(r22_pos)
                m_sk = mpmath.mpf(0) if m_lk == 0 else r21 / m_lk

            idx = k + 1
            mat[idx, idx] = float(bk)
            mat[0, idx] = mat[idx, 0] = float(m_sk)
            mat[idx, n + 1] = mat[n + 1, idx] = float(m_lk)

    return CouplingMatrix.from_array(mat, topology="transversal", provenance=("transversal",))


def transversal_to_folded(cm: CouplingMatrix) -> CouplingMatrix:
    """Reduce any (N+2)x(N+2) coupling matrix into Cameron's canonical Folded form."""
    n = cm.order
    cur = cm

    # Sweep 1: Row 0 (Source) -> annihilate (0, N), ..., (0, 2)
    for j in range(n, 1, -1):
        cur = annihilate_element(cur, j - 1, j, 0, j)

    # Sweep 2: Col N+1 (Load) -> annihilate (2, N+1), ..., (N-1, N+1)
    for i in range(2, n):
        cur = annihilate_element(cur, i, i + 1, i, n + 1)

    # Alternating inward sweeps on Row r and Col (N + 1 - r)
    for r in range(1, n - 1):
        c = n + 1 - r
        if r >= c - 1:
            break
        for col in range(c - 1, r + 1, -1):
            cur = annihilate_element(cur, col - 1, col, r, col)
        for row in range(r + 2, c - 1):
            cur = annihilate_element(cur, row, row + 1, row, c)

    cur = canonicalize_signs(cur)
    return CouplingMatrix.from_array(
        cur.matrix,
        topology="folded",
        provenance=(*cur.provenance, "folded"),
    )


def transversal_to_arrow(cm: CouplingMatrix) -> CouplingMatrix:
    """Reduce an (N+2)x(N+2) coupling matrix into Cameron's Arrow canonical form.

    Canonical pattern:
    - The interior N x N resonator matrix is strictly tridiagonal (inline chain 1-2-...-N).
    - Source (row 0) couples only to resonator 1 (plus M[0, N+1] if fully canonical).
    - Load (column N+1) retains multi-resonator border couplings M[k, N+1] as required
      to realize the transmission zeros (forming the "arrow" border along the last
      column and bottom row of the symmetric (N+2)x(N+2) matrix).
    """
    n = cm.order
    cur = cm

    for j in range(n, 1, -1):
        cur = annihilate_element(cur, j - 1, j, 0, j)

    for r in range(1, n - 1):
        for j in range(n, r + 1, -1):
            cur = annihilate_element(cur, j - 1, j, r, j)

    cur = canonicalize_signs(cur)
    return CouplingMatrix.from_array(
        cur.matrix,
        topology="arrow",
        provenance=(*cur.provenance, "arrow"),
    )


def _try_folded_to_cul_de_sac(folded: CouplingMatrix) -> tuple[CouplingMatrix | None, str | None]:
    """Attempt exact Givens transformation from Folded to Cul-de-Sac (decoupled dead-ends).

    For symmetric even-order folded matrices (N >= 4) with a single central cross-coupling
    or symmetric core where M[half, half] == M[half+1, half+1], diagonalizing the 2x2
    central block (half, half+1) decouples the two dead-end branches (`M[half, half+1] = 0`).
    """
    n = folded.order
    if n < 4 or n % 2 != 0:
        return None, f"Cul-de-sac analytic transform requires even order N >= 4 (got N={n})."

    if not _has_single_io_ports(folded.matrix):
        return None, "Cul-de-sac requires single I/O port attachments (n_fz <= N-2)."

    half = n // 2
    m = folded.matrix
    # Diagonalize the 2x2 central resonator block [[a, b], [b, d]] under R M R^T
    # where R = [[c, -s], [s, c]]:
    # (R B R^T)[0, 1] = 0.5*sin(2*theta)*(a - d) + cos(2*theta)*b = 0
    # => tan(2*theta) = 2*b / (d - a)
    a = float(m[half, half])
    d = float(m[half + 1, half + 1])
    b = float(m[half, half + 1])
    if abs(b) > 1e-12:
        theta = 0.5 * math.atan2(2.0 * b, d - a)
        cand = givens_rotate(
            folded, half, half + 1, theta, label=f"cul_de_sac_diag({half},{half + 1})"
        )
    else:
        cand = folded

    if is_cul_de_sac_topology(cand):
        return (
            CouplingMatrix.from_array(
                cand.matrix,
                topology="cul_de_sac",
                provenance=(*cand.provenance, "cul_de_sac"),
            ),
            None,
        )
    return None, "Could not realize cul-de-sac decoupling via analytic central rotation."


def _try_folded_to_cq(folded: CouplingMatrix) -> tuple[CouplingMatrix | None, str | None]:
    """Return verified CQ matrix if the folded form satisfies CQ sparsity (all cross span 3)."""
    if is_cq_topology(folded):
        return (
            CouplingMatrix.from_array(
                folded.matrix,
                topology="cq",
                provenance=(*folded.provenance, "cq"),
            ),
            None,
        )
    return (
        None,
        (
            "Filter specs do not reduce analytically to pure Cascaded Quadruplet (CQ) sparsity "
            "in Phase 1; retained canonical 'folded' matrix instead."
        ),
    )


def _try_folded_to_ct(folded: CouplingMatrix) -> tuple[CouplingMatrix | None, str | None]:
    """Return verified CT matrix if the folded form (or analytic rotation) has pure CT sparsity."""
    if is_ct_topology(folded):
        return (
            CouplingMatrix.from_array(
                folded.matrix,
                topology="ct",
                provenance=(*folded.provenance, "ct"),
            ),
            None,
        )
    return (
        None,
        (
            "Filter specs do not reduce analytically to pure Cascaded Triplet (CT) sparsity "
            "in Phase 1; retained canonical 'folded' matrix instead."
        ),
    )


def transform_topology(
    transversal: CouplingMatrix,
    target_topology: str,
) -> tuple[CouplingMatrix, list[str]]:
    """Transform a coupling matrix into the requested topology with structural verification.

    Never mislabels a matrix: if a requested canonical topology cannot be realized
    for the given specs, returns the exact equivalent `folded` matrix with its
    honest `topology='folded'` label and an explanatory warning.
    """
    warnings: list[str] = []
    topo = target_topology.lower()

    if topo == "transversal":
        if transversal.topology == "transversal":
            return transversal, warnings
        # Canonicalize any arbitrary/folded coupling matrix to exact transversal via eigendecomposition
        m_in = transversal.matrix.copy()
        n = transversal.order
        m_core = 0.5 * (m_in[1 : n + 1, 1 : n + 1] + m_in[1 : n + 1, 1 : n + 1].T)
        eigvals, eigvecs = np.linalg.eigh(m_core)
        m_out = np.zeros_like(m_in)
        m_out[0, n + 1] = m_out[n + 1, 0] = m_in[0, n + 1]
        m_s = m_in[0, 1 : n + 1] @ eigvecs
        m_l = m_in[n + 1, 1 : n + 1] @ eigvecs
        for idx_k in range(n):
            if m_s[idx_k] < 0.0:
                m_s[idx_k] = -m_s[idx_k]
                m_l[idx_k] = -m_l[idx_k]
            m_out[idx_k + 1, idx_k + 1] = float(eigvals[idx_k])
        m_out[0, 1 : n + 1] = m_out[1 : n + 1, 0] = m_s
        m_out[n + 1, 1 : n + 1] = m_out[1 : n + 1, n + 1] = m_l
        return (
            CouplingMatrix.from_array(
                m_out,
                topology="transversal",
                provenance=(*transversal.provenance, "eig_transversal"),
            ),
            warnings,
        )

    if topo == "arrow":
        return transversal_to_arrow(transversal), warnings

    folded = transversal_to_folded(transversal)

    if topo == "folded":
        return folded, warnings

    if topo == "inline":
        if is_inline_topology(folded):
            return (
                CouplingMatrix.from_array(
                    folded.matrix, topology="inline", provenance=(*folded.provenance, "inline")
                ),
                warnings,
            )
        cross = _nonzero_cross_edges(folded.matrix)
        warnings.append(
            f"Requested 'inline' topology is infeasible with finite TZs "
            f"({len(cross)} non-zero cross-coupling(s) required); returned canonical 'folded' matrix."
        )
        return folded, warnings

    if topo == "cq":
        cq, reason = _try_folded_to_cq(folded)
        if cq is not None:
            return cq, warnings
        warnings.append(reason or "Could not realize CQ topology; returned 'folded' matrix.")
        return folded, warnings

    if topo == "ct":
        ct, reason = _try_folded_to_ct(folded)
        if ct is not None:
            return ct, warnings
        warnings.append(reason or "Could not realize CT topology; returned 'folded' matrix.")
        return folded, warnings

    if topo == "cul_de_sac":
        cds, reason = _try_folded_to_cul_de_sac(folded)
        if cds is not None:
            return cds, warnings
        warnings.append(reason or "Could not realize Cul-de-Sac topology; returned 'folded' matrix.")
        return folded, warnings

    warnings.append(
        f"Topology '{target_topology}' requires numerical synthesis via synthesize_coupling_matrix; "
        f"returned canonical 'folded' matrix."
    )
    return folded, warnings


def _align_transversal_port_l(
    transversal: CouplingMatrix,
    canonical: CouplingMatrix,
) -> CouplingMatrix:
    """Keep transversal reference S21 polarity synchronized if canonical flipped Port L."""
    n_flips = sum(1 for tag in canonical.provenance if tag == "port_l_flip")
    if n_flips % 2 == 0:
        return transversal
    m = transversal.matrix.copy()
    idx_l = transversal.order + 1
    m[idx_l, :] *= -1.0
    m[:, idx_l] *= -1.0
    return CouplingMatrix.from_array(
        m,
        topology=transversal.topology,
        provenance=(*transversal.provenance, "port_l_flip"),
    )


def synthesize_coupling_matrix(
    order: int,
    return_loss_db: float = 20.0,
    transmission_zeros: Sequence[complex] = (),
    topology: str = "folded",
    prototype: PrototypeKind = "generalized_chebyshev",
    stopband_attenuation_db: float = 60.0,
    custom_mask: np.ndarray | None = None,
    seed: int = 42,
    predistort_qu: float | None = None,
    center_freq_mhz: float = 2400.0,
    bandwidth_mhz: float = 100.0,
) -> SynthesisOutput:
    """End-to-end pure-function filter synthesis from electrical specs to CouplingMatrix."""
    from app.core.topology_opt import (
        box_section_mask,
        dual_ct_mask,
        extended_box_mask,
        multi_cq_mask,
        synthesize_arbitrary_topology,
    )

    poly = synthesize_polynomials(
        order=order,
        return_loss_db=return_loss_db,
        transmission_zeros=transmission_zeros,
        prototype=prototype,
        stopband_attenuation_db=stopband_attenuation_db,
    )
    pre_warnings: list[str] = []
    if predistort_qu is not None:
        poly, pre_warnings = predistort_polynomials(
            poly,
            unloaded_q=float(predistort_qu),
            center_freq_mhz=float(center_freq_mhz),
            bandwidth_mhz=float(bandwidth_mhz),
        )
    transversal = synthesize_transversal(poly)
    topo = topology.lower()

    if topo == "custom":
        if custom_mask is None:
            raise ValueError("topology='custom' requires a boolean custom_mask of shape (N+2, N+2).")
        opt = synthesize_arbitrary_topology(poly, custom_mask, topology_name="custom", seed=seed)
        if not opt.converged:
            raise ValueError(
                f"Custom topology synthesis did not converge (max |ΔS| = {opt.max_s_error:.3e}); "
                f"topology lacks sufficient degrees of freedom to realize the prescribed TZs."
            )
        cm = canonicalize_signs(opt.matrix)
        return SynthesisOutput(
            polynomials=poly,
            transversal=_align_transversal_port_l(transversal, cm),
            matrix=cm,
            warnings=tuple([*pre_warnings, *opt.warnings]),
        )

    if topo == "box":
        mask = box_section_mask(order)
        opt = synthesize_arbitrary_topology(poly, mask, topology_name="box", seed=seed)
        if opt.converged:
            cm = canonicalize_signs(opt.matrix)
            return SynthesisOutput(
                polynomials=poly,
                transversal=_align_transversal_port_l(transversal, cm),
                matrix=cm,
                warnings=tuple([*pre_warnings, *opt.warnings]),
            )
        folded = transversal_to_folded(transversal)
        return SynthesisOutput(
            polynomials=poly,
            transversal=_align_transversal_port_l(transversal, folded),
            matrix=folded,
            warnings=(*pre_warnings, *opt.warnings, "Returned canonical 'folded' matrix instead."),
        )

    if topo == "extended_box":
        mask = extended_box_mask(order)
        opt = synthesize_arbitrary_topology(poly, mask, topology_name="extended_box", seed=seed)
        if opt.converged:
            cm = canonicalize_signs(opt.matrix)
            return SynthesisOutput(
                polynomials=poly,
                transversal=_align_transversal_port_l(transversal, cm),
                matrix=cm,
                warnings=tuple([*pre_warnings, *opt.warnings]),
            )
        folded = transversal_to_folded(transversal)
        return SynthesisOutput(
            polynomials=poly,
            transversal=_align_transversal_port_l(transversal, folded),
            matrix=folded,
            warnings=(*pre_warnings, *opt.warnings, "Returned canonical 'folded' matrix instead."),
        )

    target_cm, warnings = transform_topology(transversal, topo)

    # Upgrade CQ: if analytic folded wasn't pure CQ (e.g., N>=5/multi-CQ with asymmetric or 4+ finite TZs),
    # run analytical-Jacobian multi-CQ synthesis and verify strict span-3 CQ sparsity!
    if topo == "cq" and target_cm.topology != "cq" and order >= 5:
        mask = multi_cq_mask(order)
        opt = synthesize_arbitrary_topology(poly, mask, topology_name="cq", seed=seed)
        if opt.converged and is_cq_topology(opt.matrix):
            cm = canonicalize_signs(opt.matrix)
            return SynthesisOutput(
                polynomials=poly,
                transversal=_align_transversal_port_l(transversal, cm),
                matrix=cm,
                warnings=tuple(pre_warnings),
            )

    # Upgrade CT: if analytic folded wasn't pure CT (e.g., N=4 CT or 6-2 dual-CT), run numerical CT synthesis
    if topo == "ct" and target_cm.topology != "ct" and order >= 4:
        mask = dual_ct_mask(order)
        opt = synthesize_arbitrary_topology(poly, mask, topology_name="ct", seed=seed)
        if opt.converged and is_ct_topology(opt.matrix):
            cm = canonicalize_signs(opt.matrix)
            return SynthesisOutput(
                polynomials=poly,
                transversal=_align_transversal_port_l(transversal, cm),
                matrix=cm,
                warnings=tuple(pre_warnings),
            )

    return SynthesisOutput(
        polynomials=poly,
        transversal=_align_transversal_port_l(transversal, target_cm),
        matrix=target_cm,
        warnings=tuple([*pre_warnings, *warnings]),
    )
