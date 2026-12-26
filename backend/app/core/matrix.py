"""Coupling matrix data model, similarity transformations, and equivalence signatures.

Zero-IO pure-function module.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class MatrixSignature:
    """Canonical equivalence-class fingerprint for an (N+2)x(N+2) coupling matrix.

    - `core_eigenvalues`, `full_eigenvalues`, `io_norm_sq`, `m_sl`, and
      `port_spectral_weights` (port-resolved projections `(mu_k, w_SS, w_LL, w_SL)`
      on each distinct eigenvalue cluster of M_core) are mathematically necessary
      and sufficient invariants for exact two-port (S11, S21, S22) equivalence
      under any orthogonal resonator similarity transformation fixing S and L.
    - `abs_nonzero_multiset` and `graph_hash` (port-aware Weisfeiler-Lehman
      structural hash) characterize the realized coupling topology.
    """

    order: int
    core_eigenvalues: tuple[float, ...]
    full_eigenvalues: tuple[float, ...]
    io_norm_sq: tuple[float, float]
    port_self_couplings: tuple[float, float]
    m_sl: float
    port_spectral_weights: tuple[tuple[float, float, float, float], ...]
    abs_nonzero_multiset: tuple[float, ...]
    graph_hash: str

    def is_rotation_equivalent(
        self,
        other: MatrixSignature,
        tol: float = 1e-5,
        *,
        allow_port_swap: bool = False,
        allow_port_polarity_flip: bool = False,
    ) -> bool:
        """Check whether two matrices produce identical two-port S-parameters.

        By default, Source (S) and Load (L) are distinguished (swapping ports
        returns False unless S11 == S22) and port polarity is fixed.
        Pass `allow_port_swap=True` to treat S <-> L port reversal as equivalent.
        Pass `allow_port_polarity_flip=True` to treat an overall 180 deg port
        reference flip (S21 <-> -S21, i.e. Load polarity inversion) as equivalent.
        """
        if self.order != other.order:
            return False
        if len(self.port_spectral_weights) != len(other.port_spectral_weights):
            return False
        if any(
            abs(a - b) > tol
            for a, b in zip(self.core_eigenvalues, other.core_eigenvalues, strict=True)
        ):
            return False
        if any(
            abs(a - b) > tol
            for a, b in zip(self.full_eigenvalues, other.full_eigenvalues, strict=True)
        ):
            return False

        signs = [1.0, -1.0] if allow_port_polarity_flip else [1.0]
        for sgn in signs:
            if abs(self.m_sl - sgn * other.m_sl) > tol:
                continue

            direct_ports = (
                abs(self.port_self_couplings[0] - other.port_self_couplings[0]) <= tol
                and abs(self.port_self_couplings[1] - other.port_self_couplings[1]) <= tol
            )
            direct_match = direct_ports and all(
                abs(a[0] - b[0]) <= tol
                and abs(a[1] - b[1]) <= tol
                and abs(a[2] - b[2]) <= tol
                and abs(a[3] - sgn * b[3]) <= tol
                for a, b in zip(
                    self.port_spectral_weights, other.port_spectral_weights, strict=True
                )
            )
            if direct_match:
                return True

            if allow_port_swap:
                swapped_ports = (
                    abs(self.port_self_couplings[0] - other.port_self_couplings[1]) <= tol
                    and abs(self.port_self_couplings[1] - other.port_self_couplings[0]) <= tol
                )
                swapped_match = swapped_ports and all(
                    abs(a[0] - b[0]) <= tol
                    and abs(a[1] - b[2]) <= tol
                    and abs(a[2] - b[1]) <= tol
                    and abs(a[3] - sgn * b[3]) <= tol
                    for a, b in zip(
                        self.port_spectral_weights, other.port_spectral_weights, strict=True
                    )
                )
                if swapped_match:
                    return True
        return False


def _compute_port_spectral_weights(
    core: np.ndarray,
    m_s: np.ndarray,
    m_l: np.ndarray,
    cluster_tol: float = 1e-8,
) -> tuple[tuple[float, float, float, float], ...]:
    """Compute orthogonal-invariant port weights (mu, ||P m_S||^2, ||P m_L||^2, m_S^T P m_L)."""
    eigvals, eigvecs = np.linalg.eigh(core)
    n = len(eigvals)
    clusters: list[list[int]] = []
    for idx in range(n):
        if not clusters or abs(eigvals[idx] - eigvals[clusters[-1][0]]) > cluster_tol:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)

    # Project port vectors into eigenbasis: v_S = Q^T m_S, v_L = Q^T m_L
    v_s = eigvecs.T @ m_s
    v_l = eigvecs.T @ m_l

    weights: list[tuple[float, float, float, float]] = []
    for grp in clusters:
        mu = float(np.mean(eigvals[grp]))
        w_ss = float(np.dot(v_s[grp], v_s[grp]))
        w_ll = float(np.dot(v_l[grp], v_l[grp]))
        w_sl = float(np.dot(v_s[grp], v_l[grp]))
        weights.append((round(mu, 7), round(w_ss, 7), round(w_ll, 7), round(w_sl, 7)))
    return tuple(weights)


def _shortest_distances(adj: dict[int, list[int]], start: int, n_nodes: int) -> list[int]:
    """BFS shortest-path distances from `start` (-1 if unreachable)."""
    dist = [-1] * n_nodes
    dist[start] = 0
    q: deque[int] = deque([start])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _wl_canonical_graph_hash(m: np.ndarray, tol: float) -> str:
    """Compute a port-aware Weisfeiler-Lehman structural graph hash.

    Distinguishes Source (0), Load (N+1), and Resonator (1..N) vertices,
    incorporates shortest-path distances from S and L, connected component
    sizes, self-coupling presence, and iterative 1-WL neighborhood refinement.
    """
    n_nodes = m.shape[0]
    adj: dict[int, list[int]] = {i: [] for i in range(n_nodes)}
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if abs(float(m[i, j])) > tol:
                adj[i].append(j)
                adj[j].append(i)

    dist_s = _shortest_distances(adj, 0, n_nodes)
    dist_l = _shortest_distances(adj, n_nodes - 1, n_nodes)

    # Connected component size per node
    comp_size = [0] * n_nodes
    visited = [False] * n_nodes
    for start in range(n_nodes):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        for u in comp:
            comp_size[u] = len(comp)

    # Initial port-distinguished node colors
    colors: list[str] = []
    for i in range(n_nodes):
        role = "S" if i == 0 else ("L" if i == n_nodes - 1 else "R")
        has_self = 1 if abs(float(m[i, i])) > tol else 0
        # Count triangle closures around node i (distinguishes 6-cycle vs two triangles directly)
        nbrs = set(adj[i])
        tri_count = 0
        for u in nbrs:
            for v in adj[u]:
                if v > u and v in nbrs:
                    tri_count += 1
        colors.append(
            f"{role}|d={len(adj[i])}|ds={dist_s[i]}|dl={dist_l[i]}|"
            f"cs={comp_size[i]}|sf={has_self}|tr={tri_count}"
        )

    # 1-WL iterative color refinement
    for _ in range(max(3, n_nodes)):
        next_colors: list[str] = []
        for i in range(n_nodes):
            nbr_sig = ",".join(sorted(colors[v] for v in adj[i]))
            digest = hashlib.sha256(f"{colors[i]}:[{nbr_sig}]".encode()).hexdigest()[:16]
            next_colors.append(digest)
        colors = next_colors

    canonical = "|".join(
        [f"S={colors[0]}", f"L={colors[-1]}", *sorted(colors[1:-1])]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class CouplingMatrix:
    """Normalized (N+2)x(N+2) real symmetric coupling matrix."""

    order: int
    topology: str
    matrix: np.ndarray
    node_labels: tuple[str, ...]
    provenance: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        n2 = self.order + 2
        if self.matrix.shape != (n2, n2):
            raise ValueError(f"Expected matrix shape ({n2}, {n2}), got {self.matrix.shape}.")
        if len(self.node_labels) != n2:
            raise ValueError(f"Expected {n2} node labels, got {len(self.node_labels)}.")
        if not np.all(np.isfinite(self.matrix)):
            raise ValueError("Coupling matrix contains non-finite (NaN or Inf) entries.")

    @classmethod
    def from_array(
        cls,
        matrix: np.ndarray,
        topology: str = "custom",
        provenance: Sequence[str] = (),
        *,
        symmetry_tol: float = 1e-6,
    ) -> CouplingMatrix:
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 3:
            raise ValueError(
                f"Coupling matrix must be square (N+2)x(N+2) with N>=1, got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Coupling matrix contains non-finite (NaN or Inf) entries.")
        asym = float(np.max(np.abs(arr - arr.T)))
        if asym > symmetry_tol:
            raise ValueError(
                f"Coupling matrix must be symmetric (max |M - M^T| = {asym:.3e} > {symmetry_tol})."
            )
        # Symmetrize floating-point roundoff and clean sub-1e-13 noise
        arr = 0.5 * (arr + arr.T)
        arr[np.abs(arr) < 1e-13] = 0.0
        order = arr.shape[0] - 2
        labels = ("S", *(str(i) for i in range(1, order + 1)), "L")
        return cls(
            order=order,
            topology=topology,
            matrix=arr,
            node_labels=labels,
            provenance=tuple(provenance),
        )

    def signature(self, tol: float = 1e-7) -> MatrixSignature:
        """Compute canonical equivalence class fingerprint."""
        m = self.matrix
        n = self.order
        core = m[1 : n + 1, 1 : n + 1]
        m_s = m[0, 1 : n + 1]
        m_l = m[n + 1, 1 : n + 1]

        core_eigs = tuple(round(float(v), 7) for v in np.sort(np.linalg.eigvalsh(core)))
        full_eigs = tuple(round(float(v), 7) for v in np.sort(np.linalg.eigvalsh(m)))
        ms_norm_sq = round(float(np.dot(m_s, m_s)), 7)
        ml_norm_sq = round(float(np.dot(m_l, m_l)), 7)
        port_self = (round(float(m[0, 0]), 7), round(float(m[n + 1, n + 1]), 7))
        m_sl = round(float(m[0, n + 1]), 7)
        port_weights = _compute_port_spectral_weights(core, m_s, m_l)

        abs_vals: list[float] = []
        for i in range(n + 2):
            for j in range(i, n + 2):
                val = abs(float(m[i, j]))
                if val > tol:
                    abs_vals.append(round(val, 6))
        abs_vals.sort()

        graph_hash = _wl_canonical_graph_hash(m, tol)

        return MatrixSignature(
            order=n,
            core_eigenvalues=core_eigs,
            full_eigenvalues=full_eigs,
            io_norm_sq=(ms_norm_sq, ml_norm_sq),
            port_self_couplings=port_self,
            m_sl=m_sl,
            port_spectral_weights=port_weights,
            abs_nonzero_multiset=tuple(abs_vals),
            graph_hash=graph_hash,
        )


def givens_rotate(
    cm: CouplingMatrix,
    i: int,
    j: int,
    theta: float,
    label: str | None = None,
) -> CouplingMatrix:
    """Apply an orthogonal Givens similarity transformation R M R^T in plane (i, j).

    Indices i, j refer to interior resonator indices (1 <= i < j <= N),
    leaving Source (0) and Load (N+1) untouched.
    """
    n = cm.order
    if not (1 <= i < j <= n):
        raise ValueError(f"Givens pivot indices must satisfy 1 <= i < j <= {n}, got ({i}, {j}).")
    if not math.isfinite(theta):
        raise ValueError(f"Givens rotation angle must be finite, got {theta}.")

    c = math.cos(theta)
    s = math.sin(theta)
    m = cm.matrix.copy()

    # Left multiply by R (rows i and j)
    row_i = c * m[i, :] - s * m[j, :]
    row_j = s * m[i, :] + c * m[j, :]
    m[i, :] = row_i
    m[j, :] = row_j

    # Right multiply by R^T (cols i and j)
    col_i = c * m[:, i] - s * m[:, j]
    col_j = s * m[:, i] + c * m[:, j]
    m[:, i] = col_i
    m[:, j] = col_j

    step = label or f"givens({i},{j},{theta:.6f})"
    return CouplingMatrix.from_array(m, topology=cm.topology, provenance=(*cm.provenance, step))


def annihilate_element(
    cm: CouplingMatrix,
    pivot_i: int,
    pivot_j: int,
    target_row: int,
    target_col: int,
    tol: float = 1e-14,
) -> CouplingMatrix:
    """Zero out M[target_row, target_col] using a Givens rotation in plane (pivot_i, pivot_j)."""
    m = cm.matrix
    val_target = float(m[target_row, target_col])
    if abs(val_target) <= tol:
        return cm

    if target_row == pivot_j and target_col not in (pivot_i, pivot_j):
        val_other = float(m[pivot_i, target_col])
        theta = math.atan2(-val_target, val_other)
    elif target_row == pivot_i and target_col not in (pivot_i, pivot_j):
        val_other = float(m[pivot_j, target_col])
        theta = math.atan2(val_target, val_other)
    elif target_col == pivot_j and target_row not in (pivot_i, pivot_j):
        val_other = float(m[target_row, pivot_i])
        theta = math.atan2(-val_target, val_other)
    elif target_col == pivot_i and target_row not in (pivot_i, pivot_j):
        val_other = float(m[target_row, pivot_j])
        theta = math.atan2(val_target, val_other)
    else:
        raise ValueError(
            f"Target ({target_row}, {target_col}) is not compatible with pivot ({pivot_i}, {pivot_j})."
        )

    return givens_rotate(
        cm,
        pivot_i,
        pivot_j,
        theta,
        label=f"annihilate({target_row},{target_col})@({pivot_i},{pivot_j})",
    )


def sign_change(cm: CouplingMatrix, resonator_indices: Sequence[int]) -> CouplingMatrix:
    """Flip sign of specified 1-based resonator nodes (preserves S-parameters)."""
    n = cm.order
    signs = np.ones(n + 2, dtype=np.float64)
    cleaned: list[int] = []
    for idx in resonator_indices:
        if not (1 <= idx <= n):
            raise ValueError(f"Resonator index {idx} out of range 1..{n}.")
        signs[idx] *= -1.0
        cleaned.append(idx)
    m = (signs[:, None] * cm.matrix) * signs[None, :]
    return CouplingMatrix.from_array(
        m,
        topology=cm.topology,
        provenance=(*cm.provenance, f"sign_change({cleaned})"),
    )


def permute_resonators(cm: CouplingMatrix, perm: Sequence[int]) -> CouplingMatrix:
    """Permute interior resonator order; `perm` is a permutation of 1..N."""
    n = cm.order
    if sorted(perm) != list(range(1, n + 1)):
        raise ValueError(f"perm must be a permutation of 1..{n}, got {list(perm)}.")
    idx = [0, *perm, n + 1]
    m = cm.matrix[np.ix_(idx, idx)]
    return CouplingMatrix.from_array(
        m,
        topology=cm.topology,
        provenance=(*cm.provenance, f"permute({list(perm)})"),
    )


def shift_matrix(cm: CouplingMatrix, delta_omega: float) -> CouplingMatrix:
    """Shift normalized resonant frequencies by adding delta_omega to M[1..N, 1..N] diagonal."""
    if not math.isfinite(delta_omega):
        raise ValueError(f"delta_omega must be finite, got {delta_omega}.")
    m = cm.matrix.copy()
    for i in range(1, cm.order + 1):
        m[i, i] += delta_omega
    return CouplingMatrix.from_array(
        m,
        topology=cm.topology,
        provenance=(*cm.provenance, f"shift({delta_omega:.6f})"),
    )


def canonicalize_signs(
    cm: CouplingMatrix,
    tol: float = 1e-9,
    normalize_port_l: bool = True,
) -> CouplingMatrix:
    """Flip resonator signs so M[S,1] >= 0, main couplings M[i,i+1] >= 0, and output M[N,L] >= 0.

    Flipping Port L (row/col N+1) multiplies S21 by -1 (180 deg output reference polarity) while
    leaving S11, S22, |S21|, group delay, all transmission zeros, and all internal cross-coupling
    signs strictly invariant.
    """
    m = cm.matrix.copy()
    n = cm.order
    flipped: list[int] = []
    port_l_flipped = False

    # Phase 1: Anchor Source->1 and sequential backbone edges reachable from anchored nodes.
    # Checking `anchored[i]` prevents downstream blocks across zero-rung gaps (box, extended_box,
    # cul_de_sac) from self-anchoring with an arbitrary relative +/-1 sign before BFS connects them.
    anchored = [False] * (n + 2)
    anchored[0] = True
    if abs(float(m[0, 1])) > tol:
        if float(m[0, 1]) < -tol:
            m[1, :] *= -1.0
            m[:, 1] *= -1.0
            flipped.append(1)
        anchored[1] = True

    for i in range(1, n):
        if anchored[i] and abs(float(m[i, i + 1])) > tol:
            if float(m[i, i + 1]) < -tol:
                m[i + 1, :] *= -1.0
                m[:, i + 1] *= -1.0
                flipped.append(i + 1)
            anchored[i + 1] = True

    # Phase 2: Anchor all remaining resonators via BFS from already-anchored nodes.
    # Immediately follow any newly anchored odd node `v` with its vertical rung `v+1`
    # when present so 2xM Box / Extended Box vertical rungs stay canonical >= 0 while
    # eliminating the +/-1 block sign ambiguity across inter-block rails.
    queue = [idx for idx in range(n + 1) if anchored[idx]]
    while queue:
        u = queue.pop(0)
        neighbors: list[int] = []
        if 1 <= u < n and not anchored[u + 1]:
            neighbors.append(u + 1)
        for v in range(1, n + 1):
            if v != u and v != u + 1 and not anchored[v]:
                neighbors.append(v)
        for v in neighbors:
            if anchored[v]:
                continue
            if abs(float(m[u, v])) > tol:
                if float(m[u, v]) < -tol:
                    m[v, :] *= -1.0
                    m[:, v] *= -1.0
                    flipped.append(v)
                anchored[v] = True
                # Prioritize vertical rung partner v+1 immediately for odd nodes in Box grids
                if v % 2 == 1 and v + 1 <= n and not anchored[v + 1] and abs(float(m[v, v + 1])) > tol:
                    if float(m[v, v + 1]) < -tol:
                        m[v + 1, :] *= -1.0
                        m[:, v + 1] *= -1.0
                        flipped.append(v + 1)
                    anchored[v + 1] = True
                    queue.append(v)
                    queue.append(v + 1)
                else:
                    queue.append(v)

    if normalize_port_l:
        out_coupling = 0.0
        for k in range(n, 0, -1):
            if abs(float(m[k, n + 1])) > tol:
                out_coupling = float(m[k, n + 1])
                break
        if out_coupling < -tol:
            m[n + 1, :] *= -1.0
            m[:, n + 1] *= -1.0
            flipped.append(n + 1)
            port_l_flipped = True

    if not flipped:
        return cm
    prov = (*cm.provenance, f"canonicalize_signs({flipped})")
    if port_l_flipped:
        prov = (*prov, "port_l_flip")
    return CouplingMatrix.from_array(
        m,
        topology=cm.topology,
        provenance=prov,
    )


def to_topology_graph_dict(cm: CouplingMatrix, tol: float = 1e-6) -> dict[str, list[dict]]:
    """Build a serializable topology graph (nodes with 2D layout + edges)."""
    n = cm.order
    m = cm.matrix
    topo = cm.topology

    nodes: list[dict] = []
    coords: dict[int, tuple[float, float]] = {}
    if topo == "transversal":
        coords[0] = (0.0, (n - 1) * 45.0)
        coords[n + 1] = (320.0, (n - 1) * 45.0)
        for i in range(1, n + 1):
            coords[i] = (160.0, (i - 1) * 90.0)
    elif topo in ("folded", "cq", "box", "cul_de_sac"):
        half = (n + 1) // 2
        coords[0] = (0.0, 0.0)
        for i in range(1, half + 1):
            coords[i] = (i * 120.0, 0.0)
        for i in range(half + 1, n + 1):
            col = n + 1 - i
            coords[i] = (col * 120.0, 140.0)
        coords[n + 1] = (0.0, 140.0)
    else:
        coords[0] = (0.0, 70.0)
        for i in range(1, n + 1):
            coords[i] = (i * 110.0, 70.0)
        coords[n + 1] = ((n + 1) * 110.0, 70.0)

    for idx, label in enumerate(cm.node_labels):
        if idx == 0:
            kind = "source"
        elif idx == n + 1:
            kind = "load"
        else:
            kind = "resonator"
        x, y = coords[idx]
        nodes.append(
            {
                "id": label,
                "label": label,
                "kind": kind,
                "self_coupling": round(float(m[idx, idx]), 8),
                "x": x,
                "y": y,
            }
        )

    edges: list[dict] = []
    for i in range(n + 2):
        for j in range(i + 1, n + 2):
            val = float(m[i, j])
            if abs(val) <= tol:
                continue
            if i == 0 or j == n + 1:
                ekind = "io"
            elif j == i + 1:
                ekind = "main"
            else:
                ekind = "cross"
            edges.append(
                {
                    "source": cm.node_labels[i],
                    "target": cm.node_labels[j],
                    "value": round(val, 8),
                    "kind": ekind,
                }
            )

    return {"nodes": nodes, "edges": edges}
